//! A loaded EXL3 model to ask from this process, without a server.

use std::error::Error;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

use golem_api::{ErrorCode, ErrorEnvelope};
use golem_engine::config::EngineConfig;
use golem_engine::{FinishReason, ParityStep};
use golem_server::{
    EVENT_CAPACITY, Event, Job, ReasoningMode, ServeError, ServeState, WorkerHandle,
};

use super::Exl3Engine;
use crate::engine::{Engine as _, Spawn};

/// How often `ask` checks its cancel flag.
const CANCEL_POLL: Duration = Duration::from_millis(50);

/// How long `close` waits for the engine to let go of the card.
const CLOSE_WAIT: Duration = Duration::from_secs(60);

/// One loaded model to ask, without a server.
pub(super) struct Chat {
    worker: WorkerHandle,
    name: String,
    /// The worker dropped a request or took none.
    gone: bool,
}

/// How a reply went.
pub(super) struct Answer {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub finish: FinishReason,
    pub ttft: Option<Duration>,
    pub total: Duration,
}

impl Chat {
    pub fn load(
        name: &str,
        config: EngineConfig,
        overcommit: bool,
        reserve: golem_server::Reserve,
    ) -> Result<Self, Box<dyn Error>> {
        let worker = Exl3Engine.spawn(Spawn {
            models: vec![(name.to_owned(), config)],
            idle_unload: None,
            snapshot_release: None,
            preload: true,
            coresident: false,
            overcommit,
            sinks: Default::default(),
            reserve,
        })?;
        Ok(Self {
            worker,
            name: name.to_owned(),
            gone: false,
        })
    }

    /// Greedy. `out` gets each piece; reasoning stays in the text. A set
    /// `cancel` ends the answer with `FinishReason::Cancelled`. After an error,
    /// [`Self::lost`] tells whether the next question can be answered.
    pub fn ask(
        &mut self,
        history: &[serde_json::Value],
        max_tokens: u32,
        cancel: &AtomicBool,
        out: &mut dyn FnMut(&str),
    ) -> Result<Answer, Box<dyn Error>> {
        self.submit(history, max_tokens, cancel, out, None)
    }

    /// [`Self::ask`] with every sample of the answer, an end token included,
    /// instead of its text as it comes. Slower: the engine reads each token's
    /// logits.
    pub fn ask_parity(
        &mut self,
        prompt: &str,
        max_tokens: u32,
        cancel: &AtomicBool,
    ) -> Result<(Answer, Vec<ParityStep>), Box<dyn Error>> {
        let (tx, steps) = std::sync::mpsc::channel();
        let history = [serde_json::json!({"role": "user", "content": prompt})];
        let answer = self.submit(&history, max_tokens, cancel, &mut |_| {}, Some(tx))?;
        // Cancelled before it ran, an answer has none.
        Ok((answer, steps.try_recv().unwrap_or_default()))
    }

    fn submit(
        &mut self,
        history: &[serde_json::Value],
        max_tokens: u32,
        cancel: &AtomicBool,
        out: &mut dyn FnMut(&str),
        parity: Option<std::sync::mpsc::Sender<Vec<ParityStep>>>,
    ) -> Result<Answer, Box<dyn Error>> {
        let raw = serde_json::json!({
            "model": self.name,
            "messages": history,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        });
        let req = golem_api::policy::validate(&raw, &self.name)?;
        let (events, mut bounded) = tokio::sync::mpsc::channel(EVENT_CAPACITY);
        let (tx, drained) = std::sync::mpsc::channel();
        // The worker cancels a job whose channel is full.
        std::thread::spawn(move || {
            while let Some(e) = bounded.blocking_recv() {
                if tx.send((Instant::now(), e)).is_err() {
                    break;
                }
            }
        });
        // Its own flag: the worker sets it too, and `cancel` means a signal.
        let stop = Arc::new(AtomicBool::new(false));
        let start = Instant::now();
        if !self.worker.submit(Job {
            req,
            cancel: stop.clone(),
            events,
            reasoning: ReasoningMode::Inline,
            parity,
        }) {
            self.gone = true;
            return Err(engine_gone());
        }
        let mut ttft = None;
        loop {
            if cancel.load(Ordering::SeqCst) {
                stop.store(true, Ordering::SeqCst);
            }
            let (at, event) = match drained.recv_timeout(CANCEL_POLL) {
                Ok(e) => e,
                Err(RecvTimeoutError::Timeout) => continue,
                // A job cancelled before it ran gets no answer.
                Err(RecvTimeoutError::Disconnected)
                    if stop.load(Ordering::SeqCst) && !self.lost() =>
                {
                    return Ok(Answer {
                        prompt_tokens: 0,
                        completion_tokens: 0,
                        finish: FinishReason::Cancelled,
                        ttft,
                        total: start.elapsed(),
                    });
                }
                Err(RecvTimeoutError::Disconnected) => {
                    self.gone = true;
                    return Err(engine_gone());
                }
            };
            match event {
                Event::Text(t) => {
                    ttft.get_or_insert_with(|| at.duration_since(start));
                    out(&t);
                }
                Event::Done(o) => {
                    return Ok(Answer {
                        prompt_tokens: o.prompt_tokens,
                        completion_tokens: o.completion_tokens,
                        finish: o.finish,
                        ttft,
                        total: at.duration_since(start),
                    });
                }
                Event::Failed(e) => return Err(e.into()),
                Event::Reasoning(_) | Event::ToolCall(_) => {}
            }
        }
    }

    /// The engine is gone or cannot read its model: no question can be
    /// answered any more.
    pub fn lost(&self) -> bool {
        self.gone
            || matches!(
                self.worker.health.get(),
                ServeState::Fatal | ServeState::FatalIo
            )
    }

    pub fn experts(&self) -> Option<[u64; 4]> {
        self.worker.health.exl3_experts()
    }

    /// Returns once the card is free.
    pub fn close(self) -> Result<(), Box<dyn Error>> {
        self.close_within(CLOSE_WAIT)
    }

    fn close_within(self, wait: Duration) -> Result<(), Box<dyn Error>> {
        // `main` exits by the `ServeError`.
        Ok(self
            .worker
            .shutdown(|| {}, wait)
            .map_err(ServeError::from)?)
    }
}

fn engine_gone() -> Box<dyn Error> {
    let why = "the exl3 engine is gone (see the log)";
    Box::new(ErrorEnvelope::new(ErrorCode::BackendUnavailable, why))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use golem_server::spawn_exl3_worker;
    use std::io::Write;
    use std::os::unix::net::UnixStream;
    use std::thread::JoinHandle;

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub enum Script {
        /// `max_tokens` pieces; each step's token is the prompt's length.
        Answer,
        UntilCancelled,
        /// Fails the first request, then dies in the second.
        FailThenDie,
        DieWhenCancelled,
        /// Takes its time to let go of the card.
        SlowExit,
    }

    /// The thread returns every `generate` message.
    pub fn scripted(script: Script) -> (Chat, JoinHandle<Vec<serde_json::Value>>) {
        use serde_json::json;
        use std::io::BufRead;
        let test = std::thread::current().id();
        let d = std::env::temp_dir().join(format!("golem-chat-{}-{test:?}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), r#"{"model_type": "glm5_next"}"#).unwrap();
        let (ours, theirs) = UnixStream::pair().unwrap();
        let t = std::thread::spawn(move || {
            let say = |v: serde_json::Value| writeln!(&theirs, "{v}").unwrap();
            say(json!({"event": "ready"}));
            let mut asked = Vec::new();
            for line in std::io::BufReader::new(theirs.try_clone().unwrap()).lines() {
                let m: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
                if m["op"] == "generate" {
                    asked.push(m.clone());
                }
                match m["op"].as_str().unwrap() {
                    "load" => say(json!({"event": "loaded", "notes": [], "locked": 0})),
                    "generate" if script == Script::Answer => {
                        let tokens = m["max_tokens"].as_u64().unwrap() as usize;
                        for i in 0..tokens {
                            say(json!({"event": "text", "id": 0, "text": "x"}));
                            // Paced: a burst can fill the job's channel before it is drained.
                            if i % 64 == 63 {
                                std::thread::sleep(Duration::from_millis(1));
                            }
                        }
                        let mut done = json!({"event": "done", "id": 0, "finish": "length",
                            "prompt_tokens": 1, "completion_tokens": tokens, "stop_index": null,
                            "tiers": null});
                        if m["parity"] == true {
                            let prompt = m["prompt"].as_str().unwrap().len();
                            done["steps"] = json!(vec![(prompt, 2.0, 1.5); tokens]);
                        }
                        say(done);
                    }
                    "generate" if script == Script::FailThenDie => {
                        if asked.len() > 1 {
                            break;
                        }
                        say(json!({"event": "error", "id": 0, "message": "bad prompt",
                            "kind": "request"}));
                    }
                    "cancel" if script == Script::DieWhenCancelled => break,
                    "generate" => say(json!({"event": "text", "id": 0, "text": "x"})),
                    "cancel" => say(json!({"event": "done", "id": 0, "finish": "cancelled",
                        "prompt_tokens": 1, "completion_tokens": 1, "stop_index": null,
                        "tiers": null})),
                    "unload" => say(json!({"event": "unloaded"})),
                    _ => {}
                }
            }
            asked
        });
        let config = EngineConfig {
            model_path: d,
            n_ctx: 4096,
            ..Default::default()
        };
        let worker = spawn_exl3_worker(
            vec![("a".into(), config)],
            None,
            true,
            false,
            false,
            ours,
            move || {
                if script == Script::SlowExit {
                    std::thread::sleep(Duration::from_secs(1));
                }
            },
            Box::new(|_| (0, 0)),
        )
        .unwrap();
        let chat = Chat {
            worker,
            name: "a".into(),
            gone: false,
        };
        (chat, t)
    }

    #[test]
    fn a_chat_keeps_every_piece_of_a_long_answer() {
        let (mut chat, t) = scripted(Script::Answer);
        let history = [serde_json::json!({"role": "user", "content": "hi"})];
        let mut seen = 0;
        let a = chat
            .ask(&history, 1000, &Default::default(), &mut |s| {
                // A slow reader: without the drain thread the channel fills.
                if seen == 0 {
                    std::thread::sleep(Duration::from_millis(500));
                }
                seen += s.len();
            })
            .unwrap();
        assert_eq!((seen, a.completion_tokens), (1000, 1000));
        assert_eq!(a.finish, FinishReason::Length);
        assert!(a.ttft.unwrap() <= a.total);
        let (a, steps) = chat.ask_parity("hi", 1000, &Default::default()).unwrap();
        assert_eq!((a.prompt_tokens, a.completion_tokens), (1, 1000));
        chat.close().unwrap();
        let asked = t.join().unwrap();
        let prompt = asked[1]["prompt"].as_str().unwrap().len() as i32;
        assert_eq!((steps.len(), steps[0].token), (1000, prompt));
    }

    #[test]
    fn a_cancelled_answer_leaves_the_chat_usable() {
        let (mut chat, t) = scripted(Script::UntilCancelled);
        let history = [serde_json::json!({"role": "user", "content": "hi"})];
        let cancel = AtomicBool::new(false);
        for _ in 0..2 {
            cancel.store(false, Ordering::SeqCst);
            let mut text = String::new();
            let a = chat
                .ask(&history, 4, &cancel, &mut |s| {
                    text += s;
                    cancel.store(true, Ordering::SeqCst)
                })
                .unwrap();
            assert_eq!((text.as_str(), a.finish), ("x", FinishReason::Cancelled));
        }
        // Set before the request: the worker may drop it unanswered.
        let a = chat.ask(&history, 4, &cancel, &mut |_| {}).unwrap();
        assert_eq!(a.finish, FinishReason::Cancelled);
        chat.close().unwrap();
        t.join().unwrap();
    }

    #[test]
    fn a_failed_answer_keeps_the_chat_and_a_dead_engine_ends_it() {
        let (mut chat, t) = scripted(Script::FailThenDie);
        let history = [serde_json::json!({"role": "user", "content": "hi"})];
        let ask = |chat: &mut Chat| {
            let e = chat.ask(&history, 4, &Default::default(), &mut |_| {});
            (e.err().unwrap().to_string(), chat.lost())
        };
        let (e, lost) = ask(&mut chat);
        assert!(e.contains("bad prompt") && !lost, "{e}");
        for _ in 0..2 {
            let (e, lost) = ask(&mut chat);
            assert!(e.contains("the exl3 engine is gone") && lost, "{e}");
        }
        let _ = chat.close();
        t.join().unwrap();
    }

    #[test]
    fn an_engine_that_dies_of_a_cancel_is_not_a_cancelled_answer() {
        let (mut chat, t) = scripted(Script::DieWhenCancelled);
        let history = [serde_json::json!({"role": "user", "content": "hi"})];
        let cancel = AtomicBool::new(false);
        let a = chat.ask(&history, 4, &cancel, &mut |_| {
            cancel.store(true, Ordering::SeqCst)
        });
        assert!(a.is_err() && chat.lost());
        let _ = chat.close();
        t.join().unwrap();
    }

    #[test]
    fn a_teardown_timeout_is_the_error_main_exits_3_for() {
        let (chat, t) = scripted(Script::SlowExit);
        let e = chat.close_within(Duration::ZERO).unwrap_err();
        assert!(matches!(
            e.downcast_ref::<ServeError>(),
            Some(ServeError::ShutdownTimeout(_))
        ));
        t.join().unwrap();
    }
}
