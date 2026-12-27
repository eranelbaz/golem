//! EXL3 models on `engine/golem_exl3.py`, which sits in this process at the
//! other end of a socket pair and speaks one JSON object per line.

use std::cell::RefCell;
use std::io::{BufRead, BufReader, Error, ErrorKind, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use golem_engine::config::EngineConfig;
use golem_engine::p3_glue::ExpertTierView;
use golem_engine::{
    ChatTemplates, EngineError, FinishReason, OutputParser, Rendered, SlotEvent, TurnOutcome,
    TurnRequest,
};
use golem_llama_sys::raw::LLAMA_DEFAULT_SEED;
use serde::Deserialize;
use serde_json::{Value, json};

use super::engine::{Engine, LoadedModel, Turn};
use super::{HealthState, ServeState, TurnSinks, WorkerHandle};
use crate::metrics::MetricsSnapshot;

/// How often a running request's cancel flag is checked.
const POLL: Duration = Duration::from_millis(100);

/// Prompts in a row that may run out of memory before the engine counts as
/// broken. Repeats of one prompt count once: clients retry.
const MEMORY_FAILURES: usize = 3;

/// The templates the GGUF files of these models carry. GLM's EXL3 folder has
/// one that needs a filter llama.cpp's jinja lacks, which breaks tool calls;
/// Qwen4's has a Python encoder instead, which renders the same prompts.
const GLM: &str = include_str!("../../../golem-engine/tests/fixtures/glm-5.3-flash.jinja");
const QWEN4: &str = include_str!("../../../golem-engine/tests/fixtures/qwen4-35b-a3b.jinja");

fn template(dir: &Path) -> Result<String, String> {
    let json = |name: &str| {
        std::fs::read(dir.join(name))
            .ok()
            .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
            .unwrap_or_default()
    };
    match json("config.json")["model_type"].as_str() {
        Some("glm5_next") => return Ok(GLM.into()),
        Some("qwen4_moe") => return Ok(QWEN4.into()),
        _ => {}
    }
    let path = dir.join("chat_template.jinja");
    let src = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    // `ChatTemplates::from_source` knows no BOS or EOS token.
    if src.contains("bos_token")
        || src.contains("eos_token")
        || json("tokenizer_config.json")["add_bos_token"] == true
    {
        return Err(format!(
            "{}: models whose prompts need bos_token or eos_token are not supported in exl3 mode",
            path.display()
        ));
    }
    Ok(src)
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Finish {
    Stop,
    Length,
    Cancelled,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
enum Reply {
    /// Sent once, when the engine is up.
    Ready,
    Loaded {
        notes: Vec<String>,
    },
    Unloaded,
    Progress,
    Text {
        text: String,
    },
    Done {
        finish: Finish,
        prompt_tokens: u32,
        completion_tokens: u32,
        stop_index: Option<u32>,
    },
    Overflow {
        prompt_tokens: u32,
        ctx: u32,
    },
    Error {
        message: String,
        kind: Kind,
    },
}

/// `failure` in `engine/golem_exl3.py`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Kind {
    /// Later requests would fail too.
    Fatal,
    /// A model file cannot be read any more.
    Storage,
    Memory,
    /// This request can never be served.
    Invalid,
    /// Only this request is affected.
    Request,
}

/// The engine's socket. Every error means the engine is gone, makes the
/// worker fatal and is final.
struct Link {
    out: UnixStream,
    lines: BufReader<UnixStream>,
    line: Vec<u8>,
    health: Arc<HealthState>,
}

impl Link {
    fn new(s: UnixStream, health: Arc<HealthState>) -> std::io::Result<Self> {
        s.set_read_timeout(Some(POLL))?;
        Ok(Self {
            lines: BufReader::new(s.try_clone()?),
            out: s,
            line: Vec::new(),
            health,
        })
    }

    fn lost(&self, why: impl std::fmt::Display) -> EngineError {
        tracing::error!("exl3 engine lost: {why}");
        self.health.set(ServeState::Fatal);
        EngineError::Exl3(why.to_string())
    }

    fn unexpected(&self, r: &Reply) -> EngineError {
        self.lost(format!("unexpected reply: {r:?}"))
    }

    fn alive(&self) -> Result<(), EngineError> {
        if self.health.get() == ServeState::Fatal {
            return Err(EngineError::Exl3("the engine is gone".into()));
        }
        Ok(())
    }

    fn send(&mut self, m: &Value) -> Result<(), EngineError> {
        self.alive()?;
        self.out
            .write_all(format!("{m}\n").as_bytes())
            .map_err(|e| self.lost(e))
    }

    /// The next reply, or `None` when none is complete within [`POLL`].
    fn recv(&mut self) -> Result<Option<Reply>, EngineError> {
        self.alive()?;
        // On a timeout the bytes read so far stay in `line`.
        let read = match self.lines.read_until(b'\n', &mut self.line) {
            Ok(_) if self.line.ends_with(b"\n") => {
                let r = serde_json::from_slice(&self.line).map_err(Error::from);
                self.line.clear();
                r.map(Some)
            }
            Ok(_) => Err(ErrorKind::UnexpectedEof.into()),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => Ok(None),
            Err(e) => Err(e),
        };
        read.map_err(|e| self.lost(e))
    }

    fn wait(&mut self) -> Result<Reply, EngineError> {
        loop {
            if let Some(r) = self.recv()? {
                return Ok(r);
            }
        }
    }
}

/// Bytes this process has locked, which is the engine's expert pool and saved
/// state, from the text of `/proc/self/status`.
fn locked_ram(status: &str) -> u64 {
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmLck:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
        .map_or(0, |kb| kb * 1024)
}

struct OnExit<F: FnOnce()>(Option<F>);

impl<F: FnOnce()> Drop for OnExit<F> {
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

struct Exl3Engine<F: FnOnce()> {
    link: Rc<RefCell<Link>>,
    names: Vec<String>,
    coresident: bool,
    overcommit: bool,
    /// Dropped after `link`, whose end ends the Python loop.
    _exit: OnExit<F>,
}

impl<F: FnOnce()> Engine for Exl3Engine<F> {
    type Model = Exl3Model;

    fn load(&mut self, i: usize, cfg: &EngineConfig) -> Result<Exl3Model, EngineError> {
        let name = &self.names[i];
        let chat = ChatTemplates::from_source(
            &template(&cfg.model_path).map_err(EngineError::InvalidConfig)?,
        )?;
        // The prompt chunk of the GGUF engine (`Session`'s `n_ubatch`).
        let chunk = match (cfg.prefill_stream, cfg.prefill_ubatch) {
            (false, _) => cfg.batch_tokens,
            (true, 0) => 2048,
            (true, n) => n,
        };
        let mut link = self.link.borrow_mut();
        link.send(&json!({
            "op": "load",
            "model": name,
            "path": cfg.model_path.to_string_lossy(),
            "ctx": cfg.n_ctx,
            "ram_experts_gib": cfg.ram_experts_gib,
            "device_cache_experts": cfg.device_cache_experts,
            "vram_experts_frac": cfg.vram_experts_frac,
            "vram_reserve": cfg.vram_reserve_bytes,
            "cache_types": format!("{}/{}", cfg.cache_type_k, cfg.cache_type_v),
            "prefill_ubatch": chunk,
            "snapshot_ram": cfg.snapshot_ram_bytes,
            "coresident": self.coresident,
            "overcommit": self.overcommit,
        }))?;
        match link.wait()? {
            Reply::Loaded { notes } => {
                for note in notes {
                    tracing::warn!("model `{name}`: {note}");
                }
            }
            Reply::Error {
                message,
                kind: Kind::Fatal,
            } => return Err(link.lost(message)),
            Reply::Error { message, .. } => return Err(EngineError::Exl3(message)),
            r => return Err(link.unexpected(&r)),
        }
        drop(link);
        Ok(Exl3Model {
            link: self.link.clone(),
            name: name.clone(),
            chat,
            n_predict: cfg.n_predict,
            turn: None,
            parser: None,
            short: Vec::new(),
            storage_lost: false,
        })
    }

    fn unload(&mut self, model: Exl3Model) {
        let mut link = self.link.borrow_mut();
        // An error has made the worker fatal: what stays allocated is unknown,
        // and no other model may load.
        if link
            .send(&json!({"op": "unload", "model": model.name}))
            .is_ok()
        {
            match link.wait() {
                Ok(Reply::Unloaded) | Err(_) => {}
                Ok(r) => drop(link.unexpected(&r)),
            }
        }
    }

    /// The fork's saved state goes with the model.
    fn park(&mut self, _: usize, _: &mut Exl3Model) {}

    fn parked_bytes(&self) -> u64 {
        0
    }

    fn release_in(&self) -> Option<Duration> {
        None
    }

    fn release(&mut self) {}
}

struct Running {
    cancel: Arc<AtomicBool>,
    cancel_sent: bool,
    prompt: String,
}

/// A model of the Python engine, with one slot.
struct Exl3Model {
    link: Rc<RefCell<Link>>,
    name: String,
    chat: ChatTemplates,
    n_predict: u32,
    turn: Option<Running>,
    /// Of the running or just finished turn.
    parser: Option<OutputParser>,
    /// Prompts that ran out of memory since the last answer.
    short: Vec<String>,
    storage_lost: bool,
}

impl LoadedModel for Exl3Model {
    fn render(&mut self, req: &TurnRequest<'_>) -> Result<Rendered, EngineError> {
        golem_engine::session::render(&self.chat, req)
    }

    fn free_slots(&mut self) -> usize {
        usize::from(self.turn.is_none())
    }

    fn admit(&mut self, turn: Turn) -> Result<usize, EngineError> {
        let tools = turn.rendered.tool_grammar()?;
        let s = &turn.sampling;
        let request = json!({
            "op": "generate",
            "model": self.name,
            "prompt": turn.rendered.prompt,
            "max_tokens": turn.max_tokens.unwrap_or(self.n_predict),
            "stop": turn.stop,
            "seed": (s.seed != LLAMA_DEFAULT_SEED).then_some(s.seed),
            "temperature": s.temperature,
            "top_p": s.top_p,
            // The engine takes a C int; `Sampler::from_params` clamps alike.
            "top_k": s.top_k.min(i32::MAX as u32),
            "frequency_penalty": s.frequency_penalty,
            "presence_penalty": s.presence_penalty,
            "tool_grammar": tools.map(|t| json!({
                "grammar": t.grammar,
                "trigger": t.trigger,
                "prefix": t.prefix,
            })),
        });
        // A lost engine is not the request's fault: `step` reports it.
        let _ = self.link.borrow_mut().send(&request);
        self.parser = turn.parsed.then_some(turn.rendered.parser);
        self.turn = Some(Running {
            cancel: turn.cancel,
            cancel_sent: false,
            prompt: turn.rendered.prompt,
        });
        Ok(0)
    }

    /// Waits for one reply, so a silent engine shows as stalled.
    fn step(&mut self, out: &mut dyn FnMut(usize, SlotEvent)) -> Result<(), EngineError> {
        let Some(turn) = self.turn.as_mut() else {
            return Ok(());
        };
        let mut link = self.link.borrow_mut();
        let reply = loop {
            if !turn.cancel_sent && turn.cancel.load(Ordering::SeqCst) {
                link.send(&json!({"op": "cancel"}))?;
                turn.cancel_sent = true;
            }
            if let Some(r) = link.recv()? {
                break r;
            }
        };
        let end = match reply {
            Reply::Progress => return Ok(()),
            Reply::Text { text } => {
                out(0, SlotEvent::Text(text));
                return Ok(());
            }
            Reply::Done {
                finish,
                prompt_tokens,
                completion_tokens,
                stop_index,
            } => {
                let finish = match finish {
                    Finish::Stop => FinishReason::Stop,
                    Finish::Length => FinishReason::Length,
                    Finish::Cancelled => FinishReason::Cancelled,
                };
                if finish != FinishReason::Cancelled {
                    self.short.clear();
                }
                SlotEvent::Done(TurnOutcome {
                    prompt_tokens,
                    completion_tokens,
                    finish,
                    stop_sequence: stop_index,
                })
            }
            Reply::Overflow { prompt_tokens, ctx } => {
                SlotEvent::Failed(EngineError::ContextOverflow {
                    prompt: prompt_tokens,
                    n_ctx: ctx,
                })
            }
            Reply::Error { message, kind } => match kind {
                Kind::Fatal => return Err(link.lost(message)),
                Kind::Storage => {
                    tracing::error!("model `{}`: {message}", self.name);
                    self.storage_lost = true;
                    return Err(EngineError::StorageUnavailable);
                }
                Kind::Memory => {
                    if !self.short.contains(&turn.prompt) {
                        self.short.push(std::mem::take(&mut turn.prompt));
                    }
                    if self.short.len() >= MEMORY_FAILURES {
                        return Err(link.lost(format!(
                            "{MEMORY_FAILURES} requests in a row ran out of memory: {message}"
                        )));
                    }
                    SlotEvent::Failed(EngineError::Exl3(message))
                }
                Kind::Invalid => SlotEvent::Failed(EngineError::Exl3Refused(message)),
                Kind::Request => SlotEvent::Failed(EngineError::Exl3(message)),
            },
            r => return Err(link.unexpected(&r)),
        };
        drop(link);
        self.turn = None;
        out(0, end);
        Ok(())
    }

    fn parser(&self, _: usize) -> Option<&OutputParser> {
        self.parser.as_ref()
    }

    fn storage_lost(&mut self) -> bool {
        self.storage_lost
    }

    /// The engine's cache does not degrade: it has the slots it needs or the
    /// load fails.
    fn take_degraded(&mut self) -> Option<u32> {
        None
    }

    /// In the log only.
    fn device_cache_experts(&mut self) -> Option<u32> {
        None
    }

    /// Not reported by the engine, like all other counters.
    fn skip_ratio(&mut self) -> Option<f64> {
        None
    }

    fn metrics(&mut self, m: &mut MetricsSnapshot) {
        let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
        m.locked_ram_bytes = locked_ram(&status);
    }

    fn expert_tiers(&mut self) -> Option<ExpertTierView> {
        None
    }

    /// Every start is cold.
    fn save_warm_state(&mut self) -> std::io::Result<()> {
        Ok(())
    }

    /// `serve` refuses `timing_csv` and `routing_trace` in `exl3` mode.
    fn start_records(&mut self, _: &mut TurnSinks) -> Result<(), EngineError> {
        Ok(())
    }

    fn flush_records(&mut self, _: &mut TurnSinks, _: bool) {}

    /// Tests script the engine's end of the socket instead.
    #[cfg(any(test, feature = "test-support"))]
    fn inject(&mut self, _: &super::TestHooks) {}
}

/// [`super::spawn_worker_models`] on the Python engine behind `link`.
/// `overcommit` skips the engine's RAM fit. The engine ends when the worker
/// drops `link`; `on_exit` then runs on the worker thread and returns once the
/// card is free, so that [`WorkerHandle::shutdown`] covers it.
pub fn spawn_exl3_worker(
    models: Vec<(String, EngineConfig)>,
    idle_unload: Option<Duration>,
    preload: bool,
    coresident: bool,
    overcommit: bool,
    link: UnixStream,
    on_exit: impl FnOnce() + Send + 'static,
) -> Result<WorkerHandle, EngineError> {
    let health = HealthState::new();
    start(
        models,
        idle_unload,
        preload,
        coresident,
        overcommit,
        link,
        on_exit,
        health,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn start(
    models: Vec<(String, EngineConfig)>,
    idle_unload: Option<Duration>,
    preload: bool,
    coresident: bool,
    overcommit: bool,
    link: UnixStream,
    on_exit: impl FnOnce() + Send + 'static,
    health: HealthState,
) -> Result<WorkerHandle, EngineError> {
    if coresident && models.iter().any(|(_, c)| c.ram_experts_gib > 0) {
        return Err(EngineError::InvalidConfig(
            "coresident models cannot use ram_experts_gib: they must fit on the card whole".into(),
        ));
    }
    let names = models.iter().map(|(n, _)| n.clone()).collect();
    super::spawn(
        move |health| {
            let engine = Exl3Engine {
                link: Rc::new(RefCell::new(Link::new(link, health)?)),
                names,
                coresident,
                overcommit,
                _exit: OnExit(Some(on_exit)),
            };
            let ready = engine.link.borrow_mut().wait();
            match ready {
                Ok(Reply::Ready) => Ok(engine),
                Ok(r) => Err(engine.link.borrow().unexpected(&r)),
                Err(_) => Err(EngineError::Exl3(
                    "the engine did not start (see the log)".into(),
                )),
            }
        },
        models,
        idle_unload,
        preload,
        coresident,
        health,
        TurnSinks::default(),
    )
}

#[cfg(test)]
pub(super) mod tests {
    use std::sync::atomic::AtomicUsize;
    use std::time::Instant;

    use golem_api::ErrorCode;
    use golem_api::chat::ToolCall;

    use super::super::{EVENT_CAPACITY, Event, Job, ReasoningMode};
    use super::*;

    const CALL: &str = "hmm</think><tool_call>get_weather<arg_key>city</arg_key>\
                        <arg_value>Paris</arg_value></tool_call>";

    fn folder(name: &str, config: Value, template: &str) -> (String, EngineConfig) {
        static N: AtomicUsize = AtomicUsize::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("golem-exl3-{}-{n}-{name}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("config.json"), config.to_string()).unwrap();
        std::fs::write(path.join("chat_template.jinja"), template).unwrap();
        let config = EngineConfig {
            model_path: path,
            n_ctx: 4096,
            n_predict: 64,
            ..Default::default()
        };
        (name.into(), config)
    }

    /// As GLM's folder: its own template uses a filter llama.cpp lacks.
    pub fn model(name: &str) -> (String, EngineConfig) {
        folder(
            name,
            json!({"model_type": "glm5_next"}),
            "{{ messages | unique(case_sensitive=true) }}",
        )
    }

    fn spawn(
        models: Vec<(String, EngineConfig)>,
        idle: Option<Duration>,
        preload: bool,
        coresident: bool,
        link: UnixStream,
    ) -> Result<WorkerHandle, EngineError> {
        spawn_exl3_worker(models, idle, preload, coresident, false, link, || {})
    }

    /// Only `[models.*]` entries: nothing loads at start.
    fn start(models: Vec<(String, EngineConfig)>, link: UnixStream) -> WorkerHandle {
        spawn(models, None, false, false, link).unwrap()
    }

    /// Answers each message with `replies(message)`; returns all messages.
    pub fn engine(
        replies: impl Fn(&Value) -> Vec<Value> + Send + 'static,
    ) -> (UnixStream, std::thread::JoinHandle<Vec<Value>>) {
        let (ours, theirs) = UnixStream::pair().unwrap();
        let t = std::thread::spawn(move || {
            let mut seen = Vec::new();
            writeln!(&theirs, "{}", json!({"event": "ready"})).unwrap();
            for line in BufReader::new(theirs.try_clone().unwrap()).lines() {
                let m: Value = serde_json::from_str(&line.unwrap()).unwrap();
                for r in replies(&m) {
                    // The worker may be gone already.
                    let _ = writeln!(&theirs, "{r}");
                }
                seen.push(m);
            }
            seen
        });
        (ours, t)
    }

    pub fn done(finish: &str) -> Value {
        json!({"event": "done", "finish": finish, "prompt_tokens": 5, "completion_tokens": 2,
            "stop_index": null})
    }

    fn error(message: &str, kind: &str) -> Vec<Value> {
        vec![json!({"event": "error", "message": message, "kind": kind})]
    }

    pub fn usual(m: &Value) -> Vec<Value> {
        match m["op"].as_str().unwrap() {
            "load" => vec![json!({"event": "loaded", "notes": ["a note"]})],
            "unload" => vec![json!({"event": "unloaded"})],
            "generate" if !m["tool_grammar"].is_null() => {
                vec![json!({"event": "text", "text": CALL}), done("stop")]
            }
            "generate" => vec![
                json!({"event": "progress"}),
                json!({"event": "text", "text": "hmm</think>It is"}),
                json!({"event": "text", "text": " sunny."}),
                done("stop"),
            ],
            _ => vec![],
        }
    }

    fn send(
        w: &WorkerHandle,
        body: Value,
    ) -> (Arc<AtomicBool>, tokio::sync::mpsc::Receiver<Event>) {
        let (events, rx) = tokio::sync::mpsc::channel(EVENT_CAPACITY);
        let cancel = Arc::new(AtomicBool::new(false));
        w.health.queued.fetch_add(1, Ordering::SeqCst);
        w.jobs
            .send(Job {
                req: serde_json::from_value(body).unwrap(),
                cancel: cancel.clone(),
                events,
                reasoning: ReasoningMode::Separate,
            })
            .unwrap();
        (cancel, rx)
    }

    fn ask(model: &str) -> Value {
        json!({"model": model, "messages": [{"role": "user", "content": "weather?"}],
            "temperature": 0.0})
    }

    fn with_tools(choice: Value) -> Value {
        let mut body = ask("a");
        body["tools"] = json!([{"type": "function", "function": {"name": "get_weather",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                "required": ["city"]}}}]);
        body["tool_choice"] = choice;
        body
    }

    /// (reasoning, text, tool calls, terminal event)
    fn collect(
        mut rx: tokio::sync::mpsc::Receiver<Event>,
    ) -> (String, String, Vec<ToolCall>, Option<Event>) {
        let (mut reasoning, mut text, mut calls) = (String::new(), String::new(), Vec::new());
        while let Some(e) = rx.blocking_recv() {
            match e {
                Event::Reasoning(t) => reasoning += &t,
                Event::Text(t) => text += &t,
                Event::ToolCall(c) => calls.push(c),
                e => return (reasoning, text, calls, Some(e)),
            }
        }
        (reasoning, text, calls, None)
    }

    fn finished(w: &WorkerHandle, body: Value) -> TurnOutcome {
        match collect(send(w, body).1).3 {
            Some(Event::Done(o)) => o,
            e => panic!("expected an answer, got {e:?}"),
        }
    }

    fn failure(w: &WorkerHandle, body: Value) -> (ErrorCode, String) {
        match collect(send(w, body).1).3 {
            Some(Event::Failed(e)) => (e.error.code, e.error.message),
            e => panic!("expected a failure, got {e:?}"),
        }
    }

    pub fn until(what: &str, ok: impl Fn() -> bool) {
        let end = Instant::now() + Duration::from_secs(10);
        while !ok() {
            assert!(Instant::now() < end, "{what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn stop(w: WorkerHandle) {
        w.shutdown(|| {}, Duration::from_secs(10)).unwrap();
    }

    fn ops(seen: &[Value]) -> Vec<String> {
        seen.iter()
            .map(|m| {
                let word = |k: &str| m[k].as_str().unwrap_or_default().to_owned();
                format!("{} {}", word("op"), word("model"))
            })
            .collect()
    }

    #[test]
    fn loads_on_the_first_request_and_splits_reasoning() {
        let (link, t) = engine(usual);
        let w = start(vec![model("a")], link);
        assert_eq!(w.health.get(), ServeState::Idle);
        let (reasoning, text, _, end) = collect(send(&w, ask("a")).1);
        assert_eq!((reasoning.as_str(), text.as_str()), ("hmm", "It is sunny."));
        let Some(Event::Done(o)) = end else {
            panic!("{end:?}")
        };
        assert_eq!(
            (o.prompt_tokens, o.completion_tokens, o.finish),
            (5, 2, FinishReason::Stop)
        );
        assert_eq!(
            (w.health.get(), w.health.loaded()),
            (ServeState::Healthy, Some(0))
        );
        until("not pending", || !w.health.pending());
        stop(w);
        let seen = t.join().unwrap();
        assert_eq!(ops(&seen), ["load a", "generate a"]);
        // Without `prefill_stream` the chunk is GGUF's batch size.
        assert_eq!(
            (&seen[0]["ctx"], &seen[0]["prefill_ubatch"]),
            (&json!(4096), &json!(512))
        );
        assert!(seen[1]["prompt"].as_str().unwrap().contains("weather?"));
        assert_eq!(
            (&seen[1]["max_tokens"], &seen[1]["seed"]),
            (&json!(64), &Value::Null)
        );
    }

    /// The other end's list is in `tests/test_golem_exl3.py`.
    #[test]
    fn every_setting_reaches_the_engine() {
        let (link, t) = engine(usual);
        let (name, config) = model("a");
        let config = EngineConfig {
            ram_experts_gib: 40,
            device_cache_experts: 22,
            vram_experts_frac: 0.5,
            vram_reserve_bytes: Some(4 << 30),
            cache_type_k: "q8_0".parse().unwrap(),
            cache_type_v: "q4_0".parse().unwrap(),
            prefill_stream: true,
            prefill_ubatch: 0,
            snapshot_ram_bytes: Some(3 << 30),
            ..config
        };
        let path = config.model_path.clone();
        let w = start(vec![(name, config)], link);
        let mut body = ask("a");
        for (k, v) in [
            ("max_tokens", json!(9)),
            ("stop", json!(["x"])),
            ("seed", json!(3)),
            ("temperature", json!(0.5)),
            ("top_p", json!(0.25)),
            ("top_k", json!(7)),
            ("frequency_penalty", json!(0.5)),
            ("presence_penalty", json!(0.25)),
        ] {
            body[k] = v;
        }
        finished(&w, body);
        stop(w);
        let seen = t.join().unwrap();
        assert_eq!(
            seen[0],
            json!({"op": "load", "model": "a", "path": path, "ctx": 4096, "ram_experts_gib": 40,
                "device_cache_experts": 22, "vram_experts_frac": 0.5,
                "vram_reserve": 4_u64 << 30, "cache_types": "q8_0/q4_0", "prefill_ubatch": 2048,
                "snapshot_ram": 3_u64 << 30, "coresident": false, "overcommit": false})
        );
        assert_eq!(
            seen[1],
            json!({"op": "generate", "model": "a", "prompt": seen[1]["prompt"], "max_tokens": 9,
                "stop": ["x"], "seed": 3, "temperature": 0.5, "top_p": 0.25, "top_k": 7,
                "frequency_penalty": 0.5, "presence_penalty": 0.25, "tool_grammar": null})
        );
    }

    #[test]
    fn tool_calls_work_although_the_folders_template_cannot_render_them() {
        let (link, t) = engine(usual);
        let w = start(vec![model("a")], link);
        for choice in [json!("auto"), json!("required")] {
            let (_, text, calls, end) = collect(send(&w, with_tools(choice)).1);
            assert_eq!((text.as_str(), calls.len()), ("", 1), "{end:?}");
            assert_eq!(calls[0].function.name.as_deref(), Some("get_weather"));
            assert!(
                matches!(end, Some(Event::Done(o)) if o.finish == FinishReason::ToolCalls),
                "{end:?}"
            );
        }
        let mut follow_up = with_tools(json!("auto"));
        follow_up["messages"] = json!([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function",
                "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "tool_call_id": "c", "content": "rainy"}
        ]);
        finished(&w, follow_up);
        stop(w);
        let seen = t.join().unwrap();
        let tools = |i: usize, k: &str| seen[i]["tool_grammar"][k].as_str().unwrap().to_owned();
        assert_eq!(
            (tools(1, "trigger").trim(), tools(2, "trigger").as_str()),
            ("<tool_call>", "")
        );
        assert!(tools(2, "prefix").contains("<|assistant|>"));
        assert!(tools(1, "grammar").contains("root ::="));
        assert!(seen[3]["prompt"].as_str().unwrap().contains("rainy"));
    }

    #[test]
    fn another_model_unloads_the_first() {
        let (link, t) = engine(usual);
        let w = start(vec![model("a"), model("b")], link);
        for m in ["a", "b", "b"] {
            finished(&w, ask(m));
        }
        stop(w);
        assert_eq!(
            ops(&t.join().unwrap()),
            [
                "load a",
                "generate a",
                "unload a",
                "load b",
                "generate b",
                "generate b"
            ]
        );
    }

    #[test]
    fn a_cancelled_request_is_cancelled_once() {
        let (link, t) = engine(|m| match m["op"].as_str().unwrap() {
            "generate" if m["prompt"].as_str().unwrap().contains("forever") => {
                vec![json!({"event": "text", "text": "hmm"})]
            }
            "cancel" => vec![done("cancelled")],
            _ => usual(m),
        });
        let w = start(vec![model("a")], link);
        let mut body = ask("a");
        body["messages"][0]["content"] = json!("forever");
        let (cancel, mut rx) = send(&w, body);
        assert!(matches!(rx.blocking_recv(), Some(Event::Reasoning(_))));
        cancel.store(true, Ordering::SeqCst);
        let end = collect(rx).3;
        assert!(
            matches!(end, Some(Event::Done(o)) if o.finish == FinishReason::Cancelled),
            "{end:?}"
        );
        finished(&w, ask("a"));
        stop(w);
        let seen = t.join().unwrap();
        assert_eq!(seen.iter().filter(|m| m["op"] == "cancel").count(), 1);
    }

    #[test]
    fn errors_answer_their_request_and_the_server_stays_up() {
        let (link, t) = engine(|m| match m["op"].as_str().unwrap() {
            "load" if m["model"] == "broken" => error("AssertionError: no", "request"),
            "generate" if m["max_tokens"] == 7 => {
                vec![json!({"event": "overflow", "prompt_tokens": 5000, "ctx": 4096})]
            }
            "generate" if m["max_tokens"] == 8 => error("OutOfMemoryError: no", "memory"),
            "generate" if m["max_tokens"] == 9 => error("tool calls: no", "invalid"),
            "generate" if m["max_tokens"] == 10 => error("OSError: disk full", "request"),
            _ => usual(m),
        });
        let bare = folder("bare", json!({}), "");
        std::fs::remove_file(bare.1.model_path.join("chat_template.jinja")).unwrap();
        let bos = folder("bos", json!({}), "{{ bos_token }}");
        let w = start(vec![model("broken"), bare, bos, model("a")], link);
        for (m, why) in [
            ("broken", "AssertionError: no"),
            ("bare", "chat_template.jinja"),
            ("bos", "bos_token"),
        ] {
            let (code, message) = failure(&w, ask(m));
            assert_eq!(code, ErrorCode::BackendUnavailable);
            assert!(message.contains(why), "{message}");
            until("idle", || w.health.get() == ServeState::Idle);
        }
        for (max_tokens, code) in [
            (7, ErrorCode::InvalidRequest),
            (8, ErrorCode::BackendUnavailable),
            (9, ErrorCode::InvalidRequest),
            (10, ErrorCode::BackendUnavailable),
        ] {
            let mut body = ask("a");
            body["max_tokens"] = json!(max_tokens);
            assert_eq!(failure(&w, body).0, code);
        }
        finished(&w, ask("a"));
        stop(w);
        t.join().unwrap();
    }

    #[test]
    fn a_fatal_error_ends_the_worker() {
        let (link, t) = engine(|m| match m["op"].as_str().unwrap() {
            "generate" => error("RuntimeError: HIP error", "fatal"),
            _ => usual(m),
        });
        let w = start(vec![model("a")], link);
        // As for GGUF: the stream closes without a terminal event.
        assert!(collect(send(&w, ask("a")).1).3.is_none());
        assert_eq!(w.health.get(), ServeState::Fatal);
        stop(w);
        t.join().unwrap();
    }

    #[test]
    fn a_card_that_dies_during_a_load_is_fatal() {
        let (link, t) = engine(|_| error("RuntimeError: HIP error", "fatal"));
        let w = start(vec![model("a")], link);
        for _ in 0..2 {
            assert_eq!(failure(&w, ask("a")).0, ErrorCode::BackendUnavailable);
            assert_eq!(w.health.get(), ServeState::Fatal);
        }
        stop(w);
        assert_eq!(ops(&t.join().unwrap()), ["load a"]);
    }

    #[test]
    fn a_card_that_dies_beside_a_resident_model_is_not_retried() {
        let (link, t) = engine(|m| match m["op"].as_str().unwrap() {
            "load" if m["model"] == "b" => error("RuntimeError: HIP error", "fatal"),
            _ => usual(m),
        });
        let w = spawn(vec![model("a"), model("b")], None, false, true, link).unwrap();
        finished(&w, ask("a"));
        assert!(failure(&w, ask("b")).1.contains("HIP error"));
        assert_eq!(w.health.get(), ServeState::Fatal);
        stop(w);
        assert_eq!(ops(&t.join().unwrap()), ["load a", "generate a", "load b"]);
    }

    #[test]
    fn locked_ram_is_read_from_the_process_status() {
        assert_eq!(locked_ram("VmPin:\t 1 kB\nVmLck:\t  2048 kB\n"), 2 << 20);
        assert_eq!(locked_ram(""), 0);
    }

    #[test]
    fn a_lost_disk_is_fatal_io_and_the_server_keeps_answering() {
        let (link, t) = engine(|m| match m["op"].as_str().unwrap() {
            "generate" => error("OSError: expert 7: short read", "storage"),
            _ => usual(m),
        });
        let w = start(vec![model("a")], link);
        for _ in 0..2 {
            assert_eq!(failure(&w, ask("a")).0, ErrorCode::StorageUnavailable);
            assert_eq!(w.health.get(), ServeState::FatalIo);
        }
        until("not pending", || !w.health.pending());
        stop(w);
        assert_eq!(ops(&t.join().unwrap()), ["load a", "generate a"]);
    }

    #[test]
    fn three_different_prompts_out_of_memory_in_a_row_are_fatal() {
        let (link, t) = engine(|m| match m["op"].as_str().unwrap() {
            "generate" if m["max_tokens"] == 8 => error("OutOfMemoryError: no", "memory"),
            _ => usual(m),
        });
        let w = start(vec![model("a")], link);
        let big = |text: &str| {
            let mut body = ask("a");
            body["max_tokens"] = json!(8);
            body["messages"][0]["content"] = json!(text);
            body
        };
        for text in ["1", "2", "2", "2"] {
            failure(&w, big(text));
        }
        finished(&w, ask("a"));
        for text in ["1", "2"] {
            failure(&w, big(text));
        }
        assert_eq!(w.health.get(), ServeState::Healthy);
        assert!(collect(send(&w, big("3")).1).3.is_none());
        assert_eq!(w.health.get(), ServeState::Fatal);
        stop(w);
        t.join().unwrap();
    }

    #[test]
    fn a_lost_engine_is_fatal_and_leaves_nothing_pending() {
        let (link, theirs) = UnixStream::pair().unwrap();
        writeln!(&theirs, "{}", json!({"event": "ready"})).unwrap();
        drop(theirs);
        let w = start(vec![model("a")], link);
        assert_eq!(failure(&w, ask("a")).0, ErrorCode::BackendUnavailable);
        assert_eq!(w.health.get(), ServeState::Fatal);
        until("not pending", || !w.health.pending());
        stop(w);
    }

    #[test]
    fn an_engine_that_does_not_start_is_a_startup_error() {
        let (link, theirs) = UnixStream::pair().unwrap();
        drop(theirs);
        let e = spawn(vec![model("a")], None, false, false, link)
            .err()
            .unwrap();
        assert!(e.to_string().contains("did not start"), "{e}");
    }

    #[test]
    fn templates_that_need_special_tokens_are_refused() {
        let bare = json!({"model_type": "other"});
        let (_, plain) = folder("plain", bare.clone(), "{{ messages }}");
        assert_eq!(template(&plain.model_path).unwrap(), "{{ messages }}");
        let (_, eos) = folder("eos", bare.clone(), "{{ eos_token }}");
        assert!(template(&eos.model_path).is_err());
        let (_, bos) = folder("add-bos", bare, "{{ messages }}");
        std::fs::write(
            bos.model_path.join("tokenizer_config.json"),
            r#"{"add_bos_token": true}"#,
        )
        .unwrap();
        assert!(template(&bos.model_path).is_err());
    }

    #[test]
    fn idle_models_are_unloaded() {
        let (link, t) = engine(usual);
        let idle = Some(Duration::from_millis(50));
        let w = spawn(vec![model("a")], idle, true, false, link).unwrap();
        finished(&w, ask("a"));
        until("idle", || w.health.get() == ServeState::Idle);
        stop(w);
        assert_eq!(
            ops(&t.join().unwrap()),
            ["load a", "generate a", "unload a"]
        );
    }

    #[test]
    fn a_top_level_model_loads_at_start_and_its_failure_is_returned() {
        let (link, t) = engine(usual);
        let w = spawn(vec![model("a"), model("b")], None, true, false, link).unwrap();
        assert_eq!(
            (w.health.get(), w.health.loaded()),
            (ServeState::Healthy, Some(0))
        );
        stop(w);
        assert_eq!(t.join().unwrap().len(), 1);
        let (link, t) = engine(|_| error("no room", "memory"));
        let e = spawn(vec![model("a")], None, true, false, link)
            .err()
            .unwrap();
        assert!(e.to_string().contains("no room"), "{e}");
        t.join().unwrap();
    }

    #[test]
    fn coresident_models_stay_loaded_and_make_room_when_a_load_fails() {
        let loaded = AtomicUsize::new(0);
        // `c` loads only on an empty card.
        let (link, t) = engine(move |m| {
            match m["op"].as_str().unwrap() {
                "load" if m["model"] == "c" && loaded.load(Ordering::SeqCst) > 0 => {
                    return error("no room", "memory");
                }
                "load" => loaded.fetch_add(1, Ordering::SeqCst),
                "unload" => loaded.fetch_sub(1, Ordering::SeqCst),
                _ => 0,
            };
            usual(m)
        });
        let models = vec![model("a"), model("b"), model("c")];
        let w = spawn(models, None, false, true, link).unwrap();
        for (i, m) in [(0, "a"), (1, "b"), (0, "a"), (2, "c")] {
            finished(&w, ask(m));
            assert_eq!(w.health.loaded(), Some(i));
        }
        stop(w);
        assert_eq!(
            ops(&t.join().unwrap()),
            [
                "load a",
                "generate a",
                "load b",
                "generate b",
                "generate a",
                "load c",
                "unload a",
                "unload b",
                "load c",
                "generate c"
            ]
        );
        let (link, _theirs) = UnixStream::pair().unwrap();
        let mut a = model("a");
        a.1.ram_experts_gib = 1;
        assert!(spawn(vec![a], None, false, true, link).is_err());
    }

    #[test]
    fn the_worker_outlives_the_engines_cleanup() {
        let freed = Arc::new(AtomicBool::new(false));
        let (link, t) = engine(usual);
        let f = freed.clone();
        let on_exit = move || {
            // The socket is closed by now, or this would never return.
            t.join().unwrap();
            std::thread::sleep(Duration::from_millis(50));
            f.store(true, Ordering::SeqCst);
        };
        let w = spawn_exl3_worker(vec![model("a")], None, false, false, false, link, on_exit);
        let w = w.unwrap();
        finished(&w, ask("a"));
        stop(w);
        assert!(freed.load(Ordering::SeqCst));
    }

    #[test]
    fn qwen4_folders_use_golems_template() {
        let (link, t) = engine(usual);
        let q = folder("q", json!({"model_type": "qwen4_moe"}), "unused");
        let w = start(vec![q], link);
        finished(&w, ask("q"));
        stop(w);
        let prompt = t.join().unwrap()[1]["prompt"].as_str().unwrap().to_owned();
        assert!(prompt.contains("<|im_start|>user\nweather?"), "{prompt}");
    }
}
