//! One set of tests for every engine: the traits prove that a feature exists,
//! these that it behaves the same.

use serde_json::{Value, json};

use super::exl3::tests::{done, engine, model, until, usual};
use super::*;

/// Starts a worker serving `names`; a model called `broken` does not load.
type Start = fn(&[&str], Option<Duration>, TestHooks) -> WorkerHandle;

fn health(hooks: TestHooks) -> HealthState {
    HealthState {
        hooks,
        ..HealthState::new()
    }
}

fn llama(names: &[&str], idle: Option<Duration>, hooks: TestHooks) -> WorkerHandle {
    let models = names
        .iter()
        .map(|n| {
            let mut cfg = crate::test_engine_config();
            if *n == "broken" {
                cfg.model_path = "/nonexistent/m.gguf".into();
            }
            (n.to_string(), cfg)
        })
        .collect();
    let n = names.len();
    spawn(
        move |h| Ok(LlamaEngine::new(n, None, h)),
        models,
        idle,
        false,
        false,
        health(hooks),
        TurnSinks::default(),
    )
    .unwrap()
}

/// On a scripted Python end that ends the answer to `count` only when told to.
fn exl3(names: &[&str], idle: Option<Duration>, hooks: TestHooks) -> WorkerHandle {
    let (link, _) = engine(|m: &Value| match m["op"].as_str().unwrap() {
        "generate" if m["prompt"].as_str().unwrap().contains("count") => {
            vec![json!({"event": "text", "text": "1 "}); 20]
        }
        "cancel" => vec![done("cancelled")],
        _ => usual(m),
    });
    let models = names
        .iter()
        .map(|n| {
            let (name, mut cfg) = model(n);
            if *n == "broken" {
                cfg.model_path = "/nonexistent/exl3".into();
            }
            (name, cfg)
        })
        .collect();
    exl3::start(
        models,
        idle,
        false,
        false,
        false,
        link,
        || {},
        health(hooks),
        Box::new(|_| (0, 0)),
    )
    .unwrap()
}

macro_rules! for_all_engines {
    ($($test:ident)*) => {
        mod gguf { $(#[test] fn $test() { super::$test(super::llama) })* }
        mod exl3_ { $(#[test] fn $test() { super::$test(super::exl3) })* }
    };
}

for_all_engines! {
    a_request_for_another_model_switches
    a_cancelled_request_leaves_the_next_one_alone
    a_slow_client_gets_an_error
    a_queued_request_is_answered_during_the_drain
    a_queued_request_is_refused_when_the_drain_ends
    an_idle_model_is_unloaded_and_loads_again
    a_failed_load_answers_every_waiting_request
    a_panic_ends_the_worker
}

fn send(
    w: &WorkerHandle,
    model: &str,
    content: &str,
    capacity: usize,
) -> (Arc<AtomicBool>, tokio::sync::mpsc::Receiver<Event>) {
    let (events, rx) = tokio::sync::mpsc::channel(capacity);
    let cancel = Arc::new(AtomicBool::new(false));
    let req = json!({"model": model, "messages": [{"role": "user", "content": content}],
        "max_tokens": if content == "count" { 2000 } else { 4 }, "temperature": 0});
    w.health.queued.fetch_add(1, Ordering::SeqCst);
    let job = Job {
        req: serde_json::from_value(req).unwrap(),
        cancel: cancel.clone(),
        events,
        reasoning: ReasoningMode::Inline,
        parity: None,
    };
    assert!(w.jobs.send(job).is_ok());
    (cancel, rx)
}

fn end(mut rx: tokio::sync::mpsc::Receiver<Event>) -> Option<Event> {
    while let Some(e) = rx.blocking_recv() {
        if matches!(e, Event::Done(_) | Event::Failed(_)) {
            return Some(e);
        }
    }
    None
}

fn answered(w: &WorkerHandle, model: &str) {
    let e = end(send(w, model, "hi", EVENT_CAPACITY).1);
    assert!(matches!(e, Some(Event::Done(_))), "{e:?}");
}

/// A request that is being answered.
fn running(w: &WorkerHandle) -> (Arc<AtomicBool>, tokio::sync::mpsc::Receiver<Event>) {
    let (cancel, mut rx) = send(w, "a", "count", 4096);
    let e = rx.blocking_recv();
    assert!(matches!(e, Some(Event::Text(_))), "{e:?}");
    (cancel, rx)
}

fn code(e: Option<Event>) -> ErrorCode {
    match e {
        Some(Event::Failed(e)) => e.error.code,
        e => panic!("expected a failure, got {e:?}"),
    }
}

fn stop(w: WorkerHandle) {
    let h = w.health.clone();
    w.shutdown(|| h.begin_drain(), Duration::from_secs(30))
        .unwrap();
    assert!(!h.pending());
}

fn a_request_for_another_model_switches(start: Start) {
    let w = start(&["a", "b"], None, TestHooks::default());
    assert_eq!(
        (w.health.get(), w.health.loaded()),
        (ServeState::Idle, None)
    );
    for (i, m) in [(0, "a"), (1, "b"), (0, "a")] {
        answered(&w, m);
        assert_eq!(
            (w.health.get(), w.health.loaded()),
            (ServeState::Healthy, Some(i))
        );
    }
    stop(w);
}

fn a_cancelled_request_leaves_the_next_one_alone(start: Start) {
    let w = start(&["a"], None, TestHooks::slow_decode(5));
    let (cancel, rx) = running(&w);
    let start = Instant::now();
    cancel.store(true, Ordering::SeqCst);
    let e = end(rx);
    // 2000 tokens at 5 ms each take 10 s.
    assert!(start.elapsed() < Duration::from_secs(5), "cut short");
    assert!(
        matches!(e, Some(Event::Done(o)) if o.finish == FinishReason::Cancelled),
        "{e:?}"
    );
    answered(&w, "a");
    stop(w);
}

fn a_slow_client_gets_an_error(start: Start) {
    let w = start(&["a"], None, TestHooks::default());
    // The reserved terminal event takes the only place.
    let (_, rx) = send(&w, "a", "count", 1);
    assert_eq!(code(end(rx)), ErrorCode::BackendUnavailable);
    answered(&w, "a");
    stop(w);
}

fn a_queued_request_is_answered_during_the_drain(start: Start) {
    let w = start(&["a"], None, TestHooks::slow_decode(5));
    let (cancel, rx) = running(&w);
    let (_, queued) = send(&w, "a", "hi", EVENT_CAPACITY);
    w.health.set(ServeState::Draining);
    cancel.store(true, Ordering::SeqCst);
    assert!(matches!(end(rx), Some(Event::Done(_))));
    assert!(matches!(end(queued), Some(Event::Done(_))));
    stop(w);
}

fn a_queued_request_is_refused_when_the_drain_ends(start: Start) {
    let w = start(&["a"], None, TestHooks::slow_decode(5));
    let (_, rx) = running(&w);
    let (_, queued) = send(&w, "a", "hi", EVENT_CAPACITY);
    w.health.begin_drain();
    assert_eq!(code(end(rx)), ErrorCode::Busy);
    assert_eq!(code(end(queued)), ErrorCode::Busy);
    stop(w);
}

fn an_idle_model_is_unloaded_and_loads_again(start: Start) {
    let w = start(
        &["a"],
        Some(Duration::from_millis(50)),
        TestHooks::default(),
    );
    for _ in 0..2 {
        answered(&w, "a");
        until("unloaded", || {
            w.health.get() == ServeState::Idle && w.health.loaded().is_none()
        });
    }
    stop(w);
}

fn a_failed_load_answers_every_waiting_request(start: Start) {
    let w = start(&["a", "broken"], None, TestHooks::slow_decode(5));
    let (cancel, rx) = running(&w);
    let waiting: Vec<_> = (0..3)
        .map(|_| send(&w, "broken", "hi", EVENT_CAPACITY).1)
        .collect();
    cancel.store(true, Ordering::SeqCst);
    assert!(end(rx).is_some());
    for rx in waiting {
        assert_eq!(code(end(rx)), ErrorCode::BackendUnavailable);
    }
    answered(&w, "a");
    stop(w);
}

fn a_panic_ends_the_worker(start: Start) {
    let w = start(&["a"], None, TestHooks::panic_after_first_token());
    let (_, rx) = send(&w, "a", "count", EVENT_CAPACITY);
    assert!(end(rx).is_none(), "the stream closes without an answer");
    assert_eq!(w.health.get(), ServeState::Fatal);
    w.shutdown(|| {}, Duration::from_secs(30)).unwrap();
}
