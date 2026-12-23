//! §8.1 several served models: a request naming the unloaded one swaps it
//! in; idle unload drops the model and the next request reloads it.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use golem_engine::config::EngineConfig;
use golem_server::test_support::{test_engine_config, test_server_config};
use golem_server::{AppState, ServerConfig, TurnSinks, router, spawn_worker_models};
use http::Request;
use serde_json::{Value, json};
use tower::ServiceExt;

async fn app(idle: Option<Duration>) -> (axum::Router, golem_server::WorkerHandle) {
    app_with(
        idle,
        None,
        xtask::tiny_hybrid::cached_fixture(),
        test_engine_config(),
    )
    .await
}

async fn app_with(
    idle: Option<Duration>,
    release: Option<Duration>,
    hybrid_path: std::path::PathBuf,
    moe: EngineConfig,
) -> (axum::Router, golem_server::WorkerHandle) {
    let hybrid = EngineConfig {
        model_path: hybrid_path,
        n_ctx: 4096,
        snapshot_ram_bytes: None,
        ..Default::default()
    };
    let w = tokio::task::spawn_blocking(move || {
        spawn_worker_models(
            vec![("tiny-moe".into(), moe), ("tiny-hybrid".into(), hybrid)],
            idle,
            release,
            true,
            false,
            TurnSinks::default(),
        )
    })
    .await
    .unwrap()
    .expect("worker starts");
    let app = router(AppState {
        cfg: Arc::new(ServerConfig {
            models: vec!["tiny-moe".into(), "tiny-hybrid".into()],
            ..test_server_config()
        }),
        jobs: w.jobs.clone(),
        health: w.health.clone(),
    });
    (app, w)
}

/// Joins the worker so its sessions are freed before the process exits
/// (HIP teardown racing exit segfaults).
async fn close(w: golem_server::WorkerHandle) {
    tokio::task::spawn_blocking(move || w.shutdown(|| {}, Duration::from_secs(30)))
        .await
        .unwrap()
        .expect("worker joins");
}

async fn ask(app: &axum::Router, model: &str) -> (u16, Value) {
    let body = json!({"model": model, "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 4, "temperature": 0});
    let r = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let s = r.status().as_u16();
    let b = axum::body::to_bytes(r.into_body(), 1 << 22).await.unwrap();
    (s, serde_json::from_slice(&b).unwrap())
}

async fn health_model(app: &axum::Router) -> Value {
    let r = app
        .clone()
        .oneshot(Request::get("/health").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let b: Value =
        serde_json::from_slice(&axum::body::to_bytes(r.into_body(), 1 << 16).await.unwrap())
            .unwrap();
    b["model"].clone()
}

#[tokio::test(flavor = "multi_thread")]
async fn request_for_the_other_model_swaps_it_in() {
    let (app, w) = app(None).await;
    let (s, first) = ask(&app, "tiny-moe").await;
    assert_eq!(s, 200, "{first}");
    for m in ["tiny-hybrid", "tiny-moe"] {
        let (s, b) = ask(&app, m).await;
        assert_eq!(s, 200, "{b}");
        assert_eq!(b["model"], m);
    }
    let (_, again) = ask(&app, "tiny-moe").await;
    assert_eq!(
        again["choices"][0]["message"]["content"], first["choices"][0]["message"]["content"],
        "greedy output changed across a swap"
    );
    let r = app
        .clone()
        .oneshot(Request::get("/v1/models").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let b: Value =
        serde_json::from_slice(&axum::body::to_bytes(r.into_body(), 1 << 16).await.unwrap())
            .unwrap();
    let ids: Vec<&str> = b["data"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|m| m["id"].as_str())
        .collect();
    assert_eq!(ids, ["tiny-moe", "tiny-hybrid"]);
    let (s, b) = ask(&app, "nope").await;
    assert_eq!(
        (s, b["error"]["code"].as_str()),
        (400, Some("golem_model_mismatch"))
    );
    let msg = b["error"]["message"].as_str().unwrap_or_default();
    assert!(msg.contains("tiny-moe, tiny-hybrid"), "{b}");
    let r = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(json!({"messages": []}).to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let s = r.status().as_u16();
    let b: Value =
        serde_json::from_slice(&axum::body::to_bytes(r.into_body(), 1 << 16).await.unwrap())
            .unwrap();
    assert_eq!(
        (s, b["error"]["code"].as_str()),
        (400, Some("golem_model_mismatch"))
    );
    drop(app);
    close(w).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn idle_unload_starts_empty_and_reloads_on_request() {
    let (app, w) = app(Some(Duration::from_millis(300))).await;
    assert_eq!(w.health.get().as_str(), "idle");
    assert_eq!(health_model(&app).await, Value::Null);
    let (s, b) = ask(&app, "tiny-hybrid").await;
    assert_eq!((s, b["model"].as_str()), (200, Some("tiny-hybrid")), "{b}");
    assert_eq!(w.health.get().as_str(), "healthy");
    assert_eq!(health_model(&app).await, "tiny-hybrid");
    wait_idle(&w).await;
    assert_eq!(health_model(&app).await, Value::Null);
    let (s, b) = ask(&app, "tiny-moe").await;
    assert_eq!((s, b["model"].as_str()), (200, Some("tiny-moe")), "{b}");
    drop(app);
    close(w).await;
}

async fn metric_opt(app: &axum::Router, name: &str) -> Option<f64> {
    let r = app
        .clone()
        .oneshot(Request::get("/metrics").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let b = axum::body::to_bytes(r.into_body(), 1 << 22).await.unwrap();
    String::from_utf8(b.to_vec())
        .unwrap()
        .lines()
        .find_map(|l| l.strip_prefix(name)?.strip_prefix(' ')?.parse().ok())
}

async fn metric(app: &axum::Router, name: &str) -> f64 {
    metric_opt(app, name)
        .await
        .unwrap_or_else(|| panic!("metric {name} missing"))
}

/// Long enough that the reloaded model is not unloaded again (resetting the
/// metrics) before the test reads them.
const REUSE_IDLE: Duration = Duration::from_millis(1500);

/// The unload runs on the worker thread after `idle`; poll, never sleep.
async fn wait_for(what: &str, mut ok: impl AsyncFnMut() -> bool) {
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    while !ok().await {
        assert!(std::time::Instant::now() < deadline, "timed out: {what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

async fn wait_idle(w: &golem_server::WorkerHandle) {
    wait_for("health idle", async || w.health.get().as_str() == "idle").await;
}

async fn turn(app: &axum::Router, model: &str, messages: Value) -> Value {
    let body = json!({"model": model, "messages": messages,
        "max_tokens": 4, "temperature": 0});
    let r = app
        .clone()
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(r.status().as_u16(), 200);
    let b = axum::body::to_bytes(r.into_body(), 1 << 22).await.unwrap();
    serde_json::from_slice::<Value>(&b).unwrap()
}

/// First turn on tiny-hybrid, then the conversation extended by one message.
async fn first_turn(app: &axum::Router) -> Value {
    let first = turn(
        app,
        "tiny-hybrid",
        json!([{"role": "user", "content": "hi there"}]),
    )
    .await;
    let said = first["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    json!([
        {"role": "user", "content": "hi there"},
        {"role": "assistant", "content": said},
        {"role": "user", "content": "and again"},
    ])
}

/// Hits as published by the worker, which lags the response by a loop pass
/// (and omits the series until the reloaded session first publishes): waits
/// for the series and for `at_least`, or returns what settled by the deadline.
async fn snapshot_hits(app: &axum::Router, at_least: f64) -> f64 {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    loop {
        let hits = metric_opt(app, "golem_state_snapshot_hits_total").await;
        if hits.is_some_and(|h| h >= at_least) || std::time::Instant::now() >= deadline {
            return hits.unwrap_or(f64::NAN);
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn idle_unload_keeps_snapshots_for_the_reload() {
    let (app, w) = app(Some(REUSE_IDLE)).await;
    let second = first_turn(&app).await;
    wait_idle(&w).await;
    assert!(
        metric(&app, "golem_locked_ram_bytes").await > 0.0,
        "parked arena not reported while idle"
    );
    turn(&app, "tiny-hybrid", second).await;
    assert_eq!(snapshot_hits(&app, 1.0).await, 1.0);
    assert_eq!(
        metric(&app, "golem_state_snapshot_restore_failures_total").await,
        0.0
    );
    drop(app);
    close(w).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn changed_model_file_drops_the_parked_cache() {
    let dir = std::env::temp_dir().join(format!("golem-park-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let first = xtask::tiny_hybrid::cached_fixture();
    let shards = golem_gguf::shards(&first).unwrap();
    assert!(shards.len() > 1, "precondition: split fixture");
    let copies: Vec<_> = shards
        .iter()
        .map(|p| {
            let to = dir.join(p.file_name().unwrap());
            std::fs::copy(p, &to).unwrap();
            to
        })
        .collect();
    let copy = copies[0].clone();
    let (app, w) = app_with(Some(REUSE_IDLE), None, copy, test_engine_config()).await;
    let second = first_turn(&app).await;
    wait_idle(&w).await;
    assert!(metric(&app, "golem_locked_ram_bytes").await > 0.0);
    // Only the last shard changes: every shard is part of the identity.
    let f = std::fs::File::options()
        .write(true)
        .open(copies.last().unwrap())
        .unwrap();
    f.set_modified(std::time::SystemTime::now() + Duration::from_secs(5))
        .unwrap();
    drop(f);
    turn(&app, "tiny-hybrid", second).await;
    assert_eq!(
        snapshot_hits(&app, 0.0).await,
        0.0,
        "stale cache was reused"
    );
    drop(app);
    close(w).await;
    let _ = std::fs::remove_dir_all(dir);
}

struct RmDir(std::path::PathBuf);

impl Drop for RmDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn file_replaced_while_resident_drops_the_parked_cache() {
    let dir = std::env::temp_dir().join(format!("golem-park-live-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let _guard = RmDir(dir.clone());
    let copies: Vec<_> = golem_gguf::shards(&xtask::tiny_hybrid::cached_fixture())
        .unwrap()
        .iter()
        .map(|p| {
            let to = dir.join(p.file_name().unwrap());
            std::fs::copy(p, &to).unwrap();
            to
        })
        .collect();
    let (app, w) = app_with(
        Some(REUSE_IDLE),
        None,
        copies[0].clone(),
        test_engine_config(),
    )
    .await;
    let second = first_turn(&app).await;
    let f = std::fs::File::options()
        .write(true)
        .open(copies.last().unwrap())
        .unwrap();
    f.set_modified(std::time::SystemTime::now() + Duration::from_secs(5))
        .unwrap();
    drop(f);
    wait_idle(&w).await;
    turn(&app, "tiny-hybrid", second).await;
    assert_eq!(
        snapshot_hits(&app, 0.0).await,
        0.0,
        "cache built from the old file was reused"
    );
    drop(app);
    close(w).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn swap_to_another_model_drops_the_parked_cache() {
    let moe = EngineConfig {
        snapshot_ram_bytes: Some(0),
        ..test_engine_config()
    };
    let (app, w) = app_with(
        Some(REUSE_IDLE),
        None,
        xtask::tiny_hybrid::cached_fixture(),
        moe,
    )
    .await;
    first_turn(&app).await;
    wait_idle(&w).await;
    assert!(metric(&app, "golem_locked_ram_bytes").await > 0.0);
    let (s, b) = ask(&app, "tiny-moe").await;
    assert_eq!(s, 200, "{b}");
    assert_eq!(
        metric(&app, "golem_locked_ram_bytes").await,
        0.0,
        "the other model's cache is still locked beside tiny-moe"
    );
    drop(app);
    close(w).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn release_timeout_frees_the_parked_cache() {
    let (app, w) = app_with(
        Some(REUSE_IDLE),
        Some(Duration::from_millis(2500)),
        xtask::tiny_hybrid::cached_fixture(),
        test_engine_config(),
    )
    .await;
    let second = first_turn(&app).await;
    wait_idle(&w).await;
    wait_for("parked cache released", async || {
        metric(&app, "golem_locked_ram_bytes").await == 0.0
    })
    .await;
    turn(&app, "tiny-hybrid", second).await;
    assert_eq!(
        snapshot_hits(&app, 0.0).await,
        0.0,
        "released cache was reused"
    );
    drop(app);
    close(w).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn idle_unload_serves_parallel_2_and_unloads_when_all_slots_free() {
    let w = tokio::task::spawn_blocking(|| {
        spawn_worker_models(
            vec![(
                "tiny-moe".into(),
                EngineConfig {
                    parallel: 2,
                    ..test_engine_config()
                },
            )],
            Some(Duration::from_millis(300)),
            None,
            true,
            false,
            TurnSinks::default(),
        )
    })
    .await
    .unwrap()
    .expect("idle unload accepts parallel 2");
    let app = router(AppState {
        cfg: Arc::new(ServerConfig {
            models: vec!["tiny-moe".into()],
            ..test_server_config()
        }),
        jobs: w.jobs.clone(),
        health: w.health.clone(),
    });
    assert_eq!(w.health.get().as_str(), "idle");
    let (a, b) = tokio::join!(ask(&app, "tiny-moe"), ask(&app, "tiny-moe"));
    for (s, b) in [a, b] {
        assert_eq!((s, b["model"].as_str()), (200, Some("tiny-moe")), "{b}");
    }
    wait_idle(&w).await;
    assert_eq!(w.health.loaded(), None);
    let (s, b) = ask(&app, "tiny-moe").await;
    assert_eq!((s, b["model"].as_str()), (200, Some("tiny-moe")), "{b}");
    drop(app);
    close(w).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn parallel_2_models_hold_swap_job_until_slots_drain() {
    let two = EngineConfig {
        parallel: 2,
        ..test_engine_config()
    };
    let hybrid = EngineConfig {
        model_path: xtask::tiny_hybrid::cached_fixture(),
        n_ctx: 4096,
        parallel: 2,
        ..Default::default()
    };
    let w = tokio::task::spawn_blocking(move || {
        spawn_worker_models(
            vec![("tiny-moe".into(), two), ("tiny-hybrid".into(), hybrid)],
            None,
            None,
            true,
            false,
            TurnSinks::default(),
        )
    })
    .await
    .unwrap()
    .expect("several models accept parallel 2");
    let app = router(AppState {
        cfg: Arc::new(ServerConfig {
            models: vec!["tiny-moe".into(), "tiny-hybrid".into()],
            ..test_server_config()
        }),
        jobs: w.jobs.clone(),
        health: w.health.clone(),
    });
    let (a, b, c) = tokio::join!(
        ask(&app, "tiny-moe"),
        ask(&app, "tiny-hybrid"),
        ask(&app, "tiny-moe")
    );
    for (s, b, m) in [
        (a.0, a.1, "tiny-moe"),
        (b.0, b.1, "tiny-hybrid"),
        (c.0, c.1, "tiny-moe"),
    ] {
        assert_eq!((s, b["model"].as_str()), (200, Some(m)), "{b}");
    }
    // The worker clears its in-flight set on the loop pass after `Done`.
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while w.health.pending() {
        assert!(std::time::Instant::now() < deadline, "worker never settled");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    drop(app);
    close(w).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn coresident_models_stay_loaded_across_switches() {
    let hybrid = EngineConfig {
        model_path: xtask::tiny_hybrid::cached_fixture(),
        n_ctx: 4096,
        ..Default::default()
    };
    let base = golem_engine::p3_glue::live_sessions();
    let w = tokio::task::spawn_blocking(move || {
        spawn_worker_models(
            vec![
                ("tiny-moe".into(), test_engine_config()),
                ("tiny-hybrid".into(), hybrid),
            ],
            None,
            None,
            true,
            true,
            TurnSinks::default(),
        )
    })
    .await
    .unwrap()
    .expect("worker starts");
    let app = router(AppState {
        cfg: Arc::new(ServerConfig {
            models: vec!["tiny-moe".into(), "tiny-hybrid".into()],
            ..test_server_config()
        }),
        jobs: w.jobs.clone(),
        health: w.health.clone(),
    });
    for m in ["tiny-moe", "tiny-hybrid", "tiny-moe", "tiny-hybrid"] {
        let (s, b) = ask(&app, m).await;
        assert_eq!((s, b["model"].as_str()), (200, Some(m)), "{b}");
    }
    assert_eq!(
        golem_engine::p3_glue::live_sessions(),
        base + 2,
        "both stay resident"
    );
    drop(app);
    close(w).await;
}
