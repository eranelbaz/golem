//! T3 for EXL3 experts on the HIP substrate through the engine-registered
//! hooks: logits do not depend on what the device cache holds, and a slab step
//! that goes wrong fails the turn instead of computing with other weights.
#![cfg(feature = "hip-tests")]
#![allow(unsafe_code)]
mod common;

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use golem_engine::config::{DeviceWait, EngineConfig};
use golem_engine::{ChatTurn, SamplingParams, Scheduler, Session, SlotEvent, SlotJob, TurnRequest};
use golem_llama_sys::raw;

const STEPS: u32 = 48;
const N_EXPERT: u32 = xtask::tiny_hybrid::dims::N_EXPERT;
const PROMPT: &str = "one two three four five six seven eight";

fn config(k: u32) -> EngineConfig {
    let off = common::offload::offload_config();
    EngineConfig {
        model_path: xtask::tiny_exl3::cached_fixture(),
        n_gpu_layers: off.n_gpu_layers,
        cpu_moe_layers: off.cpu_moe_layers,
        ram_experts_gib: 1,
        device_cache_experts: k,
        n_predict: STEPS + 1,
        ignore_eos: true,
        n_ctx: 512,
        ..EngineConfig::default()
    }
}

fn scheduler(cfg: &EngineConfig) -> Scheduler {
    common::offload::require_process_per_test();
    Scheduler::new(Session::new(cfg).expect("hip session")).unwrap()
}

/// Runs one greedy turn: its sampled logits rows, or the failure.
fn turn(sch: &mut Scheduler, prompt: &str) -> Result<Vec<f32>, String> {
    let msg = [ChatTurn {
        role: "user",
        content: prompt,
    }];
    let rendered = sch.session().render(&TurnRequest::new(&msg)).unwrap();
    let tokens = sch.tokenize(&rendered.prompt).unwrap();
    sch.session().record_logits_for_test();
    sch.admit(SlotJob {
        tokens,
        sampling: SamplingParams::default(),
        max_tokens: Some(STEPS),
        stop: Vec::new(),
        cancel: Arc::new(AtomicBool::new(false)),
        rendered: Some(rendered),
    })
    .ok()
    .expect("free slot");
    let mut failed = None;
    while sch
        .step(&mut |_, e| {
            if let SlotEvent::Failed(e) = e {
                failed = Some(e.to_string());
            }
        })
        .expect("step")
    {}
    let logits = sch.session().take_logits_for_test();
    failed.map_or(Ok(logits), Err)
}

/// Same tokens (greedy, so the same argmax rows) and logits within NMSE 1e-6.
fn assert_same(got: &[f32], want: &[f32], what: &str) {
    assert!(!want.is_empty() && want.iter().all(|x| x.is_finite()));
    assert_eq!(got.len(), want.len(), "{what}");
    let n_vocab = want.len() / STEPS as usize;
    let argmax = |row: &[f32]| (0..row.len()).max_by(|&a, &b| row[a].total_cmp(&row[b]));
    for (g, w) in got.chunks(n_vocab).zip(want.chunks(n_vocab)) {
        assert_eq!(argmax(g), argmax(w), "{what}");
    }
    let err: f64 = got
        .iter()
        .zip(want)
        .map(|(a, b)| f64::from(a - b).powi(2))
        .sum();
    let norm: f64 = want.iter().map(|b| f64::from(*b).powi(2)).sum();
    assert!(err / norm <= 1e-6, "{what}: NMSE {}", err / norm);
}

#[test]
fn cache_states_agree() {
    let mut sch = scheduler(&config(N_EXPERT));
    let cold = turn(&mut sch, PROMPT).unwrap();
    let before = sch.session().device_cache_stats().unwrap();
    let hot = turn(&mut sch, PROMPT).unwrap();
    let after = sch.session().device_cache_stats().unwrap();
    assert!(
        after.bytes_skipped > before.bytes_skipped,
        "precondition: cache hits"
    );
    assert_same(&hot, &cold, "hot");
    drop(sch);

    let mut sch = scheduler(&config(4));
    turn(&mut sch, "zebra quilt 9 9 9 violet").unwrap();
    assert_same(
        &turn(&mut sch, PROMPT).unwrap(),
        &cold,
        "K = 4, other slot order",
    );
    drop(sch);

    let mut sch = scheduler(&config(2));
    assert_same(&turn(&mut sch, PROMPT).unwrap(), &cold, "K = 2");
    let s = sch.session();
    assert!(
        s.device_cache_stats().unwrap().evictions > 0,
        "precondition: evictions"
    );
    assert!(s.expert_mul_mat_id_on_gpu() > 0);
    assert_eq!(s.expert_mul_mat_id_off_gpu(), 0);
}

#[test]
fn pool_matches_no_pool() {
    let no_pool = EngineConfig {
        ram_experts_gib: 0,
        ..config(0)
    };
    // The pooled session first: the first load sets the op-offload threshold.
    let pooled = turn(&mut scheduler(&config(2)), PROMPT).unwrap();
    let want = turn(&mut scheduler(&no_pool), PROMPT).unwrap();
    assert_same(&pooled, &want, "pool");
}

/// The two other copy paths: the copy stream, and the device-side landed wait.
#[test]
fn async_copies_agree() {
    let want = turn(&mut scheduler(&config(2)), PROMPT).unwrap();
    for device_wait in [DeviceWait::Off, DeviceWait::Kernel] {
        let mut sch = scheduler(&EngineConfig {
            async_h2d: true,
            device_wait,
            ..config(2)
        });
        assert_same(&turn(&mut sch, PROMPT).unwrap(), &want, "async");
        let (served, _) = sch.session().p3_hooks().unwrap().device_wait_stats();
        assert_eq!(served > 0, device_wait != DeviceWait::Off, "precondition");
    }
}

#[test]
fn prefill_stream_is_off() {
    let mut sch = scheduler(&EngineConfig {
        prefill_stream: true,
        ..config(2)
    });
    turn(&mut sch, PROMPT).unwrap();
    let s = sch.session();
    assert!(!s.prefill_streaming());
    let (_, stream_bytes) = s.device_cache_resident_bytes().unwrap();
    assert_eq!(stream_bytes, 0);
    assert_eq!(s.device_cache_stats().unwrap().stream_copies, 0);
}

/// The fault stays armed through the scheduler's one retry; the turn after it
/// is cleared must not see a slot the failed computes left behind.
fn fails_then_recovers(fault: u32) {
    let mut sch = scheduler(&config(2));
    let want = turn(&mut sch, PROMPT).unwrap();
    let ctx = sch.session().p3_hooks().unwrap().ctx_ptr();
    let blk = xtask::tiny_hybrid::dims::N_LAYER_DENSE_LEAD as i32;
    // SAFETY: the session's live ctx, between computes.
    let arm = |fault: u32| unsafe { raw::golem_inject_plane_fault(ctx, fault as i32, blk, 2) };
    arm(fault);
    let failure = turn(&mut sch, PROMPT);
    let fired = arm(raw::GOLEM_PLANE_FAULT_NONE);
    assert!(failure.is_err(), "the turn did not fail");
    assert_eq!(fired, 2, "one compute and its retry");
    assert_same(&turn(&mut sch, PROMPT).unwrap(), &want, "after the fault");
}

#[test]
fn bad_slot_fails_the_turn() {
    fails_then_recovers(raw::GOLEM_PLANE_FAULT_BAD_SLOT);
}

#[test]
fn missed_redirect_fails_the_turn() {
    fails_then_recovers(raw::GOLEM_PLANE_FAULT_HIDDEN);
}
