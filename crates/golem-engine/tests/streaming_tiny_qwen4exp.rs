//! Streaming/placement smoke test for qwen4exp (Qwen4-35B-A3B arch) on the
//! HIP substrate through the engine-registered hooks: lazy expert planes, a
//! device budget below one layer's expert planes (K + 1 = 3 slab slots of a
//! 16-expert layer), lookahead prediction nodes firing on every edge, every
//! expert `MUL_MAT_ID` placed on the GPU, and a second chat turn restored
//! from the turn-1 snapshot. It does not observe
//! tiers. Missing preconditions fail.
//!
//! Real target: Qwen4-35B-A3B UD-Q4_K_XL, 40 MoE layers x 256 experts x 3
//! planes (30 gated-delta-net + 10 QSA attention, 4-stream hyper-connection
//! residual), 2 x 589,824 (Q4_K gate/up) + 720,896 (Q5_K down) = 1,900,544 B
//! per expert x 40 = 76.0 MB per slot, (K + 1) x 76.0 MB = 0.68 GB of slabs
//! vs 24 GiB VRAM; the fixture is 4 MoE layers (2 + 2) x 16
//! experts x 3 planes with the real file's merged hc/qkv-gate/beta-alpha
//! weights, which the lookahead nodes read through.
#![cfg(feature = "hip-tests")]
mod common;

use common::offload::{offload_config, require_process_per_test};
use golem_engine::config::{EngineConfig, PrefetchMode};
use golem_engine::session::{ChatTurn, Session, expert_placement};
use xtask::tiny_qwen4exp::dims::{N_EXPERT, N_EXPERT_USED, N_LAYER};
use xtask::tiny_qwen4exp::layer_expert_bytes;

const K: u32 = N_EXPERT_USED;
const N_CTX: u32 = 512;

fn config(facts: &golem_plan::ModelFacts) -> EngineConfig {
    EngineConfig {
        model_path: xtask::tiny_qwen4exp::cached_fixture(),
        // Turn 2 re-renders the Qwen wrapper plus turn 1's output.
        n_ctx: N_CTX,
        ram_experts_gib: 1,
        device_cache_experts: K,
        async_h2d: true,
        prefetch: PrefetchMode::Read,
        prefetch_lookahead: 1,
        n_predict: 24,
        ignore_eos: true,
        snapshot_ram_bytes: Some(
            golem_plan::snapshot_bytes(facts.rs_bytes, facts.kv_per_token, u64::from(N_CTX)) * 4,
        ),
        ..offload_config()
    }
}

#[test]
fn qwen4exp_streams_experts_with_lookahead_on_gpu() {
    require_process_per_test();
    let facts = golem_plan::ModelFacts::from_gguf(&xtask::tiny_qwen4exp::cached_fixture())
        .expect("fixture facts");
    assert_eq!(facts.n_expert, N_EXPERT);
    assert_eq!(facts.sparse_attn_layers, 2);
    // 2 GDN layers x (3 x (256 + 2 x 2 x 128) + 128 x 256) x 4 B.
    assert_eq!(facts.rs_bytes, 280_576);

    let cfg = config(&facts);
    let before = expert_placement();
    let mut s = Session::new(&cfg).expect("pooled qwen4exp session");
    let mut out = String::new();
    s.chat_turn(
        &[ChatTurn {
            role: "user",
            content: "the quick brown fox",
        }],
        &mut |p| out.push_str(p),
    )
    .expect("decode");
    assert!(!out.trim().is_empty(), "decode produced no output");
    let after = expert_placement();
    assert!(
        after.on_cpu == before.on_cpu && after.on_gpu > before.on_gpu,
        "every expert MUL_MAT_ID must be GPU-assigned: {before:?} -> {after:?}"
    );

    let (slab_res, _) = s.device_cache_resident_bytes().expect("pool on");
    let per_slot = facts.slab_bytes_per_expert();
    let one_layer = (0..N_LAYER)
        .map(|l| u64::from(N_EXPERT) * layer_expert_bytes(l))
        .min()
        .expect("layers");
    assert_eq!(per_slot, (0..N_LAYER).map(layer_expert_bytes).sum::<u64>());
    assert!(
        slab_res > 0
            && slab_res <= (u64::from(K) + 1) * per_slot + (1 << 20)
            && slab_res < one_layer,
        "device budget must stay below one layer's planes: slab {slab_res} B, \
         {per_slot} B per slot, {one_layer} B per layer"
    );

    let p = s.prefetch_stats().expect("prefetch on");
    // Three edges (blk0 -> 1, 1 -> 2, 2 -> 3) each book the target layer's K
    // routed ids per single-token decode step; n_predict tokens take at least
    // n_predict - 1 decode steps after prefill.
    let min_routed = 3 * u64::from(K) * u64::from(cfg.n_predict - 1);
    assert!(
        p.predicted_routed >= min_routed,
        "lookahead prediction nodes must fire every decode step (>= {min_routed}): {p}"
    );

    // Second turn on the same session. Qwen4's compact template re-renders
    // turn 1 unchanged, so the stored prefix restores (observed: hits 1,
    // misses 1). A miss here means the keying or template changed.
    let mut out2 = String::new();
    s.chat_turn(
        &[
            ChatTurn {
                role: "user",
                content: "the quick brown fox",
            },
            ChatTurn {
                role: "assistant",
                content: &out,
            },
            ChatTurn {
                role: "user",
                content: "and again",
            },
        ],
        &mut |p| out2.push_str(p),
    )
    .expect("second turn");
    assert!(!out2.trim().is_empty(), "second turn produced no output");
    let after2 = expert_placement();
    assert_eq!(
        after2.on_cpu, before.on_cpu,
        "every expert MUL_MAT_ID must be GPU-assigned: {before:?} -> {after2:?}"
    );
    let snap = s.snapshot_stats().expect("snapshots on");
    assert!(
        snap.hits == 1 && snap.restore_failures == 0,
        "expected a clean snapshot hit on turn 2: {snap:?}"
    );
}
