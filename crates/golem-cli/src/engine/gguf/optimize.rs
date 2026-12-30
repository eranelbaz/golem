//! What `golem optimize` sweeps, checks and measures through llama.cpp.

use std::error::Error;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

use golem_engine::config::EngineConfig;
use golem_engine::session::{ChatTurn, Session};

use super::config::engine_config;
use super::{GgufEngine, explicit_cache_bytes};
use crate::engine::Engine as _;
use crate::optimize::{
    MAX_WARMUP, Measured, OptimizeArgs, PREFILL_RUNS, PROMPTS, Pass, RUNS, STEADY_PP, Sweep, apply,
    evict, long_prompt, metrics, parse_axes, percentile,
};
use crate::profile::{self, Axis, Knobs};

/// VRAM a prefill-ubatch candidate must leave unplanned on the whole card, so
/// that other GPU clients (the desktop) do not push it into OOM.
const MIN_UBATCH_HEADROOM: u64 = 1200 << 20;

pub(super) fn sweep(
    args: &OptimizeArgs,
    model: &Path,
    layers: &crate::config::Layers<'_>,
) -> Result<Sweep, Box<dyn Error>> {
    let mach = machine();
    let (config, requested_snapshot) =
        engine_config(&args.engine, model, 1, layers, engine_ram_free(args, &mach))?;
    let facts = config.model_facts.ok_or("model facts unresolved")?;
    let axes = match &args.axes {
        Some(s) => parse_axes(s)?,
        None => default_axes(&config, &facts, &mach),
    };
    let model_name = model
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(Sweep {
        ubatch: effective_ubatch(&config),
        config,
        requested_snapshot,
        mach,
        axes,
        model_name,
    })
}

pub(super) fn check_candidate(
    config: &EngineConfig,
    mach: &golem_plan::Machine,
    k: &Knobs,
) -> Result<(), Box<dyn Error>> {
    let facts = config.model_facts.ok_or("model facts unresolved")?;
    let base = plan_for(config, &facts, mach, &Knobs::default());
    plan_check(config, &facts, mach, k, &base)?;
    println!("plan ok: {}", serde_json::to_string(k)?);
    Ok(())
}

/// RAM reading for `engine_config`'s fit. Under the debug-only tight-budget
/// seam the fit must not judge the host: the seam's machine is defined by the
/// planned bytes and is enforced at admission, so the fit sees an
/// always-sufficient reading and the planned pool stays verbatim.
#[cfg_attr(not(debug_assertions), allow(unused_variables))]
fn engine_ram_free(args: &OptimizeArgs, mach: &golem_plan::Machine) -> u64 {
    #[cfg(debug_assertions)]
    if args.test_tight_budget {
        return 1 << 40;
    }
    mach.ram_free
}

/// This machine from sysfs/sysinfo — the parent never starts a HIP runtime.
fn machine() -> golem_plan::Machine {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    golem_plan::Machine {
        vram_total: profile::sysfs_vram().map_or(24 << 30, |(_, t)| t),
        ram_total: sys.total_memory(),
        ram_free: sys.available_memory(),
        rocm_overhead: golem_plan::ROCM_OVERHEAD,
    }
}

/// The context ubatch the engine runs `config` at: the streamed prefill
/// ubatch (0 = 2048), else `batch_tokens` (session.rs `plan_input`).
fn effective_ubatch(config: &EngineConfig) -> u32 {
    match (config.prefill_stream, config.prefill_ubatch) {
        (false, _) => config.batch_tokens,
        (true, 0) => 2048,
        (true, u) => u,
    }
}

/// The §10 plan with `k`'s device-cache share; `vram_experts` is the
/// (clamped) explicit K's slab, else the derived allowance at 1.0.
fn plan_for(
    config: &EngineConfig,
    facts: &golem_plan::ModelFacts,
    mach: &golem_plan::Machine,
    k: &Knobs,
) -> golem_plan::PlanReport {
    let ubatch = match k.prefill_ubatch {
        0 => effective_ubatch(config),
        u => u,
    };
    let mut input = golem_plan::PlanInput {
        ctx: config.n_ctx,
        parallel: config.parallel,
        prefill_ubatch: ubatch.min(config.n_ctx),
        prefill_stream: config.prefill_stream,
        vram_experts: 0,
        experts: golem_plan::ExpertResidency::Pooled {
            ram_experts: config.ram_experts_gib << 30,
        },
        snapshot_ram: config.snapshot_ram_bytes.unwrap_or(0),
        vram_reserve: config
            .vram_reserve_bytes
            .unwrap_or_else(|| golem_plan::default_vram_reserve(mach.vram_total)),
        victim_ring_slots: config.victim_ring_slots,
        ws: golem_plan::WS_MEASURED,
    };
    input.vram_experts = explicit_cache_bytes(config, facts, mach, &input);
    let frac = if k.vram_experts_frac > 0.0 {
        k.vram_experts_frac
    } else {
        1.0
    };
    golem_plan::plan_at_frac(facts, mach, &input, frac)
}

/// A candidate must fit and plan no more than the baseline. A larger
/// prefill ubatch always plans a larger compute buffer (`ws` ≈ 1.12 → 2.25
/// GiB at 1024 → 2048, ctx 262144), so its VRAM gate is instead a minimum
/// headroom on the whole card when the device cache is explicit; a derived
/// cache absorbs the difference, which the decode guard in the win rule
/// prices.
fn plan_check(
    config: &EngineConfig,
    facts: &golem_plan::ModelFacts,
    mach: &golem_plan::Machine,
    k: &Knobs,
    base: &golem_plan::PlanReport,
) -> Result<(), Box<dyn Error>> {
    if !(0.0..=1.0).contains(&k.vram_experts_frac) {
        return Err(format!(
            "vram_experts_frac {} outside [0, 1] (0 = default)",
            k.vram_experts_frac
        )
        .into());
    }
    let r = plan_for(config, facts, mach, k);
    if let Some(v) = r.violation() {
        return Err(format!("plan infeasible: {v}").into());
    }
    // Other axes stay gated against the baseline at the candidate's ubatch,
    // so a ubatch winner never exempts later steps from the VRAM bound.
    let same_ubatch = Knobs {
        prefill_ubatch: k.prefill_ubatch,
        ..Knobs::default()
    };
    let at_ubatch = plan_for(config, facts, mach, &same_ubatch);
    let (v, b) = (
        golem_plan::total(&r.vram),
        golem_plan::total(&at_ubatch.vram),
    );
    let (rv, rb) = (golem_plan::total(&r.ram), golem_plan::total(&base.ram));
    if k.prefill_ubatch > 0 && config.device_cache_experts > 0 {
        let min = i64::try_from(MIN_UBATCH_HEADROOM).unwrap_or(i64::MAX);
        if r.vram_headroom < min {
            return Err(format!(
                "plan headroom {} MiB < {} MiB at prefill_ubatch {}",
                r.vram_headroom >> 20,
                MIN_UBATCH_HEADROOM >> 20,
                k.prefill_ubatch
            )
            .into());
        }
    }
    if v > b || rv > rb {
        return Err(format!("plan above baseline: VRAM {v} > {b} B or RAM {rv} > {rb} B").into());
    }
    Ok(())
}

/// The swept axes for this machine. NUMA only with > 1 node, `O_DIRECT`
/// and I/O only with a store-backed pool; `async_h2d` and
/// `cpu_expert_*` are opt-in via `--axes` (no measured win yet). Target: 16 physical cores → threads {8, 12, 16}.
fn default_axes(
    config: &EngineConfig,
    facts: &golem_plan::ModelFacts,
    mach: &golem_plan::Machine,
) -> Vec<Axis> {
    let phys = sysinfo::System::new().physical_core_count().unwrap_or(2) as u32;
    let mut threads = vec![(phys / 2).max(1), (phys * 3 / 4).max(1), phys.max(1)];
    threads.dedup();
    let mut axes = vec![Axis::Threads(threads)];
    let nodes = std::fs::read_to_string("/sys/devices/system/node/online")
        .ok()
        .and_then(|s| golem_store::sys::CpuSet::parse_list(&s))
        .map_or(1, |n| n.0.len());
    if nodes > 1 && config.ram_experts_gib > 0 {
        axes.push(Axis::NumaInterleave(vec![false, true]));
    }
    if config.manifest_path.is_some() && config.ram_experts_gib > 0 {
        axes.push(Axis::ODirect(vec![false, true]));
        // io_threads before io_depth: their gains overlap, so the larger one
        // must be tried from the base point first.
        axes.push(Axis::IoThreads(vec![0, 4, 8]));
        axes.push(Axis::IoDepth(vec![1, 2]));
    }
    if config.ram_experts_gib > 0 && config.device_cache_experts == 0 {
        axes.push(Axis::VramExpertsFrac(vec![1.0, 0.75, 0.5]));
    }
    let ubatches = ubatch_candidates(config, facts, mach);
    if ubatches.len() > 1 {
        axes.push(Axis::PrefillUbatch(ubatches));
    }
    axes
}

/// Powers of two from the configured streamed ubatch up to the largest that
/// passes [`plan_check`] (ctx and the pinned device cache bound it: ctx
/// 262144, K = 8 → 512; ctx 16384 → 2048 on the target). Empty without
/// prefill streaming, where the ubatch is `batch_tokens`.
fn ubatch_candidates(
    config: &EngineConfig,
    facts: &golem_plan::ModelFacts,
    mach: &golem_plan::Machine,
) -> Vec<u32> {
    if !config.prefill_stream {
        return Vec::new();
    }
    let base = plan_for(config, facts, mach, &Knobs::default());
    let mut u = effective_ubatch(config).min(config.n_ctx);
    let mut out = vec![u];
    while u < 8192 && u * 2 <= config.n_ctx {
        u *= 2;
        let k = Knobs {
            prefill_ubatch: u,
            ..Knobs::default()
        };
        if plan_check(config, facts, mach, &k, &base).is_err() {
            break;
        }
        out.push(u);
    }
    out
}

fn pass(s: &mut Session) -> Result<Pass, Box<dyn Error>> {
    let counters = |s: &Session| {
        s.p3_stats().map_or((0, 0), |p| {
            use std::sync::atomic::Ordering::Relaxed;
            (
                p.fast_hits.load(Relaxed),
                p.demand_slow_pageins.load(Relaxed),
            )
        })
    };
    let (h0, m0) = counters(s);
    let mut ttft_ms = Vec::new();
    let (mut tokens, mut decode_s) = (0u64, 0f64);
    for prompt in PROMPTS {
        let t0 = Instant::now();
        let mut first: Option<Instant> = None;
        let n = s.chat_turn(
            &[ChatTurn {
                role: "user",
                content: prompt,
            }],
            &mut |_| {
                first.get_or_insert_with(Instant::now);
            },
        )?;
        let end = Instant::now();
        let first = first.unwrap_or(end);
        ttft_ms.push((first - t0).as_secs_f64() * 1e3);
        tokens += u64::from(n.saturating_sub(1));
        decode_s += (end - first).as_secs_f64();
    }
    let (h1, m1) = counters(s);
    let (hits, misses) = (h1 - h0, m1 - m0);
    Ok(Pass {
        ttft_ms,
        tok_s: if decode_s > 0.0 {
            tokens as f64 / decode_s
        } else {
            0.0
        },
        hit_rate: if hits + misses == 0 {
            1.0
        } else {
            hits as f64 / (hits + misses) as f64
        },
    })
}

/// One long-prompt turn generating a single token (§7.1).
fn prefill_ms(s: &mut Session, n_ctx: u32, run: usize) -> Result<f64, Box<dyn Error>> {
    let prompt = long_prompt(n_ctx, run);
    let messages = [ChatTurn {
        role: "user",
        content: &prompt,
    }];
    let req = golem_engine::slot::TurnRequest {
        max_tokens: Some(1),
        ..golem_engine::slot::TurnRequest::new(&messages)
    };
    let t0 = Instant::now();
    s.turn(&req, &mut |_| {})?;
    Ok(t0.elapsed().as_secs_f64() * 1e3)
}

/// One child's measurement; parity is the greedy tokens.
pub(super) fn measure(
    args: &OptimizeArgs,
    knobs: &Knobs,
    model: &Path,
    layers: &crate::config::Layers<'_>,
) -> Result<Measured, Box<dyn Error>> {
    let (mut config, _) = engine_config(
        &args.engine,
        model,
        1,
        layers,
        engine_ram_free(args, &machine()),
    )?;
    apply(&mut config, knobs);
    let weights = GgufEngine.weight_files(model)?;
    evict(&weights)?;
    let t = Instant::now();
    let mut s = Session::new(&config)?;
    let load_s = t.elapsed().as_secs_f64();
    let mut cold = metrics(&[pass(&mut s)?]);
    // After the cold decode pass so that stays cold; page cache evicted again.
    if args.measure_prefill {
        evict(&weights)?;
        cold.prefill_ms = prefill_ms(&mut s, config.n_ctx, 0)?;
    }
    let mut last = cold.hit_rate;
    for _ in 0..MAX_WARMUP {
        let h = pass(&mut s)?.hit_rate;
        let steady = (h - last).abs() < STEADY_PP;
        last = h;
        if steady {
            break;
        }
    }
    let passes = (0..RUNS)
        .map(|_| pass(&mut s))
        .collect::<Result<Vec<_>, _>>()?;
    let mut warm = metrics(&passes);
    if args.measure_prefill {
        let mut runs = (1..=PREFILL_RUNS)
            .map(|i| prefill_ms(&mut s, config.n_ctx, i))
            .collect::<Result<Vec<_>, _>>()?;
        warm.prefill_ms = percentile(&mut runs, 0.5);
    }
    let mut steps = Vec::new();
    for prompt in PROMPTS {
        s.chat_turn_parity(
            &[ChatTurn {
                role: "user",
                content: prompt,
            }],
            &mut steps,
        )?;
        warm.greedy
            .push(steps.iter().map(|p| (p.token, p.top1 - p.top2)).collect());
    }
    std::io::stdout().flush()?;
    Ok(Measured { warm, cold, load_s })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimize::tests::config;

    /// GLM-5.3-Flash UD-IQ3_XXS shape on the 24 GiB target, K = 8 pinned,
    /// reserve 3 GiB, q8_0 KV (14,432 B/token).
    fn glm() -> (golem_plan::ModelFacts, golem_plan::Machine) {
        (
            golem_plan::ModelFacts {
                t_ne: 8_966_188_280,
                shexp: 1_123_024_896,
                n_expert: 288,
                top_k: 8,
                expert_layers: 42,
                first_expert_block: 0,
                max_plane_stride: 6_881_280,
                expert_bytes_total: 42 * 288 * 3 * 2_400_000,
                kv_per_token: 14_432,
                rs_bytes: 152_633_344,
                sparse_attn_layers: 11,
                dense_below_ctx: 2_052,
                exl3_k_max: 0,
            },
            golem_plan::Machine {
                vram_total: 24 << 30,
                ram_total: 93 << 30,
                ram_free: 88 << 30,
                rocm_overhead: golem_plan::ROCM_OVERHEAD,
            },
        )
    }

    #[test]
    fn ubatch_candidates_stop_at_headroom_gate() {
        let (f, mach) = glm();
        let full = ubatch_candidates(&config(262_144), &f, &mach);
        let small = ubatch_candidates(&config(16_384), &f, &mach);
        assert_eq!(full.first(), Some(&512));
        assert!(!full.contains(&2048), "{full:?}");
        assert!(small.contains(&2048), "{small:?}");
        let base = plan_for(&config(262_144), &f, &mach, &Knobs::default());
        for &u in &full[1..] {
            let k = Knobs {
                prefill_ubatch: u,
                ..Knobs::default()
            };
            let r = plan_for(&config(262_144), &f, &mach, &k);
            assert!(r.vram_headroom >= MIN_UBATCH_HEADROOM as i64, "{u}");
            assert!(plan_check(&config(262_144), &f, &mach, &k, &base).is_ok());
        }
        let off = EngineConfig {
            prefill_stream: false,
            ..config(16_384)
        };
        assert!(ubatch_candidates(&off, &f, &mach).is_empty());
    }
}
