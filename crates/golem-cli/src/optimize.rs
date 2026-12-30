//! `golem optimize` (#81): sweeps the scheduling [`Knobs`] for this machine
//! and model, one child process per measurement, and saves the winner as
//! the profile layer `run`/`serve` load (§9.4).
//!
//! The parent holds an exclusive `optimize` registry entry for the whole
//! sweep. That entry reserves the planned bytes once; children
//! (`--measure-one`) register nothing (a second reservation would double
//! count: ≈ 72.7 GiB planned RAM twice > 93 GiB on the target and refuse
//! every candidate) and are listed in the entry's `children` so `stop`
//! reaches them.

use std::error::Error;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use golem_engine::config::EngineConfig;
use golem_engine::session::{ChatTurn, Session};
use golem_registry::Registry;
use serde::{Deserialize, Serialize};

use crate::exl3::Chat;
use crate::mode::Mode;
use crate::profile::{self, Axis, Knobs, Metrics, Profile, StopSweep};
use crate::run::{EngineArgs, engine_config};

const MIB: u64 = 1 << 20;
/// Free VRAM / locked RAM must return this close to the pre-sweep reading
/// after a child exits, before the next one starts.
const RETURN_SLACK: u64 = profile::SLACK;
const RETURN_WAIT: Duration = Duration::from_secs(30);
/// Total free-VRAM drift tolerated across the sweep before it stops.
const DRIFT_BUDGET: u64 = 1 << 30;
/// Measured runs per candidate (median).
const RUNS: usize = 5;
/// Warm-up stops once the RAM-pool hit rate moves less than 1 pp per turn.
const STEADY_PP: f64 = 0.01;
const MAX_WARMUP: usize = 10;
/// Fixed greedy prompt set, one turn each per run.
const PROMPTS: [&str; 2] = [
    "Explain in two sentences why the sky is blue.",
    "Write a haiku about a lighthouse in winter.",
];
/// Words of the long prefill prompt, capped at a quarter of ctx so the
/// rendered prompt fits (≈ 1.3 tokens/word → ≈ 4k tokens at the cap, the
/// #214 measurement shape).
const PREFILL_WORDS: u32 = 3000;
/// Warm long-prompt prefill runs (median).
const PREFILL_RUNS: usize = 3;
/// Length of the EXL3 parity reply to the long prompt.
const PARITY_TOKENS: u32 = 32;
/// VRAM a prefill-ubatch candidate must leave unplanned on the whole card, so
/// that other GPU clients (the desktop) do not push it into OOM.
const MIN_UBATCH_HEADROOM: u64 = 1200 << 20;

/// Arguments of the `optimize` subcommand.
#[derive(Debug, clap::Args)]
pub struct OptimizeArgs {
    /// Path to the GGUF model file (first shard of a split), or the EXL3
    /// folder with `mode = "exl3"`; else `GOLEM_MODEL`, else `model` in
    /// `golem.toml`.
    #[arg(long)]
    pub model: Option<PathBuf>,
    /// Wall-clock bound; coordinate descent stops early with the best so far.
    #[arg(long, default_value_t = 120)]
    pub max_minutes: u64,
    /// Override the swept axes: `knob=v1,v2;knob=...` over threads,
    /// numa_interleave, o_direct, io_threads, io_depth, vram_experts_frac,
    /// async_h2d, cpu_expert_math, cpu_expert_frac, prefill_ubatch. Exl3
    /// mode takes only vram_experts_frac and prefill_ubatch.
    #[arg(long)]
    pub axes: Option<String>,
    /// Internal: measure one knob set (JSON) and print its metrics.
    #[arg(long, hide = true, requires = "parent_entry")]
    pub measure_one: Option<String>,
    /// Internal: the parent's registry entry id.
    #[arg(long, hide = true)]
    pub parent_entry: Option<String>,
    /// Internal: also time a long-prompt prefill (a prefill axis is swept).
    #[arg(long, hide = true, requires = "measure_one")]
    pub measure_prefill: bool,
    /// Test seam (debug builds only): admit against a machine whose RAM/VRAM
    /// hold the planned bytes once but not twice.
    #[cfg(debug_assertions)]
    #[arg(long, hide = true)]
    pub test_tight_budget: bool,
    #[command(flatten)]
    pub engine: EngineArgs,
}

/// A child's report: warm steady state (gated) and cold (reported).
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct Measured {
    warm: Metrics,
    cold: Metrics,
    load_s: f64,
}

/// A model's baseline and what to sweep around it.
pub(crate) struct Sweep {
    config: EngineConfig,
    requested_snapshot: Option<u64>,
    mach: golem_plan::Machine,
    axes: Vec<Axis>,
    model_name: String,
}

pub(crate) fn sweep_gguf(
    args: &OptimizeArgs,
    model: &Path,
    layers: &crate::config::Layers<'_>,
) -> Result<Sweep, Box<dyn Error>> {
    crate::mode::gguf_only("optimize", model)?;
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
        config,
        requested_snapshot,
        mach,
        axes,
        model_name,
    })
}

pub(crate) fn sweep_exl3(
    args: &OptimizeArgs,
    model: &Path,
    layers: &crate::config::Layers<'_>,
) -> Result<Sweep, Box<dyn Error>> {
    let files = Mode::Exl3.files();
    let model_name = files.default_name(model)?;
    let (config, requested_snapshot) =
        crate::exl3::command_config(&model_name, model, &args.engine, layers, layers, 1)?;
    let asked = args.axes.as_deref().map(parse_axes).transpose()?;
    let axes = exl3_axes(asked, &config)?;
    Ok(Sweep {
        config,
        requested_snapshot,
        mach: files.machine(),
        axes,
        model_name,
    })
}

pub(crate) fn check_gguf(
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

/// Runs `golem optimize`.
pub fn optimize(args: &OptimizeArgs) -> Result<(), Box<dyn Error>> {
    if let Some(json) = &args.measure_one {
        let knobs: Knobs = serde_json::from_str(json)?;
        let m = measure_one(args, &knobs)?;
        println!("{}", serde_json::to_string(&m)?);
        return Ok(());
    }
    // Baseline = today's resolved config: env and file apply, no profile.
    let layers = crate::config::Layers::from_process()?;
    let model = layers.model(args.model.clone())?;
    let files = Mode::resolve(&layers)?.files();
    #[cfg_attr(not(debug_assertions), allow(unused_mut))]
    let Sweep {
        config,
        requested_snapshot,
        mut mach,
        mut axes,
        model_name,
    } = files.sweep(args, &model, &layers)?;
    let fp = profile::fingerprint(&model)?;
    let (free_vram, free_ram) = (profile::sysfs_vram().map_or(0, |(f, _)| f), mach.ram_free);
    fold_defaults(&mut axes, &config);
    let prefill = axes.iter().any(Axis::is_prefill);
    // The entry reserves the largest candidate ubatch's compute buffer, so a
    // child never holds more VRAM than the registry admitted.
    let mut reserved = config.clone();
    apply(&mut reserved, &max_ubatch_knobs(&axes));
    let eff = crate::serve::effective(&reserved, requested_snapshot)?;
    let inst = crate::serve::instance(
        crate::serve::new_id(),
        "optimize",
        model_name,
        &reserved,
        &eff,
        &mach,
    )?;
    #[cfg(debug_assertions)]
    if args.test_tight_budget {
        mach.ram_total = inst.planned_ram + inst.planned_ram / 2;
        mach.ram_free = mach.ram_total + (4 << 30);
        if inst.planned_vram > 0 {
            mach.vram_total = inst.planned_vram + inst.planned_vram / 2;
        }
    }
    let reg = Registry::open()?;
    let guard = reg.admit_and_register(&inst, &mach, false)?;
    guard.update(|i| i.health = "healthy".into());
    let id = guard.instance().id;

    let base = Knobs::default();
    let n_cand = 1 + 2 * axes
        .iter()
        .map(|a| a.variants(&base).iter().filter(|k| **k != base).count())
        .sum::<usize>();
    println!(
        "golem optimize: {} axes, ≤ {n_cand} candidates per pass (2 passes max, paired with the \
         incumbent); expected wall clock: candidates × (load ≈ L s, measured on the first, + 6 turns), \
         bounded by --max-minutes {}",
        axes.len(),
        args.max_minutes
    );
    let mut mem0 = (free_vram, mlocked());
    let deadline = Instant::now() + Duration::from_secs(args.max_minutes * 60);
    // Longest measurement so far. After the baseline `sweep` measures in
    // pairs (candidate + incumbent), so a pair starts only if both fit.
    let mut longest = Duration::ZERO;
    let mut n_measured = 0usize;
    let mut candidates: Vec<(Knobs, Result<Metrics, String>)> = Vec::new();
    let mut first = true;
    let mut measure = |k: &Knobs| -> Result<Metrics, Box<dyn Error>> {
        let need = if n_measured % 2 == 1 {
            2 * longest
        } else {
            longest
        };
        if Instant::now() + need >= deadline {
            return Err(Box::new(StopSweep(format!(
                "--max-minutes {} reached",
                args.max_minutes
            ))));
        }
        let t0 = Instant::now();
        let r = files
            .check_candidate(&config, &mach, k)
            .and_then(|()| run_child(&id, &guard, k, &model, prefill));
        let line = serde_json::to_string(k)?;
        match &r {
            Ok(m) => {
                println!(
                    "candidate {line}: warm {:.2} tok/s hit {:.1}% ttft p50 {:.0} ms p99 {:.0} ms \
                     prefill {:.0} ms | cold {:.2} tok/s ttft {:.0} ms prefill {:.0} ms | load {:.1} s",
                    m.warm.tok_s,
                    m.warm.hit_rate * 100.0,
                    m.warm.ttft_p50_ms,
                    m.warm.ttft_p99_ms,
                    m.warm.prefill_ms,
                    m.cold.tok_s,
                    m.cold.ttft_p50_ms,
                    m.cold.prefill_ms,
                    m.load_s
                );
                if first {
                    first = false;
                    let per = t0.elapsed().as_secs_f64();
                    println!(
                        "golem optimize: {per:.0} s per measurement → ≤ {n_cand} measurements ≈ \
                         {:.0} min per pass (bounded by --max-minutes {})",
                        per * n_cand as f64 / 60.0,
                        args.max_minutes
                    );
                }
            }
            Err(e) => println!("candidate {line}: disqualified: {e}"),
        }
        n_measured += 1;
        longest = longest.max(t0.elapsed());
        candidates.push((
            *k,
            r.as_ref()
                .map(|m| m.warm.clone())
                .map_err(|e| e.to_string()),
        ));
        mem0 = memory_returned(mem0)?;
        if free_vram.saturating_sub(mem0.0) > DRIFT_BUDGET {
            return Err(Box::new(StopSweep(format!(
                "free VRAM fell {} MiB during the sweep (budget {} MiB)",
                (free_vram - mem0.0) / MIB,
                DRIFT_BUDGET / MIB
            ))));
        }
        r.map(|m| m.warm)
    };
    let result = profile::sweep(&Knobs::default(), &axes, &mut measure)?;
    // Lowest free VRAM any candidate ran with: the profile applies only when
    // at least that much is free.
    let measured_vram = mem0.0.min(free_vram);
    let baseline = candidates
        .iter()
        .find_map(|(k, m)| (*k == Knobs::default()).then(|| m.clone().ok()).flatten())
        .ok_or("baseline measurement failed")?;
    let p = Profile {
        fingerprint: fp.0,
        cache_types: golem_plan::kv_cache_types(config.cache_type_k, config.cache_type_v),
        measured_free_vram: measured_vram,
        measured_free_ram: free_ram,
        knobs: result.as_ref().map(|r| r.0),
        metrics: result.as_ref().map_or(&baseline, |r| &r.1).clone(),
        baseline: baseline.clone(),
        candidates,
    };
    // A no-winner run never replaces a saved winner for this fingerprint and
    // these KV cache types (a legacy `<fp>.json` may hold other types).
    let kept = if result.is_none() {
        profile::stored_profile(&profile::Fingerprint(p.fingerprint.clone()), &p.cache_types)
            .filter(|(k, _)| k.cache_types == p.cache_types)
    } else {
        None
    };
    let path = match &kept {
        Some((_, path)) => path.clone(),
        None => profile::save_profile(&p)?,
    };
    match result {
        Some((k, m)) => println!(
            "winner {}: {:.2} tok/s vs baseline {:.2} ({:+.1}%), prefill {:.0} ms vs {:.0} ms; \
             profile saved: {}",
            serde_json::to_string(&k)?,
            m.tok_s,
            baseline.tok_s,
            (m.tok_s / baseline.tok_s - 1.0) * 100.0,
            m.prefill_ms,
            baseline.prefill_ms,
            path.display()
        ),
        None => match &kept {
            Some((k, _)) => println!(
                "baseline {:.2} tok/s: no winner this run; existing profile kept (measured under \
                 KV cache {}): {}",
                baseline.tok_s,
                k.cache_types,
                path.display()
            ),
            None => println!(
                "baseline {:.2} tok/s: no winner; baseline recorded (not applied by run/serve): {}",
                baseline.tok_s,
                path.display()
            ),
        },
    }
    drop(guard);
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

/// `Mlocked` from `/proc/meminfo`, bytes.
fn mlocked() -> u64 {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("Mlocked:"))
                .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
        })
        .map_or(0, |kb| kb * 1024)
}

/// Waits for the last child's locked RAM to come back (a child still
/// holding its pool would price the next candidate wrong, so the sweep
/// stops). Free VRAM is shared with the desktop and drifts once the child
/// has exited: a lower reading is warned about and becomes the new baseline.
fn memory_returned((vram0, locked0): (u64, u64)) -> Result<(u64, u64), Box<dyn Error>> {
    let t = Instant::now();
    loop {
        let vram = profile::sysfs_vram().map_or(vram0, |(f, _)| f);
        let locked = mlocked();
        let vram_back = vram + RETURN_SLACK >= vram0;
        if vram_back && locked <= locked0 + RETURN_SLACK {
            return Ok((vram0, locked0));
        }
        if t.elapsed() > RETURN_WAIT {
            if locked > locked0 + RETURN_SLACK {
                return Err(Box::new(StopSweep(format!(
                    "locked RAM not returned after the candidate: {} MiB (was {} MiB)",
                    locked / MIB,
                    locked0 / MIB
                ))));
            }
            eprintln!(
                "golem optimize: free VRAM {} MiB after the candidate (was {} MiB); another \
                 process is using VRAM, continuing from the lower reading",
                vram / MIB,
                vram0 / MIB
            );
            return Ok((vram, locked0));
        }
        std::thread::sleep(Duration::from_millis(200));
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
    input.vram_experts = crate::serve::explicit_cache_bytes(config, facts, mach, &input);
    let frac = if k.vram_experts_frac > 0.0 {
        k.vram_experts_frac
    } else {
        1.0
    };
    golem_plan::plan_at_frac(facts, mach, &input, frac)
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

/// One measurement in a child; its pid sits in the entry's `children` while
/// it runs.
fn run_child(
    parent: &str,
    guard: &golem_registry::Guard,
    k: &Knobs,
    model: &Path,
    prefill: bool,
) -> Result<Measured, Box<dyn Error>> {
    let mut cmd = std::process::Command::new(std::env::current_exe()?);
    cmd.args(std::env::args_os().skip(1));
    // The child resolves exactly the parent's model, even if env or
    // `golem.toml` change mid-sweep; argv already has `--model` if it was given.
    if !std::env::args_os().any(|a| a == "--model" || a.to_string_lossy().starts_with("--model=")) {
        cmd.arg("--model").arg(model);
    }
    let mut child = cmd
        .args(["--measure-one", &serde_json::to_string(k)?])
        .args(["--parent-entry", parent])
        .args(prefill.then_some("--measure-prefill"))
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()?;
    let pid = child.id();
    // An unregistered child would hold mlocked RAM outside the entry's
    // reservation and out of `stop`'s reach.
    let entry = match golem_registry::Child::of(pid) {
        Ok(c) => c,
        Err(e) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(format!("child {pid}: cannot record start time: {e}").into());
        }
    };
    guard.update(|i| i.children.push(entry));
    // The child checks ownership only after this byte: its pid is in the
    // entry first. Dropping stdin on error makes the child's read fail.
    let go = child.stdin.take().map(|mut s| s.write_all(b"g"));
    let out = child.wait_with_output();
    guard.update(|i| i.children.retain(|c| c.pid() != pid));
    let out = out?;
    go.ok_or("child stdin missing")??;
    let stdout = String::from_utf8_lossy(&out.stdout);
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let tail: Vec<&str> = stderr.lines().rev().take(3).collect();
        return Err(format!(
            "child {}: {}",
            out.status,
            tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
        )
        .into());
    }
    let last = stdout.lines().last().ok_or("child printed no metrics")?;
    Ok(serde_json::from_str(last)?)
}

/// `knob=v1,v2;knob=...`.
fn parse_axes(s: &str) -> Result<Vec<Axis>, Box<dyn Error>> {
    fn vals<T: std::str::FromStr>(v: &str) -> Result<Vec<T>, Box<dyn Error>>
    where
        T::Err: std::fmt::Display,
    {
        v.split(',')
            .map(|x| x.trim().parse().map_err(|e: T::Err| e.to_string().into()))
            .collect()
    }
    s.split(';')
        .filter(|a| !a.trim().is_empty())
        .map(|a| {
            let (k, v) = a
                .split_once('=')
                .ok_or_else(|| format!("axis {a:?}: want knob=v1,v2"))?;
            Ok(match k.trim() {
                "threads" => Axis::Threads(vals(v)?),
                "numa_interleave" => Axis::NumaInterleave(vals(v)?),
                "o_direct" => Axis::ODirect(vals(v)?),
                "io_threads" => Axis::IoThreads(vals(v)?),
                "io_depth" => Axis::IoDepth(vals(v)?),
                "async_h2d" => Axis::AsyncH2d(vals(v)?),
                "vram_experts_frac" => Axis::VramExpertsFrac(vals(v)?),
                "cpu_expert_math" => Axis::CpuExpertMath(vals(v)?),
                "cpu_expert_frac" => Axis::CpuExpertFrac(vals(v)?),
                "prefill_ubatch" => Axis::PrefillUbatch(vals(v)?),
                other => return Err(format!("unknown knob {other:?}").into()),
            })
        })
        .collect()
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

/// The values that give the engine distinct chunks no longer than the long
/// prompt; the baseline's chunk is spelled 0.
fn exl3_ubatches(values: &[u32], config: &EngineConfig) -> Vec<u32> {
    let ctx = config.n_ctx.div_ceil(256) * 256;
    let chunk = |u: u32| (u.min(ctx) / 256 * 256).max(256);
    let words = PREFILL_WORDS.min(config.n_ctx / 4);
    let base = chunk(effective_ubatch(config));
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for &u in values {
        let c = chunk(u);
        if c <= words && !seen.contains(&c) {
            seen.push(c);
            out.push(if c == base { 0 } else { u });
        }
    }
    out
}

/// The EXL3 engine honours `vram_experts_frac` without an explicit device
/// cache, and `prefill_ubatch` with streamed prefill.
fn exl3_axes(asked: Option<Vec<Axis>>, config: &EngineConfig) -> Result<Vec<Axis>, String> {
    let frac = config.device_cache_experts == 0;
    let stream = config.prefill_stream;
    let named = asked.is_some();
    let asked = asked.unwrap_or_else(|| {
        let mut a = Vec::new();
        if frac {
            a.push(Axis::VramExpertsFrac(vec![1.0, 0.75, 0.5]));
        }
        if stream {
            a.push(Axis::PrefillUbatch(vec![512, 1024, 2048]));
        }
        a
    });
    let mut out = Vec::new();
    for axis in asked {
        match axis {
            Axis::VramExpertsFrac(v) if frac => out.push(Axis::VramExpertsFrac(v)),
            Axis::PrefillUbatch(v) if stream => {
                let v = exl3_ubatches(&v, config);
                if v.len() > 1 {
                    out.push(Axis::PrefillUbatch(v));
                } else if named {
                    eprintln!(
                        "--axes prefill_ubatch: dropped, fewer than two distinct usable values"
                    );
                }
            }
            other => {
                return Err(format!(
                    "--axes {}: the exl3 engine ignores it with these settings",
                    other.name()
                ));
            }
        }
    }
    if out.is_empty() {
        return Err(
            "nothing to sweep: exl3 mode sweeps vram_experts_frac without \
                    device_cache_experts, and prefill_ubatch with prefill_stream and at least \
                    two distinct usable values"
                .into(),
        );
    }
    Ok(out)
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

/// The largest prefill ubatch any axis may run, as knobs ([`Knobs::default`]
/// when none is swept).
fn max_ubatch_knobs(axes: &[Axis]) -> Knobs {
    Knobs {
        prefill_ubatch: axes
            .iter()
            .filter_map(|a| match a {
                Axis::PrefillUbatch(v) => v.iter().copied().max(),
                _ => None,
            })
            .max()
            .unwrap_or(0),
        ..Knobs::default()
    }
}

/// Rewrites axis values equal to the baseline's effective setting as the
/// [`Knobs`] default (0/false), so the baseline is never re-measured under
/// another spelling and the candidate count is exact.
fn fold_defaults(axes: &mut [Axis], config: &EngineConfig) {
    fn fold<T: PartialEq + Copy>(v: &mut Vec<T>, is_default: impl Fn(T) -> bool, zero: T) {
        for x in v.iter_mut() {
            if is_default(*x) {
                *x = zero;
            }
        }
        let mut seen = Vec::new();
        v.retain(|x| {
            let new = !seen.contains(x);
            seen.push(*x);
            new
        });
    }
    for a in axes {
        match a {
            Axis::Threads(v) => fold(v, |x| x == config.threads, 0),
            Axis::NumaInterleave(v) => fold(v, |x| x == config.numa_interleave, false),
            Axis::ODirect(v) => fold(v, |x| x == config.o_direct, false),
            Axis::IoThreads(v) => fold(v, |x| Some(x) == config.io_threads, 0),
            Axis::IoDepth(v) => fold(
                v,
                |x| x as usize == golem_store::resolve_io_depth(config.io_depth as usize),
                0,
            ),
            Axis::VramExpertsFrac(v) => fold(v, |x| x == config.vram_experts_frac, 0.0),
            Axis::AsyncH2d(v) => fold(v, |x| x == config.async_h2d, false),
            Axis::CpuExpertMath(v) => fold(v, |x| x == config.cpu_expert_math, false),
            Axis::CpuExpertFrac(v) => fold(v, |x| x == config.cpu_expert_frac, 0.0),
            Axis::PrefillUbatch(v) => fold(v, |x| x == effective_ubatch(config), 0),
        }
    }
}

/// `k` over the resolved baseline config; 0/false knobs keep it.
fn apply(config: &mut EngineConfig, k: &Knobs) {
    if k.threads > 0 {
        config.threads = k.threads;
    }
    config.numa_interleave |= k.numa_interleave;
    config.o_direct |= k.o_direct;
    if k.io_threads > 0 {
        config.io_threads = Some(k.io_threads);
    }
    if k.io_depth > 0 {
        config.io_depth = k.io_depth;
    }
    config.async_h2d |= k.async_h2d;
    if k.vram_experts_frac > 0.0 {
        config.vram_experts_frac = k.vram_experts_frac;
    }
    config.cpu_expert_math |= k.cpu_expert_math;
    if k.cpu_expert_frac > 0.0 {
        config.cpu_expert_frac = k.cpu_expert_frac;
    }
    if k.prefill_ubatch > 0 {
        config.prefill_ubatch = k.prefill_ubatch;
    }
}

/// Evicts the model's shards from the page cache (cold measurement).
fn evict(model: &Path) -> Result<(), Box<dyn Error>> {
    let shards = if model.is_dir() {
        profile::safetensors(model).map(|(p, _)| p).collect()
    } else {
        golem_gguf::shards(model)?
    };
    for p in shards {
        let f = std::fs::File::open(&p)?;
        let len = usize::try_from(f.metadata()?.len())?;
        golem_store::sys::drop_page_cache(&f, 0, len);
    }
    Ok(())
}

/// One prompt-set pass: per-turn TTFT and decode tok/s and
/// the pool hit rate over the pass.
struct Pass {
    ttft_ms: Vec<f64>,
    tok_s: f64,
    hit_rate: f64,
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

fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    let i = ((p * v.len() as f64).ceil() as usize).clamp(1, v.len()) - 1;
    v[i]
}

fn metrics(passes: &[Pass]) -> Metrics {
    let mut tok: Vec<f64> = passes.iter().map(|p| p.tok_s).collect();
    let mut hit: Vec<f64> = passes.iter().map(|p| p.hit_rate).collect();
    let mut ttft: Vec<f64> = passes.iter().flat_map(|p| p.ttft_ms.clone()).collect();
    Metrics {
        tok_s: percentile(&mut tok, 0.5),
        hit_rate: percentile(&mut hit, 0.5),
        ttft_p50_ms: percentile(&mut ttft, 0.5),
        ttft_p99_ms: percentile(&mut ttft, 0.99),
        greedy: Vec::new(),
        prefill_ms: 0.0,
    }
}

/// The long prompt; `run` varies its first words so no saved state or cached
/// page covers its prefix.
fn long_prompt(n_ctx: u32, run: usize) -> String {
    let words = PREFILL_WORDS.min(n_ctx / 4) as usize;
    let mut prompt = format!("Run {run}. Summarize:");
    for i in 0..words {
        prompt.push_str([" the", " lighthouse", " keeper", " counts", " waves"][i % 5]);
    }
    prompt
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

fn exl3_hit_rate(before: [u64; 4], after: [u64; 4]) -> f64 {
    let [vram, ram, disk, _] = std::array::from_fn(|i| after[i] - before[i]);
    match vram + ram + disk {
        0 => 1.0,
        n => (vram + ram) as f64 / n as f64,
    }
}

fn exl3_greedy(text: &str) -> Vec<(i32, f32)> {
    text.bytes().map(|b| (i32::from(b), f32::MAX)).collect()
}

fn exl3_ask(
    chat: &mut Chat,
    prompt: &str,
    max_tokens: u32,
) -> Result<crate::exl3::Answer, Box<dyn Error>> {
    let history = [serde_json::json!({"role": "user", "content": prompt})];
    chat.ask(&history, max_tokens, Default::default(), &mut |_| {})
}

/// Per prompt, its reply as [`Metrics::greedy`] rows.
type Replies = Vec<Vec<(i32, f32)>>;

fn exl3_pass(chat: &mut Chat, max_tokens: u32) -> Result<(Pass, Replies), Box<dyn Error>> {
    let before = chat.experts().unwrap_or_default();
    let (mut ttft_ms, mut greedy) = (Vec::new(), Vec::new());
    let (mut tokens, mut decode_s) = (0u64, 0f64);
    for prompt in PROMPTS {
        let a = exl3_ask(chat, prompt, max_tokens)?;
        ttft_ms.push(a.ttft.unwrap_or(a.total).as_secs_f64() * 1e3);
        // A reply with no visible text has no decode time to count.
        if let Some(ttft) = a.ttft {
            tokens += u64::from(a.completion_tokens.saturating_sub(1));
            decode_s += (a.total - ttft).as_secs_f64();
        }
        greedy.push(exl3_greedy(&a.text));
    }
    let pass = Pass {
        ttft_ms,
        tok_s: if decode_s > 0.0 {
            tokens as f64 / decode_s
        } else {
            0.0
        },
        hit_rate: exl3_hit_rate(before, chat.experts().unwrap_or_default()),
    };
    Ok((pass, greedy))
}

fn exl3_prefill_ms(chat: &mut Chat, n_ctx: u32, run: usize) -> Result<f64, Box<dyn Error>> {
    let a = exl3_ask(chat, &long_prompt(n_ctx, run), 1)?;
    Ok(a.total.as_secs_f64() * 1e3)
}

/// What the entries other than `parent` have planned, (VRAM, RAM).
fn planned_by_others(live: &[golem_registry::Instance], parent: &str) -> (u64, u64) {
    live.iter()
        .filter(|i| i.id != parent)
        .fold((0, 0), |(v, r), i| (v + i.planned_vram, r + i.planned_ram))
}

/// [`measure_one`] through the EXL3 engine; parity is the replies' bytes.
pub(crate) fn measure_exl3(
    args: &OptimizeArgs,
    knobs: &Knobs,
    layers: &crate::config::Layers<'_>,
    model: &Path,
    parent: &str,
) -> Result<Measured, Box<dyn Error>> {
    let name = Mode::Exl3.files().default_name(model)?;
    let (mut config, _) =
        crate::exl3::command_config(&name, model, &args.engine, layers, layers, 1)?;
    apply(&mut config, knobs);
    let (reg, parent) = (Registry::open()?, parent.to_owned());
    // No entry of its own: what others than the parent have planned.
    let reserve: golem_server::Reserve = Box::new(move |_| {
        reg.list_live()
            .map_or((0, 0), |live| planned_by_others(&live, &parent))
    });
    let (n_ctx, n_predict) = (config.n_ctx, config.n_predict);
    evict(model)?;
    let t = Instant::now();
    let mut chat = Chat::load(&name, config, false, reserve)?;
    let load_s = t.elapsed().as_secs_f64();
    let (warm, cold) = measure_chat(&mut chat, model, n_ctx, n_predict, args.measure_prefill)?;
    chat.close()?;
    Ok(Measured { warm, cold, load_s })
}

/// (warm, cold) of a model that just loaded.
fn measure_chat(
    chat: &mut Chat,
    model: &Path,
    n_ctx: u32,
    n_predict: u32,
    prefill: bool,
) -> Result<(Metrics, Metrics), Box<dyn Error>> {
    let mut cold = metrics(&[exl3_pass(chat, n_predict)?.0]);
    if prefill {
        evict(model)?;
        cold.prefill_ms = exl3_prefill_ms(chat, n_ctx, 0)?;
    }
    let mut last = cold.hit_rate;
    for _ in 0..MAX_WARMUP {
        let h = exl3_pass(chat, n_predict)?.0.hit_rate;
        let steady = (h - last).abs() < STEADY_PP;
        last = h;
        if steady {
            break;
        }
    }
    let mut passes = Vec::with_capacity(RUNS);
    let mut greedy = Vec::new();
    for _ in 0..RUNS {
        let (pass, replies) = exl3_pass(chat, n_predict)?;
        passes.push(pass);
        greedy = replies;
    }
    let mut warm = metrics(&passes);
    // The short prompts fit in one chunk: only a long one shows that a
    // `prefill_ubatch` changed the output. Its own run number, so no timed
    // prefill has cached it.
    let long = long_prompt(n_ctx, PREFILL_RUNS + 1);
    greedy.push(exl3_greedy(&exl3_ask(chat, &long, PARITY_TOKENS)?.text));
    warm.greedy = greedy;
    if prefill {
        let mut runs = (1..=PREFILL_RUNS)
            .map(|i| exl3_prefill_ms(chat, n_ctx, i))
            .collect::<Result<Vec<_>, _>>()?;
        warm.prefill_ms = percentile(&mut runs, 0.5);
    }
    Ok((warm, cold))
}

/// Child: loads with `knobs`, measures cold (page cache evicted, fresh
/// session, first pass) then warm (warm-up until the hit rate is steady,
/// median of [`RUNS`] passes on the same session).
fn measure_one(args: &OptimizeArgs, knobs: &Knobs) -> Result<Measured, Box<dyn Error>> {
    let parent = args
        .parent_entry
        .as_deref()
        .ok_or("--parent-entry missing")?;
    // A parent that dies (even SIGKILLed) takes the child with it; a parent
    // that died before the prctl is caught by the pid check below.
    crate::sys::die_with_parent()?;
    // Wait for the parent's go byte: it is written after this pid joins the
    // entry's `children`.
    let mut go = [0u8; 1];
    std::io::Read::read_exact(&mut std::io::stdin(), &mut go)?;
    // The parent's entry is this child's only reservation.
    let entry = Registry::open()?.find(parent)?;
    let me = golem_registry::Child::of(std::process::id())?;
    let listed = entry.children.iter().any(|&c| match c {
        golem_registry::Child::Timed { .. } => c == me,
        golem_registry::Child::Bare(pid) => pid == me.pid(),
    });
    if entry.kind != "optimize" || entry.pid != crate::sys::parent_pid() || !listed {
        return Err(format!("entry `{parent}` does not own this measurement").into());
    }
    let layers = crate::config::Layers::from_process()?;
    let model = layers.model(args.model.clone())?;
    Mode::resolve(&layers)?
        .files()
        .measure(args, knobs, &model, &layers, parent)
}

/// [`measure_one`] through llama.cpp; parity is the greedy tokens.
pub(crate) fn measure_gguf(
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
    evict(model)?;
    let t = Instant::now();
    let mut s = Session::new(&config)?;
    let load_s = t.elapsed().as_secs_f64();
    let mut cold = metrics(&[pass(&mut s)?]);
    // After the cold decode pass so that stays cold; page cache evicted again.
    if args.measure_prefill {
        evict(model)?;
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
    use crate::profile::greedy_matches;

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

    fn config(ctx: u32) -> EngineConfig {
        EngineConfig {
            n_ctx: ctx,
            prefill_stream: true,
            prefill_ubatch: 512,
            ram_experts_gib: 52,
            device_cache_experts: 8,
            vram_reserve_bytes: Some(3 << 30),
            ..Default::default()
        }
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

    fn exl3(ctx: u32, stream: bool, experts: u32) -> EngineConfig {
        EngineConfig {
            n_ctx: ctx,
            prefill_stream: stream,
            device_cache_experts: experts,
            ..Default::default()
        }
    }

    fn knobs(axes: Result<Vec<Axis>, String>) -> Vec<(u32, f32)> {
        axes.unwrap()
            .iter()
            .flat_map(|a| a.variants(&Knobs::default()))
            .map(|k| (k.prefill_ubatch, k.vram_experts_frac))
            .collect()
    }

    #[test]
    fn exl3_ubatches_are_distinct_chunks_no_longer_than_the_prompt() {
        for ctx in [256, 1000, 1024] {
            assert!(exl3_axes(None, &exl3(ctx, true, 8)).is_err(), "{ctx}");
        }
        assert_eq!(
            knobs(exl3_axes(None, &exl3(4096, true, 8))),
            [(512, 0.0), (1024, 0.0)]
        );
        assert_eq!(
            knobs(exl3_axes(None, &exl3(16_384, true, 8))),
            [(512, 0.0), (1024, 0.0), (0, 0.0)]
        );
    }

    #[test]
    fn exl3_sweeps_only_what_the_engine_honours() {
        assert_eq!(
            knobs(exl3_axes(None, &exl3(16_384, false, 0))),
            [(0, 1.0), (0, 0.75), (0, 0.5)]
        );
        let e = exl3_axes(None, &exl3(16_384, false, 8)).unwrap_err();
        assert!(e.contains("nothing to sweep"), "{e}");
        let asked = |s: &str, c| exl3_axes(Some(parse_axes(s).unwrap()), &c).unwrap_err();
        for (axis, config) in [
            ("threads=8", exl3(16_384, true, 0)),
            ("vram_experts_frac=0.5", exl3(16_384, true, 8)),
            ("prefill_ubatch=512,1024", exl3(16_384, false, 0)),
        ] {
            let name = axis.split('=').next().unwrap();
            assert!(asked(axis, config).contains(name), "{axis}");
        }
        // The ctx is long enough here: only the values are too few.
        for few in ["prefill_ubatch=512", "prefill_ubatch=512,600"] {
            let e = asked(few, exl3(16_384, true, 8));
            assert!(e.contains("two distinct usable values"), "{e}");
            assert!(!e.contains("ctx"), "{e}");
        }
    }

    #[test]
    fn exl3_measures_in_order_and_compares_a_long_reply() {
        let no_weights = Path::new(env!("CARGO_MANIFEST_DIR"));
        for prefill in [true, false] {
            let letter = |m: &serde_json::Value| {
                let prompt = m["prompt"].as_str().unwrap();
                let i = PROMPTS.iter().position(|p| prompt.contains(p));
                let c = i.map_or("c", |i| ["a", "b"][i]);
                Some(c.repeat(m["max_tokens"].as_u64().unwrap() as usize))
            };
            let (mut chat, t) = crate::exl3::tests::scripted(&format!("measure-{prefill}"), letter);
            let (warm, cold) = measure_chat(&mut chat, no_weights, 4096, 4, prefill).unwrap();
            chat.close().unwrap();
            let asked = t.join().unwrap();

            let pass = PROMPTS.map(|p| (p.to_owned(), 4));
            let long = |run, tokens| (long_prompt(4096, run), tokens);
            let mut want = pass.to_vec();
            if prefill {
                want.push(long(0, 1));
            }
            // One warm-up pass: the hit rate is steady from the start.
            for _ in 0..1 + RUNS {
                want.extend(pass.clone());
            }
            want.push(long(4, 32));
            if prefill {
                want.extend([long(1, 1), long(2, 1), long(3, 1)]);
            }
            assert_eq!(asked.len(), want.len());
            for (i, (m, (prompt, tokens))) in asked.iter().zip(&want).enumerate() {
                assert!(m["prompt"].as_str().unwrap().contains(prompt), "{i}: {m}");
                assert_eq!(m["max_tokens"], *tokens, "{i}");
            }
            let rows = ["aaaa", "bbbb", &"c".repeat(32)].map(exl3_greedy);
            assert_eq!(warm.greedy, rows);
            assert_eq!([warm.prefill_ms > 0.0, cold.prefill_ms > 0.0], [prefill; 2]);
        }
    }

    #[test]
    fn the_parents_entry_is_not_reserved_against_its_child() {
        let entry = |id: &str, planned_vram: u64, planned_ram: u64| golem_registry::Instance {
            id: id.into(),
            pid: 1,
            pid_start_time: 0,
            kind: "optimize".into(),
            endpoint: String::new(),
            model: "m".into(),
            config_hash: String::new(),
            started_at: 0,
            planned_vram,
            planned_ram,
            health: "healthy".into(),
            heartbeat_at: 0,
            children: vec![],
            config: None,
        };
        let live = [entry("p", 100, 200), entry("x", 1, 2), entry("y", 10, 20)];
        assert_eq!(planned_by_others(&live, "p"), (11, 22));
    }

    #[test]
    fn a_pass_without_expert_reads_hits_everything() {
        assert_eq!(exl3_hit_rate([5, 2, 1, 9], [5, 2, 1, 9]), 1.0);
        assert_eq!(exl3_hit_rate([0; 4], [6, 2, 2, 5]), 0.8);
    }

    #[test]
    fn replies_match_only_byte_for_byte() {
        let m = |s: &str| Metrics {
            greedy: vec![exl3_greedy(s)],
            ..metrics(&[Pass {
                ttft_ms: vec![1.0],
                tok_s: 1.0,
                hit_rate: 1.0,
            }])
        };
        assert!(greedy_matches(&m("abc"), &m("abc")));
        assert!(!greedy_matches(&m("abd"), &m("abc")));
        assert!(!greedy_matches(&m("ab"), &m("abc")));
    }

    #[test]
    fn folded_ubatch_axis_and_reservation() {
        let mut axes = vec![Axis::PrefillUbatch(vec![512, 1024, 2048])];
        fold_defaults(&mut axes, &config(16_384));
        assert!(matches!(&axes[0], Axis::PrefillUbatch(v) if v == &[0, 1024, 2048]));
        assert_eq!(max_ubatch_knobs(&axes).prefill_ubatch, 2048);
        let mut c = config(16_384);
        apply(&mut c, &max_ubatch_knobs(&axes));
        assert_eq!(c.prefill_ubatch, 2048);
    }
}
