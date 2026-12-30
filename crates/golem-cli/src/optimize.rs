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
use golem_registry::Registry;
use serde::{Deserialize, Serialize};

use crate::engine::Mode;
use crate::profile::{self, Axis, Knobs, Metrics, Profile, StopSweep};
use crate::run::EngineArgs;

const MIB: u64 = 1 << 20;
/// Free VRAM / locked RAM must return this close to the pre-sweep reading
/// after a child exits, before the next one starts.
const RETURN_SLACK: u64 = profile::SLACK;
const RETURN_WAIT: Duration = Duration::from_secs(30);
/// Total free-VRAM drift tolerated across the sweep before it stops.
const DRIFT_BUDGET: u64 = 1 << 30;
/// Measured runs per candidate (median).
pub(crate) const RUNS: usize = 5;
/// Warm-up stops once the RAM-pool hit rate moves less than 1 pp per turn.
pub(crate) const STEADY_PP: f64 = 0.01;
pub(crate) const MAX_WARMUP: usize = 10;
/// Fixed greedy prompt set, one turn each per run.
pub(crate) const PROMPTS: [&str; 2] = [
    "Explain in two sentences why the sky is blue.",
    "Write a haiku about a lighthouse in winter.",
];
/// Words of the long prefill prompt, capped at a quarter of ctx so the
/// rendered prompt fits (≈ 1.3 tokens/word → ≈ 4k tokens at the cap, the
/// #214 measurement shape).
pub(crate) const PREFILL_WORDS: u32 = 3000;
/// Warm long-prompt prefill runs (median).
pub(crate) const PREFILL_RUNS: usize = 3;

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
    pub(crate) warm: Metrics,
    pub(crate) cold: Metrics,
    pub(crate) load_s: f64,
}

/// A model's baseline and what to sweep around it.
pub(crate) struct Sweep {
    pub(crate) config: EngineConfig,
    pub(crate) requested_snapshot: Option<u64>,
    pub(crate) mach: golem_plan::Machine,
    pub(crate) axes: Vec<Axis>,
    pub(crate) model_name: String,
    /// The prompt chunk the engine runs `config` at.
    pub(crate) ubatch: u32,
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
    let mode = Mode::resolve(&layers)?;
    let model = crate::run::the_model(args.model.clone(), &layers, mode)?;
    let engine = mode.engine();
    #[cfg_attr(not(debug_assertions), allow(unused_mut))]
    let Sweep {
        config,
        requested_snapshot,
        mut mach,
        mut axes,
        model_name,
        ubatch,
    } = engine.sweep(args, &model, &layers)?;
    let fp = crate::engine::fingerprint(&model)?;
    let (free_vram, free_ram) = (profile::sysfs_vram().map_or(0, |(f, _)| f), mach.ram_free);
    fold_defaults(&mut axes, &config, ubatch);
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
        let r = engine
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
pub(crate) fn parse_axes(s: &str) -> Result<Vec<Axis>, Box<dyn Error>> {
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
fn fold_defaults(axes: &mut [Axis], config: &EngineConfig, ubatch: u32) {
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
            Axis::PrefillUbatch(v) => fold(v, |x| x == ubatch, 0),
        }
    }
}

/// `k` over the resolved baseline config; 0/false knobs keep it.
pub(crate) fn apply(config: &mut EngineConfig, k: &Knobs) {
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

/// Evicts the model's weight files from the page cache (cold measurement).
pub(crate) fn evict(weights: &[PathBuf]) -> Result<(), Box<dyn Error>> {
    for p in weights {
        let f = std::fs::File::open(p)?;
        let len = usize::try_from(f.metadata()?.len())?;
        golem_store::sys::drop_page_cache(&f, 0, len);
    }
    Ok(())
}

/// One prompt-set pass: per-turn TTFT and decode tok/s and
/// the pool hit rate over the pass.
pub(crate) struct Pass {
    pub(crate) ttft_ms: Vec<f64>,
    pub(crate) tok_s: f64,
    pub(crate) hit_rate: f64,
}

pub(crate) fn percentile(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    let i = ((p * v.len() as f64).ceil() as usize).clamp(1, v.len()) - 1;
    v[i]
}

pub(crate) fn metrics(passes: &[Pass]) -> Metrics {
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
pub(crate) fn long_prompt(n_ctx: u32, run: usize) -> String {
    let words = PREFILL_WORDS.min(n_ctx / 4) as usize;
    let mut prompt = format!("Run {run}. Summarize:");
    for i in 0..words {
        prompt.push_str([" the", " lighthouse", " keeper", " counts", " waves"][i % 5]);
    }
    prompt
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
        .engine()
        .measure(args, knobs, &model, &layers, parent)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn config(ctx: u32) -> EngineConfig {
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
    fn folded_ubatch_axis_and_reservation() {
        let mut axes = vec![Axis::PrefillUbatch(vec![512, 1024, 2048])];
        fold_defaults(&mut axes, &config(16_384), 512);
        assert!(matches!(&axes[0], Axis::PrefillUbatch(v) if v == &[0, 1024, 2048]));
        assert_eq!(max_ubatch_knobs(&axes).prefill_ubatch, 2048);
        let mut c = config(16_384);
        apply(&mut c, &max_ubatch_knobs(&axes));
        assert_eq!(c.prefill_ubatch, 2048);
    }
}
