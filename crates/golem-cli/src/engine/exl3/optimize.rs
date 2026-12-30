//! What `golem optimize` sweeps and measures through the EXL3 engine.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Instant;

use golem_engine::config::EngineConfig;
use golem_registry::{Instance, Registry};
use golem_server::exl3_chunk;

use super::Exl3Engine;
use super::chat::{Answer, Chat};
use super::config::command_config;
use crate::engine::Engine as _;
use crate::optimize::{
    MAX_WARMUP, Measured, OptimizeArgs, PREFILL_RUNS, PREFILL_WORDS, PROMPTS, Pass, RUNS,
    STEADY_PP, Sweep, apply, evict, long_prompt, metrics, parse_axes, percentile,
};
use crate::profile::{Axis, Knobs, Metrics};

/// Length of the EXL3 parity reply to the long prompt.
const PARITY_TOKENS: u32 = 32;

pub(super) fn sweep(
    args: &OptimizeArgs,
    model: &Path,
    layers: &crate::config::Layers<'_>,
) -> Result<Sweep, Box<dyn Error>> {
    let model_name = Exl3Engine.default_name(model)?;
    let (config, requested_snapshot) =
        command_config(&model_name, model, &args.engine, layers, layers, 1)?;
    let asked = args.axes.as_deref().map(parse_axes).transpose()?;
    let axes = swept_axes(asked, &config)?;
    Ok(Sweep {
        ubatch: exl3_chunk(&config),
        config,
        requested_snapshot,
        mach: Exl3Engine.machine(),
        axes,
        model_name,
    })
}

/// The values that give the engine distinct chunks no longer than the long
/// prompt; the baseline's chunk is spelled 0.
fn ubatches(values: &[u32], config: &EngineConfig) -> Vec<u32> {
    let ctx = config.n_ctx.div_ceil(256) * 256;
    let chunk = |u: u32| (u.min(ctx) / 256 * 256).max(256);
    let words = PREFILL_WORDS.min(config.n_ctx / 4);
    let base = chunk(exl3_chunk(config));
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

/// The EXL3 engine honours `prefill_ubatch`, and `vram_experts_frac` without an
/// explicit device cache.
fn swept_axes(asked: Option<Vec<Axis>>, config: &EngineConfig) -> Result<Vec<Axis>, String> {
    let frac = config.device_cache_experts == 0;
    let named = asked.is_some();
    let asked = asked.unwrap_or_else(|| {
        let mut a = Vec::new();
        if frac {
            a.push(Axis::VramExpertsFrac(vec![1.0, 0.75, 0.5]));
        }
        a.push(Axis::PrefillUbatch(vec![512, 1024, 2048]));
        a
    });
    let mut out = Vec::new();
    for axis in asked {
        match axis {
            Axis::VramExpertsFrac(v) if frac => out.push(Axis::VramExpertsFrac(v)),
            Axis::PrefillUbatch(v) => {
                let v = ubatches(&v, config);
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
                    device_cache_experts, and prefill_ubatch with at least two distinct \
                    usable values"
                .into(),
        );
    }
    Ok(out)
}

fn hit_rate(before: [u64; 4], after: [u64; 4]) -> f64 {
    let [vram, ram, disk, _] = std::array::from_fn(|i| after[i] - before[i]);
    match vram + ram + disk {
        0 => 1.0,
        n => (vram + ram) as f64 / n as f64,
    }
}

fn ask(chat: &mut Chat, prompt: &str, max_tokens: u32) -> Result<Answer, Box<dyn Error>> {
    let history = [serde_json::json!({"role": "user", "content": prompt})];
    chat.ask(&history, max_tokens, &Default::default(), &mut |_| {})
}

/// The reply to `prompt` as a row of [`Metrics::greedy`].
fn greedy(
    chat: &mut Chat,
    prompt: &str,
    max_tokens: u32,
) -> Result<Vec<(i32, f32)>, Box<dyn Error>> {
    let (_, steps) = chat.ask_parity(prompt, max_tokens, &Default::default())?;
    Ok(steps.iter().map(|p| (p.token, p.top1 - p.top2)).collect())
}

fn pass(chat: &mut Chat, max_tokens: u32) -> Result<Pass, Box<dyn Error>> {
    let before = chat.experts().unwrap_or_default();
    let mut ttft_ms = Vec::new();
    let (mut tokens, mut decode_s) = (0u64, 0f64);
    for prompt in PROMPTS {
        let a = ask(chat, prompt, max_tokens)?;
        ttft_ms.push(a.ttft.unwrap_or(a.total).as_secs_f64() * 1e3);
        // A reply with no visible text has no decode time to count.
        if let Some(ttft) = a.ttft {
            tokens += u64::from(a.completion_tokens.saturating_sub(1));
            decode_s += (a.total - ttft).as_secs_f64();
        }
    }
    Ok(Pass {
        ttft_ms,
        tok_s: if decode_s > 0.0 {
            tokens as f64 / decode_s
        } else {
            0.0
        },
        hit_rate: hit_rate(before, chat.experts().unwrap_or_default()),
    })
}

fn prefill_ms(chat: &mut Chat, n_ctx: u32, run: usize) -> Result<f64, Box<dyn Error>> {
    let a = ask(chat, &long_prompt(n_ctx, run), 1)?;
    Ok(a.total.as_secs_f64() * 1e3)
}

/// What the entries other than `parent` have planned, (VRAM, RAM).
fn planned_by_others(live: &[Instance], parent: &str) -> (u64, u64) {
    live.iter()
        .filter(|i| i.id != parent)
        .fold((0, 0), |(v, r), i| (v + i.planned_vram, r + i.planned_ram))
}

/// One child's measurement; parity is the greedy tokens.
pub(super) fn measure(
    args: &OptimizeArgs,
    knobs: &Knobs,
    layers: &crate::config::Layers<'_>,
    model: &Path,
    parent: &str,
) -> Result<Measured, Box<dyn Error>> {
    let name = Exl3Engine.default_name(model)?;
    let (mut config, _) = command_config(&name, model, &args.engine, layers, layers, 1)?;
    apply(&mut config, knobs);
    let (reg, parent) = (Registry::open()?, parent.to_owned());
    // No entry of its own: what others than the parent have planned.
    let reserve: golem_server::Reserve = Box::new(move |_| {
        reg.list_live()
            .map_or((0, 0), |live| planned_by_others(&live, &parent))
    });
    let (n_ctx, n_predict) = (config.n_ctx, config.n_predict);
    let weights = Exl3Engine.weight_files(model)?;
    evict(&weights)?;
    let t = Instant::now();
    let mut chat = Chat::load(&name, config, false, reserve)?;
    let load_s = t.elapsed().as_secs_f64();
    let (warm, cold) = measure_chat(&mut chat, &weights, n_ctx, n_predict, args.measure_prefill)?;
    chat.close()?;
    Ok(Measured { warm, cold, load_s })
}

/// (warm, cold) of a model that just loaded.
fn measure_chat(
    chat: &mut Chat,
    weights: &[PathBuf],
    n_ctx: u32,
    n_predict: u32,
    prefill: bool,
) -> Result<(Metrics, Metrics), Box<dyn Error>> {
    let mut cold = metrics(&[pass(chat, n_predict)?]);
    if prefill {
        evict(weights)?;
        cold.prefill_ms = prefill_ms(chat, n_ctx, 0)?;
    }
    let mut last = cold.hit_rate;
    for _ in 0..MAX_WARMUP {
        let h = pass(chat, n_predict)?.hit_rate;
        let steady = (h - last).abs() < STEADY_PP;
        last = h;
        if steady {
            break;
        }
    }
    let passes = (0..RUNS)
        .map(|_| pass(chat, n_predict))
        .collect::<Result<Vec<_>, _>>()?;
    let mut warm = metrics(&passes);
    if prefill {
        let mut runs = (1..=PREFILL_RUNS)
            .map(|i| prefill_ms(chat, n_ctx, i))
            .collect::<Result<Vec<_>, _>>()?;
        warm.prefill_ms = percentile(&mut runs, 0.5);
    }
    for prompt in PROMPTS {
        warm.greedy.push(greedy(chat, prompt, n_predict)?);
    }
    // The short prompts fit in one chunk: only a long one shows that a
    // `prefill_ubatch` changed the output. Its own run number, so no timed
    // prefill has cached it.
    let long = long_prompt(n_ctx, PREFILL_RUNS + 1);
    warm.greedy.push(greedy(chat, &long, PARITY_TOKENS)?);
    Ok((warm, cold))
}

#[cfg(test)]
mod tests {
    use super::super::chat::tests::{Script, scripted};
    use super::*;

    fn exl3(ctx: u32, experts: u32) -> EngineConfig {
        EngineConfig {
            n_ctx: ctx,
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
            assert!(swept_axes(None, &exl3(ctx, 8)).is_err(), "{ctx}");
        }
        assert_eq!(
            knobs(swept_axes(None, &exl3(4096, 8))),
            [(512, 0.0), (1024, 0.0)]
        );
        assert_eq!(
            knobs(swept_axes(None, &exl3(16_384, 8))),
            [(512, 0.0), (1024, 0.0), (0, 0.0)]
        );
    }

    #[test]
    fn exl3_sweeps_only_what_the_engine_honours() {
        assert_eq!(
            knobs(swept_axes(None, &exl3(16_384, 0))),
            [
                (0, 1.0),
                (0, 0.75),
                (0, 0.5),
                (512, 0.0),
                (1024, 0.0),
                (0, 0.0)
            ]
        );
        let e = swept_axes(None, &exl3(1024, 8)).unwrap_err();
        assert!(e.contains("nothing to sweep"), "{e}");
        let asked = |s: &str, c| swept_axes(Some(parse_axes(s).unwrap()), &c).unwrap_err();
        for (axis, config) in [
            ("threads=8", exl3(16_384, 0)),
            ("vram_experts_frac=0.5", exl3(16_384, 8)),
        ] {
            let name = axis.split('=').next().unwrap();
            assert!(asked(axis, config).contains(name), "{axis}");
        }
        // The ctx is long enough here: only the values are too few.
        for few in ["prefill_ubatch=512", "prefill_ubatch=512,600"] {
            let e = asked(few, exl3(16_384, 8));
            assert!(e.contains("two distinct usable values"), "{e}");
            assert!(!e.contains("ctx"), "{e}");
        }
    }

    #[test]
    fn exl3_measures_in_order_and_compares_a_long_reply() {
        for prefill in [true, false] {
            let (mut chat, t) = scripted(Script::Answer);
            let (warm, cold) = measure_chat(&mut chat, &[], 4096, 4, prefill).unwrap();
            chat.close().unwrap();
            let asked = t.join().unwrap();

            let short = PROMPTS.map(|p| (p.to_owned(), 4, false));
            let long = |run, tokens, parity| (long_prompt(4096, run), tokens, parity);
            let mut want = short.to_vec();
            if prefill {
                want.push(long(0, 1, false));
            }
            // One warm-up pass: the hit rate is steady from the start.
            for _ in 0..1 + RUNS {
                want.extend(short.clone());
            }
            if prefill {
                want.extend([1, 2, 3].map(|run| long(run, 1, false)));
            }
            want.extend(PROMPTS.map(|p| (p.to_owned(), 4, true)));
            want.push(long(4, 32, true));
            assert_eq!(asked.len(), want.len());
            for (i, (m, (prompt, tokens, parity))) in asked.iter().zip(&want).enumerate() {
                assert!(m["prompt"].as_str().unwrap().contains(prompt), "{i}: {m}");
                assert_eq!(m["max_tokens"], *tokens, "{i}");
                assert_eq!(m["parity"] == true, *parity, "{i}: {m}");
            }
            let rows: Vec<_> = asked[asked.len() - 3..]
                .iter()
                .zip([4, 4, 32])
                .map(|(m, n)| vec![(m["prompt"].as_str().unwrap().len() as i32, 0.5); n])
                .collect();
            assert_eq!(warm.greedy, rows);
            assert_eq!([warm.prefill_ms > 0.0, cold.prefill_ms > 0.0], [prefill; 2]);
        }
    }

    #[test]
    fn the_parents_entry_is_not_reserved_against_its_child() {
        let entry = |id: &str, planned_vram: u64, planned_ram: u64| Instance {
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
        assert_eq!(hit_rate([5, 2, 1, 9], [5, 2, 1, 9]), 1.0);
        assert_eq!(hit_rate([0; 4], [6, 2, 2, 5]), 0.8);
    }
}
