//! `golem plan` (tech design §10): the per-tier memory table and a fit
//! verdict, without loading weights: from the GGUF header, or in `exl3` mode
//! from the EXL3 engine, which needs the GPU. Infeasible → exit 2 with a
//! `golem_plan_infeasible` envelope.

use std::error::Error;
use std::path::PathBuf;

use crate::mode::Mode;
use crate::run::{EngineArgs, Gib};
use golem_api::{ErrorCode, ErrorEnvelope};
use golem_plan::{Machine, ModelFacts, PlanInput, PlanReport, Term, WS_MEASURED, total};

const GIB: f64 = (1u64 << 30) as f64;

/// Arguments of the `plan` subcommand.
#[derive(Debug, clap::Args)]
pub struct PlanArgs {
    /// Path to the GGUF model file (first shard of a split), or the EXL3
    /// folder with `mode = "exl3"`; else `GOLEM_MODEL`, else `model` in
    /// `golem.toml`, else the `[models.*]` entry named by `--model-name`.
    pub model: Option<PathBuf>,
    /// `[models.<NAME>]` entry of `golem.toml` to plan when no `model` is
    /// set; flag > `GOLEM_MODEL_NAME` > the first entry.
    #[arg(long, value_name = "NAME")]
    pub model_name: Option<String>,
    /// Context length per sequence; resolved like `serve --ctx` (flag > env >
    /// `[models.*]` > golem.toml > engine default 256).
    #[arg(long, value_parser = clap::value_parser!(u32).range(2..))]
    pub ctx: Option<u32>,
    /// Concurrent sequences [default: 1].
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub parallel: Option<u32>,
    /// Streamed prefill ubatch; prefill streaming (§7.6) is assumed on.
    /// Resolved like `serve --prefill-ubatch` [default: 2048]. In exl3 mode
    /// streaming is not assumed; refused without `prefill_stream`.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub prefill_ubatch: Option<u32>,
    /// Device expert-cache cap; omitted = `--device-cache-experts`, else what
    /// the other VRAM terms leave. Refused in exl3 mode.
    #[arg(long, value_name = "GIB", conflicts_with = "device_cache_experts")]
    pub vram_experts_gib: Option<f64>,
    /// Pinned per-layer device expert-cache size, priced as `serve` clamps
    /// it; resolved like `serve --device-cache-experts` (0 = derived).
    #[arg(long, value_name = "EXPERTS")]
    pub device_cache_experts: Option<u32>,
    /// Fraction (0, 1] of the derived device expert-cache allowance; same knob
    /// as `run --vram-experts-frac` [default: 1].
    #[arg(long, value_parser = frac, conflicts_with = "vram_experts_gib")]
    pub vram_experts_frac: Option<f32>,
    /// VRAM held back for other GPU clients (compositor, browsers); resolved
    /// like `serve`, else max(1.5 GiB, 6 % of device VRAM).
    #[arg(long, value_name = "GIB", value_parser = crate::run::parse_gib)]
    pub vram_reserve_gib: Option<f64>,
    /// Host expert-pool cap, floored to whole GiB as `serve` does (so [0, 1)
    /// is rejected); resolved like `serve`, else min(0.75 · free RAM, Σ
    /// expert bytes).
    #[arg(long, value_name = "GIB", value_parser = crate::run::parse_gib)]
    pub ram_experts_gib: Option<f64>,
    /// State-snapshot arena; resolved like `serve`, else the §7.1 default
    /// max(2 GiB, 2 × floor).
    #[arg(long, value_name = "GIB", value_parser = crate::run::parse_gib)]
    pub snapshot_ram_gib: Option<f64>,
    /// Device VRAM; omitted = the HIP device's total (HIP builds), else 24.
    /// Refused in exl3 mode.
    #[arg(long, value_name = "GIB")]
    pub vram_gib: Option<f64>,
    /// K cache element type the KV term is priced at; resolved like
    /// `run --cache-type-k` (flag > env > golem.toml > f16).
    #[arg(long, value_name = "TYPE")]
    pub cache_type_k: Option<golem_plan::KvCacheType>,
    /// V cache element type the KV term is priced at (as `--cache-type-k`).
    #[arg(long, value_name = "TYPE")]
    pub cache_type_v: Option<golem_plan::KvCacheType>,
    /// VRAM victim ring slots priced as a VRAM term (as `run --victim-ring`;
    /// flag > golem.toml `victim_ring_slots` > 0 = off). Refused in exl3 mode.
    #[arg(long, value_name = "N")]
    pub victim_ring: Option<u32>,
    /// Ignore the saved `golem optimize` profile for this model (as `serve`).
    #[arg(long)]
    pub no_optimize_profile: bool,
    /// Machine-readable report on stdout.
    #[arg(long)]
    pub json: bool,
}

fn frac(s: &str) -> Result<f32, String> {
    let f: f32 = s.parse().map_err(|e| format!("{s}: {e}"))?;
    if f > 0.0 && f <= 1.0 {
        Ok(f)
    } else {
        Err(format!("{s} outside (0, 1]"))
    }
}

fn bytes(gib: Option<f64>) -> u64 {
    gib.map_or(0, |g| (g * GIB) as u64)
}

/// The three §10 governing numbers.
#[derive(Debug, serde::Serialize)]
struct Governing {
    vram_headroom: i64,
    ram_pool: u64,
    kv_per_token: u64,
}

fn governing(m: &ModelFacts, r: &PlanReport) -> Governing {
    Governing {
        vram_headroom: r.vram_headroom,
        ram_pool: r.term("ram_pool"),
        kv_per_token: m.kv_per_token,
    }
}

/// `golem_plan_infeasible` with the failing inequality and, as detail, the
/// per-tier overrun in bytes.
pub fn infeasible_envelope(r: &PlanReport) -> ErrorEnvelope {
    let over = |h: i64| u64::try_from(-h).unwrap_or(0);
    ErrorEnvelope::with_detail(
        ErrorCode::PlanInfeasible,
        r.violation().unwrap_or_default(),
        Some(serde_json::json!({
            "vram_overrun": over(r.vram_headroom),
            "ram_overrun": over(r.ram_headroom),
            "largest_fitting_ubatch": r.largest_fitting_ubatch,
            "device_expert_cache": r.term("device_expert_cache"),
            "min_device_expert_cache": r.min_device_expert_cache,
        })),
    )
}

fn table(tier: &str, terms: &[Term], cap: u64) -> String {
    let mut s = format!("{tier}\n");
    for t in terms {
        let name = t.name.replace('.', "  └ ");
        s += &format!("  {name:<22} {:>10.2} GiB\n", t.bytes as f64 / GIB);
    }
    s += &format!(
        "  {:<22} {:>10.2} GiB of {:.2} GiB\n",
        "total",
        total(terms) as f64 / GIB,
        cap as f64 / GIB
    );
    s
}

/// This machine; `vram_gib` overrides the device total (HIP builds read it,
/// else 24 GiB).
pub fn machine(vram_gib: Option<f64>) -> Machine {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    Machine {
        vram_total: vram_gib
            .map(|g| bytes(Some(g)))
            .or_else(|| golem_engine::session::device_vram().map(|(_, t)| t))
            .unwrap_or(24 << 30),
        ram_total: sys.total_memory(),
        ram_free: sys.available_memory(),
        rocm_overhead: golem_plan::ROCM_OVERHEAD,
    }
}

fn engine_args(args: &PlanArgs) -> EngineArgs {
    #[derive(clap::Parser)]
    struct Defaults {
        #[command(flatten)]
        engine: EngineArgs,
    }
    let mut e = <Defaults as clap::Parser>::parse_from(["plan"]).engine;
    e.ctx = args.ctx;
    e.cache_type_k = args.cache_type_k;
    e.cache_type_v = args.cache_type_v;
    e.ram_experts_gib = args.ram_experts_gib;
    e.device_cache_experts = args.device_cache_experts;
    e.vram_experts_frac = args.vram_experts_frac;
    e.vram_reserve_gib = args.vram_reserve_gib;
    e.prefill_ubatch = args.prefill_ubatch;
    e.snapshot_ram_gib = args.snapshot_ram_gib;
    e.no_optimize_profile = args.no_optimize_profile;
    e
}

fn refuse_flags(args: &PlanArgs) -> Result<(), String> {
    let set = [
        ("--vram-experts-gib", args.vram_experts_gib.is_some()),
        ("--vram-gib", args.vram_gib.is_some()),
        ("--victim-ring", args.victim_ring.is_some()),
    ];
    match set.iter().find(|(_, on)| *on) {
        Some((flag, _)) => Err(format!("{flag}: not available in exl3 mode")),
        None => Ok(()),
    }
}

fn not_fitting(why: String) -> i32 {
    eprintln!("{}", ErrorEnvelope::new(ErrorCode::PlanInfeasible, why));
    2
}

/// Exit code of a failed sizing: 2 only when the model does not fit.
fn refusal(e: Box<dyn Error>) -> Result<i32, Box<dyn Error>> {
    use golem_engine::error::EngineError;
    match e.downcast_ref::<EngineError>() {
        Some(EngineError::Exl3Infeasible(why)) => Ok(not_fitting(why.clone())),
        _ => Err(e),
    }
}

/// The plan of an EXL3 folder, sized by the engine and admitted as `serve`
/// admits it.
pub(crate) fn plan_exl3(
    args: &PlanArgs,
    base: &crate::config::Layers<'_>,
) -> Result<i32, Box<dyn Error>> {
    refuse_flags(args)?;
    let engine = engine_args(args);
    let start = crate::serve::start_model(
        base,
        Mode::Exl3,
        args.model.clone(),
        args.model_name
            .clone()
            .or_else(|| (base.env)("GOLEM_MODEL_NAME")),
        args.no_optimize_profile,
        (args.cache_type_k, args.cache_type_v),
    )?;
    let files = Mode::Exl3.files();
    let name = match start.name {
        Some(n) => n,
        None => files.default_name(&start.path)?,
    };
    let parallel = start.layers.get(args.parallel, "parallel", 1)?;
    let (config, _) =
        crate::exl3::command_config(&name, &start.path, &engine, &start.layers, base, parallel)?;
    if args.prefill_ubatch.is_some() && !config.prefill_stream {
        return Err(
            "--prefill-ubatch: the exl3 engine ignores it without prefill_stream; set it in \
             golem.toml or GOLEM_PREFILL_STREAM=true"
                .into(),
        );
    }
    let running = golem_registry::Registry::open()?.list_live()?;
    let others = running
        .iter()
        .fold((0, 0), |(v, r), i| (v + i.planned_vram, r + i.planned_ram));
    eprintln!(
        "other instances: {:.2} GiB VRAM, {:.2} GiB RAM",
        others.0 as f64 / GIB,
        others.1 as f64 / GIB
    );
    // Before Python takes RAM in this process, as `serve` reads it.
    let mach = files.machine();
    let coresident = base.get(None, "coresident", false)?;
    let p = match crate::exl3::plan_sizes(&config, others, coresident) {
        Ok(p) => p,
        Err(e) => return refusal(e),
    };
    let (vram, ram) = files.planned(&config, &mach)?;
    let admitted = golem_registry::admit(&running, vram, ram, &mach, false);
    if args.json {
        println!("{}", serde_json::to_string(&p)?);
    } else {
        let term = |name, bytes| Term { name, bytes };
        let vram = [
            term("others", p.others),
            term("reserve", p.reserve),
            term("driver", p.driver),
            term("work", p.work),
            term("other_weights", p.other_weights),
            term("state", p.state),
            term("experts", p.experts_vram),
        ];
        let ram = [
            term("ram_pool", p.pool),
            term("state_snapshots", p.snapshots),
            term("host_overhead", p.host),
        ];
        print!("{}", table("VRAM", &vram, p.total));
        print!("{}", table("RAM", &ram, mach.ram_free));
        println!("experts per layer in VRAM: {} of {}", p.per_layer, p.count);
        for note in &p.notes {
            println!("note: {note}");
        }
        println!(
            "verdict: {}",
            if admitted.is_ok() {
                "fits"
            } else {
                "infeasible"
            }
        );
    }
    Ok(match admitted {
        Ok(()) => 0,
        Err(e) => not_fitting(e.error.message),
    })
}

/// Runs `golem plan`; returns the process exit code (0 fits, 2 infeasible).
pub fn plan(args: &PlanArgs) -> Result<i32, Box<dyn Error>> {
    let base = crate::config::Layers::from_process()?;
    Mode::resolve(&base)?.files().plan(args, &base)
}

/// The §10 plan of a GGUF model, from its header.
pub(crate) fn plan_gguf(
    args: &PlanArgs,
    base: &crate::config::Layers<'_>,
) -> Result<i32, Box<dyn Error>> {
    if let Some(model) = &args.model {
        crate::mode::gguf_only("plan", model)?;
    }
    let cache_flags = (args.cache_type_k, args.cache_type_v);
    let start = crate::serve::start_model(
        base,
        Mode::Gguf,
        args.model.clone(),
        args.model_name
            .clone()
            .or_else(|| (base.env)("GOLEM_MODEL_NAME")),
        args.no_optimize_profile,
        cache_flags,
    )?;
    let (model, l) = (start.path, start.layers);
    let d = golem_engine::config::EngineConfig::default();
    let (k, v) = l.cache_types(cache_flags)?;
    let m = ModelFacts::from_gguf_kv(&model, k, v)?;
    let mach = machine(args.vram_gib);
    let ctx = l.get(args.ctx, "ctx", d.n_ctx)?;
    let parallel = l.get(args.parallel, "parallel", 1)?;
    let snapshot_ram = match l.opt(args.snapshot_ram_gib.map(Gib), "snapshot_ram_gib")? {
        Some(Gib(g)) => bytes(Some(g)),
        None => golem_plan::snapshot_arena(&m, parallel, ctx).1,
    };
    let ram_experts = l.opt(args.ram_experts_gib.map(Gib), "ram_experts_gib")?;
    // `serve` floors to whole GiB, so [0, 1) runs with no pool, which the
    // assumed prefill stream needs; `Pooled { 0 }` would price the default.
    if let Some(Gib(g)) = ram_experts
        && g < 1.0
    {
        return Err(format!(
            "ram_experts_gib {g} (--ram-experts-gib / GOLEM_RAM_EXPERTS_GIB / \
             golem.toml) floors to 0 GiB: no expert pool, but plan assumes \
             prefill streaming, which needs one; use >= 1 or leave it unset"
        )
        .into());
    }
    // EXL3 experts have no streamed prefill: the engine turns it off.
    let stream = m.exl3_k_max == 0;
    let mut input = PlanInput {
        ctx,
        parallel,
        prefill_ubatch: if stream {
            l.get(args.prefill_ubatch, "prefill_ubatch", d.prefill_ubatch)?
        } else {
            d.batch_tokens
        }
        .min(ctx),
        prefill_stream: stream,
        vram_experts: bytes(args.vram_experts_gib),
        experts: golem_plan::ExpertResidency::Pooled {
            ram_experts: bytes(ram_experts.map(|Gib(g)| g.floor())),
        },
        snapshot_ram,
        vram_reserve: l
            .opt(args.vram_reserve_gib.map(Gib), "vram_reserve_gib")?
            .map_or_else(
                || golem_plan::default_vram_reserve(mach.vram_total),
                |Gib(g)| bytes(Some(g)),
            ),
        victim_ring_slots: l.get(args.victim_ring, "victim_ring_slots", 0)?,
        ws: WS_MEASURED,
    };
    if args.vram_experts_gib.is_none() {
        let k = l.get(args.device_cache_experts, "device_cache_experts", 0)?;
        input.vram_experts = crate::serve::device_cache_k_bytes(k, &m, &mach, &input);
    }
    let frac = l.get(
        args.vram_experts_frac,
        "vram_experts_frac",
        d.vram_experts_frac,
    )?;
    let r = golem_plan::plan_at_frac(&m, &mach, &input, frac);
    let g = governing(&m, &r);
    if args.json {
        println!(
            "{}",
            serde_json::json!({
                "model": m, "machine": mach, "input": input,
                "report": r, "governing": g,
                "verdict": if r.feasible { "fits" } else { "infeasible" },
            })
        );
    } else {
        print!("{}", table("VRAM", &r.vram, mach.vram_total));
        print!("{}", table("RAM", &r.ram, mach.ram_free));
        println!(
            "VRAM headroom {:.2} GiB | RAM pool {:.2} GiB | KV {} B/token",
            g.vram_headroom as f64 / GIB,
            g.ram_pool as f64 / GIB,
            g.kv_per_token
        );
        println!(
            "ws: fitted on gfx1100 ({} MiB floor, {} + {}·ctx B/ubatch token, \
             ≥ {}·ctx; {} below ctx {})",
            WS_MEASURED.base >> 20,
            WS_MEASURED.per_ubatch_token,
            WS_MEASURED.per_ubatch_ctx_token,
            WS_MEASURED.score_per_ubatch_ctx_token,
            WS_MEASURED.dense_per_ubatch_token,
            m.dense_below_ctx
        );
        println!(
            "verdict: {}",
            if r.feasible { "fits" } else { "infeasible" }
        );
    }
    if r.feasible {
        Ok(0)
    } else {
        eprintln!("{}", infeasible_envelope(&r));
        Ok(2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(a: &[&str]) -> PlanArgs {
        #[derive(clap::Parser)]
        struct P {
            #[command(flatten)]
            a: PlanArgs,
        }
        <P as clap::Parser>::parse_from(a).a
    }

    #[test]
    fn every_flag_reaches_the_exl3_config() {
        let a = args(&[
            "plan",
            "--ctx",
            "8192",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q4_0",
            "--ram-experts-gib",
            "40",
            "--device-cache-experts",
            "22",
            "--vram-experts-frac",
            "0.5",
            "--vram-reserve-gib",
            "4",
            "--prefill-ubatch",
            "1024",
            "--snapshot-ram-gib",
            "3",
            "--no-optimize-profile",
        ]);
        let e = engine_args(&a);
        assert!(e.no_optimize_profile);
        let c = e
            .to_config("/m".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(
            (
                c.n_ctx,
                c.ram_experts_gib,
                c.device_cache_experts,
                c.vram_experts_frac
            ),
            (8192, 40, 22, 0.5)
        );
        assert_eq!(
            (c.cache_type_k.to_string(), c.cache_type_v.to_string()),
            ("q8_0".into(), "q4_0".into())
        );
        assert_eq!(
            (c.vram_reserve_bytes, c.prefill_ubatch, c.snapshot_ram_bytes),
            (Some(4 << 30), 1024, Some(3 << 30))
        );
        assert!(!c.prefill_stream, "plan must not force it on");
    }

    #[test]
    fn flags_the_exl3_engine_cannot_honour_are_refused_by_name() {
        for (flag, value) in [
            ("--vram-experts-gib", "4"),
            ("--vram-gib", "24"),
            ("--victim-ring", "2"),
        ] {
            let e = refuse_flags(&args(&["plan", flag, value])).unwrap_err();
            assert!(e.contains(flag), "{e}");
        }
        assert!(refuse_flags(&args(&["plan", "--ctx", "4096"])).is_ok());
    }

    #[test]
    fn an_infeasible_exl3_plan_exits_2_and_other_errors_do_not() {
        use golem_engine::error::EngineError;
        let no = Box::new(EngineError::Exl3Infeasible("too big".into()));
        assert_eq!(refusal(no).unwrap(), 2);
        assert!(refusal(Box::new(EngineError::Exl3("broken".into()))).is_err());
    }

    #[test]
    fn envelope_names_the_inequality_and_overrun() {
        let r = PlanReport {
            vram: vec![Term {
                name: "t_ne",
                bytes: 25 << 30,
            }],
            ram: vec![],
            vram_headroom: -(1 << 30),
            ram_headroom: 0,
            min_device_expert_cache: 0,
            feasible: false,
            largest_fitting_ubatch: Some(2048),
        };
        let e = infeasible_envelope(&r).to_string();
        assert!(e.contains("golem_plan_infeasible"), "{e}");
        assert!(e.contains("VRAM 25.0 GiB > 24.0 GiB"), "{e}");
        assert!(
            e.contains("largest --prefill-ubatch that fits: 2048"),
            "{e}"
        );
        assert!(e.contains("\"vram_overrun\":1073741824"), "{e}");
        assert!(e.contains("\"min_device_expert_cache\":0"), "{e}");
    }
}
