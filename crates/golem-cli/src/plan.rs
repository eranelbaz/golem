//! `golem plan` (tech design §10): the per-tier memory table and a fit
//! verdict, without loading weights: from the GGUF header, or in `exl3` mode
//! from the EXL3 engine, which needs the GPU. Infeasible → exit 2 with a
//! `golem_plan_infeasible` envelope.

use std::error::Error;
use std::path::PathBuf;

use crate::config::Layers;
use crate::engine::Mode;
use crate::serve::StartModel;
use golem_plan::{Machine, Term, total};

pub(crate) const GIB: f64 = (1u64 << 30) as f64;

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
    /// the prompt chunk, whatever `prefill_stream` says.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub prefill_ubatch: Option<u32>,
    /// Device expert-cache cap; omitted = `--device-cache-experts`, else what
    /// the other VRAM terms leave.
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
    /// In exl3 mode what the desktop uses then does not count.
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

pub(crate) fn bytes(gib: Option<f64>) -> u64 {
    gib.map_or(0, |g| (g * GIB) as u64)
}

pub(crate) fn table(tier: &str, terms: &[Term], cap: u64) -> String {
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

/// Runs `golem plan`; returns the process exit code (0 fits, 2 infeasible).
pub fn plan(args: &PlanArgs) -> Result<i32, Box<dyn Error>> {
    let base = Layers::from_process()?;
    let mode = Mode::resolve(&base)?;
    let start = start(args, &base, mode)?;
    mode.engine().plan(args, &base, start)
}

/// The model to plan: what `serve` would start, except that a model of the
/// other mode named by flag or environment is refused, not skipped.
pub fn start<'a>(
    args: &PlanArgs,
    base: &Layers<'a>,
    mode: Mode,
) -> Result<StartModel<'a>, Box<dyn Error>> {
    if args.model.is_none() && (base.env)("GOLEM_MODEL").is_some() {
        crate::engine::check_kind(&base.model(None)?, mode)?;
    }
    crate::serve::start_model(
        base,
        mode,
        args.model.clone(),
        args.model_name
            .clone()
            .or_else(|| (base.env)("GOLEM_MODEL_NAME")),
        args.no_optimize_profile,
        (args.cache_type_k, args.cache_type_v),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tests::mode;

    #[test]
    fn a_named_model_of_the_other_mode_is_refused_and_a_listed_one_skipped() {
        let d = std::env::temp_dir().join(format!("golem-plan-named-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join("quantization_config.json"),
            r#"{"quant_method": "exl3"}"#,
        )
        .unwrap();
        let exl3 = d.to_str().unwrap();
        let gguf = "/m/g.gguf";
        let both = format!("[models.e]\npath = {exl3:?}\n[models.g]\npath = {gguf:?}\n");
        let plan = |mode, flag: Option<&str>, var: (&str, &str), toml: &str| {
            #[derive(clap::Parser)]
            struct P {
                #[command(flatten)]
                a: PlanArgs,
            }
            let mut argv = vec!["plan"];
            argv.extend(flag.map(|n| ["--model-name", n]).into_iter().flatten());
            let args = <P as clap::Parser>::parse_from(argv).a;
            let env = |k: &str| (k == var.0).then(|| var.1.to_owned());
            let base = Layers {
                file: toml::from_str(toml).unwrap(),
                profile: toml::Table::new(),
                path: None,
                env: &env,
            };
            start(&args, &base, mode)
                .map(|s| s.path.display().to_string())
                .map_err(|e| e.to_string())
        };
        let unset = ("", "");
        for (mode, own, other, own_name, other_name) in [
            (mode("gguf"), gguf, exl3, "g", "e"),
            (mode("exl3"), exl3, gguf, "e", "g"),
        ] {
            let refused = Err(crate::engine::check_kind(other.as_ref(), mode).unwrap_err());
            let own = Ok(own.to_owned());
            let only_other = format!("[models.x]\npath = {other:?}\n");
            assert_eq!(plan(mode, None, ("GOLEM_MODEL", other), &both), refused);
            assert_eq!(plan(mode, Some(other_name), unset, &both), refused);
            let var = ("GOLEM_MODEL_NAME", other_name);
            assert_eq!(plan(mode, None, var, &both), refused);
            assert_eq!(plan(mode, Some("x"), unset, &only_other), refused);
            // The flag wins over the variable.
            assert_eq!(plan(mode, Some(own_name), var, &both), own);
            // What only golem.toml lists is skipped, as `serve` does.
            assert_eq!(plan(mode, None, unset, &both), own);
            let top = format!("model = {other:?}\n{both}");
            assert_eq!(plan(mode, None, unset, &top), own);
            let e = plan(mode, Some("nope"), unset, &both).unwrap_err();
            assert!(e.contains("names no [models.*] entry"), "{e}");
        }
    }
}
