//! The plan of an EXL3 folder, sized by the engine and admitted as `serve`
//! admits it.

use std::error::Error;

use golem_api::{ErrorCode, ErrorEnvelope};
use golem_engine::config::EngineConfig;
use golem_plan::Term;
use golem_server::{Exl3Card, Exl3Plan};

use super::Exl3Engine;
use super::config::command_config;
use super::python::{Python, start};
use crate::engine::Engine as _;
use crate::plan::{GIB, PlanArgs, bytes, table};
use crate::run::EngineArgs;
use crate::serve::StartModel;

/// The engine flags of `args`; an error names one the engine cannot honour.
/// Every field is named, so a new flag does not compile until it is sorted.
fn engine_args(args: &PlanArgs) -> Result<EngineArgs, String> {
    let PlanArgs {
        model: _,
        model_name: _,
        ctx,
        parallel: _, // read by plan
        prefill_ubatch,
        vram_experts_gib: _, // read by card
        device_cache_experts,
        vram_experts_frac,
        vram_reserve_gib,
        ram_experts_gib,
        snapshot_ram_gib,
        vram_gib: _, // read by card
        cache_type_k,
        cache_type_v,
        victim_ring,
        no_optimize_profile,
        json: _,
    } = args;
    if victim_ring.is_some() {
        return Err("--victim-ring: not available in exl3 mode".into());
    }
    #[derive(clap::Parser)]
    struct Defaults {
        #[command(flatten)]
        engine: EngineArgs,
    }
    let mut e = <Defaults as clap::Parser>::parse_from(["plan"]).engine;
    e.ctx = *ctx;
    e.cache_type_k = *cache_type_k;
    e.cache_type_v = *cache_type_v;
    e.ram_experts_gib = *ram_experts_gib;
    e.device_cache_experts = *device_cache_experts;
    e.vram_experts_frac = *vram_experts_frac;
    e.vram_reserve_gib = *vram_reserve_gib;
    e.prefill_ubatch = *prefill_ubatch;
    e.snapshot_ram_gib = *snapshot_ram_gib;
    e.no_optimize_profile = *no_optimize_profile;
    Ok(e)
}

/// The card `args` ask to plan for.
fn card(args: &PlanArgs) -> Exl3Card {
    Exl3Card {
        vram_total: args.vram_gib.map(|g| bytes(Some(g))),
        vram_experts: args.vram_experts_gib.map(|g| bytes(Some(g))),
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

/// `serve`'s configuration, without its full re-hash: a plan stays quick.
fn plan_config(
    name: &str,
    path: &std::path::Path,
    engine: &EngineArgs,
    l: &crate::config::Layers<'_>,
    base: &crate::config::Layers<'_>,
    parallel: u32,
) -> Result<EngineConfig, Box<dyn Error>> {
    let (mut config, _) = command_config(name, path, engine, l, base, parallel)?;
    config.full_verify = false;
    Ok(config)
}

/// Asks the engine what loading `cfg` would use.
fn plan_sizes(
    cfg: &EngineConfig,
    others: (u64, u64),
    coresident: bool,
    card: Exl3Card,
) -> Result<Exl3Plan, Box<dyn Error>> {
    let python = Python::find()?;
    let (link, engine) = start(|fd| python.script(fd))?;
    let plan = golem_server::exl3_plan(cfg, others, coresident, card, link);
    let _ = engine.join();
    Ok(plan?)
}

pub(super) fn plan(
    args: &PlanArgs,
    base: &crate::config::Layers<'_>,
    start: StartModel<'_>,
) -> Result<i32, Box<dyn Error>> {
    let engine = engine_args(args)?;
    let name = match start.name {
        Some(n) => n,
        None => Exl3Engine.default_name(&start.path)?,
    };
    let parallel = start.layers.get(args.parallel, "parallel", 1)?;
    let mut config = plan_config(&name, &start.path, &engine, &start.layers, base, parallel)?;
    if args.vram_gib.is_some()
        && start
            .layers
            .opt(engine.vram_reserve_gib, "vram_reserve_gib")?
            .is_none()
        && let Some(total) = card(args).vram_total
    {
        config.vram_reserve_bytes = Some(golem_plan::default_vram_reserve(total));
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
    let mut mach = Exl3Engine.machine();
    let card = card(args);
    mach.vram_total = card.vram_total.unwrap_or(mach.vram_total);
    let coresident = base.get(None, "coresident", false)?;
    let p = match plan_sizes(&config, others, coresident, card) {
        Ok(p) => p,
        Err(e) => return refusal(e),
    };
    let (vram, ram) = Exl3Engine.planned(&config, &mach)?;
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
    fn a_plan_never_rehashes_the_model() {
        let tmp = tempfile::tempdir().unwrap();
        let d = tmp.path();
        std::fs::write(
            d.join("quantization_config.json"),
            r#"{"quant_method": "exl3"}"#,
        )
        .unwrap();
        let l = crate::config::Layers {
            file: toml::from_str("full_verify = true").unwrap(),
            ..crate::config::Layers::none()
        };
        let engine = engine_args(&args(&["plan"])).unwrap();
        let c = plan_config("a", d, &engine, &l, &l, 1).unwrap();
        assert!(!c.full_verify);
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
        let e = engine_args(&a).unwrap();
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
    }

    #[test]
    fn flags_the_exl3_engine_cannot_honour_are_refused_by_name() {
        let e = engine_args(&args(&["plan", "--victim-ring", "2"])).unwrap_err();
        assert!(e.contains("--victim-ring"), "{e}");
        assert!(engine_args(&args(&["plan", "--ctx", "4096"])).is_ok());
    }

    #[test]
    fn the_card_to_plan_for_is_this_one_unless_a_flag_says_otherwise() {
        let sizes = |a: &[&str]| {
            let c = card(&args(a));
            (c.vram_total, c.vram_experts)
        };
        assert_eq!(sizes(&["plan"]), (None, None));
        assert_eq!(
            sizes(&["plan", "--vram-gib", "16", "--vram-experts-gib", "4.5"]),
            (Some(16 << 30), Some(9 << 29))
        );
    }

    #[test]
    fn an_infeasible_exl3_plan_exits_2_and_other_errors_do_not() {
        use golem_engine::error::EngineError;
        let no = Box::new(EngineError::Exl3Infeasible("too big".into()));
        assert_eq!(refusal(no).unwrap(), 2);
        assert!(refusal(Box::new(EngineError::Exl3("broken".into()))).is_err());
    }
}
