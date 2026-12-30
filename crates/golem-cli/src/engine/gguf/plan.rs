//! The §10 plan of a GGUF model, from its header.

use std::error::Error;

use golem_api::{ErrorCode, ErrorEnvelope};
use golem_engine::config::EngineConfig;
use golem_plan::{ModelFacts, PlanInput, PlanReport, WS_MEASURED};

use super::config::manifest_beside;
use super::device_cache_k_bytes;
use crate::plan::{GIB, PlanArgs, bytes, machine, table};
use crate::run::{Gib, manifest_setting};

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
fn infeasible_envelope(r: &PlanReport) -> ErrorEnvelope {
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

pub(super) fn plan(
    args: &PlanArgs,
    start: crate::serve::StartModel<'_>,
) -> Result<i32, Box<dyn Error>> {
    let cache_flags = (args.cache_type_k, args.cache_type_v);
    let (model, l) = (start.path, start.layers);
    // `serve`'s start-time check, without its full re-hash: a plan stays quick.
    let check = EngineConfig {
        manifest_path: manifest_setting(None, &l)?.or_else(|| manifest_beside(&model)),
        read_paths: crate::disks::read_copies(&l.file, l.env)?,
        model_path: model.clone(),
        ..Default::default()
    };
    let warnings =
        golem_engine::verify::verify_start(&check).map_err(|e| match &check.manifest_path {
            Some(m) => format!("manifest {}: {e}", m.display()),
            None => e.to_string(),
        })?;
    for w in warnings {
        tracing::warn!("{w}");
    }
    let d = EngineConfig::default();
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
        input.vram_experts = device_cache_k_bytes(k, &m, &mach, &input);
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
    use golem_plan::Term;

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
