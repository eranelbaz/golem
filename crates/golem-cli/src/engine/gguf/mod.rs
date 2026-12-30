//! GGUF files, run by llama.cpp in this process.

use std::error::Error;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use golem_engine::config::EngineConfig;
use golem_engine::gguf::read_metadata;
use golem_llama_sys::{Backend, substrate_backend};
use golem_server::{WorkerHandle, spawn_worker_models};

use super::{Engine, Spawn};
use crate::serve::ServeArgs;

mod config;
mod nll;
mod optimize;
mod parity;
mod plan;
mod run;

#[cfg(test)]
pub(super) use config::tests::scratch_dir;

/// GGUF files, run by llama.cpp.
pub struct GgufEngine;

impl Engine for GgufEngine {
    fn name(&self) -> &'static str {
        "gguf"
    }

    fn model(&self) -> &'static str {
        "a GGUF model"
    }

    fn folder_models(&self) -> bool {
        false
    }

    /// By name too: a missing or broken file is then named by the load.
    fn detects(&self, path: &Path) -> bool {
        let magic = || {
            let mut m = [0; 4];
            let read = std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut m));
            read.is_ok() && m == golem_gguf::GGUF_MAGIC
        };
        !path.is_dir() && (path.extension().is_some_and(|e| e == "gguf") || magic())
    }

    fn weight_files(&self, path: &Path) -> Result<Vec<PathBuf>, Box<dyn Error>> {
        Ok(golem_gguf::shards(path)?)
    }

    fn pin(&self) -> String {
        const VENDOR_SHA: &str = include_str!("../../../../../vendor/VENDOR_SHA");
        format!("pin={}", crate::profile::content_sha(VENDOR_SHA))
    }

    fn prepare(&self) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn skips_exit_handlers(&self) -> bool {
        false
    }

    fn default_name(&self, path: &Path) -> Result<String, Box<dyn Error>> {
        Ok(read_metadata(path)?
            .kv_str("general.name")
            .map(str::to_owned)
            .unwrap_or_else(|| {
                path.file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default()
            }))
    }

    fn stamp(&self, path: &Path) -> Result<(u64, u64), Box<dyn Error>> {
        let meta = std::fs::metadata(path)?;
        Ok((meta.len(), crate::serve::mtime(&meta)?))
    }

    /// Every setting is one of this engine's.
    fn refused(
        &self,
        _: &ServeArgs,
        _: &crate::config::Layers<'_>,
    ) -> Result<Vec<String>, crate::config::ConfigError> {
        Ok(Vec::new())
    }

    fn config(
        &self,
        _: &str,
        path: &Path,
        args: &ServeArgs,
        l: &crate::config::Layers<'_>,
        parallel: u32,
        ram_free: u64,
    ) -> Result<(EngineConfig, Option<u64>), Box<dyn Error>> {
        crate::serve::check_parallel(
            parallel,
            std::env::var("GOLEM_ALLOW_PARALLEL").as_deref() == Ok("1"),
        )?;
        let (mut config, requested_snapshot) =
            config::engine_config(&args.engine, path, parallel, l, ram_free)?;
        if !args.no_warm_start {
            config.warm_state_dir = golem_placement::scores::journal_dir_from(
                crate::serve::data_root().as_deref().and_then(Path::to_str),
                std::env::var("GOLEM_INSTANCE").ok().as_deref(),
            );
        }
        Ok((config, requested_snapshot))
    }

    fn machine(&self) -> golem_plan::Machine {
        crate::plan::machine(None)
    }

    /// VRAM is the §10 device total when layers are offloaded to a GPU, RAM
    /// the pool + snapshots + staging ring + host overhead.
    /// Target: pool 63 + snapshots 4 + staging 3.7 + host 2 = 72.7 GiB RAM, and
    /// the whole 24 GiB device (the expert cache takes what the rest leaves).
    fn planned(
        &self,
        config: &EngineConfig,
        mach: &golem_plan::Machine,
    ) -> Result<(u64, u64), Box<dyn Error>> {
        let facts = config.model_facts.ok_or("model facts unresolved")?;
        let mut input = golem_plan::PlanInput {
            ctx: config.n_ctx,
            parallel: config.parallel,
            prefill_ubatch: config.prefill_ubatch.min(config.n_ctx),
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
        input.vram_experts = explicit_cache_bytes(config, &facts, mach, &input);
        let planned_vram = if config.n_gpu_layers > 0 && substrate_backend() == Backend::Hip {
            golem_plan::total(&golem_plan::vram_terms(&facts, mach, &input))
        } else {
            0
        };
        // `ram_terms` substitutes the default pool for 0; no pool means 0 here.
        let planned_ram = golem_plan::ram_terms(&facts, mach, &input)
            .iter()
            .filter(|t| t.name != "ram_pool" || config.ram_experts_gib > 0)
            .map(|t| t.bytes)
            .sum();
        Ok((planned_vram, planned_ram))
    }

    fn spawn(&self, s: Spawn) -> Result<WorkerHandle, Box<dyn Error>> {
        Ok(spawn_worker_models(
            s.models,
            s.idle_unload,
            s.snapshot_release,
            s.preload,
            s.coresident,
            s.sinks,
        )?)
    }

    fn run(
        &self,
        args: &crate::run::RunArgs,
        model: &Path,
        l: crate::config::Layers<'_>,
    ) -> Result<(), Box<dyn Error>> {
        run::run(args, model, l)
    }

    fn plan(
        &self,
        args: &crate::plan::PlanArgs,
        _: &crate::config::Layers<'_>,
        start: crate::serve::StartModel<'_>,
    ) -> Result<i32, Box<dyn Error>> {
        plan::plan(args, start)
    }

    fn sweep(
        &self,
        args: &crate::optimize::OptimizeArgs,
        path: &Path,
        l: &crate::config::Layers<'_>,
    ) -> Result<crate::optimize::Sweep, Box<dyn Error>> {
        optimize::sweep(args, path, l)
    }

    fn check_candidate(
        &self,
        config: &EngineConfig,
        mach: &golem_plan::Machine,
        k: &crate::profile::Knobs,
    ) -> Result<(), Box<dyn Error>> {
        optimize::check_candidate(config, mach, k)
    }

    fn measure(
        &self,
        args: &crate::optimize::OptimizeArgs,
        k: &crate::profile::Knobs,
        path: &Path,
        l: &crate::config::Layers<'_>,
        _: &str,
    ) -> Result<crate::optimize::Measured, Box<dyn Error>> {
        optimize::measure(args, k, path, l)
    }

    #[cfg(test)]
    fn sample(&self) -> PathBuf {
        xtask::tiny_hybrid::cached_fixture()
    }
}

/// `vram_experts` for the K the engine will run, by the engine's own
/// [`golem_plan::clamp_device_cache_k`]; 0 (derived) when unset. Admission
/// plans against the whole card (`mach`), the engine against free VRAM, so
/// the engine's K is never larger. A K the engine will refuse (max below
/// top-k) prices the top-k floor, never the derived whole card.
fn explicit_cache_bytes(
    config: &EngineConfig,
    facts: &golem_plan::ModelFacts,
    mach: &golem_plan::Machine,
    input: &golem_plan::PlanInput,
) -> u64 {
    device_cache_k_bytes(config.device_cache_experts, facts, mach, input)
}

/// [`explicit_cache_bytes`] for a bare device cache K.
fn device_cache_k_bytes(
    k: u32,
    facts: &golem_plan::ModelFacts,
    mach: &golem_plan::Machine,
    input: &golem_plan::PlanInput,
) -> u64 {
    let k = u64::from(k);
    let k =
        golem_plan::clamp_device_cache_k(facts, mach, input, k).unwrap_or(u64::from(facts.top_k));
    facts.device_cache_bytes(k)
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_gguf_file_is_known_by_its_name_or_its_magic() {
        use crate::engine::Engine as _;
        let d = super::scratch_dir("detects");
        for (name, bytes, want) in [
            ("blob", &b"GGUF\x03"[..], true),
            ("broken.gguf", b"text", true),
            ("other", b"text", false),
            ("short", b"GG", false),
        ] {
            std::fs::write(d.join(name), bytes).unwrap();
            assert_eq!(super::GgufEngine.detects(&d.join(name)), want, "{name}");
        }
        assert!(super::GgufEngine.detects(&d.join("missing.gguf")));
        std::fs::remove_dir_all(d).unwrap();
    }

    /// Real target, 24 GiB, ctx 4096: unset K → 0 (derived); K = 8 → 9 ×
    /// 644,022,272 B; K = 512 → clamped to the plan's max, never 513 slots.
    #[test]
    fn explicit_cache_bytes_clamps_to_what_fits() {
        let facts = golem_plan::ModelFacts {
            t_ne: 8_966_188_280,
            shexp: 1_123_024_896,
            n_expert: 288,
            top_k: 8,
            expert_layers: 42,
            first_expert_block: 0,
            max_plane_stride: 6_881_280,
            expert_bytes_total: 185_478_414_336,
            kv_per_token: 19_712,
            rs_bytes: 152_633_344,
            sparse_attn_layers: 11,
            dense_below_ctx: 2_052,
            exl3_k_max: 0,
        };
        let mach = golem_plan::Machine {
            vram_total: 24 << 30,
            ram_total: 93 << 30,
            ram_free: 88 << 30,
            rocm_overhead: golem_plan::ROCM_OVERHEAD,
        };
        let input = golem_plan::PlanInput {
            ctx: 4096,
            parallel: 1,
            ws: golem_plan::WS_MEASURED,
            ..Default::default()
        };
        let bytes = |k| {
            let config = golem_engine::config::EngineConfig {
                device_cache_experts: k,
                ..Default::default()
            };
            super::explicit_cache_bytes(&config, &facts, &mach, &input)
        };
        assert_eq!(bytes(0), 0);
        assert_eq!(bytes(8), 9 * 644_022_272);
        let max = golem_plan::max_device_cache_k(&facts, &mach, &input);
        assert!(max < 511);
        assert_eq!(bytes(512), (max + 1) * 644_022_272);
        let fits = golem_plan::PlanInput {
            vram_experts: bytes(512),
            ..input
        };
        assert!(golem_plan::plan(&facts, &mach, &fits).feasible);
        // ctx 1M: KV alone (19.7 GB) leaves max < top_k → top-k floor.
        let long = golem_plan::PlanInput {
            ctx: 1 << 20,
            ..input
        };
        assert!(golem_plan::max_device_cache_k(&facts, &mach, &long) < 8);
        let config = golem_engine::config::EngineConfig {
            device_cache_experts: 512,
            ..Default::default()
        };
        assert_eq!(
            super::explicit_cache_bytes(&config, &facts, &mach, &long),
            9 * 644_022_272
        );
    }

    #[test]
    fn gguf_config_checks_parallel() {
        use crate::engine::Engine as _;
        #[derive(clap::Parser)]
        struct P {
            #[command(flatten)]
            a: super::ServeArgs,
        }
        assert!(
            std::env::var_os("GOLEM_ALLOW_PARALLEL").is_none(),
            "unset GOLEM_ALLOW_PARALLEL"
        );
        let a = <P as clap::Parser>::parse_from(["serve"]).a;
        let l = crate::config::Layers::none();
        let e = super::GgufEngine
            .config("m", "/m.gguf".as_ref(), &a, &l, 2, 0)
            .unwrap_err();
        assert!(e.to_string().contains("GOLEM_ALLOW_PARALLEL"), "{e}");
    }
}
