//! The llama.cpp configuration of a GGUF model: what is inferred, the §10 RAM
//! fit and the mlock preflight.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use golem_engine::config::{EngineConfig, PrefetchMode};
use golem_engine::gguf::read_metadata;
use golem_llama_sys::{Backend, substrate_backend};
use golem_placement::pool::{GgufPreadSource, StoreExpertSource};
use golem_store::ChunkQueue;

use crate::run::{EngineArgs, PlanInfeasible};
use crate::sys::memlock_limit;

/// Resolves the engine flags for `model`: §9.4 precedence, §9 inference
/// (printed), flag cross-checks, the §10 RAM fit and the mlock preflight —
/// shared by `run` and `serve` (`parallel` = decode slots, sizing the
/// snapshot floor). Also returns the requested (pre-fit) snapshot bytes,
/// the registry's config identity.
pub(super) fn engine_config(
    engine: &EngineArgs,
    model: &Path,
    parallel: u32,
    layers: &crate::config::Layers<'_>,
    ram_free: u64,
) -> Result<(EngineConfig, Option<u64>), Box<dyn Error>> {
    let mut config = engine.to_config(model.to_path_buf(), layers)?;
    let requested_snapshot = config.snapshot_ram_bytes;
    config.parallel = parallel;
    // §9 inference: explicit flags already won in `to_config`; fill the rest
    // from the model folder and the compiled backend.
    let inferred = infer_defaults(&mut config, engine.n_gpu_layers, suggest_pool_gib);
    if !inferred.is_empty() {
        eprintln!(
            "golem: inferred {}",
            inferred
                .iter()
                .map(|name| match *name {
                    "manifest" => format!(
                        "manifest={}",
                        config
                            .manifest_path
                            .as_deref()
                            .unwrap_or(Path::new(""))
                            .display()
                    ),
                    "n-gpu-layers" => format!("n-gpu-layers={}", config.n_gpu_layers),
                    _ => format!("ram-experts-gib={}", config.ram_experts_gib),
                })
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    if !config.read_paths.is_empty() && config.ram_experts_gib == 0 {
        return Err("read_paths needs the RAM expert pool, and no pool fits".into());
    }
    // §3.4 P3: the store path only exists behind the RAM expert pool; a
    // --manifest without the pool would silently decode off the plain GGUF
    // path while the user believes replicas are serving experts.
    if config.prefetch != PrefetchMode::Off && config.ram_experts_gib == 0 {
        return Err(
            "--prefetch requires --ram-experts-gib > 0: predictions steer the expert pool".into(),
        );
    }
    // Prefill stream (§7.6) drives the pool's byte sources and the device
    // slabs; without the pool there is nothing to stream from.
    if config.prefill_stream && config.ram_experts_gib == 0 {
        return Err(
            "--prefill-stream requires --ram-experts-gib > 0: streamed planes lease \
             pool slots and stage misses in the pool's store-backed reader"
                .into(),
        );
    }
    if config.manifest_path.is_some() && config.ram_experts_gib == 0 {
        return Err(
            "--manifest requires --ram-experts-gib > 0: the expert pool \
             is the only consumer of the store-backed source"
                .into(),
        );
    }
    let facts =
        golem_plan::ModelFacts::from_gguf_kv(model, config.cache_type_k, config.cache_type_v)?;
    if config.prefill_stream && facts.exl3_k_max > 0 {
        eprintln!("golem: prefill streaming does not support EXL3 experts yet: off");
        config.prefill_stream = false;
    }
    let (snap, pool) = fit_ram(&facts, ram_free, &config)?;
    if pool != config.ram_experts_gib {
        eprintln!(
            "golem: RAM short: expert pool shrunk {} -> {pool} GiB to keep {snap} B of state snapshots",
            config.ram_experts_gib
        );
        config.ram_experts_gib = pool;
    }
    config.snapshot_ram_bytes = Some(snap);
    config.model_facts = Some(facts);
    preflight_mlock(
        model,
        config
            .manifest_path
            .as_deref()
            .filter(|_| config.read_paths.is_empty()),
        config.ram_experts_gib,
        snap,
    )?;
    Ok((config, requested_snapshot))
}

/// §10 RAM admission, one rule: `ram_pool + snapshots + host_overhead +
/// staging_ring ≤ ram_free − 4 GiB`. Returns `(snapshot bytes, pool GiB)`.
/// Default snapshots `max(2 GiB, 2 × floor)` shrink to the floor first, then
/// the pool shrinks; below the floor the plan is infeasible (never clamped).
/// Target: 83 − 4 = 79 GiB; pool 63 + host 2 = 65 → 14 GiB left ≥ default
/// 4.0 GiB (floor 2.0 GiB at 100k ctx, parallel 1); `--prefill-stream` adds
/// an 11.09 GiB staging ring, leaving 2.9 GiB ≥ the floor, so snapshots take it.
fn fit_ram(
    facts: &golem_plan::ModelFacts,
    ram_free: u64,
    config: &EngineConfig,
) -> Result<(u64, u64), PlanInfeasible> {
    const GIB: u64 = 1 << 30;
    let budget = ram_free.saturating_sub(4 * GIB);
    let input = golem_plan::PlanInput {
        ctx: config.n_ctx,
        parallel: config.parallel,
        prefill_stream: config.prefill_stream,
        experts: golem_plan::ExpertResidency::Pooled {
            ram_experts: config.ram_experts_gib * GIB,
        },
        ..Default::default()
    };
    let mach = golem_plan::Machine {
        vram_total: 0,
        ram_total: 0,
        ram_free,
        rocm_overhead: 0,
    };
    // Everything but the pool and snapshots (host overhead, staging ring).
    let fixed: u64 = golem_plan::ram_terms(facts, &mach, &input)
        .iter()
        .filter(|t| t.name != "ram_pool" && t.name != "state_snapshots")
        .map(|t| t.bytes)
        .sum();
    let pool = config.ram_experts_gib * GIB;
    let (floor, default) = golem_plan::snapshot_arena(facts, config.parallel, config.n_ctx);
    let fits = |snap: u64, pool: u64| fixed + pool + snap <= budget;
    let want = match config.snapshot_ram_bytes {
        Some(n) if n > 0 && n < floor => {
            return Err(PlanInfeasible(format!(
                "--snapshot-ram-gib is {n} B, below the floor {floor} B (parallel {} × one \
                 {}-token snapshot); raise it or pass 0 to disable snapshots",
                config.parallel, config.n_ctx
            )));
        }
        Some(n) => n,
        None => default,
    };
    if fits(want, pool) {
        return Ok((want, config.ram_experts_gib));
    }
    // Only the planner default shrinks (toward the floor); an explicit size
    // is the user's call. Then the pool gives way.
    let snap = if config.snapshot_ram_bytes.is_none() {
        if fits(floor, pool) {
            return Ok((budget - fixed - pool, config.ram_experts_gib));
        }
        floor
    } else {
        want
    };
    let pool_room = budget.saturating_sub(fixed + snap) / GIB;
    if config.ram_experts_gib > 0 && pool_room >= 1 {
        return Ok((snap, pool_room.min(config.ram_experts_gib)));
    }
    let per_slot = budget.saturating_sub(fixed + pool) / u64::from(config.parallel.max(1));
    let max_ctx = per_slot.saturating_sub(facts.rs_bytes) / facts.kv_per_token.max(1);
    Err(PlanInfeasible(format!(
        "RAM: {snap} B of state snapshots + {pool} B expert pool + {fixed} B host/staging \
         exceed {budget} B (available {ram_free} B − 4 GiB headroom); largest --ctx that \
         fits: {max_ctx} (or shrink --ram-experts-gib)"
    )))
}

/// The `manifest.json` in the model's folder.
pub(super) fn manifest_beside(model: &Path) -> Option<PathBuf> {
    Some(model.parent()?.join("manifest.json")).filter(|m| m.is_file())
}

/// §9 defaults: infer what the model folder and the compiled backend already
/// decide — explicit flags always win (`to_config` ran first). Order matters:
/// the manifest is located before the pool is sized, so the size can derive
/// from the manifest's expert bytes. Returns the names of what was inferred.
fn infer_defaults(
    config: &mut EngineConfig,
    explicit_gpu_layers: Option<u32>,
    suggest: impl Fn(&Path, Option<&Path>) -> Option<u64>,
) -> Vec<&'static str> {
    let mut inferred = Vec::new();
    if config.manifest_path.is_none()
        && let Some(m) = manifest_beside(&config.model_path)
    {
        config.manifest_path = Some(m);
        inferred.push("manifest");
    }
    if explicit_gpu_layers.is_none()
        && config.n_gpu_layers == 0
        && substrate_backend() == Backend::Hip
    {
        config.n_gpu_layers = 99;
        inferred.push("n-gpu-layers");
    }
    let split = !config.read_paths.is_empty();
    if config.ram_experts_gib == 0 && (config.manifest_path.is_some() || split) {
        // A split reads from `read_paths`, so the manifest's replicas are ignored.
        let manifest = config.manifest_path.as_deref().filter(|_| !split);
        match suggest(&config.model_path, manifest) {
            Some(gib) => {
                config.ram_experts_gib = gib;
                inferred.push("ram-experts-gib");
            }
            // No workable pool size → the manifest would hard-error against
            // the pool requirement while the plain GGUF path would have
            // worked: drop the inferred manifest, keep the run going.
            None if !split => {
                config.manifest_path = None;
                inferred.retain(|&name| name != "manifest");
            }
            None => {}
        }
    }
    inferred
}

/// Workable pool size for a manifest-bearing run: the preflight's own cap,
/// min(RLIMIT_MEMLOCK, 75% available RAM, expert bytes), floored to GiB.
/// `None` → no workable pool; the caller proceeds without one (the manifest
/// then stays unused and the run decodes off the plain GGUF path).
fn suggest_pool_gib(model: &Path, manifest: Option<&Path>) -> Option<u64> {
    let expert_bytes = match expert_plane_bytes(model, manifest) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("warning: cannot pre-scan expert tensors from {model:?}: {e}");
            return None;
        }
    };
    if expert_bytes == 0 {
        return None;
    }
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let mut cap = sys.available_memory() * 3 / 4;
    if let Some(limit) = memlock_limit() {
        cap = cap.min(limit);
    }
    let gib = cap.min(expert_bytes) / (1 << 30);
    (gib > 0).then_some(gib)
}

/// mlock preflight, before any weights load: refuse to start when the expert
/// pool plus the snapshot arena cannot be locked (`RLIMIT_MEMLOCK` too low),
/// with an actionable suggestion (§5.4: mlock is a correctness feature —
/// never fall back). RAM fit is `fit_ram`'s single rule.
fn preflight_mlock(
    model: &Path,
    manifest: Option<&Path>,
    gib: u64,
    snapshot_bytes: u64,
) -> Result<(), Box<dyn Error>> {
    let want_bytes = gib
        .checked_mul(1 << 30)
        .and_then(|b| b.checked_add(snapshot_bytes))
        .ok_or("--ram-experts-gib overflows")?;
    if let Some(limit) = memlock_limit()
        && want_bytes > limit
    {
        // .max(1): a sub-GiB suggestion would print `--ram-experts-gib 0`,
        // which disables the pool — suggest the smallest workable pool.
        let suggest_gib = suggest_pool_gib(model, manifest).unwrap_or(1).max(1);
        return Err(format!(
            "--ram-experts-gib {gib} + {snapshot_bytes} B of state snapshots need \
                 {want_bytes} B locked but RLIMIT_MEMLOCK is {limit} B.\nRaise it: \
                 `ulimit -l unlimited` (or systemd `LimitMEMLOCK=infinity`), or size down, \
                 e.g. --ram-experts-gib {suggest_gib} / --snapshot-ram-gib 0"
        )
        .into());
    }
    Ok(())
}

/// Total pageable expert bytes: sum of `stride × n_experts` over the model's
/// expert planes (dense lead excluded), via the same GGUF walk the pool uses.
fn expert_plane_bytes(model: &Path, manifest: Option<&Path>) -> Result<u64, Box<dyn Error>> {
    // Store-backed run: the manifest's expert_index is the source of truth
    // (already cross-checked against the replica tensor tables at open).
    if let Some(mpath) = manifest {
        let queue = Arc::new(ChunkQueue::new(0, None));
        let src = StoreExpertSource::open(mpath, queue)?;
        return Ok(src.expert_bytes());
    }
    let metadata = read_metadata(model)?;
    let arch = metadata
        .kv_str("general.architecture")
        .unwrap_or_default()
        .to_owned();
    let dense_lead = u32::try_from(
        metadata
            .kv_u64(&format!("{arch}.leading_dense_block_count"))
            .unwrap_or(0),
    )?;
    let src = GgufPreadSource::open(model, dense_lead)?;
    Ok(src.geometry()?.map(|g| g.expert_bytes).unwrap_or(0))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::run::tests::parse_run_args;

    const GIB: u64 = 1 << 30;

    /// Real target facts (golem-plan's GLM-5.3-Flash fixture numbers).
    fn glm() -> golem_plan::ModelFacts {
        golem_plan::ModelFacts {
            t_ne: 8 << 30,
            shexp: 1 << 30,
            n_expert: 288,
            top_k: 8,
            expert_layers: 42,
            first_expert_block: 0,
            max_plane_stride: 6_881_280,
            expert_bytes_total: 42 * 288 * 3 * 4_718_592,
            kv_per_token: 19_712,
            rs_bytes: 152_630_000,
            sparse_attn_layers: 11,
            dense_below_ctx: 2_052,
            exl3_k_max: 0,
        }
    }

    fn cfg(ctx: u32, pool_gib: u64, snap: Option<u64>) -> EngineConfig {
        EngineConfig {
            n_ctx: ctx,
            ram_experts_gib: pool_gib,
            prefill_stream: true,
            snapshot_ram_bytes: snap,
            ..EngineConfig::default()
        }
    }

    #[test]
    fn fit_ram_real_target_keeps_default_snapshots() {
        // 83 GiB free − 4 = 79; pool 63 + host 2 = 65 → 14 left ≥ default.
        let floor = golem_plan::snapshot_bytes(152_630_000, 19_712, 100_000);
        let off = EngineConfig {
            prefill_stream: false,
            ..cfg(100_000, 63, None)
        };
        let (snap, pool) = fit_ram(&glm(), 83 * GIB, &off).unwrap();
        assert_eq!((snap, pool), ((2 * GIB).max(2 * floor), 63));
        // + 11.09 GiB staging ring → 2.91 GiB left: snapshots shrink into it.
        let (snap, pool) = fit_ram(&glm(), 83 * GIB, &cfg(100_000, 63, None)).unwrap();
        assert_eq!(pool, 63);
        assert!(floor <= snap && snap < (2 * GIB).max(2 * floor), "{snap}");
    }

    #[test]
    fn fit_ram_shrinks_snapshots_then_pool_and_refuses_below_floor() {
        let floor = golem_plan::snapshot_bytes(152_630_000, 19_712, 100_000);
        // 70 GiB free: 66 budget − 76.09 fixed+pool → default can't fit; pool gives way.
        let (snap, pool) = fit_ram(&glm(), 70 * GIB, &cfg(100_000, 63, None)).unwrap();
        assert_eq!(snap, floor);
        assert!((1..63).contains(&pool));
        // Explicit size below the floor: refused, never clamped.
        assert!(fit_ram(&glm(), 83 * GIB, &cfg(100_000, 63, Some(floor - 1))).is_err());
        // No pool to shrink and no room for the floor: infeasible, suggests a ctx.
        let e = fit_ram(&glm(), 8 * GIB, &cfg(100_000, 0, None)).unwrap_err();
        assert!(e.0.contains("largest --ctx"), "{}", e.0);
        // Disabled snapshots need no floor.
        assert_eq!(
            fit_ram(&glm(), 83 * GIB, &cfg(100_000, 63, Some(0))).unwrap(),
            (0, 63)
        );
    }

    pub(in crate::engine) fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "golem-cli-{}-{}-{tag}",
            std::process::id(),
            std::thread::current().name().unwrap_or("t")
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn read_paths_sizes_an_unset_pool() {
        let mut config = EngineConfig {
            read_paths: vec![golem_store::ReadCopy {
                alias: "a".into(),
                at: "/".into(),
                dir: "/m".into(),
                ratio: 1,
            }],
            // A split ignores the manifest.
            manifest_path: Some("/m/manifest.json".into()),
            ..Default::default()
        };
        let inferred = infer_defaults(&mut config, Some(0), |_, manifest| {
            assert!(manifest.is_none());
            Some(40)
        });
        assert_eq!(config.ram_experts_gib, 40);
        assert!(inferred.contains(&"ram-experts-gib"));
    }

    #[test]
    fn read_paths_without_a_pool_that_fits_is_refused() {
        let l = crate::config::Layers {
            file: toml::from_str(
                "[disks]\na = { at = \"/\", ratio = 1 }\n[read_paths]\na = \"/nonexistent\"\n",
            )
            .unwrap(),
            ..crate::config::Layers::none()
        };
        let args = parse_run_args(&["run", "/nonexistent/m.gguf"]);
        let e = engine_config(
            &args.engine,
            Path::new("/nonexistent/m.gguf"),
            1,
            &l,
            64 << 30,
        )
        .unwrap_err()
        .to_string();
        assert!(e.contains("read_paths needs the RAM expert pool"), "{e}");
    }

    #[test]
    fn infer_defaults_discovers_manifest_and_keeps_explicit_flags() {
        let dir = scratch_dir("infer");
        let model = dir.join("model.gguf");
        std::fs::write(&model, b"not a gguf").unwrap();
        std::fs::write(dir.join("manifest.json"), b"{}").unwrap();

        // Bare args: manifest found next to the model, then rolled back — a
        // junk manifest carries no expert bytes, so no pool size can be
        // inferred and keeping the manifest would hard-error the run.
        let mut config = parse_run_args(&["run", "model.gguf"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        config.model_path = model.clone();
        let inferred = infer_defaults(&mut config, None, suggest_pool_gib);
        assert_eq!(
            config.manifest_path, None,
            "unusable manifest → plain GGUF path, no hard error"
        );
        assert_eq!(
            config.n_gpu_layers,
            if substrate_backend() == Backend::Hip {
                99
            } else {
                0
            },
            "HIP builds infer full offload, CPU builds stay on CPU"
        );
        assert_eq!(config.ram_experts_gib, 0, "no expert bytes → no pool");
        assert!(
            inferred == ["n-gpu-layers"] || inferred.is_empty(),
            "only the backend offload may remain inferred: {inferred:?}"
        );

        // Explicit `--n-gpu-layers 0` keeps the run CPU-only even on HIP
        // builds — the CPU-leg repro on GPU hardware must stay reachable.
        let mut config = parse_run_args(&["run", "--n-gpu-layers", "0", "model.gguf"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        config.model_path = model.clone();
        infer_defaults(&mut config, Some(0), suggest_pool_gib);
        assert_eq!(config.n_gpu_layers, 0, "explicit 0 must not be re-inferred");

        // Explicit flags win: no manifest file in the folder, no inference.
        let mut config = parse_run_args(&[
            "run",
            "--n-gpu-layers",
            "7",
            "--ram-experts-gib",
            "3",
            "--manifest",
            "/elsewhere/manifest.json",
            "model.gguf",
        ])
        .engine
        .to_config("model.gguf".into(), &crate::config::Layers::none())
        .unwrap();
        config.model_path = model;
        infer_defaults(&mut config, Some(7), suggest_pool_gib);
        assert_eq!(config.n_gpu_layers, 7);
        assert_eq!(config.ram_experts_gib, 3);
        assert_eq!(
            config.manifest_path,
            Some(PathBuf::from("/elsewhere/manifest.json"))
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn preflight_refuses_an_impossible_pool_with_err_not_exit() {
        // An overflowing lock request must return Err (a process::exit would
        // kill this test); the RAM fit itself is `fit_ram`'s.
        let err = preflight_mlock(Path::new("/nonexistent.gguf"), None, u64::MAX, 1).unwrap_err();
        assert!(err.to_string().contains("--ram-experts-gib"), "{err}");
    }
}
