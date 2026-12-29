//! `golem serve` (tech design §8–§9): OpenAI-compatible HTTP server over one
//! loaded model.

use std::error::Error;
use std::fs::File;
use std::io::Write;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use golem_engine::config::EngineConfig;
use golem_engine::gguf::read_metadata;
use golem_engine::timing::TimingRecorder;
use golem_llama_sys::{Backend, substrate_backend};
use golem_registry::{EffectiveConfig, Guard, Instance, Registry};
use golem_server::{
    ReasoningMode, ServeError, ServerConfig, TurnSinks, WorkerHandle, check_sinks,
    spawn_worker_models,
};
use tokio::signal::unix::{SignalKind, signal};

use crate::mode::{Mode, ModelFiles, Spawn};
use crate::run::{EngineArgs, engine_config, fork_commit, resolved_config_line};

/// Arguments of the `serve` subcommand.
#[derive(clap::Args)]
pub struct ServeArgs {
    /// Path to the GGUF model file (first shard of a split), or to the EXL3
    /// folder with `mode = "exl3"` in `golem.toml`; else `GOLEM_MODEL`, else
    /// `model` in `golem.toml`.
    pub model: Option<PathBuf>,
    /// Bind address [default: 127.0.0.1].
    #[arg(long)]
    pub host: Option<IpAddr>,
    /// Bind port; 0 picks a free one (printed as `listening on ADDR`)
    /// [default: 0].
    #[arg(long)]
    pub port: Option<u16>,
    /// Decode slots batched by the scheduler. Values > 1 are refused until
    /// the `parallel ∈ {2,4}` HW leg passes; `GOLEM_ALLOW_PARALLEL=1` lifts
    /// that for testing.
    /// [default: 1]
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=64))]
    pub parallel: Option<u32>,
    /// Model id served on the API; default GGUF `general.name`, else the
    /// file stem; for EXL3 the folder's name.
    #[arg(long)]
    pub model_name: Option<String>,
    /// Reasoning delivery: `separate` → `reasoning_content`, `inline` →
    /// left in `content` with its markers [default: separate].
    #[arg(long, value_enum)]
    pub reasoning: Option<Reasoning>,
    /// Fork into the background once loaded: prints `<id> <endpoint>` and
    /// exits; the server logs to `$GOLEM_DATA_DIR/logs/<id>.log`.
    #[arg(long)]
    pub detach: bool,
    /// `--detach`: seconds to wait for the model to load.
    #[arg(long, value_name = "SECS", default_value_t = 600)]
    pub load_timeout: u64,
    /// Skip the O5 admission check against running instances.
    #[arg(long)]
    pub allow_overcommit: bool,
    /// Require `Authorization: Bearer <KEY>` on `/v1/*` and `/metrics`
    /// (`/health` stays open). The flag is visible to every user in `ps`:
    /// prefer `GOLEM_API_KEY` or `api_key` in `golem.toml`.
    #[arg(long, value_name = "KEY")]
    pub api_key: Option<String>,
    /// Start cold: neither restore nor save the warm-start scores
    /// (`$GOLEM_DATA_DIR/journals/<instance>/scores-<fp>.txt`).
    #[arg(long)]
    pub no_warm_start: bool,
    /// Minutes after an idle unload at which the kept snapshot cache is
    /// released (its RAM freed); 0/unset keeps it until the next load or
    /// shutdown. Also `snapshot_idle_release_min` in `golem.toml`.
    #[arg(long, value_name = "MIN")]
    pub snapshot_idle_release_min: Option<u64>,
    #[command(flatten)]
    pub engine: EngineArgs,
}

/// Manual so the API key never reaches a log line.
impl std::fmt::Debug for ServeArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServeArgs")
            .field("model", &self.model)
            .field("host", &self.host)
            .field("port", &self.port)
            .field("parallel", &self.parallel)
            .field("model_name", &self.model_name)
            .field("reasoning", &self.reasoning)
            .field("detach", &self.detach)
            .field("load_timeout", &self.load_timeout)
            .field("allow_overcommit", &self.allow_overcommit)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("no_warm_start", &self.no_warm_start)
            .field("snapshot_idle_release_min", &self.snapshot_idle_release_min)
            .field("engine", &self.engine)
            .finish()
    }
}

/// `--reasoning` values.
#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub enum Reasoning {
    /// Reasoning stays in `content`.
    Inline,
    /// Reasoning goes to `reasoning_content`.
    Separate,
}

impl std::str::FromStr for Reasoning {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        <Self as clap::ValueEnum>::from_str(s, true)
    }
}

/// `serve` flags resolved through §9.4 layers (flag > env > file > profile
/// > default).
struct Listen {
    host: IpAddr,
    port: u16,
    parallel: u32,
    reasoning: Reasoning,
    model_name: Option<String>,
}

fn listen(
    args: &ServeArgs,
    layers: &crate::config::Layers<'_>,
) -> Result<Listen, crate::config::ConfigError> {
    Ok(Listen {
        host: layers.get(args.host, "host", IpAddr::from([127, 0, 0, 1]))?,
        port: layers.get(args.port, "port", 0)?,
        parallel: layers.get(args.parallel, "parallel", 1)?,
        reasoning: layers.get(args.reasoning, "reasoning", Reasoning::Separate)?,
        model_name: layers.opt(args.model_name.clone(), "model_name")?,
    })
}

fn is_file_name(p: &str) -> bool {
    Path::new(p).file_name().is_some_and(|n| n == p)
}

/// `[models.<name>]` tables of `golem.toml` (§8.1): each names a further
/// served model. `path` is its file or folder; every other key overrides the file
/// layer for that model only (`ctx`, `device_cache_experts`, …), and its own
/// `golem optimize` profile applies when the model resolves the KV cache
/// types the sweep measured under. Returns `(name, path, layers)` of the
/// models `mode` runs; the others are skipped with a warning, only their
/// `read_paths` checked.
fn served_models<'a>(
    layers: &crate::config::Layers<'a>,
    mode: Mode,
    no_profile: bool,
    cache_types: crate::config::CacheTypeFlags,
) -> Result<Vec<(String, PathBuf, crate::config::Layers<'a>)>, crate::config::ConfigError> {
    let Some(models) = layers.file.get("models") else {
        return Ok(Vec::new());
    };
    let invalid = |key: String, value: String, msg: &str| crate::config::ConfigError::Invalid {
        layer: "file",
        key,
        value,
        msg: msg.into(),
    };
    let models = models.as_table().ok_or_else(|| {
        invalid(
            "models".into(),
            models.to_string(),
            "must be a table of tables",
        )
    })?;
    let mut served = Vec::new();
    for (name, t) in models {
        let key = format!("models.{name}");
        let t = t
            .as_table()
            .ok_or_else(|| invalid(key.clone(), t.to_string(), "must be a table"))?;
        let mut own = layers.file.clone();
        own.extend(t.clone());
        let copies = crate::disks::read_copies(&own, layers.env)?;
        let path = t.get("path").and_then(toml::Value::as_str);
        let bad_path = |msg: &str| invalid(format!("{key}.path"), t.to_string(), msg);
        let missing = |c: &golem_store::ReadCopy, p: &Path| {
            invalid(
                format!("{key}.read_paths.{}", c.alias),
                p.display().to_string(),
                "not found",
            )
        };
        if let Some(c) = copies.first() {
            let exl3 = Mode::of(&c.dir) == Mode::Exl3;
            match path {
                Some(p) if !is_file_name(p) => {
                    return Err(bad_path("with read_paths, `path` is a file name"));
                }
                Some(_) if exl3 => {
                    return Err(bad_path("an EXL3 folder is the model: omit `path`"));
                }
                None if !c.dir.is_dir() => {
                    if mode == Mode::Gguf {
                        tracing::warn!("skipping model \"{name}\": {} not found", c.dir.display());
                        continue;
                    }
                    return Err(missing(c, &c.dir));
                }
                None if !exl3 && mode == Mode::Gguf => {
                    return Err(bad_path(
                        "a GGUF model needs `path`, the file name in each folder",
                    ));
                }
                _ => {}
            }
        }
        let path = match (copies.first(), path) {
            (Some(c), Some(file)) => c.dir.join(file),
            (Some(c), None) => c.dir.clone(),
            (None, Some(p)) => crate::config::expand_tilde(PathBuf::from(p), layers.env),
            (None, None) => return Err(bad_path("missing model path")),
        };
        if crate::mode::skip(name, &path, mode) {
            continue;
        }
        if let Some(c) = copies.first().filter(|_| !path.exists()) {
            return Err(missing(c, &path));
        }
        let total: u64 = copies.iter().map(|c| u64::from(c.ratio)).sum();
        for c in &copies {
            tracing::info!(
                "golem: model {name}: disk {} at {} reads {}/{total} of expert bytes from {}",
                c.alias,
                c.at.display(),
                c.ratio,
                c.dir.display()
            );
        }
        if let Some(k) = ["model", "model_name"]
            .into_iter()
            .find(|k| t.contains_key(*k))
        {
            return Err(invalid(
                format!("{key}.{k}"),
                t[k].to_string(),
                "not allowed: the table name is the served name, `path` its model",
            ));
        }
        let mut file = layers.file.clone();
        file.remove("models");
        file.remove("model");
        file.extend(
            t.iter()
                .filter(|(k, _)| *k != "path")
                .map(|(k, v)| (k.clone(), v.clone())),
        );
        let l = crate::config::Layers {
            file,
            profile: toml::Table::new(),
            path: layers.path.clone(),
            env: layers.env,
        }
        .with_profile(&path, no_profile, cache_types)?;
        served.push((name.clone(), path, l));
    }
    Ok(served)
}

/// The model `serve` loads at start, and the layers it resolves under.
pub struct StartModel<'a> {
    /// GGUF file or EXL3 folder.
    pub path: PathBuf,
    /// Its `[models.*]` name; `None` when it came from `model`.
    pub name: Option<String>,
    /// `model` is set but of the other mode, so `model_name` names nothing.
    pub skipped: bool,
    /// Layers for this model (its `[models.*]` keys and profile applied).
    pub layers: crate::config::Layers<'a>,
    /// The other `[models.*]` entries.
    pub extra: Vec<(String, PathBuf, crate::config::Layers<'a>)>,
}

/// The start model (§8.1), shared by `serve` and `plan`: `model` (flag >
/// env > file) if set; else the `[models.*]` entry named by `model_name`
/// (the caller's pick; in `golem.toml` it only names `model`); else the
/// first entry, which `serve` only prices and never preloads (no default).
/// Configured models of the other mode are skipped with a warning; one named
/// on the command line is an error, or another model would answer for it.
pub fn start_model<'a>(
    base: &crate::config::Layers<'a>,
    mode: Mode,
    model: Option<PathBuf>,
    model_name: Option<String>,
    no_profile: bool,
    cache_types: crate::config::CacheTypeFlags,
) -> Result<StartModel<'a>, Box<dyn Error>> {
    if let Some(p) = &model
        && let Some(kind) = crate::mode::wrong_kind(p, mode)
    {
        return Err(format!("{} is {kind}, which {mode} mode cannot run", p.display()).into());
    }
    let mut extra = served_models(base, mode, no_profile, cache_types)?;
    let mut skipped = false;
    let model = base.model(model).and_then(|p| {
        skipped = crate::mode::skip(&p.display().to_string(), &p, mode);
        if skipped {
            Err("skipped".into())
        } else {
            Ok(p)
        }
    });
    match model {
        Ok(path) => {
            if let Some(why) = crate::disks::unsplit(&base.file, &path) {
                tracing::warn!("{why}");
            }
            let mut file = base.file.clone();
            file.remove("models");
            let layers = crate::config::Layers {
                file,
                profile: toml::Table::new(),
                path: base.path.clone(),
                env: base.env,
            }
            .with_profile(&path, no_profile, cache_types)?;
            Ok(StartModel {
                path,
                name: None,
                skipped,
                layers,
                extra,
            })
        }
        Err(e) => {
            if extra.is_empty() {
                let models = base.file.get("models").and_then(toml::Value::as_table);
                let configured = skipped || models.is_some_and(|m| !m.is_empty());
                return Err(if configured {
                    format!("none of the configured models is {}", mode.model()).into()
                } else {
                    e
                });
            }
            let i = match model_name {
                Some(w) => extra
                    .iter()
                    .position(|(n, _, _)| *n == w)
                    .ok_or_else(|| format!("model_name `{w}` names no [models.*] entry"))?,
                None => 0,
            };
            let (name, path, layers) = extra.remove(i);
            Ok(StartModel {
                path,
                name: Some(name),
                skipped,
                layers,
                extra,
            })
        }
    }
}

/// Modification time in Unix seconds.
pub fn mtime(meta: &std::fs::Metadata) -> std::io::Result<u64> {
    Ok(meta
        .modified()?
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()))
}

/// The requested (pre-RAM-fit) configuration identity; `snapshot_ram_bytes`
/// is the resolved request, since the fitted arena tracks free RAM.
pub fn effective(
    config: &EngineConfig,
    snapshot_ram_bytes: Option<u64>,
) -> Result<EffectiveConfig, Box<dyn Error>> {
    let path = std::fs::canonicalize(&config.model_path)?;
    let (model_size, model_mtime) = Mode::of(&path).files().stamp(&path)?;
    Ok(EffectiveConfig {
        model_size,
        model_mtime,
        model_path: path,
        ctx: config.n_ctx,
        parallel: config.parallel,
        ram_experts_gib: config.ram_experts_gib,
        snapshot_ram_bytes,
        cache_types: golem_plan::kv_cache_types(config.cache_type_k, config.cache_type_v),
    })
}

/// Admits and registers a `loading` entry for `config` (§10 O5).
pub fn register(
    reg: &Registry,
    id: String,
    kind: &str,
    model: String,
    config: &EngineConfig,
    eff: &EffectiveConfig,
    allow_overcommit: bool,
) -> Result<Guard, Box<dyn Error>> {
    let mach = Mode::of(&config.model_path).files().machine();
    let inst = instance(id, kind, model, config, eff, &mach)?;
    Ok(reg.admit_and_register(&inst, &mach, allow_overcommit)?)
}

/// The `loading` registry entry [`register`] admits, priced on `mach`.
pub fn instance(
    id: String,
    kind: &str,
    model: String,
    config: &EngineConfig,
    eff: &EffectiveConfig,
    mach: &golem_plan::Machine,
) -> Result<Instance, Box<dyn Error>> {
    let (planned_vram, planned_ram) = Mode::of(&config.model_path).files().planned(config, mach)?;
    let pid = std::process::id();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    Ok(Instance {
        id,
        pid,
        pid_start_time: golem_registry::pid_start_time(pid)?,
        kind: kind.into(),
        endpoint: String::new(),
        model,
        config_hash: eff.hash(),
        started_at: now,
        planned_vram,
        planned_ram,
        health: "loading".into(),
        heartbeat_at: now,
        children: Vec::new(),
        config: Some(eff.clone()),
    })
}

/// `vram_experts` for the K the engine will run, by the engine's own
/// [`golem_plan::clamp_device_cache_k`]; 0 (derived) when unset. Admission
/// plans against the whole card (`mach`), the engine against free VRAM, so
/// the engine's K is never larger. A K the engine will refuse (max below
/// top-k) prices the top-k floor, never the derived whole card.
pub fn explicit_cache_bytes(
    config: &EngineConfig,
    facts: &golem_plan::ModelFacts,
    mach: &golem_plan::Machine,
    input: &golem_plan::PlanInput,
) -> u64 {
    device_cache_k_bytes(config.device_cache_experts, facts, mach, input)
}

/// [`explicit_cache_bytes`] for a bare device cache K.
pub fn device_cache_k_bytes(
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

/// Fresh instance id.
pub fn new_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()[..8].to_owned()
}

/// `--parallel > 1` is gated on the target HW leg (4 slots ≈ 30.7 unique
/// experts/layer/step vs 8 solo → up to ≈ 3.8× bytes/step on misses, so
/// aggregate tok/s may fall below solo); recommended only once measured.
pub(crate) fn check_parallel(parallel: u32, allowed: bool) -> Result<(), String> {
    if parallel > 1 && !allowed {
        return Err(format!(
            "--parallel {parallel}: batching > 1 awaits its HW leg; \
             set GOLEM_ALLOW_PARALLEL=1 to override"
        ));
    }
    Ok(())
}

/// GGUF files, run by llama.cpp.
pub struct Gguf;

impl ModelFiles for Gguf {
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
        Ok((meta.len(), mtime(&meta)?))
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
        check_parallel(
            parallel,
            std::env::var("GOLEM_ALLOW_PARALLEL").as_deref() == Ok("1"),
        )?;
        let (mut config, requested_snapshot) =
            engine_config(&args.engine, path, parallel, l, ram_free)?;
        if !args.no_warm_start {
            config.warm_state_dir = golem_placement::scores::journal_dir_from(
                data_root().as_deref().and_then(Path::to_str),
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
}

/// What to serve.
pub struct Plan<'a> {
    /// Served names and configurations, the start model first.
    pub models: Vec<(String, EngineConfig)>,
    /// The start model loads at start.
    pub preload: bool,
    /// Snapshot bytes the start model asked for.
    snapshot_ram: Option<u64>,
    /// Layers of the start model.
    layers: crate::config::Layers<'a>,
    listen: Listen,
}

/// Resolves the models `mode` runs and their settings.
pub fn resolve<'a>(
    args: &ServeArgs,
    base: &crate::config::Layers<'a>,
    mode: Mode,
) -> Result<Plan<'a>, Box<dyn Error>> {
    let files = mode.files();
    // `--model-name` names the `model` path; it never picks a [models.*]
    // entry, so with only those every request names its model.
    let start = start_model(
        base,
        mode,
        args.model.clone(),
        None,
        args.engine.no_optimize_profile,
        (args.engine.cache_type_k, args.engine.cache_type_v),
    )?;
    let (model, layers) = (start.path, start.layers);
    let l = listen(args, &layers)?;
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let ram_free = if args.allow_overcommit {
        u64::MAX
    } else {
        sys.available_memory()
    };
    let config = |name: &str, path: &Path, layers: &crate::config::Layers<'_>| {
        let refused = files.refused(args, layers)?;
        if !refused.is_empty() {
            return Err(format!(
                "model `{name}`: not available in {mode} mode, remove: {}",
                refused.join(", ")
            )
            .into());
        }
        files.config(name, path, args, layers, l.parallel, ram_free)
    };
    let preload = start.name.is_none();
    let model_name = match (start.name, l.model_name.clone().filter(|_| !start.skipped)) {
        (Some(_), Some(n)) => {
            return Err(format!(
                "model_name `{n}` (--model-name / GOLEM_MODEL_NAME / golem.toml) \
                 names the `model` path, which is unset; there is no default \
                 model: requests name a [models.*] entry"
            )
            .into());
        }
        (Some(n), None) | (None, Some(n)) => n,
        (None, None) => files.default_name(&model)?,
    };
    let (first, snapshot_ram) = config(&model_name, &model, &layers)?;
    let mut paths = vec![model.canonicalize().unwrap_or_else(|_| model.clone())];
    let mut models = vec![(model_name.clone(), first)];
    for (name, path, ml) in &start.extra {
        if *name == model_name {
            return Err(format!(
                "[models.{name}] reuses the served name of {}",
                model.display()
            )
            .into());
        }
        let canon = path.canonicalize().unwrap_or_else(|_| path.clone());
        if paths.contains(&canon) {
            return Err(format!("[models.{name}] repeats served path {}", path.display()).into());
        }
        paths.push(canon);
        models.push((name.clone(), config(name, path, ml)?.0));
    }
    Ok(Plan {
        models,
        preload,
        snapshot_ram,
        layers,
        listen: l,
    })
}

/// Loads the model, serves until SIGINT/SIGTERM or a control-socket `stop`,
/// then drains and tears down. The instance is registered in `reg` as `id`
/// for its whole life; `ready` gets the endpoint once it serves.
/// `Err(ServeError::ShutdownTimeout)` means the worker is still running:
/// the caller must exit the process without further teardown.
pub fn serve(
    args: &ServeArgs,
    reg: &Registry,
    id: String,
    ready: impl FnOnce(&str) + Send,
) -> Result<(), Box<dyn Error>> {
    let base = crate::config::Layers::from_process()?;
    let mode = Mode::resolve(&base)?;
    let Plan {
        models,
        preload,
        snapshot_ram,
        layers,
        listen: l,
    } = resolve(args, &base, mode)?;
    let (model_name, config) = models[0].clone();
    check_sinks(
        config.parallel,
        config.timing_csv.is_some() || config.routing_trace.is_some(),
    )?;
    // Same lifecycle as `run`: truncated before the load (an unwritable
    // path refuses to start), rows appended at each turn end.
    let sinks = TurnSinks {
        timing: config.timing_csv.as_ref().map(File::create).transpose()?,
        trace: config
            .routing_trace
            .as_ref()
            .map(File::create)
            .transpose()?,
    };
    let api_key = layers.opt(args.api_key.clone(), "api_key")?;
    let eff = effective(&config, snapshot_ram)?;
    let guard = Arc::new(register(
        reg,
        id,
        "serve",
        model_name,
        &config,
        &eff,
        args.allow_overcommit,
    )?);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    // A load cannot be stopped from outside: a signal ends the process, and the
    // kernel frees the card. The registry drops the entry of a dead PID.
    let early = {
        let _rt = rt.enter();
        let mut term = signal(SignalKind::terminate())?;
        let mut int = signal(SignalKind::interrupt())?;
        rt.spawn(async move {
            let code = tokio::select! {
                _ = term.recv() => 143,
                _ = int.recv() => 130,
            };
            crate::sys::exit_now(code);
        })
    };
    // Installed before the worker exists so a failure here leaks nothing.
    let (mut term, mut int) = {
        let _rt = rt.enter();
        (
            signal(SignalKind::terminate())?,
            signal(SignalKind::interrupt())?,
        )
    };
    let mut timing = sinks.timing.as_ref().map(File::try_clone).transpose()?;
    // 0 or unset: the start model stays loaded.
    let idle_unload = base
        .opt::<u64>(None, "idle_unload_min")?
        .filter(|m| *m > 0)
        .map(|m| std::time::Duration::from_secs(m * 60));
    let snapshot_release = base
        .opt::<u64>(args.snapshot_idle_release_min, "snapshot_idle_release_min")?
        .filter(|m| *m > 0)
        .map(|m| std::time::Duration::from_secs(m * 60));
    let coresident = base.get(None, "coresident", false)?;
    let model_limits: Vec<(u32, u32)> =
        models.iter().map(|(_, c)| (c.n_ctx, c.n_predict)).collect();
    let names = models.iter().map(|(n, _)| n.clone()).collect();
    let (r, g, total) = (
        reg.clone(),
        guard.clone(),
        mode.files().machine().vram_total,
    );
    let overcommit = args.allow_overcommit;
    let reserve: golem_server::Reserve = Box::new(move |used| {
        let others = r.reserve(&g, used, total).unwrap_or_else(|e| {
            tracing::warn!("registry: {e}");
            (0, 0)
        });
        if overcommit { (0, 0) } else { others }
    });
    let worker = mode.files().spawn(Spawn {
        models,
        idle_unload,
        snapshot_release,
        preload,
        coresident,
        overcommit,
        sinks,
        reserve,
    })?;
    early.abort();
    tracing::info!(
        device_cache_experts = worker.device_cache_experts,
        "resolved device expert cache K"
    );
    if let Some(f) = timing.as_mut() {
        TimingRecorder::header(
            f,
            env!("CARGO_PKG_VERSION"),
            &fork_commit(),
            &resolved_config_line(&EngineConfig {
                device_cache_experts: worker
                    .device_cache_experts
                    .unwrap_or(config.device_cache_experts),
                ..config
            }),
        )?;
        f.flush()?;
    }
    let health = worker.health.clone();
    let cfg = ServerConfig {
        host: l.host,
        port: l.port,
        models: names,
        model_limits,
        api_key,
        drain_grace: golem_server::DRAIN_GRACE,
        reasoning: match l.reasoning {
            Reasoning::Inline => ReasoningMode::Inline,
            Reasoning::Separate => ReasoningMode::Separate,
        },
    };
    rt.block_on(async {
        // SIGTERM keeps the §9.2 drain grace. Ctrl-C is interactive: it
        // cancels in-flight work at once, and a second Ctrl-C exits.
        let shutdown = async move {
            tokio::select! {
                _ = term.recv() => {}
                _ = int.recv() => {
                    health.begin_drain();
                    tokio::spawn(async move {
                        int.recv().await;
                        eprintln!("second interrupt: exiting without teardown");
                        crate::sys::exit_now(130);
                    });
                }
            }
        };
        golem_server::serve_registered(cfg, worker, shutdown, guard, |a| {
            ready(&format!("http://{a}"));
        })
        .await?;
        Ok::<_, ServeError>(())
    })?;
    Ok(())
}

/// `true` when logind keeps `$XDG_RUNTIME_DIR` past logout for this user.
pub fn lingering() -> bool {
    let user = std::env::var("USER").unwrap_or_default();
    std::process::Command::new("loginctl")
        .args(["show-user", &user, "-p", "Linger"])
        .output()
        .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).trim() == "Linger=yes")
}

/// Root of per-instance state: `GOLEM_DATA_DIR`, else
/// `$HOME/.local/share/golem`.
pub fn data_root() -> Option<PathBuf> {
    golem_store::data_dir()
        .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".local/share/golem")))
}

/// Log file of a detached instance.
pub fn log_path(id: &str) -> Option<PathBuf> {
    Some(data_root()?.join("logs").join(format!("{id}.log")))
}

#[cfg(test)]
mod tests {
    use crate::mode::Mode;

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
    fn parallel_above_one_needs_the_override() {
        assert!(super::check_parallel(1, false).is_ok());
        assert!(super::check_parallel(4, false).is_err());
        assert!(super::check_parallel(4, true).is_ok());
    }

    #[test]
    fn gguf_config_checks_parallel() {
        use crate::mode::ModelFiles as _;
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
        let e = super::Gguf
            .config("m", "/m.gguf".as_ref(), &a, &l, 2, 0)
            .unwrap_err();
        assert!(e.to_string().contains("GOLEM_ALLOW_PARALLEL"), "{e}");
    }

    /// §9.4: `GOLEM_PORT` beats the file and the default; the flag beats it.
    #[test]
    fn port_precedence_flag_env_file_default() {
        #[derive(clap::Parser)]
        struct P {
            #[command(flatten)]
            a: super::ServeArgs,
        }
        let layers = |env: &'static dyn Fn(&str) -> Option<String>| crate::config::Layers {
            file: toml::from_str("port = 7000\nhost = \"0.0.0.0\"").unwrap(),
            profile: toml::Table::new(),
            path: None,
            env,
        };
        let env: &'static dyn Fn(&str) -> Option<String> =
            &|k| (k == "GOLEM_PORT").then(|| "8123".to_owned());
        let none: &'static dyn Fn(&str) -> Option<String> = &|_| None;
        let bare = <P as clap::Parser>::parse_from(["serve", "m.gguf"]).a;
        let flag = <P as clap::Parser>::parse_from(["serve", "m.gguf", "--port", "9"]).a;
        assert_eq!(super::listen(&bare, &layers(env)).unwrap().port, 8123);
        assert_eq!(super::listen(&flag, &layers(env)).unwrap().port, 9);
        let file = super::listen(&bare, &layers(none)).unwrap();
        assert_eq!((file.port, file.host.to_string()), (7000, "0.0.0.0".into()));
        let d = super::listen(&bare, &crate::config::Layers::none()).unwrap();
        assert_eq!((d.port, d.parallel), (0, 1));
    }

    #[test]
    fn no_warm_start_flag_and_default_path() {
        #[derive(clap::Parser)]
        struct P {
            #[command(flatten)]
            a: super::ServeArgs,
        }
        let parse = |a: &[&str]| <P as clap::Parser>::parse_from(a).a.no_warm_start;
        assert!(!parse(&["serve", "m.gguf"]));
        assert!(parse(&["serve", "m.gguf", "--no-warm-start"]));
    }

    #[test]
    fn debug_redacts_api_key() {
        #[derive(clap::Parser)]
        struct P {
            #[command(flatten)]
            a: super::ServeArgs,
        }
        let p = <P as clap::Parser>::parse_from(["serve", "m.gguf", "--api-key", "s3cret"]);
        let d = format!("{:?}", p.a);
        assert!(!d.contains("s3cret") && d.contains("<redacted>"), "{d}");
    }

    #[test]
    fn no_default_model_resolves_models_tables_and_rejects_unset_model_name() {
        let env = |_: &str| None;
        let l = crate::config::Layers {
            file: toml::from_str(
                "[models.ds]\npath = \"/m/ds.gguf\"\n[models.glm]\npath = \"/m/glm.gguf\"\n",
            )
            .unwrap(),
            profile: toml::Table::new(),
            path: None,
            env: &env,
        };
        let start = |name: Option<&str>| {
            let name = name.map(str::to_owned);
            super::start_model(&l, Mode::Gguf, None, name, true, (None, None))
        };
        let s = start(None).unwrap();
        assert_eq!(s.name.as_deref(), Some("ds"));
        assert_eq!(s.extra.len(), 1);
        let s = start(Some("glm")).unwrap();
        assert_eq!(
            (s.name.as_deref(), s.extra[0].0.as_str()),
            (Some("glm"), "ds")
        );
        let e = start(Some("nope")).err().unwrap();
        assert!(e.to_string().contains("names no [models.*] entry"), "{e}");
    }

    #[test]
    fn models_of_the_other_mode_are_skipped_unchecked() {
        let d = std::env::temp_dir().join(format!("golem-skip-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(
            d.join("quantization_config.json"),
            r#"{"quant_method": "exl3"}"#,
        )
        .unwrap();
        let d = d.display();
        let both = format!(
            "[models.e]\npath = \"{d}\"\nmodel = \"not allowed\"\n[models.g]\npath = \"/m/g.gguf\""
        );
        let start = |toml: String, mode| {
            let l = crate::config::Layers {
                file: toml::from_str(&toml).unwrap(),
                ..crate::config::Layers::none()
            };
            super::start_model(&l, mode, None, None, true, (None, None))
                .map(|s| (s.name, s.extra.len(), s.skipped))
                .map_err(|e| e.to_string())
        };
        let g = Some("g".to_owned());
        assert_eq!(start(both.clone(), Mode::Gguf), Ok((g.clone(), 0, false)));
        // The EXL3 entry is checked in its own mode.
        assert!(
            start(both.clone(), Mode::Exl3)
                .unwrap_err()
                .contains("not allowed")
        );
        // Named on the command line, it is refused instead.
        let l = crate::config::Layers {
            file: toml::from_str(&both).unwrap(),
            ..crate::config::Layers::none()
        };
        let named = Some(d.to_string().into());
        let e = super::start_model(&l, Mode::Gguf, named, None, true, (None, None));
        assert_eq!(
            e.err().unwrap().to_string(),
            format!("{d} is an EXL3 model, which gguf mode cannot run")
        );
        // A top-level `model` is skipped too.
        let top = format!("model = \"{d}\"\n{both}");
        assert_eq!(start(top, Mode::Gguf), Ok((g, 0, true)));
        for only in [
            format!("model = \"{d}\""),
            format!("[models.e]\npath = \"{d}\""),
        ] {
            assert_eq!(
                start(only, Mode::Gguf).unwrap_err(),
                "none of the configured models is a GGUF model"
            );
        }
    }

    #[test]
    fn models_tables_name_paths_and_override_knobs() {
        let file: toml::Table = toml::from_str(
            "ctx = 8192\n[models.ds]\npath = \"~/m/ds.gguf\"\nctx = 4096\n[models.glm]\npath = \"/m/glm.gguf\"\n",
        )
        .unwrap();
        let env = |k: &str| (k == "HOME").then(|| "/h".to_string());
        let l = crate::config::Layers {
            file,
            profile: toml::Table::new(),
            path: None,
            env: &env,
        };
        let m = super::served_models(&l, Mode::Gguf, true, (None, None)).unwrap();
        let (n, p, ml) = &m[0];
        assert_eq!((n.as_str(), p.to_str().unwrap()), ("ds", "/h/m/ds.gguf"));
        assert_eq!(ml.get(None, "ctx", 0u32).unwrap(), 4096);
        assert!(ml.file.get("models").is_none() && ml.file.get("path").is_none());
        assert_eq!(m[1].2.get(None, "ctx", 0u32).unwrap(), 8192);
        for bad in ["models = 3", "[models.x]\nctx = 1"] {
            let l = crate::config::Layers {
                file: toml::from_str(bad).unwrap(),
                ..crate::config::Layers::none()
            };
            assert!(
                super::served_models(&l, Mode::Gguf, true, (None, None)).is_err(),
                "{bad}"
            );
        }
    }

    /// `[disks]` plus one `[models.m]` table whose only copy is `dir`.
    fn one_copy(dir: &std::path::Path, path: &str) -> crate::config::Layers<'static> {
        let toml = format!(
            "[disks]\na = {{ at = \"/\", ratio = 1 }}\n[models.m]\n{path}\nread_paths.a = \"{}\"\n",
            dir.display()
        );
        crate::config::Layers {
            file: toml::from_str(&toml).unwrap(),
            ..crate::config::Layers::none()
        }
    }

    fn rp_dirs(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("golem-rp-{tag}-{}", std::process::id()));
        for n in ["gguf", "fast", "exl3"] {
            std::fs::create_dir_all(d.join(n)).unwrap();
        }
        std::fs::write(d.join("gguf/g.gguf"), []).unwrap();
        std::fs::write(d.join("fast/g.gguf"), []).unwrap();
        std::fs::write(
            d.join("exl3/quantization_config.json"),
            r#"{"quant_method": "exl3"}"#,
        )
        .unwrap();
        d
    }

    #[test]
    fn a_model_with_read_paths_is_served_from_its_primary_copy() {
        let d = rp_dirs("primary");
        let toml = format!(
            "[disks]\nslow = {{ at = \"/\", ratio = 1 }}\nfast = {{ at = \"/\", ratio = 2 }}\n\
             [models.g]\npath = \"g.gguf\"\nread_paths.slow = \"{0}/gguf\"\nread_paths.fast = \"{0}/fast\"\n",
            d.display()
        );
        let l = crate::config::Layers {
            file: toml::from_str(&toml).unwrap(),
            ..crate::config::Layers::none()
        };
        let m = super::served_models(&l, Mode::Gguf, true, (None, None)).unwrap();
        assert_eq!(m[0].1, d.join("fast/g.gguf"));
        assert!(m[0].2.file.contains_key("read_paths"));
    }

    #[test]
    fn read_paths_takes_only_a_file_name_that_fits_the_model() {
        let d = rp_dirs("rejected");
        for (mode, folder, path, key) in [
            (
                Mode::Gguf,
                "gguf",
                "path = \"/abs/g.gguf\"",
                "models.m.path",
            ),
            (Mode::Gguf, "gguf", "path = \"sub/g.gguf\"", "models.m.path"),
            (Mode::Gguf, "gguf", "", "models.m.path"),
            (Mode::Exl3, "exl3", "path = \"g.gguf\"", "models.m.path"),
            (Mode::Exl3, "absent", "", "models.m.read_paths.a"),
            (
                Mode::Gguf,
                "absent",
                "path = \"g.gguf\"",
                "models.m.read_paths.a",
            ),
        ] {
            let l = one_copy(&d.join(folder), path);
            let e = super::served_models(&l, mode, true, (None, None))
                .err()
                .unwrap()
                .to_string();
            assert!(e.contains(key), "{folder} {path}: {e}");
        }
        // Another mode's model on an unmounted disk stays skipped.
        let l = one_copy(&d.join("absent"), "");
        assert!(
            super::served_models(&l, Mode::Gguf, true, (None, None))
                .unwrap()
                .is_empty()
        );
    }
}
