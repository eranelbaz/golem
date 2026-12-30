//! `golem serve` (tech design §8–§9): OpenAI-compatible HTTP server over one
//! loaded model.

use std::error::Error;
use std::fs::File;
use std::io::Write;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use golem_engine::config::EngineConfig;
use golem_engine::timing::TimingRecorder;
use golem_registry::{EffectiveConfig, Guard, Instance, Registry};
use golem_server::{ReasoningMode, ServeError, ServerConfig, TurnSinks, check_sinks};
use tokio::signal::unix::{SignalKind, signal};

use crate::engine::{Mode, Spawn, engine_of};
use crate::run::{EngineArgs, fork_commit, resolved_config_line};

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

/// `[models.<name>]` tables of `golem.toml` (§8.1): each names a further
/// served model. `path` is its file or folder, relative to each `read_paths`
/// root when those are set; every other key overrides the file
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
        let mut file = layers.file.clone();
        file.remove("models");
        file.remove("model");
        file.extend(t.clone());
        file.remove("path");
        let path = t.get("path").and_then(toml::Value::as_str);
        let bad_path = |msg: &str| invalid(format!("{key}.path"), t.to_string(), msg);
        // Each `read_paths` root becomes the folder that holds its copy.
        if let Some(roots) = file
            .get_mut("read_paths")
            .and_then(toml::Value::as_table_mut)
        {
            let p = Path::new(path.ok_or_else(|| bad_path("missing model path"))?);
            if p.is_absolute() || p.starts_with("~") {
                return Err(bad_path(
                    "with read_paths, `path` is relative to each folder",
                ));
            }
            let dir = match p.extension() {
                Some(e) if e == "gguf" => p.parent().unwrap_or(Path::new("")),
                _ => p,
            };
            for (_, root) in roots.iter_mut() {
                if let Some(r) = root.as_str() {
                    *root = Path::new(r).join(dir).display().to_string().into();
                }
            }
        }
        let copies = crate::disks::read_copies(&file, layers.env)?;
        let missing = |c: &golem_store::ReadCopy, p: &Path| {
            invalid(
                format!("{key}.read_paths.{}", c.alias),
                p.display().to_string(),
                &format!("not found (check the disk and {key}.path)"),
            )
        };
        let path = match (copies.first(), path.map(Path::new)) {
            (Some(c), Some(p)) if p.extension().is_some_and(|e| e == "gguf") => {
                c.dir.join(p.file_name().unwrap_or_default())
            }
            (Some(c), _) if !c.dir.is_dir() => {
                if !mode.engine().folder_models() {
                    tracing::warn!(
                        "skipping model \"{name}\": {} not found (check the disk and models.{name}.path)",
                        c.dir.display()
                    );
                    continue;
                }
                return Err(missing(c, &c.dir));
            }
            (Some(c), _) => c.dir.clone(),
            (None, Some(p)) => crate::config::expand_tilde(p.to_owned(), layers.env),
            (None, None) => return Err(bad_path("missing model path")),
        };
        if crate::engine::skip(name, &path, mode) {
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
        let l = crate::config::Layers {
            file,
            profile: toml::Table::new(),
            path: layers.path.clone(),
            env: layers.env,
        };
        let l = crate::engine::with_profile(l, &path, no_profile, cache_types)?;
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
/// by `model` or `model_name` is an error, or another model would answer for
/// it.
pub fn start_model<'a>(
    base: &crate::config::Layers<'a>,
    mode: Mode,
    model: Option<PathBuf>,
    model_name: Option<String>,
    no_profile: bool,
    cache_types: crate::config::CacheTypeFlags,
) -> Result<StartModel<'a>, Box<dyn Error>> {
    if let Some(p) = &model {
        crate::engine::check_kind(p, mode)?;
    }
    let mut extra = served_models(base, mode, no_profile, cache_types)?;
    let mut skipped = false;
    let model = base.model(model).and_then(|p| {
        skipped = crate::engine::skip(&p.display().to_string(), &p, mode);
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
            };
            let layers = crate::engine::with_profile(layers, &path, no_profile, cache_types)?;
            Ok(StartModel {
                path,
                name: None,
                skipped,
                layers,
                extra,
            })
        }
        Err(e) => {
            let models = base.file.get("models").and_then(toml::Value::as_table);
            if let Some(t) = model_name.as_ref().and_then(|n| models?.get(n)?.as_table())
                && let Some(path) = t.get("path").and_then(toml::Value::as_str)
            {
                let roots = t.get("read_paths").and_then(toml::Value::as_table);
                let at = |p: PathBuf| crate::config::expand_tilde(p, base.env);
                match roots {
                    Some(roots) => {
                        for root in roots.values().filter_map(toml::Value::as_str) {
                            crate::engine::check_kind(&at(root.into()).join(path), mode)?;
                        }
                    }
                    None => crate::engine::check_kind(&at(path.into()), mode)?,
                }
            }
            if extra.is_empty() {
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
    let (model_size, model_mtime) = engine_of(&path)?.stamp(&path)?;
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
    let mach = engine_of(&config.model_path)?.machine();
    let inst = instance(id, kind, model, config, eff, &mach)?;
    Ok(reg.admit_and_register(&inst, &mach, allow_overcommit)?)
}

/// Keeps `guard`'s entry at what the engine uses. Holds it weakly: a caller
/// that gives up on a load still removes the entry.
pub fn reserve(
    reg: &Registry,
    guard: &Arc<Guard>,
    vram_total: u64,
    overcommit: bool,
) -> golem_server::Reserve {
    let (reg, guard) = (reg.clone(), Arc::downgrade(guard));
    Box::new(move |used| {
        let Some(guard) = guard.upgrade() else {
            return (0, 0);
        };
        let others = reg.reserve(&guard, used, vram_total).unwrap_or_else(|e| {
            tracing::warn!("registry: {e}");
            (0, 0)
        });
        if overcommit { (0, 0) } else { others }
    })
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
    let (planned_vram, planned_ram) = engine_of(&config.model_path)?.planned(config, mach)?;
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
    let engine = mode.engine();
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
        let refused = engine.refused(args, layers)?;
        if !refused.is_empty() {
            return Err(format!(
                "model `{name}`: not available in {mode} mode, remove: {}",
                refused.join(", ")
            )
            .into());
        }
        engine.config(name, path, args, layers, l.parallel, ram_free)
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
        (None, None) => engine.default_name(&model)?,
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
    let overcommit = args.allow_overcommit;
    let reserve = reserve(reg, &guard, mode.engine().machine().vram_total, overcommit);
    let worker = mode.engine().spawn(Spawn {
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
    use crate::engine::tests::mode;

    #[test]
    fn parallel_above_one_needs_the_override() {
        assert!(super::check_parallel(1, false).is_ok());
        assert!(super::check_parallel(4, false).is_err());
        assert!(super::check_parallel(4, true).is_ok());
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
            super::start_model(&l, mode("gguf"), None, name, true, (None, None))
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
        assert_eq!(start(both.clone(), mode("gguf")), Ok((g.clone(), 0, false)));
        // The EXL3 entry is checked in its own mode.
        assert!(
            start(both.clone(), mode("exl3"))
                .unwrap_err()
                .contains("not allowed")
        );
        // Named on the command line, it is refused instead.
        let l = crate::config::Layers {
            file: toml::from_str(&both).unwrap(),
            ..crate::config::Layers::none()
        };
        let named = Some(d.to_string().into());
        let e = super::start_model(&l, mode("gguf"), named, None, true, (None, None));
        assert_eq!(
            e.err().unwrap().to_string(),
            format!(
                "{d} is an EXL3 model, which gguf mode cannot run; set mode = \"exl3\" in golem.toml"
            )
        );
        // A top-level `model` is skipped too.
        let top = format!("model = \"{d}\"\n{both}");
        assert_eq!(start(top, mode("gguf")), Ok((g, 0, true)));
        for only in [
            format!("model = \"{d}\""),
            format!("[models.e]\npath = \"{d}\""),
        ] {
            assert_eq!(
                start(only, mode("gguf")).unwrap_err(),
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
        let m = super::served_models(&l, mode("gguf"), true, (None, None)).unwrap();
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
                super::served_models(&l, mode("gguf"), true, (None, None)).is_err(),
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

    #[test]
    fn a_split_model_of_the_other_mode_named_by_model_name_says_so() {
        let d = rp_dirs("other-mode");
        let l = one_copy(&d.join("slow"), "path = \"x\"");
        let e = super::start_model(&l, mode("gguf"), None, Some("m".into()), true, (None, None))
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("is an EXL3 model"), "{e}");
    }

    fn rp_dirs(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("golem-rp-{tag}-{}", std::process::id()));
        for n in ["slow/q", "fast/q", "slow/x"] {
            std::fs::create_dir_all(d.join(n)).unwrap();
        }
        std::fs::write(d.join("slow/q/g.gguf"), []).unwrap();
        std::fs::write(d.join("fast/q/g.gguf"), []).unwrap();
        std::fs::write(
            d.join("slow/x/quantization_config.json"),
            r#"{"quant_method": "exl3"}"#,
        )
        .unwrap();
        d
    }

    #[test]
    fn a_model_with_read_paths_is_path_under_each_root() {
        let d = rp_dirs("primary");
        let toml = format!(
            "[disks]\nslow = {{ at = \"/\", ratio = 1 }}\nfast = {{ at = \"/\", ratio = 2 }}\n\
             [models.g]\npath = \"q/g.gguf\"\nread_paths.slow = \"{0}/slow\"\nread_paths.fast = \"{0}/fast\"\n",
            d.display()
        );
        let l = crate::config::Layers {
            file: toml::from_str(&toml).unwrap(),
            ..crate::config::Layers::none()
        };
        let m = super::served_models(&l, mode("gguf"), true, (None, None)).unwrap();
        assert_eq!(m[0].1, d.join("fast/q/g.gguf"));
        let copies = crate::disks::read_copies(&m[0].2.file, l.env).unwrap();
        let dirs: Vec<_> = copies.into_iter().map(|c| c.dir).collect();
        assert_eq!(dirs, [d.join("fast/q"), d.join("slow/q")]);

        let l = one_copy(&d.join("slow"), "path = \"x\"");
        let m = super::served_models(&l, mode("exl3"), true, (None, None)).unwrap();
        assert_eq!(m[0].1, d.join("slow/x"));
    }

    #[test]
    fn read_paths_takes_only_a_relative_path_that_is_there() {
        let d = rp_dirs("rejected");
        for (mode, root, path, key) in [
            (
                mode("gguf"),
                "slow",
                "path = \"/abs/g.gguf\"",
                "models.m.path",
            ),
            (mode("gguf"), "slow", "path = \"~/g.gguf\"", "models.m.path"),
            (mode("gguf"), "slow", "", "models.m.path"),
            (mode("exl3"), "slow", "", "models.m.path"),
            (
                mode("exl3"),
                "absent",
                "path = \"x\"",
                "models.m.read_paths.a",
            ),
            (
                mode("gguf"),
                "absent",
                "path = \"q/g.gguf\"",
                "models.m.read_paths.a",
            ),
        ] {
            let l = one_copy(&d.join(root), path);
            let e = super::served_models(&l, mode, true, (None, None))
                .err()
                .unwrap()
                .to_string();
            assert!(e.contains(key), "{root} {path}: {e}");
        }
        // Another mode's model on an unmounted disk stays skipped.
        let l = one_copy(&d.join("absent"), "path = \"x\"");
        assert!(
            super::served_models(&l, mode("gguf"), true, (None, None))
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn a_wrong_file_name_under_a_good_root_names_path() {
        let d = rp_dirs("wrong-file");
        let l = one_copy(&d.join("slow"), "path = \"q/nope.gguf\"");
        let e = super::served_models(&l, mode("gguf"), true, (None, None))
            .err()
            .unwrap()
            .to_string();
        assert!(
            e.contains("models.m.read_paths.a") && e.contains("models.m.path"),
            "{e}"
        );
        let l = one_copy(&d.join("slow"), "path = \"q/g.ggu\"");
        let served = super::served_models(&l, mode("gguf"), true, (None, None)).unwrap();
        assert!(served.is_empty());
    }
}
