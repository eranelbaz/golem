//! `serve` in `exl3` mode: the ExLlamaV3 fork on Python inside this process.

use std::error::Error;
use std::ffi::{CString, OsString};
use std::fs::Metadata;
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use golem_engine::FinishReason;
use golem_engine::config::EngineConfig;
use golem_plan::{KvCacheType, Machine};
use golem_server::{
    EVENT_CAPACITY, Event, Exl3Plan, Job, ReasoningMode, WorkerHandle, spawn_exl3_worker,
};

use crate::config::{ConfigError, Layers};
use crate::mode::{Mode, ModelFiles, Spawn};
use crate::run::EngineArgs;
use crate::serve::ServeArgs;

/// Set in the relaunched process.
const RELAUNCHED: &str = "GOLEM_EXL3_RELAUNCHED";

/// The checkout this binary was built in: the fork and the engine loop.
const REPO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

const ROCM_DIRS: [&str; 4] = [
    "_rocm_sdk_core/lib",
    "_rocm_sdk_libraries/lib",
    "_rocm_sdk_core/lib/rocm_sysdeps/lib",
    "_rocm_sdk_core/lib/llvm/lib",
];

/// RAM of the process besides the expert pool and saved state (`HOST` in
/// `engine/golem_exl3.py`).
const HOST_RAM: u64 = 4 << 30;

/// The Python packages `scripts/setup-exl3.sh` installed.
struct Python {
    packages: PathBuf,
}

impl Python {
    fn find() -> Result<Self, String> {
        let env = crate::serve::data_root()
            .ok_or("no data folder: set GOLEM_DATA_DIR or HOME")?
            .join("exl3-env");
        let packages = env.join("lib/python3.14/site-packages");
        if !packages.join("torch").is_dir() {
            return Err(format!(
                "exl3 mode needs PyTorch in {}: run scripts/setup-exl3.sh",
                env.display()
            ));
        }
        Ok(Self { packages })
    }

    fn library_path(&self, old: Option<OsString>) -> Result<OsString, std::env::JoinPathsError> {
        // An empty entry would mean the current folder.
        let old: Vec<PathBuf> = old
            .iter()
            .flat_map(std::env::split_paths)
            .filter(|p| !p.as_os_str().is_empty())
            .collect();
        std::env::join_paths(
            ROCM_DIRS
                .map(|d| self.packages.join(d))
                .into_iter()
                .chain(old),
        )
    }

    fn script(&self, fd: i32) -> String {
        // A JSON string is a valid Python string literal.
        let quote = |s: &str| serde_json::Value::from(s).to_string();
        // First on the path, or the system's own packages would win.
        format!(
            "import site, sys\npackages = {}\nsite.addsitedir(packages)\n\
             sys.path[:0] = [{}, {}, packages]\n\
             import golem_exl3\ngolem_exl3.main({fd})\n",
            quote(&self.packages.to_string_lossy()),
            quote(&format!("{REPO}/vendor/exllamav3")),
            quote(&format!("{REPO}/engine")),
        )
    }
}

/// Runs `script` (given its end of the socket) on its own thread. The other
/// end reads end-of-file once Python is done, however it ended.
fn start(
    script: impl FnOnce(i32) -> String,
) -> Result<(UnixStream, JoinHandle<()>), Box<dyn Error>> {
    let (ours, theirs) = UnixStream::pair()?;
    let script = CString::new(script(theirs.as_raw_fd()))?;
    let thread = std::thread::Builder::new()
        .name("golem-python".into())
        // Twice the main thread's usual size: PyTorch and Triton recurse deeply.
        .stack_size(16 << 20)
        .spawn(move || {
            if let Err(e) = crate::sys::run_python(&script) {
                tracing::error!("{e}");
            }
            drop(theirs);
        })?;
    Ok((ours, thread))
}

/// In `exl3` mode, replaces this process with itself on the ROCm libraries
/// PyTorch ships: this binary has loaded the system's by now, and PyTorch
/// does not load next to them. Call before any thread or fork.
pub fn relaunch() -> Result<(), Box<dyn Error>> {
    let mode = Mode::resolve(&Layers::from_process()?)?;
    if mode != Mode::Exl3 || relaunched() {
        return Ok(());
    }
    let path = Python::find()?.library_path(std::env::var_os("LD_LIBRARY_PATH"))?;
    Err(std::process::Command::new(std::env::current_exe()?)
        .args(std::env::args_os().skip(1))
        .env("LD_LIBRARY_PATH", path)
        // A wrong one makes Python end the process without an error envelope.
        .env_remove("PYTHONHOME")
        .env(RELAUNCHED, "1")
        .exec()
        .into())
}

fn relaunched() -> bool {
    std::env::var_os(RELAUNCHED).is_some()
}

/// Exits; in a relaunched process without exit handlers, which can hang while
/// Python runs.
pub fn exit(code: i32) -> ! {
    if relaunched() {
        crate::sys::exit_now(code)
    }
    std::process::exit(code)
}

/// The settings of `engine` and `l` the EXL3 engine cannot honour, as
/// `key = value`. A value that asks for what the engine does anyway is fine.
/// Every field is named, so a new setting does not compile until it is sorted.
pub(crate) fn refused(
    engine: &EngineArgs,
    snapshot_idle_release_min: Option<u64>,
    l: &Layers<'_>,
) -> Result<Vec<String>, ConfigError> {
    fn text<T: std::fmt::Debug>(flag: &Option<T>) -> Option<String> {
        flag.as_ref().map(|v| format!("{v:?}").to_lowercase())
    }
    let on = |flag: bool| flag.then(|| "true".to_owned());
    let EngineArgs {
        n_predict: _,
        ctx: _,
        cache_type_k: _,
        cache_type_v: _,
        ram_experts_gib: _,
        device_cache_experts: _,
        vram_experts_frac: _,
        vram_reserve_gib: _,
        prefill_stream: _,
        prefill_ubatch: _,
        snapshot_ram_gib: _,
        no_optimize_profile: _, // read by start_model
        threads,
        n_gpu_layers,
        flash_attn,
        cpu_moe_layers,
        io_threads,
        io_depth,
        numa_interleave,
        o_direct,
        async_h2d,
        role_major_pagein,
        device_wait,
        cpu_expert_math,
        cpu_expert_frac,
        cpu_expert_threads,
        manifest: _,
        timing_csv,
        routing_trace,
        miss_policy,
        miss_threshold,
        kld_dump,
        kld_force,
        vram_order,
        prefetch,
        prefetch_lookahead,
        residency,
        victim_ring,
        prefill_stream_min,
        prefill_stream_routed_max,
        prefill_gate,
        pin,
        full_verify,
    } = engine;
    let settings = [
        ("threads", text(threads), ""),
        ("n_gpu_layers", text(n_gpu_layers), "99"),
        ("flash_attn", on(*flash_attn), "false"),
        ("cpu_moe_layers", text(cpu_moe_layers), "0"),
        ("io_threads", text(io_threads), ""),
        ("io_depth", text(io_depth), ""),
        ("numa_interleave", on(*numa_interleave), "false"),
        ("o_direct", on(*o_direct), "true"),
        ("async_h2d", on(*async_h2d), "true"),
        ("role_major_pagein", on(*role_major_pagein), "false"),
        ("device_wait", text(device_wait), "off"),
        ("cpu_expert_math", on(*cpu_expert_math), "false"),
        ("cpu_expert_frac", text(cpu_expert_frac), ""),
        ("cpu_expert_threads", text(cpu_expert_threads), ""),
        ("timing_csv", text(timing_csv), ""),
        ("routing_trace", text(routing_trace), ""),
        ("miss_policy", text(miss_policy), "off"),
        ("miss_threshold", text(miss_threshold), ""),
        ("kld_dump", text(kld_dump), ""),
        ("kld_force", text(kld_force), ""),
        ("vram_order", text(vram_order), "recency"),
        ("prefetch", text(prefetch), "read"),
        ("prefetch_lookahead", text(prefetch_lookahead), "1"),
        ("residency", text(residency), "inclusive"),
        ("victim_ring_slots", text(victim_ring), "0"),
        ("prefill_stream_min", text(prefill_stream_min), ""),
        (
            "prefill_stream_routed_max",
            text(prefill_stream_routed_max),
            "",
        ),
        ("prefill_gate", text(prefill_gate), ""),
        ("pin", text(pin), "off"),
        ("full_verify", on(*full_verify), "false"),
        (
            "snapshot_idle_release_min",
            text(&snapshot_idle_release_min),
            "0",
        ),
    ];
    let mut found = Vec::new();
    for (key, flag, same) in settings {
        if let Some(value) = l.opt::<String>(flag, key)?
            && (same.is_empty() || value != same)
        {
            found.push(format!("{key} = {value}"));
        }
    }
    Ok(found)
}

/// The model's configuration and the snapshot bytes it asked for.
pub(crate) fn engine_config(
    name: &str,
    path: &Path,
    engine: &EngineArgs,
    l: &Layers<'_>,
    parallel: u32,
) -> Result<(EngineConfig, Option<u64>), Box<dyn Error>> {
    crate::serve::check_parallel(
        parallel,
        std::env::var("GOLEM_ALLOW_PARALLEL").as_deref() == Ok("1"),
    )?;
    if !path.exists() {
        return Err(format!("model `{name}`: {} not found", path.display()).into());
    }
    if Mode::of(path) != Mode::Exl3 {
        return Err(format!(
            "model `{name}`: {} is not an EXL3 folder: no quantization_config.json with \
             quant_method exl3",
            path.display()
        )
        .into());
    }
    // Whole GiB below: 0.5 would become 0, which derives the largest pool.
    if let Some(g) = l.opt(engine.ram_experts_gib, "ram_experts_gib")?
        && g != 0.0
        && g < 1.0
    {
        return Err(format!(
            "model `{name}`: ram_experts_gib {g}: use at least 1, or 0 for a derived pool"
        )
        .into());
    }
    let mut c = engine.to_config(path.to_path_buf(), l)?;
    let (k, v) = (c.cache_type_k, c.cache_type_v);
    let quantized = |t| matches!(t, KvCacheType::Q8_0 | KvCacheType::Q5_0 | KvCacheType::Q4_0);
    if (k, v) != (KvCacheType::F16, KvCacheType::F16) && !(quantized(k) && quantized(v)) {
        return Err(format!(
            "model `{name}`: cache_type_k/cache_type_v {k}/{v}: exl3 mode takes f16/f16, or \
             any two of q8_0, q5_0, q4_0"
        )
        .into());
    }
    c.parallel = parallel;
    if c.manifest_path.is_none() {
        c.manifest_path = Some(path.join("manifest.json")).filter(|m| m.is_file());
    }
    let saved = c.snapshot_ram_bytes;
    Ok((c, saved))
}

/// The path under `key` in the `[models.*]` entry whose `path` is this folder.
fn table_path(base: &Layers<'_>, path: &Path, key: &str) -> Option<PathBuf> {
    let full = |p: &Path| p.canonicalize().unwrap_or_else(|_| p.to_owned());
    let at = |v: &toml::Value, key: &str| {
        v.get(key)
            .and_then(toml::Value::as_str)
            .map(|p| crate::config::expand_tilde(p.into(), base.env))
    };
    base.file
        .get("models")
        .and_then(toml::Value::as_table)
        .into_iter()
        .flat_map(|m| m.values())
        .filter(|m| at(m, "path").is_some_and(|p| full(&p) == full(path)))
        .find_map(|m| at(m, key))
}

/// [`engine_config`] for a command that is not `serve`: refuses what the
/// engine cannot honour. `base` still holds the `[models.*]` tables.
pub(crate) fn command_config(
    name: &str,
    path: &Path,
    engine: &EngineArgs,
    l: &Layers<'_>,
    base: &Layers<'_>,
    parallel: u32,
) -> Result<(EngineConfig, Option<u64>), Box<dyn Error>> {
    let found = refused(engine, None, l)?;
    if !found.is_empty() {
        return Err(format!(
            "model `{name}`: not available in exl3 mode, remove: {}",
            found.join(", ")
        )
        .into());
    }
    let (mut c, saved) = engine_config(name, path, engine, l, parallel)?;
    if c.engram_dir.is_none() {
        c.engram_dir = table_path(base, path, "engram_dir");
    }
    // `engine_config` has fallen back to the folder's own manifest.
    if l.opt(engine.manifest.clone(), "manifest")?.is_none()
        && let Some(m) = table_path(base, path, "manifest")
    {
        c.manifest_path = Some(m);
    }
    Ok((c, saved))
}

/// Asks the engine what loading `cfg` would use.
pub(crate) fn plan_sizes(
    cfg: &EngineConfig,
    others: (u64, u64),
    coresident: bool,
) -> Result<Exl3Plan, Box<dyn Error>> {
    let python = Python::find()?;
    let (link, engine) = start(|fd| python.script(fd))?;
    let plan = golem_server::exl3_plan(cfg, others, coresident, link);
    let _ = engine.join();
    Ok(plan?)
}

/// Size of the card with the most memory, from sysfs: asking the driver here
/// would take VRAM before PyTorch does.
fn card_bytes() -> Option<u64> {
    std::fs::read_dir("/sys/class/drm")
        .ok()?
        .flatten()
        .filter_map(|e| std::fs::read_to_string(e.path().join("device/mem_info_vram_total")).ok())
        .filter_map(|s| s.trim().parse().ok())
        .max()
}

fn weights(dir: &Path) -> impl Iterator<Item = Metadata> {
    crate::profile::safetensors(dir).map(|(_, m)| m)
}

fn weight_bytes(dir: &Path) -> u64 {
    weights(dir).map(|m| m.len()).sum()
}

/// RAM the registry plans for `c`. The engine fits the real pool to what is
/// free when it loads.
fn planned_ram(c: &EngineConfig, ram_free: u64) -> u64 {
    let pool = match c.ram_experts_gib {
        0 => ram_free / 4 * 3,
        g => g << 30,
    };
    let saved = c.snapshot_ram_bytes.unwrap_or(2 << 30);
    (pool.min(weight_bytes(&c.model_path)) + saved + HOST_RAM).min(ram_free.saturating_sub(4 << 30))
}

/// Folders of EXL3 `.safetensors` files.
pub struct Exl3;

impl ModelFiles for Exl3 {
    fn default_name(&self, path: &Path) -> Result<String, Box<dyn Error>> {
        let name = |p: &Path| p.file_name().map(|n| n.to_string_lossy().into_owned());
        // `.` and `..` have none.
        name(path)
            .or_else(|| name(&path.canonicalize().ok()?))
            .ok_or_else(|| format!("{}: set model_name", path.display()).into())
    }

    fn stamp(&self, path: &Path) -> Result<(u64, u64), Box<dyn Error>> {
        let newest = weights(path)
            .map(|m| crate::serve::mtime(&m))
            .collect::<std::io::Result<Vec<_>>>()?;
        Ok((weight_bytes(path), newest.into_iter().max().unwrap_or(0)))
    }

    fn refused(&self, args: &ServeArgs, l: &Layers<'_>) -> Result<Vec<String>, ConfigError> {
        let ServeArgs {
            model: _,
            host: _,
            port: _,
            parallel: _,
            model_name: _,
            reasoning: _,
            detach: _,
            load_timeout: _,
            allow_overcommit: _,
            api_key: _,
            no_warm_start: _, // every start is cold
            snapshot_idle_release_min,
            engine,
        } = args;
        refused(engine, *snapshot_idle_release_min, l)
    }

    fn config(
        &self,
        name: &str,
        path: &Path,
        args: &ServeArgs,
        l: &Layers<'_>,
        parallel: u32,
        _: u64,
    ) -> Result<(EngineConfig, Option<u64>), Box<dyn Error>> {
        engine_config(name, path, &args.engine, l, parallel)
    }

    fn machine(&self) -> Machine {
        let card = card_bytes().unwrap_or(24 << 30);
        crate::plan::machine(Some(card as f64 / (1u64 << 30) as f64))
    }

    /// The whole card, also with an explicit `device_cache_experts`: the
    /// engine sizes the model only when it loads.
    fn planned(&self, config: &EngineConfig, mach: &Machine) -> Result<(u64, u64), Box<dyn Error>> {
        Ok((mach.vram_total, planned_ram(config, mach.ram_free)))
    }

    /// `refused` leaves no `snapshot_release` and no `sinks`.
    fn spawn(&self, s: Spawn) -> Result<WorkerHandle, Box<dyn Error>> {
        let python = Python::find()?;
        let (link, engine) = start(|fd| python.script(fd))?;
        Ok(spawn_exl3_worker(
            s.models,
            s.idle_unload,
            s.preload,
            s.coresident,
            s.overcommit,
            link,
            move || {
                let _ = engine.join();
            },
            s.reserve,
        )?)
    }

    fn plan(&self, args: &crate::plan::PlanArgs, base: &Layers<'_>) -> Result<i32, Box<dyn Error>> {
        crate::plan::plan_exl3(args, base)
    }

    fn sweep(
        &self,
        args: &crate::optimize::OptimizeArgs,
        path: &Path,
        l: &Layers<'_>,
    ) -> Result<crate::optimize::Sweep, Box<dyn Error>> {
        crate::optimize::sweep_exl3(args, path, l)
    }

    /// The engine sizes a model only when it loads: one that does not fit
    /// fails its load in the child.
    fn check_candidate(
        &self,
        _: &EngineConfig,
        _: &Machine,
        _: &crate::profile::Knobs,
    ) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn measure(
        &self,
        args: &crate::optimize::OptimizeArgs,
        k: &crate::profile::Knobs,
        path: &Path,
        l: &Layers<'_>,
        parent: &str,
    ) -> Result<crate::optimize::Measured, Box<dyn Error>> {
        crate::optimize::measure_exl3(args, k, l, path, parent)
    }
}

/// One loaded model to ask, without a server.
pub(crate) struct Chat {
    worker: WorkerHandle,
    name: String,
}

/// A whole reply.
pub(crate) struct Answer {
    pub text: String,
    pub completion_tokens: u32,
    #[cfg_attr(not(test), allow(dead_code))]
    pub finish: FinishReason,
    pub ttft: Option<Duration>,
    pub total: Duration,
}

impl Chat {
    pub fn load(
        name: &str,
        config: EngineConfig,
        overcommit: bool,
        reserve: golem_server::Reserve,
    ) -> Result<Self, Box<dyn Error>> {
        let worker = Exl3.spawn(Spawn {
            models: vec![(name.to_owned(), config)],
            idle_unload: None,
            snapshot_release: None,
            preload: true,
            coresident: false,
            overcommit,
            sinks: Default::default(),
            reserve,
        })?;
        Ok(Self {
            worker,
            name: name.to_owned(),
        })
    }

    /// Greedy. `out` gets each piece; reasoning stays in the text.
    pub fn ask(
        &mut self,
        history: &[serde_json::Value],
        max_tokens: u32,
        cancel: Arc<AtomicBool>,
        out: &mut dyn FnMut(&str),
    ) -> Result<Answer, Box<dyn Error>> {
        let raw = serde_json::json!({
            "model": self.name,
            "messages": history,
            "temperature": 0.0,
            "max_tokens": max_tokens,
        });
        let req = golem_api::policy::validate(&raw, &self.name)?;
        let (events, mut bounded) = tokio::sync::mpsc::channel(EVENT_CAPACITY);
        let (tx, drained) = std::sync::mpsc::channel();
        // The worker cancels a job whose channel is full.
        std::thread::spawn(move || {
            while let Some(e) = bounded.blocking_recv() {
                if tx.send((Instant::now(), e)).is_err() {
                    break;
                }
            }
        });
        let start = Instant::now();
        if !self.worker.submit(Job {
            req,
            cancel,
            events,
            reasoning: ReasoningMode::Inline,
        }) {
            return Err("the exl3 engine is gone".into());
        }
        let (mut text, mut ttft) = (String::new(), None);
        for (at, event) in drained {
            match event {
                Event::Text(t) => {
                    ttft.get_or_insert_with(|| at.duration_since(start));
                    out(&t);
                    text += &t;
                }
                Event::Done(o) => {
                    return Ok(Answer {
                        text,
                        completion_tokens: o.completion_tokens,
                        finish: o.finish,
                        ttft,
                        total: at.duration_since(start),
                    });
                }
                Event::Failed(e) => return Err(e.into()),
                Event::Reasoning(_) | Event::ToolCall(_) => {}
            }
        }
        Err("the exl3 engine stopped before the answer ended".into())
    }

    pub fn experts(&self) -> Option<[u64; 4]> {
        self.worker.health.exl3_experts()
    }

    /// Returns once the card is free.
    pub fn close(self) -> Result<(), Box<dyn Error>> {
        Ok(self.worker.shutdown(|| {}, Duration::from_secs(60))?)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::serve::Plan;
    use std::io::{Read, Write};

    fn resolve<'a>(args: &ServeArgs, base: &Layers<'a>) -> Result<Plan<'a>, Box<dyn Error>> {
        crate::serve::resolve(args, base, Mode::Exl3)
    }

    #[test]
    fn the_script_quotes_its_paths() {
        let p = Python {
            packages: "/data/it's \"here\"".into(),
        };
        let s = p.script(7);
        assert!(s.contains(r#"packages = "/data/it's \"here\"""#), "{s}");
        assert!(s.contains("golem_exl3.main(7)"), "{s}");
    }

    #[test]
    fn rocm_folders_come_before_the_callers_library_path() {
        let p = Python {
            packages: "/p".into(),
        };
        let path = |old: Option<&str>| {
            let path = p.library_path(old.map(Into::into)).unwrap();
            path.into_string().unwrap()
        };
        let own = path(None);
        assert!(
            own.starts_with("/p/_rocm_sdk_core/lib:/p/_rocm_sdk_libraries/lib:"),
            "{own}"
        );
        assert_eq!(path(Some("/old")), format!("{own}:/old"));
        assert_eq!(path(Some("")), own);
    }

    /// Needs libpython3.14. The interpreter starts once per process, so it runs
    /// in its own: plain `cargo test` shares one between tests.
    #[test]
    fn python_runs_once_and_lets_the_process_exit() {
        const ALONE: &str = "GOLEM_TEST_ALONE";
        if std::env::var_os(ALONE).is_none() {
            let name = "exl3::tests::python_runs_once_and_lets_the_process_exit";
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name])
                .env(ALONE, "1")
                .output()
                .unwrap();
            let report = String::from_utf8_lossy(&out.stdout);
            // A name that matches no test also exits with success.
            assert!(
                out.status.success() && report.contains("1 passed"),
                "{report}{}",
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }
        let (mut ours, thread) = start(|fd| {
            format!(
                "import _ctypes, os, socket\ns = socket.socket(fileno = os.dup({fd}))\n\
                 s.sendall(s.recv(9).upper())\ns.close()\n"
            )
        })
        .unwrap();
        ours.write_all(b"from rust").unwrap();
        let mut reply = String::new();
        ours.read_to_string(&mut reply).unwrap();
        assert_eq!(reply, "FROM RUST");
        thread.join().unwrap();
        assert!(crate::sys::run_python(c"pass").is_err());
    }

    #[test]
    fn a_script_that_fails_closes_the_socket() {
        let (mut ours, thread) =
            start(|fd| format!("import os\nos.write({fd}, b'x')\n1 / 0\n")).unwrap();
        let mut sent = String::new();
        ours.read_to_string(&mut sent).unwrap();
        assert_eq!(sent, "x", "the script ran");
        thread.join().unwrap();
    }

    fn parse(args: &[&str]) -> ServeArgs {
        #[derive(clap::Parser)]
        struct P {
            #[command(flatten)]
            a: ServeArgs,
        }
        <P as clap::Parser>::parse_from(args).a
    }

    /// Two EXL3 folders, `a` and `b`, and `golem.toml` text naming them `{0}`.
    fn layers(test: &str, toml: &str) -> Layers<'static> {
        let d = std::env::temp_dir().join(format!("golem-exl3-{}-{test}", std::process::id()));
        for n in ["a", "b"] {
            std::fs::create_dir_all(d.join(n)).unwrap();
            std::fs::write(
                d.join(n).join("quantization_config.json"),
                r#"{"quant_method": "exl3"}"#,
            )
            .unwrap();
        }
        Layers {
            file: toml::from_str(&toml.replace("{0}", d.to_str().unwrap())).unwrap(),
            ..Layers::none()
        }
    }

    #[test]
    fn a_model_names_its_engram_folder() {
        let base = layers(
            "engram",
            "[models.a]\npath = \"{0}/a\"\nengram_dir = \"{0}/engram\"\n[models.b]\npath = \"{0}/b\"\n",
        );
        let p = resolve(&parse(&["serve"]), &base).unwrap();
        let dirs: Vec<_> = p.models.iter().map(|(_, c)| c.engram_dir.clone()).collect();
        let a = p.models[0].1.model_path.with_file_name("engram");
        assert_eq!(dirs, [Some(a), None]);
    }

    #[test]
    fn a_folder_on_the_command_line_takes_its_tables_engram_folder() {
        let base = layers(
            "engram-cli",
            "[models.a]\npath = \"{0}/a\"\nengram_dir = \"{0}/engram\"\n",
        );
        let a = PathBuf::from(base.file["models"]["a"]["path"].as_str().unwrap());
        let want = a.with_file_name("engram");
        let top = Layers::none();
        let engine = parse(&["serve"]).engine;
        let dir = |p: &Path| {
            let (c, _) = command_config("a", p, &engine, &top, &base, 1).unwrap();
            c.engram_dir
        };
        assert_eq!(dir(&a), Some(want));
        assert_eq!(dir(&a.with_file_name("b")), None);
    }

    #[test]
    fn a_folder_on_the_command_line_takes_its_tables_manifest() {
        let base = layers(
            "manifest-cli",
            "[models.a]\npath = \"{0}/a\"\nmanifest = \"{0}/m.json\"\n[models.b]\npath = \"{0}/b\"\n",
        );
        let a = PathBuf::from(base.file["models"]["a"]["path"].as_str().unwrap());
        let b = a.with_file_name("b");
        for d in [&a, &b] {
            std::fs::write(d.join("manifest.json"), "{}").unwrap();
        }
        let manifest = |path: &Path, args: &[&str], top: &Layers<'_>| {
            let engine = parse(args).engine;
            let (c, _) = command_config("a", path, &engine, top, &base, 1).unwrap();
            c.manifest_path
        };
        let none = Layers::none();
        let own = Some(a.with_file_name("m.json"));
        assert_eq!(manifest(&a, &["serve"], &none), own);
        assert_eq!(
            manifest(&b, &["serve"], &none),
            Some(b.join("manifest.json"))
        );
        let flag = ["serve", "--manifest", "/flag.json"];
        assert_eq!(manifest(&a, &flag, &none), Some("/flag.json".into()));
        let env = Layers {
            env: &|k| (k == "GOLEM_MANIFEST").then(|| "/env.json".into()),
            ..Layers::none()
        };
        assert_eq!(manifest(&a, &["serve"], &env), Some("/env.json".into()));
        let top = Layers {
            file: toml::from_str("manifest = \"/top.json\"").unwrap(),
            ..Layers::none()
        };
        assert_eq!(manifest(&a, &["serve"], &top), Some("/top.json".into()));
    }

    #[test]
    fn models_take_their_settings_from_golem_toml() {
        let base = layers(
            "settings",
            "ctx = 8192\nram_experts_gib = 40\nvram_reserve_gib = 4\nmodel = \"{0}/a\"\n\
             [models.long]\npath = \"{0}/b\"\nctx = 131072\ndevice_cache_experts = 20\n\
             [models.g]\npath = \"/m/g.gguf\"\ntiming_csv = \"/t.csv\"\n",
        );
        let p = resolve(&parse(&["serve", "--n-predict", "100"]), &base).unwrap();
        let got: Vec<_> = p
            .models
            .iter()
            .map(|(n, c)| {
                (
                    n.as_str(),
                    c.n_ctx,
                    c.n_predict,
                    c.ram_experts_gib,
                    c.device_cache_experts,
                )
            })
            .collect();
        // Unnamed, `model` is served under its folder's name.
        assert_eq!(
            got,
            [("a", 8192, 100, 40, 0), ("long", 131_072, 100, 40, 20)]
        );
        let reserve = |c: &EngineConfig| c.vram_reserve_bytes == Some(4 << 30);
        assert!(p.models.iter().all(|(_, c)| reserve(c)));
        assert!(p.preload, "a top-level `model` loads at start");
    }

    #[test]
    fn settings_without_effect_are_refused_by_name() {
        let err = |test: &str, args: &[&str], toml: &str| {
            let base = layers(test, &format!("{toml}[models.a]\npath = \"{{0}}/a\"\n"));
            resolve(&parse(args), &base).err().map(|e| e.to_string())
        };
        let no = "model `a`: not available in exl3 mode, remove: ";
        assert_eq!(
            err("refuse-file", &["serve"], "threads = 8\npin = \"auto\"\n"),
            Some(format!("{no}threads = 8, pin = auto"))
        );
        let flags = ["serve", "--victim-ring", "4", "--timing-csv", "/t.csv"];
        assert_eq!(
            err("refuse-flags", &flags, ""),
            Some(format!(
                "{no}timing_csv = \"/t.csv\", victim_ring_slots = 4"
            ))
        );
        // What the engine does anyway may be said.
        let same = "o_direct = true\nprefill_stream = true\ncpu_expert_math = false\n\
                    prefetch = \"read\"\nvictim_ring_slots = 0\n";
        assert_eq!(err("same", &["serve", "--prefetch", "read"], same), None);
        assert_eq!(
            err("not-direct", &["serve"], "o_direct = false\n"),
            Some(format!("{no}o_direct = false"))
        );
        let e = err("parallel", &["serve", "--parallel", "2"], "").unwrap();
        assert!(e.contains("set GOLEM_ALLOW_PARALLEL=1"), "{e}");
        assert_eq!(err("wait", &["serve"], "device_wait = \"off\"\n"), None);
    }

    #[test]
    fn values_the_engine_would_misread_are_refused_at_start() {
        let err = |test: &str, toml: &str| {
            let base = layers(test, &format!("{toml}[models.a]\npath = \"{{0}}/a\"\n"));
            resolve(&parse(&["serve"]), &base)
                .err()
                .map(|e| e.to_string())
        };
        for (i, toml) in [
            "cache_type_k = \"q8_0\"\n",
            "cache_type_k = \"bf16\"\ncache_type_v = \"bf16\"\n",
        ]
        .into_iter()
        .enumerate()
        {
            let e = err(&format!("cache-{i}"), toml).unwrap();
            assert!(e.contains("exl3 mode takes f16/f16"), "{e}");
        }
        let mixed = "cache_type_k = \"q8_0\"\ncache_type_v = \"q4_0\"\n";
        assert_eq!(err("cache-ok", mixed), None);
        for (test, g) in [("half", 0.5), ("negative", -1.0)] {
            let e = err(test, &format!("ram_experts_gib = {g:?}\n")).unwrap();
            assert!(e.contains("use at least 1"), "{e}");
        }
        assert_eq!(err("zero", "ram_experts_gib = 0\n"), None);
    }

    #[test]
    fn a_folder_of_another_kind_is_refused_by_name() {
        let base = layers("other-kind", "[models.a]\npath = \"{0}\"\n");
        let e = resolve(&parse(&["serve"]), &base).err().unwrap();
        assert!(e.to_string().contains("is not an EXL3 folder"), "{e}");
    }

    /// A chat whose engine sends `reply(message)` one character per piece, or
    /// dies on `None`. The thread returns every `generate` message.
    pub(crate) fn scripted(
        test: &str,
        reply: impl Fn(&serde_json::Value) -> Option<String> + Send + 'static,
    ) -> (Chat, JoinHandle<Vec<serde_json::Value>>) {
        use serde_json::json;
        use std::io::BufRead;
        let d = std::env::temp_dir().join(format!("golem-chat-{}-{test}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), r#"{"model_type": "glm5_next"}"#).unwrap();
        let (ours, theirs) = UnixStream::pair().unwrap();
        let folder = d.clone();
        let t = std::thread::spawn(move || {
            let mut asked = Vec::new();
            let say = |v: serde_json::Value| writeln!(&theirs, "{v}").unwrap();
            say(json!({"event": "ready"}));
            for line in std::io::BufReader::new(theirs.try_clone().unwrap()).lines() {
                let m: serde_json::Value = serde_json::from_str(&line.unwrap()).unwrap();
                match m["op"].as_str().unwrap() {
                    "load" => say(json!({"event": "loaded", "notes": [], "locked": 0})),
                    "generate" => {
                        let text = reply(&m);
                        asked.push(m);
                        let Some(text) = text else { break };
                        for (i, c) in text.chars().enumerate() {
                            say(json!({"event": "text", "id": 0, "text": c}));
                            // Paced: a burst can fill the job's channel before it is drained.
                            if i % 64 == 63 {
                                std::thread::sleep(Duration::from_millis(1));
                            }
                        }
                        say(json!({"event": "done", "id": 0, "finish": "length",
                            "prompt_tokens": 1, "completion_tokens": text.len(),
                            "stop_index": null, "tiers": null}));
                    }
                    "unload" => say(json!({"event": "unloaded"})),
                    _ => {}
                }
            }
            std::fs::remove_dir_all(folder).unwrap();
            asked
        });
        let config = EngineConfig {
            model_path: d,
            n_ctx: 4096,
            ..Default::default()
        };
        let worker = spawn_exl3_worker(
            vec![("a".into(), config)],
            None,
            true,
            false,
            false,
            ours,
            || {},
            Box::new(|_| (0, 0)),
        )
        .unwrap();
        let name = "a".into();
        (Chat { worker, name }, t)
    }

    #[test]
    fn a_chat_keeps_every_piece_of_a_long_answer() {
        let (mut chat, t) = scripted("long", |_| Some("x".repeat(1000)));
        let history = [serde_json::json!({"role": "user", "content": "hi"})];
        let mut seen = 0;
        let a = chat
            .ask(&history, 1000, Default::default(), &mut |s| {
                // A slow reader: without the drain thread the channel fills.
                if seen == 0 {
                    std::thread::sleep(Duration::from_millis(500));
                }
                seen += s.len();
            })
            .unwrap();
        assert_eq!(
            (a.text.len(), seen, a.completion_tokens),
            (1000, 1000, 1000)
        );
        assert_eq!(a.finish, FinishReason::Length);
        assert!(a.ttft.unwrap() <= a.total);
        chat.close().unwrap();
        t.join().unwrap();
    }

    #[test]
    fn an_engine_that_dies_mid_answer_is_an_error() {
        let (mut chat, t) = scripted("dies", |_| None);
        let history = [serde_json::json!({"role": "user", "content": "hi"})];
        assert!(
            chat.ask(&history, 4, Default::default(), &mut |_| {})
                .is_err()
        );
        let _ = chat.close();
        t.join().unwrap();
    }

    #[test]
    fn a_folders_stamp_is_the_size_and_newest_time_of_its_weights() {
        let d = std::env::temp_dir().join(format!("golem-exl3-{}-stamp", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for (name, secs) in [("1.safetensors", 50), ("2.safetensors", 70), ("c.json", 90)] {
            let f = std::fs::File::create(d.join(name)).unwrap();
            f.set_len(100).unwrap();
            f.set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(secs))
                .unwrap();
        }
        assert_eq!(Exl3.stamp(&d).unwrap(), (200, 70));
        std::fs::create_dir_all(d.join("sub")).unwrap();
        let name = d.file_name().unwrap().to_str().unwrap();
        assert_eq!(Exl3.default_name(&d).unwrap(), name);
        assert_eq!(Exl3.default_name(&d.join("sub/..")).unwrap(), name);
        assert!(Exl3.default_name(Path::new("/")).is_err());
    }

    #[test]
    fn a_missing_folder_is_refused_by_name() {
        let base = layers("missing", "[models.a]\npath = \"{0}/nowhere\"\n");
        let e = resolve(&parse(&["serve"]), &base)
            .err()
            .unwrap()
            .to_string();
        assert!(
            e.starts_with("model `a`: ") && e.ends_with("not found"),
            "{e}"
        );
    }

    #[test]
    fn a_folders_manifest_is_used_unless_one_is_named() {
        let base = layers(
            "manifest",
            "[models.a]\npath = \"{0}/a\"\n[models.b]\npath = \"{0}/b\"\nmanifest = \"{0}/m.json\"\n",
        );
        let a = resolve(&parse(&["serve"]), &base).unwrap().models[0]
            .1
            .model_path
            .clone();
        std::fs::write(a.join("manifest.json"), "{}").unwrap();
        let p = resolve(&parse(&["serve"]), &base).unwrap();
        let found: Vec<_> = p
            .models
            .iter()
            .map(|(_, c)| c.manifest_path.clone())
            .collect();
        assert_eq!(
            found,
            [
                Some(a.join("manifest.json")),
                Some(a.with_file_name("m.json"))
            ]
        );
    }

    #[test]
    fn a_skipped_model_takes_its_name_along() {
        let base = layers(
            "skipped",
            "model = \"/m/g.gguf\"\nmodel_name = \"g\"\n[models.a]\npath = \"{0}/a\"\n",
        );
        let p = resolve(&parse(&["serve"]), &base).unwrap();
        assert_eq!((p.models[0].0.as_str(), p.preload), ("a", false));
    }

    #[test]
    fn planned_ram_is_capped_at_the_models_weights() {
        let d = std::env::temp_dir().join(format!("golem-exl3-{}-ram", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("m.safetensors"), [0; 1000]).unwrap();
        let mut c = EngineConfig {
            model_path: d,
            snapshot_ram_bytes: Some(24),
            ..Default::default()
        };
        assert_eq!(planned_ram(&c, 64 << 30), 1024 + HOST_RAM);
        c.ram_experts_gib = 40;
        assert_eq!(planned_ram(&c, 64 << 30), 1024 + HOST_RAM);
        assert_eq!(planned_ram(&c, 5 << 30), 1 << 30);
    }
}
