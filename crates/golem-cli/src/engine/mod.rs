//! `mode` in `golem.toml`: which engine this process runs, and what the
//! commands need from it.

use std::error::Error;
use std::path::{Path, PathBuf};
use std::time::Duration;

use golem_engine::config::EngineConfig;
use golem_plan::Machine;
use golem_server::{TurnSinks, WorkerHandle};

use crate::config::{CacheTypeFlags, ConfigError, Layers};
use crate::optimize::{Measured, OptimizeArgs, Sweep};
use crate::plan::PlanArgs;
use crate::profile::{Fingerprint, Knobs};
use crate::run::RunArgs;
use crate::serve::{ServeArgs, StartModel};

pub mod exl3;
pub mod gguf;
mod parity;

/// The models to serve and how, for [`Engine::spawn`].
pub struct Spawn {
    pub models: Vec<(String, EngineConfig)>,
    pub idle_unload: Option<Duration>,
    pub snapshot_release: Option<Duration>,
    pub preload: bool,
    pub coresident: bool,
    pub overcommit: bool,
    pub sinks: TurnSinks,
    pub reserve: golem_server::Reserve,
}

/// How one kind of model on disk runs. No method has a default body: an
/// engine that lacks a feature says so in its own code, or it does not compile.
pub trait Engine {
    /// The model at `path` is one this engine runs, by what is on disk.
    fn detects(&self, path: &Path) -> bool;

    /// The files that hold the model's weights, in a fixed order.
    fn weight_files(&self, path: &Path) -> Result<Vec<PathBuf>, Box<dyn Error>>;

    /// What a saved profile depends on besides Golem's own version and the
    /// llama.cpp pin; empty for nothing. A change loses the engine's saved
    /// profiles.
    fn pin(&self) -> String;

    /// Readies this process to run the engine and may replace it. Called
    /// before any thread or fork.
    fn prepare(&self) -> Result<(), Box<dyn Error>>;

    /// This process must end without exit handlers, which could hang.
    fn skips_exit_handlers(&self) -> bool;

    /// The served name of a model the user gave none.
    fn default_name(&self, path: &Path) -> Result<String, Box<dyn Error>>;

    /// Size in bytes and modification time in Unix seconds.
    fn stamp(&self, path: &Path) -> Result<(u64, u64), Box<dyn Error>>;

    /// The settings of `args` and `l` the engine cannot honour, as
    /// `key = value`.
    fn refused(&self, args: &ServeArgs, l: &Layers<'_>) -> Result<Vec<String>, ConfigError>;

    /// The model's configuration and the snapshot bytes it asked for. `name`
    /// is for errors.
    fn config(
        &self,
        name: &str,
        path: &Path,
        args: &ServeArgs,
        l: &Layers<'_>,
        parallel: u32,
        ram_free: u64,
    ) -> Result<(EngineConfig, Option<u64>), Box<dyn Error>>;

    /// The machine admission plans against.
    fn machine(&self) -> Machine;

    /// VRAM and RAM the registry plans for `config`.
    fn planned(&self, config: &EngineConfig, mach: &Machine) -> Result<(u64, u64), Box<dyn Error>>;

    /// Starts the engine.
    fn spawn(&self, s: Spawn) -> Result<WorkerHandle, Box<dyn Error>>;

    /// `golem run`: one prompt, or a chat on stdin.
    fn run(&self, args: &RunArgs, model: &Path, l: Layers<'_>) -> Result<(), Box<dyn Error>>;

    /// `golem plan`; returns the exit code (0 fits, 2 infeasible). `base`
    /// still holds the `[models.*]` tables.
    fn plan(
        &self,
        args: &PlanArgs,
        base: &Layers<'_>,
        start: StartModel<'_>,
    ) -> Result<i32, Box<dyn Error>>;

    /// What `golem optimize` sweeps for the model at `path`.
    fn sweep(
        &self,
        args: &OptimizeArgs,
        path: &Path,
        l: &Layers<'_>,
    ) -> Result<Sweep, Box<dyn Error>>;

    /// Refuses, without loading it, a candidate that cannot fit.
    fn check_candidate(
        &self,
        config: &EngineConfig,
        mach: &Machine,
        k: &Knobs,
    ) -> Result<(), Box<dyn Error>>;

    /// Loads the model with `k` and measures it, in the sweep's child process.
    /// `parent` is the registry entry that reserves its memory.
    fn measure(
        &self,
        args: &OptimizeArgs,
        k: &Knobs,
        path: &Path,
        l: &Layers<'_>,
        parent: &str,
    ) -> Result<Measured, Box<dyn Error>>;
}

/// The one engine this process runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// llama.cpp.
    Gguf,
    /// The ExLlamaV3 fork.
    Exl3,
}

/// One mode, all in one place.
#[derive(Clone, Copy)]
struct ModeRow {
    mode: Mode,
    /// The value of `mode`.
    name: &'static str,
    /// The kind of model it runs, for messages.
    model: &'static str,
    engine: &'static dyn Engine,
}

impl std::str::FromStr for Mode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Self::ALL
            .iter()
            .find(|r| r.name == s)
            .map(|r| r.mode)
            .ok_or_else(|| {
                let names = Self::ALL.map(|r| format!("{:?}", r.name));
                format!("expected {}", names.join(" or "))
            })
    }
}

impl std::fmt::Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.row().name)
    }
}

impl Mode {
    const ALL: [ModeRow; 2] = [
        ModeRow {
            mode: Self::Gguf,
            name: "gguf",
            model: "a GGUF model",
            engine: &gguf::GgufEngine,
        },
        ModeRow {
            mode: Self::Exl3,
            name: "exl3",
            model: "an EXL3 model",
            engine: &exl3::Exl3Engine,
        },
    ];

    /// A new mode needs an arm here, and an index past the end of the table
    /// does not compile: so it needs a row too.
    fn row(self) -> ModeRow {
        match self {
            Self::Gguf => Self::ALL[0],
            Self::Exl3 => Self::ALL[1],
        }
    }

    /// The mode that runs the model at `path`; `None` when no engine knows it.
    pub fn of(path: &Path) -> Option<Self> {
        Self::ALL
            .iter()
            .find(|r| r.engine.detects(path))
            .map(|r| r.mode)
    }

    /// `mode` from the top level of `golem.toml`.
    pub fn resolve(layers: &Layers<'_>) -> Result<Self, ConfigError> {
        layers.get(None, "mode", Self::Gguf)
    }

    /// The kind of model this mode runs, for messages.
    pub fn model(self) -> &'static str {
        self.row().model
    }

    /// The engine this mode runs.
    pub fn engine(self) -> &'static dyn Engine {
        self.row().engine
    }
}

/// The engine that runs the model at `path`.
pub fn engine_of(path: &Path) -> Result<&'static dyn Engine, String> {
    Mode::of(path)
        .map(Mode::engine)
        .ok_or_else(|| format!("{}: no known kind of model", path.display()))
}

/// What a saved profile of the model at `path` is found by.
pub fn fingerprint(path: &Path) -> Result<Fingerprint, Box<dyn Error>> {
    let engine = engine_of(path)?;
    crate::profile::fingerprint(&engine.weight_files(path)?, &engine.pin())
}

/// [`Layers::with_profile`] for the model at `path`, unless `disabled`
/// (`--no-optimize-profile`).
pub fn with_profile<'a>(
    l: Layers<'a>,
    path: &Path,
    disabled: bool,
    cache_types: CacheTypeFlags,
) -> Result<Layers<'a>, ConfigError> {
    if disabled {
        return Ok(l);
    }
    l.with_profile(fingerprint(path).ok(), cache_types)
}

/// Readies this process for the configured engine; call before any thread or
/// fork. When that fails, `check` may name a mistake of the command's own,
/// which no repaired installation would cure.
pub fn prepare(
    check: impl FnOnce(&Layers<'_>, Mode) -> Result<(), Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    let layers = Layers::from_process()?;
    let mode = Mode::resolve(&layers)?;
    mode.engine().prepare().or_else(|e| {
        check(&layers, mode)?;
        Err(e)
    })
}

/// Ends the process.
pub fn exit(code: i32) -> ! {
    if Mode::ALL.iter().any(|r| r.engine.skips_exit_handlers()) {
        crate::sys::exit_now(code)
    }
    std::process::exit(code)
}

/// What the model at `path` is when `mode` cannot run it. `None` for a folder
/// that is missing or of no known kind: `serve` refuses it by name.
pub fn wrong_kind(path: &Path, mode: Mode) -> Option<Mode> {
    Mode::of(path).filter(|kind| *kind != mode)
}

/// Refuses a model that `mode` cannot run.
pub fn check_kind(path: &Path, mode: Mode) -> Result<(), String> {
    match wrong_kind(path, mode) {
        Some(kind) => Err(format!(
            "{} is {}, which {mode} mode cannot run; set mode = \"{kind}\" in golem.toml",
            path.display(),
            kind.model()
        )),
        None => Ok(()),
    }
}

fn warning(name: &str, kind: &str, mode: Mode) -> String {
    format!("skipping model \"{name}\": it is {kind} and Golem runs in {mode} mode (wrong mode)")
}

/// Warns and returns `true` when `mode` cannot run the model at `path`.
pub fn skip(name: &str, path: &Path, mode: Mode) -> bool {
    let kind = wrong_kind(path, mode);
    if let Some(kind) = kind {
        tracing::warn!("{}", warning(name, kind.model(), mode));
    }
    kind.is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str, quant: Option<&str>) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("golem-mode-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        if let Some(q) = quant {
            std::fs::write(d.join("quantization_config.json"), q).unwrap();
        }
        d
    }

    #[test]
    fn a_folder_is_exl3_only_when_its_config_says_so() {
        let exl3 = folder("a", Some(r#"{"quant_method": "exl3", "bits": 2.56}"#));
        let awq = folder("b", Some(r#"{"quant_method": "awq"}"#));
        assert_eq!(Mode::of(&exl3), Some(Mode::Exl3));
        assert_eq!(Mode::of(&awq), None);
        assert_eq!(Mode::of(&folder("c.gguf", None)), None);
        assert_eq!(Mode::of(Path::new("/nonexistent/m")), None);
        assert_eq!(
            Mode::of(&exl3.join("quantization_config.json")),
            Some(Mode::Gguf),
            "any file"
        );
        assert_eq!(wrong_kind(&exl3, Mode::Gguf), Some(Mode::Exl3));
        let gguf = Path::new("/nonexistent/m.gguf");
        assert_eq!(wrong_kind(gguf, Mode::Exl3), Some(Mode::Gguf));
        assert_eq!(wrong_kind(&awq, Mode::Exl3), None, "refused, not skipped");
        assert!(check_kind(gguf, Mode::Gguf).is_ok());
        assert!(check_kind(&exl3, Mode::Exl3).is_ok());
        assert_eq!(
            check_kind(gguf, Mode::Exl3).unwrap_err(),
            "/nonexistent/m.gguf is a GGUF model, which exl3 mode cannot run; \
             set mode = \"gguf\" in golem.toml"
        );
        let e = check_kind(&exl3, Mode::Gguf).unwrap_err();
        assert!(
            e.ends_with(
                " is an EXL3 model, which gguf mode cannot run; set mode = \"exl3\" in golem.toml"
            ),
            "{e}"
        );
    }

    /// A saved profile is found by its fingerprint, so what goes into one must
    /// not change: every user's profile would be lost.
    #[test]
    fn a_models_fingerprint_is_built_as_it_always_was() {
        use crate::profile::{FingerprintInput, fingerprint_of};
        let probe = |path: &Path| {
            let engine = engine_of(path).unwrap();
            crate::profile::probe(&engine.weight_files(path).unwrap(), &engine.pin())
        };
        let d = folder("fp", Some(r#"{"quant_method": "exl3"}"#));
        let at = std::time::UNIX_EPOCH + Duration::from_secs(70);
        for name in ["b.safetensors", "a.safetensors", "config.json"] {
            let f = std::fs::File::create(d.join(name)).unwrap();
            f.set_len(4).unwrap();
            f.set_modified(at).unwrap();
        }
        let pin = |file: &str| {
            let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
            let lock = std::fs::read_to_string(format!("{root}/{file}")).unwrap();
            let sha = lock
                .lines()
                .find_map(|l| l.strip_prefix("content_sha256 = "));
            sha.unwrap().to_owned()
        };
        let gguf = format!(
            "{} pin={}",
            env!("CARGO_PKG_VERSION"),
            pin("vendor/VENDOR_SHA")
        );
        let exl3 = format!("{gguf} exl3={}", pin("engine/exllamav3.lock"));
        let i = probe(&d).unwrap();
        let shard = |n: &str| (n.to_owned(), 4, 70);
        assert_eq!(
            i.model_shards,
            [shard("a.safetensors"), shard("b.safetensors")]
        );
        assert_eq!(i.engine, exl3);

        let split = xtask::tiny_hybrid::cached_fixture();
        let i = probe(&split).unwrap();
        let names: Vec<_> = i.model_shards.iter().map(|s| s.0.as_str()).collect();
        assert!(names.len() > 1 && names.is_sorted(), "{names:?}");
        assert_eq!(i.engine, gguf);

        let fixed = FingerprintInput {
            cpu: "c".into(),
            gpu: vec!["g".into()],
            model_shards: vec![shard("a")],
            engine: "e".into(),
        };
        assert_eq!(
            serde_json::to_string(&fixed).unwrap(),
            r#"{"cpu":"c","gpu":["g"],"model_shards":[["a",4,70]],"engine":"e"}"#
        );
        assert_eq!(
            fingerprint_of(&fixed).unwrap().0,
            "0e5ed5503d45d2ae7579ce59474f7431575c75b47b9ddd98163f29722126d53d"
        );
    }

    #[test]
    fn mode_defaults_to_gguf_and_rejects_other_values() {
        let mode = |s: &str| {
            Mode::resolve(&Layers {
                file: toml::from_str(s).unwrap(),
                ..Layers::none()
            })
        };
        assert_eq!(mode("").unwrap(), Mode::Gguf);
        assert_eq!(mode("mode = \"exl3\"").unwrap(), Mode::Exl3);
        let e = mode("mode = \"both\"").unwrap_err().to_string();
        assert!(e.ends_with("expected \"gguf\" or \"exl3\""), "{e}");
    }

    #[test]
    fn every_mode_is_parsed_from_its_name() {
        for r in Mode::ALL {
            assert_eq!(r.mode.row().name, r.name);
            assert_eq!(r.mode.to_string().parse(), Ok(r.mode));
        }
    }

    #[test]
    fn the_warning_names_the_model_its_kind_and_the_mode() {
        assert_eq!(
            warning("glm-gguf", "a GGUF model", Mode::Exl3),
            "skipping model \"glm-gguf\": it is a GGUF model and Golem runs in exl3 mode \
             (wrong mode)"
        );
        assert_eq!(
            warning("glm-exl3", "an EXL3 model", Mode::Gguf),
            "skipping model \"glm-exl3\": it is an EXL3 model and Golem runs in gguf mode \
             (wrong mode)"
        );
    }
}
