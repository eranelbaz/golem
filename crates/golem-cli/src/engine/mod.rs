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
pub trait Engine: Sync {
    /// The value of `mode`, and the engine's folder here.
    fn name(&self) -> &'static str;

    /// The kind of model it runs, for messages.
    fn model(&self) -> &'static str;

    /// The model at `path` is one this engine runs, by what is on disk. Only
    /// its own: the first engine that says yes gets the model.
    fn detects(&self, path: &Path) -> bool;

    /// A model is a folder, not a file in one.
    fn folder_models(&self) -> bool;

    /// The files that hold the model's weights, in a fixed order.
    fn weight_files(&self, path: &Path) -> Result<Vec<PathBuf>, Box<dyn Error>>;

    /// What a saved profile depends on besides Golem's own version. A change
    /// loses the engine's saved profiles.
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

    /// A small model on disk that only this engine detects, written into
    /// `dir` if it is not a cached one.
    #[cfg(test)]
    fn sample(&self, dir: &Path) -> PathBuf;
}

/// Every engine.
static ENGINES: &[&dyn Engine] = &[
    // The default `mode`.
    &gguf::GgufEngine,
    &exl3::Exl3Engine,
];

/// The one engine this process runs: an entry of [`ENGINES`].
#[derive(Clone, Copy)]
pub struct Mode(&'static dyn Engine);

/// Names are unique; the engines' addresses need not be.
impl PartialEq for Mode {
    fn eq(&self, other: &Self) -> bool {
        self.0.name() == other.0.name()
    }
}

impl std::str::FromStr for Mode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        ENGINES
            .iter()
            .find(|e| e.name() == s)
            .map(|e| Self(*e))
            .ok_or_else(|| {
                let names: Vec<_> = ENGINES.iter().map(|e| format!("{:?}", e.name())).collect();
                format!("expected {}", names.join(" or "))
            })
    }
}

impl std::fmt::Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0.name())
    }
}

impl std::fmt::Debug for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Mode({self})")
    }
}

impl Mode {
    /// The mode that runs the model at `path`; `None` when no engine knows it.
    pub fn of(path: &Path) -> Option<Self> {
        ENGINES.iter().find(|e| e.detects(path)).map(|e| Self(*e))
    }

    /// `mode` from the top level of `golem.toml`.
    pub fn resolve(layers: &Layers<'_>) -> Result<Self, ConfigError> {
        layers.get(None, "mode", Self(ENGINES[0]))
    }

    /// The kind of model this mode runs, for messages.
    pub fn model(self) -> &'static str {
        self.0.model()
    }

    /// The engine this mode runs.
    pub fn engine(self) -> &'static dyn Engine {
        self.0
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
    if ENGINES.iter().any(|e| e.skips_exit_handlers()) {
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
pub(crate) mod tests {
    use super::*;

    pub(crate) fn mode(name: &str) -> Mode {
        name.parse().unwrap()
    }

    fn folder(root: &Path, name: &str, quant: Option<&str>) -> std::path::PathBuf {
        let d = root.join(name);
        std::fs::create_dir_all(&d).unwrap();
        if let Some(q) = quant {
            std::fs::write(d.join("quantization_config.json"), q).unwrap();
        }
        d
    }

    #[test]
    fn a_folder_is_exl3_only_when_its_config_says_so() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let exl3 = folder(root, "a", Some(r#"{"quant_method": "exl3", "bits": 2.56}"#));
        let awq = folder(root, "b", Some(r#"{"quant_method": "awq"}"#));
        assert_eq!(Mode::of(&exl3), Some(mode("exl3")));
        assert_eq!(Mode::of(&awq), None);
        assert_eq!(Mode::of(&folder(root, "c.gguf", None)), None);
        assert_eq!(Mode::of(Path::new("/nonexistent/m")), None);
        assert_eq!(Mode::of(&exl3.join("quantization_config.json")), None);
        assert_eq!(wrong_kind(&exl3, mode("gguf")), Some(mode("exl3")));
        let gguf = Path::new("/nonexistent/m.gguf");
        assert_eq!(wrong_kind(gguf, mode("exl3")), Some(mode("gguf")));
        assert_eq!(wrong_kind(&awq, mode("exl3")), None, "refused, not skipped");
        assert!(check_kind(gguf, mode("gguf")).is_ok());
        assert!(check_kind(&exl3, mode("exl3")).is_ok());
        assert_eq!(
            check_kind(gguf, mode("exl3")).unwrap_err(),
            "/nonexistent/m.gguf is a GGUF model, which exl3 mode cannot run; \
             set mode = \"gguf\" in golem.toml"
        );
        let e = check_kind(&exl3, mode("gguf")).unwrap_err();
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
        let tmp = tempfile::tempdir().unwrap();
        let d = folder(tmp.path(), "fp", Some(r#"{"quant_method": "exl3"}"#));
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
        let from = |s: &str| {
            Mode::resolve(&Layers {
                file: toml::from_str(s).unwrap(),
                ..Layers::none()
            })
        };
        assert_eq!(from("").unwrap(), mode("gguf"));
        assert_eq!(from("mode = \"exl3\"").unwrap(), mode("exl3"));
        let e = from("mode = \"both\"").unwrap_err().to_string();
        assert!(e.contains("expected \"gguf\" or \"exl3\""), "{e}");
    }

    #[test]
    fn every_folder_here_is_a_registered_engine() {
        let here = concat!(env!("CARGO_MANIFEST_DIR"), "/src/engine");
        let mut folders: Vec<_> = std::fs::read_dir(here)
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.is_dir())
            .map(|p| p.file_name().unwrap().to_str().unwrap().to_owned())
            .collect();
        let mut names: Vec<_> = ENGINES.iter().map(|e| e.name()).collect();
        folders.sort();
        names.sort_unstable();
        assert_eq!(folders, names, "folders of src/engine and names in ENGINES");
    }

    #[test]
    fn every_engine_answers_to_its_name_and_its_model() {
        let mut texts = std::collections::HashSet::new();
        for e in ENGINES {
            let name = e.name();
            assert_eq!(mode(name).engine().name(), name);
            assert!(texts.insert(e.model()), "{name}: {} twice", e.model());
            assert!(!e.model().is_empty(), "{name}");

            let tmp = tempfile::tempdir().unwrap();
            let sample = e.sample(tmp.path());
            let found: Vec<_> = ENGINES
                .iter()
                .filter(|e| e.detects(&sample))
                .map(|e| e.name())
                .collect();
            assert_eq!(found, [name], "who detects {}", sample.display());
            assert_eq!(Mode::of(&sample), Some(mode(name)));

            let files = e.weight_files(&sample).unwrap();
            assert!(!files.is_empty(), "{name}: no weight files");
            assert!(files.iter().all(|f| f.is_file()), "{name}: {files:?}");
            assert_eq!(files, e.weight_files(&sample).unwrap(), "{name}: order");
        }
    }

    #[test]
    fn no_engine_detects_what_is_not_a_model() {
        let tmp = tempfile::tempdir().unwrap();
        let text = folder(tmp.path(), "foreign", None).join("text");
        std::fs::write(&text, "not a model").unwrap();
        let empty = text.with_file_name("empty");
        std::fs::write(&empty, "").unwrap();
        for path in [
            Path::new("/nonexistent/m"),
            &folder(tmp.path(), "no-model", None),
            &text,
            &empty,
        ] {
            assert_eq!(Mode::of(path), None, "{}", path.display());
        }
    }

    #[test]
    fn every_engine_has_a_pin_of_its_own() {
        let mut pins = std::collections::HashSet::new();
        for e in ENGINES {
            assert!(!e.pin().trim().is_empty(), "{}: empty pin", e.name());
            assert!(pins.insert(e.pin()), "{}: another engine's pin", e.name());
        }
    }

    #[test]
    fn the_warning_names_the_model_its_kind_and_the_mode() {
        assert_eq!(
            warning("glm-gguf", "a GGUF model", mode("exl3")),
            "skipping model \"glm-gguf\": it is a GGUF model and Golem runs in exl3 mode \
             (wrong mode)"
        );
        assert_eq!(
            warning("glm-exl3", "an EXL3 model", mode("gguf")),
            "skipping model \"glm-exl3\": it is an EXL3 model and Golem runs in gguf mode \
             (wrong mode)"
        );
    }
}
