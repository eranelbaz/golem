//! `mode` in `golem.toml`: which engine this process runs, and what `serve`
//! needs from the kind of model that engine takes.

use std::error::Error;
use std::path::Path;
use std::time::Duration;

use golem_engine::config::EngineConfig;
use golem_plan::Machine;
use golem_server::{TurnSinks, WorkerHandle};

use crate::config::{ConfigError, Layers};
use crate::optimize::{Measured, OptimizeArgs, Sweep};
use crate::plan::PlanArgs;
use crate::profile::Knobs;
use crate::serve::ServeArgs;

/// The models to serve and how, for [`ModelFiles::spawn`].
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

/// One kind of model on disk. No method has a default body: a kind that
/// lacks a feature says so in its own code, or it does not compile.
pub trait ModelFiles {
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

    /// `golem plan`; returns the exit code (0 fits, 2 infeasible). `base`
    /// still holds the `[models.*]` tables.
    fn plan(&self, args: &PlanArgs, base: &Layers<'_>) -> Result<i32, Box<dyn Error>>;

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

impl std::str::FromStr for Mode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "gguf" => Ok(Self::Gguf),
            "exl3" => Ok(Self::Exl3),
            _ => Err("expected \"gguf\" or \"exl3\"".into()),
        }
    }
}

impl std::fmt::Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Gguf => "gguf",
            Self::Exl3 => "exl3",
        })
    }
}

impl Mode {
    /// The mode that runs the model at `path`.
    pub fn of(path: &Path) -> Self {
        /// The file has tens of MB of tensor names besides.
        #[derive(serde::Deserialize)]
        struct Quantization {
            quant_method: String,
        }
        let exl3 = std::fs::read(path.join("quantization_config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Quantization>(&b).ok())
            .is_some_and(|c| c.quant_method == "exl3");
        if exl3 { Self::Exl3 } else { Self::Gguf }
    }

    /// `mode` from the top level of `golem.toml`.
    pub fn resolve(layers: &Layers<'_>) -> Result<Self, ConfigError> {
        layers.get(None, "mode", Self::Gguf)
    }

    /// The kind of model this mode runs, for messages.
    pub fn model(self) -> &'static str {
        match self {
            Self::Gguf => "a GGUF model",
            Self::Exl3 => "an EXL3 model",
        }
    }

    /// The kind of model this mode runs.
    pub fn files(self) -> &'static dyn ModelFiles {
        match self {
            Self::Gguf => &crate::serve::Gguf,
            Self::Exl3 => &crate::exl3::Exl3,
        }
    }
}

/// What the model at `path` is when `mode` cannot run it. `None` for a folder
/// that is missing or of no known kind: `serve` refuses it by name.
pub fn wrong_kind(path: &Path, mode: Mode) -> Option<&'static str> {
    let kind = Mode::of(path);
    let missing = !path.exists() && path.extension().is_none_or(|e| e != "gguf");
    if kind == mode || missing || (kind == Mode::Gguf && path.is_dir()) {
        return None;
    }
    Some(kind.model())
}

/// Refuses an EXL3 folder for a command that knows only GGUF.
pub fn gguf_only(command: &str, path: &Path) -> Result<(), String> {
    match wrong_kind(path, Mode::Gguf) {
        Some(kind) => {
            // `run` has no exl3 mode to set.
            let hint = if command == "run" {
                ""
            } else {
                "; set mode = \"exl3\" in golem.toml"
            };
            Err(format!(
                "{} is {kind}; golem {command} supports GGUF models only{hint}",
                path.display()
            ))
        }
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
        tracing::warn!("{}", warning(name, kind, mode));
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
        assert_eq!(Mode::of(&exl3), Mode::Exl3);
        assert_eq!(Mode::of(&awq), Mode::Gguf);
        assert_eq!(Mode::of(&folder("c", None)), Mode::Gguf);
        assert_eq!(Mode::of(Path::new("/nonexistent/m.gguf")), Mode::Gguf);
        assert_eq!(wrong_kind(&exl3, Mode::Gguf), Some("an EXL3 model"));
        let gguf = Path::new("/nonexistent/m.gguf");
        assert_eq!(wrong_kind(gguf, Mode::Exl3), Some("a GGUF model"));
        assert_eq!(wrong_kind(&awq, Mode::Exl3), None, "refused, not skipped");
        assert!(gguf_only("run", gguf).is_ok());
        let e = gguf_only("plan", &exl3).unwrap_err();
        assert!(
            e.ends_with("golem plan supports GGUF models only; set mode = \"exl3\" in golem.toml"),
            "{e}"
        );
        let e = gguf_only("run", &exl3).unwrap_err();
        assert!(e.ends_with("golem run supports GGUF models only"), "{e}");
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
        assert!(mode("mode = \"both\"").is_err());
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
