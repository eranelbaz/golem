//! Folders of EXL3 files, run by the ExLlamaV3 fork on Python inside this
//! process.

use std::error::Error;
use std::fs::Metadata;
use std::path::{Path, PathBuf};

use golem_engine::config::EngineConfig;
use golem_plan::Machine;
use golem_server::{WorkerHandle, spawn_exl3_worker};

use super::{Engine, Spawn};
use crate::config::{ConfigError, Layers};
use crate::serve::ServeArgs;
use python::{Python, start};

mod chat;
mod config;
mod optimize;
mod plan;
mod python;
mod run;

/// RAM of the process besides the expert pool and saved state (`HOST` in
/// `engine/golem_exl3.py`).
const HOST_RAM: u64 = 4 << 30;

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

fn safetensors(dir: &Path) -> impl Iterator<Item = (PathBuf, Metadata)> {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "safetensors"))
        .filter_map(|e| Some((e.path(), std::fs::metadata(e.path()).ok()?)))
}

fn weights(dir: &Path) -> impl Iterator<Item = Metadata> {
    safetensors(dir).map(|(_, m)| m)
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
pub struct Exl3Engine;

impl Engine for Exl3Engine {
    fn name(&self) -> &'static str {
        "exl3"
    }

    fn model(&self) -> &'static str {
        "an EXL3 model"
    }

    fn folder_models(&self) -> bool {
        true
    }

    fn detects(&self, path: &Path) -> bool {
        /// The file has tens of MB of tensor names besides.
        #[derive(serde::Deserialize)]
        struct Quantization {
            quant_method: String,
        }
        std::fs::read(path.join("quantization_config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice::<Quantization>(&b).ok())
            .is_some_and(|c| c.quant_method == "exl3")
    }

    fn weight_files(&self, path: &Path) -> Result<Vec<PathBuf>, Box<dyn Error>> {
        let mut files: Vec<_> = safetensors(path).map(|(p, _)| p).collect();
        files.sort();
        Ok(files)
    }

    /// llama.cpp renders the prompts, so its pin counts too.
    fn pin(&self) -> String {
        const LOCK: &str = include_str!("../../../../../engine/exllamav3.lock");
        let llama = super::gguf::GgufEngine.pin();
        format!("{llama} exl3={}", crate::profile::content_sha(LOCK))
    }

    fn prepare(&self) -> Result<(), Box<dyn Error>> {
        python::relaunch()
    }

    /// They can hang while Python runs.
    fn skips_exit_handlers(&self) -> bool {
        python::relaunched()
    }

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
        config::refused(engine, *snapshot_idle_release_min, l)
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
        config::engine_config(name, path, &args.engine, l, parallel)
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

    fn run(
        &self,
        args: &crate::run::RunArgs,
        model: &Path,
        l: Layers<'_>,
    ) -> Result<(), Box<dyn Error>> {
        run::run(args, model, l)
    }

    fn plan(
        &self,
        args: &crate::plan::PlanArgs,
        base: &Layers<'_>,
        start: crate::serve::StartModel<'_>,
    ) -> Result<i32, Box<dyn Error>> {
        plan::plan(args, base, start)
    }

    fn sweep(
        &self,
        args: &crate::optimize::OptimizeArgs,
        path: &Path,
        l: &Layers<'_>,
    ) -> Result<crate::optimize::Sweep, Box<dyn Error>> {
        optimize::sweep(args, path, l)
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
        optimize::measure(args, k, l, path, parent)
    }

    #[cfg(test)]
    fn sample(&self) -> PathBuf {
        let d = std::env::temp_dir().join(format!("golem-exl3-{}-sample", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for (name, text) in [
            ("quantization_config.json", r#"{"quant_method": "exl3"}"#),
            ("model-00001-of-00002.safetensors", "a"),
            ("model-00002-of-00002.safetensors", "b"),
        ] {
            std::fs::write(d.join(name), text).unwrap();
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(Exl3Engine.stamp(&d).unwrap(), (200, 70));
        std::fs::create_dir_all(d.join("sub")).unwrap();
        let name = d.file_name().unwrap().to_str().unwrap();
        assert_eq!(Exl3Engine.default_name(&d).unwrap(), name);
        assert_eq!(Exl3Engine.default_name(&d.join("sub/..")).unwrap(), name);
        assert!(Exl3Engine.default_name(Path::new("/")).is_err());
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
