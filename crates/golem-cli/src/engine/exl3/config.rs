//! The settings the EXL3 engine takes, and the ones it refuses.

use std::error::Error;
use std::path::{Path, PathBuf};

use golem_engine::config::EngineConfig;
use golem_plan::KvCacheType;

use super::Exl3Engine;
use crate::config::{ConfigError, Layers};
use crate::engine::Engine as _;
use crate::run::EngineArgs;

/// The settings of `engine` and `l` the EXL3 engine cannot honour, as
/// `key = value`. A value that asks for what the engine does anyway is fine.
/// Every field is named, so a new setting does not compile until it is sorted.
pub(super) fn refused(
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
        full_verify: _,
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
pub(super) fn engine_config(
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
    if !Exl3Engine.detects(path) {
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
    c.vram_reserve_bytes.get_or_insert_with(|| {
        golem_plan::default_vram_reserve(super::card_bytes().unwrap_or(24 << 30))
    });
    if c.manifest_path.is_none() {
        c.manifest_path = Some(path.join("manifest.json")).filter(|m| m.is_file());
    }
    let saved = c.snapshot_ram_bytes;
    Ok((c, saved))
}

/// The path under `key` in the `[models.*]` entry whose `path` (under any
/// `read_paths` root) is this folder.
fn table_path(base: &Layers<'_>, path: &Path, key: &str) -> Option<PathBuf> {
    let full = |p: &Path| p.canonicalize().unwrap_or_else(|_| p.to_owned());
    let at = |v: &toml::Value, key: &str| {
        v.get(key)
            .and_then(toml::Value::as_str)
            .map(|p| crate::config::expand_tilde(p.into(), base.env))
    };
    let folders = |m: &toml::Value| -> Vec<PathBuf> {
        let Some(path) = at(m, "path") else {
            return Vec::new();
        };
        match m.get("read_paths").and_then(toml::Value::as_table) {
            // `serve` reads the copies, not the manifest's replicas.
            Some(_) if key == "manifest" => Vec::new(),
            Some(roots) => roots
                .values()
                .filter_map(toml::Value::as_str)
                .map(|r| crate::config::expand_tilde(r.into(), base.env).join(&path))
                .collect(),
            None => vec![path],
        }
    };
    base.file
        .get("models")
        .and_then(toml::Value::as_table)
        .into_iter()
        .flat_map(|m| m.values())
        .filter(|m| folders(m).iter().any(|p| full(p) == full(path)))
        .find_map(|m| at(m, key))
}

/// [`engine_config`] for a command that is not `serve`: refuses what the
/// engine cannot honour. `base` still holds the `[models.*]` tables.
pub(super) fn command_config(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::tests::mode;
    use crate::serve::{Plan, ServeArgs};

    fn resolve<'a>(args: &ServeArgs, base: &Layers<'a>) -> Result<Plan<'a>, Box<dyn Error>> {
        crate::serve::resolve(args, base, mode("exl3"))
    }

    fn parse(args: &[&str]) -> ServeArgs {
        #[derive(clap::Parser)]
        struct P {
            #[command(flatten)]
            a: ServeArgs,
        }
        <P as clap::Parser>::parse_from(args).a
    }

    /// Layers whose folders are removed with them.
    struct Home(Layers<'static>, #[allow(dead_code)] tempfile::TempDir);

    impl std::ops::Deref for Home {
        type Target = Layers<'static>;
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }

    /// Two EXL3 folders, `a` and `b`, and `golem.toml` text naming them `{0}`.
    fn layers(test: &str, toml: &str) -> Home {
        let tmp = tempfile::Builder::new().prefix(test).tempdir().unwrap();
        let d = tmp.path();
        for n in ["a", "b"] {
            std::fs::create_dir_all(d.join(n)).unwrap();
            std::fs::write(
                d.join(n).join("quantization_config.json"),
                r#"{"quant_method": "exl3"}"#,
            )
            .unwrap();
        }
        let layers = Layers {
            file: toml::from_str(&toml.replace("{0}", d.to_str().unwrap())).unwrap(),
            ..Layers::none()
        };
        Home(layers, tmp)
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
    fn a_copy_on_the_command_line_takes_its_tables_engram_folder_only() {
        let base = layers(
            "engram-split",
            "[models.a]\npath = \"a\"\nread_paths.d = \"{0}\"\nengram_dir = \"{0}/engram\"\n\
             manifest = \"{0}/m.json\"\n",
        );
        let root = PathBuf::from(
            base.file["models"]["a"]["read_paths"]["d"]
                .as_str()
                .unwrap(),
        );
        let engine = parse(&["serve"]).engine;
        let (c, _) =
            command_config("a", &root.join("a"), &engine, &Layers::none(), &base, 1).unwrap();
        assert_eq!(c.engram_dir, Some(root.join("engram")));
        assert_eq!(c.manifest_path, None);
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
                    prefetch = \"read\"\nvictim_ring_slots = 0\nfull_verify = true\n";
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
}
