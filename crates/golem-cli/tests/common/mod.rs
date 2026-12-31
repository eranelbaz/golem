//! Resolves the shared tiny-moe fixture via `xtask::tiny_moe::cached_fixture`,
//! and spawns `golem` against a private registry.
#![allow(dead_code)]

use std::path::PathBuf;

pub fn tiny_moe_path() -> PathBuf {
    xtask::tiny_moe::cached_fixture()
}

/// Removed with everything in it when dropped.
pub struct Rt(tempfile::TempDir);

impl std::ops::Deref for Rt {
    type Target = std::path::Path;
    fn deref(&self) -> &Self::Target {
        self.0.path()
    }
}

impl AsRef<std::path::Path> for Rt {
    fn as_ref(&self) -> &std::path::Path {
        self.0.path()
    }
}

impl Drop for Rt {
    fn drop(&mut self) {
        // `serve --detach` registers under `state/` when user linger is off.
        for dir in ["run/golem/instances", "state/golem/instances"] {
            for f in std::fs::read_dir(self.0.path().join(dir))
                .into_iter()
                .flatten()
                .flatten()
            {
                let entry = std::fs::read(f.path())
                    .ok()
                    .and_then(|b| serde_json::from_slice::<golem_registry::Instance>(&b).ok());
                if let Some(i) = entry.filter(|i| i.pid != std::process::id()) {
                    let _ = golem_registry::signal(&i, libc::SIGKILL);
                }
            }
        }
    }
}

/// Fresh dir for `XDG_RUNTIME_DIR`, `XDG_STATE_HOME`, `XDG_CONFIG_HOME` and
/// `GOLEM_DATA_DIR`, so no test reads or writes the user's real registry or
/// `golem.toml`.
pub fn tempdir_env() -> Rt {
    let d = tempfile::Builder::new()
        .prefix("golem-cli-")
        .tempdir()
        .unwrap();
    for sub in ["run", "state", "data"] {
        std::fs::create_dir_all(d.path().join(sub)).unwrap();
    }
    Rt(d)
}

/// `golem` with `rt`'s private XDG/data dirs.
pub fn golem_cmd(rt: &std::path::Path) -> std::process::Command {
    let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_golem"));
    c.env("XDG_RUNTIME_DIR", rt.join("run"))
        .env("XDG_STATE_HOME", rt.join("state"))
        .env("XDG_CONFIG_HOME", rt.join("config"))
        .env_remove("GOLEM_CONFIG_DIR")
        .env_remove("GOLEM_MODEL")
        // Isolation is total: a shell GOLEM_HOST (e.g. a URL, not an IP) must
        // not leak into a spawned golem and break its IpAddr parse.
        .env("GOLEM_HOST", "127.0.0.1")
        .env("GOLEM_DATA_DIR", rt.join("data"));
    c
}

/// `golem` in a fresh private environment, to be held until the child has
/// been waited on.
pub fn golem_isolated() -> (Rt, std::process::Command) {
    let rt = tempdir_env();
    let c = golem_cmd(&rt);
    (rt, c)
}
