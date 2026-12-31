//! Shared helpers for xtask integration tests.

pub fn temp_dir(tag: &str) -> tempfile::TempDir {
    tempfile::Builder::new().prefix(tag).tempdir().unwrap()
}

/// llama.cpp commit from engine/llama-cpp.lock — the single pin source of truth.
pub fn pinned_commit() -> String {
    let lock = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../engine/llama-cpp.lock");
    let text =
        std::fs::read_to_string(&lock).unwrap_or_else(|e| panic!("read {}: {e}", lock.display()));
    text.lines()
        .find_map(|l| l.trim_start().strip_prefix("commit = "))
        .map(str::trim)
        .unwrap_or_else(|| panic!("no `commit = ` line in {}", lock.display()))
        .to_owned()
}
