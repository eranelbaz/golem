//! The copies of a model listed by disk (`read_paths`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::{StoreError, digest, disk};

/// One copy of a model; a list of them has the primary first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadCopy {
    /// Alias in `[disks]`.
    pub alias: String,
    /// The alias's `at`.
    pub at: PathBuf,
    /// Folder holding the copy.
    pub dir: PathBuf,
    /// Share of expert bytes.
    pub ratio: u32,
}

static BYTES: Mutex<BTreeMap<String, Arc<AtomicU64>>> = Mutex::new(BTreeMap::new());

fn bytes() -> std::sync::MutexGuard<'static, BTreeMap<String, Arc<AtomicU64>>> {
    BYTES.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Expert bytes read from `alias` since the process started.
pub fn bytes_counter(alias: &str) -> Arc<AtomicU64> {
    bytes().entry(alias.to_owned()).or_default().clone()
}

/// Every alias and its byte count.
pub fn bytes_by_alias() -> Vec<(String, u64)> {
    bytes()
        .iter()
        .map(|(a, n)| (a.clone(), n.load(Ordering::Relaxed)))
        .collect()
}

/// Checks each copy is on its disk and holds the same model files as the
/// first (names, sizes and sampled hashes).
///
/// # Errors
/// [`StoreError::Invalid`] naming the alias.
pub fn check_copies(
    copies: &[ReadCopy],
    list: &dyn Fn(&Path) -> std::io::Result<Vec<String>>,
) -> Result<(), StoreError> {
    let mut names = Vec::new();
    let mut want = Vec::new();
    for (i, c) in copies.iter().enumerate() {
        let bad = |what: String| StoreError::Invalid {
            msg: format!("read_paths.{} ({}): {what}", c.alias, c.dir.display()),
        };
        // Before the mount table is read: this mounts an automounted disk.
        std::fs::read_dir(&c.dir).map_err(|e| bad(e.to_string()))?;
        let at = disk::of_at(&c.at)
            .ok_or_else(|| bad(format!("at = {} matches no disk", c.at.display())))?;
        let on_disk = |p: &Path| disk::of_path(p).as_deref() == Some(at.as_str());
        let elsewhere = || bad(format!("is not on the disk at {}", c.at.display()));
        if !on_disk(&c.dir) {
            return Err(elsewhere());
        }
        let files = list(&c.dir).map_err(|e| bad(e.to_string()))?;
        if files.is_empty() {
            return Err(bad("no model files".into()));
        }
        if i == 0 {
            names.clone_from(&files);
        } else if files != names {
            return Err(bad(
                "does not hold the same files as the primary copy".into()
            ));
        }
        for (f, file) in files.iter().enumerate() {
            let path = c.dir.join(file);
            let size = std::fs::metadata(&path)
                .map_err(|e| bad(format!("{file}: {e}")))?
                .len();
            if !on_disk(&path) {
                return Err(elsewhere());
            }
            let got = (
                size,
                digest::sampled_sha256(&path).map_err(|e| bad(e.to_string()))?,
            );
            if i == 0 {
                want.push(got);
            } else if got.0 != want[f].0 {
                return Err(bad(format!("{file}: size {} != {}", got.0, want[f].0)));
            } else if got.1 != want[f].1 {
                return Err(bad(format!(
                    "{file}: content differs from the primary copy"
                )));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(root: &Path, alias: &str, body: &[u8]) -> ReadCopy {
        let dir = root.join(alias);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.gguf"), body).unwrap();
        ReadCopy {
            alias: alias.into(),
            at: crate::disk::mount_point(&dir).unwrap(),
            dir,
            ratio: 1,
        }
    }

    fn files(dir: &Path) -> std::io::Result<Vec<String>> {
        let mut names = std::fs::read_dir(dir)?
            .map(|e| Ok(e?.file_name().to_string_lossy().into_owned()))
            .collect::<std::io::Result<Vec<_>>>()?;
        names.sort();
        Ok(names)
    }

    #[test]
    fn copies_must_hold_the_same_bytes_on_the_named_disk() {
        let r = std::env::temp_dir().join(format!("golem-copies-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&r);
        let a = copy(&r, "ssd1", &[1; 8192]);
        let same = copy(&r, "ssd2", &[1; 8192]);
        check_copies(&[a.clone(), same.clone()], &files).unwrap();
        let extra = copy(&r, "extra", &[1; 8192]);
        std::fs::write(extra.dir.join("b.gguf"), [1; 16]).unwrap();
        let empty = copy(&r, "empty", &[1; 8192]);
        std::fs::remove_file(empty.dir.join("a.gguf")).unwrap();
        // A file that links to another disk (the Hugging Face cache layout).
        let linked = copy(&r, "linked", &[1; 8192]);
        let away = PathBuf::from(format!("/dev/shm/golem-copies-{}", std::process::id()));
        std::fs::write(&away, [1; 8192]).unwrap();
        std::fs::remove_file(linked.dir.join("a.gguf")).unwrap();
        std::os::unix::fs::symlink(&away, linked.dir.join("a.gguf")).unwrap();
        for (bad, why) in [
            (extra, "same files"),
            (empty.clone(), "no model files"),
            (linked, "not on the disk"),
            (
                ReadCopy {
                    dir: r.join("absent"),
                    ..same.clone()
                },
                "No such file",
            ),
            (copy(&r, "short", &[1; 4096]), "size"),
            (copy(&r, "other", &[2; 8192]), "differs"),
            (
                ReadCopy {
                    at: "/proc".into(),
                    ..same.clone()
                },
                "not on the disk",
            ),
            (
                ReadCopy {
                    at: "/nowhere".into(),
                    ..same.clone()
                },
                "matches no disk",
            ),
        ] {
            let e = check_copies(&[a.clone(), bad.clone()], &files)
                .unwrap_err()
                .to_string();
            assert!(e.contains(&bad.alias) && e.contains(why), "{e}");
        }
        let e = check_copies(&[empty, a], &files).unwrap_err().to_string();
        assert!(e.contains("read_paths.empty"), "{e}");
        std::fs::remove_file(away).unwrap();
    }
}
