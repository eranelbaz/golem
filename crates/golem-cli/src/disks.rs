//! `[disks]` and a model's `read_paths`.

use std::num::NonZeroU32;
use std::path::{Path, PathBuf};

use golem_store::ReadCopy;

use crate::config::{ConfigError, expand_tilde};

#[derive(serde::Deserialize)]
struct Disk {
    at: PathBuf,
    ratio: NonZeroU32,
}

fn invalid(key: String, value: &toml::Value, msg: String) -> ConfigError {
    ConfigError::Invalid {
        layer: "file",
        key,
        value: value.to_string(),
        msg,
    }
}

/// The copies `read_paths` in `file` lists, primary first.
pub fn read_copies(
    file: &toml::Table,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Vec<ReadCopy>, ConfigError> {
    let Some(paths) = file.get("read_paths") else {
        return Ok(Vec::new());
    };
    let table = paths
        .as_table()
        .ok_or_else(|| invalid("read_paths".into(), paths, "must be a table".into()))?;
    let mut copies = Vec::with_capacity(table.len());
    for (alias, dir) in table {
        let key = format!("read_paths.{alias}");
        let entry = file
            .get("disks")
            .and_then(|d| d.get(alias))
            .ok_or_else(|| {
                invalid(
                    key.clone(),
                    dir,
                    "[disks] does not define this alias".into(),
                )
            })?;
        let disk: Disk = entry.clone().try_into().map_err(|e: toml::de::Error| {
            invalid(format!("disks.{alias}"), entry, e.to_string())
        })?;
        let dir = dir
            .as_str()
            .ok_or_else(|| invalid(key, dir, "must be a folder path".into()))?;
        copies.push(ReadCopy {
            alias: alias.clone(),
            at: disk.at,
            dir: expand_tilde(dir.into(), env),
            ratio: disk.ratio.get(),
        });
    }
    copies.sort_by(|a, b| b.ratio.cmp(&a.ratio).then_with(|| a.alias.cmp(&b.alias)));
    Ok(copies)
}

/// Why `model`, named outside `[models.*]`, is not split.
pub fn unsplit(file: &toml::Table, model: &Path) -> Option<String> {
    let name = model.file_name()?;
    let (table, _) = file.get("models")?.as_table()?.iter().find(|(_, t)| {
        let Some(copies) = t.get("read_paths").and_then(toml::Value::as_table) else {
            return false;
        };
        t.get("path")
            .into_iter()
            .chain(copies.values())
            .filter_map(toml::Value::as_str)
            .any(|p| Path::new(p).file_name() == Some(name))
    })?;
    Some(format!(
        "{} is served without a split: read_paths of [models.{table}] apply only to requests naming it",
        model.display()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copies(toml: &str) -> Result<Vec<(String, u32, PathBuf)>, String> {
        let env = |k: &str| (k == "HOME").then(|| "/h".to_owned());
        read_copies(&toml::from_str(toml).unwrap(), &env)
            .map(|c| c.into_iter().map(|c| (c.alias, c.ratio, c.dir)).collect())
            .map_err(|e| e.to_string())
    }

    const DISKS: &str = "[disks]\nb = { at = \"/\", ratio = 2 }\na = { at = \"/x\", ratio = 1 }\n\
                         c = { at = \"/y\", ratio = 2 }\n";

    #[test]
    fn primary_is_the_highest_ratio_then_the_first_alias() {
        let got = copies(&format!(
            "{DISKS}[read_paths]\na = \"/a\"\nc = \"/c\"\nb = \"~/b\"\n"
        ));
        let want = [("b", 2, "/h/b"), ("c", 2, "/c"), ("a", 1, "/a")];
        assert_eq!(
            got.unwrap(),
            want.map(|(a, r, d)| (a.to_owned(), r, d.into()))
        );
        assert_eq!(copies(DISKS).unwrap(), []);
    }

    #[test]
    fn bad_entries_are_named() {
        let e = copies(&format!("{DISKS}[read_paths]\nzz = \"/z\"\n")).unwrap_err();
        assert!(e.contains("read_paths.zz"), "{e}");
        for ratio in ["0", "1.5", "-1"] {
            let toml = format!(
                "[disks]\na = {{ at = \"/\", ratio = {ratio} }}\n[read_paths]\na = \"/a\"\n"
            );
            assert!(copies(&toml).unwrap_err().contains("disks.a"));
        }
    }

    #[test]
    fn a_model_named_outside_its_table_is_reported_unsplit() {
        let file =
            toml::from_str("[models.g]\npath = \"g.gguf\"\nread_paths.a = \"/a\"\n").unwrap();
        let why = unsplit(&file, std::path::Path::new("/x/g.gguf")).unwrap();
        assert!(why.contains("models.g"), "{why}");
        assert_eq!(unsplit(&file, std::path::Path::new("/x/h.gguf")), None);
    }
}
