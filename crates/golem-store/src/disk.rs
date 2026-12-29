//! Which disk a path is on, by the mount table (btrfs subvolumes have their
//! own `st_dev`, so `st_dev` cannot tell).

use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

fn mount_of(info: &str, path: &Path) -> Option<(PathBuf, String)> {
    info.lines()
        .filter_map(|line| {
            let (left, right) = line.split_once(" - ")?;
            let unescape = |s: &str| s.replace("\\040", " ").replace("\\134", "\\");
            let point = PathBuf::from(unescape(left.split(' ').nth(4)?));
            let source = unescape(right.split(' ').nth(1)?);
            path.starts_with(&point).then_some((point, source))
        })
        .max_by_key(|(point, _)| point.as_os_str().len())
}

/// The mount holding `path`, symlinks followed.
fn mount(path: &Path) -> Option<(PathBuf, String)> {
    let info = std::fs::read_to_string("/proc/self/mountinfo").ok()?;
    mount_of(&info, &path.canonicalize().ok()?)
}

fn block_device(path: &Path) -> Option<String> {
    use std::os::unix::fs::FileTypeExt;
    let meta = std::fs::metadata(path).ok()?;
    meta.file_type()
        .is_block_device()
        .then(|| crate::replica::block_name(meta.rdev()))?
}

/// The mount point holding `path`.
pub fn mount_point(path: &Path) -> Option<PathBuf> {
    mount(path).map(|(point, _)| point)
}

/// The disk holding `path`; a mount without a block device is its own disk.
pub fn of_path(path: &Path) -> Option<String> {
    let (point, source) = mount(path)?;
    block_device(Path::new(&source)).or_else(|| Some(point.display().to_string()))
}

/// The disk an `at` value names: a mount point or a device under `/dev`.
pub fn of_at(at: &Path) -> Option<String> {
    if at.starts_with("/dev") {
        return block_device(at);
    }
    (mount_point(at)? == at.canonicalize().ok()?).then(|| of_path(at))?
}

#[cfg(test)]
mod tests {
    use super::*;

    const INFO: &str = "34 2 0:31 /@ / rw shared:1 - btrfs /dev/nvme0n1p2 rw\n\
        65 34 0:31 /@home /home rw shared:133 - btrfs /dev/nvme0n1p2 rw\n\
        476 34 259:1 / /mnt/my\\040ssd rw - xfs /dev/nvme1n1p1 rw\n";

    #[test]
    fn the_longest_mount_point_wins_and_subvolumes_share_a_source() {
        let source = |p: &str| mount_of(INFO, Path::new(p)).unwrap().1;
        assert_eq!(source("/opt/m"), "/dev/nvme0n1p2");
        assert_eq!(source("/home/u/models"), "/dev/nvme0n1p2");
        assert_eq!(source("/mnt/my ssd/m"), "/dev/nvme1n1p1");
        assert_eq!(source("/homer"), "/dev/nvme0n1p2");
    }

    #[test]
    fn a_folder_is_on_its_own_mount_point_and_not_on_another() {
        let dir = std::env::temp_dir();
        let at = mount_point(&dir).unwrap();
        assert_eq!(of_at(&at), of_path(&dir));
        assert_ne!(of_at(Path::new("/proc")), of_path(&dir));
        assert_eq!(of_at(&dir.join("not-a-mount")), None);
    }
}
