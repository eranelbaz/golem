//! Which disk a path is on, by the mount table (btrfs subvolumes have their
//! own `st_dev`, so `st_dev` cannot tell).

use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

use crate::replica::block_name_in;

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

/// The device number of the block device at `path`.
fn block_device(path: &Path) -> Option<u64> {
    use std::os::unix::fs::FileTypeExt;
    let meta = std::fs::metadata(path).ok()?;
    meta.file_type().is_block_device().then(|| meta.rdev())
}

/// The disk's name, or its device number where sysfs has none.
fn disk_name(sys: &Path, dev: u64) -> String {
    block_name_in(sys, dev).unwrap_or_else(|| dev.to_string())
}

/// `source` is the mount source's block device. A source with no node
/// (`/dev/root`) leaves `st_dev`, which has major 0 unless it is a real device.
fn identity(sys: &Path, point: &Path, source: Option<u64>, st_dev: u64) -> String {
    match source.or_else(|| (libc::major(st_dev) != 0).then_some(st_dev)) {
        Some(dev) => disk_name(sys, dev),
        None => point.display().to_string(),
    }
}

/// The mount point holding `path`.
pub fn mount_point(path: &Path) -> Option<PathBuf> {
    mount(path).map(|(point, _)| point)
}

/// The disk holding `path`; a mount without a block device is its own disk.
/// Also the drive identity reader threads group by. Load-time only.
pub fn of_path(path: &Path) -> Option<String> {
    let (point, source) = mount(path)?;
    let st_dev = std::fs::metadata(path).ok()?.dev();
    let source = block_device(Path::new(&source));
    Some(identity(Path::new("/sys"), &point, source, st_dev))
}

/// The disk an `at` value names: a mount point or a device under `/dev`.
pub fn of_at(at: &Path) -> Option<String> {
    if at.starts_with("/dev") {
        return block_device(at).map(|dev| disk_name(Path::new("/sys"), dev));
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
    fn a_block_device_source_never_names_the_mount_point() {
        let (no_sysfs, point) = (Path::new("/nonexistent"), Path::new("/mnt/m"));
        let dm = libc::makedev(253, 0);
        let anonymous = libc::makedev(0, 31);
        let number = dm.to_string();
        assert_eq!(identity(no_sysfs, point, Some(dm), anonymous), number);
        // A source with no node under `/dev` (`/dev/root`).
        assert_eq!(identity(no_sysfs, point, None, dm), number);
        assert_eq!(identity(no_sysfs, point, None, anonymous), "/mnt/m");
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
