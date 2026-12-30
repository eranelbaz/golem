//! Python inside this process: where it is, starting it and leaving it.

use std::error::Error;
use std::ffi::{CString, OsString};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::thread::JoinHandle;

/// Set in the relaunched process.
const RELAUNCHED: &str = "GOLEM_EXL3_RELAUNCHED";

/// The checkout this binary was built in: the fork and the engine loop.
const REPO: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");

const ROCM_DIRS: [&str; 4] = [
    "_rocm_sdk_core/lib",
    "_rocm_sdk_libraries/lib",
    "_rocm_sdk_core/lib/rocm_sysdeps/lib",
    "_rocm_sdk_core/lib/llvm/lib",
];

/// The Python packages `scripts/setup-exl3.sh` installed.
pub(super) struct Python {
    packages: PathBuf,
}

impl Python {
    pub(super) fn find() -> Result<Self, String> {
        let env = crate::serve::data_root()
            .ok_or("no data folder: set GOLEM_DATA_DIR or HOME")?
            .join("exl3-env");
        let packages = env.join("lib/python3.14/site-packages");
        if !packages.join("torch").is_dir() {
            return Err(format!(
                "exl3 mode needs PyTorch in {}: run scripts/setup-exl3.sh",
                env.display()
            ));
        }
        Ok(Self { packages })
    }

    fn library_path(&self, old: Option<OsString>) -> Result<OsString, std::env::JoinPathsError> {
        // An empty entry would mean the current folder.
        let old: Vec<PathBuf> = old
            .iter()
            .flat_map(std::env::split_paths)
            .filter(|p| !p.as_os_str().is_empty())
            .collect();
        std::env::join_paths(
            ROCM_DIRS
                .map(|d| self.packages.join(d))
                .into_iter()
                .chain(old),
        )
    }

    pub(super) fn script(&self, fd: i32) -> String {
        // A JSON string is a valid Python string literal.
        let quote = |s: &str| serde_json::Value::from(s).to_string();
        // First on the path, or the system's own packages would win.
        format!(
            "import site, sys\npackages = {}\nsite.addsitedir(packages)\n\
             sys.path[:0] = [{}, {}, packages]\n\
             import golem_exl3\ngolem_exl3.main({fd})\n",
            quote(&self.packages.to_string_lossy()),
            quote(&format!("{REPO}/vendor/exllamav3")),
            quote(&format!("{REPO}/engine")),
        )
    }
}

/// Runs `script` (given its end of the socket) on its own thread. The other
/// end reads end-of-file once Python is done, however it ended.
pub(super) fn start(
    script: impl FnOnce(i32) -> String,
) -> Result<(UnixStream, JoinHandle<()>), Box<dyn Error>> {
    let (ours, theirs) = UnixStream::pair()?;
    let script = CString::new(script(theirs.as_raw_fd()))?;
    let thread = std::thread::Builder::new()
        .name("golem-python".into())
        // Twice the main thread's usual size: PyTorch and Triton recurse deeply.
        .stack_size(16 << 20)
        .spawn(move || {
            if let Err(e) = crate::sys::run_python(&script) {
                tracing::error!("{e}");
            }
            drop(theirs);
        })?;
    Ok((ours, thread))
}

/// Replaces this process with itself on the ROCm libraries PyTorch ships:
/// this binary has loaded the system's by now, and PyTorch does not load next
/// to them. Call before any thread or fork.
pub(super) fn relaunch() -> Result<(), Box<dyn Error>> {
    if relaunched() {
        return Ok(());
    }
    let path = Python::find()?.library_path(std::env::var_os("LD_LIBRARY_PATH"))?;
    Err(std::process::Command::new(std::env::current_exe()?)
        .args(std::env::args_os().skip(1))
        .env("LD_LIBRARY_PATH", path)
        // A wrong one makes Python end the process without an error envelope.
        .env_remove("PYTHONHOME")
        .env(RELAUNCHED, "1")
        .exec()
        .into())
}

pub(super) fn relaunched() -> bool {
    std::env::var_os(RELAUNCHED).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    #[test]
    fn the_script_quotes_its_paths() {
        let p = Python {
            packages: "/data/it's \"here\"".into(),
        };
        let s = p.script(7);
        assert!(s.contains(r#"packages = "/data/it's \"here\"""#), "{s}");
        assert!(s.contains("golem_exl3.main(7)"), "{s}");
    }

    #[test]
    fn rocm_folders_come_before_the_callers_library_path() {
        let p = Python {
            packages: "/p".into(),
        };
        let path = |old: Option<&str>| {
            let path = p.library_path(old.map(Into::into)).unwrap();
            path.into_string().unwrap()
        };
        let own = path(None);
        assert!(
            own.starts_with("/p/_rocm_sdk_core/lib:/p/_rocm_sdk_libraries/lib:"),
            "{own}"
        );
        assert_eq!(path(Some("/old")), format!("{own}:/old"));
        assert_eq!(path(Some("")), own);
    }

    /// Needs libpython3.14. The interpreter starts once per process, so it runs
    /// in its own: plain `cargo test` shares one between tests.
    #[test]
    fn python_runs_once_and_lets_the_process_exit() {
        const ALONE: &str = "GOLEM_TEST_ALONE";
        if std::env::var_os(ALONE).is_none() {
            let name = "engine::exl3::python::tests::python_runs_once_and_lets_the_process_exit";
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", name])
                .env(ALONE, "1")
                .output()
                .unwrap();
            let report = String::from_utf8_lossy(&out.stdout);
            // A name that matches no test also exits with success.
            assert!(
                out.status.success() && report.contains("1 passed"),
                "{report}{}",
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }
        let (mut ours, thread) = start(|fd| {
            format!(
                "import _ctypes, os, socket\ns = socket.socket(fileno = os.dup({fd}))\n\
                 s.sendall(s.recv(9).upper())\ns.close()\n"
            )
        })
        .unwrap();
        ours.write_all(b"from rust").unwrap();
        let mut reply = String::new();
        ours.read_to_string(&mut reply).unwrap();
        assert_eq!(reply, "FROM RUST");
        thread.join().unwrap();
        assert!(crate::sys::run_python(c"pass").is_err());
    }

    #[test]
    fn a_script_that_fails_closes_the_socket() {
        let (mut ours, thread) =
            start(|fd| format!("import os\nos.write({fd}, b'x')\n1 / 0\n")).unwrap();
        let mut sent = String::new();
        ours.read_to_string(&mut sent).unwrap();
        assert_eq!(sent, "x", "the script ran");
        thread.join().unwrap();
    }
}
