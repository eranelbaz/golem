//! Instance lifecycle on tiny-moe: `serve --detach` → `list` → `stop`,
//! `run` attach / `--keep`, and a detached load failure.
mod common;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Output, Stdio};

fn golem(rt: &Path, args: &[&str]) -> Output {
    common::golem_cmd(rt).args(args).output().unwrap()
}

fn tiny_moe() -> String {
    common::tiny_moe_path().to_string_lossy().into_owned()
}

fn ids(rt: &Path) -> Vec<String> {
    let out = golem(rt, &["list"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .skip(1)
        .filter(|l| !l.contains("unregistered"))
        .filter_map(|l| l.split_whitespace().next().map(str::to_owned))
        .collect()
}

#[test]
fn detach_list_stop_round_trip() {
    let rt = common::tempdir_env();
    let m = tiny_moe();
    let out = golem(
        &rt,
        &["serve", &m, "--detach", "--port", "0", "--allow-overcommit"],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let id = String::from_utf8(out.stdout)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .to_owned();
    let list = golem(&rt, &["list"]);
    assert!(String::from_utf8_lossy(&list.stdout).contains(&id));
    let sock = ["run/golem/instances", "state/golem/instances"]
        .iter()
        .map(|d| rt.join(d).join(format!("{id}.sock")))
        .find(|p| p.exists())
        .expect("control socket");
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600);
    let st = golem(&rt, &["stop", &id]);
    assert!(
        st.status.success(),
        "{}",
        String::from_utf8_lossy(&st.stderr)
    );
    assert!(!String::from_utf8_lossy(&golem(&rt, &["list"]).stdout).contains(&id));
    let e = golem(&rt, &["stop", &id]);
    assert!(!e.status.success());
    assert!(String::from_utf8_lossy(&e.stderr).contains("golem_instance_not_found"));
}

#[test]
fn run_attaches_to_compatible_instance_and_keep_leaves_server() {
    let rt = common::tempdir_env();
    let m = tiny_moe();
    let out = golem(
        &rt,
        &[
            "serve",
            &m,
            "--detach",
            "--ctx",
            "4096",
            "--allow-overcommit",
        ],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let id = String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()
        .unwrap()
        .to_owned();

    // Smaller ctx fits inside the running instance → attach, no new entry.
    let mut child = common::golem_cmd(&rt)
        .args([
            "run",
            &m,
            "--ctx",
            "2048",
            "--n-predict",
            "4",
            "--allow-overcommit",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"hi\n/exit\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert!(err.contains(&format!("attached to instance {id}")), "{err}");
    assert!(!out.stdout.is_empty(), "no reply: {err}");
    assert_eq!(ids(&rt), std::slice::from_ref(&id));
    assert!(golem(&rt, &["stop", &id]).status.success());

    // Nothing running: --keep starts a detached server that outlives run.
    let out = golem(
        &rt,
        &[
            "run",
            &m,
            "--keep",
            "--prompt",
            "hi",
            "--n-predict",
            "2",
            "--allow-overcommit",
        ],
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert!(
        err.contains("attached to instance") || err.contains("started instance"),
        "{err}"
    );
    let left = ids(&rt);
    assert_eq!(left.len(), 1, "{left:?}");
    assert!(golem(&rt, &["stop", &left[0]]).status.success());
    assert!(ids(&rt).is_empty());
}

/// A keyed instance: `run` resolves `GOLEM_API_KEY` like `serve` and sends
/// it as a bearer token, so the attach succeeds instead of a 401.
#[test]
fn run_attaches_to_keyed_instance() {
    let rt = common::tempdir_env();
    let m = tiny_moe();
    let out = common::golem_cmd(&rt)
        .env("GOLEM_API_KEY", "k3y")
        .args(["serve", &m, "--detach", "--allow-overcommit"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let id = String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .next()
        .unwrap()
        .to_owned();
    let out = common::golem_cmd(&rt)
        .env("GOLEM_API_KEY", "k3y")
        .args([
            "run",
            &m,
            "--prompt",
            "hi",
            "--n-predict",
            "2",
            "--allow-overcommit",
        ])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    let unkeyed = golem(
        &rt,
        &[
            "run",
            &m,
            "--prompt",
            "hi",
            "--n-predict",
            "2",
            "--allow-overcommit",
        ],
    );
    assert!(golem(&rt, &["stop", &id]).status.success());
    assert!(out.status.success(), "{err}");
    assert!(err.contains(&format!("attached to instance {id}")), "{err}");
    assert!(!out.stdout.is_empty(), "no reply: {err}");
    let e2 = String::from_utf8_lossy(&unkeyed.stderr);
    assert!(!unkeyed.status.success(), "{e2}");
    assert!(
        e2.contains(&format!("instance {id} requires an API key")) && e2.contains("GOLEM_API_KEY"),
        "{e2}"
    );
}

#[test]
fn detach_reports_child_load_failure() {
    let rt = common::tempdir_env();
    let out = golem(&rt, &["serve", "/nonexistent.gguf", "--detach"]);
    assert!(!out.status.success()); // returns, does not hang
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        err.contains("error") && err.contains("/nonexistent.gguf"),
        "{err}"
    );
    assert!(ids(&rt).is_empty());
}

/// A home in `exl3` mode with a model folder `model`; `torch_init` is the code
/// of a fake PyTorch.
fn exl3_env(torch_init: Option<&str>) -> PathBuf {
    let rt = common::tempdir_env();
    let model = rt.join("model");
    std::fs::create_dir_all(&model).unwrap();
    std::fs::write(
        model.join("quantization_config.json"),
        r#"{"quant_method": "exl3"}"#,
    )
    .unwrap();
    let config = rt.join("config/golem");
    std::fs::create_dir_all(&config).unwrap();
    std::fs::write(config.join("golem.toml"), "mode = \"exl3\"\n").unwrap();
    if let Some(code) = torch_init {
        fake_torch(&rt, code);
    }
    rt
}

fn fake_torch(rt: &Path, code: &str) {
    let torch = rt.join("data/exl3-env/lib/python3.14/site-packages/torch");
    std::fs::create_dir_all(&torch).unwrap();
    std::fs::write(torch.join("__init__.py"), code).unwrap();
}

/// `exl3` mode without its Python packages, then with ones that do not work:
/// the second gets past the relaunch and into the engine's start.
#[test]
fn exl3_mode_reports_a_broken_installation() {
    let rt = exl3_env(None);
    let model = rt.join("model");
    let fails = |command: &str, args: &[&str], why: &str| {
        let out = golem(&rt, &[&[command, model.to_str().unwrap()], args].concat());
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{err}");
        assert!(err.contains(why), "{err}");
        assert!(ids(&rt).is_empty());
    };
    fails("serve", &[], "scripts/setup-exl3.sh");
    fails("run", &[], "scripts/setup-exl3.sh");
    fake_torch(&rt, "raise ImportError('broken')\n");
    let broken = "the engine did not start";
    fails("serve", &["--allow-overcommit"], broken);
    fails("serve", &["--allow-overcommit", "--detach"], broken);
    fails("run", &["--allow-overcommit", "--prompt", "hi"], broken);
    fails("run", &["--allow-overcommit", "--keep"], broken);
    // Refused before Python starts, or it would fail as above.
    fails(
        "run",
        &["--nll-tokens", "f", "--nll-out", "g"],
        "--nll-tokens, --nll-out: not available",
    );
    fails(
        "run",
        &["--parity-dump", "f"],
        "--parity-dump requires --prompt",
    );
}

/// Without the relaunch PyTorch would load next to the system's ROCm.
#[test]
fn the_engine_runs_on_pytorchs_rocm_libraries() {
    let rt = exl3_env(Some(
        "import os\nraise ImportError(f\"path={os.environ['LD_LIBRARY_PATH']} \"\n    \
         f\"relaunched={os.environ['GOLEM_EXL3_RELAUNCHED']}\")\n",
    ));
    let old = format!(
        "{}:/old",
        std::env::var("LD_LIBRARY_PATH").unwrap_or_default()
    );
    let first = rt.join("data/exl3-env/lib/python3.14/site-packages/_rocm_sdk_core/lib");
    let model = rt.join("model");
    let model = model.to_str().unwrap();
    for args in [
        &["plan", model][..],
        &["serve", model, "--allow-overcommit"],
        &["run", model, "--allow-overcommit", "--prompt", "hi"],
    ] {
        let out = common::golem_cmd(&rt)
            .args(args)
            .env("LD_LIBRARY_PATH", &old)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{err}");
        assert!(err.contains(&format!("path={}:", first.display())), "{err}");
        assert!(err.contains(":/old relaunched=1"), "{err}");
    }
}

/// `golem plan` in exl3 mode with `args`, and the message the engine got. The
/// checkout's `golem_exl3` answers the socket; `plan` is the body of a fake
/// `Engine.plan(message)`.
fn exl3_plan(rt: &Path, plan: &str, args: &[&str]) -> (Output, serde_json::Value) {
    fake_torch(
        rt,
        "class cuda:\n    empty_cache = is_initialized = staticmethod(lambda: False)\n",
    );
    let packages = rt.join("data/exl3-env/lib/python3.14/site-packages");
    // The checkout's folders come first on the path. Python runs a `.pth` file
    // of the packages before that, so its finder decides what `exllamav3` is.
    std::fs::write(packages.join("fake.pth"), "import fake_finder\n").unwrap();
    std::fs::write(
        packages.join("fake_finder.py"),
        "import importlib.util, os, sys\n\
         class Finder:\n    \
             @staticmethod\n    \
             def find_spec(name, path = None, target = None):\n        \
                 if name == 'exllamav3':\n            \
                     return importlib.util.spec_from_file_location(\n                \
                         name, os.path.join(os.path.dirname(__file__), 'fake_exllamav3.py'))\n\
         sys.meta_path.insert(0, Finder)\n",
    )
    .unwrap();
    let seen = rt.join("seen.json");
    std::fs::write(
        packages.join("fake_exllamav3.py"),
        format!(
            "import golem_exl3, json\n\
             def plan(self, **message):\n    \
                 with open({seen:?}, 'w') as f:\n        \
                     json.dump(message, f)\n    \
                 {plan}\n\
             golem_exl3.Engine.plan = plan\n"
        ),
    )
    .unwrap();
    let model = rt.join("model");
    let out = golem(rt, &[&["plan", model.to_str().unwrap()], args].concat());
    let seen = std::fs::read(&seen).unwrap_or_else(|e| {
        let err = String::from_utf8_lossy(&out.stderr);
        panic!("the engine got no plan: {e}\n{err}")
    });
    (out, serde_json::from_slice(&seen).unwrap())
}

const PLANNED: &str = "return dict(total = 24 << 30, others = message['others'][0], \
    reserve = 2 << 30, driver = 3 << 29, work = 5 << 29, other_weights = 6 << 30, state = 1 << 30, \
    experts_vram = 7 << 30, per_layer = 8, count = 288, pool = 50 << 30, snapshots = 3 << 30, \
    host = 4 << 30, notes = ['a note'])";

#[test]
fn an_exl3_plan_that_fits_prints_its_tables() {
    let rt = exl3_env(None);
    let (out, sent) = exl3_plan(&rt, PLANNED, &["--ctx", "8192"]);
    let (text, err) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert_eq!(out.status.code(), Some(0), "{text}{err}");
    let words: Vec<_> = text.split_whitespace().collect();
    let words = words.join(" ");
    for part in [
        "VRAM others 0.00 GiB reserve 2.00 GiB",
        "experts 7.00 GiB total 20.00 GiB of 24.00 GiB",
        "RAM ram_pool 50.00 GiB state_snapshots 3.00 GiB host_overhead 4.00 GiB",
        "experts per layer in VRAM: 8 of 288 note: a note verdict: fits",
    ] {
        assert!(words.contains(part), "{part}: {text}");
    }
    assert_eq!(sent["ctx"], 8192);
    assert_eq!(sent["others"], serde_json::json!([0, 0]));
    assert!(ids(&rt).is_empty(), "a plan registers nothing");
}

#[test]
fn an_infeasible_exl3_plan_exits_2_with_the_engines_reason() {
    let rt = exl3_env(None);
    let no = "raise golem_exl3.Infeasible('9 GiB too big')";
    let (out, _) = exl3_plan(&rt, no, &[]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "{err}");
    let envelope = err.lines().find(|l| l.contains("golem_plan_infeasible"));
    assert!(
        envelope.is_some_and(|l| l.contains("9 GiB too big")),
        "{err}"
    );
    assert!(out.stdout.is_empty());
}

#[test]
fn an_exl3_plan_beside_an_instance_that_fills_the_card_exits_2() {
    let rt = exl3_env(None);
    let others = (1 << 40, 3 << 30);
    fake_serve(&rt, "full", std::process::id(), 0, others);
    let (out, sent) = exl3_plan(&rt, PLANNED, &[]);
    let (text, err) = (
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
    assert_eq!(sent["others"], serde_json::json!([others.0, others.1]));
    assert_eq!(out.status.code(), Some(2), "{text}{err}");
    assert!(text.contains("verdict: infeasible"), "{text}");
    let envelope = err.lines().find(|l| l.contains("golem_plan_infeasible"));
    assert!(
        envelope.is_some_and(|l| l.contains("1024.0 GiB running")),
        "{err}"
    );
}

#[test]
fn an_asked_exl3_axis_that_is_dropped_is_named() {
    let rt = exl3_env(Some(""));
    let model = rt.join("model");
    let out = common::golem_cmd(&rt)
        .args(["optimize", "--ctx", "16384", "--axes", "prefill_ubatch=512"])
        .args(["--model", model.to_str().unwrap()])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(
        err.contains("--axes prefill_ubatch: dropped, fewer than two distinct usable values"),
        "{err}"
    );
    assert!(err.contains("nothing to sweep"), "{err}");
}

/// `run`, `plan` and `optimize` on a model of the other mode.
#[test]
fn a_model_of_the_other_mode_is_refused_by_name() {
    refuses_the_other_mode(exl3_env(Some("raise ImportError('Python started')\n")));
}

/// The command's own mistake comes before the missing installation.
#[test]
fn a_missing_installation_does_not_hide_a_wrong_command() {
    let rt = exl3_env(None);
    let out = golem(&rt, &["run"]);
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("--parity-dump"));
    let out = golem(&rt, &["plan", rt.join("model").to_str().unwrap()]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("scripts/setup-exl3.sh"), "{err}");
    refuses_the_other_mode(rt);
}

fn refuses_the_other_mode(rt: PathBuf) {
    let (exl3, gguf) = (rt.join("model"), rt.join("m.gguf"));
    std::fs::write(&gguf, "").unwrap();
    let config = rt.join("config/golem/golem.toml");
    for (mode, model, why) in [
        (
            "exl3",
            &gguf,
            "is a GGUF model, which exl3 mode cannot run; set mode = \\\"gguf\\\" in golem.toml",
        ),
        (
            "gguf",
            &exl3,
            "is an EXL3 model, which gguf mode cannot run; set mode = \\\"exl3\\\" in golem.toml",
        ),
    ] {
        std::fs::write(&config, format!("mode = \"{mode}\"\n")).unwrap();
        let model = model.to_str().unwrap();
        for command in [
            &["run", model, "--prompt", "hi"][..],
            &["run", model, "--keep"],
            &["plan", model],
            &["optimize", "--model", model],
        ] {
            let out = golem(&rt, command);
            let err = String::from_utf8_lossy(&out.stderr);
            assert_eq!(out.status.code(), Some(1), "{command:?}: {err}");
            assert!(
                err.contains(&format!("{model} {why}")),
                "{command:?}: {err}"
            );
            assert!(!err.contains("Python started"), "{command:?}: {err}");
        }
    }
    std::fs::write(&config, "mode = \"both\"\n").unwrap();
    let out = golem(&rt, &["run", gguf.to_str().unwrap()]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("mode") && err.contains("both"), "{err}");
}

#[test]
fn sigterm_ends_an_instance_whose_engine_is_still_starting() {
    for command in ["serve", "run"] {
        let rt = exl3_env(Some("import time\ntime.sleep(60)\n"));
        let mut child = common::golem_cmd(&rt)
            .args([
                command,
                rt.join("model").to_str().unwrap(),
                "--allow-overcommit",
            ])
            .spawn()
            .unwrap();
        std::thread::sleep(std::time::Duration::from_secs(3));
        let t = std::time::Instant::now();
        kill(&[], child.id());
        assert_eq!(child.wait().unwrap().code(), Some(143), "{command}");
        assert!(t.elapsed() < std::time::Duration::from_secs(5));
        // `serve` leaves its entry to the next reader. `run` drops its own
        // while the load goes on; `golem list` would reap one it left.
        if command == "run" {
            assert_eq!(entries(&rt), Vec::<PathBuf>::new());
        }
        assert!(ids(&rt).is_empty());
    }
}

/// Registry files, read without reaping the entries of dead processes.
fn entries(rt: &Path) -> Vec<PathBuf> {
    let dirs = ["run/golem/instances", "state/golem/instances"].map(|d| rt.join(d));
    assert!(dirs.iter().any(|d| d.is_dir()), "no registry in {dirs:?}");
    dirs.iter()
        .flat_map(std::fs::read_dir)
        .flatten()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .collect()
}

/// Fails the first request and ends in the second.
const DYING_ENGINE: &str = r#"
import json, os, sys
class Engine:
    @staticmethod
    def main(fd):
        with os.fdopen(os.dup(fd), "r") as lines, os.fdopen(os.dup(fd), "w") as out:
            def say(event, **rest):
                print(json.dumps({"event": event, **rest}), file=out, flush=True)
            say("ready")
            asked = 0
            for line in lines:
                op = json.loads(line)["op"]
                if op == "load":
                    say("loaded", notes=[], locked=0)
                elif op == "generate":
                    asked += 1
                    if asked == 2:
                        return
                    say("error", id=0, message="bad prompt", kind="request")
sys.modules["golem_exl3"] = Engine
"#;

#[test]
fn a_chat_ends_with_its_engine() {
    let rt = exl3_env(Some(""));
    let packages = rt.join("data/exl3-env/lib/python3.14/site-packages");
    std::fs::write(packages.join("dying_engine.py"), DYING_ENGINE).unwrap();
    // Python runs a `.pth` file's import lines when it adds the folder.
    std::fs::write(packages.join("dying.pth"), "import dying_engine\n").unwrap();
    std::fs::write(
        rt.join("model/config.json"),
        r#"{"model_type": "glm5_next"}"#,
    )
    .unwrap();
    let mut child = common::golem_cmd(&rt)
        .args([
            "run",
            rt.join("model").to_str().unwrap(),
            "--allow-overcommit",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(b"one\ntwo\nthree\n").unwrap();
    let out = child.wait_with_output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("bad prompt"), "{err}");
    assert!(err.contains("the exl3 engine is gone"), "{err}");
    assert_eq!(err.matches("golem> ").count(), 2, "{err}");
    assert_eq!(entries(&rt), Vec::<PathBuf>::new());
}

#[test]
fn detach_load_timeout_kills_grandchild() {
    let rt = common::tempdir_env();
    let m = tiny_moe();
    let out = golem(
        &rt,
        &[
            "serve",
            &m,
            "--detach",
            "--port",
            "0",
            "--load-timeout",
            "0",
        ],
    );
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    let pid: u32 = err
        .split("killed instance pid ")
        .nth(1)
        .and_then(|s| s.split_whitespace().next())
        .and_then(|p| p.parse().ok())
        .unwrap_or_else(|| panic!("{err}"));
    assert!(
        golem_registry::pid_start_time(pid).is_err(),
        "pid {pid} survived"
    );
    assert!(ids(&rt).is_empty());
}

fn wait_for_ids(rt: &Path) -> Vec<String> {
    let t = std::time::Instant::now();
    loop {
        let v = ids(rt);
        if !v.is_empty() {
            return v;
        }
        assert!(t.elapsed().as_secs() < 60, "no registry entry within 60 s");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

/// `golem stop` on an in-process `run` blocked on idle stdin: the
/// SIGTERM handler wakes the REPL, which returns through the normal drops.
#[test]
fn stop_in_process_run_with_idle_stdin_exits_normally() {
    use std::os::unix::process::ExitStatusExt;
    let rt = common::tempdir_env();
    let mut child = common::golem_cmd(&rt)
        .args(["run", &tiny_moe(), "--new", "--allow-overcommit"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let _stdin = child.stdin.take();
    let id = wait_for_ids(&rt).remove(0);
    let st = golem(&rt, &["stop", &id]);
    if !st.status.success() {
        let _ = child.kill();
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        st.status.success(),
        "{}",
        String::from_utf8_lossy(&st.stderr)
    );
    assert!(
        out.status.signal().is_none(),
        "killed by signal {:?}: {}",
        out.status.signal(),
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.status.code(), Some(128 + libc::SIGTERM));
    assert!(ids(&rt).is_empty());
}

/// An in-process `run` REPL waiting at its prompt, stdin held open.
fn idle_run(rt: &Path) -> (std::process::Child, std::process::ChildStdin) {
    use std::io::Read;
    let mut child = common::golem_cmd(rt)
        .args(["run", &tiny_moe(), "--new", "--allow-overcommit"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stdin = child.stdin.take().unwrap();
    let mut err = child.stderr.take().unwrap();
    let mut seen = Vec::new();
    let mut b = [0u8; 256];
    while !String::from_utf8_lossy(&seen).contains("golem> ") {
        let n = err.read(&mut b).unwrap();
        assert!(n > 0, "{}", String::from_utf8_lossy(&seen));
        seen.extend_from_slice(&b[..n]);
    }
    // Keep draining so the child never blocks on a full stderr pipe.
    std::thread::spawn(move || std::io::copy(&mut err, &mut std::io::sink()));
    (child, stdin)
}

fn kill(sig: &[&str], pid: u32) {
    let st = std::process::Command::new("kill")
        .args(sig)
        .arg(pid.to_string())
        .status()
        .unwrap();
    assert!(st.success());
}

/// Ctrl-C at the prompt exits 130 with a plain message, no error envelope.
#[test]
fn sigint_at_run_prompt_exits_130() {
    let rt = common::tempdir_env();
    let (mut child, _stdin) = idle_run(&rt);
    kill(&["-INT"], child.id());
    let st = child.wait().unwrap();
    assert_eq!(st.code(), Some(128 + libc::SIGINT), "{st:?}");
    assert!(ids(&rt).is_empty());
}

/// A second signal before the first is handled kills a `run` outright.
/// Two kinds: two pending signals of one kind would merge.
#[test]
fn second_signal_kills_idle_run() {
    use std::os::unix::process::ExitStatusExt;
    let rt = common::tempdir_env();
    let (mut child, _stdin) = idle_run(&rt);
    // Stopped, the child cannot handle the first before the second is
    // pending: both run on SIGCONT, ahead of any REPL code.
    let pid = child.id();
    let st = std::process::Command::new("sh")
        .args([
            "-c",
            &format!("kill -STOP {pid}; kill -INT {pid}; kill -TERM {pid}; kill -CONT {pid}"),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let st = child.wait().unwrap();
    // The kernel picks which pending signal runs first; the second one,
    // whichever it is, re-raises with SIG_DFL.
    assert!(
        matches!(st.signal(), Some(libc::SIGINT | libc::SIGTERM)),
        "{st:?}"
    );
}

/// Two lines piped at once are both answered while stdin stays open: the
/// reader serves buffered complete lines before polling stdin again.
#[test]
fn run_repl_answers_two_lines_piped_at_once() {
    let rt = common::tempdir_env();
    let mut child = common::golem_cmd(&rt)
        .args([
            "run",
            &tiny_moe(),
            "--new",
            "--n-predict",
            "2",
            "--allow-overcommit",
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(b"hi\nhello\n").unwrap();
    // The prompt is printed before each read: the third one means the
    // second turn finished, whatever the replies contain.
    let mut stderr = child.stderr.take().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        while let Ok(n @ 1..) = std::io::Read::read(&mut stderr, &mut buf) {
            let _ = tx.send(buf[..n].to_vec());
        }
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let mut err = Vec::new();
    let prompts = |e: &[u8]| String::from_utf8_lossy(e).matches("golem> ").count();
    while prompts(&err) < 3 {
        let left = deadline.saturating_duration_since(std::time::Instant::now());
        match rx.recv_timeout(left) {
            Ok(chunk) => err.extend(chunk),
            Err(_) => break,
        }
    }
    drop(stdin);
    let answered = prompts(&err) >= 3;
    if !answered {
        let _ = child.kill();
    }
    let status = child.wait().unwrap();
    assert!(
        answered,
        "second piped line not answered: {}",
        String::from_utf8_lossy(&err)
    );
    assert!(status.success());
}

/// A registered `serve` entry for `pid` with no control socket, and its
/// planned (VRAM, RAM).
fn fake_serve(rt: &Path, id: &str, pid: u32, heartbeat_age: u64, planned: (u64, u64)) {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let i = golem_registry::Instance {
        id: id.into(),
        pid,
        pid_start_time: golem_registry::pid_start_time(pid).unwrap(),
        kind: "serve".into(),
        endpoint: String::new(),
        model: "m".into(),
        config_hash: "h".into(),
        started_at: now,
        planned_vram: planned.0,
        planned_ram: planned.1,
        health: "healthy".into(),
        heartbeat_at: now - heartbeat_age,
        children: vec![],
        config: None,
    };
    let d = rt.join("run/golem/instances");
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(
        d.join(format!("{id}.json")),
        serde_json::to_vec(&i).unwrap(),
    )
    .unwrap();
}

/// A SIGSTOPped instance with a stale heartbeat and no socket is
/// killed by a plain `stop`; a fresh heartbeat with a dead socket is not.
#[test]
fn stop_kills_hung_instance_but_not_live_one() {
    let rt = common::tempdir_env();
    // Kills and reaps the `sleep` children even if an assertion panics.
    struct Reap(std::process::Child);
    impl Drop for Reap {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let sleep = || {
        Reap(
            std::process::Command::new("sleep")
                .arg("120")
                .spawn()
                .unwrap(),
        )
    };
    let (mut hung, mut live) = (sleep(), sleep());
    let stopped = std::process::Command::new("kill")
        .args(["-STOP", &hung.0.id().to_string()])
        .status()
        .unwrap();
    assert!(stopped.success());
    fake_serve(&rt, "hung", hung.0.id(), 60, (0, 0));
    fake_serve(&rt, "live", live.0.id(), 0, (0, 0));
    let st = golem(&rt, &["stop", "live"]);
    let live_alive = live.0.try_wait().unwrap().is_none();
    let sh = golem(&rt, &["stop", "hung"]);
    let hung_status = hung.0.try_wait().unwrap();
    drop((live, hung));
    assert!(!st.status.success());
    assert!(live_alive, "live instance killed");
    let err = String::from_utf8_lossy(&sh.stderr);
    assert!(sh.status.success(), "{err}");
    assert!(err.contains("golem: hung is hung; killing"), "{err}");
    assert!(hung_status.is_some(), "hung instance survived");
}
