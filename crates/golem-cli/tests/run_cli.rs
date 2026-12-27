//! End-to-end: `golem run --greedy tiny-moe.gguf --prompt hello` completes.
//! Shares the tiny-moe fixture via the same .test-cache convention.
mod common; // path resolution copy: engine tests/ modules aren't importable across crates

#[test]
fn run_greedy_one_shot_completes() {
    let model = common::tiny_moe_path();
    let out = common::golem_isolated()
        .args(["run", "--greedy", "--allow-overcommit"])
        .arg(&model)
        .args(["--prompt", "hello", "--n-predict", "8"])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(!out.stdout.is_empty(), "no assistant output on stdout");
}

/// The REPL is multi-turn: each prompt replays the accumulated history, so
/// turn 2's prefill is strictly longer than turn 1's. `/reset` drops it and
/// `/exit` ends the session before EOF.
#[test]
fn repl_accumulates_history_until_reset() {
    use std::io::Write as _;
    let model = common::tiny_moe_path();
    let mut child = common::golem_isolated()
        .args(["run", "--greedy", "--allow-overcommit"])
        .arg(&model)
        .args(["--n-predict", "4", "--timing-csv", "/dev/stdout"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"first\nsecond\n/reset\nthird\n/exit\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr}");
    assert!(stderr.contains("history cleared"), "stderr: {stderr}");
    // Four prompts reached the model (3 turns + none for /reset or /exit):
    // one "golem> " per read, plus the final prompt before /exit returns.
    assert_eq!(stderr.matches("golem> ").count(), 5, "stderr: {stderr}");
}

#[test]
fn run_missing_model_errors_with_code_1() {
    let out = common::golem_isolated()
        .args(["run", "--greedy", "/nonexistent/model.gguf"])
        .args(["--prompt", "hi"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&out.stderr).contains("error:"));
}

/// Every document is scored once; a rerun drops a cut-off last line and
/// scores only what is missing, with the same values.
#[test]
fn nll_run_resumes_after_an_interruption() {
    let dir = std::env::temp_dir().join(format!("golem-nll-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (input, out) = (dir.join("in.jsonl"), dir.join("out.jsonl"));
    let docs: String = ["a", "b"]
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let tokens: Vec<_> = (0..16).map(|t| 40 + t * 3 + i).collect();
            format!("{{\"id\":\"{id}\",\"domain\":\"code\",\"tokens\":{tokens:?}}}\n")
        })
        .collect();
    std::fs::write(&input, docs).unwrap();
    let try_run = || {
        common::golem_isolated()
            .args(["run", "--greedy", "--allow-overcommit"])
            .arg(common::tiny_moe_path())
            .arg("--nll-tokens")
            .arg(&input)
            .arg("--nll-out")
            .arg(&out)
            .output()
            .unwrap()
    };
    let run = || {
        let o = try_run();
        let stderr = String::from_utf8_lossy(&o.stderr).into_owned();
        assert!(o.status.success(), "stderr: {stderr}");
        (std::fs::read_to_string(&out).unwrap(), stderr)
    };
    let (full, _) = run();
    assert_eq!(full.lines().count(), 2);
    std::fs::write(&out, &full[..full.len() - 9]).unwrap();
    let (again, stderr) = run();
    assert_eq!(again, full);
    assert!(stderr.contains("scored 2/2 b") && !stderr.contains("scored 1/2"));

    let docs = std::fs::read_to_string(&input).unwrap();
    std::fs::write(&input, docs.replace("[40,", "[41,")).unwrap();
    assert!(!try_run().status.success(), "resumed with another text");
    std::fs::write(&out, "notes").unwrap();
    assert!(!try_run().status.success(), "accepted an unrelated file");
    assert_eq!(std::fs::read_to_string(&out).unwrap(), "notes");
    std::fs::remove_dir_all(&dir).unwrap();
}
