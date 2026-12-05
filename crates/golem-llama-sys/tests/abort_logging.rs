//! Abort diagnostics must remain distinct from compute failures.
const CONTEXT: &str = include_str!("../../../vendor/llama.cpp/src/llama-context.cpp");

#[test]
fn compute_failures_keep_error_logs_while_aborts_are_informational() {
    for message in [
        "failed to compute graph, compute status: %d",
        "ggml_backend_sched_graph_compute_async failed with error %d",
    ] {
        let line = CONTEXT.lines().find(|line| line.contains(message)).unwrap();
        assert!(line.contains("LLAMA_LOG_ERROR"), "{line}");
    }
    let squashed = CONTEXT.split_whitespace().collect::<Vec<_>>().join(" ");
    for message in [
        "compute graph aborted",
        "ggml_backend_sched_graph_compute_async aborted",
    ] {
        let expected = format!(
            "if (status == GGML_STATUS_ABORTED) {{ LLAMA_LOG_INFO(\"%s: {message}\\n\", __func__); }} else {{ LLAMA_LOG_ERROR"
        );
        assert!(squashed.contains(&expected), "{expected}");
    }
    let decode = CONTEXT.split("int32_t llama_decode(").nth(1).unwrap();
    assert!(decode.contains("if (ret != 0 && ret != 1 && ret != 2)"));
    assert!(decode.contains("LLAMA_LOG_ERROR(\"%s: failed to decode, ret = %d"));
}
