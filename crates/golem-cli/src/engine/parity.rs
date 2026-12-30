//! The T2 parity dump (JSONL) of `golem run --prompt --parity-dump`, the same
//! for every engine.

use std::error::Error;
use std::path::{Path, PathBuf};

use golem_engine::ParityStep;
use golem_engine::atomic::write_atomic;
use golem_store::digest::{CHUNK_BYTES, read_uncached};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::sys::Interrupted;

/// One recorded turn and where it ran.
pub(super) struct Dump<'a> {
    /// The files whose bytes identify the model, in a fixed order.
    pub model: &'a [PathBuf],
    pub backend: &'a str,
    pub offload: bool,
    pub prompt_tokens: u64,
    pub n_predict: u32,
    pub steps: &'a [ParityStep],
}

/// Writes `dump` atomically. Call it after the turn: the engine has then
/// proven that the model loads, and multi-GiB hashing is worth skipping on
/// failed runs. An error of `go_on` ends the hash.
pub(super) fn write_dump(
    path: &Path,
    dump: &Dump<'_>,
    go_on: impl Fn() -> Result<(), Interrupted>,
) -> Result<(), Box<dyn Error>> {
    let (model_sha256, model_bytes) = model_identity(dump.model, go_on)?;
    let header = ParityDumpHeader {
        format: "golem-parity-dump",
        version: 1,
        model_sha256: &model_sha256,
        model_bytes,
        backend: dump.backend,
        offload: dump.offload,
        prompt_tokens: dump.prompt_tokens,
        n_predict: dump.n_predict,
    };
    write_atomic(path, &render_parity_dump(&header, dump.steps))?;
    eprintln!(
        "parity dump: {} steps, {} prompt tokens -> {}",
        dump.steps.len(),
        dump.prompt_tokens,
        path.display()
    );
    Ok(())
}

/// Line 1 of a parity dump. Field order is the serialization order and part of
/// the frozen dump contract (the header is deliberately not key-sorted).
/// `offload` records the session's offload intent (`n_gpu_layers > 0`) so a
/// "hip"-labeled leg that never asked for device execution is detectable
/// alongside the substrate `backend` field.
#[derive(Serialize)]
struct ParityDumpHeader<'a> {
    format: &'static str,
    version: u32,
    model_sha256: &'a str,
    model_bytes: u64,
    backend: &'a str,
    offload: bool,
    prompt_tokens: u64,
    n_predict: u32,
}

/// Renders the dump body: line-1 header, then one record per step, each a
/// compact single-line JSON object in the frozen field order (the record
/// type is `golem_engine::parity::ParityStep`, serialized in place — no
/// per-writer copy struct).
fn render_parity_dump(header: &ParityDumpHeader<'_>, steps: &[ParityStep]) -> String {
    let mut out = String::with_capacity(96 + 96 * steps.len());
    // Plain string/number fields — serialization cannot fail.
    out.push_str(&serde_json::to_string(header).expect("header serialization cannot fail"));
    out.push('\n');
    for step in steps {
        out.push_str(&serde_json::to_string(step).expect("step serialization cannot fail"));
        out.push('\n');
    }
    out
}

/// Streams `files`, one after the other, through sha256 in chunks; returns
/// the lowercase hex digest and byte size of the whole — the only model
/// identity a dump carries (path-scrub policy). `go_on` is asked per chunk.
fn model_identity(
    files: &[PathBuf],
    go_on: impl Fn() -> Result<(), Interrupted>,
) -> Result<(String, u64), Box<dyn Error>> {
    let mut hasher = Sha256::new();
    let mut total: u64 = 0;
    for path in files {
        read_uncached(path, CHUNK_BYTES, |bytes| {
            go_on()?;
            hasher.update(bytes);
            total += bytes.len() as u64;
            Ok::<_, Box<dyn Error>>(())
        })?;
    }
    let hex: String = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Ok((hex, total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::gguf::scratch_dir;

    /// Known digest of `b"hello parity\n"` (computed with python3 hashlib).
    const SHA_SMALL: &str = "aec52f3eb3180f83512a00206ccd475a49683fc37607961437ae5cdf9f0dd985";
    /// Known digest of 20 MiB of 0xA5, more than two chunks.
    const SHA_CHUNKED: &str = "48fc266420b74bdcbc8ed7ebecc40b2bec65442cf99649cb9a643f5099386b4e";

    fn test_header<'a>(
        sha: &'a str,
        bytes: u64,
        backend: &'a str,
        offload: bool,
    ) -> ParityDumpHeader<'a> {
        ParityDumpHeader {
            format: "golem-parity-dump",
            version: 1,
            model_sha256: sha,
            model_bytes: bytes,
            backend,
            offload,
            prompt_tokens: 7,
            n_predict: 64,
        }
    }

    fn test_steps() -> Vec<ParityStep> {
        vec![
            ParityStep {
                position: 0,
                token: 11,
                top1: 5.5,
                top2: 1.25,
            },
            ParityStep {
                position: 1,
                token: -3,
                top1: 0.0,
                top2: 0.0,
            },
            ParityStep {
                position: 2,
                token: 42,
                top1: -7.75,
                top2: -9.5,
            },
        ]
    }

    #[test]
    fn parity_dump_is_valid_jsonl() {
        let body = render_parity_dump(&test_header(SHA_SMALL, 1234, "cpu", false), &test_steps());
        let lines: Vec<&str> = body.lines().collect();
        assert_eq!(lines.len(), 4, "1 header + 1 line per step");

        let h: serde_json::Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(h["format"], "golem-parity-dump");
        assert_eq!(h["version"], 1);
        assert_eq!(h["model_sha256"], SHA_SMALL);
        assert_eq!(h["model_bytes"], 1234);
        assert_eq!(h["backend"], "cpu");
        assert_eq!(h["offload"], false);
        assert_eq!(h["prompt_tokens"], 7);
        assert_eq!(h["n_predict"], 64);

        let expected = [
            (0u64, 11i64, 5.5f64, 1.25f64),
            (1, -3, 0.0, 0.0),
            (2, 42, -7.75, -9.5),
        ];
        for (line, &(position, token, top1, top2)) in lines[1..].iter().zip(&expected) {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            assert_eq!(v["position"], position);
            assert_eq!(v["token"], token);
            assert_eq!(v["top1"], top1);
            assert_eq!(v["top2"], top2);
        }
    }

    #[test]
    fn parity_dump_field_order_is_frozen() {
        // The dump contract fixes byte-level field order (diffable legs,
        // deterministic artifacts); serde struct order = serialization order.
        let body = render_parity_dump(&test_header(SHA_SMALL, 1234, "cpu", false), &test_steps());

        let header = body.lines().next().unwrap();
        assert!(header.starts_with("{\"format\":\"golem-parity-dump\",\"version\":1,"));
        let idx = |key: &str, line: &str| line.find(key).unwrap();
        let (sha, bytes) = (
            idx("\"model_sha256\"", header),
            idx("\"model_bytes\"", header),
        );
        let (backend, offload, prompt, npredict) = (
            idx("\"backend\"", header),
            idx("\"offload\"", header),
            idx("\"prompt_tokens\"", header),
            idx("\"n_predict\"", header),
        );
        assert!(
            sha < bytes
                && bytes < backend
                && backend < offload
                && offload < prompt
                && prompt < npredict
        );

        // Step records are also key-sorted: position < token < top1 < top2.
        let step = body.lines().nth(1).unwrap();
        assert!(step.starts_with("{\"position\":"));
        let (p, t, t1, t2) = (
            idx("\"position\"", step),
            idx("\"token\"", step),
            idx("\"top1\"", step),
            idx("\"top2\"", step),
        );
        assert!(p < t && t < t1 && t1 < t2);
    }

    #[test]
    fn parity_dump_header_records_backend() {
        for backend in ["cpu", "hip"] {
            let body = render_parity_dump(&test_header(SHA_SMALL, 1, backend, false), &[]);
            let header = body.lines().next().unwrap();
            assert!(header.contains(&format!("\"backend\":\"{backend}\"")));
        }
    }

    #[test]
    fn parity_dump_header_records_offload_flag() {
        for offload in [false, true] {
            let body = render_parity_dump(&test_header(SHA_SMALL, 1, "cpu", offload), &[]);
            let header = body.lines().next().unwrap();
            assert!(header.contains(&format!("\"offload\":{offload}")));
        }
    }

    #[test]
    fn parity_dump_records_hash_and_bytes_never_paths() {
        // Path-scrub policy (session-8): model identity is sha256 + byte size,
        // never a machine-local path.
        let dir = scratch_dir("scrub");
        let model = dir.join("secret-model-name.gguf");
        std::fs::write(&model, b"weights").unwrap();

        let (sha, bytes) = model_identity(&[model], || Ok(())).unwrap();
        let body = render_parity_dump(&test_header(&sha, bytes, "cpu", false), &test_steps());
        assert!(!body.contains("secret-model-name"));
        assert!(!body.contains(".gguf"));
        assert!(!body.contains(dir.to_str().unwrap()));
        let header = body.lines().next().unwrap();
        assert!(header.contains(&format!("\"model_sha256\":\"{sha}\"")));
        assert!(header.contains("\"model_bytes\":7"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn model_identity_matches_known_digest_and_size() {
        let dir = scratch_dir("small");
        let model = dir.join("model.bin");
        std::fs::write(&model, b"hello parity\n").unwrap();
        let (sha, bytes) = model_identity(&[model], || Ok(())).unwrap();
        assert_eq!(sha, SHA_SMALL);
        assert_eq!(bytes, 13);
        let parts = [dir.join("1.safetensors"), dir.join("2.safetensors")];
        std::fs::write(&parts[0], b"hello ").unwrap();
        std::fs::write(&parts[1], b"parity\n").unwrap();
        let whole = model_identity(&parts, || Ok(())).unwrap();
        assert_eq!(whole, (SHA_SMALL.to_owned(), 13), "several files as one");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_hash_leaves_no_weights_in_the_page_cache() {
        // Not in the temporary folder, whose files live in the page cache.
        let dir = Path::new("/var/tmp").join(format!("golem-uncached-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("model.bin");
        std::fs::write(&model, vec![1; CHUNK_BYTES * 2 + 4096]).unwrap();
        // The kernel keeps a page that is not on the disk yet.
        std::fs::File::open(&model).unwrap().sync_all().unwrap();
        let cached = || -> u64 {
            let out = std::process::Command::new("fincore")
                .args(["--bytes", "--noheadings", "--output", "RES"])
                .arg(&model)
                .output()
                .unwrap();
            String::from_utf8(out.stdout)
                .unwrap()
                .trim()
                .parse()
                .unwrap()
        };
        let before = cached();
        model_identity(std::slice::from_ref(&model), || Ok(())).unwrap();
        let after = cached();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(before > 0, "nothing was cached to begin with");
        assert_eq!(after, 0);
    }

    #[test]
    fn an_interrupted_hash_stops_within_a_chunk() {
        let dir = scratch_dir("interrupted");
        let model = dir.join("model.bin");
        std::fs::write(&model, vec![0; CHUNK_BYTES * 3]).unwrap();
        let asked = std::cell::Cell::new(0);
        let e = model_identity(&[model], || {
            asked.set(asked.get() + 1);
            if asked.get() < 2 {
                Ok(())
            } else {
                Err(Interrupted(15))
            }
        })
        .unwrap_err();
        assert_eq!(e.downcast::<Interrupted>().unwrap().0, 15);
        assert_eq!(asked.get(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn model_identity_streams_beyond_one_chunk() {
        let dir = scratch_dir("chunked");
        let model = dir.join("model.bin");
        std::fs::write(&model, vec![0xA5u8; 20 << 20]).unwrap();
        let (sha, bytes) = model_identity(&[model], || Ok(())).unwrap();
        assert_eq!(sha, SHA_CHUNKED);
        assert_eq!(bytes, 20 << 20);
        assert!(bytes > 2 * CHUNK_BYTES as u64);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
