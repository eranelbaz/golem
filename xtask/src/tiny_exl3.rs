//! [`crate::tiny_hybrid`] with EXL3 trellis weights and their rotations, typed
//! like the GLM-5.3-Flash 2.5bpw quant: routed experts 2.5 bits, attention and
//! shared experts 5 bits. The dense FFN has 6 bits to cover the third type.
//!
//! Weights with a dimension that is not a multiple of 128 stay F32 (`output`,
//! `attn_q_a`, `attn_q_b`, `indexer.attn_q_b`), as does `attn_kv_a_mqa`.

use std::path::PathBuf;

use crate::gguf::{GgufTensorMeta, GgufValue};
use crate::tiny_hybrid::{self, DEFAULT_SEED, N_SHARDS};
use crate::tiny_moe::{Xorshift, kv, repo_root, write_gguf_atomic};
use crate::tiny_qwen35moe;
use golem_gguf::{
    GGML_TYPE_EXL3_M2H, GGML_TYPE_EXL3_M5, GGML_TYPE_EXL3_M6, GGML_TYPE_F16, ggml_row_bytes,
};

/// F16 0.02: keeps the decoded weights near the size of the F32 fixture's.
const ROT_OUT_F16: u16 = 0x251f;
const ONE_F16: u16 = 0x3c00;
const BAD_TYPE_TENSOR: &str = "blk.1.ffn_gate_exps.weight";

/// One defect per variant; none of them may load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Broken {
    /// `blk.1.attn_output.rot_out` is missing.
    NoRotations,
    /// `quantize.exl3.codebook` is `mcg`.
    Codebook,
    /// An expert plane has the unsupported EXL3 type 257.
    Type257,
    /// An expert plane has the unknown type 100.
    Type100,
    /// `output.weight` is EXL3 with 320 rows, not a multiple of 128.
    Dim,
    /// [`tiny_qwen35moe`], whose graph cannot use EXL3 weights.
    Arch,
}

/// Generates the split fixture under `.test-cache/tiny-exl3/` and returns the
/// first shard. Safe to call concurrently.
pub fn cached_fixture() -> PathBuf {
    cached("tiny-exl3", None)
}

/// [`cached_fixture`] with one defect.
pub fn cached_broken(broken: Broken) -> PathBuf {
    cached(&format!("tiny-exl3-{broken:?}"), Some(broken))
}

fn cached(name: &str, broken: Option<Broken>) -> PathBuf {
    let dir = repo_root().join(".test-cache").join(name);
    std::fs::create_dir_all(&dir).unwrap();
    let paths: Vec<PathBuf> = (1..=N_SHARDS)
        .map(|i| dir.join(format!("tiny-exl3-{i:05}-of-{N_SHARDS:05}.gguf")))
        .collect();
    if !paths.iter().all(|p| p.exists()) {
        let tensors = tensors(broken);
        for (shard_no, path) in paths.iter().enumerate() {
            let shard: &[_] = if shard_no == 0 { &[] } else { &tensors };
            let mut kvs = tiny_hybrid::kvs(shard_no as u16, tensors.len(), None);
            if broken == Some(Broken::Arch) {
                kvs.retain(|kv| kv.key.starts_with("split."));
                kvs.extend(tiny_qwen35moe::kvs());
            }
            let codebook = if broken == Some(Broken::Codebook) {
                "mcg"
            } else {
                "mul1"
            };
            kvs.push(kv(
                "quantize.exl3.codebook",
                GgufValue::Str(codebook.into()),
            ));
            let bad_type = match broken {
                Some(Broken::Type257) => 257,
                Some(Broken::Type100) => 100,
                _ => {
                    write_gguf_atomic(path, &kvs, shard).unwrap();
                    continue;
                }
            };
            // The writer refuses these types: write a good file, then patch it.
            let tmp = path.with_extension(format!("patch-{}", std::process::id()));
            write_gguf_atomic(&tmp, &kvs, shard).unwrap();
            if let Some((meta, _)) = shard.iter().find(|(m, _)| m.name == BAD_TYPE_TENSOR) {
                let mut bytes = std::fs::read(&tmp).unwrap();
                let name = meta.name.as_bytes();
                let at = bytes.windows(name.len()).position(|w| w == name).unwrap();
                // name, u32 rank, u64 dims, u32 type
                let at = at + name.len() + 4 + 8 * meta.dims.len();
                assert_eq!(bytes[at..at + 4], meta.ggml_type.to_le_bytes());
                bytes[at..at + 4].copy_from_slice(&u32::to_le_bytes(bad_type));
                std::fs::write(&tmp, bytes).unwrap();
            }
            std::fs::rename(&tmp, path).unwrap();
        }
    }
    paths[0].clone()
}

fn exl3_type(name: &str, broken: Option<Broken>) -> Option<u32> {
    let role = name.strip_suffix(".weight")?;
    let role = role
        .strip_prefix("blk.")
        .map_or(role, |r| r.split_once('.').unwrap().1);
    match role {
        "ffn_gate_exps" | "ffn_up_exps" | "ffn_down_exps" => Some(GGML_TYPE_EXL3_M2H),
        "attn_q" | "attn_k" | "attn_v" | "attn_output" | "ffn_gate_shexp" | "ffn_up_shexp"
        | "ffn_down_shexp" => Some(GGML_TYPE_EXL3_M5),
        "ffn_gate" | "ffn_up" | "ffn_down" => Some(GGML_TYPE_EXL3_M6),
        "output" if broken == Some(Broken::Dim) => Some(GGML_TYPE_EXL3_M5),
        _ => None,
    }
}

fn tensors(broken: Option<Broken>) -> Vec<(GgufTensorMeta, Vec<u8>)> {
    let mut rng = Xorshift::new(DEFAULT_SEED);
    let mut out = Vec::new();
    let plain = match broken {
        Some(Broken::Arch) => tiny_qwen35moe::tensors(DEFAULT_SEED),
        _ => tiny_hybrid::tensors(DEFAULT_SEED),
    };
    for (mut meta, data) in plain {
        let Some(ty) = exl3_type(&meta.name, broken) else {
            out.push((meta, data));
            continue;
        };
        let rows: u64 = meta.dims[1..].iter().product();
        let n_bytes = ggml_row_bytes(ty, meta.dims[0]).unwrap() * rows;
        meta.ggml_type = ty;
        let base = meta.name.strip_suffix(".weight").unwrap().to_owned();
        let rot = |suffix: &str, axis: usize, value: u16, rng: &mut Xorshift| {
            let mut dims = meta.dims.clone();
            dims.remove(1 - axis);
            let n: u64 = dims.iter().product();
            let data = (0..n)
                .flat_map(|_| {
                    let sign = u16::from(rng.next_f32() < 0.0) << 15;
                    (value | sign).to_le_bytes()
                })
                .collect();
            let name = format!("{base}.{suffix}");
            let ggml_type = GGML_TYPE_F16;
            (
                GgufTensorMeta {
                    name,
                    dims,
                    ggml_type,
                },
                data,
            )
        };
        let rot_in = rot("rot_in", 0, ONE_F16, &mut rng);
        let rot_out = rot("rot_out", 1, ROT_OUT_F16, &mut rng);
        // Every bit pattern is a valid trellis.
        let trellis = (0..n_bytes)
            .map(|_| ((rng.next_f32() + 1.0) * 128.0) as u8)
            .collect();
        out.push((meta, trellis));
        out.push(rot_in);
        if !(broken == Some(Broken::NoRotations) && base == "blk.1.attn_output") {
            out.push(rot_out);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiny_hybrid::dims;

    #[test]
    fn deterministic_with_both_rotations() {
        let a = tensors(None);
        let b = tensors(None);
        assert!(
            a.iter()
                .zip(&b)
                .all(|(x, y)| x.0.name == y.0.name && x.1 == y.1)
        );
        let dims_of = |name: &str| {
            a.iter()
                .find(|(m, _)| m.name == name)
                .map(|(m, _)| m.dims.clone())
        };
        let mut n_exl3 = 0;
        for (m, _) in a.iter().filter(|(m, _)| golem_gguf::is_exl3(m.ggml_type)) {
            let base = m.name.strip_suffix(".weight").unwrap();
            let (mut rot_in, mut rot_out) = (m.dims.clone(), m.dims.clone());
            rot_in.remove(1);
            rot_out.remove(0);
            assert_eq!(dims_of(&format!("{base}.rot_in")), Some(rot_in), "{base}");
            assert_eq!(dims_of(&format!("{base}.rot_out")), Some(rot_out), "{base}");
            n_exl3 += 1;
        }
        // Two KDA layers × 4, MLA output, dense FFN, two MoE layers × (3 + 3).
        assert_eq!(n_exl3, 2 * 4 + 1 + 3 + 2 * 6);
        assert_eq!(
            dims_of("blk.1.ffn_up_exps.rot_in"),
            Some(vec![u64::from(dims::N_EMBD), u64::from(dims::N_EXPERT)])
        );
    }
}
