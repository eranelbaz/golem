//! Synthetic 4-layer `qwen35moe` (Qwen3.6-35B-A3B shape) GGUF: single file,
//! every `FULL_ATTENTION_INTERVAL`-th layer gated full attention (blk.1, 3),
//! the rest gated delta net with recurrent state (blk.0, 2), MoE FFN on every
//! layer with separate rank-3 `ffn_{gate,up,down}_exps.weight` planes plus a
//! gated shared expert. Shapes follow `qwen35moe.cpp` `load_block_trunk`;
//! ssm state 128 takes the real S_v = 128 GDN kernel path. Carries the real
//! Qwen chat template.
//!
//! Expert quant types rotate per layer ([`layer_expert_types`]), as the real
//! file promotes blk.1/34/38/39: per-expert bytes 118,784 / 143,872 / 144,384
//! / 118,784 → per slot 525,824 B. Device budget below one expert tensor:
//! (K + 1) × 525,824 = 1,577,472 < 16 × 118,784 = 1,900,544 B (≈17 % margin).
//!
//! Bump the `-vN` cache suffix whenever dims, tensors or the template change.
//!
//! Not matched to Qwen3.6-35B-A3B (40 layers, 256 experts top-8, 2048 embd).

use std::path::PathBuf;

use crate::gguf::{GgufKv, GgufTensorMeta, GgufValue};
use crate::tiny_deepseek2::layer_expert_types;
use crate::tiny_hybrid::quant_plane;
use crate::tiny_moe::{Fill, Xorshift, d, kv, push_f32, repo_root, token_table, write_gguf_atomic};

pub mod dims {
    pub const N_VOCAB: u32 = 320;
    pub const N_EMBD: u32 = 256;
    pub const N_HEAD: u32 = 2;
    pub const N_HEAD_KV: u32 = 1;
    pub const HEAD_DIM: u32 = 128;
    pub const N_LAYER: u32 = 4;
    pub const FULL_ATTENTION_INTERVAL: u32 = 2;
    pub const N_EXPERT: u32 = 16;
    pub const N_EXPERT_USED: u32 = 2;
    pub const N_FF_EXP: u32 = 256;
    pub const N_FF_SHEXP: u32 = 256;
    pub const N_CTX: u32 = 4096;
    pub const ROPE_DIM: u32 = 64;
    pub const SSM_CONV: u32 = 4;
    pub const SSM_STATE: u32 = 128;
    pub const SSM_GROUPS: u32 = 2;
    pub const SSM_DT_RANK: u32 = 2;
    pub const SSM_INNER: u32 = SSM_STATE * SSM_DT_RANK;
}

pub const DEFAULT_SEED: u64 = crate::tiny_moe::DEFAULT_SEED;

const CHAT_TEMPLATE: &str =
    include_str!("../../crates/golem-engine/tests/fixtures/qwen3.6-35b-a3b.jinja");

/// Generates the fixture under `.test-cache/tiny-qwen35moe/` and returns its
/// path. Safe to call concurrently.
pub fn cached_fixture() -> PathBuf {
    let dir = repo_root().join(".test-cache").join("tiny-qwen35moe");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny-qwen35moe-v1.gguf");
    if !path.exists() {
        let tensors = tensors(DEFAULT_SEED);
        write_gguf_atomic(&path, &kvs(), &tensors).unwrap();
    }
    path
}

/// Bytes of one expert's gate+up+down planes in layer `l`.
pub fn layer_expert_bytes(l: u32) -> u64 {
    layer_expert_types(l)
        .iter()
        .map(|&t| {
            golem_gguf::ggml_row_bytes(t, u64::from(dims::N_EMBD)).unwrap()
                * u64::from(dims::N_FF_EXP)
        })
        .sum()
}

fn is_recurrent(l: u32) -> bool {
    !(l + 1).is_multiple_of(dims::FULL_ATTENTION_INTERVAL)
}

pub(crate) fn kvs() -> Vec<GgufKv> {
    let u = GgufValue::U32;
    let f = GgufValue::F32;
    let a = |k: &str| format!("qwen35moe.{k}");
    let toks = token_table();
    vec![
        kv("general.architecture", GgufValue::Str("qwen35moe".into())),
        kv("general.name", GgufValue::Str("tiny-qwen35moe".into())),
        kv("general.file_type", u(0)),
        kv(&a("context_length"), u(dims::N_CTX)),
        kv(&a("embedding_length"), u(dims::N_EMBD)),
        kv(&a("block_count"), u(dims::N_LAYER)),
        kv(&a("vocab_size"), u(dims::N_VOCAB)),
        kv(&a("expert_feed_forward_length"), u(dims::N_FF_EXP)),
        kv(&a("expert_shared_feed_forward_length"), u(dims::N_FF_SHEXP)),
        kv(&a("expert_count"), u(dims::N_EXPERT)),
        kv(&a("expert_used_count"), u(dims::N_EXPERT_USED)),
        kv(
            &a("full_attention_interval"),
            u(dims::FULL_ATTENTION_INTERVAL),
        ),
        kv(&a("attention.head_count"), u(dims::N_HEAD)),
        kv(&a("attention.head_count_kv"), u(dims::N_HEAD_KV)),
        kv(&a("attention.key_length"), u(dims::HEAD_DIM)),
        kv(&a("attention.value_length"), u(dims::HEAD_DIM)),
        kv(&a("attention.layer_norm_rms_epsilon"), f(1e-6)),
        kv(&a("rope.dimension_count"), u(dims::ROPE_DIM)),
        kv(
            &a("rope.dimension_sections"),
            GgufValue::ArrI32(vec![11, 11, 10, 0]),
        ),
        kv(&a("rope.freq_base"), f(10_000_000.0)),
        kv(&a("ssm.conv_kernel"), u(dims::SSM_CONV)),
        kv(&a("ssm.state_size"), u(dims::SSM_STATE)),
        kv(&a("ssm.group_count"), u(dims::SSM_GROUPS)),
        kv(&a("ssm.time_step_rank"), u(dims::SSM_DT_RANK)),
        kv(&a("ssm.inner_size"), u(dims::SSM_INNER)),
        kv("tokenizer.ggml.model", GgufValue::Str("llama".into())),
        kv(
            "tokenizer.ggml.tokens",
            GgufValue::ArrStr(toks.iter().map(|(t, _, _)| t.clone()).collect()),
        ),
        kv(
            "tokenizer.ggml.scores",
            GgufValue::ArrF32(toks.iter().map(|(_, _, s)| *s).collect()),
        ),
        kv(
            "tokenizer.ggml.token_type",
            GgufValue::ArrI32(toks.iter().map(|(_, t, _)| *t).collect()),
        ),
        kv(
            "tokenizer.chat_template",
            GgufValue::Str(CHAT_TEMPLATE.into()),
        ),
    ]
}

pub(crate) fn tensors(seed: u64) -> Vec<(GgufTensorMeta, Vec<u8>)> {
    use dims::*;
    let mut rng = Xorshift::new(seed);
    let mut out = Vec::new();
    let mut push =
        |name: String, dims: Vec<u64>, fill: Fill| push_f32(&mut out, &mut rng, name, dims, fill);

    push(
        "token_embd.weight".into(),
        d(&[N_EMBD, N_VOCAB]),
        Fill::Random,
    );
    push("output_norm.weight".into(), d(&[N_EMBD]), Fill::Ones);
    push("output.weight".into(), d(&[N_EMBD, N_VOCAB]), Fill::Random);
    // GDN: key_dim = state × groups, value_dim = state × rank (= inner).
    let key_dim = SSM_STATE * SSM_GROUPS;
    let conv_dim = key_dim * 2 + SSM_INNER;
    for l in 0..N_LAYER {
        let mut t = |s: &str, dims: &[u32], fill| push(format!("blk.{l}.{s}"), d(dims), fill);
        t("attn_norm.weight", &[N_EMBD], Fill::Ones);
        t("post_attention_norm.weight", &[N_EMBD], Fill::Ones);
        if is_recurrent(l) {
            t("attn_qkv.weight", &[N_EMBD, conv_dim], Fill::Random);
            t("attn_gate.weight", &[N_EMBD, SSM_INNER], Fill::Random);
            t("ssm_conv1d.weight", &[SSM_CONV, conv_dim], Fill::Random);
            t("ssm_dt.bias", &[SSM_DT_RANK], Fill::Random);
            t("ssm_a", &[SSM_DT_RANK], Fill::Random);
            t("ssm_beta.weight", &[N_EMBD, SSM_DT_RANK], Fill::Random);
            t("ssm_alpha.weight", &[N_EMBD, SSM_DT_RANK], Fill::Random);
            t("ssm_norm.weight", &[SSM_STATE], Fill::Ones);
            t("ssm_out.weight", &[SSM_INNER, N_EMBD], Fill::Random);
        } else {
            // attn_q carries q and its output gate.
            t(
                "attn_q.weight",
                &[N_EMBD, HEAD_DIM * N_HEAD * 2],
                Fill::Random,
            );
            t(
                "attn_k.weight",
                &[N_EMBD, HEAD_DIM * N_HEAD_KV],
                Fill::Random,
            );
            t(
                "attn_v.weight",
                &[N_EMBD, HEAD_DIM * N_HEAD_KV],
                Fill::Random,
            );
            t(
                "attn_output.weight",
                &[HEAD_DIM * N_HEAD, N_EMBD],
                Fill::Random,
            );
            t("attn_q_norm.weight", &[HEAD_DIM], Fill::Ones);
            t("attn_k_norm.weight", &[HEAD_DIM], Fill::Ones);
        }
        t("ffn_gate_inp.weight", &[N_EMBD, N_EXPERT], Fill::Random);
        t("ffn_gate_inp_shexp.weight", &[N_EMBD], Fill::Random);
        t("ffn_gate_shexp.weight", &[N_EMBD, N_FF_SHEXP], Fill::Random);
        t("ffn_up_shexp.weight", &[N_EMBD, N_FF_SHEXP], Fill::Random);
        t("ffn_down_shexp.weight", &[N_FF_SHEXP, N_EMBD], Fill::Random);
    }
    for l in 0..N_LAYER {
        for (kind, ggml_type) in ["gate", "up", "down"]
            .into_iter()
            .zip(layer_expert_types(l))
        {
            let (ne0, ne1) = if kind == "down" {
                (N_FF_EXP, N_EMBD)
            } else {
                (N_EMBD, N_FF_EXP)
            };
            let dims = d(&[ne0, ne1, N_EXPERT]);
            out.push((
                GgufTensorMeta {
                    name: format!("blk.{l}.ffn_{kind}_exps.weight"),
                    dims: dims.clone(),
                    ggml_type,
                },
                quant_plane(&mut rng, ggml_type, &dims),
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use golem_gguf::ExpertKind;

    fn entries() -> Vec<golem_gguf::TensorEntry> {
        let mut f = std::fs::File::open(cached_fixture()).unwrap();
        golem_gguf::tensor_entries(&mut f).unwrap()
    }

    fn kvs() -> Vec<(String, golem_gguf::KvVal)> {
        let mut f = std::fs::File::open(cached_fixture()).unwrap();
        golem_gguf::read_kvs(&mut f).unwrap()
    }

    #[test]
    fn single_file_qwen35moe_all_layers_live() {
        let kvs = kvs();
        assert_eq!(
            golem_gguf::kv_str(&kvs, "general.architecture"),
            Some("qwen35moe")
        );
        assert_eq!(golem_gguf::kv_int(&kvs, "split.no"), None);
        assert_eq!(golem_gguf::live_layers(&kvs).unwrap(), 0..dims::N_LAYER);
    }

    #[test]
    fn ssm_dims_are_consistent() {
        let kvs = kvs();
        let get = |k: &str| golem_gguf::arch_kv_int(&kvs, k).unwrap();
        let (inner, state, groups, rank) = (
            get("ssm.inner_size"),
            get("ssm.state_size"),
            get("ssm.group_count"),
            get("ssm.time_step_rank"),
        );
        assert_eq!(state, 128);
        assert_eq!(inner, state * rank);
        assert_eq!(rank % groups, 0);
    }

    #[test]
    fn gdn_layers_carry_fused_qkv_and_gate() {
        let names: Vec<String> = entries().into_iter().map(|e| e.name).collect();
        for l in 0..dims::N_LAYER {
            let has = |s: &str| names.contains(&format!("blk.{l}.{s}.weight"));
            let gdn = is_recurrent(l);
            assert_eq!(has("attn_qkv"), gdn, "blk.{l}");
            assert_eq!(has("attn_gate"), gdn, "blk.{l}");
            assert_eq!(has("attn_q"), !gdn, "blk.{l}");
        }
    }

    #[test]
    fn experts_are_separate_mixed_stride_k_quants() {
        let entries = entries();
        let experts: Vec<_> = entries
            .iter()
            .filter(|e| ExpertKind::from_tensor_name(&e.name).is_some())
            .collect();
        assert_eq!(experts.len(), 4 * 3);
        for e in &experts {
            assert_eq!(e.dims.len(), 3, "{}", e.name);
            assert_eq!(e.dims[2], u64::from(dims::N_EXPERT));
        }
        let mut per_layer = [0u64; dims::N_LAYER as usize];
        for e in &experts {
            let row = golem_gguf::ggml_row_bytes(e.ggml_type, e.dims[0]).unwrap();
            per_layer[golem_gguf::blk_of(&e.name).unwrap() as usize] += row * e.dims[1];
        }
        assert_eq!(per_layer, [0, 1, 2, 3].map(layer_expert_bytes));
    }

    /// (K + 1) × per_slot < 16 × min_l b_l: the device budget stays below
    /// one expert tensor of the smallest layer.
    #[test]
    fn slab_budget_below_one_expert_tensor() {
        let b: Vec<u64> = (0..dims::N_LAYER).map(layer_expert_bytes).collect();
        assert_eq!(b, [118_784, 143_872, 144_384, 118_784]);
        let per_slot: u64 = b.iter().sum();
        assert_eq!(per_slot, 525_824);
        let slabs = u64::from(dims::N_EXPERT_USED + 1) * per_slot;
        let one_tensor = u64::from(dims::N_EXPERT) * b.iter().min().unwrap();
        assert_eq!((slabs, one_tensor), (1_577_472, 1_900_544));
        assert!(slabs < one_tensor);
    }
}
