//! Synthetic 4-layer `qwen4exp` (Qwen4-35B-A3B shape) GGUF: single file,
//! every `FULL_ATTENTION_INTERVAL`-th layer gated full attention with a QSA
//! indexer (blk.1, 3; compress ratio `KPOOL`), the rest gated delta net with
//! recurrent state (blk.0, 2), a 4-stream hyper-connection residual, MoE FFN
//! on every layer with separate rank-3 `ffn_{gate,up,down}_exps.weight`
//! planes plus a gated shared expert. Carries the merged weights the real
//! file ships (`hc_{attn,ffn}_down_inject`, `attn_qkv_gate`,
//! `ssm_beta_alpha`) and the real Qwen4 chat template; no PLE, no NextN.
//!
//! Expert planes match [`crate::tiny_qwen35moe`]: per slot 525,824 B, device
//! budget (K + 1) × 525,824 = 1,577,472 < 16 × 118,784 = 1,900,544 B.
//! Real target (UD-Q4_K_XL): 2 × 589,824 (Q4_K gate/up 2048×512) + 720,896
//! (Q5_K down) = 1,900,544 B per expert, × 40 layers = 76.0 MB per slot.
//!
//! Bump the `-vN` cache suffix whenever dims, tensors or the template change.
//!
//! Not matched to Qwen4-35B-A3B (40 layers + NextN, 256 experts top-8, 2048
//! embd, hc 4, PLE on blk.1).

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
    pub const HC: u32 = 4;
    pub const HC_LOW_RANK: u32 = 32;
    pub const IDX_HEADS: u32 = 2;
    pub const IDX_DIM: u32 = 128;
    pub const IDX_TOP_K: u32 = 8;
    pub const KPOOL: u32 = 4;
}

pub const DEFAULT_SEED: u64 = crate::tiny_moe::DEFAULT_SEED;

const CHAT_TEMPLATE: &str =
    include_str!("../../crates/golem-engine/tests/fixtures/qwen4-35b-a3b.jinja");

/// Generates the fixture under `.test-cache/tiny-qwen4exp/` and returns its
/// path. Safe to call concurrently.
pub fn cached_fixture() -> PathBuf {
    let dir = repo_root().join(".test-cache").join("tiny-qwen4exp");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny-qwen4exp-v1.gguf");
    if !path.exists() {
        let tensors = tensors(DEFAULT_SEED);
        write_gguf_atomic(&path, &kvs(), &tensors).unwrap();
    }
    path
}

/// Bytes of one expert's gate+up+down planes in layer `l`.
pub fn layer_expert_bytes(l: u32) -> u64 {
    crate::tiny_qwen35moe::layer_expert_bytes(l)
}

fn is_recurrent(l: u32) -> bool {
    !(l + 1).is_multiple_of(dims::FULL_ATTENTION_INTERVAL)
}

fn kvs() -> Vec<GgufKv> {
    use dims::*;
    let u = GgufValue::U32;
    let f = GgufValue::F32;
    let a = |k: &str| format!("qwen4exp.{k}");
    let toks = token_table();
    let ratios = (0..N_LAYER)
        .map(|l| if is_recurrent(l) { 0 } else { KPOOL as i32 })
        .collect();
    vec![
        kv("general.architecture", GgufValue::Str("qwen4exp".into())),
        kv("general.name", GgufValue::Str("tiny-qwen4exp".into())),
        kv("general.file_type", u(0)),
        kv(&a("context_length"), u(N_CTX)),
        kv(&a("embedding_length"), u(N_EMBD)),
        kv(&a("block_count"), u(N_LAYER)),
        kv(&a("vocab_size"), u(N_VOCAB)),
        kv(&a("expert_feed_forward_length"), u(N_FF_EXP)),
        kv(&a("expert_shared_feed_forward_length"), u(N_FF_SHEXP)),
        kv(&a("expert_count"), u(N_EXPERT)),
        kv(&a("expert_used_count"), u(N_EXPERT_USED)),
        kv(&a("full_attention_interval"), u(FULL_ATTENTION_INTERVAL)),
        kv(&a("attention.head_count"), u(N_HEAD)),
        kv(&a("attention.head_count_kv"), u(N_HEAD_KV)),
        kv(&a("attention.key_length"), u(HEAD_DIM)),
        kv(&a("attention.value_length"), u(HEAD_DIM)),
        kv(&a("attention.layer_norm_rms_epsilon"), f(1e-6)),
        kv(&a("attention.indexer.head_count"), u(IDX_HEADS)),
        kv(&a("attention.indexer.key_length"), u(IDX_DIM)),
        kv(&a("attention.indexer.top_k"), u(IDX_TOP_K)),
        kv(&a("attention.compress_ratios"), GgufValue::ArrI32(ratios)),
        kv(&a("hyper_connection.count"), u(HC)),
        kv(&a("hyper_connection.low_rank"), u(HC_LOW_RANK)),
        kv(&a("rope.dimension_count"), u(ROPE_DIM)),
        kv(
            &a("rope.dimension_sections"),
            GgufValue::ArrI32(vec![11, 11, 10, 0]),
        ),
        kv(&a("rope.freq_base"), f(10_000_000.0)),
        kv(&a("ssm.conv_kernel"), u(SSM_CONV)),
        kv(&a("ssm.state_size"), u(SSM_STATE)),
        kv(&a("ssm.group_count"), u(SSM_GROUPS)),
        kv(&a("ssm.time_step_rank"), u(SSM_DT_RANK)),
        kv(&a("ssm.inner_size"), u(SSM_INNER)),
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

fn tensors(seed: u64) -> Vec<(GgufTensorMeta, Vec<u8>)> {
    use dims::*;
    let mut rng = Xorshift::new(seed);
    let mut out = Vec::new();
    let mut push =
        |name: String, dims: Vec<u64>, fill: Fill| push_f32(&mut out, &mut rng, name, dims, fill);

    let hc_dim = HC * N_EMBD;
    push(
        "token_embd.weight".into(),
        d(&[N_EMBD, N_VOCAB]),
        Fill::Random,
    );
    push("output.weight".into(), d(&[N_EMBD, N_VOCAB]), Fill::Random);
    push("output_hc_norm.weight".into(), d(&[hc_dim]), Fill::Ones);
    push(
        "output_hc_down.weight".into(),
        d(&[hc_dim, HC_LOW_RANK]),
        Fill::Random,
    );
    push(
        "output_hc_up.weight".into(),
        d(&[HC_LOW_RANK, hc_dim]),
        Fill::Random,
    );
    // GDN: key_dim = state × groups, value_dim = state × rank (= inner).
    let key_dim = SSM_STATE * SSM_GROUPS;
    let conv_dim = key_dim * 2 + SSM_INNER;
    for l in 0..N_LAYER {
        let mut t = |s: &str, dims: &[u32], fill| push(format!("blk.{l}.{s}"), d(dims), fill);
        for m in ["attn", "ffn"] {
            t(&format!("hc_{m}_norm.weight"), &[hc_dim], Fill::Ones);
            t(
                &format!("hc_{m}_down_inject.weight"),
                &[hc_dim, HC_LOW_RANK + HC],
                Fill::Random,
            );
            t(
                &format!("hc_{m}_up.weight"),
                &[HC_LOW_RANK, hc_dim],
                Fill::Random,
            );
        }
        if is_recurrent(l) {
            t(
                "attn_qkv_gate.weight",
                &[N_EMBD, conv_dim + SSM_INNER],
                Fill::Random,
            );
            t("ssm_conv1d.weight", &[SSM_CONV, conv_dim], Fill::Random);
            t("ssm_dt.bias", &[SSM_DT_RANK], Fill::Random);
            t("ssm_a", &[SSM_DT_RANK], Fill::Random);
            t(
                "ssm_beta_alpha.weight",
                &[N_EMBD, 2 * SSM_DT_RANK],
                Fill::Random,
            );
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
            t(
                "indexer.q_proj.weight",
                &[N_EMBD, IDX_HEADS * IDX_DIM],
                Fill::Random,
            );
            t("indexer.k_proj.weight", &[N_EMBD, IDX_DIM], Fill::Random);
            t("indexer.q_norm.weight", &[IDX_DIM], Fill::Ones);
            t("indexer.k_norm.weight", &[IDX_DIM], Fill::Ones);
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

    fn names() -> Vec<String> {
        let mut f = std::fs::File::open(cached_fixture()).unwrap();
        golem_gguf::tensor_entries(&mut f)
            .unwrap()
            .into_iter()
            .map(|e| e.name)
            .collect()
    }

    #[test]
    fn single_file_qwen4exp_all_layers_live() {
        let mut f = std::fs::File::open(cached_fixture()).unwrap();
        let kvs = golem_gguf::read_kvs(&mut f).unwrap();
        assert_eq!(
            golem_gguf::kv_str(&kvs, "general.architecture"),
            Some("qwen4exp")
        );
        assert_eq!(golem_gguf::live_layers(&kvs).unwrap(), 0..dims::N_LAYER);
    }

    #[test]
    fn carries_merged_weights_and_indexer() {
        let names = names();
        for l in 0..dims::N_LAYER {
            let has = |s: &str| names.contains(&format!("blk.{l}.{s}.weight"));
            let gdn = is_recurrent(l);
            assert!(has("hc_attn_down_inject") && has("hc_ffn_down_inject"));
            assert!(!has("hc_attn_down") && !has("hc_attn_inject"));
            assert_eq!(has("attn_qkv_gate"), gdn, "blk.{l}");
            assert_eq!(has("ssm_beta_alpha"), gdn, "blk.{l}");
            assert_eq!(has("indexer.k_proj"), !gdn, "blk.{l}");
        }
        let experts = names
            .iter()
            .filter(|n| ExpertKind::from_tensor_name(n).is_some())
            .count();
        assert_eq!(experts, 4 * 3);
    }
}
