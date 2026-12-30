use golem_gguf::arch_kv_int_arr;

use crate::hybrid::{self, Indexer, RS_ELEM};
use crate::{Header, Model, ModelError, StateTerms};

/// Qwen4: Qwen3.5's layers with an indexer and PLE.
pub(crate) struct Qwen4;

impl Model for Qwen4 {
    fn name(&self) -> &'static str {
        "Qwen4"
    }

    fn gguf_archs(&self) -> &'static [&'static str] {
        &["qwen4exp"]
    }

    fn exl3_type(&self) -> Option<&'static str> {
        Some("qwen4_moe")
    }

    /// The folder has a Python encoder instead of a template; this is the one
    /// its GGUF files carry, which renders the same prompts.
    fn exl3_template(&self) -> Option<&'static str> {
        Some(include_str!(
            "../../golem-engine/tests/fixtures/qwen4-35b-a3b.jinja"
        ))
    }

    fn state(&self, h: &Header<'_>) -> Result<StateTerms, ModelError> {
        let heads_kv = hybrid::interval_heads_kv(h)?;
        let lengths = hybrid::kv_lengths(h)?;
        let indexer = indexer(h)?;
        let rs_len = hybrid::gated_delta_state(h, &heads_kv)?;
        let mut s = hybrid::terms(h, &heads_kv, lengths, &indexer, rs_len)?;
        s.rs_bytes = s.rs_bytes.saturating_add(ple_bytes(h));
        Ok(s)
    }
}

/// Pools indexer keys by the compress ratio and caches `raw key | pooled key`
/// per cell (llama-memory-hybrid-idx.cpp).
fn indexer(h: &Header<'_>) -> Result<Indexer, ModelError> {
    let ratios = arch_kv_int_arr(h.kvs, "attention.compress_ratios").unwrap_or_default();
    let kpool = ratios.iter().copied().max().unwrap_or(0);
    if ratios.iter().any(|&r| r != 0 && r != kpool) {
        return Err(ModelError(
            "qwen4exp attention.compress_ratios mix non-zero ratios".into(),
        ));
    }
    Ok(if kpool > 0 {
        Indexer {
            kpool,
            heads: 2,
            cache_type: h.type_k,
        }
    } else {
        hybrid::pooling_indexer(h, h.type_k)
    })
}

/// PLE layers also carry a conv history of (kernel - 1) * ngram * hc * n_embd
/// f32 (llama_hparams::ple_conv_state).
fn ple_bytes(h: &Header<'_>) -> u64 {
    if h.opt("ple.heads_per_ngram") == 0 {
        return 0;
    }
    let ple_layers = arch_kv_int_arr(h.kvs, "ple.layers").map_or(0, |l| l.len());
    let state = h
        .opt("ple.conv_kernel")
        .saturating_sub(1)
        .saturating_mul(h.opt("ple.ngram_size"))
        .saturating_mul(h.opt("hyper_connection.count"))
        .saturating_mul(h.opt("embedding_length"));
    state
        .saturating_mul(ple_layers as u64)
        .saturating_mul(RS_ELEM)
}
