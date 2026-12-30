use crate::{Header, Model, ModelError, StateTerms, hybrid};

/// Qwen3-Next, Qwen3.5 and Qwen3.6.
pub(crate) struct Qwen35;

impl Model for Qwen35 {
    fn name(&self) -> &'static str {
        "Qwen3.5"
    }

    fn gguf_archs(&self) -> &'static [&'static str] {
        &["qwen35moe", "qwen35", "qwen3next"]
    }

    fn exl3_type(&self) -> Option<&'static str> {
        None
    }

    fn exl3_template(&self) -> Option<&'static str> {
        None
    }

    /// `head_count_kv` is zeroed from `recurrent_layers` /
    /// `full_attention_interval`, Mamba-shaped gated-delta-net state; target
    /// Qwen3.6-35B-A3B 30 × 548,864 × 4 B = 62.8 MiB.
    fn state(&self, h: &Header<'_>) -> Result<StateTerms, ModelError> {
        let heads_kv = hybrid::interval_heads_kv(h)?;
        let lengths = hybrid::kv_lengths(h)?;
        let indexer = hybrid::pooling_indexer(h, h.type_k);
        let rs_len = hybrid::gated_delta_state(h, &heads_kv)?;
        hybrid::terms(h, &heads_kv, lengths, &indexer, rs_len)
    }
}
