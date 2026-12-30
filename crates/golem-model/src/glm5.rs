use crate::{Header, KvCacheType, Model, ModelError, StateTerms, hybrid};

/// GLM-5.3-Flash.
pub(crate) struct Glm5;

impl Model for Glm5 {
    fn name(&self) -> &'static str {
        "GLM-5"
    }

    fn gguf_archs(&self) -> &'static [&'static str] {
        &["glm5next"]
    }

    fn exl3_type(&self) -> Option<&'static str> {
        Some("glm5_next")
    }

    /// The folder's needs a filter llama.cpp's jinja lacks, which breaks tool
    /// calls; this is the one its GGUF files carry.
    fn exl3_template(&self) -> Option<&'static str> {
        Some(include_str!(
            "../../golem-engine/tests/fixtures/glm-5.3-flash.jinja"
        ))
    }

    /// `head_count_kv == 0` marks a recurrent (KDA) layer. Target, 11 MLA
    /// layers × (512 K + 3 × 128 indexer): f16 19,712 B/token; q8_0
    /// 11 × (16 × 34 + 384 × 2) = 14,432 B/token, matching llama's logged
    /// 748 + 1,056 MiB at 131,072 cells.
    fn state(&self, h: &Header<'_>) -> Result<StateTerms, ModelError> {
        let heads_kv = hybrid::heads_kv(h)?;
        let lengths = hybrid::kv_lengths(h)?;
        // The indexer cache also holds the compressor gates, so the vendor
        // keeps it f16 under a quantized K (llama-model.cpp).
        let type_idx = if h.type_k.is_quantized() {
            KvCacheType::F16
        } else {
            h.type_k
        };
        let indexer = hybrid::pooling_indexer(h, type_idx);
        let rs_len = hybrid::kda_state(h, &heads_kv)?;
        hybrid::terms(h, &heads_kv, lengths, &indexer, rs_len)
    }
}
