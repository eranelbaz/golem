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

    #[cfg(test)]
    fn sample(&self) -> crate::Sample {
        use golem_gguf::KvVal::{Int, IntArr};
        // 45 layers, every 4th an MLA layer, the others KDA.
        let heads = (0..45).map(|i| u64::from(i % 4 == 3)).collect();
        let extra = &[
            ("attention.head_count", Int(64)),
            ("attention.head_count_kv", IntArr(heads)),
            ("attention.key_length", Int(512)),
            ("attention.key_length_mla", Int(192)),
            ("attention.indexer.key_length", Int(128)),
            ("attention.indexer.kpool", Int(4)),
            ("attention.indexer.top_k", Int(2048)),
            ("kda.head_dim", Int(128)),
            ("ssm.conv_kernel", Int(4)),
        ];
        let f16 = StateTerms {
            kv_per_token: 19_712,
            rs_bytes: 152_633_344,
            sparse_attn_layers: 11,
            dense_below_ctx: 2_052,
        };
        crate::Sample {
            kvs: crate::tests::kvs("glm5next", extra),
            n_layer: 45,
            f16,
            quantized: (
                crate::KvCacheType::Q8_0,
                StateTerms {
                    kv_per_token: 14_432,
                    ..f16
                },
            ),
        }
    }
}
