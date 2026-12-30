use golem_gguf::{arch_kv_int_arr, arch_kv_per_layer};

use crate::{Header, Model, ModelError, StateTerms, hp_u32};

/// DeepSeek-V4.1.
pub(crate) struct DeepSeek41;

impl Model for DeepSeek41 {
    fn name(&self) -> &'static str {
        "DeepSeek-V4.1"
    }

    fn gguf_archs(&self) -> &'static [&'static str] {
        &["deepseek41"]
    }

    fn exl3_type(&self) -> Option<&'static str> {
        Some("deepseek_v41")
    }

    /// The folder's uses `**`, which llama.cpp's jinja cannot run; this is
    /// release 1214's, as the EXL3 weights.
    fn exl3_template(&self) -> Option<&'static str> {
        Some(include_str!(
            "../../golem-engine/tests/fixtures/deepseek-v4.1-flash-1214.jinja"
        ))
    }

    /// llama-kv-cache-dsv4.cpp, single device so no mirrors:
    /// the raw K cache is all-SWA, `pad256(n_swa + n_ubatch)` rows per layer
    /// (llama-kv-cache-iswa.cpp), priced into `rs_bytes` at the engine's
    /// default prefill ubatch 2048 (each further 1,024 rows adds
    /// 40 × 1,024 × 544 B = 22.3 MB at q8_0); only KV-source layers own
    /// compressed rows, `key_length + indexer.key_length` wide, one per
    /// `ratio` tokens. Target, f16: raw 40 × 2,304 × 1,024 = 94,371,840 B;
    /// sources 2/8/14 (ratio 2) + 20 (ratio 1) → 3 × 640 + 1,280 =
    /// 3,200 B/token.
    fn state(&self, h: &Header<'_>) -> Result<StateTerms, ModelError> {
        const PRICED_UBATCH: u64 = 2048;
        let k_len = u64::from(hp_u32(h.kvs, "attention.key_length")?);
        let comp_len = k_len + u64::from(hp_u32(h.kvs, "attention.indexer.key_length")?);
        let ratios = arch_kv_per_layer(h.kvs, "attention.compress_ratios", h.n_layer)
            .ok_or_else(|| ModelError("missing attention.compress_ratios".into()))?;
        let sources = arch_kv_int_arr(h.kvs, "attention.kv_source_layers")
            .ok_or_else(|| ModelError("missing attention.kv_source_layers".into()))?;
        let n_swa = h.opt("attention.sliding_window");
        let swa_rows = (n_swa + PRICED_UBATCH).next_multiple_of(256);
        let mut s = StateTerms {
            rs_bytes: h.n_layer as u64 * swa_rows * h.type_k.row_bytes(k_len)?,
            ..StateTerms::default()
        };
        for &il in sources {
            match ratios.get(il as usize) {
                Some(&r) if r > 0 => {
                    s.sparse_attn_layers += 1;
                    s.kv_per_token += h.type_k.row_bytes(comp_len)? / r;
                }
                _ => {
                    return Err(ModelError(format!(
                        "kv source layer {il} has no compress ratio"
                    )));
                }
            }
        }
        Ok(s)
    }

    #[cfg(test)]
    fn sample(&self) -> crate::Sample {
        use golem_gguf::KvVal::{Int, IntArr};
        // DeepSeek-V4.1-Flash.
        let mut ratios = vec![0, 0];
        ratios.extend([2; 18]);
        ratios.extend([1; 20]);
        let extra = &[
            ("attention.key_length", Int(512)),
            ("attention.indexer.key_length", Int(128)),
            ("attention.sliding_window", Int(128)),
            ("attention.compress_ratios", IntArr(ratios)),
            ("attention.kv_source_layers", IntArr(vec![2, 8, 14, 20])),
        ];
        let f16 = StateTerms {
            kv_per_token: 3_200,
            rs_bytes: 94_371_840,
            sparse_attn_layers: 4,
            dense_below_ctx: 0,
        };
        crate::Sample {
            kvs: crate::tests::kvs("deepseek41", extra),
            n_layer: 40,
            f16,
            quantized: (
                crate::KvCacheType::Q8_0,
                StateTerms {
                    kv_per_token: 1_700,
                    rs_bytes: 50_135_040,
                    ..f16
                },
            ),
        }
    }
}
