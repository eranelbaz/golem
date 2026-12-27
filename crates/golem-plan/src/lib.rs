//! Offline VRAM/RAM/disk estimation shared by CLI and runtime (tech design §10).
//!
//! Every figure derives from the GGUF header; no model tables.

use std::fs::File;
use std::path::Path;

use golem_gguf::{
    KvVal, arch_kv_int, arch_kv_per_layer, blk_of, ggml_row_bytes, is_exl3, kv_int, live_layers,
    read_kvs, shard_path, tensor_entries,
};
use serde::Serialize;

/// Bytes per element of the recurrent-state types `type_r`/`type_s` (f32).
const RS_ELEM: u64 = 4;

/// KV cache element type (`llama_context_params::type_k`/`type_v`); the set
/// llama.cpp's `--cache-type-k/v` accepts (common/arg.cpp `kv_cache_types`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KvCacheType {
    /// 32-bit float.
    F32,
    /// 16-bit float (llama.cpp's default).
    #[default]
    F16,
    /// bfloat16.
    Bf16,
    /// 8-bit quant, block 32.
    Q8_0,
    /// 4-bit quant, block 32.
    Q4_0,
    /// 4-bit quant with minimum, block 32.
    Q4_1,
    /// 4-bit non-linear quant, block 32.
    Iq4Nl,
    /// 5-bit quant, block 32.
    Q5_0,
    /// 5-bit quant with minimum, block 32.
    Q5_1,
}

impl KvCacheType {
    const ALL: [Self; 9] = [
        Self::F32,
        Self::F16,
        Self::Bf16,
        Self::Q8_0,
        Self::Q4_0,
        Self::Q4_1,
        Self::Iq4Nl,
        Self::Q5_0,
        Self::Q5_1,
    ];

    /// ggml type name (`ggml_type_name`).
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Q8_0 => "q8_0",
            Self::Q4_0 => "q4_0",
            Self::Q4_1 => "q4_1",
            Self::Iq4Nl => "iq4_nl",
            Self::Q5_0 => "q5_0",
            Self::Q5_1 => "q5_1",
        }
    }

    /// GGML type tag (ggml.h `GGML_TYPE_*`).
    #[must_use]
    pub fn ggml_type(self) -> u32 {
        match self {
            Self::F32 => golem_gguf::GGML_TYPE_F32,
            Self::F16 => golem_gguf::GGML_TYPE_F16,
            Self::Bf16 => golem_gguf::GGML_TYPE_BF16,
            Self::Q8_0 => golem_gguf::GGML_TYPE_Q8_0,
            Self::Q4_0 => golem_gguf::GGML_TYPE_Q4_0,
            Self::Q4_1 => golem_gguf::GGML_TYPE_Q4_1,
            Self::Iq4Nl => golem_gguf::GGML_TYPE_IQ4_NL,
            Self::Q5_0 => golem_gguf::GGML_TYPE_Q5_0,
            Self::Q5_1 => golem_gguf::GGML_TYPE_Q5_1,
        }
    }

    fn is_quantized(self) -> bool {
        !matches!(self, Self::F32 | Self::F16 | Self::Bf16)
    }

    /// Bytes of one cached row of `n` elements; `None` when `n` is not a
    /// multiple of the block (llama refuses such a cache at context init).
    fn row_bytes(self, n: u64) -> Option<u64> {
        ggml_row_bytes(self.ggml_type(), n)
    }
}

impl std::fmt::Display for KvCacheType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The `k/v` pair as logged, registered and saved in a profile (e.g.
/// `q8_0/f16`).
#[must_use]
pub fn kv_cache_types(type_k: KvCacheType, type_v: KvCacheType) -> String {
    format!("{type_k}/{type_v}")
}

impl std::str::FromStr for KvCacheType {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Self::ALL
            .into_iter()
            .find(|t| t.name() == s)
            .ok_or_else(|| {
                let all: Vec<_> = Self::ALL.iter().map(|t| t.name()).collect();
                format!("want one of {}, got {s:?}", all.join(", "))
            })
    }
}

/// Loader + activations host overhead (§10, starts at 2 GiB until measured).
pub const HOST_OVERHEAD: u64 = 2 << 30;

/// A `ModelFacts` / plan failure.
#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    /// GGUF parse failure.
    #[error("{path}: {source}")]
    Gguf {
        /// Offending shard.
        path: std::path::PathBuf,
        /// Parse error.
        source: golem_gguf::Error,
    },
    /// Header is parseable but lacks or contradicts a needed fact.
    #[error("{0}")]
    Invalid(String),
}

/// Input-embedding tensor; llama keeps it on the CPU, so it is not VRAM.
pub const TOKEN_EMBD: &str = "token_embd.weight";

/// deepseek41 Engram table (`LLM_TENSOR_LAYER_INPUT`, `TENSOR_READ_LAZY`):
/// host mmap, row-gathered per token, so neither VRAM nor pool RAM. Target
/// UD-Q2_K_XL: 135,172,021,600 B Q5_K.
pub const PER_LAYER_TOKEN_EMBD: &str = "per_layer_token_embd.weight";

/// Header-derived model facts the memory model needs (§10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ModelFacts {
    /// Non-expert VRAM weight bytes, shared experts included; excludes
    /// `token_embd.weight` (llama keeps the input layer on the CPU).
    pub t_ne: u64,
    /// Shared-expert bytes (a sub-line of `t_ne`, never added twice).
    pub shexp: u64,
    /// Routed experts per layer.
    pub n_expert: u32,
    /// Routed experts per token (`expert_used_count`).
    pub top_k: u32,
    /// Live layers carrying routed-expert planes.
    pub expert_layers: u32,
    /// Index of the first block carrying routed-expert planes (the dense
    /// lead length).
    pub first_expert_block: u32,
    /// Largest per-expert plane stride (bytes of one expert in one plane).
    pub max_plane_stride: u64,
    /// Σ routed-expert plane bytes over live layers.
    pub expert_bytes_total: u64,
    /// KV bytes per token per sequence, attention layers only, at the
    /// cache types the facts were read for ([`Self::from_gguf_kv`]).
    pub kv_per_token: u64,
    /// Recurrent-state bytes per sequence (constant in ctx).
    pub rs_bytes: u64,
    /// Live attention (non-recurrent) layers.
    pub sparse_attn_layers: u32,
    /// ctx below which llama skips indexer scoring (`n_ctx > top_k + kpool
    /// − 1`) and attention runs dense; 0 without an indexer.
    pub dense_below_ctx: u32,
    /// Widest input of an EXL3 expert plane; 0 without EXL3 experts.
    pub exl3_k_max: u32,
}

impl ModelFacts {
    /// Reads every shard's tensor table through the one GGUF reader; experts
    /// are classified by the shared matcher ([`golem_gguf::TensorEntry::expert_kind`]).
    /// NextN/MTP blocks are skipped at load, so their tensors are not counted.
    ///
    /// # Errors
    /// Unreadable/corrupt shard, or missing hparams.
    pub fn from_gguf(path: &Path) -> Result<Self, PlanError> {
        Self::from_gguf_kv(path, KvCacheType::F16, KvCacheType::F16)
    }

    /// [`Self::from_gguf`] with `kv_per_token` priced at the `type_k` /
    /// `type_v` cache types.
    ///
    /// # Errors
    /// As [`Self::from_gguf`]; also a cache type llama would refuse (mixed
    /// types on an MLA model, a row not a multiple of the type's block).
    pub fn from_gguf_kv(
        path: &Path,
        type_k: KvCacheType,
        type_v: KvCacheType,
    ) -> Result<Self, PlanError> {
        let gguf = |p: &Path, e| PlanError::Gguf {
            path: p.to_path_buf(),
            source: e,
        };
        let open = |p: &Path| File::open(p).map_err(|e| gguf(p, e.into()));
        let mut f = open(path)?;
        let kvs = read_kvs(&mut f).map_err(|e| gguf(path, e))?;
        let live = live_layers(&kvs).map_err(|e| gguf(path, e))?;
        let count = kv_int(&kvs, "split.count").unwrap_or(1).max(1);

        let mut m = Self {
            t_ne: 0,
            shexp: 0,
            n_expert: hp_u32(&kvs, "expert_count")?,
            top_k: hp_u32(&kvs, "expert_used_count")?,
            expert_layers: 0,
            first_expert_block: 0,
            max_plane_stride: 0,
            expert_bytes_total: 0,
            kv_per_token: 0,
            rs_bytes: 0,
            sparse_attn_layers: 0,
            dense_below_ctx: 0,
            exl3_k_max: 0,
        };
        let mut expert_blk = vec![false; live.end as usize];
        for i in 0..count {
            let p = shard_path(path, i, count).map_err(|e| gguf(path, e.into()))?;
            for t in tensor_entries(&mut open(&p)?).map_err(|e| gguf(&p, e))? {
                let blk = blk_of(&t.name);
                if blk.is_some_and(|b| b >= live.end) {
                    continue;
                }
                let bytes = ggml_row_bytes(t.ggml_type, t.dims[0])
                    .and_then(|row| {
                        t.dims[1..]
                            .iter()
                            .try_fold(row, |a, &d| a.checked_mul(d.max(1)))
                    })
                    .ok_or_else(|| PlanError::Invalid(format!("{}: bad shape/type", t.name)))?;
                match (t.expert_kind(), blk) {
                    (Some(_), Some(b)) => {
                        expert_blk[b as usize] = true;
                        if is_exl3(t.ggml_type) {
                            let k = u32::try_from(t.dims[0]).unwrap_or(u32::MAX);
                            m.exl3_k_max = m.exl3_k_max.max(k);
                        }
                        m.expert_bytes_total += bytes;
                        m.max_plane_stride =
                            m.max_plane_stride.max(bytes / u64::from(m.n_expert.max(1)));
                    }
                    // llama pins the input embedding to the CPU (dev_input);
                    // never VRAM. Target: 674,037,760 B Q8_0.
                    _ if t.name == TOKEN_EMBD || t.name == PER_LAYER_TOKEN_EMBD => {}
                    _ => {
                        m.t_ne += bytes;
                        if t.name.contains("_shexp") {
                            m.shexp += bytes;
                        }
                    }
                }
            }
        }
        m.expert_layers = expert_blk.iter().filter(|&&b| b).count() as u32;
        m.first_expert_block = expert_blk.iter().position(|&b| b).unwrap_or(0) as u32;
        m.state_terms(&kvs, live.end as usize, type_k, type_v)?;
        Ok(m)
    }

    /// Device bytes one slab slot costs: one routed expert's planes in every
    /// expert layer. Target: 185,478,414,336 / 288 = 644,022,272 B.
    #[must_use]
    pub fn slab_bytes_per_expert(&self) -> u64 {
        self.expert_bytes_total
            .div_ceil(u64::from(self.n_expert.max(1)))
    }

    /// Smallest `device_expert_cache` whose [`device_cache_k`] reaches
    /// `top_k`. Target: 9 × 644 MB = 5.80 GB.
    #[must_use]
    pub fn min_device_expert_cache(&self) -> u64 {
        self.device_cache_bytes(u64::from(self.top_k))
    }

    /// `device_expert_cache` bytes of an explicit per-layer K: `(K + 1)`
    /// slots (one prefetch headroom); 0 for K = 0 (derived). Target, K = 8:
    /// 9 × 644,022,272 B = 5.4 GiB.
    #[must_use]
    pub fn device_cache_bytes(&self, k: u64) -> u64 {
        if k == 0 {
            0
        } else {
            (k + 1).saturating_mul(self.slab_bytes_per_expert())
        }
    }

    /// KV per token and recurrent-state bytes, mirroring the vendored
    /// llama.cpp allocation: `head_count_kv == 0` marks a recurrent (KDA)
    /// layer (glm5next); MLA caches K only; a pooling indexer caches 3 heads
    /// at `type_k` (f16 on glm5next under a quantized K). Target, 11 MLA
    /// layers × (512 K + 3 × 128 indexer): f16 19,712 B/token; q8_0
    /// 11 × (16 × 34 + 384 × 2) = 14,432 B/token, matching llama's logged
    /// 748 + 1,056 MiB at 131,072 cells. qwen35 family: `head_count_kv` is
    /// zeroed from `recurrent_layers` / `full_attention_interval`, Mamba-shaped
    /// gated-delta-net state; target Qwen3.6-35B-A3B 30 × 548,864 × 4 B =
    /// 62.8 MiB.
    fn state_terms(
        &mut self,
        kvs: &[(String, KvVal)],
        n_layer: usize,
        type_k: KvCacheType,
        type_v: KvCacheType,
    ) -> Result<(), PlanError> {
        if golem_gguf::kv_str(kvs, "general.architecture") == Some("deepseek41") {
            return self.dsv41_state_terms(kvs, n_layer, type_k);
        }
        let mut heads_kv = arch_kv_per_layer(kvs, "attention.head_count_kv", n_layer)
            .ok_or_else(|| PlanError::Invalid("missing attention.head_count_kv".into()))?;
        // qwen35 family (llama hparams is_recr): recurrent_layers wins, else
        // every interval-th layer is attention, interval defaulting to 4.
        let qwen35 = golem_gguf::kv_str(kvs, "general.architecture")
            .is_some_and(|a| matches!(a, "qwen35moe" | "qwen35" | "qwen3next" | "qwen4exp"));
        if qwen35 {
            let recr: Vec<bool> =
                match arch_kv_per_layer(kvs, "attention.recurrent_layers", n_layer) {
                    Some(v) => v.into_iter().map(|r| r != 0).collect(),
                    None if golem_gguf::arch_kv_int_arr(kvs, "attention.recurrent_layers")
                        .is_some() =>
                    {
                        return Err(PlanError::Invalid(format!(
                            "attention.recurrent_layers has fewer than {n_layer} entries"
                        )));
                    }
                    None => {
                        let iv = arch_kv_int(kvs, "full_attention_interval").unwrap_or(4);
                        if iv == 0 {
                            return Err(PlanError::Invalid("full_attention_interval is 0".into()));
                        }
                        (0..n_layer as u64)
                            .map(|i| !(i + 1).is_multiple_of(iv))
                            .collect()
                    }
                };
            for (h, r) in heads_kv.iter_mut().zip(recr) {
                if r {
                    *h = 0;
                }
            }
        }
        let opt = |k: &str| arch_kv_int(kvs, k).unwrap_or(0);
        let k_len = u64::from(hp_u32(kvs, "attention.key_length")?);
        let mla = opt("attention.key_length_mla") > 0;
        if mla && type_k != type_v {
            return Err(PlanError::Invalid(format!(
                "MLA model needs equal K and V cache types, got {type_k} / {type_v}"
            )));
        }
        let v_len = if mla {
            0
        } else {
            arch_kv_int(kvs, "attention.value_length").unwrap_or(k_len)
        };
        // qwen4exp pools indexer keys by its compress ratio and caches
        // `raw key | pooled key` per cell (llama-memory-hybrid-idx.cpp).
        let qwen4_ratios = golem_gguf::arch_kv_int_arr(kvs, "attention.compress_ratios")
            .filter(|_| golem_gguf::kv_str(kvs, "general.architecture") == Some("qwen4exp"))
            .unwrap_or_default();
        let qwen4_kpool = qwen4_ratios.iter().copied().max().unwrap_or(0);
        if qwen4_ratios.iter().any(|&r| r != 0 && r != qwen4_kpool) {
            return Err(PlanError::Invalid(
                "qwen4exp attention.compress_ratios mix non-zero ratios".into(),
            ));
        }
        let kpool = if qwen4_kpool > 0 {
            qwen4_kpool
        } else {
            opt("attention.indexer.kpool")
        };
        let idx_heads = if qwen4_kpool > 0 {
            2
        } else if kpool > 0 {
            3
        } else {
            1
        };
        let idx_len = opt("attention.indexer.key_length");
        // glm5next's indexer cache also holds the compressor gates, so the
        // vendor keeps it f16 under a quantized K (llama-model.cpp). The
        // arch match folds '-' like llm_arch_from_string ("glm5-next").
        let glm5next = golem_gguf::kv_str(kvs, "general.architecture")
            .is_some_and(|a| a.replace('-', "") == "glm5next");
        let type_idx = if glm5next && type_k.is_quantized() {
            KvCacheType::F16
        } else {
            type_k
        };
        self.dense_below_ctx = if kpool > 0 {
            u32::try_from(opt("attention.indexer.top_k") + kpool).unwrap_or(u32::MAX)
        } else {
            0
        };
        let (conv, ssm) = if qwen35 && heads_kv.contains(&0) {
            // Gated delta net, Mamba-shaped state (llama-hparams n_embd_r/n_embd_s).
            let (inner, state, groups, rank) = (
                opt("ssm.inner_size"),
                opt("ssm.state_size"),
                opt("ssm.group_count"),
                opt("ssm.time_step_rank"),
            );
            if inner == 0
                || state == 0
                || groups == 0
                || inner != state * rank
                || !rank.is_multiple_of(groups)
            {
                return Err(PlanError::Invalid(format!(
                    "inconsistent ssm dims: inner {inner}, state {state}, groups {groups}, rank {rank}"
                )));
            }
            (
                opt("ssm.conv_kernel").saturating_sub(1) * (inner + 2 * groups * state),
                state * inner,
            )
        } else {
            let d_inner = opt("attention.head_count") * opt("kda.head_dim");
            if d_inner == 0 && heads_kv.contains(&0) {
                return Err(PlanError::Invalid(
                    "recurrent layers without kda.head_dim".into(),
                ));
            }
            (
                3 * opt("ssm.conv_kernel").saturating_sub(1) * d_inner,
                opt("kda.head_dim") * d_inner,
            )
        };
        let row = |t: KvCacheType, n: u64| {
            t.row_bytes(n).ok_or_else(|| {
                PlanError::Invalid(format!(
                    "{t} KV cache: head length {n} is not a multiple of the type's block"
                ))
            })
        };
        // qwen4exp PLE layers also carry a conv history of
        // (kernel - 1) * ngram * hc * n_embd f32 (llama_hparams::ple_conv_state).
        if golem_gguf::kv_str(kvs, "general.architecture") == Some("qwen4exp")
            && opt("ple.heads_per_ngram") > 0
        {
            let ple_layers = golem_gguf::arch_kv_int_arr(kvs, "ple.layers").map_or(0, |l| l.len());
            let state = opt("ple.conv_kernel")
                .saturating_sub(1)
                .saturating_mul(opt("ple.ngram_size"))
                .saturating_mul(opt("hyper_connection.count"))
                .saturating_mul(opt("embedding_length"));
            self.rs_bytes = self.rs_bytes.saturating_add(
                state
                    .saturating_mul(ple_layers as u64)
                    .saturating_mul(RS_ELEM),
            );
        }
        for &h in &heads_kv {
            if h == 0 {
                self.rs_bytes += (conv + ssm) * RS_ELEM;
            } else {
                self.sparse_attn_layers += 1;
                self.kv_per_token += h * (row(type_k, k_len)? + row(type_v, v_len)?)
                    + idx_heads * row(type_idx, idx_len)?;
            }
        }
        Ok(())
    }

    /// deepseek41 (llama-kv-cache-dsv4.cpp, single device so no mirrors):
    /// the raw K cache is all-SWA, `pad256(n_swa + n_ubatch)` rows per layer
    /// (llama-kv-cache-iswa.cpp), priced into `rs_bytes` at the engine's
    /// default prefill ubatch 2048 (each further 1,024 rows adds
    /// 40 × 1,024 × 544 B = 22.3 MB at q8_0); only KV-source layers own
    /// compressed rows, `key_length + indexer.key_length` wide, one per
    /// `ratio` tokens. Target, f16: raw 40 × 2,304 × 1,024 = 94,371,840 B;
    /// sources 2/8/14 (ratio 2) + 20 (ratio 1) → 3 × 640 + 1,280 =
    /// 3,200 B/token.
    fn dsv41_state_terms(
        &mut self,
        kvs: &[(String, KvVal)],
        n_layer: usize,
        type_k: KvCacheType,
    ) -> Result<(), PlanError> {
        const PRICED_UBATCH: u64 = 2048;
        let k_len = u64::from(hp_u32(kvs, "attention.key_length")?);
        let comp_len = k_len + u64::from(hp_u32(kvs, "attention.indexer.key_length")?);
        let ratios = arch_kv_per_layer(kvs, "attention.compress_ratios", n_layer)
            .ok_or_else(|| PlanError::Invalid("missing attention.compress_ratios".into()))?;
        let sources = golem_gguf::arch_kv_int_arr(kvs, "attention.kv_source_layers")
            .ok_or_else(|| PlanError::Invalid("missing attention.kv_source_layers".into()))?;
        let row = |n: u64| {
            type_k.row_bytes(n).ok_or_else(|| {
                PlanError::Invalid(format!(
                    "{type_k} KV cache: head length {n} is not a multiple of the type's block"
                ))
            })
        };
        let n_swa = arch_kv_int(kvs, "attention.sliding_window").unwrap_or(0);
        let swa_rows = (n_swa + PRICED_UBATCH).next_multiple_of(256);
        self.rs_bytes += n_layer as u64 * swa_rows * row(k_len)?;
        for &il in sources {
            match ratios.get(il as usize) {
                Some(&r) if r > 0 => {
                    self.sparse_attn_layers += 1;
                    self.kv_per_token += row(comp_len)? / r;
                }
                _ => {
                    return Err(PlanError::Invalid(format!(
                        "kv source layer {il} has no compress ratio"
                    )));
                }
            }
        }
        Ok(())
    }
}

fn hp_u32(kvs: &[(String, KvVal)], suffix: &str) -> Result<u32, PlanError> {
    arch_kv_int(kvs, suffix)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| PlanError::Invalid(format!("missing or invalid {suffix}")))
}

/// The machine a plan is checked against.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Machine {
    /// Device VRAM.
    pub vram_total: u64,
    /// Physical RAM.
    pub ram_total: u64,
    /// Currently available RAM.
    pub ram_free: u64,
    /// Combined ROCm overhead (2.64 GiB measured, m0-notes).
    pub rocm_overhead: u64,
}

/// Prefill workspace model, fitted from the measured T8 sweep on gfx1100
/// (docs/baselines/m4.6-plan-t8.md). The compute buffer is a floor or a
/// per-ubatch-token slope that grows with ctx, hence max.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct WsModel {
    /// Floor (small ubatch).
    pub base: u64,
    /// Bytes per ubatch token at ctx 0.
    pub per_ubatch_token: u64,
    /// Bytes per ubatch token at ctx 0 below [`ModelFacts::dense_below_ctx`].
    pub dense_per_ubatch_token: u64,
    /// Bytes per ubatch × ctx token added to the per-ubatch-token slope.
    pub per_ubatch_ctx_token: u64,
    /// Bytes per ubatch × ctx token of the score buffers; overtakes the
    /// linear slope at large ctx.
    pub score_per_ubatch_ctx_token: u64,
}

impl WsModel {
    /// Workspace bytes at this ctx × ubatch: `max(base, ubatch·max(b +
    /// a·ctx, c·ctx))`, with the dense slope for `b` when
    /// `ctx < dense_below_ctx`.
    #[must_use]
    pub fn bytes(&self, ctx: u32, ubatch: u32, dense_below_ctx: u32) -> u64 {
        let ctx = u64::from(ctx);
        let b = if ctx < u64::from(dense_below_ctx) {
            self.dense_per_ubatch_token
        } else {
            self.per_ubatch_token
        };
        let b = b
            .saturating_add(self.per_ubatch_ctx_token.saturating_mul(ctx))
            .max(self.score_per_ubatch_ctx_token.saturating_mul(ctx));
        self.base.max(b.saturating_mul(u64::from(ubatch)))
    }
}

/// Scratch of the largest EXL3 expert matmul: the rotated input as F32, one
/// row per routed (token, expert), plus the device pool's 5% margin. Target,
/// ubatch 2048: 2048 × 8 × 4096 × 4 B × 1.05 = 281,857,229 B. The op measured
/// 289,406,976 B there and 564,133,888 B at 4096 (RX 7900 XTX): up to 7.5 MB
/// more for its routing table, 2 MiB rounding and first use, hence the 8 MiB.
#[must_use]
pub fn exl3_scratch_bytes(m: &ModelFacts, ubatch: u32) -> u64 {
    if m.exl3_k_max == 0 {
        return 0;
    }
    let rows = u64::from(ubatch) * u64::from(m.top_k);
    let bytes = rows.saturating_mul(u64::from(m.exl3_k_max) * 4);
    bytes
        .saturating_mul(21)
        .div_ceil(20)
        .saturating_add(8 << 20)
}

/// Fitted on RX 7900 XTX, GLM-5.3-Flash UD-IQ3_XXS, flash attention on, KV
/// q8_0 (§12, T8, 26 points, ctx 2048–131072 × ubatch 512–4096): llama's
/// buffer is ubatch-linear at every ctx, ≈ 704 KB per ubatch token at ctx
/// 2048 rising ≈ 2.6 B per ctx token to 864 KB at ctx 65536; at 131072 the
/// ubatch × ctx score buffers take over (1.20 MB = 9.2 × 131072). Fit:
/// b 699 500 + 3·ctx, c 9 → every point within −40 / +127 MiB. Dense slope
/// unchanged (indexer skipped below ctx 2052; 701 445 B/token at ctx 2048).
/// Floor 320 MiB is under every measured point (≥ 344 MiB at ubatch 512).
pub const WS_MEASURED: WsModel = WsModel {
    base: 320 << 20,
    per_ubatch_token: 699_500,
    dense_per_ubatch_token: 701_445,
    per_ubatch_ctx_token: 3,
    score_per_ubatch_ctx_token: 9,
};

/// The T8 measured compute-buffer points (ctx, ubatch, bytes).
#[cfg(test)]
const T8_MEASURED: [(u32, u32, u64); 26] = [
    (131_072, 512, 617_663_693),
    (131_072, 1_024, 1_230_912_881),
    (131_072, 2_048, 2_457_411_256),
    (65_536, 512, 444_061_450),
    (65_536, 1_024, 885_857_976),
    (65_536, 2_048, 1_769_472_000),
    (65_536, 4_096, 3_536_679_076),
    (32_768, 512, 401_038_377),
    (32_768, 1_024, 800_891_863),
    (32_768, 2_048, 1_600_609_321),
    (32_768, 4_096, 3_200_054_723),
    (16_384, 512, 379_521_597),
    (16_384, 1_024, 758_414_049),
    (16_384, 2_048, 1_516_188_467),
    (16_384, 4_096, 3_031_737_303),
    (8_192, 512, 368_763_208),
    (8_192, 1_024, 737_169_900),
    (8_192, 2_048, 1_473_972_797),
    (8_192, 4_096, 2_947_589_079),
    (4_096, 512, 363_384_013),
    (4_096, 1_024, 726_547_825),
    (4_096, 2_048, 1_452_864_963),
    (4_096, 4_096, 2_905_509_724),
    (2_048, 512, 360_699_658),
    (2_048, 1_024, 721_242_030),
    (2_048, 2_048, 1_442_316_288),
];

/// Fit regression: `WS_MEASURED` reproduces every T8 point within 128 MiB.
#[test]
fn ws_fitted_model_matches_t8_points() {
    for (ctx, ub, actual) in T8_MEASURED {
        let pred = WS_MEASURED.bytes(ctx, ub, 2_052);
        assert!(
            pred.abs_diff(actual) <= 128 << 20,
            "ctx {ctx} ubatch {ub}: predicted {pred}, actual {actual}"
        );
    }
}

/// Combined ROCm overhead on gfx1100, measured in M0 (2.64 GiB, m0-notes).
pub const ROCM_OVERHEAD: u64 = 2_834_678_415;

/// Part of [`ROCM_OVERHEAD`] each session allocates and frees, outside every
/// llama-logged buffer: ggml's legacy HIP scratch pool (VMM off; 320–359 MB
/// peak measured) plus runtime workspaces. Measured on gfx1100 as T8 actual
/// minus every logged term: 414–564 MiB over 20 points, ubatch 256–4096,
/// ctx 8192–131072 (UD-IQ3_XXS); 544 MiB is the ubatch-≥-512 max short of
/// the one 563 MiB outlier, inside T8's 256 MiB under-prediction bound. The
/// remainder is the one-time HIP context that a before/after
/// `hipMemGetInfo` does not see.
pub const ROCM_SESSION_OVERHEAD: u64 = 544 << 20;
const _: () = assert!(ROCM_SESSION_OVERHEAD < ROCM_OVERHEAD);

/// Default [`PlanInput::vram_reserve`]: `max(1.5 GiB, 6 % of device total)`.
/// Target, 23.98 GiB card: 6 % = 1.44 GiB, so 1.5 GiB. The 0.92-frac crash
/// (#168) left 0.55 GiB for every other client.
#[must_use]
pub fn default_vram_reserve(device_total: u64) -> u64 {
    (3u64 << 29).max(device_total / 100 * 6)
}

/// Per-layer device-slab experts `budget` bytes hold: `⌊budget / slab⌋ − 1`
/// (ruling R3). Shared by the plan's feasibility and the engine's derived K.
#[must_use]
pub fn device_cache_k(budget: u64, slab_bytes_per_expert: u64) -> u64 {
    (budget / slab_bytes_per_expert.max(1)).saturating_sub(1)
}

/// Largest explicit K whose slab fits what the other VRAM terms leave on
/// `mach`: [`device_cache_k`] of the derived `device_expert_cache`. Target,
/// 23.9 GiB free at ctx 262k: K = 8 (9 × 644 MB = 5.4 GiB), against an
/// explicit K = 512 pricing 513 × 644 MB ≈ 307 GiB.
#[must_use]
pub fn max_device_cache_k(m: &ModelFacts, mach: &Machine, i: &PlanInput) -> u64 {
    let derived = PlanInput {
        vram_experts: 0,
        ..*i
    };
    let cache = vram_terms(m, mach, &derived)
        .iter()
        .find(|t| t.name == "device_expert_cache")
        .map_or(0, |t| t.bytes);
    device_cache_k(cache, m.slab_bytes_per_expert())
}

/// The K an explicit `k` runs at on `mach`: `k` when it fits, else the
/// largest K that does ([`max_device_cache_k`]); `Err(max)` when even
/// that is below `top_k` (a routed set larger than K aborts mid-decode).
/// `k = 0` (derived) → `Ok(0)`.
///
/// # Errors
/// `Err(max)` when `max < top_k`.
pub fn clamp_device_cache_k(
    m: &ModelFacts,
    mach: &Machine,
    i: &PlanInput,
    k: u64,
) -> Result<u64, u64> {
    if k == 0 {
        return Ok(0);
    }
    let max = max_device_cache_k(m, mach, i);
    match k {
        k if k <= max => Ok(k),
        _ if max >= u64::from(m.top_k) => Ok(max),
        _ => Err(max),
    }
}

/// Candidate `--prefill-ubatch` values, largest first.
const UBATCHES: [u32; 5] = [8192, 4096, 2048, 1024, 512];

/// Where routed-expert bytes live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ExpertResidency {
    /// RAM expert pool plus device expert cache; zero `ram_experts` means
    /// the §10 default pool.
    Pooled {
        /// Host expert-pool budget.
        ram_experts: u64,
    },
    /// Pool off: routed-expert bytes llama loads as ordinary VRAM tensors
    /// (offloaded layers not pinned to the CPU); no device expert cache or
    /// RAM pool.
    Resident(u64),
}

impl Default for ExpertResidency {
    fn default() -> Self {
        Self::Pooled { ram_experts: 0 }
    }
}

/// Plan knobs.
#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct PlanInput {
    /// Context length per sequence.
    pub ctx: u32,
    /// Concurrent sequences.
    pub parallel: u32,
    /// Context ubatch tokens (the streamed prefill ubatch; sizes `ws`).
    pub prefill_ubatch: u32,
    /// Prefill layer streaming enabled (§7.6).
    pub prefill_stream: bool,
    /// Device expert-cache budget; zero = whatever VRAM the other terms
    /// leave (the runtime's derived K).
    pub vram_experts: u64,
    /// Expert residency (pooled or resident).
    pub experts: ExpertResidency,
    /// State-snapshot cache budget (§7.1).
    pub snapshot_ram: u64,
    /// VRAM held back for other GPU clients (compositor, browsers) that grow
    /// after load; subtracted before the derived cache, so neither
    /// `vram_experts_frac` nor an explicit K can claim it.
    pub vram_reserve: u64,
    /// Exclusive-residency VRAM victim ring slots (§6.3 O10), each
    /// 3 × max plane stride; 0 = off.
    pub victim_ring_slots: u32,
    /// Workspace model.
    pub ws: WsModel,
}

/// One named line of a tier's budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Term {
    /// Stable term name (§10).
    pub name: &'static str,
    /// Bytes.
    pub bytes: u64,
}

/// A tier's sum; sub-lines (`parent.child`, e.g. `t_ne.shexp`) are already
/// inside their parent and never counted twice.
#[must_use]
pub fn total(terms: &[Term]) -> u64 {
    terms
        .iter()
        .filter(|t| !t.name.contains('.'))
        .map(|t| t.bytes)
        .sum()
}

/// The §10 verdict per tier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PlanReport {
    /// VRAM terms (§10 order).
    pub vram: Vec<Term>,
    /// RAM terms (§10 order).
    pub ram: Vec<Term>,
    /// `vram_total − Σ vram`.
    pub vram_headroom: i64,
    /// `ram_free − Σ ram`.
    pub ram_headroom: i64,
    /// [`ModelFacts::min_device_expert_cache`].
    pub min_device_expert_cache: u64,
    /// Both headrooms ≥ 0 and `device_expert_cache` ≥ its minimum.
    pub feasible: bool,
    /// When VRAM is over or the derived cache is below its minimum: the
    /// largest smaller candidate ubatch that fits, if any.
    pub largest_fitting_ubatch: Option<u32>,
}

impl PlanReport {
    /// The failing inequalities with actual numbers, e.g. `VRAM 25.1 GiB >
    /// 24.0 GiB; largest --prefill-ubatch that fits: 2048`; `None` when
    /// feasible.
    #[must_use]
    pub fn violation(&self) -> Option<String> {
        let gib = |b: u64| b as f64 / f64::from(1u32 << 30);
        let cap = |t: &[Term], h: i64| total(t).saturating_add_signed(h);
        let (vram_cap, ram_cap) = (
            cap(&self.vram, self.vram_headroom),
            cap(&self.ram, self.ram_headroom),
        );
        let mut out = Vec::new();
        if self.vram_headroom < 0 {
            out.push(format!(
                "VRAM {:.1} GiB > {:.1} GiB",
                gib(total(&self.vram)),
                gib(vram_cap)
            ));
        }
        let cache = self.term("device_expert_cache");
        if cache < self.min_device_expert_cache {
            out.push(format!(
                "device_expert_cache {:.2} GiB < {:.2} GiB (top_k + 1 experts per layer); \
                 lower --ctx or --parallel, or raise the expert-cache budget",
                gib(cache),
                gib(self.min_device_expert_cache)
            ));
        }
        if let Some(u) = self.largest_fitting_ubatch {
            out.push(format!("largest --prefill-ubatch that fits: {u}"));
        }
        if self.ram_headroom < 0 {
            out.push(format!(
                "RAM {:.1} GiB > {:.1} GiB",
                gib(total(&self.ram)),
                gib(ram_cap)
            ));
        }
        (!out.is_empty()).then(|| out.join("; "))
    }

    /// The named term's bytes (0 when absent).
    #[must_use]
    pub fn term(&self, name: &str) -> u64 {
        self.vram
            .iter()
            .chain(&self.ram)
            .find(|t| t.name == name)
            .map_or(0, |t| t.bytes)
    }
}

fn headroom(cap: u64, used: u64) -> i64 {
    i64::try_from(cap)
        .unwrap_or(i64::MAX)
        .saturating_sub(i64::try_from(used).unwrap_or(i64::MAX))
}

/// VRAM tier (§10). Target at ctx 100k, parallel 1, ubatch 2048, unset
/// cache: 8.35 GiB t_ne + 1.84 GiB kv + 0.14 GiB rs + 2.11 GiB ws + 3.69 GiB
/// slabs + 2.64 GiB ROCm = 18.8 GiB → 5.2 GiB device expert cache.
#[must_use]
pub fn vram_terms(m: &ModelFacts, mach: &Machine, i: &PlanInput) -> Vec<Term> {
    let par = u64::from(i.parallel);
    let mut t = vec![
        Term {
            name: "t_ne",
            bytes: m.t_ne,
        },
        Term {
            name: "t_ne.shexp",
            bytes: m.shexp,
        },
        Term {
            name: "kv",
            bytes: m
                .kv_per_token
                .saturating_mul(u64::from(i.ctx))
                .saturating_mul(par),
        },
        Term {
            name: "recurrent_state",
            bytes: m.rs_bytes.saturating_mul(par),
        },
        Term {
            name: "ws",
            bytes: i
                .ws
                .bytes(i.ctx, i.prefill_ubatch, m.dense_below_ctx)
                .saturating_add(exl3_scratch_bytes(m, i.prefill_ubatch)),
        },
        Term {
            name: "stream_slabs",
            bytes: stream_bytes(m, i) + u64::from(i.prefill_stream) * 2 * m.max_plane_stride,
        },
        Term {
            name: "victim_ring",
            bytes: victim_ring_bytes(m, i),
        },
        Term {
            name: "rocm_overhead",
            bytes: mach.rocm_overhead,
        },
        Term {
            name: "vram_reserve",
            bytes: i.vram_reserve,
        },
    ];
    let after_ws = t
        .iter()
        .position(|t| t.name == "ws")
        .map_or(t.len(), |p| p + 1);
    if let ExpertResidency::Resident(b) = i.experts {
        t.insert(
            after_ws,
            Term {
                name: "resident_experts",
                bytes: b,
            },
        );
        return t;
    }
    let cache = if i.vram_experts > 0 {
        i.vram_experts
    } else {
        mach.vram_total.saturating_sub(total(&t))
    };
    t.insert(
        after_ws,
        Term {
            name: "device_expert_cache",
            bytes: cache,
        },
    );
    t
}

/// [`plan`] with a derived device expert cache capped at `frac` of the
/// allowance (`vram_experts_frac`); the returned `device_expert_cache` is the
/// capped budget the runtime fits K against. An explicit `vram_experts`, 1.0
/// and out-of-range values plan uncapped.
#[must_use]
pub fn plan_at_frac(m: &ModelFacts, mach: &Machine, i: &PlanInput, frac: f32) -> PlanReport {
    let r = plan(m, mach, i);
    if i.vram_experts > 0 || !(frac > 0.0 && frac < 1.0) {
        return r;
    }
    let cap = (r.term("device_expert_cache") as f64 * f64::from(frac)) as u64;
    plan(
        m,
        mach,
        &PlanInput {
            vram_experts: cap.max(1),
            ..*i
        },
    )
}

/// The §10 memory model: one implementation for `golem plan` and the
/// engine's load-time check (§6.4).
#[must_use]
pub fn plan(m: &ModelFacts, mach: &Machine, i: &PlanInput) -> PlanReport {
    let vram = vram_terms(m, mach, i);
    let ram = ram_terms(m, mach, i);
    let vram_headroom = headroom(mach.vram_total, total(&vram));
    let ram_headroom = headroom(mach.ram_free, total(&ram));
    let min_device_expert_cache = match i.experts {
        ExpertResidency::Resident(_) => 0,
        ExpertResidency::Pooled { .. } => m.min_device_expert_cache(),
    };
    let cache_ok = |t: &[Term]| {
        min_device_expert_cache == 0
            || t.iter()
                .any(|t| t.name == "device_expert_cache" && t.bytes >= min_device_expert_cache)
    };
    let fits = |t: &[Term]| total(t) <= mach.vram_total && cache_ok(t);
    // A smaller ubatch shrinks `ws`, which grows a derived cache.
    let short = !cache_ok(&vram) && i.vram_experts == 0;
    let largest_fitting_ubatch = (vram_headroom < 0 || short)
        .then(|| {
            UBATCHES.into_iter().find(|&u| {
                u < i.prefill_ubatch
                    && fits(&vram_terms(
                        m,
                        mach,
                        &PlanInput {
                            prefill_ubatch: u,
                            ..*i
                        },
                    ))
            })
        })
        .flatten();
    PlanReport {
        feasible: vram_headroom >= 0 && ram_headroom >= 0 && cache_ok(&vram),
        min_device_expert_cache,
        vram,
        ram,
        vram_headroom,
        ram_headroom,
        largest_fitting_ubatch,
    }
}

/// One state snapshot: recurrent state plus KV for `n_tokens` (§7.1).
#[must_use]
pub fn snapshot_bytes(rs_bytes: u64, kv_per_token: u64, n_tokens: u64) -> u64 {
    rs_bytes.saturating_add(kv_per_token.saturating_mul(n_tokens))
}

/// Snapshot arena `(floor, default)` (§7.1): floor = `parallel ×
/// snapshot_bytes(ctx)`, one full-context snapshot per slot; default =
/// `max(2 GiB, 2 × floor)`. Target: 145.56 MiB + 19,712 B × 100k ≈ 2.0 GiB
/// floor → 4.0 GiB default at parallel 1.
#[must_use]
pub fn snapshot_arena(m: &ModelFacts, parallel: u32, ctx: u32) -> (u64, u64) {
    let floor = u64::from(parallel).saturating_mul(snapshot_bytes(
        m.rs_bytes,
        m.kv_per_token,
        u64::from(ctx),
    ));
    (floor, (2u64 << 30).max(floor.saturating_mul(2)))
}

/// Double-buffered per-layer expert slabs for prefill streaming (§7.6).
/// Target: 2 × 288 × 6,881,280 = 3,963,617,280 B (3.69 GiB); the device
/// slabs add one stride each of row-padding slack (+13.8 MB).
fn stream_bytes(m: &ModelFacts, i: &PlanInput) -> u64 {
    if i.prefill_stream {
        2 * u64::from(m.n_expert) * m.max_plane_stride
    } else {
        0
    }
}

/// Prefill staging slots (§7.6): peak concurrent use is 5 (two sourced
/// planes held until their slab reuse + up to three warm planes ahead of
/// the copy loop), 6 leaves one spare.
pub const STAGING_SLOTS: u32 = 6;

/// Minimum bytes of one staging slot: one plane of every expert, each
/// region padded by up to two 4 KiB pages for its unaligned head and tail
/// (the engine grows a slot further only if a plane's real layout needs it).
/// Target: 288 × (6,881,280 + 8,192) = 1,984,167,936 B.
#[must_use]
pub fn staging_slot_bytes(n_expert: u32, max_plane_stride: u64) -> u64 {
    u64::from(n_expert) * (max_plane_stride + 2 * 4096)
}

/// Pinned staging ring for prefill streaming (§7.6). Target: 6 ×
/// 1,984,167,936 = 11,905,007,616 B (11.09 GiB).
fn staging_bytes(m: &ModelFacts, i: &PlanInput) -> u64 {
    if i.prefill_stream {
        u64::from(STAGING_SLOTS) * staging_slot_bytes(m.n_expert, m.max_plane_stride)
    } else {
        0
    }
}

/// Exclusive-residency victim ring (§6.3 O10): slots × 3 × max plane
/// stride. Target: 16 × 3 × 6,881,280 = 330,301,440 B ≈ 1.4% of 24 GiB.
#[must_use]
pub fn victim_ring_bytes(m: &ModelFacts, i: &PlanInput) -> u64 {
    u64::from(i.victim_ring_slots) * 3 * m.max_plane_stride
}

/// RAM tier (§10). Default pool = min(0.75 · free, Σ expert bytes); target:
/// 0.75 × 88 GiB = 66 GiB < Σ experts, + 2 GiB host + 11.09 GiB staging ring
/// when prefill streaming is on.
#[must_use]
pub fn ram_terms(m: &ModelFacts, mach: &Machine, i: &PlanInput) -> Vec<Term> {
    let pool = match i.experts {
        ExpertResidency::Resident(_) => 0,
        ExpertResidency::Pooled { ram_experts: 0 } => {
            (mach.ram_free / 4 * 3).min(m.expert_bytes_total)
        }
        ExpertResidency::Pooled { ram_experts } => ram_experts,
    };
    vec![
        Term {
            name: "ram_pool",
            bytes: pool,
        },
        Term {
            name: "host_overhead",
            bytes: HOST_OVERHEAD,
        },
        Term {
            name: "state_snapshots",
            bytes: i.snapshot_ram,
        },
        Term {
            name: "staging_ring",
            bytes: staging_bytes(m, i),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glm() -> ModelFacts {
        ModelFacts {
            t_ne: 8 << 30,
            shexp: 1 << 30,
            n_expert: 288,
            top_k: 8,
            expert_layers: 42,
            first_expert_block: 0,
            max_plane_stride: 6_881_280,
            expert_bytes_total: 42 * 288 * 3 * 4_718_592,
            kv_per_token: 19_712,
            rs_bytes: 152_630_000,
            sparse_attn_layers: 11,
            dense_below_ctx: 2_052,
            exl3_k_max: 0,
        }
    }
    fn box24() -> Machine {
        Machine {
            vram_total: 24 << 30,
            ram_total: 93 << 30,
            ram_free: 88 << 30,
            rocm_overhead: 2_834_678_415,
        }
    }
    fn get(t: &[Term], n: &str) -> u64 {
        t.iter().find(|t| t.name == n).unwrap().bytes
    }

    /// Real target: stream_slabs = 2 × 288 × 6,881,280 = 3,963,617,280 B;
    /// staging_ring 6 × 288 × (6,881,280 + 8,192) = 11,905,007,616 B;
    /// rs = 145.56 MiB.
    #[test]
    fn stream_slabs_match_design_7_6() {
        let r = plan(
            &glm(),
            &box24(),
            &PlanInput {
                prefill_stream: true,
                ..PlanInput::default()
            },
        );
        assert_eq!(get(&r.vram, "stream_slabs"), 3_977_379_840);
        assert_eq!(get(&r.ram, "staging_ring"), 11_905_007_616);
    }

    /// Victim ring (§6.3 O10): 16 × 3 × 6,881,280 = 330,301,440 B ≈ 1.4% of
    /// 24 GiB, and it comes off the derived device cache byte for byte.
    #[test]
    fn victim_ring_term_prices_slots_and_shrinks_the_cache() {
        let off = plan(&glm(), &box24(), &PlanInput::default());
        let on = plan(
            &glm(),
            &box24(),
            &PlanInput {
                victim_ring_slots: 16,
                ..PlanInput::default()
            },
        );
        assert_eq!(get(&off.vram, "victim_ring"), 0);
        assert_eq!(get(&on.vram, "victim_ring"), 330_301_440);
        assert_eq!(
            get(&off.vram, "device_expert_cache") - get(&on.vram, "device_expert_cache"),
            330_301_440
        );
    }

    #[test]
    fn exl3_experts_add_scratch_to_the_workspace() {
        let exl3 = ModelFacts {
            exl3_k_max: 4096,
            ..glm()
        };
        for (ubatch, scratch) in [(2048, 290_245_837), (4096, 572_103_066)] {
            let i = PlanInput {
                prefill_ubatch: ubatch,
                ..PlanInput::default()
            };
            let ws = |m| get(&plan(m, &box24(), &i).vram, "ws");
            assert_eq!(ws(&exl3) - ws(&glm()), scratch);
        }
        let absurd = ModelFacts {
            exl3_k_max: u32::MAX,
            top_k: u32::MAX,
            ..glm()
        };
        assert!(exl3_scratch_bytes(&absurd, u32::MAX) > 1 << 59);
    }

    #[test]
    fn rs_and_kv_scale_with_parallel_and_ctx() {
        let a = plan(
            &glm(),
            &box24(),
            &PlanInput {
                ctx: 4096,
                parallel: 1,
                ..Default::default()
            },
        );
        let b = plan(
            &glm(),
            &box24(),
            &PlanInput {
                ctx: 4096,
                parallel: 2,
                ..Default::default()
            },
        );
        assert_eq!(
            get(&b.vram, "recurrent_state"),
            2 * get(&a.vram, "recurrent_state")
        );
        assert_eq!(get(&a.vram, "kv"), 19_712 * 4096);
    }

    /// Target at ctx 131072, where the ubatch × ctx slope binds: ws at 2048
    /// = 2048 × 15 × 131072 = 3.75 GiB; t_ne 8 + kv 2.41 + rs 0.14 + slabs
    /// 3.69 + ROCm 2.64 + cache 5.4 (K 8) ≈ 26 GiB > 24, so the plan must
    /// still find a fitting ubatch ≥ 512.
    #[test]
    fn ctx_131072_still_fits_at_a_smaller_ubatch() {
        let m = ModelFacts {
            expert_bytes_total: 185_478_414_336,
            ..glm()
        };
        let i = PlanInput {
            ctx: 131_072,
            parallel: 1,
            prefill_stream: true,
            prefill_ubatch: 8192,
            ws: WS_MEASURED,
            ..Default::default()
        };
        let r = plan(&m, &box24(), &i);
        assert!(!r.feasible);
        let u = r.largest_fitting_ubatch.expect("a smaller ubatch fits");
        assert!(u >= 512, "{u}");
    }

    /// Target at ubatch 8192 with 1 MiB/token ws: 8 + 8.5 + 6 + 3.69 + 2.64
    /// ≈ 28.8 GiB > 24 GiB; at 2048: ≈ 22.8 GiB fits, at 4096 ≈ 24.8 does not.
    #[test]
    fn oversized_ubatch_refused_with_largest_fitting_suggestion() {
        let ws = WsModel {
            base: 512 << 20,
            per_ubatch_token: 1 << 20,
            dense_per_ubatch_token: 1 << 20,
            per_ubatch_ctx_token: 0,
            score_per_ubatch_ctx_token: 0,
        };
        let r = plan(
            &glm(),
            &box24(),
            &PlanInput {
                prefill_stream: true,
                prefill_ubatch: 8192,
                vram_experts: 6 << 30,
                ws,
                ..Default::default()
            },
        );
        assert!(!r.feasible);
        let v = r.violation().unwrap();
        assert!(v.starts_with("VRAM ") && v.contains("> 24.0 GiB"), "{v}");
        assert!(v.contains("largest --prefill-ubatch that fits: "), "{v}");
        let s = r.largest_fitting_ubatch.unwrap();
        assert!([512, 1024, 2048, 4096].contains(&s));
        assert!(
            plan(
                &glm(),
                &box24(),
                &PlanInput {
                    prefill_ubatch: s,
                    prefill_stream: true,
                    vram_experts: 6 << 30,
                    ws,
                    ..Default::default()
                }
            )
            .feasible
        );
    }

    #[test]
    fn unset_device_cache_takes_the_remaining_vram() {
        let i = PlanInput {
            ctx: 4096,
            parallel: 1,
            ws: WS_MEASURED,
            ..Default::default()
        };
        let r = plan(&glm(), &box24(), &i);
        assert!(r.feasible);
        assert_eq!(r.vram_headroom, 0);
        let set = plan(
            &glm(),
            &box24(),
            &PlanInput {
                vram_experts: 30 << 30,
                ..i
            },
        );
        assert!(!set.feasible);
        assert!(set.vram_headroom < 0);
    }

    /// Issue #102 admission: a K = 8 instance at ctx 4096 prices 9 × 644 MB
    /// = 5.4 GiB of cache, not the whole card: t_ne 8.35, kv 0.08, rs 0.14,
    /// ws 0.34, cache 5.4, ROCm 2.64 ≈ 16.9 GiB. Derived (unset K) takes all
    /// 24 GiB. The max K is exactly the largest feasible one.
    #[test]
    fn explicit_k_prices_its_slab_not_the_card() {
        let m = ModelFacts {
            t_ne: 8_966_188_280,
            expert_bytes_total: 185_478_414_336,
            ..glm()
        };
        let i = PlanInput {
            ctx: 4096,
            parallel: 1,
            ws: WS_MEASURED,
            ..Default::default()
        };
        assert_eq!(total(&vram_terms(&m, &box24(), &i)), 24 << 30);
        let k8 = PlanInput {
            vram_experts: m.device_cache_bytes(8),
            ..i
        };
        let t = vram_terms(&m, &box24(), &k8);
        assert_eq!(get(&t, "device_expert_cache"), 9 * 644_022_272);
        assert!(total(&t) < 17 << 30, "{}", total(&t));
        assert_eq!(m.device_cache_bytes(0), 0);
        let max = max_device_cache_k(&m, &box24(), &k8);
        assert_eq!(max, max_device_cache_k(&m, &box24(), &i));
        assert!(
            plan(
                &m,
                &box24(),
                &PlanInput {
                    vram_experts: m.device_cache_bytes(max),
                    ..i
                }
            )
            .feasible
        );
        assert!(
            !plan(
                &m,
                &box24(),
                &PlanInput {
                    vram_experts: m.device_cache_bytes(max + 1),
                    ..i
                }
            )
            .feasible
        );
    }

    /// #168: whatever the fraction or explicit K, the other VRAM clients
    /// keep the reserve. Target, 23.98 GiB card at ctx 8192, ubatch 512:
    /// 8.97 t_ne + 0.16 kv + 0.15 rs + 0.36 ws + 3.96 slabs + 2.83 ROCm +
    /// 1.61 reserve = 18.04 GB → 7.71 GB cache → K = 10, so K ≥ 11 is
    /// clamped to 10 by [`clamp_device_cache_k`].
    #[test]
    fn reserve_survives_every_frac_and_explicit_k() {
        let m = ModelFacts {
            t_ne: 8_966_188_280,
            expert_bytes_total: 185_478_414_336,
            ..glm()
        };
        let mach = Machine {
            vram_total: 25_748_000_000,
            ..box24()
        };
        let reserve = default_vram_reserve(mach.vram_total);
        assert_eq!(reserve, 3 << 29);
        assert_eq!(default_vram_reserve(100 << 30), (100 << 30) / 100 * 6);
        let i = PlanInput {
            ctx: 8192,
            parallel: 1,
            prefill_ubatch: 512,
            prefill_stream: true,
            vram_reserve: reserve,
            ws: WS_MEASURED,
            ..Default::default()
        };
        let others = |t: &[Term]| total(t) - get(t, "vram_reserve");
        for frac in [0.05, 0.5, 0.8, 0.92, 0.999, 1.0] {
            let r = plan_at_frac(&m, &mach, &i, frac);
            assert_eq!(get(&r.vram, "vram_reserve"), reserve);
            assert!(mach.vram_total - others(&r.vram) >= reserve, "frac {frac}");
        }
        let max = max_device_cache_k(&m, &mach, &i);
        assert!(max >= u64::from(m.top_k) && max < 64, "max {max}");
        for want in [8, 9, 12, 64, 512] {
            let k = clamp_device_cache_k(&m, &mach, &i, want).unwrap();
            assert_eq!(k, want.min(max));
            let e = PlanInput {
                vram_experts: m.device_cache_bytes(k),
                ..i
            };
            for frac in [0.5, 1.0] {
                let r = plan_at_frac(&m, &mach, &e, frac);
                assert!(r.feasible, "k {k}: {:?}", r.violation());
                assert!(mach.vram_total - others(&r.vram) >= reserve, "k {k}");
            }
        }
        let none = plan(
            &m,
            &mach,
            &PlanInput {
                vram_reserve: 0,
                ..i
            },
        );
        let with = plan(&m, &mach, &i);
        assert_eq!(
            get(&none.vram, "device_expert_cache") - get(&with.vram, "device_expert_cache"),
            reserve
        );
    }

    /// Target at ctx 32768, streamed, parallel 4: 8.97 t_ne + 2.58 kv +
    /// 0.61 rs + 2.27 ws (fitted, ubatch 2048) + 3.96 slabs + 2.83 ROCm =
    /// 21.2 GB of 25.8 → 4.54 GB cache < 9 × 644 MB = 5.80 GB (K = 6
    /// below top_k 8); parallel 1 → 6.94 GB.
    #[test]
    fn device_cache_k_is_whole_slabs_minus_one() {
        assert_eq!(device_cache_k(9 * 644_022_272, 644_022_272), 8);
        assert_eq!(device_cache_k(9 * 644_022_272 - 1, 644_022_272), 7);
        assert_eq!(device_cache_k(0, 644_022_272), 0);
        assert_eq!(device_cache_k(5, 0), 4);
    }

    /// Explicit 5.8 GB cache at ubatch 8192 overruns VRAM; 4096 fits the total
    /// and a smaller explicit cache fitting is never suggested below min.
    #[test]
    fn ubatch_suggestion_respects_the_cache_minimum() {
        let m = ModelFacts {
            t_ne: 8_966_188_280,
            expert_bytes_total: 185_478_414_336,
            ..glm()
        };
        let i = PlanInput {
            ctx: 32768,
            parallel: 4,
            prefill_ubatch: 8192,
            prefill_stream: true,
            ws: WS_MEASURED,
            ..Default::default()
        };
        let r = plan(&m, &box24(), &i);
        assert!(!r.feasible);
        if let Some(u) = r.largest_fitting_ubatch {
            assert!(
                plan(
                    &m,
                    &box24(),
                    &PlanInput {
                        prefill_ubatch: u,
                        ..i
                    }
                )
                .feasible
            );
        }
        let below = PlanInput {
            vram_experts: 9 * 644_022_272 - 1,
            prefill_ubatch: 8192,
            ..i
        };
        let r = plan(&m, &box24(), &below);
        assert_eq!(r.largest_fitting_ubatch, None, "{:?}", r.violation());
    }

    #[test]
    fn derived_cache_below_top_k_is_infeasible() {
        let m = ModelFacts {
            t_ne: 8_966_188_280,
            expert_bytes_total: 185_478_414_336,
            ..glm()
        };
        let i = PlanInput {
            ctx: 32768,
            parallel: 4,
            prefill_ubatch: 2048,
            prefill_stream: true,
            ws: WS_MEASURED,
            ..Default::default()
        };
        let r = plan(&m, &box24(), &i);
        assert!(r.vram_headroom >= 0);
        assert!(!r.feasible);
        let v = r.violation().unwrap();
        assert!(v.starts_with("device_expert_cache "), "{v}");
        assert!(plan(&m, &box24(), &PlanInput { parallel: 1, ..i }).feasible);
        let explicit = PlanInput {
            parallel: 1,
            vram_experts: 9 * 644_022_272,
            ..i
        };
        assert!(plan(&m, &box24(), &explicit).feasible);
        let explicit = PlanInput {
            vram_experts: 9 * 644_022_272 - 1,
            ..explicit
        };
        assert!(!plan(&m, &box24(), &explicit).feasible);
    }

    /// Target at ctx 32768, parallel 1: 25.77 − (8.97 + 0.65 + 0.15 + 1.63 +
    /// 3.96 + 2.83) = 7.58 GB derived cache with the fitted ws of 1.63 GB at
    /// ubatch 2048. Fraction × 0.7 gives 5.31 GB < 9 × 644 MB = 5.80 GB →
    /// refused; × 0.95 gives 7.20 GB, which fits.
    #[test]
    fn frac_caps_the_derived_cache_against_its_minimum() {
        let m = ModelFacts {
            t_ne: 8_966_188_280,
            expert_bytes_total: 185_478_414_336,
            ..glm()
        };
        let i = PlanInput {
            ctx: 32768,
            parallel: 1,
            prefill_ubatch: 2048,
            prefill_stream: true,
            ws: WS_MEASURED,
            ..Default::default()
        };
        let full = plan_at_frac(&m, &box24(), &i, 1.0);
        assert_eq!(full, plan(&m, &box24(), &i));
        for bad in [0.0, -0.5, f32::NAN, 1.5] {
            assert_eq!(plan_at_frac(&m, &box24(), &i, bad), full, "{bad}");
        }
        let r = plan_at_frac(&m, &box24(), &i, 0.7);
        assert!(!r.feasible, "{:?}", r.violation());
        let r = plan_at_frac(&m, &box24(), &i, 0.95);
        assert!(r.feasible);
        // plan_at_frac caps the cache in f64, then the term is clamped to
        // what the other terms leave, so the two can differ by a few bytes.
        let want = (full.term("device_expert_cache") as f64 * 0.95) as u64;
        assert!(
            r.term("device_expert_cache").abs_diff(want) < 128,
            "{} vs {want}",
            r.term("device_expert_cache")
        );
    }

    #[test]
    fn staging_ring_matches_design_7_6() {
        let i = PlanInput {
            prefill_stream: true,
            ..PlanInput::default()
        };
        assert_eq!(
            get(&ram_terms(&glm(), &box24(), &i), "staging_ring"),
            11_905_007_616
        );
        let off = ram_terms(&glm(), &box24(), &PlanInput::default());
        assert_eq!(get(&off, "staging_ring"), 0);
    }

    #[test]
    fn ram_pool_defaults_to_three_quarters_free_capped_by_experts() {
        let t = ram_terms(&glm(), &box24(), &PlanInput::default());
        // 0.75 × 88 GiB = 66 GiB < 42 × 288 × 3 × 4.5 MiB ≈ 159.5 GiB.
        assert_eq!(get(&t, "ram_pool"), 66 << 30);
        assert_eq!(get(&t, "host_overhead"), 2 << 30);
        let small = ModelFacts {
            expert_bytes_total: 1 << 30,
            ..glm()
        };
        assert_eq!(
            get(
                &ram_terms(&small, &box24(), &PlanInput::default()),
                "ram_pool"
            ),
            1 << 30
        );
        let set = PlanInput {
            experts: ExpertResidency::Pooled {
                ram_experts: 40 << 30,
            },
            snapshot_ram: 3 << 30,
            ..Default::default()
        };
        let t = ram_terms(&glm(), &box24(), &set);
        assert_eq!(get(&t, "ram_pool"), 40 << 30);
        assert_eq!(get(&t, "state_snapshots"), 3 << 30);
    }

    fn kvs(extra: &[(&str, KvVal)]) -> Vec<(String, KvVal)> {
        let mut v = vec![("general.architecture".to_string(), KvVal::Str("a".into()))];
        v.extend(extra.iter().map(|(k, x)| (format!("a.{k}"), x.clone())));
        v
    }
    fn facts(kvs: &[(String, KvVal)], n: usize) -> Result<ModelFacts, PlanError> {
        facts_kv(kvs, n, KvCacheType::F16, KvCacheType::F16)
    }
    fn facts_kv(
        kvs: &[(String, KvVal)],
        n: usize,
        k: KvCacheType,
        v: KvCacheType,
    ) -> Result<ModelFacts, PlanError> {
        let mut m = ModelFacts {
            kv_per_token: 0,
            rs_bytes: 0,
            sparse_attn_layers: 0,
            ..glm()
        };
        m.state_terms(kvs, n, k, v).map(|()| m)
    }

    fn qwen_kvs(arch: &str, extra: &[(&str, KvVal)]) -> Vec<(String, KvVal)> {
        let mut v = kvs(&[
            ("attention.head_count_kv", KvVal::Int(2)),
            ("attention.key_length", KvVal::Int(256)),
            ("attention.value_length", KvVal::Int(256)),
            ("ssm.conv_kernel", KvVal::Int(4)),
            ("ssm.state_size", KvVal::Int(128)),
            ("ssm.group_count", KvVal::Int(16)),
            ("ssm.time_step_rank", KvVal::Int(32)),
            ("ssm.inner_size", KvVal::Int(4096)),
        ]);
        // arch_kv is first-match: override in place, append only new keys.
        for (k, x) in extra {
            let key = format!("a.{k}");
            match v.iter_mut().find(|(n, _)| *n == key) {
                Some(e) => e.1 = x.clone(),
                None => v.push((key, x.clone())),
            }
        }
        v[0].1 = KvVal::Str(arch.into());
        for (k, _) in &mut v {
            if let Some(s) = k.strip_prefix("a.") {
                *k = format!("{arch}.{s}");
            }
        }
        v
    }

    #[test]
    fn qwen35_family_prices_attention_and_gdn_layers() {
        for arch in ["qwen35", "qwen3next"] {
            let q = qwen_kvs(arch, &[("full_attention_interval", KvVal::Int(4))]);
            let f = facts_kv(&q, 40, KvCacheType::F16, KvCacheType::F16).unwrap();
            assert_eq!(
                (f.sparse_attn_layers, f.rs_bytes),
                (10, 65_863_680),
                "{arch}"
            );
        }
        // No recurrent layer: no ssm dims needed.
        let mut dense = qwen_kvs(
            "qwen35moe",
            &[("attention.recurrent_layers", KvVal::IntArr(vec![0; 40]))],
        );
        dense.retain(|(k, _)| !k.contains(".ssm."));
        let f = facts_kv(&dense, 40, KvCacheType::F16, KvCacheType::F16).unwrap();
        assert_eq!((f.sparse_attn_layers, f.rs_bytes), (40, 0));
    }

    #[test]
    fn qwen35moe_prices_attention_and_gdn_layers() {
        // Qwen3.6-35B-A3B: 40 layers, every 4th full attention.
        let q = qwen_kvs("qwen35moe", &[("full_attention_interval", KvVal::Int(4))]);
        let f = facts_kv(&q, 40, KvCacheType::F16, KvCacheType::F16).unwrap();
        // 10 × 2 × (256 + 256) × 2 B.
        assert_eq!(f.kv_per_token, 20_480);
        assert_eq!(f.sparse_attn_layers, 10);
        // 30 × ((4 − 1) × (4096 + 2 × 16 × 128) + 128 × 4096) × 4 B.
        assert_eq!(f.rs_bytes, 65_863_680);
        assert_eq!(
            facts_kv(&q, 40, KvCacheType::Q8_0, KvCacheType::Q8_0)
                .unwrap()
                .kv_per_token,
            10_880
        );
        // Missing interval defaults to 4 like the loader.
        let d = qwen_kvs("qwen35moe", &[]);
        assert_eq!(
            facts_kv(&d, 40, KvCacheType::F16, KvCacheType::F16)
                .unwrap()
                .kv_per_token,
            20_480
        );
        // recurrent_layers array wins over the interval.
        let mut flags = vec![1u64; 40];
        flags[0] = 0;
        let a = qwen_kvs(
            "qwen35moe",
            &[
                ("full_attention_interval", KvVal::Int(4)),
                ("attention.recurrent_layers", KvVal::IntArr(flags)),
            ],
        );
        assert_eq!(
            facts_kv(&a, 40, KvCacheType::F16, KvCacheType::F16)
                .unwrap()
                .sparse_attn_layers,
            1
        );
    }

    #[test]
    fn qwen4exp_prices_attention_gdn_and_pooled_indexer() {
        // Qwen4-35B-A3B: 41 blocks, 1 NextN, every 4th layer attention with
        // a QSA indexer (key 128, compress ratio 4, top_k 2048).
        let mut ratios = vec![0u64; 40];
        for r in ratios.iter_mut().skip(3).step_by(4) {
            *r = 4;
        }
        let q = qwen_kvs(
            "qwen4exp",
            &[
                ("full_attention_interval", KvVal::Int(4)),
                ("attention.indexer.key_length", KvVal::Int(128)),
                ("attention.indexer.top_k", KvVal::Int(2048)),
                ("attention.compress_ratios", KvVal::IntArr(ratios)),
                ("ple.layers", KvVal::IntArr(vec![1])),
                ("ple.heads_per_ngram", KvVal::Int(8)),
                ("ple.ngram_size", KvVal::Int(3)),
                ("ple.conv_kernel", KvVal::Int(4)),
                ("hyper_connection.count", KvVal::Int(4)),
                ("embedding_length", KvVal::Int(2048)),
            ],
        );
        let f = facts_kv(&q, 40, KvCacheType::F16, KvCacheType::F16).unwrap();
        // 10 × (2 × 2 × 256 × 2 B + 2 × 128 × 2 B).
        assert_eq!(f.kv_per_token, 10 * (2_048 + 512));
        assert_eq!(f.sparse_attn_layers, 10);
        // 30 GDN layers + one PLE conv history (3 * 3 * 4 * 2048 * 4 B),
        // llama's logged 63.09 MiB.
        assert_eq!(f.rs_bytes, 65_863_680 + 294_912);
        assert_eq!(f.dense_below_ctx, 2052);
    }

    #[test]
    fn qwen35moe_rejects_inconsistent_ssm_dims() {
        let bad = qwen_kvs("qwen35moe", &[("ssm.inner_size", KvVal::Int(4000))]);
        assert!(matches!(
            facts_kv(&bad, 40, KvCacheType::F16, KvCacheType::F16),
            Err(PlanError::Invalid(_))
        ));
    }

    #[test]
    fn unknown_interval_hybrid_is_not_repriced() {
        // minimax-01 carries full_attention_interval but lightning-attention
        // state; the qwen rule must not touch it.
        let m = qwen_kvs("minimax01", &[("full_attention_interval", KvVal::Int(8))]);
        let f = facts_kv(&m, 8, KvCacheType::F16, KvCacheType::F16).unwrap();
        assert_eq!(f.sparse_attn_layers, 8);
        assert_eq!(f.rs_bytes, 0);
    }

    #[test]
    fn qwen35moe_rejects_short_recurrent_array_and_zero_interval() {
        let short = qwen_kvs(
            "qwen35moe",
            &[("attention.recurrent_layers", KvVal::IntArr(vec![1; 39]))],
        );
        assert!(matches!(
            facts_kv(&short, 40, KvCacheType::F16, KvCacheType::F16),
            Err(PlanError::Invalid(_))
        ));
        let zero = qwen_kvs("qwen35moe", &[("full_attention_interval", KvVal::Int(0))]);
        assert!(matches!(
            facts_kv(&zero, 40, KvCacheType::F16, KvCacheType::F16),
            Err(PlanError::Invalid(_))
        ));
    }

    /// Target MLA shape (512 K + 3 × 128 indexer per layer): a DSA-style
    /// indexer follows `type_k` (q8_0 28 blocks × 34 B = 952 B/layer against
    /// f16's 1,792); mixed types are refused like llama does for MLA.
    #[test]
    fn kv_per_token_follows_cache_type() {
        use KvCacheType::{F16, Q4_0, Q8_0};
        let mla = kvs(&[
            ("attention.head_count_kv", KvVal::Int(1)),
            ("attention.key_length", KvVal::Int(512)),
            ("attention.key_length_mla", KvVal::Int(192)),
            ("attention.indexer.key_length", KvVal::Int(128)),
            ("attention.indexer.kpool", KvVal::Int(4)),
        ]);
        assert_eq!(facts_kv(&mla, 1, F16, F16).unwrap().kv_per_token, 1_792);
        assert_eq!(facts_kv(&mla, 1, Q8_0, Q8_0).unwrap().kv_per_token, 952);
        assert!(matches!(
            facts_kv(&mla, 1, Q8_0, F16),
            Err(PlanError::Invalid(_))
        ));
        // glm5next keeps the indexer f16: 16 × 34 + 384 × 2 = 1,312 B/layer.
        // Both GGUF spellings: unsloth ships "glm5-next".
        for arch in ["glm5next", "glm5-next"] {
            let mut glm5 = mla.clone();
            glm5[0].1 = KvVal::Str(arch.into());
            glm5.iter_mut()
                .for_each(|(k, _)| *k = k.replacen("a.", &format!("{arch}."), 1));
            assert_eq!(facts_kv(&glm5, 1, Q8_0, Q8_0).unwrap().kv_per_token, 1_312);
        }
        // deepseek2 MLA (GLM-4.7-Flash: 576 K = 512 lora + 64 rope, no indexer):
        // 576 × 2 = 1,152 B/layer f16, 576 / 32 × 34 = 612 q8_0.
        let ds2 = kvs(&[
            ("attention.head_count_kv", KvVal::Int(1)),
            ("attention.key_length", KvVal::Int(576)),
            ("attention.key_length_mla", KvVal::Int(256)),
        ]);
        assert_eq!(facts_kv(&ds2, 1, F16, F16).unwrap().kv_per_token, 1_152);
        assert_eq!(facts_kv(&ds2, 1, Q8_0, Q8_0).unwrap().kv_per_token, 612);
        let ds2_mla = kvs(&[
            ("attention.head_count_kv", KvVal::Int(1)),
            ("attention.key_length", KvVal::Int(576)),
            ("attention.key_length_mla", KvVal::Int(192)),
        ]);
        assert_eq!(facts_kv(&ds2_mla, 1, F16, F16).unwrap().kv_per_token, 1_152);
        // deepseek41 (DeepSeek-V4.1-Flash header): only the 4 KV-source
        // layers own compressed rows; the all-SWA raw cache is fixed state.
        let mut ratios = vec![0, 0];
        ratios.extend([2; 18]);
        ratios.extend([1; 20]);
        let ds = [
            (
                "general.architecture".to_string(),
                KvVal::Str("deepseek41".into()),
            ),
            ("deepseek41.attention.key_length".into(), KvVal::Int(512)),
            (
                "deepseek41.attention.indexer.key_length".into(),
                KvVal::Int(128),
            ),
            (
                "deepseek41.attention.sliding_window".into(),
                KvVal::Int(128),
            ),
            (
                "deepseek41.attention.compress_ratios".into(),
                KvVal::IntArr(ratios),
            ),
            (
                "deepseek41.attention.kv_source_layers".into(),
                KvVal::IntArr(vec![2, 8, 14, 20]),
            ),
        ];
        let f = facts_kv(&ds, 40, F16, F16).unwrap();
        assert_eq!(f.kv_per_token, 3 * 640 + 1_280);
        assert_eq!(f.rs_bytes, 40 * 2_304 * 1_024);
        assert_eq!(f.sparse_attn_layers, 4);
        assert_eq!(
            facts_kv(&ds, 40, Q8_0, Q8_0).unwrap().kv_per_token,
            3 * 340 + 680
        );
        // Non-MLA prices K and V independently: 1 head × 128 each.
        let gqa = kvs(&[
            ("attention.head_count_kv", KvVal::Int(1)),
            ("attention.key_length", KvVal::Int(128)),
        ]);
        assert_eq!(
            facts_kv(&gqa, 1, Q8_0, F16).unwrap().kv_per_token,
            136 + 256
        );
        assert_eq!(facts_kv(&gqa, 1, F16, Q4_0).unwrap().kv_per_token, 256 + 72);
        // A row that is not whole blocks is refused.
        let odd = kvs(&[
            ("attention.head_count_kv", KvVal::Int(1)),
            ("attention.key_length", KvVal::Int(8)),
        ]);
        assert!(matches!(
            facts_kv(&odd, 1, Q8_0, Q8_0),
            Err(PlanError::Invalid(_))
        ));
    }

    #[test]
    fn kv_cache_type_round_trips_its_name() {
        for t in KvCacheType::ALL {
            assert_eq!(t.name().parse::<KvCacheType>(), Ok(t));
        }
        assert!("q8".parse::<KvCacheType>().is_err());
    }

    #[test]
    fn recurrent_layers_need_kda_dims() {
        let k = kvs(&[
            ("attention.head_count_kv", KvVal::IntArr(vec![0, 4])),
            ("attention.key_length", KvVal::Int(128)),
        ]);
        assert!(matches!(facts(&k, 2), Err(PlanError::Invalid(_))));
    }

    #[test]
    fn value_length_used_as_is_when_present() {
        let k = kvs(&[
            ("attention.head_count_kv", KvVal::Int(1)),
            ("attention.key_length", KvVal::Int(192)),
            ("attention.value_length", KvVal::Int(128)),
        ]);
        // 1 head × (192 + 128) × 2 B = 640 B/token.
        assert_eq!(facts(&k, 1).unwrap().kv_per_token, 640);
        let k = kvs(&[
            ("attention.head_count_kv", KvVal::Int(1)),
            ("attention.key_length", KvVal::Int(192)),
        ]);
        assert_eq!(facts(&k, 1).unwrap().kv_per_token, 768);
    }

    #[test]
    fn snapshot_is_state_plus_kv_prefix() {
        // Target 4096-token snapshot: 152,630,000 + 19,712 × 4096 = 233,370,352 B.
        assert_eq!(snapshot_bytes(152_630_000, 19_712, 4096), 233_370_352);
        assert_eq!(snapshot_bytes(0, 0, u64::MAX), 0);
        assert_eq!(snapshot_bytes(1, u64::MAX, 2), u64::MAX);
    }
}
