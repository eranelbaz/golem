//! Offline VRAM/RAM/disk estimation shared by CLI and runtime (tech design §10).
//!
//! Every figure derives from the GGUF header; no model tables.

use std::fs::File;
use std::path::Path;

use golem_gguf::{
    KvVal, blk_of, ggml_row_bytes, kv_int, kv_str, live_layers, read_kvs, shard_path,
    tensor_entries,
};
pub use golem_model::{KvCacheType, kv_cache_types};
use golem_model::{ModelError, hp_u32};
use serde::Serialize;

/// Loader + activations host overhead (§10, starts at 2 GiB until measured).
pub const HOST_OVERHEAD: u64 = 2 << 30;

/// RAM left free for the rest of the system (§10).
pub const RAM_HEADROOM: u64 = 4 << 30;

/// RAM of the exl3 engine's process besides expert pool and saved state.
pub const HOST_RAM: u64 = 4 << 30;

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

impl From<ModelError> for PlanError {
    fn from(e: ModelError) -> Self {
        Self::Invalid(e.0)
    }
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

    /// The conversation-state fields, as the model's family prices them.
    fn state_terms(
        &mut self,
        kvs: &[(String, KvVal)],
        n_layer: usize,
        type_k: KvCacheType,
        type_v: KvCacheType,
    ) -> Result<(), PlanError> {
        let s = golem_model::by_arch(kv_str(kvs, "general.architecture")).state(
            &golem_model::Header {
                kvs,
                n_layer,
                type_k,
                type_v,
            },
        )?;
        self.kv_per_token = s.kv_per_token;
        self.rs_bytes = s.rs_bytes;
        self.sparse_attn_layers = s.sparse_attn_layers;
        self.dense_below_ctx = s.dense_below_ctx;
        Ok(())
    }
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
    /// Combined ROCm overhead ([`ROCM_OVERHEAD`]).
    pub rocm_overhead: u64,
}

/// Prefill workspace model, fitted from the T8 sweep on gfx1100. The compute
/// buffer is a floor or a per-ubatch-token slope that grows with ctx, hence
/// max.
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

/// Fitted on RX 7900 XTX, GLM-5.3-Flash UD-IQ3_XXS, flash attention on, KV
/// q8_0 (§12, T8, 26 points, ctx 2048–131072 × ubatch 512–4096): llama's
/// buffer is ubatch-linear at every ctx with a slope that grows with ctx,
/// until the ubatch × ctx score buffers take over at large ctx. The dense
/// slope applies below ctx 2052, where the indexer is skipped.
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

/// Combined ROCm overhead on gfx1100.
pub const ROCM_OVERHEAD: u64 = 2_834_678_415;

/// Default [`PlanInput::vram_reserve`]: `max(1.5 GiB, 6 % of device total)`.
/// Target, 23.98 GiB card: 6 % = 1.44 GiB, so 1.5 GiB (#168: too little left
/// for other GPU clients crashes).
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
            bytes: i.ws.bytes(i.ctx, i.prefill_ubatch, m.dense_below_ctx),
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

/// §10 RAM admission: `fixed + pool + snapshots ≤ budget`. The default
/// snapshot size (`snapshots` is `None`) shrinks toward `floor` first, then
/// the pool shrinks.
///
/// Returns `(snapshot bytes, pool bytes)`, all arguments in bytes; a shrunk
/// pool is rounded down to whole GiB, and `result.1 < pool` means it shrank.
/// `None` when the request does not fit and there is no pool to shrink, or less
/// than 1 GiB of it would remain.
#[must_use]
pub fn shrink_to_fit(
    budget: u64,
    fixed: u64,
    pool: u64,
    snapshots: Option<u64>,
    floor: u64,
    default: u64,
) -> Option<(u64, u64)> {
    let fits = |snap: u64| fixed.saturating_add(pool).saturating_add(snap) <= budget;
    let want = snapshots.unwrap_or(default);
    if fits(want) {
        return Some((want, pool));
    }
    // An explicit size is the user's call.
    let snap = match snapshots {
        Some(n) => n,
        None if fits(floor) => return Some((budget - fixed - pool, pool)),
        None => floor,
    };
    let room = budget.saturating_sub(fixed.saturating_add(snap)) >> 30;
    (pool > 0 && room >= 1).then(|| (snap, (room << 30).min(pool)))
}

/// What the exl3 engine reports, and the settings, for [`exl3_fit_ram`].
#[derive(Debug, Clone, Copy)]
pub struct Exl3Ram {
    /// RAM counted as free.
    pub available: u64,
    /// RAM the process may still lock.
    pub lockable: u64,
    /// Bytes of a pool holding every expert; 0 for a model on the card whole.
    pub experts: u64,
    /// One full conversation per parallel request.
    pub state: u64,
    /// `ram_experts_gib`; 0 derives the pool.
    pub wanted_gib: u64,
    /// `snapshot_ram_gib` in bytes, when set.
    pub snapshot_ram: Option<u64>,
    /// Skip the free-RAM check.
    pub overcommit: bool,
}

/// `(expert pool, saved state, notes)` of an exl3 model in bytes, by the rules
/// for GGUF.
///
/// # Errors
/// Why the model does not fit.
pub fn exl3_fit_ram(i: &Exl3Ram) -> Result<(u64, u64, Vec<String>), String> {
    const GIB: u64 = 1 << 30;
    let gib = |b: u64| b as f64 / GIB as f64;
    let default = (2 * GIB).max(i.state.saturating_mul(2));
    let snapshots = i.snapshot_ram.unwrap_or(default);
    if snapshots > 0 && snapshots < i.state {
        return Err(format!(
            "snapshot_ram_gib is below one full conversation per parallel request ({:.2} GiB); \
             raise it, or 0 for none",
            gib(i.state)
        ));
    }
    let mut pool = 0;
    if i.experts > 0 && i.wanted_gib > 0 {
        pool = i.wanted_gib.saturating_mul(GIB).min(i.experts);
        if pool.saturating_add(snapshots) > i.lockable {
            return Err(format!(
                "ram_experts_gib {} and {:.1} GiB of saved state are above the limit for locked \
                 memory ({:.1} GiB): raise it (ulimit -l, LimitMEMLOCK) or lower them",
                i.wanted_gib,
                gib(snapshots),
                gib(i.lockable)
            ));
        }
    } else if i.experts > 0 {
        let lockable = i.lockable.saturating_sub(snapshots);
        if lockable < GIB {
            return Err(format!(
                "the limit for locked memory ({:.1} GiB) leaves no room for an expert pool next \
                 to {:.1} GiB of saved state: raise it (ulimit -l, LimitMEMLOCK)",
                gib(i.lockable),
                gib(snapshots)
            ));
        }
        let free = i.available.saturating_mul(3) / 4;
        let cap = free.min(lockable).min((i.experts / GIB + 1) * GIB);
        pool = (cap / GIB * GIB).min(i.experts);
    }
    if i.overcommit {
        return Ok((pool, snapshots, Vec::new()));
    }
    let short = |snapshots: u64| {
        format!(
            "not enough free RAM: {:.1} GiB, of which {:.1} GiB for saved state",
            gib(i.available),
            gib(snapshots)
        )
    };
    // Also refuses a model that needs neither pool nor saved state.
    if i.available < RAM_HEADROOM + HOST_RAM {
        return Err(short(i.snapshot_ram.unwrap_or(i.state)));
    }
    let budget = i.available - RAM_HEADROOM - HOST_RAM;
    let (saved, room) = shrink_to_fit(budget, 0, pool, i.snapshot_ram, i.state, default)
        .ok_or_else(|| short(i.snapshot_ram.unwrap_or(i.state)))?;
    if i.experts > 0 && room < GIB {
        return Err(short(saved));
    }
    let mut notes = Vec::new();
    if room < pool {
        notes.push(format!(
            "RAM short: expert pool shrunk {:.0} -> {:.0} GiB",
            gib(pool),
            gib(room)
        ));
    }
    Ok((room, saved, notes))
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: u64 = 1 << 30;

    fn gib(g: f64) -> u64 {
        (g * G as f64) as u64
    }

    fn exl3() -> Exl3Ram {
        Exl3Ram {
            available: 86 * G,
            lockable: i64::MAX as u64,
            experts: gib(89.01),
            state: gib(0.21),
            wanted_gib: 0,
            snapshot_ram: None,
            overcommit: false,
        }
    }

    /// (pool, saved state, number of notes)
    fn fitted(i: Exl3Ram) -> (u64, u64, usize) {
        let (pool, saved, notes) = exl3_fit_ram(&i).unwrap();
        (pool, saved, notes.len())
    }

    fn refused(i: Exl3Ram, why: &str) {
        let e = exl3_fit_ram(&i).unwrap_err();
        assert!(e.contains(why), "{e}");
    }

    #[test]
    fn exl3_ram_follows_the_rules_for_gguf() {
        let wanted = |wanted_gib| Exl3Ram {
            wanted_gib,
            ..exl3()
        };
        assert_eq!(fitted(wanted(40)), (40 * G, 2 * G, 0));
        // Three quarters of free RAM, whole GiB.
        assert_eq!(fitted(exl3()), (64 * G, 2 * G, 0));
        let small = Exl3Ram {
            experts: gib(15.15),
            ..wanted(24)
        };
        assert_eq!(fitted(small).0, gib(15.15));
        let whole = Exl3Ram {
            experts: 0,
            ..exl3()
        };
        assert_eq!(fitted(whole), (0, 2 * G, 0));
        // Saved state gives way first when its size is the default, then the pool.
        let full = |wanted_gib| Exl3Ram {
            state: G,
            ..wanted(wanted_gib)
        };
        assert_eq!(fitted(full(77)), (77 * G, G, 0));
        assert_eq!(fitted(full(80)), (77 * G, G, 1));
        let asked = Exl3Ram {
            snapshot_ram: Some(4 * G),
            ..wanted(77)
        };
        assert_eq!(fitted(asked), (74 * G, 4 * G, 1));
        let over = Exl3Ram {
            overcommit: true,
            ..wanted(200)
        };
        assert_eq!(fitted(over).0, gib(89.01));
    }

    #[test]
    fn exl3_ram_keeps_the_lock_limit_and_one_conversation() {
        let locked = |lockable, wanted_gib| Exl3Ram {
            lockable,
            wanted_gib,
            ..exl3()
        };
        assert_eq!(fitted(locked(10 * G, 0)), (8 * G, 2 * G, 0));
        refused(locked(10 * G, 40), "locked memory");
        refused(locked(0, 0), "locked memory");
        // Below the snapshots.
        refused(locked(G, 0), "locked memory");
        refused(
            Exl3Ram {
                snapshot_ram: Some(G),
                state: 2 * G,
                ..exl3()
            },
            "below one full conversation",
        );
        refused(
            Exl3Ram {
                available: 9 * G,
                wanted_gib: 40,
                ..exl3()
            },
            "free RAM",
        );
        for snapshot_ram in [None, Some(0)] {
            refused(
                Exl3Ram {
                    available: 8 * G - 1,
                    experts: 0,
                    state: 0,
                    snapshot_ram,
                    ..exl3()
                },
                "free RAM",
            );
        }
    }

    #[test]
    fn exl3_saved_state_default_and_minimum_follow_parallel() {
        let four = |snapshot_ram| Exl3Ram {
            experts: 0,
            state: 4 * G,
            snapshot_ram,
            ..exl3()
        };
        assert_eq!(fitted(four(None)), (0, 8 * G, 0));
        assert_eq!(fitted(four(Some(4 * G))), (0, 4 * G, 0));
        refused(four(Some(3 * G)), "below one full conversation");
    }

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
            dense_below_ctx: 0,
            ..glm()
        };
        m.state_terms(kvs, n, k, v).map(|()| m)
    }

    /// `(kv_per_token, rs_bytes, sparse_attn_layers, dense_below_ctx)`.
    fn terms(kvs: &[(String, KvVal)], n: usize, t: KvCacheType) -> (u64, u64, u32, u32) {
        let f = facts_kv(kvs, n, t, t).unwrap();
        (
            f.kv_per_token,
            f.rs_bytes,
            f.sparse_attn_layers,
            f.dense_below_ctx,
        )
    }
    fn refusal(kvs: &[(String, KvVal)], n: usize, k: KvCacheType, v: KvCacheType) -> String {
        match facts_kv(kvs, n, k, v) {
            Err(PlanError::Invalid(e)) => e,
            other => panic!("{other:?}"),
        }
    }
    fn with_arch(arch: &str, extra: &[(&str, KvVal)]) -> Vec<(String, KvVal)> {
        let mut v = vec![("general.architecture".to_string(), KvVal::Str(arch.into()))];
        v.extend(
            extra
                .iter()
                .map(|(k, x)| (format!("{arch}.{k}"), x.clone())),
        );
        v
    }
    fn without(kvs: &[(String, KvVal)], suffix: &str) -> Vec<(String, KvVal)> {
        let mut v = kvs.to_vec();
        v.retain(|(k, _)| !k.ends_with(suffix));
        assert_eq!(v.len() + 1, kvs.len(), "{suffix}");
        v
    }

    /// 45 layers, every 4th an MLA layer, the others KDA.
    fn glm5_kvs(arch: &str) -> Vec<(String, KvVal)> {
        let heads = (0..45).map(|i| u64::from(i % 4 == 3)).collect();
        with_arch(
            arch,
            &[
                ("attention.head_count", KvVal::Int(64)),
                ("attention.head_count_kv", KvVal::IntArr(heads)),
                ("attention.key_length", KvVal::Int(512)),
                ("attention.key_length_mla", KvVal::Int(192)),
                ("attention.indexer.key_length", KvVal::Int(128)),
                ("attention.indexer.kpool", KvVal::Int(4)),
                ("attention.indexer.top_k", KvVal::Int(2048)),
                ("kda.head_dim", KvVal::Int(128)),
                ("ssm.conv_kernel", KvVal::Int(4)),
            ],
        )
    }

    fn qwen4_kvs() -> Vec<(String, KvVal)> {
        let ratios = (0..40).map(|i| if i % 4 == 3 { 4 } else { 0 }).collect();
        qwen_kvs(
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
        )
    }

    fn deepseek41_kvs(sources: Vec<u64>) -> Vec<(String, KvVal)> {
        let mut ratios = vec![0, 0];
        ratios.extend([2; 18]);
        ratios.extend([1; 20]);
        with_arch(
            "deepseek41",
            &[
                ("attention.key_length", KvVal::Int(512)),
                ("attention.indexer.key_length", KvVal::Int(128)),
                ("attention.sliding_window", KvVal::Int(128)),
                ("attention.compress_ratios", KvVal::IntArr(ratios)),
                ("attention.kv_source_layers", KvVal::IntArr(sources)),
            ],
        )
    }

    #[test]
    fn glm5_state_is_pinned() {
        use KvCacheType::{F16, Q8_0};
        for arch in ["glm5next", "glm5-next"] {
            let g = glm5_kvs(arch);
            assert_eq!(terms(&g, 45, F16), (19_712, 152_633_344, 11, 2_052));
            assert_eq!(terms(&g, 45, Q8_0), (14_432, 152_633_344, 11, 2_052));
        }
    }

    #[test]
    fn qwen35_state_is_pinned() {
        use KvCacheType::{F16, Q8_0};
        for arch in ["qwen35moe", "qwen35", "qwen3next"] {
            let interval = qwen_kvs(arch, &[("full_attention_interval", KvVal::Int(4))]);
            assert_eq!(terms(&interval, 40, F16), (20_480, 65_863_680, 10, 0));
            assert_eq!(terms(&interval, 40, Q8_0), (10_880, 65_863_680, 10, 0));
            let mut flags = vec![1u64; 40];
            flags[0] = 0;
            let recurrent = qwen_kvs(
                arch,
                &[("attention.recurrent_layers", KvVal::IntArr(flags))],
            );
            assert_eq!(terms(&recurrent, 40, F16), (2_048, 85_622_784, 1, 0));
        }
    }

    #[test]
    fn qwen4_state_is_pinned() {
        use KvCacheType::{F16, Q8_0};
        let q = qwen4_kvs();
        assert_eq!(terms(&q, 40, F16), (25_600, 66_158_592, 10, 2_052));
        assert_eq!(terms(&q, 40, Q8_0), (13_600, 66_158_592, 10, 2_052));
        // Without ratios the indexer is the pooling one.
        let mut pooled = without(&q, "compress_ratios");
        pooled.push(("qwen4exp.attention.indexer.kpool".into(), KvVal::Int(4)));
        assert_eq!(terms(&pooled, 40, F16), (28_160, 66_158_592, 10, 2_052));
    }

    #[test]
    fn deepseek41_state_is_pinned() {
        use KvCacheType::{F16, Q8_0};
        let d = deepseek41_kvs(vec![2, 8, 14, 20]);
        assert_eq!(terms(&d, 40, F16), (3_200, 94_371_840, 4, 0));
        assert_eq!(terms(&d, 40, Q8_0), (1_700, 50_135_040, 4, 0));
    }

    #[test]
    fn unknown_arch_state_is_pinned() {
        use KvCacheType::{F16, Q8_0};
        let gqa = kvs(&[
            ("attention.head_count_kv", KvVal::Int(4)),
            ("attention.key_length", KvVal::Int(128)),
        ]);
        assert_eq!(terms(&gqa, 2, F16), (4_096, 0, 2, 0));
        // GLM's header under another name: its indexer follows the K type.
        let hybrid = glm5_kvs("a");
        assert_eq!(terms(&hybrid, 45, F16), (19_712, 152_633_344, 11, 2_052));
        assert_eq!(terms(&hybrid, 45, Q8_0), (10_472, 152_633_344, 11, 2_052));
    }

    #[test]
    fn state_refusals_are_pinned() {
        use KvCacheType::{F16, Q8_0};
        let glm5 = glm5_kvs("glm5next");
        let same = |k: &[(String, KvVal)], n| refusal(k, n, F16, F16);
        assert_eq!(
            same(&without(&glm5, "head_count_kv"), 45),
            "missing attention.head_count_kv"
        );
        assert_eq!(
            same(&without(&glm5, "attention.key_length"), 45),
            "missing or invalid attention.key_length"
        );
        assert_eq!(
            same(&without(&glm5, "kda.head_dim"), 45),
            "recurrent layers without kda.head_dim"
        );
        assert_eq!(
            refusal(&glm5, 45, Q8_0, F16),
            "MLA model needs equal K and V cache types, got q8_0 / f16"
        );
        let odd = kvs(&[
            ("attention.head_count_kv", KvVal::Int(1)),
            ("attention.key_length", KvVal::Int(8)),
        ]);
        assert_eq!(
            refusal(&odd, 1, Q8_0, Q8_0),
            "q8_0 KV cache: head length 8 is not a multiple of the type's block"
        );

        for arch in ["qwen35moe", "qwen4exp"] {
            let short = [("attention.recurrent_layers", KvVal::IntArr(vec![1; 39]))];
            assert_eq!(
                same(&qwen_kvs(arch, &short), 40),
                "attention.recurrent_layers has fewer than 40 entries"
            );
            let zero = [("full_attention_interval", KvVal::Int(0))];
            assert_eq!(
                same(&qwen_kvs(arch, &zero), 40),
                "full_attention_interval is 0"
            );
            let ssm = [("ssm.inner_size", KvVal::Int(4000))];
            assert_eq!(
                same(&qwen_kvs(arch, &ssm), 40),
                "inconsistent ssm dims: inner 4000, state 128, groups 16, rank 32"
            );
        }

        // With several faults, the first check names its own.
        let mut faults = vec![
            (
                "attention.compress_ratios",
                KvVal::IntArr(vec![0, 0, 0, 2, 0, 0, 0, 4]),
            ),
            ("ssm.inner_size", KvVal::Int(4000)),
        ];
        let mixed = "qwen4exp attention.compress_ratios mix non-zero ratios";
        assert_eq!(same(&qwen_kvs("qwen4exp", &faults), 8), mixed);
        faults.push(("attention.key_length_mla", KvVal::Int(1)));
        assert_eq!(
            refusal(&qwen_kvs("qwen4exp", &faults), 8, F16, Q8_0),
            "MLA model needs equal K and V cache types, got f16 / q8_0"
        );

        let ds = deepseek41_kvs(vec![2]);
        for (key, text) in [
            (
                "attention.key_length",
                "missing or invalid attention.key_length",
            ),
            (
                "indexer.key_length",
                "missing or invalid attention.indexer.key_length",
            ),
            ("compress_ratios", "missing attention.compress_ratios"),
            ("kv_source_layers", "missing attention.kv_source_layers"),
        ] {
            assert_eq!(same(&without(&ds, key), 40), text);
        }
        for il in [1, 40] {
            assert_eq!(
                same(&deepseek41_kvs(vec![2, il]), 40),
                format!("kv source layer {il} has no compress ratio")
            );
        }
        let mut odd = ds;
        odd[1].1 = KvVal::Int(8);
        assert_eq!(
            refusal(&odd, 40, Q8_0, Q8_0),
            "q8_0 KV cache: head length 8 is not a multiple of the type's block"
        );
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
