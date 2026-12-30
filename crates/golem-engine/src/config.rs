//! Engine configuration (tech design §7.2 defaults).

use std::path::PathBuf;

/// Knobs for constructing a llama.cpp context and running the decode loop.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Path to the GGUF model file; empty until a model is selected.
    pub model_path: PathBuf,
    /// Context size (KV cache slots).
    pub n_ctx: u32,
    /// Maximum tokens per llama_decode batch.
    pub batch_tokens: u32,
    /// Maximum tokens to generate per completion (a request's `max_tokens`
    /// overrides it).
    pub n_predict: u32,
    /// Decode slots (concurrent sequences). Only 1 is accepted until the
    /// multi-slot scheduler lands.
    pub parallel: u32,
    /// CPU threadpool size (§7.2 as amended by R-15: physical cores / 2,
    /// min 1 — CPU-side ops still run on these: sampling, the non-offloaded
    /// tail, tokenizer, ids readback). Target: 16 physical cores → 8.
    pub threads: u32,
    /// Model layers to offload to the GPU (`llama_model_params::n_gpu_layers`,
    /// llama.h): 0 keeps the whole model on CPU — the CI-leg default.
    pub n_gpu_layers: u32,
    /// Force Flash Attention (`LLAMA_FLASH_ATTN_TYPE_ENABLED` on the context
    /// params); `false` leaves llama.cpp's `AUTO` default untouched.
    pub flash_attn_on: bool,
    /// K cache element type (`llama_context_params::type_k`, `--cache-type-k`).
    pub cache_type_k: golem_plan::KvCacheType,
    /// V cache element type (`llama_context_params::type_v`, `--cache-type-v`);
    /// a quantized V needs Flash Attention, which llama turns on from AUTO.
    pub cache_type_v: golem_plan::KvCacheType,
    /// Expert (MoE) FFN weights of the first N layers pinned to CPU buffers via
    /// `tensor_buft_overrides` — the public-API equivalent of the vendor's
    /// `-ncmoe N` flag (a common/arg.cpp path unreachable through libllama at
    /// this pin). `None` keeps the llama.cpp default (no overrides).
    pub cpu_moe_layers: Option<u32>,
    /// RAM expert pool size in GiB (P3, §5.4). **0 = off** (the default): no
    /// pool is built, hooks stay unset, decode is byte-identical upstream
    /// (T4 invariant). The CLI computes a suggestion but always passes an
    /// explicit whole-GiB value.
    pub ram_experts_gib: u64,
    /// Per-(layer, kind) device expert-slab size, in experts (§3.4 as amended
    /// for the slot-indirected cache). **0 (the default) = derive from free
    /// VRAM at pool enable** (half of free, bounded; never unlimited —
    /// unbounded slabs OOM the 24 GiB card on the real model). A routed set
    /// larger than K aborts loudly, so a K below the model's top-k is rejected at enable.
    pub device_cache_experts: u32,
    /// Store reader threads per drain (§5.4 `--io-threads`); `None` derives
    /// one thread per physical drive hosting an eligible replica.
    pub io_threads: Option<usize>,
    /// Derived store reader threads per physical drive (§5.2, D-12: 1–2);
    /// 0 = `golem_store::DEFAULT_IO_DEPTH` (2). Ignored when `io_threads` is
    /// set.
    pub io_depth: u32,
    /// Interleave the RAM expert pool's pages across every NUMA node
    /// (`MPOL_INTERLEAVE` while the arena faults in); `false` keeps the
    /// first-touch policy. A no-op on one node.
    pub numa_interleave: bool,
    /// Store reads must go `O_DIRECT` (§5.4): a replica without a direct
    /// handle, or a direct read failure, fails the read instead of falling
    /// back to buffered + `DONTNEED`. Needs a manifest or `read_paths`.
    /// `false` keeps the probe-and-fall-back behaviour.
    pub o_direct: bool,
    /// Pooled expert H2D on a dedicated copy stream overlapping compute.
    /// Not implemented by the vendored scheduler: `true` is refused at load.
    pub async_h2d: bool,
    /// Role-major expert page-in (§3.4 P3): a disk-missed unit whose down
    /// plane is not needed by the current split segment gets gate/up read
    /// and handed to the H2D first, its down plane read on a background
    /// reader thread and joined before the down segment or the step end.
    /// Off: no thread, single-phase page-in.
    pub role_major_pagein: bool,
    /// Device-side landed wait (ABI v20): decode MoE layers publish
    /// their routed ids to a mapped ring and the GPU waits on device for the
    /// experts to land, served by a controller thread instead of a host sync
    /// per layer. Needs `async_h2d`, the RAM pool and a HIP substrate;
    /// excludes CPU expert math and exclusive residency. `Off` keeps the
    /// host-sync path.
    pub device_wait: DeviceWait,
    /// Share of the §10 planner's `device_expert_cache` allowance the
    /// derived K may use (1.0 = all of it). No effect with an explicit K.
    pub vram_experts_frac: f32,
    /// VRAM the §10 plan holds back for other GPU clients (`vram_reserve`):
    /// `None` = [`golem_plan::default_vram_reserve`] of the device total,
    /// `Some(0)` = none (headless). Neither `vram_experts_frac` nor an
    /// explicit K can claim it.
    pub vram_reserve_bytes: Option<u64>,
    /// Decode-only CPU/GPU hybrid expert math (design §1 O1): a share of
    /// each layer's RAM-resident slab misses is multiplied on the CPU from
    /// the pool instead of copied to the device. Needs the RAM expert pool
    /// and a GPU substrate. `false` keeps the output byte-identical.
    pub cpu_expert_math: bool,
    /// Share of a layer's eligible slab misses sent to the CPU, in (0, 1].
    pub cpu_expert_frac: f32,
    /// CPU expert math worker threads (default 8).
    pub cpu_expert_threads: u32,
    /// Model manifest (§4.2) for the store-backed expert source: when set,
    /// the P3 slow path reads expert planes from the manifest's replica set
    /// through the shared chunk queue; `None` (the default) reads the single
    /// GGUF replica via pread.
    pub manifest_path: Option<PathBuf>,
    /// Copies of the model by disk, primary first; `model_path` is in the
    /// primary. Empty: `manifest_path` alone names the replicas.
    pub read_paths: Vec<golem_store::ReadCopy>,
    /// §11 per-step timing CSV destination: when set, each generation step's
    /// timings are recorded and flushed at turn end; `None` (the default)
    /// records nothing.
    pub timing_csv: Option<PathBuf>,
    /// Jinja chat template overriding the model's own (`None`: model
    /// metadata, else chatml).
    pub chat_template: Option<String>,
    /// EXL3 mode: folder of the original shards that hold the Engram tables.
    pub engram_dir: Option<PathBuf>,
    /// Routing-trace destination (§11 timing-CSV pattern): when set, every
    /// routing readback is appended to a preallocated per-step ring and
    /// flushed at turn end as `step\tphase\tlayer\tid,id,...` under a
    /// `# golem-routing-trace v2` header; `None` (the default) traces
    /// nothing — the trampoline's only cost is one `Option` check.
    pub routing_trace: Option<PathBuf>,
    /// Warm-start directory (§6.3 warm-up, §11): when set, the engine's
    /// `scores-<model fingerprint>.txt` in it restores the §6.2 policy words and step at enable and pre-fills
    /// the RAM pool in the background; [`crate::session::Session::save_warm_state`]
    /// writes it. `None` (the default) starts cold and saves nothing.
    pub warm_state_dir: Option<PathBuf>,
    /// P2 evict-first order (§6.2). The policy replay puts the decayed score
    /// ahead of recency on real traces.
    pub vram_order: VramOrder,
    /// §6.5 next-layer prediction (P5): `Off` (the default) builds no
    /// prediction nodes and runs no prefetch thread.
    pub prefetch: PrefetchMode,
    /// Layers ahead each MoE layer predicts (1 = the next layer only).
    pub prefetch_lookahead: u32,
    /// Weak-gate miss policy (research): needs the RAM expert pool, refused
    /// with `cpu_expert_math`.
    pub miss_policy: MissPolicy,
    /// Gate-weight threshold under which `miss_policy` acts.
    pub miss_threshold: f32,
    /// Writes every sampled logits row (and token) to this file (`GKLD`
    /// format); requires `ignore_eos`.
    pub kld_dump: Option<PathBuf>,
    /// Teacher-forces the tokens of a `kld_dump` file instead of the sampled
    /// ones; requires `ignore_eos`.
    pub kld_force: Option<PathBuf>,
    /// RAM/VRAM expert residency (§6.3 O10): `Inclusive` (the default) keeps
    /// an expert's pool slot while its VRAM copy exists; `Exclusive` releases
    /// the pool slot once the H2D lands and D2Hs evictions back into the
    /// pool. Exclusive stays opt-in until the A/B proves it on decode.
    pub residency: Residency,
    /// VRAM victim ring slots for exclusive-residency eviction D2H (§6.3
    /// O10): `0` (the default) = off. Each slot is 3 × max plane stride; an
    /// evicted unit's planes go slab → ring on the compute stream and ring →
    /// host on a dedicated D2H stream, off the stolen slot's refill path.
    /// Target (UD-Q4_K_XL): max plane ≈ 6.88 MB → slot ≈ 20.6 MB; 16 slots
    /// ≈ 330 MB ≈ 1.4% of 24 GiB, priced off the derived K's budget. Needs
    /// `Exclusive`, the RAM pool, the HIP substrate and a single GPU.
    pub victim_ring_slots: u32,
    /// Prefill layer streaming (§7.6, `--prefill-stream`): prompt chunks of
    /// `prefill_ubatch` tokens stream each expert plane through
    /// double-buffered device slabs instead of paging misses into the pool.
    /// Off by default; auto-disabled at enable when the VRAM budget cannot
    /// fit both the stream slabs and a K ≥ top-k (a warning, never an error).
    pub prefill_stream: bool,
    /// Streamed prefill ubatch (`--prefill-ubatch`); `n_ubatch` of the
    /// context when `prefill_stream` is on. In exl3 mode the prompt chunk,
    /// with or without `prefill_stream`. 0 = 2048 (the §7.6 default).
    pub prefill_ubatch: u32,
    /// Minimum prompt-tail length that still streams (`--prefill-stream-min`):
    /// below it the chunk takes the per-token path (streaming a whole-plane
    /// ubatch costs ≥ one disk pass regardless of chunk size).
    pub prefill_stream_min: u32,
    /// Routed-share switch (`--prefill-stream-routed-max`): above this share
    /// of the ubatch's routed experts a plane streams whole instead of
    /// routed-only (BMoE's 0.85; Golem measures its own crossover).
    pub prefill_stream_routed_max: f32,
    /// Gate-plane warm for streamed prefill (`--prefill-gate`): `Whole` (the
    /// default) until `Predicted` measurably wins on disk bytes per ubatch.
    pub prefill_gate: PrefillGate,
    /// State-snapshot arena bytes (§7.1): `Some(0)` disables snapshots (and
    /// the floor rule); `None` = planner default `max(2 GiB, 2 × floor)`;
    /// any other value must be ≥ the floor `parallel × snapshot_bytes(n_ctx)`
    /// (one full-context snapshot per slot) or the load is refused.
    pub snapshot_ram_bytes: Option<u64>,
    /// Header facts the caller already parsed (snapshot floor sizing);
    /// `None` = the engine reads them from `model_path`.
    pub model_facts: Option<golem_plan::ModelFacts>,
    /// R-15: CPUs the store read queue and prefetch threads pin themselves
    /// to at spawn (the non-V-cache CCD); `None` leaves them unpinned.
    pub io_cpuset: Option<golem_store::sys::CpuSet>,
    /// R-15: CPUs the thread calling `Session::new` pins itself to before
    /// anything loads (the V-cache CCD), so ggml's threadpool and every
    /// load-time thread inherit it; `None` leaves affinity untouched.
    pub decode_cpuset: Option<golem_store::sys::CpuSet>,
    /// The cpusets came from `--pin auto` detection: a decode pin failure
    /// warns and continues instead of failing the load.
    pub pin_auto: bool,
    /// R-8 start check: full SHA-256 of every shard instead of the sampled
    /// windows (`--full-verify`). The check runs only with a manifest.
    pub full_verify: bool,
    /// End-of-generation tokens are never sampled: the sampler chain starts
    /// with a −∞ logit bias on every EOG token, so a turn runs to its token
    /// limit (fixed-length benchmarks). `false` stops at EOG as usual.
    pub ignore_eos: bool,
}

/// R-15 default CPU threadpool: physical cores / 2 (min 1), logical / 2
/// when the physical count is unknown.
pub fn default_threads() -> u32 {
    let phys = sysinfo::System::new().physical_core_count();
    let n = phys.unwrap_or_else(|| std::thread::available_parallelism().map_or(2, |n| n.get()));
    (n / 2).max(1) as u32
}

/// RAM/VRAM expert residency policy (§6.3 O10, `--residency`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Residency {
    /// An expert may live in both tiers (today's behaviour).
    #[default]
    Inclusive,
    /// At most one tier holds an expert: promotion releases the pool slot,
    /// VRAM eviction copies back into the pool or drops.
    Exclusive,
}

/// Streamed-prefill gate-plane warm (§7.6.3, `--prefill-gate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefillGate {
    /// Layer L's readback warms layer L+1's whole gate plane.
    #[default]
    Whole,
    /// Layer L's readback warms layer L+1's gate with the previous ubatch's
    /// L+1 routed set; L+1's own readback stages the misses.
    Predicted,
}

impl std::str::FromStr for PrefillGate {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "whole" => Ok(Self::Whole),
            "predicted" => Ok(Self::Predicted),
            _ => Err(format!("want whole or predicted, got {s:?}")),
        }
    }
}

/// Device-side landed wait mode (`--device-wait`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeviceWait {
    /// Host sync per MoE layer (the ids-readback path).
    #[default]
    Off,
    /// Stream wait-value when the device supports it, else the wait kernel.
    On,
    /// Always the wait-kernel fallback (A/B and devices without stream wait).
    Kernel,
}

impl std::str::FromStr for DeviceWait {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "off" | "false" => Ok(Self::Off),
            "on" | "true" => Ok(Self::On),
            "kernel" => Ok(Self::Kernel),
            _ => Err(format!("device_wait: expected off|on|kernel, got {s:?}")),
        }
    }
}

/// What a P5 next-layer prediction drives (§6.5, `--prefetch`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefetchMode {
    /// No prediction.
    #[default]
    Off,
    /// Predicted experts are shielded from RAM-pool eviction; no extra I/O.
    Protect,
    /// Predicted experts missing from the pool are read at prefetch priority.
    Read,
}

/// Research policy for weak-gate VRAM misses (decode only, never the default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MissPolicy {
    /// Every routed expert is computed.
    #[default]
    Off,
    /// A non-resident expert under the threshold is dropped and the kept
    /// gate weights are renormalized to the original sum.
    Drop,
    /// A non-resident expert under the threshold is replaced by the resident
    /// expert with the highest router probability.
    Substitute,
}

impl std::str::FromStr for MissPolicy {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "off" => Ok(Self::Off),
            "drop" => Ok(Self::Drop),
            "substitute" => Ok(Self::Substitute),
            _ => Err(format!("want off, drop or substitute, got {s:?}")),
        }
    }
}

/// How the P2 slab picks its victim among a layer's non-routed slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VramOrder {
    /// Least recently routed first.
    Recency,
    /// Lowest §6.2 decayed score first.
    #[default]
    Score,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::new(),
            n_ctx: 256,
            batch_tokens: 512,
            n_predict: 64,
            parallel: 1,
            threads: default_threads(),
            n_gpu_layers: 0,
            flash_attn_on: false,
            cache_type_k: golem_plan::KvCacheType::F16,
            cache_type_v: golem_plan::KvCacheType::F16,
            cpu_moe_layers: None,
            ram_experts_gib: 0,
            device_cache_experts: 0,
            io_threads: None,
            io_depth: 0,
            numa_interleave: false,
            o_direct: false,
            async_h2d: false,
            role_major_pagein: false,
            device_wait: DeviceWait::Off,
            vram_experts_frac: 1.0,
            vram_reserve_bytes: None,
            cpu_expert_math: false,
            cpu_expert_frac: 0.7,
            cpu_expert_threads: 8,
            manifest_path: None,
            read_paths: Vec::new(),
            timing_csv: None,
            routing_trace: None,
            warm_state_dir: None,
            vram_order: VramOrder::default(),
            prefetch: PrefetchMode::default(),
            prefetch_lookahead: 1,
            miss_policy: MissPolicy::Off,
            miss_threshold: 0.0,
            kld_dump: None,
            kld_force: None,
            residency: Residency::default(),
            victim_ring_slots: 0,
            prefill_stream: false,
            prefill_ubatch: 2048,
            prefill_stream_min: 256,
            prefill_stream_routed_max: 0.85,
            prefill_gate: PrefillGate::default(),
            // Off by default: only the CLI asks for the planner-sized arena.
            snapshot_ram_bytes: Some(0),
            model_facts: None,
            chat_template: None,
            engram_dir: None,
            io_cpuset: None,
            decode_cpuset: None,
            pin_auto: false,
            full_verify: false,
            ignore_eos: false,
        }
    }
}

impl std::str::FromStr for Residency {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "inclusive" => Ok(Self::Inclusive),
            "exclusive" => Ok(Self::Exclusive),
            _ => Err(format!("want inclusive or exclusive, got {s:?}")),
        }
    }
}

impl std::str::FromStr for PrefetchMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "off" => Ok(Self::Off),
            "protect" => Ok(Self::Protect),
            "read" => Ok(Self::Read),
            _ => Err(format!("want off, protect or read, got {s:?}")),
        }
    }
}

impl std::str::FromStr for VramOrder {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "score" => Ok(Self::Score),
            "recency" => Ok(Self::Recency),
            _ => Err(format!("want score or recency, got {s:?}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_design() {
        let c = EngineConfig::default();
        assert_eq!(c.n_ctx, 256);
        assert_eq!(c.batch_tokens, 512);
        assert_eq!(c.n_predict, 64);
        assert!(c.threads >= 1, "threadpool never empty");
        if let Some(p) = sysinfo::System::new().physical_core_count() {
            assert_eq!(c.threads, (p / 2).max(1) as u32, "R-15: physical / 2");
        }
        assert_eq!(c.model_path, PathBuf::new());
        assert_eq!(
            c.n_gpu_layers, 0,
            "default offloads nothing (CI leg unchanged)"
        );
        assert!(!c.flash_attn_on, "default leaves flash attention at AUTO");
        assert_eq!(c.cpu_moe_layers, None, "default writes no buft overrides");
        assert_eq!(c.ram_experts_gib, 0, "RAM expert pool defaults off (T4)");
        assert_eq!(
            c.device_cache_experts, 0,
            "0 = unset: the engine derives a bounded K from free VRAM at enable"
        );
        assert_eq!(
            c.io_threads, None,
            "io threads default to the derived per-drive count"
        );
        assert!(!c.cpu_expert_math, "CPU expert math defaults off");
        assert_eq!(c.cpu_expert_frac, 0.7);
        assert_eq!(c.cpu_expert_threads, 8);
    }
}
