//! `golem run` (tech design §9): greedy decode of a local model, either
//! one-shot via `--prompt` or as a stdin multi-turn chat REPL.

use std::error::Error;
use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::engine::Mode;
use crate::sys::Input;
use golem_engine::FinishReason;
use golem_engine::config::{
    DeviceWait, EngineConfig, PrefetchMode, PrefillGate, Residency, VramOrder,
};

/// Arguments of the `run` subcommand (tech design §9). Engine flags resolve
/// through §9.4 precedence ([`crate::config`]).
#[derive(Debug, clap::Args)]
pub struct RunArgs {
    /// Path to the GGUF model file (first shard of a split), or to the EXL3
    /// folder with `mode = "exl3"` in `golem.toml`; else `GOLEM_MODEL`, else
    /// `model` in `golem.toml`. When none is set, `golem run` prints the full
    /// flag list and exits.
    pub model: Option<PathBuf>,
    /// One-shot prompt text; when omitted, the stdin chat REPL runs instead.
    #[arg(long)]
    pub prompt: Option<String>,
    /// Write a T2 parity dump (JSONL: line-1 header, then one record per
    /// generation step) to this file instead of streaming the completion;
    /// requires `--prompt`. Model identity in the dump is sha256 + byte size,
    /// never a path.
    #[arg(long, value_name = "FILE")]
    pub parity_dump: Option<PathBuf>,
    /// With no compatible instance running, start a detached `serve` and
    /// attach to it; it keeps running after this session ends.
    #[arg(long, conflicts_with = "new")]
    pub keep: bool,
    /// Load in-process even when a running instance could serve this.
    #[arg(long)]
    pub new: bool,
    /// Skip the O5 admission check against running instances and the RAM fit.
    #[arg(long)]
    pub allow_overcommit: bool,
    /// Never sample an end-of-generation token: every completion runs to
    /// `--n-predict` (fixed-length benchmarks). Always in-process: a served
    /// instance builds its own sampler chain.
    #[arg(long, conflicts_with = "keep")]
    pub ignore_eos: bool,
    /// Research: score the documents of a JSONL FILE (`id`, `domain`,
    /// `tokens`) into `--nll-out`; compare runs with `cargo run -p xtask -- nll`.
    #[arg(long, value_name = "FILE", requires = "nll_out", conflicts_with_all = ["prompt", "keep", "parity_dump"])]
    pub nll_tokens: Option<PathBuf>,
    /// Per-token NLL of `--nll-tokens`, one line per document. Documents
    /// already in FILE are skipped, so an interrupted run continues.
    #[arg(long, value_name = "FILE", requires = "nll_tokens")]
    pub nll_out: Option<PathBuf>,
    #[command(flatten)]
    pub engine: EngineArgs,
}

/// Engine flags shared by `run` and `serve`.
#[derive(Debug, clap::Args)]
pub struct EngineArgs {
    /// Maximum tokens to generate per completion (engine §7.2 default: 64).
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub n_predict: Option<u32>,
    /// Context size in KV cache slots (engine §7.2 default: 256).
    #[arg(long, value_parser = clap::value_parser!(u32).range(2..))]
    pub ctx: Option<u32>,
    /// CPU threadpool size (R-15 default: physical cores / 2, min 1). The
    /// calibration matrix runs reference-vs-reference legs at differing
    /// thread counts (cpu-t16 vs cpu-t4), so the suite driver injects this
    /// flag per leg.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..))]
    pub threads: Option<u32>,
    /// 0 keeps the whole model on CPU (the CI-leg default); an omitted flag
    /// infers 99 on HIP builds (hardware-parity legs pass it explicitly), 0 on
    /// CPU. Without any GPU offload a "hip"-labeled binary would silently run
    /// on CPU.
    #[arg(long, value_parser = clap::value_parser!(u32))]
    pub n_gpu_layers: Option<u32>,
    /// Force Flash Attention on (`EngineConfig::flash_attn_on` —
    /// `LLAMA_FLASH_ATTN_TYPE_ENABLED`); without it llama.cpp's AUTO default
    /// applies. Hardware parity legs run `fa = on` on both backends.
    #[arg(long)]
    pub flash_attn: bool,
    /// K cache element type (f16 default; f32, bf16, q8_0, q4_0, q4_1,
    /// iq4_nl, q5_0, q5_1). The plan prices the KV term at this type, and a
    /// `golem optimize` profile applies only to the `k`/`v` pair it was
    /// measured under.
    #[arg(long, value_name = "TYPE")]
    pub cache_type_k: Option<golem_plan::KvCacheType>,
    /// V cache element type (same set as `--cache-type-k`); llama.cpp turns
    /// Flash Attention on for a quantized V. MLA models need it equal to
    /// `--cache-type-k`. A `golem optimize` profile applies only to the
    /// `k`/`v` pair it was measured under.
    #[arg(long, value_name = "TYPE")]
    pub cache_type_v: Option<golem_plan::KvCacheType>,
    /// Expert (MoE) FFN weights of the first N layers pinned to CPU buffers
    /// (`EngineConfig::cpu_moe_layers` — the public-API equivalent of the
    /// vendor's `-ncmoe N`; unset keeps the llama.cpp default). The hardware
    /// HIP leg combines this with `--n-gpu-layers` to reproduce `-ncmoe 45`.
    #[arg(long, value_parser = clap::value_parser!(u32))]
    pub cpu_moe_layers: Option<u32>,
    /// RAM expert pool size in GiB (P3, §5.4); 0/omitted keeps the pool off.
    /// Fractional GiB are floored to whole GiB (the engine config is whole-GiB).
    /// The pool is `mlock`ed: before loading anything, the preflight checks
    /// `RLIMIT_MEMLOCK` and available RAM, and fails with an actionable
    /// suggestion instead of failing mid-load. With an inferred manifest or
    /// `read_paths` but no explicit size, the pool is sized to the preflight
    /// cap itself.
    #[arg(long, value_name = "GIB")]
    pub ram_experts_gib: Option<f64>,
    /// Per-layer device expert-slab size in experts
    /// (`EngineConfig::device_cache_experts`); omitted/0 derives it from free
    /// VRAM, which needs a GPU backend — CPU pooled runs must set it. Must be
    /// at least the model's top-k.
    #[arg(long, value_name = "EXPERTS")]
    pub device_cache_experts: Option<u32>,
    /// Store reader threads per drain (§5.4, `EngineConfig::io_threads`);
    /// omitted derives one thread per physical drive hosting an eligible
    /// replica (D-12: per-drive threads, never per-file).
    #[arg(long, value_name = "N")]
    pub io_threads: Option<usize>,
    /// Derived store reader threads per physical drive (D-12: 1–2; default
    /// 2); `--io-threads` overrides the derived count.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..=8))]
    pub io_depth: Option<u32>,
    /// Interleave the RAM expert pool across NUMA nodes (no-op on one node).
    #[arg(long)]
    pub numa_interleave: bool,
    /// Require `O_DIRECT` store reads: fail instead of falling back to
    /// buffered + DONTNEED. Needs a manifest or `read_paths`.
    #[arg(long)]
    pub o_direct: bool,
    /// Pooled H2D on a dedicated HIP copy stream (needs the RAM expert
    /// pool; refused on the CPU substrate).
    #[arg(long, hide = true)]
    pub async_h2d: bool,
    /// Role-major expert page-in: hand a disk-missed expert's gate/up
    /// planes to the GPU before its down plane lands (background down
    /// reader; needs the RAM expert pool).
    #[arg(long)]
    pub role_major_pagein: bool,
    /// Device-side landed wait: `on` publishes each decode MoE layer's
    /// routed ids to a mapped ring and waits on the GPU for its experts to
    /// land (stream wait-value, else a wait kernel) instead of a host sync
    /// per layer; `kernel` forces the wait-kernel fallback; `off` (default)
    /// keeps the host-sync path. Needs `--async-h2d`, the RAM expert pool on
    /// a HIP device, inclusive residency, no `--cpu-expert-math`, and
    /// top-k <= 32; refused at load otherwise.
    #[arg(long, value_name = "MODE")]
    pub device_wait: Option<DeviceWait>,
    /// Share of the planner's device-expert-cache allowance a derived
    /// `--device-cache-experts` may use, in (0, 1] (default 1).
    #[arg(long, value_name = "FRAC")]
    pub vram_experts_frac: Option<f32>,
    /// VRAM in GiB held back for other GPU clients (compositor, browsers)
    /// that grow after load; neither `--vram-experts-frac` nor an explicit
    /// `--device-cache-experts` can claim it. Omitted = max(1.5 GiB, 6 % of
    /// device VRAM); 0 for a headless box.
    #[arg(long, value_name = "GIB", value_parser = parse_gib)]
    pub vram_reserve_gib: Option<f64>,
    /// Decode-only CPU/GPU hybrid expert math: multiply a share of each
    /// layer's RAM-resident slab misses on the CPU instead of copying them
    /// to the GPU (needs the RAM expert pool; refused on the CPU substrate).
    #[arg(long)]
    pub cpu_expert_math: bool,
    /// Share of a layer's eligible slab misses `--cpu-expert-math` sends to
    /// the CPU, in (0, 1] (default 0.7).
    #[arg(long, value_name = "FRAC")]
    pub cpu_expert_frac: Option<f32>,
    /// `--cpu-expert-math` worker threads (default 8).
    #[arg(long, hide = true, value_name = "N")]
    pub cpu_expert_threads: Option<u32>,
    /// Ignore the saved `golem optimize` profile for this model.
    #[arg(long)]
    pub no_optimize_profile: bool,
    /// Model manifest (§4.2): the P3 expert pool then reads expert planes
    /// from the manifest's replica set through the shared chunk queue
    /// (striped, CRC-checked) instead of the single GGUF replica. Omitted →
    /// `manifest.json` next to the model file, when present. EXL3 mode reads
    /// experts from its replicas; omitted → `manifest.json` in the model
    /// folder.
    #[arg(long, value_name = "PATH")]
    pub manifest: Option<PathBuf>,
    /// §11 per-step timing CSV destination: opened/truncated with a header
    /// (engine version, fork commit, resolved config), then one row per
    /// generation decode step, flushed at each turn end. H2D columns are
    /// measured with `--async-h2d` (copy-stream event pairs), else
    /// `unmeasured`. Holds `--n-predict` rows per turn (extra rows are
    /// counted as `# dropped_rows`): under `serve`, set it ≥ the clients'
    /// `max_tokens`. `serve` appends each finished request; refused with
    /// `--parallel` > 1.
    #[arg(long, value_name = "FILE")]
    pub timing_csv: Option<PathBuf>,
    /// Per-step routing-trace destination (design §2.3 step 4): a
    /// `# golem-routing-trace v2` header, then one `step\tphase\tlayer\titems`
    /// record per MoE layer per decode step, flushed at each turn end. A
    /// decode (`dc`) item is `id:gate_weight:tier` (tier `v`ram, `r`am,
    /// `d`isk, `c`pu; `-` when not read, e.g. batched decode); prefill and
    /// prediction items are bare ids.
    /// Requires the RAM expert pool (`--ram-experts-gib`); consumes no
    /// per-step heap when unset. `serve` appends each finished request;
    /// refused with `--parallel` > 1.
    #[arg(long, value_name = "FILE")]
    pub routing_trace: Option<PathBuf>,
    /// Research: policy for decode misses (not VRAM-resident) whose gate weight
    /// is below `--miss-threshold`: `off` (default), `drop` (skip the expert,
    /// renormalize the kept weights) or `substitute` (use the resident expert
    /// with the highest router probability). Needs the RAM expert pool.
    #[arg(long, value_name = "POLICY")]
    pub miss_policy: Option<golem_engine::config::MissPolicy>,
    /// Gate-weight threshold for `--miss-policy`.
    #[arg(long, value_name = "W")]
    pub miss_threshold: Option<f32>,
    /// Research: write every generated step's token and logits row to FILE
    /// (needs `--ignore-eos`); compare runs with `cargo run -p xtask -- kld`.
    #[arg(long, value_name = "FILE")]
    pub kld_dump: Option<PathBuf>,
    /// Research: teacher-force the tokens recorded in a `--kld-dump` FILE
    /// (needs `--ignore-eos`).
    #[arg(long, value_name = "FILE")]
    pub kld_force: Option<PathBuf>,
    /// P2 evict-first order among a layer's non-routed VRAM slots:
    /// `score` (§6.2 decayed score, the default) or `recency`.
    #[arg(long, value_name = "ORDER")]
    pub vram_order: Option<VramOrder>,
    /// §6.5 next-layer routing prediction (P5): `off` (default), `protect`
    /// (shield predicted experts from RAM eviction) or `read` (page predicted
    /// experts in at prefetch priority). Needs the RAM expert pool.
    #[arg(long, value_name = "MODE")]
    pub prefetch: Option<PrefetchMode>,
    /// Layers ahead each MoE layer predicts for `--prefetch` (default 1).
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u32).range(1..=4))]
    pub prefetch_lookahead: Option<u32>,
    /// RAM/VRAM expert residency (design §6.3 O10): `inclusive` (default)
    /// keeps an expert's pool slot while its VRAM copy exists; `exclusive`
    /// releases the pool slot once the H2D lands and copies evictions back
    /// into the pool (or drops them when a RAM victim scores higher). Needs
    /// the RAM expert pool. Exclusive is opt-in until the inclusive-vs-
    /// exclusive A/B proves it on decode tok/s.
    #[arg(long, value_name = "MODE")]
    pub residency: Option<Residency>,
    /// VRAM victim ring slots for `--residency exclusive` (design §6.3
    /// O10): eviction D2H goes through a device ring on its own stream,
    /// off the refill path. Each slot is 3 × the max plane stride (~20.6 MB
    /// at UD-Q4_K_XL). 0 (default) = off. Needs the HIP substrate.
    #[arg(long, value_name = "N")]
    pub victim_ring: Option<u32>,
    /// Prefill layer streaming (design §7.6): prompt chunks of
    /// `--prefill-ubatch` tokens stream each expert plane through
    /// double-buffered device slabs instead of paging misses into the pool.
    /// Needs the RAM expert pool. Auto-disabled with a warning when the
    /// stream slabs cannot fit alongside a K ≥ top-k device cache.
    #[arg(long)]
    pub prefill_stream: bool,
    /// Streamed prefill ubatch (`EngineConfig::prefill_ubatch`); the
    /// context's n_ubatch (and compute buffer) when `--prefill-stream` is
    /// on; in exl3 mode the prompt chunk, always. Default 2048 (§7.6).
    #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(1..))]
    pub prefill_ubatch: Option<u32>,
    /// Minimum prompt-tail length that still streams (`EngineConfig::
    /// prefill_stream_min`); shorter tails take the per-token path.
    #[arg(long, value_name = "TOKENS", value_parser = clap::value_parser!(u32).range(1..))]
    pub prefill_stream_min: Option<u32>,
    /// Routed-share switch above which a streamed plane fills whole instead
    /// of routed-only (hidden measurement knob).
    #[arg(long, hide = true)]
    pub prefill_stream_routed_max: Option<f32>,
    /// Streamed-prefill gate warm: `whole` (default) or `predicted` (the
    /// previous ubatch's routing, misses staged at the router; hidden
    /// measurement knob).
    #[arg(long, hide = true, value_name = "MODE")]
    pub prefill_gate: Option<PrefillGate>,
    /// State-snapshot arena in GiB (§7.1: turn N+1 restores turn N's prompt
    /// state and prefills only the delta). 0 disables snapshots; omitted =
    /// `max(2 GiB, 2 × floor)`, shrunk toward the floor (one full-context
    /// snapshot per slot) when RAM is short. Below the floor the load is
    /// refused (`golem_plan_infeasible`).
    #[arg(long, value_name = "GIB", value_parser = parse_gib)]
    pub snapshot_ram_gib: Option<f64>,
    /// R-15 CPU pinning: `auto` (default) pins the decode thread — and with
    /// it ggml's threadpool — to the V-cache CCD and the I/O threads to the
    /// other CCD; a no-op with one CCD. `off` leaves affinity alone.
    #[arg(long, value_name = "MODE")]
    pub pin: Option<Pin>,
    /// R-8: full SHA-256 of every shard at start instead of the sampled
    /// check (needs a manifest).
    #[arg(long)]
    pub full_verify: bool,
}

/// `--pin` values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pin {
    /// Pin when a V-cache CCD exists.
    Auto,
    /// Never pin.
    Off,
}

impl std::str::FromStr for Pin {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "off" => Ok(Self::Off),
            _ => Err(format!("want auto or off, got {s:?}")),
        }
    }
}

impl EngineArgs {
    /// Maps the CLI surface onto `EngineConfig` (flag name ↔ config field:
    /// `--ctx` → `n_ctx`, `--flash-attn` → `flash_attn_on`, the rest by
    /// name), each flag resolved flag > env `GOLEM_<FLAG>` > `golem.toml`
    /// > profile > engine default (§9.4).
    pub fn to_config(
        &self,
        model: PathBuf,
        l: &crate::config::Layers<'_>,
    ) -> Result<EngineConfig, crate::config::ConfigError> {
        let d = EngineConfig::default();
        let flag = |b: bool| b.then_some(true);
        let snapshot_ram_gib: Option<f64> = l.opt(self.snapshot_ram_gib, "snapshot_ram_gib")?;
        let pin = l.get(self.pin, "pin", Pin::Auto)?;
        let (decode_cpuset, io_cpuset) = match pin {
            Pin::Auto => golem_store::sys::detect_vcache_split()
                .map_or((None, None), |(v, rest)| (Some(v), Some(rest))),
            Pin::Off => (None, None),
        };
        let (cache_type_k, cache_type_v) = l.cache_types((self.cache_type_k, self.cache_type_v))?;
        Ok(EngineConfig {
            model_path: model,
            n_ctx: l.get(self.ctx, "ctx", d.n_ctx)?,
            n_predict: l.get(self.n_predict, "n_predict", d.n_predict)?,
            threads: l.get(self.threads, "threads", d.threads)?,
            n_gpu_layers: l.get(self.n_gpu_layers, "n_gpu_layers", 0)?,
            flash_attn_on: l.get(flag(self.flash_attn), "flash_attn", false)?,
            cache_type_k,
            cache_type_v,
            cpu_moe_layers: l.opt(self.cpu_moe_layers, "cpu_moe_layers")?,
            // Fractional GiB floor to the engine's whole-GiB unit; a value in
            // (0, 1) therefore disables the pool — the help text says so.
            ram_experts_gib: l
                .get(self.ram_experts_gib, "ram_experts_gib", 0.0f64)?
                .max(0.0) as u64,
            device_cache_experts: l.get(self.device_cache_experts, "device_cache_experts", 0)?,
            io_threads: l.opt(self.io_threads, "io_threads")?,
            io_depth: l.get(self.io_depth, "io_depth", d.io_depth)?,
            numa_interleave: l.get(flag(self.numa_interleave), "numa_interleave", false)?,
            o_direct: l.get(flag(self.o_direct), "o_direct", false)?,
            async_h2d: l.get(flag(self.async_h2d), "async_h2d", false)?,
            role_major_pagein: l.get(flag(self.role_major_pagein), "role_major_pagein", false)?,
            device_wait: l.get(self.device_wait, "device_wait", d.device_wait)?,
            vram_experts_frac: l.get(
                self.vram_experts_frac,
                "vram_experts_frac",
                d.vram_experts_frac,
            )?,
            vram_reserve_bytes: l
                .opt(self.vram_reserve_gib.map(Gib), "vram_reserve_gib")?
                .map(|Gib(g)| (g * (1u64 << 30) as f64) as u64),
            cpu_expert_math: l.get(flag(self.cpu_expert_math), "cpu_expert_math", false)?,
            cpu_expert_frac: l.get(self.cpu_expert_frac, "cpu_expert_frac", d.cpu_expert_frac)?,
            cpu_expert_threads: l.get(
                self.cpu_expert_threads,
                "cpu_expert_threads",
                d.cpu_expert_threads,
            )?,
            manifest_path: manifest_setting(self.manifest.clone(), l)?,
            read_paths: crate::disks::read_copies(&l.file, l.env)?,
            timing_csv: l.opt(self.timing_csv.clone(), "timing_csv")?,
            routing_trace: l.opt(self.routing_trace.clone(), "routing_trace")?,
            miss_policy: l.get(self.miss_policy, "miss_policy", d.miss_policy)?,
            miss_threshold: l.get(self.miss_threshold, "miss_threshold", d.miss_threshold)?,
            kld_dump: l.opt(self.kld_dump.clone(), "kld_dump")?,
            kld_force: l.opt(self.kld_force.clone(), "kld_force")?,
            vram_order: l.get(self.vram_order, "vram_order", d.vram_order)?,
            prefetch: l.get(self.prefetch, "prefetch", d.prefetch)?,
            prefetch_lookahead: l.get(self.prefetch_lookahead, "prefetch_lookahead", 1)?,
            residency: l.get(self.residency, "residency", d.residency)?,
            victim_ring_slots: l.get(self.victim_ring, "victim_ring_slots", d.victim_ring_slots)?,
            prefill_stream: l.get(flag(self.prefill_stream), "prefill_stream", false)?,
            prefill_ubatch: l.get(self.prefill_ubatch, "prefill_ubatch", d.prefill_ubatch)?,
            prefill_stream_min: l.get(
                self.prefill_stream_min,
                "prefill_stream_min",
                d.prefill_stream_min,
            )?,
            prefill_stream_routed_max: l.get(
                self.prefill_stream_routed_max,
                "prefill_stream_routed_max",
                d.prefill_stream_routed_max,
            )?,
            prefill_gate: l.get(self.prefill_gate, "prefill_gate", d.prefill_gate)?,
            snapshot_ram_bytes: snapshot_ram_gib.map(|g| (g * (1u64 << 30) as f64) as u64),
            full_verify: l.get(flag(self.full_verify), "full_verify", false)?,
            engram_dir: l
                .opt(None::<PathBuf>, "engram_dir")?
                .map(|p| crate::config::expand_tilde(p, l.env)),
            decode_cpuset,
            io_cpuset,
            pin_auto: pin == Pin::Auto,
            ..d
        })
    }
}

/// The `manifest` setting, tilde expanded.
pub(crate) fn manifest_setting(
    flag: Option<PathBuf>,
    l: &crate::config::Layers<'_>,
) -> Result<Option<PathBuf>, crate::config::ConfigError> {
    Ok(l.opt(flag, "manifest")?
        .map(|p| crate::config::expand_tilde(p, l.env)))
}

/// A configuration the §10 RAM arithmetic cannot fit; surfaced as
/// `golem_plan_infeasible`.
#[derive(Debug)]
pub struct PlanInfeasible(pub String);

impl std::fmt::Display for PlanInfeasible {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for PlanInfeasible {}

/// A [`parse_gib`]-checked GiB value, so env and `golem.toml` layers are
/// held to the same rule as the flag.
#[derive(Clone, Copy)]
pub(crate) struct Gib(pub(crate) f64);

impl std::str::FromStr for Gib {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        parse_gib(s).map(Gib)
    }
}

/// Finite, non-negative GiB (clap parser).
pub(crate) fn parse_gib(s: &str) -> Result<f64, String> {
    match s.parse::<f64>() {
        Ok(g) if g.is_finite() && g >= 0.0 => Ok(g),
        _ => Err(format!("expected a finite GiB value >= 0, got {s:?}")),
    }
}

/// Runs one greedy `run` invocation: loads the model, then either prints a
/// single completion (`--prompt`) or serves a multi-turn chat REPL
/// on stdin until EOF. Returns `Err` for load/init failures and one-shot
/// decode errors (process unusable); per-turn REPL errors are printed and the
/// loop continues.
pub fn run(args: &RunArgs) -> Result<(), Box<dyn Error>> {
    let layers = crate::config::Layers::from_process()?;
    let mode = Mode::resolve(&layers)?;
    let model = the_model(args.model.clone(), &layers, mode)?;
    let layers = crate::engine::with_profile(
        layers,
        &model,
        args.engine.no_optimize_profile,
        (args.engine.cache_type_k, args.engine.cache_type_v),
    )?;
    if let Some(why) = crate::disks::unsplit(&layers.file, &model) {
        tracing::warn!("{why}");
    }
    mode.engine().run(args, &model, layers)
}

/// The one model of `run` and `optimize`; refused when `mode` cannot run it.
pub(crate) fn the_model(
    flag: Option<PathBuf>,
    layers: &crate::config::Layers<'_>,
    mode: Mode,
) -> Result<PathBuf, Box<dyn Error>> {
    let model = layers.model(flag)?;
    crate::engine::check_kind(&model, mode)?;
    Ok(model)
}

/// What `run` holds while its model is in this process.
pub(crate) struct Admitted {
    pub(crate) reg: golem_registry::Registry,
    pub(crate) guard: golem_registry::Guard,
    pub(crate) shutdown: crate::sys::Shutdown,
}

/// Chats through a running instance if `may_attach` and one fits, and then
/// returns `None`; else registers this process, which must load the model.
pub(crate) fn attach_or_admit(
    args: &RunArgs,
    name: String,
    config: &EngineConfig,
    requested_snapshot: Option<u64>,
    may_attach: bool,
    layers: &crate::config::Layers<'_>,
) -> Result<Option<Admitted>, Box<dyn Error>> {
    let eff = crate::serve::effective(config, requested_snapshot)?;
    let reg = golem_registry::Registry::open()?;
    if !args.new && may_attach && run_attached(args, &reg, &eff, config.n_predict, layers)? {
        return Ok(None);
    }
    // Before the entry exists: a SIGTERM from `golem stop` always returns
    // through the normal §3.4 drops, and a second signal still kills a
    // wedged load.
    let shutdown = crate::sys::install_shutdown()?;
    let guard = crate::serve::register(
        &reg,
        crate::serve::new_id(),
        "run",
        name,
        config,
        &eff,
        args.allow_overcommit,
    )?;
    Ok(Some(Admitted {
        reg,
        guard,
        shutdown,
    }))
}

/// A loaded model to chat with.
pub(crate) trait Talk {
    /// One reply to `history` (role, text), streamed to `out`.
    fn turn(
        &mut self,
        history: &[(&'static str, String)],
        cancel: &Arc<AtomicBool>,
        out: &mut dyn FnMut(&str),
    ) -> Result<FinishReason, Box<dyn Error>>;

    /// After a finished turn: writes its records.
    fn finished(&mut self);

    /// After a failed turn: no later one can succeed.
    fn lost(&self) -> bool;
}

/// Stdout cannot be written any more: its reader is gone, or the disk is full.
#[derive(Debug, Clone, Copy, thiserror::Error)]
#[error("golem: cannot write to stdout: {0}")]
pub struct StdoutClosed(pub std::io::ErrorKind);

/// Where replies go. A failed write cancels the turn and fails all later ones.
struct Reply<'a> {
    cancel: &'a AtomicBool,
    closed: Option<StdoutClosed>,
}

impl<'a> Reply<'a> {
    fn new(cancel: &'a AtomicBool) -> Self {
        Self {
            cancel,
            closed: None,
        }
    }

    fn print(&mut self, text: &str) -> Result<(), StdoutClosed> {
        self.check()?;
        let mut out = std::io::stdout().lock();
        out.write_all(text.as_bytes())
            .and_then(|()| out.flush())
            .map_err(|e| {
                self.cancel.store(true, Ordering::SeqCst);
                *self.closed.insert(StdoutClosed(e.kind()))
            })
    }

    /// Ask before [`crate::sys::Shutdown::signal`], which takes any cancel for
    /// a signal.
    fn check(&self) -> Result<(), StdoutClosed> {
        self.closed.map_or(Ok(()), Err)
    }
}

pub(crate) fn one_shot(
    talk: &mut dyn Talk,
    prompt: &str,
    shutdown: &crate::sys::Shutdown,
) -> Result<(), Box<dyn Error>> {
    let t0 = std::time::Instant::now();
    let mut ttft = None;
    let mut reply = Reply::new(&shutdown.cancel);
    let finish = talk.turn(
        &[("user", prompt.to_owned())],
        &shutdown.cancel,
        &mut |piece| {
            ttft.get_or_insert_with(|| t0.elapsed());
            let _ = reply.print(piece);
        },
    )?;
    if let Some(ttft) = ttft {
        eprintln!("golem: ttft_ms={:.0}", ttft.as_secs_f64() * 1e3);
    }
    talk.finished();
    reply.print("\n")?;
    // A signal cut the turn short: the reply is truncated, so exit non-zero.
    if finish == FinishReason::Cancelled {
        shutdown.check()?;
    }
    Ok(())
}

/// Chat REPL over the lines of `next_line`. Each turn re-sends the whole
/// conversation; the engine restores the previous prompt's state snapshot
/// (§7.1) and prefills only the delta. `/reset` drops it, `/exit` ends the
/// session.
pub(crate) fn repl(
    talk: &mut dyn Talk,
    shutdown: &crate::sys::Shutdown,
    mut next_line: impl FnMut() -> std::io::Result<Input>,
) -> Result<(), Box<dyn Error>> {
    // (role, content) in send order.
    let mut history: Vec<(&'static str, String)> = Vec::new();
    let mut stdout = Reply::new(&shutdown.cancel);
    eprintln!("golem: multi-turn chat; /reset clears history, /exit quits");
    loop {
        eprint!("golem> ");
        let _ = std::io::stderr().flush();
        let line = match next_line()? {
            Input::Line(l) => l,
            Input::Eof => return Ok(()),
            Input::Signal(sig) => return Err(crate::sys::Interrupted(sig).into()),
        };
        match line.trim() {
            "" => continue,
            "/exit" | "/quit" => return Ok(()),
            "/reset" => {
                history.clear();
                eprintln!("golem: history cleared");
                continue;
            }
            _ => {}
        }
        history.push(("user", line));
        let mut reply = String::new();
        let res = talk.turn(&history, &shutdown.cancel, &mut |piece| {
            reply.push_str(piece);
            let _ = stdout.print(piece);
        });
        // Before the signal: cancelling a turn does not bring the engine back.
        if res.is_err() && talk.lost() {
            let _ = stdout.print("\n");
            return res.map(drop);
        }
        stdout.check()?;
        // A completed turn is kept; a signal that landed after it is seen
        // at the next prompt.
        let cut = !matches!(res, Ok(finish) if finish != FinishReason::Cancelled);
        if cut && turn_interrupted(shutdown, &mut stdout)? {
            // The partial reply never enters the history.
            history.pop();
            continue;
        }
        match res {
            Ok(_) => {
                history.push(("assistant", reply));
                talk.finished();
                stdout.print("\n")?;
            }
            Err(e) => {
                // Drop the failed turn: replaying a prompt that already
                // overran the context would fail the same way every turn.
                history.pop();
                stdout.print("\n")?;
                match e.downcast_ref::<golem_api::ErrorEnvelope>() {
                    Some(env) => eprintln!("error: {}", env.error.message),
                    None => eprintln!("error: {e}"),
                }
            }
        }
    }
}

/// Vendored llama.cpp fork commit for the CSV header comment: read from the
/// checkout's `vendor/VENDOR_SHA` (`commit=` line) so the header carries the
/// real fork; `GOLEM_FORK_COMMIT` env overrides (e.g. for out-of-tree builds
/// without `vendor/`).
pub(crate) fn fork_commit() -> String {
    if let Some(c) = option_env!("GOLEM_FORK_COMMIT") {
        return c.to_owned();
    }
    const VENDOR_SHA: &str = include_str!("../../../vendor/VENDOR_SHA");
    VENDOR_SHA
        .lines()
        .find_map(|l| l.strip_prefix("commit="))
        .unwrap_or("unknown")
        .trim()
        .to_owned()
}

/// After a signal-cancelled REPL turn: SIGINT drops the turn and re-arms
/// the handler so the REPL keeps going; any other signal ends the run.
fn turn_interrupted(
    shutdown: &crate::sys::Shutdown,
    stdout: &mut Reply<'_>,
) -> Result<bool, Box<dyn Error>> {
    match shutdown.signal() {
        None => Ok(false),
        Some(libc::SIGINT) => {
            stdout.print("\n")?;
            eprintln!("golem: turn cancelled");
            shutdown.rearm();
            Ok(true)
        }
        Some(sig) => Err(crate::sys::Interrupted(sig).into()),
    }
}

/// One-line resolved-config string for the CSV header comment (§11).
pub(crate) fn resolved_config_line(config: &EngineConfig) -> String {
    format!(
        "ctx={} batch={} predict={} threads={} gpu_layers={} fa={} kv={} cpu_moe={:?} \
         ram_experts_gib={} device_cache_experts={} io_threads={:?} manifest={:?} \
         vram_order={:?} prefetch={:?} prefetch_lookahead={} model_size={} ignore_eos={} \
         role_major_pagein={} async_h2d={} cpu_expert_math={} read_paths={:?}",
        config.n_ctx,
        config.batch_tokens,
        config.n_predict,
        config.threads,
        config.n_gpu_layers,
        config.flash_attn_on,
        golem_plan::kv_cache_types(config.cache_type_k, config.cache_type_v),
        config.cpu_moe_layers,
        config.ram_experts_gib,
        config.device_cache_experts,
        config.io_threads,
        config.manifest_path,
        config.vram_order,
        config.prefetch,
        config.prefetch_lookahead,
        std::fs::metadata(&config.model_path)
            .map(|m| m.len())
            .unwrap_or(0),
        config.ignore_eos,
        config.role_major_pagein,
        config.async_h2d,
        config.cpu_expert_math,
        config
            .read_paths
            .iter()
            .map(|c| format!("{}:{}", c.alias, c.ratio))
            .collect::<Vec<_>>(),
    )
}

/// A live serving instance this run can attach to (§9.4): `config_hash`
/// fast path, else the [`golem_registry::compatible`] check; a same-model
/// conflict is printed with the `--new` hint.
fn attachable(
    reg: &golem_registry::Registry,
    want: &golem_registry::EffectiveConfig,
) -> Result<Option<golem_registry::Instance>, Box<dyn Error>> {
    if let Some(i) = reg.find_compatible(&want.hash())? {
        return Ok(Some(i));
    }
    for i in reg.list_live()? {
        let Some(running) = &i.config else { continue };
        if i.kind != "serve" || !matches!(i.health.as_str(), "healthy" | "degraded" | "idle") {
            continue;
        }
        match golem_registry::compatible(running, want) {
            Ok(()) => return Ok(Some(i)),
            Err(why) if running.model_path == want.model_path => eprintln!(
                "golem: instance {} serves this model but cannot attach: {why}; \
                 starting in-process (pass --new to skip this check)",
                i.id
            ),
            Err(_) => {}
        }
    }
    Ok(None)
}

/// Chats through a compatible running instance, or with `--keep` through a new
/// detached one. `false`: there is none.
fn run_attached(
    args: &RunArgs,
    reg: &golem_registry::Registry,
    want: &golem_registry::EffectiveConfig,
    n_predict: u32,
    layers: &crate::config::Layers<'_>,
) -> Result<bool, Box<dyn Error>> {
    // Same layers as `serve`: the key a `--keep` server was started
    // with, or the operator's configured key for an existing one.
    let api_key: Option<String> = layers.opt(None, "api_key")?;
    let i = if let Some(i) = attachable(reg, want)? {
        eprintln!("golem: attached to instance {} ({})", i.id, i.endpoint);
        i
    } else if args.keep {
        let (id, endpoint) = start_detached()?;
        eprintln!("golem: started instance {id} ({endpoint})");
        reg.find(&id)?
    } else {
        return Ok(false);
    };
    attach(&i, args.prompt.as_deref(), n_predict, api_key.as_deref())?;
    Ok(true)
}

/// `golem serve --detach` with this run's model and engine flags (run-only
/// flags dropped); returns `(id, endpoint)` from its ready line.
fn start_detached() -> Result<(String, String), Box<dyn Error>> {
    const RUN_ONLY: [&str; 3] = ["--keep", "--new", "--greedy"];
    const RUN_ONLY_VALUE: [&str; 2] = ["--prompt", "--parity-dump"];
    let mut argv = std::env::args().skip(1).peekable();
    let mut fwd = Vec::new();
    while let Some(a) = argv.next() {
        let name = a.split('=').next().unwrap_or_default();
        if fwd.is_empty() && a == "run" {
            fwd.extend(["serve".to_owned(), "--detach".to_owned()]);
        } else if RUN_ONLY_VALUE.contains(&name) {
            if !a.contains('=') {
                argv.next();
            }
        } else if !RUN_ONLY.contains(&name) {
            fwd.push(a);
        }
    }
    let out = std::process::Command::new(std::env::current_exe()?)
        .args(&fwd)
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::inherit())
        .output()?;
    if !out.status.success() {
        return Err("detached server failed to start".into());
    }
    let line = String::from_utf8_lossy(&out.stdout);
    let mut w = line.split_whitespace();
    match (w.next(), w.next()) {
        (Some(id), Some(ep)) => Ok((id.to_owned(), ep.to_owned())),
        _ => Err(format!("unexpected serve --detach output: {line}").into()),
    }
}

/// Chat client over a running instance: `--prompt` one-shot, else the stdin
/// REPL, streaming each reply from the SSE endpoint.
fn attach(
    i: &golem_registry::Instance,
    prompt: Option<&str>,
    n_predict: u32,
    api_key: Option<&str>,
) -> Result<(), Box<dyn Error>> {
    let addr = i
        .endpoint
        .strip_prefix("http://")
        .ok_or_else(|| format!("instance {} has no HTTP endpoint", i.id))?;
    let shutdown = crate::sys::install_shutdown()?;
    let mut history: Vec<serde_json::Value> = Vec::new();
    let mut stdout = Reply::new(&shutdown.cancel);
    let turn = |history: &mut Vec<serde_json::Value>, text: String, stdout: &mut Reply<'_>| {
        history.push(serde_json::json!({"role": "user", "content": text}));
        let reply = match stream_chat(addr, &i.id, &i.model, history, n_predict, api_key, stdout) {
            Ok(r) => r,
            Err(e) => {
                stdout.check()?;
                shutdown.check()?;
                return Err(e);
            }
        };
        history.push(serde_json::json!({"role": "assistant", "content": reply}));
        stdout.print("\n")?;
        Ok::<_, Box<dyn Error>>(())
    };
    if let Some(p) = prompt {
        return turn(&mut history, p.to_owned(), &mut stdout);
    }
    let mut lines = shutdown.stdin_lines();
    eprintln!("golem: multi-turn chat; /reset clears history, /exit quits");
    loop {
        let line = match lines.next_line()? {
            Input::Line(l) => l,
            Input::Eof => return Ok(()),
            Input::Signal(sig) => return Err(crate::sys::Interrupted(sig).into()),
        };
        match line.trim() {
            "" => continue,
            "/exit" | "/quit" => return Ok(()),
            "/reset" => {
                history.clear();
                eprintln!("golem: history cleared");
            }
            _ => {
                if let Err(e) = turn(&mut history, line, &mut stdout) {
                    stdout.check()?;
                    history.pop();
                    if !turn_interrupted(&shutdown, &mut stdout)? {
                        eprintln!("error: {e}");
                    }
                }
            }
        }
    }
}

/// One streamed chat completion; prints content deltas as they arrive and
/// returns the full reply. HTTP/1.0 keeps the body un-chunked and
/// close-delimited, so SSE lines arrive intact. `stdout.cancel` is re-checked at
/// least every [`CANCEL_POLL`]; once set the connection is dropped with an
/// error (the server cancels on disconnect).
fn stream_chat(
    addr: &str,
    id: &str,
    model: &str,
    messages: &[serde_json::Value],
    n_predict: u32,
    api_key: Option<&str>,
    stdout: &mut Reply<'_>,
) -> Result<String, Box<dyn Error>> {
    // `run` is greedy; the server's OpenAI default is temperature 1.
    let body = serde_json::json!({
        "model": model, "messages": messages, "stream": true, "max_tokens": n_predict,
        "temperature": 0,
    })
    .to_string();
    let auth = api_key.map_or(String::new(), |k| format!("authorization: Bearer {k}\r\n"));
    let mut s = std::net::TcpStream::connect(addr)?;
    s.set_read_timeout(Some(CANCEL_POLL))?;
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.0\r\nhost: {addr}\r\ncontent-type: application/json\r\n\
         {auth}content-length: {}\r\n\r\n{body}",
        body.len()
    )?;
    let mut r = std::io::BufReader::new(s);
    let mut buf = Vec::new();
    let cancel = stdout.cancel;
    // Next line without its terminator, `None` at EOF. `read_until` keeps
    // the bytes read before a timeout, so a timeout never splits a line.
    let mut next_line = || -> Result<Option<String>, Box<dyn Error>> {
        loop {
            if cancel.load(Ordering::SeqCst) {
                return Err("cancelled".into());
            }
            match r.read_until(b'\n', &mut buf) {
                Ok(0) if buf.is_empty() => return Ok(None),
                Ok(_) => {
                    let line = String::from_utf8_lossy(&buf)
                        .trim_end_matches(['\r', '\n'])
                        .to_owned();
                    buf.clear();
                    return Ok(Some(line));
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) => {}
                Err(e) => return Err(e.into()),
            }
        }
    };
    let status = next_line()?.unwrap_or_default();
    if status.contains(" 401 ") {
        let hint = if api_key.is_some() {
            " (the configured key was rejected)"
        } else {
            ""
        };
        return Err(format!(
            "instance {id} requires an API key; set GOLEM_API_KEY or api_key in golem.toml{hint}"
        )
        .into());
    }
    if !status.contains(" 200 ") {
        let mut last = status;
        while let Some(l) = next_line()? {
            last = l;
        }
        return Err(last.into());
    }
    let mut reply = String::new();
    while let Some(line) = next_line()? {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        let v: serde_json::Value = serde_json::from_str(data)?;
        if v.get("error").is_some() {
            return Err(data.into());
        }
        if let Some(piece) = v["choices"][0]["delta"]["content"].as_str() {
            reply.push_str(piece);
            stdout.print(piece)?;
        }
    }
    Ok(reply)
}

/// Longest an attached turn takes to notice a signal while the server is
/// silent (e.g. prefilling).
const CANCEL_POLL: std::time::Duration = std::time::Duration::from_millis(200);

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use clap::{Args as _, FromArgMatches as _};
    use std::io::Read as _;

    /// Answers each turn with the next reply; `Err(true)` is cancelled by a
    /// real SIGINT, `Err(false)` fails.
    struct Scripted {
        replies: std::vec::IntoIter<Result<&'static str, bool>>,
        seen: Vec<String>,
        finished: usize,
        lost: bool,
    }

    impl Talk for Scripted {
        fn turn(
            &mut self,
            history: &[(&'static str, String)],
            cancel: &Arc<AtomicBool>,
            out: &mut dyn FnMut(&str),
        ) -> Result<FinishReason, Box<dyn Error>> {
            let texts: Vec<_> = history.iter().map(|(r, t)| format!("{r}:{t}")).collect();
            self.seen.push(texts.join(" "));
            match self.replies.next().unwrap() {
                Ok(text) => {
                    out(text);
                    Ok(FinishReason::Stop)
                }
                Err(true) => {
                    out("half");
                    let pid = std::process::id().to_string();
                    let kill = std::process::Command::new("kill")
                        .args(["-INT", &pid])
                        .status();
                    assert!(kill.unwrap().success());
                    while !cancel.load(std::sync::atomic::Ordering::SeqCst) {
                        std::thread::yield_now();
                    }
                    Ok(FinishReason::Cancelled)
                }
                Err(false) => Err("failed".into()),
            }
        }

        fn finished(&mut self) {
            self.finished += 1;
        }

        fn lost(&self) -> bool {
            self.lost
        }
    }

    /// One test: the signal handlers are installed once per process.
    #[test]
    fn the_chat_loop_keeps_finished_turns_only() {
        let shutdown = crate::sys::install_shutdown().unwrap();
        let mut talk = Scripted {
            replies: vec![
                Ok("think</think>1"),
                Err(false),
                Err(true),
                Ok("2"),
                Ok("3"),
            ]
            .into_iter(),
            seen: Vec::new(),
            finished: 0,
            lost: false,
        };
        let mut lines = ["a", "", "b", "c", "d", "/reset", "e"].into_iter();
        repl(&mut talk, &shutdown, || {
            Ok(lines
                .next()
                .map_or(Input::Eof, |l| Input::Line(l.to_owned())))
        })
        .unwrap();
        let kept = "user:a assistant:think</think>1";
        assert_eq!(
            talk.seen,
            [
                "user:a".to_owned(),
                format!("{kept} user:b"),
                format!("{kept} user:c"),
                format!("{kept} user:d"),
                "user:e".to_owned(),
            ]
        );
        assert_eq!(talk.finished, 3);
        let e = repl(&mut talk, &shutdown, || Ok(Input::Signal(libc::SIGTERM))).unwrap_err();
        let sig = |e: Box<dyn Error>| e.downcast::<crate::sys::Interrupted>().unwrap().0;
        assert_eq!(sig(e), libc::SIGTERM);

        talk.replies = vec![Ok("x"), Err(false), Err(true)].into_iter();
        one_shot(&mut talk, "p", &shutdown).unwrap();
        assert_eq!(talk.finished, 4);
        let e = one_shot(&mut talk, "p", &shutdown).unwrap_err();
        assert_eq!(e.to_string(), "failed");
        let e = one_shot(&mut talk, "p", &shutdown).unwrap_err();
        assert_eq!(sig(e), libc::SIGINT);

        // The signal does not hide a lost engine, and no prompt follows.
        talk.replies = vec![Err(false)].into_iter();
        talk.lost = true;
        let e = repl(&mut talk, &shutdown, || Ok(Input::Line("f".into()))).unwrap_err();
        assert_eq!(e.to_string(), "failed");
    }

    /// Serves one canned HTTP response; returns its address.
    fn canned(resp: &'static str) -> String {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            // Drain the whole request, or the close resets the connection.
            s.set_read_timeout(Some(std::time::Duration::from_millis(200)))
                .unwrap();
            let mut buf = [0u8; 4096];
            while std::io::Read::read(&mut s, &mut buf).is_ok_and(|n| n > 0) {}
            let _ = s.write_all(resp.as_bytes());
        });
        addr
    }

    /// An error frame followed by `[DONE]` is an error, not a truncated reply.
    #[test]
    fn stream_chat_surfaces_error_before_done() {
        let addr = canned(
            "HTTP/1.0 200 OK\r\ncontent-type: text/event-stream\r\n\r\n\
             data: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n\
             data: {\"error\":{\"code\":\"golem_busy\",\"message\":\"server draining\"}}\n\n\
             data: [DONE]\n\n",
        );
        let e = stream_chat(
            &addr,
            "i1",
            "m",
            &[],
            2,
            None,
            &mut Reply::new(&Default::default()),
        )
        .unwrap_err();
        assert!(e.to_string().contains("server draining"), "{e}");
    }

    /// A cancel set while the server is silent (prefilling) is noticed
    /// within the read timeout and is an error, never a partial reply.
    #[test]
    fn stream_chat_cancel_while_server_silent_errors_promptly() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let _ = s.write_all(
                b"HTTP/1.0 200 OK\r\n\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"a\"}}]}\n\n",
            );
            // Hold the connection open until the client hangs up.
            let mut b = [0u8; 1024];
            while s.read(&mut b).is_ok_and(|n| n > 0) {}
        });
        let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let c = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(300));
            c.store(true, std::sync::atomic::Ordering::SeqCst);
        });
        let t = std::time::Instant::now();
        assert!(stream_chat(&addr, "i1", "m", &[], 2, None, &mut Reply::new(&cancel)).is_err());
        assert!(
            t.elapsed() < std::time::Duration::from_secs(2),
            "{:?}",
            t.elapsed()
        );
    }

    #[test]
    fn stream_chat_401_names_the_key_settings() {
        let resp = "HTTP/1.0 401 Unauthorized\r\n\r\n{\"error\":{}}";
        let e = stream_chat(
            &canned(resp),
            "i1",
            "m",
            &[],
            2,
            None,
            &mut Reply::new(&Default::default()),
        )
        .unwrap_err();
        assert_eq!(
            e.to_string(),
            "instance i1 requires an API key; set GOLEM_API_KEY or api_key in golem.toml"
        );
        let e = stream_chat(
            &canned(resp),
            "i1",
            "m",
            &[],
            2,
            Some("k"),
            &mut Reply::new(&Default::default()),
        )
        .unwrap_err();
        assert!(
            e.to_string()
                .ends_with("golem.toml (the configured key was rejected)"),
            "{e}"
        );
    }

    /// Parses a `run` flag tail through the real clap definition (augment the
    /// subcommand's args onto a bare command), so the tests pin the exact
    /// flag spellings users and the suite driver rely on.
    pub(crate) fn parse_run_args(argv: &[&str]) -> RunArgs {
        let matches = RunArgs::augment_args(clap::Command::new("run"))
            .try_get_matches_from(argv)
            .expect("test argv must parse");
        RunArgs::from_arg_matches(&matches).expect("matches fit RunArgs")
    }

    #[test]
    fn the_config_line_names_the_split() {
        let config = EngineConfig {
            read_paths: vec![golem_store::ReadCopy {
                alias: "a".into(),
                at: "/".into(),
                dir: "/m".into(),
                ratio: 2,
            }],
            ..Default::default()
        };
        assert!(resolved_config_line(&config).contains(r#"read_paths=["a:2"]"#));
    }

    #[test]
    fn run_args_default_to_the_cpu_only_config() {
        let config = parse_run_args(&["run", "model.gguf"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(config.model_path, PathBuf::from("model.gguf"));
        assert_eq!(config.n_ctx, 256);
        assert_eq!(config.n_predict, 64);
        // No --threads flag → the engine default (logical CPUs / 2, min 1),
        // never the old hardcoded 1 that overrode it.
        assert_eq!(
            config.threads,
            EngineConfig::default().threads,
            "no flag → engine default threads"
        );
        assert_eq!(config.n_gpu_layers, 0, "default offloads nothing");
        assert!(
            !config.flash_attn_on,
            "default leaves flash attention at AUTO"
        );
        assert_eq!(
            config.cpu_moe_layers, None,
            "default writes no buft overrides"
        );
        assert_eq!(config.ram_experts_gib, 0, "pool off by default");
    }

    #[test]
    fn run_args_map_ram_experts_gib_flag_into_config() {
        let config = parse_run_args(&["run", "m.gguf", "--ram-experts-gib", "2"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(config.ram_experts_gib, 2);
        // Fractional GiB floor to the engine's whole-GiB unit.
        let config = parse_run_args(&["run", "m.gguf", "--ram-experts-gib", "2.75"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(config.ram_experts_gib, 2);
    }

    #[test]
    fn run_args_map_device_cache_experts_flag_into_config() {
        let config = parse_run_args(&["run", "m.gguf"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(config.device_cache_experts, 0, "unset = derive from VRAM");
        let config = parse_run_args(&["run", "m.gguf", "--device-cache-experts", "9"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(config.device_cache_experts, 9);
    }

    #[test]
    fn run_args_map_vram_order_flag_into_config() {
        let config = parse_run_args(&["run", "m.gguf"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(config.vram_order, VramOrder::Score);
        let config = parse_run_args(&["run", "m.gguf", "--vram-order", "recency"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(config.vram_order, VramOrder::Recency);
        let bad = RunArgs::augment_args(clap::Command::new("run")).try_get_matches_from([
            "run",
            "m.gguf",
            "--vram-order",
            "lfu",
        ]);
        assert!(bad.is_err(), "unknown order is a parse error");
    }

    #[test]
    fn run_args_map_prefetch_flags_into_config() {
        let config = parse_run_args(&["run", "m.gguf"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(
            (config.prefetch, config.prefetch_lookahead),
            (PrefetchMode::Off, 1)
        );
        let config = parse_run_args(&[
            "run",
            "m.gguf",
            "--prefetch",
            "read",
            "--prefetch-lookahead",
            "2",
        ])
        .engine
        .to_config("model.gguf".into(), &crate::config::Layers::none())
        .unwrap();
        assert_eq!(
            (config.prefetch, config.prefetch_lookahead),
            (PrefetchMode::Read, 2)
        );
        for bad in [["--prefetch", "on"], ["--prefetch-lookahead", "0"]] {
            let argv = ["run", "m.gguf", bad[0], bad[1]];
            let r = RunArgs::augment_args(clap::Command::new("run")).try_get_matches_from(argv);
            assert!(r.is_err(), "{bad:?} must not parse");
        }
    }

    #[test]
    fn run_args_map_victim_ring_flag_and_key_into_config() {
        let config = parse_run_args(&["run", "m.gguf"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(config.victim_ring_slots, 0, "ring off by default");
        let config = parse_run_args(&["run", "m.gguf", "--victim-ring", "16"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(config.victim_ring_slots, 16);
        let file = crate::config::Layers {
            file: toml::from_str("victim_ring_slots = 8").unwrap(),
            ..crate::config::Layers::none()
        };
        let config = parse_run_args(&["run", "m.gguf"])
            .engine
            .to_config("model.gguf".into(), &file)
            .unwrap();
        assert_eq!(config.victim_ring_slots, 8, "config-file key");
        let config = parse_run_args(&["run", "m.gguf", "--victim-ring", "4"])
            .engine
            .to_config("model.gguf".into(), &file)
            .unwrap();
        assert_eq!(config.victim_ring_slots, 4, "flag beats file");
    }

    #[test]
    fn run_args_map_io_threads_flag_into_config() {
        let config = parse_run_args(&["run", "m.gguf"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(config.io_threads, None, "unset = derived per-drive count");
        let config = parse_run_args(&["run", "m.gguf", "--io-threads", "4"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(config.io_threads, Some(4));
    }

    #[test]
    fn run_args_map_offload_and_threads_flags_into_config() {
        // The hardware HIP leg config: n_gpu_layers=99, fa=ON, -ncmoe 45, t16.
        let args = parse_run_args(&[
            "run",
            "model.gguf",
            "--threads",
            "16",
            "--n-gpu-layers",
            "99",
            "--flash-attn",
            "--cpu-moe-layers",
            "45",
        ]);
        let config = args
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(config.n_predict, 64, "n_predict default untouched");
        assert_eq!(config.threads, 16);
        assert_eq!(config.n_gpu_layers, 99);
        assert!(config.flash_attn_on);
        assert_eq!(config.cpu_moe_layers, Some(45));
    }

    #[test]
    fn run_args_flags_are_independent() {
        // Each knob maps on its own — e.g. the t16-vs-t4 calibration legs
        // change only threads, the mislabeled-leg probe changes only layers.
        let config = parse_run_args(&["run", "m.gguf", "--threads", "4"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(config.threads, 4);
        assert_eq!(config.n_gpu_layers, 0);
        assert!(!config.flash_attn_on);
        assert_eq!(config.cpu_moe_layers, None);

        let config = parse_run_args(&["run", "m.gguf", "--n-gpu-layers", "7"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert_eq!(config.threads, EngineConfig::default().threads);
        assert_eq!(config.n_gpu_layers, 7);
        assert!(!config.flash_attn_on);
        assert_eq!(config.cpu_moe_layers, None);

        let config = parse_run_args(&["run", "m.gguf", "--flash-attn"])
            .engine
            .to_config("model.gguf".into(), &crate::config::Layers::none())
            .unwrap();
        assert!(config.flash_attn_on);
        assert_eq!(config.n_gpu_layers, 0);
        assert_eq!(config.cpu_moe_layers, None);
    }

    #[test]
    fn a_manifest_path_takes_a_tilde() {
        let env = |k: &str| (k == "HOME").then(|| "/h".to_string());
        let l = crate::config::Layers {
            env: &env,
            ..crate::config::Layers::none()
        };
        let config = parse_run_args(&["run", "m.gguf", "--manifest", "~/m.json"])
            .engine
            .to_config("model.gguf".into(), &l)
            .unwrap();
        assert_eq!(config.manifest_path, Some("/h/m.json".into()));
    }

    #[test]
    fn run_args_reject_zero_threads_and_layers_boundary_values() {
        // `--threads 0` would make llama_decode run with no threads.
        let err = RunArgs::augment_args(clap::Command::new("run"))
            .try_get_matches_from(["run", "m.gguf", "--threads", "0"])
            .expect_err("threads must be >= 1");
        assert!(err.kind() == clap::error::ErrorKind::ValueValidation);
    }
}
