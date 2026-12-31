//! Store-backed [`ExpertSource`] (§5.2–5.4): the manifest's replica set,
//! read through the shared [`ChunkQueue`] — one queued, per-drive drain per
//! expert unit instead of a blocking QD1 pread. Plane addressing comes from
//! the manifest's `expert_index` (`offsets_bytes` per expert), verified at
//! construction against the replica files' GGUF tensor tables (§5.3: sizes
//! re-checked on open).

use std::collections::HashMap;
use std::fmt;
use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use golem_gguf::{
    arch_kv_int, blk_of, data_section_offset, ggml_row_bytes, read_kvs, shard_path, tensor_entries,
};
use golem_store::{
    ChunkQueue, ExpertIndexEntry, InstanceHealth, ModelManifest, ReadCopy, ReadJob,
    ReplicaRegistry, ShardEntry, StoreError, instance_health, load_manifest,
};

use super::residency::ExpertKind;
use super::source::{DIRECT_ALIGN, ExpertSource, MAX_BLOCKS, SourceError, plane_index};

/// Absolute per-expert addressing for one `(layer, kind)` plane, resolved
/// from the manifest entry plus the shard's GGUF tensor table.
struct StorePlane {
    /// Position of the owning shard in the manifest's `shards` vector.
    shard: usize,
    /// Absolute file offset of each expert's row (tensor base +
    /// `offsets_bytes[i]`).
    offsets: Vec<u64>,
    /// Bytes per expert row (GGUF row stride; equals the manifest's
    /// `bytes_per_expert`, checked at open).
    stride: u64,
    /// Expert count.
    n_experts: u32,
    /// Per-expert aligned covering length: `align_up(offset + stride) -
    /// align_down(offset)` — the byte count the queue requires in `dst`
    /// (§5.4 O_DIRECT rule). Precomputed at open so the hot path never
    /// builds a plan `Vec` per routed expert.
    covering: Vec<u32>,
    /// `stride × n_experts`, checked at open (bound against overflow).
    total_bytes: u64,
    /// §5.3 expected CRC32C per expert; `None` skips verification.
    crc: Option<Vec<u32>>,
}

/// Store-backed [`ExpertSource`] handle: the opened replica registry, the
/// shared queue, and the resolved plane table.
pub struct StoreExpertSource {
    queue: Arc<ChunkQueue>,
    registry: ReplicaRegistry,
    /// Indexed by the same flat index as [`super::source`] (`plane_index`).
    planes: Vec<Option<StorePlane>>,
    /// Whether §5.3 CRC verification is active (manifest carried `crc32c`).
    crc_enabled: bool,
    /// Last surfaced instance health (§5.2/§11, `InstanceHealth` ordinal):
    /// every `wait` outcome (success or failure) recomputes and `warn`s only
    /// on transition.
    last_health: AtomicU8,
    /// §5.3 checksum degradation, sticky until the store is re-opened: set
    /// on any CRC mismatch (even one a surviving replica later heals) and
    /// passed into every `instance_health` recomputation, so a later failure
    /// can never recompute a state below `DegradedChecksum`.
    checksum_degraded: AtomicBool,
    /// Bytes of page-rounded scratch windows one batched drain may use:
    /// 3 × the largest page-rounded covering region (one expert unit).
    /// GLM-5.3-Flash UD-Q4_K_XL: 3 × ~5.8 MB ≈ 17.5 MB per thread, not
    /// 288 × (4.7 + 4.7 + 5.8) MB ≈ 4.4 GB for a full prefill layer.
    scratch_cap: usize,
    /// Planes served through the scratch window (one extra copy each),
    /// indexed by [`ScratchReason`].
    scratch_planes: [AtomicU64; 3],
}

/// Why a plane missed the in-place read (first failing check wins).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScratchReason {
    /// The caller's head differs from the plane's `offset % DIRECT_ALIGN`.
    Head = 0,
    /// The buffer is shorter than the page-rounded covering region.
    Len = 1,
    /// The buffer is not page-aligned.
    Align = 2,
}

/// `None` when `into` can host the aligned covering read in place.
fn scratch_reason(
    into: &[u8],
    head: usize,
    logical_at: usize,
    covering: usize,
) -> Option<ScratchReason> {
    if head != logical_at {
        Some(ScratchReason::Head)
    } else if into.len() < covering {
        Some(ScratchReason::Len)
    } else if !(into.as_ptr() as usize).is_multiple_of(DIRECT_ALIGN as usize) {
        Some(ScratchReason::Align)
    } else {
        None
    }
}

impl fmt::Debug for StoreExpertSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoreExpertSource")
            .field(
                "live_planes",
                &self.planes.iter().filter(|p| p.is_some()).count(),
            )
            .field("crc_enabled", &self.crc_enabled)
            .finish_non_exhaustive()
    }
}

/// Upper bound on shard split count: bounded reservation, same defense as
/// the GGUF source (a bogus count fails on the first missing shard).
const MAX_SHARDS: u64 = 1 << 12;

/// One plane's resolved read plan for a batched page-in.
struct Planned {
    /// Position of the shard in the manifest (resolved at planning; no
    /// post-drain re-lookup of the plane table).
    shard: usize,
    offset: u64,
    stride: usize,
    covering: usize,
    expected: Option<u32>,
    /// `None`: reads in place; `Some(r)`: scratch window, for reason `r`.
    scratch: Option<ScratchReason>,
    logical_at: usize,
}

thread_local! {
    /// Batched page-in planning buffers (plans, scratch-plane indices,
    /// scratch covering lengths), cleared and reused per call so the §5.4
    /// hot path allocates nothing steady-state.
    static PLAN: std::cell::RefCell<(Vec<Planned>, Vec<usize>, Vec<usize>)> = const {
        std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new()))
    };
}

thread_local! {
    /// Reused page-aligned covering-region scratch for planes whose slot
    /// region cannot host the queued read themselves (misaligned tensor base
    /// or an undersized plane buffer). Over-allocated by one page and sliced
    /// at the first page-aligned address (same trick as the §5.4 open-time
    /// O_DIRECT probe): the queue checks 4 KiB dst alignment, which a plain
    /// `Vec<u8>` allocation (align 1) would silently fail. Reserved to the
    /// largest plane at `open` on the opening thread; other threads allocate
    /// on first use, then never again — steady-state page-in allocates
    /// nothing (§5.4 hot path).
    static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Page-aligned window of `need` bytes inside an over-allocated scratch
/// `Vec`: resizes to `need + DIRECT_ALIGN - 1` and slices at the first
/// 4 KiB-aligned address. Recomputed per call because a growth-triggered
/// realloc may move the allocation.
fn aligned_window(scratch: &mut Vec<u8>, need: usize) -> &mut [u8] {
    let page = DIRECT_ALIGN as usize;
    let raw = need + page - 1;
    if scratch.len() < raw {
        scratch.resize(raw, 0);
    }
    let skip = (page - scratch.as_ptr() as usize % page) % page;
    &mut scratch[skip..skip + need]
}

impl StoreExpertSource {
    /// Opens the manifest's replica set and resolves every `expert_index`
    /// entry to absolute per-expert file offsets. The manifest offsets are
    /// verified against the replica files' GGUF tensor tables and the shard
    /// sizes re-checked (`ReplicaRegistry::open`, §5.3); a missing
    /// `expert_index` is a construction error (fail fast, §4.3).
    ///
    /// # Errors
    /// Manifest load/parse failure, replica open failure, a tensor-table
    /// mismatch, or a manifest entry that cannot be tied to a live expert
    /// plane.
    pub fn open(manifest_path: &Path, queue: Arc<ChunkQueue>) -> Result<Self, SourceError> {
        let manifest = load_manifest(manifest_path)?;
        if manifest.expert_index.as_ref().is_none_or(Vec::is_empty) {
            return Err(SourceError::Store(StoreError::Invalid {
                msg: format!(
                    "manifest {}: missing `expert_index`",
                    manifest_path.display()
                ),
            }));
        }
        Self::from_manifest(manifest, manifest_path, queue)
    }

    /// Opens the split of `model` with every copy's folder as a replica of
    /// every shard. A `manifest` supplies the shards and checksums; without
    /// one the shards are stat'ed and the planes come from the tensor tables.
    ///
    /// # Errors
    /// As [`Self::open`], plus a failed split walk; an absent `expert_index`
    /// is derived, not an error.
    pub fn open_copies(
        model: &Path,
        copies: &[ReadCopy],
        manifest: Option<&Path>,
        queue: Arc<ChunkQueue>,
    ) -> Result<Self, SourceError> {
        let dirs: Vec<_> = copies.iter().map(|c| c.dir.clone()).collect();
        let mut m = match manifest {
            Some(p) => load_manifest(p)?,
            None => ModelManifest {
                shards: golem_gguf::shard_stamps(model)?
                    .into_iter()
                    .map(|(file, bytes, _)| ShardEntry {
                        file,
                        bytes,
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            },
        };
        for shard in &mut m.shards {
            shard.replicas.clone_from(&dirs);
        }
        Self::from_manifest(m, manifest.unwrap_or(model), queue)
    }

    /// `label` names the manifest (or the model) in log messages.
    fn from_manifest(
        manifest: ModelManifest,
        label: &Path,
        queue: Arc<ChunkQueue>,
    ) -> Result<Self, SourceError> {
        let registry = ReplicaRegistry::open(&manifest)?;

        // Shard-split arithmetic, same as GgufPreadSource derives from the
        // GGUF headers: shard i's absolute tensor base = data-section start
        // + table offset; expert i's row sits `offsets_bytes[i]` into the
        // tensor. The first replica's tables are authoritative; all other
        // replicas are cross-checked against them below (§5.3).
        let first = manifest.shards[0].replicas[0].join(&manifest.shards[0].file);
        let mut f0 = File::open(&first)?;
        let kvs = read_kvs(&mut f0)?;
        let split_count = match golem_gguf::kv_int(&kvs, "split.count") {
            None => 1,
            Some(n) if n == 0 || n > MAX_SHARDS => {
                return Err(SourceError::Store(StoreError::Invalid {
                    msg: format!("implausible split.count {n} in {}", first.display()),
                }));
            }
            Some(n) => n,
        };
        // Dense lead: pool layers are renumbered to exclude it, exactly like
        // the GGUF source — manifest layers are `blk.N` GGUF indices.
        let dense_lead = u32::try_from(arch_kv_int(&kvs, "leading_dense_block_count").unwrap_or(0))
            .map_err(|_| {
                SourceError::Store(StoreError::Invalid {
                    msg: "leading_dense_block_count > u32::MAX".into(),
                })
            })?;

        let live = match arch_kv_int(&kvs, "block_count") {
            Some(_) => Some(golem_gguf::live_layers(&kvs)?),
            None => None,
        };

        // tensor name → (shard, absolute base, row stride, n_experts).
        let mut tables: HashMap<String, (usize, u64, u64, u32)> = HashMap::new();
        // Per-shard expert-tensor signatures (tensor-table offset, ggml
        // type, dims): the replica identity each shard's replicas must match
        // byte-for-byte (§5.3). Only expert tensors participate — attention,
        // norm, and embedding tensors may legitimately differ in count and
        // are not routed through this source.
        /// One shard's expert-tensor signature: name → (offset, ggml type, dims).
        type ShardSig = HashMap<String, (u64, u32, [u64; 3])>;
        let mut sig: Vec<ShardSig> = vec![HashMap::new(); split_count as usize];
        for shard in 0..split_count {
            let shard_ix = shard as usize;
            let sp = shard_path(&first, shard, split_count)?;
            if split_count > 1 {
                // The manifest's shard list must be the split order; a
                // reordered manifest would map planes onto wrong files.
                let want = manifest
                    .shards
                    .get(shard_ix)
                    .ok_or_else(|| {
                        SourceError::Store(StoreError::Invalid {
                            msg: format!(
                                "manifest has {} shards but the GGUF split has {split_count}",
                                manifest.shards.len()
                            ),
                        })
                    })?
                    .file
                    .clone();
                if sp.file_name().and_then(|n| n.to_str()) != Some(want.as_str()) {
                    return Err(SourceError::Store(StoreError::Invalid {
                        msg: format!(
                            "shard {shard}: manifest file `{want}` != discovered `{}`",
                            sp.display()
                        ),
                    }));
                }
            }
            let mut f = File::open(&sp)?;
            let data_start = data_section_offset(&mut f)?;
            for e in tensor_entries(&mut f)? {
                if e.expert_kind().is_none() {
                    continue;
                }
                let stride = ggml_row_bytes(e.ggml_type, e.dims[0])
                    .ok_or(SourceError::UnknownGgmlType {
                        name: e.name.clone(),
                        ggml_type: e.ggml_type,
                    })?
                    .checked_mul(e.dims[1])
                    .ok_or_else(|| SourceError::StrideOverflow {
                        name: e.name.clone(),
                    })?;
                let base = data_start.checked_add(e.offset).ok_or_else(|| {
                    SourceError::StrideOverflow {
                        name: e.name.clone(),
                    }
                })?;
                let n_experts =
                    u32::try_from(e.dims[2]).map_err(|_| SourceError::StrideOverflow {
                        name: e.name.clone(),
                    })?;
                tables.insert(e.name.clone(), (shard_ix, base, stride, n_experts));
                sig[shard_ix].insert(e.name.clone(), (e.offset, e.ggml_type, e.dims));
            }
        }
        // Cross-check every remaining replica's tensor table against the
        // first: size and layout must match, or planes would resolve to
        // different bytes depending on which replica served the read (§5.3).
        for (s, shard) in manifest
            .shards
            .iter()
            .enumerate()
            .take(split_count as usize)
        {
            for (r, rep) in shard.replicas.iter().enumerate() {
                let rp = rep.join(&shard.file);
                let first_replica = s == 0 && r == 0;
                if first_replica || rp == shard_path(&first, s as u64, split_count)? {
                    continue; // already walked above
                }
                let mut f = File::open(&rp)?;
                let mut seen = 0usize;
                for e in tensor_entries(&mut f)? {
                    if e.expert_kind().is_none() {
                        continue; // non-expert tensors are not routed here
                    }
                    match sig[s].get(&e.name) {
                        Some(&(off, ty, dims))
                            if off == e.offset && ty == e.ggml_type && dims == e.dims => {}
                        _ => {
                            return Err(SourceError::Store(StoreError::Invalid {
                                msg: format!(
                                    "replica {} tensor `{}` differs from the first replica's shard-{s} tensor table (§5.3)",
                                    rp.display(),
                                    e.name
                                ),
                            }));
                        }
                    }
                    seen += 1;
                }
                if seen != sig[s].len() {
                    return Err(SourceError::Store(StoreError::Invalid {
                        msg: format!(
                            "replica {} has {seen} expert tensors, first replica's shard {s} has {} (§5.3)",
                            rp.display(),
                            sig[s].len()
                        ),
                    }));
                }
            }
        }

        let index = match manifest.expert_index.clone().filter(|i| !i.is_empty()) {
            Some(index) => index,
            // MTP/NextN blocks are never pool layers, as in the GGUF source.
            None => tables
                .iter()
                .filter(|(name, _)| {
                    let blk = blk_of(name);
                    live.as_ref()
                        .zip(blk)
                        .is_none_or(|(live, blk)| live.contains(&blk))
                })
                .map(|(name, &(_, _, stride, experts))| ExpertIndexEntry {
                    tensor: name.clone(),
                    experts,
                    bytes_per_expert: stride,
                    offsets_bytes: (0..u64::from(experts)).map(|i| i * stride).collect(),
                    ..Default::default()
                })
                .collect(),
        };

        let mut planes: Vec<Option<StorePlane>> = Vec::new();
        let mut crc_count = 0usize;
        let mut max_covering = 0usize;
        for entry in &index {
            let kind = ExpertKind::from_tensor_name(&entry.tensor)
                .ok_or_else(|| SourceError::UnnamedBlock(entry.tensor.clone()))?;
            let blk = blk_of(&entry.tensor)
                .ok_or_else(|| SourceError::UnnamedBlock(entry.tensor.clone()))?;
            if blk >= MAX_BLOCKS {
                return Err(SourceError::BlockOutOfRange {
                    name: entry.tensor.clone(),
                });
            }
            if blk < dense_lead {
                return Err(SourceError::Store(StoreError::Invalid {
                    msg: format!(
                        "`{}`: blk.{blk} is inside the dense lead of {dense_lead}",
                        entry.tensor
                    ),
                }));
            }
            let layer = blk - dense_lead;
            let Some(&(shard, base, stride, n_experts)) = tables.get(&entry.tensor) else {
                return Err(SourceError::Store(StoreError::Invalid {
                    msg: format!("`{}`: not found in the replica tensor tables", entry.tensor),
                }));
            };
            if entry.bytes_per_expert != stride || entry.experts != n_experts {
                return Err(SourceError::Store(StoreError::Invalid {
                    msg: format!(
                        "`{}`: manifest says {} experts × {} B, tensor table says {n_experts} × {stride} B",
                        entry.tensor, entry.experts, entry.bytes_per_expert
                    ),
                }));
            }
            // §5.3: sizes re-checked on open — every expert row must lie
            // inside the registry-verified shard size.
            let file_len = manifest.shards[shard].bytes;
            let mut offsets = Vec::with_capacity(entry.offsets_bytes.len());
            for &o in &entry.offsets_bytes {
                let abs = base
                    .checked_add(o)
                    .ok_or_else(|| SourceError::StrideOverflow {
                        name: entry.tensor.clone(),
                    })?;
                if stride > file_len.saturating_sub(abs) {
                    return Err(SourceError::Store(StoreError::Invalid {
                        msg: format!(
                            "`{}`: expert row at {abs} exceeds shard size {file_len} (§5.3)",
                            entry.tensor
                        ),
                    }));
                }
                offsets.push(abs);
            }
            if entry.crc32c.is_some() {
                crc_count += 1;
            }
            // §5.4 covering length per expert, computed arithmetically (no
            // plan Vec, no per-expert allocation at open either).
            let mut covering = Vec::with_capacity(offsets.len());
            for &abs in &offsets {
                let start = abs - abs % DIRECT_ALIGN;
                let end = (abs + stride).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
                let cov =
                    usize::try_from(end - start).map_err(|_| SourceError::StrideOverflow {
                        name: entry.tensor.clone(),
                    })?;
                max_covering = max_covering.max(cov);
                covering.push(u32::try_from(cov).map_err(|_| SourceError::StrideOverflow {
                    name: entry.tensor.clone(),
                })?);
            }
            let total_bytes = stride.checked_mul(u64::from(n_experts)).ok_or_else(|| {
                SourceError::StrideOverflow {
                    name: entry.tensor.clone(),
                }
            })?;
            let ix = plane_index(layer, kind);
            if planes.len() <= ix {
                planes.resize_with(ix + 1, || None);
            }
            planes[ix] = Some(StorePlane {
                shard,
                offsets,
                stride,
                n_experts,
                covering,
                total_bytes,
                crc: entry.crc32c.clone(),
            });
        }
        // Reserve the aligned scratch to the largest covering region up
        // front (plus page slack) so the opening thread never reallocs.
        SCRATCH.with(|s| {
            s.borrow_mut()
                .reserve(max_covering + DIRECT_ALIGN as usize - 1)
        });
        let crc_enabled = crc_count > 0;
        if !crc_enabled {
            // Once at startup, not once per read (§5.3 D-4 opt-out).
            tracing::info!(
                manifest = %label.display(),
                "manifest carries no crc32c digests; plane CRC verification is skipped"
            );
        } else if crc_count < index.len() {
            // Partially digested manifest: only some planes are verified.
            tracing::warn!(
                manifest = %label.display(),
                "manifest carries crc32c for {crc_count} of {} planes; the rest skip verification",
                index.len()
            );
        }
        Ok(Self {
            queue,
            registry,
            planes,
            crc_enabled,
            last_health: AtomicU8::new(InstanceHealth::Healthy as u8),
            checksum_degraded: AtomicBool::new(false),
            scratch_cap: 3 * max_covering.div_ceil(DIRECT_ALIGN as usize) * DIRECT_ALIGN as usize,
            scratch_planes: Default::default(),
        })
    }

    /// Cumulative planes served through the scratch window instead of in
    /// place (§5.4).
    pub fn scratch_planes(&self) -> u64 {
        self.scratch_by_reason().iter().sum()
    }

    /// [`Self::scratch_planes`] split by [`ScratchReason`] (head, len, align).
    pub fn scratch_by_reason(&self) -> [u64; 3] {
        self.scratch_planes
            .each_ref()
            .map(|c| c.load(Ordering::Relaxed))
    }

    fn note_scratch(&self, r: ScratchReason, n: u64) {
        self.scratch_planes[r as usize].fetch_add(n, Ordering::Relaxed);
    }

    /// Whether §5.3 CRC verification is active.
    pub fn crc_enabled(&self) -> bool {
        self.crc_enabled
    }

    /// Takes (and resets) the shared queue's cumulative disk time (ns) and
    /// byte counters (§11 per-step timing snapshots).
    pub fn take_disk_stats(&self) -> (u64, u64) {
        self.queue.take_disk_stats()
    }

    /// Drains the shared queue ran serially on the caller (every crew busy).
    pub fn serial_fallbacks(&self) -> u64 {
        self.queue.serial_fallbacks()
    }

    /// Total pageable expert bytes (Σ `stride × n_experts` over live planes;
    /// each product was checked at open).
    pub fn expert_bytes(&self) -> u64 {
        self.planes.iter().flatten().map(|p| p.total_bytes).sum()
    }

    /// The opened replica registry, for health diagnostics.
    pub fn registry(&self) -> &ReplicaRegistry {
        &self.registry
    }

    /// Live instance health (§5.2/§11): atomic replica-health reads, no I/O.
    pub fn health(&self) -> InstanceHealth {
        instance_health(
            &self.registry,
            self.checksum_degraded.load(Ordering::Relaxed),
        )
    }
}

impl ExpertSource for StoreExpertSource {
    fn read_expert(
        &self,
        layer: u32,
        kind: ExpertKind,
        expert: u32,
        into: &mut [u8],
        head: usize,
    ) -> io::Result<()> {
        let Some(p) = self
            .planes
            .get(plane_index(layer, kind))
            .and_then(Option::as_ref)
        else {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("no expert plane layer {layer} kind {kind:?}"),
            ));
        };
        if expert >= p.n_experts {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("expert {expert} out of range (n={})", p.n_experts),
            ));
        }
        let stride = usize::try_from(p.stride).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidInput, "plane stride exceeds usize")
        })?;
        if into.len() < head.saturating_add(stride) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "buffer {} < head {head} + plane stride {stride}",
                    into.len()
                ),
            ));
        }
        let offset = p.offsets[expert as usize];
        let expected = p.crc.as_ref().map(|c| c[expert as usize]);
        // One queued drain per plane (§5.2): enqueue the aligned covering
        // chunks, wait — per-drive striping and replica failover happen
        // inside the drain, never a blocking QD1 read. The covering length
        // was precomputed at open (`StorePlane::covering`); the plan `Vec`
        // that `ChunkQueue::enqueue` builds internally remains an accepted
        // per-read cost of the shared queue, not paid here.
        let covering = p.covering[expert as usize] as usize;
        let logical_at = (offset % DIRECT_ALIGN) as usize;
        // Fast path: the plane buffer can host the aligned covering read
        // itself (aligned base + head scratch room) — bytes land in place,
        // no copy.
        let Some(reason) = scratch_reason(into, head, logical_at, covering) else {
            return self.drain(p.shard, offset, stride, expected, &mut into[..covering]);
        };
        SCRATCH.with(|s| -> io::Result<()> {
            let mut scratch = s.borrow_mut();
            let buf = aligned_window(&mut scratch, covering);
            self.drain(p.shard, offset, stride, expected, buf)?;
            self.note_scratch(reason, 1);
            into[head..head + stride].copy_from_slice(&buf[logical_at..logical_at + stride]);
            Ok(())
        })
    }

    /// One queued drain for the whole unit (§5.2): every plane is resolved
    /// and validated up front, all covering reads are enqueued as one batch,
    /// and a single [`ReadBatch::wait`] drains them — per-drive striping,
    /// replica failover, and per-plane CRC verification happen inside that
    /// one drain. Planes that cannot host their aligned covering read in
    /// place (misaligned tensor base or undersized region) share the
    /// thread-local page-aligned scratch, split into per-plane windows; the
    /// in-place rule is unchanged from [`Self::read_expert`]. Scratch is
    /// bounded to `scratch_cap`: when the scratch windows exceed it they
    /// drain in successive sub-batches that reuse the same scratch.
    fn read_expert_batched(
        &self,
        layer: u32,
        batch: &[(ExpertKind, u32)],
        targets: &mut [(&mut [u8], usize)],
    ) -> io::Result<()> {
        if batch.len() != targets.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("batch {} != targets {}", batch.len(), targets.len()),
            ));
        }
        // Resolve + validate every plane before enqueueing anything: a bad
        // plane must fail the unit before any bytes move (§3.4).
        let page = DIRECT_ALIGN as usize;
        PLAN.with(|pb| -> io::Result<()> {
            let (plans, scratch_planes, scratch_covs) = &mut *pb.borrow_mut();
            plans.clear();
            scratch_planes.clear();
            scratch_covs.clear();
            for (i, &(kind, expert)) in batch.iter().enumerate() {
                let Some(p) = self
                    .planes
                    .get(plane_index(layer, kind))
                    .and_then(Option::as_ref)
                else {
                    return Err(io::Error::new(
                        io::ErrorKind::NotFound,
                        format!("no expert plane layer {layer} kind {kind:?}"),
                    ));
                };
                if expert >= p.n_experts {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("expert {expert} out of range (n={})", p.n_experts),
                    ));
                }
                let stride = usize::try_from(p.stride).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "plane stride exceeds usize")
                })?;
                let (into, head) = &targets[i];
                if into.len() < head.saturating_add(stride) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "buffer {} < head {head} + plane stride {stride}",
                            into.len()
                        ),
                    ));
                }
                let offset = p.offsets[expert as usize];
                let covering = p.covering[expert as usize] as usize;
                let logical_at = (offset % DIRECT_ALIGN) as usize;
                let scratch = scratch_reason(into, *head, logical_at, covering);
                if scratch.is_some() {
                    scratch_planes.push(i);
                }
                plans.push(Planned {
                    shard: p.shard,
                    offset,
                    stride,
                    covering,
                    expected: p.crc.as_ref().map(|c| c[expert as usize]),
                    scratch,
                    logical_at,
                });
            }
            scratch_covs.extend(scratch_planes.iter().map(|&i| plans[i].covering));

            SCRATCH.with(|s| -> io::Result<()> {
                let mut scratch = s.borrow_mut();
                // Scratch planes drain in sub-batches whose page-rounded
                // windows fit `scratch_cap`; in-place planes ride with the
                // first. No scratch planes: exactly one drain (§5.2).
                let mut first = 0usize;
                loop {
                    let mut end = first;
                    let mut need = 0usize;
                    while end < scratch_covs.len() {
                        let rounded = scratch_covs[end].div_ceil(page) * page;
                        if end > first && need + rounded > self.scratch_cap {
                            break;
                        }
                        need += rounded;
                        end += 1;
                    }
                    let raw = need + page - 1;
                    if end > first && scratch.len() < raw {
                        scratch.resize(raw, 0);
                    }

                    // Each window is rounded to a page multiple so the next
                    // stays aligned; no per-call window allocation.
                    let degraded_before = self.queue.degraded_reads();
                    let mut rb = self.queue.batch();
                    if first == 0 {
                        for ((into, _), plan) in targets.iter_mut().zip(plans.iter()) {
                            if plan.scratch.is_none() {
                                rb.push(ReadJob {
                                    shard_index: plan.shard,
                                    offset: plan.offset,
                                    len: plan.stride,
                                    expected_crc: plan.expected.unwrap_or(0),
                                    verify_crc: plan.expected.is_some(),
                                    prefetch: false,
                                    sources: &self.registry,
                                    dst: &mut into[..plan.covering],
                                });
                            }
                        }
                    }
                    let mut rest: &mut [u8] = scratch.as_mut_slice();
                    for si in first..end {
                        let plan = &plans[scratch_planes[si]];
                        let cov = scratch_covs[si];
                        let rounded = cov.div_ceil(page) * page;
                        let skip = (page - rest.as_ptr() as usize % page) % page;
                        let (head, tail) = rest.split_at_mut(skip + rounded);
                        rest = tail;
                        rb.push(ReadJob {
                            shard_index: plan.shard,
                            offset: plan.offset,
                            len: plan.stride,
                            expected_crc: plan.expected.unwrap_or(0),
                            verify_crc: plan.expected.is_some(),
                            prefetch: false,
                            sources: &self.registry,
                            dst: &mut head[skip..skip + cov],
                        });
                    }
                    let result = rb.wait();
                    self.note_wait_outcome(degraded_before, &result);
                    result.map_err(|e| match e {
                        StoreError::Io { source, .. } => source,
                        other @ StoreError::Unavailable { .. } => {
                            io::Error::new(io::ErrorKind::NotFound, other.to_string())
                        }
                        other @ StoreError::Crc { .. } => {
                            io::Error::new(io::ErrorKind::InvalidData, other.to_string())
                        }
                        other => io::Error::new(io::ErrorKind::InvalidInput, other.to_string()),
                    })?;

                    // Copy each logical row out of its window (the only
                    // second copy, same rule as read_expert). The drain did
                    // not move the scratch; re-walk it from the start.
                    let mut rest: &mut [u8] = scratch.as_mut_slice();
                    for si in first..end {
                        let i = scratch_planes[si];
                        let plan = &plans[i];
                        let cov = scratch_covs[si];
                        let rounded = cov.div_ceil(page) * page;
                        let skip = (page - rest.as_ptr() as usize % page) % page;
                        let (head_win, tail) = rest.split_at_mut(skip + rounded);
                        rest = tail;
                        let w = &head_win[skip..skip + cov];
                        let (into, head) = &mut targets[i];
                        into[*head..*head + plan.stride]
                            .copy_from_slice(&w[plan.logical_at..plan.logical_at + plan.stride]);
                    }
                    for &i in &scratch_planes[first..end] {
                        if let Some(r) = plans[i].scratch {
                            self.note_scratch(r, 1);
                        }
                    }
                    first = end;
                    if first >= scratch_covs.len() {
                        return Ok(());
                    }
                }
            })
        })
    }

    fn plane(&self, layer: u32, kind: ExpertKind, expert: u32) -> Option<(u64, u64)> {
        let p = self.planes.get(plane_index(layer, kind))?.as_ref()?;
        Some((*p.offsets.get(expert as usize)?, p.stride))
    }
}

impl StoreExpertSource {
    /// Recomputes instance health (§5.2/§11) and warns on transition. The
    /// §5.3 flag is sticky (`checksum_degraded`), so once a CRC mismatch has
    /// been recorded no later outcome can recompute a state below
    /// `DegradedChecksum`. Cheap: shard-wide atomic health reads, no I/O.
    fn note_health(&self) {
        let now = instance_health(
            &self.registry,
            self.checksum_degraded.load(Ordering::Relaxed),
        );
        let prev = self.last_health.swap(now as u8, Ordering::Relaxed);
        // Relaxed is sufficient: health only moves toward worse states, so a
        // lost race between concurrent waiters costs at most a duplicate
        // transition warn — accepted noise, never a state regression.
        if prev != now as u8 {
            // Invariant: `prev` was only ever written from `now as u8`, so
            // `from_u8` round-trips; the `unwrap_or` keeps a library panic
            // impossible if that invariant were ever broken.
            let from = InstanceHealth::from_u8(prev).unwrap_or(InstanceHealth::Healthy);
            tracing::warn!(
                from = ?from,
                to = ?now,
                "store instance health transition (§5.2/§11)"
            );
        }
    }

    /// Records one `wait` outcome (§5.2/§11). A CRC mismatch latches the
    /// sticky §5.3 flag; health is recomputed on failure AND whenever the
    /// queue reported replica degradation during the drain, so a
    /// degraded-with-survivor failover that succeeds still surfaces its
    /// `DegradedReplica`/`DegradedChecksum` transition.
    fn note_wait_outcome(&self, degraded_before: u64, result: &Result<(), StoreError>) {
        if matches!(result, Err(StoreError::Crc { .. })) {
            self.checksum_degraded.store(true, Ordering::Relaxed);
        }
        if result.is_err() || self.queue.degraded_reads() != degraded_before {
            self.note_health();
        }
    }

    /// Enqueues one plane's logical read and drains it through the shared
    /// queue, mapping [`StoreError`] onto [`io::Error`].
    fn drain(
        &self,
        shard: usize,
        offset: u64,
        stride: usize,
        expected: Option<u32>,
        dst: &mut [u8],
    ) -> io::Result<()> {
        let degraded_before = self.queue.degraded_reads();
        let result = self
            .queue
            .enqueue(ReadJob {
                shard_index: shard,
                offset,
                len: stride,
                expected_crc: expected.unwrap_or(0),
                verify_crc: expected.is_some(),
                prefetch: false,
                sources: &self.registry,
                dst,
            })
            .wait();
        self.note_wait_outcome(degraded_before, &result);
        result.map_err(|e| match e {
            StoreError::Io { source, .. } => source,
            other @ StoreError::Unavailable { .. } => {
                io::Error::new(io::ErrorKind::NotFound, other.to_string())
            }
            other @ StoreError::Crc { .. } => {
                io::Error::new(io::ErrorKind::InvalidData, other.to_string())
            }
            other => io::Error::new(io::ErrorKind::InvalidInput, other.to_string()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use golem_store::ShardSources as _;
    use std::path::PathBuf;
    const SHARD0: &str = "m-00001-of-00002.gguf";
    const SHARD1: &str = "m-00002-of-00002.gguf";
    const FILE_BYTES: u64 = 8192;
    /// f32 plane `dims = [4, 1, 2]` → 16 B per expert row, 2 experts.
    const STRIDE: u64 = 16;
    const N_EXPERTS: u32 = 2;

    /// Expert-row bytes for shard/expert: shard 0 rows are 0..16, 16..32;
    /// shard 1 rows start at 100.
    fn row_bytes(shard: usize, expert: u32) -> Vec<u8> {
        let base = if shard == 0 { 0u8 } else { 100 };
        ((expert * STRIDE as u32)..(expert * STRIDE as u32 + STRIDE as u32))
            .map(|i| base + i as u8)
            .collect()
    }

    fn write_shard(dir: &Path, name: &str, shard_no: u64, kvs: &[xtask::gguf::GgufKv]) -> u64 {
        let kind = match shard_no {
            0 => "ffn_gate_exps",
            _ => "ffn_up_exps",
        };
        let mut payload = row_bytes(shard_no as usize, 0);
        payload.extend(row_bytes(shard_no as usize, 1));
        let meta = xtask::gguf::GgufTensorMeta {
            name: format!("blk.1.{kind}.weight"),
            dims: vec![4, 1, u64::from(N_EXPERTS)],
            ggml_type: 0, // F32
        };
        let f = std::fs::File::create(dir.join(name)).unwrap();
        let data_start = xtask::gguf::write_gguf(&mut &f, kvs, &[(meta, payload)]).unwrap();
        drop(f);
        // Pad to FILE_BYTES so an aligned 4 KiB covering read never hits EOF.
        let len = dir.join(name).metadata().unwrap().len();
        std::fs::OpenOptions::new()
            .append(true)
            .open(dir.join(name))
            .unwrap()
            .write_all(&vec![0u8; (FILE_BYTES - len) as usize])
            .unwrap();
        data_start
    }

    /// Like `write_shard`, but writes into a replica directory and may add
    /// a non-expert tensor (`blk.1.attn_norm.weight`), which replica
    /// cross-checks must ignore (§5.3).
    fn write_replica_shard(
        dir: &Path,
        name: &str,
        shard_no: u64,
        kvs: &[xtask::gguf::GgufKv],
        extra_non_expert: bool,
    ) {
        let kind = match shard_no {
            0 => "ffn_gate_exps",
            _ => "ffn_up_exps",
        };
        let mut payload = row_bytes(shard_no as usize, 0);
        payload.extend(row_bytes(shard_no as usize, 1));
        let expert = xtask::gguf::GgufTensorMeta {
            name: format!("blk.1.{kind}.weight"),
            dims: vec![4, 1, u64::from(N_EXPERTS)],
            ggml_type: 0,
        };
        let mut tensors = vec![(expert, payload)];
        if extra_non_expert {
            tensors.push((
                xtask::gguf::GgufTensorMeta {
                    name: "blk.1.attn_norm.weight".into(),
                    dims: vec![4, 1, 1],
                    ggml_type: 0,
                },
                vec![7u8; 16],
            ));
        }
        let f = std::fs::File::create(dir.join(name)).unwrap();
        xtask::gguf::write_gguf(&mut &f, kvs, &tensors).unwrap();
        let len = dir.join(name).metadata().unwrap().len();
        std::fs::OpenOptions::new()
            .append(true)
            .open(dir.join(name))
            .unwrap()
            .write_all(&vec![0u8; (FILE_BYTES - len) as usize])
            .unwrap();
    }

    use std::io::Write as _;

    /// Two-shard fixture: blk.1 gate in shard 0, up in shard 1; dense lead 1.
    /// `crc`: `None` — no digests; `Some(true)` — correct digests;
    /// `Some(false)` — deliberately wrong digests (mismatch injection).
    /// Returns (manifest path, shard-0 data-section offset).
    /// The manifest's path; its folder is removed with it.
    struct Manifest(PathBuf, #[allow(dead_code)] tempfile::TempDir);

    impl std::ops::Deref for Manifest {
        type Target = PathBuf;
        fn deref(&self) -> &Self::Target {
            &self.0
        }
    }

    impl AsRef<std::path::Path> for Manifest {
        fn as_ref(&self) -> &std::path::Path {
            &self.0
        }
    }

    fn fixture(tag: &str, crc: Option<bool>) -> (Manifest, u64, u64) {
        fixture_in(tag, [crc, crc], 1)
    }

    /// `crc` per expert_index entry (gate/shard0, up/shard1); `reps`:
    /// replica dirs per shard (each written identically) so tests can
    /// exercise failover-with-survivor.
    fn fixture_in(tag: &str, crc: [Option<bool>; 2], reps: usize) -> (Manifest, u64, u64) {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().to_owned();
        let kvs0 = vec![
            xtask::gguf::GgufKv {
                key: "general.architecture".into(),
                value: xtask::gguf::GgufValue::Str("glm4moe".into()),
            },
            xtask::gguf::GgufKv {
                key: "glm4moe.leading_dense_block_count".into(),
                value: xtask::gguf::GgufValue::U32(1),
            },
            xtask::gguf::GgufKv {
                key: "split.count".into(),
                value: xtask::gguf::GgufValue::U32(2),
            },
        ];
        let kvs1 = vec![xtask::gguf::GgufKv {
            key: "split.count".into(),
            value: xtask::gguf::GgufValue::U32(2),
        }];
        let d0 = write_shard(&dir, SHARD0, 0, &kvs0);
        let d1 = write_shard(&dir, SHARD1, 1, &kvs1);
        // Additional replicas get identical copies in their own dirs.
        let mut rep_dirs = vec![dir.clone()];
        for r in 1..reps {
            let rd = dir.join(format!("rep{r}"));
            std::fs::create_dir_all(&rd).unwrap();
            write_shard(&rd, SHARD0, 0, &kvs0);
            write_shard(&rd, SHARD1, 1, &kvs1);
            rep_dirs.push(rd);
        }

        let crc_json = |shard: usize| -> String {
            let Some(good) = crc[shard] else {
                return String::new();
            };
            let mut c0 = crc32c::crc32c(&row_bytes(shard, 0));
            let mut c1 = crc32c::crc32c(&row_bytes(shard, 1));
            if !good {
                c0 = c0.wrapping_add(1);
                c1 = c1.wrapping_add(1);
            }
            format!(r#", "crc32c": [{c0}, {c1}]"#)
        };
        let sha = "0".repeat(64);
        let rep_list = rep_dirs
            .iter()
            .map(|d| format!("\"{}\"", d.display()))
            .collect::<Vec<_>>()
            .join(", ");
        let json = format!(
            r#"{{
                "name": "{tag}",
                "shards": [
                    {{"file": "{SHARD0}", "bytes": {FILE_BYTES}, "sha256": "{sha}", "replicas": [{rep_list}]}},
                    {{"file": "{SHARD1}", "bytes": {FILE_BYTES}, "sha256": "{sha}", "replicas": [{rep_list}]}}
                ],
                "expert_index": [
                    {{"tensor": "blk.1.ffn_gate_exps.weight", "layer": 1, "experts": {N_EXPERTS},
                      "bytes_per_expert": {STRIDE}, "offsets_bytes": [0, {STRIDE}]{}}},
                    {{"tensor": "blk.1.ffn_up_exps.weight", "layer": 1, "experts": {N_EXPERTS},
                      "bytes_per_expert": {STRIDE}, "offsets_bytes": [0, {STRIDE}]{}}}
                ]
            }}"#,
            crc_json(0),
            crc_json(1),
        );
        let path = dir.join("manifest.json");
        std::fs::write(&path, json).unwrap();
        (Manifest(path, tmp), d0, d1)
    }

    #[test]
    fn a_derived_index_leaves_out_nextn_layers() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().to_owned();
        let kv = |key: &str, value| xtask::gguf::GgufKv {
            key: key.into(),
            value,
        };
        use xtask::gguf::GgufValue::{Str, U32};
        let kvs = [
            kv("general.architecture", Str("glm4moe".into())),
            kv("glm4moe.leading_dense_block_count", U32(1)),
            kv("glm4moe.block_count", U32(3)),
            kv("glm4moe.nextn_predict_layers", U32(1)),
        ];
        let tensors: Vec<_> = [1, 2]
            .map(|blk| {
                let meta = xtask::gguf::GgufTensorMeta {
                    name: format!("blk.{blk}.ffn_up_exps.weight"),
                    dims: vec![4, 1, u64::from(N_EXPERTS)],
                    ggml_type: 0,
                };
                (meta, vec![0u8; 2 * STRIDE as usize])
            })
            .into();
        let f = std::fs::File::create(dir.join("m.gguf")).unwrap();
        xtask::gguf::write_gguf(&mut &f, &kvs, &tensors).unwrap();
        let copies = [golem_store::ReadCopy {
            alias: "nextn".into(),
            at: dir.clone(),
            dir: dir.clone(),
            ratio: 1,
        }];
        let queue = Arc::new(ChunkQueue::new(1, None).with_copies(&copies));
        let src =
            StoreExpertSource::open_copies(&dir.join("m.gguf"), &copies, None, queue).unwrap();
        let live: Vec<_> = src.planes.iter().flatten().collect();
        assert_eq!(live.len(), 1, "blk.2 is the NextN block");
    }

    #[test]
    fn copies_open_with_and_without_a_manifest() {
        let (mpath, _, _) = fixture_in("copies", [Some(true), Some(true)], 2);
        let dir = mpath.parent().unwrap();
        let copies: Vec<_> = [dir.to_path_buf(), dir.join("rep1")]
            .into_iter()
            .enumerate()
            .map(|(i, dir)| golem_store::ReadCopy {
                alias: format!("open{i}"),
                at: dir.clone(),
                dir,
                ratio: 1,
            })
            .collect();
        // An empty index derives the planes like an absent one.
        let empty = dir.join("empty-index.json");
        let json = std::fs::read_to_string(&mpath).unwrap();
        let (head, _) = json.split_once("\"expert_index\"").unwrap();
        std::fs::write(&empty, format!("{head}\"expert_index\": []}}")).unwrap();
        for manifest in [None, Some(mpath.as_path()), Some(empty.as_path())] {
            let queue = Arc::new(ChunkQueue::new(1, None).with_copies(&copies));
            let src = StoreExpertSource::open_copies(&dir.join(SHARD0), &copies, manifest, queue)
                .unwrap();
            assert_eq!(src.registry().shards()[1].replicas.len(), 2);
            assert_eq!(src.crc_enabled(), manifest == Some(mpath.as_path()));
            let mut buf = vec![0u8; STRIDE as usize];
            src.read_expert(0, ExpertKind::Up, 1, &mut buf, 0).unwrap();
            assert_eq!(buf, row_bytes(1, 1));
        }
    }

    #[test]
    fn maps_layer_kind_expert_to_manifest_shard_offset() {
        let (mpath, d0, d1) = fixture("map", Some(true));
        let src = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap();
        // plane(): entry offsets_bytes position + tensor base (dense lead 1 →
        // pool layer 0). Gate lives in shard 0 at tensor offset 0.
        let (off, stride) = src.plane(0, ExpertKind::Gate, 1).unwrap();
        assert_eq!(stride, STRIDE);
        assert_eq!(off, d0 + STRIDE, "tensor base + offsets_bytes[1]");
        let (uoff, _) = src.plane(0, ExpertKind::Up, 0).unwrap();
        assert_eq!(uoff, d1, "up plane is tensor 0 of the second shard file");

        // read_expert serves the fake bytes: expert rows written by the
        // fixture generator, read back through the shared queue.
        let mut buf = vec![0u8; STRIDE as usize];
        src.read_expert(0, ExpertKind::Gate, 1, &mut buf, 0)
            .unwrap();
        assert_eq!(buf, row_bytes(0, 1));
        src.read_expert(0, ExpertKind::Up, 0, &mut buf, 0).unwrap();
        assert_eq!(buf, row_bytes(1, 0));
    }

    #[test]
    fn missing_expert_index_fails_construction() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().to_owned();
        let sha = "0".repeat(64);
        std::fs::write(dir.join("a.gguf"), vec![0u8; 8192]).unwrap();
        let json = format!(
            r#"{{"name": "t", "shards": [{{"file": "a.gguf", "bytes": 8192,
                  "sha256": "{sha}", "replicas": ["{}"]}}]}}"#,
            dir.display()
        );
        let p = dir.join("manifest.json");
        std::fs::write(&p, json).unwrap();
        let err = StoreExpertSource::open(&p, Arc::new(ChunkQueue::new(1, None))).unwrap_err();
        assert!(err.to_string().contains("expert_index"), "{err}");
    }

    #[test]
    fn read_expert_batched_drains_planes_in_one_batch() {
        let (mpath, _, _) = fixture("batched", Some(true));
        let src = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap();
        let batch = [(ExpertKind::Gate, 1u32), (ExpertKind::Up, 0u32)];
        let shard_of = |k: ExpertKind| if k == ExpertKind::Gate { 0 } else { 1 };

        // Page-aligned covering region for one plane (§5.4): the raw buffer,
        // the aligned-window skip, the covering length, the head.
        fn aligned_target(
            src: &StoreExpertSource,
            kind: ExpertKind,
            expert: u32,
        ) -> (Vec<u8>, usize, usize, usize) {
            let (off, stride) = src.plane(0, kind, expert).unwrap();
            let start = off - off % DIRECT_ALIGN;
            let end = (off + stride).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
            let covering = (end - start) as usize;
            let head = (off % DIRECT_ALIGN) as usize;
            let raw = vec![0u8; covering + DIRECT_ALIGN as usize];
            let skip = DIRECT_ALIGN as usize - raw.as_ptr() as usize % DIRECT_ALIGN as usize;
            (raw, skip, covering, head)
        }

        // Fast path: both planes land in place, one batched drain.
        let (mut raw0, skip0, cov0, head0) = aligned_target(&src, ExpertKind::Gate, 1);
        let (mut raw1, skip1, cov1, head1) = aligned_target(&src, ExpertKind::Up, 0);
        {
            let mut targets = [
                (&mut raw0[skip0..skip0 + cov0], head0),
                (&mut raw1[skip1..skip1 + cov1], head1),
            ];
            src.read_expert_batched(0, &batch, &mut targets).unwrap();
        }
        assert_eq!(
            &raw0[skip0 + head0..skip0 + head0 + STRIDE as usize],
            &row_bytes(shard_of(ExpertKind::Gate), 1)[..]
        );
        assert_eq!(
            &raw1[skip1 + head1..skip1 + head1 + STRIDE as usize],
            &row_bytes(shard_of(ExpertKind::Up), 0)[..]
        );

        // Scratch path: head 0 differs from the planes' logical offsets and
        // the buffers are undersized — bytes still land at head after the
        // shared-scratch copy (§5.4).
        let mut g = vec![0u8; STRIDE as usize];
        let mut u = vec![0u8; STRIDE as usize];
        {
            let mut targets = [(&mut g[..], 0usize), (&mut u[..], 0)];
            src.read_expert_batched(0, &batch, &mut targets).unwrap();
        }
        assert_eq!(g, row_bytes(shard_of(ExpertKind::Gate), 1));
        assert_eq!(u, row_bytes(shard_of(ExpertKind::Up), 0));

        // Mixed batch: plane 0 in place, plane 1 through scratch — the
        // scratch windows must skip the in-place plane in both passes.
        let (mut raw, skip, cov, head) = aligned_target(&src, ExpertKind::Gate, 1);
        let mut u = vec![0u8; STRIDE as usize];
        {
            let mut targets = [(&mut raw[skip..skip + cov], head), (&mut u[..], 0usize)];
            src.read_expert_batched(0, &batch, &mut targets).unwrap();
        }
        assert_eq!(
            &raw[skip + head..skip + head + STRIDE as usize],
            &row_bytes(shard_of(ExpertKind::Gate), 1)[..]
        );
        assert_eq!(u, row_bytes(shard_of(ExpertKind::Up), 0));

        // Reversed order: scratch first, in place second.
        let (mut raw, skip, cov, head) = aligned_target(&src, ExpertKind::Up, 0);
        let mut g = vec![0u8; STRIDE as usize];
        {
            let mut targets = [(&mut g[..], 0usize), (&mut raw[skip..skip + cov], head)];
            src.read_expert_batched(0, &batch, &mut targets).unwrap();
        }
        assert_eq!(g, row_bytes(shard_of(ExpertKind::Gate), 1));
        assert_eq!(
            &raw[skip + head..skip + head + STRIDE as usize],
            &row_bytes(shard_of(ExpertKind::Up), 0)[..]
        );
    }

    #[test]
    fn read_expert_batched_bounds_scratch_to_one_unit() {
        let (mpath, _, _) = fixture("bounded-scratch", Some(true));
        let src = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap();
        let shard_of = |k: ExpertKind| if k == ExpertKind::Gate { 0 } else { 1 };
        // Seven scratch planes against a cap of three windows: three drains.
        let batch = [
            (ExpertKind::Gate, 0u32),
            (ExpertKind::Gate, 1),
            (ExpertKind::Up, 0),
            (ExpertKind::Up, 1),
            (ExpertKind::Gate, 1),
            (ExpertKind::Up, 0),
            (ExpertKind::Gate, 0),
        ];
        let page = DIRECT_ALIGN as usize;
        let need: usize = batch
            .iter()
            .map(|&(k, e)| {
                let (off, stride) = src.plane(0, k, e).unwrap();
                let start = off - off % DIRECT_ALIGN;
                let end = (off + stride).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
                (end - start) as usize
            })
            .sum();
        assert!(need > src.scratch_cap, "batch must exceed one unit");

        let mut bufs = vec![vec![0u8; STRIDE as usize]; batch.len()];
        {
            let mut targets: Vec<(&mut [u8], usize)> =
                bufs.iter_mut().map(|b| (&mut b[..], 0usize)).collect();
            src.read_expert_batched(0, &batch, &mut targets).unwrap();
        }
        for (buf, &(k, e)) in bufs.iter().zip(&batch) {
            assert_eq!(buf, &row_bytes(shard_of(k), e), "{k:?} expert {e}");
        }
        let len = SCRATCH.with(|s| s.borrow().len());
        assert!(
            len < src.scratch_cap + page,
            "scratch {len} > cap + page - 1"
        );
        assert_eq!(src.scratch_planes(), batch.len() as u64);
    }

    /// Cross-shard batch where one shard's replicas are all dead: the whole
    /// batched read fails (Unavailable from the dead shard) without hanging.
    #[test]
    fn read_expert_batched_fails_when_a_shards_replicas_die() {
        let (mpath, _, _) = fixture("batched-dead", Some(true));
        let src = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap();
        // Kill shard 1's replicas (the up plane); gate (shard 0) is healthy.
        let replica_count = src.registry().slots(1).len();
        assert!(replica_count > 0);
        for r in 0..replica_count {
            src.registry().slot(1, r).mark_degraded();
        }
        let batch = [(ExpertKind::Gate, 1u32), (ExpertKind::Up, 0u32)];
        let mut g = vec![0u8; STRIDE as usize];
        let mut u = vec![0u8; STRIDE as usize];
        let mut targets = [(&mut g[..], 0usize), (&mut u[..], 0)];
        let err = src
            .read_expert_batched(0, &batch, &mut targets)
            .expect_err("dead shard fails the batched read");
        assert_eq!(err.kind(), io::ErrorKind::NotFound, "{err}");
    }

    #[test]
    fn absent_crc32c_skips_verification_and_logs_once() {
        let (mpath, _, _) = fixture("nocrc", None);
        let src = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap();
        assert!(
            !src.crc_enabled(),
            "no crc32c in manifest → verification off"
        );
        // Reads still succeed with verification skipped.
        let mut buf = vec![0u8; STRIDE as usize];
        src.read_expert(0, ExpertKind::Gate, 0, &mut buf, 0)
            .unwrap();
        assert_eq!(buf, row_bytes(0, 0));

        // The flag is the observable hook for the once-at-open skip log:
        // absent digests → off, present digests → on.
        let (mpath, _, _) = fixture("withcrc", Some(true));
        let src = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap();
        assert!(src.crc_enabled());
    }

    #[test]
    fn fast_in_place_path_when_buffer_hosts_covering_region() {
        let (mpath, _, _) = fixture("fastpath", Some(true));
        let src = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap();
        for (kind, shard) in [(ExpertKind::Gate, 0usize), (ExpertKind::Up, 1)] {
            for expert in 0..2u32 {
                let (off, stride) = src.plane(0, kind, expert).unwrap();
                // The queue's aligned covering region, computed arithmetically.
                let start = off - off % DIRECT_ALIGN;
                let end = (off + stride).div_ceil(DIRECT_ALIGN) * DIRECT_ALIGN;
                let covering = (end - start) as usize;
                let head = (off % DIRECT_ALIGN) as usize;
                // Aligned, page-aligned head + adequately sized dst → bytes
                // land in place. Over-allocate and slice at a page-aligned
                // address so the fast path's dst-alignment guard holds.
                let mut raw = vec![0u8; covering + DIRECT_ALIGN as usize];
                let skip = DIRECT_ALIGN as usize - raw.as_ptr() as usize % DIRECT_ALIGN as usize;
                let buf = &mut raw[skip..skip + covering];
                src.read_expert(0, kind, expert, buf, head).unwrap();
                assert_eq!(
                    &buf[head..head + stride as usize],
                    &row_bytes(shard, expert)[..]
                );
            }
        }
    }

    #[test]
    fn scratch_counts_each_failing_condition() {
        let (mpath, _, _) = fixture("scratch-reasons", Some(true));
        let src = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap();
        let page = DIRECT_ALIGN as usize;
        let (off, stride) = src.plane(0, ExpertKind::Gate, 1).unwrap();
        let head = (off % DIRECT_ALIGN) as usize;
        assert_ne!(head, 0, "fixture must exercise an unaligned plane");
        let covering =
            (off + stride).div_ceil(DIRECT_ALIGN) as usize * page - (off as usize - head);
        let mut raw = vec![0u8; covering + 2 * page];
        let skip = (page - raw.as_ptr() as usize % page) % page;
        let want = row_bytes(0, 1);
        let check = |buf: &mut [u8], h: usize, reason: [u64; 3]| {
            let before = src.scratch_by_reason();
            src.read_expert(0, ExpertKind::Gate, 1, buf, h).unwrap();
            assert_eq!(&buf[h..h + stride as usize], &want[..]);
            let after = src.scratch_by_reason();
            assert_eq!([0, 1, 2].map(|i| after[i] - before[i]), reason);
        };
        check(&mut raw[skip..skip + covering], head, [0; 3]);
        check(&mut raw[skip..skip + covering], 0, [1, 0, 0]);
        check(&mut raw[skip..skip + covering - 1], head, [0, 1, 0]);
        check(&mut raw[skip + 1..skip + 1 + covering], head, [0, 0, 1]);
        assert_eq!(src.scratch_planes(), 3);
    }

    #[test]
    fn replica_with_extra_non_expert_tensor_opens() {
        // Real GGUFs carry attention/norm/embedding tensors in every shard;
        // a genuine second replica differs there and must still open.
        let (mpath, _, _) = fixture("rep-nonexp", None);
        let dir = mpath.parent().unwrap();
        let rep2 = dir.join("replica2");
        std::fs::create_dir_all(&rep2).unwrap();
        let kvs0 = vec![xtask::gguf::GgufKv {
            key: "split.count".into(),
            value: xtask::gguf::GgufValue::U32(2),
        }];
        write_replica_shard(&rep2, SHARD0, 0, &kvs0, true);
        write_replica_shard(&rep2, SHARD1, 1, &kvs0, true);
        let json = std::fs::read_to_string(&mpath).unwrap().replace(
            &format!(r#"replicas": ["{}"]"#, dir.display()),
            &format!(r#"replicas": ["{}", "{}"]"#, dir.display(), rep2.display()),
        );
        std::fs::write(&mpath, json).unwrap();
        StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap();
    }

    #[test]
    fn wrong_shard_tensor_in_replica_fails_open() {
        // Shard 1's expert tensor must match shard 1's signature: a replica
        // carrying the gate tensor (shard 0's) in shard 1 is rejected.
        let (mpath, _, _) = fixture("rep-wrongshard", None);
        let dir = mpath.parent().unwrap();
        let rep2 = dir.join("replica2");
        std::fs::create_dir_all(&rep2).unwrap();
        let kvs0 = vec![xtask::gguf::GgufKv {
            key: "split.count".into(),
            value: xtask::gguf::GgufValue::U32(2),
        }];
        write_replica_shard(&rep2, SHARD0, 0, &kvs0, false);
        write_replica_shard(&rep2, SHARD1, 0, &kvs0, false); // gate layout in shard 1 file
        let json = std::fs::read_to_string(&mpath).unwrap().replace(
            &format!(r#"replicas": ["{}"]"#, dir.display()),
            &format!(r#"replicas": ["{}", "{}"]"#, dir.display(), rep2.display()),
        );
        std::fs::write(&mpath, json).unwrap();
        let err = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap_err();
        assert!(err.to_string().contains("shard-1 tensor table"), "{err}");
    }

    #[test]
    fn manifest_tensor_table_mismatch_fails_open() {
        let (mpath, _, _) = fixture("mismatch", None);
        // Lie about bytes_per_expert: 15 ≠ the tensor table's 16 B stride.
        let json = std::fs::read_to_string(&mpath)
            .unwrap()
            .replace("\"bytes_per_expert\": 16", "\"bytes_per_expert\": 15");
        std::fs::write(&mpath, json).unwrap();
        let err = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap_err();
        assert!(err.to_string().contains("tensor table says"), "{err}");
    }

    #[test]
    fn offset_past_shard_size_fails_open() {
        let (mpath, _, _) = fixture("overrun", None);
        // Second expert's row would extend past the registry-verified shard
        // size (§5.3): offsets [0, 8192] with 16 B rows in an 8192 B file.
        let json = std::fs::read_to_string(&mpath)
            .unwrap()
            .replace("\"offsets_bytes\": [0, 16]", "\"offsets_bytes\": [0, 8192]");
        std::fs::write(&mpath, json).unwrap();
        let err = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap_err();
        assert!(err.to_string().contains("exceeds shard size"), "{err}");
    }

    #[test]
    fn crc_mismatch_surfaces_as_invalid_data_read_error() {
        let (mpath, _, _) = fixture("badcrc", Some(false));
        let src = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap();
        assert!(src.crc_enabled());
        let mut buf = vec![0u8; 8192];
        let err = src
            .read_expert(0, ExpertKind::Gate, 0, &mut buf, 0)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
        // §5.3/§5.2: the CRC mismatch latches the sticky flag and drives the
        // aggregate state (single replica marked degraded → FatalIo wins
        // precedence, §11).
        assert!(src.checksum_degraded.load(Ordering::Relaxed));
        assert_eq!(
            src.last_health.load(Ordering::Relaxed),
            InstanceHealth::FatalIo as u8
        );
    }

    /// Truncates one replica's shard file below the covering region so its
    /// chunk read fails at EOF while the surviving replica still serves.
    fn truncate_replica(manifest: &std::path::Path, shard_file: &str) {
        let f = std::fs::OpenOptions::new()
            .write(true)
            .open(manifest.with_file_name(shard_file))
            .unwrap();
        f.set_len(1024).unwrap();
    }

    #[test]
    fn degraded_with_survivor_success_drives_degraded_replica() {
        // Failover success must still surface the health transition: the
        // failed chunk marks its replica Degraded mid-drain (§5.2) even
        // though the read completes via the survivor.
        let tag = "failover";
        let (mpath, _, _) = fixture_in(tag, [Some(true), Some(true)], 2);
        let src = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap();
        truncate_replica(&mpath, SHARD0);
        let mut buf = vec![0u8; STRIDE as usize];
        src.read_expert(0, ExpertKind::Gate, 0, &mut buf, 0)
            .unwrap();
        assert!(!src.checksum_degraded.load(Ordering::Relaxed));
        assert_eq!(
            src.last_health.load(Ordering::Relaxed),
            InstanceHealth::DegradedReplica as u8
        );
    }

    #[test]
    fn checksum_flag_is_sticky_across_later_non_crc_outcomes() {
        // §5.3: degradation persists until re-open. After a CRC failure on
        // shard 0, a later degraded-with-survivor success on shard 1 (CRC
        // verified there and passing) must NOT recompute a state below
        // DegradedChecksum — the sticky flag feeds every recomputation.
        let tag = "sticky";
        let (mpath, _, _) = fixture_in(tag, [Some(false), Some(true)], 2);
        let src = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap();
        let mut buf = vec![0u8; STRIDE as usize];
        let err = src
            .read_expert(0, ExpertKind::Gate, 0, &mut buf, 0)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData, "{err}");
        assert!(src.checksum_degraded.load(Ordering::Relaxed));
        assert_eq!(
            src.last_health.load(Ordering::Relaxed),
            InstanceHealth::DegradedChecksum as u8
        );
        // Non-CRC failover on shard 1 (no digest → no verification):
        // succeeds, marks one replica Degraded, state stays DegradedChecksum.
        truncate_replica(&mpath, SHARD1);
        src.read_expert(0, ExpertKind::Up, 0, &mut buf, 0).unwrap();
        assert!(src.checksum_degraded.load(Ordering::Relaxed));
        assert_eq!(
            src.last_health.load(Ordering::Relaxed),
            InstanceHealth::DegradedChecksum as u8
        );
    }

    #[test]
    fn read_expert_returns_io_error_when_all_replicas_unavailable() {
        let (mpath, _, _) = fixture("unavail", Some(true));
        let src = StoreExpertSource::open(&mpath, Arc::new(ChunkQueue::new(1, None))).unwrap();
        for s in src.registry().shards() {
            for r in &s.replicas {
                r.mark_degraded();
            }
        }
        let mut buf = vec![0u8; STRIDE as usize];
        let err = src
            .read_expert(0, ExpertKind::Gate, 0, &mut buf, 0)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::NotFound, "{err}");
        // Fully-dead shard → FatalIo surfaced on the failure path (§5.2).
        assert_eq!(
            src.last_health.load(Ordering::Relaxed),
            InstanceHealth::FatalIo as u8
        );
    }
}
