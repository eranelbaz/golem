// Golem policy-hook ABI + expert-metadata queries (Golem patch P1).
// ABI history:
//   v7  exclusive-residency eviction hook.
//   v8  eviction hook batched per (layer, compute).
//   v9  abandoned-D2H hook: a parked eviction whose plane copies were not all
//       issued by compute end is reported so the pool cancels the claim.
//   v10 per-model hook context; prefill-stream hooks (design section 7.6).
//   v11 the stream source may abort the compute (returns 1).
//   v12 a failed device-slab allocation fails the compute instead of aborting.
//   v13 ensure may fail a compute when the store cannot page the misses in.
//   v14 resident device bytes query.
//   v15 GOLEM_STREAM_SRC_STORAGE_LOST; device-cache stats gain H2D expert
//       copies; dedicated H2D copy stream (golem_set_async_h2d,
//       golem_take_h2d_timing).
//   v16 opt-in decode-only CPU expert math (design §1 O1):
//       golem_set_cpu_expert_math, golem_cpu_lease_fn,
//       golem_take_cpu_expert_stats, golem_sched_get_ctx.
//   v17 ensure takes a hits_ready callback: RAM-resident hits are reported
//       before the blocking source read so their H2D overlaps it; device-cache
//       stats gain early_h2d_units.
//   v18 VRAM victim ring for exclusive-residency D2H (golem_set_victim_ring,
//       golem_take_victim_ring_stats): eviction D2H leaves the refill path.
//   v19 golem_take_sync_gap_stats: per-step host time blocked in the MoE ids
//       readback sync and the gap from its return to the next split launch.
//   v20 device-side landed wait: golem_set_device_wait,
//       golem_device_wait_mode, golem_device_wait_ring, golem_device_wait_serve,
//       golem_device_wait_stats.
//   v21 golem_take_victim_ring_stats returns -1 when a setup failure disabled
//       the armed ring; golem_set_victim_ring refuses at load without a copy
//       stream backend.
//   v22 golem_device_cache_layer_resident: per-layer count of slab slots
//       with all three planes valid (lock-free, zeroed on reset).
//   v23 golem_set_gate_weights: per-layer routed gate weights beside the
//       routing hook (decode, host-sync ids readback only).
//   v24 golem_set_miss_policy / golem_miss_policy_stats / golem_gate_outputs_on:
//       research policy (golem_arm_miss_policy gates it per compute) that rewrites weak-gate VRAM misses' ids and weights
//       on 1-token host-sync decode before expert selection.
//   v25 EXL3 experts (MUL_MAT_HAD): golem_is_expert_matmul,
//       golem_sched_take_compute_error over golem_had_error_iface, and the
//       golem_inject_plane_fault test seam.
// Part of the vendored ggml include tree; the ABI is versioned -- a change
// updates the Rust bindings and both sides together.
// Hook STATE lives in a per-model `golem_ctx` (created by the engine, attached
// to llama_model / scheds); only process-global capability flags remain here.
#ifndef GOLEM_HOOKS_H
#define GOLEM_HOOKS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ggml-base is built with hidden visibility; libllama and the ctest TUs link
 * these across the shared-object boundary. */
#if defined(_WIN32) && !defined(__MINGW32__)
#    define GOLEM_API
#else
#    define GOLEM_API __attribute__((visibility("default")))
#endif

struct ggml_backend_sched;
struct ggml_backend_device;
struct ggml_backend;
struct ggml_tensor;
struct golem_ctx;
/* Opaque per-model hook context (state defined cpp-side in
 * ggml/src/golem-hook-context.hpp; shared by ggml-backend.cpp and the vendor
 * ctest TUs via include, never copied). */
typedef struct golem_ctx *golem_ctx_t;
/* Handle returned by golem_register_hooks; consumed by golem_unregister_hooks. */
typedef struct golem_hook_handle *golem_hook_handle_t;

/* Hook ABI revision: bump on any change to the hook signatures or to the
 * golem_* queries; the Rust bindings assert their header constant equals the
 * compiled library's golem_hooks_abi_version(). */
#define GOLEM_HOOKS_ABI_VERSION 25
GOLEM_API int golem_hooks_abi_version(void);

/* Hook: ensure the listed expert-plane misses are resident in the host expert
 * pool before the substrate reads them (blocks; called on the decode thread).
 * ONE call per (layer, step, split-segment): miss_kinds[i] (1=gate 2=up
 * 3=down) / miss_ids[i] describe the i-th miss across ALL planes of the
 * layer; fills out_ptrs[i] with the pool-side host pointer of that plane's
 * expert — the RAM pool is the source of the host→device copy, because the
 * loader's expert bytes may live in a read-only file mmap. The pool holds a
 * lease on each returned slot until the matching copy_done(payload) call, so
 * eviction cannot recycle a slot mid-DMA. `tensor` is the first expert input
 * of the layer that step (identity only for logging).
 * Returns 0 = out_ptrs filled; nonzero (ABI v13) = the misses could not be
 * paged in (every replica unreadable): C drains the split's issued copies
 * and the compute returns GGML_STATUS_FAILED -- llama_decode returns -3.
 *
 * ABI v17: `hits_ready` (may be NULL = no early issue, the v16 behaviour) is
 * called AT MOST ONCE per ensure, on the decode thread, after every miss is
 * claimed and BEFORE any blocking source read, as hits_ready(hits_ud, ptrs)
 * where `ptrs` is out_ptrs: ptrs[i] != NULL = resident hit, readable now (its
 * lease is already held); ptrs[i] == NULL = pending until ensure returns. C
 * reads hits ONLY through that argument and only queues async H2D copies of
 * them. The callback runs under the pool's claim lock: it must not re-enter
 * the pool or call any golem hook / golem_* entry point. Not called when the
 * claim fails; may already have run when ensure then returns nonzero. */
typedef void (*golem_hits_ready_fn)(void *ud, const void *const *out_ptrs);
typedef int32_t (*golem_ensure_host_resident_fn)(void *payload, const void *tensor,
                                                 const int32_t *miss_kinds,
                                                 const int32_t *miss_ids,
                                                 int32_t n_miss,
                                                 const void **out_ptrs,
                                                 golem_hits_ready_fn hits_ready,
                                                 void *hits_ud);

/* Hook (exclusive residency, design §6.3 O10): device-slab slots were
 * evicted; decide where their bytes go. ONE call per (layer, compute) with
 * the layer's whole eviction list. For expert i, fills out_ptrs[3i..3i+3]
 * (indexed kind-1: gate/up/down) with the pool-side host destinations of
 * that expert's three planes and sets keep[i] != 0 → the substrate issues
 * ONE D2H copy per plane for that expert; keep[i] == 0 drops the bytes
 * (pool copy already current, or the pool's eviction victim scores
 * higher); the substrate then simply invalidates the slot. The pool keeps
 * the returned slots gated until the matching copy_done, which runs only
 * after the substrate synchronized its backends, so the D2H has landed
 * before any pool reader is admitted. Called on the decode thread, once
 * per layer per compute.
 *
 * Stream/cost note: without the victim ring (golem_set_victim_ring) the
 * D2H copies run on the SPLIT BACKEND's stream — the same stream the H2D
 * refills of the stolen slots use — and are issued BEFORE those refills,
 * so stream order lands the eviction D2H first; cost ≈ 15.2 MB / 25 GB/s
 * ≈ 0.6 ms per evicted expert on the refill path. With the ring, each
 * plane is a D2D (slab → ring slot, ≈ 15.2 MB / ~800 GB/s ≈ 0.02 ms) on
 * the compute stream and the D2H runs on a dedicated D2H stream off the
 * refill path; an entry that finds the ring full falls back to the
 * same-stream D2H (never dropped). */
typedef void (*golem_evict_batch_fn)(void *payload, const void *tensor,
                                     const int32_t *experts, int32_t n_evicts,
                                     void *const *out_ptrs, int32_t *keep);

/* Hook (exclusive residency, ABI v9): a parked eviction D2H whose plane
 * copies were NOT all issued by compute end (the owning plane's drain was
 * skipped — node2 NULL, non-host/non-weights buffer, mode-0/1 plan — or the
 * eviction was parked from a segment later than an earlier plane's copy
 * phase). ONE call per (layer, compute) listing the affected experts; runs
 * after the scheduler synchronized its backends, so any issued copy has
 * landed and the destinations are safe to recycle. The pool must cancel the
 * claim: slot back to its free list, fill gate re-opened, key NOT marked
 * pool-resident (its VRAM bit was already cleared at eviction time, so it
 * is re-read from disk later). Never delivered for experts whose three
 * copies were all issued — those commit via the matching copy_done. */
typedef void (*golem_evict_abandon_fn)(void *payload, int32_t blk,
                                       const int32_t *experts, int32_t n_experts);

/* Hook: releases the host-pool leases taken by ensure_host_resident since
 * the previous copy_done. Called at the start of each scheduler compute,
 * after the scheduler has synchronized its backends, so the previous
 * compute's DMAs are complete and the slots are safe to recycle. */
typedef void (*golem_copy_done_fn)(void *payload);

/* Hook: merged per-step routing readback. Fired ONCE per changed ids tensor
 * per step with the DENSELY gathered ids (n_ids = ne0 × ne1; strides are not
 * passed). `blk` is the layer number (golem_tensor_blk of the expert tensor:
 * fused gate_up layouts have no separate gate tensor, and gate/up/down share
 * ids). Also replaces the per-expert notify_access fan-out: score decay,
 * access atomics and dirty-order marking happen inside this single call.
 * Layers whose experts are fully device-resident take no ids readback and
 * produce no routing call — documented coverage gap (those layers evict
 * nothing). */
typedef void (*golem_routing_fn)(void *payload, int32_t blk, const void *tensor,
                                 const int32_t *ids_dense, int64_t n_ids,
                                 int32_t n_experts);

/* Hook (ABI v23): the routed experts' gate weights of a decode layer, read
 * right after the routing hook fired for `blk`. `weights` holds `n` floats in
 * the order of the ids passed to the routing hook (the normalized gate when
 * the model normalizes, else the raw top-k gate). Fired only for 1-token
 * ubatches of host-resident layers on the host-sync ids path (never with a
 * device-wait serve), and only when the graph names the weights tensor. */
typedef void (*golem_gate_weights_fn)(void *payload, int32_t blk, int32_t kind, const float *weights, int32_t n);
/* kind: which tensor the weights are (0 normalized, 1 softmaxed, 2 raw). */

/* Hook (prefill stream, design section 7.6): host byte source for ONE streamed
 * plane (all n_ids experts of layer `blk`, plane `kind` 1=gate 2=up 3=down).
 * `ids` holds the experts whose ranges C will copy (routed-only set, or the
 * whole identity range when the routed share exceeds the configured
 * threshold); the hook fills out_ptrs[i] with a stable host pointer for
 * expert ids[i]: the RAM-pool plane when the unit is resident (a lease keyed
 * by `seq` is taken -- no score, no residency change), else a pinned staging
 * slot the reader thread has already filled (the call blocks on that fill;
 * the overlap comes from the routing readback enqueueing reads ahead of the
 * copy). Never pages misses into the pool: a streamed ubatch must not move
 * the decode hot set (section 7.6.4). `seq` is C's monotonic plane counter -- the
 * matching golem_stream_release(seq) releases the leases and staging slot.
 * NULL hook -> golem_set_prefill_stream aborts (streaming unavailable).
 * Returns GOLEM_STREAM_SRC_OK = out_ptrs filled; otherwise C waits for the
 * split's issued H2D and calls golem_stream_release(seq) for every seq
 * issued so far (this one included): GOLEM_STREAM_SRC_CANCEL (ABI v11,
 * request cancelled) -> GGML_STATUS_ABORTED, llama_decode returns 2;
 * GOLEM_STREAM_SRC_STORAGE_LOST (v15) or any other value ->
 * GGML_STATUS_FAILED, llama_decode returns -3. */
#define GOLEM_STREAM_SRC_OK 0
#define GOLEM_STREAM_SRC_CANCEL 1
#define GOLEM_STREAM_SRC_STORAGE_LOST 2
typedef int32_t (*golem_stream_source_fn)(void *payload, int32_t blk, int32_t kind,
                                       uint64_t seq, const int32_t *ids,
                                       int32_t n_ids, const void **out_ptrs);

/* Hook (prefill stream, design section 7.6): everything keyed by `seq` and every
 * smaller seq is released -- pool leases drop, staging slots recycle. C calls
 * it when a slab is about to be refilled (seq >= 2: sync of the slab's
 * recorded event first, so the H2D + compute reading those bytes completed)
 * and, for anything left, the engine releases the remainder at copy_done. */
typedef void (*golem_stream_release_fn)(void *payload, uint64_t seq);

/* Hook (P5, design 6.5): next-layer routing prediction. When
 * golem_set_predict enabled it, the model graph builds, from layer `src_blk`'s
 * FFN input, the top (n_expert_used + margin) experts layer `target_blk`'s
 * router would pick (target = src + 1 .. src + lookahead). The scheduler
 * reads them right after src_blk's routing readback (the device is already
 * synchronized there) and passes them here, decode ubatches (1 token) only.
 * Delivered only from source layers whose expert weights are host-resident
 * (the pooled path that runs the routing readback); the prediction nodes
 * must share the source layer's split or an earlier one (all-GPU layers).
 * Real routing is untouched (I1): predictions only steer staging. */
typedef void (*golem_predict_fn)(void *payload, int32_t src_blk, int32_t target_blk,
                                 const int32_t *ids, int32_t n_ids);

/* --- Context lifecycle. --- */

/* Create a per-model hook context. `n_layers` sizes the flat eviction-order
 * table (indexed blk × kind; aborts later if a blk >= n_layers reaches the
 * order path); `n_experts` sizes the per-(blk,kind) triple buffers and the
 * slab scratch. Order buffers and scratch are preallocated here: a decode
 * step performs no heap allocation on the ctx path. */
GOLEM_API golem_ctx_t golem_ctx_create(int32_t n_layers, int32_t n_experts);

/* Free a context. Aborts while a sched is attached (attach refcount != 0 —
 * the sched destructor or llama_golem_context_detach must run first) and
 * while hooks are still registered. */
GOLEM_API void golem_ctx_free(golem_ctx_t ctx);

/* Register the hooks on `ctx`. `payload` is passed back as the first
 * argument of every hook invocation. Not synchronized with a running step: call
 * before any scheduler compute starts and not concurrently with one (the
 * engine registers at pool enable, before the first decode). Passing NULL
 * for a hook restores upstream behavior for that concern (unset hooks ==
 * byte-identical to upstream). Returns a handle that must be unregistered
 * with golem_unregister_hooks before golem_ctx_free. */
GOLEM_API golem_hook_handle_t golem_register_hooks(golem_ctx_t ctx,
                                         golem_ensure_host_resident_fn ensure,
                                         golem_routing_fn routing,
                                         golem_copy_done_fn copy_done,
                                         golem_evict_batch_fn evict_batch,
                                         golem_evict_abandon_fn evict_abandon,
                                         golem_stream_source_fn stream_source,
                                         golem_stream_release_fn stream_release,
                                         void *payload);

/* ABI v23: installs (or, with NULL, removes) the gate-weights hook. Init-only,
 * before the first compute; the payload is the one given to
 * golem_register_hooks. */
GOLEM_API void golem_set_gate_weights(golem_ctx_t ctx, golem_gate_weights_fn gate_weights);

/* ABI v24 (research, decode only): on 1-token host-sync decode, an expert that
 * is not VRAM-resident and whose gate weight is below `threshold` is not
 * loaded. mode 0 off; 1 drop: its id is replaced by a kept id with weight 0
 * and the kept weights are renormalized to the original sum; 2 substitute: its
 * id is replaced by the VRAM-resident expert with the highest router
 * probability not already selected (weight kept). At least one expert always
 * stays. Set before the first graph build. */
GOLEM_API void golem_set_miss_policy(golem_ctx_t ctx, int32_t mode, float threshold);
/* Gates the policy per compute: it rewrites only while armed (the engine arms
 * pure-generation steps, never prefill chunks). */
GOLEM_API void golem_arm_miss_policy(golem_ctx_t ctx, int32_t on);
/* Layers rewritten, experts replaced, and layers skipped (a needed tensor not
 * computed by an earlier split, or no substitute available). */
GOLEM_API void golem_miss_policy_stats(golem_ctx_t ctx, uint64_t *layers, uint64_t *replaced, uint64_t *skipped);
/* 1 when graph builders must keep the gate tensors readable (a gate-weights
 * hook or a miss policy is set). */
GOLEM_API int32_t golem_gate_outputs_on(golem_ctx_t ctx);

/* Marks the ctx unhooked, then JOINS: waits until the ctx's in-flight step
 * count reaches 0, so no callback can touch the engine payload after this
 * returns. Aborts if called from inside a hook callback (deadlock by
 * construction — the join would wait for the calling step). */
GOLEM_API void golem_unregister_hooks(golem_hook_handle_t handle);

/* Monotonic per-ctx counter, bumped on every register: the engine tags
 * scratch/pool state with it to reject addresses recycled across sessions. */
GOLEM_API uint64_t golem_ctx_generation(golem_ctx_t ctx);

/* Process-global capability flag: number of hooked ctxs (> 0 = some model
 * has hooks). Consumed ONLY by golem_graphs_disabled(); per-sched decisions
 * (e.g. the cpy shrink) read the sched's OWN ctx, so a hookless sched under a
 * hooked process takes the upstream path verbatim. Documented deviation:
 * while ANY ctx is hooked, HIP graph capture is disabled process-wide. */
GOLEM_API int golem_any_ctx_hooked(void);

/* --- Eviction order (design §3.4). --- */

/* Read the current eviction order for the (blk, kind) of `tensor`: a
 * permutation of [0, n_experts) in evict-first order, or NULL before the
 * first push (callers fall back to identity order + a one-time warning).
 * Triple-buffered: the pointer stays valid for the duration of the step that
 * acquired it (the publisher skips a buffer instead of overwriting one a
 * reader of the current epoch may hold). Flat per-ctx table indexed
 * blk × kind — no hash lookup. C never frees it and never blocks. */
GOLEM_API const int32_t *golem_policy_order(golem_ctx_t ctx, const void *tensor,
                                  int32_t n_experts);

/* Publish a fresh eviction order for (blk, kind): copies `n` entries into a
 * free triple-buffer slot and swaps it in (release). Skips (returns 0)
 * without blocking when no buffer is free under the reader-epoch gate; the
 * publisher retries next step. `kind` is 1-based (1=gate 2=up 3=down).
 * Called off the decode thread — the only synchronized ctx entry point. */
GOLEM_API int golem_policy_order_push(golem_ctx_t ctx, int32_t blk, int32_t kind,
                            const int32_t *order, int32_t n);

/* Advance the order epoch (one per decode step): releases the triple-buffer
 * slot the previous step's readers hold. The scheduler calls this at graph
 * compute entry; exposed so tests (and embedders driving steps by hand) can
 * match publisher progress without running a step. */
GOLEM_API void golem_policy_order_epoch_advance(golem_ctx_t ctx);

/* --- Device expert cache budget + stats (per ctx, design §3.4). --- */

/* Expert-slot budget for the device cache, in EXPERTS: a count per layer
 * (one slot table shared by the layer's three expert tensors), never a byte
 * cap derived from one tensor's stride. Values above a tensor's expert count
 * clamp to it; <= 0 is "unset" and aborts when the slab path first engages
 * (device allocations are budget-bounded, never proportional to the expert
 * count). Set once by the engine at pool enable. */
GOLEM_API void golem_set_device_cache_experts(golem_ctx_t ctx, int32_t k);

/* P5: enable next-layer prediction nodes (lookahead layers ahead, top
 * n_expert_used + margin each) delivered to `predict` with the registered
 * payload. lookahead <= 0 or predict == NULL disables (no graph nodes).
 * Init-only: set before the first graph build, never changed afterwards
 * (built graphs keep the node set they were built with). */
GOLEM_API void golem_set_predict(golem_ctx_t ctx, int32_t lookahead, int32_t margin, golem_predict_fn predict);
/* Graph-build query: prediction lookahead (0 = off, also for a NULL ctx). */
GOLEM_API int32_t golem_predict_lookahead(golem_ctx_t ctx);
/* Graph-build query: prediction margin beyond n_expert_used. */
GOLEM_API int32_t golem_predict_margin(golem_ctx_t ctx);
/* Current budget (<= 0 = unset). */
GOLEM_API int32_t golem_device_cache_experts(golem_ctx_t ctx);
/* ABI v12: a device-slab allocation that fails (VRAM taken after load)
 * fails the compute with GGML_STATUS_ALLOC_FAILED (llama_decode -2) instead
 * of aborting; the engine resets the cache and lowers K. Count of such
 * failures since ctx creation (0 for a NULL ctx). */
GOLEM_API uint64_t golem_slab_alloc_failures(golem_ctx_t ctx);
#ifdef GOLEM_TEST_SUPPORT
/* Test seam (ABI v15; every seam is declared only under GOLEM_TEST_SUPPORT): the next n
 * slab (re)allocations fail as if out of VRAM. */
GOLEM_API void golem_inject_slab_alloc_failure(golem_ctx_t ctx, int32_t n);
/* Test seam (ABI v25): until cleared with GOLEM_PLANE_FAULT_NONE, every slab
 * step of the plane (blk; kind 1 gate, 2 up, 3 down) uploads slot K for its
 * first routed expert (BAD_SLOT) or finds no matmul to redirect (HIDDEN).
 * Returns how often the previous fault fired. Call between computes. */
#define GOLEM_PLANE_FAULT_NONE 0
#define GOLEM_PLANE_FAULT_BAD_SLOT 1
#define GOLEM_PLANE_FAULT_HIDDEN 2
GOLEM_API int32_t golem_inject_plane_fault(golem_ctx_t ctx, int32_t fault, int32_t blk, int32_t kind);
/* Test seam (ABI v21): the next victim-ring device allocation fails. */
GOLEM_API void golem_inject_victim_ring_alloc_failure(golem_ctx_t ctx);
/* Test seam (ABI v22): 1 when expert id of blk has an assigned device slab
 * slot with gate, up and down all valid, 0 otherwise; -1 for a NULL ctx or
 * blk/id out of range. Takes dc_mutex: call between computes. */
GOLEM_API int32_t golem_device_cache_slot_valid(golem_ctx_t ctx, int32_t blk, int32_t id);
#endif
/* ABI v14: device bytes currently allocated by the ctx — expert slabs plus
 * remapped-ids tensors (*slab_bytes) and prefill-stream slabs
 * (*stream_bytes). Slabs allocate lazily, so this is what is resident, not
 * the K + 1 reservation. Call between computes (stream slabs are mutated
 * outside dc_mutex). Zeros for a NULL ctx; either out pointer may be NULL. */
GOLEM_API void golem_device_cache_resident_bytes(golem_ctx_t ctx, uint64_t *slab_bytes, uint64_t *stream_bytes);
/* ABI v22: slots of blk's device slab table whose gate, up and down planes
 * are all valid, as of the last slab step (0 after golem_reset_device_cache).
 * One relaxed load, never takes dc_mutex; callable from any thread. -1 for a
 * NULL ctx or blk outside [0, n_layers given to golem_ctx_create). */
GOLEM_API int32_t golem_device_cache_layer_resident(golem_ctx_t ctx, int32_t blk);

/* Clear the ctx's device cache maps — the invalidation seam (also the
 * cold-start lever). Also frees the prefill-stream slabs. */
GOLEM_API void golem_reset_device_cache(golem_ctx_t ctx);

/* Prefill-stream configuration (design section 7.6, ABI v10). `on != 0` arms
 * streaming for subsequent computes; the device slabs (two, each
 * `n_experts x max_plane_stride` bytes) are allocated lazily on the first
 * streamed split's backend and freed by golem_reset_device_cache. When a
 * plane's routed share exceeds `routed_max` (0 < r <= 1) C hands the stream
 * source the whole identity id range instead of the routed set. Requires the
 * stream hooks to be registered (else aborts). Init/config-time call --
 * not concurrent with a compute. */
GOLEM_API void golem_set_prefill_stream(golem_ctx_t ctx, int32_t on, int32_t n_experts,
                              int32_t max_plane_stride, float routed_max);

/* Dedicated H2D copy stream (ABI v15). `on != 0` issues the pooled and
 * device-cache H2D on the split backend's copy stream, event-joined with the
 * compute stream (WAR/evict-before-refill wait before, RAW wait after) and
 * drained before every lease release. Returns 0, or -1 when refused
 * (GGML_CUDA_GRAPH_OPT=1 concurrent-stream mode owns the stream indices).
 * The backend must export "golem_copy_stream_iface" via
 * ggml_backend_reg_get_proc_address; a compute on a backend without it is a
 * documented FFI abort (the engine refuses async_h2d on a non-HIP substrate).
 * Config-time call. One device backend per ctx: a compute on a second device
 * backend is a documented FFI abort (the engine refuses multi-GPU async_h2d
 * up front). */
GOLEM_API int32_t golem_set_async_h2d(golem_ctx_t ctx, int32_t on);

/* Copy-stream H2D time (sum of per-split event pairs) and bytes since the
 * last call; resets both. Returns 1 when measured, 0 when async_h2d is off
 * or the per-step ring overflowed. Call between computes. */
GOLEM_API int32_t golem_take_h2d_timing(golem_ctx_t ctx, double *ms, uint64_t *bytes);

/* Host-sync timing of the hooked MoE ids readbacks since the last call
 * (design §11): `sync_ms` is host time blocked synchronizing the ids
 * backend -- mostly waiting on the prior compute to finish; `gap_ms` the
 * summed time from a readback's return to the next split launch (no compute
 * queued on the ids backend; the async_h2d copy stream may still run),
 * opened by the first readback before that launch; `gap_max_ms` its largest
 * single span; `n` the readbacks counted. Resets all four. Returns 1 when the
 * ctx is hooked, 0 otherwise or on a NULL output (outputs untouched). Call
 * between computes. */
GOLEM_API int32_t golem_take_sync_gap_stats(golem_ctx_t ctx, double *sync_ms, double *gap_ms,
                                            double *gap_max_ms, uint64_t *n);

/* --- Device-side landed wait (ABI v20). --- */

/* Single-token decode MoE layers stop synchronizing the host per layer: the
 * compute stream publishes the routed ids (and the layer's P5 predictions)
 * into a mapped request ring, then waits ON THE DEVICE for one landed word
 * per routed unit and plane before that plane's MUL_MAT_ID. A host
 * controller polls the ring and calls golem_device_wait_serve, which runs the
 * routing/predict hooks, the P2 slot step, ONE ensure call for the layer and
 * the H2D from the pool on the copy stream; each copied unit's landed word is
 * written ON THE COPY STREAM behind its copy, so it is never set before the
 * slab holds the bytes. Units already valid in the slab are landed by a host
 * store. The remapped ids are written to the mapped reply table and gathered
 * into the plane's remapped-ids tensor on the device after the wait.
 *
 * Modes: 0 off, 1 hipStreamWaitValue32 (hipDeviceAttributeCanUseStreamWaitValue
 * = 1), 2 wait kernel (spins on the landed words; the fallback). Prefill
 * ubatches, layers whose ids or predictions are not device tensors of the
 * split backend, and layers missing a plane take the host-sync path. */

/* `mode`: 0 off, 1 auto (stream wait when the device supports it, else the
 * wait kernel), 2 force the wait kernel. `dev` = the split backend's GPU
 * device (single-GPU): its registry supplies the device-wait iface and its
 * capability picks the mode (the caller resolves it: ggml-base does not link
 * the registry). `n_used` = routed experts per token,
 * `n_pred` = prediction ids per source layer (lookahead x (n_used + margin),
 * 0 = predictions off). Allocates the mapped ring (bounded by n_layers x
 * (n_used + n_pred + 6 n_used) words, never by the expert count). Returns 0,
 * or -1 when refused: NULL ctx or dev, already armed, async_h2d off, CPU expert math
 * armed, no routing/ensure hook, exclusive residency (evict_batch set), or a
 * backend without the device-wait iface. Config-time call. */
GOLEM_API int32_t golem_set_device_wait(golem_ctx_t ctx, struct ggml_backend_device *dev, int32_t mode,
                                          int32_t n_used, int32_t n_pred);
/* 0 off, 1 stream wait, 2 wait kernel (0 for a NULL ctx). */
GOLEM_API int32_t golem_device_wait_mode(golem_ctx_t ctx);
/* The request words: req_seq[blk] for blk in [0, *n_blk) is the compute
 * sequence of blk's newest published request (written by the device after
 * its ids); req_seq[*n_blk] is the active word, nonzero while a compute with
 * published requests is in flight. Valid until golem_ctx_free. Returns 1 when
 * armed, else 0 (outputs untouched). */
GOLEM_API int32_t golem_device_wait_ring(golem_ctx_t ctx, const uint32_t **req_seq, int32_t *n_blk);
/* Serves blk's request `seq` on the calling (controller) thread. Every unit
 * of the request is landed on return (or queued to land behind its copy),
 * including on failure: a failed page-in lands the words unchanged-bytes and
 * flags the compute, which then returns GGML_STATUS_FAILED (llama_decode -3,
 * ABI v13 semantics). The decode thread waits for every published request to
 * be served before it leaves the compute. Returns 0 served, 1 page-in failed,
 * -1 stale (seq not the blk's open request). */
GOLEM_API int32_t golem_device_wait_serve(golem_ctx_t ctx, int32_t blk, uint32_t seq);
/* Since ctx creation: layer requests served off the decode thread, and
 * decode computes whose layers all took the device-wait path (no MoE ids
 * readback). Zeros for a NULL ctx; either out pointer may be NULL. */
GOLEM_API void golem_device_wait_stats(golem_ctx_t ctx, uint64_t *served, uint64_t *computes);
#ifdef GOLEM_TEST_SUPPORT
/* Test seam (ABI v20): on GPU device `dev`, the compute stream waits (in
 * `mode` 1 or 2) for a mapped word to reach 7, then gathers it into a device
 * tensor; returns 0 when the stream stayed blocked until the host wrote the
 * word and the gather read 7, 1 when the order was violated, -1 when `dev` is
 * NULL, lacks the device-wait iface, or the mode is unsupported. */
GOLEM_API int32_t golem_device_wait_probe(struct ggml_backend_device *dev, int32_t mode);
#endif

/* VRAM victim ring (ABI v18, exclusive residency). `slots > 0` arms a ring of
 * `slots` device slots of 3 x max_plane_stride bytes (one buffer, allocated
 * lazily on the first eviction park, freed by golem_reset_device_cache):
 * each kept eviction plane is copied slab → ring on the compute stream and
 * ring → host on a dedicated D2H stream, so the stolen slab slot's refill no
 * longer queues behind the readback. A plane wider than max_plane_stride, a
 * backend other than the copy-stream one, or every slot still owned by a
 * parked entry falls back to the same-stream D2H; a backend without
 * "golem_copy_stream_iface" disables the ring until golem_reset_device_cache,
 * a failed device allocation disables it for the ctx's life (survives
 * reset, so no retry per reload; one warning each).
 * `slots <= 0` = off (the v17 behaviour). Returns 0, or -1 when refused:
 * NULL ctx, GGML_CUDA_GRAPH_OPT=1 (owns the stream indices), copy_done or
 * evict_batch not registered, ring already allocated, slots > 0 with
 * max_plane_stride <= 0, or (ABI v21) no backend exports
 * "golem_copy_stream_iface". Config-time call; one device backend per ctx. */
GOLEM_API int32_t golem_set_victim_ring(golem_ctx_t ctx, int32_t slots, int32_t max_plane_stride);

/* Victim-ring counters since the last call; resets them. ring_units = planes
 * copied through the ring, ring_full = parked entries that found every slot
 * reserved (same-stream fallback), d2h_ms = wall time of the D2H stream's
 * per-drain event pairs (includes its waits on the compute stream),
 * d2h_bytes = ring D2H bytes. d2h_ms is NaN when some drain went untimed
 * (per-step timing ring overflowed). Returns 1 when the ring is armed and
 * not disabled; -1 (ABI v21) when armed but disabled by a bind/allocation
 * failure, so the engine can refuse the silent same-stream fallback; 0 when
 * slots <= 0 or ctx or any out pointer is NULL. Outputs untouched unless 1.
 * Call between computes. */
GOLEM_API int32_t golem_take_victim_ring_stats(golem_ctx_t ctx, uint64_t *ring_units, uint64_t *ring_full,
                                               double *d2h_ms, uint64_t *d2h_bytes);

/* Hook (ABI v16, design §1 O1): among ids[0..n) of layer `blk`, count the
 * units RESIDENT in the host pool (no paging in, no scoring), and lease the
 * first ceil(frac * n_resident) of them in id order -- one lease per resident
 * unit taken, never one for a unit not taken. Writes the taken ids to
 * out_ids[i] and their three plane pointers to out_ptrs3[3i + k]
 * (k = kind - 1: gate, up, down); returns the count taken (0..n). The leases
 * are released at the next copy_done(payload), before its exclusive-residency
 * release, so the CPU reads the slots in place until the step's join. Decode
 * thread, once per (layer, step). */
typedef int32_t (*golem_cpu_lease_fn)(void *payload, int32_t blk, const int32_t *ids, int32_t n,
                                      float frac, int32_t *out_ids, const void **out_ptrs3);

/* Opt-in CPU expert math (ABI v16, design §1 O1). `on != 0` arms it: in
 * decode, a share `frac` in (0, 1] of a layer's resident slab misses is
 * computed on the CPU by an `n_threads` (>= 1) worker reading the leased
 * pool slots, and joined into ffn_moe_out through the graph's
 * golem_cpu_acc-<blk> input. Requires lease != NULL and the routing hook
 * registered. Init-only (before the first graph build). The CPU worker is
 * created lazily on the first eligible compute. Returns 0, or -1 when refused
 * (bad arguments, no routing hook, already armed); `on == 0` arms nothing
 * but still returns -1 for a NULL ctx, no routing hook or an armed ctx. */
GOLEM_API int32_t golem_set_cpu_expert_math(golem_ctx_t ctx, int32_t on, float frac, int32_t n_threads,
                                  golem_cpu_lease_fn lease);
/* Graph-build query: 1 when armed, 0 otherwise (0 for a NULL ctx). */
GOLEM_API int32_t golem_cpu_expert_math_on(golem_ctx_t ctx);
/* Since the last call: experts computed on the CPU, their plane bytes, worker
 * busy ms, decode-thread join wait ms, and ids remapped to the padding slot K
 * (summed over planes); resets all five. Returns 1 when armed, 0 otherwise
 * (outputs untouched). Call between computes. */
GOLEM_API int32_t golem_take_cpu_expert_stats(golem_ctx_t ctx, uint64_t *experts, uint64_t *bytes, double *ms,
                                    double *join_wait_ms, uint64_t *padded);

/* P4 counters. Opaque here (C++ side keeps the members atomic); each member
 * is a lock-free 8-byte counter read by Rust as u64. The pointer is stable
 * for the ctx's lifetime. */
struct golem_device_cache_stats;
GOLEM_API const struct golem_device_cache_stats *golem_get_device_cache_stats(golem_ctx_t ctx);

/* Placement stats stay PROCESS-GLOBAL by design: they count graph-build
 * placements per device across the process, are a windowed tripwire, and
 * outlive any ctx. */
struct golem_expert_placement_stats;
GOLEM_API const struct golem_expert_placement_stats *golem_get_expert_placement_stats(void);

/* I2 runtime proof (design §2.3): expert MUL_MAT_ID nodes counted at
 * scheduler graph split by the device type of their assigned backend
 * (on_gpu = any non-CPU device). Cumulative since process start, bumped once
 * per graph build (never per routed expert); a reused graph is not recounted,
 * so treat them as a tripwire over a window, not an inventory. Covers the
 * three split stems only (fused ffn_gate_up_exps is excluded, as in P2).
 * Opaque here; members are lock-free 8-byte counters read by Rust as u64, in
 * order on_gpu, on_cpu. */

/* Force GPU offload of ops on host-resident weights below the upstream
 * batch-32 threshold (design I2): MUL_MAT_ID's batch is ne[2] = tokens, 1
 * during decode, so without this experts compute on the CPU. Values ≤ 0
 * restore the env/default behavior. Read once at device init — call before
 * backend init. Deliberate process-global setter. */
GOLEM_API void golem_set_expert_offload_min_batch(int n);

/* --- Internal seams (not part of the stable engine-facing ABI). --- */

/* Attach/detach a ctx to a scheduler. set_ctx increments the ctx's attach
 * refcount; the sched destructor and detach decrement it. NULL ctx detaches.
 * libllama re-applies it after EVERY ggml_backend_sched_new. */
GOLEM_API void golem_sched_set_ctx(struct ggml_backend_sched *sched, golem_ctx_t ctx);
GOLEM_API void golem_sched_detach_ctx(struct ggml_backend_sched *sched);
/* The ctx attached to `sched` (ABI v16); NULL for a NULL or unattached sched. */
GOLEM_API golem_ctx_t golem_sched_get_ctx(struct ggml_backend_sched *sched);
/* Whether node multiplies routed experts: MUL_MAT_ID, or MUL_MAT_HAD with expert
 * ids. Both read the ids from src[2]. */
GOLEM_API int32_t golem_is_expert_matmul(const struct ggml_tensor *node);
/* golem_had_error_iface over every backend of `sched` (ABI v25): read and clear,
 * after a synchronize. */
GOLEM_API int32_t golem_sched_take_compute_error(struct ggml_backend_sched *sched);

/* libllama seam: store `ctx` on the model before llama_init_from_model;
 * llama_context stores it and re-applies golem_sched_set_ctx to every sched
 * it creates. detach clears a live context's sched attachment. Both
 * null-guarded. */
struct llama_model;
struct llama_context;
GOLEM_API void llama_golem_model_attach(struct llama_model *model, golem_ctx_t ctx);
GOLEM_API void llama_golem_context_detach(struct llama_context *ctx);

/* 0 when `t` is not an expert tensor; else expert count. */
GOLEM_API int32_t golem_tensor_expert_count(const void *tensor);
/* 0 when count is 0; else bytes per expert (one ne[0]×ne[1] plane stride, nb[2]). */
GOLEM_API int32_t golem_tensor_expert_stride_bytes(const void *tensor);

/* Invalid MUL_MAT_HAD ids, exported by the backend registry as
 * "golem_had_error_iface". A bad id is clamped, so the compute finishes with a
 * wrong result; `take` reads and clears the error of the finished computes of
 * `backend` (synchronize first). Bit 0: expert id, bit 1: slot. */
struct golem_had_error_iface {
    int32_t (*take)(struct ggml_backend *backend);
};

#ifdef __cplusplus
}
#endif
#endif /* GOLEM_HOOKS_H */
