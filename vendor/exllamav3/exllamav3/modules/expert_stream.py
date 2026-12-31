from __future__ import annotations
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
import itertools
import os
import re
import sys
import threading
import time
import weakref
import numpy as np
import torch
import torch.nn.functional as F
from .block_sparse_mlp_cpu import cpu_budget
from .linear import Linear
from .moe_batch_recon import RECON_FOLDED
from .quant import LinearEXL3
from .quant.exl3_lib.quantize import codebook_mul1_mult
from ..util.backend import ROCM
from ..util.device_copy import host_to_device
from ..util.memory import lock_host_tensors, prepare_host_lock
from ..util.pinned_arena import PinnedArena

"""
MoE experts streamed SSD -> pinned RAM -> VRAM, with all expert math on the GPU.

VRAM holds a fixed number of expert slots shared by every layer. The kernels see the slots as if they were
the layer's experts, so their pointer tables never change: only the selected expert ids are translated to
slot ids before each call.

Eviction needs no fence against compute: reading back a layer's selection waits for every earlier layer,
and the slots of the current layer are the most recently used ones.
"""

ALIGN = 4096
SCAN_EXPERTS = 64       # more distinct experts than this in one call is a prompt chunk, not decode
STAGING_SLOTS = 32
READERS = 16
RETRY_S = 60            # a copy that failed is tried last for this long
SUBKEYS = ("suh", "svh", "trellis")


class ExpertReadError(OSError):
    """A model file cannot be read any more"""


def get_expert_stream(module, device):
    config = module.config
    params = config.infer_params
    if not params.moe_stream_vram_gib or torch.device(device).type != "cuda":
        return None
    if params.moe_cpu_component != "text":                          # the budget is the main model's, not an MTP head's
        return None
    assert not any(cpu_budget(params)), "expert stream: cannot be combined with CPU expert offload or split"
    assert module.gated, "expert stream: gateless experts are not supported"
    assert module.latent_size is None, "expert stream: latent experts are not supported"
    assert module.hidden_size % 128 == 0 and module.intermediate_size % 128 == 0, \
        "expert stream: padded experts are not supported"
    stream = current_stream(config)
    if stream is None:
        stream = ExpertStream(
            module, device, int(params.moe_stream_vram_gib * 1024**3), int(params.moe_stream_ram_gib * 1024**3))
        config.expert_stream = weakref.ref(stream)                  # the layers own it
    assert stream.device == torch.device(device), "expert stream: all MoE layers must be on one GPU"
    assert stream.num_experts == module.num_experts, "expert stream: all MoE layers must have as many experts"
    return stream


def current_stream(config):
    ref = getattr(config, "expert_stream", None)
    return ref() if ref is not None else None


def reader_pool(copies: int):
    """The reader threads, which share one queue and take turns on the copies, so without ratios a free disk
    reads next. With ratios each read's copy is picked when it is queued, not by the thread that runs it"""
    turn, local = itertools.count(), threading.local()
    pool = ThreadPoolExecutor(
        READERS, thread_name_prefix = "expert-read",
        initializer = lambda: setattr(local, "copy", next(turn) % copies))
    return pool, local


def _close_files(fds: dict):
    for fd in fds.values():
        os.close(fd)


def guess(cfg, router_type: str, y: torch.Tensor, k: int) -> torch.Tensor:
    """The experts a layer will probably select for `y`. A wrong guess only costs reads"""
    logits = torch.matmul(y.to(cfg.gate_tensor.dtype), cfg.gate_tensor).float()
    scores = F.softplus(logits).sqrt() if router_type.startswith("sqrtsp") else logits.sigmoid()
    if cfg.e_score_correction_bias is not None:
        scores = scores + cfg.e_score_correction_bias
    return scores.topk(k, dim = -1).indices


class ExpertStream:

    def __init__(self, module, device, vram_bytes: int, ram_bytes: int):
        assert ROCM, "expert stream: slots keep the file's packing, which is under-aligned for CUDA kernels"
        assert RECON_FOLDED, "expert stream: EXL3_MOE_RECON_FOLDED=0 copies weights that change with the slots"
        self.device = torch.device(device)
        self.config = module.config
        self.stc = module.config.stc
        self.num_experts = module.num_experts
        self.layers = []
        self.where = []
        self.saved = []                                             # what add_layer replaced, per layer
        self.num_loaded = 0
        self.fds = {}
        self.copy_of = {}                                           # path -> its copy's index, for read_bytes
        self.replicas = module.config.infer_params.moe_stream_replicas
        self.copies = max(map(len, self.replicas.values()), default = 1)
        self.lost = {}                                              # copy that failed -> when it is next tried
        self.ratios = list(module.config.infer_params.moe_stream_ratios)
        self.assigned = [0] * len(self.ratios)
        self.read_bytes = [0] * len(self.ratios)
        self.ram_read = []
        self.close_files = weakref.finalize(self, _close_files, self.fds)
        self.predict = os.environ.get("EXL3_MOE_STREAM_PREDICT", "1") != "0"

        self.spans, self.layouts, self.slots = [], [], {}
        self.span = self._largest_span(self._keys(module, 0))
        self.stride = (self.span + 255) // 256 * 256
        self.num_slots = vram_bytes // self.stride
        assert self.num_slots >= self.num_experts, "expert stream: VRAM budget below one layer of experts"
        self.vram = torch.empty(self.num_slots * self.stride, dtype = torch.uint8, device = self.device)

        self.ram_stride = (self.span + 2 * ALIGN - 1) // ALIGN * ALIGN
        self.num_ram = ram_bytes // self.ram_stride
        assert self.num_ram >= STAGING_SLOTS + SCAN_EXPERTS, "expert stream: RAM budget too small for one decode call"
        prepare_host_lock(self.num_ram * self.ram_stride, "MoE expert pool")
        self.arena = PinnedArena(self.num_ram * self.ram_stride, "MoE expert pool", required = True)
        ram, ram_map = self.arena.tensor, self.arena.map
        assert ram is not None and ram_map is not None, "expert stream: empty RAM budget"
        lock_host_tensors([ram], "MoE expert pool")                 # until arena.close() unmaps it
        self.ram = ram
        self.ram_view = memoryview(ram_map)

        self.copy_stream = torch.cuda.Stream(self.device)
        self.readers, self.local = reader_pool(self.copies)
        self._reset()
        self.reset_stats()


    def _reset(self):
        """Forget everything resident, once no read or copy is running"""
        self.readers.shutdown()
        self.count_reads()
        self.copy_stream.synchronize()
        self.readers, self.local = reader_pool(self.copies)
        self.slot_of = OrderedDict()                                # expert -> VRAM slot, least recent first
        self.free_slots = list(range(self.num_slots))
        self.slot_event = [None] * self.num_slots
        self.ram_of = OrderedDict()                                 # expert -> RAM slot, least recent first
        self.free_ram = list(range(STAGING_SLOTS, self.num_ram))
        self.staging = deque(range(STAGING_SLOTS))
        self.ram_event = [None] * self.num_ram
        self.ram_read = [None] * self.num_ram                       # read into the slot, until _finish_read or slot reuse
        self.predicted = None
        self.dirty = False                                          # set while slots change hands


    def reset_stats(self):
        self.stats = dict(calls = 0, needed = 0, vram_hits = 0, ram_hits = 0, disk_reads = 0, copies = 0,
                          predicted = 0, predicted_used = 0, ids_s = 0.0, load_s = 0.0, prefetch_s = 0.0)


    @staticmethod
    def _keys(module, idx: int):
        return module.gates[idx].key, module.ups[idx].key, module.downs[idx].key


    def _largest_span(self, keys) -> int:
        """Over the loaded model's layers only: a draft head's experts are never streamed"""
        spans = []
        for i in range(self.config.num_hidden_layers):
            layer = [re.sub(r"\blayers\.\d+\.", f"layers.{i}.", key) for key in keys]
            if self.stc.has_tensor(f"{layer[0]}.trellis"):
                spans.append(self._locate(layer)[2])
        return max(spans)


    def _locate(self, keys):
        """File, offset and size of one expert, and where each of its tensors lies inside that span"""
        parts = []
        for name, key in zip(("gate", "up", "down"), keys):
            assert self.stc.has_tensor(f"{key}.mul1"), f"expert stream: {key} does not use the mul1 codebook"
            assert not self.stc.has_tensor(f"{key}.bias"), f"expert stream: {key} has a bias"
            for sub in SUBKEYS:
                full = f"{key}.{sub}"
                stc = self.stc.find_stc(full)
                filename = stc.tensor_file_map[full]
                header = stc.file_headers[filename]
                beg, end = header[full]["data_offsets"]
                parts.append((filename, header["_header_offset"] + beg, end - beg, name, sub, tuple(header[full]["shape"])))
        filename = parts[0][0]
        start = min(p[1] for p in parts)
        span = max(p[1] + p[2] for p in parts) - start
        assert all(p[0] == filename for p in parts), f"expert stream: {keys[0]} is split across files"
        return filename, start, span, tuple((p[3], p[4], p[1] - start, p[2], p[5]) for p in parts)


    def _slot_linears(self, module, layout):
        mul1 = self.stc.get_codebook_marker(module.ups[0].key + ".mul1", codebook_mul1_mult)
        experts = {"gate": module.gates[0], "up": module.ups[0], "down": module.downs[0]}
        out = {name: [] for name in experts}
        for slot in range(self.num_slots):
            tensors = {}
            for name, sub, offset, nbytes, shape in layout:
                beg = slot * self.stride + offset
                dtype = torch.int16 if sub == "trellis" else torch.half
                tensors[name, sub] = self.vram[beg : beg + nbytes].view(dtype).view(shape)
            for name, expert in experts.items():
                key = f"expert_slot.{slot}.{name}"
                n_in, n_out, out_dtype = expert.in_features, expert.out_features, expert.out_dtype
                linear = Linear(module.config, key, n_in, n_out, out_dtype = out_dtype)
                linear.device = self.device
                linear.quant_type = "exl3"
                linear.inner = LinearEXL3(
                    module.config, n_in, n_out, mul1 = mul1, out_dtype = out_dtype, key = key,
                    **{s: tensors[name, s] for s in SUBKEYS})
                out[name].append(linear)
        return out["gate"], out["up"], out["down"]


    def add_layer(self, module) -> int:
        """Register a layer and swap its experts for the shared slots, before anything of it is loaded"""
        try:
            return self._add_layer(module)
        except BaseException:
            if not self.num_loaded:                                 # no layer whose unload would release it
                self._release()
            raise


    def _add_layer(self, module) -> int:
        if module in self.layers:
            layer = self.layers.index(module)
        else:
            where, shape, orders = [], None, {}
            for idx in range(self.num_experts):
                filename, start, span, layout = self._locate(self._keys(module, idx))
                shape = shape or (span, layout)
                assert (span, layout) == shape, f"{module.key}: expert {idx} differs in layout"
                name = os.path.basename(filename)
                assert not self.replicas or name in self.replicas, f"expert stream: the manifest does not list {name}"
                paths = tuple(os.path.join(d, name) for d in self.replicas.get(name, ())) or (filename,)
                for i, path in enumerate(paths):
                    self.copy_of[path] = i
                    if path not in self.fds:
                        self.fds[path] = os.open(path, os.O_RDONLY | os.O_DIRECT)
                if paths not in orders:
                    handles = tuple((self.fds[path], path) for path in paths)
                    orders[paths] = tuple(handles[i:] + handles[:i] for i in range(len(handles)))
                where.append((orders[paths], start))
            assert span <= self.span, f"{module.key}: experts larger than the slots"
            if layout not in self.slots:
                self.slots[layout] = self._slot_linears(module, layout)
            layer = len(self.layers)
            self.layers.append(module)
            self.where.append(where)
            self.spans.append(span)
            self.layouts.append(layout)
            self.saved.append((module.gates, module.ups, module.downs, module.modules,
                               module.num_local_experts, module.routing_first, module.routing_last))
        experts = {id(m) for m in module.gates + module.ups + module.downs}
        module.modules = [m for m in module.modules if id(m) not in experts]
        module.gates, module.ups, module.downs = self.slots[self.layouts[layer]]
        module.num_local_experts = self.num_slots
        module.routing_first, module.routing_last = 0, self.num_experts     # no offset, no range mask
        self.num_loaded += 1
        return layer


    def remove_layer(self, layer: int):
        """Undo add_layer. The last loaded layer to go releases the slots, the RAM pool and the files"""
        module = self.layers[layer]
        (module.gates, module.ups, module.downs, module.modules,
         module.num_local_experts, module.routing_first, module.routing_last) = self.saved[layer]
        self.num_loaded -= 1
        if not self.num_loaded:
            self._release()


    def _release(self):
        self.config.expert_stream = None
        self.readers.shutdown()
        self.close_files()
        del self.ram
        self.ram_view.release()
        self.arena.close()                                          # waits for queued copies and compute
        self.slots.clear()
        del self.vram


    def _locate_id(self, gid: int):
        return self.where[gid // self.num_experts][gid % self.num_experts]


    def _pick(self, gid: int):
        """The copy furthest behind its share of bytes, or None without ratios"""
        if not self.ratios:
            return None
        span = self.spans[gid // self.num_experts]
        copy = min(range(len(self.ratios)), key = lambda i: ((self.assigned[i] + span) / self.ratios[i], i))
        self.assigned[copy] += span
        return copy


    def _read(self, gid: int, ram_slot: int, copy: int | None = None):
        """Returns, with ratios, the copy that served the expert and its bytes, for `_count`.

        `copy` first (picked by ratio), or without ratios this thread's copy, then the others in rotation.
        Each gets a second try: a passing error would otherwise count as a lost disk. A copy that fails both
        while another reads the expert is tried last for RETRY_S, then tried as before. It is logged the first
        time only"""
        orders, start = self._locate_id(gid)
        order = orders[(getattr(self.local, "copy", 0) if copy is None else copy) % len(orders)]
        if self.lost:
            now = time.monotonic()
            order = sorted(order, key = lambda copy: self.lost.get(copy[1], 0) > now)
        failed = ()
        for fd, path in order:
            for _ in range(2):
                try:
                    self._read_once(gid, ram_slot, fd, start)
                except OSError as e:
                    error = e
                    continue
                if self.lost:
                    self.lost.pop(path, None)
                for bad, why in failed:
                    new = bad not in self.lost
                    self.lost[bad] = time.monotonic() + RETRY_S
                    if new:
                        with contextlib.suppress(OSError, ValueError):
                            print(f"expert stream: cannot read {bad}: {why}", file = sys.stderr, flush = True)
                return (self.copy_of[path], self.spans[gid // self.num_experts]) if self.ratios else None
            failed += ((path, error),)
        raise ExpertReadError(f"expert {gid}: " + "; ".join(f"{path}: {why}" for path, why in failed)) from error


    def _read_once(self, gid: int, ram_slot: int, fd: int, start: int):
        head = start % ALIGN
        base = ram_slot * self.ram_stride
        want, got = head + self.spans[gid // self.num_experts], 0
        size = (want + ALIGN - 1) // ALIGN * ALIGN
        while got < want:
            n = os.preadv(fd, [self.ram_view[base + got : base + size]], start - head + got)
            if n <= 0 or (n % ALIGN and got + n < want):
                raise IOError("short read")
            got += n


    def _start_read(self, gid: int, scan: bool) -> int:
        """Read an expert into the pool. Prompt chunks touch every expert once, so once the pool is full
        they go through staging instead of flushing it"""
        staged = scan and not self.free_ram
        if staged:
            ram_slot = self.staging[0]
            self.staging.rotate(-1)
        else:
            ram_slot = self.free_ram.pop() if self.free_ram else self.ram_of.popitem(last = False)[1]
        # An abandoned read or a queued copy may still be using the slot. Whether that read failed no longer matters
        if self.ram_read[ram_slot] is not None:
            self._count(self.ram_read[ram_slot])
        if self.ram_event[ram_slot] is not None:
            self.ram_event[ram_slot].synchronize()
            self.ram_event[ram_slot] = None
        self.ram_read[ram_slot] = self.readers.submit(self._read, gid, ram_slot, self._pick(gid))
        if not staged:
            self.ram_of[gid] = ram_slot
        self.stats["disk_reads"] += 1
        return ram_slot


    def _count(self, read):
        """Add a read's bytes to `read_bytes`, waiting for it. Called once per read, by the thread that drops it,
        so reader threads never contend on the count"""
        if read.exception() is None and read.result() is not None:
            copy, span = read.result()
            self.read_bytes[copy] += span


    def count_reads(self):
        """Count the finished reads nothing has waited for (guesses not used yet)"""
        for slot, read in enumerate(self.ram_read):
            if read is not None and read.done() and read.exception() is None:
                self._count(read)
                self.ram_read[slot] = None


    def _is_reading(self, gid: int) -> bool:
        read = self.ram_read[self.ram_of[gid]]
        return read is not None and not read.done()


    def _finish_read(self, gid: int, ram_slot: int):
        """Wait for the read into a slot and return its error. A failed expert leaves the pool, so that its
        next use reads it again"""
        read = self.ram_read[ram_slot]
        if read is None:
            return None
        self._count(read)
        error = read.exception()
        if error is not None and self.ram_of.get(gid) == ram_slot:
            del self.ram_of[gid]
            self.free_ram.append(ram_slot)
        self.ram_read[ram_slot] = None
        return error


    def _copy(self, gid: int, ram_slot: int):
        error = self._finish_read(gid, ram_slot)
        if error is not None:
            raise error
        slot = self.free_slots.pop() if self.free_slots else self.slot_of.popitem(last = False)[1]
        src = ram_slot * self.ram_stride + self._locate_id(gid)[1] % ALIGN
        dst = slot * self.stride
        span = self.spans[gid // self.num_experts]
        self.vram[dst : dst + span].copy_(self.ram[src : src + span], non_blocking = True)
        event = self.copy_stream.record_event()
        self.slot_event[slot] = event
        self.ram_event[ram_slot] = event
        self.slot_of[gid] = slot
        self.stats["copies"] += 1


    def _bring_in(self, gids: list[int]):
        """Make experts resident in VRAM (copies queued, not waited for)"""
        scan = len(gids) > SCAN_EXPERTS
        misses = []
        for g in gids:
            if g in self.slot_of:
                self.slot_of.move_to_end(g)
            else:
                misses.append(g)
            if g in self.ram_of and not scan:
                self.ram_of.move_to_end(g)
        in_ram = [g for g in misses if g in self.ram_of]
        waiting = [g for g in in_ram if self._is_reading(g)]
        ready = [g for g in in_ram if g not in waiting]
        absent = [g for g in misses if g not in self.ram_of]
        pending = deque()
        hits = len(ready)
        with torch.cuda.stream(self.copy_stream):
            if not scan:
                pending.extend((g, self._start_read(g, scan)) for g in absent)
                absent = []
            for g in ready + waiting:
                if self._finish_read(g, self.ram_of[g]) is not None:
                    self._start_read(g, scan)                       # a failed guess, into the slot it just freed
                    hits -= g in ready
                self._copy(g, self.ram_of[g])
            for g in absent:
                if len(pending) == STAGING_SLOTS:
                    self._copy(*pending.popleft())
                pending.append((g, self._start_read(g, scan)))
            while pending:
                self._copy(*pending.popleft())
        return len(misses), hits


    def resolve(self, layer: int, selected: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Expert ids -> slot ids, with every selected expert resident by the time compute gets there"""
        st = self.stats
        t0 = time.perf_counter()
        num_ids = selected.numel()
        flat = selected.reshape(-1)
        cfg = None
        if self.predict and y.shape[0] == 1 and layer + 1 < len(self.layers):
            cfg = self.layers[layer + 1].routing_cfg                # None if that layer is unloaded
        predict = cfg is not None
        if cfg is not None:
            router = self.layers[layer + 1].router_type
            flat = torch.cat((flat, guess(cfg, router, y, num_ids).reshape(-1)))
        ids = flat.cpu().numpy()
        t1 = time.perf_counter()
        if self.dirty:                                              # an earlier call was interrupted
            self._reset()

        used = np.unique(ids[:num_ids])
        base = layer * self.num_experts
        gids = [base + e for e in used.tolist()]
        if self.predicted is not None:
            st["predicted"] += len(self.predicted)
            st["predicted_used"] += len(self.predicted.intersection(gids))
        self.predicted = {base + self.num_experts + e for e in ids[num_ids:].tolist()} if predict else None

        self.dirty = True
        try:
            misses, ram_hits = self._bring_in(gids)
        except OSError:                                             # a failed read leaves the slots consistent
            self.dirty = False
            raise
        self.dirty = False
        table = np.zeros(self.num_experts, dtype = np.int64)
        slots = [self.slot_of[g] for g in gids]
        table[used] = slots
        stream = torch.cuda.current_stream(self.device)
        for event in {id(e): e for e in (self.slot_event[s] for s in slots)}.values():
            stream.wait_event(event)
        out = host_to_device(torch.from_numpy(table[ids[:num_ids]]), self.device).view(selected.shape)

        st["calls"] += 1
        st["needed"] += len(gids)
        st["vram_hits"] += len(gids) - misses
        st["ram_hits"] += ram_hits
        st["ids_s"] += t1 - t0
        st["load_s"] += time.perf_counter() - t1
        return out


    def prefetch(self):
        """Start moving the experts predicted for the next layer while this one computes"""
        if not self.predicted:
            return
        t0 = time.perf_counter()
        self.dirty = True
        in_ram, absent = [], []
        for g in self.predicted:
            if g in self.slot_of:
                self.slot_of.move_to_end(g)
            elif g not in self.ram_of:
                absent.append(g)
            else:
                self.ram_of.move_to_end(g)                          # not evicted by the reads started below
                if not self._is_reading(g) and self._finish_read(g, self.ram_of[g]) is None:
                    in_ram.append(g)
        for g in absent:
            self._start_read(g, False)
        if in_ram:
            self._bring_in(in_ram)
        self.dirty = False
        self.stats["prefetch_s"] += time.perf_counter() - t0
