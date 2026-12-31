"""The expert stream's reads, evictions and failures, on CPU memory and a real file"""
import contextlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from exllamav3.loader.safetensors import SafetensorsCollection
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.modules.expert_stream import ALIGN, STAGING_SLOTS, ExpertReadError, ExpertStream, guess
from exllamav3.modules.quant.exl3_lib.quantize import codebook_mul1_mult

pytestmark = pytest.mark.nogpu

EXPERTS = 8
SPAN = 5000         # neither a page nor a slot, so that most experts start inside a page


@pytest.fixture
def stream(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "stream", lambda _: contextlib.nullcontext())
    path = tmp_path / "experts"
    path.write_bytes(b"".join(bytes([gid + 1]) * SPAN for gid in range(EXPERTS)))
    es = ExpertStream.__new__(ExpertStream)
    es.num_experts, es.num_slots, es.num_ram = EXPERTS, 3, STAGING_SLOTS + 4
    es.span, es.spans, es.stride = SPAN, [SPAN], (SPAN + 255) // 256 * 256
    es.ram_stride = (SPAN + 2 * ALIGN - 1) // ALIGN * ALIGN
    pool = bytearray(es.num_ram * es.ram_stride)
    es.ram, es.ram_view = torch.frombuffer(pool, dtype = torch.uint8), memoryview(pool)
    es.vram = torch.zeros(es.num_slots * es.stride, dtype = torch.uint8)
    event = SimpleNamespace(synchronize = lambda: None)
    es.copy_stream = SimpleNamespace(synchronize = lambda: None, record_event = lambda: event)
    es.readers = ThreadPoolExecutor(1)
    fd = os.open(path, os.O_RDONLY)
    es.fds, es.copies, es.lost, es.local, es.ratios, es.ram_read = {str(path): fd}, 1, {}, threading.local(), [], []
    es.where = [[((((fd, str(path)),),), gid * SPAN) for gid in range(EXPERTS)]]
    es._reset()
    es.reset_stats()
    yield es
    es.readers.shutdown()
    os.close(fd)


def held(es, gid):
    """The distinct bytes in the expert's VRAM slot"""
    start = es.slot_of[gid] * es.stride
    return es.vram[start : start + SPAN].unique().tolist()


def fail(es, times):
    """The next `times` reads fail"""
    real, left = es._read_once, [times]

    def read(*a):
        if left[0]:
            left[0] -= 1
            raise OSError(5, "Input/output error")
        real(*a)

    es._read_once = read


def test_experts_keep_their_bytes_through_evictions_at_both_levels(stream):
    for gid in [*range(EXPERTS), 0, 7, 1, 7]:
        stream._bring_in([gid])
        assert held(stream, gid) == [gid + 1]
    assert list(stream.slot_of) == [0, 1, 7]
    assert len(stream.ram_of) == 4


def test_one_failed_read_is_tried_again_and_two_are_an_error(stream):
    fail(stream, 1)
    stream._bring_in([2])
    assert held(stream, 2) == [3]
    fail(stream, 2)
    with pytest.raises(ExpertReadError, match = "expert 4: .*Input/output error"):
        stream._bring_in([4])
    stream._bring_in([4])
    assert held(stream, 4) == [5]


def test_a_failed_guess_is_read_again_when_the_expert_is_needed(stream):
    fail(stream, 2)
    stream.predicted = {5}
    stream.prefetch()
    assert isinstance(stream.ram_read[stream.ram_of[5]].exception(), ExpertReadError)
    stream._bring_in([5])
    assert held(stream, 5) == [6]


def test_a_guess_that_fails_while_the_expert_is_needed_is_read_again(stream):
    fail(stream, 2)
    read, finish, needed = stream._read_once, stream._finish_read, threading.Event()
    stream._read_once = lambda *a: needed.wait(10) and read(*a)
    stream._finish_read = lambda *a: (needed.set(), finish(*a))[1]
    stream.predicted = {5}
    stream.prefetch()
    stream._bring_in([5])
    assert held(stream, 5) == [6]


def test_a_guess_that_failed_is_no_ram_hit(stream):
    fail(stream, 2)
    stream.predicted = {5}
    stream.prefetch()
    stream.ram_read[stream.ram_of[5]].exception()
    assert stream._bring_in([5]) == (1, 0)
    assert held(stream, 5) == [6]


def test_a_smaller_expert_is_read_and_copied_at_its_own_size(stream):
    stream.spans = [SPAN - 1000]
    stream.vram.fill_(0xee)
    stream._bring_in([2])
    start = stream.slot_of[2] * stream.stride
    assert stream.vram[start : start + SPAN - 1000].unique().tolist() == [3]
    assert stream.vram[start + SPAN - 1000 : start + SPAN].unique().tolist() == [0xee]


def test_slots_are_sized_for_the_largest_expert_of_the_loaded_model(tmp_path):
    tensors = {}
    for layer, size in (("layers.0", 100), ("layers.1", 300), ("layers.2", 900)):         # the last is a draft head
        for part in ("w1", "w2", "w3"):
            key = f"{layer}.ffn.experts.0.{part}"
            tensors[f"{key}.mul1"] = torch.zeros((), dtype = torch.int32)
            for sub in ("suh", "svh", "trellis"):
                tensors[f"{key}.{sub}"] = torch.zeros(size, dtype = torch.int16)
    save_file(tensors, tmp_path / "model.safetensors")
    es = ExpertStream.__new__(ExpertStream)
    es.stc, es.config = SafetensorsCollection(str(tmp_path)), SimpleNamespace(num_hidden_layers = 2)
    keys = [f"layers.0.ffn.experts.0.{part}" for part in ("w1", "w2", "w3")]
    assert 3 * 3 * 600 <= es._largest_span(keys) < 3 * 3 * 1800


def test_each_layout_gets_its_own_linears_over_the_same_slots(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "O_DIRECT", 0)          # tmp_path may not support it
    layers = []
    for layer, k in enumerate((16, 32, 16)):
        tensors, experts = {}, {}
        for name, part in (("gates", "w1"), ("ups", "w3"), ("downs", "w2")):
            key = f"layers.{layer}.ffn.experts.0.{part}"
            tensors[f"{key}.mul1"] = torch.tensor(codebook_mul1_mult - (1 << 32), dtype = torch.int32)
            tensors[f"{key}.suh"] = torch.rand(128).half()
            tensors[f"{key}.svh"] = torch.rand(128).half()
            tensors[f"{key}.trellis"] = torch.randint(-30000, 30000, (8, 8, k), dtype = torch.int16)
            experts[name] = [SimpleNamespace(key = key, in_features = 128, out_features = 128, out_dtype = torch.half)]
        save_file(tensors, tmp_path / f"model-{layer}.safetensors")
        layers.append(SimpleNamespace(key = f"layers.{layer}.ffn", config = None, modules = [], num_local_experts = 1,
                                      routing_first = 0, routing_last = 1, **experts))
    es = ExpertStream.__new__(ExpertStream)
    es.stc, es.config = SafetensorsCollection(str(tmp_path)), SimpleNamespace(num_hidden_layers = 3)
    es.device, es.num_experts, es.num_slots, es.num_loaded = torch.device("cpu"), 1, 2, 0
    es.layers, es.where, es.saved, es.spans, es.layouts, es.slots, es.fds = [], [], [], [], [], {}, {}
    es.replicas, es.copy_of = {}, {}
    es.span = es._largest_span(es._keys(layers[0], 0))
    es.stride = (es.span + 255) // 256 * 256
    es.vram = torch.zeros(es.num_slots * es.stride, dtype = torch.uint8)
    for module in layers:
        es.add_layer(module)
    small, large, again = layers
    assert small.gates is again.gates and small.gates is not large.gates
    assert es.spans[0] < es.spans[1] == es.span
    for module, k in ((small, 16), (large, 32)):
        for slot in range(es.num_slots):
            trellis = module.gates[slot].inner.trellis
            start = trellis.data_ptr() - es.vram.data_ptr()
            assert trellis.shape == (8, 8, k)
            assert slot * es.stride <= start < start + trellis.numel() * 2 <= (slot + 1) * es.stride
    for layer, module in enumerate(layers):         # every tensor lands where its own `Linear` reads it
        keys = [f"layers.{layer}.ffn.experts.0.{part}" for part in ("w1", "w3", "w2")]
        filename, offset, span = es._locate(keys)[:3]
        with open(filename, "rb") as f:
            f.seek(offset)
            es.vram[: span] = torch.frombuffer(bytearray(f.read(span)), dtype = torch.uint8)
        with safe_open(filename, framework = "pt") as source:
            for key, linears in zip(keys, es.slots[es.layouts[layer]]):
                for sub in ("suh", "svh", "trellis"):
                    assert torch.equal(getattr(linears[0].inner, sub), source.get_tensor(f"{key}.{sub}")), f"{key}.{sub}"
    for fd in es.fds.values():
        os.close(fd)


def test_one_layer_of_slots_serves_consecutive_layers(stream):
    stream.num_experts, stream.num_slots, stream.spans = 4, 4, [SPAN, SPAN]
    stream.vram = torch.zeros(4 * stream.stride, dtype = torch.uint8)
    stream.where = [stream.where[0][:4], stream.where[0][4:]]
    stream.num_ram = STAGING_SLOTS + EXPERTS
    pool = bytearray(stream.num_ram * stream.ram_stride)
    stream.ram, stream.ram_view = torch.frombuffer(pool, dtype = torch.uint8), memoryview(pool)
    stream._reset()
    for layer in (0, 1, 0, 1):
        gids = list(range(4 * layer, 4 * layer + 4))
        stream._bring_in(gids)
        assert sorted(stream.slot_of[g] for g in gids) == [0, 1, 2, 3]
        assert [held(stream, g) for g in gids] == [[g + 1] for g in gids]
    stream._bring_in([0, 1])
    stream.predicted = {4, 5}
    stream.prefetch()
    assert {4, 5} <= stream.slot_of.keys()
    assert [held(stream, g) for g in (0, 1)] == [[1], [2]]        # prefetch leaves the slots in use alone
    stream._bring_in([4, 5])
    assert [held(stream, g) for g in (4, 5)] == [[5], [6]]


def test_the_next_layer_is_guessed_with_its_routers_activation():
    cfg = SimpleNamespace(gate_tensor = torch.eye(2), e_score_correction_bias = torch.tensor([0.0, 0.5]))
    y = torch.tensor([[2.0, 0.0]])
    assert guess(cfg, "std", y, 1).tolist() == [[1]]
    assert guess(cfg, "sqrtsp", y, 1).tolist() == [[0]]


def test_a_streamed_layer_never_takes_the_routed_kernels():
    layer = SimpleNamespace(
        expert_stream = object(), num_local_experts = 8, num_experts = 8,   # one layer of slots
        bc = object(), is_quantized = True, config = SimpleNamespace(infer_params = SimpleNamespace(no_reconstruct = False)),
        routing_gate = object(), router_type = "std", router_pre_norm = None, routed_pre_norm = None,
        routed_post_norm = None, latent_in = None, latent_out = None, alt_residual_channel = False,
        routing_device = None, tp_reduce = False, intermediate_size = 128, shared_experts = None)
    assert BlockSparseMLP._bc_route_arm(layer) is False
