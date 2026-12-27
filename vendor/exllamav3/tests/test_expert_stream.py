"""The expert stream's reads, evictions and failures, on CPU memory and a real file"""
import contextlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch
from exllamav3.modules.expert_stream import ALIGN, STAGING_SLOTS, ExpertReadError, ExpertStream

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
    es.span, es.stride = SPAN, (SPAN + 255) // 256 * 256
    es.ram_stride = (SPAN + 2 * ALIGN - 1) // ALIGN * ALIGN
    pool = bytearray(es.num_ram * es.ram_stride)
    es.ram, es.ram_view = torch.frombuffer(pool, dtype = torch.uint8), memoryview(pool)
    es.vram = torch.zeros(es.num_slots * es.stride, dtype = torch.uint8)
    event = SimpleNamespace(synchronize = lambda: None)
    es.copy_stream = SimpleNamespace(synchronize = lambda: None, record_event = lambda: event)
    es.readers = ThreadPoolExecutor(1)
    fd = os.open(path, os.O_RDONLY)
    es.where = [[(fd, gid * SPAN) for gid in range(EXPERTS)]]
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

    def read(gid, ram_slot):
        if left[0]:
            left[0] -= 1
            raise OSError(5, "Input/output error")
        real(gid, ram_slot)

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
