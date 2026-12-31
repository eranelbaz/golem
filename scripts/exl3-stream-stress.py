#!/usr/bin/env python3
"""Checksum every expert a layer used, on the GPU after that layer's compute, against the file on disk

usage: PYTHONPATH=vendor/exllamav3 EXL3_MOE_STREAM_VRAM_GIB=7 EXL3_MOE_STREAM_RAM_GIB=40 \\
       ~/.local/share/golem/exl3-env/bin/python scripts/exl3-stream-stress.py \\
       <EXL3 model folder> <new tokens> [engram folder]

Needs the exl3 environment's Python and its ROCm libraries on LD_LIBRARY_PATH.

Exits 1 when a check fails."""
import fcntl
import gc
import mmap
import os
import sys
import threading
import time
import weakref

import numpy as np
import torch
from exllamav3 import Cache, Config, Generator, GreedySampler, Job, Model, Tokenizer
from exllamav3.loader.safetensors import SafetensorsCollection

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine"))
import golem_exl3

PROMPTS = [
    "What is the capital of France? Then write a Python function that checks whether a number is prime.",
    "Explain in detail how a bicycle stays upright, then give three examples from physics.",
]
if len(sys.argv) not in (3, 4):
    sys.exit(__doc__)
for name in ("EXL3_MOE_STREAM_VRAM_GIB", "EXL3_MOE_STREAM_RAM_GIB"):
    if not os.environ.get(name):
        sys.exit(f"{name} is not set: the fork would not stream")
torch.set_num_threads(1)        # the checksums are no faster with more, and the GPU waits for them

CAP, KILL = 20 * 2**30, 22 * 2**30
OUTSIDE_TORCH = 2 * 2**30       # driver and kernel buffers PyTorch does not count
place = torch.cuda.get_device_properties(0)
SYSFS = f"/sys/bus/pci/devices/{place.pci_domain_id:04x}:{place.pci_bus_id:02x}:{place.pci_device_id:02x}.0/mem_info_vram_"

def card(what = "used"):
    with open(SYSFS + what) as f:
        return int(f.read())

def watch():
    try:
        while card() <= KILL:
            time.sleep(0.1)
    finally:
        os.write(2, b"card above the limit or unreadable, stopping\n")
        os._exit(1)

if card() > 2 * 2**30:
    sys.exit(f"the GPU is not free: {card() / 2**30:.2f} GiB in use")
lock = open("/tmp/exl3-gpu-test.lock", "w")     # one GPU test at a time
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
torch.cuda.set_per_process_memory_fraction((CAP - OUTSIDE_TORCH - card()) / card("total"))
threading.Thread(target = watch, daemon = True).start()

model_dir, n_new = sys.argv[1], int(sys.argv[2])
config = Config.from_directory(model_dir)
if len(sys.argv) == 4:
    golem_exl3.add_engram(config.stc, SafetensorsCollection(sys.argv[3]))
model = Model.from_config(config)
cache = Cache(model, max_num_tokens = 2048)
model.load(device = "cuda:0", progressbar = False)
assert getattr(config, "expert_stream", None) is not None, "the model loaded without the expert stream"
es = config.expert_stream()
tokenizer = Tokenizer.from_config(config)
print(f"{es.num_slots} VRAM slots, {len(es.ram_event)} RAM slots", flush = True)

words = es.span // 4
weights = torch.arange(words, dtype = torch.int64) * 2654435761 + 1
gpu_weights = weights.to(es.device)
reference, checks, last, bad_guess = {}, [], [], []
real_resolve, real_prefetch, real_read = es.resolve, es.prefetch, es._read

def span(gid):
    return es.spans[gid // es.num_experts]

def from_disk(gid):
    if gid not in reference:
        orders, start = es._locate_id(gid)
        fd = orders[0][0][0]
        head = start % 4096
        buf = mmap.mmap(-1, es.ram_stride)
        got = 0
        while got < head + span(gid):
            got += os.preadv(fd, [memoryview(buf)[got:]], start - head + got)
        data = torch.from_numpy(np.frombuffer(buf, dtype = np.uint8)[head : head + span(gid)].copy())
        reference[gid] = int((data.view(torch.int32).long() * weights[: span(gid) // 4]).sum())
    return reference[gid]

def resolve(layer, selected, y):
    global last
    ids = selected.unique()
    out = real_resolve(layer, selected, y)
    gids = [layer * es.num_experts + e for e in ids.tolist()]
    last = [(g, es.slot_of[g]) for g in gids]
    return out

def prefetch():
    sums = [(es.vram[s * es.stride : s * es.stride + span(g)].view(torch.int32).long()
             * gpu_weights[: span(g) // 4]).sum() for g, s in last]
    if bad_guess and bad_guess[0] is None and es.predicted:
        base = min(es.predicted) // es.num_experts * es.num_experts
        bad_guess[0] = next(g for g in range(base, base + es.num_experts)
                            if g not in es.predicted and g not in es.slot_of and g not in es.ram_of)
        es.predicted.add(bad_guess[0])
    real_prefetch()
    checks.append(([g for g, _ in last], torch.stack(sums)))

es.resolve, es.prefetch = resolve, prefetch

failures = []
def check(ok, line):
    if not ok:
        failures.append(line)
    print(line, flush = True)

def verdict(name):
    bad, total = [], 0
    for gids, sums in checks:
        for g, s in zip(gids, sums.tolist()):
            total += 1
            if s != from_disk(g):
                old = reference.pop(g)
                fresh = from_disk(g)
                bad.append(g)
                print(f"     expert {g}: GPU {s}, reference {old}, reference read again {fresh} -> "
                      f"{'the reference was wrong' if s == fresh else 'the GPU copy was wrong'}", flush = True)
    checks.clear()
    ok = total > 0 and not bad
    check(ok, f"{'ok  ' if ok else 'FAIL'} {name}: {len(bad)} wrong of {total} expert uses {bad[:5]}")

def job(i, n = n_new):
    ids = tokenizer.hf_chat_template([{"role": "user", "content": PROMPTS[i]}], add_generation_prompt = True)
    assert isinstance(ids, torch.Tensor)
    return Job(input_ids = ids, max_new_tokens = n, sampler = GreedySampler(), stop_conditions = config.eos_token_id_list)

def run(generator, jobs, cancel_after = None):
    out, steps = {id(j): "" for j in jobs}, 0
    for j in jobs:
        generator.enqueue(j)
    while generator.num_remaining_jobs():
        for r in generator.iterate():
            out[id(r["job"])] += r.get("text", "")
        steps += 1
        if steps == cancel_after:
            generator.cancel(jobs[0])
    return list(out.values())

def new_generator():
    return Generator(model = model, cache = cache, tokenizer = tokenizer)

t = time.time()
gen = new_generator()
first = run(gen, [job(0)])[0]
verdict("one request")
print(repr(first[:300]))
run(gen, [job(0), job(1)])
verdict("two requests at once")
run(gen, [job(1)], cancel_after = 6)
verdict("cancelled request")
again = run(gen, [job(0)])[0]
verdict("request after cancel")
check(again == first, "ok   same text as before" if again == first else f"DIFF text after cancel: {again[:300]!r}")

for name, skip in (("prompt", 100), ("decode", 0)):
    failed = []
    def broken(gid, *args):
        seen[0] += 1
        if armed[0] and seen[0] > skip and not failed:
            failed.append(gid)
            raise IOError("injected read failure")
        return real_read(gid, *args)
    seen, armed = [0], [name == "prompt"]
    torch.cuda.synchronize()
    es._reset()     # experts left in RAM by earlier requests would leave no read to fail
    es._read = broken
    gen = new_generator()
    gen.enqueue(job(1))
    steps = 0
    try:
        while gen.num_remaining_jobs():
            results = gen.iterate()
            if any(r.get("stage") == "error" for r in results):
                raise IOError("reported as an error result")
            steps += 1
            if steps == 5:
                armed[0] = True
        check(False, f"FAIL {name} read failure: nothing raised, failed {failed}")
    except IOError as e:
        print(f"ok   {name} read failure raised: {e}")
    es._read = real_read
    checks.clear()
    torch.cuda.synchronize()
    gen = new_generator()
    try:
        run(gen, [job(1)])
        verdict(f"request after {name} read failure (expert {failed})")
    except Exception as e:
        check(False, f"FAIL request after {name} read failure: {type(e).__name__}: {e}")
        checks.clear()

real_submit, submits = es.readers.submit, []
def interrupted_submit(*args):
    real_submit(*args)
    submits.append(args[1])
    if len(submits) == 100:
        raise RuntimeError("injected interruption")

es.readers.submit = interrupted_submit
gen, reported = new_generator(), False
gen.enqueue(job(1))
while gen.num_remaining_jobs() and not reported:
    reported = any(r.get("stage") == "error" for r in gen.iterate())
check(reported and es.dirty,
      f"{'ok  ' if reported and es.dirty else 'FAIL'} interrupted read reported, stream marked for reset: {es.dirty}")
checks.clear()
text = run(new_generator(), [job(0)])[0]
verdict("request after interrupted read")
check(text == first, "ok   same text as before" if text == first else f"DIFF text after interrupted read: {text[:300]!r}")
del real_submit

def broken_guess(gid, *args):
    if bad_guess and gid == bad_guess[0] and len(bad_guess) == 1:
        bad_guess.append(gid)
        raise IOError("injected read failure")
    return real_read(gid, *args)

es._read = broken_guess
bad_guess.append(None)
text = run(new_generator(), [job(0)])[0]
verdict(f"request with a failed wrong guess (expert {bad_guess})")
check(text == first, "ok   same text as before" if text == first else f"DIFF text after failed guess: {text[:300]!r}")

def memory():
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    with open("/proc/self/status") as f:
        rss = next(int(line.split()[1]) for line in f if line.startswith("VmRSS"))
    return (total - free) / 2**30, rss / 2**20

print("loaded:   VRAM %.2f GiB, RAM %.2f GiB" % memory())
stream = weakref.ref(es)
es = real_resolve = real_prefetch = real_read = gen = gpu_weights = None    # the stream must be free to go
model.unload()
print("unloaded: VRAM %.2f GiB, RAM %.2f GiB" % memory())
gc.collect()
released = stream() is None and getattr(config, "expert_stream") is None
check(released, "ok   stream released" if released else "FAIL stream still alive")
model.load(device = "cuda:0", progressbar = False)
print("reloaded: VRAM %.2f GiB, RAM %.2f GiB" % memory())
text = run(new_generator(), [job(0)])[0]
check(text == first, "ok   same text after reload" if text == first else f"DIFF text after reload: {text[:300]!r}")
print(f"{time.time() - t:.0f} s")
sys.exit(1 if failures else 0)
