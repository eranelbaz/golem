#!/usr/bin/env python3
"""EXL3 golden vectors, decoded by ExLlamaV3's reference (tests/testlib/trellis.py), not by its kernels.

usage: exl3-golden.py EXLLAMAV3_DIR OUT_DIR [--model EXL3_MODEL_DIR]
"""
import argparse
import json
import pathlib
import struct
import subprocess
import sys

import numpy as np
import torch

COMMIT = "4a6d9e2255f475bad2dee41a3e07c7e6783f3733"
TYPES = {"m5": (260, 5.0), "m6": (261, 6.0), "m2h": (265, 2.5)}
K, N, NX = 256, 384, 9
REAL = {
    "m5": "model.language_model.layers.3.mlp.shared_experts.gate_proj",
    "m6": "lm_head",
    "m2h": "model.language_model.layers.3.mlp.experts.0.gate_proj",
}

ap = argparse.ArgumentParser()
ap.add_argument("exllamav3", type=pathlib.Path)
ap.add_argument("out", type=pathlib.Path)
ap.add_argument("--model", type=pathlib.Path)
a = ap.parse_args()
head = subprocess.check_output(["git", "-C", a.exllamav3, "rev-parse", "HEAD"], text=True).strip()
if head != COMMIT:
    sys.exit(f"ExLlamaV3 is at {head}, expected {COMMIT}")
sys.path.insert(0, str(a.exllamav3 / "tests"))
from testlib import trellis as tl

a.out.mkdir(parents=True, exist_ok=True)
gen = np.random.default_rng(252)
for name, (ggml_type, bits) in TYPES.items():
    if a.model:
        from safetensors import safe_open
        index = json.loads((a.model / "model.safetensors.index.json").read_text())["weight_map"]

        def load(suffix):
            key = f"{REAL[name]}.{suffix}"
            with safe_open(a.model / index[key], "np") as f:
                return f.get_tensor(key)

        packed = load("trellis")[: K // 16, : N // 16]
        suh, svh = load("suh")[:K].astype(np.float16), load("svh")[:N].astype(np.float16)
    else:
        packed = tl.random_packed((K // 16) * (N // 16), bits, gen).reshape(K // 16, N // 16, -1)
        suh, svh = (((gen.random(d) + 0.5) * gen.choice([-1, 1], d)).astype(np.float16) for d in (K, N))
    w_hat = tl.dequant_rotated(packed, bits, "mul1")
    assert w_hat.shape == (K, N) and w_hat.dtype == np.float16
    dense = tl.dequant(packed, torch.from_numpy(suh), torch.from_numpy(svh), bits, "mul1").numpy()
    x = gen.standard_normal((NX, K)).astype(np.float32)
    x[-1] *= 1e4  # a large row must not lose precision
    y = (x.astype(np.float64) @ dense).astype(np.float32)
    with open(a.out / f"{name}.bin", "wb") as f:
        f.write(b"XGLD" + struct.pack("<4I", ggml_type, K, N, NX))
        f.write(packed.astype("<i2").tobytes())
        for t, d in ((suh, "<f2"), (svh, "<f2"), (w_hat, "<f2"), (x, "<f4"), (y, "<f4")):
            f.write(t.astype(d).tobytes())
    print(name, K, N, "real" if a.model else "synthetic", "exllamav3", COMMIT)
