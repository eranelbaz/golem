#!/usr/bin/env python3
from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).parents[2]
sys.path[:0] = [str(ROOT / "gguf-py"), str(ROOT)]

import gguf  # noqa: E402
from conversion import exl3  # noqa: E402
from gguf.exl3 import decode_raw, to_ggml  # noqa: E402

MUL1 = np.array(exl3.MUL1_MARKER, dtype="<u4")


def golden(name: str):
    data = (ROOT / "tests" / "exl3-golden" / f"{name}.bin").read_bytes()
    qtype, k, n, _ = struct.unpack("<4I", data[4:20])
    qtype = gguf.GGMLQuantizationType(qtype)
    size = gguf.GGML_QUANT_SIZES[qtype][1] * k * n // 128
    trellis = np.frombuffer(data, "<i2", size // 2, 20).reshape(k // 16, n // 16, -1)
    suh = np.frombuffer(data, "<f2", k, 20 + size)
    svh = np.frombuffer(data, "<f2", n, 20 + size + 2 * k)
    w_hat = np.frombuffer(data, "<f2", k * n, 20 + size + 2 * (k + n)).reshape(k, n)
    return qtype, k, n, trellis, suh, svh, w_hat


def parts(tmp_path: Path, **arrays) -> dict:
    out = {}
    for name, (dtype, a) in arrays.items():
        path = tmp_path / name
        path.write_bytes(np.ascontiguousarray(a).tobytes())
        out[name] = gguf.utility.LocalTensor(dtype, a.shape, gguf.utility.LocalTensorRange(path, 0, a.nbytes))
    return out


def group(tmp_path: Path, name: str = "m5") -> dict:
    _, _, _, trellis, suh, svh, _ = golden(name)
    return parts(tmp_path, trellis=("I16", trellis), suh=("F16", suh), svh=("F16", svh), mul1=("I32", MUL1))


@pytest.mark.parametrize("name", ["m5", "m6", "m2h"])
def test_to_ggml_decodes_to_the_reference(name):
    qtype, k, n, trellis, _, _, w_hat = golden(name)
    assert np.array_equal(decode_raw(to_ggml(trellis), qtype, k, n), w_hat.T)


def test_split_and_stack_keep_the_bytes(tmp_path):
    qtype, k, n, trellis, suh, svh, w_hat = golden("m5")
    src = exl3._source("a", group(tmp_path))
    thirds = exl3.Exl3Tensor([src], 0, n).split(n // 3)
    path = tmp_path / "out.gguf"
    w = gguf.GGUFWriter(path, "glm5-next")
    thirds[1].write(w, "blk.0.attn_k.weight")
    torch.stack([thirds[1], thirds[1]], dim=0).write(w, "blk.0.ffn_up_exps.weight")  # ty: ignore[invalid-argument-type, unresolved-attribute]
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    t = {t.name: t for t in gguf.GGUFReader(path).tensors}
    assert t["blk.0.attn_k.weight"].shape.tolist() == [k, n // 3]
    assert t["blk.0.attn_k.weight"].tensor_type == qtype
    assert np.array_equal(decode_raw(np.array(t["blk.0.attn_k.weight"].data), qtype, k, n // 3), w_hat.T[n // 3:2 * n // 3])
    assert np.array_equal(t["blk.0.attn_k.rot_out"].data, svh[n // 3:2 * n // 3])
    exps = np.array(t["blk.0.ffn_up_exps.weight"].data)
    assert t["blk.0.ffn_up_exps.weight"].shape.tolist() == [k, n // 3, 2]
    for e in exps:
        assert np.array_equal(decode_raw(e, qtype, k, n // 3), w_hat.T[n // 3:2 * n // 3])
    assert np.array_equal(t["blk.0.ffn_up_exps.rot_in"].data, np.stack([suh, suh]))
    assert np.array_equal(t["blk.0.ffn_up_exps.rot_out"].data, np.stack([svh[n // 3:2 * n // 3]] * 2))


def test_operations_that_change_values_are_refused(tmp_path):
    src = exl3._source("a", group(tmp_path))
    t = exl3.Exl3Tensor([src], 0, src.n)
    with pytest.raises(exl3.Exl3Error):
        t.split(64)
    with pytest.raises(exl3.Exl3Error):
        torch.cat([t, t])  # ty: ignore[invalid-argument-type]
    with pytest.raises(exl3.Exl3Error):
        torch.stack(t.split(128)[:2], dim=0)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("change, message", [
    ({"mul1": None}, "mul1 codebook"),
    ({"mcg": ("I32", MUL1)}, "mul1 codebook"),
    ({"suh": None}, "suh is missing"),
    ({"svh": None}, "svh is missing"),
    ({"trellis": ("I16", np.zeros((16, 16, 64), "<i2"))}, "4.0 bits"),
    ({"trellis": ("I16", np.zeros((12, 16, 80), "<i2"))}, "multiples of 128"),
    ({"suh": ("F16", np.zeros(8, "<f2"))}, "layer.suh"),
])
def test_unsupported_groups_are_refused_by_name(tmp_path, change, message):
    g = group(tmp_path)
    for name, value in change.items():
        g.pop(name, None)
        if value is not None:
            g.update(parts(tmp_path, **{name: value}))
    with pytest.raises(exl3.Exl3Error, match=message) as e:
        exl3._source("layer", g)
    assert "layer" in str(e.value)
