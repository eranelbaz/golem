"""EXL3 (ExLlamaV3) checkpoints as a source for convert_hf_to_gguf.py, after the converter of ranma.cpp (MIT).

An EXL3 linear is stored as `<key>.trellis`, `<key>.suh` / `<key>.svh` (F16 input / output scales) and the codebook
marker `<key>.mul1`. It enters the model class as the HF tensor `<key>.weight`: a symbolic tensor [N, K] that can only be
split at 128-row boundaries and stacked, since any other operation would change the encoded values. It is written with
its encoded bytes as `<base>.weight`, plus `<base>.rot_in` (suh) and `<base>.rot_out` (svh). Other tensors keep their
source type.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch

import gguf
from gguf import exl3 as gexl3

MUL1_MARKER = 0x83DCD12D
PARTS = ("trellis", "suh", "svh", "mul1", "mcg", "su", "sv")


class Exl3Error(ValueError):
    pass


def is_exl3(hparams: dict[str, Any]) -> bool:
    qc = hparams.get("quantization_config")
    return isinstance(qc, dict) and qc.get("quant_method") == "exl3"


def check_args(args: Any) -> None:
    """Options that change values, or join tensors that have their own scales, cannot apply to EXL3 weights."""
    refused = [opt for opt, on in (
        ("--outtype", args.outtype != "auto"),
        ("--fuse-gate-up-exps", args.fuse_gate_up_exps),
        ("--fuse-qkv", args.fuse_qkv),
        ("--bigendian", args.bigendian),
        ("--remote", args.remote),
        ("--mmproj", args.mmproj),
    ) if on]
    if refused:
        raise Exl3Error(f"{', '.join(refused)} cannot be used with EXL3 weights")


@dataclass
class Source:
    trellis: gguf.utility.LocalTensor
    suh: gguf.utility.LocalTensor
    svh: gguf.utility.LocalTensor
    qtype: gguf.GGMLQuantizationType
    k: int
    n: int


def _source(key: str, parts: dict[str, gguf.utility.LocalTensor]) -> Source:
    marker = parts.get("mul1")
    if "mcg" in parts or marker is None or int(marker.mmap_bytes().view("<u4")[0]) != MUL1_MARKER:
        raise Exl3Error(f"{key}: only the mul1 codebook is supported")
    for p in ("trellis", "suh", "svh"):
        if p not in parts:
            raise Exl3Error(f"{key}: {p} is missing")
    kt, nt, words = parts["trellis"].shape
    k, n = kt * 16, nt * 16
    if words not in gexl3.QTYPE_BY_TILE_WORDS:
        raise Exl3Error(f"{key}: {words / 16} bits per weight, only 2.5, 5 and 6 are supported")
    if k % 128 or n % 128:
        raise Exl3Error(f"{key}: {k} inputs and {n} outputs are not multiples of 128")
    for p, dtype, shape in (("trellis", "I16", (kt, nt, words)), ("suh", "F16", (k,)), ("svh", "F16", (n,))):
        if (parts[p].dtype, tuple(parts[p].shape)) != (dtype, shape):
            raise Exl3Error(f"{key}.{p}: {parts[p].dtype} {parts[p].shape}, expected {dtype} {shape}")
    return Source(parts["trellis"], parts["suh"], parts["svh"], gexl3.QTYPE_BY_TILE_WORDS[words], k, n)


class Exl3Tensor:
    """Rows [begin, end) of one source [N, K], or of a stack of sources [E, N, K]."""

    dtype = torch.float16  # what the converter passes through unchanged

    def __init__(self, sources: list[Source], begin: int, end: int, stacked: bool = False):
        self.sources, self.begin, self.end, self.stacked = sources, begin, end, stacked
        self.shape = torch.Size((*([len(sources)] if stacked else []), end - begin, sources[0].k))

    def split(self, size: int, dim: int = 0) -> list[Exl3Tensor]:
        if self.stacked or dim != 0 or size % 128 or (self.end - self.begin) % size:
            raise Exl3Error(f"cannot split an EXL3 weight {tuple(self.shape)} into {size} along {dim}")
        return [Exl3Tensor(self.sources, b, b + size) for b in range(self.begin, self.end, size)]

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func is not torch.stack or (kwargs or {}).get("dim", 0) != 0 or not all(isinstance(t, cls) for t in args[0]):
            raise Exl3Error(f"{getattr(func, '__name__', func)} is not possible on an EXL3 weight")
        first = args[0][0]
        for t in args[0]:
            if t.stacked or t.shape != first.shape or (t.begin, t.sources[0].qtype) != (first.begin, first.sources[0].qtype):
                raise Exl3Error("stack of EXL3 weights with different shapes or types")
        return cls([t.sources[0] for t in args[0]], first.begin, first.end, stacked=True)

    def write(self, writer: gguf.GGUFWriter, name: str) -> None:
        base = name.removesuffix(".weight")
        if base == name:
            raise Exl3Error(f"{name}: an EXL3 weight must be written as a .weight tensor")
        qtype = self.sources[0].qtype
        lead, (n, k) = self.shape[:-2], self.shape[-2:]
        b, e = self.begin, self.end

        def add(suffix: str, load: Callable[[Source], np.ndarray], shape: tuple[int, ...], dtype: Any, raw_dtype=None):
            chunks = [lambda s=s: load(s) for s in self.sources]
            writer.add_tensor(base + suffix, gguf.LazyChunkedTensor(chunks, (*lead, *shape), dtype), raw_dtype=raw_dtype)  # ty: ignore[invalid-argument-type]

        def weight(s: Source) -> np.ndarray:
            return gexl3.to_ggml(s.trellis.mmap_bytes().view("<i2").reshape(s.trellis.shape)[:, b // 16:e // 16])

        add(".weight", weight, gguf.quant_shape_to_byte_shape((n, k), qtype), np.uint8, qtype)
        add(".rot_in", lambda s: s.suh.mmap_bytes().view("<f2"), (k,), np.float16)
        add(".rot_out", lambda s: s.svh.mmap_bytes().view("<f2")[b:e], (n,), np.float16)


class _Exl3Glm5Next:
    """Mixed in before Glm5NextModel."""

    @classmethod
    def filter_tensors(cls, item):
        # the class's rules know a linear as `<key>.weight`
        name, gen = item
        key, _, part = name.rpartition(".")
        if part not in PARTS:
            return super().filter_tensors(item)  # ty: ignore[unresolved-attribute]
        titem = super().filter_tensors((key + ".weight", gen))  # ty: ignore[unresolved-attribute]
        return None if titem is None else (titem[0].removesuffix("weight") + part, gen)

    def dequant_model(self):
        """Replaces the parts of every EXL3 linear by one symbolic `<key>.weight`."""
        self._source_dtypes = {}
        groups: dict[str, dict[str, gguf.utility.LocalTensor]] = {}
        for path in sorted(self.dir_model.glob("*.safetensors")):  # ty: ignore[unresolved-attribute]
            for name, t in gguf.utility.SafetensorsLocal(path).tensors.items():
                item = self.filter_tensors((name, None))
                if item is None:
                    continue
                key, _, part = item[0].rpartition(".")
                if part in PARTS:
                    groups.setdefault(key, {})[part] = t
                    del self.model_tensors[item[0]]  # ty: ignore[unresolved-attribute]
                else:
                    self._source_dtypes[item[0]] = t.dtype
        for key, parts in groups.items():
            src = _source(key, parts)
            self.model_tensors[key + ".weight"] = lambda src=src: Exl3Tensor([src], 0, src.n)  # ty: ignore[unresolved-attribute]

    def modify_tensors(self, data_torch, name, bid) -> Iterable[tuple[str, Any]]:
        # KDA: ExLlamaV3 joins the rows of q, k and v, and of their convolutions
        parts = [(data_torch, name)]
        for fused in ("qkv_proj", "conv1d"):
            if name.endswith(f".self_attn.{fused}.weight"):
                lin = self.hparams["linear_attn_config"]  # ty: ignore[unresolved-attribute]
                rows = lin["num_heads"] * lin["head_dim"]
                assert data_torch.shape[0] == 3 * rows
                one = "{}_proj" if fused == "qkv_proj" else "{}_conv1d"
                parts = [(t, name.replace(fused, one.format(c))) for c, t in zip("qkv", data_torch.split(rows, dim=0))]
        for part, part_name in parts:
            for new_name, t in super().modify_tensors(part, part_name, bid):  # ty: ignore[unresolved-attribute]
                if isinstance(t, Exl3Tensor):
                    t.write(self.gguf_writer, new_name)  # ty: ignore[unresolved-attribute]
                else:
                    yield new_name, t

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        # self.ftype is what the class falls back to after its own rules
        self.ftype = {"F16": gguf.LlamaFileType.MOSTLY_F16, "BF16": gguf.LlamaFileType.MOSTLY_BF16,
                      "F32": gguf.LlamaFileType.ALL_F32}[self._source_dtypes[name]]
        return super().tensor_force_quant(name, new_name, bid, n_dims)  # ty: ignore[unresolved-attribute]

    def prepare_metadata(self, vocab_only: bool):
        self.ftype = gguf.LlamaFileType.MOSTLY_EXL3
        super().prepare_metadata(vocab_only)  # ty: ignore[unresolved-attribute]
        qc = json.loads(Path(self.dir_model / "quantization_config.json").read_text(encoding="utf-8"))  # ty: ignore[unresolved-attribute]
        w = self.gguf_writer  # ty: ignore[unresolved-attribute]
        w.add_string("quantize.exl3.version", qc["version"])
        w.add_float32("quantize.exl3.bits", qc["bits"])
        w.add_float32("quantize.exl3.head_bits", qc["head_bits"])
        w.add_string("quantize.exl3.codebook", qc["codebook"])
        w.add_string("quantize.exl3.out_scales", qc["out_scales"])
        w.add_uint32("quantize.exl3.calibration.rows", qc["calibration"]["rows"])
        w.add_uint32("quantize.exl3.calibration.cols", qc["calibration"]["cols"])


def adapt(model_class: type) -> type:
    if model_class.__name__ != "Glm5NextModel":
        raise Exl3Error(f"EXL3 weights of {model_class.__name__} are not supported, only Glm5NextModel")
    return type("Exl3Glm5NextModel", (_Exl3Glm5Next, model_class), {"model_arch": model_class.model_arch})
