#!/usr/bin/env python3
"""Checks a GLM-5.3-Flash GGUF converted from EXL3 against its source and against another quant of the same model.

The byte and value checks do not use the converter: the tile order is undone here and the weights are decoded by the
test decoder of ExLlamaV3. Bytes are compared in full, values on the first 256 inputs of every weight, for one expert
per layer: EXL3 decodes in independent blocks of 128 inputs. Exit code 0 only if every check passes.
usage: exl3-verify.py EXL3_DIR EXL3_GGUF REFERENCE_GGUF --exllamav3 REPO
"""
import argparse
import json
import os
import re
import struct
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one process per core
import numpy as np  # noqa: E402

sys.dont_write_bytecode = True  # the build pins the content of vendor/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "vendor/llama.cpp/gguf-py"))
import gguf  # noqa: E402

TYPES = {"EXL3_M2H": 2.5, "EXL3_M5": 5, "EXL3_M6": 6}
INPUTS = 256  # a whole number of blocks of every reference type
D_INNER = 8192  # KDA: 64 heads x 128
LINEARS = {
    "self_attn.o_proj": "attn_output", "self_attn.q_a_proj": "attn_q_a", "self_attn.q_b_proj": "attn_q_b",
    "self_attn.kv_a_proj_with_mqa": "attn_kv_a_mqa", "self_attn.indexer.wq_b": "indexer.attn_q_b",
    **{f"mlp.{p}_proj": f"ffn_{p}" for p in ("gate", "up", "down")},
    **{f"mlp.shared_experts.{p}_proj": f"ffn_{p}_shexp" for p in ("gate", "up", "down")},
}
OTHERS = {
    "hc_attn_base": ["hc_attn_base.weight"], "hc_attn_fn": ["hc_attn_fn.weight"], "hc_attn_scale": ["hc_attn_scale.weight"],
    "hc_ffn_base": ["hc_ffn_base.weight"], "hc_ffn_fn": ["hc_ffn_fn.weight"], "hc_ffn_scale": ["hc_ffn_scale.weight"],
    "input_layernorm.weight": ["attn_norm.weight"], "post_attention_layernorm.weight": ["ffn_norm.weight"],
    "mlp.gate.weight": ["ffn_gate_inp.weight"], "mlp.gate.e_score_correction_bias": ["exp_probs_b.bias"],
    "self_attn.A_log": ["ssm_a"], "self_attn.b_proj.weight": ["ssm_beta.weight"], "self_attn.dt_bias": ["ssm_dt.bias"],
    "self_attn.conv1d.weight": ["ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight"],
    "self_attn.f_a_proj.weight": ["ssm_f_a.weight"], "self_attn.f_b_proj.weight": ["ssm_f_b.weight"],
    "self_attn.g_a_proj.weight": ["ssm_g_a.weight"], "self_attn.g_b_proj.weight": ["ssm_g_b.weight"],
    "self_attn.o_norm.weight": ["ssm_norm.weight"], "self_attn.q_a_layernorm.weight": ["attn_q_a_norm.weight"],
    "self_attn.kv_a_layernorm.weight": ["attn_kv_a_norm.weight"],
    "self_attn.kv_b_proj.weight": ["attn_k_b.weight", "attn_v_b.weight"],
    "self_attn.indexer.wk.weight": ["indexer.attn_k.weight"], "self_attn.indexer.weights_proj.weight": ["indexer.proj.weight"],
    "self_attn.indexer.k_norm.weight": ["indexer.k_norm.weight"], "self_attn.indexer.k_norm.bias": ["indexer.k_norm.bias"],
    "self_attn.indexer.index_kpool_compress_ape": ["indexer_compressor_ape.weight"],
    "self_attn.indexer.index_kpool_compress_gate": ["indexer_compressor_gate.weight"],
}
TOP = {"model.language_model.embed_tokens.weight": ["token_embd.weight"], "model.language_model.norm.weight": ["output_norm.weight"]}
# relative RMS error of the reference type against the unquantized tensor
REFERENCE_ERROR = {"F32": 0, "F16": 0, "BF16": 0, "Q8_0": 0.01, "Q6_K": 0.04}
# keys only one of the files has, with the value the loader uses without them
METADATA_DEFAULTS = {
    "glm5-next.attention.indexer.kpool_select_tail": True,
    "glm5-next.attention.indexer.types": [True] * 45,
    "glm5-next.expert_shared_feed_forward_length": 2048,  # not read: expert length x shared count
    "tokenizer.ggml.add_bos_token": False,
    "tokenizer.ggml.add_eos_token": False,
}
METADATA_DIFFERS = {
    r"GGUF\.(version|tensor_count|kv_count)": "container",
    r"split\.": "container",
    r"general\.(file_type|quantization_version|quantized_by|repo_url|tags|size_label|name|basename|finetune|version|license.*|languages|base_model.*|sampling\..*)":
        "description of the file, not used by the model",
    r"quantize\.": "how the file was quantized",
    r"glm5-next\.(block_count|attention\.head_count_kv|swiglu_clamp_(exp|shexp)|nextn_predict_layers)":
        "the reference has one more (MTP) block; the first 45 entries are compared separately",
    r"glm5-next\.attention\.indexer\.index_share_mtp": "MTP only",
    r"tokenizer\.chat_template": "the reference carries its publisher's edited template",
}


class Files:
    def __init__(self, source: Path, ours: Path, reference: Path):
        self.src = {}
        for path in sorted(source.glob("*.safetensors")):
            with open(path, "rb") as f:
                n, = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            for name, e in header.items():
                assert name not in self.src, name
                self.src[name] = (path, 8 + n + e["data_offsets"][0], e["dtype"], tuple(e["shape"]))
        self.ours, self.ours_fields = self.read_gguf(ours)
        self.ref, self.ref_fields = self.read_gguf(reference)

    @staticmethod
    def read_gguf(first: Path):
        tensors, fields = {}, {}
        for path in sorted(first.parent.glob(re.sub(r"-00001-of-", "-*-of-", first.name))):
            r = gguf.GGUFReader(path)
            tensors.update({t.name: t for t in r.tensors})
            fields = fields or r.fields
        return tensors, fields

    def array(self, name: str) -> np.ndarray:
        path, offset, dtype, shape = self.src[name]
        t = {"I16": "<i2", "F16": "<f2", "F32": "<f4", "BF16": "<u2", "I32": "<u4"}[dtype]
        return np.memmap(path, t, "r", offset, shape or (1,))


F: Files
TL = None


def init(source, ours, reference, exllamav3):
    global F, TL
    sys.path.insert(0, str(exllamav3 / "tests"))
    import torch
    from testlib import trellis
    torch.set_num_threads(1)
    F, TL = Files(source, ours, reference), trellis


def linears() -> dict:
    """GGUF base name -> (source groups in expert order, first row, rows or None for all)."""
    out = {}
    experts = defaultdict(dict)
    for name in F.src:
        if not name.endswith(".trellis"):
            continue
        key = name.removesuffix(".trellis")
        if key == "lm_head":
            out["output"] = ([key], 0, None)
            continue
        il, rest = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.(.*)", key).groups()
        if m := re.fullmatch(r"mlp\.experts\.(\d+)\.(\w+)_proj", rest):
            experts[f"blk.{il}.ffn_{m[2]}_exps"][int(m[1])] = key
        elif rest == "self_attn.qkv_proj":
            for i, c in enumerate("qkv"):
                out[f"blk.{il}.attn_{c}"] = ([key], i * D_INNER, D_INNER)
        else:
            out[f"blk.{il}.{LINEARS[rest]}"] = ([key], 0, None)
    for base, group in experts.items():
        assert sorted(group) == list(range(288)), base
        out[base] = ([group[e] for e in range(288)], 0, None)
    return out


def ours_plane(base: str, e: int):
    """Encoded weight and scales of one expert from the GGUF, in the layout of ExLlamaV3."""
    w = F.ours[base + ".weight"]
    k, n = int(w.shape[0]), int(w.shape[1])
    words = int(TYPES[w.tensor_type.name] * 16)
    n_exp = int(w.shape[2]) if len(w.shape) == 3 else 1
    raw = np.asarray(w.data).reshape(n_exp, -1)[e].view("<i2")
    trellis = raw.reshape(n // 128, k // 16, 8, words).transpose(1, 0, 2, 3).reshape(k // 16, n // 16, words)
    rin = np.asarray(F.ours[base + ".rot_in"].data).reshape(n_exp, k)[e]
    rout = np.asarray(F.ours[base + ".rot_out"].data).reshape(n_exp, n)[e]
    return trellis, rin, rout, words / 16


def ref_plane(base: str, e: int) -> np.ndarray:
    t = F.ref[base + ".weight"]
    data = np.asarray(t.data)
    block, size = gguf.GGML_QUANT_SIZES[t.tensor_type]
    return gguf.quants.dequantize((data[e] if len(t.shape) == 3 else data)[:, :INPUTS // block * size], t.tensor_type)


def similarity(a: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
    a, ref = a.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    ar, rr = a @ ref, ref @ ref
    return ar / np.sqrt((a @ a) * rr), ar / rr


def check_plane(job):
    """Bytes against the source, then similarity to the reference and to planes it must not match."""
    base, e, key, begin, rows = job
    trellis, rin, rout, bits = ours_plane(base, e)
    end = begin + (rows or len(F.array(key + ".svh")))
    same = (np.array_equal(trellis, F.array(key + ".trellis")[:, begin // 16:end // 16])
            and rin.tobytes() == F.array(key + ".suh").tobytes()
            and rout.tobytes() == F.array(key + ".svh")[begin:end].tobytes())
    if e != (17 if base.endswith("_exps") else 0):
        return base, e, same, None, None, []
    import torch
    w = TL.dequant(trellis[:INPUTS // 16], torch.from_numpy(rin[:INPUTS].copy()), torch.from_numpy(rout.copy()), bits, "mul1").numpy().T
    corr, slope = similarity(w, ref_plane(base, e))
    return base, e, same, corr, slope, [(b, x, similarity(w, ref_plane(b, x))[0]) for b, x in must_differ(base, e)]


def must_differ(base: str, e: int) -> list:
    blk, _, role = base.rpartition(".")
    if role in ("attn_q", "attn_k", "attn_v"):
        return [(f"{blk}.attn_{c}", 0) for c in "qkv" if not role.endswith(c)]
    if role.endswith("_exps"):
        swap = {"ffn_gate_exps": [(f"{blk}.ffn_up_exps", e)], "ffn_up_exps": [(f"{blk}.ffn_gate_exps", e)]}
        return swap.get(role, []) + [(base, (e + 1) % 288)]
    return []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("ours", type=Path)
    ap.add_argument("reference", type=Path)
    ap.add_argument("--exllamav3", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=24)
    a = ap.parse_args()
    init_args = (a.source, a.ours, a.reference, a.exllamav3)
    init(*init_args)
    failures = []

    def check(name: str, bad: list, total: int):
        print(f"{name}: {total - len(bad)}/{total} {'FAIL' if bad else 'OK'}")
        for b in bad[:20]:
            print("   ", b)
        failures.extend(bad)

    groups = linears()
    used, made = [], []
    for base, (keys, begin, _) in groups.items():
        made += [base + s for s in (".weight", ".rot_in", ".rot_out")]
        if begin == 0:
            used += [k + s for k in keys for s in (".trellis", ".suh", ".svh", ".mul1")]
    plain = []
    for name in F.src:
        m = re.fullmatch(r"model\.language_model\.layers\.(\d+)\.(.*)", name)
        targets = [f"blk.{m[1]}.{t}" for t in OTHERS.get(m[2], [])] if m else TOP.get(name, [])
        if targets:
            used.append(name)
            plain += targets
    made += plain
    skipped = {n for n in F.src if n.startswith("model.visual.")}
    print(f"skipped: {len(skipped)} vision tensors")
    check("source tensors used once", sorted(set(F.src) - skipped - set(used)) + sorted({u for u in used if used.count(u) > 1} if len(used) != len(set(used)) else []), len(F.src) - len(skipped))
    check("GGUF tensors explained", sorted(set(F.ours) ^ set(made)), len(made))

    def shape(t):
        return (t.shape.tolist() + [1] * 4)[:4]
    ref_names = {n for n in F.ref if not n.startswith("blk.45.")}
    ours_names = {n for n in F.ours if not n.endswith((".rot_in", ".rot_out"))}
    check("same tensors as the reference", sorted(ref_names ^ ours_names), len(ref_names))
    check("same shapes as the reference", [n for n in sorted(ref_names & ours_names) if shape(F.ref[n]) != shape(F.ours[n])], len(ref_names))

    jobs = [(base, e, key, begin, rows) for base, (keys, begin, rows) in groups.items() for e, key in enumerate(keys)]
    stats, bytes_bad, value_bad, swaps, swaps_bad, n_value = defaultdict(list), [], [], 0, [], 0
    with ProcessPoolExecutor(a.jobs, initializer=init, initargs=init_args) as pool:
        for base, e, same, corr, slope, others in pool.map(check_plane, jobs, chunksize=4):
            if not same:
                bytes_bad.append(f"{base}[{e}]")
            if corr is None:
                continue
            n_value += 1
            stats[re.sub(r"blk\.\d+\.", "", base), F.ref[base + ".weight"].tensor_type.name].append((corr, slope))
            if not (corr >= 0.9 and 0.9 <= slope <= 1.1):
                value_bad.append(f"{base}[{e}] correlation {corr:.4f} slope {slope:.4f}")
            for b, x, c in others:
                swaps += 1
                if not abs(c) < 0.5:
                    swaps_bad.append(f"{base}[{e}] against {b}[{x}]: {c:.4f}")
    print("role, reference type, planes, correlation min / median, slope min / max")
    for (role, t), v in sorted(stats.items()):
        c, s = np.array(v).T
        print(f"  {role:18} {t:7} {len(v):6} {c.min():.4f} / {np.median(c):.4f}  {s.min():.4f} / {s.max():.4f}")
    check("encoded bytes equal the source", bytes_bad, len(jobs))
    check("values match the reference", value_bad, n_value)
    check("swapped tensors do not match", swaps_bad, swaps)

    bad = []
    f16_source = {t for n, ts in OTHERS.items() for t in ts if F.src.get(f"model.language_model.layers.3.{n}", F.src.get(f"model.language_model.layers.4.{n}"))[2] == "F16"}
    for name in plain:
        x, r = F.ours[name], F.ref[name]
        w, ref = (gguf.quants.dequantize(np.asarray(t.data), t.tensor_type) for t in (x, r))
        err = float(np.sqrt(np.mean((w - ref) ** 2) / np.mean(ref ** 2))) if ref.any() else float(np.abs(w).max())
        if r.tensor_type.name == "F32" and re.sub(r"blk\.\d+\.", "", name) in f16_source:
            err = float(np.abs(w - ref.astype(np.float16).astype(np.float32)).max())  # the source is rounded to F16
        elif name.endswith(".ssm_a") and np.all(np.abs(w - ref) <= np.spacing(np.abs(ref))):
            err = 0  # a logarithm, computed by two versions of a library
        if err > REFERENCE_ERROR[r.tensor_type.name]:
            bad.append(f"{name}: {x.tensor_type.name} against {r.tensor_type.name}, relative error {err:.5f}")
    check("other tensors match the reference", bad, len(plain))

    def value(fields, k):
        return fields[k].contents() if k in fields else None
    keys = sorted(set(F.ours_fields) | set(F.ref_fields))
    bad, differs = [], []
    for k in keys:
        x, r = value(F.ours_fields, k), value(F.ref_fields, k)
        if x == r or (k in METADATA_DEFAULTS and None in (x, r) and METADATA_DEFAULTS[k] in (x, r)):
            continue
        why = next((w for p, w in METADATA_DIFFERS.items() if re.match(p, k)), None)
        if why is None:
            bad.append(f"{k}: {str(x)[:100]} against {str(r)[:100]}")
        else:
            differs.append(f"  {k}: {why}")
    for k in ("attention.head_count_kv", "swiglu_clamp_exp", "swiglu_clamp_shexp"):
        if value(F.ours_fields, "glm5-next." + k) != value(F.ref_fields, "glm5-next." + k)[:45]:
            bad.append(f"{k}: the first 45 entries differ")
    print("metadata that may differ:", *differs, sep="\n")
    check("metadata", bad, len(keys))
    print("FAILED" if failures else "PASSED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
