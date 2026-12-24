# EXL3 trellis weights (GGML_TYPE_EXL3_*), see ggml/src/ggml-exl3.c
# format and the mul1 codebook: ExLlamaV3, Copyright (c) 2025 Turboderp, MIT license
#
# The official tensor `trellis` is int16 [K/16, N/16, 16*bits] (K = in, N = out) in 16x16 tiles.
# GGUF keeps the tile bytes and only changes the tile order to [N/128][K/16][8][tile], so that a ggml
# tensor ne = [K, N(, E)] has the usual row stride K*bits/8 at 128-row boundaries.

from __future__ import annotations

import numpy as np

from .constants import GGMLQuantizationType

QTYPE_BY_TILE_WORDS: dict[int, GGMLQuantizationType] = {
    40: GGMLQuantizationType.EXL3_M2H,
    80: GGMLQuantizationType.EXL3_M5,
    96: GGMLQuantizationType.EXL3_M6,
}


def to_ggml(trellis: np.ndarray) -> np.ndarray:
    """Official [K/16, N/16, words] int16 -> GGUF bytes uint8 [N, K*bits/8]."""
    kt, nt, words = trellis.shape
    if trellis.dtype != np.int16 or kt % 8 != 0 or nt % 8 != 0 or words not in QTYPE_BY_TILE_WORDS:
        raise ValueError(f"unsupported EXL3 trellis {trellis.dtype} {trellis.shape}")
    t = np.ascontiguousarray(trellis.reshape(kt, nt // 8, 8, words).swapaxes(0, 1))
    return t.view(np.uint8).reshape(nt * 16, kt * words // 8)


def decode_raw(data: np.ndarray, qtype: GGMLQuantizationType, k: int, n: int) -> np.ndarray:
    """Codebook values of GGUF bytes, without the Hadamard transforms and scales: fp16 [N, K]."""
    words = next(w for w, t in QTYPE_BY_TILE_WORDS.items() if t == qtype)
    tiles = data.reshape(n // 128, k // 16, 8, words * 2).view("<u4").astype(np.uint64)
    p = np.arange(256)
    start = ((((p + 1) * (words // 8)) >> 1) - 16) % (words * 16)
    lo = start // 32
    window = (tiles[..., lo] << np.uint64(32)) | tiles[..., (lo + 1) % (words // 2)]
    states = (window >> (48 - start % 32).astype(np.uint64)) & np.uint64(0xffff)
    x = (states * np.uint64(0x83DCD12D)) & np.uint64(0xffffffff)
    s = sum((x >> np.uint64(b)) & np.uint64(255) for b in (0, 8, 16, 24))
    k_inv, k_bias = np.array([0x1eee, 0xc931], dtype=np.uint16).view(np.float16).astype(np.float32)
    values = ((1024 + s).astype(np.float32) * k_inv + k_bias).astype(np.float16)
    # ring position of tile element (r = input, c = output)
    r, c = np.meshgrid(np.arange(16), np.arange(16), indexing="ij")
    pos = ((c % 8) * 4 + (r % 8) // 2) * 8 + r % 2 + (r >= 8) * 2 + (c >= 8) * 4
    return values[..., pos].transpose(0, 2, 4, 1, 3).reshape(n, k)  # [n128, kt, 8, r, c] -> [n128, 8, c, kt, r]
