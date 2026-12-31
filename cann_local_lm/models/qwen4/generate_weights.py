#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Self-contained AutoRound weight repacker for Qwen4-35B-A3B Kirin X90 Single-OMC.

Consumes `prepare.py` output (`g128/index.json` + `source/model-fp8-ple*`, strictly aligned with
`ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound`) and emits Kirin X90 runtime/compiler weight banks:
  - Token Embedding (`embeddings.bin`, optional lossless EL12 `embeddings.lut12.bin`): FP16
  - PLE N-gram table (`ple_fp8.bin` + `ple_meta.json`): FP8 (`float8_e4m3fn`, 128 B/row)
  - 40L Routed MoE + GDN/QSA projections: W4A8 G=128 symmetric [-8, 7] FRACTAL_Z + FP32 scale
  - MTP3 Draft Routed MoE (1L): W4A8 G=32 symmetric [-8, 7] FRACTAL_Z + FP32 scale
  - PLE projections / Shared Expert / QSA indexer / lm_head / MTP non-expert / Router: FP16
  - KV Cache runtime contract: K8/V8 with packed FP32 scale
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Iterable
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
from typing import Any

import numpy as np

PLE_PREFIX = "model.language_model.layers.1.ple.ple_embedding."
PLE_TABLE = PLE_PREFIX + "ngram_embedding."
DEFAULT_MTP_SHORTLIST_SIZE = 32768
MTP_SHORTLIST_ALIGN = 512

AUTOROUND_PROFILE: dict[str, Any] = {
    "name": "autoround_strict",
    "reference": "ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound",
    "embedding": {"scheme": "FP16", "optional_lut12": True},
    "ple_ngram": {"scheme": "FP8_E4M3FN", "row_bytes": 128, "cpu_lut_bytes": 512},
    "ple_projections": "FP16",
    "router": "FP16",
    "routed_moe": {
        "scheme": "W4A8",
        "group_size": 128,
        "symmetric_range": [-8, 7],
        "scale_dtype": "FP32",
    },
    "mtp_routed_moe": {
        "scheme": "W4A8",
        "group_size": 32,
        "symmetric_range": [-8, 7],
        "scale_dtype": "FP32",
    },
    "shared_expert": {"scheme": "FP16"},
    "qkv_dense": {
        "scheme": "W4A8",
        "group_size": 128,
        "symmetric_range": [-8, 7],
        "scale_dtype": "UINT64_PACKED",
    },
    "non_qkv_dense": {
        "scheme": "W4A8",
        "group_size": 128,
        "symmetric_range": [-8, 7],
        "scale_dtype": "UINT64_PACKED",
    },
    "index_qk_proj": {"scheme": "FP16"},
    "mtp_non_expert": {"scheme": "FP16"},
    "lm_head": {"scheme": "FP16"},
    "kv_cache": {"scheme": "K8V8", "scale_dtype": "FP32"},
}

BF16_DIRECT_PROFILE: dict[str, Any] = {
    "name": "bf16_direct_zero_g128",
    "reference": "Qwen/Qwen4-35B-A3B + ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
    "embedding": {"scheme": "FP16", "optional_lut12": True},
    "ple_ngram": {
        "scheme": "FP8_E4M3FN",
        "row_bytes": 128,
        "cpu_lut_bytes": 512,
        "source": "BF16_GLOBAL_AMAX_DIV_448",
    },
    "mtp_routed_moe": {
        "scheme": "W4A8",
        "group_size": 32,
        "symmetric_range": [-8, 7],
        "scale_dtype": "FP32",
        "mse_grid": 50,
    },
    "mtp_non_expert": {"scheme": "FP16"},
}


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_manifest(out_dir: Path, prehashed: dict[str, str] | None = None) -> Path:
    manifest = out_dir / "MANIFEST.sha256"
    known = prehashed or {}
    lines = []
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != manifest.name:
            rel = p.relative_to(out_dir).as_posix()
            digest = known[rel] if rel in known else sha256_file(p)
            lines.append(f"{digest}  {rel}")
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def _read_st_header(path: Path) -> tuple[int, int, dict[str, Any]]:
    with path.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        (hlen,) = struct.unpack("<Q", prefix)
        size = path.stat().st_size
        if not 0 < hlen <= min(size - 8, 100_000_000):
            raise ValueError(f"Invalid safetensors header in {path}")
        raw_header = f.read(hlen)
        if len(raw_header) != hlen:
            raise ValueError(f"Truncated safetensors header body in {path}")
        return hlen + 8, size, json.loads(raw_header)


def emit_ple_fp8(
    root_dir: Path, weight_map: dict[str, str], cfg: dict[str, Any], out_dir: Path
) -> str:
    """Stream raw FP8 E4M3FN PLE shards in numeric order into ple_fp8.bin + ple_meta.json."""
    tc = cfg["text_config"]
    parts_n = int(tc["split_ngram_parts"])
    geometry = (
        int(tc["ngram_size"]),
        int(tc["heads_per_ngram"]),
        int(tc["ple_embed_dim"]),
        list(tc["ple_layer_ids"]),
        parts_n,
    )
    if geometry != (3, 8, 2048, [2], 128):
        raise ValueError(f"Unexpected Qwen4 PLE geometry: {geometry}")

    headers: dict[str, tuple[int, int, dict[str, Any]]] = {}

    def span(name: str) -> tuple[Path, int, int, str, tuple[int, ...]]:
        rel = weight_map[name]
        p = root_dir / rel
        if rel not in headers:
            headers[rel] = _read_st_header(p)
        pay, sz, hdr = headers[rel]
        entry = hdr[name]
        start, stop = entry["data_offsets"]
        if not 0 <= start < stop <= sz - pay:
            raise ValueError(f"Invalid safetensors span for {name} in {p}")
        return p, pay + start, stop - start, entry["dtype"], tuple(entry["shape"])

    def i64_vec(name: str, count: int) -> list[int]:
        p, off, sz, dt, sh = span(PLE_PREFIX + name)
        if (dt, sh, sz) != ("I64", (count,), count * 8):
            raise ValueError(
                f"Unexpected PLE integer tensor {name}: dtype={dt}, shape={sh}, bytes={sz}"
            )
        with p.open("rb") as f:
            f.seek(off)
            raw = f.read(sz)
        if len(raw) != sz:
            raise ValueError(f"Truncated PLE integer tensor {name} in {p}")
        return list(struct.unpack(f"<{count}q", raw))

    mult = i64_vec("layer_multipliers", 3)
    vocab_sizes = i64_vec("ngram_heads_vocab_sizes", 16)
    offsets = i64_vec("ngram_heads_offsets", 16)
    if not (
        all(v > 0 for v in vocab_sizes)
        and all(m > 0 for m in mult)
        and all(o >= 0 for o in offsets)
    ):
        raise ValueError("Invalid PLE multipliers, offsets, or head vocab sizes")
    max_rows = max(o + v for o, v in zip(offsets, vocab_sizes, strict=True))

    shards = [span(f"{PLE_TABLE}shard_{i}.weight") for i in range(parts_n)]
    rps = shards[0][4][0]
    if rps <= 0 or any(
        (dt, sh, sz) != ("F8_E4M3", (rps, 128), rps * 128)
        for _, _, sz, dt, sh in shards
    ):
        raise ValueError("Unexpected PLE FP8 shard dtype, shape, or size")
    padded_rows = rps * parts_n
    if not max_rows <= padded_rows < (1 << 32):
        raise ValueError(
            f"Invalid PLE padded_rows={padded_rows} for max_rows={max_rows}"
        )
    if "make_ngram_vocab_size_divisible_by" in tc:
        divider = int(tc["make_ngram_vocab_size_divisible_by"])
        expected_padded = (
            (max_rows + divider - 1) // divider * divider if divider > 0 else -1
        )
        if divider <= 0 or padded_rows != expected_padded:
            raise ValueError(
                f"Unexpected PLE padded_rows={padded_rows}, expected {expected_padded}"
            )

    scale = 1.0
    scale_key = PLE_TABLE + "weight_scale"
    if scale_key in weight_map:
        p, off, sz, dt, sh = span(scale_key)
        expected_sz = {"BF16": 2, "F16": 2, "F32": 4}.get(dt)
        if expected_sz is None:
            raise ValueError(f"Unsupported PLE weight_scale dtype={dt}")
        if sh not in ((), (1,)) or sz != expected_sz:
            raise ValueError(
                f"Unexpected PLE weight_scale shape={sh}, bytes={sz} for dtype={dt}"
            )
        with p.open("rb") as f:
            f.seek(off)
            raw = f.read(sz)
        if len(raw) != sz:
            raise ValueError(f"Truncated PLE weight_scale in {p}")
        if dt == "BF16":
            (scale,) = struct.unpack("<f", b"\x00\x00" + raw)
        elif dt == "F16":
            scale = float(np.frombuffer(raw, dtype="<f2")[0])
        else:
            (scale,) = struct.unpack("<f", raw)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"Invalid PLE weight_scale={scale}")

    buf = memoryview(bytearray(8 * 1024 * 1024))
    h = sha256()
    bin_path = out_dir / "ple_fp8.bin"
    with bin_path.open("wb") as dst:
        for p, off, sz, _, _ in shards:
            with p.open("rb") as src:
                src.seek(off)
                rem = sz
                while rem:
                    n = src.readinto(buf[: min(rem, len(buf))])
                    if not n:
                        raise ValueError(f"Truncated PLE shard {p}")
                    chunk = buf[:n]
                    dst.write(chunk)
                    h.update(chunk)
                    rem -= n
        total_bytes = dst.tell()

    eos = tc.get("eos_token_id", cfg.get("eos_token_id"))
    if isinstance(eos, list):
        eos = eos[0]
    if eos is None or int(eos) < 0:
        raise ValueError(f"Invalid eos_token_id={eos!r} in config.json")

    digest = h.hexdigest()
    meta = {
        "dtype": "float8_e4m3fn",
        "row_bytes": 128,
        "rows": padded_rows,
        "max_rows": max_rows,
        "eos_token_id": int(eos),
        "layer_multipliers": mult,
        "ngram_heads_offsets": offsets,
        "ngram_heads_vocab_sizes": vocab_sizes,
        "weight_scale": float(scale),
        "bytes": total_bytes,
        "sha256": digest,
    }
    (out_dir / "ple_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return digest


def pack_embeddings_lut12(emb_fp16: np.ndarray, out_path: Path) -> dict[str, Any]:
    """Lossless 12-bit LUT compression for FP16 embedding tables ("EL12" single-file format)."""
    u16 = np.ascontiguousarray(emb_fp16, dtype="<u2")
    if u16.ndim != 2 or (u16.shape[1] & 1) != 0:
        raise ValueError(
            f"LUT12 requires 2D even-width FP16 table, got shape={u16.shape}"
        )
    vocab, hidden = u16.shape
    present = np.zeros(65536, dtype=bool)
    for start in range(0, vocab, 2048):
        present[u16[start : start + 2048]] = True
    lut = np.flatnonzero(present).astype("<u2")
    if len(lut) > 4096:
        raise ValueError(
            f"Embedding table has {len(lut)} unique FP16 values (> 4096 LUT12 limit)"
        )
    inv = np.zeros(65536, dtype="<u2")
    inv[lut] = np.arange(len(lut), dtype="<u2")
    lut_padded = np.pad(lut, (0, 4096 - len(lut))).astype("<u2")
    header = struct.pack("<4s7I", b"EL12", 1, vocab, hidden, len(lut), 0, 0, 0)
    lut_bytes = lut_padded.tobytes()
    h = sha256()
    with out_path.open("wb") as f:
        f.write(header)
        h.update(header)
        f.write(lut_bytes)
        h.update(lut_bytes)
        for start in range(0, vocab, 1024):
            idx = inv[u16[start : start + 1024]]
            i0 = idx[:, 0::2]
            i1 = idx[:, 1::2]
            b0 = (i0 & 0xFF).astype(np.uint8)
            b1 = (((i0 >> 8) & 0x0F) | ((i1 & 0x0F) << 4)).astype(np.uint8)
            b2 = (i1 >> 4).astype(np.uint8)
            packed_bytes = np.ascontiguousarray(
                np.stack((b0, b1, b2), axis=-1)
            ).tobytes()
            f.write(packed_bytes)
            h.update(packed_bytes)
        total_bytes = f.tell()
    return {
        "file": out_path.name,
        "vocab": vocab,
        "hidden": hidden,
        "unique_fp16": int(len(lut)),
        "bytes": total_bytes,
        "sha256": h.hexdigest(),
    }


def repack_s4_to_x90_fractal_z(
    weight_s4: np.ndarray, weight_scale: np.ndarray, group: int
) -> tuple[np.ndarray, np.ndarray]:
    """Repack prepare.py two's-complement uint8 [N, K//2] + FP16/FP32 scale [N, K//group] to X90 FRACTAL_Z + FP32 [K//group, N]."""
    u8 = np.ascontiguousarray(weight_s4, dtype=np.uint8)
    if u8.ndim != 2:
        raise ValueError(f"Expected 2D weight_s4 [N, K//2], got {u8.shape}")
    n, k2 = u8.shape
    k = k2 * 2
    if n % 16 != 0 or k % 64 != 0 or k % group != 0:
        raise ValueError(
            f"X90 FRACTAL_Z requires N%16==0, K%64==0, K%group==0, got N={n}, K={k}, group={group}"
        )
    fz = np.ascontiguousarray(
        u8.reshape(n // 16, 16, k // 64, 32).transpose(2, 0, 1, 3), dtype=np.uint8
    )
    scales = np.ascontiguousarray(np.asarray(weight_scale, dtype="<f4").T, dtype="<f4")
    if scales.shape != (k // group, n):
        raise ValueError(f"Expected scale shape {(k // group, n)}, got {scales.shape}")
    return fz, scales


def repack_mtp_packed_to_x90_fractal_z(
    weight_packed: np.ndarray, weight_scale: np.ndarray, group: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Convert prepare.py MTP offset-binary int32 [N, K//8] via (^ 0x88) to two's-complement X90 FRACTAL_Z (G=32)."""
    u32 = np.ascontiguousarray(weight_packed, dtype="<u4")
    if u32.ndim != 2:
        raise ValueError(f"Expected 2D weight_packed [N, K//8], got {u32.shape}")
    n, k8 = u32.shape
    twos = np.bitwise_xor(u32.view(np.uint8).reshape(n, k8 * 4), np.uint8(0x88))
    return repack_s4_to_x90_fractal_z(twos, weight_scale, group=group)


def discover_hf_weight_map(hf_dir: Path) -> dict[str, str]:
    """Load model.safetensors.index.json or scan *.safetensors headers in an HF checkpoint directory."""
    idx_path = hf_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        obj = json.loads(idx_path.read_text(encoding="utf-8"))
        wm = obj.get("weight_map")
        if isinstance(wm, dict) and wm:
            return {str(k): str(v) for k, v in wm.items()}
    single = hf_dir / "model.safetensors"
    shards = [single] if single.is_file() else sorted(hf_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(
            f"No model.safetensors.index.json or *.safetensors found in {hf_dir}"
        )
    wm_out: dict[str, str] = {}
    for sp in shards:
        _, _, hdr = _read_st_header(sp)
        for key in hdr:
            if key != "__metadata__":
                wm_out[key] = sp.name
    return wm_out


def quantize_mtp_w4_g32_matrix(
    w_bf16: Any,
    group: int = 32,
    grid: int = 100,
    maxshrink: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize a 2D BF16 MTP expert matrix [N, K] via 50-step MSE shrink (G=32, [-8, 7]) to X90 FRACTAL_Z + FP32 scale."""
    import torch

    w = w_bf16 if isinstance(w_bf16, torch.Tensor) else torch.as_tensor(w_bf16)
    if w.ndim != 2:
        raise ValueError(
            f"Expected 2D MTP expert matrix [N, K], got shape={tuple(w.shape)}"
        )
    o, i = int(w.shape[0]), int(w.shape[1])
    if o % 16 != 0 or i % 64 != 0 or i % group != 0:
        raise ValueError(
            f"MTP W4 FRACTAL_Z requires N%16==0, K%64==0, K%group==0, got N={o}, K={i}, group={group}"
        )
    x = w.reshape(o, i // group, group).float()
    amax = x.abs().amax(-1)
    best = torch.full_like(amax, float("inf"))
    bs = torch.zeros_like(amax)
    steps = int(maxshrink * grid)
    for k in range(steps):
        s = ((1.0 - k / grid) * amax / 7.0).to(torch.bfloat16).float().clamp_min(1e-8)
        err = (
            ((x / s[..., None]).round().clamp(-8, 7) * s[..., None] - x).pow(2).sum(-1)
        )
        m = err < best
        best = torch.where(m, err, best)
        bs = torch.where(m, s, bs)
    s_bf16 = bs.to(torch.bfloat16)
    q = (
        (x / s_bf16.float()[..., None])
        .round()
        .clamp(-8, 7)
        .reshape(o, i)
        .to(torch.int8)
        .cpu()
        .numpy()
    )
    twos = (q[:, 0::2].astype(np.uint8) & 0x0F) | (
        (q[:, 1::2].astype(np.uint8) & 0x0F) << 4
    )
    sc_f16 = s_bf16.half().cpu().numpy()
    return repack_s4_to_x90_fractal_z(twos, sc_f16, group=group)


def emit_embeddings_from_hf(
    hf_dir: Path,
    weight_map: dict[str, str],
    out_dir: Path,
    *,
    embed_lut12: bool = False,
) -> dict[str, str]:
    """Convert embed_tokens.weight (BF16/F16/F32) directly from HF checkpoint to FP16 embeddings.bin (+ optional LUT12)."""
    import torch

    emb_key = "model.language_model.embed_tokens.weight"
    if emb_key not in weight_map:
        raise KeyError(f"Missing {emb_key} in {hf_dir}")
    shard_path = hf_dir / weight_map[emb_key]
    pay, sz, hdr = _read_st_header(shard_path)
    entry = hdr[emb_key]
    start, stop = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
    if not 0 <= start < stop <= sz - pay:
        raise ValueError(f"Invalid safetensors span for {emb_key} in {shard_path}")
    dt = entry["dtype"]
    shape = tuple(int(x) for x in entry["shape"])
    dtype_map = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    if dt not in dtype_map:
        raise ValueError(f"Unsupported {emb_key} dtype={dt}")
    with shard_path.open("rb") as f:
        f.seek(pay + start)
        raw = f.read(stop - start)
    if len(raw) != stop - start:
        raise ValueError(f"Truncated {emb_key} in {shard_path}")
    emb_t = torch.frombuffer(bytearray(raw), dtype=dtype_map[dt]).reshape(shape).half()
    emb = np.ascontiguousarray(emb_t.numpy(), dtype="<f2")
    del raw, emb_t
    emb_bytes = emb.tobytes()
    (out_dir / "embeddings.bin").write_bytes(emb_bytes)
    hashes = {"embeddings.bin": sha256(emb_bytes).hexdigest()}
    del emb_bytes
    if embed_lut12:
        lut_info = pack_embeddings_lut12(
            emb.view("<u2"), out_dir / "embeddings.lut12.bin"
        )
        hashes["embeddings.lut12.bin"] = lut_info["sha256"]
    return hashes


def emit_ple_fp8_from_bf16(
    bf16_dir: Path,
    weight_map: dict[str, str],
    cfg: dict[str, Any],
    out_dir: Path,
) -> str:
    """Quantize BF16 PLE ngram_embedding shards directly to FP8 E4M3FN ple_fp8.bin + ple_meta.json (streaming, bit-exact)."""
    import torch

    tc = cfg["text_config"]
    parts_n = int(tc["split_ngram_parts"])
    geometry = (
        int(tc["ngram_size"]),
        int(tc["heads_per_ngram"]),
        int(tc["ple_embed_dim"]),
        list(tc["ple_layer_ids"]),
        parts_n,
    )
    if geometry != (3, 8, 2048, [2], 128):
        raise ValueError(f"Unexpected Qwen4 PLE geometry: {geometry}")

    headers: dict[str, tuple[int, int, dict[str, Any]]] = {}

    def span(name: str) -> tuple[Path, int, int, str, tuple[int, ...]]:
        rel = weight_map[name]
        p = bf16_dir / rel
        if rel not in headers:
            headers[rel] = _read_st_header(p)
        pay, sz, hdr = headers[rel]
        entry = hdr[name]
        start, stop = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        if not 0 <= start < stop <= sz - pay:
            raise ValueError(f"Invalid safetensors span for {name} in {p}")
        return (
            p,
            pay + start,
            stop - start,
            entry["dtype"],
            tuple(int(x) for x in entry["shape"]),
        )

    shards = [span(f"{PLE_TABLE}shard_{i}.weight") for i in range(parts_n)]
    first_dt = shards[0][3]
    if first_dt == "F8_E4M3":
        return emit_ple_fp8(bf16_dir, weight_map, cfg, out_dir)
    if first_dt != "BF16":
        raise ValueError(
            f"Unsupported PLE shard dtype={first_dt}; expected BF16 or F8_E4M3"
        )

    def i64_vec(name: str, count: int) -> list[int]:
        p, off, sz, dt, sh = span(PLE_PREFIX + name)
        if (dt, sh, sz) != ("I64", (count,), count * 8):
            raise ValueError(
                f"Unexpected PLE integer tensor {name}: dtype={dt}, shape={sh}, bytes={sz}"
            )
        with p.open("rb") as f:
            f.seek(off)
            raw = f.read(sz)
        if len(raw) != sz:
            raise ValueError(f"Truncated PLE integer tensor {name} in {p}")
        return list(struct.unpack(f"<{count}q", raw))

    mult = i64_vec("layer_multipliers", 3)
    vocab_sizes = i64_vec("ngram_heads_vocab_sizes", 16)
    offsets = i64_vec("ngram_heads_offsets", 16)
    if not (
        all(v > 0 for v in vocab_sizes)
        and all(m > 0 for m in mult)
        and all(o >= 0 for o in offsets)
    ):
        raise ValueError("Invalid PLE multipliers, offsets, or head vocab sizes")
    max_rows = max(o + v for o, v in zip(offsets, vocab_sizes, strict=True))

    rps = shards[0][4][0]
    if rps <= 0 or any(
        (dt, sh, sz) != ("BF16", (rps, 128), rps * 128 * 2)
        for _, _, sz, dt, sh in shards
    ):
        raise ValueError("Unexpected PLE BF16 shard dtype, shape, or size")
    padded_rows = rps * parts_n
    if not max_rows <= padded_rows < (1 << 32):
        raise ValueError(
            f"Invalid PLE padded_rows={padded_rows} for max_rows={max_rows}"
        )
    if "make_ngram_vocab_size_divisible_by" in tc:
        divider = int(tc["make_ngram_vocab_size_divisible_by"])
        expected_padded = (
            (max_rows + divider - 1) // divider * divider if divider > 0 else -1
        )
        if divider <= 0 or padded_rows != expected_padded:
            raise ValueError(
                f"Unexpected PLE padded_rows={padded_rows}, expected {expected_padded}"
            )

    # Pass 1: Sequential per-file streaming scan for exact global BF16 absmax (< 64 MiB peak RAM).
    chunk_bytes = 32 * 1024 * 1024  # 16M BF16 elements per read
    by_file: dict[Path, list[tuple[int, int]]] = {}
    for p, off, sz, _, _ in shards:
        by_file.setdefault(p, []).append((off, sz))
    global_amax = 0.0
    for p in sorted(by_file):
        spans_sorted = sorted(by_file[p], key=lambda item: item[0])
        with p.open("rb") as src:
            for off, sz in spans_sorted:
                src.seek(off)
                rem = sz
                while rem > 0:
                    raw = src.read(min(rem, chunk_bytes))
                    if not raw:
                        raise ValueError(f"Truncated PLE BF16 shard {p}")
                    t_bf = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                    cur_max = float(t_bf.abs().max().item())
                    if cur_max > global_amax:
                        global_amax = cur_max
                    rem -= len(raw)

    w_scale_bf16 = (
        torch.tensor(global_amax / 448.0, dtype=torch.bfloat16)
        if global_amax > 0.0
        else torch.tensor(1.0, dtype=torch.bfloat16)
    )
    scale = float(w_scale_bf16.item())
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"Invalid computed PLE weight_scale={scale}")

    # Pass 2: Stream shards 0..127 in numeric order, quantizing via exact BF16 division (bf16 / w_scale_bf16) -> E4M3FN.
    h = sha256()
    bin_path = out_dir / "ple_fp8.bin"
    with bin_path.open("wb") as dst:
        for p, off, sz, _, _ in shards:
            with p.open("rb") as src:
                src.seek(off)
                rem = sz
                while rem > 0:
                    raw = src.read(min(rem, chunk_bytes))
                    if not raw:
                        raise ValueError(f"Truncated PLE BF16 shard {p}")
                    t_bf = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                    fp8_bytes = (
                        (t_bf / w_scale_bf16)
                        .clamp(-448.0, 448.0)
                        .to(torch.float8_e4m3fn)
                        .view(torch.uint8)
                        .numpy()
                        .tobytes()
                    )
                    dst.write(fp8_bytes)
                    h.update(fp8_bytes)
                    rem -= len(raw)
        total_bytes = dst.tell()

    eos = tc.get("eos_token_id", cfg.get("eos_token_id"))
    if isinstance(eos, list):
        eos = eos[0]
    if eos is None or int(eos) < 0:
        raise ValueError(f"Invalid eos_token_id={eos!r} in config.json")

    digest = h.hexdigest()
    meta = {
        "dtype": "float8_e4m3fn",
        "row_bytes": 128,
        "rows": padded_rows,
        "max_rows": max_rows,
        "eos_token_id": int(eos),
        "layer_multipliers": mult,
        "ngram_heads_offsets": offsets,
        "ngram_heads_vocab_sizes": vocab_sizes,
        "weight_scale": float(scale),
        "bytes": total_bytes,
        "sha256": digest,
    }
    (out_dir / "ple_meta.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    return digest


def emit_mtp_w4_g32_from_bf16(
    bf16_dir: Path,
    weight_map: dict[str, str],
    out_dir: Path,
    *,
    group: int = 32,
) -> tuple[str, list[dict[str, Any]]]:
    """Quantize BF16 mtp.layers.*.mlp.experts.{gate_up_proj,down_proj} to g128_x90_w4_fz.{bin,json} (W4A8 G=32)."""
    import torch

    gu_keys = sorted(
        k
        for k in weight_map
        if k.startswith("mtp.") and k.endswith(".mlp.experts.gate_up_proj")
    )
    if not gu_keys:
        raise KeyError(f"No mtp.*.mlp.experts.gate_up_proj found in {bf16_dir}")

    headers: dict[str, tuple[int, int, dict[str, Any]]] = {}

    def load_bf16_3d(name: str) -> torch.Tensor:
        rel = weight_map[name]
        p = bf16_dir / rel
        if rel not in headers:
            headers[rel] = _read_st_header(p)
        pay, sz, hdr = headers[rel]
        entry = hdr[name]
        start, stop = int(entry["data_offsets"][0]), int(entry["data_offsets"][1])
        if not 0 <= start < stop <= sz - pay:
            raise ValueError(f"Invalid safetensors span for {name} in {p}")
        dt = entry["dtype"]
        shape = tuple(int(x) for x in entry["shape"])
        dtype_map = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
        if dt not in dtype_map or len(shape) != 3:
            raise ValueError(
                f"Unexpected MTP expert tensor {name}: dtype={dt}, shape={shape}"
            )
        with p.open("rb") as f:
            f.seek(pay + start)
            raw = f.read(stop - start)
        if len(raw) != stop - start:
            raise ValueError(f"Truncated {name} in {p}")
        return (
            torch.frombuffer(bytearray(raw), dtype=dtype_map[dt])
            .reshape(shape)
            .to(torch.bfloat16)
        )

    bank_path = out_dir / "g128_x90_w4_fz.bin"
    bank_hash = sha256()
    records: list[dict[str, Any]] = []

    with bank_path.open("wb") as bank:
        for gk in gu_keys:
            prefix = gk[: -len("gate_up_proj")]
            dk = prefix + "down_proj"
            gu = load_bf16_3d(gk)
            dn = load_bf16_3d(dk)
            num_experts = int(gu.shape[0])
            half_h = int(gu.shape[1]) // 2
            k_gu, n_dn, k_dn = int(gu.shape[2]), int(dn.shape[1]), int(dn.shape[2])
            step = min(32, num_experts)
            for e0 in range(0, num_experts, step):
                e1 = min(e0 + step, num_experts)
                cnt = e1 - e0
                dn_fz, dn_sc = quantize_mtp_w4_g32_matrix(
                    dn[e0:e1].reshape(cnt * n_dn, k_dn), group=group
                )
                gp_fz, gp_sc = quantize_mtp_w4_g32_matrix(
                    gu[e0:e1, :half_h].reshape(cnt * half_h, k_gu), group=group
                )
                up_fz, up_sc = quantize_mtp_w4_g32_matrix(
                    gu[e0:e1, half_h:].reshape(cnt * half_h, k_gu), group=group
                )
                dn_fz = dn_fz.reshape(k_dn // 64, cnt, n_dn // 16, 16, 32)
                dn_sc = dn_sc.reshape(k_dn // group, cnt, n_dn)
                gp_fz = gp_fz.reshape(k_gu // 64, cnt, half_h // 16, 16, 32)
                gp_sc = gp_sc.reshape(k_gu // group, cnt, half_h)
                up_fz = up_fz.reshape(k_gu // 64, cnt, half_h // 16, 16, 32)
                up_sc = up_sc.reshape(k_gu // group, cnt, half_h)
                for bi, e in enumerate(range(e0, e1)):
                    for proj_name, fz_e, sc_e in (
                        (
                            "down_proj",
                            np.ascontiguousarray(dn_fz[:, bi]),
                            np.ascontiguousarray(dn_sc[:, bi]),
                        ),
                        (
                            "gate_proj",
                            np.ascontiguousarray(gp_fz[:, bi]),
                            np.ascontiguousarray(gp_sc[:, bi]),
                        ),
                        (
                            "up_proj",
                            np.ascontiguousarray(up_fz[:, bi]),
                            np.ascontiguousarray(up_sc[:, bi]),
                        ),
                    ):
                        p_off = bank.tell()
                        p_bytes = fz_e.tobytes()
                        bank.write(p_bytes)
                        bank_hash.update(p_bytes)
                        s_off = bank.tell()
                        s_bytes = sc_e.tobytes()
                        bank.write(s_bytes)
                        bank_hash.update(s_bytes)
                        records.append(
                            {
                                "name": f"{prefix}{e}.{proj_name}.weight_packed",
                                "group": group,
                                "fz_shape": list(fz_e.shape),
                                "p_off": p_off,
                                "p_bytes": len(p_bytes),
                                "s_off": s_off,
                                "s_bytes": len(s_bytes),
                            }
                        )
            del gu, dn

    digest = bank_hash.hexdigest()
    (out_dir / "g128_x90_w4_fz.json").write_text(
        json.dumps({"bank": bank_path.name, "tensors": records}, indent=2) + "\n",
        encoding="utf-8",
    )
    return digest, records


def convert_from_bf16(
    bf16_dir: Path,
    out_dir: Path,
    *,
    embed_lut12: bool = False,
    skip_ple_fp8: bool = False,
    skip_embeddings: bool = False,
    skip_mtp: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Zero-G128 direct conversion from official BF16 HF checkpoint -> embeddings.bin + ple_fp8.bin + MTP W4 G=32 bank."""
    bf16_dir = bf16_dir.resolve()
    cfg_path = bf16_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {bf16_dir}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    weight_map = discover_hf_weight_map(bf16_dir)
    mtp_gu_keys = sorted(
        k
        for k in weight_map
        if k.startswith("mtp.") and k.endswith(".mlp.experts.gate_up_proj")
    )
    ple_shard_count = sum(
        1
        for k in weight_map
        if k.startswith(PLE_TABLE + "shard_") and k.endswith(".weight")
    )
    summary: dict[str, Any] = {
        "bf16_dir": str(bf16_dir),
        "output": str(out_dir),
        "total_tensors": len(weight_map),
        "has_embed_tokens": "model.language_model.embed_tokens.weight" in weight_map,
        "ple_shards": ple_shard_count,
        "mtp_expert_layers": len(mtp_gu_keys),
        "skip_embeddings": skip_embeddings,
        "skip_ple_fp8": skip_ple_fp8,
        "skip_mtp": skip_mtp,
    }
    if dry_run:
        print(json.dumps(summary, indent=2))
        return summary

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "quant_profile.json").write_text(
        json.dumps(BF16_DIRECT_PROFILE, indent=2) + "\n", encoding="utf-8"
    )
    prehashed: dict[str, str] = {}

    if not skip_embeddings and "model.language_model.embed_tokens.weight" in weight_map:
        prehashed.update(
            emit_embeddings_from_hf(
                bf16_dir, weight_map, out_dir, embed_lut12=embed_lut12
            )
        )

    if not skip_ple_fp8:
        prehashed["ple_fp8.bin"] = emit_ple_fp8_from_bf16(
            bf16_dir, weight_map, cfg, out_dir
        )

    if not skip_mtp:
        digest, records = emit_mtp_w4_g32_from_bf16(
            bf16_dir, weight_map, out_dir, group=32
        )
        prehashed["g128_x90_w4_fz.bin"] = digest
        summary["mtp_w4_g32_records"] = len(records)

    write_manifest(out_dir, prehashed=prehashed)
    return summary


def build_mtp_shortlist(
    tokenizer_path: Path,
    size: int = DEFAULT_MTP_SHORTLIST_SIZE,
    *,
    vocab_size: int | None = None,
    extra_ids: Iterable[int] = (),
    align: int = MTP_SHORTLIST_ALIGN,
) -> np.ndarray:
    """Build a deterministic, sorted int32 MTP3 draft shortlist from tokenizer.json.

    Priority order:
      1. Explicit anchor IDs (e.g. bos/eos/pad) and all tokenizer added/special tokens.
      2. Base byte tokens [0, 256) (ASCII, digits, JSON/code punctuation, UTF-8 byte fallback).
      3. Remaining BPE vocabulary tokens ordered by BPE merge rank (pretraining frequency),
         falling back to ascending token ID for tokens without an explicit merge entry.

    The returned IDs are strictly increasing int32 (<i4), unique, < vocab_size, and aligned
    to `align` (default 512 for LmHeadFp16LocalLM & LogitsArgmaxLocalLM).
    """
    if align <= 0:
        raise ValueError(f"Shortlist alignment must be > 0, got {align}")
    tok = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    model = tok.get("model")
    vocab = model.get("vocab") if isinstance(model, dict) else None
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError(f"Tokenizer missing non-empty model.vocab: {tokenizer_path}")
    added_tokens = tok.get("added_tokens") or []
    merges = model.get("merges") or []

    max_id = max(int(v) for v in vocab.values())
    for entry in added_tokens:
        if isinstance(entry, dict) and isinstance(entry.get("id"), int):
            max_id = max(max_id, entry["id"])
    eff_vocab = (
        int(vocab_size) if vocab_size is not None else max(max_id + 1, len(vocab))
    )
    if not (0 < size < eff_vocab) or (size % align) != 0:
        raise ValueError(
            f"Shortlist size must satisfy 0 < size < vocab_size ({eff_vocab}) and size % {align} == 0, got {size}"
        )

    selected: list[int] = []
    seen: set[int] = set()

    def add_id(tid: int) -> bool:
        if len(selected) >= size:
            return False
        if 0 <= tid < eff_vocab and tid not in seen:
            seen.add(tid)
            selected.append(tid)
        return len(selected) < size

    # Tier 1: explicit anchors + tokenizer added/special tokens (EOS, <|im_end|>, </think>, <tool_call>, ...).
    for tid in sorted({int(x) for x in extra_ids}):
        if not add_id(tid):
            break
    added_ids = sorted(
        {
            int(entry["id"])
            for entry in added_tokens
            if isinstance(entry, dict) and isinstance(entry.get("id"), int)
        }
    )
    for tid in added_ids:
        if not add_id(tid):
            break

    # Tier 2: all 256 base byte tokens (ASCII letters/digits/punctuation/whitespace + UTF-8 bytes).
    for tid in range(min(256, eff_vocab)):
        if not add_id(tid):
            break

    # Tier 3: BPE merge-order tokens (earliest merges = highest corpus frequency across multilingual/code/CJK).
    if len(selected) < size:
        merge_rank: dict[int, int] = {}
        for rank, entry in enumerate(merges):
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                merged = f"{entry[0]}{entry[1]}"
            elif isinstance(entry, str):
                parts = entry.split(" ", 1)
                if len(parts) != 2:
                    continue
                merged = f"{parts[0]}{parts[1]}"
            else:
                continue
            tid = vocab.get(merged)
            if isinstance(tid, int) and tid not in merge_rank:
                merge_rank[tid] = rank

        remaining = [
            int(tid)
            for tid in vocab.values()
            if isinstance(tid, int) and 0 <= tid < eff_vocab and tid not in seen
        ]
        remaining.sort(
            key=lambda tid: (0, merge_rank[tid], tid)
            if tid in merge_rank
            else (1, tid, tid)
        )
        for tid in remaining:
            if not add_id(tid):
                break

    if len(selected) != size:
        raise ValueError(
            f"Tokenizer {tokenizer_path} only provided {len(selected)} unique valid token IDs (< {size})"
        )

    selected.sort()
    arr = np.asarray(selected, dtype="<i4")
    return arr


def write_mtp_shortlist(
    tokenizer_path: Path,
    out_path: Path,
    size: int = DEFAULT_MTP_SHORTLIST_SIZE,
    *,
    vocab_size: int | None = None,
    extra_ids: Iterable[int] = (),
    align: int = MTP_SHORTLIST_ALIGN,
) -> dict[str, Any]:
    """Generate and persist mtp_shortlist_ids.bin (<i4 sorted unique token IDs)."""
    arr = build_mtp_shortlist(
        tokenizer_path,
        size=size,
        vocab_size=vocab_size,
        extra_ids=extra_ids,
        align=align,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = arr.tobytes()
    out_path.write_bytes(raw)
    return {
        "file": out_path.name,
        "size": int(arr.size),
        "vocab_size": int(vocab_size) if vocab_size is not None else int(arr[-1]) + 1,
        "min_id": int(arr[0]),
        "max_id": int(arr[-1]),
        "bytes": len(raw),
        "sha256": sha256(raw).hexdigest(),
    }


def _extract_special_ids(cfg: dict[str, Any]) -> list[int]:
    tc = cfg.get("text_config", {})
    ids: list[int] = []
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        val = tc.get(key, cfg.get(key))
        if isinstance(val, int):
            ids.append(val)
        elif isinstance(val, list):
            ids.extend(int(x) for x in val if isinstance(x, int))
    return ids


def _load_config(g128_dir: Path, root_dir: Path) -> dict[str, Any]:
    candidates = [
        g128_dir / "config.json",
        root_dir / "source" / "config.json",
        root_dir / "config.json",
    ]
    cfg_path = next((p for p in candidates if p.is_file()), None)
    if cfg_path is None:
        raise FileNotFoundError(f"Missing config.json beside {g128_dir}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def convert_from_g128(
    g128_dir: Path,
    out_dir: Path,
    *,
    embed_lut12: bool = False,
    skip_ple_fp8: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Consume prepare.py's g128/index.json + source/model-fp8-ple* directly into X90 runtime banks."""
    index_path = g128_dir / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing prepare.py index: {index_path}")
    idx = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = idx["weight_map"]
    root_dir = g128_dir.parent

    backbone_s4 = sorted(k for k in weight_map if k.endswith(".weight_s4"))
    mtp_packed = sorted(
        k for k in weight_map if k.startswith("mtp.") and k.endswith(".weight_packed")
    )
    ple_shards = sorted(
        {
            v
            for v in weight_map.values()
            if "ple" in v.lower() or "model-fp8-ple" in v.lower()
        }
    )
    summary = {
        "g128_dir": str(g128_dir),
        "output": str(out_dir),
        "total_tensors": len(weight_map),
        "backbone_w4_g128": len(backbone_s4),
        "mtp_w4_g32": len(mtp_packed),
        "ple_fp8_shards": ple_shards,
        "skip_ple_fp8": skip_ple_fp8,
    }
    if dry_run:
        print(json.dumps(summary, indent=2))
        return summary

    from safetensors import safe_open

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "quant_profile.json").write_text(
        json.dumps(AUTOROUND_PROFILE, indent=2) + "\n", encoding="utf-8"
    )
    prehashed: dict[str, str] = {}

    # 1. Token embeddings (FP16 + optional EL12 LUT12)
    emb_key = "model.language_model.embed_tokens.weight"
    if emb_key in weight_map:
        with safe_open(root_dir / weight_map[emb_key], framework="numpy") as f:
            emb = np.ascontiguousarray(f.get_tensor(emb_key), dtype="<f2")
        emb_bytes = emb.tobytes()
        (out_dir / "embeddings.bin").write_bytes(emb_bytes)
        prehashed["embeddings.bin"] = sha256(emb_bytes).hexdigest()
        del emb_bytes
        if embed_lut12:
            lut_info = pack_embeddings_lut12(
                emb.view("<u2"), out_dir / "embeddings.lut12.bin"
            )
            prehashed["embeddings.lut12.bin"] = lut_info["sha256"]

    # 2. Stream FP8 PLE table into ple_fp8.bin + ple_meta.json
    if not skip_ple_fp8:
        cfg = _load_config(g128_dir, root_dir)
        prehashed["ple_fp8.bin"] = emit_ple_fp8(root_dir, weight_map, cfg, out_dir)

    # 3. Repack backbone W4 G=128 (weight_s4 already ^ 0x88) and MTP W4 G=32 (weight_packed ^ 0x88)
    bank_path = out_dir / "g128_x90_w4_fz.bin"
    bank_hash = sha256()
    records: list[dict[str, Any]] = []
    shard_cache: dict[str, Any] = {}
    try:

        def get_tensor(name: str) -> np.ndarray:
            rel = weight_map[name]
            if rel not in shard_cache:
                shard_cache[rel] = safe_open(root_dir / rel, framework="numpy")
            return shard_cache[rel].get_tensor(name)

        with bank_path.open("wb") as bank:
            for s4_key in backbone_s4:
                scale_key = s4_key[: -len("_s4")] + "_scale"
                fz, sc = repack_s4_to_x90_fractal_z(
                    get_tensor(s4_key), get_tensor(scale_key), group=128
                )
                p_off = bank.tell()
                p_bytes = fz.tobytes()
                bank.write(p_bytes)
                bank_hash.update(p_bytes)
                s_off = bank.tell()
                s_bytes = sc.tobytes()
                bank.write(s_bytes)
                bank_hash.update(s_bytes)
                records.append(
                    {
                        "name": s4_key,
                        "group": 128,
                        "fz_shape": list(fz.shape),
                        "p_off": p_off,
                        "p_bytes": len(p_bytes),
                        "s_off": s_off,
                        "s_bytes": len(s_bytes),
                    }
                )
            for pk_key in mtp_packed:
                scale_key = pk_key[: -len("_packed")] + "_scale"
                fz, sc = repack_mtp_packed_to_x90_fractal_z(
                    get_tensor(pk_key), get_tensor(scale_key), group=32
                )
                p_off = bank.tell()
                p_bytes = fz.tobytes()
                bank.write(p_bytes)
                bank_hash.update(p_bytes)
                s_off = bank.tell()
                s_bytes = sc.tobytes()
                bank.write(s_bytes)
                bank_hash.update(s_bytes)
                records.append(
                    {
                        "name": pk_key,
                        "group": 32,
                        "fz_shape": list(fz.shape),
                        "p_off": p_off,
                        "p_bytes": len(p_bytes),
                        "s_off": s_off,
                        "s_bytes": len(s_bytes),
                    }
                )
    finally:
        shard_cache.clear()

    prehashed["g128_x90_w4_fz.bin"] = bank_hash.hexdigest()
    (out_dir / "g128_x90_w4_fz.json").write_text(
        json.dumps({"bank": bank_path.name, "tensors": records}, indent=2) + "\n",
        encoding="utf-8",
    )
    write_manifest(out_dir, prehashed=prehashed)
    return summary


def main() -> None:
    ap = ArgumentParser(description=__doc__)
    ap.add_argument(
        "--from-g128",
        type=Path,
        default=None,
        help="Consume prepare.py output dir (g128/index.json + source/model-fp8-ple*) into X90 FRACTAL_Z banks",
    )
    ap.add_argument(
        "--from-bf16",
        type=Path,
        default=None,
        help="Zero-G128 direct conversion from official BF16 HF checkpoint dir -> embeddings.bin + ple_fp8.bin + MTP W4 G=32 bank",
    )
    ap.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory (or .bin path with --generate-shortlist)",
    )
    ap.add_argument(
        "--embed-lut12",
        action="store_true",
        help="Also emit lossless 12-bit LUT embeddings.lut12.bin (-25% size)",
    )
    ap.add_argument(
        "--skip-ple-fp8",
        action="store_true",
        help="Skip emitting ple_fp8.bin and ple_meta.json",
    )
    ap.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Skip emitting embeddings.bin in --from-bf16 mode",
    )
    ap.add_argument(
        "--skip-mtp",
        action="store_true",
        help="Skip emitting MTP W4 G=32 bank in --from-bf16 mode",
    )
    ap.add_argument(
        "--generate-shortlist",
        action="store_true",
        help="Generate deterministic sorted int32 mtp_shortlist_ids.bin from --tokenizer",
    )
    ap.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Path to tokenizer.json for --generate-shortlist",
    )
    ap.add_argument(
        "--shortlist-size",
        type=int,
        default=DEFAULT_MTP_SHORTLIST_SIZE,
        help=f"Shortlist vocab size divisible by {MTP_SHORTLIST_ALIGN} (default: {DEFAULT_MTP_SHORTLIST_SIZE})",
    )
    ap.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="Optional full model vocab_size bound for --generate-shortlist",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate checkpoint index and print export plan only",
    )
    args = ap.parse_args()

    if args.from_g128 is not None and args.from_bf16 is not None:
        ap.error("--from-g128 and --from-bf16 are mutually exclusive")
    if (
        args.from_g128 is None
        and args.from_bf16 is None
        and not args.generate_shortlist
    ):
        ap.error("Specify --from-bf16, --from-g128, and/or --generate-shortlist")

    if args.from_g128 is not None:
        convert_from_g128(
            args.from_g128,
            args.output,
            embed_lut12=args.embed_lut12,
            skip_ple_fp8=args.skip_ple_fp8,
            dry_run=args.dry_run,
        )
    elif args.from_bf16 is not None:
        convert_from_bf16(
            args.from_bf16,
            args.output,
            embed_lut12=args.embed_lut12,
            skip_ple_fp8=args.skip_ple_fp8,
            skip_embeddings=args.skip_embeddings,
            skip_mtp=args.skip_mtp,
            dry_run=args.dry_run,
        )

    if args.generate_shortlist and not args.dry_run:
        tok_path = args.tokenizer
        vocab_size = args.vocab_size
        extra_ids: list[int] = []
        src_dir = args.from_g128 or args.from_bf16
        if src_dir is not None:
            cfg = (
                _load_config(args.from_g128, args.from_g128.parent)
                if args.from_g128 is not None
                else json.loads(
                    (args.from_bf16 / "config.json").read_text(encoding="utf-8")
                )
            )
            if vocab_size is None:
                vocab_size = int(cfg["text_config"]["vocab_size"])
            extra_ids = _extract_special_ids(cfg)
            if tok_path is None:
                cands = (
                    (
                        args.from_g128.parent
                        / "source"
                        / "tokenizer-compat"
                        / "tokenizer.json",
                        args.from_g128.parent / "source" / "tokenizer.json",
                        args.from_g128 / "tokenizer.json",
                    )
                    if args.from_g128 is not None
                    else (
                        args.from_bf16 / "tokenizer-compat" / "tokenizer.json",
                        args.from_bf16 / "tokenizer.json",
                    )
                )
                for cand in cands:
                    if cand.is_file():
                        tok_path = cand
                        break
        if tok_path is None or not tok_path.is_file():
            ap.error(
                "--generate-shortlist requires --tokenizer pointing to an existing tokenizer.json"
            )
        out_bin = (
            args.output
            if (src_dir is None and args.output.suffix == ".bin")
            else (args.output / "mtp_shortlist_ids.bin")
        )
        info = write_mtp_shortlist(
            tok_path,
            out_bin,
            size=args.shortlist_size,
            vocab_size=vocab_size,
            extra_ids=extra_ids,
        )
        if src_dir is not None:
            write_manifest(args.output)
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
