#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Offline Kirin X90 (dav-l300) bit-plane quantizer & FRACTAL_Z packer for Zero-min Symmetric
G=32 / G=64 3-bit (W3) and 4-bit (W4) Routed MoE weights, plus W3W4_G64 BF16 CLI exporter.

Eliminates the three G=16 Q3_K Decode bottlenecks on Kirin X90 (ai_cores=1):
  1. 100% Zero-min symmetry (w_hat = q * scale, q in [-4..+3] or [-8..+7]) -> removes all
     asymmetric min*sum(x) activation reductions, mn buffers, and u4 scale nibble unpacking.
  2. G=32 or G=64 along K -> fits 4xG=32 (or 2xG=64) subgroups inside one M=16, K=128
     mad_s8s4 Cube instruction (2x fewer Cube Mmad + L0C->UB FIX transfers vs G=16 K=64).
  3. Signed FP16 scales (or signed INT8 sub-scales + K=256 FP16 super_d) orient the asymmetric
     two's-complement endpoint (-4 or -8) toward each group's dominant tail with zero extra
     Vector instructions, cutting W3 MSE by ~37% over unsigned amax/3.5 RTN.

Layouts (all bit-exact max_abs_diff == 0.0 against Davinci UB unpack + F32 accumulate):
  - Sym-W3-FP16 (G=32: 3.5000 bpw; G=64: 3.2500 bpw):
      w3_lo2      : [E, K/64, N/16, 256] uint8   (0x3333 nibble-planar of q & 3)
      w3_hi1      : [E, K/64, N/16, 128] uint8   (1-bit plane of ~(q >> 2) & 1 -> 0xCC sign bits)
      scales_fp16 : [E, K/G, N]          float16 (signed FP16 scale)
  - Sym-W3-S8 (G=32, super_k=256: 3.3125 bpw):
      w3_lo2      : [E, K/64, N/16, 256] uint8
      w3_hi1      : [E, K/64, N/16, 128] uint8
      scales_s8   : [E, K/64, 64/G, N]   int8    (signed scale in [-127, +127])
      super_d     : [E, K/256, N]        float16 (unsigned FP16 super-scale)
  - Sym-W4-FP16 (G=32: 4.5000 bpw; G=64: 4.2500 bpw):
      w4_s4_fz    : [E, K/64, N/16, 16, 32] uint8 (native FRACTAL_Z two's-complement s4, ZERO UB unpack)
      scales_fp16 : [E, K/G, N]             float16
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import math
import multiprocessing
import os
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np

try:
    from cann_local_lm.models.qwen4.pack_gsq_rco_q3k import (
        _pack_1bit_plane_inv,
        _pack_nibble_planar_2bit,
        unpack_w3_to_s4,
    )
except ImportError:
    from pack_gsq_rco_q3k import (  # type: ignore[no-redef]
        _pack_1bit_plane_inv,
        _pack_nibble_planar_2bit,
        unpack_w3_to_s4,
    )

ALPHAS_DEFAULT = (0.68, 0.74, 0.80, 0.85, 0.89, 0.93, 0.96, 0.985, 1.00)

W3W4_G64_SCHEME = "s3a_bf16_w3w4_g64"
U1_16G_W4_GU_LAYERS = "0,1,2,3,7,9,38"
U1_16G_W3_DN_LAYERS = "4-6,8,10-37,39"
S3D_W4_GU_LAYERS = "0,1,2,3,6,7,9,12,14,38"

BF16_SYMMETRIC_SCHEMES: dict[str, dict[str, Any]] = {
    "s3a_bf16_w3w4_g64": {
        "gu_bits": 3,
        "gu_g": 64,
        "dn_bits": 4,
        "dn_g": 64,
        "l38_gu_bits": 4,
        "use_s8_super": False,
    },
    "s1a_bf16_w3_g32": {
        "gu_bits": 3,
        "gu_g": 32,
        "dn_bits": 3,
        "dn_g": 32,
        "l38_gu_bits": 4,
        "use_s8_super": False,
    },
    "s1b_bf16_w3_g32_s8": {
        "gu_bits": 3,
        "gu_g": 32,
        "dn_bits": 3,
        "dn_g": 32,
        "l38_gu_bits": 4,
        "use_s8_super": True,
    },
    "s2a_bf16_w3_g64": {
        "gu_bits": 3,
        "gu_g": 64,
        "dn_bits": 3,
        "dn_g": 64,
        "l38_gu_bits": 4,
        "use_s8_super": False,
    },
}

_NP_DTYPE_MAP: dict[str, Any] = {
    "uint8": np.uint8,
    "int8": np.int8,
    "float16": np.dtype("<f2"),
}
_DTYPE_TO_NAME: dict[Any, str] = {
    np.dtype(np.uint8): "uint8",
    np.dtype(np.int8): "int8",
    np.dtype("<f2"): "float16",
    np.dtype(np.float16): "float16",
}


def parse_w4_gu_layers(
    w4_gu_layers: Any = None,
    *,
    l38_gu_w4: bool = True,
    num_layers: int = 40,
) -> frozenset[int]:
    """Resolve the set of layer indices whose Gate+Up projection uses W4 instead of W3."""
    if w4_gu_layers is None:
        return frozenset({38}) if (l38_gu_w4 and 38 < num_layers) else frozenset()
    if isinstance(w4_gu_layers, str):
        raw = w4_gu_layers.strip()
        if not raw or raw.lower() == "none":
            return frozenset()
        return frozenset(_parse_layers_spec(raw, num_layers))
    out: set[int] = set()
    for item in w4_gu_layers:
        idx = int(item)
        if not 0 <= idx < num_layers:
            raise ValueError(f"W4 gate_up layer index {idx} out of [0, {num_layers})")
        out.add(idx)
    return frozenset(out)


def parse_w3_dn_layers(
    w3_dn_layers: Any = None,
    *,
    default_dn_bits: int = 4,
    num_layers: int = 40,
) -> frozenset[int]:
    """Resolve the set of layer indices whose Down projection uses W3 instead of W4."""
    if w3_dn_layers is None:
        return frozenset(range(num_layers)) if default_dn_bits == 3 else frozenset()
    if isinstance(w3_dn_layers, str):
        raw = w3_dn_layers.strip()
        if not raw or raw.lower() == "none":
            return frozenset()
        return frozenset(_parse_layers_spec(raw, num_layers))
    out: set[int] = set()
    for item in w3_dn_layers:
        idx = int(item)
        if not 0 <= idx < num_layers:
            raise ValueError(f"W3 down layer index {idx} out of [0, {num_layers})")
        out.add(idx)
    return frozenset(out)


def compute_scheme_storage(
    scheme_name: str = W3W4_G64_SCHEME,
    *,
    l38_gu_w4: bool = True,
    w4_gu_layers: Any = None,
    w3_dn_layers: Any = None,
    non_moe_mtp_bytes: int = 4_188_919_296,
) -> dict[str, Any]:
    """Compute exact 40L MoE bpw, MoE bytes/GiB, and total weight_0.weight bytes/GiB."""
    if scheme_name not in BF16_SYMMETRIC_SCHEMES:
        raise KeyError(
            f"Unknown scheme {scheme_name!r}; valid: {sorted(BF16_SYMMETRIC_SCHEMES)}"
        )
    cfg = BF16_SYMMETRIC_SCHEMES[scheme_name]
    w4_set = parse_w4_gu_layers(w4_gu_layers, l38_gu_w4=l38_gu_w4, num_layers=40)
    w3_dn_set = parse_w3_dn_layers(
        w3_dn_layers, default_dn_bits=int(cfg["dn_bits"]), num_layers=40
    )
    params_per_proj = 256 * 512 * 2048  # 268,435,456

    def proj_bpw(bits: int, g: int, s8_sup: bool) -> float:
        if s8_sup:
            return float(bits) + 8.0 / g + 16.0 / 256.0
        return float(bits) + 16.0 / g

    total_moe_bits = 0.0
    for li in range(40):
        g_bits = cfg["l38_gu_bits"] if (li in w4_set) else cfg["gu_bits"]
        d_bits = 3 if (li in w3_dn_set) else 4
        total_moe_bits += (
            2 * params_per_proj * proj_bpw(g_bits, cfg["gu_g"], cfg["use_s8_super"])
        )
        total_moe_bits += params_per_proj * proj_bpw(
            d_bits, cfg["dn_g"], cfg["use_s8_super"]
        )

    moe_bytes = int(round(total_moe_bits / 8.0))
    tot_bytes = moe_bytes + non_moe_mtp_bytes
    avg_bpw = total_moe_bits / (120 * params_per_proj)
    return {
        "scheme": scheme_name,
        "l38_gu_w4": 38 in w4_set,
        "w4_gu_layers": sorted(w4_set),
        "w3_dn_layers": sorted(w3_dn_set),
        "avg_moe_bpw": round(avg_bpw, 4),
        "moe_bytes": moe_bytes,
        "moe_mib": round(moe_bytes / (2**20), 3),
        "moe_gib": round(moe_bytes / (2**30), 4),
        "weight_0_bytes": tot_bytes,
        "weight_0_gib": round(tot_bytes / (2**30), 4),
    }


def fit_sym_zero_min_numpy(
    w_enk: np.ndarray,
    bits: int,
    group_size: int,
    use_s8_super: bool = False,
    signed_scale: bool = True,
    alphas: tuple[float, ...] = ALPHAS_DEFAULT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Fit MSE-optimal zero-min symmetric quantizer along K for [E, N, K] float array (NumPy reference).

    Returns:
      - If `use_s8_super=False`: (q_i8 [E, N, K], scales_fp16 [E, K/G, N], None)
      - If `use_s8_super=True` : (q_i8 [E, N, K], scales_s8 [E, K/64, 64/G, N], super_d [E, K/256, N])
    """
    if bits not in (3, 4):
        raise ValueError(f"Unsupported bits={bits}; expected 3 or 4")
    e, n, k = w_enk.shape
    if n % 16 != 0 or k % 64 != 0 or k % group_size != 0:
        raise ValueError(f"Invalid shape {(e, n, k)} for group_size={group_size}")
    if use_s8_super and (256 % group_size != 0 or k % 256 != 0 or 64 % group_size != 0):
        raise ValueError(
            f"use_s8_super requires K%256==0 and 64%G==0, got K={k}, G={group_size}"
        )

    qmin, qmax = (-4.0, 3.0) if bits == 3 else (-8.0, 7.0)
    neg_cap, pos_cap = -qmin, qmax

    x = w_enk.astype(np.float32).reshape(-1, group_size)
    xmin = x.min(axis=-1, keepdims=True)
    xmax = x.max(axis=-1, keepdims=True)
    s_pos = np.maximum(-xmin / neg_cap, xmax / pos_cap).clip(1e-8, None)
    bases = [s_pos]
    if signed_scale:
        s_neg = -np.maximum(xmax / neg_cap, -xmin / pos_cap).clip(1e-8, None)
        bases.append(s_neg)

    best_err = np.full((x.shape[0], 1), np.inf, dtype=np.float32)
    best_s = np.zeros((x.shape[0], 1), dtype=np.float32)
    best_q = np.zeros_like(x, dtype=np.int8)

    for s_base in bases:
        for alpha in alphas:
            s0 = s_base * np.float32(alpha)
            q = np.rint(x / s0).clip(qmin, qmax)
            qq = (q * q).sum(axis=-1, keepdims=True)
            s1 = np.where(
                qq > 0, (x * q).sum(axis=-1, keepdims=True) / np.maximum(qq, 1e-12), s0
            )
            if not use_s8_super:
                s_q = s1.astype(np.float16).astype(np.float32)
                s_div = np.where(np.abs(s_q) > 1e-12, s_q, s0)
                q_fin = np.where(
                    np.abs(s_q) > 1e-12, np.rint(x / s_div).clip(qmin, qmax), 0.0
                )
                w_hat = q_fin * s_q
            else:
                s_div = np.where(np.abs(s1) > 1e-12, s1, s0)
                q_fin = np.rint(x / s_div).clip(qmin, qmax)
                w_hat = q_fin * s1
                s_q = s1
            err = ((x - w_hat) ** 2).sum(axis=-1, keepdims=True)
            imp = err < best_err
            best_err = np.where(imp, err, best_err)
            best_s = np.where(imp, s_q, best_s)
            best_q = np.where(imp, q_fin.astype(np.int8), best_q)

    if not use_s8_super:
        q_enk = best_q.reshape(e, n, k)
        scales_fp16 = (
            best_s.astype(np.float16)
            .reshape(e, n, k // group_size)
            .transpose(0, 2, 1)
            .copy()
        )
        return q_enk, scales_fp16, None

    nsub = 256 // group_size
    x_sb = x.reshape(-1, nsub, group_size)
    s_sb = best_s.reshape(-1, nsub, 1)
    super_d_f16 = (np.abs(s_sb).max(axis=1, keepdims=True) / 127.0).astype(np.float16)
    super_d_f32 = super_d_f16.astype(np.float32)
    sc_i8 = (
        np.rint(s_sb / np.maximum(super_d_f32, 1e-12))
        .clip(-127.0, 127.0)
        .astype(np.int8)
    )
    s_eff = sc_i8.astype(np.float32) * super_d_f32
    s_safe = np.where(np.abs(s_eff) > 1e-12, s_eff, 1.0)
    q_sb = np.where(
        np.abs(s_eff) > 1e-12, np.rint(x_sb / s_safe).clip(qmin, qmax), 0.0
    ).astype(np.int8)

    q_enk = q_sb.reshape(e, n, k)
    sub_per_k64 = 64 // group_size
    scales_s8 = sc_i8.reshape(e, n, k // 64, sub_per_k64).transpose(0, 2, 3, 1).copy()
    super_d = super_d_f16.reshape(e, n, k // 256).transpose(0, 2, 1).copy()
    return q_enk, scales_s8, super_d


def _numpy_exact_sum_last(t: Any) -> Any:
    """Replicate NumPy 1.26 FLOAT_pairwise_sum addition tree along the last axis (G in 8..128, G%8==0)."""
    g = int(t.shape[-1])
    if 8 <= g <= 128 and (g % 8) == 0:
        r = t[..., :8].clone()
        for off in range(8, g, 8):
            r.add_(t[..., off : off + 8])
        return (
            ((r[..., 0] + r[..., 1]) + (r[..., 2] + r[..., 3]))
            + ((r[..., 4] + r[..., 5]) + (r[..., 6] + r[..., 7]))
        ).unsqueeze(-1)
    # Fallback sequential sum for non-multiple-of-8 widths <= 8
    acc = t[..., 0].clone()
    for i in range(1, g):
        acc = acc + t[..., i]
    return acc.unsqueeze(-1)


def fit_sym_zero_min_torch(
    w_enk: Any,
    bits: int,
    group_size: int,
    use_s8_super: bool = False,
    signed_scale: bool = True,
    alphas: tuple[float, ...] = ALPHAS_DEFAULT,
    *,
    device: str | Any = "cpu",
    chunk_experts: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """PyTorch CPU/GPU/NPU batch-accelerated zero-min symmetric fitter, 100% bit-exact with fit_sym_zero_min_numpy.

    Uses L3-cache-resident expert chunking (`chunk_experts=2` on CPU -> 16 MiB working set -> 8.4x faster
    than full-tensor CPU sweeps) and exact IEEE-754 8-lane pairwise reductions + round-ties-to-even so
    every quantized nibble and FP16/INT8 scale matches `fit_sym_zero_min_numpy` with 0 byte diffs.
    """
    import torch

    if bits not in (3, 4):
        raise ValueError(f"Unsupported bits={bits}; expected 3 or 4")
    w_t = w_enk if isinstance(w_enk, torch.Tensor) else torch.as_tensor(w_enk)
    if w_t.ndim != 3:
        raise ValueError(
            f"Expected 3D [E, N, K] weight tensor, got shape={tuple(w_t.shape)}"
        )
    e, n, k = int(w_t.shape[0]), int(w_t.shape[1]), int(w_t.shape[2])
    if n % 16 != 0 or k % 64 != 0 or k % group_size != 0:
        raise ValueError(f"Invalid shape {(e, n, k)} for group_size={group_size}")
    if use_s8_super and (256 % group_size != 0 or k % 256 != 0 or 64 % group_size != 0):
        raise ValueError(
            f"use_s8_super requires K%256==0 and 64%G==0, got K={k}, G={group_size}"
        )

    qmin, qmax = (-4.0, 3.0) if bits == 3 else (-8.0, 7.0)
    neg_cap, pos_cap = float(-qmin), float(qmax)
    dev = torch.device(device)
    step = (
        max(1, min(int(chunk_experts), e))
        if dev.type == "cpu"
        else max(1, min(max(int(chunk_experts), 32), e))
    )
    alphas_f32 = [float(np.float32(a)) for a in alphas]

    out_q = np.empty((e, n, k), dtype=np.int8)
    if not use_s8_super:
        out_s = np.empty((e, k // group_size, n), dtype=np.float16)
        out_sup = None
    else:
        sub_per_k64 = 64 // group_size
        out_s = np.empty((e, k // 64, sub_per_k64, n), dtype=np.int8)
        out_sup = np.empty((e, k // 256, n), dtype=np.float16)

    with torch.no_grad():
        zero_f32 = torch.tensor(0.0, dtype=torch.float32, device=dev)
        one_f32 = torch.tensor(1.0, dtype=torch.float32, device=dev)
        for e0 in range(0, e, step):
            e1 = min(e0 + step, e)
            cnt = e1 - e0
            x = w_t[e0:e1].to(device=dev, dtype=torch.float32).reshape(-1, group_size)
            xmin = x.amin(dim=-1, keepdim=True)
            xmax = x.amax(dim=-1, keepdim=True)
            s_pos = torch.maximum((-xmin) / neg_cap, xmax / pos_cap).clamp(min=1e-8)
            bases = [s_pos]
            if signed_scale:
                s_neg = -torch.maximum(xmax / neg_cap, (-xmin) / pos_cap).clamp(
                    min=1e-8
                )
                bases.append(s_neg)

            best_err = torch.full(
                (x.shape[0], 1), float("inf"), dtype=torch.float32, device=dev
            )
            best_s = torch.zeros((x.shape[0], 1), dtype=torch.float32, device=dev)
            best_q = torch.zeros_like(x, dtype=torch.int8)

            for s_base in bases:
                for a_f32 in alphas_f32:
                    s0 = s_base * a_f32
                    q = torch.round(x / s0).clamp(qmin, qmax)
                    qq = _numpy_exact_sum_last(q * q)
                    xq = _numpy_exact_sum_last(x * q)
                    s1 = torch.where(qq > 0.0, xq / torch.clamp(qq, min=1e-12), s0)
                    if not use_s8_super:
                        s_q = s1.to(torch.float16).to(torch.float32)
                        nz = s_q.abs() > 1e-12
                        s_div = torch.where(nz, s_q, s0)
                        q_fin = torch.where(
                            nz, torch.round(x / s_div).clamp(qmin, qmax), zero_f32
                        )
                        w_hat = q_fin * s_q
                    else:
                        nz1 = s1.abs() > 1e-12
                        s_div = torch.where(nz1, s1, s0)
                        q_fin = torch.round(x / s_div).clamp(qmin, qmax)
                        w_hat = q_fin * s1
                        s_q = s1
                    diff = x - w_hat
                    err = _numpy_exact_sum_last(diff * diff)
                    imp = err < best_err
                    best_err = torch.where(imp, err, best_err)
                    best_s = torch.where(imp, s_q, best_s)
                    best_q = torch.where(imp, q_fin.to(torch.int8), best_q)

            if not use_s8_super:
                out_q[e0:e1] = best_q.cpu().numpy().reshape(cnt, n, k)
                out_s[e0:e1] = (
                    best_s.to(torch.float16)
                    .cpu()
                    .numpy()
                    .reshape(cnt, n, k // group_size)
                    .transpose(0, 2, 1)
                )
            else:
                assert out_sup is not None
                nsub = 256 // group_size
                x_sb = x.reshape(-1, nsub, group_size)
                s_sb = best_s.reshape(-1, nsub, 1)
                super_d_f16 = (s_sb.abs().amax(dim=1, keepdim=True) / 127.0).to(
                    torch.float16
                )
                super_d_f32 = super_d_f16.to(torch.float32)
                sc_i8 = (
                    torch.round(s_sb / torch.clamp(super_d_f32, min=1e-12))
                    .clamp(-127.0, 127.0)
                    .to(torch.int8)
                )
                s_eff = sc_i8.to(torch.float32) * super_d_f32
                nz_eff = s_eff.abs() > 1e-12
                s_safe = torch.where(nz_eff, s_eff, one_f32)
                q_sb = torch.where(
                    nz_eff, torch.round(x_sb / s_safe).clamp(qmin, qmax), zero_f32
                ).to(torch.int8)
                out_q[e0:e1] = q_sb.cpu().numpy().reshape(cnt, n, k)
                out_s[e0:e1] = (
                    sc_i8.cpu()
                    .numpy()
                    .reshape(cnt, n, k // 64, 64 // group_size)
                    .transpose(0, 2, 3, 1)
                )
                out_sup[e0:e1] = (
                    super_d_f16.cpu()
                    .numpy()
                    .reshape(cnt, n, k // 256)
                    .transpose(0, 2, 1)
                )

    return out_q, out_s, out_sup


def pack_w3_planes(q_i8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack [E, N, K] signed int8 in [-4, +3] into Kirin X90 (w3_lo2, w3_hi1) bit-planes."""
    if q_i8.min() < -4 or q_i8.max() > 3:
        raise ValueError(
            f"W3 quantized values out of [-4, +3]: [{q_i8.min()}, {q_i8.max()}]"
        )
    # Offset-binary u3 = q + 4 in [0..7]: lo2 = u3 & 3 == q & 3, hi1 = (u3 >> 2) & 1 (1 for q>=0, 0 for q<0)
    q_u8 = (q_i8.astype(np.int16) + 4).astype(np.uint8)
    lo2 = q_u8 & np.uint8(0x03)
    hi1 = (q_u8 >> np.uint8(2)) & np.uint8(0x01)
    return _pack_nibble_planar_2bit(lo2), _pack_1bit_plane_inv(hi1)


def pack_w4_fractal_z(q_i8: np.ndarray) -> np.ndarray:
    """Pack [E, N, K] signed int8 in [-8, +7] into native Davinci FRACTAL_Z s4 [E, K/64, N/16, 16, 32] uint8."""
    if q_i8.min() < -8 or q_i8.max() > 7:
        raise ValueError(
            f"W4 quantized values out of [-8, +7]: [{q_i8.min()}, {q_i8.max()}]"
        )
    e, n, k = q_i8.shape
    nib = (q_i8.astype(np.int16) & 0x0F).astype(np.uint8)
    fz = nib.reshape(e, n // 16, 16, k // 64, 32, 2).transpose(0, 3, 1, 2, 4, 5)
    return (fz[..., 0] | (fz[..., 1] << np.uint8(4))).astype(np.uint8).copy()


def unpack_w4_fractal_z(w4_fz: np.ndarray) -> np.ndarray:
    """Unpack native FRACTAL_Z s4 [E, K/64, N/16, 16, 32] uint8 -> [E, N, K] int8 in [-8, +7]."""
    e, k64, n16, _, _ = w4_fz.shape
    even = (w4_fz & np.uint8(0x0F)).astype(np.int8)
    odd = ((w4_fz >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8)
    even = np.where(even >= 8, even - 16, even).astype(np.int8)
    odd = np.where(odd >= 8, odd - 16, odd).astype(np.int8)
    q = np.stack([even, odd], axis=-1).reshape(e, k64, n16, 16, 64)
    return q.transpose(0, 2, 3, 1, 4).reshape(e, n16 * 16, k64 * 64)


def quantize_and_pack_sym_w3_fp16(
    w_enk: Any,
    group_size: int = 32,
    *,
    use_torch: bool = False,
    device: str | Any = "cpu",
    chunk_experts: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize & pack [E, N, K] into zero-min Sym-W3-FP16 (w3_lo2, w3_hi1, scales_fp16)."""
    if use_torch:
        q_i8, scales_fp16, _ = fit_sym_zero_min_torch(
            w_enk,
            bits=3,
            group_size=group_size,
            use_s8_super=False,
            device=device,
            chunk_experts=chunk_experts,
        )
    else:
        arr = (
            w_enk.float().cpu().numpy()
            if hasattr(w_enk, "numpy")
            else np.asarray(w_enk)
        )
        q_i8, scales_fp16, _ = fit_sym_zero_min_numpy(
            arr, bits=3, group_size=group_size, use_s8_super=False
        )
    w3_lo2, w3_hi1 = pack_w3_planes(q_i8)
    return w3_lo2, w3_hi1, scales_fp16


def dequant_sym_w3_fp16(
    w3_lo2: np.ndarray, w3_hi1: np.ndarray, scales_fp16: np.ndarray
) -> np.ndarray:
    """Bit-exact reference dequant of Sym-W3-FP16 -> [E, N, K] float32."""
    q = unpack_w3_to_s4(w3_lo2, w3_hi1).astype(np.float32)
    e, n, k = q.shape
    kg = scales_fp16.shape[1]
    g = k // kg
    sc = scales_fp16.astype(np.float32).transpose(0, 2, 1)[:, :, :, None]
    return (q.reshape(e, n, kg, g) * sc).reshape(e, n, k)


def quantize_and_pack_sym_w3_s8(
    w_enk: Any,
    group_size: int = 32,
    *,
    use_torch: bool = False,
    device: str | Any = "cpu",
    chunk_experts: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize & pack [E, N, K] into zero-min Sym-W3-S8 (w3_lo2, w3_hi1, scales_s8, super_d)."""
    if use_torch:
        q_i8, scales_s8, super_d = fit_sym_zero_min_torch(
            w_enk,
            bits=3,
            group_size=group_size,
            use_s8_super=True,
            device=device,
            chunk_experts=chunk_experts,
        )
    else:
        arr = (
            w_enk.float().cpu().numpy()
            if hasattr(w_enk, "numpy")
            else np.asarray(w_enk)
        )
        q_i8, scales_s8, super_d = fit_sym_zero_min_numpy(
            arr, bits=3, group_size=group_size, use_s8_super=True
        )
    assert super_d is not None
    w3_lo2, w3_hi1 = pack_w3_planes(q_i8)
    return w3_lo2, w3_hi1, scales_s8, super_d


def dequant_sym_w3_s8(
    w3_lo2: np.ndarray, w3_hi1: np.ndarray, scales_s8: np.ndarray, super_d: np.ndarray
) -> np.ndarray:
    """Bit-exact reference dequant of Sym-W3-S8 -> [E, N, K] float32."""
    q = unpack_w3_to_s4(w3_lo2, w3_hi1).astype(np.float32)
    e, n, k = q.shape
    sub_per_k64 = scales_s8.shape[2]
    g = 64 // sub_per_k64
    kg = k // g
    sc_s8 = scales_s8.astype(np.float32).transpose(0, 3, 1, 2).reshape(e, n, kg)
    d = np.repeat(super_d.astype(np.float32).transpose(0, 2, 1), 256 // g, axis=-1)
    sc = (sc_s8 * d)[:, :, :, None]
    return (q.reshape(e, n, kg, g) * sc).reshape(e, n, k)


def quantize_and_pack_sym_w4_fp16(
    w_enk: Any,
    group_size: int = 64,
    *,
    use_torch: bool = False,
    device: str | Any = "cpu",
    chunk_experts: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Quantize & pack [E, N, K] into zero-min Sym-W4-FP16 (w4_s4_fz, scales_fp16)."""
    if use_torch:
        q_i8, scales_fp16, _ = fit_sym_zero_min_torch(
            w_enk,
            bits=4,
            group_size=group_size,
            use_s8_super=False,
            device=device,
            chunk_experts=chunk_experts,
        )
    else:
        arr = (
            w_enk.float().cpu().numpy()
            if hasattr(w_enk, "numpy")
            else np.asarray(w_enk)
        )
        q_i8, scales_fp16, _ = fit_sym_zero_min_numpy(
            arr, bits=4, group_size=group_size, use_s8_super=False
        )
    w4_fz = pack_w4_fractal_z(q_i8)
    return w4_fz, scales_fp16


def dequant_sym_w4_fp16(w4_fz: np.ndarray, scales_fp16: np.ndarray) -> np.ndarray:
    """Bit-exact reference dequant of Sym-W4-FP16 -> [E, N, K] float32."""
    q = unpack_w4_fractal_z(w4_fz).astype(np.float32)
    e, n, k = q.shape
    kg = scales_fp16.shape[1]
    g = k // kg
    sc = scales_fp16.astype(np.float32).transpose(0, 2, 1)[:, :, :, None]
    return (q.reshape(e, n, kg, g) * sc).reshape(e, n, k)


def quantize_and_pack_sym_w4_s8(
    w_enk: Any,
    group_size: int = 32,
    *,
    use_torch: bool = False,
    device: str | Any = "cpu",
    chunk_experts: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize & pack [E, N, K] into zero-min Sym-W4-S8 (w4_s4_fz, scales_s8, super_d)."""
    if use_torch:
        q_i8, scales_s8, super_d = fit_sym_zero_min_torch(
            w_enk,
            bits=4,
            group_size=group_size,
            use_s8_super=True,
            device=device,
            chunk_experts=chunk_experts,
        )
    else:
        arr = (
            w_enk.float().cpu().numpy()
            if hasattr(w_enk, "numpy")
            else np.asarray(w_enk)
        )
        q_i8, scales_s8, super_d = fit_sym_zero_min_numpy(
            arr, bits=4, group_size=group_size, use_s8_super=True
        )
    assert super_d is not None
    return pack_w4_fractal_z(q_i8), scales_s8, super_d


def dequant_sym_w4_s8(
    w4_fz: np.ndarray, scales_s8: np.ndarray, super_d: np.ndarray
) -> np.ndarray:
    """Bit-exact reference dequant of Sym-W4-S8 -> [E, N, K] float32."""
    q = unpack_w4_fractal_z(w4_fz).astype(np.float32)
    e, n, k = q.shape
    sub_per_k64 = scales_s8.shape[2]
    g = 64 // sub_per_k64
    kg = k // g
    sc_s8 = scales_s8.astype(np.float32).transpose(0, 3, 1, 2).reshape(e, n, kg)
    d = np.repeat(super_d.astype(np.float32).transpose(0, 2, 1), 256 // g, axis=-1)
    sc = (sc_s8 * d)[:, :, :, None]
    return (q.reshape(e, n, kg, g) * sc).reshape(e, n, k)


def quantize_and_pack_gate_up_only(
    gate_up_enk: Any,
    *,
    scheme: str = W3W4_G64_SCHEME,
    gu_is_w4: bool = False,
    device: str | Any = "cpu",
    chunk_experts: int = 2,
) -> dict[str, np.ndarray]:
    """Quantize & pack ONLY Gate+Up tensors (`gate_w_lo`, `gate_w_hi`, `gate_scales` [+ `gate_super`])."""
    if scheme not in BF16_SYMMETRIC_SCHEMES:
        raise KeyError(
            f"Unknown scheme {scheme!r}; valid: {sorted(BF16_SYMMETRIC_SCHEMES)}"
        )
    cfg = BF16_SYMMETRIC_SCHEMES[scheme]
    gu_bits = int(cfg["l38_gu_bits"]) if gu_is_w4 else int(cfg["gu_bits"])
    gu_g = int(cfg["gu_g"])
    s8_sup = bool(cfg["use_s8_super"])
    dummy_hi = np.zeros((64,), dtype=np.uint8)
    out: dict[str, np.ndarray] = {}
    if gu_bits == 3:
        if s8_sup:
            lo, hi, sc, sup = quantize_and_pack_sym_w3_s8(
                gate_up_enk,
                group_size=gu_g,
                use_torch=True,
                device=device,
                chunk_experts=chunk_experts,
            )
            out["gate_w_lo"] = np.ascontiguousarray(lo, dtype=np.uint8)
            out["gate_w_hi"] = np.ascontiguousarray(hi, dtype=np.uint8)
            out["gate_scales"] = np.ascontiguousarray(sc, dtype=np.int8)
            out["gate_super"] = np.ascontiguousarray(sup, dtype="<f2")
        else:
            lo, hi, sc = quantize_and_pack_sym_w3_fp16(
                gate_up_enk,
                group_size=gu_g,
                use_torch=True,
                device=device,
                chunk_experts=chunk_experts,
            )
            out["gate_w_lo"] = np.ascontiguousarray(lo, dtype=np.uint8)
            out["gate_w_hi"] = np.ascontiguousarray(hi, dtype=np.uint8)
            out["gate_scales"] = np.ascontiguousarray(sc, dtype="<f2")
    else:
        if s8_sup:
            fz, sc, sup = quantize_and_pack_sym_w4_s8(
                gate_up_enk,
                group_size=gu_g,
                use_torch=True,
                device=device,
                chunk_experts=chunk_experts,
            )
            out["gate_w_lo"] = np.ascontiguousarray(fz, dtype=np.uint8)
            out["gate_w_hi"] = dummy_hi.copy()
            out["gate_scales"] = np.ascontiguousarray(sc, dtype=np.int8)
            out["gate_super"] = np.ascontiguousarray(sup, dtype="<f2")
        else:
            fz, sc = quantize_and_pack_sym_w4_fp16(
                gate_up_enk,
                group_size=gu_g,
                use_torch=True,
                device=device,
                chunk_experts=chunk_experts,
            )
            out["gate_w_lo"] = np.ascontiguousarray(fz, dtype=np.uint8)
            out["gate_w_hi"] = dummy_hi.copy()
            out["gate_scales"] = np.ascontiguousarray(sc, dtype="<f2")
    return out


def quantize_and_pack_down_only(
    down_enk: Any,
    *,
    scheme: str = W3W4_G64_SCHEME,
    dn_is_w3: bool = False,
    device: str | Any = "cpu",
    chunk_experts: int = 2,
) -> dict[str, np.ndarray]:
    """Quantize & pack ONLY Down tensors (`down_packed`/`down_scales` or `down_w_lo`/`down_w_hi`/`down_scales`)."""
    if scheme not in BF16_SYMMETRIC_SCHEMES:
        raise KeyError(
            f"Unknown scheme {scheme!r}; valid: {sorted(BF16_SYMMETRIC_SCHEMES)}"
        )
    cfg = BF16_SYMMETRIC_SCHEMES[scheme]
    dn_g = int(cfg["dn_g"])
    s8_sup = bool(cfg["use_s8_super"])
    out: dict[str, np.ndarray] = {}
    if not dn_is_w3:
        if s8_sup:
            fz, sc, sup = quantize_and_pack_sym_w4_s8(
                down_enk,
                group_size=dn_g,
                use_torch=True,
                device=device,
                chunk_experts=chunk_experts,
            )
            out["down_packed"] = np.ascontiguousarray(fz, dtype=np.uint8)
            out["down_scales"] = np.ascontiguousarray(sc, dtype=np.int8)
            out["down_super"] = np.ascontiguousarray(sup, dtype="<f2")
        else:
            fz, sc = quantize_and_pack_sym_w4_fp16(
                down_enk,
                group_size=dn_g,
                use_torch=True,
                device=device,
                chunk_experts=chunk_experts,
            )
            out["down_packed"] = np.ascontiguousarray(fz, dtype=np.uint8)
            out["down_scales"] = np.ascontiguousarray(sc, dtype="<f2")
    else:
        if s8_sup:
            lo, hi, sc, sup = quantize_and_pack_sym_w3_s8(
                down_enk,
                group_size=dn_g,
                use_torch=True,
                device=device,
                chunk_experts=chunk_experts,
            )
            out["down_w_lo"] = np.ascontiguousarray(lo, dtype=np.uint8)
            out["down_w_hi"] = np.ascontiguousarray(hi, dtype=np.uint8)
            out["down_scales"] = np.ascontiguousarray(sc, dtype=np.int8)
            out["down_super"] = np.ascontiguousarray(sup, dtype="<f2")
        else:
            lo, hi, sc = quantize_and_pack_sym_w3_fp16(
                down_enk,
                group_size=dn_g,
                use_torch=True,
                device=device,
                chunk_experts=chunk_experts,
            )
            out["down_w_lo"] = np.ascontiguousarray(lo, dtype=np.uint8)
            out["down_w_hi"] = np.ascontiguousarray(hi, dtype=np.uint8)
            out["down_scales"] = np.ascontiguousarray(sc, dtype="<f2")
    return out


def quantize_and_pack_scheme_layer(
    gate_up_enk: Any,
    down_enk: Any,
    *,
    layer_idx: int = 0,
    scheme: str = W3W4_G64_SCHEME,
    l38_gu_w4: bool = True,
    w4_gu_layers: Any = None,
    w3_dn_layers: Any = None,
    device: str | Any = "cpu",
    chunk_experts: int = 2,
) -> dict[str, np.ndarray]:
    """Quantize & pack one MoE layer for any registered zero-min symmetric scheme (S3a, U1, S1a, S1b, S2a)."""
    if scheme not in BF16_SYMMETRIC_SCHEMES:
        raise KeyError(
            f"Unknown scheme {scheme!r}; valid: {sorted(BF16_SYMMETRIC_SCHEMES)}"
        )
    cfg = BF16_SYMMETRIC_SCHEMES[scheme]
    num_l = max(40, layer_idx + 1)
    w4_set = parse_w4_gu_layers(w4_gu_layers, l38_gu_w4=l38_gu_w4, num_layers=num_l)
    w3_dn_set = parse_w3_dn_layers(
        w3_dn_layers, default_dn_bits=int(cfg["dn_bits"]), num_layers=num_l
    )
    out = quantize_and_pack_gate_up_only(
        gate_up_enk,
        scheme=scheme,
        gu_is_w4=(layer_idx in w4_set),
        device=device,
        chunk_experts=chunk_experts,
    )
    out.update(
        quantize_and_pack_down_only(
            down_enk,
            scheme=scheme,
            dn_is_w3=(layer_idx in w3_dn_set),
            device=device,
            chunk_experts=chunk_experts,
        )
    )
    return out


def dequant_packed_scheme_layer(
    packed: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct [E, N_gu, K_gu] and [E, N_dn, K_dn] float32 from any quantize_and_pack_scheme_layer dict."""
    g_is_w4 = packed["gate_w_lo"].ndim == 5
    g_has_sup = "gate_super" in packed
    if g_is_w4:
        gu_rec = (
            dequant_sym_w4_s8(
                packed["gate_w_lo"], packed["gate_scales"], packed["gate_super"]
            )
            if g_has_sup
            else dequant_sym_w4_fp16(packed["gate_w_lo"], packed["gate_scales"])
        )
    else:
        gu_rec = (
            dequant_sym_w3_s8(
                packed["gate_w_lo"],
                packed["gate_w_hi"],
                packed["gate_scales"],
                packed["gate_super"],
            )
            if g_has_sup
            else dequant_sym_w3_fp16(
                packed["gate_w_lo"], packed["gate_w_hi"], packed["gate_scales"]
            )
        )

    d_is_w4 = "down_packed" in packed
    d_has_sup = "down_super" in packed
    if d_is_w4:
        dn_rec = (
            dequant_sym_w4_s8(
                packed["down_packed"], packed["down_scales"], packed["down_super"]
            )
            if d_has_sup
            else dequant_sym_w4_fp16(packed["down_packed"], packed["down_scales"])
        )
    else:
        dn_rec = (
            dequant_sym_w3_s8(
                packed["down_w_lo"],
                packed["down_w_hi"],
                packed["down_scales"],
                packed["down_super"],
            )
            if d_has_sup
            else dequant_sym_w3_fp16(
                packed["down_w_lo"], packed["down_w_hi"], packed["down_scales"]
            )
        )
    return gu_rec, dn_rec


def quantize_and_pack_w3w4_g64_layer(
    gate_up_enk: Any,
    down_enk: Any,
    *,
    layer_idx: int = 0,
    l38_gu_w4: bool = True,
    w4_gu_layers: Any = None,
    group_size: int = 64,
    device: str | Any = "cpu",
    chunk_experts: int = 2,
) -> dict[str, np.ndarray]:
    """Quantize & pack one MoE layer's Gate+Up (W3_G64, or W4_G64 on w4_gu_layers) and Down (W4_G64)."""
    if group_size == 64:
        return quantize_and_pack_scheme_layer(
            gate_up_enk,
            down_enk,
            layer_idx=layer_idx,
            scheme="s3a_bf16_w3w4_g64",
            l38_gu_w4=l38_gu_w4,
            w4_gu_layers=w4_gu_layers,
            device=device,
            chunk_experts=chunk_experts,
        )
    w4_set = parse_w4_gu_layers(
        w4_gu_layers, l38_gu_w4=l38_gu_w4, num_layers=max(40, layer_idx + 1)
    )
    use_gu_w4 = layer_idx in w4_set
    if use_gu_w4:
        gate_w_lo, gate_scales = quantize_and_pack_sym_w4_fp16(
            gate_up_enk,
            group_size=group_size,
            use_torch=True,
            device=device,
            chunk_experts=chunk_experts,
        )
        gate_w_hi = np.zeros((64,), dtype=np.uint8)
    else:
        gate_w_lo, gate_w_hi, gate_scales = quantize_and_pack_sym_w3_fp16(
            gate_up_enk,
            group_size=group_size,
            use_torch=True,
            device=device,
            chunk_experts=chunk_experts,
        )
    down_packed, down_scales = quantize_and_pack_sym_w4_fp16(
        down_enk,
        group_size=group_size,
        use_torch=True,
        device=device,
        chunk_experts=chunk_experts,
    )
    return {
        "gate_w_lo": np.ascontiguousarray(gate_w_lo, dtype=np.uint8),
        "gate_w_hi": np.ascontiguousarray(gate_w_hi, dtype=np.uint8),
        "gate_scales": np.ascontiguousarray(gate_scales, dtype="<f2"),
        "down_packed": np.ascontiguousarray(down_packed, dtype=np.uint8),
        "down_scales": np.ascontiguousarray(down_scales, dtype="<f2"),
    }


def load_packed_sym_moe_layer(
    moe_dir: Path,
    layer_idx: int,
    *,
    roles: tuple[str, ...] | None = None,
) -> dict[str, np.ndarray]:
    """Load pre-exported symmetric MoE packed binary tensors for `layer_idx` from `moe_dir`."""
    root = Path(moe_dir).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    layer_entry = manifest.get("layers", {}).get(str(layer_idx))
    if layer_entry is None:
        raise KeyError(f"Layer {layer_idx} not present in {manifest_path}")
    role_filter = set(roles) if roles is not None else None
    out: dict[str, np.ndarray] = {}
    for role, info in layer_entry.items():
        if not isinstance(info, dict) or "file" not in info:
            continue
        if role_filter is not None and role not in role_filter:
            continue
        bin_path = root / info["file"]
        shape = tuple(int(d) for d in info["shape"])
        dt = _NP_DTYPE_MAP[str(info["dtype"])]
        expected_bytes = int(np.prod(shape)) * np.dtype(dt).itemsize
        actual_bytes = bin_path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"Size mismatch for {bin_path}: got {actual_bytes}, expected {expected_bytes}"
            )
        out[role] = np.fromfile(bin_path, dtype=dt).reshape(shape)
    return out


def load_packed_sym_moe_layer_with_overrides(
    moe_dir: Path,
    layer_idx: int,
    *,
    want_gu_w4: bool,
    want_dn_w3: bool = False,
) -> tuple[dict[str, np.ndarray], bool, bool]:
    """Load `gate_*` and `down_*` from `moe_dir` plus optional `w4_gu_overrides/` and `w3_dn_overrides/`.

    Returns `(tensors_dict, has_gate_up, has_down)`. Any missing projection can be quantized on-the-fly
    from BF16 without re-quantizing the other projection.
    """
    root = Path(moe_dir).resolve()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    layer_entry = manifest.get("layers", {}).get(str(layer_idx))
    if layer_entry is None:
        return {}, False, False

    loaded: dict[str, np.ndarray] = {}
    has_gu = False
    has_dn = False

    disk_gu_is_w4 = len(layer_entry["gate_w_lo"]["shape"]) == 5
    if disk_gu_is_w4 == want_gu_w4:
        gate_roles = tuple(r for r in layer_entry if r.startswith("gate_"))
        loaded.update(load_packed_sym_moe_layer(root, layer_idx, roles=gate_roles))
        has_gu = True
    elif want_gu_w4:
        ovr_dir = root / "w4_gu_overrides"
        ovr_manifest = ovr_dir / "manifest.json"
        if ovr_manifest.is_file():
            ovr_data = json.loads(ovr_manifest.read_text(encoding="utf-8"))
            if str(layer_idx) in ovr_data.get("layers", {}):
                loaded.update(load_packed_sym_moe_layer(ovr_dir, layer_idx))
                has_gu = True

    disk_dn_is_w3 = "down_w_lo" in layer_entry
    if disk_dn_is_w3 == want_dn_w3:
        down_roles = tuple(r for r in layer_entry if r.startswith("down_"))
        loaded.update(load_packed_sym_moe_layer(root, layer_idx, roles=down_roles))
        has_dn = True
    elif want_dn_w3:
        ovr_dn_dir = root / "w3_dn_overrides"
        ovr_dn_manifest = ovr_dn_dir / "manifest.json"
        if ovr_dn_manifest.is_file():
            ovr_dn_data = json.loads(ovr_dn_manifest.read_text(encoding="utf-8"))
            if str(layer_idx) in ovr_dn_data.get("layers", {}):
                loaded.update(load_packed_sym_moe_layer(ovr_dn_dir, layer_idx))
                has_dn = True

    return loaded, has_gu, has_dn


def load_packed_sym_moe_layer_with_gu_override(
    moe_dir: Path,
    layer_idx: int,
    *,
    want_gu_w4: bool,
) -> tuple[dict[str, np.ndarray], bool]:
    """Backward-compatible wrapper around `load_packed_sym_moe_layer_with_overrides` (`want_dn_w3=False`)."""
    loaded, has_gu, _ = load_packed_sym_moe_layer_with_overrides(
        moe_dir, layer_idx, want_gu_w4=want_gu_w4, want_dn_w3=False
    )
    return loaded, has_gu


def load_packed_w3w4_g64_layer(moe_dir: Path, layer_idx: int) -> dict[str, np.ndarray]:
    """Load pre-exported W3W4_G64 packed binary tensors for `layer_idx` from `moe_dir`."""
    return load_packed_sym_moe_layer(moe_dir, layer_idx)


def _read_safetensors_tensor_bf16(bf16_dir: Path, weight_map: dict[str, str], key: str):
    """Seek directly to `key` in a safetensors shard and return a BF16/FP16/FP32 torch.Tensor."""
    import torch

    shard_path = bf16_dir / weight_map[key]
    with shard_path.open("rb") as fh:
        (hlen,) = struct.unpack("<Q", fh.read(8))
        hdr = json.loads(fh.read(hlen).decode("utf-8"))
        info = hdr[key]
        start, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        fh.seek(8 + hlen + start)
        raw = fh.read(end - start)
    if len(raw) != end - start:
        raise ValueError(f"Truncated safetensors slice for {key} in {shard_path}")
    dt_map = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    dt = dt_map.get(info["dtype"])
    if dt is None:
        raise ValueError(f"Unsupported safetensors dtype {info['dtype']} for {key}")
    shape = tuple(int(x) for x in info["shape"])
    return torch.frombuffer(bytearray(raw), dtype=dt).reshape(shape)


def _discover_hf_weight_map(bf16_dir: Path) -> dict[str, str]:
    idx_path = bf16_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        return {
            str(k): str(v)
            for k, v in json.loads(idx_path.read_text(encoding="utf-8"))[
                "weight_map"
            ].items()
        }
    single = bf16_dir / "model.safetensors"
    shards = [single] if single.is_file() else sorted(bf16_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(
            f"No model.safetensors.index.json or *.safetensors found in {bf16_dir}"
        )
    wm: dict[str, str] = {}
    for sp in shards:
        with sp.open("rb") as fh:
            (hlen,) = struct.unpack("<Q", fh.read(8))
            hdr = json.loads(fh.read(hlen).decode("utf-8"))
        for k in hdr:
            if k != "__metadata__":
                wm[k] = sp.name
    return wm


def _parse_layers_spec(spec: str, num_layers: int) -> list[int]:
    raw = spec.strip().lower()
    if raw in ("", "all"):
        return list(range(num_layers))
    out: list[int] = []
    seen: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            lo_s, hi_s = tok.split("-", 1)
            rng = range(int(lo_s), int(hi_s) + 1)
        else:
            rng = range(int(tok), int(tok) + 1)
        for idx in rng:
            if not 0 <= idx < num_layers:
                raise ValueError(f"Layer index {idx} out of [0, {num_layers})")
            if idx not in seen:
                seen.add(idx)
                out.append(idx)
    if not out:
        raise ValueError(f"Empty --layers specification: {spec!r}")
    return out


def _reconstruction_metrics(ref_t, rec_np: np.ndarray) -> dict[str, float]:
    import torch

    ref = ref_t.float()
    rec = torch.from_numpy(rec_np)
    diff = rec - ref
    ref_pow = float((ref * ref).sum().item())
    err_pow = float((diff * diff).sum().item())
    rec_pow = float((rec * rec).sum().item())
    snr_db = 10.0 * math.log10(ref_pow / max(err_pow, 1e-30))
    cos = float((ref * rec).sum().item()) / max(math.sqrt(ref_pow * rec_pow), 1e-30)
    return {"snr_db": round(snr_db, 4), "cosine": round(cos, 6)}


def _export_one_layer_task(task: dict[str, Any]) -> tuple[int, dict[str, Any], str]:
    threads = int(task["threads"])
    if threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(threads)
    import torch

    if threads > 0:
        torch.set_num_threads(threads)

    bf16_dir = Path(task["bf16_dir"])
    out_dir = Path(task["out_dir"])
    wm: dict[str, str] = task["wm"]
    layer_idx = int(task["layer_idx"])
    scheme = str(task["scheme"])
    gu_is_w4 = bool(task.get("gu_is_w4", False))
    dn_is_w3 = bool(task.get("dn_is_w3", False))
    gate_up_only = bool(task.get("gate_up_only", False))
    down_only = bool(task.get("down_only", False))
    device = str(task["device"])
    chunk_experts = int(task["chunk_experts"])
    compute_metrics = bool(task["compute_metrics"])

    t0 = time.perf_counter()
    prefix = f"model.language_model.layers.{layer_idx}.mlp.experts."
    if gate_up_only:
        gu_t = _read_safetensors_tensor_bf16(bf16_dir, wm, prefix + "gate_up_proj")
        packed = quantize_and_pack_gate_up_only(
            gu_t,
            scheme=scheme,
            gu_is_w4=gu_is_w4,
            device=device,
            chunk_experts=chunk_experts,
        )
        dn_t = None
    elif down_only:
        gu_t = None
        dn_t = _read_safetensors_tensor_bf16(bf16_dir, wm, prefix + "down_proj")
        packed = quantize_and_pack_down_only(
            dn_t,
            scheme=scheme,
            dn_is_w3=dn_is_w3,
            device=device,
            chunk_experts=chunk_experts,
        )
    else:
        gu_t = _read_safetensors_tensor_bf16(bf16_dir, wm, prefix + "gate_up_proj")
        dn_t = _read_safetensors_tensor_bf16(bf16_dir, wm, prefix + "down_proj")
        w4_arg = (layer_idx,) if gu_is_w4 else ()
        w3_dn_arg = (layer_idx,) if dn_is_w3 else ()
        packed = quantize_and_pack_scheme_layer(
            gu_t,
            dn_t,
            layer_idx=layer_idx,
            scheme=scheme,
            w4_gu_layers=w4_arg,
            w3_dn_layers=w3_dn_arg,
            device=device,
            chunk_experts=chunk_experts,
        )

    rec_meta: dict[str, Any] = {}
    layer_bytes = 0
    for role, arr in packed.items():
        dtype_name = _DTYPE_TO_NAME[arr.dtype]
        fname = f"layer_{layer_idx:02d}_{role}.bin"
        raw = arr.tobytes()
        (out_dir / fname).write_bytes(raw)
        layer_bytes += len(raw)
        rec_meta[role] = {
            "file": fname,
            "dtype": dtype_name,
            "shape": list(arr.shape),
            "nbytes": len(raw),
            "sha256": sha256(raw).hexdigest(),
        }
    elapsed = time.perf_counter() - t0
    rec_meta["total_bytes"] = layer_bytes
    rec_meta["pack_seconds"] = round(elapsed, 3)
    if gate_up_only:
        tag = f"{scheme}:w4_gu_ovr"
    elif down_only:
        tag = f"{scheme}:w3_dn_ovr"
    else:
        tag = scheme
    if compute_metrics:
        if gate_up_only:
            assert gu_t is not None
            g_has_sup = "gate_super" in packed
            if gu_is_w4:
                gu_rec = (
                    dequant_sym_w4_s8(
                        packed["gate_w_lo"], packed["gate_scales"], packed["gate_super"]
                    )
                    if g_has_sup
                    else dequant_sym_w4_fp16(packed["gate_w_lo"], packed["gate_scales"])
                )
            else:
                gu_rec = (
                    dequant_sym_w3_s8(
                        packed["gate_w_lo"],
                        packed["gate_w_hi"],
                        packed["gate_scales"],
                        packed["gate_super"],
                    )
                    if g_has_sup
                    else dequant_sym_w3_fp16(
                        packed["gate_w_lo"], packed["gate_w_hi"], packed["gate_scales"]
                    )
                )
            rec_meta["gate_up_metrics"] = _reconstruction_metrics(gu_t, gu_rec)
            gu_m = rec_meta["gate_up_metrics"]
            log_line = (
                f"[{tag}] L{layer_idx:02d}: {layer_bytes / (1024**2):.2f} MiB in {elapsed:.2f}s "
                f"(gate_up SNR={gu_m['snr_db']}dB cos={gu_m['cosine']})"
            )
            del gu_rec
        elif down_only:
            assert dn_t is not None
            d_has_sup = "down_super" in packed
            if not dn_is_w3:
                dn_rec = (
                    dequant_sym_w4_s8(
                        packed["down_packed"],
                        packed["down_scales"],
                        packed["down_super"],
                    )
                    if d_has_sup
                    else dequant_sym_w4_fp16(
                        packed["down_packed"], packed["down_scales"]
                    )
                )
            else:
                dn_rec = (
                    dequant_sym_w3_s8(
                        packed["down_w_lo"],
                        packed["down_w_hi"],
                        packed["down_scales"],
                        packed["down_super"],
                    )
                    if d_has_sup
                    else dequant_sym_w3_fp16(
                        packed["down_w_lo"], packed["down_w_hi"], packed["down_scales"]
                    )
                )
            rec_meta["down_metrics"] = _reconstruction_metrics(dn_t, dn_rec)
            dn_m = rec_meta["down_metrics"]
            log_line = (
                f"[{tag}] L{layer_idx:02d}: {layer_bytes / (1024**2):.2f} MiB in {elapsed:.2f}s "
                f"(down SNR={dn_m['snr_db']}dB cos={dn_m['cosine']})"
            )
            del dn_rec
        else:
            assert gu_t is not None and dn_t is not None
            gu_rec, dn_rec = dequant_packed_scheme_layer(packed)
            rec_meta["gate_up_metrics"] = _reconstruction_metrics(gu_t, gu_rec)
            rec_meta["down_metrics"] = _reconstruction_metrics(dn_t, dn_rec)
            gu_m = rec_meta["gate_up_metrics"]
            dn_m = rec_meta["down_metrics"]
            log_line = (
                f"[{tag}] L{layer_idx:02d}: {layer_bytes / (1024**2):.2f} MiB in {elapsed:.2f}s "
                f"(gate_up SNR={gu_m['snr_db']}dB cos={gu_m['cosine']}, "
                f"down SNR={dn_m['snr_db']}dB cos={dn_m['cosine']})"
            )
            del gu_rec, dn_rec
    else:
        log_line = f"[{tag}] L{layer_idx:02d}: {layer_bytes / (1024**2):.2f} MiB in {elapsed:.2f}s"
    return layer_idx, rec_meta, log_line


def _layer_cache_is_valid(
    out_dir: Path,
    rec_meta: dict[str, Any],
    *,
    want_gu_w4: bool,
    want_dn_w3: bool | None = None,
) -> bool:
    if "gate_w_lo" not in rec_meta or not isinstance(rec_meta["gate_w_lo"], dict):
        return False
    disk_gu_w4 = len(rec_meta["gate_w_lo"].get("shape", ())) == 5
    if disk_gu_w4 != want_gu_w4:
        return False
    if want_dn_w3 is not None and ("down_w_lo" in rec_meta) != want_dn_w3:
        return False
    for info in rec_meta.values():
        if not isinstance(info, dict) or "file" not in info:
            continue
        p = out_dir / info["file"]
        if not p.is_file() or p.stat().st_size != int(info["nbytes"]):
            return False
    return True


def export_sym_moe_layers(
    bf16_dir: Path,
    out_dir: Path,
    *,
    scheme: str = W3W4_G64_SCHEME,
    l38_gu_w4: bool = True,
    w4_gu_layers: Any = None,
    w3_dn_layers: Any = None,
    layers: str = "all",
    device: str = "cpu",
    chunk_experts: int = 2,
    workers: int = 1,
    threads: int = 16,
    skip_existing: bool = False,
    compute_metrics: bool = True,
) -> dict[str, Any]:
    """Export BF16 routed MoE experts for `scheme` (S3a, U1, S1a, S1b, S2a) to Kirin X90 binary cache + manifest.json."""
    if scheme not in BF16_SYMMETRIC_SCHEMES:
        raise KeyError(
            f"Unknown scheme {scheme!r}; valid: {sorted(BF16_SYMMETRIC_SCHEMES)}"
        )
    bf16_dir = Path(bf16_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_path = bf16_dir / "config.json"
    num_layers = 40
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tc = cfg.get("text_config", cfg)
        num_layers = int(
            tc.get("num_hidden_layers", len(tc.get("layer_types", [])) or 40)
        )

    scheme_cfg = BF16_SYMMETRIC_SCHEMES[scheme]
    target_layers = _parse_layers_spec(layers, num_layers)
    w4_set = parse_w4_gu_layers(
        w4_gu_layers, l38_gu_w4=l38_gu_w4, num_layers=num_layers
    )
    w3_dn_set = parse_w3_dn_layers(
        w3_dn_layers, default_dn_bits=int(scheme_cfg["dn_bits"]), num_layers=num_layers
    )
    w4_sorted = sorted(w4_set)
    w3_dn_sorted = sorted(w3_dn_set)
    eff_l38_w4 = 38 in w4_set
    wm = _discover_hf_weight_map(bf16_dir)

    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_w4 = manifest.get("w4_gu_layers")
        if existing_w4 is None:
            existing_w4 = (
                [38]
                if bool(manifest.get("l38_gu_w4", True)) and 38 < num_layers
                else []
            )
        existing_dn = manifest.get("w3_dn_layers")
        if existing_dn is None:
            existing_dn = (
                list(range(num_layers)) if int(scheme_cfg["dn_bits"]) == 3 else []
            )
        if (
            manifest.get("scheme") != scheme
            or sorted(int(x) for x in existing_w4) != w4_sorted
            or sorted(int(x) for x in existing_dn) != w3_dn_sorted
        ):
            raise ValueError(
                f"Existing {manifest_path} has scheme={manifest.get('scheme')!r}, "
                f"w4_gu_layers={existing_w4}, w3_dn_layers={existing_dn}; use a clean --out-dir"
            )
        manifest["w4_gu_layers"] = w4_sorted
        manifest["w3_dn_layers"] = w3_dn_sorted
        manifest["l38_gu_w4"] = eff_l38_w4
        manifest["storage_40l"] = compute_scheme_storage(
            scheme, w4_gu_layers=w4_sorted, w3_dn_layers=w3_dn_sorted
        )
    else:
        manifest = {
            "scheme": scheme,
            "l38_gu_w4": eff_l38_w4,
            "w4_gu_layers": w4_sorted,
            "w3_dn_layers": w3_dn_sorted,
            **scheme_cfg,
            "alphas": list(ALPHAS_DEFAULT),
            "storage_40l": compute_scheme_storage(
                scheme, w4_gu_layers=w4_sorted, w3_dn_layers=w3_dn_sorted
            ),
            "layers": {},
        }

    pending_tasks: list[dict[str, Any]] = []
    for layer_idx in target_layers:
        want_w4 = layer_idx in w4_set
        want_dn_w3 = layer_idx in w3_dn_set
        existing_rec = manifest.get("layers", {}).get(str(layer_idx))
        if (
            skip_existing
            and existing_rec is not None
            and _layer_cache_is_valid(
                out_dir, existing_rec, want_gu_w4=want_w4, want_dn_w3=want_dn_w3
            )
        ):
            print(
                f"[{scheme}] L{layer_idx:02d}: skipped (already valid on disk)",
                flush=True,
            )
            continue
        pending_tasks.append(
            {
                "bf16_dir": str(bf16_dir),
                "out_dir": str(out_dir),
                "wm": wm,
                "layer_idx": layer_idx,
                "scheme": scheme,
                "gu_is_w4": want_w4,
                "dn_is_w3": want_dn_w3,
                "gate_up_only": False,
                "device": device,
                "chunk_experts": chunk_experts,
                "threads": threads,
                "compute_metrics": compute_metrics,
            }
        )

    if workers <= 1 or len(pending_tasks) <= 1 or device != "cpu":
        for task in pending_tasks:
            lid, rec_meta, log_line = _export_one_layer_task(task)
            manifest["layers"][str(lid)] = rec_meta
            manifest_path.write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
            print(log_line, flush=True)
    else:
        max_w = min(int(workers), len(pending_tasks))
        spawn_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max_w, mp_context=spawn_ctx) as pool:
            futs = [pool.submit(_export_one_layer_task, t) for t in pending_tasks]
            for fut in as_completed(futs):
                lid, rec_meta, log_line = fut.result()
                manifest["layers"][str(lid)] = rec_meta
                sorted_layers = {
                    str(k): manifest["layers"][str(k)]
                    for k in sorted(int(x) for x in manifest["layers"])
                }
                manifest["layers"] = sorted_layers
                manifest_path.write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                )
                print(log_line, flush=True)

    sorted_layers = {
        str(k): manifest["layers"][str(k)]
        for k in sorted(int(x) for x in manifest["layers"])
    }
    manifest["layers"] = sorted_layers
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def export_w4_gu_overrides(
    bf16_dir: Path,
    moe_dir: Path,
    *,
    layers: str,
    scheme: str = W3W4_G64_SCHEME,
    device: str = "cpu",
    chunk_experts: int = 2,
    workers: int = 1,
    threads: int = 16,
    skip_existing: bool = True,
    compute_metrics: bool = True,
) -> dict[str, Any]:
    """Export companion W4 Gate+Up override binaries into `<moe_dir>/w4_gu_overrides/` for fast TK=1 upgrades."""
    bf16_dir = Path(bf16_dir).resolve()
    ovr_dir = Path(moe_dir).resolve() / "w4_gu_overrides"
    ovr_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = bf16_dir / "config.json"
    num_layers = 40
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tc = cfg.get("text_config", cfg)
        num_layers = int(
            tc.get("num_hidden_layers", len(tc.get("layer_types", [])) or 40)
        )

    target_layers = _parse_layers_spec(layers, num_layers)
    wm = _discover_hf_weight_map(bf16_dir)
    manifest_path = ovr_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"scheme": scheme, "override_type": "gate_up_w4", "layers": {}}

    pending_tasks: list[dict[str, Any]] = []
    for layer_idx in target_layers:
        existing_rec = manifest.get("layers", {}).get(str(layer_idx))
        if (
            skip_existing
            and existing_rec is not None
            and _layer_cache_is_valid(ovr_dir, existing_rec, want_gu_w4=True)
        ):
            print(
                f"[{scheme}:w4_gu_ovr] L{layer_idx:02d}: skipped (already valid on disk)",
                flush=True,
            )
            continue
        pending_tasks.append(
            {
                "bf16_dir": str(bf16_dir),
                "out_dir": str(ovr_dir),
                "wm": wm,
                "layer_idx": layer_idx,
                "scheme": scheme,
                "gu_is_w4": True,
                "gate_up_only": True,
                "device": device,
                "chunk_experts": chunk_experts,
                "threads": threads,
                "compute_metrics": compute_metrics,
            }
        )

    if workers <= 1 or len(pending_tasks) <= 1 or device != "cpu":
        for task in pending_tasks:
            lid, rec_meta, log_line = _export_one_layer_task(task)
            manifest["layers"][str(lid)] = rec_meta
            manifest_path.write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
            print(log_line, flush=True)
    else:
        max_w = min(int(workers), len(pending_tasks))
        spawn_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max_w, mp_context=spawn_ctx) as pool:
            futs = [pool.submit(_export_one_layer_task, t) for t in pending_tasks]
            for fut in as_completed(futs):
                lid, rec_meta, log_line = fut.result()
                manifest["layers"][str(lid)] = rec_meta
                manifest_path.write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                )
                print(log_line, flush=True)

    manifest["layers"] = {
        str(k): manifest["layers"][str(k)]
        for k in sorted(int(x) for x in manifest["layers"])
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _down_override_cache_is_valid(
    out_dir: Path, rec_meta: dict[str, Any], *, want_dn_w3: bool
) -> bool:
    has_w3 = "down_w_lo" in rec_meta and "down_w_hi" in rec_meta
    if has_w3 != want_dn_w3:
        return False
    for info in rec_meta.values():
        if not isinstance(info, dict) or "file" not in info:
            continue
        p = out_dir / info["file"]
        if not p.is_file() or p.stat().st_size != int(info["nbytes"]):
            return False
    return True


def export_w3_dn_overrides(
    bf16_dir: Path,
    moe_dir: Path,
    *,
    layers: str = U1_16G_W3_DN_LAYERS,
    scheme: str = W3W4_G64_SCHEME,
    device: str = "cpu",
    chunk_experts: int = 2,
    workers: int = 1,
    threads: int = 16,
    skip_existing: bool = True,
    compute_metrics: bool = True,
) -> dict[str, Any]:
    """Export companion W3 Down override binaries into `<moe_dir>/w3_dn_overrides/` for U1 16 GiB upgrades."""
    bf16_dir = Path(bf16_dir).resolve()
    ovr_dir = Path(moe_dir).resolve() / "w3_dn_overrides"
    ovr_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = bf16_dir / "config.json"
    num_layers = 40
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        tc = cfg.get("text_config", cfg)
        num_layers = int(
            tc.get("num_hidden_layers", len(tc.get("layer_types", [])) or 40)
        )

    target_layers = _parse_layers_spec(layers, num_layers)
    wm = _discover_hf_weight_map(bf16_dir)
    manifest_path = ovr_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"scheme": scheme, "override_type": "down_w3", "layers": {}}

    pending_tasks: list[dict[str, Any]] = []
    for layer_idx in target_layers:
        existing_rec = manifest.get("layers", {}).get(str(layer_idx))
        if (
            skip_existing
            and existing_rec is not None
            and _down_override_cache_is_valid(ovr_dir, existing_rec, want_dn_w3=True)
        ):
            print(
                f"[{scheme}:w3_dn_ovr] L{layer_idx:02d}: skipped (already valid on disk)",
                flush=True,
            )
            continue
        pending_tasks.append(
            {
                "bf16_dir": str(bf16_dir),
                "out_dir": str(ovr_dir),
                "wm": wm,
                "layer_idx": layer_idx,
                "scheme": scheme,
                "dn_is_w3": True,
                "down_only": True,
                "device": device,
                "chunk_experts": chunk_experts,
                "threads": threads,
                "compute_metrics": compute_metrics,
            }
        )

    if workers <= 1 or len(pending_tasks) <= 1 or device != "cpu":
        for task in pending_tasks:
            lid, rec_meta, log_line = _export_one_layer_task(task)
            manifest["layers"][str(lid)] = rec_meta
            manifest_path.write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            )
            print(log_line, flush=True)
    else:
        max_w = min(int(workers), len(pending_tasks))
        spawn_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max_w, mp_context=spawn_ctx) as pool:
            futs = [pool.submit(_export_one_layer_task, t) for t in pending_tasks]
            for fut in as_completed(futs):
                lid, rec_meta, log_line = fut.result()
                manifest["layers"][str(lid)] = rec_meta
                manifest_path.write_text(
                    json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
                )
                print(log_line, flush=True)

    manifest["layers"] = {
        str(k): manifest["layers"][str(k)]
        for k in sorted(int(x) for x in manifest["layers"])
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def export_w3w4_g64_layers(
    bf16_dir: Path,
    out_dir: Path,
    *,
    layers: str = "all",
    l38_gu_w4: bool = True,
    w4_gu_layers: Any = None,
    w3_dn_layers: Any = None,
    device: str = "cpu",
    chunk_experts: int = 2,
    workers: int = 1,
    threads: int = 16,
    skip_existing: bool = False,
    compute_metrics: bool = True,
) -> dict[str, Any]:
    """Export BF16 routed MoE experts for S3a / U1 (W3W4_G64 + selective W4 GU / W3 DN) to binary cache."""
    return export_sym_moe_layers(
        bf16_dir,
        out_dir,
        scheme=W3W4_G64_SCHEME,
        l38_gu_w4=l38_gu_w4,
        w4_gu_layers=w4_gu_layers,
        w3_dn_layers=w3_dn_layers,
        layers=layers,
        device=device,
        chunk_experts=chunk_experts,
        workers=workers,
        threads=threads,
        skip_existing=skip_existing,
        compute_metrics=compute_metrics,
    )


def kirin_x90_expert_op_profile(
    group_size: int, w4_down: bool = False, s8_super: bool = False
) -> dict:
    """Analytical per-expert Kirin X90 (dav-l300, ai_cores=1) Cube/FIX/Vector instruction model.

    Counts full-width 256-byte SIMD Vector instructions for one expert (Gate+Up [2048->1024] + Down [512->2048])
    at batch=1 against PR #32 ISTA Q3_K (G=16 W2_G16 asym / W3_G16 sym).
    """
    if group_size == 16:
        return {
            "cube_k": 64,
            "cube_mmad_tiles": 184,
            "fix_l0c_to_ub_transfers": 184,
            "vec_acc_ops_w2_asym": 43008,
            "vec_acc_ops_w3_sym": 23808,
            "vec_unpack_ops_half64": 79872,
            "max_1d_dma_bytes": 32768,
        }
    assert group_size in (32, 64)
    sub_per_k128 = 128 // group_size
    chunk512_k128_steps = (1024 // 512) * (2048 // 128) + (2048 // 512) * (512 // 128)
    lanes_per_512 = 512 // 64
    if not s8_super:
        ops_per_lane = 1 + 5 * sub_per_k128 + 3
        scale_cast_ops = 0
    else:
        ops_per_lane = 3 + 5 * sub_per_k128 + 4
        scale_cast_ops = 48 * sub_per_k128 * (512 // 128)
    vec_acc_ops = chunk512_k128_steps * lanes_per_512 * ops_per_lane + scale_cast_ops

    k64_chunks_w3 = 64 + (0 if w4_down else 32)
    vec_unpack_ops_full128 = k64_chunks_w3 * 368
    return {
        "cube_k": 128,
        "cube_mmad_tiles": 92,
        "fix_l0c_to_ub_transfers": 92,
        "vec_acc_ops": vec_acc_ops,
        "vec_acc_reduction_vs_w2_g16": round(43008.0 / vec_acc_ops, 2),
        "vec_acc_reduction_vs_w3_g16": round(23808.0 / vec_acc_ops, 2),
        "vec_unpack_ops_full128": vec_unpack_ops_full128,
        "vec_unpack_reduction_vs_g16_w3": round(
            79872.0 / max(vec_unpack_ops_full128, 1), 2
        ),
        "max_1d_dma_bytes": 32768,
    }


def _build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Export Qwen4 BF16 Routed MoE layers to Kirin X90 zero-min symmetric cache (default: U1-16G)."
    )
    ap.add_argument(
        "--bf16-dir",
        type=Path,
        required=True,
        help="Official BF16 HuggingFace checkpoint directory",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for packed layer binaries + manifest.json",
    )
    ap.add_argument(
        "--scheme",
        type=str,
        default=W3W4_G64_SCHEME,
        choices=tuple(BF16_SYMMETRIC_SCHEMES.keys()),
        help="Zero-min symmetric quantization scheme (default: s3a_bf16_w3w4_g64 with U1-16G preset)",
    )
    ap.add_argument(
        "--no-l38-gu-w4",
        action="store_true",
        help="Disable L38 Gate+Up W4 outlier promotion (use uniform W3 Gate+Up across all 40 layers)",
    )
    ap.add_argument(
        "--w4-gu-layers",
        type=str,
        default=None,
        help="Comma/range layer indices whose Gate+Up uses W4 (TK=1, +64 MiB/layer), e.g. '0,1,2,3,7,9,38' or 'none'",
    )
    ap.add_argument(
        "--w4-gu-overrides-only",
        action="store_true",
        help="Export ONLY companion W4 Gate+Up override binaries into <out-dir>/w4_gu_overrides/ for --layers",
    )
    ap.add_argument(
        "--w3-dn-layers",
        type=str,
        default=None,
        help="Comma/range layer indices whose Down uses W3 (-32 MiB/layer vs W4), e.g. '4-6,8,10-37,39' for U1-16G",
    )
    ap.add_argument(
        "--w3-dn-overrides-only",
        action="store_true",
        help="Export ONLY companion W3 Down override binaries into <out-dir>/w3_dn_overrides/ for --layers",
    )
    ap.add_argument(
        "--u1-16g",
        action="store_true",
        help="Explicitly apply U1-16G MoE preset (default when --scheme=s3a_bf16_w3w4_g64 and no override flags are set)",
    )
    ap.add_argument(
        "--no-u1-16g",
        action="store_true",
        help="Disable the default U1-16G preset (fall back to base W3W4_G64 / explicit layer flags)",
    )
    ap.add_argument(
        "--s3d",
        action="store_true",
        help="Apply S3d 18 GiB MoE preset (--w4-gu-layers 0,1,2,3,6,7,9,12,14,38, all Down W4_G64)",
    )
    ap.add_argument(
        "--layers",
        type=str,
        default="all",
        help="Comma/range layer filter, e.g. 'all', '0,15', '0-3'",
    )
    ap.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="PyTorch compute device (e.g. 'cpu', 'cuda', 'npu:3')",
    )
    ap.add_argument(
        "--chunk-experts",
        type=int,
        default=2,
        help="Experts per L3-resident batch on CPU (default: 2)",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel worker processes on CPU (default: 1)",
    )
    ap.add_argument(
        "--threads",
        type=int,
        default=16,
        help="PyTorch CPU threads per worker (default: 16)",
    )
    ap.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip layers already exported & validated in manifest.json",
    )
    ap.add_argument(
        "--no-metrics",
        action="store_true",
        help="Skip BF16 reconstruction SNR/cosine calculation",
    )
    return ap


def resolve_pack_cli_args(
    args: argparse.Namespace, ap: argparse.ArgumentParser
) -> argparse.Namespace:
    if args.s3d and args.u1_16g:
        ap.error("--s3d and --u1-16g are mutually exclusive")
    if args.u1_16g and args.no_u1_16g:
        ap.error("--u1-16g and --no-u1-16g are mutually exclusive")
    if args.s3d and args.no_l38_gu_w4:
        ap.error("--s3d and --no-l38-gu-w4 are mutually exclusive")
    if args.s3d and args.w3_dn_layers is not None:
        ap.error("--s3d and --w3-dn-layers are mutually exclusive")
    if args.w4_gu_overrides_only and args.w3_dn_overrides_only:
        ap.error(
            "--w4-gu-overrides-only and --w3-dn-overrides-only are mutually exclusive"
        )

    if args.s3d:
        if args.w4_gu_layers is None:
            args.w4_gu_layers = S3D_W4_GU_LAYERS
    else:
        default_u1 = (
            args.scheme == W3W4_G64_SCHEME
            and not args.no_u1_16g
            and not args.no_l38_gu_w4
            and not args.w4_gu_overrides_only
            and not args.w3_dn_overrides_only
            and args.w4_gu_layers is None
            and args.w3_dn_layers is None
        )
        if args.u1_16g or default_u1:
            args.u1_16g = True
            if args.w4_gu_layers is None:
                args.w4_gu_layers = U1_16G_W4_GU_LAYERS
            if args.w3_dn_layers is None:
                args.w3_dn_layers = U1_16G_W3_DN_LAYERS

    if args.w4_gu_layers is not None and args.no_l38_gu_w4:
        ap.error(
            "--w4-gu-layers and --no-l38-gu-w4 are mutually exclusive (use --w4-gu-layers none for 0 W4 layers)"
        )
    return args


def main(argv: list[str] | None = None) -> int:
    ap = _build_cli_parser()
    args = resolve_pack_cli_args(ap.parse_args(argv), ap)
    if args.threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(args.threads)
        if args.workers <= 1:
            import torch

            torch.set_num_threads(args.threads)
    if args.w4_gu_overrides_only:
        export_w4_gu_overrides(
            args.bf16_dir,
            args.out_dir,
            layers=args.layers,
            scheme=args.scheme,
            device=args.device,
            chunk_experts=args.chunk_experts,
            workers=args.workers,
            threads=args.threads,
            skip_existing=args.skip_existing,
            compute_metrics=not args.no_metrics,
        )
    elif args.w3_dn_overrides_only:
        dn_layers = (
            args.w3_dn_layers
            if (args.layers == "all" and args.w3_dn_layers is not None)
            else args.layers
        )
        export_w3_dn_overrides(
            args.bf16_dir,
            args.out_dir,
            layers=dn_layers,
            scheme=args.scheme,
            device=args.device,
            chunk_experts=args.chunk_experts,
            workers=args.workers,
            threads=args.threads,
            skip_existing=args.skip_existing,
            compute_metrics=not args.no_metrics,
        )
    else:
        export_sym_moe_layers(
            args.bf16_dir,
            args.out_dir,
            scheme=args.scheme,
            l38_gu_w4=not args.no_l38_gu_w4,
            w4_gu_layers=args.w4_gu_layers,
            w3_dn_layers=args.w3_dn_layers,
            layers=args.layers,
            device=args.device,
            chunk_experts=args.chunk_experts,
            workers=args.workers,
            threads=args.threads,
            skip_existing=args.skip_existing,
            compute_metrics=not args.no_metrics,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
