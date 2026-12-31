#!/usr/bin/env python3
"""Lossless Offline Packer & 40-Layer CPU FP32 Golden Parity Gate for TAP Low-IO v2 (TOC v7).

Produces KirinX90 (dav-l300) TOC v7 banks for
`AgentInfer/Qwen4_35B_A3B-W3W4-t00574080-TAP-LowIO-v2`:
  - Routed Experts (30,720 matrices): lossless `W3_G128_MTAIL` (fmt=11, 1,277,952 B/expert).
    Frozen 3-bit integer codes (q in [0..7]); per-G128 FP16 scales (S*512) and M_tail
    (min*16) rescaled by `alpha_total = alpha_runc * alpha_v2`.
  - Attention (100 native FlexAda W4G128 matrices + 30 BF16->AW4 GDN `in_proj_z`):
    canonical `AW4_B128` (fmt=9, 139,264 B/chunk) with UNSCALED `1.0 * m_eff` FP16:
      [0 .. 131,072):       2 spans x 65,536 B FRACTAL_ZN signed int4 (`s4 = q - 8`)
      [131,072 .. 135,168): 2 spans x 2,048 B FP16 `scale * 512.0` (`[4(g128), 256(n)]`)
      [135,168 .. 139,264): 2 spans x 2,048 B FP16 `1.0 * m_eff` where `m_eff = min + 8.0 * scale`
    Reconstructs as `w = float(m_eff_f16) + s4 * (float(s512_f16) / 512.0)`, bit-compatible
    with `pack_t00574080_v66.py`, `pack_df2_g2_w4g128.py`, `dec70_df2_gemm_aw4.inl`,
    `pf70_df2_ctx.cpp`, and `dec70_freelong.h`.
    Applies exact `PERM_T2I` head permutation on GDN `in_proj_qkv` V rows [4096:8192],
    GDN `in_proj_z` rows [0:4096], and GDN `out_proj` K-axis (32 heads x 128 cols).
  - Calibrated Trunk (40 routers, 40x3 shared experts, 40x2 attn+mlp HCs, 154 norms):
    freshly packed into canonical `W8_G256` (fmt=10, 132,096 B/ch, scale*512), FP16
    inject weights, and FP32 norms (`+1.0` on zero-centered RMSNorms; NO `+1.0` on
    `linear_attn.norm` and `shared_expert_gate`).
  - Bank 40: Unified Target+Draft `SymW4_B128` `lm_head` (fmt=7, bit-exact to Qwen4-35B-A3B
    BF16 source) + calibrated `output_hc` (`out_hc_norm + 1.0`, W8_G256 down/up).
  - `ar_toc.bin`: magic=`0x34365241` ("AR64"), version=`7`, nLayers=`40`,
    expStride=`1277952`, expUpOff=`409600`, expDnOff=`819200`, pleBank=`3`,
    pleOff=`353998848`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import struct
import time
import zlib
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

TOC_MAGIC = 0x34365241
TOC_VERSION_V5 = 5
TOC_VERSION_V6 = 6
TOC_VERSION_V7 = 7
N_LAYERS = 40

W3_GRP_B = 12800
W3_CHUNK_B = 102400
W3_MTAIL_B = 49152
W3_EXP_UP = 4 * W3_CHUNK_B  # 409,600 B
W3_EXP_DN = 8 * W3_CHUNK_B  # 819,200 B
W3_EXP_MT = 12 * W3_CHUNK_B  # 1,228,800 B
W3_EXP_B = W3_EXP_MT + W3_MTAIL_B  # 1,277,952 B
W3_SLAB_B = 256 * W3_EXP_B  # 327,155,712 B

W8_CH = 132096
SYMW4_CH = 135168
AW4_CH = 139264
QIDX_STRIDE = 12 * W8_CH + 512 + 512  # 1,586,176 B
DEFAULT_OUT_HC = (262225920, 262258688, 264372224, 266485760)
PLE_OFF_V7 = 353998848

PERM_T2I_LIST = [2 * i for i in range(16)] + [2 * i + 1 for i in range(16)]
PERM_T2I = (
    np.array(PERM_T2I_LIST, dtype=np.int64) if np is not None else tuple(PERM_T2I_LIST)
)
INV_PERM_T2I = (
    np.argsort(PERM_T2I)
    if np is not None
    else tuple(sorted(range(32), key=lambda i: PERM_T2I_LIST[i]))
)

GOLDEN_SEED = 20261230


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def cos64(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-30))


def write_chunked(
    fb, data: bytes | bytearray | memoryview, chunk_bytes: int = 1048576
) -> None:
    """9P/drvfs-safe chunked writer with OSError backoff for WSL /mnt/e stability."""
    mv = memoryview(data)
    total = len(mv)
    pos = 0
    while pos < total:
        end = min(pos + chunk_bytes, total)
        piece = mv[pos:end]
        for att in range(10):
            try:
                written = fb.write(piece)
                if written is None:
                    written = len(piece)
                pos += written
                break
            except OSError:
                time.sleep(0.05 * (att + 1))
        else:
            raise OSError(f"write_chunked failed at pos={pos}/{total}")


def pread_safe(fd: int, nbytes: int, off: int) -> bytes:
    out = bytearray(nbytes)
    mv = memoryview(out)
    pos = 0
    while pos < nbytes:
        want = min(65536, nbytes - pos)
        for att in range(10):
            try:
                chunk = os.pread(fd, want, off + pos)
                break
            except OSError:
                time.sleep(0.05 * (att + 1))
        else:
            raise OSError(f"pread failed at off={off + pos} want={want}")
        if not chunk:
            raise EOFError(f"Short pread at {off + pos}")
        mv[pos : pos + len(chunk)] = chunk
        pos += len(chunk)
    return bytes(out)


def compute_layer_toc_v7(l: int, is_gdn: bool) -> tuple[tuple[int, ...], int, int]:
    """Deterministic 64B-aligned byte offsets for TOC v7 (W3_G128_MTAIL + AW4_B128 + W8_G256)."""
    pos = W3_SLAB_B

    def alloc(sz: int) -> int:
        nonlocal pos
        pos = (pos + 63) & ~63
        off = pos
        pos += sz
        return off

    if is_gdn:
        o_ba = alloc(96 * AW4_CH)
        o_bb = alloc(32 * AW4_CH)
    else:
        o_ba = alloc(64 * AW4_CH)
        o_bb = alloc(32 * AW4_CH)

    o_shgu = alloc(16 * W8_CH)
    o_shd = alloc(8 * W8_CH)
    o_han = alloc(8192 * 4)
    o_had = alloc(16 * W8_CH + 4 * 8192 * 2)
    o_hau = alloc(16 * W8_CH)
    o_hfn = alloc(8192 * 4)
    o_hfd = alloc(16 * W8_CH + 4 * 8192 * 2)
    o_hfu = alloc(16 * W8_CH)
    o_shg = alloc(2048 * 4)
    o_rt = alloc(4 * W8_CH)

    if is_gdn:
        extra = [
            alloc(32 * 4),  # ssm_a
            alloc(32 * 4),  # ssm_dt
            alloc(4 * 8192 * 4),  # ssm_conv1d
            alloc(128 * 4),  # ssm_norm
            alloc(64 * 2048 * 2),  # ssm_ba
        ]
    else:
        extra = [
            alloc(4 * AW4_CH),  # attn_k
            alloc(4 * AW4_CH),  # attn_v
            alloc(256 * 4),  # attn_q_norm
            alloc(256 * 4),  # attn_k_norm
            0,
        ]

    ple_off = 0
    if l == 3:
        ple_off = alloc(160 * W8_CH + 7 * 32768)
    pos = (pos + 63) & ~63
    row = (
        int(is_gdn),
        o_ba,
        o_bb,
        o_shgu,
        o_shd,
        o_han,
        o_had,
        o_hau,
        o_hfn,
        o_hfd,
        o_hfu,
        o_shg,
        o_rt,
        extra[0],
        extra[1],
        extra[2],
        extra[3],
        extra[4],
        pos,
    )
    return row, ple_off, pos


def build_toc_v7(
    out_hc: tuple[int, int, int, int] = DEFAULT_OUT_HC,
) -> tuple[bytes, tuple[int, ...], list[tuple[int, ...]], int]:
    rows = []
    ple_off_l3 = 0
    for l in range(N_LAYERS):
        row, ple_off, _ = compute_layer_toc_v7(l, is_gdn=(l % 4 != 3))
        rows.append(row)
        if l == 3:
            ple_off_l3 = ple_off
    assert ple_off_l3 == PLE_OFF_V7, (
        f"Unexpected ple_off_v7={ple_off_l3} != {PLE_OFF_V7}"
    )
    hdr = (
        TOC_MAGIC,
        TOC_VERSION_V7,
        N_LAYERS,
        W3_EXP_B,
        W3_EXP_UP,
        W3_EXP_DN,
        3,
        ple_off_l3,
    )
    buf = bytearray()
    buf.extend(struct.pack("<8I", *hdr))
    for row in rows:
        buf.extend(struct.pack("<19Q", *row))
    buf.extend(struct.pack("<4Q", *out_hc))
    assert len(buf) == 6144
    return bytes(buf), hdr, rows, ple_off_l3


def read_toc(toc_path: str, expected_version: int | None = None):
    with open(toc_path, "rb") as f:
        hdr = struct.unpack("<8I", f.read(32))
        assert hdr[0] == TOC_MAGIC and hdr[2] == N_LAYERS, f"Invalid TOC header {hdr}"
        if expected_version is not None:
            assert hdr[1] == expected_version, (
                f"Expected TOC v{expected_version}, got {hdr}"
            )
        rows = [struct.unpack("<19Q", f.read(152)) for _ in range(N_LAYERS)]
        out_hc = struct.unpack("<4Q", f.read(32))
    return hdr, rows, out_hc


def pack_aw4_b128(
    packed_u8: np.ndarray,
    scales_f32: np.ndarray,
    mins_f32: np.ndarray,
    alpha_f32: np.ndarray | None = None,
    bits: int = 4,
) -> tuple[bytes, float, float]:
    """Canonical AW4_B128 packer (139,264 B/chunk, fmt=9, UNSCALED 1.0 * m_eff FP16).

    Layout per 2-span chunk (139,264 B):
      [0 .. 65,536):        span 0 FRACTAL_ZN signed int4 (`s4 = q - bias`)
      [65,536 .. 131,072):  span 1 FRACTAL_ZN signed int4
      [131,072 .. 133,120): span 0 FP16 `scale * 512.0` (`[4(g128), 256(n)]`)
      [133,120 .. 135,168): span 1 FP16 `scale * 512.0`
      [135,168 .. 137,216): span 0 FP16 `1.0 * m_eff` (`m_eff = min + bias * scale`)
      [137,216 .. 139,264): span 1 FP16 `1.0 * m_eff`
    """
    N, K2 = packed_u8.shape
    K = K2 * 2
    assert N % 256 == 0 and K % 512 == 0, f"Bad AW4_B128 shape ({N}, {K})"
    nt, ks = N // 256, K // 512
    tot_sp = nt * ks
    assert tot_sp % 2 == 0, f"AW4_B128 requires even span count, got {tot_sp}"
    n_ch = tot_sp // 2
    bias = 8 if bits == 4 else 4

    lo = ((packed_u8 & 0x0F).astype(np.int8) - bias) & 0x0F
    hi = (((packed_u8 >> 4) & 0x0F).astype(np.int8) - bias) & 0x0F
    w_bytes = (lo | (hi << 4)).astype(np.uint8)
    w_sp = np.ascontiguousarray(
        w_bytes.reshape(nt, 256, ks, 8, 32).transpose(0, 2, 3, 1, 4)
    ).reshape(tot_sp, 65536)

    sc = scales_f32.astype(np.float32, copy=False)
    mn = mins_f32.astype(np.float32, copy=False)
    if alpha_f32 is not None:
        a = alpha_f32.astype(np.float32, copy=False)
        assert a.shape == sc.shape, f"alpha shape {a.shape} != scale shape {sc.shape}"
        sc = sc * a
        mn = mn * a

    sc512 = sc * 512.0
    m_eff = mn + float(bias) * sc
    max_sc512 = float(np.max(np.abs(sc512)))
    max_meff = float(np.max(np.abs(m_eff)))
    if max_sc512 > 65504.0 or not np.isfinite(max_sc512):
        raise ValueError(f"AW4_B128 scale*512 overflow/NaN: {max_sc512}")
    if max_meff > 65504.0 or not np.isfinite(max_meff):
        raise ValueError(f"AW4_B128 m_eff overflow/NaN: {max_meff}")

    s_u16 = np.ascontiguousarray(sc512.astype(np.float16)).view(np.uint16)
    m_u16 = np.ascontiguousarray(m_eff.astype(np.float16)).view(np.uint16)

    s_sp = (
        np.ascontiguousarray(s_u16.reshape(nt, 256, ks, 4).transpose(0, 2, 3, 1))
        .view(np.uint8)
        .reshape(tot_sp, 2048)
    )
    m_sp = (
        np.ascontiguousarray(m_u16.reshape(nt, 256, ks, 4).transpose(0, 2, 3, 1))
        .view(np.uint8)
        .reshape(tot_sp, 2048)
    )

    out = np.empty((n_ch, AW4_CH), dtype=np.uint8)
    out[:, 0:65536] = w_sp[0::2]
    out[:, 65536:131072] = w_sp[1::2]
    out[:, 131072:133120] = s_sp[0::2]
    out[:, 133120:135168] = s_sp[1::2]
    out[:, 135168:137216] = m_sp[0::2]
    out[:, 137216:139264] = m_sp[1::2]
    return out.tobytes(), max_sc512, max_meff


def unpack_aw4_b128_f32(
    buf: memoryview | bytes | np.ndarray, N: int, K: int
) -> np.ndarray:
    """Exact FP32 dequantizer for canonical AW4_B128 (139,264 B/chunk, UNSCALED 1.0 * m_eff)."""
    assert N % 256 == 0 and K % 512 == 0, f"Bad AW4_B128 shape ({N}, {K})"
    nt, ks = N // 256, K // 512
    tot_sp = nt * ks
    n_ch = tot_sp // 2
    ch = np.frombuffer(buf, dtype=np.uint8).reshape(n_ch, AW4_CH)

    w_sp = np.empty((tot_sp, 65536), dtype=np.uint8)
    w_sp[0::2] = ch[:, 0:65536]
    w_sp[1::2] = ch[:, 65536:131072]
    w_bytes = (
        w_sp.reshape(nt, ks, 8, 256, 32).transpose(0, 3, 1, 2, 4).reshape(N, K // 2)
    )

    lo = (w_bytes & 0x0F).astype(np.int8)
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = ((w_bytes >> 4) & 0x0F).astype(np.int8)
    hi = np.where(hi >= 8, hi - 16, hi)
    s4 = np.empty((N, K), dtype=np.float32)
    s4[:, 0::2] = lo.astype(np.float32)
    s4[:, 1::2] = hi.astype(np.float32)

    s_sp = np.empty((tot_sp, 2048), dtype=np.uint8)
    s_sp[0::2] = ch[:, 131072:133120]
    s_sp[1::2] = ch[:, 133120:135168]
    sc = (
        s_sp.view(np.float16)
        .reshape(nt, ks, 4, 256)
        .transpose(0, 3, 1, 2)
        .reshape(N, K // 128)
        .astype(np.float32)
        / 512.0
    )

    m_sp = np.empty((tot_sp, 2048), dtype=np.uint8)
    m_sp[0::2] = ch[:, 135168:137216]
    m_sp[1::2] = ch[:, 137216:139264]
    meff = (
        m_sp.view(np.float16)
        .reshape(nt, ks, 4, 256)
        .transpose(0, 3, 1, 2)
        .reshape(N, K // 128)
        .astype(np.float32)
    )

    return (meff[:, :, None] + s4.reshape(N, K // 128, 128) * sc[:, :, None]).reshape(
        N, K
    )


def patch_aw4_scales_inplace(
    buf_u8: np.ndarray, alpha_f32: np.ndarray
) -> tuple[float, float]:
    """Multiply BOTH S*512 and 1.0*m_eff planes inside an AW4_B128 buffer in-place by alpha_f32 [N, K//128]."""
    N, n_g = alpha_f32.shape
    K = n_g * 128
    assert N % 256 == 0 and K % 512 == 0
    nt, ks = N // 256, K // 512
    tot_sp = nt * ks
    n_ch = tot_sp // 2
    assert buf_u8.size == n_ch * AW4_CH, (
        f"AW4 size mismatch {buf_u8.size} vs {n_ch * AW4_CH}"
    )

    ch = buf_u8.reshape(n_ch, AW4_CH)
    a_sp = np.ascontiguousarray(
        alpha_f32.astype(np.float32, copy=False)
        .reshape(nt, 256, ks, 4)
        .transpose(0, 2, 3, 1)
    ).reshape(tot_sp, 1024)

    s_ev = ch[:, 131072:133120].view(np.float16).astype(np.float32) * a_sp[0::2]
    s_od = ch[:, 133120:135168].view(np.float16).astype(np.float32) * a_sp[1::2]
    m_ev = ch[:, 135168:137216].view(np.float16).astype(np.float32) * a_sp[0::2]
    m_od = ch[:, 137216:139264].view(np.float16).astype(np.float32) * a_sp[1::2]

    max_sc = float(max(np.max(np.abs(s_ev)), np.max(np.abs(s_od))))
    max_me = float(max(np.max(np.abs(m_ev)), np.max(np.abs(m_od))))
    if max_sc > 65504.0 or not np.isfinite(max_sc):
        raise ValueError(f"AW4 scale*512 overflow after alpha patch: {max_sc}")
    if max_me > 65504.0 or not np.isfinite(max_me):
        raise ValueError(f"AW4 m_eff overflow after alpha patch: {max_me}")

    ch[:, 131072:133120] = s_ev.astype(np.float16).view(np.uint8)
    ch[:, 133120:135168] = s_od.astype(np.float16).view(np.uint8)
    ch[:, 135168:137216] = m_ev.astype(np.float16).view(np.uint8)
    ch[:, 137216:139264] = m_od.astype(np.float16).view(np.uint8)
    return max_sc, max_me


def quant_f32_to_flexada_w4_mse(
    w_f32: np.ndarray,
    clip_steps: int = 16,
    clip_min: float = 0.70,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-G128 MSE-optimal affine W4G128 quantization (q in [0..15], row_lsb_first) for BF16 in_proj_z."""
    N, K = w_f32.shape
    assert K % 128 == 0
    wg = w_f32.astype(np.float32, copy=False).reshape(N, K // 128, 128)
    mn0 = np.min(wg, axis=-1, keepdims=True)
    mx0 = np.max(wg, axis=-1, keepdims=True)
    mid = 0.5 * (mn0 + mx0)
    half_r = 0.5 * (mx0 - mn0)

    best_err = np.full((N, K // 128), np.inf, dtype=np.float32)
    best_mn = mn0[..., 0].copy()
    best_sc = np.maximum((mx0[..., 0] - mn0[..., 0]) / 15.0, 1e-8).astype(np.float32)

    ratios = [1.0] if clip_steps <= 1 else list(np.linspace(clip_min, 1.0, clip_steps))
    for ratio in ratios:
        mn = mid - float(ratio) * half_r
        mx = mid + float(ratio) * half_r
        sc = np.maximum((mx - mn) / 15.0, 1e-8)
        q = np.clip(np.rint((wg - mn) / sc), 0, 15)
        err = np.sum(((mn + q * sc) - wg) ** 2, axis=-1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_mn = np.where(better, mn[..., 0], best_mn)
        best_sc = np.where(better, sc[..., 0], best_sc)

    q_u8 = (
        np.clip(np.rint((wg - best_mn[:, :, None]) / best_sc[:, :, None]), 0, 15)
        .astype(np.uint8)
        .reshape(N, K)
    )
    pk = (q_u8[:, 0::2] | (q_u8[:, 1::2] << 4)).astype(np.uint8)
    return pk, best_sc.astype(np.float32), best_mn.astype(np.float32)


def pack_w8_g256_general(w_f32: np.ndarray) -> tuple[bytes, float]:
    N, K = w_f32.shape
    assert N % 256 == 0 and K % 512 == 0, f"Bad W8_G256 shape ({N}, {K})"
    nt, ks = N // 256, K // 512
    tot_sp = nt * ks
    wg = w_f32.astype(np.float32, copy=False).reshape(N, K // 256, 256)
    amax = np.max(np.abs(wg), axis=-1)
    sc = np.maximum(amax / 127.0, 1e-8)
    sc512 = sc * 512.0
    max_sc512 = float(np.max(np.abs(sc512)))
    if max_sc512 > 65504.0 or not np.isfinite(max_sc512):
        raise ValueError(f"W8_G256 scale*512 overflow: {max_sc512}")
    s_f16 = np.ascontiguousarray(sc512.astype(np.float16))
    sc_eff = s_f16.astype(np.float32) / 512.0
    q_i8 = (
        np.clip(np.rint(wg / sc_eff[:, :, None]), -127, 127)
        .astype(np.int8)
        .reshape(N, K)
    )
    q_sp = (
        np.ascontiguousarray(
            q_i8.reshape(nt, 16, 16, ks, 2, 8, 32).transpose(0, 3, 4, 5, 1, 2, 6)
        )
        .view(np.uint8)
        .reshape(tot_sp, 131072)
    )
    s_sp = (
        np.ascontiguousarray(
            s_f16.view(np.uint16).reshape(nt, 256, ks, 2).transpose(0, 2, 3, 1)
        )
        .view(np.uint8)
        .reshape(tot_sp, 1024)
    )
    out = np.empty((tot_sp, W8_CH), dtype=np.uint8)
    out[:, 0:131072] = q_sp
    out[:, 131072:132096] = s_sp
    return out.tobytes(), max_sc512


def pack_w8_g256_k256(w_f32: np.ndarray) -> tuple[bytes, float]:
    N, K = w_f32.shape
    assert N % 512 == 0 and K == 256, f"Bad W8_G256_K256 shape ({N}, {K})"
    n_ch = N // 512
    wf = w_f32.astype(np.float32, copy=False)
    amax = np.max(np.abs(wf), axis=-1)
    sc = np.maximum(amax / 127.0, 1e-8)
    sc512 = sc * 512.0
    max_sc512 = float(np.max(np.abs(sc512)))
    if max_sc512 > 65504.0 or not np.isfinite(max_sc512):
        raise ValueError(f"W8_G256_K256 scale*512 overflow: {max_sc512}")
    s_f16 = np.ascontiguousarray(sc512.astype(np.float16))
    sc_eff = s_f16.astype(np.float32) / 512.0
    q_i8 = np.clip(np.rint(wf / sc_eff[:, None]), -127, 127).astype(np.int8)
    q_ch = (
        np.ascontiguousarray(
            q_i8.reshape(n_ch, 2, 16, 16, 8, 32).transpose(0, 1, 4, 2, 3, 5)
        )
        .view(np.uint8)
        .reshape(n_ch, 131072)
    )
    s_ch = (
        np.ascontiguousarray(s_f16.view(np.uint16).reshape(n_ch, 2, 256))
        .view(np.uint8)
        .reshape(n_ch, 1024)
    )
    out = np.empty((n_ch, W8_CH), dtype=np.uint8)
    out[:, 0:131072] = q_ch
    out[:, 131072:132096] = s_ch
    return out.tobytes(), max_sc512


def unpack_w8_g256_general(buf: memoryview | bytes, N: int, K: int) -> np.ndarray:
    nt, ks = N // 256, K // 512
    tot_sp = nt * ks
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(tot_sp, W8_CH)
    q_sp = arr[:, 0:131072].view(np.int8).reshape(nt, ks, 2, 8, 16, 16, 32)
    q = q_sp.transpose(0, 4, 5, 1, 2, 3, 6).reshape(N, K // 256, 256).astype(np.float32)
    s_sp = arr[:, 131072:132096].copy().view(np.float16).reshape(nt, ks, 2, 256)
    sc = s_sp.transpose(0, 3, 1, 2).reshape(N, K // 256).astype(np.float32) / 512.0
    return (q * sc[:, :, None]).reshape(N, K)


def unpack_w8_g256_k256(buf: memoryview | bytes, N: int) -> np.ndarray:
    n_ch = N // 512
    arr = np.frombuffer(buf, dtype=np.uint8).reshape(n_ch, W8_CH)
    q_ch = arr[:, 0:131072].view(np.int8).reshape(n_ch, 2, 8, 16, 16, 32)
    q = q_ch.transpose(0, 1, 3, 4, 2, 5).reshape(N, 256).astype(np.float32)
    sc = (
        arr[:, 131072:132096].copy().view(np.float16).reshape(N).astype(np.float32)
        / 512.0
    )
    return q * sc[:, None]


def unpack_w3_g128_proj_f32(
    main_bytes: memoryview | bytes, mtail_bytes: memoryview | bytes, is_down: bool
) -> np.ndarray:
    nt, ks = (8, 1) if is_down else (2, 4)
    sp = np.frombuffer(main_bytes, dtype=np.uint8).reshape(8, 4, W3_GRP_B)
    w3 = sp[:, :, 0:12288].reshape(8, 4, 16, 3, 256)
    s_f32 = sp[:, :, 12288:12800].copy().view(np.float16).astype(np.float32) / 512.0
    a0, a1, a2 = w3[:, :, :, 0, :], w3[:, :, :, 1, :], w3[:, :, :, 2, :]
    o0 = a0 & 0x77
    o1 = a1 & 0x77
    o2 = a2 & 0x77
    o3 = ((a0 & 0x88) >> 1) | ((a1 & 0x88) >> 2) | ((a2 & 0x88) >> 3)
    zn = np.stack([o0, o1, o2, o3], axis=3).reshape(nt, ks, 4, 2, 256, 32)
    pk = zn.transpose(0, 4, 1, 2, 3, 5).reshape(nt * 256, ks * 256)
    q = np.empty((nt * 256, ks * 512), dtype=np.float32)
    q[:, 0::2] = (pk & 0x0F).astype(np.float32)
    q[:, 1::2] = ((pk >> 4) & 0x0F).astype(np.float32)
    sc = s_f32.reshape(nt, ks, 4, 256).transpose(0, 3, 1, 2).reshape(nt * 256, ks * 4)
    if is_down:
        mn = (
            np.frombuffer(mtail_bytes, dtype=np.float16)
            .reshape(8, 4, 256)
            .transpose(0, 2, 1)
            .reshape(2048, 4)
            .astype(np.float32)
            / 16.0
        )
    else:
        mn = (
            np.frombuffer(mtail_bytes, dtype=np.float16)
            .reshape(2, 256, 16)
            .reshape(512, 16)
            .astype(np.float32)
            / 16.0
        )
    N, K = q.shape
    return (mn[:, :, None] + q.reshape(N, K // 128, 128) * sc[:, :, None]).reshape(N, K)


def unpack_symw4_b128_f32(buf: memoryview | bytes, N: int, K: int) -> np.ndarray:
    nt, ks = N // 256, K // 512
    tot_sp = nt * ks
    n_ch = tot_sp // 2
    ch = np.frombuffer(buf, dtype=np.uint8).reshape(n_ch, SYMW4_CH)
    w_sp = np.empty((tot_sp, 65536), dtype=np.uint8)
    w_sp[0::2] = ch[:, 0:65536]
    w_sp[1::2] = ch[:, 65536:131072]
    w_bytes = (
        w_sp.reshape(nt, ks, 8, 256, 32).transpose(0, 3, 1, 2, 4).reshape(N, K // 2)
    )
    lo = (w_bytes & 0x0F).astype(np.int8)
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = ((w_bytes >> 4) & 0x0F).astype(np.int8)
    hi = np.where(hi >= 8, hi - 16, hi)
    s4 = np.empty((N, K), dtype=np.float32)
    s4[:, 0::2] = lo.astype(np.float32)
    s4[:, 1::2] = hi.astype(np.float32)
    s_sp = np.empty((tot_sp, 2048), dtype=np.uint8)
    s_sp[0::2] = ch[:, 131072:133120]
    s_sp[1::2] = ch[:, 133120:135168]
    sc = (
        s_sp.view(np.float16)
        .reshape(nt, ks, 4, 256)
        .transpose(0, 3, 1, 2)
        .reshape(N, K // 128)
        .astype(np.float32)
        / 512.0
    )
    return (s4.reshape(N, K // 128, 128) * sc[:, :, None]).reshape(N, K)


def load_zbin(path: str) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        raw = zlib.decompress(f.read())
    hlen = struct.unpack_from("<I", raw, 0)[0]
    hdr = json.loads(raw[4 : 4 + hlen].decode("utf-8"))
    base = 4 + hlen
    out = {}
    for k, (dt, sh, off, _nb) in hdr.items():
        out[k] = np.frombuffer(
            raw, dtype=np.dtype(dt), count=int(np.prod(sh)), offset=base + off
        ).reshape(sh)
    return out


def read_flexada_shard(path: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fd = os.open(path, os.O_RDONLY)
    try:
        hl = struct.unpack("<Q", pread_safe(fd, 8, 0))[0]
        hdr = json.loads(pread_safe(fd, hl, 8))
        bo = 8 + hl
        res = {}
        for k in ("packed_codes", "scales", "minimums"):
            v = hdr[k]
            s0, s1 = v["data_offsets"]
            raw = pread_safe(fd, s1 - s0, bo + s0)
            dt, sh = v["dtype"], v["shape"]
            if dt == "U8":
                res[k] = np.frombuffer(raw, np.uint8).reshape(sh).copy()
            elif dt == "F32":
                res[k] = np.frombuffer(raw, np.float32).reshape(sh).copy()
            else:
                raise ValueError(f"Unexpected dtype {dt} for {k} in {path}")
        return res["packed_codes"], res["scales"], res["minimums"]
    finally:
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass
        os.close(fd)


def parse_flexada_attn_plan(flexada_dir: str) -> list[dict[str, str]]:
    """Map all 100 FlexAda W4G128 attention shard IDs across 40 layers."""
    layer_maps: list[dict[str, str]] = [{} for _ in range(N_LAYERS)]
    attn_cnt = 0
    with open(os.path.join(flexada_dir, "plan.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("op") != "gptq":
                continue
            k = r["key"]
            sid = r["id"]
            if ".mlp.experts." in k:
                continue
            l = int(k.split(".layers.")[1].split(".")[0])
            if ".linear_attn.in_proj_qkv." in k:
                layer_maps[l]["gdn.qkv"] = sid
            elif ".linear_attn.out_proj." in k:
                layer_maps[l]["gdn.out"] = sid
            elif ".self_attn.q_proj." in k:
                layer_maps[l]["qsa.q"] = sid
            elif ".self_attn.k_proj." in k:
                layer_maps[l]["qsa.k"] = sid
            elif ".self_attn.v_proj." in k:
                layer_maps[l]["qsa.v"] = sid
            elif ".self_attn.o_proj." in k:
                layer_maps[l]["qsa.o"] = sid
            else:
                raise ValueError(f"Unmapped non-expert GPTQ key: {k}")
            attn_cnt += 1
    assert attn_cnt == 100, f"Expected 100 FlexAda attention shards, got {attn_cnt}"
    for l in range(N_LAYERS):
        need = (
            {"gdn.qkv", "gdn.out"}
            if (l % 4 != 3)
            else {"qsa.q", "qsa.k", "qsa.v", "qsa.o"}
        )
        assert set(layer_maps[l].keys()) == need, (
            f"L{l} attention map mismatch: {layer_maps[l]}"
        )
    return layer_maps


def build_qwen_in_proj_z_locs(
    qwen_bf16_dir: str, in_proj_z_dir: str
) -> list[tuple[str, int, int] | None]:
    locs: list[tuple[str, int, int] | None] = [None] * N_LAYERS
    idx_path = (
        os.path.join(qwen_bf16_dir, "model.safetensors.index.json")
        if qwen_bf16_dir
        else ""
    )
    qwen_idx = (
        json.load(open(idx_path))["weight_map"]
        if idx_path and os.path.isfile(idx_path)
        else {}
    )
    st_hdr_cache: dict[str, tuple[int, dict]] = {}
    for l in range(N_LAYERS):
        if l % 4 == 3:
            continue
        fetched = (
            os.path.join(in_proj_z_dir, f"L{l:02d}_in_proj_z_bf16.bin")
            if in_proj_z_dir
            else ""
        )
        if fetched and os.path.isfile(fetched):
            locs[l] = (fetched, 0, 4096 * 2048 * 2)
            continue
        k = f"model.language_model.layers.{l}.linear_attn.in_proj_z.weight"
        if k in qwen_idx:
            sh = qwen_idx[k]
            p = os.path.join(qwen_bf16_dir, sh)
            if os.path.isfile(p):
                if sh not in st_hdr_cache:
                    with open(p, "rb") as f:
                        hl = struct.unpack("<Q", f.read(8))[0]
                        st_hdr_cache[sh] = (8 + hl, json.loads(f.read(hl)))
                bo, hdr = st_hdr_cache[sh]
                v = hdr[k]
                assert v["dtype"] == "BF16" and v["shape"] == [4096, 2048]
                s0, s1 = v["data_offsets"]
                locs[l] = (p, bo + s0, s1 - s0)
    return locs


def load_in_proj_z_bf16(loc: tuple[str, int, int]) -> np.ndarray:
    path, byte_off, nbytes = loc
    fd = os.open(path, os.O_RDONLY)
    try:
        raw = pread_safe(fd, nbytes, byte_off)
    finally:
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass
        os.close(fd)
    assert len(raw) == 4096 * 2048 * 2
    return (
        (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16)
        .view(np.float32)
        .reshape(4096, 2048)
    )


def pack_layer_bank_v7(
    l: int,
    base_w3_bank_path: str,
    patch_path: str,
    out_bank_path: str,
    v6_row: tuple[int, ...],
    v7_row: tuple[int, ...],
    v6_ple_off: int,
    v7_ple_off: int,
    flexada_dir: str = "",
    attn_shard_map: dict[str, str] | None = None,
    base_aw4_bank_path: str = "",
    v5_row: tuple[int, ...] | None = None,
    in_proj_z_loc: tuple[str, int, int] | None = None,
    in_proj_z_mse_steps: int = 16,
) -> dict[str, Any]:
    """Assemble one TOC v7 layer bank: W3_G128_MTAIL experts + AW4_B128 attention + W8_G256 trunk."""
    t0 = time.time()
    (
        is_gdn,
        o_ba,
        o_bb,
        o_shgu,
        o_shd,
        o_han,
        o_had,
        o_hau,
        o_hfn,
        o_hfd,
        o_hfu,
        o_shg,
        o_rt,
        ex0,
        ex1,
        ex2,
        ex3,
        ex4,
        bank_end,
    ) = v7_row
    assert bool(is_gdn) == (l % 4 != 3)

    is_zbin = patch_path.endswith(".zbin")
    p = load_zbin(patch_path) if is_zbin else np.load(patch_path)

    # Read W3 slab + unchanged aux/PLE slices from base TOC v6 W3 bank
    w3_fd = os.open(base_w3_bank_path, os.O_RDONLY)
    try:
        slab_ba = bytearray(pread_safe(w3_fd, W3_SLAB_B, 0))
        if is_gdn:
            gdn_aux_len = v6_row[18] - v6_row[13]
            gdn_aux_ba = bytearray(pread_safe(w3_fd, gdn_aux_len, v6_row[13]))
        else:
            gdn_aux_ba = bytearray()
        if l == 3:
            ple_len = v6_row[18] - v6_ple_off
            ple_ba = bytearray(pread_safe(w3_fd, ple_len, v6_ple_off))
        else:
            ple_ba = bytearray()
    finally:
        try:
            os.posix_fadvise(w3_fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass
        os.close(w3_fd)

    max_sc512 = 0.0
    max_m16 = 0.0
    max_aw4_sc512 = 0.0
    max_aw4_meff = 0.0

    # 1) Patch all 256 routed experts (W3_G128_MTAIL): frozen 3-bit codes, exact alpha rescaling on S*512 and M_tail*16
    a_gu = p["exp_gu_alpha"].astype(np.float32, copy=False)  # [256, 1024, 16]
    a_dn = p["exp_dn_alpha"].astype(np.float32, copy=False)  # [256, 2048, 4]
    slab = np.frombuffer(slab_ba, dtype=np.uint8).reshape(256, W3_EXP_B)

    a_g_sp = (
        a_gu[:, :512, :]
        .reshape(256, 2, 256, 4, 4)
        .transpose(0, 1, 3, 4, 2)
        .reshape(256, 8, 4, 256)
    )
    g_main = slab[:, 0:W3_EXP_UP].reshape(256, 8, 4, W3_GRP_B)
    sg = g_main[:, :, :, 12288:12800].view(np.float16).astype(np.float32) * a_g_sp
    max_sc512 = max(max_sc512, float(np.max(np.abs(sg))))
    g_main[:, :, :, 12288:12800] = sg.astype(np.float16).view(np.uint8)

    a_u_sp = (
        a_gu[:, 512:1024, :]
        .reshape(256, 2, 256, 4, 4)
        .transpose(0, 1, 3, 4, 2)
        .reshape(256, 8, 4, 256)
    )
    u_main = slab[:, W3_EXP_UP:W3_EXP_DN].reshape(256, 8, 4, W3_GRP_B)
    su = u_main[:, :, :, 12288:12800].view(np.float16).astype(np.float32) * a_u_sp
    max_sc512 = max(max_sc512, float(np.max(np.abs(su))))
    u_main[:, :, :, 12288:12800] = su.astype(np.float16).view(np.uint8)

    a_d_sp = a_dn.reshape(256, 8, 256, 4).transpose(0, 1, 3, 2)
    d_main = slab[:, W3_EXP_DN:W3_EXP_MT].reshape(256, 8, 4, W3_GRP_B)
    sd = d_main[:, :, :, 12288:12800].view(np.float16).astype(np.float32) * a_d_sp
    max_sc512 = max(max_sc512, float(np.max(np.abs(sd))))
    d_main[:, :, :, 12288:12800] = sd.astype(np.float16).view(np.uint8)

    mt_g = (
        slab[:, W3_EXP_MT : W3_EXP_MT + 16384]
        .view(np.float16)
        .reshape(256, 512, 16)
        .astype(np.float32)
        * a_gu[:, :512, :]
    )
    mt_u = (
        slab[:, W3_EXP_MT + 16384 : W3_EXP_MT + 32768]
        .view(np.float16)
        .reshape(256, 512, 16)
        .astype(np.float32)
        * a_gu[:, 512:1024, :]
    )
    mt_d = (
        slab[:, W3_EXP_MT + 32768 : W3_EXP_MT + 49152]
        .view(np.float16)
        .reshape(256, 8, 4, 256)
        .astype(np.float32)
        * a_d_sp
    )
    max_m16 = float(
        max(np.max(np.abs(mt_g)), np.max(np.abs(mt_u)), np.max(np.abs(mt_d)))
    )
    if max_sc512 > 65504.0 or max_m16 > 65504.0:
        raise ValueError(
            f"L{l} W3 FP16 overflow: max_sc512={max_sc512} max_m16={max_m16}"
        )
    slab[:, W3_EXP_MT : W3_EXP_MT + 16384] = (
        mt_g.astype(np.float16).view(np.uint8).reshape(256, 16384)
    )
    slab[:, W3_EXP_MT + 16384 : W3_EXP_MT + 32768] = (
        mt_u.astype(np.float16).view(np.uint8).reshape(256, 16384)
    )
    slab[:, W3_EXP_MT + 32768 : W3_EXP_MT + 49152] = (
        mt_d.astype(np.float16).view(np.uint8).reshape(256, 16384)
    )

    # 2) Build native FlexAda AW4_B128 Attention blobs (139,264 B/ch, UNSCALED 1.0 * m_eff)
    use_flexada = bool(flexada_dir and attn_shard_map)
    attn_k_blob = b""
    attn_v_blob = b""

    if use_flexada:
        assert attn_shard_map is not None
        if is_gdn:
            pk_qkv, sc_qkv, mn_qkv = read_flexada_shard(
                os.path.join(
                    flexada_dir, "shards", f"{attn_shard_map['gdn.qkv']}.safetensors"
                )
            )
            a_qkv = p["a_qkv"].astype(np.float32, copy=False)  # [8192, 16]
            pk_v = (
                pk_qkv[4096:8192].reshape(32, 128, 1024)[PERM_T2I].reshape(4096, 1024)
            )
            sc_v = sc_qkv[4096:8192].reshape(32, 128, 16)[PERM_T2I].reshape(4096, 16)
            mn_v = mn_qkv[4096:8192].reshape(32, 128, 16)[PERM_T2I].reshape(4096, 16)
            a_v = a_qkv[4096:8192].reshape(32, 128, 16)[PERM_T2I].reshape(4096, 16)

            qkv_blob, ms, mm = pack_aw4_b128(
                np.concatenate([pk_qkv[:4096], pk_v], axis=0),
                np.concatenate([sc_qkv[:4096], sc_v], axis=0),
                np.concatenate([mn_qkv[:4096], mn_v], axis=0),
                alpha_f32=np.concatenate([a_qkv[:4096], a_v], axis=0),
                bits=4,
            )
            max_aw4_sc512 = max(max_aw4_sc512, ms)
            max_aw4_meff = max(max_aw4_meff, mm)

            if in_proj_z_loc is not None:
                z_f32 = load_in_proj_z_bf16(in_proj_z_loc)
                z_f32 = z_f32.reshape(32, 128, 2048)[PERM_T2I].reshape(4096, 2048)
                pk_z, sc_z, mn_z = quant_f32_to_flexada_w4_mse(
                    z_f32, clip_steps=in_proj_z_mse_steps
                )
                z_blob, ms, mm = pack_aw4_b128(pk_z, sc_z, mn_z, alpha_f32=None, bits=4)
                max_aw4_sc512 = max(max_aw4_sc512, ms)
                max_aw4_meff = max(max_aw4_meff, mm)
            else:
                assert base_aw4_bank_path and v5_row is not None, (
                    f"L{l}: need --qwen-bf16-dir/--in-proj-z-dir or --base-aw4-dir for in_proj_z"
                )
                afd = os.open(base_aw4_bank_path, os.O_RDONLY)
                try:
                    z_blob = pread_safe(afd, 32 * AW4_CH, v5_row[1] + 64 * AW4_CH)
                finally:
                    os.close(afd)
            attn_ba_blob = qkv_blob + z_blob

            pk_o, sc_o, mn_o = read_flexada_shard(
                os.path.join(
                    flexada_dir, "shards", f"{attn_shard_map['gdn.out']}.safetensors"
                )
            )
            a_out = p["a_out"].astype(np.float32, copy=False)[:, PERM_T2I]
            pk_o2 = pk_o.reshape(2048, 32, 64)[:, PERM_T2I, :].reshape(2048, 2048)
            sc_o2 = sc_o.reshape(2048, 32)[:, PERM_T2I]
            mn_o2 = mn_o.reshape(2048, 32)[:, PERM_T2I]
            attn_bb_blob, ms, mm = pack_aw4_b128(
                pk_o2, sc_o2, mn_o2, alpha_f32=a_out, bits=4
            )
            max_aw4_sc512 = max(max_aw4_sc512, ms)
            max_aw4_meff = max(max_aw4_meff, mm)
        else:
            for key_sh, key_a, tgt in (
                ("qsa.q", "a_q_proj", "ba"),
                ("qsa.o", "a_o_proj", "bb"),
                ("qsa.k", "a_k_proj", "k"),
                ("qsa.v", "a_v_proj", "v"),
            ):
                pk, sc, mn = read_flexada_shard(
                    os.path.join(
                        flexada_dir, "shards", f"{attn_shard_map[key_sh]}.safetensors"
                    )
                )
                blob, ms, mm = pack_aw4_b128(
                    pk,
                    sc,
                    mn,
                    alpha_f32=p[key_a].astype(np.float32, copy=False),
                    bits=4,
                )
                max_aw4_sc512 = max(max_aw4_sc512, ms)
                max_aw4_meff = max(max_aw4_meff, mm)
                if tgt == "ba":
                    attn_ba_blob = blob
                elif tgt == "bb":
                    attn_bb_blob = blob
                elif tgt == "k":
                    attn_k_blob = blob
                else:
                    attn_v_blob = blob
    else:
        assert base_aw4_bank_path and v5_row is not None, (
            "Must supply --flexada-dir or --base-aw4-dir"
        )
        afd = os.open(base_aw4_bank_path, os.O_RDONLY)
        try:
            if is_gdn:
                ba_ba = bytearray(pread_safe(afd, 96 * AW4_CH, v5_row[1]))
                bb_ba = bytearray(pread_safe(afd, 32 * AW4_CH, v5_row[2]))
                a_qkv = p["a_qkv"].astype(np.float32, copy=False)
                a_v_perm = (
                    a_qkv[4096:8192].reshape(32, 128, 16)[PERM_T2I].reshape(4096, 16)
                )
                a_ba = np.concatenate(
                    [a_qkv[:4096], a_v_perm, np.ones((4096, 16), dtype=np.float32)],
                    axis=0,
                )
                ms, mm = patch_aw4_scales_inplace(
                    np.frombuffer(ba_ba, dtype=np.uint8), a_ba
                )
                max_aw4_sc512 = max(max_aw4_sc512, ms)
                max_aw4_meff = max(max_aw4_meff, mm)
                a_out = p["a_out"].astype(np.float32, copy=False)[:, PERM_T2I]
                ms, mm = patch_aw4_scales_inplace(
                    np.frombuffer(bb_ba, dtype=np.uint8), a_out
                )
                max_aw4_sc512 = max(max_aw4_sc512, ms)
                max_aw4_meff = max(max_aw4_meff, mm)
                attn_ba_blob = bytes(ba_ba)
                attn_bb_blob = bytes(bb_ba)
            else:
                ba_ba = bytearray(pread_safe(afd, 64 * AW4_CH, v5_row[1]))
                bb_ba = bytearray(pread_safe(afd, 32 * AW4_CH, v5_row[2]))
                k_ba = bytearray(pread_safe(afd, 4 * AW4_CH, v5_row[13]))
                v_ba = bytearray(pread_safe(afd, 4 * AW4_CH, v5_row[14]))
                for arr_ba, akey in (
                    (ba_ba, "a_q_proj"),
                    (bb_ba, "a_o_proj"),
                    (k_ba, "a_k_proj"),
                    (v_ba, "a_v_proj"),
                ):
                    ms, mm = patch_aw4_scales_inplace(
                        np.frombuffer(arr_ba, dtype=np.uint8),
                        p[akey].astype(np.float32, copy=False),
                    )
                    max_aw4_sc512 = max(max_aw4_sc512, ms)
                    max_aw4_meff = max(max_aw4_meff, mm)
                attn_ba_blob = bytes(ba_ba)
                attn_bb_blob = bytes(bb_ba)
                attn_k_blob = bytes(k_ba)
                attn_v_blob = bytes(v_ba)
        finally:
            try:
                os.posix_fadvise(afd, 0, 0, os.POSIX_FADV_DONTNEED)
            except Exception:
                pass
            os.close(afd)

    # 3) Build calibrated W8_G256 + FP16 + FP32 trunk blobs
    if is_zbin:
        b_shgu = p["b_shgu"].tobytes()
        b_shd = p["b_shd"].tobytes()
        b_han = p["b_han"].astype(np.float32).tobytes()
        b_had = p["b_had"].tobytes()
        b_hau = p["b_hau"].tobytes()
        b_hfn = p["b_hfn"].astype(np.float32).tobytes()
        b_hfd = p["b_hfd"].tobytes()
        b_hfu = p["b_hfu"].tobytes()
        b_shg = p["b_shg"].astype(np.float32).tobytes()
        b_rt = p["b_rt"].tobytes()
        if is_gdn:
            b_ssm_norm = p["b_ssm_norm"].astype(np.float32).tobytes()
        else:
            b_q_norm = p["b_q_norm"].astype(np.float32).tobytes()
            b_k_norm = p["b_k_norm"].astype(np.float32).tobytes()
        if l == 3:
            b_ple_norms = p["b_ple_norms"].astype(np.float32).tobytes()
    else:
        b_shg_w, m1 = pack_w8_g256_general(p["sh_gate"].astype(np.float32))
        b_shu_w, m2 = pack_w8_g256_general(p["sh_up"].astype(np.float32))
        b_shgu = b_shg_w + b_shu_w
        b_shd, m3 = pack_w8_g256_general(p["sh_down"].astype(np.float32))
        b_had_w, m4 = pack_w8_g256_general(p["had_w"].astype(np.float32))
        b_had = b_had_w + np.ascontiguousarray(p["had_i"].astype(np.float16)).tobytes()
        b_hau, m5 = pack_w8_g256_k256(p["hau_w"].astype(np.float32))
        b_hfd_w, m6 = pack_w8_g256_general(p["hfd_w"].astype(np.float32))
        b_hfd = b_hfd_w + np.ascontiguousarray(p["hfd_i"].astype(np.float16)).tobytes()
        b_hfu, m7 = pack_w8_g256_k256(p["hfu_w"].astype(np.float32))
        b_rt, m8 = pack_w8_g256_general(p["router"].astype(np.float32))
        max_sc512 = max(max_sc512, m1, m2, m3, m4, m5, m6, m7, m8)
        b_han = (p["han"].astype(np.float32) + 1.0).tobytes()
        b_hfn = (p["hfn"].astype(np.float32) + 1.0).tobytes()
        b_shg = np.ascontiguousarray(p["sh_gate_vec"].astype(np.float32)).tobytes()
        if is_gdn:
            b_ssm_norm = np.ascontiguousarray(
                p["ssm_norm"].astype(np.float32)
            ).tobytes()
        else:
            b_q_norm = (p["q_norm"].astype(np.float32) + 1.0).tobytes()
            b_k_norm = (p["k_norm"].astype(np.float32) + 1.0).tobytes()
        if l == 3:
            b_ple_norms = (
                (p["ple_nk"].astype(np.float32) + 1.0).tobytes()
                + (p["ple_nq"].astype(np.float32) + 1.0).tobytes()
                + (p["ple_nc"].astype(np.float32) + 1.0).tobytes()
            )

    if is_gdn:
        rel_ssm_norm = v6_row[16] - v6_row[13]
        assert len(b_ssm_norm) == 512
        gdn_aux_ba[rel_ssm_norm : rel_ssm_norm + 512] = b_ssm_norm

    if l == 3:
        rel_ple_norms = 160 * W8_CH
        assert len(b_ple_norms) == 3 * 32768
        ple_ba[rel_ple_norms : rel_ple_norms + 3 * 32768] = b_ple_norms

    # 4) Stream full TOC v7 bank with strict offset assertions on every section
    tmp_path = f"{out_bank_path}.tmp.{os.getpid()}"
    cur = 0
    with open(tmp_path, "wb") as fb:

        def write_at(expected_off: int, blob: bytes | bytearray) -> None:
            nonlocal cur
            pad = (64 - (cur & 63)) & 63
            if pad:
                write_chunked(fb, b"\x00" * pad)
                cur += pad
            assert cur == expected_off, (
                f"L{l} offset mismatch: cur={cur} != expected={expected_off}"
            )
            write_chunked(fb, blob)
            cur += len(blob)

        write_at(0, slab_ba)
        write_at(o_ba, attn_ba_blob)
        write_at(o_bb, attn_bb_blob)
        write_at(o_shgu, b_shgu)
        write_at(o_shd, b_shd)
        write_at(o_han, b_han)
        write_at(o_had, b_had)
        write_at(o_hau, b_hau)
        write_at(o_hfn, b_hfn)
        write_at(o_hfd, b_hfd)
        write_at(o_hfu, b_hfu)
        write_at(o_shg, b_shg)
        write_at(o_rt, b_rt)

        if is_gdn:
            write_at(ex0, gdn_aux_ba)
        else:
            write_at(ex0, attn_k_blob)
            write_at(ex1, attn_v_blob)
            write_at(ex2, b_q_norm)
            write_at(ex3, b_k_norm)
            if l == 3:
                write_at(v7_ple_off, ple_ba)

        pad_end = bank_end - cur
        assert 0 <= pad_end < 64, (
            f"L{l} tail pad_end={pad_end} cur={cur} bank_end={bank_end}"
        )
        if pad_end:
            fb.write(b"\x00" * pad_end)
            cur += pad_end
        assert cur == bank_end
        fb.flush()
        os.fdatasync(fb.fileno())
        try:
            os.posix_fadvise(fb.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass
    os.replace(tmp_path, out_bank_path)
    gc.collect()

    return {
        "layer": l,
        "kind": "GDN" if is_gdn else "QSA",
        "bytes": bank_end,
        "max_sc512": round(max_sc512, 4),
        "max_m16": round(max_m16, 4),
        "max_aw4_sc512": round(max_aw4_sc512, 4),
        "max_aw4_meff": round(max_aw4_meff, 4),
        "attn_mode": (
            "flexada_fp32_single_round" if use_flexada else "v5_splice_rescale"
        ),
        "sec": round(time.time() - t0, 2),
    }


def pack_globals_v7(
    base_w3_dir: str,
    base_qidx_path: str,
    globals_npz: str,
    out_dir: str,
    out_hc: tuple[int, int, int, int],
) -> tuple[bytes, tuple[int, ...], list[tuple[int, ...]], int]:
    g = np.load(globals_npz)
    o_on, _, _, b40_end = out_hc

    # 1) Bank 40: Unified SymW4_B128 lm_head + calibrated out_hc_norm (+1.0 FP32)
    with open(os.path.join(base_w3_dir, "ar_bank_40.bin"), "rb") as f:
        b40 = bytearray(f.read())
    assert len(b40) == b40_end, f"bank40 len {len(b40)} != {b40_end}"
    on_bytes = (g["out_hc_norm"].astype(np.float32) + 1.0).tobytes()
    assert len(on_bytes) == 32768
    b40[o_on : o_on + 32768] = on_bytes
    b40_out = os.path.join(out_dir, "ar_bank_40.bin")
    with open(b40_out, "wb") as f:
        write_chunked(f, b40)
        f.flush()
        os.fdatasync(f.fileno())

    # 2) TOC v7 binary (6,144 B)
    toc_bytes, hdr, rows, ple_off = build_toc_v7(out_hc)
    with open(os.path.join(out_dir, "ar_toc.bin"), "wb") as f:
        f.write(toc_bytes)
        f.flush()
        os.fdatasync(f.fileno())

    # 3) ar_sparse_indexer.bin: patch 10 QSA indexer q_layernorm & k_layernorm (+1.0 FP32)
    if base_qidx_path:
        with open(base_qidx_path, "rb") as f:
            qidx = bytearray(f.read())
        assert len(qidx) == 64 + 10 * QIDX_STRIDE
        for qi in range(10):
            base = 64 + qi * QIDX_STRIDE + 12 * W8_CH
            q_ln = (g[f"idx_q_ln_{qi}"].astype(np.float32) + 1.0).tobytes()
            k_ln = (g[f"idx_k_ln_{qi}"].astype(np.float32) + 1.0).tobytes()
            qidx[base : base + 512] = q_ln
            qidx[base + 512 : base + 1024] = k_ln
        with open(os.path.join(out_dir, "ar_sparse_indexer.bin"), "wb") as f:
            f.write(qidx)
            f.flush()
            os.fdatasync(f.fileno())

    return toc_bytes, hdr, rows, ple_off


def _make_probe_inputs(seed: int = GOLDEN_SEED) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        2048: (rng.standard_normal((8, 2048)).astype(np.float32) + 0.12),
        512: (rng.standard_normal((8, 512)).astype(np.float32) + 0.12),
        8192: (rng.standard_normal((8, 8192)).astype(np.float32) + 0.12),
        256: (rng.standard_normal((8, 256)).astype(np.float32) + 0.12),
        4096: (rng.standard_normal((8, 4096)).astype(np.float32) + 0.12),
    }


def _unperm_gdn_qkv(w_pk: np.ndarray) -> np.ndarray:
    v = w_pk[4096:8192].reshape(32, 128, 2048)[INV_PERM_T2I].reshape(4096, 2048)
    return np.concatenate([w_pk[:4096], v], axis=0)


def _unperm_gdn_z(w_pk: np.ndarray) -> np.ndarray:
    return w_pk.reshape(32, 128, 2048)[INV_PERM_T2I].reshape(4096, 2048)


def _unperm_gdn_out(w_pk: np.ndarray) -> np.ndarray:
    return w_pk.reshape(2048, 32, 128)[:, INV_PERM_T2I, :].reshape(2048, 4096)


def verify_golden_parity_v7(
    out_dir: str,
    golden_npz: str,
    rows: list[tuple[int, ...]],
    ple_off: int,
    out_hc: tuple[int, int, int, int],
    layers: list[int],
    flexada_dir: str = "",
    patch_dir: str = "",
    in_proj_z_locs: list[tuple[str, int, int] | None] | None = None,
) -> dict[str, Any]:
    """Mandatory 40-Layer CPU FP32 Golden Parity Gate for TOC v7 (W3 + AW4_B128 + W8 + Norms)."""
    gold = np.load(golden_npz)
    probes = _make_probe_inputs(GOLDEN_SEED)
    attn_map = parse_flexada_attn_plan(flexada_dir) if flexada_dir else None

    min_w3_w, min_w3_y = 1.0, 1.0
    min_aw4_w, min_aw4_y = 1.0, 1.0
    min_aw4_flex_w, min_aw4_flex_y = 1.0, 1.0
    min_z_w, min_z_y = 1.0, 1.0
    min_w8_w, min_w8_y = 1.0, 1.0
    max_norm_err = 0.0
    lm_head_y_cos = None

    counts = {
        "w3": 0,
        "aw4_gold": 0,
        "aw4_flex": 0,
        "in_proj_z": 0,
        "w8": 0,
        "norms": 0,
    }
    worst_aw4 = ("", 1.0)
    worst_z = ("", 1.0)

    for l in layers:
        bank_path = os.path.join(out_dir, f"ar_bank_{l:02d}.bin")
        with open(bank_path, "rb") as f:
            raw = f.read()
        mv = memoryview(raw)
        (
            is_gdn,
            o_ba,
            o_bb,
            o_shgu,
            o_shd,
            o_han,
            o_had,
            o_hau,
            o_hfn,
            o_hfd,
            o_hfu,
            o_shg,
            o_rt,
            ex0,
            ex1,
            ex2,
            ex3,
            ex4,
            bank_end,
        ) = rows[l]
        assert len(raw) == bank_end, f"L{l} bank size {len(raw)} != {bank_end}"

        # 1) Routed W3_G128_MTAIL experts
        for e in (0, 17, 128, 255):
            for pi, (nm, is_dn) in enumerate(
                (("gate", False), ("up", False), ("down", True))
            ):
                k_w = f"L{l}_e{e}_{nm}"
                k_y = f"L{l}_e{e}_{nm}_y"
                if k_w not in gold and k_y not in gold:
                    continue
                eb = mv[e * W3_EXP_B : (e + 1) * W3_EXP_B]
                w_pk = unpack_w3_g128_proj_f32(
                    eb[pi * 4 * W3_CHUNK_B : (pi + 1) * 4 * W3_CHUNK_B],
                    eb[W3_EXP_MT + pi * 16384 : W3_EXP_MT + (pi + 1) * 16384],
                    is_dn,
                )
                x = probes[512 if is_dn else 2048]
                if k_w in gold:
                    w_ref = gold[k_w].astype(np.float32)
                    min_w3_w = min(min_w3_w, cos64(w_pk, w_ref))
                    min_w3_y = min(min_w3_y, cos64(x @ w_pk.T, x @ w_ref.T))
                if k_y in gold:
                    y_ref = gold[k_y].astype(np.float32)
                    min_w3_y = min(min_w3_y, cos64(x @ w_pk.T, y_ref))
                counts["w3"] += 1

        # 2) AW4_B128 Attention (ALL 100 FlexAda W4G128 + ALL 30 BF16 in_proj_z!)
        if is_gdn:
            w_qkv = _unperm_gdn_qkv(
                unpack_aw4_b128_f32(mv[o_ba : o_ba + 64 * AW4_CH], 8192, 2048)
            )
            w_z = _unperm_gdn_z(
                unpack_aw4_b128_f32(
                    mv[o_ba + 64 * AW4_CH : o_ba + 96 * AW4_CH], 4096, 2048
                )
            )
            w_out = _unperm_gdn_out(
                unpack_aw4_b128_f32(mv[o_bb : o_bb + 32 * AW4_CH], 2048, 4096)
            )
            attn_items = [
                ("qkv", w_qkv, probes[2048], "gdn.qkv", "a_qkv"),
                ("out", w_out, probes[4096], "gdn.out", "a_out"),
            ]
            # Check in_proj_z against golden and/or raw BF16 source
            if f"L{l}_in_proj_z" in gold:
                z_ref = gold[f"L{l}_in_proj_z"].astype(np.float32)
                cw = cos64(w_z, z_ref)
                cy = cos64(probes[2048] @ w_z.T, probes[2048] @ z_ref.T)
                min_z_w = min(min_z_w, cw)
                min_z_y = min(min_z_y, cy)
                if cw < worst_z[1]:
                    worst_z = (f"L{l}_in_proj_z", cw)
                counts["in_proj_z"] += 1
            elif f"L{l}_in_proj_z_y" in gold:
                cy = cos64(
                    probes[2048] @ w_z.T, gold[f"L{l}_in_proj_z_y"].astype(np.float32)
                )
                min_z_y = min(min_z_y, cy)
                if f"L{l}_in_proj_z_s" in gold:
                    cw = cos64(w_z[:256], gold[f"L{l}_in_proj_z_s"].astype(np.float32))
                    min_z_w = min(min_z_w, cw)
                    if cw < worst_z[1]:
                        worst_z = (f"L{l}_in_proj_z", cw)
                counts["in_proj_z"] += 1
            if in_proj_z_locs is not None and in_proj_z_locs[l] is not None:
                z_src = load_in_proj_z_bf16(in_proj_z_locs[l])
                cw = cos64(w_z, z_src)
                cy = cos64(probes[2048] @ w_z.T, probes[2048] @ z_src.T)
                min_z_w = min(min_z_w, cw)
                min_z_y = min(min_z_y, cy)
                if cw < worst_z[1]:
                    worst_z = (f"L{l}_in_proj_z_src", cw)
        else:
            w_q = unpack_aw4_b128_f32(mv[o_ba : o_ba + 64 * AW4_CH], 8192, 2048)
            w_o = unpack_aw4_b128_f32(mv[o_bb : o_bb + 32 * AW4_CH], 2048, 4096)
            w_k = unpack_aw4_b128_f32(mv[ex0 : ex0 + 4 * AW4_CH], 512, 2048)
            w_v = unpack_aw4_b128_f32(mv[ex1 : ex1 + 4 * AW4_CH], 512, 2048)
            attn_items = [
                ("q_proj", w_q, probes[2048], "qsa.q", "a_q_proj"),
                ("k_proj", w_k, probes[2048], "qsa.k", "a_k_proj"),
                ("v_proj", w_v, probes[2048], "qsa.v", "a_v_proj"),
                ("o_proj", w_o, probes[4096], "qsa.o", "a_o_proj"),
            ]

        p_layer = None
        if attn_map is not None and patch_dir:
            zbin_p = os.path.join(patch_dir, f"layer_{l:02d}.zbin")
            npz_p = os.path.join(patch_dir, f"layer_{l:02d}.npz")
            p_layer = load_zbin(zbin_p) if os.path.isfile(zbin_p) else np.load(npz_p)

        for nm, w_pk, x, sh_key, a_key in attn_items:
            k_w = f"L{l}_{nm}"
            k_y = f"L{l}_{nm}_y"
            k_s = f"L{l}_{nm}_s"
            if k_w in gold:
                w_ref = gold[k_w].astype(np.float32)
                cw = cos64(w_pk, w_ref)
                cy = cos64(x @ w_pk.T, x @ w_ref.T)
                min_aw4_w = min(min_aw4_w, cw)
                min_aw4_y = min(min_aw4_y, cy)
                if cw < worst_aw4[1]:
                    worst_aw4 = (k_w, cw)
                counts["aw4_gold"] += 1
            elif k_y in gold:
                cy = cos64(x @ w_pk.T, gold[k_y].astype(np.float32))
                min_aw4_y = min(min_aw4_y, cy)
                if k_s in gold:
                    cw = cos64(w_pk[:256], gold[k_s].astype(np.float32))
                    min_aw4_w = min(min_aw4_w, cw)
                    if cw < worst_aw4[1]:
                        worst_aw4 = (k_s, cw)
                counts["aw4_gold"] += 1

            # Direct full-matrix FP32 FlexAda*alpha parity check on ALL 100 matrices!
            if attn_map is not None and p_layer is not None:
                pk, sc, mn = read_flexada_shard(
                    os.path.join(
                        flexada_dir, "shards", f"{attn_map[l][sh_key]}.safetensors"
                    )
                )
                N, K2 = pk.shape
                K = K2 * 2
                q_u = np.empty((N, K), dtype=np.float32)
                q_u[:, 0::2] = (pk & 0x0F).astype(np.float32)
                q_u[:, 1::2] = ((pk >> 4) & 0x0F).astype(np.float32)
                a = p_layer[a_key].astype(np.float32)
                w_flex_ref = (
                    (mn * a)[:, :, None]
                    + q_u.reshape(N, K // 128, 128) * (sc * a)[:, :, None]
                ).reshape(N, K)
                cw_f = cos64(w_pk, w_flex_ref)
                cy_f = cos64(x @ w_pk.T, x @ w_flex_ref.T)
                min_aw4_flex_w = min(min_aw4_flex_w, cw_f)
                min_aw4_flex_y = min(min_aw4_flex_y, cy_f)
                counts["aw4_flex"] += 1

        # 3) W8_G256 calibrated trunk
        checks_w8 = [
            (
                "router",
                unpack_w8_g256_general(mv[o_rt : o_rt + 4 * W8_CH], 256, 2048),
                probes[2048],
            ),
            (
                "sh_gate",
                unpack_w8_g256_general(mv[o_shgu : o_shgu + 8 * W8_CH], 512, 2048),
                probes[2048],
            ),
            (
                "sh_up",
                unpack_w8_g256_general(
                    mv[o_shgu + 8 * W8_CH : o_shgu + 16 * W8_CH], 512, 2048
                ),
                probes[2048],
            ),
            (
                "sh_down",
                unpack_w8_g256_general(mv[o_shd : o_shd + 8 * W8_CH], 2048, 512),
                probes[512],
            ),
            (
                "had_w",
                unpack_w8_g256_general(mv[o_had : o_had + 16 * W8_CH], 256, 8192),
                probes[8192],
            ),
            (
                "hau_w",
                unpack_w8_g256_k256(mv[o_hau : o_hau + 16 * W8_CH], 8192),
                probes[256],
            ),
            (
                "hfd_w",
                unpack_w8_g256_general(mv[o_hfd : o_hfd + 16 * W8_CH], 256, 8192),
                probes[8192],
            ),
            (
                "hfu_w",
                unpack_w8_g256_k256(mv[o_hfu : o_hfu + 16 * W8_CH], 8192),
                probes[256],
            ),
        ]
        for nm, w_pk, x in checks_w8:
            k_w = f"L{l}_{nm}"
            k_y = f"L{l}_{nm}_y"
            if k_w in gold:
                w_ref = gold[k_w].astype(np.float32)
                min_w8_w = min(min_w8_w, cos64(w_pk, w_ref))
                min_w8_y = min(min_w8_y, cos64(x @ w_pk.T, x @ w_ref.T))
                counts["w8"] += 1
            elif k_y in gold:
                min_w8_y = min(
                    min_w8_y, cos64(x @ w_pk.T, gold[k_y].astype(np.float32))
                )
                if f"L{l}_{nm}_s" in gold:
                    min_w8_w = min(
                        min_w8_w,
                        cos64(w_pk[:256], gold[f"L{l}_{nm}_s"].astype(np.float32)),
                    )
                counts["w8"] += 1

        # 4) FP32 norms (+1.0 convention check!)
        norm_items = [
            (f"L{l}_han", np.frombuffer(mv[o_han : o_han + 32768], np.float32), 1.0),
            (f"L{l}_hfn", np.frombuffer(mv[o_hfn : o_hfn + 32768], np.float32), 1.0),
            (f"L{l}_sh_gvec", np.frombuffer(mv[o_shg : o_shg + 8192], np.float32), 0.0),
        ]
        if is_gdn:
            norm_items.append(
                (f"L{l}_ssm_norm", np.frombuffer(mv[ex3 : ex3 + 512], np.float32), 0.0)
            )
        else:
            norm_items.append(
                (f"L{l}_q_norm", np.frombuffer(mv[ex2 : ex2 + 1024], np.float32), 1.0)
            )
            norm_items.append(
                (f"L{l}_k_norm", np.frombuffer(mv[ex3 : ex3 + 1024], np.float32), 1.0)
            )
        if l == 3:
            pb = ple_off + 160 * W8_CH
            norm_items.append(
                ("L3_ple_nk", np.frombuffer(mv[pb : pb + 32768], np.float32), 1.0)
            )
            norm_items.append(
                (
                    "L3_ple_nq",
                    np.frombuffer(mv[pb + 32768 : pb + 65536], np.float32),
                    1.0,
                )
            )
            norm_items.append(
                (
                    "L3_ple_nc",
                    np.frombuffer(mv[pb + 65536 : pb + 98304], np.float32),
                    1.0,
                )
            )
        for k, got, shift in norm_items:
            if k in gold:
                exp = gold[k].astype(np.float32) + shift
                max_norm_err = max(max_norm_err, float(np.max(np.abs(got - exp))))
                counts["norms"] += 1

    # 5) Bank 40 out_hc_norm & lm_head + ar_sparse_indexer.bin norms
    b40_p = os.path.join(out_dir, "ar_bank_40.bin")
    if os.path.isfile(b40_p):
        with open(b40_p, "rb") as f:
            b40_raw = f.read()
        if "out_hc_norm" in gold:
            got_on = np.frombuffer(b40_raw[out_hc[0] : out_hc[0] + 32768], np.float32)
            max_norm_err = max(
                max_norm_err,
                float(
                    np.max(
                        np.abs(got_on - (gold["out_hc_norm"].astype(np.float32) + 1.0))
                    )
                ),
            )
            counts["norms"] += 1
        if "lm_head_y_0_4096" in gold:
            # Verify first 4096 rows (16 N-tiles = 32 SymW4 chunks) of lm_head against TAP-LowIO-v2 BF16 lm_head
            w_lm_slice = unpack_symw4_b128_f32(b40_raw[: 32 * SYMW4_CH], 4096, 2048)
            lm_head_y_cos = cos64(
                probes[2048] @ w_lm_slice.T, gold["lm_head_y_0_4096"].astype(np.float32)
            )

    qidx_p = os.path.join(out_dir, "ar_sparse_indexer.bin")
    if os.path.isfile(qidx_p):
        with open(qidx_p, "rb") as f:
            qraw = f.read()
        for qi in range(10):
            base = 64 + qi * QIDX_STRIDE + 12 * W8_CH
            if f"idx_q_ln_{qi}" in gold:
                got_q = np.frombuffer(qraw[base : base + 512], np.float32)
                max_norm_err = max(
                    max_norm_err,
                    float(
                        np.max(
                            np.abs(
                                got_q
                                - (gold[f"idx_q_ln_{qi}"].astype(np.float32) + 1.0)
                            )
                        )
                    ),
                )
                counts["norms"] += 1
            if f"idx_k_ln_{qi}" in gold:
                got_k = np.frombuffer(qraw[base + 512 : base + 1024], np.float32)
                max_norm_err = max(
                    max_norm_err,
                    float(
                        np.max(
                            np.abs(
                                got_k
                                - (gold[f"idx_k_ln_{qi}"].astype(np.float32) + 1.0)
                            )
                        )
                    ),
                )
                counts["norms"] += 1

    report = {
        "layers_checked": len(layers),
        "counts": counts,
        "w3_min_w_cos": round(min_w3_w, 7),
        "w3_min_y_cos": round(min_w3_y, 7),
        "aw4_attn_gold_min_w_cos": round(min_aw4_w, 7),
        "aw4_attn_gold_min_y_cos": round(min_aw4_y, 7),
        "aw4_attn_flex_min_w_cos": round(min_aw4_flex_w, 7),
        "aw4_attn_flex_min_y_cos": round(min_aw4_flex_y, 7),
        "aw4_attn_worst": [worst_aw4[0], round(worst_aw4[1], 7)],
        "in_proj_z_min_w_cos": round(min_z_w, 7),
        "in_proj_z_min_y_cos": round(min_z_y, 7),
        "in_proj_z_worst": [worst_z[0], round(worst_z[1], 7)],
        "w8_min_w_cos": round(min_w8_w, 7),
        "w8_min_y_cos": round(min_w8_y, 7),
        "norms_max_abs_err": max_norm_err,
        "lm_head_slice_y_cos": (
            round(lm_head_y_cos, 7) if lm_head_y_cos is not None else None
        ),
    }
    print(
        f"TAP_LOWIO_V2_AW4_PARITY_GATE layers={len(layers)} counts={counts} | "
        f"W3 w={min_w3_w:.7f} y={min_w3_y:.7f} | "
        f"AW4_ATTN(gold) w={min_aw4_w:.7f} y={min_aw4_y:.7f} | "
        f"AW4_ATTN(flex) w={min_aw4_flex_w:.7f} y={min_aw4_flex_y:.7f} | "
        f"in_proj_z(BF16->AW4) w={min_z_w:.7f} y={min_z_y:.7f} | "
        f"W8 w={min_w8_w:.7f} y={min_w8_y:.7f} | "
        f"norms max_abs_err={max_norm_err:.3e}"
        + (f" | lm_head_y={lm_head_y_cos:.7f}" if lm_head_y_cos is not None else ""),
        flush=True,
    )
    assert min_w3_w >= 0.99998 and min_w3_y >= 0.99998, (
        f"W3 parity FAILED: {min_w3_w}, {min_w3_y}"
    )
    assert min_aw4_w >= 0.99998 and min_aw4_y >= 0.99998, (
        f"AW4 Attention (gold) parity FAILED: {min_aw4_w}, {min_aw4_y}"
    )
    assert min_aw4_flex_w >= 0.99998 and min_aw4_flex_y >= 0.99998, (
        f"AW4 Attention (flex) parity FAILED: {min_aw4_flex_w}, {min_aw4_flex_y}"
    )
    if counts["in_proj_z"] > 0:
        assert min_z_w >= 0.988 and min_z_y >= 0.988, (
            f"BF16->AW4 in_proj_z parity FAILED: {min_z_w}, {min_z_y}"
        )
    assert min_w8_w >= 0.99980 and min_w8_y >= 0.99980, (
        f"W8 parity FAILED: {min_w8_w}, {min_w8_y}"
    )
    assert max_norm_err <= 2.5e-2, f"Norm parity FAILED: {max_norm_err}"
    print("TAP_LOWIO_V2_AW4_PARITY_GATE PASS!", flush=True)
    return report


def parse_layers(spec: str) -> list[int]:
    if spec == "all":
        return list(range(N_LAYERS))
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def main() -> None:
    t_all = time.time()
    ap = argparse.ArgumentParser(
        description="Pack TAP Low-IO v2 TOC v7 (W3_G128_MTAIL + native FlexAda AW4_B128 Attention + W8_G256 Trunk)."
    )
    ap.add_argument(
        "--base-w3-dir",
        required=True,
        help="Canonical TOC v6 W3_G128_MTAIL base banks dir",
    )
    ap.add_argument(
        "--flexada-dir",
        default="",
        help="Raw FlexAda t00574080/Qwen4_35B_A3B dir (single-rounding AW4)",
    )
    ap.add_argument(
        "--base-aw4-dir",
        default="",
        help="Optional TOC v5 t00574080_v66_w8_g256 dir (splice fallback)",
    )
    ap.add_argument(
        "--qwen-bf16-dir",
        default="",
        help="Optional Qwen4-35B-A3B BF16 dir for MSE-clipped in_proj_z",
    )
    ap.add_argument(
        "--in-proj-z-dir",
        default="",
        help="Optional dir with fetched Lxx_in_proj_z_bf16.bin files",
    )
    ap.add_argument(
        "--in-proj-z-mse-steps",
        type=int,
        default=16,
        help="MSE clipping grid steps for BF16 in_proj_z",
    )
    ap.add_argument(
        "--base-qidx",
        default="",
        help="Base ar_sparse_indexer.bin path (required with --globals)",
    )
    ap.add_argument(
        "--patch-dir",
        required=True,
        help="Dir with layer_XX.{zbin,npz} and globals.npz",
    )
    ap.add_argument("--out-dir", required=True, help="Output TOC v7 banks dir")
    ap.add_argument(
        "--layers",
        default="all",
        help="Layers to pack/verify: all, 0-3, 0,3,39, or none",
    )
    ap.add_argument(
        "--globals",
        action="store_true",
        help="Pack ar_toc.bin (v7), ar_bank_40.bin, ar_sparse_indexer.bin",
    )
    ap.add_argument(
        "--golden",
        default="",
        help="Golden reference .npz for mandatory CPU FP32 parity gate",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip packing; only run golden parity gate on --out-dir",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Repack layers even if output bank already exists with exact size",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    v6_hdr, v6_rows, out_hc = read_toc(
        os.path.join(args.base_w3_dir, "ar_toc.bin"), expected_version=TOC_VERSION_V6
    )
    v6_ple_off = v6_hdr[7]

    v5_rows = None
    if args.base_aw4_dir:
        _, v5_rows, _ = read_toc(
            os.path.join(args.base_aw4_dir, "ar_toc.bin"),
            expected_version=TOC_VERSION_V5,
        )

    attn_maps = parse_flexada_attn_plan(args.flexada_dir) if args.flexada_dir else None
    z_locs = (
        build_qwen_in_proj_z_locs(args.qwen_bf16_dir, args.in_proj_z_dir)
        if (args.qwen_bf16_dir or args.in_proj_z_dir)
        else None
    )

    _, v7_hdr, v7_rows, v7_ple_off = build_toc_v7(out_hc)

    if args.globals and not args.verify_only:
        pack_globals_v7(
            args.base_w3_dir,
            args.base_qidx,
            os.path.join(args.patch_dir, "globals.npz"),
            args.out_dir,
            out_hc,
        )
        print(
            f"PACKED TOC v7 globals: ar_toc.bin (v7, pleOff={v7_ple_off}) + ar_bank_40.bin + ar_sparse_indexer.bin",
            flush=True,
        )

    layers = parse_layers(args.layers) if args.layers != "none" else []
    stats = []
    if not args.verify_only:
        for l in layers:
            out_bank_p = os.path.join(args.out_dir, f"ar_bank_{l:02d}.bin")
            if (
                (not args.force)
                and os.path.isfile(out_bank_p)
                and os.path.getsize(out_bank_p) == v7_rows[l][18]
            ):
                st = {
                    "layer": l,
                    "kind": "GDN" if v7_rows[l][0] else "QSA",
                    "bytes": v7_rows[l][18],
                    "max_sc512": 0.0,
                    "max_m16": 0.0,
                    "max_aw4_sc512": 0.0,
                    "max_aw4_meff": 0.0,
                    "attn_mode": "cached",
                    "sec": 0.0,
                }
                stats.append(st)
                print(
                    f"  L{l:02d} ({st['kind']}): {st['bytes']:,} B [CACHED]", flush=True
                )
                continue
            zbin_p = os.path.join(args.patch_dir, f"layer_{l:02d}.zbin")
            npz_p = os.path.join(args.patch_dir, f"layer_{l:02d}.npz")
            patch_p = zbin_p if os.path.isfile(zbin_p) else npz_p
            st = pack_layer_bank_v7(
                l=l,
                base_w3_bank_path=os.path.join(
                    args.base_w3_dir, f"ar_bank_{l:02d}.bin"
                ),
                patch_path=patch_p,
                out_bank_path=out_bank_p,
                v6_row=v6_rows[l],
                v7_row=v7_rows[l],
                v6_ple_off=v6_ple_off,
                v7_ple_off=v7_ple_off,
                flexada_dir=args.flexada_dir,
                attn_shard_map=attn_maps[l] if attn_maps else None,
                base_aw4_bank_path=(
                    os.path.join(args.base_aw4_dir, f"ar_bank_{l:02d}.bin")
                    if args.base_aw4_dir
                    else ""
                ),
                v5_row=v5_rows[l] if v5_rows else None,
                in_proj_z_loc=z_locs[l] if z_locs else None,
                in_proj_z_mse_steps=args.in_proj_z_mse_steps,
            )
            stats.append(st)
            print(
                f"  L{l:02d} ({st['kind']}): {st['bytes']:,} B ({st['sec']:.2f}s) "
                f"w3_sc512={st['max_sc512']} w3_m16={st['max_m16']} "
                f"aw4_sc512={st['max_aw4_sc512']} aw4_meff={st['max_aw4_meff']}",
                flush=True,
            )

    parity = None
    if args.golden:
        parity = verify_golden_parity_v7(
            out_dir=args.out_dir,
            golden_npz=args.golden,
            rows=v7_rows,
            ple_off=v7_ple_off,
            out_hc=out_hc,
            layers=layers,
            flexada_dir=args.flexada_dir,
            patch_dir=args.patch_dir,
            in_proj_z_locs=z_locs,
        )

    if len(layers) == N_LAYERS and not args.verify_only:
        total_ion = sum(r[18] for r in v7_rows) + out_hc[3]
        manifest = {
            "format": "tap_lowio_v2_w3_aw4_v7",
            "toc_version": TOC_VERSION_V7,
            "toc_header": list(v7_hdr),
            "out_hc": list(out_hc),
            "formats": {
                "routed_experts": "W3_G128_MTAIL (fmt=11, 1,277,952 B/expert, frozen 3-bit codes + alpha_total)",
                "attention": "AW4_B128 (fmt=9, 139,264 B/ch, s4=q-8, S=scale*512 FP16, M=1.0*m_eff FP16)",
                "trunk": "W8_G256 (fmt=10, 132,096 B/ch, scale*512) + calibrated FP32 norms",
                "lm_head": "Unified Target+Draft SymW4_B128 (fmt=7, bank=40 off=0, source bit-exact Qwen4-35B-A3B BF16)",
            },
            "bank_sizes": [r[18] for r in v7_rows] + [out_hc[3]],
            "total_41bank_ion_bytes": total_ion,
            "total_41bank_ion_gib": round(total_ion / (1024**3), 4),
            "max_w3_sc512": max(s["max_sc512"] for s in stats),
            "max_w3_m16": max(s["max_m16"] for s in stats),
            "max_aw4_sc512": max(s["max_aw4_sc512"] for s in stats),
            "max_aw4_meff": max(s["max_aw4_meff"] for s in stats),
            "pack_seconds": round(time.time() - t_all, 1),
            "parity_gate": parity,
        }
        with open(
            os.path.join(args.out_dir, "tap_lowio_v2_aw4_manifest.json"),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(manifest, f, indent=2)
        print(
            f"PACK_TAP_LOWIO_V2_AW4_V7_DONE in {time.time() - t_all:.1f}s | "
            f"41-bank ION = {total_ion:,} B ({total_ion / (1024**3):.4f} GiB)",
            flush=True,
        )


if __name__ == "__main__":
    main()
