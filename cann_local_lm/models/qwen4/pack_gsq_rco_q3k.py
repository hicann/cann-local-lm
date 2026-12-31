#!/usr/bin/env python3
"""Offline NPU-native bit-plane packer for ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO-GGUF (Q3_K).

Converts raw GGUF MoE expert tensors (Q2_0, Q2_K, Q3_K, Q5_K) into Kirin X90 (dav-l300)
native FRACTAL_Z nibble-planar layouts with bit-exact (max_abs_diff == 0.0) equivalence:

  - W2_G16 (Q2_0 + Q2_K):
      w2_planes  : [E, K/64, N/16, 256] uint8  (0x3333 nibble-planar: rows 0..7 in bits[1:0,5:4], rows 8..15 in bits[3:2,7:6])
      scales_u4  : [E, K/64, 4, N]      uint8  (lo4 = sc_u4, hi4 = m_u4; for Q2_0: sc_u4=1, m_u4=1)
      super_dm   : [E, K/super_k, 2, N] float16 (super_k=256 for Q2_K, 64 for Q2_0; [0]=d, [1]=dmin)
  - W3_G16 (Q3_K):
      w3_lo2     : [E, K/64, N/16, 256] uint8  (0x3333 nibble-planar of q & 3)
      w3_hi1     : [E, K/64, N/16, 128] uint8  (1-bit plane of (~(q >> 2) & 1), unpacks directly to s4 sign bits 0xCCCC!)
      scales_s8  : [E, K/64, 4, N]      int8   (raw_u6 - 32 in [-32, +31])
      super_d    : [E, K/256, N]        float16
  - W8_G32 (Q5_K, L38 gate_up only):
      w8_fz      : [E, K/32, N/16, 16, 32] int8 (q in [0, 31], lossless in int8)
      scales_u8  : [E, K/32, 2, N]         uint8 ([0]=sc_u6, [1]=m_u6)
      super_dm   : [E, K/256, 2, N]        float16 ([0]=d, [1]=dmin)
"""

from __future__ import annotations

import numpy as np


def _pack_nibble_planar_2bit(q_u8: np.ndarray) -> np.ndarray:
    """Pack [E, N, K] uint8 (values in 0..3) into [E, K/64, N/16, 256] uint8 (0x3333 nibble-planar).

    Unpack rule for each 256-byte block -> 512-byte FRACTAL_Z s4 [16, 64]:
      rows 0..7  (bytes   0..255): packed & 0x33
      rows 8..15 (bytes 256..511): (packed >> 2) & 0x33
    """
    e, n, k = q_u8.shape
    assert n % 16 == 0 and k % 64 == 0
    # Reshape to [E, N/16, 2 (half8), 8 (row), K/64, 32 (pair), 2 (even/odd nibble)]
    x = q_u8.reshape(e, n // 16, 2, 8, k // 64, 32, 2).astype(np.uint8)
    # Pair nibbles into s4 bytes: [E, K/64, N/16, 2 (half8), 8, 32] -> [E, K/64, N/16, 2, 256]
    s4_bytes = (
        (x[..., 0] | (x[..., 1] << 4))
        .transpose(0, 4, 1, 2, 3, 5)
        .reshape(e, k // 64, n // 16, 2, 256)
    )
    # Combine half8=0 (bits [1:0, 5:4]) and half8=1 (bits [3:2, 7:6])
    return (s4_bytes[..., 0, :] | (s4_bytes[..., 1, :] << 2)).astype(np.uint8)


def unpack_nibble_planar_2bit_to_s4(packed: np.ndarray) -> np.ndarray:
    """Reference unpacker matching Davinci UB Vector 3-op unpack: returns [E, N, K] int8 in {0,1,2,3}."""
    e, k64, n16, _ = packed.shape
    lo = packed & np.uint8(0x33)  # [E, K/64, N/16, 256] -> rows 0..7
    hi = (packed >> np.uint8(2)) & np.uint8(0x33)  # [E, K/64, N/16, 256] -> rows 8..15
    s4_bytes = np.stack([lo, hi], axis=3).reshape(e, k64, n16, 16, 32)
    even = (s4_bytes & np.uint8(0x0F)).astype(np.int8)
    odd = ((s4_bytes >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8)
    q = np.stack([even, odd], axis=-1).reshape(e, k64, n16, 16, 64)
    return q.transpose(0, 2, 3, 1, 4).reshape(e, n16 * 16, k64 * 64)


def _pack_1bit_plane_inv(bit2_u8: np.ndarray) -> np.ndarray:
    """Pack [E, N, K] uint8 (values in 0..1) negated (~bit2 & 1) into [E, K/64, N/16, 128] uint8.

    For each 16x64 fractal (512 s4 bytes = 4 groups of 128 s4 bytes):
      byte b in 0..127 stores the 4 inverted sign bits for s4 bytes {b, b+128, b+256, b+384}:
        bit0 = inv(even nibble of s4[b])       bit4 = inv(odd nibble of s4[b])
        bit1 = inv(even nibble of s4[b+128])   bit5 = inv(odd nibble of s4[b+128])
        bit2 = inv(even nibble of s4[b+256])   bit6 = inv(odd nibble of s4[b+256])
        bit3 = inv(even nibble of s4[b+384])   bit7 = inv(odd nibble of s4[b+384])
    UB unpack for quarter q in {0,1,2,3}:
      b_q = (hi1 >> q) & 0x11          (bits [0] and [4] set where bit2==0)
      sign_mask = (b_q << 2) | (b_q << 3)  (0xCC in each nibble where bit2==0!)
      s4[q*128 .. (q+1)*128] = lo2_quarter | sign_mask  -> exact signed int4_t in [-4, +3]!
    """
    e, n, k = bit2_u8.shape
    assert n % 16 == 0 and k % 64 == 0
    inv = (1 - (bit2_u8 & 1)).astype(np.uint8)
    # Reshape to [E, K/64, N/16, 4 (quarter of 4 rows), 128 (4 rows * 32 byte-pairs), 2 (even/odd nibble)]
    x = (
        inv.reshape(e, n // 16, 4, 4, k // 64, 32, 2)
        .transpose(0, 4, 1, 2, 3, 5, 6)
        .reshape(e, k // 64, n // 16, 4, 128, 2)
    )
    packed = np.zeros((e, k // 64, n // 16, 128), dtype=np.uint8)
    for q in range(4):
        packed |= (x[..., q, :, 0] << q) | (x[..., q, :, 1] << (q + 4))
    return packed


def unpack_w3_to_s4(lo2: np.ndarray, hi1: np.ndarray) -> np.ndarray:
    """Reference unpacker matching Davinci UB bitwise-only unpack: returns [E, N, K] int8 in [-4, +3]."""
    e, k64, n16, _ = lo2.shape
    lo_half = lo2 & np.uint8(0x33)
    hi_half = (lo2 >> np.uint8(2)) & np.uint8(0x33)
    s4_lo = np.stack([lo_half, hi_half], axis=3).reshape(e, k64, n16, 4, 128)
    s4_full = np.empty_like(s4_lo)
    for q in range(4):
        bq = (hi1 >> np.uint8(q)) & np.uint8(0x11)
        sign_mask = (bq << np.uint8(2)) | (bq << np.uint8(3))
        s4_full[..., q, :] = s4_lo[..., q, :] | sign_mask
    s4_bytes = s4_full.reshape(e, k64, n16, 16, 32)
    even = (s4_bytes & np.uint8(0x0F)).astype(np.int8)
    odd = ((s4_bytes >> np.uint8(4)) & np.uint8(0x0F)).astype(np.int8)
    # Sign-extend 4-bit two's complement to int8
    even = np.where(even >= 8, even - 16, even).astype(np.int8)
    odd = np.where(odd >= 8, odd - 16, odd).astype(np.int8)
    out = np.stack([even, odd], axis=-1).reshape(e, k64, n16, 16, 64)
    return out.transpose(0, 2, 3, 1, 4).reshape(e, n16 * 16, k64 * 64)


def parse_gguf_q2_0(
    raw: bytes, dims: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse GGML_TYPE_Q2_0 (enum 42, QK=64, 18 B/block) into (w2_planes, scales_u4, super_dm_g64)."""
    k, n, e = int(dims[0]), int(dims[1]), int(dims[2])
    nb = (e * n * k) // 64
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 18)
    d = np.frombuffer(arr[:, :2].copy(), dtype=np.float16).reshape(e, n, k // 64)
    qs = arr[:, 2:]  # [nb, 16]
    q = np.stack([(qs >> (2 * j)) & 3 for j in range(4)], axis=-1).reshape(e, n, k)
    w2_planes = _pack_nibble_planar_2bit(q)
    # Unified W2_G16 with super_k=64: sc_u4=1, m_u4=1 -> (q*1 - 1)*d = (q - 1)*d
    scales_u4 = np.full((e, k // 64, 4, n), 0x11, dtype=np.uint8)
    d_t = d.transpose(0, 2, 1)  # [E, K/64, N]
    super_dm = np.stack([d_t, d_t], axis=2).astype(np.float16)  # [E, K/64, 2, N]
    return w2_planes, scales_u4, super_dm


def parse_gguf_q2_k(
    raw: bytes, dims: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse GGML_TYPE_Q2_K (enum 10, QK=256, 84 B/block) into (w2_planes, scales_u4, super_dm_g256)."""
    k, n, e = int(dims[0]), int(dims[1]), int(dims[2])
    nb = (e * n * k) // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 84)
    scales_raw = arr[:, :16]  # [nb, 16], each byte = lo4(sc) | hi4(m)
    qs = arr[:, 16:80]  # [nb, 64]
    dm = np.frombuffer(arr[:, 80:84].copy(), dtype=np.float16).reshape(nb, 2)

    # Decode exact GGML Q2_K 2-bit layout: 2 halves of 128 weights, each half = 4 shifts of 32 bytes
    q = np.empty((nb, 256), dtype=np.uint8)
    for half in range(2):
        qbase = qs[:, half * 32 : (half + 1) * 32]  # [nb, 32]
        for s in range(4):
            q[:, half * 128 + s * 32 : half * 128 + (s + 1) * 32] = (
                qbase >> (2 * s)
            ) & 3
    q = q.reshape(e, n, k)
    w2_planes = _pack_nibble_planar_2bit(q)

    # scales_raw is [E, N, K/256, 16] -> [E, N, K/64, 4] -> [E, K/64, 4, N]
    scales_u4 = scales_raw.reshape(e, n, k // 64, 4).transpose(0, 2, 3, 1).copy()
    # dm is [E, N, K/256, 2] -> [E, K/256, 2, N]
    super_dm = dm.reshape(e, n, k // 256, 2).transpose(0, 2, 3, 1).copy()
    return w2_planes, scales_u4, super_dm


def parse_gguf_q3_k(
    raw: bytes, dims: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse GGML_TYPE_Q3_K (enum 11, QK=256, 110 B/block) into (w3_lo2, w3_hi1, scales_s8, super_d)."""
    k, n, e = int(dims[0]), int(dims[1]), int(dims[2])
    nb = (e * n * k) // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 110)
    hmask = arr[:, :32]  # [nb, 32]
    qs = arr[:, 32:96]  # [nb, 64]
    sc_raw = arr[:, 96:108]  # [nb, 12]
    d = np.frombuffer(arr[:, 108:110].copy(), dtype=np.float16).reshape(nb)

    # Decode 16 6-bit scales -> signed int8 in [-32, +31]
    a = sc_raw[:, 0:4].astype(np.uint32)
    b = sc_raw[:, 4:8].astype(np.uint32)
    c = sc_raw[:, 8:12].astype(np.uint32)
    a0 = a[:, 0] | (a[:, 1] << 8) | (a[:, 2] << 16) | (a[:, 3] << 24)
    a1 = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)
    tmp = c[:, 0] | (c[:, 1] << 8) | (c[:, 2] << 16) | (c[:, 3] << 24)
    kmask1, kmask2 = np.uint32(0x03030303), np.uint32(0x0F0F0F0F)
    u0 = (a0 & kmask2) | ((tmp & kmask1) << 4)
    u1 = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4)
    u2 = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4)
    u3 = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)
    u_all = np.stack([u0, u1, u2, u3], axis=1).view(np.uint8).reshape(nb, 16)
    sc_s8 = (u_all.astype(np.int16) - 32).astype(np.int8)

    # Decode 2-bit low + 1-bit high
    lo2 = np.empty((nb, 256), dtype=np.uint8)
    hi1 = np.empty((nb, 256), dtype=np.uint8)
    for half in range(2):
        qbase = qs[:, half * 32 : (half + 1) * 32]
        for s in range(4):
            shift = half * 4 + s
            lo2[:, half * 128 + s * 32 : half * 128 + (s + 1) * 32] = (
                qbase >> (2 * s)
            ) & 3
            hi1[:, half * 128 + s * 32 : half * 128 + (s + 1) * 32] = (
                hmask >> shift
            ) & 1

    w3_lo2 = _pack_nibble_planar_2bit(lo2.reshape(e, n, k))
    w3_hi1 = _pack_1bit_plane_inv(hi1.reshape(e, n, k))
    scales_s8 = sc_s8.reshape(e, n, k // 64, 4).transpose(0, 2, 3, 1).copy()
    super_d = d.reshape(e, n, k // 256).transpose(0, 2, 1).copy()
    return w3_lo2, w3_hi1, scales_s8, super_d


def parse_gguf_q5_k_to_w8_g32(
    raw: bytes, dims: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse GGML_TYPE_Q5_K (enum 13, QK=256, 176 B/block) into lossless W8_G32 FRACTAL_Z."""
    k, n, e = int(dims[0]), int(dims[1]), int(dims[2])
    nb = (e * n * k) // 256
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(nb, 176)
    dm = np.frombuffer(arr[:, 0:4].copy(), dtype=np.float16).reshape(nb, 2)
    sc_raw = arr[:, 4:16]  # [nb, 12]
    qh = arr[:, 16:48]  # [nb, 32]
    qs = arr[:, 48:176]  # [nb, 128]

    # Decode 8 (sc_u6, m_u6) pairs
    sc = np.empty((nb, 8), dtype=np.uint8)
    mn = np.empty((nb, 8), dtype=np.uint8)
    for j in range(4):
        sc[:, j] = sc_raw[:, j] & 63
        mn[:, j] = sc_raw[:, j + 4] & 63
    for j in range(4, 8):
        sc[:, j] = (sc_raw[:, j + 4] & 0x0F) | ((sc_raw[:, j - 4] >> 6) << 4)
        mn[:, j] = (sc_raw[:, j + 4] >> 4) | ((sc_raw[:, j] >> 6) << 4)

    q = np.empty((nb, 256), dtype=np.int8)
    for g in range(4):
        q32 = qs[:, g * 32 : (g + 1) * 32]
        q[:, g * 64 : g * 64 + 32] = (
            (q32 & 0x0F) | (((qh >> (2 * g)) & 1) << 4)
        ).astype(np.int8)
        q[:, g * 64 + 32 : g * 64 + 64] = (
            (q32 >> 4) | (((qh >> (2 * g + 1)) & 1) << 4)
        ).astype(np.int8)

    # Pack [E, N, K] int8 -> FRACTAL_Z [E, K/32, N/16, 16, 32] int8
    w8_fz = q.reshape(e, n // 16, 16, k // 32, 32).transpose(0, 3, 1, 2, 4).copy()
    scales_u8 = (
        np.stack([sc, mn], axis=-1)
        .reshape(e, n, k // 32, 2)
        .transpose(0, 2, 3, 1)
        .copy()
    )
    super_dm = dm.reshape(e, n, k // 256, 2).transpose(0, 2, 3, 1).copy()
    return w8_fz, scales_u8, super_dm


def dequant_w2_g16(
    w2_planes: np.ndarray, scales_u4: np.ndarray, super_dm: np.ndarray
) -> np.ndarray:
    """Bit-exact reference dequant of NPU-native W2_G16 -> [E, N, K] float32."""
    q = unpack_nibble_planar_2bit_to_s4(w2_planes).astype(np.float32)  # [E, N, K]
    e, n, k = q.shape
    sc_u4 = (
        (scales_u4 & np.uint8(0x0F))
        .astype(np.float32)
        .transpose(0, 3, 1, 2)
        .reshape(e, n, k // 16)
    )
    m_u4 = (
        ((scales_u4 >> np.uint8(4)) & np.uint8(0x0F))
        .astype(np.float32)
        .transpose(0, 3, 1, 2)
        .reshape(e, n, k // 16)
    )
    super_k = k // super_dm.shape[1]
    rep = super_k // 16
    d = np.repeat(
        super_dm[:, :, 0, :].astype(np.float32).transpose(0, 2, 1), rep, axis=-1
    )
    dmin = np.repeat(
        super_dm[:, :, 1, :].astype(np.float32).transpose(0, 2, 1), rep, axis=-1
    )
    sc = (d * sc_u4)[:, :, :, None]
    mn = (dmin * m_u4)[:, :, :, None]
    return (q.reshape(e, n, k // 16, 16) * sc - mn).reshape(e, n, k)


def dequant_w3_g16(
    w3_lo2: np.ndarray, w3_hi1: np.ndarray, scales_s8: np.ndarray, super_d: np.ndarray
) -> np.ndarray:
    """Bit-exact reference dequant of NPU-native W3_G16 -> [E, N, K] float32."""
    q = unpack_w3_to_s4(w3_lo2, w3_hi1).astype(np.float32)  # [E, N, K] in [-4, +3]
    e, n, k = q.shape
    sc_s8 = scales_s8.astype(np.float32).transpose(0, 3, 1, 2).reshape(e, n, k // 16)
    d = np.repeat(super_d.astype(np.float32).transpose(0, 2, 1), 16, axis=-1)
    sc = (d * sc_s8)[:, :, :, None]
    return (q.reshape(e, n, k // 16, 16) * sc).reshape(e, n, k)


def dequant_w8_g32(
    w8_fz: np.ndarray, scales_u8: np.ndarray, super_dm: np.ndarray
) -> np.ndarray:
    """Bit-exact reference dequant of NPU-native W8_G32 -> [E, N, K] float32."""
    e, k32, n16, _, _ = w8_fz.shape
    n, k = n16 * 16, k32 * 32
    q = w8_fz.transpose(0, 2, 3, 1, 4).reshape(e, n, k).astype(np.float32)
    sc_u6 = scales_u8[:, :, 0, :].astype(np.float32).transpose(0, 2, 1)
    m_u6 = scales_u8[:, :, 1, :].astype(np.float32).transpose(0, 2, 1)
    d = np.repeat(
        super_dm[:, :, 0, :].astype(np.float32).transpose(0, 2, 1), 8, axis=-1
    )
    dmin = np.repeat(
        super_dm[:, :, 1, :].astype(np.float32).transpose(0, 2, 1), 8, axis=-1
    )
    return (
        q.reshape(e, n, k // 32, 32) * (d * sc_u6)[:, :, :, None]
        - (dmin * m_u6)[:, :, :, None]
    ).reshape(e, n, k)


def quantize_f32_to_w3_g16(
    w_src,
    *,
    shrink_steps: int = 25,
    expert_batch: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [E, N, K] BF16/FP16/FP32 expert weights into NPU-native W3_G16 (Q3_K) bit-planes.

    Uses optimal per-sub-block signed scale polarity (q in [-4, 3] with signed 6-bit scale in [-32, 31]
    covers either [-4*s, +3*s] or [-3*s, +4*s]) plus an MSE shrink grid per G=16 group.
    Returns (w3_lo2, w3_hi1, scales_s8, super_d) matching parse_gguf_q3_k shapes & dtypes.
    """
    import torch

    w_t = w_src if isinstance(w_src, torch.Tensor) else torch.as_tensor(w_src)
    if w_t.ndim != 3:
        raise ValueError(
            f"Expected 3D expert tensor [E, N, K], got shape={tuple(w_t.shape)}"
        )
    e, n, k = int(w_t.shape[0]), int(w_t.shape[1]), int(w_t.shape[2])
    if n % 16 != 0 or k % 256 != 0:
        raise ValueError(
            f"W3_G16 requires N%16==0 and K%256==0, got E={e}, N={n}, K={k}"
        )

    w3_lo2 = np.empty((e, k // 64, n // 16, 256), dtype=np.uint8)
    w3_hi1 = np.empty((e, k // 64, n // 16, 128), dtype=np.uint8)
    scales_s8 = np.empty((e, k // 64, 4, n), dtype=np.int8)
    super_d = np.empty((e, k // 256, n), dtype=np.float16)

    step = max(1, min(expert_batch, e))
    for e0 in range(0, e, step):
        e1 = min(e0 + step, e)
        cnt = e1 - e0
        x = w_t[e0:e1].float().reshape(-1, 16, 16)
        pos_max = x.amax(dim=-1)
        neg_min = (-x).amax(dim=-1)
        sc_pos = torch.maximum(neg_min / 4.0, pos_max / 3.0)
        sc_neg = torch.maximum(pos_max / 4.0, neg_min / 3.0)
        ideal_sc = torch.where(sc_neg < sc_pos, -sc_neg, sc_pos)

        if shrink_steps > 1:
            best_err = torch.full(x.shape[:2], float("inf"), device=x.device)
            best_sc = ideal_sc.clone()
            for s_idx in range(shrink_steps):
                cand = ideal_sc * (1.0 - 0.35 * s_idx / shrink_steps)
                denom = torch.where(cand.abs() > 1e-12, cand, torch.ones_like(cand))
                q_try = (x / denom[..., None]).round().clamp(-4, 3)
                err = ((q_try * cand[..., None]) - x).pow(2).sum(dim=-1)
                m = err < best_err
                best_err = torch.where(m, err, best_err)
                best_sc = torch.where(m, cand, best_sc)
            ideal_sc = best_sc

        sc_max_pos = ideal_sc.clamp(min=0.0).amax(dim=-1) / 31.0
        sc_max_neg = (-ideal_sc.clamp(max=0.0)).amax(dim=-1) / 32.0
        d_fp16 = torch.maximum(sc_max_pos, sc_max_neg).to(torch.float16)
        d_f32 = d_fp16.float()
        d_safe = torch.where(d_f32 > 0.0, d_f32, torch.ones_like(d_f32))
        sc_s8_t = (ideal_sc / d_safe[:, None]).round().clamp(-32, 31)
        eff_sc = d_f32[:, None] * sc_s8_t
        eff_safe = torch.where(eff_sc.abs() > 0.0, eff_sc, torch.ones_like(eff_sc))
        q_s4 = (x / eff_safe[..., None]).round().clamp(-4, 3).to(torch.int8)

        u3 = (q_s4 + 4).to(torch.uint8).cpu().numpy().reshape(cnt, n, k)
        lo2 = (u3 & np.uint8(3)).astype(np.uint8)
        hi1 = ((u3 >> np.uint8(2)) & np.uint8(1)).astype(np.uint8)
        w3_lo2[e0:e1] = _pack_nibble_planar_2bit(lo2)
        w3_hi1[e0:e1] = _pack_1bit_plane_inv(hi1)
        scales_s8[e0:e1] = (
            sc_s8_t.to(torch.int8)
            .cpu()
            .numpy()
            .reshape(cnt, n, k // 64, 4)
            .transpose(0, 2, 3, 1)
        )
        super_d[e0:e1] = (
            d_fp16.cpu().numpy().reshape(cnt, n, k // 256).transpose(0, 2, 1)
        )

    return w3_lo2, w3_hi1, scales_s8, super_d
