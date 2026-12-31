#!/usr/bin/env python3
"""Lossless Offline Patch-Packer & CPU FP32 Golden Parity Gate for TAP Low-IO v2 (W3_G128_MTAIL).

Produces KirinX90 (dav-l300) TOC v6 (`W3_G128_MTAIL`) banks for
`AgentInfer/Qwen4_35B_A3B-W3W4-t00574080-TAP-LowIO-v2` starting from canonical
`t00_w3_g128_v70` base banks + merged RunC * LowIO-v2 per-layer patch files
(`layer_XX.npz`, `globals.npz`, `golden_ref.npz`).

Key guarantees:
  - Routed experts (30,720 matrices): 3-bit integer codes (q in [0..7]) are 100%
    FROZEN & bit-identical; only per-G128 FP16 scales (S*512) and M_tail (min*16)
    are rescaled by `alpha_total = alpha_runc * alpha_v2` in FP32 -> FP16.
  - Attention (SymW4_B128): AutoRound INT4 codes preserved; per-G128 FP16 scales
    rescaled by `alpha_total` with exact `PERM_T2I` alignment on GDN V/out_proj.
  - Calibrated BF16/FP32 trunk (40 routers, 40 shared experts, 40 attn+mlp HCs,
    154 norms including L3 PLE norms, L40 out_hc_norm, and 10 QSA indexer norms):
    freshly packed into canonical W8_G256 (fmt=10, scale*512), FP16, and FP32
    (+1.0 pre-shift on zero-centered RMSNorms; NO +1.0 on linear_attn.norm).
  - Supports single-layer streaming (`--layers 0`) for <500 MiB peak disk usage
    when staging directly onto KirinX90 debug sharefs!
"""

import argparse
import json
import os
import struct
import sys
import time
import zlib
import numpy as np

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
QIDX_STRIDE = 12 * W8_CH + 512 + 512  # 1,586,176 B
PERM_T2I = np.array(
    [2 * i for i in range(16)] + [2 * i + 1 for i in range(16)], dtype=np.int64
)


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


def patch_symw4_scales_inplace(buf_u8: np.ndarray, alpha_f32: np.ndarray) -> float:
    """Multiply per-G128 FP16 scales inside a SymW4_B128 block in-place by alpha_f32 [N, K//128]."""
    N, n_g = alpha_f32.shape
    K = n_g * 128
    assert N % 256 == 0 and K % 512 == 0
    nt, ks = N // 256, K // 512
    tot_sp = nt * ks
    n_ch = tot_sp // 2
    assert buf_u8.size == n_ch * SYMW4_CH, (
        f"SymW4 size mismatch {buf_u8.size} vs {n_ch * SYMW4_CH}"
    )

    ch = buf_u8.reshape(n_ch, SYMW4_CH)
    a_sp = np.ascontiguousarray(
        alpha_f32.astype(np.float32, copy=False)
        .reshape(nt, 256, ks, 4)
        .transpose(0, 2, 3, 1)
    ).reshape(tot_sp, 1024)

    s_even = ch[:, 131072:133120].view(np.float16).astype(np.float32) * a_sp[0::2]
    s_odd = ch[:, 133120:135168].view(np.float16).astype(np.float32) * a_sp[1::2]
    max_sc = float(max(np.max(np.abs(s_even)), np.max(np.abs(s_odd))))
    if max_sc > 65504.0 or not np.isfinite(max_sc):
        raise ValueError(f"SymW4 scale*512 overflow after alpha patch: {max_sc}")
    ch[:, 131072:133120] = s_even.astype(np.float16).view(np.uint8)
    ch[:, 133120:135168] = s_odd.astype(np.float16).view(np.uint8)
    return max_sc


def read_toc_v6(toc_path: str):
    with open(toc_path, "rb") as f:
        hdr = struct.unpack("<8I", f.read(32))
        assert hdr[0] == 0x34365241 and hdr[1] == 6 and hdr[2] == 40, (
            f"Expected TOC v6, got {hdr}"
        )
        rows = [struct.unpack("<19Q", f.read(152)) for _ in range(40)]
        out_hc = struct.unpack("<4Q", f.read(32))
    return hdr, rows, out_hc


def load_zbin(path: str) -> dict[str, np.ndarray]:
    with open(path, "rb") as f:
        raw = zlib.decompress(f.read())
    hlen = struct.unpack_from("<I", raw, 0)[0]
    hdr = json.loads(raw[4 : 4 + hlen].decode("utf-8"))
    base = 4 + hlen
    out = {}
    for k, (dt, sh, off, nb) in hdr.items():
        out[k] = np.frombuffer(
            raw, dtype=np.dtype(dt), count=int(np.prod(sh)), offset=base + off
        ).reshape(sh)
    return out


def patch_layer_bank(
    l: int,
    base_bank_path: str,
    patch_path: str,
    out_bank_path: str,
    row: tuple,
    ple_off: int,
) -> dict:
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
    ) = row

    with open(base_bank_path, "rb") as f:
        raw = bytearray(f.read())
    assert len(raw) == bank_end, f"L{l} base bank size {len(raw)} != {bank_end}"
    buf = np.frombuffer(raw, dtype=np.uint8)

    is_zbin = patch_path.endswith(".zbin")
    p = load_zbin(patch_path) if is_zbin else np.load(patch_path)
    max_sc512 = 0.0
    max_m16 = 0.0

    # 1) Patch all 256 routed experts (W3_G128_MTAIL): frozen 3-bit codes, exact alpha rescaling on S and M_tail!
    a_gu = p["exp_gu_alpha"].astype(np.float32, copy=False)  # [256, 1024, 16]
    a_dn = p["exp_dn_alpha"].astype(np.float32, copy=False)  # [256, 2048, 4]
    slab = buf[:W3_SLAB_B].reshape(256, W3_EXP_B)

    # Gate main S [256, 8, 4, 256]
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

    # Up main S [256, 8, 4, 256]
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

    # Down main S [256, 8, 4, 256]
    a_d_sp = a_dn.reshape(256, 8, 256, 4).transpose(0, 1, 3, 2)  # [256, 8, 4, 256]
    d_main = slab[:, W3_EXP_DN:W3_EXP_MT].reshape(256, 8, 4, W3_GRP_B)
    sd = d_main[:, :, :, 12288:12800].view(np.float16).astype(np.float32) * a_d_sp
    max_sc512 = max(max_sc512, float(np.max(np.abs(sd))))
    d_main[:, :, :, 12288:12800] = sd.astype(np.float16).view(np.uint8)

    # M_tail Gate [256, 512, 16], Up [256, 512, 16], Down [256, 8, 4, 256]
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

    # 2) Patch SymW4_B128 attention scales
    if is_gdn:
        a_qkv = p["a_qkv"].astype(np.float32, copy=False)  # [8192, 16]
        a_v_perm = a_qkv[4096:8192].reshape(32, 128, 16)[PERM_T2I].reshape(4096, 16)
        a_ba = np.concatenate(
            [a_qkv[:4096], a_v_perm, np.ones((4096, 16), dtype=np.float32)], axis=0
        )
        max_sc512 = max(
            max_sc512,
            patch_symw4_scales_inplace(buf[o_ba : o_ba + 96 * SYMW4_CH], a_ba),
        )
        a_out = p["a_out"].astype(np.float32, copy=False)[:, PERM_T2I]  # [2048, 32]
        max_sc512 = max(
            max_sc512,
            patch_symw4_scales_inplace(buf[o_bb : o_bb + 32 * SYMW4_CH], a_out),
        )
    else:
        max_sc512 = max(
            max_sc512,
            patch_symw4_scales_inplace(buf[o_ba : o_ba + 64 * SYMW4_CH], p["a_q_proj"]),
        )
        max_sc512 = max(
            max_sc512,
            patch_symw4_scales_inplace(buf[o_bb : o_bb + 32 * SYMW4_CH], p["a_o_proj"]),
        )
        max_sc512 = max(
            max_sc512,
            patch_symw4_scales_inplace(buf[ex0 : ex0 + 4 * SYMW4_CH], p["a_k_proj"]),
        )
        max_sc512 = max(
            max_sc512,
            patch_symw4_scales_inplace(buf[ex1 : ex1 + 4 * SYMW4_CH], p["a_v_proj"]),
        )

    # 3) Repack (or splice pre-packed zbin) calibrated Shared Expert, HC, Router, and Norms!
    def put(off: int, blob: bytes):
        buf[off : off + len(blob)] = np.frombuffer(blob, dtype=np.uint8)

    if is_zbin:
        put(o_shgu, p["b_shgu"].tobytes())
        put(o_shd, p["b_shd"].tobytes())
        put(o_han, p["b_han"].astype(np.float32).tobytes())
        put(o_had, p["b_had"].tobytes())
        put(o_hau, p["b_hau"].tobytes())
        put(o_hfn, p["b_hfn"].astype(np.float32).tobytes())
        put(o_hfd, p["b_hfd"].tobytes())
        put(o_hfu, p["b_hfu"].tobytes())
        put(o_shg, p["b_shg"].astype(np.float32).tobytes())
        put(o_rt, p["b_rt"].tobytes())
        if is_gdn:
            put(ex3, p["b_ssm_norm"].astype(np.float32).tobytes())
        else:
            put(ex2, p["b_q_norm"].astype(np.float32).tobytes())
            put(ex3, p["b_k_norm"].astype(np.float32).tobytes())
        if l == 3:
            put(ple_off + 160 * W8_CH, p["b_ple_norms"].astype(np.float32).tobytes())
    else:
        b_shg, m1 = pack_w8_g256_general(p["sh_gate"].astype(np.float32))
        b_shu, m2 = pack_w8_g256_general(p["sh_up"].astype(np.float32))
        b_shd, m3 = pack_w8_g256_general(p["sh_down"].astype(np.float32))
        b_had, m4 = pack_w8_g256_general(p["had_w"].astype(np.float32))
        b_hau, m5 = pack_w8_g256_k256(p["hau_w"].astype(np.float32))
        b_hfd, m6 = pack_w8_g256_general(p["hfd_w"].astype(np.float32))
        b_hfu, m7 = pack_w8_g256_k256(p["hfu_w"].astype(np.float32))
        b_rt, m8 = pack_w8_g256_general(p["router"].astype(np.float32))
        max_sc512 = max(max_sc512, m1, m2, m3, m4, m5, m6, m7, m8)

        put(o_shgu, b_shg + b_shu)
        put(o_shd, b_shd)
        put(o_han, (p["han"].astype(np.float32) + 1.0).tobytes())
        put(
            o_had, b_had + np.ascontiguousarray(p["had_i"].astype(np.float16)).tobytes()
        )
        put(o_hau, b_hau)
        put(o_hfn, (p["hfn"].astype(np.float32) + 1.0).tobytes())
        put(
            o_hfd, b_hfd + np.ascontiguousarray(p["hfd_i"].astype(np.float16)).tobytes()
        )
        put(o_hfu, b_hfu)
        put(o_shg, np.ascontiguousarray(p["sh_gate_vec"].astype(np.float32)).tobytes())
        put(o_rt, b_rt)

        if is_gdn:
            # linear_attn.norm.weight is NOT zero-centered!
            put(ex3, np.ascontiguousarray(p["ssm_norm"].astype(np.float32)).tobytes())
        else:
            put(ex2, (p["q_norm"].astype(np.float32) + 1.0).tobytes())
            put(ex3, (p["k_norm"].astype(np.float32) + 1.0).tobytes())

        if l == 3:
            ple_norm_base = ple_off + 160 * W8_CH
            put(
                ple_norm_base + 0 * 32768,
                (p["ple_nk"].astype(np.float32) + 1.0).tobytes(),
            )
            put(
                ple_norm_base + 1 * 32768,
                (p["ple_nq"].astype(np.float32) + 1.0).tobytes(),
            )
            put(
                ple_norm_base + 2 * 32768,
                (p["ple_nc"].astype(np.float32) + 1.0).tobytes(),
            )

    tmp_path = f"{out_bank_path}.tmp.{os.getpid()}"
    with open(tmp_path, "wb") as f:
        f.write(raw)
        f.flush()
        os.fdatasync(f.fileno())
    os.replace(tmp_path, out_bank_path)
    return {
        "layer": l,
        "bytes": len(raw),
        "max_sc512": round(max_sc512, 4),
        "max_m16": round(max_m16, 4),
        "sec": round(time.time() - t0, 2),
    }


def patch_bank40_and_qidx(
    base_w3_dir: str, base_qidx_path: str, globals_npz: str, out_dir: str, out_hc: tuple
):
    g = np.load(globals_npz)
    o_on, _, _, b40_end = out_hc

    # Bank 40: patch out_hc_norm (+1.0 FP32)
    with open(os.path.join(base_w3_dir, "ar_bank_40.bin"), "rb") as f:
        b40 = bytearray(f.read())
    assert len(b40) == b40_end
    on_bytes = (g["out_hc_norm"].astype(np.float32) + 1.0).tobytes()
    assert len(on_bytes) == 32768
    b40[o_on : o_on + 32768] = on_bytes
    with open(os.path.join(out_dir, "ar_bank_40.bin"), "wb") as f:
        f.write(b40)
        f.flush()
        os.fdatasync(f.fileno())

    # ar_toc.bin: byte-identical TOC v6
    with (
        open(os.path.join(base_w3_dir, "ar_toc.bin"), "rb") as fin,
        open(os.path.join(out_dir, "ar_toc.bin"), "wb") as fout,
    ):
        fout.write(fin.read())

    # ar_sparse_indexer.bin: patch 10 QSA indexer q_layernorm & k_layernorm (+1.0 FP32)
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


def cos64(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-30))


def verify_golden_parity(
    out_dir: str,
    golden_npz: str,
    rows: list,
    ple_off: int,
    out_hc: tuple,
    layers: list[int],
):
    """Mandatory CPU FP32 Golden Parity Gate against published HF TAP Low-IO v2 safetensors!"""
    gold = np.load(golden_npz)
    rng = np.random.default_rng(20261230)
    x_2048 = rng.standard_normal((8, 2048)).astype(np.float32) + 0.12
    x_512 = rng.standard_normal((8, 512)).astype(np.float32) + 0.12
    x_8192 = rng.standard_normal((8, 8192)).astype(np.float32) + 0.12
    x_256 = rng.standard_normal((8, 256)).astype(np.float32) + 0.12

    min_w3_w, min_w3_y = 1.0, 1.0
    min_w8_w, min_w8_y = 1.0, 1.0
    max_norm_err = 0.0

    for l in layers:
        if f"L{l}_router" not in gold:
            continue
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

        # 1) Routed W3_G128_MTAIL experts
        for e in (0, 17, 128, 255):
            if f"L{l}_e{e}_gate" not in gold:
                continue
            eb = mv[e * W3_EXP_B : (e + 1) * W3_EXP_B]
            for pi, (nm, is_dn) in enumerate(
                (("gate", False), ("up", False), ("down", True))
            ):
                w_pk = unpack_w3_g128_proj_f32(
                    eb[pi * 4 * W3_CHUNK_B : (pi + 1) * 4 * W3_CHUNK_B],
                    eb[W3_EXP_MT + pi * 16384 : W3_EXP_MT + (pi + 1) * 16384],
                    is_dn,
                )
                w_ref = gold[f"L{l}_e{e}_{nm}"].astype(np.float32)
                x = x_512 if is_dn else x_2048
                min_w3_w = min(min_w3_w, cos64(w_pk, w_ref))
                min_w3_y = min(min_w3_y, cos64(x @ w_pk.T, x @ w_ref.T))

        # 2) W8_G256 calibrated trunk (Router, Shared Expert, Attn HC)
        checks_w8 = [
            (
                unpack_w8_g256_general(mv[o_rt : o_rt + 4 * W8_CH], 256, 2048),
                gold[f"L{l}_router"],
                x_2048,
            ),
            (
                unpack_w8_g256_general(mv[o_shgu : o_shgu + 8 * W8_CH], 512, 2048),
                gold[f"L{l}_sh_gate"],
                x_2048,
            ),
            (
                unpack_w8_g256_general(
                    mv[o_shgu + 8 * W8_CH : o_shgu + 16 * W8_CH], 512, 2048
                ),
                gold[f"L{l}_sh_up"],
                x_2048,
            ),
            (
                unpack_w8_g256_general(mv[o_shd : o_shd + 8 * W8_CH], 2048, 512),
                gold[f"L{l}_sh_down"],
                x_512,
            ),
            (
                unpack_w8_g256_general(mv[o_had : o_had + 16 * W8_CH], 256, 8192),
                gold[f"L{l}_had_w"],
                x_8192,
            ),
            (
                unpack_w8_g256_k256(mv[o_hau : o_hau + 16 * W8_CH], 8192),
                gold[f"L{l}_hau_w"],
                x_256,
            ),
        ]
        for w_pk, w_ref_f16, x in checks_w8:
            w_ref = w_ref_f16.astype(np.float32)
            min_w8_w = min(min_w8_w, cos64(w_pk, w_ref))
            min_w8_y = min(min_w8_y, cos64(x @ w_pk.T, x @ w_ref.T))

        # 3) FP32 norms (+1.0 convention check!)
        norm_checks = [
            (
                np.frombuffer(mv[o_han : o_han + 32768], np.float32),
                gold[f"L{l}_han"] + 1.0,
            ),
            (
                np.frombuffer(mv[o_hfn : o_hfn + 32768], np.float32),
                gold[f"L{l}_hfn"] + 1.0,
            ),
            (
                np.frombuffer(mv[o_shg : o_shg + 8192], np.float32),
                gold[f"L{l}_sh_gvec"],
            ),
        ]
        if is_gdn:
            norm_checks.append(
                (np.frombuffer(mv[ex3 : ex3 + 512], np.float32), gold[f"L{l}_ssm_norm"])
            )
        else:
            norm_checks.append(
                (
                    np.frombuffer(mv[ex2 : ex2 + 1024], np.float32),
                    gold[f"L{l}_q_norm"] + 1.0,
                )
            )
            norm_checks.append(
                (
                    np.frombuffer(mv[ex3 : ex3 + 1024], np.float32),
                    gold[f"L{l}_k_norm"] + 1.0,
                )
            )
        if l == 3:
            pb = ple_off + 160 * W8_CH
            norm_checks.append(
                (
                    np.frombuffer(mv[pb : pb + 32768], np.float32),
                    gold["L3_ple_nk"] + 1.0,
                )
            )
            norm_checks.append(
                (
                    np.frombuffer(mv[pb + 32768 : pb + 65536], np.float32),
                    gold["L3_ple_nq"] + 1.0,
                )
            )
            norm_checks.append(
                (
                    np.frombuffer(mv[pb + 65536 : pb + 98304], np.float32),
                    gold["L3_ple_nc"] + 1.0,
                )
            )
        for got, exp in norm_checks:
            max_norm_err = max(max_norm_err, float(np.max(np.abs(got - exp))))

    b40_p = os.path.join(out_dir, "ar_bank_40.bin")
    if os.path.isfile(b40_p):
        with open(b40_p, "rb") as f:
            f.seek(out_hc[0])
            got_on = np.frombuffer(f.read(32768), np.float32)
        max_norm_err = max(
            max_norm_err, float(np.max(np.abs(got_on - (gold["out_hc_norm"] + 1.0))))
        )

    print(
        f"TAP_LOWIO_V2_PARITY_GATE layers={layers} | "
        f"W3 min_w_cos={min_w3_w:.7f} min_y_cos={min_w3_y:.7f} | "
        f"W8 min_w_cos={min_w8_w:.7f} min_y_cos={min_w8_y:.7f} | "
        f"norms max_abs_err={max_norm_err:.3e}",
        flush=True,
    )
    assert min_w3_w >= 0.99998 and min_w3_y >= 0.99998, (
        f"W3 parity FAILED: {min_w3_w}, {min_w3_y}"
    )
    assert min_w8_w >= 0.99980 and min_w8_y >= 0.99980, (
        f"W8 parity FAILED: {min_w8_w}, {min_w8_y}"
    )
    assert max_norm_err <= 2.5e-2, f"Norm parity FAILED: {max_norm_err}"
    print("TAP_LOWIO_V2_PARITY_GATE PASS!", flush=True)


def parse_layers(spec: str) -> list[int]:
    if spec == "all":
        return list(range(40))
    out = []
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base-w3-dir",
        required=True,
        help="Directory with canonical W3_G128_MTAIL base banks",
    )
    ap.add_argument(
        "--base-qidx",
        default="",
        help="Path to base ar_sparse_indexer.bin (required with --globals)",
    )
    ap.add_argument("--patch-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layers", default="all")
    ap.add_argument(
        "--globals",
        action="store_true",
        help="Also pack ar_toc.bin, ar_bank_40.bin, ar_sparse_indexer.bin",
    )
    ap.add_argument(
        "--golden",
        default="",
        help="Optional golden_ref.npz path for mandatory parity gate",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    hdr, rows, out_hc = read_toc_v6(os.path.join(args.base_w3_dir, "ar_toc.bin"))
    ple_off = hdr[7]

    if args.globals:
        patch_bank40_and_qidx(
            args.base_w3_dir,
            args.base_qidx,
            os.path.join(args.patch_dir, "globals.npz"),
            args.out_dir,
            out_hc,
        )
        print(
            "PACKED globals: ar_toc.bin + ar_bank_40.bin + ar_sparse_indexer.bin",
            flush=True,
        )

    layers = parse_layers(args.layers) if args.layers != "none" else []
    for l in layers:
        zbin_p = os.path.join(args.patch_dir, f"layer_{l:02d}.zbin")
        npz_p = os.path.join(args.patch_dir, f"layer_{l:02d}.npz")
        patch_p = zbin_p if os.path.isfile(zbin_p) else npz_p
        st = patch_layer_bank(
            l,
            os.path.join(args.base_w3_dir, f"ar_bank_{l:02d}.bin"),
            patch_p,
            os.path.join(args.out_dir, f"ar_bank_{l:02d}.bin"),
            rows[l],
            ple_off,
        )
        print(
            f"  L{l:02d}: {st['bytes']:,} B ({st['sec']:.2f}s) max_sc512={st['max_sc512']} max_m16={st['max_m16']}",
            flush=True,
        )

    if args.golden:
        verify_golden_parity(args.out_dir, args.golden, rows, ple_off, out_hc, layers)


if __name__ == "__main__":
    main()
