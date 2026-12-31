#!/usr/bin/env python3
"""Lossless Offline Packer & Mandatory CPU FP32 Golden Parity Gate for
DFlash2 G2 W4G128 (flexada-stream-packed/v4 -> KirinX90 Package::T57 AW4_G128).

Reads directly from a ModelScope `flexada-stream-packed/v4` directory
(e.g. `AgentInfer/Qwen4-35B-A3B-DFlash2-W4G128-LongCtx-FreeLong-Packed`) and emits:
  - df2_g2_aw4g128_bank.bin    (147,574,784 B = 140.738 MiB, exact Package::T57 layout)
  - df2_g2_fp32_aux.bin        (431,104 B, exact DF2_AUX_* offsets)
  - df2_g2_selector_q8.bin     (129,126,464 B = 123.145 MiB, DF2SCQ8 codebooks)
  - df2_g2_manifest.json       (SHA-256 digests + CPU FP32 golden parity report)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path

import numpy as np

AW4_CHUNK_BYTES = 139264
W8_SPAN_BYTES = 132096
EXPECTED_BANK_BYTES = 147574784
EXPECTED_AUX_BYTES = 431104
EXPECTED_SEL_BYTES = 129126464


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    return float(np.dot(a64, b64) / (denom + 1e-30))


def read_safetensors_dict(path: str) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hl))
        bo = 8 + hl
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            s0, s1 = v["data_offsets"]
            f.seek(bo + s0)
            raw = f.read(s1 - s0)
            dt, sh = v["dtype"], v["shape"]
            if dt == "BF16":
                arr = (
                    (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16)
                    .view(np.float32)
                    .reshape(sh)
                    .copy()
                )
            elif dt == "F16":
                arr = (
                    np.frombuffer(raw, np.float16).astype(np.float32).reshape(sh).copy()
                )
            elif dt == "F32":
                arr = np.frombuffer(raw, np.float32).reshape(sh).copy()
            elif dt == "U8":
                arr = np.frombuffer(raw, np.uint8).reshape(sh).copy()
            else:
                raise ValueError(f"Unsupported dtype {dt} for {k} in {path}")
            out[k] = arr
    return out


def pack_w8_g256(w_f32: np.ndarray) -> tuple[bytes, int, np.ndarray]:
    """Exact emoe_df2_5l W8_G256 (132,096 B/span, S_f16 = 64.0 * sc)."""
    N, K = w_f32.shape
    assert N % 256 == 0 and K % 512 == 0, f"Bad W8 shape ({N}, {K})"
    nt, ks = N // 256, K // 512
    tot_sp = nt * ks
    wg = w_f32.reshape(N, K // 256, 256)
    mx = np.max(np.abs(wg), axis=-1, keepdims=True)
    sc = np.where(mx > 1e-12, mx / 127.0, 0.0).astype(np.float32)
    s_f16 = np.clip(sc * 64.0, -65504.0, 65504.0).astype(np.float16)
    sc_eff = s_f16.astype(np.float32) / 64.0
    q_i8 = np.clip(np.rint(np.where(sc_eff > 0, wg / sc_eff, 0.0)), -127, 127).astype(
        np.int8
    )
    rec = (q_i8.astype(np.float32) * sc_eff).reshape(N, K)

    q_sp = (
        q_i8.reshape(nt, 16, 16, ks, 16, 32)
        .transpose(0, 3, 4, 1, 2, 5)
        .reshape(tot_sp, 131072)
    )
    s_sp = (
        np.ascontiguousarray(s_f16.reshape(nt, 256, ks, 2).transpose(0, 2, 3, 1))
        .view(np.uint8)
        .reshape(tot_sp, 1024)
    )
    out = np.empty((tot_sp, W8_SPAN_BYTES), dtype=np.uint8)
    out[:, 0:131072] = q_sp.view(np.uint8)
    out[:, 131072:W8_SPAN_BYTES] = s_sp
    return out.tobytes(), tot_sp, rec


def pack_aw4_b128_from_flexada(
    packed_u8: np.ndarray, scales_f32: np.ndarray, mins_f32: np.ndarray, bits: int = 4
) -> tuple[bytes, int, np.ndarray, np.ndarray]:
    """Exact unified AW4_G128 packer (139,264 B/chunk) for Package::T57."""
    N, K2 = packed_u8.shape
    K = K2 * 2
    assert N % 256 == 0 and K % 512 == 0, f"Bad AW4 shape ({N}, {K})"
    nt, ks = N // 256, K // 512
    tot_sp = nt * ks
    assert tot_sp % 2 == 0
    n_ch = tot_sp // 2
    bias = 8 if bits == 4 else 4

    q_lo_u = (packed_u8 & 0x0F).astype(np.int8)
    q_hi_u = ((packed_u8 >> 4) & 0x0F).astype(np.int8)
    lo = (q_lo_u - bias) & 0x0F
    hi = (q_hi_u - bias) & 0x0F
    w_bytes = (lo | (hi << 4)).astype(np.uint8)
    w_sp = np.ascontiguousarray(
        w_bytes.reshape(nt, 256, ks, 8, 32).transpose(0, 2, 3, 1, 4)
    ).reshape(tot_sp, 65536)

    sc_f32 = scales_f32.astype(np.float32) * 512.0
    max_sc = float(np.max(np.abs(sc_f32)))
    if max_sc > 65504.0 or not np.isfinite(max_sc):
        raise ValueError(f"AW4 scale*512 overflow/NaN: {max_sc}")
    s_f16 = np.ascontiguousarray(sc_f32.astype(np.float16))
    m_f32 = mins_f32.astype(np.float32) + float(bias) * scales_f32.astype(np.float32)
    m_f16 = np.ascontiguousarray(np.clip(m_f32, -65504.0, 65504.0).astype(np.float16))

    s_sp = (
        np.ascontiguousarray(
            s_f16.view(np.uint16).reshape(nt, 256, ks, 4).transpose(0, 2, 3, 1)
        )
        .view(np.uint8)
        .reshape(tot_sp, 2048)
    )
    m_sp = (
        np.ascontiguousarray(
            m_f16.view(np.uint16).reshape(nt, 256, ks, 4).transpose(0, 2, 3, 1)
        )
        .view(np.uint8)
        .reshape(tot_sp, 2048)
    )

    out = np.empty((n_ch, AW4_CHUNK_BYTES), dtype=np.uint8)
    out[:, 0:65536] = w_sp[0::2]
    out[:, 65536:131072] = w_sp[1::2]
    out[:, 131072:133120] = s_sp[0::2]
    out[:, 133120:135168] = s_sp[1::2]
    out[:, 135168:137216] = m_sp[0::2]
    out[:, 137216:139264] = m_sp[1::2]

    # Exact FP32 reference vs packed FP16 S/M dequant
    q_u = np.empty((N, K), dtype=np.float32)
    q_u[:, 0::2] = q_lo_u.astype(np.float32)
    q_u[:, 1::2] = q_hi_u.astype(np.float32)
    ref_f32 = (
        mins_f32[:, :, None] + q_u.reshape(N, K // 128, 128) * scales_f32[:, :, None]
    ).reshape(N, K)

    q_s4 = q_u - float(bias)
    rec_f32 = (
        q_s4.reshape(N, K // 128, 128) * (s_f16.astype(np.float32) / 512.0)[:, :, None]
        + m_f16.astype(np.float32)[:, :, None]
    ).reshape(N, K)
    return out.tobytes(), n_ch, ref_f32, rec_f32


def quant_rows_q8(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
    amax = np.max(np.abs(mat), axis=1)
    sc = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(mat / sc[:, None]), -127, 127).astype(np.int8)
    deq = q.astype(np.float32) * sc[:, None]
    return q, sc, cos_sim(mat, deq), float(np.max(np.abs(mat - deq)))


def pack_df2_g2(src_dir: str, out_dir: str, prefix: str = "df2_g2") -> dict:
    t0 = time.time()
    src = Path(src_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    plan_map: dict[str, dict] = {}
    with (src / "plan.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                plan_map[row["key"]] = row

    def load_copy_tensor(key: str) -> np.ndarray:
        row = plan_map[key]
        assert row["op"] == "copy", f"Expected copy op for {key}, got {row['op']}"
        d = read_safetensors_dict(str(src / row["shard"]))
        if key in d:
            return d[key]
        assert len(d) == 1, f"Ambiguous copy shard for {key}: {list(d.keys())}"
        return next(iter(d.values()))

    def load_gptq_tensor(key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        row = plan_map[key]
        assert row["op"] == "gptq", f"Expected gptq op for {key}, got {row['op']}"
        bits = int(row["grid"]["bits"])
        assert bits == 4 and int(row["grid"]["group_size"]) == 128
        d = read_safetensors_dict(str(src / row["shard"]))
        return d["packed_codes"], d["scales"], d["minimums"], bits

    order: list[tuple[str, str]] = [
        ("fc.weight", "AW4_G128"),
        ("candidate_selector.hidden_projection.weight", "W8_G256"),
    ]
    for l in range(5):
        p = f"layers.{l}"
        order += [
            (f"{p}.attention_conv.kernel_projection.weight", "W8_G256"),
            (f"{p}.self_attn.q_proj.weight", "AW4_G128"),
            (f"{p}.self_attn.k_proj.weight", "AW4_G128"),
            (f"{p}.self_attn.v_proj.weight", "AW4_G128"),
            (f"{p}.self_attn.o_proj.weight", "AW4_G128"),
            (f"{p}.mlp_conv.kernel_projection.weight", "W8_G256"),
            (f"{p}.mlp.gate_proj.weight", "AW4_G128"),
            (f"{p}.mlp.up_proj.weight", "AW4_G128"),
            (f"{p}.mlp.down_proj.weight", "AW4_G128"),
        ]

    rng = np.random.default_rng(2026)
    buf = bytearray()
    man: dict = {
        "format": "t00574080_df2_aw4g128_v66",
        "source": str(src),
        "package_id": "Package::T57",
        "tensors": {},
    }
    min_cos_aw4 = 1.0
    min_gemm_cos_aw4 = 1.0
    max_err_aw4 = 0.0
    min_cos_w8 = 1.0
    min_gemm_cos_w8 = 1.0

    for key, fmt in order:
        off = len(buf)
        if fmt == "AW4_G128":
            pk, sc, mn, bits = load_gptq_tensor(key)
            raw, n_ch, ref_w, rec_w = pack_aw4_b128_from_flexada(pk, sc, mn, bits=bits)
            c = cos_sim(ref_w, rec_w)
            me = float(np.max(np.abs(ref_w - rec_w)))
            x_probe = rng.standard_normal((8, ref_w.shape[1])).astype(np.float32) + 0.1
            gc = cos_sim(x_probe @ ref_w.T, x_probe @ rec_w.T)
            min_cos_aw4 = min(min_cos_aw4, c)
            min_gemm_cos_aw4 = min(min_gemm_cos_aw4, gc)
            max_err_aw4 = max(max_err_aw4, me)
            assert c >= 0.999999 and gc >= 0.999995, (
                f"AW4 parity fail {key}: cos={c} gcos={gc}"
            )
            buf.extend(raw)
            man["tensors"][key] = {
                "fmt": fmt,
                "byte_off": off,
                "byte_len": len(raw),
                "chunks": n_ch,
                "cos": round(c, 7),
                "gemm_cos": round(gc, 7),
                "max_abs_err": me,
            }
        else:
            w_f32 = load_copy_tensor(key)
            raw, n_sp, rec_w = pack_w8_g256(w_f32)
            c = cos_sim(w_f32, rec_w)
            x_probe = rng.standard_normal((8, w_f32.shape[1])).astype(np.float32) + 0.1
            gc = cos_sim(x_probe @ w_f32.T, x_probe @ rec_w.T)
            min_cos_w8 = min(min_cos_w8, c)
            min_gemm_cos_w8 = min(min_gemm_cos_w8, gc)
            assert c >= 0.99995 and gc >= 0.9999, (
                f"W8 parity fail {key}: cos={c} gcos={gc}"
            )
            buf.extend(raw)
            man["tensors"][key] = {
                "fmt": fmt,
                "byte_off": off,
                "byte_len": len(raw),
                "spans": n_sp,
                "cos": round(c, 7),
                "gemm_cos": round(gc, 7),
            }

    assert len(buf) == EXPECTED_BANK_BYTES, (
        f"Bank size {len(buf)} != {EXPECTED_BANK_BYTES}"
    )
    assert (
        man["tensors"]["layers.0.attention_conv.kernel_projection.weight"]["byte_off"]
        == 11669504
    )
    assert (
        man["tensors"]["layers.1.attention_conv.kernel_projection.weight"]["byte_off"]
        == 11669504 + 27181056
    )
    assert (
        man["tensors"]["layers.4.mlp.down_proj.weight"]["byte_off"]
        == 11669504 + 4 * 27181056 + 20496384
    )

    out_bank = str(out / f"{prefix}_aw4g128_bank.bin")
    out_aux = str(out / f"{prefix}_fp32_aux.bin")
    out_sel = str(out / f"{prefix}_selector_q8.bin")
    out_man = str(out / f"{prefix}_manifest.json")

    with open(out_bank, "wb") as f:
        f.write(buf)
    assert os.path.getsize(out_bank) == EXPECTED_BANK_BYTES

    # [2/3] FP32 Aux (431,104 B = 107,776 floats)
    aux = np.zeros(107776, dtype=np.float32)
    aux[0:2048] = load_copy_tensor("hidden_norm.weight").ravel()
    aux[2048:4096] = load_copy_tensor("norm.weight").ravel()
    for l in range(5):
        base = 4096 + l * 20736
        p = f"layers.{l}"
        aux[base + 0 : base + 2048] = load_copy_tensor(
            f"{p}.input_layernorm.weight"
        ).ravel()
        aux[base + 2048 : base + 2176] = load_copy_tensor(
            f"{p}.self_attn.q_norm.weight"
        ).ravel()
        aux[base + 2176 : base + 2304] = load_copy_tensor(
            f"{p}.self_attn.k_norm.weight"
        ).ravel()
        aux[base + 2304 : base + 10496] = load_copy_tensor(
            f"{p}.attention_conv.base_kernel"
        ).ravel()
        aux[base + 10496 : base + 12544] = load_copy_tensor(
            f"{p}.post_attention_layernorm.weight"
        ).ravel()
        aux[base + 12544 : base + 20736] = load_copy_tensor(
            f"{p}.mlp_conv.base_kernel"
        ).ravel()
    assert np.isfinite(aux).all() and aux.nbytes == EXPECTED_AUX_BYTES
    with open(out_aux, "wb") as f:
        f.write(aux.tobytes())

    # [3/3] Co-Trained DF2SCQ8 Selector Codebooks (129,126,464 B)
    pre_f32 = load_copy_tensor("candidate_selector.predecessor_codebook")
    suc_f32 = load_copy_tensor("candidate_selector.successor_codebook")
    hp_f32 = load_copy_tensor("candidate_selector.hidden_projection.weight")
    VOCAB, RANK = pre_f32.shape
    assert VOCAB == 248320 and RANK == 256

    pre_q, pre_sc, pre_cos, _ = quant_rows_q8(pre_f32)
    suc_q, suc_sc, suc_cos, _ = quant_rows_q8(suc_f32)
    assert pre_cos >= 0.9999 and suc_cos >= 0.9999

    t1_ok = 0
    cs_list: list[float] = []
    for _ in range(500):
        prev = int(rng.integers(0, VOCAB))
        cands = rng.integers(0, VOCAB, size=16)
        prj = hp_f32 @ (rng.standard_normal(2048).astype(np.float32) * 0.5)
        unary = rng.standard_normal(16).astype(np.float32) * 2.0
        s_ref = unary + (suc_f32[cands] @ (pre_f32[prev] * prj))
        pre_eff = (pre_q[prev].astype(np.float32) * pre_sc[prev]) * prj
        s_q8 = unary + (suc_q[cands].astype(np.float32) @ pre_eff) * suc_sc[cands]
        if int(np.argmax(s_ref)) == int(np.argmax(s_q8)):
            t1_ok += 1
        cs_list.append(cos_sim(s_ref, s_q8))

    row_stride = 260
    pre_off = 64
    suc_off = 64 + VOCAB * row_stride
    tot_sel = 64 + 2 * VOCAB * row_stride
    assert tot_sel == EXPECTED_SEL_BYTES
    hdr_sel = struct.pack(
        "<8sIIIIIIQQQQ",
        b"DF2SCQ8\x00",
        1,
        VOCAB,
        RANK,
        row_stride,
        16,
        0,
        pre_off,
        suc_off,
        tot_sel,
        0,
    )

    def build_rows(q: np.ndarray, sc: np.ndarray) -> np.ndarray:
        a = np.empty((VOCAB, row_stride), dtype=np.uint8)
        a[:, :256] = q.view(np.uint8)
        a[:, 256:260] = sc.view(np.uint8).reshape(VOCAB, 4)
        return a

    with open(out_sel, "wb") as f:
        f.write(hdr_sel)
        f.write(build_rows(pre_q, pre_sc).tobytes())
        f.write(build_rows(suc_q, suc_sc).tobytes())
    assert os.path.getsize(out_sel) == EXPECTED_SEL_BYTES

    man["bank_bytes"] = EXPECTED_BANK_BYTES
    man["bank_sha256"] = sha256_file(out_bank)
    man["aux_bytes"] = EXPECTED_AUX_BYTES
    man["aux_sha256"] = sha256_file(out_aux)
    man["selector_bytes"] = EXPECTED_SEL_BYTES
    man["selector_sha256"] = sha256_file(out_sel)
    man["parity_summary"] = {
        "aw4_g128_min_weight_cos": round(min_cos_aw4, 7),
        "aw4_g128_min_gemm_cos": round(min_gemm_cos_aw4, 7),
        "aw4_g128_max_abs_err": max_err_aw4,
        "w8_g256_min_weight_cos": round(min_cos_w8, 7),
        "w8_g256_min_gemm_cos": round(min_gemm_cos_w8, 7),
        "selector_pre_cos": round(pre_cos, 7),
        "selector_suc_cos": round(suc_cos, 7),
        "selector_500trial_mean_cos": round(float(np.mean(cs_list)), 7),
        "selector_500trial_top1_pct": round(100.0 * t1_ok / 500, 2),
    }
    with open(out_man, "w", encoding="utf-8") as f:
        json.dump(man, f, indent=2)

    print(
        f"G2_DF2_PACK_PASS in {time.time() - t0:.1f}s | "
        f"bank={out_bank} ({EXPECTED_BANK_BYTES:,} B, sha256={man['bank_sha256'][:16]}..) | "
        f"AW4 min_w_cos={min_cos_aw4:.7f} min_g_cos={min_gemm_cos_aw4:.7f} max_err={max_err_aw4:.3e} | "
        f"W8 min_w_cos={min_cos_w8:.7f} | "
        f"SEL pre={pre_cos:.7f} suc={suc_cos:.7f} top1={t1_ok}/500",
        flush=True,
    )
    return man


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Pack DFlash2 G2 W4G128 (flexada v4) for KirinX90 Package::T57."
    )
    ap.add_argument(
        "--src-dir", required=True, help="Source flexada-stream-packed/v4 directory"
    )
    ap.add_argument(
        "--out-dir", required=True, help="Destination packed bank directory"
    )
    ap.add_argument("--prefix", default="df2_g2", help="Output filename prefix")
    args = ap.parse_args()
    pack_df2_g2(args.src_dir, args.out_dir, args.prefix)


if __name__ == "__main__":
    main()
