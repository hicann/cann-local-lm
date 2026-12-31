#!/usr/bin/env python3
"""Parallel KirinX90 v66 Packer for t00574080/Qwen4_35B_A3B (flexada-stream-packed/v4):
- 30,720 Routed Experts (W3 G128 affine: q in [0..7], s4=q-4, m_eff=min+4*s) -> AW4_B128 (fmt=9, 139,264 B/ch)
- 100 Attention (W4 G128 affine: q in [0..15], s4=q-8, m_eff=min+8*s)        -> AW4_B128 (fmt=9, 139,264 B/ch)
- 30 GDN in_proj_z (lossless BF16 Qwen4 + fetched 11 shards)                 -> AW4_B128 (concatenated into qkvz)
- Non-experts (HC Q8_278K hcFmt=8, Shared Q8, Router Q8, PLE Q8, norms/GDN)  -> bit-exact splice from verified hc_q8/
- bank_40: Unified Target+Draft SymW4_B128 lm_head (250.08 MiB) + output_hc Q8_278K (4.28 MiB)
- ar_toc.bin: magic=0x34365241 ("AR64"), version=3 (hcFmt=8, attn/exp fmt=9 AW4_B128, lmFmt=7 SymW4_B128)
"""

import json
import multiprocessing as mp
import os
import struct
import time
import numpy as np

SRC_T57 = "/mnt/e/models/t00574080/Qwen4_35B_A3B"
SRC_QWEN = "/mnt/e/models/Qwen/Qwen4-35B-A3B"
SRC_HCQ8 = "/mnt/e/models/kirin_builds/autoround_w4a16_v64/hc_q8"
SRC_AR = "/mnt/e/models/kirin_builds/autoround_w4a16_v64"
OUT_DIR = "/mnt/e/models/kirin_builds/t00574080_v66"
IN_PROJ_Z_DIR = os.path.join(OUT_DIR, "in_proj_z_bf16")

AW4_CHUNK = 139264
Q8_CHUNK = 278528
SYMW4_CH = 135168
EXP_UP_OFF = 4 * AW4_CHUNK  # 557,056 B
EXP_DN_OFF = 8 * AW4_CHUNK  # 1,114,112 B
EXP_STRIDE = 12 * AW4_CHUNK  # 1,671,168 B

# GDN 32 value head permutation matching emoe_q4_full41 RunGdn / RunGdn_Batch
PERM_T2I = np.array(
    [2 * i for i in range(16)] + [2 * i + 1 for i in range(16)], dtype=np.int64
)


def copy_9p_safe(src, dst):
    with open(src, "rb") as fin, open(dst, "wb", buffering=0) as fout:
        while True:
            b = fin.read(65536)
            if not b:
                break
            for att in range(10):
                try:
                    fout.write(b)
                    break
                except OSError:
                    time.sleep(0.05 * (att + 1))
            else:
                raise
        os.fdatasync(fout.fileno())
        try:
            os.posix_fadvise(fout.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass


def pread_safe(fd, nbytes, off):
    out = bytearray()
    rem = nbytes
    cur = off
    while rem > 0:
        want = min(65536, rem)
        for att in range(8):
            try:
                chunk = os.pread(fd, want, cur)
                break
            except OSError:
                time.sleep(0.05 * (att + 1))
        if not chunk:
            raise EOFError(f"Short pread at {cur} rem={rem}")
        out.extend(chunk)
        cur += len(chunk)
        rem -= len(chunk)
    return bytes(out)


def read_flexada_shard(path):
    with open(path, "rb") as f:
        hl = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hl))
        bo = 8 + hl
        res = {}
        for k in ("packed_codes", "scales", "minimums"):
            v = hdr[k]
            s0, s1 = v["data_offsets"]
            f.seek(bo + s0)
            raw = f.read(s1 - s0)
            dt, sh = v["dtype"], v["shape"]
            if dt == "U8":
                res[k] = np.frombuffer(raw, np.uint8).reshape(sh).copy()
            elif dt == "F32":
                res[k] = np.frombuffer(raw, np.float32).reshape(sh).copy()
            else:
                raise ValueError(f"Unexpected dtype {dt} for {k} in {path}")
        return res["packed_codes"], res["scales"], res["minimums"]


def pack_aw4_b128(packed_u8, scales_f32, mins_f32, bits):
    """Exact unified AW4_B128 (139,264 B/chunk):
    [0..65536):       span 0 FRACTAL_ZN signed int4 (s4 = q - bias)
    [65536..131072):  span 1 FRACTAL_ZN signed int4
    [131072..133120): span 0 FP16 S = scale * 512.0  ([4(g128), 256(n)])
    [133120..135168): span 1 FP16 S = scale * 512.0
    [135168..137216): span 0 FP16 M = min + bias * scale ([4(g128), 256(n)])
    [137216..139264): span 1 FP16 M = min + bias * scale
    """
    N, K2 = packed_u8.shape
    K = K2 * 2
    assert N % 256 == 0 and K % 512 == 0, f"Bad shape ({N}, {K})"
    nt, ks = N // 256, K // 512
    tot_sp = nt * ks
    assert tot_sp % 2 == 0
    n_ch = tot_sp // 2
    bias = 8 if bits == 4 else 4

    lo = ((packed_u8 & 0x0F).astype(np.int8) - bias) & 0x0F
    hi = (((packed_u8 >> 4) & 0x0F).astype(np.int8) - bias) & 0x0F
    w_bytes = (lo | (hi << 4)).astype(np.uint8)
    w_sp = np.ascontiguousarray(
        w_bytes.reshape(nt, 256, ks, 8, 32).transpose(0, 2, 3, 1, 4)
    ).reshape(tot_sp, 65536)

    sc_f32 = scales_f32.astype(np.float32) * 512.0
    max_sc = float(np.max(np.abs(sc_f32)))
    if max_sc > 65504.0 or not np.isfinite(max_sc):
        raise ValueError(f"AW4 scale*512 overflow/NaN: {max_sc}")
    s_u16 = np.ascontiguousarray(sc_f32.astype(np.float16)).view(np.uint16)
    m_f32 = mins_f32.astype(np.float32) + float(bias) * scales_f32.astype(np.float32)
    m_u16 = np.ascontiguousarray(
        np.clip(m_f32, -65504.0, 65504.0).astype(np.float16)
    ).view(np.uint16)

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

    out = np.empty((n_ch, AW4_CHUNK), dtype=np.uint8)
    out[:, 0:65536] = w_sp[0::2]
    out[:, 65536:131072] = w_sp[1::2]
    out[:, 131072:133120] = s_sp[0::2]
    out[:, 133120:135168] = s_sp[1::2]
    out[:, 135168:137216] = m_sp[0::2]
    out[:, 137216:139264] = m_sp[1::2]
    return out.tobytes()


def quant_f32_to_flexada_w4(w_f32):
    """Affine W4 G128 quantization (q in [0..15], row_lsb_first) for BF16 in_proj_z."""
    N, K = w_f32.shape
    wg = w_f32.reshape(N, K // 128, 128)
    mn = np.min(wg, axis=-1)
    mx = np.max(wg, axis=-1)
    sc = np.maximum((mx - mn) / 15.0, 1e-8).astype(np.float32)
    q = (
        np.clip(np.rint((wg - mn[:, :, None]) / sc[:, :, None]), 0, 15)
        .astype(np.uint8)
        .reshape(N, K)
    )
    pk = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)
    return pk, sc, mn.astype(np.float32)


def compute_layer_toc_v3(l, is_gdn):
    """Deterministic 64B-aligned byte offsets for t00574080_v66 layer bank l (AW4_B128 + hc_q8)."""
    pos = 256 * EXP_STRIDE

    def alloc(sz):
        nonlocal pos
        pos = (pos + 63) & ~63
        off = pos
        pos += sz
        return off

    if is_gdn:
        o_ba = alloc(96 * AW4_CHUNK)
        o_bb = alloc(32 * AW4_CHUNK)
    else:
        o_ba = alloc(64 * AW4_CHUNK)
        o_bb = alloc(32 * AW4_CHUNK)
    o_shgu = alloc(8 * Q8_CHUNK)
    o_shd = alloc(4 * Q8_CHUNK)
    o_han = alloc(8192 * 4)
    o_had = alloc(8 * Q8_CHUNK + 4 * 8192 * 2)
    o_hau = alloc(8 * Q8_CHUNK)
    o_hfn = alloc(8192 * 4)
    o_hfd = alloc(8 * Q8_CHUNK + 4 * 8192 * 2)
    o_hfu = alloc(8 * Q8_CHUNK)
    o_shg = alloc(2048 * 4)
    o_rt = alloc(2 * Q8_CHUNK)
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
            alloc(4 * AW4_CHUNK),  # attn_k
            alloc(4 * AW4_CHUNK),  # attn_v
            alloc(256 * 4),  # attn_q_norm
            alloc(256 * 4),  # attn_k_norm
            0,
        ]
    ple_off = 0
    if l == 3:
        ple_off = alloc(64 * Q8_CHUNK + 16 * Q8_CHUNK + 3 * 8192 * 4 + 4 * 8192 * 4)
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


def load_in_proj_z_bf16(l, qwen_z_loc):
    """Load lossless [4096, 2048] FP32 in_proj_z from fetched bin or local Qwen4 safetensors."""
    fetched = os.path.join(IN_PROJ_Z_DIR, f"L{l:02d}_in_proj_z_bf16.bin")
    if os.path.isfile(fetched):
        raw = open(fetched, "rb").read()
    else:
        shard_path, byte_off, nbytes = qwen_z_loc
        fd = os.open(shard_path, os.O_RDONLY)
        try:
            raw = pread_safe(fd, nbytes, byte_off)
        finally:
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except Exception:
                pass
            os.close(fd)
    assert len(raw) == 4096 * 2048 * 2, f"Bad in_proj_z len L{l}: {len(raw)}"
    return (
        (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16)
        .view(np.float32)
        .reshape(4096, 2048)
    )


def pack_one_layer(args):
    l, is_gdn, shard_map, qwen_z_loc, hcq8_row = args
    t0 = time.time()
    exp_row, exp_ple_off, exp_size = compute_layer_toc_v3(l, is_gdn)
    out_path = os.path.join(OUT_DIR, f"ar_bank_{l:02d}.bin")
    if os.path.isfile(out_path) and os.path.getsize(out_path) == exp_size:
        return l, exp_row, exp_ple_off, exp_size, 0.0, True

    tmp_path = f"/tmp/t57_bank_{l:02d}.bin"
    hcq8_bank = os.path.join(SRC_HCQ8, f"ar_bank_{l:02d}.bin")
    bfd = os.open(hcq8_bank, os.O_RDONLY)
    try:
        with open(tmp_path, "wb") as fb:
            cur_pos = 0

            def write_aligned(blob):
                nonlocal cur_pos
                pad = (64 - (cur_pos & 63)) & 63
                if pad:
                    fb.write(b"\x00" * pad)
                    cur_pos += pad
                off = cur_pos
                fb.write(blob)
                cur_pos += len(blob)
                return off

            # 1) 256 Routed Experts (W3 G128 -> AW4_B128, bit-exact)
            for e in range(256):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    sid = shard_map[f"exp.{e}.{proj}"]
                    pk, sc, mn = read_flexada_shard(
                        os.path.join(SRC_T57, "shards", f"{sid}.safetensors")
                    )
                    blob = pack_aw4_b128(pk, sc, mn, bits=3)
                    fb.write(blob)
                    cur_pos += len(blob)
            assert cur_pos == 256 * EXP_STRIDE

            # 2) Attention (W4 G128 -> AW4_B128, bit-exact)
            if is_gdn:
                pk_qkv, sc_qkv, mn_qkv = read_flexada_shard(
                    os.path.join(
                        SRC_T57, "shards", f"{shard_map['gdn.qkv']}.safetensors"
                    )
                )
                # Permute V rows [4096:8192] by PERM_T2I (32 heads x 128 rows)
                pk_v = (
                    pk_qkv[4096:8192]
                    .reshape(32, 128, 1024)[PERM_T2I]
                    .reshape(4096, 1024)
                )
                sc_v = (
                    sc_qkv[4096:8192].reshape(32, 128, 16)[PERM_T2I].reshape(4096, 16)
                )
                mn_v = (
                    mn_qkv[4096:8192].reshape(32, 128, 16)[PERM_T2I].reshape(4096, 16)
                )
                pk_qkv2 = np.concatenate([pk_qkv[:4096], pk_v], axis=0)
                sc_qkv2 = np.concatenate([sc_qkv[:4096], sc_v], axis=0)
                mn_qkv2 = np.concatenate([mn_qkv[:4096], mn_v], axis=0)

                z_f32 = load_in_proj_z_bf16(l, qwen_z_loc)
                z_f32 = z_f32.reshape(32, 128, 2048)[PERM_T2I].reshape(4096, 2048)
                pk_z, sc_z, mn_z = quant_f32_to_flexada_w4(z_f32)

                o_ba = write_aligned(
                    pack_aw4_b128(pk_qkv2, sc_qkv2, mn_qkv2, bits=4)
                    + pack_aw4_b128(pk_z, sc_z, mn_z, bits=4)
                )

                pk_o, sc_o, mn_o = read_flexada_shard(
                    os.path.join(
                        SRC_T57, "shards", f"{shard_map['gdn.out']}.safetensors"
                    )
                )
                # Permute out_proj K-axis (4096 = 32 heads x 128 cols = 32 g128 groups!)
                pk_o2 = pk_o.reshape(2048, 32, 64)[:, PERM_T2I, :].reshape(2048, 2048)
                sc_o2 = sc_o.reshape(2048, 32)[:, PERM_T2I]
                mn_o2 = mn_o.reshape(2048, 32)[:, PERM_T2I]
                o_bb = write_aligned(pack_aw4_b128(pk_o2, sc_o2, mn_o2, bits=4))
            else:
                pk_q, sc_q, mn_q = read_flexada_shard(
                    os.path.join(SRC_T57, "shards", f"{shard_map['qsa.q']}.safetensors")
                )
                pk_o, sc_o, mn_o = read_flexada_shard(
                    os.path.join(SRC_T57, "shards", f"{shard_map['qsa.o']}.safetensors")
                )
                o_ba = write_aligned(pack_aw4_b128(pk_q, sc_q, mn_q, bits=4))
                o_bb = write_aligned(pack_aw4_b128(pk_o, sc_o, mn_o, bits=4))

            assert o_ba == exp_row[1] and o_bb == exp_row[2], f"L{l} attn off mismatch"

            # 3) Splice bit-exact Q8 non-experts (shared_expert, HC Q8, shg, router) from verified hc_q8/
            if is_gdn:
                # Copy [hcq8 o_shgu .. hcq8 end) in one exact slice!
                tail_len = hcq8_row[18] - hcq8_row[3]
                tail_blob = pread_safe(bfd, tail_len, hcq8_row[3])
                o_shgu = write_aligned(tail_blob)
                assert o_shgu == exp_row[3]
            else:
                # Copy [hcq8 o_shgu .. hcq8 extra[0]) (shgu, shd, han, had, hau, hfn, hfd, hfu, shg, rt)
                mid_len = hcq8_row[13] - hcq8_row[3]
                mid_blob = pread_safe(bfd, mid_len, hcq8_row[3])
                o_shgu = write_aligned(mid_blob)
                assert o_shgu == exp_row[3]

                # Write t00574080 W4 G128 k_proj & v_proj -> AW4_B128
                pk_k, sc_k, mn_k = read_flexada_shard(
                    os.path.join(SRC_T57, "shards", f"{shard_map['qsa.k']}.safetensors")
                )
                pk_v, sc_v, mn_v = read_flexada_shard(
                    os.path.join(SRC_T57, "shards", f"{shard_map['qsa.v']}.safetensors")
                )
                o_k = write_aligned(pack_aw4_b128(pk_k, sc_k, mn_k, bits=4))
                o_v = write_aligned(pack_aw4_b128(pk_v, sc_v, mn_v, bits=4))
                assert o_k == exp_row[13] and o_v == exp_row[14]

                # Copy [hcq8 extra[2] .. hcq8 end) (q_norm, k_norm, and PLE in bank 3!)
                tail_len = hcq8_row[18] - hcq8_row[15]
                tail_blob = pread_safe(bfd, tail_len, hcq8_row[15])
                o_qn = write_aligned(tail_blob)
                assert o_qn == exp_row[15]

            # Final 64B pad to exact exp_size
            pad_end = exp_size - cur_pos
            assert 0 <= pad_end < 64, (
                f"L{l} pad_end={pad_end} cur={cur_pos} exp={exp_size}"
            )
            if pad_end:
                fb.write(b"\x00" * pad_end)
                cur_pos += pad_end
            assert cur_pos == exp_size
    finally:
        try:
            os.posix_fadvise(bfd, 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass
        os.close(bfd)

    copy_9p_safe(tmp_path, out_path)
    os.remove(tmp_path)
    return l, exp_row, exp_ple_off, exp_size, time.time() - t0, False


def main():
    t_all = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(
        f"=== Packing t00574080 Base (v66 AW4_B128 + hc_q8 + Unified SymW4 lm_head) -> {OUT_DIR} ===",
        flush=True,
    )

    # 1) Parse t00574080 plan.jsonl (all 30,820 GPTQ shards)
    layer_maps = [{} for _ in range(40)]
    gptq_cnt = 0
    with open(os.path.join(SRC_T57, "plan.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if r.get("op") != "gptq":
                continue
            gptq_cnt += 1
            k = r["key"]
            sid = r["id"]
            if ".mlp.experts." in k:
                # model.layers.{l}.mlp.experts.{e}.{proj}.weight
                parts = k.split(".")
                li = parts.index("layers")
                l = int(parts[li + 1])
                ei = parts.index("experts")
                e = int(parts[ei + 1])
                proj = parts[ei + 2]
                layer_maps[l][f"exp.{e}.{proj}"] = sid
            elif ".linear_attn.in_proj_qkv." in k:
                l = int(k.split(".layers.")[1].split(".")[0])
                layer_maps[l]["gdn.qkv"] = sid
            elif ".linear_attn.out_proj." in k:
                l = int(k.split(".layers.")[1].split(".")[0])
                layer_maps[l]["gdn.out"] = sid
            elif ".self_attn.q_proj." in k:
                l = int(k.split(".layers.")[1].split(".")[0])
                layer_maps[l]["qsa.q"] = sid
            elif ".self_attn.k_proj." in k:
                l = int(k.split(".layers.")[1].split(".")[0])
                layer_maps[l]["qsa.k"] = sid
            elif ".self_attn.v_proj." in k:
                l = int(k.split(".layers.")[1].split(".")[0])
                layer_maps[l]["qsa.v"] = sid
            elif ".self_attn.o_proj." in k:
                l = int(k.split(".layers.")[1].split(".")[0])
                layer_maps[l]["qsa.o"] = sid
            else:
                raise ValueError(f"Unmapped GPTQ key: {k}")
    assert gptq_cnt == 30820, f"Expected 30820 GPTQ shards, got {gptq_cnt}"
    for l in range(40):
        is_gdn = l % 4 != 3
        exp_n = 768 + (2 if is_gdn else 4)
        assert len(layer_maps[l]) == exp_n, (
            f"L{l} mapped {len(layer_maps[l])} != {exp_n}"
        )
    print(f"Mapped all {gptq_cnt} GPTQ shards across 40 layers OK!", flush=True)

    # 2) Locate local Qwen4 BF16 in_proj_z offsets for the 19 layers in SRC_QWEN
    qwen_idx = json.load(open(os.path.join(SRC_QWEN, "model.safetensors.index.json")))[
        "weight_map"
    ]
    st_hdr_cache = {}
    qwen_z_locs = [None] * 40
    for l in range(40):
        if l % 4 == 3:
            continue
        if os.path.isfile(os.path.join(IN_PROJ_Z_DIR, f"L{l:02d}_in_proj_z_bf16.bin")):
            continue
        k = f"model.language_model.layers.{l}.linear_attn.in_proj_z.weight"
        sh = qwen_idx[k]
        p = os.path.join(SRC_QWEN, sh)
        assert os.path.isfile(p), f"Missing local BF16 shard {p} for L{l} in_proj_z!"
        if sh not in st_hdr_cache:
            with open(p, "rb") as f:
                hl = struct.unpack("<Q", f.read(8))[0]
                st_hdr_cache[sh] = (8 + hl, json.loads(f.read(hl)))
        bo, hdr = st_hdr_cache[sh]
        v = hdr[k]
        assert v["dtype"] == "BF16" and v["shape"] == [4096, 2048]
        s0, s1 = v["data_offsets"]
        qwen_z_locs[l] = (p, bo + s0, s1 - s0)
    print(
        "Verified 30/30 lossless BF16 in_proj_z sources (19 local Qwen4 + 11 fetched) OK!",
        flush=True,
    )

    # 3) Load verified hc_q8/ar_toc.bin for exact splice offsets
    with open(os.path.join(SRC_HCQ8, "ar_toc.bin"), "rb") as ft:
        hc_hdr = struct.unpack("<8I", ft.read(32))
        assert hc_hdr[0] == 0x34365241 and hc_hdr[1] == 2 and hc_hdr[2] == 40
        hc_toc = [struct.unpack("<19Q", ft.read(152)) for _ in range(40)]
        hc_out_hc = struct.unpack("<4Q", ft.read(32))

    # 4) Pack ar_bank_40.bin = Unified SymW4_B128 lm_head (250.08 MiB) + output_hc Q8_278K (4.28 MiB)
    b40_path = os.path.join(OUT_DIR, "ar_bank_40.bin")
    lm_w4_path = os.path.join(SRC_AR, "ar_draft_lm_symw4.bin")
    lm_sz = os.path.getsize(lm_w4_path)
    assert lm_sz == 970 * 2 * SYMW4_CH  # 262,225,920 B
    hc40_path = os.path.join(SRC_HCQ8, "ar_bank_40.bin")
    oh_norm_off_src, oh_down_off_src, oh_up_off_src, hc40_sz = hc_out_hc
    oh_tail_len = hc40_sz - oh_norm_off_src

    out_hc_norm = (lm_sz + 63) & ~63
    out_hc_down = out_hc_norm + (oh_down_off_src - oh_norm_off_src)
    out_hc_up = out_hc_norm + (oh_up_off_src - oh_norm_off_src)
    b40_total = (out_hc_norm + oh_tail_len + 63) & ~63
    out_hc_tuple = (out_hc_norm, out_hc_down, out_hc_up, b40_total)

    if not (os.path.isfile(b40_path) and os.path.getsize(b40_path) == b40_total):
        tmp40 = "/tmp/t57_bank_40.bin"
        with open(tmp40, "wb") as fb40:
            with open(lm_w4_path, "rb") as flm:
                while True:
                    b = flm.read(1048576)
                    if not b:
                        break
                    fb40.write(b)
            pad = out_hc_norm - lm_sz
            if pad:
                fb40.write(b"\x00" * pad)
            fd40 = os.open(hc40_path, os.O_RDONLY)
            try:
                fb40.write(pread_safe(fd40, oh_tail_len, oh_norm_off_src))
            finally:
                os.close(fd40)
            pad2 = b40_total - (out_hc_norm + oh_tail_len)
            if pad2:
                fb40.write(b"\x00" * pad2)
        copy_9p_safe(tmp40, b40_path)
        os.remove(tmp40)
    print(
        f"Bank 40 OK: {b40_total:,} B ({b40_total / 1048576:.2f} MiB) | Unified SymW4 lm_head + Q8 output_hc",
        flush=True,
    )

    # 5) Parallel pack all 40 layers (4 workers to stay safe on 6.7 GiB RAM + 9P)
    tasks = [
        (l, (l % 4 != 3), layer_maps[l], qwen_z_locs[l], hc_toc[l]) for l in range(40)
    ]
    results = [None] * 40
    with mp.Pool(processes=4) as pool:
        for res in pool.imap_unordered(pack_one_layer, tasks):
            l, row, ple_off, sz, dt, skipped = res
            results[l] = (row, ple_off, sz)
            tag = "CACHED" if skipped else f"{dt:.1f}s"
            print(
                f"  Bank {l:02d}/39 ({'GDN' if l % 4 != 3 else 'QSA'}): {sz:,} B ({sz / 1048576:.2f} MiB) [{tag}]",
                flush=True,
            )

    # 6) Write ar_toc.bin (version = 3!) and t57_manifest.json
    ple_off_b3 = results[3][1]
    toc_path = os.path.join(OUT_DIR, "ar_toc.bin")
    with open(toc_path, "wb") as ft:
        ft.write(
            struct.pack(
                "<8I",
                0x34365241,
                3,
                40,
                EXP_STRIDE,
                EXP_UP_OFF,
                EXP_DN_OFF,
                3,
                ple_off_b3,
            )
        )
        for l in range(40):
            ft.write(struct.pack("<19Q", *results[l][0]))
        ft.write(struct.pack("<4Q", *out_hc_tuple))

    total_ion = sum(results[l][2] for l in range(40)) + b40_total
    manifest = {
        "format": "t00574080_v66_aw4_b128",
        "toc_version": 3,
        "formats": {
            "routed_experts": "AW4_B128 (fmt=9, 139264 B/ch, bit-exact from W3 G128 q-4)",
            "attention_gdn_qsa": "AW4_B128 (fmt=9, 139264 B/ch, bit-exact from W4 G128 q-8; in_proj_z BF16->AW4_B128)",
            "hc": "Q8_278K (hcFmt=8, ohFmt=8)",
            "shared_expert": "Q8_278K (shFmt=0)",
            "router": "Q8_278K (rFmt=0)",
            "ple": "Q8_278K (bank=3)",
            "lm_head": "Unified Target+Draft SymW4_B128 (lmFmt=7, 135168 B/ch, bank=40 off=0)",
        },
        "exp_stride": EXP_STRIDE,
        "exp_up_off": EXP_UP_OFF,
        "exp_dn_off": EXP_DN_OFF,
        "ple_bank": 3,
        "ple_off": ple_off_b3,
        "out_hc": list(out_hc_tuple),
        "bank_sizes": [results[l][2] for l in range(40)] + [b40_total],
        "total_ion_bytes": total_ion,
        "total_ion_gib": round(total_ion / (1024**3), 4),
        "pack_seconds": round(time.time() - t_all, 1),
    }
    with open(os.path.join(OUT_DIR, "t57_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(
        f"\nPACK_T00574080_V66_DONE in {time.time() - t_all:.1f}s! Total 41-bank ION = {total_ion:,} B ({total_ion / (1024**3):.4f} GiB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
