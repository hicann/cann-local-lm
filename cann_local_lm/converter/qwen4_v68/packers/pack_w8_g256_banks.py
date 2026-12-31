#!/usr/bin/env python3
"""Fast Parallel Canonical W8_G256 (fmt == 10u, 132,096 B/chunk, sDiv512, scale*512) Repacker.
Matches scratch/v64/w8_g256_spec.md byte-for-byte!

Modes:
  --mode autoround (default):
      Src: /mnt/e/models/kirin_builds/autoround_w4a16_v64/hc_q8/ (SymW4_B128 attn/experts)
      Dst: /mnt/e/models/kirin_builds/autoround_w4a16_v64/w8_g256/ (ar_toc.bin version=4)
  --mode t00574080:
      Src: /mnt/e/models/kirin_builds/t00574080_v66/ (AW4_B128 attn/experts)
      Dst: --out-dir (default ./kirin_builds/t00574080_v66_w8_g256/, ar_toc.bin version=5)

Packs ar_toc.bin + ar_bank_40.bin + ar_bank_00..03.bin FIRST (~25s) so 4L silicon gates
can start immediately while layers 04..39 finish in parallel!
"""

import argparse
import json
import multiprocessing as mp
import os
import struct
import time

try:
    import numpy as np
except ImportError:
    np = None

W8_CH = 132096
Q8_CH = 278528
SYMW4_CH = 135168
AW4_CH = 139264
SRC_BF16 = "/mnt/e/models/AutoRound/Qwen4-35B-A3B-W4A16-AutoRound"
SRC_LM4 = "/mnt/e/models/kirin_builds/autoround_w4a16_v64/ar_draft_lm_symw4.bin"


def pread_safe(fd, nbytes, off):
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
            raise
        if not chunk:
            raise EOFError(f"Short pread at {off + pos}")
        mv[pos : pos + len(chunk)] = chunk
        pos += len(chunk)
    return bytes(out)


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


def copy_fd_slice_to_file(src_fd, src_off, nbytes, dst_fp):
    rem = nbytes
    off = src_off
    while rem > 0:
        want = min(1048576, rem)
        dst_fp.write(pread_safe(src_fd, want, off))
        off += want
        rem -= want


def pack_w8_g256_general(w_f32):
    """Canonical W8_G256 (132,096 B/span) for K % 512 == 0, N % 256 == 0.
    sDiv512 FixPipe -> FP16 scale = s * 512.0.
    """
    N, K = w_f32.shape
    assert N % 256 == 0 and K % 512 == 0, f"Bad W8_G256 shape ({N}, {K})"
    nt, ks = N // 256, K // 512
    tot_sp = nt * ks

    wg = w_f32.reshape(N, K // 256, 256)
    amax = np.max(np.abs(wg), axis=-1)
    sc = np.maximum(amax / 127.0, 1e-8)
    sc512 = sc * 512.0
    max_sc512 = float(np.max(np.abs(sc512)))
    if max_sc512 > 65504.0 or not np.isfinite(max_sc512):
        raise ValueError(f"W8_G256 scale*512 overflow/NaN: max={max_sc512}")
    s_f16 = np.ascontiguousarray(sc512.astype(np.float16))
    sc_eff = s_f16.astype(np.float32) / 512.0
    q_i8 = (
        np.clip(np.rint(wg / sc_eff[:, :, None]), -127, 127)
        .astype(np.int8)
        .reshape(N, K)
    )

    # FRACTAL_ZN: [nt, n1=16, n0=16, ks, g2=2, k1=8, k0=32] -> [tot_sp, g2=2, k1=8, n1=16, n0=16, k0=32]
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


def pack_w8_g256_k256(w_f32):
    """Canonical W8_G256 K==256 special case (hc_up [8192, 256]):
    1 chunk (132,096 B) = 2 consecutive N=256 tiles (64K+64K int8 + 512B+512B FP16 scale*512).
    """
    N, K = w_f32.shape
    assert N % 512 == 0 and K == 256, f"Bad W8_G256_K256 shape ({N}, {K})"
    n_ch = N // 512

    amax = np.max(np.abs(w_f32), axis=-1)
    sc = np.maximum(amax / 127.0, 1e-8)
    sc512 = sc * 512.0
    max_sc512 = float(np.max(np.abs(sc512)))
    if max_sc512 > 65504.0 or not np.isfinite(max_sc512):
        raise ValueError(f"W8_G256_K256 scale*512 overflow/NaN: max={max_sc512}")
    s_f16 = np.ascontiguousarray(sc512.astype(np.float16))
    sc_eff = s_f16.astype(np.float32) / 512.0
    q_i8 = np.clip(np.rint(w_f32 / sc_eff[:, None]), -127, 127).astype(np.int8)

    # [n_ch, t2=2, n1=16, n0=16, k1=8, k0=32] -> [n_ch, t2=2, k1=8, n1=16, n0=16, k0=32]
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


def compute_layer_toc_w8g256(l, is_gdn, exp_stride, w4_ch):
    """Exact 64B-aligned byte offsets for layer bank l with W8_G256 (fmt == 10u) sensitive modules."""
    pos = 256 * exp_stride

    def alloc(sz):
        nonlocal pos
        pos = (pos + 63) & ~63
        off = pos
        pos += sz
        return off

    if is_gdn:
        o_ba = alloc(96 * w4_ch)
        o_bb = alloc(32 * w4_ch)
    else:
        o_ba = alloc(64 * w4_ch)
        o_bb = alloc(32 * w4_ch)

    o_shgu = alloc(16 * W8_CH)  # sh_gate (8) + sh_up (8)
    o_shd = alloc(8 * W8_CH)  # sh_down (8)
    o_han = alloc(8192 * 4)  # attn hc_norm F32
    o_had = alloc(16 * W8_CH + 4 * 8192 * 2)  # attn hc_down (16) + gInj F16
    o_hau = alloc(16 * W8_CH)  # attn hc_up K=256 (16)
    o_hfn = alloc(8192 * 4)  # ffn hc_norm F32
    o_hfd = alloc(16 * W8_CH + 4 * 8192 * 2)  # ffn hc_down (16) + gInj F16
    o_hfu = alloc(16 * W8_CH)  # ffn hc_up K=256 (16)
    o_shg = alloc(2048 * 4)  # shared_expert_gate F32
    o_rt = alloc(4 * W8_CH)  # router (4)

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
            alloc(4 * w4_ch),  # attn_k
            alloc(4 * w4_ch),  # attn_v
            alloc(256 * 4),  # attn_q_norm
            alloc(256 * 4),  # attn_k_norm
            0,
        ]

    ple_off = 0
    if l == 3:
        ple_off = alloc(128 * W8_CH + 32 * W8_CH + 3 * 8192 * 4 + 4 * 8192 * 4)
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


def read_st_f32_from_loc(fds, loc):
    sh, off, nbytes, dt, shape = loc
    raw = pread_safe(fds[sh], nbytes, off)
    if dt == "BF16":
        return (
            (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16)
            .view(np.float32)
            .reshape(shape)
            .copy()
        )
    if dt == "F16":
        return np.frombuffer(raw, np.float16).astype(np.float32).reshape(shape).copy()
    if dt == "F32":
        return np.frombuffer(raw, np.float32).reshape(shape).copy()
    raise ValueError(dt)


def pack_one_layer(args):
    (
        l,
        is_gdn,
        src_bank_dir,
        dst_dir,
        src_row,
        src_ple_off,
        exp_stride,
        w4_ch,
        layer_locs,
        ple_locs,
        shard_paths,
    ) = args
    t0 = time.time()
    exp_row, exp_ple_off, exp_size = compute_layer_toc_w8g256(
        l, is_gdn, exp_stride, w4_ch
    )
    out_path = os.path.join(dst_dir, f"ar_bank_{l:02d}.bin")
    if os.path.isfile(out_path) and os.path.getsize(out_path) == exp_size:
        return l, exp_row, exp_ple_off, exp_size, 0.0, 0.0, True

    src_bank_path = os.path.join(src_bank_dir, f"ar_bank_{l:02d}.bin")
    bfd = os.open(src_bank_path, os.O_RDONLY)
    st_fds = {s: os.open(p, os.O_RDONLY) for s, p in shard_paths.items()}
    tmp_path = f"/tmp/w8g256_bank_{l:02d}_{os.getpid()}.bin"
    max_sc512 = 0.0
    p = f"model.language_model.layers.{l}"

    def load(name, locs=layer_locs):
        return read_st_f32_from_loc(st_fds, locs[name])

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

            # 1) ZERO-COPY splice [0 .. src_row[3]) = 256 routed experts + attn o_ba + attn o_bb!
            assert src_row[3] == exp_row[3], (
                f"L{l} prefix mismatch {src_row[3]} vs {exp_row[3]}"
            )
            copy_fd_slice_to_file(bfd, 0, src_row[3], fb)
            cur_pos = src_row[3]

            # 2) Pack Shared Expert (gate + up + down) direct from lossless BF16 -> W8_G256
            b_shg, m1 = pack_w8_g256_general(
                load(f"{p}.mlp.shared_expert.gate_proj.weight")
            )
            b_shu, m2 = pack_w8_g256_general(
                load(f"{p}.mlp.shared_expert.up_proj.weight")
            )
            b_shd, m3 = pack_w8_g256_general(
                load(f"{p}.mlp.shared_expert.down_proj.weight")
            )
            max_sc512 = max(max_sc512, m1, m2, m3)
            o_shgu = write_aligned(b_shg + b_shu)
            o_shd = write_aligned(b_shd)
            assert o_shgu == exp_row[3] and o_shd == exp_row[4]

            # 3) Pack HC Attn (norm spliced + down W8_G256 + gInj F16 + up W8_G256_K256)
            han_blob = pread_safe(bfd, 8192 * 4, src_row[5])
            o_han = write_aligned(han_blob)
            b_had, m4 = pack_w8_g256_general(
                load(f"{p}.attn_hyper_connection.input_mix_weight_down.weight")
            )
            inj_a = (
                load(f"{p}.attn_hyper_connection.block_inject_weight.weight")
                .astype(np.float16)
                .tobytes()
            )
            b_hau, m5 = pack_w8_g256_k256(
                load(f"{p}.attn_hyper_connection.input_mix_weight_up.weight")
            )
            max_sc512 = max(max_sc512, m4, m5)
            o_had = write_aligned(b_had + inj_a)
            o_hau = write_aligned(b_hau)
            assert o_han == exp_row[5] and o_had == exp_row[6] and o_hau == exp_row[7]

            # 4) Pack HC FFN (norm spliced + down W8_G256 + gInj F16 + up W8_G256_K256)
            hfn_blob = pread_safe(bfd, 8192 * 4, src_row[8])
            o_hfn = write_aligned(hfn_blob)
            b_hfd, m6 = pack_w8_g256_general(
                load(f"{p}.mlp_hyper_connection.input_mix_weight_down.weight")
            )
            inj_f = (
                load(f"{p}.mlp_hyper_connection.block_inject_weight.weight")
                .astype(np.float16)
                .tobytes()
            )
            b_hfu, m7 = pack_w8_g256_k256(
                load(f"{p}.mlp_hyper_connection.input_mix_weight_up.weight")
            )
            max_sc512 = max(max_sc512, m6, m7)
            o_hfd = write_aligned(b_hfd + inj_f)
            o_hfu = write_aligned(b_hfu)
            assert o_hfn == exp_row[8] and o_hfd == exp_row[9] and o_hfu == exp_row[10]

            # 5) sh_gate_w (spliced) + Router (W8_G256 direct from BF16)
            shg_blob = pread_safe(bfd, 2048 * 4, src_row[11])
            o_shg = write_aligned(shg_blob)
            b_rt, m8 = pack_w8_g256_general(load(f"{p}.mlp.gate.weight"))
            max_sc512 = max(max_sc512, m8)
            o_rt = write_aligned(b_rt)
            assert o_shg == exp_row[11] and o_rt == exp_row[12]

            # 6) Splice extra[0..4] (GDN norms/conv/ba OR QSA k/v/q_norm/k_norm) bit-exact!
            if is_gdn:
                tail_len = src_row[18] - src_row[13]
                tail_blob = pread_safe(bfd, tail_len, src_row[13])
                o_e0 = write_aligned(tail_blob)
                assert o_e0 == exp_row[13]
            else:
                # For l==3, stop before src_ple_off; for other QSA layers, take to src_row[18]
                src_qsa_end = src_ple_off if l == 3 else src_row[18]
                # Exact end of k_norm is src_row[16] + 1024
                qsa_len = (src_row[16] + 256 * 4) - src_row[13]
                qsa_blob = pread_safe(bfd, qsa_len, src_row[13])
                o_e0 = write_aligned(qsa_blob)
                assert o_e0 == exp_row[13]

                # 7) PLE in bank 3: PLE_K (128 ch) + PLE_V (32 ch) W8_G256 + norms/conv1d spliced!
                if l == 3:
                    b_pk, m9 = pack_w8_g256_general(
                        load(
                            "model.language_model.layers.1.ple.key_proj.weight",
                            ple_locs,
                        )
                    )
                    b_pv, m10 = pack_w8_g256_general(
                        load(
                            "model.language_model.layers.1.ple.value_proj.weight",
                            ple_locs,
                        )
                    )
                    max_sc512 = max(max_sc512, m9, m10)
                    # Norms/conv1d start at src_ple_off + 80 * Q8_CH (229,376 B)
                    ple_norms_blob = pread_safe(
                        bfd, 3 * 8192 * 4 + 4 * 8192 * 4, src_ple_off + 80 * Q8_CH
                    )
                    o_ple = write_aligned(b_pk + b_pv + ple_norms_blob)
                    assert o_ple == exp_ple_off, (
                        f"L3 ple_off mismatch {o_ple} vs {exp_ple_off}"
                    )

            pad_end = exp_size - cur_pos
            assert 0 <= pad_end < 64, (
                f"L{l} pad_end={pad_end} cur={cur_pos} exp={exp_size}"
            )
            if pad_end:
                fb.write(b"\x00" * pad_end)
                cur_pos += pad_end
            assert cur_pos == exp_size
    finally:
        for fd in [bfd] + list(st_fds.values()):
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except Exception:
                pass
            os.close(fd)

    if dst_dir.startswith("/mnt/"):
        copy_9p_safe(tmp_path, out_path)
        os.remove(tmp_path)
    else:
        os.replace(tmp_path, out_path)
    return l, exp_row, exp_ple_off, exp_size, max_sc512, time.time() - t0, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["autoround", "t00574080"], default="autoround")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t_all = time.time()
    if args.mode == "autoround":
        src_dir = "/mnt/e/models/kirin_builds/autoround_w4a16_v64/hc_q8"
        dst_dir = (
            args.out_dir or "/mnt/e/models/kirin_builds/autoround_w4a16_v64/w8_g256"
        )
        toc_ver = 4
        w4_ch = SYMW4_CH
    else:
        src_dir = "/mnt/e/models/kirin_builds/t00574080_v66"
        dst_dir = args.out_dir or os.path.join(
            os.environ.get("KIRIN_BUILDS_DIR", "./kirin_builds"),
            "t00574080_v66_w8_g256",
        )
        toc_ver = 5
        w4_ch = AW4_CH

    os.makedirs(dst_dir, exist_ok=True)
    print(
        f"=== Packing Canonical W8_G256 (fmt=10, version={toc_ver}) mode={args.mode} -> {dst_dir} ===",
        flush=True,
    )

    # 1) Read source ar_toc.bin
    with open(os.path.join(src_dir, "ar_toc.bin"), "rb") as ft:
        src_hdr = struct.unpack("<8I", ft.read(32))
        assert src_hdr[0] == 0x34365241 and src_hdr[2] == 40
        exp_stride, exp_up_off, exp_dn_off, ple_bank, src_ple_off = (
            src_hdr[3],
            src_hdr[4],
            src_hdr[5],
            src_hdr[6],
            src_hdr[7],
        )
        src_toc = [struct.unpack("<19Q", ft.read(152)) for _ in range(40)]
        src_out_hc = struct.unpack("<4Q", ft.read(32))
    assert exp_stride == 12 * w4_ch

    # 2) Index AutoRound lossless BF16 safetensors headers (100% bit-identical to Qwen4-35B-A3B BF16!)
    wm = json.load(open(os.path.join(SRC_BF16, "model.safetensors.index.json")))[
        "weight_map"
    ]
    st_hdrs = {}
    shard_paths = {}

    def loc_of(name):
        sh = wm[name]
        if sh not in st_hdrs:
            p = os.path.join(SRC_BF16, sh)
            shard_paths[sh] = p
            with open(p, "rb") as f:
                hl = struct.unpack("<Q", f.read(8))[0]
                st_hdrs[sh] = (8 + hl, json.loads(f.read(hl)))
        bo, h = st_hdrs[sh]
        v = h[name]
        s0, s1 = v["data_offsets"]
        return (sh, bo + s0, s1 - s0, v["dtype"], v["shape"])

    layer_locs = []
    for l in range(40):
        p = f"model.language_model.layers.{l}"
        keys = [
            f"{p}.mlp.shared_expert.gate_proj.weight",
            f"{p}.mlp.shared_expert.up_proj.weight",
            f"{p}.mlp.shared_expert.down_proj.weight",
            f"{p}.attn_hyper_connection.input_mix_weight_down.weight",
            f"{p}.attn_hyper_connection.block_inject_weight.weight",
            f"{p}.attn_hyper_connection.input_mix_weight_up.weight",
            f"{p}.mlp_hyper_connection.input_mix_weight_down.weight",
            f"{p}.mlp_hyper_connection.block_inject_weight.weight",
            f"{p}.mlp_hyper_connection.input_mix_weight_up.weight",
            f"{p}.mlp.gate.weight",
        ]
        layer_locs.append({k: loc_of(k) for k in keys})
    ple_locs = {
        "model.language_model.layers.1.ple.key_proj.weight": loc_of(
            "model.language_model.layers.1.ple.key_proj.weight"
        ),
        "model.language_model.layers.1.ple.value_proj.weight": loc_of(
            "model.language_model.layers.1.ple.value_proj.weight"
        ),
    }
    oh_locs = {
        "down": loc_of(
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"
        ),
        "up": loc_of(
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"
        ),
    }

    # 3) Precompute deterministic TOC & write ar_toc.bin IMMEDIATELY so 4L mini-bank works right away!
    det_rows = []
    det_ple_off = 0
    for l in range(40):
        r, po, sz = compute_layer_toc_w8g256(l, l % 4 != 3, exp_stride, w4_ch)
        det_rows.append(r)
        if l == 3:
            det_ple_off = po

    # Bank 40 = Unified SymW4_B128 lm_head (262,225,920 B) + output_hc norm (32,768 B) + W8_G256 down (16 ch) + W8_G256_K256 up (16 ch)
    lm_sz = os.path.getsize(SRC_LM4)
    assert lm_sz == 970 * 2 * SYMW4_CH  # 262,225,920 B
    oh_norm_off = lm_sz
    oh_down_off = oh_norm_off + 8192 * 4
    oh_up_off = oh_down_off + 16 * W8_CH
    b40_total = oh_up_off + 16 * W8_CH
    assert (oh_norm_off, oh_down_off, oh_up_off, b40_total) == (
        262225920,
        262258688,
        264372224,
        266485760,
    )
    out_hc_tuple = (oh_norm_off, oh_down_off, oh_up_off, b40_total)

    toc_path = os.path.join(dst_dir, "ar_toc.bin")
    with open(toc_path, "wb") as ft:
        ft.write(
            struct.pack(
                "<8I",
                0x34365241,
                toc_ver,
                40,
                exp_stride,
                exp_up_off,
                exp_dn_off,
                3,
                det_ple_off,
            )
        )
        for l in range(40):
            ft.write(struct.pack("<19Q", *det_rows[l]))
        ft.write(struct.pack("<4Q", *out_hc_tuple))

    # 4) Pack ar_bank_40.bin FIRST!
    b40_path = os.path.join(dst_dir, "ar_bank_40.bin")
    global_max_sc512 = 0.0
    if not (os.path.isfile(b40_path) and os.path.getsize(b40_path) == b40_total):
        st_fds = {s: os.open(p, os.O_RDONLY) for s, p in shard_paths.items()}
        src40_fd = os.open(os.path.join(src_dir, "ar_bank_40.bin"), os.O_RDONLY)
        tmp40 = f"/tmp/w8g256_bank_40_{os.getpid()}.bin"
        try:
            oh_norm_blob = pread_safe(src40_fd, 8192 * 4, src_out_hc[0])
            b_ohd, md = pack_w8_g256_general(
                read_st_f32_from_loc(st_fds, oh_locs["down"])
            )
            b_ohu, mu = pack_w8_g256_k256(read_st_f32_from_loc(st_fds, oh_locs["up"]))
            global_max_sc512 = max(global_max_sc512, md, mu)
            with open(tmp40, "wb") as f40:
                with open(SRC_LM4, "rb") as flm:
                    while True:
                        b = flm.read(1048576)
                        if not b:
                            break
                        f40.write(b)
                f40.write(oh_norm_blob)
                f40.write(b_ohd)
                f40.write(b_ohu)
            assert os.path.getsize(tmp40) == b40_total
        finally:
            os.close(src40_fd)
            for fd in st_fds.values():
                os.close(fd)
        if dst_dir.startswith("/mnt/"):
            copy_9p_safe(tmp40, b40_path)
            os.remove(tmp40)
        else:
            os.replace(tmp40, b40_path)
    print(
        f"Bank 40 OK: {b40_total:,} B ({b40_total / 1048576:.2f} MiB) | max_sc512={global_max_sc512:.3f}",
        flush=True,
    )

    # 5) Pack L00..L03 FIRST (4L mini-bank ready in ~20s for had-w24-0178 silicon gates!)
    def make_task(l):
        return (
            l,
            (l % 4 != 3),
            src_dir,
            dst_dir,
            src_toc[l],
            src_ple_off,
            exp_stride,
            w4_ch,
            layer_locs[l],
            ple_locs if l == 3 else None,
            shard_paths,
        )

    results = [None] * 40
    with mp.Pool(processes=args.workers) as pool:
        for res in pool.imap_unordered(
            pack_one_layer, [make_task(l) for l in range(4)]
        ):
            l, row, po, sz, msc, dt, skipped = res
            results[l] = (row, po, sz)
            global_max_sc512 = max(global_max_sc512, msc)
            tag = "CACHED" if skipped else f"{dt:.1f}s max_sc512={msc:.2f}"
            print(
                f"  [MINI4L] Bank {l:02d}/39: {sz:,} B ({sz / 1048576:.2f} MiB) [{tag}]",
                flush=True,
            )
        print(
            f">>> L00..L03 + Bank 40 + ar_toc.bin READY in {time.time() - t_all:.1f}s! <<<",
            flush=True,
        )

        # 6) Pack remaining L04..L39 in parallel!
        for res in pool.imap_unordered(
            pack_one_layer, [make_task(l) for l in range(4, 40)]
        ):
            l, row, po, sz, msc, dt, skipped = res
            results[l] = (row, po, sz)
            global_max_sc512 = max(global_max_sc512, msc)
            tag = "CACHED" if skipped else f"{dt:.1f}s max_sc512={msc:.2f}"
            print(
                f"  Bank {l:02d}/39: {sz:,} B ({sz / 1048576:.2f} MiB) [{tag}]",
                flush=True,
            )

    total_ion = sum(results[l][2] for l in range(40)) + b40_total
    src_total_ion = sum(src_toc[l][18] for l in range(40)) + src_out_hc[3]
    saved_bytes = src_total_ion - total_ion
    manifest = {
        "format": f"{args.mode}_w8_g256_v{toc_ver}",
        "toc_version": toc_ver,
        "w8_chunk_bytes": W8_CH,
        "max_scale_x512_across_all_40L": round(global_max_sc512, 4),
        "fp16_headroom_ok": bool(global_max_sc512 <= 65504.0),
        "formats": {
            "attn_and_experts": (
                "SymW4_B128 (fmt=7)" if args.mode == "autoround" else "AW4_B128 (fmt=9)"
            ),
            "hc_sh_rt_ple_outhc": "W8_G256 (fmt=10, 132096 B/ch, sDiv512, scale*512)",
            "lm_head": "Unified SymW4_B128 (fmt=7, 250.08 MiB, bank=40 off=0)",
        },
        "exp_stride": exp_stride,
        "ple_bank": 3,
        "ple_off": det_ple_off,
        "out_hc": list(out_hc_tuple),
        "bank_sizes": [results[l][2] for l in range(40)] + [b40_total],
        "total_ion_bytes": total_ion,
        "total_ion_gib": round(total_ion / (1024**3), 4),
        "saved_vs_src_mib": round(saved_bytes / (1024**2), 2),
        "pack_seconds": round(time.time() - t_all, 1),
    }
    with open(os.path.join(dst_dir, "w8_g256_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(
        f"\nPACK_W8_G256_DONE ({args.mode}) in {time.time() - t_all:.1f}s! Total ION = {total_ion:,} B ({total_ion / (1024**3):.4f} GiB, saved {saved_bytes / 1048576:.2f} MiB vs src) | max|scale*512|={global_max_sc512:.4f} (<=65504 OK!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
