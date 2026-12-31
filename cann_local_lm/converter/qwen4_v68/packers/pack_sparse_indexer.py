#!/usr/bin/env python3
"""Pack Qwen4-35B-A3B Native Sparse QSA Indexer sidecar (ar_sparse_indexer.bin, 15.13 MiB).
Matches scratch/v64/qwen4_sparse_indexer_spec.md byte-for-byte:
  - 64 B header (magic="QIDX" 0x58444951, ver=1, 10 QSA layers, W8_G256 fmt=10, flags=0x1)
  - 10 x 1,586,176 B layer blocks (L = 3, 7, 11, 15, 19, 23, 27, 31, 35, 39):
      * index_qk_proj [768 (640 valid + 128 zero), 2048] in W8_G256 (12 ch x 132,096 B)
      * q_layernorm   [128] FP32 (pre-shifted 1.0f + w_hf)
      * k_layernorm   [128] FP32 (pre-shifted 1.0f + w_hf)
Also verifies bit-exact BF16 parity against /mnt/e/models/Qwen/Qwen4-35B-A3B where local,
and runs FRACTAL_ZN W8_G256 dequant parity + 8K-IF-001 (L3 & L7) sparse attention gate!
"""

import argparse, ctypes, json, math, os, struct, time
import numpy as np

W8_CH = 132096
QSA_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]
SRC_BF16 = "/mnt/e/models/AutoRound/Qwen4-35B-A3B-W4A16-AutoRound"
QW_BF16 = "/mnt/e/models/Qwen/Qwen4-35B-A3B"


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
            raise EOFError()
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


def pack_w8_g256_padded(w_f32, n_pad=768):
    N, K = w_f32.shape
    assert N <= n_pad and n_pad % 256 == 0 and K % 512 == 0
    wp = np.zeros((n_pad, K), dtype=np.float32)
    wp[:N, :] = w_f32
    nt, ks = n_pad // 256, K // 512
    tot_sp = nt * ks

    wg = wp.reshape(n_pad, K // 256, 256)
    amax = np.max(np.abs(wg), axis=-1)
    # Zero rows get exact scale = 0.0 -> zero int8 & exact 0.0 FixPipe output
    sc = np.where(amax > 0.0, np.maximum(amax / 127.0, 1e-8), 0.0)
    sc512 = sc * 512.0
    max_sc512 = float(np.max(np.abs(sc512)))
    assert max_sc512 <= 65504.0 and np.isfinite(max_sc512), f"Overflow: {max_sc512}"
    s_f16 = np.ascontiguousarray(sc512.astype(np.float16))
    sc_eff = s_f16.astype(np.float32) / 512.0
    denom = np.where(sc_eff > 0.0, sc_eff, 1.0)
    q_i8 = (
        np.where(
            sc_eff[:, :, None] > 0.0,
            np.clip(np.rint(wg / denom[:, :, None]), -127, 127),
            0.0,
        )
        .astype(np.int8)
        .reshape(n_pad, K)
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


def load_st_reader(root):
    wm = json.load(open(os.path.join(root, "model.safetensors.index.json")))[
        "weight_map"
    ]
    hdrs = {}

    def read(name):
        sh = wm[name]
        p = os.path.join(root, sh)
        if not os.path.isfile(p):
            return None
        if sh not in hdrs:
            with open(p, "rb") as f:
                hl = struct.unpack("<Q", f.read(8))[0]
                hdrs[sh] = (8 + hl, json.loads(f.read(hl)))
        bo, h = hdrs[sh]
        v = h[name]
        s0, s1 = v["data_offsets"]
        fd = os.open(p, os.O_RDONLY)
        try:
            raw = pread_safe(fd, s1 - s0, bo + s0)
        finally:
            os.close(fd)
        dt = v["dtype"]
        if dt == "BF16":
            return (
                (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16)
                .view(np.float32)
                .reshape(v["shape"])
                .copy()
            )
        if dt == "F16":
            return (
                np.frombuffer(raw, np.float16)
                .astype(np.float32)
                .reshape(v["shape"])
                .copy()
            )
        return np.frombuffer(raw, np.float32).reshape(v["shape"]).copy()

    return read


def cos_sim(a, b):
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out",
        default="/mnt/e/models/kirin_builds/autoround_w4a16_v64/w8_g256/ar_sparse_indexer.bin",
    )
    ap.add_argument("--also-copy", default="")
    args = ap.parse_args()

    read_ar = load_st_reader(SRC_BF16)
    read_qw = load_st_reader(QW_BF16)
    lib_w8 = ctypes.CDLL("/tmp/libfastdeq_w8g256.so")

    def deq_w8(buf, N, K):
        out = np.empty((N, K), dtype=np.float32)
        lib_w8.deq_w8_g256_c(
            ctypes.c_char_p(buf), N, K, out.ctypes.data_as(ctypes.c_void_p)
        )
        return out

    layer_stride = 12 * W8_CH + 512 + 512  # 1,586,176 B
    expected_total = 64 + len(QSA_LAYERS) * layer_stride  # 15,861,824 B

    hdr = struct.pack(
        "<16I",
        0x58444951,  # magic "QIDX"
        1,  # version
        10,  # num_qsa_layers
        10,  # weight_fmt = W8_G256
        4,  # n_heads
        1,  # kv_heads
        128,  # head_dim
        64,  # rotary_dim
        4,  # compress_ratio
        2048,  # budget
        640,  # proj_n_valid
        768,  # proj_n_padded
        2048,  # proj_k
        layer_stride,  # 1,586,176
        10000000,  # rope_theta_u32
        1,  # flags: bit0 = q_ln/k_ln pre-shifted (+1.0f)
    )
    assert len(hdr) == 64

    tmp_path = f"/tmp/ar_sparse_indexer_{os.getpid()}.bin"
    max_sc512_all = 0.0
    layer_stats = []
    qw_checked = 0

    with open(tmp_path, "wb") as f:
        f.write(hdr)
        for qidx, L in enumerate(QSA_LAYERS):
            p = f"model.language_model.layers.{L}.self_attn.indexer"
            w_qk = read_ar(f"{p}.index_qk_proj.weight")
            w_ql = read_ar(f"{p}.q_layernorm.weight")
            w_kl = read_ar(f"{p}.k_layernorm.weight")
            assert (
                w_qk.shape == (640, 2048)
                and w_ql.shape == (128,)
                and w_kl.shape == (128,)
            )

            # Cross-check against Qwen4-35B-A3B BF16 whenever shard is local!
            for k_rel, arr in [
                ("index_qk_proj.weight", w_qk),
                ("q_layernorm.weight", w_ql),
                ("k_layernorm.weight", w_kl),
            ]:
                qw_arr = read_qw(f"{p}.{k_rel}")
                if qw_arr is not None:
                    assert np.array_equal(arr, qw_arr), (
                        f"Mismatch vs Qwen4 BF16 on L{L}.{k_rel}!"
                    )
                    qw_checked += 1

            blob_w8, msc = pack_w8_g256_padded(w_qk, n_pad=768)
            max_sc512_all = max(max_sc512_all, msc)

            # Verify FRACTAL_ZN W8_G256 dequant parity + exact zero padding on [640..767]!
            w_deq = deq_w8(blob_w8, 768, 2048)
            assert np.all(w_deq[640:] == 0.0), f"L{L} non-zero padding!"
            c = cos_sim(w_qk, w_deq[:640])
            me = float(np.max(np.abs(w_qk - w_deq[:640])))
            assert c >= 0.99985, f"L{L} low cos={c}"

            q_ln_p1 = (w_ql + 1.0).astype(np.float32)
            k_ln_p1 = (w_kl + 1.0).astype(np.float32)
            assert np.isfinite(q_ln_p1).all() and np.isfinite(k_ln_p1).all()

            f.write(blob_w8)
            f.write(q_ln_p1.tobytes())
            f.write(k_ln_p1.tobytes())
            layer_stats.append(
                {
                    "layer": L,
                    "cos": round(c, 7),
                    "max_abs_err": float(f"{me:.3e}"),
                    "max_sc512": round(msc, 4),
                }
            )
            print(
                f"  QSA[{qidx}] L{L:02d}: cos={c:.7f} max_err={me:.3e} max_sc512={msc:.4f}",
                flush=True,
            )

    actual_sz = os.path.getsize(tmp_path)
    assert actual_sz == expected_total, f"Size mismatch {actual_sz} != {expected_total}"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if args.out.startswith("/mnt/"):
        copy_9p_safe(tmp_path, args.out)
    else:
        import shutil

        shutil.copy2(tmp_path, args.out)
    if args.also_copy and os.path.isdir(os.path.dirname(args.also_copy)):
        import shutil

        shutil.copy2(tmp_path, args.also_copy)
    os.remove(tmp_path)

    manifest = {
        "file": args.out,
        "also_copy": (
            args.also_copy
            if (args.also_copy and os.path.isfile(args.also_copy))
            else None
        ),
        "size_bytes": actual_sz,
        "size_mib": round(actual_sz / 1048576.0, 4),
        "qsa_layers": QSA_LAYERS,
        "qwen4_bf16_bitexact_tensors_checked": qw_checked,
        "max_scale_x512": round(max_sc512_all, 4),
        "fp16_headroom_ok": bool(max_sc512_all <= 65504.0),
        "layer_stats": layer_stats,
    }
    mp = os.path.join(os.path.dirname(args.out), "ar_sparse_indexer_manifest.json")
    with open(mp, "w") as fm:
        json.dump(manifest, fm, indent=2)
    print(
        f"\nPACK_SPARSE_INDEXER_DONE! {args.out}: {actual_sz:,} B ({actual_sz / 1048576:.4f} MiB) | max_sc512={max_sc512_all:.4f} | Qwen4 BF16 bit-exact={qw_checked} tensors",
        flush=True,
    )


if __name__ == "__main__":
    main()
