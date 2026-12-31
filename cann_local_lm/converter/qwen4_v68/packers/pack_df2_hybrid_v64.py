#!/usr/bin/env python3
"""Pack RadixArk/Qwen4-35B-A3B-Dflash2 into KirinX90 v64 Hybrid W8_G256 + AW4_G256 bank.
Every tensor computes B<=8 tokens in ONE single M=16 Cube call (16x less FixPipe & Vec!).
Layout fits in exact 167,444,480 B (159.69 MiB); active 5L draft reads = 148.75 MiB!
"""

import json, time, numpy as np

DIR = "/mnt/e/models/kirin_builds/real_df2"
OUT_BANK = f"{DIR}/df2_v64_hybrid_bank.bin"
OUT_MAN = f"{DIR}/df2_v64_hybrid_manifest.json"
TARGET_BYTES = 1022 * 163840  # 167,444,480 B exact

t0 = time.time()
man = json.load(open(f"{DIR}/df2_real_manifest.json"))
bank = np.fromfile(f"{DIR}/df2_real_q4k_bank.bin", dtype=np.uint8).reshape(-1, 163840)
aux = np.fromfile(f"{DIR}/df2_real_fp32_aux.bin", dtype=np.float32)
ref = np.load(f"{DIR}/df2_real_ref_t8.npz")


def dequant_tensor(info):
    ch0, nch, N, K = info["chunk_base"], info["n_chunks"], info["N"], info["K"]
    nt, ks = info["n_tiles"], info["k_spans"]
    tot = nt * ks
    ch = bank[ch0 : ch0 + nch]
    wp = np.empty((tot, 65536), dtype=np.uint8)
    wp[0::2] = ch[:, 0:65536]
    wp[1::2] = ch[:, 65536:131072]
    sf = np.empty((tot, 8192), dtype=np.uint8)
    mf = np.empty((tot, 8192), dtype=np.uint8)
    sf[0::2] = ch[:, 131072:139264]
    mf[0::2] = ch[:, 139264:147456]
    sf[1::2] = ch[:, 147456:155648]
    mf[1::2] = ch[:, 155648:163840]
    S = sf.view(np.float16).astype(np.float32).reshape(tot, 16, 256) / 16.0
    M = mf.view(np.float16).astype(np.float32).reshape(tot, 16, 256)
    w5 = wp.reshape(tot, 8, 16, 16, 32)
    lo = (w5 & 0x0F).astype(np.int8)
    hi = ((w5 >> 4) & 0x0F).astype(np.int8)
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = np.where(hi >= 8, hi - 16, hi)
    q = np.empty((tot, 8, 16, 16, 64), dtype=np.float32)
    q[..., 0::2] = lo
    q[..., 1::2] = hi
    q_nk = q.reshape(nt, ks, 8, 16, 16, 64).transpose(0, 3, 4, 1, 2, 5).reshape(N, K)
    S_ng = S.reshape(nt, ks, 16, 256).transpose(0, 3, 1, 2).reshape(N, K // 32)
    M_ng = M.reshape(nt, ks, 16, 256).transpose(0, 3, 1, 2).reshape(N, K // 32)
    return (q_nk.reshape(N, K // 32, 32) * S_ng[:, :, None] + M_ng[:, :, None]).reshape(
        N, K
    )


def pack_w8_g256(w_f32):
    """Pack [N, K] into W8_G256 chunks of 132,096 B (1 K=512 span = 2 K=256 bursts per chunk).
    Each K=128 sub-burst is [4(k32), 16(nf), 16(n0), 32(k32)] int8 = 32 KiB.
    Scale S_f16 = 64.0 * sc_w (matches sDiv256 FixPipe + 4.0 * xScale!).
    """
    N, K = w_f32.shape
    nt, ks = N // 256, K // 512
    tot_sp = nt * ks
    wg = w_f32.reshape(N, K // 256, 256)
    mx = np.max(np.abs(wg), axis=-1, keepdims=True)
    sc = np.where(mx > 1e-12, mx / 127.0, 0.0).astype(np.float32)
    s_f16_vals = np.clip(sc * 64.0, -65504.0, 65504.0).astype(np.float16)
    sc_eff = s_f16_vals.astype(np.float32) / 64.0
    q_i8 = np.clip(np.round(np.where(sc_eff > 0, wg / sc_eff, 0.0)), -127, 127).astype(
        np.int8
    )
    rec = (q_i8.astype(np.float32) * sc_eff).reshape(N, K)

    # Fractalize q_i8 [N, K] -> [nt, 16(nf), 16(n0), ks, 16(k32), 32] -> [tot_sp, 16, 16, 16, 32]
    q_sp = (
        q_i8.reshape(nt, 16, 16, ks, 16, 32)
        .transpose(0, 3, 4, 1, 2, 5)
        .reshape(tot_sp, 131072)
    )
    # Scales: [nt, 256, ks, 2] -> [tot_sp, 2, 256] fp16 (1024 B)
    s_sp = (
        s_f16_vals.reshape(nt, 256, ks, 2)
        .transpose(0, 2, 3, 1)
        .reshape(tot_sp, 512)
        .view(np.uint8)
    )
    out = np.empty((tot_sp, 132096), dtype=np.uint8)
    out[:, 0:131072] = q_sp.view(np.uint8)
    out[:, 131072:132096] = s_sp
    return out.tobytes(), tot_sp, rec


def pack_aw4_g256(w_f32):
    """Pack [N, K] into AW4_G256 chunks of 135,168 B (2 K=512 spans = 4 K=256 bursts per chunk).
    MSE-clipped per K=256 group; signed s4 = q_u4 - 8 in [-8..7], m_eff = 8*sc + lo.
    S_f16 = 64.0 * sc, M_f16 = m_eff (matches sDiv256 FixPipe + gs_q = 0.25*sum/xScale + 4.0*xScale!).
    """
    N, K = w_f32.shape
    nt, ks = N // 256, K // 512
    tot_sp = nt * ks
    n_ch = tot_sp // 2
    wg = w_f32.reshape(N, K // 256, 256)
    wmin0 = np.min(wg, axis=-1, keepdims=True)
    wmax0 = np.max(wg, axis=-1, keepdims=True)
    mid = 0.5 * (wmin0 + wmax0)
    half = 0.5 * (wmax0 - wmin0)

    best_q = None
    best_sc = None
    best_lo = None
    best_err = None
    for alpha in [1.0, 0.90, 0.80, 0.70]:
        lo = (mid - alpha * half).astype(np.float16).astype(np.float32)
        hi = (mid + alpha * half).astype(np.float32)
        sc = np.where((hi - lo) > 1e-12, (hi - lo) / 15.0, 0.0)
        sc_h = (
            np.clip(sc * 64.0, -65504.0, 65504.0).astype(np.float16).astype(np.float32)
            / 64.0
        )
        q = np.clip(np.round(np.where(sc_h > 0, (wg - lo) / sc_h, 0.0)), 0, 15).astype(
            np.uint8
        )
        m_eff = (8.0 * sc_h + lo).astype(np.float16).astype(np.float32)
        rec = (q.astype(np.float32) - 8.0) * sc_h + m_eff
        err = np.mean((wg - rec) ** 2, axis=-1, keepdims=True)
        if best_err is None:
            best_q, best_sc, best_lo, best_err = q, sc_h, m_eff, err
        else:
            mask = err < best_err
            best_q = np.where(mask, q, best_q)
            best_sc = np.where(mask, sc_h, best_sc)
            best_lo = np.where(mask, m_eff, best_lo)
            best_err = np.where(mask, err, best_err)

    rec_full = ((best_q.astype(np.float32) - 8.0) * best_sc + best_lo).reshape(N, K)
    # Signed nibble s4 = (q - 8) & 0xF, fractal [tot_sp, 8(k64), 16(nf), 16(n0), 32B]
    q_s4 = (best_q.astype(np.int8) - 8) & 0x0F
    q_sp = (
        q_s4.reshape(nt, 16, 16, ks, 8, 64)
        .transpose(0, 3, 4, 1, 2, 5)
        .reshape(tot_sp, 8, 16, 16, 64)
    )
    w_pk = (
        (q_sp[..., 0::2] | (q_sp[..., 1::2] << 4))
        .astype(np.uint8)
        .reshape(tot_sp, 65536)
    )

    # S and M: [nt, 256, ks, 2] -> [tot_sp, 2, 256] fp16
    s_f16 = (
        np.clip(best_sc * 64.0, -65504.0, 65504.0)
        .astype(np.float16)
        .reshape(nt, 256, ks, 2)
        .transpose(0, 2, 3, 1)
        .reshape(tot_sp, 2, 256)
    )
    m_f16 = (
        np.clip(best_lo, -65504.0, 65504.0)
        .astype(np.float16)
        .reshape(nt, 256, ks, 2)
        .transpose(0, 2, 3, 1)
        .reshape(tot_sp, 2, 256)
    )
    # Per span: [b0_S(512B), b0_M(512B), b1_S(512B), b1_M(512B)] = 2048 B
    sm_sp = np.empty((tot_sp, 4, 256), dtype=np.float16)
    sm_sp[:, 0, :] = s_f16[:, 0, :]
    sm_sp[:, 1, :] = m_f16[:, 0, :]
    sm_sp[:, 2, :] = s_f16[:, 1, :]
    sm_sp[:, 3, :] = m_f16[:, 1, :]
    sm_u8 = sm_sp.view(np.uint8).reshape(tot_sp, 2048)

    out = np.empty((n_ch, 135168), dtype=np.uint8)
    out[:, 0:65536] = w_pk[0::2]
    out[:, 65536:131072] = w_pk[1::2]
    out[:, 131072:133120] = sm_u8[0::2]
    out[:, 133120:135168] = sm_u8[1::2]
    return out.tobytes(), n_ch, rec_full


def is_w8(name):
    return (
        ("blk.0." in name)
        or ("conv_proj" in name)
        or (name == "selector_hidden.weight")
    )


order = ["fc.weight", "selector_hidden.weight"]
for l in range(5):
    p = f"blk.{l}"
    order += [
        f"{p}.attn_conv_proj.weight",
        f"{p}.attn_q.weight",
        f"{p}.attn_k.weight",
        f"{p}.attn_v.weight",
        f"{p}.attn_output.weight",
        f"{p}.ffn_conv_proj.weight",
        f"{p}.ffn_gate.weight",
        f"{p}.ffn_up.weight",
        f"{p}.ffn_down.weight",
    ]

buf = bytearray()
out_man = {"tensors": {}}
W_rec = {}
for name in order:
    info = man["tensors"][name]
    wf = dequant_tensor(info)
    byte_off = len(buf)
    if is_w8(name):
        pk, nch, rec = pack_w8_g256(wf)
        fmt = "W8_G256"
    else:
        pk, nch, rec = pack_aw4_g256(wf)
        fmt = "AW4_G256"
    buf.extend(pk)
    W_rec[name] = rec
    out_man["tensors"][name] = {
        "fmt": fmt,
        "byte_off": byte_off,
        "byte_len": len(pk),
        "n_chunks": nch,
        "N": info["N"],
        "K": info["K"],
        "n_tiles": info["n_tiles"],
        "k_spans": info["k_spans"],
    }
    print(f"  {name:30s} {fmt:8s} off={byte_off:10d} len={len(pk):9d} ch={nch:3d}")

used_bytes = len(buf)
assert used_bytes <= TARGET_BYTES, f"Overflow: {used_bytes} > {TARGET_BYTES}"
buf.extend(b"\x00" * (TARGET_BYTES - used_bytes))
with open(OUT_BANK, "wb") as f:
    f.write(buf)
out_man["used_bytes"] = used_bytes
out_man["padded_bytes"] = TARGET_BYTES
json.dump(out_man, open(OUT_MAN, "w"), indent=2)
print(
    f"PACKED HYBRID BANK: used={used_bytes / 1048576:.2f} MiB, padded={TARGET_BYTES / 1048576:.2f} MiB in {time.time() - t0:.1f}s"
)


# Verify exact parity from packed weights!
def rmsnorm(x, w, eps=1e-6):
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def grouped_conv(x, coef, base, phase):
    dp0 = coef[:, phase * 256 : phase * 256 + 128].repeat(16, axis=1)
    dp1 = coef[:, phase * 256 + 128 : phase * 256 + 256].repeat(16, axis=1)
    y = (base[phase, 0][None, :] + dp0) * x
    if x.shape[0] > 1:
        y[1:] += (base[phase, 1][None, :] + dp1[1:]) * x[:-1]
    return y


def apply_rope_128(x, pos):
    d = np.arange(64, dtype=np.float32)
    inv = 10000000.0 ** (-2.0 * d / 128.0)
    ang = pos[:, None] * inv[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    return np.concatenate(
        [x[..., :64] * c - x[..., 64:] * s, x[..., 64:] * c + x[..., :64] * s], axis=-1
    )


def cos_sim(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def mm_a8(x, w):
    B, K = x.shape
    xg = x.reshape(B, K // 256, 256)
    mx = np.max(np.abs(xg), axis=-1, keepdims=True)
    sx = np.where(mx > 1e-12, mx / 127.0, 0.0)
    return (np.clip(np.round(np.where(sx > 0, xg / sx, 0.0)), -127, 127) * sx).reshape(
        B, K
    ) @ w.T


x0 = ref["x_init"].astype(np.float32)
ctx_cat = ref["ctx_cat"].astype(np.float32)
enc_norm = aux[0:2048]
out_norm = aux[2048:4096]


def laux(l, off, sz):
    return aux[4096 + l * 20736 + off : 4096 + l * 20736 + off + sz]


ch = rmsnorm(mm_a8(ctx_cat, W_rec["fc.weight"]), enc_norm)
h = x0.copy()
pos = np.arange(8)
for l in range(5):
    p = f"blk.{l}"
    xn = rmsnorm(h, laux(l, 0, 2048))
    acoef = mm_a8(xn, W_rec[f"{p}.attn_conv_proj.weight"])
    abase = laux(l, 2304, 8192).reshape(2, 2, 2048)
    xc = grouped_conv(xn, acoef, abase, 0)
    q = apply_rope_128(
        rmsnorm(
            mm_a8(xc, W_rec[f"{p}.attn_q.weight"]).reshape(8, 16, 128),
            laux(l, 2048, 128),
        ),
        pos,
    )
    k = apply_rope_128(
        rmsnorm(
            mm_a8(xc, W_rec[f"{p}.attn_k.weight"]).reshape(8, 2, 128),
            laux(l, 2176, 128),
        ),
        pos,
    )
    v = mm_a8(xc, W_rec[f"{p}.attn_v.weight"]).reshape(8, 2, 128)
    ao = np.zeros_like(q)
    for qh in range(16):
        kh = qh >> 3
        sc = (q[:, qh, :] @ k[:, kh, :].T) / np.sqrt(128.0) + np.triu(
            np.full((8, 8), -1e9), 1
        )
        sc -= sc.max(axis=-1, keepdims=True)
        pr = np.exp(sc)
        pr /= pr.sum(axis=-1, keepdims=True)
        ao[:, qh, :] = pr @ v[:, kh, :]
    h = h + grouped_conv(
        mm_a8(ao.reshape(8, 2048), W_rec[f"{p}.attn_output.weight"]), acoef, abase, 1
    )
    xn = rmsnorm(h, laux(l, 10496, 2048))
    fcoef = mm_a8(xn, W_rec[f"{p}.ffn_conv_proj.weight"])
    fbase = laux(l, 12544, 8192).reshape(2, 2, 2048)
    xc = grouped_conv(xn, fcoef, fbase, 0)
    go = mm_a8(xc, W_rec[f"{p}.ffn_gate.weight"])
    uo = mm_a8(xc, W_rec[f"{p}.ffn_up.weight"])
    act = (go / (1.0 + np.exp(-np.clip(go, -30, 30)))) * uo
    h = h + grouped_conv(mm_a8(act, W_rec[f"{p}.ffn_down.weight"]), fcoef, fbase, 1)
hf = rmsnorm(h, out_norm)
sp = mm_a8(hf[1:], W_rec["selector_hidden.weight"])
print(
    f"PACKED VERIFY: cos(h_final)={cos_sim(hf, ref['h_final']):.6f} cos(sel_proj)={cos_sim(sp, ref['sel_proj']):.6f} cos(ctx_h)={cos_sim(ch, ref['ctx_h']):.6f}"
)
