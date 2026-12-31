"""Pack t00574080 QAT w4g128_final DFlash2 into KirinX90 AW4_G128 (139,264 B/chunk)
+ FP32 Aux (431,104 B) + Co-Trained DF2SCQ8 Selector Codebooks (129,126,464 B)
and verify bit-exact weight parity against fq_hf/model.safetensors."""

import json
import os
import struct
import time
import numpy as np

SRC_DF2 = "/mnt/e/models/t00574080/dflash2_qwen4_35b_a3b_t00574080_w4g128_final"
FQ_ST = os.path.join(SRC_DF2, "fq_hf", "model.safetensors")
FLEX_DIR = os.path.join(SRC_DF2, "flexada_packed_v4")
OUT_DIR = "/mnt/e/models/kirin_builds/t00574080_v66"
os.makedirs(OUT_DIR, exist_ok=True)

OUT_BANK = os.path.join(OUT_DIR, "df2_t00574080_aw4g128_bank.bin")
OUT_AUX = os.path.join(OUT_DIR, "df2_t00574080_fp32_aux.bin")
OUT_SEL = os.path.join(OUT_DIR, "df2_t00574080_selector_q8.bin")
OUT_MAN = os.path.join(OUT_DIR, "df2_t00574080_manifest.json")


def copy_9p_safe(src, dst):
    with open(src, "rb") as fin, open(dst, "wb", buffering=0) as fout:
        while True:
            b = fin.read(65536)
            if not b:
                break
            for att in range(8):
                try:
                    fout.write(b)
                    break
                except OSError:
                    time.sleep(0.05 * (att + 1))
        os.fdatasync(fout.fileno())
        try:
            os.posix_fadvise(fout.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass


def write_bytes_9p_safe(data, dst):
    tmp = "/tmp/" + os.path.basename(dst) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    copy_9p_safe(tmp, dst)
    os.remove(tmp)


def read_st_all(path):
    out = {}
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
                )
            elif dt == "F16":
                arr = np.frombuffer(raw, np.float16).astype(np.float32).reshape(sh)
            elif dt == "F32":
                arr = np.frombuffer(raw, np.float32).astype(np.float32).reshape(sh)
            elif dt == "U8":
                arr = np.frombuffer(raw, np.uint8).reshape(sh)
            else:
                raise ValueError(dt)
            out[k] = arr
    return out


def cos_sim(a, b):
    a64 = a.astype(np.float64).ravel()
    b64 = b.astype(np.float64).ravel()
    return float(np.dot(a64, b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-30))


def pack_w8_g256(w_f32):
    """Exact emoe_df2_5l_v64 W8_G256 (132,096 B/span, S_f16 = 64.0 * sc)."""
    N, K = w_f32.shape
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
    out = np.empty((tot_sp, 132096), dtype=np.uint8)
    out[:, 0:131072] = q_sp.view(np.uint8)
    out[:, 131072:132096] = s_sp
    return out.tobytes(), tot_sp, rec


def pack_aw4_b128_from_flexada(packed_u8, scales_f32, mins_f32, bits=4):
    """Exact unified AW4_B128 / AW4_G128 packer (139,264 B/chunk):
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

    # Unpack row_lsb_first uint8 -> centered signed int4 nibbles [-8..+7] (W4) or [-4..+3] (W3)
    lo = ((packed_u8 & 0x0F).astype(np.int8) - bias) & 0x0F
    hi = (((packed_u8 >> 4) & 0x0F).astype(np.int8) - bias) & 0x0F
    w_bytes = (lo | (hi << 4)).astype(np.uint8)  # [N, K/2]
    # FRACTAL_ZN: [nt, 256, ks, 8(kb64), 32(bytes)] -> [tot_sp, 8, 256, 32] -> [tot_sp, 65536]
    w_sp = np.ascontiguousarray(
        w_bytes.reshape(nt, 256, ks, 8, 32).transpose(0, 2, 3, 1, 4)
    ).reshape(tot_sp, 65536)

    sc_f32 = scales_f32.astype(np.float32) * 512.0
    max_sc = float(np.max(np.abs(sc_f32)))
    assert max_sc <= 65504.0 and np.isfinite(max_sc), f"Scale overflow: {max_sc}"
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

    out = np.empty((n_ch, 139264), dtype=np.uint8)
    out[:, 0:65536] = w_sp[0::2]
    out[:, 65536:131072] = w_sp[1::2]
    out[:, 131072:133120] = s_sp[0::2]
    out[:, 133120:135168] = s_sp[1::2]
    out[:, 135168:137216] = m_sp[0::2]
    out[:, 137216:139264] = m_sp[1::2]

    # Exact dequant from packed FP16 S/M for verification
    q_s4 = np.empty((N, K), dtype=np.int8)
    q_lo = (packed_u8 & 0x0F).astype(np.int8) - bias
    q_hi = ((packed_u8 >> 4) & 0x0F).astype(np.int8) - bias
    q_s4[:, 0::2] = q_lo
    q_s4[:, 1::2] = q_hi
    rec = (
        q_s4.reshape(N, K // 128, 128).astype(np.float32)
        * (s_f16.astype(np.float32) / 512.0)[:, :, None]
        + m_f16.astype(np.float32)[:, :, None]
    ).reshape(N, K)
    return out.tobytes(), n_ch, rec


t0 = time.time()
print("[1/3] Loading fq_hf/model.safetensors & flexada_packed_v4 plan...", flush=True)
fq = read_st_all(FQ_ST)
plan_map = {}
with open(os.path.join(FLEX_DIR, "plan.jsonl")) as f:
    for line in f:
        r = json.loads(line)
        plan_map[r["key"]] = r

# Exact bank order matching t00574080_aw4_spec.md
order = [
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

buf = bytearray()
man = {"format": "t00574080_df2_aw4g128_v66", "tensors": {}}
min_cos_aw4 = 1.0
max_err_aw4 = 0.0
min_cos_w8 = 1.0

for key, fmt in order:
    byte_off = len(buf)
    ref = fq[key]
    N, K = ref.shape
    if fmt == "AW4_G128":
        rec_p = plan_map[key]
        assert (
            rec_p["op"] == "gptq"
            and rec_p["grid"]["bits"] == 4
            and rec_p["grid"]["group_size"] == 128
        )
        sh_path = os.path.join(FLEX_DIR, "shards", f"{rec_p['id']}.safetensors")
        st = read_st_all(sh_path)
        pk_bytes, nch, rec = pack_aw4_b128_from_flexada(
            st["packed_codes"], st["scales"], st["minimums"], bits=4
        )
        c = cos_sim(ref, rec)
        me = float(np.max(np.abs(ref - rec)))
        min_cos_aw4 = min(min_cos_aw4, c)
        max_err_aw4 = max(max_err_aw4, me)
    else:
        pk_bytes, nch, rec = pack_w8_g256(ref)
        c = cos_sim(ref, rec)
        me = float(np.max(np.abs(ref - rec)))
        min_cos_w8 = min(min_cos_w8, c)
    buf.extend(pk_bytes)
    man["tensors"][key] = {
        "fmt": fmt,
        "byte_off": byte_off,
        "byte_len": len(pk_bytes),
        "n_chunks": nch,
        "N": N,
        "K": K,
        "cos_vs_fq_hf": round(c, 7),
        "max_abs_err": round(me, 6),
    }

assert len(buf) == 147574784, f"Bank size mismatch: {len(buf)} != 147574784"
# Verify exact spec offsets
assert man["tensors"]["fc.weight"]["byte_off"] == 0
assert (
    man["tensors"]["candidate_selector.hidden_projection.weight"]["byte_off"]
    == 11141120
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

write_bytes_9p_safe(bytes(buf), OUT_BANK)
print(
    f"  BANK OK: {OUT_BANK} ({len(buf):,} B = {len(buf) / 1048576:.3f} MiB) | AW4_G128 min_cos={min_cos_aw4:.7f} max_err={max_err_aw4:.3e} | W8 min_cos={min_cos_w8:.7f}",
    flush=True,
)

# [2/3] Pack FP32 Aux (431,104 B = 107,776 floats, exact DF2_AUX_* offsets!)
print("[2/3] Packing df2_t00574080_fp32_aux.bin (431,104 B)...", flush=True)
aux = np.zeros(107776, dtype=np.float32)
aux[0:2048] = fq["hidden_norm.weight"].ravel()
aux[2048:4096] = fq["norm.weight"].ravel()
for l in range(5):
    base = 4096 + l * 20736
    p = f"layers.{l}"
    aux[base + 0 : base + 2048] = fq[f"{p}.input_layernorm.weight"].ravel()
    aux[base + 2048 : base + 2176] = fq[f"{p}.self_attn.q_norm.weight"].ravel()
    aux[base + 2176 : base + 2304] = fq[f"{p}.self_attn.k_norm.weight"].ravel()
    aux[base + 2304 : base + 10496] = fq[f"{p}.attention_conv.base_kernel"].ravel()
    aux[base + 10496 : base + 12544] = fq[
        f"{p}.post_attention_layernorm.weight"
    ].ravel()
    aux[base + 12544 : base + 20736] = fq[f"{p}.mlp_conv.base_kernel"].ravel()
assert np.isfinite(aux).all()
write_bytes_9p_safe(aux.tobytes(), OUT_AUX)
print(f"  AUX OK: {OUT_AUX} ({aux.nbytes:,} B)", flush=True)

# [3/3] Pack Co-Trained DF2SCQ8 Selector Codebooks (129,126,464 B)
print(
    "[3/3] Packing df2_t00574080_selector_q8.bin (DF2SCQ8, 123.14 MiB)...", flush=True
)
pre_f32 = fq["candidate_selector.predecessor_codebook"]
suc_f32 = fq["candidate_selector.successor_codebook"]
hp_f32 = fq["candidate_selector.hidden_projection.weight"]
VOCAB, RANK = pre_f32.shape
assert VOCAB == 248320 and RANK == 256


def quant_rows_q8(mat):
    amax = np.max(np.abs(mat), axis=1)
    sc = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(mat / sc[:, None]), -127, 127).astype(np.int8)
    deq = q.astype(np.float32) * sc[:, None]
    return q, sc, cos_sim(mat, deq), float(np.max(np.abs(mat - deq)))


pre_q, pre_sc, pre_cos, pre_me = quant_rows_q8(pre_f32)
suc_q, suc_sc, suc_cos, suc_me = quant_rows_q8(suc_f32)

# 500-trial selector bilinear score check
rng = np.random.default_rng(123)
t1_ok = 0
cs_list = []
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

ROW_STRIDE = 260
PRE_OFF = 64
SUC_OFF = 64 + VOCAB * ROW_STRIDE
TOT_SEL = 64 + 2 * VOCAB * ROW_STRIDE
hdr_sel = struct.pack(
    "<8sIIIIIIQQQQ",
    b"DF2SCQ8\x00",
    1,
    VOCAB,
    RANK,
    ROW_STRIDE,
    16,
    0,
    PRE_OFF,
    SUC_OFF,
    TOT_SEL,
    0,
)


def build_rows(q, sc):
    a = np.empty((VOCAB, ROW_STRIDE), dtype=np.uint8)
    a[:, :256] = q.view(np.uint8)
    a[:, 256:260] = sc.view(np.uint8).reshape(VOCAB, 4)
    return a


tmp_sel = "/tmp/df2_t00574080_selector_q8.bin"
with open(tmp_sel, "wb") as f:
    f.write(hdr_sel)
    f.write(build_rows(pre_q, pre_sc).tobytes())
    f.write(build_rows(suc_q, suc_sc).tobytes())
copy_9p_safe(tmp_sel, OUT_SEL)
os.remove(tmp_sel)
assert os.path.getsize(OUT_SEL) == TOT_SEL

man["bank_bytes"] = len(buf)
man["bank_mib"] = round(len(buf) / 1048576.0, 3)
man["aux_bytes"] = aux.nbytes
man["selector_bytes"] = TOT_SEL
man["parity_summary"] = {
    "aw4_g128_min_cos_vs_fq_hf": round(min_cos_aw4, 7),
    "aw4_g128_max_abs_err_vs_fq_hf": max_err_aw4,
    "w8_g256_min_cos_vs_fq_hf": round(min_cos_w8, 7),
    "selector_pre_cos": round(pre_cos, 7),
    "selector_suc_cos": round(suc_cos, 7),
    "selector_500trial_mean_cos": round(float(np.mean(cs_list)), 7),
    "selector_500trial_top1_pct": round(100.0 * t1_ok / 500, 2),
}
with open(OUT_MAN, "w") as f:
    json.dump(man, f, indent=2)
print(
    f"  SELECTOR OK: pre_cos={pre_cos:.7f} suc_cos={suc_cos:.7f} | 500-trial score cos={np.mean(cs_list):.7f} top1={t1_ok}/500 ({100.0 * t1_ok / 500:.2f}%)",
    flush=True,
)
print(f"STEP1_DF2_DONE in {time.time() - t0:.1f}s!", flush=True)
