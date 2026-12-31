# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unit tests for Kirin X90 Zero-min Symmetric G=32 / G=64 W3 & W4 bit-plane packers and W3W4_G64 exporter."""

from __future__ import annotations

import json
from pathlib import Path
import struct

import numpy as np
import pytest
import torch

from cann_local_lm.models.qwen4.pack_sym_w3_w4 import (
    W3W4_G64_SCHEME,
    compute_scheme_storage,
    dequant_packed_scheme_layer,
    dequant_sym_w3_fp16,
    dequant_sym_w3_s8,
    dequant_sym_w4_fp16,
    fit_sym_zero_min_numpy,
    fit_sym_zero_min_torch,
    kirin_x90_expert_op_profile,
    load_packed_w3w4_g64_layer,
    main as cli_main,
    pack_w3_planes,
    pack_w4_fractal_z,
    quantize_and_pack_scheme_layer,
    quantize_and_pack_sym_w3_fp16,
    quantize_and_pack_sym_w3_s8,
    quantize_and_pack_sym_w4_fp16,
    quantize_and_pack_w3w4_g64_layer,
    unpack_w3_to_s4,
    unpack_w4_fractal_z,
)


def test_w3_planes_roundtrip_bit_exact():
    rng = np.random.default_rng(42)
    q = rng.integers(-4, 4, size=(4, 64, 256), dtype=np.int8)
    lo2, hi1 = pack_w3_planes(q)
    assert lo2.shape == (4, 4, 4, 256)
    assert hi1.shape == (4, 4, 4, 128)
    q_back = unpack_w3_to_s4(lo2, hi1)
    assert np.array_equal(q, q_back)


def test_w4_fractal_z_roundtrip_bit_exact():
    rng = np.random.default_rng(123)
    q = rng.integers(-8, 8, size=(3, 48, 192), dtype=np.int8)
    fz = pack_w4_fractal_z(q)
    assert fz.shape == (3, 3, 3, 16, 32)
    q_back = unpack_w4_fractal_z(fz)
    assert np.array_equal(q, q_back)


@pytest.mark.parametrize("group_size,expected_bpw", [(32, 3.50), (64, 3.25)])
def test_sym_w3_fp16_pack_dequant_and_bpw(group_size: int, expected_bpw: float):
    rng = np.random.default_rng(7)
    w = (rng.standard_normal((2, 32, 256)) * 0.05).astype(np.float32)
    w[:, :, ::group_size] += 0.25

    q_signed, sc_signed, _ = fit_sym_zero_min_numpy(
        w, bits=3, group_size=group_size, signed_scale=True
    )
    q_unsigned, sc_unsigned, _ = fit_sym_zero_min_numpy(
        w, bits=3, group_size=group_size, signed_scale=False
    )

    lo2, hi1, sc_fp16 = quantize_and_pack_sym_w3_fp16(w, group_size=group_size)
    w_hat = dequant_sym_w3_fp16(lo2, hi1, sc_fp16)

    ref_hat = (
        q_signed.astype(np.float32).reshape(2, 32, 256 // group_size, group_size)
        * sc_signed.astype(np.float32).transpose(0, 2, 1)[:, :, :, None]
    ).reshape(2, 32, 256)
    assert np.max(np.abs(w_hat - ref_hat)) == 0.0

    ref_unsigned = (
        q_unsigned.astype(np.float32).reshape(2, 32, 256 // group_size, group_size)
        * sc_unsigned.astype(np.float32).transpose(0, 2, 1)[:, :, :, None]
    ).reshape(2, 32, 256)
    mse_signed = float(np.mean((w - w_hat) ** 2))
    mse_unsigned = float(np.mean((w - ref_unsigned) ** 2))
    assert mse_signed < mse_unsigned * 0.85

    total_bytes = lo2.nbytes + hi1.nbytes + sc_fp16.nbytes
    actual_bpw = (total_bytes * 8.0) / w.size
    assert actual_bpw == pytest.approx(expected_bpw)


def test_sym_w3_g32_s8_pack_dequant_and_bpw():
    rng = np.random.default_rng(99)
    w = (rng.standard_normal((2, 32, 512)) * 0.04).astype(np.float32)
    _, _, sup_d = fit_sym_zero_min_numpy(w, bits=3, group_size=32, use_s8_super=True)
    assert sup_d is not None
    lo2, hi1, sc_packed, sup_packed = quantize_and_pack_sym_w3_s8(w, group_size=32)
    w_hat = dequant_sym_w3_s8(lo2, hi1, sc_packed, sup_packed)

    total_bytes = lo2.nbytes + hi1.nbytes + sc_packed.nbytes + sup_packed.nbytes
    actual_bpw = (total_bytes * 8.0) / w.size
    assert actual_bpw == pytest.approx(3.3125)
    cos = float(
        np.dot(w.ravel(), w_hat.ravel()) / (np.linalg.norm(w) * np.linalg.norm(w_hat))
    )
    assert cos > 0.98


def test_sym_w4_g64_pack_dequant_and_bpw():
    rng = np.random.default_rng(2026)
    w = (rng.standard_normal((2, 32, 256)) * 0.05).astype(np.float32)
    fz, sc = quantize_and_pack_sym_w4_fp16(w, group_size=64)
    w_hat = dequant_sym_w4_fp16(fz, sc)
    actual_bpw = ((fz.nbytes + sc.nbytes) * 8.0) / w.size
    assert actual_bpw == pytest.approx(4.25)
    cos = float(
        np.dot(w.ravel(), w_hat.ravel()) / (np.linalg.norm(w) * np.linalg.norm(w_hat))
    )
    assert cos > 0.994


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("group_size", [32, 64])
@pytest.mark.parametrize("signed_scale", [True, False])
def test_torch_vs_numpy_zero_byte_diff_parity(
    bits: int, group_size: int, signed_scale: bool
):
    gen = torch.Generator().manual_seed(
        1000 + bits * 100 + group_size + int(signed_scale)
    )
    w_bf16 = (torch.randn((5, 32, 256), generator=gen, dtype=torch.float32) * 0.07).to(
        torch.bfloat16
    )
    # Include all-zero group and skew outliers
    w_bf16[0, 0, :group_size] = 0
    w_bf16[1, :, ::group_size] += torch.tensor(0.31, dtype=torch.bfloat16)
    w_np = w_bf16.float().numpy()

    q_np, sc_np, _ = fit_sym_zero_min_numpy(
        w_np,
        bits=bits,
        group_size=group_size,
        use_s8_super=False,
        signed_scale=signed_scale,
    )
    q_pt, sc_pt, _ = fit_sym_zero_min_torch(
        w_bf16,
        bits=bits,
        group_size=group_size,
        use_s8_super=False,
        signed_scale=signed_scale,
        chunk_experts=2,
    )
    assert np.array_equal(q_np, q_pt)
    assert np.array_equal(sc_np.view(np.uint16), sc_pt.view(np.uint16))

    if bits == 3:
        lo_np, hi_np = pack_w3_planes(q_np)
        lo_pt, hi_pt = pack_w3_planes(q_pt)
        assert np.array_equal(lo_np, lo_pt)
        assert np.array_equal(hi_np, hi_pt)
    else:
        fz_np = pack_w4_fractal_z(q_np)
        fz_pt = pack_w4_fractal_z(q_pt)
        assert np.array_equal(fz_np, fz_pt)

    # Also verify use_s8_super=True parity
    qs_np, scs_np, sup_np = fit_sym_zero_min_numpy(
        w_np,
        bits=bits,
        group_size=group_size,
        use_s8_super=True,
        signed_scale=signed_scale,
    )
    qs_pt, scs_pt, sup_pt = fit_sym_zero_min_torch(
        w_bf16,
        bits=bits,
        group_size=group_size,
        use_s8_super=True,
        signed_scale=signed_scale,
        chunk_experts=2,
    )
    assert sup_np is not None and sup_pt is not None
    assert np.array_equal(qs_np, qs_pt)
    assert np.array_equal(scs_np, scs_pt)
    assert np.array_equal(sup_np.view(np.uint16), sup_pt.view(np.uint16))


def test_w3w4_g64_cli_exporter_and_40l_byte_accounting(tmp_path: Path):
    bf16_dir = tmp_path / "bf16_src"
    bf16_dir.mkdir()
    (bf16_dir / "config.json").write_text(
        json.dumps({"text_config": {"num_hidden_layers": 2}}), encoding="utf-8"
    )

    gen = torch.Generator().manual_seed(77)
    gu0 = (torch.randn((4, 64, 128), generator=gen, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    dn0 = (torch.randn((4, 128, 64), generator=gen, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    gu1 = (torch.randn((4, 64, 128), generator=gen, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    dn1 = (torch.randn((4, 128, 64), generator=gen, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )

    tensors = [
        ("model.language_model.layers.0.mlp.experts.gate_up_proj", [4, 64, 128], gu0),
        ("model.language_model.layers.0.mlp.experts.down_proj", [4, 128, 64], dn0),
        ("model.language_model.layers.1.mlp.experts.gate_up_proj", [4, 64, 128], gu1),
        ("model.language_model.layers.1.mlp.experts.down_proj", [4, 128, 64], dn1),
    ]
    hdr = {}
    payload = bytearray()
    off = 0
    for name, shp, t in tensors:
        raw = bytes(t.view(torch.uint16).numpy().tobytes())
        hdr[name] = {
            "dtype": "BF16",
            "shape": shp,
            "data_offsets": [off, off + len(raw)],
        }
        payload.extend(raw)
        off += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((-len(hb)) % 8)
    (bf16_dir / "model.safetensors").write_bytes(
        struct.pack("<Q", len(hb)) + hb + bytes(payload)
    )

    out_dir = tmp_path / "w3w4_cache"
    rc = cli_main(
        [
            "--bf16-dir",
            str(bf16_dir),
            "--out-dir",
            str(out_dir),
            "--layers",
            "0,1",
            "--threads",
            "2",
            "--no-u1-16g",
        ]
    )
    assert rc == 0

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["scheme"] == W3W4_G64_SCHEME
    assert set(manifest["layers"].keys()) == {"0", "1"}

    reloaded0 = load_packed_w3w4_g64_layer(out_dir, 0)
    direct0 = quantize_and_pack_w3w4_g64_layer(gu0, dn0, group_size=64)
    for key in direct0:
        assert np.array_equal(reloaded0[key], direct0[key])

    # Exact Qwen4-35B-A3B 40-layer routed MoE W3W4_G64 byte budget verification
    experts, k_gu, n_gu, k_dn, n_dn, group = 256, 2048, 1024, 512, 2048, 64
    gate_w_lo_b = experts * (k_gu // 64) * (n_gu // 16) * 256
    gate_w_hi_b = experts * (k_gu // 64) * (n_gu // 16) * 128
    gate_sc_b = experts * (k_gu // group) * n_gu * 2
    down_pk_b = experts * n_dn * (k_dn // 2)
    down_sc_b = experts * (k_dn // group) * n_dn * 2
    assert (gate_w_lo_b, gate_w_hi_b, gate_sc_b, down_pk_b, down_sc_b) == (
        134_217_728,
        67_108_864,
        16_777_216,
        134_217_728,
        8_388_608,
    )
    per_layer_b = gate_w_lo_b + gate_w_hi_b + gate_sc_b + down_pk_b + down_sc_b
    assert per_layer_b == 360_710_144  # 344.000 MiB/layer (all 5 tensors 512B-aligned)
    assert (
        40 * per_layer_b == 14_428_405_760
    )  # 13,760.000 MiB uniform W3W4_G64 (--no-l38-gu-w4)

    # Verify exact 40L byte budgets for S3a (default L38 GU W4_G64), uniform S3a, S1a (W3_G32), and S1b (W3_G32_S8)
    s3a_def = compute_scheme_storage("s3a_bf16_w3w4_g64", l38_gu_w4=True)
    s3a_uni = compute_scheme_storage("s3a_bf16_w3w4_g64", l38_gu_w4=False)
    s1a_def = compute_scheme_storage("s1a_bf16_w3_g32", l38_gu_w4=True)
    s1b_def = compute_scheme_storage("s1b_bf16_w3_g32_s8", l38_gu_w4=True)
    assert (
        s3a_def["moe_bytes"] == 14_495_514_624
    )  # 13,824.000 MiB (+64 MiB L38 W4_G64 GU)
    assert s3a_uni["moe_bytes"] == 14_428_405_760  # 13,760.000 MiB
    assert s1a_def["moe_bytes"] == 14_159_970_304  # 13,504.000 MiB
    assert (
        s1b_def["moe_bytes"] == 13_404_995_584
    )  # 12,784.000 MiB (weight_0 = 16.3856 GiB!)
    assert s1b_def["weight_0_bytes"] == 17_593_914_880


@pytest.mark.parametrize(
    "scheme", ["s3a_bf16_w3w4_g64", "s1a_bf16_w3_g32", "s1b_bf16_w3_g32_s8"]
)
def test_all_three_winning_schemes_and_l38_outlier_promotion(scheme: str):
    gen = torch.Generator().manual_seed(808)
    gu = (torch.randn((2, 64, 256), generator=gen, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    dn = (torch.randn((2, 256, 256), generator=gen, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )

    p_l0 = quantize_and_pack_scheme_layer(
        gu, dn, layer_idx=0, scheme=scheme, l38_gu_w4=True
    )
    p_l38 = quantize_and_pack_scheme_layer(
        gu, dn, layer_idx=38, scheme=scheme, l38_gu_w4=True
    )
    p_l38_uni = quantize_and_pack_scheme_layer(
        gu, dn, layer_idx=38, scheme=scheme, l38_gu_w4=False
    )

    assert p_l0["gate_w_lo"].ndim == 4
    assert p_l38["gate_w_lo"].ndim == 5 and p_l38["gate_w_hi"].shape == (64,)
    assert p_l38_uni["gate_w_lo"].ndim == 4

    gu_r0, dn_r0 = dequant_packed_scheme_layer(p_l0)
    gu_r38, dn_r38 = dequant_packed_scheme_layer(p_l38)
    cos0 = torch.nn.functional.cosine_similarity(
        gu.float().flatten(), torch.from_numpy(gu_r0).flatten(), dim=0
    ).item()
    cos38 = torch.nn.functional.cosine_similarity(
        gu.float().flatten(), torch.from_numpy(gu_r38).flatten(), dim=0
    ).item()
    assert cos38 > cos0 > 0.982
    assert np.array_equal(dn_r0, dn_r38)


def test_kirin_x90_op_profile_constraints():
    p32 = kirin_x90_expert_op_profile(32, w4_down=False, s8_super=False)
    p64 = kirin_x90_expert_op_profile(64, w4_down=False, s8_super=False)
    p64_mix = kirin_x90_expert_op_profile(64, w4_down=True, s8_super=False)
    assert p32["cube_k"] == 128 and p32["cube_mmad_tiles"] == 92
    assert p32["vec_acc_reduction_vs_w2_g16"] >= 4.5
    assert p64["vec_acc_reduction_vs_w2_g16"] == 8.0
    assert p64_mix["vec_unpack_ops_full128"] < p64["vec_unpack_ops_full128"]
    assert p32["max_1d_dma_bytes"] <= 32768
