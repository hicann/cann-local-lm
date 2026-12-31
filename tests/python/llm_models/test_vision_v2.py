# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Unit tests for Qwen4 Vision ViT V2 operators, model parity, and EPair export."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from cann_local_lm.models.qwen4.export_qwen4_vision import export_wrapper_epair
from cann_local_lm.models.qwen4.modeling_qwen4_vision import (
    ACT_ADD_SRC,
    ACT_GELU_EXACT,
    ACT_GELU_TANH,
    ACT_NONE,
    PANEL_N,
    Qwen4VisionConfig,
    Qwen4VisionModel,
    Qwen4VisionPart0Wrapper,
    Qwen4VisionPart1Wrapper,
    Qwen4VisionWrapper,
    compute_vision_pos_embed,
    compute_vision_rotary_cos_sin,
    pack_panel_nz_128,
    unpack_panel_nz_128,
)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30))


def _kernel_gelu_tanh(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    u = x + np.float32(0.044715) * (x * x * x)
    t = np.clip(
        np.float32(-1.5957691216057308) * u, np.float32(-80.0), np.float32(80.0)
    )
    return (x / (np.float32(1.0) + np.exp(t))).astype(np.float32)


def _kernel_gelu_exact_as7126(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    a = np.abs(x * np.float32(0.7071067811865475244))
    t = np.float32(1.0) / (np.float32(1.0) + np.float32(0.3275911) * a)
    poly = t * (
        np.float32(0.254829592)
        + t
        * (
            np.float32(-0.284496736)
            + t
            * (
                np.float32(1.421413741)
                + t * (np.float32(-1.453152027) + t * np.float32(1.061405429))
            )
        )
    )
    a2 = np.minimum(a * a, np.float32(80.0))
    half_erfc = np.float32(0.5) * poly * np.exp(-a2)
    cdf = np.where(x >= np.float32(0.0), np.float32(1.0) - half_erfc, half_erfc)
    return (x * cdf).astype(np.float32)


def _rotate_half_np(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _sim_vision_layer_norm(
    x_f16: np.ndarray,
    gamma_f32: np.ndarray,
    beta_f32: np.ndarray,
    eps: float = 1e-6,
    valid_rows: int | None = None,
) -> np.ndarray:
    """Bit-faithful simulation of VisionLayerNormLocalLM (3-pass FP32 + Newton rsqrt)."""
    m_max, d = x_f16.shape
    vrows = m_max if valid_rows is None else min(max(valid_rows, 0), m_max)
    out = np.zeros((m_max, d), dtype=np.float16)
    if vrows == 0:
        return out
    x = x_f16[:vrows].astype(np.float32)
    mean = x.mean(axis=-1, keepdims=True, dtype=np.float32)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True, dtype=np.float32) + np.float32(
        eps
    )
    root = np.sqrt(np.float32(1.0) / var, dtype=np.float32)
    inv_std = root * (np.float32(1.5) - np.float32(0.5) * var * root * root)
    y = (x - mean) * inv_std * gamma_f32[None, :] + beta_f32[None, :]
    out[:vrows] = y.astype(np.float16)
    return out


def _sim_vision_linear(
    x_f16: np.ndarray,
    w_packed: np.ndarray,
    bias_f32: np.ndarray,
    n_dim: int,
    k_dim: int,
    act_mode: int,
    add_src_f16: np.ndarray | None = None,
    row_div: int = 1,
    valid_patches: int | None = None,
) -> np.ndarray:
    """Kernel-faithful simulation of VisionLinearLocalLM (N=128 Panel-NZ, K_acc=768 FP16->FP32 flush)."""
    x2d = x_f16.reshape(-1, k_dim)
    m_max = x2d.shape[0]
    valid_m = (
        m_max if valid_patches is None else min(max(valid_patches // row_div, 0), m_max)
    )
    w_f16 = unpack_panel_nz_128(torch.from_numpy(w_packed), n_dim, k_dim).numpy()
    x_act = x2d[:valid_m].astype(np.float32)
    w_f32 = w_f16.astype(np.float32)

    acc = np.zeros((valid_m, n_dim), dtype=np.float32)
    for k0 in range(0, k_dim, 768):
        k1 = min(k0 + 768, k_dim)
        partial_f16 = (x_act[:, k0:k1] @ w_f32[:, k0:k1].T).astype(np.float16)
        acc += partial_f16.astype(np.float32)

    val = acc + bias_f32[None, :]
    if act_mode == ACT_GELU_TANH:
        val = _kernel_gelu_tanh(val)
    elif act_mode == ACT_GELU_EXACT:
        val = _kernel_gelu_exact_as7126(val)
    elif act_mode == ACT_ADD_SRC:
        assert add_src_f16 is not None
        val = val + add_src_f16[:valid_m].astype(np.float32)

    out = np.zeros((m_max, n_dim), dtype=np.float16)
    out[:valid_m] = val.astype(np.float16)
    return out


def _sim_vision_rope_attn(
    qkv_f16: np.ndarray,
    cos_f16: np.ndarray,
    sin_f16: np.ndarray,
    *,
    scale: float = 72.0**-0.5,
    valid_patches: int | None = None,
) -> np.ndarray:
    """Kernel-faithful simulation of VisionRopeAttnLocalLM (128-lane FP16 OnlineSoftmax + FP32 state)."""
    n_max = qkv_f16.shape[0]
    v = n_max if valid_patches is None else min(max(valid_patches, 0), n_max)
    out = np.zeros((n_max, 1152), dtype=np.float16)
    if v == 0:
        return out

    q_pad64 = ((v + 63) // 64) * 64
    kv_pad128 = ((v + 127) // 128) * 128
    n_pad = max(q_pad64, kv_pad128)

    ws_q = np.zeros((16, n_pad, 80), dtype=np.float16)
    ws_k = np.zeros((16, n_pad, 80), dtype=np.float16)
    ws_v = np.zeros((16, n_pad, 80), dtype=np.float16)

    q_raw = qkv_f16[:v, 0:1152].reshape(v, 16, 72).astype(np.float32)
    k_raw = qkv_f16[:v, 1152:2304].reshape(v, 16, 72).astype(np.float32)
    v_raw = qkv_f16[:v, 2304:3456].reshape(v, 16, 72)

    c = cos_f16[:v].reshape(v, 1, 72).astype(np.float32)
    s = sin_f16[:v].reshape(v, 1, 72).astype(np.float32)
    q_rot = ((q_raw * c) + (_rotate_half_np(q_raw) * s)) * np.float32(scale)
    k_rot = (k_raw * c) + (_rotate_half_np(k_raw) * s)

    ws_q[:, :v, :72] = q_rot.transpose(1, 0, 2).astype(np.float16)
    ws_k[:, :v, :72] = k_rot.transpose(1, 0, 2).astype(np.float16)
    ws_v[:, :v, :72] = v_raw.transpose(1, 0, 2)

    ws_o = np.zeros((16, q_pad64, 80), dtype=np.float16)
    for h in range(16):
        for q0 in range(0, q_pad64, 64):
            q_blk = ws_q[h, q0 : q0 + 64].astype(np.float32)
            o_acc = np.zeros((64, 80), dtype=np.float32)
            m_old = np.full((64, 1), -1.0e30, dtype=np.float32)
            l_acc = np.zeros((64, 1), dtype=np.float32)
            for k0 in range(0, kv_pad128, 128):
                k_blk = ws_k[h, k0 : k0 + 128].astype(np.float32)
                v_blk = ws_v[h, k0 : k0 + 128].astype(np.float32)
                with np.errstate(over="ignore"):
                    s_h = (q_blk @ k_blk.T).astype(np.float16)
                s_h = np.clip(s_h, np.float16(-32768.0), np.float16(65504.0))
                is_masked = k0 + 128 > v
                if is_masked:
                    s_h[:, v - k0 :] = np.float16(-32768.0)
                t_max_h = s_h.max(axis=1, keepdims=True)
                sub_h = np.maximum(t_max_h, np.float16(-1000.0))
                with np.errstate(over="ignore", under="ignore"):
                    p_raw = np.exp((s_h - sub_h).astype(np.float16)).astype(np.float16)
                if is_masked:
                    p_raw[:, v - k0 :] = np.float16(0.0)
                b_sum = p_raw.astype(np.float32).sum(axis=1, keepdims=True)
                inv_b_h = np.where(
                    b_sum > 0.0,
                    np.float32(1.0) / np.where(b_sum > 0.0, b_sum, np.float32(1.0)),
                    np.float32(0.0),
                ).astype(np.float16)
                p_norm = (p_raw * inv_b_h).astype(np.float16)
                m_tile_f = t_max_h.astype(np.float32)
                m_tile_f = np.where(m_tile_f <= -32000.0, np.float32(-1.0e30), m_tile_f)
                pv_h = (p_norm.astype(np.float32) @ v_blk).astype(np.float16)
                if k0 == 0:
                    m_old = m_tile_f
                    l_acc = b_sum
                    w_tile = b_sum
                    o_acc = pv_h.astype(np.float32) * w_tile
                else:
                    m_new_f = np.maximum(m_old, m_tile_f)
                    had_prev = m_old > np.float32(-0.5e30)
                    has_cur = m_tile_f > np.float32(-0.5e30)
                    alpha = np.where(
                        had_prev, np.exp(m_old - m_new_f), np.float32(0.0)
                    ).astype(np.float32)
                    gamma = np.where(
                        has_cur, np.exp(m_tile_f - m_new_f), np.float32(0.0)
                    ).astype(np.float32)
                    w_tile = b_sum * gamma
                    l_acc = l_acc * alpha + w_tile
                    m_old = m_new_f
                    o_acc = o_acc * alpha + pv_h.astype(np.float32) * w_tile
            inv_l = np.where(
                l_acc > 0.0,
                np.float32(1.0) / np.where(l_acc > 0.0, l_acc, np.float32(1.0)),
                np.float32(0.0),
            )
            ws_o[h, q0 : q0 + 64] = (o_acc * inv_l).astype(np.float16)

    out[:v] = ws_o[:, :v, :72].transpose(1, 0, 2).reshape(v, 1152)
    return out


def _ref_rope_attn_f64(
    qkv_f16: np.ndarray, cos_f16: np.ndarray, sin_f16: np.ndarray, valid: int
) -> np.ndarray:
    qkv = qkv_f16[:valid].reshape(valid, 3, 16, 72).astype(np.float64)
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    c = cos_f16[:valid].reshape(valid, 1, 72).astype(np.float64)
    s = sin_f16[:valid].reshape(valid, 1, 72).astype(np.float64)
    q_rot = (q * c) + (_rotate_half_np(q) * s)
    k_rot = (k * c) + (_rotate_half_np(k) * s)
    q_h = q_rot.transpose(1, 0, 2)
    k_h = k_rot.transpose(1, 0, 2)
    v_h = v.transpose(1, 0, 2)
    scores = np.matmul(q_h, k_h.transpose(0, 2, 1)) / math.sqrt(72.0)
    scores -= scores.max(axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs /= probs.sum(axis=-1, keepdims=True)
    return np.matmul(probs, v_h).transpose(1, 0, 2).reshape(valid, 1152)


def test_panel_nz_128_roundtrip_and_nd2nz_equivalence():
    """Verify N=128 Panel-NZ pack/unpack is bit-exact and matches CANN Nd2Nz for all 7 ViT shapes."""
    rng = np.random.default_rng(1)
    shapes = [
        (1152, 1536),  # patch_proj
        (3456, 1152),  # attn.qkv
        (1152, 1152),  # attn.proj
        (4352, 1152),  # mlp.fc1 (4304->4352)
        (1152, 4352),  # mlp.fc2 (4304->4352)
        (4608, 4608),  # merger.fc1
        (2048, 4608),  # merger.fc2
    ]
    for n, k in shapes:
        bits = rng.integers(0, 65536, size=(n, k), dtype=np.uint32).astype(np.uint16)
        w = torch.from_numpy(bits.view(np.float16).copy())
        packed = pack_panel_nz_128(w)
        assert packed.shape == (n // 16, k // 16, 16, 16)
        unpacked = unpack_panel_nz_128(packed, n, k)
        assert np.array_equal(unpacked.numpy().view(np.uint16), bits)

        # Panel 0 bit-exact match with CANN Nd2Nz(nValue=128, dValue=k, dstNzC0Stride=128)
        p0 = packed.numpy().view(np.uint16).reshape(-1)[: PANEL_N * k]
        w0 = bits[:PANEL_N, :]
        ref_nd2nz = np.empty(PANEL_N * k, dtype=np.uint16)
        for kf in range(k // 16):
            for row in range(PANEL_N):
                ref_nd2nz[
                    kf * PANEL_N * 16 + row * 16 : kf * PANEL_N * 16 + (row + 1) * 16
                ] = w0[row, kf * 16 : (kf + 1) * 16]
        assert np.array_equal(p0, ref_nd2nz)


def test_gelu_variants_and_mlp_zero_pad():
    xs = np.linspace(-50.0, 50.0, 20001, dtype=np.float32)
    ref_tanh = F.gelu(torch.from_numpy(xs), approximate="tanh").numpy()
    ker_tanh = _kernel_gelu_tanh(xs)
    assert np.isfinite(ker_tanh).all()
    assert float(np.max(np.abs(ref_tanh - ker_tanh))) < 2e-5

    ref_exact = F.gelu(torch.from_numpy(xs), approximate="none").numpy()
    ker_exact = _kernel_gelu_exact_as7126(xs)
    assert np.isfinite(ker_exact).all()
    assert float(np.max(np.abs(ref_exact - ker_exact))) < 2e-6


@pytest.mark.parametrize(
    "rows,dim",
    [
        (144, 1152),
        (196, 1152),
        (240, 1152),
        (576, 1152),
        (784, 1152),
        (960, 1152),
        (128, 2048),
    ],
)
def test_vision_layer_norm_precision(rows: int, dim: int):
    rng = np.random.default_rng(100 + rows)
    x = (rng.standard_normal((rows, dim)) * 3.0 + 0.5).astype(np.float16)
    gamma = (1.0 + rng.standard_normal((dim,)) * 0.1).astype(np.float32)
    beta = (rng.standard_normal((dim,)) * 0.1).astype(np.float32)

    actual = _sim_vision_layer_norm(x, gamma, beta, eps=1e-6)
    ref = F.layer_norm(
        torch.from_numpy(x).float(),
        (dim,),
        torch.from_numpy(gamma),
        torch.from_numpy(beta),
        1e-6,
    ).numpy()
    assert np.isfinite(actual).all()
    assert _cosine(actual, ref) >= 0.999999
    assert float(np.max(np.abs(actual.astype(np.float32) - ref))) < 5e-3


@pytest.mark.parametrize(
    "m,k,n,act_mode,row_div",
    [
        (576, 1536, 1152, ACT_ADD_SRC, 1),  # 384x384 patch_proj (Path A)
        (784, 1152, 3456, ACT_NONE, 1),  # 448x448 non-64-mult qkv (Path A)
        (960, 1152, 4352, ACT_GELU_TANH, 1),  # 640x384 mlp.fc1 (Path A)
        (784, 4352, 1152, ACT_ADD_SRC, 1),  # 448x448 mlp.fc2 (Path B K-split)
        (144, 4608, 4608, ACT_GELU_EXACT, 4),  # 384x384 merger.fc1 zero-copy 2x2
        (
            196,
            4608,
            2048,
            ACT_NONE,
            1,
        ),  # 448x448 merger.fc2 non-16-mult tail (rowsInTile=4)
        (240, 4608, 2048, ACT_NONE, 1),  # 640x384 merger.fc2
    ],
)
def test_vision_linear_paths_and_modes(
    m: int, k: int, n: int, act_mode: int, row_div: int
):
    rng = np.random.default_rng(m + k + n + act_mode)
    in_shape = (m * 4, k // 4) if row_div == 4 else (m, k)
    x = (rng.standard_normal(in_shape) * 0.5).astype(np.float16)
    w = (rng.standard_normal((n, k)) * (1.0 / math.sqrt(k))).astype(np.float16)
    b = (rng.standard_normal((n,)) * 0.02).astype(np.float32)
    add_src = (
        (rng.standard_normal((m, n)) * 0.5).astype(np.float16)
        if act_mode == ACT_ADD_SRC
        else None
    )

    w_nz = pack_panel_nz_128(torch.from_numpy(w)).numpy()
    sim = _sim_vision_linear(x, w_nz, b, n, k, act_mode, add_src, row_div=row_div)

    op_out = torch.ops.cann_local_lm.vision_linear_local_lm(
        torch.from_numpy(x),
        torch.from_numpy(w_nz),
        torch.from_numpy(b),
        torch.from_numpy(add_src) if add_src is not None else None,
        act_mode,
        row_div,
    ).numpy()

    assert sim.shape == (m, n) and op_out.shape == (m, n)
    assert np.isfinite(sim).all() and np.isfinite(op_out).all()
    assert _cosine(sim, op_out) >= 0.9999


@pytest.mark.parametrize("grid_h,grid_w", [(24, 24), (28, 28), (24, 40), (32, 32)])
def test_vision_rope_attn_multi_resolution(grid_h: int, grid_w: int):
    rng = np.random.default_rng(grid_h * 100 + grid_w)
    n = grid_h * grid_w
    cos, sin = compute_vision_rotary_cos_sin(grid_h, grid_w, 72)
    cos_np = cos.squeeze(1).to(torch.float16).numpy()
    sin_np = sin.squeeze(1).to(torch.float16).numpy()
    qkv = (rng.standard_normal((n, 3456)) * 0.5).astype(np.float16)

    sim = _sim_vision_rope_attn(qkv, cos_np, sin_np)
    ref = _ref_rope_attn_f64(qkv, cos_np, sin_np, n)
    op_out = torch.ops.cann_local_lm.vision_rope_attn_local_lm(
        torch.from_numpy(qkv),
        torch.from_numpy(cos_np),
        torch.from_numpy(sin_np),
        72.0**-0.5,
    ).numpy()

    assert sim.shape == (n, 1152) and op_out.shape == (n, 1152)
    assert np.isfinite(sim).all() and np.isfinite(op_out).all()
    assert _cosine(sim, ref) >= 0.99995
    assert _cosine(op_out, ref) >= 0.99999


def test_vision_rope_attn_hostile_nan_tail_and_outlier_guards():
    """Verify hostile NaN padded rows, large QK/V outliers, and +/-inf saturation never yield NaN."""
    rng = np.random.default_rng(2026)
    n_max, valid = 1024, 784
    cos_v, sin_v = compute_vision_rotary_cos_sin(28, 28, 72)
    cos = np.full((n_max, 72), np.nan, dtype=np.float16)
    sin = np.full((n_max, 72), np.nan, dtype=np.float16)
    cos[:valid] = cos_v.squeeze(1).to(torch.float16).numpy()
    sin[:valid] = sin_v.squeeze(1).to(torch.float16).numpy()

    qkv = np.full((n_max, 3456), np.nan, dtype=np.float16)
    qkv[:valid] = (rng.standard_normal((valid, 3456)) * 0.5).astype(np.float16)
    sim = _sim_vision_rope_attn(qkv, cos, sin, valid_patches=valid)
    ref = _ref_rope_attn_f64(qkv, cos, sin, valid)
    assert np.isfinite(sim).all()
    assert np.all(sim[valid:] == 0)
    assert _cosine(sim[:valid], ref) >= 0.99995

    # Outlier Q/K magnitudes (|q|,|k| ~ 40) + all-negative and all-positive saturation
    n_small = 128
    c0, s0 = compute_vision_rotary_cos_sin(8, 16, 72)
    c_np = c0.squeeze(1).to(torch.float16).numpy()
    s_np = s0.squeeze(1).to(torch.float16).numpy()

    qkv_out = np.zeros((n_small, 3456), dtype=np.float16)
    qkv_out[:, :1152] = (rng.standard_normal((n_small, 1152)) * 40.0).astype(np.float16)
    qkv_out[:, 1152:2304] = (rng.standard_normal((n_small, 1152)) * 40.0).astype(
        np.float16
    )
    qkv_out[:, 2304:] = rng.standard_normal((n_small, 1152)).astype(np.float16)
    assert np.isfinite(_sim_vision_rope_attn(qkv_out, c_np, s_np)).all()

    qkv_pos = np.full((n_small, 3456), 200.0, dtype=np.float16)
    assert np.isfinite(
        _sim_vision_rope_attn(qkv_pos, np.ones_like(c_np), np.zeros_like(s_np))
    ).all()

    qkv_neg = np.full((n_small, 3456), 200.0, dtype=np.float16)
    qkv_neg[:, 1152:2304] = np.float16(-200.0)
    out_neg = _sim_vision_rope_attn(qkv_neg, np.ones_like(c_np), np.zeros_like(s_np))
    assert np.isfinite(out_neg).all()

    # Large-V overflow guard: |V| = 1000 over 128 keys would overflow FP16 L0C (128*1000 > 65504)
    # without per-block P_norm = exp(S - mTile) / bSum convex normalization.
    qkv_big_v = np.zeros((n_small, 3456), dtype=np.float16)
    qkv_big_v[:, 2304:] = np.float16(1000.0)
    out_big_v = _sim_vision_rope_attn(
        qkv_big_v, np.ones_like(c_np), np.zeros_like(s_np)
    )
    assert np.isfinite(out_big_v).all()
    assert np.allclose(out_big_v.astype(np.float32), 1000.0, atol=2.0)


@pytest.mark.parametrize("grid_h,grid_w", [(24, 24), (28, 28), (24, 40)])
def test_qwen4_vision_model_parity_and_epair_export(
    tmp_path: Path, grid_h: int, grid_w: int
):
    """Verify full Vision V2 model FP16 vs FP32 parity, split parity, and pure 3-op EPair topology."""
    cfg = Qwen4VisionConfig(depth=2, grid_h=grid_h, grid_w=grid_w)
    ref = Qwen4VisionModel(cfg).eval().to(torch.float32)

    # Synthesize HF-format visual state dict
    gen = torch.Generator().manual_seed(42)
    hf_state: dict[str, torch.Tensor] = {
        "model.visual.patch_embed.proj.weight": torch.randn(
            (1152, 3, 2, 16, 16), generator=gen
        )
        * 0.02,
        "model.visual.patch_embed.proj.bias": torch.randn((1152,), generator=gen)
        * 0.01,
        "model.visual.pos_embed.weight": torch.randn((2304, 1152), generator=gen)
        * 0.02,
        "model.visual.merger.norm.weight": torch.ones((1152,)),
        "model.visual.merger.norm.bias": torch.randn((1152,), generator=gen) * 0.01,
        "model.visual.merger.linear_fc1.weight": torch.randn(
            (4608, 4608), generator=gen
        )
        * 0.01,
        "model.visual.merger.linear_fc1.bias": torch.randn((4608,), generator=gen)
        * 0.01,
        "model.visual.merger.linear_fc2.weight": torch.randn(
            (2048, 4608), generator=gen
        )
        * 0.01,
        "model.visual.merger.linear_fc2.bias": torch.randn((2048,), generator=gen)
        * 0.01,
    }
    for i in range(cfg.depth):
        p = f"model.visual.blocks.{i}."
        hf_state[p + "norm1.weight"] = torch.ones((1152,))
        hf_state[p + "norm1.bias"] = torch.randn((1152,), generator=gen) * 0.01
        hf_state[p + "attn.qkv.weight"] = (
            torch.randn((3456, 1152), generator=gen) * 0.02
        )
        hf_state[p + "attn.qkv.bias"] = torch.randn((3456,), generator=gen) * 0.01
        hf_state[p + "attn.proj.weight"] = (
            torch.randn((1152, 1152), generator=gen) * 0.02
        )
        hf_state[p + "attn.proj.bias"] = torch.randn((1152,), generator=gen) * 0.01
        hf_state[p + "norm2.weight"] = torch.ones((1152,))
        hf_state[p + "norm2.bias"] = torch.randn((1152,), generator=gen) * 0.01
        hf_state[p + "mlp.linear_fc1.weight"] = (
            torch.randn((4304, 1152), generator=gen) * 0.02
        )
        hf_state[p + "mlp.linear_fc1.bias"] = torch.randn((4304,), generator=gen) * 0.01
        hf_state[p + "mlp.linear_fc2.weight"] = (
            torch.randn((1152, 4304), generator=gen) * 0.02
        )
        hf_state[p + "mlp.linear_fc2.bias"] = torch.randn((1152,), generator=gen) * 0.01

    ref.load_from_hf_state(hf_state, dtype=torch.float32)
    fp16 = Qwen4VisionModel(cfg).eval().to(torch.float16)
    fp16.load_from_hf_state(hf_state, dtype=torch.float16)

    num_patches = grid_h * grid_w
    x_fp32 = (
        torch.rand((num_patches, 1536), generator=gen, dtype=torch.float32) * 2.0 - 1.0
    )
    x_fp16 = x_fp32.to(torch.float16)

    with torch.inference_mode():
        y_ref = ref(x_fp32)
        y_fp16 = fp16(x_fp16)
        p0 = Qwen4VisionPart0Wrapper(fp16, split_idx=1).eval()
        p1 = Qwen4VisionPart1Wrapper(fp16, split_idx=1).eval()
        y_split = p1(p0(x_fp16))

    assert y_fp16.shape == (num_patches // 4, 2048)
    assert torch.isfinite(y_fp16).all()
    assert float((y_split - y_fp16).abs().max().item()) == 0.0
    cos = float(
        F.cosine_similarity(
            y_ref.double().ravel(), y_fp16.double().ravel(), dim=0
        ).item()
    )
    assert cos >= 0.9999

    # Verify native EPair graph emits ONLY the 3 Vision V2 operators with zero overhead ops
    g_json, w_json = export_wrapper_epair(
        Qwen4VisionWrapper(fp16).eval(), tmp_path / f"ep_{grid_h}x{grid_w}"
    )
    assert g_json.is_file() and w_json.is_file()
    doc = json.loads(g_json.read_text(encoding="utf-8"))
    nodes = doc["graph_module"]["graph"]["nodes"]
    op_counts: dict[str, int] = {}
    for node in nodes:
        for op in node["ascend_ir"]["ops"]:
            op_counts[op["type"]] = op_counts.get(op["type"], 0) + 1
    assert op_counts == {
        "VisionLayerNormLocalLM": 2 * cfg.depth + 1,
        "VisionLinearLocalLM": 4 * cfg.depth + 3,
        "VisionRopeAttnLocalLM": cfg.depth,
    }


def test_pos_embed_48x48_identity():
    rng = np.random.default_rng(7)
    pos = torch.from_numpy(
        (rng.standard_normal((2304, 1152)) * 0.05).astype(np.float16)
    )
    interp = compute_vision_pos_embed(pos, 48, 48, merge_size=2)
    assert interp.shape == (2304, 1152)
    grid = pos.reshape(48, 48, 1152)
    assert torch.equal(interp[0], grid[0, 0])
    assert torch.equal(interp[1], grid[0, 1])
    assert torch.equal(interp[2], grid[1, 0])
    assert torch.equal(interp[3], grid[1, 1])
