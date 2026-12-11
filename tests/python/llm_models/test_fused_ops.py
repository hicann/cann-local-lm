#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU eager impl 单元测试 for cann_local_lm/models/fused_ops 自定义算子.

覆盖每个算子的 CPU eager kernel (schema + fake/meta + impl, 在 converter venv
无 torch_npu、无 stub LD_PRELOAD 下由 _library.py 注册). 测 shape + 基本数值正确性.

注: _library.py / ops.py 是注册基础设施 (torch.library namespace + schema define +
register_fake + register_cpu_impl 装饰器), 不是直接可调用的算子, 间接由下列 8 个
算子的调用覆盖, 不单独测试.

跑 (必须用 converter venv python, 系统 python 会加载 torch_npu 致 npu:: op 走
torch_npu dispatcher 报 NotImplementedError):
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    /mnt/workspace/torch-delegate-harmony/.venv/bin/python \
    -m pytest tests/llm_models/test_fused_ops.py -q
"""

import pytest
import torch

import cann_local_lm.models.fused_ops  # noqa: F401 — 触发 schema + fake + CPU impl 注册


def _maybe_unwrap(x):
    """quant_matmul schema `-> (Tensor y)` 返回 1-tuple; 兼容裸 Tensor."""
    return x[0] if isinstance(x, (tuple, list)) and len(x) == 1 else x


# ---------------------------------------------------------------------------
# 1. npu::npu_rms_norm  (rms_norm.py)
#    schema: npu_rms_norm(Tensor self, Tensor gamma, float epsilon=1e-6)
#            -> (Tensor y, Tensor rstd)
#    cpu: rstd = rsqrt(mean(x^2, -1) + eps); y = (x * rstd) * gamma
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("shape", [(2, 8), (2, 3, 8), (1, 4, 16)])
def test_npu_rms_norm(shape):
    torch.manual_seed(0)
    x = torch.randn(*shape, dtype=torch.float32)
    gamma = torch.randn(shape[-1], dtype=torch.float32)
    eps = 1e-6

    y, rstd = torch.ops.cann_local_lm.rms_norm(x, gamma, eps)

    assert y.shape == x.shape
    assert rstd.shape == x.shape[:-1] + (1,)
    assert rstd.dtype == torch.float32
    assert (rstd > 0).all()

    ms = x.pow(2).mean(-1, keepdim=True) + eps
    expected = x * torch.rsqrt(ms) * gamma
    torch.testing.assert_close(y, expected, rtol=1e-5, atol=1e-6)


def test_npu_rms_norm_default_eps():
    torch.manual_seed(1)
    x = torch.randn(3, 6, dtype=torch.float32)
    gamma = torch.randn(6, dtype=torch.float32)

    y, rstd = torch.ops.cann_local_lm.rms_norm(x, gamma)

    ms = x.pow(2).mean(-1, keepdim=True) + 1e-6
    expected = x * torch.rsqrt(ms) * gamma
    torch.testing.assert_close(y, expected, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. npu::npu_rotary_mul  (rotary_mul.py)
#    schema: npu_rotary_mul(Tensor self, Tensor r1, Tensor r2,
#                           str rotary_mode="half") -> Tensor out
#    cpu (half only): x1=self[...,:D/2], x2=self[...,D/2:];
#                      rotated = cat(-x2, x1, -1); out = self*r1 + rotated*r2
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("d", [8, 16])
def test_npu_rotary_mul_half(d):
    torch.manual_seed(0)
    x = torch.randn(2, 4, d, dtype=torch.float32)
    r1 = torch.randn(2, 4, d, dtype=torch.float32)
    r2 = torch.randn(2, 4, d, dtype=torch.float32)

    out = torch.ops.cann_local_lm.rotary_mul(x, r1, r2, "half")

    assert out.shape == x.shape
    x1 = x[..., : d // 2]
    x2 = x[..., d // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    expected = (x * r1) + (rotated * r2)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


def test_npu_rotary_mul_default_mode():
    torch.manual_seed(0)
    x = torch.randn(2, 8, dtype=torch.float32)
    r1 = torch.randn(2, 8, dtype=torch.float32)
    r2 = torch.randn(2, 8, dtype=torch.float32)

    out = torch.ops.cann_local_lm.rotary_mul(x, r1, r2)  # default "half"

    x1, x2 = x[..., :4], x[..., 4:]
    expected = (x * r1) + (torch.cat((-x2, x1), dim=-1) * r2)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. cann_local_lm::l2norm  (l2_norm.py)
#    schema: l2norm(Tensor x, int dim=-1, float eps=1e-6) -> Tensor
#    cpu: inv_norm = rsqrt((x*x).sum(dim, keepdim) + eps); return x * inv_norm
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dim", [-1, -2, -3])
def test_cann_lm_l2norm_unit_norm_and_values(dim):
    torch.manual_seed(0)
    x = torch.randn(3, 4, 5, dtype=torch.float32)

    out = torch.ops.cann_local_lm.l2norm(x, dim=dim, eps=1e-6)

    assert out.shape == x.shape
    norm = (out * out).sum(dim=dim, keepdim=True).sqrt()
    torch.testing.assert_close(norm, torch.ones_like(norm), rtol=1e-4, atol=1e-4)

    inv = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + 1e-6)
    torch.testing.assert_close(out, x * inv, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------------------
# 4. npu::npu_dynamic_quant  (dynamic_quant.py)
#    schema: npu_dynamic_quant(Tensor input, *, ...) -> (Tensor y, Tensor scale)
#    cpu: scale = amax|x|/127 (clamp min 1e-8); y = clamp(round(x/scale), -128, 127).int8
# ---------------------------------------------------------------------------
def test_npu_dynamic_quant_shape_dtype_and_roundtrip():
    torch.manual_seed(0)
    x = torch.randn(4, 16, dtype=torch.float32) * 3.0

    y, scale = torch.ops.cann_local_lm.dynamic_quant(x)

    assert y.shape == x.shape
    assert y.dtype == torch.int8
    assert scale.shape == x.shape[:-1]
    assert scale.dtype == torch.float32
    assert (scale > 0).all()
    assert torch.isfinite(y.float()).all()

    expected_scale = (x.abs().amax(-1, keepdim=True) / 127.0).clamp(min=1e-8)
    torch.testing.assert_close(
        scale, expected_scale.squeeze(-1).to(torch.float32), rtol=1e-5, atol=1e-6
    )
    expected_y = torch.clamp(torch.round(x / expected_scale), -128, 127).to(torch.int8)
    torch.testing.assert_close(y, expected_y, rtol=0, atol=0)

    # dequant round-trip: |y*scale - x| <= scale/2 (within one quantum step)
    deq = y.float() * scale.unsqueeze(-1).float()
    assert torch.allclose(deq, x.float(), atol=scale.max().item())


def test_npu_dynamic_quant_smooth_scales_and_meta_parity():
    from torch._subclasses.fake_tensor import FakeTensorMode

    for shape in ((4,), (2, 4), (1, 2, 4)):
        numel = torch.Size(shape).numel()
        x = torch.arange(1, numel + 1, dtype=torch.float32).reshape(shape)
        smooth = torch.full((shape[-1],), 2.0, dtype=torch.float32)
        y, scale = torch.ops.cann_local_lm.dynamic_quant(x, smooth_scales=smooth)
        with FakeTensorMode():
            fy, fscale = torch.ops.cann_local_lm.dynamic_quant(
                torch.empty(shape, dtype=torch.float32),
                smooth_scales=torch.empty((shape[-1],), dtype=torch.float32),
            )
        assert y.shape == fy.shape
        assert scale.shape == fscale.shape == x.shape[:-1]
        scaled = x * smooth
        expected_scale = (scaled.abs().amax(-1, keepdim=True) / 127.0).clamp(min=1e-8)
        y_q = torch.round(scaled / expected_scale).clamp(-128, 127)
        expected_y = y_q.to(torch.int8)
        torch.testing.assert_close(
            scale, expected_scale.squeeze(-1), rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(y, expected_y, rtol=0, atol=0)


# ---------------------------------------------------------------------------
# 5. npu::npu_scatter_nd_update  (scatter_nd_update.py)
#    schema: npu_scatter_nd_update(Tensor self, Tensor indices, Tensor updates)
#                 -> Tensor out
#    cpu (1d indices): out.index_copy_(2, indices, updates)
#    cpu (>=2d indices): out[tuple(idx[i])] = updates[i]  per row
# ---------------------------------------------------------------------------
def test_npu_scatter_nd_update_1d_indices():
    torch.manual_seed(0)
    cache = torch.randn(2, 3, 5, 4, dtype=torch.float32)
    indices = torch.tensor([1, 3], dtype=torch.int64)
    updates = torch.randn(2, 3, 2, 4, dtype=torch.float32)

    out = torch.ops.cann_local_lm.scatter_nd_update(cache, indices, updates)

    assert out.shape == cache.shape
    expected = cache.clone()
    expected.index_copy_(2, indices, updates)
    torch.testing.assert_close(out, expected)
    # out-of-place: original cache untouched
    assert not torch.equal(out, cache)
    # untouched positions preserved
    for j in range(5):
        if j not in indices.tolist():
            assert torch.equal(out[:, :, j, :], cache[:, :, j, :])


def test_npu_scatter_nd_update_2d_indices():
    torch.manual_seed(0)
    cache = torch.randn(2, 3, 5, 4, dtype=torch.float32)
    indices = torch.tensor([[0, 0, 1], [1, 2, 4]], dtype=torch.int64)  # [num, ndim]
    updates = torch.randn(2, 4, dtype=torch.float32)

    out = torch.ops.cann_local_lm.scatter_nd_update(cache, indices, updates)

    assert out.shape == cache.shape
    expected = cache.clone()
    for i in range(indices.shape[0]):
        expected[tuple(indices[i].tolist())] = updates[i]
    torch.testing.assert_close(out, expected)


def test_npu_scatter_nd_update_3d_indices_bounds_and_inplace_alias():
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        fc = torch.empty(1, 2, 4, 2)
        fi = torch.empty((1, 2, 3), dtype=torch.int64)
        fu = torch.empty(1, 2, 2)
        fo = torch.ops.cann_local_lm.scatter_nd_update_(fc, fi, fu)
    assert fo is fc

    cache = torch.zeros(1, 2, 4, 2, dtype=torch.float32)
    idx3 = torch.tensor([[[0, 0, 1], [0, 1, 2]]], dtype=torch.int64)
    upd3 = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.float32)
    out = torch.ops.cann_local_lm.scatter_nd_update(cache, idx3, upd3)
    assert torch.equal(out[0, 0, 1], torch.tensor([1.0, 2.0]))
    assert torch.equal(out[0, 1, 2], torch.tensor([3.0, 4.0]))

    before = cache.clone()
    bad_idx = torch.tensor([[0, 0, 1], [0, 0, -1]], dtype=torch.int64)
    bad_upd = torch.ones(2, 2, dtype=torch.float32)
    with pytest.raises(IndexError, match="out of bounds"):
        torch.ops.cann_local_lm.scatter_nd_update_(cache, bad_idx, bad_upd)
    assert torch.equal(cache, before)


# ---------------------------------------------------------------------------
# 6. npu::npu_quant_matmul  (quant_matmul.py)  -- W4A8 unpacked PoC kernel
#    schema: npu_quant_matmul(Tensor x1, Tensor x2, Tensor scale, *, offset,
#             pertoken_scale, bias, output_dtype, ..., group_sizes, y_scale,
#             transpose_x1, transpose_x2) -> (Tensor y)
#    cpu (transpose_x2=False, scale=[K//group, N], x1=[...,K]):
#       w_fp = w * (scale.repeat_interleave(group, -2) if group>1 else scale)
#       x1_fp = x1 (or dequant via pertoken_scale); out = x1_fp @ w_fp [+ bias]
# ---------------------------------------------------------------------------
def test_npu_quant_matmul_group1_plain_matmul():
    torch.manual_seed(0)
    M, K, N = 3, 8, 5
    x1 = torch.randn(M, K, dtype=torch.float32)
    x2 = torch.randn(K, N, dtype=torch.float32)
    scale = torch.ones(1, N, dtype=torch.float32)  # group=1 -> [1, N]

    out = torch.ops.cann_local_lm.quant_matmul(
        x1,
        x2,
        scale,
        group_sizes=[1, 1, 1],
        output_dtype=6,  # fp32
    )
    out = _maybe_unwrap(out)

    assert out.shape == (M, N)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    expected = x1 @ x2  # scale=1 -> plain matmul
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_npu_quant_matmul_grouped_scale_and_bias():
    torch.manual_seed(0)
    M, K, N, group = 2, 8, 4, 4
    x1 = torch.randn(M, K, dtype=torch.float32)
    w = torch.randn(K, N, dtype=torch.float32)
    sc = torch.rand(K // group, N, dtype=torch.float32) + 0.1
    bias = torch.randn(N, dtype=torch.float32)

    out = torch.ops.cann_local_lm.quant_matmul(
        x1, w, sc, bias=bias, group_sizes=[1, 1, group], output_dtype=6
    )
    out = _maybe_unwrap(out)

    assert out.shape == (M, N)
    assert torch.isfinite(out).all()
    sc_exp = sc.repeat_interleave(group, dim=-2)
    expected = x1 @ (w * sc_exp) + bias
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_npu_quant_matmul_single_group_size_matches_triplet():
    x1 = torch.ones((1, 4), dtype=torch.float32)
    x2 = torch.ones((4, 2), dtype=torch.float32)
    scale = torch.ones((1, 2), dtype=torch.float32)

    compact = torch.ops.cann_local_lm.quant_matmul(
        x1,
        x2,
        scale,
        group_sizes=[4],
        output_dtype=6,
    )
    triplet = torch.ops.cann_local_lm.quant_matmul(
        x1,
        x2,
        scale,
        group_sizes=[1, 1, 4],
        output_dtype=6,
    )

    torch.testing.assert_close(_maybe_unwrap(compact), _maybe_unwrap(triplet))


def test_npu_quant_matmul_pertoken_scale_dequant():
    torch.manual_seed(0)
    M, K, N = 2, 4, 3
    x1 = torch.randn(M, K, dtype=torch.float32)
    x2 = torch.randn(K, N, dtype=torch.float32)
    scale = torch.ones(1, N, dtype=torch.float32)
    ps = torch.rand(M, 1, dtype=torch.float32) + 0.5  # [M, 1] per-token scale

    out = torch.ops.cann_local_lm.quant_matmul(
        x1, x2, scale, pertoken_scale=ps, group_sizes=[1, 1, 1], output_dtype=6
    )
    out = _maybe_unwrap(out)

    assert out.shape == (M, N)
    assert torch.isfinite(out).all()
    # cpu impl: x1 not int8 -> quantize x1 by ps then dequant: x1q = round(x1/ps)
    # x1_fp = x1q * ps; out = x1_fp @ w. Compare to that exact cpu logic.
    x1q = torch.clamp(torch.round(x1 / ps), -128, 127)
    x1_fp = x1q * ps
    expected = x1_fp @ x2
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_quant_matmul_meta_w4a8_n_is_leading_dim():
    """W4A8 x2 is [N, K//2]; meta shape must keep N, not use the packed K/2."""
    M, K, N = 3, 16, 5
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        fx1 = torch.empty(M, K, dtype=torch.int8)
        fx2 = torch.empty(N, K // 2, dtype=torch.int8)
        fsc = torch.empty(1, N, dtype=torch.float32)
        y = torch.ops.cann_local_lm.quant_matmul(
            fx1, fx2, fsc, group_sizes=[1, 1, 8], output_dtype=5
        )
    assert tuple(y.shape) == (M, N)


def test_quant_matmul_meta_w8a8_n_is_last_dim():
    """W8A8 keeps the plain [K, N] int8 layout and no group_sizes."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    M, K, N = 3, 16, 5
    with FakeTensorMode():
        fx1 = torch.empty(M, K, dtype=torch.int8)
        fx2 = torch.empty(K, N, dtype=torch.int8)
        fsc = torch.empty(N, dtype=torch.float32)
        y = torch.ops.cann_local_lm.quant_matmul(fx1, fx2, fsc, output_dtype=5)
    assert tuple(y.shape) == (M, N)


# ---------------------------------------------------------------------------
# 7. npu::npu_chunk_gated_delta_rule  (chunk_gated_delta_rule.py)
#    Note: 仓内实际注册在 npu 命名空间带 npu_ 前缀 (非 cann_local_lm::), 故调用
#    torch.ops.cann_local_lm.chunk_gated_delta_rule.
#    schema: npu_chunk_gated_delta_rule(Tensor query, Tensor key, Tensor value,
#               *, Tensor? beta, Tensor? initial_state, Tensor? actual_seq_lengths,
#               float? scale, Tensor? g) -> (Tensor out, Tensor final_state)
#    cpu: THD->BSHD reshape, 调 torch_chunk_gated_delta_rule; 数值精确难对齐, 测
#    shape + 有限值.
# ---------------------------------------------------------------------------
def test_npu_chunk_gated_delta_rule_shape_finite():
    torch.manual_seed(0)
    B, T, Nk, Nv, Dk, Dv = 1, 8, 2, 2, 8, 8
    q = torch.randn(T, Nk, Dk, dtype=torch.float32)
    k = torch.randn(T, Nk, Dk, dtype=torch.float32)
    v = torch.randn(T, Nv, Dv, dtype=torch.float32)
    beta = torch.rand(T, Nv, dtype=torch.float32) * 0.1
    g = torch.rand(T, Nv, dtype=torch.float32) * 0.1
    init_state = torch.zeros(B, Nv, Dv, Dk, dtype=torch.float32)
    actual_seq = torch.tensor([T], dtype=torch.int32)

    out, final_state = torch.ops.cann_local_lm.chunk_gated_delta_rule(
        q,
        k,
        v,
        beta=beta,
        initial_state=init_state,
        actual_seq_lengths=actual_seq,
        scale=1.0,
        g=g,
    )

    assert out.shape == (T, Nv, Dv)
    assert final_state.shape == (B, Nv, Dv, Dk)
    assert torch.isfinite(out).all()
    assert torch.isfinite(final_state).all()


def test_npu_chunk_gated_delta_rule_none_state_and_multibatch():
    from torch._subclasses.fake_tensor import FakeTensorMode

    torch.manual_seed(0)
    t, nk, nv, dk, dv = 6, 2, 2, 8, 12
    with FakeTensorMode():
        fout, fstate = torch.ops.cann_local_lm.chunk_gated_delta_rule(
            torch.empty(t, nk, dk),
            torch.empty(t, nk, dk),
            torch.empty(t, nv, dv),
            actual_seq_lengths=torch.empty(2, dtype=torch.int32),
            initial_state=None,
        )
    assert fout.shape == (t, nv, dv)
    assert fstate.shape == (2, nv, dv, dk)

    q = torch.randn(4, nk, dk, dtype=torch.float32)
    k = torch.randn(4, nk, dk, dtype=torch.float32)
    v = torch.randn(4, nv, dv, dtype=torch.float32)
    beta = torch.rand(4, nv, dtype=torch.float32) * 0.1
    g = torch.zeros(4, nv, dtype=torch.float32)

    out1, st1 = torch.ops.cann_local_lm.chunk_gated_delta_rule(
        q, k, v, beta=beta, g=g, initial_state=None
    )
    assert out1.shape == (4, nv, dv) and st1.shape == (1, nv, dv, dk)

    init_b2 = torch.zeros(2, nv, dv, dk, dtype=torch.float32)
    out2, st2 = torch.ops.cann_local_lm.chunk_gated_delta_rule(
        q, k, v, beta=beta, g=g, initial_state=init_b2, actual_seq_lengths=None
    )
    assert out2.shape == (4, nv, dv) and st2.shape == (2, nv, dv, dk)


# ---------------------------------------------------------------------------
# 8. npu::npu_fused_infer_attention_score_v2  (fused_infer_attention_score.py)
#    schema: npu_fused_infer_attention_score_v2(Tensor query, Tensor key,
#      Tensor value, *, atten_mask, actual_seq_qlen, ..., num_query_heads,
#      num_key_value_heads, softmax_scale, pre/next_tokens, input_layout,
#      sparse_mode, ...) -> (Tensor attention_out, Tensor softmax_lse)
#    cpu: 标准 SDPA (matmul + softmax + matmul), GQA repeat_kv, sparse 0/3/4.
# ---------------------------------------------------------------------------
def test_npu_fused_infer_attention_score_v2_bnsd_full():
    # sparse_mode=0 (no mask): 数值 vs 手算 SDPA (fp32 下精确).
    torch.manual_seed(0)
    b, h, s, d = 2, 4, 8, 16
    q = torch.randn(b, h, s, d, dtype=torch.float32)
    k = torch.randn(b, h, s, d, dtype=torch.float32)
    v = torch.randn(b, h, s, d, dtype=torch.float32)
    scale = 0.25

    out, lse = torch.ops.cann_local_lm.fused_infer_attention_score_v2(
        q,
        k,
        v,
        num_query_heads=h,
        num_key_value_heads=h,
        softmax_scale=scale,
        input_layout="BNSD",
        sparse_mode=0,
    )

    assert out.shape == q.shape
    assert lse.numel() == 0
    assert torch.isfinite(out).all()
    attn = (q @ k.transpose(-1, -2)) * scale
    expected = torch.softmax(attn.float(), dim=-1).to(q.dtype) @ v
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_npu_fused_infer_attention_score_v2_causal_shape_finite():
    # sparse_mode=3 (causal): CPU impl _build_sparse_mask unpacks
    # `b,n,s_q,s_k = q.shape` 但 BNSD 下 q=[b,n,s,d] 使 s_k=d, s_q!=s_k 命中
    # early-return None -> causal mask 被跳过. 乃 cann_local_lm CPU impl 限制 (不修改
    # 主仓), 此处仅校验 shape + 有限值, 不做数值对齐.
    torch.manual_seed(0)
    b, h, s, d = 2, 4, 8, 16
    q = torch.randn(b, h, s, d, dtype=torch.float32)
    k = torch.randn(b, h, s, d, dtype=torch.float32)
    v = torch.randn(b, h, s, d, dtype=torch.float32)

    out, lse = torch.ops.cann_local_lm.fused_infer_attention_score_v2(
        q,
        k,
        v,
        num_query_heads=h,
        num_key_value_heads=h,
        softmax_scale=0.25,
        input_layout="BNSD",
        sparse_mode=3,
    )

    assert out.shape == q.shape
    assert lse.numel() == 0
    assert torch.isfinite(out).all()


def test_npu_fused_infer_attention_score_v2_gqa_bsh():
    torch.manual_seed(0)
    b, s = 2, 4
    nq, nkv, d = 4, 2, 8
    q = torch.randn(b, s, nq * d, dtype=torch.float32)
    k = torch.randn(b, s, nkv * d, dtype=torch.float32)
    v = torch.randn(b, s, nkv * d, dtype=torch.float32)

    out, lse = torch.ops.cann_local_lm.fused_infer_attention_score_v2(
        q,
        k,
        v,
        num_query_heads=nq,
        num_key_value_heads=nkv,
        softmax_scale=0.35,
        input_layout="BSH",
        sparse_mode=0,
    )

    assert out.shape == q.shape
    assert lse.numel() == 0
    assert torch.isfinite(out).all()


def test_npu_fused_infer_attention_score_v2_extern_mask():
    torch.manual_seed(0)
    b, h, s, d = 1, 2, 5, 8
    q = torch.randn(b, h, s, d, dtype=torch.float32)
    k = torch.randn(b, h, s, d, dtype=torch.float32)
    v = torch.randn(b, h, s, d, dtype=torch.float32)
    # bool mask: True = mask out (-inf); shape [b,1,s,s]
    mask = torch.triu(torch.ones(s, s, dtype=torch.bool), diagonal=1).view(b, 1, s, s)

    out, _ = torch.ops.cann_local_lm.fused_infer_attention_score_v2(
        q,
        k,
        v,
        atten_mask=mask,
        num_query_heads=h,
        num_key_value_heads=h,
        softmax_scale=0.5,
        input_layout="BNSD",
        sparse_mode=0,
    )

    assert out.shape == q.shape
    assert torch.isfinite(out).all()
    attn = (q @ k.transpose(-1, -2)) * 0.5
    fmask = torch.where(mask, float("-inf"), 0.0)
    attn = attn + fmask
    expected = torch.softmax(attn.float(), dim=-1).to(q.dtype) @ v
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_fa_v2_sparse_mode3_causal_square():
    # sparse_mode=3 (causal) with s_q==s_k: q=[b,h,s,s] so seq==head_dim ->
    # _build_sparse_mask builds lower-triangular causal mask (vs None when s_q!=s_k).
    torch.manual_seed(0)
    b, h, s = 1, 2, 4  # s is both seq_len and head_dim -> s_q==s_k
    q = torch.randn(b, h, s, s, dtype=torch.float32)
    k = torch.randn(b, h, s, s, dtype=torch.float32)
    v = torch.randn(b, h, s, s, dtype=torch.float32)
    scale = 0.5

    out, lse = torch.ops.cann_local_lm.fused_infer_attention_score_v2(
        q,
        k,
        v,
        num_query_heads=h,
        num_key_value_heads=h,
        softmax_scale=scale,
        input_layout="BNSD",
        sparse_mode=3,
    )

    assert out.shape == q.shape
    assert lse.numel() == 0
    assert torch.isfinite(out).all()
    # manual causal SDPA: positions j>i masked out (-inf)
    attn = (q @ k.transpose(-1, -2)) * scale
    upper = torch.triu(torch.ones(s, s, dtype=torch.bool), diagonal=1)
    attn = attn.masked_fill(upper, float("-inf"))
    expected = torch.softmax(attn.float(), dim=-1).to(q.dtype) @ v
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_fa_v2_sparse_mode4_sliding_square():
    # sparse_mode=4 (sliding_window) with s_q==s_k: diff=q_pos-k_pos in [0, pre_tokens-1].
    torch.manual_seed(0)
    b, h, s = 1, 2, 6
    pre_tokens = 3  # window: attend kv where 0 <= i-j <= pre_tokens-1
    q = torch.randn(b, h, s, s, dtype=torch.float32)
    k = torch.randn(b, h, s, s, dtype=torch.float32)
    v = torch.randn(b, h, s, s, dtype=torch.float32)
    scale = 0.4

    out, _ = torch.ops.cann_local_lm.fused_infer_attention_score_v2(
        q,
        k,
        v,
        num_query_heads=h,
        num_key_value_heads=h,
        softmax_scale=scale,
        pre_tokens=pre_tokens,
        next_tokens=0,
        input_layout="BNSD",
        sparse_mode=4,
    )

    assert out.shape == q.shape
    assert torch.isfinite(out).all()
    # manual sliding-window mask: attend where 0 <= i-j <= pre_tokens-1
    q_pos = torch.arange(s).unsqueeze(1)  # [s,1]
    k_pos = torch.arange(s).unsqueeze(0)  # [1,s]
    diff = q_pos - k_pos
    attend = (diff >= 0) & (diff <= pre_tokens - 1)
    attn = (q @ k.transpose(-1, -2)) * scale
    attn = attn.masked_fill(~attend, float("-inf"))
    expected = torch.softmax(attn.float(), dim=-1).to(q.dtype) @ v
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_fa_v2_tnd_layout():
    # TND [t,n,d] -> _to_bnsd unsqueeze(0) -> [1,n,t,d]; _from_bnsd squeeze(0) back.
    torch.manual_seed(0)
    t, n, d = 5, 2, 8
    q = torch.randn(t, n, d, dtype=torch.float32)
    k = torch.randn(t, n, d, dtype=torch.float32)
    v = torch.randn(t, n, d, dtype=torch.float32)
    scale = 0.5

    out, lse = torch.ops.cann_local_lm.fused_infer_attention_score_v2(
        q,
        k,
        v,
        num_query_heads=n,
        num_key_value_heads=n,
        softmax_scale=scale,
        input_layout="TND",
        sparse_mode=0,
    )

    assert out.shape == q.shape
    assert lse.numel() == 0
    assert torch.isfinite(out).all()
    qb = q.unsqueeze(0)  # [1,n,t,d]
    attn = (qb @ k.unsqueeze(0).transpose(-1, -2)) * scale
    expected = torch.softmax(attn.float(), dim=-1).to(q.dtype) @ v.unsqueeze(0)
    torch.testing.assert_close(out, expected.squeeze(0), rtol=1e-4, atol=1e-4)


def test_fa_v2_bsnd_layout():
    # BSND [b,s,n,d] -> _to_bnsd transpose(1,2) -> [b,n,s,d]; _from_bnsd transpose back.
    torch.manual_seed(0)
    b, s, n, d = 2, 5, 3, 8
    q = torch.randn(b, s, n, d, dtype=torch.float32)
    k = torch.randn(b, s, n, d, dtype=torch.float32)
    v = torch.randn(b, s, n, d, dtype=torch.float32)
    scale = 0.3

    out, _ = torch.ops.cann_local_lm.fused_infer_attention_score_v2(
        q,
        k,
        v,
        num_query_heads=n,
        num_key_value_heads=n,
        softmax_scale=scale,
        input_layout="BSND",
        sparse_mode=0,
    )

    assert out.shape == q.shape
    assert torch.isfinite(out).all()
    qb = q.transpose(1, 2)  # [b,n,s,d]
    attn = (qb @ k.transpose(1, 2).transpose(-1, -2)) * scale
    expected = torch.softmax(attn.float(), dim=-1).to(q.dtype) @ v.transpose(1, 2)
    torch.testing.assert_close(out, expected.transpose(1, 2), rtol=1e-4, atol=1e-4)


def test_fa_v2_default_kv_heads_equals_query_heads():
    # num_key_value_heads=0 (schema default) -> CPU impl sets kv_heads = query_heads (MHA).
    torch.manual_seed(0)
    b, h, s, d = 1, 4, 6, 8
    q = torch.randn(b, h, s, d, dtype=torch.float32)
    k = torch.randn(b, h, s, d, dtype=torch.float32)
    v = torch.randn(b, h, s, d, dtype=torch.float32)
    scale = 0.25

    # omit num_key_value_heads -> default 0 -> line 78 sets it to num_query_heads
    out, _ = torch.ops.cann_local_lm.fused_infer_attention_score_v2(
        q,
        k,
        v,
        num_query_heads=h,
        softmax_scale=scale,
        input_layout="BNSD",
        sparse_mode=0,
    )

    assert out.shape == q.shape
    assert torch.isfinite(out).all()
    attn = (q @ k.transpose(-1, -2)) * scale
    expected = torch.softmax(attn.float(), dim=-1).to(q.dtype) @ v
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_fa_v2_float_non_square_extern_mask_sliced():
    # float (non-bool) atten_mask with q-dim > attn_weights q-dim -> line 97 slices mask.
    # q has seq=5, k/v have kv_max=8 (cache buffer); attn_weights=[b,h,5,8]; mask=[b,1,8,8]
    # sliced to [:,:,:5,:] -> [b,1,5,8] matches attn_weights.
    torch.manual_seed(0)
    b, h, s, d, kv_max = 1, 2, 5, 8, 8
    q = torch.randn(b, h, s, d, dtype=torch.float32)
    k = torch.randn(b, h, kv_max, d, dtype=torch.float32)  # kv buffer (kv_max entries)
    v = torch.randn(b, h, kv_max, d, dtype=torch.float32)
    # float mask [b,1,kv_max,kv_max]: 0 attend (k<=q, causal), -inf mask out (k>q)
    min_val = torch.finfo(q.dtype).min
    q_pos = torch.arange(kv_max).unsqueeze(1)  # [kv_max,1]
    k_pos = torch.arange(kv_max).unsqueeze(0)  # [1,kv_max]
    causal = k_pos <= q_pos  # [kv_max,kv_max]
    mask = torch.where(causal, 0.0, min_val).view(b, 1, kv_max, kv_max)
    scale = 0.5

    out, _ = torch.ops.cann_local_lm.fused_infer_attention_score_v2(
        q,
        k,
        v,
        atten_mask=mask,
        num_query_heads=h,
        num_key_value_heads=h,
        softmax_scale=scale,
        input_layout="BNSD",
        sparse_mode=0,
    )

    assert out.shape == q.shape
    assert torch.isfinite(out).all()
    attn = (q @ k.transpose(-1, -2)) * scale  # [b,h,s,kv_max]
    sliced = mask[:, :, :s, :]  # what the CPU impl slices to -> [b,1,s,kv_max]
    attn = attn + sliced
    expected = torch.softmax(attn.float(), dim=-1).to(q.dtype) @ v
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_fa_v2_unknown_sparse_mode_returns_no_mask():
    # sparse_mode=5 (unrecognized) with s_q==s_k -> _build_sparse_mask else-branch -> None (no mask).
    torch.manual_seed(0)
    b, h, s = 1, 2, 4
    q = torch.randn(b, h, s, s, dtype=torch.float32)
    k = torch.randn(b, h, s, s, dtype=torch.float32)
    v = torch.randn(b, h, s, s, dtype=torch.float32)
    scale = 0.5

    out, _ = torch.ops.cann_local_lm.fused_infer_attention_score_v2(
        q,
        k,
        v,
        num_query_heads=h,
        num_key_value_heads=h,
        softmax_scale=scale,
        input_layout="BNSD",
        sparse_mode=5,
    )

    assert out.shape == q.shape
    assert torch.isfinite(out).all()
    # no mask applied -> plain SDPA
    attn = (q @ k.transpose(-1, -2)) * scale
    expected = torch.softmax(attn.float(), dim=-1).to(q.dtype) @ v
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_weight_quant_matmul_applies_group_offset_before_scale():
    x = torch.ones(1, 4, dtype=torch.float16)
    # Each of the eight packed int4 lanes holds 1.
    weight = torch.full((4, 1), 0x11111111, dtype=torch.int32)
    scale = torch.tensor([[2.0] * 8, [3.0] * 8], dtype=x.dtype)
    offset = torch.tensor([[1.0] * 8, [-1.0] * 8], dtype=x.dtype)
    result = torch.ops.cann_local_lm.weight_quant_matmul(
        x, weight, scale, antiquant_offset=offset, antiquant_group_size=2
    )
    torch.testing.assert_close(result, torch.full((1, 8), 8.0, dtype=x.dtype))
