# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""_a350_converter_patches chunk_gated_delta_rule 图级分解单测。

使用可执行 mock torchair 直接按 GE 算子语义执行 _a350_chunk_gated_delta_rule 构图，
与 modeling_qwen3_5.py 的 torch_chunk_gated_delta_rule / torch_recurrent_gated_delta_rule
做逐元素数值等价性校验，并校验允许算子集、环境覆盖与防错守卫。
"""

import math
import sys
import types

import pytest
import torch
import torch.nn.functional as F

from cann_local_lm.converter.export.ge_converters._a350_converter_patches import (
    _register_a350_cgd_decomposition,
)
from cann_local_lm.models.qwen3_5.modeling_qwen3_5 import (
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)


class _FakeDataType:
    DT_FLOAT = 0
    DT_FLOAT16 = 1
    DT_INT64 = 9
    DT_BF16 = 27
    DT_UNDEFINED = -1


_TORCH_TO_DT = {
    torch.float32: _FakeDataType.DT_FLOAT,
    torch.float16: _FakeDataType.DT_FLOAT16,
    torch.bfloat16: _FakeDataType.DT_BF16,
    torch.int64: _FakeDataType.DT_INT64,
}
_DT_TO_TORCH = {v: k for k, v in _TORCH_TO_DT.items()}

_ALLOWED_OPS = {
    "BatchMatMulV3",
    "MatMulV3",
    "Mul",
    "Muls",
    "Add",
    "Sub",
    "Exp",
    "Neg",
    "Cast",
    "Reshape",
    "Transpose",
    "Slice",
    "ConcatD",
    "Const",
}


class _ExecTensor:
    def __init__(self, data: torch.Tensor):
        self.data = data
        self.dtype = _TORCH_TO_DT.get(data.dtype, _FakeDataType.DT_UNDEFINED)


class _MetaOut:
    def __init__(self, size):
        self.size = list(size)


@pytest.fixture()
def cgd_converter(monkeypatch):
    """注册 _register_a350_cgd_decomposition 并返回 (converter_fn, ops_log)."""
    registered = {}
    ops_log: list[str] = []

    def _rec(op: str, tensor: torch.Tensor) -> _ExecTensor:
        ops_log.append(op)
        return _ExecTensor(tensor)

    def _unwrap(x):
        return x.data if isinstance(x, _ExecTensor) else x

    ge = types.ModuleType("torchair._ge_concrete_graph.ge_apis")

    def _const(val, dtype=None):
        t = val.clone() if isinstance(val, torch.Tensor) else torch.tensor(val)
        if dtype is not None and dtype in _DT_TO_TORCH:
            t = t.to(_DT_TO_TORCH[dtype])
        return _rec("Const", t)

    ge.Const = _const
    ge.Cast = lambda x, dst_type=None: _rec(
        "Cast", _unwrap(x).to(_DT_TO_TORCH[dst_type])
    )
    ge.Reshape = lambda x, dims: _rec(
        "Reshape", _unwrap(x).reshape([int(d) for d in _unwrap(dims).tolist()])
    )
    ge.Transpose = lambda x, perm: _rec(
        "Transpose",
        _unwrap(x).permute([int(d) for d in _unwrap(perm).tolist()]).contiguous(),
    )

    def _slice(x, offsets, size):
        xt = _unwrap(x)
        offs = [int(v) for v in _unwrap(offsets).tolist()]
        szs = [int(v) for v in _unwrap(size).tolist()]
        idx = tuple(slice(o, o + s) for o, s in zip(offs, szs))
        return _rec("Slice", xt[idx].contiguous())

    ge.Slice = _slice
    ge.ConcatD = lambda xs, concat_dim=0, N=None: _rec(
        "ConcatD", torch.cat([_unwrap(t) for t in xs], dim=concat_dim)
    )
    ge.Muls = lambda x, value=1.0: _rec("Muls", _unwrap(x) * float(value))
    ge.Mul = lambda a, b: _rec("Mul", _unwrap(a) * _unwrap(b))
    ge.Add = lambda a, b: _rec("Add", _unwrap(a) + _unwrap(b))
    ge.Sub = lambda a, b: _rec("Sub", _unwrap(a) - _unwrap(b))
    ge.Exp = lambda x: _rec("Exp", torch.exp(_unwrap(x)))
    ge.Neg = lambda x: _rec("Neg", -_unwrap(x))

    class _FakeAttr:
        @staticmethod
        def Bool(v):
            return bool(v)

    def _ge_op(*, op_type, inputs, outputs, attrs=None):
        del outputs
        attrs = attrs or {}
        x1, x2 = _unwrap(inputs["x1"]), _unwrap(inputs["x2"])
        if op_type == "MatMulV3":
            if attrs.get("transpose_x1"):
                x1 = x1.transpose(-1, -2)
            if attrs.get("transpose_x2"):
                x2 = x2.transpose(-1, -2)
            return _rec("MatMulV3", torch.matmul(x1, x2))
        if op_type == "BatchMatMulV3":
            if attrs.get("adj_x1"):
                x1 = x1.transpose(-1, -2)
            if attrs.get("adj_x2"):
                x2 = x2.transpose(-1, -2)
            return _rec("BatchMatMulV3", torch.matmul(x1, x2))
        raise AssertionError(f"unexpected ge_op: {op_type}")

    ta = types.ModuleType("torchair")

    def _register(op):
        def _deco(fn):
            registered[op] = fn
            return fn

        return _deco

    ta.register_fx_node_ge_converter = _register

    gcg = types.ModuleType("torchair._ge_concrete_graph")
    compat_ir = types.ModuleType("torchair._ge_concrete_graph.compat_ir")
    compat_ir.ge_op = _ge_op
    gc = types.ModuleType("torchair._ge_concrete_graph.ge_converter")
    cu = types.ModuleType("torchair._ge_concrete_graph.ge_converter.converter_utils")
    cu.DataType = _FakeDataType
    ta_ge = types.ModuleType("torchair.ge")
    ta_ge.attr = _FakeAttr

    gcg.ge_apis = ge
    gcg.compat_ir = compat_ir
    gcg.ge_converter = gc
    gc.converter_utils = cu
    ta._ge_concrete_graph = gcg
    ta.ge = ta_ge

    for name, mod in {
        "torchair": ta,
        "torchair.ge": ta_ge,
        "torchair._ge_concrete_graph": gcg,
        "torchair._ge_concrete_graph.ge_apis": ge,
        "torchair._ge_concrete_graph.compat_ir": compat_ir,
        "torchair._ge_concrete_graph.ge_converter": gc,
        "torchair._ge_concrete_graph.ge_converter.converter_utils": cu,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    _register_a350_cgd_decomposition()
    fn = registered[torch.ops.cann_local_lm.chunk_gated_delta_rule.default]
    return fn, ops_log


def _make_inputs(
    t_len, nv=4, dk=16, dv=24, *, dtype=torch.float32, zero_state=False, seed=42
):
    gen = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(1, t_len, nv, dk, generator=gen), dim=-1, eps=1e-6).to(
        dtype
    )
    k = F.normalize(torch.randn(1, t_len, nv, dk, generator=gen), dim=-1, eps=1e-6).to(
        dtype
    )
    v = (torch.randn(1, t_len, nv, dv, generator=gen) * 0.5).to(dtype)
    # 贴近真实权重分布: beta 偏近 1, g 严格为负
    beta = torch.sigmoid(torch.randn(1, t_len, nv, generator=gen) + 1.0).to(dtype)
    g = -F.softplus(torch.randn(1, t_len, nv, generator=gen) + 0.5)
    if zero_state:
        init_torch = torch.zeros(1, nv, dk, dv, dtype=dtype)
    else:
        init_torch = (torch.randn(1, nv, dk, dv, generator=gen) * 0.2).to(dtype)
    return q, k, v, beta, g, init_torch


def _run_decomposed(fn, q, k, v, beta, g, init_torch):
    _, t_len, nv, dk = q.shape
    dv = v.shape[-1]
    scale = 1.0 / math.sqrt(dk)
    # CANN THD 输入 + (B, Nv, Dv, Dk) 转置状态布局
    q_t = _ExecTensor(q.reshape(t_len, nv, dk))
    k_t = _ExecTensor(k.reshape(t_len, nv, dk))
    v_t = _ExecTensor(v.reshape(t_len, nv, dv))
    b_t = _ExecTensor(beta.reshape(t_len, nv))
    g_t = _ExecTensor(g.reshape(t_len, nv))
    s_in = _ExecTensor(init_torch.transpose(-1, -2).contiguous())
    mo = [_MetaOut([t_len, nv, dv]), _MetaOut([1, nv, dv, dk])]
    out_e, fs_e = fn(
        q_t,
        k_t,
        v_t,
        beta=b_t,
        initial_state=s_in,
        actual_seq_lengths=_ExecTensor(torch.tensor([t_len], dtype=torch.int32)),
        scale=scale,
        g=g_t,
        meta_outputs=mo,
    )
    return out_e.data.reshape(1, t_len, nv, dv), fs_e.data.transpose(
        -1, -2
    ).contiguous()


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0)
    )


@pytest.mark.parametrize("zero_state", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_decode_single_step_matches_reference(cgd_converter, zero_state, dtype):
    fn, ops_log = cgd_converter
    q, k, v, beta, g, init_torch = _make_inputs(
        1, dtype=dtype, zero_state=zero_state, seed=101
    )
    ref_out, ref_fs = torch_recurrent_gated_delta_rule(
        q, k, v, g, beta, initial_state=init_torch, output_final_state=True
    )
    got_out, got_fs = _run_decomposed(fn, q, k, v, beta, g, init_torch)

    assert got_out.dtype == dtype
    assert got_fs.dtype == dtype
    assert set(ops_log) <= _ALLOWED_OPS
    assert "ChunkGatedDeltaRule" not in ops_log
    assert "Transpose" not in ops_log  # Decode 分支零转置

    tol = 1e-5 if dtype == torch.float32 else 2e-2
    assert (got_out.float() - ref_out.float()).abs().max().item() < tol
    assert (got_fs.float() - ref_fs.float()).abs().max().item() < tol
    assert _cos_sim(got_out, ref_out) > (0.999999 if dtype == torch.float32 else 0.9999)


def test_decode_chained_multistep_matches_reference(cgd_converter):
    fn, _ = cgd_converter
    q, k, v, beta, g, init_torch = _make_inputs(10, dtype=torch.float32, seed=202)
    ref_out, ref_fs = torch_recurrent_gated_delta_rule(
        q, k, v, g, beta, initial_state=init_torch, output_final_state=True
    )
    state = init_torch
    step_outs = []
    for t in range(10):
        o_t, state = _run_decomposed(
            fn,
            q[:, t : t + 1],
            k[:, t : t + 1],
            v[:, t : t + 1],
            beta[:, t : t + 1],
            g[:, t : t + 1],
            state,
        )
        step_outs.append(o_t)
    got_out = torch.cat(step_outs, dim=1)

    assert (got_out - ref_out).abs().max().item() < 1e-5
    assert (state - ref_fs).abs().max().item() < 1e-5
    assert _cos_sim(got_out, ref_out) > 0.999999


@pytest.mark.parametrize("t_len", [16, 40, 64])
@pytest.mark.parametrize("zero_state", [True, False])
def test_prefill_neumann_matches_reference(cgd_converter, t_len, zero_state):
    fn, ops_log = cgd_converter
    q, k, v, beta, g, init_torch = _make_inputs(
        t_len, dtype=torch.float32, zero_state=zero_state, seed=303 + t_len
    )
    ref_out, ref_fs = torch_chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        chunk_size=16,
        initial_state=init_torch,
        output_final_state=True,
    )
    got_out, got_fs = _run_decomposed(fn, q, k, v, beta, g, init_torch)

    assert set(ops_log) <= _ALLOWED_OPS
    assert "ChunkGatedDeltaRule" not in ops_log
    assert (got_out - ref_out).abs().max().item() < 1e-4
    assert (got_fs - ref_fs).abs().max().item() < 1e-4
    assert _cos_sim(got_out, ref_out) > 0.99999
    assert _cos_sim(got_fs, ref_fs) > 0.99999


def test_prefill_bf16_io_and_chunk_env_override(cgd_converter, monkeypatch):
    monkeypatch.setenv("A350_CGDR_CHUNK", "8")
    fn, ops_log = cgd_converter
    q, k, v, beta, g, init_torch = _make_inputs(20, dtype=torch.bfloat16, seed=404)
    ref_out, ref_fs = torch_chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        chunk_size=16,
        initial_state=init_torch,
        output_final_state=True,
    )
    got_out, got_fs = _run_decomposed(fn, q, k, v, beta, g, init_torch)

    assert got_out.dtype == torch.bfloat16
    assert got_fs.dtype == torch.bfloat16
    assert set(ops_log) <= _ALLOWED_OPS
    assert _cos_sim(got_out, ref_out) > 0.9999
    assert _cos_sim(got_fs, ref_fs) > 0.9999


def test_guards_reject_missing_meta_multibatch_and_invalid_chunk(
    cgd_converter, monkeypatch
):
    fn, _ = cgd_converter
    dummy = _ExecTensor(torch.zeros(4, 2, 8))

    with pytest.raises(NotImplementedError, match="static"):
        fn(dummy, dummy, dummy, meta_outputs=None)

    with pytest.raises(NotImplementedError, match="batch_size==1"):
        fn(
            dummy,
            dummy,
            dummy,
            meta_outputs=[_MetaOut([4, 2, 8]), _MetaOut([2, 2, 8, 8])],
        )

    monkeypatch.setenv("A350_CGDR_CHUNK", "0")
    with pytest.raises(ValueError, match="A350_CGDR_CHUNK"):
        fn(
            dummy,
            dummy,
            dummy,
            beta=_ExecTensor(torch.zeros(4, 2)),
            initial_state=_ExecTensor(torch.zeros(1, 2, 8, 8)),
            g=_ExecTensor(torch.zeros(4, 2)),
            meta_outputs=[_MetaOut([4, 2, 8]), _MetaOut([1, 2, 8, 8])],
        )
