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

"""Ascend350 (Ascend350*) GE converter patches.

``target_soc`` 命中 ``is_ascend_edge`` 时由 ``ge_converter.py`` 加载
（``A350_CONVERTER_PATCHES=1`` 可 force-on），last-write-wins 覆盖：

1. aten.mm/matmul/bmm -> MatMulV3/BatchMatMulV3（ascend350 无 plain MatMul kernel，同 Kirin）
2. l2norm bf16 -> Cast(fp32) 包裹（ascend350 的 L2Normalize 无 bf16，同 A5，共用其实现）

其余算子 ascend350 覆盖比 kirinx90 全（concat_v2/strided_slice_v2/tensor_move/
muls/conv2d_v2 均有 aicore kernel），Kirin 的 slice/cat/conv/scatter 改写不引入。

3. cann_local_lm::chunk_gated_delta_rule -> 基础算子图级分解（方案一，无 ops-transformer
   依赖；ops-transformer#9400 未提供 ascend350 的 ChunkGatedDeltaRule kernel）：
   - Decode (T==1)：CANN 状态布局 (Nv,Dv,Dk) 单步递推，2 次 BatchMatMulV3 + elementwise；
   - Prefill (T>1)：Neumann 矩阵倍增 (I-A)^{-1} = prod(I+A^{2^j}) 替代逐行 for 循环
     （子块内数学精确等价），cumsum→U_ones 矩阵乘、tril().exp().tril()→
     L_incl 静态掩码、masked_fill→L_strict 掩码；全程 fp32（350 BatchMatMulV3/Exp/MatMulV3
     均有 fp32 ND kernel），输出 cast 回输入 dtype。OM 输入输出签名与融合算子 100% 一致。
     子块取 16（A350_CGDR_CHUNK 可调）：真实权重分布下 C=64 的 Neumann 中间量峰值 ~7e7
     会灾难性抵消（fp32 cos≈0.17）/fp16 溢出 NaN，C=16 窗口内幂次有界、fp32 误差 ~1e-7。
   待 ops-transformer#9400 合入后删除本条注册即可回切融合算子。
"""

import math
import os

import torch


def register_a350_patches() -> None:
    from torchair import register_fx_node_ge_converter
    from torchair._ge_concrete_graph.compat_ir import ge_op
    from torchair._ge_concrete_graph.ge_converter.converter_utils import (
        DataType,
        Tensor,
        TensorSpec,
        dtype_promote,
    )
    from torchair.ge import attr

    from ._a5_converter_patches import register_l2norm_bf16_cast_patch

    def _matmul_v3(x1, x2):
        return ge_op(
            op_type="MatMulV3",
            inputs={"x1": x1, "x2": x2},
            outputs=["y"],
            attrs={
                "transpose_x1": attr.Bool(False),
                "transpose_x2": attr.Bool(False),
            },
        )

    def _batch_matmul_v3(x1, x2):
        return ge_op(
            op_type="BatchMatMulV3",
            inputs={"x1": x1, "x2": x2},
            outputs=["y"],
            attrs={
                "adj_x1": attr.Bool(False),
                "adj_x2": attr.Bool(False),
            },
        )

    # ── 1. MatMul -> MatMulV3 (ascend350 无 plain MatMul kernel) ──────
    @register_fx_node_ge_converter(torch.ops.aten.mm.default)
    def _a350_aten_mm(self: Tensor, mat2: Tensor, meta_outputs: TensorSpec = None):
        if self.dtype == DataType.DT_INT8 or mat2.dtype == DataType.DT_INT8:
            raise RuntimeError(
                "aten.mm default ge_converter is not support int8 dtype!"
            )
        self, mat2 = dtype_promote(self, mat2, target_dtype=meta_outputs.dtype)
        return _matmul_v3(self, mat2)

    @register_fx_node_ge_converter(torch.ops.aten.matmul.default)
    def _a350_aten_matmul(self: Tensor, other: Tensor, meta_outputs: TensorSpec = None):
        if self.dtype == DataType.DT_INT8 or other.dtype == DataType.DT_INT8:
            raise RuntimeError(
                "aten.matmul default ge_converter is not support int8 dtype!"
            )
        if self.rank >= 3 or other.rank >= 3:
            self, other = dtype_promote(self, other, target_dtype=meta_outputs.dtype)
            return _batch_matmul_v3(self, other)
        self, other = dtype_promote(self, other, target_dtype=meta_outputs.dtype)
        return _matmul_v3(self, other)

    @register_fx_node_ge_converter(torch.ops.aten.bmm.default)
    def _a350_aten_bmm(self: Tensor, mat2: Tensor, meta_outputs: TensorSpec = None):
        if self.dtype == DataType.DT_INT8 or mat2.dtype == DataType.DT_INT8:
            raise RuntimeError(
                "aten.bmm default ge_converter is not support int8 dtype!"
            )
        self, mat2 = dtype_promote(self, mat2, target_dtype=meta_outputs.dtype)
        return _batch_matmul_v3(self, mat2)

    # ── 2. L2Normalize bf16 (与 A5 共用实现) ──────────────────────────
    register_l2norm_bf16_cast_patch()

    # ── 3. chunk_gated_delta_rule -> 基础算子分解 (方案一) ─────────────
    _register_a350_cgd_decomposition()


def _register_a350_cgd_decomposition() -> None:
    """cann_local_lm::chunk_gated_delta_rule 图级分解 (ascend350 无融合 kernel).

    见模块 docstring 第 3 条。实现与 CPU 参考实现 (step1 数学等价单测) 逐式对应;
    接口契约零改动 (THD 输入 + CANN 状态布局 (B,Nv,Dv,Dk)), OM 签名与融合算子一致。
    仅依赖 BatchMatMulV3/MatMulV3/Mul/Add/Sub/Exp/Neg/Muls/Cast/Reshape/Transpose/
    Slice/ConcatD/Const (ascend350-ops 全部具备, fp32)。
    """
    from torch.utils._mode_utils import no_dispatch
    from torchair import register_fx_node_ge_converter
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair._ge_concrete_graph.compat_ir import ge_op
    from torchair._ge_concrete_graph.ge_converter.converter_utils import DataType
    from torchair.ge import attr

    dt_f32 = int(DataType.DT_FLOAT)

    def _mm(x1, x2):
        return ge_op(
            op_type="MatMulV3",
            inputs={"x1": x1, "x2": x2},
            outputs=["y"],
            attrs={
                "transpose_x1": attr.Bool(False),
                "transpose_x2": attr.Bool(False),
            },
        )

    def _bmm(x1, x2, adj_x1=False, adj_x2=False):
        return ge_op(
            op_type="BatchMatMulV3",
            inputs={"x1": x1, "x2": x2},
            outputs=["y"],
            attrs={
                "adj_x1": attr.Bool(adj_x1),
                "adj_x2": attr.Bool(adj_x2),
            },
        )

    def _to_f32(t):
        return t if t.dtype == DataType.DT_FLOAT else ge.Cast(t, dst_type=dt_f32)

    def _cast_back(t, ref):
        if ref.dtype == DataType.DT_FLOAT or ref.dtype == DataType.DT_UNDEFINED:
            return t
        return ge.Cast(t, dst_type=int(ref.dtype))

    def _rs(t, dims):
        """Reshape 到静态 dims (Const int64)。"""
        return ge.Reshape(t, ge.Const(list(dims)))

    def _tr(t, perm):
        return ge.Transpose(t, ge.Const(list(perm)))

    def _sl(t, offsets, size):
        return ge.Slice(t, ge.Const(list(offsets)), ge.Const(list(size)))

    @register_fx_node_ge_converter(
        torch.ops.cann_local_lm.chunk_gated_delta_rule.default
    )
    def _a350_chunk_gated_delta_rule(
        query,
        key,
        value,
        *,
        beta=None,
        initial_state=None,
        actual_seq_lengths=None,
        scale=None,
        g=None,
        meta_outputs=None,
    ):
        del actual_seq_lengths  # 静态导出恒为 full(T) 常量, 全长处理 (与融合算子一致)
        mo = (
            list(meta_outputs)
            if isinstance(meta_outputs, (list, tuple))
            else [meta_outputs]
        )
        if len(mo) < 2 or mo[0] is None or mo[1] is None:
            raise NotImplementedError(
                "a350 chunk_gated_delta_rule decomposition requires static (out, final_state) meta"
            )
        t_len, nv, dv = [int(d) for d in mo[0].size]
        b_sz = int(mo[1].size[0])
        if b_sz != 1:
            raise NotImplementedError(
                f"a350 chunk_gated_delta_rule decomposition requires batch_size==1, got {b_sz}"
            )
        dk = int(mo[1].size[3])
        scale_v = float(scale) if scale is not None else 1.0 / math.sqrt(dk)

        # ── Decode (T==1): CANN 状态布局单步递推, 零转置 ──────────────
        if t_len == 1:
            s3 = _rs(_to_f32(initial_state), (nv, dv, dk))  # (Nv,Dv,Dk)
            qc = ge.Muls(_rs(_to_f32(query), (nv, dk, 1)), value=scale_v)
            kc = _rs(_to_f32(key), (nv, dk, 1))  # (Nv,Dk,1)
            kr = _rs(_to_f32(key), (nv, 1, dk))  # (Nv,1,Dk)
            vc = _rs(_to_f32(value), (nv, dv, 1))  # (Nv,Dv,1)
            gb = _rs(ge.Exp(_to_f32(g)), (nv, 1, 1))  # exp(g) (Nv,1,1)
            bb = _rs(_to_f32(beta), (nv, 1, 1))  # (Nv,1,1)
            sd = ge.Mul(s3, gb)  # 状态衰减
            kv_mem = _bmm(sd, kc)  # (Nv,Dv,1)
            delta = ge.Mul(ge.Sub(vc, kv_mem), bb)  # 残差门控
            sn = ge.Add(sd, ge.Mul(delta, kr))  # 秩-1 更新 (广播 Mul)
            out = _bmm(sn, qc)  # (Nv,Dv,1)
            out_t = _rs(out, (1, nv, dv))
            fs = _rs(sn, (b_sz, nv, dv, dk))
            return _cast_back(out_t, query), _cast_back(fs, initial_state)

        # ── Prefill (T>1): Neumann 倍增, chunk 顺序递推 ───────────────
        # chunk=16 (非 64): 真实权重分布下 (beta→1, g 最低 -7/token) C=64 的
        # Neumann 中间量 |A^16| 峰值 ~7e7 而最终 |(I-A)^{-1}|~12, 灾难性抵消使
        # fp32 也仅 cos≈0.17 (合成随机数据测不出); C=16 窗口内幂次组合上限低,
        # fp32 误差 ~1e-7, fp16 模拟亦仅 ~1e-4. 分块尺寸数学上任选 (chunk 算法
        # 对任意 chunk_size 精确), 代价是 BMM 数 ~3x (每 16-chunk: 6 Neumann
        # + ~8 业务, T=64 共 4 子块).
        chunk = int(os.environ.get("A350_CGDR_CHUNK", "16"))
        if chunk < 1:
            raise ValueError(f"A350_CGDR_CHUNK must be >= 1, got {chunk}")
        pad = (chunk - t_len % chunk) % chunk
        tp = t_len + pad
        nc = tp // chunk

        q = ge.Muls(_tr(_to_f32(query), (1, 0, 2)), value=scale_v)  # (Nv,T,Dk)
        k = _tr(_to_f32(key), (1, 0, 2))  # (Nv,T,Dk)
        v = _tr(_to_f32(value), (1, 0, 2))  # (Nv,T,Dv)
        bt = _tr(_to_f32(beta), (1, 0))  # (Nv,T)
        gt = _tr(_to_f32(g), (1, 0))  # (Nv,T)
        s3 = _rs(_to_f32(initial_state), (nv, dv, dk))

        if pad:  # 静态零填充 (beta/g 补零 -> pad 行 k_beta=v_beta=0, 状态零污染)
            with no_dispatch():
                z3k = ge.Const(torch.zeros(nv, pad, dk, dtype=torch.float32))
                z3v = ge.Const(torch.zeros(nv, pad, dv, dtype=torch.float32))
                z2 = ge.Const(torch.zeros(nv, pad, dtype=torch.float32))
            q = ge.ConcatD([q, z3k], concat_dim=1, N=2)
            k = ge.ConcatD([k, z3k], concat_dim=1, N=2)
            v = ge.ConcatD([v, z3v], concat_dim=1, N=2)
            bt = ge.ConcatD([bt, z2], concat_dim=1, N=2)
            gt = ge.ConcatD([gt, z2], concat_dim=1, N=2)

        # 静态常量: cumsum 上三角 / 下三角掩码 / 单位阵 (fp32, 单层 ~64KB;
        # 须在 no_dispatch 下建 (converter 运行于 dispatch 拦截上下文, 直接
        # storage()._write_file 会段错误, 同 torchair Const 内部处理))
        with no_dispatch():
            u_ones = torch.triu(
                torch.ones(chunk, chunk, dtype=torch.float32), diagonal=0
            )
            l_incl = torch.tril(
                torch.ones(nv, chunk, chunk, dtype=torch.float32), diagonal=0
            )
            l_strict = torch.tril(
                torch.ones(nv, chunk, chunk, dtype=torch.float32), diagonal=-1
            )
            eye = torch.eye(chunk, dtype=torch.float32).repeat(nv, 1, 1)
            c_u_ones = ge.Const(u_ones)
            c_l_incl = ge.Const(l_incl)
            c_l_strict = ge.Const(l_strict)
            c_eye = ge.Const(eye)

        outs = []
        for i in range(nc):
            if nc == 1 and not pad:
                q_i, k_i, v_i, b_i, g_i = q, k, v, bt, gt
            else:
                o0 = i * chunk
                q_i = _sl(q, (0, o0, 0), (nv, chunk, dk))
                k_i = _sl(k, (0, o0, 0), (nv, chunk, dk))
                v_i = _sl(v, (0, o0, 0), (nv, chunk, dv))
                b_i = _sl(bt, (0, o0), (nv, chunk))
                g_i = _sl(gt, (0, o0), (nv, chunk))

            # G = cumsum(g_i) (U_ones 矩阵乘) 与 decay 掩码 D
            gg = _mm(g_i, c_u_ones)  # (Nv,C)
            d_g = ge.Mul(
                ge.Sub(_rs(gg, (nv, chunk, 1)), _rs(gg, (nv, 1, chunk))),
                c_l_incl,
            )  # 先掩码再 Exp (上三角 G_r-G_c>0 会溢出)
            dec = ge.Mul(ge.Exp(d_g), c_l_incl)  # (Nv,C,C)

            b3 = _rs(b_i, (nv, chunk, 1))
            k_beta = ge.Mul(k_i, b3)  # (Nv,C,Dk)
            v_beta = ge.Mul(v_i, b3)  # (Nv,C,Dv)
            a_mat = ge.Mul(
                ge.Neg(ge.Mul(_bmm(k_beta, k_i, adj_x2=True), dec)),
                c_l_strict,
            )  # 严格下三角 (Nv,C,C)

            # Neumann 倍增: M = (I-A)^{-1} = prod_j (I + A^{2^j}), A 严格下三角幂零
            p_mat = a_mat
            m_mat = ge.Add(a_mat, c_eye)
            for _ in range((chunk - 1).bit_length() - 1):
                p_mat = _bmm(p_mat, p_mat)
                m_mat = ge.Add(m_mat, _bmm(m_mat, p_mat))

            v_corr = _bmm(m_mat, v_beta)  # (Nv,C,Dv)
            exp_g = ge.Exp(gg)  # (Nv,C) <=1
            exp_g3 = _rs(exp_g, (nv, chunk, 1))
            k_cumdecay = _bmm(m_mat, ge.Mul(k_beta, exp_g3))  # (Nv,C,Dk)

            v_prime = _bmm(k_cumdecay, s3, adj_x2=True)  # (Nv,C,Dv)
            v_new = ge.Sub(v_corr, v_prime)
            intra = ge.Mul(_bmm(q_i, k_i, adj_x2=True), dec)  # (Nv,C,C)
            inter = _bmm(ge.Mul(q_i, exp_g3), s3, adj_x2=True)  # (Nv,C,Dv)
            outs.append(ge.Add(inter, _bmm(intra, v_new)))

            # 状态递推: S <- S*exp(G_last) + v_new^T @ (k*exp(G_last-G)) (零转置)
            g_last = _sl(gg, (0, chunk - 1), (nv, 1))  # (Nv,1)
            e_last3 = _rs(ge.Exp(g_last), (nv, 1, 1))
            k_decayed = ge.Mul(
                k_i, _rs(ge.Exp(ge.Sub(g_last, gg)), (nv, chunk, 1))
            )  # exp<=1 无上溢
            s3 = ge.Add(ge.Mul(s3, e_last3), _bmm(v_new, k_decayed, adj_x1=True))

        out = outs[0] if nc == 1 else ge.ConcatD(outs, concat_dim=1, N=nc)
        if pad:  # 裁掉零填充行
            out = _sl(out, (0, 0, 0), (nv, t_len, dv))
        out_t = _tr(out, (1, 0, 2))  # (T,Nv,Dv)
        fs = _rs(s3, (b_sz, nv, dv, dk))
        return _cast_back(out_t, query), _cast_back(fs, initial_state)
