# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Lower the Qwen4 four-stream Gated Residual to Kirin X90 native operations."""

import numpy as np
import torch
import torch.nn.functional as F


HIDDEN, STREAMS, RANK, ALIGNED_GATES = 2048, 4, 256, 16

RESIDUAL = HIDDEN * STREAMS


def pack_hc_up_weight(weight, tile=128):
    """Store each column tile in the order that L0B consumes its FP16 fractals."""
    fractal = 16
    if weight.shape != (RESIDUAL, RANK) or weight.dtype != torch.float16:
        raise ValueError("HC Up packing requires the FP16 [residual, rank] matrix")
    if tile not in (64, 128):
        raise ValueError("HC Up packing supports 64 or 128 columns per tile")
    return (
        weight.reshape(
            RESIDUAL // tile, tile // fractal, fractal, RANK // fractal, fractal
        )
        .permute(0, 3, 1, 2, 4)
        .contiguous()
    )


def pack_fp16_prefill_nz64(weight_kn: torch.Tensor) -> torch.Tensor:
    k_dim, n_dim = weight_kn.shape
    parts = []
    n0 = 0
    while n0 < n_dim:
        n_rem = n_dim - n0
        n_step = n_rem if 256 < n_rem <= 320 else min(256, n_rem)
        for k0 in range(0, k_dim, 64):
            blk = weight_kn[k0 : k0 + 64, n0 : n0 + n_step]
            parts.append(
                blk.reshape(4, 16, n_step // 16, 16)
                .permute(2, 0, 1, 3)
                .contiguous()
                .reshape(-1)
            )
        n0 += n_step
    return torch.cat(parts, dim=0).reshape(k_dim, n_dim)


def pack_w_down_nz(down: torch.Tensor, inject: torch.Tensor) -> np.ndarray:
    """Pack Qwen4 HC down [256, 8192] + inject [4, 8192] FP16 -> [32, 69632] NZ."""
    if down.shape != (RANK, RESIDUAL) or inject.shape != (STREAMS, RESIDUAL):
        raise ValueError(
            f"Unexpected HC down/inject shapes: {down.shape}, {inject.shape}"
        )
    joint = np.vstack(
        [
            np.ascontiguousarray(down.detach().cpu().numpy(), dtype="<f2"),
            np.ascontiguousarray(inject.detach().cpu().numpy(), dtype="<f2"),
            np.zeros((ALIGNED_GATES - STREAMS, RESIDUAL), dtype="<f2"),
        ]
    )  # [272, 8192]
    out = np.empty((32, 69632), dtype="<f2")
    for kt in range(32):
        ws = joint[:, kt * 256 : (kt + 1) * 256]
        w0 = ws[:144, :].reshape(9, 16, 16, 16).transpose(2, 0, 1, 3).reshape(-1)
        w1 = ws[144:, :].reshape(8, 16, 16, 16).transpose(2, 0, 1, 3).reshape(-1)
        out[kt, : 256 * 144] = w0
        out[kt, 256 * 144 :] = w1
    return out


def pack_w_up_ninner_fp16(up: torch.Tensor) -> np.ndarray:
    """Pack Qwen4 HC up [8192, 256] FP16 -> [512, 256, 16] V5 5-strip (4x448 + 256) native L0B nZ.

    Each strip stores [4 streams, 16 k16, strip_n16, 16 n_inner, 16 k_inner] contiguously so
    MhcUpMixNzQuantLocalLM uses 1 single non-transposed L1->L0B LoadData per K-step and 5 wide
    strips (896 B bursts for strips 0..3, 512 B for strip 4), with 0 B weight size delta.
    """
    if tuple(up.shape) != (RESIDUAL, RANK):
        raise ValueError(f"Unexpected HC up shape: {up.shape}")
    if isinstance(up, torch.Tensor):
        arr = np.ascontiguousarray(
            up.detach().cpu().to(torch.float16).numpy(), dtype="<f2"
        )
    else:
        arr = np.ascontiguousarray(up, dtype="<f2")
    blk = arr.reshape(STREAMS, HIDDEN // 16, 16, RANK // 16, 16)
    parts = [
        np.ascontiguousarray(blk[:, c0:c1, :, :, :].transpose(0, 3, 1, 2, 4)).reshape(
            -1
        )
        for c0, c1 in ((0, 28), (28, 56), (56, 84), (84, 112), (112, 128))
    ]
    return np.ascontiguousarray(np.concatenate(parts).reshape(RESIDUAL // 16, RANK, 16))


class GatedResidualGraph:
    def __init__(
        self,
        graph,
        rows,
        scope,
        *,
        narrow_up_cube=False,
        narrow_up_packed=False,
        narrow_down_inject_cube=False,
        wide_upmix_last_live=None,
    ):
        self.graph = graph
        self.rows = rows
        self.scope = scope
        self.specs = {}
        self.narrow_up_cube = narrow_up_cube or narrow_up_packed
        self.narrow_up_packed = narrow_up_packed
        self.narrow_down_inject_cube = narrow_down_inject_cube
        self.wide_upmix_last_live = wide_upmix_last_live

    def input(self, name, shape, value=None, dtype="DT_FLOAT16"):
        self.specs[name] = dtype, tuple(shape)
        data = (
            value.contiguous().numpy().tobytes()
            if isinstance(value, torch.Tensor)
            else value
        )
        self.graph.input(name, dtype, shape, data)

    @staticmethod
    def port(name, dtype, shape):
        return {
            "name": name,
            "dtype": dtype,
            "layout": "ND",
            "shape": {"dim": [str(x) for x in shape]},
        }

    def add(self, node, kind, inputs, outputs, attrs=None):
        return self.add_typed(
            node,
            kind,
            inputs,
            {
                port: ("DT_FLOAT16", (self.rows, width))
                for port, width in outputs.items()
            },
            attrs,
        )

    def add_typed(self, node, kind, inputs, outputs, attrs=None):
        inputs_desc = [
            self.port(port, *self.specs[name]) for port, name in inputs.items()
        ]
        output_names = {port: self.scope + "_" + node + "_" + port for port in outputs}
        output_desc = [self.port(port, *spec) for port, spec in outputs.items()]
        for port, spec in outputs.items():
            self.specs[output_names[port]] = spec
            self.graph.declare(output_names[port], *spec)
        self.graph.operator(
            {
                "name": self.scope + "_" + node,
                "type": kind,
                "inputDesc": inputs_desc,
                "outputDesc": output_desc,
                "attr": attrs or {},
            },
            list(inputs.values()),
            list(output_names.values()),
        )
        return tuple(output_names.values())

    def projection(self, role, input_name, weight):
        matrix = self.scope + "_" + role + "_weight"
        # All other projections use [K,N] directly without a graph Transpose.
        use_fp16_gemv = (
            self.rows <= 16
            and role == "decay_and_gain"
            and weight.shape[1] % 64 == 0
            and weight.shape[1] <= 2048
            and weight.shape[0] % 16 == 0
        )
        if use_fp16_gemv:
            packed = pack_fp16_prefill_nz64(weight.T)
            self.input(matrix, (weight.shape[1], weight.shape[0]), packed)
            (result,) = self.add(
                role,
                "GemvFp16LocalLM",
                {"x": input_name, "w": matrix},
                {"y": weight.shape[0]},
                {"weight_layout": {"i": "1"}},
            )
            return result
        use_fp16_prefill_live = (
            self.rows > 16
            and self.wide_upmix_last_live is not None
            and not (self.narrow_up_cube and role == "up")
            and 64 <= weight.shape[1] <= 8192
            and weight.shape[1] % 64 == 0
            and 16 <= weight.shape[0] <= 4096
            and weight.shape[0] % 16 == 0
        )
        if use_fp16_prefill_live:
            packed = pack_fp16_prefill_nz64(weight.T)
            self.input(matrix, (weight.shape[1], weight.shape[0]), packed)
            (result,) = self.add(
                role,
                "MatmulFp16LiveLocalLM",
                {
                    "x": input_name,
                    "w": matrix,
                    "last_live_row": self.wide_upmix_last_live,
                },
                {"y": weight.shape[0]},
            )
            return result
        stored = (
            pack_hc_up_weight(weight)
            if role == "up" and self.narrow_up_packed
            else weight.T
        )
        self.input(matrix, stored.shape, stored)
        if self.narrow_up_cube and role == "up":
            kind, attrs = "MhcUpProjLocalLM", {}
        else:
            kind = "MatMulV3"
            attrs = {"transpose_x1": {"b": False}, "transpose_x2": {"b": False}}
        (result,) = self.add(
            role, kind, {"x1": input_name, "x2": matrix}, {"y": weight.shape[0]}, attrs
        )
        return result

    def normalize(self, residual, weights, epsilon):
        gain = self.scope + "_norm_gain"
        self.input(gain, weights.shape, weights)
        ports = {"residual": residual, "gain": gain}
        if self.wide_upmix_last_live is not None:
            ports["last_live_row"] = self.wide_upmix_last_live
        (normalized,) = self.add(
            "normalize",
            "MhcRmsNormLocalLM",
            ports,
            {"normalized": RESIDUAL},
            {"epsilon": {"f": epsilon}},
        )
        return normalized

    def fused_down_inject(self, normalized, down, inject):
        rank_matrix = self.scope + "_down_weight"
        gate_matrix = self.scope + "_inject_weight"
        self.input(rank_matrix, down.T.shape, down.T)
        self.input(gate_matrix, inject.T.shape, inject.T)
        (low_logits,) = self.add(
            "down_inject",
            "MhcDownInjectProjLocalLM",
            {"x1": normalized, "x2": rank_matrix, "inject": gate_matrix},
            {"y": RANK + ALIGNED_GATES},
        )
        return low_logits

    def mix(self, residual, parameters, *, include_injection=True, output_a8=False):
        has_injection = parameters.inject is not None and include_injection
        use_wide_upmix = self.wide_upmix_last_live is not None and has_injection
        if use_wide_upmix:
            if self.rows < 64 or self.rows % 64 != 0:
                raise ValueError(
                    f"Wide HC prefill requires rows >= 64 and multiple of 64, got {self.rows}"
                )
            gain = self.scope + "_norm_gain"
            self.input(gain, parameters.norm.shape, parameters.norm)
            w_down_name = self.scope + "_down_nz_weight"
            w_down = pack_w_down_nz(parameters.down, parameters.inject)
            self.input(w_down_name, w_down.shape, w_down.tobytes())
            _, normalized, activation, post_gates = self.add_typed(
                "down_inject",
                "MhcAddRmsNormDownInjectLocalLM",
                {
                    "residual": residual,
                    "gain": gain,
                    "w_down": w_down_name,
                    "last_live_row": self.wide_upmix_last_live,
                },
                {
                    "updated": ("DT_FLOAT16", (1, 1)),
                    "normalized": ("DT_FLOAT16", (self.rows, RESIDUAL)),
                    "hc_act": ("DT_FLOAT16", (self.rows, RANK)),
                    "post_gates": ("DT_FLOAT16", (self.rows, ALIGNED_GATES)),
                },
                {"epsilon": {"f": parameters.epsilon}, "has_residual": {"i": "0"}},
            )
            w_up_name = self.scope + "_up_nz_weight"
            w_up = pack_w_up_ninner_fp16(parameters.up)
            self.input(w_up_name, w_up.shape, w_up.tobytes())
            mixed, codes, scale = self.add_typed(
                "mix",
                "MhcUpMixNzQuantLocalLM",
                {
                    "normalized": normalized,
                    "hc_act": activation,
                    "w_up": w_up_name,
                    "last_live_row": self.wide_upmix_last_live,
                },
                {
                    "mixed": ("DT_FLOAT16", (self.rows, HIDDEN)),
                    "codes": ("DT_INT8", (self.rows, HIDDEN)),
                    "scale": ("DT_FLOAT", (self.rows,)),
                },
                {"emit_a8": {"i": "1" if output_a8 else "0"}},
            )
            return (
                (normalized, mixed, post_gates, codes, scale)
                if output_a8
                else (normalized, mixed, post_gates)
            )
        normalized = self.normalize(residual, parameters.norm, parameters.epsilon)
        native = self.narrow_down_inject_cube
        if has_injection:
            inject_weight = F.pad(parameters.inject, (0, 0, 0, ALIGNED_GATES - STREAMS))
        elif native:
            inject_weight = parameters.down.new_zeros((ALIGNED_GATES, RESIDUAL))
        if native:
            low_logits = self.fused_down_inject(
                normalized, parameters.down, inject_weight
            )
        else:
            low_logits = self.projection("down", normalized, parameters.down)
        if output_a8:
            raise ValueError(
                "HC mix output_a8 requires wide_upmix_last_live and injection"
            )
        (activation,) = self.add(
            "activate", "MhcSiluLocalLM", {"logits": low_logits}, {"activation": RANK}
        )
        mix = self.projection("up", activation, parameters.up)
        if native:
            inject = low_logits
        else:
            inject = self.scope + "_unused_injection_logits"
            self.input(
                inject, (self.rows, ALIGNED_GATES), bytes(self.rows * ALIGNED_GATES * 2)
            )
        inputs = {"normalized": normalized, "mix_logits": mix, "inject_logits": inject}
        outputs = self.add(
            "mix",
            "MhcStreamMixLocalLM",
            inputs,
            {"mixed": HIDDEN, "gates": ALIGNED_GATES},
        )
        return (normalized, *outputs)

    def update(self, residual, layer_output, gates):
        (updated,) = self.add(
            "update",
            "MhcResidualAddLocalLM",
            {"residual": residual, "layer_output": layer_output, "gates": gates},
            {"updated": RESIDUAL},
        )
        return updated
