# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compose native Qwen4 target graphs with cold PLE state."""

import torch
from export_gated_residual import checkpoint_tensor
from gated_residual_graph import HIDDEN, RESIDUAL
from ple_native_graph import TAPS, append_ple
from w4a8_graph import Fp16DenseWeight


class ColdPle:
    def __init__(self, checkpoint, quantize=None, pack=None):
        config = checkpoint.config["text_config"]
        prefix = "model.language_model.layers.1.ple."
        self.epsilon = config["rms_norm_eps"]

        def weight(name, shape):
            return checkpoint_tensor(checkpoint, prefix + name, shape, torch.float16)

        self.projections = tuple(
            Fp16DenseWeight(weight(name, (width, HIDDEN)), prefix + name)
            for name, width in (
                ("key_proj.weight", RESIDUAL),
                ("value_proj.weight", HIDDEN),
            )
        )
        self.gains = tuple(
            weight(f"norm_{name}.weight", (RESIDUAL,))
            for name in ("key", "query", "conv")
        )
        self.taps = (
            weight("conv1d.weight", (RESIDUAL, 1, TAPS)).squeeze(1).T.contiguous()
        )

    def append(self, graph, embedding, residual, history, live, *, last_live=None):
        fuse_res = (last_live is not None) or (1 <= graph.rows <= 4)
        out, checkpoints = append_ple(
            graph,
            embedding,
            residual,
            history,
            live,
            self.projections,
            self.gains,
            self.taps,
            self.epsilon,
            last_live=last_live,
            fuse_residual=fuse_res,
        )
        if fuse_res:
            return out, checkpoints
        (updated,) = graph.add(
            "ple_residual", "Add", {"x1": residual, "x2": out}, {"y": RESIDUAL}
        )
        return updated, checkpoints
