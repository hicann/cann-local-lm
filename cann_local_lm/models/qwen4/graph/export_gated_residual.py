# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Export an isolated Qwen4 gated-residual subgraph with checkpoint tensors."""

import torch


_TORCH_DTYPE = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}


def checkpoint_tensor(checkpoint, name, shape, dtype):
    tensor = checkpoint.tensor(name)
    src_dtype = _TORCH_DTYPE.get(tensor.dtype)
    if src_dtype is None or tensor.shape != shape:
        raise ValueError(
            f"Unexpected checkpoint tensor {name}: {tensor.dtype} {tensor.shape}"
        )
    return (
        torch.frombuffer(bytearray(tensor.read()), dtype=src_dtype)
        .reshape(shape)
        .to(dtype)
    )


class GatedResidual(torch.nn.Module):
    """Mix the four residual streams and compute the branch injection scales."""

    def __init__(self, checkpoint, prefix, dtype, *, combine=True):
        super().__init__()
        cfg = checkpoint.config["text_config"]
        self.hidden = cfg["hidden_size"]
        self.streams = cfg["hc_count"]
        self.epsilon = cfg["rms_norm_eps"]
        channels = self.hidden * self.streams
        rank = cfg["hc_lowrank"]
        for attr, name, shape in (
            ("norm", "hc_norm.weight", (channels,)),
            ("down", "input_mix_weight_down.weight", (rank, channels)),
            ("up", "input_mix_weight_up.weight", (channels, rank)),
        ):
            self.register_parameter(
                attr,
                torch.nn.Parameter(
                    checkpoint_tensor(checkpoint, prefix + name, shape, dtype),
                    requires_grad=False,
                ),
            )
        weight = (
            checkpoint_tensor(
                checkpoint,
                prefix + "block_inject_weight.weight",
                (self.streams, channels),
                dtype,
            )
            if combine
            else None
        )
        self.register_parameter(
            "inject",
            None if weight is None else torch.nn.Parameter(weight, requires_grad=False),
        )
