# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Export an FP32 model with dynamic batch size and one shared bias."""

from pathlib import Path

import torch
import torch_npu  # noqa: F401
import torch_delegate as td


class AddBias(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(
            torch.arange(16, dtype=torch.float32) + 3, requires_grad=False
        )

    def forward(self, x):
        return x + self.bias


def main():
    model = AddBias().eval().npu()
    x = torch.zeros((2, 16), device="npu")
    batch = torch.export.Dim("batch", min=1, max=4)
    program = torch.export.export(model, (x,), dynamic_shapes=({0: batch},))
    td.epair_save(td.export_to_epair(program), Path("dynamic.epair"))


if __name__ == "__main__":
    main()
