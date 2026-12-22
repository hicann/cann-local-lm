#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Export a small model to annotated.epair for the deployable end-to-end example.

Besides ``annotated.epair`` the work dir receives the raw float32 inputs (``x.bin`` / ``y.bin``) and the eager
result (``expected.bin``), so that ``run_deployable`` — which does not link libtorch — can feed the same inputs
and compare against eager.
"""

import os
import sys

import torch

from torch_delegate import epair_save, export_to_epair


class Model(torch.nn.Module):
    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.abs(torch.mm(x, y))


def main(output: str, work_dir: str) -> None:
    torch.manual_seed(0)
    model = Model().eval()
    example = (torch.randn(4, 4), torch.randn(4, 4))
    ep = torch.export.export(model, example)
    epair_save(export_to_epair(ep), output)

    expected = model(*example)
    for name, tensor in zip(("x", "y"), example):
        tensor.detach().numpy().tofile(os.path.join(work_dir, f"{name}.bin"))
    expected.detach().numpy().tofile(os.path.join(work_dir, "expected.bin"))
    print(
        f"annotated.epair written to {output}; inputs/expected.bin written to {work_dir}"
    )


if __name__ == "__main__":
    output = sys.argv[1] if len(sys.argv) > 1 else "annotated.epair"
    main(
        output,
        sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(output)),
    )
