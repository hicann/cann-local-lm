# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Read-only target inputs must not be inferred as scratch-state outputs."""

import pytest
import torch

from executorch_npu.artifacts.io_contract import build_io_contract


class ScratchWriter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("scratch", torch.zeros(2))

    def forward(self, target):
        self.scratch.copy_(target + 1)
        return self.scratch * 2


def readonly(name):
    return {
        "state_id": "target",
        "dtype": "float32",
        "shape": [2],
        "reset_policy": "never",
        "reset_owner": False,
        "host_visibility": "device_only",
        "source_input_name": name,
        "access": "read_only",
    }


@pytest.fixture(scope="module")
def scratch_program():
    return torch.export.export(
        ScratchWriter(), (torch.zeros(2),), strict=False
    ).run_decompositions({})


def test_readonly_target_and_mutable_scratch_require_explicit_opt_in(scratch_program):
    raw = {"bindings": [readonly(scratch_program.graph_signature.user_inputs[0])]}
    with pytest.raises(ValueError, match="cannot be combined"):
        build_io_contract(scratch_program, raw)
    raw["allow_mixed"] = True
    _, contract = build_io_contract(scratch_program, raw)
    bindings = {binding.state_id: binding for binding in contract.bindings}
    assert bindings["target"].next_output_arg == -1
    assert bindings["scratch"].next_output_arg >= 0
