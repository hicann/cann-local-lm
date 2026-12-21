# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for dropping data-dependent assert nodes before GE lowering."""

from __future__ import annotations

import torch
from torch import nn

from executorch_npu.passes import remove_assert_async_nodes


INDICES = torch.tensor([[0, 3, 7]])


class OneHotLikeCheck(nn.Module):
    """Same assert node that PyTorch 2.13 emits for ``aten.one_hot``."""

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        torch.ops.aten._assert_async.msg(
            (indices >= 0).all(), "onehot: Class values must be non-negative."
        )
        return indices * 2


class SharedCheck(nn.Module):
    """The validated value is also read by the output."""

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        valid = (indices >= 0).all()
        torch.ops.aten._assert_async.msg(valid, "must be non-negative")
        return indices * 2 + valid.long()


class Unchecked(nn.Module):
    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return indices * 2


def _targets(exported) -> list:
    return [node.target for node in exported.graph.nodes if node.op == "call_function"]


def test_removes_the_assert_and_its_dead_reduction() -> None:
    exported = torch.export.export(OneHotLikeCheck(), (INDICES,))
    assert torch.ops.aten._assert_async.msg in _targets(exported)
    expected = exported.module()(torch.tensor([[1, 2, 4]]))

    assert remove_assert_async_nodes(exported) == 1

    reference = torch.export.export(Unchecked(), (INDICES,))
    assert _targets(exported) == _targets(reference)
    assert torch.equal(exported.module()(torch.tensor([[1, 2, 4]])), expected)


def test_keeps_a_validation_that_the_output_still_reads() -> None:
    exported = torch.export.export(SharedCheck(), (INDICES,))
    expected = exported.module()(torch.tensor([[1, 2, 4]]))

    assert remove_assert_async_nodes(exported) == 1

    assert torch.ops.aten._assert_async.msg not in _targets(exported)
    assert torch.ops.aten.all.default in _targets(exported)
    assert torch.equal(exported.module()(torch.tensor([[1, 2, 4]])), expected)


def test_leaves_a_graph_without_asserts_untouched() -> None:
    exported = torch.export.export(Unchecked(), (INDICES,))
    targets = _targets(exported)

    assert remove_assert_async_nodes(exported) == 0

    assert _targets(exported) == targets
