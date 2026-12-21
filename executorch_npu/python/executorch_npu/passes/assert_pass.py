# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Drop data-dependent assert nodes before torch-delegate conversion."""

from __future__ import annotations

import torch
from torch.export import ExportedProgram


_ASSERT_ASYNC_TARGETS = frozenset(
    {torch.ops.aten._assert_async.default, torch.ops.aten._assert_async.msg}
)


def remove_assert_async_nodes(exported_program: ExportedProgram) -> int:
    """Remove ``aten._assert_async`` nodes and return how many were removed.

    ``torch.export`` records data-dependent checks as assert nodes, for example
    the "class values must be non-negative" check of ``aten.one_hot`` on
    PyTorch 2.13. TorchAir has no GE converter for them, so a graph carrying
    one cannot be lowered. Such a node produces no tensor: it only consumes the
    result of a host-side validation. Removing it does not change any tensor
    value; the validation itself is dropped, which is the documented behaviour
    for the NPU path. The reduction feeding the assertion is removed as well
    when nothing else reads it.
    """
    graph = exported_program.graph_module.graph
    removed = 0
    for node in list(graph.nodes):
        if node.op == "call_function" and node.target in _ASSERT_ASYNC_TARGETS:
            graph.erase_node(node)
            removed += 1
    if removed:
        graph.eliminate_dead_code()
        exported_program.graph_module.recompile()
    return removed
