# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate the QKV pipeline export contract across all wide prefill widths."""

from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture()
def projection(monkeypatch):
    model = Path(__file__).resolve().parents[3] / "cann_local_lm/models/qwen4"
    monkeypatch.syspath_prepend(str(model))
    monkeypatch.syspath_prepend(str(model / "graph"))
    import gdn_prefill_layer_graph as layer

    specs = {"state": ("DT_FLOAT16", (4, 8192, 4)), "last": ("DT_INT32", (1,))}
    return layer, SimpleNamespace(rows=4096, specs=specs)


@pytest.mark.parametrize("mode", [None, "0", "1"])
def test_qkv_widths(monkeypatch, projection, mode):
    layer, graph = projection
    if mode is None:
        monkeypatch.delenv("QWEN4_FUSE_QKV_CONV_PIPELINE", raising=False)
    else:
        monkeypatch.setenv("QWEN4_FUSE_QKV_CONV_PIPELINE", mode)
    for rows in layer.WIDTHS:
        graph.rows = rows
        expected = {
            "cache_input": {"i": "1"},
            "norm_qk": {"i": "1"},
            "q_rms_eps": {"f": 1e-6 / 128},
        }
        if mode == "1" and rows >= 256:
            expected["pipeline_4096"] = {"i": "1"}
        assert layer.qkv_attributes(graph, True, True, "state", "last") == expected


def test_qkv_pipeline_rejects_unsupported_inputs(monkeypatch, projection):
    layer, graph = projection
    monkeypatch.setenv("QWEN4_FUSE_QKV_CONV_PIPELINE", "2")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        layer.qkv_attributes(graph, True, True, "state", "last")
    monkeypatch.setenv("QWEN4_FUSE_QKV_CONV_PIPELINE", "1")
    for w8, z in ((False, True), (True, False)):
        with pytest.raises(ValueError, match="W8 QKV"):
            layer.qkv_attributes(graph, w8, z, "state", "last")
    graph.specs["other"] = ("DT_FLOAT16", (1, 8192, 4))
    with pytest.raises(ValueError, match="state slots"):
        layer.qkv_attributes(graph, True, True, "other", "last")
    with pytest.raises(ValueError, match="INT32"):
        layer.qkv_attributes(graph, True, True, "state", "other")
