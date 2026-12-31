# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Check the optional GDN decode projection and its shared weight layout."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


MODEL = Path(__file__).resolve().parents[3] / "cann_local_lm/models/qwen4"


def test_gdn_z_decode(monkeypatch):
    monkeypatch.syspath_prepend(str(MODEL))
    monkeypatch.syspath_prepend(str(MODEL / "graph"))
    from gated_residual_graph import GatedResidualGraph
    from gdn_layer_graph import CONV_STATE, GDN_STATE, append_attention
    from native_graph import epair_metadata, graph_writer

    def weight(n, k, code):
        return SimpleNamespace(
            is_w8a8=True, n=n, k=k, packed=bytes([code]) * (n * k), scales=bytes(8 * n)
        )

    dense = {
        "qkv": weight(8192, 2048, 1),
        "z": weight(4096, 2048, 2),
        "out": weight(2048, 4096, 3),
    }
    gate = torch.arange(64 * 2048).remainder(257).half().reshape(64, 2048)
    other = dict(
        a=gate[:32],
        b=gate[32:],
        conv=torch.zeros(8192, 1, 4).half(),
        gain=torch.ones(128).half(),
        bias=torch.zeros(32),
        negative_a=-torch.ones(32),
    )
    writer = graph_writer(MODEL / "fused_ops")

    def build():
        graph = GatedResidualGraph(writer(epair_metadata()), 4, "layer_00")
        graph.input("mixed", (4, 2048))
        graph.input("conv_history", CONV_STATE)
        graph.input("gdn_history", GDN_STATE, dtype="DT_FLOAT")
        graph.input("committed_slot", (1,), dtype="DT_INT32")
        graph.mix = lambda *_: ("norm", "mixed", "inject")
        graph.update = lambda *args: args
        outputs = append_attention(
            graph,
            SimpleNamespace(epsilon=1e-6),
            dense,
            other,
            fused_gate=True,
            share_input_a8=True,
        )
        ops = [n["ascend_ir"]["ops"][0] for n in graph.graph.graph["nodes"]]
        return graph.graph, ops, outputs

    monkeypatch.delenv("QWEN4_FUSE_GDN_Z", raising=False)
    base, old, expected = build()
    monkeypatch.setenv("QWEN4_FUSE_GDN_Z", "1")
    fused, new, actual = build()
    assert actual == expected
    assert list(fused.aliases.items()) == list(base.aliases.items())
    assert fused.payload == base.payload
    assert old[:2] == new[:2] and old[-1] == new[-1]
    assert [op["type"] for op in old[2:-1]] == [
        "GemvW8a8LocalLM",
        "GemvFp16LocalLM",
        "GdnRecurrentFusedLocalLM",
    ]
    assert [op["type"] for op in new[2:-1]] == ["GdnRecurrentZW8a8LocalLM"]
    z, gate_op, core = old[2:-1]
    assert new[2]["input"] == [
        core["input"][0],
        *gate_op["input"],
        *core["input"][3:8],
        z["input"][0],
        core["input"][9],
        *z["input"][1:],
    ]
    assert new[2]["outputDesc"] == core["outputDesc"]
    dense["z"].is_w8a8 = False
    with pytest.raises(ValueError, match="W8"):
        build()
