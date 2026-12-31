# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""Check that the fused QSA prefill projection preserves EPair boundaries and constants."""

from pathlib import Path
from types import SimpleNamespace

import pytest

MODEL = Path(__file__).resolve().parents[3] / "cann_local_lm/models/qwen4"


@pytest.fixture()
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(MODEL))
    monkeypatch.syspath_prepend(str(MODEL / "graph"))
    import packed_qsa_graph
    from gated_residual_graph import GatedResidualGraph
    from native_graph import epair_metadata, graph_writer

    writer = graph_writer(MODEL / "fused_ops")
    graph = GatedResidualGraph(writer(epair_metadata()), 4096, "layer_03")
    graph.input("attention", (4096, 16, 256))
    graph.input("gate", (4096, 4096))
    graph.input("output_pos", (1,), dtype="DT_INT32")
    projection = SimpleNamespace(
        is_w8a8=True,
        n=2048,
        k=4096,
        packed=bytes([1]) * (2048 * 4096),
        scales=bytes(2048 * 8),
    )
    return packed_qsa_graph, graph, projection


@pytest.mark.parametrize("enabled", [False, True])
def test_gate_projection_boundary(monkeypatch, gate, enabled):
    qsa, g, weight = gate
    monkeypatch.setenv("QWEN4_FUSE_QSA_GATE", str(int(enabled)))
    banks = ("k", "k_scale", "v", "history")
    q = SimpleNamespace(
        weights={"query": weight, "out": weight},
        project_graph=lambda *_: (
            ("q", "k", "v", "gate", "iq", "raw"),
            "gain",
            "inject",
        ),
        epsilon=1e-5,
    )
    monkeypatch.setattr(
        qsa, "append_compression", lambda *_, **kw: ("patch", "checkpoints", None)
    )
    monkeypatch.setattr(
        qsa, "append_packed_cache", lambda *_, **kw: (banks, "valid", "len")
    )
    monkeypatch.setattr(qsa, "append_select", lambda *_, **kw: "indices")
    monkeypatch.setattr(qsa, "append_single_launch_fold", lambda *_, **kw: "attention")
    monkeypatch.setattr(g, "update", lambda *args: args)
    update, returned, checkpoints = qsa.append_attention(
        g, q, "residual", banks, "tail", "rope", "group_rope", "extent", "output_pos"
    )
    assert returned is banks and checkpoints == "checkpoints"
    assert update == ("residual", "layer_03_project_out_y", "inject")
    assert g.specs[update[1]] == ("DT_FLOAT16", (4096, 2048))
    ops = [n["ascend_ir"]["ops"][0] for n in g.graph.graph["nodes"]]
    if enabled:
        assert [o["type"] for o in ops] == ["QsaGateW8a8LiveLocalLM"]
        assert [i["name"] for i in ops[0]["inputDesc"]] == [
            "attention",
            "gate",
            "packed_x2",
            "bias",
            "x2_scale",
            "last_live_row",
        ]
    else:
        assert [o["type"] for o in ops] == [
            "QsaSigmoidGateQuantLocalLM",
            "MatmulW8a8LiveLocalLM",
        ]
    assert bytes(g.graph.payload) == weight.packed + bytes(2048 * 2) + weight.scales
    assert list(g.graph.aliases) == [
        "layer_03_project_out_weight",
        "layer_03_project_out_bias",
        "layer_03_project_out_group_scales",
    ]


def test_gate_projection_rejects_invalid_inputs(monkeypatch, gate):
    qsa, g, weight = gate
    monkeypatch.setenv("QWEN4_FUSE_QSA_GATE", "1")
    for rows in (128, 256, 512, 1024, 2048, 4096, 8192):
        g.rows = rows
        assert qsa.use_gate_projection(g, weight, "output_pos")
    for rows in (4, 64, 192, 8320):
        g.rows = rows
        assert not qsa.use_gate_projection(g, weight, "output_pos")
    g.rows = 4096
    with pytest.raises(ValueError, match="W8A8"):
        qsa.use_gate_projection(g, SimpleNamespace(is_w8a8=False), "output_pos")
    with pytest.raises(ValueError, match="last_live_row"):
        qsa.use_gate_projection(g, weight, None)
    for bad in (("DT_FLOAT", (4096, 4096)), ("DT_FLOAT16", (4096, 16, 256))):
        g.specs["gate"] = bad
        with pytest.raises(ValueError, match="Invalid QSA"):
            qsa.append_gate_projection(g, "attention", "gate", weight, "output_pos")
    monkeypatch.setenv("QWEN4_FUSE_QSA_GATE", "2")
    with pytest.raises(ValueError, match="must be 0 or 1"):
        qsa.use_gate_projection(g, weight, "output_pos")
