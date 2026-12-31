# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check prefill fusion contracts between projection outputs and the K8/V8 attention fold."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def qsa_root(monkeypatch):
    root = Path(__file__).resolve().parents[3] / "cann_local_lm" / "models" / "qwen4"
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(str(root / "graph"))
    return root


@pytest.mark.parametrize("rows", [128, 4096])
@pytest.mark.parametrize("prepare", [False, True])
@pytest.mark.parametrize("select", [False, True])
def test_prefill_edges(qsa_root, tmp_path, monkeypatch, rows, prepare, select):
    from epair_256k_passes import patch_epair_k8v8_inplace
    from gated_residual_graph import GatedResidualGraph
    from native_graph import epair_metadata, graph_writer
    import packed_qsa_graph as packed
    from qsa_prepare_graph import append_prepare

    writer = graph_writer(qsa_root / "fused_ops")
    graph = GatedResidualGraph(
        writer(epair_metadata()), rows, "layer_03", wide_upmix_last_live="output_pos"
    )
    for role, width in (
        ("q", 8192),
        ("k", 512),
        ("v", 512),
        ("index", 768),
        ("rotary", 128),
    ):
        graph.input(role, (rows, width))
    gains = ("qgain", "kgain", "iqgain", "ikgain")
    for name, width in zip(gains, (256, 256, 128, 128)):
        graph.input(name, (width,))
    graph.input("factors", (rows // 4, 128))
    graph.input("tail", (4, 128))
    graph.input("output_pos", (1,), dtype="DT_INT32")
    graph.input("extent", (2,), dtype="DT_INT32")
    cache = (
        "past_key_values_3_0",
        "qsa_scale_in_layer_3",
        "past_key_values_3_1",
        "qsa_index_in_layer_3",
    )
    graph.input(cache[0], packed.CODE_SHAPE, dtype="DT_INT8")
    graph.input(cache[1], packed.SCALE_SHAPE, dtype="DT_FLOAT")
    graph.input(cache[2], packed.VALUE_SHAPE)
    graph.input(cache[3], (packed.CAPACITY // 4, 128))

    def project(g, residual, rotary, live, *, compression=None):
        result = append_prepare(
            g, "q", "k", "v", "index", rotary, gains, 1e-6, compression=compression
        )
        return result, gains[-1], None

    # Only the two neighboring projections are outside the graph under test.
    weights = {
        "query": SimpleNamespace(is_w8a8=True),
        "index": SimpleNamespace(is_fp16=True),
        "out": object(),
    }
    qsa = SimpleNamespace(weights=weights, project_graph=project, epsilon=1e-6)
    monkeypatch.setattr(
        packed, "append_dense", lambda g, role, x, w, quantized, **kwargs: quantized[0]
    )
    monkeypatch.setattr(graph, "update", lambda residual, delta, inject: delta)
    for name, enabled in (("APPEND_TOPK", select), ("PREPARE_COMPRESS", prepare)):
        key = "CANN_LM_QSA_PREFILL_" + name
        if enabled:
            monkeypatch.setenv(key, "1")
        else:
            monkeypatch.delenv(key, raising=False)

    ctx, banks, checkpoints = packed.append_attention(
        graph, qsa, None, cache, "tail", "rotary", "factors", "extent", "output_pos"
    )
    codes, scales, values, groups = banks
    path = tmp_path / "ep"
    graph.graph.save(path, [ctx, codes, values, scales, groups, checkpoints])
    patch_epair_k8v8_inplace(path, "qsa_prefill")
    doc = json.loads((path / "prefill_ep_json_with_ascend_ir.json").read_text())
    nodes = doc["graph_module"]["graph"]["nodes"]
    ops = {op["type"]: op for node in nodes for op in node["ascend_ir"]["ops"]}
    assert ("QsaPrepareCompressPrefillLocalLM" in ops) == prepare
    assert ("QsaQkvRmsNormRopeLocalLM" in ops) != prepare
    assert ("QsaIndexKeyCompressLocalLM" in ops) != prepare
    assert ("QsaIndexAppendTopKPrefillLocalLM" in ops) == select
    assert ("QsaIndexTopKPrefillLocalLM" in ops) != select
    assert ("QsaIndexCacheAppendLocalLM" in ops) != select
    fold = ops["QsaSparseAttnPrefillLocalLM"]
    assert fold["inputDesc"][-1]["name"] == "kv_sync"
    if select:
        write = ops["QsaIndexAppendTopKPrefillLocalLM"]
        assert [d["name"] for d in write["outputDesc"]] == [
            "mask_bits",
            "kv_range",
            "length",
        ]
        assert write["outputDesc"][0]["shape"]["dim"] == [str(rows), "512"]
        assert fold["input"][5] == write["name"] + ":0"
        assert write["name"] + ":2" in fold["input"]
    if prepare:
        fused = ops["QsaPrepareCompressPrefillLocalLM"]
        assert len(fused["input"]) == 13
        assert [d["name"] for d in fused["outputDesc"]][-3:] == [
            "groups",
            "tail_checkpoints",
            "append_info",
        ]
        assert "index_key_raw" not in str(doc)
