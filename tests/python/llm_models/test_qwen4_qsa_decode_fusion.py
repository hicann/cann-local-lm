# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify the real QSA export and in-place pass without model weights."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3] / "cann_local_lm" / "models" / "qwen4"


@pytest.fixture
def export(monkeypatch, tmp_path):
    for path in (ROOT, ROOT / "fused_ops", ROOT / "graph"):
        monkeypatch.syspath_prepend(str(path))
    import packed_qsa_graph as qsa
    from epair_graph import ProbeGraph
    from epair_256k_passes import patch_epair_k8v8_inplace
    from gated_residual_graph import GatedResidualGraph

    monkeypatch.setattr(qsa, "append_dense", lambda *args: args[-1])
    ep = ProbeGraph({})
    outputs = []
    for layer in range(3, 40, 4):
        prefix = f"layer_{layer:02d}"
        graph = GatedResidualGraph(ep, 4, prefix)
        graph.update = lambda residual, delta, inject: delta
        cache = (
            f"past_key_values_{layer}_0",
            f"qsa_scale_in_layer_{layer}",
            f"past_key_values_{layer}_1",
            f"qsa_index_in_layer_{layer}",
        )
        graph.input(cache[0], (2, 262144, 256), dtype="DT_INT8")
        graph.input(cache[1], (2, 262144), dtype="DT_FLOAT")
        graph.input(cache[2], (1, 2, 262144, 256))
        graph.input(cache[3], (65536, 128))
        graph.input(prefix + "_extent", (2,), dtype="DT_INT32")
        args = []
        for name, shape in (
            ("query", (4, 16, 256)),
            ("key", (2, 4, 256)),
            ("value", (2, 4, 256)),
            ("gate", (4, 4096)),
            ("index_query", (16, 128)),
            ("raw", (4, 128)),
            ("gain", (128,)),
            ("tail", (4, 128)),
            ("rotary", (1, 128)),
        ):
            args.append(prefix + "_" + name)
            graph.input(args[-1], shape)
        projection = (args[:6], args[6], None)
        params = SimpleNamespace(
            epsilon=1e-6,
            weights={"out": object()},
            project_graph=lambda *a, p=projection, **kw: p,
        )
        delta, banks, tail = qsa._append_fused_decode_attention(
            graph, params, None, cache, args[7], None, args[8], prefix + "_extent"
        )
        outputs.extend((*delta, *banks, tail))

    def run(mode, tag="verify_s4"):
        if mode is None:
            monkeypatch.delenv("QWEN4_FUSE_QSA_DECODE", raising=False)
        else:
            monkeypatch.setenv("QWEN4_FUSE_QSA_DECODE", mode)
        dest = tmp_path / (tag + str(mode))
        ep.save(dest, outputs)
        patch_epair_k8v8_inplace(dest, tag, keep_draft_kv_sync_out=True)
        return json.loads((dest / "prefill_ep_json_with_ascend_ir.json").read_text())[
            "graph_module"
        ]

    return run


def test_decode_default_and_prefill_switches(export, monkeypatch):
    default = export(None)
    assert default == export("0")
    for key in (
        "CANN_LM_QSA_PREFILL_APPEND_TOPK",
        "CANN_LM_QSA_PREFILL_PREPARE_COMPRESS",
        "QWEN4_FUSE_QSA_GATE",
        "QWEN4_FUSE_GDN_W8_OUT",
        "QWEN4_FUSE_QKV_CONV_PIPELINE",
    ):
        monkeypatch.setenv(key, "1")
    assert export("1", "prefill_s4096") == default
    assert export("1", "draft_prefill") == default
    assert export("1")["signature"] == default["signature"]
    with pytest.raises(ValueError, match="QWEN4_FUSE_QSA_DECODE"):
        export("2")


def test_fuse_verify_only(export):
    baseline = export("0")
    actual = export("1")
    assert actual["signature"] == baseline["signature"]
    assert actual["graph"]["outputs"] == baseline["graph"]["outputs"]
    assert export("1", "mtp_draft") == baseline
    assert export("1", "prefill") == baseline
    fused = [
        n["ascend_ir"]
        for n in actual["graph"]["nodes"]
        if n["ascend_ir"]["ops"][0]["type"] == "QsaDecodeFusedLocalLM"
    ]
    assert len(fused) == 10
    assert len(baseline["graph"]["nodes"]) - len(actual["graph"]["nodes"]) == 20
    for layer, ir in zip(range(3, 40, 4), fused, strict=True):
        op = ir["ops"][0]
        assert op["input"][5] == f"qsa_index_in_layer_{layer}:0"
        assert op["input"][9:12] == [
            f"past_key_values_{layer}_1:0",
            f"past_key_values_{layer}_0:0",
            f"qsa_scale_in_layer_{layer}:0",
        ]
        assert (
            ir["mapping"]["outputs"][f"layer_{layer:02d}_write_index_tail_checkpoints"]
            == op["name"] + ":2"
        )
        assert op["attr"] == {"epsilon": {"f": 1e-6}}


@pytest.mark.parametrize(
    "fault", ["shape", "alias", "output", "extra_reader", "missing"]
)
def test_reject_bad_contract(export, monkeypatch, fault):
    from qsa_decode_fusion import fuse_qsa_decode

    graph = export("0")["graph"]
    idx, _, _, kv, attn = graph["nodes"][:5]
    if fault == "shape":
        kv["ascend_ir"]["ops"][0]["inputDesc"][4]["shape"]["dim"][0] = "2"
    elif fault == "alias":
        attn["ascend_ir"]["ops"][0]["input"][1] = "other_layer:0"
    elif fault == "output":
        graph["outputs"].append(idx["outputs"][0])
    elif fault == "extra_reader":
        graph["nodes"][-1]["inputs"].append(attn["inputs"][-1])
    else:
        graph["nodes"].pop(0)
    monkeypatch.setenv("QWEN4_FUSE_QSA_DECODE", "1")
    with pytest.raises(ValueError):
        fuse_qsa_decode(graph, "verify_s4")


def test_striped_k8_bursts_cover_only_live_rows():
    for begin in [*range(128), 8191, 262140, 262142, 262144]:
        for live in range(min(4, 262144 - begin) + 1):
            writes = {}
            off = 0
            while off < live:
                pos = begin + off
                count = min(live - off, 128 - pos % 128)
                base = (pos // 128) * 1024 + pos % 128
                for stripe in range(8):
                    for row in range(count):
                        writes[base + stripe * 128 + row] = stripe * live + off + row
                off += count
            expected = {
                ((begin + row) // 128 * 8 + stripe) * 128 + (begin + row) % 128: stripe
                * live
                + row
                for row in range(live)
                for stripe in range(8)
            }
            assert writes == expected
