# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure-CPU unit tests for Qwen4 EPair graph passes, relocation, packaging, and fused_ops contracts."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
QWEN4_ROOT = REPO_ROOT / "cann_local_lm" / "models" / "qwen4"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BUILD_MOD = _load_module(
    "qwen4_build_single_omc", QWEN4_ROOT / "build_qwen4_single_omc.py"
)
GEN_WEIGHTS_MOD = _load_module(
    "qwen4_generate_weights", QWEN4_ROOT / "generate_weights.py"
)
EP_PASSES = _load_module(
    "qwen4_epair_256k_passes", QWEN4_ROOT / "graph" / "epair_256k_passes.py"
)
HC_FUSION = _load_module(
    "qwen4_hc_boundary_fusion", QWEN4_ROOT / "graph" / "hc_boundary_fusion.py"
)
RELOC_MOD = _load_module(
    "qwen4_relocate_shared_w0", QWEN4_ROOT / "relocate_shared_w0.py"
)


def _make_valid_package(pkg: Path, *, with_embeddings: bool = False) -> None:
    pkg.mkdir(parents=True, exist_ok=True)
    wdir = pkg / "weight"
    wdir.mkdir(exist_ok=True)
    omcs = ["prefill.omc", "verify_s4.omc", "mtp_draft.omc", "draft_prefill.omc"]
    (pkg / "rotary.bin").write_bytes(b"\x01" * 512)
    for name in omcs:
        (pkg / name).write_bytes(b"IMOD" + b"\x00" * 60)
    (pkg / "tokenizer.json").write_text("{}\n")
    (pkg / "model.json").write_text(
        json.dumps(
            {
                "embedding_config": {
                    "embedding_type": "fp16",
                    "embedding_load_mode": "in_flash",
                },
                "tokenizer_config": {"eos_token_id": 248044},
            }
        )
    )
    (pkg / "testcase.json").write_text(
        json.dumps(
            {"model_weight_dir_prefill": "weight", "model_weight_dir_decode": "weight"}
        )
    )
    (wdir / "weight_0.weight").write_bytes(b"\x02" * 4096)
    for idx in range(4):
        (wdir / f"SubGraph_{idx}.weight").write_bytes(bytes([3 + idx]) * 4096)
    if with_embeddings:
        (pkg / "embeddings.bin").write_bytes(b"\x05" * 256)


@pytest.mark.parametrize("ctx", [2048, 16384, 262144])
def test_validate_context_accepts_valid_multiples(ctx: int) -> None:
    BUILD_MOD.validate_context(ctx)


@pytest.mark.parametrize("ctx", [0, -2048, 1024, 3000])
def test_validate_context_rejects_invalid_values(ctx: int) -> None:
    with pytest.raises(ValueError, match="Unsupported context"):
        BUILD_MOD.validate_context(ctx)


def test_resolve_ascend_opp_path_and_skip_compile(tmp_path: Path) -> None:
    cli_path = tmp_path / "cli_opp"
    assert (
        BUILD_MOD.resolve_ascend_opp_path(cli_path, {"ASCEND_OPP_PATH": "/ignored"})
        == cli_path
    )
    assert (
        BUILD_MOD.resolve_ascend_opp_path(None, {"ASCEND_OPP_PATH": str(tmp_path)})
        == tmp_path
    )
    with pytest.raises(RuntimeError, match="ASCEND_OPP_PATH"):
        BUILD_MOD.resolve_ascend_opp_path(None, {})
    assert (
        BUILD_MOD.validate_compile_env(Path("python3"), {}, skip_compile=True) is None
    )


def test_verify_package_invariants(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    _make_valid_package(pkg, with_embeddings=True)
    BUILD_MOD.verify_package(pkg, require_embeddings=True)

    (pkg / "decode.omc").write_bytes(b"IMOD" + b"\x00" * 60)
    with pytest.raises(RuntimeError, match="unexpected Pure-AR decode.omc"):
        BUILD_MOD.verify_package(pkg)
    (pkg / "decode.omc").unlink()

    (pkg / "verify_s4.omc").write_bytes(b"IMOD_aicpu_tf_kernel_bad")
    with pytest.raises(RuntimeError, match="aicpu_tf_kernel"):
        BUILD_MOD.verify_package(pkg)

    _make_valid_package(pkg)
    (pkg / "rotary.bin").write_bytes(b"\x01" * 100)
    with pytest.raises(RuntimeError, match="rotary.bin"):
        BUILD_MOD.verify_package(pkg)

    _make_valid_package(pkg)
    (pkg / "model.json").write_text(
        json.dumps(
            {
                "embedding_config": {
                    "embedding_type": "FP16",
                    "embedding_load_mode": "in_flash",
                },
                "tokenizer_config": {"eos_token_id": 248044},
            }
        )
    )
    with pytest.raises(RuntimeError, match="lowercase fp16/in_flash"):
        BUILD_MOD.verify_package(pkg)

    _make_valid_package(pkg)
    (pkg / "testcase.json").write_text(
        json.dumps(
            {"model_weight_dir_prefill": "w_pre", "model_weight_dir_decode": "w_dec"}
        )
    )
    with pytest.raises(RuntimeError, match="must match"):
        BUILD_MOD.verify_package(pkg)

    pkg_s3 = tmp_path / "pkg_draft_s3"
    _make_valid_package(pkg_s3)
    (pkg_s3 / "mtp_draft.omc").unlink()
    (pkg_s3 / "draft_s3.omc").write_bytes(b"IMOD" + b"\x00" * 60)
    BUILD_MOD.verify_package(pkg_s3, draft_s3_only=True)

    (pkg_s3 / "draft_s3.omc").unlink()
    with pytest.raises(RuntimeError, match="draft_s3.omc"):
        BUILD_MOD.verify_package(pkg_s3, draft_s3_only=True)


def _make_hc_module() -> dict:
    desc = {
        "name": "x",
        "dtype": "DT_FLOAT16",
        "layout": "ND",
        "shape": {"dim": ["1", "8192"]},
    }
    gain_desc = {
        "name": "g",
        "dtype": "DT_FLOAT16",
        "layout": "ND",
        "shape": {"dim": ["2048"]},
    }
    return {
        "graph": {
            "inputs": [
                {"as_tensor": {"name": "res_in"}},
                {"as_tensor": {"name": "upd_in"}},
                {"as_tensor": {"name": "gain0"}},
            ],
            "nodes": [
                {
                    "inputs": [
                        {
                            "name": "a",
                            "arg": {"as_tensor": {"name": "res_in"}},
                            "kind": 1,
                        },
                        {
                            "name": "b",
                            "arg": {"as_tensor": {"name": "upd_in"}},
                            "kind": 1,
                        },
                    ],
                    "outputs": [{"as_tensor": {"name": "res_out"}}],
                    "ascend_ir": {
                        "ops": [
                            {
                                "name": "hc_add_0",
                                "type": "MhcResidualAddLocalLM",
                                "input": ["res_in:0", "upd_in:0"],
                                "inputDesc": [desc, desc],
                                "outputDesc": [desc],
                                "attr": {},
                            }
                        ],
                        "mapping": {
                            "inputs": {"res_in": "res_in:0", "upd_in": "upd_in:0"},
                            "outputs": {"res_out": "hc_add_0:0"},
                        },
                    },
                },
                {
                    "inputs": [
                        {
                            "name": "x",
                            "arg": {"as_tensor": {"name": "res_out"}},
                            "kind": 1,
                        },
                        {
                            "name": "g",
                            "arg": {"as_tensor": {"name": "gain0"}},
                            "kind": 1,
                        },
                    ],
                    "outputs": [{"as_tensor": {"name": "norm_out"}}],
                    "ascend_ir": {
                        "ops": [
                            {
                                "name": "hc_norm_0",
                                "type": "MhcRmsNormLocalLM",
                                "input": ["hc_add_0:0", "gain0:0"],
                                "inputDesc": [desc, gain_desc],
                                "outputDesc": [desc],
                                "attr": {"epsilon": {"f": 1e-6}},
                            }
                        ],
                        "mapping": {
                            "inputs": {"res_out": "hc_add_0:0", "gain0": "gain0:0"},
                            "outputs": {"norm_out": "hc_norm_0:0"},
                        },
                    },
                },
                {
                    "inputs": [
                        {
                            "name": "x",
                            "arg": {"as_tensor": {"name": "norm_out"}},
                            "kind": 1,
                        }
                    ],
                    "outputs": [{"as_tensor": {"name": "y"}}],
                    "ascend_ir": {
                        "ops": [
                            {
                                "name": "downstream",
                                "type": "Identity",
                                "input": ["hc_norm_0:0"],
                            }
                        ],
                        "mapping": {
                            "inputs": {"norm_out": "hc_norm_0:0"},
                            "outputs": {"y": "downstream:0"},
                        },
                    },
                },
            ],
        }
    }


def test_hc_boundary_fusion_decode_and_prefill() -> None:
    dec_mod = _make_hc_module()
    assert HC_FUSION.fuse_hc_boundaries(dec_mod, last_live_row=None) == 1
    assert len(dec_mod["graph"]["nodes"]) == 2
    fused_op = dec_mod["graph"]["nodes"][0]["ascend_ir"]["ops"][0]
    assert fused_op["type"] == "MhcAddRmsNormLocalLM"
    assert dec_mod["graph"]["nodes"][1]["ascend_ir"]["ops"][0]["input"] == [
        "hc_add_0:1"
    ]

    pre_mod = _make_hc_module()
    assert HC_FUSION.fuse_hc_boundaries(pre_mod, last_live_row="last_live") == 1
    pre_op = pre_mod["graph"]["nodes"][0]["ascend_ir"]["ops"][0]
    assert pre_op["type"] == "MhcAddRmsNormPrefillLocalLM"
    assert pre_op["input"][-1] == "last_live:0"

    bad_mod = _make_hc_module()
    bad_mod["graph"]["nodes"][1]["ascend_ir"]["ops"][0]["attr"] = {}
    with pytest.raises(ValueError, match="Unexpected HC boundary"):
        HC_FUSION.fuse_hc_boundaries(bad_mod)


def test_epair_256k_pack_and_k8v8_inplace_patch(tmp_path: Path) -> None:
    down = torch.arange(
        EP_PASSES.RANK * EP_PASSES.RESIDUAL, dtype=torch.float16
    ).reshape(EP_PASSES.RANK, EP_PASSES.RESIDUAL)
    inject = torch.zeros(
        (EP_PASSES.ALIGNED_GATES, EP_PASSES.RESIDUAL), dtype=torch.float16
    )
    packed_di = EP_PASSES._pack_down_inject_fused_from_raw(down, inject)
    assert (
        len(packed_di)
        == (EP_PASSES.RANK + EP_PASSES.ALIGNED_GATES) * EP_PASSES.RESIDUAL * 2
    )
    up_packed = np.zeros((EP_PASSES.RESIDUAL * EP_PASSES.RANK,), dtype=np.float16)
    assert (
        len(EP_PASSES._repack_up_128_to_fused(up_packed))
        == EP_PASSES.RESIDUAL * EP_PASSES.RANK * 2
    )

    ep_dir = tmp_path / "epair"
    ep_dir.mkdir()
    doc = {
        "graph_module": {
            "graph": {
                "tensor_values": {
                    "past_key_values_0_0": {"dtype": 1},
                    "past_key_values_0_1": {"dtype": 5},
                    "qsa_scale_0": {
                        "dtype": 5,
                        "sizes": [{"as_int": 2}, {"as_int": 2048}],
                    },
                },
                "nodes": [
                    {
                        "inputs": [
                            {"arg": {"as_tensor": {"name": "new_k"}}},
                            {"arg": {"as_tensor": {"name": "new_v"}}},
                            {"arg": {"as_tensor": {"name": "past_key_values_0_1"}}},
                            {"arg": {"as_tensor": {"name": "past_key_values_0_0"}}},
                            {"arg": {"as_tensor": {"name": "qsa_scale_0"}}},
                        ],
                        "outputs": [
                            {"as_tensor": {"name": "v_out"}},
                            {"as_tensor": {"name": "k_out"}},
                            {"as_tensor": {"name": "s_out"}},
                        ],
                        "ascend_ir": {
                            "ops": [
                                {
                                    "name": "l0_write_kv",
                                    "type": "QsaKvCacheAppendLocalLM",
                                    "input": [
                                        "nk:0",
                                        "nv:0",
                                        "val_in:0",
                                        "key_in:0",
                                        "scl_in:0",
                                    ],
                                    "inputDesc": [
                                        {"dtype": "DT_FLOAT16"},
                                        {"dtype": "DT_FLOAT16"},
                                        {"dtype": "DT_FLOAT16"},
                                        {"dtype": "DT_INT8"},
                                        {
                                            "dtype": "DT_FLOAT16",
                                            "shape": {"dim": ["2", "2048"]},
                                        },
                                    ],
                                    "outputDesc": [
                                        {"name": "v"},
                                        {"name": "k"},
                                        {"name": "s"},
                                    ],
                                }
                            ],
                            "mapping": {
                                "inputs": {},
                                "outputs": {"v_out": "l0_write_kv:0"},
                            },
                        },
                    },
                    {
                        "inputs": [
                            {"arg": {"as_tensor": {"name": "idx_new"}}},
                            {"arg": {"as_tensor": {"name": "idx_hist"}}},
                        ],
                        "outputs": [
                            {"as_tensor": {"name": "grp_out"}},
                            {"as_tensor": {"name": "tail_out"}},
                            {"as_tensor": {"name": "o2"}},
                            {"as_tensor": {"name": "o3"}},
                        ],
                        "ascend_ir": {
                            "ops": [
                                {
                                    "name": "l0_write_index",
                                    "type": "QsaIndexCacheAppendLocalLM",
                                    "input": ["idx_new:0", "idx_hist:0"],
                                    "outputDesc": [
                                        {"name": "groups"},
                                        {"name": "tail"},
                                        {"name": "c"},
                                        {"name": "d"},
                                    ],
                                }
                            ],
                            "mapping": {
                                "inputs": {},
                                "outputs": {
                                    "grp_out": "l0_write_index:0",
                                    "tail_out": "l0_write_index:1",
                                    "o2": "l0_write_index:2",
                                    "o3": "l0_write_index:3",
                                },
                            },
                        },
                    },
                    {
                        "inputs": [
                            {"arg": {"as_tensor": {"name": "q"}}},
                            {"arg": {"as_tensor": {"name": "k_out"}}},
                            {"arg": {"as_tensor": {"name": "s_out"}}},
                            {"arg": {"as_tensor": {"name": "v_out"}}},
                        ],
                        "outputs": [{"as_tensor": {"name": "g_out"}}],
                        "ascend_ir": {
                            "ops": [
                                {
                                    "name": "l0_gather_kv",
                                    "type": "QsaGatherDequantKvLocalLM",
                                    "input": [
                                        "q:0",
                                        "l0_write_kv:1",
                                        "l0_write_kv:2",
                                        "l0_write_kv:0",
                                    ],
                                    "inputDesc": [
                                        {"dtype": "DT_FLOAT16"},
                                        {"dtype": "DT_INT8"},
                                        {
                                            "dtype": "DT_FLOAT16",
                                            "shape": {"dim": ["2", "2048"]},
                                        },
                                        {"dtype": "DT_FLOAT16"},
                                    ],
                                }
                            ],
                            "mapping": {
                                "inputs": {},
                                "outputs": {"g_out": "l0_gather_kv:0"},
                            },
                        },
                    },
                ],
                "outputs": [
                    {"as_tensor": {"name": "v_out"}},
                    {"as_tensor": {"name": "grp_out"}},
                    {"as_tensor": {"name": "tail_out"}},
                ],
            },
            "signature": {
                "output_specs": [
                    {"user_output": {"arg": {"as_tensor": {"name": "v_out"}}}},
                    {"user_output": {"arg": {"as_tensor": {"name": "tail_out"}}}},
                ]
            },
        }
    }
    ep_json = ep_dir / "prefill_ep_json_with_ascend_ir.json"
    ep_json.write_text(json.dumps(doc))
    EP_PASSES.patch_epair_k8v8_inplace(ep_dir, "ut")
    patched = json.loads(ep_json.read_text())
    g = patched["graph_module"]["graph"]
    assert g["tensor_values"]["past_key_values_0_1"]["dtype"] == 1
    assert g["tensor_values"]["qsa_scale_0"]["sizes"][0]["as_int"] == 4
    gather_op = g["nodes"][2]["ascend_ir"]["ops"][0]
    assert gather_op["input"][-1] == "l0_write_kv:0"
    assert gather_op["inputDesc"][2]["shape"]["dim"][0] == "4"
    assert gather_op["inputDesc"][3]["dtype"] == "DT_INT8"
    assert [o["as_tensor"]["name"] for o in g["outputs"]] == ["tail_out"]


def test_relocate_shared_index_and_page_alignment(tmp_path: Path) -> None:
    shared_w = tmp_path / "weight_0.weight"
    span_a, span_b = b"A" * 512, b"B" * 512
    shared_w.write_bytes(span_a + span_b)

    def _mapped(path: Path, _stack):
        return path.read_bytes()

    def _aligned_ranges(_size: int, consts: list[dict]):
        return [(c["start"], c["stop"]) for c in consts]

    idx, sz = RELOC_MOD.build_shared_index(
        shared_w,
        [{"start": 0, "stop": 512}, {"start": 512, "stop": 1024}],
        _mapped,
        _aligned_ranges,
    )
    assert sz == 1024
    assert idx[(512, hashlib.sha256(span_a).digest())] == 0
    assert idx[(512, hashlib.sha256(span_b).digest())] == 512

    src_atc = tmp_path / "atc_verify"
    (src_atc / "weight").mkdir(parents=True)
    (src_atc / "weight" / "delegate_graph_weight_combined").write_bytes(b"")
    (src_atc / "weight" / "SubGraph_1.weight").write_bytes(b"P" * 300)
    (src_atc / "weight" / "weight_0.weight").write_bytes(span_a)
    header = bytearray(256)
    header[:4] = b"IMOD"
    header[82] = 4
    (src_atc / "model.omc").write_bytes(bytes(header) + b"\x00" * 64)

    graph_op = SimpleNamespace(
        type="GraphOp",
        attr={
            "graphop_task_size": SimpleNamespace(i=16),
            "graphop_weight_size": SimpleNamespace(i=0),
            "graphop_special_share_weight_offset": SimpleNamespace(i=0),
            "graphop_special_share_weight_size": SimpleNamespace(i=0),
        },
    )
    fake_model = SimpleNamespace(
        graph=(SimpleNamespace(op=[graph_op]), SimpleNamespace(op=[])),
        attr={
            "task_gen_weight_addr": SimpleNamespace(i=0x1000),
            "task_gen_variable_addr": SimpleNamespace(i=0x2000),
        },
        SerializeToString=lambda: b"PROTO123",
    )
    out_pkg, out_wdir = tmp_path / "out_pkg", tmp_path / "out_pkg" / "weight"
    out_wdir.mkdir(parents=True)
    res = RELOC_MOD.relocate_against_shared(
        src_atc,
        "verify_s4.omc",
        out_pkg,
        out_wdir,
        idx,
        sz,
        load=lambda _p: (fake_model, []),
        aligned_ranges=_aligned_ranges,
        link_tasks=lambda *args: (b"T" * 24, {"relocated": 1}, None),
        plan=lambda *_args: {
            "missing_constants": [],
            "constants": {
                "p0": {"bank": "private", "start": 0, "stop": 300},
                "s0": {"bank": "shared", "start": 0, "stop": 512},
            },
            "variable_resolutions": {},
        },
        partition=lambda *_args: b"X" * 16,
        mapped=_mapped,
        verify_extents=lambda *_args: None,
        Relocations=lambda p, s: (p, s),
        Segment=lambda *args: args,
    )
    assert res["reused_bytes"] == 512
    assert (
        res["sg_bytes"] == 4096
        and (out_wdir / "SubGraph_1.weight").stat().st_size == 4096
    )
    assert graph_op.attr["graphop_special_share_weight_offset"].i == 4096
    assert graph_op.attr["graphop_weight_size"].i == 4096 + 1024
    out_bytes = (out_pkg / "verify_s4.omc").read_bytes()
    assert out_bytes[:4] == b"IMOD"
    assert struct.unpack_from("<I", out_bytes, 76)[0] == len(out_bytes) - 256


def test_qwen4_providers_json_matches_fused_ops_contract() -> None:
    fused_root = QWEN4_ROOT / "fused_ops"
    providers = json.loads((fused_root / "providers.json").read_text())
    assert isinstance(providers, list) and len(providers) > 0
    assert len(providers) == len(set(providers)), "Duplicate entries in providers.json"

    declared_ops: set[str] = set()
    for entry in providers:
        parts = entry.split("/")
        assert (
            len(parts) == 4
            and parts[1:3] == ["packages", "vendors"]
            and parts[0] == parts[3]
        ), entry
        op_name = parts[0]
        assert op_name.endswith("_local_lm"), f"Expected *_local_lm naming: {op_name}"
        op_dir = fused_root / op_name
        assert op_dir.is_dir(), f"Missing fused_ops dir: {op_dir}"
        assert (op_dir / "CMakeLists.txt").is_file()
        assert (op_dir / "op_host").is_dir() and any((op_dir / "op_host").iterdir())
        assert (op_dir / "op_kernel").is_dir() and any((op_dir / "op_kernel").iterdir())
        declared_ops.add(op_name)

    disk_ops = {
        p.name
        for p in fused_root.iterdir()
        if p.is_dir() and p.name.endswith("_local_lm")
    }
    assert declared_ops == disk_ops


def test_build_mtp_shortlist_deterministic_priority_and_validation(
    tmp_path: Path,
) -> None:
    vocab: dict[str, int] = {f"b{i}": i for i in range(256)}
    merges: list[list[str]] = []
    # High-frequency merges assigned high IDs intentionally to verify BPE merge-rank priority over raw ID.
    for rank in range(400):
        tid = 1500 + rank
        left, right = f"m{rank}a", f"m{rank}b"
        vocab[left + right] = tid
        merges.append([left, right])
    # Lower-priority non-merge vocab tokens at intermediate IDs.
    for i in range(256, 1500):
        vocab[f"tok_{i}"] = i
    tok_doc = {
        "added_tokens": [
            {"id": 2040, "content": "<|im_end|>", "special": True},
            {"id": 2041, "content": "</think>", "special": False},
        ],
        "model": {"type": "BPE", "vocab": vocab, "merges": merges},
    }
    tok_path = tmp_path / "tokenizer.json"
    tok_path.write_text(json.dumps(tok_doc), encoding="utf-8")

    ids_a = GEN_WEIGHTS_MOD.build_mtp_shortlist(
        tok_path, size=512, vocab_size=2048, extra_ids=[2046, 2044]
    )
    ids_b = GEN_WEIGHTS_MOD.build_mtp_shortlist(
        tok_path, size=512, vocab_size=2048, extra_ids=[2044, 2046]
    )
    assert np.array_equal(ids_a, ids_b)
    assert ids_a.dtype == np.dtype("<i4") and ids_a.shape == (512,)
    assert np.all(ids_a[:-1] < ids_a[1:])
    assert int(ids_a[0]) >= 0 and int(ids_a[-1]) < 2048

    id_set = set(ids_a.tolist())
    # Tier 1 anchors + added_tokens + Tier 2 all 256 base bytes must be present.
    assert {2040, 2041, 2044, 2046}.issubset(id_set)
    assert set(range(256)).issubset(id_set)
    # Tier 3 fills remaining 512 - 4 - 256 = 252 slots from earliest BPE merges [1500..1751].
    assert set(range(1500, 1752)).issubset(id_set)
    assert 1752 not in id_set

    out_bin = tmp_path / "mtp_shortlist_ids.bin"
    info = GEN_WEIGHTS_MOD.write_mtp_shortlist(
        tok_path, out_bin, size=512, vocab_size=2048, extra_ids=[2044, 2046]
    )
    assert info["size"] == 512 and info["bytes"] == 512 * 4
    loaded = BUILD_MOD.load_shortlist(out_bin, 2048)
    assert loaded == ids_a.tolist()

    # Package verification accepts valid mtp_shortlist_ids.bin and rejects truncated ones.
    pkg = tmp_path / "pkg"
    _make_valid_package(pkg)
    (pkg / "mtp_shortlist_ids.bin").write_bytes(out_bin.read_bytes())
    BUILD_MOD.verify_package(pkg)
    (pkg / "mtp_shortlist_ids.bin").write_bytes(b"\x00\x01\x02")
    with pytest.raises(RuntimeError, match="mtp_shortlist_ids.bin"):
        BUILD_MOD.verify_package(pkg)

    # Reject misaligned or out-of-range shortlist sizes.
    for bad_size in (0, 64, 513, 2048):
        with pytest.raises(ValueError, match="Shortlist size"):
            GEN_WEIGHTS_MOD.build_mtp_shortlist(
                tok_path, size=bad_size, vocab_size=2048
            )

    # Also verify real Qwen fixture tokenizer works cleanly.
    qwen_fixture = (
        REPO_ROOT
        / "tests"
        / "cpp"
        / "engine"
        / "fixtures"
        / "tokenizer"
        / "qwen_fixture_tokenizer.json"
    )
    fx_ids = GEN_WEIGHTS_MOD.build_mtp_shortlist(qwen_fixture, size=320, align=64)
    assert fx_ids.shape == (320,) and np.all(fx_ids[:-1] < fx_ids[1:])
    assert {420, 421}.issubset(set(fx_ids.tolist()))


def test_mtp_draft_readout_fp16_and_npu_greedy_argmax() -> None:
    import sys

    graph_dir = str(QWEN4_ROOT / "graph")
    model_dir = str(QWEN4_ROOT)
    for d in (model_dir, graph_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    import output_head_graph as ohg

    class _FakeGraph:
        def __init__(self, rows: int, scope: str = "draft_step_head") -> None:
            self.rows = rows
            self.scope = scope
            self.inputs: list[tuple[str, tuple[int, ...], str]] = []
            self.ops: list[tuple[str, str, dict, dict]] = []

        def mix(self, residual: str, _mixer):
            return residual, f"{self.scope}_mixed", None

        def input(
            self,
            name: str,
            shape: tuple[int, ...],
            _data=None,
            dtype: str = "DT_FLOAT16",
        ) -> None:
            self.inputs.append((name, tuple(shape), dtype))

        def add_typed(
            self, node: str, kind: str, inputs: dict, outputs: dict, _attrs=None
        ):
            self.ops.append((node, kind, inputs, outputs))
            return tuple(f"{self.scope}_{node}_{p}" for p in outputs)

    for vocab_width in (512, 32768):
        readout = ohg.TextReadout.__new__(ohg.TextReadout)
        readout.token_ids = list(range(vocab_width))
        readout.head = SimpleNamespace(
            is_fp16=True,
            k=2048,
            n=vocab_width,
            packed=bytes(vocab_width * 2048 * 2),
        )
        readout.mixers = {"draft": object()}

        g_fp16 = _FakeGraph(rows=1)
        out_fp16 = BUILD_MOD.append_draft_readout(
            g_fp16, readout, "draft_hidden", greedy_argmax=False
        )
        assert out_fp16.endswith("_logits_3d_y")
        assert [op[1] for op in g_fp16.ops] == ["LmHeadFp16LocalLM", "Reshape"]
        assert g_fp16.ops[0][3]["y"] == ("DT_FLOAT16", (1, vocab_width))
        assert g_fp16.ops[1][3]["y"] == ("DT_FLOAT16", (1, 1, vocab_width))

        g_argmax = _FakeGraph(rows=1)
        out_argmax = BUILD_MOD.append_draft_readout(
            g_argmax, readout, "draft_hidden", greedy_argmax=True
        )
        assert out_argmax.endswith("_head_y")
        assert [op[1] for op in g_argmax.ops] == ["LmHeadFp16LocalLM"]
        assert g_argmax.ops[0][3]["y"] == ("DT_INT32", (1,))

    bad_readout = ohg.TextReadout.__new__(ohg.TextReadout)
    bad_readout.head = SimpleNamespace(
        is_fp16=True, k=2048, n=100, packed=bytes(100 * 2048 * 2)
    )
    bad_readout.mixers = {"draft": object(), "target": object()}
    with pytest.raises(ValueError, match="divisible by 64"):
        bad_readout.append(
            _FakeGraph(rows=1), "draft_hidden", "draft", greedy_argmax=True
        )
    with pytest.raises(ValueError, match="Pass only the residual rows"):
        bad_readout.append(
            _FakeGraph(rows=5), "verify_hidden", "target", greedy_argmax=True
        )


def test_verify_s4_readout_fp16_and_npu_greedy_argmax() -> None:
    import sys

    graph_dir = str(QWEN4_ROOT / "graph")
    model_dir = str(QWEN4_ROOT)
    for d in (model_dir, graph_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    import output_head_graph as ohg

    class _FakeGraph:
        def __init__(self, rows: int, scope: str = "readout") -> None:
            self.rows = rows
            self.scope = scope
            self.inputs: list[tuple[str, tuple[int, ...], str]] = []
            self.ops: list[tuple[str, str, dict, dict]] = []

        def mix(self, residual: str, _mixer):
            return residual, f"{self.scope}_mixed", None

        def input(
            self,
            name: str,
            shape: tuple[int, ...],
            _data=None,
            dtype: str = "DT_FLOAT16",
        ) -> None:
            self.inputs.append((name, tuple(shape), dtype))

        def add_typed(
            self, node: str, kind: str, inputs: dict, outputs: dict, _attrs=None
        ):
            self.ops.append((node, kind, inputs, outputs))
            return tuple(f"{self.scope}_{node}_{p}" for p in outputs)

    vocab_width = 512
    readout = ohg.TextReadout.__new__(ohg.TextReadout)
    readout.token_ids = None
    readout.head = SimpleNamespace(
        is_fp16=True,
        k=2048,
        n=vocab_width,
        packed=bytes(vocab_width * 2048 * 2),
    )
    readout.mixers = {"target": object()}

    # Default verify_s4 keeps FP16 [1, 4, vocab] logits intact.
    g_fp16 = _FakeGraph(rows=4)
    out_fp16 = BUILD_MOD.append_target_readout(
        g_fp16,
        readout,
        "verify_res",
        head_rows=4,
        vocab=vocab_width,
        greedy_argmax=False,
    )
    assert out_fp16.endswith("_logits_3d_y")
    assert [op[1] for op in g_fp16.ops] == ["LmHeadFp16LocalLM", "Reshape"]
    assert g_fp16.ops[0][3]["y"] == ("DT_FLOAT16", (4, vocab_width))
    assert g_fp16.ops[1][3]["y"] == ("DT_FLOAT16", (1, 4, vocab_width))

    # Opt-in --verify-greedy-argmax emits fused LmHeadFp16LocalLM(greedy_argmax=1) -> DT_INT32 [4] with no Reshape.
    g_argmax = _FakeGraph(rows=4)
    out_argmax = BUILD_MOD.append_target_readout(
        g_argmax,
        readout,
        "verify_res",
        head_rows=4,
        vocab=vocab_width,
        greedy_argmax=True,
    )
    assert out_argmax.endswith("_head_y")
    assert [op[1] for op in g_argmax.ops] == ["LmHeadFp16LocalLM"]
    assert g_argmax.ops[0][3]["y"] == ("DT_INT32", (4,))


def test_packed_qsa_gate_a8_optional_last_live_row() -> None:
    import sys

    graph_dir = str(QWEN4_ROOT / "graph")
    if graph_dir not in sys.path:
        sys.path.insert(0, graph_dir)
    import packed_qsa_graph as pqg

    class _FakeGraph:
        def __init__(self, rows: int) -> None:
            self.rows = rows
            self.ops: list[tuple[str, str, dict, dict]] = []

        def add_typed(
            self, node: str, kind: str, inputs: dict, outputs: dict, _attrs=None
        ):
            self.ops.append((node, kind, inputs, outputs))
            return tuple(f"{node}_{p}" for p in outputs)

    # Narrow verify_s4 (last_live=None): omits optional last_live_row input.
    g_narrow = _FakeGraph(rows=4)
    y_narrow, s_narrow = pqg.append_gate_a8(
        g_narrow, "attn_ctx", "gate_in", last_live=None
    )
    assert (y_narrow, s_narrow) == ("context_gate_a8_y", "context_gate_a8_scale")
    assert len(g_narrow.ops) == 1
    assert g_narrow.ops[0][1] == "QsaSigmoidGateQuantLocalLM"
    assert g_narrow.ops[0][2] == {"attention": "attn_ctx", "gate": "gate_in"}
    assert g_narrow.ops[0][3] == {
        "y": ("DT_INT8", (4, 4096)),
        "scale": ("DT_FLOAT", (4,)),
    }

    # Wide prefill (last_live="output_pos"): wires optional last_live_row input.
    g_wide = _FakeGraph(rows=2048)
    y_wide, s_wide = pqg.append_gate_a8(
        g_wide, "attn_ctx", "gate_in", last_live="output_pos"
    )
    assert (y_wide, s_wide) == ("context_gate_a8_y", "context_gate_a8_scale")
    assert len(g_wide.ops) == 1
    assert g_wide.ops[0][1] == "QsaSigmoidGateQuantLocalLM"
    assert g_wide.ops[0][2] == {
        "attention": "attn_ctx",
        "gate": "gate_in",
        "last_live_row": "output_pos",
    }
    assert g_wide.ops[0][3] == {
        "y": ("DT_INT8", (2048, 4096)),
        "scale": ("DT_FLOAT", (2048,)),
    }


def test_hc_wide_two_kernel_packing_and_boundary_fusion(tmp_path: Path) -> None:
    import sys
    import torch

    graph_dir = str(QWEN4_ROOT / "graph")
    if graph_dir not in sys.path:
        sys.path.insert(0, graph_dir)
    from gated_residual_graph import (
        GatedResidualGraph,
        HIDDEN,
        RANK,
        RESIDUAL,
        STREAMS,
        pack_w_down_nz,
        pack_w_up_ninner_fp16,
    )
    from hc_boundary_fusion import fuse_hc_boundaries
    from native_graph import epair_metadata, graph_writer

    down = (
        torch.arange(RANK * RESIDUAL, dtype=torch.float32)
        .reshape(RANK, RESIDUAL)
        .fmod(7.0)
        .to(torch.float16)
    )
    inject = torch.ones((STREAMS, RESIDUAL), dtype=torch.float16)
    up = (
        torch.arange(RESIDUAL * RANK, dtype=torch.float32)
        .reshape(RESIDUAL, RANK)
        .fmod(5.0)
        .to(torch.float16)
    )
    wd = pack_w_down_nz(down, inject)
    wu = pack_w_up_ninner_fp16(up)
    assert wd.shape == (32, 69632) and wd.dtype == np.dtype("<f2")
    assert wu.shape == (512, 256, 16) and wu.dtype == np.dtype("<f2")

    params = SimpleNamespace(
        norm=torch.zeros((RESIDUAL,), dtype=torch.float16),
        down=down,
        up=up,
        inject=inject,
        epsilon=1e-6,
    )
    writer = graph_writer(QWEN4_ROOT / "fused_ops")
    g = GatedResidualGraph(
        writer(epair_metadata()), 128, "l0", wide_upmix_last_live="output_pos"
    )
    g.input("res", (128, RESIDUAL))
    g.input("delta0", (128, HIDDEN))
    g.input("delta1", (128, HIDDEN))
    g.input("output_pos", (1,), dtype="DT_INT32")
    _, m0, g0, c0, s0 = g.mix("res", params, output_a8=True)
    u0 = g.update("res", "delta0", g0)
    g2 = GatedResidualGraph(g.graph, 128, "l0_moe", wide_upmix_last_live="output_pos")
    g2.specs = g.specs
    _, m1, g1 = g2.mix(u0, params, output_a8=False)
    u1 = g2.update(u0, "delta1", g1)
    ep = tmp_path / "ep"
    g.graph.save(ep, [u1, m0, c0, s0, m1])

    doc = json.loads((ep / "prefill_ep_json_with_ascend_ir.json").read_text())
    fused = fuse_hc_boundaries(doc["graph_module"], last_live_row="output_pos")
    assert fused == 1
    ops = [n["ascend_ir"]["ops"][0] for n in doc["graph_module"]["graph"]["nodes"]]
    types = [op["type"] for op in ops]
    assert types == [
        "MhcAddRmsNormDownInjectLocalLM",
        "MhcUpMixNzQuantLocalLM",
        "MhcAddRmsNormDownInjectLocalLM",
        "MhcUpMixNzQuantLocalLM",
        "MhcResidualAddLocalLM",
    ]
    assert ops[0]["attr"]["has_residual"]["i"] == "0"
    assert len(ops[0]["input"]) == 4
    assert ops[1]["attr"]["emit_a8"]["i"] == "1"
    assert ops[2]["attr"]["has_residual"]["i"] == "1"
    assert len(ops[2]["input"]) == 6
    assert [d["name"] for d in ops[2]["inputDesc"]] == [
        "residual",
        "gain",
        "w_down",
        "last_live_row",
        "delta",
        "prev_gates",
    ]
    assert ops[3]["attr"]["emit_a8"]["i"] == "0"
    assert ops[3]["input"][0] == f"{ops[2]['name']}:1"
    assert ops[3]["input"][1] == f"{ops[2]['name']}:2"
    assert ops[4]["input"][0] == f"{ops[2]['name']}:0"
    assert ops[4]["input"][2] == f"{ops[2]['name']}:3"


def test_wide_qsa_compact_single_launch_and_k8v8_patch(tmp_path: Path) -> None:
    import sys

    graph_dir = str(QWEN4_ROOT / "graph")
    if graph_dir not in sys.path:
        sys.path.insert(0, graph_dir)
    from epair_256k_passes import patch_epair_k8v8_inplace
    from gated_residual_graph import GatedResidualGraph
    from native_graph import epair_metadata, graph_writer
    from packed_qsa_graph import (
        CODE_SHAPE,
        SCALE_SHAPE,
        VALUE_SHAPE,
        append_packed_cache,
    )
    from qsa_native_graph import (
        GROUP_BUDGET,
        HEAD_WIDTH,
        INDEX_HEADS,
        INDEX_WIDTH,
        KV_HEADS,
        QUERY_HEADS,
        append_select,
    )
    from qsa_prefill_graph import CAPACITY, append_single_launch_fold

    rows = 128
    writer = graph_writer(QWEN4_ROOT / "fused_ops")
    g = GatedResidualGraph(
        writer(epair_metadata()), rows, "layer_03", wide_upmix_last_live="output_pos"
    )
    g.input("query", (rows, QUERY_HEADS, HEAD_WIDTH))
    g.input("key", (KV_HEADS, rows, HEAD_WIDTH))
    g.input("value", (KV_HEADS, rows, HEAD_WIDTH))
    g.input("patches", (rows // 4, INDEX_WIDTH))
    g.input("index_query", (rows * INDEX_HEADS, INDEX_WIDTH))
    g.input("past_key_values_3_0", CODE_SHAPE, dtype="DT_INT8")
    g.input("qsa_scale_in_layer_3", SCALE_SHAPE, dtype="DT_FLOAT")
    g.input("past_key_values_3_1", VALUE_SHAPE, dtype="DT_FLOAT16")
    g.input("qsa_index_in_layer_3", (CAPACITY // 4, INDEX_WIDTH), dtype="DT_FLOAT16")
    g.input("extent", (2,), dtype="DT_INT32")
    g.input("output_pos", (1,), dtype="DT_INT32")
    banks, valid, length = append_packed_cache(
        g,
        "key",
        "value",
        "patches",
        "past_key_values_3_0",
        "qsa_scale_in_layer_3",
        "past_key_values_3_1",
        "qsa_index_in_layer_3",
        "extent",
        last_live="output_pos",
    )
    codes, scales, values, groups = banks
    ids = append_select(
        g,
        "index_query",
        groups,
        valid,
        group_bits=True,
        last_live="output_pos",
        compact_ids=True,
    )
    ctx = append_single_launch_fold(
        g,
        "query",
        codes,
        scales,
        values,
        ids,
        length,
        "extent",
        fresh_key="key",
        fresh_value="value",
    )
    ep = tmp_path / "ep_qsa"
    g.graph.save(ep, [ctx, codes, values, scales, groups])
    patch_epair_k8v8_inplace(ep, "test_qsa")

    doc = json.loads((ep / "prefill_ep_json_with_ascend_ir.json").read_text())
    tv = doc["graph_module"]["graph"]["tensor_values"]
    assert tv[ids]["dtype"] == 28
    assert [d["as_int"] for d in tv[ids]["sizes"]] == [rows, GROUP_BUDGET]
    ops = {
        n["ascend_ir"]["ops"][0]["type"]: n["ascend_ir"]["ops"][0]
        for n in doc["graph_module"]["graph"]["nodes"]
    }
    assert ops["QsaIndexTopKPrefillLocalLM"]["attr"]["compact_ids"]["i"] == "1"
    fold = ops["QsaSparseAttnPrefillLocalLM"]
    assert fold["name"].endswith("_fold_all")
    assert len(fold["input"]) == 10
    assert fold["inputDesc"][0]["shape"]["dim"] == [
        str(rows),
        str(QUERY_HEADS),
        str(HEAD_WIDTH),
    ]
    assert fold["inputDesc"][5]["dtype"] == "DT_UINT16"
    assert fold["inputDesc"][9]["name"] == "kv_sync"


def test_wide_ple_two_op_fusion(monkeypatch) -> None:
    import sys
    import torch

    graph_dir = str(QWEN4_ROOT / "graph")
    if graph_dir not in sys.path:
        sys.path.insert(0, graph_dir)
    import ple_native_graph as png
    from gated_residual_graph import RESIDUAL

    class _FakeGraph:
        def __init__(self, rows: int) -> None:
            self.rows = rows
            self.scope = "layer_01"
            self.ops: list[tuple[str, str, dict, dict, dict | None]] = []

        def input(self, _name, _shape, _val=None, _dtype="DT_FLOAT16") -> None:
            pass

        def add(self, node, kind, inputs, outputs, attrs=None):
            self.ops.append((node, kind, inputs, outputs, attrs))
            return tuple(f"{node}_{p}" for p in outputs)

        def add_typed(self, node, kind, inputs, outputs, attrs=None):
            self.ops.append((node, kind, inputs, outputs, attrs))
            return tuple(f"{node}_{p}" for p in outputs)

    gains = tuple(torch.zeros((RESIDUAL,), dtype=torch.float16) for _ in range(3))
    taps = torch.zeros((4, RESIDUAL), dtype=torch.float16)
    g_wide = _FakeGraph(2048)
    out, ckpt = png.append_ple_after_projection(
        g_wide,
        "k",
        "res",
        "v",
        "hist",
        "live",
        gains,
        taps,
        1e-6,
        last_live="output_pos",
        fuse_residual=True,
    )
    assert [op[1] for op in g_wide.ops] == [
        "PleStateNormGateLocalLM",
        "PleStatefulDilatedConv1dLocalLM",
    ]
    assert g_wide.ops[1][4] == {"fuse_residual": {"i": "1"}}
    assert out == "dilated_conv_output" and ckpt == "dilated_conv_history_checkpoints"

    g_narrow = _FakeGraph(4)
    out_n, ckpt_n = png.append_ple_after_projection(
        g_narrow,
        "k",
        "res",
        "v",
        "hist",
        "live",
        gains,
        taps,
        1e-6,
        last_live=None,
        fuse_residual=True,
    )
    assert [op[1] for op in g_narrow.ops] == ["PleDecodeFusedLocalLM"]
    assert g_narrow.ops[0][4] == {"epsilon": {"f": 1e-6}, "fuse_residual": {"i": "1"}}
    assert (
        out_n == "ple_decode_fused_output"
        and ckpt_n == "ple_decode_fused_history_checkpoints"
    )

    projections = [
        SimpleNamespace(k=2048, n=n, packed=b"", is_fp16=True) for n in (RESIDUAL, 2048)
    ]

    def build_ple(rows, mode):
        monkeypatch.setenv("QWEN4_PLE_PREFILL_FUSED", mode)
        graph = _FakeGraph(rows)
        result = png.append_ple(
            graph,
            "emb",
            "res",
            "hist",
            "live",
            projections,
            gains,
            taps,
            1e-6,
            last_live="output_pos",
            fuse_residual=True,
        )
        return graph.ops, result

    assert build_ple(128, "0") == build_ple(128, "4")
    for rows in (256, 512, 1024, 2048, 4096, 8192):
        plain, original = build_ple(rows, "0")
        fused, result = build_ple(rows, "4")
        assert result == original and fused[-1][3] == plain[-1][3]
        assert [op[1] for op in fused] == [
            "Fp16MatmulNzPrefillLocalLM",
            "PleValuePrefillLocalLM",
        ]
        assert (
            fused[0][4]["weight_layout"]["i"] == "4"
            and plain[0][4]["weight_layout"]["i"] == "3"
        )
        assert fused[1][2]["value_weight"] == plain[1][2]["x2"]
    projections[1].is_fp16 = False
    with pytest.raises(ValueError, match="FP16"):
        build_ple(4096, "4")

    g_fallback = _FakeGraph(8)
    png.append_ple_after_projection(
        g_fallback, "k", "res", "v", "hist", "live", gains, taps, 1e-6, last_live=None
    )
    assert [op[1] for op in g_fallback.ops] == [
        "MhcRmsNormLocalLM",
        "MhcRmsNormLocalLM",
        "PleStreamGateLocalLM",
        "MhcRmsNormLocalLM",
        "PleDilatedConv1dLocalLM",
    ]


def test_wide_gdn_resident_and_conv_only_commit(tmp_path: Path) -> None:
    import sys
    import torch

    graph_dir = str(QWEN4_ROOT / "graph")
    if graph_dir not in sys.path:
        sys.path.insert(0, graph_dir)
    from gated_residual_graph import GatedResidualGraph, HIDDEN, RANK, RESIDUAL, STREAMS
    from gdn_layer_graph import CHANNELS, CONV_STATE, GDN_STATE, HEADS, PACKED, WIDTH
    from gdn_prefill_layer_graph import append_wide_gdn
    from native_graph import epair_metadata, graph_writer

    rows = 128
    params = SimpleNamespace(
        norm=torch.zeros((RESIDUAL,), dtype=torch.float16),
        down=torch.zeros((RANK, RESIDUAL), dtype=torch.float16),
        up=torch.zeros((RESIDUAL, RANK), dtype=torch.float16),
        inject=torch.zeros((STREAMS, RESIDUAL), dtype=torch.float16),
        epsilon=1e-6,
    )
    dense = {
        "qkv": SimpleNamespace(
            packed=bytes(PACKED * (HIDDEN // 2)),
            scales=bytes(PACKED * (HIDDEN // 128) * 8),
            n=PACKED,
            k=HIDDEN,
            group=128,
            is_fp16=False,
        ),
        "z": SimpleNamespace(
            packed=bytes(CHANNELS * (HIDDEN // 2)),
            scales=bytes(CHANNELS * (HIDDEN // 128) * 8),
            n=CHANNELS,
            k=HIDDEN,
            group=128,
            is_fp16=False,
        ),
        "out": SimpleNamespace(
            packed=bytes(HIDDEN * (CHANNELS // 2)),
            scales=bytes(HIDDEN * (CHANNELS // 128) * 8),
            n=HIDDEN,
            k=CHANNELS,
            group=128,
            is_fp16=False,
        ),
    }
    other = {
        "conv": torch.zeros((PACKED, 1, 4), dtype=torch.float16),
        "a": torch.zeros((HEADS, HIDDEN), dtype=torch.float16),
        "b": torch.zeros((HEADS, HIDDEN), dtype=torch.float16),
        "bias": torch.zeros((HEADS,), dtype=torch.float32),
        "negative_a": -torch.ones((HEADS,), dtype=torch.float32),
        "gain": torch.ones((WIDTH,), dtype=torch.float16),
    }
    writer = graph_writer(QWEN4_ROOT / "fused_ops")
    g = GatedResidualGraph(
        writer(epair_metadata()), rows, "layer_00", wide_upmix_last_live="output_pos"
    )
    g.input("res", (rows, RESIDUAL))
    g.input("conv_in", CONV_STATE)
    g.input("gdn_in", GDN_STATE, dtype="DT_FLOAT")
    g.input("output_pos", (1,), dtype="DT_INT32")
    cur, c_out, g_out = append_wide_gdn(
        g,
        "res",
        "conv_in",
        "gdn_in",
        "output_pos",
        params,
        dense,
        other,
        fused_gate=True,
    )
    ep = tmp_path / "ep_gdn"
    g.graph.save(ep, [cur, c_out, g_out])
    doc = json.loads((ep / "prefill_ep_json_with_ascend_ir.json").read_text())
    ops = [n["ascend_ir"]["ops"][0] for n in doc["graph_module"]["graph"]["nodes"]]
    types = [op["type"] for op in ops]
    assert "GdnResidentPrefillLocalLM" in types
    assert "GdnStateSelectFp16LocalLM" not in types
    assert "ChunkGatedDeltaRuleLocalLM" not in types
    assert "RmsNorm" not in types
    assert "GdnGateBetaDecayLocalLM" not in types
    assert "GdnRmsNormSiluMulQuantLocalLM" not in types
    assert "GdnStateCommitLocalLM" not in types
    assert "StridedSlice" not in types
    assert "MatmulW4a8LiveLocalLM" not in types
    qkv_op = next(op for op in ops if op["type"] == "W4a8QkvConv1dSiluSplitLocalLM")
    assert qkv_op["attr"]["norm_qk"]["i"] == "1"
    assert [d["name"] for d in qkv_op["inputDesc"]] == [
        "x",
        "packed_x2",
        "bias",
        "x1_scale",
        "x2_scale",
        "state",
        "filter",
        "last_live_row",
        "z_packed_x2",
        "z_bias",
        "z_x2_scale",
    ]
    assert [d["name"] for d in qkv_op["outputDesc"]] == [
        "q",
        "next_state",
        "k",
        "v",
        "z",
    ]
    assert qkv_op["outputDesc"][1]["shape"]["dim"] == [str(d) for d in CONV_STATE]
    assert qkv_op["outputDesc"][4]["shape"]["dim"] == [str(rows), str(CHANNELS)]
    gate_op = next(op for op in ops if op["type"] == "MatmulFp16GdnGateLocalLM")
    assert [d["name"] for d in gate_op["inputDesc"]] == [
        "x",
        "w",
        "last_live_row",
        "dt_bias",
        "negative_a",
    ]
    assert [d["name"] for d in gate_op["outputDesc"]] == ["beta", "g"]
    out_op = next(op for op in ops if op["type"] == "GdnOutFusedW4a8LocalLM")
    assert [d["name"] for d in out_op["inputDesc"]] == [
        "recurrent",
        "z",
        "gain",
        "packed_x2",
        "bias",
        "x2_scale",
        "last_live_row",
    ]
    assert [d["name"] for d in out_op["outputDesc"]] == ["y"]


def test_draft_prefill_s8192_panel_streamed_zero_copy_graph(tmp_path: Path) -> None:
    """Wide draft_prefill (rows=8192) streams 4x2048 panels through fused MtpDualRmsNormMatmulLocalLM
    and HC, fuses K/V/Index[512:640]+RoPE into MtpQsaKvProjRopeLocalLM, shares all weights once
    (0 B weight repack), avoids StridedSlice on (32768, 2048), and gathers 16 KiB last_residual."""
    torch = pytest.importorskip("torch")
    from collections import Counter
    from types import SimpleNamespace

    from draft_cache_graph import add_cache_inputs, append_draft_cache
    from gated_residual_graph import GatedResidualGraph, HIDDEN, RANK, RESIDUAL, STREAMS
    from native_graph import epair_metadata, graph_writer
    from qsa_native_graph import HEAD_WIDTH, INDEX_WIDTH, KV_HEADS
    from qsa_prefill_graph import CAPACITY
    from w4a8_graph import Fp16DenseWeight

    proj = SimpleNamespace(
        hidden_gain=torch.zeros((RESIDUAL,), dtype=torch.float16),
        embedding_gain=torch.zeros((HIDDEN,), dtype=torch.float16),
        epsilon=1e-6,
        hidden_proj=Fp16DenseWeight(
            torch.zeros((HIDDEN, HIDDEN), dtype=torch.float16), "mtp.fc_hidden.weight"
        ),
        embedding_proj=Fp16DenseWeight(
            torch.zeros((HIDDEN, HIDDEN), dtype=torch.float16),
            "mtp.fc_embedding.weight",
        ),
    )
    qsa = SimpleNamespace(
        hc=SimpleNamespace(
            norm=torch.zeros((RESIDUAL,), dtype=torch.float16),
            down=torch.zeros((RANK, RESIDUAL), dtype=torch.float16),
            up=torch.zeros((RESIDUAL, RANK), dtype=torch.float16),
            inject=torch.zeros((STREAMS, RESIDUAL), dtype=torch.float16),
            epsilon=1e-6,
        ),
        weights={
            "key": Fp16DenseWeight(
                torch.zeros((KV_HEADS * HEAD_WIDTH, HIDDEN), dtype=torch.float16), "k"
            ),
            "value": Fp16DenseWeight(
                torch.zeros((KV_HEADS * HEAD_WIDTH, HIDDEN), dtype=torch.float16), "v"
            ),
            "index": Fp16DenseWeight(
                torch.zeros((768, HIDDEN), dtype=torch.float16), "idx"
            ),
        },
        gains=(
            torch.zeros((HEAD_WIDTH,), dtype=torch.float16),
            torch.zeros((HEAD_WIDTH,), dtype=torch.float16),
            torch.zeros((INDEX_WIDTH,), dtype=torch.float16),
            torch.zeros((INDEX_WIDTH,), dtype=torch.float16),
        ),
        epsilon=1e-6,
    )
    writer = graph_writer(QWEN4_ROOT / "fused_ops")

    # Verify s8192 (4x2048 panels) and smaller gears (128, 256, 1024, 2048 -> 1 panel, 0 ConcatD).
    for rows, exp_panels in ((8192, 4), (2048, 1), (1024, 1), (256, 1), (128, 1)):
        g = GatedResidualGraph(
            writer(epair_metadata()),
            rows,
            "draft_prefill",
            narrow_up_packed=False,
            wide_upmix_last_live="last_live_row",
        )
        g.input("target_residual", (rows, RESIDUAL))
        g.input("next_embedding", (1, rows, HIDDEN))
        dnames = add_cache_inputs(g, CAPACITY)
        g.input("last_live_row", (1,), dtype="DT_INT32")
        g.input("previous_target_residual", (1, RESIDUAL))
        g.input("draft_shift_mode", (1,), dtype="DT_INT32")
        g.input("draft_last_target_row", (1,), dtype="DT_INT32")
        banks, tail_ckpt, last_res = append_draft_cache(
            g,
            proj,
            qsa,
            "target_residual",
            "next_embedding",
            dnames,
            "draft_tail",
            "draft_rope",
            "draft_group_rope",
            "draft_extent",
            last_live="last_live_row",
            previous_residual="previous_target_residual",
            shift_mode="draft_shift_mode",
            last_target_row="draft_last_target_row",
        )
        ep = tmp_path / f"ep_draft_prefill_s{rows}"
        g.graph.save(ep, [*banks, tail_ckpt, last_res])
        doc = json.loads((ep / "prefill_ep_json_with_ascend_ir.json").read_text())
        ops = [n["ascend_ir"]["ops"][0] for n in doc["graph_module"]["graph"]["nodes"]]
        counts = Counter(op["type"] for op in ops)

        assert counts["MtpDualRmsNormMatmulLocalLM"] == exp_panels
        assert counts["MtpDualRmsNormLocalLM"] == 0
        assert counts["MtpResidualAddLocalLM"] == 0
        assert counts["MhcAddRmsNormDownInjectLocalLM"] == exp_panels
        assert counts["MhcUpMixNzQuantLocalLM"] == exp_panels
        assert counts["Fp16MatmulNzPrefillLocalLM"] == 0
        assert counts["MtpQsaKvProjRopeLocalLM"] == 1
        assert counts["QsaKvRmsNormRopeLocalLM"] == 0
        assert counts["QsaIndexKeyCompressLocalLM"] == 1
        assert counts["QsaKvCacheAppendLocalLM"] == 1
        assert counts["QsaIndexCacheAppendLocalLM"] == 1
        assert counts["GatherLocalLM"] == 1
        assert counts["ConcatD"] == (1 if exp_panels > 1 else 0)
        assert counts["StridedSlice"] == 0

        fused_ops = [op for op in ops if op["type"] == "MtpDualRmsNormMatmulLocalLM"]
        p_size = 2048 if rows > 2048 else rows
        assert [int(op["attr"]["row_offset"]["i"]) for op in fused_ops] == [
            i * p_size for i in range(exp_panels)
        ]
        assert [int(op["attr"]["panel_rows"]["i"]) for op in fused_ops] == [
            p_size
        ] * exp_panels
        for op in fused_ops:
            assert [d["name"] for d in op["inputDesc"]] == [
                "residual",
                "embedding",
                "hidden_gain",
                "embedding_gain",
                "hidden_weight",
                "token_weight",
                "last_live_row",
                "previous_residual",
                "shift_mode",
            ]
            assert op["inputDesc"][1]["shape"]["dim"] == ["1", str(rows), "2048"]

        kv_ops = [op for op in ops if op["type"] == "MtpQsaKvProjRopeLocalLM"]
        assert len(kv_ops) == 1
        assert [d["name"] for d in kv_ops[0]["inputDesc"]] == [
            "mixed",
            "k_weight",
            "v_weight",
            "index_weight",
            "rotary",
            "key_gain",
            "last_live_row",
        ]

        # Shared weights must be registered only once with canonical names (0 B weight repack).
        tv = doc["graph_module"]["graph"]["tensor_values"]
        for shared_w in (
            "draft_prefill_draft_hidden_fp16_weight",
            "draft_prefill_draft_token_fp16_weight",
            "draft_prefill_project_key_fp16_weight",
            "draft_prefill_project_value_fp16_weight",
            "draft_prefill_project_index_fp16_weight",
            "draft_prefill_down_nz_weight",
            "draft_prefill_up_nz_weight",
        ):
            assert shared_w in tv
        assert not any("_p1_" in k and "weight" in k for k in tv)


def test_epair_256k_fused_qsa_proj_k8v8_inplace_patch(tmp_path: Path) -> None:
    """Verify W4a8QsaKvNormRopeAppendLocalLM + Fp16QsaIdxPrepAppendLocalLM survive patch_epair_k8v8_inplace."""
    ep_dir = tmp_path / "epair_fused"
    ep_dir.mkdir()
    kv_inputs = [{"arg": {"as_tensor": {"name": f"in_{i}"}}} for i in range(15)]
    kv_inputs[10] = {"arg": {"as_tensor": {"name": "past_key_values_0_1"}}}
    kv_inputs[11] = {"arg": {"as_tensor": {"name": "past_key_values_0_0"}}}
    kv_inputs[12] = {"arg": {"as_tensor": {"name": "qsa_scale_0"}}}
    kv_ir_in = [f"in_{i}:0" for i in range(15)]
    kv_ir_in[10] = "val_in:0"
    kv_ir_in[11] = "key_in:0"
    kv_ir_in[12] = "scl_in:0"
    kv_in_desc = [{"dtype": "DT_FLOAT16"} for _ in range(15)]
    kv_in_desc[10] = {"dtype": "DT_FLOAT16"}
    kv_in_desc[11] = {"dtype": "DT_INT8"}
    kv_in_desc[12] = {"dtype": "DT_FLOAT", "shape": {"dim": ["2", "262144"]}}

    idx_inputs = [{"arg": {"as_tensor": {"name": f"idx_in_{i}"}}} for i in range(10)]
    idx_inputs[7] = {"arg": {"as_tensor": {"name": "idx_hist"}}}
    idx_ir_in = [f"idx_in_{i}:0" for i in range(10)]
    idx_ir_in[7] = "idx_hist:0"

    doc = {
        "graph_module": {
            "graph": {
                "tensor_values": {
                    "past_key_values_0_0": {"dtype": 1},
                    "past_key_values_0_1": {"dtype": 5},
                    "qsa_scale_0": {
                        "dtype": 6,
                        "sizes": [{"as_int": 2}, {"as_int": 262144}],
                    },
                },
                "nodes": [
                    {
                        "inputs": kv_inputs,
                        "outputs": [
                            {"as_tensor": {"name": "fk_out"}},
                            {"as_tensor": {"name": "fv_out"}},
                            {"as_tensor": {"name": "v_out"}},
                            {"as_tensor": {"name": "k_out"}},
                            {"as_tensor": {"name": "s_out"}},
                        ],
                        "ascend_ir": {
                            "ops": [
                                {
                                    "name": "l0_write_kv",
                                    "type": "W4a8QsaKvNormRopeAppendLocalLM",
                                    "input": kv_ir_in,
                                    "inputDesc": kv_in_desc,
                                    "outputDesc": [
                                        {"name": "fresh_key"},
                                        {"name": "fresh_value"},
                                        {"name": "next_value"},
                                        {"name": "next_codes"},
                                        {"name": "next_scales"},
                                    ],
                                }
                            ],
                            "mapping": {
                                "inputs": {},
                                "outputs": {
                                    "fk_out": "l0_write_kv:0",
                                    "fv_out": "l0_write_kv:1",
                                    "v_out": "l0_write_kv:2",
                                    "k_out": "l0_write_kv:3",
                                    "s_out": "l0_write_kv:4",
                                },
                            },
                        },
                    },
                    {
                        "inputs": idx_inputs,
                        "outputs": [
                            {"as_tensor": {"name": "grp_out"}},
                            {"as_tensor": {"name": "iq_out"}},
                            {"as_tensor": {"name": "ckpt_out"}},
                            {"as_tensor": {"name": "valid_out"}},
                            {"as_tensor": {"name": "kvr_out"}},
                            {"as_tensor": {"name": "len_out"}},
                        ],
                        "ascend_ir": {
                            "ops": [
                                {
                                    "name": "l0_write_index",
                                    "type": "Fp16QsaIdxPrepAppendLocalLM",
                                    "input": idx_ir_in,
                                    "outputDesc": [
                                        {"name": "groups"},
                                        {"name": "index_query"},
                                        {"name": "tail_checkpoints"},
                                        {"name": "valid_tokens"},
                                        {"name": "kv_range"},
                                        {"name": "length"},
                                    ],
                                }
                            ],
                            "mapping": {
                                "inputs": {},
                                "outputs": {
                                    "grp_out": "l0_write_index:0",
                                    "iq_out": "l0_write_index:1",
                                    "ckpt_out": "l0_write_index:2",
                                    "valid_out": "l0_write_index:3",
                                    "kvr_out": "l0_write_index:4",
                                    "len_out": "l0_write_index:5",
                                },
                            },
                        },
                    },
                    {
                        "inputs": [
                            {"arg": {"as_tensor": {"name": "q"}}},
                            {"arg": {"as_tensor": {"name": "k_out"}}},
                            {"arg": {"as_tensor": {"name": "s_out"}}},
                            {"arg": {"as_tensor": {"name": "ext"}}},
                            {"arg": {"as_tensor": {"name": "v_out"}}},
                            {"arg": {"as_tensor": {"name": "idx_ids"}}},
                            {"arg": {"as_tensor": {"name": "len_out"}}},
                            {"arg": {"as_tensor": {"name": "fk_out"}}},
                            {"arg": {"as_tensor": {"name": "fv_out"}}},
                        ],
                        "outputs": [{"as_tensor": {"name": "ctx_out"}}],
                        "ascend_ir": {
                            "ops": [
                                {
                                    "name": "l0_fold",
                                    "type": "QsaSparseAttnPrefillLocalLM",
                                    "input": [
                                        "q:0",
                                        "l0_write_kv:3",
                                        "l0_write_kv:4",
                                        "ext:0",
                                        "l0_write_kv:2",
                                        "idx_ids:0",
                                        "l0_write_index:5",
                                        "l0_write_kv:0",
                                        "l0_write_kv:1",
                                    ],
                                    "inputDesc": [
                                        {"dtype": "DT_FLOAT16"},
                                        {"dtype": "DT_INT8"},
                                        {
                                            "dtype": "DT_FLOAT",
                                            "shape": {"dim": ["2", "262144"]},
                                        },
                                        {"dtype": "DT_INT32"},
                                        {"dtype": "DT_FLOAT16"},
                                        {"dtype": "DT_INT32"},
                                        {"dtype": "DT_INT64"},
                                        {"dtype": "DT_FLOAT16"},
                                        {"dtype": "DT_FLOAT16"},
                                    ],
                                }
                            ],
                            "mapping": {
                                "inputs": {},
                                "outputs": {"ctx_out": "l0_fold:0"},
                            },
                        },
                    },
                ],
                "outputs": [
                    {"as_tensor": {"name": "v_out"}},
                    {"as_tensor": {"name": "k_out"}},
                    {"as_tensor": {"name": "s_out"}},
                    {"as_tensor": {"name": "grp_out"}},
                    {"as_tensor": {"name": "ckpt_out"}},
                ],
            },
            "signature": {
                "output_specs": [
                    {"user_output": {"arg": {"as_tensor": {"name": "v_out"}}}},
                    {"user_output": {"arg": {"as_tensor": {"name": "ckpt_out"}}}},
                ]
            },
        }
    }
    ep_json = ep_dir / "prefill_ep_json_with_ascend_ir.json"
    ep_json.write_text(json.dumps(doc))
    EP_PASSES.patch_epair_k8v8_inplace(ep_dir, "ut_fused")
    patched = json.loads(ep_json.read_text())
    g = patched["graph_module"]["graph"]
    kv_op = g["nodes"][0]["ascend_ir"]["ops"][0]
    idx_op = g["nodes"][1]["ascend_ir"]["ops"][0]
    fold_op = g["nodes"][2]["ascend_ir"]["ops"][0]
    assert kv_op["inputDesc"][10]["dtype"] == "DT_INT8"
    assert kv_op["inputDesc"][12]["shape"]["dim"][0] == "4"
    assert [d["name"] for d in kv_op["outputDesc"]] == [
        "fresh_key",
        "fresh_value",
        "kv_sync",
    ]
    assert [d["name"] for d in idx_op["outputDesc"]] == [
        "index_query",
        "tail_checkpoints",
        "valid_tokens",
        "kv_range",
        "length",
    ]
    assert fold_op["input"][1] == "key_in:0"
    assert fold_op["input"][2] == "scl_in:0"
    assert fold_op["input"][4] == "val_in:0"
    assert fold_op["input"][6] == "l0_write_index:4"
    assert fold_op["input"][7] == "l0_write_kv:0"
    assert fold_op["input"][8] == "l0_write_kv:1"
    assert fold_op["input"][9] == "l0_write_kv:2"
    assert [o["as_tensor"]["name"] for o in g["outputs"]] == ["ckpt_out"]


def test_wide_qsa_pillar1_four_fused_ops_and_k8v8_patch(tmp_path: Path) -> None:
    """End-to-end graph builder + patch_epair_k8v8_inplace test for all 4 fused Pillar-1 QSA ops."""
    import sys

    graph_dir = str(QWEN4_ROOT / "graph")
    if graph_dir not in sys.path:
        sys.path.insert(0, graph_dir)
    from epair_256k_passes import patch_epair_k8v8_inplace
    from gated_residual_graph import GatedResidualGraph, HIDDEN, RANK
    from native_graph import epair_metadata, graph_writer
    from packed_qsa_graph import CODE_SHAPE, SCALE_SHAPE, VALUE_SHAPE, append_attention
    from qsa_native_graph import HEAD_WIDTH, INDEX_WIDTH, KV_HEADS, QUERY_HEADS
    from qsa_prefill_graph import CAPACITY
    from w4a8_graph import Fp16DenseWeight, GROUP

    class _DummyW4:
        is_fp16 = False
        is_prepacked = True

        def __init__(self, n: int, k: int) -> None:
            self.n = n
            self.k = k
            self.packed = bytes(n * (k // 2))
            self.scales = bytes((k // GROUP) * n * 8)

    class _DummyQsa:
        epsilon = 1e-6
        hc = None

        def __init__(self) -> None:
            ch = QUERY_HEADS * HEAD_WIDTH
            self.weights = {
                "query": _DummyW4(2 * ch, HIDDEN),
                "key": _DummyW4(KV_HEADS * HEAD_WIDTH, HIDDEN),
                "value": _DummyW4(KV_HEADS * HEAD_WIDTH, HIDDEN),
                "index": Fp16DenseWeight(
                    np.zeros((768, HIDDEN), dtype=np.float16), "index"
                ),
                "out": _DummyW4(HIDDEN, ch),
            }
            self.gains = (
                torch.zeros((HEAD_WIDTH,), dtype=torch.float16),
                torch.zeros((HEAD_WIDTH,), dtype=torch.float16),
                torch.zeros((INDEX_WIDTH,), dtype=torch.float16),
                torch.zeros((INDEX_WIDTH,), dtype=torch.float16),
            )

    rows = 128
    writer = graph_writer(QWEN4_ROOT / "fused_ops")
    g = GatedResidualGraph(
        writer(epair_metadata()), rows, "layer_03", wide_upmix_last_live="output_pos"
    )
    # Stub mix/update to isolate QSA attention subgraph cleanly
    g.input("residual", (rows, RANK, HIDDEN))
    g.input("mixed_fp16", (rows, HIDDEN))
    g.input("inject_stub", (rows, RANK))
    g.input("codes_i8", (rows, HIDDEN), dtype="DT_INT8")
    g.input("scale_f32", (rows,), dtype="DT_FLOAT")
    g.mix = lambda res, hc, output_a8=False, include_injection=True: (
        ("norm_stub", "mixed_fp16", "inject_stub", "codes_i8", "scale_f32")
        if output_a8
        else ("norm_stub", "mixed_fp16", "inject_stub")
    )
    g.update = lambda res, delta, inj: delta

    g.input("past_key_values_3_0", CODE_SHAPE, dtype="DT_INT8")
    g.input("qsa_scale_in_layer_3", SCALE_SHAPE, dtype="DT_FLOAT")
    g.input("past_key_values_3_1", VALUE_SHAPE, dtype="DT_FLOAT16")
    g.input("qsa_index_in_layer_3", (CAPACITY // 4, INDEX_WIDTH), dtype="DT_FLOAT16")
    g.input("tail_in", (4, INDEX_WIDTH), dtype="DT_FLOAT16")
    g.input("rotary", (rows, 128), dtype="DT_FLOAT16")
    g.input("group_rotary", (rows // 4, 128), dtype="DT_FLOAT16")
    g.input("extent", (2,), dtype="DT_INT32")
    g.input("output_pos", (1,), dtype="DT_INT32")

    qsa = _DummyQsa()
    cache = (
        "past_key_values_3_0",
        "qsa_scale_in_layer_3",
        "past_key_values_3_1",
        "qsa_index_in_layer_3",
    )
    out, banks, ckpts = append_attention(
        g,
        qsa,
        "residual",
        cache,
        "tail_in",
        "rotary",
        "group_rotary",
        "extent",
        last_live="output_pos",
    )
    codes, scales, values, groups = banks
    ep = tmp_path / "ep_fused_qsa"
    g.graph.save(ep, [out, ckpts, codes, values, scales, groups])
    patch_epair_k8v8_inplace(ep, "test_fused_qsa")

    doc = json.loads((ep / "prefill_ep_json_with_ascend_ir.json").read_text())
    op_list = [n["ascend_ir"]["ops"][0] for n in doc["graph_module"]["graph"]["nodes"]]
    op_types = [o["type"] for o in op_list]
    ops_by_type = {o["type"]: o for o in op_list}

    # Exact 6 QSA ops: 4 fused Pillar-1 ops + select + sparse_attn!
    assert op_types == [
        "W4a8QsaQGateNormRopeLocalLM",
        "W4a8QsaKvNormRopeAppendLocalLM",
        "Fp16QsaIdxPrepAppendLocalLM",
        "QsaIndexTopKPrefillLocalLM",
        "QsaSparseAttnPrefillLocalLM",
        "QsaOutFusedW4a8LocalLM",
    ]
    # Verify 0 B weight repack: exact weight tensor names preserved!
    tv = doc["graph_module"]["graph"]["tensor_values"]
    for expected_w in (
        "layer_03_project_query_weight",
        "layer_03_project_query_bias",
        "layer_03_project_query_group_scales",
        "layer_03_project_key_weight",
        "layer_03_project_value_weight",
        "layer_03_project_index_fp16_nz64",
        "layer_03_project_out_weight",
        "layer_03_project_out_bias",
        "layer_03_project_out_group_scales",
    ):
        assert expected_w in tv, f"Missing preserved weight tensor {expected_w}"

    # Verify patched K8/V8 & sparse_attn wiring!
    fold = ops_by_type["QsaSparseAttnPrefillLocalLM"]
    assert len(fold["input"]) == 10
    assert fold["inputDesc"][2]["shape"]["dim"][0] == "4"
    assert fold["inputDesc"][4]["dtype"] == "DT_INT8"
    assert fold["inputDesc"][9]["name"] == "kv_sync"
    assert fold["input"][7].endswith("_write_kv:0")
    assert fold["input"][8].endswith("_write_kv:1")
    assert fold["input"][9].endswith("_write_kv:2")
    assert [
        o["as_tensor"]["name"] for o in doc["graph_module"]["graph"]["outputs"]
    ] == [out, ckpts]


def test_r2_decode_hc_packers_match_prefill_nz() -> None:
    import sys

    graph_dir = str(QWEN4_ROOT / "graph")
    if graph_dir not in sys.path:
        sys.path.insert(0, graph_dir)
    import epair_256k_passes as ep256
    import gated_residual_graph as grg

    rng = np.random.default_rng(42)
    down = torch.from_numpy(rng.standard_normal((256, 8192)).astype(np.float16))
    inject = torch.from_numpy(rng.standard_normal((16, 8192)).astype(np.float16))
    assert (
        ep256._pack_down_inject_fused_from_raw(down, inject)
        == grg.pack_w_down_nz(down, inject[:4]).tobytes()
    )

    up = torch.from_numpy(rng.standard_normal((8192, 256)).astype(np.float16))
    up_128 = (
        up.reshape(64, 8, 16, 16, 16)
        .permute(0, 3, 1, 2, 4)
        .contiguous()
        .view(-1)
        .numpy()
    )
    assert (
        ep256._repack_up_128_to_fused(up_128) == grg.pack_w_up_ninner_fp16(up).tobytes()
    )


def test_draft_s3_vocab_range_and_compact_idx() -> None:
    import sys

    graph_dir = str(QWEN4_ROOT / "graph")
    model_dir = str(QWEN4_ROOT)
    for d in (model_dir, graph_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    import output_head_graph as ohg

    class _FakeGraph:
        def __init__(self, rows: int, scope: str = "draft_s3_step0_head") -> None:
            self.rows = rows
            self.scope = scope
            self.inputs: list[tuple[str, tuple[int, ...], str]] = []
            self.ops: list[tuple[str, str, dict, dict, dict | None]] = []

        def mix(self, residual: str, _mixer):
            return residual, f"{self.scope}_mixed", None

        def input(
            self,
            name: str,
            shape: tuple[int, ...],
            _data=None,
            dtype: str = "DT_FLOAT16",
        ) -> None:
            self.inputs.append((name, tuple(shape), dtype))

        def add_typed(
            self, node: str, kind: str, inputs: dict, outputs: dict, attrs=None
        ):
            self.ops.append((node, kind, inputs, outputs, attrs))
            return tuple(f"{self.scope}_{node}_{p}" for p in outputs)

    readout = ohg.TextReadout.__new__(ohg.TextReadout)
    readout.token_ids = None
    readout.head = SimpleNamespace(
        is_fp16=True, k=2048, n=2048, packed=bytes(2048 * 2048 * 2)
    )
    readout.mixers = {"draft": object()}

    g = _FakeGraph(rows=1)
    tok, _ = readout.append(
        g,
        "hidden",
        "draft",
        greedy_argmax=True,
        prefix_end=512,
        tail_start=1536,
        compact_idx=True,
    )
    assert tok.endswith("_head_y")
    assert len(g.ops) == 1
    _, kind, _, outputs, attrs = g.ops[0]
    assert kind == "LmHeadFp16LocalLM"
    assert outputs == {"y": ("DT_INT32", (1,))}
    assert attrs == {
        "greedy_argmax": {"i": "1"},
        "prefix_end": {"i": "512"},
        "tail_start": {"i": "1536"},
        "compact_idx": {"i": "1"},
    }


def test_narrow_decode_qsa_fusion_op_sequence() -> None:
    import sys

    graph_dir = str(QWEN4_ROOT / "graph")
    if graph_dir not in sys.path:
        sys.path.insert(0, graph_dir)
    import packed_qsa_graph as pqg

    class _FakeGraph:
        def __init__(self, rows: int) -> None:
            self.rows = rows
            self.scope = "layer_03"
            self.specs = {
                "codes": ("DT_INT8", (1, 16)),
                "scales": ("DT_FLOAT", (1, 1)),
                "values": ("DT_FLOAT16", (1, 16)),
                "groups": ("DT_FLOAT16", (1, 128)),
            }
            self.ops: list[tuple[str, str, dict, dict, dict | None]] = []

        def input(
            self, _name: str, _shape, _data=None, _dtype: str = "DT_FLOAT16"
        ) -> None:
            pass

        def add_typed(
            self, node: str, kind: str, inputs: dict, outputs: dict, attrs=None
        ):
            self.ops.append((node, kind, inputs, outputs, attrs))
            return tuple(f"{node}_{p}" for p in outputs)

        def update(self, _res: str, delta: str, _inj: str) -> str:
            return delta

    class _StubQsa:
        epsilon = 1e-6
        weights = {
            "out": SimpleNamespace(
                is_fp16=True, n=2048, k=4096, packed=bytes(2048 * 4096 * 2)
            )
        }

        def project_graph(self, _g, _res, _rot, last_live=None):
            assert last_live is None
            return ("q", "k", "v", "gate", "iq", "raw"), "gain", "inj"

    g = _FakeGraph(rows=4)
    g.add = lambda node, kind, ins, outs, attrs=None: g.add_typed(
        node, kind, ins, outs, attrs
    )
    pqg.append_attention(
        g,
        _StubQsa(),
        "res",
        ("codes", "scales", "values", "groups"),
        "tail",
        "rot",
        "grot",
        "ext",
    )
    op_kinds = [op[1] for op in g.ops]
    assert "QsaIndexTopkDecodeFusedLocalLM" in op_kinds
    assert "QsaKvCacheAppendLocalLM" in op_kinds
    assert "QsaSparseAttnDecodeLocalLM" in op_kinds
    assert "QsaGatherDequantKvLocalLM" not in op_kinds
    assert "QsaFlashDecodeLocalLM" not in op_kinds


def test_lm_head_three_interval_vocab_range_attrs_and_compact_idx() -> None:
    import sys

    graph_dir = str(QWEN4_ROOT / "graph")
    model_dir = str(QWEN4_ROOT)
    for d in (model_dir, graph_dir):
        if d not in sys.path:
            sys.path.insert(0, d)
    import build_qwen4_single_omc as bqo
    import output_head_graph as ohg

    class _FakeGraph:
        def __init__(self, rows: int, scope: str = "draft_s3_step0_head") -> None:
            self.rows = rows
            self.scope = scope
            self.inputs: list[tuple[str, tuple[int, ...], str]] = []
            self.ops: list[tuple[str, str, dict, dict, dict | None]] = []

        def mix(self, residual: str, _mixer):
            return residual, f"{self.scope}_mixed", None

        def input(
            self,
            name: str,
            shape: tuple[int, ...],
            _data=None,
            dtype: str = "DT_FLOAT16",
        ) -> None:
            self.inputs.append((name, tuple(shape), dtype))

        def add_typed(
            self, node: str, kind: str, inputs: dict, outputs: dict, attrs=None
        ):
            self.ops.append((node, kind, inputs, outputs, attrs))
            return tuple(f"{self.scope}_{node}_{p}" for p in outputs)

    # 1. Exact Qwen4 bilingual default 3-interval mapping & compact_idx bijection
    vocab = 248320
    p_end, m_start, m_end, t_start = 16384, 94208, 126976, 247808
    assert (
        ohg.validate_vocab_range(
            vocab, p_end, t_start, mid_start=m_start, mid_end=m_end
        )
        is True
    )
    assert (
        ohg.vocab_range_size(vocab, p_end, t_start, mid_start=m_start, mid_end=m_end)
        == 49664
    )
    ids = ohg.vocab_range_token_ids(
        vocab, p_end, t_start, mid_start=m_start, mid_end=m_end
    )
    assert len(ids) == 49664
    assert len(ids) % 512 == 0
    assert ids == sorted(ids)
    assert ids[0] == 0
    assert ids[16383] == 16383
    assert ids[16384] == 94208
    assert ids[49151] == 126975
    assert ids[49152] == 247808
    assert ids[49663] == 248319

    # Mirror kernel MapLogicalTile + compact_idx=1 / 0 tile mapping across all 97 scanned tiles
    prefix_tiles = p_end // 512
    mid_start_tile = m_start // 512
    mid_len_tiles = (m_end - m_start) // 512
    tail_start_tile = t_start // 512
    scan_tiles = prefix_tiles + mid_len_tiles + (vocab // 512 - tail_start_tile)
    assert scan_tiles == 97
    for nt in range(scan_tiles):
        if nt < prefix_tiles:
            src_nt = nt
        elif nt - prefix_tiles < mid_len_tiles:
            src_nt = mid_start_tile + (nt - prefix_tiles)
        else:
            src_nt = tail_start_tile + (nt - prefix_tiles - mid_len_tiles)
        assert ids[nt * 512] == src_nt * 512
        assert ids[nt * 512 + 511] == src_nt * 512 + 511

    # 2. TextReadout.append emits 3-interval attrs (greedy + compact_idx=True)
    readout = ohg.TextReadout.__new__(ohg.TextReadout)
    readout.token_ids = None
    readout.head = SimpleNamespace(
        is_fp16=True, k=2048, n=4096, packed=bytes(4096 * 2048 * 2)
    )
    readout.mixers = {"draft": object()}

    g_greedy = _FakeGraph(rows=1)
    tok, _ = readout.append(
        g_greedy,
        "hidden",
        "draft",
        greedy_argmax=True,
        prefix_end=512,
        mid_start=1536,
        mid_end=2560,
        tail_start=3584,
        compact_idx=True,
    )
    assert tok.endswith("_head_y")
    _, kind, _, outputs, attrs = g_greedy.ops[0]
    assert kind == "LmHeadFp16LocalLM"
    assert outputs == {"y": ("DT_INT32", (1,))}
    assert attrs == {
        "greedy_argmax": {"i": "1"},
        "prefix_end": {"i": "512"},
        "tail_start": {"i": "3584"},
        "mid_start": {"i": "1536"},
        "mid_end": {"i": "2560"},
        "compact_idx": {"i": "1"},
    }

    # 3. Non-greedy FP16 logits shape matches prefix + mid + tail (512 + 1024 + 512 = 2048)
    g_fp16 = _FakeGraph(rows=1)
    logits_3d = bqo.append_draft_readout(
        g_fp16,
        readout,
        "hidden",
        greedy_argmax=False,
        prefix_end=512,
        mid_start=1536,
        mid_end=2560,
        tail_start=3584,
    )
    assert logits_3d.endswith("_logits_3d_y")
    assert g_fp16.ops[0][1] == "LmHeadFp16LocalLM"
    assert g_fp16.ops[0][3] == {"y": ("DT_FLOAT16", (1, 2048))}
    assert g_fp16.ops[1][1] == "Reshape"
    assert g_fp16.ops[1][3] == {"y": ("DT_FLOAT16", (1, 1, 2048))}

    # 4. Validation rejects misaligned, inverted, overlapping, or incomplete 3-interval bounds
    bad_cases = [
        (4096, 512, 3584, 1500, 2560),  # mid_start not 512-aligned
        (4096, 512, 3584, 1536, 2500),  # mid_end not 512-aligned
        (4096, 512, 3584, 2560, 2560),  # mid_start == mid_end
        (4096, 512, 3584, 2560, 1536),  # mid_start > mid_end
        (4096, 1024, 3584, 512, 2048),  # mid_start < prefix_end
        (4096, 512, 2048, 1536, 2560),  # mid_end > tail_start
        (4096, 0, 0, 1024, 2048),  # mid specified without tail_start
        (4096, 512, 3584, 0, 1024),  # mid_start < prefix_end
    ]
    for v_sz, pe, ts, ms, me in bad_cases:
        with pytest.raises(ValueError):
            ohg.validate_vocab_range(v_sz, pe, ts, mid_start=ms, mid_end=me)


def test_narrow_routed_moe_uses_fused_router_dispatch_shared_decode(
    tmp_path: Path,
) -> None:
    """Narrow decode MoE (rows=1..4) emits 1 MoeRouterDispatchSharedDecodeLocalLM instead of 3 ops."""
    from gated_residual_graph import ALIGNED_GATES, GatedResidualGraph, HIDDEN, RESIDUAL
    from native_graph import epair_metadata, graph_writer
    from routed_moe_graph import EXPERT_WIDTH, EXPERTS, RoutedMoe, TOPK
    from w4a8_graph import Fp16DenseWeight

    class _DummyExperts:
        group = 128

        def attach(self, graph, name: str):
            n, k = (
                (EXPERT_WIDTH * 2, HIDDEN)
                if name == "gate_up_proj"
                else (HIDDEN, EXPERT_WIDTH)
            )
            packed = graph.scope + "_" + name
            scale = packed + "_scale"
            graph.input(packed, (EXPERTS, n, k // 2), None, "DT_INT8")
            graph.input(scale, (EXPERTS, k // self.group, n), None, "DT_FLOAT")
            return packed, scale

    moe = RoutedMoe.__new__(RoutedMoe)
    moe.hc = SimpleNamespace(
        norm=torch.ones((RESIDUAL,), dtype=torch.float16),
        down=torch.zeros((256, RESIDUAL), dtype=torch.float16),
        up=torch.zeros((RESIDUAL, 256), dtype=torch.float16),
        inject=torch.zeros((4, RESIDUAL), dtype=torch.float16),
        epsilon=1e-6,
    )
    moe.router = torch.zeros((EXPERTS, HIDDEN), dtype=torch.float16)
    moe.shared_gate = torch.zeros((1, HIDDEN), dtype=torch.float16)
    moe.shared = {
        "gate": Fp16DenseWeight(
            torch.zeros((EXPERT_WIDTH, HIDDEN), dtype=torch.float16), "gate"
        ),
        "up": Fp16DenseWeight(
            torch.zeros((EXPERT_WIDTH, HIDDEN), dtype=torch.float16), "up"
        ),
        "down": Fp16DenseWeight(
            torch.zeros((HIDDEN, EXPERT_WIDTH), dtype=torch.float16), "down"
        ),
    }
    moe.experts = _DummyExperts()

    writer = graph_writer(QWEN4_ROOT / "fused_ops")
    for rows in (1, 4):
        g = GatedResidualGraph(
            writer(epair_metadata()),
            rows,
            f"layer_00_r{rows}",
            narrow_up_packed=True,
            narrow_down_inject_cube=True,
        )
        g.input("residual", (rows, RESIDUAL), dtype="DT_FLOAT16")
        out, _, _ = moe.append(
            g, "residual", scope=f"layer_00_r{rows}_experts", narrow_hc_projections=True
        )
        ep = tmp_path / f"ep_moe_r{rows}"
        g.graph.save(ep, [out])
        doc = json.loads((ep / "prefill_ep_json_with_ascend_ir.json").read_text())
        ops = [n["ascend_ir"]["ops"][0] for n in doc["graph_module"]["graph"]["nodes"]]
        op_types = [o["type"] for o in ops]
        assert "MoeRouterDispatchSharedDecodeLocalLM" in op_types
        assert "DynamicQuant" not in op_types
        assert "MoeRouterDispatchDecodeLocalLM" not in op_types
        assert "SwigluFfnFp16DecodeLocalLM" not in op_types
        fused = next(
            o for o in ops if o["type"] == "MoeRouterDispatchSharedDecodeLocalLM"
        )
        assert [d["name"] for d in fused["inputDesc"]] == [
            "x",
            "router_weight",
            "shared_gate_weight",
            "gate_weight",
            "up_weight",
            "down_weight",
        ]
        assert [
            tuple(int(x) for x in d["shape"]["dim"]) for d in fused["inputDesc"]
        ] == [
            (rows, HIDDEN),
            (HIDDEN, EXPERTS),
            (HIDDEN, ALIGNED_GATES),
            (HIDDEN, EXPERT_WIDTH),
            (HIDDEN, EXPERT_WIDTH),
            (EXPERT_WIDTH, HIDDEN),
        ]
        assert [d["name"] for d in fused["outputDesc"]] == [
            "probability",
            "shared_gate",
            "expanded",
            "row_idx",
            "counts",
            "expanded_scale",
            "shared",
        ]
        assert fused["outputDesc"][0]["shape"]["dim"] == [str(rows), str(TOPK)]
        assert fused["outputDesc"][6]["shape"]["dim"] == [str(rows), str(HIDDEN)]
        assert fused["attr"]["apply_shared_sigmoid"] == {"i": 1}


def test_fuse_hc_block_fp16_standalone_norm_and_emit_a8_zero(tmp_path: Path) -> None:
    """fuse_hc_block_fp16 collapses both MhcAddRmsNorm and standalone MhcRmsNorm (readout) with emit_a8=0."""
    from epair_256k_passes import fuse_hc_block_fp16
    from gated_residual_graph import ALIGNED_GATES, GatedResidualGraph, HIDDEN, RESIDUAL
    from hc_boundary_fusion import fuse_hc_boundaries
    from native_graph import epair_metadata, graph_writer

    writer = graph_writer(QWEN4_ROOT / "fused_ops")
    hc_no_inject = SimpleNamespace(
        norm=torch.ones((RESIDUAL,), dtype=torch.float16),
        down=torch.zeros((256, RESIDUAL), dtype=torch.float16),
        up=torch.zeros((RESIDUAL, 256), dtype=torch.float16),
        inject=None,
        epsilon=1e-6,
    )
    hc_with_inject = SimpleNamespace(
        norm=torch.ones((RESIDUAL,), dtype=torch.float16),
        down=torch.zeros((256, RESIDUAL), dtype=torch.float16),
        up=torch.zeros((RESIDUAL, 256), dtype=torch.float16),
        inject=torch.zeros((4, RESIDUAL), dtype=torch.float16),
        epsilon=1e-6,
    )

    # Case A: standalone MhcRmsNormLocalLM readout (rows=1, combine=False, no DynamicQuant)
    g1 = GatedResidualGraph(
        writer(epair_metadata()),
        1,
        "readout",
        narrow_up_packed=True,
        narrow_down_inject_cube=True,
    )
    g1.input("res_in", (1, RESIDUAL), dtype="DT_FLOAT16")
    _, hidden1, _ = g1.mix("res_in", hc_no_inject)
    ep1 = tmp_path / "ep_readout_r1"
    g1.graph.save(ep1, [hidden1])
    assert fuse_hc_block_fp16(ep1, "prefill") == 1
    doc1 = json.loads((ep1 / "prefill_ep_json_with_ascend_ir.json").read_text())
    ops1 = [n["ascend_ir"]["ops"][0] for n in doc1["graph_module"]["graph"]["nodes"]]
    assert [o["type"] for o in ops1] == ["MhcBlockQuantDecodeLocalLM"]
    op1 = ops1[0]
    assert op1["attr"]["has_residual"] == {"i": 0}
    assert op1["attr"]["emit_a8"] == {"i": 0}
    assert op1["attr"]["fp32_mix"] == {"i": 1}
    tv1 = doc1["graph_module"]["graph"]["tensor_values"]
    for out_entry in doc1["graph_module"]["graph"]["nodes"][0]["outputs"]:
        assert out_entry["as_tensor"]["name"] in tv1

    # Case B: MhcResidualAdd + MhcRmsNorm (rows=4, no DynamicQuant consumer, like verify_s4 MoE boundary)
    g4 = GatedResidualGraph(
        writer(epair_metadata()),
        4,
        "layer_01_experts",
        narrow_up_packed=True,
        narrow_down_inject_cube=True,
    )
    g4.input("res_in", (4, RESIDUAL), dtype="DT_FLOAT16")
    g4.input("delta_in", (4, HIDDEN), dtype="DT_FLOAT16")
    g4.input("gates_in", (4, ALIGNED_GATES), dtype="DT_FLOAT16")
    updated = g4.update("res_in", "delta_in", "gates_in")
    _, mixed4, gates4 = g4.mix(updated, hc_with_inject)
    ep4 = tmp_path / "ep_moe_hc_r4"
    g4.graph.save(ep4, [updated, mixed4, gates4])
    ep4_json = ep4 / "prefill_ep_json_with_ascend_ir.json"
    doc4 = json.loads(ep4_json.read_text())
    assert fuse_hc_boundaries(doc4["graph_module"]) == 1
    ep4_json.write_text(json.dumps(doc4, separators=(",", ":")) + "\n")
    assert fuse_hc_block_fp16(ep4, "verify_s4") == 1
    doc4 = json.loads(ep4_json.read_text())
    ops4 = [n["ascend_ir"]["ops"][0] for n in doc4["graph_module"]["graph"]["nodes"]]
    assert [o["type"] for o in ops4] == ["MhcBlockQuantDecodeLocalLM"]
    op4 = ops4[0]
    assert "has_residual" not in op4["attr"]
    assert op4["attr"]["emit_a8"] == {"i": 0}
    assert "fp32_mix" not in op4["attr"]
    tv4 = doc4["graph_module"]["graph"]["tensor_values"]
    for out_entry in doc4["graph_module"]["graph"]["nodes"][0]["outputs"]:
        assert out_entry["as_tensor"]["name"] in tv4


def test_draft_s3_fp16_dense_uses_lm_head_nz_matching_draft_step() -> None:
    import hashlib
    import sys

    graph_dir = str(QWEN4_ROOT / "graph")
    if graph_dir not in sys.path:
        sys.path.insert(0, graph_dir)
    import w4a8_graph as w4

    class _RecGraph:
        def __init__(self, rows: int, scope: str) -> None:
            self.rows = rows
            self.scope = scope
            self.inputs: dict[str, tuple[tuple[int, ...], bytes]] = {}
            self.ops: list[tuple[str, str, dict, dict]] = []

        def input(
            self,
            name: str,
            shape: tuple[int, ...],
            data=None,
            dtype: str = "DT_FLOAT16",
        ) -> None:
            self.inputs[name] = (tuple(shape), bytes(data) if data is not None else b"")

        def add_typed(
            self, node: str, kind: str, inputs: dict, outputs: dict, attrs=None
        ):
            self.ops.append((node, kind, inputs, outputs))
            return tuple(f"{self.scope}_{node}_{p}" for p in outputs)

        def add(self, node: str, kind: str, inputs: dict, outputs: dict, attrs=None):
            self.ops.append((node, kind, inputs, outputs))
            return tuple(f"{self.scope}_{node}_{p}" for p in outputs)

    rng = np.random.default_rng(7)
    for role, rows, k, n, scope_s3, scope_step in (
        ("draft_hidden", 4, 2048, 2048, "draft_s3_step0_streams", "draft_step_streams"),
        ("draft_token", 1, 2048, 2048, "draft_s3_step0", "draft_step"),
        ("project_query", 1, 2048, 8192, "draft_s3_step1", "draft_step"),
        ("project_key", 1, 2048, 512, "draft_s3_step1", "draft_step"),
        ("project_value", 1, 2048, 512, "draft_s3_step2", "draft_step"),
        ("project_out", 1, 4096, 2048, "draft_s3_step2", "draft_step"),
    ):
        w_mat = torch.from_numpy(rng.standard_normal((n, k)).astype(np.float16))
        w_obj = w4.Fp16DenseWeight(w_mat, role)
        g_s3 = _RecGraph(rows, scope_s3)
        g_step = _RecGraph(rows, scope_step)
        w4.append_dense_fp16(g_s3, role, "x", w_obj)
        w4.append_dense_fp16(g_step, role, "x", w_obj)
        assert len(g_s3.ops) == 1 and g_s3.ops[0][1] == "LmHeadFp16LocalLM"
        assert len(g_step.ops) == 1 and g_step.ops[0][1] == "LmHeadFp16LocalLM"
        s3_wname = g_s3.ops[0][2]["weight"]
        step_wname = g_step.ops[0][2]["weight"]
        assert g_s3.inputs[s3_wname][0] == g_step.inputs[step_wname][0] == (k, n)
        assert (
            hashlib.sha256(g_s3.inputs[s3_wname][1]).digest()
            == hashlib.sha256(g_step.inputs[step_wname][1]).digest()
        )

    # Non-512-multiple index projection (n=768) uses GemvFp16LocalLM (never MatMulV3)
    w_idx = w4.Fp16DenseWeight(
        torch.from_numpy(rng.standard_normal((768, 2048)).astype(np.float16)), "index"
    )
    g_idx = _RecGraph(1, "draft_s3_step0")
    w4.append_dense_fp16(g_idx, "project_index", "x", w_idx)
    assert len(g_idx.ops) == 1 and g_idx.ops[0][1] == "GemvFp16LocalLM"


def test_hf_checkpoint_prepacked_w8_quantization(tmp_path: Path) -> None:
    import sys

    graph_dir = str(QWEN4_ROOT / "graph")
    if graph_dir not in sys.path:
        sys.path.insert(0, graph_dir)
    import w4a8_graph as w4

    def _write_safetensors(
        path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]
    ) -> None:
        header: dict[str, object] = {}
        payload = bytearray()
        for name, (dtype, shape, raw) in tensors.items():
            start = len(payload)
            payload.extend(raw)
            header[name] = {
                "dtype": dtype,
                "shape": list(shape),
                "data_offsets": [start, len(payload)],
            }
        hb = json.dumps(header).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(payload))

    f32 = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, -2.0, 0.5, 4.0],
        ],
        dtype=np.float32,
    )
    bf16_raw = (f32.view(np.uint32) >> 16).astype("<u2").tobytes()
    f16_raw = f32.astype("<f2").tobytes()
    shard = tmp_path / "model.safetensors"
    q_name = "model.language_model.layers.0.self_attn.q_proj.weight"
    v_name = "model.language_model.layers.0.self_attn.v_proj.weight"
    mlp_name = "model.language_model.layers.0.mlp.shared_expert.down_proj.weight"
    _write_safetensors(
        shard,
        {
            q_name: ("BF16", (2, 4), bf16_raw),
            v_name: ("F16", (2, 4), f16_raw),
            mlp_name: ("BF16", (2, 4), bf16_raw),
        },
    )
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    q_name: shard.name,
                    v_name: shard.name,
                    mlp_name: shard.name,
                }
            }
        ),
        encoding="utf-8",
    )

    ckpt = w4.HfCheckpoint(tmp_path)
    assert ckpt.has_prepacked_w8(q_name)
    assert ckpt.has_prepacked_w8(v_name)
    assert not ckpt.has_prepacked_w8(mlp_name)
    assert not ckpt.has_prepacked_w8(
        "model.language_model.layers.99.self_attn.q_proj.weight"
    )

    s8_q, sc_q = ckpt.read_prepacked_w8(q_name)
    s8_v, sc_v = ckpt.read_prepacked_w8(v_name)
    assert s8_q.dtype == np.int8 and s8_q.shape == (2, 4)
    assert sc_q.dtype == np.float16 and sc_q.shape == (2,)
    assert np.all(s8_q[0] == 0) and float(sc_q[0]) == 0.0
    assert np.array_equal(s8_q, s8_v) and np.array_equal(sc_q, sc_v)
    assert s8_q[1, 3] == 127 and s8_q[1, 1] == -64
    # Cached hit returns identical arrays
    s8_cached, sc_cached = ckpt.read_prepacked_w8(q_name)
    assert s8_cached is s8_q and sc_cached is sc_q
