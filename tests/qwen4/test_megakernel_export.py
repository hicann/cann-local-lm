# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for 256K Megakernel weight packer, cmd_gm/offset builder, and single-op exporter."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[2]
        / "cann_local_lm"
        / "models"
        / "qwen4"
        / "megakernel"
    ),
)

from cmd_layout import (
    CMD_TOTAL_BYTES,
    LAYER_TYPE_GDN,
    LAYER_TYPE_QSA,
    MEGA_MAGIC,
    MHC_FMT_FP16,
    MHC_FMT_W8A8_PC,
    NUM_LAYERS,
    LayerOffsetDesc,
    build_mega_layer_offsets,
    verify_cmd_gm,
)
from export_mega_verify_s4 import (
    OP_TYPE,
    STATE_BYTES,
    Y_OUT_BYTES,
    build_compile_env,
    export_single_node_epair,
    verify_mega_omc_bundle,
)
from weight_packer import (
    ALIGNED_GATES,
    DOWN_NZ_SHAPE,
    HIDDEN,
    MHC_DOWN_W8_SHAPE,
    MHC_UP_W8_SHAPE,
    RANK,
    RESIDUAL,
    STREAMS,
    UP_NZ_SHAPE,
    UP_STRIPS,
    W4_BYTES_PER_COL_GROUP,
    pack_megakernel_delta_weights,
    pack_mhc_down_w8,
    pack_mhc_up_w8,
    repack_fz_u64_to_interleaved_f16,
    unpack_di_fused_fp16,
    unpack_up_fused_fp16,
)


def _pack_di_fused_ref(down: np.ndarray, inject: np.ndarray) -> bytes:
    joint = np.vstack(
        [
            down.astype("<f2"),
            inject[:STREAMS].astype("<f2"),
            np.zeros((ALIGNED_GATES - STREAMS, RESIDUAL), dtype="<f2"),
        ]
    )
    out = np.empty(DOWN_NZ_SHAPE, dtype="<f2")
    for kt in range(32):
        ws = joint[:, kt * 256 : (kt + 1) * 256]
        out[kt, : 256 * 144] = (
            ws[:144, :].reshape(9, 16, 16, 16).transpose(2, 0, 1, 3).reshape(-1)
        )
        out[kt, 256 * 144 :] = (
            ws[144:, :].reshape(8, 16, 16, 16).transpose(2, 0, 1, 3).reshape(-1)
        )
    return out.tobytes()


def _pack_up_fused_ref(up: np.ndarray) -> bytes:
    blk = up.astype("<f2").reshape(STREAMS, HIDDEN // 16, 16, RANK // 16, 16)
    parts = [
        np.ascontiguousarray(blk[:, c0:c1, :, :, :].transpose(0, 3, 1, 2, 4)).reshape(
            -1
        )
        for c0, c1 in UP_STRIPS
    ]
    return np.ascontiguousarray(np.concatenate(parts).reshape(UP_NZ_SHAPE)).tobytes()


def test_mhc_fp16_unpack_roundtrip_and_w8a8_packing() -> None:
    rng = np.random.default_rng(42)
    down = rng.normal(0.0, 0.05, size=(RANK, RESIDUAL)).astype("<f2")
    inject = rng.normal(0.0, 0.10, size=(STREAMS, RESIDUAL)).astype("<f2")
    up = rng.normal(0.0, 0.05, size=(RESIDUAL, RANK)).astype("<f2")

    di_bytes = _pack_di_fused_ref(down, inject)
    up_bytes = _pack_up_fused_ref(up)

    got_down, got_inject = unpack_di_fused_fp16(di_bytes)
    got_up = unpack_up_fused_fp16(up_bytes)
    assert np.array_equal(got_down, down)
    assert np.array_equal(got_inject, inject)
    assert np.array_equal(got_up, up)

    down_w8, inject_f16, down_sc = pack_mhc_down_w8(got_down, got_inject)
    up_w8, up_sc = pack_mhc_up_w8(got_up)

    assert down_w8.shape == MHC_DOWN_W8_SHAPE and down_w8.dtype == np.int8
    assert inject_f16.shape == (STREAMS, RESIDUAL) and inject_f16.dtype == np.float16
    assert np.array_equal(inject_f16, inject)  # 0-ULP FP16 inject preserved
    assert down_sc.shape == (RANK,) and down_sc.dtype == np.uint64
    assert up_w8.shape == MHC_UP_W8_SHAPE and up_w8.dtype == np.int8
    assert up_sc.shape == (RESIDUAL,) and up_sc.dtype == np.uint64

    # Check dequantized cosine > 0.9998 for both down and up
    q_d = (
        down_w8.reshape(32, 8, 16, 16, 32)
        .transpose(2, 3, 0, 1, 4)
        .reshape(RANK, RESIDUAL)
    )
    sc_d = down_sc.astype(np.uint32).view(np.float32)[:, None]
    deq_d = q_d.astype(np.float32) * sc_d
    cos_d = float(
        np.dot(deq_d.ravel(), down.astype(np.float32).ravel())
        / (np.linalg.norm(deq_d) * np.linalg.norm(down.astype(np.float32)))
    )
    assert cos_d > 0.9998

    # Verify byte savings per block: 8.25 MiB -> 4.127 MiB (net saved 4,323,328 B)
    orig_bytes = len(di_bytes) + len(up_bytes)
    new_bytes = (
        down_w8.nbytes
        + inject_f16.nbytes
        + down_sc.nbytes
        + up_w8.nbytes
        + up_sc.nbytes
    )
    assert orig_bytes == 8_650_752
    assert new_bytes == 4_327_424
    assert orig_bytes - new_bytes == 4_323_328


def test_w4a8_tk1_interleaved_repack_and_savings() -> None:
    rng = np.random.default_rng(7)
    n, k = 2048, 2048
    fz = rng.integers(0, 256, size=(k // 64, n // 16, 16, 32), dtype=np.uint8)
    sc_f16 = rng.uniform(0.01, 0.25, size=(k // 128, n)).astype("<f2")
    sc_u64 = sc_f16.astype("<f4").view("<u4").astype("<u8")

    out = repack_fz_u64_to_interleaved_f16(fz.tobytes(), sc_u64.tobytes(), n, k)
    expected_len = (k // 128) * n * W4_BYTES_PER_COL_GROUP
    assert len(out) == expected_len
    # Check first group inline FP16 scales match bit-for-bit
    block0_w_bytes = n * 64
    got_sc0 = np.frombuffer(out[block0_w_bytes : block0_w_bytes + n * 2], dtype="<f2")
    assert np.array_equal(got_sc0, sc_f16[0])
    # Net savings: 6 B * (k/128) * n = 196,608 B
    assert (fz.nbytes + sc_u64.nbytes) - len(out) == 6 * (k // 128) * n


def test_cmd_layout_and_delta_packer_end_to_end(tmp_path: Path) -> None:
    ep_dir = tmp_path / "epair"
    ep_dir.mkdir()

    # Build a synthetic minimal verify_s4 EPair with 1 mHC, 1 W4A8, 1 GemvFp16
    di_sha = "1" * 64
    up_sha = "2" * 64
    w4_sha = "3" * 64
    sc_sha = "4" * 64
    fp_sha = "5" * 64

    di_sz = DOWN_NZ_SHAPE[0] * DOWN_NZ_SHAPE[1] * 2
    up_sz = UP_NZ_SHAPE[0] * UP_NZ_SHAPE[1] * UP_NZ_SHAPE[2] * 2
    w4_sz = 2048 * 1024
    sc_sz = 16 * 2048 * 8
    fp_sz = 64 * 2048 * 2

    doc = {
        "graph_module": {
            "graph": {
                "nodes": [
                    {
                        "inputs": [
                            {"arg": {"as_tensor": {"name": "l0_di_fused_w"}}},
                            {"arg": {"as_tensor": {"name": "l0_up_fused_w"}}},
                        ],
                        "ascend_ir": {
                            "ops": [
                                {
                                    "name": "layer_00_normalize_block_a8",
                                    "type": "MhcBlockQuantDecodeLocalLM",
                                }
                            ]
                        },
                    },
                    {
                        "inputs": [
                            {"arg": {"as_tensor": {"name": "x"}}},
                            {"arg": {"as_tensor": {"name": "l0_qkv_w4"}}},
                            {"arg": {"as_tensor": {"name": "bias"}}},
                            {"arg": {"as_tensor": {"name": "x_sc"}}},
                            {"arg": {"as_tensor": {"name": "l0_qkv_sc"}}},
                        ],
                        "ascend_ir": {
                            "ops": [
                                {
                                    "name": "layer_0_qkv_conv",
                                    "type": "W4a8QkvConv1dDecodeLocalLM",
                                }
                            ]
                        },
                    },
                    {
                        "inputs": [{"arg": {"as_tensor": {"name": "l0_ab_fp16"}}}],
                        "ascend_ir": {
                            "ops": [{"name": "layer_0_ab", "type": "GemvFp16LocalLM"}]
                        },
                    },
                ],
                "tensor_values": {
                    "l0_di_fused_w": {"sizes": [{"as_int": di_sz // 2}]},
                    "l0_up_fused_w": {"sizes": [{"as_int": up_sz // 2}]},
                    "l0_qkv_w4": {"sizes": [{"as_int": 2048}, {"as_int": 1024}]},
                    "l0_qkv_sc": {"sizes": [{"as_int": 16}, {"as_int": 2048}]},
                    "l0_ab_fp16": {"sizes": [{"as_int": 64}, {"as_int": 2048}]},
                },
            }
        }
    }
    winfo = {
        "graphs": {
            "prefill": {
                "l0_di_fused_w": di_sha,
                "l0_up_fused_w": up_sha,
                "l0_qkv_w4": w4_sha,
                "l0_qkv_sc": sc_sha,
                "l0_ab_fp16": fp_sha,
            }
        },
        "blobs": {
            di_sha: {"size": di_sz},
            up_sha: {"size": up_sz},
            w4_sha: {"size": w4_sz},
            sc_sha: {"size": sc_sz},
            fp_sha: {"size": fp_sz},
        },
    }
    layout = {
        di_sha: {"offset": 0, "size": di_sz},
        up_sha: {"offset": di_sz, "size": up_sz},
        w4_sha: {"offset": di_sz + up_sz, "size": w4_sz},
        sc_sha: {"offset": di_sz + up_sz + w4_sz, "size": sc_sz},
        fp_sha: {"offset": di_sz + up_sz + w4_sz + sc_sz, "size": fp_sz},
    }
    (ep_dir / "prefill_ep_json_with_ascend_ir.json").write_text(json.dumps(doc))
    (ep_dir / "weight_info.json").write_text(json.dumps(winfo))
    layout_p = tmp_path / "weight_layout.json"
    layout_p.write_text(json.dumps(layout))

    out_dir = tmp_path / "mega_out"
    manifest = pack_megakernel_delta_weights(
        ep_dir, layout_p, out_dir, weight_bank_path=None
    )
    assert manifest["stats"]["mhc_blocks"] == 1
    assert manifest["stats"]["w4_tk1_ops"] == 1
    assert manifest["stats"]["gemv_fp16_ops"] == 1
    assert manifest["delta_bin_bytes"] % 4096 == 0

    meta = build_mega_layer_offsets(
        ep_dir,
        layout_p,
        out_dir / "mega_delta_manifest.json",
        out_dir,
        shared_bank_bytes=16_186_297_344,
    )
    assert meta["num_layers"] == NUM_LAYERS
    assert (
        meta["delta_seg_id"] == 9
    )  # 15.07 GiB @ 1920 MiB stride -> 9 segs (w0..w8) + delta seg w9
    assert len(meta["segments"]) == 10

    cmd_raw = (out_dir / "cmd_gm.bin").read_bytes()
    assert len(cmd_raw) == CMD_TOTAL_BYTES
    hdr = verify_cmd_gm(cmd_raw)
    assert hdr.magic == MEGA_MAGIC
    assert hdr.lm_mhc_fmt == MHC_FMT_W8A8_PC
    assert hdr.lm_seg == 9
    # Layer 0 should be GDN and have mhc1 + attn_off[0] populated
    l0 = LayerOffsetDesc.unpack(cmd_raw[256:512])
    assert l0.layer_type == LAYER_TYPE_GDN
    assert l0.mhc1_down_off == 0
    assert l0.attn_off[0] != 0xFFFFFFFF
    # Layer 3 should be QSA
    l3 = LayerOffsetDesc.unpack(cmd_raw[256 + 3 * 256 : 256 + 4 * 256])
    assert l3.layer_type == LAYER_TYPE_QSA

    fp = tmp_path / "mega_fp16"
    raw = pack_megakernel_delta_weights(
        ep_dir, layout_p, fp, weight_bank_path=None, mhc_w8a8=False
    )
    assert raw["stats"]["mhc_saved_bytes"] == 0
    build_mega_layer_offsets(
        ep_dir,
        layout_p,
        fp / "mega_delta_manifest.json",
        fp,
        shared_bank_bytes=16_186_297_344,
    )
    cmd = (fp / "cmd_gm.bin").read_bytes()
    assert verify_cmd_gm(cmd).lm_mhc_fmt == MHC_FMT_FP16
    layer = LayerOffsetDesc.unpack(cmd[256:512])
    assert layer.mhc_fmt == MHC_FMT_FP16
    assert (layer.mhc1_down_off, layer.mhc1_up_off) == (0, di_sz)
    assert (
        layer.mhc1_inject_off
        == layer.mhc1_down_scale_off
        == layer.mhc1_up_scale_off
        == 0xFFFFFFFF
    )


def test_single_node_epair_export_and_omc_bundle_verifier(tmp_path: Path) -> None:
    ep_dir = export_single_node_epair(tmp_path / "epair", seg_sizes=[1024] * 9)
    doc = json.loads((ep_dir / "prefill_ep_json_with_ascend_ir.json").read_text())
    graph = doc["graph_module"]["graph"]
    assert len(graph["inputs"]) == 17
    assert len(graph["outputs"]) == 1
    assert graph["nodes"][0]["ascend_ir"]["source"] == "converter"
    assert graph["nodes"][0]["ascend_ir"]["ops"][0]["type"] == OP_TYPE
    assert graph["tensor_values"]["state"]["sizes"] == [{"as_int": STATE_BYTES}]
    assert graph["tensor_values"]["y_out"]["sizes"] == [{"as_int": Y_OUT_BYTES}]

    env = build_compile_env(
        Path("/fake/set_env.sh"), Path("/fake/compiler"), [Path("/fake/opp")]
    )
    assert env["GE_PRECISION_MODE"] == "must_keep_origin_dtype"
    assert env["ASCEND_RT_VISIBLE_DEVICES"] == ""

    # Positive synthetic OMC + 4096-B aligned SubGraph
    omc_p = tmp_path / "mega_verify_s4.omc"
    omc_p.write_bytes(b"IMOD" + b"\x00" * 256 + b"\x7fELF" + b"\x00" * 64)
    w_dir = tmp_path / "weight"
    w_dir.mkdir()
    (w_dir / "SubGraph_abc.weight").write_bytes(b"\x00" * 4096)
    rep = verify_mega_omc_bundle(omc_p, weight_dir=w_dir)
    assert rep["aicpu"] == 0 and rep["libcpu"] == 0 and rep["elfs"] == 1
    assert len(rep["subgraphs"]) == 1 and rep["subgraphs"][0]["bytes"] == 4096

    # Negative: CPU fallback detected
    bad_omc = tmp_path / "bad.omc"
    bad_omc.write_bytes(b"IMOD" + b"\x00" * 256 + b"\x7fELF" + b"aicpu_tf_kernel")
    with pytest.raises(ValueError, match="CPU fallback"):
        verify_mega_omc_bundle(bad_omc)

    # Negative: unaligned SubGraph
    (w_dir / "SubGraph_bad.weight").write_bytes(b"\x00" * 100)
    with pytest.raises(ValueError, match="4096-B page-aligned"):
        verify_mega_omc_bundle(omc_p, weight_dir=w_dir)


def test_qsa_zero_copy_54_port_epair_export(tmp_path: Path) -> None:
    seg_sizes = [4096] * 9 + [1136054272]
    ep_dir = export_single_node_epair(
        tmp_path / "epair_54", seg_sizes=seg_sizes, qsa_zero_copy_ports=True
    )
    doc = json.loads((ep_dir / "prefill_ep_json_with_ascend_ir.json").read_text())
    graph = doc["graph_module"]["graph"]
    assert len(graph["inputs"]) == 54
    assert len(graph["outputs"]) == 1
    descs = {
        d["name"]: d for d in graph["nodes"][0]["ascend_ir"]["ops"][0]["inputDesc"]
    }
    assert descs["w9"] == {
        "name": "w9",
        "dtype": "DT_UINT8",
        "layout": "NCHW",
        "shape": [1, 1, 277357, 4096],
    }
    assert descs["k_0"] == {
        "name": "k_0",
        "dtype": "DT_INT8",
        "layout": "ND",
        "shape": [262144, 2, 1, 256],
    }
    assert descs["v_0"] == {
        "name": "v_0",
        "dtype": "DT_INT8",
        "layout": "ND",
        "shape": [262144, 2, 1, 256],
    }
    assert descs["qsa_scale_9"] == {
        "name": "qsa_scale_9",
        "dtype": "DT_FLOAT",
        "layout": "ND",
        "shape": [4, 262144],
    }
    assert descs["qsa_index_9"] == {
        "name": "qsa_index_9",
        "dtype": "DT_FLOAT16",
        "layout": "ND",
        "shape": [65536, 128],
    }
    assert descs["rope_table"] == {
        "name": "rope_table",
        "dtype": "DT_UINT8",
        "layout": "ND",
        "shape": [67108864, 1, 1, 1],
    }
    assert descs["state"] == {
        "name": "state",
        "dtype": "DT_UINT8",
        "layout": "NCHW",
        "shape": [1, 1, 40960, 4096],
    }
    assert descs["cmd"] == {
        "name": "cmd",
        "dtype": "DT_INT32",
        "layout": "ND",
        "shape": [4096],
    }
    assert descs["x_in"] == {
        "name": "x_in",
        "dtype": "DT_FLOAT16",
        "layout": "ND",
        "shape": [4, 8192],
    }


@pytest.mark.parametrize("zn128", [True, False])
def test_copy_fp16_preserves_qsa_index_layout(tmp_path: Path, zn128: bool) -> None:
    name = "layer_03_project_index_fp16_nz64"
    k, n = 128, 768
    nk = np.random.default_rng(43).normal(size=(n, k)).astype("<f2")
    nk[640:] = 0
    # NZ64 prefill stores 256-column panels with K in groups of 64.
    src = nk.reshape(3, 16, 16, 2, 4, 16).transpose(0, 3, 1, 4, 5, 2).tobytes()
    bank = tmp_path / "weight.bin"
    bank.write_bytes(src)
    layout = tmp_path / "layout.json"
    layout.write_text(json.dumps({"id": {"offset": 0, "size": len(src)}}))
    graph = {
        "nodes": [
            {
                "ascend_ir": {
                    "ops": [
                        {"type": "GemvFp16LocalLM", "name": "layer_03_project_index"}
                    ]
                },
                "inputs": [{"arg": {"as_tensor": {"name": name}}}],
            }
        ],
        "tensor_values": {name: {"sizes": [{"as_int": k}, {"as_int": n}]}},
    }
    (tmp_path / "prefill_ep_json_with_ascend_ir.json").write_text(
        json.dumps({"graph_module": {"graph": graph}})
    )
    (tmp_path / "weight_info.json").write_text(
        json.dumps(
            {
                "graphs": {"prefill": {name: "id"}},
                "blobs": {"id": {"size": len(src)}},
            }
        )
    )
    manifest = pack_megakernel_delta_weights(
        tmp_path,
        layout,
        tmp_path / "out",
        weight_bank_path=bank,
        copy_gemv_fp16=True,
        zn128_fp16=zn128,
    )
    entry = manifest["entries"]["raw:" + name]
    assert entry["shape"] == [640, k] and entry["size"] == 640 * k * 2
    raw = Path(manifest["delta_bin"]).read_bytes()
    actual = np.frombuffer(raw, dtype="<f2", count=640 * k, offset=entry["offset"])
    if zn128:
        actual = actual.reshape(5, k // 16, 8, 16, 16).transpose(0, 2, 3, 1, 4)
    np.testing.assert_array_equal(actual.reshape(640, k), nk[:640])


def test_repack_ab_proj_nz64_to_fzn128_exact() -> None:
    from weight_packer import repack_ab_proj_nz64_to_fzn128

    rng = np.random.default_rng(7)
    a = rng.normal(0.0, 0.2, size=(32, 2048)).astype("<f2")
    b = rng.normal(0.0, 0.2, size=(32, 2048)).astype("<f2")
    ab_kn = np.ascontiguousarray(
        np.concatenate([a, b], axis=0).T, dtype="<f2"
    )  # [2048, 64]
    parts = []
    for k0 in range(0, 2048, 64):
        blk = ab_kn[k0 : k0 + 64, :]
        parts.append(
            np.ascontiguousarray(
                blk.reshape(4, 16, 4, 16).transpose(2, 0, 1, 3)
            ).tobytes()
        )
    nz64 = b"".join(parts)

    fzn_bytes = repack_ab_proj_nz64_to_fzn128(nz64, 2048)
    assert len(fzn_bytes) == 128 * 2048 * 2
    fzn = (
        np.frombuffer(fzn_bytes, dtype="<f2").reshape(128, 8, 16, 16).astype(np.float32)
    )

    x = rng.normal(0.0, 0.5, size=(2048,)).astype("<f2").astype(np.float32)
    # Simulate RunFusedAbProjFp16 reduction: for each kb in 0..127, dot 16 k0 elements per col
    acc = np.zeros(128, dtype=np.float32)
    for kb in range(128):
        xk = x[kb * 16 : (kb + 1) * 16]
        acc += (fzn[kb].reshape(128, 16) * xk[None, :]).sum(axis=1)

    ref_a = x @ a.astype(np.float32).T
    ref_b = x @ b.astype(np.float32).T
    np.testing.assert_allclose(acc[0:32], ref_a, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(acc[32:64], 0.0, atol=0.0)
    np.testing.assert_allclose(acc[64:96], ref_b, atol=1e-4, rtol=1e-4)
    np.testing.assert_allclose(acc[96:128], 0.0, atol=0.0)
