# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""EPair post-export passes for 256K K8/V8 in-place KV and FP16 narrow HC block fusion."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

HIDDEN = 2048
STREAMS = 4
RANK = 256
ALIGNED_GATES = 16
RESIDUAL = HIDDEN * STREAMS


DOWN_NZ_SHAPE = (32, 69632)
UP_NZ_SHAPE = (RESIDUAL // 16, RANK, 16)


def _pack_down_inject_fused_from_raw(down: torch.Tensor, inject: torch.Tensor) -> bytes:
    """Pack into Prefill's exact pack_w_down_nz [32, 69632] layout for byte-identical weight sharing."""
    joint = np.vstack(
        [
            np.ascontiguousarray(down.detach().cpu().numpy(), dtype="<f2"),
            np.ascontiguousarray(inject[:STREAMS].detach().cpu().numpy(), dtype="<f2"),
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


def _repack_up_128_to_fused(up_packed_128: np.ndarray) -> bytes:
    """Repack into Prefill's exact pack_w_up_ninner_fp16 [512, 256, 16] layout for byte-identical weight sharing."""
    tensor = torch.from_numpy(up_packed_128.copy()).reshape(64, 16, 8, 16, 16)
    arr = np.ascontiguousarray(
        tensor.permute(0, 2, 3, 1, 4).contiguous().reshape(RESIDUAL, RANK).numpy(),
        dtype="<f2",
    )
    blk = arr.reshape(STREAMS, HIDDEN // 16, 16, RANK // 16, 16)
    parts = [
        np.ascontiguousarray(blk[:, c0:c1, :, :, :].transpose(0, 3, 1, 2, 4)).reshape(
            -1
        )
        for c0, c1 in ((0, 28), (28, 56), (56, 84), (84, 112), (112, 128))
    ]
    return np.ascontiguousarray(np.concatenate(parts).reshape(UP_NZ_SHAPE)).tobytes()


def patch_epair_k8v8_inplace(
    ep_dir: Path, tag: str, *, keep_draft_kv_sync_out: bool = False
) -> None:
    """Convert exported QSA KV cache banks to 256K in-place K8/V8 layout."""
    ep_json = ep_dir / "prefill_ep_json_with_ascend_ir.json"
    doc = json.loads(ep_json.read_text())
    graph = doc["graph_module"]["graph"]
    nodes = graph["nodes"]
    tv = graph.get("tensor_values", {})

    k0_dtype = None
    for tname, meta in tv.items():
        if (tname.startswith("past_key_values_") and tname.endswith("_0")) or tname in (
            "draft_key",
            "draft_key_codes",
        ):
            k0_dtype = meta["dtype"]
            break
    if k0_dtype is None:
        raise RuntimeError(f"[{tag}] Could not find int8 dtype enum in tensor_values")

    for tname, meta in list(tv.items()):
        if (
            tname.startswith("past_key_values_") and tname.endswith("_1")
        ) or tname == "draft_value":
            meta["dtype"] = k0_dtype
        elif (
            "qsa_scale_" in tname
            or tname in ("draft_scale", "draft_key_scales")
            or tname.endswith("_write_kv_next_scales")
        ):
            if (
                meta.get("sizes")
                and len(meta["sizes"]) == 2
                and meta["sizes"][0].get("as_int") == 2
            ):
                meta["sizes"][0]["as_int"] = 4

    layer_kvsync_ir: dict[str, str] = {}
    layer_kvsync_tname: dict[str, str] = {}
    layer_hist_ir: dict[str, str] = {}
    layer_hist_tname: dict[str, str] = {}
    drop_out_tnames: set[str] = set()
    old_to_new_tname: dict[str, str] = {}
    extra_sync_outputs: list[str] = []

    for node in nodes:
        ops = node.get("ascend_ir", {}).get("ops", [])
        if len(ops) != 1:
            continue
        op = ops[0]
        otype = op.get("type")
        oname = op.get("name", "")
        if otype == "QsaKvCacheAppendLocalLM":
            op["inputDesc"][2]["dtype"] = "DT_INT8"
            op["inputDesc"][4]["shape"]["dim"][0] = "4"
            old_outs = [o["as_tensor"]["name"] for o in node["outputs"]]
            drop_out_tnames.update(old_outs)
            lpref = oname.split("_write_kv")[0]
            sync_tname = f"{oname}_sync"
            tv[sync_tname] = {
                "dtype": 4,
                "sizes": [{"as_int": 8}],
                "strides": [{"as_int": 1}],
                "storage_offset": {"as_int": 0},
                "layout": 7,
                "requires_grad": False,
                "device": {"type": "cpu", "index": None},
            }
            node["outputs"] = [{"as_tensor": {"name": sync_tname}}]
            op["outputDesc"] = [
                {
                    "name": "kv_sync",
                    "dtype": "DT_INT32",
                    "layout": "ND",
                    "shape": {"dim": ["8"]},
                }
            ]
            if "mapping" in node["ascend_ir"]:
                node["ascend_ir"]["mapping"]["outputs"] = {sync_tname: f"{oname}:0"}
            layer_kvsync_ir[lpref] = f"{oname}:0"
            layer_kvsync_tname[lpref] = sync_tname
            layer_hist_ir[lpref + "_val"] = op["input"][2]
            layer_hist_ir[lpref + "_key"] = op["input"][3]
            layer_hist_ir[lpref + "_scl"] = op["input"][4]
            layer_hist_tname[lpref + "_val"] = node["inputs"][2]["arg"]["as_tensor"][
                "name"
            ]
            layer_hist_tname[lpref + "_key"] = node["inputs"][3]["arg"]["as_tensor"][
                "name"
            ]
            layer_hist_tname[lpref + "_scl"] = node["inputs"][4]["arg"]["as_tensor"][
                "name"
            ]
            old_to_new_tname[old_outs[0]] = layer_hist_tname[lpref + "_val"]
            old_to_new_tname[old_outs[1]] = layer_hist_tname[lpref + "_key"]
            old_to_new_tname[old_outs[2]] = layer_hist_tname[lpref + "_scl"]
            if keep_draft_kv_sync_out and (
                "draft_refresh" in oname or "draft_prefill" in oname
            ):
                extra_sync_outputs.append(sync_tname)
        elif otype == "W4a8QsaKvNormRopeAppendLocalLM":
            op["inputDesc"][10]["dtype"] = "DT_INT8"
            op["inputDesc"][12]["shape"]["dim"][0] = "4"
            old_outs = [o["as_tensor"]["name"] for o in node["outputs"]]
            drop_out_tnames.update(old_outs[2:5])
            lpref = oname.split("_write_kv")[0]
            sync_tname = f"{oname}_sync"
            tv[sync_tname] = {
                "dtype": 4,
                "sizes": [{"as_int": 8}],
                "strides": [{"as_int": 1}],
                "storage_offset": {"as_int": 0},
                "layout": 7,
                "requires_grad": False,
                "device": {"type": "cpu", "index": None},
            }
            node["outputs"] = [
                node["outputs"][0],
                node["outputs"][1],
                {"as_tensor": {"name": sync_tname}},
            ]
            op["outputDesc"] = [
                op["outputDesc"][0],
                op["outputDesc"][1],
                {
                    "name": "kv_sync",
                    "dtype": "DT_INT32",
                    "layout": "ND",
                    "shape": {"dim": ["8"]},
                },
            ]
            if "mapping" in node["ascend_ir"]:
                m_out = node["ascend_ir"]["mapping"]["outputs"]
                for dropped in old_outs[2:5]:
                    m_out.pop(dropped, None)
                m_out[sync_tname] = f"{oname}:2"
            layer_kvsync_ir[lpref] = f"{oname}:2"
            layer_kvsync_tname[lpref] = sync_tname
            layer_hist_ir[lpref + "_val"] = op["input"][10]
            layer_hist_ir[lpref + "_key"] = op["input"][11]
            layer_hist_ir[lpref + "_scl"] = op["input"][12]
            layer_hist_tname[lpref + "_val"] = node["inputs"][10]["arg"]["as_tensor"][
                "name"
            ]
            layer_hist_tname[lpref + "_key"] = node["inputs"][11]["arg"]["as_tensor"][
                "name"
            ]
            layer_hist_tname[lpref + "_scl"] = node["inputs"][12]["arg"]["as_tensor"][
                "name"
            ]
            old_to_new_tname[old_outs[2]] = layer_hist_tname[lpref + "_val"]
            old_to_new_tname[old_outs[3]] = layer_hist_tname[lpref + "_key"]
            old_to_new_tname[old_outs[4]] = layer_hist_tname[lpref + "_scl"]
            if keep_draft_kv_sync_out and (
                "draft_refresh" in oname or "draft_prefill" in oname
            ):
                extra_sync_outputs.append(sync_tname)
        elif otype in (
            "QsaIndexCacheAppendLocalLM",
            "QsaIndexAppendTopKPrefillLocalLM",
            "Fp16QsaIdxPrepAppendLocalLM",
            "QsaIndexTopkDecodeFusedLocalLM",
        ):
            if otype in (
                "QsaIndexCacheAppendLocalLM",
                "QsaIndexAppendTopKPrefillLocalLM",
            ):
                hist_idx, expect_outs = 1, 4
            elif otype == "Fp16QsaIdxPrepAppendLocalLM":
                hist_idx, expect_outs = 7, 6
            else:
                hist_idx, expect_outs = 5, 4
            if (
                len(op["outputDesc"]) == expect_outs
                and op["outputDesc"][0]["name"] == "groups"
            ):
                lpref = oname.split("_write_index")[0]
                grp_out_tname = node["outputs"][0]["as_tensor"]["name"]
                drop_out_tnames.add(grp_out_tname)
                layer_hist_ir[lpref + "_idx"] = op["input"][hist_idx]
                layer_hist_tname[lpref + "_idx"] = node["inputs"][hist_idx]["arg"][
                    "as_tensor"
                ]["name"]
                old_to_new_tname[grp_out_tname] = layer_hist_tname[lpref + "_idx"]
                node["outputs"] = node["outputs"][1:]
                op["outputDesc"] = op["outputDesc"][1:]
                if "mapping" in node["ascend_ir"]:
                    m_out = node["ascend_ir"]["mapping"]["outputs"]
                    m_out.pop(grp_out_tname, None)
                    for key, val in list(m_out.items()):
                        base, port = val.rsplit(":", 1)
                        m_out[key] = f"{base}:{int(port) - 1}"

    for node in nodes:
        ops = node.get("ascend_ir", {}).get("ops", [])
        if len(ops) != 1:
            continue
        op = ops[0]
        otype = op.get("type")
        oname = op.get("name", "")

        for idx_i, ir_in in enumerate(op.get("input", [])):
            if "_write_index:" in ir_in:
                base, port = ir_in.rsplit(":", 1)
                lpref = base.split("_write_index")[0]
                p = int(port)
                op["input"][idx_i] = (
                    layer_hist_ir[lpref + "_idx"] if p == 0 else f"{base}:{p - 1}"
                )

        for inp in node.get("inputs", []):
            at = inp.get("arg", {}).get("as_tensor")
            if at and at["name"] in old_to_new_tname:
                at["name"] = old_to_new_tname[at["name"]]

        if otype == "QsaSparseAttnPrefillLocalLM":
            lpref = oname.split("_fold")[0]
            op["input"][1] = layer_hist_ir[lpref + "_key"]
            op["input"][2] = layer_hist_ir[lpref + "_scl"]
            op["input"][4] = layer_hist_ir[lpref + "_val"]
            op["inputDesc"][2]["shape"]["dim"][0] = "4"
            op["inputDesc"][4]["dtype"] = "DT_INT8"
            op["input"].append(layer_kvsync_ir[lpref])
            op["inputDesc"].append(
                {
                    "name": "kv_sync",
                    "dtype": "DT_INT32",
                    "layout": "ND",
                    "shape": {"dim": ["8"]},
                }
            )
            node["inputs"].append(
                {
                    "name": "kv_sync",
                    "arg": {"as_tensor": {"name": layer_kvsync_tname[lpref]}},
                    "kind": 1,
                }
            )
        elif otype in ("QsaGatherDequantKvLocalLM", "QsaSparseAttnDecodeLocalLM"):
            lpref = (
                oname.split("_gather_kv")[0]
                if otype == "QsaGatherDequantKvLocalLM"
                else oname.split("_sparse_attn")[0]
            )
            op["input"][1] = layer_hist_ir[lpref + "_key"]
            op["input"][2] = layer_hist_ir[lpref + "_scl"]
            op["input"][3] = layer_hist_ir[lpref + "_val"]
            op["inputDesc"][2]["shape"]["dim"][0] = "4"
            op["inputDesc"][3]["dtype"] = "DT_INT8"
            op["input"].append(layer_kvsync_ir[lpref])
            op["inputDesc"].append(
                {
                    "name": "kv_sync",
                    "dtype": "DT_INT32",
                    "layout": "ND",
                    "shape": {"dim": ["8"]},
                }
            )
            node["inputs"].append(
                {
                    "name": "kv_sync",
                    "arg": {"as_tensor": {"name": layer_kvsync_tname[lpref]}},
                    "kind": 1,
                }
            )

        if "mapping" in node["ascend_ir"] and len(node.get("inputs", [])) == len(
            op.get("input", [])
        ):
            new_m_in = {}
            for inp, ir_in in zip(node["inputs"], op["input"]):
                at = inp.get("arg", {}).get("as_tensor")
                if at:
                    new_m_in[at["name"]] = ir_in
            node["ascend_ir"]["mapping"]["inputs"] = new_m_in

    orig_out_n = len(graph["outputs"])
    graph["outputs"] = [
        o
        for o in graph["outputs"]
        if o.get("as_tensor", {}).get("name") not in drop_out_tnames
    ]
    for st in extra_sync_outputs:
        graph["outputs"].append({"as_tensor": {"name": st}})
    sig = doc["graph_module"].get("signature", {})
    if "output_specs" in sig:
        sig["output_specs"] = [
            spec
            for spec in sig["output_specs"]
            if spec.get("user_output", {})
            .get("arg", {})
            .get("as_tensor", {})
            .get("name")
            not in drop_out_tnames
        ]
        for st in extra_sync_outputs:
            sig["output_specs"].append(
                {"user_output": {"arg": {"as_tensor": {"name": st}}}}
            )

    if tag == "verify_s4" and os.getenv("QWEN4_FUSE_QSA_DECODE", "0") != "0":
        from qsa_decode_fusion import fuse_qsa_decode

        fuse_qsa_decode(graph, tag)
    ep_json.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(
        f"[K8V8_PATCH] {tag}: outputs {orig_out_n} -> {len(graph['outputs'])} (extra_sync={len(extra_sync_outputs)})",
        flush=True,
    )


def fuse_hc_block_fp16(ep_dir: Path, tag: str) -> int:
    """Fuse narrow mHC boundaries into FP16 MhcBlockQuantDecodeLocalLM and absorb adjacent DynamicQuant."""
    ep_json = ep_dir / "prefill_ep_json_with_ascend_ir.json"
    winfo_p = ep_dir / "weight_info.json"
    doc = json.loads(ep_json.read_text())
    winfo = json.loads(winfo_p.read_text())
    graph = doc["graph_module"]["graph"]
    nodes = graph["nodes"]
    preserve_mix = tag in ("mtp_draft", "draft_s3")

    consumer_count: Counter[str] = Counter()
    consumers_of: dict[str, list[int]] = {}
    for idx, node in enumerate(nodes):
        for inp in node.get("inputs", []):
            arg = inp.get("arg", {})
            if "as_tensor" in arg:
                tname = arg["as_tensor"]["name"]
                consumer_count[tname] += 1
                consumers_of.setdefault(tname, []).append(idx)
    for out in graph.get("outputs", []):
        if "as_tensor" in out:
            consumer_count[out["as_tensor"]["name"]] += 1

    prod_by_out = {}
    for idx, node in enumerate(nodes):
        ops = node.get("ascend_ir", {}).get("ops", [])
        if len(ops) != 1:
            continue
        for out in node.get("outputs", []):
            if "as_tensor" in out:
                prod_by_out[out["as_tensor"]["name"]] = (idx, node, ops[0])

    gkey = next(iter(winfo["graphs"].keys()))
    gmap = winfo["graphs"][gkey]
    blobs = winfo["blobs"]
    fused_path = ep_dir / "hc_fused_weights.bin"
    indexed_size = max(
        (
            b["offset"] + b["size"]
            for b in blobs.values()
            if b["bin"] == fused_path.name
        ),
        default=0,
    )
    if indexed_size:
        if fused_path.stat().st_size < indexed_size:
            raise ValueError(f"Truncated HC weights: {fused_path}")
        return 0
    src_wfile = open(ep_dir / "weights.bin", "rb")
    fused_wfile = fused_path.open("wb")
    fused_offset = 0

    def read_fp16(tname: str, expected_elems: int) -> np.ndarray:
        sha = gmap[tname]
        blob = blobs[sha]
        if blob["size"] != expected_elems * 2:
            raise ValueError(f"{tname}: {blob['size']} != {expected_elems * 2}")
        src_wfile.seek(blob["offset"])
        return np.frombuffer(src_wfile.read(blob["size"]), dtype=np.float16)

    def add_w(tname: str, data: bytes) -> None:
        nonlocal fused_offset
        sha = hashlib.sha256(data).hexdigest()
        if sha not in blobs:
            fused_wfile.write(data)
            blobs[sha] = {
                "bin": "hc_fused_weights.bin",
                "offset": fused_offset,
                "size": len(data),
                "sha256": sha,
                "format": "ND",
                "_is_weight": True,
            }
            fused_offset += len(data)
        gmap[tname] = sha

    skip: set[int] = set()
    redirects: dict[str, str] = {}
    removed_w: set[str] = set()
    new_w: list[tuple[str, tuple[int, ...]]] = []
    added_zero_w: set[str] = set()
    fused_hc = 0
    fused_dq = 0

    def ensure_zero_stub(wname: str, shape: tuple[int, ...]) -> None:
        if wname in added_zero_w:
            return
        added_zero_w.add(wname)
        elems = 1
        for dim in shape:
            elems *= dim
        add_w(wname, bytes(elems * 2))
        new_w.append((wname, shape))

    try:
        for idx_mix, n_mix in enumerate(nodes):
            ops_mix = n_mix.get("ascend_ir", {}).get("ops", [])
            if len(ops_mix) != 1 or ops_mix[0]["type"] != "MhcStreamMixLocalLM":
                continue
            op_mix = ops_mix[0]
            norm_t = n_mix["inputs"][0]["arg"]["as_tensor"]["name"]
            mix_t = n_mix["inputs"][1]["arg"]["as_tensor"]["name"]
            low_t = n_mix["inputs"][2]["arg"]["as_tensor"]["name"]
            if (
                norm_t not in prod_by_out
                or mix_t not in prod_by_out
                or low_t not in prod_by_out
            ):
                continue
            idx_an, n_an, op_an = prod_by_out[norm_t]
            idx_up, n_up, op_up = prod_by_out[mix_t]
            idx_di, n_di, op_di = prod_by_out[low_t]
            is_add_norm = op_an["type"] == "MhcAddRmsNormLocalLM"
            is_standalone_norm = (
                op_an["type"] == "MhcRmsNormLocalLM" and len(n_an["inputs"]) == 2
            )
            if not (is_add_norm or is_standalone_norm):
                continue
            if (
                op_di["type"] != "MhcDownInjectProjLocalLM"
                or op_up["type"] != "MhcUpProjLocalLM"
            ):
                continue
            rows_str = op_an["inputDesc"][0]["shape"]["dim"][0]
            rows_int = int(rows_str)
            if not 1 <= rows_int <= 4:
                continue
            act_t = n_up["inputs"][0]["arg"]["as_tensor"]["name"]
            if act_t not in prod_by_out:
                continue
            idx_silu, n_silu, op_silu = prod_by_out[act_t]
            if (
                op_silu["type"] != "MhcSiluLocalLM"
                or n_silu["inputs"][0]["arg"]["as_tensor"]["name"] != low_t
                or n_di["inputs"][0]["arg"]["as_tensor"]["name"] != norm_t
            ):
                continue
            if (
                consumer_count[norm_t] != 2
                or consumer_count[low_t] != 2
                or consumer_count[act_t] != 1
                or consumer_count[mix_t] != 1
            ):
                continue

            up_w_t = n_up["inputs"][1]["arg"]["as_tensor"]["name"]
            if up_w_t not in gmap:
                continue
            if len(n_di["inputs"]) != 3:
                continue
            dw_t, iw_t = (
                n_di["inputs"][1]["arg"]["as_tensor"]["name"],
                n_di["inputs"][2]["arg"]["as_tensor"]["name"],
            )
            if dw_t not in gmap or iw_t not in gmap:
                continue
            di_bytes = _pack_down_inject_fused_from_raw(
                torch.from_numpy(
                    read_fp16(dw_t, RESIDUAL * RANK).reshape(RESIDUAL, RANK).T.copy()
                ),
                torch.from_numpy(
                    read_fp16(iw_t, RESIDUAL * ALIGNED_GATES)
                    .reshape(RESIDUAL, ALIGNED_GATES)
                    .T.copy()
                ),
            )
            di_old = [dw_t, iw_t]

            up_bytes = _repack_up_128_to_fused(read_fp16(up_w_t, RANK * RESIDUAL))
            di_fn, up_fn = f"{op_an['name']}_di_fused_w", f"{op_an['name']}_up_fused_w"
            add_w(di_fn, di_bytes)
            add_w(up_fn, up_bytes)
            new_w.extend([(di_fn, DOWN_NZ_SHAPE), (up_fn, UP_NZ_SHAPE)])
            removed_w.update(di_old + [up_w_t])

            an_ir, mix_ir = n_an["ascend_ir"], n_mix["ascend_ir"]
            orig_mix_name = op_mix["name"]
            fused_name = f"{op_an['name']}_block_a8"
            values = graph["tensor_values"]
            if is_add_norm:
                res_e, lay_e, gin_e, gain_e = n_an["inputs"][:4]
                res_ref, lay_ref, gin_ref, gain_ref = op_an["input"][:4]
                res_d, lay_d, gin_d, gain_d = op_an["inputDesc"][:4]
                upd_e = n_an["outputs"][0]
                upd_t = upd_e["as_tensor"]["name"]
                upd_d = dict(op_an["outputDesc"][0], name="updated")
                redirects[an_ir["mapping"]["outputs"][upd_t]] = f"{fused_name}:0"
            else:
                res_e, gain_e = n_an["inputs"][0], n_an["inputs"][1]
                res_ref, gain_ref = op_an["input"][0], op_an["input"][1]
                res_d, gain_d = op_an["inputDesc"][0], op_an["inputDesc"][1]
                zl_name = f"_hc_zero_layer_r{rows_int}"
                zg_name = f"_hc_zero_gates_r{rows_int}"
                ensure_zero_stub(zl_name, (rows_int, HIDDEN))
                ensure_zero_stub(zg_name, (rows_int, ALIGNED_GATES))
                lay_e = {
                    "name": "layer_output",
                    "arg": {"as_tensor": {"name": zl_name}},
                    "kind": 1,
                }
                gin_e = {
                    "name": "gates_in",
                    "arg": {"as_tensor": {"name": zg_name}},
                    "kind": 1,
                }
                lay_ref, gin_ref = f"{zl_name}:0", f"{zg_name}:0"
                lay_d = {
                    "name": "layer_output",
                    "dtype": "DT_FLOAT16",
                    "layout": "ND",
                    "shape": {"dim": [rows_str, str(HIDDEN)]},
                }
                gin_d = {
                    "name": "gates_in",
                    "dtype": "DT_FLOAT16",
                    "layout": "ND",
                    "shape": {"dim": [rows_str, str(ALIGNED_GATES)]},
                }
                upd_t = f"{fused_name}_unused_updated"
                upd_e = {"as_tensor": {"name": upd_t}}
                upd_d = dict(res_d, name="updated")
                res_tname = res_e["arg"]["as_tensor"]["name"]
                if res_tname in values:
                    values[upd_t] = dict(values[res_tname])

            mix_e, gate_e = n_mix["outputs"][:2]
            mix_t_o, gate_t = mix_e["as_tensor"]["name"], gate_e["as_tensor"]["name"]

            dq_idx = None
            for c_idx in consumers_of.get(mix_t_o, []):
                c_ops = nodes[c_idx].get("ascend_ir", {}).get("ops", [])
                if len(c_ops) == 1 and c_ops[0]["type"] == "DynamicQuant":
                    dq_idx = c_idx
                    break
            emit_a8 = dq_idx is not None and not preserve_mix
            if emit_a8:
                n_dq = nodes[dq_idx]
                op_dq = n_dq["ascend_ir"]["ops"][0]
                codes_e, scale_e = n_dq["outputs"][0], n_dq["outputs"][1]
                codes_t, scale_t = (
                    codes_e["as_tensor"]["name"],
                    scale_e["as_tensor"]["name"],
                )
                old_codes_ref = n_dq["ascend_ir"]["mapping"]["outputs"][codes_t]
                old_scale_ref = n_dq["ascend_ir"]["mapping"]["outputs"][scale_t]
                codes_d = dict(op_dq["outputDesc"][0], name="codes")
                scale_d = dict(op_dq["outputDesc"][1], name="scale")
                skip.add(dq_idx)
                fused_dq += 1
            else:
                codes_t, scale_t = (
                    f"{fused_name}_unused_codes",
                    f"{fused_name}_unused_scale",
                )
                codes_e, scale_e = (
                    {"as_tensor": {"name": codes_t}},
                    {"as_tensor": {"name": scale_t}},
                )
                old_codes_ref = old_scale_ref = None
                codes_d = {
                    "name": "codes",
                    "dtype": "DT_INT8",
                    "layout": "ND",
                    "shape": {"dim": [rows_str, str(HIDDEN)]},
                }
                scale_d = {
                    "name": "scale",
                    "dtype": "DT_FLOAT",
                    "layout": "ND",
                    "shape": {"dim": [rows_str]},
                }
                if mix_t_o in values:
                    values[codes_t] = dict(values[mix_t_o], dtype=2)
                    values[scale_t] = dict(
                        values[mix_t_o],
                        dtype=7,
                        sizes=[{"as_int": rows_int}],
                        strides=[{"as_int": 1}],
                    )

            redirects[mix_ir["mapping"]["outputs"][mix_t_o]] = f"{fused_name}:1"
            redirects[mix_ir["mapping"]["outputs"][gate_t]] = f"{fused_name}:2"
            if old_codes_ref:
                redirects[old_codes_ref] = f"{fused_name}:3"
            if old_scale_ref:
                redirects[old_scale_ref] = f"{fused_name}:4"

            op_mix["name"] = fused_name
            op_mix["type"] = "MhcBlockQuantDecodeLocalLM"
            op_mix["attr"] = dict(op_an["attr"])
            if (
                preserve_mix
                or orig_mix_name.startswith("readout_")
                or op_an["name"].startswith("readout_")
            ):
                op_mix["attr"]["fp32_mix"] = {"i": 1}
            if not is_add_norm:
                op_mix["attr"]["has_residual"] = {"i": 0}
            if not emit_a8:
                op_mix["attr"]["emit_a8"] = {"i": 0}
            op_mix["input"] = [
                res_ref,
                lay_ref,
                gin_ref,
                gain_ref,
                f"{di_fn}:0",
                f"{up_fn}:0",
            ]
            op_mix["inputDesc"] = [
                dict(res_d, name="residual"),
                dict(lay_d, name="layer_output"),
                dict(gin_d, name="gates_in"),
                dict(gain_d, name="gain"),
                {
                    "name": "down_inject_weight",
                    "dtype": "DT_FLOAT16",
                    "layout": "ND",
                    "shape": {"dim": [str(d) for d in DOWN_NZ_SHAPE]},
                },
                {
                    "name": "up_weight",
                    "dtype": "DT_FLOAT16",
                    "layout": "ND",
                    "shape": {"dim": [str(d) for d in UP_NZ_SHAPE]},
                },
            ]
            op_mix["outputDesc"] = [
                upd_d,
                dict(op_mix["outputDesc"][0], name="mixed"),
                dict(op_mix["outputDesc"][1], name="gates"),
                codes_d,
                scale_d,
            ]
            n_mix["inputs"] = [
                dict(res_e, name="residual"),
                dict(lay_e, name="layer_output"),
                dict(gin_e, name="gates_in"),
                dict(gain_e, name="gain"),
                {
                    "name": "down_inject_weight",
                    "arg": {"as_tensor": {"name": di_fn}},
                    "kind": 1,
                },
                {"name": "up_weight", "arg": {"as_tensor": {"name": up_fn}}, "kind": 1},
            ]
            n_mix["outputs"] = [upd_e, mix_e, gate_e, codes_e, scale_e]
            mix_ir["mapping"]["inputs"] = {
                res_e["arg"]["as_tensor"]["name"]: res_ref,
                lay_e["arg"]["as_tensor"]["name"]: lay_ref,
                gin_e["arg"]["as_tensor"]["name"]: gin_ref,
                gain_e["arg"]["as_tensor"]["name"]: gain_ref,
                di_fn: f"{di_fn}:0",
                up_fn: f"{up_fn}:0",
            }
            mix_ir["mapping"]["outputs"] = {
                upd_t: f"{fused_name}:0",
                mix_t_o: f"{fused_name}:1",
                gate_t: f"{fused_name}:2",
                codes_t: f"{fused_name}:3",
                scale_t: f"{fused_name}:4",
            }
            skip.update([idx_an, idx_di, idx_silu, idx_up])
            fused_hc += 1
    finally:
        src_wfile.close()
        fused_wfile.close()

    graph["inputs"] = [
        i
        for i in graph["inputs"]
        if not ("as_tensor" in i and i["as_tensor"]["name"] in removed_w)
    ]
    tvals = graph.get("tensor_values", {})
    for wn in removed_w:
        tvals.pop(wn, None)
        gmap.pop(wn, None)
    for wn, shape in new_w:
        strides = []
        acc_s = 1
        for d in reversed(shape):
            strides.append(acc_s)
            acc_s *= d
        strides.reverse()
        graph["inputs"].append({"as_tensor": {"name": wn}})
        tvals[wn] = {
            "dtype": 6,
            "sizes": [{"as_int": d} for d in shape],
            "strides": [{"as_int": s} for s in strides],
            "storage_offset": {"as_int": 0},
            "layout": 7,
            "requires_grad": False,
            "device": {"type": "cpu", "index": None},
        }
    sig = doc["graph_module"].get("signature", {})
    if "input_specs" in sig:
        sig["input_specs"] = [
            sp
            for sp in sig["input_specs"]
            if not (
                sp.get("parameter")
                and sp["parameter"].get("parameter_name") in removed_w
            )
        ]
        for wn, _ in new_w:
            sig["input_specs"].append(
                {"parameter": {"arg": {"name": wn}, "parameter_name": wn}}
            )

    graph["nodes"] = [node for idx, node in enumerate(nodes) if idx not in skip]
    for node in graph["nodes"]:
        ir = node.get("ascend_ir", {})
        for op in ir.get("ops", []):
            if "input" in op:
                op["input"] = [redirects.get(r, r) for r in op["input"]]
        for mp in ir.get("mapping", {}).values():
            for key, val in list(mp.items()):
                if val in redirects:
                    mp[key] = redirects[val]

    ep_json.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    winfo_p.write_text(json.dumps(winfo, indent=2) + "\n")
    print(
        f"[HC_FUSE] {tag}: fused {fused_hc}x MhcBlockQuantDecodeLocalLM (+ {fused_dq}x DynamicQuant absorbed)",
        flush=True,
    )
    return fused_hc
