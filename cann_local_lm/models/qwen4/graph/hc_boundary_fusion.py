# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fuse adjacent Qwen4 HC writes and normalizations in an exported EPair."""


def fuse_hc_boundaries(module, *, last_live_row=None):
    graph = module["graph"]
    graph_inputs = {
        value["as_tensor"]["name"] for value in graph["inputs"] if "as_tensor" in value
    }
    producers = {}
    skip = set()
    redirects = {}

    for index, entry in enumerate(graph["nodes"]):
        ir = entry.get("ascend_ir", {})
        ops = ir.get("ops", [])
        if len(ops) != 1:
            continue
        op = ops[0]
        if op["type"] == "MhcResidualAddLocalLM":
            (updated,) = (value["as_tensor"]["name"] for value in entry["outputs"])
            producers[updated] = entry
            continue

        if op["type"] == "MhcAddRmsNormDownInjectLocalLM":
            has_res = str(op.get("attr", {}).get("has_residual", {}).get("i", "1"))
            if (
                has_res != "0"
                or len(entry["inputs"]) != 4
                or len(entry["outputs"]) != 4
            ):
                continue
            residual, gain, w_down, live = (
                value["arg"]["as_tensor"]["name"] for value in entry["inputs"]
            )
            if (
                residual not in producers
                or gain not in graph_inputs
                or w_down not in graph_inputs
                or live not in graph_inputs
            ):
                continue

            add = producers.pop(residual)
            add_ir = add["ascend_ir"]
            fused = add_ir["ops"][0]
            if (
                op["input"][0] != add_ir["mapping"]["outputs"][residual]
                or op["inputDesc"][0]["shape"] != fused["outputDesc"][0]["shape"]
                or op["inputDesc"][0]["dtype"] != fused["outputDesc"][0]["dtype"]
                or fused["attr"]
                or "epsilon" not in op["attr"]
            ):
                raise ValueError(f"Unexpected wide HC boundary at {op['name']}")

            res_in_e, delta_in_e, gates_in_e = add["inputs"]
            res_in_d, delta_in_d, gates_in_d = fused["inputDesc"]
            res_in_w, delta_in_w, gates_in_w = fused["input"]

            fused["type"] = "MhcAddRmsNormDownInjectLocalLM"
            fused["attr"] = {
                "epsilon": op["attr"]["epsilon"],
                "has_residual": {"i": "1"},
            }
            fused["inputDesc"] = [
                dict(res_in_d, name="residual"),
                op["inputDesc"][1],
                op["inputDesc"][2],
                op["inputDesc"][3],
                dict(delta_in_d, name="delta"),
                dict(gates_in_d, name="prev_gates"),
            ]
            fused["input"] = [
                res_in_w,
                op["input"][1],
                op["input"][2],
                op["input"][3],
                delta_in_w,
                gates_in_w,
            ]
            add["inputs"] = [
                dict(res_in_e, name="residual"),
                entry["inputs"][1],
                entry["inputs"][2],
                entry["inputs"][3],
                dict(delta_in_e, name="delta"),
                dict(gates_in_e, name="prev_gates"),
            ]
            add_ir["mapping"]["inputs"] = {
                res_in_e["arg"]["as_tensor"]["name"]: res_in_w,
                gain: ir["mapping"]["inputs"][gain],
                w_down: ir["mapping"]["inputs"][w_down],
                live: ir["mapping"]["inputs"][live],
                delta_in_e["arg"]["as_tensor"]["name"]: delta_in_w,
                gates_in_e["arg"]["as_tensor"]["name"]: gates_in_w,
            }
            fused["outputDesc"] = [fused["outputDesc"][0], *op["outputDesc"][1:]]
            add["outputs"] = [add["outputs"][0], *entry["outputs"][1:]]
            for out_idx in (1, 2, 3):
                tname = entry["outputs"][out_idx]["as_tensor"]["name"]
                old_ref = ir["mapping"]["outputs"][tname]
                new_ref = f"{fused['name']}:{out_idx}"
                redirects[old_ref] = new_ref
                add_ir["mapping"]["outputs"][tname] = new_ref
            unused_upd = entry["outputs"][0]["as_tensor"]["name"]
            graph.get("tensor_values", {}).pop(unused_upd, None)
            skip.add(index)
            continue

        if op["type"] != "MhcRmsNormLocalLM":
            continue
        if len(entry["inputs"]) < 2:
            continue
        residual, gain = (
            entry["inputs"][0]["arg"]["as_tensor"]["name"],
            entry["inputs"][1]["arg"]["as_tensor"]["name"],
        )
        if residual not in producers or gain not in graph_inputs:
            continue

        add = producers.pop(residual)
        add_ir = add["ascend_ir"]
        fused = add_ir["ops"][0]
        (normalized,) = (value["as_tensor"]["name"] for value in entry["outputs"])
        normalized_ref = ir["mapping"]["outputs"][normalized]
        if (
            op["input"][0] != add_ir["mapping"]["outputs"][residual]
            or op["inputDesc"][0]["shape"] != fused["outputDesc"][0]["shape"]
            or op["inputDesc"][0]["dtype"] != fused["outputDesc"][0]["dtype"]
            or fused["attr"]
            or set(op["attr"]) != {"epsilon"}
        ):
            raise ValueError(f"Unexpected HC boundary at {op['name']}")

        # Both views retain their original tensor names and FP16 boundaries.
        fused["type"] = (
            "MhcAddRmsNormPrefillLocalLM"
            if last_live_row is not None
            else "MhcAddRmsNormLocalLM"
        )
        fused["attr"] = op["attr"]
        fused["inputDesc"].append(op["inputDesc"][1])
        fused["outputDesc"].append(op["outputDesc"][0])
        fused["input"].append(op["input"][1])
        add["inputs"].append(entry["inputs"][1])
        add["outputs"].extend(entry["outputs"])
        add_ir["mapping"]["inputs"][gain] = ir["mapping"]["inputs"][gain]
        if last_live_row is not None:
            fused["inputDesc"].append(
                {
                    "name": "last_live_row",
                    "dtype": "DT_INT32",
                    "layout": "ND",
                    "shape": {"dim": ["1"]},
                }
            )
            fused["input"].append(last_live_row + ":0")
            add["inputs"].append(
                {
                    "name": "last_live_row",
                    "arg": {"as_tensor": {"name": last_live_row}},
                    "kind": 1,
                }
            )
            add_ir["mapping"]["inputs"][last_live_row] = last_live_row + ":0"
        redirects[normalized_ref] = fused["name"] + ":1"
        add_ir["mapping"]["outputs"][normalized] = redirects[normalized_ref]
        skip.add(index)

    graph["nodes"] = [
        entry for index, entry in enumerate(graph["nodes"]) if index not in skip
    ]
    for entry in graph["nodes"]:
        ir = entry.get("ascend_ir", {})
        for op in ir.get("ops", []):
            if "input" in op:
                op["input"] = [redirects.get(ref, ref) for ref in op["input"]]
        for mapping in ir.get("mapping", {}).values():
            for name, ref in mapping.items():
                mapping[name] = redirects.get(ref, ref)
    return len(skip)
