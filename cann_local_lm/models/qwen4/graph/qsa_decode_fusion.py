# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Fuse the ten main Verify S4 QSA triples after K8/V8 alias normalization."""

from collections import Counter
import math
import os


_MIN_CAPACITY = 2048
_MAX_CAPACITY = 262144
_CAPACITY_ALIGN = 2048


def _tensor(arg):
    return arg.get("as_tensor", {}).get("name")


def _spec(desc):
    if desc["layout"] != "ND":
        raise ValueError("QSA Verify requires ND layout")
    return desc["dtype"], tuple(map(int, desc["shape"]["dim"]))


def _edges(node):
    return [_tensor(inp["arg"]) for inp in node["inputs"]]


def fuse_qsa_decode(graph, tag):
    mode = os.getenv("QWEN4_FUSE_QSA_DECODE", "0")
    if mode not in ("0", "1"):
        raise ValueError("QWEN4_FUSE_QSA_DECODE must be 0 or 1")
    if tag != "verify_s4" or mode == "0":
        return 0

    nodes = graph["nodes"]
    lookup = {}
    uses = Counter(_tensor(out) for out in graph["outputs"])
    ir_uses = Counter()
    for pos, node in enumerate(nodes):
        uses.update(_edges(node))
        ops = node.get("ascend_ir", {}).get("ops", [])
        for op in ops:
            ir_uses.update(op.get("input", []))
        if len(ops) == 1:
            lookup[ops[0]["name"]] = (pos, node, ops[0])

    remove = set()
    fused_capacity = None
    for layer in range(3, 40, 4):
        prefix = f"layer_{layer:02d}"
        if any(
            prefix + suffix not in lookup
            for suffix in ("_write_index", "_write_kv", "_sparse_attn")
        ):
            raise ValueError(f"{prefix}: expected full 40-layer QSA Verify graph")
        ip, idx, i = lookup[prefix + "_write_index"]
        kp, kv, k = lookup[prefix + "_write_kv"]
        ap, attn, a = lookup[prefix + "_sparse_attn"]
        if not (
            ip < kp < ap
            and i["type"] == "QsaIndexTopkDecodeFusedLocalLM"
            and k["type"] == "QsaKvCacheAppendLocalLM"
            and a["type"] == "QsaSparseAttnDecodeLocalLM"
            and len(i["input"]) == 7
            and len(k["input"]) == 6
            and len(a["input"]) == 7
            and len(i["outputDesc"]) == 3
            and len(k["outputDesc"]) == 1
            and len(a["outputDesc"]) == 2
            and int(a["attr"]["emit_a8"]["i"]) == 1
            and int(k["attr"]["rows"]["i"]) == 4
        ):
            raise ValueError(f"{prefix}: incompatible QSA Verify operators")
        eps = float(i["attr"]["epsilon"]["f"])
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError(f"{prefix}: invalid normalization epsilon")

        indices, _, span = map(_tensor, idx["outputs"])
        (sync,) = map(_tensor, kv["outputs"])
        if (
            a["input"][5:] != [i["name"] + ":0", k["name"] + ":0"]
            or k["input"][5] != i["name"] + ":2"
            or _edges(attn)[5:] != [indices, sync]
            or _edges(kv)[5] != span
            or any(uses[name] != 1 for name in (indices, span, sync))
            or any(ir_uses[port] != 1 for port in (*a["input"][5:], k["input"][5]))
            or ir_uses[i["name"] + ":1"]
        ):
            raise ValueError(f"{prefix}: unexpected QSA intermediate consumer")
        for left, right in ((k["input"], a["input"]), (_edges(kv), _edges(attn))):
            if left[2:5] != [right[3], right[1], right[2]] or len(set(left[2:5])) != 3:
                raise ValueError(f"{prefix}: incorrect K8/V8 bank aliases")

        banks = [
            f"qsa_index_in_layer_{layer}",
            f"past_key_values_{layer}_1",
            f"past_key_values_{layer}_0",
            f"qsa_scale_in_layer_{layer}",
        ]
        if [_edges(idx)[5], *_edges(kv)[2:5]] != banks or [
            i["input"][5],
            *k["input"][2:5],
        ] != [name + ":0" for name in banks]:
            raise ValueError(f"{prefix}: incorrect layer state aliases")

        def combine(index, append, sparse):
            return index + append[:5] + [sparse[0], sparse[4]]

        inputs = combine(idx["inputs"], kv["inputs"], attn["inputs"])
        ports = combine(i["inputDesc"], k["inputDesc"], a["inputDesc"])
        edges = combine(i["input"], k["input"], a["input"])
        outputs = a["outputDesc"] + [i["outputDesc"][1]]
        fp = "DT_FLOAT16"
        port_specs = list(map(_spec, ports))
        _, key_shape = port_specs[10]
        capacity = key_shape[1] if len(key_shape) == 3 else 0
        if (
            capacity < _MIN_CAPACITY
            or capacity > _MAX_CAPACITY
            or capacity % _CAPACITY_ALIGN != 0
            or (fused_capacity is not None and capacity != fused_capacity)
            or port_specs
            != [
                (fp, (16, 128)),
                (fp, (4, 128)),
                (fp, (4, 128)),
                (fp, (1, 128)),
                (fp, (128,)),
                (fp, (capacity // 4, 128)),
                ("DT_INT32", (2,)),
                (fp, (8, 256)),
                (fp, (8, 256)),
                ("DT_INT8", (1, 2, capacity, 256)),
                ("DT_INT8", (2, capacity, 256)),
                ("DT_FLOAT", (4, capacity)),
                (fp, (4, 16, 256)),
                (fp, (4, 4096)),
            ]
            or list(map(_spec, outputs))
            != [("DT_INT8", (4, 4096)), ("DT_FLOAT", (4,)), (fp, (5, 4, 128))]
        ):
            raise ValueError(
                f"{prefix}: requires K8/V8 capacity in [{_MIN_CAPACITY}..{_MAX_CAPACITY}]%{_CAPACITY_ALIGN}, "
                "S4 and A8 projection"
            )
        fused_capacity = capacity
        attn["inputs"] = inputs
        attn["outputs"].append(idx["outputs"][1])
        a.update(
            type="QsaDecodeFusedLocalLM",
            input=edges,
            inputDesc=ports,
            outputDesc=outputs,
            attr=i["attr"],
        )
        attn["ascend_ir"]["mapping"] = {
            "inputs": dict(zip(_edges(attn), edges, strict=True)),
            "outputs": {
                _tensor(out): f"{a['name']}:{j}"
                for j, out in enumerate(attn["outputs"])
            },
        }
        remove.update((ip, kp))
        for name in (indices, span, sync):
            graph["tensor_values"].pop(name, None)
    graph["nodes"] = [node for pos, node in enumerate(nodes) if pos not in remove]
    print(
        f"[QSA_DECODE] verify_s4 QsaDecodeFusedLocalLM layers=10 capacity={fused_capacity}",
        flush=True,
    )
    return 10
