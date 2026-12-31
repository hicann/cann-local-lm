# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Locate exact FileConstant bytes in the canonical shared or private weights."""

from bisect import bisect_right
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
import struct

from compiler.inspect_omc import load
from compiler.type10.bank_offsets import fields, kernel_slots, tlv
from compiler.type10.type10_wrapper import partition
from compiler.type10.weight_spans import identity, mapped, positions, verify_extents


def compact_hash(digest):
    return "".join(format(byte, "x") for byte in digest)


def constants_for(model):
    return [node for node in model.graph[1].op if node.type == "FileConstant"]


def variable_bindings(image, parts, variables, variable_base, feature_base):
    payload = partition(image, parts, 2)
    kind, _, start, end = tlv(payload, 32, len(payload))
    assert kind == 1
    ordered = sorted(variables)

    def resolve(address):
        k = bisect_right(ordered, address) - 1
        if k < 0:
            return None
        origin = ordered[k]
        result = []
        for name, size in variables[origin]:
            if address - origin < size:
                result.append((name, address - origin))
        return result

    hits = {}
    counts = Counter()
    for field, wire, at, size, _ in fields(payload, start, end):
        if (field, wire) != (10, 2):
            continue
        for field, wire, pos, length, _ in fields(payload, at, at + size):
            if (field, wire) != (20, 2):
                continue
            for field, slot, typed in kernel_slots(payload, pos, pos + length):
                address = struct.unpack_from("<Q", payload, slot)[0]
                if not typed or address < variable_base:
                    continue
                if field == 13 and address >> 32 == 0x6B6B6B6B:
                    counts["runtime_argument_markers"] += 1
                    continue
                choices = resolve(address)
                if not choices and field == 15:
                    choices = resolve(address - feature_base)
                if not choices:
                    raise ValueError(f"Unresolved typed variable address {address:#x}")
                if address in hits:
                    assert hits[address] == choices
                hits[address] = choices
                counts[address] += 1
    return hits, counts


def plan(path, compiled_combined, private, shared):
    model, parts = load(path)
    image = path.read_bytes()
    gear = next(node for node in model.graph[0].op if node.type == "GraphOp")
    verify_extents(
        gear,
        private.stat().st_size if private is not None else 0,
        shared.stat().st_size if shared is not None else 0,
    )
    nodes = constants_for(model)
    with ExitStack() as stack:
        combined = mapped(compiled_combined, stack)
        pbank = mapped(private, stack)
        sbank = mapped(shared, stack)
        blobs, nodes_by_name = {}, {}
        variable_records = defaultdict(list)
        variable_base = model.attr["task_gen_variable_addr"].i
        for n in nodes:
            size, offset = (n.attr[name].i for name in ("length", "offset"))
            assert 0 <= offset < offset + size <= len(combined), n.name
            digest = identity(combined, offset, size)
            label = n.attr["_value_sha256"].s.decode()
            assert label in {digest.hex(), compact_hash(digest)}, n.name
            key = digest, size
            if key not in blobs:
                blobs[key] = memoryview(combined)[offset : offset + size]
            nodes_by_name[n.name] = key
            if len(n.output_i) == 1 and n.output_i[0] >= variable_base:
                variable_records[n.output_i[0]].append((n.name, size))
        p_spans = positions(pbank, blobs)
        s_spans = positions(
            sbank, {key: blob for key, blob in blobs.items() if key not in p_spans}
        )
        for view in blobs.values():
            view.release()
        by_key = {key: ("private", off) for key, off in p_spans.items()}
        by_key.update({key: ("shared", off) for key, off in s_spans.items()})
    const = {}
    absent = []
    for name, key in nodes_by_name.items():
        if key in by_key:
            bank, offset = by_key[key]
            const[name] = {
                "bank": bank,
                "offset": offset,
                "bytes": key[1],
                "sha256": key[0].hex(),
            }
        else:
            absent.append(name)

    hits, counts = variable_bindings(
        image,
        parts,
        variable_records,
        variable_base,
        model.attr["task_gen_base_addr"].i,
    )
    fixes = {}
    for address, records in hits.items():
        names = [name for name, _ in records]
        assert len({nodes_by_name[name] for name in names}) == 1, (address, names)
        first, inner = records[0]
        d = const[first]
        fixes[str(address)] = {
            "name": first,
            "inner": inner,
            "in_task": counts[address],
            **d,
        }
    return {
        "input_omc_sha256": hashlib.sha256(image).hexdigest(),
        "constants": const,
        "missing_constants": absent,
        "variable_resolutions": fixes,
        "runtime_argument_markers": counts["runtime_argument_markers"],
    }
