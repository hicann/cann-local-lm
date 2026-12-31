# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Link a Kirin X90 EPair OMC against one shared, cross-gear weight bank."""

import hashlib
import struct
from bisect import bisect_right
from collections import Counter
from itertools import pairwise

from compiler.inspect_omc import load
from compiler.type10.bank_offsets import fields, require, tlv
from compiler.type10.link_type10 import varint
from compiler.type10.type10_wrapper import partition

_FLOW_MARKER = 7740398491872002048
_LOW_WORD = (1 << 32) - 1


def _sections(data, pos=0):
    while pos < len(data):
        kind, _, start, pos = tlv(data, pos, len(data))
        yield kind, data[start:pos]


def _one(data, tag, kind, default=None):
    matches = [
        (w, start, size, v)
        for f, w, start, size, v in fields(data, 0, len(data))
        if f == tag
    ]
    if not matches:
        return default
    ((wire, start, size, value),) = matches
    require(wire == kind, f"Unexpected wire type for field {tag}")
    return value if wire == 0 else data[start : start + size]


def _symbols(store):
    symbols = set()
    total = 0
    binary = None
    for kind, raw in _sections(store):
        if kind == 2:
            require(binary is None, "Duplicate binary store")
            binary = len(raw)
            continue
        require(
            kind == 1 and len(raw) >= 18 and raw[-1] == 0 and b"\0" not in raw[16:-1],
            "Invalid kernel descriptor",
        )
        mode, magic, size, offset = struct.unpack_from("<IIII", raw)
        name = raw[16:-1]
        require(
            mode == offset == 0
            and magic == 1129660997
            and size
            and size % 256 == 0
            and name not in symbols,
            "Unsupported or duplicate kernel",
        )
        symbols.add(name)
        total += size
    require(symbols and total == binary, "Invalid kernel store length")
    return symbols


def _verify_ai_core(model, tasks, store):
    public, inner = model.graph
    symbols = _symbols(store)
    expected, actual = Counter(), Counter()
    for graph in (public, inner):
        for op in graph.op:
            attr = op.attr.get("_ge_attr_op_kernel_lib_name")
            engine = attr.s if attr else b""
            if op.type in ("Data", "Const", "FileConstant"):
                require(
                    engine == b"DNN_VM_GE_LOCAL_OP_STORE",
                    f"Unexpected storage engine on {op.name}",
                )
            elif op.type in ("Send", "Recv", "NetOutput"):
                require(
                    engine == b"DNN_VM_RTS_OP_STORE",
                    f"Unexpected control engine on {op.name}",
                )
            elif graph is public and op.type == "GraphOp":
                require(not engine, "Unexpected GraphOp engine")
            else:
                require(
                    graph is inner and engine == b"AIcoreEngine",
                    f"Non-AI Core node {op.name}: {engine!r}",
                )
                if "_no_task" in op.attr and op.attr["_no_task"].b:
                    continue
                name = op.attr["_kernelname"].s if "_kernelname" in op.attr else b""
                require(name in symbols, f"Missing AI Core kernel for {op.name}")
                expected[name] += 1
    for tag, kind, pos, size, _ in fields(tasks, 0, len(tasks)):
        if tag != 10:
            continue
        task = tasks[pos : pos + size]
        kernel = _one(task, 20, 2, b"")
        context = _one(kernel, 1, 2, b"")
        require(
            kind == 2
            and _one(task, 2, 0, 0) == 0
            and _one(context, 1, 0) == 6
            and _one(kernel, 11, 0, 0) > 0,
            "Unexpected mobile task type or block dimension",
        )
        actual[_one(kernel, 10, 2)] += 1
    require(
        expected and actual == expected, "AI Core tasks do not match compiled operators"
    )
    return sum(actual.values())


def _read(raw):
    model, parts = load(raw)
    require(
        raw[82] == 4
        and struct.unpack_from("<I", raw, 4)[0] == 256
        and [p[0] for p in parts] == [0, 1, 2],
        "Expected an X90 type 4 graph",
    )
    end = 0
    for kind, offset, size in parts:
        require(end == offset and (size or kind == 1), "Invalid OMC partition")
        end += size
    require(end + 296 == len(raw), "OMC partition extent mismatch")
    (wrapper,) = (op for op in model.graph[0].op if op.type == "GraphOp")
    mobile = partition(raw, parts, 2)
    require(
        len(mobile) >= 40
        and struct.unpack_from("<I", mobile)[0] == 0xABCDABCD
        and struct.unpack_from("<I", mobile, 8)[0] == len(mobile),
        "Invalid mobile header",
    )
    sections = list(_sections(mobile, 32))
    (native,) = (payload for kind, payload in sections if kind == 1)
    (store,) = (payload for kind, payload in sections if kind == 2)
    count = _verify_ai_core(model, native, store)
    return (
        model,
        wrapper,
        partition(raw, parts, 1),
        mobile[:32],
        sections,
        native,
        count,
    )


def _spans(graph, layout, variable, shared):
    spans = {}
    used = set()
    for op in graph.op:
        if op.type != "FileConstant":
            continue
        digest = op.attr["_value_sha256"].s.decode("ascii")
        target = layout[digest]
        size, offset = op.attr["length"].i, op.attr["offset"].i
        require(
            (size, offset) == (target["size"], target["offset"])
            and size > 0
            and 0 <= offset <= shared - size
            and offset % 512 == 0,
            f"Invalid weight extent: {op.name}",
        )
        (start,) = op.output_i
        require(
            start >= variable and start not in spans,
            f"Invalid constant address: {op.name}",
        )
        spans[start] = (size, offset)
        used.add(digest)
    require(
        used and used == layout.keys(),
        "OMC does not consume its gear's entire parameter set",
    )
    starts = sorted(spans)
    for left, right in pairwise(starts):
        require(left + spans[left][0] <= right, "Overlapping source constants")
    return starts, spans


def _relocate_kernel(data, start, end, remap):
    entries = list(fields(data, start, end))
    ((args, size),) = [(p, n) for f, w, p, n, _ in entries if (f, w) == (13, 2)]
    require(
        size
        and size % 8 == 0
        and [v for f, w, _, _, v in entries if (f, w) == (12, 0)] == [size],
        "Invalid kernel arguments",
    )
    offsets = set()
    for pos in range(args, args + size, 8):
        (word,) = struct.unpack_from("<Q", data, pos)
        if word & ~_LOW_WORD == _FLOW_MARKER:
            offsets.add(word & _LOW_WORD)
        else:
            struct.pack_into("<Q", data, pos, remap(word))
    flows = [(p, n) for f, w, p, n, _ in entries if (f, w) == (15, 2) and n]
    require(len(flows) == int(bool(offsets)), "Flowtable markers differ")
    if not flows:
        return
    ((base, length),) = flows
    require(min(offsets) == 0 and max(offsets) < length, "Invalid flowtable range")
    starts = sorted(offsets) + [length]
    for begin, stop in pairwise(starts):
        require(begin % 8 == stop % 8 == 0, "Unaligned flowtable")
        (floor,) = struct.unpack_from("<Q", data, base + begin)
        require(
            floor >= 16 and floor % 8 == 0 and begin + floor < stop,
            "Invalid typed flowtable",
        )
        pos, port = begin + 8, 0
        while pos < begin + floor:
            (count,) = struct.unpack_from("<Q", data, base + pos)
            require(
                count >> 32 == port and count & _LOW_WORD <= 8,
                "Flowtable shape differs",
            )
            pos += (1 + (count & _LOW_WORD)) * 8
            port += 1
        require(
            pos == begin + floor and port == (stop - pos) // 8,
            "Flowtable pointer count differs",
        )
        for at in range(base + pos, base + stop, 8):
            (word,) = struct.unpack_from("<Q", data, at)
            struct.pack_into("<Q", data, at, remap(word))


def _relocate(payload, spans, variable, base, total):
    starts, targets = spans
    hits = Counter()

    def remap(address):
        if address < variable or address & ~_LOW_WORD == _FLOW_MARKER:
            return address
        index = bisect_right(starts, address) - 1
        require(index >= 0, "Variable address before first weight")
        start = starts[index]
        size, offset = targets[start]
        require(address < start + size, f"Unowned variable address {address:#x}")
        hits[offset] += 1
        return base + offset + (address - start)

    data = bytearray(payload)
    rows = list(fields(data, 0, len(data)))
    for tag, kind, at, size, _ in rows:
        if (tag, kind) != (10, 2):
            continue
        for field, wire, pos, length, _ in fields(data, at, at + size):
            if (field, wire) == (20, 2) and length:
                _relocate_kernel(data, pos, pos + length, remap)
    require(
        hits.keys() == {offset for _, offset in targets.values()},
        "Incomplete task weight coverage",
    )
    ((end, old),) = [(p, v) for f, w, p, _, v in rows if (f, w) == (14, 0)]
    begin = end - len(varint(old))
    require(data[begin:end] == varint(old), "Invalid task weight extent")
    data[begin:end] = varint(total)
    return bytes(data), hits


def _pack_mobile(prefix, sections, native):
    mobile = bytearray(prefix)
    for kind, payload in sections:
        data = native if kind == 1 else payload
        mobile.extend(struct.pack("<II", kind, len(data) + 8))
        mobile.extend(data)
    struct.pack_into("<I", mobile, 8, len(mobile))
    return mobile


def _pack_image(raw, model, mobile):
    definition = model.SerializeToString(deterministic=True)
    header = bytearray(raw[:296])
    struct.pack_into("<I", header, 76, 40 + len(definition) + len(mobile))
    for i, (offset, size) in enumerate(
        ((0, len(definition)), (len(definition), 0), (len(definition), len(mobile)))
    ):
        struct.pack_into("<III", header, 260 + i * 12, i, offset, size)
    return bytes(header) + definition + mobile


def link_omc(source, root, name, layout, shared, extra=None):
    """Bind one layout subset. The shared bank size is computed once across all gears."""
    require(shared > 0 and shared % 512 == 0, "Invalid shared bank size")
    raw = source.read_bytes()
    model, wrapper, controls, prefix, sections, native, count = _read(raw)
    require(
        wrapper.name.startswith("SubGraph_") and wrapper.name.isidentifier(),
        "Invalid subgraph name",
    )
    require(
        wrapper.attr["graphop_weight_size"].i == len(controls) > 0,
        "Control extent mismatch",
    )
    private = (len(controls) + 4095) // 4096 * 4096
    control_size = private
    extra_size = 0 if extra is None else extra.stat().st_size
    require(extra_size % 4096 == 0, "Unaligned private bank")
    private += extra_size
    total = private + shared
    weight = model.attr["task_gen_weight_addr"].i
    variable = model.attr["task_gen_variable_addr"].i
    require(0 < weight < weight + total < variable, "Invalid mobile address space")
    # AIR numbers new constants after the immutable shared bank. The NNRT
    # file format puts those constants before it, after the graph controls.
    starts, targets = _spans(model.graph[1], layout, variable, shared + extra_size)
    for start, (size, offset) in targets.items():
        if offset >= shared:
            targets[start] = (size, offset - shared - extra_size)
        else:
            require(offset + size <= shared, "Constant straddles banks")
    spans = starts, targets
    require(_one(native, 17, 0) == weight, "Mobile task base mismatch")
    base = weight + private
    native, hits = _relocate(native, spans, variable, base, total)
    mirror, other = _relocate(model.attr["tasks"].bt, spans, variable, base, total)
    require(hits == other, "Physical and mirror weight references differ")
    model.attr["tasks"].bt = mirror
    model.attr["weight_size"].i = total
    mobile = _pack_mobile(prefix, sections, native)
    wrapper.attr["graphop_task_size"].i = len(mobile)
    wrapper.attr["graphop_weight_size"].i = total
    model.graph[0].attr["special_share_weight_file_name"].s = b"weight_0"
    wrapper.attr["graphop_special_share_weight_offset"].i = private
    wrapper.attr["graphop_special_share_weight_size"].i = shared
    image = _pack_image(raw, model, mobile)
    # GE names the subgraph after its controls. Two draft graphs can have
    # identical controls but different private tensors. Give each a unique key.
    key = "SubGraph_" + hashlib.sha256(image + name.encode()).hexdigest()
    require(len(key) == len(wrapper.name), "Unexpected subgraph key width")
    image = image.replace(wrapper.name.encode(), key.encode())
    check, bound, _, _, linked, _, tasks = _read(image)
    require(bound.name == key, "Unexpected private bank key")
    require(
        check.graph[0].attr["special_share_weight_file_name"].s == b"weight_0",
        "Shared weight name missing",
    )
    require(
        tasks == count and dict(linked)[2] == dict(sections)[2],
        "Execution plan changed",
    )
    with (root / "weight" / (key + ".weight")).open("xb") as stream:
        stream.write(controls)
        stream.write(bytes(control_size - len(controls)))
        if extra_size:
            with extra.open("rb") as src:
                while chunk := src.read(8 << 20):
                    stream.write(chunk)
        require(stream.tell() == private, "Private bank size changed")
    (root / name).write_bytes(image)
    return count, sum(hits.values())
