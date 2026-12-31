# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Expose X90 compiled Qwen4 weights as shared Data inputs, without repacking files."""

import argparse
from bisect import bisect_right
from copy import deepcopy
import hashlib
import json
import struct
from pathlib import Path

from compiler.type10.bank_offsets import fields, require
from compiler.type10.link_type10 import varint
from graph.epair_link import _pack_image, _pack_mobile, _read, _relocate_kernel


def task_args(payload, translate):
    data = bytearray(payload)
    rows = []
    for f, wire, at, size, _ in fields(data, 0, len(data)):
        if (f, wire) != (10, 2):
            continue
        for tag, kind, p, n, _ in fields(data, at, at + size):
            if (tag, kind) == (20, 2) and n:
                row = []

                def update(x):
                    y = translate(len(rows), len(row), x)
                    row.append(y)
                    return y

                _relocate_kernel(data, p, p + n, update)
                rows.append(row)
    return data, rows


def compact_kv(m, args):
    # All KV arguments are exact base pointers. Only task-address labels are
    # compacted. The public port shapes, runtime buffers and KV strides stay intact.
    memory = m.attr["memory_size"].i
    if memory < 3 << 30:
        return {}, memory
    step = 134217728 + 512
    nodes = [o for o in m.graph[0].op if o.type == "Data"]
    kv = sorted(o.output_i[0] for o in nodes if o.output_desc[0].size == step - 480)
    require(
        len(kv) >= 20 and all(y - x == step for x, y in zip(kv, kv[1:])), "KV layout"
    )
    base = m.attr["task_gen_base_addr"].i
    first = kv[0]
    end = kv[-1] + step
    stride = (24 << 20) + 512
    shift = len(kv) * (step - stride)
    labels = {x: first + i * stride for i, x in enumerate(kv)}
    for o in nodes:
        x = o.output_i[0]
        if x >= end:
            labels[x] = x - shift
    for row in args:
        for x in row:
            if first <= x - base < memory:
                require(x - base in labels, "non-base KV address")
    for g in m.graph:
        for op in g.op:
            if op.type == "Data":
                op.output_i[0] = labels.get(op.output_i[0], op.output_i[0])
            else:
                for j, x in enumerate(op.input_i):
                    op.input_i[j] = labels.get(x, x)
    return labels, memory - shift


def encode_tasks(data, memory, base, extra, labels):
    # Preserve every other field, including control tasks on the GE side.
    out = bytearray()
    pos = 0
    for tag, kind, p, size, value in fields(data, 0, len(data)):
        end = p + size
        if tag in (11, 14, 17):
            require(kind == 0, "unexpected task metadata")
            out += varint(tag << 3) + varint({11: memory, 14: 1024, 17: base}[tag])
        elif tag == 15:
            port = type(extra[0]).FromString(bytes(data[p:end]))
            if port.type == "Data" and port.output_i[0] in labels:
                port.output_i[0] = labels[port.output_i[0]]
                if port.output_desc[0].size == 134217760:
                    port.output_desc[0].size = (24 << 20) + 32
                raw = port.SerializeToString(deterministic=True)
                out += b"\x7a" + varint(len(raw)) + raw
            elif port.type == "NetOutput":
                for node in extra:
                    raw = node.SerializeToString(deterministic=True)
                    out += b"\x7a" + varint(len(raw)) + raw
                port.id += len(extra)
                raw = port.SerializeToString(deterministic=True)
                out += b"\x7a" + varint(len(raw)) + raw
            else:
                out += data[pos:end]
        else:
            out += data[pos:end]
        pos = end
    return bytes(out)


def port(template, name, index, offset, length):
    require(0 < length < 2**31 and length % 512 == 0, f"invalid input size {length}")
    op = deepcopy(template)
    op.name = name
    op.id = index + 1
    op.attr["index"].i = index
    op.output_i[:] = [offset]
    del op.dst_name[:]
    del op.dst_index[:]
    for d, padding in ((op.input_desc[0], 0), (op.output_desc[0], 32)):
        dims = [1, 1, length // 512, 512]
        d.Clear()
        d.dtype = 4  # GE DT_UINT8
        d.shape.dim.extend(dims)
        d.layout = "ND"
        d.size = length + padding
        d.real_dim_cnt = 4
        d.device_type = "NPU"
        d.attr["origin_shape"].list.i.extend(dims)
        d.attr["origin_shape"].list.val_type = 2
        d.attr["origin_shape_initialized"].b = True
        d.attr["origin_format_is_set"].b = True
        d.attr["origin_format"].s = b"ND"
        d.attr["origin_data_type"].s = b"DT_UINT8"
        d.attr["format_for_int"].i = d.attr["origin_format_for_int"].i = 2
        if padding:
            d.attr["_is_zero_copy_block"].b = True
    return op


def select_tasks(payload, first, last):
    out = bytearray()
    pos = index = 0
    for tag, kind, p, n, _ in fields(payload, 0, len(payload)):
        stop = p + n
        if tag != 10:
            out += payload[pos:stop]
        elif any(
            f == 20 and k == 2 and size
            for f, k, at, size, v in fields(payload, p, stop)
        ):
            if first <= index < last:
                out += payload[pos:stop]
            index += 1
        pos = stop
    return bytes(out)


def convert(raw, shared_cuts, part=None):
    m, wrap, controls, prefix, sections, native, count = _read(raw)
    outer, inner = m.graph
    require(
        not controls and wrap.name.startswith("SubGraph_"), "expected external weights"
    )
    start = m.attr["task_gen_weight_addr"].i
    base = m.attr["task_gen_base_addr"].i
    memory = m.attr["memory_size"].i
    require(base + memory == start, "non-contiguous memory layout")
    total = wrap.attr["graphop_weight_size"].i
    shared = wrap.attr["graphop_special_share_weight_size"].i
    require(shared in (0, shared_cuts[-1]) and total > shared, "unexpected weight bank")
    private = total - shared
    cuts = [0, private] + ([private + i for i in shared_cuts[1:]] if shared else [])
    constants = {o.output_i[0]: o for o in inner.op if o.type == "FileConstant"}
    kernels = [
        o for o in inner.op if "_kernelname" in o.attr and o.attr["_kernelname"].s
    ]
    require(len(kernels) == count and constants, "unexpected kernel plan")
    _, original = task_args(native, lambda i, j, x: x)
    require(len(original) == count, "unexpected task count")
    locations = {}
    used = set()
    for op, args in zip(kernels, original):
        require(len(args) >= len(op.input_i), op.name)
        for ref, ptr in zip(op.input_i, args):
            if ref not in constants:
                continue
            at = ptr - start
            ix = bisect_right(cuts, at) - 1
            size = constants[ref].attr["length"].i
            require(
                0 <= at < total and 0 < size <= cuts[ix + 1] - at,
                f"cross-bank read: {op.name}",
            )
            require(locations.setdefault(ref, at) == at, "ambiguous constant")
            used.add(ix)
    require(locations.keys() == constants.keys(), "unmapped constants")
    link = {}
    if part is not None:
        split = next(i for i, o in enumerate(kernels) if o.name.startswith("layer_20_"))
        first, last = (0, split) if part == 0 else (split, count)
        earlier = {o.name: i for i, o in enumerate(kernels[:split])}
        for i in range(split, count):
            op = kernels[i]
            for j, src in enumerate(op.input):
                k, _, slot = src.partition(":")
                if k not in earlier:
                    continue
                out = kernels[earlier[k]]
                addr = out.output_i[int(slot)]
                require(0 <= addr < wrap.attr["memory_size"].i, "bad interface")
                origins = [(earlier[k], len(out.input_i) + int(slot)), (i, j)]
                for task, arg in origins:
                    require(
                        original[task][arg] == base + addr, "unexpected bridge argument"
                    )
                    link[task, arg] = addr
        require(link, "no stage interface")
        # A value crossing the cut may also have earlier readers (notably
        # model_calc_live). Redirect every edge, including those in stage 0.
        for i in range(split):
            for j, src in enumerate(kernels[i].input):
                name, _, slot = src.partition(":")
                if name not in earlier:
                    continue
                origin = earlier[name]
                key = (origin, len(kernels[origin].input_i) + int(slot))
                if key in link:
                    require(
                        original[i][j] == base + link[key],
                        "unexpected local bridge consumer",
                    )
                    link[i, j] = link[key]
        active = {op.name for op in kernels[first:last]}
        physical_refs = {
            x - start
            for row in original[first:last]
            for x in row
            if start <= x < start + total
        }
        used = {bisect_right(cuts, x) - 1 for x in physical_refs}
    ports = {}
    labels, cursor = compact_kv(m, original)
    owners = cuts
    slices = {}
    compact = memory > (3 << 30)
    if compact:
        # Use an input view at each large jump. Task labels cover only
        # the argument starts, while the NNRT ports describe full storage.
        points = sorted(set(locations.values()))
        gaps = sorted(
            (
                (b - a, b)
                for a, b in zip(points, points[1:])
                if not any(a < c <= b for c in owners)
            ),
            reverse=True,
        )
        breaks = {b for _, b in gaps[:119]}
        for bank in sorted(used):
            lo, hi = owners[bank : bank + 2]
            starts = sorted({v for v in locations.values() if lo <= v < hi})
            group = lo
            for a, b in zip(starts, starts[1:]):
                if b in breaks:
                    slices[group] = (b, a + 512 - group, lo, hi)
                    group = b
            slices[group] = (hi, starts[-1] + 512 - group, lo, hi)
        cuts = sorted(set(owners).union(slices))
        used = {cuts.index(a) for a in slices}
        if part is not None:
            used = {bisect_right(cuts, x) - 1 for x in physical_refs}
    for i in sorted(used):
        size = cuts[i + 1] - cuts[i]
        name = "q4w_b" + str(cuts[i] - private) if i else "q4w_p" + wrap.name[9:]
        span = size
        if compact:
            end, span, lo, hi = slices[cuts[i]]
            require(end == cuts[i + 1] and span <= size, "invalid logical span")
            if lo != cuts[i] or hi != end:
                name = f"q4w_s{lo - private}_{hi - lo}_{cuts[i] - lo}"
        data = port(outer.op[1], name, len(wrap.input), cursor, size)
        ports[i] = data
        cursor += (span + 32 + 511) // 512 * 512
        for seq in (outer.input, inner.input, wrap.input):
            seq.append(name + ":0")
        wrap.input_desc.add().CopyFrom(data.output_desc[0])
        wrap.attr["_src_out_peer_index_for_ge_txt_load"].list.i.append(0)
        wrap.attr["_input_name_key"].list.s.append(
            f"__input{len(wrap.input) - 1}".encode()
        )
        wrap.attr["_input_name_value"].list.i.append(len(wrap.input) - 1)
    bridge = []
    if part is not None:
        name = "q4_link_" + str(part)
        extent = wrap.attr["memory_size"].i
        d = port(outer.op[1], name, len(wrap.input), cursor, extent)
        bridge.append(d)
        for seq in (outer.input, inner.input, wrap.input):
            seq.append(name + ":0")
        wrap.input_desc.add().CopyFrom(d.output_desc[0])
        wrap.attr["_src_out_peer_index_for_ge_txt_load"].list.i.append(0)
        wrap.attr["_input_name_key"].list.s.append(
            f"__input{len(wrap.input) - 1}".encode()
        )
        wrap.attr["_input_name_value"].list.i.append(len(wrap.input) - 1)
        bridge_base = cursor
        cursor += extent + 512
    require(len(wrap.input) <= 200, "NNRT input limit")
    hits = []

    def relocate(i, j, x):
        if part is not None:
            if not first <= i < last:
                return x
            if (i, j) in link:
                return base + bridge_base + link[i, j]
        if x - base in labels:
            return base + labels[x - base]
        if not start <= x < start + total:
            return x
        at = x - start
        ix = bisect_right(cuts, at) - 1
        target = ports[ix].output_i[0] + at - cuts[ix]
        hits.append((i, j, x, target))
        return base + target

    physical, args = task_args(native, relocate)
    require(
        part is not None or len(hits) >= len(constants), "incomplete weight relocation"
    )

    def mirror(i, j, x):
        expect = original[i][j]
        if x != expect:
            require(
                x in locations and start + locations[x] == expect,
                "GE/native task mismatch",
            )
        return args[i][j]

    logical, rows = task_args(m.attr["tasks"].bt, mirror)
    require(args == rows, "task mirror differs")
    if part is not None:
        physical = select_tasks(physical, first, last)
        logical = select_tasks(logical, first, last)
        args = args[first:last]
        count = last - first
        for idx in reversed(range(len(inner.op))):
            node = inner.op[idx]
            if (
                node.type not in ("NetOutput", "Data", "FileConstant")
                and node.name not in active
            ):
                del inner.op[idx]
    for op in inner.op:
        for j, ref in enumerate(op.input_i):
            if ref not in locations:
                continue
            at = locations[ref]
            ix = bisect_right(cuts, at) - 1
            data = ports[ix]
            op.input_i[j] = data.output_i[0] + at - cuts[ix]
            op.input[j] = data.name + ":0"
            if j < len(op.src_name):
                op.src_name[j] = data.name
            data.dst_name.append(op.name)
            data.dst_index.append(j)
    new = list(ports.values()) + bridge
    for i in reversed(range(len(inner.op))):
        if inner.op[i].type == "FileConstant":
            del inner.op[i]
    outer.op[-1].id += len(new)
    for data in new:
        outer.op.insert(len(outer.op) - 1, data)
        alt = deepcopy(data)
        alt.id = max(o.id for o in inner.op) + 1
        inner.op.insert(len(inner.input) - len(new), alt)
    require(cursor < 2**32, "task address exceeds 32 bits")
    new_base = base + cursor
    new = deepcopy(new)
    if compact:
        for node, start_offset in zip(new, [cuts[i] for i in sorted(used)]):
            node.output_desc[0].size = slices[start_offset][1] + 32
    physical = encode_tasks(physical, cursor, new_base, new, labels)
    m.attr["tasks"].bt = encode_tasks(logical, cursor, new_base, new, labels)
    m.attr["weight_size"].i = wrap.attr["graphop_weight_size"].i = 1024
    m.attr["task_gen_weight_addr"].i = new_base
    m.attr["memory_size"].i = cursor
    m.attr["zero_copy_memory_size"].i += cursor - memory
    wrap.attr["input_output_size"].i += cursor - memory
    for key in (
        "graphop_special_share_weight_offset",
        "graphop_special_share_weight_size",
    ):
        if key in wrap.attr:
            del wrap.attr[key]
    if "special_share_weight_file_name" in outer.attr:
        del outer.attr["special_share_weight_file_name"]
    mobile = _pack_mobile(prefix, sections, physical)
    wrap.attr["graphop_task_size"].i = len(mobile)
    image = _pack_image(raw, m, mobile)
    # GE mobile requires a non-empty control partition even in a pure Data graph.
    header = bytearray(image[:296])
    at = len(image) - len(mobile)
    struct.pack_into("<I", header, 76, len(image) - 256 + 1024)
    struct.pack_into("<I", header, 280, 1024)
    struct.pack_into("<I", header, 288, at - 296 + 1024)
    image = bytes(header) + image[296:at] + bytes(1024) + mobile
    check, wrapper, stub, _, after, task, tasks = _read(image)
    require(tasks == count and dict(after)[2] == dict(sections)[2], "kernel change")
    require(
        stub == bytes(1024)
        and wrapper.attr["graphop_weight_size"].i == 1024
        and not any(o.type == "FileConstant" for g in check.graph for o in g.op),
        "external weight remains",
    )
    require(task_args(task, lambda i, j, x: x)[1] == args, "changed task pointers")
    require(
        len(wrapper.input) <= 200 and cursor < 2**32, "runtime port or address limit"
    )
    # Verify the physical argument stream independently from the GE descriptors.
    if part is not None:
        for (i, j), at in link.items():
            if first <= i < last:
                require(
                    args[i - first][j] == base + bridge_base + at,
                    "unbound stage interface",
                )
    return image, dict(
        kernels=count,
        references=len(hits),
        inputs={o.name: o.input_desc[0].size for o in new},
        kernel_sha256=hashlib.sha256(dict(after)[2]).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    opts = parser.parse_args()
    # The split and delta ABI are specific to the dual-delta X90 export.
    layout = json.loads((opts.source / "segment_map.json").read_bytes())
    require(
        layout.get("num_layers") == 40 and layout.get("dual_delta") is True,
        "expected 40 layers and two delta inputs",
    )
    segments = layout["segments"]
    require([s["seg_id"] for s in segments] == list(range(10)), "invalid segment order")
    require(
        all(s["source"] == "weight_0.weight" for s in segments[:8]),
        "unsupported shared bank",
    )
    require(
        [(s["source"], s["file_offset"]) for s in segments[8:]]
        == [("mega_delta_hi.bin", 0), ("mega_delta_lo.bin", 0)],
        "unsupported delta layout",
    )
    graphs = {p.stem for p in opts.source.glob("*.omc")}
    require(
        {"prefill", "mega_verify_s4", "draft_prefill", "draft_s3"} <= graphs,
        "missing primary graph",
    )
    require(
        graphs
        <= {
            "prefill",
            "prefill_s128",
            "mega_verify_s4",
            "verify_s4",
            "draft_prefill",
            "draft_s3",
            "vision",
            "mtp_draft",
        },
        "unsupported OMC in source",
    )
    mega = _read((opts.source / "mega_verify_s4.omc").read_bytes())
    model, wrapper, _, _, _, tasks, _ = mega
    port_sizes = {
        op.name: op.input_desc[0].size for op in model.graph[0].op if op.type == "Data"
    }
    require(
        [port_sizes.get("w8"), port_sizes.get("w9")]
        == [s["size"] for s in segments[8:]],
        "delta port mismatch",
    )
    root = (
        model.attr["task_gen_weight_addr"].i
        + wrapper.attr["graphop_special_share_weight_offset"].i
    )
    require(
        task_args(tasks, lambda i, j, x: x)[1][0][:8]
        == [root + s["file_offset"] for s in segments[:8]],
        "Mega Verify offsets differ from segment map",
    )
    main_segments = [s for s in layout["segments"] if s["source"] == "weight_0.weight"]
    last = main_segments[-1]
    cuts = [0] + [s["file_offset"] for s in main_segments[1:]]
    cuts += [last["file_offset"] + last["size"], layout["shared_bank_bytes"]]
    require(cuts == sorted(set(cuts)), "invalid shared boundaries")
    opts.dest.mkdir()
    report = {}
    for path in sorted(opts.source.glob("*.omc")):
        raw = path.read_bytes()
        split = path.stem in {"prefill", "prefill_s128", "verify_s4"}
        for part in [0, 1] if split else [None]:
            image, audit = convert(raw, cuts, part)
            name = path.name + (".tail" if part else "")
            (opts.dest / name).write_bytes(image)
            audit.update(
                source=hashlib.sha256(raw).hexdigest(),
                result=hashlib.sha256(image).hexdigest(),
            )
            print(name, audit["references"], len(audit["inputs"]))
            report[name] = audit
    (opts.dest / "weight_inputs.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
