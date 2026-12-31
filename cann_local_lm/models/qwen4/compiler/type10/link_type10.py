# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Relocate KirinX90 leaf pointers into an audited weight bank."""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct

from compiler.type10.bank_offsets import fields, kernel_slots, tlv


@dataclass(frozen=True)
class Segment:
    source: Path | None
    offset: int
    size: int


def varint(value):
    message = bytearray()
    while value >= 128:
        message.append(value & 127 | 128)
        value >>= 7
    message.append(value)
    return bytes(message)


def variable_spans(inner, variable):
    sizes = {}
    for node in inner.op:
        if (
            node.type == "FileConstant"
            and len(node.output_i) == 1
            and node.output_i[0] >= variable
        ):
            start = node.output_i[0]
            sizes[start] = max(sizes.get(start, 0), node.attr["length"].i)
    return sorted(sizes), sizes


def link_tasks(
    tasks,
    base,
    variable,
    private,
    shared,
    total_bytes,
    inner,
    resolutions=None,
    relocations=None,
):
    """Change only typed addresses and the ModelTaskDef weight extent."""
    assert struct.unpack_from("<I", tasks)[0] == 0xABCDABCD
    assert struct.unpack_from("<I", tasks, 8)[0] == len(tasks)
    kind, _, start, stop = tlv(tasks, 32, len(tasks))
    assert kind == 1
    old_size = private.size + shared.size
    proto = bytearray(tasks[start:stop])
    small = list(fields(proto, 0, len(proto)))
    assert [x[4] for x in small if x[0] == 17 and x[1] == 0] == [base]
    _, _, weight_extent_end, _, old_extent = next(x for x in small if x[:2] == (14, 0))
    assert old_extent == old_size
    extent_start = weight_extent_end - len(varint(old_extent))
    assert proto[extent_start:weight_extent_end] == varint(old_extent)
    constants, lengths = variable_spans(inner, variable)
    counts = Counter()
    ledger = []
    checksum = hashlib.sha256()
    task_id = 0
    for field, wire, at, length, _ in small:
        if field != 10 or wire != 2:
            continue
        definition = list(fields(proto, at, at + length))
        args = [x for x in definition if x[:2] == (20, 2)]
        assert len(args) == 1 and all(x[0] in {1, 2, 10, 11, 20} for x in definition)
        _, _, kstart, klen, _ = args[0]
        name = next(
            bytes(proto[p : p + n]).decode()
            for f, w, p, n, _ in fields(proto, kstart, kstart + klen)
            if f == 10 and w == 2
        )
        assert name
        for field_id, position, typed in kernel_slots(proto, kstart, kstart + klen):
            address = struct.unpack_from("<Q", proto, position)[0]
            resolved = resolutions.get(str(address)) if resolutions else None
            if resolved is not None and typed:
                bank = resolved["bank"]
                segment = private if bank == "private" else shared
                inside = resolved["offset"] + resolved["inner"]
                if (
                    not 0
                    <= inside
                    < resolved["offset"] + resolved["bytes"]
                    <= segment.size
                ):
                    raise ValueError(
                        f"Variable constant exceeds its source bank: {name}"
                    )
                final = (
                    relocations.offset(bank, inside)
                    if relocations
                    else segment.offset + inside
                )
                struct.pack_into("<Q", proto, position, base + final)
                counts["variable_weight_pointers"] += 1
                ledger.append(
                    [
                        task_id,
                        name,
                        field_id,
                        address,
                        final,
                        segment.source.name,
                        inside,
                    ]
                )
                checksum.update(struct.pack("<QQ", address, final))
                continue
            if address >= variable and typed:
                index = bisect_right(constants, address) - 1
                assert (
                    index < 0 or address >= constants[index] + lengths[constants[index]]
                ), (
                    "unresolved variable FileConstant",
                    name,
                    address,
                )
                counts["nonweight_variable_pointers"] += 1
            if not (base <= address < base + old_size):
                continue
            assert typed, ("unclassified kernel address", name, field_id, address)
            relative = address - base
            segment, inside = (
                (private, relative)
                if relative < private.size
                else (shared, relative - private.size)
            )
            assert 0 <= inside < segment.size
            bank = "private" if segment is private else "shared"
            final = (
                relocations.offset(bank, inside)
                if relocations
                else segment.offset + inside
            )
            assert 0 <= final < total_bytes
            struct.pack_into("<Q", proto, position, base + final)
            counts["weight_pointers"] += 1
            counts["private_pointers" if segment is private else "shared_pointers"] += 1
            counts["flowtable_pointers"] += field_id == 15
            counts["pointers_above_4GiB"] += final >= 2**32
            ledger.append(
                [task_id, name, field_id, address, final, segment.source.name, inside]
            )
            checksum.update(struct.pack("<QQ", address, final))
        task_id += 1
    proto[extent_start:weight_extent_end] = varint(total_bytes)
    header = bytearray(tasks[:32])
    rebuilt = header + struct.pack("<II", 1, len(proto) + 8) + proto + tasks[stop:]
    struct.pack_into("<I", rebuilt, 8, len(rebuilt))
    _, _, new_start, new_end = tlv(rebuilt, 32, len(rebuilt))
    assert rebuilt[new_end:] == tasks[stop:]
    final_fields = list(fields(rebuilt, new_start, new_end))
    assert [x[4] for x in final_fields if x[:2] == (14, 0)] == [total_bytes]
    assert [x[4] for x in final_fields if x[:2] == (17, 0)] == [base]
    return (
        rebuilt,
        {
            "task_count": task_id,
            "compiled_weight_base": base,
            "compiled_weight_bytes": old_size,
            "linked_weight_bytes": total_bytes,
            "pointer_map_sha256": checksum.hexdigest(),
            **counts,
        },
        ledger,
    )
