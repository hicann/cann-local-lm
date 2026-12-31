# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Address slots and wire-level TLV/protobuf helpers for mobile KernelDef encodings."""

import struct


def require(ok, message):
    if not ok:
        raise ValueError(message)


def tlv(buf, start, end):
    require(start + 8 <= end, "Truncated TLV header")
    kind, size = struct.unpack_from("<II", buf, start)
    require(size >= 8 and start + size <= end, "Invalid TLV size")
    return kind, size, start + 8, start + size


def varint(buf, pos, end):
    value = shift = 0
    while pos < end and shift <= 63:
        byte = buf[pos]
        pos += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, pos
        shift += 7
    raise ValueError("Truncated/oversize protobuf varint")


def fields(buf, start, end):
    pos = start
    while pos < end:
        tag, pos = varint(buf, pos, end)
        number, wire = tag >> 3, tag & 7
        require(number > 0, "Invalid protobuf field")
        if wire == 0:
            value, pos = varint(buf, pos, end)
            yield number, wire, pos, 0, value
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            require(pos + size <= end, "Truncated fixed-width protobuf field")
            yield number, wire, pos, size, None
            pos += size
        elif wire == 2:
            size, pos = varint(buf, pos, end)
            require(pos + size <= end, "Truncated protobuf bytes")
            yield number, wire, pos, size, None
            pos += size
        else:
            raise ValueError("Unsupported protobuf wire type")


def kernel_slots(data, start, end):
    entries = list(fields(data, start, end))
    name = next(
        (bytes(data[p : p + n]) for f, w, p, n, _ in entries if f == 10 and w == 2), b""
    )
    if not name and any(f == 13 and w == 2 for f, w, _, _, _ in entries):
        raise ValueError(
            "The type 10 linker requires named accelerator kernels for argument relocation"
        )
    concatd = name.startswith(b"te_concatd_")
    for field, wire, p, size, _ in entries:
        if wire != 2 or field not in (13, 15):
            continue
        offset = 0
        if field == 15 and concatd:
            # The first uint64 points to the trailing table of tensor pointers.
            # The preceding tiling fields contain sizes, strides and ranks.
            (context,) = [(a, n) for f, w, a, n, _ in entries if f == 1 and w == 2]
            flags = [
                v
                for f, w, _, _, v in fields(data, context[0], sum(context))
                if f == 5 and w == 0
            ]
            assert flags == [1] and size >= 16, (name, flags, size)
            offset = struct.unpack_from("<Q", data, p)[0]
            assert offset % 8 == size % 8 == 0 and 8 <= offset < size, (
                name,
                offset,
                size,
            )
        for position in range(p + offset, p + size // 8 * 8, 8):
            yield field, position, field == 13 or concatd
