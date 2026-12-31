# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Resolve mobile FileConstant spans inside 512-byte-aligned weight segments."""

from collections import defaultdict
import hashlib
import mmap
import os

import numpy as np


def mapped(path, stack):
    if path is None:
        return b""
    file = stack.enter_context(path.open("rb"))
    if os.fstat(file.fileno()).st_size == 0:
        return b""
    return stack.enter_context(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))


def verify_extents(gear, private_size, shared_size):
    attrs = gear.attr
    offset = "graphop_special_share_weight_offset"
    size = "graphop_special_share_weight_size"
    if (
        "graphop_weight_size" not in attrs
        or attrs["graphop_weight_size"].i != private_size + shared_size
    ):
        raise ValueError("Compiled leaf weight extent differs from its declared banks")
    declared_shared_size = attrs[size].i if size in attrs else 0
    if declared_shared_size != shared_size or (
        shared_size and (offset not in attrs or attrs[offset].i != private_size)
    ):
        raise ValueError(
            "Compiled leaf shared weight range differs from its declared bank"
        )


def identity(data, pos, n):
    return hashlib.sha256(memoryview(data)[pos : pos + n]).digest()


def positions(bank, blobs):
    """Locate each checked slice in a 512-byte-aligned mobile weight segment."""
    if not bank:
        return {}
    pending = defaultdict(set)
    zero = {}
    shifts = {}
    for key, value in blobs.items():
        _, n = key
        shift = 0
        if n >= 8 and not any(value[:8]):
            words = np.ndarray(
                ((n - 8) // 512 + 1,), dtype="<u8", buffer=value, strides=(512,)
            )
            nonzero = np.flatnonzero(words)
            if len(nonzero):
                shift = int(nonzero[0]) * 512
            del words
        prefix = int.from_bytes(value[shift : shift + 8], "little")
        if n < 8 or not prefix:
            zero[key] = value
        else:
            pending[prefix].add(key)
            shifts[key] = shift
    result = {}
    for key, value in zero.items():
        n = key[1]
        # Scalar and zero-filled parameters occur at several aligned offsets.
        # Select one only when all bytes of the named tensor match.
        pos = bank.find(value)
        while pos >= 0 and pos % 512:
            pos = bank.find(value, ((pos // 512) + 1) * 512)
        if pos >= 0:
            assert identity(bank, pos, n) == key[0]
            result[key] = pos
    if not pending:
        return result
    wanted = np.array(sorted(pending), dtype="<u8")
    headers = np.ndarray((len(bank) // 512,), dtype="<u8", buffer=bank, strides=(512,))
    for off in range(0, len(headers), 262144):
        chunk = headers[off : off + 262144]
        idx = np.minimum(len(wanted) - 1, np.searchsorted(wanted, chunk))
        for i in np.flatnonzero(wanted[idx] == chunk):
            match = int(chunk[i])
            if match not in pending:
                continue
            resolved = set()
            for key in pending[match]:
                blob = blobs[key]
                n = key[1]
                start = (off + int(i)) * 512 - shifts[key]
                if (
                    0 <= start
                    and start + n <= len(bank)
                    and bank[start : start + min(n, 32)] == blob[: min(n, 32)]
                    and identity(bank, start, n) == key[0]
                ):
                    result[key] = start
                    resolved.add(key)
            pending[match] -= resolved
            if not pending[match]:
                del pending[match]
        if not pending:
            break
    del headers
    return result
