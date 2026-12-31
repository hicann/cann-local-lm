# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Deduplicate byte-identical mobile weight regions while preserving alignment."""

from bisect import bisect_right


ALIGNMENT = 512


def aligned_ranges(size, constants):
    if size % ALIGNMENT:
        raise ValueError("The compiler weight bank is not 512-byte aligned")
    protected = []
    for value in sorted(constants, key=lambda item: item["offset"]):
        start = value["offset"]
        limit = start + value["bytes"]
        if start % ALIGNMENT or not 0 <= start < limit <= size:
            raise ValueError(f"Invalid mobile FileConstant range {start}:{limit}")
        stop = (limit + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT
        if protected and start < protected[-1][1]:
            protected[-1] = (protected[-1][0], max(protected[-1][1], stop))
        else:
            protected.append((start, stop))
    start = 0
    for lower, upper in protected:
        if start < lower:
            yield start, lower
        yield lower, upper
        start = upper
    if start < size:
        yield start, size


class Relocations:
    def __init__(self, private, shared):
        self.banks = {"private": private, "shared": shared}
        self.starts = {
            name: [start for start, _, _ in layout]
            for name, layout in self.banks.items()
        }

    def offset(self, bank, original, size=1):
        index = bisect_right(self.starts[bank], original) - 1
        if index < 0:
            raise ValueError(f"No location in the {bank} bank for {original}")
        start, stop, target = self.banks[bank][index]
        if not start <= original < original + size <= stop:
            raise ValueError(f"Address {original} crosses a {bank} weight region")
        return target + original - start
