# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Shared Kirin X90 W4A8 packing and dense quantization helpers."""

import numpy as np


def pack_fractal_z(raw, n, k):
    """Store K tiles first. Each 16x64 tile retains the original signed nibbles."""
    if n <= 0 or k <= 0 or n % 16 or k % 64 or len(raw) != n * k // 2:
        raise ValueError(f"Invalid INT4 matrix for the X90 FRACTAL_Z layout: {n}x{k}")
    nd = np.frombuffer(raw, dtype=np.uint8).reshape(n // 16, 16, k // 64, 32)
    return np.ascontiguousarray(nd.transpose(2, 0, 1, 3)).tobytes()


SCALE_MASK = np.uint32(0xFFFFE000)
