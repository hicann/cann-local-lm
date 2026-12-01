# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Pure helpers for packed int4 HostCpu input layout."""

import numpy as np


def reshape_packed_int4_rows(src_buf, rows: int, k: int) -> np.ndarray:
    """View row-packed int4 data as bytes, keeping the final nibble byte for odd K."""
    bytes_per_row = (k + 1) // 2
    return np.frombuffer(src_buf, dtype=np.int8).reshape(rows, bytes_per_row)
