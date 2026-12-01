# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np

from cann_local_lm.converter.export.op_cpu.transdata_utils import (
    reshape_packed_int4_rows,
)


def test_reshape_packed_int4_rows_keeps_odd_k_tail_byte():
    source = np.arange(6, dtype=np.int8).tobytes()

    rows = reshape_packed_int4_rows(source, rows=2, k=5)

    assert rows.shape == (2, 3)
    np.testing.assert_array_equal(rows, [[0, 1, 2], [3, 4, 5]])


def test_reshape_packed_int4_rows_even_k():
    source = np.arange(8, dtype=np.int8).tobytes()

    rows = reshape_packed_int4_rows(source, rows=2, k=8)

    assert rows.shape == (2, 4)
    np.testing.assert_array_equal(rows, [[0, 1, 2, 3], [4, 5, 6, 7]])
