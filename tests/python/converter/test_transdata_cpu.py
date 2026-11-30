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
