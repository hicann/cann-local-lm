"""Pure helpers for packed int4 HostCpu input layout."""

import numpy as np


def reshape_packed_int4_rows(src_buf, rows: int, k: int) -> np.ndarray:
    """View row-packed int4 data as bytes, keeping the final nibble byte for odd K."""
    bytes_per_row = (k + 1) // 2
    return np.frombuffer(src_buf, dtype=np.int8).reshape(rows, bytes_per_row)
