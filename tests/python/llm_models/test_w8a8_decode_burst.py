# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Execute both decode kernel entry points on the host and compare to independent ND math."""

import ctypes
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest


GEMV = "gemv_w8a8_local_lm"
CONV = "w8a8_qkv_conv1d_decode_local_lm"
SHAPES = [(2048, n) for n in (512, 1024, 2048, 4096, 8192)] + [(4096, 2048)]


@pytest.fixture(scope="module")
def kernels(tmp_path_factory):
    compiler = shutil.which(os.environ.get("CXX", "g++")) or shutil.which("clang++")
    if not compiler:
        pytest.skip("Host decode test needs a C++20 compiler with _Float16")
    root = Path(__file__).resolve().parents[3] / "cann_local_lm" / "models"
    (ops,) = (p.parent.parent for p in root.glob(f"*/fused_ops/{GEMV}/op_kernel"))
    work = tmp_path_factory.mktemp("decode")
    shutil.copyfile(
        Path(__file__).with_name("w8a8_decode_host.h"), work / "kernel_operator.h"
    )
    source = "".join(f'#include "{op}/op_kernel/{op}.cpp"\n' for op in (GEMV, CONV))
    library = work / ("decode.dll" if os.name == "nt" else "decode.so")
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            "-ffp-contract=off",
            "-fPIC",
            "-shared",
            "-I",
            str(work),
            "-I",
            str(ops),
            "-I",
            str(ops / "common"),
            "-x",
            "c++",
            "-",
            "-o",
            str(library),
        ],
        input=source,
        text=True,
        check=True,
    )
    if os.name == "nt":
        with os.add_dll_directory(str(Path(compiler).resolve().parent)):
            module = ctypes.CDLL(str(library))
    else:
        module = ctypes.CDLL(str(library))
    for entry, count in ((GEMV, 8), (CONV, 12)):
        kernel = getattr(module, entry)
        kernel.restype = None
        kernel.argtypes = [ctypes.c_void_p] * count
    module.ResetTrace.restype = None
    module.ReadTrace.restype = None
    return module


def inputs(m, k, n):
    rng = np.random.default_rng(m + k + n)
    x = rng.integers(-128, 128, (m, k), dtype=np.int8)
    w = rng.integers(-128, 128, (n, k), dtype=np.int8)
    if n > 2048 and n % 2048 == 0:
        packed = (
            w.reshape(n // 2048, 128, 16, k // 32, 32).transpose(0, 3, 1, 2, 4).copy()
        )
    else:
        packed = w.reshape(n // 16, 16, k // 32, 32).transpose(2, 0, 1, 3).copy()
    bias = rng.uniform(-1, 1, n).astype(np.float16)
    tokens = rng.uniform(0.0005, 0.005, m).astype(np.float32)
    scales = rng.uniform(0.0001, 0.003, n).astype(np.float16).astype(np.float32)
    encoded = scales.view(np.uint32).astype(np.uint64)
    sums = x.astype(np.int32) @ w.astype(np.int32).T
    raw = (sums.astype(np.float32) * scales).astype(np.float16)
    expected = raw * tokens.astype(np.float16)[:, None] + bias
    return (x, packed, bias, tokens, encoded), expected


def run(kernels, op, args, blocks=1):
    m, k = args[0].shape
    n = args[2].size
    plan = np.array([m, n, k, 1], dtype=np.uint32)
    stats = np.empty(6, dtype=np.uint32)
    for block in range(blocks):
        kernels.ResetTrace(blocks, block)
        getattr(kernels, op)(
            *(v.ctypes.data_as(ctypes.c_void_p) for v in args),
            None,
            plan.ctypes.data_as(ctypes.c_void_p),
        )
        kernels.ReadTrace(stats.ctypes.data_as(ctypes.c_void_p))
        unmatched, sets, copies, primed, barriers, fixed = stats.tolist()
        assert unmatched == 0 and sets > 0, (op, m, k, n, stats)
        if blocks == 1 and n % 256 == 0:
            width = (
                2048
                if n >= 2048
                else (1024 if n >= 1024 else (512 if n >= 512 else 256))
            )
            slot_k = min(256, k, (128 * 1024) // width)
            units = ((n + width - 1) // width) * (k // slot_k)
            copies_per_unit = (
                1 if (width == n or (n > 2048 and n % 2048 == 0)) else (slot_k // 32)
            )
            # Conv fills all six ring slots before loading A. GEMV leaves one free.
            prefetch = 6 if op == CONV else 5
            assert (copies, primed, barriers, fixed) == (
                copies_per_unit * units,
                copies_per_unit * min(prefetch, units),
                0,
                n,
            )


@pytest.mark.parametrize("m", [1, 4])
@pytest.mark.parametrize(
    "k,n", SHAPES + [(256, 256), (256, 768), (256, 3328), (512, 1536), (768, 1792)]
)
def test_decode_projection(kernels, m, k, n):
    args, expected = inputs(m, k, n)
    y = np.full_like(expected, np.nan)
    run(kernels, GEMV, (*args, y))
    np.testing.assert_array_equal(y.view(np.uint16), expected.view(np.uint16))


@pytest.mark.parametrize("blocks,n", [(1, 528), (4, 1024)])
def test_dense_fallback(kernels, blocks, n):
    args, expected = inputs(3, 256, n)
    y = np.full_like(expected, np.nan)
    run(kernels, GEMV, (*args, y), blocks)
    np.testing.assert_array_equal(y.view(np.uint16), expected.view(np.uint16))


@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_decode_convolution_and_checkpoints(kernels, m):
    n = 8192
    args, projection = inputs(m, 2048, n)
    rng = np.random.default_rng(m)
    state = rng.uniform(-1, 1, (4, n, 4)).astype(np.float16)
    weights = rng.uniform(-1, 1, (n, 4)).astype(np.float16)
    slot = np.array([4 - m], dtype=np.int32)
    window = np.concatenate([state[slot[0]], projection.T], axis=1)
    expected_state = np.full_like(state, -9)
    expected = np.empty_like(projection)
    for row in range(m):
        expected_state[row] = window[:, row + 1 : row + 5]
        products = expected_state[row] * weights
        value = products[:, 0] + products[:, 1] + products[:, 2] + products[:, 3]
        # Round exp to FP32 once. SIMD expf can differ by an ulp at a half-precision tie.
        exponent = np.exp(-value.astype(np.float64)).astype(np.float32)
        sigmoid = 1 / (1 + exponent)
        expected[row] = value * sigmoid.astype(np.float16)
    y = np.full_like(expected, np.nan)
    next_state = np.full_like(state, -9)
    run(kernels, CONV, (*args, state, weights, slot, y, next_state))
    np.testing.assert_array_equal(
        next_state.view(np.uint16), expected_state.view(np.uint16)
    )
    np.testing.assert_array_equal(y.view(np.uint16), expected.view(np.uint16))
