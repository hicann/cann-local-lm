# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Pure-CPU unit tests for multimodal export utilities and surgery rewrites."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from examples.common.export import (
    copy_cache_states,
    dump_tensor,
    dump_tensors,
    load_mm_manifest,
    op_counts_from_timings,
    random_prompt_ids,
)
from examples.gemma4.export.audio import _causal_conv1d_shifted
from examples.gemma4.export.vision import (
    compute_slot_indices,
    make_native_position_ids,
    VISION_POOLING_KERNEL,
)
from examples.qwen3_5.export.mm import compute_decode_positions
from examples.qwen3_5.export.mm_multi_pt2 import build_case, build_seg_mask, pad_cu


def test_dump_tensor_and_dump_tensors(tmp_path: Path) -> None:
    bf16 = torch.tensor([1.0, -2.5, 0.25], dtype=torch.bfloat16)
    i64 = torch.tensor([[10, 20]], dtype=torch.int64)
    f32 = torch.tensor([0.5, 1.5], dtype=torch.float32)

    dump_tensors(
        tmp_path,
        {
            "a.bin": bf16,
            "b.bin": i64,
            "c.bin": f32,
            "skipped.bin": None,
        },
    )
    assert not (tmp_path / "skipped.bin").exists()
    raw_bf16 = np.frombuffer((tmp_path / "a.bin").read_bytes(), dtype=np.uint16)
    assert torch.equal(
        torch.from_numpy(raw_bf16.copy()).view(torch.bfloat16),
        bf16,
    )
    raw_i64 = np.frombuffer((tmp_path / "b.bin").read_bytes(), dtype=np.int64)
    assert raw_i64.tolist() == [10, 20]
    raw_f32 = np.frombuffer((tmp_path / "c.bin").read_bytes(), dtype=np.float32)
    assert np.allclose(raw_f32, [0.5, 1.5])

    single = tmp_path / "single.bin"
    dump_tensor(single, f32)
    assert single.read_bytes() == (tmp_path / "c.bin").read_bytes()


def test_random_prompt_ids_never_emits_reserved_token() -> None:
    gen = torch.Generator().manual_seed(42)
    ids = random_prompt_ids((4, 128), vocab_size=16, reserved_token_id=7, generator=gen)
    assert ids.shape == (4, 128)
    assert ids.dtype == torch.long
    assert not (ids == 7).any()
    assert int(ids.min()) >= 0
    assert int(ids.max()) < 16


def test_copy_cache_states_copies_matching_buffers() -> None:
    class DummyCache(nn.Module):
        def __init__(self, val: float) -> None:
            super().__init__()
            self.register_buffer("k", torch.full((2, 3), val, dtype=torch.float32))
            self.register_buffer(
                "v", torch.full((2, 3), val + 1.0, dtype=torch.float32)
            )
            self.register_buffer("extra", torch.zeros(4, dtype=torch.int64))

    src = DummyCache(3.0)
    dst = DummyCache(0.0)
    dst.register_buffer("mismatch_shape", torch.zeros(5))
    src.register_buffer("mismatch_shape", torch.ones(2))

    copied = copy_cache_states(src, dst)
    assert copied == 3
    assert torch.equal(dst.k, src.k)
    assert torch.equal(dst.v, src.v)
    assert torch.equal(dst.mismatch_shape, torch.zeros(5))


def test_op_counts_from_timings_and_load_mm_manifest(tmp_path: Path) -> None:
    timings = {
        "vision_encode": {"target_counts": {"aten.add": 3}},
        "mm_prefill": {"target_counts": {"aten.mm": 5}},
        "mm_decode": {},
    }
    counts = op_counts_from_timings(
        timings, ("vision_encode", "mm_prefill", "mm_decode", "missing")
    )
    assert counts == {"vision_encode": {"aten.add": 3}, "mm_prefill": {"aten.mm": 5}}

    # Missing summary raises SystemExit
    with pytest.raises(SystemExit):
        load_mm_manifest(tmp_path)

    (tmp_path / "vision.pt2").write_bytes(b"v")
    (tmp_path / "prefill.pt2").write_bytes(b"p")
    (tmp_path / "mm_pt2_summary.json").write_text(
        json.dumps(
            {
                "contract": "gemma4",
                "chain": "single",
                "methods": {
                    "vision_encode": {"pt2": "vision.pt2", "role": "inference"},
                    "mm_prefill": {"pt2": "prefill.pt2", "role": "prefill"},
                },
                "externals": {},
            }
        )
    )
    manifest = load_mm_manifest(tmp_path)
    assert set(manifest["methods"]) == {"vision_encode", "mm_prefill"}
    assert manifest["roles"] == {"vision_encode": "inference", "mm_prefill": "prefill"}


def test_gemma4_causal_conv1d_shifted_matches_reference() -> None:
    torch.manual_seed(0)
    channels, kernel, dilation = 8, 5, 2
    conv = nn.Conv1d(
        channels,
        channels,
        kernel_size=kernel,
        stride=1,
        dilation=dilation,
        groups=channels,
        bias=False,
    ).eval()
    x = torch.randn(2, channels, 32, dtype=torch.bfloat16)
    pad = (kernel - 1) * dilation
    ref = nn.functional.conv1d(
        nn.functional.pad(x.float(), (pad, 0)),
        conv.weight.float(),
        bias=None,
        stride=1,
        dilation=dilation,
        groups=channels,
    ).to(x.dtype)
    got = _causal_conv1d_shifted(conv, x)
    assert got.shape == ref.shape
    assert got.dtype == x.dtype
    assert torch.allclose(got.float(), ref.float(), atol=1e-2, rtol=1e-2)

    bad_conv = SimpleNamespace(
        stride=(2,),
        kernel_size=(3,),
        dilation=(1,),
        groups=channels,
        in_channels=channels,
        bias=None,
    )
    with pytest.raises(NotImplementedError):
        _causal_conv1d_shifted(bad_conv, x)


def test_gemma4_native_position_ids_and_slot_indices() -> None:
    cols, rows = (
        9,
        6,
    )  # divisible by pooling kernel 3 -> 54 valid patches -> 6 soft tokens
    ppi = make_native_position_ids((cols, rows))
    slots = compute_slot_indices(ppi)
    expected_k = (cols * rows) // (VISION_POOLING_KERNEL * VISION_POOLING_KERNEL)
    assert slots.tolist() == list(range(expected_k))

    # Non-poolable patch count must raise ValueError
    bad_ppi = torch.full((1, 2520, 2), -1, dtype=torch.long)
    bad_ppi[0, 0] = torch.tensor([0, 0])
    with pytest.raises(ValueError):
        compute_slot_indices(bad_ppi)


def test_qwen_multi_seg_mask_pad_cu_build_case_and_decode_pos() -> None:
    cu = torch.tensor([0, 4, 10], dtype=torch.int32)
    padded = pad_cu(cu, n_max=4)
    assert padded.tolist() == [0, 4, 10, 10, 10]
    assert padded.dtype == torch.int32

    mask = build_seg_mask(cu, n_patches=10, dtype=torch.bfloat16)
    assert mask.shape == (10, 10)
    assert (mask[:4, :4] == 0).all()
    assert (mask[4:, 4:] == 0).all()
    assert (mask[:4, 4:] < -1e30).all()
    assert (mask[4:, :4] < -1e30).all()

    case = build_case(
        [(1, 4, 4), (1, 4, 6)],
        [5, 7, 3],
        vocab_size=100,
        image_token_id=99,
        pad_token_id=0,
        seed=1,
    )
    # K = 4 + 6 = 10, S_total = 5 + 4 + 7 + 6 + 3 = 25
    assert case["sigma_k"] == 10
    assert case["s_total"] == 25
    assert case["pos"].numel() == 10
    assert case["full_ids"].shape == (1, 25)

    pos = compute_decode_positions(torch.tensor([[3]], dtype=torch.long), past_len=10)
    assert pos.shape == (3, 1, 1)
    assert pos.flatten().tolist() == [13, 13, 13]
