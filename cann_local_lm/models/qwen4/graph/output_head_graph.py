# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Build the target and draft final mixers with the shared FP16 text head."""

import numpy as np
import torch
from export_gated_residual import GatedResidual, checkpoint_tensor
from gated_residual_graph import HIDDEN
from w4a8_graph import (
    GROUP,
    DenseWeight,
    Fp16DenseWeight,
    W8a8DenseWeight,
    append_dense,
)

MIXERS = {
    "target": "model.language_model.hyper_connection_mixer.",
    "draft": "mtp.hyper_connection_mixer.",
}


def head_rows(checkpoint, vocab, subset, *, out_dtype=torch.float16):
    if subset is None:
        return checkpoint_tensor(
            checkpoint, "lm_head.weight", (vocab, HIDDEN), out_dtype
        )
    tensor = checkpoint.tensor("lm_head.weight")
    if not hasattr(tensor, "file"):
        full = checkpoint_tensor(
            checkpoint, "lm_head.weight", (vocab, HIDDEN), out_dtype
        )
        return full[torch.as_tensor(list(subset), dtype=torch.long)].contiguous()
    dtype_map = {
        "BF16": (torch.bfloat16, 2),
        "F16": (torch.float16, 2),
        "F32": (torch.float32, 4),
    }
    if (
        tensor.dtype not in dtype_map
        or tuple(tensor.shape) != (vocab, HIDDEN)
        or any(not 0 <= i < vocab for i in subset)
    ):
        raise ValueError(
            f"Unexpected Qwen4 text-head rows: dtype={tensor.dtype} shape={tensor.shape}"
        )
    src_dtype, elem_bytes = dtype_map[tensor.dtype]
    row_bytes = HIDDEN * elem_bytes
    raw = bytearray()
    with tensor.file.open("rb") as stream:
        for i in subset:
            stream.seek(tensor.offset + i * row_bytes)
            row = stream.read(row_bytes)
            if len(row) != row_bytes:
                raise ValueError("Truncated Qwen4 LM head")
            raw.extend(row)
    return torch.frombuffer(raw, dtype=src_dtype).reshape(-1, HIDDEN).to(out_dtype)


def validate_vocab_range(
    vocab_size: int,
    prefix_end: int = 0,
    tail_start: int = 0,
    *,
    mid_start: int = 0,
    mid_end: int = 0,
) -> bool:
    """Validate 512-aligned 2- or 3-interval vocab scan [0:prefix_end) U [mid_start:mid_end) U [tail_start:vocab)."""
    has_mid = (mid_start != 0) or (mid_end != 0)
    has_range = (prefix_end != 0) or (tail_start != 0) or has_mid
    if not has_range:
        return False
    if (
        prefix_end < 0
        or mid_start < 0
        or mid_end < 0
        or tail_start < 0
        or tail_start > vocab_size
        or (prefix_end % 512 != 0)
        or (mid_start % 512 != 0)
        or (mid_end % 512 != 0)
        or (tail_start % 512 != 0)
    ):
        raise ValueError(
            f"Vocab range [0:{prefix_end}) U [{mid_start}:{mid_end}) U [{tail_start}:{vocab_size}) "
            f"must be non-negative, 512-aligned, and within [0, {vocab_size}]"
        )
    if not has_mid:
        if not (0 <= prefix_end < tail_start <= vocab_size) or (
            prefix_end == 0 and tail_start == vocab_size
        ):
            raise ValueError(
                f"Vocab range [0:{prefix_end}) U [{tail_start}:{vocab_size}) must be 512-aligned "
                f"with 0 <= prefix_end < tail_start <= {vocab_size} and non-empty"
            )
    elif not (prefix_end <= mid_start < mid_end <= tail_start):
        raise ValueError(
            f"3-interval vocab range [0:{prefix_end}) U [{mid_start}:{mid_end}) U [{tail_start}:{vocab_size}) "
            f"requires prefix_end <= mid_start < mid_end <= tail_start"
        )
    return True


def vocab_range_size(
    vocab_size: int,
    prefix_end: int = 0,
    tail_start: int = 0,
    *,
    mid_start: int = 0,
    mid_end: int = 0,
) -> int:
    """Return total scanned vocab columns for a validated static vocab range."""
    if not validate_vocab_range(
        vocab_size, prefix_end, tail_start, mid_start=mid_start, mid_end=mid_end
    ):
        return vocab_size
    return prefix_end + (mid_end - mid_start) + (vocab_size - tail_start)


def vocab_range_token_ids(
    vocab_size: int,
    prefix_end: int = 0,
    tail_start: int = 0,
    *,
    mid_start: int = 0,
    mid_end: int = 0,
) -> list[int]:
    """Return strictly ascending global token IDs matching LmHeadFp16LocalLM compact_idx=1 order."""
    if not validate_vocab_range(
        vocab_size, prefix_end, tail_start, mid_start=mid_start, mid_end=mid_end
    ):
        return list(range(vocab_size))
    ids = list(range(prefix_end))
    if mid_start < mid_end:
        ids.extend(range(mid_start, mid_end))
    ids.extend(range(tail_start, vocab_size))
    return ids


class TextReadout:
    def __init__(
        self,
        checkpoint,
        quantize,
        pack,
        subset=None,
        *,
        use_head_screen=False,
        use_draft_head_screen=False,
        slim_w8a8: bool = False,
        slim_w4g128: bool = False,
    ):
        if slim_w8a8 and slim_w4g128:
            raise ValueError("slim_w8a8 and slim_w4g128 are mutually exclusive")
        self.use_head_screen = use_head_screen
        self.use_draft_head_screen = use_draft_head_screen
        self.token_ids = subset
        vocab = checkpoint.config["text_config"]["vocab_size"]
        if slim_w4g128:
            w_f32 = head_rows(
                checkpoint, vocab, subset, out_dtype=torch.float32
            ).numpy()
            n_rows, k_cols = w_f32.shape
            if k_cols % GROUP != 0:
                raise ValueError(
                    f"lm_head K={k_cols} must be divisible by {GROUP} for W4A8_G128"
                )
            w_g = w_f32.reshape(n_rows, k_cols // GROUP, GROUP)
            amax = np.max(np.abs(w_g), axis=2)
            sc_f16 = np.where(
                amax > 0.0, amax / np.float32(7.0), np.float32(1.0)
            ).astype("<f2")
            sc_f32 = sc_f16.astype(np.float32)
            denom = np.where(amax > 0.0, sc_f32, np.float32(1.0))[:, :, None]
            q = (
                np.clip(np.rint(w_g / denom), -8.0, 7.0)
                .astype(np.int8)
                .reshape(n_rows, k_cols)
            )
            q_u8 = q.view(np.uint8)
            w_s4 = (q_u8[:, 0::2] & np.uint8(0x0F)) | (
                (q_u8[:, 1::2] & np.uint8(0x0F)) << np.uint8(4)
            )
            head_name = "lm_head.weight" if subset is None else "draft_lm_head.weight"
            self.head = DenseWeight.from_prepacked(w_s4, sc_f32, pack, name=head_name)
        elif slim_w8a8:
            w_f32 = head_rows(
                checkpoint, vocab, subset, out_dtype=torch.float32
            ).numpy()
            amax = np.max(np.abs(w_f32), axis=1)
            sc_raw = amax / np.float32(127.0)
            sc_stored = (
                np.where(amax > 0.0, sc_raw, np.float32(1.0))
                .astype("<f2")
                .astype("<f4")
            )
            denom = np.where(sc_raw > 0.0, sc_raw, np.float32(1.0))[:, None]
            w_s8 = np.clip(np.rint(w_f32 / denom), -127.0, 127.0).astype(np.int8)
            self.head = W8a8DenseWeight.from_prepacked(
                w_s8, sc_stored, name="lm_head.weight"
            )
        else:
            rows = head_rows(checkpoint, vocab, subset)
            self.head = Fp16DenseWeight(rows, "lm_head.weight")
        self._w_nz_bytes = None
        self.mixers = {
            kind: GatedResidual(checkpoint, prefix, torch.float16, combine=False).eval()
            for kind, prefix in MIXERS.items()
        }

    def _fp16_nz_bytes(self):
        if getattr(self, "_w_nz_bytes", None) is None:
            w_nd = np.ascontiguousarray(
                np.frombuffer(self.head.packed, dtype=np.float16)
                .reshape(self.head.n, 2048)
                .T
            )
            w_nz = np.ascontiguousarray(
                w_nd.reshape(16, 128, self.head.n // 512, 32, 16).transpose(
                    2, 0, 3, 1, 4
                )
            ).reshape(2048, self.head.n)
            self._w_nz_bytes = w_nz.tobytes()
        return self._w_nz_bytes

    def append(
        self,
        graph,
        residual,
        kind,
        *,
        blocks=1,
        greedy_argmax=False,
        prefix_end=0,
        tail_start=0,
        mid_start=0,
        mid_end=0,
        vocab_range=None,
        weight_name=None,
        compact_idx=False,
    ):
        if graph.rows > 4:
            raise ValueError(
                "Pass only the residual rows needed for logits to the text head"
            )
        if greedy_argmax and not 1 <= graph.rows <= 8:
            raise ValueError(
                f"NPU greedy argmax requires 1 <= rows <= 8, got {graph.rows}"
            )
        if greedy_argmax and self.head.n % 64 != 0:
            raise ValueError(
                f"NPU greedy argmax requires vocab width divisible by 64, got {self.head.n}"
            )
        has_static_range = validate_vocab_range(
            self.head.n, prefix_end, tail_start, mid_start=mid_start, mid_end=mid_end
        )
        has_mid = (mid_start != 0) or (mid_end != 0)
        if vocab_range is not None and not greedy_argmax:
            raise ValueError("Runtime vocab_range requires greedy_argmax=True")
        screen = (
            getattr(self, "use_head_screen", False)
            and kind == "target"
            and graph.rows == 4
        )
        draft_screen = getattr(self, "use_draft_head_screen", False) and kind == "draft"
        if draft_screen:
            from head_screen import validate_draft_screen

            if (
                not greedy_argmax
                or graph.rows != 1
                or weight_name != "draft_s3_readout_head_nz"
            ):
                raise ValueError(
                    "Draft screen requires shared greedy Draft S1 in draft_s3"
                )
            if (
                self.token_ids is not None
                or vocab_range is not None
                or not self.head.is_fp16
                or self.head.k != HIDDEN
            ):
                raise ValueError(
                    "Draft screen requires the full FP16 head with a static compact range"
                )
            bounds = (prefix_end, mid_start, mid_end, tail_start)
            validate_draft_screen(self.head.n, bounds, compact_idx)
        if screen:
            if not greedy_argmax:
                raise ValueError("Head screen requires greedy Verify S4")
            if (
                self.token_ids is not None
                or compact_idx
                or has_static_range
                or vocab_range is not None
            ):
                raise ValueError(
                    "Head screen requires full vocabulary and global token IDs"
                )
            if not self.head.is_fp16 or (self.head.n, self.head.k) != (248320, 2048):
                raise ValueError("Head screen requires FP16 target N=248320, K=2048")
        _, hidden, _ = graph.mix(residual, self.mixers[kind])
        if (
            getattr(self.head, "is_fp16", False)
            and self.head.k == 2048
            and (self.head.n % 512 == 0)
            and graph.rows <= 16
        ):
            w_name = weight_name or (graph.scope + "_readout_head_nz")
            inner = getattr(graph, "graph", None)
            if inner is None or w_name not in inner.producers:
                graph.input(w_name, (2048, self.head.n), self._fp16_nz_bytes())
            if screen or draft_screen:
                from head_screen import append_head_screen

                return append_head_screen(
                    graph, hidden, w_name, self.head, draft=draft_screen
                ), hidden
            ports = {"x": hidden, "weight": w_name}
            if vocab_range is not None:
                ports["vocab_range"] = vocab_range
            attrs = {}
            if greedy_argmax:
                attrs["greedy_argmax"] = {"i": "1"}
            if has_static_range:
                attrs["prefix_end"] = {"i": str(int(prefix_end))}
                attrs["tail_start"] = {"i": str(int(tail_start))}
            if has_mid:
                attrs["mid_start"] = {"i": str(int(mid_start))}
                attrs["mid_end"] = {"i": str(int(mid_end))}
            if compact_idx:
                attrs["compact_idx"] = {"i": "1"}
            if greedy_argmax:
                (token,) = graph.add_typed(
                    "head",
                    "LmHeadFp16LocalLM",
                    ports,
                    {"y": ("DT_INT32", (graph.rows,))},
                    attrs or None,
                )
                return token, hidden
            out_vocab = vocab_range_size(
                self.head.n,
                prefix_end,
                tail_start,
                mid_start=mid_start,
                mid_end=mid_end,
            )
            (logits,) = graph.add_typed(
                "head",
                "LmHeadFp16LocalLM",
                ports,
                {"y": ("DT_FLOAT16", (graph.rows, out_vocab))},
                attrs or None,
            )
            return logits, hidden
        if has_static_range or vocab_range is not None:
            raise ValueError(
                "Vocab range requires FP16 LmHeadFp16LocalLM path (k=2048, vocab%512==0)"
            )
        logits = append_dense(graph, "head", hidden, self.head)
        if greedy_argmax:
            (token,) = graph.add_typed(
                "greedy",
                "LogitsArgmaxLocalLM",
                {"x": logits},
                {"token": ("DT_INT32", (graph.rows,))},
            )
            return token, hidden
        return logits, hidden
