# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen3.5 vision tower export surgery (phase 1: single image, fixed grid).

Implements E3/E7 and the vision half of E1 from the multimodal design
(§6.1/§7 K1) in additive replace_* form (Llama3.2 pattern): modeling.py is
not edited. The original HF ``Qwen3_5VisionModel.forward`` is kept and made
traceable by

1. injecting host-precomputed grid metadata through the official
   ``transformers.vision_utils`` kwargs ports (E2), and
2. swapping the varlen vision attention for one full eager attention
   (phase-1 N=1: cu_seqlens == [0, P] is constant, so the split/loop and the
   ``max_seqlen`` host scalar degenerate away).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers.vision_utils import (
    get_vision_cu_seqlens,
    get_vision_interpolation_indices_and_weights,
    get_vision_position_ids,
)

from examples.auto.configuration_auto import AutoConfig
from examples.qwen3_5.model.modeling import (
    apply_rotary_pos_emb_vision,
    eager_attention_forward,
    Qwen3_5VisionAttention,
    Qwen3_5VisionModel,
)


# E7 capacity constants (phase 1 default: one 448x448 image, patch 16,
# merge 2x2). Resolution buckets (phase 2) parameterize via vision_geometry().
VISION_IMAGE_SIZE = 448
VISION_GRID_SIDE = VISION_IMAGE_SIZE // 16
VISION_NUM_PATCHES = VISION_GRID_SIDE * VISION_GRID_SIDE
VISION_PATCH_DIM = 3 * 2 * 16 * 16
VISION_K_IMG = VISION_NUM_PATCHES // 4


def vision_geometry(image_size: int) -> tuple[int, int, int]:
    """(grid_side, num_patches, k_img) for a square phase-1 canvas."""
    if image_size % 32 != 0:
        raise ValueError(
            f"image_size must be a multiple of patch*merge=32, got {image_size}"
        )
    grid_side = image_size // 16
    num_patches = grid_side * grid_side
    return grid_side, num_patches, num_patches // 4


class StaticFullVisionAttention(Qwen3_5VisionAttention):
    """Phase-1 surgery (design §7 K1): one full eager attention.

    Replaces the varlen path (``lengths.tolist()`` + per-image split loop +
    ``max_seqlen`` host scalar), which has no AOT channel: OM operator
    attributes are frozen at load and ``aclmdlExecute`` only carries tensor
    descriptors. With a single fixed grid this is mathematically identical.
    """

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(
            query_states, key_states, cos, sin
        )
        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)
        attn_output, _ = eager_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask=None,
            scaling=self.scaling,
            dropout=0.0,
        )
        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        return self.proj(attn_output)


def apply_vision_export_surgery(visual: Qwen3_5VisionModel) -> Qwen3_5VisionModel:
    for block in visual.blocks:
        block.attn.__class__ = StaticFullVisionAttention
    return visual


def _load_visual_state_dict(model_path: Path) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    state: dict[str, torch.Tensor] = {}
    for file in sorted(model_path.glob("*.safetensors*")):
        if file.name.endswith(".json"):
            continue
        with safe_open(str(file), framework="pt") as handle:
            for key in handle.keys():
                if key.startswith("model.visual."):
                    state[key.removeprefix("model.visual.")] = handle.get_tensor(key)
    if not state:
        raise ValueError(f"no model.visual.* weights found under {model_path}")
    return state


def load_vision_model(
    model_path: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
    surgery: bool = True,
) -> Qwen3_5VisionModel:
    """E1 (vision half): keep the ``model.visual.*`` weights that the
    text-only loader drops; text default entries are untouched."""
    config = AutoConfig.from_pretrained(str(model_path))
    vision_config = config.vision_config
    vision_config._attn_implementation = "eager"
    visual = Qwen3_5VisionModel(vision_config).eval()
    missing, unexpected = visual.load_state_dict(
        _load_visual_state_dict(Path(model_path)), strict=False
    )
    real_missing = [key for key in missing if "inv_freq" not in key]
    if real_missing or unexpected:
        raise ValueError(
            f"visual weight load mismatch: missing={real_missing} unexpected={unexpected}"
        )
    if surgery:
        apply_vision_export_surgery(visual)
    return visual.to(dtype)


# SUR-SI-1 (whole-segment attention replacing the per-image split/loop) and
# SUR-SI-3 (grid structure tensorized into host-precomputed metadata values:
# interp indices/weights, position ids, cu_seqlens) — see
# docs/design/multimodal/single_image.md §2.3.
class DynamicVisionEncoderWrapper(nn.Module):
    """Fully dynamic vision_encode (phase-2 spike): one graph, any grid.

    P (total patches) is the only dynamic dim; the (h, w) grid structure is
    carried entirely in the *values* of the metadata tensors, which the host
    precomputes per image with the official vision_utils helpers. grid_thw is
    a dead constant: every helper pops its precomputed kwarg and never reads
    it, so no value-derived shape remains in the traced path.
    """

    def __init__(self, visual: Qwen3_5VisionModel) -> None:
        super().__init__()
        self.visual = visual
        self.register_buffer(
            "grid_thw", torch.zeros((1, 3), dtype=torch.long), persistent=False
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        interp_indices: torch.Tensor,
        interp_weights: torch.Tensor,
        position_ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> torch.Tensor:
        output = self.visual(
            pixel_values,
            grid_thw=self.grid_thw,
            interp_indices=interp_indices,
            interp_weights=interp_weights,
            position_ids=position_ids,
            cu_seqlens=cu_seqlens,
            return_dict=True,
        )
        return output.pooler_output


def precompute_grid_metadata(
    visual: Qwen3_5VisionModel, grid_thw: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Host-side per-image metadata via the official helpers (A2 pattern)."""
    interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
        grid_thw,
        num_grid_per_side=int(visual.config.num_position_embeddings**0.5),
        mode=visual.interpolation_mode,
        align_corners=visual.interpolation_align_corners,
        spatial_merge_size=visual.spatial_merge_size,
    )
    position_ids = get_vision_position_ids(grid_thw, visual.spatial_merge_size)
    cu_seqlens = get_vision_cu_seqlens(grid_thw)
    return {
        "interp_indices": interp_indices,
        "interp_weights": interp_weights,
        "position_ids": position_ids,
        "cu_seqlens": cu_seqlens,
    }


class VisionEncodeWrapper(nn.Module):
    """Stateless vision_encode graph: pixel_values -> image_embeds.

    Grid metadata is host-precomputed once (E2) and injected through the
    official kwargs ports; under the phase-1 fixed grid the values bake in as
    compile-time constants. Output is ``[VISION_K_IMG, out_hidden_size]``.
    """

    def __init__(
        self, visual: Qwen3_5VisionModel, image_size: int = VISION_IMAGE_SIZE
    ) -> None:
        super().__init__()
        self.visual = visual
        grid_side, _, _ = vision_geometry(image_size)
        grid_thw = torch.tensor([[1, grid_side, grid_side]], dtype=torch.long)
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw,
            num_grid_per_side=int(visual.config.num_position_embeddings**0.5),
            mode=visual.interpolation_mode,
            align_corners=visual.interpolation_align_corners,
            spatial_merge_size=visual.spatial_merge_size,
        )
        position_ids = get_vision_position_ids(grid_thw, visual.spatial_merge_size)
        cu_seqlens = get_vision_cu_seqlens(grid_thw)
        self.register_buffer("grid_thw", grid_thw, persistent=False)
        self.register_buffer("interp_indices", interp_indices, persistent=False)
        self.register_buffer("interp_weights", interp_weights, persistent=False)
        self.register_buffer("position_ids", position_ids, persistent=False)
        self.register_buffer("cu_seqlens", cu_seqlens, persistent=False)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        output = self.visual(
            pixel_values,
            grid_thw=self.grid_thw,
            interp_indices=self.interp_indices,
            interp_weights=self.interp_weights,
            position_ids=self.position_ids,
            cu_seqlens=self.cu_seqlens,
            return_dict=True,
        )
        return output.pooler_output


class StaticSegmentedVisionAttention(Qwen3_5VisionAttention):
    """N-segment surgery: block-diagonal mask from cu_seqlens values."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(
            query_states, key_states, cos, sin
        )
        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)
        # Block-diagonal mask is HOST-built (seg_mask kwarg, additive bf16
        # [P,P]) and consumed as a plain input value — the same proven
        # pattern as the text prefill full_mask. In-graph mask construction
        # (arange/ge/sum/masked_fill) mis-lowers in GE at the trace shape
        # (measured: deterministic 0.956 output regardless of cu values).
        attn_mask = kwargs.get("seg_mask")
        if attn_mask is None:
            raise RuntimeError("seg_mask kwarg required (host-built block mask)")
        attn_output, _ = eager_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask=attn_mask,
            scaling=self.scaling,
            dropout=0.0,
        )
        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        return self.proj(attn_output)


class SegmentedVisionWrapper(nn.Module):
    """多图 packed 视觉编码 wrapper（多图册 §2.4 Qwen 输入契约）。

    输入：packed 像素 [P,C]（P=ΣP_i 动态维）+ host 预计算的元数据
    （interp_indices/interp_weights/position_ids，路线 A 元数据张量化
    的多图推广）+ cu_seqlens [N_max+1]（定长，尾部重复末边界）+
    seg_mask [P,P]（host 构造的块对角掩码，图内构造会被后端错误
    降级）。一份产物覆盖全部 N≤N_max；N=1 时与单图产物 bitwise
    一致（TC-MM-MV-02 退化门禁）。
    """

    def __init__(self, visual, grid_rows: int = 8) -> None:
        super().__init__()
        self.visual = visual
        # grid_thw 以常量 buffer 入图（图内不消费其值：分段结构由
        # cu_seqlens/seg_mask 输入承载，2D 位置由 position_ids 元数据
        # 承载）；行数取 N_max 档位以固定形状。
        self.register_buffer(
            "grid_thw",
            torch.zeros((grid_rows, 3), dtype=torch.long),
            persistent=False,
        )

    def forward(
        self,
        pixel_values,
        interp_indices,
        interp_weights,
        position_ids,
        cu_seqlens,
        seg_mask,
    ):
        output = self.visual(
            pixel_values,
            grid_thw=self.grid_thw,
            interp_indices=interp_indices,
            interp_weights=interp_weights,
            position_ids=position_ids,
            cu_seqlens=cu_seqlens,
            seg_mask=seg_mask,
            return_dict=True,
        )
        return output.pooler_output


def apply_vision_multiimg_surgery(visual: Qwen3_5VisionModel) -> Qwen3_5VisionModel:
    """实例级类替换：分段注意力 → 块对角掩码整段注意力（SUR-MV-1）。

    与 apply_vision_export_surgery（单图整段化）同一纪律：不改上游
    modeling 源码，仅替换 blocks[*].attn 的类。等价性门禁：N=1 与
    单图路径 bitwise；N>1 fp32 与逐段参照 bitwise（TC-MM-MV-01）。
    """
    for block in visual.blocks:
        block.attn.__class__ = StaticSegmentedVisionAttention
    return visual
