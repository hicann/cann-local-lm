# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Gemma4 vision tower export surgery (fixed 2520-patch canvas).

Gemma4 is structurally more AOT-friendly than the Qwen path: the processor
always emits a fixed canvas (``pixel_values [1, 2520, 768]`` plus
``image_position_ids [1, 2520, 2]``, padding patches marked ``(-1, -1)``),
and ``output_length = 2520 // pooling_kernel_size**2 = 280`` is a
shape-derived constant. Under the zero-padding canvas protocol (the host
resizes the image so its patch grid exactly fills the canvas; grid sides
must be multiples of the pooling kernel), ``pooler_mask`` is all-True and
the single value->structure op in ``Gemma4VisionModel.forward``
(``hidden_states[pooler_mask]``) degenerates to a flat reshape, bitwise
identical (gate0). The whole vision graph is then static, and one graph
covers every supported canvas grid because the grid geometry lives only in
the *values* of ``image_position_ids`` (position-embedding lookup and pooler
kernel indices are value->value tensor ops).

Additive-only: modeling.py is untouched; the wrapper reproduces
``Gemma4VisionModel.forward`` and calls its submodules directly, then
applies ``Gemma4MultimodalEmbedder`` (the ``model.embed_vision`` half that
``get_image_features`` runs after the tower). The ``.tolist()``/``split`` in
``get_image_features`` never enters the graph (single image, N=1: the split
is a no-op, A2 moves it to the runner host side).
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from examples.auto.configuration_auto import AutoConfig
from examples.gemma4.model.modeling import (
    Gemma4MultimodalEmbedder,
    Gemma4VisionModel,
)


# E7 capacity constants. The processor canvas is fixed at 2520 patches
# (num_soft_tokens=280 * pooling_kernel_size**2=9); patch dim is
# 3 * patch_size**2 = 768. Unlike Qwen there is no resolution bucketing:
# aspect ratios are served by different *grids over the same canvas*.
VISION_NUM_PATCHES = 2520
VISION_PATCH_DIM = 768
VISION_NUM_SOFT_TOKENS = 280
VISION_POOLING_KERNEL = 3

# Supported zero-padding grids as (cols, rows): cols*rows == 2520 and both
# sides divisible by the pooling kernel, so every pooled slot receives
# exactly kernel**2 patches and K stays 280. Pixel size = (cols*16, rows*16).
CANVAS_GRIDS: tuple[tuple[int, int], ...] = (
    (60, 42),  # 960x672, landscape ~1.43:1 (default)
    (42, 60),  # 672x960, portrait
    (84, 30),  # 1344x480, landscape 2.8:1
    (30, 84),  # 480x1344, portrait
    (120, 21),  # 1920x336, panorama 5.7:1
    (21, 120),  # 336x1920, panorama
)
DEFAULT_CANVAS_GRID = (60, 42)


def canvas_pixel_size(grid: tuple[int, int]) -> tuple[int, int]:
    """(width, height) in pixels for a (cols, rows) canvas grid."""
    return grid[0] * 16, grid[1] * 16


def pick_canvas_grid(width: int, height: int) -> tuple[int, int]:
    """Nearest-aspect supported grid for a source image (host-side A2)."""
    target = width / height
    return min(CANVAS_GRIDS, key=lambda g: abs(g[0] / g[1] - target))


def parse_canvas_grid(text: str) -> tuple[int, int]:
    grid = tuple(int(part) for part in text.lower().split("x"))
    if len(grid) != 2 or grid not in CANVAS_GRIDS:
        raise ValueError(
            f"canvas grid must be one of {CANVAS_GRIDS} as COLSxROWS, got {text}"
        )
    return grid  # type: ignore[return-value]


def make_full_grid_position_ids(
    grid: tuple[int, int], device: torch.device | None = None
) -> torch.Tensor:
    """Zero-padding ``image_position_ids [1, 2520, 2]`` for a full canvas.

    Row-major order (y outer, x inner) matching the processor's patchify
    layout; (x, y) coordinate pairs as the model expects.
    """
    cols, rows = grid
    if cols * rows != VISION_NUM_PATCHES:
        raise ValueError(f"grid {grid} does not fill the {VISION_NUM_PATCHES} canvas")
    x = torch.arange(cols, device=device).repeat(rows)
    y = torch.arange(rows, device=device).repeat_interleave(cols)
    return torch.stack([x, y], dim=-1).unsqueeze(0)


class Gemma4VisionEncodeWrapper(nn.Module):
    """Static vision_encode: (pixel_values, image_position_ids) -> [280, 1536].

    Faithful reproduction of ``Gemma4VisionModel.forward`` +
    ``get_image_features``'s ``embed_vision`` call, with exactly one surgery:
    the boolean-index padding strip becomes a reshape (equivalent under the
    zero-padding protocol; proven bitwise by gate0 against the untouched
    original forward).
    """

    def __init__(
        self, vision_tower: Gemma4VisionModel, embed_vision: nn.Module
    ) -> None:
        super().__init__()
        kernel = vision_tower.config.pooling_kernel_size
        output_length = VISION_NUM_PATCHES // (kernel * kernel)
        if output_length != VISION_NUM_SOFT_TOKENS:
            raise ValueError(
                f"canvas/protocol mismatch: 2520 patches pool to {output_length}, "
                f"expected {VISION_NUM_SOFT_TOKENS}"
            )
        self.vision_tower = vision_tower
        self.embed_vision = embed_vision
        self.output_length = output_length

    def forward(
        self, pixel_values: torch.Tensor, image_position_ids: torch.Tensor
    ) -> torch.Tensor:
        tower = self.vision_tower
        padding_positions = (image_position_ids == -1).all(dim=-1)
        inputs_embeds = tower.patch_embedder(
            pixel_values, image_position_ids, padding_positions
        )
        output = tower.encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=~padding_positions,
            pixel_position_ids=image_position_ids,
        )
        hidden_states, _pooler_mask = tower.pooler(
            hidden_states=output.last_hidden_state,
            pixel_position_ids=image_position_ids,
            padding_positions=padding_positions,
            output_length=self.output_length,
        )
        # Surgery (E3): hidden_states[pooler_mask] with an all-True mask is
        # this reshape, bitwise; the unbacked output shape never appears.
        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        if tower.config.standardize:
            hidden_states = (
                hidden_states - tower.std_bias.float()
            ) * tower.std_scale.float()
        hidden_states = hidden_states.to(inputs_embeds.dtype)
        return self.embed_vision(inputs_embeds=hidden_states)


def make_native_position_ids(
    grid: tuple[int, int], device: torch.device | None = None
) -> torch.Tensor:
    """Padded-canvas ``image_position_ids [1, 2520, 2]`` for a native grid.

    The processor's native path resizes aspect-preservingly so the valid
    patch grid is (cols, rows) with cols*rows <= 2520 and both sides
    multiples of the pooling kernel, then pads the tail with (-1, -1).
    Row-major layout (y outer, x inner), matching the processor.
    """
    cols, rows = grid
    if cols * rows > VISION_NUM_PATCHES:
        raise ValueError(f"grid {grid} exceeds the {VISION_NUM_PATCHES} canvas")
    kernel = VISION_POOLING_KERNEL
    if cols % kernel or rows % kernel:
        raise ValueError(f"grid sides must be multiples of {kernel}, got {grid}")
    x = torch.arange(cols, device=device).repeat(rows)
    y = torch.arange(rows, device=device).repeat_interleave(cols)
    valid = torch.stack([x, y], dim=-1)
    pad_count = VISION_NUM_PATCHES - cols * rows
    if pad_count:
        padding = torch.full((pad_count, 2), -1, dtype=valid.dtype, device=device)
        valid = torch.cat([valid, padding], dim=0)
    return valid.unsqueeze(0)


# SUR-SI-4: the boolean-index blanking strip (data-dependent output rows)
# becomes host slot indices + in-graph gather, with K riding the index-input
# length as a dynamic dim — see docs/design/multimodal/single_image.md §2.3.
def compute_slot_indices(image_position_ids: torch.Tensor) -> torch.Tensor:
    """Host-side A2: valid soft-token slot indices for a native padded canvas.

    Reading data host-side is legal; the in-graph strip then becomes a backed
    gather whose output length rides the returned tensor's shape (a declared
    dynamic dim). Protocol invariants (validated across aspect ratios, and
    re-checked here): the native grid tiles the pooling windows exactly, so
    the valid slots are the contiguous prefix [0, K) with
    K = valid_patches // kernel**2, and the text placeholder count equals K.
    """
    if image_position_ids.dim() != 3 or image_position_ids.shape[0] != 1:
        raise ValueError("single-image [1, P, 2] position ids expected")
    ppi = image_position_ids[0]
    valid = ~(ppi == -1).all(dim=-1)
    n_valid = int(valid.sum())
    kernel = VISION_POOLING_KERNEL
    if n_valid == 0 or n_valid % (kernel * kernel) != 0:
        raise ValueError(
            f"valid patch count {n_valid} not poolable by {kernel}x{kernel}"
        )
    cp = ppi.clamp(min=0)
    max_x = int(cp[valid][:, 0].max()) + 1
    max_y = int(cp[valid][:, 1].max()) + 1
    if max_x % kernel or max_y % kernel or max_x * max_y != n_valid:
        raise ValueError(
            f"native grid {max_x}x{max_y} violates the pooling protocol "
            f"(n_valid={n_valid})"
        )
    return torch.arange(n_valid // (kernel * kernel), dtype=torch.long)


class Gemma4DynamicVisionEncodeWrapper(nn.Module):
    """Dynamic-K vision_encode for the native aspect-preserving path.

    (pixel_values [1,2520,768], image_position_ids [1,2520,2],
     slot_indices [K]) -> [K, 1536]

    Same surgery discipline as the fixed-canvas wrapper, but the padding
    strip becomes a backed gather: the host precomputes the valid slot
    indices (``compute_slot_indices``), K rides the slot_indices input
    length as a declared dynamic dim, and the boolean-index unbacked output
    never appears. No image stretching is involved — inputs come from the
    processor's native path (aspect-preserving resize + tail padding).
    """

    def __init__(
        self, vision_tower: Gemma4VisionModel, embed_vision: nn.Module
    ) -> None:
        super().__init__()
        kernel = vision_tower.config.pooling_kernel_size
        output_length = VISION_NUM_PATCHES // (kernel * kernel)
        if output_length != VISION_NUM_SOFT_TOKENS:
            raise ValueError(
                f"canvas/protocol mismatch: 2520 patches pool to {output_length}, "
                f"expected {VISION_NUM_SOFT_TOKENS}"
            )
        self.vision_tower = vision_tower
        self.embed_vision = embed_vision
        self.output_length = output_length

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_position_ids: torch.Tensor,
        slot_indices: torch.Tensor,
    ) -> torch.Tensor:
        tower = self.vision_tower
        padding_positions = (image_position_ids == -1).all(dim=-1)
        inputs_embeds = tower.patch_embedder(
            pixel_values, image_position_ids, padding_positions
        )
        output = tower.encoder(
            inputs_embeds=inputs_embeds,
            attention_mask=~padding_positions,
            pixel_position_ids=image_position_ids,
        )
        hidden_states, _pooler_mask = tower.pooler(
            hidden_states=output.last_hidden_state,
            pixel_position_ids=image_position_ids,
            padding_positions=padding_positions,
            output_length=self.output_length,
        )
        # Surgery (dynamic-K route): valid slots of a native padded canvas
        # are the contiguous prefix [0, K); the host-provided indices turn
        # hidden_states[pooler_mask] into a backed gather, bitwise-equal
        # (gate0) with the output length riding slot_indices' shape.
        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1]).index_select(
            0, slot_indices
        )
        if tower.config.standardize:
            hidden_states = (
                hidden_states - tower.std_bias.float()
            ) * tower.std_scale.float()
        hidden_states = hidden_states.to(inputs_embeds.dtype)
        return self.embed_vision(inputs_embeds=hidden_states)


def _load_vision_state_dicts(model_path: Path) -> tuple[dict, dict]:
    """Split checkpoint tensors into (vision_tower, embed_vision) states.

    E1 (vision half): keep the ``model.vision_tower.*`` /
    ``model.embed_vision.*`` weights that the text-only loader drops
    (``_keys_to_ignore_on_load_missing``); text entries are untouched.
    """
    from safetensors import safe_open

    tower: dict[str, torch.Tensor] = {}
    embedder: dict[str, torch.Tensor] = {}
    for file in sorted(model_path.glob("*.safetensors*")):
        if file.name.endswith(".json"):
            continue
        with safe_open(str(file), framework="pt") as handle:
            for key in handle.keys():
                if key.startswith("model.vision_tower."):
                    tower[key.removeprefix("model.vision_tower.")] = handle.get_tensor(
                        key
                    )
                elif key.startswith("model.embed_vision."):
                    embedder[key.removeprefix("model.embed_vision.")] = (
                        handle.get_tensor(key)
                    )
    if not tower or not embedder:
        raise ValueError(
            f"no model.vision_tower.*/model.embed_vision.* weights under {model_path}"
        )
    return tower, embedder


def _check_load(module: nn.Module, state: dict, label: str) -> None:
    missing, unexpected = module.load_state_dict(state, strict=False)
    # Non-persistent helper buffers (RMSNorm ``ones``, rotary ``inv_freq``)
    # are rebuilt at construction and never appear in checkpoints.
    real_missing = [
        key for key in missing if "inv_freq" not in key and not key.endswith(".ones")
    ]
    if real_missing or unexpected:
        raise ValueError(
            f"{label} weight load mismatch: missing={real_missing} unexpected={unexpected}"
        )


def load_vision_parts(
    model_path: str | Path,
    *,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[Gemma4VisionModel, Gemma4MultimodalEmbedder, object]:
    """Build the two vision-side modules with their real weights (E1)."""
    model_path = Path(model_path)
    config = AutoConfig.from_pretrained(str(model_path))
    vision_config = config.vision_config
    vision_config._attn_implementation = "eager"
    tower = Gemma4VisionModel(vision_config).eval()
    embedder = Gemma4MultimodalEmbedder(config.vision_config, config.text_config).eval()
    tower_state, embedder_state = _load_vision_state_dicts(model_path)
    _check_load(tower, tower_state, "vision_tower")
    _check_load(embedder, embedder_state, "embed_vision")
    return tower.to(dtype), embedder.to(dtype), config
