# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Qwen3.5 multimodal prefill/decode export wrappers (SUR-SI-2, E4/E5)."""

from __future__ import annotations

import torch
from torch import nn

from examples.common.export import copy_cache_states  # noqa: F401
from examples.qwen3_5.model.modeling import Qwen3_5Model


def _set_full_attn_cumlen(cache: nn.Module, layer_types, start: torch.Tensor) -> None:
    for layer_idx, layer_type in enumerate(layer_types):
        if layer_type == "full_attention":
            cache.layers[layer_idx].cumulative_length.copy_(start)


def _run_qwen_prefill(
    model: nn.Module,
    cache: nn.Module,
    layer_types,
    inputs_embeds: torch.Tensor,
    positions: torch.Tensor,
    full_mask: torch.Tensor,
    start: torch.Tensor,
) -> torch.Tensor:
    _set_full_attn_cumlen(cache, layer_types, start)
    logits = model(
        input_ids=None,
        inputs_embeds=inputs_embeds,
        position_ids=positions,
        past_key_values=cache,
        use_cache=True,
        return_dict=True,
        logits_to_keep=1,
        attention_mask={"full_attention": full_mask, "linear_attention": None},
    ).logits
    return logits.select(0, 0).select(0, 0)


class _QwenMmBase(nn.Module):
    def __init__(self, model: nn.Module, cache: nn.Module) -> None:
        super().__init__()
        model.model.prepare_for_inference()
        self.model = model
        self.cache = cache
        self.layer_types = tuple(model.config.layer_types)
        self.hidden = model.get_input_embeddings().weight.shape[1]


# SUR-SI-2: LLaVA-style three-input concat replaces masked_scatter + in-graph assert.
class MmPrefillWrapper(_QwenMmBase):
    def forward(
        self,
        prompt_before: torch.Tensor,
        image_embeds: torch.Tensor,
        prompt_after: torch.Tensor,
        positions: torch.Tensor,
        full_mask: torch.Tensor,
    ) -> torch.Tensor:
        embedding = self.model.get_input_embeddings()
        inputs_embeds = torch.cat(
            [
                embedding(prompt_before),
                image_embeds.unsqueeze(0).to(embedding.weight.dtype),
                embedding(prompt_after),
            ],
            dim=1,
        )
        start = torch.zeros((), dtype=torch.long, device=prompt_before.device)
        return _run_qwen_prefill(
            self.model,
            self.cache,
            self.layer_types,
            inputs_embeds,
            positions,
            full_mask,
            start,
        )


class ScatterMmPrefillWrapper(_QwenMmBase):
    """scatter 动态 N 融合 prefill（多图册 §2.4；单图 = N=1 退化）。"""

    def forward(
        self,
        full_ids: torch.Tensor,
        pos: torch.Tensor,
        image_embeds: torch.Tensor,
        positions: torch.Tensor,
        full_mask: torch.Tensor,
    ) -> torch.Tensor:
        embeds = self.model.get_input_embeddings()(full_ids)
        idx = pos.view(1, -1, 1).expand(1, -1, self.hidden)
        inputs_embeds = embeds.scatter(
            1, idx, image_embeds.unsqueeze(0).to(embeds.dtype)
        )
        start = torch.zeros((), dtype=torch.long, device=full_ids.device)
        return _run_qwen_prefill(
            self.model,
            self.cache,
            self.layer_types,
            inputs_embeds,
            positions,
            full_mask,
            start,
        )


class MmDecodeWrapper(_QwenMmBase):
    def forward(
        self,
        input_ids: torch.Tensor,
        cache_position: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        _set_full_attn_cumlen(self.cache, self.layer_types, cache_position[0])
        logits = self.model(
            input_ids=input_ids,
            position_ids=positions,
            past_key_values=self.cache,
            use_cache=True,
            return_dict=True,
            logits_to_keep=1,
        ).logits
        return logits.select(0, 0).select(0, 0)


def make_position_calculator(config) -> Qwen3_5Model:
    """Host-side M-RoPE calculator (A2 pattern, no weights allocated)."""
    calculator = Qwen3_5Model.__new__(Qwen3_5Model)
    calculator.config = config
    return calculator


def compute_prefill_positions(
    calculator: Qwen3_5Model,
    full_ids: torch.Tensor,
    mm_token_type_ids: torch.Tensor,
    grid_thw: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return calculator.get_rope_index(
        full_ids,
        mm_token_type_ids=mm_token_type_ids,
        image_grid_thw=grid_thw,
    )


def compute_decode_positions(deltas: torch.Tensor, past_len: int) -> torch.Tensor:
    """Incremental 3D position ids: ``arange(past, past+1).expand(3, B, 1) + deltas``."""
    return (past_len + deltas.reshape(1, 1, 1)).expand(3, 1, 1).contiguous()


def masked_scatter_prefill_reference(
    model: nn.Module,
    cache: nn.Module,
    full_ids: torch.Tensor,
    image_embeds: torch.Tensor,
    cache_position: torch.Tensor,
    positions: torch.Tensor,
    full_mask: torch.Tensor,
    image_token_id: int,
) -> torch.Tensor:
    """Eager-only equivalence reference: original HF masked_scatter fusion."""
    inputs_embeds = model.get_input_embeddings()(full_ids)
    mask = (full_ids == image_token_id).unsqueeze(-1).expand_as(inputs_embeds)
    inputs_embeds = inputs_embeds.masked_scatter(
        mask, image_embeds.to(inputs_embeds.dtype)
    )
    return _run_qwen_prefill(
        model,
        cache,
        tuple(model.config.layer_types),
        inputs_embeds,
        positions,
        full_mask,
        cache_position[0],
    )


def load_qwen_text_model(model_path, dtype: torch.dtype, device: torch.device):
    """Load Qwen3.5 text causal LM in eval/no-grad eager mode."""
    from examples.auto import AutoModelForCausalLM

    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
            local_files_only=True,
            low_cpu_mem_usage=True,
            strict=True,
            attn_implementation="eager",
        )
        .to(device)
        .eval()
    )
    model.requires_grad_(False)
    return model
