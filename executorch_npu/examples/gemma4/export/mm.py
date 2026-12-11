# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Gemma4 multimodal prefill/decode export wrappers (SUR-SI-2, SUR-SI-5, E4)."""

from __future__ import annotations

import torch
from torch import nn

from examples.common.export import copy_cache_states  # noqa: F401


def _run_gemma4_prefill(
    model: nn.Module,
    cache: nn.Module,
    layer_types,
    inputs_embeds: torch.Tensor,
    ple_ids: torch.Tensor,
    positions: torch.Tensor,
    sliding_mask: torch.Tensor,
    full_mask: torch.Tensor,
) -> torch.Tensor:
    start = torch.zeros((), dtype=torch.long, device=ple_ids.device)
    for layer_cache in cache.layers:
        layer_cache.cumulative_length.copy_(start)
    per_layer_inputs = model.model.get_per_layer_inputs(ple_ids, None)
    attention_mask = {
        lt: sliding_mask if lt == "sliding_attention" else full_mask
        for lt in layer_types
    }
    logits = model(
        input_ids=None,
        inputs_embeds=inputs_embeds,
        per_layer_inputs=per_layer_inputs,
        position_ids=positions,
        past_key_values=cache,
        use_cache=True,
        return_dict=True,
        logits_to_keep=1,
        attention_mask=attention_mask,
    ).logits
    return logits.select(0, 0).select(0, 0)


class _Gemma4PrefillBase(nn.Module):
    def __init__(self, model: nn.Module, cache: nn.Module) -> None:
        super().__init__()
        parameter = next(model.parameters())
        model.model.rotary_emb.prepare_cache(
            cache.layers[0].max_cache_len, parameter.device, parameter.dtype
        )
        self.model = model
        self.cache = cache
        text_config = model.config.get_text_config(decoder=True)
        self.layer_types = sorted(set(text_config.layer_types))
        self.hidden = model.get_input_embeddings().weight.shape[1]


# SUR-SI-2: concat fusion replaces masked_scatter + in-graph assertion.
# SUR-SI-5: image_ids (per-slot lookup ids for PLE) are host-built as an
# explicit input instead of the official full-vocab embedding inversion.
class Gemma4MmPrefillWrapper(_Gemma4PrefillBase):
    def forward(
        self,
        prompt_before: torch.Tensor,
        image_embeds: torch.Tensor,
        prompt_after: torch.Tensor,
        positions: torch.Tensor,
        sliding_mask: torch.Tensor,
        full_mask: torch.Tensor,
        image_ids: torch.Tensor,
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
        full_ids = torch.cat([prompt_before, image_ids, prompt_after], dim=1)
        return _run_gemma4_prefill(
            self.model,
            self.cache,
            self.layer_types,
            inputs_embeds,
            full_ids,
            positions,
            sliding_mask,
            full_mask,
        )


class Gemma4ScatterPrefillWrapper(_Gemma4PrefillBase):
    """scatter 动态 N 融合 prefill（多图册 §2.4；单图 = N=1 退化）。"""

    def forward(self, full_ids, pos, image_embeds, positions, sliding_mask, full_mask):
        embeds = self.model.get_input_embeddings()(full_ids)
        idx = pos.view(1, -1, 1).expand(1, -1, self.hidden)
        inputs_embeds = embeds.scatter(
            1, idx, image_embeds.unsqueeze(0).to(embeds.dtype)
        )
        return _run_gemma4_prefill(
            self.model,
            self.cache,
            self.layer_types,
            inputs_embeds,
            full_ids,
            positions,
            sliding_mask,
            full_mask,
        )


def masked_scatter_prefill_reference(
    model: nn.Module,
    cache: nn.Module,
    full_ids: torch.Tensor,
    image_embeds: torch.Tensor,
    positions: torch.Tensor,
    sliding_mask: torch.Tensor,
    full_mask: torch.Tensor,
    image_token_id: int,
    pad_token_id: int,
    layer_types,
) -> torch.Tensor:
    """Eager-only equivalence reference: original HF masked_scatter fusion."""
    image_mask = full_ids == image_token_id
    llm_input_ids = torch.where(
        image_mask, torch.full_like(full_ids, pad_token_id), full_ids
    )
    inputs_embeds = model.get_input_embeddings()(llm_input_ids)
    inputs_embeds = inputs_embeds.masked_scatter(
        image_mask.unsqueeze(-1).expand_as(inputs_embeds),
        image_embeds.to(inputs_embeds.dtype),
    )
    return _run_gemma4_prefill(
        model,
        cache,
        layer_types,
        inputs_embeds,
        llm_input_ids,
        positions,
        sliding_mask,
        full_mask,
    )
