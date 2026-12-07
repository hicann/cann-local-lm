# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify a contiguous Gemma4 block and stage target and DFlash context KV."""

from torch import nn

from examples.common.speculative.tensors import Scratch, VerificationCache


class GemmaBlockVerifier(nn.Module):
    def __init__(self, model, projector, specs, width):
        super().__init__()
        self.model = model
        self.context_projector = projector
        self.specs = specs
        self.scratch = Scratch(specs, width, next(model.parameters()))

    def forward(self, control, states):
        tokens, positions, slots, _parents, valid_rows, full_mask, sliding_mask = (
            control
        )
        cache = VerificationCache(self.specs, states, slots, positions, valid_rows)
        outputs = self.model.model(
            input_ids=tokens,
            position_ids=positions.unsqueeze(0),
            past_key_values=cache,
            use_cache=True,
            attention_mask={
                "full_attention": full_mask,
                "sliding_attention": sliding_mask,
            },
            auxiliary_layer_ids=self.context_projector.settings.feature_layers,
        )
        cache.updates.update(
            self.context_projector.project_context(outputs.hidden_states, positions)
        )
        for spec in self.specs:
            self.scratch.store(spec, cache.updates[spec.name])
        logits = self.model.lm_head(outputs.last_hidden_state)
        cap = self.model.config.final_logit_softcapping
        if cap is not None:
            logits = (logits / cap).tanh() * cap
        return logits.argmax(-1).reshape(-1)
