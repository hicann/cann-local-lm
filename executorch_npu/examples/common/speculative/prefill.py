# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Initialize target and DFlash context state from the full prompt."""

import torch
import torch_npu
from torch import nn

from examples.common.speculative.tensors import target_specs


class StateBuffers(nn.Module):
    def __init__(self, specs, parameter, cache):
        super().__init__()
        self.cache_bindings = []
        for spec in specs:
            value = None
            if not spec.name.startswith("dflash_"):
                parts = spec.name.split("_")
                index = int(parts[1])
                name = (
                    ("keys" if parts[2] == "k" else "values")
                    if parts[0] == "kv"
                    else parts[0] + "_state_0"
                )
                self.cache_bindings.append((spec.name, index, name))
                # The ordinary cache already allocated and zeroed this state.
                # Transfer it to the owner used in the exported contract.
                value = cache.layers[index]._buffers.pop(name, None)
            if value is None or value.shape != spec.shape:
                value = parameter.new_zeros(spec.shape)
            else:
                value = value.to(parameter)
            self.register_buffer(spec.name, value)


class TargetPrefill(nn.Module):
    def __init__(self, model, capacity, context_projector):
        super().__init__()
        self.model = model
        self.qwen = model.config.model_type == "qwen3_5_text"
        parameter = next(model.parameters())
        if self.qwen:
            from examples.qwen3_5.export.adapter import create_cache

            model.model.prepare_for_inference()
        else:
            from examples.gemma4.export.adapter import create_cache

            model.model.rotary_emb.prepare_cache(
                capacity, parameter.device, parameter.dtype
            )
        self.specs = target_specs(model.model, capacity)
        self.context_projector = context_projector
        self.specs.extend(context_projector.context_specs(capacity))
        cache = create_cache(
            model.config,
            max_seq_len=capacity,
            device=parameter.device,
            dtype=parameter.dtype,
        )
        self.target = StateBuffers(self.specs, parameter, cache)
        self.cache = cache
        self._bind_cache()

    def _hidden(self, control):
        tokens, positions, full_mask, sliding_mask = control
        for layer in self.cache.layers:
            if hasattr(layer, "cumulative_length"):
                layer.cumulative_length.copy_(positions[0])
        if self.qwen:
            rope_positions = positions.reshape(1, 1, -1).expand(3, 1, -1)
            masks = {"full_attention": full_mask, "linear_attention": None}
        else:
            rope_positions = positions.unsqueeze(0)
            masks = {"full_attention": full_mask, "sliding_attention": sliding_mask}
        return self.model.model(
            input_ids=tokens,
            position_ids=rope_positions,
            past_key_values=self.cache,
            use_cache=True,
            return_dict=True,
            attention_mask=masks,
            auxiliary_layer_ids=self.context_projector.settings.feature_layers,
        )

    def _bind_cache(self):
        # Target buffers are the sole registered owners. Rebind cache views on
        # every call so export sees its substituted inputs, not constructor-time
        # tensors. Separate copied buffers fail when TorchAir removes aliases.
        for state, index, name in self.target.cache_bindings:
            setattr(self.cache.layers[index], name, getattr(self.target, state))

    def _store_context(self, features, positions):
        updates = self.context_projector.project_context(features, positions)
        for name, value in updates.items():
            destination = getattr(self.target, name)
            if destination.device.type == "cpu" and not torch.compiler.is_compiling():
                destination.index_copy_(2, positions, value)
            else:
                # Prefill positions are contiguous, as in the target KV cache.
                # Expanding indices to a dynamic K/V shape miscompiles in CANN
                # 9.2 and also materializes an unnecessary elementwise index.
                torch_npu.scatter_update_(destination, positions[:1], value, 2)

    def forward(self, control, states):
        self._bind_cache()
        outputs = self._hidden(control)
        hidden = outputs.last_hidden_state
        self._store_context(outputs.hidden_states, control[1])
        logits = self.model.lm_head(hidden[:, -1:])
        cap = getattr(self.model.config, "final_logit_softcapping", None)
        if cap is not None:
            logits = (logits / cap).tanh() * cap
        return logits.argmax(-1).reshape(-1)
