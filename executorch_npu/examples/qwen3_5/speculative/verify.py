# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify a contiguous Qwen3.5 token block and retain each possible GDN state."""

import torch
import torch.nn.functional as F
from torch import nn

from examples.common.speculative.tensors import Scratch, VerificationCache


class BlockGDN(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention

    def _convolve(self, raw, initial):
        attention = self.attention
        width = initial.shape[-1]
        # Row t needs the W convolution inputs ending at t, including history.
        history = torch.cat((initial.transpose(1, 2), raw), dim=1).squeeze(0)
        windows = torch.arange(width, device=raw.device) + 1
        windows = windows + torch.arange(raw.shape[1], device=raw.device)[:, None]
        states = (
            history.index_select(0, windows.flatten())
            .reshape(raw.shape[1], width, attention.conv_dim)
            .transpose(1, 2)
        )
        bias = attention.conv1d.bias
        values = F.conv1d(
            states.float(),
            attention.conv1d.weight.float(),
            None if bias is None else bias.float(),
            groups=attention.conv_dim,
        )
        return F.silu(values.to(raw.dtype)).reshape(1, raw.shape[1], -1), states

    def _recurrent(self, tensors, initial):
        # CANN's single-token GDN returns the exact snapshot needed if a later
        # proposal is rejected. The projections, norm and MLP remain batched.
        query, key, value, g, beta = tensors
        outputs, states = [], []
        state = initial
        for row in range(query.shape[1]):
            step = slice(row, row + 1)
            output, state = self.attention.recurrent_gated_delta_rule(
                query[:, step],
                key[:, step],
                value[:, step],
                g=g[:, step],
                beta=beta[:, step],
                initial_state=state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            outputs.append(output)
            states.append(state)
        return torch.cat(outputs, dim=1), torch.cat(states, dim=0)

    def forward(self, hidden, conv, recurrent):
        attention = self.attention
        qkv, z = attention.in_proj_qkvz(hidden).split(
            (attention.conv_dim, attention.value_dim), dim=-1
        )
        b, a = attention.in_proj_ba(hidden).chunk(2, dim=-1)
        qkv, conv_states = self._convolve(qkv, conv)
        q, k, v = qkv.split(
            (attention.key_dim, attention.key_dim, attention.value_dim), dim=-1
        )
        shape = (1, hidden.shape[1], -1, attention.head_k_dim)
        q, k = q.reshape(shape), k.reshape(shape)
        v = v.reshape(1, hidden.shape[1], -1, attention.head_v_dim)
        groups = attention.num_v_heads // attention.num_k_heads
        q, k = q.repeat_interleave(groups, dim=2), k.repeat_interleave(groups, dim=2)
        g = -attention.A_log.float().exp() * F.softplus(a.float() + attention.dt_bias)
        output, states = self._recurrent((q, k, v, g, b.sigmoid()), recurrent)
        output = attention.norm(
            output.reshape(-1, attention.head_v_dim),
            z.reshape(-1, attention.head_v_dim),
        )
        return (
            attention.out_proj(output.reshape(1, hidden.shape[1], -1)),
            conv_states,
            states,
        )


class QwenBlockVerifier(nn.Module):
    def __init__(self, model, projector, specs, width):
        super().__init__()
        import torch_npu

        self.model = model
        self.add_rms_norm = torch_npu.npu_add_rms_norm
        self.context_projector = projector
        self.specs = specs
        self.scratch = Scratch(specs, width, next(model.parameters()))
        self.gdn = nn.ModuleDict(
            {
                str(i): BlockGDN(layer.linear_attn)
                for i, layer in enumerate(model.model.layers)
                if hasattr(layer, "linear_attn")
            }
        )

    def _layer(self, index, hidden, rope, attention):
        cache, mask = attention
        layer = self.model.model.layers[index]
        residual = hidden
        normalized = layer.input_layernorm(hidden)
        if str(index) in self.gdn:
            conv, recurrent = f"conv_{index}", f"recurrent_{index}"
            mixed, cache.updates[conv], cache.updates[recurrent] = self.gdn[str(index)](
                normalized, cache.states[conv], cache.states[recurrent]
            )
        else:
            mixed, _ = layer.self_attn(normalized, rope, mask, cache)
        normalized, _, residual = self.add_rms_norm(
            residual,
            mixed,
            1.0 + layer.post_attention_layernorm.weight,
            layer.post_attention_layernorm.eps,
        )
        return residual + layer.mlp(normalized)

    def forward(self, control, states):
        tokens, positions, slots, _parents, valid_rows, full_mask, _sliding = control
        cache = VerificationCache(self.specs, states, slots, positions, valid_rows)
        hidden = self.model.model.embed_tokens(tokens)
        rope = self.model.model.rotary_emb(
            hidden, positions.reshape(1, 1, -1).expand(3, 1, -1)
        )
        auxiliary = {}
        feature_layers = self.context_projector.settings.feature_layers
        for index in range(len(self.model.model.layers)):
            hidden = self._layer(index, hidden, rope, (cache, full_mask))
            if index in feature_layers:
                auxiliary[index] = hidden
        cache.updates.update(
            self.context_projector.project_context(
                [auxiliary[i] for i in feature_layers], positions
            )
        )
        for spec in self.specs:
            self.scratch.store(spec, cache.updates[spec.name])
        return self.model.lm_head(self.model.model.norm(hidden)).argmax(-1).reshape(-1)
