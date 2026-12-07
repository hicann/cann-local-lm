# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Static DFlash/DFlash2 networks with committed target-context K/V.

Checkpoint names follow Qwen DFlash and speculators DFlash2. No checkpoint
Python code is executed. Draft block K/V are invocation-local; only target
feature projections become persistent context through the accepted path.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from .tensors import StateSpec
from .weights import load_weights


@dataclass(frozen=True)
class DFlashSettings:
    network: dict
    block_size: int
    mask_token_id: int
    feature_layers: tuple[int, ...]
    variant: dict


def read_dflash_settings(path: Path, target) -> DFlashSettings:
    """Read the block draft layout for the target type supported by its adapter."""
    raw = json.loads((path / "config.json").read_text())
    second = raw.get("speculators_model_type") == "dflash2"
    if not second and "dflash_config" not in raw:
        raise ValueError("expected a DFlash or DFlash2 draft checkpoint")
    network = raw["transformer_layer_config"] if second else raw
    draft = raw if second else raw.get("dflash_config", {})
    feature_ids = (
        raw["aux_hidden_state_layer_ids"] if second else draft["target_layer_ids"]
    )
    if not isinstance(feature_ids, list) or any(
        type(i) is not int for i in feature_ids
    ):
        raise ValueError("invalid DFlash target feature layers")
    layers = tuple(i - 1 for i in feature_ids) if second else tuple(feature_ids)
    block = draft.get("block_size", raw.get("block_size"))
    mask = draft.get("mask_token_id")
    expected = "gemma4_text" if second else "qwen3_5_text"
    if target.model_type != expected:
        raise ValueError(f"draft checkpoint requires target type {expected}")
    if (
        network["hidden_size"] != target.hidden_size
        or network["vocab_size"] != target.vocab_size
    ):
        raise ValueError("DFlash hidden size/vocabulary differs from target")
    if (
        raw.get("num_target_layers", target.num_hidden_layers)
        != target.num_hidden_layers
    ):
        raise ValueError("DFlash target layer count differs from target")
    if (
        not layers
        or len(set(layers)) != len(layers)
        or any(i < 0 or i >= target.num_hidden_layers for i in layers)
    ):
        raise ValueError("invalid DFlash target feature layers")
    if (
        type(block) is not int
        or block < 2
        or type(mask) is not int
        or not 0 <= mask < target.vocab_size
    ):
        raise ValueError("invalid DFlash block size or mask token")
    if raw.get("sample_from_anchor", False):
        raise ValueError("this adapter predicts candidates at masked positions")
    _validate_network(network, raw)
    network = dict(network, causal_layers=_causal_layers(network, draft, second))
    return DFlashSettings(network, block, mask, layers, raw if second else {})


def _causal_layers(network, draft, second):
    causal = network.get("is_causal")
    if causal is None:
        causal = draft.get("causal", draft.get("causal_head"))
    if second:
        causal = not draft.get("sliding_window_non_causal", True)
    # Qwen mixed-attention checkpoints use causal sliding layers and
    # bidirectional full layers unless they specify a policy explicitly.
    return [
        causal if causal is not None else kind == "sliding_attention"
        for kind in network["layer_types"]
    ]


def _validate_network(network, raw):
    if (
        network.get("model_type", "qwen3") != "qwen3"
        or network.get("hidden_act", "silu") != "silu"
    ):
        raise ValueError("unsupported DFlash transformer architecture")
    rope = network.get("rope_parameters") or network.get("rope_scaling") or {}
    if rope.get("rope_type", "default") != "default":
        raise ValueError("DFlash requires unscaled rotary embeddings")
    if any(
        kind not in ("full_attention", "sliding_attention")
        for kind in network["layer_types"]
    ):
        raise ValueError("unsupported DFlash attention type")
    if len(network["layer_types"]) != network["num_hidden_layers"]:
        raise ValueError("DFlash layer type count differs from layer count")
    window = network.get("sliding_window")
    if "sliding_attention" in network["layer_types"] and (
        type(window) is not int or window < 1
    ):
        raise ValueError("DFlash sliding attention requires a positive window")
    if (
        min(
            network["num_attention_heads"],
            network["num_key_value_heads"],
            network["head_dim"],
        )
        < 1
        or network["num_attention_heads"] % network["num_key_value_heads"]
        or network["head_dim"] % 2
    ):
        raise ValueError("invalid DFlash attention head layout")
    if raw.get("draft_vocab_size", network["vocab_size"]) != network["vocab_size"]:
        raise ValueError("DFlash vocabulary remapping is not supported")
    if raw.get("target_hidden_size") not in (None, network["hidden_size"]):
        raise ValueError("DFlash target feature dimension differs from checkpoint")


class RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, value):
        normalized = value.float() * torch.rsqrt(
            value.float().square().mean(-1, keepdim=True) + self.eps
        )
        return self.weight * normalized.to(value.dtype)


def rotary(value, positions, theta):
    width = value.shape[-1]
    inv = theta ** (-torch.arange(0, width, 2, device=value.device).float() / width)
    angles = positions.float()[:, None] * inv[None, :]
    angles = torch.cat((angles, angles), dim=-1)[None, None]
    first, second = value.chunk(2, dim=-1)
    return value * angles.cos().to(value.dtype) + torch.cat(
        (-second, first), -1
    ) * angles.sin().to(value.dtype)


class DynamicConvolution(nn.Module):
    def __init__(self, hidden, variant):
        super().__init__()
        self.taps = variant["conv_kernel_size"]
        self.group_size = variant["conv_group_size"]
        if self.group_size < 1 or hidden % self.group_size or self.taps < 1:
            raise ValueError("invalid DFlash2 convolution layout")
        self.groups = hidden // self.group_size
        self.base_kernel = nn.Parameter(torch.zeros(2, self.taps, hidden))
        self.kernel_projection = nn.Linear(
            hidden, 2 * self.taps * self.groups, bias=False
        )

    def convolve(self, hidden, delta, side):
        count = hidden.shape[1]
        grouped = hidden.reshape(1, count, self.groups, self.group_size)
        base = self.base_kernel[side].reshape(
            1, 1, self.taps, self.groups, self.group_size
        )
        coefficients = base + delta.unsqueeze(-1)
        result = coefficients[:, :, 0] * grouped
        for tap in range(1, min(self.taps, count)):
            shifted = F.pad(grouped[:, :-tap], (0, 0, 0, 0, tap, 0))
            result = result + coefficients[:, :, tap] * shifted
        return result.flatten(-2)

    def prepare(self, hidden):
        delta = self.kernel_projection(hidden).reshape(
            1, hidden.shape[1], 2, self.taps, self.groups
        )
        return self.convolve(hidden, delta[:, :, 0], 0), delta[:, :, 1]


class DFlashAttention(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.config = SimpleNamespace(**config)
        self.head_dim = config["head_dim"]
        self.heads, self.kv_heads = (
            config["num_attention_heads"],
            config["num_key_value_heads"],
        )
        self.scaling = self.head_dim**-0.5
        self.causal = config.get(
            "causal_layers", (False,) * config["num_hidden_layers"]
        )[index]
        self.theta = config.get("rope_parameters", {}).get(
            "rope_theta", config.get("rope_theta", 10000.0)
        )
        self.window = (
            config.get("sliding_window")
            if config["layer_types"][index] == "sliding_attention"
            else None
        )
        hidden, bias = config["hidden_size"], config.get("attention_bias", False)
        for name, width in (
            ("q_proj", self.heads * self.head_dim),
            ("k_proj", self.kv_heads * self.head_dim),
            ("v_proj", self.kv_heads * self.head_dim),
        ):
            setattr(self, name, nn.Linear(hidden, width, bias=bias))
        self.o_proj = nn.Linear(self.heads * self.head_dim, hidden, bias=bias)
        self.q_norm = RMSNorm(self.head_dim, config["rms_norm_eps"])
        self.k_norm = RMSNorm(self.head_dim, config["rms_norm_eps"])
        self.fused = True

    def project_context(self, hidden, positions):
        shape = (1, hidden.shape[1], self.kv_heads, self.head_dim)
        key = self.k_norm(self.k_proj(hidden).reshape(shape)).transpose(1, 2)
        value = self.v_proj(hidden).reshape(shape).transpose(1, 2)
        return rotary(key, positions, self.theta), value

    def forward(self, hidden, positions, context):
        key, value = self.project_context(hidden, positions)
        query = self.q_norm(
            self.q_proj(hidden).reshape(1, hidden.shape[1], self.heads, self.head_dim)
        ).transpose(1, 2)
        query = rotary(query, positions, self.theta)
        keys = torch.cat((context[0], key), dim=2)
        values = torch.cat((context[1], value), dim=2)
        columns = torch.arange(context[0].shape[2], device=hidden.device)
        visible = columns[None, :] < positions[0]
        if self.window:
            visible = visible & (columns[None, :] > positions[:, None] - self.window)
        visible = visible.expand(positions.shape[0], -1)
        distance = positions[:, None] - positions[None, :]
        block_visible = (
            distance >= 0
            if self.causal
            else torch.ones_like(distance, dtype=torch.bool)
        )
        if self.window:
            block_visible = block_visible & (distance.abs() < self.window)
        mask = torch.cat((visible, block_visible), -1)[None, None]
        if self.fused and (
            torch.compiler.is_compiling() or hidden.device.type == "npu"
        ):
            from examples.qwen3_5.model.modeling import fused_attention

            length = positions.new_full((1,), keys.shape[2])
            output = fused_attention(self, query, keys, values, mask, length)[0]
        else:
            output = F.scaled_dot_product_attention(
                query, keys, values, mask, enable_gqa=True
            ).transpose(1, 2)
        return self.o_proj(output.reshape(1, hidden.shape[1], -1))


class DFlashMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden, inner = config["hidden_size"], config["intermediate_size"]
        self.gate_proj = nn.Linear(hidden, inner, bias=False)
        self.up_proj = nn.Linear(hidden, inner, bias=False)
        self.down_proj = nn.Linear(inner, hidden, bias=False)

    def forward(self, hidden):
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class DFlashLayer(nn.Module):
    def __init__(self, settings, index):
        super().__init__()
        config = settings.network
        self.input_layernorm = RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.post_attention_layernorm = RMSNorm(
            config["hidden_size"], config["rms_norm_eps"]
        )
        self.self_attn = DFlashAttention(config, index)
        self.mlp = DFlashMLP(config)
        if settings.variant:
            self.attention_conv = DynamicConvolution(
                config["hidden_size"], settings.variant
            )
            self.mlp_conv = DynamicConvolution(config["hidden_size"], settings.variant)

    def forward(self, hidden, positions, context):
        value = self.input_layernorm(hidden)
        if hasattr(self, "attention_conv"):
            value, delta = self.attention_conv.prepare(value)
        value = self.self_attn(value, positions, context)
        if hasattr(self, "attention_conv"):
            value = self.attention_conv.convolve(value, delta, 1)
        hidden = hidden + value
        value = self.post_attention_layernorm(hidden)
        if hasattr(self, "mlp_conv"):
            value, delta = self.mlp_conv.prepare(value)
        value = self.mlp(value)
        if hasattr(self, "mlp_conv"):
            value = self.mlp_conv.convolve(value, delta, 1)
        return hidden + value


class CandidateSelector(nn.Module):
    def __init__(self, settings):
        super().__init__()
        config, variant = settings.network, settings.variant
        rank = variant["selector_rank"]
        self.top_k = variant["selector_top_k"]
        if rank < 1 or not 1 <= self.top_k <= config["vocab_size"]:
            raise ValueError("invalid DFlash2 candidate selector dimensions")
        self.predecessor_codebook = nn.Parameter(
            torch.zeros(config["vocab_size"], rank)
        )
        self.successor_codebook = nn.Parameter(torch.zeros(config["vocab_size"], rank))
        self.hidden_projection = nn.Linear(config["hidden_size"], rank, bias=False)

    def forward(self, logits, hidden, root):
        unary, ids = logits.float().topk(self.top_k, dim=-1)
        projected = self.hidden_projection(hidden).float()
        previous = root.reshape(1)
        result = []
        for index in range(hidden.shape[1]):
            predecessor = self.predecessor_codebook[previous].float()
            successor = self.successor_codebook[ids[:, index]].float()
            scores = unary[:, index] + (
                predecessor[:, None] * successor * projected[:, index, None]
            ).sum(-1)
            previous = (
                ids[:, index].gather(-1, scores.argmax(-1, keepdim=True)).reshape(1)
            )
            result.append(previous)
        return torch.cat(result)


class DFlashNetwork(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        config = settings.network
        hidden = config["hidden_size"]
        self.fc = nn.Linear(len(settings.feature_layers) * hidden, hidden, bias=False)
        self.hidden_norm = RMSNorm(hidden, config["rms_norm_eps"])
        self.norm = RMSNorm(hidden, config["rms_norm_eps"])
        self.layers = nn.ModuleList(
            DFlashLayer(settings, i) for i in range(config["num_hidden_layers"])
        )
        if settings.variant:
            self.candidate_selector = CandidateSelector(settings)

    def project_context(self, features, positions):
        hidden = self.hidden_norm(self.fc(torch.cat(features, dim=-1)))
        updates = {}
        for index, layer in enumerate(self.layers):
            keys, values = layer.self_attn.project_context(hidden, positions)
            updates[f"dflash_{index}_k"], updates[f"dflash_{index}_v"] = keys, values
        return updates

    def context_specs(self, capacity):
        config = self.settings.network
        shape = (1, config["num_key_value_heads"], capacity, config["head_dim"])
        return [
            StateSpec(f"dflash_{index}_{kind}", shape, 2, True)
            for index in range(len(self.layers))
            for kind in ("k", "v")
        ]


class DFlashBlock(nn.Module):
    def __init__(self, target, checkpoint, settings):
        super().__init__()
        self.network = DFlashNetwork(settings)
        self.network.load_state_dict(load_weights(checkpoint), strict=True)
        parameter = next(target.parameters())
        self.network.to(device=parameter.device, dtype=parameter.dtype)
        self.embedding, self.head = target.model.embed_tokens, target.lm_head
        self.embedding_scale = settings.variant.get("input_embedding_scale", 1.0)
        self.output_scale = settings.variant.get("output_multiplier", 1.0)
        self.cap = settings.variant.get("final_logit_softcapping")

    def forward(self, control, states):
        tokens, positions = control
        # DFlash borrows the embedding table. Gemma's target forward applies
        # an additional sqrt(hidden_size) scale specific to its own decoder.
        hidden = F.embedding(tokens, self.embedding.weight)
        if self.embedding_scale != 1:
            hidden = hidden * self.embedding_scale
        for index, layer in enumerate(self.network.layers):
            hidden = layer(hidden, positions, states[index * 2 : index * 2 + 2])
        hidden = self.network.norm(hidden)[:, 1:]
        logits = self.head(hidden)
        if hasattr(self.network, "candidate_selector"):
            logits = logits.float() * self.output_scale
            if self.cap:
                logits = (logits / self.cap).tanh() * self.cap
            return self.network.candidate_selector(logits, hidden, tokens[:, 0])
        return logits.argmax(-1).reshape(-1)
