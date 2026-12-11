# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Gemma4 audio_encode export module (REQ-MM-03).

Fixed-window audio encoding as the fourth joint-compiled method:

- Host protocol: waveform -> official feature extractor -> fixed 750-frame
  mel window ``input_features [1,750,128]`` + frame mask; long audio is
  split into windows host-side and the SAME method is invoked per window
  (features concatenated outside the graph). K_a (valid soft tokens) is the
  only dynamic dim, carried by the ``slot_indices`` input length.
- Surgeries (SUR-AU-1..5; 1-4 gated bitwise/cosine vs the original tower,
  5 additionally gated vs the official stock tower):
  SUR-AU-1 bool-index strip -> host slot_indices + in-graph gather;
  SUR-AU-2 unfold sliding window -> static index_select (constant tables
  under the fixed window); SUR-AU-3 blocked 5-D attention matmuls ->
  (B,H,C)-folded 3-D bmm; SUR-AU-4 depthwise causal conv1d -> K
  shifted-slice multiply-accumulate (GE mis-lowers groups==channels conv,
  measured cosine 0.033); SUR-AU-5 blocked-mask semantics -> force the
  official sdpa dispatch pattern, represent additively, consume via
  ``attn + mask`` (the eager/sdpa masking_utils dispatches build different
  allowed-position sets and the stock consumer assumes bool semantics;
  see docs/design/multimodal/audio.md §2.3 row 5).
- The blocked chunked-attention mask is HOST-BUILT (official masking utils
  run eagerly host-side; under the fixed window it is a constant buffer).

Design ref: docs/design/multimodal/audio.md (SUR-AU-1..5 surgery table,
fixed-window protocol, G0a/G0b equivalence gates).
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


# 定长窗协议常量（官方 processor 契约：7.5s 窗、128 mel 帧、4 帧/软 token）
AUDIO_FRAMES = 750
AUDIO_MEL = 128
AUDIO_KA_MAX = (AUDIO_FRAMES + 3) // 4  # 188：满窗有效软 token 数上界


class AudioEncodeWrapper(nn.Module):
    """audio_encode: (input_features, input_features_mask, slot_indices)
    -> [K_a, text_hidden]. Bool-index strip -> host-indexed gather.
    The blocked chunked mask is a constant BUFFER (fixed 750-frame window,
    full audio => mask invariant): avoids a 5-D runtime input, which GE
    input-format handling is suspected to scramble (spike bisection)."""

    def __init__(
        self, tower: nn.Module, embedder: nn.Module, audio_mask: torch.Tensor
    ) -> None:
        super().__init__()
        self.tower = tower
        self.embedder = embedder
        self.register_buffer("audio_mask", audio_mask, persistent=False)

    def forward(self, input_features, input_features_mask, slot_indices):
        audio_mask = self.audio_mask
        # Faithful replication of Gemma4AudioModel.forward (bypassing the
        # decorated forward, same discipline as the vision wrapper), with two
        # surgeries: (1) bool-index strip -> host-indexed gather; (2) the
        # blocked chunked-attention mask is HOST-BUILT and passed in — the
        # masking_utils and_mask_function path leaks higher-order tracing
        # artifacts (lazy_load_decompositions/_vmap_increment_nesting) into
        # the exported graph, which PT2 serialization rejects.
        tower = self.tower
        attention_mask = audio_mask
        hidden_states, _output_mask = tower.subsample_conv_projection(
            input_features, input_features_mask
        )
        position_embeddings = tower.rel_pos_enc(hidden_states)
        for encoder_layer in tower.layers[: tower.config.num_hidden_layers]:
            hidden_states = encoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_embeddings=position_embeddings,
            )
        hidden_states = tower.output_proj(hidden_states)
        hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        hidden = hidden.index_select(0, slot_indices)
        return self.embedder(inputs_embeds=hidden)


def load_audio_parts(model_path, dtype):
    from safetensors import safe_open

    from examples.auto.configuration_auto import AutoConfig
    from examples.gemma4.model.modeling import (
        Gemma4AudioModel,
        Gemma4MultimodalEmbedder,
    )

    config = AutoConfig.from_pretrained(model_path)
    acfg = config.audio_config
    acfg._attn_implementation = "eager"
    tower = Gemma4AudioModel(acfg).eval()
    embedder = Gemma4MultimodalEmbedder(config.audio_config, config.text_config).eval()
    tower_state, emb_state = {}, {}
    for file in sorted(Path(model_path).glob("*.safetensors*")):
        if file.name.endswith(".json"):
            continue
        with safe_open(str(file), framework="pt") as handle:
            for key in handle.keys():
                if key.startswith("model.audio_tower."):
                    tower_state[key.removeprefix("model.audio_tower.")] = (
                        handle.get_tensor(key)
                    )
                elif key.startswith("model.embed_audio."):
                    emb_state[key.removeprefix("model.embed_audio.")] = (
                        handle.get_tensor(key)
                    )
    for mod, state, name in (
        (tower, tower_state, "tower"),
        (embedder, emb_state, "embed"),
    ):
        missing, unexpected = mod.load_state_dict(state, strict=False)
        real = [k for k in missing if "inv_freq" not in k and not k.endswith(".ones")]
        if real or unexpected:
            raise SystemExit(f"audio {name} load mismatch: {real} {unexpected}")
    return tower.to(dtype), embedder.to(dtype), config


def _extract_block_context_ge(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """GE-friendly equivalent of _extract_block_context: unfold has no GE
    converter; pad + static index_select + reshape is bitwise identical
    (pure data movement, static shapes under the fixed 750-frame window)."""
    import torch.nn.functional as F

    bsz, seq_len, heads, head_dim = hidden_states.shape
    hidden_states = F.pad(
        hidden_states,
        (
            0,
            0,
            0,
            0,
            self.max_past_horizon,
            self.max_future_horizon + self.chunk_size - 1,
        ),
    )
    length = hidden_states.shape[1]
    n_chunks = (length - self.context_size) // self.chunk_size + 1
    idx = (
        torch.arange(n_chunks).unsqueeze(1) * self.chunk_size
        + torch.arange(self.context_size).unsqueeze(0)
    ).flatten()
    gathered = hidden_states.index_select(1, idx.to(hidden_states.device))
    return gathered.reshape(
        bsz, n_chunks, self.context_size, heads, head_dim
    ).contiguous()


def _folded_audio_attn_forward(
    self, hidden_states, position_embeddings, attention_mask=None
):
    """5D->3D folded replica of Gemma4AudioAttention.forward.

    The two 5-D batched matmuls (blocked chunk attention) are the measured
    GE corruption source (front stage bit-exact, full tower cosine 0.21).
    Folding (B,H,C) into one batch dim turns them into plain 3-D bmm with
    identical per-slice math; elementwise/softmax/mask/rel_shift stay 5-D
    (reshape family, GE-safe as measured by the front stage).
    """
    import torch.nn.functional as F

    bsz, seq_len, _ = hidden_states.shape
    heads, head_dim, chunk = self.num_heads, self.head_dim, self.chunk_size
    q = self.q_proj(hidden_states).float().view(bsz, seq_len, heads, head_dim)
    k = self.k_proj(hidden_states).float().view(bsz, seq_len, heads, head_dim)
    v = self.v_proj(hidden_states).float().view(bsz, seq_len, heads, head_dim)
    q = q * self.q_scale * F.softplus(self.per_dim_scale)
    k = k * self.k_scale
    qb = self._convert_to_block(q)  # [B, C, chunk, H, D]
    kb = self._extract_block_context(k)  # [B, C, ctx, H, D]
    vb = self._extract_block_context(v)
    n_blocks = qb.shape[1]
    ctx = kb.shape[2]
    rel = self.relative_k_proj(position_embeddings).view(-1, heads, head_dim)
    rel = rel.to(dtype=qb.dtype)
    rel_len = rel.shape[0]

    q5 = qb.permute(0, 3, 1, 2, 4)  # [B, H, C, chunk, D]
    q3 = q5.reshape(bsz * heads * n_blocks, chunk, head_dim)
    k3 = kb.permute(0, 3, 1, 4, 2).reshape(bsz * heads * n_blocks, head_dim, ctx)
    v3 = vb.permute(0, 3, 1, 2, 4).reshape(bsz * heads * n_blocks, ctx, head_dim)
    matrix_ac = torch.bmm(q3, k3).reshape(bsz, heads, n_blocks, chunk, ctx)

    q4 = q5.reshape(bsz * heads, n_blocks * chunk, head_dim)
    rel_t = (
        rel.permute(1, 2, 0)
        .unsqueeze(0)
        .expand(bsz, heads, head_dim, rel_len)
        .reshape(bsz * heads, head_dim, rel_len)
    )
    matrix_bd = torch.bmm(q4, rel_t).reshape(bsz, heads, n_blocks, chunk, rel_len)
    matrix_bd = self._rel_shift(matrix_bd)  # -> [B, H, C, chunk, ctx]

    attn_weights = matrix_ac + matrix_bd
    attn_weights = attn_weights / self.softcap
    attn_weights = torch.tanh(attn_weights)
    attn_weights = attn_weights * self.softcap
    if attention_mask is not None:
        # Additive-mask semantics (SUR-AU-5, mirrors Gemma4AudioAttention):
        # the constant blocked mask is additive (0 = attend, finfo.min =
        # blocked); the stock masked_fill(logical_not) form assumes the sdpa
        # bool convention and would invert it. Blocked logits underflow to
        # zero weight in the fp32 softmax either way (bitwise equivalent).
        attn_weights = attn_weights + attention_mask
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(vb.dtype)
    attn_output = torch.bmm(
        attn_weights.reshape(bsz * heads * n_blocks, chunk, ctx), v3
    ).reshape(bsz, heads, n_blocks, chunk, head_dim)
    attn_output = attn_output.permute(0, 2, 3, 1, 4).reshape(
        bsz, n_blocks * chunk, heads * head_dim
    )
    attn_output = attn_output[:, :seq_len].contiguous()
    attn_output = self.post(attn_output.to(hidden_states.dtype))
    return attn_output, attn_weights


def _causal_conv1d_shifted(self, x: torch.Tensor) -> torch.Tensor:
    """GE-safe equivalent of the causal depthwise conv1d.

    GE mis-lowers aten.conv1d with groups==channels (measured: cosine 0.033
    garbage). A causal depthwise conv with stride 1 is exactly a sum of K
    shifted slice multiplies: out[c,t] = sum_i w[c,i] * x[c, t-(K-1)d+i].
    Accumulate in fp32 (matching conv kernel internals) and cast back.
    """
    import torch.nn.functional as F

    if self.stride[0] != 1:
        raise NotImplementedError("shifted conv rewrite assumes stride 1")
    if self.bias is not None:
        raise NotImplementedError("shifted conv rewrite assumes bias=None")
    if self.groups != self.in_channels:
        raise NotImplementedError("shifted conv rewrite assumes depthwise conv")
    kernel = self.kernel_size[0]
    dilation = self.dilation[0]
    pad = (kernel - 1) * dilation
    length = x.shape[-1]
    xp = F.pad(x, (pad, 0))
    weight = self.weight  # [C, 1, K] (groups == channels, no bias)
    acc = None
    for i in range(kernel):
        term = weight[:, 0, i].to(torch.float32).view(1, -1, 1) * xp[
            :, :, i * dilation : i * dilation + length
        ].to(torch.float32)
        acc = term if acc is None else acc + term
    return acc.to(x.dtype)


def apply_audio_export_surgery(tower) -> None:
    """Instance-level overrides on every audio attention (additive surgery):
    unfold -> static index_select, and 5-D matmuls -> folded 3-D bmm."""
    import types

    for layer in tower.layers:
        attn = getattr(layer, "self_attn", None) or getattr(layer, "attn", None)
        if attn is not None and hasattr(attn, "_extract_block_context"):
            attn._extract_block_context = types.MethodType(
                _extract_block_context_ge, attn
            )
            attn.forward = types.MethodType(_folded_audio_attn_forward, attn)
        lconv = getattr(layer, "lconv1d", None)
        if lconv is not None and hasattr(lconv, "depthwise_conv1d"):
            lconv.depthwise_conv1d.forward = types.MethodType(
                _causal_conv1d_shifted, lconv.depthwise_conv1d
            )


def build_audio_mask(tower, fmask: torch.Tensor, device, dtype) -> torch.Tensor:
    """Host-side blocked chunked mask (A2): mirrors the conv subsample mask
    slicing, then runs the official masking utils eagerly (legal host-side)."""
    from examples.gemma4.model import modeling as M

    om = fmask[:, ::2][:, ::2]
    dummy = torch.zeros(
        (1, om.shape[1], tower.config.hidden_size), dtype=dtype, device=device
    )
    # SUR-AU-5: force the sdpa mask interface (official allowed-position
    # pattern; the eager interface materializes a different pattern), then
    # convert bool -> additive to match Gemma4AudioAttention's additive
    # application. Mirrors Gemma4AudioModel.forward.
    impl = tower.config._attn_implementation
    tower.config._attn_implementation = "sdpa"
    try:
        am = M.create_bidirectional_mask(
            config=tower.config,
            inputs_embeds=dummy,
            attention_mask=om,
            and_mask_function=M.sliding_window_mask_function(
                (
                    tower.config.attention_context_left - 1,
                    tower.config.attention_context_right,
                )
            ),
        )
    finally:
        tower.config._attn_implementation = impl
    if am is None:
        raise SystemExit("audio mask unexpectedly None")
    am = tower._convert_4d_mask_to_blocked_5d(am)
    if am.dtype == torch.bool:
        am = torch.where(
            am,
            torch.zeros((), dtype=dtype, device=device),
            torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device),
        )
    return am
