# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from examples.common.speculative.dflash import (
    CandidateSelector,
    DFlashAttention,
    DFlashBlock,
    DFlashNetwork,
    DFlashSettings,
    DynamicConvolution,
    read_dflash_settings,
    rotary,
)


def settings(second=False):
    config = dict(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_hidden_layers=2,
        head_dim=4,
        vocab_size=16,
        rms_norm_eps=1e-6,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=3,
        attention_bias=False,
    )
    variant = (
        dict(conv_kernel_size=2, conv_group_size=2, selector_rank=4, selector_top_k=3)
        if second
        else {}
    )
    return DFlashSettings(config, 4, 0, (0, 2), variant)


@pytest.mark.parametrize("second", [False, True])
def test_checkpoint_settings_normalize_feature_index_conventions(tmp_path, second):
    opts = settings(second)
    target = SimpleNamespace(
        model_type="gemma4_text" if second else "qwen3_5_text",
        hidden_size=8,
        vocab_size=16,
        num_hidden_layers=4,
    )
    raw = (
        dict(
            speculators_model_type="dflash2",
            transformer_layer_config=opts.network,
            aux_hidden_state_layer_ids=[1, 3],
            block_size=4,
            mask_token_id=0,
        )
        if second
        else dict(
            opts.network,
            dflash_config=dict(block_size=4, target_layer_ids=[0, 2], mask_token_id=0),
            num_target_layers=4,
        )
    )
    (tmp_path / "config.json").write_text(json.dumps(raw))
    actual = read_dflash_settings(tmp_path, target)
    assert actual.feature_layers == (0, 2) and actual.block_size == 4
    assert actual.network["causal_layers"] == [not second, False]
    target.hidden_size = 10
    with pytest.raises(ValueError, match="hidden size"):
        read_dflash_settings(tmp_path, target)


def test_dynamic_convolution_matches_independent_tap_loop():
    torch.manual_seed(11)
    conv = DynamicConvolution(8, settings(True).variant).double()
    for parameter in conv.parameters():
        parameter.data.normal_()
    hidden = torch.randn(1, 4, 8, dtype=torch.float64)
    coefficients = conv.kernel_projection(hidden).reshape(1, 4, 2, 2, 4)
    actual, finish = conv.prepare(hidden)
    expected = torch.zeros_like(hidden)
    for position in range(4):
        for channel in range(8):
            for tap in range(min(2, position + 1)):
                weight = (
                    conv.base_kernel[0, tap, channel]
                    + coefficients[0, position, 0, tap, channel // 2]
                )
                expected[0, position, channel] += (
                    weight * hidden[0, position - tap, channel]
                )
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(finish, coefficients[:, :, 1])


def test_selector_walk_uses_chosen_predecessor_and_root():
    torch.manual_seed(4)
    selector = CandidateSelector(settings(True))
    for parameter in selector.parameters():
        parameter.data.normal_()
    hidden, logits, root = (
        torch.randn(1, 3, 8),
        torch.randn(1, 3, 16),
        torch.tensor([7]),
    )
    expected, previous = [], 7
    for index in range(3):
        scores = {}
        for token in logits[0, index].topk(3).indices.tolist():
            interaction = (
                selector.predecessor_codebook[previous]
                * selector.successor_codebook[token]
                * selector.hidden_projection(hidden)[0, index]
            ).sum()
            scores[token] = (logits[0, index, token] + interaction).item()
        previous = max(scores, key=scores.get)
        expected.append(previous)
    assert selector(logits, hidden, root).tolist() == expected


def test_dflash2_shares_gemma_weights_with_draft_embedding_and_logit_scales(
    monkeypatch,
):
    pytest.importorskip("torch_npu")
    from examples.gemma4.model.modeling import Gemma4TextScaledWordEmbedding

    opts = settings(second=True)
    target = nn.Module()
    target.model = nn.Module()
    target.model.embed_tokens = Gemma4TextScaledWordEmbedding(16, 8, 1, embed_scale=3)
    target.lm_head = nn.Linear(8, 16, bias=False)
    target.config = SimpleNamespace(final_logit_softcapping=0.25)
    monkeypatch.setattr(
        "examples.common.speculative.dflash.load_weights",
        lambda path: DFlashNetwork(opts).state_dict(),
    )
    block = DFlashBlock(target, None, opts).eval()
    tokens = torch.tensor([[7, 0, 0, 0]])
    positions = torch.arange(3, 7)
    context = tuple(torch.zeros(spec.shape) for spec in block.network.context_specs(16))
    with torch.no_grad():
        hidden = target.model.embed_tokens.weight[tokens]
        for index, layer in enumerate(block.network.layers):
            layer.self_attn.fused = False
            hidden = layer(hidden, positions, context[2 * index : 2 * index + 2])
        hidden = block.network.norm(hidden)[:, 1:]
        expected = target.lm_head(hidden)
        observed = []
        block.network.candidate_selector.register_forward_pre_hook(
            lambda module, args: observed.append(args[0])
        )
        block((tokens, positions), context)
    torch.testing.assert_close(observed[0], expected)


@pytest.mark.parametrize("causal", [False, True])
def test_dflash_attention_ignores_uncommitted_context_and_preserves_block_visibility(
    causal,
):
    torch.manual_seed(8)
    network = dict(settings().network, causal_layers=[causal, False])
    attention = DFlashAttention(network, 0).eval()
    attention.fused = False
    hidden, positions = torch.randn(1, 4, 8), torch.arange(3, 7)
    context = (torch.randn(1, 1, 12, 4), torch.randn(1, 1, 12, 4))
    actual = attention(hidden, positions, context)
    changed = tuple(value.clone() for value in context)
    for value in changed:
        value[:, :, 3:] = 1e6
    torch.testing.assert_close(actual, attention(hidden, positions, changed))
    key, value = attention.project_context(hidden, positions)
    query = rotary(
        attention.q_norm(attention.q_proj(hidden).reshape(1, 4, 2, 4)).transpose(1, 2),
        positions,
        attention.theta,
    )
    rows = []
    for row, position in enumerate(positions):
        start = max(0, int(position) - 2)
        block_start = max(0, row - 2)
        block_end = row + 1 if causal else row + 3
        keys = torch.cat(
            (context[0][:, :, start:3], key[:, :, block_start:block_end]), 2
        ).repeat_interleave(2, 1)
        values = torch.cat(
            (context[1][:, :, start:3], value[:, :, block_start:block_end]), 2
        ).repeat_interleave(2, 1)
        scores = query[:, :, row : row + 1] @ keys.transpose(-1, -2) / 2
        rows.append((scores.softmax(-1) @ values).transpose(1, 2).reshape(1, 1, 8))
    expected = attention.o_proj(torch.cat(rows, 1))
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("second", [False, True])
def test_static_draft_graph_roundtrip_and_context_projections(second):
    torch.manual_seed(10)
    network = DFlashNetwork(settings(second)).eval()
    for layer in network.layers:
        layer.self_attn.fused = False
    features = [torch.randn(1, 3, 8), torch.randn(1, 3, 8)]
    context = network.project_context(features, torch.arange(3))
    assert list(context) == [s.name for s in network.context_specs(3)]

    class Draft(nn.Module):
        def __init__(self):
            super().__init__()
            self.network = network

        def forward(self, hidden, positions, states):
            for index, layer in enumerate(self.network.layers):
                hidden = layer(hidden, positions, states[2 * index : 2 * index + 2])
            return self.network.norm(hidden)

    module = Draft()
    inputs = (torch.randn(1, 4, 8), torch.arange(3, 7), tuple(context.values()))
    with torch.no_grad():
        exported = torch.export.export(module, inputs, strict=False)
        torch.testing.assert_close(exported.module()(*inputs), module(*inputs))


def test_verifier_reads_only_valid_proposals_and_stages_all_rows():
    from examples.common.speculative.tensors import StateSpec, VerificationCache

    specs = [
        StateSpec("kv_0_k", (1, 1, 6, 1), 2, True),
        StateSpec("kv_0_v", (1, 1, 6, 1), 2, True),
        StateSpec("dflash_0_k", (1, 1, 6, 1), 2, True),
    ]
    original = torch.arange(6).reshape(1, 1, 6, 1)
    proposed = torch.tensor([10, 20, 30]).reshape(1, 1, 3, 1)
    slots = torch.tensor([2, 3, 4])
    cache = VerificationCache(
        specs, (original, original), slots, slots, torch.tensor([2])
    )
    keys, values = cache.update(proposed, proposed, 0)
    assert keys.flatten().tolist() == values.flatten().tolist() == [0, 1, 10, 20, 4, 5]
    assert original.flatten().tolist() == list(range(6))
    assert torch.equal(cache.updates["kv_0_k"], proposed)
    assert torch.equal(cache.updates["kv_0_v"], proposed)


def test_block_gdn_convolution_returns_rollback_snapshot_per_row():
    from examples.qwen3_5.speculative.verify import BlockGDN

    convolution = nn.Conv1d(1, 1, 2, bias=False)
    convolution.weight.data.copy_(torch.tensor([[[0.5, 2.0]]]))
    gdn = BlockGDN(SimpleNamespace(conv1d=convolution, conv_dim=1))
    initial = torch.tensor([[[10.0, 20.0]]])
    inputs = torch.tensor([[[1.0], [2.0], [3.0]]])
    output, states = gdn._convolve(inputs, initial)
    torch.testing.assert_close(
        states[:, 0], torch.tensor([[20.0, 1.0], [1.0, 2.0], [2.0, 3.0]])
    )
    torch.testing.assert_close(
        output.flatten(), torch.nn.functional.silu(torch.tensor([12.0, 4.5, 7.0]))
    )
    torch.testing.assert_close(initial, torch.tensor([[[10.0, 20.0]]]))
