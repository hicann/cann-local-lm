# !/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
# The code snippet comes from mit-han-lab/llm-awq
# (https://github.com/mit-han-lab/llm-awq).
#
# Copyright (c) 2023 MIT HAN Lab
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# AWQ (Activation-aware Weight Quantization) driver loop. Every decoder layer
# goes through two passes: pass one attaches forward hooks, records per-linear
# activation statistics and norm adjacency, searches the activation-aware
# scales and folds them into the preceding norm; pass two re-runs the layer
# with its quantized weights so the error propagates into the next layer's
# inputs. The layer invocation (gemma4 layer types, Per-Layer Embeddings,
# shared-KV layers) follows this repo's dopt_lm pipeline conventions.
import gc

import torch

from dopt_lm.common_tools.log import Logger
from dopt_lm.do_opt import paser_quant_config
from dopt_lm.opt_funcs.weight_quant_ptq.ptq_algo_hessian.datautils import (
    get_loaders,
)
from dopt_lm.opt_funcs.weight_quant_ptq.ptq_algo_hessian.modelutils import (
    DEV,
    empty_device_cache,
    find_layers,
)
from dopt_lm.opt_funcs.weight_quant_ptq.ptq_algo_hessian.ptq_loop import (
    _get_weight_config,
    get_llama,
)

from .awq_algo import (
    AdjacencyCollector,
    fold_scale_into_norm,
    group_quantize_layer,
    is_norm_module,
    search_module_scale,
    search_weight_clip,
)


class _LayerZeroAbort(Exception):
    """Raised by :class:`_LayerZeroCatcher` to abort a calibration forward.

    A dedicated class (instead of ``ValueError``) so the capture loops can
    catch exactly the intentional abort and never swallow a genuine
    ``ValueError`` raised inside the model.
    """


class _BlockInputSink:
    """Bookkeeping written by :class:`_LayerZeroCatcher`.

    ``hidden`` is deliberately rebindable: the embedding-input path reallocates
    the sample tensor once the number of blocks is known, and the catcher must
    keep writing into the fresh allocation afterwards.
    """

    def __init__(self, hidden):
        self.hidden = hidden
        self.next_slot = 0
        self.attention_mask = None
        self.position_ids = None


class _LayerZeroCatcher(torch.nn.Module):
    """Stand-in for decoder layer 0 while block inputs are being captured.

    Each calibration forward ends here: the incoming hidden states (plus the
    attention mask / position ids of that call) are deposited into ``sink``
    and the forward aborts by raising :class:`_LayerZeroAbort`.
    """

    def __init__(self, wrapped, sink):
        super().__init__()
        self.wrapped = wrapped
        self.sink = sink
        # keep attributes that outer modules may probe on the layer object
        for passthrough in ("attention_type", "layer_type"):
            if hasattr(wrapped, passthrough):
                setattr(self, passthrough, getattr(wrapped, passthrough))

    def forward(self, *inputs, **kwargs):
        sink = self.sink
        if sink.next_slot >= sink.hidden.shape[0]:
            raise RuntimeError(
                "calibration dataloader yielded more batches than "
                f"nsamples={sink.hidden.shape[0]}; pass a smaller calibration "
                "set or a larger nsamples"
            )
        sink.hidden[sink.next_slot] = inputs[0]
        sink.next_slot += 1
        sink.attention_mask = kwargs["attention_mask"]
        sink.position_ids = kwargs["position_ids"]
        raise _LayerZeroAbort


@torch.no_grad()
def awq_sequential(model, dataloader, dev):
    Logger.info("AWQ sequential quantization started")

    saved_use_cache = model.config.use_cache
    model.config.use_cache = False
    decoder_layers = model.model.layers

    model.model.embed_tokens = model.model.embed_tokens.to(dev)
    model.model.norm = model.model.norm.to(dev)
    decoder_layers[0] = decoder_layers[0].to(dev)

    param_dtype = next(iter(model.parameters())).dtype
    layer_inputs = torch.zeros(
        (args.nsamples, model.seqlen, model.config.hidden_size),
        dtype=param_dtype,
        device=dev,
    )
    sink = _BlockInputSink(layer_inputs)
    decoder_layers[0] = _LayerZeroCatcher(decoder_layers[0], sink)

    try:
        token_ids_per_sample = None
        if isinstance(dataloader, dict):
            # Embedding-stream dataloader: split into seqlen-sized blocks, each
            # of which becomes one calibration sample.
            block_size = model.seqlen
            embed_stream = torch.cat(dataloader.get("input_embed"), dim=1)
            embed_stream = embed_stream[
                :, : embed_stream.shape[1] // block_size * block_size, :
            ]
            stream_len = embed_stream.shape[1]
            total_steps = len(range(0, stream_len, block_size))
            Logger.info(f"total sample: {total_steps}")
            args.nsamples = total_steps
            layer_inputs = torch.zeros(
                (args.nsamples, model.seqlen, model.config.hidden_size),
                dtype=param_dtype,
                device=dev,
            )
            sink.hidden = layer_inputs
            for start in range(0, stream_len, block_size):
                block = embed_stream[:, start : start + block_size, :].to(dev)
                try:
                    model(inputs_embeds=block)
                except _LayerZeroAbort:
                    pass
            del embed_stream
            gc.collect()
            empty_device_cache()
        else:
            # Standard dataloader: remember the token ids (needed by PLE) and
            # let each aborted forward deposit the layer-0 input into the sink.
            token_ids_per_sample = []
            captured = 0
            for batch in dataloader:
                token_ids_per_sample.append(batch[0].clone())
                try:
                    model(batch[0].to(dev))
                except _LayerZeroAbort:
                    pass
                captured += 1
            # 回填实际样本数: 校准集不足 nsamples 时避免把全零样本计入统计
            args.nsamples = captured
        decoder_layers[0] = decoder_layers[0].wrapped

        decoder_layers[0] = decoder_layers[0].cpu()
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.norm = model.model.norm.cpu()
        empty_device_cache()

        layer_outputs = torch.zeros_like(layer_inputs)
        attention_mask = sink.attention_mask
        position_ids = sink.position_ids

        unique_layer_types = getattr(model.model, "unique_layer_types", None)
        causal_mask_map = {}
        position_embeddings_map = {}
        if unique_layer_types is not None:
            from transformers.masking_utils import (
                create_causal_mask,
                create_sliding_window_causal_mask,
            )

            mask_kwargs = dict(
                config=model.config,
                inputs_embeds=layer_inputs[:1],
                attention_mask=None,
                past_key_values=None,
                position_ids=position_ids,
            )
            for lt in unique_layer_types:
                mask_fn = (
                    create_sliding_window_causal_mask
                    if lt == "sliding_attention"
                    else create_causal_mask
                )
                causal_mask_map[lt] = mask_fn(**mask_kwargs)
                position_embeddings_map[lt] = model.model.rotary_emb(
                    layer_inputs[:1], position_ids, lt
                )

        ple_enabled = bool(getattr(model.model, "hidden_size_per_layer_input", None))
        if ple_enabled and token_ids_per_sample is None:
            raise NotImplementedError(
                "Per-Layer Embeddings are enabled but the calibration dataloader provides no "
                "input_ids (embedding-only path). PLE needs input_ids for the token-identity "
                "component; use an input_ids-based dataset (e.g. json)."
            )
        stored_kv = {lt: None for lt in (unique_layer_types or [])}

        def invoke_layer(sample, layer_idx, layer, record_shared_kv=False):
            """One forward of ``layer`` on calibration sample ``sample``."""
            if ple_enabled:
                ids_cpu = token_ids_per_sample[sample]
                base_embed = model.model.embed_tokens(ids_cpu).to(dev)
                pli = model.model.get_per_layer_inputs(ids_cpu.to(dev), None)
                pli = model.model.project_per_layer_inputs(base_embed, pli)
                per_layer_input = pli[:, :, layer_idx, :]
            else:
                per_layer_input = None

            attn = getattr(layer, "self_attn", None) or getattr(
                layer, "linear_attn", None
            )
            if getattr(attn, "is_kv_shared_layer", False):
                lt = attn.layer_type
                Kt, Vt = stored_kv[lt]
                shared_kv_states = {
                    lt: (Kt[sample : sample + 1], Vt[sample : sample + 1])
                }
            else:
                shared_kv_states = {}

            if unique_layer_types is not None:
                lt = model.model.config.layer_types[layer_idx]
                out = layer(
                    layer_inputs[sample].unsqueeze(0),
                    attention_mask=causal_mask_map[lt],
                    position_ids=position_ids,
                    position_embeddings=position_embeddings_map[lt],
                    per_layer_input=per_layer_input,
                    shared_kv_states=shared_kv_states,
                )[0]
            elif hasattr(model.model, "rotary_emb"):
                pe = model.model.rotary_emb(
                    layer_inputs[sample].unsqueeze(0), position_ids
                )
                out = layer(
                    layer_inputs[sample].unsqueeze(0),
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    position_embeddings=pe,
                    per_layer_input=per_layer_input,
                    shared_kv_states=shared_kv_states,
                )[0]
            else:
                out = layer(
                    layer_inputs[sample].unsqueeze(0),
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    per_layer_input=per_layer_input,
                    shared_kv_states=shared_kv_states,
                )[0]

            if record_shared_kv and getattr(attn, "store_full_length_kv", False):
                lt = attn.layer_type
                Kj, Vj = shared_kv_states[lt]
                if stored_kv[lt] is None:
                    stored_kv[lt] = (
                        torch.empty(
                            args.nsamples,
                            *Kj.shape[1:],
                            dtype=Kj.dtype,
                            device=Kj.device,
                        ),
                        torch.empty(
                            args.nsamples,
                            *Vj.shape[1:],
                            dtype=Vj.dtype,
                            device=Vj.device,
                        ),
                    )
                stored_kv[lt][0][sample].copy_(Kj[0])
                stored_kv[lt][1][sample].copy_(Vj[0])
            return out

        awq_cfg = args.awq_config or {}
        n_grid = awq_cfg.get("search_grid", 20)
        maxshrink = awq_cfg.get("maxshrink", 0.8)
        metric = awq_cfg.get("metric", "mix")

        def quantize_linear(module, x_mean, weight_config, layer_name_full):
            """Clip search followed by final per-group quantization of a linear."""
            w = module.weight.data
            x_mean = x_mean if x_mean is not None else torch.ones(w.shape[1])
            w_clipped = search_weight_clip(
                w.float(),
                x_mean,
                weight_config["bit"],
                weight_config["group_size"],
                n_grid=n_grid,
                maxshrink=maxshrink,
                metric=metric,
            )
            module.weight.data = w_clipped.to(w.dtype)
            quantizer = group_quantize_layer(
                module, weight_config["bit"], weight_config["group_size"]
            )
            Logger.info(f"{layer_name_full}, awq quantized ...")
            return quantizer

        quantizers = {}
        for layer_idx in range(len(decoder_layers)):
            layer = decoder_layers[layer_idx].to(dev)
            full = find_layers(layer)
            subset = {}
            for name in full:
                layer_name_full = "model.layers.%d.%s" % (layer_idx, name)
                if _get_weight_config(args.quant_config, layer_name_full) is None:
                    continue
                subset[name] = full[name]

            if subset:
                # ---- pass one: activation stats + norm adjacency ----
                collector = AdjacencyCollector()
                handles = []
                for name, module in layer.named_modules():
                    if name in full:
                        handles.append(
                            module.register_forward_pre_hook(
                                collector.linear_hook(name)
                            )
                        )
                    elif is_norm_module(module):
                        handles.append(
                            module.register_forward_hook(collector.norm_hook(name))
                        )
                for sample in range(args.nsamples):
                    layer_outputs[sample] = invoke_layer(sample, layer_idx, layer)
                for h in handles:
                    h.remove()

                # ---- scale search + folding into the preceding norm ----
                norm_modules = {
                    name: m for name, m in layer.named_modules() if is_norm_module(m)
                }
                groups = collector.foldable_groups(set(subset), norm_modules, full)
                folded_scales = {}
                for norm_name, consumer_names in groups.items():
                    x_means = [
                        collector.x_mean(name)
                        for name in consumer_names
                        if collector.x_mean(name) is not None
                    ]
                    if not x_means:
                        continue
                    x_mean = torch.stack(x_means).amax(dim=0)
                    cfgs = {
                        name: args.quant_config[
                            "model.layers.%d.%s" % (layer_idx, name)
                        ]["weight"]
                        for name in consumer_names
                    }
                    distinct = {(c["bit"], c["group_size"]) for c in cfgs.values()}
                    if len(distinct) > 1:
                        raise ValueError(
                            f"layer {layer_idx}: norm {norm_name} feeds consumers "
                            "with inconsistent bit/group_size; AWQ scale folding "
                            "needs a uniform quant config within one fold group"
                        )
                    cfg = cfgs[consumer_names[0]]
                    scale = search_module_scale(
                        [subset[name].weight.data.float() for name in consumer_names],
                        x_mean,
                        cfg["bit"],
                        cfg["group_size"],
                        n_grid=n_grid,
                        maxshrink=maxshrink,
                        metric=metric,
                    )
                    fold_scale_into_norm(
                        norm_modules[norm_name],
                        [subset[name] for name in consumer_names],
                        scale,
                    )
                    for name in consumer_names:
                        folded_scales[name] = scale
                    Logger.info(
                        f"layer {layer_idx}: awq scale folded into {norm_name} "
                        f"for {sorted(consumer_names)}"
                    )

                # ---- clip search + final group quantization ----
                for name in subset:
                    layer_name_full = "model.layers.%d.%s" % (layer_idx, name)
                    weight_config = _get_weight_config(
                        args.quant_config, layer_name_full
                    )
                    x_mean = collector.x_mean(name)
                    if x_mean is not None and name in folded_scales:
                        x_mean = x_mean / folded_scales[name]
                    quantizers[layer_name_full] = quantize_linear(
                        subset[name],
                        x_mean,
                        weight_config,
                        layer_name_full,
                    )

            # ---- pass two: propagate the quantized activations ----
            for sample in range(args.nsamples):
                layer_outputs[sample] = invoke_layer(
                    sample, layer_idx, layer, record_shared_kv=True
                )
            decoder_layers[layer_idx] = layer.cpu()
            del layer
            empty_device_cache()
            layer_inputs, layer_outputs = layer_outputs, layer_inputs
        stored_kv = {}
        causal_mask_map = {}
        position_embeddings_map = {}
        empty_device_cache()

        ple_proj_key = "model.per_layer_model_projection"
        ple_weight_config = _get_weight_config(args.quant_config, ple_proj_key)
        if ple_weight_config is not None:
            ple_proj_layer = model.model.per_layer_model_projection.to(dev)
            model.model.embed_tokens = model.model.embed_tokens.to(dev)
            abs_sum = None
            count = 0
            if token_ids_per_sample is not None:
                for ids_cpu in token_ids_per_sample:
                    inputs_embeds = model.model.embed_tokens(ids_cpu.to(dev))
                    flat = (
                        inputs_embeds.detach()
                        .abs()
                        .reshape(-1, inputs_embeds.shape[-1])
                    )
                    abs_sum = (
                        flat.sum(dim=0).float()
                        if abs_sum is None
                        else abs_sum + flat.sum(dim=0).float()
                    )
                    count += flat.shape[0]
            model.model.embed_tokens = model.model.embed_tokens.cpu()
            if ple_proj_layer.weight.dim() == 2 and abs_sum is not None:
                x_mean = abs_sum / max(count, 1)
                quantizers[ple_proj_key] = quantize_linear(
                    ple_proj_layer, x_mean, ple_weight_config, ple_proj_key
                )
            else:
                Logger.warning(
                    "skip awq quantization for %s: no embedding stats or non-2D weight"
                    % ple_proj_key
                )
            model.model.per_layer_model_projection = ple_proj_layer.cpu()
            del ple_proj_layer
            empty_device_cache()

        lm_head_weight_config = _get_weight_config(args.quant_config, "lm_head")
        if lm_head_weight_config is not None:
            layer = model.lm_head.to(dev)
            x_mean = (
                layer_inputs.detach()
                .abs()
                .reshape(-1, layer_inputs.shape[-1])
                .mean(dim=0)
                .float()
            )
            quantizers["lm_head"] = quantize_linear(
                layer, x_mean, lm_head_weight_config, "lm_head"
            )
            model.lm_head = layer.cpu()
            del layer
            empty_device_cache()

        return quantizers
    except Exception:
        Logger.error(
            "awq_sequential aborted on an exception: use_cache and the layer-0 "
            "wrapper are restored by the caller, but already folded norm/linear "
            "weights are NOT rolled back (the model has been partially modified)"
        )
        raise
    finally:
        model.config.use_cache = saved_use_cache
        if isinstance(decoder_layers[0], _LayerZeroCatcher):
            decoder_layers[0] = decoder_layers[0].wrapped


class AwqArgs:
    """Runtime knobs shared across the AWQ loop (module-level ``args``).

    Mirrors ptq_loop's module-global convention; ``weight_quant_loop``
    (re)writes every field on entry, so successive invocations cannot leak a
    previous run's state.
    """

    def __init__(self, nsamples=256):
        self.seed = 1234
        self.nsamples = nsamples
        self.model = None
        self.quant_config = None
        self.awq_config = None


args = AwqArgs()


def weight_quant_loop(
    model_name_or_path,
    data_set,
    nsamples=256,
    seed=1234,
    seq_len=2048,
    quant_config=None,
    torch_dtype=torch.float32,
    awq_config=None,
):
    """Load the model, build the calibration loader and run AWQ end to end."""
    args.nsamples = nsamples
    args.model = model_name_or_path
    args.seed = seed
    args.awq_config = awq_config or {}
    torch.manual_seed(seed)
    model = get_llama(model_name_or_path, seq_len, torch_dtype)
    args.quant_config = paser_quant_config(model, quant_config)
    model.eval()

    dataloader, _ = get_loaders(
        data_set,
        nsamples=nsamples,
        seed=seed,
        model=model_name_or_path,
        seqlen=seq_len,
    )
    quantizers = awq_sequential(model, dataloader, DEV)
    return quantizers, model.state_dict()
