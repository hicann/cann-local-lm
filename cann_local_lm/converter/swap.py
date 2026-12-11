# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Swap nn.Linear modules for QuantLinear (pre-export op IR replacement)."""

import json
from pathlib import Path

import torch

from cann_local_lm.converter import is_ascend_datacenter, is_ascend_edge
import torch.nn as nn

from cann_local_lm.converter.export.quant_swap.materialize import (
    materialize_int4_per_group_symmetric,
    materialize_int4_w4a16,
    materialize_int8_per_channel_symmetric,
    materialize_int8_w8a8,
)
from cann_local_lm.converter.export.quant_swap.quant_linear import QuantLinear

# Linear swap skips names matching these substrings. embed_tokens* are nn.Embedding
# (consumed by swap_embeddings_from_dopt for W8 host gather). lm_head is NOT skipped
# -> quantized to W4; host-embed + NPU-lm_head forces tie_word_embeddings untie.
DEFAULT_SKIP = ("embed_tokens", "embed_tokens_per_layer")


def _refresh_folded_params(model: nn.Module, sd: dict) -> int:
    """Copy non-Linear/non-Embedding params from the dopt sd into the model.

    AWQ (--quant-method awq) folds per-channel scales into the preceding norm's
    params (norm.weight /= s, bias /= s), so the artifact's norm params differ
    from the original HF checkpoint; without this refresh the exported model
    would run quant(W*diag(s)) on unscaled activations (the activation-side /s
    would be lost). For GPTQ artifacts the values are identical (norms
    untouched) -> no-op. Embedding weights are excluded (handled by
    swap_embeddings_from_dopt); Linear weights/bias are excluded (materialized
    into QuantLinear by _swap_linear_from_sd).

    Returns the number of params copied.
    """
    eligible = set()
    for name, m in model.named_modules():
        if isinstance(m, (nn.Linear, nn.Embedding)):
            continue
        for pname, _ in m.named_parameters(recurse=False):
            eligible.add(f"{name}.{pname}" if name else pname)
    refresh = {k: v for k, v in sd.items() if k in eligible}
    if refresh:
        model.load_state_dict(refresh, strict=False)
    return len(refresh)


def swap_embeddings_from_dopt(
    sd: dict, model: nn.Module
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Port dopt Quant_Embed_MinMax embed (int8 + per-channel scale) for host lookup.

    Reads {name}.weight (fakequant) + {name}.quant_op.weight_quantizer.s per
    nn.Embedding, materializes to (int8 [vocab,hidden], scale [vocab]). NOT swapped
    into a graph module — embeddings are externalized for host gather (unlike
    Linear->QuantLinear). Skips entries without a scale (e.g. unquantized
    gemma4 embed_tokens_per_layer). Returns {wrapper_fqn: (int8, scale)}.
    """
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for name, m in model.named_modules():
        if not isinstance(m, nn.Embedding):
            continue
        wkey = f"{name}.weight"
        skey = f"{name}.quant_op.weight_quantizer.s"
        if wkey not in sd or skey not in sd:
            continue
        int8, scale = materialize_int8_per_channel_symmetric(sd[wkey], sd[skey])
        out[f"model.{name}.weight"] = (int8, scale)  # wrapper-level FQN
    return out


def _resolve_parent(model: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    """Return (parent module, leaf attr name) for a dotted module name."""
    parts = dotted_name.split(".")
    parent = model
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def load_dopt_state_dict(dopt_path: str | Path) -> dict:
    """Load a dopt GPTQ output (QLinear state_dict) as a plain {name: tensor} dict.

    Accepts: a ``.safetensors`` file, a ``.pth`` (torch.save state_dict), or a
    directory containing ``model.safetensors`` (dopt ``--hf_type_save`` output).
    Keys look like ``model.layers.N.self_attn.q_proj.weight`` (GPTQ-corrected fp)
    and ``model.layers.N.self_attn.q_proj.quant_op.weight_quantizer.s`` (group_scale,
    flattened ``[out * in//group]``).
    """
    p = Path(dopt_path)
    if p.is_dir():
        st = p / "model.safetensors"
        if not st.exists():
            st = p / "trained_quant_weight.pth"
        if not st.exists():
            pth_files = sorted(p.glob("*.pth"))
            if len(pth_files) > 1:
                names = ", ".join(path.name for path in pth_files)
                raise ValueError(
                    f"Multiple .pth files found under {p}: {names}. "
                    "Pass the desired checkpoint file explicitly."
                )
            if pth_files:
                st = pth_files[0]
        if not st.exists():
            raise FileNotFoundError(f"No model.safetensors or .pth under {p}")
        p = st
    if not p.exists():
        raise FileNotFoundError(f"dopt output not found: {p}")
    if p.suffix == ".safetensors":
        from safetensors import safe_open

        sd: dict = {}
        with safe_open(str(p), "pt") as sf:
            for k in sf.keys():
                sd[k] = sf.get_tensor(k)
    else:
        # .pth (torch.save state_dict)
        sd = torch.load(str(p), map_location="cpu")
    # Normalize FQN: transformers' Qwen3_5ForCausalLM.save_pretrained wraps the text
    # llm state_dict into VLM structure (model.language_model.*) when saving; gemma4
    # saves as-is (model.*). Strip language_model. so the dopt sd is text-only (model.*)
    # for both, matching cann_local_lm's text-only model.* layout.
    if any(k.startswith("model.language_model.") for k in sd):
        sd = {
            ("model." + k[len("model.language_model.") :])
            if k.startswith("model.language_model.")
            else k: v
            for k, v in sd.items()
        }
    return sd


def _read_dopt_quant_meta(
    sd: dict, name: str, out_f: int, in_f: int, group_size: int
) -> tuple[int, float, torch.Tensor | None]:
    """Read dopt quantizer buffers (bit/unsigned_quant/offset) for one Linear.

    dopt saves these alongside ``s`` under
    ``{name}.quant_op.weight_quantizer.{bit,unsigned_quant,offset}`` (verified:
    bit=int64 scalar, unsigned_quant=fp32 scalar, offset=fp32 flattened
    [out*groups], same layout as ``s``).

    Returns (bit, unsigned_quant, offset_2d). Falls back to (4, 0.0, None)
    only when all buffers are absent (older dopt outputs that only saved weight+s).
    Incomplete metadata is rejected rather than silently assuming signed weights.
    offset is reshaped from [out*groups] to [out, in//group] (same as scale).
    """
    pre = f"{name}.quant_op.weight_quantizer"
    bit_key = f"{pre}.bit"
    uq_key = f"{pre}.unsigned_quant"
    off_key = f"{pre}.offset"
    keys = (bit_key, uq_key, off_key)
    if not any(key in sd for key in keys):
        return 4, 0.0, None
    missing = [key for key in keys if key not in sd]
    if missing:
        raise ValueError(
            f"{name}: incomplete quantization metadata; missing {', '.join(missing)}"
        )
    bit = int(sd[bit_key].item())
    uq = float(sd[uq_key].item())
    offset = sd[off_key].float().reshape(out_f, in_f // group_size)
    return bit, uq, offset


# dopt strategy defaults (aligned with dopt_lm/quantizer/strategy.py strategy_dict weight fields).
# converter venv doesn't install dopt_lm, so hardcoded; update here when adding a weight-quant strategy.
# Only strategy config (group_size/bit/blocksize/per_channel/weight_algo) — unsigned_quant/offset
# are GPTQ runtime state (dopt writes them to safetensors buffers, not in config).
# dopt 53ad5ec changed Quant_INT8-4_ECO group_size from 256 to 128; synced here.
_STRATEGY_DEFAULT_PARAMS: dict[str, dict] = {
    "Quant_INT8-4_ECO": {
        "group_size": 128,
        "bit": 4,
        "blocksize": 128,
        "per_channel": True,
        "weight_algo": "omni_group_min_max",
    },
    "Quant_W8A8": {
        "group_size": None,
        "bit": 8,
        "blocksize": 128,
        "per_channel": True,
        "weight_algo": "min_max",
    },
}


def _read_quant_param_map(dopt_path: str | Path | None) -> dict[str, dict]:
    """Parse {layer_name: weight-side quant params} from dopt_config.json in the dopt output dir.

    Parsing (aligned with dopt strategy.get_optimize_cfg):
    1. layer fields (group_size/bit/blocksize/per_channel/weight_algo) override _STRATEGY_DEFAULT_PARAMS defaults
    2. quant_strategy suffix (e.g. "Quant_INT8-4_ECO;128") overrides group_size
    3. _STRATEGY_DEFAULT_PARAMS provides fallback defaults (when layer field absent)

    Returns {name: {group_size, bit, blocksize, per_channel, weight_algo}};
    absent dopt_config.json / unconfigured layer / strategy without defaults -> not in dict
    (caller falls back to _infer_group_size + _read_dopt_quant_meta from safetensors buffers).
    """
    if dopt_path is None:
        return {}
    cfg_path = Path(dopt_path)
    if cfg_path.is_dir():
        cfg_path = cfg_path / "dopt_config.json"
    elif cfg_path.is_file() and cfg_path.suffix != ".json":
        # dopt_path is a .pth file — look for dopt_config.json in the same directory
        cfg_path = cfg_path.parent / "dopt_config.json"
    if not cfg_path.is_file():
        return {}
    with open(cfg_path) as f:
        cfg = json.load(f)
    layer_strategy = cfg.get("layer_strategy", {})

    out: dict[str, dict] = {}
    for name, layer in layer_strategy.items():
        strategy = layer.get("quant_strategy", "")
        # Suffix parse (e.g. "Quant_INT8-4_ECO;128" -> strategy="Quant_INT8-4_ECO", gs=128).
        gs_override = None
        if ";" in strategy:
            strategy, gs_str = strategy.split(";", 1)
            try:
                gs_override = int(gs_str)
            except ValueError:
                continue
        defaults = _STRATEGY_DEFAULT_PARAMS.get(strategy)
        if defaults is None:
            continue  # strategy has no weight defaults (e.g. Quant_Embed_MinMax is embedding-side)
        params = dict(defaults)
        # dopt_config.json 的 weight 子块优先, 其次 layer 平铺字段, suffix ";gs" 最后覆盖
        weight_cfg = layer.get("weight")
        if isinstance(weight_cfg, dict):
            for key in ("group_size", "bit", "blocksize", "per_channel", "weight_algo"):
                if key in weight_cfg:
                    params[key] = weight_cfg[key]
        for key in ("group_size", "bit", "blocksize", "per_channel", "weight_algo"):
            if key in layer:
                params[key] = layer[key]
        if gs_override is not None:
            params["group_size"] = gs_override
        out[name] = params
    return out


def _infer_group_size(
    s_flat: torch.Tensor, out_f: int, in_f: int, name: str
) -> tuple[int, int]:
    """Infer (group_size, groups) from the flattened dopt scale s_flat [out*groups].

    Supports pergroup (numel = out * in/group) and perchannel (numel = out,
    group_size = in_f, groups = 1). Rejects pertensor (numel == 1), non-1D shapes,
    numel not divisible by out_f, and in_f not divisible by the inferred group_size.
    """
    if s_flat.numel() == 1:
        raise ValueError(
            f"{name}: pertensor scale (numel=1) not supported, use perchannel/pergroup"
        )
    if s_flat.dim() != 1:
        raise ValueError(
            f"{name}: expected 1D flat scale, got {s_flat.dim()}D shape {tuple(s_flat.shape)}"
        )
    if s_flat.numel() % out_f != 0:
        raise ValueError(
            f"{name}: scale numel ({s_flat.numel()}) not divisible by out_f ({out_f})"
        )
    groups = s_flat.numel() // out_f
    if groups == 0:
        raise ValueError(f"{name}: scale numel ({s_flat.numel()}) < out_f ({out_f})")
    group_size = in_f // groups
    if in_f % group_size != 0:
        raise ValueError(
            f"{name}: in_features ({in_f}) not divisible by inferred group_size ({group_size})"
        )
    return group_size, groups


def _swap_linear_from_sd(
    model: nn.Module,
    sd: dict,
    skip: tuple[str, ...] = DEFAULT_SKIP,
    param_map: dict[str, dict] | None = None,
    target_soc: str = "",
) -> dict:
    """Port a loaded dopt GPTQ sd -> materialize weights -> swap QuantLinear in place.

    Takes an already-loaded sd (from load_dopt_state_dict) to avoid re-reading.
    lm_head is not in ``skip`` -> also quantized.

    Quant params source (priority):
    1. param_map[name] (parsed from dopt_config.json: strategy suffix + _STRATEGY_DEFAULT_PARAMS)
       -> group_size/bit/blocksize/per_channel/weight_algo
    2. fallback:
       - group_size: _infer_group_size (from s numel)
       - bit/unsigned_quant/offset: _read_dopt_quant_meta (from safetensors buffers;
         these are GPTQ runtime state, not stored in dopt_config.json)

    Returns a quant-info dict (scheme/group_size/bit/... for model_config.json).
    """
    n_q = 0
    n_skip = 0
    layer_scheme = None
    bit = uq = None
    group_size = None
    blocksize = per_channel = weight_algo = None
    param_map = param_map or {}
    for name, m in list(model.named_modules()):
        if not isinstance(m, nn.Linear):
            continue
        if any(s in name for s in skip):
            continue
        wkey = f"{name}.weight"
        skey = f"{name}.quant_op.weight_quantizer.s"
        if wkey not in sd or skey not in sd:
            n_skip += 1
            continue
        w_gptq = sd[wkey].float()
        s_flat = sd[skey].float()
        out_f, in_f = w_gptq.shape
        params = param_map.get(name)
        if params is not None and "group_size" in params:
            # from dopt_config.json: group_size/bit/blocksize/per_channel/weight_algo
            # group_size=None means per-output-channel (W8A8): one scale per output row.
            group_size = params["group_size"] or in_f
            if in_f % group_size != 0:
                raise ValueError(
                    f"{name}: in_features ({in_f}) not divisible by group_size "
                    f"from dopt_config ({group_size})"
                )
            groups = in_f // group_size
            if s_flat.numel() != out_f * groups:
                raise ValueError(
                    f"{name}: scale numel ({s_flat.numel()}) != out_f * groups "
                    f"({out_f} * {groups} = {out_f * groups}); dopt_config group_size={group_size} "
                    f"inconsistent with s shape"
                )
            bit_cfg = params.get("bit")
            blocksize = params.get("blocksize")
            per_channel = params.get("per_channel")
            weight_algo = params.get("weight_algo")
        else:
            # fallback: infer group_size from s numel (older output without dopt_config.json, or unconfigured layer)
            group_size, groups = _infer_group_size(s_flat, out_f, in_f, name)
            bit_cfg = None  # bit also falls back to safetensors buffer
        scale2d = s_flat.reshape(out_f, groups)
        # bit/unsigned_quant/offset still read from safetensors buffers (GPTQ runtime state, not in config)
        # config bit takes priority if present, else the safetensors buffer
        bit_sd, uq, offset = _read_dopt_quant_meta(sd, name, out_f, in_f, group_size)
        bit = bit_cfg if bit_cfg is not None else bit_sd
        if uq != 0.0:
            raise ValueError(
                f"{name}: unsigned_quant={uq} (unsigned int4 not supported; "
                "only symmetric uq=0). Re-run dopt with a signed-symmetric strategy."
            )
        if offset is not None and offset.abs().max().item() != 0.0:
            raise NotImplementedError(
                f"{name}: non-zero offset (asymmetric) not supported by "
                "cann_local_lm::quant_matmul (symmetric offset=0 only). Re-run dopt with a "
                "symmetric strategy."
            )
        kernel_group_size = group_size
        if bit == 8:
            layer_scheme = "w8a8"
            if groups != 1:
                raise ValueError(
                    f"{name}: W8A8 requires a per-output-channel scale "
                    f"(numel={out_f}), got {s_flat.numel()} values "
                    f"(group_size={group_size}). Re-run dopt with a per-channel "
                    "8-bit weight strategy such as Quant_W8A8."
                )
            weight_q, weight_scale = materialize_int8_w8a8(w_gptq, s_flat)
            kernel_group_size = 0
        elif bit == 4 and (
            is_ascend_datacenter(target_soc) or is_ascend_edge(target_soc)
        ):
            layer_scheme = "w4a16"
            weight_q, weight_scale = materialize_int4_w4a16(
                w_gptq, scale2d, group_size, scale_dtype=torch.bfloat16
            )
        elif bit == 4:
            layer_scheme = "w4a8"
            weight_q, weight_scale = materialize_int4_per_group_symmetric(
                w_gptq, scale2d, group_size, signed=True, nbits=bit, packed=True
            )
            weight_scale = weight_scale.transpose(-1, -2).contiguous()
        else:
            raise NotImplementedError(f"{name}: weight bit={bit}; expected 4 or 8")

        ql = QuantLinear(
            weight_q,
            weight_scale,
            kernel_group_size,
            bias=m.bias,
            act_quant=layer_scheme != "w4a16",
            scheme=layer_scheme,
        )
        parent, child = _resolve_parent(model, name)
        setattr(parent, child, ql)
        n_q += 1
    scheme_name = {
        "w4a16": "W4A16-antiquant",
        "w8a8": "W8A8-s8s8",
        "w4a8": "W4A8-s8s4",
    }.get(layer_scheme, "unquantized")
    weight_encoding = {
        "w4a16": "int4 packed as int32 [k, n//8] along N (ND) — WeightQuantBatchMatmulV2",
        "w8a8": "int8 [k, n] plain ND, per-output-channel fp32 scale — QuantBatchMatmulV4 group_size=0",
        "w4a8": "nibble-packed int8 [n, k//2], low nibble first",
    }.get(layer_scheme, "unknown")
    op_name = "weight_quant_matmul" if layer_scheme == "w4a16" else "quant_matmul"
    return {
        "scheme": scheme_name,
        "group_size": 0 if layer_scheme == "w8a8" else group_size,
        "bit": bit,
        "blocksize": blocksize,
        "per_channel": per_channel,
        "weight_algo": weight_algo,
        "act_quant": layer_scheme != "w4a16",
        "scope": f"all nn.Linear except {list(skip)}",
        "n_quantized": n_q,
        "n_skipped_no_dopt_key": n_skip,
        "weight_encoding": weight_encoding,
        "op": f"cann_local_lm::{op_name}",
        "dopt_unsigned_quant": uq,
        "offset_supported": "symmetric only (offset=0); non-zero offset rejected",
    }


def swap_from_dopt(
    model: nn.Module,
    dopt_path: str | Path,
    target_soc: str = "",
) -> tuple[dict, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    """One dopt sd load -> Linear swap + Embedding extraction + folded-param refresh.

    Shared by the main process for scene 1 (--quant-path) and scene 2
    (--quant-method gptq|awq): one `load_dopt_state_dict` feeds `_swap_linear_from_sd`
    (Linear swap), `_refresh_folded_params` (AWQ norm-fold params) and
    `swap_embeddings_from_dopt` (Embedding extraction), avoiding double load IO.

    Returns:
        (quant_info, embed_quant):
            quant_info: quant_info field for model_config.json
            embed_quant: {wrapper_fqn: (int8, scale)} for saver host lookup (may be empty)
    """
    sd = load_dopt_state_dict(dopt_path)
    param_map = _read_quant_param_map(dopt_path)
    n_refreshed = _refresh_folded_params(model, sd)
    info = _swap_linear_from_sd(
        model,
        sd,
        skip=DEFAULT_SKIP,
        param_map=param_map,
        target_soc=target_soc,
    )
    info["n_refreshed_params"] = n_refreshed
    info["dopt_path"] = str(dopt_path)
    embed_quant = swap_embeddings_from_dopt(sd, model)
    return info, embed_quant
