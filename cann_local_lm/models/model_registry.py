# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Model registry — maps model names to config/model/weight-loader/wrapper entries."""

from __future__ import annotations

import dataclasses
from typing import Callable

from cann_local_lm.models.export_wrapper import ExportWrapper
from cann_local_lm.models.gemma4 import Gemma4ForCausalLM, Gemma4TextConfig
from cann_local_lm.models.gemma4.export_wrapper import Gemma4ExportWrapper
from cann_local_lm.models.gemma4.modeling_gemma4 import load_gemma4_weights
from cann_local_lm.models.qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from cann_local_lm.models.qwen3_5.export_wrapper import Qwen3_5ExportWrapper
from cann_local_lm.models.qwen3_5.modeling_qwen3_5 import load_qwen3_5_weights


@dataclasses.dataclass
class ModelEntry:
    model_type: str
    config_cls: type
    model_cls: type
    load_weights_fn: Callable
    config_json_key: str | None
    wrapper_cls: type


REGISTRY: dict[str, ModelEntry] = {
    "gemma4": ModelEntry(
        model_type="gemma4_text",
        config_cls=Gemma4TextConfig,
        model_cls=Gemma4ForCausalLM,
        load_weights_fn=load_gemma4_weights,
        config_json_key="text_config",
        wrapper_cls=Gemma4ExportWrapper,
    ),
    "qwen3_5": ModelEntry(
        model_type="qwen3_5_text",
        config_cls=Qwen3_5TextConfig,
        model_cls=Qwen3_5ForCausalLM,
        load_weights_fn=load_qwen3_5_weights,
        config_json_key="text_config",
        wrapper_cls=Qwen3_5ExportWrapper,
    ),
}

_ALIASES: dict[str, str] = {
    "gemma4": "gemma4",
    "gemma-4": "gemma4",
    "qwen3.5": "qwen3_5",
    "qwen3_5": "qwen3_5",
    # dopt can save the inner text configuration as a standalone checkpoint.
    "gemma4_text": "gemma4",
    "qwen3_5_text": "qwen3_5",
}


def get_entry(name: str) -> ModelEntry:
    key = _ALIASES.get(name.lower(), name.lower())
    if key not in REGISTRY:
        raise ValueError(f"Unknown model '{name}', available: {list(REGISTRY)}")
    return REGISTRY[key]


def detect_model_type(hf_config: dict) -> ModelEntry:
    """Auto-detect the model entry from HF config.json's top-level `model_type`."""
    model_type = hf_config.get("model_type")
    if not model_type:
        raise ValueError(
            f"config.json missing 'model_type' field; supported: {available_models()}"
        )
    return get_entry(model_type)


def available_models() -> list[str]:
    return list(REGISTRY)
