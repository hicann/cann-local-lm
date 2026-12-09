#!/usr/bin/env python
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# -*- coding: utf-8 -*-
# Copyright Huawei Technologies Co., Ltd. 2026. All rights reserved
import copy


strategy_dict = {
    "float": {},
    "Quant_aigc_ptq": {
        "weight": {
            "bit": 8,
            "per_channel": True,
            "weight_algo": "min_max",
        },
        "input": {
            "bit": 8,
            "per_channel": False,
            "input_algo": "ema_min_max",
            "unsigned_quant": True,
        },
    },
    "Quant_aigc_qat": {
        "weight": {
            "bit": 8,
            "per_channel": True,
            "weight_algo": "omni_min_max",
        },
        "input": {
            "bit": 8,
            "per_channel": False,
            "input_algo": "omni_min_max",
            "unsigned_quant": True,
        },
    },
    "Quant_W8A8": {
        "weight": {
            "bit": 8,
            "per_channel": True,
            "weight_algo": "min_max",
        },
        "input": {
            "bit": 8,
            "per_channel": False,
            "input_algo": "dyn_s8",
            "unsigned_quant": False,
        },
    },
    "Quant_INT8-4_ECO": {
        "weight": {
            "blocksize": 128,
            "group_size": 128,
            "bit": 4,
            "per_channel": True,
            "weight_algo": "omni_group_min_max",
        },
        "input": {
            "bit": 8,
            "per_channel": False,
            "input_algo": "dyn_s8",
            "unsigned_quant": False,
        },
    },
    "Quant_Embed_MinMax": {
        "weight": {
            "bit": 8,
            "per_channel": True,
            "weight_algo": "min_max",
            "fp16": True,
            "tie_lmhead": False,
        }
    },
    "Quant_Dummy": {"quant_info": "default version"},
}


def get_optimize_cfg(quant_strategy):
    group_size = None
    if ";" in quant_strategy:
        quant_strategy, group_size = quant_strategy.split(";")

    if quant_strategy not in strategy_dict:
        raise Exception(f"not support {quant_strategy}")
    cfg = copy.deepcopy(strategy_dict.get(quant_strategy, dict()))

    if group_size:
        parsed_group_size = int(group_size)
        if parsed_group_size <= 0:
            raise ValueError(f"group_size must be positive, got {parsed_group_size}")
        cfg["weight"]["group_size"] = parsed_group_size
    return cfg
