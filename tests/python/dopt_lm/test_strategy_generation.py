# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import json

import torch

from cann_local_lm.quant import dopt_wrapper
from cann_local_lm.converter import swap


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)
        self.lm_head = torch.nn.Linear(4, 4)
        self.embed_tokens = torch.nn.Embedding(8, 4)


def test_automatic_generators_use_canonical_int8_4_eco_strategy():
    model = ToyModel()

    strategies = dopt_wrapper.build_layer_strategy(model, "toy")

    assert strategies["proj"]["quant_strategy"] == "Quant_INT8-4_ECO"
    assert strategies["lm_head"]["quant_strategy"] == "Quant_INT8-4_ECO"
    assert strategies["embed_tokens"]["quant_strategy"] == "Quant_Embed_MinMax"


def test_converter_reads_int8_4_eco_defaults_and_group_override(tmp_path):
    config_path = tmp_path / "dopt_config.json"
    config_path.write_text(
        json.dumps(
            {
                "layer_strategy": {
                    "proj": {"quant_strategy": "Quant_INT8-4_ECO"},
                    "proj_override": {"quant_strategy": "Quant_INT8-4_ECO;64"},
                }
            }
        )
    )

    params = swap._read_quant_param_map(config_path)

    assert params["proj"] == {
        "group_size": 128,
        "bit": 4,
        "blocksize": 128,
        "per_channel": True,
        "weight_algo": "omni_group_min_max",
    }
    assert params["proj_override"]["group_size"] == 64
