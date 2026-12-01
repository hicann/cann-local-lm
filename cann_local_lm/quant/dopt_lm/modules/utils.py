# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# !/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Stage1 minimal: only get_quantizer_cfg is used by Qlinear / QEmbedding.
import torch


def get_quantizer_cfg(cfg):
    if cfg is None:
        cfg = dict()
    weight_quantizer_cfg = cfg.get("weight")
    input_quantizer_cfg = cfg.get("input")
    output_quantizer_cfg = cfg.get("output")

    return weight_quantizer_cfg, input_quantizer_cfg, output_quantizer_cfg
