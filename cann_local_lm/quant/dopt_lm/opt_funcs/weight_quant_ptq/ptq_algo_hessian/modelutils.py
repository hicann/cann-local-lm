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
import os
import torch
import torch.nn as nn


SUPPORTED_DEVICE_TYPES = {"cpu", "cuda", "npu"}
DEVICE_TYPE = os.getenv("DEVICE", "cuda").strip().lower()
if DEVICE_TYPE not in SUPPORTED_DEVICE_TYPES:
    supported = ", ".join(sorted(SUPPORTED_DEVICE_TYPES))
    raise ValueError(
        f"Unsupported DEVICE={DEVICE_TYPE!r}; expected one of: {supported}"
    )
if DEVICE_TYPE == "npu":
    import torch_npu  # noqa: F401 - registers the torch.npu backend

DEV = torch.device(DEVICE_TYPE)


def empty_device_cache():
    if DEVICE_TYPE == "npu":
        torch.npu.empty_cache()
    elif DEVICE_TYPE == "cuda":
        torch.cuda.empty_cache()


def synchronize_device():
    if DEVICE_TYPE == "npu":
        torch.npu.synchronize()
    elif DEVICE_TYPE == "cuda":
        torch.cuda.synchronize()


def find_layers(module, layers=None, name=""):
    if layers is None:
        layers = [nn.Conv2d, nn.Linear]
    if type(module) in layers:
        return {name: module}
    res = {}
    for name1, child in module.named_children():
        res.update(
            find_layers(
                child, layers=layers, name=name + "." + name1 if name != "" else name1
            )
        )
    return res
