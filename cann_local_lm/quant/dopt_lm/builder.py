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
from .common_tools.register import Register

Quantizers = Register("Quantizers")
OPT_OPS = Register("OptimizedOps")


def init_builder(quantizer_path=None):
    """init all essential funcs"""
    root = os.path.dirname(__file__)
    register_libs = [
        "modules",
        "quantizer",
    ]
    for lib in register_libs:
        Register.file_import(os.path.join(root, lib), recursive=True)
    if quantizer_path is not None:
        if not os.path.isabs(quantizer_path):
            raise Exception("Please input an absolute path.")
        for quantizer_file in os.listdir(quantizer_path):
            quantizer_file_local = os.path.join(quantizer_path, quantizer_file)
            if quantizer_file_local[-3:] in {".py", ".so"}:
                Register.file_import(quantizer_file_local, recursive=True)
