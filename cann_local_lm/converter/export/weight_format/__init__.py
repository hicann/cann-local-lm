# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Weight format transform (ND <-> FractNZ) + rule resolution.

layout.nd2nz: [M,K] ND -> FractNZ block-major (Stage 1, fp16/bf16/int8).
rules.resolve_format: name_pattern + op_type -> format config (load_rules reads shipped json).
"""

from .layout import nd2nz
from .rules import load_rules, resolve_format

__all__ = ["nd2nz", "load_rules", "resolve_format"]
