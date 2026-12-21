#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# set_env_export.sh — ① converter env (已合并到 set_env.sh, 此为 back-compat 薄 wrapper)
# converter+compile 现复用一套: source scripts/cann_lm_compile/set_env.sh
# 用法: source scripts/cann_lm_compile/set_env_export.sh   (等价 source scripts/cann_lm_compile/set_env.sh)
_CANN_LM_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${_CANN_LM_ENV_DIR}/set_env.sh"
