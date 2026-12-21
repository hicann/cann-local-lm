#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 从已安装的 .run 包设置环境
CANN_LOCAL_LM="${CANN_LOCAL_LM:-/opt/cann-local-lm}"
source "$HOME/Ascend/cann/set_env.sh"
# 本 ST 面向 Ascend (npu/cpu/gpu)，source 包内 set_env.sh 前设 SOC_VERSION
export SOC_VERSION="${SOC_VERSION:-Ascend910_9362}"
source "${CANN_LOCAL_LM}/set_env.sh" --npu

PYTHON_BIN="${DOPT_PYTHON:-python3}"

exec "${PYTHON_BIN}" "${SCRIPT_DIR}/run_st.py" "$@"
