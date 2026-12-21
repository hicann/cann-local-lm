#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# 算子级 NPU 验证 — Step 2: cann_lm_compile epair → OM (CANN env: source scripts/cann_lm_compile/set_env_cann.sh)
set -euo pipefail
EPAIR_DIR="${1:?usage: compile_om.sh <epair_dir>}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
COMPILE_BIN="${PROJECT_ROOT}/build/cann_lm_compile"
[[ -x "${COMPILE_BIN}" ]] || { echo "[compile_om] cann_lm_compile 未构建: ${COMPILE_BIN} (跑 bash scripts/build.sh cpp)"; exit 1; }
# cann_lm_compile 退出时 GE teardown 可能 abort, 用 || true 容错, 以 .om 存在判定
"${COMPILE_BIN}" "${EPAIR_DIR}/ep_json_with_ascend_ir.json" "${EPAIR_DIR}/weight_info.json" "${EPAIR_DIR}/op_model" || true
OM="${EPAIR_DIR}/op_model.om"
if [[ -f "${OM}" ]]; then
  echo "[compile_om] ${OM} ($(ls -lh "${OM}" | awk '{print $5}'))"
else
  echo "[compile_om] FAIL: OM 未生成 (${EPAIR_DIR})"; exit 1
fi
