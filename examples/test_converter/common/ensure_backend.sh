#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# ensure_backend.sh — 确保 libtorch_delegate_backend.so 就绪 (幂等, 缺失自动 build_cpp.sh)
# 依赖: PROJECT_ROOT, ASCEND_HOME_PATH (由 check_env.sh 设)
ensure_backend() {
  if [[ -f "${BACKEND_LIB}" ]]; then
    echo "[env] ✓ backend lib: ${BACKEND_LIB##*/}"
    return 0
  fi
  echo "[env] backend .so 缺失, 自动构建 (build_cpp.sh)..."
  if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then echo "[env] ✗ ASCEND_HOME_PATH 未设"; return 1; fi
  bash "${PROJECT_ROOT}/scripts/cann_lm_compile/build_cpp.sh" --target torch_delegate_backend --no-tests --no-om \
    || { echo "[env] ✗ build_cpp.sh 失败"; return 1; }
  [[ -f "${BACKEND_LIB}" ]] || { echo "[env] ✗ build 后 .so 仍不存在: ${BACKEND_LIB}"; return 1; }
  echo "[env] ✓ backend lib (built): ${BACKEND_LIB##*/}"
}
