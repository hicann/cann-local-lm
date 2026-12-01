#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# ensure_third_party.sh — 确保 output/third_party (json/gtest/makeself) 就绪 (幂等, 缺失自动 build)
# 依赖: PROJECT_ROOT (由 check_env.sh 设)
ensure_third_party() {
  if [[ -d "${PROJECT_ROOT}/output/third_party/json" ]]; then
    echo "[env] ✓ third_party: json/gtest/makeself"
    return 0
  fi
  echo "[env] third_party 缺失, 自动构建 (build_third_party.sh)..."
  bash "${PROJECT_ROOT}/scripts/cann_lm_compile/build_third_party.sh" \
    || { echo "[env] ✗ build_third_party.sh 失败"; return 1; }
  [[ -d "${PROJECT_ROOT}/output/third_party/json" ]] || { echo "[env] ✗ build 后 third_party 仍缺失"; return 1; }
  echo "[env] ✓ third_party (built)"
}
