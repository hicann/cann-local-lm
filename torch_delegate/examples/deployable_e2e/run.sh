#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
# End-to-end deployable example:
#   annotated.epair -> deployable.epair -> td::aot::LoadEpair
#
# Usage: ./run.sh <build_dir> [bin_dir]
#   build_dir : torch_delegate 的构建目录，须以 -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=ON 配置
#               （示例目标输出在 <build_dir>/examples/deployable_e2e）
#   bin_dir   : 可选，显式指定 compile_deployable / run_deployable 所在目录
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${1:?usage: run.sh <build_dir> [bin_dir]}"
BIN_DIR="${2:-${BUILD_DIR}/examples/deployable_e2e}"
WORK_DIR="$(mktemp -d)"

# BUILD_TESTS=ON 的测试树里这两个二进制链接的是 GE/CANN stub（RUNPATH 指向 *stub* 目录），
# 跑在桩上而不是真实 CANN 上：这种产物不能用于真机端到端验证，直接拒绝而不是给出误导性的结果。
for tool in compile_deployable run_deployable; do
    if [ ! -x "${BIN_DIR}/${tool}" ]; then
        echo "error: ${BIN_DIR}/${tool} not found; configure with -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=ON" >&2
        exit 1
    fi
    # 测试树的 RPATH 指向 tests/cpp/ge_stub/lib64 与 tests/cpp/cann_stub/lib64（GE / CANN 桩）；
    # 正常构建的 RPATH 不含这两个目录（libtorch 查找模块暂存的 stub_lib 与此无关）。
    if readelf -d "${BIN_DIR}/${tool}" 2>/dev/null | grep -Ei 'RPATH|RUNPATH' | grep -Eq 'tests/cpp/(ge_stub|cann_stub)'; then
        echo "error: ${BIN_DIR}/${tool} was built against test stubs (stub RPATH detected);" >&2
        echo "       rebuild with -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=ON to run on a real NPU" >&2
        exit 1
    fi
done

python3 "${SCRIPT_DIR}/export.py" "${WORK_DIR}/annotated.epair" "${WORK_DIR}"
"${BIN_DIR}/compile_deployable" "${WORK_DIR}/annotated.epair" "${WORK_DIR}/deployable.epair"
"${BIN_DIR}/run_deployable" "${WORK_DIR}/deployable.epair" "${WORK_DIR}" 2 1

echo "example artifacts: ${WORK_DIR}"
