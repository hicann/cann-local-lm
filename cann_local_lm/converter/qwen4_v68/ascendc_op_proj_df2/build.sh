#!/usr/bin/env bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
set -euo pipefail

if [ -z "${BASE_LIBS_PATH:-}" ]; then
    if [ -z "${ASCEND_HOME_PATH:-}" ]; then
        if [ -z "${ASCEND_AICPU_PATH:-}" ]; then
            echo "ERROR: set ASCEND_HOME_PATH (e.g. source <cann_root>/set_env.sh) before running build.sh" >&2
            exit 1
        else
            export ASCEND_HOME_PATH="${ASCEND_AICPU_PATH}"
        fi
    else
        export ASCEND_HOME_PATH="${ASCEND_HOME_PATH}"
    fi
else
    export ASCEND_HOME_PATH="${BASE_LIBS_PATH}"
fi

echo "using ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}"
script_path="$(realpath "$(dirname "$0")")"

BUILD_DIR="${BUILD_DIR:-build_out}"
mkdir -p "${BUILD_DIR}"
rm -rf "${BUILD_DIR:?}"/*

cmake_version="$(cmake --version | grep "cmake version" | awk '{print $3}')"
extra_args=(
    "-DASCEND_CANN_PACKAGE_PATH=${ASCEND_HOME_PATH}"
)
if [ -n "${ASCEND_COMPUTE_UNIT:-}" ]; then
    extra_args+=("-DASCEND_COMPUTE_UNIT=${ASCEND_COMPUTE_UNIT}")
fi

if [ "${cmake_version}" \< "3.19.0" ]; then
    # shellcheck disable=SC2046
    opts="$(python3 "${ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake/fwk_modules/util/preset_parse.py" "${script_path}/CMakePresets.json")"
    # shellcheck disable=SC2086
    cmake -S "${script_path}" -B "${BUILD_DIR}" ${opts} "${extra_args[@]}"
else
    cmake -S "${script_path}" -B "${BUILD_DIR}" --preset=default "${extra_args[@]}"
fi

cmake --build "${BUILD_DIR}" --target binary package -j"$(nproc)"
