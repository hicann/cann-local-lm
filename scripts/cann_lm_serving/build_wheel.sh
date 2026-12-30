#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail
#=============================================================================
# build_wheel.sh — 打包 cann-local-lm-serving whl (HTTP Server 发行包)
#
# 用法: bash scripts/cann_lm_serving/build_wheel.sh
# 产物: $REPO/build_out/cann_local_lm_serving-*.whl
#=============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
PY_SRC="$REPO/cann_local_lm/serving/python"
DIST="${DIST:-$REPO/build_out}"
mkdir -p "$DIST"

PIP="${PIP:-python3 -m pip}"

rm -rf "$REPO/scripts/cann_lm_serving/build" "$REPO/scripts/cann_lm_serving/cann_local_lm_serving.egg-info"
echo "### build cann-local-lm-serving (OpenAI 兼容 HTTP 服务)"
echo "  源: $PY_SRC"
echo "  pip: $PIP"
(cd "$REPO/scripts/cann_lm_serving" && $PIP wheel . --no-deps --no-build-isolation -w "$DIST")
echo ""
echo "=== build_out/ ==="
ls -la "$DIST"/cann_local_lm_serving-*.whl 2>/dev/null | awk '{print "  "$5, $9}' \
  || { echo "  ✗ 无 cann_local_lm_serving-*.whl"; exit 1; }
