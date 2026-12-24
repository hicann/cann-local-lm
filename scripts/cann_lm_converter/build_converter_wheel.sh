#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -euo pipefail
#=============================================================================
# build_converter_wheel.sh — 打 converter wheel (含 vendored torch_delegate)
#
# 单一配置: 仓里 scripts/cann_lm_converter/pyproject.toml 即唯一打包配置。
#   - package-dir 把 cann_local_lm / dopt_lm / torch_delegate 源码映射进来;
#   - packages 显式含 torch_delegate.* (不含 cann_local_lm.engine, engine 单独打 wheel)。
# 调试与发布同一份 wheel: 改 td 源码后重跑本脚本即可, 无需单独安装/editable td。
#
# 前置: 构建 env 需 setuptools>=68 (PEP 621 [project] 表) + wheel;
#       用 --no-build-isolation 离线构建, 不联网拉 build-system requires。
# 用法: bash scripts/cann_lm_converter/build_converter_wheel.sh
# 产物: $REPO/build_out/cann_local_lm-*.whl (含 vendored torch_delegate)
#=============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
DIST="${DIST:-$REPO/build_out}"

# Python: 优先 CONVERTER_PYTHON (P1 venv); 否则系统 python3。打 wheel 只需 setuptools+wheel, 不需 torch。
if [[ -n "${CONVERTER_PYTHON:-}" && -x "${CONVERTER_PYTHON}" ]]; then
    PY="${CONVERTER_PYTHON}"
else
    PY="python3"
fi

mkdir -p "$DIST"
# 清理 setuptools 增量残留 (build/ 与 *.egg-info 会把旧文件打进 wheel, 造成内容不确定)
rm -rf "$SCRIPT_DIR/build" "$SCRIPT_DIR"/*.egg-info

echo "### build cann-local-lm (converter + models + dopt_lm + vendored torch_delegate)"
"$PY" -m pip wheel "$SCRIPT_DIR" --no-deps --no-build-isolation -w "$DIST" 2>&1 | tail -5

# 校验产物: setuptools<68 读不到 [project] 会打成 UNKNOWN-0.0.0 空包 (文件名不匹配 glob → 报错)
WHL="$(ls -1 "$DIST"/cann_local_lm-*.whl 2>/dev/null | grep -v engine | head -1 || true)"
[[ -n "$WHL" ]] || { echo "ERROR: cann_local_lm wheel 构建失败 (检查构建 env 的 setuptools>=68 + wheel)" >&2; exit 1; }

echo ""
echo "=== build_out/ ==="
ls -la "$WHL" | awk '{print "  "$5, $9}'
