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
# install.sh — P1 converter venv 一键安装 (PURE_PY 模式, 零 CANN)
#
# 替代 build_guide.md 手动步骤:
#   旧: cp -a torch_delegate deps/torch-delegate && ./build.sh (C++ 编译)
#       → clone torchair && build.sh -c (编译 .so) → 装 whl + 补依赖
#   新: 本脚本 (纯 pip, 不编 C++, 不编 .so, 不需 CANN)
#
# torchair 来源: torch_npu 自带 vendored torchair (torch_npu/dynamo/torchair/),
#                td _load_lite_torchair 自动加载, 不需单独装 torchair。
#
# 用法:
#   python3 -m venv .venv && . .venv/bin/activate
#   bash scripts/cann_lm_converter/install.sh
#
# 环境覆盖:
#   TORCH_VERSION       (硬编码默认值, 回退 2.9.0)
#   TORCH_NPU_VERSION   (硬编码默认值, 回退 2.9.0.post9)
#   CONVERTER_PYTHON    (默认当前激活的 python)
#=============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd 2>/dev/null || echo "")"

# ── 版本 (环境变量覆盖优先; 默认值须与 scripts/cann_lm_compile/build.conf 的 TORCH_VERSION 保持一致) ──
TORCH_VERSION="${TORCH_VERSION:-2.9.0}"
TORCH_NPU_VERSION="${TORCH_NPU_VERSION:-2.9.0.post9}"

# ── python / pip (用当前激活的 venv) ──
PY="${CONVERTER_PYTHON:-$(command -v python 2>/dev/null || command -v python3)}"
PIP="$(dirname "$PY")/pip"
export CONVERTER_PYTHON="$PY"

HUAWEI_PYPI="https://ascend.devcloud.huaweicloud.com/pypi/simple/"
PYTORCH_CPU_INDEX="https://download.pytorch.org/whl/cpu"

# ── cann_local_lm wheel 查找优先级 ──
# 1. 环境变量 CANN_LM_WHEEL (用户指定)
# 2. /opt/cann-local-lm/wheels/cann_local_lm-*.whl (.run 解压后, 部署态)
# 3. ${SCRIPT_DIR}/wheels/cann_local_lm-*.whl (.run 解压到自定义目录时 install.sh 同目录可能有 wheels/)
# 4. ${REPO}/build_out/cann_local_lm-*.whl (开发态, 跑过 build.sh wheel)
find_cann_lm_wheel() {
    local cw=""
    # 1. 环境变量
    if [[ -n "${CANN_LM_WHEEL:-}" && -f "${CANN_LM_WHEEL}" ]]; then
        cw="$CANN_LM_WHEEL"
    fi
    # 2. /opt/cann-local-lm/wheels/
    if [[ -z "$cw" ]]; then
        cw="$(ls /opt/cann-local-lm/wheels/cann_local_lm-*.whl 2>/dev/null | grep -v engine | head -1 || true)"
    fi
    # 3. install.sh 同目录 wheels/ (.run 解压到自定义目录)
    if [[ -z "$cw" && -n "${SCRIPT_DIR:-}" ]]; then
        cw="$(ls "${SCRIPT_DIR}/wheels"/cann_local_lm-*.whl 2>/dev/null | grep -v engine | head -1 || true)"
    fi
    # 4. ${REPO}/build_out/ (开发态)
    if [[ -z "$cw" && -n "${REPO:-}" ]]; then
        cw="$(ls "${REPO}/build_out"/cann_local_lm-*.whl 2>/dev/null | grep -v engine | head -1 || true)"
    fi
    echo "$cw"
}

_ok()   { printf '  ✓ %s\n' "$1"; }
_ng()   { printf '  ✗ %s\n' "$1" >&2; }
_step() { printf '▶ %s\n' "$1"; }
_skip() { printf '  · %s (跳过)\n' "$1"; }

# 从中性 cwd 检查 import (避免 cwd 源码树误报命名空间包)
_have() { ( cd /tmp && "$PY" -c "import $1" 2>/dev/null ); }

echo "### P1 converter venv 安装 (PURE_PY, 零 CANN)"
echo "  python:      $PY"
echo "  torch:       ${TORCH_VERSION}+cpu"
echo "  torch_npu:   ${TORCH_NPU_VERSION} (含 vendored torchair)"
echo "  td:          纯 py wheel (不编 C++)"
echo ""

# ── 一条 pip install 装 torch + torch_npu + cann_local_lm(含 vendored td) + 运行时依赖 ──
# 多 extra-index-url 合并查找: torch 从 PyTorch CPU index, torch-npu 从华为云, 运行时依赖从默认 PyPI.
# cann_local_lm wheel 已 vendor torch_delegate Python 源码 (PURE_PY, 不含 C++ backend).
# cann_local_lm wheel 声明了 transformers/safetensors/pyyaml/packaging/datasets/cloudpickle/protobuf==3.20.3.
if _have cann_local_lm.converter && _have torch_npu && _have torch_delegate; then
    _skip "torch + torch_npu + cann_local_lm + torch_delegate (已装)"
else
    _step "装 torch + torch_npu + cann_local_lm(含 vendored td) + 运行时依赖"
    cw="$(find_cann_lm_wheel)"
    if [[ -z "$cw" ]]; then
        _ng "未找到 cann_local_lm-*.whl; 解压 .run 包到 /opt/cann-local-lm 或跑 'bash build.sh --pkg'/'bash build.sh wheel' 产出"
        _ng "或用 CANN_LM_WHEEL=/path/to/cann_local_lm-*.whl 指定"
        exit 1
    fi
    echo "  wheel: $cw"
    "$PIP" install \
        --extra-index-url "$PYTORCH_CPU_INDEX" \
        --extra-index-url "$HUAWEI_PYPI" \
        torch==${TORCH_VERSION}+cpu torch-npu==${TORCH_NPU_VERSION} \
        "$cw"
    _ok "torch + torch_npu + cann_local_lm + torch_delegate installed"
fi

echo ""
_ok "P1 converter env 就绪 (PURE_PY, 零 CANN)"
echo ""
echo "  使用:"
echo "    export TORCH_DEVICE_BACKEND_AUTOLOAD=0"
echo "    export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python"
echo "    cllm-converter --hf-path <model> --output-dir <out> ..."
echo ""
if [[ -f "${REPO:-}/build.sh" ]]; then
    echo "  校验: CONVERTER_PYTHON=$PY bash build.sh check"
else
    echo "  校验: cllm-converter --help  (部署态无 build.sh, 确认入口可用)"
fi
