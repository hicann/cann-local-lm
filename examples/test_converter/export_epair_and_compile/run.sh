#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

#
# run.sh — epair 导出 + OM 编译 (cann_lm_compile) 一键式验证
#
# 前置: .run 包已安装到 /opt/cann-local-lm/, cann_local_lm whl 已装进 P1 venv
#
# 流程: [1] 环境检查 → [2] 导出 epair → [3] cann_lm_compile 编译 OM
#
# 用法:  bash run.sh [simple|addrmsnorm]   (默认 simple)
#
set -euo pipefail

MODEL="${1:-simple}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── 环境设置: 已安装的 .run 包, 或源码仓 (scripts/cann_lm_compile/set_env.sh + build/cann_lm_compile) ──
CANN_LOCAL_LM="${CANN_LOCAL_LM:-/opt/cann-local-lm}"
PROJECT_ROOT="$(cd "${ROOT_DIR}/../../.." && pwd)"
source "$HOME/Ascend/cann/set_env.sh"
DEFAULT_PYTHON="${PROJECT_ROOT}/deps/torch-delegate/.venv/bin/python"
if [[ -f "${CANN_LOCAL_LM}/set_env.sh" ]]; then
  source "${CANN_LOCAL_LM}/set_env.sh"
  COMPILE_BIN="${CANN_LOCAL_LM}/cann_lm_compile"
else
  source "${PROJECT_ROOT}/scripts/cann_lm_compile/set_env.sh"
  COMPILE_BIN="${PROJECT_ROOT}/build/cann_lm_compile"
fi
[[ -x "${DEFAULT_PYTHON}" ]] || DEFAULT_PYTHON="/path/to/venv/bin/python"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export CONVERTER_PYTHON="${CONVERTER_PYTHON:-${DEFAULT_PYTHON}}"

PYTHON="${CONVERTER_PYTHON}"

phase() { echo ""; echo "==== $1 ===="; }
ok()   { echo "  [✓] $1"; }
warn() { echo "  [!] $1"; }
die()  { echo "  [✗] $1"; exit 1; }

# ── 模型注册 ──
case "${MODEL}" in
  simple)
    EXPORT_CMD=("${PYTHON}" "${ROOT_DIR}/export_and_save_epair.py")
    COMPILE_CMD=()
    EPAIR_DIR="${ROOT_DIR}/epair_model"
    ;;
  addrmsnorm)
    GEN="${ROOT_DIR}/export_addrmsnorm_model/generate"
    EXPORT_CMD=("${PYTHON}" "${ROOT_DIR}/export_addrmsnorm_model/export_addrmsnorm_model.py" \
                  export --output "${GEN}/addrmsnorm.pt2" --device cpu)
    COMPILE_CMD=("${PYTHON}" "${ROOT_DIR}/export_addrmsnorm_model/export_addrmsnorm_model.py" \
                  compile --ep-path "${GEN}/addrmsnorm.pt2" --output-dir "${GEN}/addrmsnorm_epair")
    EPAIR_DIR="${GEN}/addrmsnorm_epair"
    ;;
  *)
    die "unknown model '${MODEL}', supported: simple | addrmsnorm"
    ;;
esac

# =========================================================
phase "环境检查 (${MODEL})"
# =========================================================
ok "CANN ${ASCEND_HOME_PATH}"
ok "SOC_VERSION=${SOC_VERSION}"
[[ -x "${PYTHON}" ]] || die "CONVERTER_PYTHON 不存在: ${PYTHON} (export CONVERTER_PYTHON=/path/to/venv/bin/python)"
ok "python: ${PYTHON}"
"${PYTHON}" - <<'PY' 2>&1 | while IFS= read -r line; do echo "  ${line}"; done
import torch, importlib.util as u
print(f"[✓] torch {torch.__version__}")
for m in ("torchair", "torch_delegate", "cann_local_lm"):
    print(f"[{'✓' if u.find_spec(m) else '✗'}] {m} {'importable' if u.find_spec(m) else 'MISSING'}")
PY
[[ -x "${COMPILE_BIN}" ]] || die "cann_lm_compile 不存在: ${COMPILE_BIN} (装 .run 包, 或源码仓 bash build.sh cpp)"
ok "cann_lm_compile: ${COMPILE_BIN}"

# =========================================================
phase "导出模型 → epair"
# =========================================================
"${EXPORT_CMD[@]}"
if [[ ${#COMPILE_CMD[@]} -gt 0 ]]; then
  "${COMPILE_CMD[@]}"
fi
[[ -f "${EPAIR_DIR}/ep_json_with_ascend_ir.json" ]] || die "epair 未生成: ${EPAIR_DIR}"
ok "epair: ${EPAIR_DIR}"

# =========================================================
phase "OM 编译 (cann_lm_compile: epair → OM)"
# =========================================================
# cann_lm_compile 用 quick_exit 规避 GE 库静态析构, 正常退出码 0
"${COMPILE_BIN}" \
  "${EPAIR_DIR}/ep_json_with_ascend_ir.json" \
  "${EPAIR_DIR}/weight_info.json" \
  "${EPAIR_DIR}/${MODEL}" 2>&1 | grep -vE "^\[INFO\]" || true

OM_FILE="${EPAIR_DIR}/${MODEL}.om"
[[ -f "${OM_FILE}" ]] || OM_FILE="${EPAIR_DIR}/${MODEL}.omc"   # Kirin 链路产物为 .omc
if [[ -f "${OM_FILE}" ]]; then
  ok "$(basename "${OM_FILE}") ($(ls -lh "${OM_FILE}" | awk '{print $5}'))"
else
  die "${OM_FILE} 未产出 (见上方日志)"
fi

echo ""
echo "==== 验证通过 (${MODEL}) ===="
