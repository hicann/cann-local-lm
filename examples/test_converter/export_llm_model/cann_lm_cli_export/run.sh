#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

#
# run.sh — 用 cann_lm_converter.py CLI 把 gemma4/qwen3.5 导出为 epair
#
# 用法:
#   bash run.sh                          # 导出全部两模型 (single 模式)
#   bash run.sh "qwen3_5"               # 导出指定模型
#   MODE=prefill-decode bash run.sh gemma4   # prefill-decode 模式 (prefill+decode 两图)
#   DTYPE=float16 bash run.sh            # 指定 dtype (默认空=按 target-soc 派生: Ascend→bf16, Kirin→fp16)
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${ROOT_DIR}/../../../.." && pwd)"
CONVERTER="${PROJECT_ROOT}/cann_local_lm/converter/cann_lm_converter.py"

source "$PROJECT_ROOT/scripts/cann_lm_compile/set_env_export.sh"

PYTHON="${CONVERTER_PYTHON}"

# model -> HF path（由调用方 export；只要求实际导出的模型）
hf_path_of() {
  case "$1" in
    gemma4)  echo "${GEMMA4_HF_PATH:-}" ;;
    qwen3_5) echo "${QWEN3_5_HF_PATH:-}" ;;
    *)       echo "" ;;
  esac
}

MODE="${MODE:-single}"
DTYPE="${DTYPE:-}"   # 空=converter 按 --target-soc 派生 (Ascend→bf16, Kirin→fp16); float16/float32 覆盖
SEQ_LEN="${SEQ_LEN:-64}"
NUM_LAYERS="${NUM_LAYERS:-}"
MODELS="${1:-gemma4 qwen3_5}"

cd "${ROOT_DIR}"

for m in ${MODELS}; do
  HF_PATH="$(hf_path_of "${m}")"
  if [[ -z "${HF_PATH}" ]]; then
    case "${m}" in
      gemma4|qwen3_5) echo "[✗] 未设 ${m^^}_HF_PATH (请 export ${m^^}_HF_PATH=<model dir>)" ;;
      *) echo "[✗] unknown model '${m}', available: gemma4 qwen3_5" ;;
    esac
    exit 1
  fi
  echo ""
  echo "========================================"
  echo " cann_lm_converter.py: ${m}"
  echo "   HF:    ${HF_PATH}"
  echo "   mode:  ${MODE}  dtype: ${DTYPE}${NUM_LAYERS:+  layers: ${NUM_LAYERS}}"
  echo "========================================"
  out="${ROOT_DIR}/epair_${m}"
  rm -rf "${out}"
  args=(--hf-path "${HF_PATH}" --output-dir "${out}")
  [[ -n "${DTYPE:-}" ]] && args+=(--dtype "${DTYPE}")
  if [[ "${MODE}" == "prefill-decode" ]]; then
    args+=(--mode prefill-decode)
  else
    args+=(--mode single)
  fi
  [[ -z "${NUM_LAYERS}" ]] || args+=(--num-layers "${NUM_LAYERS}")
  "${PYTHON}" "${CONVERTER}" "${args[@]}"
done

echo ""
echo "========================================"
echo " Export done: ${MODELS} (mode=${MODE})"
echo "========================================"

# 验证产物
echo ""
"${PYTHON}" "${ROOT_DIR}/verify.py" ${MODELS}
