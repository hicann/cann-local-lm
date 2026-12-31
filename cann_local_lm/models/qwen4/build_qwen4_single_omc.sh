#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# AIR=1 uses CANN 9.3 ATC and a compiler built with --export-air support.
# Build the matching providers with fused_ops/build_ops.sh all. Set
# EXTRA_OPPS to the X90 MatMulV3/RmsNorm vendor directory if absent from OPP.
# Optional: EXTRA_PREFILL_ROWS=8192,128. DRAFT_PREFILL_ROWS=2048 caps each
# MTP3 draft prefill invocation independently of the target gears. To reuse a bank,
# supply both AIR_BANK=.../weight/weight_0.weight and AIR_LAYOUT=.../weight_layout.json.
set -euo pipefail
export ASCEND_RT_VISIBLE_DEVICES=""

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAPACITY="${CAPACITY:-262144}"
LAYERS="${LAYERS:-all}"
PREFILL_ROWS="${PREFILL_ROWS:-2048}"
INTERLEAVED_W4A8_UNIFIED="${INTERLEAVED_W4A8_UNIFIED:-1}"

: "${WORK:?Set WORK to the Qwen4 build workspace directory}"
: "${PROVIDERS_SRC:?Set PROVIDERS_SRC to the base X90 providers directory}"
: "${COMPILER:?Set COMPILER to GE compiler binary}"
CANN_ENV="${CANN_ENV:-${ASCEND_HOME_PATH:+${ASCEND_HOME_PATH}/set_env.sh}}"
: "${CANN_ENV:?Set CANN_ENV or ASCEND_HOME_PATH}"
if [[ -z "${ASCEND_OPP_PATH:-}" ]]; then
  _resolved_opp="$(bash -c 'source "$1" >/dev/null 2>&1 && printf "%s" "${ASCEND_OPP_PATH:-}"' _ "${CANN_ENV}")"
  if [[ -n "${_resolved_opp}" ]]; then
    export ASCEND_OPP_PATH="${_resolved_opp}"
  fi
fi

STAGE_DIR="${STAGE_DIR:-${WORK}/qwen4_stage_${CAPACITY}}"
G128_DIR="${G128_DIR:-${WORK}/g128}"
CHECKPOINT="${CHECKPOINT:-${WORK}/source}"
EXPERTS_ROOT="${EXPERTS_ROOT:-${WORK}/qwen4_weights_autoround}"
PROVIDERS_OUT="${PROVIDERS_OUT:-${WORK}/providers_${CAPACITY}}"
EMBEDDINGS="${EMBEDDINGS:-${WORK}/embeddings.bin}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
RELOCATE_PY="${RELOCATE_PY:-${PYTHON_BIN}}"
OUT_RUN="${OUT_RUN:-${WORK}/qwen4_${LAYERS}_cap${CAPACITY}_run}"
OUT_PKG="${OUT_PKG:-${WORK}/qwen4_${LAYERS}_cap${CAPACITY}_pkg}"
DEVICE_DIR="${DEVICE_DIR:-/data/local/tmp/qwen4_256k}"

if [[ ! -f "${PROVIDERS_OUT}/providers.json" ]]; then
  echo "[1/2] Building kCapacity=${CAPACITY} operator packages -> ${PROVIDERS_OUT}..."
  "${PYTHON_BIN}" -u "${SCRIPT_DIR}/build_providers_cap.py" \
    --source-root "${SCRIPT_DIR}" \
    --stage-dir "${STAGE_DIR}" \
    --capacity "${CAPACITY}" \
    --providers-src "${PROVIDERS_SRC}" \
    --output "${PROVIDERS_OUT}" \
    --cann-env "${CANN_ENV}"
else
  echo "[1/2] Using existing kCapacity=${CAPACITY} operator packages at ${PROVIDERS_OUT}"
fi

MODEL_ROOT="${STAGE_DIR}"
if [[ "${AIR:-0}" == 1 && "${CAPACITY}" == 262144 ]]; then
  MODEL_ROOT="${SCRIPT_DIR}"
fi
if [[ ! -d "${MODEL_ROOT}" ]]; then
  if [[ "${CAPACITY}" == "262144" ]]; then
    MODEL_ROOT="${SCRIPT_DIR}"
  else
    echo "[1/2] Staging kCapacity=${CAPACITY} sources -> ${STAGE_DIR}..."
    "${PYTHON_BIN}" -c "from pathlib import Path; import sys; sys.path.insert(0, sys.argv[1]); from build_providers_cap import patch_capacity_stage; patch_capacity_stage(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))" \
      "${SCRIPT_DIR}" "${STAGE_DIR}" "${CAPACITY}"
  fi
fi

BUILD_ARGS=(--device-dir "${DEVICE_DIR}")
if [[ -n "${EXTRA_OPPS:-}" ]]; then
  IFS=':' read -ra _opps <<<"${EXTRA_OPPS}"
  for _opp in "${_opps[@]}"; do
    [[ -n "${_opp}" ]] && BUILD_ARGS+=(--extra-opp "${_opp}")
  done
fi

if [[ "${AIR:-0}" == 1 ]]; then
  BUILD_ARGS+=(--air)
  if [[ -n "${AIR_BANK:-}" || -n "${AIR_LAYOUT:-}" ]]; then
    BUILD_ARGS+=(--air-bank "${AIR_BANK:?Missing AIR_BANK}" --air-layout "${AIR_LAYOUT:?Missing AIR_LAYOUT}")
  fi
fi
if [[ -n "${EXTRA_PREFILL_ROWS:-}" ]]; then
  BUILD_ARGS+=(--extra-prefill-rows "${EXTRA_PREFILL_ROWS}")
fi
if [[ -n "${DRAFT_PREFILL_ROWS:-}" ]]; then
  BUILD_ARGS+=(--draft-prefill-rows "${DRAFT_PREFILL_ROWS}")
fi
if [[ -n "${TOKENIZER:-}" ]]; then
  BUILD_ARGS+=(--tokenizer "${TOKENIZER}")
fi
if [[ -n "${SHORTLIST:-}" ]]; then
  BUILD_ARGS+=(--shortlist "${SHORTLIST}")
fi
if [[ "${INTERLEAVED_W4A8_UNIFIED}" == "1" ]]; then
  BUILD_ARGS+=(--interleaved-w4a8-unified)
fi

echo "[2/2] Building Qwen4 MTP3 speculative package (layers=${LAYERS}, prefill=${PREFILL_ROWS}, cap=${CAPACITY})..."
if [[ "${AIR:-0}" != 1 ]]; then
  rm -rf "${OUT_RUN}" "${OUT_PKG}"
fi
"${PYTHON_BIN}" -u "${SCRIPT_DIR}/build_qwen4_single_omc.py" \
  --model-root "${MODEL_ROOT}" \
  --checkpoint "${CHECKPOINT}" \
  --from-g128 "${G128_DIR}" \
  --experts-root "${EXPERTS_ROOT}" \
  --providers "${PROVIDERS_OUT}" \
  --compiler "${COMPILER}" \
  --cann-env "${CANN_ENV}" \
  --output "${OUT_RUN}" \
  --layers "${LAYERS}" \
  --prefill-rows "${PREFILL_ROWS}" \
  --context "${CAPACITY}" \
  "${BUILD_ARGS[@]}" \
  --package-dir "${OUT_PKG}" \
  --embeddings "${EMBEDDINGS}" \
  --relocate-python "${RELOCATE_PY}"

echo "DONE -> ${OUT_PKG}"
ls -lh "${OUT_PKG}" "${OUT_PKG}/weight"
