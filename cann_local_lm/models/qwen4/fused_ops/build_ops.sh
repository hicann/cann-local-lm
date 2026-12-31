#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Build self-contained W4A8, W8A8 and FP16 AscendC operators.
# Standard one-op-per-directory AscendC layout:
#   fused_ops/<op_name>/{CMakeLists.txt, op_host/, op_kernel/}
#
# Usage:
#   ASCEND_HOME_PATH=/path/to/cann-9.3.0 \
#   OUT_OPP_DIR=/path/to/qwen4_opp \
#   bash cann_local_lm/models/qwen4/fused_ops/build_ops.sh [all|<op_dir>] [--stage-only]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARGET="${1:-all}"
STAGE_ONLY=0
for arg in "$@"; do
  if [[ "${arg}" == "--stage-only" ]]; then
    STAGE_ONLY=1
  fi
done

ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
OUT_OPP_DIR="${OUT_OPP_DIR:-${SCRIPT_DIR}/_build_opp}"
STAGE_ROOT="${STAGE_ROOT:-${OUT_OPP_DIR}/_stage}"
KEEP_STAGE="${KEEP_STAGE:-0}"
JOBS="${JOBS:-4}"
COMPUTE_UNIT="${ASCEND_COMPUTE_UNIT:-kirinx90}"
PY_BIN="${ASCEND_PYTHON_EXECUTABLE:-$(command -v python3)}"
CMAKE_BIN="${CMAKE_EXECUTABLE:-$(command -v cmake)}"

if [[ -d /usr/local/lib64 ]]; then
  export LD_LIBRARY_PATH="/usr/local/lib64:${LD_LIBRARY_PATH:-}"
fi
if [[ "${STAGE_ONLY}" -eq 0 && -f "${ASCEND_HOME_PATH}/set_env.sh" ]]; then
  # shellcheck disable=SC1090
  source "${ASCEND_HOME_PATH}/set_env.sh"
fi

mkdir -p "${OUT_OPP_DIR}" "${STAGE_ROOT}"

stage_one() {
  local op_name="$1"
  local op_src="${SCRIPT_DIR}/${op_name}"
  local stg="${STAGE_ROOT}/${op_name}"
  if [[ ! -d "${op_src}/op_host" || ! -d "${op_src}/op_kernel" ]]; then
    echo "[ERROR] Invalid operator directory (missing op_host/ or op_kernel/): ${op_src}" >&2
    exit 1
  fi
  rm -rf "${stg}"
  mkdir -p "${stg}/op_host" "${stg}/op_kernel"
  cp "${op_src}/CMakeLists.txt" "${stg}/CMakeLists.txt"
  cp "${op_src}/op_host/CMakeLists.txt" "${stg}/op_host/CMakeLists.txt"
  cp "${op_src}/op_kernel/CMakeLists.txt" "${stg}/op_kernel/CMakeLists.txt"

  # Stage shared headers first, then overlay op-local files so op-local always wins.
  for f in "${SCRIPT_DIR}/common/"*.h "${SCRIPT_DIR}/common/"*.inc; do
    [[ -f "${f}" ]] || continue
    cp "${f}" "${stg}/op_kernel/"
    cp "${f}" "${stg}/op_host/"
  done
  # Reuse sibling kernels' shared math and layout contracts.
  case "${op_name}" in
    qwen4_mega_verify_s4_local_lm)
      local part
      for part in gdn_recurrent_fused_local_lm gemv_w4a8_local_lm mhc_block_quant_decode_local_lm \
                  moe_expert_swiglu_down_w3w4g64_local_lm moe_router_dispatch_shared_decode_local_lm \
                  qsa_qkv_rms_norm_rope_local_lm w4a8_qkv_conv1d_decode_local_lm; do
        cp "${SCRIPT_DIR}/${part}/op_kernel/"*.h "${stg}/op_kernel/"
      done
      for part in qsa_index_topk_decode_fused_local_lm qsa_kv_cache_append_local_lm qsa_sparse_attn_decode_local_lm; do
        cp "${SCRIPT_DIR}/${part}/op_kernel/"*.h "${stg}/op_kernel/"
        cp "${SCRIPT_DIR}/${part}/op_kernel/${part}.cpp" "${stg}/op_kernel/${part}_impl.h"
      done
      ;;
    qsa_decode_fused_local_lm)
      local part
      for part in qsa_index_topk_decode_fused_local_lm qsa_kv_cache_append_local_lm qsa_sparse_attn_decode_local_lm; do
        cp "${SCRIPT_DIR}/${part}/op_kernel/"*.h "${stg}/op_kernel/"
        cp "${SCRIPT_DIR}/${part}/op_kernel/${part}.cpp" "${stg}/op_kernel/${part}_impl.h"
      done
      ;;
    gdn_recurrent_zw8a8_local_lm)
      cp "${SCRIPT_DIR}/gdn_recurrent_fused_local_lm/op_kernel/"gdn_recurrent_fused_{math,tiling}.h "${stg}/op_kernel/"
      ;;
    qsa_prepare_compress_prefill_local_lm)
      cp "${SCRIPT_DIR}/qsa_qkv_rms_norm_rope_local_lm/op_kernel/qwen4_prepare.h" "${stg}/op_kernel/"
      cp "${SCRIPT_DIR}/qsa_index_key_compress_local_lm/op_kernel/qwen4_compress.h" "${stg}/op_kernel/"
      ;;
    qsa_index_append_top_k_prefill_local_lm)
      cp "${SCRIPT_DIR}/qsa_index_top_k_prefill_local_lm/op_kernel/"*.h "${stg}/op_kernel/"
      cp "${SCRIPT_DIR}/qsa_index_cache_append_local_lm/op_kernel/qwen4_index_append.h" "${stg}/op_kernel/"
      ;;
    w8a8_qkv_conv1d_decode_local_lm)
      cp "${SCRIPT_DIR}/w4a8_qkv_conv1d_decode_local_lm/op_kernel/qwen4_decode_qkv_conv_math.h" "${stg}/op_kernel/"
      ;;
    w8a8_qkv_conv1d_silu_split_local_lm)
      cp "${SCRIPT_DIR}/w4a8_qkv_conv1d_silu_split_local_lm/op_kernel/qwen4_prefill_qkv_projected_epilogue.h" "${stg}/op_kernel/"
      ;;
    moe_routed_swiglu_down_q3k_local_lm)
      cp "${SCRIPT_DIR}/moe_expert_swiglu_down_q3k_local_lm/op_kernel/g16_q3k_pipeline.h" "${stg}/op_kernel/"
      ;;
  esac
  cp -a "${op_src}/op_host/." "${stg}/op_host/"
  cp -a "${op_src}/op_kernel/." "${stg}/op_kernel/"
}

build_one() {
  local op_name="$1"
  stage_one "${op_name}"
  if [[ "${STAGE_ONLY}" -eq 1 ]]; then
    echo "[STAGED] ${op_name} -> ${STAGE_ROOT}/${op_name}"
    return
  fi
  local stg="${STAGE_ROOT}/${op_name}"
  local bdir="${stg}/build"
  export ASCEND_CACHE_PATH="${stg}/.cann-cache"
  export ASCEND_WORK_PATH="${stg}/.cann-cache"
  mkdir -p "${ASCEND_CACHE_PATH}"
  "${CMAKE_BIN}" -S "${stg}" -B "${bdir}" \
    -DASCEND_COMPUTE_UNIT="${COMPUTE_UNIT}" \
    -Dvendor_name="${op_name}" \
    -DASCEND_PYTHON_EXECUTABLE="${PY_BIN}" \
    -DASCEND_PACK_SHARED_LIBRARY=OFF \
    -DCMAKE_BUILD_TYPE=Release
  "${CMAKE_BIN}" --build "${bdir}" --target binary --parallel "${JOBS}"
  "${CMAKE_BIN}" --build "${bdir}" --target package --parallel "${JOBS}"
  local run_pkg
  run_pkg="$(find "${bdir}" -maxdepth 2 -name '*.run' | head -n 1 || true)"
  if [[ -n "${run_pkg}" ]]; then
    local ext_dir="${OUT_OPP_DIR}/${op_name}"
    rm -rf "${ext_dir}"
    mkdir -p "${ext_dir}"
    bash "${run_pkg}" --noexec --extract="${ext_dir}" >/dev/null
    echo "[BUILT] ${op_name} -> ${ext_dir}"
  else
    echo "[ERROR] Missing *.run package in ${bdir} for ${op_name}" >&2
    exit 1
  fi
  if [[ "${KEEP_STAGE}" -eq 0 ]]; then
    rm -rf "${stg}"
  fi
}

list_ops() {
  for d in "${SCRIPT_DIR}"/*; do
    [[ -d "${d}/op_host" && -d "${d}/op_kernel" ]] || continue
    basename "${d}"
  done
}

case "${TARGET}" in
  all)
    while IFS= read -r op; do
      [[ -n "${op}" ]] && build_one "${op}"
    done < <(list_ops)
    cp "${SCRIPT_DIR}/providers.json" "${OUT_OPP_DIR}/providers.json"
    ;;
  *)
    if [[ -d "${SCRIPT_DIR}/${TARGET}/op_host" && -d "${SCRIPT_DIR}/${TARGET}/op_kernel" ]]; then
      build_one "${TARGET}"
    else
      echo "Usage: $0 [all|<op_dir>] [--stage-only]" >&2
      exit 2
    fi
    ;;
esac
