#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Reproducible build for Qwen4-35B-A3B 256K MTP3 + Vision V2 on Kirin X90.
# Stages: weights | ops | graphs | vision | runtime | package | all
# For all-attention W8A8, run these commands from the repo root with absolute paths.
# BF16_DIR points to Qwen/Qwen4-35B-A3B. Use a fresh WORK_DIR or reuse its prepared g128/ and source/.
#   QWEN4="$PWD/cann_local_lm/models/qwen4"
#   (cd "$WORK_DIR" && python3 "$QWEN4/prepare.py")  # Skip if already prepared.
#   python3 "$QWEN4/build_attn_w8a8_from_bf16.py" --bf16-dir "$BF16_DIR" \
#     --g128-dir "$WORK_DIR/g128" --out-dir "$WORK_DIR/g128_w8"
#   export G128_DIR="$WORK_DIR/g128_w8" HF_MODEL_DIR="$WORK_DIR/source"
# Use a new output directory. Replace --bf16-dir DIR with --patch FILE to reuse the INT8 + FP16 scale patch.
# Keep the original shards for the symlinks. The unmerged g128 index selects W4 attention.
# Rebuild graphs and the shared bank together after changing the weight layout.
# Optional approximate target Verify S4 and compact draft S3, only for temperature=0 and CANN_LM_MTP3_LOGIT_EPS=0.
#   export USE_HEAD_SCREEN=1 USE_DRAFT_HEAD_SCREEN=1 VERIFY_GREEDY_ARGMAX=1
# Run ops and graphs with fresh output paths. Keep the resulting weight directory with its own OMCs.
# Each of 64 token-ID residues nominates two W4A8 winners per row. The FP16 head reranks
# all four rows' nominated 16-token tiles. Tokens outside these tiles can be missed.
# With a full OHOS SDK, use the vendored JSON headers if no third-party cache is configured:
#   mkdir -p "$WORK_DIR/deps"
#   ln -s "$PWD/executorch_npu/third_party/nlohmann_json" "$WORK_DIR/deps/json"
#   export MIRROR_THIRD_PARTY=ON CANN_3RD_LIB_PATH="$WORK_DIR/deps"

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
QWEN4_DIR="${REPO_ROOT}/cann_local_lm/models/qwen4"
FUSED_DIR="${QWEN4_DIR}/fused_ops"

STAGE="all"
WITH_RUNTIME=0
PARALLEL_OPS="${PARALLEL_OPS:-8}"
JOBS_PER_OP="${JOBS_PER_OP:-2}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --with-runtime) WITH_RUNTIME=1; shift ;;
    --parallel-ops) PARALLEL_OPS="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: WORK_DIR=... HF_MODEL_DIR=... COMPILER=... ASCEND_HOME_PATH=... [QUANT_MODE=u1-16g|s3d|q3k|g128] $0 [--stage all|weights|ops|graphs|vision|runtime|package] [--with-runtime] [--parallel-ops N]"
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

: "${WORK_DIR:?Set WORK_DIR to a writable workspace directory}"
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
RELOCATE_PY="${RELOCATE_PY:-${PYTHON_BIN}}"
CANN_ENV="${CANN_ENV:-${ASCEND_HOME_PATH:+${ASCEND_HOME_PATH}/set_env.sh}}"
CAPACITY="${CAPACITY:-262144}"
AIR="${AIR:-1}"
PREFILL_ROWS="${PREFILL_ROWS:-4096}"
EXTRA_PREFILL_ROWS="${EXTRA_PREFILL_ROWS:-128}"
PRIMARY_PREFILL_ROWS="${PRIMARY_PREFILL_ROWS:-4096}"
MROPE="${MROPE:-1}"
VERIFY_GREEDY_ARGMAX="${VERIFY_GREEDY_ARGMAX:-0}"
INTERLEAVED_W4A8_UNIFIED="${INTERLEAVED_W4A8_UNIFIED:-1}"
BUILD_MEGA_VERIFY="${BUILD_MEGA_VERIFY:-${INTERLEAVED_W4A8_UNIFIED}}"
BUILD_DRAFT_S3_OVERLAY="${BUILD_DRAFT_S3_OVERLAY:-0}"
DRAFT_OVERLAY_SHORTLIST_SIZE="${DRAFT_OVERLAY_SHORTLIST_SIZE:-16384}"
EXTRA_OPPS="${EXTRA_OPPS:-}"
# Approximate head screening is opt-in and restricted to greedy decoding.
USE_HEAD_SCREEN="${USE_HEAD_SCREEN:-0}"
USE_DRAFT_HEAD_SCREEN="${USE_DRAFT_HEAD_SCREEN:-0}"
SHORTLIST_IDS="${SHORTLIST_IDS:-}"
SHORTLIST_SIZE="${SHORTLIST_SIZE:-32768}"
DEVICE_DIR="${DEVICE_DIR:-/data/local/tmp/qwen4_256k}"

# Verified lossless fusion defaults (overridable via environment).
export QWEN4_FUSE_QSA_DECODE="${QWEN4_FUSE_QSA_DECODE:-1}"
export QWEN4_PLE_PREFILL_FUSED="${QWEN4_PLE_PREFILL_FUSED:-4}"
export QWEN4_FUSE_QSA_GATE="${QWEN4_FUSE_QSA_GATE:-1}"
export QWEN4_FUSE_GDN_W8_OUT="${QWEN4_FUSE_GDN_W8_OUT:-1}"
export QWEN4_FUSE_GDN_Z="${QWEN4_FUSE_GDN_Z:-1}"
export QWEN4_FUSE_QKV_CONV_PIPELINE="${QWEN4_FUSE_QKV_CONV_PIPELINE:-1}"
export CANN_LM_QSA_PREFILL_APPEND_TOPK="${CANN_LM_QSA_PREFILL_APPEND_TOPK:-1}"
export CANN_LM_QSA_PREFILL_PREPARE_COMPRESS="${CANN_LM_QSA_PREFILL_PREPARE_COMPRESS:-1}"

WEIGHTS_DIR="${WEIGHTS_DIR:-${WORK_DIR}/weights_bank}"
W3W4_G64_MOE_DIR="${W3W4_G64_MOE_DIR:-${WORK_DIR}/w3w4_g64_moe}"
PACK_WORKERS="${PACK_WORKERS:-8}"
PACK_THREADS="${PACK_THREADS:-8}"
OPP_DIR="${OPP_DIR:-${WORK_DIR}/opp_out}"
RUN_DIR="${RUN_DIR:-${WORK_DIR}/compile_run}"
PKG_TEXT="${PKG_TEXT:-${WORK_DIR}/pkg_text}"
PKG_VISION="${PKG_VISION:-${WORK_DIR}/pkg_vision}"
RUNTIME_BUILD_DIR="${RUNTIME_BUILD_DIR:-${WORK_DIR}/build_ohos}"
DELIVERY_DIR="${DELIVERY_DIR:-${WORK_DIR}/delivery}"

# Default quantization mode is U1-16G (zero G128/GGUF dependency).
# Explicit overrides: QUANT_MODE=u1-16g|s3d|q3k|g128, or set S3D=1 / Q3K_MOE_DIR / G128_DIR.
if [[ -z "${QUANT_MODE:-}" ]]; then
  if [[ -n "${G128_DIR:-}" ]]; then
    QUANT_MODE="g128"
  elif [[ -n "${Q3K_MOE_DIR:-}" ]]; then
    QUANT_MODE="q3k"
  elif [[ "${S3D:-0}" == "1" ]]; then
    QUANT_MODE="s3d"
  else
    QUANT_MODE="u1-16g"
  fi
fi

export ASCEND_RT_VISIBLE_DEVICES=""
export CANN_LM_DISABLE_OFFLINE_MODE="${CANN_LM_DISABLE_OFFLINE_MODE:-1}"
export GE_OFFLINE_MODE="${GE_OFFLINE_MODE:-}"
export PYTHONDONTWRITEBYTECODE=1

resolve_tokenizer_json() {
  local base="$1"
  if [[ -f "${base}/tokenizer.json" ]]; then
    echo "${base}/tokenizer.json"
  elif [[ -f "${base}/tokenizer-compat/tokenizer.json" ]]; then
    echo "${base}/tokenizer-compat/tokenizer.json"
  fi
}

stage_weights() {
  : "${HF_MODEL_DIR:?Set HF_MODEL_DIR}"
  mkdir -p "${WEIGHTS_DIR}"
  if [[ "${QUANT_MODE}" == "g128" ]]; then
    : "${G128_DIR:?Set G128_DIR when QUANT_MODE=g128}"
    "${PYTHON_BIN}" -u "${QWEN4_DIR}/generate_weights.py" \
      --from-g128 "${G128_DIR}" \
      --output "${WEIGHTS_DIR}"
  else
    "${PYTHON_BIN}" -u "${QWEN4_DIR}/generate_weights.py" \
      --from-bf16 "${HF_MODEL_DIR}" \
      --output "${WEIGHTS_DIR}"
  fi
  if [[ "${QUANT_MODE}" == "u1-16g" || "${QUANT_MODE}" == "s3d" ]]; then
    mkdir -p "${W3W4_G64_MOE_DIR}"
    local pack_args=(
      --bf16-dir "${HF_MODEL_DIR}"
      --out-dir "${W3W4_G64_MOE_DIR}"
      --layers all
      --workers "${PACK_WORKERS}"
      --threads "${PACK_THREADS}"
      --skip-existing
    )
    [[ "${QUANT_MODE}" == "s3d" ]] && pack_args+=(--s3d)
    "${PYTHON_BIN}" -u "${QWEN4_DIR}/pack_sym_w3_w4.py" "${pack_args[@]}"
  fi
  if [[ -n "${SHORTLIST_IDS}" && ! -f "${SHORTLIST_IDS}" ]]; then
    local tok_json
    tok_json="$(resolve_tokenizer_json "${HF_MODEL_DIR}")"
    : "${tok_json:?tokenizer.json not found under ${HF_MODEL_DIR}}"
    "${PYTHON_BIN}" -u "${QWEN4_DIR}/generate_weights.py" \
      --generate-shortlist \
      --tokenizer "${tok_json}" \
      --shortlist-size "${SHORTLIST_SIZE}" \
      --output "${SHORTLIST_IDS}"
  fi
}

stage_ops() {
  : "${ASCEND_HOME_PATH:?Set ASCEND_HOME_PATH}"
  mkdir -p "${OPP_DIR}" "${WORK_DIR}/opp_logs" "${WORK_DIR}/opp_stage"
  local ops=()
  for d in "${FUSED_DIR}"/*; do
    [[ -d "${d}/op_host" && -d "${d}/op_kernel" ]] && ops+=("$(basename "${d}")")
  done

  local pids=() names=() running=0 fail=0
  for op in "${ops[@]}"; do
    (
      local stg="${WORK_DIR}/opp_stage/${op}"
      rm -rf "${stg}"
      OUT_OPP_DIR="${OPP_DIR}" STAGE_ROOT="${stg}" KEEP_STAGE=0 JOBS="${JOBS_PER_OP}" \
        ASCEND_PYTHON_EXECUTABLE="${PYTHON_BIN}" \
        bash "${FUSED_DIR}/build_ops.sh" "${op}" > "${WORK_DIR}/opp_logs/${op}.log" 2>&1
      local rc=$?
      rm -rf "${stg}"
      exit "${rc}"
    ) &
    pids+=($!)
    names+=("${op}")
    running=$((running + 1))
    if [[ "${running}" -ge "${PARALLEL_OPS}" ]]; then
      if ! wait "${pids[0]}"; then
        echo "[FAIL] ${names[0]} (see ${WORK_DIR}/opp_logs/${names[0]}.log)" >&2
        fail=$((fail + 1))
      fi
      pids=("${pids[@]:1}")
      names=("${names[@]:1}")
      running=$((running - 1))
    fi
  done
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "[FAIL] ${names[$i]} (see ${WORK_DIR}/opp_logs/${names[$i]}.log)" >&2
      fail=$((fail + 1))
    fi
  done
  [[ "${fail}" -eq 0 ]] || exit 1
  cp "${FUSED_DIR}/providers.json" "${OPP_DIR}/providers.json"
}

stage_graphs() {
  : "${HF_MODEL_DIR:?Set HF_MODEL_DIR}"
  : "${COMPILER:?Set COMPILER}"
  : "${CANN_ENV:?Set CANN_ENV or ASCEND_HOME_PATH}"
  case "${QUANT_MODE}" in
    u1-16g|s3d)
      if [[ ! -d "${W3W4_G64_MOE_DIR}" ]]; then
        echo "Missing W3W4_G64_MOE_DIR=${W3W4_G64_MOE_DIR}; run --stage weights first or set W3W4_G64_MOE_DIR" >&2
        return 2
      fi
      ;;
    q3k)
      : "${Q3K_MOE_DIR:?Set Q3K_MOE_DIR when QUANT_MODE=q3k}"
      ;;
    g128)
      : "${G128_DIR:?Set G128_DIR when QUANT_MODE=g128}"
      ;;
    *)
      echo "Unsupported QUANT_MODE=${QUANT_MODE}; expected u1-16g, s3d, q3k, or g128" >&2
      return 2
      ;;
  esac
  if [[ "${USE_HEAD_SCREEN}" != 0 && ( "${USE_HEAD_SCREEN}" != 1 || "${VERIFY_GREEDY_ARGMAX}" != 1 ) ]]; then
    echo 'USE_HEAD_SCREEN accepts 0 or 1 and requires VERIFY_GREEDY_ARGMAX=1 when enabled' >&2
    return 2
  fi
  if [[ "${USE_DRAFT_HEAD_SCREEN}" != 0 && ( "${USE_DRAFT_HEAD_SCREEN}" != 1 || -n "${SHORTLIST_IDS}" ) ]]; then
    echo 'USE_DRAFT_HEAD_SCREEN accepts 0 or 1 and requires empty SHORTLIST_IDS when enabled' >&2
    return 2
  fi
  # AIR owns both output directories and rejects existing paths.
  if [[ "${AIR}" != "1" ]]; then
    rm -rf "${RUN_DIR}" "${PKG_TEXT}"
    mkdir -p "${RUN_DIR}" "${PKG_TEXT}"
  fi
  local extra_args=()
  case "${QUANT_MODE}" in
    g128)
      extra_args+=(--checkpoint "${HF_MODEL_DIR}" --from-g128 "${G128_DIR}")
      ;;
    q3k)
      extra_args+=(--bf16-dir "${HF_MODEL_DIR}" --q3k-moe-dir "${Q3K_MOE_DIR}")
      [[ -n "${ISTA_NON_MOE_DIR:-}" ]] && extra_args+=(--ista-non-moe-dir "${ISTA_NON_MOE_DIR}")
      ;;
    s3d)
      extra_args+=(--bf16-dir "${HF_MODEL_DIR}" --w3w4-g64-moe-dir "${W3W4_G64_MOE_DIR}" --s3d)
      ;;
    u1-16g)
      extra_args+=(--bf16-dir "${HF_MODEL_DIR}" --w3w4-g64-moe-dir "${W3W4_G64_MOE_DIR}")
      ;;
  esac
  [[ -f "${WEIGHTS_DIR}/embeddings.bin" ]] && extra_args+=(--embeddings "${WEIGHTS_DIR}/embeddings.bin")
  [[ -d "${WEIGHTS_DIR}" && -f "${WEIGHTS_DIR}/g128_x90_w4_fz.json" ]] && extra_args+=(--experts-root "${WEIGHTS_DIR}")
  [[ -n "${ASCEND_OPP_PATH:-}" ]] && extra_args+=(--ascend-opp-path "${ASCEND_OPP_PATH}")
  [[ "${AIR}" == "1" ]] && extra_args+=(--air)
  [[ "${MROPE}" == "1" ]] && extra_args+=(--mrope)
  [[ "${VERIFY_GREEDY_ARGMAX}" == "1" ]] && extra_args+=(--verify-greedy-argmax)
  [[ "${INTERLEAVED_W4A8_UNIFIED}" == "1" ]] && extra_args+=(--interleaved-w4a8-unified)
  [[ "${USE_HEAD_SCREEN}" == "1" ]] && extra_args+=(--use-head-screen)
  [[ "${USE_DRAFT_HEAD_SCREEN}" == "1" ]] && extra_args+=(--use-draft-head-screen)
  [[ -n "${SHORTLIST_IDS}" ]] && extra_args+=(--shortlist "${SHORTLIST_IDS}")
  if [[ -n "${EXTRA_OPPS}" ]]; then
    local _opps=()
    IFS=':' read -ra _opps <<<"${EXTRA_OPPS}"
    for _opp in "${_opps[@]}"; do
      [[ -n "${_opp}" ]] && extra_args+=(--extra-opp "${_opp}")
    done
  fi
  local tok_json
  tok_json="$(resolve_tokenizer_json "${HF_MODEL_DIR}")"
  [[ -n "${tok_json}" ]] && extra_args+=(--tokenizer "${tok_json}")
  "${PYTHON_BIN}" -u "${QWEN4_DIR}/build_qwen4_single_omc.py" \
    --model-root "${QWEN4_DIR}" \
    --providers "${OPP_DIR}" \
    --compiler "${COMPILER}" \
    --cann-env "${CANN_ENV}" \
    "${extra_args[@]}" \
    --output "${RUN_DIR}" \
    --package-dir "${PKG_TEXT}" \
    --layers all \
    --prefill-rows "${PREFILL_ROWS}" \
    --extra-prefill-rows "${EXTRA_PREFILL_ROWS}" \
    --draft-greedy-argmax \
    --build-draft-s3 \
    --context "${CAPACITY}" \
    --device-dir "${DEVICE_DIR}" \
    --relocate-python "${RELOCATE_PY}"

  if [[ "${BUILD_MEGA_VERIFY}" == "1" ]]; then
    local mega_dir="${RUN_DIR}/mega_verify_s4"
    local mega_opp="${OPP_DIR}/qwen4_mega_verify_s4_local_lm/packages/vendors/qwen4_mega_verify_s4_local_lm"
    if [[ -n "${EXTRA_OPPS}" ]]; then
      local _opps=()
      IFS=':' read -ra _opps <<<"${EXTRA_OPPS}"
      for _opp in "${_opps[@]}"; do
        if [[ -n "${_opp}" && "$(basename "${_opp}")" == "qwen4_mega_verify_s4_local_lm" ]]; then
          mega_opp="${_opp}"
        fi
      done
    fi
    local packer_args=(
      --ep-dir "${RUN_DIR}/verify_s4"
      --weight-layout "${PKG_TEXT}/weight_layout.json"
      --weight-bank "${PKG_TEXT}/weight/weight_0.weight"
      --out-dir "${mega_dir}"
      --no-mhc-w8a8
      --copy-gemv-fp16
      --qsa-native-w8a8
      --tier-a-zero-copy
    )
    if [[ "${INTERLEAVED_W4A8_UNIFIED}" == "1" ]]; then
      packer_args+=(--tier-b-tk1-zero-copy)
    else
      packer_args+=(--tier-b-zero-copy)
    fi
    mkdir -p "${mega_dir}"
    "${PYTHON_BIN}" -u "${QWEN4_DIR}/megakernel/weight_packer.py" "${packer_args[@]}"
    "${PYTHON_BIN}" -u "${QWEN4_DIR}/megakernel/cmd_layout.py" \
      --ep-dir "${RUN_DIR}/verify_s4" \
      --weight-layout "${PKG_TEXT}/weight_layout.json" \
      --delta-manifest "${mega_dir}/mega_delta_manifest.json" \
      --out-dir "${mega_dir}" \
      --kv-cap "${CAPACITY}" \
      --strict
    "${PYTHON_BIN}" -u "${QWEN4_DIR}/megakernel/export_mega_verify_s4.py" \
      --out-dir "${mega_dir}" \
      --segment-map "${mega_dir}/segment_map.json" \
      --shared-weight0-const \
      --qsa-zero-copy-ports \
      --qwen4-root "${QWEN4_DIR}" \
      --compile \
      --compiler "${COMPILER}" \
      --cann-env "${CANN_ENV}" \
      --opp-vendor "${mega_opp}"
    for mf in cmd_gm.bin segment_map.json mega_delta.bin mega_delta_lo.bin mega_delta_hi.bin; do
      [[ -f "${mega_dir}/${mf}" ]] && cp -a "${mega_dir}/${mf}" "${PKG_TEXT}/${mf}"
    done
    [[ -f "${mega_dir}/pkg/mega_verify_s4.omc" ]] && cp -a "${mega_dir}/pkg/mega_verify_s4.omc" "${PKG_TEXT}/mega_verify_s4.omc"
  fi

  if [[ "${BUILD_DRAFT_S3_OVERLAY}" == "1" ]]; then
    : "${G128_DIR:?Set G128_DIR when BUILD_DRAFT_S3_OVERLAY=1}"
    local overlay_args=(
      --model-root "${QWEN4_DIR}"
      --checkpoint "${HF_MODEL_DIR}"
      --from-g128 "${G128_DIR}"
      --providers "${OPP_DIR}"
      --compiler "${COMPILER}"
      --cann-env "${CANN_ENV}"
      --shared-layout "${PKG_TEXT}/weight_layout.json"
      --shared-bank "${PKG_TEXT}/weight/weight_0.weight"
      --output "${RUN_DIR}/draft_s3_overlay"
      --package-dir "${PKG_TEXT}"
      --context "${CAPACITY}"
      --head-mode w4g128
      --proj-mode w8a8
      --qsa-mode w8a8_all
    )
    if [[ -n "${EXTRA_OPPS}" ]]; then
      local _opps=()
      IFS=':' read -ra _opps <<<"${EXTRA_OPPS}"
      for _opp in "${_opps[@]}"; do
        [[ -n "${_opp}" ]] && overlay_args+=(--extra-opp "${_opp}")
      done
    fi
    if [[ -n "${SHORTLIST_IDS}" ]]; then
      overlay_args+=(--shortlist "${SHORTLIST_IDS}")
    else
      overlay_args+=(--shortlist-size "${DRAFT_OVERLAY_SHORTLIST_SIZE}")
      [[ -n "${tok_json}" ]] && overlay_args+=(--tokenizer "${tok_json}")
    fi
    "${PYTHON_BIN}" -u "${QWEN4_DIR}/build_draft_s3_overlay.py" "${overlay_args[@]}"
  fi
}

stage_vision() {
  : "${HF_MODEL_DIR:?Set HF_MODEL_DIR}"
  : "${COMPILER:?Set COMPILER}"
  : "${CANN_ENV:?Set CANN_ENV or ASCEND_HOME_PATH}"
  rm -rf "${PKG_VISION}"
  mkdir -p "${PKG_VISION}"
  local opp_arg=()
  [[ -n "${ASCEND_OPP_PATH:-}" ]] && opp_arg=(--ascend-opp-path "${ASCEND_OPP_PATH}")
  "${PYTHON_BIN}" -u "${QWEN4_DIR}/export_qwen4_vision.py" \
    --hf-model-dir "${HF_MODEL_DIR}" \
    --output "${PKG_VISION}" \
    --compiler "${COMPILER}" \
    --cann-env "${CANN_ENV}" \
    "${opp_arg[@]}" \
    --extra-opp "${OPP_DIR}/vision_layer_norm_local_lm/packages/vendors/vision_layer_norm_local_lm" \
    --extra-opp "${OPP_DIR}/vision_linear_local_lm/packages/vendors/vision_linear_local_lm" \
    --extra-opp "${OPP_DIR}/vision_rope_attn_local_lm/packages/vendors/vision_rope_attn_local_lm" \
    --fusion-switch "${REPO_ROOT}/cann_local_lm/converter/export/csrc/tools/fusion_autoub_off.cfg"
}

stage_runtime() {
  : "${OHOS_SDK_NATIVE:?Set OHOS_SDK_NATIVE}"
  # X90 supports FP16 vector arithmetic and dot product. Keep explicit OFF for comparisons.
  CANN_LM_ARM_DECODE_OPTIMIZATIONS="${CANN_LM_ARM_DECODE_OPTIMIZATIONS:-ON}" \
    BUILD_DIR="${RUNTIME_BUILD_DIR}" bash "${REPO_ROOT}/scripts/cann_lm_engine/build_ohos.sh" --no-signed
  # The standalone OHOS engine build only produces libraries.
  local sdk="${OHOS_SDK_NATIVE}" hms="${OHOS_SDK_NATIVE}/../../hms/native/sysroot"
  local cxx="${sdk}/llvm/bin/clang++"
  [[ -x "${cxx}" ]] || cxx=clang++-18
  "${cxx}" --target=aarch64-linux-ohos --sysroot="${sdk}/sysroot" -std=c++17 -O3 \
    -isystem "${sdk}/llvm/include/libcxx-ohos/include/c++/v1" -L"${sdk}/llvm/lib/aarch64-linux-ohos" \
    -I"${REPO_ROOT}/cann_local_lm/engine" -I"${REPO_ROOT}/executorch_npu/third_party/nlohmann_json/include" \
    -I"${hms}/usr/include" "${REPO_ROOT}/examples/test_engine/smoke/cann_lm_server.cpp" \
    -L"${RUNTIME_BUILD_DIR}" -L"${hms}/usr/lib/aarch64-linux-ohos" -lcann_lm_engine \
    -o "${RUNTIME_BUILD_DIR}/cann_lm_server"
}

stage_package() {
  : "${HF_MODEL_DIR:?Set HF_MODEL_DIR}"
  # Promote the configured primary prefill gear (default 4096) to prefill.omc so co-resident vision keeps >= 1 GiB UMA headroom.
  local main_prefill=prefill.omc
  if [[ -s "${PKG_TEXT}/prefill_s${PRIMARY_PREFILL_ROWS}.omc" ]]; then
    main_prefill="prefill_s${PRIMARY_PREFILL_ROWS}.omc"
  elif grep -q 'approximate_w4a8_g128_top2x64_fp16_greedy' "${PKG_TEXT}/model.json" && \
       [[ -s "${PKG_TEXT}/prefill_s4096.omc" ]]; then
    main_prefill=prefill_s4096.omc
  fi
  rm -rf "${DELIVERY_DIR}"
  mkdir -p "${DELIVERY_DIR}/weight" "${DELIVERY_DIR}/vision/weight"
  for f in prefill.omc verify_s4.omc mega_verify_s4.omc cmd_gm.bin segment_map.json mega_delta.bin mega_delta_lo.bin mega_delta_hi.bin draft_s3.omc draft_prefill.omc rotary.bin model.json mtp_shortlist_ids.bin testcase.json; do
    if [[ "${main_prefill}" != prefill.omc && "${f}" == model.json ]]; then
      # Write a separate file. The build tree can have hard links to model.json.
      "${PYTHON_BIN}" -c 'import json, sys
meta = json.load(sys.stdin)
meta["model_config"]["prefill_len"] = [int(sys.argv[1])]
print(json.dumps(meta, indent=2))' "${PRIMARY_PREFILL_ROWS}" < "${PKG_TEXT}/model.json" > "${DELIVERY_DIR}/model.json"
      continue
    fi
    if [[ "${f}" == prefill.omc && "${main_prefill}" != prefill.omc ]]; then
      cp -al "${PKG_TEXT}/${main_prefill}" "${DELIVERY_DIR}/prefill.omc" 2>/dev/null || \
        cp -a "${PKG_TEXT}/${main_prefill}" "${DELIVERY_DIR}/prefill.omc"
      continue
    fi
    [[ -f "${PKG_TEXT}/${f}" ]] && { cp -al "${PKG_TEXT}/${f}" "${DELIVERY_DIR}/${f}" 2>/dev/null || cp -a "${PKG_TEXT}/${f}" "${DELIVERY_DIR}/${f}"; }
  done
  shopt -s nullglob
  for f in "${PKG_TEXT}"/prefill_s*.omc; do
    [[ "${f##*/}" == "${main_prefill}" ]] && continue
    cp -al "${f}" "${DELIVERY_DIR}/$(basename "${f}")" 2>/dev/null || cp -a "${f}" "${DELIVERY_DIR}/$(basename "${f}")"
  done
  for w in "${PKG_TEXT}"/weight/*.weight; do
    cp -al "${w}" "${DELIVERY_DIR}/weight/$(basename "${w}")" 2>/dev/null || cp -a "${w}" "${DELIVERY_DIR}/weight/$(basename "${w}")"
  done
  cp -al "${PKG_VISION}/vision.omc" "${DELIVERY_DIR}/vision/vision.omc" 2>/dev/null || cp -a "${PKG_VISION}/vision.omc" "${DELIVERY_DIR}/vision/vision.omc"
  cp -a "${PKG_VISION}/vision_meta.json" "${DELIVERY_DIR}/vision/vision_meta.json"
  for w in "${PKG_VISION}"/weight/*.weight; do
    cp -al "${w}" "${DELIVERY_DIR}/vision/weight/$(basename "${w}")" 2>/dev/null || cp -a "${w}" "${DELIVERY_DIR}/vision/weight/$(basename "${w}")"
  done
  shopt -u nullglob
  for asset in embeddings.bin ple_fp8.bin ple_meta.json; do
    [[ -f "${WEIGHTS_DIR}/${asset}" ]] && { cp -al "${WEIGHTS_DIR}/${asset}" "${DELIVERY_DIR}/${asset}" 2>/dev/null || cp -a "${WEIGHTS_DIR}/${asset}" "${DELIVERY_DIR}/${asset}"; }
  done
  local tok_json
  tok_json="$(resolve_tokenizer_json "${HF_MODEL_DIR}")"
  [[ -n "${tok_json}" ]] && cp -a "${tok_json}" "${DELIVERY_DIR}/tokenizer.json"
  for cfg in tokenizer_config.json vocab.json merges.txt config.json generation_config.json; do
    [[ -f "${HF_MODEL_DIR}/${cfg}" ]] && cp -a "${HF_MODEL_DIR}/${cfg}" "${DELIVERY_DIR}/${cfg}"
  done
  if [[ "${WITH_RUNTIME}" -eq 1 || -d "${RUNTIME_BUILD_DIR}" ]]; then
    mkdir -p "${DELIVERY_DIR}/lib"
    for bin_name in cann_lm_server bbit; do
      for cand in "${RUNTIME_BUILD_DIR}/${bin_name}" "${RUNTIME_BUILD_DIR}/bin/${bin_name}"; do
        if [[ -f "${cand}" ]]; then
          cp -a "${cand}" "${DELIVERY_DIR}/${bin_name}"
          chmod 0755 "${DELIVERY_DIR}/${bin_name}"
          break
        fi
      done
    done
    for lib_name in libcann_lm_engine.so libc++_shared.so; do
      for cand in "${RUNTIME_BUILD_DIR}/${lib_name}" "${RUNTIME_BUILD_DIR}/lib/${lib_name}"; do
        if [[ -f "${cand}" ]]; then
          cp -a "${cand}" "${DELIVERY_DIR}/lib/${lib_name}"
          break
        fi
      done
    done
  fi
  printf '%s\n' \
    '#!/usr/bin/env sh' \
    'set -eu' \
    'SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"' \
    'export LD_LIBRARY_PATH="${SCRIPT_DIR}/lib:${SCRIPT_DIR}:${LD_LIBRARY_PATH:-}"' \
    'export CANN_LLM_PLE_DIR="${SCRIPT_DIR}"' \
    'export CANN_LLM_LOG_LEVEL="${CANN_LLM_LOG_LEVEL:-INFO}"' \
    'if grep -q "approximate_w4a8_g128_top2x64_fp16_greedy" "${SCRIPT_DIR}/model.json"; then' \
    '  if [ "${CANN_LM_MTP3_LOGIT_EPS:-0}" != 0 ] || [ "${CANN_LLM_MTP3_LOGIT_EPS:-0}" != 0 ]; then' \
    '    echo "Approximate Verify S4 requires CANN_LM_MTP3_LOGIT_EPS=0" >&2; exit 2' \
    '  fi' \
    '  echo "Approximate INT4 + FP16 Verify S4. Send greedy requests only (temperature=0)." >&2' \
    '  export CANN_LM_MEMREUSE="${CANN_LM_MEMREUSE:-high}" CANN_LM_TOKENIZER_BINCACHE=1' \
    '  export CANN_LM_BAND_MODE="${CANN_LM_BAND_MODE:-3}" CANN_LM_PERF_MODE="${CANN_LM_PERF_MODE:-4}"' \
    '  export CANN_LM_WORKER_CPUS="${CANN_LM_WORKER_CPUS-12-19}"' \
    '  export CANN_LM_MTP3_VERIFY_ROWS=4 CANN_LM_MTP3_DRAFT_STEPS=3 CANN_LM_MTP3_STRIDE_DRAFT=1' \
    '  export CANN_LM_MTP3_PLD=1 CANN_LM_DEFER_MTP_PREFILL=1' \
    '  export CANN_LM_MTP3_LOGIT_EPS=0 CANN_LM_MTP3=1 CANN_LM_DRAFT_S3=1 CANN_LM_PLE_DIR="${SCRIPT_DIR}"' \
    'fi' \
    'exec "${SCRIPT_DIR}/cann_lm_server" --model-dir "${SCRIPT_DIR}" "$@"' \
    > "${DELIVERY_DIR}/run.sh"
  chmod 0755 "${DELIVERY_DIR}/run.sh"
  (
    cd "${DELIVERY_DIR}"
    find . -type f ! -name SHA256SUMS.txt | sort | sed 's|^\./||' | xargs sha256sum > SHA256SUMS.txt
  )
}

case "${STAGE}" in
  weights) stage_weights ;;
  ops)     stage_ops ;;
  graphs)  stage_graphs ;;
  vision)  stage_vision ;;
  runtime) stage_runtime ;;
  package) stage_package ;;
  all)
    stage_weights
    stage_ops
    stage_graphs
    stage_vision
    [[ "${WITH_RUNTIME}" -eq 1 ]] && stage_runtime
    stage_package
    ;;
  *)
    echo "[ERROR] Invalid --stage: ${STAGE}" >&2
    exit 2
    ;;
esac
