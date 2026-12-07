#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# Usage: bash export_cpu.sh {qwen|gemma} {off|dflash} {capture|compile}
# Set DELEGATE_LIB to a built torch-delegate package root when using a source build.
set -eo pipefail
case "$1" in
  qwen) family=qwen3_5; model=Qwen3.5-0.8B; draft=Qwen3.5-0.8B-DFlash ;;
  gemma) family=gemma4; model=gemma-4-E2B-it; draft=gemma-4-E2B-it-dflash ;;
  *) echo 'expected qwen or gemma' >&2; exit 2 ;;
esac
case "$2" in off|dflash) ;; *) echo 'expected off or dflash' >&2; exit 2 ;; esac
case "$3" in capture|compile) ;; *) echo 'expected capture or compile' >&2; exit 2 ;; esac
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
: "${MODEL_ROOT:?Set MODEL_ROOT to the directory containing the checkpoints}"
: "${RUN:?Set RUN to a writable artifact root}"
: "${CANN_ENV_SCRIPT:?Set CANN_ENV_SCRIPT to the toolkit set_env.sh}"
: "${EXPORT_VENV:?Set EXPORT_VENV to the host export virtual environment}"
case_name="$1-$2"
scratch=${EXPORT_SCRATCH:-$RUN/scratch}
capture=${CAPTURE_ROOT:-$RUN/captures}/$case_name
package=$RUN/packages/$case_name
mkdir -p "$scratch/$case_name" "$RUN/logs" "$(dirname "$capture")" "$RUN/packages"
source "$CANN_ENV_SCRIPT"
export SOC_VERSION=${ACL_SOC_NAME:-Ascend910_9362}
source "$repo/scripts/cann_lm_compile/set_env.sh"
source "$EXPORT_VENV/bin/activate"
export EXECUTORCH_NPU_ROOT="$repo/executorch_npu"
export PYTHONPATH="$EXECUTORCH_NPU_ROOT/python:$EXECUTORCH_NPU_ROOT${DELEGATE_LIB:+:$DELEGATE_LIB}${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 EXECUTORCH_NPU_HOST_ONLY=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export MAX_COMPILE_CORE_NUMBER=1 TE_PARALLEL_COMPILER=1 TILINGKEY_PARALLEL_JOB=1 TILINGKEY_PAR_COMPILE=0
export ASCEND_RT_VISIBLE_DEVICES="" ASCEND_GLOBAL_LOG_LEVEL=3 PYTHONUNBUFFERED=1
export TMPDIR="$scratch/$case_name"
export EXECUTORCH_NPU_STAGING="$scratch/$case_name"
export ACL_SOC_NAME="$SOC_VERSION"
source "$EXECUTORCH_NPU_ROOT/examples/scripts/env.sh"
cd "$scratch/$case_name"
options=()
if [[ "$2" = dflash ]]; then
  options+=(--provider dflash)
fi
if [[ "$3" = capture ]]; then
  if [[ "$2" = dflash ]]; then
    options+=(--draft-model "$MODEL_ROOT/$draft" --draft-tokens 4 --verify-width 3)
  fi
  cmd=(python -m "examples.$family.export.pt2" --model-path "$MODEL_ROOT/$model"
       --output-dir "$capture" --max-seq-len 256 --device cpu "${options[@]}")
else
  if [[ "$family" = qwen3_5 ]]; then
    bash "$EXECUTORCH_NPU_ROOT/examples/scripts/build_chunk_gdn_proto.sh"
  fi
  cmd=(python -m "examples.$family.export.pte" --pt2-dir "$capture" --output-dir "$package"
       --acl-soc-name "$ACL_SOC_NAME" --host-only "${options[@]}")
fi
printf '%q ' "${cmd[@]}"
printf '\n'
time "${cmd[@]}"
