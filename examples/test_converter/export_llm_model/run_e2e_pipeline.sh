#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# =============================================================================
# run_e2e_pipeline.sh — 串通 cli_export → OM 编译 → npu_verify 的端到端用例
#
# ① 导出 epair (cann_lm_converter.py --mode prefill-decode, lite_export_context, 无 stubs)
# ② OM 编译 prefill+decode → .om (cann_lm_compile, CPU 侧交叉编译)
# ③ NPU 出字验证 (set_env_cann --npu, DOPT_PYTHON+torch_npu; 仅 NPU_MODE=1 时跑)
#
# 用法:
#   bash run_e2e_pipeline.sh --hf-path /path/to/Qwen3.5-0.8B
#   bash run_e2e_pipeline.sh --hf-path /path/to/gemma-4-E2B-it   # --model-type 可省略, 由 config.json 识别; 给出时须一致
#   bash run_e2e_pipeline.sh --skip-npu                        # 只跑 ①② (无 NPU)
#   bash run_e2e_pipeline.sh --skip-export --hf-path /x        # 复用已有 epair, 只跑 ②③
#   bash run_e2e_pipeline.sh --check-env --model-type gemma4   # 只验 env (不跑全流程)
#   bash run_e2e_pipeline.sh --hf-path X --model-type gemma4 --quant-path /path/to/dopt
#
# seq_len 固定 64 (converter 代码层默认, CLI 不再暴露 --seq-len); gemma4 run_gemma4_gen.py PREFILL_SEQ 自定。
# --num-layers N: 只导出前 N 层 (slice/debug); 不传 = 全层。
# dtype: converter 按 --target-soc 派生 (Ascend→bf16, Kirin→fp16); Ascend 需 bf16
#        (ChunkGatedDeltaRule 在 910 只支持 bf16)。
# =============================================================================
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# source 共享 env (NPU 探测→NPU_MODE; CANN 自动 source; 路径派生; ensure 依赖; LD 真 CANN 无 stubs)
source "${SCRIPT_DIR}/../common/check_env.sh"

MODEL_TYPE="qwen3_5"
MODEL_TYPE_GIVEN=0
HF_PATH="${HF_PATH:-}"
PROMPT="Hello, my name is"
SEQ_LEN=64
OUTPUT_DIR=""
NUM_LAYERS=""
QUANT_DIR=""; WEIGHT_BITS=""
SKIP_EXPORT=0; SKIP_OM=0; SKIP_NPU=0; CHECK_ENV=0

require_value() {
  if [[ $# -lt 2 || -z "${2:-}" || "$2" == -* ]]; then
    echo "Error: $1 requires a non-empty value" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --hf-path)     require_value "$1" "${2:-}"; HF_PATH="$2"; shift 2;;
    --prompt)     require_value "$1" "${2:-}"; PROMPT="$2"; shift 2;;
    --seq-len)    require_value "$1" "${2:-}"; SEQ_LEN="$2"; shift 2;;
    --model-type) require_value "$1" "${2:-}"; MODEL_TYPE="$2"; MODEL_TYPE_GIVEN=1; shift 2;;
    --output-dir) require_value "$1" "${2:-}"; OUTPUT_DIR="$2"; shift 2;;
    --num-layers) require_value "$1" "${2:-}"; NUM_LAYERS="$2"; shift 2;;
    --quant-path) require_value "$1" "${2:-}"; QUANT_DIR="$2"; shift 2;;
    --weight-bits) require_value "$1" "${2:-}"; WEIGHT_BITS="$2"; shift 2;;
    --skip-export) SKIP_EXPORT=1; shift;;
    --skip-om)    SKIP_OM=1; shift;;
    --skip-npu)   SKIP_NPU=1; shift;;
    --check-env)  CHECK_ENV=1; shift;;
    -h|--help)    grep -E '^# ' "$0" | sed 's/^# //'; exit 0;;
    *) echo "unknown: $1" >&2; exit 1;;
  esac
done
[[ "$SEQ_LEN" == 64 ]] || { echo "This example exports a fixed 64-token prefill graph." >&2; exit 2; }
quant_args=()
if [[ -n "$QUANT_DIR" && -n "$WEIGHT_BITS" ]]; then
  echo "Choose --quant-path for existing weights or --weight-bits for GPTQ." >&2
  exit 2
elif [[ -n "$QUANT_DIR" ]]; then
  quant_args=(--quant-path "$QUANT_DIR")
elif [[ -n "$WEIGHT_BITS" ]]; then
  quant_args=(--quant-method gptq --weight-bits "$WEIGHT_BITS")
fi
if [[ $CHECK_ENV -eq 0 ]]; then
  [[ -n "$HF_PATH" ]] || { echo "需要 --hf-path 或 export HF_PATH=<model dir> (--check-env 不需要)" >&2; exit 1; }
  HF_PATH="$(realpath "$HF_PATH")"
fi
if [[ -n "$HF_PATH" && -f "$HF_PATH/config.json" ]]; then
  DETECTED_MODEL_TYPE="$("$CONVERTER_PYTHON" -c 'import json, sys; from cann_local_lm.models.model_registry import REGISTRY, detect_model_type; e = detect_model_type(json.load(open(sys.argv[1]))); print([k for k, v in REGISTRY.items() if v is e][0])' "$HF_PATH/config.json" 2>/dev/null || true)"
  if [[ -n "$DETECTED_MODEL_TYPE" ]]; then
    if [[ $MODEL_TYPE_GIVEN -eq 1 && "$MODEL_TYPE" != "$DETECTED_MODEL_TYPE" ]]; then
      echo "--model-type $MODEL_TYPE 与 config.json 识别的模型类型 ($DETECTED_MODEL_TYPE) 不一致" >&2
      exit 1
    fi
    MODEL_TYPE="$DETECTED_MODEL_TYPE"
  fi
fi
[[ -z "$OUTPUT_DIR" ]] && OUTPUT_DIR="$SCRIPT_DIR/output/e2e_${MODEL_TYPE}"
OUTPUT_DIR="$(realpath -m "$OUTPUT_DIR")"

CONVERTER="$PROJECT_ROOT/cann_local_lm/converter/cann_lm_converter.py"
COMPILE_BIN="$PROJECT_ROOT/build/cann_lm_compile"
NPY_RUNNER_DIR="$SCRIPT_DIR/om_npu_verify"
case "$MODEL_TYPE" in
  qwen3_5) RUNNER="$NPY_RUNNER_DIR/run_qwen3_5_gen.py" ;;
  gemma4)  RUNNER="$NPY_RUNNER_DIR/run_gemma4_gen.py" ;;
  *) echo "model-type $MODEL_TYPE 暂只支持 qwen3_5/gemma4" >&2; exit 1 ;;
esac

phase() { echo ""; echo "==== [$1] $2 ===="; }
ok()   { echo "  [✓] $1"; }
ng()   { echo "  [✗] $1" >&2; }
die()  { ng "$1"; exit 1; }

# ── --check-env: 验 env 前置 (不跑全流程) ──
if [[ $CHECK_ENV -eq 1 ]]; then
  echo "################ e2e pipeline 环境检查 [NPU_MODE=$NPU_MODE] ################"
  echo "  MODEL_TYPE=$MODEL_TYPE  SOC=$SOC_VERSION  RUNNER=$(basename "$RUNNER")"
  echo ""
  echo "== ① 导出 epair (lite_export_context, 无 stubs) =="
  [[ -x "$CONVERTER_PYTHON" ]] && ok "CONVERTER_PYTHON" || ng "CONVERTER_PYTHON 缺失"
  ( cd /tmp && "$CONVERTER_PYTHON" -c "import torch,torchair,torch_delegate" ) 2>/dev/null && ok "venv: torch+torchair+torch_delegate" || ng "venv import 失败"
  [[ -f "$CONVERTER" ]] && ok "cann_lm_converter.py" || ng "converter 入口缺失"
  echo ""
  echo "== ② OM 编译 (cann_lm_compile, CPU 侧) =="
  command -v cmake &>/dev/null && ok "cmake" || ng "cmake 未找到"
  [[ -x "$COMPILE_BIN" ]] && ok "cann_lm_compile" || echo "  [!] cann_lm_compile 未构建 (bash scripts/build.sh cpp)"
  echo ""
  echo "== ③ NPU 出字 (DOPT_PYTHON + torch_npu) =="
  if [[ "$NPU_MODE" == "1" ]]; then
    if [[ -z "${DOPT_PYTHON:-}" || ! -x "$DOPT_PYTHON" ]]; then
      echo "  [!] DOPT_PYTHON 未设/不可执行 (③ 需装 torch_npu 的 python; check_env.sh 已尝试自动探测)"
    elif "$DOPT_PYTHON" -c "import torch_npu" 2>/dev/null; then
      ok "torch_npu ($DOPT_PYTHON)"
    else
      echo "  [!] $DOPT_PYTHON 无法 import torch_npu (③ 需; 常见为 torch/torch_npu/torchvision 版本错配)"
    fi
    [[ -f "$RUNNER" ]] && ok "runner: $(basename "$RUNNER")" || ng "runner 缺失"
  else
    echo "  [○] NPU_MODE=0 → ③ 跳过 (无 NPU)"
  fi
  if [[ -n "$HF_PATH" ]]; then
    [[ -f "$HF_PATH/config.json" ]] && ok "HF model: $HF_PATH" || ng "HF model config.json 缺失"
  else echo "  [!] HF_PATH 未设 (e2e 跑需 --hf-path)"; fi
  echo ""
  echo "################ 完成 ################"
  exit 0
fi

# ── ① 导出 epair (lite_export_context; env 已由 check_env.sh 设好) ──
phase ① "导出 epair (lite_export_context, 无 stubs)"
if [[ $SKIP_EXPORT -eq 1 ]]; then ok "skip ① (--skip-export), 复用 $OUTPUT_DIR"; else
  # 旧产物 (epair / OM / weight 目录) 不能混进本次结果。
  if [[ -d "$OUTPUT_DIR" && -n "$(ls -A "$OUTPUT_DIR" 2>/dev/null)" ]]; then
    die "① --output-dir 不是空目录: $OUTPUT_DIR。请换一个空目录，或清空后再运行"
  fi
  (
    mkdir -p "$OUTPUT_DIR"
    echo "  converter: --mode prefill-decode --target-soc $SOC_VERSION${NUM_LAYERS:+ --num-layers $NUM_LAYERS}"
    # 导出和编译使用同一 SoC，保证 OM 的输入类型一致。
    "$CONVERTER_PYTHON" -u "$CONVERTER" --hf-path "$HF_PATH" --output-dir "$OUTPUT_DIR" \
        --mode prefill-decode --target-soc "$SOC_VERSION" \
        ${NUM_LAYERS:+--num-layers "$NUM_LAYERS"} \
        "${quant_args[@]}" >"$OUTPUT_DIR.export.log" 2>&1 || die "① 导出失败 (见 $OUTPUT_DIR.export.log)"
  )
  [[ -f "$OUTPUT_DIR/prefill_ep_json_with_ascend_ir.json" ]] || die "① prefill ep_json 未产出 (见 $OUTPUT_DIR.export.log)"
  [[ -f "$OUTPUT_DIR/decode_ep_json_with_ascend_ir.json" ]] || die "① decode ep_json 未产出"
  [[ -f "$OUTPUT_DIR/weight_info.json" ]] || die "① weight_info 未产出"
  ok "① epair: prefill+decode ep_json + weight_info → $OUTPUT_DIR"
fi

# ── ② OM 编译 prefill+decode (cann_lm_compile; SOC 由 check_env.sh 设) ──
phase ② "OM 编译 prefill+decode (cann_lm_compile)"
if [[ $SKIP_OM -eq 1 ]]; then ok "skip ② (--skip-om)"; else
  [[ -x "$COMPILE_BIN" ]] || die "② cann_lm_compile 未构建: bash scripts/build.sh cpp"
  # prefill/ 与 decode/ 由本脚本生成，重编前清掉旧的 OM 和外置权重目录。
  if [[ -n "$OUTPUT_DIR" && "$OUTPUT_DIR" != "/" ]]; then
    rm -rf "$OUTPUT_DIR/prefill" "$OUTPUT_DIR/decode"
  fi
  if [[ -z "${GE_EXTERNAL_WEIGHT:-}" ]]; then
    echo "  GE_EXTERNAL_WEIGHT 未设置: 权重内嵌进 OM (设为 2 则在 prefill/weight、decode/weight 下生成外置权重)"
  else
    echo "  GE_EXTERNAL_WEIGHT=$GE_EXTERNAL_WEIGHT (0=内嵌/1=分文件/2=全合一)"
  fi
  (
    cd "$OUTPUT_DIR"
    for st in prefill decode; do
      mkdir -p "$st"
      echo "  compile $st → $st/$st.om"
      "$COMPILE_BIN" "${st}_ep_json_with_ascend_ir.json" weight_info.json "${st}/${st}" \
          >"$st/compile.log" 2>&1 || { ng "编译失败 (见 $st/compile.log)"; exit 1; }
      [[ -f "$st/$st.om" ]] || { ng "$st/$st.om 未产出 (见 $st/compile.log)"; exit 1; }
      ok "$st.om ($(ls -lh "$st/$st.om" | awk '{print $5}'))"
    done
  ) || die "② OM 编译失败"
  ok "② OM 就绪: $OUTPUT_DIR/{prefill,decode}/"
fi

# ── ③ NPU 出字 (仅 NPU_MODE=1; set_env_cann --npu) ──
phase ③ "NPU 出字"
_NPU_STATUS="未执行 (--skip-npu)"
_EXIT_RC=0
if [[ $SKIP_NPU -eq 1 ]]; then ok "skip ③ (--skip-npu)"; else
  # 探测与运行使用同一套环境：先 source set_env_cann.sh --npu，由它补全 DOPT_PYTHON 和 CANN 运行库。
  _npu_gate=""
  if [[ "$NPU_MODE" != "1" ]]; then
    _npu_gate="NPU_MODE=0 (无 NPU)"
  else
    # 显式指定的 DOPT_PYTHON 不可用时直接报出，不接受自动探测的替换值。
    _dopt_explicit="${DOPT_PYTHON:-}"
    _npu_gate="$(
      set +u
      source "$PROJECT_ROOT/scripts/cann_lm_compile/set_env_cann.sh" --npu >/dev/null 2>&1
      if [[ -n "$_dopt_explicit" && "${DOPT_PYTHON:-}" != "$_dopt_explicit" ]]; then
        echo "显式指定的 DOPT_PYTHON=$_dopt_explicit 无法 import torch_npu (排查: $_dopt_explicit -c 'import torch_npu'). 去掉该变量可自动探测, 或改指一个装了 torch_npu 的 python"
      elif [[ -z "${DOPT_PYTHON:-}" || ! -x "$DOPT_PYTHON" ]]; then
        echo "DOPT_PYTHON 未设或不可执行 (当前: ${DOPT_PYTHON:-<空>}). 修复: export DOPT_PYTHON=/path/to/python3, 该 python 需能 import torch_npu"
      elif ! "$DOPT_PYTHON" -c "import torch_npu, torch; assert torch.npu.is_available()" 2>/dev/null; then
        echo "$DOPT_PYTHON 无法 import torch_npu 或 torch.npu.is_available()=False (排查: $DOPT_PYTHON -c 'import torch_npu'; 常见为 torch/torch_npu/torchvision 版本错配)"
      fi
    )"
  fi
  if [[ -z "$_npu_gate" ]]; then
    ok "检测到 NPU + torch_npu → 跑 npu_verify"
    PREFILL_OM="$OUTPUT_DIR/prefill/prefill.om"
    DECODE_OM="$OUTPUT_DIR/decode/decode.om"
    [[ -f "$PREFILL_OM" && -f "$DECODE_OM" ]] || die "③ 缺 OM (先跑 ② 或 --skip-npu)"
    (
      source "$PROJECT_ROOT/scripts/cann_lm_compile/set_env_cann.sh" --npu >/dev/null 2>&1
      case "$(uname -m)" in
        x86_64) _arch_dir="x86_64-linux" ;;
        *) _arch_dir="aarch64-linux" ;;
      esac
      export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:${ASCEND_HOME_PATH}/${_arch_dir}/lib64:${ASCEND_HOME_PATH}/${_arch_dir}/devlib"
      export PREFILL_OM DECODE_OM HF="$HF_PATH"
      export PREFILL_SEQ=64
      # 使用随模型导出的 embedding 权重和 scale。
      if [[ -f "$OUTPUT_DIR/host_weights_info.json" ]]; then
        export HOST_WEIGHTS_INFO="$OUTPUT_DIR/host_weights_info.json"
      fi
      if [[ -n "$NUM_LAYERS" ]]; then
        export NUM_LAYERS
      fi
      export PYTHONPATH="${ASCEND_HOME_PATH}/python/site-packages:${PYTHONPATH:-}"
      cd "$NPY_RUNNER_DIR"
      echo "  runner: $(basename "$RUNNER") \"$PROMPT\""
      "$DOPT_PYTHON" "$(basename "$RUNNER")" "$PROMPT"
    ) || die "③ npu_verify 失败"
    ok "③ npu_verify 出字完成"
    _NPU_STATUS="完成"
  else
    _NPU_STATUS="未执行 (${_npu_gate})"
    # 有 NPU 却跑不了 ③ 属于环境问题，按失败退出；无 NPU 时不算失败。
    [[ "$NPU_MODE" == "1" ]] && _EXIT_RC=1
    echo "  [!] 跳过 ③ (①② 已完成): ${_npu_gate}"
    echo "      修复后可单独重跑 ③: bash $0 --model-type $MODEL_TYPE --hf-path \"$HF_PATH\" --skip-export --skip-om --output-dir \"$OUTPUT_DIR\" --prompt \"$PROMPT\""
  fi
fi

echo ""
if [[ "$_NPU_STATUS" == "完成" ]]; then
  echo "==== 端到端完成 (① 导出 epair → ② OM 编译 → ③ NPU 出字) ===="
else
  echo "==== ① ② 已就绪，③ NPU 出字${_NPU_STATUS} ===="
fi
echo "  epair: $OUTPUT_DIR/"
echo "  OM:    $OUTPUT_DIR/{prefill,decode}/*.om"
exit "$_EXIT_RC"
