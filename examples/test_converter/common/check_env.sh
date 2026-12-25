#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# check_env.sh — test_converter 共享环境探测 + 分叉 (NPU/CPU 双模)
#
# 功能: NPU 探测→NPU_MODE; CANN 自动探测+兜底 source; 路径自定位派生;
#       ensure 共享依赖 (backend/third_party/stubs); converter LD 分叉 (NPU 真 CANN / CPU stubs-first)
#
# 用法 (各用例 run.sh 顶部):
#   source "$(dirname "$0")/../common/check_env.sh"
#   # 之后: $NPU_MODE, $CONVERTER_PYTHON, $STUBS_DIR, $BACKEND_LIB, $PROJECT_ROOT, LD 已设
#
set -uo pipefail
_COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${_COMMON_DIR}/../../.." && pwd)}"

# ── NPU 探测 (npu-smi 依赖 driver lib; CANN set_env 在第 26 行才 source, 此处先前置 driver lib 让 npu-smi 可执行) ──
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"
if command -v npu-smi &>/dev/null && npu-smi info &>/dev/null 2>&1; then
  export NPU_MODE=1
  _NPU_NAME="$(npu-smi info -l 2>/dev/null | grep -oE 'Ascend[0-9]+' | head -1 || true)"
  echo "[env] NPU_MODE=1 (NPU 可见: ${_NPU_NAME:- Ascend}) → converter 真 CANN, ③ 可跑"
elif ls /dev/davinci[0-9]* &>/dev/null; then
  # 昇腾边缘 SoC (如 Ascend350) 无 npu-smi, 但驱动节点 /dev/davinci* 存在 → 仍视为有 NPU。
  # ③ 的真正 gate 是 torch_npu 可用性 (run_e2e_pipeline), 此处只放开探测。
  export NPU_MODE=1
  _NPU_NAME=""
  echo "[env] NPU_MODE=1 (昇腾边缘设备: $(ls /dev/davinci[0-9]* 2>/dev/null | head -1 || true), 无 npu-smi) → ③ 视 torch_npu 而定"
else
  export NPU_MODE=0
  echo "[env] NPU_MODE=0 (无 NPU) → converter stubs-first, ③ 跳过"
fi

# ── CANN 自动探测 + 兜底 source (ASCEND_HOME_PATH 未设时遍历候选) ──
if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
  for _c in /home/developer/Ascend/cann /usr/local/Ascend/cann "${HOME}/Ascend/cann"; do
    if [[ -f "${_c}/set_env.sh" ]]; then
      echo "[env] source CANN: ${_c}/set_env.sh"
      set +u; source "${_c}/set_env.sh"; set -u   # CANN set_env.sh 用 $VAR 无默认, 临时关 -u 防 unbound
      break
    fi
  done
fi
[[ -n "${ASCEND_HOME_PATH:-}" ]] || { echo "[env] ✗ ASCEND_HOME_PATH 未设 (CANN 未安装?)"; return 1 2>/dev/null || exit 1; }
echo "[env] ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

# ── 路径自定位派生 (与 build.conf 一致, 不硬编码) ──
export TORCH_DELEGATE_HOME="${TORCH_DELEGATE_HOME:-${PROJECT_ROOT}/deps/torch-delegate}"
export TORCHAIR_ROOT="${TORCHAIR_ROOT:-${PROJECT_ROOT}/deps/torchair}"
export CONVERTER_PYTHON="${CONVERTER_PYTHON:-${TORCH_DELEGATE_HOME}/.venv/bin/python}"
export STUBS_DIR="${TORCHAIR_ROOT}/build/stubs"
export BACKEND_LIB="${PROJECT_ROOT}/build/libtorch_delegate_backend.so"
export DOPT_PYTHON="${DOPT_PYTHON:-}"  # 装 torch_npu 的系统 python; 显式设值优先
# ── DOPT_PYTHON 未设时自动探测（③ NPU 出字 / 量化 Step A 需要）──
if [[ $NPU_MODE == 1 && -z "${DOPT_PYTHON}" ]]; then
  _COMMON_ENV="${PROJECT_ROOT}/scripts/cann_lm_compile/_env_common.sh"
  if [[ -f "${_COMMON_ENV}" ]]; then
    # 在子 shell 里 source，只取回 DOPT_PYTHON（不把 set -u / AUTOLOAD 等设置泄漏到本脚本）
    _DOPT_RESOLVED="$(set +u; source "${_COMMON_ENV}" >/dev/null 2>&1; printf '%s' "${DOPT_PYTHON:-}")"
    if [[ -n "${_DOPT_RESOLVED}" ]]; then
      DOPT_PYTHON="${_DOPT_RESOLVED}"
      echo "[env] DOPT_PYTHON 自动探测: ${DOPT_PYTHON}"
    else
      echo "[env] [!] 未探测到装 torch_npu 的 python (③ NPU 出字 / 量化需要); 可 export DOPT_PYTHON=/path/to/python3 显式指定" >&2
    fi
    unset _DOPT_RESOLVED
  fi
  unset _COMMON_ENV
fi
# ── SoC 探测: NPU 模式用 torch_npu 读精确型号 (A3=Ascend910_93xx / A5=Ascend950xx)，
#    探测失败回退历史默认 Ascend910_9362；无 NPU 默认 KirinX90。SOC_VERSION 环境变量可显式覆盖。──
if [[ -z "${SOC_VERSION:-}" ]]; then
  if [[ $NPU_MODE == 1 ]]; then
    # || true: 系统 python 无 torch/torch_npu 时命令替换非零, 在 source 方 (run_e2e_pipeline
    # set -euo pipefail) 下会直接杀脚本; 探测失败走空值回退即可。
    _SOC="$("${DOPT_PYTHON:-python3}" -c 'import torch, torch_npu; print(torch.npu.get_device_name(0))' 2>/dev/null | tail -1 || true)"
    if [[ -z "${_SOC}" ]]; then
      # 兜底: 无 torch_npu 的环境 (如昇腾边缘 SoC) 直接 ctypes 问驱动 (aclplatformGetDeviceInfo,
      # 需先 aclInit + aclrtSetDevice 打开设备)。ASCEND_HOME_PATH 下找 libplatform.so。
      _SOC="$(ASCEND_SLOG_PRINT_TO_STDOUT=0 python3 2>/dev/null <<'PYEOF' | tail -1 || true
import ctypes, glob, os, sys
home = os.environ.get("ASCEND_HOME_PATH", "")
cands = [os.path.join(home, a, "lib64", "libplatform.so") for a in ("x86_64-linux", "aarch64-linux")]
cands.append(os.path.join(home, "lib64", "libplatform.so"))
for _arch in ("x86_64-linux", "aarch64-linux"):
    cands += glob.glob("/usr/local/Ascend/*/" + _arch + "/lib64/libplatform.so")
lib = next((p for p in cands if p and os.path.exists(p)), None)
if not lib:
    sys.exit(0)
d = os.path.dirname(lib)
try:
    acl = ctypes.CDLL(os.path.join(d, "libascendcl.so"), mode=ctypes.RTLD_GLOBAL)
    if acl.aclInit(None) != 0 or acl.aclrtSetDevice(0) != 0:
        sys.exit(0)
    plat = ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
    fn = plat.aclplatformGetDeviceInfo
    fn.restype = ctypes.c_int32
    fn.argtypes = [ctypes.c_int32, ctypes.c_char_p, ctypes.c_uint32]
    buf = ctypes.create_string_buffer(256)
    if fn(13, buf, 256) == 0:  # 13 = ACL_PLATFORM_SOC_VERSION
        print(buf.value.decode(errors="replace"))
except Exception:
    pass
PYEOF
)"
    fi
    case "$_SOC" in
      Ascend*) SOC_VERSION="$_SOC";;
      *)
        SOC_VERSION="Ascend910_9362"
        echo "[env] ! SoC 探测失败 (python3 无 torch_npu 且 ctypes 探测未命中?)，回退默认 ${SOC_VERSION}；A5/其他型号请显式 export SOC_VERSION=<型号>" >&2
        ;;
    esac
    unset _SOC
  else
    SOC_VERSION="KirinX90"
  fi
fi
export SOC_VERSION

# ── A5 (Ascend950*/Ascend910_95*) 前置校验: CANN >= 9.3.0 且 950 ops 存在 ──
# 9.2.0 的 ascend950 ops 为空 (连 Add 都编不了) 且缺 GetRegisteredIrDefV2 符号, 构建必败。
if [[ "${SOC_VERSION,,}" == ascend950* || "${SOC_VERSION,,}" == ascend910_95* ]]; then
  _cann_ver=""
  for _vf in "${ASCEND_HOME_PATH}/version.cfg" \
             "${ASCEND_HOME_PATH}/ascend_toolkit_install.info" \
             "${ASCEND_HOME_PATH}/tools/tools.ini" \
             "${ASCEND_HOME_PATH}/x86_64-linux/ascend_toolkit_install.info" \
             "${ASCEND_HOME_PATH}/aarch64-linux/ascend_toolkit_install.info"; do
    [[ -f "${_vf:-}" ]] || continue
    # || true: grep 无匹配返回 1, 在 source 方 set -euo pipefail 下会杀脚本
    _cann_ver="$(grep -oiE '([0-9]+\.){2}[0-9]+' "$_vf" 2>/dev/null | head -1 || true)"
    [[ -n "$_cann_ver" ]] && break
  done
  if [[ -n "$_cann_ver" && "$(printf '%s\n9.3.0\n' "$_cann_ver" | sort -V | head -1 || true)" != "9.3.0" ]]; then
    echo "[env] ✗ A5 (SOC=$SOC_VERSION) 需 CANN >= 9.3.0, 当前 ${_cann_ver} (9.2.0 缺 GetRegisteredIrDefV2 符号且 ascend950 ops 为空)" >&2
    unset _vf _cann_ver
    return 1 2>/dev/null || exit 1
  fi
  # 950 ops: kernel/ascend950* 或 config/ascend950* 任一非空即认为已装 (不同 CANN 布局有差异)
  _opp="${ASCEND_OPP_PATH:-${OPP_PATH:-${ASCEND_HOME_PATH}/opp}}"
  _found=""
  for _base in "${_opp}/built-in/op_impl/ai_core/tbe/kernel" "${_opp}/built-in/op_impl/ai_core/tbe/kernel/config"; do
    for _d in "$_base"/ascend950*; do
      [[ -d "$_d" && -n "$(ls -A "$_d" 2>/dev/null || true)" ]] && { _found="$_d"; break 2; }
    done
  done
  if [[ -z "$_found" ]]; then
    echo "[env] ✗ A5 需 950 ops: ${_opp} 下无 ascend950* ops 目录 (装 Ascend-cann-950-ops 包; CANN 9.2.0 无 ascend950 算子)" >&2
    unset _vf _cann_ver _opp _base _d _found
    return 1 2>/dev/null || exit 1
  fi
  echo "[env] A5 校验: CANN ${_cann_ver:-未知}(需>=9.3.0), 950 ops ${_found}"
  unset _vf _cann_ver _opp _base _d _found
fi

# ── Ascend350 前置校验: 350 ops kernel 必须存在 (Ascend-cann-350-ops run 包;
#    toolkit 自带的 config/ascend350 仅有 ops-info 无 kernel, 编译必败)。──
if [[ "${SOC_VERSION,,}" == ascend350* ]]; then
  _opp="${ASCEND_OPP_PATH:-${OPP_PATH:-${ASCEND_HOME_PATH}/opp}}"
  _ops350="${_opp}/built-in/op_impl/ai_core/tbe/kernel/ascend350"
  if [[ ! -d "${_ops350}" || -z "$(ls -A "${_ops350}" 2>/dev/null || true)" ]]; then
    echo "[env] ✗ Ascend350 需 350 ops kernel: ${_ops350} 不存在或为空 (装 Ascend-cann-350-ops run 包)" >&2
    unset _opp _ops350
    return 1 2>/dev/null || exit 1
  fi
  echo "[env] A350 校验: 350 ops kernel ${_ops350}"
  unset _opp _ops350
fi

# ── ensure 共享依赖 (幂等, 缺失自动建) ──
# third_party 须先于 backend: build_cpp.sh 硬检查 output/third_party/json, 缺则直接退出
source "${_COMMON_DIR}/ensure_third_party.sh" && ensure_third_party || return 1 2>/dev/null || exit 1
source "${_COMMON_DIR}/ensure_backend.sh" && ensure_backend || return 1 2>/dev/null || exit 1

# ── converter 运行 env (通用, 各用例复用) ──
# lite_export_context (LiteConfig) 绕过 aclrtSetDevice (Python 级 fake torch_npu + _get_device_id=lambda:0),
# 不需 C 级 stubs; torchair _torchair.so 闭包 (libge_runner/libascendcl/libhccl/libruntime_common) 均 NEEDED
# liberror_manager, 不需 devlib 的 libascend_hal.so (后者只被 DVPP/dump/ml 库引用).
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN=0
# plog 写入 ~/ascend/log/；需打屏时 export ASCEND_SLOG_PRINT_TO_STDOUT=1
export ASCEND_SLOG_PRINT_TO_STDOUT="${ASCEND_SLOG_PRINT_TO_STDOUT:-0}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

# ── LD: 真 CANN lib64 优先 (liberror_manager 取 host 版, 避免 devlib/aarch64 device 版干扰致
#   import torchair 失败; cann set_env.sh 先设 devlib:lib64, 此处强制 lib64 到最前覆盖). lite 模式无 stubs. ──
export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH:-}"

# A5 修复: source CANN 后 libpython 可能被解析为系统旧版致 _ctypes 符号缺失
# (_PyErr_SetLocaleString); 前置 converter python 的 LIBDIR (含正确 libpython), 幂等 prepend
if [[ -x "${CONVERTER_PYTHON:-}" ]]; then
  _PY_LIBDIR="$("${CONVERTER_PYTHON}" -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR') or '')" 2>/dev/null || true)"
  if [[ -n "${_PY_LIBDIR}" && -d "${_PY_LIBDIR}" ]]; then
    export LD_LIBRARY_PATH="${_PY_LIBDIR}:${LD_LIBRARY_PATH}"
    echo "[env] libpython 前置: ${_PY_LIBDIR} (A5 修复 _ctypes 符号)"
  fi
  unset _PY_LIBDIR
fi

unset _COMMON_DIR _NPU_NAME _c
echo "[env] 就绪 (NPU_MODE=$NPU_MODE, SOC=$SOC_VERSION, GE_EXTERNAL_WEIGHT=${GE_EXTERNAL_WEIGHT:-未设置:权重内嵌}, lite_export_context 无 stubs)"
