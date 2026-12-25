#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# a3_quant_smoke.sh — A3 量化链路前冒烟 (PreSmoke_A3_Quant, A3 两卡池 npu=2/smoke=301)
#
# 看护对象: 数据中心量化契约 (PR #16 上线, PR #171 推广到 A5) —— W4A16 (WeightQuantBatchMatmulV2) 与
#           W8A8 (DynamicQuant + QuantBatchMatmulV4) 两条链路在 A3 真机上的
#           "① 量化导出 epair → ② OM 编译 → ③ OM 执行出字"。CPU 单测覆盖不到 GE 编译与真机执行。
#           ③ 先由 pyACL 脚本执行 OM, 再由 C++ 引擎 (CANN_ACL 后端, 取本 PR 源码现场构建) 加载同一组
#           OM 执行, 用于看护 cann_local_lm/engine 在 A3 上的模型加载、KV 缓存与调度。
#
# Usage:  bash a3_quant_smoke.sh        (由 a3_pre_smoke_action.yml 调用)
# Env:    WORKSPACE            checkout 根目录 (必填)
#         whl_url              Compile_TorchDelegate_ARM 产出的 ARM whl 下载地址 (OBS)
#         A3_SMOKE_SCHEMES     链路列表, 默认 w4a16,w8a8
#         A3_SMOKE_NUM_LAYERS  只导出前 N 层 (空=全模型); 耗时超预算时的降档开关
#         A3_SMOKE_PARALLEL    1=两条链路各占一卡并行 (默认按内存/核数自动判定), 0=串行
#         A3_SMOKE_MODEL       HF 模型目录; 镜像已预置时直接使用, 跳过 OBS 夹具
#         A3_T_EXPORT / A3_T_COMPILE / A3_T_RUN   各步骤超时 (秒), 默认 900/900/600
# 夹具:   Qwen3.5-0.8B 由 PreSmoke_A3_Fixture 在有外网的 x86 池从 hf-mirror 预取, 经 OBS 下发
#         (A3 池无外网、无模型挂载); dopt W4/W8 量化产物优先取 OBS 夹具 (可放真实 dopt 输出), 缺失时在本机
#         用舍入取整 (对称逐组/逐通道 min-max) 自举 (约 20 秒; 产物键名与格式同 dopt, 不回传)。
# 判定:   每条链路 ①②③ 全部成功, pyACL 出字 token 序列与金标一致 (金标缺失时录制并标注),
#         且 C++ 引擎出字的前 N 个 token (N 同金标比对) 与 pyACL 一致。
# 硬门禁: 以真实结果退出 (exit ${RET}), 冒烟失败阻塞流水线
set -x

RET=0
WORKSPACE="${WORKSPACE:-$(pwd)}"
PROJECT_ROOT="${WORKSPACE}"
RUNS_DIR="${WORKSPACE}/a3_runs"
FIX_DIR="${WORKSPACE}/a3_fixture"
ART_DIR="${WORKSPACE}/a3_artifacts"
UPLOAD_DIR="${WORKSPACE}/a3_fixture_upload"
TIMINGS="${RUNS_DIR}/timings.tsv"
OUT_F="${ATOMGIT_OUTPUT:-/dev/null}"
SCHEMES="${A3_SMOKE_SCHEMES:-w4a16,w8a8}"
NUM_LAYERS="${A3_SMOKE_NUM_LAYERS:-}"
T_EXPORT="${A3_T_EXPORT:-900}"
T_COMPILE="${A3_T_COMPILE:-900}"
T_RUN="${A3_T_RUN:-600}"
PROMPT="${A3_SMOKE_PROMPT:-Hello, my name is}"
RUNNER_DIR="${PROJECT_ROOT}/examples/test_converter/export_llm_model/om_npu_verify"
mkdir -p "${RUNS_DIR}" "${FIX_DIR}" "${ART_DIR}" "${UPLOAD_DIR}"
printf 'case\tstep\tseconds\n' > "${TIMINGS}"

now() { date +%s; }
mark() {  # $1=链路 $2=步骤 $3=起始时间戳: 记录步骤耗时
    local d=$(( $(now) - $3 ))
    printf '%s\t%s\t%s\n' "$1" "$2" "${d}" >> "${TIMINGS}"
    echo "[TIMING] case=$1 step=$2 ${d}s"
}
fail() { echo "A3 SMOKE FAIL: $*"; RET=1; }

# 早退: PR 未触碰量化/导出/编译/引擎相关路径时无增量信号, 直接跳过, 不占 A3 池
# (filelist 缺失/为空则照常跑, fail-safe 同 torch_delegate_smoke.sh 惯例)
FILELIST="${WORKSPACE}/pr_filelist.txt"
if [ -s "${FILELIST}" ] && ! grep -qE 'cann_local_lm/(converter|models|quant|engine)/|examples/test_(converter|engine)/|scripts/cann_lm_compile/|\.gitcode/' "${FILELIST}"; then
    echo "A3 SMOKE SKIP: PR 未改动 cann_local_lm/{converter,models,quant,engine}、examples/test_{converter,engine}、scripts/cann_lm_compile 与 .gitcode"
    tar -czf "${WORKSPACE}/a3_presmoke_runs_skip.tar.gz" --files-from /dev/null
    exit 0
fi

# ── 环境报告 (取证: 镜像里的 CANN/算子/依赖/资源, 首次接入与排障都靠这段) ──
echo "######################### A3 PreSmoke 环境报告 #########################"
echo "[ENV] date=$(date '+%F %T') nproc=$(nproc) mem_gb=$(awk '/MemTotal/{printf "%d", $2/1048576}' /proc/meminfo)"
df -h "${WORKSPACE}" /tmp 2>/dev/null | sed 's/^/[ENV] df: /'
npu-smi info 2>&1 | head -30 | sed 's/^/[ENV] npu-smi: /'
for u in https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/ https://gitcode.com/ https://hf-mirror.com/; do
    echo "[ENV] net ${u} -> $(curl -s -o /dev/null -m 5 -w '%{http_code}' "$u" 2>/dev/null || echo ERR)"
done

# CANN 环境 (冒烟镜像约定 /usr/local/Ascend, 兜底 jenkins 路径)
if [ -f /usr/local/Ascend/cann/set_env.sh ]; then
    set +u; source /usr/local/Ascend/cann/set_env.sh; set -u
elif [ -f /home/jenkins/Ascend/cann/bin/setenv.bash ]; then
    set +u; source /home/jenkins/Ascend/cann/bin/setenv.bash; set -u
else
    echo "A3 SMOKE FAIL: 未找到 CANN 环境 (set_env.sh)"
    exit 1
fi
# 防 stdout 污染: CANN runtime slog 混进 stdout 会干扰日志解析 (同 torch_delegate_smoke.sh)
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export ASCEND_GLOBAL_LOG_LEVEL="${ASCEND_GLOBAL_LOG_LEVEL:-2}"

echo "[ENV] ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-} ASCEND_OPP_PATH=${ASCEND_OPP_PATH:-}"
for f in "${ASCEND_HOME_PATH:-/nonexistent}/version.info" /usr/local/Ascend/cann-*/version.info; do
    if [ -f "$f" ]; then echo "[ENV] CANN ${f}:"; grep -E -i 'version' "$f" | head -4 | sed 's/^/[ENV]   /'; fi
done
# A3 (Ascend910_93xx) 算子是否在位: 缺内核/算子信息时 OM 编译必败
_OPP_K="${ASCEND_OPP_PATH:-${ASCEND_HOME_PATH:-/nonexistent}/opp}/built-in/op_impl/ai_core/tbe/kernel"
if [ -d "${_OPP_K}" ]; then echo "[ENV] opp kernel dirs: $(ls "${_OPP_K}" 2>/dev/null | tr '\n' ' ')"; fi
_A3_FOUND=no
for d in "${_OPP_K}"/ascend910_93*; do
    if [ -d "$d" ]; then _A3_FOUND=yes; echo "[ENV] A3 kernels: $d ($(ls "$d" | wc -l) entries)"; fi
done
echo "[ENV] 910_93 ops-info/config: $(find "${ASCEND_OPP_PATH:-/nonexistent}" -maxdepth 7 -name '*910_93*' 2>/dev/null | head -5 | tr '\n' ' ')"
[ "${_A3_FOUND}" = "yes" ] || echo "[ENV] WARN: opp 下未找到 ascend910_93* 内核目录 (镜像可能缺 A3 算子包)"

# Python 环境: 优先镜像预烘 venv (/opt/venv_smoke), 否则用镜像默认 python
if [ -d /opt/venv_smoke/bin ]; then
    source /opt/venv_smoke/bin/activate   # A2 冒烟镜像预烘的 venv; A3 镜像没有则使用镜像自带 Python
    echo "[ENV] using baked venv /opt/venv_smoke ($(python3 -c 'import torch;print(torch.__version__)' 2>/dev/null))"
fi
_CANN_SITE="${ASCEND_HOME_PATH}/python/site-packages"
_TBE_SITE="${ASCEND_OPP_PATH:-${ASCEND_HOME_PATH}/opp}/built-in/op_impl/ai_core/tbe"
# 仓内源码优先: 用本 PR 的 cann_local_lm, 而不是镜像/编译阶段装好的 whl
export PYTHONPATH="${PROJECT_ROOT}:${_CANN_SITE}:${_TBE_SITE}${PYTHONPATH:+:${PYTHONPATH}}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN=0
export PIP_NO_INDEX=1   # 默认禁止 pip 联网 (避免无谓的重试等待); 需要在线补装的位置显式放开为 0
# 本仓要求 torch 2.9 + torch_npu 2.9 (转换代码依赖 torch_npu 2.9 随附的 torchair)。镜像未预烘或版本不符时
# 在线安装配套版本 (临时手段, 稳定后应预烘进镜像)。
if ! python3 -c 'import torch, torch_npu; assert torch.__version__.startswith("2.9."), torch.__version__; assert torch_npu.__version__.startswith("2.9."), torch_npu.__version__' >/dev/null 2>&1; then
    echo "[ENV] WARN: torch/torch_npu 缺失或版本不是 2.9 ($(python3 -c 'import torch;print(torch.__version__)' 2>/dev/null || echo 无)/$(python3 -c 'import torch_npu;print(torch_npu.__version__)' 2>/dev/null || echo 无)), 在线安装配套版本"
    if ! PIP_NO_INDEX=0 timeout 900 python3 -m pip install -q "torch==2.9.0" -i https://repo.huaweicloud.com/repository/pypi/simple; then
        PIP_NO_INDEX=0 timeout 900 python3 -m pip install -q "torch==2.9.0" --index-url https://download.pytorch.org/whl/cpu \
            || echo "[ENV] WARN: torch 2.9.0 在线安装失败"
    fi
    if ! PIP_NO_INDEX=0 timeout 900 python3 -m pip install -q "torch_npu==2.9.0.post9" --index-url https://ascend.devcloud.huaweicloud.com/pypi/simple/; then
        PIP_NO_INDEX=0 timeout 900 python3 -m pip install -q "torch_npu==2.9.0.post9" -i https://repo.huaweicloud.com/repository/pypi/simple \
            || echo "[ENV] WARN: torch_npu 2.9.0.post9 在线安装失败"
    fi
    echo "[ENV] 安装后: torch=$(python3 -c 'import torch;print(torch.__version__)' 2>/dev/null) torch_npu=$(python3 -c 'import torch_npu;print(torch_npu.__version__)' 2>/dev/null)"
fi
# torchair: 冒烟 venv 未单独安装时, 用 torch_npu whl 内置的副本 (构建指南"方式 B", 无需联网)
if ! python3 -c 'import torchair' >/dev/null 2>&1; then
    # 按 torch_npu 的实际安装位置查找 (A2 镜像在 /opt/venv_smoke, A3 镜像在 /opt/conda)
    _tn_dir="$(python3 -c 'import torch_npu, os; print(os.path.dirname(torch_npu.__file__))' 2>/dev/null || true)"
    for _d in /opt/venv_smoke/lib/python*/site-packages/torch_npu/dynamo "${_tn_dir:-/nonexistent}/dynamo"; do
        if [ -d "${_d}/torchair" ]; then
            export PYTHONPATH="${_d}:${PYTHONPATH}"
            echo "[ENV] torchair: 使用 torch_npu 包内置副本 ${_d}/torchair"
            break
        fi
    done
fi

echo "[ENV] python: $(command -v python3)"
echo "[ENV] python 候选: $(for q in /opt/conda/bin/python3 /usr/bin/python3 /usr/local/bin/python3; do [ -x "$q" ] && printf '%s(%s) ' "$q" "$("$q" --version 2>&1 | tail -1)"; done)"
echo "[ENV] 构建工具: $(for c in gcc g++ cmake make git; do printf '%s=%s ' "$c" "$(command -v $c 2>/dev/null || echo MISSING)"; done)"
python3 - <<'PY' 2>/dev/null
import importlib
for m in ("torch", "torch_npu", "torchair", "torch_delegate", "transformers", "safetensors", "numpy", "datasets"):
    try:
        mod = importlib.import_module(m)
        print(f"[ENV]   {m}={getattr(mod, '__version__', '?')}")
    except Exception as e:  # noqa: BLE001
        print(f"[ENV]   {m}=MISSING ({type(e).__name__})")
PY

# converter 依赖 transformers/safetensors: 冒烟镜像未预烘时先在线补装 (临时手段, 应固化进镜像 /opt/venv_smoke)
if ! python3 -c 'import transformers, safetensors' >/dev/null 2>&1; then
    echo "[ENV] WARN: venv 缺 transformers/safetensors, 尝试从华为云 pypi 镜像补装 (镜像固化后此步自动跳过)"
    if PIP_NO_INDEX=0 timeout 420 pip install -q "transformers>=5,<6" safetensors -i https://repo.huaweicloud.com/repository/pypi/simple; then
        echo "[ENV] 已补装: $(python3 -c 'import transformers, safetensors; print(transformers.__version__, safetensors.__version__)' 2>/dev/null)"
    else
        echo "[ENV] WARN: 在线补装失败 (A3 池外网不可达?), 需把 transformers/safetensors 固化进镜像"
    fi
fi

# ── 1) 编译阶段产物: torch_delegate ARM whl + cann_lm_compile 安装包 (均为本 PR 构建产出) ──
if [ -n "${whl_url:-}" ]; then
    WHL_NAME="$(basename "${whl_url%%\?*}")"
    case "${WHL_NAME}" in
        torch_delegate-*.whl) ;;
        *) WHL_NAME="torch_delegate-0.0.0-py3-none-any.whl" ;;
    esac
    if ! wget -nv -O "${ART_DIR}/${WHL_NAME}" "${whl_url}"; then
        echo "[WARN] whl 下载失败: ${whl_url}"
        rm -f "${ART_DIR}/${WHL_NAME}"
    fi
fi
if ls ${ART_DIR}/torch_delegate-*.whl >/dev/null 2>&1; then
    if ! pip install -q --no-deps --force-reinstall ${ART_DIR}/torch_delegate-*.whl; then
        fail "安装 torch_delegate whl 失败"
    fi
else
    fail "缺 torch_delegate ARM whl (Compile_TorchDelegate_ARM 产物, whl_url=${whl_url:-空})"
fi

# 安装包名随版本变化 (cann_local_lm_converter-*.run / cann_lm_compile-*.run, 成员带 ./ 前缀), 以 tar 成员列表为准
if [ -s "${WORKSPACE}/cann_local_lm_aarch64.tar.gz" ]; then
    RUN_MEMBER="$(tar -tzf "${WORKSPACE}/cann_local_lm_aarch64.tar.gz" 2>/dev/null | grep -E '\.run$' | grep -E 'converter|cann_lm_compile' | head -1)"
    [ -n "${RUN_MEMBER}" ] || RUN_MEMBER="$(tar -tzf "${WORKSPACE}/cann_local_lm_aarch64.tar.gz" 2>/dev/null | grep -E '\.run$' | head -1)"
    echo "[ART] 安装包成员: ${RUN_MEMBER:-未找到 .run}; tar 内容: $(tar -tzf "${WORKSPACE}/cann_local_lm_aarch64.tar.gz" 2>/dev/null | tr '\n' ' ' | cut -c1-400)"
    if [ -n "${RUN_MEMBER}" ]; then
        tar -xzf "${WORKSPACE}/cann_local_lm_aarch64.tar.gz" -C "${ART_DIR}" "${RUN_MEMBER}" 2>&1 | tail -2
    fi
fi
RUNPKG="$(ls ${ART_DIR}/*.run ${ART_DIR}/*/*.run 2>/dev/null | head -1)"
if [ -n "${RUNPKG}" ]; then
    if bash "${RUNPKG}" --extract=/opt/cann-local-lm > "${ART_DIR}/extract.log" 2>&1; then
        ls -la /opt/cann-local-lm 2>/dev/null | sed 's/^/[ART] /'
        mkdir -p "${PROJECT_ROOT}/build"
        cp -f /opt/cann-local-lm/lib/libtorch_delegate_backend.so "${PROJECT_ROOT}/build/" 2>/dev/null
    else
        tail -5 "${ART_DIR}/extract.log"
        fail "cann_lm_compile 安装包解压失败: ${RUNPKG}"
    fi
else
    fail "缺 cann_lm_compile 安装包 (Compile_Ascend_ARM 产物 cann_local_lm_aarch64.tar.gz 内的 cann_local_lm_converter-*.run)"
fi
CANN_LM_COMPILE=/opt/cann-local-lm/cann_lm_compile
[ -x "${CANN_LM_COMPILE}" ] || fail "cann_lm_compile 不存在: ${CANN_LM_COMPILE}"

# ── 1b) C++ 引擎: 取本 PR 源码构建 CANN_ACL 后端, 供 ④ 加载同一组 OM ──
ENGINE_BUILD_DIR="${PROJECT_ROOT}/build_a3engine"
ENGINE_SO="${ENGINE_BUILD_DIR}/libcann_lm_engine.so"
ENGINE_LOG="${RUNS_DIR}/engine_build.log"
ENGINE_RUNNER="${PROJECT_ROOT}/examples/test_engine/ascend_a3/run_qwen3_5.py"
ENGINE_3RD="${WORKSPACE}/a3_engine_3rd"
ENGINE_JSON_URL="https://gitcode.com/cann-src-third-party/json/releases/download/v3.11.3/json-3.11.3.tar.gz"
ENGINE_JSON_ROOT=""
_json_inc="$(timeout 120 find /home/jenkins/opensource /usr/local/include /usr/include /opt/conda/include \
    -maxdepth 6 -path '*/nlohmann/json.hpp' 2>/dev/null | head -1 || true)"
if [ -n "${_json_inc}" ]; then
    case "${_json_inc}" in
        */lib_cache/json/include/nlohmann/json.hpp)
            ENGINE_JSON_ROOT="${_json_inc%%/lib_cache/json/include/*}"
            ;;
        *)
            mkdir -p "${ENGINE_3RD}/json/include"
            ln -sfn "$(dirname "${_json_inc}")" "${ENGINE_3RD}/json/include/nlohmann"
            ENGINE_JSON_ROOT="${ENGINE_3RD}"
            ;;
    esac
elif [ ! -f "${PROJECT_ROOT}/output/third_party/json/include/nlohmann/json.hpp" ]; then
    # 引擎只用到头文件 nlohmann/json.hpp: 取仓库三方库镜像的源码包, 解包成 Find 模块识别的布局
    mkdir -p "${ENGINE_3RD}/json"
    curl -fsSL --retry 3 -m 300 -o "${ENGINE_3RD}/json.tgz" "${ENGINE_JSON_URL}" \
        && tar -xzf "${ENGINE_3RD}/json.tgz" -C "${ENGINE_3RD}/json" --strip-components=1 \
        && [ -f "${ENGINE_3RD}/json/include/nlohmann/json.hpp" ] && ENGINE_JSON_ROOT="${ENGINE_3RD}"
fi
echo "[ENGINE] nlohmann/json.hpp: ${_json_inc:-镜像内未找到}; CANN_3RD_LIB_PATH=${ENGINE_JSON_ROOT:-<repo>/output}"
_t=$(now)
(
    cmake -S "${PROJECT_ROOT}" -B "${ENGINE_BUILD_DIR}" -DCMAKE_BUILD_TYPE=Release \
        -DCANN_LM_ENGINE_BACKEND=CANN_ACL -DBUILD_CONVERTER=OFF -DBUILD_TESTS=OFF \
        ${ENGINE_JSON_ROOT:+-DCANN_3RD_LIB_PATH="${ENGINE_JSON_ROOT}"} \
    && cmake --build "${ENGINE_BUILD_DIR}" --target cann_lm_engine_shared -j "$(nproc)"
) > "${ENGINE_LOG}" 2>&1
rc=$?
printf 'engine\tbuild\t%s\n' "$(( $(now) - _t ))" >> "${TIMINGS}"
echo "[ENGINE] build rc=${rc} elapsed=$(( $(now) - _t ))s"
[ ${rc} -eq 0 ] && [ -f "${ENGINE_SO}" ] || fail "C++ 引擎 (CANN_ACL) 构建失败 rc=${rc} (见 engine_build.log)"

# ── 2) 夹具: HF 模型 (OBS 预取) + dopt 量化产物 (OBS 优先, 缺失则自举) ──
# 夹具经 OBS 公开地址自行获取 (首次运行时后四项不存在属正常, 缺失不报错)
if [ -n "${a3_fixture_path:-}" ]; then
    for f in qwen3_5-0b8b.tar dopt_w4.tar dopt_w8.tar golden_w4a16.txt golden_w8a8.txt; do
        [ -s "${WORKSPACE}/${f}" ] && continue
        if wget -q -O "${WORKSPACE}/${f}" "https://ascend-ci.obs.cn-north-4.myhuaweicloud.com/${a3_fixture_path}/${f}"; then
            echo "[FIXTURE] got ${f} ($(du -h "${WORKSPACE}/${f}" | cut -f1))"
        else
            rm -f "${WORKSPACE}/${f}"; echo "[FIXTURE] ${f} 不在 OBS 上 (首次运行属正常)"
        fi
    done
fi
if [ -n "${A3_SMOKE_MODEL:-}" ] && [ -f "${A3_SMOKE_MODEL}/config.json" ]; then
    HF_DIR="${A3_SMOKE_MODEL}"
else
    HF_DIR="${FIX_DIR}/Qwen3.5-0.8B"
    if [ ! -f "${HF_DIR}/config.json" ] && [ -s "${WORKSPACE}/qwen3_5-0b8b.tar" ]; then
        _t=$(now); tar -xf "${WORKSPACE}/qwen3_5-0b8b.tar" -C "${FIX_DIR}"
        echo "[TIMING] fixture hf-untar $(( $(now) - _t ))s"
    fi
fi
if [ ! -f "${HF_DIR}/config.json" ]; then
    fail "缺 Qwen3.5-0.8B 夹具 (PreSmoke_A3_Fixture 应已预取到 OBS 的 a3_quant_fixture/qwen3_5-0b8b.tar)"
fi
for b in 4 8; do
    if [ ! -f "${FIX_DIR}/dopt_w${b}/model.safetensors" ] && [ -s "${WORKSPACE}/dopt_w${b}.tar" ]; then
        tar -xf "${WORKSPACE}/dopt_w${b}.tar" -C "${FIX_DIR}"
    fi
done
NEED_BOOTSTRAP=""
for b in 4 8; do [ -f "${FIX_DIR}/dopt_w${b}/model.safetensors" ] || NEED_BOOTSTRAP="${NEED_BOOTSTRAP} ${b}"; done
if [ -n "${NEED_BOOTSTRAP}" ] && [ -f "${HF_DIR}/config.json" ] && [ ${RET} -eq 0 ]; then
    echo "[FIXTURE] OBS 上缺 dopt 产物 (${NEED_BOOTSTRAP}), 本机用舍入取整量化自举 (格式同 dopt)"
    _t=$(now)
    if ! python3 - "${HF_DIR}" "${FIX_DIR}" ${NEED_BOOTSTRAP} <<'PY'
import json
import os
import sys

import torch
from safetensors.torch import save_file

from cann_local_lm.converter.loader import load_model

hf, out_root, bits_list = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3:]]
art = load_model(hf, dtype=torch.bfloat16, device="cpu")
model = art.model
linears = {
    n: m
    for n, m in model.named_modules()
    if isinstance(m, torch.nn.Linear) and "embed_tokens" not in n
}
embeds = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Embedding)}
print(f"[bootstrap] linears={len(linears)} embeddings={len(embeds)} bits={bits_list}", flush=True)
for bits in bits_list:
    strategy = "Quant_W8A8" if bits == 8 else "Quant_INT8-4_ECO"
    qmax, qmin = (127, -128) if bits == 8 else (7, -8)
    sd, cfg = {}, {"layer_strategy": {}}
    for name, m in linears.items():
        w = m.weight.detach().to(torch.float32)
        out_f, in_f = w.shape
        group = in_f if bits == 8 else 128
        if in_f % group != 0:
            raise SystemExit(f"{name}: in_features {in_f} 不能被 group_size {group} 整除")
        x = w.view(out_f, in_f // group, group)
        s = (x.abs().amax(dim=2) / qmax).clamp_min(1e-8)          # [out, in/group] 对称 scale
        q = torch.round(x / s.unsqueeze(-1)).clamp(qmin, qmax)
        sd[f"{name}.weight"] = (q * s.unsqueeze(-1)).view(out_f, in_f).to(torch.float16)  # dopt: 伪量化 = q*s
        sd[f"{name}.quant_op.weight_quantizer.s"] = s.reshape(-1).to(torch.float32)
        pre = f"{name}.quant_op.weight_quantizer"
        sd[f"{pre}.bit"] = torch.tensor(bits, dtype=torch.int64)
        sd[f"{pre}.unsigned_quant"] = torch.tensor(0.0, dtype=torch.float32)
        sd[f"{pre}.offset"] = torch.zeros(out_f * (in_f // group), dtype=torch.float32)
        entry = {"type": "torch.nn.Linear", "quant_strategy": strategy}
        if bits == 8:
            entry["weight"] = {"group_size": in_f, "blocksize": 128}   # 逐输出通道一组, 同 dopt_wrapper
        cfg["layer_strategy"][name] = entry
    for name, m in embeds.items():                                    # 嵌入: int8 逐行对称 (Quant_Embed_MinMax)
        w = m.weight.detach().to(torch.float32)
        s = (w.abs().amax(dim=1) / 127).clamp_min(1e-8)
        q = torch.round(w / s.unsqueeze(1)).clamp(-128, 127)
        sd[f"{name}.weight"] = (q * s.unsqueeze(1)).to(torch.float16)
        sd[f"{name}.quant_op.weight_quantizer.s"] = s.to(torch.float32)
        cfg["layer_strategy"][name] = {"type": "torch.nn.Embedding", "quant_strategy": "Quant_Embed_MinMax"}
    d = os.path.join(out_root, f"dopt_w{bits}")
    os.makedirs(d, exist_ok=True)
    save_file(sd, os.path.join(d, "model.safetensors"))
    with open(os.path.join(d, "dopt_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"[bootstrap] wrote {d} ({len(sd)} tensors)", flush=True)
PY
    then
        fail "dopt 量化产物自举失败"
    else
        echo "[TIMING] fixture bootstrap ${NEED_BOOTSTRAP} $(( $(now) - _t ))s"
        # 量化产物不回传: 单份 2 GB 以上, 从 A3 机器上传 OBS 实测超时 (HTTP 408), 而在机内重新生成只需约 20 秒。
        # 如需改用真实 dopt (GPTQ) 产物, 手工放置 dopt_w4.tar / dopt_w8.tar 到 OBS 夹具目录即可, 脚本会优先取用。
    fi
fi

# 导出环境按设计不装 torch_npu (converter venv 约定); 本镜像的 venv 带 torch_npu, 用同名桩模块屏蔽,
# 避免 import torchair 时拉起 torch_npu、与 cann_local_lm 的算子 fake 注册冲突
mkdir -p "${WORKSPACE}/a3_no_npu"
echo 'raise ImportError("A3 smoke: torch_npu hidden for export")' > "${WORKSPACE}/a3_no_npu/torch_npu.py"

# ── 3) 逐链路执行 ① 导出 → ② OM 编译 → ③ A3 出字 (每步独立超时与计时) ──
# SoC: NPU 型号自动探测 (A3=Ascend910_93xx / A5=Ascend950xx), 失败回退 Ascend910_9362; 可用 SOC_VERSION 覆盖
if [ -z "${SOC_VERSION:-}" ]; then
    _soc="$(python3 -c 'import torch, torch_npu; print(torch.npu.get_device_name(0))' 2>/dev/null | tail -1 || true)"
    case "${_soc}" in
        Ascend*) SOC_VERSION="${_soc}" ;;
        *) SOC_VERSION="Ascend910_9362"; echo "[ENV] WARN: SoC 探测失败, 回退默认 ${SOC_VERSION}" ;;
    esac
fi
echo "[ENV] SOC_VERSION=${SOC_VERSION}"

run_case() {  # $1=链路名 $2=权重位宽 $3=设备序号 (容器内可见编号)
    local scheme="$1" bits="$2" dev="$3"
    local out="${RUNS_DIR}/${scheme}"
    local dopt_dir="${FIX_DIR}/dopt_w${bits}"
    local SRC_BUILD_DIR="${PROJECT_ROOT}/build_a3smoke"
    local t rc
    mkdir -p "${out}"
    if [ ! -f "${dopt_dir}/model.safetensors" ]; then
        echo "缺 dopt 产物 ${dopt_dir}" > "${out}.status"; return 1
    fi
    export ASCEND_RT_VISIBLE_DEVICES="${dev}"

    # ① 量化导出: HF 模型 + dopt 产物 → prefill/decode 两张 epair (按位宽与 SoC 派生 W4A16 / W8A8)
    t=$(now)
    (
        cd "${PROJECT_ROOT}" || exit 1
        export PYTHONPATH="${WORKSPACE}/a3_no_npu:${PYTHONPATH}"
        timeout "${T_EXPORT}" python3 -u cann_local_lm/converter/cann_lm_converter.py \
            --hf-path "${HF_DIR}" --output-dir "${out}/epair" --mode prefill-decode \
            --target-soc "${SOC_VERSION}" ${NUM_LAYERS:+--num-layers "${NUM_LAYERS}"} \
            --quant-path "${dopt_dir}"
    ) > "${out}/1_export.log" 2>&1
    rc=$?
    mark "${scheme}" export "${t}"
    # 已知现象: converter 在 GE 收尾阶段可能挂起, 被 timeout 终止 (rc=124) 而产物已写完, 仅这种情况按产物判定;
    # 其余非零退出码 (崩溃 / OOM 等) 直接失败
    if [ ${rc} -ne 0 ] && [ ${rc} -ne 124 ]; then
        echo "① 导出进程异常退出 rc=${rc} (见 1_export.log)" > "${out}.status"
        tail -15 "${out}/1_export.log"
        return 1
    fi
    local f
    for f in prefill_ep_json_with_ascend_ir.json decode_ep_json_with_ascend_ir.json weight_info.json \
        host_weights_info.json model_config.json model.json; do
        if [ ! -s "${out}/epair/${f}" ]; then
            echo "① 导出产物缺失或为空: ${f}" > "${out}.status"
            return 1
        fi
    done
    if [ -z "$(find "${out}/epair" -maxdepth 1 -name '*.bin' -size +0 2>/dev/null | head -1)" ]; then
        echo "① 导出产物缺失: epair 下没有非空的权重文件 (*.bin)" > "${out}.status"
        return 1
    fi
    [ ${rc} -eq 0 ] || echo "[WARN] ${scheme}: 导出进程在 GE 收尾阶段超时被终止 (rc=${rc}, 已知现象), 产物齐全"

    # ② OM 编译: cann_lm_compile (本 PR 编译产物) 分别编译 prefill / decode
    #    依次尝试: a) 安装包二进制 (编译阶段产物)   b) 同一二进制 + 镜像自带 Python 的纯净环境   c) 冒烟镜像内源码现场构建
    t=$(now)
    (
        set +u; source /opt/cann-local-lm/set_env.sh; set -u
        export SOC_VERSION GE_EXTERNAL_WEIGHT=2
        export ASCEND_GLOBAL_LOG_LEVEL=0   # GE 初始化失败的具体原因只在 DEBUG 级日志里 (默认只留 ERROR 会看不到)
        # 安装包 set_env.sh 对所有 SoC 都设置了 Kirin 专用的 Python 自定义算子路径, 其插件使用包内相对导入;
        # CANN 9.3.0 的 GE 在 aclgrphBuildInitialize 阶段加载它会报
        # "attempted relative import with no known parent package" 并初始化失败。
        # Ascend 系列不需要该路径 (与仓库 scripts/cann_lm_compile/set_env.sh 的行为一致), 这里清除。
        case "${SOC_VERSION}" in
            Kirin*|kirin*) ;;
            *)
                unset ASCEND_CUSTOM_OPP_PATH ASCEND_GE_PY_PASS_PATH
                echo "[ART] SoC=${SOC_VERSION}: 已清除安装包 set_env.sh 设置的 Kirin 专用自定义算子路径 (ASCEND_CUSTOM_OPP_PATH / ASCEND_GE_PY_PASS_PATH)"
                ;;
        esac
        echo "[ART] platform_config: ${ASCEND_HOME_PATH}/data/platform_config 下 $(ls "${ASCEND_HOME_PATH}/data/platform_config" 2>/dev/null | wc -l) 个文件; 含 910_93 的: $(ls "${ASCEND_HOME_PATH}/data/platform_config" 2>/dev/null | grep -i 910_93 | tr '\n' ' ')"
        echo "[ART] opp 目录: built-in/op_impl=$(ls "${ASCEND_OPP_PATH}/built-in/op_impl" 2>/dev/null | tr '\n' ' '); vendors=$(ls "${ASCEND_OPP_PATH}/vendors" 2>/dev/null | tr '\n' ' ')"
        echo "[ART] opp config/ascend910_93: $(ls "${ASCEND_OPP_PATH}/built-in/op_impl/ai_core/tbe/config/ascend910_93" 2>/dev/null | head -8 | tr '\n' ' ')"
        echo "[ART] lib64/plugin: $(ls "${ASCEND_HOME_PATH}/lib64/plugin" 2>/dev/null | tr '\n' ' '); opskernel: $(ls "${ASCEND_HOME_PATH}/lib64/plugin/opskernel" 2>/dev/null | head -8 | tr '\n' ' ')"
        echo "[ART] cann_lm_compile 依赖的 GE/昇腾库: $(ldd "${CANN_LM_COMPILE}" 2>/dev/null | awk '{print $1}' | grep -E 'ge_|ascend|register|c_sec|slog|runtime' | tr '\n' ' ')"
        cd "${out}/epair" || exit 1
        for st in prefill decode; do
            mkdir -p "${st}"
            echo "  compile ${st} → ${st}/${st}.om"
            if "${CANN_LM_COMPILE}" "${st}_ep_json_with_ascend_ir.json" weight_info.json "${st}/${st}" \
                > "${out}/epair/${st}/compile.log" 2>&1 && [ -f "${st}/${st}.om" ]; then
                ls -la "${st}/${st}.om"
                echo "packaged" > "${out}/compile_mode.txt"
                continue
            fi
            # GE 的 TBE 融合引擎按镜像自带 Python (3.9) 初始化; 当前环境的 conda/venv (3.11) 与额外 PYTHONPATH
            # 会导致其导入 CANN 的 Python 模块失败。改用镜像自带 Python 的纯净环境重试 (芯片型号须在 source 前设好)。
            echo "  [RETRY] ${st}: 安装包二进制在当前环境失败 (见 epair/${st}/compile.log), 改用镜像自带 Python 的纯净环境重试"
            cat > "${out}/compile_clean.sh" <<'SH'
#!/bin/bash
export SOC_VERSION="$3"
set +u
source /usr/local/Ascend/cann/set_env.sh
source /opt/cann-local-lm/set_env.sh
set -u
export GE_EXTERNAL_WEIGHT=2 ASCEND_GLOBAL_LOG_LEVEL=1 ASCEND_SLOG_PRINT_TO_STDOUT=0
case "${SOC_VERSION}" in Kirin*|kirin*) ;; *) unset ASCEND_CUSTOM_OPP_PATH ASCEND_GE_PY_PASS_PATH ;; esac
cd "$1" || exit 1
echo "[CLEAN] python3=$(command -v python3) ($(python3 --version 2>&1)); PYTHONPATH=${PYTHONPATH:-未设置}"
exec /opt/cann-local-lm/cann_lm_compile "${2}_ep_json_with_ascend_ir.json" weight_info.json "${2}/${2}"
SH
            if env -i HOME=/root TERM=dumb LANG=C.UTF-8 PATH=/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin \
                    bash "${out}/compile_clean.sh" "${out}/epair" "${st}" "${SOC_VERSION}" > "${out}/epair/${st}/compile.clean.log" 2>&1 \
                && [ -f "${st}/${st}.om" ]; then
                ls -la "${st}/${st}.om"
                echo "  [RETRY] ${st}: 镜像自带 Python 的纯净环境下编译成功"
                echo "cleanenv" > "${out}/compile_mode.txt"
                continue
            fi
            # 安装包二进制 (编译镜像构建) 在本镜像内初始化 GE 失败: 在运行镜像内用本 PR 源码现场构建后重试,
            # 既用于区分"二进制与运行镜像 GE 不兼容"和其他环境问题, 也是镜像对齐前的过渡手段
            # 两条链路并行时可能同时走到这里: 用文件锁把三方库与 cann_lm_compile 的构建串行化, 后到者直接复用产物
            (
            flock -w 1800 9 || exit 1   # fd 9 在本组的重定向中打开; 等锁超时即失败
            if [ ! -x "${SRC_BUILD_DIR}/cann_lm_compile" ]; then
                echo "  [RETRY] ${st}: 安装包二进制在本镜像内初始化 GE 失败 (见 epair/${st}/compile.log), 改为源码现场构建 cann_lm_compile"
                if [ ! -d "${PROJECT_ROOT}/output/third_party/json" ]; then
                    ( cd "${PROJECT_ROOT}" && timeout 900 bash scripts/build.sh third_party ) > "${out}/build_third_party.log" 2>&1 || true
                    if [ ! -d "${PROJECT_ROOT}/output/third_party/json" ]; then
                        tail -8 "${out}/build_third_party.log"
                        echo "  三方库 nlohmann_json 构建失败 (见 build_third_party.log)"
                        exit 1
                    fi
                fi
                ( set +u; source "${PROJECT_ROOT}/scripts/cann_lm_compile/set_env.sh" >/dev/null 2>&1; set -u
                  cd "${PROJECT_ROOT}" && BUILD_DIR="${SRC_BUILD_DIR}" timeout 900 \
                      bash scripts/cann_lm_compile/build_cpp.sh --no-tests --target cann_lm_compile ) > "${out}/build_cpp.log" 2>&1 \
                    || true   # 构建脚本末尾的收尾命令可能返回非零, 以产物是否存在为准
                if [ ! -x "${SRC_BUILD_DIR}/cann_lm_compile" ]; then
                    tail -15 "${out}/build_cpp.log"
                    echo "  cann_lm_compile 源码构建失败 (见 build_cpp.log)"
                    exit 1
                fi
            fi
            ) 9>"${PROJECT_ROOT}/.a3smoke_build.lock" || exit 1
            if "${SRC_BUILD_DIR}/cann_lm_compile" "${st}_ep_json_with_ascend_ir.json" weight_info.json "${st}/${st}" \
                > "${out}/epair/${st}/compile.srcbuild.log" 2>&1 && [ -f "${st}/${st}.om" ]; then
                ls -la "${st}/${st}.om"
                echo "  [RETRY] ${st}: 源码现场构建的 cann_lm_compile 编译成功"
                echo "sourcebuild" > "${out}/compile_mode.txt"
                continue
            fi
            tail -5 "${out}/epair/${st}/compile.srcbuild.log" 2>/dev/null
            tail -5 "${out}/epair/${st}/compile.clean.log" 2>/dev/null
            echo "  ${st} 编译失败 (见 epair/${st}/compile.log 与 compile.clean.log)"
            exit 1
        done
    ) > "${out}/2_compile.log" 2>&1
    rc=$?
    mark "${scheme}" compile "${t}"
    [ ${rc} -eq 0 ] || { echo "② OM 编译失败 rc=${rc}" > "${out}.status"; return 1; }
    case "$(cat "${out}/compile_mode.txt" 2>/dev/null)" in
        sourcebuild) echo "[WARN] ${scheme}: 安装包二进制在本镜像内无法初始化 GE, OM 由源码现场构建的 cann_lm_compile 编译 (需对齐编译镜像与冒烟镜像的 CANN 构建)"; echo "compile_mode=sourcebuild" >> "${out}/notes.txt" ;;
        cleanenv) echo "[WARN] ${scheme}: 安装包二进制仅在纯净登录环境下能完成 OM 编译 (当前环境的 venv/额外 PYTHONPATH 会干扰 GE 初始化)"; echo "compile_mode=cleanenv" >> "${out}/notes.txt" ;;
    esac

    # ③ A3 出字: pyACL 加载两张 OM, prefill + 逐 token decode (外置 int8 嵌入与 scale 按 HOST_WEIGHTS_INFO 读取)
    t=$(now)
    (
        export DOPT_PYTHON="$(command -v python3)"   # 带 torch_npu 的解释器, 供 set_env_cann.sh 探测直接命中
        set +u; source "${PROJECT_ROOT}/scripts/cann_lm_compile/set_env_cann.sh" --npu >/dev/null 2>&1; set -u
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:${ASCEND_HOME_PATH}/aarch64-linux/lib64:${ASCEND_HOME_PATH}/aarch64-linux/devlib"
        export PYTHONPATH="${_CANN_SITE}:${PYTHONPATH}"
        export PREFILL_OM="${out}/epair/prefill/prefill.om" DECODE_OM="${out}/epair/decode/decode.om"
        export HF="${HF_DIR}" DEVICE_ID=0 PREFILL_SEQ=64
        [ -f "${out}/epair/host_weights_info.json" ] && export HOST_WEIGHTS_INFO="${out}/epair/host_weights_info.json"
        [ -n "${NUM_LAYERS}" ] && export NUM_LAYERS
        cd "${RUNNER_DIR}" || exit 1
        timeout "${T_RUN}" "${DOPT_PYTHON}" run_qwen3_5_gen.py "${PROMPT}"
    ) > "${out}/3_run.log" 2>&1
    rc=$?
    mark "${scheme}" run "${t}"
    [ ${rc} -eq 0 ] || { echo "③ A3 出字失败 rc=${rc} (见 3_run.log)" > "${out}.status"; return 1; }
    # NaN: argmax 恒取 0 时仍会产出一串 token, 必须显式拦截 (首次运行时还会把异常输出录成金标)
    if grep -q 'has_nan=True' "${out}/3_run.log"; then
        echo "③ A3 出字的 logits 出现 NaN (has_nan=True)" > "${out}.status"
        return 1
    fi

    # 出字金标: 固定 prompt 的贪心 token 序列应逐 token 可复现; 首次运行录制, 之后比对
    grep -oE 'tok=[0-9]+' "${out}/3_run.log" | cut -d= -f2 > "${out}/tokens.txt"
    if [ "$(wc -l < "${out}/tokens.txt")" -lt 2 ]; then
        echo "③ 出字 token 数不足 (见 3_run.log)" > "${out}.status"; return 1
    fi
    # 出字金标: 固定 prompt 的贪心解码结果应可复现。低比特量化下个别位置可能出现近似平局 (实测 W4A16 两次运行
    # 在第 6 个 token 出现分歧, W8A8 完全一致), 因此以"前 N 个 token 与金标一致"为通过标准 (图出错时开头即 diverge),
    # 并在结果里标注是否完全一致。首次运行录制金标并回传。
    local golden="${WORKSPACE}/golden_${scheme}.txt"
    local keep="${A3_SMOKE_GOLDEN_PREFIX:-5}"
    local n_tok; n_tok="$(wc -l < "${out}/tokens.txt")"
    if [ -s "${golden}" ]; then
        if [ "$(head -n "${keep}" "${golden}")" = "$(head -n "${keep}" "${out}/tokens.txt")" ]; then
            if cmp -s "${golden}" "${out}/tokens.txt"; then
                echo "PASS (golden match, ${n_tok} tokens)" > "${out}.status"
            else
                echo "PASS (前 ${keep} 个 token 与金标一致; 共 ${n_tok} tokens, 其后与金标不完全相同)" > "${out}.status"
            fi
        else
            echo "FAIL (出字前 ${keep} 个 token 与金标不一致, 详见 tokens.txt)" > "${out}.status"
            return 1
        fi
    else
        cp "${out}/tokens.txt" "${UPLOAD_DIR}/golden_${scheme}.txt"
        echo "PASS (首次运行, 已录制金标 ${n_tok} tokens)" > "${out}.status"
    fi

    # ④ C++ 引擎出字: 加载同一组 prefill/decode OM, 前 keep 个 token 须与 ③ 的 pyACL 出字一致
    # (pyACL runner 固定生成 1 + 20 个 token: prefill 末位 1 个, decode 20 步)
    t=$(now)
    (
        export DOPT_PYTHON="$(command -v python3)"
        set +u; source "${PROJECT_ROOT}/scripts/cann_lm_compile/set_env_cann.sh" --npu >/dev/null 2>&1; set -u
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:${ASCEND_HOME_PATH}/aarch64-linux/lib64:${ASCEND_HOME_PATH}/aarch64-linux/devlib"
        export CANN_LM_LIB="${ENGINE_SO}"
        export PYTHONPATH="${PROJECT_ROOT}/cann_local_lm/engine/python"
        cd "${PROJECT_ROOT}" || exit 1
        timeout "${T_RUN}" "${DOPT_PYTHON}" "${ENGINE_RUNNER}" --epair-dir "${out}/epair" \
            --tokenizer-dir "${HF_DIR}" --prompt "${PROMPT}" --max-tokens 21
    ) > "${out}/4_engine.log" 2>&1
    rc=$?
    mark "${scheme}" engine "${t}"
    if [ ${rc} -ne 0 ]; then
        echo "④ C++ 引擎出字失败 rc=${rc} (见 4_engine.log)" > "${out}.status"
        return 1
    fi
    grep -oE 'tok=[0-9]+' "${out}/4_engine.log" | cut -d= -f2 > "${out}/engine_tokens.txt"
    if [ "$(head -n "${keep}" "${out}/tokens.txt")" != "$(head -n "${keep}" "${out}/engine_tokens.txt")" ]; then
        echo "FAIL (C++ 引擎出字前 ${keep} 个 token 与 pyACL 不一致, 见 engine_tokens.txt)" > "${out}.status"
        return 1
    fi
    echo "$(cat "${out}.status"); engine PASS (前 ${keep} 个 token 与 pyACL 一致, 共 $(wc -l < "${out}/engine_tokens.txt") tokens)" > "${out}.status"
    return 0
}

# 两条链路并行时各占一卡; 导出为 CPU 密集, 内存/核数不足时改串行
PARALLEL="${A3_SMOKE_PARALLEL:-}"
if [ -z "${PARALLEL}" ]; then
    PARALLEL=1
    [ "$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo)" -ge 32 ] && [ "$(nproc)" -ge 16 ] || PARALLEL=0
fi
echo "[PLAN] schemes=${SCHEMES} parallel=${PARALLEL} num_layers=${NUM_LAYERS:-all} soc=${SOC_VERSION}"
if [ ${RET} -ne 0 ]; then
    echo "A3 SMOKE FAIL: 前置检查未通过 (见上方 A3 SMOKE FAIL 行), 未执行链路"
else
    for s in ${SCHEMES//,/ }; do
        _b=4; [ "${s}" = "w8a8" ] && _b=8
        if [ "${PARALLEL}" = "1" ]; then
            _d=0; [ "${s}" = "w8a8" ] && _d=1
            ( export OMP_NUM_THREADS=$(( $(nproc) / 2 )); run_case "${s}" "${_b}" "${_d}" ) > "${RUNS_DIR}/${s}.driver.log" 2>&1 &
        else
            run_case "${s}" "${_b}" 0 > "${RUNS_DIR}/${s}.driver.log" 2>&1
        fi
    done
    wait
fi

# ── 4) 汇总 ──
{
    echo "===== A3 PreSmoke 汇总 (soc=${SOC_VERSION}, num_layers=${NUM_LAYERS:-all}, parallel=${PARALLEL}) ====="
    printf '%-8s %-8s %-8s %-8s %-8s %-8s  %s\n' case export compile run engine total status
    for s in ${SCHEMES//,/ }; do
        _e=$(awk -v c="$s" -v k=export '$1==c && $2==k {print $3}' "${TIMINGS}" | tail -1)
        _c=$(awk -v c="$s" -v k=compile '$1==c && $2==k {print $3}' "${TIMINGS}" | tail -1)
        _r=$(awk -v c="$s" -v k=run '$1==c && $2==k {print $3}' "${TIMINGS}" | tail -1)
        _g=$(awk -v c="$s" -v k=engine '$1==c && $2==k {print $3}' "${TIMINGS}" | tail -1)
        _tot=$(( ${_e:-0} + ${_c:-0} + ${_r:-0} + ${_g:-0} ))
        printf '%-8s %-8s %-8s %-8s %-8s %-8s  %s\n' "${s}" "${_e:--}" "${_c:--}" "${_r:--}" "${_g:--}" "${_tot}" "$(cat "${RUNS_DIR}/${s}.status" 2>/dev/null || echo 'NOT RUN')"
        grep -q '^PASS' "${RUNS_DIR}/${s}.status" 2>/dev/null || RET=1
    done
    grep -E '^(fixture|engine)' "${TIMINGS}" 2>/dev/null | sed 's/^/[TIMING] /'
} > "${RUNS_DIR}/summary.txt"
cat "${RUNS_DIR}/summary.txt"   # 先落盘再显示: 不能用管道 (管道使花括号组进入子进程, RET=1 丢失 → 失败被判成通过)
for s in ${SCHEMES//,/ }; do
    grep -q '^PASS' "${RUNS_DIR}/${s}.status" 2>/dev/null && continue
    for f in "${RUNS_DIR}/${s}"/1_export.log "${RUNS_DIR}/${s}"/2_compile.log "${RUNS_DIR}/${s}"/epair/prefill/compile.log "${RUNS_DIR}/${s}"/epair/decode/compile.log "${RUNS_DIR}/${s}"/epair/prefill/compile.clean.log "${RUNS_DIR}/${s}"/epair/decode/compile.clean.log "${RUNS_DIR}/${s}"/epair/prefill/compile.srcbuild.log "${RUNS_DIR}/${s}"/build_third_party.log "${RUNS_DIR}/${s}"/build_cpp.log "${RUNS_DIR}/${s}"/3_run.log "${RUNS_DIR}/${s}"/4_engine.log "${RUNS_DIR}/${s}.driver.log"; do
        [ -f "$f" ] && { echo "===== tail -40 ${f#${WORKSPACE}/} ====="; tail -40 "$f"; }
    done
done
if [ ${RET} -ne 0 ] && [ -f "${ENGINE_LOG:-}" ]; then
    echo "===== tail -40 a3_runs/engine_build.log ====="
    tail -40 "${ENGINE_LOG}"
fi

# GE / 运行机日志 (plog): 末尾片段 + WARN/ERROR 汇总, OM 编译或出字失败时 GE 自己给出的原因在这里
_PL=$(find /root/ascend/log/debug/plog /root/ascend/log/run/plog 2>/dev/null -type f -name '*.log' -mmin -90 | head -16)
_PL="${_PL:-/dev/null}"   # 无匹配文件时不让后续命令读 stdin
{
    for f in ${_PL}; do
        echo "===== tail -120 ${f} ====="
        tail -120 "$f" 2>/dev/null
    done
} > "${RUNS_DIR}/plog_tail.txt" 2>/dev/null
{
    echo "===== WARN/ERROR 汇总 (去时间戳) ====="
    cat ${_PL} 2>/dev/null | grep -E '\[WARNING\]|\[ERROR\]|\[WARN\]' | sed -E 's/^\[([A-Z]+)\] [A-Z]+\([0-9]+,[a-z_]+\):[0-9-]+:[0-9:.]+ /[\1] /' | cut -c1-400 | tail -160
} > "${RUNS_DIR}/plog_ge_summary.txt" 2>/dev/null
# 只取 cann_lm_compile 进程的 GE 日志 (按进程名过滤), 保留初始化阶段的关键行
_PLC=$(find /root/ascend/log -type f -name 'plog-*.log' -mmin -90 -exec grep -l 'cann_lm_compile' {} + 2>/dev/null | head -8)
_PLC="${_PLC:-/dev/null}"   # 无匹配文件时不让后续命令读 stdin
{
    for f in ${_PLC}; do
        [ "${f}" = "/dev/null" ] && continue   # 无匹配的 plog 时不产生空文件 (null.gz)
        echo "===== ${f} ====="
        grep -n -i -E 'Init Start|ops.?kernel|op.?info|plugin|dlopen|platform|soc|fail|warn|error' "$f" 2>/dev/null \
            | grep -v -E 'tracing_recorder|task_fail|CloseHandle' | cut -c1-420 | tail -70
    done
} > "${RUNS_DIR}/plog_compile.txt" 2>/dev/null
# 编译进程 plog 中"算子信息库初始化失败"之前的一段 (具体原因在这里) + 完整日志压缩包
_PLC=$(find /root/ascend/log/debug/plog -type f -name 'plog-*.log' -mmin -90 -exec grep -l 'cann_lm_compile' {} + 2>/dev/null | head -4)
_PLC="${_PLC:-/dev/null}"   # 无匹配文件时不让后续命令读 stdin
{
    for f in ${_PLC}; do
        [ "${f}" = "/dev/null" ] && continue   # 无匹配的 plog 时不产生空文件 (null.gz)
        n=$(grep -n -m1 'Initialize custom and builtin sub-information library failed' "$f" 2>/dev/null | cut -d: -f1)
        echo "===== ${f} (首次失败行 ${n:-无}, 共 $(wc -l < "$f") 行) ====="
        if [ -n "${n}" ]; then
            sed -n "$(( n > 260 ? n - 260 : 1 )),$(( n + 2 ))p" "$f" | grep -v -E 'error_manager.cc:(747|758)' | cut -c1-440
        fi
        gzip -c "$f" > "${RUNS_DIR}/$(basename "$f").gz" 2>/dev/null
    done
} > "${RUNS_DIR}/plog_compile_window.txt" 2>/dev/null


# ── 5) 产物打包 (workflow 上传 OBS: 运行日志恒打包; 自举夹具与金标仅在产生时打包) ──
# 只打包日志/状态/计时 (导出的权重目录达 GB 级, 不上传)
( cd "${WORKSPACE}" && find a3_runs -type f \( -name '*.log' -o -name '*.status' -o -name '*.txt' -o -name '*.tsv' -o -name 'model_config.json' -o -name 'plog-*.log.gz' \) ) > "${WORKSPACE}/a3_runs_filelist.txt"
tar -czf "${WORKSPACE}/a3_presmoke_runs_$(date +%Y%m%d%H%M%S).tar.gz" -C "${WORKSPACE}" -T "${WORKSPACE}/a3_runs_filelist.txt"
# 录制的金标留在回传目录, 由 workflow 的 upload_fixture 步骤逐个上传到 OBS 固定目录, 后续运行按文件名取用比对
# 仅当整轮全部通过才回传: 失败的运行其金标/量化产物不可信, 不能共享给后续 PR
if [ -n "$(ls -A "${UPLOAD_DIR}" 2>/dev/null)" ]; then
    if [ ${RET} -eq 0 ]; then
        echo "has_fixture=yes" >> "${OUT_F}"
        echo "[FIXTURE] 回传: $(ls -1 "${UPLOAD_DIR}" | tr '\n' ' ')"
    else
        echo "[FIXTURE] 本轮未全部通过, 不回传金标与量化产物: $(ls -1 "${UPLOAD_DIR}" | tr '\n' ' ')"
    fi
fi

echo ""
if [ ${RET} -eq 0 ]; then
    echo "A3 SMOKE PASS: W4A16/W8A8 量化链路在 A3 上导出、编译、出字全部通过, C++ 引擎出字与 pyACL 一致"
else
    echo "A3 SMOKE FAIL: 详见上方日志与 ${RUNS_DIR}/summary.txt"
fi
exit ${RET}
