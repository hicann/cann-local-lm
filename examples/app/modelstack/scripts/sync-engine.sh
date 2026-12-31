#!/bin/sh
# infiniLLM推理器 — 构建时同步 cann-local-lm 引擎源码（引擎源码不纳入 git）
#
# 每次构建前从 cann-local-lm 仓库读取并拷贝到工程内 build-only 目录：
#   <repo>/cann_local_lm/engine                        -> entry/src/main/cpp/third_party/cann_local_lm/engine
#   <repo>/executorch_npu/third_party/nlohmann_json    -> entry/src/main/cpp/third_party/json
#   <repo>/cmake/third_party/modules                   -> entry/src/main/cpp/third_party/cmake/third_party/modules
# 然后按文件名顺序应用 patches/cann-local-lm/*.patch（应用侧本地适配，不修改上游源码）。
#
# 用法：
#   scripts/sync-engine.sh            # 同步到工程（build-engine.sh 会自动调用）
#   scripts/sync-engine.sh --check    # 只校验工程内副本与“上游 + 本地补丁”一致
#   CANN_LOCAL_LM_ROOT=/path/to/cann-local-lm scripts/sync-engine.sh
set -eu

PROJ_ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAGE_ROOT="${PROJ_ROOT}/entry/src/main/cpp/third_party"
PATCH_DIR="${PROJ_ROOT}/patches/cann-local-lm"
MODE="${1:-sync}"

find_repo_root() {
    d="$1"
    while [ "${d}" != "/" ] && [ -n "${d}" ]; do
        if [ -f "${d}/cann_local_lm/engine/ohos/CMakeLists.txt" ]; then
            printf '%s\n' "${d}"
            return 0
        fi
        d=$(dirname "${d}")
    done
    return 1
}

if [ -n "${CANN_LOCAL_LM_ROOT:-}" ]; then
    REPO_ROOT=$(cd "${CANN_LOCAL_LM_ROOT}" && pwd)
else
    REPO_ROOT=$(find_repo_root "${PROJ_ROOT}" || true)
fi

if [ -z "${REPO_ROOT:-}" ] || [ ! -f "${REPO_ROOT}/cann_local_lm/engine/ohos/CMakeLists.txt" ]; then
    echo "ERROR: 找不到 cann-local-lm 源码根（需包含 cann_local_lm/engine/ohos/CMakeLists.txt）。" >&2
    echo "       请把应用放在 cann-local-lm 仓库内，或设置 CANN_LOCAL_LM_ROOT=<cann-local-lm 仓库根>。" >&2
    exit 1
fi

ENGINE_SRC="${REPO_ROOT}/cann_local_lm/engine"
JSON_SRC="${REPO_ROOT}/executorch_npu/third_party/nlohmann_json"
CMAKE_MODULE_SRC="${REPO_ROOT}/cmake/third_party/modules"

for p in "${ENGINE_SRC}/ohos/CMakeLists.txt" \
         "${JSON_SRC}/include/nlohmann/json.hpp" \
         "${CMAKE_MODULE_SRC}/Findnlohmann_json.cmake"; do
    if [ ! -f "${p}" ]; then
        echo "ERROR: 缺少构建所需的三方文件：${p}" >&2
        exit 1
    fi
done

stage_tree() {
    dest="$1"
    rm -rf "${dest}/cann_local_lm" "${dest}/json" "${dest}/cmake"
    mkdir -p "${dest}/cann_local_lm" "${dest}/json" "${dest}/cmake/third_party/modules"
    # -a 保留 mtime：未变化的源文件不会触发引擎/桥接层全量重编
    cp -a "${ENGINE_SRC}" "${dest}/cann_local_lm/engine"
    cp -a "${JSON_SRC}/." "${dest}/json/"
    cp -a "${CMAKE_MODULE_SRC}/." "${dest}/cmake/third_party/modules/"

    if [ -d "${PATCH_DIR}" ]; then
        for p in "${PATCH_DIR}"/*.patch; do
            [ -f "${p}" ] || continue
            # PR #2 起 input_assembler.cpp 已原生提供 MaskMode::None，遇到已适配上游时优雅跳过 0002
            if [ "$(basename "${p}")" = "0002-input-assembler-maskless.patch" ] && \
               grep -q "MaskMode::None" "${dest}/cann_local_lm/engine/core/component/input_assembler/input_assembler.cpp" 2>/dev/null; then
                continue
            fi
            if ! patch -l -s -p1 -d "${dest}/cann_local_lm/engine" -i "${p}"; then
                echo "ERROR: 应用本地补丁失败：${p}" >&2
                exit 1
            fi
        done
    fi
}

if [ "${MODE}" = "--check" ]; then
    CHECK_ROOT="${PROJ_ROOT}/build/engine-sync-check"
    CHECK_DIFF="${PROJ_ROOT}/build/engine-sync-check.diff"
    rm -rf "${CHECK_ROOT}" "${CHECK_DIFF}"
    mkdir -p "${CHECK_ROOT}"
    stage_tree "${CHECK_ROOT}"

    if [ ! -d "${STAGE_ROOT}/cann_local_lm/engine" ]; then
        echo "[FAIL] 未找到构建时拷贝的引擎源码：${STAGE_ROOT}/cann_local_lm/engine" >&2
        echo "       请先执行 scripts/sync-engine.sh" >&2
        rm -rf "${CHECK_ROOT}"
        exit 1
    fi

    if diff -rq "${CHECK_ROOT}" "${STAGE_ROOT}" > "${CHECK_DIFF}" 2>&1; then
        rm -rf "${CHECK_ROOT}" "${CHECK_DIFF}"
        echo "[OK] 工程内三方源码与「上游 + 本地补丁」一致（构建时拷贝）"
        exit 0
    fi

    echo "[FAIL] 工程内三方源码与「上游 + 本地补丁」不一致：" >&2
    head -20 "${CHECK_DIFF}" >&2
    rm -rf "${CHECK_ROOT}"
    exit 1
fi

if [ "${MODE}" != "sync" ]; then
    echo "ERROR: 未知参数：${MODE}（仅支持 --check）" >&2
    exit 1
fi

echo "== 三方源码（构建时拷贝）：${ENGINE_SRC}"
echo "== 拷贝到：${STAGE_ROOT}"
mkdir -p "${STAGE_ROOT}"
stage_tree "${STAGE_ROOT}"
if [ -d "${PATCH_DIR}" ]; then
    count=$(find "${PATCH_DIR}" -maxdepth 1 -name '*.patch' | wc -l | tr -d ' ')
    echo "== 已应用本地补丁：${count} 个（${PATCH_DIR}）"
fi
