#!/bin/sh
# infiniLLM推理器 — 从仓库源码交叉编译 cann_local_lm 引擎（OHOS aarch64）
#
# 引擎源码不纳入 git：每次构建先由 scripts/sync-engine.sh 从仓库根的
# cann_local_lm/engine 拷贝到 entry/src/main/cpp/third_party/（build-only 目录），
# 并应用 patches/cann-local-lm/*.patch；本脚本调用其 ohos/CMakeLists.txt 完成交叉编译，
# 并把产物放进 HAP 的 libs 目录。默认流程不使用官方 v7 成品引擎。
#
# 用法：
#   scripts/build-engine.sh              # 默认 -j2；自动同步引擎源码
#   SKIP_ENGINE_SYNC=1 scripts/build-engine.sh  # 调用方已同步时跳过重复拷贝
#   CANN_LOCAL_LM_ROOT=/path/to/cann-local-lm scripts/build-engine.sh
#   JOBS=1 scripts/build-engine.sh       # 低负载机器/内存紧张时串行
#   OHOS_SDK_NATIVE=/path/to/native scripts/build-engine.sh
set -eu

PROJ_ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENGINE_DIR="${PROJ_ROOT}/entry/src/main/cpp/third_party/cann_local_lm/engine"
THIRD_PARTY="${PROJ_ROOT}/entry/src/main/cpp/third_party"
OUT_DIR="${PROJ_ROOT}/entry/src/main/libs/arm64-v8a"
BUILD_DIR="${ENGINE_BUILD_DIR:-${PROJ_ROOT}/build/engine-ohos}"
JOBS="${JOBS:-2}"

if [ "${SKIP_ENGINE_SYNC:-0}" != "1" ]; then
  sh "${PROJ_ROOT}/scripts/sync-engine.sh"
fi

SDK="${OHOS_SDK_NATIVE:-/data/service/hnp/hmos-clt.org/hmos-clt_1.0.0/sdk/default/openharmony/native}"
CMAKE="${SDK}/build-tools/cmake/bin/cmake"
NINJA="${SDK}/build-tools/cmake/bin/ninja"

if [ ! -d "${SDK}/sysroot" ]; then
  echo "ERROR: OHOS SDK native 目录无效：${SDK}" >&2
  echo "       请设置 OHOS_SDK_NATIVE 指向 .../sdk/default/openharmony/native" >&2
  exit 1
fi

echo "== 引擎源码：${ENGINE_DIR}"
echo "== SDK     ：${SDK}"
echo "== 构建目录：${BUILD_DIR}（-j${JOBS}）"

mkdir -p "${BUILD_DIR}" "${OUT_DIR}"

"${CMAKE}" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="${ENGINE_DIR}/ohos/ohos.toolchain.cmake" \
  -DOHOS_SDK_NATIVE="${SDK}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DMIRROR_THIRD_PARTY=ON \
  -DCANN_3RD_LIB_PATH="${THIRD_PARTY}" \
  -DCMAKE_MAKE_PROGRAM="${NINJA}" \
  -B "${BUILD_DIR}" \
  -S "${ENGINE_DIR}/ohos"

# 本机为高负载设备，fork/exec 偶发 EINTR（ninja 报表为 code=126）：
# 采用小并发 + 失败重试，增量构建可续跑。
ATTEMPT=0
while [ "${ATTEMPT}" -lt 6 ]; do
  ATTEMPT=$((ATTEMPT + 1))
  if "${CMAKE}" --build "${BUILD_DIR}" -- -j"${JOBS}"; then
    break
  fi
  echo "== 构建中断（第 ${ATTEMPT} 次），增量重试…" >&2
  if [ "${ATTEMPT}" -ge 6 ]; then
    echo "ERROR: 引擎构建失败" >&2
    exit 1
  fi
done

cp -f "${BUILD_DIR}/libcann_lm_engine.so" "${OUT_DIR}/"
if [ -f "${BUILD_DIR}/libc++_shared.so" ]; then
  cp -f "${BUILD_DIR}/libc++_shared.so" "${OUT_DIR}/"
else
  cp -f "${SDK}/llvm/lib/aarch64-linux-ohos/libc++_shared.so" "${OUT_DIR}/"
fi

echo "== 产物："
ls -l "${OUT_DIR}"
