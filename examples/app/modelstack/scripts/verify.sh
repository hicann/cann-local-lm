#!/bin/sh
# 构建产物验证：引擎副本一致性 + HAP 结构 + native 符号
set -eu

PROJ_ROOT=$(cd "$(dirname "$0")/.." && pwd)
HAP="${PROJ_ROOT}/entry/build/default/outputs/default/entry-default-unsigned.hap"
SDK="${OHOS_SDK_NATIVE:-/data/service/hnp/hmos-clt.org/hmos-clt_1.0.0/sdk/default/openharmony/native}"
NM="${SDK}/llvm/bin/llvm-nm"
READELF="${SDK}/llvm/bin/llvm-readelf"

echo "==== 1. 引擎副本与上游+补丁一致 ===="
sh "${PROJ_ROOT}/scripts/verify-engine.sh"

if [ ! -f "${HAP}" ]; then
  echo "ERROR: 未找到 HAP，请先执行 scripts/build.sh" >&2
  exit 1
fi

echo "==== 2. HAP 内容 ===="
unzip -l "${HAP}" | grep -E "libs/arm64-v8a|module.json|\.abc|resources.index" || true

for lib in libcannlmcore.so libcann_lm_engine.so libc++_shared.so; do
  if unzip -l "${HAP}" | grep -q "libs/arm64-v8a/${lib}"; then
    echo "[OK] HAP 内含 ${lib}"
  else
    echo "[FAIL] HAP 缺少 ${lib}" >&2
    exit 1
  fi
done

echo "==== 3. 解包后符号与依赖检查 ===="
WORK="${HOME}/.cache/modeldock-verify"
rm -rf "${WORK}"
mkdir -p "${WORK}"
unzip -o -q "${HAP}" -d "${WORK}"
LIBS="${WORK}/libs/arm64-v8a"

if [ -x "${NM}" ]; then
  if "${NM}" -D --defined-only "${LIBS}/libcann_lm_engine.so" | grep "CANN_LMEngine_ExecutorCreate" > /dev/null; then
    echo "[OK] libcann_lm_engine.so 导出 CANN_LMEngine_ExecutorCreate"
  else
    echo "[FAIL] 引擎 C ABI 符号缺失" >&2
    exit 1
  fi
  if "${READELF}" --dyn-syms "${LIBS}/libcannlmcore.so" | grep "napi_module_register" > /dev/null; then
    echo "[OK] libcannlmcore.so 引用 napi_module_register"
  else
    echo "[WARN] 未见 napi_module_register（构造器注册可能被内联）"
  fi
  SYMBOLS=$("${NM}" -D --defined-only "${LIBS}/libcannlmcore.so" | wc -l)
  echo "[INFO] libcannlmcore.so 动态导出符号数：${SYMBOLS}"
fi

if [ -x "${READELF}" ]; then
  echo "-- libcannlmcore.so 依赖 --"
  "${READELF}" -d "${LIBS}/libcannlmcore.so" | grep -E "NEEDED|RUNPATH|RPATH" || true
fi

echo "==== 4. 产物大小 ===="
ls -l "${HAP}"
echo "验证通过。"
