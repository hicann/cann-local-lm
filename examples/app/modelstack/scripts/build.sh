#!/bin/sh
# 一键构建：同步三方引擎源码 → 编译引擎 .so → HAP
# 默认使用仓库内的 cann-local-lm 引擎源码编译，不依赖官方 v7 成品引擎。
# Release 发布要求：build-profile 的 release 构建模式必须保留 packOptions.installerMode: true。
#
# 依赖：DevEco CLI（devecocli）或 hvigorw；OHOS SDK（默认使用本机 Command Line Tools）。
#   scripts/build.sh               # 完整构建（引擎 + HAP/APP，默认 release 模式，用于发布）
#   scripts/build.sh --debug       # 调试模式构建（本地调试；配合调试签名配置使用）
#   scripts/build.sh --arkts-only  # 只构建 HAP/APP（跳过引擎同步/编译；改 ArkTS/资源时用）
#   scripts/build.sh --release     # 兼容参数，等同默认 release
#   JOBS=1 scripts/build.sh        # 低负载设备串行编引擎
#
# 签名：仓库内 build-profile.json5 不带任何本地签名材料（其他设备 clone 后可直出
# unsigned HAP）。如需 signed HAP/APP，把含 signingConfigs 的配置放到
# build-profile.local.json5（已 gitignore），build.sh 会在构建期间临时启用并在
# 结束后恢复 build-profile.json5。
# 注意：只有本地配置是 release 证书/Profile 时，才应使用默认 release 构建进行发布。
set -eu

PROJ_ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "${PROJ_ROOT}"

ARKTS_ONLY=0
BUILD_MODE=release
for arg in "$@"; do
  case "${arg}" in
    --arkts-only)
      ARKTS_ONLY=1
      ;;
    --debug)
      BUILD_MODE=debug
      ;;
    --release)
      BUILD_MODE=release
      ;;
    -h|--help)
      sed -n '2,17p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: 未知参数 ${arg}（支持 --arkts-only、--debug、--release、--help）" >&2
      exit 2
      ;;
  esac
done

TRACKED_PROFILE="${PROJ_ROOT}/build-profile.json5"
LOCAL_PROFILE="${PROJ_ROOT}/build-profile.local.json5"
PROFILE_BACKUP=""

restore_profile() {
  if [ -n "${PROFILE_BACKUP}" ] && [ -f "${PROFILE_BACKUP}" ]; then
    cp -f "${PROFILE_BACKUP}" "${TRACKED_PROFILE}"
    rm -f "${PROFILE_BACKUP}"
  fi
}
trap restore_profile EXIT INT TERM

build_with_cli() {
  # --product 且不传 --modules 时，DevEco CLI 以 product 方式执行 assembleApp，
  # 会同时产出 HAP 与 installerMode 的 .app；只传 module 则只执行 assembleHap。
  if [ "${BUILD_MODE}" = "release" ]; then
    "$@" --product default --build-mode release
  else
    "$@" --product default --build-mode debug
  fi
}

if [ "${ARKTS_ONLY}" = "1" ]; then
  echo "==== 1-2/3 跳过引擎同步/交叉编译（--arkts-only） ===="
  echo "== 复用 entry/src/main/libs/arm64-v8a 的已有产物"
  for f in entry/src/main/libs/arm64-v8a/libcann_lm_engine.so entry/src/main/libs/arm64-v8a/libc++_shared.so; do
    if [ ! -f "${f}" ]; then
      echo "ERROR: 缺少 ${f}，请先执行完整构建：sh scripts/build.sh" >&2
      exit 1
    fi
  done
else
  echo "==== 1/3 同步三方引擎源码（构建时拷贝） ===="
  sh scripts/sync-engine.sh

  echo "==== 2/3 交叉编译 cann_local_lm 引擎 ===="
  SKIP_ENGINE_SYNC=1 sh scripts/build-engine.sh
fi

echo "==== 3/3 构建 HAP/APP（${BUILD_MODE}） ===="
if [ -f "${LOCAL_PROFILE}" ]; then
  PROFILE_BACKUP="${PROJ_ROOT}/build/build-profile.repo.json5"
  mkdir -p "${PROJ_ROOT}/build"
  cp -f "${TRACKED_PROFILE}" "${PROFILE_BACKUP}"
  cp -f "${LOCAL_PROFILE}" "${TRACKED_PROFILE}"
  echo "== 使用本地签名配置 build-profile.local.json5（构建后自动恢复 build-profile.json5）"
fi

if [ -n "${DEVECO_CLI:-}" ] && [ -f "${DEVECO_CLI}" ]; then
  build_with_cli "${DEVECO_CLI}" build
elif command -v devecocli > /dev/null 2>&1; then
  build_with_cli devecocli build
elif [ -f "${HOME}/.cache/tools/dec/node_modules/@deveco/deveco-cli/cli.js" ]; then
  NODE_BIN="${NODE_BIN:-${HOME}/.dsh-runtime/node}"
  if [ ! -x "${NODE_BIN}" ]; then
    NODE_BIN=$(command -v node)
  fi
  build_with_cli "${NODE_BIN}" "${HOME}/.cache/tools/dec/node_modules/@deveco/deveco-cli/cli.js" build
elif [ "${BUILD_MODE}" = "release" ]; then
  echo "ERROR: release 构建需要 DevEco CLI（devecocli）；请安装或在 DevEco Studio 里选择 release 构建" >&2
  exit 1
elif [ -x "${PROJ_ROOT}/entry/node_modules/.bin/hvigorw" ]; then
  "${PROJ_ROOT}/entry/node_modules/.bin/hvigorw" assembleHap
else
  echo "ERROR: 未找到 devecocli / hvigorw，请安装 DevEco CLI 或在 DevEco Studio 中构建" >&2
  exit 1
fi

restore_profile

HAP_DIR="${PROJ_ROOT}/entry/build/default/outputs/default"
APP_DIR="${PROJ_ROOT}/build/outputs/default"
echo "==== 产物 ===="
if ls "${HAP_DIR}"/entry-default-*.hap > /dev/null 2>&1; then
  ls -l "${HAP_DIR}"/entry-default-*.hap
else
  echo "ERROR: 未找到 HAP 产物（${HAP_DIR}）" >&2
  exit 1
fi
if ls "${APP_DIR}"/*.app > /dev/null 2>&1; then
  ls -l "${APP_DIR}"/*.app
fi
