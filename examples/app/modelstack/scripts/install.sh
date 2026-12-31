#!/bin/sh
# 开发者自验证：安装本次构建的 signed HAP 并启动应用（hdc 安装）
#
# 用法：
#   sh scripts/install.sh                      默认安装 entry/build/default/outputs/default/entry-default-signed.hap
#   sh scripts/install.sh <signed-hap路径>     安装指定 HAP
#   TARGET=<序列号|IP:端口> sh scripts/install.sh  多设备时指定目标
#   NO_START=1 sh scripts/install.sh           只安装，不自动启动
#   HDC=/path/to/hdc sh scripts/install.sh     指定 hdc
#
# 首次使用前请按 DEVELOPER.md 配置本地调试签名（build-profile.local.json5）。
set -eu

PROJ_ROOT=$(cd "$(dirname "$0")/.." && pwd)
HAP_DEFAULT="${PROJ_ROOT}/entry/build/default/outputs/default/entry-default-signed.hap"

case "${1:-}" in
  -h|--help)
    cat <<'EOF'
用法：
  sh scripts/install.sh                      安装本次构建的 signed HAP 并启动应用
  sh scripts/install.sh <signed-hap路径>     安装指定 HAP（例如重新签名后的包）

环境变量：
  HDC=/path/to/hdc       指定 hdc（默认自动查找）
  TARGET=<序列号|IP:端口> 连接多台设备时指定目标设备
  NO_START=1             只安装，不自动启动应用

首次使用前请配置本地调试签名，步骤见 DEVELOPER.md。
EOF
    exit 0
    ;;
esac

HAP="${1:-${HAP:-${HAP_DEFAULT}}}"
case "$HAP" in
  *unsigned*)
    echo "ERROR: 不能安装 unsigned HAP：$HAP" >&2
    echo "       请先配置本地调试签名并执行 sh scripts/build.sh --debug，详见 DEVELOPER.md" >&2
    exit 1
    ;;
esac

exec sh "${PROJ_ROOT}/packaging/install.sh" "$HAP"
