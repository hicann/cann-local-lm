#!/bin/sh
# 只构建 HAP：跳过引擎同步与交叉编译，适用于只改 ArkTS / 资源 / 签名的迭代。
# 等价写法：sh scripts/build.sh --arkts-only
set -eu

PROJ_ROOT=$(cd "$(dirname "$0")/.." && pwd)
exec sh "${PROJ_ROOT}/scripts/build.sh" --arkts-only
