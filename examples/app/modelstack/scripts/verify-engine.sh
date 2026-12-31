#!/bin/sh
# 校验工程内 build-only 的 cann-local-lm 引擎副本与「上游源码 + 本地补丁」一致。
# 引擎源码本身不入库；一致性由 scripts/sync-engine.sh --check 在临时目录
# 重新拷贝/打补丁后与工程内副本逐文件比对得出。
set -eu

PROJ_ROOT=$(cd "$(dirname "$0")/.." && pwd)

echo "== 校验构建时拷贝的引擎源码（上游 + 本地补丁） =="
sh "${PROJ_ROOT}/scripts/sync-engine.sh" --check
