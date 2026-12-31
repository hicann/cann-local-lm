#!/bin/sh
# WorkBuddy models.json 纯逻辑 host 侧测试（不构建、不连设备、不走系统授权）
#
# 运行：sh scripts/test-workbuddy-config.sh
set -eu

PROJ_ROOT=$(cd "$(dirname "$0")/.." && pwd)

if [ -n "${NODE_BIN:-}" ] && [ -x "${NODE_BIN}" ]; then
  NODE="${NODE_BIN}"
elif command -v node > /dev/null 2>&1; then
  NODE=$(command -v node)
elif [ -x "${HOME}/.dsh-runtime/node" ]; then
  NODE="${HOME}/.dsh-runtime/node"
else
  echo "ERROR: 未找到 node，请设置 NODE_BIN 或把 node 放入 PATH" >&2
  exit 1
fi

exec "${NODE}" --disable-warning=ExperimentalWarning "${PROJ_ROOT}/scripts/test-workbuddy-config.mjs" "$@"
