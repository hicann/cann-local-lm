#!/bin/sh
# infiniLLM推理器 — 纯逻辑 host 测试（不构建、不连设备）
# 运行：sh scripts/test-host.sh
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

echo "== node: $(${NODE} --version) =="
"${NODE}" --disable-warning=ExperimentalWarning "${PROJ_ROOT}/scripts/test-model-policy.mjs"
"${NODE}" --disable-warning=ExperimentalWarning "${PROJ_ROOT}/scripts/test-model-layout.mjs"
"${NODE}" --disable-warning=ExperimentalWarning "${PROJ_ROOT}/scripts/test-multi-model.mjs"
"${NODE}" --disable-warning=ExperimentalWarning "${PROJ_ROOT}/scripts/test-workbuddy-config.mjs"
"${NODE}" --disable-warning=ExperimentalWarning "${PROJ_ROOT}/scripts/test-error-format.mjs"
"${NODE}" --disable-warning=ExperimentalWarning "${PROJ_ROOT}/scripts/test-think-parser.mjs"
"${NODE}" --disable-warning=ExperimentalWarning "${PROJ_ROOT}/scripts/test-tool-call-parser.mjs"
"${NODE}" --disable-warning=ExperimentalWarning "${PROJ_ROOT}/scripts/test-prompt-builder.mjs"
"${NODE}" --disable-warning=ExperimentalWarning "${PROJ_ROOT}/scripts/test-vision.mjs"
"${NODE}" --disable-warning=ExperimentalWarning "${PROJ_ROOT}/scripts/test-markdown.mjs"
"${NODE}" --disable-warning=ExperimentalWarning "${PROJ_ROOT}/scripts/audit-contrast.mjs"
echo "== 全部 host 测试通过 =="
