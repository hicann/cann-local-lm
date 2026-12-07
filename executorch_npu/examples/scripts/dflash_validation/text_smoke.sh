#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
# Run in the device environment with matching packages and both built runners.
set -eo pipefail

: "${RUN:?Set RUN to the validation artifact root}"
: "${MODEL_ROOT:?Set MODEL_ROOT to the checkpoint directory}"
case "${1:-}" in
  qwen) family=qwen3_5; checkpoint=Qwen3.5-0.8B ;;
  gemma) family=gemma4; checkpoint=gemma-4-E2B-it ;;
  *) echo 'Usage: bash text_smoke.sh {qwen|gemma}' >&2; exit 2 ;;
esac

source "$(dirname "${BASH_SOURCE[0]}")/../env.sh"
output="${SMOKE_RESULTS:-$RUN/device-results}/text-smoke/$1"
build_dir=${CANN_ET_BUILD_DIR:-build/release}
if [[ $build_dir != /* ]]; then build_dir="$EXECUTORCH_NPU_ROOT/$build_dir"; fi
runner_dir=${RUNNER_DIR:-$build_dir}
mkdir -p "$output"
for mode in off dflash; do
  args=()
  runner="$runner_dir/executorch_npu_stateful_runner"
  if [[ "$mode" == dflash ]]; then
    args=(--provider dflash --draft-tokens 4)
    runner="$runner_dir/executorch_npu_dflash_runner"
  fi
  cmd=(python -m "examples.$family.inference.session"
       --model-path "$MODEL_ROOT/$checkpoint"
       --pte-dir "$RUN/packages/$1-$mode" --runner "$runner"
       --prompt "List the positive integers in order, starting with one."
       --max-seq-len 256 --max-new-tokens 8 --device-id "${DEVICE_ID:-1}"
       --state-namespace "text-smoke-$1-$mode" "${args[@]}")
  printf '%q ' "${cmd[@]}" > "$output/$mode.command"
  printf '\n' >> "$output/$mode.command"
  "${cmd[@]}" > "$output/$mode.log" 2>&1 || { tail -60 "$output/$mode.log"; exit 1; }
done

python - "$output" <<'PYTHON'
import json
import re
import sys
from pathlib import Path

directory = Path(sys.argv[1])
tokens = {}
for mode in ("off", "dflash"):
    log = (directory / f"{mode}.log").read_text()
    tokens[mode] = [int(value) for value in re.findall(r"(?m)^ASCEND_SESSION_TOKEN [^\n]*?token_id=(\d+)", log)]
    if not tokens[mode] or "Generated text:" not in log:
        raise SystemExit(f"{mode}: missing generated token IDs or decoded text")
matched = tokens["off"] == tokens["dflash"]
report = json.dumps({"match": matched, "token_ids": tokens}, indent=2)
(directory / "comparison.json").write_text(report + "\n")
print(report)
sys.exit(0 if matched else 1)
PYTHON
