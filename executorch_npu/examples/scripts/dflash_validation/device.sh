#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.
# Run on the CPU host. RUN is local and NPU_RUN is on the SSH destination.
set -euo pipefail
: "${RUN:?Set RUN to the CPU artifact directory}"
: "${NPU_HOST:?Set NPU_HOST to the SSH destination}"
: "${NPU_RUN:?Set NPU_RUN to a writable artifact directory on the NPU host}"
scripts=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
npu_src=${NPU_SRC:-$NPU_RUN/device-src/executorch_npu}
npu_bin=${NPU_RUNNER_DIR:-$npu_src/build/release}
if [[ $RUN != /* || $NPU_RUN != /* || $npu_src != /* || $npu_bin != /* ]]; then
    echo 'Use absolute paths for RUN, NPU_RUN, NPU_SRC and NPU_RUNNER_DIR' >&2
    exit 2
fi
device=${DEVICE_ID:-1}
logs="$RUN/device-logs"
mkdir -p -- "$logs"

ssh_run() {
    local command
    printf -v command '%q ' "$@"
    ssh -- "$NPU_HOST" bash -s <<< "$command"
}
upload() {
    local dest=$1
    shift
    ssh_run mkdir -p -- "$dest"
    rsync -aL --protect-args --checksum --delay-updates -- "$@" "$NPU_HOST:$dest/"
}
upload_package() {
    local package=$1 dest="$NPU_RUN/packages/$2" file sums
    local files=(model.pte ascend.weights.package.ge_aot.ptd)
    for file in "${files[@]}"; do
        if [[ ! -s "$package/$file" ]]; then
            echo "Missing or empty package artifact: $package/$file" >&2
            return 1
        fi
    done
    sums=$(cd -- "$package" && sha256sum -- "${files[@]}")
    upload "$dest" "$package/${files[0]}" "$package/${files[1]}"
    ssh_run bash -ec 'cd -- "$1"; sha256sum --check <<< "$2"' bash "$dest" "$sums"
}
run_on_npu() {
    ssh_run env "RUN=$NPU_RUN" "EXECUTORCH_NPU_ROOT=$npu_src" "CANN_ET_BUILD_DIR=$npu_bin" "RUNNER_DIR=$npu_bin" \
        "CANN_ET_BUILD_JOBS=${CANN_ET_BUILD_JOBS:-3}" "DEVICE_ID=$device" "MODEL_ROOT=${NPU_MODEL_ROOT:-}" \
        "CANN_ENV_SCRIPT=${NPU_CANN_ENV_SCRIPT:-}" "NPU_VENV=${NPU_VENV:-}" \
        TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
        ASCEND_GLOBAL_LOG_LEVEL=3 ASCEND_SLOG_PRINT_TO_STDOUT=0 TOKENIZERS_PARALLELISM=false \
        bash -ec 'if [[ -n $NPU_VENV ]]; then source "$NPU_VENV/bin/activate"; fi; exec "$@"' bash "$@"
}
run_native() {
    run_on_npu bash -ec '
        if [[ -f "$EXECUTORCH_NPU_ROOT/examples/scripts/env.sh" ]]; then
            source "$EXECUTORCH_NPU_ROOT/examples/scripts/env.sh"
        elif [[ -n $CANN_ENV_SCRIPT ]]; then
            source "$CANN_ENV_SCRIPT"
        fi
        exec "$@"' bash "$@"
}
pull_result() {
    local dir="device-results/$1" status=$2 transfer=0
    mkdir -p -- "$RUN/$dir" && rsync -a --protect-args -- "$NPU_HOST:$NPU_RUN/$dir/" "$RUN/$dir/" || transfer=$?
    if (( status )); then return "$status"; fi
    return "$transfer"
}
case "${1:-}" in
    source)
        module=$(cd -- "$scripts/../../.." && pwd)
        ssh_run mkdir -p -- "$npu_src"
        git -C "$module" ls-files -z --cached --others --exclude-standard -- . |
            rsync -ar --protect-args --from0 --files-from=- -- "$module/" "$NPU_HOST:$npu_src/"
        ;;
    build)
        run_on_npu bash "$npu_src/examples/scripts/build_runner.sh" 2>&1 | tee "$logs/build.log"
        ;;
    inputs)
        upload "$NPU_RUN/inputs" "$RUN/inputs/"
        ;;
    package)
        case "${2:-}" in qwen-off|qwen-dflash|gemma-off|gemma-dflash) ;; *) exit 2 ;; esac
        upload_package "${3:-$RUN/packages/$2}" "$2" 2>&1 | tee "$logs/$2-sha256.log"
        ;;
    bench|smoke|draft-smoke|budget-smoke)
        case "${2:-}" in qwen) family=qwen3_5 ;; gemma) family=gemma4 ;; *) exit 2 ;; esac
        npu_inputs="$NPU_RUN/inputs/$family"
        exec 9>"$logs/device-$device.lock"
        flock 9
        if [[ $1 == draft-smoke || $1 == budget-smoke ]]; then
            budget=4
            if [[ $1 == budget-smoke ]]; then budget=1; fi
            run_native "$npu_bin/executorch_npu_dflash_runner" "$NPU_RUN/packages/$2-dflash" \
                "$npu_inputs/zh_short.tokens" 8 "$device" "$2-$1" \
                --provider dflash --draft-tokens "$budget" 2>&1 | tee "$logs/$2-$1.log"
            if [[ $1 == draft-smoke ]]; then exit 0; fi
            python3 - "$logs" "$2" <<'PYTHON'
import json
import re
import sys
from pathlib import Path

logs, name = Path(sys.argv[1]), sys.argv[2]
ids = {}
for mode, budget in (("draft", 4), ("budget", 1)):
    text = (logs / f"{name}-{mode}-smoke.log").read_text()
    ids[budget] = list(map(int, re.findall(r"^ASCEND_SESSION_TOKEN token_id=(\d+)", text, re.M)))
result = {"exact": ids[1] == ids[4] and bool(ids[1]), "token_ids": ids}
(logs / f"{name}-budget-smoke.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
sys.exit(0 if result["exact"] else 1)
PYTHON
        elif [[ $1 == smoke ]]; then
            : "${NPU_MODEL_ROOT:?Set NPU_MODEL_ROOT to the checkpoint directory on the NPU host}"
            status=0
            run_on_npu bash "$npu_src/examples/scripts/dflash_validation/text_smoke.sh" "$2" || status=$?
            pull_result "text-smoke/$2" "$status"
        else
            out="$NPU_RUN/device-results/$2-resident"
            upload "$NPU_RUN/scripts" "$scripts/benchmark.py"
            run_native npu-smi info > "$logs/$2-before.log" || true
            status=0
            run_native bash -ec '
                output=$1; shift
                mkdir -p "$output"
                (while :; do
                    date --iso-8601=seconds
                    cat /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null || true
                    npu-smi info
                    sleep 30
                done) > "$output/device-resources.log" 2>&1 &
                monitor=$!
                trap "kill $monitor 2>/dev/null || true" EXIT
                python3 "$@"
            ' bash "$out" "$NPU_RUN/scripts/benchmark.py" run \
                --inputs "$npu_inputs" --ordinary-package "$NPU_RUN/packages/$2-off" \
                --dflash-package "$NPU_RUN/packages/$2-dflash" --bin-dir "$npu_bin" --output "$out" \
                --device-id "$device" --tokens 64 --draft-tokens 4 --warmups 1 --repeats 3 || status=$?
            run_native npu-smi info > "$logs/$2-after.log" || true
            pull_result "$2-resident" "$status"
        fi
        ;;
    *)
        echo 'Usage: bash device.sh source|build|inputs|package CASE [CPU_DIR]|{draft-smoke,budget-smoke,bench,smoke} MODEL' >&2
        exit 2
        ;;
esac
