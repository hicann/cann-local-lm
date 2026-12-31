#!/system/bin/sh
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
set -eu
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
original=$(cd "${1:?Usage: sh run.sh MODEL_DIR PROMPT_FILE [check|run|compat]}" && pwd -P)
prompt=${2:?Specify an input text file}
case "$prompt" in /*) ;; *) prompt="$PWD/$prompt";; esac
mode=${3:-run}
case "$mode" in check|run|compat) ;; *) exit 2;; esac
test -s "$prompt"
cd "$here"
model="$here/model"
sha256sum -c CHECKSUMS
(cd "$original" && echo 'ff1010e6b6a96cca5c3c3d7fff6d127541e383639d0318df66b59476ea46dcc9  MANIFEST.sha256' | sha256sum -c -)
lock=/data/local/tmp/cann-model-device.lock
mkdir "$lock" || { echo 'Device busy' >&2; exit 1; }
trap 'rmdir "$lock"' EXIT
if [ "$mode" = check ]; then
    (cd "$original" && sha256sum -c MANIFEST.sha256)
    exit 0
fi
test "$original" != "$model"
for f in "$original"/*; do
    case "$f" in *.omc|*/MANIFEST.sha256) continue;; esac
    link="$model/${f##*/}"
    if test -L "$link"; then
        test "$(readlink "$link")" = "$f"
    else
        test ! -e "$link"
        ln -s "$f" "$link"
    fi
done
export LD_LIBRARY_PATH="$here:/system/lib64/ndk:/system/lib64/platformsdk:/system/lib64"
export CANN_LM_VERIFY_BACKEND=mega CANN_LM_WORKER_CPUS=12-19 CANN_LM_MTP3_DRAFT_STEPS=3 CANN_LLM_MTP3_DRAFT_STEPS=3 CANN_LM_MTP3_PLD=0 CANN_LLM_MTP3_PLD=0 CANN_LM_MTP3_STRIDE_DRAFT=0
export CANN_LM_PLE_DIR="$model" CANN_LLM_PLE_DIR="$model" CANN_LLM_DFLASH2=0 CANN_LM_DFLASH2=0 CANN_LLM_MTP3=1 CANN_LM_MTP3=1 CANN_LM_DRAFT_S3=1 CANN_LLM_RESERVE_GIB=1.50 CANN_LM_MTP3_LOGIT_EPS=0 CANN_LM_DEFER_MTP_PREFILL=0 CANN_LM_KV35=dynamic
unset CANN_LM_MEGA_FORCE_LIVE1 CANN_LM_MEGA_END_LAYER CANN_LM_MEGA_NO_PLE CANN_LM_MEGA_NO_LM
unset CANN_LM_MTP3_VERIFY_OMC CANN_LLM_MTP3_VERIFY_OMC
steps=256
if [ "$mode" = compat ]; then
    export CANN_LM_VERIFY_BACKEND=graph CANN_LM_DRAFT_S3=0
    steps=32
fi
awk '/^MemAvailable:/{a=$2} /^MemFree:/{f=$2} /^DmaHeapTotalCache:/{c=$2}
    END {exit !(a>22600000 && f>2359296 && f+c>21600000)}' /proc/meminfo ||
    { echo 'Insufficient memory headroom' >&2; exit 1; }
log=$(mktemp "$here/result.XXXXXX")
echo "Result file: $log"
"$here/bench_capi" --shared 1 --reserve-gib 1.50 --model-dir "$model" --prompt-file "$prompt" \
    --decode-steps "$steps" >"$log" 2>&1 || { tail -15 "$log"; exit 1; }
grep -E 'ExecutorCreate_status=|generated_tokens=|PREFILL_WALL_MS=' "$log"
grep -q '^GENERATED_TOKEN_IDS:' "$log"
ids=$(grep '^GENERATED_TOKEN_IDS:' "$log" | sha256sum | cut -d' ' -f1)
echo "ID line SHA256 $ids"
if [ "$mode" = run ] && [ "$(sha256sum "$prompt" | cut -d' ' -f1)" = 3c781d2ad7bdcf2a20182ab1f6737fd65507c1202843c10ff39df43abfe1ef1c ]; then
    test "$ids" = c5a88052fbb8be453d8beda094a0ec25c4185a8f629ecebdc9a45b3cb16513b5
    echo MATCH_8192_256
fi
