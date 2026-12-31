#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$here/../.." && pwd -P)
python=${PYTHON_BIN:-python3}
sdk=${OHOS_SDK_NATIVE:?Set OHOS_SDK_NATIVE to the native SDK directory}
deps=${CANN_3RD_LIB_PATH:?Set CANN_3RD_LIB_PATH to the directory containing json/include}
model=$(cd "${1:?Usage: build.sh MODEL_DIR NEW_OUTPUT_DIR}" && pwd -P)
out=${2:?Specify a new output directory}
test -x "$sdk/llvm/bin/clang++"
(cd "$deps/json" && echo '88d7eb42b19599cab48856576dd4ea52538df72ad7c57200c50de98bda246458  include/nlohmann/json.hpp' | shasum -a 256 -c -)
case "$out" in -*) exit 2;; esac
mkdir "$out"
out=$(cd "$out" && pwd -P)
export OHOS_SDK_NATIVE="$(cd "$sdk" && pwd -P)" CANN_3RD_LIB_PATH="$(cd "$deps" && pwd -P)"
sdk=$OHOS_SDK_NATIVE
export MIRROR_THIRD_PARTY=ON CANN_LM_ARM_DECODE_OPTIMIZATIONS=ON
export WORK_DIR="$out" RUNTIME_BUILD_DIR="$out/build_ohos"
prefix=.
# __FILE__ is embedded in the library. For byte-for-byte comparison, recover
# the build prefix from the known reference without using it as a filesystem path.
if [[ -n "${REFERENCE_ENGINE:-}" ]]; then
    prefix=$("$python" - "$REFERENCE_ENGINE" <<'PY'
import hashlib
import pathlib
import sys
data = pathlib.Path(sys.argv[1]).read_bytes()
if hashlib.sha256(data).hexdigest() != "4d054aaa4a91f465e3d747fed76ed5ec088e7c319874815e8d86b3af98c2eccf":
    raise SystemExit("Unexpected reference engine")
marker = b"/cann_local_lm/engine/backend/file_util/file_util_impl.cpp"
end = data.index(marker)
print(data[data.rindex(b"\0", 0, end) + 1:end].decode())
PY
)
fi
export CXXFLAGS="-fmacro-prefix-map=$root=$prefix"
cd "$root"
bundle="$out/bundle"
mkdir "$bundle"
(cd "$model"
 echo 'ff1010e6b6a96cca5c3c3d7fff6d127541e383639d0318df66b59476ea46dcc9  MANIFEST.sha256' | shasum -a 256 -c -
 grep -E ' (.*\.omc|segment_map\.json)$' MANIFEST.sha256 | shasum -a 256 -c -)
"$python" cann_local_lm/models/qwen4/weight_inputs.py "$model" "$bundle/model"
(cd "$bundle/model" && shasum -a 256 -c "$here/graphs.sha256")
QWEN4_X90_OMC="$model" "$python" -m pytest -q tests/qwen4
bash scripts/repro_qwen4_x90_256k.sh --stage runtime
cp "$RUNTIME_BUILD_DIR"/lib{cann_lm_engine,c++_shared}.so "$bundle/"
if [[ -n "${REFERENCE_ENGINE:-}" ]]; then
    echo "4d054aaa4a91f465e3d747fed76ed5ec088e7c319874815e8d86b3af98c2eccf  $bundle/libcann_lm_engine.so" | shasum -a 256 -c -
fi
"$sdk/llvm/bin/clang++" --target=aarch64-linux-ohos --sysroot="$sdk/sysroot" -std=c++17 -O3 \
    -isystem "$sdk/llvm/include/libcxx-ohos/include/c++/v1" -L"$sdk/llvm/lib/aarch64-linux-ohos" \
    -Icann_local_lm/engine "$here/bench_capi.cpp" -L"$bundle" -lcann_lm_engine -lhilog_ndk.z -o "$bundle/bench_capi"
"$sdk/llvm/bin/clang" --target=aarch64-linux-ohos --sysroot="$sdk/sysroot" -O2 -Icann_local_lm/engine \
    "$here/vision_check.c" -L"$bundle" -lcann_lm_engine -lhilog_ndk.z -o "$bundle/vision_check"
cp "$here/run.sh" "$bundle/"
(cd "$bundle" && shasum -a 256 libcann_lm_engine.so libc++_shared.so bench_capi vision_check run.sh model/*.omc model/*.tail > CHECKSUMS && shasum -a 256 -c CHECKSUMS)
echo "Ready: $bundle"
