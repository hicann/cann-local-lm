#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for the specific language governing permissions and limitations under the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License in the root of the software repository for the full text of the License.

set -euo pipefail

: "${ASCEND_HOME_PATH:?Load the CANN environment first}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$here/build"
cd "$here/build"

export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export TORCH_PKG_DIR="${TORCH_PKG_DIR:-$(python3 -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent)')}"
export TORCH_DELEGATE_ROOT="${TORCH_DELEGATE_ROOT:-$(torch-delegate-config --cmake-prefix)}"
export LD_LIBRARY_PATH="$TORCH_DELEGATE_ROOT/lib:$TORCH_PKG_DIR/lib:$TORCH_PKG_DIR.libs:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"

python3 "$here/export_add.py"
cmake -S "$here" -B . -DCMAKE_PREFIX_PATH="$TORCH_DELEGATE_ROOT" -DASCEND_INSTALL_PATH="$ASCEND_HOME_PATH" \
    -DENABLE_ASAN="${ENABLE_ASAN:-ON}"
cmake --build . --parallel 2

ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0:halt_on_error=1}" ./multi_instance_set_device dynamic.epair
