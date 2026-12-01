#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# 构建 + 运行 Sample（Sampler）C++ 验收。任意 cwd 可跑。
# 用法： bash scripts/cann_lm_engine/build_sample.sh
# 退出码：0=全部测试通过；非零=编译失败或有测试失败。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
SAMPLE_DIR="$REPO_ROOT/cann_local_lm/engine/core/sample"

# CANN 环境（若有则 source；原型不依赖 CANN，仅生产版需要。无则跳过。）
if [ -f /home/developer/Ascend/cann/set_env.sh ]; then
  # shellcheck disable=SC1091
  source /home/developer/Ascend/cann/set_env.sh 2>/dev/null || true
fi

cd "$SAMPLE_DIR"

echo "==> 编译 sampler.cc + test/sampler_ut.cc"
# -Wno-missing-field-initializers：designated initializer 合法地省略字段走默认值，该 warning 无意义。
g++ -std=c++17 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers \
    sampler.cc test/sampler_ut.cc -o test/sampler_ut

echo "==> 运行 test/sampler_ut"
./test/sampler_ut
