#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

#=============================================================================
# scripts/build.sh — thin entry (反向透传到仓库根 build.sh)
#
# 构建逻辑现回归仓库根 build.sh (CI 流水线需根目录的完整 build.sh, 内容不可移走;
# 见根 build.sh)。本文件保留为 thin entry, 供任何引用 `bash scripts/build.sh` 的
# 历史入口/文档透传到根, 不破坏既有引用。
#   等价: bash build.sh "$@"
#=============================================================================
set -euo pipefail
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../build.sh" "$@"
