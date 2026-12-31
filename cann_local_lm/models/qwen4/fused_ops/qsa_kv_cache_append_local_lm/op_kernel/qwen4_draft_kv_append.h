// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

namespace qwen4_draft_kv {
constexpr uint32_t kHeads = 2;
constexpr uint32_t kMinCapacity = 2048;
constexpr uint32_t kMaxCapacity = 262144;
constexpr uint32_t kCapacityAlign = 2048;
constexpr uint32_t kWidth = 256;
constexpr uint32_t kTile = 128;
constexpr uint32_t kScaleBlock = 8;

struct AppendTiling {
    uint32_t rows;
    uint32_t cores;
    uint32_t hasLastLive;
    uint32_t capacity;
};
static_assert(sizeof(AppendTiling) % 8U == 0U, "AppendTiling must be 8-byte aligned");
} // namespace qwen4_draft_kv
