// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

struct Qwen4GdnPostTiling {
    uint32_t rows;
    float epsilon;
    uint32_t gate_columns;
    uint32_t reserved;
};
static_assert(sizeof(Qwen4GdnPostTiling) % 8U == 0U, "Qwen4GdnPostTiling must be 8-byte aligned");

namespace qwen4_gdn {
inline constexpr uint32_t kHeads = 32;
inline constexpr uint32_t kHeadWidth = 128;
inline constexpr uint32_t kChannels = kHeads * kHeadWidth;
inline constexpr uint32_t kMaxRows = 8192;
inline constexpr uint32_t HEADS = kHeads;
inline constexpr uint32_t HEAD_WIDTH = kHeadWidth;
inline constexpr uint32_t CHANNELS = kChannels;
inline constexpr uint32_t MAX_ROWS = kMaxRows;
} // namespace qwen4_gdn
