// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <stdint.h>

namespace qwen4_fold_flags {
constexpr uint32_t kTokenMajor = 1U << 0U;  // 3D query [parent,16,256] -> attention [rows,16,256] (both KV heads)
constexpr uint32_t kCompactMask = 1U << 1U; // DT_UINT16 mask [parent,512] sorted pool IDs (0xFFFF sentinel)
} // namespace qwen4_fold_flags

struct Qwen4FoldK8HalfContext128KTiling {
    uint32_t rows;
    uint32_t parentRows;
    uint32_t queryOffset;
    uint32_t valueOffset;
    uint32_t products;
    uint32_t queryHeadBase;
    uint32_t implicitCausal;
    uint32_t maskWords;
    uint32_t layoutFlags;
    uint32_t capacity;
};

static_assert(sizeof(Qwen4FoldK8HalfContext128KTiling) % 8U == 0U,
              "Qwen4FoldK8HalfContext128KTiling must be 8-byte aligned");
