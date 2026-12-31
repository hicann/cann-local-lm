// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

struct VisionLinearW8a8Tiling {
    uint32_t mMax;
    uint32_t kDim;
    uint32_t nDim;
    uint32_t actMode;  // 0=none, 1=gelu_tanh, 2=gelu_exact, 3=add_src
    uint32_t rowDiv;   // 1 or 4 (zero-copy 2x2 spatial merge)
    uint32_t hasCtrl;  // 0 or 1
    uint32_t groupK;   // 0 or >= kDim: Full-K per-row A8 (1x FIXP/VEC); 128: per-K128 group A8
    uint32_t reserved; // 8-byte alignment padding
};

static_assert(sizeof(VisionLinearW8a8Tiling) == 32U, "VisionLinearW8a8Tiling must be 32 bytes");
static_assert((sizeof(VisionLinearW8a8Tiling) % 8U) == 0U, "VisionLinearW8a8Tiling must be 8-byte aligned");
