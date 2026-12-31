// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

struct alignas(8) VisionLinearTiling {
    uint32_t mMax;
    uint32_t kDim;
    uint32_t nDim;
    uint32_t actMode;   // 0 = none, 1 = gelu_pytorch_tanh, 2 = gelu_exact, 3 = add_src
    uint32_t rowDiv;    // 1 = patch rows, 4 = 2x2 merged rows
    uint32_t bResident; // 1 = full [128, K] panel fits in 2x L1 (K <= 1536), 0 = resident K-split
    uint32_t hasCtrl;   // 1 = optional ctrl tensor provided, 0 = use all mMax rows
    uint32_t reserved;
};

static_assert(sizeof(VisionLinearTiling) == 32U, "VisionLinearTiling must be 8-byte aligned (32 bytes)");
