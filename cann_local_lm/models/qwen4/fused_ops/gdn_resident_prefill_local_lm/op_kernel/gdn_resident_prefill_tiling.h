// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

namespace gdn_resident_prefill {
constexpr uint32_t kQkHeads = 16U;
constexpr uint32_t kVHeads = 32U;
constexpr uint32_t kHeadDim = 128U;
constexpr uint32_t kChunkRows = 64U;
constexpr uint32_t kMinRows = 128U;
constexpr uint32_t kMaxRows = 8192U;
constexpr float kDefaultScale = 0.08838834764831843f; // 1 / sqrt(128)
constexpr float kInvRootDim = 0.08838834764831843f;   // 1 / sqrt(128)
constexpr float kInvDim = 0.0078125f;                 // 1 / 128
} // namespace gdn_resident_prefill

struct GdnResidentPrefillTiling {
    uint32_t rows;
    uint32_t stateSlots;
    uint32_t qkRmsNormalized;
    float scaleValue;
};

static_assert(sizeof(GdnResidentPrefillTiling) == 16U, "Tiling struct must be 8-byte aligned");
