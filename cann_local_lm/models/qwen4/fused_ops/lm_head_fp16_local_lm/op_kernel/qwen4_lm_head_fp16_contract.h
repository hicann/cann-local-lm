// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

namespace qwen4_lm_head_fp16 {

inline constexpr uint32_t kHidden = 2048;
inline constexpr uint32_t kMaxHidden = 4096;
inline constexpr uint32_t kVocab = 248320;
inline constexpr uint32_t kNTile = 512;
inline constexpr uint32_t kMaxRows = 16;
inline constexpr uint32_t kFractal = 16;

struct Qwen4LmHeadFp16Tiling {
    uint32_t rows;
    uint32_t vocab;
    uint32_t hidden;
    uint32_t greedyArgmax;
    uint32_t prefixEnd;
    uint32_t midStart;
    uint32_t midEnd;
    uint32_t tailStart;
    uint32_t hasVocabRange;
    uint32_t compactIdx;
};
static_assert(sizeof(Qwen4LmHeadFp16Tiling) % 8U == 0U, "Qwen4LmHeadFp16Tiling must be 8-byte aligned");

} // namespace qwen4_lm_head_fp16
