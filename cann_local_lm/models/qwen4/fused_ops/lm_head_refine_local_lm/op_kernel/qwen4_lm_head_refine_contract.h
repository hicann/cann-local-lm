// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

namespace qwen4_lm_head_refine {

inline constexpr uint32_t kRows = 4U;
inline constexpr uint32_t kHidden = 2048U;
inline constexpr uint32_t kVocab = 248320U;

inline constexpr uint32_t kDraftRows = 1U;
inline constexpr uint32_t kPrefixEnd = 16384U;
inline constexpr uint32_t kMiddleStart = 94208U;
inline constexpr uint32_t kMiddleEnd = 126976U;
inline constexpr uint32_t kTailStart = kVocab - 512U;
inline constexpr uint32_t kCompactTail = kPrefixEnd + kMiddleEnd - kMiddleStart;
inline constexpr uint32_t kDraftVocab = kCompactTail + kVocab - kTailStart;

struct TilingData {
    uint32_t rows;
    uint32_t hidden;
    uint32_t vocab;
    uint32_t reserved;
};
static_assert(sizeof(TilingData) == 16U, "Unexpected LM head refine tiling layout");

} // namespace qwen4_lm_head_refine
