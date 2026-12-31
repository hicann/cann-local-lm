// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

namespace qwen4_moe_router_shared_decode {

inline constexpr uint32_t kHidden = 2048U;
inline constexpr uint32_t kInter = 512U;
inline constexpr uint32_t kExperts = 256U;
inline constexpr uint32_t kTopK = 8U;
inline constexpr uint32_t kSharedCols = 16U;
inline constexpr uint32_t kMaxRows = 4U;
inline constexpr uint32_t kFractal = 16U;

} // namespace qwen4_moe_router_shared_decode

struct MoeRouterDispatchSharedDecodeTiling {
    uint32_t rows;
    uint32_t applySharedSigmoid;
};
static_assert(sizeof(MoeRouterDispatchSharedDecodeTiling) == 8U, "MoeRouterDispatchSharedDecodeTiling must be 8 bytes");
static_assert(sizeof(MoeRouterDispatchSharedDecodeTiling) % 8U == 0U,
              "MoeRouterDispatchSharedDecodeTiling must be 8-byte aligned");
