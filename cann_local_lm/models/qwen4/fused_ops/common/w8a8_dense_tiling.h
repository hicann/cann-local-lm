// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

struct W8a8DenseTiling {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t cacheInput;
};
static_assert(sizeof(W8a8DenseTiling) == 16U, "Unexpected dense tiling size");

namespace w8a8 {
constexpr uint32_t kTileN = 128U;
constexpr uint32_t kMaxCores = 8U;
constexpr uint32_t kPrefillRows = 64U;
constexpr uint32_t kMaxK = 4096U;
} // namespace w8a8
