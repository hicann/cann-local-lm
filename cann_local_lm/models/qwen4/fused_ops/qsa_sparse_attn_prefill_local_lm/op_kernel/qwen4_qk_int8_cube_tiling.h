// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <stdint.h>

namespace qwen4_qk {
constexpr uint32_t kPlanes = 2;
constexpr uint32_t kQueryTile = 16;
#ifdef QWEN4_WIDE_QUERY_PANEL
constexpr uint32_t kMaxQueries = 128;
constexpr uint32_t kKeyTile = 64;
#else
constexpr uint32_t kMaxQueries = 64;
constexpr uint32_t kKeyTile = 128;
#endif
constexpr uint32_t kMaxQueryRows = 4096;
constexpr uint32_t kWidth = 256;
constexpr uint32_t kMinCapacity = 2048;
constexpr uint32_t kMaxCapacity = 262144;
constexpr uint32_t kCapacityAlign = 2048;
constexpr uint32_t kCapacity = kMaxCapacity;
} // namespace qwen4_qk

struct Qwen4QkInt8CubeTiling {
    uint32_t queryRows;
    uint32_t keyRows;
};
