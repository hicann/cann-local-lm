// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstdint>

namespace qwen4_ple {
constexpr uint32_t kStreamWidth = 2048;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kChannels = kStreams * kStreamWidth;
constexpr uint32_t kTaps = 4;
constexpr uint32_t kDilation = 3;
constexpr uint32_t kHistory = (kTaps - 1) * kDilation;
constexpr uint32_t kMaxRows = 8192;
} // namespace qwen4_ple

struct Qwen4PleTiling {
    uint32_t rows;
    uint32_t reserved;
};
