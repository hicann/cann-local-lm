// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"

namespace qwen4_expert_ranges {

struct Range {
    uint32_t expert;
    uint32_t begin;
    uint32_t end;
};

// The small-M route producer writes the compact list into the high words of its
// internal count buffer. These operators share that contract exclusively.
__aicore__ inline uint32_t Pack(uint32_t expert, uint32_t begin, uint32_t rows)
{
    return expert | (begin << 8) | (rows << 16);
}

__aicore__ inline Range Read(AscendC::LocalTensor<int64_t> counts, uint32_t index)
{
    const uint32_t item = counts.ReinterpretCast<uint32_t>().GetValue(2 * index + 1);
    const uint32_t begin = (item >> 8) & 0xff;
    return {item & 0xff, begin, begin + (item >> 16)};
}

} // namespace qwen4_expert_ranges
