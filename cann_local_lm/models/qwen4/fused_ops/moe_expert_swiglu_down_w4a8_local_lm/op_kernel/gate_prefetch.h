// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once
#include "kernel_operator.h"

namespace gate_dma {
constexpr uint32_t kWeightGroup = 128 * 1024;
constexpr uint32_t kWeightsPerExpert = 8 * kWeightGroup;

__aicore__ inline void PrefetchGroup(AscendC::LocalTensor<int8_t> group, const AscendC::GlobalTensor<int8_t>& weights,
                                     uint64_t offset)
{
    using namespace AscendC;
    // Issue contiguous 128 KiB group as a single 2D DMA (blockCount=4, blockLen=1024 <= 1024) to avoid 4x MTE2
    // descriptor gaps.
    const DataCopyParams kGroupCopy{static_cast<uint16_t>(kWeightGroup / (32 * 1024)), 1024, 0, 0};
    static_assert(kWeightGroup % (32 * 1024) == 0);
    DataCopy(group, weights[offset], kGroupCopy);
}

__aicore__ inline void PrefetchFirst(AscendC::LocalTensor<int8_t> bank, const AscendC::GlobalTensor<int8_t>& weights,
                                     uint32_t expert)
{
    using namespace AscendC;
    const auto base = uint64_t(expert) * kWeightsPerExpert;
    PrefetchGroup(bank, weights, base);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    PrefetchGroup(bank[kWeightGroup], weights, base + kWeightGroup);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
}
} // namespace gate_dma
