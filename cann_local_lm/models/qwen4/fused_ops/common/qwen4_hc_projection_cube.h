// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"

namespace qwen4_hc {

inline constexpr uint32_t kFractal = 16;

template <AscendC::HardEvent Event>
__aicore__ inline void ProjectionFence()
{
    AscendC::SetFlag<Event>(EVENT_ID0);
    AscendC::WaitFlag<Event>(EVENT_ID0);
}

__aicore__ inline AscendC::Nd2NzParams ProjectionPack(uint16_t rows, uint16_t columns, uint16_t srcStride,
                                                      uint16_t alignedRows)
{
    AscendC::Nd2NzParams params{};
    params.ndNum = 1;
    params.nValue = rows;
    params.dValue = columns;
    params.srcDValue = srcStride;
    params.dstNzC0Stride = alignedRows;
    params.dstNzNStride = 1;
    return params;
}

} // namespace qwen4_hc
