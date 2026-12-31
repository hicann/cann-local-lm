// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "dynamic_quant_local_lm_tiling.h"
#include "qwen4_a8_quant.h"

namespace NsDynamicQuantLocalLM {
using namespace AscendC;

template <uint32_t Width>
__aicore__ inline void Process(GM_ADDR x, GM_ADDR y, GM_ADDR scale)
{
    static_assert(Width % qwen4_hc::kLanes == 0);
    GlobalTensor<half> xGm;
    GlobalTensor<int8_t> yGm;
    GlobalTensor<float> scaleGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), Width);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y), Width);
    scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), 1);

    LocalMemAllocator<Hardware::UB> ub;
    auto xLocal = ub.Alloc<half>(Width);
    auto roundedLocal = ub.Alloc<half>(Width);
    auto yLocal = ub.Alloc<int8_t>(Width);
    auto scaleLocal = ub.Alloc<float>(qwen4_a8::kRowsPerScaleBlock);
    const DataCopyExtParams xCopy{1, Width * static_cast<uint32_t>(sizeof(half)), 0, 0, 0};
    const DataCopyPadExtParams<half> noPadding{false, 0, 0, 0};
    DataCopyPad(xLocal, xGm, xCopy, noPadding);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // The shared routine keeps the scale at zero for a zero row and protects only the divisor.
    qwen4_a8::QuantizeRow<Width>(xLocal, roundedLocal, yLocal, scaleLocal);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    const DataCopyExtParams yCopy{1, Width * static_cast<uint32_t>(sizeof(int8_t)), 0, 0, 0};
    DataCopyPad(yGm, yLocal, yCopy);
    const DataCopyExtParams scaleCopy{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPad(scaleGm, scaleLocal, scaleCopy);
}
} // namespace NsDynamicQuantLocalLM

extern "C" __global__ __aicore__ void dynamic_quant_local_lm(GM_ADDR x, GM_ADDR y, GM_ADDR scale, GM_ADDR workspace,
                                                             GM_ADDR tiling)
{
    using namespace NsDynamicQuantLocalLM;
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(DynamicQuantLocalLMTilingData);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    for (uint32_t r = AscendC::GetBlockIdx(); r < plan.rows; r += AscendC::GetBlockNum()) {
        if (plan.width == HIDDEN_WIDTH) {
            Process<HIDDEN_WIDTH>(x + static_cast<uint64_t>(r) * plan.width * 2ULL,
                                  y + static_cast<uint64_t>(r) * plan.width, scale + static_cast<uint64_t>(r) * 4ULL);
        } else if (plan.width == ATTENTION_WIDTH) {
            Process<ATTENTION_WIDTH>(x + static_cast<uint64_t>(r) * plan.width * 2ULL,
                                     y + static_cast<uint64_t>(r) * plan.width,
                                     scale + static_cast<uint64_t>(r) * 4ULL);
        }
        if (r + AscendC::GetBlockNum() < plan.rows) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
    PipeBarrier<PIPE_MTE3>();
}
