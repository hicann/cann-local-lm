// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_gemv_rows_tiling.h"
#include "qwen4_decode_qkv_conv_m1_l1_burst.h"

// NOLINTNEXTLINE(cpp/function-metrics) AscendC kernel ABI requires flat GM_ADDR arguments
extern "C" __global__ __aicore__ void w4a8_qkv_conv1d_decode_local_lm(GM_ADDR x1, GM_ADDR packed_x2, GM_ADDR bias,
                                                                      GM_ADDR x1_scale, GM_ADDR x2_scale, GM_ADDR state,
                                                                      GM_ADDR filter, GM_ADDR slot, GM_ADDR y,
                                                                      GM_ADDR next_state, GM_ADDR workspace,
                                                                      GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4GemvRowsTiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if (plan.m < 1 || plan.m > 4 || plan.k != 2048 || plan.n != 8192 || plan.groupSize != 128) {
        return;
    }
    static_assert(sizeof(Qwen4GemvRowsTiling) % 8U == 0U, "Qwen4GemvRowsTiling must be 8-byte aligned");
    int32_t selected = -1;
    {
        AscendC::LocalMemAllocator<AscendC::Hardware::UB> scalarUb;
        auto slotUb = scalarUb.Alloc<int32_t>(8U);
        AscendC::GlobalTensor<int32_t> committed;
        committed.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slot), 1U);
        AscendC::DataCopyExtParams wordParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        AscendC::DataCopyPad(slotUb, committed, wordParams, padParams);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
        selected = slotUb.GetValue(0);
    }
    if (selected < 0 || selected >= 4) {
        return;
    }
    if (TILING_KEY_IS(1)) {
        qkv_conv_m1_burst::RunMultiRowQkvConvInterleavedInlineScale(
            x1, packed_x2, bias, x1_scale, state, filter, y, next_state, static_cast<uint32_t>(plan.m),
            static_cast<uint32_t>(selected), static_cast<uint32_t>(plan.hasBias));
        return;
    }
    if (TILING_KEY_IS(0)) {
        qkv_conv_m1_burst::RunMultiRowQkvConvL1Burst(
            x1, packed_x2, bias, x1_scale, x2_scale, state, filter, y, next_state, static_cast<uint32_t>(plan.m),
            static_cast<uint32_t>(selected), static_cast<uint32_t>(plan.hasBias));
    }
}
