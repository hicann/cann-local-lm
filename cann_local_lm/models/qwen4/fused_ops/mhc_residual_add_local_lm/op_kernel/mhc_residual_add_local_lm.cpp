// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_hc_residual.h"

extern "C" __global__ __aicore__ void mhc_residual_add_local_lm(GM_ADDR residual, GM_ADDR layerOutput, GM_ADDR gates,
                                                                GM_ADDR updated, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    using namespace qwen4_hc;
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4HcTiling);
    GET_TILING_DATA(data, tiling);
    (void)workspace;

    const uint32_t rows = data.rows;
    auto x = HalfTensor(residual, static_cast<uint64_t>(rows) * kResidual);
    auto layer = HalfTensor(layerOutput, static_cast<uint64_t>(rows) * kHidden);
    auto gate = HalfTensor(gates, static_cast<uint64_t>(rows) * kGateStride);
    auto y = HalfTensor(updated, static_cast<uint64_t>(rows) * kResidual);

    // 3-slot ring UB: 3*(16K + 4K) + 1K = 61 KiB <= 128 KiB
    constexpr uint32_t kSlots = 3;
    LocalMemAllocator<Hardware::UB> ub;
    auto localBuf = ub.Alloc<half>(kSlots * kResidual);
    auto layerBuf = ub.Alloc<half>(kSlots * kHidden);
    auto gateBuf = ub.Alloc<half>(kSlots * kLanes);
    auto fgateBuf = ub.Alloc<float>(kSlots * kLanes);

    bool mte3Busy[kSlots] = {false, false, false};

    // Prime row 0
    DataCopy(localBuf[0], x[0], kResidual);
    DataCopy(layerBuf[0], layer[0], kHidden);
    DataCopy(gateBuf[0], gate[0], kGateStride);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t s = row % kSlots;
        const uint32_t ns = (row + 1U) % kSlots;
        const auto curEvt = static_cast<event_t>(EVENT_ID0 + s);
        const auto nextEvt = static_cast<event_t>(EVENT_ID0 + ns);

        if (row + 1U < rows) {
            if (mte3Busy[ns]) {
                WaitFlag<HardEvent::MTE3_MTE2>(nextEvt);
                mte3Busy[ns] = false;
            }
            const uint32_t nr = row + 1U;
            DataCopy(localBuf[ns * kResidual], x[static_cast<uint64_t>(nr) * kResidual], kResidual);
            DataCopy(layerBuf[ns * kHidden], layer[static_cast<uint64_t>(nr) * kHidden], kHidden);
            DataCopy(gateBuf[ns * kLanes], gate[static_cast<uint64_t>(nr) * kGateStride], kGateStride);
            SetFlag<HardEvent::MTE2_V>(nextEvt);
        }

        auto localCur = localBuf[s * kResidual];
        auto layerCur = layerBuf[s * kHidden];
        auto gateCur = gateBuf[s * kLanes];
        auto fgateCur = fgateBuf[s * kLanes];

        WaitFlag<HardEvent::MTE2_V>(curEvt);
        Cast(fgateCur, gateCur, RoundMode::CAST_NONE, kGateStride);
        PipeBarrier<PIPE_V>();
        AddResidual<kStreams>(localCur, layerCur, fgateCur);
        SetFlag<HardEvent::V_MTE3>(curEvt);
        WaitFlag<HardEvent::V_MTE3>(curEvt);
        DataCopy(y[static_cast<uint64_t>(row) * kResidual], localCur, kResidual);
        SetFlag<HardEvent::MTE3_MTE2>(curEvt);
        mte3Busy[s] = true;
    }

    for (uint32_t i = 0; i < kSlots; ++i) {
        if (mte3Busy[i])
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(EVENT_ID0 + i));
    }
    PipeBarrier<PIPE_MTE3>();
}
