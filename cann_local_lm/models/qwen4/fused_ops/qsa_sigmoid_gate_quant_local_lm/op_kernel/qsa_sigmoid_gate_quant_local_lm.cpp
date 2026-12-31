// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qsa_gate_rows.h"

using namespace AscendC;
using namespace qsa_gate;

extern "C" __global__ __aicore__ void qsa_sigmoid_gate_quant_local_lm(GM_ADDR attention, GM_ADDR gate,
                                                                      GM_ADDR lastLiveRow, GM_ADDR a8, GM_ADDR scale,
                                                                      GM_ADDR workspace, GM_ADDR tiling)
{
    InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4QsaGateTiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);

    const uint32_t totalRows = plan.elements / kWidth;
    const uint32_t coreNum = GetBlockNum();
    const uint32_t coreIdx = GetBlockIdx();
    if (totalRows == 0U || coreNum == 0U || coreIdx >= coreNum || attention == nullptr || gate == nullptr ||
        a8 == nullptr || scale == nullptr) {
        return;
    }

    const uint64_t totalElems = static_cast<uint64_t>(totalRows) * kWidth;
    GlobalTensor<half> x;
    GlobalTensor<half> g;
    GlobalTensor<int8_t> codes;
    GlobalTensor<float> scales;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(attention), totalElems);
    g.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate), totalElems);
    codes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a8), totalElems);
    scales.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), static_cast<uint64_t>(totalRows));

    static_assert(sizeof(Qwen4QsaGateTiling) % 8U == 0U, "Qwen4QsaGateTiling must be 8-byte aligned");
    uint32_t liveRows = totalRows;
    if ((totalRows >= kScaleRows) && ((totalRows % kScaleRows) == 0U) && (plan.reserved != 0U) &&
        (lastLiveRow != nullptr)) {
        LocalMemAllocator<Hardware::UB> scalarUb;
        auto liveUb = scalarUb.Alloc<int32_t>(8U);
        GlobalTensor<int32_t> liveRowGm;
        liveRowGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
        DataCopyExtParams liveParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(liveUb, liveRowGm, liveParams, padParams);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const int32_t lastIdx = liveUb.GetValue(0);
        if (lastIdx < 0) {
            liveRows = 0U;
        } else if (static_cast<uint32_t>(lastIdx) < totalRows) {
            liveRows = static_cast<uint32_t>(lastIdx) + 1U;
        }
    }

    LocalMemAllocator<Hardware::UB> ub;
    auto a = ub.Alloc<half>(2U * kTile);
    auto b = ub.Alloc<half>(2U * kTile);
    auto out = ub.Alloc<int8_t>(2U * kTile);
    auto steps = ub.Alloc<float>(2U * kScaleRows);

    if (totalRows >= kScaleRows && (totalRows % kScaleRows) == 0U) {
        const uint32_t activeChunks = (liveRows + kScaleRows - 1U) / kScaleRows;
        if (activeChunks == 0U) {
            return;
        }
        const uint32_t baseChunks = activeChunks / coreNum;
        const uint32_t extraChunks = activeChunks % coreNum;
        const uint32_t myChunks = baseChunks + (coreIdx < extraChunks ? 1U : 0U);
        if (myChunks == 0U) {
            return;
        }
        const uint32_t chunkStart = coreIdx * baseChunks + (coreIdx < extraChunks ? coreIdx : extraChunks);
        const uint32_t start = chunkStart * kScaleRows;
        const uint32_t rowsPerCore = myChunks * kScaleRows;
        auto fetch = [&](uint32_t row, uint32_t slot, event_t ev) __aicore__ {
            const uint64_t gmOff = static_cast<uint64_t>(start + row) * kWidth;
            DataCopy(a[slot], x[gmOff], kTile);
            DataCopy(b[slot], g[gmOff], kTile);
            SetFlag<HardEvent::MTE2_V>(ev);
        };
        fetch(0U, 0U, EVENT_ID0);
        for (uint32_t row = 0U; row < rowsPerCore; row += kRows) {
            const uint32_t slot = (row / kRows) & 1U;
            const auto ev = slot ? EVENT_ID1 : EVENT_ID0;
            if (row + kRows < rowsPerCore) {
                const auto next = slot ? EVENT_ID0 : EVENT_ID1;
                if (row > 0U) {
                    WaitFlag<HardEvent::MTE3_MTE2>(next);
                }
                fetch(row + kRows, (1U - slot) * kTile, next);
            }
            WaitFlag<HardEvent::MTE2_V>(ev);
            const uint32_t offset = slot * kTile;
            const uint32_t index = row % (2U * kScaleRows);
            VF_CALL<GateRows<kRows>>(reinterpret_cast<__ubuf__ half*>(a[offset].GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ half*>(b[offset].GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ float*>(steps[index].GetPhyAddr()));
            PipeBarrier<PIPE_V>();
            Cast(out[offset], b[offset], RoundMode::CAST_RINT, kTile);
            SetFlag<HardEvent::V_MTE3>(ev);
            WaitFlag<HardEvent::V_MTE3>(ev);
            DataCopy(codes[static_cast<uint64_t>(start + row) * kWidth], out[offset], kTile);
            if ((row + kRows) % kScaleRows == 0U) {
                DataCopy(scales[static_cast<uint64_t>(start + row + kRows - kScaleRows)],
                         steps[index + kRows - kScaleRows], kScaleRows);
            }
            if (row + 2U * kRows < rowsPerCore) {
                SetFlag<HardEvent::MTE3_MTE2>(ev);
            }
        }
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        return;
    }

    if (coreIdx != 0U) {
        return;
    }
    for (uint32_t row = 0U; row < totalRows; ++row) {
        const uint64_t gmOff = static_cast<uint64_t>(row) * kWidth;
        DataCopy(a, x[gmOff], kWidth);
        DataCopy(b, g[gmOff], kWidth);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        VF_CALL<GateRows<1U>>(reinterpret_cast<__ubuf__ half*>(a.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ half*>(b.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ float*>(steps.GetPhyAddr()));
        PipeBarrier<PIPE_V>();
        Cast(out, b, RoundMode::CAST_RINT, kWidth);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(codes[gmOff], out, kWidth);
        DataCopyPad(scales[row], steps, {1U, static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
}
