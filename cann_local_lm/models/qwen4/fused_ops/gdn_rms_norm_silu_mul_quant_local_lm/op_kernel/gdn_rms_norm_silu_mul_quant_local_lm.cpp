// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_gdn_batch_quant.h"

using namespace gdn_quant;

// NOLINTNEXTLINE(cpp/function-metrics)
extern "C" __global__ __aicore__ void gdn_rms_norm_silu_mul_quant_local_lm(GM_ADDR recurrent, GM_ADDR z, GM_ADDR gamma,
                                                                           GM_ADDR lastLiveRow, GM_ADDR a8,
                                                                           GM_ADDR scale, GM_ADDR workspace,
                                                                           GM_ADDR tiling)
{
    InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4GdnPostTiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if (GetBlockIdx() != 0) {
        return;
    }
    uint32_t activeRows = plan.rows;
    if ((plan.reserved != 0U) && (lastLiveRow != nullptr)) {
        LocalMemAllocator<Hardware::UB> scalarUb;
        auto liveUb = scalarUb.Alloc<int32_t>(8U);
        GlobalTensor<int32_t> liveRow;
        liveRow.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
        DataCopyExtParams liveParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(liveUb, liveRow, liveParams, padParams);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        const int32_t last = liveUb.GetValue(0);
        if ((last >= 0) && (static_cast<uint32_t>(last) < plan.rows)) {
            activeRows = static_cast<uint32_t>(last) + 1U;
        }
    }
    if (activeRows == 0U) {
        return;
    }

    const auto state = HalfTensor(recurrent, static_cast<uint64_t>(plan.rows) * kChannels);
    const auto gate = HalfTensor(z, static_cast<uint64_t>(plan.rows) * kChannels);
    const auto gain = HalfTensor(gamma, kHeadWidth);
    GlobalTensor<int8_t> codes;
    GlobalTensor<float> steps;
    codes.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(a8), static_cast<uint64_t>(plan.rows) * kChannels);
    steps.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scale), plan.rows);

    LocalMemAllocator<Hardware::UB> ub;
    LocalTensor<half> local[2] = {ub.Alloc<half>(ROW_BATCH * kChannels), ub.Alloc<half>(ROW_BATCH * kChannels)};
    LocalTensor<half> localGate[2] = {ub.Alloc<half>(ROW_BATCH * kChannels), ub.Alloc<half>(ROW_BATCH * kChannels)};
    LocalTensor<int8_t> localCodes[2] = {ub.Alloc<int8_t>(ROW_BATCH * kChannels),
                                         ub.Alloc<int8_t>(ROW_BATCH * kChannels)};
    auto localGain = ub.Alloc<half>(kHeadWidth);
    LocalTensor<float> localSteps[2] = {ub.Alloc<float>(SCALE_BATCH), ub.Alloc<float>(SCALE_BATCH)};
    auto scratchBuf = ub.Alloc<float>(96U);

    DataCopy(localGain, gain, kHeadWidth);
    Fence<HardEvent::MTE2_V>();

    auto* gainPtr = reinterpret_cast<__ubuf__ half*>(localGain.GetPhyAddr());
    auto* scratchPtr = reinterpret_cast<__ubuf__ float*>(scratchBuf.GetPhyAddr());

    if (plan.rows >= SCALE_BATCH && (plan.rows % SCALE_BATCH == 0U)) {
        const uint32_t totalBatches = (activeRows + ROW_BATCH - 1U) / ROW_BATCH;
        const uint32_t totalScaleBlocks = (activeRows + SCALE_BATCH - 1U) / SCALE_BATCH;
        const uint32_t b0Rows = (activeRows < ROW_BATCH) ? activeRows : ROW_BATCH;
        DataCopy(local[0], state[0], b0Rows * kChannels);
        DataCopy(localGate[0], gate[0], b0Rows * kChannels);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t b = 0U; b < totalBatches; ++b) {
            const uint32_t s = b & 1U;
            const uint32_t ns = 1U - s;
            const event_t sEvt = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
            const event_t nsEvt = (ns == 0U) ? EVENT_ID0 : EVENT_ID1;
            const uint32_t rowBase = b * ROW_BATCH;
            const uint32_t batchRows = ((rowBase + ROW_BATCH) <= activeRows) ? ROW_BATCH : (activeRows - rowBase);

            if (b + 1U < totalBatches) {
                if (b >= 1U) {
                    WaitFlag<HardEvent::V_MTE2>(nsEvt);
                }
                const uint32_t nRow = (b + 1U) * ROW_BATCH;
                const uint32_t nRows = ((nRow + ROW_BATCH) <= activeRows) ? ROW_BATCH : (activeRows - nRow);
                DataCopy(local[ns], state[static_cast<uint64_t>(nRow) * kChannels], nRows * kChannels);
                DataCopy(localGate[ns], gate[static_cast<uint64_t>(nRow) * kChannels], nRows * kChannels);
                SetFlag<HardEvent::MTE2_V>(nsEvt);
            }

            WaitFlag<HardEvent::MTE2_V>(sEvt);
            if (b >= 2U) {
                WaitFlag<HardEvent::MTE3_V>(sEvt);
            }

            const uint32_t scaleBase = rowBase % SCALE_BATCH;
            const uint32_t scaleBlock = rowBase / SCALE_BATCH;
            const uint32_t scaleSlot = scaleBlock & 1U;
            const event_t scaleEvt = (scaleSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
            if (scaleBase == 0U && scaleBlock >= 2U) {
                WaitFlag<HardEvent::MTE3_V>(scaleEvt);
            }

            auto* xPtr = reinterpret_cast<__ubuf__ half*>(local[s].GetPhyAddr());
            auto* gPtr = reinterpret_cast<__ubuf__ half*>(localGate[s].GetPhyAddr());
            auto* cPtr = reinterpret_cast<__ubuf__ int8_t*>(localCodes[s].GetPhyAddr());
            auto* stepPtr = reinterpret_cast<__ubuf__ float*>(localSteps[scaleSlot][scaleBase].GetPhyAddr());

            if (batchRows == ROW_BATCH) {
                VF_CALL<ProcessGdnBatchVF<ROW_BATCH>>(xPtr, gPtr, gainPtr, cPtr, stepPtr, scratchPtr, plan.epsilon);
            } else {
                VF_CALL<ProcessGdnBatchVF<1U>>(xPtr, gPtr, gainPtr, cPtr, stepPtr, scratchPtr, plan.epsilon);
            }

            if (b + 2U < totalBatches) {
                SetFlag<HardEvent::V_MTE2>(sEvt);
            }
            SetFlag<HardEvent::V_MTE3>(sEvt);
            WaitFlag<HardEvent::V_MTE3>(sEvt);

            DataCopy(codes[static_cast<uint64_t>(rowBase) * kChannels], localCodes[s], batchRows * kChannels);
            const uint32_t nextRowEnd = rowBase + batchRows;
            if (nextRowEnd % SCALE_BATCH == 0U) {
                const uint32_t flushStart = nextRowEnd - SCALE_BATCH;
                DataCopy(steps[flushStart], localSteps[scaleSlot], SCALE_BATCH);
                if (scaleBlock + 2U < totalScaleBlocks) {
                    SetFlag<HardEvent::MTE3_V>(scaleEvt);
                }
            } else if (b + 1U == totalBatches) {
                const uint32_t remScales = nextRowEnd % SCALE_BATCH;
                const uint32_t flushStart = nextRowEnd - remScales;
                DataCopyPad(steps[flushStart], localSteps[scaleSlot],
                            {1U, static_cast<uint32_t>(remScales * sizeof(float)), 0U, 0U, 0U});
            }

            if (b + 2U < totalBatches) {
                SetFlag<HardEvent::MTE3_V>(sEvt);
            }
        }
        PipeBarrier<PIPE_MTE3>();
        return;
    }

    for (uint32_t row = 0U; row < activeRows; ++row) {
        DataCopy(local[0], state[static_cast<uint64_t>(row) * kChannels], kChannels);
        DataCopy(localGate[0], gate[static_cast<uint64_t>(row) * kChannels], kChannels);
        Fence<HardEvent::MTE2_V>();
        VF_CALL<ProcessGdnBatchVF<1U>>(reinterpret_cast<__ubuf__ half*>(local[0].GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ half*>(localGate[0].GetPhyAddr()), gainPtr,
                                       reinterpret_cast<__ubuf__ int8_t*>(localCodes[0].GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ float*>(localSteps[0].GetPhyAddr()), scratchPtr,
                                       plan.epsilon);
        Fence<HardEvent::V_MTE3>();
        DataCopy(codes[static_cast<uint64_t>(row) * kChannels], localCodes[0], kChannels);
        DataCopyPad(steps[row], localSteps[0], {1U, static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U});
        Fence<HardEvent::MTE3_MTE2>();
    }
}
