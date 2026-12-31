// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_rms_norm.h"

namespace {
using namespace AscendC;
using namespace qwen4_hc;

__aicore__ inline void PrecomputeGainF32(LocalTensor<float> dst, LocalTensor<half> src)
{
    auto* x = reinterpret_cast<__ubuf__ half*>(src.GetPhyAddr());
    auto* y = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto full = V::CreateMask<float>();
        for (uint16_t col = 0; col < kResidual; col += kLanes) {
            V::RegTensor<float> w;
            Load(w, x + col, full);
            V::Adds(w, w, 1.0f, full);
            V::DataCopy(y + col, w, full);
        }
    }
}

template <uint16_t Width>
__aicore__ inline void NormalizeRmsF32Gain(LocalTensor<half> local, LocalTensor<float> gainF32, float epsilon)
{
    auto* x = reinterpret_cast<__ubuf__ half*>(local.GetPhyAddr());
    auto* w = reinterpret_cast<__ubuf__ float*>(gainF32.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto full = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> sq0, sq1, mean, inverse, factor, ones;
        V::Duplicate(sq0, 0.0f, full);
        V::Duplicate(sq1, 0.0f, full);
        for (uint16_t col = 0; col < Width; col += 2 * kLanes) {
            V::RegTensor<float> v0, v1;
            Load(v0, x + col, full);
            Load(v1, x + col + kLanes, full);
            V::MulAddDst(sq0, v0, v0, full);
            V::MulAddDst(sq1, v1, v1, full);
        }
        V::Add(sq0, sq0, sq1, full);
        V::ReduceSum(mean, sq0, full);
        V::Muls(mean, mean, 1.0f / Width, first);
        V::Adds(mean, mean, epsilon, first);
        V::Duplicate(ones, 1.0f, first);
        RefineInverse(inverse, mean, ones, first);
        V::Duplicate(factor, inverse, full);
        for (uint16_t col = 0; col < Width; col += 2 * kLanes) {
            V::RegTensor<float> v0, v1, w0, w1;
            Load(v0, x + col, full);
            Load(v1, x + col + kLanes, full);
            V::DataCopy(w0, w + col);
            V::DataCopy(w1, w + col + kLanes);
            V::Mul(v0, v0, factor, full);
            V::Mul(v1, v1, factor, full);
            V::Mul(v0, v0, w0, full);
            V::Mul(v1, v1, w1, full);
            Store(x + col, v0, full);
            Store(x + col + kLanes, v1, full);
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void mhc_rms_norm_local_lm(GM_ADDR residual, GM_ADDR gain, GM_ADDR lastLiveRow,
                                                            GM_ADDR normalized, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace qwen4_hc;
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4HcTiling);
    GET_TILING_DATA(data, tiling);
    static_cast<void>(workspace);
    if (GetBlockIdx() != 0U) {
        return;
    }

    const uint32_t rows = data.rows;
    uint32_t activeRows = rows;
    if ((data.fp32Mix != 0U) && (lastLiveRow != nullptr)) {
        LocalMemAllocator<Hardware::UB> scalarUb;
        auto liveUb = scalarUb.Alloc<int32_t>(8U);
        GlobalTensor<int32_t> liveRow;
        liveRow.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
        DataCopyExtParams liveParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(liveUb, liveRow, liveParams, padParams);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        const int32_t last = liveUb.GetValue(0);
        if ((last >= 0) && (static_cast<uint32_t>(last) < rows)) {
            activeRows = static_cast<uint32_t>(last) + 1U;
        }
    }
    if (activeRows == 0U) {
        return;
    }
    auto x = HalfTensor(residual, static_cast<uint64_t>(rows) * kResidual);
    auto w = HalfTensor(gain, kResidual);
    auto y = HalfTensor(normalized, static_cast<uint64_t>(rows) * kResidual);

    // UB: weightsF32(32K) + 3*local(48K) = 80 KiB <= 128 KiB
    constexpr uint32_t kSlots = 3;
    LocalMemAllocator<Hardware::UB> ub;
    auto weightsF32 = ub.Alloc<float>(kResidual);
    auto localBuf = ub.Alloc<half>(kSlots * kResidual);

    DataCopy(localBuf[0], w, kResidual);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
    PrecomputeGainF32(weightsF32, localBuf[0]);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);

    bool mte3Busy[kSlots] = {false, false, false};

    DataCopy(localBuf[0], x[0], kResidual);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    for (uint32_t row = 0; row < activeRows; ++row) {
        const uint32_t s = row % kSlots;
        const uint32_t ns = (row + 1U) % kSlots;
        const auto curEvt = static_cast<event_t>(EVENT_ID0 + s);
        const auto nextEvt = static_cast<event_t>(EVENT_ID0 + ns);

        if (row + 1U < activeRows) {
            if (mte3Busy[ns]) {
                WaitFlag<HardEvent::MTE3_MTE2>(nextEvt);
                mte3Busy[ns] = false;
            }
            DataCopy(localBuf[ns * kResidual], x[static_cast<uint64_t>(row + 1U) * kResidual], kResidual);
            SetFlag<HardEvent::MTE2_V>(nextEvt);
        }

        auto localCur = localBuf[s * kResidual];
        WaitFlag<HardEvent::MTE2_V>(curEvt);
        for (uint32_t stream = 0; stream < kStreams; ++stream) {
            NormalizeRmsF32Gain<kHidden>(localCur[stream * kHidden], weightsF32[stream * kHidden], data.epsilon);
        }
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
