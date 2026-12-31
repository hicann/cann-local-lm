// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "qwen4_hc_contract.h"

namespace {
using namespace AscendC;
using namespace qwen4_hc;

__aicore__ inline void ComputeSigmoid(LocalTensor<float>& dst, const LocalTensor<float>& src, uint32_t count)
{
    Muls(dst, src, -1.0f, count);
    PipeBarrier<PIPE_V>();
    Exp(dst, dst, count);
    PipeBarrier<PIPE_V>();
    Adds(dst, dst, 1.0f, count);
    PipeBarrier<PIPE_V>();
    Reciprocal(dst, dst, count);
    PipeBarrier<PIPE_V>();
}
} // namespace

extern "C" __global__ __aicore__ void mhc_stream_mix_local_lm(GM_ADDR normalized, GM_ADDR mixLogits,
                                                              GM_ADDR injectLogits, GM_ADDR mixed, GM_ADDR gates,
                                                              GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    REGISTER_TILING_DEFAULT(Qwen4HcProjectionTiling);
    GET_TILING_DATA(data, tiling);

    GlobalTensor<half> xGm;
    GlobalTensor<half> logitsGm;
    GlobalTensor<half> injectGm;
    GlobalTensor<half> yGm;
    GlobalTensor<half> gateGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(normalized), static_cast<uint64_t>(data.rows) * kResidual);
    logitsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(mixLogits), static_cast<uint64_t>(data.rows) * kResidual);
    injectGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(injectLogits),
                             static_cast<uint64_t>(data.rows) * data.stride);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(mixed), static_cast<uint64_t>(data.rows) * kHidden);
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gates), static_cast<uint64_t>(data.rows) * kGateStride);

    const uint32_t injectOffset = data.stride - kGateStride;

    TPipe pipe;
    TBuf<TPosition::VECCALC> xHalfBuf;
    TBuf<TPosition::VECCALC> logitsHalfBuf;
    TBuf<TPosition::VECCALC> gatesHalfBuf;
    TBuf<TPosition::VECCALC> yHalfBuf;
    TBuf<TPosition::VECCALC> xF32Buf;
    TBuf<TPosition::VECCALC> logitsF32Buf;
    TBuf<TPosition::VECCALC> accF32Buf;
    TBuf<TPosition::VECCALC> tmpF32Buf;
    TBuf<TPosition::VECCALC> gatesF32Buf;
    pipe.InitBuffer(xHalfBuf, kResidual * sizeof(half));
    pipe.InitBuffer(logitsHalfBuf, kResidual * sizeof(half));
    pipe.InitBuffer(gatesHalfBuf, kGateStride * sizeof(half));
    pipe.InitBuffer(yHalfBuf, kHidden * sizeof(half));
    pipe.InitBuffer(xF32Buf, kHidden * sizeof(float));
    pipe.InitBuffer(logitsF32Buf, kHidden * sizeof(float));
    pipe.InitBuffer(accF32Buf, kHidden * sizeof(float));
    pipe.InitBuffer(tmpF32Buf, kHidden * sizeof(float));
    pipe.InitBuffer(gatesF32Buf, kGateStride * sizeof(float));

    LocalTensor<half> localX = xHalfBuf.Get<half>();
    LocalTensor<half> localLogits = logitsHalfBuf.Get<half>();
    LocalTensor<half> localGates = gatesHalfBuf.Get<half>();
    LocalTensor<half> localY = yHalfBuf.Get<half>();
    LocalTensor<float> xF32 = xF32Buf.Get<float>();
    LocalTensor<float> logitsF32 = logitsF32Buf.Get<float>();
    LocalTensor<float> accF32 = accF32Buf.Get<float>();
    LocalTensor<float> tmpF32 = tmpF32Buf.Get<float>();
    LocalTensor<float> gatesF32 = gatesF32Buf.Get<float>();

    const uint32_t rowBegin = (data.rows == 1U) ? 0U : GetBlockIdx();
    const uint32_t rowStep = (data.rows == 1U) ? 1U : GetBlockNum();
    for (uint32_t row = rowBegin; row < data.rows; row += rowStep) {
        DataCopy(localX, xGm[static_cast<uint64_t>(row) * kResidual], kResidual);
        DataCopy(localLogits, logitsGm[static_cast<uint64_t>(row) * kResidual], kResidual);
        DataCopy(localGates, injectGm[static_cast<uint64_t>(row) * data.stride + injectOffset], kGateStride);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        // 1. Gates: 2 * sigmoid(inject / 4)
        Cast(gatesF32, localGates, RoundMode::CAST_NONE, kGateStride);
        PipeBarrier<PIPE_V>();
        Muls(gatesF32, gatesF32, 0.25f, kGateStride);
        PipeBarrier<PIPE_V>();
        ComputeSigmoid(gatesF32, gatesF32, kGateStride);
        Muls(gatesF32, gatesF32, 2.0f, kGateStride);
        PipeBarrier<PIPE_V>();
        Cast(localGates, gatesF32, RoundMode::CAST_RINT, kGateStride);
        PipeBarrier<PIPE_V>();

        // 2. Mixed: (1/4) * sum_{s=0..3} x_s * sigmoid(mix_logits_s)
        Duplicate(accF32, 0.0f, kHidden);
        PipeBarrier<PIPE_V>();
        for (uint32_t s = 0; s < kStreams; ++s) {
            Cast(xF32, localX[s * kHidden], RoundMode::CAST_NONE, kHidden);
            Cast(logitsF32, localLogits[s * kHidden], RoundMode::CAST_NONE, kHidden);
            PipeBarrier<PIPE_V>();
            ComputeSigmoid(tmpF32, logitsF32, kHidden);
            Mul(xF32, xF32, tmpF32, kHidden);
            PipeBarrier<PIPE_V>();
            Add(accF32, accF32, xF32, kHidden);
            PipeBarrier<PIPE_V>();
        }
        Muls(accF32, accF32, 0.25f, kHidden);
        PipeBarrier<PIPE_V>();
        Cast(localY, accF32, RoundMode::CAST_RINT, kHidden);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        DataCopy(yGm[static_cast<uint64_t>(row) * kHidden], localY, kHidden);
        DataCopy(gateGm[static_cast<uint64_t>(row) * kGateStride], localGates, kGateStride);
        if (row + rowStep < data.rows) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
    PipeBarrier<PIPE_MTE3>();
}
