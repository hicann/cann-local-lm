// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "vision_layer_norm_tiling.h"
#include <cce_aicore_intrinsics.h>

using namespace AscendC;

namespace VisionLayerNormImpl {
namespace Reg = MicroAPI;

constexpr uint32_t kRowBatch1152 = 12U;
constexpr uint32_t kRowBatchWide = 6U;
constexpr uint32_t kMaxDim = 2048U;
constexpr uint32_t kLanesF32 = 64U;

constexpr Reg::CastTrait kH2F{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                              RoundMode::CAST_NONE};
constexpr Reg::CastTrait kF2H{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                              RoundMode::CAST_RINT};

template <pipe_t Src, pipe_t Dst, event_t Ev0, event_t Ev1>
__aicore__ inline void SetSlotFlag(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, Ev0);
    } else {
        set_flag(Src, Dst, Ev1);
    }
}

template <pipe_t Src, pipe_t Dst, event_t Ev0, event_t Ev1>
__aicore__ inline void WaitSlotFlag(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, Ev0);
    } else {
        wait_flag(Src, Dst, Ev1);
    }
}

template <bool HasOddTail>
__simd_vf__ inline void LayerNormBatchV2VF(__ubuf__ half* xBase, __ubuf__ float* paramBase, __ubuf__ half* yBase,
                                           uint32_t numRows, uint32_t dDim, float invD, float epsilon)
{
    __ubuf__ float* gammaPtr = paramBase;
    __ubuf__ float* betaPtr = paramBase + dDim;

    auto all = Reg::CreateMask<float>();
    auto all16 = Reg::CreateMask<uint16_t>();

    Reg::RegTensor<int16_t> idxTmp;
    Reg::RegTensor<uint16_t> one16;
    Reg::Arange(idxTmp, int16_t(0));
    auto& brcIdx = reinterpret_cast<Reg::RegTensor<uint16_t>&>(idxTmp);
    Reg::Duplicate(one16, uint16_t(1), all16);
    Reg::And(brcIdx, brcIdx, one16, all16);

    Reg::RegTensor<float> ones;
    Reg::Duplicate(ones, 1.0f, all);

    const uint32_t dEven = dDim & ~(2U * kLanesF32 - 1U);

    for (uint32_t r = 0U; r < numRows; ++r) {
        __ubuf__ half* xRow = xBase + r * dDim;
        __ubuf__ half* yRow = yBase + r * dDim;

        // Pass 1: 2x unrolled sum (zero UB scratch writes, zero per-row LocalMemBar)
        Reg::RegTensor<float> sum0, sum1;
        Reg::Duplicate(sum0, 0.0f, all);
        Reg::Duplicate(sum1, 0.0f, all);
        for (uint32_t c = 0U; c < dEven; c += 2U * kLanesF32) {
            Reg::RegTensor<half> hx0, hx1;
            Reg::RegTensor<float> fx0, fx1;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hx0, xRow + c);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hx1, xRow + c + kLanesF32);
            Reg::Cast<float, half, kH2F>(fx0, hx0, all);
            Reg::Cast<float, half, kH2F>(fx1, hx1, all);
            Reg::Add(sum0, sum0, fx0, all);
            Reg::Add(sum1, sum1, fx1, all);
        }
        if constexpr (HasOddTail) {
            Reg::RegTensor<half> hx;
            Reg::RegTensor<float> fx;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hx, xRow + dEven);
            Reg::Cast<float, half, kH2F>(fx, hx, all);
            Reg::Add(sum0, sum0, fx, all);
        }
        Reg::Add(sum0, sum0, sum1, all);

        Reg::RegTensor<float> redSum, bSum, bMean;
        Reg::ReduceSum(redSum, sum0, all);
        Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(bSum),
                                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(redSum), brcIdx);
        Reg::Muls(bMean, bSum, invD, all);

        // Pass 2: 2x unrolled exact variance
        Reg::RegTensor<float> var0, var1;
        Reg::Duplicate(var0, 0.0f, all);
        Reg::Duplicate(var1, 0.0f, all);
        for (uint32_t c = 0U; c < dEven; c += 2U * kLanesF32) {
            Reg::RegTensor<half> hx0, hx1;
            Reg::RegTensor<float> fx0, fx1, d0, d1;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hx0, xRow + c);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hx1, xRow + c + kLanesF32);
            Reg::Cast<float, half, kH2F>(fx0, hx0, all);
            Reg::Cast<float, half, kH2F>(fx1, hx1, all);
            Reg::Sub(d0, fx0, bMean, all);
            Reg::Sub(d1, fx1, bMean, all);
            Reg::Mula(var0, d0, d0, all);
            Reg::Mula(var1, d1, d1, all);
        }
        if constexpr (HasOddTail) {
            Reg::RegTensor<half> hx;
            Reg::RegTensor<float> fx, d;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hx, xRow + dEven);
            Reg::Cast<float, half, kH2F>(fx, hx, all);
            Reg::Sub(d, fx, bMean, all);
            Reg::Mula(var0, d, d, all);
        }
        Reg::Add(var0, var0, var1, all);

        Reg::RegTensor<float> redVar, bVar, recip, root, prod, corr, invStd;
        Reg::ReduceSum(redVar, var0, all);
        Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(bVar),
                                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(redVar), brcIdx);
        Reg::Muls(bVar, bVar, invD, all);
        Reg::Adds(bVar, bVar, epsilon, all);

        Reg::Div(recip, ones, bVar, all);
        Reg::Sqrt(root, recip, all);
        Reg::Muls(prod, bVar, -0.5f, all);
        Reg::Mul(prod, prod, root, all);
        Reg::Duplicate(corr, 1.5f, all);
        Reg::Mula(corr, prod, root, all);
        Reg::Mul(invStd, root, corr, all);

        // Pass 3: 2x unrolled normalize + affine + pack FP16
        for (uint32_t c = 0U; c < dEven; c += 2U * kLanesF32) {
            Reg::RegTensor<half> hx0, hx1, hy0, hy1;
            Reg::RegTensor<float> fx0, fx1, g0, g1, b0, b1, o0, o1;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hx0, xRow + c);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hx1, xRow + c + kLanesF32);
            Reg::LoadAlign(g0, gammaPtr + c);
            Reg::LoadAlign(g1, gammaPtr + c + kLanesF32);
            Reg::LoadAlign(b0, betaPtr + c);
            Reg::LoadAlign(b1, betaPtr + c + kLanesF32);
            Reg::Cast<float, half, kH2F>(fx0, hx0, all);
            Reg::Cast<float, half, kH2F>(fx1, hx1, all);
            Reg::Sub(fx0, fx0, bMean, all);
            Reg::Sub(fx1, fx1, bMean, all);
            Reg::Mul(fx0, fx0, invStd, all);
            Reg::Mul(fx1, fx1, invStd, all);
            Reg::Mul(o0, fx0, g0, all);
            Reg::Mul(o1, fx1, g1, all);
            Reg::Add(o0, o0, b0, all);
            Reg::Add(o1, o1, b1, all);
            Reg::Cast<half, float, kF2H>(hy0, o0, all);
            Reg::Cast<half, float, kF2H>(hy1, o1, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(yRow + c, hy0, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(yRow + c + kLanesF32, hy1, all);
        }
        if constexpr (HasOddTail) {
            Reg::RegTensor<half> hx, hy;
            Reg::RegTensor<float> fx, g, b, o;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hx, xRow + dEven);
            Reg::LoadAlign(g, gammaPtr + dEven);
            Reg::LoadAlign(b, betaPtr + dEven);
            Reg::Cast<float, half, kH2F>(fx, hx, all);
            Reg::Sub(fx, fx, bMean, all);
            Reg::Mul(fx, fx, invStd, all);
            Reg::Mul(o, fx, g, all);
            Reg::Add(o, o, b, all);
            Reg::Cast<half, float, kF2H>(hy, o, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(yRow + dEven, hy, all);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ZeroHalfRowVF(__ubuf__ half* dst, uint32_t dDim)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> zF;
    Reg::RegTensor<half> zH;
    Reg::Duplicate(zF, 0.0f, all);
    Reg::Cast<half, float, kF2H>(zH, zF, all);
    for (uint32_t c = 0U; c < dDim; c += kLanesF32) {
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(dst + c, zH, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

} // namespace VisionLayerNormImpl

extern "C" __global__ __aicore__ void vision_layer_norm_local_lm(GM_ADDR x_gm, GM_ADDR gamma_gm, GM_ADDR beta_gm,
                                                                 GM_ADDR ctrl_gm, GM_ADDR y_gm, GM_ADDR workspace,
                                                                 GM_ADDR tiling)
{
    using namespace VisionLayerNormImpl;
    REGISTER_TILING_DEFAULT(VisionLayerNormTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    static_cast<void>(workspace);

    if ((GetBlockIdx() > 0U) || (x_gm == nullptr) || (gamma_gm == nullptr) || (beta_gm == nullptr) ||
        (y_gm == nullptr)) {
        return;
    }

    GET_TILING_DATA(t, tiling);
    const uint32_t mMax = t.mMax;
    const uint32_t dDim = t.dDim;
    const float epsilon = t.epsilon;
    if ((mMax == 0U) || (dDim == 0U) || (dDim > kMaxDim) || ((dDim % kLanesF32) != 0U)) {
        return;
    }

    GlobalTensor<half> xGm, yGm;
    GlobalTensor<float> gammaGm, betaGm;
    const uint64_t totalElems = static_cast<uint64_t>(mMax) * static_cast<uint64_t>(dDim);
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_gm), totalElems);
    gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gamma_gm), static_cast<uint64_t>(dDim));
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(beta_gm), static_cast<uint64_t>(dDim));
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y_gm), totalElems);

    uint32_t validRows = mMax;
    if ((t.hasCtrl != 0U) && (ctrl_gm != nullptr)) {
        GlobalTensor<int32_t> ctrlGm;
        ctrlGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ctrl_gm), 1ULL);
        const int32_t rawValid = ctrlGm.GetValue(0);
        validRows = (rawValid <= 0) ? 0U :
                                      (static_cast<uint32_t>(rawValid) > mMax ? mMax : static_cast<uint32_t>(rawValid));
    }
    if (validRows == 0U) {
        return;
    }

    const float invD = 1.0f / static_cast<float>(dDim);
    const uint32_t rowBatch = (dDim <= 1152U) ? kRowBatch1152 : kRowBatchWide;
    const uint32_t slotElems = rowBatch * dDim;
    const bool hasOddTail = ((dDim & (2U * kLanesF32 - 1U)) != 0U);

    // Static UB allocation (zero TPipe destructor reg-WAITs):
    // D=1152, rowBatch=12: 9 KiB + 54 KiB + 54 KiB = 117 KiB <= 128 KiB
    // D=2048, rowBatch=6:  16 KiB + 48 KiB + 48 KiB = 112 KiB <= 128 KiB
    LocalMemAllocator<Hardware::UB> ub;
    auto paramUb = ub.Alloc<float>(2U * dDim);
    auto xUb = ub.Alloc<half>(2U * slotElems);
    auto yUb = ub.Alloc<half>(2U * slotElems);

    DataCopy(paramUb[0U], gammaGm, dDim);
    DataCopy(paramUb[dDim], betaGm, dDim);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    auto* paramPtr = reinterpret_cast<__ubuf__ float*>(paramUb.GetPhyAddr());

    const uint32_t numBatches = (validRows + rowBatch - 1U) / rowBatch;
    bool inUsed[2] = {false, false};
    bool outUsed[2] = {false, false};

    {
        const uint32_t rows0 = (validRows < rowBatch) ? validRows : rowBatch;
        DataCopy(xUb[0U], xGm[0U], rows0 * dDim);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    for (uint32_t b = 0U; b < numBatches; ++b) {
        const uint32_t slot = b & 1U;
        const uint32_t nextSlot = slot ^ 1U;
        const uint32_t r0 = b * rowBatch;
        const uint32_t curRows = (validRows - r0 < rowBatch) ? (validRows - r0) : rowBatch;

        if (b + 1U < numBatches) {
            if (inUsed[nextSlot]) {
                WaitSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(nextSlot);
                inUsed[nextSlot] = false;
            }
            const uint32_t nr0 = (b + 1U) * rowBatch;
            const uint32_t nRows = (validRows - nr0 < rowBatch) ? (validRows - nr0) : rowBatch;
            DataCopy(xUb[nextSlot * slotElems], xGm[static_cast<uint64_t>(nr0) * dDim], nRows * dDim);
            SetSlotFlag<PIPE_MTE2, PIPE_V, EVENT_ID0, EVENT_ID1>(nextSlot);
        }

        WaitSlotFlag<PIPE_MTE2, PIPE_V, EVENT_ID0, EVENT_ID1>(slot);
        if (outUsed[slot]) {
            WaitSlotFlag<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(slot);
            outUsed[slot] = false;
        }

        auto* xPtr = reinterpret_cast<__ubuf__ half*>(xUb[slot * slotElems].GetPhyAddr());
        auto* yPtr = reinterpret_cast<__ubuf__ half*>(yUb[slot * slotElems].GetPhyAddr());
        if (hasOddTail) {
            VF_CALL<LayerNormBatchV2VF<true>>(xPtr, paramPtr, yPtr, curRows, dDim, invD, epsilon);
        } else {
            VF_CALL<LayerNormBatchV2VF<false>>(xPtr, paramPtr, yPtr, curRows, dDim, invD, epsilon);
        }

        SetSlotFlag<PIPE_V, PIPE_MTE2, EVENT_ID0, EVENT_ID1>(slot);
        inUsed[slot] = true;
        SetSlotFlag<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(slot);
        WaitSlotFlag<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(slot);

        DataCopy(yGm[static_cast<uint64_t>(r0) * dDim], yUb[slot * slotElems], curRows * dDim);
        SetSlotFlag<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(slot);
        outUsed[slot] = true;
    }

    if (inUsed[0]) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
    if (inUsed[1]) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    }
    if (outUsed[0]) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    if (outUsed[1]) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }

    uint32_t zeroEnd = (validRows + 127U) & ~127U;
    if (zeroEnd > mMax) {
        zeroEnd = mMax;
    }
    if (validRows < zeroEnd) {
        VF_CALL<ZeroHalfRowVF>(reinterpret_cast<__ubuf__ half*>(yUb[0U].GetPhyAddr()), dDim);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
        for (uint32_t r = validRows; r < zeroEnd; ++r) {
            DataCopy(yGm[static_cast<uint64_t>(r) * dDim], yUb[0U], dDim);
        }
    }

    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
