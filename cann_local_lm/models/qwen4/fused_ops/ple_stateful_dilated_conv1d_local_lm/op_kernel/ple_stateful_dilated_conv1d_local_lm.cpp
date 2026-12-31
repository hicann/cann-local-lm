// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "ple_stateful_dilated_conv1d_tiling.h"
#include "qwen4_ple_contract.h"

namespace PleStatefulConvImpl {
using namespace AscendC;
using namespace qwen4_ple;
namespace Reg = MicroAPI;

constexpr uint32_t kLanes = 64U;
constexpr uint32_t kLanesH = 128U;
constexpr uint32_t kRowChunk = 2U;
constexpr uint32_t kSlotElems = kRowChunk * kStreamWidth; // 4096 halfs = 8 KiB
constexpr uint32_t kStatsChunk = 256U;
constexpr uint16_t kStreamBlocks = static_cast<uint16_t>((kStreamWidth * sizeof(half)) / 32U);                 // 128
constexpr uint16_t kChanStrideBlks = static_cast<uint16_t>(((kChannels - kStreamWidth) * sizeof(half)) / 32U); // 384

constexpr Reg::CastTrait kEven{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                               RoundMode::UNKNOWN};
constexpr Reg::CastTrait kOdd{Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                              RoundMode::UNKNOWN};
constexpr Reg::CastTrait kNarrow{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::CAST_RINT};
constexpr Reg::CastTrait kNarrowOdd{Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                    RoundMode::CAST_RINT};

__simd_callee__ inline void PackHalf128(Reg::RegTensor<half>& dst, Reg::RegTensor<float>& evenF,
                                        Reg::RegTensor<float>& oddF, Reg::MaskReg fm, Reg::MaskReg hm)
{
    Reg::RegTensor<half> he;
    Reg::RegTensor<half> ho;
    Reg::Cast<half, float, kNarrow>(he, evenF, fm);
    Reg::Cast<half, float, kNarrowOdd>(ho, oddF, fm);
    Reg::Or<uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(dst), reinterpret_cast<Reg::RegTensor<uint16_t>&>(he),
                      reinterpret_cast<Reg::RegTensor<uint16_t>&>(ho), hm);
}

// Widens FP16 conv_gain[2048] into [even64, odd64] per 128 channels + 1.0f.
__simd_vf__ inline void PrepareGainDeinterleavedVF(__ubuf__ half* gainHalfPtr, __ubuf__ float* gainOutPtr)
{
    auto fm = Reg::CreateMask<float>();
    auto hm = Reg::CreateMask<half>();
    for (uint16_t c = 0U; c < static_cast<uint16_t>(kStreamWidth); c += kLanesH) {
        Reg::RegTensor<half> gh;
        Reg::RegTensor<float> ge;
        Reg::RegTensor<float> go;
        Reg::DataCopy(gh, gainHalfPtr + c);
        Reg::Cast<float, half, kEven>(ge, gh, hm);
        Reg::Cast<float, half, kOdd>(go, gh, hm);
        Reg::Adds(ge, ge, 1.0f, fm);
        Reg::Adds(go, go, 1.0f, fm);
        Reg::StoreAlign<float>(gainOutPtr + c, ge, fm);
        Reg::StoreAlign<float>(gainOutPtr + c + kLanes, go, fm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Processes full 2048-channel stream row:
//   Pass 1: 128-lane FP16 loads/stores + dual-64 FP32 gate/RMSNorm/4-tap dilated conv with Reg::Mula.
//   Pass 2: 2x-unrolled 128-lane native FP16 SiLU + gated + optional residual add.
template <bool FuseResidual>
__simd_vf__ inline void FusedActivateConvResFastVF(__ubuf__ half* valPtr, __ubuf__ half* resPtr, __ubuf__ half* outPtr,
                                                   __ubuf__ float* gainPtr, __ubuf__ float* statPair,
                                                   __ubuf__ half* oldest, __ubuf__ half* middle, __ubuf__ half* latest,
                                                   __ubuf__ half* coeffPtr, __ubuf__ half* tmpAccPtr)
{
    auto fm = Reg::CreateMask<float>();
    auto hm = Reg::CreateMask<half>();
    Reg::RegTensor<float> p;
    Reg::RegTensor<float> inv;
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(p, statPair);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(inv, statPair + 1U);

    for (uint16_t c = 0U; c < static_cast<uint16_t>(kStreamWidth); c += kLanesH) {
        Reg::RegTensor<half> vh;
        Reg::RegTensor<half> gatedH;
        Reg::RegTensor<half> normH;
        Reg::RegTensor<half> accH;
        Reg::RegTensor<half> hVal;
        Reg::RegTensor<half> hWt;
        Reg::RegTensor<float> xe;
        Reg::RegTensor<float> xo;
        Reg::RegTensor<float> ge;
        Reg::RegTensor<float> go;
        Reg::RegTensor<float> normE;
        Reg::RegTensor<float> normO;
        Reg::RegTensor<float> accE;
        Reg::RegTensor<float> accO;
        Reg::RegTensor<float> ve;
        Reg::RegTensor<float> vo;
        Reg::RegTensor<float> we;
        Reg::RegTensor<float> wo;

        Reg::DataCopy(vh, valPtr + c);
        Reg::Cast<float, half, kEven>(xe, vh, hm);
        Reg::Cast<float, half, kOdd>(xo, vh, hm);
        Reg::Mul(xe, xe, p, fm);
        Reg::Mul(xo, xo, p, fm);
        PackHalf128(gatedH, xe, xo, fm, hm);
        Reg::DataCopy(outPtr + c, gatedH, hm);
        Reg::Cast<float, half, kEven>(xe, gatedH, hm);
        Reg::Cast<float, half, kOdd>(xo, gatedH, hm);

        Reg::LoadAlign(ge, gainPtr + c);
        Reg::LoadAlign(go, gainPtr + c + kLanes);
        Reg::Mul(normE, xe, inv, fm);
        Reg::Mul(normO, xo, inv, fm);
        Reg::Mul(normE, normE, ge, fm);
        Reg::Mul(normO, normO, go, fm);
        PackHalf128(normH, normE, normO, fm, hm);
        Reg::Cast<float, half, kEven>(normE, normH, hm);
        Reg::Cast<float, half, kOdd>(normO, normH, hm);

        Reg::DataCopy(hVal, oldest + c);
        Reg::DataCopy(hWt, coeffPtr + c);
        Reg::Cast<float, half, kEven>(ve, hVal, hm);
        Reg::Cast<float, half, kOdd>(vo, hVal, hm);
        Reg::Cast<float, half, kEven>(we, hWt, hm);
        Reg::Cast<float, half, kOdd>(wo, hWt, hm);
        Reg::Mul(accE, ve, we, fm);
        Reg::Mul(accO, vo, wo, fm);

        Reg::DataCopy(hVal, middle + c);
        Reg::DataCopy(hWt, coeffPtr + c + kStreamWidth);
        Reg::Cast<float, half, kEven>(ve, hVal, hm);
        Reg::Cast<float, half, kOdd>(vo, hVal, hm);
        Reg::Cast<float, half, kEven>(we, hWt, hm);
        Reg::Cast<float, half, kOdd>(wo, hWt, hm);
        Reg::Mula(accE, ve, we, fm);
        Reg::Mula(accO, vo, wo, fm);

        Reg::DataCopy(hVal, latest + c);
        Reg::DataCopy(hWt, coeffPtr + c + 2U * kStreamWidth);
        Reg::Cast<float, half, kEven>(ve, hVal, hm);
        Reg::Cast<float, half, kOdd>(vo, hVal, hm);
        Reg::Cast<float, half, kEven>(we, hWt, hm);
        Reg::Cast<float, half, kOdd>(wo, hWt, hm);
        Reg::Mula(accE, ve, we, fm);
        Reg::Mula(accO, vo, wo, fm);

        Reg::DataCopy(oldest + c, normH, hm);
        Reg::DataCopy(hWt, coeffPtr + c + 3U * kStreamWidth);
        Reg::Cast<float, half, kEven>(we, hWt, hm);
        Reg::Cast<float, half, kOdd>(wo, hWt, hm);
        Reg::Mula(accE, normE, we, fm);
        Reg::Mula(accO, normO, wo, fm);

        PackHalf128(accH, accE, accO, fm, hm);
        Reg::DataCopy(tmpAccPtr + c, accH, hm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    const half kMinH = static_cast<half>(-11.0f);
    const half kOneH = static_cast<half>(1.0f);
    Reg::RegTensor<half> zeroH;
    Reg::Duplicate(zeroH, static_cast<half>(0.0f), hm);

    for (uint16_t c = 0U; c < static_cast<uint16_t>(kStreamWidth); c += 2U * kLanesH) {
        Reg::RegTensor<half> a0;
        Reg::RegTensor<half> a1;
        Reg::RegTensor<half> s0;
        Reg::RegTensor<half> s1;
        Reg::RegTensor<half> g0;
        Reg::RegTensor<half> g1;
        Reg::MaskReg tail0;
        Reg::MaskReg tail1;
        Reg::DataCopy(a0, tmpAccPtr + c);
        Reg::DataCopy(a1, tmpAccPtr + c + kLanesH);
        Reg::Compares<half, CMPMODE::LT>(tail0, a0, kMinH, hm);
        Reg::Compares<half, CMPMODE::LT>(tail1, a1, kMinH, hm);
        Reg::Maxs(s0, a0, kMinH, hm);
        Reg::Maxs(s1, a1, kMinH, hm);
        Reg::Neg(s0, s0, hm);
        Reg::Neg(s1, s1, hm);
        Reg::Exp(s0, s0, hm);
        Reg::Exp(s1, s1, hm);
        Reg::Adds(s0, s0, kOneH, hm);
        Reg::Adds(s1, s1, kOneH, hm);
        Reg::Div(s0, a0, s0, hm);
        Reg::Div(s1, a1, s1, hm);
        Reg::Select(s0, zeroH, s0, tail0);
        Reg::Select(s1, zeroH, s1, tail1);

        Reg::DataCopy(g0, outPtr + c);
        Reg::DataCopy(g1, outPtr + c + kLanesH);
        Reg::Add(g0, g0, s0, hm);
        Reg::Add(g1, g1, s1, hm);
        if constexpr (FuseResidual) {
            Reg::RegTensor<half> h0;
            Reg::RegTensor<half> h1;
            Reg::DataCopy(h0, resPtr + c);
            Reg::DataCopy(h1, resPtr + c + kLanesH);
            Reg::Add(g0, h0, g0, hm);
            Reg::Add(g1, h1, g1, hm);
        }
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(outPtr + c, g0, hm);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(outPtr + c + kLanesH, g1, hm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Writes 9 time-major FP16 ring rows starting at (prefix % 9) directly from FP16 ringUb -> ckptGm.
__aicore__ inline void WriteCheckpointSlotDirect(GlobalTensor<half>& ckptGm, LocalTensor<half>& ringUb, uint32_t slot,
                                                 uint32_t prefix, uint32_t ch0)
{
    const uint64_t slotBase = static_cast<uint64_t>(slot) * kHistory * kChannels + ch0;
    const uint32_t head = prefix % kHistory;
    const uint32_t cntA = kHistory - head;
    DataCopy(ckptGm[slotBase], ringUb[head * kStreamWidth],
             DataCopyParams{static_cast<uint16_t>(cntA), kStreamBlocks, 0U, kChanStrideBlks});
    if (head > 0U) {
        DataCopy(ckptGm[slotBase + static_cast<uint64_t>(cntA) * kChannels], ringUb[0U],
                 DataCopyParams{static_cast<uint16_t>(head), kStreamBlocks, 0U, kChanStrideBlks});
    }
}
} // namespace PleStatefulConvImpl

// NOLINTNEXTLINE(cpp/function-metrics)
extern "C" __global__ __aicore__ void ple_stateful_dilated_conv1d_local_lm(GM_ADDR valueAddr, GM_ADDR residualAddr,
                                                                           GM_ADDR statsAddr, GM_ADDR convGainAddr,
                                                                           GM_ADDR tapsAddr, GM_ADDR historyAddr,
                                                                           GM_ADDR extentAddr, GM_ADDR lastLiveRowAddr,
                                                                           GM_ADDR outputAddr, GM_ADDR checkpointsAddr,
                                                                           GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace PleStatefulConvImpl;
    REGISTER_TILING_DEFAULT(PleStatefulDilatedConv1dTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);

    if ((GetBlockIdx() != 0U) || (plan.rows == 0U) || (plan.rows > kMaxRows) || (valueAddr == nullptr) ||
        (residualAddr == nullptr) || (statsAddr == nullptr) || (convGainAddr == nullptr) || (tapsAddr == nullptr) ||
        (historyAddr == nullptr) || (extentAddr == nullptr) || (outputAddr == nullptr) ||
        (checkpointsAddr == nullptr)) {
        return;
    }

    int32_t count = 0;
    int32_t last = -1;
    const bool readLast = (plan.hasLastLiveRow != 0U) && (lastLiveRowAddr != nullptr);
    {
        LocalMemAllocator<Hardware::UB> scalarUb;
        auto extUb = scalarUb.Alloc<int32_t>(8U);
        auto liveUb = scalarUb.Alloc<int32_t>(8U);
        GlobalTensor<int32_t> extentGm;
        const uint32_t extLen = (plan.extentLen == 2U) ? 2U : 1U;
        extentGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(extentAddr), extLen);
        const DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(extUb, extentGm, DataCopyExtParams{1U, extLen * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                    padParams);
        if (readLast) {
            GlobalTensor<int32_t> liveRowGm;
            liveRowGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRowAddr), 1U);
            DataCopyPad(liveUb, liveRowGm, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                        padParams);
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        count = (extLen == 2U) ? extUb.GetValue(1) : extUb.GetValue(0);
        if (readLast) {
            last = liveUb.GetValue(0);
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
    uint32_t live = ((count >= 0) && (static_cast<uint32_t>(count) <= plan.rows)) ? static_cast<uint32_t>(count) : 0U;
    if (readLast) {
        const uint32_t fromLast = ((last >= 0) && (static_cast<uint32_t>(last) < plan.rows)) ?
                                      (static_cast<uint32_t>(last) + 1U) :
                                      plan.rows;
        if (fromLast < live) {
            live = fromLast;
        }
    }

    GlobalTensor<half> valGm;
    GlobalTensor<half> resGm;
    GlobalTensor<float> statsGm;
    GlobalTensor<half> gainGm;
    GlobalTensor<half> tapsGm;
    GlobalTensor<half> histInGm;
    GlobalTensor<half> outGm;
    GlobalTensor<half> ckptGm;
    valGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(valueAddr), static_cast<uint64_t>(plan.rows) * kStreamWidth);
    resGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(residualAddr), static_cast<uint64_t>(plan.rows) * kChannels);
    statsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(statsAddr), static_cast<uint64_t>(plan.rows) * 8U);
    gainGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(convGainAddr), kChannels);
    tapsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(tapsAddr), static_cast<uint64_t>(kTaps) * kChannels);
    histInGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(historyAddr), static_cast<uint64_t>(kHistory) * kChannels);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(outputAddr), static_cast<uint64_t>(plan.rows) * kChannels);
    ckptGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(checkpointsAddr),
                           static_cast<uint64_t>(5U) * kHistory * kChannels);

    // 120 KiB <= 128 KiB UB (zero TPipe, zero PIPE_ALL, zero reg-form WAIT_FLAG.*.S):
    LocalMemAllocator<Hardware::UB> ub;
    auto ringUb = ub.Alloc<half>(kHistory * kStreamWidth); // 36 KiB
    auto gainUb = ub.Alloc<float>(kStreamWidth);           //  8 KiB
    auto coeffUb = ub.Alloc<half>(kTaps * kStreamWidth);   // 16 KiB
    auto statsUb = ub.Alloc<float>(kStatsChunk * 8U);      //  8 KiB
    auto valUb = ub.Alloc<half>(2U * kSlotElems);          // 16 KiB
    auto resUb = ub.Alloc<half>(2U * kSlotElems);          // 16 KiB
    auto outUb = ub.Alloc<half>(2U * kSlotElems);          // 16 KiB
    auto tmpUb = ub.Alloc<half>(kStreamWidth);             //  4 KiB

    auto* ringPtr = reinterpret_cast<__ubuf__ half*>(ringUb.GetPhyAddr());
    auto* gainPtr = reinterpret_cast<__ubuf__ float*>(gainUb.GetPhyAddr());
    auto* coeffPtr = reinterpret_cast<__ubuf__ half*>(coeffUb.GetPhyAddr());
    auto* statsBase = reinterpret_cast<__ubuf__ float*>(statsUb.GetPhyAddr());
    auto* tmpAccPtr = reinterpret_cast<__ubuf__ half*>(tmpUb.GetPhyAddr());

    const bool fuseRes = (plan.fuseResidual != 0U);
    const uint32_t numChunks = (live + kRowChunk - 1U) / kRowChunk;

    for (uint32_t stream = 0U; stream < kStreams; ++stream) {
        const uint32_t ch0 = stream * kStreamWidth;

        DataCopy(ringUb, histInGm[ch0],
                 DataCopyParams{static_cast<uint16_t>(kHistory), kStreamBlocks, kChanStrideBlks, 0U});
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID5);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID5);
        WriteCheckpointSlotDirect(ckptGm, ringUb, 0U, 0U, ch0);

        if (live == 0U) {
            for (uint32_t slot = 1U; slot < 5U; ++slot) {
                WriteCheckpointSlotDirect(ckptGm, ringUb, slot, 0U, ch0);
            }
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
            continue;
        }

        DataCopy(valUb[0U], gainGm[ch0], kStreamWidth);
        DataCopy(coeffUb, tapsGm[ch0],
                 DataCopyParams{static_cast<uint16_t>(kTaps), kStreamBlocks, kChanStrideBlks, 0U});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
        VF_CALL<PrepareGainDeinterleavedVF>(reinterpret_cast<__ubuf__ half*>(valUb.GetPhyAddr()), gainPtr);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);

        uint32_t loadedStatsBase = ~uint32_t(0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

        const uint32_t rows0 = (live < kRowChunk) ? live : kRowChunk;
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        DataCopy(valUb[0U], valGm[0U], rows0 * kStreamWidth);
        if (fuseRes) {
            DataCopy(resUb[0U], resGm[ch0],
                     DataCopyParams{static_cast<uint16_t>(rows0), kStreamBlocks, kChanStrideBlks, 0U});
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t ci = 0U; ci < numChunks; ++ci) {
            const uint32_t r0 = ci * kRowChunk;
            const uint32_t curRows = ((live - r0) < kRowChunk) ? (live - r0) : kRowChunk;
            const uint32_t s = ci & 1U;
            const uint32_t ns = 1U - s;
            const event_t sEvt = (s == 0U) ? EVENT_ID0 : EVENT_ID1;
            const event_t nsEvt = (ns == 0U) ? EVENT_ID0 : EVENT_ID1;

            const uint32_t statBlockBase = (r0 / kStatsChunk) * kStatsChunk;
            if (statBlockBase != loadedStatsBase) {
                const uint32_t statCnt = ((live - statBlockBase) >= kStatsChunk) ? kStatsChunk : (live - statBlockBase);
                SetFlag<HardEvent::V_MTE2>(EVENT_ID4);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID4);
                DataCopy(statsUb, statsGm[static_cast<uint64_t>(statBlockBase) * 8U], statCnt * 8U);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
                loadedStatsBase = statBlockBase;
            }

            if (ci + 1U < numChunks) {
                const uint32_t nr0 = (ci + 1U) * kRowChunk;
                const uint32_t nextRows = ((live - nr0) < kRowChunk) ? (live - nr0) : kRowChunk;
                WaitFlag<HardEvent::V_MTE2>(nsEvt);
                DataCopy(valUb[ns * kSlotElems], valGm[static_cast<uint64_t>(nr0) * kStreamWidth],
                         nextRows * kStreamWidth);
                if (fuseRes) {
                    DataCopy(resUb[ns * kSlotElems], resGm[static_cast<uint64_t>(nr0) * kChannels + ch0],
                             DataCopyParams{static_cast<uint16_t>(nextRows), kStreamBlocks, kChanStrideBlks, 0U});
                }
                SetFlag<HardEvent::MTE2_V>(nsEvt);
            }

            WaitFlag<HardEvent::MTE2_V>(sEvt);
            WaitFlag<HardEvent::MTE3_V>(sEvt);
            auto* valBase = reinterpret_cast<__ubuf__ half*>(valUb[s * kSlotElems].GetPhyAddr());
            auto* resBase = reinterpret_cast<__ubuf__ half*>(resUb[s * kSlotElems].GetPhyAddr());
            auto* outBase = reinterpret_cast<__ubuf__ half*>(outUb[s * kSlotElems].GetPhyAddr());
            const uint32_t localStatBase = r0 - statBlockBase;

            for (uint32_t dr = 0U; dr < curRows; ++dr) {
                const uint32_t row = r0 + dr;
                const uint32_t sOld = row % kHistory;
                const uint32_t sMid = (row + kDilation) % kHistory;
                const uint32_t sLat = (row + 2U * kDilation) % kHistory;
                if (fuseRes) {
                    VF_CALL<FusedActivateConvResFastVF<true>>(
                        valBase + dr * kStreamWidth, resBase + dr * kStreamWidth, outBase + dr * kStreamWidth, gainPtr,
                        statsBase + (localStatBase + dr) * 8U + 2U * stream, ringPtr + sOld * kStreamWidth,
                        ringPtr + sMid * kStreamWidth, ringPtr + sLat * kStreamWidth, coeffPtr, tmpAccPtr);
                } else {
                    VF_CALL<FusedActivateConvResFastVF<false>>(
                        valBase + dr * kStreamWidth, resBase + dr * kStreamWidth, outBase + dr * kStreamWidth, gainPtr,
                        statsBase + (localStatBase + dr) * 8U + 2U * stream, ringPtr + sOld * kStreamWidth,
                        ringPtr + sMid * kStreamWidth, ringPtr + sLat * kStreamWidth, coeffPtr, tmpAccPtr);
                }
                if ((row < 3U) && (row + 1U < live)) {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID5);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
                    WriteCheckpointSlotDirect(ckptGm, ringUb, row + 1U, row + 1U, ch0);
                    SetFlag<HardEvent::MTE3_V>(EVENT_ID5);
                    WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);
                }
            }
            SetFlag<HardEvent::V_MTE2>(sEvt);
            SetFlag<HardEvent::V_MTE3>(sEvt);
            WaitFlag<HardEvent::V_MTE3>(sEvt);
            DataCopy(outGm[static_cast<uint64_t>(r0) * kChannels + ch0], outUb[s * kSlotElems],
                     DataCopyParams{static_cast<uint16_t>(curRows), kStreamBlocks, 0U, kChanStrideBlks});
            SetFlag<HardEvent::MTE3_V>(sEvt);
        }

        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID5);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);

        for (uint32_t slot = 1U; slot < 5U; ++slot) {
            if ((slot == 4U) || (slot >= live)) {
                WriteCheckpointSlotDirect(ckptGm, ringUb, slot, live, ch0);
            }
        }
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
    }
    PipeBarrier<PIPE_MTE3>();
}
