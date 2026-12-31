// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_mega_contract.h"
#include "qwen4_expert_ranges.h"
#include "gate_w3g64_stage.h"
#include "down_w4g64_stage.h"
#include "mega_mhc_stage.h"
#include "qwen4_decode_qkv_conv_m1_l1_burst.h"
#include "qwen4_mega_ab_stage.h"
#include "qwen4_gemv_m1_l1_burst.h"
#include "mega_gdn_phase3.h"
#include "gdn_recurrent_fused_wy_cube.h"
#include "mega_router_stage.h"
#include "mega_moe_stage.h"

namespace qwen4_mega {

__aicore__ inline GM_ADDR PtrAt(GM_ADDR base, uint64_t byteOff)
{
    return reinterpret_cast<GM_ADDR>(reinterpret_cast<uint64_t>(base) + byteOff);
}

__aicore__ inline float BitsToFloat(uint32_t bits)
{
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.u = bits;
    return cvt.f;
}

__aicore__ inline GM_ADDR PickTierASegBase(GM_ADDR const * wSegs, GM_ADDR fallback, uint32_t packed, uint32_t shift)
{
    if (wSegs == nullptr) {
        return fallback;
    }
    const uint32_t enc = (packed >> shift) & 0xFFU;
    if (enc >= 1U && enc <= kMaxWeightSegs) {
        return wSegs[enc - 1U];
    }
    return fallback;
}

__aicore__ __attribute__((noinline)) static void CallGemvW4a8Tk1(GM_ADDR x1, GM_ADDR packedX2, GM_ADDR x1Scale,
                                                                 GM_ADDR y, uint32_t m, uint32_t k, uint32_t n)
{
    AscendC::InitSocState();
    set_nd_para(1ULL);
    set_loop3_para(1ULL);
    gemv_m1_burst::RunMultiRowInterleavedInlineScale(x1, packedX2, nullptr, x1Scale, y, m, k, n, 0U);
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ __attribute__((noinline)) static void CallGemvW4a8Tk0(GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale,
                                                                 GM_ADDR x2Scale, GM_ADDR y, uint32_t m, uint32_t k,
                                                                 uint32_t n)
{
    AscendC::InitSocState();
    set_nd_para(1ULL);
    set_loop3_para(1ULL);
    gemv_m1_burst::RunMultiRowContiguousL1Burst(x1, x2, nullptr, x1Scale, x2Scale, y, m, k, n, 0U);
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ __attribute__((noinline)) static void CallQkvConvTk1(GM_ADDR x1, GM_ADDR packedX2, GM_ADDR x1Scale,
                                                                GM_ADDR state, GM_ADDR filter, GM_ADDR y,
                                                                GM_ADDR nextState, uint32_t m, uint32_t selected,
                                                                GM_ADDR zPackedX2 = nullptr, GM_ADDR zOut = nullptr)
{
    AscendC::InitSocState();
    set_nd_para(1ULL);
    set_loop3_para(1ULL);
    qkv_conv_m1_burst::RunMultiRowQkvConvInterleavedInlineScale(x1, packedX2, nullptr, x1Scale, state, filter, y,
                                                                nextState, m, selected, 0U, zPackedX2, zOut);
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ __attribute__((noinline)) static void CallQkvConvTk0(GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Scale,
                                                                GM_ADDR x2Scale, GM_ADDR state, GM_ADDR filter,
                                                                GM_ADDR y, GM_ADDR nextState, uint32_t m,
                                                                uint32_t selected)
{
    AscendC::InitSocState();
    set_nd_para(1ULL);
    set_loop3_para(1ULL);
    qkv_conv_m1_burst::RunMultiRowQkvConvL1Burst(x1, x2, nullptr, x1Scale, x2Scale, state, filter, y, nextState, m,
                                                 selected, 0U);
    AscendC::PipeBarrier<PIPE_ALL>();
}

__aicore__ __attribute__((noinline)) static void CallGdnWyCubeCommit(GM_ADDR qkvOut, GM_ADDR aOut, GM_ADDR bOut,
                                                                     GM_ADDR dtBias, GM_ADDR negA, GM_ADDR stateIn,
                                                                     GM_ADDR seqLen, GM_ADDR commitSlot, GM_ADDR zOut,
                                                                     GM_ADDR outGain, GM_ADDR yA8, GM_ADDR yScale,
                                                                     GM_ADDR stateOut,
                                                                     const GdnRecurrentFusedTiling& cfg)
{
    gdn_wy_cube::RunWyCubeFp16<false, mega_gdn::RunPhase3InUb, false, true>(
        qkvOut, aOut, bOut, dtBias, negA, stateIn, seqLen, commitSlot, zOut, outGain, yA8, yScale, stateOut, cfg);
}

__aicore__ __attribute__((noinline)) static void CallGdnWyCubeSpeculate(GM_ADDR qkvOut, GM_ADDR aOut, GM_ADDR bOut,
                                                                        GM_ADDR dtBias, GM_ADDR negA, GM_ADDR stateIn,
                                                                        GM_ADDR seqLen, GM_ADDR commitSlot,
                                                                        GM_ADDR zOut, GM_ADDR outGain, GM_ADDR yA8,
                                                                        GM_ADDR yScale, GM_ADDR stateOut,
                                                                        const GdnRecurrentFusedTiling& cfg)
{
    gdn_wy_cube::RunWyCubeFp16<false, mega_gdn::RunPhase3InUb, true, false>(
        qkvOut, aOut, bOut, dtBias, negA, stateIn, seqLen, commitSlot, zOut, outGain, yA8, yScale, stateOut, cfg);
}

// Wave 1: Full GDN Layer Megakernel
//   mHC1 -> QKVConv(TK=1) + Fused a/b -> Z(TK=1) -> GDN B2 R2 Defer Commit+Speculate -> O(TK=1)
//   -> mHC2 -> Router+Shared -> Routed MoE W3W3/W3W4/W4W4 -> (optional final residual add)
__aicore__ __attribute__((noinline)) static void RunGdnFullLayerMega(GM_ADDR wSegs[kMaxWeightSegs], GM_ADDR stateGm,
                                                                     const MegaCmdHeader& hdr,
                                                                     const LayerOffsetDesc& desc, bool hasPreResidual,
                                                                     bool applyFinalResidual, uint32_t& hWidePing,
                                                                     int64_t pmu[16], bool doReplay = false,
                                                                     uint32_t gdnRdBank = 0U, uint32_t gdnWrBank = 0U)
{
    const uint32_t live = hdr.liveTokens;
    GM_ADDR wBase = wSegs[desc.weightSeg];
    GM_ADDR moeBase = wSegs[desc.moeSeg];
    const float eps = BitsToFloat(desc.epsBits);
    const float queryScale = BitsToFloat(desc.queryScaleBits);
    const bool enablePmu = (hdr.flags & kFlagEnablePmu) != 0U;
    const uint32_t sMask = (hdr.reserved[0] != 0U) ? hdr.reserved[0] : 0x3FFU;

    const uint64_t hCurOff = (hWidePing == 0U) ? kStActHWideOff : kStActHWideAltOff;
    const uint64_t hNxtOff = (hWidePing == 0U) ? kStActHWideAltOff : kStActHWideOff;
    GM_ADDR hCur = PtrAt(stateGm, hCurOff);
    GM_ADDR hNxt = PtrAt(stateGm, hNxtOff);
    GM_ADDR xNorm = PtrAt(stateGm, kStActXNormOff);
    GM_ADDR xA8 = PtrAt(stateGm, kStActXA8Off);
    GM_ADDR xScale = PtrAt(stateGm, kStActXScaleOff);
    GM_ADDR gates1 = PtrAt(stateGm, kStActGates1Off);
    GM_ADDR gates2 = PtrAt(stateGm, kStActGates2Off);
    // 2-slot zero-copy ping-pong defer buffers: QKVConv & FusedAb write directly to wrDefer (gdnWrBank);
    // Commit reads directly from rdDefer (gdnRdBank), Speculate reads directly from wrDefer -> ZERO SaveDeferTripleGm!
    const uint64_t deferLayerBase = kStGdnDeferRplOff + static_cast<uint64_t>(desc.subLayerIdx) * kStGdnDeferStride;
    const uint64_t rdDeferOff = deferLayerBase + static_cast<uint64_t>(gdnRdBank & 1U) * kStGdnDeferSlotBytes;
    const uint64_t wrDeferOff = deferLayerBase + static_cast<uint64_t>(gdnWrBank & 1U) * kStGdnDeferSlotBytes;
    GM_ADDR deferQkv = PtrAt(stateGm, rdDeferOff + 0ULL);
    GM_ADDR deferA = PtrAt(stateGm, rdDeferOff + 65536ULL);
    GM_ADDR deferB = PtrAt(stateGm, rdDeferOff + 69632ULL);
    GM_ADDR qkvOut = PtrAt(stateGm, wrDeferOff + 0ULL);
    GM_ADDR aOut = PtrAt(stateGm, wrDeferOff + 65536ULL);
    GM_ADDR bOut = PtrAt(stateGm, wrDeferOff + 69632ULL);
    GM_ADDR zOut = PtrAt(stateGm, kStActZOff);
    GM_ADDR gdnYA8 = PtrAt(stateGm, kStActGdnYA8Off);
    GM_ADDR gdnYScale = PtrAt(stateGm, kStActGdnYScaleOff);
    GM_ADDR blkOut = PtrAt(stateGm, kStActBlkOutOff);
    GM_ADDR routerIdx = PtrAt(stateGm, kStActRouterIdxOff);
    GM_ADDR routerWt = PtrAt(stateGm, kStActRouterWtOff);
    GM_ADDR groupCnt = PtrAt(stateGm, kStActGroupCntOff);
    GM_ADDR sharedOut = PtrAt(stateGm, kStActSharedOutOff);
    GM_ADDR sharedGate = PtrAt(stateGm, kStActSharedGateOff);
    GM_ADDR moeOut = PtrAt(stateGm, kStActMoeOutOff);
    GM_ADDR seqLenPtr = PtrAt(stateGm, kStActSeqLenOff);
    GM_ADDR commitSlotPtr = PtrAt(stateGm, kStActCommitSlotOff);
    GM_ADDR expandedX = PtrAt(stateGm, kStActBase + 1638400ULL);
    GM_ADDR expandedScale = PtrAt(stateGm, kStActBase + 1703936ULL);

    // 1) Pre-Attention mHC1 (optionally folds previous layer's MoE residual into h_wide)
    int64_t t0 = enablePmu ? AscendC::GetSystemCycle() : 0;
    if (((sMask & (1U << 0)) != 0U) && desc.mhc1NormOff != 0xFFFFFFFFU && desc.mhc1DownOff != 0xFFFFFFFFU) {
        Qwen4HcTiling mhc1{};
        mhc1.rows = live;
        mhc1.epsilon = eps;
        mhc1.reserved = hasPreResidual ? 0U : 1U; // bit 0: 1=skip residual add; bit 1: 0=emitA8
        GM_ADDR mhc1NormBase = PickTierASegBase(wSegs, wBase, desc.reserved[4], 8U);
        if (desc.mhcFmt == kMhcFmtW8a8Pc) {
            mega_mhc::RunMhcDecodeW8a8(hCur, moeOut, gates2, PtrAt(mhc1NormBase, desc.mhc1NormOff),
                                       PtrAt(wBase, desc.mhc1DownOff), PtrAt(wBase, desc.mhc1UpOff),
                                       PtrAt(wBase, desc.mhc1InjectOff), PtrAt(wBase, desc.mhc1DownScaleOff),
                                       PtrAt(wBase, desc.mhc1UpScaleOff), hNxt, xNorm, gates1, xA8, xScale, mhc1);
        } else {
            mega_mhc::RunMhcDecode(hCur, moeOut, gates2, PtrAt(mhc1NormBase, desc.mhc1NormOff),
                                   PtrAt(wBase, desc.mhc1DownOff), PtrAt(wBase, desc.mhc1UpOff), hNxt, xNorm, gates1,
                                   xA8, xScale, mhc1);
        }
        if (hasPreResidual) {
            hWidePing ^= 1U;
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    int64_t t1 = enablePmu ? AscendC::GetSystemCycle() : 0;
    if (enablePmu) {
        pmu[1] += (t1 - t0);
    }

    GM_ADDR hAfterMhc1 = PtrAt(stateGm, (hWidePing == 0U) ? kStActHWideOff : kStActHWideAltOff);
    GM_ADDR hForMhc2 = PtrAt(stateGm, (hWidePing == 0U) ? kStActHWideAltOff : kStActHWideOff);

    // 2+3) Fused QKV+Conv1d+SiLU + Z_proj (shares aL0/sDiv16/x1Scale + 5-slot zero-cold-start Z prefetch) + Fused a/b
    //      Ping-pong conv banks (kStConvRingOff <-> kStConvSnapOff) synchronized with hdr.gdnBank!
    bool fusedZDone = false;
    {
        const bool skipConvFlip = ((hdr.reserved[1] & (1U << 2)) != 0U);
        const uint64_t convRdBase = (skipConvFlip || hdr.gdnBank == 0U) ? kStConvRingOff : kStConvSnapOff;
        const uint64_t convWrBase = (skipConvFlip || hdr.gdnBank == 0U) ? kStConvSnapOff : kStConvRingOff;
        const uint64_t convOff = static_cast<uint64_t>(desc.subLayerIdx) * kStConvLayerBytes;
        GM_ADDR convState = PtrAt(stateGm, convRdBase + convOff);
        GM_ADDR convNext = PtrAt(stateGm, convWrBase + convOff);
        const bool runQkv = (((sMask & (1U << 1)) != 0U) && desc.attnOff[0] != 0xFFFFFFFFU &&
                             desc.attnOff[1] != 0xFFFFFFFFU);
        const bool runZ = (((sMask & (1U << 3)) != 0U) && desc.attnOff[5] != 0xFFFFFFFFU);
        if (runQkv) {
            const uint32_t safeConvSlot = skipConvFlip ? 0U : ((hdr.committedSlot < 4U) ? hdr.committedSlot : 3U);
            GM_ADDR convWBase = PickTierASegBase(wSegs, wBase, desc.reserved[4], 24U);
            if (desc.attnFmt == kAttnFmtW4a8Tk0 && desc.attnOff[8] != 0xFFFFFFFFU) {
                GM_ADDR qkvWBase = PickTierASegBase(wSegs, wBase, desc.reserved[6], 0U);
                GM_ADDR qkvScBase = PickTierASegBase(wSegs, qkvWBase, desc.reserved[6], 8U);
                CallQkvConvTk0(xA8, PtrAt(qkvWBase, desc.attnOff[0]), xScale, PtrAt(qkvScBase, desc.attnOff[8]),
                               convState, PtrAt(convWBase, desc.attnOff[1]), qkvOut, convNext, live, safeConvSlot);
            } else {
                GM_ADDR qkvWBase = PickTierASegBase(wSegs, wBase, desc.reserved[6], 0U);
                GM_ADDR zWBase = PickTierASegBase(wSegs, wBase, desc.reserved[6], 16U);
                CallQkvConvTk1(xA8, PtrAt(qkvWBase, desc.attnOff[0]), xScale, convState,
                               PtrAt(convWBase, desc.attnOff[1]), qkvOut, convNext, live, safeConvSlot,
                               runZ ? PtrAt(zWBase, desc.attnOff[5]) : nullptr, runZ ? zOut : nullptr);
                fusedZDone = runZ;
            }
        }
        if (((sMask & (1U << 2)) != 0U) && desc.attnOff[2] != 0xFFFFFFFFU) {
            GM_ADDR abWBase = PickTierASegBase(wSegs, wBase, desc.reserved[5], 24U);
            mega_ab::RunFusedAbProjFp16(xNorm, PtrAt(abWBase, desc.attnOff[2]), aOut, bOut, live);
        }
    }
    int64_t t2 = enablePmu ? AscendC::GetSystemCycle() : 0;
    if (enablePmu) {
        pmu[2] += (t2 - t1);
    }

    // 3) Standalone Z projection fallback (always runs for Tier-B TK=0, or when QKVConv is masked off)
    if (!fusedZDone && ((sMask & (1U << 3)) != 0U) && desc.attnOff[5] != 0xFFFFFFFFU) {
        if (desc.attnFmt == kAttnFmtW4a8Tk0 && desc.attnOff[9] != 0xFFFFFFFFU) {
            GM_ADDR zWBase = PickTierASegBase(wSegs, wBase, desc.reserved[6], 16U);
            GM_ADDR zScBase = PickTierASegBase(wSegs, zWBase, desc.reserved[6], 24U);
            CallGemvW4a8Tk0(xA8, PtrAt(zWBase, desc.attnOff[5]), xScale, PtrAt(zScBase, desc.attnOff[9]), zOut, live,
                            2048U, 4096U);
        } else {
            GM_ADDR zWBase = PickTierASegBase(wSegs, wBase, desc.reserved[6], 16U);
            CallGemvW4a8Tk1(xA8, PtrAt(zWBase, desc.attnOff[5]), xScale, zOut, live, 2048U, 4096U);
        }
    }
    int64_t t3 = enablePmu ? AscendC::GetSystemCycle() : 0;
    if (enablePmu) {
        pmu[3] += (t3 - t2);
    }

    // 4) GDN Recurrent B2 R2 Deferred Replay (100% lossless MTP3 rollback for accepted=1..4, ZERO 4-slot write tax!)
    if (((sMask & (1U << 4)) != 0U) && desc.attnOff[3] != 0xFFFFFFFFU && desc.attnOff[4] != 0xFFFFFFFFU &&
        desc.attnOff[6] != 0xFFFFFFFFU) {
        const uint64_t rdBankOff = (gdnRdBank == 0U) ? kStGdnBank0Off : kStGdnBank1Off;
        const uint64_t wrBankOff = (gdnWrBank == 0U) ? kStGdnBank0Off : kStGdnBank1Off;
        const uint64_t layerOff = static_cast<uint64_t>(desc.subLayerIdx) * kStGdnLayerBytes;
        GM_ADDR prevAccPtr = PtrAt(stateGm, kStActPrevAccOff);

        GdnRecurrentFusedTiling gdnCfg{};
        gdnCfg.tokens = live;
        gdnCfg.gateColumns = kGdnGateCols;
        gdnCfg.queryScale = queryScale;
        gdnCfg.epsilon = eps;

        GM_ADDR dtBiasBase = PickTierASegBase(wSegs, wBase, desc.reserved[5], 0U);
        GM_ADDR negABase = PickTierASegBase(wSegs, wBase, desc.reserved[5], 8U);
        GM_ADDR outGainBase = PickTierASegBase(wSegs, wBase, desc.reserved[5], 16U);

        // 4a) Commit previous step's accepted tokens (1..4) onto S_base: rdBank -> wrBank (1R + 1W)
        if (doReplay) {
            CallGdnWyCubeCommit(deferQkv, deferA, deferB, PtrAt(dtBiasBase, desc.attnOff[3]),
                                PtrAt(negABase, desc.attnOff[4]), PtrAt(stateGm, rdBankOff + layerOff), prevAccPtr,
                                commitSlotPtr, zOut, PtrAt(outGainBase, desc.attnOff[6]), gdnYA8, gdnYScale,
                                PtrAt(stateGm, wrBankOff + layerOff), gdnCfg);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        // 4b) Speculate current live tokens read-only on wrBank (hot in SLC, 1R + 0W!) -> y_a8 / y_scale
        CallGdnWyCubeSpeculate(qkvOut, aOut, bOut, PtrAt(dtBiasBase, desc.attnOff[3]), PtrAt(negABase, desc.attnOff[4]),
                               PtrAt(stateGm, wrBankOff + layerOff), seqLenPtr, commitSlotPtr, zOut,
                               PtrAt(outGainBase, desc.attnOff[6]), gdnYA8, gdnYScale,
                               PtrAt(stateGm, wrBankOff + layerOff), gdnCfg);
        set_nd_para(1ULL);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    int64_t t4 = enablePmu ? AscendC::GetSystemCycle() : 0;
    if (enablePmu) {
        pmu[4] += (t4 - t3);
    }

    // 5) O projection (W4A8 TK=1 or zero-copy TK=0: [live, 4096] x [4096, 2048])
    if (((sMask & (1U << 5)) != 0U) && desc.attnOff[7] != 0xFFFFFFFFU) {
        if (desc.attnFmt == kAttnFmtW4a8Tk0 && desc.attnOff[10] != 0xFFFFFFFFU) {
            GM_ADDR oWBase = PickTierASegBase(wSegs, wBase, desc.reserved[7], 0U);
            GM_ADDR oScBase = PickTierASegBase(wSegs, oWBase, desc.reserved[7], 8U);
            CallGemvW4a8Tk0(gdnYA8, PtrAt(oWBase, desc.attnOff[7]), gdnYScale, PtrAt(oScBase, desc.attnOff[10]), blkOut,
                            live, 4096U, 2048U);
        } else {
            GM_ADDR oWBase = PickTierASegBase(wSegs, wBase, desc.reserved[7], 0U);
            CallGemvW4a8Tk1(gdnYA8, PtrAt(oWBase, desc.attnOff[7]), gdnYScale, blkOut, live, 4096U, 2048U);
        }
    }
    int64_t t5 = enablePmu ? AscendC::GetSystemCycle() : 0;
    if (enablePmu) {
        pmu[5] += (t5 - t4);
    }

    // 6) Post-Attention / Pre-MoE mHC2 (folds blkOut * gates1 into h_wide, emits xNorm + xA8 + gates2)
    if (((sMask & (1U << 6)) != 0U) && desc.mhc2NormOff != 0xFFFFFFFFU && desc.mhc2DownOff != 0xFFFFFFFFU) {
        Qwen4HcTiling mhc2{};
        mhc2.rows = live;
        mhc2.epsilon = eps;
        mhc2.reserved = 0U; // hasResidual=true, emitA8=true
        GM_ADDR mhc2NormBase = PickTierASegBase(wSegs, wBase, desc.reserved[4], 16U);
        if (desc.mhcFmt == kMhcFmtW8a8Pc) {
            mega_mhc::RunMhcDecodeW8a8(hAfterMhc1, blkOut, gates1, PtrAt(mhc2NormBase, desc.mhc2NormOff),
                                       PtrAt(wBase, desc.mhc2DownOff), PtrAt(wBase, desc.mhc2UpOff),
                                       PtrAt(wBase, desc.mhc2InjectOff), PtrAt(wBase, desc.mhc2DownScaleOff),
                                       PtrAt(wBase, desc.mhc2UpScaleOff), hForMhc2, xNorm, gates2, xA8, xScale, mhc2);
        } else {
            mega_mhc::RunMhcDecode(hAfterMhc1, blkOut, gates1, PtrAt(mhc2NormBase, desc.mhc2NormOff),
                                   PtrAt(wBase, desc.mhc2DownOff), PtrAt(wBase, desc.mhc2UpOff), hForMhc2, xNorm,
                                   gates2, xA8, xScale, mhc2);
        }
        hWidePing ^= 1U;
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    int64_t t6 = enablePmu ? AscendC::GetSystemCycle() : 0;
    if (enablePmu) {
        pmu[1] += (t6 - t5);
    }

    // 7) Router + Shared Expert SwiGLU
    if (((sMask & (1U << 7)) != 0U) && desc.routerWOff != 0xFFFFFFFFU && desc.sharedGateUpOff != 0xFFFFFFFFU &&
        desc.sharedDownOff != 0xFFFFFFFFU) {
        MoeRouterDispatchSharedDecodeTiling rCfg{};
        rCfg.rows = live;
        rCfg.applySharedSigmoid = 1U;
        GM_ADDR routerBase = PickTierASegBase(wSegs, wBase, desc.reserved[3], 0U);
        GM_ADDR shGateWBase = PickTierASegBase(wSegs, wBase, desc.reserved[3], 8U);
        GM_ADDR shGateNzBase = PickTierASegBase(wSegs, wBase, desc.reserved[3], 16U);
        GM_ADDR shUpNzBase = PickTierASegBase(wSegs, wBase, desc.reserved[3], 24U);
        GM_ADDR shDownNzBase = PickTierASegBase(wSegs, wBase, desc.reserved[4], 0U);
        mega_router::RunRouterShared(xNorm, PtrAt(routerBase, desc.routerWOff), PtrAt(shGateWBase, desc.sharedGateWOff),
                                     PtrAt(shGateNzBase, desc.sharedGateUpOff),
                                     PtrAt(shUpNzBase, desc.sharedGateUpScaleOff),
                                     PtrAt(shDownNzBase, desc.sharedDownOff), routerWt, sharedGate, expandedX,
                                     routerIdx, groupCnt, expandedScale, sharedOut, rCfg);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
    int64_t t7 = enablePmu ? AscendC::GetSystemCycle() : 0;
    if (enablePmu) {
        pmu[6] += (t7 - t6);
    }

    // 8) Routed MoE (W3W3_G64 / W3W4_G64 / W4W4_G64 switched by desc.moeFmt)
    if (((sMask & (1U << 8)) != 0U) && desc.moeGateWLoOff != 0xFFFFFFFFU && desc.routerWOff != 0xFFFFFFFFU) {
        MoeExpertSwigluDownW3w4g64Tiling mCfg{};
        mCfg.rows = live * 8U;
        mCfg.k = 2048U;
        mCfg.n = 1024U;
        mCfg.experts = (desc.residentExperts > 0U) ? desc.residentExperts : 256U;
        mCfg.combineTokens = live;
        mCfg.reserved = 0U;
        mega_moe::RunMoeW3w4g64(mCfg, desc.moeFmt, expandedX, PtrAt(moeBase, desc.moeGateWLoOff),
                                PtrAt(moeBase, desc.moeGateWHiOff), PtrAt(moeBase, desc.moeGateScaleOff), expandedScale,
                                groupCnt, PtrAt(moeBase, desc.moeDownWLoOff), PtrAt(moeBase, desc.moeDownWHiOff),
                                PtrAt(moeBase, desc.moeDownScaleOff), routerIdx, routerWt, sharedOut, sharedGate,
                                nullptr, moeOut);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    }
    int64_t t8 = enablePmu ? AscendC::GetSystemCycle() : 0;
    if (enablePmu) {
        pmu[7] += (t8 - t7);
    }

    // 9) Optional Final Residual Add (for Wave 1 single-layer dump or end of layer loop)
    if (applyFinalResidual && ((sMask & (1U << 9)) != 0U)) {
        GM_ADDR hNow = PtrAt(stateGm, (hWidePing == 0U) ? kStActHWideOff : kStActHWideAltOff);
        GM_ADDR hDst = PtrAt(stateGm, (hWidePing == 0U) ? kStActHWideAltOff : kStActHWideOff);
        mega_ab::RunFinalResidualAdd(hNow, moeOut, gates2, hDst, live);
        hWidePing ^= 1U;
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

} // namespace qwen4_mega
