// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "moe_router_shared_swiglu_tiling.h"

#include <cce_aicore_intrinsics.h>
#include <cstdint>

using namespace AscendC;

namespace {
namespace Reg = MicroAPI;

constexpr uint32_t kMaxRows = 8192U;
constexpr uint32_t kK = 2048U;
constexpr uint32_t kMT128 = 128U;
constexpr uint32_t kMT96 = 96U;
constexpr uint32_t kMT64 = 64U;
constexpr uint32_t kMSuper192 = 192U;
constexpr uint32_t kNT = 128U;
constexpr uint32_t kNTLast = 144U;
constexpr uint32_t kDownNT = 256U;
constexpr uint32_t kDownPanels = kK / kDownNT; // 8
constexpr uint32_t kKL1A = 256U;
constexpr uint32_t kKAChunks = kK / kKL1A; // 8
constexpr uint32_t kKSub = 64U;
constexpr uint32_t kKSub128 = 128U;
constexpr uint32_t kKStepsP0 = kK / kKSub;     // 32
constexpr uint32_t kKSteps128 = kK / kKSub128; // 16
constexpr uint32_t kMid = 512U;
constexpr uint32_t kKStepsDown = kMid / kKSub; // 8
constexpr uint32_t kPanelsP0 = 10U;
constexpr uint32_t kExperts = 256U;
constexpr uint32_t kGateCols = 16U;
constexpr uint32_t kSelected = 8U;
constexpr uint32_t kVecW = 64U;
constexpr uint32_t kChunk32 = 32U;

// L1 byte offsets (1024 KiB total):
//   MT=192 mode: aL1 [0..768 KiB], actL1 [768..960 KiB], bP0L1 [960..1024 KiB]; Phase B: bDownL1 [0..512 KiB]
//   S=2 (M=256): aL1 [0..512 KiB], bP0L1 [512..576 KiB], actL1 [768..1024 KiB]; Phase B: bDownL1 [0..512 KiB]
constexpr uint32_t kOffAL1 = 0U;
constexpr uint32_t kOffBDownL1 = 0U;
constexpr uint32_t kOffBP0L1S2 = 512U * 1024U;
constexpr uint32_t kOffActL1 = 768U * 1024U;
constexpr uint32_t kOffBP0L1_192 = 960U * 1024U;

constexpr uint32_t kBP0SlotElems = 16384U;    // 32 KiB per slot (2 slots = 64 KiB; holds full K=128 x N=128!)
constexpr uint32_t kBDownSlotElems = 131072U; // 256 KiB per slot (512 x 256 half)
constexpr uint32_t kL0ASlotElems = 16384U;    // 32 KiB per slot (sub0: 16 KiB + sub1: 16 KiB; 2 slots = 64 KiB)
constexpr uint32_t kL0BSlotElems = 16384U;    // 32 KiB per slot (64 x 256 half; 2 slots = 64 KiB)
constexpr uint32_t kL0CSlotElems = 32768U;    // 64 KiB per slot (128 x 256 half; 2 slots = 128 KiB)
constexpr uint32_t kL0CSub1OffP0 = 18432U;    // 128 x 144 = 36 KiB offset for sub1 (64 x 144 = 18 KiB) in P0

constexpr uint64_t kDecodeNzK64Stride = 32ULL * 64ULL * 16ULL;
constexpr uint64_t kDecodeNzN16Stride = 64ULL * 16ULL;

constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2);

constexpr Reg::CastTrait kWiden{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                RoundMode::CAST_NONE};
constexpr Reg::CastTrait kNarrow{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::CAST_RINT};

// Compile-time immediate flag helpers (0 register-form WAIT_FLAG!).
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv01(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else {
        set_flag(Src, Dst, EVENT_ID1);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv01(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else {
        wait_flag(Src, Dst, EVENT_ID1);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv34(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID3);
    } else {
        set_flag(Src, Dst, EVENT_ID4);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv34(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID3);
    } else {
        wait_flag(Src, Dst, EVENT_ID4);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv56(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID5);
    } else {
        set_flag(Src, Dst, EVENT_ID6);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv56(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID5);
    } else {
        wait_flag(Src, Dst, EVENT_ID6);
    }
}

struct AsyncPipeState {
    bool inBusy[2] = {false, false};  // PIPE_V -> PIPE_FIX on EVENT_ID6/7 (guards inBuf0/1 = r0Ub/r1Ub)
    bool outBusy[2] = {false, false}; // PIPE_MTE3 -> PIPE_V on EVENT_ID0/1 (guards oSlot 0/1)
    bool actL1Pending = false;        // PIPE_MTE3 -> PIPE_MTE1 on EVENT_ID7 (set at p=7, waited at Phase B)
    bool actL1InUse = false;          // PIPE_MTE1 -> PIPE_MTE3 on EVENT_ID7 (set at Phase B end, waited at next p=0)
    bool bDown0Prefetched = false;    // True if Phase A p=9 prefetched bDownL1[0] on MTE2_MTE1 EVENT_ID7
    bool aNextPartial = false;        // True if Phase B prefetched next sub0[ka=0..4] & sub1[ka=3..7] on EVENT_ID7
    uint32_t outSeq = 0U;
    uint32_t routerMBase = 0U;
    uint32_t routerNextChunk = 0U;
    uint32_t routerPendingChunks = 0U;
};

__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

__aicore__ inline void PrefetchAChunk(LocalTensor<half> aSlot, GlobalTensor<half>& aGm, uint32_t m0, uint32_t mRows,
                                      uint32_t k0)
{
    Nd2NzParams ndA{};
    ndA.ndNum = 1U;
    ndA.nValue = static_cast<uint16_t>(mRows);
    ndA.dValue = static_cast<uint16_t>(kKL1A);
    ndA.srcNdMatrixStride = 0U;
    ndA.srcDValue = static_cast<uint16_t>(kK);
    ndA.dstNzC0Stride = static_cast<uint16_t>(mRows);
    ndA.dstNzNStride = 1U;
    ndA.dstNzMatrixStride = 0U;
    DataCopy(aSlot, aGm[static_cast<uint64_t>(m0) * kK + k0], ndA);
}

// Reordered Phase A B-task decoder (176 tasks vs 320 baseline: K=128 full-slot loads for p != 7!):
//   t =   0..111: panel = t / 16 (0..6), kb = t % 16 (0..15) -> loads K=128 (32 KiB full slot!)
//   t = 112..143: panel = 7,             kc = t - 112 (0..31)-> loads K=64  (18 KiB)
//   t = 144..175: panel = 8 + (t-144)/16,kb = (t-144) % 16   -> loads K=128 router_w (32 KiB full slot!)
constexpr uint32_t kTotalBTasksP0 = 176U;

__aicore__ inline void PrefetchBTask(LocalTensor<half> bSlot, GlobalTensor<half>& routerWGm,
                                     GlobalTensor<half>& sharedGateWGm, GlobalTensor<half>& sharedUpWGm,
                                     GlobalTensor<half>& sharedGateLogitWGm, uint32_t task)
{
    if (task < 112U) {
        const uint32_t panel = task >> 4U;
        const uint32_t kcBase = (task & 15U) << 1U;
        const uint64_t srcOff = static_cast<uint64_t>(kcBase) * kDecodeNzK64Stride +
                                static_cast<uint64_t>(panel * 4U) * kDecodeNzN16Stride;
        const DataCopyParams cp{2U, 256U, 1792U, 256U};
        DataCopy(bSlot[0U], sharedGateWGm[srcOff], cp);
        DataCopy(bSlot[4096U], sharedUpWGm[srcOff], cp);
    } else if (task < 144U) {
        const uint32_t kc = task - 112U;
        const uint64_t srcOff = static_cast<uint64_t>(kc) * kDecodeNzK64Stride +
                                static_cast<uint64_t>(7U * 4U) * kDecodeNzN16Stride;
        DataCopy(bSlot[0U], sharedGateWGm[srcOff], 4096U);
        DataCopy(bSlot[4096U], sharedUpWGm[srcOff], 4096U);
        DataCopy(bSlot[8192U], sharedGateLogitWGm[static_cast<uint64_t>(kc) * kKSub * kGateCols], 1024U);
    } else {
        const uint32_t rTask = task - 144U;
        const uint32_t rPanel = rTask >> 4U;
        const uint32_t kb = rTask & 15U;
        Nd2NzParams ndB{};
        ndB.ndNum = 1U;
        ndB.nValue = static_cast<uint16_t>(kKSub128);
        ndB.dValue = static_cast<uint16_t>(kNT);
        ndB.srcNdMatrixStride = 0U;
        ndB.srcDValue = static_cast<uint16_t>(kExperts);
        ndB.dstNzC0Stride = static_cast<uint16_t>(kKSub128);
        ndB.dstNzNStride = 1U;
        ndB.dstNzMatrixStride = 0U;
        const uint64_t srcOff = static_cast<uint64_t>(kb) * kKSub128 * kExperts + static_cast<uint64_t>(rPanel) * kNT;
        DataCopy(bSlot, routerWGm[srcOff], ndB);
    }
}

__aicore__ inline void LoadLeft64(LocalTensor<half> aL0, LocalTensor<half> aL1Slice, uint32_t mRows)
{
    const LoadData2DParams ld{0U, static_cast<uint8_t>(mRows / 16U), 1U, 0U, 3U, false, 0U};
#pragma unroll 4
    for (uint32_t kf = 0U; kf < 4U; ++kf) {
        LoadData(aL0[kf * 256U], aL1Slice[kf * mRows * 16U], ld);
    }
}

__aicore__ inline void LoadBSub64P0(LocalTensor<half> bL0, LocalTensor<half> bL1Slot, uint32_t curN)
{
    LoadData2dTransposeParams pb{};
    pb.repeatTimes = static_cast<uint8_t>(curN / 16U);
    pb.srcStride = 4U; // 64 / 16
    pb.dstGap = 0U;
    pb.dstFracGap = 0U;
    pb.addrMode = 0U;
#pragma unroll 4
    for (uint32_t kf = 0U; kf < 4U; ++kf) {
        LoadDataWithTranspose(bL0[kf * curN * 16U], bL1Slot[kf * 256U], pb);
    }
}

__aicore__ inline void LoadBSub64Router128(LocalTensor<half> bL0, LocalTensor<half> bL1Slot, uint32_t kLoc)
{
    LoadData2dTransposeParams pb{};
    pb.repeatTimes = 8U; // 128 / 16
    pb.srcStride = 8U;   // 128 / 16 (dstNzC0Stride = 128)
    pb.dstGap = 0U;
    pb.dstFracGap = 0U;
    pb.addrMode = 0U;
#pragma unroll 4
    for (uint32_t kf = 0U; kf < 4U; ++kf) {
        LoadDataWithTranspose(bL0[kf * kNT * 16U], bL1Slot[(kLoc * 4U + kf) * 256U], pb);
    }
}

__aicore__ inline void PrefetchDownBPanel(LocalTensor<half> bSlot, GlobalTensor<half>& downWGm, uint32_t n0)
{
    const DataCopyParams cp{32U, 256U, 1792U, 0U};
    DataCopy(bSlot, downWGm[static_cast<uint64_t>(n0) * 16U], cp);
}

__aicore__ inline void LoadDownBSub64(LocalTensor<half> bL0, LocalTensor<half> bL1Panel, uint32_t kStep)
{
    LoadData2dTransposeParams pb{};
    pb.repeatTimes = 64U;
    pb.srcStride = 1U;
    pb.dstGap = 0U;
    pb.dstFracGap = 0U;
    pb.addrMode = 0U;
    LoadDataWithTranspose(bL0, bL1Panel[kStep * 16384U], pb);
}

__simd_vf__ inline void RouterChunk32FastVF(__ubuf__ half* r0Rows, __ubuf__ half* r1Rows, __ubuf__ half* priorityH,
                                            __ubuf__ float* outIdxF, __ubuf__ float* outProbF, __ubuf__ float* tmpScore,
                                            __ubuf__ float* tmpIdx)
{
    auto hm = Reg::CreateMask<half>();
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    auto mask8 = Reg::CreateMask<float, Reg::MaskPattern::VL8>();

    Reg::RegTensor<half> iaH, ibH, zeroH, deadH;
    Reg::DataCopy(iaH, priorityH);
    Reg::DataCopy(ibH, priorityH + 128U);
    Reg::Duplicate(zeroH, static_cast<half>(0.0f), hm);
    Reg::Duplicate(deadH, static_cast<half>(-__builtin_inff()), hm);

    for (uint32_t r = 0U; r < kChunk32; ++r) {
        __ubuf__ half* p0 = r0Rows + r * kNT;
        __ubuf__ half* p1 = r1Rows + r * kNT;

        Reg::RegTensor<half> aH, bH, bestH, redH, brcH, paH, pbH;
        Reg::MaskReg t0, t1;
        Reg::RegTensor<float> redF, idxF;

        Reg::DataCopy(aH, p0);
        Reg::DataCopy(bH, p1);

        for (uint32_t rank = 0U; rank < kSelected; ++rank) {
            Reg::Max(bestH, aH, bH, hm);
            Reg::ReduceMax(redH, bestH, hm);
            Reg::Cast<float, half, kWiden>(redF, redH, first);
            Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tmpScore + rank, redF, first);
            Reg::Duplicate<half, Reg::HighLowPart::LOWEST>(brcH, redH, hm);

            Reg::Compare<half, CMPMODE::EQ>(t0, aH, brcH, hm);
            Reg::Compare<half, CMPMODE::EQ>(t1, bH, brcH, hm);
            Reg::Select(paH, iaH, zeroH, t0);
            Reg::Select(pbH, ibH, zeroH, t1);
            Reg::Max(bestH, paH, pbH, hm);
            Reg::ReduceMax(redH, bestH, hm);
            Reg::Duplicate<half, Reg::HighLowPart::LOWEST>(brcH, redH, hm);

            Reg::Compare<half, CMPMODE::EQ>(t0, iaH, brcH, hm);
            Reg::Compare<half, CMPMODE::EQ>(t1, ibH, brcH, hm);
            Reg::Select(aH, deadH, aH, t0);
            Reg::Select(bH, deadH, bH, t1);

            Reg::Cast<float, half, kWiden>(idxF, redH, first);
            Reg::Muls(idxF, idxF, -1.0f, first);
            Reg::Adds(idxF, idxF, 256.0f, first);
            Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tmpIdx + rank, idxF, first);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

        Reg::RegTensor<float> top, maxBrc, topSum, sumBrc, topIds;
        Reg::LoadAlign(top, tmpScore);
        Reg::LoadAlign(topIds, tmpIdx);
        Reg::Duplicate<float>(maxBrc, top, mask8);
        Reg::Sub(top, top, maxBrc, mask8);
        Reg::Exp(top, top, mask8);
        Reg::ReduceSum(topSum, top, mask8);
        Reg::Duplicate<float>(sumBrc, topSum, mask8);
        Reg::Div(top, top, sumBrc, mask8);
        Reg::StoreAlign(outProbF + r * kSelected, top, mask8);
        Reg::StoreAlign(outIdxF + r * kSelected, topIds, mask8);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void SiluMulChunk32VF(__ubuf__ half* inRows, __ubuf__ half* outAct)
{
    auto all = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    for (uint32_t r = 0U; r < kChunk32; r += 2U) {
        __ubuf__ half* row0 = inRows + r * kNT;
        __ubuf__ half* row1 = inRows + (r + 1U) * kNT;
        Reg::RegTensor<half> gh0, gh1, uh0, uh1;
        Reg::RegTensor<float> gf0, gf1, den0, den1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(gh0, row0);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(gh1, row1);
        Reg::Cast<float, half, kWiden>(gf0, gh0, all);
        Reg::Cast<float, half, kWiden>(gf1, gh1, all);
        Reg::Neg(den0, gf0, all);
        Reg::Neg(den1, gf1, all);
        Reg::Mins(den0, den0, 80.0f, all);
        Reg::Mins(den1, den1, 80.0f, all);
        Reg::Exp(den0, den0, all);
        Reg::Exp(den1, den1, all);
        Reg::Adds(den0, den0, 1.0f, all);
        Reg::Adds(den1, den1, 1.0f, all);
        Reg::Div(gf0, gf0, den0, all);
        Reg::Div(gf1, gf1, den1, all);
        Reg::Cast<half, float, kNarrow>(gh0, gf0, all);
        Reg::Cast<half, float, kNarrow>(gh1, gf1, all);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(uh0, row0 + kVecW);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(uh1, row1 + kVecW);
        Reg::Mul(gh0, gh0, uh0, allH);
        Reg::Mul(gh1, gh1, uh1, allH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outAct + r * kVecW, gh0, all);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outAct + (r + 1U) * kVecW, gh1, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void SiluMulAndSgChunk32VF(__ubuf__ half* inRows144, __ubuf__ half* outAct, __ubuf__ half* outSg,
                                              __ubuf__ float* tmpSgBuf)
{
    auto all = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    auto mask32 = Reg::CreateMask<float, Reg::MaskPattern::VL32>();
    Reg::RegTensor<float> onesF;
    Reg::Duplicate(onesF, 1.0f, all);

    for (uint32_t r = 0U; r < kChunk32; r += 2U) {
        __ubuf__ half* row0 = inRows144 + r * kNTLast;
        __ubuf__ half* row1 = inRows144 + (r + 1U) * kNTLast;
        Reg::RegTensor<half> gh0, gh1, uh0, uh1, sgH0, sgH1;
        Reg::RegTensor<float> gf0, gf1, den0, den1, sgF0, sgF1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(gh0, row0);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(gh1, row1);
        Reg::Cast<float, half, kWiden>(gf0, gh0, all);
        Reg::Cast<float, half, kWiden>(gf1, gh1, all);
        Reg::Neg(den0, gf0, all);
        Reg::Neg(den1, gf1, all);
        Reg::Mins(den0, den0, 80.0f, all);
        Reg::Mins(den1, den1, 80.0f, all);
        Reg::Exp(den0, den0, all);
        Reg::Exp(den1, den1, all);
        Reg::Adds(den0, den0, 1.0f, all);
        Reg::Adds(den1, den1, 1.0f, all);
        Reg::Div(gf0, gf0, den0, all);
        Reg::Div(gf1, gf1, den1, all);
        Reg::Cast<half, float, kNarrow>(gh0, gf0, all);
        Reg::Cast<half, float, kNarrow>(gh1, gf1, all);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(uh0, row0 + kVecW);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(uh1, row1 + kVecW);
        Reg::Mul(gh0, gh0, uh0, allH);
        Reg::Mul(gh1, gh1, uh1, allH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outAct + r * kVecW, gh0, all);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outAct + (r + 1U) * kVecW, gh1, all);

        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(sgH0, row0 + 128U);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(sgH1, row1 + 128U);
        Reg::Cast<float, half, kWiden>(sgF0, sgH0, first);
        Reg::Cast<float, half, kWiden>(sgF1, sgH1, first);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tmpSgBuf + r, sgF0, first);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(tmpSgBuf + r + 1U, sgF1, first);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::RegTensor<float> sgV;
    Reg::RegTensor<half> sgOutH;
    Reg::LoadAlign(sgV, tmpSgBuf);
    Reg::Neg(sgV, sgV, mask32);
    Reg::Mins(sgV, sgV, 80.0f, mask32);
    Reg::Exp(sgV, sgV, mask32);
    Reg::Adds(sgV, sgV, 1.0f, mask32);
    Reg::Div(sgV, onesF, sgV, mask32);
    Reg::Cast<half, float, kNarrow>(sgOutH, sgV, mask32);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outSg, sgOutH, mask32);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__aicore__ inline void CopyL0CToUb(LocalTensor<half> dstUb, LocalTensor<half> srcL0C, uint32_t mRows, uint32_t curN)
{
    const uint64_t geom = (static_cast<uint64_t>(curN) << 32) | (static_cast<uint64_t>(mRows) << 16) |
                          (static_cast<uint64_t>(curN) << 4);
    const uint64_t conv = (kNoQuantNz2Nd << 32) | static_cast<uint64_t>(mRows);
    copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(dstUb.GetPhyAddr()),
                         reinterpret_cast<__cc__ half*>(srcL0C.GetPhyAddr()), geom, conv);
}

// Direct Kirin X90 L0C -> GM Row-Major Fixpipe (0 BAR.F!).
__aicore__ inline void CopyL0CToGmDirect(GlobalTensor<half> dstGm, LocalTensor<half> srcL0C, uint32_t validRows,
                                         uint32_t srcM, uint32_t nSize, uint32_t dstStride)
{
    copy_matrix_cc_to_gm(
        const_cast<__gm__ half*>(dstGm.GetPhyAddr()), reinterpret_cast<__cc__ half*>(srcL0C.GetPhyAddr()), 0U,
        static_cast<uint16_t>(nSize), static_cast<uint16_t>(validRows), dstStride, static_cast<uint16_t>(srcM), 0U, 0U,
        static_cast<uint64_t>(QuantMode_t::NoQuant), 0U, false, true, static_cast<uint64_t>(QuantMode_post::NoConv), 0U,
        false, false, 0U, false, false, false, false);
}

__aicore__ inline void EmitRouterChunk(AsyncPipeState& st, uint32_t chunkIdx, uint32_t mBase, LocalTensor<half> ubH,
                                       LocalTensor<float> ubF, LocalTensor<int32_t> ubI, GlobalTensor<int32_t>& idGm,
                                       GlobalTensor<half>& prGm)
{
    auto r0Ub = ubH[0U];
    auto r1Ub = ubH[27648U];
    auto idUb0 = ubI[27648U];
    auto prUb0 = ubH[55808U];
    auto idUb1 = ubI[28672U];
    auto prUb1 = ubH[57856U];
    auto orderUbH = ubH[59392U];
    auto idxFUb = ubF[29952U];
    auto prFUb = ubF[30208U];
    auto tmpScUb = ubF[30464U];
    auto tmpIdxUb = ubF[30528U];

    __ubuf__ half* orderHPtr = reinterpret_cast<__ubuf__ half*>(orderUbH.GetPhyAddr());
    __ubuf__ float* idxFPtr = reinterpret_cast<__ubuf__ float*>(idxFUb.GetPhyAddr());
    __ubuf__ float* prFPtr = reinterpret_cast<__ubuf__ float*>(prFUb.GetPhyAddr());
    __ubuf__ float* tmpScPtr = reinterpret_cast<__ubuf__ float*>(tmpScUb.GetPhyAddr());
    __ubuf__ float* tmpIdxPtr = reinterpret_cast<__ubuf__ float*>(tmpIdxUb.GetPhyAddr());

    const uint32_t oSlot = st.outSeq & 1U;
    auto curIdUb = (oSlot != 0U) ? idUb1 : idUb0;
    auto curPrUb = (oSlot != 0U) ? prUb1 : prUb0;
    if (st.outBusy[oSlot]) {
        WaitEv01<PIPE_MTE3, PIPE_V>(oSlot);
        st.outBusy[oSlot] = false;
    }
    const uint32_t rOff = (chunkIdx * kChunk32) * kNT;
    const uint32_t rGlobal = mBase + chunkIdx * kChunk32;
    VF_CALL<RouterChunk32FastVF>(reinterpret_cast<__ubuf__ half*>(r0Ub[rOff].GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ half*>(r1Ub[rOff].GetPhyAddr()), orderHPtr, idxFPtr, prFPtr,
                                 tmpScPtr, tmpIdxPtr);
    PipeBarrier<PIPE_V>();
    Cast(curIdUb, idxFUb, RoundMode::CAST_TRUNC, kChunk32 * kSelected);
    Cast(curPrUb, prFUb, RoundMode::CAST_RINT, kChunk32 * kSelected);
    SetEv01<PIPE_V, PIPE_MTE3>(oSlot);
    WaitEv01<PIPE_V, PIPE_MTE3>(oSlot);
    DataCopy(idGm[static_cast<uint64_t>(rGlobal) * kSelected], curIdUb, kChunk32 * kSelected);
    DataCopy(prGm[static_cast<uint64_t>(rGlobal) * kSelected], curPrUb, kChunk32 * kSelected);
    SetEv01<PIPE_MTE3, PIPE_V>(oSlot);
    st.outBusy[oSlot] = true;
    ++st.outSeq;
}

// Phase A (aL1-pinned M_super=192: 95.2% FP16 Cube peak on silicon + K=128 full-slot B loads + 0 regWAIT!):
__aicore__ inline void RunPhaseA_P0(AsyncPipeState& st, uint32_t mBase, uint32_t sub0Rows, uint32_t sub1Rows,
                                    bool signalActL1Done, bool prefetchDown0, bool deferRouter, uint32_t downFirstN0,
                                    LocalTensor<half> aL1, LocalTensor<half> bP0L1, LocalTensor<half> actL1Dst,
                                    LocalTensor<half> bDownL1, LocalTensor<half> l0A, LocalTensor<half> l0B,
                                    LocalTensor<half> l0C, LocalTensor<half> ubH, LocalTensor<float> ubF,
                                    LocalTensor<int32_t> ubI, GlobalTensor<half>& aGm, GlobalTensor<half>& routerWGm,
                                    GlobalTensor<half>& sharedGateWGm, GlobalTensor<half>& sharedUpWGm,
                                    GlobalTensor<half>& sharedGateLogitWGm, GlobalTensor<half>& sharedDownWGm,
                                    GlobalTensor<int32_t>& idGm, GlobalTensor<half>& prGm, GlobalTensor<half>& sgGm)
{
    auto inBuf0 = ubH[0U];
    auto inBuf1 = ubH[27648U];
    auto r0Ub = ubH[0U];
    auto r1Ub = ubH[27648U];
    auto actUb0 = ubH[55296U];  // 108 KiB
    auto actUb1 = ubH[57344U];  // 112 KiB
    auto tmpSgUb = ubF[30464U]; // 119 KiB
    auto sgUb0 = ubH[61440U];   // 120.000 KiB
    auto sgUb1 = ubH[61504U];   // 120.125 KiB
    __ubuf__ float* tmpSgPtr = reinterpret_cast<__ubuf__ float*>(tmpSgUb.GetPhyAddr());

    auto aSub0L1 = aL1[0U];
    auto aSub1L1 = aL1[sub0Rows * kK];

    const bool needEv6 = (sub0Rows == kMT128) || (sub0Rows == kMT96);
    if (st.aNextPartial) {
        if (sub0Rows == kMT96) {
            for (uint32_t ka = 0U; ka < 3U; ++ka) {
                PrefetchAChunk(aSub1L1[ka * sub1Rows * kKL1A], aGm, mBase + sub0Rows, sub1Rows, ka * kKL1A);
            }
            for (uint32_t ka = 5U; ka < kKAChunks; ++ka) {
                PrefetchAChunk(aSub0L1[ka * sub0Rows * kKL1A], aGm, mBase, sub0Rows, ka * kKL1A);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        } else if (sub0Rows == kMT128) {
            for (uint32_t ka = 4U; ka < kKAChunks; ++ka) {
                PrefetchAChunk(aSub0L1[ka * sub0Rows * kKL1A], aGm, mBase, sub0Rows, ka * kKL1A);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        }
    } else {
        for (uint32_t ka = 0U; ka < kKAChunks; ++ka) {
            PrefetchAChunk(aSub0L1[ka * sub0Rows * kKL1A], aGm, mBase, sub0Rows, ka * kKL1A);
        }
        if (sub1Rows > 0U) {
            for (uint32_t ka = 0U; ka < kKAChunks; ++ka) {
                PrefetchAChunk(aSub1L1[ka * sub1Rows * kKL1A], aGm, mBase + sub0Rows, sub1Rows, ka * kKL1A);
            }
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    }

    // Prime B tasks 0 & 1 (each K=128 = 32 KiB full slot!).
    PrefetchBTask(bP0L1[0U], routerWGm, sharedGateWGm, sharedUpWGm, sharedGateLogitWGm, 0U);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    PrefetchBTask(bP0L1[kBP0SlotElems], routerWGm, sharedGateWGm, sharedUpWGm, sharedGateLogitWGm, 1U);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    if (st.aNextPartial) {
        if (needEv6) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        }
        st.aNextPartial = false;
    }

    const uint32_t totalRows = sub0Rows + sub1Rows;
    const uint32_t totalChunks = totalRows / kChunk32;
    const uint32_t sub0Chunks = sub0Rows / kChunk32;
    const DataCopyParams cpActL1{kChunk32, 1U, 3U, 0U};

    uint32_t l0Step = 0U;
    uint32_t bTask = 0U;
    bool l0Used[2] = {false, false};
    bool cBusy[2] = {false, false};

    for (uint32_t p = 0U; p < kPanelsP0; ++p) {
        const uint32_t curN = (p == 7U) ? kNTLast : kNT;
        const uint32_t nTasks = (p == 7U) ? kKStepsP0 : kKSteps128;
        const uint32_t kLocsPerTask = (p == 7U) ? 1U : 2U;
        const uint32_t cSlot = p & 1U;
        auto curL0C0 = l0C[cSlot * kL0CSlotElems];
        auto curL0C1 = l0C[cSlot * kL0CSlotElems + kL0CSub1OffP0];

        if (cBusy[cSlot]) {
            WaitEv56<PIPE_FIX, PIPE_M>(cSlot);
            cBusy[cSlot] = false;
        }

        for (uint32_t ti = 0U; ti < nTasks; ++ti, ++bTask) {
            const uint32_t bSlot = bTask & 1U;
            auto curBL1 = bP0L1[bSlot * kBP0SlotElems];

            WaitEv01<PIPE_MTE2, PIPE_MTE1>(bSlot);

            for (uint32_t kLoc = 0U; kLoc < kLocsPerTask; ++kLoc) {
                const uint32_t kc = ti * kLocsPerTask + kLoc;
                const uint32_t l0Slot = l0Step & 1U;
                auto curL0A0 = l0A[l0Slot * kL0ASlotElems];
                auto curL0A1 = l0A[l0Slot * kL0ASlotElems + 8192U];
                auto curL0B = l0B[l0Slot * kL0BSlotElems];

                if (l0Used[l0Slot]) {
                    WaitEv34<PIPE_M, PIPE_MTE1>(l0Slot);
                }
                LoadLeft64(curL0A0, aSub0L1[kc * sub0Rows * kKSub], sub0Rows);
                if (sub1Rows > 0U) {
                    LoadLeft64(curL0A1, aSub1L1[kc * sub1Rows * kKSub], sub1Rows);
                }
                if (p < 7U) {
                    LoadBSub64P0(curL0B, curBL1[kLoc * 8192U], curN);
                } else if (p == 7U) {
                    LoadBSub64P0(curL0B, curBL1, curN);
                } else {
                    LoadBSub64Router128(curL0B, curBL1, kLoc);
                }
                SetEv34<PIPE_MTE1, PIPE_M>(l0Slot);

                const uint32_t earlyKc = (sub0Rows == kMT128) ? 15U : ((sub0Rows == kMT96) ? 21U : 99U);
                if ((p == 9U) && (kc == earlyKc) && prefetchDown0) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                }

                if (kLoc + 1U == kLocsPerTask) {
                    if (bTask + 2U < kTotalBTasksP0) {
                        SetEv01<PIPE_MTE1, PIPE_MTE2>(bSlot);
                        WaitEv01<PIPE_MTE1, PIPE_MTE2>(bSlot);
                        PrefetchBTask(curBL1, routerWGm, sharedGateWGm, sharedUpWGm, sharedGateLogitWGm, bTask + 2U);
                        SetEv01<PIPE_MTE2, PIPE_MTE1>(bSlot);
                    } else if ((bTask + 2U == kTotalBTasksP0) && prefetchDown0 && (earlyKc < 30U)) {
                        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                        PrefetchDownBPanel(bDownL1[0U], sharedDownWGm, downFirstN0);
                        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
                        st.bDown0Prefetched = true;
                    } else if ((bTask + 1U == kTotalBTasksP0) && prefetchDown0 && !st.bDown0Prefetched) {
                        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                        PrefetchDownBPanel(bDownL1[0U], sharedDownWGm, downFirstN0);
                        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
                        st.bDown0Prefetched = true;
                    }
                }

                WaitEv34<PIPE_MTE1, PIPE_M>(l0Slot);
                mad(reinterpret_cast<__cc__ half*>(curL0C0.GetPhyAddr()),
                    reinterpret_cast<__ca__ half*>(curL0A0.GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(curL0B.GetPhyAddr()), 0, static_cast<uint16_t>(sub0Rows),
                    static_cast<uint16_t>(kKSub), static_cast<uint16_t>(curN), 0, false, false, (kc == 0U));
                if (sub1Rows > 0U) {
                    mad(reinterpret_cast<__cc__ half*>(curL0C1.GetPhyAddr()),
                        reinterpret_cast<__ca__ half*>(curL0A1.GetPhyAddr()),
                        reinterpret_cast<__cb__ half*>(curL0B.GetPhyAddr()), 0, static_cast<uint16_t>(sub1Rows),
                        static_cast<uint16_t>(kKSub), static_cast<uint16_t>(curN), 0, false, false, (kc == 0U));
                }
                SetEv34<PIPE_M, PIPE_MTE1>(l0Slot);
                l0Used[l0Slot] = true;
                ++l0Step;
            }
        }

        SetEv56<PIPE_M, PIPE_FIX>(cSlot);
        WaitEv56<PIPE_M, PIPE_FIX>(cSlot);

        if (p < 8U) {
            const uint32_t iSlot = p & 1U;
            auto curIn = (iSlot != 0U) ? inBuf1 : inBuf0;
            const uint32_t rowStride = (p < 7U) ? kNT : kNTLast;

            if (st.inBusy[iSlot]) {
                if (iSlot == 0U) {
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
                } else {
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
                }
                st.inBusy[iSlot] = false;
            }
            CopyL0CToUb(curIn[0U], curL0C0, sub0Rows, rowStride);
            if (sub1Rows > 0U) {
                CopyL0CToUb(curIn[sub0Rows * rowStride], curL0C1, sub1Rows, rowStride);
            }
            SetEv56<PIPE_FIX, PIPE_M>(cSlot);
            cBusy[cSlot] = true;
            if (iSlot == 0U) {
                set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
            } else {
                set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
            }

            if ((p == 0U) && st.actL1InUse) {
                wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
                st.actL1InUse = false;
            }

            const uint32_t g = p;
            for (uint32_t c = 0U; c < totalChunks; ++c) {
                const uint32_t oSlot = st.outSeq & 1U;
                auto curActUb = (oSlot != 0U) ? actUb1 : actUb0;
                auto curSgUb = (oSlot != 0U) ? sgUb1 : sgUb0;
                const uint32_t rGlobal = mBase + c * kChunk32;
                auto chunkIn = curIn[(c * kChunk32) * rowStride];

                if (st.outBusy[oSlot]) {
                    WaitEv01<PIPE_MTE3, PIPE_V>(oSlot);
                    st.outBusy[oSlot] = false;
                }
                if (p < 7U) {
                    VF_CALL<SiluMulChunk32VF>(reinterpret_cast<__ubuf__ half*>(chunkIn.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ half*>(curActUb.GetPhyAddr()));
                } else {
                    VF_CALL<SiluMulAndSgChunk32VF>(reinterpret_cast<__ubuf__ half*>(chunkIn.GetPhyAddr()),
                                                   reinterpret_cast<__ubuf__ half*>(curActUb.GetPhyAddr()),
                                                   reinterpret_cast<__ubuf__ half*>(curSgUb.GetPhyAddr()), tmpSgPtr);
                }
                SetEv01<PIPE_V, PIPE_MTE3>(oSlot);
                WaitEv01<PIPE_V, PIPE_MTE3>(oSlot);

                const bool isSub1 = (c >= sub0Chunks);
                const uint32_t subOff = isSub1 ? (sub0Rows * kMid) : 0U;
                const uint32_t mSub = isSub1 ? sub1Rows : sub0Rows;
                const uint32_t cLocal = isSub1 ? (c - sub0Chunks) : c;
                const uint32_t gBase = subOff + g * mSub * kVecW + cLocal * kChunk32 * 16U;
                for (uint32_t f = 0U; f < 4U; ++f) {
                    DataCopy(actL1Dst[gBase + f * mSub * 16U], curActUb[f * 16U], cpActL1);
                }
                if (p == 7U) {
                    DataCopy(sgGm[static_cast<uint64_t>(rGlobal)], curSgUb, kChunk32);
                }
                SetEv01<PIPE_MTE3, PIPE_V>(oSlot);
                st.outBusy[oSlot] = true;
                ++st.outSeq;
            }
            if ((p == 7U) && signalActL1Done) {
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
                st.actL1Pending = true;
            }
            if (iSlot == 0U) {
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
            } else {
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
            }
            st.inBusy[iSlot] = true;
        } else if (p == 8U) {
            if (st.inBusy[0]) {
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
                st.inBusy[0] = false;
            }
            CopyL0CToUb(r0Ub[0U], curL0C0, sub0Rows, kNT);
            if (sub1Rows > 0U) {
                CopyL0CToUb(r0Ub[sub0Rows * kNT], curL0C1, sub1Rows, kNT);
            }
            SetEv56<PIPE_FIX, PIPE_M>(cSlot);
            cBusy[cSlot] = true;
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
        } else {
            if (st.inBusy[1]) {
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
                st.inBusy[1] = false;
            }
            CopyL0CToUb(r1Ub[0U], curL0C0, sub0Rows, kNT);
            if (sub1Rows > 0U) {
                CopyL0CToUb(r1Ub[sub0Rows * kNT], curL0C1, sub1Rows, kNT);
            }
            SetEv56<PIPE_FIX, PIPE_M>(cSlot);
            cBusy[cSlot] = true;
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);

            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
            if (deferRouter && (totalChunks > 1U)) {
                EmitRouterChunk(st, 0U, mBase, ubH, ubF, ubI, idGm, prGm);
                st.routerMBase = mBase;
                st.routerNextChunk = 1U;
                st.routerPendingChunks = totalChunks;
            } else {
                for (uint32_t c = 0U; c < totalChunks; ++c) {
                    EmitRouterChunk(st, c, mBase, ubH, ubF, ubI, idGm, prGm);
                }
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
                st.inBusy[0] = true;
                st.inBusy[1] = true;
            }
        }
    }

    if (cBusy[0]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
    }
    if (cBusy[1]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    }
    if (l0Used[0]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    }
    if (l0Used[1]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    }
}

// Phase B: Fused shared_down_proj with ZERO BAR.F (direct copy_matrix_cc_to_gm!) and ZERO regWAIT!
__aicore__ inline void RunPhaseB_Down(AsyncPipeState& st, uint32_t mBase, uint32_t sub0Rows, uint32_t sub1Rows,
                                      uint32_t liveRows, bool reverse, bool hasNextSuper, uint32_t nextM0,
                                      uint32_t nextSub0, uint32_t nextSub1, LocalTensor<half> aL1,
                                      LocalTensor<half> actL1, LocalTensor<half> bDownL1, LocalTensor<half> l0A,
                                      LocalTensor<half> l0B, LocalTensor<half> l0C, LocalTensor<half> ubH,
                                      LocalTensor<float> ubF, LocalTensor<int32_t> ubI, GlobalTensor<half>& aGm,
                                      GlobalTensor<half>& sharedDownWGm, GlobalTensor<half>& sharedDownGm,
                                      GlobalTensor<int32_t>& idGm, GlobalTensor<half>& prGm)
{
    auto ntOf = [reverse](uint32_t step) __aicore__ -> uint32_t { return reverse ? (kDownPanels - 1U - step) : step; };

    if (st.actL1Pending) {
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
        st.actL1Pending = false;
    }

    if (!st.bDown0Prefetched) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
        PrefetchDownBPanel(bDownL1[0U], sharedDownWGm, ntOf(0U) * kDownNT);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    } else {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    }
    st.bDown0Prefetched = false;

    auto actSub0 = actL1[0U];
    auto actSub1 = actL1[sub0Rows * kMid];
    const bool sub1Live = (sub1Rows > 0U) && (mBase + sub0Rows < liveRows);
    const uint32_t liveSubs = sub1Live ? 2U : 1U;

    uint32_t tileIdx = 0U;
    uint32_t l0Step = 0U;
    bool l0Used[2] = {false, false};
    bool cBusy[2] = {false, false};
    bool bDownUsed[2] = {false, false};

    for (uint32_t step = 0U; step < kDownPanels; ++step) {
        const uint32_t n0 = ntOf(step) * kDownNT;
        const uint32_t bSlot = step & 1U;
        auto bL1Cur = bDownL1[bSlot * kBDownSlotElems];

        if (step == 0U) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        } else {
            WaitEv01<PIPE_MTE2, PIPE_MTE1>(bSlot);
        }

        if (step + 1U < kDownPanels) {
            const uint32_t nextBSlot = bSlot ^ 1U;
            if (bDownUsed[nextBSlot]) {
                WaitEv01<PIPE_MTE1, PIPE_MTE2>(nextBSlot);
                bDownUsed[nextBSlot] = false;
            }
            PrefetchDownBPanel(bDownL1[nextBSlot * kBDownSlotElems], sharedDownWGm, ntOf(step + 1U) * kDownNT);
            SetEv01<PIPE_MTE2, PIPE_MTE1>(nextBSlot);
            if (hasNextSuper && (nextSub1 > 0U) && (step < 5U)) {
                auto nextASub1 = aL1[nextSub0 * kK];
                const uint32_t ka = 3U + step;
                PrefetchAChunk(nextASub1[ka * nextSub1 * kKL1A], aGm, nextM0 + nextSub0, nextSub1, ka * kKL1A);
            }
        } else if (hasNextSuper) {
            if (bDownUsed[0]) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
                bDownUsed[0] = false;
            }
            auto nextASub0 = aL1[0U];
            const uint32_t kaLim = (nextSub0 == kMT128) ? 4U : ((nextSub0 == kMT96) ? 5U : kKAChunks);
            for (uint32_t ka = 0U; ka < kaLim; ++ka) {
                PrefetchAChunk(nextASub0[ka * nextSub0 * kKL1A], aGm, nextM0, nextSub0, ka * kKL1A);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
            st.aNextPartial = true;
        }

        if (st.routerNextChunk < st.routerPendingChunks) {
            EmitRouterChunk(st, st.routerNextChunk, st.routerMBase, ubH, ubF, ubI, idGm, prGm);
            ++st.routerNextChunk;
            if (st.routerNextChunk == st.routerPendingChunks) {
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
                st.inBusy[0] = true;
                st.inBusy[1] = true;
                st.routerPendingChunks = 0U;
            }
        }

        for (uint32_t sub = 0U; sub < liveSubs; ++sub) {
            const uint32_t curMBase = (sub == 0U) ? mBase : (mBase + sub0Rows);
            const uint32_t curRows = (sub == 0U) ? sub0Rows : sub1Rows;
            auto actSub = (sub == 0U) ? actSub0 : actSub1;
            const uint32_t cSlot = tileIdx & 1U;
            auto curL0C = l0C[cSlot * kL0CSlotElems];
            ++tileIdx;

            for (uint32_t s = 0U; s < kKStepsDown; ++s) {
                const uint32_t l0Slot = l0Step & 1U;
                auto curL0A = l0A[l0Slot * kL0ASlotElems];
                auto curL0B = l0B[l0Slot * kL0BSlotElems];

                if (l0Used[l0Slot]) {
                    WaitEv34<PIPE_M, PIPE_MTE1>(l0Slot);
                }
                LoadLeft64(curL0A, actSub[s * curRows * kKSub], curRows);
                LoadDownBSub64(curL0B, bL1Cur, s);
                SetEv34<PIPE_MTE1, PIPE_M>(l0Slot);

                if ((sub + 1U == liveSubs) && (s + 1U == kKStepsDown)) {
                    SetEv01<PIPE_MTE1, PIPE_MTE2>(bSlot);
                    bDownUsed[bSlot] = true;
                }

                WaitEv34<PIPE_MTE1, PIPE_M>(l0Slot);
                if ((s == 0U) && cBusy[cSlot]) {
                    WaitEv56<PIPE_FIX, PIPE_M>(cSlot);
                    cBusy[cSlot] = false;
                }
                mad(reinterpret_cast<__cc__ half*>(curL0C.GetPhyAddr()),
                    reinterpret_cast<__ca__ half*>(curL0A.GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(curL0B.GetPhyAddr()), 0, static_cast<uint16_t>(curRows),
                    static_cast<uint16_t>(kKSub), static_cast<uint16_t>(kDownNT), 0, false, false, (s == 0U));
                SetEv34<PIPE_M, PIPE_MTE1>(l0Slot);
                l0Used[l0Slot] = true;
                ++l0Step;
            }

            const uint32_t validRows = MinU(curRows, liveRows - curMBase);
            SetEv56<PIPE_M, PIPE_FIX>(cSlot);
            WaitEv56<PIPE_M, PIPE_FIX>(cSlot);
            CopyL0CToGmDirect(sharedDownGm[static_cast<uint64_t>(curMBase) * kK + n0], curL0C, validRows, curRows,
                              kDownNT, kK);
            SetEv56<PIPE_FIX, PIPE_M>(cSlot);
            cBusy[cSlot] = true;
        }
    }

    while (st.routerNextChunk < st.routerPendingChunks) {
        EmitRouterChunk(st, st.routerNextChunk, st.routerMBase, ubH, ubF, ubI, idGm, prGm);
        ++st.routerNextChunk;
        if (st.routerNextChunk == st.routerPendingChunks) {
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
            st.inBusy[0] = true;
            st.inBusy[1] = true;
            st.routerPendingChunks = 0U;
        }
    }

    if (cBusy[0]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
    }
    if (cBusy[1]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    }
    if (l0Used[0]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    }
    if (l0Used[1]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    }
    if (bDownUsed[0]) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    }
    if (bDownUsed[1]) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    }

    if (hasNextSuper) {
        set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
        st.actL1InUse = true;
    }
}
} // namespace

// NOLINTNEXTLINE(cpp/function-metrics)
extern "C" __global__ __aicore__ void moe_router_shared_swiglu_local_lm(
    GM_ADDR x_gm, GM_ADDR router_w_gm, GM_ADDR shared_gate_w_gm, GM_ADDR shared_up_w_gm, GM_ADDR shared_gate_logit_w_gm,
    GM_ADDR shared_down_w_gm, GM_ADDR last_live_row_gm, GM_ADDR selected_ids_gm, GM_ADDR selected_prob_gm,
    GM_ADDR shared_down_gm, GM_ADDR shared_gate_gm, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MoeRouterSharedSwigluTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(t, tiling);
    static_cast<void>(workspace);
    if ((GetBlockIdx() != 0U) || (t.m < kMT128) || (t.m > kMaxRows) || ((t.m % kMT128) != 0U) || (x_gm == nullptr) ||
        (router_w_gm == nullptr) || (shared_gate_w_gm == nullptr) || (shared_up_w_gm == nullptr) ||
        (shared_gate_logit_w_gm == nullptr) || (shared_down_w_gm == nullptr) || (last_live_row_gm == nullptr) ||
        (selected_ids_gm == nullptr) || (selected_prob_gm == nullptr) || (shared_down_gm == nullptr) ||
        (shared_gate_gm == nullptr)) {
        return;
    }

    int32_t last = -1;
    {
        LocalMemAllocator<Hardware::UB> scalarUb;
        auto liveUb = scalarUb.Alloc<int32_t>(8U);
        GlobalTensor<int32_t> liveRow;
        liveRow.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(last_live_row_gm), 1U);
        const DataCopyExtParams liveExt{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        const DataCopyPadExtParams<int32_t> livePad{true, 0U, 7U, 0};
        DataCopyPad(liveUb, liveRow, liveExt, livePad);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        last = liveUb.GetValue(0);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
    const uint32_t liveRows = ((last >= 0) && (static_cast<uint32_t>(last) < t.m)) ?
                                  (static_cast<uint32_t>(last) + 1U) :
                                  t.m;
    const uint32_t activeAligned = ((liveRows + kMT64 - 1U) / kMT64) * kMT64;
    const uint32_t activeRows = (activeAligned < t.m) ? activeAligned : t.m;

    const uint64_t totalRows64 = static_cast<uint64_t>(t.m);
    GlobalTensor<half> aGm, routerWGm, sharedGateWGm, sharedUpWGm, sharedGateLogitWGm, sharedDownWGm;
    GlobalTensor<int32_t> idGm;
    GlobalTensor<half> prGm, sharedDownGm, sgGm;

    aGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x_gm), totalRows64 * kK);
    routerWGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(router_w_gm), static_cast<uint64_t>(kK) * kExperts);
    sharedGateWGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(shared_gate_w_gm), static_cast<uint64_t>(kK) * kMid);
    sharedUpWGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(shared_up_w_gm), static_cast<uint64_t>(kK) * kMid);
    sharedGateLogitWGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(shared_gate_logit_w_gm),
                                       static_cast<uint64_t>(kK) * kGateCols);
    sharedDownWGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(shared_down_w_gm), static_cast<uint64_t>(kMid) * kK);
    idGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(selected_ids_gm), totalRows64 * kSelected);
    prGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(selected_prob_gm), totalRows64 * kSelected);
    sharedDownGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(shared_down_gm), totalRows64 * kK);
    sgGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(shared_gate_gm), totalRows64);

    constexpr uint32_t kL1CapBytes = 1024U * 1024U;
    constexpr uint32_t kL0ACapBytes = 64U * 1024U;
    constexpr uint32_t kL0BCapBytes = 64U * 1024U;
    constexpr uint32_t kL0CCapBytes = 128U * 1024U;
    constexpr uint32_t kUbCapBytes = 128U * 1024U;
    static_assert(kOffAL1 + kMSuper192 * kK * sizeof(half) <= kOffActL1, "MoeRouterShared MT192 aL1/actL1 overlap");
    static_assert(kOffActL1 + kMSuper192 * kMid * sizeof(half) <= kOffBP0L1_192,
                  "MoeRouterShared MT192 actL1/bP0 overlap");
    static_assert(kOffBP0L1_192 + 2U * kBP0SlotElems * sizeof(half) <= kL1CapBytes,
                  "MoeRouterShared MT192 L1 overflow");
    static_assert(kOffAL1 + kMT128 * kK * sizeof(half) <= kOffBP0L1S2, "MoeRouterShared S2 aL1/bP0 overlap");
    static_assert(kOffBP0L1S2 + 2U * kBP0SlotElems * sizeof(half) <= kOffActL1, "MoeRouterShared S2 bP0/actL1 overlap");
    static_assert(kOffActL1 + 2U * kMT128 * kMid * sizeof(half) <= kL1CapBytes, "MoeRouterShared S2 L1 overflow");
    static_assert(kOffBDownL1 + 2U * kBDownSlotElems * sizeof(half) <= kOffActL1,
                  "MoeRouterShared bDown/actL1 overlap");
    static_assert(2U * kL0ASlotElems * sizeof(half) <= kL0ACapBytes, "MoeRouterShared L0A overflow");
    static_assert(2U * kL0BSlotElems * sizeof(half) <= kL0BCapBytes, "MoeRouterShared L0B overflow");
    static_assert(2U * kL0CSlotElems * sizeof(half) <= kL0CCapBytes, "MoeRouterShared L0C overflow");
    static_assert(61952U * sizeof(half) <= kUbCapBytes, "MoeRouterShared UB overflow");
    static_assert(59392U + kExperts <= 61952U, "MoeRouterShared orderUbH out of bounds");

    LocalTensor<half> aL1(TPosition::A1, kOffAL1, kMSuper192 * kK);
    LocalTensor<half> bDownL1(TPosition::B1, kOffBDownL1, 2U * kBDownSlotElems);
    LocalTensor<half> actL1(TPosition::A1, kOffActL1, 2U * kMT128 * kMid);
    LocalTensor<half> bP0L1_192(TPosition::B1, kOffBP0L1_192, 2U * kBP0SlotElems);
    LocalTensor<half> bP0L1_S2(TPosition::B1, kOffBP0L1S2, 2U * kBP0SlotElems);
    LocalTensor<half> l0A(TPosition::A2, 0U, 2U * kL0ASlotElems);
    LocalTensor<half> l0B(TPosition::B2, 0U, 2U * kL0BSlotElems);
    LocalTensor<half> l0C(TPosition::CO1, 0U, 2U * kL0CSlotElems);
    LocalTensor<half> ubH(TPosition::VECCALC, 0U, 61952U);
    LocalTensor<float> ubF(TPosition::VECCALC, 0U, 30976U);
    LocalTensor<int32_t> ubI(TPosition::VECCALC, 0U, 30976U);

    set_loop3_para(1ULL);

    auto orderUbH = ubH[59392U];
    for (uint32_t i = 0U; i < kExperts; ++i) {
        orderUbH.SetValue(i, static_cast<half>(static_cast<float>(kExperts - i)));
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    AsyncPipeState st{};

    if (activeRows == 256U) {
        RunPhaseA_P0(st, 0U, kMT128, 0U, false, false, false, 0U, aL1, bP0L1_S2, actL1[0U], bDownL1, l0A, l0B, l0C, ubH,
                     ubF, ubI, aGm, routerWGm, sharedGateWGm, sharedUpWGm, sharedGateLogitWGm, sharedDownWGm, idGm,
                     prGm, sgGm);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
        RunPhaseA_P0(st, kMT128, kMT128, 0U, true, true, true, 0U, aL1, bP0L1_S2, actL1[kMT128 * kMid], bDownL1, l0A,
                     l0B, l0C, ubH, ubF, ubI, aGm, routerWGm, sharedGateWGm, sharedUpWGm, sharedGateLogitWGm,
                     sharedDownWGm, idGm, prGm, sgGm);
        RunPhaseB_Down(st, 0U, kMT128, kMT128, liveRows, false, false, 0U, 0U, 0U, aL1, actL1, bDownL1, l0A, l0B, l0C,
                       ubH, ubF, ubI, aGm, sharedDownWGm, sharedDownGm, idGm, prGm);
    } else {
        uint32_t superIdx = 0U;
        for (uint32_t m0 = 0U; m0 < activeRows; m0 += kMSuper192) {
            const uint32_t rem = activeRows - m0;
            const uint32_t sub0 = (rem >= kMSuper192) ? kMT96 : ((rem >= kMT128) ? kMT128 : kMT64);
            const uint32_t sub1 = (rem >= kMSuper192) ? kMT96 : 0U;
            const bool reverse = ((superIdx & 1U) != 0U);
            const uint32_t firstN0 = reverse ? ((kDownPanels - 1U) * kDownNT) : 0U;
            const uint32_t nextM0 = m0 + kMSuper192;
            const bool hasNext = (nextM0 < activeRows);
            uint32_t nextSub0 = 0U;
            uint32_t nextSub1 = 0U;
            if (hasNext) {
                const uint32_t nextRem = activeRows - nextM0;
                nextSub0 = (nextRem >= kMSuper192) ? kMT96 : ((nextRem >= kMT128) ? kMT128 : kMT64);
                nextSub1 = (nextRem >= kMSuper192) ? kMT96 : 0U;
            }

            RunPhaseA_P0(st, m0, sub0, sub1, true, true, true, firstN0, aL1, bP0L1_192, actL1, bDownL1, l0A, l0B, l0C,
                         ubH, ubF, ubI, aGm, routerWGm, sharedGateWGm, sharedUpWGm, sharedGateLogitWGm, sharedDownWGm,
                         idGm, prGm, sgGm);

            RunPhaseB_Down(st, m0, sub0, sub1, liveRows, reverse, hasNext, nextM0, nextSub0, nextSub1, aL1, actL1,
                           bDownL1, l0A, l0B, l0C, ubH, ubF, ubI, aGm, sharedDownWGm, sharedDownGm, idGm, prGm);
            ++superIdx;
        }
    }

    if (st.inBusy[0]) {
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
    }
    if (st.inBusy[1]) {
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
    }
    if (st.outBusy[0]) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }
    if (st.outBusy[1]) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    }
    PipeBarrier<PIPE_MTE3>();
    PipeBarrier<PIPE_FIX>();
}
