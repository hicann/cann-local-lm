// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "qwen4_hc_common.h"
#include "qwen4_qsa_prefill_contract.h"

#include <cstdint>

namespace {
using namespace AscendC;
using namespace qwen4_qsa;
using qwen4_hc::HalfTensor;
using qwen4_hc::Load;
using qwen4_hc::RefineInverse;
using qwen4_hc::RoundHalf;
namespace Reg = AscendC::MicroAPI;

constexpr uint32_t kLanesF32 = 64U;
constexpr uint32_t kQueryWidth = kQueryHeads * kHeadWidth;            // 4096
constexpr uint32_t kKvWidth = kKvHeads * kHeadWidth;                  // 512
constexpr uint32_t kIndexUsed = (kIndexHeads + 1U) * kIndexWidth;     // 640
constexpr uint32_t kIqWidth = kIndexHeads * kIndexWidth;              // 512
constexpr uint32_t kNormHeads = kQueryHeads + kKvHeads + kIndexHeads; // 22
constexpr uint32_t kRopeWidth = 2U * kRotaryWidth;                    // 128
constexpr uint32_t kGroupValues = kGroupTokens * kIndexWidth;         // 512

// Phase 1 (Prepare) static UB map: 3-slot triple-buffered batch=2 (120.25 KiB <= 128 KiB, all 256B-aligned).
constexpr uint32_t kPrepBatch = 2U;
constexpr uint32_t kPrepSlots = 3U;
constexpr uint32_t kOffQScaleUb = 0U;                                // 1024 B (256 float)
constexpr uint32_t kOffKScaleUb = kOffQScaleUb + kHeadWidth * 4U;    // 1024 B (256 float)
constexpr uint32_t kOffIScaleUb = kOffKScaleUb + kHeadWidth * 4U;    //  512 B (128 float)
constexpr uint32_t kOffInvWidthUb = kOffIScaleUb + kIndexWidth * 4U; //  256 B (64 float)
constexpr uint32_t kOffMeansUb = kOffInvWidthUb + kLanesF32 * 4U;    //  256 B (64 float)
constexpr uint32_t kOffInvsUb = kOffMeansUb + kLanesF32 * 4U;        //  256 B (64 float)
constexpr uint32_t kOffPrepSlots = kOffInvsUb + kLanesF32 * 4U;      // 3328 B

constexpr uint32_t kPrepQgElems = kPrepBatch * 2U * kQueryWidth; // 16384 half (32.0 KiB)
constexpr uint32_t kPrepKvElems = kPrepBatch * kKvWidth;         //  1024 half ( 2.0 KiB)
constexpr uint32_t kPrepIdxElems = kPrepBatch * kIndexUsed;      //  1280 half ( 2.5 KiB)
constexpr uint32_t kPrepRopeElems = kPrepBatch * kRopeWidth;     //   256 half ( 0.5 KiB)
constexpr uint32_t kPrepOffQg = 0U;
constexpr uint32_t kPrepOffK = kPrepOffQg + kPrepQgElems;          // 16384 half
constexpr uint32_t kPrepOffV = kPrepOffK + kPrepKvElems;           // 17408 half
constexpr uint32_t kPrepOffIdx = kPrepOffV + kPrepKvElems;         // 18432 half
constexpr uint32_t kPrepOffRope = kPrepOffIdx + kPrepIdxElems;     // 19712 half
constexpr uint32_t kPrepSlotElems = kPrepOffRope + kPrepRopeElems; // 19968 half (39.0 KiB)
constexpr uint32_t kPrepSlotBytes = kPrepSlotElems * 2U;           // 39936 B

static_assert((kOffPrepSlots % 256U) == 0U, "Prep slot base must be 256B aligned");
static_assert((kPrepSlotBytes % 256U) == 0U, "Prep slot size must be 256B aligned");
static_assert(kOffPrepSlots + kPrepSlots * kPrepSlotBytes <= 128U * 1024U, "Prepare UB overflow");

// Phase 2 (Compress) static UB map: 2-slot double-buffered batch=32 groups (97.25 KiB <= 128 KiB).
constexpr uint32_t kCompBatch = 32U;
constexpr uint32_t kOffCGainUb = 0U;                              //  512 B (128 float)
constexpr uint32_t kOffCMeansUb = kOffCGainUb + kIndexWidth * 4U; //  256 B (64 float)
constexpr uint32_t kOffCInvsUb = kOffCMeansUb + kLanesF32 * 4U;   //  256 B (64 float)
constexpr uint32_t kOffCStatusUb = kOffCInvsUb + kLanesF32 * 4U;  //  256 B (8 int32 + pad)
constexpr uint32_t kOffCompSlots = kOffCStatusUb + 256U;          // 1280 B

constexpr uint32_t kCompTileElems = kCompBatch * kGroupValues; // 16384 half (32.0 KiB)
constexpr uint32_t kCompRopeElems = kCompBatch * kRopeWidth;   //  4096 half ( 8.0 KiB)
constexpr uint32_t kCompOutElems = kCompBatch * kIndexWidth;   //  4096 half ( 8.0 KiB)
constexpr uint32_t kCompOffTile = 0U;
constexpr uint32_t kCompOffRope = kCompOffTile + kCompTileElems; // 16384 half
constexpr uint32_t kCompOffOut = kCompOffRope + kCompRopeElems;  // 20480 half
constexpr uint32_t kCompSlotElems = kCompOffOut + kCompOutElems; // 24576 half (48.0 KiB)
constexpr uint32_t kCompSlotBytes = kCompSlotElems * 2U;         // 49152 B

static_assert((kOffCompSlots % 256U) == 0U, "Compress slot base must be 256B aligned");
static_assert((kCompSlotBytes % 256U) == 0U, "Compress slot size must be 256B aligned");
static_assert(kOffCompSlots + 2U * kCompSlotBytes <= 128U * 1024U, "Compress UB overflow");

// Compile-time immediate flag helpers (0 register-form WAIT_FLAG).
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
__aicore__ inline void SetEv012(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else {
        set_flag(Src, Dst, EVENT_ID2);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv012(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else {
        wait_flag(Src, Dst, EVENT_ID2);
    }
}

__simd_callee__ inline void StoreAligned(__ubuf__ half* dst, Reg::RegTensor<float>& val, Reg::MaskReg mask)
{
    Reg::RegTensor<half> rounded;
    Reg::Cast<half, float, qwen4_hc::CAST_ROUND>(rounded, val, mask);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(dst, rounded, mask);
}

// Build uint16 lane index [64..127, 0..63] to swap FP32 lanes [0..31] <-> [32..63] in 1 reg-to-reg Gather.
__simd_callee__ inline void MakeSwapHalf32Idx(Reg::RegTensor<uint16_t>& swapIdx)
{
    auto all16 = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<int16_t> lanes;
    Reg::RegTensor<uint16_t> hi;
    Reg::RegTensor<uint16_t> mask127;
    Reg::Arange(lanes, static_cast<int16_t>(0));
    Reg::Adds(hi, reinterpret_cast<Reg::RegTensor<uint16_t>&>(lanes), static_cast<uint16_t>(64U), all16);
    Reg::Duplicate(mask127, static_cast<uint16_t>(127U), all16);
    Reg::And(swapIdx, hi, mask127, all16);
}

__simd_callee__ inline void SwapHalf32(Reg::RegTensor<float>& dst, Reg::RegTensor<float>& src,
                                       Reg::RegTensor<uint16_t>& swapIdx)
{
    Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(dst),
                                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(src), swapIdx);
}

// Single startup VF: widen (gain + 1.0f) for Q/K/IQ, build invWidth[0..63], and seed means[0..63]=1.0f.
__simd_vf__ inline void InitPrepareConstVF(__ubuf__ float* staticBase, __ubuf__ half* tmpGain)
{
    auto m64 = Reg::CreateMask<float>();
    auto m64i = Reg::CreateMask<int32_t>();
    __ubuf__ float* qScale = staticBase;
    __ubuf__ float* kScale = staticBase + kHeadWidth;
    __ubuf__ float* iScale = staticBase + 2U * kHeadWidth;
    __ubuf__ float* invWidth = iScale + kIndexWidth;
    __ubuf__ float* means = invWidth + kLanesF32;

    for (uint16_t p = 0U; p < kHeadWidth / kLanesF32; ++p) {
        Reg::RegTensor<float> wq;
        Reg::RegTensor<float> wk;
        Load(wq, tmpGain + p * kLanesF32, m64);
        Load(wk, tmpGain + kHeadWidth + p * kLanesF32, m64);
        Reg::Adds(wq, wq, 1.0f, m64);
        Reg::Adds(wk, wk, 1.0f, m64);
        Reg::StoreAlign(qScale + p * kLanesF32, wq, m64);
        Reg::StoreAlign(kScale + p * kLanesF32, wk, m64);
    }
    for (uint16_t p = 0U; p < kIndexWidth / kLanesF32; ++p) {
        Reg::RegTensor<float> wi;
        Load(wi, tmpGain + 2U * kHeadWidth + p * kLanesF32, m64);
        Reg::Adds(wi, wi, 1.0f, m64);
        Reg::StoreAlign(iScale + p * kLanesF32, wi, m64);
    }

    // Build per-head inverse-width table: 1/128 for IQ lanes [18..21] and [40..43], 1/256 elsewhere.
    Reg::RegTensor<int32_t> lane;
    Reg::RegTensor<float> v256;
    Reg::RegTensor<float> v128;
    Reg::RegTensor<float> iw;
    Reg::RegTensor<float> ones;
    Reg::Arange(lane, static_cast<int32_t>(0));
    Reg::Duplicate(v256, 1.0f / static_cast<float>(kHeadWidth), m64);
    Reg::Duplicate(v128, 1.0f / static_cast<float>(kIndexWidth), m64);
    Reg::Duplicate(ones, 1.0f, m64);
    Reg::MaskReg ge18;
    Reg::MaskReg lt22;
    Reg::MaskReg ge40;
    Reg::MaskReg lt44;
    Reg::Compares<int32_t, CMPMODE::GE>(ge18, lane, static_cast<int32_t>(18), m64i);
    Reg::Compares<int32_t, CMPMODE::LT>(lt22, lane, static_cast<int32_t>(22), m64i);
    Reg::Compares<int32_t, CMPMODE::GE>(ge40, lane, static_cast<int32_t>(40), m64i);
    Reg::Compares<int32_t, CMPMODE::LT>(lt44, lane, static_cast<int32_t>(44), m64i);
    Reg::Select(iw, v128, v256, ge18);
    Reg::Select(iw, iw, v256, lt22);
    Reg::RegTensor<float> iwRow1;
    Reg::Select(iwRow1, v128, v256, ge40);
    Reg::Select(iwRow1, iwRow1, v256, lt44);
    Reg::Select(iw, iwRow1, iw, ge40);
    Reg::StoreAlign(invWidth, iw, m64);
    Reg::StoreAlign(means, ones, m64);
}

// 0-ULP exact 2-head-interleaved 256-dim sum-of-squares: ((d0^2 + d1^2) + d2^2) + d3^2 -> ReduceSum.
__simd_callee__ inline void SumSqPair256(__ubuf__ float* dstMeans, __ubuf__ half* srcA, __ubuf__ half* srcB,
                                         Reg::MaskReg m64, Reg::MaskReg vl1)
{
    Reg::RegTensor<float> d0A;
    Reg::RegTensor<float> d1A;
    Reg::RegTensor<float> d0B;
    Reg::RegTensor<float> d1B;
    Reg::RegTensor<float> s0A;
    Reg::RegTensor<float> s1A;
    Reg::RegTensor<float> s0B;
    Reg::RegTensor<float> s1B;
    Reg::RegTensor<float> x0A;
    Reg::RegTensor<float> x1A;
    Reg::RegTensor<float> x0B;
    Reg::RegTensor<float> x1B;
    Reg::RegTensor<float> mA;
    Reg::RegTensor<float> mB;

    Load(d0A, srcA + 0U * kLanesF32, m64);
    Load(d1A, srcA + 1U * kLanesF32, m64);
    Load(d0B, srcB + 0U * kLanesF32, m64);
    Load(d1B, srcB + 1U * kLanesF32, m64);
    Reg::Mul(s0A, d0A, d0A, m64);
    Reg::Mul(s1A, d1A, d1A, m64);
    Reg::Mul(s0B, d0B, d0B, m64);
    Reg::Mul(s1B, d1B, d1B, m64);

    Load(d0A, srcA + 2U * kLanesF32, m64);
    Load(d1A, srcA + 3U * kLanesF32, m64);
    Load(d0B, srcB + 2U * kLanesF32, m64);
    Load(d1B, srcB + 3U * kLanesF32, m64);
    Reg::Mul(x0A, d0A, d0A, m64);
    Reg::Mul(x1A, d1A, d1A, m64);
    Reg::Mul(x0B, d0B, d0B, m64);
    Reg::Mul(x1B, d1B, d1B, m64);

    Reg::Add(s0A, s0A, s1A, m64);
    Reg::Add(s0B, s0B, s1B, m64);
    Reg::Add(s0A, s0A, x0A, m64);
    Reg::Add(s0B, s0B, x0B, m64);
    Reg::Add(s0A, s0A, x1A, m64);
    Reg::Add(s0B, s0B, x1B, m64);

    Reg::ReduceSum(mA, s0A, m64);
    Reg::ReduceSum(mB, s0B, m64);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dstMeans + 0U, mA, vl1);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dstMeans + 1U, mB, vl1);
}

// 0-ULP exact 2-head-interleaved 128-dim sum-of-squares: (d0^2 + d1^2) -> ReduceSum.
__simd_callee__ inline void SumSqPair128(__ubuf__ float* dstMeans, __ubuf__ half* srcA, __ubuf__ half* srcB,
                                         Reg::MaskReg m64, Reg::MaskReg vl1)
{
    Reg::RegTensor<float> d0A;
    Reg::RegTensor<float> d1A;
    Reg::RegTensor<float> d0B;
    Reg::RegTensor<float> d1B;
    Reg::RegTensor<float> s0A;
    Reg::RegTensor<float> s1A;
    Reg::RegTensor<float> s0B;
    Reg::RegTensor<float> s1B;
    Reg::RegTensor<float> mA;
    Reg::RegTensor<float> mB;

    Load(d0A, srcA + 0U * kLanesF32, m64);
    Load(d1A, srcA + 1U * kLanesF32, m64);
    Load(d0B, srcB + 0U * kLanesF32, m64);
    Load(d1B, srcB + 1U * kLanesF32, m64);
    Reg::Mul(s0A, d0A, d0A, m64);
    Reg::Mul(s1A, d1A, d1A, m64);
    Reg::Mul(s0B, d0B, d0B, m64);
    Reg::Mul(s1B, d1B, d1B, m64);
    Reg::Add(s0A, s0A, s1A, m64);
    Reg::Add(s0B, s0B, s1B, m64);
    Reg::ReduceSum(mA, s0A, m64);
    Reg::ReduceSum(mB, s0B, m64);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dstMeans + 0U, mA, vl1);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dstMeans + 1U, mB, vl1);
}

// 0-ULP exact full-width VL64 Norm + Gather-RoPE + Tail for a pair of 256-dim heads (in-place).
__simd_callee__ inline void NormRopePair256(__ubuf__ half* ptrA, __ubuf__ half* ptrB, __ubuf__ float* invPair,
                                            Reg::RegTensor<float>& qs0, Reg::RegTensor<float>& qs1,
                                            Reg::RegTensor<float>& qs2, Reg::RegTensor<float>& qs3,
                                            Reg::RegTensor<float>& c01, Reg::RegTensor<float>& s01,
                                            Reg::RegTensor<uint16_t>& swapIdx, Reg::MaskReg m64)
{
    Reg::RegTensor<float> invA;
    Reg::RegTensor<float> invB;
    Reg::RegTensor<float> uA;
    Reg::RegTensor<float> uB;
    Reg::RegTensor<float> vA;
    Reg::RegTensor<float> vB;
    Reg::RegTensor<float> pA;
    Reg::RegTensor<float> qA;
    Reg::RegTensor<float> pB;
    Reg::RegTensor<float> qB;

    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(invA, invPair + 0U);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(invB, invPair + 1U);

    // [0..63]: full-width VL64 Norm + RoundHalf + 1-cycle Gather swap + VL64 RoPE.
    Load(uA, ptrA, m64);
    Load(uB, ptrB, m64);
    Reg::Mul(uA, uA, invA, m64);
    Reg::Mul(uB, uB, invB, m64);
    Reg::Mul(uA, uA, qs0, m64);
    Reg::Mul(uB, uB, qs0, m64);
    RoundHalf(uA, m64);
    RoundHalf(uB, m64);
    SwapHalf32(vA, uA, swapIdx);
    SwapHalf32(vB, uB, swapIdx);
    Reg::Mul(pA, uA, c01, m64);
    Reg::Mul(qA, vA, s01, m64);
    Reg::Mul(pB, uB, c01, m64);
    Reg::Mul(qB, vB, s01, m64);
    RoundHalf(pA, m64);
    RoundHalf(qA, m64);
    RoundHalf(pB, m64);
    RoundHalf(qB, m64);
    Reg::Add(pA, pA, qA, m64);
    Reg::Add(pB, pB, qB, m64);
    StoreAligned(ptrA, pA, m64);
    StoreAligned(ptrB, pB, m64);

    // [64..255]: 3-chunk interleaved tail for head A, then head B (0 RAW pipeline stalls).
    Load(uA, ptrA + 1U * kLanesF32, m64);
    Load(vA, ptrA + 2U * kLanesF32, m64);
    Load(pA, ptrA + 3U * kLanesF32, m64);
    Load(uB, ptrB + 1U * kLanesF32, m64);
    Load(vB, ptrB + 2U * kLanesF32, m64);
    Load(pB, ptrB + 3U * kLanesF32, m64);
    Reg::Mul(uA, uA, invA, m64);
    Reg::Mul(vA, vA, invA, m64);
    Reg::Mul(pA, pA, invA, m64);
    Reg::Mul(uB, uB, invB, m64);
    Reg::Mul(vB, vB, invB, m64);
    Reg::Mul(pB, pB, invB, m64);
    Reg::Mul(uA, uA, qs1, m64);
    Reg::Mul(vA, vA, qs2, m64);
    Reg::Mul(pA, pA, qs3, m64);
    Reg::Mul(uB, uB, qs1, m64);
    Reg::Mul(vB, vB, qs2, m64);
    Reg::Mul(pB, pB, qs3, m64);
    StoreAligned(ptrA + 1U * kLanesF32, uA, m64);
    StoreAligned(ptrA + 2U * kLanesF32, vA, m64);
    StoreAligned(ptrA + 3U * kLanesF32, pA, m64);
    StoreAligned(ptrB + 1U * kLanesF32, uB, m64);
    StoreAligned(ptrB + 2U * kLanesF32, vB, m64);
    StoreAligned(ptrB + 3U * kLanesF32, pB, m64);
}

// 0-ULP exact full-width VL64 Norm + Gather-RoPE + Tail for a pair of 128-dim IQ heads.
// Loads all 4 source chunks before storing to allow safe overlapping in-place compaction (row 1).
__simd_callee__ inline void NormRopePair128(__ubuf__ half* dstA, __ubuf__ half* dstB, __ubuf__ half* srcA,
                                            __ubuf__ half* srcB, __ubuf__ float* invPair, Reg::RegTensor<float>& is0,
                                            Reg::RegTensor<float>& is1, Reg::RegTensor<float>& c01,
                                            Reg::RegTensor<float>& s01, Reg::RegTensor<uint16_t>& swapIdx,
                                            Reg::MaskReg m64)
{
    Reg::RegTensor<float> invA;
    Reg::RegTensor<float> invB;
    Reg::RegTensor<float> uA;
    Reg::RegTensor<float> uB;
    Reg::RegTensor<float> tA;
    Reg::RegTensor<float> tB;
    Reg::RegTensor<float> vA;
    Reg::RegTensor<float> vB;
    Reg::RegTensor<float> pA;
    Reg::RegTensor<float> qA;
    Reg::RegTensor<float> pB;
    Reg::RegTensor<float> qB;

    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(invA, invPair + 0U);
    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(invB, invPair + 1U);

    Load(uA, srcA, m64);
    Load(tA, srcA + kLanesF32, m64);
    Load(uB, srcB, m64);
    Load(tB, srcB + kLanesF32, m64);

    Reg::Mul(uA, uA, invA, m64);
    Reg::Mul(tA, tA, invA, m64);
    Reg::Mul(uB, uB, invB, m64);
    Reg::Mul(tB, tB, invB, m64);

    Reg::Mul(uA, uA, is0, m64);
    Reg::Mul(tA, tA, is1, m64);
    Reg::Mul(uB, uB, is0, m64);
    Reg::Mul(tB, tB, is1, m64);

    RoundHalf(uA, m64);
    RoundHalf(uB, m64);
    SwapHalf32(vA, uA, swapIdx);
    SwapHalf32(vB, uB, swapIdx);

    Reg::Mul(pA, uA, c01, m64);
    Reg::Mul(qA, vA, s01, m64);
    Reg::Mul(pB, uB, c01, m64);
    Reg::Mul(qB, vB, s01, m64);
    RoundHalf(pA, m64);
    RoundHalf(qA, m64);
    RoundHalf(pB, m64);
    RoundHalf(qB, m64);
    Reg::Add(pA, pA, qA, m64);
    Reg::Add(pB, pB, qB, m64);

    StoreAligned(dstA, pA, m64);
    StoreAligned(dstA + kLanesF32, tA, m64);
    StoreAligned(dstB, pB, m64);
    StoreAligned(dstB + kLanesF32, tB, m64);
}

// VF 1a: Pass 1 for 16 Q heads (<= 16 PB entries -> 0 WAIT_FLAGI.V.S / DCCI!).
__simd_vf__ inline void PreparePass1QVF(__ubuf__ half* slotBase, __ubuf__ float* staticBase, uint32_t batch)
{
    auto m64 = Reg::CreateMask<float>();
    auto vl1 = Reg::CreateMask<float, Reg::MaskPattern::VL1>();

    __ubuf__ half* qgRow = slotBase + kPrepOffQg;
    __ubuf__ float* mRow = staticBase + (kOffMeansUb / 4U);

    for (uint16_t r = 0U; r < static_cast<uint16_t>(batch); ++r) {
        __ubuf__ half* qPtr = qgRow;
        __ubuf__ float* mPtr = mRow;
        for (uint16_t h = 0U; h < kQueryHeads; h += 2U) {
            SumSqPair256(mPtr, qPtr, qPtr + 2U * kHeadWidth, m64, vl1);
            qPtr += 4U * kHeadWidth;
            mPtr += 2U;
        }
        qgRow += 2U * kQueryWidth;
        mRow += kNormHeads;
    }
}

// VF 1b: Pass 1 for 2 K + 4 IQ heads (<= 18 PB entries -> 0 WAIT_FLAGI.V.S / DCCI!).
__simd_vf__ inline void PreparePass1KIqVF(__ubuf__ half* slotBase, __ubuf__ float* staticBase, uint32_t batch)
{
    auto m64 = Reg::CreateMask<float>();
    auto vl1 = Reg::CreateMask<float, Reg::MaskPattern::VL1>();

    __ubuf__ half* kRow = slotBase + kPrepOffK;
    __ubuf__ half* iRow = slotBase + kPrepOffIdx;
    __ubuf__ float* mRow = staticBase + (kOffMeansUb / 4U) + kQueryHeads;

    for (uint16_t r = 0U; r < static_cast<uint16_t>(batch); ++r) {
        SumSqPair256(mRow, kRow, kRow + kHeadWidth, m64, vl1);
        __ubuf__ half* iPtr = iRow;
        __ubuf__ float* mPtr = mRow + kKvHeads;
        for (uint16_t h = 0U; h < kIndexHeads; h += 2U) {
            SumSqPair128(mPtr, iPtr, iPtr + kIndexWidth, m64, vl1);
            iPtr += 2U * kIndexWidth;
            mPtr += 2U;
        }
        kRow += kKvWidth;
        iRow += kIndexUsed;
        mRow += kNormHeads;
    }
}

// VF 1b: Single VL64 mean-scale + epsilon + RefineInverse (<= 12 PB entries -> 0 WAIT_FLAGI.V.S / DCCI!).
__simd_vf__ inline void PrepareInvVF(__ubuf__ float* staticBase, float epsilon)
{
    auto m64 = Reg::CreateMask<float>();
    __ubuf__ float* invWidth = staticBase + (kOffInvWidthUb / 4U);
    __ubuf__ float* means = invWidth + kLanesF32;
    __ubuf__ float* invs = means + kLanesF32;

    Reg::RegTensor<float> m;
    Reg::RegTensor<float> iw;
    Reg::RegTensor<float> ones;
    Reg::RegTensor<float> inv;
    Reg::LoadAlign(m, means);
    Reg::LoadAlign(iw, invWidth);
    Reg::Mul(m, m, iw, m64);
    Reg::Adds(m, m, epsilon, m64);
    Reg::Duplicate(ones, 1.0f, m64);
    RefineInverse(inv, m, ones, m64);
    Reg::StoreAlign(invs, inv, m64);
}

// VF 2/3: Full-width VL64 Norm + Gather-RoPE for all 16 Q heads (<= 16 PB entries -> 0 DCCI/V.S stall!).
__simd_vf__ inline void PrepareNormRopeQVF(__ubuf__ half* slotBase, __ubuf__ float* staticBase, uint32_t batch)
{
    auto m64 = Reg::CreateMask<float>();
    auto m32 = Reg::CreateMask<float, Reg::MaskPattern::VL32>();

    __ubuf__ float* qScale = staticBase;
    __ubuf__ float* invRow = staticBase + (kOffInvsUb / 4U);
    __ubuf__ half* qgRow = slotBase + kPrepOffQg;
    __ubuf__ half* rope = slotBase + kPrepOffRope;

    Reg::RegTensor<uint16_t> swapIdx;
    MakeSwapHalf32Idx(swapIdx);

    Reg::RegTensor<float> s0;
    Reg::RegTensor<float> s1;
    Reg::RegTensor<float> s2;
    Reg::RegTensor<float> s3;
    Reg::LoadAlign(s0, qScale + 0U * kLanesF32);
    Reg::LoadAlign(s1, qScale + 1U * kLanesF32);
    Reg::LoadAlign(s2, qScale + 2U * kLanesF32);
    Reg::LoadAlign(s3, qScale + 3U * kLanesF32);

    for (uint16_t r = 0U; r < static_cast<uint16_t>(batch); ++r) {
        Reg::RegTensor<float> c01;
        Reg::RegTensor<float> sRaw;
        Reg::RegTensor<float> sNeg;
        Reg::RegTensor<float> s01;
        Load(c01, rope, m64);
        Load(sRaw, rope + kRotaryWidth, m64);
        Reg::Muls(sNeg, sRaw, -1.0f, m64);
        Reg::Select(s01, sNeg, sRaw, m32);

        __ubuf__ half* qPtr = qgRow;
        __ubuf__ float* invPtr = invRow;
        for (uint16_t h = 0U; h < kQueryHeads; h += 2U) {
            NormRopePair256(qPtr, qPtr + 2U * kHeadWidth, invPtr, s0, s1, s2, s3, c01, s01, swapIdx, m64);
            qPtr += 4U * kHeadWidth;
            invPtr += 2U;
        }
        qgRow += 2U * kQueryWidth;
        rope += kRopeWidth;
        invRow += kNormHeads;
    }
}

// VF 3a: Full-width VL64 Norm + Gather-RoPE for K (2 heads) (<= 18 PB entries -> 0 DCCI/V.S stall!).
__simd_vf__ inline void PrepareNormRopeKVF(__ubuf__ half* slotBase, __ubuf__ float* staticBase, uint32_t batch)
{
    auto m64 = Reg::CreateMask<float>();
    auto m32 = Reg::CreateMask<float, Reg::MaskPattern::VL32>();

    __ubuf__ float* kScale = staticBase + (kOffKScaleUb / 4U);
    __ubuf__ float* invRow = staticBase + (kOffInvsUb / 4U) + kQueryHeads;
    __ubuf__ half* kRow = slotBase + kPrepOffK;
    __ubuf__ half* rope = slotBase + kPrepOffRope;

    Reg::RegTensor<uint16_t> swapIdx;
    MakeSwapHalf32Idx(swapIdx);

    Reg::RegTensor<float> ks0;
    Reg::RegTensor<float> ks1;
    Reg::RegTensor<float> ks2;
    Reg::RegTensor<float> ks3;
    Reg::LoadAlign(ks0, kScale + 0U * kLanesF32);
    Reg::LoadAlign(ks1, kScale + 1U * kLanesF32);
    Reg::LoadAlign(ks2, kScale + 2U * kLanesF32);
    Reg::LoadAlign(ks3, kScale + 3U * kLanesF32);

    for (uint16_t r = 0U; r < static_cast<uint16_t>(batch); ++r) {
        Reg::RegTensor<float> c01;
        Reg::RegTensor<float> sRaw;
        Reg::RegTensor<float> sNeg;
        Reg::RegTensor<float> s01;
        Load(c01, rope, m64);
        Load(sRaw, rope + kRotaryWidth, m64);
        Reg::Muls(sNeg, sRaw, -1.0f, m64);
        Reg::Select(s01, sNeg, sRaw, m32);

        NormRopePair256(kRow, kRow + kHeadWidth, invRow, ks0, ks1, ks2, ks3, c01, s01, swapIdx, m64);
        kRow += kKvWidth;
        rope += kRopeWidth;
        invRow += kNormHeads;
    }
}

// VF 3b: Full-width VL64 Norm + Gather-RoPE for IQ (4 heads) (<= 16 PB entries -> 0 DCCI/V.S stall!).
__simd_vf__ inline void PrepareNormRopeIqVF(__ubuf__ half* slotBase, __ubuf__ float* staticBase, uint32_t batch)
{
    auto m64 = Reg::CreateMask<float>();
    auto m32 = Reg::CreateMask<float, Reg::MaskPattern::VL32>();

    __ubuf__ float* iScale = staticBase + (kOffIScaleUb / 4U);
    __ubuf__ float* invRow = staticBase + (kOffInvsUb / 4U) + kQueryHeads + kKvHeads;
    __ubuf__ half* iSrcRow = slotBase + kPrepOffIdx;
    __ubuf__ half* iDstRow = slotBase + kPrepOffIdx;
    __ubuf__ half* rope = slotBase + kPrepOffRope;

    Reg::RegTensor<uint16_t> swapIdx;
    MakeSwapHalf32Idx(swapIdx);

    Reg::RegTensor<float> is0;
    Reg::RegTensor<float> is1;
    Reg::LoadAlign(is0, iScale + 0U * kLanesF32);
    Reg::LoadAlign(is1, iScale + 1U * kLanesF32);

    for (uint16_t r = 0U; r < static_cast<uint16_t>(batch); ++r) {
        Reg::RegTensor<float> c01;
        Reg::RegTensor<float> sRaw;
        Reg::RegTensor<float> sNeg;
        Reg::RegTensor<float> s01;
        Load(c01, rope, m64);
        Load(sRaw, rope + kRotaryWidth, m64);
        Reg::Muls(sNeg, sRaw, -1.0f, m64);
        Reg::Select(s01, sNeg, sRaw, m32);

        __ubuf__ half* iSrc = iSrcRow;
        __ubuf__ half* iDst = iDstRow;
        __ubuf__ float* iInv = invRow;
        for (uint16_t h = 0U; h < kIndexHeads; h += 2U) {
            NormRopePair128(iDst, iDst + kIndexWidth, iSrc, iSrc + kIndexWidth, iInv, is0, is1, c01, s01, swapIdx, m64);
            iSrc += 2U * kIndexWidth;
            iDst += 2U * kIndexWidth;
            iInv += 2U;
        }
        iSrcRow += kIndexUsed;
        iDstRow += kIqWidth;
        rope += kRopeWidth;
        invRow += kNormHeads;
    }
}

// Startup VF for Phase 2 Compress: widen (groupGain + 1.0f) and seed means[0..63] = 1.0f.
__simd_vf__ inline void InitCompressConstVF(__ubuf__ float* staticBase, __ubuf__ half* tmpGain)
{
    auto m64 = Reg::CreateMask<float>();
    Reg::RegTensor<float> g0;
    Reg::RegTensor<float> g1;
    Reg::RegTensor<float> ones;
    Load(g0, tmpGain + 0U * kLanesF32, m64);
    Load(g1, tmpGain + 1U * kLanesF32, m64);
    Reg::Adds(g0, g0, 1.0f, m64);
    Reg::Adds(g1, g1, 1.0f, m64);
    Reg::Duplicate(ones, 1.0f, m64);
    Reg::StoreAlign(staticBase + 0U * kLanesF32, g0, m64);
    Reg::StoreAlign(staticBase + 1U * kLanesF32, g1, m64);
    Reg::StoreAlign(staticBase + kIndexWidth, ones, m64);
}

// Batched (<= 32 groups) fused Compress VF: Mean-of-4 + VL32 RefineInverse + Norm + Gain + VL64 Gather RoPE.
__simd_vf__ inline void CompressBatchVF(__ubuf__ half* slotBase, __ubuf__ float* staticBase, uint32_t count,
                                        float epsilon)
{
    auto m64 = Reg::CreateMask<float>();
    auto m32 = Reg::CreateMask<float, Reg::MaskPattern::VL32>();
    auto vl1 = Reg::CreateMask<float, Reg::MaskPattern::VL1>();

    __ubuf__ float* gainF = staticBase;
    __ubuf__ float* means = staticBase + kIndexWidth;
    __ubuf__ float* invs = means + kLanesF32;

    __ubuf__ half* tileBase = slotBase + kCompOffTile;
    __ubuf__ half* ropeBase = slotBase + kCompOffRope;
    __ubuf__ half* outBase = slotBase + kCompOffOut;

    // Pass 1: Mean of 4 rows + RoundHalf -> stash exact rounded half mean in outBase + accumulate sum-of-squares.
    for (uint16_t g = 0U; g < static_cast<uint16_t>(count); ++g) {
        __ubuf__ half* raw = tileBase + static_cast<uint32_t>(g) * kGroupValues;
        __ubuf__ half* dst = outBase + static_cast<uint32_t>(g) * kIndexWidth;
        Reg::RegTensor<float> v0;
        Reg::RegTensor<float> v1;
        Reg::RegTensor<float> a0;
        Reg::RegTensor<float> a1;
        Reg::RegTensor<float> sq0;
        Reg::RegTensor<float> sq1;
        Reg::RegTensor<float> sum;

        Load(v0, raw + 0U * kIndexWidth + 0U * kLanesF32, m64);
        Load(v1, raw + 0U * kIndexWidth + 1U * kLanesF32, m64);
        Load(a0, raw + 1U * kIndexWidth + 0U * kLanesF32, m64);
        Load(a1, raw + 1U * kIndexWidth + 1U * kLanesF32, m64);
        Reg::Add(v0, v0, a0, m64);
        Reg::Add(v1, v1, a1, m64);
        Load(a0, raw + 2U * kIndexWidth + 0U * kLanesF32, m64);
        Load(a1, raw + 2U * kIndexWidth + 1U * kLanesF32, m64);
        Reg::Add(v0, v0, a0, m64);
        Reg::Add(v1, v1, a1, m64);
        Load(a0, raw + 3U * kIndexWidth + 0U * kLanesF32, m64);
        Load(a1, raw + 3U * kIndexWidth + 1U * kLanesF32, m64);
        Reg::Add(v0, v0, a0, m64);
        Reg::Add(v1, v1, a1, m64);

        Reg::Muls(v0, v0, 0.25f, m64);
        Reg::Muls(v1, v1, 0.25f, m64);
        Reg::RegTensor<half> h0;
        Reg::RegTensor<half> h1;
        Reg::Cast<half, float, qwen4_hc::CAST_ROUND>(h0, v0, m64);
        Reg::Cast<half, float, qwen4_hc::CAST_ROUND>(h1, v1, m64);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(dst + 0U * kLanesF32, h0, m64);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(dst + 1U * kLanesF32, h1, m64);
        Reg::Cast<float, half, qwen4_hc::CAST_EXPAND>(v0, h0, m64);
        Reg::Cast<float, half, qwen4_hc::CAST_EXPAND>(v1, h1, m64);

        Reg::Mul(sq0, v0, v0, m64);
        Reg::Mul(sq1, v1, v1, m64);
        Reg::Add(sq0, sq0, sq1, m64);
        Reg::ReduceSum(sum, sq0, m64);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(means + g, sum, vl1);
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // Pass 1b: Single VL32 RefineInverse across all <= 32 groups at once.
    {
        Reg::RegTensor<float> m;
        Reg::RegTensor<float> ones;
        Reg::RegTensor<float> inv;
        Reg::LoadAlign(m, means);
        Reg::Muls(m, m, 1.0f / static_cast<float>(kIndexWidth), m32);
        Reg::Adds(m, m, epsilon, m32);
        Reg::Duplicate(ones, 1.0f, m32);
        RefineInverse(inv, m, ones, m32);
        Reg::StoreAlign(invs, inv, m32);
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // Pass 2: Fused Norm + Gain + full-width VL64 Gather RoPE (0 intermediate UB roundtrip).
    Reg::RegTensor<uint16_t> swapIdx;
    MakeSwapHalf32Idx(swapIdx);
    Reg::RegTensor<float> g0;
    Reg::RegTensor<float> g1;
    Reg::LoadAlign(g0, gainF + 0U * kLanesF32);
    Reg::LoadAlign(g1, gainF + 1U * kLanesF32);

    for (uint16_t g = 0U; g < static_cast<uint16_t>(count); ++g) {
        __ubuf__ half* dst = outBase + static_cast<uint32_t>(g) * kIndexWidth;
        __ubuf__ half* rope = ropeBase + static_cast<uint32_t>(g) * kRopeWidth;
        Reg::RegTensor<float> sc;
        Reg::RegTensor<float> u;
        Reg::RegTensor<float> t;
        Reg::RegTensor<float> v;
        Reg::RegTensor<float> c01;
        Reg::RegTensor<float> sRaw;
        Reg::RegTensor<float> sNeg;
        Reg::RegTensor<float> s01;
        Reg::RegTensor<float> p;
        Reg::RegTensor<float> q;

        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(sc, invs + g);
        Load(u, dst + 0U * kLanesF32, m64);
        Load(t, dst + 1U * kLanesF32, m64);
        Load(c01, rope, m64);
        Load(sRaw, rope + kRotaryWidth, m64);

        Reg::Mul(u, u, sc, m64);
        Reg::Mul(t, t, sc, m64);
        Reg::Muls(sNeg, sRaw, -1.0f, m64);
        Reg::Mul(u, u, g0, m64);
        Reg::Mul(t, t, g1, m64);
        Reg::Select(s01, sNeg, sRaw, m32);

        StoreAligned(dst + 1U * kLanesF32, t, m64);
        RoundHalf(u, m64);
        SwapHalf32(v, u, swapIdx);
        Reg::Mul(p, u, c01, m64);
        Reg::Mul(q, v, s01, m64);
        RoundHalf(p, m64);
        RoundHalf(q, m64);
        Reg::Add(p, p, q, m64);
        StoreAligned(dst + 0U * kLanesF32, p, m64);
    }
}

__aicore__ inline void CopyKeyWindow(LocalTensor<half> dst, GlobalTensor<half>& oldTail, GlobalTensor<half>& rawKeys,
                                     uint32_t past, uint32_t begin, uint32_t length, uint32_t stride)
{
    if (length == 0U) {
        return;
    }
    const uint32_t oldCount = (begin < past) ? ((past - begin < length) ? (past - begin) : length) : 0U;
    if (oldCount > 0U) {
        DataCopy(dst, oldTail[static_cast<uint64_t>(begin) * kIndexWidth], oldCount * kIndexWidth);
    }
    if (oldCount < length) {
        const uint64_t rowOff = static_cast<uint64_t>(begin + oldCount - past) * stride + kIndexHeads * kIndexWidth;
        const uint32_t rem = length - oldCount;
        const DataCopyParams layout{static_cast<uint16_t>(rem), static_cast<uint16_t>(kIndexWidth / 16U),
                                    static_cast<uint16_t>((stride - kIndexWidth) / 16U), 0U};
        DataCopy(dst[oldCount * kIndexWidth], rawKeys[rowOff], layout);
    }
}

__aicore__ inline void RunPreparePhase(GM_ADDR qAndGate, GM_ADDR kProjection, GM_ADDR vProjection,
                                       GM_ADDR indexProjection, GM_ADDR rotary, GM_ADDR qGain, GM_ADDR kGain,
                                       GM_ADDR indexGain, GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate,
                                       GM_ADDR indexQuery, uint32_t activeRows, const Qwen4QsaPrepareTiling& plan)
{
    auto qg = HalfTensor(qAndGate, static_cast<uint64_t>(plan.rows) * 2U * kQueryWidth);
    auto kg = HalfTensor(kProjection, static_cast<uint64_t>(plan.rows) * kKvWidth);
    auto vg = HalfTensor(vProjection, static_cast<uint64_t>(plan.rows) * kKvWidth);
    auto ig = HalfTensor(indexProjection, static_cast<uint64_t>(plan.rows) * plan.indexStride);
    auto factors = HalfTensor(rotary, static_cast<uint64_t>(plan.rows) * kRopeWidth);
    auto qgWeight = HalfTensor(qGain, kHeadWidth);
    auto kgWeight = HalfTensor(kGain, kHeadWidth);
    auto iqWeight = HalfTensor(indexGain, kIndexWidth);
    auto q = HalfTensor(query, static_cast<uint64_t>(plan.rows) * kQueryWidth);
    auto k = HalfTensor(key, static_cast<uint64_t>(plan.rows) * kKvWidth);
    auto v = HalfTensor(value, static_cast<uint64_t>(plan.rows) * kKvWidth);
    auto g = HalfTensor(gate, static_cast<uint64_t>(plan.rows) * kQueryWidth);
    auto iq = HalfTensor(indexQuery, static_cast<uint64_t>(plan.rows) * kIqWidth);

    LocalTensor<float> staticUb(TPosition::VECCALC, kOffQScaleUb, kOffPrepSlots / 4U);
    LocalTensor<half> slotsUb[kPrepSlots];
    for (uint32_t s = 0U; s < kPrepSlots; ++s) {
        slotsUb[s] = LocalTensor<half>(TPosition::VECCALC, kOffPrepSlots + s * kPrepSlotBytes, kPrepSlotElems);
    }

    // Load gains into slot[0] temporary region and precompute (gain + 1.0f) + invWidth + means=1.
    DataCopy(slotsUb[0][0U], qgWeight, kHeadWidth);
    DataCopy(slotsUb[0][kHeadWidth], kgWeight, kHeadWidth);
    DataCopy(slotsUb[0][2U * kHeadWidth], iqWeight, kIndexWidth);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    auto* staticPtr = reinterpret_cast<__ubuf__ float*>(staticUb.GetPhyAddr());
    VF_CALL<InitPrepareConstVF>(staticPtr, reinterpret_cast<__ubuf__ half*>(slotsUb[0].GetPhyAddr()));
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

    const bool idxContig = (plan.indexStride == kIndexUsed);
    const uint16_t idxGapBlocks = static_cast<uint16_t>((plan.indexStride - kIndexUsed) * sizeof(half) / 32U);
    constexpr uint16_t kIdxBlockLen = static_cast<uint16_t>(kIndexUsed * sizeof(half) / 32U);
    constexpr uint16_t kHeadBlocks = static_cast<uint16_t>(kHeadWidth * sizeof(half) / 32U);

    auto issueLoad = [&](uint32_t row, uint32_t batch, uint32_t s) __aicore__ {
        auto sl = slotsUb[s];
        DataCopy(sl[kPrepOffQg], qg[static_cast<uint64_t>(row) * 2U * kQueryWidth], batch * 2U * kQueryWidth);
        DataCopy(sl[kPrepOffK], kg[static_cast<uint64_t>(row) * kKvWidth], batch * kKvWidth);
        DataCopy(sl[kPrepOffV], vg[static_cast<uint64_t>(row) * kKvWidth], batch * kKvWidth);
        DataCopy(sl[kPrepOffRope], factors[static_cast<uint64_t>(row) * kRopeWidth], batch * kRopeWidth);
        if (idxContig || (batch == 1U)) {
            DataCopy(sl[kPrepOffIdx], ig[static_cast<uint64_t>(row) * plan.indexStride], batch * kIndexUsed);
        } else {
            const DataCopyParams idxParams{static_cast<uint16_t>(batch), kIdxBlockLen, idxGapBlocks, 0U};
            DataCopy(sl[kPrepOffIdx], ig[static_cast<uint64_t>(row) * plan.indexStride], idxParams);
        }
    };

    auto issueStore = [&](uint32_t row, uint32_t batch, uint32_t s) __aicore__ {
        auto sl = slotsUb[s];
        const DataCopyParams qgParams{static_cast<uint16_t>(batch * kQueryHeads), kHeadBlocks, kHeadBlocks, 0U};
        DataCopy(q[static_cast<uint64_t>(row) * kQueryWidth], sl[kPrepOffQg], qgParams);
        DataCopy(g[static_cast<uint64_t>(row) * kQueryWidth], sl[kPrepOffQg + kHeadWidth], qgParams);

        const DataCopyParams kvParams{static_cast<uint16_t>(batch), kHeadBlocks, kHeadBlocks, 0U};
        DataCopy(k[static_cast<uint64_t>(row) * kHeadWidth], sl[kPrepOffK], kvParams);
        DataCopy(k[static_cast<uint64_t>(plan.rows + row) * kHeadWidth], sl[kPrepOffK + kHeadWidth], kvParams);
        DataCopy(v[static_cast<uint64_t>(row) * kHeadWidth], sl[kPrepOffV], kvParams);
        DataCopy(v[static_cast<uint64_t>(plan.rows + row) * kHeadWidth], sl[kPrepOffV + kHeadWidth], kvParams);

        DataCopy(iq[static_cast<uint64_t>(row) * kIqWidth], sl[kPrepOffIdx], batch * kIqWidth);
    };

    const uint32_t numSteps = (activeRows + kPrepBatch - 1U) / kPrepBatch;
    if (numSteps > 0U) {
        const uint32_t b0 = (activeRows < kPrepBatch) ? activeRows : kPrepBatch;
        issueLoad(0U, b0, 0U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
    if (numSteps > 1U) {
        const uint32_t rem1 = activeRows - kPrepBatch;
        const uint32_t b1 = (rem1 < kPrepBatch) ? rem1 : kPrepBatch;
        issueLoad(kPrepBatch, b1, 1U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }

    uint32_t s = 0U;
    uint32_t ps = 2U;
    for (uint32_t step = 0U; step < numSteps; ++step) {
        const uint32_t row = step * kPrepBatch;
        const uint32_t bCnt = (activeRows - row < kPrepBatch) ? (activeRows - row) : kPrepBatch;
        const uint32_t pStep = step + 2U;

        if (pStep < numSteps) {
            if (pStep >= kPrepSlots) {
                WaitEv012<PIPE_MTE3, PIPE_MTE2>(ps);
            }
            const uint32_t pRow = pStep * kPrepBatch;
            const uint32_t pBatch = (activeRows - pRow < kPrepBatch) ? (activeRows - pRow) : kPrepBatch;
            issueLoad(pRow, pBatch, ps);
            SetEv012<PIPE_MTE2, PIPE_V>(ps);
        }

        WaitEv012<PIPE_MTE2, PIPE_V>(s);
        auto* slotPtr = reinterpret_cast<__ubuf__ half*>(slotsUb[s].GetPhyAddr());
        VF_CALL<PreparePass1QVF>(slotPtr, staticPtr, bCnt);
        VF_CALL<PreparePass1KIqVF>(slotPtr, staticPtr, bCnt);
        PipeBarrier<PIPE_V>();
        VF_CALL<PrepareInvVF>(staticPtr, plan.epsilon);
        PipeBarrier<PIPE_V>();
        VF_CALL<PrepareNormRopeQVF>(slotPtr, staticPtr, bCnt);
        VF_CALL<PrepareNormRopeKVF>(slotPtr, staticPtr, bCnt);
        VF_CALL<PrepareNormRopeIqVF>(slotPtr, staticPtr, bCnt);
        SetEv012<PIPE_V, PIPE_MTE3>(s);
        WaitEv012<PIPE_V, PIPE_MTE3>(s);
        issueStore(row, bCnt, s);

        if (step + kPrepSlots < numSteps) {
            SetEv012<PIPE_MTE3, PIPE_MTE2>(s);
        }
        s = (s == 2U) ? 0U : (s + 1U);
        ps = (ps == 2U) ? 0U : (ps + 1U);
    }
}

__aicore__ inline void RunCompressPhase(GM_ADDR raw, GM_ADDR tail, GM_ADDR rotary, GM_ADDR gain, GM_ADDR patches,
                                        GM_ADDR checkpoints, GM_ADDR appendInfo, int32_t pastTokens, int32_t requested,
                                        int32_t lastIdx, bool readLast, const Qwen4QsaPrepareTiling& plan)
{
    const uint32_t groups = plan.rows / kGroupTokens;
    auto newKeys = HalfTensor(raw, static_cast<uint64_t>(plan.rows) * plan.indexStride);
    auto oldTail = HalfTensor(tail, kGroupValues);
    auto rope = HalfTensor(rotary, static_cast<uint64_t>(groups) * kRopeWidth);
    auto gamma = HalfTensor(gain, kIndexWidth);
    auto output = HalfTensor(patches, static_cast<uint64_t>(groups) * kIndexWidth);
    auto tailBank = HalfTensor(checkpoints, static_cast<uint64_t>(5U) * kGroupValues);
    GlobalTensor<int32_t> info;
    info.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(appendInfo), 8U);

    const bool legal = (pastTokens >= 0) && (static_cast<uint32_t>(pastTokens) <= kMaxContext) && (requested >= 0) &&
                       (static_cast<uint32_t>(requested) <= plan.rows) &&
                       (static_cast<uint32_t>(requested) <= kMaxContext - static_cast<uint32_t>(pastTokens));
    const uint32_t past = legal ? (static_cast<uint32_t>(pastTokens) % kGroupTokens) : 0U;
    uint32_t live = legal ? static_cast<uint32_t>(requested) : 0U;
    if (legal && readLast) {
        if (lastIdx < 0) {
            live = 0U;
        } else {
            const uint32_t cap = (static_cast<uint32_t>(lastIdx) < plan.rows) ? (static_cast<uint32_t>(lastIdx) + 1U) :
                                                                                plan.rows;
            if (live > cap) {
                live = cap;
            }
        }
    }
    const uint32_t completed = (past + live) / kGroupTokens;

    LocalTensor<float> staticUb(TPosition::VECCALC, kOffCGainUb, (kOffCStatusUb - kOffCGainUb) / 4U);
    LocalTensor<int32_t> statusUb(TPosition::VECCALC, kOffCStatusUb, 8U);
    LocalTensor<half> slotsUb[2];
    slotsUb[0] = LocalTensor<half>(TPosition::VECCALC, kOffCompSlots, kCompSlotElems);
    slotsUb[1] = LocalTensor<half>(TPosition::VECCALC, kOffCompSlots + kCompSlotBytes, kCompSlotElems);

    if (completed > 0U) {
        DataCopy(slotsUb[0][0U], gamma, kIndexWidth);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        auto* staticPtr = reinterpret_cast<__ubuf__ float*>(staticUb.GetPhyAddr());
        VF_CALL<InitCompressConstVF>(staticPtr, reinterpret_cast<__ubuf__ half*>(slotsUb[0].GetPhyAddr()));
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);

        auto issueCompLoad = [&](uint32_t g0, uint32_t cnt, uint32_t s) __aicore__ {
            auto sl = slotsUb[s];
            CopyKeyWindow(sl[kCompOffTile], oldTail, newKeys, past, g0 * kGroupTokens, cnt * kGroupTokens,
                          plan.indexStride);
            DataCopy(sl[kCompOffRope], rope[static_cast<uint64_t>(g0) * kRopeWidth], cnt * kRopeWidth);
        };

        const uint32_t numSteps = (completed + kCompBatch - 1U) / kCompBatch;
        const uint32_t c0 = (completed < kCompBatch) ? completed : kCompBatch;
        issueCompLoad(0U, c0, 0U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        for (uint32_t step = 0U; step < numSteps; ++step) {
            const uint32_t g0 = step * kCompBatch;
            const uint32_t cnt = (completed - g0 < kCompBatch) ? (completed - g0) : kCompBatch;
            const uint32_t s = step & 1U;
            const uint32_t ns = s ^ 1U;

            if (step + 1U < numSteps) {
                if (step >= 1U) {
                    WaitEv01<PIPE_V, PIPE_MTE2>(ns);
                }
                const uint32_t ng0 = (step + 1U) * kCompBatch;
                const uint32_t nCnt = (completed - ng0 < kCompBatch) ? (completed - ng0) : kCompBatch;
                issueCompLoad(ng0, nCnt, ns);
                SetEv01<PIPE_MTE2, PIPE_V>(ns);
            }

            WaitEv01<PIPE_MTE2, PIPE_V>(s);
            if (step >= 2U) {
                WaitEv01<PIPE_MTE3, PIPE_V>(s);
            }

            VF_CALL<CompressBatchVF>(reinterpret_cast<__ubuf__ half*>(slotsUb[s].GetPhyAddr()), staticPtr, cnt,
                                     plan.epsilon);
            if (step + 2U < numSteps) {
                SetEv01<PIPE_V, PIPE_MTE2>(s);
            }

            SetEv01<PIPE_V, PIPE_MTE3>(s);
            WaitEv01<PIPE_V, PIPE_MTE3>(s);
            DataCopy(output[static_cast<uint64_t>(g0) * kIndexWidth], slotsUb[s][kCompOffOut], cnt * kIndexWidth);
            if (step + 2U < numSteps) {
                SetEv01<PIPE_MTE3, PIPE_V>(s);
            }
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    }

    // Batched 5-slot tail_checkpoints in a single 5 KiB UB buffer + single MTE3 store.
    auto ckptUb = slotsUb[0];
    Duplicate(ckptUb, static_cast<half>(0), 5U * kGroupValues);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
    for (uint32_t slot = 0U; slot < 5U; ++slot) {
        const uint32_t prefix = ((slot == 4U) || (slot > live)) ? live : slot;
        const uint32_t tailCount = (past + prefix) % kGroupTokens;
        CopyKeyWindow(ckptUb[slot * kGroupValues], oldTail, newKeys, past, past + prefix - tailCount, tailCount,
                      plan.indexStride);
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID7);
    DataCopy(tailBank, ckptUb, 5U * kGroupValues);

    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
    statusUb.SetValue(0U, legal ? (pastTokens / static_cast<int32_t>(kGroupTokens)) : -1);
    statusUb.SetValue(1U, static_cast<int32_t>(completed));
    statusUb.SetValue(2U, static_cast<int32_t>((past + live) % kGroupTokens));
    statusUb.SetValue(3U, static_cast<int32_t>(live));
    for (uint32_t i = 4U; i < 8U; ++i) {
        statusUb.SetValue(i, 0);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID7);
    DataCopy(info, statusUb, 8U);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
} // namespace

// NOLINTNEXTLINE(cpp/function-metrics) AscendC kernel ABI requires flat GM_ADDR arguments
extern "C" __global__ __aicore__ void qsa_prepare_compress_prefill_local_lm(
    GM_ADDR qAndGate, GM_ADDR kProjection, GM_ADDR vProjection, GM_ADDR indexProjection, GM_ADDR rotary, GM_ADDR qGain,
    GM_ADDR kGain, GM_ADDR indexGain, GM_ADDR tail, GM_ADDR groupRotary, GM_ADDR groupGain, GM_ADDR extent,
    GM_ADDR lastLiveRow, GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate, GM_ADDR indexQuery, GM_ADDR patches,
    GM_ADDR checkpoints, GM_ADDR appendInfo, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Qwen4QsaPrepareTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if ((GetBlockIdx() != 0U) || (plan.rows == 0U) || ((plan.rows % kGroupTokens) != 0U) ||
        (plan.indexStride < kIndexUsed) || (qAndGate == nullptr) || (kProjection == nullptr) ||
        (vProjection == nullptr) || (indexProjection == nullptr) || (rotary == nullptr) || (qGain == nullptr) ||
        (kGain == nullptr) || (indexGain == nullptr) || (tail == nullptr) || (groupRotary == nullptr) ||
        (groupGain == nullptr) || (extent == nullptr) || (query == nullptr) || (key == nullptr) || (value == nullptr) ||
        (gate == nullptr) || (indexQuery == nullptr) || (patches == nullptr) || (checkpoints == nullptr) ||
        (appendInfo == nullptr)) {
        return;
    }

    // Read both extent[0..1] and lastLiveRow[0] once upfront (eliminates duplicate DDR RTT).
    const bool readLast = (plan.reserved != 0U) && (lastLiveRow != nullptr);
    int32_t pastTokens = 0;
    int32_t requested = 0;
    int32_t lastIdx = -1;
    {
        LocalTensor<int32_t> lenUb(TPosition::VECCALC, kOffMeansUb, 8U);
        LocalTensor<int32_t> liveUb(TPosition::VECCALC, kOffMeansUb + 32U, 8U);
        GlobalTensor<int32_t> lenGm;
        lenGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(extent), 2U);
        const DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(lenUb, lenGm, DataCopyExtParams{1U, 2U * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                    padParams);
        if (readLast) {
            GlobalTensor<int32_t> liveGm;
            liveGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
            DataCopyPad(liveUb, liveGm, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                        padParams);
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
        pastTokens = lenUb.GetValue(0);
        requested = lenUb.GetValue(1);
        if (readLast) {
            lastIdx = liveUb.GetValue(0);
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
    }

    uint32_t activeRows = plan.rows;
    if (readLast && (lastIdx >= 0) && (static_cast<uint32_t>(lastIdx) < plan.rows)) {
        activeRows = static_cast<uint32_t>(lastIdx) + 1U;
    }

    RunPreparePhase(qAndGate, kProjection, vProjection, indexProjection, rotary, qGain, kGain, indexGain, query, key,
                    value, gate, indexQuery, activeRows, plan);

    // Full Phase 1 -> Phase 2 UB recycle fence (immediate EVENT_ID7).
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);

    RunCompressPhase(indexProjection, tail, groupRotary, groupGain, patches, checkpoints, appendInfo, pastTokens,
                     requested, lastIdx, readLast, plan);
}
