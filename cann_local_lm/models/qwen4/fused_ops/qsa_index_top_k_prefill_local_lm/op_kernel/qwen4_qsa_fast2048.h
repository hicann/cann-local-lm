// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"
#include "qwen4_qsa_prefill_contract.h"
#include "qsa_index_top_k_prefill_tiling.h"

namespace qwen4_qsa_fast2048 {
using namespace AscendC;

template <pipe_t Src, pipe_t Dst, event_t Ev0, event_t Ev1>
__aicore__ inline void SetFlagSlot(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, Ev0);
    } else {
        set_flag(Src, Dst, Ev1);
    }
}

template <pipe_t Src, pipe_t Dst, event_t Ev0, event_t Ev1>
__aicore__ inline void WaitFlagSlot(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, Ev0);
    } else {
        wait_flag(Src, Dst, Ev1);
    }
}

constexpr uint32_t kHeads = qwen4_qsa::kIndexHeads;        // 4
constexpr uint32_t kK = qwen4_qsa::kIndexWidth;            // 128
constexpr uint32_t kTopK = qwen4_qsa::kGroupBudget;        // 512
constexpr uint32_t kGroupTokens = qwen4_qsa::kGroupTokens; // 4
constexpr uint32_t kMaxPools = 2048U;

constexpr uint32_t kBatchTok = 8U;
constexpr uint32_t kMT = kBatchTok * kHeads; // 32 rows = 8 tokens x 4 heads
constexpr uint32_t kMTFrac = kMT / 16U;      // 2
constexpr uint32_t kNT = 128U;               // 128 groups per Cube N-strip
constexpr uint32_t kNTFrac = kNT / 16U;      // 8
constexpr uint32_t kKFrac = kK / 16U;        // 8

constexpr uint32_t kAL1Elems = kMT * kK;           // 4,096 halfs = 8 KiB
constexpr uint32_t kBL1StripElems = kNT * kK;      // 16,384 halfs = 32 KiB
constexpr uint32_t kC1SlotElems = kMT * kMaxPools; // 65,536 halfs = 128 KiB
constexpr uint32_t kL0AElems = kMT * kK;           // 4,096 halfs = 8 KiB
constexpr uint32_t kL0BElems = kK * kNT;           // 16,384 halfs = 32 KiB (2 slots = 64 KiB <= 64 KiB)
constexpr uint32_t kL0CSlotElems = kMT * kNT * 2U; // 8,192 halfs = 16 KiB (2 slots = 32 KiB <= 128 KiB)

constexpr uint32_t kInSlotElems = kHeads * kMaxPools; // 8,192 halfs = 16 KiB (2 slots = 32 KiB)
constexpr uint32_t kOutStride16 = 2176U;              // 2048 + 128 guard uint16s = 4,352 B (256B-aligned)
constexpr uint32_t kCandStride = 192U;                // 128 + 64 guard floats = 768 B (256B-aligned)
constexpr uint32_t kMaxCand = 128U;
constexpr uint32_t kValidWinRows = 512U; // 512 int32s = 2 KiB

static_assert(kMaxPools * kK * sizeof(half) + 2U * kAL1Elems * sizeof(half) + 2U * kC1SlotElems * sizeof(half) <=
                  1024U * 1024U,
              "Fast2048 L1 budget exceeds 1 MiB");
static_assert(2U * kL0BElems * sizeof(half) <= 64U * 1024U, "Fast2048 L0B budget exceeds 64 KiB");
static_assert(2U * kL0CSlotElems * sizeof(half) <= 128U * 1024U, "Fast2048 L0C budget exceeds 128 KiB");
static_assert(2U * kInSlotElems * sizeof(half) + kBatchTok * kMaxPools * sizeof(float) + kMaxPools * sizeof(uint16_t) +
                      2U * kOutStride16 * sizeof(uint16_t) + 2048U + kValidWinRows * sizeof(int32_t) <=
                  128U * 1024U,
              "Fast2048 UB budget exceeds 128 KiB");

constexpr Reg::CastTrait kH2F{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                              RoundMode::UNKNOWN};
constexpr Reg::CastTrait kCountCast{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                    RoundMode::CAST_RINT};

__aicore__ inline float U32ToFloat(uint32_t u)
{
    union {
        uint32_t u;
        float f;
    } v;
    v.u = u;
    return v.f;
}

__aicore__ inline uint32_t RoundUpPow2(uint32_t n, uint32_t align) { return (n + align - 1U) & ~(align - 1U); }

// =============================================================================
// Cube Data Movement Helpers (Full K=128 single-MMAD, bit-exact with Dot)
// =============================================================================
__aicore__ inline void PrefetchBStrip(LocalTensor<half> bSlot, GlobalTensor<half>& kGm, uint32_t n0)
{
    Nd2NzParams ndB{};
    ndB.ndNum = 1U;
    ndB.nValue = static_cast<uint16_t>(kNT);
    ndB.dValue = static_cast<uint16_t>(kK);
    ndB.srcNdMatrixStride = 0U;
    ndB.srcDValue = static_cast<uint16_t>(kK);
    ndB.dstNzC0Stride = static_cast<uint16_t>(kNT);
    ndB.dstNzNStride = 1U;
    ndB.dstNzMatrixStride = 0U;
    DataCopy(bSlot, kGm[static_cast<uint64_t>(n0) * kK], ndB);
}

__aicore__ inline void PrefetchABlock(LocalTensor<half> aSlot, GlobalTensor<half>& qGm, uint32_t row0, uint32_t curToks)
{
    Nd2NzParams ndA{};
    ndA.ndNum = 1U;
    ndA.nValue = static_cast<uint16_t>(curToks * kHeads);
    ndA.dValue = static_cast<uint16_t>(kK);
    ndA.srcNdMatrixStride = 0U;
    ndA.srcDValue = static_cast<uint16_t>(kK);
    ndA.dstNzC0Stride = static_cast<uint16_t>(kMT);
    ndA.dstNzNStride = 1U;
    ndA.dstNzMatrixStride = 0U;
    DataCopy(aSlot, qGm[static_cast<uint64_t>(row0) * kHeads * kK], ndA);
}

__aicore__ inline void LoadAFull(LocalTensor<half> aL0, LocalTensor<half> aL1Slot)
{
    LoadData2DParams p{};
    p.startIndex = 0;
    p.repeatTimes = static_cast<uint8_t>(kKFrac);
    p.srcStride = static_cast<uint16_t>(kMTFrac);
    p.dstGap = 0;
    p.ifTranspose = false;
    LoadData(aL0[0U], aL1Slot[0U], p);
    LoadData(aL0[kKFrac * 256U], aL1Slot[256U], p);
}

__aicore__ inline void LoadBFull(LocalTensor<half> bL0, LocalTensor<half> bL1Strip)
{
    LoadData2DParams p{};
    p.startIndex = 0;
    p.repeatTimes = static_cast<uint8_t>(kKFrac * kNTFrac);
    p.srcStride = 1;
    p.dstGap = 0;
    p.ifTranspose = false;
    LoadData(bL0, bL1Strip, p);
}

// =============================================================================
// Pure-RVEC Vector Functions (Reg::LocalMemBar only, ZERO VF BAR.V)
// =============================================================================
__simd_vf__ inline void InitIotaU16VF(__ubuf__ uint16_t* iotaPtr)
{
    auto all16 = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<int16_t> ar16;
    Reg::Arange(ar16, int16_t(0));
    auto& baseV = reinterpret_cast<Reg::RegTensor<uint16_t>&>(ar16);
    Reg::RegTensor<uint16_t> stepV;
    Reg::Duplicate(stepV, uint16_t(128U), all16);
    for (uint32_t c = 0U; c < kMaxPools; c += 128U) {
        Reg::StoreAlign(iotaPtr + c, baseV, all16);
        Reg::Add(baseV, baseV, stepV, all16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void FillPrefixCompactVF(__ubuf__ uint16_t* dst, uint32_t complete)
{
    auto all16 = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<int16_t> ar16;
    Reg::Arange(ar16, int16_t(0));
    auto& a16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(ar16);
    Reg::RegTensor<uint16_t> base, idx, lim, sentinel, out;
    Reg::MaskReg valid;
    Reg::Duplicate(lim, static_cast<uint16_t>(complete), all16);
    Reg::Duplicate(sentinel, uint16_t(0xFFFFU), all16);
    for (uint32_t seg = 0U; seg < 4U; ++seg) {
        Reg::Duplicate(base, static_cast<uint16_t>(seg * 128U), all16);
        Reg::Or(idx, base, a16, all16);
        Reg::Compare<uint16_t, CMPMODE::LT>(valid, idx, lim, all16);
        Reg::Select(out, idx, sentinel, valid);
        Reg::StoreAlign(dst + seg * 128U, out, all16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void FillPrefixBitsVF(__ubuf__ uint8_t* dstBytes, uint32_t complete, uint32_t activeBytes)
{
    auto all8 = Reg::CreateMask<uint8_t>();
    Reg::RegTensor<uint8_t> zeroV;
    Reg::Duplicate(zeroV, uint8_t(0), all8);
    uint32_t rem = complete;
    auto m0 = Reg::UpdateMask<uint8_t>(rem);
    auto m1 = Reg::UpdateMask<uint8_t>(rem);
    Reg::StoreAlign<uint8_t>(dstBytes, m0);
    Reg::StoreAlign<uint8_t>(dstBytes + 32U, m1);
    for (uint32_t off = 64U; off < activeBytes; off += 32U) {
        Reg::MaskReg zm;
        Reg::Compare<uint8_t, CMPMODE::NE>(zm, zeroV, zeroV, all8);
        Reg::StoreAlign<uint8_t>(dstBytes + off, zm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Compute exact QsaIndexTopK score S[p] = (((relu(h0) + relu(h1)) + relu(h2)) + relu(h3)) in FP32
// for p < complete, and -1.0f for p in [complete, activeCols). Bit-exact with SumFour!
__simd_vf__ inline void ComputeRowScoresVF(__ubuf__ half* inPtr, __ubuf__ float* sPtr, __ubuf__ float* maxOut,
                                           uint32_t complete, uint32_t activeCols, uint32_t headStride)
{
    auto all = Reg::CreateMask<float>();
    auto allI = Reg::CreateMask<int32_t>();
    auto oneLane = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    Reg::RegTensor<float> zeroV, negOneV, rowMaxV;
    Reg::Duplicate(zeroV, 0.0f, all);
    Reg::Duplicate(negOneV, -1.0f, all);
    Reg::Duplicate(rowMaxV, 0.0f, all);

    const uint32_t fullEnd = complete & ~63U;
    __ubuf__ half* p0 = inPtr + 0U * headStride;
    __ubuf__ half* p1 = inPtr + 1U * headStride;
    __ubuf__ half* p2 = inPtr + 2U * headStride;
    __ubuf__ half* p3 = inPtr + 3U * headStride;

    for (uint32_t c = 0U; c < fullEnd; c += 64U) {
        Reg::RegTensor<half> h0, h1, h2, h3;
        Reg::RegTensor<float> f0, f1, f2, f3, r0, r1, r2, r3, s01, s012, sAll;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, p0 + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, p1 + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h2, p2 + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h3, p3 + c);
        Reg::Cast<float, half, kH2F>(f0, h0, all);
        Reg::Cast<float, half, kH2F>(f1, h1, all);
        Reg::Cast<float, half, kH2F>(f2, h2, all);
        Reg::Cast<float, half, kH2F>(f3, h3, all);
        Reg::Max(r0, f0, zeroV, all);
        Reg::Max(r1, f1, zeroV, all);
        Reg::Max(r2, f2, zeroV, all);
        Reg::Max(r3, f3, zeroV, all);
        Reg::Add(s01, r0, r1, all);
        Reg::Add(s012, s01, r2, all);
        Reg::Add(sAll, s012, r3, all);
        Reg::StoreAlign(sPtr + c, sAll, all);
        Reg::Max(rowMaxV, rowMaxV, sAll, all);
    }

    uint32_t padStart = fullEnd;
    if (fullEnd < complete) {
        const uint32_t c = fullEnd;
        const int32_t rem = static_cast<int32_t>(complete - fullEnd);
        Reg::RegTensor<half> h0, h1, h2, h3;
        Reg::RegTensor<float> f0, f1, f2, f3, r0, r1, r2, r3, s01, s012, sAll, sMasked;
        Reg::RegTensor<int32_t> idxI;
        Reg::MaskReg valid;
        Reg::Arange(idxI, int32_t(0));
        Reg::Compares<int32_t, CMPMODE::LT>(valid, idxI, rem, allI);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, p0 + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, p1 + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h2, p2 + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h3, p3 + c);
        Reg::Cast<float, half, kH2F>(f0, h0, all);
        Reg::Cast<float, half, kH2F>(f1, h1, all);
        Reg::Cast<float, half, kH2F>(f2, h2, all);
        Reg::Cast<float, half, kH2F>(f3, h3, all);
        Reg::Max(r0, f0, zeroV, all);
        Reg::Max(r1, f1, zeroV, all);
        Reg::Max(r2, f2, zeroV, all);
        Reg::Max(r3, f3, zeroV, all);
        Reg::Add(s01, r0, r1, all);
        Reg::Add(s012, s01, r2, all);
        Reg::Add(sAll, s012, r3, all);
        Reg::Select<float>(sMasked, sAll, negOneV, valid);
        Reg::StoreAlign(sPtr + c, sMasked, all);
        Reg::Max(rowMaxV, rowMaxV, sMasked, all);
        padStart = fullEnd + 64U;
    }
    for (uint32_t c = padStart; c < activeCols; c += 64U) {
        Reg::StoreAlign(sPtr + c, negOneV, all);
    }

    Reg::RegTensor<float> redMax;
    Reg::ReduceMax(redMax, rowMaxV, all);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(maxOut + 0U, redMax, oneLane);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Fused ComputeRowScores + Pass-1 Count7Pivots in ONE pass over S.
__simd_vf__ inline void ComputeScoresAndCount7VF(__ubuf__ half* inPtr, __ubuf__ float* sPtr, __ubuf__ float* maxOut,
                                                 __ubuf__ int32_t* cntOut, float q0, float q1, float q2, float q3,
                                                 float q4, float q5, float q6, uint32_t complete, uint32_t activeCols,
                                                 uint32_t headStride)
{
    auto all = Reg::CreateMask<float>();
    auto allI = Reg::CreateMask<int32_t>();
    auto oneLane = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    Reg::RegTensor<float> zeroV, oneV, negOneV, rowMaxV;
    Reg::RegTensor<float> a0, a1, a2, a3, a4, a5, a6;
    Reg::Duplicate(zeroV, 0.0f, all);
    Reg::Duplicate(oneV, 1.0f, all);
    Reg::Duplicate(negOneV, -1.0f, all);
    Reg::Duplicate(rowMaxV, 0.0f, all);
    Reg::Duplicate(a0, 0.0f, all);
    Reg::Duplicate(a1, 0.0f, all);
    Reg::Duplicate(a2, 0.0f, all);
    Reg::Duplicate(a3, 0.0f, all);
    Reg::Duplicate(a4, 0.0f, all);
    Reg::Duplicate(a5, 0.0f, all);
    Reg::Duplicate(a6, 0.0f, all);

    const uint32_t fullEnd = complete & ~63U;
    __ubuf__ half* p0 = inPtr + 0U * headStride;
    __ubuf__ half* p1 = inPtr + 1U * headStride;
    __ubuf__ half* p2 = inPtr + 2U * headStride;
    __ubuf__ half* p3 = inPtr + 3U * headStride;

    for (uint32_t c = 0U; c < fullEnd; c += 64U) {
        Reg::RegTensor<half> h0, h1, h2, h3;
        Reg::RegTensor<float> f0, f1, f2, f3, r0, r1, r2, r3, s01, s012, sAll;
        Reg::MaskReg m;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, p0 + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, p1 + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h2, p2 + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h3, p3 + c);
        Reg::Cast<float, half, kH2F>(f0, h0, all);
        Reg::Cast<float, half, kH2F>(f1, h1, all);
        Reg::Cast<float, half, kH2F>(f2, h2, all);
        Reg::Cast<float, half, kH2F>(f3, h3, all);
        Reg::Max(r0, f0, zeroV, all);
        Reg::Max(r1, f1, zeroV, all);
        Reg::Max(r2, f2, zeroV, all);
        Reg::Max(r3, f3, zeroV, all);
        Reg::Add(s01, r0, r1, all);
        Reg::Add(s012, s01, r2, all);
        Reg::Add(sAll, s012, r3, all);
        Reg::StoreAlign(sPtr + c, sAll, all);
        Reg::Max(rowMaxV, rowMaxV, sAll, all);
        Reg::Compares<float, CMPMODE::GT>(m, sAll, q0, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a0, a0, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sAll, q1, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a1, a1, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sAll, q2, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a2, a2, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sAll, q3, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a3, a3, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sAll, q4, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a4, a4, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sAll, q5, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a5, a5, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sAll, q6, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a6, a6, oneV, m);
    }

    uint32_t padStart = fullEnd;
    if (fullEnd < complete) {
        const uint32_t c = fullEnd;
        const int32_t rem = static_cast<int32_t>(complete - fullEnd);
        Reg::RegTensor<half> h0, h1, h2, h3;
        Reg::RegTensor<float> f0, f1, f2, f3, r0, r1, r2, r3, s01, s012, sAll, sMasked;
        Reg::RegTensor<int32_t> idxI;
        Reg::MaskReg valid, m;
        Reg::Arange(idxI, int32_t(0));
        Reg::Compares<int32_t, CMPMODE::LT>(valid, idxI, rem, allI);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, p0 + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, p1 + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h2, p2 + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h3, p3 + c);
        Reg::Cast<float, half, kH2F>(f0, h0, all);
        Reg::Cast<float, half, kH2F>(f1, h1, all);
        Reg::Cast<float, half, kH2F>(f2, h2, all);
        Reg::Cast<float, half, kH2F>(f3, h3, all);
        Reg::Max(r0, f0, zeroV, all);
        Reg::Max(r1, f1, zeroV, all);
        Reg::Max(r2, f2, zeroV, all);
        Reg::Max(r3, f3, zeroV, all);
        Reg::Add(s01, r0, r1, all);
        Reg::Add(s012, s01, r2, all);
        Reg::Add(sAll, s012, r3, all);
        Reg::Select<float>(sMasked, sAll, negOneV, valid);
        Reg::StoreAlign(sPtr + c, sMasked, all);
        Reg::Max(rowMaxV, rowMaxV, sMasked, all);
        Reg::Compares<float, CMPMODE::GT>(m, sMasked, q0, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a0, a0, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sMasked, q1, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a1, a1, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sMasked, q2, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a2, a2, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sMasked, q3, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a3, a3, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sMasked, q4, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a4, a4, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sMasked, q5, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a5, a5, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sMasked, q6, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a6, a6, oneV, m);
        padStart = fullEnd + 64U;
    }
    for (uint32_t c = padStart; c < activeCols; c += 64U) {
        Reg::StoreAlign(sPtr + c, negOneV, all);
    }

    Reg::RegTensor<float> redMax, r0, r1, r2, r3, r4, r5, r6;
    Reg::RegTensor<int32_t> iv;
    Reg::ReduceMax(redMax, rowMaxV, all);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(maxOut + 0U, redMax, oneLane);
    Reg::ReduceSum(r0, a0, all);
    Reg::Cast<int32_t, float, kCountCast>(iv, r0, oneLane);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(cntOut + 0U, iv, oneLane);
    Reg::ReduceSum(r1, a1, all);
    Reg::Cast<int32_t, float, kCountCast>(iv, r1, oneLane);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(cntOut + 1U, iv, oneLane);
    Reg::ReduceSum(r2, a2, all);
    Reg::Cast<int32_t, float, kCountCast>(iv, r2, oneLane);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(cntOut + 2U, iv, oneLane);
    Reg::ReduceSum(r3, a3, all);
    Reg::Cast<int32_t, float, kCountCast>(iv, r3, oneLane);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(cntOut + 3U, iv, oneLane);
    Reg::ReduceSum(r4, a4, all);
    Reg::Cast<int32_t, float, kCountCast>(iv, r4, oneLane);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(cntOut + 4U, iv, oneLane);
    Reg::ReduceSum(r5, a5, all);
    Reg::Cast<int32_t, float, kCountCast>(iv, r5, oneLane);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(cntOut + 5U, iv, oneLane);
    Reg::ReduceSum(r6, a6, all);
    Reg::Cast<int32_t, float, kCountCast>(iv, r6, oneLane);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(cntOut + 6U, iv, oneLane);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void Count7PivotsVF(__ubuf__ float* arrPtr, __ubuf__ int32_t* cntOut, float p0, float p1, float p2,
                                       float p3, float p4, float p5, float p6, uint32_t countCols)
{
    auto all = Reg::CreateMask<float>();
    auto oneLane = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    Reg::RegTensor<float> oneV, a0, a1, a2, a3, a4, a5, a6;
    Reg::Duplicate(oneV, 1.0f, all);
    Reg::Duplicate(a0, 0.0f, all);
    Reg::Duplicate(a1, 0.0f, all);
    Reg::Duplicate(a2, 0.0f, all);
    Reg::Duplicate(a3, 0.0f, all);
    Reg::Duplicate(a4, 0.0f, all);
    Reg::Duplicate(a5, 0.0f, all);
    Reg::Duplicate(a6, 0.0f, all);

    for (uint32_t c = 0U; c < countCols; c += 64U) {
        Reg::RegTensor<float> sv;
        Reg::MaskReg m;
        Reg::LoadAlign(sv, arrPtr + c);
        Reg::Compares<float, CMPMODE::GT>(m, sv, p0, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a0, a0, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sv, p1, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a1, a1, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sv, p2, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a2, a2, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sv, p3, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a3, a3, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sv, p4, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a4, a4, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sv, p5, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a5, a5, oneV, m);
        Reg::Compares<float, CMPMODE::GT>(m, sv, p6, all);
        Reg::Add<float, Reg::MaskMergeMode::MERGING>(a6, a6, oneV, m);
    }

    Reg::RegTensor<float> r0, r1, r2, r3, r4, r5, r6;
    Reg::RegTensor<int32_t> iv;
    Reg::ReduceSum(r0, a0, all);
    Reg::Cast<int32_t, float, kCountCast>(iv, r0, oneLane);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(cntOut + 0U, iv, oneLane);
    Reg::ReduceSum(r1, a1, all);
    Reg::Cast<int32_t, float, kCountCast>(iv, r1, oneLane);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(cntOut + 1U, iv, oneLane);
    Reg::ReduceSum(r2, a2, all);
    Reg::Cast<int32_t, float, kCountCast>(iv, r2, oneLane);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(cntOut + 2U, iv, oneLane);
    Reg::ReduceSum(r3, a3, all);
    Reg::Cast<int32_t, float, kCountCast>(iv, r3, oneLane);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(cntOut + 3U, iv, oneLane);
    Reg::ReduceSum(r4, a4, all);
    Reg::Cast<int32_t, float, kCountCast>(iv, r4, oneLane);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(cntOut + 4U, iv, oneLane);
    Reg::ReduceSum(r5, a5, all);
    Reg::Cast<int32_t, float, kCountCast>(iv, r5, oneLane);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(cntOut + 5U, iv, oneLane);
    Reg::ReduceSum(r6, a6, all);
    Reg::Cast<int32_t, float, kCountCast>(iv, r6, oneLane);
    Reg::DataCopy<int32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(cntOut + 6U, iv, oneLane);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// =============================================================================
// 4x-Unrolled Squeeze + 2x-ILP In-Register Bitonic Sorting Networks
// =============================================================================
struct BitonicCtx64 {
    Reg::RegTensor<uint16_t> i0, i1, i2, i3, i4, i5;
    Reg::MaskReg m0, m1, m2, m3, m4, m5;
};

__simd_callee__ inline void MakeBitonicAxis(Reg::RegTensor<uint16_t>& dstIdx, Reg::MaskReg& dstMask,
                                            Reg::RegTensor<uint16_t>& base16, Reg::RegTensor<int32_t>& lanes32,
                                            uint32_t j)
{
    auto allI = Reg::CreateMask<int32_t>();
    auto allU16 = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<uint16_t> xorC;
    Reg::Duplicate(xorC, static_cast<uint16_t>(2U * j), allU16);
    Reg::Xor(dstIdx, base16, xorC, allU16);

    Reg::RegTensor<int32_t> jC, tj;
    Reg::Duplicate(jC, static_cast<int32_t>(j), allI);
    Reg::And(tj, lanes32, jC, allI);
    Reg::Compares<int32_t, CMPMODE::EQ>(dstMask, tj, int32_t(0), allI);
}

__simd_callee__ inline void InitBitonicCtx64(BitonicCtx64& c)
{
    Reg::RegTensor<int16_t> ar16;
    Reg::Arange(ar16, int16_t(0));
    auto& base16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(ar16);
    Reg::RegTensor<int32_t> lanes32;
    Reg::Arange(lanes32, int32_t(0));

    MakeBitonicAxis(c.i0, c.m0, base16, lanes32, 1U);
    MakeBitonicAxis(c.i1, c.m1, base16, lanes32, 2U);
    MakeBitonicAxis(c.i2, c.m2, base16, lanes32, 4U);
    MakeBitonicAxis(c.i3, c.m3, base16, lanes32, 8U);
    MakeBitonicAxis(c.i4, c.m4, base16, lanes32, 16U);
    MakeBitonicAxis(c.i5, c.m5, base16, lanes32, 32U);
}

template <bool Desc>
__simd_callee__ inline void BitonicStep(Reg::RegTensor<float>& v, Reg::RegTensor<uint16_t>& idxJ, Reg::MaskReg& mk,
                                        Reg::MaskReg& mj)
{
    auto all = Reg::CreateMask<float>();
    auto allI = Reg::CreateMask<int32_t>();
    Reg::RegTensor<float> partner, vMax, vMin;
    Reg::MaskReg diffMask;
    Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(partner),
                                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(v), idxJ);
    Reg::Max(vMax, v, partner, all);
    Reg::Min(vMin, v, partner, all);
    Reg::Xor(diffMask, mk, mj, allI);
    if constexpr (Desc) {
        Reg::Select<float>(v, vMin, vMax, diffMask);
    } else {
        Reg::Select<float>(v, vMax, vMin, diffMask);
    }
}

template <bool Desc>
__simd_callee__ inline void BitonicMergeStep(Reg::RegTensor<float>& v, Reg::RegTensor<uint16_t>& idxJ, Reg::MaskReg& mj)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> partner, vMax, vMin;
    Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(partner),
                                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(v), idxJ);
    Reg::Max(vMax, v, partner, all);
    Reg::Min(vMin, v, partner, all);
    if constexpr (Desc) {
        Reg::Select<float>(v, vMax, vMin, mj);
    } else {
        Reg::Select<float>(v, vMin, vMax, mj);
    }
}

template <bool Desc0, bool Desc1>
__simd_callee__ inline void BitonicStepDual(Reg::RegTensor<float>& v0, Reg::RegTensor<float>& v1,
                                            Reg::RegTensor<uint16_t>& idxJ, Reg::MaskReg& mk, Reg::MaskReg& mj)
{
    auto all = Reg::CreateMask<float>();
    auto allI = Reg::CreateMask<int32_t>();
    Reg::RegTensor<float> p0, p1, max0, max1, min0, min1;
    Reg::MaskReg diffMask;
    Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(p0),
                                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(v0), idxJ);
    Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(p1),
                                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(v1), idxJ);
    Reg::Xor(diffMask, mk, mj, allI);
    Reg::Max(max0, v0, p0, all);
    Reg::Max(max1, v1, p1, all);
    Reg::Min(min0, v0, p0, all);
    Reg::Min(min1, v1, p1, all);
    if constexpr (Desc0) {
        Reg::Select<float>(v0, min0, max0, diffMask);
    } else {
        Reg::Select<float>(v0, max0, min0, diffMask);
    }
    if constexpr (Desc1) {
        Reg::Select<float>(v1, min1, max1, diffMask);
    } else {
        Reg::Select<float>(v1, max1, min1, diffMask);
    }
}

template <bool Desc0, bool Desc1>
__simd_callee__ inline void BitonicMergeStepDual(Reg::RegTensor<float>& v0, Reg::RegTensor<float>& v1,
                                                 Reg::RegTensor<uint16_t>& idxJ, Reg::MaskReg& mj)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> p0, p1, max0, max1, min0, min1;
    Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(p0),
                                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(v0), idxJ);
    Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(p1),
                                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(v1), idxJ);
    Reg::Max(max0, v0, p0, all);
    Reg::Max(max1, v1, p1, all);
    Reg::Min(min0, v0, p0, all);
    Reg::Min(min1, v1, p1, all);
    if constexpr (Desc0) {
        Reg::Select<float>(v0, max0, min0, mj);
    } else {
        Reg::Select<float>(v0, min0, max0, mj);
    }
    if constexpr (Desc1) {
        Reg::Select<float>(v1, max1, min1, mj);
    } else {
        Reg::Select<float>(v1, min1, max1, mj);
    }
}

template <bool Desc>
__simd_callee__ inline void BitonicMerge64(Reg::RegTensor<float>& v, BitonicCtx64& c)
{
    BitonicMergeStep<Desc>(v, c.i5, c.m5);
    BitonicMergeStep<Desc>(v, c.i4, c.m4);
    BitonicMergeStep<Desc>(v, c.i3, c.m3);
    BitonicMergeStep<Desc>(v, c.i2, c.m2);
    BitonicMergeStep<Desc>(v, c.i1, c.m1);
    BitonicMergeStep<Desc>(v, c.i0, c.m0);
}

template <bool Desc>
__simd_callee__ inline void BitonicSort64(Reg::RegTensor<float>& v, BitonicCtx64& c)
{
    BitonicStep<Desc>(v, c.i0, c.m1, c.m0);
    BitonicStep<Desc>(v, c.i1, c.m2, c.m1);
    BitonicStep<Desc>(v, c.i0, c.m2, c.m0);
    BitonicStep<Desc>(v, c.i2, c.m3, c.m2);
    BitonicStep<Desc>(v, c.i1, c.m3, c.m1);
    BitonicStep<Desc>(v, c.i0, c.m3, c.m0);
    BitonicStep<Desc>(v, c.i3, c.m4, c.m3);
    BitonicStep<Desc>(v, c.i2, c.m4, c.m2);
    BitonicStep<Desc>(v, c.i1, c.m4, c.m1);
    BitonicStep<Desc>(v, c.i0, c.m4, c.m0);
    BitonicStep<Desc>(v, c.i4, c.m5, c.m4);
    BitonicStep<Desc>(v, c.i3, c.m5, c.m3);
    BitonicStep<Desc>(v, c.i2, c.m5, c.m2);
    BitonicStep<Desc>(v, c.i1, c.m5, c.m1);
    BitonicStep<Desc>(v, c.i0, c.m5, c.m0);
    BitonicMerge64<Desc>(v, c);
}

template <bool Desc0, bool Desc1>
__simd_callee__ inline void BitonicSortDual64(Reg::RegTensor<float>& v0, Reg::RegTensor<float>& v1, BitonicCtx64& c)
{
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i0, c.m1, c.m0);
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i1, c.m2, c.m1);
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i0, c.m2, c.m0);
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i2, c.m3, c.m2);
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i1, c.m3, c.m1);
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i0, c.m3, c.m0);
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i3, c.m4, c.m3);
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i2, c.m4, c.m2);
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i1, c.m4, c.m1);
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i0, c.m4, c.m0);
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i4, c.m5, c.m4);
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i3, c.m5, c.m3);
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i2, c.m5, c.m2);
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i1, c.m5, c.m1);
    BitonicStepDual<Desc0, Desc1>(v0, v1, c.i0, c.m5, c.m0);
    BitonicMergeStepDual<Desc0, Desc1>(v0, v1, c.i5, c.m5);
    BitonicMergeStepDual<Desc0, Desc1>(v0, v1, c.i4, c.m4);
    BitonicMergeStepDual<Desc0, Desc1>(v0, v1, c.i3, c.m3);
    BitonicMergeStepDual<Desc0, Desc1>(v0, v1, c.i2, c.m2);
    BitonicMergeStepDual<Desc0, Desc1>(v0, v1, c.i1, c.m1);
    BitonicMergeStepDual<Desc0, Desc1>(v0, v1, c.i0, c.m0);
}

__simd_callee__ inline void SqueezeRangeBody(__ubuf__ float* sPtr, __ubuf__ float* candPtr, float loVal, float hiVal,
                                             uint32_t activeCols)
{
    auto all = Reg::CreateMask<float>();
    auto allI = Reg::CreateMask<int32_t>();
    Reg::UnalignRegForStore ureg;
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    __ubuf__ uint32_t* dstCur = reinterpret_cast<__ubuf__ uint32_t*>(candPtr);
    for (uint32_t c = 0U; c < activeCols; c += 256U) {
        Reg::RegTensor<float> sv0, sv1;
        Reg::RegTensor<uint32_t> q0, q1;
        Reg::MaskReg l, h, m;

        Reg::LoadAlign(sv0, sPtr + c + 0U);
        Reg::LoadAlign(sv1, sPtr + c + 64U);
        Reg::Compares<float, CMPMODE::GT>(l, sv0, loVal, all);
        Reg::Compares<float, CMPMODE::LE>(h, sv0, hiVal, all);
        Reg::And(m, l, h, allI);
        Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(q0, reinterpret_cast<Reg::RegTensor<uint32_t>&>(sv0), m);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstCur, q0, ureg);

        Reg::Compares<float, CMPMODE::GT>(l, sv1, loVal, all);
        Reg::Compares<float, CMPMODE::LE>(h, sv1, hiVal, all);
        Reg::And(m, l, h, allI);
        Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(q1, reinterpret_cast<Reg::RegTensor<uint32_t>&>(sv1), m);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstCur, q1, ureg);

        Reg::LoadAlign(sv0, sPtr + c + 128U);
        Reg::LoadAlign(sv1, sPtr + c + 192U);
        Reg::Compares<float, CMPMODE::GT>(l, sv0, loVal, all);
        Reg::Compares<float, CMPMODE::LE>(h, sv0, hiVal, all);
        Reg::And(m, l, h, allI);
        Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(q0, reinterpret_cast<Reg::RegTensor<uint32_t>&>(sv0), m);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstCur, q0, ureg);

        Reg::Compares<float, CMPMODE::GT>(l, sv1, loVal, all);
        Reg::Compares<float, CMPMODE::LE>(h, sv1, hiVal, all);
        Reg::And(m, l, h, allI);
        Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(q1, reinterpret_cast<Reg::RegTensor<uint32_t>&>(sv1), m);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstCur, q1, ureg);
    }
    Reg::StoreUnAlignPost(dstCur, ureg);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void SqueezeRangeOnlyVF(__ubuf__ float* sPtr, __ubuf__ float* candPtr, float loVal, float hiVal,
                                           uint32_t activeCols)
{
    SqueezeRangeBody(sPtr, candPtr, loVal, hiVal, activeCols);
}

__simd_vf__ inline void BitonicSort2x64VF(__ubuf__ float* cand0, __ubuf__ float* cand1, uint32_t mid0, uint32_t mid1)
{
    auto all = Reg::CreateMask<float>();
    auto allI = Reg::CreateMask<int32_t>();
    Reg::RegTensor<float> negOneV, v0, v1;
    Reg::Duplicate(negOneV, -1.0f, all);
    Reg::LoadAlign(v0, cand0);
    Reg::LoadAlign(v1, cand1);

    Reg::RegTensor<int32_t> lanes;
    Reg::Arange(lanes, int32_t(0));
    if (mid0 < 64U) {
        Reg::MaskReg valid0;
        Reg::Compares<int32_t, CMPMODE::LT>(valid0, lanes, static_cast<int32_t>(mid0), allI);
        Reg::Select<float>(v0, v0, negOneV, valid0);
    }
    if (mid1 < 64U) {
        Reg::MaskReg valid1;
        Reg::Compares<int32_t, CMPMODE::LT>(valid1, lanes, static_cast<int32_t>(mid1), allI);
        Reg::Select<float>(v1, v1, negOneV, valid1);
    }

    BitonicCtx64 ctx;
    InitBitonicCtx64(ctx);
    BitonicSortDual64<true, true>(v0, v1, ctx);
    Reg::StoreAlign(cand0, v0, all);
    Reg::StoreAlign(cand1, v1, all);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void SqueezeAndSort64VF(__ubuf__ float* sPtr, __ubuf__ float* candPtr, float loVal, float hiVal,
                                           uint32_t activeCols, uint32_t expectedMid)
{
    SqueezeRangeBody(sPtr, candPtr, loVal, hiVal, activeCols);
    auto all = Reg::CreateMask<float>();
    auto allI = Reg::CreateMask<int32_t>();
    Reg::RegTensor<float> negOneV, v0;
    Reg::Duplicate(negOneV, -1.0f, all);
    Reg::LoadAlign(v0, candPtr);
    if (expectedMid < 64U) {
        Reg::RegTensor<int32_t> lanes;
        Reg::MaskReg valid;
        Reg::Arange(lanes, int32_t(0));
        Reg::Compares<int32_t, CMPMODE::LT>(valid, lanes, static_cast<int32_t>(expectedMid), allI);
        Reg::Select<float>(v0, v0, negOneV, valid);
    }
    BitonicCtx64 ctx;
    InitBitonicCtx64(ctx);
    BitonicSort64<true>(v0, ctx);
    Reg::StoreAlign(candPtr, v0, all);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void SqueezeAndSort128VF(__ubuf__ float* sPtr, __ubuf__ float* candPtr, __ubuf__ float* metaOut,
                                            float loVal, float hiVal, uint32_t activeCols, uint32_t expectedMid,
                                            uint32_t kRem)
{
    SqueezeRangeBody(sPtr, candPtr, loVal, hiVal, activeCols);

    auto all = Reg::CreateMask<float>();
    auto allI = Reg::CreateMask<int32_t>();
    auto oneLane = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    Reg::RegTensor<float> negOneV, v0, v1;
    Reg::Duplicate(negOneV, -1.0f, all);
    Reg::LoadAlign(v0, candPtr);
    Reg::LoadAlign(v1, candPtr + 64U);
    if (expectedMid < 128U) {
        const int32_t rem = static_cast<int32_t>(expectedMid - 64U);
        Reg::RegTensor<int32_t> lanes;
        Reg::MaskReg valid;
        Reg::Arange(lanes, int32_t(0));
        Reg::Compares<int32_t, CMPMODE::LT>(valid, lanes, rem, allI);
        Reg::Select<float>(v1, v1, negOneV, valid);
    }

    BitonicCtx64 ctx;
    InitBitonicCtx64(ctx);
    BitonicSortDual64<true, false>(v0, v1, ctx);

    Reg::RegTensor<float> hiV, loV;
    Reg::Max(hiV, v0, v1, all);
    Reg::Min(loV, v0, v1, all);

    if (kRem <= 64U) {
        BitonicMerge64<true>(hiV, ctx);
        Reg::StoreAlign(candPtr, hiV, all);
        Reg::RegTensor<float> loMax;
        Reg::ReduceMax(loMax, loV, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(metaOut, loMax, oneLane);
    } else {
        BitonicMerge64<true>(loV, ctx);
        Reg::StoreAlign(candPtr, loV, all);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(metaOut, negOneV, oneLane);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// 128-lane uint16 stream compaction (2x unrolled = 256 pools/iter, strictly ascending output).
// CmpKind: 0 = GT (S > thresh), 1 = GE (S >= thresh), 2 = EQ (S == thresh)
template <uint32_t CmpKind>
__simd_vf__ inline void CompactIndicesU16VF(__ubuf__ float* sPtr, __ubuf__ uint16_t* iota16Ptr,
                                            __ubuf__ uint16_t* dstPtr, float thresh, uint32_t activeCols)
{
    auto allF = Reg::CreateMask<float>();
    Reg::UnalignRegForStore ureg;
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    __ubuf__ uint16_t* dstCur = dstPtr;
    for (uint32_t c = 0U; c < activeCols; c += 256U) {
        Reg::RegTensor<float> sv0, sv1, sv2, sv3;
        Reg::RegTensor<uint16_t> iv0, iv1, q0, q1;
        Reg::MaskReg m0, m1, m2, m3, p0, p1, unused;

        Reg::LoadAlign(sv0, sPtr + c + 0U);
        Reg::LoadAlign(sv1, sPtr + c + 64U);
        Reg::LoadAlign(iv0, iota16Ptr + c + 0U);
        if constexpr (CmpKind == 0U) {
            Reg::Compares<float, CMPMODE::GT>(m0, sv0, thresh, allF);
            Reg::Compares<float, CMPMODE::GT>(m1, sv1, thresh, allF);
        } else if constexpr (CmpKind == 1U) {
            Reg::Compares<float, CMPMODE::GE>(m0, sv0, thresh, allF);
            Reg::Compares<float, CMPMODE::GE>(m1, sv1, thresh, allF);
        } else {
            Reg::Compares<float, CMPMODE::EQ>(m0, sv0, thresh, allF);
            Reg::Compares<float, CMPMODE::EQ>(m1, sv1, thresh, allF);
        }
        Reg::DeInterleave<uint8_t>(p0, unused, m0, m1);
        Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(q0, iv0, p0);
        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstCur, q0, ureg);

        Reg::LoadAlign(sv2, sPtr + c + 128U);
        Reg::LoadAlign(sv3, sPtr + c + 192U);
        Reg::LoadAlign(iv1, iota16Ptr + c + 128U);
        if constexpr (CmpKind == 0U) {
            Reg::Compares<float, CMPMODE::GT>(m2, sv2, thresh, allF);
            Reg::Compares<float, CMPMODE::GT>(m3, sv3, thresh, allF);
        } else if constexpr (CmpKind == 1U) {
            Reg::Compares<float, CMPMODE::GE>(m2, sv2, thresh, allF);
            Reg::Compares<float, CMPMODE::GE>(m3, sv3, thresh, allF);
        } else {
            Reg::Compares<float, CMPMODE::EQ>(m2, sv2, thresh, allF);
            Reg::Compares<float, CMPMODE::EQ>(m3, sv3, thresh, allF);
        }
        Reg::DeInterleave<uint8_t>(p1, unused, m2, m3);
        Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(q1, iv1, p1);
        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstCur, q1, ureg);
    }
    Reg::StoreUnAlignPost(dstCur, ureg);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Single-pass strictly ascending tie-breaking compaction: (S > thresh) || (S == thresh && idx <= cutoffEqIdx)
__simd_vf__ inline void CompactIndicesTieU16VF(__ubuf__ float* sPtr, __ubuf__ uint16_t* iota16Ptr,
                                               __ubuf__ uint16_t* dstPtr, float thresh, uint16_t cutoffEqIdx,
                                               uint32_t activeCols)
{
    auto allF = Reg::CreateMask<float>();
    auto allU16 = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<uint16_t> cutV;
    Reg::Duplicate(cutV, cutoffEqIdx, allU16);
    Reg::UnalignRegForStore ureg;
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    __ubuf__ uint16_t* dstCur = dstPtr;
    for (uint32_t c = 0U; c < activeCols; c += 128U) {
        Reg::RegTensor<float> sv0, sv1;
        Reg::RegTensor<uint16_t> iv, q;
        Reg::MaskReg g0, g1, e0, e1, gt16, eq16, le16, eqTake, take, unused;

        Reg::LoadAlign(sv0, sPtr + c + 0U);
        Reg::LoadAlign(sv1, sPtr + c + 64U);
        Reg::LoadAlign(iv, iota16Ptr + c);
        Reg::Compares<float, CMPMODE::GT>(g0, sv0, thresh, allF);
        Reg::Compares<float, CMPMODE::GT>(g1, sv1, thresh, allF);
        Reg::DeInterleave<uint8_t>(gt16, unused, g0, g1);
        Reg::Compares<float, CMPMODE::EQ>(e0, sv0, thresh, allF);
        Reg::Compares<float, CMPMODE::EQ>(e1, sv1, thresh, allF);
        Reg::DeInterleave<uint8_t>(eq16, unused, e0, e1);
        Reg::Compare<uint16_t, CMPMODE::LE>(le16, iv, cutV, allU16);
        Reg::And(eqTake, eq16, le16, allU16);
        Reg::Or(take, gt16, eqTake, allU16);
        Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(q, iv, take);
        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(dstCur, q, ureg);
    }
    Reg::StoreUnAlignPost(dstCur, ureg);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Bitmask output VFs for compactIds == 0
template <uint32_t CmpKind>
__simd_vf__ inline void EmitBitmaskVF(__ubuf__ float* sPtr, __ubuf__ uint8_t* dstBytes, float thresh,
                                      uint32_t activeCols, uint32_t activeBytes)
{
    auto allF = Reg::CreateMask<float>();
    auto all8 = Reg::CreateMask<uint8_t>();
    Reg::RegTensor<uint8_t> zeroV;
    Reg::Duplicate(zeroV, uint8_t(0), all8);
    for (uint32_t c = 0U; c < activeCols; c += 128U) {
        Reg::RegTensor<float> sv0, sv1;
        Reg::MaskReg m0, m1, p, unused;
        Reg::LoadAlign(sv0, sPtr + c + 0U);
        Reg::LoadAlign(sv1, sPtr + c + 64U);
        if constexpr (CmpKind == 0U) {
            Reg::Compares<float, CMPMODE::GT>(m0, sv0, thresh, allF);
            Reg::Compares<float, CMPMODE::GT>(m1, sv1, thresh, allF);
        } else {
            Reg::Compares<float, CMPMODE::GE>(m0, sv0, thresh, allF);
            Reg::Compares<float, CMPMODE::GE>(m1, sv1, thresh, allF);
        }
        Reg::DeInterleave<uint8_t>(p, unused, m0, m1);
        Reg::StoreAlign<uint8_t, Reg::MaskDist::DIST_PACK>(dstBytes + (c >> 3U), p);
    }
    for (uint32_t off = (activeCols >> 3U); off < activeBytes; off += 32U) {
        Reg::MaskReg zm;
        Reg::Compare<uint8_t, CMPMODE::NE>(zm, zeroV, zeroV, all8);
        Reg::StoreAlign<uint8_t>(dstBytes + off, zm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void EmitBitmaskTieVF(__ubuf__ float* sPtr, __ubuf__ uint16_t* iota16Ptr, __ubuf__ uint8_t* dstBytes,
                                         float thresh, uint16_t cutoffEqIdx, uint32_t activeCols, uint32_t activeBytes)
{
    auto allF = Reg::CreateMask<float>();
    auto allU16 = Reg::CreateMask<uint16_t>();
    auto all8 = Reg::CreateMask<uint8_t>();
    Reg::RegTensor<uint16_t> cutV;
    Reg::RegTensor<uint8_t> zeroV;
    Reg::Duplicate(cutV, cutoffEqIdx, allU16);
    Reg::Duplicate(zeroV, uint8_t(0), all8);
    for (uint32_t c = 0U; c < activeCols; c += 128U) {
        Reg::RegTensor<float> sv0, sv1;
        Reg::RegTensor<uint16_t> iv;
        Reg::MaskReg g0, g1, e0, e1, gt16, eq16, le16, eqTake, take, unused;
        Reg::LoadAlign(sv0, sPtr + c + 0U);
        Reg::LoadAlign(sv1, sPtr + c + 64U);
        Reg::LoadAlign(iv, iota16Ptr + c);
        Reg::Compares<float, CMPMODE::GT>(g0, sv0, thresh, allF);
        Reg::Compares<float, CMPMODE::GT>(g1, sv1, thresh, allF);
        Reg::DeInterleave<uint8_t>(gt16, unused, g0, g1);
        Reg::Compares<float, CMPMODE::EQ>(e0, sv0, thresh, allF);
        Reg::Compares<float, CMPMODE::EQ>(e1, sv1, thresh, allF);
        Reg::DeInterleave<uint8_t>(eq16, unused, e0, e1);
        Reg::Compare<uint16_t, CMPMODE::LE>(le16, iv, cutV, allU16);
        Reg::And(eqTake, eq16, le16, allU16);
        Reg::Or(take, gt16, eqTake, allU16);
        Reg::StoreAlign<uint8_t, Reg::MaskDist::DIST_PACK>(dstBytes + (c >> 3U), take);
    }
    for (uint32_t off = (activeCols >> 3U); off < activeBytes; off += 32U) {
        Reg::MaskReg zm;
        Reg::Compare<uint8_t, CMPMODE::NE>(zm, zeroV, zeroV, all8);
        Reg::StoreAlign<uint8_t>(dstBytes + off, zm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__aicore__ inline void BuildWarmPivotsU32(uint32_t prevBits, uint32_t hiBits, uint32_t (&pv)[7])
{
    if (prevBits > 0x00180000U && prevBits < hiBits) {
        pv[0] = prevBits - 0x00120000U;
        pv[1] = prevBits - 0x00080000U;
        pv[2] = prevBits - 0x00038000U;
        pv[3] = prevBits;
        pv[4] = prevBits + 0x00038000U;
        pv[5] = prevBits + 0x00080000U;
        pv[6] = prevBits + 0x00120000U;
        for (uint32_t k = 4U; k < 7U; ++k) {
            if (pv[k] > hiBits) {
                pv[k] = hiBits;
            }
        }
    } else {
        pv[0] = 0U;
        pv[1] = (hiBits > 0x01800000U) ? (hiBits - 0x01800000U) : (hiBits >> 3U);
        pv[2] = (hiBits > 0x01000000U) ? (hiBits - 0x01000000U) : (hiBits >> 2U);
        pv[3] = (hiBits > 0x00B00000U) ? (hiBits - 0x00B00000U) : (hiBits >> 1U);
        pv[4] = (hiBits > 0x00800000U) ? (hiBits - 0x00800000U) : (hiBits - (hiBits >> 2U));
        pv[5] = (hiBits > 0x00480000U) ? (hiBits - 0x00480000U) : (hiBits - (hiBits >> 3U));
        pv[6] = (hiBits > 0x00200000U) ? (hiBits - 0x00200000U) : (hiBits - (hiBits >> 4U));
    }
}

// =============================================================================
// L1-Pinned Zero-GM-Roundtrip Fast Path for maxCompleteGlobal <= 2048
// =============================================================================
__attribute__((noinline)) __aicore__ inline void RunFast2048(GM_ADDR q, GM_ADDR k, GM_ADDR counts, GM_ADDR output,
                                                             const QsaIndexTopKPrefillTilingData& plan,
                                                             uint32_t liveRows, uint32_t maxCompleteGlobal)
{
    const bool compactIds = (plan.compactIds != 0U);
    const uint32_t words = plan.groups / qwen4_qsa::kGroupsPerWord;
    const uint32_t rawActiveW = ((maxCompleteGlobal + 32U + 255U) / 256U) * 8U;
    const uint32_t activeWords = (rawActiveW < 16U) ? 16U : ((rawActiveW > words) ? words : rawActiveW);
    const uint32_t activeBytes = activeWords * sizeof(int32_t);
    const uint32_t numBlocks = (liveRows + kBatchTok - 1U) / kBatchTok;

    GlobalTensor<half> qGm, kGm;
    GlobalTensor<int32_t> validGm, outBitsGm;
    GlobalTensor<uint16_t> out16Gm;
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q), static_cast<uint64_t>(plan.rows) * kHeads * kK);
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k), static_cast<uint64_t>(plan.groups) * kK);
    validGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(counts), plan.rows);
    outBitsGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(output), static_cast<uint64_t>(plan.rows) * words);
    out16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output), static_cast<uint64_t>(plan.rows) * kTopK);

    // Static on-chip buffer allocation via LocalMemAllocator (all 256B-aligned):
    // L1:  bL1 (512 KiB) + aL1 (16 KiB) + cL1 (256 KiB) = 784 KiB <= 1024 KiB
    // L0A: 8 KiB <= 64 KiB, L0B: 64 KiB <= 64 KiB, L0C: 32 KiB <= 128 KiB
    // UB:  inBuf (32 KiB) + sBuf (64 KiB) + iotaBuf (4 KiB) + outBuf (8.5 KiB) + metaBuf (2 KiB) + validBuf (2 KiB)
    //      = 112.5 KiB <= 128 KiB
    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    auto bL1 = l1.Alloc<TPosition::B1, half, kMaxPools * kK>();
    auto aL1 = l1.Alloc<TPosition::A1, half, 2U * kAL1Elems>();
    auto cL1 = l1.Alloc<TPosition::C1, half, 2U * kC1SlotElems>();
    auto l0A = l0a.Alloc<TPosition::A2, half, kL0AElems>();
    auto l0B = l0b.Alloc<TPosition::B2, half, 2U * kL0BElems>();
    auto l0C = l0c.Alloc<TPosition::CO1, half, 2U * kL0CSlotElems>();

    auto inUb0 = ub.Alloc<half>(2U * kInSlotElems);
    auto inUb1 = inUb0[kInSlotElems];
    auto sUb = ub.Alloc<float>(kBatchTok * kMaxPools);
    auto iotaUb = ub.Alloc<uint16_t>(kMaxPools);
    auto outUb0 = ub.Alloc<uint16_t>(2U * kOutStride16);
    auto outUb1 = outUb0[kOutStride16];
    auto metaUb = ub.Alloc<float>(512U);
    auto validUb = ub.Alloc<int32_t>(kValidWinRows);

    __ubuf__ float* sBasePtr = reinterpret_cast<__ubuf__ float*>(sUb.GetPhyAddr());
    __ubuf__ uint16_t* iota16Ptr = reinterpret_cast<__ubuf__ uint16_t*>(iotaUb.GetPhyAddr());
    __ubuf__ float* candBasePtr = reinterpret_cast<__ubuf__ float*>(inUb0.GetPhyAddr());
    __ubuf__ uint32_t* candU32BasePtr = reinterpret_cast<__ubuf__ uint32_t*>(inUb0.GetPhyAddr());
    __ubuf__ uint16_t* eqPtr = reinterpret_cast<__ubuf__ uint16_t*>(inUb0.GetPhyAddr() +
                                                                    kBatchTok * kCandStride * sizeof(float));
    __ubuf__ float* maxBasePtr = reinterpret_cast<__ubuf__ float*>(metaUb.GetPhyAddr());
    __ubuf__ uint32_t* maxU32BasePtr = reinterpret_cast<__ubuf__ uint32_t*>(metaUb.GetPhyAddr());
    __ubuf__ int32_t* cntBasePtr = reinterpret_cast<__ubuf__ int32_t*>(maxBasePtr + 64U);
    __ubuf__ float* candMetaBasePtr = maxBasePtr + 128U;
    __ubuf__ uint32_t* candMetaU32Ptr = reinterpret_cast<__ubuf__ uint32_t*>(maxBasePtr + 128U);
    __ubuf__ int32_t* validPtr = reinterpret_cast<__ubuf__ int32_t*>(validUb.GetPhyAddr());

    // Rolling window of valid_tokens[winStart .. winEnd) converted to complete group counts in UB.
    uint32_t winStart = 0U;
    uint32_t winEnd = 0U;
    auto ensureValidWindow = [&](uint32_t blkIdx) __aicore__ {
        // Need up to blkIdx + 3 (for issueCubeBlock(g + 1) inspecting blockActiveN(g + 3)).
        const uint32_t needRow = (blkIdx + 3U < numBlocks) ? ((blkIdx + 4U) * kBatchTok) : liveRows;
        const uint32_t cappedNeed = (needRow < liveRows) ? needRow : liveRows;
        if (cappedNeed <= winEnd) {
            return;
        }
        const uint32_t newStart = (blkIdx * kBatchTok) & ~7U;
        const uint32_t remPlan = plan.rows - newStart;
        const uint32_t copyLen = (remPlan < kValidWinRows) ? remPlan : kValidWinRows;
        if (winEnd > 0U) {
            set_flag(PIPE_S, PIPE_MTE2, EVENT_ID6);
            wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID6);
        }
        DataCopy(validUb, validGm[newStart], copyLen);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        const uint32_t liveLen = (liveRows > newStart) ? (liveRows - newStart) : 0U;
        const uint32_t convLen = (copyLen < liveLen) ? copyLen : liveLen;
        for (uint32_t i = 0U; i < convLen; ++i) {
            const int32_t tok = validPtr[i];
            const uint32_t grp = (tok > 0) ? (static_cast<uint32_t>(tok) / kGroupTokens) : 0U;
            validPtr[i] = static_cast<int32_t>((grp < plan.groups) ? grp : plan.groups);
        }
        winStart = newStart;
        winEnd = newStart + convLen;
    };

    auto getComplete = [&](uint32_t rowIdx)
                           __aicore__ -> uint32_t { return static_cast<uint32_t>(validPtr[rowIdx - winStart]); };

    auto blockActiveN = [&](uint32_t blkIdx) __aicore__ -> uint32_t {
        const uint32_t localStart = blkIdx * kBatchTok;
        const uint32_t curToks = (liveRows - localStart < kBatchTok) ? (liveRows - localStart) : kBatchTok;
        uint32_t maxComp = 0U;
        for (uint32_t b = 0U; b < curToks; ++b) {
            const uint32_t comp = getComplete(localStart + b);
            if (comp > maxComp) {
                maxComp = comp;
            }
        }
        return (maxComp > kTopK) ? RoundUpPow2(maxComp, kNT) : 0U;
    };

    // Initialize iota16[0..2047] on PIPE_V while MTE2 loads resident K[0..maxActiveN-1] into bL1 once!
    VF_CALL<InitIotaU16VF>(iota16Ptr);
    ensureValidWindow(0U);

    const uint32_t maxActiveN = RoundUpPow2(maxCompleteGlobal, kNT);
    const uint32_t totalNStrips = maxActiveN / kNT;
    for (uint32_t ns = 0U; ns < totalNStrips; ++ns) {
        PrefetchBStrip(bL1[ns * kBL1StripElems], kGm, ns * kNT);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    // Prologue Q prefetch only for blocks 0 and 1 that actually need Cube work.
    if (blockActiveN(0U) > 0U) {
        const uint32_t tok0 = (liveRows < kBatchTok) ? liveRows : kBatchTok;
        PrefetchABlock(aL1[0U], qGm, 0U, tok0);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    }
    if (numBlocks > 1U && blockActiveN(1U) > 0U) {
        const uint32_t rem1 = liveRows - kBatchTok;
        const uint32_t tok1 = (rem1 < kBatchTok) ? rem1 : kBatchTok;
        PrefetchABlock(aL1[kAL1Elems], qGm, kBatchTok, tok1);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    PipeBarrier<PIPE_V>();

    bool aL1Used[2] = {false, false};
    bool l0aUsed = false;
    bool l0bUsed[2] = {false, false};
    bool l0cUsed[2] = {false, false};
    bool c1Busy[2] = {false, false};
    uint32_t l0bSeq = 0U;
    uint32_t l0cSeq = 0U;

    MmadParams mm{};
    mm.m = static_cast<uint16_t>(kMT);
    mm.k = static_cast<uint16_t>(kK);
    mm.n = static_cast<uint16_t>(kNT);
    mm.cmatrixInitVal = true;

    auto issueCubeBlock = [&](uint32_t blkIdx) __aicore__ {
        const uint32_t actN = blockActiveN(blkIdx);
        const uint32_t aSlot = blkIdx & 1U;
        const uint32_t cSlot = blkIdx & 1U;

        if (actN == 0U) {
            if (blkIdx + 2U < numBlocks && blockActiveN(blkIdx + 2U) > 0U) {
                if (aL1Used[aSlot]) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                    aL1Used[aSlot] = false;
                }
                const uint32_t nxtStart = (blkIdx + 2U) * kBatchTok;
                const uint32_t nxtToks = (liveRows - nxtStart < kBatchTok) ? (liveRows - nxtStart) : kBatchTok;
                PrefetchABlock(aL1[aSlot * kAL1Elems], qGm, nxtStart, nxtToks);
                SetFlagSlot<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(aSlot);
            }
            return;
        }

        WaitFlagSlot<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(aSlot);
        if (l0aUsed) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        }
        LoadAFull(l0A, aL1[aSlot * kAL1Elems]);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
        aL1Used[aSlot] = true;

        if (blkIdx + 2U < numBlocks && blockActiveN(blkIdx + 2U) > 0U) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            aL1Used[aSlot] = false;
            const uint32_t nxtStart = (blkIdx + 2U) * kBatchTok;
            const uint32_t nxtToks = (liveRows - nxtStart < kBatchTok) ? (liveRows - nxtStart) : kBatchTok;
            PrefetchABlock(aL1[aSlot * kAL1Elems], qGm, nxtStart, nxtToks);
            SetFlagSlot<PIPE_MTE2, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(aSlot);
        }

        if (c1Busy[cSlot]) {
            WaitFlagSlot<PIPE_MTE1, PIPE_FIX, EVENT_ID0, EVENT_ID1>(cSlot);
        }

        const uint32_t nStrips = actN / kNT;
        FixpipeParamsV220 fp{};
        fp.mSize = static_cast<uint16_t>(kMT);
        fp.nSize = static_cast<uint16_t>(kNT);
        fp.srcStride = static_cast<uint16_t>(kMT);
        fp.dstStride = static_cast<uint16_t>(actN);
        fp.ndNum = 1U;

        auto curCL1Base = cL1[cSlot * kC1SlotElems];

        for (uint32_t ns = 0U; ns < nStrips; ++ns) {
            const uint32_t c0Slot = l0cSeq & 1U;
            auto curL0C = l0C[c0Slot * kL0CSlotElems];
            if (l0cUsed[c0Slot]) {
                WaitFlagSlot<PIPE_FIX, PIPE_M, EVENT_ID5, EVENT_ID6>(c0Slot);
            }

            const uint32_t bSlot = l0bSeq & 1U;
            auto curL0B = l0B[bSlot * kL0BElems];
            if (l0bUsed[bSlot]) {
                WaitFlagSlot<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(bSlot);
            }
            LoadBFull(curL0B, bL1[ns * kBL1StripElems]);
            SetFlagSlot<PIPE_MTE1, PIPE_M, EVENT_ID3, EVENT_ID4>(bSlot);

            if (ns == 0U) {
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
            }
            WaitFlagSlot<PIPE_MTE1, PIPE_M, EVENT_ID3, EVENT_ID4>(bSlot);
            Mmad(curL0C, l0A, curL0B, mm);
            SetFlagSlot<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(bSlot);
            l0bUsed[bSlot] = true;
            ++l0bSeq;

            SetFlagSlot<PIPE_M, PIPE_FIX, EVENT_ID5, EVENT_ID6>(c0Slot);
            WaitFlagSlot<PIPE_M, PIPE_FIX, EVENT_ID5, EVENT_ID6>(c0Slot);
            Fixpipe<half, half, CFG_ROW_MAJOR>(curCL1Base[ns * kNT], curL0C, fp);
            SetFlagSlot<PIPE_FIX, PIPE_M, EVENT_ID5, EVENT_ID6>(c0Slot);
            l0cUsed[c0Slot] = true;
            ++l0cSeq;
        }

        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        l0aUsed = true;
        SetFlagSlot<PIPE_FIX, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cSlot);
        c1Busy[cSlot] = true;
    };

    // Prologue: launch Cube for Block 0
    issueCubeBlock(0U);

    uint32_t prevThreshBits = 0U;
    bool outUsed[2] = {false, false};
    uint32_t outSeq = 0U;
    bool prevBlockUsedInBufV = false;

    // Main Macro-Pipelined Loop: Cube(g + 1) || Vector(g) + MTE3(g)
    for (uint32_t g = 0U; g < numBlocks; ++g) {
        ensureValidWindow(g);
        const uint32_t localStart = g * kBatchTok;
        const uint32_t curToks = (liveRows - localStart < kBatchTok) ? (liveRows - localStart) : kBatchTok;
        const uint32_t actN = blockActiveN(g);
        const uint32_t cSlot = g & 1U;

        uint32_t completeArr[kBatchTok];
        uint32_t activeColsArr[kBatchTok];
        uint32_t countColsArr[kBatchTok];
        uint32_t sparseIdx[kBatchTok];
        uint32_t sparseCnt = 0U;
        bool isDense[kBatchTok];
        bool anySparse = false;

        for (uint32_t b = 0U; b < curToks; ++b) {
            const uint32_t comp = getComplete(localStart + b);
            completeArr[b] = comp;
            activeColsArr[b] = RoundUpPow2(comp, 256U);
            countColsArr[b] = RoundUpPow2(comp, 64U);
            isDense[b] = (comp <= kTopK);
            if (!isDense[b]) {
                sparseIdx[sparseCnt++] = b;
                anySparse = true;
            }
        }

        const bool fusedPass1 = (prevThreshBits > 0x00180000U);
        uint32_t fusedPv[7];
        if (fusedPass1) {
            BuildWarmPivotsU32(prevThreshBits, 0x7F7FFFFFU, fusedPv);
        }

        // Step A: Double-buffered cL1[cSlot] -> inUb0/inUb1 || ComputeScores (+ Pass-1)
        if (actN > 0U && sparseCnt > 0U) {
            WaitFlagSlot<PIPE_FIX, PIPE_MTE1, EVENT_ID0, EVENT_ID1>(cSlot);
            if (prevBlockUsedInBufV) {
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
                prevBlockUsedInBufV = false;
            }

            const uint32_t rowElems = kHeads * actN;
            DataCopy(inUb0, cL1[cSlot * kC1SlotElems + sparseIdx[0] * rowElems], rowElems);
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);

            for (uint32_t si = 0U; si < sparseCnt; ++si) {
                const uint32_t b = sparseIdx[si];
                const uint32_t iSlot = si & 1U;
                auto curIn = (iSlot == 0U) ? inUb0 : inUb1;

                if (si + 1U < sparseCnt) {
                    const uint32_t nxtSlot = (si + 1U) & 1U;
                    auto nxtIn = (nxtSlot == 0U) ? inUb0 : inUb1;
                    if (si >= 1U) {
                        WaitFlagSlot<PIPE_V, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(nxtSlot);
                    }
                    DataCopy(nxtIn, cL1[cSlot * kC1SlotElems + sparseIdx[si + 1U] * rowElems], rowElems);
                    SetFlagSlot<PIPE_MTE1, PIPE_V, EVENT_ID2, EVENT_ID3>(nxtSlot);
                }

                WaitFlagSlot<PIPE_MTE1, PIPE_V, EVENT_ID2, EVENT_ID3>(iSlot);
                if (fusedPass1) {
                    VF_CALL<ComputeScoresAndCount7VF>(
                        reinterpret_cast<__ubuf__ half*>(curIn.GetPhyAddr()), sBasePtr + b * kMaxPools,
                        maxBasePtr + b * 8U, cntBasePtr + b * 8U, U32ToFloat(fusedPv[0]), U32ToFloat(fusedPv[1]),
                        U32ToFloat(fusedPv[2]), U32ToFloat(fusedPv[3]), U32ToFloat(fusedPv[4]), U32ToFloat(fusedPv[5]),
                        U32ToFloat(fusedPv[6]), completeArr[b], activeColsArr[b], actN);
                } else {
                    VF_CALL<ComputeRowScoresVF>(reinterpret_cast<__ubuf__ half*>(curIn.GetPhyAddr()),
                                                sBasePtr + b * kMaxPools, maxBasePtr + b * 8U, completeArr[b],
                                                activeColsArr[b], actN);
                }
                if (si + 2U < sparseCnt) {
                    SetFlagSlot<PIPE_V, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(iSlot);
                }
            }
            SetFlagSlot<PIPE_MTE1, PIPE_FIX, EVENT_ID0, EVENT_ID1>(cSlot);
        }

        // Step B: Launch Cube for Block g + 1 BEFORE any V_S stall
        if (g + 1U < numBlocks) {
            issueCubeBlock(g + 1U);
        }

        // Step C: Exact Bracket + 4x-Unrolled Squeeze + 2x-ILP In-Register Bitonic Sort Top-512
        uint32_t threshBitsArr[kBatchTok];
        uint32_t compactMode[kBatchTok]; // 0 = exactGT, 1 = exactGE, 2 = tie fallback

        if (anySparse) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID6);

            uint32_t lo[kBatchTok], hi[kBatchTok];
            uint32_t gtLo[kBatchTok], gtHi[kBatchTok];
            bool loKnown[kBatchTok];
            bool done[kBatchTok];
            bool needSqueeze[kBatchTok];
            uint32_t squeezeMid[kBatchTok];
            uint32_t kRem[kBatchTok];
            uint32_t pvArr[kBatchTok][7];
            uint32_t fullActive = 0U;

            for (uint32_t b = 0U; b < curToks; ++b) {
                threshBitsArr[b] = 0U;
                compactMode[b] = 2U;
                needSqueeze[b] = false;
                squeezeMid[b] = 0U;
                kRem[b] = 0U;
                if (isDense[b]) {
                    lo[b] = 0U;
                    hi[b] = 0U;
                    gtLo[b] = 0U;
                    gtHi[b] = 0U;
                    loKnown[b] = false;
                    done[b] = true;
                    continue;
                }
                const uint32_t hiBits = maxU32BasePtr[b * 8U];
                lo[b] = 0U;
                hi[b] = hiBits;
                gtLo[b] = completeArr[b];
                gtHi[b] = 0U;
                loKnown[b] = false;
                if (hiBits == 0U) {
                    done[b] = true;
                    threshBitsArr[b] = 0U;
                    compactMode[b] = 2U;
                    continue;
                }
                done[b] = false;
                ++fullActive;
                if (fusedPass1) {
                    for (uint32_t kIdx = 0U; kIdx < 7U; ++kIdx) {
                        pvArr[b][kIdx] = fusedPv[kIdx];
                    }
                } else {
                    BuildWarmPivotsU32(prevThreshBits, hiBits, pvArr[b]);
                    VF_CALL<Count7PivotsVF>(sBasePtr + b * kMaxPools, cntBasePtr + b * 8U, U32ToFloat(pvArr[b][0]),
                                            U32ToFloat(pvArr[b][1]), U32ToFloat(pvArr[b][2]), U32ToFloat(pvArr[b][3]),
                                            U32ToFloat(pvArr[b][4]), U32ToFloat(pvArr[b][5]), U32ToFloat(pvArr[b][6]),
                                            countColsArr[b]);
                }
            }

            auto evalCountsNoWait = [&]() __aicore__ {
                fullActive = 0U;
                for (uint32_t b = 0U; b < curToks; ++b) {
                    if (done[b] || needSqueeze[b]) {
                        continue;
                    }
                    __ubuf__ int32_t* cp = cntBasePtr + b * 8U;
                    uint32_t c[7];
                    for (uint32_t kIdx = 0U; kIdx < 7U; ++kIdx) {
                        c[kIdx] = static_cast<uint32_t>(cp[kIdx]);
                    }
                    bool hit = false;
                    for (int32_t kIdx = 6; kIdx >= 0; --kIdx) {
                        if (c[kIdx] == kTopK) {
                            threshBitsArr[b] = pvArr[b][kIdx];
                            compactMode[b] = 0U;
                            done[b] = true;
                            hit = true;
                            break;
                        }
                    }
                    if (hit) {
                        continue;
                    }
                    if (c[6] > kTopK) {
                        lo[b] = pvArr[b][6];
                        gtLo[b] = c[6];
                        loKnown[b] = true;
                    } else if (c[5] > kTopK) {
                        lo[b] = pvArr[b][5];
                        gtLo[b] = c[5];
                        loKnown[b] = true;
                        if (pvArr[b][6] < hi[b]) {
                            hi[b] = pvArr[b][6];
                            gtHi[b] = c[6];
                        }
                    } else if (c[4] > kTopK) {
                        lo[b] = pvArr[b][4];
                        gtLo[b] = c[4];
                        loKnown[b] = true;
                        if (pvArr[b][5] < hi[b]) {
                            hi[b] = pvArr[b][5];
                            gtHi[b] = c[5];
                        }
                    } else if (c[3] > kTopK) {
                        lo[b] = pvArr[b][3];
                        gtLo[b] = c[3];
                        loKnown[b] = true;
                        if (pvArr[b][4] < hi[b]) {
                            hi[b] = pvArr[b][4];
                            gtHi[b] = c[4];
                        }
                    } else if (c[2] > kTopK) {
                        lo[b] = pvArr[b][2];
                        gtLo[b] = c[2];
                        loKnown[b] = true;
                        if (pvArr[b][3] < hi[b]) {
                            hi[b] = pvArr[b][3];
                            gtHi[b] = c[3];
                        }
                    } else if (c[1] > kTopK) {
                        lo[b] = pvArr[b][1];
                        gtLo[b] = c[1];
                        loKnown[b] = true;
                        if (pvArr[b][2] < hi[b]) {
                            hi[b] = pvArr[b][2];
                            gtHi[b] = c[2];
                        }
                    } else if (c[0] > kTopK) {
                        lo[b] = pvArr[b][0];
                        gtLo[b] = c[0];
                        loKnown[b] = true;
                        if (pvArr[b][1] < hi[b]) {
                            hi[b] = pvArr[b][1];
                            gtHi[b] = c[1];
                        }
                    } else {
                        if (pvArr[b][0] == 0U) {
                            threshBitsArr[b] = 0U;
                            compactMode[b] = 2U;
                            done[b] = true;
                            continue;
                        }
                        if (pvArr[b][0] < hi[b]) {
                            hi[b] = pvArr[b][0];
                            gtHi[b] = c[0];
                        }
                    }

                    if (hi[b] <= lo[b] + 1U) {
                        threshBitsArr[b] = hi[b];
                        compactMode[b] = 2U;
                        done[b] = true;
                        continue;
                    }

                    if (loKnown[b] && (gtLo[b] - gtHi[b]) <= kMaxCand) {
                        needSqueeze[b] = true;
                        squeezeMid[b] = gtLo[b] - gtHi[b];
                        kRem[b] = kTopK - gtHi[b];
                    } else {
                        ++fullActive;
                    }
                }
            };

            if (fullActive > 0U) {
                if (!fusedPass1) {
                    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
                }
                evalCountsNoWait();
            }

            while (fullActive > 0U) {
                for (uint32_t b = 0U; b < curToks; ++b) {
                    if (done[b] || needSqueeze[b]) {
                        continue;
                    }
                    const uint32_t d = hi[b] - lo[b];
                    if (d < 8U) {
                        for (uint32_t kIdx = 0U; kIdx < 7U; ++kIdx) {
                            pvArr[b][kIdx] = (lo[b] + kIdx <= hi[b]) ? (lo[b] + kIdx) : hi[b];
                        }
                    } else if (!loKnown[b] && lo[b] == 0U) {
                        BuildWarmPivotsU32(0U, hi[b], pvArr[b]);
                    } else {
                        const uint32_t st = d >> 3U;
                        for (uint32_t kIdx = 0U; kIdx < 7U; ++kIdx) {
                            pvArr[b][kIdx] = lo[b] + (kIdx + 1U) * st;
                        }
                    }
                    VF_CALL<Count7PivotsVF>(sBasePtr + b * kMaxPools, cntBasePtr + b * 8U, U32ToFloat(pvArr[b][0]),
                                            U32ToFloat(pvArr[b][1]), U32ToFloat(pvArr[b][2]), U32ToFloat(pvArr[b][3]),
                                            U32ToFloat(pvArr[b][4]), U32ToFloat(pvArr[b][5]), U32ToFloat(pvArr[b][6]),
                                            countColsArr[b]);
                }
                set_flag(PIPE_V, PIPE_S, EVENT_ID6);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
                evalCountsNoWait();
            }

            uint32_t smallRows[kBatchTok];
            uint32_t smallCnt = 0U;
            uint32_t squeezeCnt = 0U;

            for (uint32_t b = 0U; b < curToks; ++b) {
                if (!needSqueeze[b]) {
                    continue;
                }
                ++squeezeCnt;
                if (squeezeMid[b] <= 64U) {
                    smallRows[smallCnt++] = b;
                } else {
                    VF_CALL<SqueezeAndSort128VF>(sBasePtr + b * kMaxPools, candBasePtr + b * kCandStride,
                                                 candMetaBasePtr + b * 8U, U32ToFloat(lo[b]), U32ToFloat(hi[b]),
                                                 activeColsArr[b], squeezeMid[b], kRem[b]);
                }
            }
            uint32_t si = 0U;
            for (; si + 1U < smallCnt; si += 2U) {
                const uint32_t b0 = smallRows[si];
                const uint32_t b1 = smallRows[si + 1U];
                VF_CALL<SqueezeRangeOnlyVF>(sBasePtr + b0 * kMaxPools, candBasePtr + b0 * kCandStride,
                                            U32ToFloat(lo[b0]), U32ToFloat(hi[b0]), activeColsArr[b0]);
                VF_CALL<SqueezeRangeOnlyVF>(sBasePtr + b1 * kMaxPools, candBasePtr + b1 * kCandStride,
                                            U32ToFloat(lo[b1]), U32ToFloat(hi[b1]), activeColsArr[b1]);
                VF_CALL<BitonicSort2x64VF>(candBasePtr + b0 * kCandStride, candBasePtr + b1 * kCandStride,
                                           squeezeMid[b0], squeezeMid[b1]);
            }
            if (si < smallCnt) {
                const uint32_t b0 = smallRows[si];
                VF_CALL<SqueezeAndSort64VF>(sBasePtr + b0 * kMaxPools, candBasePtr + b0 * kCandStride,
                                            U32ToFloat(lo[b0]), U32ToFloat(hi[b0]), activeColsArr[b0], squeezeMid[b0]);
            }

            if (squeezeCnt > 0U) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID6);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
                for (uint32_t b = 0U; b < curToks; ++b) {
                    if (!needSqueeze[b]) {
                        continue;
                    }
                    __ubuf__ uint32_t* cPtr = candU32BasePtr + b * kCandStride;
                    const uint32_t mid = squeezeMid[b];
                    const uint32_t kr = kRem[b];
                    uint32_t thBits = 0U;
                    uint32_t nextBits = 0xBF800000U;
                    if (mid <= 64U) {
                        thBits = cPtr[kr - 1U];
                        if (kr < mid) {
                            nextBits = cPtr[kr];
                        }
                    } else if (kr <= 64U) {
                        thBits = cPtr[kr - 1U];
                        if (kr < 64U) {
                            nextBits = cPtr[kr];
                        } else {
                            nextBits = candMetaU32Ptr[b * 8U];
                        }
                    } else {
                        const uint32_t idx = kr - 64U;
                        thBits = cPtr[idx - 1U];
                        if (kr < mid) {
                            nextBits = cPtr[idx];
                        }
                    }
                    threshBitsArr[b] = thBits;
                    compactMode[b] = (nextBits != thBits) ? 1U : 2U;
                }
            }

            for (uint32_t b = 0U; b < curToks; ++b) {
                if (!isDense[b] && threshBitsArr[b] > 0U) {
                    prevThreshBits = threshBitsArr[b];
                }
            }
        }

        // Step D: Emit strictly ascending uint16 Top-512 IDs (or bitmask when compactIds == 0)
        for (uint32_t b = 0U; b < curToks; ++b) {
            const uint32_t oSlot = outSeq & 1U;
            auto curOut = (oSlot == 0U) ? outUb0 : outUb1;
            __ubuf__ uint16_t* outPtr = reinterpret_cast<__ubuf__ uint16_t*>(curOut.GetPhyAddr());
            __ubuf__ uint8_t* outBytesPtr = reinterpret_cast<__ubuf__ uint8_t*>(curOut.GetPhyAddr());
            if (outUsed[oSlot]) {
                WaitFlagSlot<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5>(oSlot);
            }

            if (compactIds) {
                if (isDense[b]) {
                    VF_CALL<FillPrefixCompactVF>(outPtr, completeArr[b]);
                    SetFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(oSlot);
                    WaitFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(oSlot);
                } else if (compactMode[b] == 0U) {
                    VF_CALL<CompactIndicesU16VF<0U>>(sBasePtr + b * kMaxPools, iota16Ptr, outPtr,
                                                     U32ToFloat(threshBitsArr[b]), activeColsArr[b]);
                    SetFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(oSlot);
                    WaitFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(oSlot);
                } else if (compactMode[b] == 1U) {
                    VF_CALL<CompactIndicesU16VF<1U>>(sBasePtr + b * kMaxPools, iota16Ptr, outPtr,
                                                     U32ToFloat(threshBitsArr[b]), activeColsArr[b]);
                    SetFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(oSlot);
                    WaitFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(oSlot);
                } else {
                    const float thF = U32ToFloat(threshBitsArr[b]);
                    VF_CALL<CompactIndicesU16VF<0U>>(sBasePtr + b * kMaxPools, iota16Ptr, outPtr, thF,
                                                     activeColsArr[b]);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
                    const uint32_t gtCnt = static_cast<uint32_t>(Reg::GetSpr<SpecialPurposeReg::AR>() >> 1U);
                    if (gtCnt < kTopK) {
                        VF_CALL<CompactIndicesU16VF<2U>>(sBasePtr + b * kMaxPools, iota16Ptr, eqPtr, thF,
                                                         activeColsArr[b]);
                        set_flag(PIPE_V, PIPE_S, EVENT_ID6);
                        wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
                        const uint32_t eqCnt = static_cast<uint32_t>(Reg::GetSpr<SpecialPurposeReg::AR>() >> 1U);
                        const uint32_t need = kTopK - gtCnt;
                        if (eqCnt >= need) {
                            const uint16_t cutoffEqIdx = eqPtr[need - 1U];
                            set_flag(PIPE_S, PIPE_V, EVENT_ID6);
                            wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
                            VF_CALL<CompactIndicesTieU16VF>(sBasePtr + b * kMaxPools, iota16Ptr, outPtr, thF,
                                                            cutoffEqIdx, activeColsArr[b]);
                            SetFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(oSlot);
                            WaitFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(oSlot);
                        } else {
                            // Defensive NaN fallback: in-place ascending merge + 0xFFFF pad.
                            int32_t ia = static_cast<int32_t>(gtCnt) - 1;
                            int32_t ib = static_cast<int32_t>(eqCnt) - 1;
                            int32_t iw = static_cast<int32_t>(gtCnt + eqCnt) - 1;
                            while (ib >= 0) {
                                if (ia >= 0 && outPtr[ia] > eqPtr[ib]) {
                                    outPtr[iw--] = outPtr[ia--];
                                } else {
                                    outPtr[iw--] = eqPtr[ib--];
                                }
                            }
                            for (uint32_t p = gtCnt + eqCnt; p < kTopK; ++p) {
                                outPtr[p] = uint16_t(0xFFFFU);
                            }
                            set_flag(PIPE_S, PIPE_V, EVENT_ID6);
                            wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
                            SetFlagSlot<PIPE_S, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(oSlot);
                            WaitFlagSlot<PIPE_S, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(oSlot);
                        }
                    } else {
                        SetFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(oSlot);
                        WaitFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(oSlot);
                    }
                }
                DataCopy(out16Gm[static_cast<uint64_t>(localStart + b) * kTopK], curOut, kTopK);
            } else {
                if (isDense[b]) {
                    VF_CALL<FillPrefixBitsVF>(outBytesPtr, completeArr[b], activeBytes);
                } else if (compactMode[b] == 0U) {
                    VF_CALL<EmitBitmaskVF<0U>>(sBasePtr + b * kMaxPools, outBytesPtr, U32ToFloat(threshBitsArr[b]),
                                               activeColsArr[b], activeBytes);
                } else if (compactMode[b] == 1U) {
                    VF_CALL<EmitBitmaskVF<1U>>(sBasePtr + b * kMaxPools, outBytesPtr, U32ToFloat(threshBitsArr[b]),
                                               activeColsArr[b], activeBytes);
                } else {
                    const float thF = U32ToFloat(threshBitsArr[b]);
                    VF_CALL<CompactIndicesU16VF<0U>>(sBasePtr + b * kMaxPools, iota16Ptr, eqPtr, thF, activeColsArr[b]);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID6);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
                    const uint32_t gtCnt = static_cast<uint32_t>(Reg::GetSpr<SpecialPurposeReg::AR>() >> 1U);
                    if (gtCnt < kTopK) {
                        VF_CALL<CompactIndicesU16VF<2U>>(sBasePtr + b * kMaxPools, iota16Ptr, eqPtr, thF,
                                                         activeColsArr[b]);
                        set_flag(PIPE_V, PIPE_S, EVENT_ID6);
                        wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
                        const uint32_t eqCnt = static_cast<uint32_t>(Reg::GetSpr<SpecialPurposeReg::AR>() >> 1U);
                        const uint32_t need = kTopK - gtCnt;
                        const uint32_t take = (eqCnt < need) ? eqCnt : need;
                        const uint16_t cutoffEqIdx = (take > 0U) ? eqPtr[take - 1U] : uint16_t(0U);
                        set_flag(PIPE_S, PIPE_V, EVENT_ID6);
                        wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
                        if (take > 0U) {
                            VF_CALL<EmitBitmaskTieVF>(sBasePtr + b * kMaxPools, iota16Ptr, outBytesPtr, thF,
                                                      cutoffEqIdx, activeColsArr[b], activeBytes);
                        } else {
                            VF_CALL<EmitBitmaskVF<0U>>(sBasePtr + b * kMaxPools, outBytesPtr, thF, activeColsArr[b],
                                                       activeBytes);
                        }
                    } else {
                        VF_CALL<EmitBitmaskVF<0U>>(sBasePtr + b * kMaxPools, outBytesPtr, thF, activeColsArr[b],
                                                   activeBytes);
                    }
                }
                SetFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(oSlot);
                WaitFlagSlot<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(oSlot);
                DataCopy(outBitsGm[static_cast<uint64_t>(localStart + b) * words], curOut.ReinterpretCast<int32_t>(),
                         activeWords);
            }
            SetFlagSlot<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5>(oSlot);
            outUsed[oSlot] = true;
            ++outSeq;
        }

        if (anySparse) {
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
            prevBlockUsedInBufV = true;
        }
    }

    // Drain all async pipelines cleanly (ZERO PipeBarrier<PIPE_ALL>()!)
    if (prevBlockUsedInBufV) {
        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
    }
    if (outUsed[0]) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }
    if (outUsed[1]) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    }
    if (l0aUsed) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
    }
    if (l0bUsed[0]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    }
    if (l0bUsed[1]) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    }
    if (l0cUsed[0]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
    }
    if (l0cUsed[1]) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    }
    if (c1Busy[0]) {
        wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID0);
    }
    if (c1Busy[1]) {
        wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID1);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}

} // namespace qwen4_qsa_fast2048
