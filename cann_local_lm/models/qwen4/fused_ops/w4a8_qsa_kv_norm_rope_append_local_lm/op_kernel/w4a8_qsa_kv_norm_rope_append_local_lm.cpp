// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "qwen4_hc_common.h"
#include "w4a8_qsa_kv_norm_rope_append_tiling.h"

using namespace AscendC;

namespace {
namespace V = AscendC::MicroAPI;
using qwen4_hc::Load;
using qwen4_hc::RefineInverse;
using qwen4_hc::RoundHalf;
using qwen4_hc::Store;

constexpr uint32_t kK = 2048U;
constexpr uint32_t kKvHeads = 2U;
constexpr uint32_t kHeadDim = 256U;
constexpr uint32_t kN = kKvHeads * kHeadDim; // 512
constexpr uint32_t kGroupK = 128U;
constexpr uint32_t kGroups = kK / kGroupK; // 16
constexpr uint32_t kRotaryWidth = 64U;
constexpr uint32_t kHalfRotary = 32U;
constexpr uint32_t kLanes = 64U;
constexpr uint32_t kMinCapacity = 2048U;
constexpr uint32_t kMaxCapacity = 262144U;
constexpr uint32_t kCapacityAlign = 2048U;
constexpr uint32_t kCacheTile = 128U;
constexpr uint32_t kStripe = 32U;
constexpr uint32_t kStripes = kHeadDim / kStripe; // 8

// W4A8 Cube geometry: BResidentL1, paired sub0(32) + sub1(32) = 64 rows per A-slot & L0B load!
constexpr uint32_t kAFracM = 16U;
constexpr uint32_t kAFracK = 32U;
constexpr uint32_t kAFracBytes = kAFracM * kAFracK; // 512 B
constexpr uint32_t kK1PerGroup = kGroupK / kAFracK; // 4
constexpr uint32_t kBFracN = 16U;
constexpr uint32_t kBFracK = 64U;
constexpr uint32_t kBFracBytes = (kBFracN * kBFracK) / 2U;         // 512 B
constexpr uint32_t kInt32PerBFrac = kBFracBytes / sizeof(int32_t); // 128
constexpr uint32_t kJPerGroup = kGroupK / kBFracK;                 // 2
constexpr uint32_t kJAll = kK / kBFracK;                           // 32
constexpr uint32_t kN1Total = kN / kBFracN;                        // 32

constexpr uint32_t kTM = 32U;
constexpr uint32_t kPairRows = 2U * kTM;                       // 64
constexpr uint32_t kTN = 256U;                                 // 1 full KV head!
constexpr uint32_t kTCol = kTN / kBFracN;                      // 16
constexpr uint32_t kTileElems = kTM * kTN;                     // 8192 halfs = 16 KiB
constexpr uint32_t kAL0SlotBytes = kTM * kGroupK;              // 4 KiB
constexpr uint32_t kBL0SlotBytes = kGroupK * kTN / 2U;         // 16 KiB
constexpr uint32_t kASubBytes = kTM * kK;                      // 64 KiB
constexpr uint32_t kASlotBytes = kPairRows * kK;               // 128 KiB
constexpr uint32_t kBPanelBytes = kJAll * kTCol * kBFracBytes; // 256 KiB
constexpr uint32_t kSPanelElems = kGroups * kTN;               // 4096 uint64 = 32 KiB
constexpr uint32_t kScaleBatchRows = 384U;                     // 6 * 64 rows

constexpr uint64_t kL0CToUbModeDeqNd = static_cast<uint64_t>(0x800U) |
                                       (static_cast<uint64_t>(QuantMode_t::VDEQF16) << 2U);

constexpr V::CastTrait kHalfToFloatSat = {V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};
constexpr V::CastTrait kFloatToHalfRintSat = {V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING,
                                              RoundMode::CAST_RINT};

__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t CeilDivU(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

// Literal-event CCE helpers -> GUARANTEED 0 register-form WAIT_FLAG in ELF!
__aicore__ inline void WaitMte1MSlot(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    } else {
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    }
}
__aicore__ inline void SetMte1MSlot(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    } else {
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    }
}
__aicore__ inline void WaitMMte1Slot(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    } else {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }
}
__aicore__ inline void SetMMte1Slot(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    } else {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }
}
__aicore__ inline void WaitMte1MBSlot(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    } else {
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    }
}
__aicore__ inline void SetMte1MBSlot(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    } else {
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    }
}
__aicore__ inline void WaitMMte1BSlot(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    } else {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    }
}
__aicore__ inline void SetMMte1BSlot(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    } else {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    }
}
__aicore__ inline void WaitMFixSlot(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    } else {
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    }
}
__aicore__ inline void SetMFixSlot(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    } else {
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
    }
}
__aicore__ inline void WaitFixMSlot(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    } else {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    }
}

__aicore__ inline void WaitMte2Mte1ASlot(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    }
}
__aicore__ inline void SetMte2Mte1ASlot(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    } else {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    }
}
__aicore__ inline void WaitMte1Mte2ASlot(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    } else {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    }
}
__aicore__ inline void SetMte1Mte2ASlot(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    } else {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    }
}

__aicore__ inline void PreloadGainPlusOne256(LocalTensor<float> dstTensor, LocalTensor<half> srcTensor)
{
    auto* src = reinterpret_cast<__ubuf__ half*>(srcTensor.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ float*>(dstTensor.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        V::RegTensor<float> w;
#pragma unroll
        for (uint16_t p = 0U; p < kHeadDim / kLanes; ++p) {
            Load(w, src + p * kLanes, mask);
            V::Adds(w, w, 1.0f, mask);
            V::DataCopy(dst + p * kLanes, w, mask);
        }
    }
}

__simd_vf__ inline void AddHalfN256VF(__ubuf__ half* acc, __ubuf__ half* raw, uint16_t blocks)
{
    auto maskH = V::CreateMask<half>();
    uint16_t i = 0U;
    for (; i + 2U <= blocks; i += 2U) {
        const uint32_t base = static_cast<uint32_t>(i) * 128U;
        V::RegTensor<half> a0, a1, p0, p1;
        V::DataCopy(a0, acc + base);
        V::DataCopy(p0, raw + base);
        V::DataCopy(a1, acc + base + 128U);
        V::DataCopy(p1, raw + base + 128U);
        V::Add<half>(a0, a0, p0, maskH);
        V::Add<half>(a1, a1, p1, maskH);
        V::DataCopy(acc + base, a0, maskH);
        V::DataCopy(acc + base + 128U, a1, maskH);
    }
    if (i < blocks) {
        const uint32_t base = static_cast<uint32_t>(i) * 128U;
        V::RegTensor<half> a0, p0;
        V::DataCopy(a0, acc + base);
        V::DataCopy(p0, raw + base);
        V::Add<half>(a0, a0, p0, maskH);
        V::DataCopy(acc + base, a0, maskH);
    }
}

__simd_vf__ inline void EpilogueN256VF(__ubuf__ half* dst, __ubuf__ half* acc, __ubuf__ half* raw,
                                       __ubuf__ half* scaleH, __ubuf__ half* bias, uint16_t mRows)
{
    auto maskH = V::CreateMask<half>();
    V::RegTensor<half> bLo, bHi;
    V::DataCopy(bLo, bias);
    V::DataCopy(bHi, bias + 128U);
    uint16_t r = 0U;
    for (; r + 2U <= mRows; r += 2U) {
        const uint32_t base = static_cast<uint32_t>(r) * 256U;
        V::RegTensor<half> s0, s1;
        V::RegTensor<half> a0Lo, a0Hi, a1Lo, a1Hi, p0Lo, p0Hi, p1Lo, p1Hi;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s1, scaleH + r + 1U);
        V::DataCopy(a0Lo, acc + base);
        V::DataCopy(p0Lo, raw + base);
        V::DataCopy(a0Hi, acc + base + 128U);
        V::DataCopy(p0Hi, raw + base + 128U);
        V::DataCopy(a1Lo, acc + base + 256U);
        V::DataCopy(p1Lo, raw + base + 256U);
        V::DataCopy(a1Hi, acc + base + 384U);
        V::DataCopy(p1Hi, raw + base + 384U);
        V::Add<half>(a0Lo, a0Lo, p0Lo, maskH);
        V::Add<half>(a0Hi, a0Hi, p0Hi, maskH);
        V::Add<half>(a1Lo, a1Lo, p1Lo, maskH);
        V::Add<half>(a1Hi, a1Hi, p1Hi, maskH);
        V::Mul<half>(a0Lo, a0Lo, s0, maskH);
        V::Mul<half>(a0Hi, a0Hi, s0, maskH);
        V::Mul<half>(a1Lo, a1Lo, s1, maskH);
        V::Mul<half>(a1Hi, a1Hi, s1, maskH);
        V::Add<half>(a0Lo, a0Lo, bLo, maskH);
        V::Add<half>(a0Hi, a0Hi, bHi, maskH);
        V::Add<half>(a1Lo, a1Lo, bLo, maskH);
        V::Add<half>(a1Hi, a1Hi, bHi, maskH);
        V::DataCopy(dst + base, a0Lo, maskH);
        V::DataCopy(dst + base + 128U, a0Hi, maskH);
        V::DataCopy(dst + base + 256U, a1Lo, maskH);
        V::DataCopy(dst + base + 384U, a1Hi, maskH);
    }
    if (r < mRows) {
        const uint32_t base = static_cast<uint32_t>(r) * 256U;
        V::RegTensor<half> s0, aLo, aHi, pLo, pHi;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        V::DataCopy(aLo, acc + base);
        V::DataCopy(pLo, raw + base);
        V::DataCopy(aHi, acc + base + 128U);
        V::DataCopy(pHi, raw + base + 128U);
        V::Add<half>(aLo, aLo, pLo, maskH);
        V::Add<half>(aHi, aHi, pHi, maskH);
        V::Mul<half>(aLo, aLo, s0, maskH);
        V::Mul<half>(aHi, aHi, s0, maskH);
        V::Add<half>(aLo, aLo, bLo, maskH);
        V::Add<half>(aHi, aHi, bHi, maskH);
        V::DataCopy(dst + base, aLo, maskH);
        V::DataCopy(dst + base + 128U, aHi, maskH);
    }
}

// Bit-exact K RMSNorm(256) + 64-dim RoPE (matches QsaQkvRmsNormRopeLocalLM).
__aicore__ inline void NormRopeHead256(__ubuf__ half* dst, __ubuf__ half* ropeBase, __ubuf__ float* kScalePtr,
                                       __ubuf__ float* meansBuf, __ubuf__ float* invBuf, uint16_t mRows, float eps)
{
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> d0, d1, x0, x1, sum0, sum1, mean;
        for (uint16_t r = 0U; r < mRows; ++r) {
            __ubuf__ half* src = dst + static_cast<uint32_t>(r) * kHeadDim;
            Load(d0, src + 0U * kLanes, mask);
            Load(d1, src + 1U * kLanes, mask);
            V::Mul(sum0, d0, d0, mask);
            V::Mul(sum1, d1, d1, mask);
            Load(d0, src + 2U * kLanes, mask);
            Load(d1, src + 3U * kLanes, mask);
            V::Mul(x0, d0, d0, mask);
            V::Mul(x1, d1, d1, mask);
            V::Add(sum0, sum0, sum1, mask);
            V::Add(sum0, sum0, x0, mask);
            V::Add(sum0, sum0, x1, mask);
            V::ReduceSum(mean, sum0, mask);
            V::Muls(mean, mean, 1.0f / static_cast<float>(kHeadDim), first);
            V::Adds(mean, mean, eps, first);
            V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + r, mean, first);
        }
    }
    PipeBarrier<PIPE_V>();

    __VEC_SCOPE__
    {
        auto m64 = V::CreateMask<float>();
        V::RegTensor<float> m, ones, inv;
        V::DataCopy(m, meansBuf);
        V::Duplicate(ones, 1.0f, m64);
        RefineInverse(inv, m, ones, m64);
        V::DataCopy(invBuf, inv, m64);
    }
    PipeBarrier<PIPE_V>();

    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        auto m32 = V::CreateMask<float, V::MaskPattern::VL32>();
        V::RegTensor<float> ks0Lo, ks0Hi, ks1, ks2, ks3;
        V::DataCopy(ks0Lo, kScalePtr);
        V::DataCopy(ks0Hi, kScalePtr + kHalfRotary);
        V::DataCopy(ks1, kScalePtr + 1U * kLanes);
        V::DataCopy(ks2, kScalePtr + 2U * kLanes);
        V::DataCopy(ks3, kScalePtr + 3U * kLanes);

        V::RegTensor<float> bcast, c0, c1, s0, s1, a, b, p, q, d;
        for (uint16_t r = 0U; r < mRows; ++r) {
            __ubuf__ half* row = dst + static_cast<uint32_t>(r) * kHeadDim;
            __ubuf__ half* rope = ropeBase + static_cast<uint32_t>(r) * (2U * kRotaryWidth);
            Load(c0, rope, m32);
            Load(c1, rope + kHalfRotary, m32);
            Load(s0, rope + kRotaryWidth, m32);
            Load(s1, rope + kRotaryWidth + kHalfRotary, m32);
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(bcast, invBuf + r);

            Load(a, row, m32);
            Load(b, row + kHalfRotary, m32);
            V::Mul(a, a, bcast, m32);
            V::Mul(b, b, bcast, m32);
            V::Mul(a, a, ks0Lo, m32);
            V::Mul(b, b, ks0Hi, m32);
            RoundHalf(a, m32);
            RoundHalf(b, m32);
            V::Mul(p, a, c0, m32);
            V::Mul(q, b, s0, m32);
            RoundHalf(p, m32);
            RoundHalf(q, m32);
            V::Sub(p, p, q, m32);
            Store(row, p, m32);
            V::Mul(p, b, c1, m32);
            V::Mul(q, a, s1, m32);
            RoundHalf(p, m32);
            RoundHalf(q, m32);
            V::Add(p, p, q, m32);
            Store(row + kHalfRotary, p, m32);

            Load(d, row + 1U * kLanes, mask);
            V::Mul(p, d, bcast, mask);
            V::Mul(p, p, ks1, mask);
            Store(row + 1U * kLanes, p, mask);
            Load(d, row + 2U * kLanes, mask);
            V::Mul(p, d, bcast, mask);
            V::Mul(p, p, ks2, mask);
            Store(row + 2U * kLanes, p, mask);
            Load(d, row + 3U * kLanes, mask);
            V::Mul(p, d, bcast, mask);
            V::Mul(p, p, ks3, mask);
            Store(row + 3U * kLanes, p, mask);
        }
    }
}

// Bit-exact K8/V8 quantization (matches QsaKvCacheAppendLocalLM::ScaleRowsFused).
__aicore__ inline void ScaleRowsFused256(__ubuf__ half* data, __ubuf__ float* dest, uint16_t rows)
{
    __VEC_SCOPE__
    {
        auto all = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        auto halfWords = V::CreateMask<uint16_t>();
        V::MaskReg positive;
        V::RegTensor<int16_t> lanes;
        V::RegTensor<uint16_t> idx, ones;
        V::Arange(lanes, int16_t{0});
        V::Duplicate(ones, uint16_t{1}, halfWords);
        V::And(idx, reinterpret_cast<V::RegTensor<uint16_t>&>(lanes), ones, halfWords);
        V::RegTensor<float> one, zero, bound;
        V::Duplicate(one, 1.0f, all);
        V::Duplicate(zero, 0.0f, all);
        V::Duplicate(bound, 127.0f, all);
        for (uint16_t r = 0U; r < rows; ++r) {
            auto* row = data + static_cast<uint32_t>(r) * kHeadDim;
            V::RegTensor<half> h0, h1, h2, h3;
            V::RegTensor<float> a, b, c, d, peak, tmp, reduced, maximum, scale, inverse;
            V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(h0, row + 0U);
            V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(h1, row + 64U);
            V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(h2, row + 128U);
            V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(h3, row + 192U);
            V::Cast<float, half, kHalfToFloatSat>(a, h0, all);
            V::Cast<float, half, kHalfToFloatSat>(b, h1, all);
            V::Cast<float, half, kHalfToFloatSat>(c, h2, all);
            V::Cast<float, half, kHalfToFloatSat>(d, h3, all);
            V::Abs(peak, a, all);
            V::Abs(tmp, b, all);
            V::Max(peak, peak, tmp, all);
            V::Abs(tmp, c, all);
            V::Max(peak, peak, tmp, all);
            V::Abs(tmp, d, all);
            V::Max(peak, peak, tmp, all);
            V::ReduceMax(reduced, peak, all);
            V::Gather<uint16_t, uint16_t>(reinterpret_cast<V::RegTensor<uint16_t>&>(maximum),
                                          reinterpret_cast<V::RegTensor<uint16_t>&>(reduced), idx);
            V::Compare<float, CMPMODE::GT>(positive, maximum, zero, all);
            V::Div(scale, maximum, bound, all);
            V::Select(scale, scale, one, positive);
            V::Div(inverse, one, scale, all);
            V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(dest + r, scale, first);
            V::Mul(a, a, inverse, all);
            V::Mul(b, b, inverse, all);
            V::Mul(c, c, inverse, all);
            V::Mul(d, d, inverse, all);
            V::Cast<half, float, kFloatToHalfRintSat>(h0, a, all);
            V::Cast<half, float, kFloatToHalfRintSat>(h1, b, all);
            V::Cast<half, float, kFloatToHalfRintSat>(h2, c, all);
            V::Cast<half, float, kFloatToHalfRintSat>(h3, d, all);
            V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(row + 0U, h0, all);
            V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(row + 64U, h1, all);
            V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(row + 128U, h2, all);
            V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(row + 192U, h3, all);
        }
    }
}

// Bit-exact K8 8-stripe packing (matches QsaKvCacheAppendLocalLM::PackKeyStripes).
__aicore__ inline void PackKeyStripes(__ubuf__ int8_t* dstI8, __ubuf__ int8_t* srcI8, uint16_t rows)
{
    auto* s = reinterpret_cast<__ubuf__ uint32_t*>(srcI8);
    auto* d = reinterpret_cast<__ubuf__ uint32_t*>(dstI8);
    constexpr uint32_t kRowU32 = kHeadDim / sizeof(uint32_t);   // 64
    constexpr uint32_t kStripeU32 = kStripe / sizeof(uint32_t); // 8
    const uint32_t stripeSpan = static_cast<uint32_t>(rows) * kStripeU32;
    __VEC_SCOPE__
    {
        auto m8 = V::CreateMask<uint32_t, V::MaskPattern::VL8>();
        for (uint16_t r = 0U; r < rows; ++r) {
            auto* sr = s + static_cast<uint32_t>(r) * kRowU32;
            const uint32_t dr = static_cast<uint32_t>(r) * kStripeU32;
            V::RegTensor<uint32_t> t0, t1, t2, t3, t4, t5, t6, t7;
            V::DataCopy(t0, sr + 0U);
            V::DataCopy(t1, sr + 8U);
            V::DataCopy(t2, sr + 16U);
            V::DataCopy(t3, sr + 24U);
            V::DataCopy(t4, sr + 32U);
            V::DataCopy(t5, sr + 40U);
            V::DataCopy(t6, sr + 48U);
            V::DataCopy(t7, sr + 56U);
            V::DataCopy(d + 0U * stripeSpan + dr, t0, m8);
            V::DataCopy(d + 1U * stripeSpan + dr, t1, m8);
            V::DataCopy(d + 2U * stripeSpan + dr, t2, m8);
            V::DataCopy(d + 3U * stripeSpan + dr, t3, m8);
            V::DataCopy(d + 4U * stripeSpan + dr, t4, m8);
            V::DataCopy(d + 5U * stripeSpan + dr, t5, m8);
            V::DataCopy(d + 6U * stripeSpan + dr, t6, m8);
            V::DataCopy(d + 7U * stripeSpan + dr, t7, m8);
        }
    }
}

struct SubCtx {
    uint32_t m0;
    uint32_t mAct;
    uint32_t n1t;
    uint32_t mFrac;
};
} // namespace

class W4a8QsaKvNormRopeAppendKernel {
public:
    __aicore__ W4a8QsaKvNormRopeAppendKernel() = default;

    __aicore__ inline void Init(GM_ADDR xAddr, GM_ADDR wkAddr, GM_ADDR bkAddr, GM_ADDR x1ScaleAddr,
                                GM_ADDR x2ScaleKAddr, GM_ADDR wvAddr, GM_ADDR bvAddr, GM_ADDR x2ScaleVAddr,
                                GM_ADDR rotaryAddr, GM_ADDR kGainAddr, GM_ADDR draftValAddr, GM_ADDR draftKeyCodesAddr,
                                GM_ADDR draftKeyScalesAddr, GM_ADDR freshKeyAddr, GM_ADDR freshValAddr,
                                GM_ADDR kvSyncAddr, uint32_t m, uint32_t capacity, uint32_t begin, uint32_t liveRows,
                                bool valid, float eps)
    {
        m_ = m;
        capacity_ = capacity;
        begin_ = begin;
        liveRows_ = liveRows;
        valid_ = valid;
        eps_ = eps;

        x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(xAddr), static_cast<uint64_t>(m_) * kK);
        wkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(wkAddr),
                              static_cast<uint64_t>(kJAll) * kN1Total * kInt32PerBFrac);
        bkGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bkAddr), kN);
        x1ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x1ScaleAddr), m_);
        x2ScaleKGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(x2ScaleKAddr),
                                    static_cast<uint64_t>(kGroups) * kN);
        wvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(wvAddr),
                              static_cast<uint64_t>(kJAll) * kN1Total * kInt32PerBFrac);
        bvGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bvAddr), kN);
        x2ScaleVGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(x2ScaleVAddr),
                                    static_cast<uint64_t>(kGroups) * kN);
        rotaryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rotaryAddr),
                                  static_cast<uint64_t>(m_) * (2U * kRotaryWidth));
        kGainGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kGainAddr), kHeadDim);

        draftValGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(draftValAddr),
                                    static_cast<uint64_t>(kKvHeads) * capacity_ * kHeadDim);
        draftKeyCodesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(draftKeyCodesAddr),
                                         static_cast<uint64_t>(kKvHeads) * capacity_ * kHeadDim);
        draftKeyScalesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(draftKeyScalesAddr),
                                          static_cast<uint64_t>(2U * kKvHeads) * capacity_);
        freshKeyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(freshKeyAddr),
                                    static_cast<uint64_t>(kKvHeads) * m_ * kHeadDim);
        freshValGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(freshValAddr),
                                    static_cast<uint64_t>(kKvHeads) * m_ * kHeadDim);
        kvSyncGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(kvSyncAddr), 8U);

        constexpr uint32_t kL1CapBytes = 1024U * 1024U;
        constexpr uint32_t kL0ACapBytes = 64U * 1024U;
        constexpr uint32_t kL0BCapBytes = 64U * 1024U;
        constexpr uint32_t kL0CCapBytes = 128U * 1024U;
        constexpr uint32_t kUbCapBytes = 128U * 1024U;
        static_assert(
            2U * kASlotBytes + kKvHeads * kBPanelBytes + kKvHeads * kSPanelElems * sizeof(uint64_t) <= kL1CapBytes,
            "W4a8QsaKvNormRopeAppend L1 overflow");
        static_assert(2U * kAL0SlotBytes <= kL0ACapBytes, "W4a8QsaKvNormRopeAppend L0A overflow");
        static_assert(2U * kBL0SlotBytes <= kL0BCapBytes, "W4a8QsaKvNormRopeAppend L0B overflow");
        static_assert(2U * kTileElems * sizeof(int32_t) <= kL0CCapBytes, "W4a8QsaKvNormRopeAppend L0C overflow");
        static_assert(4U * kTileElems * sizeof(half) + 3U * kTileElems * sizeof(int8_t) +
                              kPairRows * (2U * kRotaryWidth) * sizeof(half) + kHeadDim * sizeof(float) +
                              kN * sizeof(half) + kScaleBatchRows * sizeof(float) + kScaleBatchRows * sizeof(half) +
                              kPairRows * sizeof(float) + 2U * kLanes * sizeof(float) + 8U * sizeof(int32_t) <=
                          kUbCapBytes,
                      "W4a8QsaKvNormRopeAppend UB overflow");

        // L1: 2*128 KiB A (256) + 2*256 KiB B (512) + 2*32 KiB S (64) = 832 KiB <= 1024 KiB!
        aBufL1_ = l1_.Alloc<int8_t>(2U * kASlotBytes);
        bBufL1I32_ = l1_.Alloc<int32_t>((kKvHeads * kBPanelBytes) / sizeof(int32_t));
        bBufL1_ = bBufL1I32_.ReinterpretCast<int8_t>();
        sBufL1U64_ = l1_.Alloc<uint64_t>(kKvHeads * kSPanelElems);

        aBufL0_ = l0a_.Alloc<int8_t>(2U * kAL0SlotBytes);
        bBufL0_ = l0b_.Alloc<int8_t>(2U * kBL0SlotBytes);
        cBufL0_ = l0c_.Alloc<int32_t>(2U * kTileElems);

        // UB: 4*16 KiB (64) + bytesTmp(8) + bytesOut0/1(16) + rope(16) + kScaleF32(1)
        //     + bias(1) + x1ScaleF32(1.5) + x1ScaleH(0.75) + kvScales(0.25) + means/inv(0.5) + receipt(0.03)
        //     = 109.03 KiB <= 118 KiB!
        acc0Ub_ = ub_.Alloc<half>(kTileElems);
        acc1Ub_ = ub_.Alloc<half>(kTileElems);
        raw0Ub_ = ub_.Alloc<half>(kTileElems);
        raw1Ub_ = ub_.Alloc<half>(kTileElems);
        bytesTmpUb_ = ub_.Alloc<int8_t>(kTileElems);
        bytesOut0Ub_ = ub_.Alloc<int8_t>(kTileElems);
        bytesOut1Ub_ = ub_.Alloc<int8_t>(kTileElems);
        ropeUb_ = ub_.Alloc<half>(kPairRows * (2U * kRotaryWidth));
        kScaleF32_ = ub_.Alloc<float>(kHeadDim);
        biasUb_ = ub_.Alloc<half>(kN);
        x1ScaleUb_ = ub_.Alloc<float>(kScaleBatchRows);
        x1ScaleH_ = ub_.Alloc<half>(kScaleBatchRows);
        kvScalesUb_ = ub_.Alloc<float>(kPairRows);
        meansUb_ = ub_.Alloc<float>(kLanes);
        invUb_ = ub_.Alloc<float>(kLanes);
        receiptUb_ = ub_.Alloc<int32_t>(8U);
    }

    __aicore__ inline void Process()
    {
        if (valid_ && liveRows_ > 0U) {
            set_loop3_para(1);
            fbuf_ = AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, 256U);
            fpcSlot0_ = (reinterpret_cast<uint64_t>(fbuf_) >> 7U) << 8U;
            set_fpc(fpcSlot0_);
            PipeBarrier<PIPE_FIX>();

            // Preload k_gain + 1.0f into kScaleF32_ and init meansUb_ to 1.0f ONCE.
            DataCopy(raw0Ub_, kGainGm_, kHeadDim);
            Duplicate(meansUb_, 1.0f, kLanes);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            PreloadGainPlusOne256(kScaleF32_, raw0Ub_);
            PipeBarrier<PIPE_V>();

            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID3);
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4); // x1Scale
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5); // bias
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6); // rope
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); // bytesOut0 + kvScales[0..31]
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1); // bytesOut1 + kvScales[32..63]

            // Pass 1: Key projection + RMSNorm + RoPE + optional fresh_key + K8 stripe cache append!
            RunPass(true, wkGm_, bkGm_, x2ScaleKGm_);

            // Synchronize L1/UB/FBUF cleanly before reusing L1 for Value weights!
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID7);

            // Pass 2: Value projection + optional fresh_value + V8 cache append!
            RunPass(false, wvGm_, bvGm_, x2ScaleVGm_);

            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID3);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);

            PipeBarrier<PIPE_MTE3>();
            PipeBarrier<PIPE_FIX>();
            AscendCUtils::FreeTemporaryFbBuffer<uint64_t>(fbuf_);
        }

        // Write kv_sync receipt after all cache writes complete!
        const int32_t endVal = valid_ ? static_cast<int32_t>(begin_ + liveRows_) : -1;
        receiptUb_.SetValue(0, endVal);
        for (uint32_t i = 1U; i < 8U; ++i) {
            receiptUb_.SetValue(i, 0);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        DataCopy(kvSyncGm_, receiptUb_, 8U);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    }

private:
    __aicore__ inline void LoadX1PairToL1(uint32_t aSlot, uint32_t m0, uint32_t mActPair)
    {
        const uint32_t mAct0 = MinU(kTM, mActPair);
        const uint32_t mFrac0 = CeilDivU(mAct0, kAFracM) * kAFracM;
        Nd2NzParams nd0{};
        nd0.ndNum = 1U;
        nd0.nValue = static_cast<uint16_t>(mAct0);
        nd0.dValue = static_cast<uint16_t>(kK);
        nd0.srcDValue = static_cast<uint16_t>(kK);
        nd0.dstNzC0Stride = static_cast<uint16_t>(mFrac0);
        nd0.dstNzNStride = 1U;
        DataCopy(aBufL1_[aSlot * kASlotBytes], x1Gm_[static_cast<uint64_t>(m0) * kK], nd0);

        if (mActPair > kTM) {
            const uint32_t mAct1 = mActPair - kTM;
            const uint32_t mFrac1 = CeilDivU(mAct1, kAFracM) * kAFracM;
            Nd2NzParams nd1{};
            nd1.ndNum = 1U;
            nd1.nValue = static_cast<uint16_t>(mAct1);
            nd1.dValue = static_cast<uint16_t>(kK);
            nd1.srcDValue = static_cast<uint16_t>(kK);
            nd1.dstNzC0Stride = static_cast<uint16_t>(mFrac1);
            nd1.dstNzNStride = 1U;
            DataCopy(aBufL1_[aSlot * kASlotBytes + kASubBytes], x1Gm_[static_cast<uint64_t>(m0 + kTM) * kK], nd1);
        }
    }

    __aicore__ inline void LoadPanelBAndS(uint32_t head, GlobalTensor<int32_t>& wGm, GlobalTensor<uint64_t>& sGm)
    {
        const uint32_t t0 = (head * kTN) / kBFracN;
        const uint64_t srcBase = static_cast<uint64_t>(t0) * kInt32PerBFrac;
        DataCopyExtParams bParams{static_cast<uint16_t>(kJAll), static_cast<uint32_t>(kTCol * kBFracBytes),
                                  static_cast<uint32_t>((kN1Total - kTCol) * kBFracBytes), 0U, 0U};
        DataCopyPad(bBufL1I32_[(head * kBPanelBytes) / sizeof(int32_t)], wGm[srcBase], bParams,
                    DataCopyPadExtParams<int32_t>());

        const DataCopyParams sBurst{
            static_cast<uint16_t>(kGroups),
            static_cast<uint16_t>((kTN * sizeof(uint64_t)) / 32U),
            static_cast<uint16_t>(((kN - kTN) * sizeof(uint64_t)) / 32U),
            0U,
        };
        DataCopy(sBufL1U64_[head * kSPanelElems], sGm[head * kTN], sBurst);
    }

    __aicore__ inline void LoadX1Scales(uint32_t m0, uint32_t rows)
    {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
        const DataCopyExtParams ext{1U, rows * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        const DataCopyPadExtParams<float> pad{false, 0U, 0U, 0.0f};
        DataCopyPad(x1ScaleUb_, x1ScaleGm_[m0], ext, pad);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
        Cast(x1ScaleH_, x1ScaleUb_, RoundMode::CAST_RINT, rows);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void LoadL1ToL0A(uint32_t l0Slot, uint32_t aL1ByteOff, uint32_t n1t, uint32_t mFrac)
    {
        LocalTensor<int8_t> aL0 = aBufL0_[l0Slot * kAL0SlotBytes];
        const LoadData2DParams ld{0U, static_cast<uint8_t>(n1t), 1U, 0U, static_cast<uint16_t>(kK1PerGroup - 1U), false,
                                  0U};
#pragma unroll 4
        for (uint32_t k1 = 0U; k1 < kK1PerGroup; ++k1) {
            LoadData(aL0[k1 * kAFracBytes], aBufL1_[aL1ByteOff + k1 * mFrac * kAFracK], ld);
        }
    }

    __aicore__ inline void LoadL1ToL0B(uint32_t l0Slot, uint32_t bL1ByteOff)
    {
        LocalTensor<int8_t> bL0 = bBufL0_[l0Slot * kBL0SlotBytes];
        LoadData2DParams params{};
        params.repeatTimes = static_cast<uint8_t>(kJPerGroup * kTCol);
        params.srcStride = 1U;
        params.dstGap = 0U;
        LoadData(bL0, bBufL1_[bL1ByteOff], params);
    }

    __aicore__ inline void LoadFbuf16Bursts(uint32_t sL1OffsetElems)
    {
        // Mandatory Kirin X90 redline: BAR.F before AND after every MOV_L1_TO_FB!
        auto* srcL1 = reinterpret_cast<__cbuf__ uint64_t*>(sBufL1U64_[sL1OffsetElems].GetPhyAddr());
        PipeBarrier<PIPE_FIX>();
        copy_cbuf_to_fbuf(fbuf_, srcL1, 1U, 16U, 0U, 0U);
        PipeBarrier<PIPE_FIX>();
        set_fpc(fpcSlot0_);
    }

    __aicore__ inline void EmitMmad(uint32_t aSlot, uint32_t bSlot, uint32_t cSlot, uint32_t mFrac)
    {
        auto* cPtr = reinterpret_cast<__cc__ int32_t*>(cBufL0_[cSlot * kTileElems].GetPhyAddr());
        auto* aPtr = reinterpret_cast<__ca__ int8_t*>(aBufL0_[aSlot * kAL0SlotBytes].GetPhyAddr());
        auto* bPtr = reinterpret_cast<__cb__ void*>(bBufL0_[bSlot * kBL0SlotBytes].GetPhyAddr());
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        mad_s8s4(cPtr, aPtr, bPtr, 0, static_cast<uint16_t>(mFrac), static_cast<uint16_t>(kGroupK),
                 static_cast<uint16_t>(kTN), 0, false, false, true);
#else
#error "Unsupported NPU architecture for mad_s8s4"
#endif
    }

    __aicore__ inline void EmitFixCopy(__ubuf__ half* dstPtr, uint32_t cSlot, uint32_t mAct, uint32_t mFrac)
    {
        auto* cPtr = reinterpret_cast<__cc__ int32_t*>(cBufL0_[cSlot * kTileElems].GetPhyAddr());
        const uint64_t geom = (static_cast<uint64_t>(kTN) << 32U) | (static_cast<uint64_t>(mAct) << 16U) |
                              (static_cast<uint64_t>(kTN) << 4U);
        const uint64_t conv = (kL0CToUbModeDeqNd << 32U) | static_cast<uint64_t>(mFrac);
        copy_matrix_cc_to_ub(dstPtr, cPtr, geom, conv);
    }

    __aicore__ inline void RunAdd(__ubuf__ half* accPtr, __ubuf__ half* rawPtr, uint32_t mAct)
    {
        VF_CALL<AddHalfN256VF>(accPtr, rawPtr, static_cast<uint16_t>(mAct * 2U));
    }

    __aicore__ inline void RunEpilogue(__ubuf__ half* dstPtr, __ubuf__ half* accPtr, __ubuf__ half* rawPtr,
                                       uint32_t mAct, uint32_t x1sOff, uint32_t head)
    {
        auto* scalePtr = reinterpret_cast<__ubuf__ half*>(x1ScaleH_[x1sOff].GetPhyAddr());
        auto* biasPtr = reinterpret_cast<__ubuf__ half*>(biasUb_[head * kTN].GetPhyAddr());
        VF_CALL<EpilogueN256VF>(dstPtr, accPtr, rawPtr, scalePtr, biasPtr, static_cast<uint16_t>(mAct));
    }

    __aicore__ inline void FinishAndAppendSub(bool isKey, uint32_t subSlot, uint32_t head, LocalTensor<half>& rawUb,
                                              uint32_t m0, uint32_t mAct, uint32_t ropeRowOff)
    {
        auto* rawPtr = reinterpret_cast<__ubuf__ half*>(rawUb.GetPhyAddr());
        auto* ropePtr = reinterpret_cast<__ubuf__ half*>(ropeUb_[ropeRowOff * (2U * kRotaryWidth)].GetPhyAddr());
        auto* kScalePtr = reinterpret_cast<__ubuf__ float*>(kScaleF32_.GetPhyAddr());
        auto* meansPtr = reinterpret_cast<__ubuf__ float*>(meansUb_.GetPhyAddr());
        auto* invPtr = reinterpret_cast<__ubuf__ float*>(invUb_.GetPhyAddr());
        auto& outBytes = (subSlot == 0U) ? bytesOut0Ub_ : bytesOut1Ub_;
        auto* outBytesPtr = reinterpret_cast<__ubuf__ int8_t*>(outBytes.GetPhyAddr());
        auto* tmpBytesPtr = reinterpret_cast<__ubuf__ int8_t*>(bytesTmpUb_.GetPhyAddr());
        const uint32_t kvScaleOff = subSlot * kTM;
        auto* kvScalePtr = reinterpret_cast<__ubuf__ float*>(kvScalesUb_[kvScaleOff].GetPhyAddr());

        if (isKey) {
            PipeBarrier<PIPE_V>();
            NormRopeHead256(rawPtr, ropePtr, kScalePtr, meansPtr, invPtr, static_cast<uint16_t>(mAct), eps_);
        }

        // Write fresh_key / fresh_value ONLY when prefix (begin_) == 0!
        if (begin_ == 0U) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
            if (isKey) {
                DataCopy(
                    freshKeyGm_[static_cast<uint64_t>(head) * m_ * kHeadDim + static_cast<uint64_t>(m0) * kHeadDim],
                    rawUb, mAct * kHeadDim);
            } else {
                DataCopy(
                    freshValGm_[static_cast<uint64_t>(head) * m_ * kHeadDim + static_cast<uint64_t>(m0) * kHeadDim],
                    rawUb, mAct * kHeadDim);
            }
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        }

        // Wait for previous MTE3 DMA on outBytes + kvScalesUb_[kvScaleOff] before overwriting!
        if (subSlot == 0U) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        } else {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }

        PipeBarrier<PIPE_V>();
        ScaleRowsFused256(rawPtr, kvScalePtr, static_cast<uint16_t>(mAct));
        PipeBarrier<PIPE_V>();

        const uint32_t pos0 = begin_ + m0;
        const uint32_t plane = isKey ? head : (kKvHeads + head);

        if (isKey) {
            Cast(bytesTmpUb_, rawUb, RoundMode::CAST_RINT, mAct * kHeadDim);
            PipeBarrier<PIPE_V>();

            // Handle arbitrary begin_ alignment across 128-row cache tiles (at most 2 parts!).
            const uint32_t tileRoom = kCacheTile - (pos0 % kCacheTile);
            const uint32_t part0 = MinU(mAct, tileRoom);
            PackKeyStripes(outBytesPtr, tmpBytesPtr, static_cast<uint16_t>(part0));
            if (subSlot == 0U) {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            } else {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            }
            const uint64_t headOff = static_cast<uint64_t>(head) * capacity_ * kHeadDim;
            const uint64_t base0 = headOff + static_cast<uint64_t>(pos0 - (pos0 % kCacheTile)) * kHeadDim +
                                   static_cast<uint64_t>(pos0 % kCacheTile) * kStripe;
            const DataCopyParams burst0{static_cast<uint16_t>(kStripes), static_cast<uint16_t>(part0), 0U,
                                        static_cast<uint16_t>(kCacheTile - part0)};
            DataCopy(draftKeyCodesGm_[base0], outBytes, burst0);

            if (part0 < mAct) {
                // Rare unaligned boundary crossing: wait for outBytes, pack part1, emit part1!
                if (subSlot == 0U) {
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                } else {
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
                }
                const uint32_t part1 = mAct - part0;
                const uint32_t pos1 = pos0 + part0;
                PackKeyStripes(outBytesPtr, tmpBytesPtr + part0 * kHeadDim, static_cast<uint16_t>(part1));
                if (subSlot == 0U) {
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                } else {
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                }
                const uint64_t base1 = headOff + static_cast<uint64_t>(pos1 - (pos1 % kCacheTile)) * kHeadDim +
                                       static_cast<uint64_t>(pos1 % kCacheTile) * kStripe;
                const DataCopyParams burst1{static_cast<uint16_t>(kStripes), static_cast<uint16_t>(part1), 0U,
                                            static_cast<uint16_t>(kCacheTile - part1)};
                DataCopy(draftKeyCodesGm_[base1], outBytes, burst1);
            }
        } else {
            Cast(outBytes, rawUb, RoundMode::CAST_RINT, mAct * kHeadDim);
            if (subSlot == 0U) {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            } else {
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
            }
            // Split across 128-row KV35 cache tiles so unaligned multi-turn appends stay within one segment.
            const uint32_t tileRoom = kCacheTile - (pos0 % kCacheTile);
            const uint32_t part0 = MinU(mAct, tileRoom);
            const uint64_t headOff = static_cast<uint64_t>(head) * capacity_ * kHeadDim;
            DataCopy(draftValGm_[headOff + static_cast<uint64_t>(pos0) * kHeadDim], outBytes, part0 * kHeadDim);
            if (part0 < mAct) {
                const uint32_t part1 = mAct - part0;
                DataCopy(draftValGm_[headOff + static_cast<uint64_t>(pos0 + part0) * kHeadDim],
                         outBytes[part0 * kHeadDim], part1 * kHeadDim);
            }
        }

        const DataCopyExtParams sExt{1U, mAct * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(draftKeyScalesGm_[static_cast<uint64_t>(plane) * capacity_ + pos0], kvScalesUb_[kvScaleOff], sExt);

        if (subSlot == 0U) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        } else {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
    }

    __aicore__ inline void RunPass(bool isKey, GlobalTensor<int32_t>& wGm, GlobalTensor<half>& biasGm,
                                   GlobalTensor<uint64_t>& sGm)
    {
        auto* acc0Ptr = reinterpret_cast<__ubuf__ half*>(acc0Ub_.GetPhyAddr());
        auto* acc1Ptr = reinterpret_cast<__ubuf__ half*>(acc1Ub_.GetPhyAddr());
        auto* raw0Ptr = reinterpret_cast<__ubuf__ half*>(raw0Ub_.GetPhyAddr());
        auto* raw1Ptr = reinterpret_cast<__ubuf__ half*>(raw1Ub_.GetPhyAddr());

        // Pipeline panel 0 + full bias + A[0] FIRST so mt=0,head=0 starts immediately while panel 1 loads!
        LoadPanelBAndS(0U, wGm, sGm);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID2);

        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
        DataCopy(biasUb_, biasGm, kN);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

        const uint32_t mTiles = CeilDivU(liveRows_, kPairRows);
        {
            const uint32_t mAct0 = MinU(kPairRows, liveRows_);
            WaitMte1Mte2ASlot(0U);
            LoadX1PairToL1(0U, 0U, mAct0);
            SetMte2Mte1ASlot(0U);
        }

        LoadPanelBAndS(1U, wGm, sGm);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID3);

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

        for (uint32_t mt = 0U; mt < mTiles; ++mt) {
            const uint32_t aSlot = mt & 1U;
            const uint32_t nextASlot = aSlot ^ 1U;
            const uint32_t m0 = mt * kPairRows;
            const uint32_t mActPair = MinU(kPairRows, liveRows_ - m0);
            const bool isPaired = (mActPair > kTM);

            if ((mt % 6U) == 0U) {
                const uint32_t batchRows = MinU(kScaleBatchRows, liveRows_ - m0);
                LoadX1Scales(m0, batchRows);
            }
            const uint32_t x1sBase = (mt % 6U) * kPairRows;

            WaitMte2Mte1ASlot(aSlot);
            if (isKey) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
                DataCopy(ropeUb_, rotaryGm_[static_cast<uint64_t>(m0) * (2U * kRotaryWidth)],
                         mActPair * (2U * kRotaryWidth));
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            }
            if (mt + 1U < mTiles) {
                const uint32_t nm0 = (mt + 1U) * kPairRows;
                const uint32_t nmAct = MinU(kPairRows, liveRows_ - nm0);
                WaitMte1Mte2ASlot(nextASlot);
                LoadX1PairToL1(nextASlot, nm0, nmAct);
                SetMte2Mte1ASlot(nextASlot);
            }

            const SubCtx ctx0{m0, MinU(kTM, mActPair), CeilDivU(MinU(kTM, mActPair), kAFracM),
                              CeilDivU(MinU(kTM, mActPair), kAFracM) * kAFracM};
            const uint32_t mAct1 = isPaired ? (mActPair - kTM) : 0U;
            const SubCtx ctx1{m0 + kTM, mAct1, isPaired ? CeilDivU(mAct1, kAFracM) : 0U,
                              isPaired ? (CeilDivU(mAct1, kAFracM) * kAFracM) : 0U};
            const uint32_t aBase0 = aSlot * kASlotBytes;
            const uint32_t aBase1 = aBase0 + kASubBytes;

            for (uint32_t head = 0U; head < kKvHeads; ++head) {
                if ((mt == 0U) && (head == 1U)) {
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
                    wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID3);
                }
                const uint32_t bBase = head * kBPanelBytes;
                const uint32_t sBase = head * kSPanelElems;

                if (isPaired) {
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    LoadL1ToL0A(0U, aBase0, ctx0.n1t, ctx0.mFrac);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                    LoadL1ToL0B(0U, bBase);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    LoadL1ToL0A(1U, aBase1, ctx1.n1t, ctx1.mFrac);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

                    for (uint32_t g = 0U; g < kGroups; ++g) {
                        const uint32_t bSlot = g & 1U;
                        const uint32_t nextBSlot = bSlot ^ 1U;

                        // sub0 MMAD
                        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                        WaitMte1MBSlot(bSlot);
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                        EmitMmad(0U, bSlot, 0U, ctx0.mFrac);
                        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

                        if (g + 1U < kGroups) {
                            const uint32_t ng = g + 1U;
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                            LoadL1ToL0A(0U, aBase0 + ng * kGroupK * ctx0.mFrac, ctx0.n1t, ctx0.mFrac);
                            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                            WaitMMte1BSlot(nextBSlot);
                            LoadL1ToL0B(nextBSlot, bBase + ng * kJPerGroup * kTCol * kBFracBytes);
                            SetMte1MBSlot(nextBSlot);
                        }

                        // sub0 FIX (loads FBUF once for both sub0 and sub1!)
                        LoadFbuf16Bursts(sBase + g * kTN);
                        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                        if (g == 0U) {
                            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                            EmitFixCopy(acc0Ptr, 0U, ctx0.mAct, ctx0.mFrac);
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                        } else {
                            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
                            EmitFixCopy(raw0Ptr, 0U, ctx0.mAct, ctx0.mFrac);
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
                        }

                        if (g >= 1U && g <= 2U) {
                            if (g == 1U) {
                                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                            }
                            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
                            RunAdd(acc0Ptr, raw0Ptr, ctx0.mAct);
                            set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
                        } else if (g >= 4U) {
                            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
                            RunAdd(acc1Ptr, raw1Ptr, ctx1.mAct);
                            set_flag(PIPE_V, PIPE_FIX, EVENT_ID3);
                        }

                        // sub1 MMAD (reuses L0B[bSlot]!)
                        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                        EmitMmad(1U, bSlot, 1U, ctx1.mFrac);
                        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                        SetMMte1BSlot(bSlot);
                        set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

                        if (g + 1U < kGroups) {
                            const uint32_t ng = g + 1U;
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                            LoadL1ToL0A(1U, aBase1 + ng * kGroupK * ctx1.mFrac, ctx1.n1t, ctx1.mFrac);
                            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                        } else if (head == kKvHeads - 1U) {
                            SetMte1Mte2ASlot(aSlot);
                        }

                        // sub1 FIX (ZERO MOV_L1_TO_FB, ZERO BAR.F!)
                        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                        if (g == 0U) {
                            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                            EmitFixCopy(acc1Ptr, 1U, ctx1.mAct, ctx1.mFrac);
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                        } else if (g <= 2U) {
                            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
                            EmitFixCopy(raw0Ptr, 1U, ctx1.mAct, ctx1.mFrac);
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
                        } else {
                            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID3);
                            EmitFixCopy(raw1Ptr, 1U, ctx1.mAct, ctx1.mFrac);
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
                        }

                        if (g >= 1U && g <= 2U) {
                            if (g == 1U) {
                                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                            }
                            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
                            RunAdd(acc1Ptr, raw0Ptr, ctx1.mAct);
                            set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
                        } else if (g >= 3U && g < 15U) {
                            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
                            RunAdd(acc0Ptr, raw0Ptr, ctx0.mAct);
                            set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
                        } else if (g == 15U) {
                            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
                            if (isKey && (head == 0U)) {
                                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                            }
                            RunEpilogue(raw0Ptr, acc0Ptr, raw0Ptr, ctx0.mAct, x1sBase, head);
                            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                            FinishAndAppendSub(isKey, 0U, head, raw0Ub_, ctx0.m0, ctx0.mAct, 0U);
                            set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
                        }
                    }

                    // Finalize sub1 after g == 15!
                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
                    RunEpilogue(raw1Ptr, acc1Ptr, raw1Ptr, ctx1.mAct, x1sBase + kTM, head);
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    FinishAndAppendSub(isKey, 1U, head, raw1Ub_, ctx1.m0, ctx1.mAct, kTM);
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID3);
                    if (isKey && (head == kKvHeads - 1U)) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
                    }
                } else {
                    // Lone trailing tile (mActPair <= 32)
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    LoadL1ToL0A(0U, aBase0, ctx0.n1t, ctx0.mFrac);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                    LoadL1ToL0B(0U, bBase);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

                    for (uint32_t g = 0U; g < kGroups; ++g) {
                        const uint32_t slot = g & 1U;
                        const uint32_t nextSlot = slot ^ 1U;

                        WaitMte1MSlot(slot);
                        WaitMte1MBSlot(slot);
                        WaitFixMSlot(slot);
                        EmitMmad(slot, slot, slot, ctx0.mFrac);
                        SetMMte1Slot(slot);
                        SetMMte1BSlot(slot);
                        SetMFixSlot(slot);

                        if (g + 1U < kGroups) {
                            const uint32_t ng = g + 1U;
                            WaitMMte1Slot(nextSlot);
                            LoadL1ToL0A(nextSlot, aBase0 + ng * kGroupK * ctx0.mFrac, ctx0.n1t, ctx0.mFrac);
                            SetMte1MSlot(nextSlot);
                            WaitMMte1BSlot(nextSlot);
                            LoadL1ToL0B(nextSlot, bBase + ng * kJPerGroup * kTCol * kBFracBytes);
                            SetMte1MBSlot(nextSlot);
                        } else if (head == kKvHeads - 1U) {
                            SetMte1Mte2ASlot(aSlot);
                        }

                        LoadFbuf16Bursts(sBase + g * kTN);
                        WaitMFixSlot(slot);
                        if (g == 0U) {
                            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                            EmitFixCopy(acc0Ptr, 0U, ctx0.mAct, ctx0.mFrac);
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                        } else if (slot == 1U) {
                            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID3);
                            EmitFixCopy(raw1Ptr, 1U, ctx0.mAct, ctx0.mFrac);
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
                        } else {
                            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
                            EmitFixCopy(raw0Ptr, 0U, ctx0.mAct, ctx0.mFrac);
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
                        }

                        if (g >= 2U) {
                            const uint32_t prev = g - 1U;
                            if (prev == 1U) {
                                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                            }
                            if ((prev & 1U) == 1U) {
                                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
                                RunAdd(acc0Ptr, raw1Ptr, ctx0.mAct);
                                set_flag(PIPE_V, PIPE_FIX, EVENT_ID3);
                            } else {
                                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
                                RunAdd(acc0Ptr, raw0Ptr, ctx0.mAct);
                                set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
                            }
                        }
                    }

                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
                    if (isKey && (head == 0U)) {
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                    }
                    RunEpilogue(raw1Ptr, acc0Ptr, raw1Ptr, ctx0.mAct, x1sBase, head);
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                    FinishAndAppendSub(isKey, 0U, head, raw1Ub_, ctx0.m0, ctx0.mAct, 0U);
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID3);
                    if (isKey && (head == kKvHeads - 1U)) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
                    }
                }
            }
            if (((mt % 6U) == 5U) || (mt + 1U == mTiles)) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
            }
        }
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
    }

    uint32_t m_ = 0U;
    uint32_t capacity_ = 0U;
    uint32_t begin_ = 0U;
    uint32_t liveRows_ = 0U;
    bool valid_ = false;
    float eps_ = 1e-6f;

    GlobalTensor<int8_t> x1Gm_;
    GlobalTensor<int32_t> wkGm_, wvGm_;
    GlobalTensor<half> bkGm_, bvGm_;
    GlobalTensor<float> x1ScaleGm_;
    GlobalTensor<uint64_t> x2ScaleKGm_, x2ScaleVGm_;
    GlobalTensor<half> rotaryGm_, kGainGm_;
    GlobalTensor<int8_t> draftValGm_, draftKeyCodesGm_;
    GlobalTensor<float> draftKeyScalesGm_;
    GlobalTensor<half> freshKeyGm_, freshValGm_;
    GlobalTensor<int32_t> kvSyncGm_;

    LocalMemAllocator<Hardware::L1> l1_;
    LocalMemAllocator<Hardware::L0A> l0a_;
    LocalMemAllocator<Hardware::L0B> l0b_;
    LocalMemAllocator<Hardware::L0C> l0c_;
    LocalMemAllocator<Hardware::UB> ub_;

    LocalTensor<int8_t> aBufL1_, bBufL1_;
    LocalTensor<int32_t> bBufL1I32_;
    LocalTensor<uint64_t> sBufL1U64_;
    LocalTensor<int8_t> aBufL0_, bBufL0_;
    LocalTensor<int32_t> cBufL0_;

    LocalTensor<half> acc0Ub_, acc1Ub_, raw0Ub_, raw1Ub_;
    LocalTensor<int8_t> bytesTmpUb_, bytesOut0Ub_, bytesOut1Ub_;
    LocalTensor<half> ropeUb_, biasUb_, x1ScaleH_;
    LocalTensor<float> kScaleF32_, x1ScaleUb_, kvScalesUb_, meansUb_, invUb_;
    LocalTensor<int32_t> receiptUb_;

    __fbuf__ uint64_t* fbuf_ = nullptr;
    uint64_t fpcSlot0_ = 0ULL;
};

extern "C" __global__ __aicore__ void w4a8_qsa_kv_norm_rope_append_local_lm(
    GM_ADDR x, GM_ADDR weightK, GM_ADDR biasK, GM_ADDR x1Scale, GM_ADDR x2ScaleK, GM_ADDR weightV, GM_ADDR biasV,
    GM_ADDR x2ScaleV, GM_ADDR rotary, GM_ADDR keyGain, GM_ADDR draftValue, GM_ADDR draftKeyCodes,
    GM_ADDR draftKeyScales, GM_ADDR extent, GM_ADDR lastLiveRow, GM_ADDR freshKey, GM_ADDR freshValue, GM_ADDR kvSync,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    InitSocState();
    static_cast<void>(workspace);
    REGISTER_TILING_DEFAULT(W4a8QsaKvNormRopeAppendTiling);
    GET_TILING_DATA(plan, tiling);

    if (GetBlockIdx() != 0U) {
        return;
    }
    if (plan.capacity < kMinCapacity || plan.capacity > kMaxCapacity || (plan.capacity % kCapacityAlign) != 0U) {
        return;
    }
    if (x == nullptr || weightK == nullptr || biasK == nullptr || x1Scale == nullptr || x2ScaleK == nullptr ||
        weightV == nullptr || biasV == nullptr || x2ScaleV == nullptr || rotary == nullptr || keyGain == nullptr ||
        draftValue == nullptr || draftKeyCodes == nullptr || draftKeyScales == nullptr || extent == nullptr ||
        lastLiveRow == nullptr || freshKey == nullptr || freshValue == nullptr || kvSync == nullptr) {
        return;
    }

    int32_t rawPrefix = 0;
    int32_t rawRequested = 0;
    int32_t lastIdx = -1;
    {
        LocalMemAllocator<Hardware::UB> scalarUb;
        auto extUb = scalarUb.Alloc<int32_t>(8U);
        auto liveUb = scalarUb.Alloc<int32_t>(8U);
        GlobalTensor<int32_t> extGm, liveGm;
        extGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(extent), 2U);
        liveGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
        const DataCopyPadExtParams<int32_t> pad{false, 0U, 0U, 0};
        DataCopyPad(extUb, extGm, DataCopyExtParams{1U, 2U * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U}, pad);
        DataCopyPad(liveUb, liveGm, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U}, pad);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        rawPrefix = extUb.GetValue(0);
        rawRequested = extUb.GetValue(1);
        lastIdx = liveUb.GetValue(0);
    }

    const uint32_t capacity = plan.capacity;
    const bool valid = (rawPrefix >= 0) && (rawRequested >= 0) && (static_cast<uint32_t>(rawPrefix) <= capacity) &&
                       (static_cast<uint32_t>(rawRequested) <= plan.m) &&
                       (static_cast<uint32_t>(rawRequested) <= capacity - static_cast<uint32_t>(rawPrefix));
    const uint32_t begin = valid ? static_cast<uint32_t>(rawPrefix) : 0U;
    uint32_t liveRows = valid ? static_cast<uint32_t>(rawRequested) : 0U;
    if (valid) {
        if (lastIdx < 0) {
            liveRows = 0U;
        } else {
            const uint32_t cap = (static_cast<uint32_t>(lastIdx) < plan.m) ? (static_cast<uint32_t>(lastIdx) + 1U) :
                                                                             plan.m;
            if (liveRows > cap) {
                liveRows = cap;
            }
        }
    }

    W4a8QsaKvNormRopeAppendKernel kernel;
    kernel.Init(x, weightK, biasK, x1Scale, x2ScaleK, weightV, biasV, x2ScaleV, rotary, keyGain, draftValue,
                draftKeyCodes, draftKeyScales, freshKey, freshValue, kvSync, plan.m, capacity, begin, liveRows, valid,
                plan.eps);
    kernel.Process();
}
