// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include <cstdint>

#define MOE_ROUTED_W3W4G64_INLINE __aicore__ inline
#include "moe_routed_swiglu_down_w3w4g64_local_lm_tiling.h"
#undef MOE_ROUTED_W3W4G64_INLINE

namespace {

using namespace AscendC;
using namespace moe_routed_w3w4g64_local_lm;

constexpr float kVdeqPreScale = 0.25f;
constexpr float kVdeqPostScale = 4.0f;

constexpr Reg::CastTrait kRound{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                RoundMode::CAST_RINT};
constexpr Reg::CastTrait kDotExpand{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                    RoundMode::CAST_NONE};
constexpr Reg::CastTrait kF16ToS8Even{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                      RoundMode::CAST_RINT};
constexpr Reg::CastTrait kF16ToS8Odd{Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                     RoundMode::CAST_RINT};

// ========================== Shared SIMD Vector Helpers ==========================

__simd_callee__ inline void Pack256HalfToS8AndStore(__ubuf__ int8_t* dst, Reg::RegTensor<half>& x0,
                                                    Reg::RegTensor<half>& x1, Reg::MaskReg& bm)
{
    Reg::RegTensor<half> ev, od;
    Reg::DeInterleave(ev, od, x0, x1);
    Reg::RegTensor<int8_t> c0, c1;
    Reg::Cast<int8_t, half, kF16ToS8Even>(c0, ev, bm);
    Reg::Cast<int8_t, half, kF16ToS8Odd>(c1, od, bm);
    auto& u0 = reinterpret_cast<Reg::RegTensor<uint8_t>&>(c0);
    auto& u1 = reinterpret_cast<Reg::RegTensor<uint8_t>&>(c1);
    Reg::Or(u0, u0, u1, bm);
    Reg::StoreAlign<int8_t>(dst, c0, bm);
}

__simd_callee__ inline void RoundVdeqBits(Reg::RegTensor<uint32_t>& bits, Reg::RegTensor<uint32_t>& one,
                                          Reg::RegTensor<uint32_t>& fracMask, Reg::MaskReg& um)
{
    Reg::RegTensor<uint32_t> lsb;
    Reg::ShiftRights(lsb, bits, static_cast<int16_t>(13), um);
    Reg::And(lsb, lsb, one, um);
    Reg::Adds(bits, bits, static_cast<uint32_t>(0x0fffU), um);
    Reg::Add(bits, bits, lsb, um);
    Reg::And(bits, bits, fracMask, um);
}

__simd_vf__ inline void EncodeVdeqFbufFromHalfVF(__ubuf__ uint32_t* dstU32, __ubuf__ half* srcH16, unsigned count)
{
    auto fm = Reg::CreateMask<float>();
    auto um = Reg::CreateMask<uint32_t>();
    Reg::RegTensor<uint32_t> flags, one, fracMask;
    Reg::Duplicate(flags, static_cast<uint32_t>(1U) << 14U, um);
    Reg::Duplicate(one, static_cast<uint32_t>(1U), um);
    Reg::Duplicate(fracMask, static_cast<uint32_t>(0xffffe000U), um);
#pragma unroll 1
    for (unsigned i = 0U; i < count; i += 128U) {
        Reg::RegTensor<half> h0, h1;
        Reg::RegTensor<float> s0, s1;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, srcH16 + i);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, srcH16 + i + 64U);
        Reg::Cast<float, half, kDotExpand>(s0, h0, fm);
        Reg::Cast<float, half, kDotExpand>(s1, h1, fm);
        Reg::Muls(s0, s0, kVdeqPreScale, fm);
        Reg::Muls(s1, s1, kVdeqPreScale, fm);
        auto& b0 = reinterpret_cast<Reg::RegTensor<uint32_t>&>(s0);
        auto& b1 = reinterpret_cast<Reg::RegTensor<uint32_t>&>(s1);
        RoundVdeqBits(b0, one, fracMask, um);
        RoundVdeqBits(b1, one, fracMask, um);
        Reg::RegTensor<uint32_t> lo, hi;
        Reg::Interleave(lo, hi, b0, flags);
        Reg::StoreAlign<uint32_t>(dstU32 + 2U * i, lo, um);
        Reg::StoreAlign<uint32_t>(dstU32 + 2U * i + 64U, hi, um);
        Reg::Interleave(lo, hi, b1, flags);
        Reg::StoreAlign<uint32_t>(dstU32 + 2U * i + 128U, lo, um);
        Reg::StoreAlign<uint32_t>(dstU32 + 2U * i + 192U, hi, um);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void WidenHalfToFloatVF(__ubuf__ float* dstF32, __ubuf__ half* srcH16, uint32_t count)
{
    auto fm = Reg::CreateMask<float>();
    const uint32_t rounded = (count + 63U) & ~63U;
#pragma unroll 1
    for (uint32_t i = 0U; i < rounded; i += 64U) {
        Reg::RegTensor<half> h;
        Reg::RegTensor<float> f;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h, srcH16 + i);
        Reg::Cast<float, half, kDotExpand>(f, h, fm);
        Reg::StoreAlign<float>(dstF32 + i, f, fm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ValidateRoutePageVF(__ubuf__ uint32_t* ids, __ubuf__ uint32_t* probs,
                                            __ubuf__ uint32_t* outFlag, uint32_t count)
{
    auto um = Reg::CreateMask<uint32_t>();
    auto first = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL1>();
    Reg::RegTensor<uint32_t> maxId, maxExp, expMask, id0, id1, p0, p1;
    Reg::Duplicate(maxId, 0U, um);
    Reg::Duplicate(maxExp, 0U, um);
    Reg::Duplicate(expMask, 0x7f800000U, um);
    const uint32_t vecEnd = count & ~127U;
#pragma unroll 1
    for (uint32_t i = 0U; i < vecEnd; i += 128U) {
        Reg::DataCopy(id0, ids + i);
        Reg::DataCopy(id1, ids + i + 64U);
        Reg::Max(id0, id0, id1, um);
        Reg::Max(maxId, maxId, id0, um);
        Reg::DataCopy(p0, probs + i);
        Reg::DataCopy(p1, probs + i + 64U);
        Reg::And(p0, p0, expMask, um);
        Reg::And(p1, p1, expMask, um);
        Reg::Max(p0, p0, p1, um);
        Reg::Max(maxExp, maxExp, p0, um);
    }
    if (vecEnd < count) {
        Reg::DataCopy(id0, ids + vecEnd);
        Reg::Max(maxId, maxId, id0, um);
        Reg::DataCopy(p0, probs + vecEnd);
        Reg::And(p0, p0, expMask, um);
        Reg::Max(maxExp, maxExp, p0, um);
    }
    Reg::RegTensor<uint32_t> rId, rExp;
    Reg::ReduceMax(rId, maxId, um);
    Reg::ReduceMax(rExp, maxExp, um);
    Reg::StoreAlign<uint32_t>(outFlag, rId, first);
    Reg::StoreAlign<uint32_t>(outFlag + 8U, rExp, first);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void WidenAndValidateRoutePageVF(__ubuf__ uint32_t* ids, __ubuf__ half* probsHalf,
                                                    __ubuf__ float* probsOut, __ubuf__ uint32_t* outFlag,
                                                    uint32_t count)
{
    auto um = Reg::CreateMask<uint32_t>();
    auto fm = Reg::CreateMask<float>();
    auto first = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL1>();
    Reg::RegTensor<uint32_t> maxId, maxExp, expMask, id0, id1, p0, p1;
    Reg::Duplicate(maxId, 0U, um);
    Reg::Duplicate(maxExp, 0U, um);
    Reg::Duplicate(expMask, 0x7f800000U, um);
    const uint32_t vecEnd = count & ~127U;
#pragma unroll 1
    for (uint32_t i = 0U; i < vecEnd; i += 128U) {
        Reg::DataCopy(id0, ids + i);
        Reg::DataCopy(id1, ids + i + 64U);
        Reg::Max(id0, id0, id1, um);
        Reg::Max(maxId, maxId, id0, um);
        Reg::RegTensor<half> h0, h1;
        Reg::RegTensor<float> f0, f1;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, probsHalf + i);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, probsHalf + i + 64U);
        Reg::Cast<float, half, kDotExpand>(f0, h0, fm);
        Reg::Cast<float, half, kDotExpand>(f1, h1, fm);
        Reg::StoreAlign<float>(probsOut + i, f0, fm);
        Reg::StoreAlign<float>(probsOut + i + 64U, f1, fm);
        auto& b0 = reinterpret_cast<Reg::RegTensor<uint32_t>&>(f0);
        auto& b1 = reinterpret_cast<Reg::RegTensor<uint32_t>&>(f1);
        Reg::And(p0, b0, expMask, um);
        Reg::And(p1, b1, expMask, um);
        Reg::Max(p0, p0, p1, um);
        Reg::Max(maxExp, maxExp, p0, um);
    }
    if (vecEnd < count) {
        Reg::DataCopy(id0, ids + vecEnd);
        Reg::Max(maxId, maxId, id0, um);
        Reg::RegTensor<half> h0;
        Reg::RegTensor<float> f0;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, probsHalf + vecEnd);
        Reg::Cast<float, half, kDotExpand>(f0, h0, fm);
        Reg::StoreAlign<float>(probsOut + vecEnd, f0, fm);
        auto& b0 = reinterpret_cast<Reg::RegTensor<uint32_t>&>(f0);
        Reg::And(p0, b0, expMask, um);
        Reg::Max(maxExp, maxExp, p0, um);
    }
    Reg::RegTensor<uint32_t> rId, rExp;
    Reg::ReduceMax(rId, maxId, um);
    Reg::ReduceMax(rExp, maxExp, um);
    Reg::StoreAlign<uint32_t>(outFlag, rId, first);
    Reg::StoreAlign<uint32_t>(outFlag + 8U, rExp, first);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void PermuteCompleteRoute(__ubuf__ uint32_t* ids, __ubuf__ uint32_t* probs,
                                             __ubuf__ uint32_t* scores, __ubuf__ uint32_t* check, unsigned rows)
{
    constexpr uint32_t ranks = 8U;
    auto mask = Reg::CreateMask<uint32_t>();
    auto first = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL1>();
    Reg::RegTensor<int32_t> index;
    Reg::Arange(index, static_cast<int32_t>(0));
    Reg::Muls(index, index, static_cast<int32_t>(ranks), mask);
    auto& offsets = reinterpret_cast<Reg::RegTensor<uint32_t>&>(index);
    Reg::RegTensor<uint32_t> worst, expMask;
    Reg::Duplicate(worst, 0U, mask);
    Reg::Duplicate(expMask, 0x7f800000U, mask);
    for (uint16_t b = 0U; b < rows / 64U; ++b) {
        const uint32_t base = static_cast<uint32_t>(b) * 64U;
        for (uint16_t e = 0U; e < ranks; ++e) {
            Reg::RegTensor<uint32_t> col, expBits;
            Reg::Duplicate(col, static_cast<uint32_t>(0xffffffffU), mask);
#pragma unroll 8
            for (uint16_t k = 0U; k < ranks; ++k) {
                Reg::RegTensor<uint32_t> id, prob;
                Reg::Gather(id, ids + base * ranks + k, offsets, mask);
                Reg::Gather(prob, probs + base * ranks + k, offsets, mask);
                Reg::MaskReg hit;
                Reg::Compares<uint32_t, CMPMODE::EQ>(hit, id, static_cast<uint32_t>(e), mask);
                Reg::Select(col, prob, col, hit);
            }
            Reg::StoreAlign<uint32_t>(scores + static_cast<uint32_t>(e) * rows + base, col, mask);
            Reg::And(expBits, col, expMask, mask);
            Reg::Max(worst, worst, expBits, mask);
        }
    }
    Reg::RegTensor<uint32_t> maximum;
    Reg::ReduceMax(maximum, worst, mask);
    Reg::StoreAlign<uint32_t>(check, maximum, first);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void FastQuantizeHalfToS8Contig2048(__ubuf__ half* inHalf, __ubuf__ int8_t* codeOut,
                                                       __ubuf__ float* rowScalesOut, unsigned rows)
{
    auto hm = Reg::CreateMask<half>();
    auto bm = Reg::CreateMask<int8_t>();
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    auto eight = Reg::CreateMask<float, Reg::MaskPattern::VL8>();
    auto all = Reg::CreateMask<float>();
    auto* maxima = rowScalesOut + 2048U;
    auto* inverse = reinterpret_cast<__ubuf__ half*>(maxima + 64U);
    auto* out = maxima;
    Reg::UnalignReg store;
#pragma unroll 1
    for (unsigned r = 0U; r < rows; ++r) {
        auto* srcRow = inHalf + r * kHidden;
        Reg::RegTensor<half> accMax, x0, x1, a0, a1;
        Reg::Duplicate(accMax, static_cast<half>(0.f), hm);
#pragma unroll 1
        for (unsigned c = 0U; c < kHidden; c += 256U) {
            Reg::DataCopy(x0, srcRow + c);
            Reg::DataCopy(x1, srcRow + c + 128U);
            Reg::Abs(a0, x0, hm);
            Reg::Abs(a1, x1, hm);
            Reg::Max(a0, a0, a1, hm);
            Reg::Max(accMax, accMax, a0, hm);
        }
        Reg::RegTensor<half> maxH;
        Reg::ReduceMax(maxH, accMax, hm);
        Reg::RegTensor<float> maximum;
        Reg::Cast<float, half, kDotExpand>(maximum, maxH, first);
        Reg::DataCopyUnAlign(out, maximum, store, 1);
    }
    Reg::DataCopyUnAlignPost(out, store, 0);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    {
        Reg::RegTensor<float> maximum, scale, invScale, one, c127;
        Reg::MaskReg pos;
        Reg::Duplicate(one, 1.f, all);
        Reg::Duplicate(c127, 127.f, eight);
        Reg::DataCopy(maximum, maxima);
        auto& maxBits = reinterpret_cast<Reg::RegTensor<uint32_t>&>(maximum);
        Reg::Compares<uint32_t, CMPMODE::GT>(pos, maxBits, 0U, eight);
        Reg::Div(scale, maximum, c127, eight);
        Reg::Select<float>(scale, scale, one, pos);
        Reg::Div(invScale, one, scale, eight);
        Reg::RegTensor<half> invH;
        Reg::Cast<half, float, kRound>(invH, invScale, eight);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(inverse, invH, eight);
        static_assert(kRowScaleStrideF32 == 8U);
        Reg::RegTensor<float> pairs, quads, padded, hi;
        Reg::Interleave(pairs, hi, scale, one);
        Reg::Interleave(quads, hi, pairs, one);
        Reg::Interleave(padded, hi, quads, one);
        Reg::StoreAlign<float>(rowScalesOut, padded, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
#pragma unroll 1
    for (unsigned r = 0U; r < rows; ++r) {
        auto* srcRow = inHalf + r * kHidden;
        auto* dstRow = codeOut + r * kHidden;
        Reg::RegTensor<half> bInvH, x0, x1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(bInvH, inverse + r);
#pragma unroll 1
        for (unsigned c = 0U; c < kHidden; c += 256U) {
            Reg::DataCopy(x0, srcRow + c);
            Reg::DataCopy(x1, srcRow + c + 128U);
            Reg::Mul(x0, x0, bInvH, hm);
            Reg::Mul(x1, x1, bInvH, hm);
            Pack256HalfToS8AndStore(dstRow + c, x0, x1, bm);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ExtractAlphaScaled16(__ubuf__ float* scaleRows, __ubuf__ float* alphaOut, unsigned count)
{
    auto rows16 = Reg::CreateMask<float, Reg::MaskPattern::VL16>();
    Reg::RegTensor<uint32_t> rowOffsets;
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(rowOffsets), static_cast<int32_t>(0));
    Reg::Muls(rowOffsets, rowOffsets, static_cast<uint32_t>(kRowScaleStrideF32), rows16);
#pragma unroll 1
    for (unsigned base = 0U; base < count; base += 16U) {
        Reg::RegTensor<float> s;
        Reg::Gather(s, scaleRows + base * kRowScaleStrideF32, rowOffsets, rows16);
        Reg::Muls(s, s, kVdeqPostScale, rows16);
        Reg::StoreAlign<float>(alphaOut + base, s, rows16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <bool Finish>
__simd_vf__ inline void FusedUpExitSwigluQuantS8(__ubuf__ half* sumHalf, __ubuf__ half* gateHalf,
                                                 __ubuf__ half* rowScaleHalf, __ubuf__ half* previous,
                                                 __ubuf__ float* rowScalesOut, unsigned rows, __ubuf__ half* codes,
                                                 __ubuf__ half* scratch)
{
    auto hm = Reg::CreateMask<half>();
    auto bm = Reg::CreateMask<int8_t>();
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    auto fm = Reg::CreateMask<float, Reg::MaskPattern::VL32>();
    auto* maxima = reinterpret_cast<__ubuf__ float*>(scratch + 11264U);
    auto* inverse = reinterpret_cast<__ubuf__ half*>(maxima + 64U);
    auto* out = maxima;
    Reg::UnalignReg store;
#pragma unroll 1
    for (unsigned r = 0U; r < rows; ++r) {
        auto* sPtr = sumHalf + r * 256U;
        auto* gPtr = gateHalf + r * 256U;
        Reg::RegTensor<half> ah, u0, u1, t0, t1, g0, g1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(ah, rowScaleHalf + r);
        Reg::DataCopy(u0, sPtr);
        Reg::DataCopy(u1, sPtr + 128U);
        Reg::Mul(u0, u0, ah, hm);
        Reg::Mul(u1, u1, ah, hm);
        Reg::DataCopy(g0, gPtr);
        Reg::DataCopy(g1, gPtr + 128U);
        Reg::Maxs(t0, g0, static_cast<half>(-10.f), hm);
        Reg::Maxs(t1, g1, static_cast<half>(-10.f), hm);
        Reg::Muls(t0, t0, static_cast<half>(-1.f), hm);
        Reg::Muls(t1, t1, static_cast<half>(-1.f), hm);
        Reg::Exp(t0, t0, hm);
        Reg::Exp(t1, t1, hm);
        Reg::Adds(t0, t0, static_cast<half>(1.f), hm);
        Reg::Adds(t1, t1, static_cast<half>(1.f), hm);
        Reg::Div(t0, g0, t0, hm);
        Reg::Div(t1, g1, t1, hm);
        Reg::Mul(u0, t0, u0, hm);
        Reg::Mul(u1, t1, u1, hm);
        auto* retired = Finish ? sPtr : (codes + r * 256U);
        Reg::StoreAlign<half>(retired, u0, hm);
        Reg::StoreAlign<half>(retired + 128U, u1, hm);
        if constexpr (!Finish) {
            continue;
        }
        Reg::RegTensor<half> v0, v1;
        Reg::DataCopy(v0, previous + r * 256U);
        Reg::DataCopy(v1, previous + r * 256U + 128U);
        Reg::Abs(g0, v0, hm);
        Reg::Abs(g1, v1, hm);
        Reg::Max(g0, g0, g1, hm);
        Reg::Abs(t0, u0, hm);
        Reg::Abs(t1, u1, hm);
        Reg::Max(t0, t0, t1, hm);
        Reg::Max(t0, t0, g0, hm);
        Reg::RegTensor<half> maxH;
        Reg::ReduceMax(maxH, t0, hm);
        Reg::RegTensor<float> maximum;
        Reg::Cast<float, half, kDotExpand>(maximum, maxH, first);
        Reg::DataCopyUnAlign(out, maximum, store, 1);
    }
    if constexpr (Finish) {
        Reg::DataCopyUnAlignPost(out, store, 0);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    if constexpr (!Finish) {
        return;
    }
    {
        Reg::RegTensor<float> maximum, scale, invScale, one, c127, zero;
        Reg::RegTensor<int32_t> lanes;
        Reg::MaskReg pos, live;
        Reg::Arange(lanes, static_cast<int32_t>(0));
        Reg::Compares<int32_t, CMPMODE::LT>(live, lanes, static_cast<int32_t>(rows), fm);
        Reg::Duplicate(one, 1.f, fm);
        Reg::Duplicate(c127, 127.f, fm);
        Reg::Duplicate(zero, 0.f, fm);
        Reg::DataCopy(maximum, maxima);
        auto& maxBits = reinterpret_cast<Reg::RegTensor<uint32_t>&>(maximum);
        Reg::Compares<uint32_t, CMPMODE::GT>(pos, maxBits, 0U, live);
        Reg::Div(scale, maximum, c127, live);
        Reg::Select<float>(scale, scale, one, pos);
        Reg::Div(invScale, one, scale, live);
        Reg::Select<float>(scale, scale, zero, live);
        Reg::StoreAlign<float>(rowScalesOut, scale, fm);
        Reg::RegTensor<half> invH;
        Reg::Cast<half, float, kRound>(invH, invScale, live);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(inverse, invH, fm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
#pragma unroll 1
    for (unsigned r = 0U; r < rows; ++r) {
        auto* gPtr = codes + r * 256U;
        Reg::RegTensor<half> ah, u0, u1, v0, v1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(ah, inverse + r);
        Reg::DataCopy(v0, previous + r * 256U);
        Reg::DataCopy(v1, previous + r * 256U + 128U);
        Reg::DataCopy(u0, sumHalf + r * 256U);
        Reg::DataCopy(u1, sumHalf + r * 256U + 128U);
        Reg::Mul(u0, u0, ah, hm);
        Reg::Mul(u1, u1, ah, hm);
        Reg::Mul(v0, v0, ah, hm);
        Reg::Mul(v1, v1, ah, hm);
        auto* packed = reinterpret_cast<__ubuf__ int8_t*>(gPtr);
        Pack256HalfToS8AndStore(packed, v0, v1, bm);
        Pack256HalfToS8AndStore(packed + 256U, u0, u1, bm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ScaleDownAlphaToHalf(__ubuf__ float* scale, __ubuf__ float* prob64, __ubuf__ half* alphaHalfOut)
{
    auto fm = Reg::CreateMask<float>();
    Reg::RegTensor<float> p, a;
    Reg::DataCopy(p, prob64);
    Reg::DataCopy(a, scale);
    Reg::Mul(a, a, p, fm);
    Reg::Muls(a, a, kVdeqPostScale, fm);
    Reg::RegTensor<half> h;
    Reg::Cast<half, float, kRound>(h, a, fm);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(alphaHalfOut, h, fm);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ScaleExitFP16N256(__ubuf__ half* sumHalf, __ubuf__ half* rowScaleHalf, __ubuf__ half* dst,
                                          unsigned live)
{
    auto hm = Reg::CreateMask<half>();
#pragma unroll 1
    for (unsigned row = 0U; row < live; ++row) {
        Reg::RegTensor<half> ah, s0, s1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(ah, rowScaleHalf + row);
        auto* sPtr = sumHalf + row * 256U;
        Reg::DataCopy(s0, sPtr);
        Reg::DataCopy(s1, sPtr + 128U);
        Reg::Mul(s0, s0, ah, hm);
        Reg::Mul(s1, s1, ah, hm);
        Reg::StoreAlign<half>(dst + row * 256U, s0, hm);
        Reg::StoreAlign<half>(dst + row * 256U + 128U, s1, hm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <bool First, bool HasShared>
__simd_callee__ inline void MergeProjectedRow(__ubuf__ half* dst, __ubuf__ half* proj, __ubuf__ half* sharedGate,
                                              unsigned panelStride, Reg::MaskReg& hm)
{
    Reg::RegTensor<half> gate;
    if constexpr (First && HasShared) {
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(gate, sharedGate);
    }
#pragma unroll 4
    for (unsigned p = 0U; p < 4U; ++p) {
        auto* src = proj + p * panelStride;
        auto* out = dst + p * 256U;
        Reg::RegTensor<half> x0, x1;
        Reg::DataCopy(x0, src);
        Reg::DataCopy(x1, src + 128U);
        if constexpr (!First || HasShared) {
            Reg::RegTensor<half> a0, a1;
            Reg::DataCopy(a0, out);
            Reg::DataCopy(a1, out + 128U);
            if constexpr (First) {
                Reg::Mul(a0, a0, gate, hm);
                Reg::Mul(a1, a1, gate, hm);
            }
            Reg::Add(x0, a0, x0, hm);
            Reg::Add(x1, a1, x1, hm);
        }
        Reg::StoreAlign<half>(out, x0, hm);
        Reg::StoreAlign<half>(out + 128U, x1, hm);
    }
}

template <bool HasShared>
__simd_vf__ inline void MergeOrPack4PanelsN1024(__ubuf__ half* acc, __ubuf__ half* proj, __ubuf__ half* sharedGate,
                                                unsigned rows, unsigned panelStride, unsigned firstHitMask)
{
    auto hm = Reg::CreateMask<half>();
#pragma unroll 1
    for (unsigned r = 0U; r < rows; ++r) {
        auto* dst = acc + r * 1024U;
        auto* src = proj + r * 256U;
        if (((firstHitMask >> r) & 1U) != 0U) {
            MergeProjectedRow<true, HasShared>(dst, src, sharedGate + r, panelStride, hm);
        } else {
            MergeProjectedRow<false, HasShared>(dst, src, sharedGate, panelStride, hm);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Expand one or four adjacent N256 G64 panels per vector call.
template <uint32_t Tiles>
__simd_vf__ inline void UnpackPanelW3VF(__ubuf__ uint16_t* dstQ0, __ubuf__ uint16_t* lo02Ptr, __ubuf__ uint16_t* hiPtr)
{
    auto* lo13Ptr = lo02Ptr + 1024U * Tiles;
    auto* dstQ1 = dstQ0 + 1024U * Tiles;
    auto* dstQ2 = dstQ0 + 2048U * Tiles;
    auto* dstQ3 = dstQ0 + 3072U * Tiles;
    constexpr uint16_t kPairs = static_cast<uint16_t>(kFracsPerTile * Tiles / 2U);
    auto all = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<uint16_t> m3333, m1111, m2222, m4444, mul12, mul6, mul3;
    Reg::RegTensor<int16_t> s1, s2;
    Reg::Duplicate(m3333, static_cast<uint16_t>(0x3333U), all);
    Reg::Duplicate(m1111, static_cast<uint16_t>(0x1111U), all);
    Reg::Duplicate(m2222, static_cast<uint16_t>(0x2222U), all);
    Reg::Duplicate(m4444, static_cast<uint16_t>(0x4444U), all);
    Reg::Duplicate(mul12, static_cast<uint16_t>(12U), all);
    Reg::Duplicate(mul6, static_cast<uint16_t>(6U), all);
    Reg::Duplicate(mul3, static_cast<uint16_t>(3U), all);
    Reg::Duplicate(s1, static_cast<int16_t>(1), all);
    Reg::Duplicate(s2, static_cast<int16_t>(2), all);
    for (uint16_t p = 0U; p < kPairs; ++p) {
        const uint32_t off = static_cast<uint32_t>(p) * 128U;
        Reg::RegTensor<uint16_t> p02, p13, p02s, p13s, h0, h3, b0, b1, b2, b3, q0, q1, q2, q3;
        Reg::DataCopy(p02, lo02Ptr + off);
        Reg::DataCopy(p13, lo13Ptr + off);
        Reg::DataCopy(h0, hiPtr + off);

        Reg::ShiftRight(p02s, p02, s2, all);
        Reg::ShiftRight(p13s, p13, s2, all);
        Reg::ShiftRight(h3, h0, s1, all);

        Reg::And(q0, p02, m3333, all);
        Reg::And(q1, p13, m3333, all);
        Reg::And(q2, p02s, m3333, all);
        Reg::And(q3, p13s, m3333, all);

        Reg::And(b0, h0, m1111, all);
        Reg::And(b1, h0, m2222, all);
        Reg::And(b2, h0, m4444, all);
        Reg::And(b3, h3, m4444, all);

        Reg::Mul(b0, b0, mul12, all);
        Reg::Mul(b1, b1, mul6, all);
        Reg::Mul(b2, b2, mul3, all);
        Reg::Mul(b3, b3, mul3, all);

        Reg::Or(q0, q0, b0, all);
        Reg::Or(q1, q1, b1, all);
        Reg::Or(q2, q2, b2, all);
        Reg::Or(q3, q3, b3, all);

        Reg::StoreAlign<uint16_t>(dstQ0 + off, q0, all);
        Reg::StoreAlign<uint16_t>(dstQ1 + off, q1, all);
        Reg::StoreAlign<uint16_t>(dstQ2 + off, q2, all);
        Reg::StoreAlign<uint16_t>(dstQ3 + off, q3, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// ---- TK=2 (S1a W3_G32) SIMD helpers ----

__simd_vf__ inline void FastQuantizeHalfToS8Batch2048(__ubuf__ half* inHalf, __ubuf__ int8_t* codeOut,
                                                      __ubuf__ half* alphaHalfOut, __ubuf__ float* scratchF32,
                                                      unsigned rows)
{
    auto hm = Reg::CreateMask<half>();
    auto bm = Reg::CreateMask<int8_t>();
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    auto eight = Reg::CreateMask<float, Reg::MaskPattern::VL8>();
    auto* maxima = scratchF32;
    auto* inverse = reinterpret_cast<__ubuf__ half*>(maxima + 64U);
    auto* out = maxima;
    Reg::UnalignReg store;
#pragma unroll 1
    for (unsigned r = 0U; r < rows; ++r) {
        auto* srcRow = inHalf + r * kHidden;
        Reg::RegTensor<half> accMax, x0, x1, a0, a1;
        Reg::Duplicate(accMax, static_cast<half>(0.f), hm);
#pragma unroll 1
        for (unsigned c = 0U; c < kHidden; c += 256U) {
            Reg::DataCopy(x0, srcRow + c);
            Reg::DataCopy(x1, srcRow + c + 128U);
            Reg::Abs(a0, x0, hm);
            Reg::Abs(a1, x1, hm);
            Reg::Max(a0, a0, a1, hm);
            Reg::Max(accMax, accMax, a0, hm);
        }
        Reg::RegTensor<half> maxH;
        Reg::ReduceMax(maxH, accMax, hm);
        Reg::RegTensor<float> maximum;
        Reg::Cast<float, half, kDotExpand>(maximum, maxH, first);
        Reg::DataCopyUnAlign(out, maximum, store, 1);
    }
    Reg::DataCopyUnAlignPost(out, store, 0);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    {
        Reg::RegTensor<float> maximum, scale, invScale, one, c127, scaledAlpha;
        Reg::MaskReg pos;
        Reg::Duplicate(one, 1.f, eight);
        Reg::Duplicate(c127, 127.f, eight);
        Reg::DataCopy(maximum, maxima);
        auto& maxBits = reinterpret_cast<Reg::RegTensor<uint32_t>&>(maximum);
        Reg::Compares<uint32_t, CMPMODE::GT>(pos, maxBits, 0U, eight);
        Reg::Div(scale, maximum, c127, eight);
        Reg::Select<float>(scale, scale, one, pos);
        Reg::Div(invScale, one, scale, eight);
        Reg::Muls(scaledAlpha, scale, kVdeqPostScale, eight);
        Reg::RegTensor<half> invH, alphaH;
        Reg::Cast<half, float, kRound>(invH, invScale, eight);
        Reg::Cast<half, float, kRound>(alphaH, scaledAlpha, eight);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(inverse, invH, eight);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(alphaHalfOut, alphaH, eight);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
#pragma unroll 1
    for (unsigned r = 0U; r < rows; ++r) {
        auto* srcRow = inHalf + r * kHidden;
        auto* dstRow = codeOut + r * kHidden;
        Reg::RegTensor<half> bInvH, x0, x1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(bInvH, inverse + r);
#pragma unroll 1
        for (unsigned c = 0U; c < kHidden; c += 256U) {
            Reg::DataCopy(x0, srcRow + c);
            Reg::DataCopy(x1, srcRow + c + 128U);
            Reg::Mul(x0, x0, bInvH, hm);
            Reg::Mul(x1, x1, bInvH, hm);
            Pack256HalfToS8AndStore(dstRow + c, x0, x1, bm);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void SwigluHalfN256VF(__ubuf__ half* outHalf, __ubuf__ half* upRawHalf,
                                         __ubuf__ half* gateScaledHalf, __ubuf__ half* rowScaleHalf, unsigned rows)
{
    auto hm = Reg::CreateMask<half>();
#pragma unroll 1
    for (unsigned r = 0U; r < rows; ++r) {
        auto* uPtr = upRawHalf + r * 256U;
        auto* gPtr = gateScaledHalf + r * 256U;
        auto* oPtr = outHalf + r * 256U;
        Reg::RegTensor<half> ah, u0, u1, g0, g1, t0, t1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(ah, rowScaleHalf + r);
        Reg::DataCopy(u0, uPtr);
        Reg::DataCopy(u1, uPtr + 128U);
        Reg::Mul(u0, u0, ah, hm);
        Reg::Mul(u1, u1, ah, hm);
        Reg::DataCopy(g0, gPtr);
        Reg::DataCopy(g1, gPtr + 128U);
        Reg::Maxs(t0, g0, static_cast<half>(-10.f), hm);
        Reg::Maxs(t1, g1, static_cast<half>(-10.f), hm);
        Reg::Muls(t0, t0, static_cast<half>(-1.f), hm);
        Reg::Muls(t1, t1, static_cast<half>(-1.f), hm);
        Reg::Exp(t0, t0, hm);
        Reg::Exp(t1, t1, hm);
        Reg::Adds(t0, t0, static_cast<half>(1.f), hm);
        Reg::Adds(t1, t1, static_cast<half>(1.f), hm);
        Reg::Div(t0, g0, t0, hm);
        Reg::Div(t1, g1, t1, hm);
        Reg::Mul(u0, t0, u0, hm);
        Reg::Mul(u1, t1, u1, hm);
        Reg::StoreAlign<half>(oPtr, u0, hm);
        Reg::StoreAlign<half>(oPtr + 128U, u1, hm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void QuantizeSwiglu512VF(__ubuf__ int8_t* codesOut, __ubuf__ half* downAlphaHalfOut,
                                            __ubuf__ half* leftHalf, __ubuf__ half* rightHalf, __ubuf__ float* probsF32,
                                            __ubuf__ float* scratchF32, unsigned rows)
{
    auto hm = Reg::CreateMask<half>();
    auto bm = Reg::CreateMask<int8_t>();
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    auto fm = Reg::CreateMask<float>();
    auto* maxima = scratchF32;
    auto* inverse = reinterpret_cast<__ubuf__ half*>(maxima + 64U);
    auto* out = maxima;
    Reg::UnalignReg store;
#pragma unroll 1
    for (unsigned r = 0U; r < rows; ++r) {
        Reg::RegTensor<half> l0, l1, r0, r1, a0, a1, b0, b1;
        Reg::DataCopy(l0, leftHalf + r * 256U);
        Reg::DataCopy(l1, leftHalf + r * 256U + 128U);
        Reg::DataCopy(r0, rightHalf + r * 256U);
        Reg::DataCopy(r1, rightHalf + r * 256U + 128U);
        Reg::Abs(a0, l0, hm);
        Reg::Abs(a1, l1, hm);
        Reg::Max(a0, a0, a1, hm);
        Reg::Abs(b0, r0, hm);
        Reg::Abs(b1, r1, hm);
        Reg::Max(b0, b0, b1, hm);
        Reg::Max(a0, a0, b0, hm);
        Reg::RegTensor<half> maxH;
        Reg::ReduceMax(maxH, a0, hm);
        Reg::RegTensor<float> maximum;
        Reg::Cast<float, half, kDotExpand>(maximum, maxH, first);
        Reg::DataCopyUnAlign(out, maximum, store, 1);
    }
    Reg::DataCopyUnAlignPost(out, store, 0);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    {
        Reg::RegTensor<float> maximum, scale, invScale, one, c127, prob, zero, alphaPost;
        Reg::RegTensor<int32_t> lanes;
        Reg::MaskReg pos, live;
        Reg::Arange(lanes, static_cast<int32_t>(0));
        Reg::Compares<int32_t, CMPMODE::LT>(live, lanes, static_cast<int32_t>(rows), fm);
        Reg::Duplicate(one, 1.f, fm);
        Reg::Duplicate(c127, 127.f, fm);
        Reg::Duplicate(zero, 0.f, fm);
        Reg::DataCopy(maximum, maxima);
        Reg::DataCopy(prob, probsF32);
        auto& maxBits = reinterpret_cast<Reg::RegTensor<uint32_t>&>(maximum);
        Reg::Compares<uint32_t, CMPMODE::GT>(pos, maxBits, 0U, live);
        Reg::Div(scale, maximum, c127, live);
        Reg::Select<float>(scale, scale, one, pos);
        Reg::Div(invScale, one, scale, live);
        Reg::Select<float>(scale, scale, zero, live);
        Reg::Mul(alphaPost, scale, prob, fm);
        Reg::Muls(alphaPost, alphaPost, kVdeqPostScale, fm);
        Reg::RegTensor<half> invH, alphaH;
        Reg::Cast<half, float, kRound>(invH, invScale, live);
        Reg::Cast<half, float, kRound>(alphaH, alphaPost, fm);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(inverse, invH, fm);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(downAlphaHalfOut, alphaH, fm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
#pragma unroll 1
    for (unsigned r = 0U; r < rows; ++r) {
        Reg::RegTensor<half> ah, l0, l1, r0, r1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(ah, inverse + r);
        Reg::DataCopy(l0, leftHalf + r * 256U);
        Reg::DataCopy(l1, leftHalf + r * 256U + 128U);
        Reg::DataCopy(r0, rightHalf + r * 256U);
        Reg::DataCopy(r1, rightHalf + r * 256U + 128U);
        Reg::Mul(l0, l0, ah, hm);
        Reg::Mul(l1, l1, ah, hm);
        Reg::Mul(r0, r0, ah, hm);
        Reg::Mul(r1, r1, ah, hm);
        auto* dst = codesOut + r * kInner;
        Pack256HalfToS8AndStore(dst, l0, l1, bm);
        Pack256HalfToS8AndStore(dst + 256U, r0, r1, bm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <bool HasShared>
__simd_vf__ inline void MergeHalfRow1024VF(__ubuf__ half* dstAcc, __ubuf__ half* projScaled,
                                           __ubuf__ half* sharedGateHalf, unsigned rows, uint64_t firstHitMask)
{
    auto hm = Reg::CreateMask<half>();
#pragma unroll 1
    for (unsigned r = 0U; r < rows; ++r) {
        auto* dst = dstAcc + r * 1024U;
        auto* src = projScaled + r * 1024U;
        const bool isFirst = (((firstHitMask >> r) & 1ULL) != 0ULL);
        if (isFirst) {
            if constexpr (HasShared) {
                Reg::RegTensor<half> sg;
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(sg, sharedGateHalf + r);
#pragma unroll 4
                for (unsigned p = 0U; p < 4U; ++p) {
                    Reg::RegTensor<half> a0, a1, p0, p1;
                    Reg::DataCopy(a0, dst + p * 256U);
                    Reg::DataCopy(a1, dst + p * 256U + 128U);
                    Reg::DataCopy(p0, src + p * 256U);
                    Reg::DataCopy(p1, src + p * 256U + 128U);
                    Reg::Mul(a0, a0, sg, hm);
                    Reg::Mul(a1, a1, sg, hm);
                    Reg::Add(p0, a0, p0, hm);
                    Reg::Add(p1, a1, p1, hm);
                    Reg::StoreAlign<half>(dst + p * 256U, p0, hm);
                    Reg::StoreAlign<half>(dst + p * 256U + 128U, p1, hm);
                }
            } else {
#pragma unroll 4
                for (unsigned p = 0U; p < 4U; ++p) {
                    Reg::RegTensor<half> p0, p1;
                    Reg::DataCopy(p0, src + p * 256U);
                    Reg::DataCopy(p1, src + p * 256U + 128U);
                    Reg::StoreAlign<half>(dst + p * 256U, p0, hm);
                    Reg::StoreAlign<half>(dst + p * 256U + 128U, p1, hm);
                }
            }
        } else {
#pragma unroll 4
            for (unsigned p = 0U; p < 4U; ++p) {
                Reg::RegTensor<half> a0, a1, p0, p1;
                Reg::DataCopy(a0, dst + p * 256U);
                Reg::DataCopy(a1, dst + p * 256U + 128U);
                Reg::DataCopy(p0, src + p * 256U);
                Reg::DataCopy(p1, src + p * 256U + 128U);
                Reg::Add(p0, a0, p0, hm);
                Reg::Add(p1, a1, p1, hm);
                Reg::StoreAlign<half>(dst + p * 256U, p0, hm);
                Reg::StoreAlign<half>(dst + p * 256U + 128U, p1, hm);
            }
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// ========================== Raw CCE Copy & Sync Helpers ==========================

__aicore__ inline void CopyL1ToUb(__ubuf__ void* dst, __cbuf__ void* src, uint16_t nBurst, uint16_t len32B,
                                  uint16_t srcGap32B, uint16_t dstGap32B)
{
    copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(dst), reinterpret_cast<__cbuf__ uint8_t*>(src), 0, nBurst,
                      len32B, srcGap32B, dstGap32B);
}

__aicore__ inline void CopyUbToL1(__cbuf__ void* dst, __ubuf__ void* src, uint16_t nBurst, uint16_t len32B,
                                  uint16_t srcGap32B, uint16_t dstGap32B)
{
    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ uint8_t*>(dst), reinterpret_cast<__ubuf__ uint8_t*>(src), 0, nBurst,
                      len32B, srcGap32B, dstGap32B);
}

__aicore__ inline void CopyGmToUb(__ubuf__ void* dst, __gm__ void* src, uint16_t nBurst, uint16_t len32B,
                                  uint16_t srcGap32B, uint16_t dstGap32B)
{
    copy_gm_to_ubuf_align(reinterpret_cast<__ubuf__ uint8_t*>(dst), reinterpret_cast<__gm__ uint8_t*>(src), 0, nBurst,
                          static_cast<uint32_t>(len32B) * 32U, 0, 0, static_cast<uint32_t>(srcGap32B) * 32U,
                          static_cast<uint32_t>(dstGap32B));
}

__aicore__ inline void CopyUbToGm(__gm__ void* dst, __ubuf__ void* src, uint16_t nBurst, uint16_t len32B,
                                  uint16_t srcGap32B, uint16_t dstGap32B)
{
    copy_ubuf_to_gm_align(reinterpret_cast<__gm__ uint8_t*>(dst), reinterpret_cast<__ubuf__ uint8_t*>(src), 0, nBurst,
                          static_cast<uint32_t>(len32B) * 32U, static_cast<uint32_t>(srcGap32B),
                          static_cast<uint32_t>(dstGap32B) * 32U);
}

template <uint32_t Tiles = 1U>
__aicore__ inline void CopyPanelFromL1Raw(__ubuf__ uint8_t* dstSrcUb, __cbuf__ uint8_t* srcLo2L1,
                                          __cbuf__ uint8_t* srcHi1L1)
{
    copy_cbuf_to_ubuf(dstSrcUb, srcLo2L1, 0, 16U * Tiles, 4U, 4U, 0U);
    copy_cbuf_to_ubuf(dstSrcUb + 2048U * Tiles, srcLo2L1 + 128U, 0, 16U * Tiles, 4U, 4U, 0U);
    copy_cbuf_to_ubuf(dstSrcUb + 4096U * Tiles, srcHi1L1, 0, 1U, 64U * Tiles, 0U, 0U);
}

template <uint32_t Tiles = 1U>
__aicore__ inline void UnpackPanelW3Raw(__ubuf__ uint8_t* dstS4Ub, __ubuf__ uint8_t* srcUb)
{
    VF_CALL<UnpackPanelW3VF<Tiles>>(reinterpret_cast<__ubuf__ uint16_t*>(dstS4Ub),
                                    reinterpret_cast<__ubuf__ uint16_t*>(srcUb),
                                    reinterpret_cast<__ubuf__ uint16_t*>(srcUb + 4096U * Tiles));
}

template <uint32_t Tiles = 1U>
__aicore__ inline void StorePanelToL1Raw(__cbuf__ uint8_t* dstS4L1, __ubuf__ uint8_t* srcS4Ub)
{
    copy_ubuf_to_cbuf(dstS4L1, srcS4Ub, 0, 16U * Tiles, 4U, 0U, 12U);
    copy_ubuf_to_cbuf(dstS4L1 + 128U, srcS4Ub + 2048U * Tiles, 0, 16U * Tiles, 4U, 0U, 12U);
    copy_ubuf_to_cbuf(dstS4L1 + 256U, srcS4Ub + 4096U * Tiles, 0, 16U * Tiles, 4U, 0U, 12U);
    copy_ubuf_to_cbuf(dstS4L1 + 384U, srcS4Ub + 6144U * Tiles, 0, 16U * Tiles, 4U, 0U, 12U);
}

// Kirin X90 AIC_ERROR 0x40000 workaround on m == 16 (zero overhead for mPhys >= 32)
__aicore__ inline void MadS8S4Safe(__cc__ int32_t* cPtr, __ca__ int8_t* aPtr, __cb__ void* bPtr, uint32_t mPhys)
{
    mad_s8s4(cPtr, aPtr, bPtr, 0ULL, static_cast<uint16_t>(mPhys), static_cast<uint16_t>(kGroupK),
             static_cast<uint16_t>(kTileN), static_cast<uint8_t>(0U), false, false, true);
    if (mPhys == kMinWaveRows) {
        PipeBarrier<PIPE_M>();
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncEv0()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
}

template <pipe_t Src, pipe_t Dst, uint32_t Slot>
__aicore__ inline void SetEv01C()
{
    if constexpr (Slot == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else {
        set_flag(Src, Dst, EVENT_ID1);
    }
}

template <pipe_t Src, pipe_t Dst, uint32_t Slot>
__aicore__ inline void WaitEv01C()
{
    if constexpr (Slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else {
        wait_flag(Src, Dst, EVENT_ID1);
    }
}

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
__aicore__ inline void SetEv23(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv23(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv45(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv45(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv67(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID6);
    } else {
        set_flag(Src, Dst, EVENT_ID7);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv67(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID6);
    } else {
        wait_flag(Src, Dst, EVENT_ID7);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv03(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (s == 2U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv03(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (s == 2U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv25(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else if (s == 1U) {
        set_flag(Src, Dst, EVENT_ID3);
    } else if (s == 2U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv25(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else if (s == 1U) {
        wait_flag(Src, Dst, EVENT_ID3);
    } else if (s == 2U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv36(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID3);
    } else if (s == 1U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else if (s == 2U) {
        set_flag(Src, Dst, EVENT_ID5);
    } else {
        set_flag(Src, Dst, EVENT_ID6);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv36(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID3);
    } else if (s == 1U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else if (s == 2U) {
        wait_flag(Src, Dst, EVENT_ID5);
    } else {
        wait_flag(Src, Dst, EVENT_ID6);
    }
}

// 3-bank Merge event dispatcher: 0->ID0, 1->ID1, 2->ID3 (preserves ID2 for downAlpha!)
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEvMerge3(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEvMerge3(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}

// 4-slot event dispatcher: 0->ID0, 1->ID1, 2->ID3, 3->ID4 (preserves ID2 for reloadA / downAlpha!)
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEvMerge4(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (s == 2U) {
        set_flag(Src, Dst, EVENT_ID3);
    } else {
        set_flag(Src, Dst, EVENT_ID4);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEvMerge4(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (s == 2U) {
        wait_flag(Src, Dst, EVENT_ID3);
    } else {
        wait_flag(Src, Dst, EVENT_ID4);
    }
}

// V->MTE3 3-bank merge dispatcher: 0->ID1, 1->ID2, 2->ID3 (preserves ID0 for panelsL1 save!)
__aicore__ inline void SyncVToMte3Merge3(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    } else if (s == 1U) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    }
}

template <TPosition Pos, Hardware Hw, class T>
static __aicore__ inline LocalTensor<T> StaticLocal(uint32_t byteOff, uint32_t byteSize)
{
    LocalMemAllocator<Hw> alloc;
    auto base = alloc.template Alloc<Pos, int8_t>(byteOff + byteSize);
    return base[byteOff].template ReinterpretCast<T>();
}

template <class T>
__aicore__ inline GlobalTensor<T> Tensor(GM_ADDR pointer, uint64_t count)
{
    GlobalTensor<T> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(pointer), count);
    return output;
}

// ========================== V3.3 Paired-Cohort G=64 Memory Map ==========================
// Kirin X90 (dav-l300): L1 = 1024 KiB, UB = 128 KiB, L0A = 64 KiB, L0B = 64 KiB, L0C = 128 KiB.
//
// V3.3 L1 Layout (exact 1,048,576 B = 1,024 KiB):
//   [  0..384 KiB) WorkL1:    Mode A Gate+Up: 2x128K GateA1[c0,c1] + 4x32K Partial[c0_0,c0_1,c1_0,c1_1]
//                             Mode A Down:    10x32K rolling N=1024 slots[0..9] + 2x32K Partial1[c0,c1]
//                             Mode B:         32K DownA1 + 128K GateA1 + 64K GateSave + 32K SwiGLU0 + 64K PartialC0
//                             W3 BeginPhase:  [256..384 KiB) = 128K full W3Hi1L1 (disjoint from active A1!)
//   [384..896 KiB) BL1:       512 KiB = 32 x 16 KiB resident weights (100% resident across all cohorts!)
//   [896..1024KiB) FbufL1:    128 KiB = 64 x 2 KiB VDEQ FBUF tables (100% resident across all cohorts!)

constexpr uint32_t kMaxTileElems = kWaveRows64 * kTileN;   // 16,384
constexpr uint32_t kMaxATileBytes = kWaveRows64 * kGroupK; // 4,096 B
constexpr uint32_t kS4TileBytes = kFracsPerTile * 512U;    // 8,192 B
constexpr uint32_t kLo2TileBytes = kFracsPerTile * 256U;   // 4,096 B
constexpr uint32_t kHi1TileBytes = kFracsPerTile * 128U;   // 2,048 B

constexpr uint32_t kGateA1SlotBytes = kGateGroups * kMaxATileBytes; // 131,072 B (128 KiB)
constexpr uint32_t kGateA1Bytes = 2U * kGateA1SlotBytes;            // 262,144 B (256 KiB)
constexpr uint32_t kGateSaveL1Bytes = kMaxTileElems * sizeof(half); // 32,768 B (32 KiB)
constexpr uint32_t kDownA1Bytes = kDownGroups * kMaxATileBytes;     // 32,768 B (32 KiB)
constexpr uint32_t kDownHalfCols = 1024U;
constexpr uint32_t kDownL1BankHalfs = kWaveRows64 * kDownHalfCols;     // 65,536 halfs (128 KiB)
constexpr uint32_t kDownL1BankBytes = kDownL1BankHalfs * sizeof(half); // 131,072 B
constexpr uint32_t kDownL1OffHalfs = kDownA1Bytes / sizeof(half);      // 16,384 halfs (32 KiB)
constexpr uint32_t kDownRollingSlots = 10U; // 10 x 32 KiB = 320 KiB rolling N=1024 paired Down ring

constexpr uint32_t kPartC0Bank0Halfs = kGateA1Bytes / sizeof(half);       // 131,072 halfs (256 KiB)
constexpr uint32_t kPartC0Bank1Halfs = kPartC0Bank0Halfs + kMaxTileElems; // 147,456 halfs (288 KiB)
constexpr uint32_t kPartC1Bank0Halfs = kPartC0Bank1Halfs + kMaxTileElems; // 163,840 halfs (320 KiB)
constexpr uint32_t kPartC1Bank1Halfs = kPartC1Bank0Halfs + kMaxTileElems; // 180,224 halfs (352 KiB)
constexpr uint32_t kW3Hi1L1OffBytes = kGateA1Bytes;                       // 262,144 B (256..384 KiB = 128 KiB)
constexpr uint32_t kWorkL1Bytes = kGateA1Bytes + 4U * kGateSaveL1Bytes;   // 393,216 B (384 KiB)

constexpr uint32_t kModeBGateA1OffBytes = kDownA1Bytes;                                      // 32 KiB
constexpr uint32_t kModeBGateSaveH0Halfs = (kDownA1Bytes + kGateA1SlotBytes) / sizeof(half); // 160 KiB
constexpr uint32_t kModeBGateSaveH1Halfs = kModeBGateSaveH0Halfs + kMaxTileElems;            // 192 KiB
constexpr uint32_t kSavedHiddenHalfs = kModeBGateSaveH1Halfs + kMaxTileElems;                // 224 KiB
constexpr uint32_t kModeAGateSaveHalfs = kPartC0Bank0Halfs;                                  // 256 KiB

constexpr uint32_t kResidentSlots = 32U;
constexpr uint32_t kB1Slots = kResidentSlots;                      // 32 slots = 512 KiB
constexpr uint32_t kB1Bytes = kB1Slots * kB1SlotBytes;             // 524,288 B
constexpr uint32_t kStageL1Bytes = 2U * kMaxTokens * sizeof(half); // 32,768 B (used by G32Engine TK=2)
constexpr uint32_t kFbufL1Bytes = 64U * kTileN * sizeof(uint64_t); // 131,072 B (128 KiB)
constexpr uint32_t kL1TotalBytes = kWorkL1Bytes + kB1Bytes + kFbufL1Bytes;

constexpr uint32_t kWorkL1Off = 0U;
constexpr uint32_t kBL1Off = kWorkL1Off + kWorkL1Bytes;
constexpr uint32_t kFbufL1Off = kBL1Off + kB1Bytes;

// V3.3 UB Layout (126,976 B = 124 KiB < 128 KiB)
constexpr uint32_t kSumBytes = kMaxTileElems * sizeof(half);     // 32,768 B
constexpr uint32_t kRawBankBytes = kMaxTileElems * sizeof(half); // 32,768 B
constexpr uint32_t kRawBytes = 2U * kRawBankBytes;               // 65,536 B
constexpr uint32_t kOvlUbBytes = 24576U;                         // 24 KiB
constexpr uint32_t kMetaUbBytes = 4096U;                         // 4 KiB
constexpr uint32_t kSumUbOff = 0U;
constexpr uint32_t kRawUbOff = kSumUbOff + kSumBytes;
constexpr uint32_t kOvlUbOff = kRawUbOff + kRawBytes;
constexpr uint32_t kMetaUbOff = kOvlUbOff + kOvlUbBytes;
constexpr uint32_t kUbTotalBytes = kMetaUbOff + kMetaUbBytes;

constexpr uint32_t kMetaAlphaOff = 0U;         //    0.. 512 (2 * 64 floats: downAlpha c0 & c1)
constexpr uint32_t kMetaProbPairOff = 512U;    //  512..1024 (2 * 64 floats: sortedProbs c0 & c1)
constexpr uint32_t kMetaSharedGateOff = 1024U; // 1024..1536 (4 * 64 half: 2 pair-banks x [c0, c1])
constexpr uint32_t kMetaAlphaHalfOff = 1536U;  // 1536..1792 (2 * 64 half: c0 & c1)
constexpr uint32_t kMetaDownAlphaOff = 1792U;  // 1792..2048 (64 floats)
constexpr uint32_t kMetaTokenOff = 2048U;      // 2048..3584 (768 uint16 routeTokens -> 99.999% 0-miss!)
constexpr uint32_t kDownStreamRows = 64U;
constexpr uint32_t kRoutePage = 768U;
constexpr uint32_t kMetaSgTmpOff = 3584U; // 3584..4096 (256 half fallback scratch)

// V3.3 L0 Layout: L0A = 64 KiB (ALL 16 paired Down groups!), L0B = 32 KiB (4-slot ring!), L0C = 128 KiB
constexpr uint32_t kA0Bytes = 2U * kDownGroups * kMaxATileBytes;    // 65,536 B <= 64 KiB
constexpr uint32_t kB0Bytes = 4U * kS4TileBytes;                    // 32,768 B <= 64 KiB
constexpr uint32_t kC0Bytes = 2U * kMaxTileElems * sizeof(int32_t); // 131,072 B <= 128 KiB

constexpr uint32_t kUnpSrcTileBytes = kLo2TileBytes + kHi1TileBytes;
static_assert(4U * kUnpSrcTileBytes <= kSumBytes && 4U * kUnpSrcTileBytes <= kOvlUbBytes &&
                  4U * kS4TileBytes <= kRawBankBytes,
              "Four-panel unpack requires two packed inputs and two expanded outputs");

static_assert(kDownA1Bytes == kGateSaveL1Bytes, "DownA1 slot must equal 32 KiB rolling panel slot");
static_assert(kDownRollingSlots * kGateSaveL1Bytes == kPartC1Bank0Halfs * sizeof(half),
              "10 rolling 32 KiB Down slots must end cleanly at Partial1C0");
static_assert(kRawUbOff + (2U + 3U) * 8192U * sizeof(half) <= kMetaUbOff,
              "Paired N=1024 8-row merge 2x proj + 3x acc (80 KiB) must fit inside RawUb + OvlUb (88 KiB)");
static_assert((kPartC1Bank1Halfs + kMaxTileElems) * sizeof(half) == kWorkL1Bytes,
              "4-bank partials must fill WorkL1 exactly");
static_assert(kDownA1Bytes + 2U * kDownL1BankBytes <= kPartC0Bank1Halfs * sizeof(half),
              "Single-cohort DownOut must not overlap Partial1");
static_assert((kSavedHiddenHalfs + kMaxTileElems) * sizeof(half) == kGateA1Bytes,
              "Mode B GateSave+SwiGLU0 must end at PartialC0[0]");
static_assert(kW3Hi1L1OffBytes + 131072U == kWorkL1Bytes, "W3Hi1L1 must occupy [256..384 KiB)");
static_assert(kL1TotalBytes == 1048576U, "V3.5 L1 layout must equal 1024 KiB exactly");
static_assert(kA0Bytes <= 65536U && kB0Bytes <= 65536U && kC0Bytes <= 131072U, "V3.5 L0 buffers exceed HW limits");
static_assert(kUbTotalBytes == 126976U && kUbTotalBytes < 131072U, "V3.5 UB exceeds 128 KiB");
static_assert(kMetaAlphaOff + 2U * kWaveRows64 * sizeof(float) <= kMetaProbPairOff);
static_assert(kMetaProbPairOff + 2U * kWaveRows64 * sizeof(float) <= kMetaSharedGateOff);
static_assert(kMetaSharedGateOff + 4U * kWaveRows64 * sizeof(half) <= kMetaAlphaHalfOff);
static_assert(kMetaAlphaHalfOff + 2U * kWaveRows64 * sizeof(half) <= kMetaDownAlphaOff);
static_assert(kMetaDownAlphaOff + kWaveRows64 * sizeof(float) <= kMetaTokenOff);
static_assert(kMetaTokenOff + kRoutePage * sizeof(uint16_t) <= kMetaSgTmpOff);
static_assert(kMetaSgTmpOff + 512U == kMetaUbBytes);
static_assert((kMaxTokens * kMaxTopK + kMaxExperts * kBucketAlign) * sizeof(half) <= kMaxPassRows * kInner * 2U,
              "Pre-gathered sortedAlpha must fit inside 256 KiB gateSaveW1 workspace");

__aicore__ inline uint32_t AlignUp16(uint32_t rows) { return (rows + 15U) & ~15U; }

// Match proven w4a8 / V3.1 physical wave heights (16 / 32 / 64, never 48)
__aicore__ inline uint32_t WaveMPhys(uint32_t rows) { return (rows <= 16U) ? 16U : ((rows <= 32U) ? 32U : 64U); }

struct RoutePlan8K {
    uint32_t bucketBase[kMaxExperts + 1U];
    uint32_t count[kMaxExperts];
    uint32_t unique;
    uint32_t peakMe;
};

struct Wave8KG64Engine {
    enum class WeightPhase : uint8_t {
        GateUpHalf0 = 0U,
        GateUpHalf1 = 1U,
        GateAll = 2U,
        UpAll = 3U,
        DownAll = 4U,
    };

    struct WeightLookAhead {
        GM_ADDR bank = nullptr;
        WeightPhase phase = WeightPhase::GateUpHalf0;
        bool isW3 = false;
    };

    template <class T>
    static __aicore__ inline LocalTensor<T> WorkL1()
    {
        return StaticLocal<TPosition::A1, Hardware::L1, T>(kWorkL1Off, kWorkL1Bytes);
    }
    static __aicore__ inline LocalTensor<uint8_t> W3Hi1L1()
    {
        return StaticLocal<TPosition::A1, Hardware::L1, uint8_t>(kW3Hi1L1OffBytes, 131072U);
    }
    template <class T>
    static __aicore__ inline LocalTensor<T> BL1()
    {
        return StaticLocal<TPosition::B1, Hardware::L1, T>(kBL1Off, kB1Bytes);
    }
    static __aicore__ inline LocalTensor<uint64_t> FbufL1()
    {
        return StaticLocal<TPosition::A1, Hardware::L1, uint64_t>(kFbufL1Off, kFbufL1Bytes);
    }
    static __aicore__ inline LocalTensor<int8_t> AL0()
    {
        return StaticLocal<TPosition::A2, Hardware::L0A, int8_t>(0U, kA0Bytes);
    }
    static __aicore__ inline LocalTensor<int8_t> BL0()
    {
        return StaticLocal<TPosition::B2, Hardware::L0B, int8_t>(0U, kB0Bytes);
    }
    static __aicore__ inline LocalTensor<int32_t> CL0()
    {
        return StaticLocal<TPosition::CO1, Hardware::L0C, int32_t>(0U, kC0Bytes);
    }
    template <class T>
    static __aicore__ inline LocalTensor<T> SumUb()
    {
        return StaticLocal<TPosition::VECCALC, Hardware::UB, T>(kSumUbOff, kSumBytes);
    }
    template <class T>
    static __aicore__ inline LocalTensor<T> RawUb()
    {
        return StaticLocal<TPosition::VECCALC, Hardware::UB, T>(kRawUbOff, kRawBytes);
    }
    template <class T>
    static __aicore__ inline LocalTensor<T> OvlUb()
    {
        return StaticLocal<TPosition::VECCALC, Hardware::UB, T>(kOvlUbOff, kOvlUbBytes);
    }
    template <class T>
    static __aicore__ inline LocalTensor<T> MetaUb()
    {
        return StaticLocal<TPosition::VECCALC, Hardware::UB, T>(kMetaUbOff, kMetaUbBytes);
    }
    template <class T>
    static __aicore__ inline LocalTensor<T> MainUb()
    {
        return StaticLocal<TPosition::VECCALC, Hardware::UB, T>(kSumUbOff, kSumBytes + kRawBytes);
    }
    static __aicore__ inline LocalTensor<half> MergePairedUb()
    {
        return StaticLocal<TPosition::VECCALC, Hardware::UB, half>(kRawUbOff, kRawBytes + kOvlUbBytes);
    }

    __aicore__ inline LocalTensor<float> AlphaUb(uint32_t slot = 0U)
    {
        return MetaUb<float>()[kMetaAlphaOff / 4U + slot * kWaveRows64];
    }
    __aicore__ inline LocalTensor<float> ProbPairUb(uint32_t slot = 0U)
    {
        return MetaUb<float>()[kMetaProbPairOff / 4U + slot * kWaveRows64];
    }
    __aicore__ inline LocalTensor<half> AlphaHalfUb() { return MetaUb<half>()[kMetaAlphaHalfOff / 2U]; }
    __aicore__ inline LocalTensor<float> DownAlphaUb() { return MetaUb<float>()[kMetaDownAlphaOff / 4U]; }
    __aicore__ inline LocalTensor<half> SharedGateUb(uint32_t planSlot)
    {
        return MetaUb<half>()[kMetaSharedGateOff / 2U + planSlot * kWaveRows64];
    }

    static __aicore__ inline bool IsGateArmPhase(WeightPhase p)
    {
        return (p == WeightPhase::GateAll) || (p == WeightPhase::UpAll);
    }

    struct DeferredPairedC1 {
        bool active = false;
        bool halfIdx1 = false;
        bool split = false;
        uint32_t rows1 = 0U;
        uint32_t c1R0 = 0U;
        uint32_t c1R1 = 0U;
        uint32_t first1 = 0U;
    };

    __aicore__ inline void RunDeferredPairedC1(const DeferredPairedC1& d, GlobalTensor<int8_t>& downA8,
                                               GlobalTensor<float>& downAlpha)
    {
        auto* sumPtr = reinterpret_cast<__ubuf__ half*>(SumUb<half>().GetPhyAddr());
        auto* rawPtr1 = reinterpret_cast<__ubuf__ half*>(RawUb<half>()[kMaxTileElems].GetPhyAddr());
        auto codeUb1 = RawUb<int8_t>()[kRawBankBytes];
        auto* prevPtr = reinterpret_cast<__ubuf__ half*>(OvlUb<half>().GetPhyAddr());
        auto scaleUb = DownAlphaUb();
        auto* scalePtr = reinterpret_cast<__ubuf__ float*>(scaleUb.GetPhyAddr());
        auto* alphaPtr1 = reinterpret_cast<__ubuf__ half*>(AlphaHalfUb()[kWaveRows64].GetPhyAddr());

        if (!d.halfIdx1) {
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
            ExecUpSwigluHalf(false, sumPtr, rawPtr1, alphaPtr1, prevPtr, scalePtr, d.c1R0, rawPtr1);
            SyncEv0<PIPE_V, PIPE_MTE3>();
            DataCopy(downA8[static_cast<uint64_t>(d.first1) * kInner], codeUb1, d.c1R0 * kInner);
            if (d.split) {
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                ExecUpSwigluHalf(false, sumPtr + d.c1R0 * kTileN, rawPtr1 + d.c1R0 * kTileN, alphaPtr1 + d.c1R0,
                                 prevPtr, scalePtr + d.c1R0, d.c1R1, rawPtr1 + d.c1R0 * kTileN);
                SyncEv0<PIPE_V, PIPE_MTE3>();
                DataCopy(downA8[static_cast<uint64_t>(d.first1 + d.c1R0) * kInner], codeUb1[d.c1R0 * kInner],
                         d.c1R1 * kInner);
            }
        } else {
            if (pendingDeferredOvlVToMte2_) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                pendingDeferredOvlVToMte2_ = false;
            }
            DataCopy(OvlUb<int8_t>(), downA8[static_cast<uint64_t>(d.first1) * kInner], d.c1R0 * kInner);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
            ExecUpSwigluHalf(true, sumPtr, rawPtr1, alphaPtr1, prevPtr, scalePtr, d.c1R0, rawPtr1);
            if (d.split) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                DataCopy(OvlUb<int8_t>(), downA8[static_cast<uint64_t>(d.first1 + d.c1R0) * kInner], d.c1R1 * kInner);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                SyncEv0<PIPE_V, PIPE_MTE3>();
                DataCopy(downA8[static_cast<uint64_t>(d.first1) * kInner], codeUb1, d.c1R0 * kInner);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                ExecUpSwigluHalf(true, sumPtr + d.c1R0 * kTileN, rawPtr1 + d.c1R0 * kTileN, alphaPtr1 + d.c1R0, prevPtr,
                                 scalePtr + d.c1R0, d.c1R1, rawPtr1 + d.c1R0 * kTileN);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                pendingDeferredOvlVToMte2_ = true;
                SyncEv0<PIPE_V, PIPE_MTE3>();
                DataCopy(downA8[static_cast<uint64_t>(d.first1 + d.c1R0) * kInner], codeUb1[d.c1R0 * kInner],
                         d.c1R1 * kInner);
            } else {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                pendingDeferredOvlVToMte2_ = true;
                SyncEv0<PIPE_V, PIPE_MTE3>();
                DataCopy(downA8[static_cast<uint64_t>(d.first1) * kInner], codeUb1, d.rows1 * kInner);
            }
            DataCopy(downAlpha[static_cast<uint64_t>(d.first1)], scaleUb, (d.rows1 + 7U) & ~7U);
        }
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
        pendingPairedUpMte3_ = true;
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        pendingAlphaVToMte2_ = true;
    }

    struct DeferredHeadEpi {
        bool active = false;
        bool isUp = false;
        bool l1Direct = false;
        bool splitM = false;
        uint32_t live = 0U;
        uint32_t mPhys = 0U;
        uint32_t rows0 = 0U;
        uint32_t rows1 = 0U;
        uint32_t alphaSlot = 0U;
        uint32_t gateSaveOffHalfs = 0U;
        uint32_t halfIdx = 0U;
        uint32_t first = 0U;
        uint32_t aSlotBase = 0U;
    };

    template <uint32_t kMStride = kWaveRows64>
    __aicore__ inline void FixAccumGroupToL1(__cbuf__ half* bank0, __cbuf__ half* bank1, __cc__ int32_t* cSrc,
                                             uint32_t g, uint32_t mPhys)
    {
        if (g > 0U) {
            auto* prev = ((g & 1U) != 0U) ? bank0 : bank1;
            set_elt_src_para(((reinterpret_cast<uint64_t>(prev) >> 5U) << 16U) | static_cast<uint64_t>(kMStride));
        }
        auto* dst = ((g & 1U) == 0U) ? bank0 : bank1;
        copy_matrix_cc_to_cbuf(dst, cSrc, 0, static_cast<uint16_t>(kTileN), static_cast<uint16_t>(mPhys),
                               kMStride * 16U, static_cast<uint16_t>(mPhys), 0, 0,
                               static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, false, 0, 0, false, false,
                               static_cast<uint8_t>(g != 0U), 0, false, false, false);
    }

    template <uint32_t kMStride = kWaveRows64>
    __aicore__ inline void FixAccumFinalToUb(__ubuf__ half* dstUb, __cbuf__ half* bank0, __cbuf__ half* bank1,
                                             __cc__ int32_t* cSrc, uint32_t g, uint32_t mAct, uint32_t mPhys,
                                             uint32_t rowOffset = 0U)
    {
        auto* prev = (((g & 1U) != 0U) ? bank0 : bank1) + rowOffset * 16U;
        set_elt_src_para(((reinterpret_cast<uint64_t>(prev) >> 5U) << 16U) | static_cast<uint64_t>(kMStride));
        copy_matrix_cc_to_ub(dstUb, cSrc + rowOffset * 16U, 0, static_cast<uint16_t>(kTileN),
                             static_cast<uint16_t>(mAct), static_cast<uint16_t>(kTileN), static_cast<uint16_t>(mPhys),
                             0, 0, static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, true, 0, 0, false, false,
                             static_cast<uint8_t>(1U), 0, false, false, false);
    }

    __aicore__ __attribute__((noinline)) void ExecUpSwigluHalf(bool finish, __ubuf__ half* sumPtr,
                                                               __ubuf__ half* gatePtr, __ubuf__ half* alphaPtr,
                                                               __ubuf__ half* prevPtr, __ubuf__ float* scalePtr,
                                                               uint32_t count, __ubuf__ half* codesPtr)
    {
        if (finish) {
            VF_CALL<FusedUpExitSwigluQuantS8<true>>(sumPtr, gatePtr, alphaPtr, prevPtr, scalePtr, count, codesPtr,
                                                    prevPtr);
        } else {
            VF_CALL<FusedUpExitSwigluQuantS8<false>>(sumPtr, gatePtr, alphaPtr, prevPtr, scalePtr, count, codesPtr,
                                                     prevPtr);
        }
    }

    __aicore__ inline void RunDeferredGateEpi(const DeferredHeadEpi& d)
    {
        auto sumHalf = SumUb<half>();
        auto rawHalf0 = RawUb<half>();
        auto rawHalf1 = RawUb<half>()[kMaxTileElems];
        auto* sumPtr = reinterpret_cast<__ubuf__ half*>(sumHalf.GetPhyAddr());
        auto* rawPtr0 = reinterpret_cast<__ubuf__ half*>(rawHalf0.GetPhyAddr());
        auto* rawPtr1 = reinterpret_cast<__ubuf__ half*>(rawHalf1.GetPhyAddr());
        auto* alphaPtr = reinterpret_cast<__ubuf__ half*>(AlphaHalfUb()[d.alphaSlot * kWaveRows64].GetPhyAddr());
        if (alphaM2Pending_) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            alphaM2Pending_ = false;
        }
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
        if (!d.l1Direct) {
            VF_CALL<ScaleExitFP16N256>(sumPtr, alphaPtr, rawPtr1, d.live);
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        } else {
            if (pendingGateSaveMte3_) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                pendingGateSaveMte3_ = false;
            }
            VF_CALL<ScaleExitFP16N256>(sumPtr, alphaPtr, rawPtr0, d.live);
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            DataCopyEnhancedParams l1Layout{};
            l1Layout.blockMode = BlockMode::BLOCK_MODE_VECTOR;
            const DataCopyParams saveCp{1U, static_cast<uint16_t>((d.live * kTileN) / 16U), 0U, 0U};
            SyncEv0<PIPE_V, PIPE_MTE3>();
            DataCopy(WorkL1<half>()[d.gateSaveOffHalfs], rawHalf0, saveCp, l1Layout);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            pendingGateSaveMte3_ = true;
        }
    }

    __aicore__ inline void RunDeferredUpHalf0(const DeferredHeadEpi& d, GlobalTensor<int8_t>& downA8,
                                              GlobalTensor<float>& downAlpha)
    {
        auto sumHalf = SumUb<half>();
        auto rawHalf0 = RawUb<half>();
        auto rawHalf1 = RawUb<half>()[kMaxTileElems];
        auto codeUb = RawUb<int8_t>();
        auto previous = OvlUb<half>();
        auto scaleUb = DownAlphaUb();
        auto* sumPtr = reinterpret_cast<__ubuf__ half*>(sumHalf.GetPhyAddr());
        auto* rawPtr0 = reinterpret_cast<__ubuf__ half*>(rawHalf0.GetPhyAddr());
        auto* rawPtr1 = reinterpret_cast<__ubuf__ half*>(rawHalf1.GetPhyAddr());
        auto* scalePtr = reinterpret_cast<__ubuf__ float*>(scaleUb.GetPhyAddr());
        auto* prevPtr = reinterpret_cast<__ubuf__ half*>(previous.GetPhyAddr());
        auto* alphaPtr = reinterpret_cast<__ubuf__ half*>(AlphaHalfUb()[d.alphaSlot * kWaveRows64].GetPhyAddr());
        if (pendingUpMte3_) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            pendingUpMte3_ = false;
        }
        if (d.l1Direct || (d.halfIdx != 0U)) {
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);
        }
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
        auto* gate = d.l1Direct ? rawPtr0 : rawPtr1;
        ExecUpSwigluHalf(d.halfIdx != 0U, sumPtr, gate, alphaPtr, prevPtr, scalePtr, d.rows0, rawPtr0);
        if (!d.splitM) {
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        }
        SyncEv0<PIPE_V, PIPE_MTE3>();
        if (d.l1Direct) {
            DataCopyEnhancedParams l1Layout{};
            l1Layout.blockMode = BlockMode::BLOCK_MODE_VECTOR;
            const DataCopyParams cp{1U, static_cast<uint16_t>(d.rows0 * kInner / 32U), 0U, 0U};
            DataCopy(WorkL1<half>()[kSavedHiddenHalfs], rawHalf0, cp, l1Layout);
            if (!d.splitM) {
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
                pendingModeBHiddenMte3_ = true;
            }
        } else {
            DataCopy(downA8[static_cast<uint64_t>(d.first) * kInner], codeUb, d.rows0 * kInner);
            if (!d.splitM) {
                if (d.halfIdx != 0U) {
                    DataCopy(downAlpha[static_cast<uint64_t>(d.first)], scaleUb, (d.live + 7U) & ~7U);
                }
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                pendingUpMte3_ = true;
            }
        }
    }

    __aicore__ inline void RunDeferredUpPriorLoad1(const DeferredHeadEpi& d)
    {
        if ((d.halfIdx != 0U) && d.splitM) {
            auto previous = OvlUb<half>();
            const uint32_t saved = d.l1Direct ? kSavedHiddenHalfs : (d.aSlotBase / sizeof(half));
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
            DataCopy(previous, WorkL1<half>()[saved + d.rows0 * kTileN], d.rows1 * kTileN);
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
        }
    }

    __aicore__ inline void RunDeferredUpHalf1(const DeferredHeadEpi& d, GlobalTensor<int8_t>& downA8,
                                              GlobalTensor<float>& downAlpha)
    {
        auto sumHalf = SumUb<half>();
        auto rawHalf0 = RawUb<half>();
        auto rawHalf1 = RawUb<half>()[kMaxTileElems];
        auto codeUb = RawUb<int8_t>();
        auto previous = OvlUb<half>();
        auto scaleUb = DownAlphaUb();
        auto* sumPtr = reinterpret_cast<__ubuf__ half*>(sumHalf.GetPhyAddr());
        auto* rawPtr0 = reinterpret_cast<__ubuf__ half*>(rawHalf0.GetPhyAddr());
        auto* rawPtr1 = reinterpret_cast<__ubuf__ half*>(rawHalf1.GetPhyAddr());
        auto* scalePtr = reinterpret_cast<__ubuf__ float*>(scaleUb.GetPhyAddr());
        auto* prevPtr = reinterpret_cast<__ubuf__ half*>(previous.GetPhyAddr());
        auto* alphaPtr = reinterpret_cast<__ubuf__ half*>(AlphaHalfUb()[d.alphaSlot * kWaveRows64].GetPhyAddr());
        const uint32_t off = d.rows0;
        if (d.halfIdx != 0U) {
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
        }
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
        auto* codes = rawPtr0 + off * kTileN;
        auto* gate = d.l1Direct ? codes : (rawPtr1 + off * kTileN);
        ExecUpSwigluHalf(d.halfIdx != 0U, sumPtr + off * kTileN, gate, alphaPtr + off, prevPtr, scalePtr + off, d.rows1,
                         codes);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        SyncEv0<PIPE_V, PIPE_MTE3>();
        if (d.l1Direct) {
            DataCopyEnhancedParams l1Layout{};
            l1Layout.blockMode = BlockMode::BLOCK_MODE_VECTOR;
            const DataCopyParams cp{1U, static_cast<uint16_t>(d.rows1 * kInner / 32U), 0U, 0U};
            DataCopy(WorkL1<half>()[kSavedHiddenHalfs + off * kTileN], rawHalf0[off * kTileN], cp, l1Layout);
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
            pendingModeBHiddenMte3_ = true;
        } else {
            DataCopy(downA8[static_cast<uint64_t>(d.first + off) * kInner], codeUb[off * kInner], d.rows1 * kInner);
            if (d.halfIdx != 0U) {
                DataCopy(downAlpha[static_cast<uint64_t>(d.first)], scaleUb, (d.live + 7U) & ~7U);
            }
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            pendingUpMte3_ = true;
        }
    }

    __aicore__ inline void Init()
    {
        set_loop3_para(1);
        set_quant_pre(0x3f800000ULL);
        fbuf_ = AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, kTileN);
        set_fpc((reinterpret_cast<uint64_t>(fbuf_) >> 7U) << 8U);
    }

    __aicore__ inline void Deinit() { AscendCUtils::FreeTemporaryFbBuffer<uint64_t>(fbuf_); }

    __aicore__ inline void DrainVToS()
    {
        if (pendingAlphaVToMte2_) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            pendingAlphaVToMte2_ = false;
        }
        for (uint32_t sb = 0U; sb < 2U; ++sb) {
            if (sgVToMte2Busy_[sb]) {
                WaitEv67<PIPE_V, PIPE_MTE2>(sb);
                sgVToMte2Busy_[sb] = false;
            }
        }
        for (uint32_t s = 0U; s < 4U; ++s) {
            if (sgBusy[s]) {
                WaitEv25<PIPE_V, PIPE_S>(s);
                sgBusy[s] = false;
            }
        }
    }

    __aicore__ inline int32_t ReadLastLiveRow(GM_ADDR lastLiveRowAddr)
    {
        auto ub = MetaUb<int32_t>();
        auto gm = Tensor<int32_t>(lastLiveRowAddr, 1ULL);
        const DataCopyExtParams ext{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        const DataCopyPadExtParams<int32_t> pad{true, 0U, 7U, 0};
        DataCopyPad(ub, gm, ext, pad);
        SyncEv0<PIPE_MTE2, PIPE_S>();
        const int32_t val = ub.GetValue(0);
        SyncEv0<PIPE_S, PIPE_MTE2>();
        return val;
    }

    __aicore__ inline void ReadU32PageSafe(LocalTensor<uint32_t>& dst, GlobalTensor<uint32_t>& src, uint64_t baseSlot,
                                           uint32_t count)
    {
        const uint32_t aligned = count & ~7U;
        if (aligned > 0U) {
            DataCopy(dst, src[baseSlot], aligned);
        }
        if (__builtin_expect(aligned < count, 0)) {
            const uint32_t rem = count - aligned;
            const DataCopyExtParams ext{1U, static_cast<uint32_t>(rem * sizeof(uint32_t)), 0U, 0U, 0U};
            const DataCopyPadExtParams<uint32_t> pad{true, 0U, static_cast<uint8_t>(8U - rem), 0U};
            DataCopyPad(dst[aligned], src[baseSlot + static_cast<uint64_t>(aligned)], ext, pad);
        }
    }

    __aicore__ inline void ReadHalfPageSafe(LocalTensor<half>& dst, GlobalTensor<half>& src, uint64_t baseSlot,
                                            uint32_t count)
    {
        const uint32_t aligned = count & ~15U;
        if (aligned > 0U) {
            DataCopy(dst, src[baseSlot], aligned);
        }
        if (__builtin_expect(aligned < count, 0)) {
            const uint32_t rem = count - aligned;
            const DataCopyExtParams ext{1U, static_cast<uint32_t>(rem * sizeof(half)), 0U, 0U, 0U};
            const DataCopyPadExtParams<half> pad{true, 0U, static_cast<uint8_t>(16U - rem), static_cast<half>(0.0f)};
            DataCopyPad(dst[aligned], src[baseSlot + static_cast<uint64_t>(aligned)], ext, pad);
        }
    }

    static __aicore__ inline bool PushRouteEntry(__ubuf__ uint32_t* countUb, __ubuf__ uint16_t* slot,
                                                 __ubuf__ uint32_t* score, __ubuf__ uint16_t* dirtyList,
                                                 uint32_t& dirtyCnt, uint32_t ex, uint32_t px, uint32_t tok,
                                                 uint32_t tag)
    {
        const uint32_t ent = countUb[ex];
        if (__builtin_expect((ent & 0xffff0000U) == tag, 0)) {
            return false;
        }
        const uint32_t pos = ent & 63U;
        const uint32_t dst = (ex << 6U) | pos;
        slot[dst] = static_cast<uint16_t>(tok);
        score[dst] = px;
        countUb[ex] = tag | ((ent & 0xffffU) + 1U);
        if (__builtin_expect((pos & 31U) == 31U, 0)) {
            dirtyList[dirtyCnt++] = static_cast<uint16_t>((ex << 1U) | (pos >> 5U));
        }
        return true;
    }

    __aicore__ __attribute__((noinline)) int32_t BuildPlanSpill(GlobalTensor<uint32_t>& idsGm,
                                                                GlobalTensor<uint32_t>& probsBitsGm,
                                                                GlobalTensor<half>& probsHalfGm, bool probIsFp16,
                                                                GlobalTensor<uint16_t>& routeTokensGm,
                                                                GlobalTensor<uint32_t>& sortedProbsGm, uint32_t mTokens,
                                                                uint32_t numExperts, uint32_t topK, RoutePlan8K& plan)
    {
        constexpr uint32_t chunk = 32U;
        constexpr uint32_t slotStride = 64U;
        constexpr uint32_t maxSlots = kMaxTokens * kMaxTopK;
        constexpr uint32_t pageRows = 128U;
        constexpr uint32_t pageWords = pageRows * kMaxTopK;
        constexpr uint32_t kProbHalf0OffBytes = 4U * pageWords * sizeof(uint32_t) + kMaxExperts * sizeof(uint32_t) +
                                                kMaxExperts * sizeof(uint16_t) + 32U * sizeof(uint32_t);
        constexpr uint32_t kProbHalf1OffBytes = kProbHalf0OffBytes + pageWords * sizeof(half);
        static_assert(maxSlots * 6U <= kB1Bytes);
        static_assert((maxSlots / chunk) * 2U <= kMetaUbBytes);
        static_assert(kMaxExperts * slotStride * 2U <= kSumBytes);
        static_assert(kMaxExperts * slotStride * 4U <= kRawBytes);
        static_assert((kProbHalf0OffBytes % 32U) == 0U && (kProbHalf1OffBytes % 32U) == 0U);
        static_assert(kProbHalf1OffBytes + pageWords * sizeof(half) <= kOvlUbBytes);

        auto ids0 = OvlUb<uint32_t>();
        auto probs0 = OvlUb<uint32_t>()[pageWords];
        auto ids1 = OvlUb<uint32_t>()[2U * pageWords];
        auto probs1 = OvlUb<uint32_t>()[3U * pageWords];
        auto probsHalf0 = OvlUb<half>()[kProbHalf0OffBytes / sizeof(half)];
        auto probsHalf1 = OvlUb<half>()[kProbHalf1OffBytes / sizeof(half)];
        auto slots = SumUb<uint16_t>();
        auto scores = RawUb<uint32_t>();
        auto savedSlots = BL1<uint16_t>();
        auto savedScores = BL1<uint32_t>()[maxSlots / 2U];
        auto* owners = reinterpret_cast<__ubuf__ uint16_t*>(MetaUb<uint16_t>().GetPhyAddr());
        auto* idPtr0 = reinterpret_cast<__ubuf__ uint32_t*>(ids0.GetPhyAddr());
        auto* probPtr0 = reinterpret_cast<__ubuf__ uint32_t*>(probs0.GetPhyAddr());
        auto* idPtr1 = reinterpret_cast<__ubuf__ uint32_t*>(ids1.GetPhyAddr());
        auto* probPtr1 = reinterpret_cast<__ubuf__ uint32_t*>(probs1.GetPhyAddr());
        auto* probHalfPtr0 = reinterpret_cast<__ubuf__ half*>(probsHalf0.GetPhyAddr());
        auto* probHalfPtr1 = reinterpret_cast<__ubuf__ half*>(probsHalf1.GetPhyAddr());
        auto* slot = reinterpret_cast<__ubuf__ uint16_t*>(slots.GetPhyAddr());
        auto* score = reinterpret_cast<__ubuf__ uint32_t*>(scores.GetPhyAddr());
        auto* countUb = reinterpret_cast<__ubuf__ uint32_t*>(OvlUb<uint32_t>()[4U * pageWords].GetPhyAddr());
        auto* dirtyList = reinterpret_cast<__ubuf__ uint16_t*>(countUb + kMaxExperts);
        auto* valOut0 = reinterpret_cast<__ubuf__ uint32_t*>(dirtyList + kMaxExperts);
        auto* valOut1 = valOut0 + 16U;

        Duplicate(OvlUb<uint32_t>()[4U * pageWords], 0U, kMaxExperts);
        PipeBarrier<PIPE_V>();
        set_flag(PIPE_V, PIPE_S, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID5);

        const bool fastVecVal = (topK == 8U);
        const bool useVecStage = fastVecVal || probIsFp16;
        uint32_t chunks = 0U;
        bool prevSubFlushed = false;
        {
            const uint32_t rows0 = (mTokens < pageRows) ? mTokens : pageRows;
            ReadU32PageSafe(ids0, idsGm, 0ULL, rows0 * topK);
            if (probIsFp16) {
                ReadHalfPageSafe(probsHalf0, probsHalfGm, 0ULL, rows0 * topK);
            } else {
                ReadU32PageSafe(probs0, probsBitsGm, 0ULL, rows0 * topK);
            }
            if (useVecStage) {
                SyncEv0<PIPE_MTE2, PIPE_V>();
                if (probIsFp16 && fastVecVal && ((rows0 & 15U) == 0U)) {
                    VF_CALL<WidenAndValidateRoutePageVF>(
                        idPtr0, probHalfPtr0, reinterpret_cast<__ubuf__ float*>(probPtr0), valOut0, rows0 * topK);
                } else if (probIsFp16) {
                    VF_CALL<WidenHalfToFloatVF>(reinterpret_cast<__ubuf__ float*>(probPtr0), probHalfPtr0,
                                                rows0 * topK);
                } else if ((rows0 & 15U) == 0U) {
                    VF_CALL<ValidateRoutePageVF>(idPtr0, probPtr0, valOut0, rows0 * topK);
                }
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            } else {
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            }
        }
        uint32_t pageIdx = 0U;
#pragma unroll 1
        for (uint32_t t = 0U; t < mTokens; t += pageRows, ++pageIdx) {
            const uint32_t cur = pageIdx & 1U;
            const uint32_t nxt = cur ^ 1U;
            const uint32_t rows = (mTokens - t < pageRows) ? (mTokens - t) : pageRows;
            const bool fastPage = fastVecVal && ((rows & 15U) == 0U);
            if (t + pageRows < mTokens) {
                if (pageIdx >= 1U) {
                    WaitEv01<PIPE_S, PIPE_MTE2>(nxt);
                }
                const uint32_t nRows = (mTokens - (t + pageRows) < pageRows) ? (mTokens - (t + pageRows)) : pageRows;
                const uint64_t nextBaseSlot = static_cast<uint64_t>(t + pageRows) * static_cast<uint64_t>(topK);
                auto idsN = (nxt != 0U) ? ids1 : ids0;
                ReadU32PageSafe(idsN, idsGm, nextBaseSlot, nRows * topK);
                if (probIsFp16) {
                    auto probsHalfN = (nxt != 0U) ? probsHalf1 : probsHalf0;
                    ReadHalfPageSafe(probsHalfN, probsHalfGm, nextBaseSlot, nRows * topK);
                } else {
                    auto probsN = (nxt != 0U) ? probs1 : probs0;
                    ReadU32PageSafe(probsN, probsBitsGm, nextBaseSlot, nRows * topK);
                }
                if (useVecStage) {
                    SetEv01<PIPE_MTE2, PIPE_V>(nxt);
                } else {
                    SetEv01<PIPE_MTE2, PIPE_S>(nxt);
                }
            }
            if (useVecStage) {
                WaitEv01<PIPE_V, PIPE_S>(cur);
                if (fastPage) {
                    auto* vOut = (cur != 0U) ? valOut1 : valOut0;
                    if (__builtin_expect((vOut[0] >= numExperts) || (vOut[8] == 0x7f800000U), 0)) {
                        if (t + pageRows < mTokens) {
                            WaitEv01<PIPE_MTE2, PIPE_V>(nxt);
                        }
                        if (prevSubFlushed) {
                            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
                        }
                        PipeBarrier<PIPE_MTE3>();
                        return -1;
                    }
                }
            } else {
                WaitEv01<PIPE_MTE2, PIPE_S>(cur);
            }
            if (useVecStage && (t + pageRows < mTokens)) {
                const uint32_t nRows = (mTokens - (t + pageRows) < pageRows) ? (mTokens - (t + pageRows)) : pageRows;
                WaitEv01<PIPE_MTE2, PIPE_V>(nxt);
                if (probIsFp16 && fastVecVal && ((nRows & 15U) == 0U)) {
                    VF_CALL<WidenAndValidateRoutePageVF>(
                        (nxt != 0U) ? idPtr1 : idPtr0, (nxt != 0U) ? probHalfPtr1 : probHalfPtr0,
                        reinterpret_cast<__ubuf__ float*>((nxt != 0U) ? probPtr1 : probPtr0),
                        (nxt != 0U) ? valOut1 : valOut0, nRows * topK);
                } else if (probIsFp16) {
                    VF_CALL<WidenHalfToFloatVF>(reinterpret_cast<__ubuf__ float*>((nxt != 0U) ? probPtr1 : probPtr0),
                                                (nxt != 0U) ? probHalfPtr1 : probHalfPtr0, nRows * topK);
                } else if ((nRows & 15U) == 0U) {
                    VF_CALL<ValidateRoutePageVF>((nxt != 0U) ? idPtr1 : idPtr0, (nxt != 0U) ? probPtr1 : probPtr0,
                                                 (nxt != 0U) ? valOut1 : valOut0, nRows * topK);
                }
                SetEv01<PIPE_V, PIPE_S>(nxt);
            }
            auto* id = (cur != 0U) ? idPtr1 : idPtr0;
            auto* prob = (cur != 0U) ? probPtr1 : probPtr0;
#pragma unroll 1
            for (uint32_t rSub = 0U; rSub < rows; rSub += 32U) {
                if (prevSubFlushed) {
                    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
                    prevSubFlushed = false;
                }
                const uint32_t rEnd = (rSub + 32U < rows) ? (rSub + 32U) : rows;
                uint32_t dirtyCnt = 0U;
                if (fastPage) {
#pragma unroll 1
                    for (uint32_t r = rSub; r < rEnd; ++r) {
                        const uint32_t tok = t + r;
                        const uint32_t tag = (tok + 1U) << 16U;
                        auto* idRow = id + r * 8U;
                        auto* probRow = prob + r * 8U;
                        bool ok = true;
                        ok = ok &&
                             PushRouteEntry(countUb, slot, score, dirtyList, dirtyCnt, idRow[0], probRow[0], tok, tag);
                        ok = ok &&
                             PushRouteEntry(countUb, slot, score, dirtyList, dirtyCnt, idRow[1], probRow[1], tok, tag);
                        ok = ok &&
                             PushRouteEntry(countUb, slot, score, dirtyList, dirtyCnt, idRow[2], probRow[2], tok, tag);
                        ok = ok &&
                             PushRouteEntry(countUb, slot, score, dirtyList, dirtyCnt, idRow[3], probRow[3], tok, tag);
                        ok = ok &&
                             PushRouteEntry(countUb, slot, score, dirtyList, dirtyCnt, idRow[4], probRow[4], tok, tag);
                        ok = ok &&
                             PushRouteEntry(countUb, slot, score, dirtyList, dirtyCnt, idRow[5], probRow[5], tok, tag);
                        ok = ok &&
                             PushRouteEntry(countUb, slot, score, dirtyList, dirtyCnt, idRow[6], probRow[6], tok, tag);
                        ok = ok &&
                             PushRouteEntry(countUb, slot, score, dirtyList, dirtyCnt, idRow[7], probRow[7], tok, tag);
                        if (__builtin_expect(!ok, 0)) {
                            if (t + pageRows < mTokens) {
                                WaitEv01<PIPE_V, PIPE_S>(nxt);
                            }
                            PipeBarrier<PIPE_MTE3>();
                            return -1;
                        }
                    }
                } else {
#pragma unroll 1
                    for (uint32_t r = rSub; r < rEnd; ++r) {
                        const uint32_t tok = t + r;
                        const uint32_t tag = (tok + 1U) << 16U;
                        auto* idRow = id + r * topK;
                        auto* probRow = prob + r * topK;
#pragma unroll 1
                        for (uint32_t k = 0U; k < topK; ++k) {
                            const uint32_t e = idRow[k];
                            const uint32_t p = probRow[k];
                            if (__builtin_expect(
                                    (e >= numExperts) || ((p & 0x7f800000U) == 0x7f800000U) ||
                                        !PushRouteEntry(countUb, slot, score, dirtyList, dirtyCnt, e, p, tok, tag),
                                    0)) {
                                if (t + pageRows < mTokens) {
                                    if (useVecStage) {
                                        WaitEv01<PIPE_V, PIPE_S>(nxt);
                                    } else {
                                        WaitEv01<PIPE_MTE2, PIPE_S>(nxt);
                                    }
                                }
                                PipeBarrier<PIPE_MTE3>();
                                return -1;
                            }
                        }
                    }
                }
                if (dirtyCnt > 0U) {
                    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
                    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
#pragma unroll 1
                    for (uint32_t d = 0U; d < dirtyCnt; ++d) {
                        const uint32_t code = dirtyList[d];
                        const uint32_t e = code >> 1U;
                        const uint32_t halfSlot = code & 1U;
                        const uint32_t srcOff = (e << 6U) | (halfSlot << 5U);
                        owners[chunks] = static_cast<uint16_t>(e);
                        DataCopy(savedSlots[chunks * chunk], slots[srcOff], chunk);
                        DataCopy(savedScores[chunks * chunk], scores[srcOff], chunk);
                        ++chunks;
                    }
                    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
                    prevSubFlushed = true;
                }
            }
            if (t + 2U * pageRows < mTokens) {
                SetEv01<PIPE_S, PIPE_MTE2>(cur);
            }
        }
        if (prevSubFlushed) {
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
            prevSubFlushed = false;
        }
        auto* writeAt = countUb;
        uint32_t cursor = 0U;
#pragma unroll 1
        for (uint32_t e = 0U; e < numExperts; ++e) {
            const uint32_t count = countUb[e] & 0xffffU;
            plan.count[e] = count;
            plan.bucketBase[e] = cursor;
            writeAt[e] = cursor;
            if (count == 0U) {
                continue;
            }
            ++plan.unique;
            if (count > plan.peakMe) {
                plan.peakMe = count;
            }
            const uint32_t aligned = (count + 15U) & ~15U;
            const uint32_t prefix = count & ~(chunk - 1U);
            const uint32_t tailHalf = prefix & 32U;
            for (uint32_t i = count; i < aligned; ++i) {
                slot[e * slotStride + tailHalf + (i - prefix)] = 0U;
                score[e * slotStride + tailHalf + (i - prefix)] = 0U;
            }
            cursor += aligned;
        }
        plan.bucketBase[numExperts] = cursor;
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
#pragma unroll 1
        for (uint32_t e = 0U; e < numExperts; ++e) {
            const uint32_t prefix = plan.count[e] & ~(chunk - 1U);
            const uint32_t base = plan.bucketBase[e] + prefix;
            const uint32_t tail = plan.bucketBase[e + 1U] - base;
            if (tail == 0U) {
                continue;
            }
            const uint32_t tailHalf = prefix & 32U;
            DataCopy(routeTokensGm[static_cast<uint64_t>(base)], slots[e * slotStride + tailHalf], tail);
            DataCopy(sortedProbsGm[static_cast<uint64_t>(base)], scores[e * slotStride + tailHalf], tail);
        }
        SyncEv0<PIPE_MTE3, PIPE_MTE1>();
        constexpr uint32_t halfBatch = 256U;
        constexpr uint32_t halfElems = halfBatch * chunk;
        bool mte3Busy[2] = {false, false};
        uint32_t bIdx = 0U;
        if (chunks > 0U) {
            const uint32_t b0 = (chunks < halfBatch) ? chunks : halfBatch;
            DataCopy(slots[0U], savedSlots[0U], b0 * chunk);
            DataCopy(scores[0U], savedScores[0U], b0 * chunk);
            set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID0);
        }
#pragma unroll 1
        for (uint32_t i = 0U; i < chunks; i += halfBatch, ++bIdx) {
            const uint32_t cur = bIdx & 1U;
            const uint32_t nxt = cur ^ 1U;
            const uint32_t batch = (chunks - i < halfBatch) ? (chunks - i) : halfBatch;
            if (i + halfBatch < chunks) {
                if (mte3Busy[nxt]) {
                    WaitEv01<PIPE_MTE3, PIPE_MTE1>(nxt);
                    mte3Busy[nxt] = false;
                }
                const uint32_t nBatch = (chunks - (i + halfBatch) < halfBatch) ? (chunks - (i + halfBatch)) : halfBatch;
                DataCopy(slots[nxt * halfElems], savedSlots[(i + halfBatch) * chunk], nBatch * chunk);
                DataCopy(scores[nxt * halfElems], savedScores[(i + halfBatch) * chunk], nBatch * chunk);
                SetEv01<PIPE_MTE1, PIPE_MTE3>(nxt);
            }
            WaitEv01<PIPE_MTE1, PIPE_MTE3>(cur);
            const uint32_t baseOff = cur * halfElems;
#pragma unroll 1
            for (uint32_t j = 0U; j < batch; ++j) {
                const uint32_t e = owners[i + j];
                const uint32_t pos = writeAt[e];
                DataCopy(routeTokensGm[static_cast<uint64_t>(pos)], slots[baseOff + j * chunk], chunk);
                DataCopy(sortedProbsGm[static_cast<uint64_t>(pos)], scores[baseOff + j * chunk], chunk);
                writeAt[e] = pos + chunk;
            }
            if (i + 2U * halfBatch < chunks) {
                SetEv01<PIPE_MTE3, PIPE_MTE1>(cur);
                mte3Busy[cur] = true;
            }
        }
        if (mte3Busy[0]) {
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
        }
        if (mte3Busy[1]) {
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID1);
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        return 0;
    }

    __aicore__ __attribute__((noinline)) int32_t BuildPlanStreaming(
        GlobalTensor<uint32_t>& idsGm, GlobalTensor<uint32_t>& probsBitsGm, GlobalTensor<half>& probsHalfGm,
        bool probIsFp16, GlobalTensor<uint16_t>& routeTokensGm, GlobalTensor<uint32_t>& sortedProbsGm, uint32_t mTokens,
        uint32_t numExperts, uint32_t topK, RoutePlan8K& plan)
    {
#pragma unroll 1
        for (uint32_t e = 0U; e < numExperts; ++e) {
            plan.count[e] = 0U;
        }
        plan.unique = 0U;
        plan.peakMe = 0U;
        const uint32_t stride = (mTokens + 15U) & ~15U;
        if (stride * numExperts <= kSumBytes / sizeof(uint16_t)) {
            auto ids = OvlUb<uint32_t>();
            auto probs = OvlUb<uint32_t>()[2048U];
            auto probsHalf = OvlUb<half>()[8192U];
            auto slots = SumUb<uint16_t>();
            auto scores = RawUb<uint32_t>();
            auto* id = reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr());
            auto* prob = reinterpret_cast<__ubuf__ uint32_t*>(probs.GetPhyAddr());
            auto* probHalf = reinterpret_cast<__ubuf__ half*>(probsHalf.GetPhyAddr());
            auto* slot = reinterpret_cast<__ubuf__ uint16_t*>(slots.GetPhyAddr());
            auto* score = reinterpret_cast<__ubuf__ uint32_t*>(scores.GetPhyAddr());
            if ((numExperts == topK) && (topK == 8U) && ((mTokens % 64U) == 0U) && (mTokens * topK <= 2048U)) {
                DataCopy(ids, idsGm, mTokens * topK);
                if (probIsFp16) {
                    DataCopy(probsHalf, probsHalfGm, mTokens * topK);
                } else {
                    DataCopy(probs, probsBitsGm, mTokens * topK);
                }
                SyncEv0<PIPE_MTE2, PIPE_V>();
                if (probIsFp16) {
                    VF_CALL<WidenHalfToFloatVF>(reinterpret_cast<__ubuf__ float*>(prob), probHalf, mTokens * topK);
                    PipeBarrier<PIPE_V>();
                }
                VF_CALL<PermuteCompleteRoute>(id, prob, score, score + 2048U, mTokens);
                for (uint32_t i = 0U; i < mTokens; ++i) {
                    slot[i] = static_cast<uint16_t>(i);
                }
                SyncEv0<PIPE_V, PIPE_S>();
                if (score[2048U] == 0x7f800000U) {
                    return -1;
                }
                SyncEv0<PIPE_V, PIPE_MTE3>();
                SyncEv0<PIPE_S, PIPE_MTE3>();
                plan.unique = topK;
                plan.peakMe = mTokens;
                for (uint32_t e = 0U; e < topK; ++e) {
                    plan.count[e] = mTokens;
                    plan.bucketBase[e] = e * mTokens;
                    DataCopy(routeTokensGm[static_cast<uint64_t>(e) * mTokens], slots, mTokens);
                }
                plan.bucketBase[topK] = topK * mTokens;
                DataCopy(sortedProbsGm, scores, mTokens * topK);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                set_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
                wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
                return 0;
            }
            for (uint32_t t = 0U; t < mTokens; t += 256U) {
                const uint32_t rows = (mTokens - t < 256U) ? (mTokens - t) : 256U;
                const uint64_t baseSlot = static_cast<uint64_t>(t) * static_cast<uint64_t>(topK);
                ReadU32PageSafe(ids, idsGm, baseSlot, rows * topK);
                if (probIsFp16) {
                    ReadHalfPageSafe(probsHalf, probsHalfGm, baseSlot, rows * topK);
                    SyncEv0<PIPE_MTE2, PIPE_V>();
                    VF_CALL<WidenHalfToFloatVF>(reinterpret_cast<__ubuf__ float*>(prob), probHalf, rows * topK);
                    SyncEv0<PIPE_V, PIPE_S>();
                    SyncEv0<PIPE_MTE2, PIPE_S>();
                } else {
                    ReadU32PageSafe(probs, probsBitsGm, baseSlot, rows * topK);
                    SyncEv0<PIPE_MTE2, PIPE_S>();
                }
                for (uint32_t r = 0U; r < rows; ++r) {
                    const uint32_t tag = (t + r + 1U) << 16U;
                    for (uint32_t k = 0U; k < topK; ++k) {
                        const uint32_t src = r * topK + k;
                        const uint32_t e = id[src];
                        const uint32_t p = prob[src];
                        if ((e >= numExperts) || ((p & 0x7f800000U) == 0x7f800000U)) {
                            return -1;
                        }
                        const uint32_t entry = plan.count[e];
                        if ((entry & 0xffff0000U) == tag) {
                            return -1;
                        }
                        const uint32_t count = entry & 0xffffU;
                        const uint32_t dst = e * stride + count;
                        slot[dst] = static_cast<uint16_t>(t + r);
                        score[dst] = p;
                        plan.count[e] = tag | (count + 1U);
                    }
                }
                SyncEv0<PIPE_S, PIPE_MTE2>();
                if (probIsFp16) {
                    SyncEv0<PIPE_V, PIPE_MTE2>();
                }
            }
            uint32_t cursor = 0U;
            for (uint32_t e = 0U; e < numExperts; ++e) {
                const uint32_t count = plan.count[e] & 0xffffU;
                plan.count[e] = count;
                plan.bucketBase[e] = cursor;
                if (count == 0U) {
                    continue;
                }
                ++plan.unique;
                if (count > plan.peakMe) {
                    plan.peakMe = count;
                }
                const uint32_t aligned = (count + 15U) & ~15U;
                for (uint32_t i = count; i < aligned; ++i) {
                    slot[e * stride + i] = 0U;
                    score[e * stride + i] = 0U;
                }
                cursor += aligned;
            }
            plan.bucketBase[numExperts] = cursor;
            SyncEv0<PIPE_S, PIPE_MTE3>();
            for (uint32_t e = 0U; e < numExperts; ++e) {
                const uint32_t base = plan.bucketBase[e];
                const uint32_t aligned = plan.bucketBase[e + 1U] - base;
                if (aligned == 0U) {
                    continue;
                }
                DataCopy(routeTokensGm[static_cast<uint64_t>(base)], slots[e * stride], aligned);
                DataCopy(sortedProbsGm[static_cast<uint64_t>(base)], scores[e * stride], aligned);
            }
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
            return 0;
        }
        return BuildPlanSpill(idsGm, probsBitsGm, probsHalfGm, probIsFp16, routeTokensGm, sortedProbsGm, mTokens,
                              numExperts, topK, plan);
    }

    __aicore__ inline void PrepareRows(GlobalTensor<half>& source, GlobalTensor<int8_t>& codes,
                                       GlobalTensor<half>& compactAlphaGm, uint32_t live)
    {
        auto rawHalf = RawUb<half>();
        constexpr uint32_t kBatch = 8U;
        constexpr uint32_t kBankHalfs = kBatch * kHidden;
        const uint32_t numBatches = (live + kBatch - 1U) / kBatch;
        if (numBatches == 0U) {
            return;
        }
        auto compactStageF32 = OvlUb<float>()[256U];
        auto compactStageH16 = MetaUb<half>();
        uint32_t hBank = 0U;
        {
            const uint32_t count = (live < kBatch) ? live : kBatch;
            DataCopy(rawHalf[0U], source[0U], count * kHidden);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
#pragma unroll 1
        for (uint32_t b = 0U; b < numBatches; ++b) {
            const uint32_t bank = b & 1U;
            if (b + 1U < numBatches) {
                const uint32_t nextBank = (b + 1U) & 1U;
                const uint32_t nextBase = (b + 1U) * kBatch;
                const uint32_t nextCount = (live - nextBase < kBatch) ? (live - nextBase) : kBatch;
                if (b + 1U >= 2U) {
                    WaitEv01<PIPE_V, PIPE_MTE2>(nextBank);
                }
                DataCopy(rawHalf[nextBank * kBankHalfs], source[static_cast<uint64_t>(nextBase) * kHidden],
                         nextCount * kHidden);
                SetEv01<PIPE_MTE2, PIPE_V>(nextBank);
            }
            const uint32_t base = b * kBatch;
            const uint32_t count = (live - base < kBatch) ? (live - base) : kBatch;
            auto input = rawHalf[bank * kBankHalfs];
            auto packedCodes = SumUb<int8_t>()[bank * kBankHalfs];
            auto packedScales = OvlUb<float>()[bank * 64U];
            WaitEv01<PIPE_MTE2, PIPE_V>(bank);
            if (b >= 2U) {
                WaitEv01<PIPE_MTE3, PIPE_V>(bank);
            }
            VF_CALL<FastQuantizeHalfToS8Contig2048>(reinterpret_cast<__ubuf__ half*>(input.GetPhyAddr()),
                                                    reinterpret_cast<__ubuf__ int8_t*>(packedCodes.GetPhyAddr()),
                                                    reinterpret_cast<__ubuf__ float*>(packedScales.GetPhyAddr()),
                                                    count);
            VF_CALL<ExtractAlphaScaled16>(
                reinterpret_cast<__ubuf__ float*>(packedScales.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(compactStageF32[(b & 1U) * 8U].GetPhyAddr()), 16U);
            if (((b & 1U) == 1U) || (b + 1U == numBatches)) {
                PipeBarrier<PIPE_V>();
                Cast(compactStageH16[hBank * 16U], compactStageF32, RoundMode::CAST_NONE, 16U);
                PipeBarrier<PIPE_V>();
            }
            if (b + 2U < numBatches) {
                SetEv01<PIPE_V, PIPE_MTE2>(bank);
            }
            SetEv01<PIPE_V, PIPE_MTE3>(bank);
            WaitEv01<PIPE_V, PIPE_MTE3>(bank);
            DataCopy(codes[static_cast<uint64_t>(base) * kHidden], packedCodes, count * kHidden);
            if ((b & 1U) == 1U) {
                DataCopy(compactAlphaGm[static_cast<uint64_t>(base - kBatch)], compactStageH16[hBank * 16U], 16U);
                hBank ^= 1U;
            } else if (b + 1U == numBatches) {
                DataCopy(compactAlphaGm[static_cast<uint64_t>(base)], compactStageH16[hBank * 16U], 16U);
                hBank ^= 1U;
            }
            if (b + 2U < numBatches) {
                SetEv01<PIPE_MTE3, PIPE_V>(bank);
            }
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    }

    // V3.5 Pre-gather compactAlpha (+ sharedGate) into expert-contiguous GM once per layer (~0.35 ms):
    //   eliminates ALL per-expert / per-pair MTE2->S stalls behind weight/DownA DMAs!
    __aicore__ __attribute__((noinline)) void PreGatherRouteMeta(
        GlobalTensor<uint16_t>& routeTokensGm, GlobalTensor<half>& compactAlphaGm, GlobalTensor<half>& sharedGateGm,
        GlobalTensor<half>& sortedAlphaGm, GlobalTensor<half>& sortedSharedGateGm, uint32_t liveTokens,
        uint32_t totalSlots, bool gatherShared)
    {
        if (totalSlots == 0U) {
            return;
        }
        static_assert(kMaxTokens * sizeof(half) <= kOvlUbBytes, "compactAlpha must fit inside OvlUb");
        static_assert(kMaxTokens * sizeof(half) <= kSumBytes, "sharedGate must fit inside SumUb");
        constexpr uint32_t kPage = 2048U;
        constexpr uint32_t kBankElems = 8192U; // 16 KiB per bank (4K tok + 4K alpha + 4K sg), 2 banks = 32K <= 64K
        static_assert(2U * kBankElems * sizeof(uint16_t) <= kRawBytes);

        DataCopy(OvlUb<half>(), compactAlphaGm, AlignUp16(liveTokens));
        if (gatherShared) {
            auto sgUb = SumUb<half>();
            ReadHalfPageSafe(sgUb, sharedGateGm, 0ULL, liveTokens);
        }
        auto rawU16 = RawUb<uint16_t>();
        auto rawH16 = RawUb<half>();
        auto* alphaSrc = reinterpret_cast<__ubuf__ half*>(OvlUb<half>().GetPhyAddr());
        auto* sgSrc = reinterpret_cast<__ubuf__ half*>(SumUb<half>().GetPhyAddr());
        const uint32_t numPages = (totalSlots + kPage - 1U) / kPage;
        {
            const uint32_t cnt0 = (totalSlots < kPage) ? totalSlots : kPage;
            DataCopy(rawU16[0U], routeTokensGm[0ULL], cnt0);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        }
#pragma unroll 1
        for (uint32_t p = 0U; p < numPages; ++p) {
            const uint32_t cur = p & 1U;
            const uint32_t nxt = cur ^ 1U;
            const uint32_t base = p * kPage;
            const uint32_t cnt = (totalSlots - base < kPage) ? (totalSlots - base) : kPage;
            if (p + 1U < numPages) {
                if (p >= 1U) {
                    WaitEv01<PIPE_S, PIPE_MTE2>(nxt);
                }
                const uint32_t nBase = (p + 1U) * kPage;
                const uint32_t nCnt = (totalSlots - nBase < kPage) ? (totalSlots - nBase) : kPage;
                DataCopy(rawU16[nxt * kBankElems], routeTokensGm[static_cast<uint64_t>(nBase)], nCnt);
                SetEv01<PIPE_MTE2, PIPE_S>(nxt);
            }
            WaitEv01<PIPE_MTE2, PIPE_S>(cur);
            if (p >= 2U) {
                WaitEv01<PIPE_MTE3, PIPE_S>(cur);
            }
            auto* tokPtr = reinterpret_cast<__ubuf__ uint16_t*>(rawU16[cur * kBankElems].GetPhyAddr());
            auto* aDst = reinterpret_cast<__ubuf__ half*>(rawH16[cur * kBankElems + 2048U].GetPhyAddr());
            auto* sgDst = reinterpret_cast<__ubuf__ half*>(rawH16[cur * kBankElems + 4096U].GetPhyAddr());
            if (gatherShared) {
#pragma unroll 1
                for (uint32_t i = 0U; i < cnt; i += 4U) {
                    const uint32_t t0 = static_cast<uint32_t>(tokPtr[i + 0U]);
                    const uint32_t t1 = static_cast<uint32_t>(tokPtr[i + 1U]);
                    const uint32_t t2 = static_cast<uint32_t>(tokPtr[i + 2U]);
                    const uint32_t t3 = static_cast<uint32_t>(tokPtr[i + 3U]);
                    aDst[i + 0U] = alphaSrc[t0];
                    aDst[i + 1U] = alphaSrc[t1];
                    aDst[i + 2U] = alphaSrc[t2];
                    aDst[i + 3U] = alphaSrc[t3];
                    sgDst[i + 0U] = sgSrc[t0];
                    sgDst[i + 1U] = sgSrc[t1];
                    sgDst[i + 2U] = sgSrc[t2];
                    sgDst[i + 3U] = sgSrc[t3];
                }
            } else {
#pragma unroll 1
                for (uint32_t i = 0U; i < cnt; i += 4U) {
                    const uint32_t t0 = static_cast<uint32_t>(tokPtr[i + 0U]);
                    const uint32_t t1 = static_cast<uint32_t>(tokPtr[i + 1U]);
                    const uint32_t t2 = static_cast<uint32_t>(tokPtr[i + 2U]);
                    const uint32_t t3 = static_cast<uint32_t>(tokPtr[i + 3U]);
                    aDst[i + 0U] = alphaSrc[t0];
                    aDst[i + 1U] = alphaSrc[t1];
                    aDst[i + 2U] = alphaSrc[t2];
                    aDst[i + 3U] = alphaSrc[t3];
                }
            }
            if (p + 2U < numPages) {
                SetEv01<PIPE_S, PIPE_MTE2>(cur);
            }
            SetEv01<PIPE_S, PIPE_MTE3>(cur);
            WaitEv01<PIPE_S, PIPE_MTE3>(cur);
            DataCopy(sortedAlphaGm[static_cast<uint64_t>(base)], rawH16[cur * kBankElems + 2048U], cnt);
            if (gatherShared) {
                DataCopy(sortedSharedGateGm[static_cast<uint64_t>(base)], rawH16[cur * kBankElems + 4096U], cnt);
            }
            if (p + 2U < numPages) {
                SetEv01<PIPE_MTE3, PIPE_S>(cur);
            }
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID5);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_S, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
    }

    __aicore__ __attribute__((noinline)) void LoadWaveTokens(GlobalTensor<uint16_t>& routeTokensGm, uint32_t bucket,
                                                             uint32_t live, uint32_t first, uint32_t rows,
                                                             uint32_t* tokensOut, uint32_t pageRows = kRoutePage)
    {
        const uint32_t reqStart = bucket + first;
        const uint32_t reqEnd = reqStart + rows;
        auto slotUb = MetaUb<uint16_t>()[kMetaTokenOff / sizeof(uint16_t)];
        if ((routePageBase == 0xffffffffU) || (reqStart < routePageBase) || (reqEnd > routePageEnd)) {
            const uint32_t alignedPage = (first / pageRows) * pageRows;
            const uint32_t page = (alignedPage + kRoutePage >= first + rows) ? alignedPage : first;
            const uint32_t base = bucket + page;
            const uint32_t count = (live - page < kRoutePage) ? (live - page) : kRoutePage;
            SyncEv0<PIPE_S, PIPE_MTE2>();
            DataCopy(slotUb, routeTokensGm[static_cast<uint64_t>(base)], (count + 15U) & ~15U);
            SyncEv0<PIPE_MTE2, PIPE_S>();
            routePageBase = base;
            routePageEnd = base + count;
        }
        const uint32_t lane = reqStart - routePageBase;
        auto* sp = reinterpret_cast<__ubuf__ uint16_t*>(slotUb.GetPhyAddr()) + lane;
        uint32_t i = 0U;
        if ((lane & 1U) == 0U) {
            auto* sp32 = reinterpret_cast<__ubuf__ uint32_t*>(sp);
            for (; i + 8U <= rows; i += 8U) {
                const uint32_t p0 = sp32[(i >> 1U) + 0U];
                const uint32_t p1 = sp32[(i >> 1U) + 1U];
                const uint32_t p2 = sp32[(i >> 1U) + 2U];
                const uint32_t p3 = sp32[(i >> 1U) + 3U];
                tokensOut[i + 0U] = p0 & 0xFFFFU;
                tokensOut[i + 1U] = p0 >> 16U;
                tokensOut[i + 2U] = p1 & 0xFFFFU;
                tokensOut[i + 3U] = p1 >> 16U;
                tokensOut[i + 4U] = p2 & 0xFFFFU;
                tokensOut[i + 5U] = p2 >> 16U;
                tokensOut[i + 6U] = p3 & 0xFFFFU;
                tokensOut[i + 7U] = p3 >> 16U;
            }
            for (; i + 2U <= rows; i += 2U) {
                const uint32_t p = sp32[i >> 1U];
                tokensOut[i] = p & 0xFFFFU;
                tokensOut[i + 1U] = p >> 16U;
            }
        }
        for (; i < rows; ++i) {
            tokensOut[i] = static_cast<uint32_t>(sp[i]);
        }
    }

    __aicore__ inline void IssueAlphaSingleToUb(GlobalTensor<half>& sortedAlphaGm, uint32_t bucketBase, uint32_t first,
                                                uint32_t rows, uint32_t alphaSlot)
    {
        if (pendingAlphaVToMte2_) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            pendingAlphaVToMte2_ = false;
        }
        DataCopy(AlphaHalfUb()[alphaSlot * kWaveRows64], sortedAlphaGm[static_cast<uint64_t>(bucketBase + first)],
                 AlignUp16(rows));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        alphaM2Pending_ = true;
    }

    __aicore__ inline void IssueAlphaPairToUb(GlobalTensor<half>& sortedAlphaGm, uint32_t bucketBase, uint32_t first0,
                                              uint32_t rows0, uint32_t first1, uint32_t rows1)
    {
        if (pendingAlphaVToMte2_) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            pendingAlphaVToMte2_ = false;
        }
        DataCopy(AlphaHalfUb()[0U], sortedAlphaGm[static_cast<uint64_t>(bucketBase + first0)], AlignUp16(rows0));
        DataCopy(AlphaHalfUb()[kWaveRows64], sortedAlphaGm[static_cast<uint64_t>(bucketBase + first1)],
                 AlignUp16(rows1));
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
        alphaM2Pending_ = true;
    }

    __aicore__ inline void IssueGateARange(GlobalTensor<int8_t>& packedA, const uint32_t* tokens, uint32_t rStart,
                                           uint32_t rEnd, uint32_t mPhys, uint32_t slotBaseBytes)
    {
        auto a1 = WorkL1<int8_t>()[slotBaseBytes];
        for (uint32_t row = rStart; row < rEnd;) {
            const uint32_t step = (row + 1U < rEnd) ? (tokens[row + 1U] - tokens[row]) : 1U;
            const uint32_t stride = ((step >= 1U) && (step <= 31U)) ? step : 1U;
            uint32_t count = 1U;
            while ((row + count < rEnd) && (tokens[row + count] == tokens[row] + count * stride)) {
                ++count;
            }
            const Nd2NzParams cp{1U,
                                 static_cast<uint16_t>(count),
                                 static_cast<uint16_t>(kHidden),
                                 0U,
                                 static_cast<uint16_t>(stride * kHidden),
                                 static_cast<uint16_t>(mPhys),
                                 1U,
                                 0U};
            DataCopy(a1[row * 32U], packedA[static_cast<uint64_t>(tokens[row]) * kHidden], cp);
            row += count;
        }
    }

    __aicore__ inline void IssueGateAOneFull(GlobalTensor<int8_t>& packedA, const uint32_t* tokens, uint32_t live,
                                             uint32_t mPhys, uint32_t slotBaseBytes)
    {
        auto a1 = WorkL1<int8_t>()[slotBaseBytes];
        const bool contiguous = (live > 1U) && (tokens[live - 1U] - tokens[0] == live - 1U);
        if (contiguous) {
            const Nd2NzParams cp{1U,
                                 static_cast<uint16_t>(live),
                                 static_cast<uint16_t>(kHidden),
                                 0U,
                                 static_cast<uint16_t>(kHidden),
                                 static_cast<uint16_t>(mPhys),
                                 1U,
                                 0U};
            DataCopy(a1, packedA[static_cast<uint64_t>(tokens[0]) * kHidden], cp);
        } else {
            IssueGateARange(packedA, tokens, 0U, live, mPhys, slotBaseBytes);
        }
    }

    __aicore__ __attribute__((noinline)) void IssueFullGateAOnly(GlobalTensor<int8_t>& packedA, const uint32_t* tokens,
                                                                 uint32_t live, uint32_t mPhys, uint32_t slotBaseBytes)
    {
        IssueGateAOneFull(packedA, tokens, live, mPhys, slotBaseBytes);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }

    __aicore__ inline void IssueGateAHalfOne(GlobalTensor<int8_t>& packedA, const uint32_t* tokens, uint32_t live,
                                             uint32_t mPhys, uint32_t slotBaseBytes, uint32_t kHalf)
    {
        const uint32_t kOff = kHalf * 1024U;
        auto a1 = WorkL1<int8_t>()[slotBaseBytes + kHalf * 16U * mPhys * kGroupK];
        const bool contiguous = (live > 1U) && (tokens[live - 1U] - tokens[0] == live - 1U);
        if (contiguous) {
            const Nd2NzParams cp{1U,
                                 static_cast<uint16_t>(live),
                                 1024U,
                                 0U,
                                 static_cast<uint16_t>(kHidden),
                                 static_cast<uint16_t>(mPhys),
                                 1U,
                                 0U};
            DataCopy(a1, packedA[static_cast<uint64_t>(tokens[0]) * kHidden + kOff], cp);
        } else {
            for (uint32_t row = 0U; row < live;) {
                const uint32_t step = (row + 1U < live) ? (tokens[row + 1U] - tokens[row]) : 1U;
                const uint32_t stride = ((step >= 1U) && (step <= 31U)) ? step : 1U;
                uint32_t count = 1U;
                while ((row + count < live) && (tokens[row + count] == tokens[row] + count * stride)) {
                    ++count;
                }
                const Nd2NzParams cp{1U,
                                     static_cast<uint16_t>(count),
                                     1024U,
                                     0U,
                                     static_cast<uint16_t>(stride * kHidden),
                                     static_cast<uint16_t>(mPhys),
                                     1U,
                                     0U};
                DataCopy(a1[row * 32U], packedA[static_cast<uint64_t>(tokens[row]) * kHidden + kOff], cp);
                row += count;
            }
        }
    }

    __aicore__ __attribute__((noinline)) void IssueGateAKHalfPaired(GlobalTensor<int8_t>& packedA, const uint32_t* tok0,
                                                                    uint32_t rows0, uint32_t mPhys0,
                                                                    const uint32_t* tok1, uint32_t rows1,
                                                                    uint32_t mPhys1, uint32_t kHalf)
    {
        IssueGateAHalfOne(packedA, tok0, rows0, mPhys0, 0U, kHalf);
        if (kHalf == 0U) {
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        } else {
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        }
        IssueGateAHalfOne(packedA, tok1, rows1, mPhys1, kGateA1SlotBytes, kHalf);
        if (kHalf == 0U) {
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        } else {
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        }
    }

    __aicore__ inline void IssueDownA(GlobalTensor<int8_t>& downA8, GlobalTensor<float>& downAlpha,
                                      GlobalTensor<float>& sortedProbsGm, uint32_t bucketBase, uint32_t first,
                                      uint32_t live, uint32_t mPhys)
    {
        if (alphaUbBusy) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            alphaUbBusy = false;
        }
        const uint32_t copyCnt = (live + 7U) & ~7U;
        const Nd2NzParams cp{1U,
                             static_cast<uint16_t>(live),
                             static_cast<uint16_t>(kInner),
                             0U,
                             static_cast<uint16_t>(kInner),
                             static_cast<uint16_t>(mPhys),
                             1U,
                             0U};
        DataCopy(AlphaUb(0U), downAlpha[static_cast<uint64_t>(first)], copyCnt);
        DataCopy(ProbPairUb(0U), sortedProbsGm[static_cast<uint64_t>(bucketBase + first)], copyCnt);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        DataCopy(WorkL1<int8_t>(), downA8[static_cast<uint64_t>(first) * kInner], cp);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }

    __aicore__ __attribute__((noinline)) void CacheADownGrouped(GlobalTensor<int8_t>& downA8,
                                                                GlobalTensor<float>& downAlpha,
                                                                GlobalTensor<float>& sortedProbsGm, uint32_t bucketBase,
                                                                uint32_t first, uint32_t live, uint32_t mPhys,
                                                                bool prefetched = false)
    {
        if (!prefetched) {
            IssueDownA(downA8, downAlpha, sortedProbsGm, bucketBase, first, live, mPhys);
        }
        if ((first == 0U) || !prefetched) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        VF_CALL<ScaleDownAlphaToHalf>(reinterpret_cast<__ubuf__ float*>(AlphaUb(0U).GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ float*>(ProbPairUb(0U).GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ half*>(AlphaHalfUb().GetPhyAddr()));
        PipeBarrier<PIPE_V>();
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        alphaUbBusy = true;
    }

    __aicore__ inline void IssueDownAPairedSlots(GlobalTensor<int8_t>& downA8, GlobalTensor<float>& downAlpha,
                                                 GlobalTensor<float>& sortedProbsGm, uint32_t bucketBase,
                                                 uint32_t first0, uint32_t rows0, uint32_t mPhys0, uint32_t slot0,
                                                 uint32_t first1, uint32_t rows1, uint32_t mPhys1, uint32_t slot1)
    {
        if (alphaUbBusy) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            alphaUbBusy = false;
        }
        const uint32_t cnt0 = (rows0 + 7U) & ~7U;
        const uint32_t cnt1 = (rows1 + 7U) & ~7U;
        DataCopy(AlphaUb(0U), downAlpha[static_cast<uint64_t>(first0)], cnt0);
        DataCopy(AlphaUb(1U), downAlpha[static_cast<uint64_t>(first1)], cnt1);
        DataCopy(ProbPairUb(0U), sortedProbsGm[static_cast<uint64_t>(bucketBase + first0)], cnt0);
        DataCopy(ProbPairUb(1U), sortedProbsGm[static_cast<uint64_t>(bucketBase + first1)], cnt1);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        const Nd2NzParams cp0{1U,
                              static_cast<uint16_t>(rows0),
                              static_cast<uint16_t>(kInner),
                              0U,
                              static_cast<uint16_t>(kInner),
                              static_cast<uint16_t>(mPhys0),
                              1U,
                              0U};
        const Nd2NzParams cp1{1U,
                              static_cast<uint16_t>(rows1),
                              static_cast<uint16_t>(kInner),
                              0U,
                              static_cast<uint16_t>(kInner),
                              static_cast<uint16_t>(mPhys1),
                              1U,
                              0U};
        DataCopy(WorkL1<int8_t>()[slot0 * kDownA1Bytes], downA8[static_cast<uint64_t>(first0) * kInner], cp0);
        DataCopy(WorkL1<int8_t>()[slot1 * kDownA1Bytes], downA8[static_cast<uint64_t>(first1) * kInner], cp1);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }

    __aicore__ __attribute__((noinline)) void CacheADownPaired(GlobalTensor<int8_t>& downA8,
                                                               GlobalTensor<float>& downAlpha,
                                                               GlobalTensor<float>& sortedProbsGm, uint32_t bucketBase,
                                                               uint32_t first0, uint32_t rows0, uint32_t mPhys0,
                                                               uint32_t slot0, uint32_t first1, uint32_t rows1,
                                                               uint32_t mPhys1, uint32_t slot1, bool prefetched)
    {
        if (!prefetched) {
            IssueDownAPairedSlots(downA8, downAlpha, sortedProbsGm, bucketBase, first0, rows0, mPhys0, slot0, first1,
                                  rows1, mPhys1, slot1);
        }
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        VF_CALL<ScaleDownAlphaToHalf>(reinterpret_cast<__ubuf__ float*>(AlphaUb(0U).GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ float*>(ProbPairUb(0U).GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ half*>(AlphaHalfUb().GetPhyAddr()));
        VF_CALL<ScaleDownAlphaToHalf>(reinterpret_cast<__ubuf__ float*>(AlphaUb(1U).GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ float*>(ProbPairUb(1U).GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ half*>(AlphaHalfUb()[kWaveRows64].GetPhyAddr()));
        PipeBarrier<PIPE_V>();
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        alphaUbBusy = true;
    }

    // ---- Bulk W4 Half-Phase DMA (256 KiB in 1-2 hardware descriptors, ZERO 32-slot scalar loops!) ----
    __aicore__ inline void QueueW4Half(GlobalTensor<uint8_t>& weights, WeightPhase phase, bool isUpper)
    {
        auto bl1 = BL1<uint8_t>();
        const uint32_t dstBase = isUpper ? 262144U : 0U;
        if (phase == WeightPhase::DownAll) {
            const uint32_t pStart = isUpper ? 2U : 0U;
            const DataCopyParams cp{static_cast<uint16_t>(kDownGroups), 512U, 1536U, 0U};
            DataCopy(bl1[dstBase], weights[static_cast<uint64_t>(pStart) * 16384ULL], cp);
            DataCopy(bl1[dstBase + 131072U], weights[static_cast<uint64_t>(pStart + 1U) * 16384ULL], cp);
        } else if (IsGateArmPhase(phase)) {
            const uint32_t armOff = (phase == WeightPhase::UpAll) ? 16384U : 0U;
            const uint64_t gOff = isUpper ? (16ULL * 32768ULL) : 0ULL;
            const DataCopyParams cp{16U, 512U, 512U, 0U};
            DataCopy(bl1[dstBase], weights[gOff + armOff], cp);
        } else {
            const uint32_t arm = isUpper ? 1U : 0U;
            const uint32_t tile = arm * 2U + ((phase == WeightPhase::GateUpHalf1) ? 1U : 0U);
            const DataCopyParams cp{static_cast<uint16_t>(kGateGroups), 256U, 768U, 0U};
            DataCopy(bl1[dstBase], weights[static_cast<uint64_t>(tile) * 8192ULL], cp);
        }
    }

    // ---- W3 Raw Lo2 (256 KiB -> BL1[0..256 KiB)) & Full Hi1 (128 KiB -> WorkL1[256..384 KiB)) ----
    static __aicore__ inline void GatePhaseTiles(WeightPhase phase, uint32_t& tileA, uint32_t& tileB)
    {
        if (phase == WeightPhase::GateUpHalf0) {
            tileA = 0U;
            tileB = 2U;
        } else if (phase == WeightPhase::GateUpHalf1) {
            tileA = 1U;
            tileB = 3U;
        } else if (phase == WeightPhase::GateAll) {
            tileA = 0U;
            tileB = 1U;
        } else {
            tileA = 2U;
            tileB = 3U;
        }
    }

    __aicore__ inline void QueueW3Lo2All(GlobalTensor<uint8_t>& lo2Gm, WeightPhase phase)
    {
        auto bl1 = BL1<uint8_t>();
        if (phase == WeightPhase::DownAll) {
            const DataCopyParams cp{static_cast<uint16_t>(kDownGroups), 256U, 768U, 0U};
#pragma unroll 4
            for (uint32_t p512 = 0U; p512 < 4U; ++p512) {
                DataCopy(bl1[p512 * 65536U], lo2Gm[static_cast<uint64_t>(p512) * 8192ULL], cp);
            }
        } else {
            uint32_t tileA = 0U;
            uint32_t tileB = 0U;
            GatePhaseTiles(phase, tileA, tileB);
            const DataCopyParams cp{static_cast<uint16_t>(kGateGroups), 128U, 384U, 0U};
            DataCopy(bl1[0U], lo2Gm[static_cast<uint64_t>(tileA) * kLo2TileBytes], cp);
            DataCopy(bl1[131072U], lo2Gm[static_cast<uint64_t>(tileB) * kLo2TileBytes], cp);
        }
    }

    __aicore__ inline void QueueW3Hi1Half(GlobalTensor<uint8_t>& hi1Gm, WeightPhase phase, bool upperTiles)
    {
        auto dst = W3Hi1L1();
        if (phase == WeightPhase::DownAll) {
            const DataCopyParams cp{static_cast<uint16_t>(kDownGroups), 128U, 384U, 0U};
            const uint32_t qStart = upperTiles ? 2U : 0U;
            DataCopy(dst[qStart * 32768U], hi1Gm[static_cast<uint64_t>(qStart) * 4096ULL], cp);
            DataCopy(dst[(qStart + 1U) * 32768U], hi1Gm[static_cast<uint64_t>(qStart + 1U) * 4096ULL], cp);
        } else {
            uint32_t tileA = 0U;
            uint32_t tileB = 0U;
            GatePhaseTiles(phase, tileA, tileB);
            const DataCopyParams cp{static_cast<uint16_t>(kGateGroups), 64U, 192U, 0U};
            if (upperTiles) {
                DataCopy(dst[65536U], hi1Gm[static_cast<uint64_t>(tileB) * kHi1TileBytes], cp);
            } else {
                DataCopy(dst[0U], hi1Gm[static_cast<uint64_t>(tileA) * kHi1TileBytes], cp);
            }
        }
    }

    __aicore__ inline void QueuePhaseScalesToSumUb(GlobalTensor<half>& scales, WeightPhase phase)
    {
        auto dstH16 = SumUb<half>();
        if (phase == WeightPhase::DownAll) {
            DataCopy(dstH16, scales, kDownScaleG64Elems);
        } else {
            uint32_t tileA = 0U;
            uint32_t tileB = 0U;
            GatePhaseTiles(phase, tileA, tileB);
            const DataCopyParams cp{static_cast<uint16_t>(kGateGroups), 16U, 48U, 0U};
            DataCopy(dstH16[0U], scales[static_cast<uint64_t>(tileA) * kTileN], cp);
            DataCopy(dstH16[8192U], scales[static_cast<uint64_t>(tileB) * kTileN], cp);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }

    template <bool IsW3>
    __aicore__ inline void BeginWeightPhaseHead(GlobalTensor<uint8_t>& w0Gm, GlobalTensor<uint8_t>& hi1Gm,
                                                GlobalTensor<half>& scales, WeightPhase phase, WeightLookAhead next)
    {
        QueuePhaseScalesToSumUb(scales, phase);
        if constexpr (!IsW3) {
            static_cast<void>(hi1Gm);
            if (!lower256Prefetched_) {
                QueueW4Half(w0Gm, phase, false);
            }
            lower256Prefetched_ = false;
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            bL1ReadyPending = true;
            bL1UpperReadyPending = false;
        } else {
            if (!lower256Prefetched_) {
                QueueW3Lo2All(w0Gm, phase);
            }
            lower256Prefetched_ = false;
            // Split W3 hi1 into upper 64K (s=32..63 -> ID6) then lower 64K (s=0..31 -> ID7 overlapped with unpack!)
            QueueW3Hi1Half(hi1Gm, phase, true);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            QueueW3Hi1Half(hi1Gm, phase, false);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
            bL1ReadyPending = false;
            bL1UpperReadyPending = false;
        }
        nextBank = next.bank;
        nextPhase = next.phase;
        nextIsW3 = next.isW3;
        nextPrefetchedThisPhase_ = false;
    }

    template <bool IsW3>
    __aicore__ inline void BeginWeightPhaseW4Upper(GlobalTensor<uint8_t>& w0Gm, WeightPhase phase)
    {
        if constexpr (!IsW3) {
            QueueW4Half(w0Gm, phase, true);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
            bL1UpperReadyPending = true;
        } else {
            static_cast<void>(w0Gm);
            static_cast<void>(phase);
        }
    }

    // 4-chunk ping-pong VDEQ FBUF encode (4 x 32 KiB into RawUb[0..32K) / [32..64K) -> FbufL1[128K])
    __aicore__ __attribute__((noinline)) void BeginWeightPhaseTailFbuf()
    {
        auto* sumH16 = reinterpret_cast<__ubuf__ half*>(SumUb<half>().GetPhyAddr());
        auto* rawU32_0 = reinterpret_cast<__ubuf__ uint32_t*>(RawUb<uint32_t>().GetPhyAddr());
        auto* rawU32_1 = rawU32_0 + 8192U;
        auto* rawU64_0 = reinterpret_cast<__ubuf__ uint64_t*>(RawUb<uint64_t>().GetPhyAddr());
        auto* rawU64_1 = rawU64_0 + 4096U;
        auto* fbufL1Ptr = reinterpret_cast<__cbuf__ uint64_t*>(FbufL1().GetPhyAddr());
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
#pragma unroll 4
        for (uint32_t c = 0U; c < 4U; ++c) {
            const uint32_t b = c & 1U;
            if (c >= 2U) {
                WaitEv01<PIPE_MTE3, PIPE_V>(b);
            }
            VF_CALL<EncodeVdeqFbufFromHalfVF>((b == 0U) ? rawU32_0 : rawU32_1, sumH16 + c * 4096U, 4096U);
            SetEv01<PIPE_V, PIPE_MTE3>(b);
            WaitEv01<PIPE_V, PIPE_MTE3>(b);
            CopyUbToL1(fbufL1Ptr + c * 4096U, (b == 0U) ? rawU64_0 : rawU64_1, 1U, 1024U, 0U, 0U);
            if (c + 2U < 4U) {
                SetEv01<PIPE_MTE3, PIPE_V>(b);
            }
        }
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
        fbufReadyPending = true;
        SyncEv0<PIPE_MTE3, PIPE_V>();
    }

    // Expand adjacent panels in descending order. Each group is read before its
    // 32 KiB result overwrites BL1, above all remaining packed panels.
    __aicore__ __attribute__((noinline)) void UnpackW3PhaseToBL1()
    {
        auto* bl1Base = reinterpret_cast<__cbuf__ uint8_t*>(BL1<uint8_t>().GetPhyAddr());
        auto* hi1Base = reinterpret_cast<__cbuf__ uint8_t*>(W3Hi1L1().GetPhyAddr());
        auto* sumBase = reinterpret_cast<__ubuf__ uint8_t*>(SumUb<uint8_t>().GetPhyAddr());
        auto* uSrc0 = sumBase;
        auto* uSrc1 = reinterpret_cast<__ubuf__ uint8_t*>(OvlUb<uint8_t>().GetPhyAddr());
        // The FBUF transfer has released both RawUb banks.
        auto* uDst0 = reinterpret_cast<__ubuf__ uint8_t*>(RawUb<uint8_t>().GetPhyAddr());
        auto* uDst1 = uDst0 + 4U * kS4TileBytes;

        // Ensure BeginWeightPhaseTailFbuf finished reading SumUb before CopyPanelFromL1Raw writes uSrc0/uSrc1!
        SyncEv0<PIPE_V, PIPE_MTE1>();

        // Event 6 covers lo2 and the upper 64 KiB of hi1. Wait for event 7 before reading panels 28 through 31.
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        CopyPanelFromL1Raw<4U>(uSrc0, bl1Base + 60U * kLo2TileBytes, hi1Base + 60U * kHi1TileBytes);
        SetEv01C<PIPE_MTE1, PIPE_V, 0U>();
        CopyPanelFromL1Raw<4U>(uSrc1, bl1Base + 56U * kLo2TileBytes, hi1Base + 56U * kHi1TileBytes);
        SetEv01C<PIPE_MTE1, PIPE_V, 1U>();
        WaitEv01C<PIPE_MTE1, PIPE_V, 0U>();
        UnpackPanelW3Raw<4U>(uDst0, uSrc0);
        SetEv01C<PIPE_V, PIPE_MTE1, 0U>();
        SetEv01C<PIPE_V, PIPE_MTE3, 0U>();

#pragma unroll 1
        for (uint32_t i = 0U; i < 16U; ++i) {
            const uint32_t s = 60U - 4U * i;
            const uint32_t cur = i & 1U;
            const uint32_t nxt = cur ^ 1U;
            auto* uDstCur = (cur == 0U) ? uDst0 : uDst1;
            auto* uDstNxt = (nxt == 0U) ? uDst0 : uDst1;
            auto* uSrcCur = (cur == 0U) ? uSrc0 : uSrc1;
            auto* uSrcNxt = (nxt == 0U) ? uSrc0 : uSrc1;

            WaitEv01<PIPE_V, PIPE_MTE3>(cur);
            StorePanelToL1Raw<4U>(bl1Base + s * kS4TileBytes, uDstCur);
            if (i + 2U < 16U) {
                SetEv01<PIPE_MTE3, PIPE_V>(cur);
            }

            if (i + 1U < 16U) {
                if (i >= 1U) {
                    WaitEv01<PIPE_MTE3, PIPE_V>(nxt);
                }
                WaitEv01<PIPE_MTE1, PIPE_V>(nxt);
                UnpackPanelW3Raw<4U>(uDstNxt, uSrcNxt);
                if (i + 3U < 16U) {
                    SetEv01<PIPE_V, PIPE_MTE1>(nxt);
                }
                SetEv01<PIPE_V, PIPE_MTE3>(nxt);
            }

            if (i + 2U < 16U) {
                const uint32_t s2 = 60U - 4U * (i + 2U);
                if (i == 6U) {
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
                }
                WaitEv01<PIPE_V, PIPE_MTE1>(cur);
                CopyPanelFromL1Raw<4U>(uSrcCur, bl1Base + s2 * kLo2TileBytes, hi1Base + s2 * kHi1TileBytes);
                SetEv01<PIPE_MTE1, PIPE_V>(cur);
            }
        }
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
    }

    template <bool IsW3>
    __aicore__ inline void BeginWeightPhaseTail()
    {
        BeginWeightPhaseTailFbuf();
        if constexpr (IsW3) {
            UnpackW3PhaseToBL1();
        }
    }

    template <bool IsW3>
    __aicore__ inline void BeginWeightPhase(GlobalTensor<uint8_t>& w0Gm, GlobalTensor<uint8_t>& hi1Gm,
                                            GlobalTensor<half>& scales, WeightPhase phase, WeightLookAhead next)
    {
        BeginWeightPhaseHead<IsW3>(w0Gm, hi1Gm, scales, phase, next);
        BeginWeightPhaseW4Upper<IsW3>(w0Gm, phase);
        BeginWeightPhaseTail<IsW3>();
    }

    // Unified cross-phase bulk prefetch triggered ONCE when BL1[0..256 KiB) is 100% dead:
    //   - W3 next: prefetches ALL 256 KiB of next phase's lo2 into BL1[0..256 KiB)!
    //   - W4 next: prefetches lower 256 KiB (slots 0..15) of next phase into BL1[0..256 KiB) in 1-2 bulk DMAs!
    __aicore__ inline void PrefetchNextLower256()
    {
        if ((nextBank == nullptr) || nextPrefetchedThisPhase_) {
            return;
        }
        nextPrefetchedThisPhase_ = true;
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        if (nextIsW3) {
            const uint64_t bytes = (nextPhase == WeightPhase::DownAll) ? kDownLo2Bytes : kGateLo2Bytes;
            auto nextLo2 = Tensor<uint8_t>(nextBank, bytes);
            QueueW3Lo2All(nextLo2, nextPhase);
        } else {
            const uint64_t bytes = (nextPhase == WeightPhase::DownAll) ? kDownW4Bytes : kGateW4Bytes;
            auto nextW4 = Tensor<uint8_t>(nextBank, bytes);
            QueueW4Half(nextW4, nextPhase, false);
        }
        lower256Prefetched_ = true;
    }

    __aicore__ inline void AdvanceResident()
    {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_FIX, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_MTE3, EVENT_ID1);
    }

    // ---- Cube Loaders (G=64: 2 NZ planes with dstGap=1; single 16-fractal 8 KiB B load) ----
    __aicore__ inline void LoadGateA0Slot(uint32_t aL0Slot, uint32_t aSlotBase, uint32_t aGroup, uint32_t aTileBytes)
    {
        auto aTile = AL0()[aL0Slot * kMaxATileBytes];
        auto src = WorkL1<int8_t>()[aSlotBase + aGroup * aTileBytes];
        const LoadData2DParams nz{0U, static_cast<uint8_t>(aTileBytes / 1024U), 1U, 0U, 1U, false, 0U};
        LoadData(aTile[0U], src[0U], nz);
        LoadData(aTile[512U], src[aTileBytes / 2U], nz);
    }

    __aicore__ inline void LoadGateB0Slot(uint32_t bL0Slot, uint32_t aGroup, bool isInterleaved, uint32_t armOrSubH)
    {
        const bool usesUpper = isInterleaved ? (aGroup >= 16U) : (armOrSubH != 0U);
        if (!usesUpper && bL1ReadyPending) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            bL1ReadyPending = false;
        } else if (usesUpper && bL1UpperReadyPending) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
            bL1UpperReadyPending = false;
        }
        const LoadData2DParams loadB16{0U, static_cast<uint8_t>(kFracsPerTile), 1U, 0U, 0U, false, 0U};
        const uint32_t bBase = isInterleaved ?
                                   (aGroup * kB1SlotBytes + armOrSubH * kS4TileBytes) :
                                   ((armOrSubH * 16U + (aGroup >> 1U)) * kB1SlotBytes + (aGroup & 1U) * kS4TileBytes);
        LoadData(BL0()[bL0Slot * kS4TileBytes], BL1<int8_t>()[bBase], loadB16);
    }

    __aicore__ inline void LoadMmadGroupGate(uint32_t idx, uint32_t aSlotBase, uint32_t aGroup, bool isInterleaved,
                                             uint32_t armOrSubH, uint32_t aTileBytes, bool waitPrevArm)
    {
        const uint32_t slot = idx & 1U;
        if ((idx >= 2U) || waitPrevArm) {
            WaitEv36<PIPE_M, PIPE_MTE1>(slot);
        }
        LoadGateA0Slot(slot, aSlotBase, aGroup, aTileBytes);
        LoadGateB0Slot(slot, aGroup, isInterleaved, armOrSubH);
        SetEv45<PIPE_MTE1, PIPE_M>(slot);
    }

    __aicore__ inline void LoadMmadGroupDownN256(uint32_t idx, uint32_t aGroup, uint32_t p512, uint32_t subH,
                                                 uint32_t aTileBytes, bool nativeNZ, bool reloadA = true)
    {
        if ((p512 < 2U) && bL1ReadyPending) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            bL1ReadyPending = false;
        } else if ((p512 >= 2U) && bL1UpperReadyPending) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
            bL1UpperReadyPending = false;
        }
        const LoadData2DParams loadA{0U, static_cast<uint8_t>(aTileBytes / 512U), 1U, 0U, 0U, false, 0U};
        const LoadData2DParams loadB16{0U, static_cast<uint8_t>(kFracsPerTile), 1U, 0U, 0U, false, 0U};
        const uint32_t bSlot = idx & 3U;
        const uint32_t bBase = (p512 * 8U + aGroup) * kB1SlotBytes + subH * kS4TileBytes;
        if (idx >= 4U) {
            WaitEv36<PIPE_M, PIPE_MTE1>(bSlot);
        }
        // ALL 8 G=64 Down A-groups fit in L0A (32 KiB <= 64 KiB) -> load ONCE during panel 0!
        if (reloadA && (idx < kDownGroups)) {
            auto aTile = AL0()[aGroup * kMaxATileBytes];
            auto src = WorkL1<int8_t>()[aGroup * aTileBytes];
            if (nativeNZ) {
                const LoadData2DParams nz{0U, static_cast<uint8_t>(aTileBytes / 1024U), 1U, 0U, 1U, false, 0U};
                LoadData(aTile[0U], src[0U], nz);
                LoadData(aTile[512U], src[aTileBytes / 2U], nz);
            } else {
                LoadData(aTile, src, loadA);
            }
        }
        LoadData(BL0()[bSlot * kS4TileBytes], BL1<int8_t>()[bBase], loadB16);
        SetEv45<PIPE_MTE1, PIPE_M>(idx & 1U);
    }

    __aicore__ inline void MmadGroupN256(uint32_t idx, uint32_t totalGroups, uint32_t mPhys, bool chainOut = false,
                                         bool chainIn = false, bool down = false)
    {
        const uint32_t cSlot = idx & 1U;
        WaitEv45<PIPE_MTE1, PIPE_M>(cSlot);
        if ((idx >= 2U) || chainIn) {
            WaitEv45<PIPE_FIX, PIPE_M>(cSlot);
        }
        auto c = CL0()[cSlot * kMaxTileElems];
        const uint32_t aSlot = down ? (idx & 7U) : cSlot;
        const uint32_t bSlot = down ? (idx & 3U) : cSlot;
        auto a = AL0()[aSlot * kMaxATileBytes];
        auto b = BL0()[bSlot * kS4TileBytes];
        MadS8S4Safe(reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a.GetPhyAddr()),
                    reinterpret_cast<__cb__ void*>(b.GetPhyAddr()), mPhys);
        if ((idx + (down ? 4U : 2U) < totalGroups) || chainOut) {
            SetEv36<PIPE_M, PIPE_MTE1>(bSlot);
        }
        SetEv45<PIPE_M, PIPE_FIX>(cSlot);
    }

    // Mode B (M_e <= 64) L1-direct Down A1 scatter: writes FRACTAL_ZZ directly into WorkL1[0..32 KiB)
    __aicore__ __attribute__((noinline)) void ScatterDownA1L1Range(LocalTensor<int8_t>& codeUb, uint32_t halfIdx,
                                                                   uint32_t mPhys, uint32_t mbStart, uint32_t mbEnd)
    {
        const uint32_t aTileBytes = mPhys * kGroupK;
        auto* srcBase = reinterpret_cast<__ubuf__ uint8_t*>(codeUb.GetPhyAddr());
        auto* dstBase = reinterpret_cast<__cbuf__ uint8_t*>(WorkL1<int8_t>().GetPhyAddr());
#pragma unroll 1
        for (uint32_t subG = 0U; subG < 4U; ++subG) {
            const uint32_t g = halfIdx * 4U + subG;
            for (uint32_t mb = mbStart; mb < mbEnd; ++mb) {
                for (uint32_t ks = 0U; ks < 2U; ++ks) {
                    const uint32_t srcOff = (mb * kMinWaveRows) * kInner + g * kGroupK + ks * 32U;
                    const uint32_t dstOff = g * aTileBytes + (mb * 2U + ks) * 512U;
                    copy_ubuf_to_cbuf(dstBase + dstOff, srcBase + srcOff, 0, static_cast<uint16_t>(kMinWaveRows), 1U,
                                      static_cast<uint16_t>(kInner / 32U - 1U), 0U);
                }
            }
        }
    }

    template <bool GateIsW3>
    __aicore__ __attribute__((noinline)) void RunGateOrUpArm(uint32_t live, uint32_t mPhys, uint32_t aSlotBase,
                                                             uint32_t alphaSlot, bool isInterleaved, uint32_t armOrSubH,
                                                             bool doFusedSwiglu, uint32_t gateSaveOffHalfs,
                                                             bool allowPrefetchReuse, bool chainOut, bool chainIn,
                                                             bool l1DirectDown, uint32_t halfIdx, uint32_t first,
                                                             GlobalTensor<int8_t>& downA8,
                                                             GlobalTensor<float>& downAlpha, bool waitFullA = false)
    {
        const uint32_t aTileBytes = mPhys * kGroupK;
        set_loop3_para(1);
        set_fpc((reinterpret_cast<uint64_t>(fbuf_) >> 7U) << 8U);
        constexpr uint32_t kGroups = kGateGroups; // 32
        const uint32_t elems = live * kTileN;
        constexpr uint16_t kFbufBursts = static_cast<uint16_t>(kTileN * sizeof(uint64_t) / 128U);
        auto sumHalf = SumUb<half>();
        auto rawHalf0 = RawUb<half>();
        auto rawHalf1 = RawUb<half>()[kMaxTileElems];
        auto* sumPtr = reinterpret_cast<__ubuf__ half*>(sumHalf.GetPhyAddr());
        auto* rawPtr0 = reinterpret_cast<__ubuf__ half*>(rawHalf0.GetPhyAddr());
        auto* rawPtr1 = reinterpret_cast<__ubuf__ half*>(rawHalf1.GetPhyAddr());
        auto* cPtr0 = reinterpret_cast<__cc__ int32_t*>(CL0().GetPhyAddr());
        auto* cPtr1 = reinterpret_cast<__cc__ int32_t*>(CL0()[kMaxTileElems].GetPhyAddr());
        auto* fbufL1Base = reinterpret_cast<__cbuf__ uint64_t*>(FbufL1().GetPhyAddr());
        auto* partialBank0 = reinterpret_cast<__cbuf__ half*>(WorkL1<half>()[kPartC0Bank0Halfs].GetPhyAddr());
        auto* partialBank1 = reinterpret_cast<__cbuf__ half*>(WorkL1<half>()[kPartC0Bank1Halfs].GetPhyAddr());
        auto* alphaPtr = reinterpret_cast<__ubuf__ half*>(AlphaHalfUb()[alphaSlot * kWaveRows64].GetPhyAddr());
        const bool splitM = doFusedSwiglu && (live > 16U);
        const uint32_t rows0 = splitM ? ((live >= 48U) ? 32U : 16U) : live;
        const uint32_t rows1 = live - rows0;
        const bool needDownA8Reload = doFusedSwiglu && (halfIdx != 0U) && !l1DirectDown;

        if (waitFullA) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        }
        LoadMmadGroupGate(0U, aSlotBase, 0U, isInterleaved, armOrSubH, aTileBytes, chainIn);
#pragma unroll 1
        for (uint32_t g = 0U; g < kGroups; ++g) {
            const uint32_t slot = g & 1U;
            if (g + 1U < kGroups) {
                LoadMmadGroupGate(g + 1U, aSlotBase, g + 1U, isInterleaved, armOrSubH, aTileBytes,
                                  chainIn && (g == 0U));
            }
            MmadGroupN256(g, kGroups, mPhys, chainOut, chainIn && (g < 2U));
            if (fbufReadyPending) {
                wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
                fbufReadyPending = false;
            }
            auto* fSrc = fbufL1Base + (armOrSubH * kGateGroups + g) * kTileN;
            PipeBarrier<PIPE_FIX>();
            copy_cbuf_to_fbuf(fbuf_, fSrc, 1, kFbufBursts, 0, 0);
            PipeBarrier<PIPE_FIX>();

            // Safe at g == 8: LoadMmadGroupGate(9) already issued -> groups 0..8 (>= 36 KiB) consumed!
            if ((g == 8U) && needDownA8Reload) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                DataCopy(WorkL1<int8_t>()[aSlotBase], downA8[static_cast<uint64_t>(first) * kInner], live * kInner);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
            }

            const uint32_t prefTrigG = isInterleaved ? 16U : (needDownA8Reload ? 9U : 0U);
            if (allowPrefetchReuse && (isInterleaved || (armOrSubH == 1U)) && (g == prefTrigG)) {
                PrefetchNextLower256();
            }

            // Overlapped deferred epilogue execution on idle PIPE_V during g = 0..6!
            if (deferredEpi_.active) {
                if (!deferredEpi_.isUp) {
                    if (g == 0U) {
                        RunDeferredGateEpi(deferredEpi_);
                        deferredEpi_.active = false;
                    }
                } else {
                    if (g == 0U) {
                        RunDeferredUpHalf0(deferredEpi_, downA8, downAlpha);
                        if (!deferredEpi_.splitM) {
                            deferredEpi_.active = false;
                        }
                    } else if ((g == 4U) && deferredEpi_.splitM) {
                        RunDeferredUpPriorLoad1(deferredEpi_);
                    } else if ((g == 6U) && deferredEpi_.splitM) {
                        RunDeferredUpHalf1(deferredEpi_, downA8, downAlpha);
                        deferredEpi_.active = false;
                    }
                }
            }

            if ((g == 22U) && doFusedSwiglu && l1DirectDown) {
                if (pendingModeBHiddenMte3_) {
                    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
                    pendingModeBHiddenMte3_ = false;
                }
                CopyL1ToUb(rawPtr0, reinterpret_cast<__cbuf__ half*>(WorkL1<half>()[gateSaveOffHalfs].GetPhyAddr()), 1U,
                           static_cast<uint16_t>(elems >> 4U), 0U, 0U);
                if (halfIdx != 0U) {
                    CopyL1ToUb(reinterpret_cast<__ubuf__ half*>(OvlUb<half>().GetPhyAddr()),
                               reinterpret_cast<__cbuf__ half*>(WorkL1<half>()[kSavedHiddenHalfs].GetPhyAddr()), 1U,
                               static_cast<uint16_t>(rows0 << 4U), 0U, 0U);
                }
                set_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);
            } else if ((g == 26U) && needDownA8Reload) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
                CopyL1ToUb(reinterpret_cast<__ubuf__ half*>(OvlUb<half>().GetPhyAddr()),
                           reinterpret_cast<__cbuf__ half*>(WorkL1<half>()[aSlotBase / sizeof(half)].GetPhyAddr()), 1U,
                           static_cast<uint16_t>(rows0 << 4U), 0U, 0U);
                set_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);
            }

            WaitEv45<PIPE_M, PIPE_FIX>(slot);
            auto* cSrc = (slot == 0U) ? cPtr0 : cPtr1;
            if (g < kGroups - 1U) {
                FixAccumGroupToL1<kWaveRows64>(partialBank0, partialBank1, cSrc, g, mPhys);
                if ((g + 2U < kGroups) || chainOut) {
                    SetEv45<PIPE_FIX, PIPE_M>(slot);
                }
            } else {
                if (chainIn) {
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                }
                if (splitM) {
                    FixAccumFinalToUb<kWaveRows64>(sumPtr, partialBank0, partialBank1, cSrc, g, rows0, mPhys, 0U);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                    FixAccumFinalToUb<kWaveRows64>(sumPtr + rows0 * kTileN, partialBank0, partialBank1, cSrc, g, rows1,
                                                   mPhys, rows0);
                    if (chainOut) {
                        SetEv45<PIPE_FIX, PIPE_M>(slot);
                    }
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                } else {
                    FixAccumFinalToUb<kWaveRows64>(sumPtr, partialBank0, partialBank1, cSrc, g, live, mPhys, 0U);
                    if (chainOut) {
                        SetEv45<PIPE_FIX, PIPE_M>(slot);
                    }
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                }
            }
        }

        if (chainOut) {
            deferredEpi_ = DeferredHeadEpi{true,  doFusedSwiglu, l1DirectDown,     splitM,  live,  mPhys,    rows0,
                                           rows1, alphaSlot,     gateSaveOffHalfs, halfIdx, first, aSlotBase};
            return;
        }
        DataCopyEnhancedParams l1Layout{};
        l1Layout.blockMode = BlockMode::BLOCK_MODE_VECTOR;
        if (!doFusedSwiglu) {
            if (alphaM2Pending_) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
                alphaM2Pending_ = false;
            }
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
            if (!l1DirectDown) {
                VF_CALL<ScaleExitFP16N256>(sumPtr, alphaPtr, rawPtr1, live);
            } else {
                if (pendingGateSaveMte3_) {
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    pendingGateSaveMte3_ = false;
                }
                VF_CALL<ScaleExitFP16N256>(sumPtr, alphaPtr, rawPtr0, live);
                const DataCopyParams saveCp{1U, static_cast<uint16_t>(elems / 16U), 0U, 0U};
                SyncEv0<PIPE_V, PIPE_MTE3>();
                DataCopy(WorkL1<half>()[gateSaveOffHalfs], rawHalf0, saveCp, l1Layout);
                SyncEv0<PIPE_MTE3, PIPE_MTE1>();
                SyncEv0<PIPE_MTE3, PIPE_MTE2>();
                SyncEv0<PIPE_MTE3, PIPE_V>();
            }
        } else {
            auto codeUb = RawUb<int8_t>();
            auto previous = OvlUb<half>();
            auto scaleUb = DownAlphaUb();
            auto* scalePtr = reinterpret_cast<__ubuf__ float*>(scaleUb.GetPhyAddr());
            auto* prevPtr = reinterpret_cast<__ubuf__ half*>(previous.GetPhyAddr());
            const uint32_t numHalves = splitM ? 2U : 1U;
            if (pendingUpMte3_) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                pendingUpMte3_ = false;
            }
            if (l1DirectDown || (halfIdx != 0U)) {
                wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);
            }
#pragma unroll 1
            for (uint32_t h = 0U; h < numHalves; ++h) {
                const bool last = (h + 1U == numHalves);
                const uint32_t off = (h != 0U) ? rows0 : 0U;
                const uint32_t count = (h != 0U) ? rows1 : rows0;
                if ((halfIdx != 0U) && (h > 0U)) {
                    wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
                }
                if (h == 0U) {
                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                } else {
                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                }
                auto* codes = rawPtr0 + off * kTileN;
                auto* gate = l1DirectDown ? codes : (rawPtr1 + off * kTileN);
                ExecUpSwigluHalf(halfIdx != 0U, sumPtr + off * kTileN, gate, alphaPtr + off, prevPtr, scalePtr + off,
                                 count, codes);
                if ((halfIdx != 0U) && !last) {
                    const uint32_t saved = l1DirectDown ? kSavedHiddenHalfs : (aSlotBase / sizeof(half));
                    set_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
                    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
                    DataCopy(previous, WorkL1<half>()[saved + rows0 * kTileN], rows1 * kTileN);
                    set_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
                }
                if (last && (halfIdx != 0U) && l1DirectDown && (live < mPhys)) {
                    Duplicate(codeUb[live * kInner], static_cast<int8_t>(0), (mPhys - live) * kInner);
                    PipeBarrier<PIPE_V>();
                }
                SyncEv0<PIPE_V, PIPE_MTE3>();
                if (halfIdx == 0U) {
                    if (l1DirectDown) {
                        const DataCopyParams cp{1U, static_cast<uint16_t>(count * kInner / 32U), 0U, 0U};
                        DataCopy(WorkL1<half>()[kSavedHiddenHalfs + off * kTileN], rawHalf0[off * kTileN], cp,
                                 l1Layout);
                    } else {
                        DataCopy(downA8[static_cast<uint64_t>(first + off) * kInner], codeUb[off * kInner],
                                 count * kInner);
                    }
                } else if (l1DirectDown) {
                    const uint32_t end = (last ? mPhys : (off + count)) / kMinWaveRows;
                    ScatterDownA1L1Range(codeUb, 0U, mPhys, off / kMinWaveRows, end);
                    ScatterDownA1L1Range(codeUb, 1U, mPhys, off / kMinWaveRows, end);
                } else {
                    DataCopy(downA8[static_cast<uint64_t>(first + off) * kInner], codeUb[off * kInner], count * kInner);
                    if (last) {
                        DataCopy(downAlpha[static_cast<uint64_t>(first)], scaleUb, (live + 7U) & ~7U);
                    }
                }
            }
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            SyncEv0<PIPE_MTE3, PIPE_FIX>();
            SyncEv0<PIPE_V, PIPE_MTE2>();
        }
    }

    // V3.6 Paired 2-Cohort Gate/Up Arm: direct GM->OvlUb downA8 (0 L1 bounce!), K_lo/K_hi overlapped GateA1 on BOTH
    //   H0 & H1, SumUb0/SumUb1 ping-pong c0/c1 exit, MTE2->V sortedAlpha (0 PIPE_S stall), & 100% deferred c1!
    __aicore__ __attribute__((noinline)) void RunGateOrUpArmPaired(
        uint32_t rows0, uint32_t mPhys0, uint32_t first0, uint32_t rows1, uint32_t mPhys1, uint32_t first1,
        uint32_t arm, bool allowPrefetchReuse, uint32_t halfIdx, GlobalTensor<int8_t>& downA8,
        GlobalTensor<float>& downAlpha, GlobalTensor<half>& sortedAlphaGm, uint32_t bucketBase, bool waitSplitA,
        bool loadAlphaOnArm0, bool prefetchNextGateA, bool canDeferC1, GlobalTensor<int8_t>& packedAGm,
        const uint32_t* nextTok0, uint32_t nextR0, uint32_t nextM0, const uint32_t* nextTok1, uint32_t nextR1,
        uint32_t nextM1)
    {
        const uint32_t aTile0 = mPhys0 * kGroupK;
        const uint32_t aTile1 = mPhys1 * kGroupK;
        set_loop3_para(1);
        set_fpc((reinterpret_cast<uint64_t>(fbuf_) >> 7U) << 8U);
        constexpr uint32_t kGroups = kGateGroups; // 32
        constexpr uint16_t kFbufBursts = static_cast<uint16_t>(kTileN * sizeof(uint64_t) / 128U);
        auto sumHalf = SumUb<half>();
        auto rawHalf0 = RawUb<half>();
        auto rawHalf1 = RawUb<half>()[kMaxTileElems];
        auto* sumPtr = reinterpret_cast<__ubuf__ half*>(sumHalf.GetPhyAddr());
        auto* rawPtr0 = reinterpret_cast<__ubuf__ half*>(rawHalf0.GetPhyAddr());
        auto* rawPtr1 = reinterpret_cast<__ubuf__ half*>(rawHalf1.GetPhyAddr());
        auto* cPtr0 = reinterpret_cast<__cc__ int32_t*>(CL0().GetPhyAddr());
        auto* cPtr1 = reinterpret_cast<__cc__ int32_t*>(CL0()[kMaxTileElems].GetPhyAddr());
        auto* fbufL1Base = reinterpret_cast<__cbuf__ uint64_t*>(FbufL1().GetPhyAddr());
        auto* partC0_0 = reinterpret_cast<__cbuf__ half*>(WorkL1<half>()[kPartC0Bank0Halfs].GetPhyAddr());
        auto* partC0_1 = reinterpret_cast<__cbuf__ half*>(WorkL1<half>()[kPartC0Bank1Halfs].GetPhyAddr());
        auto* partC1_0 = reinterpret_cast<__cbuf__ half*>(WorkL1<half>()[kPartC1Bank0Halfs].GetPhyAddr());
        auto* partC1_1 = reinterpret_cast<__cbuf__ half*>(WorkL1<half>()[kPartC1Bank1Halfs].GetPhyAddr());
        auto* alphaPtr0 = reinterpret_cast<__ubuf__ half*>(AlphaHalfUb()[0U].GetPhyAddr());
        auto* alphaPtr1 = reinterpret_cast<__ubuf__ half*>(AlphaHalfUb()[kWaveRows64].GetPhyAddr());
        const bool doSwiglu = (arm == 1U);
        const bool needDownA8Reload = doSwiglu && (halfIdx != 0U);
        const bool c0Split = (rows0 > 32U);
        const uint32_t c0R0 = c0Split ? 32U : rows0;
        const uint32_t c0R1 = rows0 - c0R0;
        const bool c1Split = (rows1 > 32U);
        const uint32_t c1R0 = c1Split ? 32U : rows1;
        const uint32_t c1R1 = rows1 - c1R0;
        const bool canEarlyC1Lo = (nextM1 <= mPhys1);

        if (waitSplitA) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        }
        if (doSwiglu) {
            WaitEv36<PIPE_M, PIPE_MTE1>(0U);
        }
        LoadGateA0Slot(0U, 0U, 0U, aTile0);
        LoadGateB0Slot(0U, 0U, false, arm);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        if (waitSplitA) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        }
        LoadGateA0Slot(2U, kGateA1SlotBytes, 0U, aTile1);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

#pragma unroll 1
        for (uint32_t g = 0U; g < kGroups; ++g) {
            const uint32_t slot = g & 1U;
            const uint32_t nSlot = slot ^ 1U;
            if (g + 1U < kGroups) {
                if (waitSplitA && (g == 15U)) {
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
                }
                if ((g >= 1U) || doSwiglu) {
                    WaitEv36<PIPE_M, PIPE_MTE1>(nSlot);
                }
                LoadGateA0Slot(nSlot, 0U, g + 1U, aTile0);
                LoadGateB0Slot(nSlot, g + 1U, false, arm);
                SetEv01<PIPE_MTE1, PIPE_M>(nSlot);
                if (waitSplitA && (g == 15U)) {
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
                }
                LoadGateA0Slot(2U + nSlot, kGateA1SlotBytes, g + 1U, aTile1);
                SetEv23<PIPE_MTE1, PIPE_M>(nSlot);
            }

            // V3.6: No WorkL1 downA8 conflict -> fire K_lo (g=0..15) at g==16 on H0 & H1 (hidden behind g=16..31).
            if (doSwiglu && prefetchNextGateA && (g == 16U)) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                if (canEarlyC1Lo) {
                    IssueGateAKHalfPaired(packedAGm, nextTok0, nextR0, nextM0, nextTok1, nextR1, nextM1, 0U);
                } else {
                    IssueGateAHalfOne(packedAGm, nextTok0, nextR0, nextM0, 0U, 0U);
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
                }
            }
            if (doSwiglu && (halfIdx == 0U) && prefetchNextGateA && (g == 30U)) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                if (!canEarlyC1Lo) {
                    IssueGateAHalfOne(packedAGm, nextTok1, nextR1, nextM1, kGateA1SlotBytes, 0U);
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
                }
                IssueGateAKHalfPaired(packedAGm, nextTok0, nextR0, nextM0, nextTok1, nextR1, nextM1, 1U);
            }

            // Cube c0(g) -> CL0[0]
            WaitEv01<PIPE_MTE1, PIPE_M>(slot);
            if ((g >= 1U) || doSwiglu) {
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
            }
            MadS8S4Safe(cPtr0, reinterpret_cast<__ca__ int8_t*>(AL0()[slot * kMaxATileBytes].GetPhyAddr()),
                        reinterpret_cast<__cb__ void*>(BL0()[slot * kS4TileBytes].GetPhyAddr()), mPhys0);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID4);

            // Cube c1(g) -> CL0[1] (reuses BL0[slot]!)
            WaitEv23<PIPE_MTE1, PIPE_M>(slot);
            if ((g >= 1U) || doSwiglu) {
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
            }
            MadS8S4Safe(cPtr1, reinterpret_cast<__ca__ int8_t*>(AL0()[(2U + slot) * kMaxATileBytes].GetPhyAddr()),
                        reinterpret_cast<__cb__ void*>(BL0()[slot * kS4TileBytes].GetPhyAddr()), mPhys1);
            if ((g + 2U < kGroups) || !doSwiglu) {
                SetEv36<PIPE_M, PIPE_MTE1>(slot);
            }
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID5);

            // Single shared FBUF load for BOTH c0 and c1!
            if (fbufReadyPending) {
                wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
                fbufReadyPending = false;
            }
            auto* fSrc = fbufL1Base + (arm * kGateGroups + g) * kTileN;
            PipeBarrier<PIPE_FIX>();
            copy_cbuf_to_fbuf(fbuf_, fSrc, 1, kFbufBursts, 0, 0);
            PipeBarrier<PIPE_FIX>();

            // Overlapped deferred c1 SwiGLU+MTE3 from previous pair + MTE2->V alpha load at Arm 0 g == 0!
            if (!doSwiglu && (g == 0U)) {
                if (deferredPairedC1_.active) {
                    RunDeferredPairedC1(deferredPairedC1_, downA8, downAlpha);
                    deferredPairedC1_.active = false;
                }
                if (loadAlphaOnArm0) {
                    IssueAlphaPairToUb(sortedAlphaGm, bucketBase, first0, rows0, first1, rows1);
                }
            }

            // Overlapped Gate scaling for BOTH c0 and c1 in-place inside RawUb0 / RawUb1 during Arm 1 g == 0!
            if (doSwiglu && (g == 0U)) {
                if (alphaM2Pending_) {
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
                    alphaM2Pending_ = false;
                }
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                VF_CALL<ScaleExitFP16N256>(rawPtr0, alphaPtr0, rawPtr0, rows0);
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                VF_CALL<ScaleExitFP16N256>(rawPtr1, alphaPtr1, rawPtr1, rows1);
            }

            // No WorkL1 downA8 reload -> next-phase lower 256K weight prefetch fires at g == 0 on BOTH H0 & H1!
            if (allowPrefetchReuse && doSwiglu && (g == 0U)) {
                PrefetchNextLower256();
            }

            // Direct GM -> OvlUb preload of c0R0 downA8 at g == 26 (ZERO WorkL1 / MTE1 bounce!)
            if ((g == 26U) && needDownA8Reload) {
                if (pendingDeferredOvlVToMte2_) {
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                    pendingDeferredOvlVToMte2_ = false;
                }
                DataCopy(OvlUb<int8_t>(), downA8[static_cast<uint64_t>(first0) * kInner], c0R0 * kInner);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
            }

            if (g < kGroups - 1U) {
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
                FixAccumGroupToL1<kWaveRows64>(partC0_0, partC0_1, cPtr0, g, mPhys0);
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
                FixAccumGroupToL1<kWaveRows64>(partC1_0, partC1_1, cPtr1, g, mPhys1);
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
            } else if (!doSwiglu) {
                // Arm 0 final exit: wait deferred MTE3 if active, then c0 -> RawUb0, c1 -> RawUb1!
                if (pendingPairedUpMte3_) {
                    wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
                    pendingPairedUpMte3_ = false;
                }
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
                FixAccumFinalToUb<kWaveRows64>(rawPtr0, partC0_0, partC0_1, cPtr0, g, rows0, mPhys0, 0U);
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
                FixAccumFinalToUb<kWaveRows64>(rawPtr1, partC1_0, partC1_1, cPtr1, g, rows1, mPhys1, 0U);
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
                set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
            } else {
                // Arm 1 final exit: SumUb0/SumUb1 ping-pong overlaps c1R0 FIX behind c0R1 V + 100% deferred c1!
                auto codeUb0 = RawUb<int8_t>();
                auto codeUb1 = RawUb<int8_t>()[kRawBankBytes];
                auto previous = OvlUb<half>();
                auto scaleUb = DownAlphaUb();
                auto* scalePtr = reinterpret_cast<__ubuf__ float*>(scaleUb.GetPhyAddr());
                auto* prevPtr = reinterpret_cast<__ubuf__ half*>(previous.GetPhyAddr());

                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
                if (c0Split) {
                    FixAccumFinalToUb<kWaveRows64>(sumPtr, partC0_0, partC0_1, cPtr0, g, c0R0, mPhys0, 0U);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                    FixAccumFinalToUb<kWaveRows64>(sumPtr + c0R0 * kTileN, partC0_0, partC0_1, cPtr0, g, c0R1, mPhys0,
                                                   c0R0);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                } else {
                    FixAccumFinalToUb<kWaveRows64>(sumPtr, partC0_0, partC0_1, cPtr0, g, rows0, mPhys0, 0U);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                }

                if (halfIdx != 0U) {
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                }
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                ExecUpSwigluHalf(halfIdx != 0U, sumPtr, rawPtr0, alphaPtr0, prevPtr, scalePtr, c0R0, rawPtr0);
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                if (c0Split) {
                    if (halfIdx != 0U) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                        DataCopy(OvlUb<int8_t>(), downA8[static_cast<uint64_t>(first0 + c0R0) * kInner], c0R1 * kInner);
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                        if (prefetchNextGateA) {
                            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                            if (!canEarlyC1Lo) {
                                IssueGateAHalfOne(packedAGm, nextTok1, nextR1, nextM1, kGateA1SlotBytes, 0U);
                                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
                            }
                            IssueGateAKHalfPaired(packedAGm, nextTok0, nextR0, nextM0, nextTok1, nextR1, nextM1, 1U);
                        }
                    }
                    SyncEv0<PIPE_V, PIPE_MTE3>();
                    DataCopy(downA8[static_cast<uint64_t>(first0) * kInner], codeUb0, c0R0 * kInner);

                    // Overlap c1R0 FIX exit to freed SumUb0 behind c0R1 Vector SwiGLU on SumUb1!
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
                    FixAccumFinalToUb<kWaveRows64>(sumPtr, partC1_0, partC1_1, cPtr1, g, c1R0, mPhys1, 0U);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);

                    if (halfIdx != 0U) {
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                    }
                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                    ExecUpSwigluHalf(halfIdx != 0U, sumPtr + c0R0 * kTileN, rawPtr0 + c0R0 * kTileN, alphaPtr0 + c0R0,
                                     prevPtr, scalePtr + c0R0, c0R1, rawPtr0 + c0R0 * kTileN);
                    if (c1Split) {
                        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    }
                    if (halfIdx != 0U) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                        pendingDeferredOvlVToMte2_ = true;
                    }
                    SyncEv0<PIPE_V, PIPE_MTE3>();
                    DataCopy(downA8[static_cast<uint64_t>(first0 + c0R0) * kInner], codeUb0[c0R0 * kInner],
                             c0R1 * kInner);
                    if (halfIdx != 0U) {
                        DataCopy(downAlpha[static_cast<uint64_t>(first0)], scaleUb, (rows0 + 7U) & ~7U);
                        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    }
                    if (c1Split) {
                        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                        FixAccumFinalToUb<kWaveRows64>(sumPtr + c1R0 * kTileN, partC1_0, partC1_1, cPtr1, g, c1R1,
                                                       mPhys1, c1R0);
                        set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                    }
                } else {
                    if (halfIdx != 0U) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                        pendingDeferredOvlVToMte2_ = true;
                        if (prefetchNextGateA) {
                            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                            if (!canEarlyC1Lo) {
                                IssueGateAHalfOne(packedAGm, nextTok1, nextR1, nextM1, kGateA1SlotBytes, 0U);
                                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
                            }
                            IssueGateAKHalfPaired(packedAGm, nextTok0, nextR0, nextM0, nextTok1, nextR1, nextM1, 1U);
                        }
                    }
                    SyncEv0<PIPE_V, PIPE_MTE3>();
                    DataCopy(downA8[static_cast<uint64_t>(first0) * kInner], codeUb0, rows0 * kInner);
                    if (halfIdx != 0U) {
                        DataCopy(downAlpha[static_cast<uint64_t>(first0)], scaleUb, (rows0 + 7U) & ~7U);
                        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    }
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
                    if (c1Split) {
                        FixAccumFinalToUb<kWaveRows64>(sumPtr, partC1_0, partC1_1, cPtr1, g, c1R0, mPhys1, 0U);
                        set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                        FixAccumFinalToUb<kWaveRows64>(sumPtr + c1R0 * kTileN, partC1_0, partC1_1, cPtr1, g, c1R1,
                                                       mPhys1, c1R0);
                        set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                    } else {
                        FixAccumFinalToUb<kWaveRows64>(sumPtr, partC1_0, partC1_1, cPtr1, g, rows1, mPhys1, 0U);
                        set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                    }
                }

                // 100% of c1 deferred on BOTH H0 & H1 when another pair follows!
                if (canDeferC1) {
                    deferredPairedC1_ = DeferredPairedC1{true, halfIdx != 0U, c1Split, rows1, c1R0, c1R1, first1};
                    set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                    return;
                }

                if (halfIdx != 0U) {
                    if (pendingDeferredOvlVToMte2_) {
                        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                        pendingDeferredOvlVToMte2_ = false;
                    }
                    DataCopy(OvlUb<int8_t>(), downA8[static_cast<uint64_t>(first1) * kInner], c1R0 * kInner);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                }
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                ExecUpSwigluHalf(halfIdx != 0U, sumPtr, rawPtr1, alphaPtr1, prevPtr, scalePtr, c1R0, rawPtr1);
                if (c1Split) {
                    if (halfIdx != 0U) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                        DataCopy(OvlUb<int8_t>(), downA8[static_cast<uint64_t>(first1 + c1R0) * kInner], c1R1 * kInner);
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                    }
                    SyncEv0<PIPE_V, PIPE_MTE3>();
                    DataCopy(downA8[static_cast<uint64_t>(first1) * kInner], codeUb1, c1R0 * kInner);
                    if (halfIdx != 0U) {
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
                    }
                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                    ExecUpSwigluHalf(halfIdx != 0U, sumPtr + c1R0 * kTileN, rawPtr1 + c1R0 * kTileN, alphaPtr1 + c1R0,
                                     prevPtr, scalePtr + c1R0, c1R1, rawPtr1 + c1R0 * kTileN);
                    SyncEv0<PIPE_V, PIPE_MTE3>();
                    DataCopy(downA8[static_cast<uint64_t>(first1 + c1R0) * kInner], codeUb1[c1R0 * kInner],
                             c1R1 * kInner);
                    if (halfIdx != 0U) {
                        DataCopy(downAlpha[static_cast<uint64_t>(first1)], scaleUb, (rows1 + 7U) & ~7U);
                    }
                } else {
                    SyncEv0<PIPE_V, PIPE_MTE3>();
                    DataCopy(downA8[static_cast<uint64_t>(first1) * kInner], codeUb1, rows1 * kInner);
                    if (halfIdx != 0U) {
                        DataCopy(downAlpha[static_cast<uint64_t>(first1)], scaleUb, (rows1 + 7U) & ~7U);
                    }
                }
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
                SyncEv0<PIPE_MTE3, PIPE_FIX>();
                SyncEv0<PIPE_V, PIPE_FIX>();
                SyncEv0<PIPE_V, PIPE_MTE2>();
                SyncEv0<PIPE_MTE1, PIPE_MTE2>();
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
            }
        }
    }

    template <bool GateIsW3, bool DownIsW3>
    __aicore__ inline void ProjectGateUpSwiglu(GlobalTensor<int8_t>& preparedA, GlobalTensor<half>& sortedAlphaGm,
                                               GlobalTensor<uint8_t>& gateW0, GlobalTensor<uint8_t>& gateHi1,
                                               GlobalTensor<half>& gateFactors, GM_ADDR gateW0Addr, GM_ADDR downW0Addr,
                                               GlobalTensor<uint16_t>& routeTokensGm, uint32_t bucketBase,
                                               uint32_t live, bool useL1Direct, uint32_t* l1DirectTokensOut,
                                               GlobalTensor<int8_t>& downA8, GlobalTensor<float>& downAlpha)
    {
        if (useL1Direct) {
            const uint32_t mPhys = WaveMPhys(live);
#pragma unroll 1
            for (uint32_t armPhase = 0U; armPhase < 2U; ++armPhase) {
                const WeightPhase curP = (armPhase == 0U) ? WeightPhase::GateAll : WeightPhase::UpAll;
                const WeightLookAhead nextW = (armPhase == 0U) ?
                                                  WeightLookAhead{gateW0Addr, WeightPhase::UpAll, GateIsW3} :
                                                  WeightLookAhead{downW0Addr, WeightPhase::DownAll, DownIsW3};
                if (armPhase == 0U) {
                    LoadWaveTokens(routeTokensGm, bucketBase, live, 0U, live, l1DirectTokensOut);
                    BeginWeightPhaseHead<GateIsW3>(gateW0, gateHi1, gateFactors, curP, nextW);
                    IssueFullGateAOnly(preparedA, l1DirectTokensOut, live, mPhys, kModeBGateA1OffBytes);
                    IssueAlphaSingleToUb(sortedAlphaGm, bucketBase, 0U, live, 0U);
                    BeginWeightPhaseW4Upper<GateIsW3>(gateW0, curP);
                    BeginWeightPhaseTail<GateIsW3>();
                } else {
                    BeginWeightPhase<GateIsW3>(gateW0, gateHi1, gateFactors, curP, nextW);
                }
#pragma unroll 1
                for (uint32_t subH = 0U; subH < 2U; ++subH) {
                    const uint32_t saveOff = (subH == 0U) ? kModeBGateSaveH0Halfs : kModeBGateSaveH1Halfs;
                    RunGateOrUpArm<GateIsW3>(live, mPhys, kModeBGateA1OffBytes, 0U, !GateIsW3, subH, armPhase == 1U,
                                             saveOff, subH == 1U, subH == 0U, subH == 1U, true, subH, 0U, downA8,
                                             downAlpha, (armPhase == 0U) && (subH == 0U));
                }
                AdvanceResident();
            }
            return;
        }

        // Mode A (live > 64): V3.5 ZERO MTE2->S stalls + un-split 2048 B cohort GateA1 overlap + deferred c1!
        constexpr uint32_t cohortMax = 64U;
        const uint32_t numCohorts = (live + cohortMax - 1U) / cohortMax;
        const uint32_t numPairs = numCohorts >> 1U;
        const bool hasLone = (numCohorts & 1U) != 0U;
        uint32_t tok0Buf[2][kWaveRows64];
        uint32_t tok1Buf[2][kWaveRows64];

        const uint32_t loneC = numCohorts - 1U;
        const uint32_t loneFirst = loneC * cohortMax;
        const uint32_t loneRows = live - loneFirst;
        const uint32_t loneMPhys = WaveMPhys(loneRows);
        const uint32_t initPair = numPairs - 1U;
        const uint32_t initFirst0 = (2U * initPair) * cohortMax;
        const uint32_t initRows0 = cohortMax;
        const uint32_t initFirst1 = initFirst0 + cohortMax;
        const uint32_t initRows1 = (live - initFirst1 < cohortMax) ? (live - initFirst1) : cohortMax;
        const uint32_t initMPhys1 = WaveMPhys(initRows1);

        if (hasLone) {
            LoadWaveTokens(routeTokensGm, bucketBase, live, loneFirst, loneRows, tok0Buf[0]);
        } else {
            LoadWaveTokens(routeTokensGm, bucketBase, live, initFirst0, initRows0, tok0Buf[0]);
            LoadWaveTokens(routeTokensGm, bucketBase, live, initFirst1, initRows1, tok1Buf[0]);
        }

#pragma unroll 1
        for (uint32_t halfIdx = 0U; halfIdx < 2U; ++halfIdx) {
            const WeightPhase curPhase = (halfIdx == 0U) ? WeightPhase::GateUpHalf0 : WeightPhase::GateUpHalf1;
            const WeightLookAhead nextW = (halfIdx == 0U) ?
                                              WeightLookAhead{gateW0Addr, WeightPhase::GateUpHalf1, GateIsW3} :
                                              WeightLookAhead{downW0Addr, WeightPhase::DownAll, DownIsW3};
            BeginWeightPhaseHead<GateIsW3>(gateW0, gateHi1, gateFactors, curPhase, nextW);
            bool initAPending = false;
            if (halfIdx == 0U) {
                if (hasLone) {
                    IssueFullGateAOnly(preparedA, tok0Buf[0], loneRows, loneMPhys, 0U);
                    IssueAlphaSingleToUb(sortedAlphaGm, bucketBase, loneFirst, loneRows, 0U);
                } else {
                    IssueGateAKHalfPaired(preparedA, tok0Buf[0], initRows0, cohortMax, tok1Buf[0], initRows1,
                                          initMPhys1, 0U);
                    IssueAlphaPairToUb(sortedAlphaGm, bucketBase, initFirst0, initRows0, initFirst1, initRows1);
                    IssueGateAKHalfPaired(preparedA, tok0Buf[0], initRows0, cohortMax, tok1Buf[0], initRows1,
                                          initMPhys1, 1U);
                }
                initAPending = true;
            }
            BeginWeightPhaseW4Upper<GateIsW3>(gateW0, curPhase);
            BeginWeightPhaseTail<GateIsW3>();

            if ((halfIdx == 0U) && hasLone) {
                RunGateOrUpArm<GateIsW3>(loneRows, loneMPhys, 0U, 0U, false, 0U, false, kPartC0Bank0Halfs, false, true,
                                         false, false, 0U, loneFirst, downA8, downAlpha, initAPending);
                initAPending = false;
                RunGateOrUpArm<GateIsW3>(loneRows, loneMPhys, 0U, 0U, false, 1U, true, kPartC0Bank0Halfs, false, false,
                                         true, false, 0U, loneFirst, downA8, downAlpha, false);
                SyncEv0<PIPE_MTE1, PIPE_MTE2>();
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
            }

            bool prevPrefetchedA = false;
#pragma unroll 1
            for (uint32_t pStep = 0U; pStep < numPairs; ++pStep) {
                const uint32_t curB = pStep & 1U;
                const uint32_t nxtB = curB ^ 1U;
                const uint32_t p = (halfIdx == 0U) ? (numPairs - 1U - pStep) : pStep;
                const uint32_t c0 = 2U * p;
                const uint32_t f0 = c0 * cohortMax;
                const uint32_t r0 = cohortMax;
                const uint32_t m0 = cohortMax;
                const uint32_t f1 = f0 + cohortMax;
                const uint32_t r1 = (live - f1 < cohortMax) ? (live - f1) : cohortMax;
                const uint32_t m1 = WaveMPhys(r1);
                const bool cacheHit = (halfIdx == 1U) && (pStep == 0U);
                const bool hasNextPair = (pStep + 1U < numPairs);
                bool waitSplitA = false;
                bool loadAlphaOnArm0 = false;

                if (initAPending) {
                    waitSplitA = true;
                    initAPending = false;
                } else if (!cacheHit) {
                    if (prevPrefetchedA) {
                        waitSplitA = true;
                        prevPrefetchedA = false;
                        if (deferredPairedC1_.active) {
                            loadAlphaOnArm0 = true;
                        } else {
                            IssueAlphaPairToUb(sortedAlphaGm, bucketBase, f0, r0, f1, r1);
                        }
                    } else {
                        LoadWaveTokens(routeTokensGm, bucketBase, live, f0, r0, tok0Buf[curB]);
                        LoadWaveTokens(routeTokensGm, bucketBase, live, f1, r1, tok1Buf[curB]);
                        IssueGateAKHalfPaired(preparedA, tok0Buf[curB], r0, m0, tok1Buf[curB], r1, m1, 0U);
                        IssueAlphaPairToUb(sortedAlphaGm, bucketBase, f0, r0, f1, r1);
                        IssueGateAKHalfPaired(preparedA, tok0Buf[curB], r0, m0, tok1Buf[curB], r1, m1, 1U);
                        waitSplitA = true;
                    }
                }

                RunGateOrUpArmPaired(r0, m0, f0, r1, m1, f1, 0U, false, halfIdx, downA8, downAlpha, sortedAlphaGm,
                                     bucketBase, waitSplitA, loadAlphaOnArm0, false, false, preparedA, tok0Buf[nxtB],
                                     0U, cohortMax, tok1Buf[nxtB], 0U, cohortMax);

                uint32_t nr1 = 0U;
                uint32_t nm1 = cohortMax;
                if (hasNextPair) {
                    const uint32_t np = (halfIdx == 0U) ? (numPairs - 1U - (pStep + 1U)) : (pStep + 1U);
                    const uint32_t nf0 = (2U * np) * cohortMax;
                    const uint32_t nf1 = nf0 + cohortMax;
                    nr1 = (live - nf1 < cohortMax) ? (live - nf1) : cohortMax;
                    nm1 = WaveMPhys(nr1);
                    LoadWaveTokens(routeTokensGm, bucketBase, live, nf0, cohortMax, tok0Buf[nxtB]);
                    LoadWaveTokens(routeTokensGm, bucketBase, live, nf1, nr1, tok1Buf[nxtB]);
                    prevPrefetchedA = true;
                }
                const bool lastStep = (pStep + 1U == numPairs) && ((halfIdx == 0U) || !hasLone);
                RunGateOrUpArmPaired(r0, m0, f0, r1, m1, f1, 1U, lastStep, halfIdx, downA8, downAlpha, sortedAlphaGm,
                                     bucketBase, false, false, hasNextPair, hasNextPair, preparedA, tok0Buf[nxtB],
                                     cohortMax, cohortMax, tok1Buf[nxtB], nr1, nm1);
            }

            if ((halfIdx == 1U) && hasLone) {
                LoadWaveTokens(routeTokensGm, bucketBase, live, loneFirst, loneRows, tok0Buf[0]);
                IssueFullGateAOnly(preparedA, tok0Buf[0], loneRows, loneMPhys, 0U);
                IssueAlphaSingleToUb(sortedAlphaGm, bucketBase, loneFirst, loneRows, 0U);
                RunGateOrUpArm<GateIsW3>(loneRows, loneMPhys, 0U, 0U, false, 0U, false, kPartC0Bank0Halfs, false, true,
                                         false, false, 1U, loneFirst, downA8, downAlpha, true);
                RunGateOrUpArm<GateIsW3>(loneRows, loneMPhys, 0U, 0U, false, 1U, true, kPartC0Bank0Halfs, true, false,
                                         true, false, 1U, loneFirst, downA8, downAlpha, false);
                SyncEv0<PIPE_MTE1, PIPE_MTE2>();
            }
            AdvanceResident();
        }
    }

    struct MergeChunkDesc4 {
        uint8_t rCnt;
        uint8_t fhMask;
        uint8_t rdMode;  // 0=none, 1=contig output, 2=contig sharedDown, 3=gather
        uint8_t contigW; // 1=contig output write, 0=scatter
    };

    struct MergeChunkDesc8 {
        uint8_t rCnt;
        uint8_t fhMask;
        uint8_t rdMode;  // 0=none, 1=contig output, 2=contig sharedDown, 3=gather
        uint8_t contigW; // 1=contig output write, 0=scatter
    };

    struct MergePlan {
        uint64_t offsets[kWaveRows64];
        uint32_t first[2];
        MergeChunkDesc4 chunks4[16];
        MergeChunkDesc8 chunks8[8];

        __aicore__ inline uint32_t FirstMask(uint32_t base) const
        {
            const uint32_t word = base >> 5U;
            const uint32_t bit = base & 31U;
            uint32_t mask = first[word] >> bit;
            if ((bit > 0U) && (word == 0U)) {
                mask |= first[1] << (32U - bit);
            }
            return mask;
        }
        __aicore__ inline bool NeedsRead(uint32_t base, uint32_t count, bool hasShared) const
        {
            if (hasShared) {
                return count > 0U;
            }
            const uint32_t bits = (1U << count) - 1U;
            return (FirstMask(base) & bits) != bits;
        }
        __aicore__ inline bool Contiguous(uint32_t base, uint32_t count) const
        {
            return (count > 1U) &&
                   (offsets[base + count - 1U] - offsets[base] == static_cast<uint64_t>(count - 1U) * kHidden);
        }
    };

    __aicore__ inline void LoadSharedGateSpan(LocalTensor<half>& dst, GlobalTensor<half>& sharedGateGm,
                                              uint32_t alignedStart, uint32_t maxTok, uint32_t liveTokens)
    {
        const uint32_t alignedEnd = AlignUp16(maxTok + 1U);
        const uint32_t safeEnd = (alignedEnd <= liveTokens) ? alignedEnd : liveTokens;
        ReadHalfPageSafe(dst, sharedGateGm, static_cast<uint64_t>(alignedStart), safeEnd - alignedStart);
    }

    static __aicore__ inline void BuildMergeChunks4(MergePlan& plan, const uint32_t* slots, uint32_t rows,
                                                    bool hasShared)
    {
        const uint32_t numC4 = (rows + 3U) >> 2U;
        for (uint32_t c = 0U; c < numC4; ++c) {
            const uint32_t rb = c << 2U;
            const uint32_t rc = (rows - rb < 4U) ? (rows - rb) : 4U;
            const uint32_t allB = (1U << rc) - 1U;
            const uint32_t fm = (plan.first[c >> 3U] >> ((c & 7U) << 2U)) & allB;
            const bool contig = (rc == 1U) || (slots[rb + rc - 1U] - slots[rb] == rc - 1U);
            uint8_t rdMode = 0U;
            if (hasShared || (fm != allB)) {
                if ((fm == 0U) && contig) {
                    rdMode = 1U;
                } else if (hasShared && (fm == allB) && contig) {
                    rdMode = 2U;
                } else {
                    rdMode = 3U;
                }
            }
            plan.chunks4[c] = MergeChunkDesc4{static_cast<uint8_t>(rc), static_cast<uint8_t>(fm), rdMode,
                                              static_cast<uint8_t>(contig ? 1U : 0U)};
        }
    }

    static __aicore__ inline void BuildMergeChunks8(MergePlan& plan, const uint32_t* slots, uint32_t rows,
                                                    bool hasShared)
    {
        const uint32_t numC8 = (rows + 7U) >> 3U;
        for (uint32_t c = 0U; c < numC8; ++c) {
            const uint32_t rb = c << 3U;
            const uint32_t rc = (rows - rb < 8U) ? (rows - rb) : 8U;
            const uint32_t allB = (1U << rc) - 1U;
            const uint32_t fm = (plan.first[c >> 2U] >> ((c & 3U) << 3U)) & allB;
            const bool contig = (rc == 1U) || (slots[rb + rc - 1U] - slots[rb] == rc - 1U);
            uint8_t rdMode = 0U;
            if (hasShared || (fm != allB)) {
                if ((fm == 0U) && contig) {
                    rdMode = 1U;
                } else if (hasShared && (fm == allB) && contig) {
                    rdMode = 2U;
                } else {
                    rdMode = 3U;
                }
            }
            plan.chunks8[c] = MergeChunkDesc8{static_cast<uint8_t>(rc), static_cast<uint8_t>(fm), rdMode,
                                              static_cast<uint8_t>(contig ? 1U : 0U)};
        }
    }

    static __aicore__ inline uint32_t FillMergePlanMask(MergePlan& plan, const uint32_t* slots, uint32_t rows,
                                                        uint32_t* touched)
    {
        plan.first[0] = 0U;
        plan.first[1] = 0U;
        uint32_t firstHitCount = 0U;
        for (uint32_t r = 0U; r < rows; ++r) {
            const uint32_t tok = slots[r];
            plan.offsets[r] = static_cast<uint64_t>(tok) * kHidden;
            const uint32_t w = tok >> 5U;
            const uint32_t b = tok & 31U;
            const uint32_t old = touched[w];
            const uint32_t isFirst = ((old >> b) ^ 1U) & 1U;
            touched[w] = old | (1U << b);
            plan.first[r >> 5U] |= (isFirst << (r & 31U));
            firstHitCount += isFirst;
        }
        return firstHitCount;
    }

    __aicore__ inline void IssueSharedGateSingleToUb(GlobalTensor<half>& sortedSharedGateGm, uint32_t bucketBase,
                                                     uint32_t first, uint32_t rows)
    {
        if (sgVToMte2Busy_[0U]) {
            WaitEv67<PIPE_V, PIPE_MTE2>(0U);
            sgVToMte2Busy_[0U] = false;
        }
        DataCopy(SharedGateUb(0U), sortedSharedGateGm[static_cast<uint64_t>(bucketBase + first)], AlignUp16(rows));
        SetEv67<PIPE_MTE2, PIPE_V>(0U);
        sgM2Pending_[0U] = true;
    }

    __aicore__ inline void IssueSharedGatePairToUb(GlobalTensor<half>& sortedSharedGateGm, uint32_t bucketBase,
                                                   uint32_t sb, uint32_t first0, uint32_t rows0, uint32_t first1,
                                                   uint32_t rows1)
    {
        if (sgVToMte2Busy_[sb]) {
            WaitEv67<PIPE_V, PIPE_MTE2>(sb);
            sgVToMte2Busy_[sb] = false;
        }
        const uint32_t slotBase = sb * 2U;
        DataCopy(SharedGateUb(slotBase + 0U), sortedSharedGateGm[static_cast<uint64_t>(bucketBase + first0)],
                 AlignUp16(rows0));
        DataCopy(SharedGateUb(slotBase + 1U), sortedSharedGateGm[static_cast<uint64_t>(bucketBase + first1)],
                 AlignUp16(rows1));
        SetEv67<PIPE_MTE2, PIPE_V>(sb);
        sgM2Pending_[sb] = true;
    }

    __aicore__ __attribute__((noinline)) void MakeMergePlanSlow(MergePlan& plan, const uint32_t* slots, uint32_t rows,
                                                                uint32_t liveTokens, uint32_t* touched,
                                                                GlobalTensor<half>& sharedGateGm, bool hasShared,
                                                                uint32_t planSlot, bool loadSharedGate)
    {
        const uint32_t firstHitCount = FillMergePlanMask(plan, slots, rows, touched);
        if (loadSharedGate && (firstHitCount > 0U)) {
            auto sgTensor = SharedGateUb(planSlot);
            auto* sgDst = reinterpret_cast<__ubuf__ half*>(sgTensor.GetPhyAddr());
            const bool isContig = (rows == 1U) || (slots[rows - 1U] - slots[0] == rows - 1U);
            if ((firstHitCount == rows) && isContig && ((slots[0] & 15U) == 0U)) {
                set_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
                wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
                LoadSharedGateSpan(sgTensor, sharedGateGm, slots[0], slots[rows - 1U], liveTokens);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            } else {
                const uint32_t alignedStart = slots[0] & ~15U;
                const uint32_t alignedEnd = AlignUp16(slots[rows - 1U] + 1U);
                const uint32_t safeEnd = (alignedEnd <= liveTokens) ? alignedEnd : liveTokens;
                const uint32_t span = safeEnd - alignedStart;
                if (span <= 256U) {
                    auto tmpUb = MetaUb<half>()[kMetaSgTmpOff / sizeof(half)];
                    auto* tmpPtr = reinterpret_cast<__ubuf__ half*>(tmpUb.GetPhyAddr());
                    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
                    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
                    ReadHalfPageSafe(tmpUb, sharedGateGm, static_cast<uint64_t>(alignedStart), span);
                    SyncEv0<PIPE_MTE2, PIPE_S>();
                    for (uint32_t r = 0U; r < rows; ++r) {
                        const bool fh = ((plan.first[r >> 5U] >> (r & 31U)) & 1U) != 0U;
                        sgDst[r] = fh ? tmpPtr[slots[r] - alignedStart] : static_cast<half>(0.0f);
                    }
                    SyncEv0<PIPE_S, PIPE_MTE2>();
                    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
                } else {
                    auto stageTensor = SumUb<half>();
                    auto* stageUb = reinterpret_cast<__ubuf__ half*>(stageTensor.GetPhyAddr());
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                    ReadHalfPageSafe(stageTensor, sharedGateGm, static_cast<uint64_t>(alignedStart), span);
                    SyncEv0<PIPE_MTE2, PIPE_S>();
                    for (uint32_t r = 0U; r < rows; ++r) {
                        const bool fh = ((plan.first[r >> 5U] >> (r & 31U)) & 1U) != 0U;
                        sgDst[r] = fh ? stageUb[slots[r] - alignedStart] : static_cast<half>(0.0f);
                    }
                    SyncEv0<PIPE_S, PIPE_MTE2>();
                    set_flag(PIPE_S, PIPE_FIX, EVENT_ID2);
                    wait_flag(PIPE_S, PIPE_FIX, EVENT_ID2);
                    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
                }
            }
        }
        BuildMergeChunks4(plan, slots, rows, hasShared);
        BuildMergeChunks8(plan, slots, rows, hasShared);
    }

    __aicore__ inline void MakeMergePlan(MergePlan& plan, const uint32_t* slots, uint32_t rows, uint32_t liveTokens,
                                         uint32_t* touched, GlobalTensor<half>& sharedGateGm, bool hasShared,
                                         uint32_t planSlot, bool loadSharedGate)
    {
        if (loadSharedGate && sgBusy[planSlot]) {
            WaitEv25<PIPE_V, PIPE_S>(planSlot);
            sgBusy[planSlot] = false;
        }
        if ((rows == 64U) && ((slots[0] & 31U) == 0U) && (slots[63U] - slots[0] == 63U)) {
            const uint32_t tok0 = slots[0];
            const uint32_t wIdx = tok0 >> 5U;
            const uint32_t fm0 = ~touched[wIdx];
            const uint32_t fm1 = ~touched[wIdx + 1U];
            if ((fm0 == fm1) && ((fm0 == 0U) || (fm0 == 0xFFFFFFFFU))) {
                touched[wIdx] = 0xFFFFFFFFU;
                touched[wIdx + 1U] = 0xFFFFFFFFU;
                plan.first[0] = fm0;
                plan.first[1] = fm1;
                const uint64_t baseOff = static_cast<uint64_t>(tok0) * kHidden;
                if ((fm0 == 0xFFFFFFFFU) && loadSharedGate) {
                    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
                    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
                    auto sgDst = SharedGateUb(planSlot);
                    ReadHalfPageSafe(sgDst, sharedGateGm, static_cast<uint64_t>(tok0), 64U);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
                }
                const uint8_t rdMode = static_cast<uint8_t>((fm0 != 0U) ? (hasShared ? 2U : 0U) : 1U);
                const MergeChunkDesc4 d4{4U, static_cast<uint8_t>((fm0 != 0U) ? 0xFU : 0U), rdMode, 1U};
                const MergeChunkDesc8 d8{8U, static_cast<uint8_t>((fm0 != 0U) ? 0xFFU : 0U), rdMode, 1U};
#pragma unroll 1
                for (uint32_t r = 0U; r < 64U; ++r) {
                    plan.offsets[r] = baseOff + static_cast<uint64_t>(r) * kHidden;
                }
#pragma unroll
                for (uint32_t c = 0U; c < 16U; ++c) {
                    plan.chunks4[c] = d4;
                }
#pragma unroll
                for (uint32_t c = 0U; c < 8U; ++c) {
                    plan.chunks8[c] = d8;
                }
                return;
            }
        }
        MakeMergePlanSlow(plan, slots, rows, liveTokens, touched, sharedGateGm, hasShared, planSlot, loadSharedGate);
    }

    // V3.5 paired merge plan: pure PIPE_S (ZERO MTE2->S stalls!) when useSortedSg == true; 8-row chunks only!
    __aicore__ __attribute__((noinline)) void MakeMergePlanPair(MergePlan& plan0, const uint32_t* slots0,
                                                                uint32_t rows0, uint32_t slot0, MergePlan& plan1,
                                                                const uint32_t* slots1, uint32_t rows1, uint32_t slot1,
                                                                uint32_t liveTokens, uint32_t* touched,
                                                                GlobalTensor<half>& sharedGateGm, bool hasShared,
                                                                bool loadSharedGate)
    {
        if (loadSharedGate) {
            if (sgBusy[slot0]) {
                WaitEv25<PIPE_V, PIPE_S>(slot0);
                sgBusy[slot0] = false;
            }
            if (sgBusy[slot1]) {
                WaitEv25<PIPE_V, PIPE_S>(slot1);
                sgBusy[slot1] = false;
            }
        }
        const uint32_t fh0 = FillMergePlanMask(plan0, slots0, rows0, touched);
        const uint32_t fh1 = FillMergePlanMask(plan1, slots1, rows1, touched);
        if (loadSharedGate && ((fh0 + fh1) > 0U)) {
            uint32_t minTok = 0U;
            uint32_t maxTok = 0U;
            if ((fh0 > 0U) && (fh1 > 0U)) {
                minTok = (slots0[0] < slots1[0]) ? slots0[0] : slots1[0];
                maxTok = (slots0[rows0 - 1U] > slots1[rows1 - 1U]) ? slots0[rows0 - 1U] : slots1[rows1 - 1U];
            } else if (fh0 > 0U) {
                minTok = slots0[0];
                maxTok = slots0[rows0 - 1U];
            } else {
                minTok = slots1[0];
                maxTok = slots1[rows1 - 1U];
            }
            const uint32_t alignedStart = minTok & ~15U;
            const uint32_t alignedEnd = AlignUp16(maxTok + 1U);
            const uint32_t safeEnd = (alignedEnd <= liveTokens) ? alignedEnd : liveTokens;
            const uint32_t span = safeEnd - alignedStart;
            auto* sgDst0 = reinterpret_cast<__ubuf__ half*>(SharedGateUb(slot0).GetPhyAddr());
            auto* sgDst1 = reinterpret_cast<__ubuf__ half*>(SharedGateUb(slot1).GetPhyAddr());
            if (span <= 256U) {
                auto tmpUb = MetaUb<half>()[kMetaSgTmpOff / sizeof(half)];
                auto* tmpPtr = reinterpret_cast<__ubuf__ half*>(tmpUb.GetPhyAddr());
                set_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
                wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
                ReadHalfPageSafe(tmpUb, sharedGateGm, static_cast<uint64_t>(alignedStart), span);
                SyncEv0<PIPE_MTE2, PIPE_S>();
                if (fh0 > 0U) {
                    for (uint32_t r = 0U; r < rows0; ++r) {
                        const bool fh = ((plan0.first[r >> 5U] >> (r & 31U)) & 1U) != 0U;
                        sgDst0[r] = fh ? tmpPtr[slots0[r] - alignedStart] : static_cast<half>(0.0f);
                    }
                }
                if (fh1 > 0U) {
                    for (uint32_t r = 0U; r < rows1; ++r) {
                        const bool fh = ((plan1.first[r >> 5U] >> (r & 31U)) & 1U) != 0U;
                        sgDst1[r] = fh ? tmpPtr[slots1[r] - alignedStart] : static_cast<half>(0.0f);
                    }
                }
                SyncEv0<PIPE_S, PIPE_MTE2>();
                set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
            } else {
                auto stageTensor = SumUb<half>();
                auto* stageUb = reinterpret_cast<__ubuf__ half*>(stageTensor.GetPhyAddr());
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                ReadHalfPageSafe(stageTensor, sharedGateGm, static_cast<uint64_t>(alignedStart), span);
                SyncEv0<PIPE_MTE2, PIPE_S>();
                if (fh0 > 0U) {
                    for (uint32_t r = 0U; r < rows0; ++r) {
                        const bool fh = ((plan0.first[r >> 5U] >> (r & 31U)) & 1U) != 0U;
                        sgDst0[r] = fh ? stageUb[slots0[r] - alignedStart] : static_cast<half>(0.0f);
                    }
                }
                if (fh1 > 0U) {
                    for (uint32_t r = 0U; r < rows1; ++r) {
                        const bool fh = ((plan1.first[r >> 5U] >> (r & 31U)) & 1U) != 0U;
                        sgDst1[r] = fh ? stageUb[slots1[r] - alignedStart] : static_cast<half>(0.0f);
                    }
                }
                SyncEv0<PIPE_S, PIPE_MTE2>();
                set_flag(PIPE_S, PIPE_FIX, EVENT_ID2);
                wait_flag(PIPE_S, PIPE_FIX, EVENT_ID2);
                set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
            }
        }
        BuildMergeChunks8(plan0, slots0, rows0, hasShared);
        BuildMergeChunks8(plan1, slots1, rows1, hasShared);
    }

    template <bool HasShared>
    __aicore__ inline void IssueMergeMte2Fast(__ubuf__ half* dstAcc, __gm__ half* gmOut, __gm__ half* gmShDown,
                                              const MergePlan& plan, const MergeChunkDesc4& d, uint32_t colBase,
                                              uint32_t rBase)
    {
        if (d.rdMode == 1U) {
            CopyGmToUb(dstAcc, gmOut + plan.offsets[rBase] + colBase, d.rCnt, 64U, 64U, 0U);
        } else if (HasShared && (d.rdMode == 2U)) {
            CopyGmToUb(dstAcc, gmShDown + plan.offsets[rBase] + colBase, d.rCnt, 64U, 64U, 0U);
        } else {
            for (uint32_t k = 0U; k < d.rCnt; ++k) {
                const uint64_t off = plan.offsets[rBase + k] + colBase;
                if ((d.fhMask & (1U << k)) == 0U) {
                    CopyGmToUb(dstAcc + k * kDownHalfCols, gmOut + off, 1U, 64U, 0U, 0U);
                } else if constexpr (HasShared) {
                    CopyGmToUb(dstAcc + k * kDownHalfCols, gmShDown + off, 1U, 64U, 0U, 0U);
                }
            }
        }
    }

    __aicore__ inline void IssueMergeMte3Fast(__gm__ half* gmOut, __ubuf__ half* srcAcc, const MergePlan& plan,
                                              const MergeChunkDesc4& d, uint32_t colBase, uint32_t rBase)
    {
        if (d.contigW != 0U) {
            CopyUbToGm(gmOut + plan.offsets[rBase] + colBase, srcAcc, d.rCnt, 64U, 0U, 64U);
        } else {
            for (uint32_t k = 0U; k < d.rCnt; ++k) {
                CopyUbToGm(gmOut + plan.offsets[rBase + k] + colBase, srcAcc + k * kDownHalfCols, 1U, 64U, 0U, 0U);
            }
        }
    }

    __aicore__ inline bool IssueMergeMte2Tail(__ubuf__ half* dstAcc, __gm__ half* gmOut, __gm__ half* gmShDown,
                                              bool hasShared, const MergePlan& plan, uint32_t colBase, uint32_t rBase,
                                              uint32_t rCnt)
    {
        if (!plan.NeedsRead(rBase, rCnt, hasShared)) {
            return false;
        }
        const uint32_t allBits = (1U << rCnt) - 1U;
        const uint32_t first = plan.FirstMask(rBase) & allBits;
        if ((first == 0U) && plan.Contiguous(rBase, rCnt)) {
            CopyGmToUb(dstAcc, gmOut + plan.offsets[rBase] + colBase, static_cast<uint16_t>(rCnt), 64U, 64U, 0U);
        } else if (hasShared && (first == allBits) && plan.Contiguous(rBase, rCnt)) {
            CopyGmToUb(dstAcc, gmShDown + plan.offsets[rBase] + colBase, static_cast<uint16_t>(rCnt), 64U, 64U, 0U);
        } else {
            for (uint32_t k = 0U; k < rCnt; ++k) {
                const uint64_t off = plan.offsets[rBase + k] + colBase;
                if ((first & (1U << k)) == 0U) {
                    CopyGmToUb(dstAcc + k * kDownHalfCols, gmOut + off, 1U, 64U, 0U, 0U);
                } else if (hasShared) {
                    CopyGmToUb(dstAcc + k * kDownHalfCols, gmShDown + off, 1U, 64U, 0U, 0U);
                }
            }
        }
        return true;
    }

    __aicore__ inline void IssueMergeMte3Tail(__gm__ half* gmOut, __ubuf__ half* srcAcc, const MergePlan& plan,
                                              uint32_t colBase, uint32_t rBase, uint32_t rCnt)
    {
        if (plan.Contiguous(rBase, rCnt)) {
            CopyUbToGm(gmOut + plan.offsets[rBase] + colBase, srcAcc, static_cast<uint16_t>(rCnt), 64U, 0U, 64U);
        } else {
            for (uint32_t k = 0U; k < rCnt; ++k) {
                CopyUbToGm(gmOut + plan.offsets[rBase + k] + colBase, srcAcc + k * kDownHalfCols, 1U, 64U, 0U, 0U);
            }
        }
    }

    __aicore__ inline __ubuf__ half* MergeAccPtr(uint32_t slot)
    {
        static_assert((kMaxTileElems + 4096U) * sizeof(half) <= kRawBytes);
        return (slot < 2U) ? reinterpret_cast<__ubuf__ half*>(OvlUb<half>()[(slot + 1U) * 4096U].GetPhyAddr()) :
                             reinterpret_cast<__ubuf__ half*>(RawUb<half>()[kMaxTileElems].GetPhyAddr());
    }

    __aicore__ __attribute__((noinline)) void RunDownHalfWithMerge(
        uint32_t live, uint32_t mPhys, uint32_t dHalf, bool nativeNZ, bool lastCohort, uint32_t curBank,
        bool hasPrevMerge, const MergePlan& plan, uint32_t prevPlanSlot, uint32_t prevLive, uint32_t prevBank,
        uint32_t prevDHalf, GlobalTensor<half>& output, GlobalTensor<half>& sharedDown, bool hasShared,
        const MergePlan& current, uint32_t nextPhysical)
    {
        constexpr uint32_t kTotal = 4U * kDownGroups; // 32
        const uint32_t aTileBytes = mPhys * kGroupK;
        const uint16_t saveBlks = static_cast<uint16_t>(live << 4U);

        auto sumHalf = SumUb<half>();
        auto rawHalf0 = RawUb<half>();
        auto* sumPtr = reinterpret_cast<__ubuf__ half*>(sumHalf.GetPhyAddr());
        auto* rawPtr0 = reinterpret_cast<__ubuf__ half*>(rawHalf0.GetPhyAddr());
        auto* ovlProjPtr = reinterpret_cast<__ubuf__ half*>(OvlUb<half>().GetPhyAddr());
        auto* cPtr0 = reinterpret_cast<__cc__ int32_t*>(CL0().GetPhyAddr());
        auto* cPtr1 = reinterpret_cast<__cc__ int32_t*>(CL0()[kMaxTileElems].GetPhyAddr());
        auto* fbufL1Base = reinterpret_cast<__cbuf__ uint64_t*>(FbufL1().GetPhyAddr());
        auto* partialBank1 = reinterpret_cast<__cbuf__ half*>(WorkL1<half>()[kPartC0Bank1Halfs].GetPhyAddr());
        auto* workL1Half = reinterpret_cast<__cbuf__ half*>(WorkL1<half>().GetPhyAddr());
        auto* alphaH0Ptr = reinterpret_cast<__ubuf__ half*>(AlphaHalfUb().GetPhyAddr());
        auto* sgBasePtr = reinterpret_cast<__ubuf__ half*>(SharedGateUb(prevPlanSlot).GetPhyAddr());
        auto* gmOut = const_cast<__gm__ half*>(output.GetPhyAddr());
        auto* gmShDown = hasShared ? const_cast<__gm__ half*>(sharedDown.GetPhyAddr()) : nullptr;

        const uint32_t curBankOff = kDownL1OffHalfs + curBank * kDownL1BankHalfs;
        const uint32_t prevBankOff = kDownL1OffHalfs + prevBank * kDownL1BankHalfs;
        const uint32_t colBase = prevDHalf * kDownHalfCols;
        const uint32_t banks = nativeNZ ? 3U : 2U;
        const uint32_t depth = banks - 1U;
        const uint32_t prevChunks = hasPrevMerge ? ((prevLive + 3U) >> 2U) : 0U;
        const uint32_t curChunks = (live + 3U) >> 2U;

        if (!hasPrevMerge) {
            LoadMmadGroupDownN256(0U, 0U, dHalf * 2U, 0U, aTileBytes, nativeNZ, dHalf == 0U);
        }

#pragma unroll 1
        for (uint32_t idx = 0U; idx < kTotal; ++idx) {
            const uint32_t slot = idx & 1U;
            const uint32_t panel = idx >> 3U;
            const uint32_t g = idx & 7U;
            const uint32_t p256 = dHalf * 4U + panel;
            const uint32_t p512 = p256 >> 1U;
            const uint32_t subH = p256 & 1U;
            const bool doMerge = (idx < prevChunks);
            const bool doPrefetchM2 = hasPrevMerge && (idx + depth < prevChunks);

            if ((idx + 1U < kTotal) && (!hasPrevMerge || (idx != 0U))) {
                const uint32_t nPanel = (idx + 1U) >> 3U;
                const uint32_t nG = (idx + 1U) & 7U;
                const uint32_t nP256 = dHalf * 4U + nPanel;
                LoadMmadGroupDownN256(idx + 1U, nG, nP256 >> 1U, nP256 & 1U, aTileBytes, nativeNZ, dHalf == 0U);
            }
            if (!hasPrevMerge || (idx >= 2U)) {
                MmadGroupN256(idx, kTotal, mPhys, false, false, true);
            }
            if (fbufReadyPending) {
                wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
                fbufReadyPending = false;
            }
            auto* fSrc = fbufL1Base + (g * kDownTiles + p256) * kTileN;
            PipeBarrier<PIPE_FIX>();
            copy_cbuf_to_fbuf(fbuf_, fSrc, 1, 16, 0, 0);
            PipeBarrier<PIPE_FIX>();

            const uint32_t prefTrigIdx = (prevChunks > depth) ? (prevChunks - depth) : 0U;
            if (lastCohort && (dHalf == 1U) && (idx == prefTrigIdx)) {
                PrefetchNextLower256();
            }

            if (doMerge) {
                if (idx > 0U) {
                    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
                }
                CopyL1ToUb(ovlProjPtr, workL1Half + prevBankOff + (idx << 2U) * kTileN, 4U, 64U, 960U, 0U);
                set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
            }
            if ((g == 0U) && (panel > 0U)) {
                const uint32_t prevPanel = panel - 1U;
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                if (prevPanel > 0U) {
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                }
                VF_CALL<ScaleExitFP16N256>(sumPtr, alphaH0Ptr, rawPtr0, live);
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
                SyncEv0<PIPE_V, PIPE_MTE3>();
                CopyUbToL1(workL1Half + curBankOff + prevPanel * kMaxTileElems, rawPtr0, 1U, saveBlks, 0U, 0U);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            }
            if (doPrefetchM2) {
                const uint32_t nIdx = idx + depth;
                const MergeChunkDesc4& nd = plan.chunks4[nIdx];
                if (nd.rdMode != 0U) {
                    const uint32_t nSlot = (banks == 3U) ? (nIdx % 3U) : (nIdx & 1U);
                    if (idx != 0U) {
                        WaitEvMerge3<PIPE_MTE3, PIPE_MTE2>(nSlot);
                    }
                    auto* nextAcc = MergeAccPtr(nSlot);
                    if (hasShared) {
                        IssueMergeMte2Fast<true>(nextAcc, gmOut, gmShDown, plan, nd, colBase, nIdx << 2U);
                    } else {
                        IssueMergeMte2Fast<false>(nextAcc, gmOut, gmShDown, plan, nd, colBase, nIdx << 2U);
                    }
                    SetEvMerge3<PIPE_MTE2, PIPE_V>(nSlot);
                }
            }
            if (doMerge) {
                const MergeChunkDesc4& d = plan.chunks4[idx];
                const uint32_t mergeSlot = (banks == 3U) ? (idx % 3U) : (idx & 1U);
                auto* curAcc = MergeAccPtr(mergeSlot);
                wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
                if (d.rdMode != 0U) {
                    WaitEvMerge3<PIPE_MTE2, PIPE_V>(mergeSlot);
                } else if (idx >= banks) {
                    WaitEvMerge3<PIPE_MTE3, PIPE_V>(mergeSlot);
                }
                const uint32_t rBase = idx << 2U;
                if (hasShared) {
                    VF_CALL<MergeOrPack4PanelsN1024<true>>(curAcc, ovlProjPtr, sgBasePtr + rBase, d.rCnt, 1024U,
                                                           d.fhMask);
                } else {
                    VF_CALL<MergeOrPack4PanelsN1024<false>>(curAcc, ovlProjPtr, sgBasePtr, d.rCnt, 1024U, d.fhMask);
                }
                if (idx + 1U < prevChunks) {
                    set_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
                }
                SyncVToMte3Merge3(mergeSlot);
                IssueMergeMte3Fast(gmOut, curAcc, plan, d, colBase, rBase);
                if (idx + banks < prevChunks) {
                    if (plan.chunks4[idx + banks].rdMode != 0U) {
                        SetEvMerge3<PIPE_MTE3, PIPE_MTE2>(mergeSlot);
                    } else {
                        SetEvMerge3<PIPE_MTE3, PIPE_V>(mergeSlot);
                    }
                }
            }
            WaitEv45<PIPE_M, PIPE_FIX>(slot);
            auto* cSrc = (slot == 0U) ? cPtr0 : cPtr1;
            auto* partialBank0 = workL1Half + curBankOff + panel * kMaxTileElems;
            if (g < kDownGroups - 1U) {
                FixAccumGroupToL1<kWaveRows64>(partialBank0, partialBank1, cSrc, g, mPhys);
                if (idx + 2U < kTotal) {
                    SetEv45<PIPE_FIX, PIPE_M>(slot);
                }
            } else {
                if (panel > 0U) {
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
                }
                FixAccumFinalToUb<kWaveRows64>(sumPtr, partialBank0, partialBank1, cSrc, g, live, mPhys);
                if (idx + 2U < kTotal) {
                    SetEv45<PIPE_FIX, PIPE_M>(slot);
                }
                set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
            }
        }

        if ((dHalf == 0U) || !lastCohort) {
            if (dHalf == 1U) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
            }
            const uint32_t nextPanel = (dHalf ^ 1U) * 2U;
            const uint32_t nextTileBytes = nextPhysical * kGroupK;
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            LoadMmadGroupDownN256(0U, 0U, nextPanel, 0U, nextTileBytes, nativeNZ, dHalf == 1U);
            LoadMmadGroupDownN256(1U, 1U, nextPanel, 0U, nextTileBytes, nativeNZ, dHalf == 1U);
            MmadGroupN256(0U, kTotal, nextPhysical, false, true, true);
            MmadGroupN256(1U, kTotal, nextPhysical, false, true, true);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
            const uint32_t column = dHalf * kDownHalfCols;
            const uint32_t pNext = (curChunks < depth) ? curChunks : depth;
            for (uint32_t i = 0U; i < pNext; ++i) {
                const MergeChunkDesc4& di = current.chunks4[i];
                if (di.rdMode != 0U) {
                    auto* accI = MergeAccPtr(i);
                    if (hasShared) {
                        IssueMergeMte2Fast<true>(accI, gmOut, gmShDown, current, di, column, i << 2U);
                    } else {
                        IssueMergeMte2Fast<false>(accI, gmOut, gmShDown, current, di, column, i << 2U);
                    }
                    SetEvMerge3<PIPE_MTE2, PIPE_V>(i);
                }
            }
        }
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        VF_CALL<ScaleExitFP16N256>(sumPtr, alphaH0Ptr, rawPtr0, live);
        SyncEv0<PIPE_V, PIPE_MTE3>();
        CopyUbToL1(workL1Half + curBankOff + 3U * kMaxTileElems, rawPtr0, 1U, saveBlks, 0U, 0U);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2);
    }

    __aicore__ __attribute__((noinline)) void MergeDownHalfTail(GlobalTensor<half>& output,
                                                                GlobalTensor<half>& sharedDown, bool hasShared,
                                                                const MergePlan& plan, uint32_t planSlot, uint32_t rows,
                                                                uint32_t bank, uint32_t dHalf)
    {
        constexpr uint32_t kBatch = 8U;
        constexpr uint32_t kPanelStride = kBatch * kTileN;  // 2,048 halfs (4 KiB)
        constexpr uint32_t kChunkHalfs = 4U * kPanelStride; // 8,192 halfs (16 KiB)
        static_assert(6U * kChunkHalfs * sizeof(half) == kSumBytes + kRawBytes);
        const uint32_t bankOff = kDownL1OffHalfs + bank * kDownL1BankHalfs;
        const uint32_t colBase = dHalf * kDownHalfCols;
        const uint32_t numBatches = (rows + kBatch - 1U) / kBatch;
        if (numBatches == 0U) {
            return;
        }
        auto* mainBase = reinterpret_cast<__ubuf__ half*>(MainUb<half>().GetPhyAddr());
        auto* workL1Half = reinterpret_cast<__cbuf__ half*>(WorkL1<half>().GetPhyAddr());
        auto* sgBasePtr = reinterpret_cast<__ubuf__ half*>(SharedGateUb(planSlot).GetPhyAddr());
        auto* gmOut = const_cast<__gm__ half*>(output.GetPhyAddr());
        auto* gmShDown = hasShared ? const_cast<__gm__ half*>(sharedDown.GetPhyAddr()) : nullptr;

        bool m2Pending[4] = {false, false, false, false};
        bool m3ToM2[4] = {false, false, false, false};
        bool m3ToV[4] = {false, false, false, false};

        const uint32_t prime = (numBatches < 3U) ? numBatches : 3U;
        for (uint32_t k = 0U; k < prime; ++k) {
            const uint32_t rBase = k * kBatch;
            const uint32_t rCnt = (rows - rBase < kBatch) ? (rows - rBase) : kBatch;
            auto* accK = mainBase + (2U + k) * kChunkHalfs;
            m2Pending[k] = IssueMergeMte2Tail(accK, gmOut, gmShDown, hasShared, plan, colBase, rBase, rCnt);
            if (m2Pending[k]) {
                SetEv03<PIPE_MTE2, PIPE_V>(k);
            }
        }
        {
            const uint32_t live0 = (rows < kBatch) ? rows : kBatch;
            const uint16_t blks0 = static_cast<uint16_t>(live0 << 4U);
            CopyL1ToUb(mainBase, workL1Half + bankOff, 4U, blks0, static_cast<uint16_t>(1024U - blks0),
                       static_cast<uint16_t>(128U - blks0));
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
        }
#pragma unroll 1
        for (uint32_t b = 0U; b < numBatches; ++b) {
            const uint32_t first = b * kBatch;
            const uint32_t live = (rows - first < kBatch) ? (rows - first) : kBatch;
            const uint32_t pSlot = b & 1U;
            const uint32_t npSlot = pSlot ^ 1U;
            const uint32_t aSlot = b & 3U;
            if (b + 1U < numBatches) {
                const uint32_t nFirst = (b + 1U) * kBatch;
                const uint32_t nLive = (rows - nFirst < kBatch) ? (rows - nFirst) : kBatch;
                if (b >= 1U) {
                    WaitEv01<PIPE_V, PIPE_MTE1>(npSlot);
                }
                const uint16_t nBlks = static_cast<uint16_t>(nLive << 4U);
                CopyL1ToUb(mainBase + npSlot * kChunkHalfs, workL1Half + bankOff + nFirst * kTileN, 4U, nBlks,
                           static_cast<uint16_t>(1024U - nBlks), static_cast<uint16_t>(128U - nBlks));
                SetEv01<PIPE_MTE1, PIPE_V>(npSlot);
            }
            if (b + 3U < numBatches) {
                const uint32_t nIdx = b + 3U;
                const uint32_t nSlot = nIdx & 3U;
                const uint32_t nFirst = nIdx * kBatch;
                const uint32_t nLive = (rows - nFirst < kBatch) ? (rows - nFirst) : kBatch;
                if (m3ToM2[nSlot]) {
                    WaitEv03<PIPE_MTE3, PIPE_MTE2>(nSlot);
                    m3ToM2[nSlot] = false;
                }
                auto* nAcc = mainBase + (2U + nSlot) * kChunkHalfs;
                m2Pending[nSlot] = IssueMergeMte2Tail(nAcc, gmOut, gmShDown, hasShared, plan, colBase, nFirst, nLive);
                if (m2Pending[nSlot]) {
                    SetEv03<PIPE_MTE2, PIPE_V>(nSlot);
                }
            }
            auto* curProj = mainBase + pSlot * kChunkHalfs;
            auto* curAcc = mainBase + (2U + aSlot) * kChunkHalfs;
            WaitEv01<PIPE_MTE1, PIPE_V>(pSlot);
            if (m2Pending[aSlot]) {
                WaitEv03<PIPE_MTE2, PIPE_V>(aSlot);
                m2Pending[aSlot] = false;
            } else if (m3ToV[aSlot]) {
                WaitEv03<PIPE_MTE3, PIPE_V>(aSlot);
                m3ToV[aSlot] = false;
            }
            const uint32_t fhMask = plan.FirstMask(first);
            if (hasShared) {
                VF_CALL<MergeOrPack4PanelsN1024<true>>(curAcc, curProj, sgBasePtr + first, live, kPanelStride, fhMask);
            } else {
                VF_CALL<MergeOrPack4PanelsN1024<false>>(curAcc, curProj, sgBasePtr, live, kPanelStride, fhMask);
            }
            if (b + 2U < numBatches) {
                SetEv01<PIPE_V, PIPE_MTE1>(pSlot);
            }
            SetEv03<PIPE_V, PIPE_MTE3>(aSlot);
            WaitEv03<PIPE_V, PIPE_MTE3>(aSlot);
            IssueMergeMte3Tail(gmOut, curAcc, plan, colBase, first, live);
            if (b + 4U < numBatches) {
                const uint32_t nnBase = (b + 4U) * kBatch;
                const uint32_t nnCnt = (rows - nnBase < kBatch) ? (rows - nnBase) : kBatch;
                if (plan.NeedsRead(nnBase, nnCnt, hasShared)) {
                    SetEv03<PIPE_MTE3, PIPE_MTE2>(aSlot);
                    m3ToM2[aSlot] = true;
                } else {
                    SetEv03<PIPE_MTE3, PIPE_V>(aSlot);
                    m3ToV[aSlot] = true;
                }
            }
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    }

    template <bool HasShared>
    __aicore__ inline void IssueMergeMte2N1024(__ubuf__ half* dstAcc, __gm__ half* gmOut, __gm__ half* gmShDown,
                                               const MergePlan& plan, const MergeChunkDesc8& d, uint32_t colBase,
                                               uint32_t rBase)
    {
        if (d.rdMode == 1U) {
            CopyGmToUb(dstAcc, gmOut + plan.offsets[rBase] + colBase, d.rCnt, 64U, 64U, 0U);
        } else if (HasShared && (d.rdMode == 2U)) {
            CopyGmToUb(dstAcc, gmShDown + plan.offsets[rBase] + colBase, d.rCnt, 64U, 64U, 0U);
        } else {
            for (uint32_t k = 0U; k < d.rCnt; ++k) {
                const uint64_t off = plan.offsets[rBase + k] + colBase;
                if ((d.fhMask & (1U << k)) == 0U) {
                    CopyGmToUb(dstAcc + k * kDownHalfCols, gmOut + off, 1U, 64U, 0U, 0U);
                } else if constexpr (HasShared) {
                    CopyGmToUb(dstAcc + k * kDownHalfCols, gmShDown + off, 1U, 64U, 0U, 0U);
                }
            }
        }
    }

    __aicore__ inline void IssueMergeMte3N1024(__gm__ half* gmOut, __ubuf__ half* srcAcc, const MergePlan& plan,
                                               const MergeChunkDesc8& d, uint32_t colBase, uint32_t rBase)
    {
        if (d.contigW != 0U) {
            CopyUbToGm(gmOut + plan.offsets[rBase] + colBase, srcAcc, d.rCnt, 64U, 0U, 64U);
        } else {
            for (uint32_t k = 0U; k < d.rCnt; ++k) {
                CopyUbToGm(gmOut + plan.offsets[rBase + k] + colBase, srcAcc + k * kDownHalfCols, 1U, 64U, 0U, 0U);
            }
        }
    }

    // Load ALL 16 paired Down A-groups (c0[0..7] + c1[8..15]) from rolling L1 slots into 64 KiB L0A ONCE at dHalf==0!
    __aicore__ inline void LoadDownAPairedToL0A(uint32_t slot0, uint32_t slot1, uint32_t aTile0, uint32_t aTile1)
    {
        const uint32_t base0 = slot0 * kDownA1Bytes;
        const uint32_t base1 = slot1 * kDownA1Bytes;
        const LoadData2DParams nz0{0U, static_cast<uint8_t>(aTile0 / 1024U), 1U, 0U, 1U, false, 0U};
        const LoadData2DParams nz1{0U, static_cast<uint8_t>(aTile1 / 1024U), 1U, 0U, 1U, false, 0U};
#pragma unroll 1
        for (uint32_t g = 0U; g < kDownGroups; ++g) {
            auto a0Dst = AL0()[g * kMaxATileBytes];
            auto a0Src = WorkL1<int8_t>()[base0 + g * aTile0];
            LoadData(a0Dst[0U], a0Src[0U], nz0);
            LoadData(a0Dst[512U], a0Src[aTile0 / 2U], nz0);
            auto a1Dst = AL0()[(kDownGroups + g) * kMaxATileBytes];
            auto a1Src = WorkL1<int8_t>()[base1 + g * aTile1];
            LoadData(a1Dst[0U], a1Src[0U], nz1);
            LoadData(a1Dst[512U], a1Src[aTile1 / 2U], nz1);
        }
    }

    __aicore__ inline void LoadDownB0Slot(uint32_t idx, uint32_t dHalf)
    {
        if ((dHalf == 0U) && bL1ReadyPending) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            bL1ReadyPending = false;
        } else if ((dHalf != 0U) && bL1UpperReadyPending) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
            bL1UpperReadyPending = false;
        }
        const uint32_t panel = idx >> 3U;
        const uint32_t g = idx & 7U;
        const uint32_t p256 = dHalf * 4U + panel;
        const uint32_t p512 = p256 >> 1U;
        const uint32_t subH = p256 & 1U;
        const uint32_t bSlot = idx & 3U;
        const uint32_t bBase = (p512 * 8U + g) * kB1SlotBytes + subH * kS4TileBytes;
        const LoadData2DParams loadB16{0U, static_cast<uint8_t>(kFracsPerTile), 1U, 0U, 0U, false, 0U};
        if (idx >= 4U) {
            WaitEv36<PIPE_M, PIPE_MTE1>(bSlot);
        }
        LoadData(BL0()[bSlot * kS4TileBytes], BL1<int8_t>()[bBase], loadB16);
        SetEvMerge4<PIPE_MTE1, PIPE_M>(bSlot);
    }

    __aicore__ inline void Copy4RollingPanelsToUb(__ubuf__ half* projDst, __cbuf__ half* workL1Half,
                                                  const uint32_t* slots, uint32_t rBase, uint32_t rCnt)
    {
        const uint16_t blk = static_cast<uint16_t>(rCnt << 4U);
        const uint32_t rOff = rBase * kTileN;
#pragma unroll 4
        for (uint32_t p = 0U; p < 4U; ++p) {
            CopyL1ToUb(projDst + p * 2048U, workL1Half + slots[p] * kMaxTileElems + rOff, 1U, blk, 0U, 0U);
        }
    }

    // V3.6 10-Slot Rolling N=1024 Paired Down: Split-M SumUb0/1 frees RawUb0 -> 88 KiB MergePairedUb
    //   (2-bank 8-row proj + 3-bank depth-2 8-row acc, 2 KiB bursts, 0 MTE1 proj stalls, 3-slot BL0 lookahead)!
    __aicore__ __attribute__((noinline)) void RunDownHalfPairedWithMerge(
        uint32_t rows0, uint32_t mPhys0, uint32_t rows1, uint32_t mPhys1, uint32_t dHalf, const uint32_t* freeSlots,
        const uint32_t* prevC0Slots, const uint32_t* prevC1Slots, bool hasPrevMerge, const MergePlan& prevPlan0,
        uint32_t prevSlot0, uint32_t prevRows0, const MergePlan& prevPlan1, uint32_t prevSlot1, uint32_t prevRows1,
        uint32_t prevDHalf, GlobalTensor<half>& output, GlobalTensor<half>& sharedDown, bool hasShared,
        bool allowNextWeightPref, bool issueNextDownAPair, GlobalTensor<int8_t>& downA8, GlobalTensor<float>& downAlpha,
        GlobalTensor<float>& sortedProbsGm, uint32_t bucketBase, uint32_t nFirst0, uint32_t nRows0, uint32_t nMPhys0,
        uint32_t nFirst1, uint32_t nRows1, uint32_t nMPhys1)
    {
        constexpr uint32_t kTotal = 4U * kDownGroups; // 32
        constexpr uint32_t kChunk8Halfs = 8192U;      // 8 rows x 1024 cols = 16 KiB
        constexpr uint32_t kHalfPanelHalfs = 8192U;   // 32 rows x 256 cols = 16 KiB
        const uint32_t aTile0 = mPhys0 * kGroupK;
        const uint32_t aTile1 = mPhys1 * kGroupK;
        const bool reloadA = (dHalf == 0U);
        const bool c0Split = (rows0 > 32U);
        const uint32_t c0R0 = c0Split ? 32U : rows0;
        const uint32_t c0R1 = rows0 - c0R0;
        const bool c1Split = (rows1 > 32U);
        const uint32_t c1R0 = c1Split ? 32U : rows1;
        const uint32_t c1R1 = rows1 - c1R0;
        const uint32_t prevSb = prevSlot0 >> 1U;

        // Rolling 10-slot bijection: panels 0..3 write disjoint pairs freeing prevC0 at idx<=6, prevC1 at idx<=14!
        const uint32_t outC0[4] = {freeSlots[0], prevC0Slots[0], prevC0Slots[2], prevC1Slots[0]};
        const uint32_t outC1[4] = {freeSlots[1], prevC0Slots[1], prevC0Slots[3], prevC1Slots[1]};

        auto* sumPtr0 = reinterpret_cast<__ubuf__ half*>(SumUb<half>().GetPhyAddr());
        auto* sumPtr1 = sumPtr0 + kHalfPanelHalfs;
        auto* mergeBase = reinterpret_cast<__ubuf__ half*>(MergePairedUb().GetPhyAddr());
        auto* projBase = mergeBase;                    // [32..64 KiB): 2 x 16 KiB ping-pong 8-row proj
        auto* accBase = mergeBase + 2U * kChunk8Halfs; // [64..112 KiB): 3 x 16 KiB depth-2 N=1024 acc banks
        auto* cPtr0 = reinterpret_cast<__cc__ int32_t*>(CL0().GetPhyAddr());
        auto* cPtr1 = reinterpret_cast<__cc__ int32_t*>(CL0()[kMaxTileElems].GetPhyAddr());
        auto* fbufL1Base = reinterpret_cast<__cbuf__ uint64_t*>(FbufL1().GetPhyAddr());
        auto* workL1Half = reinterpret_cast<__cbuf__ half*>(WorkL1<half>().GetPhyAddr());
        auto* partC0_1 = workL1Half + kPartC1Bank0Halfs;
        auto* partC1_1 = workL1Half + kPartC1Bank1Halfs;
        auto* alphaH0Ptr = reinterpret_cast<__ubuf__ half*>(AlphaHalfUb()[0U].GetPhyAddr());
        auto* alphaH1Ptr = reinterpret_cast<__ubuf__ half*>(AlphaHalfUb()[kWaveRows64].GetPhyAddr());
        auto* sgPtr0 = reinterpret_cast<__ubuf__ half*>(SharedGateUb(prevSlot0).GetPhyAddr());
        auto* sgPtr1 = reinterpret_cast<__ubuf__ half*>(SharedGateUb(prevSlot1).GetPhyAddr());
        auto* gmOut = const_cast<__gm__ half*>(output.GetPhyAddr());
        auto* gmShDown = hasShared ? const_cast<__gm__ half*>(sharedDown.GetPhyAddr()) : nullptr;

        const uint32_t colBase = prevDHalf * kDownHalfCols;
        const uint32_t prevC0Chunks = hasPrevMerge ? ((prevRows0 + 7U) >> 3U) : 0U;
        const uint32_t prevC1Chunks = hasPrevMerge ? ((prevRows1 + 7U) >> 3U) : 0U;
        const uint32_t prevTotalChunks = prevC0Chunks + prevC1Chunks;
        const uint32_t prefTrigIdx = (prevTotalChunks > 2U) ? (prevTotalChunks - 2U) : 0U;
        const uint32_t nextDnTrigIdx = (prevTotalChunks > 1U) ? (prevTotalChunks - 1U) : 0U;

        bool m2Pending[3] = {false, false, false};
        bool m3ToM2[3] = {false, false, false};
        bool m3ToV[3] = {false, false, false};

        if (hasPrevMerge && (prevTotalChunks > 0U)) {
            const uint32_t prime = (prevTotalChunks < 2U) ? prevTotalChunks : 2U;
            for (uint32_t k = 0U; k < prime; ++k) {
                const bool isC1 = (k >= prevC0Chunks);
                const uint32_t lc = isC1 ? (k - prevC0Chunks) : k;
                const MergePlan& mp = isC1 ? prevPlan1 : prevPlan0;
                const MergeChunkDesc8& dk = mp.chunks8[lc];
                if (dk.rdMode != 0U) {
                    auto* accK = accBase + k * kChunk8Halfs;
                    if (hasShared) {
                        IssueMergeMte2N1024<true>(accK, gmOut, gmShDown, mp, dk, colBase, lc << 3U);
                    } else {
                        IssueMergeMte2N1024<false>(accK, gmOut, gmShDown, mp, dk, colBase, lc << 3U);
                    }
                    SetEvMerge3<PIPE_MTE2, PIPE_V>(k);
                    m2Pending[k] = true;
                }
            }
        }
        if (reloadA) {
            LoadDownAPairedToL0A(freeSlots[0], freeSlots[1], aTile0, aTile1);
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
            set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID3);
        }
        LoadDownB0Slot(0U, dHalf);
        LoadDownB0Slot(1U, dHalf);
        LoadDownB0Slot(2U, dHalf);
        if (hasPrevMerge && (prevTotalChunks > 0U)) {
            const bool isC1_0 = (0U >= prevC0Chunks);
            const MergePlan& mp0 = isC1_0 ? prevPlan1 : prevPlan0;
            const uint32_t* pSlots0 = isC1_0 ? prevC1Slots : prevC0Slots;
            Copy4RollingPanelsToUb(projBase, workL1Half, pSlots0, 0U, mp0.chunks8[0U].rCnt);
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
        }

#pragma unroll 1
        for (uint32_t idx = 0U; idx < kTotal; ++idx) {
            const uint32_t panel = idx >> 3U;
            const uint32_t g = idx & 7U;
            const uint32_t bSlot = idx & 3U;
            const uint32_t p256 = dHalf * 4U + panel;
            const bool doMerge = hasPrevMerge && (idx < prevTotalChunks);
            const bool doPrefProj = hasPrevMerge && (idx + 1U < prevTotalChunks);
            const bool doPrefM2 = hasPrevMerge && (idx + 2U < prevTotalChunks);

            if (idx + 3U < kTotal) {
                LoadDownB0Slot(idx + 3U, dHalf);
            }

            // Cube c0(g) -> CL0[0]
            if ((idx == 0U) && reloadA) {
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
            }
            WaitEvMerge4<PIPE_MTE1, PIPE_M>(bSlot);
            if (idx >= 1U) {
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
            }
            MadS8S4Safe(cPtr0, reinterpret_cast<__ca__ int8_t*>(AL0()[g * kMaxATileBytes].GetPhyAddr()),
                        reinterpret_cast<__cb__ void*>(BL0()[bSlot * kS4TileBytes].GetPhyAddr()), mPhys0);
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID4);

            // Cube c1(g) -> CL0[1] (reuses BL0[bSlot]!)
            if (idx >= 1U) {
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
            }
            MadS8S4Safe(cPtr1, reinterpret_cast<__ca__ int8_t*>(AL0()[(kDownGroups + g) * kMaxATileBytes].GetPhyAddr()),
                        reinterpret_cast<__cb__ void*>(BL0()[bSlot * kS4TileBytes].GetPhyAddr()), mPhys1);
            if (idx + 4U < kTotal) {
                SetEv36<PIPE_M, PIPE_MTE1>(bSlot);
            }
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID5);

            // Single shared FBUF load for BOTH c0 and c1!
            if (fbufReadyPending) {
                wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
                fbufReadyPending = false;
            }
            auto* fSrc = fbufL1Base + (g * kDownTiles + p256) * kTileN;
            PipeBarrier<PIPE_FIX>();
            copy_cbuf_to_fbuf(fbuf_, fSrc, 1, 16, 0, 0);
            PipeBarrier<PIPE_FIX>();

            // Drain prevC0 L1 reads before panel 1 writes prevC0[0..1]; drain prevC1 before panel 3 writes prevC1[0..1]
            if (hasPrevMerge && ((idx == 8U) || (idx == 24U))) {
                set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID4);
                wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID4);
            }

            // At dHalf == 1: fire next-pair DownA (all prevC1 L1 reads issued by idx<=14!) or next-expert lower 256K!
            if (dHalf == 1U) {
                if (issueNextDownAPair && (idx == nextDnTrigIdx)) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
                    IssueDownAPairedSlots(downA8, downAlpha, sortedProbsGm, bucketBase, nFirst0, nRows0, nMPhys0,
                                          prevC1Slots[2], nFirst1, nRows1, nMPhys1, prevC1Slots[3]);
                } else if (!issueNextDownAPair && allowNextWeightPref && (idx == prefTrigIdx)) {
                    PrefetchNextLower256();
                }
            }

            // At g == 0, panel > 0 (idx == 8, 16, 24): scale & save deferred c1 of completed panel (panel - 1)!
            if ((g == 0U) && (panel > 0U)) {
                const uint32_t doneP = panel - 1U;
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                VF_CALL<ScaleExitFP16N256>(sumPtr0, alphaH1Ptr, sumPtr0, c1R0);
                SyncEv0<PIPE_V, PIPE_MTE3>();
                if (c1Split) {
                    wait_flag(PIPE_FIX, PIPE_MTE3, EVENT_ID4);
                }
                CopyUbToL1(workL1Half + outC1[doneP] * kMaxTileElems, sumPtr0, 1U, static_cast<uint16_t>(c1R0 << 4U),
                           0U, 0U);
                if (c1Split) {
                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                    VF_CALL<ScaleExitFP16N256>(sumPtr1, alphaH1Ptr + c1R0, sumPtr1, c1R1);
                    SyncEv0<PIPE_V, PIPE_MTE3>();
                    CopyUbToL1(workL1Half + outC1[doneP] * kMaxTileElems + c1R0 * kTileN, sumPtr1, 1U,
                               static_cast<uint16_t>(c1R1 << 4U), 0U, 0U);
                }
                set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2);
            }

            // Overlapped 8-row 16-chunk merge: 2-bank ping-pong proj (0 MTE1 stall!) + 3-bank depth-2 acc!
            if (doPrefProj) {
                const uint32_t nIdx = idx + 1U;
                const uint32_t npSlot = nIdx & 1U;
                const bool nIsC1 = (nIdx >= prevC0Chunks);
                const uint32_t nLc = nIsC1 ? (nIdx - prevC0Chunks) : nIdx;
                const MergePlan& nMp = nIsC1 ? prevPlan1 : prevPlan0;
                const uint32_t* nSlots = nIsC1 ? prevC1Slots : prevC0Slots;
                if (idx >= 1U) {
                    WaitEv01<PIPE_V, PIPE_MTE1>(npSlot);
                }
                Copy4RollingPanelsToUb(projBase + npSlot * kChunk8Halfs, workL1Half, nSlots, nLc << 3U,
                                       nMp.chunks8[nLc].rCnt);
                SetEv01<PIPE_MTE1, PIPE_V>(npSlot);
            }
            if (doPrefM2) {
                const uint32_t nIdx = idx + 2U;
                const uint32_t nSlot = nIdx % 3U;
                const bool nIsC1 = (nIdx >= prevC0Chunks);
                const uint32_t nLc = nIsC1 ? (nIdx - prevC0Chunks) : nIdx;
                const MergePlan& nMp = nIsC1 ? prevPlan1 : prevPlan0;
                const MergeChunkDesc8& nd = nMp.chunks8[nLc];
                if (nd.rdMode != 0U) {
                    if (m3ToM2[nSlot]) {
                        WaitEvMerge3<PIPE_MTE3, PIPE_MTE2>(nSlot);
                        m3ToM2[nSlot] = false;
                    }
                    auto* nextAcc = accBase + nSlot * kChunk8Halfs;
                    if (hasShared) {
                        IssueMergeMte2N1024<true>(nextAcc, gmOut, gmShDown, nMp, nd, colBase, nLc << 3U);
                    } else {
                        IssueMergeMte2N1024<false>(nextAcc, gmOut, gmShDown, nMp, nd, colBase, nLc << 3U);
                    }
                    SetEvMerge3<PIPE_MTE2, PIPE_V>(nSlot);
                    m2Pending[nSlot] = true;
                }
            }
            if (doMerge) {
                const bool isC1 = (idx >= prevC0Chunks);
                const uint32_t lc = isC1 ? (idx - prevC0Chunks) : idx;
                const MergePlan& mp = isC1 ? prevPlan1 : prevPlan0;
                const MergeChunkDesc8& d = mp.chunks8[lc];
                const uint32_t pSlot = idx & 1U;
                const uint32_t aSlot = idx % 3U;
                const uint32_t rBase = lc << 3U;
                auto* curProj = projBase + pSlot * kChunk8Halfs;
                auto* curAcc = accBase + aSlot * kChunk8Halfs;
                auto* sgPtr = isC1 ? sgPtr1 : sgPtr0;
                WaitEv01<PIPE_MTE1, PIPE_V>(pSlot);
                if (hasShared && (idx == 0U) && sgM2Pending_[prevSb]) {
                    WaitEv67<PIPE_MTE2, PIPE_V>(prevSb);
                    sgM2Pending_[prevSb] = false;
                }
                if (m2Pending[aSlot]) {
                    WaitEvMerge3<PIPE_MTE2, PIPE_V>(aSlot);
                    m2Pending[aSlot] = false;
                } else if (m3ToV[aSlot]) {
                    WaitEvMerge3<PIPE_MTE3, PIPE_V>(aSlot);
                    m3ToV[aSlot] = false;
                }
                if (hasShared) {
                    VF_CALL<MergeOrPack4PanelsN1024<true>>(curAcc, curProj, sgPtr + rBase, d.rCnt, 2048U, d.fhMask);
                } else {
                    VF_CALL<MergeOrPack4PanelsN1024<false>>(curAcc, curProj, sgPtr, d.rCnt, 2048U, d.fhMask);
                }
                if (idx + 2U < prevTotalChunks) {
                    SetEv01<PIPE_V, PIPE_MTE1>(pSlot);
                }
                SyncVToMte3Merge3(aSlot);
                IssueMergeMte3N1024(gmOut, curAcc, mp, d, colBase, rBase);
                if (idx + 3U < prevTotalChunks) {
                    const uint32_t nnIdx = idx + 3U;
                    const bool nnIsC1 = (nnIdx >= prevC0Chunks);
                    const uint32_t nnLc = nnIsC1 ? (nnIdx - prevC0Chunks) : nnIdx;
                    const MergePlan& nnMp = nnIsC1 ? prevPlan1 : prevPlan0;
                    if (nnMp.chunks8[nnLc].rdMode != 0U) {
                        SetEvMerge3<PIPE_MTE3, PIPE_MTE2>(aSlot);
                        m3ToM2[aSlot] = true;
                    } else {
                        SetEvMerge3<PIPE_MTE3, PIPE_V>(aSlot);
                        m3ToV[aSlot] = true;
                    }
                }
            }

            // FixPipe accumulate c0 & c1 into disjoint rolling slots (ZERO BAR.F between c0 and c1!)
            if ((idx == 0U) && reloadA) {
                wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID3);
            }
            auto* partC0_0 = workL1Half + outC0[panel] * kMaxTileElems;
            auto* partC1_0 = workL1Half + outC1[panel] * kMaxTileElems;
            if (g < kDownGroups - 1U) {
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
                FixAccumGroupToL1<kWaveRows64>(partC0_0, partC0_1, cPtr0, g, mPhys0);
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
                FixAccumGroupToL1<kWaveRows64>(partC1_0, partC1_1, cPtr1, g, mPhys1);
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
            } else {
                if (panel > 0U) {
                    wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2);
                }
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
                if (c0Split) {
                    FixAccumFinalToUb<kWaveRows64>(sumPtr0, partC0_0, partC0_1, cPtr0, g, c0R0, mPhys0, 0U);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                    FixAccumFinalToUb<kWaveRows64>(sumPtr1, partC0_0, partC0_1, cPtr0, g, c0R1, mPhys0, c0R0);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                    set_flag(PIPE_FIX, PIPE_MTE3, EVENT_ID4);
                } else {
                    FixAccumFinalToUb<kWaveRows64>(sumPtr0, partC0_0, partC0_1, cPtr0, g, rows0, mPhys0, 0U);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                }
                if (idx + 1U < kTotal) {
                    set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
                }
                // Pipelined split-M c0 scale & save frees SumUb0 while c0R1 finishes, freeing RawUb0 for merge!
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                VF_CALL<ScaleExitFP16N256>(sumPtr0, alphaH0Ptr, sumPtr0, c0R0);
                SyncEv0<PIPE_V, PIPE_MTE3>();
                if (c0Split) {
                    wait_flag(PIPE_FIX, PIPE_MTE3, EVENT_ID4);
                }
                CopyUbToL1(workL1Half + outC0[panel] * kMaxTileElems, sumPtr0, 1U, static_cast<uint16_t>(c0R0 << 4U),
                           0U, 0U);
                set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2);
                if (c0Split) {
                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                    VF_CALL<ScaleExitFP16N256>(sumPtr1, alphaH0Ptr + c0R0, sumPtr1, c0R1);
                    SyncEv0<PIPE_V, PIPE_MTE3>();
                    CopyUbToL1(workL1Half + outC0[panel] * kMaxTileElems + c0R0 * kTileN, sumPtr1, 1U,
                               static_cast<uint16_t>(c0R1 << 4U), 0U, 0U);
                    set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID3);
                }
                wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2);
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
                if (c1Split) {
                    FixAccumFinalToUb<kWaveRows64>(sumPtr0, partC1_0, partC1_1, cPtr1, g, c1R0, mPhys1, 0U);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                    if (c0Split) {
                        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID3);
                    }
                    FixAccumFinalToUb<kWaveRows64>(sumPtr1, partC1_0, partC1_1, cPtr1, g, c1R1, mPhys1, c1R0);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                    set_flag(PIPE_FIX, PIPE_MTE3, EVENT_ID4);
                } else {
                    if (c0Split) {
                        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID3);
                    }
                    FixAccumFinalToUb<kWaveRows64>(sumPtr0, partC1_0, partC1_1, cPtr1, g, rows1, mPhys1, 0U);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                }
                if (idx + 1U < kTotal) {
                    set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
                }
            }
        }

        // For dHalf == 0, drain MTE3->MTE2 BEFORE panel 3 c1 save so dHalf==1's prime GM reads overlap CopyUbToL1!
        if (dHalf == 0U) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        }
        // Scale & save panel 3 c1 (c0 already saved at idx==31!) to outC1[3]
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
        VF_CALL<ScaleExitFP16N256>(sumPtr0, alphaH1Ptr, sumPtr0, c1R0);
        SyncEv0<PIPE_V, PIPE_MTE3>();
        if (c1Split) {
            wait_flag(PIPE_FIX, PIPE_MTE3, EVENT_ID4);
        }
        CopyUbToL1(workL1Half + outC1[3] * kMaxTileElems, sumPtr0, 1U, static_cast<uint16_t>(c1R0 << 4U), 0U, 0U);
        if (c1Split) {
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
            VF_CALL<ScaleExitFP16N256>(sumPtr1, alphaH1Ptr + c1R0, sumPtr1, c1R1);
            SyncEv0<PIPE_V, PIPE_MTE3>();
            CopyUbToL1(workL1Half + outC1[3] * kMaxTileElems + c1R0 * kTileN, sumPtr1, 1U,
                       static_cast<uint16_t>(c1R1 << 4U), 0U, 0U);
        }

        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        if (dHalf != 0U) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
    }

    __aicore__ __attribute__((noinline)) void MergeDownHalfPairedTail(
        GlobalTensor<half>& output, GlobalTensor<half>& sharedDown, bool hasShared, const MergePlan& plan0,
        uint32_t slot0, uint32_t rows0, const uint32_t* slots0, const MergePlan& plan1, uint32_t slot1, uint32_t rows1,
        const uint32_t* slots1, uint32_t dHalf)
    {
        constexpr uint32_t kChunkHalfs = 8192U; // 8 rows x 1024 cols = 16 KiB
        static_assert(6U * kChunkHalfs * sizeof(half) == kSumBytes + kRawBytes);
        const uint32_t colBase = dHalf * kDownHalfCols;
        const uint32_t c0Chunks = (rows0 + 7U) >> 3U;
        const uint32_t c1Chunks = (rows1 + 7U) >> 3U;
        const uint32_t totalChunks = c0Chunks + c1Chunks;
        if (totalChunks == 0U) {
            return;
        }
        auto* mainBase = reinterpret_cast<__ubuf__ half*>(MainUb<half>().GetPhyAddr());
        auto* workL1Half = reinterpret_cast<__cbuf__ half*>(WorkL1<half>().GetPhyAddr());
        auto* sgPtr0 = reinterpret_cast<__ubuf__ half*>(SharedGateUb(slot0).GetPhyAddr());
        auto* sgPtr1 = reinterpret_cast<__ubuf__ half*>(SharedGateUb(slot1).GetPhyAddr());
        auto* gmOut = const_cast<__gm__ half*>(output.GetPhyAddr());
        auto* gmShDown = hasShared ? const_cast<__gm__ half*>(sharedDown.GetPhyAddr()) : nullptr;

        bool m2Pending[4] = {false, false, false, false};
        bool m3ToM2[4] = {false, false, false, false};
        bool m3ToV[4] = {false, false, false, false};

        const uint32_t prime = (totalChunks < 3U) ? totalChunks : 3U;
        for (uint32_t k = 0U; k < prime; ++k) {
            const bool isC1 = (k >= c0Chunks);
            const uint32_t lc = isC1 ? (k - c0Chunks) : k;
            const MergePlan& mp = isC1 ? plan1 : plan0;
            const MergeChunkDesc8& dk = mp.chunks8[lc];
            if (dk.rdMode != 0U) {
                auto* accK = mainBase + (2U + k) * kChunkHalfs;
                if (hasShared) {
                    IssueMergeMte2N1024<true>(accK, gmOut, gmShDown, mp, dk, colBase, lc << 3U);
                } else {
                    IssueMergeMte2N1024<false>(accK, gmOut, gmShDown, mp, dk, colBase, lc << 3U);
                }
                SetEv03<PIPE_MTE2, PIPE_V>(k);
                m2Pending[k] = true;
            }
        }
        {
            const bool isC1 = (0U >= c0Chunks);
            const MergePlan& mp0 = isC1 ? plan1 : plan0;
            const uint32_t* pSlots0 = isC1 ? slots1 : slots0;
            Copy4RollingPanelsToUb(mainBase, workL1Half, pSlots0, 0U, mp0.chunks8[0].rCnt);
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
        }
#pragma unroll 1
        for (uint32_t b = 0U; b < totalChunks; ++b) {
            const bool isC1 = (b >= c0Chunks);
            const uint32_t lc = isC1 ? (b - c0Chunks) : b;
            const MergePlan& mp = isC1 ? plan1 : plan0;
            const MergeChunkDesc8& d = mp.chunks8[lc];
            const uint32_t rBase = lc << 3U;
            const uint32_t pSlot = b & 1U;
            const uint32_t npSlot = pSlot ^ 1U;
            const uint32_t aSlot = b & 3U;

            if (b + 1U < totalChunks) {
                const uint32_t nb = b + 1U;
                const bool nIsC1 = (nb >= c0Chunks);
                const uint32_t nLc = nIsC1 ? (nb - c0Chunks) : nb;
                const MergePlan& nMp = nIsC1 ? plan1 : plan0;
                const MergeChunkDesc8& dn = nMp.chunks8[nLc];
                const uint32_t* nSlots = nIsC1 ? slots1 : slots0;
                if (b >= 1U) {
                    WaitEv01<PIPE_V, PIPE_MTE1>(npSlot);
                }
                Copy4RollingPanelsToUb(mainBase + npSlot * kChunkHalfs, workL1Half, nSlots, nLc << 3U, dn.rCnt);
                SetEv01<PIPE_MTE1, PIPE_V>(npSlot);
            }
            if (b + 3U < totalChunks) {
                const uint32_t nIdx = b + 3U;
                const uint32_t nSlot = nIdx & 3U;
                const bool nIsC1 = (nIdx >= c0Chunks);
                const uint32_t nLc = nIsC1 ? (nIdx - c0Chunks) : nIdx;
                const MergePlan& nMp = nIsC1 ? plan1 : plan0;
                const MergeChunkDesc8& dn = nMp.chunks8[nLc];
                if (dn.rdMode != 0U) {
                    if (m3ToM2[nSlot]) {
                        WaitEv03<PIPE_MTE3, PIPE_MTE2>(nSlot);
                        m3ToM2[nSlot] = false;
                    }
                    auto* nAcc = mainBase + (2U + nSlot) * kChunkHalfs;
                    if (hasShared) {
                        IssueMergeMte2N1024<true>(nAcc, gmOut, gmShDown, nMp, dn, colBase, nLc << 3U);
                    } else {
                        IssueMergeMte2N1024<false>(nAcc, gmOut, gmShDown, nMp, dn, colBase, nLc << 3U);
                    }
                    SetEv03<PIPE_MTE2, PIPE_V>(nSlot);
                    m2Pending[nSlot] = true;
                }
            }
            auto* curProj = mainBase + pSlot * kChunkHalfs;
            auto* curAcc = mainBase + (2U + aSlot) * kChunkHalfs;
            auto* sgPtr = isC1 ? sgPtr1 : sgPtr0;
            WaitEv01<PIPE_MTE1, PIPE_V>(pSlot);
            if (m2Pending[aSlot]) {
                WaitEv03<PIPE_MTE2, PIPE_V>(aSlot);
                m2Pending[aSlot] = false;
            } else if (m3ToV[aSlot]) {
                WaitEv03<PIPE_MTE3, PIPE_V>(aSlot);
                m3ToV[aSlot] = false;
            }
            if (hasShared) {
                VF_CALL<MergeOrPack4PanelsN1024<true>>(curAcc, curProj, sgPtr + rBase, d.rCnt, 2048U, d.fhMask);
            } else {
                VF_CALL<MergeOrPack4PanelsN1024<false>>(curAcc, curProj, sgPtr, d.rCnt, 2048U, d.fhMask);
            }
            if (b + 2U < totalChunks) {
                SetEv01<PIPE_V, PIPE_MTE1>(pSlot);
            }
            SetEv03<PIPE_V, PIPE_MTE3>(aSlot);
            WaitEv03<PIPE_V, PIPE_MTE3>(aSlot);
            IssueMergeMte3N1024(gmOut, curAcc, mp, d, colBase, rBase);
            if (b + 4U < totalChunks) {
                const uint32_t nnIdx = b + 4U;
                const bool nnIsC1 = (nnIdx >= c0Chunks);
                const uint32_t nnLc = nnIsC1 ? (nnIdx - c0Chunks) : nnIdx;
                const MergePlan& nnMp = nnIsC1 ? plan1 : plan0;
                if (nnMp.chunks8[nnLc].rdMode != 0U) {
                    SetEv03<PIPE_MTE3, PIPE_MTE2>(aSlot);
                    m3ToM2[aSlot] = true;
                } else {
                    SetEv03<PIPE_MTE3, PIPE_V>(aSlot);
                    m3ToV[aSlot] = true;
                }
            }
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    }

    template <bool DownIsW3>
    __aicore__ inline void ProjectDown(GlobalTensor<int8_t>& downA8, GlobalTensor<float>& downAlpha,
                                       GlobalTensor<uint8_t>& downW0, GlobalTensor<uint8_t>& downHi1,
                                       GlobalTensor<half>& downFactors, GlobalTensor<uint16_t>& routeTokensGm,
                                       GlobalTensor<float>& sortedProbsGm, GlobalTensor<half>& sortedSharedGateGm,
                                       bool useSortedSg, uint32_t bucketBase, uint32_t live, uint32_t liveTokens,
                                       bool l1DirectDown, const uint32_t* preloadedTokens, WeightLookAhead next,
                                       GlobalTensor<half>& output, GlobalTensor<half>& sharedDown,
                                       GlobalTensor<half>& sharedGateGm, bool hasShared, uint32_t* touched,
                                       uint32_t nextBucket, uint32_t nextRows)
    {
        if (l1DirectDown) {
            BeginWeightPhaseHead<DownIsW3>(downW0, downHi1, downFactors, WeightPhase::DownAll, next);
            if (alphaUbBusy) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                alphaUbBusy = false;
            }
            DataCopy(ProbPairUb(0U), sortedProbsGm[static_cast<uint64_t>(bucketBase)], (live + 7U) & ~7U);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            if (hasShared && useSortedSg) {
                IssueSharedGateSingleToUb(sortedSharedGateGm, bucketBase, 0U, live);
            }
            BeginWeightPhaseW4Upper<DownIsW3>(downW0, WeightPhase::DownAll);
            BeginWeightPhaseTail<DownIsW3>();
            const uint32_t mPhys = WaveMPhys(live);
            MergePlan plan;
            MakeMergePlan(plan, preloadedTokens, live, liveTokens, touched, sharedGateGm, hasShared, 0U,
                          hasShared && !useSortedSg);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            VF_CALL<ScaleDownAlphaToHalf>(reinterpret_cast<__ubuf__ float*>(DownAlphaUb().GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ float*>(ProbPairUb(0U).GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ half*>(AlphaHalfUb().GetPhyAddr()));
            PipeBarrier<PIPE_V>();
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            alphaUbBusy = true;
            if (nextRows != 0U) {
                SyncEv0<PIPE_S, PIPE_MTE2>();
                const uint32_t count = (nextRows < kRoutePage) ? nextRows : kRoutePage;
                DataCopy(MetaUb<uint16_t>()[kMetaTokenOff / sizeof(uint16_t)],
                         routeTokensGm[static_cast<uint64_t>(nextBucket)], (count + 15U) & ~15U);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            }
            RunDownHalfWithMerge(live, mPhys, 0U, false, true, 0U, false, plan, 0U, 0U, 0U, 0U, output, sharedDown,
                                 hasShared, plan, mPhys);
            if (sgM2Pending_[0U]) {
                WaitEv67<PIPE_MTE2, PIPE_V>(0U);
                sgM2Pending_[0U] = false;
            }
            RunDownHalfWithMerge(live, mPhys, 1U, false, true, 1U, true, plan, 0U, live, 0U, 0U, output, sharedDown,
                                 hasShared, plan, mPhys);
            if (alphaUbBusy) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                alphaUbBusy = false;
            }
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            pendingAlphaVToMte2_ = true;
            if (nextRows != 0U) {
                const uint32_t count = (nextRows < kRoutePage) ? nextRows : kRoutePage;
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                routePageBase = nextBucket;
                routePageEnd = nextBucket + count;
            }
            MergeDownHalfTail(output, sharedDown, hasShared, plan, 0U, live, 1U, 1U);
            if (hasShared) {
                if (useSortedSg) {
                    SetEv67<PIPE_V, PIPE_MTE2>(0U);
                    sgVToMte2Busy_[0U] = true;
                } else {
                    SetEv25<PIPE_V, PIPE_S>(0U);
                    sgBusy[0U] = true;
                }
            }
            AdvanceResident();
            return;
        }

        // Mode A (live > 64): V3.5 Paired 2-Cohort 10-Slot Rolling N=1024 Down (ZERO MTE2->S stalls!)
        constexpr uint32_t cohortMax = 64U;
        const uint32_t numCohorts = (live + cohortMax - 1U) / cohortMax;
        const uint32_t numPairs = numCohorts >> 1U;
        const bool hasLone = (numCohorts & 1U) != 0U;
        uint32_t tok0[kWaveRows64];
        uint32_t tok1[kWaveRows64];

        const uint32_t initR0 = cohortMax;
        const uint32_t initR1 = (live - cohortMax < cohortMax) ? (live - cohortMax) : cohortMax;
        const uint32_t initM1 = WaveMPhys(initR1);
        LoadWaveTokens(routeTokensGm, bucketBase, live, 0U, initR0, tok0);
        LoadWaveTokens(routeTokensGm, bucketBase, live, cohortMax, initR1, tok1);

        uint32_t freeSlots[2] = {0U, 1U};
        uint32_t prevC0[4] = {2U, 3U, 4U, 5U};
        uint32_t prevC1[4] = {6U, 7U, 8U, 9U};

        BeginWeightPhaseHead<DownIsW3>(downW0, downHi1, downFactors, WeightPhase::DownAll, next);
        IssueDownAPairedSlots(downA8, downAlpha, sortedProbsGm, bucketBase, 0U, initR0, cohortMax, freeSlots[0],
                              cohortMax, initR1, initM1, freeSlots[1]);
        if (hasShared && useSortedSg) {
            IssueSharedGatePairToUb(sortedSharedGateGm, bucketBase, 0U, 0U, initR0, cohortMax, initR1);
        }
        bool downPrefetched = true;
        BeginWeightPhaseW4Upper<DownIsW3>(downW0, WeightPhase::DownAll);
        BeginWeightPhaseTail<DownIsW3>();

        MergePlan plans[4];
        uint32_t prevRows0 = 0U;
        uint32_t prevRows1 = 0U;
#pragma unroll 1
        for (uint32_t p = 0U; p < numPairs; ++p) {
            const uint32_t first0 = (2U * p) * cohortMax;
            const uint32_t rows0 = cohortMax;
            const uint32_t mPhys0 = cohortMax;
            const uint32_t first1 = first0 + cohortMax;
            const uint32_t rows1 = (live - first1 < cohortMax) ? (live - first1) : cohortMax;
            const uint32_t mPhys1 = WaveMPhys(rows1);
            const bool isLastPair = (p + 1U == numPairs);
            const uint32_t curSb = p & 1U;
            const uint32_t prevSb = curSb ^ 1U;
            const uint32_t curSlotBase = curSb * 2U;
            const uint32_t prevSlotBase = prevSb * 2U;

            if (p > 0U) {
                LoadWaveTokens(routeTokensGm, bucketBase, live, first0, rows0, tok0);
                LoadWaveTokens(routeTokensGm, bucketBase, live, first1, rows1, tok1);
                if (hasShared && useSortedSg) {
                    IssueSharedGatePairToUb(sortedSharedGateGm, bucketBase, curSb, first0, rows0, first1, rows1);
                }
            }
            MakeMergePlanPair(plans[curSlotBase + 0U], tok0, rows0, curSlotBase + 0U, plans[curSlotBase + 1U], tok1,
                              rows1, curSlotBase + 1U, liveTokens, touched, sharedGateGm, hasShared,
                              hasShared && !useSortedSg);
            CacheADownPaired(downA8, downAlpha, sortedProbsGm, bucketBase, first0, rows0, mPhys0, freeSlots[0], first1,
                             rows1, mPhys1, freeSlots[1], downPrefetched);
            downPrefetched = false;

            if (isLastPair && !hasLone && (nextRows != 0U)) {
                SyncEv0<PIPE_S, PIPE_MTE2>();
                const uint32_t count = (nextRows < kRoutePage) ? nextRows : kRoutePage;
                DataCopy(MetaUb<uint16_t>()[kMetaTokenOff / sizeof(uint16_t)],
                         routeTokensGm[static_cast<uint64_t>(nextBucket)], (count + 15U) & ~15U);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            }

            uint32_t nFirst0 = 0U;
            uint32_t nRows0 = 0U;
            uint32_t nMPhys0 = 64U;
            uint32_t nFirst1 = 0U;
            uint32_t nRows1 = 0U;
            uint32_t nMPhys1 = 64U;
            if (!isLastPair) {
                nFirst0 = (2U * (p + 1U)) * cohortMax;
                nRows0 = cohortMax;
                nMPhys0 = cohortMax;
                nFirst1 = nFirst0 + cohortMax;
                nRows1 = (live - nFirst1 < cohortMax) ? (live - nFirst1) : cohortMax;
                nMPhys1 = WaveMPhys(nRows1);
                downPrefetched = true;
            }

#pragma unroll 1
            for (uint32_t dHalf = 0U; dHalf < 2U; ++dHalf) {
                const bool hHasPrev = (dHalf > 0U) || (p > 0U);
                const uint32_t hPrevSlotBase = (dHalf > 0U) ? curSlotBase : prevSlotBase;
                const uint32_t hPrevR0 = (dHalf > 0U) ? rows0 : prevRows0;
                const uint32_t hPrevR1 = (dHalf > 0U) ? rows1 : prevRows1;
                const uint32_t hPrevDHalf = dHalf ^ 1U;
                RunDownHalfPairedWithMerge(
                    rows0, mPhys0, rows1, mPhys1, dHalf, freeSlots, prevC0, prevC1, hHasPrev, plans[hPrevSlotBase + 0U],
                    hPrevSlotBase + 0U, hPrevR0, plans[hPrevSlotBase + 1U], hPrevSlotBase + 1U, hPrevR1, hPrevDHalf,
                    output, sharedDown, hasShared, isLastPair && !hasLone, !isLastPair, downA8, downAlpha,
                    sortedProbsGm, bucketBase, nFirst0, nRows0, nMPhys0, nFirst1, nRows1, nMPhys1);
                const uint32_t nextFree0 = prevC1[2];
                const uint32_t nextFree1 = prevC1[3];
                const uint32_t nextC0[4] = {freeSlots[0], prevC0[0], prevC0[2], prevC1[0]};
                const uint32_t nextC1[4] = {freeSlots[1], prevC0[1], prevC0[3], prevC1[1]};
                for (uint32_t i = 0U; i < 4U; ++i) {
                    prevC0[i] = nextC0[i];
                    prevC1[i] = nextC1[i];
                }
                freeSlots[0] = nextFree0;
                freeSlots[1] = nextFree1;
                if ((dHalf == 0U) && (p > 0U) && hasShared) {
                    if (useSortedSg) {
                        SetEv67<PIPE_V, PIPE_MTE2>(prevSb);
                        sgVToMte2Busy_[prevSb] = true;
                    } else {
                        SetEv25<PIPE_V, PIPE_S>(prevSlotBase + 0U);
                        sgBusy[prevSlotBase + 0U] = true;
                        SetEv25<PIPE_V, PIPE_S>(prevSlotBase + 1U);
                        sgBusy[prevSlotBase + 1U] = true;
                    }
                }
            }
            prevRows0 = rows0;
            prevRows1 = rows1;
        }

        if (alphaUbBusy) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            alphaUbBusy = false;
        }
        if (!hasLone && (nextRows != 0U)) {
            const uint32_t count = (nextRows < kRoutePage) ? nextRows : kRoutePage;
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            routePageBase = nextBucket;
            routePageEnd = nextBucket + count;
        }

        const uint32_t lastSb = (numPairs - 1U) & 1U;
        const uint32_t lastSlotBase = lastSb * 2U;
        MergeDownHalfPairedTail(output, sharedDown, hasShared, plans[lastSlotBase + 0U], lastSlotBase + 0U, prevRows0,
                                prevC0, plans[lastSlotBase + 1U], lastSlotBase + 1U, prevRows1, prevC1, 1U);
        if (hasShared) {
            if (useSortedSg) {
                SetEv67<PIPE_V, PIPE_MTE2>(lastSb);
                sgVToMte2Busy_[lastSb] = true;
            } else {
                SetEv25<PIPE_V, PIPE_S>(lastSlotBase + 0U);
                sgBusy[lastSlotBase + 0U] = true;
                SetEv25<PIPE_V, PIPE_S>(lastSlotBase + 1U);
                sgBusy[lastSlotBase + 1U] = true;
            }
        }

        if (hasLone) {
            const uint32_t loneFirst = (2U * numPairs) * cohortMax;
            const uint32_t loneRows = live - loneFirst;
            const uint32_t loneMPhys = WaveMPhys(loneRows);
            LoadWaveTokens(routeTokensGm, bucketBase, live, loneFirst, loneRows, tok0);
            MakeMergePlan(plans[0U], tok0, loneRows, liveTokens, touched, sharedGateGm, hasShared, 0U,
                          hasShared && !useSortedSg);
            if (hasShared && useSortedSg) {
                IssueSharedGateSingleToUb(sortedSharedGateGm, bucketBase, loneFirst, loneRows);
            }
            CacheADownGrouped(downA8, downAlpha, sortedProbsGm, bucketBase, loneFirst, loneRows, loneMPhys, false);
            if (nextRows != 0U) {
                SyncEv0<PIPE_S, PIPE_MTE2>();
                const uint32_t count = (nextRows < kRoutePage) ? nextRows : kRoutePage;
                DataCopy(MetaUb<uint16_t>()[kMetaTokenOff / sizeof(uint16_t)],
                         routeTokensGm[static_cast<uint64_t>(nextBucket)], (count + 15U) & ~15U);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            }
            RunDownHalfWithMerge(loneRows, loneMPhys, 0U, true, true, 0U, false, plans[0U], 0U, 0U, 0U, 0U, output,
                                 sharedDown, hasShared, plans[0U], loneMPhys);
            if (sgM2Pending_[0U]) {
                WaitEv67<PIPE_MTE2, PIPE_V>(0U);
                sgM2Pending_[0U] = false;
            }
            RunDownHalfWithMerge(loneRows, loneMPhys, 1U, true, true, 1U, true, plans[0U], 0U, loneRows, 0U, 0U, output,
                                 sharedDown, hasShared, plans[0U], loneMPhys);
            if (alphaUbBusy) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                alphaUbBusy = false;
            }
            if (nextRows != 0U) {
                const uint32_t count = (nextRows < kRoutePage) ? nextRows : kRoutePage;
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                routePageBase = nextBucket;
                routePageEnd = nextBucket + count;
            }
            MergeDownHalfTail(output, sharedDown, hasShared, plans[0U], 0U, loneRows, 1U, 1U);
            if (hasShared) {
                if (useSortedSg) {
                    SetEv67<PIPE_V, PIPE_MTE2>(0U);
                    sgVToMte2Busy_[0U] = true;
                } else {
                    SetEv25<PIPE_V, PIPE_S>(0U);
                    sgBusy[0U] = true;
                }
            }
        }

        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        pendingAlphaVToMte2_ = true;
        AdvanceResident();
    }

    __aicore__ inline void ZeroResultRows(GlobalTensor<half>& result, uint32_t startRow, uint32_t totalRows)
    {
        if (startRow >= totalRows) {
            return;
        }
        SyncEv0<PIPE_MTE3, PIPE_V>();
        constexpr uint32_t kChunkRows = kRawBytes / (kHidden * sizeof(half)); // 16 rows = 64 KiB
        auto zeros = RawUb<half>();
        const uint32_t remaining0 = totalRows - startRow;
        const uint32_t fillRows = (remaining0 < kChunkRows) ? remaining0 : kChunkRows;
        Duplicate(zeros, static_cast<half>(0.0f), fillRows * kHidden);
        SyncEv0<PIPE_V, PIPE_MTE3>();
#pragma unroll 1
        for (uint32_t r = startRow; r < totalRows; r += kChunkRows) {
            const uint32_t n = (totalRows - r < kChunkRows) ? (totalRows - r) : kChunkRows;
            DataCopy(result[static_cast<uint64_t>(r) * kHidden], zeros, n * kHidden);
        }
        PipeBarrier<PIPE_MTE3>();
    }

    uint32_t routePageBase = 0xffffffffU;
    uint32_t routePageEnd = 0U;
    GM_ADDR nextBank = nullptr;
    WeightPhase nextPhase = WeightPhase::GateUpHalf0;
    bool nextIsW3 = false;
    bool bL1ReadyPending = false;
    bool bL1UpperReadyPending = false;
    bool fbufReadyPending = false;
    bool lower256Prefetched_ = false;
    bool nextPrefetchedThisPhase_ = false;
    bool sgBusy[4] = {false, false, false, false};
    bool alphaM2Pending_ = false;
    bool pendingAlphaVToMte2_ = false;
    bool sgM2Pending_[2] = {false, false};
    bool sgVToMte2Busy_[2] = {false, false};
    __fbuf__ uint64_t* fbuf_ = nullptr;
    bool alphaUbBusy = false;
    bool pendingUpMte3_ = false;
    bool pendingGateSaveMte3_ = false;
    bool pendingModeBHiddenMte3_ = false;
    bool pendingPairedUpMte3_ = false;
    bool pendingDeferredOvlVToMte2_ = false;
    DeferredHeadEpi deferredEpi_{};
    DeferredPairedC1 deferredPairedC1_{};
};

// ========================== TK=2 (S1a W3_G32 Triple-Wave) Engine ==========================
namespace g32_cfg {

constexpr uint32_t kGatePanelLo2Bytes = kGateGroups * kLo2TileBytes;            // 131,072 B (128 KiB)
constexpr uint32_t kGatePanelHi1Bytes = kGateGroups * kHi1TileBytes;            //  65,536 B ( 64 KiB)
constexpr uint32_t kGatePanelBytes = kGatePanelLo2Bytes + kGatePanelHi1Bytes;   // 196,608 B (192 KiB)
constexpr uint32_t kDownLo2PanelBytes = kDownGroups * kLo2TileBytes;            //  32,768 B ( 32 KiB)
constexpr uint32_t kDownHi1PanelBytes = kDownGroups * kHi1TileBytes;            //  16,384 B ( 16 KiB)
constexpr uint32_t kDownW3PanelBytes = kDownLo2PanelBytes + kDownHi1PanelBytes; //  49,152 B ( 48 KiB)

constexpr uint32_t kG32StageL1Off = 1024U * 1024U - kStageL1Bytes; // 992..1024 KiB
constexpr uint32_t kG32TileElems = kWaveRows32 * kTileN;           // 8,192 half (16 KiB)
constexpr uint32_t kG32A1Bytes = kGateGroups * kMaxATileBytes;     // 128 KiB
constexpr uint32_t kG32A1W0Off = 0U;
constexpr uint32_t kG32GateSaveOff = 3U * kG32A1Bytes;                      // 384..416 KiB
constexpr uint32_t kG32PartOff = kG32GateSaveOff + 2U * kG32TileElems * 2U; // 416..512 KiB
constexpr uint32_t kG32FbufOff = kG32PartOff + 6U * kG32TileElems * 2U;     // 512..576 KiB (64 KiB)
constexpr uint32_t kG32FbufBytes = kGateGroups * kTileN * 8U;               // 65,536 B
constexpr uint32_t kG32UnpB1Off = kG32FbufOff + kG32FbufBytes;              // 576..592 KiB (16 KiB)
constexpr uint32_t kG32UnpB1Bytes = 2U * kS4TileBytes;                      // 16,384 B
constexpr uint32_t kG32WeightOff = kG32UnpB1Off + kG32UnpB1Bytes;           // 592..976 KiB (384 KiB)
constexpr uint32_t kG32WeightBytes = 2U * kGatePanelBytes;                  // 393,216 B
constexpr uint32_t kG32DownOutOff = kG32WeightOff + 2U * kDownW3PanelBytes; // 688..880 KiB
static_assert(kG32WeightOff + kG32WeightBytes <= kG32StageL1Off, "TK=2 L1 exceeds StageL1");
static_assert(kG32DownOutOff + 3U * 4U * kG32TileElems * 2U <= kG32StageL1Off, "TK=2 DownOut exceeds StageL1");

// TK=2 UB Layout (118 KiB <= 128 KiB)
constexpr uint32_t kSumOff = 0U;
constexpr uint32_t kAuxOff = kSumOff + kSumBytes;                   // 32..64 KiB
constexpr uint32_t kUnpSrcOff = kAuxOff + kSumBytes;                // 64..76 KiB (2 * 6 KiB)
constexpr uint32_t kUnpDstOff = kUnpSrcOff + 2U * kUnpSrcTileBytes; // 76..92 KiB (2 * 8 KiB)
constexpr uint32_t kScHalfOff = kUnpDstOff + 2U * kS4TileBytes;     // 92..108 KiB (16 KiB)
constexpr uint32_t kScHalfBytes = kGateGroups * kTileN * 2U;
constexpr uint32_t kMetaOff = kScHalfOff + kScHalfBytes; // 108..118 KiB (10 KiB)
constexpr uint32_t kMetaBytes = 10240U;
static_assert(kMetaOff + kMetaBytes == 120832U && kMetaOff + kMetaBytes <= 131072U, "TK=2 UB exceeds 128 KiB");

constexpr uint32_t kPlanMini = 32U;
constexpr uint32_t kPlanTokBytes = kMaxExperts * kPlanMini * sizeof(uint16_t);
constexpr uint32_t kPlanProbBytes = kMaxExperts * kPlanMini * sizeof(float);
constexpr uint32_t kPlanBankBytes = kPlanTokBytes + kPlanProbBytes;
constexpr uint32_t kPlanPageElems = 1024U;
constexpr uint32_t kPlanPageBytes = kPlanPageElems * sizeof(int32_t);
constexpr uint32_t kPlanBank0Off = 0U;
constexpr uint32_t kPlanBank1Off = kPlanBank0Off + kPlanBankBytes;
constexpr uint32_t kPlanIdsOff = kPlanBank1Off + kPlanBankBytes;
constexpr uint32_t kPlanProbOff = kPlanIdsOff + 2U * kPlanPageBytes;
static_assert(kPlanProbOff + 2U * kPlanPageBytes == 114688U, "TK=2 BuildPlan UB mismatch");

constexpr uint32_t kMetaTokensW0 = 0U;
constexpr uint32_t kMetaTokensW1 = 256U;
constexpr uint32_t kMetaTokensW2 = 512U;
constexpr uint32_t kMetaProbsW0 = 1024U;
constexpr uint32_t kMetaProbsW1 = 1280U;
constexpr uint32_t kMetaProbsW2 = 1536U;
constexpr uint32_t kMetaAlphaW0 = 2048U;
constexpr uint32_t kMetaAlphaW1 = 2304U;
constexpr uint32_t kMetaAlphaW2 = 2560U;
constexpr uint32_t kMetaDownAlphaW0 = 3072U;
constexpr uint32_t kMetaDownAlphaW1 = 3328U;
constexpr uint32_t kMetaDownAlphaW2 = 3584U;
constexpr uint32_t kMetaShGateW0 = 4096U;
constexpr uint32_t kMetaShGateW1 = 4352U;
constexpr uint32_t kMetaShGateW2 = 4608U;
constexpr uint32_t kMetaScratchF32 = 5120U;

} // namespace g32_cfg

struct G32RoutePlan {
    uint32_t bucketBase[kMaxExperts + 1U];
    uint32_t count[kMaxExperts];
};

struct G32WaveMeta {
    uint32_t live = 0U;
    uint32_t mPhys = 0U;
    uint32_t tokens[kWaveRows32];
    uint64_t firstHitMask = 0ULL;
};

struct G32Engine {
    __fbuf__ uint64_t* fbuf_ = nullptr;

    template <class T>
    static __aicore__ inline LocalTensor<T> A1L1(uint32_t wIdx)
    {
        return StaticLocal<TPosition::A1, Hardware::L1, T>(g32_cfg::kG32A1W0Off + wIdx * g32_cfg::kG32A1Bytes,
                                                           g32_cfg::kG32A1Bytes);
    }
    static __aicore__ inline LocalTensor<half> GateSaveL1()
    {
        return StaticLocal<TPosition::A1, Hardware::L1, half>(g32_cfg::kG32GateSaveOff,
                                                              2U * g32_cfg::kG32TileElems * 2U);
    }
    static __aicore__ inline LocalTensor<half> PartL1(uint32_t idx)
    {
        return StaticLocal<TPosition::B1, Hardware::L1, half>(g32_cfg::kG32PartOff + idx * g32_cfg::kG32TileElems * 2U,
                                                              g32_cfg::kG32TileElems * 2U);
    }
    static __aicore__ inline LocalTensor<uint64_t> FbufL1()
    {
        return StaticLocal<TPosition::A1, Hardware::L1, uint64_t>(g32_cfg::kG32FbufOff, g32_cfg::kG32FbufBytes);
    }
    static __aicore__ inline LocalTensor<uint8_t> UnpB1()
    {
        return StaticLocal<TPosition::B1, Hardware::L1, uint8_t>(g32_cfg::kG32UnpB1Off, g32_cfg::kG32UnpB1Bytes);
    }
    static __aicore__ inline LocalTensor<uint8_t> WeightL1()
    {
        return StaticLocal<TPosition::B1, Hardware::L1, uint8_t>(g32_cfg::kG32WeightOff, g32_cfg::kG32WeightBytes);
    }
    static __aicore__ inline LocalTensor<half> DownOutL1(uint32_t wIdx)
    {
        return StaticLocal<TPosition::A1, Hardware::L1, half>(
            g32_cfg::kG32DownOutOff + wIdx * 4U * g32_cfg::kG32TileElems * 2U, 4U * g32_cfg::kG32TileElems * 2U);
    }
    static __aicore__ inline LocalTensor<half> StageL1()
    {
        return StaticLocal<TPosition::A1, Hardware::L1, half>(g32_cfg::kG32StageL1Off, kStageL1Bytes);
    }
    static __aicore__ inline LocalTensor<int8_t> AL0()
    {
        return StaticLocal<TPosition::A2, Hardware::L0A, int8_t>(0U, kA0Bytes);
    }
    static __aicore__ inline LocalTensor<int8_t> BL0()
    {
        return StaticLocal<TPosition::B2, Hardware::L0B, int8_t>(0U, kB0Bytes);
    }
    static __aicore__ inline LocalTensor<int32_t> CL0()
    {
        return StaticLocal<TPosition::CO1, Hardware::L0C, int32_t>(0U, kC0Bytes);
    }
    template <class T>
    static __aicore__ inline LocalTensor<T> SumUb()
    {
        return StaticLocal<TPosition::VECIN, Hardware::UB, T>(g32_cfg::kSumOff, kSumBytes);
    }
    template <class T>
    static __aicore__ inline LocalTensor<T> AuxUb()
    {
        return StaticLocal<TPosition::VECOUT, Hardware::UB, T>(g32_cfg::kAuxOff, kSumBytes);
    }
    static __aicore__ inline LocalTensor<uint8_t> UnpSrcUb(uint32_t slot)
    {
        return StaticLocal<TPosition::VECIN, Hardware::UB, uint8_t>(g32_cfg::kUnpSrcOff + slot * kUnpSrcTileBytes,
                                                                    kUnpSrcTileBytes);
    }
    static __aicore__ inline LocalTensor<uint8_t> UnpDstUb(uint32_t slot)
    {
        return StaticLocal<TPosition::VECOUT, Hardware::UB, uint8_t>(g32_cfg::kUnpDstOff + slot * kS4TileBytes,
                                                                     kS4TileBytes);
    }
    static __aicore__ inline LocalTensor<half> ScHalfUb()
    {
        return StaticLocal<TPosition::VECIN, Hardware::UB, half>(g32_cfg::kScHalfOff, g32_cfg::kScHalfBytes);
    }
    template <class T>
    static __aicore__ inline LocalTensor<T> MetaUb(uint32_t subOff, uint32_t bytes)
    {
        return StaticLocal<TPosition::VECIN, Hardware::UB, T>(g32_cfg::kMetaOff + subOff, bytes);
    }

    __aicore__ inline void Init()
    {
        set_loop3_para(1);
        set_quant_pre(0x3f800000ULL);
        fbuf_ = AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, kTileN);
        set_fpc((reinterpret_cast<uint64_t>(fbuf_) >> 7U) << 8U);
    }

    __aicore__ inline void Deinit() { AscendCUtils::FreeTemporaryFbBuffer<uint64_t>(fbuf_); }

    __aicore__ inline int32_t ReadLastLiveRow(GM_ADDR lastLiveGm)
    {
        auto tmp = MetaUb<int32_t>(g32_cfg::kMetaScratchF32, 64U);
        auto gm = Tensor<int32_t>(lastLiveGm, 1ULL);
        const DataCopyParams cp{1U, 1U, 0U, 0U};
        DataCopy(tmp, gm, cp);
        SyncEv0<PIPE_MTE2, PIPE_S>();
        return tmp.GetValue(0);
    }

    __aicore__ inline void ZeroResultRows(GlobalTensor<half>& resultGm, uint32_t rowStart, uint32_t rowEnd)
    {
        auto z = SumUb<half>();
        Duplicate(z, static_cast<half>(0.f), kMaxTileElems);
        SyncEv0<PIPE_V, PIPE_MTE3>();
        for (uint32_t r = rowStart; r < rowEnd; r += 8U) {
            const uint32_t cnt = (r + 8U <= rowEnd) ? 8U : (rowEnd - r);
            DataCopy(resultGm[static_cast<uint64_t>(r) * kHidden], z, cnt * kHidden);
        }
        SyncEv0<PIPE_MTE3, PIPE_S>();
    }

    __aicore__ inline void StageSharedGateToL1(GlobalTensor<half>& sharedGateGm, uint32_t liveTokens)
    {
        const uint32_t aligned = static_cast<uint32_t>(AlignUp(liveTokens, 16ULL));
        DataCopy(StageL1()[kMaxTokens], sharedGateGm, aligned);
        SyncEv0<PIPE_MTE2, PIPE_MTE1>();
    }

    __aicore__ inline void PrepareRows(GlobalTensor<half>& actGm, GlobalTensor<int8_t>& gateA8Gm, uint32_t liveTokens)
    {
        auto scAlpha = ScHalfUb();
        auto alphaStage = StaticLocal<TPosition::VECOUT, Hardware::UB, half>(g32_cfg::kUnpDstOff, 2U * kS4TileBytes);
        auto scratch = MetaUb<float>(g32_cfg::kMetaScratchF32, 512U);
        const uint32_t nBlks = (liveTokens + 3U) / 4U;
        constexpr uint32_t kChunkBlks = 512U;
        for (uint32_t blkStart = 0U; blkStart < nBlks; blkStart += kChunkBlks) {
            const uint32_t blkEnd = (blkStart + kChunkBlks <= nBlks) ? (blkStart + kChunkBlks) : nBlks;
            const uint32_t chunkBlks = blkEnd - blkStart;
            for (uint32_t lb = 0U; lb < chunkBlks; ++lb) {
                const uint32_t blk = blkStart + lb;
                const uint32_t s = lb & 1U;
                const uint32_t r = blk * 4U;
                const uint32_t cnt = (r + 4U <= liveTokens) ? 4U : (liveTokens - r);
                auto inUb = SumUb<half>()[s * 8192U];
                auto codeUb = AuxUb<int8_t>()[s * 8192U];
                auto alphaUb = alphaStage[lb * 16U];
                if (lb >= 2U) {
                    WaitEv01<PIPE_V, PIPE_MTE2>(s);
                    WaitEv23<PIPE_MTE3, PIPE_V>(s);
                }
                DataCopy(inUb, actGm[static_cast<uint64_t>(r) * kHidden], cnt * kHidden);
                SetEv01<PIPE_MTE2, PIPE_V>(s);
                WaitEv01<PIPE_MTE2, PIPE_V>(s);
                VF_CALL<FastQuantizeHalfToS8Batch2048>(reinterpret_cast<__ubuf__ half*>(inUb.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ int8_t*>(codeUb.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ half*>(alphaUb.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr()), cnt);
                SetEv01<PIPE_V, PIPE_MTE2>(s);
                SetEv45<PIPE_V, PIPE_MTE3>(s);
                WaitEv45<PIPE_V, PIPE_MTE3>(s);
                DataCopy(gateA8Gm[static_cast<uint64_t>(r) * kHidden], codeUb, cnt * kHidden);
                SetEv23<PIPE_MTE3, PIPE_V>(s);
            }
            if (chunkBlks >= 1U) {
                WaitEv01<PIPE_V, PIPE_MTE2>(0U);
                WaitEv23<PIPE_MTE3, PIPE_V>(0U);
            }
            if (chunkBlks >= 2U) {
                WaitEv01<PIPE_V, PIPE_MTE2>(1U);
                WaitEv23<PIPE_MTE3, PIPE_V>(1U);
            }
            SyncEv0<PIPE_V, PIPE_S>();
            for (uint32_t lb = 0U; lb < chunkBlks; ++lb) {
                const uint32_t r = (blkStart + lb) * 4U;
                const uint32_t cnt = (r + 4U <= liveTokens) ? 4U : (liveTokens - r);
                const uint32_t srcBase = lb * 16U;
                for (uint32_t i = 0U; i < cnt; ++i) {
                    scAlpha.SetValue(r + i, alphaStage.GetValue(srcBase + i));
                }
            }
            if (blkEnd < nBlks) {
                SyncEv0<PIPE_S, PIPE_V>();
            }
        }
        SyncEv0<PIPE_S, PIPE_MTE3>();
        const uint32_t aligned = static_cast<uint32_t>(AlignUp(liveTokens, 16ULL));
        DataCopy(StageL1(), scAlpha, aligned);
        SyncEv0<PIPE_MTE3, PIPE_MTE1>();
        SyncEv0<PIPE_MTE3, PIPE_MTE2>();
    }

    __aicore__ inline void BuildPlan(GlobalTensor<int32_t>& idsGm, GlobalTensor<half>& probsHalfGm,
                                     GlobalTensor<float>& probsF32Gm, bool probIsFp16,
                                     GlobalTensor<uint16_t>& routeTokensGm, GlobalTensor<float>& sortedProbsGm,
                                     uint32_t liveTokens, uint32_t numExperts, uint32_t topK, G32RoutePlan& plan)
    {
        for (uint32_t e = 0U; e < numExperts; ++e) {
            plan.count[e] = 0U;
        }
        const uint32_t total = liveTokens * topK;
        constexpr uint32_t kPass1Page = 4096U;
        const uint32_t nPages1 = (total + kPass1Page - 1U) / kPass1Page;
        auto idsUbP0 = SumUb<int32_t>();
        auto idsUbP1 = SumUb<int32_t>()[kPass1Page];
        {
            const uint32_t cnt0 = (kPass1Page <= total) ? kPass1Page : total;
            DataCopy(idsUbP0, idsGm[0], static_cast<uint32_t>(AlignUp(cnt0, 8ULL)));
            SetEv23<PIPE_MTE2, PIPE_S>(0U);
        }
        for (uint32_t p = 0U; p < nPages1; ++p) {
            const uint32_t curS = p & 1U;
            const uint32_t nxtS = curS ^ 1U;
            if (p + 1U < nPages1) {
                if (p >= 1U) {
                    WaitEv23<PIPE_S, PIPE_MTE2>(nxtS);
                }
                const uint32_t nBase = (p + 1U) * kPass1Page;
                const uint32_t nCnt = (nBase + kPass1Page <= total) ? kPass1Page : (total - nBase);
                auto dst = (nxtS == 0U) ? idsUbP0 : idsUbP1;
                DataCopy(dst, idsGm[nBase], static_cast<uint32_t>(AlignUp(nCnt, 8ULL)));
                SetEv23<PIPE_MTE2, PIPE_S>(nxtS);
            }
            WaitEv23<PIPE_MTE2, PIPE_S>(curS);
            const uint32_t base = p * kPass1Page;
            const uint32_t cnt = (base + kPass1Page <= total) ? kPass1Page : (total - base);
            auto src = (curS == 0U) ? idsUbP0 : idsUbP1;
            for (uint32_t i = 0U; i < cnt; ++i) {
                const uint32_t e = static_cast<uint32_t>(src.GetValue(i));
                if (e < numExperts) {
                    plan.count[e]++;
                }
            }
            if (p + 2U < nPages1) {
                SetEv23<PIPE_S, PIPE_MTE2>(curS);
            }
        }
        SyncEv0<PIPE_S, PIPE_MTE2>();

        uint32_t cur = 0U;
        uint32_t writeOff[kMaxExperts];
        for (uint32_t e = 0U; e < numExperts; ++e) {
            plan.bucketBase[e] = cur;
            writeOff[e] = cur;
            cur += static_cast<uint32_t>(AlignUp(plan.count[e], kBucketAlign));
        }
        plan.bucketBase[numExperts] = cur;

        auto tokB0 = StaticLocal<TPosition::VECOUT, Hardware::UB, uint16_t>(g32_cfg::kPlanBank0Off,
                                                                            g32_cfg::kPlanTokBytes);
        auto probB0 = StaticLocal<TPosition::VECOUT, Hardware::UB, float>(
            g32_cfg::kPlanBank0Off + g32_cfg::kPlanTokBytes, g32_cfg::kPlanProbBytes);
        auto tokB1 = StaticLocal<TPosition::VECOUT, Hardware::UB, uint16_t>(g32_cfg::kPlanBank1Off,
                                                                            g32_cfg::kPlanTokBytes);
        auto probB1 = StaticLocal<TPosition::VECOUT, Hardware::UB, float>(
            g32_cfg::kPlanBank1Off + g32_cfg::kPlanTokBytes, g32_cfg::kPlanProbBytes);
        auto idsP0 = StaticLocal<TPosition::VECIN, Hardware::UB, int32_t>(g32_cfg::kPlanIdsOff,
                                                                          g32_cfg::kPlanPageBytes);
        auto idsP1 = StaticLocal<TPosition::VECIN, Hardware::UB, int32_t>(
            g32_cfg::kPlanIdsOff + g32_cfg::kPlanPageBytes, g32_cfg::kPlanPageBytes);
        auto probsH0 = StaticLocal<TPosition::VECIN, Hardware::UB, half>(g32_cfg::kPlanProbOff,
                                                                         g32_cfg::kPlanPageBytes);
        auto probsH1 = StaticLocal<TPosition::VECIN, Hardware::UB, half>(
            g32_cfg::kPlanProbOff + g32_cfg::kPlanPageBytes, g32_cfg::kPlanPageBytes);
        auto probsF0 = StaticLocal<TPosition::VECIN, Hardware::UB, float>(g32_cfg::kPlanProbOff,
                                                                          g32_cfg::kPlanPageBytes);
        auto probsF1 = StaticLocal<TPosition::VECIN, Hardware::UB, float>(
            g32_cfg::kPlanProbOff + g32_cfg::kPlanPageBytes, g32_cfg::kPlanPageBytes);

        uint8_t miniCnt[kMaxExperts];
        uint8_t eBank[kMaxExperts];
        uint32_t busyBits[2][kMaxExperts / 32U];
        for (uint32_t e = 0U; e < numExperts; ++e) {
            miniCnt[e] = 0U;
            eBank[e] = 0U;
        }
        for (uint32_t b = 0U; b < 2U; ++b) {
            for (uint32_t w = 0U; w < kMaxExperts / 32U; ++w) {
                busyBits[b][w] = 0U;
            }
        }
        const uint32_t nPages2 = (total + g32_cfg::kPlanPageElems - 1U) / g32_cfg::kPlanPageElems;
        {
            const uint32_t cnt0 = (g32_cfg::kPlanPageElems <= total) ? g32_cfg::kPlanPageElems : total;
            const uint32_t alignedI = static_cast<uint32_t>(AlignUp(cnt0, 8ULL));
            DataCopy(idsP0, idsGm[0], alignedI);
            if (probIsFp16) {
                DataCopy(probsH0, probsHalfGm[0], static_cast<uint32_t>(AlignUp(cnt0, 16ULL)));
            } else {
                DataCopy(probsF0, probsF32Gm[0], alignedI);
            }
            SetEv23<PIPE_MTE2, PIPE_S>(0U);
        }
        uint32_t curTok = 0U;
        uint32_t curK = 0U;
        for (uint32_t p = 0U; p < nPages2; ++p) {
            const uint32_t curS = p & 1U;
            const uint32_t nxtS = curS ^ 1U;
            if (p + 1U < nPages2) {
                if (p >= 1U) {
                    WaitEv23<PIPE_S, PIPE_MTE2>(nxtS);
                }
                const uint32_t nBase = (p + 1U) * g32_cfg::kPlanPageElems;
                const uint32_t nCnt = (nBase + g32_cfg::kPlanPageElems <= total) ? g32_cfg::kPlanPageElems :
                                                                                   (total - nBase);
                const uint32_t alignedI = static_cast<uint32_t>(AlignUp(nCnt, 8ULL));
                auto dstIds = (nxtS == 0U) ? idsP0 : idsP1;
                DataCopy(dstIds, idsGm[nBase], alignedI);
                if (probIsFp16) {
                    auto dstH = (nxtS == 0U) ? probsH0 : probsH1;
                    DataCopy(dstH, probsHalfGm[nBase], static_cast<uint32_t>(AlignUp(nCnt, 16ULL)));
                } else {
                    auto dstF = (nxtS == 0U) ? probsF0 : probsF1;
                    DataCopy(dstF, probsF32Gm[nBase], alignedI);
                }
                SetEv23<PIPE_MTE2, PIPE_S>(nxtS);
            }
            WaitEv23<PIPE_MTE2, PIPE_S>(curS);
            const uint32_t base = p * g32_cfg::kPlanPageElems;
            const uint32_t cnt = (base + g32_cfg::kPlanPageElems <= total) ? g32_cfg::kPlanPageElems : (total - base);
            auto srcIds = (curS == 0U) ? idsP0 : idsP1;
            auto srcH = (curS == 0U) ? probsH0 : probsH1;
            auto srcF = (curS == 0U) ? probsF0 : probsF1;
            for (uint32_t i = 0U; i < cnt; ++i) {
                const uint32_t tok = curTok;
                if (++curK == topK) {
                    curK = 0U;
                    ++curTok;
                }
                const uint32_t e = static_cast<uint32_t>(srcIds.GetValue(i));
                if (e >= numExperts) {
                    continue;
                }
                const float prob = probIsFp16 ? static_cast<float>(srcH.GetValue(i)) : srcF.GetValue(i);
                const uint32_t b = static_cast<uint32_t>(eBank[e]);
                const uint32_t mc = static_cast<uint32_t>(miniCnt[e]);
                const uint32_t off = e * g32_cfg::kPlanMini + mc;
                if (b == 0U) {
                    tokB0.SetValue(off, static_cast<uint16_t>(tok));
                    probB0.SetValue(off, prob);
                } else {
                    tokB1.SetValue(off, static_cast<uint16_t>(tok));
                    probB1.SetValue(off, prob);
                }
                if (mc + 1U == g32_cfg::kPlanMini) {
                    SyncEv0<PIPE_S, PIPE_MTE3>();
                    if (b == 0U) {
                        DataCopy(routeTokensGm[writeOff[e]], tokB0[e * g32_cfg::kPlanMini], g32_cfg::kPlanMini);
                        DataCopy(sortedProbsGm[writeOff[e]], probB0[e * g32_cfg::kPlanMini], g32_cfg::kPlanMini);
                    } else {
                        DataCopy(routeTokensGm[writeOff[e]], tokB1[e * g32_cfg::kPlanMini], g32_cfg::kPlanMini);
                        DataCopy(sortedProbsGm[writeOff[e]], probB1[e * g32_cfg::kPlanMini], g32_cfg::kPlanMini);
                    }
                    writeOff[e] += g32_cfg::kPlanMini;
                    miniCnt[e] = 0U;
                    const uint32_t wd = e >> 5U;
                    const uint32_t bt = 1U << (e & 31U);
                    busyBits[b][wd] |= bt;
                    const uint32_t nb = b ^ 1U;
                    eBank[e] = static_cast<uint8_t>(nb);
                    if ((busyBits[nb][wd] & bt) != 0U) {
                        SyncEv0<PIPE_MTE3, PIPE_S>();
                        for (uint32_t ww = 0U; ww < kMaxExperts / 32U; ++ww) {
                            busyBits[0][ww] = 0U;
                            busyBits[1][ww] = 0U;
                        }
                    }
                } else {
                    miniCnt[e] = static_cast<uint8_t>(mc + 1U);
                }
            }
            if (p + 2U < nPages2) {
                SetEv23<PIPE_S, PIPE_MTE2>(curS);
            }
        }
        SyncEv0<PIPE_S, PIPE_MTE3>();
        for (uint32_t e = 0U; e < numExperts; ++e) {
            if (miniCnt[e] > 0U) {
                const uint32_t flushCnt = static_cast<uint32_t>(AlignUp(miniCnt[e], kBucketAlign));
                if (eBank[e] == 0U) {
                    DataCopy(routeTokensGm[writeOff[e]], tokB0[e * g32_cfg::kPlanMini], flushCnt);
                    DataCopy(sortedProbsGm[writeOff[e]], probB0[e * g32_cfg::kPlanMini], flushCnt);
                } else {
                    DataCopy(routeTokensGm[writeOff[e]], tokB1[e * g32_cfg::kPlanMini], flushCnt);
                    DataCopy(sortedProbsGm[writeOff[e]], probB1[e * g32_cfg::kPlanMini], flushCnt);
                }
            }
        }
        SyncEv0<PIPE_MTE3, PIPE_MTE2>();
        SyncEv0<PIPE_MTE3, PIPE_S>();
        SyncEv0<PIPE_MTE3, PIPE_V>();
    }

    __aicore__ inline void FixAccumGroupToL1(__cbuf__ half* bank0, __cbuf__ half* bank1, __cc__ int32_t* cSrc,
                                             uint32_t g, uint32_t mPhys, uint32_t cSrcStrideM)
    {
        if (g > 0U) {
            auto* prev = ((g & 1U) != 0U) ? bank0 : bank1;
            set_elt_src_para(((reinterpret_cast<uint64_t>(prev) >> 5U) << 16U) | static_cast<uint64_t>(kWaveRows32));
        }
        auto* dst = ((g & 1U) == 0U) ? bank0 : bank1;
        copy_matrix_cc_to_cbuf(dst, cSrc, 0, static_cast<uint16_t>(kTileN), static_cast<uint16_t>(mPhys),
                               kWaveRows32 * 16U, static_cast<uint16_t>(cSrcStrideM), 0, 0,
                               static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, false, 0, 0, false, false,
                               static_cast<uint8_t>(g != 0U), 0, false, false, false);
    }

    __aicore__ inline void FixAccumFinalToUb(__ubuf__ half* dstUb, __cbuf__ half* bank0, __cbuf__ half* bank1,
                                             __cc__ int32_t* cSrc, uint32_t g, uint32_t mAct, uint32_t cSrcStrideM)
    {
        auto* prev = ((g & 1U) != 0U) ? bank0 : bank1;
        set_elt_src_para(((reinterpret_cast<uint64_t>(prev) >> 5U) << 16U) | static_cast<uint64_t>(kWaveRows32));
        copy_matrix_cc_to_ub(dstUb, cSrc, 0, static_cast<uint16_t>(kTileN), static_cast<uint16_t>(mAct),
                             static_cast<uint16_t>(kTileN), static_cast<uint16_t>(cSrcStrideM), 0, 0,
                             static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, true, 0, 0, false, false,
                             static_cast<uint8_t>(1U), 0, false, false, false);
    }

    __aicore__ inline void EncodeTileScalesToFbuf(uint32_t numGroups)
    {
        auto scHalf = ScHalfUb();
        auto dstU32 = StaticLocal<TPosition::VECOUT, Hardware::UB, uint32_t>(g32_cfg::kSumOff, 2U * kSumBytes);
        auto dstU64 = StaticLocal<TPosition::VECOUT, Hardware::UB, uint64_t>(g32_cfg::kSumOff, 2U * kSumBytes);
        DataCopyEnhancedParams l1Layout{};
        l1Layout.blockMode = BlockMode::BLOCK_MODE_VECTOR;
        VF_CALL<EncodeVdeqFbufFromHalfVF>(reinterpret_cast<__ubuf__ uint32_t*>(dstU32.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ half*>(scHalf.GetPhyAddr()), numGroups * kTileN);
        SyncEv0<PIPE_V, PIPE_MTE3>();
        const DataCopyParams cp{1U, static_cast<uint16_t>((numGroups * kTileN * 8U) / 32U), 0U, 0U};
        DataCopy(FbufL1(), dstU64, cp, l1Layout);
        SyncEv0<PIPE_MTE3, PIPE_FIX>();
    }

    __aicore__ inline void QueueGateW3Panel(GlobalTensor<uint8_t>& lo2Gm, GlobalTensor<uint8_t>& hi1Gm, uint32_t tile,
                                            uint32_t wSlot)
    {
        auto dst = WeightL1()[wSlot * g32_cfg::kGatePanelBytes];
        const DataCopyParams cpLo{static_cast<uint16_t>(kGateGroups), 128U, 384U, 0U};
        DataCopy(dst, lo2Gm[static_cast<uint64_t>(tile) * kLo2TileBytes], cpLo);
        const DataCopyParams cpHi{static_cast<uint16_t>(kGateGroups), 64U, 192U, 0U};
        DataCopy(dst[g32_cfg::kGatePanelLo2Bytes], hi1Gm[static_cast<uint64_t>(tile) * kHi1TileBytes], cpHi);
        SetEv67<PIPE_MTE2, PIPE_MTE1>(wSlot);
    }

    __aicore__ inline void QueueDownW3Panel(GlobalTensor<uint8_t>& dnLo2Gm, GlobalTensor<uint8_t>& dnHi1Gm,
                                            uint32_t tile, uint32_t wSlot)
    {
        auto dst = WeightL1()[wSlot * g32_cfg::kDownW3PanelBytes];
        const DataCopyParams cpLo{static_cast<uint16_t>(kDownGroups), 128U, 896U, 0U};
        DataCopy(dst, dnLo2Gm[static_cast<uint64_t>(tile) * kLo2TileBytes], cpLo);
        const DataCopyParams cpHi{static_cast<uint16_t>(kDownGroups), 64U, 448U, 0U};
        DataCopy(dst[g32_cfg::kDownLo2PanelBytes], dnHi1Gm[static_cast<uint64_t>(tile) * kHi1TileBytes], cpHi);
        SetEv67<PIPE_MTE2, PIPE_MTE1>(wSlot);
    }

    template <uint32_t K>
    __aicore__ inline void PackA1FromUbOrGm(LocalTensor<int8_t> a1, GlobalTensor<int8_t>& gmA8, const uint32_t* tokens,
                                            LocalTensor<int8_t> ubA8, bool fromGm, uint32_t live, uint32_t mPhys)
    {
        constexpr uint32_t kGroups = K / kGroupK;
        const uint32_t mbCount = mPhys / 16U;
        const uint32_t aTileBytes = (2U * mPhys) * kGroupK;
        auto zeroUb = AuxUb<int32_t>();
        Duplicate(zeroUb, static_cast<int32_t>(0), 4096U);
        SyncEv0<PIPE_V, PIPE_MTE3>();
        const uint32_t totalBytes = kGroups * aTileBytes;
        for (uint32_t off = 0U; off < totalBytes; off += 16384U) {
            const uint32_t chunk = (off + 16384U <= totalBytes) ? 16384U : (totalBytes - off);
            DataCopy(a1[off], AuxUb<int8_t>(), chunk);
        }
        SyncEv0<PIPE_MTE3, PIPE_MTE2>();
        SyncEv0<PIPE_MTE3, PIPE_V>();

        auto* dstBase = reinterpret_cast<__cbuf__ uint8_t*>(a1.GetPhyAddr());
        const uint16_t srcGap32B = static_cast<uint16_t>(K / 32U - 1U);
        for (uint32_t mb = 0U; mb < mbCount; ++mb) {
            const uint32_t r0 = mb * 16U;
            const uint32_t cnt = (r0 + 16U <= live) ? 16U : ((r0 < live) ? (live - r0) : 0U);
            if (cnt == 0U) {
                continue;
            }
            auto* srcBase = reinterpret_cast<__ubuf__ uint8_t*>(fromGm ? SumUb<int8_t>().GetPhyAddr() :
                                                                         ubA8[r0 * K].GetPhyAddr());
            if (fromGm) {
                auto tmp = SumUb<int8_t>();
                for (uint32_t i = 0U; i < cnt; ++i) {
                    DataCopy(tmp[i * K], gmA8[static_cast<uint64_t>(tokens[r0 + i]) * K], K);
                }
                SyncEv0<PIPE_MTE2, PIPE_MTE3>();
            }
            for (uint32_t g = 0U; g < kGroups; ++g) {
                const uint32_t dstSub0 = g * aTileBytes + (mb * 2U) * 512U;
                copy_ubuf_to_cbuf(dstBase + dstSub0, srcBase + g * kGroupK, 0, static_cast<uint16_t>(cnt), 1U,
                                  srcGap32B, 0U);
                const uint32_t dstSub1 = g * aTileBytes + ((mbCount + mb) * 2U + 1U) * 512U;
                copy_ubuf_to_cbuf(dstBase + dstSub1, srcBase + g * kGroupK + 32U, 0, static_cast<uint16_t>(cnt), 1U,
                                  srcGap32B, 0U);
            }
            SyncEv0<PIPE_MTE3, PIPE_MTE2>();
        }
        SyncEv0<PIPE_MTE3, PIPE_MTE1>();
    }

    __aicore__ inline void LoadWaveMeta(G32WaveMeta& w, uint32_t tokUbOff, uint32_t probUbOff, uint32_t alphaUbOff,
                                        uint32_t shGateUbOff, GlobalTensor<uint16_t>& routeTokensGm,
                                        GlobalTensor<float>& sortedProbsGm, uint32_t bucketOff, uint32_t live,
                                        uint32_t liveTokens, bool hasShared, uint32_t* touched)
    {
        w.live = live;
        w.mPhys = static_cast<uint32_t>(AlignUp(live, kMinWaveRows));
        w.firstHitMask = 0ULL;
        auto tokUb = MetaUb<uint16_t>(tokUbOff, 256U);
        auto probUb = MetaUb<float>(probUbOff, 256U);
        auto alphaUb = MetaUb<half>(alphaUbOff, 256U);
        auto shGateUb = MetaUb<half>(shGateUbOff, 256U);
        const uint32_t alignedLive = static_cast<uint32_t>(AlignUp(live, 16ULL));
        DataCopy(tokUb, routeTokensGm[bucketOff], alignedLive);
        DataCopy(probUb, sortedProbsGm[bucketOff], alignedLive);
        SyncEv0<PIPE_MTE2, PIPE_S>();
        uint32_t minTok = liveTokens;
        uint32_t maxTok = 0U;
        for (uint32_t r = 0U; r < live; ++r) {
            const uint32_t tok = static_cast<uint32_t>(tokUb.GetValue(r));
            w.tokens[r] = tok;
            if (tok < minTok) {
                minTok = tok;
            }
            if (tok > maxTok) {
                maxTok = tok;
            }
            const uint32_t wd = tok >> 5U;
            const uint32_t bt = 1U << (tok & 31U);
            if ((touched[wd] & bt) == 0U) {
                w.firstHitMask |= (1ULL << r);
                touched[wd] |= bt;
            }
        }
        if (live > 0U) {
            const uint32_t spanStart = minTok & ~15U;
            const uint32_t spanEnd = static_cast<uint32_t>(AlignUp(maxTok + 1U, 16ULL));
            const uint32_t stageCopyLen = spanEnd - spanStart;
            auto tmp = SumUb<half>();
            DataCopy(tmp, StageL1()[spanStart], stageCopyLen);
            if (hasShared) {
                DataCopy(tmp[kMaxTokens], StageL1()[kMaxTokens + spanStart], stageCopyLen);
            }
            SyncEv0<PIPE_MTE1, PIPE_S>();
            for (uint32_t r = 0U; r < live; ++r) {
                const uint32_t idx = w.tokens[r] - spanStart;
                alphaUb.SetValue(r, tmp.GetValue(idx));
                if (hasShared) {
                    shGateUb.SetValue(r, tmp.GetValue(kMaxTokens + idx));
                }
            }
        }
        SyncEv0<PIPE_S, PIPE_V>();
        SyncEv0<PIPE_S, PIPE_MTE1>();
    }

    __aicore__ inline void MergeDownHalf1024(LocalTensor<half> downOutL1, const G32WaveMeta& w, uint32_t shGateUbOff,
                                             uint32_t halfColOff, GlobalTensor<half>& resultGm,
                                             GlobalTensor<half>& sharedDownGm, bool hasShared)
    {
        auto shGateUb = MetaUb<half>(shGateUbOff, 256U);
        auto* l1Base = reinterpret_cast<__cbuf__ half*>(downOutL1.GetPhyAddr());
        const uint32_t nBlks = (w.live + 7U) / 8U;
        for (uint32_t blk = 0U; blk < nBlks; ++blk) {
            const uint32_t s = blk & 1U;
            const uint32_t r0 = blk * 8U;
            const uint32_t cnt = (r0 + 8U <= w.live) ? 8U : (w.live - r0);
            auto projUb = SumUb<half>()[s * 8192U];
            auto accUb = AuxUb<half>()[s * 8192U];
            auto* ubProj = reinterpret_cast<__ubuf__ half*>(projUb.GetPhyAddr());
            if (blk >= 2U) {
                WaitEv45<PIPE_V, PIPE_MTE1>(s);
                WaitEv23<PIPE_MTE3, PIPE_MTE2>(s);
            }
            for (uint32_t p = 0U; p < 4U; ++p) {
                copy_cbuf_to_ubuf(
                    reinterpret_cast<__ubuf__ uint8_t*>(ubProj + p * kTileN),
                    reinterpret_cast<__cbuf__ uint8_t*>(l1Base + p * g32_cfg::kG32TileElems + r0 * kTileN), 0,
                    static_cast<uint16_t>(cnt), 16U, 0U, 48U);
            }
            SetEv01<PIPE_MTE1, PIPE_V>(s);
            for (uint32_t i = 0U; i < cnt;) {
                const uint32_t r = r0 + i;
                const bool isFirst = (((w.firstHitMask >> r) & 1ULL) != 0ULL);
                if (isFirst && !hasShared) {
                    ++i;
                    continue;
                }
                uint32_t run = 1U;
                while ((i + run < cnt) && (w.tokens[r + run] == w.tokens[r] + run) &&
                       ((((w.firstHitMask >> (r + run)) & 1ULL) != 0ULL) == isFirst)) {
                    ++run;
                }
                const uint64_t gmOff = static_cast<uint64_t>(w.tokens[r]) * kHidden + halfColOff;
                const DataCopyParams cpRun{static_cast<uint16_t>(run), 64U, 64U, 0U};
                if (isFirst) {
                    DataCopy(accUb[i * 1024U], sharedDownGm[gmOff], cpRun);
                } else {
                    DataCopy(accUb[i * 1024U], resultGm[gmOff], cpRun);
                }
                i += run;
            }
            SetEv23<PIPE_MTE2, PIPE_V>(s);
            WaitEv01<PIPE_MTE1, PIPE_V>(s);
            WaitEv23<PIPE_MTE2, PIPE_V>(s);
            const uint64_t subMask = (w.firstHitMask >> r0);
            if (hasShared) {
                VF_CALL<MergeHalfRow1024VF<true>>(reinterpret_cast<__ubuf__ half*>(accUb.GetPhyAddr()), ubProj,
                                                  reinterpret_cast<__ubuf__ half*>(shGateUb[r0].GetPhyAddr()), cnt,
                                                  subMask);
            } else {
                VF_CALL<MergeHalfRow1024VF<false>>(reinterpret_cast<__ubuf__ half*>(accUb.GetPhyAddr()), ubProj,
                                                   reinterpret_cast<__ubuf__ half*>(shGateUb[r0].GetPhyAddr()), cnt,
                                                   subMask);
            }
            SetEv45<PIPE_V, PIPE_MTE1>(s);
            SetEv67<PIPE_V, PIPE_MTE3>(s);
            WaitEv67<PIPE_V, PIPE_MTE3>(s);
            for (uint32_t i = 0U; i < cnt;) {
                const uint32_t r = r0 + i;
                uint32_t run = 1U;
                while ((i + run < cnt) && (w.tokens[r + run] == w.tokens[r] + run)) {
                    ++run;
                }
                const DataCopyParams cpOut{static_cast<uint16_t>(run), 64U, 0U, 64U};
                DataCopy(resultGm[static_cast<uint64_t>(w.tokens[r]) * kHidden + halfColOff], accUb[i * 1024U], cpOut);
                i += run;
            }
            SetEv23<PIPE_MTE3, PIPE_MTE2>(s);
        }
        if (nBlks >= 1U) {
            WaitEv45<PIPE_V, PIPE_MTE1>(0U);
            WaitEv23<PIPE_MTE3, PIPE_MTE2>(0U);
        }
        if (nBlks >= 2U) {
            WaitEv45<PIPE_V, PIPE_MTE1>(1U);
            WaitEv23<PIPE_MTE3, PIPE_MTE2>(1U);
        }
        SyncEv0<PIPE_MTE3, PIPE_MTE1>();
        SyncEv0<PIPE_MTE3, PIPE_V>();
        SyncEv0<PIPE_MTE3, PIPE_MTE2>();
        SyncEv0<PIPE_MTE1, PIPE_MTE2>();
    }

    template <uint32_t KBlocks, uint32_t NumTiles, uint32_t PanelBytes, uint32_t PanelLo2Bytes>
    __aicore__ inline void RunTileTriple(uint32_t tile, uint32_t wSlot, const G32WaveMeta& w0, const G32WaveMeta& w1,
                                         const G32WaveMeta& w2, GlobalTensor<uint8_t>& lo2Gm,
                                         GlobalTensor<uint8_t>& hi1Gm, GlobalTensor<half>& scaleGm,
                                         uint32_t scaleGap32B)
    {
        const bool hasW1 = (w1.live > 0U);
        const bool hasW2 = (w2.live > 0U);
        auto* p00 = reinterpret_cast<__cbuf__ half*>(PartL1(0U).GetPhyAddr());
        auto* p01 = reinterpret_cast<__cbuf__ half*>(PartL1(1U).GetPhyAddr());
        auto* p10 = reinterpret_cast<__cbuf__ half*>(PartL1(2U).GetPhyAddr());
        auto* p11 = reinterpret_cast<__cbuf__ half*>(PartL1(3U).GetPhyAddr());
        auto* p20 = reinterpret_cast<__cbuf__ half*>(PartL1(4U).GetPhyAddr());
        auto* p21 = reinterpret_cast<__cbuf__ half*>(PartL1(5U).GetPhyAddr());
        auto* fbufL1Base = reinterpret_cast<__cbuf__ uint64_t*>(FbufL1().GetPhyAddr());
        auto* sum0Ptr = reinterpret_cast<__ubuf__ half*>(SumUb<half>().GetPhyAddr());
        auto* sum1Ptr = reinterpret_cast<__ubuf__ half*>(SumUb<half>()[g32_cfg::kG32TileElems].GetPhyAddr());
        auto* aux0Ptr = reinterpret_cast<__ubuf__ half*>(AuxUb<half>().GetPhyAddr());
        constexpr uint16_t kFbufBursts = static_cast<uint16_t>(kTileN * sizeof(uint64_t) / 128U);
        const uint32_t totalSubG = 2U * KBlocks;

        const uint32_t mD0 = 2U * w0.mPhys;
        const uint32_t mD1 = 2U * w1.mPhys;
        const uint32_t mD2 = 2U * w2.mPhys;
        const uint32_t aTile0 = mD0 * kGroupK;
        const uint32_t aTile1 = mD1 * kGroupK;
        const uint32_t aTile2 = mD2 * kGroupK;
        const LoadData2DParams loadA0{0U, static_cast<uint8_t>(aTile0 / 512U), 1U, 0U, 0U, false, 0U};
        const LoadData2DParams loadA1{0U, static_cast<uint8_t>(aTile1 / 512U), 1U, 0U, 0U, false, 0U};
        const LoadData2DParams loadA2{0U, static_cast<uint8_t>(aTile2 / 512U), 1U, 0U, 0U, false, 0U};
        const LoadData2DParams loadB16{0U, static_cast<uint8_t>(kFracsPerTile), 1U, 0U, 0U, false, 0U};

        auto a1W0 = A1L1<int8_t>(0U);
        auto a1W1 = (KBlocks == kGateGroups) ? A1L1<int8_t>(1U) : A1L1<int8_t>(0U)[32768U];
        auto a1W2 = (KBlocks == kGateGroups) ? A1L1<int8_t>(2U) : A1L1<int8_t>(0U)[65536U];
        auto* wPanelPtr = reinterpret_cast<__cbuf__ uint8_t*>(WeightL1()[wSlot * PanelBytes].GetPhyAddr());
        auto* uSrc0 = reinterpret_cast<__ubuf__ uint8_t*>(UnpSrcUb(0U).GetPhyAddr());
        auto* uDst0 = reinterpret_cast<__ubuf__ uint8_t*>(UnpDstUb(0U).GetPhyAddr());
        auto unpB1 = UnpB1();
        auto* unpB1Ptr = reinterpret_cast<__cbuf__ uint8_t*>(unpB1.GetPhyAddr());

        bool weightWaited = false;
        for (uint32_t gBase = 0U; gBase < KBlocks; gBase += 16U) {
            const uint32_t gCnt = (gBase + 16U <= KBlocks) ? 16U : (KBlocks - gBase);
            const uint32_t subCnt = 2U * gCnt;
            const uint64_t scOff = static_cast<uint64_t>(2U * gBase) * (NumTiles * kTileN) +
                                   static_cast<uint64_t>(tile) * kTileN;
            const DataCopyParams cpSc{static_cast<uint16_t>(subCnt), 16U, static_cast<uint16_t>(scaleGap32B), 0U};
            DataCopy(ScHalfUb(), scaleGm[scOff], cpSc);
            SyncEv0<PIPE_MTE2, PIPE_V>();
            EncodeTileScalesToFbuf(subCnt);

            if (!weightWaited) {
                WaitEv67<PIPE_MTE2, PIPE_MTE1>(wSlot);
                if (tile + 1U < NumTiles) {
                    if constexpr (KBlocks == kGateGroups) {
                        QueueGateW3Panel(lo2Gm, hi1Gm, tile + 1U, wSlot ^ 1U);
                    } else {
                        QueueDownW3Panel(lo2Gm, hi1Gm, tile + 1U, wSlot ^ 1U);
                    }
                }
                weightWaited = true;
            }

            CopyPanelFromL1Raw(uSrc0, wPanelPtr + gBase * kLo2TileBytes,
                               wPanelPtr + PanelLo2Bytes + gBase * kHi1TileBytes);
            SyncEv0<PIPE_MTE1, PIPE_V>();
            UnpackPanelW3Raw(uDst0, uSrc0);
            SyncEv0<PIPE_V, PIPE_MTE1>();
            SyncEv0<PIPE_V, PIPE_MTE3>();
            StorePanelToL1Raw(unpB1Ptr, uDst0);
            SyncEv0<PIPE_MTE3, PIPE_MTE1>();
            SyncEv0<PIPE_MTE3, PIPE_V>();

#pragma unroll 1
            for (uint32_t lg = 0U; lg < gCnt; ++lg) {
                const uint32_t g = gBase + lg;
                const uint32_t slot = lg & 1U;
                const uint32_t sg0 = 2U * g;
                const uint32_t sg1 = sg0 + 1U;
                const bool isFinal = (sg1 + 1U == totalSubG);

                if (lg >= 1U) {
                    WaitEv23<PIPE_MTE3, PIPE_MTE1>(slot);
                }
                LoadData(BL0(), unpB1[slot * kS4TileBytes].ReinterpretCast<int8_t>(), loadB16);
                SetEv23<PIPE_MTE1, PIPE_MTE3>(slot);

                LoadData(AL0(), a1W0[g * aTile0], loadA0);
                if (hasW1) {
                    LoadData(AL0()[kMaxATileBytes], a1W1[g * aTile1], loadA1);
                }
                SyncEv0<PIPE_MTE1, PIPE_M>();

                auto c0 = CL0();
                auto c1 = CL0()[kMaxTileElems];
                MadS8S4Safe(reinterpret_cast<__cc__ int32_t*>(c0.GetPhyAddr()),
                            reinterpret_cast<__ca__ int8_t*>(AL0().GetPhyAddr()),
                            reinterpret_cast<__cb__ void*>(BL0().GetPhyAddr()), mD0);
                if (hasW1) {
                    MadS8S4Safe(reinterpret_cast<__cc__ int32_t*>(c1.GetPhyAddr()),
                                reinterpret_cast<__ca__ int8_t*>(AL0()[kMaxATileBytes].GetPhyAddr()),
                                reinterpret_cast<__cb__ void*>(BL0().GetPhyAddr()), mD1);
                }
                SetEv45<PIPE_M, PIPE_FIX>(0U);

                if (lg + 1U < gCnt) {
                    const uint32_t nextSlot = (lg + 1U) & 1U;
                    if (lg >= 1U) {
                        WaitEv23<PIPE_MTE1, PIPE_MTE3>(nextSlot);
                    }
                    CopyPanelFromL1Raw(uSrc0, wPanelPtr + (g + 1U) * kLo2TileBytes,
                                       wPanelPtr + PanelLo2Bytes + (g + 1U) * kHi1TileBytes);
                    SyncEv0<PIPE_MTE1, PIPE_V>();
                    UnpackPanelW3Raw(uDst0, uSrc0);
                    SyncEv0<PIPE_V, PIPE_MTE1>();
                    SyncEv0<PIPE_V, PIPE_MTE3>();
                    StorePanelToL1Raw(unpB1Ptr + nextSlot * kS4TileBytes, uDst0);
                    SetEv23<PIPE_MTE3, PIPE_MTE1>(nextSlot);
                    SyncEv0<PIPE_MTE3, PIPE_V>();
                }

                WaitEv45<PIPE_M, PIPE_FIX>(0U);
                auto* c0Ptr = reinterpret_cast<__cc__ int32_t*>(c0.GetPhyAddr());
                auto* c1Ptr = reinterpret_cast<__cc__ int32_t*>(c1.GetPhyAddr());

                PipeBarrier<PIPE_FIX>();
                copy_cbuf_to_fbuf(fbuf_, fbufL1Base + (2U * lg) * kTileN, 1, kFbufBursts, 0, 0);
                PipeBarrier<PIPE_FIX>();
                FixAccumGroupToL1(p00, p01, c0Ptr, sg0, w0.mPhys, mD0);
                if (hasW1) {
                    FixAccumGroupToL1(p10, p11, c1Ptr, sg0, w1.mPhys, mD1);
                }
                PipeBarrier<PIPE_FIX>();
                copy_cbuf_to_fbuf(fbuf_, fbufL1Base + (2U * lg + 1U) * kTileN, 1, kFbufBursts, 0, 0);
                PipeBarrier<PIPE_FIX>();
                if (!isFinal) {
                    FixAccumGroupToL1(p00, p01, c0Ptr + w0.mPhys * 16U, sg1, w0.mPhys, mD0);
                    if (hasW1) {
                        FixAccumGroupToL1(p10, p11, c1Ptr + w1.mPhys * 16U, sg1, w1.mPhys, mD1);
                    }
                } else {
                    FixAccumFinalToUb(sum0Ptr, p00, p01, c0Ptr + w0.mPhys * 16U, sg1, w0.live, mD0);
                    if (hasW1) {
                        FixAccumFinalToUb(sum1Ptr, p10, p11, c1Ptr + w1.mPhys * 16U, sg1, w1.live, mD1);
                    }
                }

                if (hasW2) {
                    SyncEv0<PIPE_FIX, PIPE_M>();
                    SyncEv0<PIPE_M, PIPE_MTE1>();
                    LoadData(AL0(), a1W2[g * aTile2], loadA2);
                    SyncEv0<PIPE_MTE1, PIPE_M>();
                    MadS8S4Safe(reinterpret_cast<__cc__ int32_t*>(c0.GetPhyAddr()),
                                reinterpret_cast<__ca__ int8_t*>(AL0().GetPhyAddr()),
                                reinterpret_cast<__cb__ void*>(BL0().GetPhyAddr()), mD2);
                    SyncEv0<PIPE_M, PIPE_FIX>();
                    PipeBarrier<PIPE_FIX>();
                    copy_cbuf_to_fbuf(fbuf_, fbufL1Base + (2U * lg) * kTileN, 1, kFbufBursts, 0, 0);
                    PipeBarrier<PIPE_FIX>();
                    FixAccumGroupToL1(p20, p21, c0Ptr, sg0, w2.mPhys, mD2);
                    PipeBarrier<PIPE_FIX>();
                    copy_cbuf_to_fbuf(fbuf_, fbufL1Base + (2U * lg + 1U) * kTileN, 1, kFbufBursts, 0, 0);
                    PipeBarrier<PIPE_FIX>();
                    if (!isFinal) {
                        FixAccumGroupToL1(p20, p21, c0Ptr + w2.mPhys * 16U, sg1, w2.mPhys, mD2);
                    } else {
                        FixAccumFinalToUb(aux0Ptr, p20, p21, c0Ptr + w2.mPhys * 16U, sg1, w2.live, mD2);
                    }
                }
                SyncEv0<PIPE_FIX, PIPE_M>();
                SyncEv0<PIPE_M, PIPE_MTE1>();
            }
            if (gCnt >= 1U) {
                WaitEv23<PIPE_MTE1, PIPE_MTE3>(0U);
            }
            if (gCnt >= 2U) {
                WaitEv23<PIPE_MTE1, PIPE_MTE3>(1U);
            }
            SyncEv0<PIPE_FIX, PIPE_MTE3>();
        }
        SyncEv0<PIPE_FIX, PIPE_V>();
        SyncEv0<PIPE_MTE1, PIPE_MTE2>();
    }

    __aicore__ inline void RunExpertTriple(GlobalTensor<int8_t>& gateA8Gm, GlobalTensor<uint8_t>& guLo2Gm,
                                           GlobalTensor<uint8_t>& guHi1Gm, GlobalTensor<half>& guScaleGm,
                                           GlobalTensor<uint8_t>& dnLo2Gm, GlobalTensor<uint8_t>& dnHi1Gm,
                                           GlobalTensor<half>& dnScaleGm, GlobalTensor<uint16_t>& routeTokensGm,
                                           GlobalTensor<float>& sortedProbsGm, GlobalTensor<half>& gateSaveW1Gm,
                                           GlobalTensor<half>& resultGm, GlobalTensor<half>& sharedDownGm,
                                           uint32_t bucketOff, uint32_t tripleLive, uint32_t liveTokens, bool hasShared,
                                           uint32_t* touched)
    {
        G32WaveMeta w0{};
        G32WaveMeta w1{};
        G32WaveMeta w2{};
        const uint32_t live0 = (tripleLive > kWaveRows32) ? kWaveRows32 : tripleLive;
        const uint32_t rem1 = (tripleLive > kWaveRows32) ? (tripleLive - kWaveRows32) : 0U;
        const uint32_t live1 = (rem1 > kWaveRows32) ? kWaveRows32 : rem1;
        const uint32_t live2 = (rem1 > kWaveRows32) ? (rem1 - kWaveRows32) : 0U;
        const bool hasW1 = (live1 > 0U);
        const bool hasW2 = (live2 > 0U);

        QueueGateW3Panel(guLo2Gm, guHi1Gm, 0U, 0U);
        LoadWaveMeta(w0, g32_cfg::kMetaTokensW0, g32_cfg::kMetaProbsW0, g32_cfg::kMetaAlphaW0, g32_cfg::kMetaShGateW0,
                     routeTokensGm, sortedProbsGm, bucketOff, live0, liveTokens, hasShared, touched);
        PackA1FromUbOrGm<kHidden>(A1L1<int8_t>(0U), gateA8Gm, w0.tokens, SumUb<int8_t>(), true, w0.live, w0.mPhys);
        if (hasW1) {
            LoadWaveMeta(w1, g32_cfg::kMetaTokensW1, g32_cfg::kMetaProbsW1, g32_cfg::kMetaAlphaW1,
                         g32_cfg::kMetaShGateW1, routeTokensGm, sortedProbsGm, bucketOff + kWaveRows32, live1,
                         liveTokens, hasShared, touched);
            PackA1FromUbOrGm<kHidden>(A1L1<int8_t>(1U), gateA8Gm, w1.tokens, SumUb<int8_t>(), true, w1.live, w1.mPhys);
        }
        if (hasW2) {
            LoadWaveMeta(w2, g32_cfg::kMetaTokensW2, g32_cfg::kMetaProbsW2, g32_cfg::kMetaAlphaW2,
                         g32_cfg::kMetaShGateW2, routeTokensGm, sortedProbsGm, bucketOff + 2U * kWaveRows32, live2,
                         liveTokens, hasShared, touched);
            PackA1FromUbOrGm<kHidden>(A1L1<int8_t>(2U), gateA8Gm, w2.tokens, SumUb<int8_t>(), true, w2.live, w2.mPhys);
        }

        auto* alphaW0 = reinterpret_cast<__ubuf__ half*>(MetaUb<half>(g32_cfg::kMetaAlphaW0, 256U).GetPhyAddr());
        auto* alphaW1 = reinterpret_cast<__ubuf__ half*>(MetaUb<half>(g32_cfg::kMetaAlphaW1, 256U).GetPhyAddr());
        auto* alphaW2 = reinterpret_cast<__ubuf__ half*>(MetaUb<half>(g32_cfg::kMetaAlphaW2, 256U).GetPhyAddr());
        auto* sum0Ptr = reinterpret_cast<__ubuf__ half*>(SumUb<half>().GetPhyAddr());
        auto* sum1Ptr = reinterpret_cast<__ubuf__ half*>(SumUb<half>()[g32_cfg::kG32TileElems].GetPhyAddr());
        auto* aux0Ptr = reinterpret_cast<__ubuf__ half*>(AuxUb<half>().GetPhyAddr());
        auto* aux1Ptr = reinterpret_cast<__ubuf__ half*>(AuxUb<half>()[g32_cfg::kG32TileElems].GetPhyAddr());

        for (uint32_t tile = 0U; tile < 2U; ++tile) {
            RunTileTriple<kGateGroups, kGateTiles, g32_cfg::kGatePanelBytes, g32_cfg::kGatePanelLo2Bytes>(
                tile, tile & 1U, w0, w1, w2, guLo2Gm, guHi1Gm, guScaleGm, 48U);
            VF_CALL<ScaleExitFP16N256>(sum0Ptr, alphaW0, sum0Ptr, w0.live);
            SyncEv0<PIPE_V, PIPE_MTE3>();
            DataCopy(GateSaveL1()[tile * g32_cfg::kG32TileElems], SumUb<half>(), w0.live * kTileN);
            if (hasW1) {
                VF_CALL<ScaleExitFP16N256>(sum1Ptr, alphaW1, sum1Ptr, w1.live);
                SyncEv0<PIPE_V, PIPE_MTE3>();
                DataCopy(gateSaveW1Gm[tile * g32_cfg::kG32TileElems], SumUb<half>()[g32_cfg::kG32TileElems],
                         w1.live * kTileN);
            }
            if (hasW2) {
                VF_CALL<ScaleExitFP16N256>(aux0Ptr, alphaW2, aux0Ptr, w2.live);
                SyncEv0<PIPE_V, PIPE_MTE3>();
                DataCopy(gateSaveW1Gm[(2U + tile) * g32_cfg::kG32TileElems], AuxUb<half>(), w2.live * kTileN);
            }
            SyncEv0<PIPE_MTE3, PIPE_V>();
            SyncEv0<PIPE_MTE3, PIPE_MTE1>();
            SyncEv0<PIPE_MTE3, PIPE_MTE2>();
        }

        RunTileTriple<kGateGroups, kGateTiles, g32_cfg::kGatePanelBytes, g32_cfg::kGatePanelLo2Bytes>(
            2U, 0U, w0, w1, w2, guLo2Gm, guHi1Gm, guScaleGm, 48U);
        if (hasW2) {
            DataCopy(AuxUb<half>()[g32_cfg::kG32TileElems], gateSaveW1Gm[2U * g32_cfg::kG32TileElems],
                     w2.live * kTileN);
            SyncEv0<PIPE_MTE2, PIPE_V>();
            VF_CALL<SwigluHalfN256VF>(aux0Ptr, aux0Ptr, aux1Ptr, alphaW2, w2.live);
            SyncEv0<PIPE_V, PIPE_MTE3>();
            DataCopy(gateSaveW1Gm[2U * g32_cfg::kG32TileElems], AuxUb<half>(), w2.live * kTileN);
            SyncEv0<PIPE_MTE3, PIPE_MTE2>();
        }
        if (hasW1) {
            DataCopy(AuxUb<half>(), gateSaveW1Gm, w1.live * kTileN);
            SyncEv0<PIPE_MTE2, PIPE_V>();
            VF_CALL<SwigluHalfN256VF>(aux0Ptr, sum1Ptr, aux0Ptr, alphaW1, w1.live);
            SyncEv0<PIPE_V, PIPE_MTE3>();
            DataCopy(gateSaveW1Gm, AuxUb<half>(), w1.live * kTileN);
            SyncEv0<PIPE_MTE3, PIPE_MTE1>();
        }
        DataCopy(AuxUb<half>(), GateSaveL1(), w0.live * kTileN);
        SyncEv0<PIPE_MTE1, PIPE_V>();
        VF_CALL<SwigluHalfN256VF>(aux0Ptr, sum0Ptr, aux0Ptr, alphaW0, w0.live);
        SyncEv0<PIPE_V, PIPE_MTE3>();
        DataCopy(GateSaveL1(), AuxUb<half>(), w0.live * kTileN);
        SyncEv0<PIPE_MTE3, PIPE_V>();
        SyncEv0<PIPE_MTE3, PIPE_MTE1>();

        RunTileTriple<kGateGroups, kGateTiles, g32_cfg::kGatePanelBytes, g32_cfg::kGatePanelLo2Bytes>(
            3U, 1U, w0, w1, w2, guLo2Gm, guHi1Gm, guScaleGm, 48U);
        QueueDownW3Panel(dnLo2Gm, dnHi1Gm, 0U, 0U);
        auto scratchF32 = MetaUb<float>(g32_cfg::kMetaScratchF32, 512U);

        SyncEv0<PIPE_V, PIPE_MTE3>();
        DataCopy(PartL1(0U), SumUb<half>(), w0.live * kTileN);
        if (hasW1) {
            DataCopy(PartL1(1U), SumUb<half>()[g32_cfg::kG32TileElems], w1.live * kTileN);
        }
        SyncEv0<PIPE_MTE3, PIPE_V>();
        SyncEv0<PIPE_MTE3, PIPE_MTE1>();
        SyncEv0<PIPE_MTE3, PIPE_MTE2>();

        if (hasW2) {
            DataCopy(SumUb<half>(), gateSaveW1Gm[3U * g32_cfg::kG32TileElems], w2.live * kTileN);
            SyncEv0<PIPE_MTE2, PIPE_V>();
            VF_CALL<SwigluHalfN256VF>(aux0Ptr, aux0Ptr, sum0Ptr, alphaW2, w2.live);
            SyncEv0<PIPE_V, PIPE_MTE2>();
            DataCopy(SumUb<half>(), gateSaveW1Gm[2U * g32_cfg::kG32TileElems], w2.live * kTileN);
            SyncEv0<PIPE_MTE2, PIPE_V>();
            VF_CALL<QuantizeSwiglu512VF>(
                reinterpret_cast<__ubuf__ int8_t*>(SumUb<int8_t>().GetPhyAddr()),
                reinterpret_cast<__ubuf__ half*>(MetaUb<half>(g32_cfg::kMetaDownAlphaW2, 256U).GetPhyAddr()), sum0Ptr,
                aux0Ptr, reinterpret_cast<__ubuf__ float*>(MetaUb<float>(g32_cfg::kMetaProbsW2, 256U).GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(scratchF32.GetPhyAddr()), w2.live);
            SyncEv0<PIPE_V, PIPE_MTE3>();
            PackA1FromUbOrGm<kInner>(A1L1<int8_t>(0U)[65536U], gateA8Gm, w2.tokens, SumUb<int8_t>(), false, w2.live,
                                     w2.mPhys);
        }
        if (hasW1) {
            DataCopy(AuxUb<half>(), PartL1(1U), w1.live * kTileN);
            DataCopy(SumUb<half>(), gateSaveW1Gm[g32_cfg::kG32TileElems], w1.live * kTileN);
            SyncEv0<PIPE_MTE1, PIPE_V>();
            SyncEv0<PIPE_MTE2, PIPE_V>();
            VF_CALL<SwigluHalfN256VF>(aux0Ptr, aux0Ptr, sum0Ptr, alphaW1, w1.live);
            SyncEv0<PIPE_V, PIPE_MTE2>();
            DataCopy(SumUb<half>(), gateSaveW1Gm, w1.live * kTileN);
            SyncEv0<PIPE_MTE2, PIPE_V>();
            VF_CALL<QuantizeSwiglu512VF>(
                reinterpret_cast<__ubuf__ int8_t*>(SumUb<int8_t>().GetPhyAddr()),
                reinterpret_cast<__ubuf__ half*>(MetaUb<half>(g32_cfg::kMetaDownAlphaW1, 256U).GetPhyAddr()), sum0Ptr,
                aux0Ptr, reinterpret_cast<__ubuf__ float*>(MetaUb<float>(g32_cfg::kMetaProbsW1, 256U).GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(scratchF32.GetPhyAddr()), w1.live);
            SyncEv0<PIPE_V, PIPE_MTE3>();
            PackA1FromUbOrGm<kInner>(A1L1<int8_t>(0U)[32768U], gateA8Gm, w1.tokens, SumUb<int8_t>(), false, w1.live,
                                     w1.mPhys);
        }
        {
            DataCopy(AuxUb<half>(), PartL1(0U), w0.live * kTileN);
            DataCopy(SumUb<half>(), GateSaveL1()[g32_cfg::kG32TileElems], w0.live * kTileN);
            SyncEv0<PIPE_MTE1, PIPE_V>();
            VF_CALL<SwigluHalfN256VF>(aux0Ptr, aux0Ptr, sum0Ptr, alphaW0, w0.live);
            SyncEv0<PIPE_V, PIPE_MTE1>();
            DataCopy(SumUb<half>(), GateSaveL1(), w0.live * kTileN);
            SyncEv0<PIPE_MTE1, PIPE_V>();
            VF_CALL<QuantizeSwiglu512VF>(
                reinterpret_cast<__ubuf__ int8_t*>(SumUb<int8_t>().GetPhyAddr()),
                reinterpret_cast<__ubuf__ half*>(MetaUb<half>(g32_cfg::kMetaDownAlphaW0, 256U).GetPhyAddr()), sum0Ptr,
                aux0Ptr, reinterpret_cast<__ubuf__ float*>(MetaUb<float>(g32_cfg::kMetaProbsW0, 256U).GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(scratchF32.GetPhyAddr()), w0.live);
            SyncEv0<PIPE_V, PIPE_MTE3>();
            PackA1FromUbOrGm<kInner>(A1L1<int8_t>(0U), gateA8Gm, w0.tokens, SumUb<int8_t>(), false, w0.live, w0.mPhys);
        }

        auto* dnAlphaW0 = reinterpret_cast<__ubuf__ half*>(MetaUb<half>(g32_cfg::kMetaDownAlphaW0, 256U).GetPhyAddr());
        auto* dnAlphaW1 = reinterpret_cast<__ubuf__ half*>(MetaUb<half>(g32_cfg::kMetaDownAlphaW1, 256U).GetPhyAddr());
        auto* dnAlphaW2 = reinterpret_cast<__ubuf__ half*>(MetaUb<half>(g32_cfg::kMetaDownAlphaW2, 256U).GetPhyAddr());
        for (uint32_t halfN = 0U; halfN < 2U; ++halfN) {
            for (uint32_t lt = 0U; lt < 4U; ++lt) {
                const uint32_t tile = halfN * 4U + lt;
                RunTileTriple<kDownGroups, kDownTiles, g32_cfg::kDownW3PanelBytes, g32_cfg::kDownLo2PanelBytes>(
                    tile, tile & 1U, w0, w1, w2, dnLo2Gm, dnHi1Gm, dnScaleGm, 112U);
                VF_CALL<ScaleExitFP16N256>(sum0Ptr, dnAlphaW0, sum0Ptr, w0.live);
                SyncEv0<PIPE_V, PIPE_MTE3>();
                DataCopy(DownOutL1(0U)[lt * g32_cfg::kG32TileElems], SumUb<half>(), w0.live * kTileN);
                if (hasW1) {
                    VF_CALL<ScaleExitFP16N256>(sum1Ptr, dnAlphaW1, sum1Ptr, w1.live);
                    SyncEv0<PIPE_V, PIPE_MTE3>();
                    DataCopy(DownOutL1(1U)[lt * g32_cfg::kG32TileElems], SumUb<half>()[g32_cfg::kG32TileElems],
                             w1.live * kTileN);
                }
                if (hasW2) {
                    VF_CALL<ScaleExitFP16N256>(aux0Ptr, dnAlphaW2, aux0Ptr, w2.live);
                    SyncEv0<PIPE_V, PIPE_MTE3>();
                    DataCopy(DownOutL1(2U)[lt * g32_cfg::kG32TileElems], AuxUb<half>(), w2.live * kTileN);
                }
                SyncEv0<PIPE_MTE3, PIPE_V>();
                SyncEv0<PIPE_MTE3, PIPE_MTE1>();
                SyncEv0<PIPE_MTE3, PIPE_MTE2>();
            }
            const uint32_t colOff = halfN * 1024U;
            MergeDownHalf1024(DownOutL1(0U), w0, g32_cfg::kMetaShGateW0, colOff, resultGm, sharedDownGm, hasShared);
            if (hasW1) {
                MergeDownHalf1024(DownOutL1(1U), w1, g32_cfg::kMetaShGateW1, colOff, resultGm, sharedDownGm, hasShared);
            }
            if (hasW2) {
                MergeDownHalf1024(DownOutL1(2U), w2, g32_cfg::kMetaShGateW2, colOff, resultGm, sharedDownGm, hasShared);
            }
        }
    }
};

// ========================== Kernel Dispatchers ==========================

template <bool GateIsW3, bool DownIsW3>
__aicore__ inline void RunKernelG64(GM_ADDR activation, GM_ADDR gate_up_lo2, GM_ADDR gate_up_hi1, GM_ADDR gate_up_scale,
                                    GM_ADDR down_w4, GM_ADDR down_scale, GM_ADDR expert_ids, GM_ADDR probabilities,
                                    GM_ADDR last_live_row, GM_ADDR shared_down, GM_ADDR shared_gate, GM_ADDR down_hi1,
                                    GM_ADDR result, GM_ADDR workspace, const MoeRoutedSwigluDownW3w4g64LocalLMTiling& t)
{
    if ((t.m_tokens < 1U) || (t.m_tokens > kMaxTokens) || (t.num_experts < 1U) || (t.num_experts > kMaxExperts) ||
        (t.top_k < 1U) || (t.top_k > kMaxTopK) || (t.top_k > t.num_experts)) {
        return;
    }
    if ((activation == nullptr) || (gate_up_lo2 == nullptr) || (gate_up_hi1 == nullptr) || (gate_up_scale == nullptr) ||
        (down_w4 == nullptr) || (down_scale == nullptr) || (expert_ids == nullptr) || (probabilities == nullptr) ||
        (result == nullptr) || (workspace == nullptr)) {
        return;
    }
    if constexpr (DownIsW3) {
        if (down_hi1 == nullptr) {
            return;
        }
    }

    const auto wsLayout = MakeWorkspaceLayout(t.m_tokens, t.num_experts, t.top_k);
    if (t.workspace_bytes < wsLayout.totalBytes) {
        return;
    }

    SetSysWorkspaceForce(workspace);
    GM_ADDR scratch = GetUserWorkspace(workspace);
    if (scratch == nullptr) {
        return;
    }

    Wave8KG64Engine engine;
    engine.Init();

    uint32_t liveTokens = t.m_tokens;
    if ((t.has_last_live_row != 0U) && (last_live_row != nullptr)) {
        const int32_t last = engine.ReadLastLiveRow(last_live_row);
        if (last < 0) {
            liveTokens = 0U;
        } else {
            const uint32_t clipped = static_cast<uint32_t>(last) + 1U;
            liveTokens = (clipped < t.m_tokens) ? clipped : t.m_tokens;
        }
    }
    auto resultGm = Tensor<half>(result, static_cast<uint64_t>(t.m_tokens) * kHidden);
    if (liveTokens == 0U) {
        engine.ZeroResultRows(resultGm, 0U, t.m_tokens);
        engine.Deinit();
        return;
    }

    const bool probIsFp16 = (t.prob_is_fp16 != 0U);
    const bool hasShared = (t.has_shared != 0U) && (shared_down != nullptr) && (shared_gate != nullptr);

    const uint64_t totalAssignments = static_cast<uint64_t>(liveTokens) * static_cast<uint64_t>(t.top_k);
    const uint64_t paddedSlots = totalAssignments + static_cast<uint64_t>(t.num_experts) * kBucketAlign;
    auto idsGm = Tensor<uint32_t>(expert_ids, totalAssignments);
    auto probsBitsGm = Tensor<uint32_t>(probabilities, probIsFp16 ? 1ULL : totalAssignments);
    auto probsHalfGm = Tensor<half>(probabilities, probIsFp16 ? totalAssignments : 1ULL);
    auto routeTokensGm = Tensor<uint16_t>(scratch + wsLayout.routeSlots, paddedSlots);
    auto sortedProbsBitsGm = Tensor<uint32_t>(scratch + wsLayout.sortedProbs, paddedSlots);
    auto sortedProbsGm = Tensor<float>(scratch + wsLayout.sortedProbs, paddedSlots);

    RoutePlan8K plan;
    const int32_t sortErr = engine.BuildPlanStreaming(idsGm, probsBitsGm, probsHalfGm, probIsFp16, routeTokensGm,
                                                      sortedProbsBitsGm, liveTokens, t.num_experts, t.top_k, plan);
    if (sortErr != 0) {
        engine.Deinit();
        return;
    }

    auto actGm = Tensor<half>(activation, static_cast<uint64_t>(liveTokens) * kHidden);
    auto sharedDownGm = Tensor<half>(hasShared ? shared_down : result, static_cast<uint64_t>(t.m_tokens) * kHidden);
    auto sharedGateGm = Tensor<half>(hasShared ? shared_gate : result, static_cast<uint64_t>(t.m_tokens));

    auto gateA8 = Tensor<int8_t>(scratch + wsLayout.gateA8, static_cast<uint64_t>(liveTokens) * kHidden);
    auto gateAlphaGm = Tensor<half>(scratch + wsLayout.gateAlpha, AlignUp(liveTokens, 16ULL) + 16ULL);
    const uint64_t downRowStride = static_cast<uint64_t>(wsLayout.downGroupRowStride);
    auto downA8 = Tensor<int8_t>(scratch + wsLayout.downA8, 2ULL * downRowStride * 256ULL);
    auto downAlpha = Tensor<float>(scratch + wsLayout.downAlpha, 2ULL * downRowStride);

    uint32_t touched[kMaxTokens / 32U];
    const uint32_t maskWords = (liveTokens + 31U) >> 5U;
#pragma unroll 1
    for (uint32_t i = 0U; i < maskWords; ++i) {
        touched[i] = 0U;
    }

    engine.PrepareRows(actGm, gateA8, gateAlphaGm, liveTokens);

    const uint32_t totalRouteSlots = plan.bucketBase[t.num_experts];
    const uint64_t sortedSlotsBytes = AlignUp(static_cast<uint64_t>(totalRouteSlots) * sizeof(half), 32ULL);
    const uint64_t sortedTensorElems = (sortedSlotsBytes > 0ULL) ? (sortedSlotsBytes / sizeof(half)) : 1ULL;
    constexpr uint64_t kGateSaveW1Bytes = static_cast<uint64_t>(kMaxPassRows) * kInner * sizeof(half);
    const uint64_t downA8Bytes = 2ULL * downRowStride * 256ULL;
    const uint64_t peakDownBytes = AlignUp(static_cast<uint64_t>(plan.peakMe) * kInner, 32ULL);
    auto sortedAlphaGm = Tensor<half>(scratch + wsLayout.gateSaveW1, sortedTensorElems);
    bool useSortedSg = false;
    GM_ADDR sortedSgAddr = scratch + wsLayout.gateSaveW1;
    if (hasShared) {
        if (2ULL * sortedSlotsBytes <= kGateSaveW1Bytes) {
            sortedSgAddr = scratch + wsLayout.gateSaveW1 + sortedSlotsBytes;
            useSortedSg = true;
        } else if (peakDownBytes + sortedSlotsBytes <= downA8Bytes) {
            sortedSgAddr = scratch + wsLayout.downA8 + (downA8Bytes - sortedSlotsBytes);
            useSortedSg = true;
        }
    }
    auto sortedSharedGateGm = Tensor<half>(sortedSgAddr, sortedTensorElems);
    engine.PreGatherRouteMeta(routeTokensGm, gateAlphaGm, sharedGateGm, sortedAlphaGm, sortedSharedGateGm, liveTokens,
                              totalRouteSlots, useSortedSg);

    constexpr uint64_t kGu0Bytes = GateIsW3 ? kGateLo2Bytes : kGateW4Bytes;
    constexpr uint64_t kDn0Bytes = DownIsW3 ? kDownLo2Bytes : kDownW4Bytes;
    uint32_t l1DirectTokens[kWaveRows64];
#pragma unroll 1
    for (uint32_t expert = 0U; expert < t.num_experts; ++expert) {
        const uint32_t live = plan.count[expert];
        if (live == 0U) {
            continue;
        }
        const uint32_t bucketBase = plan.bucketBase[expert];
        GM_ADDR expertGateW0 = gate_up_lo2 + static_cast<uint64_t>(expert) * kGu0Bytes;
        GM_ADDR expertGateHi1 = gate_up_hi1 + (GateIsW3 ? static_cast<uint64_t>(expert) * kGateHi1Bytes : 0ULL);
        GM_ADDR expertGateScale = gate_up_scale + static_cast<uint64_t>(expert) * kGateScaleG64Elems * sizeof(half);
        GM_ADDR expertDownW0 = down_w4 + static_cast<uint64_t>(expert) * kDn0Bytes;
        GM_ADDR expertDownHi1 = down_hi1 + (DownIsW3 ? static_cast<uint64_t>(expert) * kDownHi1Bytes : 0ULL);
        GM_ADDR expertDownScale = down_scale + static_cast<uint64_t>(expert) * kDownScaleG64Elems * sizeof(half);

        auto gateW0 = Tensor<uint8_t>(expertGateW0, kGu0Bytes);
        auto gateHi1 = Tensor<uint8_t>(expertGateHi1, GateIsW3 ? kGateHi1Bytes : 1ULL);
        auto gateFactors = Tensor<half>(expertGateScale, kGateScaleG64Elems);
        auto downW0 = Tensor<uint8_t>(expertDownW0, kDn0Bytes);
        auto downHi1 = Tensor<uint8_t>(expertDownHi1, DownIsW3 ? kDownHi1Bytes : 1ULL);
        auto downFactors = Tensor<half>(expertDownScale, kDownScaleG64Elems);

        uint32_t nextBucket = 0U;
        uint32_t nextRows = 0U;
        GM_ADDR nextGate = nullptr;
        Wave8KG64Engine::WeightPhase nextFirstPhase = Wave8KG64Engine::WeightPhase::GateUpHalf0;
        for (uint32_t next = expert + 1U; next < t.num_experts; ++next) {
            const uint32_t nLive = plan.count[next];
            if (nLive != 0U) {
                nextBucket = plan.bucketBase[next];
                nextRows = nLive;
                nextGate = gate_up_lo2 + static_cast<uint64_t>(next) * kGu0Bytes;
                nextFirstPhase = (nLive <= kWaveRows64) ? Wave8KG64Engine::WeightPhase::GateAll :
                                                          Wave8KG64Engine::WeightPhase::GateUpHalf0;
                break;
            }
        }
        const bool useL1Direct = (live <= kWaveRows64);
        engine.ProjectGateUpSwiglu<GateIsW3, DownIsW3>(gateA8, sortedAlphaGm, gateW0, gateHi1, gateFactors,
                                                       expertGateW0, expertDownW0, routeTokensGm, bucketBase, live,
                                                       useL1Direct, l1DirectTokens, downA8, downAlpha);
        engine.ProjectDown<DownIsW3>(downA8, downAlpha, downW0, downHi1, downFactors, routeTokensGm, sortedProbsGm,
                                     sortedSharedGateGm, useSortedSg, bucketBase, live, liveTokens, useL1Direct,
                                     l1DirectTokens, {nextGate, nextFirstPhase, GateIsW3}, resultGm, sharedDownGm,
                                     sharedGateGm, hasShared, touched, nextBucket, nextRows);
    }

    engine.DrainVToS();
    if (liveTokens < t.m_tokens) {
        engine.ZeroResultRows(resultGm, liveTokens, t.m_tokens);
    }
    PipeBarrier<PIPE_MTE3>();
    PipeBarrier<PIPE_FIX>();
    engine.Deinit();
}

__aicore__ inline void RunKernelG32(GM_ADDR activation, GM_ADDR gate_up_lo2, GM_ADDR gate_up_hi1, GM_ADDR gate_up_scale,
                                    GM_ADDR down_w4, GM_ADDR down_scale, GM_ADDR expert_ids, GM_ADDR probabilities,
                                    GM_ADDR last_live_row, GM_ADDR shared_down, GM_ADDR shared_gate, GM_ADDR down_hi1,
                                    GM_ADDR result, GM_ADDR workspace, const MoeRoutedSwigluDownW3w4g64LocalLMTiling& t)
{
    if ((t.m_tokens < 1U) || (t.m_tokens > kMaxTokens) || (t.num_experts < 1U) || (t.num_experts > kMaxExperts) ||
        (t.top_k < 1U) || (t.top_k > kMaxTopK) || (t.top_k > t.num_experts)) {
        return;
    }
    if ((activation == nullptr) || (gate_up_lo2 == nullptr) || (gate_up_hi1 == nullptr) || (gate_up_scale == nullptr) ||
        (down_w4 == nullptr) || (down_scale == nullptr) || (expert_ids == nullptr) || (probabilities == nullptr) ||
        (down_hi1 == nullptr) || (result == nullptr) || (workspace == nullptr)) {
        return;
    }

    const auto wsLayout = MakeWorkspaceLayout(t.m_tokens, t.num_experts, t.top_k);
    if (t.workspace_bytes < wsLayout.totalBytes) {
        return;
    }

    SetSysWorkspaceForce(workspace);
    GM_ADDR scratch = GetUserWorkspace(workspace);
    if (scratch == nullptr) {
        return;
    }

    G32Engine engine;
    engine.Init();

    uint32_t liveTokens = t.m_tokens;
    if ((t.has_last_live_row != 0U) && (last_live_row != nullptr)) {
        const int32_t last = engine.ReadLastLiveRow(last_live_row);
        if (last < 0) {
            liveTokens = 0U;
        } else {
            const uint32_t clipped = static_cast<uint32_t>(last) + 1U;
            liveTokens = (clipped < t.m_tokens) ? clipped : t.m_tokens;
        }
    }
    auto resultGm = Tensor<half>(result, static_cast<uint64_t>(t.m_tokens) * kHidden);
    if (liveTokens == 0U) {
        engine.ZeroResultRows(resultGm, 0U, t.m_tokens);
        engine.Deinit();
        return;
    }

    const bool probIsFp16 = (t.prob_is_fp16 != 0U);
    const bool hasShared = (t.has_shared != 0U) && (shared_down != nullptr) && (shared_gate != nullptr);
    const uint64_t totalAssignments = static_cast<uint64_t>(liveTokens) * static_cast<uint64_t>(t.top_k);
    const uint64_t paddedSlots = totalAssignments + static_cast<uint64_t>(t.num_experts) * kBucketAlign;
    auto idsGm = Tensor<int32_t>(expert_ids, totalAssignments);
    auto probsHalfGm = Tensor<half>(probabilities, probIsFp16 ? totalAssignments : 1ULL);
    auto probsF32Gm = Tensor<float>(probabilities, probIsFp16 ? 1ULL : totalAssignments);
    auto routeTokensGm = Tensor<uint16_t>(scratch + wsLayout.routeSlots, paddedSlots);
    auto sortedProbsGm = Tensor<float>(scratch + wsLayout.sortedProbs, paddedSlots);

    G32RoutePlan plan;
    engine.BuildPlan(idsGm, probsHalfGm, probsF32Gm, probIsFp16, routeTokensGm, sortedProbsGm, liveTokens,
                     t.num_experts, t.top_k, plan);

    auto actGm = Tensor<half>(activation, static_cast<uint64_t>(liveTokens) * kHidden);
    auto gateA8Gm = Tensor<int8_t>(scratch + wsLayout.gateA8, static_cast<uint64_t>(liveTokens) * kHidden);
    auto gateSaveW1Gm = Tensor<half>(scratch + wsLayout.gateSaveW1, static_cast<uint64_t>(kMaxPassRows) * kInner);
    auto sharedDownGm = Tensor<half>(hasShared ? shared_down : result, static_cast<uint64_t>(t.m_tokens) * kHidden);

    engine.PrepareRows(actGm, gateA8Gm, liveTokens);
    if (hasShared) {
        auto sharedGateGm = Tensor<half>(shared_gate, static_cast<uint64_t>(t.m_tokens));
        engine.StageSharedGateToL1(sharedGateGm, liveTokens);
    }

    uint32_t touched[kMaxTokens / 32U];
    const uint32_t maskWords = (liveTokens + 31U) >> 5U;
    for (uint32_t i = 0U; i < maskWords; ++i) {
        touched[i] = 0U;
    }

    for (uint32_t expert = 0U; expert < t.num_experts; ++expert) {
        const uint32_t totalLive = plan.count[expert];
        if (totalLive == 0U) {
            continue;
        }
        auto guLo2Gm = Tensor<uint8_t>(gate_up_lo2 + static_cast<uint64_t>(expert) * kGateLo2Bytes, kGateLo2Bytes);
        auto guHi1Gm = Tensor<uint8_t>(gate_up_hi1 + static_cast<uint64_t>(expert) * kGateHi1Bytes, kGateHi1Bytes);
        auto guScaleGm = Tensor<half>(gate_up_scale + static_cast<uint64_t>(expert) * kGateScaleG32Elems * sizeof(half),
                                      kGateScaleG32Elems);
        auto dnLo2Gm = Tensor<uint8_t>(down_w4 + static_cast<uint64_t>(expert) * kDownLo2Bytes, kDownLo2Bytes);
        auto dnHi1Gm = Tensor<uint8_t>(down_hi1 + static_cast<uint64_t>(expert) * kDownHi1Bytes, kDownHi1Bytes);
        auto dnScaleGm = Tensor<half>(down_scale + static_cast<uint64_t>(expert) * kDownScaleG32Elems * sizeof(half),
                                      kDownScaleG32Elems);

        for (uint32_t off = 0U; off < totalLive; off += 3U * kWaveRows32) {
            const uint32_t tLive = (off + 3U * kWaveRows32 <= totalLive) ? (3U * kWaveRows32) : (totalLive - off);
            engine.RunExpertTriple(gateA8Gm, guLo2Gm, guHi1Gm, guScaleGm, dnLo2Gm, dnHi1Gm, dnScaleGm, routeTokensGm,
                                   sortedProbsGm, gateSaveW1Gm, resultGm, sharedDownGm, plan.bucketBase[expert] + off,
                                   tLive, liveTokens, hasShared, touched);
        }
    }

    if (liveTokens < t.m_tokens) {
        engine.ZeroResultRows(resultGm, liveTokens, t.m_tokens);
    }
    PipeBarrier<PIPE_MTE3>();
    PipeBarrier<PIPE_FIX>();
    engine.Deinit();
}

} // namespace

extern "C" __global__ __aicore__ void moe_routed_swiglu_down_w3w4g64_local_lm(
    GM_ADDR activation, GM_ADDR gate_up_lo2, GM_ADDR gate_up_hi1, GM_ADDR gate_up_scale, GM_ADDR down_w4,
    GM_ADDR down_scale, GM_ADDR expert_ids, GM_ADDR probabilities, GM_ADDR last_live_row, GM_ADDR shared_down,
    GM_ADDR shared_gate, GM_ADDR down_hi1, GM_ADDR result, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MoeRoutedSwigluDownW3w4g64LocalLMTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    if (GetBlockIdx() != 0) {
        return;
    }
    AscendC::InitSocState();
    GET_TILING_DATA(t, tiling);

    if (TILING_KEY_IS(0)) {
        RunKernelG64<true, false>(activation, gate_up_lo2, gate_up_hi1, gate_up_scale, down_w4, down_scale, expert_ids,
                                  probabilities, last_live_row, shared_down, shared_gate, down_hi1, result, workspace,
                                  t);
    } else if (TILING_KEY_IS(1)) {
        RunKernelG64<false, false>(activation, gate_up_lo2, gate_up_hi1, gate_up_scale, down_w4, down_scale, expert_ids,
                                   probabilities, last_live_row, shared_down, shared_gate, down_hi1, result, workspace,
                                   t);
    } else if (TILING_KEY_IS(2)) {
        RunKernelG32(activation, gate_up_lo2, gate_up_hi1, gate_up_scale, down_w4, down_scale, expert_ids,
                     probabilities, last_live_row, shared_down, shared_gate, down_hi1, result, workspace, t);
    } else if (TILING_KEY_IS(3)) {
        RunKernelG64<true, true>(activation, gate_up_lo2, gate_up_hi1, gate_up_scale, down_w4, down_scale, expert_ids,
                                 probabilities, last_live_row, shared_down, shared_gate, down_hi1, result, workspace,
                                 t);
    }
}
