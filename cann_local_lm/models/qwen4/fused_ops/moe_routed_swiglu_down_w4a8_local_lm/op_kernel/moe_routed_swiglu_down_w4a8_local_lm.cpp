// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include <cstdint>

#define MOE_ROUTED_W4A8_INLINE __aicore__ inline
#include "moe_routed_swiglu_down_w4a8_local_lm_tiling.h"
#undef MOE_ROUTED_W4A8_INLINE

namespace {

using namespace AscendC;
using namespace moe_routed_w4a8_local_lm;

constexpr float kVdeqPreScale = 0.0625f;
constexpr float kVdeqPostScale = 16.0f;

constexpr Reg::CastTrait kRound{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                RoundMode::CAST_RINT};
constexpr Reg::CastTrait kDotExpand{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                    RoundMode::CAST_NONE};
constexpr Reg::CastTrait kF16ToS8Even{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                      RoundMode::CAST_RINT};
constexpr Reg::CastTrait kF16ToS8Odd{Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                     RoundMode::CAST_RINT};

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
    Reg::ShiftRights(lsb, bits, int16_t(13), um);
    Reg::And(lsb, lsb, one, um);
    Reg::Adds(bits, bits, uint32_t(0x0fff), um);
    Reg::Add(bits, bits, lsb, um);
    Reg::And(bits, bits, fracMask, um);
}

__simd_vf__ inline void EncodeVdeqFbufTable(__ubuf__ uint32_t* dstU32, __ubuf__ float* srcF32, unsigned count)
{
    auto fm = Reg::CreateMask<float>();
    auto um = Reg::CreateMask<uint32_t>();
    Reg::RegTensor<uint32_t> flags, one, fracMask;
    Reg::Duplicate(flags, uint32_t(1) << 14, um);
    Reg::Duplicate(one, uint32_t(1), um);
    Reg::Duplicate(fracMask, uint32_t(0xffffe000u), um);
#pragma unroll 1
    for (unsigned i = 0; i < count; i += 128u) {
        Reg::RegTensor<float> s0, s1;
        Reg::DataCopy(s0, srcF32 + i);
        Reg::DataCopy(s1, srcF32 + i + 64u);
        Reg::Muls(s0, s0, kVdeqPreScale, fm);
        Reg::Muls(s1, s1, kVdeqPreScale, fm);
        auto& b0 = reinterpret_cast<Reg::RegTensor<uint32_t>&>(s0);
        auto& b1 = reinterpret_cast<Reg::RegTensor<uint32_t>&>(s1);
        RoundVdeqBits(b0, one, fracMask, um);
        RoundVdeqBits(b1, one, fracMask, um);
        Reg::RegTensor<uint32_t> lo, hi;
        Reg::Interleave(lo, hi, b0, flags);
        Reg::StoreAlign<uint32_t>(dstU32 + 2u * i, lo, um);
        Reg::StoreAlign<uint32_t>(dstU32 + 2u * i + 64u, hi, um);
        Reg::Interleave(lo, hi, b1, flags);
        Reg::StoreAlign<uint32_t>(dstU32 + 2u * i + 128u, lo, um);
        Reg::StoreAlign<uint32_t>(dstU32 + 2u * i + 192u, hi, um);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void WidenHalfToFloatVF(__ubuf__ float* dstF32, __ubuf__ half* srcH16, uint32_t count)
{
    auto fm = Reg::CreateMask<float>();
    const uint32_t rounded = (count + 63u) & ~63u;
#pragma unroll 1
    for (uint32_t i = 0u; i < rounded; i += 64u) {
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
    Reg::Duplicate(maxId, 0u, um);
    Reg::Duplicate(maxExp, 0u, um);
    Reg::Duplicate(expMask, 0x7f800000u, um);
    const uint32_t vecEnd = count & ~127u;
#pragma unroll 1
    for (uint32_t i = 0u; i < vecEnd; i += 128u) {
        Reg::DataCopy(id0, ids + i);
        Reg::DataCopy(id1, ids + i + 64u);
        Reg::Max(id0, id0, id1, um);
        Reg::Max(maxId, maxId, id0, um);
        Reg::DataCopy(p0, probs + i);
        Reg::DataCopy(p1, probs + i + 64u);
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
    Reg::StoreAlign<uint32_t>(outFlag + 8u, rExp, first);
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
    Reg::Duplicate(maxId, 0u, um);
    Reg::Duplicate(maxExp, 0u, um);
    Reg::Duplicate(expMask, 0x7f800000u, um);
    const uint32_t vecEnd = count & ~127u;
#pragma unroll 1
    for (uint32_t i = 0u; i < vecEnd; i += 128u) {
        Reg::DataCopy(id0, ids + i);
        Reg::DataCopy(id1, ids + i + 64u);
        Reg::Max(id0, id0, id1, um);
        Reg::Max(maxId, maxId, id0, um);
        Reg::RegTensor<half> h0, h1;
        Reg::RegTensor<float> f0, f1;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, probsHalf + i);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(h1, probsHalf + i + 64u);
        Reg::Cast<float, half, kDotExpand>(f0, h0, fm);
        Reg::Cast<float, half, kDotExpand>(f1, h1, fm);
        Reg::StoreAlign<float>(probsOut + i, f0, fm);
        Reg::StoreAlign<float>(probsOut + i + 64u, f1, fm);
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
    Reg::StoreAlign<uint32_t>(outFlag + 8u, rExp, first);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void PermuteCompleteRoute(__ubuf__ uint32_t* ids, __ubuf__ uint32_t* probs,
                                             __ubuf__ uint32_t* scores, __ubuf__ uint32_t* check, unsigned rows)
{
    constexpr uint32_t ranks = 8u;
    auto mask = Reg::CreateMask<uint32_t>();
    auto first = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL1>();
    Reg::RegTensor<int32_t> index;
    Reg::Arange(index, int32_t(0));
    Reg::Muls(index, index, int32_t(ranks), mask);
    auto& offsets = reinterpret_cast<Reg::RegTensor<uint32_t>&>(index);
    Reg::RegTensor<uint32_t> worst, expMask;
    Reg::Duplicate(worst, 0u, mask);
    Reg::Duplicate(expMask, 0x7f800000u, mask);
    for (uint16_t b = 0; b < rows / 64u; ++b) {
        const uint32_t base = b * 64u;
        for (uint16_t e = 0; e < ranks; ++e) {
            Reg::RegTensor<uint32_t> col, expBits;
            Reg::Duplicate(col, uint32_t(0xffffffffu), mask);
#pragma unroll 8
            for (uint16_t k = 0; k < ranks; ++k) {
                Reg::RegTensor<uint32_t> id, prob;
                Reg::Gather(id, ids + base * ranks + k, offsets, mask);
                Reg::Gather(prob, probs + base * ranks + k, offsets, mask);
                Reg::MaskReg hit;
                Reg::Compares<uint32_t, CMPMODE::EQ>(hit, id, uint32_t(e), mask);
                Reg::Select(col, prob, col, hit);
            }
            Reg::StoreAlign<uint32_t>(scores + e * rows + base, col, mask);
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
    auto* maxima = rowScalesOut + 2048u;
    auto* inverse = reinterpret_cast<__ubuf__ half*>(maxima + 64u);
    auto* out = maxima;
    Reg::UnalignReg store;
#pragma unroll 1
    for (unsigned r = 0; r < rows; ++r) {
        auto* srcRow = inHalf + r * kHidden;
        Reg::RegTensor<half> accMax, x0, x1, a0, a1;
        Reg::Duplicate(accMax, half(0.f), hm);
#pragma unroll 1
        for (unsigned c = 0; c < kHidden; c += 256u) {
            Reg::DataCopy(x0, srcRow + c);
            Reg::DataCopy(x1, srcRow + c + 128u);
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
        Reg::Compares<uint32_t, CMPMODE::GT>(pos, maxBits, 0u, eight);
        Reg::Div(scale, maximum, c127, eight);
        Reg::Select<float>(scale, scale, one, pos);
        Reg::Div(invScale, one, scale, eight);
        Reg::RegTensor<half> invH;
        Reg::Cast<half, float, kRound>(invH, invScale, eight);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(inverse, invH, eight);
        static_assert(kRowScaleStrideF32 == 8u);
        Reg::RegTensor<float> pairs, quads, padded, hi;
        Reg::Interleave(pairs, hi, scale, one);
        Reg::Interleave(quads, hi, pairs, one);
        Reg::Interleave(padded, hi, quads, one);
        Reg::StoreAlign<float>(rowScalesOut, padded, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
#pragma unroll 1
    for (unsigned r = 0; r < rows; ++r) {
        auto* srcRow = inHalf + r * kHidden;
        auto* dstRow = codeOut + r * kHidden;
        Reg::RegTensor<half> bInvH, x0, x1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(bInvH, inverse + r);
#pragma unroll 1
        for (unsigned c = 0; c < kHidden; c += 256u) {
            Reg::DataCopy(x0, srcRow + c);
            Reg::DataCopy(x1, srcRow + c + 128u);
            Reg::Mul(x0, x0, bInvH, hm);
            Reg::Mul(x1, x1, bInvH, hm);
            Pack256HalfToS8AndStore(dstRow + c, x0, x1, bm);
        }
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
    auto* maxima = reinterpret_cast<__ubuf__ float*>(scratch + 11264u);
    auto* inverse = reinterpret_cast<__ubuf__ half*>(maxima + 64u);
    auto* out = maxima;
    Reg::UnalignReg store;
#pragma unroll 1
    for (unsigned r = 0; r < rows; ++r) {
        auto* sPtr = sumHalf + r * 256u;
        auto* gPtr = gateHalf + r * 256u;
        Reg::RegTensor<half> ah, u0, u1, t0, t1, g0, g1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(ah, rowScaleHalf + r);
        Reg::DataCopy(u0, sPtr);
        Reg::DataCopy(u1, sPtr + 128u);
        Reg::Mul(u0, u0, ah, hm);
        Reg::Mul(u1, u1, ah, hm);
        Reg::DataCopy(g0, gPtr);
        Reg::DataCopy(g1, gPtr + 128u);
        Reg::Maxs(t0, g0, half(-10.f), hm);
        Reg::Maxs(t1, g1, half(-10.f), hm);
        Reg::Muls(t0, t0, half(-1.f), hm);
        Reg::Muls(t1, t1, half(-1.f), hm);
        Reg::Exp(t0, t0, hm);
        Reg::Exp(t1, t1, hm);
        Reg::Adds(t0, t0, half(1.f), hm);
        Reg::Adds(t1, t1, half(1.f), hm);
        Reg::Div(t0, g0, t0, hm);
        Reg::Div(t1, g1, t1, hm);
        Reg::Mul(u0, t0, u0, hm);
        Reg::Mul(u1, t1, u1, hm);
        auto* retired = Finish ? sPtr : codes + r * 256u;
        Reg::StoreAlign<half>(retired, u0, hm);
        Reg::StoreAlign<half>(retired + 128u, u1, hm);
        if constexpr (!Finish) {
            continue;
        }
        Reg::RegTensor<half> v0, v1;
        Reg::DataCopy(v0, previous + r * 256u);
        Reg::DataCopy(v1, previous + r * 256u + 128u);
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
        Reg::Arange(lanes, int32_t(0));
        Reg::Compares<int32_t, CMPMODE::LT>(live, lanes, int32_t(rows), fm);
        Reg::Duplicate(one, 1.f, fm);
        Reg::Duplicate(c127, 127.f, fm);
        Reg::Duplicate(zero, 0.f, fm);
        Reg::DataCopy(maximum, maxima);
        auto& maxBits = reinterpret_cast<Reg::RegTensor<uint32_t>&>(maximum);
        Reg::Compares<uint32_t, CMPMODE::GT>(pos, maxBits, 0u, live);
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
    for (unsigned r = 0; r < rows; ++r) {
        auto* gPtr = codes + r * 256u;
        Reg::RegTensor<half> ah, u0, u1, v0, v1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(ah, inverse + r);
        Reg::DataCopy(v0, previous + r * 256u);
        Reg::DataCopy(v1, previous + r * 256u + 128u);
        Reg::DataCopy(u0, sumHalf + r * 256u);
        Reg::DataCopy(u1, sumHalf + r * 256u + 128u);
        Reg::Mul(u0, u0, ah, hm);
        Reg::Mul(u1, u1, ah, hm);
        Reg::Mul(v0, v0, ah, hm);
        Reg::Mul(v1, v1, ah, hm);
        auto* packed = reinterpret_cast<__ubuf__ int8_t*>(gPtr);
        Pack256HalfToS8AndStore(packed, v0, v1, bm);
        Pack256HalfToS8AndStore(packed + 256u, u0, u1, bm);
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

__simd_vf__ inline void ExtractAlphaScaled16(__ubuf__ float* scaleRows, __ubuf__ float* alphaOut, unsigned count)
{
    auto rows16 = Reg::CreateMask<float, Reg::MaskPattern::VL16>();
    Reg::RegTensor<uint32_t> rowOffsets;
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(rowOffsets), int32_t(0));
    Reg::Muls(rowOffsets, rowOffsets, uint32_t(kRowScaleStrideF32), rows16);
#pragma unroll 1
    for (unsigned base = 0; base < count; base += 16u) {
        Reg::RegTensor<float> s;
        Reg::Gather(s, scaleRows + base * kRowScaleStrideF32, rowOffsets, rows16);
        Reg::Muls(s, s, kVdeqPostScale, rows16);
        Reg::StoreAlign<float>(alphaOut + base, s, rows16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ScaleExitFP16N256(__ubuf__ half* sumHalf, __ubuf__ half* rowScaleHalf, __ubuf__ half* dst,
                                          unsigned live)
{
    auto hm = Reg::CreateMask<half>();
#pragma unroll 1
    for (unsigned row = 0; row < live; ++row) {
        Reg::RegTensor<half> ah, s0, s1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(ah, rowScaleHalf + row);
        auto* sPtr = sumHalf + row * 256u;
        Reg::DataCopy(s0, sPtr);
        Reg::DataCopy(s1, sPtr + 128u);
        Reg::Mul(s0, s0, ah, hm);
        Reg::Mul(s1, s1, ah, hm);
        Reg::StoreAlign<half>(dst + row * 256u, s0, hm);
        Reg::StoreAlign<half>(dst + row * 256u + 128u, s1, hm);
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
    for (unsigned p = 0; p < 4u; ++p) {
        auto* src = proj + p * panelStride;
        auto* out = dst + p * 256u;
        Reg::RegTensor<half> x0, x1;
        Reg::DataCopy(x0, src);
        Reg::DataCopy(x1, src + 128u);
        if constexpr (!First || HasShared) {
            Reg::RegTensor<half> a0, a1;
            Reg::DataCopy(a0, out);
            Reg::DataCopy(a1, out + 128u);
            if constexpr (First) {
                Reg::Mul(a0, a0, gate, hm);
                Reg::Mul(a1, a1, gate, hm);
            }
            Reg::Add(x0, a0, x0, hm);
            Reg::Add(x1, a1, x1, hm);
        }
        Reg::StoreAlign<half>(out, x0, hm);
        Reg::StoreAlign<half>(out + 128u, x1, hm);
    }
}

template <bool HasShared>
__simd_vf__ inline void MergeOrPack4PanelsN1024(__ubuf__ half* acc, __ubuf__ half* proj, __ubuf__ half* sharedGate,
                                                unsigned rows, unsigned panelStride, unsigned firstHitMask)
{
    auto hm = Reg::CreateMask<half>();
#pragma unroll 1
    for (unsigned r = 0; r < rows; ++r) {
        auto* dst = acc + r * 1024u;
        auto* src = proj + r * 256u;
        if (((firstHitMask >> r) & 1u) != 0u) {
            MergeProjectedRow<true, HasShared>(dst, src, sharedGate + r, panelStride, hm);
        } else {
            MergeProjectedRow<false, HasShared>(dst, src, sharedGate, panelStride, hm);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <bool HasShared>
__simd_vf__ inline void MergeOrPack8PanelsN2048(__ubuf__ half* acc, __ubuf__ half* proj, __ubuf__ half* sharedGate,
                                                unsigned rows, unsigned panelStride, unsigned firstHitMask)
{
    auto hm = Reg::CreateMask<half>();
#pragma unroll 1
    for (unsigned r = 0; r < rows; ++r) {
        auto* dst = acc + r * 2048u;
        auto* src = proj + r * 256u;
        if (((firstHitMask >> r) & 1u) != 0u) {
            MergeProjectedRow<true, HasShared>(dst, src, sharedGate + r, panelStride, hm);
            MergeProjectedRow<true, HasShared>(dst + 1024u, src + 4u * panelStride, sharedGate + r, panelStride, hm);
        } else {
            MergeProjectedRow<false, HasShared>(dst, src, sharedGate, panelStride, hm);
            MergeProjectedRow<false, HasShared>(dst + 1024u, src + 4u * panelStride, sharedGate, panelStride, hm);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// 1-instruction raw CCE data copy wrappers (all len32B < 4096 Kirin X90 HW limit!).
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
                          static_cast<uint32_t>(len32B) * 32u, 0, 0, static_cast<uint32_t>(srcGap32B) * 32u,
                          static_cast<uint32_t>(dstGap32B));
}

__aicore__ inline void CopyUbToGm(__gm__ void* dst, __ubuf__ void* src, uint16_t nBurst, uint16_t len32B,
                                  uint16_t srcGap32B, uint16_t dstGap32B)
{
    copy_ubuf_to_gm_align(reinterpret_cast<__gm__ uint8_t*>(dst), reinterpret_cast<__ubuf__ uint8_t*>(src), 0, nBurst,
                          static_cast<uint32_t>(len32B) * 32u, static_cast<uint32_t>(srcGap32B),
                          static_cast<uint32_t>(dstGap32B) * 32u);
}

// Compile-time literal EVENT_ID dispatchers -> ZERO register-form WAIT_FLAG.*.S Xr!
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv01(uint32_t s)
{
    if (s == 0u) {
        set_flag(Src, Dst, EVENT_ID0);
    } else {
        set_flag(Src, Dst, EVENT_ID1);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv01(uint32_t s)
{
    if (s == 0u) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else {
        wait_flag(Src, Dst, EVENT_ID1);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv23(uint32_t s)
{
    if (s == 0u) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv23(uint32_t s)
{
    if (s == 0u) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv45(uint32_t s)
{
    if (s == 0u) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv45(uint32_t s)
{
    if (s == 0u) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv67(uint32_t s)
{
    if (s == 0u) {
        set_flag(Src, Dst, EVENT_ID6);
    } else {
        set_flag(Src, Dst, EVENT_ID7);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv67(uint32_t s)
{
    if (s == 0u) {
        wait_flag(Src, Dst, EVENT_ID6);
    } else {
        wait_flag(Src, Dst, EVENT_ID7);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv03(uint32_t s)
{
    if (s == 0u) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1u) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (s == 2u) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv03(uint32_t s)
{
    if (s == 0u) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1u) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (s == 2u) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv36(uint32_t s)
{
    if (s == 0u) {
        set_flag(Src, Dst, EVENT_ID3);
    } else if (s == 1u) {
        set_flag(Src, Dst, EVENT_ID4);
    } else if (s == 2u) {
        set_flag(Src, Dst, EVENT_ID5);
    } else {
        set_flag(Src, Dst, EVENT_ID6);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv36(uint32_t s)
{
    if (s == 0u) {
        wait_flag(Src, Dst, EVENT_ID3);
    } else if (s == 1u) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else if (s == 2u) {
        wait_flag(Src, Dst, EVENT_ID5);
    } else {
        wait_flag(Src, Dst, EVENT_ID6);
    }
}
// 3-bank Merge event dispatcher: 0->ID0, 1->ID1, 2->ID3 (preserves ID2 for downAlpha!).
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEvMerge3(uint32_t s)
{
    if (s == 0u) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1u) {
        set_flag(Src, Dst, EVENT_ID1);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEvMerge3(uint32_t s)
{
    if (s == 0u) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1u) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}
// V->MTE3 3-bank merge dispatcher: 0->ID1, 1->ID2, 2->ID3 (preserves ID0 for panelsL1 save!).
__aicore__ inline void SyncVToMte3Merge3(uint32_t s)
{
    if (s == 0u) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    } else if (s == 1u) {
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

constexpr uint32_t kMaxATileBytes = kWaveRows64 * kGroupK;
constexpr uint32_t kMaxTileElems = 16384u;
constexpr uint32_t kGateA1SlotBytes = kGateGroups * kMaxATileBytes;
constexpr uint32_t kGateA1Bytes = 2u * kGateA1SlotBytes;
constexpr uint32_t kGateSaveL1Bytes = kMaxTileElems * sizeof(half);
constexpr uint32_t kDownA1Bytes = kDownGroups * kMaxATileBytes;
constexpr uint32_t kDownHalfCols = 1024u;
constexpr uint32_t kDownL1BankHalfs = kWaveRows64 * kDownHalfCols;
constexpr uint32_t kDownL1BankBytes = kDownL1BankHalfs * sizeof(half);
constexpr uint32_t kDownL1OffHalfs = kDownA1Bytes / sizeof(half);
constexpr uint32_t kWorkL1Bytes = kGateA1Bytes + kGateSaveL1Bytes;
constexpr uint32_t kModeBGateA1OffBytes = kDownA1Bytes;
constexpr uint32_t kModeBGateSaveH0Halfs = (kDownA1Bytes + kGateA1SlotBytes) / sizeof(half);
constexpr uint32_t kModeBGateSaveH1Halfs = kModeBGateSaveH0Halfs + kMaxTileElems;
constexpr uint32_t kSavedHiddenHalfs = kModeBGateSaveH1Halfs + kMaxTileElems;
static_assert((kSavedHiddenHalfs + kMaxTileElems) * sizeof(half) <= kWorkL1Bytes);
constexpr uint32_t kModeAGateSaveHalfs = kGateA1Bytes / sizeof(half);

constexpr uint32_t kResidentSlots = 32u;
constexpr uint32_t kLookAheadSlots = 6u;
constexpr uint32_t kB1Slots = kResidentSlots + kLookAheadSlots;
constexpr uint32_t kB1SlotBytes = kHalfN256SlotBytes;
constexpr uint32_t kB1Bytes = kB1Slots * kB1SlotBytes;
constexpr uint32_t kStageL1Bytes = 2u * kMaxTokens *
                                   sizeof(half); // 32 KiB: [0..16K) compactAlpha, [16K..32K) sharedGate
constexpr uint32_t kFbufL1Bytes = 32u * 256u * sizeof(uint64_t);
constexpr uint32_t kPartialL1Elems = kMaxTileElems;
constexpr uint32_t kPartialL1Bytes = kPartialL1Elems * sizeof(half); // 32 KiB (Bank 1; Bank 0 uses free WorkL1 slot!)
constexpr uint32_t kL1TotalBytes = kWorkL1Bytes + kStageL1Bytes + kB1Bytes + kFbufL1Bytes + kPartialL1Bytes;

constexpr uint32_t kWorkL1Off = 0u;
constexpr uint32_t kStageL1Off = kWorkL1Bytes;
constexpr uint32_t kBL1Off = kStageL1Off + kStageL1Bytes;
constexpr uint32_t kFbufL1Off = kBL1Off + kB1Bytes;
constexpr uint32_t kPartialL1Off = kFbufL1Off + kFbufL1Bytes;

constexpr uint32_t kSumUbOff = 0u;
constexpr uint32_t kRawUbOff = kMaxTileElems * sizeof(half);
constexpr uint32_t kOvlUbOff = kRawUbOff + 2u * kMaxTileElems * sizeof(half);
constexpr uint32_t kMetaUbOff = kOvlUbOff + 24576u;
constexpr uint32_t kA0Bytes = 4u * kMaxATileBytes;
constexpr uint32_t kB0Bytes = 4u * kHalfN256SlotBytes;
constexpr uint32_t kC0Bytes = 2u * kMaxTileElems * sizeof(int32_t);

constexpr uint32_t kRawBankBytes = kMaxTileElems * sizeof(half);
constexpr uint32_t kRawBytes = 2u * kRawBankBytes;
constexpr uint32_t kSumBytes = kMaxTileElems * sizeof(half);
constexpr uint32_t kMetaUbBytes = 4096u;
constexpr uint32_t kOvlUbBytes = 24576u;
constexpr uint32_t kUbTotalBytes = kRawBytes + kSumBytes + kMetaUbBytes + kOvlUbBytes;

constexpr uint32_t kMetaAlphaOff = 0u;
constexpr uint32_t kMetaTokenOff = 512u;
constexpr uint32_t kDownStreamRows = 64u;
constexpr uint32_t kRoutePage = 4u * kWaveRows64;
constexpr uint32_t kMetaSharedGateOff = 1024u;
constexpr uint32_t kMetaAlphaHalfOff = 1536u;
constexpr uint32_t kMetaDownAlphaOff = 2048u;
constexpr uint32_t kMetaProbOff = 2560u;

static_assert(kMetaAlphaOff + kWaveRows64 * sizeof(float) <= kMetaTokenOff);
static_assert(kMetaTokenOff + kRoutePage * sizeof(uint16_t) <= kMetaSharedGateOff);
static_assert(kMetaSharedGateOff + 2u * kWaveRows64 * sizeof(half) <= kMetaAlphaHalfOff);
static_assert(kMetaAlphaHalfOff + 2u * kWaveRows64 * sizeof(half) <= kMetaDownAlphaOff);
static_assert(kMetaDownAlphaOff + kWaveRows64 * sizeof(float) <= kMetaProbOff);
static_assert(kMetaProbOff + (kRoutePage + kWaveRows32) * sizeof(float) <= kMetaUbBytes);

static_assert(kWorkL1Bytes == kDownA1Bytes + 2u * kDownL1BankBytes);
static_assert((kModeBGateSaveH1Halfs + kMaxTileElems) * sizeof(half) <= kWorkL1Bytes);
static_assert(kL1TotalBytes == 1048576u);
static_assert(kB0Bytes <= 65536u);
static_assert(kUbTotalBytes == 126976u && kUbTotalBytes < 131072u);

struct RoutePlan8K {
    uint32_t bucketBase[kMaxExperts + 1];
    uint32_t count[kMaxExperts];
    uint32_t unique;
    uint32_t peakMe;
};

struct Wave8KEngine {
    enum class WeightPhase : uint8_t { GateUpHalf0 = 0, GateUpHalf1 = 1, GateAll = 2, UpAll = 3, DownAll = 4 };
    struct WeightLookAhead {
        GM_ADDR bank;
        WeightPhase phase;
    };

    template <class T>
    static __aicore__ inline LocalTensor<T> WorkL1()
    {
        return StaticLocal<TPosition::A1, Hardware::L1, T>(kWorkL1Off, kWorkL1Bytes);
    }
    static __aicore__ inline LocalTensor<half> StageL1()
    {
        return StaticLocal<TPosition::A1, Hardware::L1, half>(kStageL1Off, kStageL1Bytes);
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
    static __aicore__ inline LocalTensor<half> PartialL1()
    {
        return StaticLocal<TPosition::B1, Hardware::L1, half>(kPartialL1Off, kPartialL1Bytes);
    }

    struct DeferredHeadEpi {
        bool active = false;
        bool isUp = false;
        bool l1Direct = false;
        bool splitM = false;
        bool needAlphaSignal = false;
        uint32_t live = 0u;
        uint32_t mPhys = 0u;
        uint32_t rows0 = 0u;
        uint32_t rows1 = 0u;
        uint32_t alphaSlot = 0u;
        uint32_t gateSaveOffHalfs = 0u;
        uint32_t halfIdx = 0u;
        uint32_t first = 0u;
        uint32_t aSlotBase = 0u;
    };

    template <uint32_t kMStride = kWaveRows64>
    __aicore__ inline void FixAccumGroupToL1(__cbuf__ half* bank0, __cbuf__ half* bank1, __cc__ int32_t* cSrc,
                                             uint32_t g, uint32_t mPhys)
    {
        constexpr uint16_t kTileN = 256u;
        if (g > 0u) {
            auto* prev = ((g & 1u) != 0u) ? bank0 : bank1;
            set_elt_src_para(((reinterpret_cast<uint64_t>(prev) >> 5u) << 16u) | uint64_t{kMStride});
        }
        auto* dst = ((g & 1u) == 0u) ? bank0 : bank1;
        copy_matrix_cc_to_cbuf(dst, cSrc, 0, kTileN, static_cast<uint16_t>(mPhys), kMStride * 16u,
                               static_cast<uint16_t>(mPhys), 0, 0, static_cast<uint64_t>(QuantMode_t::VDEQF16), 0,
                               false, false, 0, 0, false, false, static_cast<uint8_t>(g != 0u), 0, false, false, false);
    }

    template <uint32_t kMStride = kWaveRows64>
    __aicore__ inline void FixAccumFinalToUb(__ubuf__ half* dstUb, __cbuf__ half* bank0, __cbuf__ half* bank1,
                                             __cc__ int32_t* cSrc, uint32_t g, uint32_t mAct, uint32_t mPhys,
                                             uint32_t rowOffset = 0u)
    {
        constexpr uint16_t kTileN = 256u;
        auto* prev = (((g & 1u) != 0u) ? bank0 : bank1) + rowOffset * 16u;
        set_elt_src_para(((reinterpret_cast<uint64_t>(prev) >> 5u) << 16u) | uint64_t{kMStride});
        copy_matrix_cc_to_ub(dstUb, cSrc + rowOffset * 16u, 0, kTileN, static_cast<uint16_t>(mAct), kTileN,
                             static_cast<uint16_t>(mPhys), 0, 0, static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false,
                             true, 0, 0, false, false, 1u, 0, false, false, false);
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
            const DataCopyParams saveCp{1u, static_cast<uint16_t>((d.live * 256u) / 16u), 0u, 0u};
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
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
        if (d.l1Direct || d.halfIdx) {
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);
        }
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
        auto* gate = d.l1Direct ? rawPtr0 : rawPtr1;
        ExecUpSwigluHalf(d.halfIdx != 0u, sumPtr, gate, alphaPtr, prevPtr, scalePtr, d.rows0, rawPtr0);
        if (!d.splitM) {
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            if (d.needAlphaSignal) {
                SetFlag01<PIPE_V, PIPE_S>(d.alphaSlot);
            }
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if (d.l1Direct) {
            DataCopyEnhancedParams l1Layout{};
            l1Layout.blockMode = BlockMode::BLOCK_MODE_VECTOR;
            const DataCopyParams cp{1u, static_cast<uint16_t>(d.rows0 * kInner / 32u), 0u, 0u};
            DataCopy(WorkL1<half>()[kSavedHiddenHalfs], rawHalf0, cp, l1Layout);
            if (!d.splitM) {
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
                pendingModeBHiddenMte3_ = true;
            }
        } else {
            DataCopy(downA8[static_cast<uint64_t>(d.first) * kInner], codeUb, d.rows0 * kInner);
            if (!d.splitM) {
                if (d.halfIdx) {
                    DataCopy(downAlpha[static_cast<uint64_t>(d.first)], scaleUb, (d.live + 7u) & ~7u);
                }
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                pendingUpMte3_ = true;
            }
        }
    }

    __aicore__ inline void RunDeferredUpPriorLoad1(const DeferredHeadEpi& d)
    {
        if (d.halfIdx && d.splitM) {
            auto previous = OvlUb<half>();
            const uint32_t saved = d.l1Direct ? kSavedHiddenHalfs : (d.aSlotBase / sizeof(half));
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
            wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
            DataCopy(previous, WorkL1<half>()[saved + d.rows0 * 256u], d.rows1 * 256u);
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
        if (d.halfIdx) {
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
        }
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
        auto* codes = rawPtr0 + off * 256u;
        auto* gate = d.l1Direct ? codes : (rawPtr1 + off * 256u);
        ExecUpSwigluHalf(d.halfIdx != 0u, sumPtr + off * 256u, gate, alphaPtr + off, prevPtr, scalePtr + off, d.rows1,
                         codes);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        if (d.needAlphaSignal) {
            SetFlag01<PIPE_V, PIPE_S>(d.alphaSlot);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        if (d.l1Direct) {
            DataCopyEnhancedParams l1Layout{};
            l1Layout.blockMode = BlockMode::BLOCK_MODE_VECTOR;
            const DataCopyParams cp{1u, static_cast<uint16_t>(d.rows1 * kInner / 32u), 0u, 0u};
            DataCopy(WorkL1<half>()[kSavedHiddenHalfs + off * 256u], rawHalf0[off * 256u], cp, l1Layout);
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
            pendingModeBHiddenMte3_ = true;
        } else {
            DataCopy(downA8[static_cast<uint64_t>(d.first + off) * kInner], codeUb[off * kInner], d.rows1 * kInner);
            if (d.halfIdx) {
                DataCopy(downAlpha[static_cast<uint64_t>(d.first)], scaleUb, (d.live + 7u) & ~7u);
            }
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            pendingUpMte3_ = true;
        }
    }

    __aicore__ __attribute__((noinline)) void FlushDeferredHeadEpi(GlobalTensor<int8_t>& downA8,
                                                                   GlobalTensor<float>& downAlpha)
    {
        if (!deferredEpi_.active) {
            return;
        }
        if (!deferredEpi_.isUp) {
            RunDeferredGateEpi(deferredEpi_);
        } else {
            RunDeferredUpHalf0(deferredEpi_, downA8, downAlpha);
            if (deferredEpi_.splitM) {
                RunDeferredUpPriorLoad1(deferredEpi_);
                RunDeferredUpHalf1(deferredEpi_, downA8, downAlpha);
            }
        }
        deferredEpi_.active = false;
    }
    static __aicore__ inline LocalTensor<int8_t> AL0()
    {
        return StaticLocal<TPosition::A2, Hardware::L0A, int8_t>(0u, kA0Bytes);
    }
    static __aicore__ inline LocalTensor<int8_t> BL0()
    {
        return StaticLocal<TPosition::B2, Hardware::L0B, int8_t>(0u, kB0Bytes);
    }
    static __aicore__ inline LocalTensor<int32_t> CL0()
    {
        return StaticLocal<TPosition::CO1, Hardware::L0C, int32_t>(0u, kC0Bytes);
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

    __aicore__ inline void Init()
    {
        set_loop3_para(1);
        set_quant_pre(0x3f800000ULL);
        fbuf_ = AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, 256u);
        set_fpc((reinterpret_cast<uint64_t>(fbuf_) >> 7) << 8);
    }

    __aicore__ inline void StageSharedGateToL1(GlobalTensor<half>& sharedGateGm, uint32_t liveTokens)
    {
        const uint32_t aligned = (liveTokens + 15u) & ~15u;
        DataCopy(StageL1()[kMaxTokens], sharedGateGm, aligned);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    }

    __aicore__ inline void Deinit() { AscendCUtils::FreeTemporaryFbBuffer<uint64_t>(fbuf_); }

    template <pipe_t SrcPipe, pipe_t DstPipe>
    static __aicore__ inline void SetFlag01(uint32_t slot)
    {
        if (slot == 0u) {
            set_flag(SrcPipe, DstPipe, EVENT_ID0);
        } else {
            set_flag(SrcPipe, DstPipe, EVENT_ID1);
        }
    }

    template <pipe_t SrcPipe, pipe_t DstPipe>
    static __aicore__ inline void WaitFlag01(uint32_t slot)
    {
        if (slot == 0u) {
            wait_flag(SrcPipe, DstPipe, EVENT_ID0);
        } else {
            wait_flag(SrcPipe, DstPipe, EVENT_ID1);
        }
    }

    template <pipe_t SrcPipe, pipe_t DstPipe>
    static __aicore__ inline void SetFlag23(uint32_t slot)
    {
        if (slot == 0u) {
            set_flag(SrcPipe, DstPipe, EVENT_ID2);
        } else {
            set_flag(SrcPipe, DstPipe, EVENT_ID3);
        }
    }

    template <pipe_t SrcPipe, pipe_t DstPipe>
    static __aicore__ inline void WaitFlag23(uint32_t slot)
    {
        if (slot == 0u) {
            wait_flag(SrcPipe, DstPipe, EVENT_ID2);
        } else {
            wait_flag(SrcPipe, DstPipe, EVENT_ID3);
        }
    }

    __aicore__ inline void DrainVToS()
    {
        if (alphaBusy[0]) {
            wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
            alphaBusy[0] = false;
        }
        if (alphaBusy[1]) {
            wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
            alphaBusy[1] = false;
        }
        if (sgBusy[0]) {
            wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
            sgBusy[0] = false;
        }
        if (sgBusy[1]) {
            wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
            sgBusy[1] = false;
        }
    }

    __aicore__ inline int32_t ReadLastLiveRow(GM_ADDR lastLiveRowAddr)
    {
        auto ub = MetaUb<int32_t>();
        auto gm = Tensor<int32_t>(lastLiveRowAddr, 1ULL);
        const DataCopyExtParams ext{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        const DataCopyPadExtParams<int32_t> pad{true, 0U, 7U, 0};
        DataCopyPad(ub, gm, ext, pad);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        const int32_t val = ub.GetValue(0);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        return val;
    }

    __aicore__ inline LocalTensor<float> AlphaUb() { return MetaUb<float>()[kMetaAlphaOff / 4u]; }
    __aicore__ inline LocalTensor<float> ProbUb() { return MetaUb<float>()[kMetaProbOff / 4u + routeLane]; }
    __aicore__ inline LocalTensor<half> AlphaHalfUb() { return MetaUb<half>()[kMetaAlphaHalfOff / 2u]; }
    __aicore__ inline LocalTensor<float> DownAlphaUb() { return MetaUb<float>()[kMetaDownAlphaOff / 4u]; }
    __aicore__ inline LocalTensor<half> SharedGateUb(uint32_t planSlot)
    {
        return MetaUb<half>()[kMetaSharedGateOff / 2u + planSlot * kWaveRows64];
    }

    static __aicore__ inline bool Is32KPhase(WeightPhase p) { return p >= WeightPhase::GateAll; }

    __aicore__ inline void ReadU32PageSafe(LocalTensor<uint32_t>& dst, GlobalTensor<uint32_t>& src, uint64_t baseSlot,
                                           uint32_t count)
    {
        const uint32_t aligned = count & ~7u;
        if (aligned > 0u) {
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
        const uint32_t aligned = count & ~15u;
        if (aligned > 0u) {
            DataCopy(dst, src[baseSlot], aligned);
        }
        if (__builtin_expect(aligned < count, 0)) {
            const uint32_t rem = count - aligned;
            const DataCopyExtParams ext{1U, static_cast<uint32_t>(rem * sizeof(half)), 0U, 0U, 0U};
            const DataCopyPadExtParams<half> pad{true, 0U, static_cast<uint8_t>(16U - rem), static_cast<half>(0.0f)};
            DataCopyPad(dst[aligned], src[baseSlot + static_cast<uint64_t>(aligned)], ext, pad);
        }
    }

    __aicore__ __attribute__((noinline)) int32_t BuildPlanSpill(GlobalTensor<uint32_t>& idsGm,
                                                                GlobalTensor<uint32_t>& probsBitsGm,
                                                                GlobalTensor<half>& probsHalfGm, bool probIsFp16,
                                                                GlobalTensor<uint16_t>& routeTokensGm,
                                                                GlobalTensor<uint32_t>& sortedProbsGm, uint32_t mTokens,
                                                                uint32_t numExperts, uint32_t topK, RoutePlan8K& plan)
    {
        constexpr uint32_t chunk = 32u;
        constexpr uint32_t slotStride = 64u;
        constexpr uint32_t maxSlots = kMaxTokens * kMaxTopK;
        constexpr uint32_t pageRows = 128u;
        constexpr uint32_t pageWords = pageRows * kMaxTopK;
        constexpr uint32_t kProbHalf0OffBytes = 4u * pageWords * sizeof(uint32_t) + kMaxExperts * sizeof(uint32_t) +
                                                kMaxExperts * sizeof(uint16_t) + 32u * sizeof(uint32_t);
        constexpr uint32_t kProbHalf1OffBytes = kProbHalf0OffBytes + pageWords * sizeof(half);
        static_assert(maxSlots * 6u <= kB1Bytes);
        static_assert((maxSlots / chunk) * 2u <= kMetaUbBytes);
        static_assert(kMaxExperts * slotStride * 2u <= kSumBytes);
        static_assert(kMaxExperts * slotStride * 4u <= kRawBytes);
        static_assert((kProbHalf0OffBytes % 32u) == 0u && (kProbHalf1OffBytes % 32u) == 0u);
        static_assert(kProbHalf1OffBytes + pageWords * sizeof(half) <= kOvlUbBytes);

        auto ids0 = OvlUb<uint32_t>();
        auto probs0 = OvlUb<uint32_t>()[pageWords];
        auto ids1 = OvlUb<uint32_t>()[2u * pageWords];
        auto probs1 = OvlUb<uint32_t>()[3u * pageWords];
        auto probsHalf0 = OvlUb<half>()[kProbHalf0OffBytes / sizeof(half)];
        auto probsHalf1 = OvlUb<half>()[kProbHalf1OffBytes / sizeof(half)];
        auto slots = SumUb<uint16_t>();
        auto scores = RawUb<uint32_t>();
        auto savedSlots = BL1<uint16_t>();
        auto savedScores = BL1<uint32_t>()[maxSlots / 2u];
        auto* owners = reinterpret_cast<__ubuf__ uint16_t*>(MetaUb<uint16_t>().GetPhyAddr());
        auto* idPtr0 = reinterpret_cast<__ubuf__ uint32_t*>(ids0.GetPhyAddr());
        auto* probPtr0 = reinterpret_cast<__ubuf__ uint32_t*>(probs0.GetPhyAddr());
        auto* idPtr1 = reinterpret_cast<__ubuf__ uint32_t*>(ids1.GetPhyAddr());
        auto* probPtr1 = reinterpret_cast<__ubuf__ uint32_t*>(probs1.GetPhyAddr());
        auto* probHalfPtr0 = reinterpret_cast<__ubuf__ half*>(probsHalf0.GetPhyAddr());
        auto* probHalfPtr1 = reinterpret_cast<__ubuf__ half*>(probsHalf1.GetPhyAddr());
        auto* slot = reinterpret_cast<__ubuf__ uint16_t*>(slots.GetPhyAddr());
        auto* score = reinterpret_cast<__ubuf__ uint32_t*>(scores.GetPhyAddr());
        auto* countUb = reinterpret_cast<__ubuf__ uint32_t*>(OvlUb<uint32_t>()[4u * pageWords].GetPhyAddr());
        auto* dirtyList = reinterpret_cast<__ubuf__ uint16_t*>(countUb + kMaxExperts);
        auto* valOut0 = reinterpret_cast<__ubuf__ uint32_t*>(dirtyList + kMaxExperts);
        auto* valOut1 = valOut0 + 16u;

        Duplicate(OvlUb<uint32_t>()[4u * pageWords], 0u, kMaxExperts);
        PipeBarrier<PIPE_V>();
        set_flag(PIPE_V, PIPE_S, EVENT_ID5);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID5);

        // A short final page must not disable validation and unrolling on earlier pages.
        const bool fastVecVal = topK == 8u;
        const bool useVecStage = fastVecVal || probIsFp16;
        uint32_t chunks = 0u;
        bool prevSubFlushed = false;
        {
            const uint32_t rows0 = mTokens < pageRows ? mTokens : pageRows;
            ReadU32PageSafe(ids0, idsGm, 0ULL, rows0 * topK);
            if (probIsFp16) {
                ReadHalfPageSafe(probsHalf0, probsHalfGm, 0ULL, rows0 * topK);
            } else {
                ReadU32PageSafe(probs0, probsBitsGm, 0ULL, rows0 * topK);
            }
            if (useVecStage) {
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                if (probIsFp16 && fastVecVal && ((rows0 & 15u) == 0u)) {
                    VF_CALL<WidenAndValidateRoutePageVF>(
                        idPtr0, probHalfPtr0, reinterpret_cast<__ubuf__ float*>(probPtr0), valOut0, rows0 * topK);
                } else if (probIsFp16) {
                    VF_CALL<WidenHalfToFloatVF>(reinterpret_cast<__ubuf__ float*>(probPtr0), probHalfPtr0,
                                                rows0 * topK);
                } else if ((rows0 & 15u) == 0u) {
                    VF_CALL<ValidateRoutePageVF>(idPtr0, probPtr0, valOut0, rows0 * topK);
                }
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            } else {
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            }
        }
        uint32_t pageIdx = 0u;
#pragma unroll 1
        for (uint32_t t = 0u; t < mTokens; t += pageRows, ++pageIdx) {
            const uint32_t cur = pageIdx & 1u;
            const uint32_t nxt = cur ^ 1u;
            const uint32_t rows = mTokens - t < pageRows ? mTokens - t : pageRows;
            const bool fastPage = fastVecVal && ((rows & 15u) == 0u);
            if (t + pageRows < mTokens) {
                if (pageIdx >= 1u) {
                    WaitFlag01<PIPE_S, PIPE_MTE2>(nxt);
                }
                const uint32_t nRows = mTokens - (t + pageRows) < pageRows ? mTokens - (t + pageRows) : pageRows;
                const uint64_t nextBaseSlot = static_cast<uint64_t>(t + pageRows) * static_cast<uint64_t>(topK);
                auto idsN = nxt ? ids1 : ids0;
                ReadU32PageSafe(idsN, idsGm, nextBaseSlot, nRows * topK);
                if (probIsFp16) {
                    auto probsHalfN = nxt ? probsHalf1 : probsHalf0;
                    ReadHalfPageSafe(probsHalfN, probsHalfGm, nextBaseSlot, nRows * topK);
                } else {
                    auto probsN = nxt ? probs1 : probs0;
                    ReadU32PageSafe(probsN, probsBitsGm, nextBaseSlot, nRows * topK);
                }
                if (useVecStage) {
                    SetFlag01<PIPE_MTE2, PIPE_V>(nxt);
                } else {
                    SetFlag01<PIPE_MTE2, PIPE_S>(nxt);
                }
            }
            if (useVecStage) {
                WaitFlag01<PIPE_V, PIPE_S>(cur);
                if (fastPage) {
                    auto* vOut = cur ? valOut1 : valOut0;
                    if (__builtin_expect((vOut[0] >= numExperts) || (vOut[8] == 0x7f800000u), 0)) {
                        if (t + pageRows < mTokens) {
                            WaitFlag01<PIPE_MTE2, PIPE_V>(nxt);
                        }
                        if (prevSubFlushed) {
                            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
                        }
                        PipeBarrier<PIPE_MTE3>();
                        return -1;
                    }
                }
            } else {
                WaitFlag01<PIPE_MTE2, PIPE_S>(cur);
            }
            if (useVecStage && (t + pageRows < mTokens)) {
                const uint32_t nRows = mTokens - (t + pageRows) < pageRows ? mTokens - (t + pageRows) : pageRows;
                WaitFlag01<PIPE_MTE2, PIPE_V>(nxt);
                if (probIsFp16 && fastVecVal && ((nRows & 15u) == 0u)) {
                    VF_CALL<WidenAndValidateRoutePageVF>(nxt ? idPtr1 : idPtr0, nxt ? probHalfPtr1 : probHalfPtr0,
                                                         reinterpret_cast<__ubuf__ float*>(nxt ? probPtr1 : probPtr0),
                                                         nxt ? valOut1 : valOut0, nRows * topK);
                } else if (probIsFp16) {
                    VF_CALL<WidenHalfToFloatVF>(reinterpret_cast<__ubuf__ float*>(nxt ? probPtr1 : probPtr0),
                                                nxt ? probHalfPtr1 : probHalfPtr0, nRows * topK);
                } else if ((nRows & 15u) == 0u) {
                    VF_CALL<ValidateRoutePageVF>(nxt ? idPtr1 : idPtr0, nxt ? probPtr1 : probPtr0,
                                                 nxt ? valOut1 : valOut0, nRows * topK);
                }
                SetFlag01<PIPE_V, PIPE_S>(nxt);
            }
            auto* id = cur ? idPtr1 : idPtr0;
            auto* prob = cur ? probPtr1 : probPtr0;
#pragma unroll 1
            for (uint32_t rSub = 0u; rSub < rows; rSub += 32u) {
                if (prevSubFlushed) {
                    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
                    prevSubFlushed = false;
                }
                const uint32_t rEnd = (rSub + 32u < rows) ? (rSub + 32u) : rows;
                uint32_t dirtyCnt = 0u;
                if (fastPage) {
#pragma unroll 1
                    for (uint32_t r = rSub; r < rEnd; ++r) {
                        const uint32_t tok = t + r;
                        const uint32_t tag = (tok + 1u) << 16;
                        auto* idRow = id + r * 8u;
                        auto* probRow = prob + r * 8u;
                        const uint32_t e0 = idRow[0], e1 = idRow[1], e2 = idRow[2], e3 = idRow[3];
                        const uint32_t p0 = probRow[0], p1 = probRow[1], p2 = probRow[2], p3 = probRow[3];
                        const uint32_t e4 = idRow[4], e5 = idRow[5], e6 = idRow[6], e7 = idRow[7];
                        const uint32_t p4 = probRow[4], p5 = probRow[5], p6 = probRow[6], p7 = probRow[7];
#define PUSH_ONE(EX, PX)                                                             \
    do {                                                                             \
        const uint32_t ent = countUb[(EX)];                                          \
        if (__builtin_expect((ent & 0xffff0000u) == tag, 0)) {                       \
            if (t + pageRows < mTokens) {                                            \
                WaitFlag01<PIPE_V, PIPE_S>(nxt);                                     \
            }                                                                        \
            PipeBarrier<PIPE_MTE3>();                                                \
            return -1;                                                               \
        }                                                                            \
        const uint32_t pos = ent & 63u;                                              \
        const uint32_t dst = ((EX) << 6) | pos;                                      \
        slot[dst] = static_cast<uint16_t>(tok);                                      \
        score[dst] = (PX);                                                           \
        countUb[(EX)] = tag | ((ent & 0xffffu) + 1u);                                \
        if (__builtin_expect((pos & 31u) == 31u, 0)) {                               \
            dirtyList[dirtyCnt++] = static_cast<uint16_t>(((EX) << 1) | (pos >> 5)); \
        }                                                                            \
    } while (0)
                        PUSH_ONE(e0, p0);
                        PUSH_ONE(e1, p1);
                        PUSH_ONE(e2, p2);
                        PUSH_ONE(e3, p3);
                        PUSH_ONE(e4, p4);
                        PUSH_ONE(e5, p5);
                        PUSH_ONE(e6, p6);
                        PUSH_ONE(e7, p7);
#undef PUSH_ONE
                    }
                } else {
#pragma unroll 1
                    for (uint32_t r = rSub; r < rEnd; ++r) {
                        const uint32_t tok = t + r;
                        const uint32_t tag = (tok + 1u) << 16;
                        auto* idRow = id + r * topK;
                        auto* probRow = prob + r * topK;
#pragma unroll 1
                        for (uint32_t k = 0u; k < topK; ++k) {
                            const uint32_t e = idRow[k];
                            const uint32_t p = probRow[k];
                            if (__builtin_expect((e >= numExperts) || ((p & 0x7f800000u) == 0x7f800000u), 0)) {
                                if (t + pageRows < mTokens) {
                                    if (useVecStage) {
                                        WaitFlag01<PIPE_V, PIPE_S>(nxt);
                                    } else {
                                        WaitFlag01<PIPE_MTE2, PIPE_S>(nxt);
                                    }
                                }
                                PipeBarrier<PIPE_MTE3>();
                                return -1;
                            }
                            const uint32_t ent = countUb[e];
                            if (__builtin_expect((ent & 0xffff0000u) == tag, 0)) {
                                if (t + pageRows < mTokens) {
                                    if (useVecStage) {
                                        WaitFlag01<PIPE_V, PIPE_S>(nxt);
                                    } else {
                                        WaitFlag01<PIPE_MTE2, PIPE_S>(nxt);
                                    }
                                }
                                PipeBarrier<PIPE_MTE3>();
                                return -1;
                            }
                            const uint32_t pos = ent & 63u;
                            const uint32_t dst = (e << 6) | pos;
                            slot[dst] = static_cast<uint16_t>(tok);
                            score[dst] = p;
                            countUb[e] = tag | ((ent & 0xffffu) + 1u);
                            if (__builtin_expect((pos & 31u) == 31u, 0)) {
                                dirtyList[dirtyCnt++] = static_cast<uint16_t>((e << 1) | (pos >> 5));
                            }
                        }
                    }
                }
                if (dirtyCnt > 0u) {
                    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
                    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
#pragma unroll 1
                    for (uint32_t d = 0u; d < dirtyCnt; ++d) {
                        const uint32_t code = dirtyList[d];
                        const uint32_t e = code >> 1;
                        const uint32_t half = code & 1u;
                        const uint32_t srcOff = (e << 6) | (half << 5);
                        owners[chunks] = static_cast<uint16_t>(e);
                        DataCopy(savedSlots[chunks * chunk], slots[srcOff], chunk);
                        DataCopy(savedScores[chunks * chunk], scores[srcOff], chunk);
                        ++chunks;
                    }
                    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
                    prevSubFlushed = true;
                }
            }
            if (t + 2u * pageRows < mTokens) {
                SetFlag01<PIPE_S, PIPE_MTE2>(cur);
            }
        }
        if (prevSubFlushed) {
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
            prevSubFlushed = false;
        }
        auto* writeAt = countUb;
        uint32_t cursor = 0u;
#pragma unroll 1
        for (uint32_t e = 0u; e < numExperts; ++e) {
            const uint32_t count = countUb[e] & 0xffffu;
            plan.count[e] = count;
            plan.bucketBase[e] = cursor;
            writeAt[e] = cursor;
            if (!count) {
                continue;
            }
            ++plan.unique;
            if (count > plan.peakMe) {
                plan.peakMe = count;
            }
            const uint32_t aligned = (count + 15u) & ~15u;
            const uint32_t prefix = count & ~(chunk - 1u);
            const uint32_t tailHalf = (prefix & 32u);
            for (uint32_t i = count; i < aligned; ++i) {
                slot[e * slotStride + tailHalf + (i - prefix)] = 0u;
                score[e * slotStride + tailHalf + (i - prefix)] = 0u;
            }
            cursor += aligned;
        }
        plan.bucketBase[numExperts] = cursor;
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
#pragma unroll 1
        for (uint32_t e = 0u; e < numExperts; ++e) {
            const uint32_t prefix = plan.count[e] & ~(chunk - 1u);
            const uint32_t base = plan.bucketBase[e] + prefix;
            const uint32_t tail = plan.bucketBase[e + 1u] - base;
            if (!tail) {
                continue;
            }
            const uint32_t tailHalf = (prefix & 32u);
            DataCopy(routeTokensGm[static_cast<uint64_t>(base)], slots[e * slotStride + tailHalf], tail);
            DataCopy(sortedProbsGm[static_cast<uint64_t>(base)], scores[e * slotStride + tailHalf], tail);
        }
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
        constexpr uint32_t halfBatch = 256u;
        constexpr uint32_t halfElems = halfBatch * chunk;
        bool mte3Busy[2] = {false, false};
        uint32_t bIdx = 0u;
        if (chunks > 0u) {
            const uint32_t b0 = chunks < halfBatch ? chunks : halfBatch;
            DataCopy(slots[0u], savedSlots[0u], b0 * chunk);
            DataCopy(scores[0u], savedScores[0u], b0 * chunk);
            set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID0);
        }
#pragma unroll 1
        for (uint32_t i = 0u; i < chunks; i += halfBatch, ++bIdx) {
            const uint32_t cur = bIdx & 1u;
            const uint32_t nxt = cur ^ 1u;
            const uint32_t batch = chunks - i < halfBatch ? chunks - i : halfBatch;
            if (i + halfBatch < chunks) {
                if (mte3Busy[nxt]) {
                    WaitFlag01<PIPE_MTE3, PIPE_MTE1>(nxt);
                    mte3Busy[nxt] = false;
                }
                const uint32_t nBatch = chunks - (i + halfBatch) < halfBatch ? chunks - (i + halfBatch) : halfBatch;
                DataCopy(slots[nxt * halfElems], savedSlots[(i + halfBatch) * chunk], nBatch * chunk);
                DataCopy(scores[nxt * halfElems], savedScores[(i + halfBatch) * chunk], nBatch * chunk);
                SetFlag01<PIPE_MTE1, PIPE_MTE3>(nxt);
            }
            WaitFlag01<PIPE_MTE1, PIPE_MTE3>(cur);
            const uint32_t baseOff = cur * halfElems;
#pragma unroll 1
            for (uint32_t j = 0u; j < batch; ++j) {
                const uint32_t e = owners[i + j];
                const uint32_t pos = writeAt[e];
                DataCopy(routeTokensGm[static_cast<uint64_t>(pos)], slots[baseOff + j * chunk], chunk);
                DataCopy(sortedProbsGm[static_cast<uint64_t>(pos)], scores[baseOff + j * chunk], chunk);
                writeAt[e] = pos + chunk;
            }
            if (i + 2u * halfBatch < chunks) {
                SetFlag01<PIPE_MTE3, PIPE_MTE1>(cur);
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
        for (uint32_t e = 0u; e < numExperts; ++e) {
            plan.count[e] = 0u;
        }
        plan.unique = 0u;
        plan.peakMe = 0u;
        const uint32_t stride = (mTokens + 15u) & ~15u;
        if (stride * numExperts <= kSumBytes / sizeof(uint16_t)) {
            auto ids = OvlUb<uint32_t>();
            auto probs = OvlUb<uint32_t>()[2048u];
            auto probsHalf = OvlUb<half>()[8192u]; // byte offset 16384..20479 <= kOvlUbBytes (24576)
            auto slots = SumUb<uint16_t>();
            auto scores = RawUb<uint32_t>();
            auto* id = reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr());
            auto* prob = reinterpret_cast<__ubuf__ uint32_t*>(probs.GetPhyAddr());
            auto* probHalf = reinterpret_cast<__ubuf__ half*>(probsHalf.GetPhyAddr());
            auto* slot = reinterpret_cast<__ubuf__ uint16_t*>(slots.GetPhyAddr());
            auto* score = reinterpret_cast<__ubuf__ uint32_t*>(scores.GetPhyAddr());
            if (numExperts == topK && topK == 8u && mTokens % 64u == 0u && mTokens * topK <= 2048u) {
                DataCopy(ids, idsGm, mTokens * topK);
                if (probIsFp16) {
                    DataCopy(probsHalf, probsHalfGm, mTokens * topK);
                } else {
                    DataCopy(probs, probsBitsGm, mTokens * topK);
                }
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                if (probIsFp16) {
                    VF_CALL<WidenHalfToFloatVF>(reinterpret_cast<__ubuf__ float*>(prob), probHalf, mTokens * topK);
                    PipeBarrier<PIPE_V>();
                }
                VF_CALL<PermuteCompleteRoute>(id, prob, score, score + 2048u, mTokens);
                for (uint32_t i = 0u; i < mTokens; ++i) {
                    slot[i] = static_cast<uint16_t>(i);
                }
                set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                if (score[2048u] == 0x7f800000u) {
                    return -1;
                }
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                plan.unique = topK;
                plan.peakMe = mTokens;
                for (uint32_t e = 0u; e < topK; ++e) {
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
            for (uint32_t t = 0u; t < mTokens; t += 256u) {
                const uint32_t rows = mTokens - t < 256u ? mTokens - t : 256u;
                const uint64_t baseSlot = static_cast<uint64_t>(t) * static_cast<uint64_t>(topK);
                ReadU32PageSafe(ids, idsGm, baseSlot, rows * topK);
                if (probIsFp16) {
                    ReadHalfPageSafe(probsHalf, probsHalfGm, baseSlot, rows * topK);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
                    VF_CALL<WidenHalfToFloatVF>(reinterpret_cast<__ubuf__ float*>(prob), probHalf, rows * topK);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
                    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                } else {
                    ReadU32PageSafe(probs, probsBitsGm, baseSlot, rows * topK);
                    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                }
                for (uint32_t r = 0u; r < rows; ++r) {
                    const uint32_t tag = (t + r + 1u) << 16;
                    for (uint32_t k = 0u; k < topK; ++k) {
                        const uint32_t src = r * topK + k;
                        const uint32_t e = id[src];
                        const uint32_t p = prob[src];
                        if ((e >= numExperts) || ((p & 0x7f800000u) == 0x7f800000u)) {
                            return -1;
                        }
                        const uint32_t entry = plan.count[e];
                        if ((entry & 0xffff0000u) == tag) {
                            return -1;
                        }
                        const uint32_t count = entry & 0xffffu;
                        const uint32_t dst = e * stride + count;
                        slot[dst] = static_cast<uint16_t>(t + r);
                        score[dst] = p;
                        plan.count[e] = tag | (count + 1u);
                    }
                }
                set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
                if (probIsFp16) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                }
            }
            uint32_t cursor = 0u;
            for (uint32_t e = 0u; e < numExperts; ++e) {
                const uint32_t count = plan.count[e] & 0xffffu;
                plan.count[e] = count;
                plan.bucketBase[e] = cursor;
                if (!count) {
                    continue;
                }
                ++plan.unique;
                if (count > plan.peakMe) {
                    plan.peakMe = count;
                }
                const uint32_t aligned = (count + 15u) & ~15u;
                for (uint32_t i = count; i < aligned; ++i) {
                    slot[e * stride + i] = 0u;
                    score[e * stride + i] = 0u;
                }
                cursor += aligned;
            }
            plan.bucketBase[numExperts] = cursor;
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            for (uint32_t e = 0u; e < numExperts; ++e) {
                const uint32_t base = plan.bucketBase[e];
                const uint32_t aligned = plan.bucketBase[e + 1u] - base;
                if (!aligned) {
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

    __aicore__ inline void PrepareRows(GlobalTensor<half>& source, GlobalTensor<int8_t>& codes, uint32_t live)
    {
        auto rawHalf = RawUb<half>();
        constexpr uint32_t kBatch = 8u;
        constexpr uint32_t kBankHalfs = kBatch * kHidden;
        const uint32_t numBatches = (live + kBatch - 1u) / kBatch;
        if (numBatches == 0u) {
            return;
        }
        auto compactStageF32 = OvlUb<float>()[256u];
        auto compactStageH16 = MetaUb<half>();
        auto* stageL1Ptr = reinterpret_cast<__cbuf__ half*>(StageL1().GetPhyAddr());
        auto* stageH16Ptr = reinterpret_cast<__ubuf__ half*>(compactStageH16.GetPhyAddr());
        uint32_t hBank = 0u;
        {
            const uint32_t count = (live < kBatch) ? live : kBatch;
            DataCopy(rawHalf[0u], source[0u], count * kHidden);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        }
#pragma unroll 1
        for (uint32_t b = 0u; b < numBatches; ++b) {
            const uint32_t bank = b & 1u;
            if (b + 1u < numBatches) {
                const uint32_t nextBank = (b + 1u) & 1u;
                const uint32_t nextBase = (b + 1u) * kBatch;
                const uint32_t nextCount = (live - nextBase < kBatch) ? (live - nextBase) : kBatch;
                if (b + 1u >= 2u) {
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
            auto packedScales = OvlUb<float>()[bank * 64u];
            WaitEv01<PIPE_MTE2, PIPE_V>(bank);
            if (b >= 2u) {
                WaitEv01<PIPE_MTE3, PIPE_V>(bank);
            }
            VF_CALL<FastQuantizeHalfToS8Contig2048>(reinterpret_cast<__ubuf__ half*>(input.GetPhyAddr()),
                                                    reinterpret_cast<__ubuf__ int8_t*>(packedCodes.GetPhyAddr()),
                                                    reinterpret_cast<__ubuf__ float*>(packedScales.GetPhyAddr()),
                                                    count);
            VF_CALL<ExtractAlphaScaled16>(
                reinterpret_cast<__ubuf__ float*>(packedScales.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(compactStageF32[(b & 1u) * 8u].GetPhyAddr()), 16u);
            if ((b & 1u) == 1u || b + 1u == numBatches) {
                PipeBarrier<PIPE_V>();
                Cast(compactStageH16[hBank * 16u], compactStageF32, RoundMode::CAST_NONE, 16u);
                PipeBarrier<PIPE_V>();
            }
            if (b + 2u < numBatches) {
                SetEv01<PIPE_V, PIPE_MTE2>(bank);
            }
            SetEv01<PIPE_V, PIPE_MTE3>(bank);
            WaitEv01<PIPE_V, PIPE_MTE3>(bank);
            DataCopy(codes[static_cast<uint64_t>(base) * kHidden], packedCodes, count * kHidden);
            if ((b & 1u) == 1u) {
                CopyUbToL1(stageL1Ptr + (base - kBatch), stageH16Ptr + hBank * 16u, 1u, 1u, 0u, 0u);
                hBank ^= 1u;
            } else if (b + 1u == numBatches) {
                CopyUbToL1(stageL1Ptr + base, stageH16Ptr + hBank * 16u, 1u, 1u, 0u, 0u);
                hBank ^= 1u;
            }
            if (b + 2u < numBatches) {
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

    uint32_t routePageBase = 0xffffffffu;
    uint32_t routePageEnd = 0u;
    uint32_t routeLane = 0u;

    __aicore__ __attribute__((noinline)) void LoadWaveTokens(GlobalTensor<uint16_t>& routeTokensGm,
                                                             GlobalTensor<float>& sortedProbsGm, uint32_t bucket,
                                                             uint32_t live, uint32_t first, uint32_t rows,
                                                             uint32_t* tokensOut, uint32_t pageRows = kRoutePage)
    {
        const uint32_t reqStart = bucket + first;
        const uint32_t reqEnd = reqStart + rows;
        auto slotUb = MetaUb<uint16_t>()[kMetaTokenOff / sizeof(uint16_t)];
        if (routePageBase == 0xffffffffu || reqStart < routePageBase || reqEnd > routePageEnd) {
            const uint32_t alignedPage = first / pageRows * pageRows;
            const uint32_t page = (alignedPage + kRoutePage >= first + rows) ? alignedPage : first;
            const uint32_t base = bucket + page;
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
            const uint32_t count = live - page < kRoutePage ? live - page : kRoutePage;
            DataCopy(slotUb, routeTokensGm[static_cast<uint64_t>(base)], (count + 15u) & ~15u);
            DataCopy(MetaUb<float>()[kMetaProbOff / sizeof(float)], sortedProbsGm[static_cast<uint64_t>(base)],
                     (count + 7u) & ~7u);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            routePageBase = base;
            routePageEnd = base + count;
        }
        routeLane = reqStart - routePageBase;
        auto* sp = reinterpret_cast<__ubuf__ uint16_t*>(slotUb.GetPhyAddr()) + routeLane;
        uint32_t i = 0u;
        if ((routeLane & 1u) == 0u) {
            auto* sp32 = reinterpret_cast<__ubuf__ uint32_t*>(sp);
            for (; i + 8u <= rows; i += 8u) {
                const uint32_t p0 = sp32[(i >> 1) + 0u];
                const uint32_t p1 = sp32[(i >> 1) + 1u];
                const uint32_t p2 = sp32[(i >> 1) + 2u];
                const uint32_t p3 = sp32[(i >> 1) + 3u];
                tokensOut[i + 0u] = p0 & 0xFFFFu;
                tokensOut[i + 1u] = p0 >> 16;
                tokensOut[i + 2u] = p1 & 0xFFFFu;
                tokensOut[i + 3u] = p1 >> 16;
                tokensOut[i + 4u] = p2 & 0xFFFFu;
                tokensOut[i + 5u] = p2 >> 16;
                tokensOut[i + 6u] = p3 & 0xFFFFu;
                tokensOut[i + 7u] = p3 >> 16;
            }
            for (; i + 2u <= rows; i += 2u) {
                const uint32_t p = sp32[i >> 1];
                tokensOut[i] = p & 0xFFFFu;
                tokensOut[i + 1u] = p >> 16;
            }
        }
        for (; i < rows; ++i) {
            tokensOut[i] = static_cast<uint32_t>(sp[i]);
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }

    __aicore__ inline void FillAlphaHalfFromStage(uint32_t liveTokens, const uint32_t* tokens, uint32_t live,
                                                  uint32_t mPhys, uint32_t alphaSlot)
    {
        if (alphaBusy[alphaSlot]) {
            WaitFlag01<PIPE_V, PIPE_S>(alphaSlot);
            alphaBusy[alphaSlot] = false;
        }
        auto* dst = reinterpret_cast<__ubuf__ half*>(AlphaHalfUb()[alphaSlot * kWaveRows64].GetPhyAddr());
        const bool fastContig = (live > 0u) && ((tokens[0] & 15u) == 0u) &&
                                (live == 1u || (tokens[live - 1u] - tokens[0] == live - 1u));
        if (fastContig) {
            set_flag(PIPE_S, PIPE_MTE1, EVENT_ID5);
            wait_flag(PIPE_S, PIPE_MTE1, EVENT_ID5);
            CopyL1ToUb(dst, reinterpret_cast<__cbuf__ half*>(StageL1()[tokens[0]].GetPhyAddr()), 1u,
                       static_cast<uint16_t>((live + 15u) >> 4), 0u, 0u);
            if (live < mPhys) {
                set_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
                for (uint32_t r = live; r < mPhys; ++r) {
                    dst[r] = static_cast<half>(0.0f);
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
            } else {
                set_flag(PIPE_MTE1, PIPE_V, EVENT_ID5);
                wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID5);
            }
            return;
        }
        const uint32_t alignedStart = tokens[0] & ~15u;
        const uint32_t alignedEnd = (tokens[live - 1u] + 16u) & ~15u;
        const uint32_t span = alignedEnd - alignedStart;
        __ubuf__ half* stageUb = nullptr;
        uint32_t baseTok = 0u;
        if (span <= 3072u) {
            // Free OvlUb [16K..22K): disjoint from Gate+Up [0..16K) and FusedUpExitSwigluQuantS8 maxima/inverse
            // [22K..22.5K)!
            stageUb = reinterpret_cast<__ubuf__ half*>(OvlUb<half>()[8192u].GetPhyAddr());
            baseTok = alignedStart;
            CopyL1ToUb(stageUb, reinterpret_cast<__cbuf__ half*>(StageL1()[alignedStart].GetPhyAddr()), 1u,
                       static_cast<uint16_t>(span >> 4), 0u, 0u);
        } else {
            // Degenerate >3072-token span at M=4096/8192: sync PIPE_V before reusing OvlUb[0..16K)
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID5);
            wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID5);
            stageUb = reinterpret_cast<__ubuf__ half*>(OvlUb<half>().GetPhyAddr());
            CopyL1ToUb(stageUb, reinterpret_cast<__cbuf__ half*>(StageL1().GetPhyAddr()), 1u,
                       static_cast<uint16_t>((liveTokens + 15u) >> 4), 0u, 0u);
        }
        set_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
        uint32_t r = 0u;
        for (; r + 4u <= live; r += 4u) {
            const uint32_t t0 = tokens[r] - baseTok, t1 = tokens[r + 1u] - baseTok;
            const uint32_t t2 = tokens[r + 2u] - baseTok, t3 = tokens[r + 3u] - baseTok;
            const half a0 = stageUb[t0], a1 = stageUb[t1], a2 = stageUb[t2], a3 = stageUb[t3];
            dst[r] = a0;
            dst[r + 1u] = a1;
            dst[r + 2u] = a2;
            dst[r + 3u] = a3;
        }
        for (; r < live; ++r) {
            dst[r] = stageUb[tokens[r] - baseTok];
        }
        for (; r < mPhys; ++r) {
            dst[r] = static_cast<half>(0.0f);
        }
        set_flag(PIPE_S, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_S, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
    }

    __aicore__ inline void IssueGateARange(GlobalTensor<int8_t>& packedA, const uint32_t* tokens, uint32_t rStart,
                                           uint32_t rEnd, uint32_t mPhys, uint32_t slotBaseBytes)
    {
        auto a1 = WorkL1<int8_t>()[slotBaseBytes];
        for (uint32_t row = rStart; row < rEnd;) {
            const uint32_t step = row + 1u < rEnd ? tokens[row + 1u] - tokens[row] : 1u;
            const uint32_t stride = step <= 31u ? step : 1u;
            uint32_t count = 1u;
            while (row + count < rEnd && tokens[row + count] == tokens[row] + count * stride) {
                ++count;
            }
            const Nd2NzParams cp{1u,
                                 static_cast<uint16_t>(count),
                                 kHidden,
                                 0u,
                                 static_cast<uint16_t>(stride * kHidden),
                                 static_cast<uint16_t>(mPhys),
                                 1u,
                                 0u};
            DataCopy(a1[row * 32u], packedA[static_cast<uint64_t>(tokens[row]) * kHidden], cp);
            row += count;
        }
    }

    __aicore__ __attribute__((noinline)) void IssueFullGateAOnly(GlobalTensor<int8_t>& packedA, const uint32_t* tokens,
                                                                 uint32_t live, uint32_t mPhys, uint32_t slotBaseBytes)
    {
        auto a1 = WorkL1<int8_t>()[slotBaseBytes];
        const bool contiguous = live > 1u && tokens[live - 1u] - tokens[0] == live - 1u;
        if (contiguous) {
            const Nd2NzParams cp{1u,      static_cast<uint16_t>(live),  kHidden, 0u,
                                 kHidden, static_cast<uint16_t>(mPhys), 1u,      0u};
            DataCopy(a1, packedA[static_cast<uint64_t>(tokens[0]) * kHidden], cp);
        } else {
            IssueGateARange(packedA, tokens, 0u, live, mPhys, slotBaseBytes);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }

    __aicore__ __attribute__((noinline)) void CacheAGatePipelined(GlobalTensor<int8_t>& packedA, uint32_t liveTokens,
                                                                  const uint32_t* tokens, uint32_t live, uint32_t mPhys,
                                                                  uint32_t slotBaseBytes, uint32_t alphaSlot,
                                                                  bool prefetched = false)
    {
        if (!prefetched) {
            IssueFullGateAOnly(packedA, tokens, live, mPhys, slotBaseBytes);
        }
        FillAlphaHalfFromStage(liveTokens, tokens, live, mPhys, alphaSlot);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }

    __aicore__ __attribute__((noinline)) void IssueGateAQuarters(GlobalTensor<int8_t>& packedA, const uint32_t* tokens,
                                                                 uint32_t live, uint32_t mPhys, uint32_t slotBaseBytes)
    {
        const bool contiguous = live > 1u && tokens[live - 1u] - tokens[0] == live - 1u;
#pragma unroll 1
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t kOff = q * 512u;
            auto a1 = WorkL1<int8_t>()[slotBaseBytes + q * 4u * mPhys * kGroupK];
            if (contiguous) {
                const Nd2NzParams cp{1u,      static_cast<uint16_t>(live),  512u, 0u,
                                     kHidden, static_cast<uint16_t>(mPhys), 1u,   0u};
                DataCopy(a1, packedA[static_cast<uint64_t>(tokens[0]) * kHidden + kOff], cp);
            } else {
                for (uint32_t row = 0u; row < live;) {
                    const uint32_t step = (row + 1u < live) ? (tokens[row + 1u] - tokens[row]) : 1u;
                    const uint32_t stride = (step >= 1u && step <= 31u) ? step : 1u;
                    uint32_t count = 1u;
                    while (row + count < live && tokens[row + count] == tokens[row] + count * stride) {
                        ++count;
                    }
                    const Nd2NzParams cp{1u,
                                         static_cast<uint16_t>(count),
                                         512u,
                                         0u,
                                         static_cast<uint16_t>(stride * kHidden),
                                         static_cast<uint16_t>(mPhys),
                                         1u,
                                         0u};
                    DataCopy(a1[row * 32u], packedA[static_cast<uint64_t>(tokens[row]) * kHidden + kOff], cp);
                    row += count;
                }
            }
            SetEv03<PIPE_MTE2, PIPE_MTE1>(q);
        }
    }

    __aicore__ inline void IssueDownA(GlobalTensor<int8_t>& downA8, GlobalTensor<float>& downAlpha, uint32_t first,
                                      uint32_t live, uint32_t mPhys)
    {
        auto alphaUb = AlphaUb();
        if (alphaUbBusy) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            alphaUbBusy = false;
        }
        const uint32_t alphaCopyCount = (live + 7u) & ~7u;
        const Nd2NzParams cp{1u, static_cast<uint16_t>(live), kInner, 0u, kInner, static_cast<uint16_t>(mPhys), 1u, 0u};
        DataCopy(alphaUb, downAlpha[static_cast<uint64_t>(first)], alphaCopyCount);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        DataCopy(WorkL1<int8_t>(), downA8[static_cast<uint64_t>(first) * kInner], cp);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }

    __aicore__ __attribute__((noinline)) void CacheADownGrouped(GlobalTensor<int8_t>& downA8,
                                                                GlobalTensor<float>& downAlpha, uint32_t first,
                                                                uint32_t live, uint32_t mPhys, bool prefetched = false)
    {
        auto alphaUb = AlphaUb();
        if (!prefetched) {
            IssueDownA(downA8, downAlpha, first, live, mPhys);
        }
        if (first == 0u || !prefetched) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        VF_CALL<ScaleDownAlphaToHalf>(reinterpret_cast<__ubuf__ float*>(alphaUb.GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ float*>(ProbUb().GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ half*>(AlphaHalfUb().GetPhyAddr()));
        PipeBarrier<PIPE_V>();
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        alphaUbBusy = true;
    }

    // Zero-copy reader for PR#2's shared W4A8 FRACTAL_Z layouts:
    //   gate_up_w[e]: [g(16), k_half(2), arm(2), n16(32), 16, 32] (k_half stride = 32,768 B = 1024 blks)
    //   down_w[e]:    [g(4),  k_half(2), p512(4), n16(32), 16, 32] (k_half stride = 65,536 B = 2048 blks)
    __aicore__ inline void CopyWeightSlot(GlobalTensor<int8_t>& weights, uint32_t base, uint32_t slotIdx,
                                          WeightPhase phase)
    {
        const uint32_t dstSlot = (base + slotIdx) % kB1Slots;
        if (Is32KPhase(phase)) {
            const uint32_t s32 = slotIdx >> 1;
            if (phase == WeightPhase::DownAll) {
                // Fix #1 (DownAll): 2 x 16,384 B (512 blks), gap 49,152 B (1536 blks) -> start-to-start 65,536 B.
                const uint32_t g = s32 & 3u;
                const uint32_t p512 = s32 >> 2;
                const uint64_t srcByteOff = static_cast<uint64_t>(g) * 131072ULL +
                                            static_cast<uint64_t>(p512) * 16384ULL;
                const DataCopyParams cp{2u, 512u, 1536u, 0u};
                DataCopy(BL1<int8_t>()[dstSlot * kB1SlotBytes], weights[srcByteOff], cp);
            } else {
                // Fix #2 (GateAll/UpAll): 2 x 16,384 B (512 blks), gap 16,384 B (512 blks) -> start-to-start 32,768 B.
                const uint32_t g = s32;
                const uint32_t arm = (phase == WeightPhase::UpAll) ? 1u : 0u;
                const uint64_t srcByteOff = static_cast<uint64_t>(g) * 65536ULL + static_cast<uint64_t>(arm) * 16384ULL;
                const DataCopyParams cp{2u, 512u, 512u, 0u};
                DataCopy(BL1<int8_t>()[dstSlot * kB1SlotBytes], weights[srcByteOff], cp);
            }
        } else {
            // Fix #3 (GateUpHalf0/1): 2 x 8,192 B (256 blks), gap 24,576 B (768 blks) -> start-to-start 32,768 B.
            const uint32_t arm = slotIdx >> 4;
            const uint32_t g = slotIdx & 15u;
            const uint32_t subHalf = (phase == WeightPhase::GateUpHalf1) ? 1u : 0u;
            const uint64_t srcByteOff = static_cast<uint64_t>(g) * 65536ULL + static_cast<uint64_t>(arm) * 16384ULL +
                                        static_cast<uint64_t>(subHalf) * 8192ULL;
            const DataCopyParams cp{2u, 256u, 768u, 0u};
            DataCopy(BL1<int8_t>()[dstSlot * kB1SlotBytes], weights[srcByteOff], cp);
        }
    }

    __aicore__ inline void BeginWeightPhaseHead(GlobalTensor<int8_t>& weights, GlobalTensor<float>& scales,
                                                WeightPhase phase, WeightLookAhead next)
    {
        auto srcF32 = SumUb<float>();
        if (phase == WeightPhase::DownAll) {
            DataCopy(srcF32, scales, kDownScales);
        } else if (phase == WeightPhase::GateAll || phase == WeightPhase::UpAll) {
            const uint32_t armOff = (phase == WeightPhase::UpAll) ? 512u : 0u;
            const DataCopyParams cp{16u, 64u, 64u, 0u};
            DataCopy(srcF32, scales[armOff], cp);
        } else {
            const uint32_t subOff = (phase == WeightPhase::GateUpHalf1) ? 256u : 0u;
            const DataCopyParams cp{32u, 32u, 32u, 0u};
            DataCopy(srcF32, scales[subOff], cp);
        }
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        const uint32_t step = Is32KPhase(phase) ? 2u : 1u;
#pragma unroll 1
        for (uint32_t s = residentAhead; s < kResidentSlots; s += step) {
            CopyWeightSlot(weights, residentBase, s, phase);
        }
        residentAhead = 0u;
        mte1SyncedSlot = -1;
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        bL1ReadyPending = true;
        nextBank = next.bank;
        nextPhase = next.phase;
    }

    __aicore__ __attribute__((noinline)) void BeginWeightPhaseTail()
    {
        auto srcF32 = SumUb<float>();
        auto dstU32 = RawUb<uint32_t>();
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        VF_CALL<EncodeVdeqFbufTable>(reinterpret_cast<__ubuf__ uint32_t*>(dstU32.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ float*>(srcF32.GetPhyAddr()), kResidentSlots * 256u);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        DataCopyEnhancedParams l1Layout{};
        l1Layout.blockMode = BlockMode::BLOCK_MODE_VECTOR;
        const DataCopyParams cp{1u, static_cast<uint16_t>(kFbufL1Bytes / 32u), 0u, 0u};
        DataCopy(FbufL1(), RawUb<uint64_t>(), cp, l1Layout);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
        fbufReadyPending = true;
    }

    __aicore__ inline void BeginWeightPhase(GlobalTensor<int8_t>& weights, GlobalTensor<float>& scales,
                                            WeightPhase phase, WeightLookAhead next)
    {
        BeginWeightPhaseHead(weights, scales, phase, next);
        BeginWeightPhaseTail();
    }

    __aicore__ inline void PrefetchNext(bool canReuse, uint32_t maxDoneSlot)
    {
        if (nextBank == nullptr || residentAhead >= kResidentSlots) {
            return;
        }
        const uint32_t step = Is32KPhase(nextPhase) ? 2u : 1u;
        if (residentAhead >= kLookAheadSlots) {
            const uint32_t reusedHi = (residentAhead - kLookAheadSlots) + (step - 1u);
            if (!canReuse || reusedHi > maxDoneSlot) {
                return;
            }
            if (static_cast<int32_t>(reusedHi) > mte1SyncedSlot) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                mte1SyncedSlot = static_cast<int32_t>(maxDoneSlot);
            }
        }
        const uint64_t bytes = (nextPhase == WeightPhase::DownAll) ? kDownBytes : kGateBytes;
        auto next = Tensor<int8_t>(nextBank, bytes);
        CopyWeightSlot(next, residentBase + kResidentSlots, residentAhead, nextPhase);
        residentAhead += step;
    }

    __aicore__ inline void AdvanceResident()
    {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        set_flag(PIPE_FIX, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_MTE3, EVENT_ID1);
        residentBase = (residentBase + kResidentSlots) % kB1Slots;
    }

    __aicore__ inline void LoadMmadGroupGate(uint32_t idx, uint32_t aSlotBase, uint32_t aGroup, uint32_t bResSlot,
                                             bool is32K, uint32_t subH, uint32_t aTileBytes, bool waitPrevArm,
                                             bool nativeNZ)
    {
        if (bL1ReadyPending) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            bL1ReadyPending = false;
        }
        const LoadData2DParams loadA{0u, static_cast<uint8_t>(aTileBytes / 512u), 1u, 0u, 0u, false, 0u};
        const uint32_t slot = idx & 1u;
        if (idx >= 2u || waitPrevArm) {
            WaitEv36<PIPE_M, PIPE_MTE1>(slot);
        }
        auto aTile = AL0()[slot * kMaxATileBytes];
        auto src = WorkL1<int8_t>()[aSlotBase + aGroup * aTileBytes];
        if (nativeNZ) {
            const LoadData2DParams nz{0u, static_cast<uint8_t>(aTileBytes / 2048u), 1u, 0u, 3u, false, 0u};
#pragma unroll 4
            for (uint32_t plane = 0u; plane < 4u; ++plane) {
                const uint32_t dst = plane * 512u;
                LoadData(aTile[dst], src[plane * (aTileBytes / 4u)], nz);
            }
        } else {
            LoadData(aTile, src, loadA);
        }
        if (is32K) {
            const LoadData2DParams loadBStripe256{0u, 16u, 1u, 0u, 0u, false, 0u};
            const uint32_t weightPage = (residentBase + 2u * aGroup) % kB1Slots;
            const uint32_t bBase = weightPage * kB1SlotBytes + subH * 8192u;
            LoadData(BL0()[slot * kHalfN256SlotBytes], BL1<int8_t>()[bBase], loadBStripe256);
            LoadData(BL0()[slot * kHalfN256SlotBytes + 8192u], BL1<int8_t>()[bBase + 16384u], loadBStripe256);
        } else {
            const LoadData2DParams loadB256{0u, 32u, 1u, 0u, 0u, false, 0u};
            const uint32_t weightPage = (residentBase + bResSlot) % kB1Slots;
            LoadData(BL0()[slot * kHalfN256SlotBytes], BL1<int8_t>()[weightPage * kB1SlotBytes], loadB256);
        }
        SetEv45<PIPE_MTE1, PIPE_M>(slot);
    }

    __aicore__ inline void LoadMmadGroupDownN256(uint32_t idx, uint32_t aGroup, uint32_t p512, uint32_t subH,
                                                 uint32_t aTileBytes, bool nativeNZ)
    {
        if (bL1ReadyPending) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            bL1ReadyPending = false;
        }
        const LoadData2DParams loadA{0u, static_cast<uint8_t>(aTileBytes / 512u), 1u, 0u, 0u, false, 0u};
        const LoadData2DParams loadBStripe256{0u, 16u, 1u, 0u, 0u, false, 0u};
        const uint32_t slot = idx & 3u;
        const uint32_t s32 = p512 * 4u + aGroup;
        const uint32_t weightPage = (residentBase + 2u * s32) % kB1Slots;
        const uint32_t bBase = weightPage * kB1SlotBytes + subH * 8192u;
        if (idx >= 4u) {
            WaitEv36<PIPE_M, PIPE_MTE1>(slot);
        }
        if (idx < 4u && p512 == 0u) {
            auto aTile = AL0()[slot * kMaxATileBytes];
            auto src = WorkL1<int8_t>()[aGroup * aTileBytes];
            if (nativeNZ) {
                const LoadData2DParams nz{0u, static_cast<uint8_t>(aTileBytes / 2048u), 1u, 0u, 3u, false, 0u};
#pragma unroll 4
                for (uint32_t plane = 0u; plane < 4u; ++plane) {
                    const uint32_t dst = plane * 512u;
                    LoadData(aTile[dst], src[plane * (aTileBytes / 4u)], nz);
                }
            } else {
                LoadData(aTile, src, loadA);
            }
        }
        LoadData(BL0()[slot * kHalfN256SlotBytes], BL1<int8_t>()[bBase], loadBStripe256);
        LoadData(BL0()[slot * kHalfN256SlotBytes + 8192u], BL1<int8_t>()[bBase + 16384u], loadBStripe256);
        SetEv45<PIPE_MTE1, PIPE_M>(slot & 1u);
    }

    __aicore__ inline void MmadGroupN256(uint32_t idx, uint32_t totalGroups, uint32_t mPhys, bool chainOut = false,
                                         bool chainIn = false, bool down = false)
    {
        const uint32_t slot = idx & 1u;
        WaitEv45<PIPE_MTE1, PIPE_M>(slot);
        if (idx >= 2u || chainIn) {
            WaitEv45<PIPE_FIX, PIPE_M>(slot);
        }
        auto c = CL0()[slot * kMaxTileElems];
        const uint32_t abSlot = down ? (idx & 3u) : slot;
        auto a = AL0()[abSlot * kMaxATileBytes];
        auto b = BL0()[abSlot * kHalfN256SlotBytes];
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a.GetPhyAddr()),
                 reinterpret_cast<__cb__ void*>(b.GetPhyAddr()), uint64_t(0), static_cast<uint16_t>(mPhys),
                 static_cast<uint16_t>(kGroupK), static_cast<uint16_t>(256u), uint8_t(0), false, false, true);
        if (idx + (down ? 4u : 2u) < totalGroups || chainOut) {
            SetEv36<PIPE_M, PIPE_MTE1>(abSlot);
        }
        SetEv45<PIPE_M, PIPE_FIX>(slot);
    }

    __aicore__ __attribute__((noinline)) void ScatterDownA1L1Range(LocalTensor<int8_t>& codeUb, uint32_t halfIdx,
                                                                   uint32_t mPhys, uint32_t mbStart, uint32_t mbEnd)
    {
        const uint32_t aTileBytes = mPhys * kGroupK;
        DataCopyEnhancedParams layout{};
        layout.blockMode = BlockMode::BLOCK_MODE_VECTOR;
        const DataCopyParams gatherCode{static_cast<uint16_t>(kMinWaveRows), 1u,
                                        static_cast<uint16_t>(kInner / 32u - 1u), 0u};
#pragma unroll 1
        for (uint32_t subG = 0u; subG < 2u; ++subG) {
            const uint32_t g = halfIdx * 2u + subG;
#pragma unroll 1
            for (uint32_t stripe = 0u; stripe < 2u; ++stripe) {
                for (uint32_t mb = mbStart; mb < mbEnd; ++mb) {
                    for (uint32_t ks = 0u; ks < 2u; ++ks) {
                        const uint32_t srcOff = (mb * kMinWaveRows) * kInner + g * 128u + stripe * 64u + ks * 32u;
                        const uint32_t dstOff = g * aTileBytes + (mb * 4u + stripe * 2u + ks) * 512u;
                        DataCopy(WorkL1<int8_t>()[dstOff], codeUb[srcOff], gatherCode, layout);
                    }
                }
            }
        }
    }

    __aicore__ __attribute__((noinline)) void RunGateOrUpArm(
        uint32_t live, uint32_t mPhys, uint32_t aSlotBase, uint32_t alphaSlot, bool is32K, uint32_t armOrSubH,
        bool doFusedSwiglu, uint32_t gateSaveOffHalfs, bool allowPrefetchReuse, bool chainOut, bool chainIn,
        bool chainInFromV, bool l1DirectDown, uint32_t halfIdx, uint32_t first, GlobalTensor<int8_t>& downA8,
        GlobalTensor<float>& downAlpha, bool interleavePrefetchA, GlobalTensor<int8_t>& packedAGm,
        const uint32_t* nextTokens, uint32_t nextRows, uint32_t nextMPhys, uint32_t nextASlotBase,
        bool waitQuarterA = false, bool signalAlphaOnDefer = false)
    {
        (void)chainInFromV;
        const uint32_t aTileBytes = mPhys * kGroupK;
        set_loop3_para(1);
        set_fpc((reinterpret_cast<uint64_t>(fbuf_) >> 7) << 8);
        constexpr uint32_t kGroups = kGateGroups;
        constexpr uint32_t kTileN = 256u;
        const uint32_t bBaseSlot = is32K ? 0u : (armOrSubH * kGateGroups);
        const uint32_t elems = live * kTileN;
        constexpr uint16_t kFbufBursts = static_cast<uint16_t>(kTileN * sizeof(uint64_t) / 128u);
        auto sumHalf = SumUb<half>();
        auto rawHalf0 = RawUb<half>();
        auto rawHalf1 = RawUb<half>()[kMaxTileElems];
        auto* sumPtr = reinterpret_cast<__ubuf__ half*>(sumHalf.GetPhyAddr());
        auto* rawPtr0 = reinterpret_cast<__ubuf__ half*>(rawHalf0.GetPhyAddr());
        auto* rawPtr1 = reinterpret_cast<__ubuf__ half*>(rawHalf1.GetPhyAddr());
        auto* cPtr0 = reinterpret_cast<__cc__ int32_t*>(CL0().GetPhyAddr());
        auto* cPtr1 = reinterpret_cast<__cc__ int32_t*>(CL0()[kMaxTileElems].GetPhyAddr());
        auto* fbufL1Base = reinterpret_cast<__cbuf__ uint64_t*>(FbufL1().GetPhyAddr());
        auto* partialBank0 = reinterpret_cast<__cbuf__ half*>(WorkL1<half>()[kModeAGateSaveHalfs].GetPhyAddr());
        auto* partialBank1 = reinterpret_cast<__cbuf__ half*>(PartialL1().GetPhyAddr());
        auto* alphaPtr = reinterpret_cast<__ubuf__ half*>(AlphaHalfUb()[alphaSlot * kWaveRows64].GetPhyAddr());
        const bool splitM = doFusedSwiglu && (live > 16u);
        const uint32_t rows0 = splitM ? ((live >= 48u) ? 32u : 16u) : live;
        const uint32_t rows1 = live - rows0;
        const bool delayPrefetchForPrior = interleavePrefetchA && deferredEpi_.active && deferredEpi_.isUp &&
                                           deferredEpi_.halfIdx && deferredEpi_.splitM;
        if (waitQuarterA) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        }
        LoadMmadGroupGate(0u, aSlotBase, 0u, bBaseSlot, is32K, armOrSubH, aTileBytes, chainIn, true);
#pragma unroll 1
        for (uint32_t g = 0u; g < kGroups; ++g) {
            const uint32_t slot = g & 1u;
            if (g + 1u < kGroups) {
                if (waitQuarterA) {
                    if (g == 3u) {
                        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
                    } else if (g == 7u) {
                        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
                    } else if (g == 11u) {
                        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
                    }
                }
                LoadMmadGroupGate(g + 1u, aSlotBase, g + 1u, bBaseSlot + g + 1u, is32K, armOrSubH, aTileBytes,
                                  chainIn && (g == 0u), true);
            }
            MmadGroupN256(g, kGroups, mPhys, chainOut, chainIn && (g < 2u));
            if (fbufReadyPending) {
                wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
                fbufReadyPending = false;
            }
            auto* fSrc = fbufL1Base + (g * 2u + armOrSubH) * 256u;
            // Strict BAR.F bracketing MOV_L1_TO_FB also drains prior g-1 FIX_L0C_TO_L1 write before g reads it.
            PipeBarrier<PIPE_FIX>();
            copy_cbuf_to_fbuf(fbuf_, fSrc, 1, kFbufBursts, 0, 0);
            PipeBarrier<PIPE_FIX>();
            if (g == 4u && doFusedSwiglu && halfIdx && !l1DirectDown) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                DataCopy(WorkL1<int8_t>()[aSlotBase], downA8[static_cast<uint64_t>(first) * kInner], live * kInner);
                set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
            }
            // LoadMmadGroupGate(g+1) already ran for g+1 < kGroups -> advance maxDoneSlot by 1 group!
            const uint32_t doneG = (g + 1u < kGroups) ? (g + 1u) : g;
            const uint32_t maxDoneSlot = is32K ? (2u * doneG + 1u) : (bBaseSlot + doneG);
            PrefetchNext(allowPrefetchReuse, maxDoneSlot);
            if (allowPrefetchReuse && g == 0u) {
                PrefetchNext(true, maxDoneSlot);
            }
            // Overlapped deferred epilogue execution on idle PIPE_V during g=0..14!
            if (deferredEpi_.active) {
                if (!deferredEpi_.isUp) {
                    if (g == 0u) {
                        RunDeferredGateEpi(deferredEpi_);
                        deferredEpi_.active = false;
                    }
                } else {
                    if (g == 0u) {
                        RunDeferredUpHalf0(deferredEpi_, downA8, downAlpha);
                        if (!deferredEpi_.splitM) {
                            deferredEpi_.active = false;
                        }
                    } else if (g == 3u && deferredEpi_.splitM) {
                        RunDeferredUpPriorLoad1(deferredEpi_);
                    } else if (g == 4u && deferredEpi_.splitM) {
                        RunDeferredUpHalf1(deferredEpi_, downA8, downAlpha);
                        deferredEpi_.active = false;
                    }
                }
            }
            if (interleavePrefetchA) {
                if (!delayPrefetchForPrior) {
                    if (g == 0u) {
                        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                    }
                    const uint32_t r0 = g * 4u;
                    if ((g & 3u) == 0u && r0 < nextRows) {
                        const uint32_t r1 = (r0 + 16u < nextRows) ? (r0 + 16u) : nextRows;
                        IssueGateARange(packedAGm, nextTokens, r0, r1, nextMPhys, nextASlotBase);
                    }
                } else {
                    // Wait until g=3 RunDeferredUpPriorLoad1 finished reading WorkL1[nextASlotBase]!
                    if (g == 4u) {
                        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                    }
                    if (g == 4u || g == 8u || g == 12u || g == 14u) {
                        const uint32_t chunkIdx = (g == 4u) ? 0u : (g == 8u) ? 1u : (g == 12u) ? 2u : 3u;
                        const uint32_t r0 = chunkIdx * 16u;
                        if (r0 < nextRows) {
                            const uint32_t r1 = (r0 + 16u < nextRows) ? (r0 + 16u) : nextRows;
                            IssueGateARange(packedAGm, nextTokens, r0, r1, nextMPhys, nextASlotBase);
                        }
                    }
                }
                if (g == kGroups - 1u) {
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
                }
            }
            // Early overlapped MTE1 preload of saved Gate (Mode B) and prior SwiGLU rows0 (Mode A/B):
            // rawPtr0 and OvlUb are completely untouched by PIPE_FIX during g=0..15!
            if (g == 10u && doFusedSwiglu && l1DirectDown) {
                if (pendingModeBHiddenMte3_) {
                    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
                    pendingModeBHiddenMte3_ = false;
                }
                CopyL1ToUb(rawPtr0, reinterpret_cast<__cbuf__ half*>(WorkL1<half>()[gateSaveOffHalfs].GetPhyAddr()), 1u,
                           static_cast<uint16_t>(elems >> 4), 0u, 0u);
                if (halfIdx) {
                    CopyL1ToUb(reinterpret_cast<__ubuf__ half*>(OvlUb<half>().GetPhyAddr()),
                               reinterpret_cast<__cbuf__ half*>(WorkL1<half>()[kSavedHiddenHalfs].GetPhyAddr()), 1u,
                               static_cast<uint16_t>(rows0 << 4), 0u, 0u);
                }
                set_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);
            } else if (g == 13u && doFusedSwiglu && !l1DirectDown && halfIdx) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
                CopyL1ToUb(reinterpret_cast<__ubuf__ half*>(OvlUb<half>().GetPhyAddr()),
                           reinterpret_cast<__cbuf__ half*>(WorkL1<half>()[aSlotBase / sizeof(half)].GetPhyAddr()), 1u,
                           static_cast<uint16_t>(rows0 << 4), 0u, 0u);
                set_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);
            }
            WaitEv45<PIPE_M, PIPE_FIX>(slot);
            auto* cSrc = (slot == 0u) ? cPtr0 : cPtr1;
            if (g < kGroups - 1u) {
                FixAccumGroupToL1<kWaveRows64>(partialBank0, partialBank1, cSrc, g, mPhys);
                if (g + 2u < kGroups || chainOut) {
                    SetEv45<PIPE_FIX, PIPE_M>(slot);
                }
            } else {
                if (chainIn) {
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                }
                if (splitM) {
                    FixAccumFinalToUb<kWaveRows64>(sumPtr, partialBank0, partialBank1, cSrc, g, rows0, mPhys, 0u);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                    FixAccumFinalToUb<kWaveRows64>(sumPtr + rows0 * kTileN, partialBank0, partialBank1, cSrc, g, rows1,
                                                   mPhys, rows0);
                    if (chainOut) {
                        SetEv45<PIPE_FIX, PIPE_M>(slot);
                    }
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                } else {
                    FixAccumFinalToUb<kWaveRows64>(sumPtr, partialBank0, partialBank1, cSrc, g, live, mPhys, 0u);
                    if (chainOut) {
                        SetEv45<PIPE_FIX, PIPE_M>(slot);
                    }
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                }
            }
        }
        // Defer epilogue into the next chained RunGateOrUpArm's idle PIPE_V slots (g=0..14)!
        if (chainOut) {
            deferredEpi_ = DeferredHeadEpi{true,  doFusedSwiglu, l1DirectDown, splitM,    signalAlphaOnDefer, live,
                                           mPhys, rows0,         rows1,        alphaSlot, gateSaveOffHalfs,   halfIdx,
                                           first, aSlotBase};
            return;
        }
        DataCopyEnhancedParams l1Layout{};
        l1Layout.blockMode = BlockMode::BLOCK_MODE_VECTOR;
        if (!doFusedSwiglu) {
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
            if (!l1DirectDown) {
                VF_CALL<ScaleExitFP16N256>(sumPtr, alphaPtr, rawPtr1, live);
            } else {
                if (pendingGateSaveMte3_) {
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                    pendingGateSaveMte3_ = false;
                }
                VF_CALL<ScaleExitFP16N256>(sumPtr, alphaPtr, rawPtr0, live);
                const DataCopyParams saveCp{1u, static_cast<uint16_t>(elems / 16u), 0u, 0u};
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                DataCopy(WorkL1<half>()[gateSaveOffHalfs], rawHalf0, saveCp, l1Layout);
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            }
        } else {
            auto codeUb = RawUb<int8_t>();
            auto previous = OvlUb<half>();
            auto scaleUb = DownAlphaUb();
            auto* scalePtr = reinterpret_cast<__ubuf__ float*>(scaleUb.GetPhyAddr());
            auto* prevPtr = reinterpret_cast<__ubuf__ half*>(previous.GetPhyAddr());
            const uint32_t numHalves = splitM ? 2u : 1u;
            if (pendingUpMte3_) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
                pendingUpMte3_ = false;
            }
            if (l1DirectDown || halfIdx) {
                wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);
            }
#pragma unroll 1
            for (uint32_t h = 0u; h < numHalves; ++h) {
                const bool last = h + 1u == numHalves;
                const uint32_t off = h ? rows0 : 0u;
                const uint32_t count = h ? rows1 : rows0;
                if (halfIdx && h > 0u) {
                    wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
                }
                if (!h) {
                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                } else {
                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
                }
                auto* codes = rawPtr0 + off * kTileN;
                auto* gate = l1DirectDown ? codes : (rawPtr1 + off * kTileN);
                auto* prior = prevPtr;
                ExecUpSwigluHalf(halfIdx != 0u, sumPtr + off * 256u, gate, alphaPtr + off, prior, scalePtr + off, count,
                                 codes);
                if (halfIdx && !last) {
                    const uint32_t saved = l1DirectDown ? kSavedHiddenHalfs : aSlotBase / sizeof(half);
                    set_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
                    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
                    DataCopy(previous, WorkL1<half>()[saved + rows0 * 256u], rows1 * 256u);
                    set_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
                }
                if (last && halfIdx && l1DirectDown && live < mPhys) {
                    Duplicate(codeUb[live * kInner], int8_t(0), (mPhys - live) * kInner);
                    PipeBarrier<PIPE_V>();
                }
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                if (!halfIdx) {
                    if (l1DirectDown) {
                        const DataCopyParams cp{1u, static_cast<uint16_t>(count * kInner / 32u), 0u, 0u};
                        DataCopy(WorkL1<half>()[kSavedHiddenHalfs + off * 256u], rawHalf0[off * 256u], cp, l1Layout);
                    } else {
                        DataCopy(downA8[static_cast<uint64_t>(first + off) * kInner], codeUb[off * kInner],
                                 count * kInner);
                    }
                } else if (l1DirectDown) {
                    const uint32_t end = (last ? mPhys : (off + count)) / kMinWaveRows;
                    ScatterDownA1L1Range(codeUb, 0u, mPhys, off / kMinWaveRows, end);
                    ScatterDownA1L1Range(codeUb, 1u, mPhys, off / kMinWaveRows, end);
                } else {
                    DataCopy(downA8[static_cast<uint64_t>(first + off) * kInner], codeUb[off * kInner], count * kInner);
                    if (last) {
                        DataCopy(downAlpha[static_cast<uint64_t>(first)], scaleUb, (live + 7u) & ~7u);
                    }
                }
            }
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
        }
    }

    __aicore__ inline void ProjectGateUpSwiglu(GlobalTensor<int8_t>& preparedA, uint32_t liveTokens,
                                               GlobalTensor<int8_t>& gateCodes, GlobalTensor<float>& gateFactors,
                                               GM_ADDR gateWeightsAddr, GM_ADDR downWeightsAddr,
                                               GlobalTensor<uint16_t>& routeTokensGm,
                                               GlobalTensor<float>& sortedProbsGm, uint32_t bucketBase, uint32_t live,
                                               bool useL1Direct, uint32_t* l1DirectTokensOut,
                                               GlobalTensor<int8_t>& downA8, GlobalTensor<float>& downAlpha)
    {
        if (useL1Direct) {
            const uint32_t mPhys = (live <= 16u) ? 16u : (live <= 32u) ? 32u : 64u;
#pragma unroll 1
            for (uint32_t armPhase = 0u; armPhase < 2u; ++armPhase) {
                const WeightPhase curP = (armPhase == 0u) ? WeightPhase::GateAll : WeightPhase::UpAll;
                const WeightLookAhead nextW = (armPhase == 0u) ? WeightLookAhead{gateWeightsAddr, WeightPhase::UpAll} :
                                                                 WeightLookAhead{downWeightsAddr, WeightPhase::DownAll};
                if (armPhase == 0u) {
                    LoadWaveTokens(routeTokensGm, sortedProbsGm, bucketBase, live, 0u, live, l1DirectTokensOut);
                    BeginWeightPhaseHead(gateCodes, gateFactors, curP, nextW);
                    IssueFullGateAOnly(preparedA, l1DirectTokensOut, live, mPhys, kModeBGateA1OffBytes);
                    BeginWeightPhaseTail();
                    CacheAGatePipelined(preparedA, liveTokens, l1DirectTokensOut, live, mPhys, kModeBGateA1OffBytes, 0u,
                                        true);
                } else {
                    BeginWeightPhase(gateCodes, gateFactors, curP, nextW);
                }
#pragma unroll 1
                for (uint32_t subH = 0u; subH < 2u; ++subH) {
                    const uint32_t saveOff = (subH == 0u) ? kModeBGateSaveH0Halfs : kModeBGateSaveH1Halfs;
                    RunGateOrUpArm(live, mPhys, kModeBGateA1OffBytes, 0u, true, subH, armPhase == 1u, saveOff,
                                   subH == 1u, subH == 0u, subH == 1u, armPhase == 1u, true, subH, 0u, downA8,
                                   downAlpha, false, preparedA, l1DirectTokensOut, 0u, 0u, 0u);
                }
                AdvanceResident();
            }
        } else {
            constexpr uint32_t cohortMax = 64u;
            const uint32_t numCohorts = (live + cohortMax - 1u) / cohortMax;
            const uint32_t s0_h1 = (numCohorts - 1u) & 1u;
            uint32_t waveTokens[kWaveRows64];
            uint32_t cachedCohort[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};
            const uint32_t initC = numCohorts - 1u;
            const uint32_t initFirst = initC * cohortMax;
            const uint32_t initRows = live - initFirst;
            const uint32_t initMPhys = (initRows <= 16u) ? 16u : (initRows <= 32u) ? 32u : 64u;
            const bool preA = nextExpertAPrefetched;
            nextExpertAPrefetched = false;
            if (preA) {
                for (uint32_t i = 0u; i < initRows; ++i) {
                    waveTokens[i] = nextInitTokens[i];
                }
            } else {
                LoadWaveTokens(routeTokensGm, sortedProbsGm, bucketBase, live, initFirst, initRows, waveTokens);
            }
#pragma unroll 1
            for (uint32_t halfIdx = 0u; halfIdx < 2u; ++halfIdx) {
                const WeightPhase curPhase = (halfIdx == 0u) ? WeightPhase::GateUpHalf0 : WeightPhase::GateUpHalf1;
                const WeightLookAhead nextW = (halfIdx == 0u) ?
                                                  WeightLookAhead{gateWeightsAddr, WeightPhase::GateUpHalf1} :
                                                  WeightLookAhead{downWeightsAddr, WeightPhase::DownAll};
                const bool useQuarterInitA = (halfIdx == 0u) && !preA && (residentAhead == 0u);
                BeginWeightPhaseHead(gateCodes, gateFactors, curPhase, nextW);
                bool prevChainedOut = false;
                bool prefetched = false;
                bool initQuarterPending = false;
                if (halfIdx == 0u) {
                    if (preA) {
                        prefetched = true;
                    } else if (useQuarterInitA) {
                        IssueGateAQuarters(preparedA, waveTokens, initRows, initMPhys, 0u);
                        FillAlphaHalfFromStage(liveTokens, waveTokens, initRows, initMPhys, 0u);
                        cachedCohort[0u] = initC;
                        initQuarterPending = true;
                    } else {
                        IssueFullGateAOnly(preparedA, waveTokens, initRows, initMPhys, 0u);
                        prefetched = true;
                    }
                }
                BeginWeightPhaseTail();
#pragma unroll 1
                for (uint32_t step = 0u; step < numCohorts; ++step) {
                    const uint32_t c = (halfIdx == 0u) ? (numCohorts - 1u - step) : step;
                    const uint32_t first = c * cohortMax;
                    const uint32_t rows = (live - first < cohortMax) ? (live - first) : cohortMax;
                    const uint32_t mPhys = (rows <= 16u) ? 16u : (rows <= 32u) ? 32u : 64u;
                    const bool isLastStep = (step + 1u == numCohorts);
                    const uint32_t aSlot = (halfIdx == 0u) ? (step & 1u) : ((s0_h1 + step) & 1u);
                    const bool waitQ = initQuarterPending;
                    initQuarterPending = false;
                    if (!waitQ && cachedCohort[aSlot] != c) {
                        if (!prefetched && (halfIdx != 0u || step != 0u)) {
                            LoadWaveTokens(routeTokensGm, sortedProbsGm, bucketBase, live, first, rows, waveTokens);
                        }
                        // Degenerate >3040 token span uses OvlUb[0..16K) in FillAlphaHalfFromStage: flush deferred Up
                        // epi first!
                        if (deferredEpi_.active && deferredEpi_.isUp && rows > 0u &&
                            (waveTokens[rows - 1u] - waveTokens[0] >= 3040u)) {
                            FlushDeferredHeadEpi(downA8, downAlpha);
                        }
                        CacheAGatePipelined(preparedA, liveTokens, waveTokens, rows, mPhys, aSlot * kGateA1SlotBytes,
                                            aSlot, prefetched);
                        cachedCohort[aSlot] = c;
                    }
                    const bool prefetchH0 = (halfIdx == 0u) && !isLastStep;
                    const bool prefetchH1 = (halfIdx == 1u) && !isLastStep && (step >= 1u);
                    prefetched = prefetchH0 || prefetchH1;
                    uint32_t nextRows = 0u, nextMPhys = 0u;
                    if (prefetched) {
                        const uint32_t nextC = (halfIdx == 0u) ? (c - 1u) : (c + 1u);
                        const uint32_t nextFirst = nextC * cohortMax;
                        nextRows = (live - nextFirst < cohortMax) ? (live - nextFirst) : cohortMax;
                        nextMPhys = (nextRows <= 16u) ? 16u : (nextRows <= 32u) ? 32u : 64u;
                        LoadWaveTokens(routeTokensGm, sortedProbsGm, bucketBase, live, nextFirst, nextRows, waveTokens);
                    }
                    bool chainToNextStep = prefetched;
                    if (!isLastStep && halfIdx == 1u && step == 0u) {
                        chainToNextStep = (cachedCohort[aSlot ^ 1u] == 1u);
                    }
                    const bool needAlphaTrack = (step + 2u < numCohorts) || ((halfIdx == 1u) && (aSlot == 1u));
                    if (needAlphaTrack && alphaBusy[aSlot]) {
                        WaitFlag01<PIPE_V, PIPE_S>(aSlot);
                        alphaBusy[aSlot] = false;
                    }
#pragma unroll 1
                    for (uint32_t arm = 0u; arm < 2u; ++arm) {
                        const bool armChainIn = (arm == 0u) ? prevChainedOut : true;
                        const bool armChainOut = (arm == 0u) ? true : chainToNextStep;
                        if (halfIdx == 1u && step == 1u && arm == 1u) {
                            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
                            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
                        }
                        RunGateOrUpArm(rows, mPhys, aSlot * kGateA1SlotBytes, aSlot, false, arm, arm == 1u,
                                       kModeAGateSaveHalfs, isLastStep, armChainOut, armChainIn, false, false, halfIdx,
                                       first, downA8, downAlpha, (arm == 0u) && prefetched, preparedA, waveTokens,
                                       nextRows, nextMPhys, (aSlot ^ 1u) * kGateA1SlotBytes, (arm == 0u) && waitQ,
                                       (arm == 1u) && needAlphaTrack);
                    }
                    if (needAlphaTrack) {
                        if (!chainToNextStep) {
                            SetFlag01<PIPE_V, PIPE_S>(aSlot);
                        }
                        alphaBusy[aSlot] = true;
                    }
                    prevChainedOut = chainToNextStep;
                }
                AdvanceResident();
            }
            DrainVToS();
        }
    }

    struct MergeChunkDesc4 {
        uint8_t rCnt;
        uint8_t fhMask;
        uint8_t rdMode;  // 0=none, 1=contig output, 2=contig sharedDown, 3=gather
        uint8_t contigW; // 1=contig output write, 0=scatter
    };

    struct MergePlan {
        uint64_t offsets[kWaveRows64];
        uint32_t first[2];
        MergeChunkDesc4 chunks4[16];
        __aicore__ inline uint32_t FirstMask(uint32_t base) const
        {
            const uint32_t word = base >> 5;
            const uint32_t bit = base & 31u;
            uint32_t mask = first[word] >> bit;
            if (bit > 0u && word == 0u) {
                mask |= first[1] << (32u - bit);
            }
            return mask;
        }
        __aicore__ inline bool NeedsRead(uint32_t base, uint32_t count, bool hasShared) const
        {
            if (hasShared) {
                return count > 0u;
            }
            const uint32_t bits = (1u << count) - 1u;
            return (FirstMask(base) & bits) != bits;
        }
        __aicore__ inline bool Contiguous(uint32_t base, uint32_t count) const
        {
            return count > 1u &&
                   offsets[base + count - 1u] - offsets[base] == static_cast<uint64_t>(count - 1u) * kHidden;
        }
    };

    __aicore__ __attribute__((noinline)) void MakeMergePlanSlow(MergePlan& plan, const uint32_t* slots, uint32_t rows,
                                                                uint32_t liveTokens, uint32_t* touched, bool hasShared,
                                                                uint32_t planSlot)
    {
        plan.first[0] = plan.first[1] = 0u;
        uint32_t firstHitCount = 0u;
        for (uint32_t r = 0u; r < rows; ++r) {
            const uint32_t tok = slots[r];
            plan.offsets[r] = static_cast<uint64_t>(tok) * kHidden;
            const uint32_t w = tok >> 5;
            const uint32_t b = tok & 31u;
            const uint32_t old = touched[w];
            const uint32_t isFirst = ((old >> b) ^ 1u) & 1u;
            touched[w] = old | (1u << b);
            plan.first[r >> 5] |= (isFirst << (r & 31u));
            firstHitCount += isFirst;
        }
        firstHitSkips += (firstHitCount << 1);
        if (hasShared && firstHitCount > 0u) {
            auto* sgDst = reinterpret_cast<__ubuf__ half*>(SharedGateUb(planSlot).GetPhyAddr());
            const bool isContig = (rows == 1u) || (slots[rows - 1u] - slots[0] == rows - 1u);
            if (firstHitCount == rows && isContig && ((slots[0] & 15u) == 0u)) {
                set_flag(PIPE_S, PIPE_MTE1, EVENT_ID5);
                wait_flag(PIPE_S, PIPE_MTE1, EVENT_ID5);
                CopyL1ToUb(sgDst, reinterpret_cast<__cbuf__ half*>(StageL1()[kMaxTokens + slots[0]].GetPhyAddr()), 1u,
                           static_cast<uint16_t>((rows + 15u) >> 4), 0u, 0u);
                set_flag(PIPE_MTE1, PIPE_V, EVENT_ID5);
                wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID5);
            } else if (isContig) {
                const uint32_t alignedStart = slots[0] & ~15u;
                const uint32_t shift = slots[0] - alignedStart;
                const uint16_t blks = static_cast<uint16_t>((shift + rows + 15u) >> 4);
                auto* metaTmp = reinterpret_cast<__ubuf__ half*>(
                    MetaUb<uint8_t>()[kMetaSharedGateOff + 256u].GetPhyAddr());
                set_flag(PIPE_S, PIPE_MTE1, EVENT_ID5);
                wait_flag(PIPE_S, PIPE_MTE1, EVENT_ID5);
                CopyL1ToUb(metaTmp, reinterpret_cast<__cbuf__ half*>(StageL1()[kMaxTokens + alignedStart].GetPhyAddr()),
                           1u, blks, 0u, 0u);
                set_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
                for (uint32_t r = 0u; r < rows; ++r) {
                    const bool fh = ((plan.first[r >> 5] >> (r & 31u)) & 1u) != 0u;
                    sgDst[r] = fh ? metaTmp[shift + r] : static_cast<half>(0.0f);
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
            } else {
                const uint32_t alignedStart = slots[0] & ~15u;
                const uint32_t alignedEnd = (slots[rows - 1u] + 16u) & ~15u;
                const uint16_t blks = static_cast<uint16_t>((alignedEnd - alignedStart) >> 4);
                set_flag(PIPE_V, PIPE_MTE1, EVENT_ID5);
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID5);
                auto* stageUb = reinterpret_cast<__ubuf__ half*>(SumUb<half>().GetPhyAddr());
                CopyL1ToUb(stageUb, reinterpret_cast<__cbuf__ half*>(StageL1()[kMaxTokens + alignedStart].GetPhyAddr()),
                           1u, blks, 0u, 0u);
                set_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_MTE1, PIPE_S, EVENT_ID0);
                for (uint32_t r = 0u; r < rows; ++r) {
                    const bool fh = ((plan.first[r >> 5] >> (r & 31u)) & 1u) != 0u;
                    sgDst[r] = fh ? stageUb[slots[r] - alignedStart] : static_cast<half>(0.0f);
                }
                set_flag(PIPE_S, PIPE_FIX, EVENT_ID2);
                wait_flag(PIPE_S, PIPE_FIX, EVENT_ID2);
                set_flag(PIPE_S, PIPE_V, EVENT_ID5);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
            }
        }
        const uint32_t numC4 = (rows + 3u) >> 2;
        for (uint32_t c = 0u; c < numC4; ++c) {
            const uint32_t rb = c << 2;
            const uint32_t rc = (rows - rb < 4u) ? (rows - rb) : 4u;
            const uint32_t allB = (1u << rc) - 1u;
            const uint32_t fm = (plan.first[c >> 3] >> ((c & 7u) << 2)) & allB;
            const bool contig = (rc == 1u) || (slots[rb + rc - 1u] - slots[rb] == rc - 1u);
            uint8_t rdMode = 0u;
            if (hasShared || fm != allB) {
                if (fm == 0u && contig) {
                    rdMode = 1u;
                } else if (hasShared && fm == allB && contig) {
                    rdMode = 2u;
                } else {
                    rdMode = 3u;
                }
            }
            plan.chunks4[c] = MergeChunkDesc4{static_cast<uint8_t>(rc), static_cast<uint8_t>(fm), rdMode,
                                              static_cast<uint8_t>(contig ? 1u : 0u)};
        }
    }

    __aicore__ inline void MakeMergePlan(MergePlan& plan, const uint32_t* slots, uint32_t rows, uint32_t liveTokens,
                                         uint32_t* touched, bool hasShared, uint32_t planSlot)
    {
        if (hasShared && sgBusy[planSlot]) {
            WaitFlag23<PIPE_V, PIPE_S>(planSlot);
            sgBusy[planSlot] = false;
        }
        if (rows == 32u && ((slots[0] & 31u) == 0u) && (slots[31u] - slots[0] == 31u)) {
            const uint32_t tok0 = slots[0];
            const uint32_t wIdx = tok0 >> 5;
            const uint32_t firstMask = ~touched[wIdx];
            if (firstMask == 0u || firstMask == 0xFFFFFFFFu) {
                touched[wIdx] = 0xFFFFFFFFu;
                plan.first[0] = firstMask;
                plan.first[1] = 0u;
                const uint64_t baseOff = static_cast<uint64_t>(tok0) * kHidden;
                if (firstMask == 0xFFFFFFFFu) {
                    firstHitSkips += 64u;
                    if (hasShared) {
                        auto* sgDst = reinterpret_cast<__ubuf__ half*>(SharedGateUb(planSlot).GetPhyAddr());
                        set_flag(PIPE_S, PIPE_MTE1, EVENT_ID5);
                        wait_flag(PIPE_S, PIPE_MTE1, EVENT_ID5);
                        CopyL1ToUb(sgDst, reinterpret_cast<__cbuf__ half*>(StageL1()[kMaxTokens + tok0].GetPhyAddr()),
                                   1u, 2u, 0u, 0u);
                        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID5);
                        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID5);
                    }
                }
                const MergeChunkDesc4 d{4u, static_cast<uint8_t>(firstMask ? 0xFu : 0u),
                                        static_cast<uint8_t>(firstMask ? (hasShared ? 2u : 0u) : 1u), 1u};
#pragma unroll
                for (uint32_t c = 0u; c < 8u; ++c) {
                    const uint32_t rb = c << 2;
                    plan.offsets[rb + 0u] = baseOff + static_cast<uint64_t>(rb + 0u) * kHidden;
                    plan.offsets[rb + 1u] = baseOff + static_cast<uint64_t>(rb + 1u) * kHidden;
                    plan.offsets[rb + 2u] = baseOff + static_cast<uint64_t>(rb + 2u) * kHidden;
                    plan.offsets[rb + 3u] = baseOff + static_cast<uint64_t>(rb + 3u) * kHidden;
                    plan.chunks4[c] = d;
                }
                return;
            }
        }
        MakeMergePlanSlow(plan, slots, rows, liveTokens, touched, hasShared, planSlot);
    }

    template <bool HasShared>
    __aicore__ inline void IssueMergeMte2Fast(__ubuf__ half* dstAcc, __gm__ half* gmOut, __gm__ half* gmShDown,
                                              const MergePlan& plan, const MergeChunkDesc4& d, uint32_t colBase,
                                              uint32_t rBase)
    {
        if (d.rdMode == 1u) {
            CopyGmToUb(dstAcc, gmOut + plan.offsets[rBase] + colBase, d.rCnt, 64u, 64u, 0u);
        } else if (HasShared && d.rdMode == 2u) {
            CopyGmToUb(dstAcc, gmShDown + plan.offsets[rBase] + colBase, d.rCnt, 64u, 64u, 0u);
        } else {
            for (uint32_t k = 0u; k < d.rCnt; ++k) {
                const uint64_t off = plan.offsets[rBase + k] + colBase;
                if ((d.fhMask & (1u << k)) == 0u) {
                    CopyGmToUb(dstAcc + k * kDownHalfCols, gmOut + off, 1u, 64u, 0u, 0u);
                } else if constexpr (HasShared) {
                    CopyGmToUb(dstAcc + k * kDownHalfCols, gmShDown + off, 1u, 64u, 0u, 0u);
                }
            }
        }
    }

    __aicore__ inline void IssueMergeMte3Fast(__gm__ half* gmOut, __ubuf__ half* srcAcc, const MergePlan& plan,
                                              const MergeChunkDesc4& d, uint32_t colBase, uint32_t rBase)
    {
        if (d.contigW) {
            CopyUbToGm(gmOut + plan.offsets[rBase] + colBase, srcAcc, d.rCnt, 64u, 0u, 64u);
        } else {
            for (uint32_t k = 0u; k < d.rCnt; ++k) {
                CopyUbToGm(gmOut + plan.offsets[rBase + k] + colBase, srcAcc + k * kDownHalfCols, 1u, 64u, 0u, 0u);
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
        const uint32_t allBits = (1u << rCnt) - 1u;
        const uint32_t first = plan.FirstMask(rBase) & allBits;
        if (first == 0u && plan.Contiguous(rBase, rCnt)) {
            CopyGmToUb(dstAcc, gmOut + plan.offsets[rBase] + colBase, static_cast<uint16_t>(rCnt), 64u, 64u, 0u);
        } else if (hasShared && first == allBits && plan.Contiguous(rBase, rCnt)) {
            CopyGmToUb(dstAcc, gmShDown + plan.offsets[rBase] + colBase, static_cast<uint16_t>(rCnt), 64u, 64u, 0u);
        } else {
            for (uint32_t k = 0u; k < rCnt; ++k) {
                const uint64_t off = plan.offsets[rBase + k] + colBase;
                if (!(first & (1u << k))) {
                    CopyGmToUb(dstAcc + k * kDownHalfCols, gmOut + off, 1u, 64u, 0u, 0u);
                } else if (hasShared) {
                    CopyGmToUb(dstAcc + k * kDownHalfCols, gmShDown + off, 1u, 64u, 0u, 0u);
                }
            }
        }
        return true;
    }

    __aicore__ inline void IssueMergeMte3Tail(__gm__ half* gmOut, __ubuf__ half* srcAcc, const MergePlan& plan,
                                              uint32_t colBase, uint32_t rBase, uint32_t rCnt)
    {
        if (plan.Contiguous(rBase, rCnt)) {
            CopyUbToGm(gmOut + plan.offsets[rBase] + colBase, srcAcc, static_cast<uint16_t>(rCnt), 64u, 0u, 64u);
        } else {
            for (uint32_t k = 0u; k < rCnt; ++k) {
                CopyUbToGm(gmOut + plan.offsets[rBase + k] + colBase, srcAcc + k * kDownHalfCols, 1u, 64u, 0u, 0u);
            }
        }
    }

    __aicore__ inline __ubuf__ half* MergeAccPtr(uint32_t slot)
    {
        static_assert((kMaxTileElems + 4096u) * sizeof(half) <= kRawBytes);
        return (slot < 2u) ? reinterpret_cast<__ubuf__ half*>(OvlUb<half>()[(slot + 1u) * 4096u].GetPhyAddr()) :
                             reinterpret_cast<__ubuf__ half*>(RawUb<half>()[kMaxTileElems].GetPhyAddr());
    }

    __aicore__ inline void DrainDeferredDownMte3()
    {
        if (downMte3Deferred) {
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2);
            downMte3Deferred = false;
        }
    }

    // V9.2-A: Exact 56x256 (1 VF_CALL/CUBE, 3-bank ovlAcc, 2 KiB bursts) + 1-instr raw CCE + MergeChunkDesc4 + deferred
    // MTE3 drain!
    __aicore__ __attribute__((noinline)) void RunDownHalfWithMerge(
        uint32_t live, uint32_t mPhys, uint32_t dHalf, bool nativeNZ, bool lastCohort, uint32_t curBank,
        bool hasPrevMerge, const MergePlan& plan, uint32_t prevPlanSlot, uint32_t prevLive, uint32_t prevBank,
        uint32_t prevDHalf, GlobalTensor<half>& output, GlobalTensor<half>& sharedDown, bool hasShared,
        const MergePlan& current, uint32_t nextPhysical, bool deferEndDrain)
    {
        constexpr uint32_t kTotal = 16u;
        constexpr uint32_t kTileN = 256u;
        const uint32_t aTileBytes = mPhys * kGroupK;
        const uint16_t saveBlks = static_cast<uint16_t>(live << 4);

        auto sumHalf = SumUb<half>();
        auto rawHalf0 = RawUb<half>();
        auto* sumPtr = reinterpret_cast<__ubuf__ half*>(sumHalf.GetPhyAddr());
        auto* rawPtr0 = reinterpret_cast<__ubuf__ half*>(rawHalf0.GetPhyAddr());
        auto* ovlProjPtr = reinterpret_cast<__ubuf__ half*>(OvlUb<half>().GetPhyAddr());
        auto* cPtr0 = reinterpret_cast<__cc__ int32_t*>(CL0().GetPhyAddr());
        auto* cPtr1 = reinterpret_cast<__cc__ int32_t*>(CL0()[kMaxTileElems].GetPhyAddr());
        auto* fbufL1Base = reinterpret_cast<__cbuf__ uint64_t*>(FbufL1().GetPhyAddr());
        auto* partialBank1 = reinterpret_cast<__cbuf__ half*>(PartialL1().GetPhyAddr());
        auto* workL1Half = reinterpret_cast<__cbuf__ half*>(WorkL1<half>().GetPhyAddr());
        auto* alphaH0Ptr = reinterpret_cast<__ubuf__ half*>(AlphaHalfUb().GetPhyAddr());
        auto* sgBasePtr = reinterpret_cast<__ubuf__ half*>(SharedGateUb(prevPlanSlot).GetPhyAddr());
        auto* gmOut = const_cast<__gm__ half*>(output.GetPhyAddr());
        auto* gmShDown = hasShared ? const_cast<__gm__ half*>(sharedDown.GetPhyAddr()) : nullptr;

        const uint32_t curBankOff = kDownL1OffHalfs + curBank * kDownL1BankHalfs;
        const uint32_t prevBankOff = kDownL1OffHalfs + prevBank * kDownL1BankHalfs;
        const uint32_t colBase = prevDHalf * kDownHalfCols;
        const uint32_t banks = nativeNZ ? 3u : 2u;
        const uint32_t depth = banks - 1u;
        const uint32_t prevChunks = hasPrevMerge ? ((prevLive + 3u) >> 2) : 0u;
        const uint32_t curChunks = (live + 3u) >> 2;

        DrainDeferredDownMte3();

        if (!hasPrevMerge) {
            LoadMmadGroupDownN256(0u, 0u, dHalf * 2u, 0u, aTileBytes, nativeNZ);
        }

#pragma unroll 1
        for (uint32_t idx = 0u; idx < kTotal; ++idx) {
            const uint32_t slot = idx & 1u;
            const uint32_t panel = idx >> 2;
            const uint32_t g = idx & 3u;
            const uint32_t p256 = dHalf * 4u + panel;
            const uint32_t p512 = p256 >> 1;
            const uint32_t subH = p256 & 1u;
            const bool doMerge = (idx < prevChunks);
            const bool doPrefetchM2 = hasPrevMerge && (idx + depth < prevChunks);

            if (idx + 1u < kTotal && (!hasPrevMerge || idx != 0u)) {
                const uint32_t nPanel = (idx + 1u) >> 2;
                const uint32_t nG = (idx + 1u) & 3u;
                const uint32_t nP256 = dHalf * 4u + nPanel;
                LoadMmadGroupDownN256(idx + 1u, nG, nP256 >> 1, nP256 & 1u, aTileBytes, nativeNZ);
            }
            if (!hasPrevMerge || idx >= 2u) {
                MmadGroupN256(idx, kTotal, mPhys, false, false, true);
            }
            if (fbufReadyPending) {
                wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
                fbufReadyPending = false;
            }
            auto* fSrc = fbufL1Base + (g * 4u + p512) * 512u + subH * 256u;
            PipeBarrier<PIPE_FIX>();
            copy_cbuf_to_fbuf(fbuf_, fSrc, 1, 16, 0, 0);
            PipeBarrier<PIPE_FIX>();

            const bool canReuse = lastCohort && (subH == 1u || p512 > 0u);
            const uint32_t maxDoneSlot = (subH == 1u) ? (2u * (p512 * 4u + g) + 1u) :
                                                        ((p512 > 0u) ? (p512 * 8u - 1u) : 0u);
            PrefetchNext(canReuse, maxDoneSlot);

            if (doMerge) {
                if (idx > 0u) {
                    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
                }
                CopyL1ToUb(ovlProjPtr, workL1Half + prevBankOff + (idx << 2) * 256u, 4u, 64u, 960u, 0u);
                set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
            }
            if (g == 0u && panel > 0u) {
                const uint32_t prevPanel = panel - 1u;
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                if (prevPanel > 0u) {
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                }
                VF_CALL<ScaleExitFP16N256>(sumPtr, alphaH0Ptr, rawPtr0, live);
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                CopyUbToL1(workL1Half + curBankOff + prevPanel * kMaxTileElems, rawPtr0, 1u, saveBlks, 0u, 0u);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            }
            if (doPrefetchM2) {
                const uint32_t nIdx = idx + depth;
                const MergeChunkDesc4& nd = plan.chunks4[nIdx];
                if (nd.rdMode != 0u) {
                    const uint32_t nSlot = (banks == 3u) ? (nIdx % 3u) : (nIdx & 1u);
                    if (idx != 0u) {
                        WaitEvMerge3<PIPE_MTE3, PIPE_MTE2>(nSlot);
                    }
                    auto* nextAcc = MergeAccPtr(nSlot);
                    if (hasShared) {
                        IssueMergeMte2Fast<true>(nextAcc, gmOut, gmShDown, plan, nd, colBase, nIdx << 2);
                    } else {
                        IssueMergeMte2Fast<false>(nextAcc, gmOut, gmShDown, plan, nd, colBase, nIdx << 2);
                    }
                    SetEvMerge3<PIPE_MTE2, PIPE_V>(nSlot);
                }
            }
            if (doMerge) {
                const MergeChunkDesc4& d = plan.chunks4[idx];
                const uint32_t mergeSlot = (banks == 3u) ? (idx % 3u) : (idx & 1u);
                auto* curAcc = MergeAccPtr(mergeSlot);
                wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
                if (d.rdMode != 0u) {
                    WaitEvMerge3<PIPE_MTE2, PIPE_V>(mergeSlot);
                } else if (idx >= banks) {
                    WaitEvMerge3<PIPE_MTE3, PIPE_V>(mergeSlot);
                }
                const uint32_t rBase = idx << 2;
                if (hasShared) {
                    VF_CALL<MergeOrPack4PanelsN1024<true>>(curAcc, ovlProjPtr, sgBasePtr + rBase, d.rCnt, 1024u,
                                                           d.fhMask);
                } else {
                    VF_CALL<MergeOrPack4PanelsN1024<false>>(curAcc, ovlProjPtr, sgBasePtr, d.rCnt, 1024u, d.fhMask);
                }
                if (idx + 1u < prevChunks) {
                    set_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
                }
                SyncVToMte3Merge3(mergeSlot);
                IssueMergeMte3Fast(gmOut, curAcc, plan, d, colBase, rBase);
                if (idx + banks < prevChunks) {
                    if (plan.chunks4[idx + banks].rdMode != 0u) {
                        SetEvMerge3<PIPE_MTE3, PIPE_MTE2>(mergeSlot);
                    } else {
                        SetEvMerge3<PIPE_MTE3, PIPE_V>(mergeSlot);
                    }
                }
            }
            WaitEv45<PIPE_M, PIPE_FIX>(slot);
            auto* cSrc = (slot == 0u) ? cPtr0 : cPtr1;
            auto* partialBank0 = workL1Half + curBankOff + panel * kMaxTileElems;
            if (g < 3u) {
                FixAccumGroupToL1<kWaveRows64>(partialBank0, partialBank1, cSrc, g, mPhys);
                if (idx + 2u < kTotal) {
                    SetEv45<PIPE_FIX, PIPE_M>(slot);
                }
            } else {
                if (panel > 0u) {
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
                }
                FixAccumFinalToUb<kWaveRows64>(sumPtr, partialBank0, partialBank1, cSrc, g, live, mPhys);
                if (idx + 2u < kTotal) {
                    SetEv45<PIPE_FIX, PIPE_M>(slot);
                }
                set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
            }
        }
        if (dHalf == 0u || !lastCohort) {
            if (dHalf == 1u) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
            }
            const uint32_t nextPanel = (dHalf ^ 1u) * 2u;
            const uint32_t nextTileBytes = nextPhysical * kGroupK;
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            LoadMmadGroupDownN256(0u, 0u, nextPanel, 0u, nextTileBytes, nativeNZ);
            LoadMmadGroupDownN256(1u, 1u, nextPanel, 0u, nextTileBytes, nativeNZ);
            MmadGroupN256(0u, kTotal, nextPhysical, false, true, true);
            MmadGroupN256(1u, kTotal, nextPhysical, false, true, true);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID6);
            const uint32_t column = dHalf * kDownHalfCols;
            const uint32_t pNext = (curChunks < depth) ? curChunks : depth;
            for (uint32_t i = 0u; i < pNext; ++i) {
                const MergeChunkDesc4& di = current.chunks4[i];
                if (di.rdMode != 0u) {
                    auto* accI = MergeAccPtr(i);
                    if (hasShared) {
                        IssueMergeMte2Fast<true>(accI, gmOut, gmShDown, current, di, column, i << 2);
                    } else {
                        IssueMergeMte2Fast<false>(accI, gmOut, gmShDown, current, di, column, i << 2);
                    }
                    SetEvMerge3<PIPE_MTE2, PIPE_V>(i);
                }
            }
        }
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        VF_CALL<ScaleExitFP16N256>(sumPtr, alphaH0Ptr, rawPtr0, live);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        CopyUbToL1(workL1Half + curBankOff + 3u * kMaxTileElems, rawPtr0, 1u, saveBlks, 0u, 0u);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2);
        if (deferEndDrain) {
            downMte3Deferred = true;
        } else {
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2);
        }
    }

    // V9.2-A: Depth-3 96 KiB MainUb (2x16KiB proj + 4x16KiB acc, kBatch=8 rows x 1024 cols) Tail Merge!
    __aicore__ __attribute__((noinline)) void MergeDownHalfTail(GlobalTensor<half>& output,
                                                                GlobalTensor<half>& sharedDown, bool hasShared,
                                                                const MergePlan& plan, uint32_t planSlot, uint32_t rows,
                                                                uint32_t bank, uint32_t dHalf)
    {
        DrainDeferredDownMte3();
        constexpr uint32_t kBatch = 8u;
        constexpr uint32_t kPanelStride = kBatch * 256u;    // 2048 halfs (4 KiB)
        constexpr uint32_t kChunkHalfs = 4u * kPanelStride; // 8192 halfs (16 KiB)
        static_assert(6u * kChunkHalfs * sizeof(half) == kSumBytes + kRawBytes);
        const uint32_t bankOff = kDownL1OffHalfs + bank * kDownL1BankHalfs;
        const uint32_t colBase = dHalf * kDownHalfCols;
        const uint32_t numBatches = (rows + kBatch - 1u) / kBatch;
        if (numBatches == 0u) {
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

        const uint32_t prime = (numBatches < 3u) ? numBatches : 3u;
        for (uint32_t k = 0u; k < prime; ++k) {
            const uint32_t rBase = k * kBatch;
            const uint32_t rCnt = (rows - rBase < kBatch) ? (rows - rBase) : kBatch;
            auto* accK = mainBase + (2u + k) * kChunkHalfs;
            m2Pending[k] = IssueMergeMte2Tail(accK, gmOut, gmShDown, hasShared, plan, colBase, rBase, rCnt);
            if (m2Pending[k]) {
                SetEv03<PIPE_MTE2, PIPE_V>(k);
            }
        }
        {
            const uint32_t live0 = (rows < kBatch) ? rows : kBatch;
            const uint16_t blks0 = static_cast<uint16_t>(live0 << 4);
            CopyL1ToUb(mainBase, workL1Half + bankOff, 4u, blks0, static_cast<uint16_t>(1024u - blks0),
                       static_cast<uint16_t>(128u - blks0));
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
        }
#pragma unroll 1
        for (uint32_t b = 0u; b < numBatches; ++b) {
            const uint32_t first = b * kBatch;
            const uint32_t live = (rows - first < kBatch) ? (rows - first) : kBatch;
            const uint32_t pSlot = b & 1u;
            const uint32_t npSlot = pSlot ^ 1u;
            const uint32_t aSlot = b & 3u;
            if (b + 1u < numBatches) {
                const uint32_t nFirst = (b + 1u) * kBatch;
                const uint32_t nLive = (rows - nFirst < kBatch) ? (rows - nFirst) : kBatch;
                if (b >= 1u) {
                    WaitEv01<PIPE_V, PIPE_MTE1>(npSlot);
                }
                const uint16_t nBlks = static_cast<uint16_t>(nLive << 4);
                CopyL1ToUb(mainBase + npSlot * kChunkHalfs, workL1Half + bankOff + nFirst * 256u, 4u, nBlks,
                           static_cast<uint16_t>(1024u - nBlks), static_cast<uint16_t>(128u - nBlks));
                SetEv01<PIPE_MTE1, PIPE_V>(npSlot);
            }
            if (b + 3u < numBatches) {
                const uint32_t nIdx = b + 3u;
                const uint32_t nSlot = nIdx & 3u;
                const uint32_t nFirst = nIdx * kBatch;
                const uint32_t nLive = (rows - nFirst < kBatch) ? (rows - nFirst) : kBatch;
                if (m3ToM2[nSlot]) {
                    WaitEv03<PIPE_MTE3, PIPE_MTE2>(nSlot);
                    m3ToM2[nSlot] = false;
                }
                auto* nAcc = mainBase + (2u + nSlot) * kChunkHalfs;
                m2Pending[nSlot] = IssueMergeMte2Tail(nAcc, gmOut, gmShDown, hasShared, plan, colBase, nFirst, nLive);
                if (m2Pending[nSlot]) {
                    SetEv03<PIPE_MTE2, PIPE_V>(nSlot);
                }
            }
            auto* curProj = mainBase + pSlot * kChunkHalfs;
            auto* curAcc = mainBase + (2u + aSlot) * kChunkHalfs;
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
            if (b + 2u < numBatches) {
                SetEv01<PIPE_V, PIPE_MTE1>(pSlot);
            }
            SetEv03<PIPE_V, PIPE_MTE3>(aSlot);
            WaitEv03<PIPE_V, PIPE_MTE3>(aSlot);
            IssueMergeMte3Tail(gmOut, curAcc, plan, colBase, first, live);
            if (b + 4u < numBatches) {
                const uint32_t nnBase = (b + 4u) * kBatch;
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
    __aicore__ inline void IssueMergeMte2Full2048(__ubuf__ half* dstAcc, __gm__ half* gmOut, __gm__ half* gmShDown,
                                                  const MergePlan& plan, const MergeChunkDesc4& d, uint32_t rBase)
    {
        if (d.rdMode == 1u) {
            CopyGmToUb(dstAcc, gmOut + plan.offsets[rBase], 1u, static_cast<uint16_t>(d.rCnt << 7), 0u, 0u);
        } else if (HasShared && d.rdMode == 2u) {
            CopyGmToUb(dstAcc, gmShDown + plan.offsets[rBase], 1u, static_cast<uint16_t>(d.rCnt << 7), 0u, 0u);
        } else {
            for (uint32_t k = 0u; k < d.rCnt; ++k) {
                const uint64_t off = plan.offsets[rBase + k];
                if ((d.fhMask & (1u << k)) == 0u) {
                    CopyGmToUb(dstAcc + k * kHidden, gmOut + off, 1u, 128u, 0u, 0u);
                } else if constexpr (HasShared) {
                    CopyGmToUb(dstAcc + k * kHidden, gmShDown + off, 1u, 128u, 0u, 0u);
                }
            }
        }
    }

    __aicore__ inline void IssueMergeMte3Full2048(__gm__ half* gmOut, __ubuf__ half* srcAcc, const MergePlan& plan,
                                                  const MergeChunkDesc4& d, uint32_t rBase)
    {
        if (d.contigW != 0u) {
            CopyUbToGm(gmOut + plan.offsets[rBase], srcAcc, 1u, static_cast<uint16_t>(d.rCnt << 7), 0u, 0u);
        } else {
            for (uint32_t k = 0u; k < d.rCnt; ++k) {
                CopyUbToGm(gmOut + plan.offsets[rBase + k], srcAcc + k * kHidden, 1u, 128u, 0u, 0u);
            }
        }
    }

    __aicore__ __attribute__((noinline)) void RunDownFull2048WithMerge(
        uint32_t live, uint32_t mPhys, bool lastCohort, uint32_t curBank, bool hasPrevMerge, const MergePlan& plan,
        uint32_t prevPlanSlot, uint32_t prevLive, uint32_t prevBank, GlobalTensor<half>& output,
        GlobalTensor<half>& sharedDown, bool hasShared, const MergePlan& current, GlobalTensor<int8_t>& downA8,
        GlobalTensor<float>& downAlpha, uint32_t nextFirst, uint32_t nextRows, uint32_t nextMPhys)
    {
        constexpr uint32_t kTotal = 32u;
        constexpr uint32_t kTileN = 256u;
        constexpr uint32_t kPanelHalfs = 8192u;
        const uint32_t aTileBytes = mPhys * kGroupK;
        const uint16_t saveBlks = static_cast<uint16_t>(live << 4);

        auto mainHalf = MainUb<half>();
        auto sumHalf = mainHalf[0u];
        auto rawHalf0 = mainHalf[kPanelHalfs];
        auto* sumPtr = reinterpret_cast<__ubuf__ half*>(sumHalf.GetPhyAddr());
        auto* rawPtr0 = reinterpret_cast<__ubuf__ half*>(rawHalf0.GetPhyAddr());
        auto* ovlProjPtr = reinterpret_cast<__ubuf__ half*>(mainHalf[3u * kPanelHalfs].GetPhyAddr());
        auto* accBasePtr = reinterpret_cast<__ubuf__ half*>(mainHalf[4u * kPanelHalfs].GetPhyAddr());
        auto* cPtr0 = reinterpret_cast<__cc__ int32_t*>(CL0().GetPhyAddr());
        auto* cPtr1 = reinterpret_cast<__cc__ int32_t*>(CL0()[kMaxTileElems].GetPhyAddr());
        auto* fbufL1Base = reinterpret_cast<__cbuf__ uint64_t*>(FbufL1().GetPhyAddr());
        auto* partialBank0 = reinterpret_cast<__cbuf__ half*>(PartialL1().GetPhyAddr());
        auto* partialBank1 = partialBank0 + kPanelHalfs;
        auto* workL1Half = reinterpret_cast<__cbuf__ half*>(WorkL1<half>().GetPhyAddr());
        auto* alphaH0Ptr = reinterpret_cast<__ubuf__ half*>(AlphaHalfUb().GetPhyAddr());
        auto* sgBasePtr = reinterpret_cast<__ubuf__ half*>(SharedGateUb(prevPlanSlot).GetPhyAddr());
        auto* gmOut = const_cast<__gm__ half*>(output.GetPhyAddr());
        auto* gmShDown = hasShared ? const_cast<__gm__ half*>(sharedDown.GetPhyAddr()) : nullptr;

        const uint32_t curBankOff = kDownL1OffHalfs + curBank * kDownL1BankHalfs;
        const uint32_t prevBankOff = kDownL1OffHalfs + prevBank * kDownL1BankHalfs;
        const uint32_t prevChunks = hasPrevMerge ? ((prevLive + 3u) >> 2) : 0u;
        const uint32_t curChunks = (live + 3u) >> 2;
        bool mte3SlotUsed[2] = {false, false};

        if (!hasPrevMerge) {
            LoadMmadGroupDownN256(0u, 0u, 0u, 0u, aTileBytes, true);
        }

#pragma unroll 1
        for (uint32_t idx = 0u; idx < kTotal; ++idx) {
            const uint32_t slot = idx & 1u;
            const uint32_t panel = idx >> 2;
            const uint32_t g = idx & 3u;
            const uint32_t p512 = panel >> 1;
            const uint32_t subH = panel & 1u;

            if (idx + 1u < kTotal && (!hasPrevMerge || idx != 0u)) {
                const uint32_t nPanel = (idx + 1u) >> 2;
                const uint32_t nG = (idx + 1u) & 3u;
                LoadMmadGroupDownN256(idx + 1u, nG, nPanel >> 1, nPanel & 1u, aTileBytes, true);
            }
            if (idx == 3u && !lastCohort) {
                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
                IssueDownA(downA8, downAlpha, nextFirst, nextRows, nextMPhys);
            }
            if (!hasPrevMerge || idx >= 2u) {
                MmadGroupN256(idx, kTotal, mPhys, false, false, true);
            }
            if (fbufReadyPending) {
                wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID1);
                fbufReadyPending = false;
            }
            auto* fSrc = fbufL1Base + (g * 4u + p512) * 512u + subH * 256u;
            PipeBarrier<PIPE_FIX>();
            copy_cbuf_to_fbuf(fbuf_, fSrc, 1, 16, 0, 0);
            PipeBarrier<PIPE_FIX>();

            if (hasPrevMerge || lastCohort || idx >= 4u) {
                const bool canReuse = lastCohort && (subH == 1u || p512 > 0u);
                const uint32_t maxDoneSlot = (subH == 1u) ? (2u * (p512 * 4u + g) + 1u) :
                                                            ((p512 > 0u) ? (p512 * 8u - 1u) : 0u);
                PrefetchNext(canReuse, maxDoneSlot);
                if (canReuse && !Is32KPhase(nextPhase)) {
                    PrefetchNext(canReuse, maxDoneSlot);
                }
            }

            if (g == 0u && panel < prevChunks) {
                if (panel > 0u) {
                    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
                }
                const MergeChunkDesc4& dm = plan.chunks4[panel];
                const uint16_t blk = static_cast<uint16_t>(dm.rCnt << 4);
                CopyL1ToUb(ovlProjPtr, workL1Half + prevBankOff + (panel << 2) * 256u, 8u, blk,
                           static_cast<uint16_t>(512u - blk), static_cast<uint16_t>(64u - blk));
                set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
            }
            if (g == 0u && panel > 0u) {
                const uint32_t prevPanel = panel - 1u;
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
                if (prevPanel > 0u) {
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                }
                VF_CALL<ScaleExitFP16N256>(sumPtr, alphaH0Ptr, rawPtr0, live);
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
                set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                CopyUbToL1(workL1Half + curBankOff + prevPanel * kPanelHalfs, rawPtr0, 1u, saveBlks, 0u, 0u);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            }
            if (g == 1u && panel < prevChunks) {
                if (panel + 2u < prevChunks) {
                    const uint32_t nIdx = panel + 2u;
                    const MergeChunkDesc4& nd = plan.chunks4[nIdx];
                    if (nd.rdMode != 0u) {
                        const uint32_t nSlot = nIdx % 3u;
                        if (panel >= 1u) {
                            WaitEvMerge3<PIPE_MTE3, PIPE_MTE2>(nSlot);
                        }
                        auto* nextAcc = accBasePtr + nSlot * kPanelHalfs;
                        if (hasShared) {
                            IssueMergeMte2Full2048<true>(nextAcc, gmOut, gmShDown, plan, nd, nIdx << 2);
                        } else {
                            IssueMergeMte2Full2048<false>(nextAcc, gmOut, gmShDown, plan, nd, nIdx << 2);
                        }
                        SetEvMerge3<PIPE_MTE2, PIPE_V>(nSlot);
                    }
                }
                const MergeChunkDesc4& d = plan.chunks4[panel];
                const uint32_t mergeSlot = panel % 3u;
                auto* curAcc = accBasePtr + mergeSlot * kPanelHalfs;
                wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
                if (d.rdMode != 0u) {
                    WaitEvMerge3<PIPE_MTE2, PIPE_V>(mergeSlot);
                } else if (panel >= 3u) {
                    WaitEvMerge3<PIPE_MTE3, PIPE_V>(mergeSlot);
                }
                const uint32_t rBase = panel << 2;
                if (hasShared) {
                    VF_CALL<MergeOrPack8PanelsN2048<true>>(curAcc, ovlProjPtr, sgBasePtr + rBase, d.rCnt, 1024u,
                                                           d.fhMask);
                } else {
                    VF_CALL<MergeOrPack8PanelsN2048<false>>(curAcc, ovlProjPtr, sgBasePtr, d.rCnt, 1024u, d.fhMask);
                }
                if (panel + 1u < prevChunks) {
                    set_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
                }
                SyncVToMte3Merge3(mergeSlot);
                IssueMergeMte3Full2048(gmOut, curAcc, plan, d, rBase);
                if (panel + 3u < prevChunks) {
                    if (plan.chunks4[panel + 3u].rdMode != 0u) {
                        SetEvMerge3<PIPE_MTE3, PIPE_MTE2>(mergeSlot);
                    } else {
                        SetEvMerge3<PIPE_MTE3, PIPE_V>(mergeSlot);
                    }
                } else if (!lastCohort && mergeSlot < 2u) {
                    SetEvMerge3<PIPE_MTE3, PIPE_MTE2>(mergeSlot);
                    mte3SlotUsed[mergeSlot] = true;
                }
            }

            WaitEv45<PIPE_M, PIPE_FIX>(slot);
            auto* cSrc = (slot == 0u) ? cPtr0 : cPtr1;
            if (g < 3u) {
                FixAccumGroupToL1<kWaveRows32>(partialBank0, partialBank1, cSrc, g, mPhys);
                if (idx + 2u < kTotal) {
                    SetEv45<PIPE_FIX, PIPE_M>(slot);
                }
            } else {
                if (panel > 0u) {
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
                }
                FixAccumFinalToUb<kWaveRows32>(sumPtr, partialBank0, partialBank1, cSrc, g, live, mPhys);
                if (idx + 2u < kTotal) {
                    SetEv45<PIPE_FIX, PIPE_M>(slot);
                }
                set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
            }
        }
        if (!lastCohort) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
            const uint32_t nextTileBytes = nextMPhys * kGroupK;
            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID4);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
            LoadMmadGroupDownN256(0u, 0u, 0u, 0u, nextTileBytes, true);
            LoadMmadGroupDownN256(1u, 1u, 0u, 0u, nextTileBytes, true);
            MmadGroupN256(0u, kTotal, nextMPhys, false, true, true);
            MmadGroupN256(1u, kTotal, nextMPhys, false, true, true);
            const uint32_t pNext = (curChunks < 2u) ? curChunks : 2u;
            for (uint32_t i = 0u; i < pNext; ++i) {
                if (mte3SlotUsed[i]) {
                    WaitEvMerge3<PIPE_MTE3, PIPE_MTE2>(i);
                    mte3SlotUsed[i] = false;
                }
                const MergeChunkDesc4& di = current.chunks4[i];
                if (di.rdMode != 0u) {
                    auto* accI = accBasePtr + i * kPanelHalfs;
                    if (hasShared) {
                        IssueMergeMte2Full2048<true>(accI, gmOut, gmShDown, current, di, i << 2);
                    } else {
                        IssueMergeMte2Full2048<false>(accI, gmOut, gmShDown, current, di, i << 2);
                    }
                    SetEvMerge3<PIPE_MTE2, PIPE_V>(i);
                }
            }
            for (uint32_t i = pNext; i < 2u; ++i) {
                if (mte3SlotUsed[i]) {
                    WaitEvMerge3<PIPE_MTE3, PIPE_MTE2>(i);
                    mte3SlotUsed[i] = false;
                }
            }
        }
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        VF_CALL<ScaleExitFP16N256>(sumPtr, alphaH0Ptr, rawPtr0, live);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        CopyUbToL1(workL1Half + curBankOff + 7u * kPanelHalfs, rawPtr0, 1u, saveBlks, 0u, 0u);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2);
    }

    __aicore__ __attribute__((noinline)) void MergeDownFull2048Tail(
        GlobalTensor<half>& output, GlobalTensor<half>& sharedDown, bool hasShared, const MergePlan& plan,
        uint32_t planSlot, uint32_t rows, uint32_t bank, bool prefetchNextA, GlobalTensor<int8_t>& preparedA,
        const uint32_t* nextTokens, uint32_t nextRowsA, uint32_t nextMPhysA)
    {
        constexpr uint32_t kBatch = 4u;
        constexpr uint32_t kChunkHalfs = 8192u;
        const uint32_t bankOff = kDownL1OffHalfs + bank * kDownL1BankHalfs;
        const uint32_t numBatches = (rows + kBatch - 1u) / kBatch;
        if (numBatches == 0u) {
            return;
        }
        auto* mainBase = reinterpret_cast<__ubuf__ half*>(MainUb<half>().GetPhyAddr());
        auto* workL1Half = reinterpret_cast<__cbuf__ half*>(WorkL1<half>().GetPhyAddr());
        auto* sgBasePtr = reinterpret_cast<__ubuf__ half*>(SharedGateUb(planSlot).GetPhyAddr());
        auto* gmOut = const_cast<__gm__ half*>(output.GetPhyAddr());
        auto* gmShDown = hasShared ? const_cast<__gm__ half*>(sharedDown.GetPhyAddr()) : nullptr;

        bool m3ToV[4] = {false, false, false, false};
        bool m2Pending[4] = {false, false, false, false};

        int32_t lastRdBatch = -1;
        if (prefetchNextA) {
            for (uint32_t b = 0u; b < numBatches; ++b) {
                if (plan.chunks4[b].rdMode != 0u) {
                    lastRdBatch = static_cast<int32_t>(b);
                }
            }
        }

        {
            const MergeChunkDesc4& d0 = plan.chunks4[0];
            const uint16_t blks0 = static_cast<uint16_t>(d0.rCnt << 4);
            CopyL1ToUb(mainBase, workL1Half + bankOff, 8u, blks0, static_cast<uint16_t>(512u - blks0),
                       static_cast<uint16_t>(64u - blks0));
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
        }
        const uint32_t preM2 = (numBatches < 4u) ? numBatches : 4u;
        for (uint32_t p = 0u; p < preM2; ++p) {
            const MergeChunkDesc4& dp = plan.chunks4[p];
            if (dp.rdMode != 0u) {
                auto* accP = mainBase + (2u + p) * kChunkHalfs;
                if (hasShared) {
                    IssueMergeMte2Full2048<true>(accP, gmOut, gmShDown, plan, dp, p << 2);
                } else {
                    IssueMergeMte2Full2048<false>(accP, gmOut, gmShDown, plan, dp, p << 2);
                }
                SetEv03<PIPE_MTE2, PIPE_V>(p);
                m2Pending[p] = true;
            }
        }
        if (prefetchNextA && lastRdBatch < 4) {
            IssueFullGateAOnly(preparedA, nextTokens, nextRowsA, nextMPhysA, 0u);
            nextExpertAPrefetched = true;
        }

#pragma unroll 1
        for (uint32_t b = 0u; b < numBatches; ++b) {
            const uint32_t pSlot = b & 1u;
            const uint32_t aSlot = b & 3u;
            const MergeChunkDesc4& d = plan.chunks4[b];
            const uint32_t first = b << 2;
            if (b + 1u < numBatches) {
                const uint32_t npSlot = pSlot ^ 1u;
                const MergeChunkDesc4& dn = plan.chunks4[b + 1u];
                if (b >= 1u) {
                    WaitEv01<PIPE_V, PIPE_MTE1>(npSlot);
                }
                const uint16_t nBlks = static_cast<uint16_t>(dn.rCnt << 4);
                CopyL1ToUb(mainBase + npSlot * kChunkHalfs, workL1Half + bankOff + ((b + 1u) << 2) * 256u, 8u, nBlks,
                           static_cast<uint16_t>(512u - nBlks), static_cast<uint16_t>(64u - nBlks));
                SetEv01<PIPE_MTE1, PIPE_V>(npSlot);
            }
            auto* curProj = mainBase + pSlot * kChunkHalfs;
            auto* curAcc = mainBase + (2u + aSlot) * kChunkHalfs;
            WaitEv01<PIPE_MTE1, PIPE_V>(pSlot);
            if (m2Pending[aSlot]) {
                WaitEv03<PIPE_MTE2, PIPE_V>(aSlot);
                m2Pending[aSlot] = false;
            } else if (m3ToV[aSlot]) {
                WaitEv03<PIPE_MTE3, PIPE_V>(aSlot);
                m3ToV[aSlot] = false;
            }
            if (hasShared) {
                VF_CALL<MergeOrPack8PanelsN2048<true>>(curAcc, curProj, sgBasePtr + first, d.rCnt, 1024u, d.fhMask);
            } else {
                VF_CALL<MergeOrPack8PanelsN2048<false>>(curAcc, curProj, sgBasePtr, d.rCnt, 1024u, d.fhMask);
            }
            if (b + 2u < numBatches) {
                SetEv01<PIPE_V, PIPE_MTE1>(pSlot);
            }
            SetEv03<PIPE_V, PIPE_MTE3>(aSlot);
            WaitEv03<PIPE_V, PIPE_MTE3>(aSlot);
            IssueMergeMte3Full2048(gmOut, curAcc, plan, d, first);
            if (b + 4u < numBatches) {
                const uint32_t nIdx = b + 4u;
                const MergeChunkDesc4& dn = plan.chunks4[nIdx];
                if (dn.rdMode != 0u) {
                    SetEv03<PIPE_MTE3, PIPE_MTE2>(aSlot);
                    WaitEv03<PIPE_MTE3, PIPE_MTE2>(aSlot);
                    if (hasShared) {
                        IssueMergeMte2Full2048<true>(curAcc, gmOut, gmShDown, plan, dn, nIdx << 2);
                    } else {
                        IssueMergeMte2Full2048<false>(curAcc, gmOut, gmShDown, plan, dn, nIdx << 2);
                    }
                    SetEv03<PIPE_MTE2, PIPE_V>(aSlot);
                    m2Pending[aSlot] = true;
                } else {
                    SetEv03<PIPE_MTE3, PIPE_V>(aSlot);
                    m3ToV[aSlot] = true;
                }
                if (prefetchNextA && static_cast<int32_t>(nIdx) == lastRdBatch) {
                    IssueFullGateAOnly(preparedA, nextTokens, nextRowsA, nextMPhysA, 0u);
                    nextExpertAPrefetched = true;
                }
            }
        }
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    }

    __aicore__ inline void ProjectDown(GlobalTensor<int8_t>& downA8, GlobalTensor<float>& downAlpha,
                                       GlobalTensor<int8_t>& downCodes, GlobalTensor<float>& downFactors,
                                       GlobalTensor<uint16_t>& routeTokensGm, GlobalTensor<float>& sortedProbsGm,
                                       uint32_t bucketBase, uint32_t live, uint32_t liveTokens, bool l1DirectDown,
                                       const uint32_t* preloadedTokens, WeightLookAhead next,
                                       GlobalTensor<half>& output, GlobalTensor<half>& sharedDown, bool hasShared,
                                       uint32_t* touched, uint32_t nextBucket, uint32_t nextRows,
                                       GlobalTensor<int8_t>& preparedA)
    {
        if (l1DirectDown) {
            BeginWeightPhase(downCodes, downFactors, WeightPhase::DownAll, next);
            const uint32_t mPhys = (live <= 16u) ? 16u : (live <= 32u) ? 32u : 64u;
            MergePlan plan;
            MakeMergePlan(plan, preloadedTokens, live, liveTokens, touched, hasShared, 0u);
            VF_CALL<ScaleDownAlphaToHalf>(reinterpret_cast<__ubuf__ float*>(DownAlphaUb().GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ float*>(ProbUb().GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ half*>(AlphaHalfUb().GetPhyAddr()));
            PipeBarrier<PIPE_V>();
            if (nextRows != 0u) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                const uint32_t count = nextRows < kRoutePage ? nextRows : kRoutePage;
                DataCopy(MetaUb<uint16_t>()[kMetaTokenOff / sizeof(uint16_t)],
                         routeTokensGm[static_cast<uint64_t>(nextBucket)], (count + 15u) & ~15u);
                DataCopy(MetaUb<float>()[kMetaProbOff / sizeof(float)],
                         sortedProbsGm[static_cast<uint64_t>(nextBucket)], (count + 7u) & ~7u);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            }
            RunDownHalfWithMerge(live, mPhys, 0u, false, true, 0u, false, plan, 0u, 0u, 0u, 0u, output, sharedDown,
                                 hasShared, plan, mPhys, false);
            RunDownHalfWithMerge(live, mPhys, 1u, false, true, 1u, true, plan, 0u, live, 0u, 0u, output, sharedDown,
                                 hasShared, plan, mPhys, false);
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            alphaBusy[0] = true;
            if (nextRows != 0u) {
                const uint32_t count = nextRows < kRoutePage ? nextRows : kRoutePage;
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                routePageBase = nextBucket;
                routePageEnd = nextBucket + count;
            }
            MergeDownHalfTail(output, sharedDown, hasShared, plan, 0u, live, 1u, 1u);
            if (hasShared) {
                SetFlag23<PIPE_V, PIPE_S>(0u);
                sgBusy[0u] = true;
            }
            AdvanceResident();
            return;
        }

        // Probe first 32 tokens to choose optimal streaming engine:
        //  - Contiguous + hasShared -> 32x2048 full-row 0-stride 16 KiB bursts!
        //  - Scattered OR !hasShared -> 56x1024 (1.5-1.75x fewer cohorts, zero regression on scattered 8K!).
        constexpr uint32_t kFullCohort = 32u;
        uint32_t waveTokens[kWaveRows64];
        const uint32_t probeRows = (live < kFullCohort) ? live : kFullCohort;
        LoadWaveTokens(routeTokensGm, sortedProbsGm, bucketBase, live, 0u, probeRows, waveTokens);
        const bool firstContig = (probeRows > 1u) && (waveTokens[probeRows - 1u] - waveTokens[0] == probeRows - 1u);
        const bool useFull2048 = hasShared && firstContig;

        if (useFull2048) {
            const uint32_t firstMPhys = (probeRows <= 16u) ? 16u : 32u;
            BeginWeightPhaseHead(downCodes, downFactors, WeightPhase::DownAll, next);
            IssueDownA(downA8, downAlpha, 0u, probeRows, firstMPhys);
            bool downPrefetched = true;
            BeginWeightPhaseTail();

            MergePlan plans[2];
            bool hasPrev = false;
            uint32_t prevLive = 0u, prevBank = 0u, prevSlotBuf = 0u;
            uint32_t curBank = 0u;
#pragma unroll 1
            for (uint32_t first = 0u; first < live; first += kFullCohort) {
                const uint32_t rows = (live - first < kFullCohort) ? (live - first) : kFullCohort;
                const uint32_t mPhys = (rows <= 16u) ? 16u : 32u;
                const bool isLastCohort = (first + rows == live);
                const uint32_t curSlotBuf = hasPrev ? (prevSlotBuf ^ 1u) : 0u;
                if (first != 0u) {
                    LoadWaveTokens(routeTokensGm, sortedProbsGm, bucketBase, live, first, rows, waveTokens);
                }
                MakeMergePlan(plans[curSlotBuf], waveTokens, rows, liveTokens, touched, hasShared, curSlotBuf);
                CacheADownGrouped(downA8, downAlpha, first, rows, mPhys, downPrefetched);
                downPrefetched = false;

                if (isLastCohort && nextRows != 0u) {
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                    const uint32_t count = nextRows < kRoutePage ? nextRows : kRoutePage;
                    DataCopy(MetaUb<uint16_t>()[kMetaTokenOff / sizeof(uint16_t)],
                             routeTokensGm[static_cast<uint64_t>(nextBucket)], (count + 15u) & ~15u);
                    DataCopy(MetaUb<float>()[kMetaProbOff / sizeof(float)],
                             sortedProbsGm[static_cast<uint64_t>(nextBucket)], (count + 7u) & ~7u);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
                    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                }

                uint32_t nFirst = 0u, nRows = 0u, nMPhys = 32u;
                if (!isLastCohort) {
                    nFirst = first + kFullCohort;
                    nRows = (live - nFirst < kFullCohort) ? (live - nFirst) : kFullCohort;
                    nMPhys = (nRows <= 16u) ? 16u : 32u;
                    downPrefetched = true;
                }

                RunDownFull2048WithMerge(rows, mPhys, isLastCohort, curBank, hasPrev, plans[prevSlotBuf], prevSlotBuf,
                                         prevLive, prevBank, output, sharedDown, hasShared, plans[curSlotBuf], downA8,
                                         downAlpha, nFirst, nRows, nMPhys);
                if (hasPrev && hasShared) {
                    SetFlag23<PIPE_V, PIPE_S>(prevSlotBuf);
                    sgBusy[prevSlotBuf] = true;
                }
                hasPrev = true;
                prevLive = rows;
                prevBank = curBank;
                prevSlotBuf = curSlotBuf;
                curBank ^= 1u;
            }
            set_flag(PIPE_V, PIPE_S, EVENT_ID0);
            alphaBusy[0] = true;
            if (alphaUbBusy) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                alphaUbBusy = false;
            }
            if (nextRows != 0u) {
                const uint32_t count = nextRows < kRoutePage ? nextRows : kRoutePage;
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                routePageBase = nextBucket;
                routePageEnd = nextBucket + count;
            }
            if (hasPrev) {
                bool prefetchNextA = false;
                uint32_t nInitRows = 0u, nInitMPhys = 64u;
                if (prevBank == 1u && nextRows > kWaveRows64 && nextRows <= kRoutePage) {
                    const uint32_t nCohorts = (nextRows + kWaveRows64 - 1u) / kWaveRows64;
                    const uint32_t nInitFirst = (nCohorts - 1u) * kWaveRows64;
                    nInitRows = nextRows - nInitFirst;
                    nInitMPhys = (nInitRows <= 16u) ? 16u : (nInitRows <= 32u) ? 32u : 64u;
                    LoadWaveTokens(routeTokensGm, sortedProbsGm, nextBucket, nextRows, nInitFirst, nInitRows,
                                   nextInitTokens);
                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
                    prefetchNextA = true;
                }
                MergeDownFull2048Tail(output, sharedDown, hasShared, plans[prevSlotBuf], prevSlotBuf, prevLive,
                                      prevBank, prefetchNextA, preparedA, nextInitTokens, nInitRows, nInitMPhys);
                if (hasShared) {
                    SetFlag23<PIPE_V, PIPE_S>(prevSlotBuf);
                    sgBusy[prevSlotBuf] = true;
                }
            }
            AdvanceResident();
            return;
        }

        // 56x1024 Streaming Down path (optimal for scattered real-8K routing & !hasShared):
        constexpr uint32_t cohortMax = kDownStreamRows;
        const uint32_t firstRows = (live < cohortMax) ? live : cohortMax;
        const uint32_t firstMPhys = (firstRows <= 16u) ? 16u : (firstRows <= 32u) ? 32u : 64u;
        if (firstRows > probeRows) {
            LoadWaveTokens(routeTokensGm, sortedProbsGm, bucketBase, live, 0u, firstRows, waveTokens);
        }
        BeginWeightPhaseHead(downCodes, downFactors, WeightPhase::DownAll, next);
        IssueDownA(downA8, downAlpha, 0u, firstRows, firstMPhys);
        bool downPrefetched = true;
        BeginWeightPhaseTail();

        MergePlan plans[2];
        bool hasPrev = false;
        uint32_t prevLive = 0u, prevBank = 0u, prevDHalf = 0u;
        uint32_t prevSlotBuf = 0u;
#pragma unroll 1
        for (uint32_t first = 0u; first < live; first += cohortMax) {
            const uint32_t rows = (live - first < cohortMax) ? (live - first) : cohortMax;
            const uint32_t mPhys = (rows <= 16u) ? 16u : (rows <= 32u) ? 32u : 64u;
            const bool isLastCohort = (first + rows == live);
            const uint32_t curSlotBuf = prevSlotBuf ^ 1u;
            if (first != 0u) {
                LoadWaveTokens(routeTokensGm, sortedProbsGm, bucketBase, live, first, rows, waveTokens);
            }
            MakeMergePlan(plans[curSlotBuf], waveTokens, rows, liveTokens, touched, hasShared, curSlotBuf);
            CacheADownGrouped(downA8, downAlpha, first, rows, mPhys, downPrefetched);
            downPrefetched = false;

            if (isLastCohort && nextRows != 0u) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID5);
                const uint32_t count = nextRows < kRoutePage ? nextRows : kRoutePage;
                DataCopy(MetaUb<uint16_t>()[kMetaTokenOff / sizeof(uint16_t)],
                         routeTokensGm[static_cast<uint64_t>(nextBucket)], (count + 15u) & ~15u);
                DataCopy(MetaUb<float>()[kMetaProbOff / sizeof(float)],
                         sortedProbsGm[static_cast<uint64_t>(nextBucket)], (count + 7u) & ~7u);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            }
#pragma unroll 1
            for (uint32_t dHalf = 0u; dHalf < 2u; ++dHalf) {
                uint32_t nextPhysical = mPhys;
                if (dHalf == 1u && !isLastCohort) {
                    const uint32_t nFirst = first + cohortMax;
                    const uint32_t nRows = (live - nFirst < cohortMax) ? (live - nFirst) : cohortMax;
                    const uint32_t nMPhys = (nRows <= 16u) ? 16u : (nRows <= 32u) ? 32u : 64u;
                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
                    IssueDownA(downA8, downAlpha, nFirst, nRows, nMPhys);
                    nextPhysical = nMPhys;
                    downPrefetched = true;
                }
                const bool hHasPrev = (dHalf == 0u) ? hasPrev : true;
                const uint32_t hPrevSlot = (dHalf == 0u) ? prevSlotBuf : curSlotBuf;
                const MergePlan& prevPlan = plans[hPrevSlot];
                const uint32_t hPrevLive = (dHalf == 0u) ? prevLive : rows;
                const uint32_t hPrevBank = (dHalf == 0u) ? prevBank : 0u;
                const uint32_t hPrevDHalf = (dHalf == 0u) ? prevDHalf : 0u;
                RunDownHalfWithMerge(rows, mPhys, dHalf, true, isLastCohort, dHalf, hHasPrev, prevPlan, hPrevSlot,
                                     hPrevLive, hPrevBank, hPrevDHalf, output, sharedDown, hasShared, plans[curSlotBuf],
                                     nextPhysical, false);
                if ((dHalf == 0u) && hHasPrev && hasShared) {
                    SetFlag23<PIPE_V, PIPE_S>(hPrevSlot);
                    sgBusy[hPrevSlot] = true;
                }
            }
            hasPrev = true;
            prevLive = rows;
            prevBank = 1u;
            prevDHalf = 1u;
            prevSlotBuf = curSlotBuf;
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        alphaBusy[0] = true;
        if (alphaUbBusy) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
            alphaUbBusy = false;
        }
        if (nextRows != 0u) {
            const uint32_t count = nextRows < kRoutePage ? nextRows : kRoutePage;
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            routePageBase = nextBucket;
            routePageEnd = nextBucket + count;
        }
        if (hasPrev) {
            MergeDownHalfTail(output, sharedDown, hasShared, plans[prevSlotBuf], prevSlotBuf, prevLive, prevBank,
                              prevDHalf);
            if (hasShared) {
                SetFlag23<PIPE_V, PIPE_S>(prevSlotBuf);
                sgBusy[prevSlotBuf] = true;
            }
        }
        AdvanceResident();
    }

    __aicore__ inline void ZeroResultRows(GlobalTensor<half>& result, uint32_t startRow, uint32_t totalRows)
    {
        if (startRow >= totalRows) {
            return;
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        constexpr uint32_t kChunkRows = kRawBytes / (kHidden * sizeof(half)); // 16 rows = 64 KiB
        auto zeros = RawUb<half>();
        const uint32_t remaining0 = totalRows - startRow;
        const uint32_t fillRows = remaining0 < kChunkRows ? remaining0 : kChunkRows;
        Duplicate(zeros, static_cast<half>(0.0f), fillRows * kHidden);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
#pragma unroll 1
        for (uint32_t r = startRow; r < totalRows; r += kChunkRows) {
            const uint32_t n = (totalRows - r < kChunkRows) ? (totalRows - r) : kChunkRows;
            DataCopy(result[static_cast<uint64_t>(r) * kHidden], zeros, n * kHidden);
        }
        PipeBarrier<PIPE_MTE3>();
    }

    uint32_t residentBase = 0u;
    uint32_t residentAhead = 0u;
    GM_ADDR nextBank = nullptr;
    WeightPhase nextPhase = WeightPhase::GateUpHalf0;
    bool bL1ReadyPending = false;
    bool fbufReadyPending = false;
    bool alphaBusy[2] = {false, false};
    bool sgBusy[2] = {false, false};
    int32_t mte1SyncedSlot = -1;
    __fbuf__ uint64_t* fbuf_ = nullptr;
    uint32_t firstHitSkips = 0u;
    bool downMte3Deferred = false;
    bool alphaUbBusy = false;
    bool nextExpertAPrefetched = false;
    bool pendingUpMte3_ = false;
    bool pendingGateSaveMte3_ = false;
    bool pendingModeBHiddenMte3_ = false;
    DeferredHeadEpi deferredEpi_{};
    uint32_t nextInitTokens[kWaveRows64];
};

} // namespace

extern "C" __global__ __aicore__ void moe_routed_swiglu_down_w4a8_local_lm(
    GM_ADDR activation, GM_ADDR gate_up_w, GM_ADDR gate_up_scale, GM_ADDR down_w, GM_ADDR down_scale,
    GM_ADDR expert_ids, GM_ADDR probabilities, GM_ADDR last_live_row, GM_ADDR shared_down, GM_ADDR shared_gate,
    GM_ADDR result, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MoeRoutedSwigluDownW4a8LocalLMTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    if (GetBlockIdx() != 0) {
        return;
    }
    AscendC::InitSocState();
    GET_TILING_DATA(t, tiling);

    if ((t.m_tokens < 1u) || (t.m_tokens > kMaxTokens) || (t.num_experts < 1u) || (t.num_experts > kMaxExperts) ||
        (t.top_k < 1u) || (t.top_k > kMaxTopK) || (t.top_k > t.num_experts)) {
        return;
    }
    if ((activation == nullptr) || (gate_up_w == nullptr) || (gate_up_scale == nullptr) || (down_w == nullptr) ||
        (down_scale == nullptr) || (expert_ids == nullptr) || (probabilities == nullptr) || (result == nullptr) ||
        (workspace == nullptr)) {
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

    Wave8KEngine engine;
    engine.Init();

    uint32_t liveTokens = t.m_tokens;
    if ((t.has_last_live_row != 0u) && (last_live_row != nullptr)) {
        const int32_t last = engine.ReadLastLiveRow(last_live_row);
        if (last < 0) {
            liveTokens = 0u;
        } else {
            const uint32_t clipped = static_cast<uint32_t>(last) + 1u;
            liveTokens = (clipped < t.m_tokens) ? clipped : t.m_tokens;
        }
    }
    auto resultGm = Tensor<half>(result, static_cast<uint64_t>(t.m_tokens) * kHidden);
    if (liveTokens == 0u) {
        engine.ZeroResultRows(resultGm, 0u, t.m_tokens);
        engine.Deinit();
        return;
    }

    const bool probIsFp16 = (t.prob_is_fp16 != 0u);
    const bool hasShared = (t.has_shared != 0u) && (shared_down != nullptr) && (shared_gate != nullptr);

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
    if (hasShared) {
        auto sharedGateGm = Tensor<half>(shared_gate, static_cast<uint64_t>(t.m_tokens));
        engine.StageSharedGateToL1(sharedGateGm, liveTokens);
    }

    auto gateA8 = Tensor<int8_t>(scratch + wsLayout.gateA8, static_cast<uint64_t>(liveTokens) * kHidden);
    const uint64_t downRowStride = static_cast<uint64_t>(wsLayout.downGroupRowStride);
    auto downA8 = Tensor<int8_t>(scratch + wsLayout.downA8, 2ULL * downRowStride * 256ULL);
    auto downAlpha = Tensor<float>(scratch + wsLayout.downAlpha, 2ULL * downRowStride);

    uint32_t touched[kMaxTokens / 32u];
    const uint32_t maskWords = (liveTokens + 31u) >> 5;
#pragma unroll 1
    for (uint32_t i = 0u; i < maskWords; ++i) {
        touched[i] = 0u;
    }

    engine.PrepareRows(actGm, gateA8, liveTokens);

    uint32_t l1DirectTokens[kWaveRows64];
#pragma unroll 1
    for (uint32_t expert = 0u; expert < t.num_experts; ++expert) {
        const uint32_t live = plan.count[expert];
        if (live == 0u) {
            continue;
        }
        const uint32_t bucketBase = plan.bucketBase[expert];
        GM_ADDR expertGateW = gate_up_w + static_cast<uint64_t>(expert) * static_cast<uint64_t>(kGateBytes);
        GM_ADDR expertGateScale = gate_up_scale +
                                  static_cast<uint64_t>(expert) * static_cast<uint64_t>(kGateScaleBytes);
        GM_ADDR expertDownW = down_w + static_cast<uint64_t>(expert) * static_cast<uint64_t>(kDownBytes);
        GM_ADDR expertDownScale = down_scale + static_cast<uint64_t>(expert) * static_cast<uint64_t>(kDownScaleBytes);

        auto gateCodes = Tensor<int8_t>(expertGateW, kGateBytes);
        auto gateFactors = Tensor<float>(expertGateScale, kGateScales);
        auto downCodes = Tensor<int8_t>(expertDownW, kDownBytes);
        auto downFactors = Tensor<float>(expertDownScale, kDownScales);

        uint32_t nextBucket = 0u;
        uint32_t nextRows = 0u;
        GM_ADDR nextGate = nullptr;
        Wave8KEngine::WeightPhase nextFirstPhase = Wave8KEngine::WeightPhase::GateUpHalf0;
        for (uint32_t next = expert + 1u; next < t.num_experts; ++next) {
            const uint32_t nLive = plan.count[next];
            if (nLive != 0u) {
                nextBucket = plan.bucketBase[next];
                nextRows = nLive;
                nextGate = gate_up_w + static_cast<uint64_t>(next) * static_cast<uint64_t>(kGateBytes);
                nextFirstPhase = (nLive <= kWaveRows64) ? Wave8KEngine::WeightPhase::GateAll :
                                                          Wave8KEngine::WeightPhase::GateUpHalf0;
                break;
            }
        }
        const bool useL1Direct = (live <= kWaveRows64);
        engine.ProjectGateUpSwiglu(gateA8, liveTokens, gateCodes, gateFactors, expertGateW, expertDownW, routeTokensGm,
                                   sortedProbsGm, bucketBase, live, useL1Direct, l1DirectTokens, downA8, downAlpha);
        engine.ProjectDown(downA8, downAlpha, downCodes, downFactors, routeTokensGm, sortedProbsGm, bucketBase, live,
                           liveTokens, useL1Direct, l1DirectTokens, {nextGate, nextFirstPhase}, resultGm, sharedDownGm,
                           hasShared, touched, nextBucket, nextRows, gateA8);
    }

    engine.DrainVToS();
    if (liveTokens < t.m_tokens) {
        engine.ZeroResultRows(resultGm, liveTokens, t.m_tokens);
    }
    PipeBarrier<PIPE_MTE3>();
    PipeBarrier<PIPE_FIX>();
    engine.Deinit();
}
