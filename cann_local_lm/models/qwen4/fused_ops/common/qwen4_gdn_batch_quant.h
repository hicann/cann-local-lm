// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_a8_quant.h"
#include "qwen4_gdn_output_math.h"

static_assert((sizeof(Qwen4GdnPostTiling) % 8U) == 0U, "Kirin X90 requires 8-byte aligned tiling struct");

namespace gdn_quant {
using namespace AscendC;
using namespace qwen4_hc;
using namespace qwen4_gdn;

constexpr uint32_t ROW_BATCH = 2;
constexpr uint32_t SCALE_BATCH = 64;
constexpr V::CastTrait kEven{V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kOdd{V::RegLayout::ONE, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kRoundSat{V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// 2x head-unrolled Phase 3 (RMSNorm + FastSigmoid + AbsMax): zero register spill, minimal PUSH_PB!
__simd_callee__ inline void ProcessRowNormGate(__ubuf__ half* xRow, __ubuf__ half* gRow, __ubuf__ half* invRow,
                                               __ubuf__ float* stepOut, V::RegTensor<half>& scalesH,
                                               V::RegTensor<half>& negClamp, V::RegTensor<half>& oneH,
                                               V::RegTensor<half>& invVecOut, V::MaskReg hm, V::MaskReg fm,
                                               V::MaskReg first)
{
    V::RegTensor<half> maxH0, maxH1;
    V::Duplicate(maxH0, static_cast<half>(0.0f), hm);
    V::Duplicate(maxH1, static_cast<half>(0.0f), hm);

    for (uint16_t h = 0U; h < static_cast<uint16_t>(kHeads); h += 2U) {
        V::RegTensor<half> f0, f1, v0, v1, z0, z1, d0, d1, p0, p1, a0, a1;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(f0, invRow + h);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(f1, invRow + h + 1U);

        const uint32_t off = static_cast<uint32_t>(h) * kHeadWidth;
        V::DataCopy(z0, gRow + off);
        V::DataCopy(z1, gRow + off + 128U);
        V::DataCopy(v0, xRow + off);
        V::DataCopy(v1, xRow + off + 128U);

        V::Max(z0, z0, negClamp, hm);
        V::Max(z1, z1, negClamp, hm);
        V::Muls(z0, z0, static_cast<half>(-1.0f), hm);
        V::Muls(z1, z1, static_cast<half>(-1.0f), hm);
        V::Exp(d0, z0, hm);
        V::Exp(d1, z1, hm);

        V::Mul(v0, v0, f0, hm);
        V::Mul(v1, v1, f1, hm);
        V::Mul(v0, v0, scalesH, hm);
        V::Mul(v1, v1, scalesH, hm);

        V::Add(d0, d0, oneH, hm);
        V::Add(d1, d1, oneH, hm);
        vrec(p0, d0, hm, __cce_simd::MODE_ZEROING);
        vrec(p1, d1, hm, __cce_simd::MODE_ZEROING);

        V::Mul(v0, v0, p0, hm);
        V::Mul(v1, v1, p1, hm);

        V::DataCopy(xRow + off, v0, hm);
        V::DataCopy(xRow + off + 128U, v1, hm);

        V::Abs(a0, v0, hm);
        V::Abs(a1, v1, hm);
        V::Max(maxH0, maxH0, a0, hm);
        V::Max(maxH1, maxH1, a1, hm);
    }

    V::Max(maxH0, maxH0, maxH1, hm);

    V::RegTensor<float> even, odd, rowScale, epsTiny, oneF, invQ;
    V::Cast<float, half, kEven>(even, maxH0, hm);
    V::Cast<float, half, kOdd>(odd, maxH0, hm);
    V::Max(even, even, odd, fm);
    V::ReduceMax(rowScale, even, fm);
    V::Muls(rowScale, rowScale, 1.0f / 127.0f, first);
    V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(stepOut, rowScale, first);
    V::Duplicate(epsTiny, 1e-30f, first);
    V::Max(rowScale, rowScale, epsTiny, first);
    V::Duplicate(oneF, 1.0f, first);
    V::Div(invQ, oneF, rowScale, first);

    V::RegTensor<half> invTmp;
    V::Cast<half, float, kRoundSat>(invTmp, invQ, first);
    V::Duplicate<half, V::HighLowPart::LOWEST>(invVecOut, invTmp, hm);
}

// 2x vector-unrolled direct FP16 -> INT8 quantize + pack store (zero register spill, minimal PUSH_PB).
__simd_callee__ inline void QuantizeRowDirect(__ubuf__ half* xRow, __ubuf__ int8_t* cRow, V::RegTensor<half>& invVec,
                                              V::MaskReg hm)
{
    for (uint16_t col = 0U; col < static_cast<uint16_t>(kChannels); col += 256U) {
        V::RegTensor<half> q0, q1;
        V::RegTensor<int8_t> c0, c1;
        V::DataCopy(q0, xRow + col);
        V::DataCopy(q1, xRow + col + 128U);
        V::Mul(q0, q0, invVec, hm);
        V::Mul(q1, q1, invVec, hm);
        V::Cast<int8_t, half, kRoundSat>(c0, q0, hm);
        V::Cast<int8_t, half, kRoundSat>(c1, q1, hm);
        V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(cRow + col, c0, hm);
        V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(cRow + col + 128U, c1, hm);
    }
}

template <uint32_t BatchRows>
// NOLINTNEXTLINE(cpp/function-metrics)
__simd_vf__ inline void ProcessGdnBatchVF(__ubuf__ half* x, __ubuf__ half* gate, __ubuf__ half* gain,
                                          __ubuf__ int8_t* codes, __ubuf__ float* steps, __ubuf__ float* scratch,
                                          float epsilon)
{
    static_assert(BatchRows == 1U || BatchRows == 2U);
    static_assert(kHeads == 32U && kHeadWidth == 128U && kChannels == 4096U);
    constexpr uint16_t kTotalHeads = static_cast<uint16_t>(BatchRows * kHeads);

    __ubuf__ float* meansBuf = scratch;
    __ubuf__ half* invHalfBuf = reinterpret_cast<__ubuf__ half*>(scratch + 64U);

    auto hm = V::CreateMask<half>();
    auto fm = V::CreateMask<float>();
    auto first = V::CreateMask<float, V::MaskPattern::VL1>();

    // Phase 1: 2x head-unrolled mean-square across all BatchRows * 32 heads (minimal PUSH_PB).
    for (uint16_t h = 0U; h < kTotalHeads; h += 2U) {
        const uint32_t off = static_cast<uint32_t>(h) * kHeadWidth;
        V::RegTensor<half> xh0, xh1;
        V::DataCopy(xh0, x + off);
        V::DataCopy(xh1, x + off + 128U);

        V::RegTensor<float> e0, o0, e1, o1, s0, s1;
        V::Cast<float, half, kEven>(e0, xh0, hm);
        V::Cast<float, half, kOdd>(o0, xh0, hm);
        V::Cast<float, half, kEven>(e1, xh1, hm);
        V::Cast<float, half, kOdd>(o1, xh1, hm);

        V::Mul(e0, e0, e0, fm);
        V::Mul(e1, e1, e1, fm);
        V::Mula(e0, o0, o0, fm);
        V::Mula(e1, o1, o1, fm);

        V::ReduceSum(s0, e0, fm);
        V::ReduceSum(s1, e1, fm);

        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h, s0, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h + 1U, s1, first);
    }

    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

    // Phase 2: Vectorized 1/sqrt(mean + eps) across all 64 (or 32) heads in one FP32 vector.
    {
        auto mHeads = (BatchRows == 2U) ? fm : V::CreateMask<float, V::MaskPattern::VL32>();
        V::RegTensor<float> m, root, ones, inv;
        V::RegTensor<half> invH;
        V::DataCopy(m, meansBuf);
        V::Muls(m, m, 1.0f / static_cast<float>(kHeadWidth), mHeads);
        V::Adds(m, m, epsilon, mHeads);
        V::Sqrt(root, m, mHeads);
        V::Duplicate(ones, 1.0f, mHeads);
        V::Div(inv, ones, root, mHeads);
        V::Cast<half, float, kRound>(invH, inv, mHeads);
        V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(invHalfBuf, invH, mHeads);
    }

    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

    V::RegTensor<half> scalesH, negClamp, oneH;
    V::DataCopy(scalesH, gain);
    V::Duplicate(negClamp, static_cast<half>(-10.5f), hm);
    V::Duplicate(oneH, static_cast<half>(1.0f), hm);

    V::RegTensor<half> invVec0;
    ProcessRowNormGate(x, gate, invHalfBuf, steps, scalesH, negClamp, oneH, invVec0, hm, fm, first);
    if constexpr (BatchRows == 2U) {
        V::RegTensor<half> invVec1;
        ProcessRowNormGate(x + kChannels, gate + kChannels, invHalfBuf + kHeads, steps + 1U, scalesH, negClamp, oneH,
                           invVec1, hm, fm, first);
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
        QuantizeRowDirect(x, codes, invVec0, hm);
        QuantizeRowDirect(x + kChannels, codes + kChannels, invVec1, hm);
    } else {
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
        QuantizeRowDirect(x, codes, invVec0, hm);
    }
}
} // namespace gdn_quant
