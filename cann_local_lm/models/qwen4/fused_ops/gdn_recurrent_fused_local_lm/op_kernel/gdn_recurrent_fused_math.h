// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_hc_common.h"

namespace gdn_fused {
using namespace AscendC;
namespace V = AscendC::MicroAPI;

constexpr uint32_t kHeads = 32U;
constexpr uint32_t kCompactHeads = 16U;
constexpr uint16_t kWidth = 128U;
constexpr uint16_t kHalfWidth = 64U;
constexpr uint32_t kChannels = kHeads * kWidth;   // 4096
constexpr uint32_t kPackedWidth = 2U * kChannels; // 8192
constexpr uint16_t kChunkRows = 64U;
constexpr uint32_t kChunks = 2U;
constexpr uint32_t kChunkStateSize = kChunkRows * kWidth; // 8192 floats = 32 KiB
constexpr uint32_t kStateSize = kWidth * kWidth;          // 16384 floats = 64 KiB
constexpr uint32_t kRingSlots = 3U;                       // 3 x 32 KiB = 96 KiB
constexpr uint32_t kL1StateSlots = 2U;                    // 2 x 64 KiB = 128 KiB
constexpr uint32_t kSlots = 4U;
constexpr float kInvRootWidth = 0.08838834764831843f;
constexpr float kL2Eps = 1.0e-6f / static_cast<float>(kWidth);

constexpr V::CastTrait kWiden = {V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr V::CastTrait kNarrow = {V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr V::CastTrait kEven = {V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kOdd = {V::RegLayout::ONE, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait kRoundF2H = {V::RegLayout::ZERO, V::SatMode::NO_SAT, V::MaskMergeMode::ZEROING,
                                    RoundMode::CAST_RINT};

__aicore__ inline void NormalizeQkUnitGain(LocalTensor<half> tile, LocalTensor<float> rstd, uint16_t heads)
{
    auto* values = reinterpret_cast<__ubuf__ half*>(tile.GetPhyAddr());
    auto* stats = reinterpret_cast<__ubuf__ float*>(rstd.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto all = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        for (uint16_t i = 0U; i < heads; ++i) {
            auto* row = values + i * kWidth;
            V::RegTensor<float> a, b, sum;
            qwen4_hc::Load(a, row, all);
            qwen4_hc::Load(b, row + kHalfWidth, all);
            V::Mul(a, a, a, all);
            V::Mul(b, b, b, all);
            V::Add(a, a, b, all);
            V::ReduceSum(sum, a, all);
            V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(stats + i, sum, first);
        }
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
        uint32_t remaining = heads;
        for (uint16_t i = 0U; i < heads; i += kHalfWidth) {
            auto mask = V::UpdateMask<float>(remaining);
            V::RegTensor<float> mean, inverse, one, zero;
            V::MaskReg isInfinity;
            V::DataCopy(mean, stats + i);
            V::Muls(mean, mean, 1.0f / static_cast<float>(kWidth), mask);
            V::Adds(mean, mean, kL2Eps, mask);
            V::Duplicate(one, 1.0f, mask);
            qwen4_hc::RefineInverse(inverse, mean, one, mask);
            V::Duplicate(zero, 0.0f, mask);
            V::CompareScalar<float, CMPMODE::EQ>(isInfinity, mean, __builtin_inff(), mask);
            V::Select(inverse, zero, inverse, isInfinity);
            V::DataCopy(stats + i, inverse, mask);
        }
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
        for (uint16_t i = 0U; i < heads; ++i) {
            auto* row = values + i * kWidth;
            V::RegTensor<float> a, b, inverse;
            V::RegTensor<half> ra, rb;
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(inverse, stats + i);
            qwen4_hc::Load(a, row, all);
            qwen4_hc::Load(b, row + kHalfWidth, all);
            V::Mul(a, a, inverse, all);
            V::Mul(b, b, inverse, all);
            V::Cast<half, float, kRoundF2H>(ra, a, all);
            V::Cast<half, float, kRoundF2H>(rb, b, all);
            V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(row, ra, all);
            V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(row + kHalfWidth, rb, all);
        }
    }
}

__aicore__ inline void ComputeGateBetaDecayExp(LocalTensor<half> aUb, LocalTensor<half> bUb, LocalTensor<float> dt64Ub,
                                               LocalTensor<float> alpha64Ub, LocalTensor<float> betaOutUb,
                                               LocalTensor<float> alphaOutUb, uint32_t live)
{
    auto* av = reinterpret_cast<__ubuf__ half*>(aUb.GetPhyAddr());
    auto* bv = reinterpret_cast<__ubuf__ half*>(bUb.GetPhyAddr());
    auto* dt64 = reinterpret_cast<__ubuf__ float*>(dt64Ub.GetPhyAddr());
    auto* alpha64 = reinterpret_cast<__ubuf__ float*>(alpha64Ub.GetPhyAddr());
    auto* betaOut = reinterpret_cast<__ubuf__ float*>(betaOutUb.GetPhyAddr());
    auto* alphaOut = reinterpret_cast<__ubuf__ float*>(alphaOutUb.GetPhyAddr());
    const uint16_t totalElems = static_cast<uint16_t>(((live + 1U) / 2U) * kHalfWidth);
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        V::RegTensor<float> shift, scale, zero;
        V::DataCopy(shift, dt64);
        V::DataCopy(scale, alpha64);
        V::Duplicate(zero, 0.0f, mask);
        for (uint16_t off = 0U; off < totalElems; off += kHalfWidth) {
            V::RegTensor<float> x, y, positive, negativeAbs;
            qwen4_hc::Load(x, av + off, mask);
            V::Add(x, x, shift, mask);
            V::Max(positive, x, zero, mask);
            V::Abs(negativeAbs, x, mask);
            V::Muls(negativeAbs, negativeAbs, -1.0f, mask);
            V::Exp(negativeAbs, negativeAbs, mask);
            V::Adds(negativeAbs, negativeAbs, 1.0f, mask);
            V::Ln(negativeAbs, negativeAbs, mask);
            V::Add(positive, positive, negativeAbs, mask);
            V::Mul(y, positive, scale, mask);
            V::Exp(y, y, mask);
            V::DataCopy(alphaOut + off, y, mask);

            qwen4_hc::Load(x, bv + off, mask);
            qwen4_hc::FastSigmoid(y, x, mask);
            qwen4_hc::RoundHalf(y, mask);
            V::DataCopy(betaOut + off, y, mask);
        }
    }
}

__aicore__ inline void DotChunkK(LocalTensor<float> stateChunk, LocalTensor<float> keyChunk, LocalTensor<float> sumBuf,
                                 bool initZero)
{
    auto* mem = reinterpret_cast<__ubuf__ float*>(stateChunk.GetPhyAddr());
    auto* k = reinterpret_cast<__ubuf__ float*>(keyChunk.GetPhyAddr());
    auto* sOut = reinterpret_cast<__ubuf__ float*>(sumBuf.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        V::RegTensor<float> sL0, sH0, sL1, sH1;
        if (initZero) {
            V::Duplicate(sL0, 0.0f, mask);
            V::Duplicate(sH0, 0.0f, mask);
        } else {
            V::DataCopy(sL0, sOut);
            V::DataCopy(sH0, sOut + kHalfWidth);
        }
        V::Duplicate(sL1, 0.0f, mask);
        V::Duplicate(sH1, 0.0f, mask);
        for (uint16_t r = 0U; r < kChunkRows; r += 2U) {
            auto* p0 = mem + r * kWidth;
            auto* p1 = p0 + kWidth;
            V::RegTensor<float> lo0, hi0, lo1, hi1, c0, c1;
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(c0, k + r);
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(c1, k + r + 1U);
            V::DataCopy(lo0, p0);
            V::DataCopy(hi0, p0 + kHalfWidth);
            V::DataCopy(lo1, p1);
            V::DataCopy(hi1, p1 + kHalfWidth);
            V::MulAddDst(sL0, lo0, c0, mask);
            V::MulAddDst(sH0, hi0, c0, mask);
            V::MulAddDst(sL1, lo1, c1, mask);
            V::MulAddDst(sH1, hi1, c1, mask);
        }
        V::Add(sL0, sL0, sL1, mask);
        V::Add(sH0, sH0, sH1, mask);
        V::DataCopy(sOut, sL0, mask);
        V::DataCopy(sOut + kHalfWidth, sH0, mask);
    }
}

__aicore__ inline void ComputeDelta(LocalTensor<float> sumBuf, LocalTensor<half> value, LocalTensor<float> gain,
                                    LocalTensor<float> decay, LocalTensor<float> deltaBuf)
{
    auto* sIn = reinterpret_cast<__ubuf__ float*>(sumBuf.GetPhyAddr());
    auto* v = reinterpret_cast<__ubuf__ half*>(value.GetPhyAddr());
    auto* b = reinterpret_cast<__ubuf__ float*>(gain.GetPhyAddr());
    auto* d = reinterpret_cast<__ubuf__ float*>(decay.GetPhyAddr());
    auto* dOut = reinterpret_cast<__ubuf__ float*>(deltaBuf.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        V::RegTensor<float> alpha, beta, sumLow, sumHigh, dLow, dHigh;
        V::RegTensor<half> hLow, hHigh;
        V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(alpha, d);
        V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(beta, b);
        V::DataCopy(sumLow, sIn);
        V::DataCopy(sumHigh, sIn + kHalfWidth);
        V::Mul(sumLow, sumLow, alpha, mask);
        V::Mul(sumHigh, sumHigh, alpha, mask);
        V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(hLow, v);
        V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(hHigh, v + kHalfWidth);
        V::Cast<float, half, kWiden>(dLow, hLow, mask);
        V::Cast<float, half, kWiden>(dHigh, hHigh, mask);
        V::Sub(dLow, dLow, sumLow, mask);
        V::Sub(dHigh, dHigh, sumHigh, mask);
        V::Mul(dLow, dLow, beta, mask);
        V::Mul(dHigh, dHigh, beta, mask);
        V::DataCopy(dOut, dLow, mask);
        V::DataCopy(dOut + kHalfWidth, dHigh, mask);
    }
}

template <bool HasNextRow>
__aicore__ inline void UpdateChunkOutAndNextDot(LocalTensor<float> stateChunk, LocalTensor<float> queryChunk,
                                                LocalTensor<float> keyChunk, LocalTensor<float> keyNextChunk,
                                                LocalTensor<float> deltaBuf, LocalTensor<float> decay,
                                                LocalTensor<float> outBuf, LocalTensor<float> nextSumBuf,
                                                LocalTensor<half> yHalfOut, bool initZero, bool storeHalfY)
{
    auto* mem = reinterpret_cast<__ubuf__ float*>(stateChunk.GetPhyAddr());
    auto* q = reinterpret_cast<__ubuf__ float*>(queryChunk.GetPhyAddr());
    auto* k = reinterpret_cast<__ubuf__ float*>(keyChunk.GetPhyAddr());
    auto* kn = reinterpret_cast<__ubuf__ float*>(keyNextChunk.GetPhyAddr());
    auto* dIn = reinterpret_cast<__ubuf__ float*>(deltaBuf.GetPhyAddr());
    auto* d = reinterpret_cast<__ubuf__ float*>(decay.GetPhyAddr());
    auto* oBuf = reinterpret_cast<__ubuf__ float*>(outBuf.GetPhyAddr());
    auto* nsBuf = reinterpret_cast<__ubuf__ float*>(nextSumBuf.GetPhyAddr());
    auto* yOut = reinterpret_cast<__ubuf__ half*>(yHalfOut.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        V::RegTensor<float> alpha, deltaLow, deltaHigh;
        V::RegTensor<float> outLow0, outHigh0, outLow1, outHigh1;
        V::RegTensor<float> nSumLow0, nSumHigh0, nSumLow1, nSumHigh1;
        V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(alpha, d);
        V::DataCopy(deltaLow, dIn);
        V::DataCopy(deltaHigh, dIn + kHalfWidth);
        if (initZero) {
            V::Duplicate(outLow0, 0.0f, mask);
            V::Duplicate(outHigh0, 0.0f, mask);
            if constexpr (HasNextRow) {
                V::Duplicate(nSumLow0, 0.0f, mask);
                V::Duplicate(nSumHigh0, 0.0f, mask);
            }
        } else {
            V::DataCopy(outLow0, oBuf);
            V::DataCopy(outHigh0, oBuf + kHalfWidth);
            if constexpr (HasNextRow) {
                V::DataCopy(nSumLow0, nsBuf);
                V::DataCopy(nSumHigh0, nsBuf + kHalfWidth);
            }
        }
        V::Duplicate(outLow1, 0.0f, mask);
        V::Duplicate(outHigh1, 0.0f, mask);
        if constexpr (HasNextRow) {
            V::Duplicate(nSumLow1, 0.0f, mask);
            V::Duplicate(nSumHigh1, 0.0f, mask);
        }
        for (uint16_t r = 0U; r < kChunkRows; r += 2U) {
            auto* s0 = mem + r * kWidth;
            auto* s1 = s0 + kWidth;
            V::RegTensor<float> lo0, hi0, lo1, hi1, ck0, ck1, cq0, cq1;
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(ck0, k + r);
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(ck1, k + r + 1U);
            V::DataCopy(lo0, s0);
            V::DataCopy(hi0, s0 + kHalfWidth);
            V::DataCopy(lo1, s1);
            V::DataCopy(hi1, s1 + kHalfWidth);
            V::Mul(lo0, lo0, alpha, mask);
            V::Mul(hi0, hi0, alpha, mask);
            V::Mul(lo1, lo1, alpha, mask);
            V::Mul(hi1, hi1, alpha, mask);
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(cq0, q + r);
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(cq1, q + r + 1U);
            V::MulAddDst(lo0, deltaLow, ck0, mask);
            V::MulAddDst(hi0, deltaHigh, ck0, mask);
            V::MulAddDst(lo1, deltaLow, ck1, mask);
            V::MulAddDst(hi1, deltaHigh, ck1, mask);
            V::DataCopy(s0, lo0, mask);
            V::DataCopy(s0 + kHalfWidth, hi0, mask);
            V::DataCopy(s1, lo1, mask);
            V::DataCopy(s1 + kHalfWidth, hi1, mask);
            V::MulAddDst(outLow0, lo0, cq0, mask);
            V::MulAddDst(outHigh0, hi0, cq0, mask);
            V::MulAddDst(outLow1, lo1, cq1, mask);
            V::MulAddDst(outHigh1, hi1, cq1, mask);
            if constexpr (HasNextRow) {
                V::RegTensor<float> ckn0, ckn1;
                V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(ckn0, kn + r);
                V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(ckn1, kn + r + 1U);
                V::MulAddDst(nSumLow0, lo0, ckn0, mask);
                V::MulAddDst(nSumHigh0, hi0, ckn0, mask);
                V::MulAddDst(nSumLow1, lo1, ckn1, mask);
                V::MulAddDst(nSumHigh1, hi1, ckn1, mask);
            }
        }
        V::Add(outLow0, outLow0, outLow1, mask);
        V::Add(outHigh0, outHigh0, outHigh1, mask);
        if (storeHalfY) {
            V::RegTensor<half> hLow, hHigh;
            V::Cast<half, float, kNarrow>(hLow, outLow0, mask);
            V::Cast<half, float, kNarrow>(hHigh, outHigh0, mask);
            V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(yOut, hLow, mask);
            V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(yOut + kHalfWidth, hHigh, mask);
        } else {
            V::DataCopy(oBuf, outLow0, mask);
            V::DataCopy(oBuf + kHalfWidth, outHigh0, mask);
        }
        if constexpr (HasNextRow) {
            V::Add(nSumLow0, nSumLow0, nSumLow1, mask);
            V::Add(nSumHigh0, nSumHigh0, nSumHigh1, mask);
            V::DataCopy(nsBuf, nSumLow0, mask);
            V::DataCopy(nsBuf + kHalfWidth, nSumHigh0, mask);
        }
    }
}
} // namespace gdn_fused
