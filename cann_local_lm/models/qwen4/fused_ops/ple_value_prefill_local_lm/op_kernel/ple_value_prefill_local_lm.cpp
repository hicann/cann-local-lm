// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "ple_value_prefill_tiling.h"
#include "qwen4_ple_contract.h"

#include <cce_aicore_intrinsics.h>
// Preserve the original K2048 ResidentNk projection and its K accumulation order.
#define QWEN4_PLE_INTERLEAVE_GATE
#include "qwen4_fp16_resident_nk.inc"
#undef QWEN4_PLE_INTERLEAVE_GATE

namespace PleTileGate {
using namespace AscendC;
using namespace qwen4_ple;
namespace Reg = MicroAPI;

constexpr uint32_t kLanes = 64U;
constexpr uint32_t kLanesH = 128U;
constexpr uint32_t kBatchRows = 4U;
constexpr uint32_t kBatchStreams = kBatchRows * kStreams; // 16
constexpr uint32_t kPairStreams = 2U;
constexpr uint32_t kPairElems = kPairStreams * kStreamWidth; // 4096 halfs = 8 KiB
constexpr float kInvWidth = 1.0f / static_cast<float>(kStreamWidth);
constexpr float kGateScale = 0.02209708691207961f; // 1 / sqrt(2048)

constexpr Reg::CastTrait kEven{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                               RoundMode::UNKNOWN};
constexpr Reg::CastTrait kOdd{Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                              RoundMode::UNKNOWN};
constexpr Reg::CastTrait kWiden{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                RoundMode::CAST_NONE};
constexpr Reg::CastTrait kNarrow{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::CAST_RINT};

__simd_callee__ inline void RefineRsqrt(Reg::RegTensor<float>& inv, Reg::RegTensor<float>& mean,
                                        Reg::RegTensor<float>& ones, Reg::MaskReg mask)
{
    Reg::RegTensor<float> recip;
    Reg::RegTensor<float> root;
    Reg::RegTensor<float> prod;
    Reg::RegTensor<float> corr;
    Reg::RegTensor<float> residual;
    Reg::RegTensor<float> neg;
    Reg::Div(recip, ones, mean, mask);
    Reg::Sqrt(root, recip, mask);
    Reg::Muls(prod, mean, -0.5f, mask);
    Reg::Mul(prod, prod, root, mask);
    Reg::Duplicate(corr, 1.5f, mask);
    Reg::Mula(corr, prod, root, mask);
    Reg::Mul(inv, root, corr, mask);

    Reg::Duplicate(residual, 1.0f, mask);
    Reg::Muls(neg, mean, -1.0f, mask);
    Reg::Mula(residual, neg, recip, mask);
    Reg::Muls(neg, inv, -1.0f, mask);
    Reg::Mula(recip, neg, inv, mask);
    Reg::Mula(residual, mean, recip, mask);
    Reg::Mul(residual, residual, inv, mask);
    Reg::Duplicate(corr, 0.5f, mask);
    Reg::Mula(inv, residual, corr, mask);
}

// Prologue VF: widens FP16 key_gain and query_gain into [even64, odd64] per 128 channels + 1.0f, and zeroes workBuf.
__simd_vf__ inline void PrepareGainsAndWorkVF(__ubuf__ half* gkHalfPtr, __ubuf__ half* gqHalfPtr,
                                              __ubuf__ float* gkOutPtr, __ubuf__ float* gqOutPtr,
                                              __ubuf__ float* workPtr)
{
    auto fm = Reg::CreateMask<float>();
    auto hm = Reg::CreateMask<half>();
    Reg::RegTensor<float> zeroF;
    Reg::Duplicate(zeroF, 0.0f, fm);
    Reg::StoreAlign<float>(workPtr, zeroF, fm);
    for (uint16_t c = 0U; c < static_cast<uint16_t>(kChannels); c += kLanesH) {
        Reg::RegTensor<half> kh;
        Reg::RegTensor<half> qh;
        Reg::RegTensor<float> ke;
        Reg::RegTensor<float> ko;
        Reg::RegTensor<float> qe;
        Reg::RegTensor<float> qo;
        Reg::DataCopy(kh, gkHalfPtr + c);
        Reg::DataCopy(qh, gqHalfPtr + c);
        Reg::Cast<float, half, kEven>(ke, kh, hm);
        Reg::Cast<float, half, kOdd>(ko, kh, hm);
        Reg::Cast<float, half, kEven>(qe, qh, hm);
        Reg::Cast<float, half, kOdd>(qo, qh, hm);
        Reg::Adds(ke, ke, 1.0f, fm);
        Reg::Adds(ko, ko, 1.0f, fm);
        Reg::Adds(qe, qe, 1.0f, fm);
        Reg::Adds(qo, qo, 1.0f, fm);
        Reg::StoreAlign<float>(gkOutPtr + c, ke, fm);
        Reg::StoreAlign<float>(gkOutPtr + c + kLanes, ko, fm);
        Reg::StoreAlign<float>(gqOutPtr + c, qe, fm);
        Reg::StoreAlign<float>(gqOutPtr + c + kLanes, qo, fm);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Fused 2-stream K/Q RMSNorm + Dot + GateScale using 128-lane FP16 loads/muls + single 4-lane RefineRsqrt.
__simd_vf__ inline void PleDot2StreamsVF(__ubuf__ half* kPairPtr, __ubuf__ half* qPairPtr, __ubuf__ float* gkPairPtr,
                                         __ubuf__ float* gqPairPtr, __ubuf__ float* scoreOutPtr,
                                         __ubuf__ float* invTmpPtr, float eps)
{
    auto fm = Reg::CreateMask<float>();
    auto hm = Reg::CreateMask<half>();
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    auto mask4 = Reg::CreateMask<float, Reg::MaskPattern::VL4>();

    for (uint32_t sub = 0U; sub < kPairStreams; ++sub) {
        __ubuf__ half* kPtr = kPairPtr + sub * kStreamWidth;
        __ubuf__ half* qPtr = qPairPtr + sub * kStreamWidth;
        Reg::RegTensor<float> sqKe;
        Reg::RegTensor<float> sqKo;
        Reg::RegTensor<float> sqQe;
        Reg::RegTensor<float> sqQo;
        Reg::Duplicate(sqKe, 0.0f, fm);
        Reg::Duplicate(sqKo, 0.0f, fm);
        Reg::Duplicate(sqQe, 0.0f, fm);
        Reg::Duplicate(sqQo, 0.0f, fm);
        for (uint16_t col = 0U; col < static_cast<uint16_t>(kStreamWidth); col += kLanesH) {
            Reg::RegTensor<half> hk;
            Reg::RegTensor<half> hq;
            Reg::RegTensor<float> fke;
            Reg::RegTensor<float> fko;
            Reg::RegTensor<float> fqe;
            Reg::RegTensor<float> fqo;
            Reg::DataCopy(hk, kPtr + col);
            Reg::DataCopy(hq, qPtr + col);
            Reg::Cast<float, half, kEven>(fke, hk, hm);
            Reg::Cast<float, half, kOdd>(fko, hk, hm);
            Reg::Cast<float, half, kEven>(fqe, hq, hm);
            Reg::Cast<float, half, kOdd>(fqo, hq, hm);
            Reg::Mula(sqKe, fke, fke, fm);
            Reg::Mula(sqKo, fko, fko, fm);
            Reg::Mula(sqQe, fqe, fqe, fm);
            Reg::Mula(sqQo, fqo, fqo, fm);
        }
        Reg::Add(sqKe, sqKe, sqKo, fm);
        Reg::Add(sqQe, sqQe, sqQo, fm);
        Reg::RegTensor<float> rk;
        Reg::RegTensor<float> rq;
        Reg::ReduceSum(rk, sqKe, fm);
        Reg::ReduceSum(rq, sqQe, fm);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(invTmpPtr + sub * 2U, rk, first);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(invTmpPtr + sub * 2U + 1U, rq, first);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::RegTensor<float> means4;
    Reg::RegTensor<float> ones4;
    Reg::RegTensor<float> inv4;
    Reg::LoadAlign(means4, invTmpPtr);
    Reg::Muls(means4, means4, kInvWidth, mask4);
    Reg::Adds(means4, means4, eps, mask4);
    Reg::Duplicate(ones4, 1.0f, mask4);
    RefineRsqrt(inv4, means4, ones4, mask4);
    Reg::StoreAlign<float>(invTmpPtr, inv4, mask4);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    for (uint32_t sub = 0U; sub < kPairStreams; ++sub) {
        __ubuf__ half* kPtr = kPairPtr + sub * kStreamWidth;
        __ubuf__ half* qPtr = qPairPtr + sub * kStreamWidth;
        __ubuf__ float* gkPtr = gkPairPtr + sub * kStreamWidth;
        __ubuf__ float* gqPtr = gqPairPtr + sub * kStreamWidth;
        Reg::RegTensor<float> invK;
        Reg::RegTensor<float> invQ;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invK, invTmpPtr + sub * 2U);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invQ, invTmpPtr + sub * 2U + 1U);

        Reg::RegTensor<float> dotE;
        Reg::RegTensor<float> dotO;
        Reg::Duplicate(dotE, 0.0f, fm);
        Reg::Duplicate(dotO, 0.0f, fm);
        for (uint16_t col = 0U; col < static_cast<uint16_t>(kStreamWidth); col += kLanesH) {
            Reg::RegTensor<half> hk;
            Reg::RegTensor<half> hq;
            Reg::RegTensor<half> khe;
            Reg::RegTensor<half> kho;
            Reg::RegTensor<half> qhe;
            Reg::RegTensor<half> qho;
            Reg::RegTensor<half> phe;
            Reg::RegTensor<half> pho;
            Reg::RegTensor<float> fke;
            Reg::RegTensor<float> fko;
            Reg::RegTensor<float> fqe;
            Reg::RegTensor<float> fqo;
            Reg::RegTensor<float> wke;
            Reg::RegTensor<float> wko;
            Reg::RegTensor<float> wqe;
            Reg::RegTensor<float> wqo;
            Reg::RegTensor<float> pfe;
            Reg::RegTensor<float> pfo;
            Reg::DataCopy(hk, kPtr + col);
            Reg::DataCopy(hq, qPtr + col);
            Reg::Cast<float, half, kEven>(fke, hk, hm);
            Reg::Cast<float, half, kOdd>(fko, hk, hm);
            Reg::Cast<float, half, kEven>(fqe, hq, hm);
            Reg::Cast<float, half, kOdd>(fqo, hq, hm);
            Reg::LoadAlign(wke, gkPtr + col);
            Reg::LoadAlign(wko, gkPtr + col + kLanes);
            Reg::LoadAlign(wqe, gqPtr + col);
            Reg::LoadAlign(wqo, gqPtr + col + kLanes);
            Reg::Mul(fke, fke, invK, fm);
            Reg::Mul(fko, fko, invK, fm);
            Reg::Mul(fqe, fqe, invQ, fm);
            Reg::Mul(fqo, fqo, invQ, fm);
            Reg::Mul(fke, fke, wke, fm);
            Reg::Mul(fko, fko, wko, fm);
            Reg::Mul(fqe, fqe, wqe, fm);
            Reg::Mul(fqo, fqo, wqo, fm);
            Reg::Cast<half, float, kNarrow>(khe, fke, fm);
            Reg::Cast<half, float, kNarrow>(kho, fko, fm);
            Reg::Cast<half, float, kNarrow>(qhe, fqe, fm);
            Reg::Cast<half, float, kNarrow>(qho, fqo, fm);
            Reg::Mul(phe, khe, qhe, hm);
            Reg::Mul(pho, kho, qho, hm);
            Reg::Cast<float, half, kWiden>(pfe, phe, fm);
            Reg::Cast<float, half, kWiden>(pfo, pho, fm);
            Reg::Add(dotE, dotE, pfe, fm);
            Reg::Add(dotO, dotO, pfo, fm);
        }
        Reg::Add(dotE, dotE, dotO, fm);
        Reg::RegTensor<float> red;
        Reg::ReduceSum(red, dotE, fm);
        Reg::RegTensor<half> enc;
        Reg::Cast<half, float, kNarrow>(enc, red, first);
        Reg::Cast<float, half, kWiden>(red, enc, first);
        Reg::Muls(red, red, kGateScale, first);
        Reg::Cast<half, float, kNarrow>(enc, red, first);
        Reg::Cast<float, half, kWiden>(red, enc, first);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scoreOutPtr + sub, red, first);
    }
}

// Vectorized 16-stream sigmoid + single-pass 4-stream fused 128-lane V-norm + 16-lane RefineRsqrt -> [prob, inv].
__simd_vf__ inline void PleGateNormBatchVF(__ubuf__ half* vBatchPtr, __ubuf__ float* scoreBufPtr,
                                           __ubuf__ half* probHPtr, __ubuf__ float* stOutPtr,
                                           __ubuf__ float* scSumBufPtr, uint32_t batchRows, float eps)
{
    auto fm = Reg::CreateMask<float>();
    auto hm = Reg::CreateMask<half>();
    auto first = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    auto mask16 = Reg::CreateMask<float, Reg::MaskPattern::VL16>();
    auto mask32 = Reg::CreateMask<float, Reg::MaskPattern::VL32>();

    Reg::RegTensor<float> scoreV;
    Reg::RegTensor<float> mag;
    Reg::RegTensor<float> lower;
    Reg::RegTensor<float> negMag;
    Reg::RegTensor<float> zeroF;
    Reg::RegTensor<float> signedRoot;
    Reg::RegTensor<float> denom;
    Reg::RegTensor<float> ones16;
    Reg::RegTensor<float> probV;
    Reg::RegTensor<half> encH;
    Reg::MaskReg negMask;
    Reg::MaskReg zeroMask;
    Reg::LoadAlign(scoreV, scoreBufPtr);
    Reg::Abs(mag, scoreV, mask16);
    Reg::Duplicate(lower, 1.0e-6f, mask16);
    Reg::Max(mag, mag, lower, mask16);
    Reg::Cast<half, float, kNarrow>(encH, mag, mask16);
    Reg::Cast<float, half, kWiden>(mag, encH, mask16);
    Reg::Sqrt(mag, mag, mask16);
    Reg::Cast<half, float, kNarrow>(encH, mag, mask16);
    Reg::Cast<float, half, kWiden>(mag, encH, mask16);
    Reg::Muls(negMag, mag, -1.0f, mask16);
    Reg::Compares<float, CMPMODE::LT>(negMask, scoreV, 0.0f, mask16);
    Reg::Compares<float, CMPMODE::EQ>(zeroMask, scoreV, 0.0f, mask16);
    Reg::Select(signedRoot, negMag, mag, negMask);
    Reg::Duplicate(zeroF, 0.0f, mask16);
    Reg::Select(signedRoot, zeroF, signedRoot, zeroMask);
    Reg::Muls(denom, signedRoot, -1.0f, mask16);
    Reg::Exp(denom, denom, mask16);
    Reg::Adds(denom, denom, 1.0f, mask16);
    Reg::Duplicate(ones16, 1.0f, mask16);
    Reg::Div(probV, ones16, denom, mask16);
    Reg::Cast<half, float, kNarrow>(encH, probV, mask16);
    Reg::Cast<float, half, kWiden>(probV, encH, mask16);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(probHPtr, encH, mask16);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    for (uint32_t dr = 0U; dr < batchRows; ++dr) {
        __ubuf__ half* vPtr = vBatchPtr + dr * kStreamWidth;
        const uint32_t baseIdx = dr * kStreams;
        Reg::RegTensor<half> sc0;
        Reg::RegTensor<half> sc1;
        Reg::RegTensor<half> sc2;
        Reg::RegTensor<half> sc3;
        Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(sc0, probHPtr + baseIdx + 0U);
        Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(sc1, probHPtr + baseIdx + 1U);
        Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(sc2, probHPtr + baseIdx + 2U);
        Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(sc3, probHPtr + baseIdx + 3U);

        Reg::RegTensor<float> sq0;
        Reg::RegTensor<float> sq1;
        Reg::RegTensor<float> sq2;
        Reg::RegTensor<float> sq3;
        Reg::Duplicate(sq0, 0.0f, fm);
        Reg::Duplicate(sq1, 0.0f, fm);
        Reg::Duplicate(sq2, 0.0f, fm);
        Reg::Duplicate(sq3, 0.0f, fm);
        for (uint16_t col = 0U; col < static_cast<uint16_t>(kStreamWidth); col += kLanesH) {
            Reg::RegTensor<half> vh;
            Reg::RegTensor<half> p0;
            Reg::RegTensor<half> p1;
            Reg::RegTensor<half> p2;
            Reg::RegTensor<half> p3;
            Reg::RegTensor<float> e0;
            Reg::RegTensor<float> o0;
            Reg::RegTensor<float> e1;
            Reg::RegTensor<float> o1;
            Reg::DataCopy(vh, vPtr + col);
            Reg::Mul(p0, vh, sc0, hm);
            Reg::Mul(p1, vh, sc1, hm);
            Reg::Mul(p2, vh, sc2, hm);
            Reg::Mul(p3, vh, sc3, hm);

            Reg::Cast<float, half, kEven>(e0, p0, hm);
            Reg::Cast<float, half, kOdd>(o0, p0, hm);
            Reg::Cast<float, half, kEven>(e1, p1, hm);
            Reg::Cast<float, half, kOdd>(o1, p1, hm);
            Reg::Mula(sq0, e0, e0, fm);
            Reg::Mula(sq0, o0, o0, fm);
            Reg::Mula(sq1, e1, e1, fm);
            Reg::Mula(sq1, o1, o1, fm);

            Reg::Cast<float, half, kEven>(e0, p2, hm);
            Reg::Cast<float, half, kOdd>(o0, p2, hm);
            Reg::Cast<float, half, kEven>(e1, p3, hm);
            Reg::Cast<float, half, kOdd>(o1, p3, hm);
            Reg::Mula(sq2, e0, e0, fm);
            Reg::Mula(sq2, o0, o0, fm);
            Reg::Mula(sq3, e1, e1, fm);
            Reg::Mula(sq3, o1, o1, fm);
        }
        Reg::RegTensor<float> r0;
        Reg::RegTensor<float> r1;
        Reg::RegTensor<float> r2;
        Reg::RegTensor<float> r3;
        Reg::ReduceSum(r0, sq0, fm);
        Reg::ReduceSum(r1, sq1, fm);
        Reg::ReduceSum(r2, sq2, fm);
        Reg::ReduceSum(r3, sq3, fm);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scSumBufPtr + baseIdx + 0U, r0, first);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scSumBufPtr + baseIdx + 1U, r1, first);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scSumBufPtr + baseIdx + 2U, r2, first);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scSumBufPtr + baseIdx + 3U, r3, first);
    }
    if (batchRows < kBatchRows) {
        Reg::RegTensor<float> zero1;
        Reg::Duplicate(zero1, 0.0f, first);
        for (uint32_t idx = batchRows * kStreams; idx < kBatchStreams; ++idx) {
            Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(scSumBufPtr + idx, zero1, first);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::RegTensor<float> sumV;
    Reg::RegTensor<float> invV;
    Reg::LoadAlign(sumV, scSumBufPtr);
    Reg::Muls(sumV, sumV, kInvWidth, mask16);
    Reg::Adds(sumV, sumV, eps, mask16);
    RefineRsqrt(invV, sumV, ones16, mask16);

    Reg::RegTensor<float> outEven;
    Reg::RegTensor<float> outOdd;
    Reg::Interleave(outEven, outOdd, probV, invV);
    Reg::StoreAlign<float>(stOutPtr, outEven, mask32);
    static_cast<void>(outOdd);
}
} // namespace PleTileGate

namespace PleTileConv {
using namespace AscendC;
using namespace qwen4_ple;
namespace Reg = MicroAPI;

constexpr uint32_t kLanes = 64U;
constexpr uint32_t kLanesH = 128U;
constexpr uint32_t kRowChunk = 2U;
constexpr uint32_t kSlotElems = kRowChunk * kStreamWidth;                                      // 4096 halfs = 8 KiB
constexpr uint16_t kStreamBlocks = static_cast<uint16_t>((kStreamWidth * sizeof(half)) / 32U); // 128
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
} // namespace PleTileConv

extern "C" __global__ __aicore__ void ple_value_prefill_local_lm(
    GM_ADDR keyAddr, GM_ADDR embeddingAddr, GM_ADDR residualAddr, GM_ADDR keyGainAddr, GM_ADDR queryGainAddr,
    GM_ADDR convGainAddr, GM_ADDR tapsAddr, GM_ADDR historyAddr, GM_ADDR extentAddr, GM_ADDR lastLiveRowAddr,
    GM_ADDR weightAddr, GM_ADDR outputAddr, GM_ADDR checkpointsAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    using namespace qwen4_ple;
    REGISTER_TILING_DEFAULT(PleValuePrefillTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    GM_ADDR valueAddr = GetUserWorkspace(workspace);

    if ((keyAddr == nullptr) || (keyGainAddr == nullptr) || (queryGainAddr == nullptr) || (GetBlockIdx() != 0U) ||
        (plan.rows == 0U) || (plan.rows > kMaxRows) || (embeddingAddr == nullptr) || (weightAddr == nullptr) ||
        (valueAddr == nullptr) || (residualAddr == nullptr) || (lastLiveRowAddr == nullptr) ||
        (convGainAddr == nullptr) || (tapsAddr == nullptr) || (historyAddr == nullptr) || (extentAddr == nullptr) ||
        (outputAddr == nullptr) || (checkpointsAddr == nullptr)) {
        return;
    }

    int32_t count = 0;
    int32_t last = -1;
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
        {
            GlobalTensor<int32_t> liveRowGm;
            liveRowGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRowAddr), 1U);
            DataCopyPad(liveUb, liveRowGm, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                        padParams);
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        count = (extLen == 2U) ? extUb.GetValue(1) : extUb.GetValue(0);
        {
            last = liveUb.GetValue(0);
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
    uint32_t live = ((count >= 0) && (static_cast<uint32_t>(count) <= plan.rows)) ? static_cast<uint32_t>(count) : 0U;
    {
        const uint32_t fromLast = ((last >= 0) && (static_cast<uint32_t>(last) < plan.rows)) ?
                                      (static_cast<uint32_t>(last) + 1U) :
                                      plan.rows;
        if (fromLast < live) {
            live = fromLast;
        }
    }

    // Preserve reference M128/M192/M256 dispatch based on last_live_row.
    // Extent may truncate Gate independently. Never compute unused later panels.
    const uint32_t projectRows = last >= 0 && static_cast<uint32_t>(last) < plan.rows ?
                                     static_cast<uint32_t>(last) + 1U :
                                     plan.rows;
    const Fp16MatmulNzPrefillTiling proj{plan.rows, kStreamWidth, kStreamWidth, kLayoutResidentNk};
    GlobalTensor<half> features;
    GlobalTensor<half> weight;
    GlobalTensor<half> values;
    features.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(embeddingAddr), plan.rows * kStreamWidth);
    weight.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weightAddr), kStreamWidth * kStreamWidth);
    values.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(valueAddr), 1024U * kStreamWidth);
    // A Fixpipe -> MTE2 handoff is required before reading the projected tile.
    auto publish = []() __aicore__ {
        set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID3);
        wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID3);
    };
    auto serialProjection = [&](uint32_t row) __aicore__ {
        const uint32_t rows = MinU(256U, projectRows - row);
        auto x = features[row * kStreamWidth];
        auto y = values[(row % 1024U) * kStreamWidth];
        if (rows <= 128U) {
            RunResidentNkK2048M128(x, weight, y, proj, 0U, rows);
        } else if (rows <= 192U) {
            RunResidentNkK2048M192(x, weight, y, proj, 0U, rows);
        } else {
            auto prime = [](uint32_t) __aicore__ {};
            RunResidentNkK2048M256(x, weight, y, proj, 0U, 256U, (row & 256U) != 0U, prime);
        }
        publish();
    };
    if (live != 0U) {
        serialProjection(0U);
    }
    // Stats survive both phases. Other UB storage is recycled after Gate drains.
    constexpr uint32_t kTileRows = 512U;
    constexpr uint32_t kPhaseHalves = 56U * 1024U;
    static_assert(2U * kPhaseHalves + 8U * kTileRows * sizeof(float) == 128U * 1024U);
    LocalMemAllocator<Hardware::UB> ub;
    auto statsUb = ub.Alloc<float>(8U * kTileRows);
    auto phase = ub.Alloc<half>(kPhaseHalves);
    auto* statsBase = reinterpret_cast<__ubuf__ float*>(statsUb.GetPhyAddr());
    const uint32_t totalLive = live;
    // Even an empty prompt must produce all five copies of the history.
    for (uint32_t begin = 0U; (begin == 0U) || (begin < totalLive); begin += kTileRows) {
        live = totalLive - begin < kTileRows ? totalLive - begin : kTileRows;
        if (live != 0U) {
            using namespace PleTileGate;
            GlobalTensor<half> keyGm;
            GlobalTensor<half> valGm;
            GlobalTensor<half> resGm;
            GlobalTensor<half> gkGm;
            GlobalTensor<half> gqGm;
            keyGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(keyAddr) + begin * kChannels,
                                  static_cast<uint64_t>(plan.rows - begin) * kChannels);
            valGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(valueAddr) + (begin % 1024U) * kStreamWidth,
                                  kTileRows * kStreamWidth);
            resGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(residualAddr) + begin * kChannels,
                                  static_cast<uint64_t>(plan.rows - begin) * kChannels);
            gkGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(keyGainAddr), kChannels);
            gqGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(queryGainAddr), kChannels);
            // Phase A: 64 KiB gain vectors and 48 KiB K, Q and V.
            static_assert(4U * kChannels + 4U * kPairElems + kBatchRows * kStreamWidth == kPhaseHalves);
            auto gkUb = phase.ReinterpretCast<float>();
            auto gqUb = phase[2U * kChannels].ReinterpretCast<float>();
            auto kUb = phase[4U * kChannels];
            auto qUb = phase[4U * kChannels + 2U * kPairElems];
            auto vUb = phase[4U * kChannels + 4U * kPairElems];

            auto* gkBase = reinterpret_cast<__ubuf__ float*>(gkUb.GetPhyAddr());
            auto* gqBase = reinterpret_cast<__ubuf__ float*>(gqUb.GetPhyAddr());
            // Reuse the first 128 B until the final batch. Scores and sums are
            // disjoint in time, as are dot inverses and rounded probabilities.
            auto* scSumPtr = statsBase;
            auto* scoreBufPtr = statsBase;
            auto* probHPtr = reinterpret_cast<__ubuf__ half*>(statsBase + 16U);
            auto* invTmpPtr = statsBase + 16U;

            DataCopy(kUb[0U], gkGm, kChannels);
            DataCopy(qUb[0U], gqGm, kChannels);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            VF_CALL<PrepareGainsAndWorkVF>(reinterpret_cast<__ubuf__ half*>(kUb.GetPhyAddr()),
                                           reinterpret_cast<__ubuf__ half*>(qUb.GetPhyAddr()), gkBase, gqBase,
                                           scSumPtr);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID2);

            const uint32_t totalLivePairs = live * (kStreams / kPairStreams);

            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopy(kUb[0U], keyGm[0U], kPairElems);
            DataCopy(qUb[0U], resGm[0U], kPairElems);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

            uint32_t kqSlot = 0U;

            for (uint32_t off = 0U; off < live; off += 256U) {
                auto stripeGate = [&](uint32_t stripe) __aicore__ {
                    const uint32_t r0 = off + (stripe >> 1U) * kBatchRows;
                    const uint32_t curRows = ((live - r0) < kBatchRows) ? (live - r0) : kBatchRows;
                    const uint32_t curPairs = curRows * (kStreams / kPairStreams);

                    if ((stripe & 1U) == 0U) {
                        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
                        DataCopy(vUb[0U], valGm[static_cast<uint64_t>(r0) * kStreamWidth], curRows * kStreamWidth);
                        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    }

                    const uint32_t firstPair = (stripe & 1U) * 4U;
                    const uint32_t stopPair = MinU(firstPair + 4U, curPairs);
                    for (uint32_t pi = firstPair; pi < stopPair; ++pi) {
                        const uint32_t dr = pi >> 1U;
                        const uint32_t halfPair = pi & 1U;
                        const uint32_t sBase = halfPair * kPairStreams;
                        const uint32_t row = r0 + dr;
                        const uint32_t nextKq = kqSlot ^ 1U;
                        const uint32_t globalPair = row * 2U + halfPair;
                        const event_t kqEvt = (kqSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
                        const event_t nextKqEvt = (nextKq == 0U) ? EVENT_ID0 : EVENT_ID1;
                        if (globalPair + 1U < totalLivePairs) {
                            const uint32_t nRow = (globalPair + 1U) >> 1U;
                            const uint32_t nHalf = (globalPair + 1U) & 1U;
                            const uint64_t nOff = static_cast<uint64_t>(nRow) * kChannels + nHalf * kPairElems;
                            WaitFlag<HardEvent::V_MTE2>(nextKqEvt);
                            DataCopy(kUb[nextKq * kPairElems], keyGm[nOff], kPairElems);
                            DataCopy(qUb[nextKq * kPairElems], resGm[nOff], kPairElems);
                            SetFlag<HardEvent::MTE2_V>(nextKqEvt);
                        }
                        WaitFlag<HardEvent::MTE2_V>(kqEvt);
                        VF_CALL<PleDot2StreamsVF>(
                            reinterpret_cast<__ubuf__ half*>(kUb[kqSlot * kPairElems].GetPhyAddr()),
                            reinterpret_cast<__ubuf__ half*>(qUb[kqSlot * kPairElems].GetPhyAddr()),
                            gkBase + sBase * kStreamWidth, gqBase + sBase * kStreamWidth,
                            scoreBufPtr + pi * kPairStreams, invTmpPtr, plan.epsilon);
                        SetFlag<HardEvent::V_MTE2>(kqEvt);
                        kqSlot = nextKq;
                    }
                    if ((stripe & 1U) == 0U) {
                        return;
                    }
                    PipeBarrier<PIPE_V>();

                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
                    VF_CALL<PleGateNormBatchVF>(reinterpret_cast<__ubuf__ half*>(vUb.GetPhyAddr()), scoreBufPtr,
                                                probHPtr, statsBase + ((r0 + kBatchRows) % kTileRows) * 8U, scSumPtr,
                                                curRows, plan.epsilon);
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
                };
                const uint32_t next = begin + off + 256U;
                if ((next < totalLive) && (projectRows - next >= 256U)) {
                    // Current tile is full whenever the next tile exists.
                    RunResidentNkK2048M256(features[next * kStreamWidth], weight, values[(next % 1024U) * kStreamWidth],
                                           proj, 0U, MinU(256U, projectRows - next), (next & 256U) != 0U, stripeGate);
                    publish();
                } else {
                    if (next < totalLive) {
                        serialProjection(next);
                    }
                    const uint32_t stripes = 2U * CeilDivU(MinU(live - off, 256U), kBatchRows);
                    for (uint32_t stripe = 0U; stripe < stripes; ++stripe) {
                        stripeGate(stripe);
                    }
                }
            }

            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
            PipeBarrier<PIPE_V>();
        }
        {
            using namespace PleTileConv;
            GlobalTensor<half> valGm;
            GlobalTensor<half> resGm;
            GlobalTensor<half> gainGm;
            GlobalTensor<half> tapsGm;
            GlobalTensor<half> histInGm;
            GlobalTensor<half> outGm;
            GlobalTensor<half> ckptGm;
            valGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(valueAddr) + (begin % 1024U) * kStreamWidth,
                                  kTileRows * kStreamWidth);
            resGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(residualAddr) + begin * kChannels,
                                  static_cast<uint64_t>(plan.rows - begin) * kChannels);
            gainGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(convGainAddr), kChannels);
            tapsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(tapsAddr), static_cast<uint64_t>(kTaps) * kChannels);
            // Slot 4 is time-major, so each new tile starts with head zero.
            auto* history = begin == 0U ? reinterpret_cast<__gm__ half*>(historyAddr) :
                                          reinterpret_cast<__gm__ half*>(checkpointsAddr) + 4U * kHistory * kChannels;
            histInGm.SetGlobalBuffer(history, static_cast<uint64_t>(kHistory) * kChannels);
            outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(outputAddr) + begin * kChannels,
                                  static_cast<uint64_t>(plan.rows - begin) * kChannels);
            ckptGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(checkpointsAddr),
                                   static_cast<uint64_t>(5U) * kHistory * kChannels);

            // Phase B: 36 KiB ring, 8 KiB gains, 16 KiB taps, 48 KiB buffers, 4 KiB scratch.
            static_assert((kHistory + 2U + kTaps + 1U) * kStreamWidth + 6U * kSlotElems == kPhaseHalves);
            auto ringUb = phase;
            auto gainUb = phase[kHistory * kStreamWidth].ReinterpretCast<float>();
            auto coeffUb = phase[(kHistory + 2U) * kStreamWidth];
            auto valUb = phase[(kHistory + 2U + kTaps) * kStreamWidth];
            auto resUb = valUb[2U * kSlotElems];
            auto outUb = valUb[4U * kSlotElems];
            auto tmpUb = valUb[6U * kSlotElems];

            auto* ringPtr = reinterpret_cast<__ubuf__ half*>(ringUb.GetPhyAddr());
            auto* gainPtr = reinterpret_cast<__ubuf__ float*>(gainUb.GetPhyAddr());
            auto* coeffPtr = reinterpret_cast<__ubuf__ half*>(coeffUb.GetPhyAddr());
            auto* tmpAccPtr = reinterpret_cast<__ubuf__ half*>(tmpUb.GetPhyAddr());

            const bool fuseRes = (plan.fuseResidual != 0U);
            const uint32_t numChunks = (live + kRowChunk - 1U) / kRowChunk;

            for (uint32_t stream = 0U; stream < kStreams; ++stream) {
                const uint32_t ch0 = stream * kStreamWidth;

                DataCopy(ringUb, histInGm[ch0],
                         DataCopyParams{static_cast<uint16_t>(kHistory), kStreamBlocks, kChanStrideBlks, 0U});
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID5);
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID5);
                if (begin == 0U) {
                    WriteCheckpointSlotDirect(ckptGm, ringUb, 0U, 0U, ch0);
                }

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

                    if (ci + 1U < numChunks) {
                        const uint32_t nr0 = (ci + 1U) * kRowChunk;
                        const uint32_t nextRows = ((live - nr0) < kRowChunk) ? (live - nr0) : kRowChunk;
                        WaitFlag<HardEvent::V_MTE2>(nsEvt);
                        DataCopy(valUb[ns * kSlotElems], valGm[static_cast<uint64_t>(nr0) * kStreamWidth],
                                 nextRows * kStreamWidth);
                        if (fuseRes) {
                            DataCopy(
                                resUb[ns * kSlotElems], resGm[static_cast<uint64_t>(nr0) * kChannels + ch0],
                                DataCopyParams{static_cast<uint16_t>(nextRows), kStreamBlocks, kChanStrideBlks, 0U});
                        }
                        SetFlag<HardEvent::MTE2_V>(nsEvt);
                    }

                    WaitFlag<HardEvent::MTE2_V>(sEvt);
                    WaitFlag<HardEvent::MTE3_V>(sEvt);
                    auto* valBase = reinterpret_cast<__ubuf__ half*>(valUb[s * kSlotElems].GetPhyAddr());
                    auto* resBase = reinterpret_cast<__ubuf__ half*>(resUb[s * kSlotElems].GetPhyAddr());
                    auto* outBase = reinterpret_cast<__ubuf__ half*>(outUb[s * kSlotElems].GetPhyAddr());
                    const uint32_t localStatBase = (r0 + 4U) % kTileRows;

                    for (uint32_t dr = 0U; dr < curRows; ++dr) {
                        const uint32_t row = r0 + dr;
                        const uint32_t sOld = row % kHistory;
                        const uint32_t sMid = (row + kDilation) % kHistory;
                        const uint32_t sLat = (row + 2U * kDilation) % kHistory;
                        if (fuseRes) {
                            VF_CALL<FusedActivateConvResFastVF<true>>(
                                valBase + dr * kStreamWidth, resBase + dr * kStreamWidth, outBase + dr * kStreamWidth,
                                gainPtr, statsBase + (localStatBase + dr) * 8U + 2U * stream,
                                ringPtr + sOld * kStreamWidth, ringPtr + sMid * kStreamWidth,
                                ringPtr + sLat * kStreamWidth, coeffPtr, tmpAccPtr);
                        } else {
                            VF_CALL<FusedActivateConvResFastVF<false>>(
                                valBase + dr * kStreamWidth, resBase + dr * kStreamWidth, outBase + dr * kStreamWidth,
                                gainPtr, statsBase + (localStatBase + dr) * 8U + 2U * stream,
                                ringPtr + sOld * kStreamWidth, ringPtr + sMid * kStreamWidth,
                                ringPtr + sLat * kStreamWidth, coeffPtr, tmpAccPtr);
                        }
                        if ((begin == 0U) && (row < 3U) && (row + 1U < live)) {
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
                    if ((slot == 4U) || ((begin == 0U) && (slot >= live))) {
                        WriteCheckpointSlotDirect(ckptGm, ringUb, slot, live, ch0);
                    }
                }
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID5);
            }
            PipeBarrier<PIPE_MTE3>();
        }
    }
}
