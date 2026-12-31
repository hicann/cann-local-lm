// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

namespace qwen4_qkv_epilogue {

namespace V = AscendC::MicroAPI;

constexpr uint32_t kHeadDim = 128U;
constexpr uint32_t kTaps = 4U;

constexpr V::CastTrait kWidenEven{V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING,
                                  AscendC::RoundMode::UNKNOWN};
constexpr V::CastTrait kWidenOdd{V::RegLayout::ONE, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING,
                                 AscendC::RoundMode::UNKNOWN};
constexpr V::CastTrait kRoundEven{V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING,
                                  AscendC::RoundMode::CAST_RINT};

// Transpose [128, 4] half -> [4, 128] half (4 x 128-lane Gather!)
__aicore__ inline void Transpose128x4To4x128(AscendC::LocalTensor<half> srcTensor, AscendC::LocalTensor<half> dstTensor)
{
    auto* src = reinterpret_cast<__ubuf__ uint16_t*>(srcTensor.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ uint16_t*>(dstTensor.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto maskH = V::CreateMask<uint16_t>();
        V::RegTensor<int16_t> ar;
        V::RegTensor<uint16_t> idx, t0, t1, t2, t3;
        V::Arange<int16_t>(ar, int16_t(0));
        V::Muls(idx, reinterpret_cast<V::RegTensor<uint16_t>&>(ar), uint16_t(4), maskH);
        V::Gather<uint16_t, uint16_t, uint16_t>(t0, src + 0U, idx, maskH);
        V::Gather<uint16_t, uint16_t, uint16_t>(t1, src + 1U, idx, maskH);
        V::Gather<uint16_t, uint16_t, uint16_t>(t2, src + 2U, idx, maskH);
        V::Gather<uint16_t, uint16_t, uint16_t>(t3, src + 3U, idx, maskH);
        V::StoreAlign<uint16_t, V::StoreDist::DIST_NORM_B16>(dst + 0U * kHeadDim, t0, maskH);
        V::StoreAlign<uint16_t, V::StoreDist::DIST_NORM_B16>(dst + 1U * kHeadDim, t1, maskH);
        V::StoreAlign<uint16_t, V::StoreDist::DIST_NORM_B16>(dst + 2U * kHeadDim, t2, maskH);
        V::StoreAlign<uint16_t, V::StoreDist::DIST_NORM_B16>(dst + 3U * kHeadDim, t3, maskH);
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
    }
}

// Transpose [4, 128] half -> [128, 4] half (4 x 128-lane Gather!)
__aicore__ inline void Transpose4x128To128x4(AscendC::LocalTensor<half> srcTensor, AscendC::LocalTensor<half> dstTensor)
{
    auto* src = reinterpret_cast<__ubuf__ uint16_t*>(srcTensor.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ uint16_t*>(dstTensor.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto maskH = V::CreateMask<uint16_t>();
        auto maskS16 = V::CreateMask<int16_t>();
        V::RegTensor<int16_t> ar, two;
        V::RegTensor<uint16_t> u, tap, ch, idx, out, three;
        V::Arange<int16_t>(ar, int16_t(0));
        u = reinterpret_cast<V::RegTensor<uint16_t>&>(ar);
        V::Duplicate(three, uint16_t(3), maskH);
        V::Duplicate(two, int16_t(2), maskS16);
        V::And(tap, u, three, maskH);
        V::Muls(tap, tap, uint16_t(kHeadDim), maskH);
        V::ShiftRight(ch, u, two, maskH);
        V::Add(idx, tap, ch, maskH);
        for (uint16_t c = 0U; c < static_cast<uint16_t>(kHeadDim); c += 32U) {
            V::Gather<uint16_t, uint16_t, uint16_t>(out, src + c, idx, maskH);
            V::StoreAlign<uint16_t, V::StoreDist::DIST_NORM_B16>(dst + c * 4U, out, maskH);
        }
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
    }
}

// Fast critical-path Pass 1 without raw addition (hardware PIPE_FIX already summed all 16 groups into accBuf!).
__aicore__ inline void FusedProjConv(AscendC::LocalTensor<half> outBuf, AscendC::LocalTensor<half> accBuf,
                                     AscendC::LocalTensor<half> x1ScaleHBuf, AscendC::LocalTensor<half> biasBuf,
                                     AscendC::LocalTensor<half> histBuf, AscendC::LocalTensor<half> planesBuf,
                                     uint32_t mAct)
{
    if (mAct == 0U) {
        return;
    }
    auto* dst = reinterpret_cast<__ubuf__ half*>(outBuf.GetPhyAddr());
    auto* acc = reinterpret_cast<__ubuf__ half*>(accBuf.GetPhyAddr());
    auto* scaleH = reinterpret_cast<__ubuf__ half*>(x1ScaleHBuf.GetPhyAddr());
    auto* bias = reinterpret_cast<__ubuf__ half*>(biasBuf.GetPhyAddr());
    auto* hist = reinterpret_cast<__ubuf__ half*>(histBuf.GetPhyAddr());
    auto* planes = reinterpret_cast<__ubuf__ half*>(planesBuf.GetPhyAddr());

    const uint16_t rTotal = static_cast<uint16_t>(mAct);
    const uint16_t rQuadEnd = static_cast<uint16_t>(mAct & ~3U);

    __VEC_SCOPE__
    {
        auto maskH = V::CreateMask<half>();

        V::RegTensor<half> bVec, w0, w1, w2, w3;
        V::LoadAlign<half, V::LoadDist::DIST_NORM>(bVec, bias);
        V::LoadAlign<half, V::LoadDist::DIST_NORM>(w0, planes + 0U * kHeadDim);
        V::LoadAlign<half, V::LoadDist::DIST_NORM>(w1, planes + 1U * kHeadDim);
        V::LoadAlign<half, V::LoadDist::DIST_NORM>(w2, planes + 2U * kHeadDim);
        V::LoadAlign<half, V::LoadDist::DIST_NORM>(w3, planes + 3U * kHeadDim);

        V::RegTensor<half> oldest, x0, x1, x2;
        V::LoadAlign<half, V::LoadDist::DIST_NORM>(x0, hist + 1U * kHeadDim);
        V::LoadAlign<half, V::LoadDist::DIST_NORM>(x1, hist + 2U * kHeadDim);
        V::LoadAlign<half, V::LoadDist::DIST_NORM>(x2, hist + 3U * kHeadDim);
        oldest = x0;

        V::RegTensor<half> x3, x4, x5, x6;
        V::RegTensor<half> r0, r1, r2, r3;
        V::RegTensor<half> a0, a1, a2, a3;

        for (uint16_t r = 0U; r < rQuadEnd; r += 4U) {
            const uint32_t o0 = static_cast<uint32_t>(r + 0U) * kHeadDim;
            const uint32_t o1 = static_cast<uint32_t>(r + 1U) * kHeadDim;
            const uint32_t o2 = static_cast<uint32_t>(r + 2U) * kHeadDim;
            const uint32_t o3 = static_cast<uint32_t>(r + 3U) * kHeadDim;

            V::LoadAlign<half, V::LoadDist::DIST_NORM>(x3, acc + o0);
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(x4, acc + o1);
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(x5, acc + o2);
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(x6, acc + o3);

            V::LoadAlign<half, V::LoadDist::DIST_BRC_B16>(r0, scaleH + r + 0U);
            V::LoadAlign<half, V::LoadDist::DIST_BRC_B16>(r1, scaleH + r + 1U);
            V::LoadAlign<half, V::LoadDist::DIST_BRC_B16>(r2, scaleH + r + 2U);
            V::LoadAlign<half, V::LoadDist::DIST_BRC_B16>(r3, scaleH + r + 3U);

            V::Mul(x3, x3, r0, maskH);
            V::Mul(x4, x4, r1, maskH);
            V::Mul(x5, x5, r2, maskH);
            V::Mul(x6, x6, r3, maskH);

            V::Add(x3, x3, bVec, maskH);
            V::Add(x4, x4, bVec, maskH);
            V::Add(x5, x5, bVec, maskH);
            V::Add(x6, x6, bVec, maskH);

            V::Mul(a0, x0, w0, maskH);
            V::Mul(a1, x1, w0, maskH);
            V::Mul(a2, x2, w0, maskH);
            V::Mul(a3, x3, w0, maskH);

            V::MulAddDst(a0, x1, w1, maskH);
            V::MulAddDst(a1, x2, w1, maskH);
            V::MulAddDst(a2, x3, w1, maskH);
            V::MulAddDst(a3, x4, w1, maskH);

            V::MulAddDst(a0, x2, w2, maskH);
            V::MulAddDst(a1, x3, w2, maskH);
            V::MulAddDst(a2, x4, w2, maskH);
            V::MulAddDst(a3, x5, w2, maskH);

            V::MulAddDst(a0, x3, w3, maskH);
            V::MulAddDst(a1, x4, w3, maskH);
            V::MulAddDst(a2, x5, w3, maskH);
            V::MulAddDst(a3, x6, w3, maskH);

            oldest = x3;
            x0 = x4;
            x1 = x5;
            x2 = x6;

            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(dst + o0, a0, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(dst + o1, a1, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(dst + o2, a2, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(dst + o3, a3, maskH);
        }

        for (uint16_t r = rQuadEnd; r < rTotal; ++r) {
            const uint32_t o0 = static_cast<uint32_t>(r) * kHeadDim;
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(x3, acc + o0);
            V::LoadAlign<half, V::LoadDist::DIST_BRC_B16>(r0, scaleH + r);
            V::Mul(x3, x3, r0, maskH);
            V::Add(x3, x3, bVec, maskH);

            V::Mul(a0, x0, w0, maskH);
            V::MulAddDst(a0, x1, w1, maskH);
            V::MulAddDst(a0, x2, w2, maskH);
            V::MulAddDst(a0, x3, w3, maskH);

            oldest = x0;
            x0 = x1;
            x1 = x2;
            x2 = x3;

            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(dst + o0, a0, maskH);
        }

        V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(hist + 0U * kHeadDim, oldest, maskH);
        V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(hist + 1U * kHeadDim, x0, maskH);
        V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(hist + 2U * kHeadDim, x1, maskH);
        V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(hist + 3U * kHeadDim, x2, maskH);
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
    }
}

// Deferred in-place SiLU on rows [rStart, rStart + rCnt) of outBuf (runs inside next tile's idle PIPE_V gaps!).
__aicore__ inline void SiluRange(AscendC::LocalTensor<half> outBuf, uint32_t rStart, uint32_t rCnt)
{
    if (rCnt == 0U) {
        return;
    }
    auto* dst = reinterpret_cast<__ubuf__ half*>(outBuf.GetPhyAddr()) + rStart * kHeadDim;
    const uint16_t rTotal = static_cast<uint16_t>(rCnt);
    const uint16_t rQuadEnd = static_cast<uint16_t>(rCnt & ~3U);

    __VEC_SCOPE__
    {
        auto maskH = V::CreateMask<half>();
        V::RegTensor<half> minSiLU, oneH;
        V::Duplicate(minSiLU, static_cast<half>(-11.0f), maskH);
        V::Duplicate(oneH, static_cast<half>(1.0f), maskH);

        V::RegTensor<half> a0, a1, a2, a3, t0, t1, t2, t3;

        for (uint16_t r = 0U; r < rQuadEnd; r += 4U) {
            __ubuf__ half* p0 = dst + static_cast<uint32_t>(r + 0U) * kHeadDim;
            __ubuf__ half* p1 = dst + static_cast<uint32_t>(r + 1U) * kHeadDim;
            __ubuf__ half* p2 = dst + static_cast<uint32_t>(r + 2U) * kHeadDim;
            __ubuf__ half* p3 = dst + static_cast<uint32_t>(r + 3U) * kHeadDim;

            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a0, p0);
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a1, p1);
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a2, p2);
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a3, p3);

            V::Max(a0, a0, minSiLU, maskH);
            V::Max(a1, a1, minSiLU, maskH);
            V::Max(a2, a2, minSiLU, maskH);
            V::Max(a3, a3, minSiLU, maskH);

            V::Neg(t0, a0, maskH);
            V::Neg(t1, a1, maskH);
            V::Neg(t2, a2, maskH);
            V::Neg(t3, a3, maskH);

            V::Exp(t0, t0, maskH);
            V::Exp(t1, t1, maskH);
            V::Exp(t2, t2, maskH);
            V::Exp(t3, t3, maskH);

            V::Add(t0, t0, oneH, maskH);
            V::Add(t1, t1, oneH, maskH);
            V::Add(t2, t2, oneH, maskH);
            V::Add(t3, t3, oneH, maskH);

            V::Div(a0, a0, t0, maskH);
            V::Div(a1, a1, t1, maskH);
            V::Div(a2, a2, t2, maskH);
            V::Div(a3, a3, t3, maskH);

            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p0, a0, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p1, a1, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p2, a2, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p3, a3, maskH);
        }

        for (uint16_t r = rQuadEnd; r < rTotal; ++r) {
            __ubuf__ half* p0 = dst + static_cast<uint32_t>(r) * kHeadDim;
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a0, p0);
            V::Max(a0, a0, minSiLU, maskH);
            V::Neg(t0, a0, maskH);
            V::Exp(t0, t0, maskH);
            V::Add(t0, t0, oneH, maskH);
            V::Div(a0, a0, t0, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p0, a0, maskH);
        }
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
    }
}

// Deferred in-place SiLU + fused in-register FP32 SumSq (ZERO reload of outBuf!) on rows [rStart, rStart + rCnt).
__aicore__ inline void SiluSumSqRange(AscendC::LocalTensor<half> outBuf, AscendC::LocalTensor<float> scBuf,
                                      uint32_t rStart, uint32_t scRowOff, uint32_t rCnt)
{
    if (rCnt == 0U) {
        return;
    }
    auto* dst = reinterpret_cast<__ubuf__ half*>(outBuf.GetPhyAddr()) + rStart * kHeadDim;
    auto* sc = reinterpret_cast<__ubuf__ float*>(scBuf.GetPhyAddr()) + scRowOff * 8U;
    const uint16_t rTotal = static_cast<uint16_t>(rCnt);
    const uint16_t rQuadEnd = static_cast<uint16_t>(rCnt & ~3U);

    __VEC_SCOPE__
    {
        auto maskH = V::CreateMask<half>();
        auto maskF = V::CreateMask<float>();
        auto mask1 = V::CreateMask<float, V::MaskPattern::VL1>();

        V::RegTensor<half> minSiLU, oneH;
        V::Duplicate(minSiLU, static_cast<half>(-11.0f), maskH);
        V::Duplicate(oneH, static_cast<half>(1.0f), maskH);

        V::RegTensor<half> a0, a1, a2, a3, t0, t1, t2, t3;
        V::RegTensor<float> lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;

        for (uint16_t r = 0U; r < rQuadEnd; r += 4U) {
            __ubuf__ half* p0 = dst + static_cast<uint32_t>(r + 0U) * kHeadDim;
            __ubuf__ half* p1 = dst + static_cast<uint32_t>(r + 1U) * kHeadDim;
            __ubuf__ half* p2 = dst + static_cast<uint32_t>(r + 2U) * kHeadDim;
            __ubuf__ half* p3 = dst + static_cast<uint32_t>(r + 3U) * kHeadDim;

            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a0, p0);
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a1, p1);
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a2, p2);
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a3, p3);

            V::Max(a0, a0, minSiLU, maskH);
            V::Max(a1, a1, minSiLU, maskH);
            V::Max(a2, a2, minSiLU, maskH);
            V::Max(a3, a3, minSiLU, maskH);

            V::Neg(t0, a0, maskH);
            V::Neg(t1, a1, maskH);
            V::Neg(t2, a2, maskH);
            V::Neg(t3, a3, maskH);

            V::Exp(t0, t0, maskH);
            V::Exp(t1, t1, maskH);
            V::Exp(t2, t2, maskH);
            V::Exp(t3, t3, maskH);

            V::Add(t0, t0, oneH, maskH);
            V::Add(t1, t1, oneH, maskH);
            V::Add(t2, t2, oneH, maskH);
            V::Add(t3, t3, oneH, maskH);

            V::Div(a0, a0, t0, maskH);
            V::Div(a1, a1, t1, maskH);
            V::Div(a2, a2, t2, maskH);
            V::Div(a3, a3, t3, maskH);

            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p0, a0, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p1, a1, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p2, a2, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p3, a3, maskH);

            V::Cast<float, half, kWidenEven>(lo0, a0, maskH);
            V::Cast<float, half, kWidenOdd>(hi0, a0, maskH);
            V::Cast<float, half, kWidenEven>(lo1, a1, maskH);
            V::Cast<float, half, kWidenOdd>(hi1, a1, maskH);
            V::Cast<float, half, kWidenEven>(lo2, a2, maskH);
            V::Cast<float, half, kWidenOdd>(hi2, a2, maskH);
            V::Cast<float, half, kWidenEven>(lo3, a3, maskH);
            V::Cast<float, half, kWidenOdd>(hi3, a3, maskH);

            V::Mul(lo0, lo0, lo0, maskF);
            V::Mul(hi0, hi0, hi0, maskF);
            V::Mul(lo1, lo1, lo1, maskF);
            V::Mul(hi1, hi1, hi1, maskF);
            V::Mul(lo2, lo2, lo2, maskF);
            V::Mul(hi2, hi2, hi2, maskF);
            V::Mul(lo3, lo3, lo3, maskF);
            V::Mul(hi3, hi3, hi3, maskF);

            V::Add(lo0, lo0, hi0, maskF);
            V::Add(lo1, lo1, hi1, maskF);
            V::Add(lo2, lo2, hi2, maskF);
            V::Add(lo3, lo3, hi3, maskF);

            V::ReduceSum<float, float>(lo0, lo0, maskF);
            V::ReduceSum<float, float>(lo1, lo1, maskF);
            V::ReduceSum<float, float>(lo2, lo2, maskF);
            V::ReduceSum<float, float>(lo3, lo3, maskF);

            __ubuf__ float* scBase = sc + static_cast<uint32_t>(r) * 8U;
            V::StoreAlign<float>(scBase + 0U, lo0, mask1);
            V::StoreAlign<float>(scBase + 8U, lo1, mask1);
            V::StoreAlign<float>(scBase + 16U, lo2, mask1);
            V::StoreAlign<float>(scBase + 24U, lo3, mask1);
        }

        for (uint16_t r = rQuadEnd; r < rTotal; ++r) {
            __ubuf__ half* p0 = dst + static_cast<uint32_t>(r) * kHeadDim;
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a0, p0);
            V::Max(a0, a0, minSiLU, maskH);
            V::Neg(t0, a0, maskH);
            V::Exp(t0, t0, maskH);
            V::Add(t0, t0, oneH, maskH);
            V::Div(a0, a0, t0, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p0, a0, maskH);

            V::Cast<float, half, kWidenEven>(lo0, a0, maskH);
            V::Cast<float, half, kWidenOdd>(hi0, a0, maskH);
            V::Mul(lo0, lo0, lo0, maskF);
            V::Mul(hi0, hi0, hi0, maskF);
            V::Add(lo0, lo0, hi0, maskF);
            V::ReduceSum<float, float>(lo0, lo0, maskF);
            V::StoreAlign<float>(sc + static_cast<uint32_t>(r) * 8U, lo0, mask1);
        }
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
    }
}

// Deferred batched RmsNorm inverse + in-register Gather scale-back for <= 32 rows [rStart, rStart + rCnt).
__aicore__ inline void NormScaleQuarter(AscendC::LocalTensor<half> outBuf, AscendC::LocalTensor<float> scBuf,
                                        uint32_t rStart, uint32_t rCnt, float qRmsEps)
{
    if (rCnt == 0U) {
        return;
    }
    auto* dstBase = reinterpret_cast<__ubuf__ half*>(outBuf.GetPhyAddr()) + rStart * kHeadDim;
    auto* sc = reinterpret_cast<__ubuf__ float*>(scBuf.GetPhyAddr());
    uint32_t cnt32 = rCnt;
    const uint16_t bCnt = static_cast<uint16_t>(rCnt);
    const uint16_t bQuadEnd = static_cast<uint16_t>(rCnt & ~3U);

    __VEC_SCOPE__
    {
        auto maskH = V::CreateMask<half>();
        auto maskU16 = V::CreateMask<uint16_t>();
        auto maskF = V::CreateMask<float>();
        auto maskB = V::UpdateMask<float>(cnt32);

        V::RegTensor<int32_t> ar32;
        V::RegTensor<uint32_t> idxStr8;
        V::Arange<int32_t>(ar32, int32_t(0));
        V::Muls(idxStr8, reinterpret_cast<V::RegTensor<uint32_t>&>(ar32), uint32_t(8), maskF);

        V::RegTensor<float> sums, root, inv, oneF, zeroF;
        V::MaskReg isInf;
        V::Duplicate(oneF, 1.0f, maskB);
        V::Duplicate(zeroF, 0.0f, maskB);

        V::Gather<float, float, uint32_t>(sums, sc, idxStr8, maskB);
        V::Muls(sums, sums, 1.0f / 128.0f, maskB);
        V::Adds(sums, sums, qRmsEps, maskB);
        V::Sqrt(root, sums, maskB);
        V::Div(inv, oneF, root, maskB);
        V::CompareScalar<float, AscendC::CMPMODE::EQ>(isInf, sums, __builtin_inff(), maskB);
        V::Select(inv, zeroF, inv, isInf);

        V::RegTensor<half> invH64;
        V::Cast<half, float, kRoundEven>(invH64, inv, maskB);

        V::RegTensor<uint16_t> eightU16, twoU16, idx0, idx1, idx2, idx3;
        V::Duplicate(eightU16, uint16_t(8), maskU16);
        V::Duplicate(twoU16, uint16_t(2), maskU16);
        V::Duplicate(idx0, uint16_t(0), maskU16);
        V::Duplicate(idx1, uint16_t(2), maskU16);
        V::Duplicate(idx2, uint16_t(4), maskU16);
        V::Duplicate(idx3, uint16_t(6), maskU16);

        V::RegTensor<half> a0, a1, a2, a3, t0, t1, t2, t3;

        for (uint16_t r = 0U; r < bQuadEnd; r += 4U) {
            __ubuf__ half* p0 = dstBase + static_cast<uint32_t>(r + 0U) * kHeadDim;
            __ubuf__ half* p1 = dstBase + static_cast<uint32_t>(r + 1U) * kHeadDim;
            __ubuf__ half* p2 = dstBase + static_cast<uint32_t>(r + 2U) * kHeadDim;
            __ubuf__ half* p3 = dstBase + static_cast<uint32_t>(r + 3U) * kHeadDim;

            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a0, p0);
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a1, p1);
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a2, p2);
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a3, p3);

            V::Gather<uint16_t, uint16_t>(reinterpret_cast<V::RegTensor<uint16_t>&>(t0),
                                          reinterpret_cast<V::RegTensor<uint16_t>&>(invH64), idx0);
            V::Gather<uint16_t, uint16_t>(reinterpret_cast<V::RegTensor<uint16_t>&>(t1),
                                          reinterpret_cast<V::RegTensor<uint16_t>&>(invH64), idx1);
            V::Gather<uint16_t, uint16_t>(reinterpret_cast<V::RegTensor<uint16_t>&>(t2),
                                          reinterpret_cast<V::RegTensor<uint16_t>&>(invH64), idx2);
            V::Gather<uint16_t, uint16_t>(reinterpret_cast<V::RegTensor<uint16_t>&>(t3),
                                          reinterpret_cast<V::RegTensor<uint16_t>&>(invH64), idx3);

            V::Add(idx0, idx0, eightU16, maskU16);
            V::Add(idx1, idx1, eightU16, maskU16);
            V::Add(idx2, idx2, eightU16, maskU16);
            V::Add(idx3, idx3, eightU16, maskU16);

            V::Mul(a0, a0, t0, maskH);
            V::Mul(a1, a1, t1, maskH);
            V::Mul(a2, a2, t2, maskH);
            V::Mul(a3, a3, t3, maskH);

            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p0, a0, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p1, a1, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p2, a2, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p3, a3, maskH);
        }

        for (uint16_t r = bQuadEnd; r < bCnt; ++r) {
            __ubuf__ half* p0 = dstBase + static_cast<uint32_t>(r) * kHeadDim;
            V::LoadAlign<half, V::LoadDist::DIST_NORM>(a0, p0);
            V::Gather<uint16_t, uint16_t>(reinterpret_cast<V::RegTensor<uint16_t>&>(t0),
                                          reinterpret_cast<V::RegTensor<uint16_t>&>(invH64), idx0);
            V::Add(idx0, idx0, twoU16, maskU16);
            V::Mul(a0, a0, t0, maskH);
            V::StoreAlign<half, V::StoreDist::DIST_NORM_B16>(p0, a0, maskH);
        }
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
    }
}

} // namespace qwen4_qkv_epilogue
