// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "ple_state_norm_gate_tiling.h"
#include "qwen4_ple_contract.h"

namespace PleStateNormGateImpl {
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
    for (uint16_t i = 0U; i < 512U; i += kLanes) {
        Reg::StoreAlign<float>(workPtr + i, zeroF, fm);
    }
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
                                           __ubuf__ half* probHPtr, __ubuf__ float* probFPtr, __ubuf__ float* stOutPtr,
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
    Reg::StoreAlign<float>(probFPtr, probV, mask16);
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
    Reg::LoadAlign(probV, probFPtr);
    Reg::Interleave(outEven, outOdd, probV, invV);
    Reg::StoreAlign<float>(stOutPtr, outEven, mask32);
    static_cast<void>(outOdd);
}
} // namespace PleStateNormGateImpl

// NOLINTNEXTLINE(cpp/function-metrics)
extern "C" __global__ __aicore__ void ple_state_norm_gate_local_lm(GM_ADDR keyAddr, GM_ADDR valAddr,
                                                                   GM_ADDR residualAddr, GM_ADDR keyGainAddr,
                                                                   GM_ADDR queryGainAddr, GM_ADDR extentAddr,
                                                                   GM_ADDR lastLiveRowAddr, GM_ADDR statsAddr,
                                                                   GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace PleStateNormGateImpl;
    REGISTER_TILING_DEFAULT(PleStateNormGateTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);

    if ((GetBlockIdx() != 0U) || (plan.rows == 0U) || (plan.rows > kMaxRows) || (keyAddr == nullptr) ||
        (valAddr == nullptr) || (residualAddr == nullptr) || (keyGainAddr == nullptr) || (queryGainAddr == nullptr) ||
        (extentAddr == nullptr) || (statsAddr == nullptr)) {
        return;
    }

    int32_t count = 0;
    int32_t last = -1;
    const bool readLast = (plan.hasLastLiveRow != 0U) && (lastLiveRowAddr != nullptr);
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
        if (readLast) {
            GlobalTensor<int32_t> liveRowGm;
            liveRowGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRowAddr), 1U);
            DataCopyPad(liveUb, liveRowGm, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                        padParams);
        }
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        count = (extLen == 2U) ? extUb.GetValue(1) : extUb.GetValue(0);
        if (readLast) {
            last = liveUb.GetValue(0);
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }
    uint32_t live = ((count >= 0) && (static_cast<uint32_t>(count) <= plan.rows)) ? static_cast<uint32_t>(count) : 0U;
    if (readLast) {
        const uint32_t fromLast = ((last >= 0) && (static_cast<uint32_t>(last) < plan.rows)) ?
                                      (static_cast<uint32_t>(last) + 1U) :
                                      plan.rows;
        if (fromLast < live) {
            live = fromLast;
        }
    }
    if (live == 0U) {
        return;
    }

    GlobalTensor<half> keyGm;
    GlobalTensor<half> valGm;
    GlobalTensor<half> resGm;
    GlobalTensor<half> gkGm;
    GlobalTensor<half> gqGm;
    GlobalTensor<float> statsGm;
    keyGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(keyAddr), static_cast<uint64_t>(plan.rows) * kChannels);
    valGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(valAddr), static_cast<uint64_t>(plan.rows) * kStreamWidth);
    resGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(residualAddr), static_cast<uint64_t>(plan.rows) * kChannels);
    gkGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(keyGainAddr), kChannels);
    gqGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(queryGainAddr), kChannels);
    statsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(statsAddr), static_cast<uint64_t>(plan.rows) * 8U);

    // 114.25 KiB <= 128 KiB UB (zero TPipe, zero PIPE_ALL, zero reg-form WAIT_FLAG.*.S):
    LocalMemAllocator<Hardware::UB> ub;
    auto gkUb = ub.Alloc<float>(kChannels);               // 32 KiB
    auto gqUb = ub.Alloc<float>(kChannels);               // 32 KiB
    auto kUb = ub.Alloc<half>(2U * kPairElems);           // 16 KiB
    auto qUb = ub.Alloc<half>(2U * kPairElems);           // 16 KiB
    auto vUb = ub.Alloc<half>(kBatchRows * kStreamWidth); // 16 KiB
    auto stOutUb = ub.Alloc<float>(2U * kBatchRows * 8U); // 256 B
    auto workFUb = ub.Alloc<float>(512U);                 //  2 KiB

    auto* gkBase = reinterpret_cast<__ubuf__ float*>(gkUb.GetPhyAddr());
    auto* gqBase = reinterpret_cast<__ubuf__ float*>(gqUb.GetPhyAddr());
    auto* scSumPtr = reinterpret_cast<__ubuf__ float*>(workFUb.GetPhyAddr());
    auto* scoreBufPtr = scSumPtr + 64U;
    auto* probFPtr = scSumPtr + 128U;
    auto* probHPtr = reinterpret_cast<__ubuf__ half*>(scSumPtr + 192U);
    auto* invTmpPtr = scSumPtr + 256U;

    DataCopy(kUb[0U], gkGm, kChannels);
    DataCopy(qUb[0U], gqGm, kChannels);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    VF_CALL<PrepareGainsAndWorkVF>(reinterpret_cast<__ubuf__ half*>(kUb.GetPhyAddr()),
                                   reinterpret_cast<__ubuf__ half*>(qUb.GetPhyAddr()), gkBase, gqBase, scSumPtr);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);

    const uint32_t numBatches = (live + kBatchRows - 1U) / kBatchRows;
    const uint32_t totalLivePairs = live * (kStreams / kPairStreams);

    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    DataCopy(kUb[0U], keyGm[0U], kPairElems);
    DataCopy(qUb[0U], resGm[0U], kPairElems);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    uint32_t kqSlot = 0U;
    uint32_t oSlot = 0U;

    for (uint32_t bi = 0U; bi < numBatches; ++bi) {
        const uint32_t r0 = bi * kBatchRows;
        const uint32_t curRows = ((live - r0) < kBatchRows) ? (live - r0) : kBatchRows;
        const uint32_t curPairs = curRows * (kStreams / kPairStreams);

        WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
        DataCopy(vUb[0U], valGm[static_cast<uint64_t>(r0) * kStreamWidth], curRows * kStreamWidth);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID2);

        for (uint32_t pi = 0U; pi < curPairs; ++pi) {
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
            VF_CALL<PleDot2StreamsVF>(reinterpret_cast<__ubuf__ half*>(kUb[kqSlot * kPairElems].GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ half*>(qUb[kqSlot * kPairElems].GetPhyAddr()),
                                      gkBase + sBase * kStreamWidth, gqBase + sBase * kStreamWidth,
                                      scoreBufPtr + pi * kPairStreams, invTmpPtr, plan.epsilon);
            SetFlag<HardEvent::V_MTE2>(kqEvt);
            kqSlot = nextKq;
        }
        PipeBarrier<PIPE_V>();

        const event_t oEvt = (oSlot == 0U) ? EVENT_ID0 : EVENT_ID1;
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
        WaitFlag<HardEvent::MTE3_V>(oEvt);
        VF_CALL<PleGateNormBatchVF>(reinterpret_cast<__ubuf__ half*>(vUb.GetPhyAddr()), scoreBufPtr, probHPtr, probFPtr,
                                    reinterpret_cast<__ubuf__ float*>(stOutUb[oSlot * kBatchRows * 8U].GetPhyAddr()),
                                    scSumPtr, curRows, plan.epsilon);
        SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
        SetFlag<HardEvent::V_MTE3>(oEvt);
        WaitFlag<HardEvent::V_MTE3>(oEvt);
        DataCopy(statsGm[static_cast<uint64_t>(r0) * 8U], stOutUb[oSlot * kBatchRows * 8U], curRows * 8U);
        SetFlag<HardEvent::MTE3_V>(oEvt);

        oSlot ^= 1U;
    }

    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    PipeBarrier<PIPE_MTE3>();
}
