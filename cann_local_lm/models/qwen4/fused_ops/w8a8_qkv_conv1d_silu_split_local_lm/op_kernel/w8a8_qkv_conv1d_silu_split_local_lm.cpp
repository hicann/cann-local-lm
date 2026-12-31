// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "w8a8_qkv_conv1d_silu_split_local_lm_tiling.h"
#include "w8a8_prefill_cube.h"

#if defined(__has_include) && __has_include("micro_api/kernel_micro_intf.h")
#include "micro_api/kernel_micro_intf.h"
#else
namespace AscendC {
namespace MicroAPI = AscendC::Reg;
}
#endif

namespace {
using namespace AscendC;
using namespace w8a8_prefill;
namespace Reg = AscendC::MicroAPI;

constexpr uint32_t kFlagFuseZ = 1U;
constexpr uint32_t kK = 2048U;
constexpr uint32_t kNQkv = 8192U;
constexpr uint32_t kNZ = 4096U;
constexpr uint32_t kHead = 128U;
constexpr uint32_t kQkHeads = 16U;
constexpr uint32_t kValueHeads = 32U;
constexpr uint32_t kQkvHeads = kNQkv / kHead;          // 64
constexpr uint32_t kZHeads = kNZ / kHead;              // 32
constexpr uint32_t kTotalPanels = kQkvHeads + kZHeads; // 96
constexpr uint32_t kChunk = 64U;
constexpr uint32_t kChunkTile = kChunk * kHead; // 8192
constexpr uint32_t kConvElems = kHead * 4U;     // 512 halfs = 1024 B
constexpr uint32_t kUbBudgetBytes = 118U * 1024U;

// Pipeline V2 Cube geometry (kSubK = kBankK = 256, 4-bank 128 KiB L1 weight ring, per-sub FIX->M overlap):
//   - Doubles L0A/L0B K-step (128 -> 256): halves Mmad/LoadData/SetFlag/WaitFlag scalar issue!
//   - 4-bank L1 weight ring (128 KiB) + seamless QKV->Z cross-matrix prefetch (0 cold ring stall!).
//   - Fused __simd_vf__ epilogues (0 __VEC_SCOPE__ inlined into Cube loop, 0 Conv->SiLU UB reload!).
constexpr uint32_t kPipeSubK = 256U;                      // 8 K-fractals (= kBankK)
constexpr uint32_t kPipeBBanks = 4U;                      // 4 x 32 KiB = 128 KiB L1 weight ring
constexpr uint32_t kPipeASubL0Bytes = kTileM * kPipeSubK; // 16 KiB (2 x 16 = 32 KiB <= 64 KiB L0A)
constexpr uint32_t kPipeBSubBytes = kPipeSubK * kTileN;   // 32 KiB (2 x 32 = 64 KiB <= 64 KiB L0B)
constexpr uint64_t kBankGmStepBytes = 256ULL * 2048ULL;   // 512 KiB per K-bank in 2048-chunked W8 layout

// Pipeline L1 budget: 512 KiB (A) + 128 KiB (4x32K B) + 96 KiB (96x1K scales)
//   + 64 KiB (filtersL1) + 24 KiB (biasesL1) + 64 KiB (historyL1) = 888 KiB <= 1024 KiB.
static_assert(512U * 1024U + kPipeBBanks * kBBankBytes + kTotalPanels * kHead * sizeof(uint64_t) +
                      kQkvHeads * kConvElems * sizeof(half) + (kNQkv + kNZ) * sizeof(half) +
                      kQkvHeads * kConvElems * sizeof(half) <=
                  1024U * 1024U,
              "W8a8QkvConv1dSiluSplit pipeline L1 overflow");
static_assert(2U * kPipeASubL0Bytes <= 64U * 1024U, "Pipeline L0A overflow");
static_assert(2U * kPipeBSubBytes <= 64U * 1024U, "Pipeline L0B overflow");
static_assert(kMaxSubs * kTileElems * sizeof(int32_t) <= 128U * 1024U, "Pipeline L0C overflow");
// Pipeline UB budget: 64 KiB (4x16K outUb) + 2 KiB (2x histUb) + 2 KiB (2x planes) + 2 KiB (2x stateTile)
//   + 1 KiB (filterTile) + 2 KiB (64x8 sums) + 1 KiB (x1ScaleF) + 1 KiB (2x x1ScaleH) + 0.5 KiB (2x biasUb)
//   = 75.5 KiB <= 118 KiB.
static_assert(kMaxSubs * kChunkTile * sizeof(half) + 7U * kConvElems * sizeof(half) + kChunk * 8U * sizeof(float) +
                      kMaxSubs * kChunk * sizeof(float) + 2U * kMaxSubs * kChunk * sizeof(half) +
                      2U * kHead * sizeof(half) <=
                  kUbBudgetBytes,
              "W8a8QkvConv1dSiluSplit pipeline UB overflow");

constexpr Reg::CastTrait kWidenEven{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::UNKNOWN};
constexpr Reg::CastTrait kWidenOdd{Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                   AscendC::RoundMode::UNKNOWN};
constexpr Reg::CastTrait kRoundEven{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                    AscendC::RoundMode::CAST_RINT};

// ==================== Self-Contained 0-ULP __simd_vf__ Epilogues (ZERO __VEC_SCOPE__!) ====================

// Transpose N consecutive [128, 4] half tiles -> [4, 128] half tiles in one VF_CALL.
__simd_vf__ inline void TransposeBatch128x4To4x128VF(__ubuf__ uint16_t* src, __ubuf__ uint16_t* dst, uint32_t count)
{
    auto maskH = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<int16_t> ar;
    Reg::RegTensor<uint16_t> idx;
    Reg::Arange<int16_t>(ar, int16_t(0));
    Reg::Muls(idx, reinterpret_cast<Reg::RegTensor<uint16_t>&>(ar), uint16_t(4), maskH);
    for (uint32_t i = 0U; i < count; ++i) {
        __ubuf__ uint16_t* s = src + i * kConvElems;
        __ubuf__ uint16_t* d = dst + i * kConvElems;
        Reg::RegTensor<uint16_t> t0;
        Reg::RegTensor<uint16_t> t1;
        Reg::RegTensor<uint16_t> t2;
        Reg::RegTensor<uint16_t> t3;
        Reg::Gather<uint16_t, uint16_t, uint16_t>(t0, s + 0U, idx, maskH);
        Reg::Gather<uint16_t, uint16_t, uint16_t>(t1, s + 1U, idx, maskH);
        Reg::Gather<uint16_t, uint16_t, uint16_t>(t2, s + 2U, idx, maskH);
        Reg::Gather<uint16_t, uint16_t, uint16_t>(t3, s + 3U, idx, maskH);
        Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM_B16>(d + 0U * kHead, t0, maskH);
        Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM_B16>(d + 1U * kHead, t1, maskH);
        Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM_B16>(d + 2U * kHead, t2, maskH);
        Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM_B16>(d + 3U * kHead, t3, maskH);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Transpose [4, 128] half -> [128, 4] half.
__simd_vf__ inline void Transpose4x128To128x4VF(__ubuf__ uint16_t* src, __ubuf__ uint16_t* dst)
{
    auto maskH = Reg::CreateMask<uint16_t>();
    auto maskS16 = Reg::CreateMask<int16_t>();
    Reg::RegTensor<int16_t> ar;
    Reg::RegTensor<int16_t> two;
    Reg::RegTensor<uint16_t> tap;
    Reg::RegTensor<uint16_t> ch;
    Reg::RegTensor<uint16_t> idx;
    Reg::RegTensor<uint16_t> out;
    Reg::RegTensor<uint16_t> three;
    Reg::Arange<int16_t>(ar, int16_t(0));
    auto& u = reinterpret_cast<Reg::RegTensor<uint16_t>&>(ar);
    Reg::Duplicate(three, uint16_t(3), maskH);
    Reg::Duplicate(two, int16_t(2), maskS16);
    Reg::And(tap, u, three, maskH);
    Reg::Muls(tap, tap, uint16_t(kHead), maskH);
    Reg::ShiftRight(ch, u, two, maskH);
    Reg::Add(idx, tap, ch, maskH);
    for (uint16_t c = 0U; c < static_cast<uint16_t>(kHead); c += 32U) {
        Reg::Gather<uint16_t, uint16_t, uint16_t>(out, src + c, idx, maskH);
        Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM_B16>(dst + c * 4U, out, maskH);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Fused 0-ULP V-head Epilogue: Scale+Bias + 4-tap Conv1D + In-Register SiLU (1 VF_CALL, 0 UB reload!).
__simd_vf__ inline void FusedProjConvSiluVF(__ubuf__ half* dst, __ubuf__ half* acc, __ubuf__ half* scaleH,
                                            __ubuf__ half* bias, __ubuf__ half* hist, __ubuf__ half* planes,
                                            uint32_t mAct)
{
    if (mAct == 0U) {
        return;
    }
    auto maskH = Reg::CreateMask<half>();
    const uint16_t rTotal = static_cast<uint16_t>(mAct);
    const uint16_t rQuadEnd = static_cast<uint16_t>(mAct & ~3U);

    Reg::RegTensor<half> bVec;
    Reg::RegTensor<half> w0;
    Reg::RegTensor<half> w1;
    Reg::RegTensor<half> w2;
    Reg::RegTensor<half> w3;
    Reg::RegTensor<half> minSiLU;
    Reg::RegTensor<half> oneH;
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(bVec, bias);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w0, planes + 0U * kHead);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w1, planes + 1U * kHead);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w2, planes + 2U * kHead);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w3, planes + 3U * kHead);
    Reg::Duplicate(minSiLU, static_cast<half>(-11.0f), maskH);
    Reg::Duplicate(oneH, static_cast<half>(1.0f), maskH);

    Reg::RegTensor<half> oldest;
    Reg::RegTensor<half> x0;
    Reg::RegTensor<half> x1;
    Reg::RegTensor<half> x2;
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x0, hist + 1U * kHead);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x1, hist + 2U * kHead);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x2, hist + 3U * kHead);
    oldest = x0;

    Reg::RegTensor<half> x3;
    Reg::RegTensor<half> x4;
    Reg::RegTensor<half> x5;
    Reg::RegTensor<half> x6;
    Reg::RegTensor<half> r0;
    Reg::RegTensor<half> r1;
    Reg::RegTensor<half> r2;
    Reg::RegTensor<half> r3;
    Reg::RegTensor<half> a0;
    Reg::RegTensor<half> a1;
    Reg::RegTensor<half> a2;
    Reg::RegTensor<half> a3;

    for (uint16_t r = 0U; r < rQuadEnd; r += 4U) {
        const uint32_t o0 = static_cast<uint32_t>(r + 0U) * kHead;
        const uint32_t o1 = static_cast<uint32_t>(r + 1U) * kHead;
        const uint32_t o2 = static_cast<uint32_t>(r + 2U) * kHead;
        const uint32_t o3 = static_cast<uint32_t>(r + 3U) * kHead;

        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x3, acc + o0);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x4, acc + o1);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x5, acc + o2);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x6, acc + o3);

        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(r0, scaleH + r + 0U);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(r1, scaleH + r + 1U);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(r2, scaleH + r + 2U);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(r3, scaleH + r + 3U);

        Reg::Mul(x3, x3, r0, maskH);
        Reg::Mul(x4, x4, r1, maskH);
        Reg::Mul(x5, x5, r2, maskH);
        Reg::Mul(x6, x6, r3, maskH);

        Reg::Add(x3, x3, bVec, maskH);
        Reg::Add(x4, x4, bVec, maskH);
        Reg::Add(x5, x5, bVec, maskH);
        Reg::Add(x6, x6, bVec, maskH);

        Reg::Mul(a0, x0, w0, maskH);
        Reg::Mul(a1, x1, w0, maskH);
        Reg::Mul(a2, x2, w0, maskH);
        Reg::Mul(a3, x3, w0, maskH);

        Reg::MulAddDst(a0, x1, w1, maskH);
        Reg::MulAddDst(a1, x2, w1, maskH);
        Reg::MulAddDst(a2, x3, w1, maskH);
        Reg::MulAddDst(a3, x4, w1, maskH);

        Reg::MulAddDst(a0, x2, w2, maskH);
        Reg::MulAddDst(a1, x3, w2, maskH);
        Reg::MulAddDst(a2, x4, w2, maskH);
        Reg::MulAddDst(a3, x5, w2, maskH);

        Reg::MulAddDst(a0, x3, w3, maskH);
        Reg::MulAddDst(a1, x4, w3, maskH);
        Reg::MulAddDst(a2, x5, w3, maskH);
        Reg::MulAddDst(a3, x6, w3, maskH);

        oldest = x3;
        x0 = x4;
        x1 = x5;
        x2 = x6;

        // In-register 0-ULP SiLU (reuses r0..r3 as temp buffers to keep reg pressure <= 23!).
        Reg::Max(a0, a0, minSiLU, maskH);
        Reg::Max(a1, a1, minSiLU, maskH);
        Reg::Max(a2, a2, minSiLU, maskH);
        Reg::Max(a3, a3, minSiLU, maskH);

        Reg::Neg(r0, a0, maskH);
        Reg::Neg(r1, a1, maskH);
        Reg::Neg(r2, a2, maskH);
        Reg::Neg(r3, a3, maskH);

        Reg::Exp(r0, r0, maskH);
        Reg::Exp(r1, r1, maskH);
        Reg::Exp(r2, r2, maskH);
        Reg::Exp(r3, r3, maskH);

        Reg::Add(r0, r0, oneH, maskH);
        Reg::Add(r1, r1, oneH, maskH);
        Reg::Add(r2, r2, oneH, maskH);
        Reg::Add(r3, r3, oneH, maskH);

        Reg::Div(a0, a0, r0, maskH);
        Reg::Div(a1, a1, r1, maskH);
        Reg::Div(a2, a2, r2, maskH);
        Reg::Div(a3, a3, r3, maskH);

        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dst + o0, a0, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dst + o1, a1, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dst + o2, a2, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dst + o3, a3, maskH);
    }

    for (uint16_t r = rQuadEnd; r < rTotal; ++r) {
        const uint32_t o0 = static_cast<uint32_t>(r) * kHead;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x3, acc + o0);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(r0, scaleH + r);
        Reg::Mul(x3, x3, r0, maskH);
        Reg::Add(x3, x3, bVec, maskH);

        Reg::Mul(a0, x0, w0, maskH);
        Reg::MulAddDst(a0, x1, w1, maskH);
        Reg::MulAddDst(a0, x2, w2, maskH);
        Reg::MulAddDst(a0, x3, w3, maskH);

        oldest = x0;
        x0 = x1;
        x1 = x2;
        x2 = x3;

        Reg::Max(a0, a0, minSiLU, maskH);
        Reg::Neg(r0, a0, maskH);
        Reg::Exp(r0, r0, maskH);
        Reg::Add(r0, r0, oneH, maskH);
        Reg::Div(a0, a0, r0, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dst + o0, a0, maskH);
    }

    Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 0U * kHead, oldest, maskH);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 1U * kHead, x0, maskH);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 2U * kHead, x1, maskH);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 3U * kHead, x2, maskH);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Fused 0-ULP Q/K-head Epilogue: Scale+Bias + 4-tap Conv1D + In-Reg SiLU + SumSq + 64-Row Single-Shot RmsNorm!
// Replaces FIVE __VEC_SCOPE__ launches with ONE VF_CALL + ZERO Conv->SiLU UB reload + 2x fewer Sqrt/Div!
__simd_vf__ inline void FusedProjConvSiluNormVF(__ubuf__ half* dst, __ubuf__ half* acc, __ubuf__ half* scaleH,
                                                __ubuf__ half* bias, __ubuf__ half* hist, __ubuf__ half* planes,
                                                __ubuf__ float* sc, uint32_t mAct, float qRmsEps)
{
    if (mAct == 0U) {
        return;
    }
    auto maskH = Reg::CreateMask<half>();
    auto maskF = Reg::CreateMask<float>();
    auto maskU16 = Reg::CreateMask<uint16_t>();
    auto mask1 = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    const uint16_t rTotal = static_cast<uint16_t>(mAct);
    const uint16_t rQuadEnd = static_cast<uint16_t>(mAct & ~3U);

    // Pass 1: Scale+Bias + 4-tap Conv1D + SiLU + FP32 SumSq across all mAct (<= 64) rows!
    {
        Reg::RegTensor<half> bVec;
        Reg::RegTensor<half> w0;
        Reg::RegTensor<half> w1;
        Reg::RegTensor<half> w2;
        Reg::RegTensor<half> w3;
        Reg::RegTensor<half> minSiLU;
        Reg::RegTensor<half> oneH;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(bVec, bias);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w0, planes + 0U * kHead);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w1, planes + 1U * kHead);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w2, planes + 2U * kHead);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w3, planes + 3U * kHead);
        Reg::Duplicate(minSiLU, static_cast<half>(-11.0f), maskH);
        Reg::Duplicate(oneH, static_cast<half>(1.0f), maskH);

        Reg::RegTensor<half> oldest;
        Reg::RegTensor<half> x0;
        Reg::RegTensor<half> x1;
        Reg::RegTensor<half> x2;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x0, hist + 1U * kHead);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x1, hist + 2U * kHead);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x2, hist + 3U * kHead);
        oldest = x0;

        Reg::RegTensor<half> x3;
        Reg::RegTensor<half> x4;
        Reg::RegTensor<half> x5;
        Reg::RegTensor<half> x6;
        Reg::RegTensor<half> r0;
        Reg::RegTensor<half> r1;
        Reg::RegTensor<half> r2;
        Reg::RegTensor<half> r3;
        Reg::RegTensor<half> a0;
        Reg::RegTensor<half> a1;
        Reg::RegTensor<half> a2;
        Reg::RegTensor<half> a3;

        for (uint16_t r = 0U; r < rQuadEnd; r += 4U) {
            const uint32_t o0 = static_cast<uint32_t>(r + 0U) * kHead;
            const uint32_t o1 = static_cast<uint32_t>(r + 1U) * kHead;
            const uint32_t o2 = static_cast<uint32_t>(r + 2U) * kHead;
            const uint32_t o3 = static_cast<uint32_t>(r + 3U) * kHead;

            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x3, acc + o0);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x4, acc + o1);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x5, acc + o2);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x6, acc + o3);

            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(r0, scaleH + r + 0U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(r1, scaleH + r + 1U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(r2, scaleH + r + 2U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(r3, scaleH + r + 3U);

            Reg::Mul(x3, x3, r0, maskH);
            Reg::Mul(x4, x4, r1, maskH);
            Reg::Mul(x5, x5, r2, maskH);
            Reg::Mul(x6, x6, r3, maskH);

            Reg::Add(x3, x3, bVec, maskH);
            Reg::Add(x4, x4, bVec, maskH);
            Reg::Add(x5, x5, bVec, maskH);
            Reg::Add(x6, x6, bVec, maskH);

            Reg::Mul(a0, x0, w0, maskH);
            Reg::Mul(a1, x1, w0, maskH);
            Reg::Mul(a2, x2, w0, maskH);
            Reg::Mul(a3, x3, w0, maskH);

            Reg::MulAddDst(a0, x1, w1, maskH);
            Reg::MulAddDst(a1, x2, w1, maskH);
            Reg::MulAddDst(a2, x3, w1, maskH);
            Reg::MulAddDst(a3, x4, w1, maskH);

            Reg::MulAddDst(a0, x2, w2, maskH);
            Reg::MulAddDst(a1, x3, w2, maskH);
            Reg::MulAddDst(a2, x4, w2, maskH);
            Reg::MulAddDst(a3, x5, w2, maskH);

            Reg::MulAddDst(a0, x3, w3, maskH);
            Reg::MulAddDst(a1, x4, w3, maskH);
            Reg::MulAddDst(a2, x5, w3, maskH);
            Reg::MulAddDst(a3, x6, w3, maskH);

            oldest = x3;
            x0 = x4;
            x1 = x5;
            x2 = x6;

            Reg::Max(a0, a0, minSiLU, maskH);
            Reg::Max(a1, a1, minSiLU, maskH);
            Reg::Max(a2, a2, minSiLU, maskH);
            Reg::Max(a3, a3, minSiLU, maskH);

            Reg::Neg(r0, a0, maskH);
            Reg::Neg(r1, a1, maskH);
            Reg::Neg(r2, a2, maskH);
            Reg::Neg(r3, a3, maskH);

            Reg::Exp(r0, r0, maskH);
            Reg::Exp(r1, r1, maskH);
            Reg::Exp(r2, r2, maskH);
            Reg::Exp(r3, r3, maskH);

            Reg::Add(r0, r0, oneH, maskH);
            Reg::Add(r1, r1, oneH, maskH);
            Reg::Add(r2, r2, oneH, maskH);
            Reg::Add(r3, r3, oneH, maskH);

            Reg::Div(a0, a0, r0, maskH);
            Reg::Div(a1, a1, r1, maskH);
            Reg::Div(a2, a2, r2, maskH);
            Reg::Div(a3, a3, r3, maskH);

            Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dst + o0, a0, maskH);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dst + o1, a1, maskH);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dst + o2, a2, maskH);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dst + o3, a3, maskH);

            Reg::RegTensor<float> lo0;
            Reg::RegTensor<float> hi0;
            Reg::RegTensor<float> lo1;
            Reg::RegTensor<float> hi1;
            Reg::Cast<float, half, kWidenEven>(lo0, a0, maskH);
            Reg::Cast<float, half, kWidenOdd>(hi0, a0, maskH);
            Reg::Cast<float, half, kWidenEven>(lo1, a1, maskH);
            Reg::Cast<float, half, kWidenOdd>(hi1, a1, maskH);
            Reg::Mul(lo0, lo0, lo0, maskF);
            Reg::Mul(hi0, hi0, hi0, maskF);
            Reg::Mul(lo1, lo1, lo1, maskF);
            Reg::Mul(hi1, hi1, hi1, maskF);
            Reg::Add(lo0, lo0, hi0, maskF);
            Reg::Add(lo1, lo1, hi1, maskF);
            Reg::ReduceSum<float, float>(lo0, lo0, maskF);
            Reg::ReduceSum<float, float>(lo1, lo1, maskF);

            __ubuf__ float* scBase = sc + static_cast<uint32_t>(r) * 8U;
            Reg::StoreAlign<float>(scBase + 0U, lo0, mask1);
            Reg::StoreAlign<float>(scBase + 8U, lo1, mask1);

            Reg::Cast<float, half, kWidenEven>(lo0, a2, maskH);
            Reg::Cast<float, half, kWidenOdd>(hi0, a2, maskH);
            Reg::Cast<float, half, kWidenEven>(lo1, a3, maskH);
            Reg::Cast<float, half, kWidenOdd>(hi1, a3, maskH);
            Reg::Mul(lo0, lo0, lo0, maskF);
            Reg::Mul(hi0, hi0, hi0, maskF);
            Reg::Mul(lo1, lo1, lo1, maskF);
            Reg::Mul(hi1, hi1, hi1, maskF);
            Reg::Add(lo0, lo0, hi0, maskF);
            Reg::Add(lo1, lo1, hi1, maskF);
            Reg::ReduceSum<float, float>(lo0, lo0, maskF);
            Reg::ReduceSum<float, float>(lo1, lo1, maskF);
            Reg::StoreAlign<float>(scBase + 16U, lo0, mask1);
            Reg::StoreAlign<float>(scBase + 24U, lo1, mask1);
        }

        for (uint16_t r = rQuadEnd; r < rTotal; ++r) {
            const uint32_t o0 = static_cast<uint32_t>(r) * kHead;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x3, acc + o0);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(r0, scaleH + r);
            Reg::Mul(x3, x3, r0, maskH);
            Reg::Add(x3, x3, bVec, maskH);

            Reg::Mul(a0, x0, w0, maskH);
            Reg::MulAddDst(a0, x1, w1, maskH);
            Reg::MulAddDst(a0, x2, w2, maskH);
            Reg::MulAddDst(a0, x3, w3, maskH);

            oldest = x0;
            x0 = x1;
            x1 = x2;
            x2 = x3;

            Reg::Max(a0, a0, minSiLU, maskH);
            Reg::Neg(r0, a0, maskH);
            Reg::Exp(r0, r0, maskH);
            Reg::Add(r0, r0, oneH, maskH);
            Reg::Div(a0, a0, r0, maskH);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dst + o0, a0, maskH);

            Reg::RegTensor<float> lo0;
            Reg::RegTensor<float> hi0;
            Reg::Cast<float, half, kWidenEven>(lo0, a0, maskH);
            Reg::Cast<float, half, kWidenOdd>(hi0, a0, maskH);
            Reg::Mul(lo0, lo0, lo0, maskF);
            Reg::Mul(hi0, hi0, hi0, maskF);
            Reg::Add(lo0, lo0, hi0, maskF);
            Reg::ReduceSum<float, float>(lo0, lo0, maskF);
            Reg::StoreAlign<float>(sc + static_cast<uint32_t>(r) * 8U, lo0, mask1);
        }

        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 0U * kHead, oldest, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 1U * kHead, x0, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 2U * kHead, x1, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 3U * kHead, x2, maskH);
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // Pass 2: Single-shot 64-lane RmsNorm inverse + in-register Gather scale-back!
    {
        uint32_t cnt32 = mAct;
        auto maskB = Reg::UpdateMask<float>(cnt32);

        Reg::RegTensor<int32_t> ar32;
        Reg::RegTensor<uint32_t> idxStr8;
        Reg::Arange<int32_t>(ar32, int32_t(0));
        Reg::Muls(idxStr8, reinterpret_cast<Reg::RegTensor<uint32_t>&>(ar32), uint32_t(8), maskF);

        Reg::RegTensor<float> sums;
        Reg::RegTensor<float> root;
        Reg::RegTensor<float> inv;
        Reg::RegTensor<float> oneF;
        Reg::RegTensor<float> zeroF;
        Reg::MaskReg isInf;
        Reg::Duplicate(oneF, 1.0f, maskB);
        Reg::Duplicate(zeroF, 0.0f, maskB);

        Reg::Gather<float, float, uint32_t>(sums, sc, idxStr8, maskB);
        Reg::Muls(sums, sums, 1.0f / 128.0f, maskB);
        Reg::Adds(sums, sums, qRmsEps, maskB);
        Reg::Sqrt(root, sums, maskB);
        Reg::Div(inv, oneF, root, maskB);
        Reg::CompareScalar<float, AscendC::CMPMODE::EQ>(isInf, sums, __builtin_inff(), maskB);
        Reg::Select(inv, zeroF, inv, isInf);

        Reg::RegTensor<half> invH64;
        Reg::Cast<half, float, kRoundEven>(invH64, inv, maskB);

        Reg::RegTensor<uint16_t> eightU16;
        Reg::RegTensor<uint16_t> twoU16;
        Reg::RegTensor<uint16_t> idx0;
        Reg::RegTensor<uint16_t> idx1;
        Reg::RegTensor<uint16_t> idx2;
        Reg::RegTensor<uint16_t> idx3;
        Reg::Duplicate(eightU16, uint16_t(8), maskU16);
        Reg::Duplicate(twoU16, uint16_t(2), maskU16);
        Reg::Duplicate(idx0, uint16_t(0), maskU16);
        Reg::Duplicate(idx1, uint16_t(2), maskU16);
        Reg::Duplicate(idx2, uint16_t(4), maskU16);
        Reg::Duplicate(idx3, uint16_t(6), maskU16);

        Reg::RegTensor<half> a0;
        Reg::RegTensor<half> a1;
        Reg::RegTensor<half> a2;
        Reg::RegTensor<half> a3;
        Reg::RegTensor<half> t0;
        Reg::RegTensor<half> t1;
        Reg::RegTensor<half> t2;
        Reg::RegTensor<half> t3;

        for (uint16_t r = 0U; r < rQuadEnd; r += 4U) {
            __ubuf__ half* p0 = dst + static_cast<uint32_t>(r + 0U) * kHead;
            __ubuf__ half* p1 = dst + static_cast<uint32_t>(r + 1U) * kHead;
            __ubuf__ half* p2 = dst + static_cast<uint32_t>(r + 2U) * kHead;
            __ubuf__ half* p3 = dst + static_cast<uint32_t>(r + 3U) * kHead;

            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a0, p0);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a1, p1);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a2, p2);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a3, p3);

            Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(t0),
                                            reinterpret_cast<Reg::RegTensor<uint16_t>&>(invH64), idx0);
            Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(t1),
                                            reinterpret_cast<Reg::RegTensor<uint16_t>&>(invH64), idx1);
            Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(t2),
                                            reinterpret_cast<Reg::RegTensor<uint16_t>&>(invH64), idx2);
            Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(t3),
                                            reinterpret_cast<Reg::RegTensor<uint16_t>&>(invH64), idx3);

            Reg::Add(idx0, idx0, eightU16, maskU16);
            Reg::Add(idx1, idx1, eightU16, maskU16);
            Reg::Add(idx2, idx2, eightU16, maskU16);
            Reg::Add(idx3, idx3, eightU16, maskU16);

            Reg::Mul(a0, a0, t0, maskH);
            Reg::Mul(a1, a1, t1, maskH);
            Reg::Mul(a2, a2, t2, maskH);
            Reg::Mul(a3, a3, t3, maskH);

            Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(p0, a0, maskH);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(p1, a1, maskH);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(p2, a2, maskH);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(p3, a3, maskH);
        }

        for (uint16_t r = rQuadEnd; r < rTotal; ++r) {
            __ubuf__ half* p0 = dst + static_cast<uint32_t>(r) * kHead;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a0, p0);
            Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(t0),
                                            reinterpret_cast<Reg::RegTensor<uint16_t>&>(invH64), idx0);
            Reg::Add(idx0, idx0, twoU16, maskU16);
            Reg::Mul(a0, a0, t0, maskH);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(p0, a0, maskH);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

struct Weight {
    GM_ADDR packed;
    GM_ADDR bias;
    GM_ADDR scale;
};

// High-efficiency Pipeline Cube Engine for W8A8 QKV+Z (kSubK=256, 4-bank L1 ring, per-sub FIX->M overlap).
class QkvPipeCube {
public:
    __aicore__ inline void Init(GM_ADDR xAddr, GM_ADDR xScaleAddr)
    {
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(xAddr));
        xScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xScaleAddr));

        aL1_ = l1_.Alloc<TPosition::A1, int8_t>(512U * 1024U);
        bL1_ = l1_.Alloc<TPosition::B1, int8_t>(kPipeBBanks * kBBankBytes);
        scaleL1_ = l1_.Alloc<TPosition::A1, uint64_t>(kTotalPanels * kTileN);

        aL0_ = l0a_.Alloc<TPosition::A2, int8_t>(2U * kPipeASubL0Bytes);
        bL0_ = l0b_.Alloc<TPosition::B2, int8_t>(2U * kPipeBSubBytes);
        cL0_ = l0c_.Alloc<TPosition::CO1, int32_t>(kMaxSubs * kTileElems);

        set_loop3_para(1ULL);
        fbuf_ = AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, kTileN);
        fpcSlot0_ = (reinterpret_cast<uint64_t>(fbuf_) >> 7U) << 8U;
        set_fpc(fpcSlot0_);
        PipeBarrier<PIPE_FIX>();
    }

    __aicore__ inline void Deinit()
    {
        for (uint32_t s = 0U; s < kMaxSubs; ++s) {
            if (cL0FixBusy_[s]) {
                Wait03<PIPE_FIX, PIPE_M>(s);
                cL0FixBusy_[s] = false;
            }
        }
        if (fbuf_ != nullptr) {
            AscendCUtils::FreeTemporaryFbBuffer<uint64_t>(fbuf_);
            fbuf_ = nullptr;
        }
    }

    __aicore__ inline LocalTensor<half> AllocateMeta(uint32_t elements)
    {
        return l1_.Alloc<TPosition::A1, half>(elements);
    }

    __aicore__ inline void SetWeights(const Weight& qkv, const Weight& z)
    {
        qkvWGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(qkv.packed));
        qkvBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qkv.bias));
        qkvScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(qkv.scale));
        zWGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(z.packed));
        zBiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z.bias));
        zScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(z.scale));
    }

    __aicore__ inline void CacheScalesAndBiases(const LocalTensor<half>& biasesL1)
    {
        constexpr uint32_t batch = 512U;
        for (uint32_t i = 0U; i < kNQkv; i += batch) {
            DataCopy(scaleL1_[i], qkvScaleGm_[i], batch);
            DataCopy(biasesL1[i], qkvBiasGm_[i], batch);
        }
        for (uint32_t i = 0U; i < kNZ; i += batch) {
            DataCopy(scaleL1_[kNQkv + i], zScaleGm_[i], batch);
            DataCopy(biasesL1[kNQkv + i], zBiasGm_[i], batch);
        }
    }

    __aicore__ inline uint32_t ActiveSubs() const { return activeSubs_; }
    __aicore__ inline uint32_t SubRows(uint32_t s) const { return subRows_[s]; }

    __aicore__ inline void IssueSuperA(uint32_t m0, uint32_t superCount, const LocalTensor<float>& x1ScaleF,
                                       bool waitPrevScale)
    {
        activeSubs_ = (superCount + kTileM - 1U) / kTileM;
        if (activeSubs_ > kMaxSubs) {
            activeSubs_ = kMaxSubs;
        }
        if (waitPrevScale) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        }
        const DataCopyExtParams scCopy{1U, static_cast<uint32_t>(superCount * sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(x1ScaleF, xScaleGm_[m0], scCopy, DataCopyPadExtParams<float>());
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
        constexpr uint32_t subABytes = kTileM * kK;
        for (uint32_t s = 0U; s < activeSubs_; ++s) {
            const uint32_t rem = superCount - s * kTileM;
            const uint32_t rows = (rem < kTileM) ? rem : kTileM;
            subRows_[s] = rows;
            subPadded_[s] = ((rows + kFracM - 1U) / kFracM) * kFracM;
            Nd2NzParams pack{};
            pack.ndNum = 1U;
            pack.nValue = static_cast<uint16_t>(rows);
            pack.dValue = static_cast<uint16_t>(kK);
            pack.srcDValue = static_cast<uint16_t>(kK);
            pack.dstNzC0Stride = static_cast<uint16_t>(kTileM);
            pack.dstNzNStride = 1U;
            DataCopy(aL1_[s * subABytes], xGm_[static_cast<uint64_t>(m0 + s * kTileM) * kK], pack);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    }

    __aicore__ inline void FinishSuperA(uint32_t superCount, const LocalTensor<float>& x1ScaleF,
                                        const LocalTensor<half>& x1ScaleH)
    {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        Cast(x1ScaleH, x1ScaleF, RoundMode::CAST_RINT, superCount);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        PipeBarrier<PIPE_V>();
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    }

    __aicore__ inline void PrimeQkvPanel0Ring()
    {
        ringSlot_ = 0U;
        const DataCopyParams wCopy{8U, 128U, 1920U, 0U};
        for (uint32_t b = 0U; b < kPipeBBanks; ++b) {
            DataCopy(bL1_[b * kBBankBytes], qkvWGm_[static_cast<uint64_t>(b) * kBankGmStepBytes], wCopy);
            Set03<PIPE_MTE2, PIPE_MTE1>(b);
        }
    }

    static __aicore__ inline uint64_t PanelBaseOffset(uint32_t n0)
    {
        const uint32_t chunkIdx = n0 >> 11U;  // n0 / 2048
        const uint32_t chunkOff = n0 & 2047U; // n0 % 2048
        return static_cast<uint64_t>(chunkIdx) * (2048ULL * kK) + static_cast<uint64_t>(chunkOff) * kFracK;
    }

    // Unified 96-panel streaming Cube (panels 0..63 QKV, panels 64..95 Z) with seamless QKV->Z prefetch,
    // kSubK = 256 (2x fewer Mmad/LoadData/Flag ops), and per-sub FIX->M overlap (0 L0C drain bubble!).
    template <class Stepper>
    __aicore__ inline void ComputePanelStream(uint32_t panel, bool hasNext, Stepper& stepper)
    {
        constexpr uint32_t kTotalBanks = kK / kBankK; // 8
        constexpr uint32_t kSubABytes = kTileM * kK;  // 128 KiB
        const bool curIsZ = (panel >= kQkvHeads);
        const uint32_t curN0 = curIsZ ? ((panel - kQkvHeads) * kHead) : (panel * kHead);
        const uint64_t curBase = PanelBaseOffset(curN0);
        GlobalTensor<int8_t>& curW = curIsZ ? zWGm_ : qkvWGm_;

        const uint32_t nextPanel = panel + 1U;
        const bool nextIsZ = (nextPanel >= kQkvHeads);
        const uint32_t nextN0 = nextIsZ ? ((nextPanel - kQkvHeads) * kHead) : (nextPanel * kHead);
        const uint64_t nextBase = hasNext ? PanelBaseOffset(nextN0) : 0ULL;
        GlobalTensor<int8_t>& nextW = nextIsZ ? zWGm_ : qkvWGm_;

        const DataCopyParams wCopy{8U, 128U, 1920U, 0U};

        LoadData2DParams loadA{};
        loadA.repeatTimes = static_cast<uint8_t>(kPipeSubK / kFracK); // 8
        loadA.srcStride = static_cast<uint16_t>(kTileM / kFracM);     // 4

        LoadData2DParams loadB{};
        loadB.repeatTimes = static_cast<uint8_t>(kPipeBSubBytes / kFracBytes); // 64 (full 32 KiB bank!)
        loadB.srcStride = 1U;

        MmadParams mul{};
        mul.n = kTileN;
        mul.k = kPipeSubK;

        uint32_t aPing = 0U;
        uint32_t bPing = 0U;
        bool aBusy[2] = {false, false};
        bool bBusy[2] = {false, false};

        for (uint32_t bankIdx = 0U; bankIdx < kTotalBanks; ++bankIdx) {
            const uint32_t slot = ringSlot_;
            stepper.Step(bankIdx);
            Wait03<PIPE_MTE2, PIPE_MTE1>(slot);

            if (bBusy[bPing]) {
                Wait23<PIPE_M, PIPE_MTE1>(bPing);
                bBusy[bPing] = false;
            }
            LoadData(bL0_[bPing * kPipeBSubBytes], bL1_[slot * kBBankBytes], loadB);
            Set23<PIPE_MTE1, PIPE_M>(bPing);

            // Immediately recycle bL1[slot] for bankIdx + 4 (wrapping seamlessly across QKV->Z!).
            if (bankIdx + kPipeBBanks < kTotalBanks) {
                Set03<PIPE_MTE1, PIPE_MTE2>(slot);
                Wait03<PIPE_MTE1, PIPE_MTE2>(slot);
                DataCopy(bL1_[slot * kBBankBytes],
                         curW[curBase + static_cast<uint64_t>(bankIdx + kPipeBBanks) * kBankGmStepBytes], wCopy);
                Set03<PIPE_MTE2, PIPE_MTE1>(slot);
            } else if (hasNext) {
                const uint64_t nextBank = static_cast<uint64_t>(bankIdx + kPipeBBanks - kTotalBanks);
                Set03<PIPE_MTE1, PIPE_MTE2>(slot);
                Wait03<PIPE_MTE1, PIPE_MTE2>(slot);
                DataCopy(bL1_[slot * kBBankBytes], nextW[nextBase + nextBank * kBankGmStepBytes], wCopy);
                Set03<PIPE_MTE2, PIPE_MTE1>(slot);
            }

            Wait23<PIPE_MTE1, PIPE_M>(bPing);
            mul.cmatrixInitVal = (bankIdx == 0U);
            const uint32_t k1Base = bankIdx * (kBankK * kTileM);

            for (uint32_t s = 0U; s < activeSubs_; ++s) {
                if (aBusy[aPing]) {
                    Wait01<PIPE_M, PIPE_MTE1>(aPing);
                    aBusy[aPing] = false;
                }
                const uint32_t aBase = s * kSubABytes + k1Base;
                const uint32_t pRows = subPadded_[s];
                const uint32_t aL0Base = aPing * kPipeASubL0Bytes;
                for (uint32_t m = 0U; m < pRows; m += kFracM) {
                    LoadData(aL0_[aL0Base + m * kPipeSubK], aL1_[aBase + m * kFracK], loadA);
                }
                Set01<PIPE_MTE1, PIPE_M>(aPing);
                Wait01<PIPE_MTE1, PIPE_M>(aPing);

                if ((bankIdx == 0U) && cL0FixBusy_[s]) {
                    Wait03<PIPE_FIX, PIPE_M>(s);
                    cL0FixBusy_[s] = false;
                }
                mul.m = static_cast<uint16_t>(pRows);
                Mmad(cL0_[s * kTileElems], aL0_[aL0Base], bL0_[bPing * kPipeBSubBytes], mul);
                if ((activeSubs_ == 1U) || (pRows == kFracM)) {
                    PipeBarrier<PIPE_M>();
                }
                Set01<PIPE_M, PIPE_MTE1>(aPing);
                aBusy[aPing] = true;
                aPing ^= 1U;
            }
            Set23<PIPE_M, PIPE_MTE1>(bPing);
            bBusy[bPing] = true;
            bPing ^= 1U;
            ringSlot_ = (slot + 1U) & (kPipeBBanks - 1U);
        }

        if (aBusy[0]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        }
        if (aBusy[1]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        }
        if (bBusy[0]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        }
        if (bBusy[1]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        }
    }

    __aicore__ inline void LoadFbufScale(uint32_t panelIdx)
    {
        constexpr uint16_t kFbufBursts = static_cast<uint16_t>((kTileN * sizeof(uint64_t)) / 128U);
        auto* fSrc = reinterpret_cast<__cbuf__ uint64_t*>(scaleL1_[panelIdx * kTileN].GetPhyAddr());
        PipeBarrier<PIPE_FIX>();
        copy_cbuf_to_fbuf(fbuf_, fSrc, 1U, kFbufBursts, 0U, 0U);
        PipeBarrier<PIPE_FIX>();
        set_fpc(fpcSlot0_);
    }

    __aicore__ inline void FixpipeSubToUb(const LocalTensor<half>& dstUb, uint32_t s)
    {
        constexpr uint64_t kL0CToUbModeDeqNd = static_cast<uint64_t>(0x800U) |
                                               (static_cast<uint64_t>(QuantMode_t::VDEQF16) << 2U);
        auto* dstPtr = reinterpret_cast<__ubuf__ half*>(dstUb.GetPhyAddr());
        auto* cPtr = reinterpret_cast<__cc__ int32_t*>(cL0_[s * kTileElems].GetPhyAddr());
        const uint64_t geom = (static_cast<uint64_t>(kTileN) << 32U) | (static_cast<uint64_t>(subRows_[s]) << 16U) |
                              (static_cast<uint64_t>(kTileN) << 4U);
        const uint64_t conv = (kL0CToUbModeDeqNd << 32U) | static_cast<uint64_t>(subPadded_[s]);
        copy_matrix_cc_to_ub(dstPtr, cPtr, geom, conv);
        Set03<PIPE_FIX, PIPE_M>(s);
        cL0FixBusy_[s] = true;
    }

private:
    LocalMemAllocator<Hardware::L1> l1_;
    LocalMemAllocator<Hardware::L0A> l0a_;
    LocalMemAllocator<Hardware::L0B> l0b_;
    LocalMemAllocator<Hardware::L0C> l0c_;

    GlobalTensor<int8_t> xGm_;
    GlobalTensor<float> xScaleGm_;
    GlobalTensor<int8_t> qkvWGm_;
    GlobalTensor<half> qkvBiasGm_;
    GlobalTensor<uint64_t> qkvScaleGm_;
    GlobalTensor<int8_t> zWGm_;
    GlobalTensor<half> zBiasGm_;
    GlobalTensor<uint64_t> zScaleGm_;

    LocalTensor<int8_t> aL1_;
    LocalTensor<int8_t> bL1_;
    LocalTensor<uint64_t> scaleL1_;
    LocalTensor<int8_t> aL0_;
    LocalTensor<int8_t> bL0_;
    LocalTensor<int32_t> cL0_;

    __fbuf__ uint64_t* fbuf_ = nullptr;
    uint64_t fpcSlot0_ = 0ULL;
    uint32_t ringSlot_ = 0U;
    uint32_t activeSubs_ = 0U;
    uint32_t subRows_[kMaxSubs] = {0U, 0U, 0U, 0U};
    uint32_t subPadded_[kMaxSubs] = {0U, 0U, 0U, 0U};
    bool cL0FixBusy_[kMaxSubs] = {false, false, false, false};
};

class PrefillQkvConv {
public:
    __aicore__ inline void Init(const W8a8QkvConvSiluSplitTiling& plan, GM_ADDR x, GM_ADDR xScale, GM_ADDR state,
                                GM_ADDR filter, GM_ADDR nextState, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR z)
    {
        plan_ = plan;
        const bool pipeline = (plan.flags & kQkvPipeline) != 0U;
        if (pipeline) {
            pipeCube_.Init(x, xScale);
            filtersL1_ = pipeCube_.AllocateMeta(kQkvHeads * kConvElems);
            biasesL1_ = pipeCube_.AllocateMeta(kNQkv + kNZ);
            historyL1_ = pipeCube_.AllocateMeta(kQkvHeads * kConvElems);
            outUb_ = ub_.Alloc<half>(kMaxSubs * kChunkTile);
            histUb_ = ub_.Alloc<half>(2U * kConvElems);
            planes_ = ub_.Alloc<half>(2U * kConvElems);
            stateTile_ = ub_.Alloc<half>(2U * kConvElems);
            filterTile_ = ub_.Alloc<half>(kConvElems);
            sums_ = ub_.Alloc<float>(kChunk * 8U);
            x1ScaleF_ = ub_.Alloc<float>(kMaxSubs * kChunk);
            x1ScaleH_ = ub_.Alloc<half>(2U * kMaxSubs * kChunk);
            biasUb_ = ub_.Alloc<half>(2U * kHead);
        } else {
            cube_.Init(x, xScale, kK);
            const uint32_t headsPerCore = (kQkvHeads + plan.coreNum - 1U) / plan.coreNum;
            history_ = ub_.Alloc<half>(headsPerCore * kConvElems);
            stateTile_ = ub_.Alloc<half>(kConvElems);
            filterTile_ = ub_.Alloc<half>(kConvElems);
            planes_ = ub_.Alloc<half>(kConvElems);
            sums_ = ub_.Alloc<float>(kChunk * 8U);
            x1ScaleF_ = ub_.Alloc<float>(kMaxSubs * kChunk);
            x1ScaleH_ = ub_.Alloc<half>(kMaxSubs * kChunk);
            biasUb_ = ub_.Alloc<half>(2U * kHead);
            dotUb_ = ub_.Alloc<half>(kChunkTile);
            outUb_ = ub_.Alloc<half>(kChunkTile);
        }

        state_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(state), kQkvHeads * kConvElems);
        filter_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(filter), kQkvHeads * kConvElems);
        nextState_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(nextState), kQkvHeads * kConvElems);
        q_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q), static_cast<uint64_t>(plan.m) * kQkHeads * kHead);
        k_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k), static_cast<uint64_t>(plan.m) * kQkHeads * kHead);
        v_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v), static_cast<uint64_t>(plan.m) * kValueHeads * kHead);
        if ((plan.flags & kFlagFuseZ) != 0U) {
            z_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(z), static_cast<uint64_t>(plan.m) * kNZ);
        }
    }

    __aicore__ inline void Process(const Weight& qkv, const Weight& z, uint32_t liveRows)
    {
        const uint32_t superM = cube_.SuperRows();
        uint32_t metaPing = 0U;

        for (uint32_t m0 = 0U; m0 < liveRows; m0 += superM) {
            const uint32_t rem = liveRows - m0;
            const uint32_t superCount = (rem < superM) ? rem : superM;
            cube_.LoadSuperA(m0, superCount, x1ScaleF_, x1ScaleH_);
            const uint32_t activeSubs = cube_.ActiveSubs();

            cube_.SetWeight(qkv.packed, qkv.bias, qkv.scale, kNQkv);
            for (uint32_t head = GetBlockIdx(); head < kQkvHeads; head += plan_.coreNum) {
                const uint32_t n0 = head * kHead;
                const uint32_t convOff = head * kConvElems;
                auto history = history_[(head / plan_.coreNum) * kConvElems];
                auto biasSlot = biasUb_[metaPing * kHead];

                set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);
                wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                cube_.LoadPanelMeta(n0, metaPing, biasSlot);
                DataCopy(filterTile_, filter_[convOff], kConvElems);
                if (m0 == 0U) {
                    DataCopy(stateTile_, state_[convOff], kConvElems);
                }
                set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID4);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

                cube_.ComputePanel(n0);

                set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID4);
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

                VF_CALL<TransposeBatch128x4To4x128VF>(reinterpret_cast<__ubuf__ uint16_t*>(filterTile_.GetPhyAddr()),
                                                      reinterpret_cast<__ubuf__ uint16_t*>(planes_.GetPhyAddr()), 1U);
                if (m0 == 0U) {
                    VF_CALL<TransposeBatch128x4To4x128VF>(reinterpret_cast<__ubuf__ uint16_t*>(stateTile_.GetPhyAddr()),
                                                          reinterpret_cast<__ubuf__ uint16_t*>(history.GetPhyAddr()),
                                                          1U);
                }

                for (uint32_t s = 0U; s < activeSubs; ++s) {
                    const uint32_t row = m0 + s * kChunk;
                    const uint32_t rows = cube_.SubRows(s);
                    const bool isLast = (row + rows == liveRows);

                    cube_.FixpipeSubToL1(s, metaPing, 0U);
                    set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID4);
                    wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID4);
                    set_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
                    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
                    cube_.CopyL1ToUb(dotUb_, 0U, rows);
                    set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID4);
                    set_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);
                    wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);

                    auto* outPtr = reinterpret_cast<__ubuf__ half*>(outUb_.GetPhyAddr());
                    auto* dotPtr = reinterpret_cast<__ubuf__ half*>(dotUb_.GetPhyAddr());
                    auto* scPtr = reinterpret_cast<__ubuf__ half*>(x1ScaleH_[s * kChunk].GetPhyAddr());
                    auto* bPtr = reinterpret_cast<__ubuf__ half*>(biasSlot.GetPhyAddr());
                    auto* hPtr = reinterpret_cast<__ubuf__ half*>(history.GetPhyAddr());
                    auto* pPtr = reinterpret_cast<__ubuf__ half*>(planes_.GetPhyAddr());
                    if ((plan_.norm_qk != 0U) && (head < 2U * kQkHeads)) {
                        VF_CALL<FusedProjConvSiluNormVF>(outPtr, dotPtr, scPtr, bPtr, hPtr, pPtr,
                                                         reinterpret_cast<__ubuf__ float*>(sums_.GetPhyAddr()), rows,
                                                         plan_.q_rms_eps);
                    } else {
                        VF_CALL<FusedProjConvSiluVF>(outPtr, dotPtr, scPtr, bPtr, hPtr, pPtr, rows);
                    }
                    if (isLast) {
                        VF_CALL<Transpose4x128To128x4VF>(reinterpret_cast<__ubuf__ uint16_t*>(history.GetPhyAddr()),
                                                         reinterpret_cast<__ubuf__ uint16_t*>(stateTile_.GetPhyAddr()));
                    }
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                    StoreHead(outUb_, row, rows, head);
                    if (isLast) {
                        DataCopy(nextState_[convOff], stateTile_, kConvElems);
                    }
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                    wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID4);
                }

                set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                metaPing ^= 1U;
            }

            if ((plan_.flags & kFlagFuseZ) != 0U) {
                cube_.SetWeight(z.packed, z.bias, z.scale, kNZ);
                constexpr uint16_t kBlock = 16U;
                const uint16_t zDstGap = static_cast<uint16_t>((kNZ - kHead) / kBlock);

                for (uint32_t col = GetBlockIdx() * kHead; col < kNZ; col += plan_.coreNum * kHead) {
                    auto biasSlot = biasUb_[metaPing * kHead];
                    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);
                    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);
                    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
                    cube_.LoadPanelMeta(col, metaPing, biasSlot);
                    set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID4);
                    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

                    cube_.ComputePanel(col);

                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                    wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID4);
                    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

                    for (uint32_t s = 0U; s < activeSubs; ++s) {
                        const uint32_t row = m0 + s * kChunk;
                        const uint32_t rows = cube_.SubRows(s);

                        cube_.FixpipeSubToL1(s, metaPing, 0U);
                        set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID4);
                        wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID4);
                        set_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
                        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
                        cube_.CopyL1ToUb(dotUb_, 0U, rows);
                        set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID4);
                        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);
                        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);

                        auto* dotPtr = reinterpret_cast<__ubuf__ half*>(dotUb_.GetPhyAddr());
                        auto* outPtr = reinterpret_cast<__ubuf__ half*>(outUb_.GetPhyAddr());
                        auto* scPtr = reinterpret_cast<__ubuf__ half*>(x1ScaleH_[s * kChunk].GetPhyAddr());
                        auto* bPtr = reinterpret_cast<__ubuf__ half*>(biasSlot.GetPhyAddr());
                        VF_CALL<EpilogueN128VF>(outPtr, dotPtr, scPtr, bPtr, static_cast<uint16_t>(rows));

                        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                        const DataCopyParams copy{static_cast<uint16_t>(rows), kHead / kBlock, 0U, zDstGap};
                        DataCopy(z_[static_cast<uint64_t>(row) * kNZ + col], outUb_, copy);
                        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                        wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID4);
                    }

                    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                    metaPing ^= 1U;
                }
            }
        }

        if (liveRows < plan_.m) {
            ZeroQkvChunkTail(liveRows);
        }
        PipeBarrier<PIPE_MTE3>();
    }

    __aicore__ inline void ProcessPipeline(const Weight& qkv, const Weight& z, uint32_t liveRows)
    {
        live_ = liveRows;
        pipeCube_.SetWeights(qkv, z);
        CacheMetadataBulk();
        constexpr uint32_t superM = kMaxSubs * kChunk; // 256
        uint32_t curScalePing = 0U;
        bool scaleFBusy = false;

        for (uint32_t m0 = 0U; m0 < live_; m0 += superM) {
            const uint32_t rem = live_ - m0;
            const uint32_t superCount = (rem < superM) ? rem : superM;

            pipeCube_.IssueSuperA(m0, superCount, x1ScaleF_, scaleFBusy);
            pipeCube_.PrimeQkvPanel0Ring();
            // Overlap previous supertile's final Z panel epilogue with aL1 + QKV panel 0 DMA.
            DrainPending();
            pipeCube_.FinishSuperA(superCount, x1ScaleF_, x1ScaleH_[curScalePing * kMaxSubs * kChunk]);
            scaleFBusy = true;

            // Unified 96-panel stream (0..63 QKV, 64..95 Z): ZERO cold ring stall at QKV->Z boundary!
            for (uint32_t panel = 0U; panel < kTotalPanels; ++panel) {
                const bool hasNext = (panel + 1U < kTotalPanels);
                pipeCube_.ComputePanelStream(panel, hasNext, *this);
                FixpipeDrainPanel(panel, m0, curScalePing);
            }
            curScalePing ^= 1U;
        }

        DrainPending();
        for (uint32_t s = 0U; s < kMaxSubs; ++s) {
            if (mte3Busy_[s]) {
                Wait03<PIPE_MTE3, PIPE_FIX>(s);
                mte3Busy_[s] = false;
            }
        }
        for (uint32_t b = 0U; b < 2U; ++b) {
            if (metaVBusy_[b]) {
                Wait67<PIPE_V, PIPE_MTE1>(b);
                metaVBusy_[b] = false;
            }
            if (metaHistBusy_[b]) {
                Wait67<PIPE_MTE3, PIPE_MTE1>(b);
                metaHistBusy_[b] = false;
            }
        }
        if (scaleFBusy) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        }
        if (live_ < plan_.m) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            ZeroQkvChunkTail(live_);
        }
        PipeBarrier<PIPE_MTE3>();
        pipeCube_.Deinit();
    }

    // K=2048 has eight banks. Consume one delayed 64-row sub-tile every two banks (0, 2, 4, 6).
    __aicore__ inline void Step(uint32_t bank)
    {
        if (pendActive_ && ((bank & 1U) == 0U) && (pendNextSub_ < pendSubs_)) {
            ConsumeSub(pendNextSub_);
            ++pendNextSub_;
            if (pendNextSub_ == pendSubs_) {
                pendActive_ = false;
            }
        }
    }

private:
    // Bulk metadata cache using outUb_ (64 KiB free at startup): 4 bulk copies instead of 192 serial stalls!
    __aicore__ inline void CacheMetadataBulk()
    {
        pipeCube_.CacheScalesAndBiases(biasesL1_);
        set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

        constexpr uint32_t kBatchHeads = 32U;
        constexpr uint32_t kBatchElems = kBatchHeads * kConvElems; // 16384 halfs (32 KiB)
        auto srcHalf = outUb_[0U];
        auto dstHalf = outUb_[kBatchElems];
        auto* srcU16 = reinterpret_cast<__ubuf__ uint16_t*>(srcHalf.GetPhyAddr());
        auto* dstU16 = reinterpret_cast<__ubuf__ uint16_t*>(dstHalf.GetPhyAddr());

        for (uint32_t h0 = 0U; h0 < kQkvHeads; h0 += kBatchHeads) {
            const uint32_t off = h0 * kConvElems;
            DataCopy(srcHalf, state_[off], kBatchElems);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            VF_CALL<TransposeBatch128x4To4x128VF>(srcU16, dstU16, kBatchHeads);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            DataCopy(historyL1_[off], dstHalf, kBatchElems);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);

            DataCopy(srcHalf, filter_[off], kBatchElems);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
            VF_CALL<TransposeBatch128x4To4x128VF>(srcU16, dstU16, kBatchHeads);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
            DataCopy(filtersL1_[off], dstHalf, kBatchElems);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        }
        wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
    }

    __aicore__ inline void DrainPending()
    {
        while (pendActive_ && (pendNextSub_ < pendSubs_)) {
            ConsumeSub(pendNextSub_);
            ++pendNextSub_;
        }
        pendActive_ = false;
    }

    __aicore__ inline void FixpipeDrainPanel(uint32_t panel, uint32_t m0, uint32_t scalePing)
    {
        DrainPending();
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        pipeCube_.LoadFbufScale(panel);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        const uint32_t subs = pipeCube_.ActiveSubs();
        for (uint32_t s = 0U; s < subs; ++s) {
            if (mte3Busy_[s]) {
                Wait03<PIPE_MTE3, PIPE_FIX>(s);
                mte3Busy_[s] = false;
            }
            pipeCube_.FixpipeSubToUb(outUb_[s * kChunkTile], s);
            Set03<PIPE_FIX, PIPE_V>(s);
        }
        const uint32_t mSlot = metaPing_;
        metaPing_ ^= 1U;
        if (metaVBusy_[mSlot]) {
            Wait67<PIPE_V, PIPE_MTE1>(mSlot);
            metaVBusy_[mSlot] = false;
        }
        if (metaHistBusy_[mSlot]) {
            Wait67<PIPE_MTE3, PIPE_MTE1>(mSlot);
            metaHistBusy_[mSlot] = false;
        }
        DataCopy(biasUb_[mSlot * kHead], biasesL1_[panel * kHead], kHead);
        if (panel < kQkvHeads) {
            const uint32_t convOff = panel * kConvElems;
            DataCopy(planes_[mSlot * kConvElems], filtersL1_[convOff], kConvElems);
            DataCopy(histUb_[mSlot * kConvElems], historyL1_[convOff], kConvElems);
        }
        Set67<PIPE_MTE1, PIPE_V>(mSlot);
        // Per-sub FIX->M flags are waited on-demand inside next ComputePanelStream bankIdx==0 -> 0 drain bubble!
        pendActive_ = true;
        pendPanel_ = panel;
        pendM0_ = m0;
        pendSubs_ = subs;
        pendScalePing_ = scalePing;
        pendMetaSlot_ = mSlot;
        pendNextSub_ = 0U;
        for (uint32_t s = 0U; s < subs; ++s) {
            pendSubRows_[s] = pipeCube_.SubRows(s);
        }
    }

    // Noinline keeps ComputePanelStream scalar loop completely register-resident (0 spills!).
    __attribute__((noinline)) __aicore__ void ConsumeSub(uint32_t s)
    {
        const uint32_t row = pendM0_ + s * kChunk;
        const uint32_t rows = pendSubRows_[s];
        const uint32_t mSlot = pendMetaSlot_;
        auto tile = outUb_[s * kChunkTile];
        auto scaleSlice = x1ScaleH_[pendScalePing_ * kMaxSubs * kChunk + s * kChunk];
        auto biasSlot = biasUb_[mSlot * kHead];

        Wait03<PIPE_FIX, PIPE_V>(s);
        if (s == 0U) {
            Wait67<PIPE_MTE1, PIPE_V>(mSlot);
        }
        const bool isLastSub = (s + 1U == pendSubs_);
        if (pendPanel_ < kQkvHeads) {
            const uint32_t convOff = pendPanel_ * kConvElems;
            auto history = histUb_[mSlot * kConvElems];
            auto planes = planes_[mSlot * kConvElems];
            auto state = stateTile_[mSlot * kConvElems];
            auto* tilePtr = reinterpret_cast<__ubuf__ half*>(tile.GetPhyAddr());
            auto* scPtr = reinterpret_cast<__ubuf__ half*>(scaleSlice.GetPhyAddr());
            auto* bPtr = reinterpret_cast<__ubuf__ half*>(biasSlot.GetPhyAddr());
            auto* hPtr = reinterpret_cast<__ubuf__ half*>(history.GetPhyAddr());
            auto* pPtr = reinterpret_cast<__ubuf__ half*>(planes.GetPhyAddr());
            if (pendPanel_ < 2U * kQkHeads) {
                VF_CALL<FusedProjConvSiluNormVF>(tilePtr, tilePtr, scPtr, bPtr, hPtr, pPtr,
                                                 reinterpret_cast<__ubuf__ float*>(sums_.GetPhyAddr()), rows,
                                                 plan_.q_rms_eps);
            } else {
                VF_CALL<FusedProjConvSiluVF>(tilePtr, tilePtr, scPtr, bPtr, hPtr, pPtr, rows);
            }
            const bool isLastRow = (row + rows == live_);
            if (isLastRow) {
                VF_CALL<Transpose4x128To128x4VF>(reinterpret_cast<__ubuf__ uint16_t*>(history.GetPhyAddr()),
                                                 reinterpret_cast<__ubuf__ uint16_t*>(state.GetPhyAddr()));
            }
            if (isLastSub) {
                Set67<PIPE_V, PIPE_MTE1>(mSlot);
                metaVBusy_[mSlot] = true;
            }
            Set03<PIPE_V, PIPE_MTE3>(s);
            Wait03<PIPE_V, PIPE_MTE3>(s);
            StoreHead(tile, row, rows, pendPanel_);
            if (isLastSub) {
                if (isLastRow) {
                    DataCopy(nextState_[convOff], state, kConvElems);
                } else {
                    DataCopy(historyL1_[convOff], history, kConvElems);
                }
                Set67<PIPE_MTE3, PIPE_MTE1>(mSlot);
                metaHistBusy_[mSlot] = true;
            }
        } else {
            auto* dot = reinterpret_cast<__ubuf__ half*>(tile.GetPhyAddr());
            auto* scPtr = reinterpret_cast<__ubuf__ half*>(scaleSlice.GetPhyAddr());
            auto* bPtr = reinterpret_cast<__ubuf__ half*>(biasSlot.GetPhyAddr());
            VF_CALL<EpilogueN128VF>(dot, dot, scPtr, bPtr, static_cast<uint16_t>(rows));
            if (isLastSub) {
                Set67<PIPE_V, PIPE_MTE1>(mSlot);
                metaVBusy_[mSlot] = true;
            }
            Set03<PIPE_V, PIPE_MTE3>(s);
            Wait03<PIPE_V, PIPE_MTE3>(s);
            constexpr uint16_t gap = static_cast<uint16_t>((kNZ - kHead) / 16U);
            const DataCopyParams copy{static_cast<uint16_t>(rows), kHead / 16U, 0U, gap};
            DataCopy(z_[static_cast<uint64_t>(row) * kNZ + (pendPanel_ - kQkvHeads) * kHead], tile, copy);
        }
        Set03<PIPE_MTE3, PIPE_FIX>(s);
        mte3Busy_[s] = true;
    }

    uint32_t live_ = 0U;
    uint32_t metaPing_ = 0U;
    bool mte3Busy_[kMaxSubs] = {false, false, false, false};
    bool metaVBusy_[2] = {false, false};
    bool metaHistBusy_[2] = {false, false};
    bool pendActive_ = false;
    uint32_t pendPanel_ = 0U;
    uint32_t pendM0_ = 0U;
    uint32_t pendSubs_ = 0U;
    uint32_t pendScalePing_ = 0U;
    uint32_t pendMetaSlot_ = 0U;
    uint32_t pendNextSub_ = 0U;
    uint32_t pendSubRows_[kMaxSubs] = {0U, 0U, 0U, 0U};

    __aicore__ inline void StoreHead(const LocalTensor<half>& out, uint32_t row, uint32_t rows, uint32_t head)
    {
        const uint32_t chunk = row / kChunk;
        const uint32_t intra = (row % kChunk) * kHead;
        if (head < kQkHeads) {
            const uint64_t off = static_cast<uint64_t>(chunk * kQkHeads + head) * kChunkTile + intra;
            DataCopy(q_[off], out, rows * kHead);
        } else if (head < 2U * kQkHeads) {
            const uint64_t off = static_cast<uint64_t>(chunk * kQkHeads + head - kQkHeads) * kChunkTile + intra;
            DataCopy(k_[off], out, rows * kHead);
        } else {
            const uint64_t off = static_cast<uint64_t>(chunk * kValueHeads + head - 2U * kQkHeads) * kChunkTile + intra;
            DataCopy(v_[off], out, rows * kHead);
        }
    }

    __aicore__ inline void ZeroQkvChunkTail(uint32_t liveRows)
    {
        const uint32_t intra = liveRows % kChunk;
        if (intra == 0U) {
            return;
        }
        const uint32_t count = kChunk - intra;
        Duplicate(outUb_, static_cast<half>(0.0f), count * kHead);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        for (uint32_t head = GetBlockIdx(); head < kQkvHeads; head += plan_.coreNum) {
            StoreHead(outUb_, liveRows, count, head);
        }
    }

    W8a8QkvConvSiluSplitTiling plan_{};
    SuperCube cube_;
    QkvPipeCube pipeCube_;
    LocalMemAllocator<Hardware::UB> ub_;
    LocalTensor<half> history_;
    LocalTensor<half> histUb_;
    LocalTensor<half> stateTile_;
    LocalTensor<half> filterTile_;
    LocalTensor<half> planes_;
    LocalTensor<half> x1ScaleH_;
    LocalTensor<half> biasUb_;
    LocalTensor<half> dotUb_;
    LocalTensor<half> outUb_;
    LocalTensor<half> filtersL1_;
    LocalTensor<half> biasesL1_;
    LocalTensor<half> historyL1_;
    LocalTensor<float> sums_;
    LocalTensor<float> x1ScaleF_;
    GlobalTensor<half> state_;
    GlobalTensor<half> filter_;
    GlobalTensor<half> nextState_;
    GlobalTensor<half> q_;
    GlobalTensor<half> k_;
    GlobalTensor<half> v_;
    GlobalTensor<half> z_;
};
} // namespace

extern "C" __global__ __aicore__ void w8a8_qkv_conv1d_silu_split_local_lm(
    GM_ADDR x, GM_ADDR packed_x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale, GM_ADDR state, GM_ADDR filter,
    GM_ADDR last_live_row, GM_ADDR z_packed_x2, GM_ADDR z_bias, GM_ADDR z_x2_scale, GM_ADDR q, GM_ADDR next_state,
    GM_ADDR k, GM_ADDR v, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(W8a8QkvConvSiluSplitTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if ((GetBlockIdx() >= plan.coreNum) || (plan.m < kChunk) || (plan.m > 8192U) || ((plan.m % kChunk) != 0U) ||
        (plan.n != kNQkv) || (plan.k != kK) || (x == nullptr) || (packed_x2 == nullptr) || (bias == nullptr) ||
        (x1_scale == nullptr) || (x2_scale == nullptr) || (state == nullptr) || (filter == nullptr) ||
        (last_live_row == nullptr) || (q == nullptr) || (next_state == nullptr) || (k == nullptr) || (v == nullptr)) {
        return;
    }
    if (((plan.flags & kFlagFuseZ) != 0U) &&
        ((z_packed_x2 == nullptr) || (z_bias == nullptr) || (z_x2_scale == nullptr) || (z == nullptr))) {
        return;
    }
    const bool pipeline = (plan.flags & kQkvPipeline) != 0U;
    if (pipeline &&
        ((plan.m < 256U) || (plan.m > 8192U) || ((plan.m % 256U) != 0U) || (plan.coreNum != 1U) ||
         (plan.norm_qk != 1U) || (plan.cache_input != 1U) || (plan.flags != (kQkvPipeline | kQkvFourSlotsAndZ)))) {
        return;
    }
    const int32_t last = w8a8::ReadInt32(last_live_row);
    if ((last < 0) || (static_cast<uint32_t>(last) >= plan.m)) {
        return;
    }
    PrefillQkvConv kernel;
    kernel.Init(plan, x, x1_scale, state, filter, next_state, q, k, v, z);
    const Weight qkvWeight{packed_x2, bias, x2_scale};
    const Weight zWeight{z_packed_x2, z_bias, z_x2_scale};
    if (pipeline) {
        kernel.ProcessPipeline(qkvWeight, zWeight, static_cast<uint32_t>(last) + 1U);
    } else {
        kernel.Process(qkvWeight, zWeight, static_cast<uint32_t>(last) + 1U);
    }
}
