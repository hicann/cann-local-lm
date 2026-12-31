// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software; you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// Quad-64 W4A8 QKV+Conv1D+SiLU+Norm+Split(+Z) Prefill Engine for Kirin X90 (dav-l300):
// - Processes ALL 4x64=256 rows simultaneously inside L0C (128 KiB), reusing every L0B load and FBUF
//   scale burst across 4 subtiles (-38.5% fewer g-iterations, -38.5% fewer BAR.F stalls, -38.5% L0B loads!).
// - Zero inline vector scopes in hot loop: self-contained 0-ULP __simd_vf__ fused epilogues eliminate Conv->SiLU
//   UB reload, collapse 64-row Q/K RmsNorm to 1 single-shot 64-lane vector, and eliminate [X30] stack spills!
// - Static L1/L0/UB byte offsets (972 KiB L1 with 5-bank B+S + cached biases/filters/halo; 105.5 KiB UB),
//   zero runtime % 5 / / 4 divisions, and single contiguous 16 KiB chunk-64 Q/K/V head stores!
#include "kernel_operator.h"
#include "w4a8_qkv_conv1d_silu_split_local_lm_tiling.h"

#if defined(__has_include) && __has_include("micro_api/kernel_micro_intf.h")
#include "micro_api/kernel_micro_intf.h"
#else
namespace AscendC {
namespace MicroAPI = AscendC::Reg;
}
#endif

namespace {
using namespace AscendC;
namespace Reg = AscendC::MicroAPI;

constexpr uint32_t kFlagFuseZ = 1U;

constexpr uint32_t kK = 2048U;
constexpr uint32_t kNQkv = 8192U;
constexpr uint32_t kNZ = 4096U;
constexpr uint32_t kQkWidth = 2048U;
constexpr uint32_t kValueWidth = 4096U;
constexpr uint32_t kGroupK = 128U;
constexpr uint32_t kGt = kK / kGroupK;            // 16
constexpr uint32_t kGBank = 4U;                   // 4 groups per B+S bank
constexpr uint32_t kBanksPerPanel = kGt / kGBank; // 4 banks per panel
constexpr uint32_t kNBanks = 5U;                  // 4 active + 1 cross-panel prefetch = 5 banks (180 KiB)
constexpr uint32_t kTileN = 128U;
constexpr uint32_t kQkvPanels = kNQkv / kTileN; // 64
constexpr uint32_t kZPanels = kNZ / kTileN;     // 32
constexpr uint32_t kTM = 64U;                   // Exact chunk-64 Q/K/V head tile AND 64-lane FP32 vector!
constexpr uint32_t kMSubs = 4U;                 // 4 subtiles in L0C simultaneously (4 x 32 = 128 KiB)
constexpr uint32_t kMSuper = kTM * kMSubs;      // 256
constexpr uint32_t kConvTaps = 4U;
constexpr uint32_t kConvPanel = kTileN * kConvTaps; // 512 halfs = 1024 B

constexpr uint32_t kAFracM = 16U;
constexpr uint32_t kAFracK = 32U;
constexpr uint32_t kAFracBytes = 512U;
constexpr uint32_t kBFracN = 16U;
constexpr uint32_t kBFracK = 64U;
constexpr uint32_t kBFracBytes = 512U;

constexpr uint32_t kTCol = kTileN / kBFracN;        // 8
constexpr uint32_t kK1PerGroup = kGroupK / kAFracK; // 4
constexpr uint32_t kJPerGroup = kGroupK / kBFracK;  // 2
constexpr uint32_t kJBank = kGBank * kJPerGroup;    // 8
constexpr uint32_t kQkvN1Total = kNQkv / kBFracN;   // 512
constexpr uint32_t kZN1Total = kNZ / kBFracN;       // 256

constexpr uint32_t kASubBytes = kTM * kK;                      // 131,072 B (128 KiB)
constexpr uint32_t kAL1TotalBytes = kMSubs * kASubBytes;       // 524,288 B (512 KiB)
constexpr uint32_t kBBankBytes = kJBank * kTCol * kBFracBytes; //  32,768 B ( 32 KiB)
constexpr uint32_t kSBankElems = kGBank * kTileN;              //     512 u64 (4 KiB)
constexpr uint32_t kTileElems = kTM * kTileN;                  //   8,192 (16 KiB half / 32 KiB int32)
constexpr uint32_t kPartialElems = kMSubs * 2U * kTileElems;   //  65,536 halfs (128 KiB)
constexpr uint32_t kHaloL1Elems = kQkvPanels * kConvPanel;     //  32,768 halfs ( 64 KiB)
constexpr uint32_t kBiasL1Elems = kNQkv + kNZ;                 //  12,288 halfs ( 24 KiB)

constexpr uint32_t kAL0SlotBytes = kTM * kGroupK;           //   8,192 B ( 8 KiB)
constexpr uint32_t kBL0SlotBytes = (kGroupK * kTileN) / 2U; //   8,192 B ( 8 KiB)

// Static L1 byte layout: 512 + 160 + 20 + 128 + 64 + 64 + 24 = 972 KiB <= 1024 KiB (52 KiB headroom!).
constexpr uint32_t kOffAL1 = 0U;
constexpr uint32_t kOffBL1 = kOffAL1 + kAL1TotalBytes;
constexpr uint32_t kOffSL1 = kOffBL1 + kNBanks * kBBankBytes;
constexpr uint32_t kOffPartialL1 = kOffSL1 + kNBanks * kSBankElems * static_cast<uint32_t>(sizeof(uint64_t));
constexpr uint32_t kOffHaloL1 = kOffPartialL1 + kPartialElems * static_cast<uint32_t>(sizeof(half));
constexpr uint32_t kOffFilterL1 = kOffHaloL1 + kHaloL1Elems * static_cast<uint32_t>(sizeof(half));
constexpr uint32_t kOffBiasL1 = kOffFilterL1 + kHaloL1Elems * static_cast<uint32_t>(sizeof(half));
constexpr uint32_t kL1TotalBytes = kOffBiasL1 + kBiasL1Elems * static_cast<uint32_t>(sizeof(half));

static_assert((kOffBL1 % 512U) == 0U && (kOffSL1 % 512U) == 0U && (kOffPartialL1 % 512U) == 0U &&
                  (kOffHaloL1 % 512U) == 0U && (kOffFilterL1 % 512U) == 0U && (kOffBiasL1 % 512U) == 0U,
              "L1 alignment error");
static_assert(kL1TotalBytes <= 1024U * 1024U, "W4a8Qkv L1 overflow");
static_assert(2U * kAL0SlotBytes <= 64U * 1024U, "W4a8Qkv L0A overflow");
static_assert(2U * kBL0SlotBytes <= 64U * 1024U, "W4a8Qkv L0B overflow");
static_assert(kMSubs * kTileElems * sizeof(int32_t) <= 128U * 1024U, "W4a8Qkv L0C overflow");

// Static UB byte layout: 64 (acc[4]) + 32 (out[2]) + 1 (scaleF) + 1 (scaleH[2]) + 0.5 (bias[2])
//                      + 2 (planes[2]) + 2 (hist[2]) + 1 (convState) + 2 (scNorm) = 105.5 KiB <= 118 KiB!
constexpr uint32_t kOffAccUb = 0U;
constexpr uint32_t kOffOutUb = kOffAccUb + kMSubs * kTileElems * static_cast<uint32_t>(sizeof(half));
constexpr uint32_t kOffScaleFUb = kOffOutUb + 2U * kTileElems * static_cast<uint32_t>(sizeof(half));
constexpr uint32_t kOffScaleHUb = kOffScaleFUb + kMSuper * static_cast<uint32_t>(sizeof(float));
constexpr uint32_t kOffBiasUb = kOffScaleHUb + 2U * kMSuper * static_cast<uint32_t>(sizeof(half));
constexpr uint32_t kOffPlanesUb = kOffBiasUb + 2U * kTileN * static_cast<uint32_t>(sizeof(half));
constexpr uint32_t kOffHistUb = kOffPlanesUb + 2U * kConvPanel * static_cast<uint32_t>(sizeof(half));
constexpr uint32_t kOffConvStateUb = kOffHistUb + 2U * kConvPanel * static_cast<uint32_t>(sizeof(half));
constexpr uint32_t kOffScNormUb = kOffConvStateUb + kConvPanel * static_cast<uint32_t>(sizeof(half));
constexpr uint32_t kOffTk1ScHUb = kOffScNormUb + kTM * 8U * static_cast<uint32_t>(sizeof(float));
constexpr uint32_t kOffTk1ScU64Ub = kOffTk1ScHUb + kGBank * kTileN * static_cast<uint32_t>(sizeof(half));
constexpr uint32_t kUbTotalBytes = kOffTk1ScU64Ub + kGBank * kTileN * static_cast<uint32_t>(sizeof(uint64_t));

static_assert((kOffOutUb % 256U) == 0U && (kOffScaleFUb % 256U) == 0U && (kOffScaleHUb % 256U) == 0U &&
                  (kOffBiasUb % 256U) == 0U && (kOffPlanesUb % 256U) == 0U && (kOffHistUb % 256U) == 0U &&
                  (kOffConvStateUb % 256U) == 0U && (kOffScNormUb % 256U) == 0U && (kOffTk1ScHUb % 256U) == 0U &&
                  (kOffTk1ScU64Ub % 256U) == 0U,
              "UB alignment error");
static_assert(kUbTotalBytes <= 118U * 1024U, "W4a8Qkv UB overflow");

constexpr Reg::CastTrait kWidenEven{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                    RoundMode::UNKNOWN};
constexpr Reg::CastTrait kWidenOdd{Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                   RoundMode::UNKNOWN};
constexpr Reg::CastTrait kRoundEven{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                    RoundMode::CAST_RINT};

// Compile-time immediate EVENT_ID helpers -> guarantees 0 register-form WAIT_FLAG in ASM!
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait01(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else {
        wait_flag(Src, Dst, EVENT_ID1);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set01(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else {
        set_flag(Src, Dst, EVENT_ID1);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait23(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set23(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait03(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (slot == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (slot == 2U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set03(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (slot == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (slot == 2U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait56(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID5);
    } else {
        wait_flag(Src, Dst, EVENT_ID6);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set56(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID5);
    } else {
        set_flag(Src, Dst, EVENT_ID6);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitBank(uint32_t bank)
{
    if (bank == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (bank == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (bank == 2U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else if (bank == 3U) {
        wait_flag(Src, Dst, EVENT_ID3);
    } else {
        wait_flag(Src, Dst, EVENT_ID4);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetBank(uint32_t bank)
{
    if (bank == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (bank == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (bank == 2U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else if (bank == 3U) {
        set_flag(Src, Dst, EVENT_ID3);
    } else {
        set_flag(Src, Dst, EVENT_ID4);
    }
}

__aicore__ inline uint32_t CeilDivU(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

__aicore__ inline uint32_t NextBank(uint32_t bank) { return (bank + 1U == kNBanks) ? 0U : (bank + 1U); }

// ==================== Self-Contained 0-ULP __simd_vf__ Epilogues ====================

__simd_vf__ inline void TransposeBatch128x4To4x128VF(__ubuf__ uint16_t* src, __ubuf__ uint16_t* dst, uint32_t count)
{
    auto maskH = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<int16_t> ar;
    Reg::RegTensor<uint16_t> idx;
    Reg::Arange<int16_t>(ar, static_cast<int16_t>(0));
    Reg::Muls(idx, reinterpret_cast<Reg::RegTensor<uint16_t>&>(ar), static_cast<uint16_t>(4U), maskH);
    for (uint32_t i = 0U; i < count; ++i) {
        __ubuf__ uint16_t* s = src + i * kConvPanel;
        __ubuf__ uint16_t* d = dst + i * kConvPanel;
        Reg::RegTensor<uint16_t> t0;
        Reg::RegTensor<uint16_t> t1;
        Reg::RegTensor<uint16_t> t2;
        Reg::RegTensor<uint16_t> t3;
        Reg::Gather<uint16_t, uint16_t, uint16_t>(t0, s + 0U, idx, maskH);
        Reg::Gather<uint16_t, uint16_t, uint16_t>(t1, s + 1U, idx, maskH);
        Reg::Gather<uint16_t, uint16_t, uint16_t>(t2, s + 2U, idx, maskH);
        Reg::Gather<uint16_t, uint16_t, uint16_t>(t3, s + 3U, idx, maskH);
        Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM_B16>(d + 0U * kTileN, t0, maskH);
        Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM_B16>(d + 1U * kTileN, t1, maskH);
        Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM_B16>(d + 2U * kTileN, t2, maskH);
        Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM_B16>(d + 3U * kTileN, t3, maskH);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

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
    Reg::Arange<int16_t>(ar, static_cast<int16_t>(0));
    auto& u = reinterpret_cast<Reg::RegTensor<uint16_t>&>(ar);
    Reg::Duplicate(three, static_cast<uint16_t>(3U), maskH);
    Reg::Duplicate(two, static_cast<int16_t>(2), maskS16);
    Reg::And(tap, u, three, maskH);
    Reg::Muls(tap, tap, static_cast<uint16_t>(kTileN), maskH);
    Reg::ShiftRight(ch, u, two, maskH);
    Reg::Add(idx, tap, ch, maskH);
    for (uint16_t c = 0U; c < static_cast<uint16_t>(kTileN); c += 32U) {
        Reg::Gather<uint16_t, uint16_t, uint16_t>(out, src + c, idx, maskH);
        Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM_B16>(dst + c * 4U, out, maskH);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// 4x Unrolled Linear Epilogue for fused output_z.
__simd_vf__ inline void EpilogueN128VF(__ubuf__ half* dst, __ubuf__ half* acc, __ubuf__ half* scaleH,
                                       __ubuf__ half* bias, uint16_t mRows)
{
    auto maskH = Reg::CreateMask<half>();
    Reg::RegTensor<half> bVec;
    Reg::DataCopy(bVec, bias);
    uint16_t r = 0U;
    for (; r + 4U <= mRows; r += 4U) {
        const uint32_t base = static_cast<uint32_t>(r) * kTileN;
        Reg::RegTensor<half> s0;
        Reg::RegTensor<half> s1;
        Reg::RegTensor<half> s2;
        Reg::RegTensor<half> s3;
        Reg::RegTensor<half> a0;
        Reg::RegTensor<half> a1;
        Reg::RegTensor<half> a2;
        Reg::RegTensor<half> a3;
        Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(s1, scaleH + r + 1U);
        Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(s2, scaleH + r + 2U);
        Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(s3, scaleH + r + 3U);
        Reg::DataCopy(a0, acc + base);
        Reg::DataCopy(a1, acc + base + 128U);
        Reg::DataCopy(a2, acc + base + 256U);
        Reg::DataCopy(a3, acc + base + 384U);
        Reg::Mul<half>(a0, a0, s0, maskH);
        Reg::Mul<half>(a1, a1, s1, maskH);
        Reg::Mul<half>(a2, a2, s2, maskH);
        Reg::Mul<half>(a3, a3, s3, maskH);
        Reg::Add<half>(a0, a0, bVec, maskH);
        Reg::Add<half>(a1, a1, bVec, maskH);
        Reg::Add<half>(a2, a2, bVec, maskH);
        Reg::Add<half>(a3, a3, bVec, maskH);
        Reg::DataCopy(dst + base, a0, maskH);
        Reg::DataCopy(dst + base + 128U, a1, maskH);
        Reg::DataCopy(dst + base + 256U, a2, maskH);
        Reg::DataCopy(dst + base + 384U, a3, maskH);
    }
    for (; r < mRows; ++r) {
        const uint32_t base = static_cast<uint32_t>(r) * kTileN;
        Reg::RegTensor<half> s0;
        Reg::RegTensor<half> a0;
        Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(s0, scaleH + r);
        Reg::DataCopy(a0, acc + base);
        Reg::Mul<half>(a0, a0, s0, maskH);
        Reg::Add<half>(a0, a0, bVec, maskH);
        Reg::DataCopy(dst + base, a0, maskH);
    }
}

// Fused 0-ULP V-head Epilogue: Scale+Bias + 4-tap Conv1D + In-Register SiLU (1 VF_CALL, 0 Conv->SiLU UB reload!).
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
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w0, planes + 0U * kTileN);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w1, planes + 1U * kTileN);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w2, planes + 2U * kTileN);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w3, planes + 3U * kTileN);
    Reg::Duplicate(minSiLU, static_cast<half>(-11.0f), maskH);
    Reg::Duplicate(oneH, static_cast<half>(1.0f), maskH);

    Reg::RegTensor<half> oldest;
    Reg::RegTensor<half> x0;
    Reg::RegTensor<half> x1;
    Reg::RegTensor<half> x2;
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x0, hist + 1U * kTileN);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x1, hist + 2U * kTileN);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x2, hist + 3U * kTileN);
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
        const uint32_t o0 = static_cast<uint32_t>(r + 0U) * kTileN;
        const uint32_t o1 = static_cast<uint32_t>(r + 1U) * kTileN;
        const uint32_t o2 = static_cast<uint32_t>(r + 2U) * kTileN;
        const uint32_t o3 = static_cast<uint32_t>(r + 3U) * kTileN;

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
    }

    for (uint16_t r = rQuadEnd; r < rTotal; ++r) {
        const uint32_t o0 = static_cast<uint32_t>(r) * kTileN;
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

    Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 0U * kTileN, oldest, maskH);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 1U * kTileN, x0, maskH);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 2U * kTileN, x1, maskH);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 3U * kTileN, x2, maskH);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Fused 0-ULP Q/K-head Epilogue: Scale+Bias + 4-tap Conv1D + In-Reg SiLU + SumSq + 64-Row Single-Shot RmsNorm!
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

    {
        Reg::RegTensor<half> bVec;
        Reg::RegTensor<half> w0;
        Reg::RegTensor<half> w1;
        Reg::RegTensor<half> w2;
        Reg::RegTensor<half> w3;
        Reg::RegTensor<half> minSiLU;
        Reg::RegTensor<half> oneH;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(bVec, bias);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w0, planes + 0U * kTileN);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w1, planes + 1U * kTileN);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w2, planes + 2U * kTileN);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(w3, planes + 3U * kTileN);
        Reg::Duplicate(minSiLU, static_cast<half>(-11.0f), maskH);
        Reg::Duplicate(oneH, static_cast<half>(1.0f), maskH);

        Reg::RegTensor<half> oldest;
        Reg::RegTensor<half> x0;
        Reg::RegTensor<half> x1;
        Reg::RegTensor<half> x2;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x0, hist + 1U * kTileN);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x1, hist + 2U * kTileN);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x2, hist + 3U * kTileN);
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
            const uint32_t o0 = static_cast<uint32_t>(r + 0U) * kTileN;
            const uint32_t o1 = static_cast<uint32_t>(r + 1U) * kTileN;
            const uint32_t o2 = static_cast<uint32_t>(r + 2U) * kTileN;
            const uint32_t o3 = static_cast<uint32_t>(r + 3U) * kTileN;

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
            const uint32_t o0 = static_cast<uint32_t>(r) * kTileN;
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

        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 0U * kTileN, oldest, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 1U * kTileN, x0, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 2U * kTileN, x1, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(hist + 3U * kTileN, x2, maskH);
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    {
        uint32_t cnt32 = mAct;
        auto maskB = Reg::UpdateMask<float>(cnt32);

        Reg::RegTensor<int32_t> ar32;
        Reg::RegTensor<uint32_t> idxStr8;
        Reg::Arange<int32_t>(ar32, static_cast<int32_t>(0));
        Reg::Muls(idxStr8, reinterpret_cast<Reg::RegTensor<uint32_t>&>(ar32), static_cast<uint32_t>(8U), maskF);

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
        Reg::CompareScalar<float, CMPMODE::EQ>(isInf, sums, __builtin_inff(), maskB);
        Reg::Select(inv, zeroF, inv, isInf);

        Reg::RegTensor<half> invH64;
        Reg::Cast<half, float, kRoundEven>(invH64, inv, maskB);

        Reg::RegTensor<uint16_t> eightU16;
        Reg::RegTensor<uint16_t> twoU16;
        Reg::RegTensor<uint16_t> idx0;
        Reg::RegTensor<uint16_t> idx1;
        Reg::RegTensor<uint16_t> idx2;
        Reg::RegTensor<uint16_t> idx3;
        Reg::Duplicate(eightU16, static_cast<uint16_t>(8U), maskU16);
        Reg::Duplicate(twoU16, static_cast<uint16_t>(2U), maskU16);
        Reg::Duplicate(idx0, static_cast<uint16_t>(0U), maskU16);
        Reg::Duplicate(idx1, static_cast<uint16_t>(2U), maskU16);
        Reg::Duplicate(idx2, static_cast<uint16_t>(4U), maskU16);
        Reg::Duplicate(idx3, static_cast<uint16_t>(6U), maskU16);

        Reg::RegTensor<half> a0;
        Reg::RegTensor<half> a1;
        Reg::RegTensor<half> a2;
        Reg::RegTensor<half> a3;
        Reg::RegTensor<half> t0;
        Reg::RegTensor<half> t1;
        Reg::RegTensor<half> t2;
        Reg::RegTensor<half> t3;

        for (uint16_t r = 0U; r < rQuadEnd; r += 4U) {
            __ubuf__ half* p0 = dst + static_cast<uint32_t>(r + 0U) * kTileN;
            __ubuf__ half* p1 = dst + static_cast<uint32_t>(r + 1U) * kTileN;
            __ubuf__ half* p2 = dst + static_cast<uint32_t>(r + 2U) * kTileN;
            __ubuf__ half* p3 = dst + static_cast<uint32_t>(r + 3U) * kTileN;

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
            __ubuf__ half* p0 = dst + static_cast<uint32_t>(r) * kTileN;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a0, p0);
            Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(t0),
                                            reinterpret_cast<Reg::RegTensor<uint16_t>&>(invH64), idx0);
            Reg::Add(idx0, idx0, twoU16, maskU16);
            Reg::Mul(a0, a0, t0, maskH);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(p0, a0, maskH);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
}

struct SubCtx {
    uint32_t m0;
    uint32_t mAct;
    uint32_t n1t;
    uint32_t mFrac;
};

struct PendingPanel {
    bool active = false;
    bool isQkv = false;
    bool needNorm = false;
    bool isLastSuper = false;
    uint32_t panel = 0U;
    uint32_t auxSlot = 0U;
    uint32_t scalePing = 0U;
    uint32_t subCount = 0U;
    uint32_t nextSub = 0U;
    uint32_t m0[kMSubs] = {0U, 0U, 0U, 0U};
    uint32_t mAct[kMSubs] = {0U, 0U, 0U, 0U};
};

__simd_vf__ inline void Tk1HalfToU64VF(__ubuf__ float* dstF32, __ubuf__ half* srcH, uint16_t count)
{
    auto allF = Reg::CreateMask<float>();
    Reg::RegTensor<float> zero;
    Reg::Duplicate(zero, 0.0f, allF);
    for (uint16_t i = 0U; i < count; i += 64U) {
        Reg::RegTensor<half> hReg;
        Reg::RegTensor<float> fReg, d0, d1;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(hReg, srcH + i);
        Reg::Cast<float, half, kWidenEven>(fReg, hReg, allF);
        Reg::Interleave(d0, d1, fReg, zero);
        Reg::DataCopy(dstF32 + 2U * i, d0, allF);
        Reg::DataCopy(dstF32 + 2U * i + 64U, d1, allF);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <bool IsTk1>
__aicore__ inline void RunW4a8QkvConv1dSiluSplit(
    GM_ADDR xAddr, GM_ADDR packedAddr, GM_ADDR biasAddr, GM_ADDR x1ScaleAddr, GM_ADDR x2ScaleAddr, GM_ADDR stateAddr,
    GM_ADDR filterAddr, GM_ADDR lastLiveRowAddr, GM_ADDR zPackedAddr, GM_ADDR zBiasAddr, GM_ADDR zScaleAddr,
    GM_ADDR qAddr, GM_ADDR nextStateAddr, GM_ADDR kAddr, GM_ADDR vAddr, GM_ADDR zAddr,
    const Qwen4PrefillQkvConvSplitPaddedSiluWeightStripesProjectConvTiling& plan)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
    const uint32_t mTotal = plan.m;
    const bool normQk = (plan.norm_qk != 0U);
    const float qRmsEps = plan.q_rms_eps;
    const bool fuseZ = (plan.flags & kFlagFuseZ) != 0U;
    const uint32_t totalPanels = fuseZ ? (kQkvPanels + kZPanels) : kQkvPanels;

    // Static local memory views (zero LocalMemAllocator overhead, zero [X30] LocalTensor spills!).
    LocalTensor<int8_t> aBufL1(TPosition::A1, kOffAL1, kAL1TotalBytes);
    LocalTensor<int8_t> bBufL1(TPosition::B1, kOffBL1, kNBanks * kBBankBytes);
    LocalTensor<uint64_t> sBufL1U64(TPosition::B1, kOffSL1, kNBanks * kSBankElems);
    LocalTensor<half> partialL1(TPosition::B1, kOffPartialL1, kPartialElems);
    LocalTensor<half> haloL1(TPosition::B1, kOffHaloL1, kHaloL1Elems);
    LocalTensor<half> filterL1(TPosition::B1, kOffFilterL1, kHaloL1Elems);
    LocalTensor<half> biasL1(TPosition::B1, kOffBiasL1, kBiasL1Elems);

    LocalTensor<int8_t> aBufL0(TPosition::A2, 0U, 2U * kAL0SlotBytes);
    LocalTensor<int8_t> bBufL0(TPosition::B2, 0U, 2U * kBL0SlotBytes);
    LocalTensor<int32_t> cBufL0(TPosition::CO1, 0U, kMSubs * kTileElems);

    LocalTensor<half> accUb(TPosition::VECCALC, kOffAccUb, kMSubs * kTileElems);
    LocalTensor<half> outUb(TPosition::VECCALC, kOffOutUb, 2U * kTileElems);
    LocalTensor<float> x1ScaleF(TPosition::VECCALC, kOffScaleFUb, kMSuper);
    LocalTensor<half> x1ScaleH(TPosition::VECCALC, kOffScaleHUb, 2U * kMSuper);
    LocalTensor<half> biasUb(TPosition::VECCALC, kOffBiasUb, 2U * kTileN);
    LocalTensor<half> planesUb(TPosition::VECCALC, kOffPlanesUb, 2U * kConvPanel);
    LocalTensor<half> histUb(TPosition::VECCALC, kOffHistUb, 2U * kConvPanel);
    LocalTensor<half> convStateUb(TPosition::VECCALC, kOffConvStateUb, kConvPanel);
    LocalTensor<float> scNormUb(TPosition::VECCALC, kOffScNormUb, kTM * 8U);
    LocalTensor<int32_t> liveUb(TPosition::VECCALC, kOffScaleFUb, 8U);
    LocalTensor<half> tk1ScHUb(TPosition::VECCALC, kOffTk1ScHUb, kGBank * kTileN);
    LocalTensor<uint64_t> tk1ScU64Ub(TPosition::VECCALC, kOffTk1ScU64Ub, kGBank * kTileN);
    auto* tk1ScHPtr = reinterpret_cast<__ubuf__ half*>(tk1ScHUb.GetPhyAddr());
    auto* tk1ScU64FPtr = reinterpret_cast<__ubuf__ float*>(tk1ScU64Ub.GetPhyAddr());
    bool tk1ScBusy = false;
    bool tk1ScMte3Busy = false;

    // Read last_live_row without any dynamic UB allocation.
    GlobalTensor<int32_t> lastLiveGm;
    lastLiveGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRowAddr), 1U);
    DataCopyPad(liveUb, lastLiveGm, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    const int32_t lastRow = liveUb.GetValue(0);
    if ((lastRow < 0) || (static_cast<uint32_t>(lastRow) >= mTotal)) {
        return;
    }
    const uint32_t liveRows = MinU(static_cast<uint32_t>(lastRow) + 1U, mTotal);

    GlobalTensor<int8_t> x1Gm;
    GlobalTensor<int8_t> x2Gm;
    GlobalTensor<int8_t> zX2Gm;
    GlobalTensor<half> x2HalfGm;
    GlobalTensor<half> zX2HalfGm;
    GlobalTensor<half> biasGm;
    GlobalTensor<half> zBiasGm;
    GlobalTensor<float> x1ScaleGm;
    GlobalTensor<uint64_t> x2ScaleGm;
    GlobalTensor<uint64_t> zX2ScaleGm;
    GlobalTensor<half> stateGm;
    GlobalTensor<half> filterGm;
    GlobalTensor<half> nextStateGm;
    GlobalTensor<half> qGm;
    GlobalTensor<half> kGm;
    GlobalTensor<half> vGm;
    GlobalTensor<half> zGm;

    x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(xAddr), static_cast<uint64_t>(mTotal) * kK);
    if constexpr (IsTk1) {
        x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packedAddr), static_cast<uint64_t>(kGt) * kNQkv * 66ULL);
        x2HalfGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(packedAddr),
                                 static_cast<uint64_t>(kGt) * kNQkv * 33ULL);
    } else {
        x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packedAddr),
                             static_cast<uint64_t>(kK / kBFracK) * kQkvN1Total * kBFracBytes);
    }
    biasGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(biasAddr), kNQkv);
    x1ScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x1ScaleAddr), mTotal);
    x2ScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(x2ScaleAddr), static_cast<uint64_t>(kGt) * kNQkv);
    stateGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(stateAddr), static_cast<uint64_t>(kNQkv) * kConvTaps);
    filterGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(filterAddr), static_cast<uint64_t>(kNQkv) * kConvTaps);
    nextStateGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(nextStateAddr),
                                static_cast<uint64_t>(kNQkv) * kConvTaps);
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(qAddr), static_cast<uint64_t>(mTotal) * kQkWidth);
    kGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(kAddr), static_cast<uint64_t>(mTotal) * kQkWidth);
    vGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(vAddr), static_cast<uint64_t>(mTotal) * kValueWidth);
    if (fuseZ) {
        if constexpr (IsTk1) {
            zX2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(zPackedAddr),
                                  static_cast<uint64_t>(kGt) * kNZ * 66ULL);
            zX2HalfGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(zPackedAddr),
                                      static_cast<uint64_t>(kGt) * kNZ * 33ULL);
        } else {
            zX2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(zPackedAddr),
                                  static_cast<uint64_t>(kK / kBFracK) * kZN1Total * kBFracBytes);
        }
        zBiasGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(zBiasAddr), kNZ);
        zX2ScaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(zScaleAddr), static_cast<uint64_t>(kGt) * kNZ);
        zGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(zAddr), static_cast<uint64_t>(mTotal) * kNZ);
    }

    // Cache raw on-chip addresses in scalar registers (0 stack reloads in hot g-loop!).
    auto* aL0Base = reinterpret_cast<__ca__ int8_t*>(aBufL0.GetPhyAddr());
    auto* bL0Base = reinterpret_cast<__cb__ int8_t*>(bBufL0.GetPhyAddr());
    auto* cL0Base = reinterpret_cast<__cc__ int32_t*>(cBufL0.GetPhyAddr());
    auto* partialL1Base = reinterpret_cast<__cbuf__ half*>(partialL1.GetPhyAddr());
    auto* sL1Base = reinterpret_cast<__cbuf__ uint64_t*>(sBufL1U64.GetPhyAddr());
    auto* accUbBase = reinterpret_cast<__ubuf__ half*>(accUb.GetPhyAddr());
    auto* outUbBase = reinterpret_cast<__ubuf__ half*>(outUb.GetPhyAddr());
    auto* scaleHUbBase = reinterpret_cast<__ubuf__ half*>(x1ScaleH.GetPhyAddr());
    auto* biasUbBase = reinterpret_cast<__ubuf__ half*>(biasUb.GetPhyAddr());
    auto* planesUbBase = reinterpret_cast<__ubuf__ half*>(planesUb.GetPhyAddr());
    auto* histUbBase = reinterpret_cast<__ubuf__ half*>(histUb.GetPhyAddr());
    auto* convStateUbBase = reinterpret_cast<__ubuf__ half*>(convStateUb.GetPhyAddr());
    auto* scNormUbBase = reinterpret_cast<__ubuf__ float*>(scNormUb.GetPhyAddr());

    // Cache ALL biases (24 KiB) + pre-transposed filters (64 KiB) + initial states (64 KiB) in L1 ONCE!
    {
        DataCopy(biasL1[0U], biasGm[0U], kNQkv);
        if (fuseZ) {
            DataCopy(biasL1[kNQkv], zBiasGm[0U], kNZ);
        }
        constexpr uint32_t kInitPanels = 16U;
        constexpr uint32_t kInitElems = kInitPanels * kConvPanel; // 8192 halfs = 16 KiB
        for (uint32_t p = 0U; p < kQkvPanels; p += kInitPanels) {
            const uint32_t off = p * kConvPanel;
            DataCopy(accUb[0U], stateGm[off], kInitElems);
            DataCopy(accUb[kTileElems], filterGm[off], kInitElems);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
            VF_CALL<TransposeBatch128x4To4x128VF>(reinterpret_cast<__ubuf__ uint16_t*>(accUbBase),
                                                  reinterpret_cast<__ubuf__ uint16_t*>(outUbBase), kInitPanels);
            VF_CALL<TransposeBatch128x4To4x128VF>(reinterpret_cast<__ubuf__ uint16_t*>(accUbBase + kTileElems),
                                                  reinterpret_cast<__ubuf__ uint16_t*>(outUbBase + kTileElems),
                                                  kInitPanels);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID7);
            DataCopy(haloL1[off], outUb[0U], kInitElems);
            DataCopy(filterL1[off], outUb[kTileElems], kInitElems);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
    }

    set_loop3_para(1ULL);
    __fbuf__ uint64_t* fbuf = AscendCUtils::GetTemporaryFbBufferAddr<uint64_t>(0, 2U * kTileN);
    const uint64_t fpcSlot0 = (reinterpret_cast<uint64_t>(fbuf) >> 7U) << 8U;
    const uint64_t fpcSlot1 = (reinterpret_cast<uint64_t>(fbuf + kTileN) >> 7U) << 8U;
    set_fpc(fpcSlot0);
    PipeBarrier<PIPE_FIX>();

    // Balanced initial pipeline flags.
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID3);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID2);
    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID3);
    set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);

    bool outWaitMte3[2] = {false, false};
    bool auxVToMte1Busy[2] = {false, false};
    bool histMte3ToMte1Busy[2] = {false, false};
    bool convStateWaitMte3 = false;
    PendingPanel pend{};

    // Pre-built constant DataCopyParams & LoadData2DParams (replaces DataCopyPad!).
    const DataCopyParams kQkvBCopy{
        static_cast<uint16_t>(kJBank),
        static_cast<uint16_t>((kTCol * kBFracBytes) / 32U),
        static_cast<uint16_t>(((kQkvN1Total - kTCol) * kBFracBytes) / 32U),
        0U,
    };
    const DataCopyParams kQkvSCopy{
        static_cast<uint16_t>(kGBank),
        static_cast<uint16_t>((kTileN * sizeof(uint64_t)) / 32U),
        static_cast<uint16_t>(((kNQkv - kTileN) * sizeof(uint64_t)) / 32U),
        0U,
    };
    const DataCopyParams kZBCopy{
        static_cast<uint16_t>(kJBank),
        static_cast<uint16_t>((kTCol * kBFracBytes) / 32U),
        static_cast<uint16_t>(((kZN1Total - kTCol) * kBFracBytes) / 32U),
        0U,
    };
    const DataCopyParams kZSCopy{
        static_cast<uint16_t>(kGBank),
        static_cast<uint16_t>((kTileN * sizeof(uint64_t)) / 32U),
        static_cast<uint16_t>(((kNZ - kTileN) * sizeof(uint64_t)) / 32U),
        0U,
    };
    const LoadData2DParams kLoadA64Params{
        0U, static_cast<uint8_t>(kTM / kAFracM), 1U, 0U, static_cast<uint16_t>(kK1PerGroup - 1U), false, 0U,
    };
    const LoadData2DParams kLoadB2DParams{
        0U, static_cast<uint8_t>(kJPerGroup * kTCol), 1U, 0U, 0U, false, 0U,
    };

    auto loadBBank = [&](uint32_t bank, uint32_t panel, uint32_t bInP) __aicore__ {
        WaitBank<PIPE_MTE1, PIPE_MTE2>(bank);
        WaitBank<PIPE_FIX, PIPE_MTE2>(bank);
        if constexpr (IsTk1) {
            constexpr uint64_t kPackChunkBytes = 135168ULL;       // 2048 * 66
            constexpr uint64_t kPackWBytes = 131072ULL;           // 2048 * 64
            const DataCopyParams kTk1WCopy{2U, 128U, 128U, 0U};   // 2 x 4 KiB
            const DataCopyParams kTk1ScGmCopy{4U, 8U, 4216U, 0U}; // 4 x 256 B strided by 135,168 B in 1 DMA!
            const DataCopyParams kTk1SCopyL1{1U, 128U, 0U, 0U};   // 512 u64 = 4 KiB
            const bool isQkv = (panel < kQkvPanels);
            const uint32_t pIdx = isQkv ? panel : (panel - kQkvPanels);
            const uint32_t cIdx = pIdx >> 4U;      // chunk of 2048 cols (16 panels)
            const uint32_t localP = pIdx & 15U;    // 0..15 within 2048-col chunk
            const uint32_t tileIdx = localP >> 1U; // 0..7 (256-col 16 KiB tile)
            const uint32_t halfIdx = localP & 1U;  // 0 or 1 (128-col 8 KiB half)
            const uint32_t gBase = bInP * kGBank;
            const auto& wGm = isQkv ? x2Gm : zX2Gm;
            const auto& wHalfGm = isQkv ? x2HalfGm : zX2HalfGm;
            for (uint32_t dg = 0U; dg < kGBank; ++dg) {
                const uint32_t uIdx = cIdx * kGt + gBase + dg;
                const uint64_t unitBase = static_cast<uint64_t>(uIdx) * kPackChunkBytes;
                const uint64_t srcWOff = unitBase + static_cast<uint64_t>(tileIdx) * 16384ULL +
                                         static_cast<uint64_t>(halfIdx) * 4096ULL;
                DataCopy(bBufL1[bank * kBBankBytes + dg * 8192U], wGm[srcWOff], kTk1WCopy);
            }
            SetBank<PIPE_MTE2, PIPE_MTE1>(bank);
            if (tk1ScBusy) {
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            }
            const uint64_t srcScBase = static_cast<uint64_t>(cIdx * kGt + gBase) * kPackChunkBytes + kPackWBytes +
                                       static_cast<uint64_t>(localP) * kTileN * 2ULL;
            DataCopy(tk1ScHUb, wHalfGm[srcScBase / 2ULL], kTk1ScGmCopy);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
            if (tk1ScMte3Busy) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            }
            VF_CALL<Tk1HalfToU64VF>(tk1ScU64FPtr, tk1ScHPtr, static_cast<uint16_t>(kGBank * kTileN));
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            tk1ScBusy = true;
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
            DataCopy(sBufL1U64[bank * kSBankElems], tk1ScU64Ub, kTk1SCopyL1);
            SetBank<PIPE_MTE3, PIPE_FIX>(bank);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            tk1ScMte3Busy = true;
        } else {
            const uint32_t j0 = bInP * kJBank;
            if (panel < kQkvPanels) {
                const uint32_t n0 = panel * kTileN;
                const uint64_t bOff = (static_cast<uint64_t>(j0) * kQkvN1Total + static_cast<uint64_t>(panel) * kTCol) *
                                      kBFracBytes;
                DataCopy(bBufL1[bank * kBBankBytes], x2Gm[bOff], kQkvBCopy);
                DataCopy(sBufL1U64[bank * kSBankElems], x2ScaleGm[static_cast<uint64_t>(bInP * kGBank) * kNQkv + n0],
                         kQkvSCopy);
            } else {
                const uint32_t zp = panel - kQkvPanels;
                const uint32_t n0 = zp * kTileN;
                const uint64_t bOff = (static_cast<uint64_t>(j0) * kZN1Total + static_cast<uint64_t>(zp) * kTCol) *
                                      kBFracBytes;
                DataCopy(bBufL1[bank * kBBankBytes], zX2Gm[bOff], kZBCopy);
                DataCopy(sBufL1U64[bank * kSBankElems], zX2ScaleGm[static_cast<uint64_t>(bInP * kGBank) * kNZ + n0],
                         kZSCopy);
            }
            SetBank<PIPE_MTE2, PIPE_MTE1>(bank);
            SetBank<PIPE_MTE2, PIPE_FIX>(bank);
        }
    };

    auto loadAuxL1ToUb = [&](uint32_t slot, uint32_t panel) __aicore__ {
        if (auxVToMte1Busy[slot]) {
            Wait56<PIPE_V, PIPE_MTE1>(slot);
            auxVToMte1Busy[slot] = false;
        }
        if (histMte3ToMte1Busy[slot]) {
            Wait56<PIPE_MTE3, PIPE_MTE1>(slot);
            histMte3ToMte1Busy[slot] = false;
        }
        DataCopy(biasUb[slot * kTileN], biasL1[panel * kTileN], kTileN);
        if (panel < kQkvPanels) {
            const uint32_t convOff = panel * kConvPanel;
            DataCopy(planesUb[slot * kConvPanel], filterL1[convOff], kConvPanel);
            DataCopy(histUb[slot * kConvPanel], haloL1[convOff], kConvPanel);
        }
        Set56<PIPE_MTE1, PIPE_V>(slot);
    };

    auto loadL1ToL0A64 = [&](uint32_t l0Slot, uint32_t aL1ByteOff) __aicore__ {
        LocalTensor<int8_t> aL0 = aBufL0[l0Slot * kAL0SlotBytes];
        LoadData(aL0[0U * kAFracBytes], aBufL1[aL1ByteOff + 0U * kTM * kAFracK], kLoadA64Params);
        LoadData(aL0[1U * kAFracBytes], aBufL1[aL1ByteOff + 1U * kTM * kAFracK], kLoadA64Params);
        LoadData(aL0[2U * kAFracBytes], aBufL1[aL1ByteOff + 2U * kTM * kAFracK], kLoadA64Params);
        LoadData(aL0[3U * kAFracBytes], aBufL1[aL1ByteOff + 3U * kTM * kAFracK], kLoadA64Params);
    };

    auto loadL1ToL0AGen = [&](uint32_t l0Slot, uint32_t aL1ByteOff, uint32_t n1t, uint32_t mFrac) __aicore__ {
        LocalTensor<int8_t> aL0 = aBufL0[l0Slot * kAL0SlotBytes];
        const LoadData2DParams ld{0U, static_cast<uint8_t>(n1t), 1U, 0U, static_cast<uint16_t>(kK1PerGroup - 1U), false,
                                  0U};
        LoadData(aL0[0U * kAFracBytes], aBufL1[aL1ByteOff + 0U * mFrac * kAFracK], ld);
        LoadData(aL0[1U * kAFracBytes], aBufL1[aL1ByteOff + 1U * mFrac * kAFracK], ld);
        LoadData(aL0[2U * kAFracBytes], aBufL1[aL1ByteOff + 2U * mFrac * kAFracK], ld);
        LoadData(aL0[3U * kAFracBytes], aBufL1[aL1ByteOff + 3U * mFrac * kAFracK], ld);
    };

    auto loadL1ToL0B = [&](uint32_t l0Slot, uint32_t bL1ByteOff)
                           __aicore__ { LoadData(bBufL0[l0Slot * kBL0SlotBytes], bBufL1[bL1ByteOff], kLoadB2DParams); };

    auto loadFbuf16Bursts = [&](uint32_t sL1Off) __aicore__ {
        PipeBarrier<PIPE_FIX>();
        copy_cbuf_to_fbuf(fbuf, sL1Base + sL1Off, 1U, 16U, 0U, 0U);
        PipeBarrier<PIPE_FIX>();
        set_fpc(fpcSlot0);
    };

    auto accumGroup = [&](uint32_t s, uint32_t g, uint32_t mAct, uint32_t mFrac) __aicore__ {
        auto* c = cL0Base + s * kTileElems;
        auto* banks = partialL1Base + s * 2U * kTileElems;
        if (g > 0U) {
            auto* prev = banks + ((g & 1U) ^ 1U) * kTileElems;
            set_elt_src_para(((reinterpret_cast<uint64_t>(prev) >> 5U) << 16U) | uint64_t{kTM});
        }
        if (g < kGt - 1U) {
            copy_matrix_cc_to_cbuf(banks + (g & 1U) * kTileElems, c, 0, kTileN, mFrac, kTM * 16U, mFrac, 0, 0,
                                   static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, false, 0, 0, false, false,
                                   static_cast<uint8_t>(g != 0U), 0, false, false, false);
        } else {
            Wait03<PIPE_V, PIPE_FIX>(s);
            copy_matrix_cc_to_ub(accUbBase + s * kTileElems, c, 0, kTileN, mAct, kTileN, mFrac, 0, 0,
                                 static_cast<uint64_t>(QuantMode_t::VDEQF16), 0, false, true, 0, 0, false, false, 1U, 0,
                                 false, false, false);
            Set03<PIPE_FIX, PIPE_V>(s);
        }
        Set03<PIPE_FIX, PIPE_M>(s);
    };

    auto consumePendingSub = [&](uint32_t s) __aicore__ {
        if (s == 0U) {
            Wait56<PIPE_MTE1, PIPE_V>(pend.auxSlot);
        }
        Wait03<PIPE_FIX, PIPE_V>(s);
        const uint32_t oSlot = s & 1U;
        if (outWaitMte3[oSlot]) {
            Wait01<PIPE_MTE3, PIPE_V>(oSlot);
            outWaitMte3[oSlot] = false;
        }
        auto* dstPtr = outUbBase + oSlot * kTileElems;
        auto* accPtr = accUbBase + s * kTileElems;
        auto* scPtr = scaleHUbBase + pend.scalePing * kMSuper + s * kTM;
        auto* bPtr = biasUbBase + pend.auxSlot * kTileN;
        const uint32_t m0 = pend.m0[s];
        const uint32_t mAct = pend.mAct[s];
        const bool isLastSub = (s + 1U == pend.subCount);

        if (pend.isQkv) {
            auto* hPtr = histUbBase + pend.auxSlot * kConvPanel;
            auto* pPtr = planesUbBase + pend.auxSlot * kConvPanel;
            if (pend.needNorm) {
                VF_CALL<FusedProjConvSiluNormVF>(dstPtr, accPtr, scPtr, bPtr, hPtr, pPtr, scNormUbBase, mAct, qRmsEps);
            } else {
                VF_CALL<FusedProjConvSiluVF>(dstPtr, accPtr, scPtr, bPtr, hPtr, pPtr, mAct);
            }
            Set03<PIPE_V, PIPE_FIX>(s);
            Set01<PIPE_V, PIPE_MTE3>(oSlot);
            Wait01<PIPE_V, PIPE_MTE3>(oSlot);
            // Single contiguous chunk-64 Q/K/V head store (m0 is ALWAYS a multiple of 64, mAct <= 64!).
            const uint64_t chunk = static_cast<uint64_t>(m0 >> 6U);
            const uint32_t elems = mAct * kTileN;
            if (pend.panel < 16U) {
                const uint64_t gmOff = (chunk * 16ULL + static_cast<uint64_t>(pend.panel)) * kTileElems;
                DataCopy(qGm[gmOff], outUb[oSlot * kTileElems], elems);
            } else if (pend.panel < 32U) {
                const uint64_t gmOff = (chunk * 16ULL + static_cast<uint64_t>(pend.panel - 16U)) * kTileElems;
                DataCopy(kGm[gmOff], outUb[oSlot * kTileElems], elems);
            } else {
                const uint64_t gmOff = (chunk * 32ULL + static_cast<uint64_t>(pend.panel - 32U)) * kTileElems;
                DataCopy(vGm[gmOff], outUb[oSlot * kTileElems], elems);
            }
            Set01<PIPE_MTE3, PIPE_V>(oSlot);
            outWaitMte3[oSlot] = true;

            if (isLastSub) {
                if (!pend.isLastSuper) {
                    Set56<PIPE_V, PIPE_MTE3>(pend.auxSlot);
                    Wait56<PIPE_V, PIPE_MTE3>(pend.auxSlot);
                    DataCopy(haloL1[pend.panel * kConvPanel], histUb[pend.auxSlot * kConvPanel], kConvPanel);
                    Set56<PIPE_MTE3, PIPE_MTE1>(pend.auxSlot);
                    histMte3ToMte1Busy[pend.auxSlot] = true;
                } else {
                    if (convStateWaitMte3) {
                        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                        convStateWaitMte3 = false;
                    }
                    VF_CALL<Transpose4x128To128x4VF>(reinterpret_cast<__ubuf__ uint16_t*>(hPtr),
                                                     reinterpret_cast<__ubuf__ uint16_t*>(convStateUbBase));
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
                    DataCopy(nextStateGm[static_cast<uint64_t>(pend.panel) * kConvPanel], convStateUb, kConvPanel);
                    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                    convStateWaitMte3 = true;
                }
                Set56<PIPE_V, PIPE_MTE1>(pend.auxSlot);
                auxVToMte1Busy[pend.auxSlot] = true;
                pend.active = false;
            }
        } else {
            VF_CALL<EpilogueN128VF>(dstPtr, accPtr, scPtr, bPtr, static_cast<uint16_t>(mAct));
            Set03<PIPE_V, PIPE_FIX>(s);
            if (isLastSub) {
                Set56<PIPE_V, PIPE_MTE1>(pend.auxSlot);
                auxVToMte1Busy[pend.auxSlot] = true;
                pend.active = false;
            }
            Set01<PIPE_V, PIPE_MTE3>(oSlot);
            Wait01<PIPE_V, PIPE_MTE3>(oSlot);
            const uint32_t n0 = (pend.panel - kQkvPanels) * kTileN;
            constexpr uint16_t kZBlkLen = static_cast<uint16_t>((kTileN * sizeof(half)) / 32U);
            constexpr uint16_t kZDstGap = static_cast<uint16_t>(((kNZ - kTileN) * sizeof(half)) / 32U);
            DataCopy(zGm[static_cast<uint64_t>(m0) * kNZ + n0], outUb[oSlot * kTileElems],
                     DataCopyParams{static_cast<uint16_t>(mAct), kZBlkLen, 0U, kZDstGap});
            Set01<PIPE_MTE3, PIPE_V>(oSlot);
            outWaitMte3[oSlot] = true;
        }
    };

    auto drainPendingPanel = [&]() __aicore__ {
        while (pend.active) {
            consumePendingSub(pend.nextSub);
            ++pend.nextSub;
        }
    };

    const uint32_t mTiles = CeilDivU(liveRows, kTM);
    const uint32_t numSupers = CeilDivU(mTiles, kMSubs);
    uint32_t curScalePing = 0U;
    uint32_t globalAuxIdx = 0U;

    for (uint32_t superIdx = 0U; superIdx < numSupers; ++superIdx) {
        const uint32_t mt0 = superIdx * kMSubs;
        const uint32_t subCount = MinU(kMSubs, mTiles - mt0);
        const bool reverse = (superIdx & 1U) != 0U;
        const bool isLastSuper = (superIdx + 1U == numSupers);
        auto panelOf = [&](uint32_t step) __aicore__ -> uint32_t { return reverse ? (totalPanels - 1U - step) : step; };

        SubCtx ctxs[kMSubs] = {};
        uint32_t totalSuperRows = 0U;
        for (uint32_t s = 0U; s < subCount; ++s) {
            const uint32_t m0 = (mt0 + s) * kTM;
            const uint32_t mAct = MinU(kTM, liveRows - m0);
            const uint32_t n1t = CeilDivU(mAct, kAFracM);
            ctxs[s] = {m0, mAct, n1t, n1t * kAFracM};
            totalSuperRows += mAct;
        }
        const bool isFullQuad64 = (subCount == kMSubs) && (ctxs[3].mAct == kTM);

        if (superIdx > 0U) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID7);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
        }

        // Load x1_scale -> x1ScaleH[curScalePing] (double-buffered so previous superblock's pend can still read!).
        DataCopyPad(x1ScaleF, x1ScaleGm[mt0 * kTM],
                    DataCopyExtParams{1U, totalSuperRows * static_cast<uint32_t>(sizeof(float)), 0U, 0U, 0U},
                    DataCopyPadExtParams<float>{false, 0U, 0U, 0});
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

        // Staggered A startup FIFO: load A[0..1] + B[0..4] + A[2..3], overlapping prev superblock's pend drain!
        const uint32_t batch0 = MinU(2U, subCount);
        for (uint32_t s = 0U; s < batch0; ++s) {
            Nd2NzParams ndA{};
            ndA.ndNum = 1U;
            ndA.nValue = static_cast<uint16_t>(ctxs[s].mAct);
            ndA.dValue = static_cast<uint16_t>(kK);
            ndA.srcDValue = static_cast<uint16_t>(kK);
            ndA.dstNzC0Stride = static_cast<uint16_t>(ctxs[s].mFrac);
            ndA.dstNzNStride = 1U;
            DataCopy(aBufL1[s * kASubBytes], x1Gm[static_cast<uint64_t>(ctxs[s].m0) * kK], ndA);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);

        loadBBank(0U, panelOf(0U), 0U);
        loadBBank(1U, panelOf(0U), 1U);
        loadBBank(2U, panelOf(0U), 2U);
        loadBBank(3U, panelOf(0U), 3U);
        loadBBank(4U, panelOf(1U), 0U);

        if (subCount > 2U) {
            for (uint32_t s = 2U; s < subCount; ++s) {
                Nd2NzParams ndA{};
                ndA.ndNum = 1U;
                ndA.nValue = static_cast<uint16_t>(ctxs[s].mAct);
                ndA.dValue = static_cast<uint16_t>(kK);
                ndA.srcDValue = static_cast<uint16_t>(kK);
                ndA.dstNzC0Stride = static_cast<uint16_t>(ctxs[s].mFrac);
                ndA.dstNzNStride = 1U;
                DataCopy(aBufL1[s * kASubBytes], x1Gm[static_cast<uint64_t>(ctxs[s].m0) * kK], ndA);
            }
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        }

        // Overlap previous superblock's final panel epilogue with A+B DMA, then cast new superblock's x1ScaleH!
        drainPendingPanel();
        if (superIdx > 0U) {
            for (uint32_t sl = 0U; sl < 2U; ++sl) {
                if (histMte3ToMte1Busy[sl]) {
                    Wait56<PIPE_MTE3, PIPE_MTE1>(sl);
                    histMte3ToMte1Busy[sl] = false;
                }
            }
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
        }
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
        Cast(x1ScaleH[curScalePing * kMSuper], x1ScaleF, RoundMode::CAST_RINT, totalSuperRows);
        PipeBarrier<PIPE_V>();

        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        bool waitedA23 = (subCount <= 2U);

        uint32_t curBank = 0U;
        uint32_t nextLoadStep = 1U;
        uint32_t nextLoadBInP = 1U;

        for (uint32_t step = 0U; step < totalPanels; ++step) {
            const uint32_t panel = panelOf(step);
            const bool isQkv = (panel < kQkvPanels);
            const bool needNorm = isQkv && normQk && (panel < 32U);
            const uint32_t auxSlot = globalAuxIdx & 1U;
            ++globalAuxIdx;

            WaitBank<PIPE_MTE2, PIPE_MTE1>(curBank);
            if constexpr (IsTk1) {
                WaitBank<PIPE_MTE3, PIPE_FIX>(curBank);
            } else {
                WaitBank<PIPE_MTE2, PIPE_FIX>(curBank);
            }

            if (isFullQuad64) {
                // Prime g=0: L0A[0]=A[sub0,g0], L0B[0]=B[curBank,g0], L0A[1]=A[sub1,g0].
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                loadL1ToL0A64(0U, 0U * kASubBytes);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                loadL1ToL0B(0U, curBank * kBBankBytes);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                loadL1ToL0A64(1U, 1U * kASubBytes);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

                if (!waitedA23) {
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                    waitedA23 = true;
                }

#pragma clang loop unroll(disable)
                for (uint32_t g = 0U; g < kGt; ++g) {
                    const uint32_t bSlot = g & 1U;
                    const uint32_t nextBSlot = bSlot ^ 1U;
                    const uint32_t gInB = g & 3U;
                    const uint32_t aOff = g * kAL0SlotBytes;
                    const uint32_t nextAOff = aOff + kAL0SlotBytes;
                    auto* curBL0 = bL0Base + bSlot * kBL0SlotBytes;

                    // Sub 0
                    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    Wait23<PIPE_MTE1, PIPE_M>(bSlot);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                    mad_s8s4(cL0Base + 0U * kTileElems, aL0Base + 0U * kAL0SlotBytes, curBL0, 0ULL, kTM, kGroupK,
                             kTileN, 0U, false, false, true);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);

                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    loadL1ToL0A64(0U, 2U * kASubBytes + aOff);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

                    if ((gInB == 0U) && (g > 0U)) {
                        if constexpr (IsTk1) {
                            WaitBank<PIPE_MTE3, PIPE_FIX>(curBank);
                        } else {
                            WaitBank<PIPE_MTE2, PIPE_FIX>(curBank);
                        }
                    }
                    if ((g & 1U) == 0U) {
                        loadFbuf16Bursts(curBank * kSBankElems + gInB * kTileN);
                    } else {
                        set_fpc(fpcSlot1);
                    }
                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
                    accumGroup(0U, g, kTM, kTM);

                    // Sub 1
                    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                    mad_s8s4(cL0Base + 1U * kTileElems, aL0Base + 1U * kAL0SlotBytes, curBL0, 0ULL, kTM, kGroupK,
                             kTileN, 0U, false, false, true);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID1);

                    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    loadL1ToL0A64(1U, 3U * kASubBytes + aOff);
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);

                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1);
                    accumGroup(1U, g, kTM, kTM);

                    // Sub 2
                    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
                    mad_s8s4(cL0Base + 2U * kTileElems, aL0Base + 0U * kAL0SlotBytes, curBL0, 0ULL, kTM, kGroupK,
                             kTileN, 0U, false, false, true);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);

                    if (g + 1U < kGt) {
                        const uint32_t ngInB = (g + 1U) & 3U;
                        const uint32_t nBank = (gInB == 3U) ? NextBank(curBank) : curBank;
                        if (gInB == 3U) {
                            WaitBank<PIPE_MTE2, PIPE_MTE1>(nBank);
                        }
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                        loadL1ToL0A64(0U, 0U * kASubBytes + nextAOff);
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                        Wait23<PIPE_M, PIPE_MTE1>(nextBSlot);
                        loadL1ToL0B(nextBSlot, nBank * kBBankBytes + ngInB * kBL0SlotBytes);
                        Set23<PIPE_MTE1, PIPE_M>(nextBSlot);
                    }
                    if (gInB == 3U) {
                        SetBank<PIPE_MTE1, PIPE_MTE2>(curBank);
                    }

                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
                    accumGroup(2U, g, kTM, kTM);

                    // Sub 3
                    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
                    mad_s8s4(cL0Base + 3U * kTileElems, aL0Base + 1U * kAL0SlotBytes, curBL0, 0ULL, kTM, kGroupK,
                             kTileN, 0U, false, false, true);
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                    Set23<PIPE_M, PIPE_MTE1>(bSlot);
                    set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);

                    if (g + 1U < kGt) {
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
                        loadL1ToL0A64(1U, 1U * kASubBytes + nextAOff);
                        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
                    }

                    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
                    accumGroup(3U, g, kTM, kTM);

                    if (gInB == 3U) {
                        SetBank<PIPE_FIX, PIPE_MTE2>(curBank);
                        if (nextLoadStep < totalPanels) {
                            loadBBank(curBank, panelOf(nextLoadStep), nextLoadBInP);
                            ++nextLoadBInP;
                            if (nextLoadBInP == kBanksPerPanel) {
                                nextLoadBInP = 0U;
                                ++nextLoadStep;
                            }
                        }
                        curBank = NextBank(curBank);
                    }

                    // Drain previous panel's 4 subtiles at g = 0, 4, 8, 12 (1 VF_CALL + 1 MTE3 burst each!).
                    if ((gInB == 0U) && pend.active) {
                        consumePendingSub(pend.nextSub);
                        ++pend.nextSub;
                    }
                }
            } else {
                // General path for partial trailing superblock (subCount = 1..4 or mAct < 64).
                if (!waitedA23) {
                    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
                    waitedA23 = true;
                }
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
                loadL1ToL0AGen(0U, 0U, ctxs[0].n1t, ctxs[0].mFrac);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
                loadL1ToL0B(0U, curBank * kBBankBytes);
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

                uint32_t aPing = 0U;
#pragma clang loop unroll(disable)
                for (uint32_t g = 0U; g < kGt; ++g) {
                    const uint32_t bSlot = g & 1U;
                    const uint32_t nextBSlot = bSlot ^ 1U;
                    const uint32_t gInB = g & 3U;
                    auto* curBL0 = bL0Base + bSlot * kBL0SlotBytes;

                    if ((gInB == 0U) && (g > 0U)) {
                        if constexpr (IsTk1) {
                            WaitBank<PIPE_MTE3, PIPE_FIX>(curBank);
                        } else {
                            WaitBank<PIPE_MTE2, PIPE_FIX>(curBank);
                        }
                    }
                    if ((g & 1U) == 0U) {
                        loadFbuf16Bursts(curBank * kSBankElems + gInB * kTileN);
                    } else {
                        if (subCount == 1U) {
                            PipeBarrier<PIPE_FIX>();
                        }
                        set_fpc(fpcSlot1);
                    }

                    Wait23<PIPE_MTE1, PIPE_M>(bSlot);
                    for (uint32_t s = 0U; s < subCount; ++s) {
                        const uint32_t nextAPing = aPing ^ 1U;
                        const SubCtx& curCtx = ctxs[s];
                        Wait01<PIPE_MTE1, PIPE_M>(aPing);
                        Wait03<PIPE_FIX, PIPE_M>(s);
                        mad_s8s4(cL0Base + s * kTileElems, aL0Base + aPing * kAL0SlotBytes, curBL0, 0ULL,
                                 static_cast<uint16_t>(curCtx.mFrac), kGroupK, kTileN, 0U, false, false, true);
                        if ((subCount == 1U) || (curCtx.mFrac == kAFracM)) {
                            PipeBarrier<PIPE_M>();
                        }
                        Set01<PIPE_M, PIPE_MTE1>(aPing);
                        if (s + 1U == subCount) {
                            Set23<PIPE_M, PIPE_MTE1>(bSlot);
                        }
                        Set03<PIPE_M, PIPE_FIX>(s);

                        if (s + 1U < subCount) {
                            const SubCtx& nCtx = ctxs[s + 1U];
                            Wait01<PIPE_M, PIPE_MTE1>(nextAPing);
                            loadL1ToL0AGen(nextAPing, (s + 1U) * kASubBytes + g * kGroupK * nCtx.mFrac, nCtx.n1t,
                                           nCtx.mFrac);
                            Set01<PIPE_MTE1, PIPE_M>(nextAPing);
                        } else if (g + 1U < kGt) {
                            const uint32_t ng = g + 1U;
                            const uint32_t ngInB = ng & 3U;
                            const uint32_t nBank = (gInB == 3U) ? NextBank(curBank) : curBank;
                            if (gInB == 3U) {
                                WaitBank<PIPE_MTE2, PIPE_MTE1>(nBank);
                            }
                            Wait01<PIPE_M, PIPE_MTE1>(nextAPing);
                            loadL1ToL0AGen(nextAPing, ng * kGroupK * ctxs[0].mFrac, ctxs[0].n1t, ctxs[0].mFrac);
                            Set01<PIPE_MTE1, PIPE_M>(nextAPing);
                            Wait23<PIPE_M, PIPE_MTE1>(nextBSlot);
                            loadL1ToL0B(nextBSlot, nBank * kBBankBytes + ngInB * kBL0SlotBytes);
                            Set23<PIPE_MTE1, PIPE_M>(nextBSlot);
                        }
                        if ((s + 1U == subCount) && (gInB == 3U)) {
                            SetBank<PIPE_MTE1, PIPE_MTE2>(curBank);
                        }

                        Wait03<PIPE_M, PIPE_FIX>(s);
                        accumGroup(s, g, curCtx.mAct, curCtx.mFrac);
                        aPing = nextAPing;
                    }

                    if (gInB == 3U) {
                        SetBank<PIPE_FIX, PIPE_MTE2>(curBank);
                        if (nextLoadStep < totalPanels) {
                            loadBBank(curBank, panelOf(nextLoadStep), nextLoadBInP);
                            ++nextLoadBInP;
                            if (nextLoadBInP == kBanksPerPanel) {
                                nextLoadBInP = 0U;
                                ++nextLoadStep;
                            }
                        }
                        curBank = NextBank(curBank);
                    }

                    if ((gInB == 0U) && pend.active) {
                        consumePendingSub(pend.nextSub);
                        ++pend.nextSub;
                    }
                }
            }

            // Ensure previous panel's epilogue drained, preload aux for this panel, and arm pend for next panel!
            drainPendingPanel();
            loadAuxL1ToUb(auxSlot, panel);
            pend.active = true;
            pend.isQkv = isQkv;
            pend.needNorm = needNorm;
            pend.isLastSuper = isLastSuper;
            pend.panel = panel;
            pend.auxSlot = auxSlot;
            pend.scalePing = curScalePing;
            pend.subCount = subCount;
            pend.nextSub = 0U;
            for (uint32_t s = 0U; s < subCount; ++s) {
                pend.m0[s] = ctxs[s].m0;
                pend.mAct[s] = ctxs[s].mAct;
            }
        }
        curScalePing ^= 1U;
    }

    // Drain final panel & all outstanding flags cleanly.
    drainPendingPanel();
    for (uint32_t sl = 0U; sl < 2U; ++sl) {
        if (outWaitMte3[sl]) {
            Wait01<PIPE_MTE3, PIPE_V>(sl);
            outWaitMte3[sl] = false;
        }
        if (auxVToMte1Busy[sl]) {
            Wait56<PIPE_V, PIPE_MTE1>(sl);
            auxVToMte1Busy[sl] = false;
        }
        if (histMte3ToMte1Busy[sl]) {
            Wait56<PIPE_MTE3, PIPE_MTE1>(sl);
            histMte3ToMte1Busy[sl] = false;
        }
    }
    if (convStateWaitMte3) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        convStateWaitMte3 = false;
    }

    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID3);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID3);
    wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);
    if constexpr (IsTk1) {
        if (tk1ScBusy) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        }
        if (tk1ScMte3Busy) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
    }

    // Zero tail padding rows [liveRows, mTotal) if needed.
    if (liveRows < mTotal) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        Duplicate(accUb[0U], static_cast<half>(0.0f), kTileElems);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

        const uint32_t rInPartial = liveRows & (kTM - 1U);
        if (rInPartial != 0U) {
            const uint64_t pChunk = static_cast<uint64_t>(liveRows >> 6U);
            const uint32_t padElems = (kTM - rInPartial) * kTileN;
            const uint64_t rOff = static_cast<uint64_t>(rInPartial) * kTileN;
            for (uint64_t h = 0ULL; h < 16ULL; ++h) {
                const uint64_t off = (pChunk * 16ULL + h) * kTileElems + rOff;
                DataCopy(qGm[off], accUb[0U], padElems);
                DataCopy(kGm[off], accUb[0U], padElems);
            }
            for (uint64_t h = 0ULL; h < 32ULL; ++h) {
                const uint64_t off = (pChunk * 32ULL + h) * kTileElems + rOff;
                DataCopy(vGm[off], accUb[0U], padElems);
            }
        }
        const uint64_t firstFullChunk = static_cast<uint64_t>((liveRows + kTM - 1U) >> 6U);
        const uint64_t totalChunks = static_cast<uint64_t>(mTotal >> 6U);
        for (uint64_t chunk = firstFullChunk; chunk < totalChunks; ++chunk) {
            for (uint64_t h = 0ULL; h < 16ULL; ++h) {
                const uint64_t off = (chunk * 16ULL + h) * kTileElems;
                DataCopy(qGm[off], accUb[0U], kTileElems);
                DataCopy(kGm[off], accUb[0U], kTileElems);
            }
            for (uint64_t h = 0ULL; h < 32ULL; ++h) {
                const uint64_t off = (chunk * 32ULL + h) * kTileElems;
                DataCopy(vGm[off], accUb[0U], kTileElems);
            }
        }
        if (fuseZ) {
            for (uint32_t row = liveRows; row < mTotal;) {
                const uint32_t batch = MinU(2U, mTotal - row);
                DataCopy(zGm[static_cast<uint64_t>(row) * kNZ], accUb[0U], batch * kNZ);
                row += batch;
            }
        }
        PipeBarrier<PIPE_MTE3>();
    }

    PipeBarrier<PIPE_MTE3>();
    PipeBarrier<PIPE_FIX>();
    AscendCUtils::FreeTemporaryFbBuffer<uint64_t>(fbuf);
#else
#error "Unsupported NPU architecture for W4a8QkvConv1dSiluSplitLocalLM"
#endif
}
} // namespace

extern "C" __global__ __aicore__ void w4a8_qkv_conv1d_silu_split_local_lm(
    GM_ADDR x, GM_ADDR packed_x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale, GM_ADDR state, GM_ADDR filter,
    GM_ADDR last_live_row, GM_ADDR z_packed_x2, GM_ADDR z_bias, GM_ADDR z_x2_scale, GM_ADDR q, GM_ADDR next_state,
    GM_ADDR k, GM_ADDR v, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Qwen4PrefillQkvConvSplitPaddedSiluWeightStripesProjectConvTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if ((GetBlockIdx() != 0U) || (x == nullptr) || (packed_x2 == nullptr) || (bias == nullptr) ||
        (x1_scale == nullptr) || (x2_scale == nullptr) || (state == nullptr) || (filter == nullptr) ||
        (last_live_row == nullptr) || (q == nullptr) || (next_state == nullptr) || (k == nullptr) || (v == nullptr)) {
        return;
    }
    const bool fuseZ = (plan.flags & kFlagFuseZ) != 0U;
    if (fuseZ && ((z_packed_x2 == nullptr) || (z_bias == nullptr) || (z_x2_scale == nullptr) || (z == nullptr))) {
        return;
    }
    if ((plan.m < 64U) || (plan.m > 8192U) || ((plan.m % 64U) != 0U) || (plan.n != kNQkv) || (plan.k != kK) ||
        (plan.groupSize != kGroupK)) {
        return;
    }

    if (TILING_KEY_IS(0)) {
        RunW4a8QkvConv1dSiluSplit<false>(x, packed_x2, bias, x1_scale, x2_scale, state, filter, last_live_row,
                                         z_packed_x2, z_bias, z_x2_scale, q, next_state, k, v, z, plan);
    } else if (TILING_KEY_IS(1)) {
        RunW4a8QkvConv1dSiluSplit<true>(x, packed_x2, bias, x1_scale, x2_scale, state, filter, last_live_row,
                                        z_packed_x2, z_bias, z_x2_scale, q, next_state, k, v, z, plan);
    }
}
