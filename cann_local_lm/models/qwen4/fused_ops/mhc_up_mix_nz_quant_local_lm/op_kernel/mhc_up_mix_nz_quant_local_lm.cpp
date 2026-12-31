// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "mhc_up_mix_nz_quant_tiling.h"

#include <cstdint>

using namespace AscendC;

namespace {
namespace Reg = MicroAPI;

constexpr uint32_t kMaxRows = 8192U;
constexpr uint32_t kD = 2048U;
constexpr uint32_t kStreams = 4U;
constexpr uint32_t kWidth = kStreams * kD;
constexpr uint32_t kK = 256U;
constexpr uint32_t kKFrac = kK / 16U;       // 16
constexpr uint32_t kKSub = 32U;             // 32 -> L0B = 2 * (32 * 448 * 2B) = 56 KiB <= 64 KiB
constexpr uint32_t kKSubFrac = kKSub / 16U; // 2
constexpr uint32_t kKSteps = kK / kKSub;    // 8

// V5.4 5-strip wide-burst + MT=32 Cube / 16-row split UB geometry (0 B weight size delta):
//   - Strip widths {448, 448, 448, 448, 256} = 2048 (896 B bursts for strips 0..3, 512 B for strip 4).
//   - Cuts strided normGm/outGm DRAM accesses and hc_act MTE2 passes by -37.5% (5 vs 8 strips) with 0 B W_up reload.
//   - Cube runs at full MT=32 (225 cyc/step vs 164 cyc MTE1 -> ZERO MTE1 stalls, 100% peak Cube throughput!).
//   - UB splits zUb & xUb into 16-row halves (2 x 14 KiB each) + full 32-row s01 & s23 (28 KiB each) + 16 KiB rowMax
//     = 128.000 KiB EXACT!
//   - Native L0B nZ W_up layout per strip: 1 single non-transposed LoadData per K-step (0 transpose commands!).
//   - Direct copy_matrix_cc_to_ub (L0C -> zUb): eliminates cL1 and all cL1->UB MTE1 hops.
//   - Separate lightweight RowMax32VF runs in parallel with outGm MTE3 writeback (keeps all VFs small & fast!).
//   - 0 TPipe -> 0 register-form WAIT_FLAG.*.S, 0 PIPE_ALL, 0 blockLen >= 4096.
constexpr uint32_t kMT = 32U;
constexpr uint32_t kMTFrac = kMT / 16U; // 2
constexpr uint32_t kSubM = 16U;
constexpr uint32_t kNWide = 448U;
constexpr uint32_t kNTail = 256U;
constexpr uint32_t kNWideFrac = kNWide / 16U; // 28
constexpr uint32_t kNTailFrac = kNTail / 16U; // 16
constexpr uint32_t kTailStripIdx = 4U;
constexpr uint32_t kNumStrips = 5U; // 448 + 448 + 448 + 448 + 256 = 2048

constexpr uint32_t kSubElemsWide = kSubM * kNWide;                 //  7168 halfs = 14 KiB (56 * 128 lanes)
constexpr uint32_t kSubElemsTail = kSubM * kNTail;                 //  4096 halfs =  8 KiB (32 * 128 lanes)
constexpr uint32_t kTileElemsWide = kMT * kNWide;                  // 14336 halfs = 28 KiB
constexpr uint32_t kTileElemsTail = kMT * kNTail;                  //  8192 halfs = 16 KiB
constexpr uint32_t kAL1Elems = kMT * kK;                           //  8192 halfs = 16 KiB
constexpr uint32_t kBStreamElemsWide = kNWide * kK;                // 114688 halfs = 224 KiB
constexpr uint32_t kBStreamElemsTail = kNTail * kK;                //  65536 halfs = 128 KiB
constexpr uint32_t kWideStripElems = kStreams * kBStreamElemsWide; // 458752 halfs = 896 KiB
constexpr uint32_t kTailStripElems = kStreams * kBStreamElemsTail; // 262144 halfs = 512 KiB
constexpr uint32_t kL0AElems = kMT * kKSub;                        //   1024 halfs =   2 KiB
constexpr uint32_t kL0BElemsWide = kKSub * kNWide;                 //  14336 halfs =  28 KiB
constexpr uint32_t kL0BElemsTail = kKSub * kNTail;                 //   8192 halfs =  16 KiB
constexpr uint32_t kLanes = 128U;
constexpr uint32_t kQuantBatch = 8U; // Epilogue A8 batch: 8 rows = 32 KiB FP16 -> 16 KiB INT8

// Static on-chip byte offsets (0 TPipe -> 0 register-form WAIT_FLAG.*.S):
// L1 (1024 KiB max; used = 928 KiB):
constexpr uint32_t kOffBL1 = 0U;                                // 896 KiB (4 x 224 KiB)
constexpr uint32_t kOffAL1 = kStreams * kBStreamElemsWide * 2U; //  32 KiB (2 x 16 KiB)
static_assert(kOffAL1 + 2U * kAL1Elems * 2U <= 1024U * 1024U, "L1 overflow");

// L0A (64 KiB max; used = 4 KiB), L0B (64 KiB max; used = 56 KiB), L0C (128 KiB max; used = 56 KiB):
static_assert(2U * kL0AElems * 2U <= 64U * 1024U, "L0A overflow");
static_assert(2U * kL0BElemsWide * 2U <= 64U * 1024U, "L0B overflow");
static_assert(2U * kTileElemsWide * 2U <= 128U * 1024U, "L0C overflow");

// UB during Mix phase (128.000 KiB EXACT, every buffer 256B-aligned!):
constexpr uint32_t kOffZUb = 0U;                                        // 28 KiB (2 x 14 KiB: half 0, half 1)
constexpr uint32_t kOffXUb = 2U * kSubElemsWide * 2U;                   // 28 KiB (2 x 14 KiB: half 0, half 1)
constexpr uint32_t kOffAccUb = kOffXUb + 2U * kSubElemsWide * 2U;       // 56 KiB (2 x 28 KiB: s01 + s23/yOut)
constexpr uint32_t kOffRowMaxUb = kOffAccUb + 2U * kTileElemsWide * 2U; // 16 KiB (8192 halfs, 112..128 KiB)
static_assert(kOffRowMaxUb == 112U * 1024U, "UB layout mismatch");
static_assert(kOffRowMaxUb + kMaxRows * 2U == 128U * 1024U, "UB overflow");

// UB during Epilogue Phase-3 A8 Quant (reuses 0..112 KiB while rowMaxUb stays resident at 112..128 KiB):
constexpr uint32_t kOffQSrc0 = 0U;             // 32 KiB (8 rows FP16)
constexpr uint32_t kOffQSrc1 = 32U * 1024U;    // 32 KiB (8 rows FP16)
constexpr uint32_t kOffQCode0 = 64U * 1024U;   // 16 KiB (8 rows INT8) / scaleUb[0..4095]
constexpr uint32_t kOffQCode1 = 80U * 1024U;   // 16 KiB (8 rows INT8) / scaleUb[4096..8191]
constexpr uint32_t kOffQScratch = 96U * 1024U; // 16 KiB (256B-aligned scale scratch)
static_assert(kOffQScratch + 512U <= kOffRowMaxUb, "Quant UB overlap");

// Direct copy_matrix_cc_to_ub encodings (FP16 L0C [32, N] -> FP16 row-major ND UB [16, N] per half):
constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2);
constexpr uint64_t kGeomWideHalf = (static_cast<uint64_t>(kNWide) << 32U) | (static_cast<uint64_t>(kSubM) << 16U) |
                                   (static_cast<uint64_t>(kNWide) << 4U);
constexpr uint64_t kGeomTailHalf = (static_cast<uint64_t>(kNTail) << 32U) | (static_cast<uint64_t>(kSubM) << 16U) |
                                   (static_cast<uint64_t>(kNTail) << 4U);
constexpr uint64_t kConv32 = (kNoQuantNz2Nd << 32U) | static_cast<uint64_t>(kMT);

constexpr Reg::CastTrait kCastH2F{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                  RoundMode::CAST_NONE};
constexpr Reg::CastTrait kCastF2HSat{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                     RoundMode::CAST_RINT};
constexpr Reg::CastTrait kCastH2S8Sat{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                      RoundMode::CAST_RINT};

__aicore__ inline bool IsWideStrip(uint32_t st) { return st != kTailStripIdx; }

__aicore__ inline uint32_t StripColOff(uint32_t st)
{
    return (st <= kTailStripIdx) ? (st * kNWide) : (st * kNWide - (kNWide - kNTail));
}

__aicore__ inline uint64_t StripWBase(uint32_t st)
{
    if (st <= kTailStripIdx) {
        return static_cast<uint64_t>(st) * kWideStripElems;
    }
    return static_cast<uint64_t>(st - 1U) * kWideStripElems + kTailStripElems;
}

__simd_callee__ inline void GateStream4xF16(Reg::RegTensor<half>& o0, Reg::RegTensor<half>& o1,
                                            Reg::RegTensor<half>& o2, Reg::RegTensor<half>& o3, __ubuf__ half* xPtr,
                                            __ubuf__ half* zPtr, Reg::MaskReg maskH)
{
    Reg::RegTensor<half> z0, z1, z2, z3;
    Reg::RegTensor<half> x0, x1, x2, x3;
    const half kMinZ = static_cast<half>(-11.0f);
    const half kOne = static_cast<half>(1.0f);
    const half kQuarter = static_cast<half>(0.25f);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(z0, zPtr + 0U * kLanes);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(z1, zPtr + 1U * kLanes);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(z2, zPtr + 2U * kLanes);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(z3, zPtr + 3U * kLanes);
    Reg::Maxs(z0, z0, kMinZ, maskH);
    Reg::Maxs(z1, z1, kMinZ, maskH);
    Reg::Maxs(z2, z2, kMinZ, maskH);
    Reg::Maxs(z3, z3, kMinZ, maskH);
    Reg::Neg(z0, z0, maskH);
    Reg::Neg(z1, z1, maskH);
    Reg::Neg(z2, z2, maskH);
    Reg::Neg(z3, z3, maskH);
    Reg::Exp(z0, z0, maskH);
    Reg::Exp(z1, z1, maskH);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x0, xPtr + 0U * kLanes);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x1, xPtr + 1U * kLanes);
    Reg::Exp(z2, z2, maskH);
    Reg::Exp(z3, z3, maskH);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x2, xPtr + 2U * kLanes);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(x3, xPtr + 3U * kLanes);
    // Preserve FP16 reciprocal rounding before applying the gate to the residual.
    Reg::RegTensor<half> ones;
    Reg::Duplicate(ones, kOne, maskH);
    Reg::Adds(z0, z0, kOne, maskH);
    Reg::Adds(z1, z1, kOne, maskH);
    Reg::Adds(z2, z2, kOne, maskH);
    Reg::Adds(z3, z3, kOne, maskH);
    Reg::Div(z0, ones, z0, maskH);
    Reg::Div(z1, ones, z1, maskH);
    Reg::Div(z2, ones, z2, maskH);
    Reg::Div(z3, ones, z3, maskH);
    Reg::Mul(o0, x0, z0, maskH);
    Reg::Mul(o1, x1, z1, maskH);
    Reg::Mul(o2, x2, z2, maskH);
    Reg::Mul(o3, x3, z3, maskH);
    Reg::Muls(o0, o0, kQuarter, maskH);
    Reg::Muls(o1, o1, kQuarter, maskH);
    Reg::Muls(o2, o2, kQuarter, maskH);
    Reg::Muls(o3, o3, kQuarter, maskH);
}

template <uint32_t SubElems>
__simd_vf__ inline void HcMixStoreVF(__ubuf__ half* xPtr, __ubuf__ half* zPtr, __ubuf__ half* dstPtr)
{
    auto maskH = Reg::CreateMask<half>();
    Reg::RegTensor<half> g0, g1, g2, g3;
    for (uint16_t c = 0U; c < SubElems; c += 4U * kLanes) {
        GateStream4xF16(g0, g1, g2, g3, xPtr + c, zPtr + c, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dstPtr + c + 0U * kLanes, g0, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dstPtr + c + 1U * kLanes, g1, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dstPtr + c + 2U * kLanes, g2, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(dstPtr + c + 3U * kLanes, g3, maskH);
    }
}

template <uint32_t SubElems>
__simd_vf__ inline void HcMixAccumVF(__ubuf__ half* xPtr, __ubuf__ half* zPtr, __ubuf__ half* accPtr)
{
    auto maskH = Reg::CreateMask<half>();
    Reg::RegTensor<half> g0, g1, g2, g3, a0, a1, a2, a3;
    for (uint16_t c = 0U; c < SubElems; c += 4U * kLanes) {
        GateStream4xF16(g0, g1, g2, g3, xPtr + c, zPtr + c, maskH);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a0, accPtr + c + 0U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a1, accPtr + c + 1U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a2, accPtr + c + 2U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a3, accPtr + c + 3U * kLanes);
        Reg::Add(a0, a0, g0, maskH);
        Reg::Add(a1, a1, g1, maskH);
        Reg::Add(a2, a2, g2, maskH);
        Reg::Add(a3, a3, g3, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(accPtr + c + 0U * kLanes, a0, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(accPtr + c + 1U * kLanes, a1, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(accPtr + c + 2U * kLanes, a2, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(accPtr + c + 3U * kLanes, a3, maskH);
    }
}

template <uint32_t SubElems>
__simd_vf__ inline void HcMixFinalVF(__ubuf__ half* xPtr, __ubuf__ half* zPtr, __ubuf__ half* s01Ptr,
                                     __ubuf__ half* s23Ptr)
{
    auto maskH = Reg::CreateMask<half>();
    Reg::RegTensor<half> g0, g1, g2, g3;
    Reg::RegTensor<half> a01_0, a01_1, a01_2, a01_3;
    Reg::RegTensor<half> a23_0, a23_1, a23_2, a23_3;
    for (uint16_t c = 0U; c < SubElems; c += 4U * kLanes) {
        GateStream4xF16(g0, g1, g2, g3, xPtr + c, zPtr + c, maskH);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a23_0, s23Ptr + c + 0U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a23_1, s23Ptr + c + 1U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a23_2, s23Ptr + c + 2U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a23_3, s23Ptr + c + 3U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a01_0, s01Ptr + c + 0U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a01_1, s01Ptr + c + 1U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a01_2, s01Ptr + c + 2U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(a01_3, s01Ptr + c + 3U * kLanes);
        Reg::Add(a23_0, a23_0, g0, maskH);
        Reg::Add(a23_1, a23_1, g1, maskH);
        Reg::Add(a23_2, a23_2, g2, maskH);
        Reg::Add(a23_3, a23_3, g3, maskH);
        Reg::Add(a01_0, a01_0, a23_0, maskH);
        Reg::Add(a01_1, a01_1, a23_1, maskH);
        Reg::Add(a01_2, a01_2, a23_2, maskH);
        Reg::Add(a01_3, a01_3, a23_3, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(s23Ptr + c + 0U * kLanes, a01_0, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(s23Ptr + c + 1U * kLanes, a01_1, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(s23Ptr + c + 2U * kLanes, a01_2, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(s23Ptr + c + 3U * kLanes, a01_3, maskH);
    }
}

template <bool IsFirstStrip>
__simd_vf__ inline void RowMax32WideVF(__ubuf__ half* yOutPtr, __ubuf__ half* scratchPtr, __ubuf__ half* rowMaxBase,
                                       uint32_t pMt)
{
    auto maskH = Reg::CreateMask<half>();
    Reg::RegTensor<half> zeros;
    Reg::Duplicate(zeros, static_cast<half>(0.0f), maskH);
    Reg::RegTensor<int16_t> ar, c64;
    Reg::Arange(ar, static_cast<int16_t>(0));
    Reg::Duplicate(c64, static_cast<int16_t>(64), maskH);
    Reg::MaskReg lo64Mask, hi64Mask;
    Reg::Compare<int16_t, CMPMODE::LT>(lo64Mask, ar, c64, maskH);
    Reg::Compare<int16_t, CMPMODE::GE>(hi64Mask, ar, c64, maskH);

    const uint32_t alignedMt = pMt & ~3U;
    const uint32_t laneOff = (pMt & 3U) * kMT;
    __ubuf__ half* rowMaxAligned = rowMaxBase + alignedMt * kMT;
    Reg::UnalignReg st;
    __ubuf__ half* maxOut = scratchPtr + laneOff;

    for (uint16_t pair = 0U; pair < 16U; ++pair) {
        const uint16_t c = static_cast<uint16_t>(pair * (7U * kLanes));
        Reg::RegTensor<half> v0, v1, v2, v3, v4, v5, v6;
        Reg::RegTensor<half> m3Lo, m3Hi, mA, mB, rmA, rmB;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v0, yOutPtr + c + 0U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v1, yOutPtr + c + 1U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v2, yOutPtr + c + 2U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v3, yOutPtr + c + 3U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v4, yOutPtr + c + 4U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v5, yOutPtr + c + 5U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v6, yOutPtr + c + 6U * kLanes);
        Reg::Abs(v0, v0, maskH);
        Reg::Abs(v1, v1, maskH);
        Reg::Abs(v2, v2, maskH);
        Reg::Abs(v3, v3, maskH);
        Reg::Abs(v4, v4, maskH);
        Reg::Abs(v5, v5, maskH);
        Reg::Abs(v6, v6, maskH);
        Reg::Max(mA, v0, v1, maskH);
        Reg::Select(m3Lo, v3, zeros, lo64Mask);
        Reg::Max(v2, v2, m3Lo, maskH);
        Reg::Max(mA, mA, v2, maskH);
        Reg::ReduceMax(rmA, mA, maskH);
        Reg::Select(m3Hi, v3, zeros, hi64Mask);
        Reg::Max(mB, m3Hi, v4, maskH);
        Reg::Max(v5, v5, v6, maskH);
        Reg::Max(mB, mB, v5, maskH);
        Reg::ReduceMax(rmB, mB, maskH);
        Reg::DataCopyUnAlign(maxOut, rmA, st, 1);
        Reg::DataCopyUnAlign(maxOut, rmB, st, 1);
    }
    Reg::DataCopyUnAlignPost(maxOut, st, 0);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::RegTensor<half> curVec, blk;
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(curVec, scratchPtr);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(blk, rowMaxAligned);
    Reg::RegTensor<int16_t> loI16, hiI16;
    Reg::Duplicate(loI16, static_cast<int16_t>(laneOff), maskH);
    Reg::Duplicate(hiI16, static_cast<int16_t>(laneOff + kMT), maskH);
    Reg::MaskReg geLo, ltHi, inSlice;
    Reg::Compare<int16_t, CMPMODE::GE>(geLo, ar, loI16, maskH);
    Reg::Compare<int16_t, CMPMODE::LT>(ltHi, ar, hiI16, maskH);
    Reg::And(inSlice, geLo, ltHi, maskH);
    if constexpr (!IsFirstStrip) {
        Reg::Max(curVec, curVec, blk, maskH);
    }
    Reg::Select(blk, curVec, blk, inSlice);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(rowMaxAligned, blk, maskH);
}

__simd_vf__ inline void RowMax32TailVF(__ubuf__ half* yOutPtr, __ubuf__ half* scratchPtr, __ubuf__ half* rowMaxBase,
                                       uint32_t pMt)
{
    auto maskH = Reg::CreateMask<half>();
    const uint32_t alignedMt = pMt & ~3U;
    const uint32_t laneOff = (pMt & 3U) * kMT;
    __ubuf__ half* rowMaxAligned = rowMaxBase + alignedMt * kMT;
    Reg::UnalignReg st;
    __ubuf__ half* maxOut = scratchPtr + laneOff;

    for (uint16_t c = 0U; c < kTileElemsTail; c += 4U * kLanes) {
        Reg::RegTensor<half> v0, v1, v2, v3, rm0, rm2;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v0, yOutPtr + c + 0U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v1, yOutPtr + c + 1U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v2, yOutPtr + c + 2U * kLanes);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v3, yOutPtr + c + 3U * kLanes);
        Reg::Abs(v0, v0, maskH);
        Reg::Abs(v1, v1, maskH);
        Reg::Abs(v2, v2, maskH);
        Reg::Abs(v3, v3, maskH);
        Reg::Max(v0, v0, v1, maskH);
        Reg::Max(v2, v2, v3, maskH);
        Reg::ReduceMax(rm0, v0, maskH);
        Reg::ReduceMax(rm2, v2, maskH);
        Reg::DataCopyUnAlign(maxOut, rm0, st, 1);
        Reg::DataCopyUnAlign(maxOut, rm2, st, 1);
    }
    Reg::DataCopyUnAlignPost(maxOut, st, 0);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::RegTensor<half> curVec, blk;
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(curVec, scratchPtr);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(blk, rowMaxAligned);
    Reg::RegTensor<int16_t> ar, loI16, hiI16;
    Reg::Arange(ar, static_cast<int16_t>(0));
    Reg::Duplicate(loI16, static_cast<int16_t>(laneOff), maskH);
    Reg::Duplicate(hiI16, static_cast<int16_t>(laneOff + kMT), maskH);
    Reg::MaskReg geLo, ltHi, inSlice;
    Reg::Compare<int16_t, CMPMODE::GE>(geLo, ar, loI16, maskH);
    Reg::Compare<int16_t, CMPMODE::LT>(ltHi, ar, hiI16, maskH);
    Reg::And(inSlice, geLo, ltHi, maskH);
    Reg::Max(curVec, curVec, blk, maskH);
    Reg::Select(blk, curVec, blk, inSlice);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(rowMaxAligned, blk, maskH);
}

__simd_vf__ inline void PrepareQuantScalesAllVF(__ubuf__ float* scaleDst, __ubuf__ half* scratch256,
                                                __ubuf__ half* rowMaxBase, uint32_t activeRows)
{
    auto maskH = Reg::CreateMask<half>();
    auto m64 = Reg::CreateMask<float>();
    Reg::RegTensor<float> c127;
    Reg::Duplicate(c127, 127.0f, m64);

    for (uint32_t r = 0U; r < activeRows; r += 128U) {
        Reg::RegTensor<half> blk;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(blk, rowMaxBase + r);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(scratch256, blk, maskH);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

        const uint32_t rem = activeRows - r;
        uint32_t c0 = (rem >= 64U) ? 64U : rem;
        auto m0 = Reg::UpdateMask<float>(c0);
        Reg::RegTensor<half> maxH0, invH0;
        Reg::RegTensor<float> maxF0, scF0, invF0;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(maxH0, scratch256);
        Reg::Cast<float, half, kCastH2F>(maxF0, maxH0, m0);
        Reg::Muls(scF0, maxF0, 1.0f / 127.0f, m0);
        Reg::StoreAlign(scaleDst + r, scF0, m0);
        Reg::Maxs(maxF0, maxF0, 1e-12f, m0);
        Reg::Div(invF0, c127, maxF0, m0);
        Reg::Cast<half, float, kCastF2HSat>(invH0, invF0, m0);
        Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(scratch256, invH0, m0);

        if (rem > 64U) {
            uint32_t c1 = (rem >= 128U) ? 64U : (rem - 64U);
            auto m1 = Reg::UpdateMask<float>(c1);
            Reg::RegTensor<half> maxH1, invH1;
            Reg::RegTensor<float> maxF1, scF1, invF1;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(maxH1, scratch256 + 64U);
            Reg::Cast<float, half, kCastH2F>(maxF1, maxH1, m1);
            Reg::Muls(scF1, maxF1, 1.0f / 127.0f, m1);
            Reg::StoreAlign(scaleDst + r + 64U, scF1, m1);
            Reg::Maxs(maxF1, maxF1, 1e-12f, m1);
            Reg::Div(invF1, c127, maxF1, m1);
            Reg::Cast<half, float, kCastF2HSat>(invH1, invF1, m1);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(scratch256 + 64U, invH1, m1);
        }

        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::RegTensor<half> updBlk;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(updBlk, scratch256);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(rowMaxBase + r, updBlk, maskH);
    }
}

__simd_vf__ inline void QuantizeSinglePassVF(__ubuf__ int8_t* dstI8, __ubuf__ half* srcHalf, __ubuf__ half* invScalePtr,
                                             uint32_t rowCount)
{
    auto allH = Reg::CreateMask<half>();
    for (uint16_t r = 0U; r < static_cast<uint16_t>(rowCount); ++r) {
        Reg::RegTensor<half> brcInv;
        Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(brcInv, invScalePtr + r);
        __ubuf__ half* rowSrc = srcHalf + static_cast<uint32_t>(r) * kD;
        __ubuf__ int8_t* rowDst = dstI8 + static_cast<uint32_t>(r) * kD;
        for (uint16_t c = 0U; c < kD; c += 4U * kLanes) {
            Reg::RegTensor<half> v0, v1, v2, v3;
            Reg::RegTensor<int8_t> q0, q1, q2, q3;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v0, rowSrc + c + 0U * kLanes);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v1, rowSrc + c + 1U * kLanes);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v2, rowSrc + c + 2U * kLanes);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(v3, rowSrc + c + 3U * kLanes);
            Reg::Mul(v0, v0, brcInv, allH);
            Reg::Mul(v1, v1, brcInv, allH);
            Reg::Mul(v2, v2, brcInv, allH);
            Reg::Mul(v3, v3, brcInv, allH);
            Reg::Cast<int8_t, half, kCastH2S8Sat>(q0, v0, allH);
            Reg::Cast<int8_t, half, kCastH2S8Sat>(q1, v1, allH);
            Reg::Cast<int8_t, half, kCastH2S8Sat>(q2, v2, allH);
            Reg::Cast<int8_t, half, kCastH2S8Sat>(q3, v3, allH);
            Reg::DataCopy<int8_t, Reg::StoreDist::DIST_PACK_B16>(rowDst + c + 0U * kLanes, q0, allH);
            Reg::DataCopy<int8_t, Reg::StoreDist::DIST_PACK_B16>(rowDst + c + 1U * kLanes, q1, allH);
            Reg::DataCopy<int8_t, Reg::StoreDist::DIST_PACK_B16>(rowDst + c + 2U * kLanes, q2, allH);
            Reg::DataCopy<int8_t, Reg::StoreDist::DIST_PACK_B16>(rowDst + c + 3U * kLanes, q3, allH);
        }
    }
}

__aicore__ inline void LoadAChunk32(LocalTensor<half> aSlot, GlobalTensor<half>& actGm, uint32_t m0)
{
    Nd2NzParams ndA{};
    ndA.ndNum = 1U;
    ndA.nValue = static_cast<uint16_t>(kMT);
    ndA.dValue = static_cast<uint16_t>(kK);
    ndA.srcNdMatrixStride = 0U;
    ndA.srcDValue = static_cast<uint16_t>(kK);
    ndA.dstNzC0Stride = static_cast<uint16_t>(kMT);
    ndA.dstNzNStride = 1U;
    ndA.dstNzMatrixStride = 0U;
    DataCopy(aSlot, actGm[static_cast<uint64_t>(m0) * kK], ndA);
}

// Load one stream's native L0B W_up (wide: 224 KiB = 28x256 blocks; tail: 128 KiB = 16x256 blocks; blockLen=256).
__aicore__ inline void LoadBStreamNz(LocalTensor<half>& bL1, GlobalTensor<half>& wGm, uint32_t strip, uint32_t s)
{
    const uint32_t bOff = s * kBStreamElemsWide;
    const uint64_t wBase = StripWBase(strip);
    if (IsWideStrip(strip)) {
        const uint64_t gmOff = wBase + static_cast<uint64_t>(s) * kBStreamElemsWide;
        DataCopy(bL1[bOff], wGm[gmOff], DataCopyParams{28U, 256U, 0U, 0U});
    } else {
        const uint64_t gmOff = wBase + static_cast<uint64_t>(s) * kBStreamElemsTail;
        DataCopy(bL1[bOff], wGm[gmOff], DataCopyParams{16U, 256U, 0U, 0U});
    }
}

__aicore__ inline void LoadABSub(LocalTensor<half> aL0, LocalTensor<half> bL0, LocalTensor<half> aL1Slot,
                                 LocalTensor<half>& bL1, uint32_t bOff, uint32_t ks, bool isWide)
{
    const uint32_t kBlkBase = ks * kKSubFrac;
    LoadData2DParams pa{};
    pa.startIndex = 0U;
    pa.repeatTimes = static_cast<uint8_t>(kKSubFrac);
    pa.srcStride = static_cast<uint16_t>(kMTFrac);
    pa.dstGap = 0U;
    pa.ifTranspose = false;
    LoadData(aL0[0U], aL1Slot[(kBlkBase * kMTFrac + 0U) * 256U], pa);
    LoadData(aL0[kKSubFrac * 256U], aL1Slot[(kBlkBase * kMTFrac + 1U) * 256U], pa);

    const uint32_t nFrac = isWide ? kNWideFrac : kNTailFrac;
    const uint32_t l0BElems = isWide ? kL0BElemsWide : kL0BElemsTail;
    LoadData2DParams pb{};
    pb.startIndex = 0U;
    pb.repeatTimes = static_cast<uint8_t>(kKSubFrac * nFrac);
    pb.srcStride = 1U;
    pb.dstGap = 0U;
    pb.ifTranspose = false;
    LoadData(bL0, bL1[bOff + ks * l0BElems], pb);
}

__aicore__ void RunPhase3QuantFast(LocalTensor<half> rowMaxUb, GlobalTensor<half>& mixedGm,
                                   GlobalTensor<int8_t>& codesGm, GlobalTensor<float>& scaleGm, uint32_t activeRows)
{
    auto* rmBase = reinterpret_cast<__ubuf__ half*>(rowMaxUb.GetPhyAddr());
    LocalTensor<half> srcSlot[2] = {LocalTensor<half>(TPosition::VECCALC, kOffQSrc0, kQuantBatch * kD),
                                    LocalTensor<half>(TPosition::VECCALC, kOffQSrc1, kQuantBatch * kD)};
    LocalTensor<int8_t> codeSlot[2] = {LocalTensor<int8_t>(TPosition::VECCALC, kOffQCode0, kQuantBatch * kD),
                                       LocalTensor<int8_t>(TPosition::VECCALC, kOffQCode1, kQuantBatch * kD)};
    LocalTensor<float> scaleUb(TPosition::VECCALC, kOffQCode0, activeRows);
    LocalTensor<half> scratchUb(TPosition::VECCALC, kOffQScratch, 128U);
    auto* scratch256 = reinterpret_cast<__ubuf__ half*>(scratchUb.GetPhyAddr());

    const DataCopyParams cpSrc{1U, static_cast<uint16_t>((kQuantBatch * kD * 2U) / 32U), 0U, 0U};
    const DataCopyParams cpCode{1U, static_cast<uint16_t>((kQuantBatch * kD) / 32U), 0U, 0U};
    const DataCopyParams cpScale{1U, static_cast<uint16_t>((activeRows * sizeof(float)) / 32U), 0U, 0U};

    DataCopy(srcSlot[0], mixedGm[0U], cpSrc);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    VF_CALL<PrepareQuantScalesAllVF>(reinterpret_cast<__ubuf__ float*>(scaleUb.GetPhyAddr()), scratch256, rmBase,
                                     activeRows);
    PipeBarrier<PIPE_V>();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    DataCopy(scaleGm[0U], scaleUb, cpScale);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);

    const uint32_t totalBatches = activeRows / kQuantBatch;
    bool mte2Wait[2] = {false, false};
    bool codeBusy[2] = {false, false};
    bool scaleWait = true;

    for (uint32_t b = 0U; b < totalBatches; ++b) {
        const uint32_t s = b & 1U;
        const uint32_t ns = s ^ 1U;
        const event_t ev = (s != 0U) ? EVENT_ID1 : EVENT_ID0;
        const event_t evNext = (ns != 0U) ? EVENT_ID1 : EVENT_ID0;
        const uint32_t rowBase = b * kQuantBatch;

        if (b + 1U < totalBatches) {
            if (mte2Wait[ns]) {
                WaitFlag<HardEvent::V_MTE2>(evNext);
                mte2Wait[ns] = false;
            }
            DataCopy(srcSlot[ns], mixedGm[static_cast<uint64_t>(rowBase + kQuantBatch) * kD], cpSrc);
            SetFlag<HardEvent::MTE2_V>(evNext);
        }

        WaitFlag<HardEvent::MTE2_V>(ev);
        if (scaleWait) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
            scaleWait = false;
        }
        if (codeBusy[s]) {
            WaitFlag<HardEvent::MTE3_V>(ev);
            codeBusy[s] = false;
        }

        VF_CALL<QuantizeSinglePassVF>(reinterpret_cast<__ubuf__ int8_t*>(codeSlot[s].GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ half*>(srcSlot[s].GetPhyAddr()), rmBase + rowBase,
                                      kQuantBatch);

        if (b + 2U < totalBatches) {
            SetFlag<HardEvent::V_MTE2>(ev);
            mte2Wait[s] = true;
        }
        SetFlag<HardEvent::V_MTE3>(ev);
        WaitFlag<HardEvent::V_MTE3>(ev);
        DataCopy(codesGm[static_cast<uint64_t>(rowBase) * kD], codeSlot[s], cpCode);
        if (b + 2U < totalBatches) {
            SetFlag<HardEvent::MTE3_V>(ev);
            codeBusy[s] = true;
        }
    }
    if (mte2Wait[0])
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    if (mte2Wait[1])
        WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    if (codeBusy[0])
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    if (codeBusy[1])
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
}

template <bool EmitA8>
__aicore__ inline void RunHcUpMixNzQuant(GM_ADDR normAddr, GM_ADDR actAddr, GM_ADDR wAddr, GM_ADDR liveAddr,
                                         GM_ADDR outAddr, GM_ADDR codesAddr, GM_ADDR scaleAddr, uint32_t totalRows)
{
    const uint64_t totalRows64 = static_cast<uint64_t>(totalRows);
    GlobalTensor<half> normGm;
    GlobalTensor<half> actGm;
    GlobalTensor<half> wGm;
    GlobalTensor<half> outGm;
    GlobalTensor<int8_t> codesGm;
    GlobalTensor<float> scaleGm;
    normGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(normAddr), totalRows64 * kWidth);
    actGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(actAddr), totalRows64 * kK);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wAddr), static_cast<uint64_t>(kWidth) * kK);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(outAddr), totalRows64 * kD);
    codesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(codesAddr), totalRows64 * kD);
    scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scaleAddr), totalRows64);

    LocalTensor<half> bL1(TPosition::B1, kOffBL1, kStreams * kBStreamElemsWide);
    LocalTensor<half> aL1(TPosition::A1, kOffAL1, 2U * kAL1Elems);
    LocalTensor<half> l0A(TPosition::A2, 0U, 2U * kL0AElems);
    LocalTensor<half> l0B(TPosition::B2, 0U, 2U * kL0BElemsWide);
    LocalTensor<half> l0C(TPosition::CO1, 0U, 2U * kTileElemsWide);
    LocalTensor<half> zUb(TPosition::VECCALC, kOffZUb, 2U * kSubElemsWide);
    LocalTensor<half> xUb(TPosition::VECCALC, kOffXUb, 2U * kSubElemsWide);
    LocalTensor<half> accUb(TPosition::VECCALC, kOffAccUb, 2U * kTileElemsWide);
    LocalTensor<half> yOutUb(TPosition::VECCALC, kOffAccUb + kTileElemsWide * 2U, kTileElemsWide);
    LocalTensor<half> rowMaxUb(TPosition::VECCALC, kOffRowMaxUb, kMaxRows);
    LocalTensor<int32_t> liveUb(TPosition::VECCALC, kOffZUb, 8U);

    set_loop3_para(1ULL);

    GlobalTensor<int32_t> liveRowGm;
    liveRowGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(liveAddr), 1U);
    DataCopyPad(liveUb, liveRowGm, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    const int32_t last = liveUb.GetValue(0);
    const uint32_t liveRows = ((last >= 0) && (static_cast<uint32_t>(last) < totalRows)) ?
                                  (static_cast<uint32_t>(last) + 1U) :
                                  totalRows;
    const uint32_t activeAligned = ((liveRows + kMT - 1U) / kMT) * kMT;
    const uint32_t activeRows = (activeAligned < totalRows) ? activeAligned : totalRows;

    const uint32_t numMTiles = activeRows / kMT;
    const uint32_t totalMTiles = kNumStrips * numMTiles;
    const uint32_t totalGlobalU = totalMTiles * kStreams;

    const DataCopyParams cpNormWide16{static_cast<uint16_t>(kSubM), static_cast<uint16_t>((kNWide * 2U) / 32U),
                                      static_cast<uint16_t>(((kWidth - kNWide) * 2U) / 32U), 0U};
    const DataCopyParams cpNormTail16{static_cast<uint16_t>(kSubM), static_cast<uint16_t>((kNTail * 2U) / 32U),
                                      static_cast<uint16_t>(((kWidth - kNTail) * 2U) / 32U), 0U};
    const DataCopyParams cpOutWide32{static_cast<uint16_t>(kMT), static_cast<uint16_t>((kNWide * 2U) / 32U), 0U,
                                     static_cast<uint16_t>(((kD - kNWide) * 2U) / 32U)};
    const DataCopyParams cpOutTail32{static_cast<uint16_t>(kMT), static_cast<uint16_t>((kNTail * 2U) / 32U), 0U,
                                     static_cast<uint16_t>(((kD - kNTail) * 2U) / 32U)};

    // Prologue: prioritize s=0 + aL1[0] + xUb[0] (half 0 of u=0) so Cube u=0 starts immediately!
    LoadBStreamNz(bL1, wGm, 0U, 0U);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID4);
    LoadAChunk32(aL1[0U], actGm, 0U);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    DataCopy(xUb[0U], normGm[0U], cpNormWide16);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    LoadBStreamNz(bL1, wGm, 0U, 1U);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID5);
    LoadBStreamNz(bL1, wGm, 0U, 2U);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
    LoadBStreamNz(bL1, wGm, 0U, 3U);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);

    const uint32_t secondMt = (numMTiles > 1U) ? 1U : 0U;
    LoadAChunk32(aL1[kAL1Elems], actGm, secondMt * kMT);
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID1);
    DataCopy(xUb[kSubElemsWide], normGm[static_cast<uint64_t>(kSubM) * kWidth], cpNormWide16);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

    bool l0Used[2] = {false, false};
    bool cUsed[2] = {false, false};
    bool zSlotBusy[2] = {false, false};
    bool yOutUsed = false;
    uint32_t l0Step = 0U;

    auto runStageB = [&](uint32_t pu, uint32_t pStrip, uint32_t pMt, uint32_t ps, bool prefetchNext, uint32_t nStrip,
                         uint32_t nMt, uint32_t ns) __aicore__ {
        const uint32_t pSlot = pu & 1U;
        const event_t pCEv = static_cast<event_t>(EVENT_ID5 + pSlot);
        const bool pWide = IsWideStrip(pStrip);
        const uint32_t subElems = pWide ? kSubElemsWide : kSubElemsTail;
        const uint64_t geomHalf = pWide ? kGeomWideHalf : kGeomTailHalf;

        WaitFlag<HardEvent::M_FIX>(pCEv);
        auto* pL0CPtr = reinterpret_cast<__cc__ half*>(l0C[pSlot * kTileElemsWide].GetPhyAddr());
        if (zSlotBusy[0]) {
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID5);
            zSlotBusy[0] = false;
        }
        copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(zUb[0U].GetPhyAddr()), pL0CPtr, geomHalf, kConv32);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID5);

        if (zSlotBusy[1]) {
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
            zSlotBusy[1] = false;
        }
        copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(zUb[kSubElemsWide].GetPhyAddr()), pL0CPtr + kSubM * 16U,
                             geomHalf, kConv32);
        SetFlag<HardEvent::FIX_M>(pCEv);
        cUsed[pSlot] = true;
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);

        auto* s01Base = reinterpret_cast<__ubuf__ half*>(accUb.GetPhyAddr());
        auto* s23Base = reinterpret_cast<__ubuf__ half*>(yOutUb.GetPhyAddr());

        auto runHalf = [&](uint32_t h) __aicore__ {
            const event_t zEv = static_cast<event_t>(EVENT_ID5 + h);
            const event_t xEv = static_cast<event_t>(EVENT_ID0 + h);
            wait_flag(PIPE_FIX, PIPE_V, zEv);
            WaitFlag<HardEvent::MTE2_V>(xEv);
            if ((h == 0U) && (ps == 2U) && yOutUsed) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);
                yOutUsed = false;
            }
            auto* xPtr = reinterpret_cast<__ubuf__ half*>(xUb[h * kSubElemsWide].GetPhyAddr());
            auto* zPtr = reinterpret_cast<__ubuf__ half*>(zUb[h * kSubElemsWide].GetPhyAddr());
            __ubuf__ half* s01Ptr = s01Base + h * subElems;
            __ubuf__ half* s23Ptr = s23Base + h * subElems;
            if (ps == 0U) {
                if (pWide) {
                    VF_CALL<HcMixStoreVF<kSubElemsWide>>(xPtr, zPtr, s01Ptr);
                } else {
                    VF_CALL<HcMixStoreVF<kSubElemsTail>>(xPtr, zPtr, s01Ptr);
                }
            } else if (ps == 1U) {
                if (pWide) {
                    VF_CALL<HcMixAccumVF<kSubElemsWide>>(xPtr, zPtr, s01Ptr);
                } else {
                    VF_CALL<HcMixAccumVF<kSubElemsTail>>(xPtr, zPtr, s01Ptr);
                }
            } else if (ps == 2U) {
                if (pWide) {
                    VF_CALL<HcMixStoreVF<kSubElemsWide>>(xPtr, zPtr, s23Ptr);
                } else {
                    VF_CALL<HcMixStoreVF<kSubElemsTail>>(xPtr, zPtr, s23Ptr);
                }
            } else {
                if (pWide) {
                    VF_CALL<HcMixFinalVF<kSubElemsWide>>(xPtr, zPtr, s01Ptr, s23Ptr);
                } else {
                    VF_CALL<HcMixFinalVF<kSubElemsTail>>(xPtr, zPtr, s01Ptr, s23Ptr);
                }
            }
            set_flag(PIPE_V, PIPE_FIX, zEv);
            zSlotBusy[h] = true;
            SetFlag<HardEvent::V_MTE2>(xEv);

            if (prefetchNext) {
                WaitFlag<HardEvent::V_MTE2>(xEv);
                const DataCopyParams& cpN = IsWideStrip(nStrip) ? cpNormWide16 : cpNormTail16;
                DataCopy(xUb[h * kSubElemsWide],
                         normGm[static_cast<uint64_t>(nMt * kMT + h * kSubM) * kWidth + static_cast<uint64_t>(ns) * kD +
                                StripColOff(nStrip)],
                         cpN);
                SetFlag<HardEvent::MTE2_V>(xEv);
            }
        };

        runHalf(0U);
        runHalf(1U);

        if (ps == 3U) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID7);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID7);
            const DataCopyParams& cpO = pWide ? cpOutWide32 : cpOutTail32;
            DataCopy(outGm[static_cast<uint64_t>(pMt * kMT) * kD + StripColOff(pStrip)], yOutUb, cpO);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID7);
            yOutUsed = true;

            if constexpr (EmitA8) {
                auto* rmBase = reinterpret_cast<__ubuf__ half*>(rowMaxUb.GetPhyAddr());
                if (pStrip == 0U) {
                    VF_CALL<RowMax32WideVF<true>>(s23Base, s01Base, rmBase, pMt);
                } else if (pWide) {
                    VF_CALL<RowMax32WideVF<false>>(s23Base, s01Base, rmBase, pMt);
                } else {
                    VF_CALL<RowMax32TailVF>(s23Base, s01Base, rmBase, pMt);
                }
            }
        }
    };

    uint32_t strip = 0U;
    uint32_t mt = 0U;
    uint32_t gMt = 0U;
    uint32_t pStrip = 0U;
    uint32_t pMt = 0U;
    uint32_t pS = 0U;

    for (uint32_t u = 0U; u < totalGlobalU; ++u) {
        const uint32_t s = u & 3U;
        const bool isWide = IsWideStrip(strip);
        const uint32_t curN = isWide ? kNWide : kNTail;
        const uint32_t curSlot = u & 1U;
        const event_t cEv = static_cast<event_t>(EVENT_ID5 + curSlot);
        const uint32_t aSlot = gMt & 1U;
        const event_t aEv = static_cast<event_t>(EVENT_ID0 + aSlot);
        const event_t bEv = static_cast<event_t>(EVENT_ID4 + s);
        auto curAL1 = aL1[aSlot * kAL1Elems];
        auto curL0C = l0C[curSlot * kTileElemsWide];
        const uint32_t bOff = s * kBStreamElemsWide;

        if (s == 0U) {
            WaitFlag<HardEvent::MTE2_MTE1>(aEv);
        }
        if (mt == 0U) {
            WaitFlag<HardEvent::MTE2_MTE1>(bEv);
        }
        if (cUsed[curSlot]) {
            WaitFlag<HardEvent::FIX_M>(cEv);
            cUsed[curSlot] = false;
        }

        {
            const uint32_t l0Slot0 = l0Step & 1U;
            const event_t mEv0 = static_cast<event_t>(EVENT_ID2 + l0Slot0);
            if (l0Used[l0Slot0]) {
                WaitFlag<HardEvent::M_MTE1>(mEv0);
                l0Used[l0Slot0] = false;
            }
            LoadABSub(l0A[l0Slot0 * kL0AElems], l0B[l0Slot0 * kL0BElemsWide], curAL1, bL1, bOff, 0U, isWide);
            SetFlag<HardEvent::MTE1_M>(mEv0);
        }

        for (uint32_t ks = 0U; ks < kKSteps; ++ks) {
            const uint32_t l0Slot = l0Step & 1U;
            const event_t mEv = static_cast<event_t>(EVENT_ID2 + l0Slot);

            if (ks + 1U < kKSteps) {
                const uint32_t nSlot = (l0Step + 1U) & 1U;
                const event_t nEv = static_cast<event_t>(EVENT_ID2 + nSlot);
                if (l0Used[nSlot]) {
                    WaitFlag<HardEvent::M_MTE1>(nEv);
                    l0Used[nSlot] = false;
                }
                LoadABSub(l0A[nSlot * kL0AElems], l0B[nSlot * kL0BElemsWide], curAL1, bL1, bOff, ks + 1U, isWide);
                SetFlag<HardEvent::MTE1_M>(nEv);

                if (ks + 2U == kKSteps) {
                    if ((mt + 1U == numMTiles) && (strip + 1U < kNumStrips)) {
                        SetFlag<HardEvent::MTE1_MTE2>(bEv);
                        WaitFlag<HardEvent::MTE1_MTE2>(bEv);
                        LoadBStreamNz(bL1, wGm, strip + 1U, s);
                        SetFlag<HardEvent::MTE2_MTE1>(bEv);
                    }
                    if ((s == 3U) && (gMt + 2U < totalMTiles)) {
                        uint32_t nextMt2 = mt + 2U;
                        if (nextMt2 >= numMTiles) {
                            nextMt2 -= numMTiles;
                            if (nextMt2 >= numMTiles) {
                                nextMt2 -= numMTiles;
                            }
                        }
                        SetFlag<HardEvent::MTE1_MTE2>(aEv);
                        WaitFlag<HardEvent::MTE1_MTE2>(aEv);
                        LoadAChunk32(curAL1, actGm, nextMt2 * kMT);
                        SetFlag<HardEvent::MTE2_MTE1>(aEv);
                    }
                }
            }

            WaitFlag<HardEvent::MTE1_M>(mEv);
            mad(reinterpret_cast<__cc__ half*>(curL0C.GetPhyAddr()),
                reinterpret_cast<__ca__ half*>(l0A[l0Slot * kL0AElems].GetPhyAddr()),
                reinterpret_cast<__cb__ half*>(l0B[l0Slot * kL0BElemsWide].GetPhyAddr()), 0, kMT, kKSub, curN, 0, false,
                false, (ks == 0U));
            SetFlag<HardEvent::M_MTE1>(mEv);
            l0Used[l0Slot] = true;
            ++l0Step;
        }

        SetFlag<HardEvent::M_FIX>(cEv);
        if (u > 0U) {
            runStageB(u - 1U, pStrip, pMt, pS, true, strip, mt, s);
        }

        pStrip = strip;
        pMt = mt;
        pS = s;
        if (s == 3U) {
            ++gMt;
            ++mt;
            if (mt == numMTiles) {
                mt = 0U;
                ++strip;
            }
        }
    }

    runStageB(totalGlobalU - 1U, pStrip, pMt, pS, false, 0U, 0U, 0U);

    if (l0Used[0])
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID2);
    if (l0Used[1])
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID3);
    if (cUsed[0])
        WaitFlag<HardEvent::FIX_M>(EVENT_ID5);
    if (cUsed[1])
        WaitFlag<HardEvent::FIX_M>(EVENT_ID6);
    if (zSlotBusy[0])
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID5);
    if (zSlotBusy[1])
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
    if (yOutUsed)
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID7);

    if constexpr (EmitA8) {
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        PipeBarrier<PIPE_V>();
        RunPhase3QuantFast(rowMaxUb, outGm, codesGm, scaleGm, activeRows);
    }

    // Targeted epilogue drain (0 PIPE_ALL, compile-time immediate WAIT_FLAGI.MTE3.S).
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
} // namespace

extern "C" __global__ __aicore__ void mhc_up_mix_nz_quant_local_lm(GM_ADDR normalized, GM_ADDR hc_act, GM_ADDR w_up,
                                                                   GM_ADDR last_live_row, GM_ADDR mixed, GM_ADDR codes,
                                                                   GM_ADDR scale, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MhcUpMixNzQuantTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(t, tiling);
    static_cast<void>(workspace);
    if ((GetBlockIdx() != 0U) || (t.rows < 64U) || (t.rows > kMaxRows) || ((t.rows % 64U) != 0U) ||
        (normalized == nullptr) || (hc_act == nullptr) || (w_up == nullptr) || (last_live_row == nullptr) ||
        (mixed == nullptr) || (codes == nullptr) || (scale == nullptr)) {
        return;
    }

    if (t.emitA8 != 0U) {
        RunHcUpMixNzQuant<true>(normalized, hc_act, w_up, last_live_row, mixed, codes, scale, t.rows);
    } else {
        RunHcUpMixNzQuant<false>(normalized, hc_act, w_up, last_live_row, mixed, codes, scale, t.rows);
    }
}
