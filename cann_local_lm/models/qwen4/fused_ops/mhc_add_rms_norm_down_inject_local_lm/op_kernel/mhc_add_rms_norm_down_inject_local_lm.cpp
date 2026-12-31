// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "mhc_add_rms_norm_down_inject_tiling.h"

#include <cstdint>

using namespace AscendC;

namespace {
namespace Reg = MicroAPI;

constexpr uint32_t kMaxRows = 8192U;
constexpr uint32_t kRowAlign = 32U;
constexpr uint32_t kChannels = 2048U;
constexpr uint32_t kStreams = 4U;
constexpr uint32_t kWidth = kStreams * kChannels; // 8192
constexpr uint32_t kGateStride = 16U;
constexpr uint32_t kActDim = 256U;
constexpr uint32_t kLanesF32 = 64U;
constexpr uint32_t kLanesF16 = 128U;
constexpr uint32_t kGateChunkRows = 32U; // 2 x 32-row ping-pong prevGSub (2 KiB total, 0 stalls!)
constexpr float kInvChan = 1.0f / 2048.0f;

// HcDown272 V7 geometry (0-ULP bit-exact, 0 B weight change, 0 BAR.F, 0 reg-form WAIT_FLAG!):
//   - Balanced tile split (128 + 33x240 + 144 = 8192): same 35 W_down passes, -47% startup serial wbNorm!
//   - Double-buffered prevGSub (2 x 1 KiB): eliminates all 128 ensureGateChunk V<->MTE2 stalls!
//   - 3-slot resUb + 3-slot delUb (2-row MTE2 lookahead), wbNorm MTE2 issued ahead of 240 KiB Nd2Nz!
//   - Overlapped HcGates tail (up to 128 rows = 68 KiB) runs during next tile's Cube gSteps 0..7!
//   - 4x-interleaved SiluQuarterF32 + 4-row-interleaved gate sigmoid in HcGates VFs!
//   - Early next-tile aL1[0,1] + bStrL1[0,1] prefetch during kt=30..31 as soon as MTE1 & wbNorm finish!
constexpr uint32_t kKTile = 256U;
constexpr uint32_t kAKTile = 512U;
constexpr uint32_t kKStep = 32U;
constexpr uint32_t kStepsPerKTile = kKTile / kKStep; // 8
constexpr uint32_t kBSubSteps = 4U;                  // 128 K-cols per streaming B half-tile
constexpr uint32_t kStepsPerASub = kAKTile / kKStep; // 16
constexpr uint32_t kKTiles = kWidth / kKTile;        // 32
constexpr uint32_t kATiles = kWidth / kAKTile;       // 16
constexpr uint32_t kN0 = 144U;
constexpr uint32_t kN1 = 128U;
constexpr uint32_t kN = kN0 + kN1; // 272
constexpr uint32_t kFractal = 16U;
constexpr uint32_t kFracElems = kFractal * kFractal;       // 256
constexpr uint32_t kBTile = kN * kKTile;                   // 69632 halfs (136 KiB)
constexpr uint32_t kBStep0 = kN0 * kKStep;                 // 4608 halfs (9 KiB)
constexpr uint32_t kBStep1 = kN1 * kKStep;                 // 4096 halfs (8 KiB)
constexpr uint32_t kBStepTotal = kN * kKStep;              // 8704 halfs (17 KiB)
constexpr uint32_t kBSub0Elems = kBSubSteps * kBStep0;     // 18432 halfs (36 KiB)
constexpr uint32_t kBSub1Elems = kBSubSteps * kBStep1;     // 16384 halfs (32 KiB)
constexpr uint32_t kBSubElems = kBSub0Elems + kBSub1Elems; // 34816 halfs (68 KiB)
constexpr uint32_t kMaxTileRows = 240U;
constexpr uint32_t kPinnedKT = 3U;
constexpr uint32_t kUnpinnedBSubs = (kKTiles - kPinnedKT) * 2U; // 58 half-tiles
constexpr uint32_t kAL1SlotElems = kMaxTileRows * kAKTile;      // 122880 halfs (240 KiB)

// Static on-chip byte offsets (0 TPipe -> 0 reg-form WAIT_FLAG, 0 PIPE_ALL):
// L1 (1024 KiB max; used = 408 + 136 + 480 = 1024 KiB exact!):
constexpr uint32_t kOffBPinL1 = 0U;                             // 408 KiB (3 x 136 KiB)
constexpr uint32_t kOffBStrL1 = kPinnedKT * kBTile * 2U;        // 136 KiB (2 x 68 KiB)
constexpr uint32_t kOffAL1 = kOffBStrL1 + 2U * kBSubElems * 2U; // 480 KiB (2 x 240 KiB)
static_assert(kOffAL1 + 2U * kAL1SlotElems * 2U <= 1024U * 1024U, "L1 overflow");

// L0A (64 KiB max; used = 30 KiB), L0B (64 KiB max; used = 34 KiB), L0C (128 KiB max; used = 127.5 KiB):
constexpr uint32_t kL0ASlotElems = kMaxTileRows * kKStep; // 7680 halfs (15 KiB)
static_assert(2U * kL0ASlotElems * 2U <= 64U * 1024U, "L0A overflow");
static_assert(2U * kBStepTotal * 2U <= 64U * 1024U, "L0B overflow");
static_assert(kMaxTileRows * kN * 2U <= 128U * 1024U, "L0C overflow");

// UB (128 KiB max; used = 126.25 KiB, all 256B-aligned):
constexpr uint32_t kOffGainUb = 0U;                                                   // 32.00 KiB (8192 float)
constexpr uint32_t kOffGateUb = kWidth * sizeof(float);                               //  2.00 KiB (2 x 32 x 16 half)
constexpr uint32_t kOffStatsUb = kOffGateUb + 2U * kGateChunkRows * kGateStride * 2U; // 0.25 KiB (64 float)
constexpr uint32_t kOffWorkUb = kOffStatsUb + 256U;                                   // 92.00 KiB work area
constexpr uint32_t kOffResUb = kOffWorkUb;                                            // 48 KiB (3 x 16 KiB)
constexpr uint32_t kOffNormUb = kOffResUb + 3U * kWidth * 2U;                         // 32 KiB (2 x 16 KiB)
constexpr uint32_t kOffDelUb = kOffNormUb + 2U * kWidth * 2U;                         // 12 KiB (3 x 4 KiB)
static_assert(kOffDelUb + 3U * kChannels * 2U <= 128U * 1024U, "UB overflow (wbNorm)");

// HcGates Head mode (double-buffered 32-row slots: 2 x 36 KiB = 72 KiB <= 92 KiB):
constexpr uint32_t kGateBatch = 32U;
constexpr uint32_t kGbSlotBytes = 36864U;                         // 36 KiB per slot
constexpr uint32_t kGbSlotElems = kGbSlotBytes / 2U;              // 18432 halfs
constexpr uint32_t kGbProj0Off = 0U;                              // 32 x 144 = 4608 halfs (9 KiB)
constexpr uint32_t kGbProj1Off = kGateBatch * kN0;                // 32 x 128 = 4096 halfs (8 KiB)
constexpr uint32_t kGbActOff = kGbProj1Off + kGateBatch * kN1;    // 32 x 256 = 8192 halfs (16 KiB)
constexpr uint32_t kGbGateOff = kGbActOff + kGateBatch * kActDim; // 32 x 16  =  512 halfs (1 KiB)
static_assert(kGbGateOff + kGateBatch * kGateStride <= kGbSlotElems, "HcGates head slot overflow");
static_assert(kOffWorkUb + 2U * kGbSlotBytes <= 128U * 1024U, "UB overflow (HcGates head)");

// HcGates Tail mode (overlapped with next tile's Cube: 128-row projBuf 68 KiB + 2 x 16-row outPing 17 KiB = 85 KiB):
constexpr uint32_t kTailMaxRows = 128U;
constexpr uint32_t kTailBatch = 16U;
constexpr uint32_t kTailProj0Elems = kTailMaxRows * kN0;                     // 18432 halfs (36 KiB)
constexpr uint32_t kTailProj1Elems = kTailMaxRows * kN1;                     // 16384 halfs (32 KiB)
constexpr uint32_t kTailOutOffElems = kTailProj0Elems + kTailProj1Elems;     // 34816 halfs (68 KiB)
constexpr uint32_t kTailOutSlotElems = kTailBatch * (kActDim + kGateStride); // 4352 halfs (8.5 KiB)
constexpr uint32_t kTailOutGateOff = kTailBatch * kActDim;                   // 4096 halfs (8 KiB)
static_assert((kTailOutOffElems * 2U) % 256U == 0U, "HcGates tail outPing misalignment");
static_assert((kTailOutSlotElems * 2U) % 256U == 0U, "HcGates tail outSlot misalignment");
static_assert(kOffWorkUb + (kTailOutOffElems + 2U * kTailOutSlotElems) * 2U <= 128U * 1024U,
              "UB overflow (HcGates tail)");

constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800U} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2U);

constexpr Reg::CastTrait kExpand{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::CAST_NONE};
constexpr Reg::CastTrait kRound{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                RoundMode::CAST_RINT};
constexpr Reg::CastTrait kEvenH2F{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                  RoundMode::UNKNOWN};
constexpr Reg::CastTrait kOddH2F{Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::UNKNOWN};
constexpr Reg::CastTrait kEvenF2H{Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                  RoundMode::CAST_RINT};
constexpr Reg::CastTrait kOddF2H{Reg::RegLayout::ONE, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::CAST_RINT};

// Compile-time immediate flag helpers (0 register-form WAIT_FLAG!).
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
__aicore__ inline void SetEv012(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else {
        set_flag(Src, Dst, EVENT_ID2);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv012(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (s == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else {
        wait_flag(Src, Dst, EVENT_ID2);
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
__aicore__ inline void SetEv34(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID3);
    } else {
        set_flag(Src, Dst, EVENT_ID4);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv34(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID3);
    } else {
        wait_flag(Src, Dst, EVENT_ID4);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv56(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID5);
    } else {
        set_flag(Src, Dst, EVENT_ID6);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv56(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID5);
    } else {
        wait_flag(Src, Dst, EVENT_ID6);
    }
}

template <class T>
__aicore__ inline void CopyContig2D(LocalTensor<T> dst, GlobalTensor<T> src, uint32_t elems)
{
    const uint16_t blocks = static_cast<uint16_t>((elems * sizeof(T)) / 32U);
    DataCopy(dst, src, DataCopyParams{1U, blocks, 0U, 0U});
}

template <class T>
__aicore__ inline void CopyContig2D(GlobalTensor<T> dst, LocalTensor<T> src, uint32_t elems)
{
    const uint16_t blocks = static_cast<uint16_t>((elems * sizeof(T)) / 32U);
    DataCopy(dst, src, DataCopyParams{1U, blocks, 0U, 0U});
}

// Silicon-safe W_down full K-tile load (for pinned tiles 0..2): 17 x 256 blocks (blockLen=256 < 4096).
__aicore__ inline void CopyWDownKTile(LocalTensor<half> dst, GlobalTensor<half> src)
{
    DataCopy(dst, src, DataCopyParams{17U, 256U, 0U, 0U});
}

// Silicon-safe W_down half K-tile load (68 KiB: 36 KiB N0 + 32 KiB N1, blockLen <= 1152 < 4096).
__aicore__ inline void CopyWDownHalfTile(LocalTensor<half> dst, GlobalTensor<half>& wDownGm, uint32_t kt,
                                         uint32_t halfIdx)
{
    const uint64_t base = static_cast<uint64_t>(kt) * kBTile;
    CopyContig2D(dst[0U], wDownGm[base + static_cast<uint64_t>(halfIdx) * kBSub0Elems], kBSub0Elems);
    CopyContig2D(dst[kBSub0Elems], wDownGm[base + kKTile * kN0 + static_cast<uint64_t>(halfIdx) * kBSub1Elems],
                 kBSub1Elems);
}

__simd_callee__ inline void LoadHalfF32(Reg::RegTensor<float>& v, __ubuf__ half* p, Reg::MaskReg m)
{
    Reg::RegTensor<half> raw;
    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(raw, p);
    Reg::Cast<float, half, kExpand>(v, raw, m);
}

__simd_callee__ inline void StoreHalfF32(__ubuf__ half* p, Reg::RegTensor<float>& v, Reg::MaskReg m)
{
    Reg::RegTensor<half> enc;
    Reg::Cast<half, float, kRound>(enc, v, m);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(p, enc, m);
}

__simd_callee__ inline void RefineInverse(Reg::RegTensor<float>& inverse, Reg::RegTensor<float>& mean,
                                          Reg::RegTensor<float>& ones, Reg::MaskReg mask)
{
    Reg::RegTensor<float> reciprocal;
    Reg::RegTensor<float> root;
    Reg::RegTensor<float> correction;
    Reg::RegTensor<float> product;
    Reg::RegTensor<float> residual;
    Reg::RegTensor<float> negative;
    Reg::Div(reciprocal, ones, mean, mask);
    Reg::Sqrt(root, reciprocal, mask);
    Reg::Muls(product, mean, -0.5f, mask);
    Reg::Mul(product, product, root, mask);
    Reg::Duplicate(correction, 1.5f, mask);
    Reg::Mula(correction, product, root, mask);
    Reg::Mul(inverse, root, correction, mask);
    Reg::Duplicate(residual, 1.0f, mask);
    Reg::Muls(negative, mean, -1.0f, mask);
    Reg::Mula(residual, negative, reciprocal, mask);
    Reg::Muls(negative, inverse, -1.0f, mask);
    Reg::Mula(reciprocal, negative, inverse, mask);
    Reg::Mula(residual, mean, reciprocal, mask);
    Reg::Mul(residual, residual, inverse, mask);
    Reg::Duplicate(correction, 0.5f, mask);
    Reg::Mula(inverse, residual, correction, mask);
}

__simd_vf__ inline void WidenAddOneGainVF(__ubuf__ float* dstGain, __ubuf__ half* srcGain)
{
    auto maskF = Reg::CreateMask<float>();
    auto maskH = Reg::CreateMask<half>();
    for (uint16_t c = 0U; c < kWidth; c += kLanesF16) {
        Reg::RegTensor<half> gh;
        Reg::RegTensor<float> gE;
        Reg::RegTensor<float> gO;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(gh, srcGain + c);
        Reg::Cast<float, half, kEvenH2F>(gE, gh, maskH);
        Reg::Cast<float, half, kOddH2F>(gO, gh, maskH);
        Reg::Adds(gE, gE, 1.0f, maskF);
        Reg::Adds(gO, gO, 1.0f, maskF);
        Reg::StoreAlign(dstGain + c, gE, maskF);
        Reg::StoreAlign(dstGain + c + kLanesF32, gO, maskF);
    }
}

// 0-ULP exact Pass 2: uses bitwise Or on disjoint ZEROING kEvenF2H/kOddF2H (zero evenMaskH setup!).
__simd_callee__ inline void ScaleNormPass2Packed(__ubuf__ half* normDst, __ubuf__ half* resSrc, __ubuf__ float* gainSrc,
                                                 Reg::RegTensor<float>& invBrc, Reg::MaskReg maskF, Reg::MaskReg maskH,
                                                 Reg::MaskReg maskU16)
{
    for (uint16_t c = 0U; c < kChannels; c += 2U * kLanesF16) {
        Reg::RegTensor<half> h0;
        Reg::RegTensor<half> h1;
        Reg::RegTensor<half> h0E;
        Reg::RegTensor<half> h0O;
        Reg::RegTensor<half> h1E;
        Reg::RegTensor<half> h1O;
        Reg::RegTensor<float> e0;
        Reg::RegTensor<float> o0;
        Reg::RegTensor<float> e1;
        Reg::RegTensor<float> o1;
        Reg::RegTensor<float> ge0;
        Reg::RegTensor<float> go0;
        Reg::RegTensor<float> ge1;
        Reg::RegTensor<float> go1;
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(h0, resSrc + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(h1, resSrc + c + kLanesF16);
        Reg::LoadAlign(ge0, gainSrc + c + 0U);
        Reg::LoadAlign(go0, gainSrc + c + 64U);
        Reg::LoadAlign(ge1, gainSrc + c + 128U);
        Reg::LoadAlign(go1, gainSrc + c + 192U);
        Reg::Cast<float, half, kEvenH2F>(e0, h0, maskH);
        Reg::Cast<float, half, kOddH2F>(o0, h0, maskH);
        Reg::Cast<float, half, kEvenH2F>(e1, h1, maskH);
        Reg::Cast<float, half, kOddH2F>(o1, h1, maskH);
        Reg::Mul(e0, e0, invBrc, maskF);
        Reg::Mul(o0, o0, invBrc, maskF);
        Reg::Mul(e1, e1, invBrc, maskF);
        Reg::Mul(o1, o1, invBrc, maskF);
        Reg::Mul(e0, e0, ge0, maskF);
        Reg::Mul(o0, o0, go0, maskF);
        Reg::Mul(e1, e1, ge1, maskF);
        Reg::Mul(o1, o1, go1, maskF);
        Reg::Cast<half, float, kEvenF2H>(h0E, e0, maskF);
        Reg::Cast<half, float, kOddF2H>(h0O, o0, maskF);
        Reg::Cast<half, float, kEvenF2H>(h1E, e1, maskF);
        Reg::Cast<half, float, kOddF2H>(h1O, o1, maskF);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(h0), reinterpret_cast<Reg::RegTensor<uint16_t>&>(h0E),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(h0O), maskU16);
        Reg::Or(reinterpret_cast<Reg::RegTensor<uint16_t>&>(h1), reinterpret_cast<Reg::RegTensor<uint16_t>&>(h1E),
                reinterpret_cast<Reg::RegTensor<uint16_t>&>(h1O), maskU16);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(normDst + c, h0, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(normDst + c + kLanesF16, h1, maskH);
    }
}

__simd_vf__ inline void ResWbHcNormRowVF(__ubuf__ half* resRow, __ubuf__ half* normRow, __ubuf__ half* delPtr,
                                         __ubuf__ float* gain, __ubuf__ half* gateRow, __ubuf__ float* stats,
                                         float epsilon)
{
    auto maskF = Reg::CreateMask<float>();
    auto maskH = Reg::CreateMask<half>();
    auto maskU16 = Reg::CreateMask<uint16_t>();
    auto vl1 = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    auto vl4 = Reg::CreateMask<float, Reg::MaskPattern::VL4>();

    Reg::RegTensor<half> g0;
    Reg::RegTensor<half> g1;
    Reg::RegTensor<half> g2;
    Reg::RegTensor<half> g3;
    Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(g0, gateRow + 0U);
    Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(g1, gateRow + 1U);
    Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(g2, gateRow + 2U);
    Reg::DataCopy<half, Reg::LoadDist::DIST_BRC_B16>(g3, gateRow + 3U);

    Reg::RegTensor<float> s0E;
    Reg::RegTensor<float> s0O;
    Reg::RegTensor<float> s1E;
    Reg::RegTensor<float> s1O;
    Reg::RegTensor<float> s2E;
    Reg::RegTensor<float> s2O;
    Reg::RegTensor<float> s3E;
    Reg::RegTensor<float> s3O;
    Reg::Duplicate(s0E, 0.0f, maskF);
    Reg::Duplicate(s0O, 0.0f, maskF);
    Reg::Duplicate(s1E, 0.0f, maskF);
    Reg::Duplicate(s1O, 0.0f, maskF);
    Reg::Duplicate(s2E, 0.0f, maskF);
    Reg::Duplicate(s2O, 0.0f, maskF);
    Reg::Duplicate(s3E, 0.0f, maskF);
    Reg::Duplicate(s3O, 0.0f, maskF);

    for (uint16_t c = 0U; c < kChannels; c += kLanesF16) {
        Reg::RegTensor<half> dh;
        Reg::RegTensor<half> r0;
        Reg::RegTensor<half> r1;
        Reg::RegTensor<half> r2;
        Reg::RegTensor<half> r3;
        Reg::RegTensor<half> t0;
        Reg::RegTensor<half> t1;
        Reg::RegTensor<half> t2;
        Reg::RegTensor<half> t3;
        Reg::RegTensor<float> x0E;
        Reg::RegTensor<float> x0O;
        Reg::RegTensor<float> x1E;
        Reg::RegTensor<float> x1O;

        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(dh, delPtr + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(r0, resRow + 0U * kChannels + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(r1, resRow + 1U * kChannels + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(r2, resRow + 2U * kChannels + c);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(r3, resRow + 3U * kChannels + c);
        Reg::Mul(t0, dh, g0, maskH);
        Reg::Mul(t1, dh, g1, maskH);
        Reg::Mul(t2, dh, g2, maskH);
        Reg::Mul(t3, dh, g3, maskH);
        Reg::Add(r0, r0, t0, maskH);
        Reg::Add(r1, r1, t1, maskH);
        Reg::Add(r2, r2, t2, maskH);
        Reg::Add(r3, r3, t3, maskH);

        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(resRow + 0U * kChannels + c, r0, maskH);
        Reg::Cast<float, half, kEvenH2F>(x0E, r0, maskH);
        Reg::Cast<float, half, kOddH2F>(x0O, r0, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(resRow + 1U * kChannels + c, r1, maskH);
        Reg::Cast<float, half, kEvenH2F>(x1E, r1, maskH);
        Reg::Cast<float, half, kOddH2F>(x1O, r1, maskH);
        Reg::Mula(s0E, x0E, x0E, maskF);
        Reg::Mula(s0O, x0O, x0O, maskF);
        Reg::Mula(s1E, x1E, x1E, maskF);
        Reg::Mula(s1O, x1O, x1O, maskF);

        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(resRow + 2U * kChannels + c, r2, maskH);
        Reg::Cast<float, half, kEvenH2F>(x0E, r2, maskH);
        Reg::Cast<float, half, kOddH2F>(x0O, r2, maskH);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_NORM_B16>(resRow + 3U * kChannels + c, r3, maskH);
        Reg::Cast<float, half, kEvenH2F>(x1E, r3, maskH);
        Reg::Cast<float, half, kOddH2F>(x1O, r3, maskH);
        Reg::Mula(s2E, x0E, x0E, maskF);
        Reg::Mula(s2O, x0O, x0O, maskF);
        Reg::Mula(s3E, x1E, x1E, maskF);
        Reg::Mula(s3O, x1O, x1O, maskF);
    }

    Reg::Add(s0E, s0E, s0O, maskF);
    Reg::Add(s1E, s1E, s1O, maskF);
    Reg::Add(s2E, s2E, s2O, maskF);
    Reg::Add(s3E, s3E, s3O, maskF);
    Reg::ReduceSum(s0O, s0E, maskF);
    Reg::ReduceSum(s1O, s1E, maskF);
    Reg::ReduceSum(s2O, s2E, maskF);
    Reg::ReduceSum(s3O, s3E, maskF);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(stats + 0U, s0O, vl1);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(stats + 1U, s1O, vl1);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(stats + 2U, s2O, vl1);
    Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(stats + 3U, s3O, vl1);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::RegTensor<float> mean4;
    Reg::RegTensor<float> ones4;
    Reg::RegTensor<float> inv4;
    Reg::LoadAlign(mean4, stats);
    Reg::Muls(mean4, mean4, kInvChan, vl4);
    Reg::Adds(mean4, mean4, epsilon, vl4);
    Reg::Duplicate(ones4, 1.0f, vl4);
    RefineInverse(inv4, mean4, ones4, vl4);
    Reg::StoreAlign(stats, inv4, vl4);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    for (uint32_t s = 0U; s < kStreams; ++s) {
        const uint32_t off = s * kChannels;
        Reg::RegTensor<float> invBrc;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(invBrc, stats + s);
        ScaleNormPass2Packed(normRow + off, resRow + off, gain + off, invBrc, maskF, maskH, maskU16);
    }
}

__simd_vf__ inline void HcNormOnlyRowVF(__ubuf__ half* xRow, __ubuf__ half* normRow, __ubuf__ float* gain,
                                        __ubuf__ float* stats, float epsilon)
{
    auto maskF = Reg::CreateMask<float>();
    auto maskH = Reg::CreateMask<half>();
    auto maskU16 = Reg::CreateMask<uint16_t>();
    auto vl1 = Reg::CreateMask<float, Reg::MaskPattern::VL1>();
    auto vl4 = Reg::CreateMask<float, Reg::MaskPattern::VL4>();

    for (uint32_t s = 0U; s < kStreams; ++s) {
        const uint32_t off = s * kChannels;
        Reg::RegTensor<float> s0;
        Reg::RegTensor<float> s1;
        Reg::RegTensor<float> s2;
        Reg::RegTensor<float> s3;
        Reg::Duplicate(s0, 0.0f, maskF);
        Reg::Duplicate(s1, 0.0f, maskF);
        Reg::Duplicate(s2, 0.0f, maskF);
        Reg::Duplicate(s3, 0.0f, maskF);
        for (uint16_t c = 0U; c < kChannels; c += 2U * kLanesF16) {
            Reg::RegTensor<half> h0;
            Reg::RegTensor<half> h1;
            Reg::RegTensor<float> e0;
            Reg::RegTensor<float> o0;
            Reg::RegTensor<float> e1;
            Reg::RegTensor<float> o1;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(h0, xRow + off + c);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_NORM>(h1, xRow + off + c + kLanesF16);
            Reg::Cast<float, half, kEvenH2F>(e0, h0, maskH);
            Reg::Cast<float, half, kOddH2F>(o0, h0, maskH);
            Reg::Cast<float, half, kEvenH2F>(e1, h1, maskH);
            Reg::Cast<float, half, kOddH2F>(o1, h1, maskH);
            Reg::Mula(s0, e0, e0, maskF);
            Reg::Mula(s1, o0, o0, maskF);
            Reg::Mula(s2, e1, e1, maskF);
            Reg::Mula(s3, o1, o1, maskF);
        }
        Reg::Add(s0, s0, s1, maskF);
        Reg::Add(s2, s2, s3, maskF);
        Reg::Add(s0, s0, s2, maskF);
        Reg::ReduceSum(s1, s0, maskF);
        Reg::DataCopy<float, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(stats + s, s1, vl1);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::RegTensor<float> mean4;
    Reg::RegTensor<float> ones4;
    Reg::RegTensor<float> inv4;
    Reg::LoadAlign(mean4, stats);
    Reg::Muls(mean4, mean4, kInvChan, vl4);
    Reg::Adds(mean4, mean4, epsilon, vl4);
    Reg::Duplicate(ones4, 1.0f, vl4);
    RefineInverse(inv4, mean4, ones4, vl4);
    Reg::StoreAlign(stats, inv4, vl4);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    for (uint32_t s = 0U; s < kStreams; ++s) {
        const uint32_t off = s * kChannels;
        Reg::RegTensor<float> invBrc;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(invBrc, stats + s);
        ScaleNormPass2Packed(normRow + off, xRow + off, gain + off, invBrc, maskF, maskH, maskU16);
    }
}

// 4-way interleaved 0-ULP exact SiLU(half(0.25 * x)) to hide Load/Exp/Div pipeline latency.
__simd_callee__ inline void SiluQuarterF32X4(__ubuf__ half* dst0, __ubuf__ half* src0, Reg::MaskReg m0,
                                             __ubuf__ half* dst1, __ubuf__ half* src1, Reg::MaskReg m1,
                                             __ubuf__ half* dst2, __ubuf__ half* src2, Reg::MaskReg m2,
                                             __ubuf__ half* dst3, __ubuf__ half* src3, Reg::MaskReg m3)
{
    Reg::RegTensor<half> r0;
    Reg::RegTensor<half> r1;
    Reg::RegTensor<half> r2;
    Reg::RegTensor<half> r3;
    Reg::RegTensor<float> d0;
    Reg::RegTensor<float> d1;
    Reg::RegTensor<float> d2;
    Reg::RegTensor<float> d3;
    Reg::RegTensor<float> e0;
    Reg::RegTensor<float> e1;
    Reg::RegTensor<float> e2;
    Reg::RegTensor<float> e3;

    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(r0, src0);
    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(r1, src1);
    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(r2, src2);
    Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(r3, src3);

    Reg::Cast<float, half, kExpand>(d0, r0, m0);
    Reg::Cast<float, half, kExpand>(d1, r1, m1);
    Reg::Cast<float, half, kExpand>(d2, r2, m2);
    Reg::Cast<float, half, kExpand>(d3, r3, m3);

    Reg::Muls(d0, d0, 0.25f, m0);
    Reg::Muls(d1, d1, 0.25f, m1);
    Reg::Muls(d2, d2, 0.25f, m2);
    Reg::Muls(d3, d3, 0.25f, m3);

    Reg::Cast<half, float, kRound>(r0, d0, m0);
    Reg::Cast<half, float, kRound>(r1, d1, m1);
    Reg::Cast<half, float, kRound>(r2, d2, m2);
    Reg::Cast<half, float, kRound>(r3, d3, m3);

    Reg::Cast<float, half, kExpand>(d0, r0, m0);
    Reg::Cast<float, half, kExpand>(d1, r1, m1);
    Reg::Cast<float, half, kExpand>(d2, r2, m2);
    Reg::Cast<float, half, kExpand>(d3, r3, m3);

    Reg::Muls(e0, d0, -1.0f, m0);
    Reg::Muls(e1, d1, -1.0f, m1);
    Reg::Muls(e2, d2, -1.0f, m2);
    Reg::Muls(e3, d3, -1.0f, m3);

    Reg::Mins(e0, e0, 80.0f, m0);
    Reg::Mins(e1, e1, 80.0f, m1);
    Reg::Mins(e2, e2, 80.0f, m2);
    Reg::Mins(e3, e3, 80.0f, m3);

    Reg::Exp(e0, e0, m0);
    Reg::Exp(e1, e1, m1);
    Reg::Exp(e2, e2, m2);
    Reg::Exp(e3, e3, m3);

    Reg::Adds(e0, e0, 1.0f, m0);
    Reg::Adds(e1, e1, 1.0f, m1);
    Reg::Adds(e2, e2, 1.0f, m2);
    Reg::Adds(e3, e3, 1.0f, m3);

    Reg::Div(d0, d0, e0, m0);
    Reg::Div(d1, d1, e1, m1);
    Reg::Div(d2, d2, e2, m2);
    Reg::Div(d3, d3, e3, m3);

    Reg::Cast<half, float, kRound>(r0, d0, m0);
    Reg::Cast<half, float, kRound>(r1, d1, m1);
    Reg::Cast<half, float, kRound>(r2, d2, m2);
    Reg::Cast<half, float, kRound>(r3, d3, m3);

    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(dst0, r0, m0);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(dst1, r1, m1);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(dst2, r2, m2);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(dst3, r3, m3);
}

__simd_callee__ inline void SiluQuarterF32(__ubuf__ half* dst, __ubuf__ half* src, Reg::MaskReg m)
{
    Reg::RegTensor<float> d;
    Reg::RegTensor<float> e;
    Reg::RegTensor<half> h;
    LoadHalfF32(d, src, m);
    Reg::Muls(d, d, 0.25f, m);
    Reg::Cast<half, float, kRound>(h, d, m);
    Reg::Cast<float, half, kExpand>(d, h, m);
    Reg::Muls(e, d, -1.0f, m);
    Reg::Mins(e, e, 80.0f, m);
    Reg::Exp(e, e, m);
    Reg::Adds(e, e, 1.0f, m);
    Reg::Div(d, d, e, m);
    StoreHalfF32(dst, d, m);
}

__simd_callee__ inline void HcGatesComputeCore(__ubuf__ half* proj0, __ubuf__ half* proj1, __ubuf__ half* actOut,
                                               __ubuf__ half* gateOut, uint32_t batchRows)
{
    auto m64 = Reg::CreateMask<float>();
    uint32_t c16 = 16U;
    auto m16 = Reg::UpdateMask<float>(c16);
    uint32_t c48 = 48U;
    auto m48 = Reg::UpdateMask<float>(c48);
    uint32_t c4 = 4U;
    auto m4 = Reg::UpdateMask<float>(c4);
    Reg::RegTensor<float> ones;
    Reg::RegTensor<float> zeros;
    Reg::Duplicate(ones, 1.0f, m4);
    Reg::Duplicate(zeros, 0.0f, m16);

    const uint32_t quadEnd = batchRows & ~3U;
    for (uint32_t r = 0U; r < quadEnd; r += 4U) {
        for (uint32_t k = 0U; k < 4U; ++k) {
            __ubuf__ half* p0 = proj0 + (r + k) * kN0;
            __ubuf__ half* p1 = proj1 + (r + k) * kN1;
            __ubuf__ half* aOut = actOut + (r + k) * kActDim;
            SiluQuarterF32X4(aOut + 0U, p0 + 0U, m64, aOut + 64U, p0 + 64U, m64, aOut + 144U, p1 + 0U, m64, aOut + 208U,
                             p1 + 64U, m48);
        }
        // Interleave the 4 narrow 16-lane tails together!
        SiluQuarterF32X4(actOut + (r + 0U) * kActDim + 128U, proj0 + (r + 0U) * kN0 + 128U, m16,
                         actOut + (r + 1U) * kActDim + 128U, proj0 + (r + 1U) * kN0 + 128U, m16,
                         actOut + (r + 2U) * kActDim + 128U, proj0 + (r + 2U) * kN0 + 128U, m16,
                         actOut + (r + 3U) * kActDim + 128U, proj0 + (r + 3U) * kN0 + 128U, m16);

        // Interleave 4 rows' 4-lane post-gate sigmoids!
        Reg::RegTensor<half> r0;
        Reg::RegTensor<half> r1;
        Reg::RegTensor<half> r2;
        Reg::RegTensor<half> r3;
        Reg::RegTensor<float> g0;
        Reg::RegTensor<float> g1;
        Reg::RegTensor<float> g2;
        Reg::RegTensor<float> g3;
        Reg::RegTensor<float> e0;
        Reg::RegTensor<float> e1;
        Reg::RegTensor<float> e2;
        Reg::RegTensor<float> e3;

        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(r0, proj1 + (r + 0U) * kN1 + 112U);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(r1, proj1 + (r + 1U) * kN1 + 112U);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(r2, proj1 + (r + 2U) * kN1 + 112U);
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(r3, proj1 + (r + 3U) * kN1 + 112U);
        Reg::Cast<float, half, kExpand>(g0, r0, m4);
        Reg::Cast<float, half, kExpand>(g1, r1, m4);
        Reg::Cast<float, half, kExpand>(g2, r2, m4);
        Reg::Cast<float, half, kExpand>(g3, r3, m4);
        Reg::Muls(g0, g0, 0.25f, m4);
        Reg::Muls(g1, g1, 0.25f, m4);
        Reg::Muls(g2, g2, 0.25f, m4);
        Reg::Muls(g3, g3, 0.25f, m4);
        Reg::Cast<half, float, kRound>(r0, g0, m4);
        Reg::Cast<half, float, kRound>(r1, g1, m4);
        Reg::Cast<half, float, kRound>(r2, g2, m4);
        Reg::Cast<half, float, kRound>(r3, g3, m4);
        Reg::Cast<float, half, kExpand>(g0, r0, m4);
        Reg::Cast<float, half, kExpand>(g1, r1, m4);
        Reg::Cast<float, half, kExpand>(g2, r2, m4);
        Reg::Cast<float, half, kExpand>(g3, r3, m4);
        Reg::Muls(e0, g0, -1.0f, m4);
        Reg::Muls(e1, g1, -1.0f, m4);
        Reg::Muls(e2, g2, -1.0f, m4);
        Reg::Muls(e3, g3, -1.0f, m4);
        Reg::Mins(e0, e0, 80.0f, m4);
        Reg::Mins(e1, e1, 80.0f, m4);
        Reg::Mins(e2, e2, 80.0f, m4);
        Reg::Mins(e3, e3, 80.0f, m4);
        Reg::Exp(e0, e0, m4);
        Reg::Exp(e1, e1, m4);
        Reg::Exp(e2, e2, m4);
        Reg::Exp(e3, e3, m4);
        Reg::Adds(e0, e0, 1.0f, m4);
        Reg::Adds(e1, e1, 1.0f, m4);
        Reg::Adds(e2, e2, 1.0f, m4);
        Reg::Adds(e3, e3, 1.0f, m4);
        Reg::Div(g0, ones, e0, m4);
        Reg::Div(g1, ones, e1, m4);
        Reg::Div(g2, ones, e2, m4);
        Reg::Div(g3, ones, e3, m4);
        Reg::Cast<half, float, kRound>(r0, g0, m4);
        Reg::Cast<half, float, kRound>(r1, g1, m4);
        Reg::Cast<half, float, kRound>(r2, g2, m4);
        Reg::Cast<half, float, kRound>(r3, g3, m4);
        Reg::Cast<float, half, kExpand>(g0, r0, m4);
        Reg::Cast<float, half, kExpand>(g1, r1, m4);
        Reg::Cast<float, half, kExpand>(g2, r2, m4);
        Reg::Cast<float, half, kExpand>(g3, r3, m4);
        Reg::Muls(g0, g0, 2.0f, m4);
        Reg::Muls(g1, g1, 2.0f, m4);
        Reg::Muls(g2, g2, 2.0f, m4);
        Reg::Muls(g3, g3, 2.0f, m4);
        Reg::Select(g0, g0, zeros, m4);
        Reg::Select(g1, g1, zeros, m4);
        Reg::Select(g2, g2, zeros, m4);
        Reg::Select(g3, g3, zeros, m4);
        Reg::Cast<half, float, kRound>(r0, g0, m16);
        Reg::Cast<half, float, kRound>(r1, g1, m16);
        Reg::Cast<half, float, kRound>(r2, g2, m16);
        Reg::Cast<half, float, kRound>(r3, g3, m16);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(gateOut + (r + 0U) * kGateStride, r0, m16);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(gateOut + (r + 1U) * kGateStride, r1, m16);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(gateOut + (r + 2U) * kGateStride, r2, m16);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(gateOut + (r + 3U) * kGateStride, r3, m16);
    }

    for (uint32_t r = quadEnd; r < batchRows; ++r) {
        __ubuf__ half* p0 = proj0 + r * kN0;
        __ubuf__ half* p1 = proj1 + r * kN1;
        __ubuf__ half* aOut = actOut + r * kActDim;
        SiluQuarterF32X4(aOut + 0U, p0 + 0U, m64, aOut + 64U, p0 + 64U, m64, aOut + 144U, p1 + 0U, m64, aOut + 208U,
                         p1 + 64U, m48);
        SiluQuarterF32(aOut + 128U, p0 + 128U, m16);
        Reg::RegTensor<float> g;
        Reg::RegTensor<float> e;
        Reg::RegTensor<half> h;
        Reg::RegTensor<half> enc;
        LoadHalfF32(g, p1 + 112U, m4);
        Reg::Muls(g, g, 0.25f, m4);
        Reg::Cast<half, float, kRound>(h, g, m4);
        Reg::Cast<float, half, kExpand>(g, h, m4);
        Reg::Muls(e, g, -1.0f, m4);
        Reg::Mins(e, e, 80.0f, m4);
        Reg::Exp(e, e, m4);
        Reg::Adds(e, e, 1.0f, m4);
        Reg::Div(g, ones, e, m4);
        Reg::Cast<half, float, kRound>(h, g, m4);
        Reg::Cast<float, half, kExpand>(g, h, m4);
        Reg::Muls(g, g, 2.0f, m4);
        Reg::Select(g, g, zeros, m4);
        Reg::Cast<half, float, kRound>(enc, g, m16);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(gateOut + r * kGateStride, enc, m16);
    }
}

__simd_vf__ inline void HcGatesBatchSlotVF(__ubuf__ half* slotBase, uint32_t batchRows)
{
    HcGatesComputeCore(slotBase + kGbProj0Off, slotBase + kGbProj1Off, slotBase + kGbActOff, slotBase + kGbGateOff,
                       batchRows);
}

__simd_vf__ inline void HcGatesTailBatchVF(__ubuf__ half* proj0, __ubuf__ half* proj1, __ubuf__ half* actOut,
                                           __ubuf__ half* gateOut, uint32_t batchRows)
{
    HcGatesComputeCore(proj0, proj1, actOut, gateOut, batchRows);
}

template <bool Residual>
__aicore__ inline void RunWbHcNdg(GM_ADDR resAddr, GM_ADDR gainAddr, GM_ADDR wDownAddr, GM_ADDR liveAddr,
                                  GM_ADDR delAddr, GM_ADDR prevGatesAddr, GM_ADDR updAddr, GM_ADDR normAddr,
                                  GM_ADDR actAddr, GM_ADDR postGatesAddr, uint32_t totalRows, float epsilon)
{
    GlobalTensor<half> resGm;
    GlobalTensor<half> delGm;
    GlobalTensor<half> prevGatesGm;
    GlobalTensor<half> gainGm;
    GlobalTensor<half> wDownGm;
    GlobalTensor<half> updGm;
    GlobalTensor<half> normGm;
    GlobalTensor<half> actGm;
    GlobalTensor<half> postGatesGm;

    const uint64_t totalRows64 = static_cast<uint64_t>(totalRows);
    resGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(resAddr), totalRows64 * kWidth);
    if constexpr (Residual) {
        delGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(delAddr), totalRows64 * kChannels);
        prevGatesGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(prevGatesAddr), totalRows64 * kGateStride);
        updGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(updAddr), totalRows64 * kWidth);
    } else {
        static_cast<void>(delAddr);
        static_cast<void>(prevGatesAddr);
        static_cast<void>(updAddr);
    }
    gainGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gainAddr), kWidth);
    wDownGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wDownAddr), static_cast<uint64_t>(kKTiles) * kBTile);
    normGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(normAddr), totalRows64 * kWidth);
    actGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(actAddr), totalRows64 * kActDim);
    postGatesGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(postGatesAddr), totalRows64 * kGateStride);

    // Static local memory views (0 TPipe -> 0 reg-form WAIT_FLAG!).
    LocalTensor<float> gainScrUb(TPosition::VECCALC, kOffGainUb, kWidth);
    LocalTensor<half> prevGSub(TPosition::VECCALC, kOffGateUb, 2U * kGateChunkRows * kGateStride);
    LocalTensor<float> statsUb(TPosition::VECCALC, kOffStatsUb, 64U);
    LocalTensor<half> resUb(TPosition::VECCALC, kOffResUb, 3U * kWidth);
    LocalTensor<half> normUb(TPosition::VECCALC, kOffNormUb, 2U * kWidth);
    LocalTensor<half> delUb(TPosition::VECCALC, kOffDelUb, 3U * kChannels);
    LocalTensor<half> workUb(TPosition::VECCALC, kOffWorkUb, kTailOutOffElems + 2U * kTailOutSlotElems);
    LocalTensor<int32_t> liveUb(TPosition::VECCALC, kOffStatsUb, 8U);

    LocalTensor<half> bPinL1(TPosition::B1, kOffBPinL1, kPinnedKT * kBTile);
    LocalTensor<half> bStrL1(TPosition::B1, kOffBStrL1, 2U * kBSubElems);
    LocalTensor<half> aL1(TPosition::A1, kOffAL1, 2U * kAL1SlotElems);
    LocalTensor<half> l0A(TPosition::A2, 0U, 2U * kL0ASlotElems);
    LocalTensor<half> l0B(TPosition::B2, 0U, 2U * kBStepTotal);
    LocalTensor<half> l0C(TPosition::CO1, 0U, kMaxTileRows * kN);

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
    const uint32_t activeAligned = ((liveRows + kRowAlign - 1U) / kRowAlign) * kRowAlign;
    const uint32_t activeRows = (activeAligned < totalRows) ? activeAligned : totalRows;

    // Build minimum-count balanced tile schedule (first tile <= 128 when remainder allows -> -47% startup bubble!).
    constexpr uint32_t kMaxTiles = (kMaxRows + kMaxTileRows - 1U) / kMaxTileRows + 1U;
    uint32_t tileStart[kMaxTiles];
    uint32_t tileRows[kMaxTiles];
    const uint32_t numTiles = (activeRows + kMaxTileRows - 1U) / kMaxTileRows;
    if (numTiles == 1U) {
        tileStart[0] = 0U;
        tileRows[0] = activeRows;
    } else {
        const uint32_t rem = activeRows - (numTiles - 1U) * kMaxTileRows;
        uint32_t firstM = kMaxTileRows;
        uint32_t lastM = kMaxTileRows;
        if (rem < kTailMaxRows) {
            firstM = kTailMaxRows;
            lastM = rem + (kMaxTileRows - kTailMaxRows);
        } else if (rem < kMaxTileRows) {
            firstM = rem;
            lastM = kMaxTileRows;
        }
        uint32_t cur = 0U;
        for (uint32_t ti = 0U; ti < numTiles; ++ti) {
            tileStart[ti] = cur;
            const uint32_t mVal = (ti == 0U) ? firstM : ((ti + 1U == numTiles) ? lastM : kMaxTileRows);
            tileRows[ti] = mVal;
            cur += mVal;
        }
    }

    CopyContig2D(resUb[0U], gainGm, kWidth);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    bool pinnedWaitDone = false;

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    VF_CALL<WidenAddOneGainVF>(reinterpret_cast<__ubuf__ float*>(gainScrUb.GetPhyAddr()),
                               reinterpret_cast<__ubuf__ half*>(resUb[0U].GetPhyAddr()));
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    PipeBarrier<PIPE_V>();

    // Double-buffered prevGSub (EV3/EV4 on MTE2<->V) + 3-slot resUb/delUb (EV0/1/2 on MTE2<->V & MTE3->MTE2):
    const uint32_t totalGateChunks = (activeRows + kGateChunkRows - 1U) / kGateChunkRows;
    uint32_t gateActiveChunk = 0xFFFFFFFFU;
    bool gateVBusy[2] = {false, false};
    bool resMte3Busy[3] = {false, false, false};
    bool normMte3Busy[2] = {false, false};
    bool delVBusy[3] = {false, false, false};
    uint32_t wbIdx = 0U;

    auto prefetchGateChunk = [&](uint32_t chunkIdx) __aicore__ {
        if constexpr (!Residual) {
            return;
        }
        if (chunkIdx >= totalGateChunks) {
            return;
        }
        const uint32_t gSlot = chunkIdx & 1U;
        if (gateVBusy[gSlot]) {
            WaitEv34<PIPE_V, PIPE_MTE2>(gSlot);
            gateVBusy[gSlot] = false;
        }
        const uint32_t gBase = chunkIdx * kGateChunkRows;
        const uint32_t gCount = (activeRows - gBase < kGateChunkRows) ? (activeRows - gBase) : kGateChunkRows;
        CopyContig2D(prevGSub[gSlot * kGateChunkRows * kGateStride],
                     prevGatesGm[static_cast<uint64_t>(gBase) * kGateStride], gCount * kGateStride);
        SetEv34<PIPE_MTE2, PIPE_V>(gSlot);
    };

    if constexpr (Residual) {
        prefetchGateChunk(0U);
        prefetchGateChunk(1U);
    }

    auto prefetchWbRow = [&](uint32_t row, uint32_t idx) __aicore__ {
        const uint32_t rSl = idx % 3U;
        if (resMte3Busy[rSl]) {
            WaitEv012<PIPE_MTE3, PIPE_MTE2>(rSl);
            resMte3Busy[rSl] = false;
        }
        if (delVBusy[rSl]) {
            WaitEv012<PIPE_V, PIPE_MTE2>(rSl);
            delVBusy[rSl] = false;
        }
        if constexpr (Residual) {
            CopyContig2D(delUb[rSl * kChannels], delGm[static_cast<uint64_t>(row) * kChannels], kChannels);
        }
        CopyContig2D(resUb[rSl * kWidth], resGm[static_cast<uint64_t>(row) * kWidth], kWidth);
        SetEv012<PIPE_MTE2, PIPE_V>(rSl);
    };

    auto computeEmitWbRow = [&](uint32_t row, uint32_t idx) __aicore__ {
        const uint32_t rSl = idx % 3U;
        const uint32_t nSl = idx & 1U;
        const uint32_t chunkIdx = row / kGateChunkRows;
        const uint32_t gSlot = chunkIdx & 1U;
        if constexpr (Residual) {
            if (chunkIdx != gateActiveChunk) {
                WaitEv34<PIPE_MTE2, PIPE_V>(gSlot);
                gateActiveChunk = chunkIdx;
            }
        }
        WaitEv012<PIPE_MTE2, PIPE_V>(rSl);
        if (normMte3Busy[nSl]) {
            WaitEv56<PIPE_MTE3, PIPE_V>(nSl);
            normMte3Busy[nSl] = false;
        }

        auto* rPtr = reinterpret_cast<__ubuf__ half*>(resUb[rSl * kWidth].GetPhyAddr());
        auto* nPtr = reinterpret_cast<__ubuf__ half*>(normUb[nSl * kWidth].GetPhyAddr());
        auto* gPtr = reinterpret_cast<__ubuf__ float*>(gainScrUb.GetPhyAddr());
        auto* stPtr = reinterpret_cast<__ubuf__ float*>(statsUb.GetPhyAddr());
        if constexpr (Residual) {
            auto* dPtr = reinterpret_cast<__ubuf__ half*>(delUb[rSl * kChannels].GetPhyAddr());
            const uint32_t local = row & (kGateChunkRows - 1U);
            auto* gtPtr = reinterpret_cast<__ubuf__ half*>(
                prevGSub[(gSlot * kGateChunkRows + local) * kGateStride].GetPhyAddr());
            VF_CALL<ResWbHcNormRowVF>(rPtr, nPtr, dPtr, gPtr, gtPtr, stPtr, epsilon);
            if (((row & (kGateChunkRows - 1U)) == (kGateChunkRows - 1U)) || (row + 1U == activeRows)) {
                SetEv34<PIPE_V, PIPE_MTE2>(gSlot);
                gateVBusy[gSlot] = true;
                prefetchGateChunk(chunkIdx + 2U);
            }
        } else {
            VF_CALL<HcNormOnlyRowVF>(rPtr, nPtr, gPtr, stPtr, epsilon);
        }

        SetEv012<PIPE_V, PIPE_MTE2>(rSl);
        delVBusy[rSl] = true;

        SetEv56<PIPE_V, PIPE_MTE3>(nSl);
        WaitEv56<PIPE_V, PIPE_MTE3>(nSl);
        if constexpr (Residual) {
            CopyContig2D(updGm[static_cast<uint64_t>(row) * kWidth], resUb[rSl * kWidth], kWidth);
            SetEv012<PIPE_MTE3, PIPE_MTE2>(rSl);
            resMte3Busy[rSl] = true;
        }
        CopyContig2D(normGm[static_cast<uint64_t>(row) * kWidth], normUb[nSl * kWidth], kWidth);
        SetEv56<PIPE_MTE3, PIPE_V>(nSl);
        normMte3Busy[nSl] = true;
    };

    auto drainWbNorm = [&]() __aicore__ {
        for (uint32_t rSl = 0U; rSl < 3U; ++rSl) {
            if (resMte3Busy[rSl]) {
                WaitEv012<PIPE_MTE3, PIPE_MTE2>(rSl);
                resMte3Busy[rSl] = false;
            }
            if (delVBusy[rSl]) {
                WaitEv012<PIPE_V, PIPE_MTE2>(rSl);
                delVBusy[rSl] = false;
            }
        }
        for (uint32_t nSl = 0U; nSl < 2U; ++nSl) {
            if (normMte3Busy[nSl]) {
                WaitEv56<PIPE_MTE3, PIPE_V>(nSl);
                normMte3Busy[nSl] = false;
            }
        }
    };

    auto wbNormStartup = [&](uint32_t count) __aicore__ {
        if (count == 0U) {
            return;
        }
        prefetchWbRow(0U, wbIdx);
        if (count > 1U) {
            prefetchWbRow(1U, wbIdx + 1U);
        }
        for (uint32_t i = 0U; i < count; ++i) {
            if (i + 2U < count) {
                prefetchWbRow(i + 2U, wbIdx + 2U);
            }
            if (i < kPinnedKT) {
                CopyWDownKTile(bPinL1[i * kBTile], wDownGm[static_cast<uint64_t>(i) * kBTile]);
                if (i + 1U == kPinnedKT) {
                    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
                }
            }
            computeEmitWbRow(i, wbIdx);
            ++wbIdx;
        }
        drainWbNorm();
    };

    auto prefetchASub = [&](uint32_t row, uint32_t m, uint32_t kaGlob, uint32_t aSlot) __aicore__ {
        Nd2NzParams ndA{};
        ndA.ndNum = 1U;
        ndA.nValue = static_cast<uint16_t>(m);
        ndA.dValue = static_cast<uint16_t>(kAKTile);
        ndA.srcDValue = static_cast<uint16_t>(kWidth);
        ndA.dstNzC0Stride = static_cast<uint16_t>(m);
        ndA.dstNzNStride = 1U;
        DataCopy(aL1[aSlot * kAL1SlotElems],
                 normGm[static_cast<uint64_t>(row) * kWidth + static_cast<uint64_t>(kaGlob) * kAKTile], ndA);
        SetEv01<PIPE_MTE2, PIPE_MTE1>(aSlot);
    };

    auto prefetchBSub = [&](uint32_t bSubIdx, uint32_t bStrSlot) __aicore__ {
        const uint32_t kt = kPinnedKT + (bSubIdx >> 1U);
        const uint32_t halfIdx = bSubIdx & 1U;
        CopyWDownHalfTile(bStrL1[bStrSlot * kBSubElems], wDownGm, kt, halfIdx);
        SetEv23<PIPE_MTE2, PIPE_MTE1>(bStrSlot);
    };

    LoadData2DParams lb0{};
    lb0.repeatTimes = static_cast<uint8_t>(kBStep0 / kFracElems);
    lb0.srcStride = 1U;
    LoadData2DParams lb1{};
    lb1.repeatTimes = static_cast<uint8_t>(kBStep1 / kFracElems);
    lb1.srcStride = 1U;

    // Startup: only compute tile 0 (128 rows for S=8192 instead of 240 -> -47% startup bubble!) + pinned W_down.
    wbNormStartup(tileRows[0]);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    prefetchASub(tileStart[0], tileRows[0], 0U, 0U);
    prefetchASub(tileStart[0], tileRows[0], 1U, 1U);
    prefetchBSub(0U, 0U);
    prefetchBSub(1U, 1U);

    bool fixMPending = false;
    bool hcGatesUbBusy = false;
    bool tailPending = false;
    uint32_t tailRowBase = 0U;
    uint32_t tailTotalRows = 0U;
    uint32_t tailBatches = 0U;
    uint32_t tailBi = 0U;
    bool tailMte3VBusy[2] = {false, false};

    auto stepOneHcTail = [&]() __aicore__ {
        if (tailBi == 0U) {
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID4);
        }
        const uint32_t sl = tailBi & 1U;
        const uint32_t r0 = tailBi * kTailBatch;
        const uint32_t bRows = (tailTotalRows - r0 < kTailBatch) ? (tailTotalRows - r0) : kTailBatch;
        if (tailMte3VBusy[sl]) {
            WaitEv56<PIPE_MTE3, PIPE_V>(sl);
            tailMte3VBusy[sl] = false;
        }
        auto outSlot = workUb[kTailOutOffElems + sl * kTailOutSlotElems];
        auto* p0Ptr = reinterpret_cast<__ubuf__ half*>(workUb[r0 * kN0].GetPhyAddr());
        auto* p1Ptr = reinterpret_cast<__ubuf__ half*>(workUb[kTailProj0Elems + r0 * kN1].GetPhyAddr());
        auto* actPtr = reinterpret_cast<__ubuf__ half*>(outSlot[0U].GetPhyAddr());
        auto* gatePtr = reinterpret_cast<__ubuf__ half*>(outSlot[kTailOutGateOff].GetPhyAddr());
        VF_CALL<HcGatesTailBatchVF>(p0Ptr, p1Ptr, actPtr, gatePtr, bRows);

        SetEv56<PIPE_V, PIPE_MTE3>(sl);
        WaitEv56<PIPE_V, PIPE_MTE3>(sl);
        CopyContig2D(actGm[static_cast<uint64_t>(tailRowBase + r0) * kActDim], outSlot[0U], bRows * kActDim);
        CopyContig2D(postGatesGm[static_cast<uint64_t>(tailRowBase + r0) * kGateStride], outSlot[kTailOutGateOff],
                     bRows * kGateStride);
        ++tailBi;
        if (tailBi < tailBatches) {
            SetEv56<PIPE_MTE3, PIPE_V>(sl);
            tailMte3VBusy[sl] = true;
        } else {
            if (tailMte3VBusy[sl ^ 1U]) {
                WaitEv56<PIPE_MTE3, PIPE_V>(sl ^ 1U);
                tailMte3VBusy[sl ^ 1U] = false;
            }
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            hcGatesUbBusy = true;
            tailPending = false;
        }
    };

    for (uint32_t ti = 0U; ti < numTiles; ++ti) {
        const uint32_t row = tileStart[ti];
        const uint32_t m = tileRows[ti];
        const uint32_t mFracs = m / kFractal;
        const uint32_t c0Size = m * kN0;
        const uint32_t nextRow = (ti + 1U < numTiles) ? tileStart[ti + 1U] : activeRows;
        const uint32_t nextM = (ti + 1U < numTiles) ? tileRows[ti + 1U] : 0U;

        uint32_t nextCursor = nextRow;
        const uint32_t nextEnd = nextRow + nextM;
        uint32_t wbPrefetched = nextRow;
        bool wbPrimed = false;
        bool wbDrained = (nextM == 0U);
        bool normMte3Synced = false;
        bool aSlotFree[2] = {false, false};
        bool aSlotDone[2] = {false, false};
        bool bSlotFree[2] = {false, false};
        bool nextAPrefetched[2] = {false, false};
        bool nextBPrefetched[2] = {false, false};

        constexpr uint32_t kStepFracs = kKStep / kFractal; // 2
        LoadData2DParams la{};
        la.repeatTimes = static_cast<uint8_t>(kStepFracs);
        la.srcStride = static_cast<uint16_t>(mFracs);
        auto loadStep = [&](uint32_t l0Slot, uint32_t aSlot, uint32_t aSubStep, uint32_t kt, uint32_t step) __aicore__ {
            auto dstA = l0A[l0Slot * kL0ASlotElems];
            auto dstB = l0B[l0Slot * kBStepTotal];
            uint32_t srcOff = aSlot * kAL1SlotElems + aSubStep * kStepFracs * mFracs * kFracElems;
            uint32_t dstOff = 0U;
            for (uint32_t r = 0U; r < mFracs; ++r) {
                LoadData(dstA[dstOff], aL1[srcOff], la);
                dstOff += kStepFracs * kFracElems;
                srcOff += kFracElems;
            }
            if (kt < kPinnedKT) {
                LoadData(dstB, bPinL1[kt * kBTile + step * kBStep0], lb0);
                LoadData(dstB[kBStep0], bPinL1[kt * kBTile + kKTile * kN0 + step * kBStep1], lb1);
            } else {
                const uint32_t bSubIdx = (kt - kPinnedKT) * 2U + (step >> 2U);
                const uint32_t bStrSlot = bSubIdx & 1U;
                const uint32_t locStep = step & (kBSubSteps - 1U);
                const uint32_t baseB = bStrSlot * kBSubElems;
                LoadData(dstB, bStrL1[baseB + locStep * kBStep0], lb0);
                LoadData(dstB[kBStep0], bStrL1[baseB + kBSub0Elems + locStep * kBStep1], lb1);
            }
        };

        auto tryEarlyNextAPrefetch = [&]() __aicore__ {
            if ((nextM == 0U) || !wbDrained) {
                return;
            }
            for (uint32_t s = 0U; s < 2U; ++s) {
                if (aSlotFree[s] && aSlotDone[s] && !nextAPrefetched[s]) {
                    if (!normMte3Synced) {
                        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
                        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
                        normMte3Synced = true;
                    }
                    WaitEv01<PIPE_MTE1, PIPE_MTE2>(s);
                    aSlotFree[s] = false;
                    prefetchASub(nextRow, nextM, s, s);
                    nextAPrefetched[s] = true;
                }
            }
        };

        if (!pinnedWaitDone) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
            pinnedWaitDone = true;
        }
        if (fixMPending) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
            fixMPending = false;
        }

        bool l0Used[2] = {false, false};
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        loadStep(0U, 0U, 0U, 0U, 0U);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

        MmadParams mm{};
        mm.m = static_cast<uint16_t>(m);
        mm.k = static_cast<uint16_t>(kKStep);
        constexpr uint32_t kTotalSteps = kKTiles * kStepsPerKTile; // 256
        for (uint32_t kt = 0U; kt < kKTiles; ++kt) {
            for (uint32_t step = 0U; step < kStepsPerKTile; ++step) {
                const uint32_t gStep = kt * kStepsPerKTile + step;
                const uint32_t l0Slot = gStep & 1U;
                const uint32_t nL0Slot = l0Slot ^ 1U;
                const uint32_t curKaGlob = gStep / kStepsPerASub;
                const uint32_t curASlot = curKaGlob & 1U;
                const uint32_t curASubStep = gStep & (kStepsPerASub - 1U);

                // Issue next wbNorm row (20 KiB) AHEAD of 240 KiB Nd2Nz / 68 KiB W_down so PIPE_V never stalls!
                if (!tailPending && wbPrimed && (wbPrefetched < nextEnd)) {
                    prefetchWbRow(wbPrefetched, wbIdx + (wbPrefetched - nextCursor));
                    ++wbPrefetched;
                }

                // Recycle A/B L1 slots (flags were already set 1 gStep earlier right after last loadStep!).
                if ((curASubStep + 1U == kStepsPerASub) && (curKaGlob + 2U < kATiles)) {
                    WaitEv01<PIPE_MTE1, PIPE_MTE2>(curASlot);
                    aSlotFree[curASlot] = false;
                    prefetchASub(row, m, curKaGlob + 2U, curASlot);
                }
                if ((kt >= kPinnedKT) && ((step & (kBSubSteps - 1U)) + 1U == kBSubSteps)) {
                    const uint32_t bSubIdx = (kt - kPinnedKT) * 2U + (step >> 2U);
                    const uint32_t bStrSlot = bSubIdx & 1U;
                    if (bSubIdx + 2U < kUnpinnedBSubs) {
                        WaitEv23<PIPE_MTE1, PIPE_MTE2>(bStrSlot);
                        bSlotFree[bStrSlot] = false;
                        prefetchBSub(bSubIdx + 2U, bStrSlot);
                    } else if (nextM > 0U) {
                        WaitEv23<PIPE_MTE1, PIPE_MTE2>(bStrSlot);
                        bSlotFree[bStrSlot] = false;
                        prefetchBSub(bStrSlot, bStrSlot);
                        nextBPrefetched[bStrSlot] = true;
                    }
                }

                if (gStep + 1U < kTotalSteps) {
                    const uint32_t nGStep = gStep + 1U;
                    const uint32_t nKt = nGStep / kStepsPerKTile;
                    const uint32_t nStep = nGStep & (kStepsPerKTile - 1U);
                    const uint32_t nKaGlob = nGStep / kStepsPerASub;
                    const uint32_t nASlot = nKaGlob & 1U;
                    const uint32_t nASubStep = nGStep & (kStepsPerASub - 1U);

                    if (nASubStep == 0U) {
                        WaitEv01<PIPE_MTE2, PIPE_MTE1>(nASlot);
                    }
                    if ((nKt >= kPinnedKT) && ((nStep & (kBSubSteps - 1U)) == 0U)) {
                        const uint32_t nbSubIdx = (nKt - kPinnedKT) * 2U + (nStep >> 2U);
                        WaitEv23<PIPE_MTE2, PIPE_MTE1>(nbSubIdx & 1U);
                    }
                    if (l0Used[nL0Slot]) {
                        WaitEv34<PIPE_M, PIPE_MTE1>(nL0Slot);
                        l0Used[nL0Slot] = false;
                    }
                    loadStep(nL0Slot, nASlot, nASubStep, nKt, nStep);
                    SetEv34<PIPE_MTE1, PIPE_M>(nL0Slot);

                    // Immediately signal MTE1->MTE2 on the last step using nASlot / bStrSlot!
                    if (nASubStep + 1U == kStepsPerASub) {
                        SetEv01<PIPE_MTE1, PIPE_MTE2>(nASlot);
                        aSlotFree[nASlot] = true;
                        if (nKaGlob + 2U >= kATiles) {
                            aSlotDone[nASlot] = true;
                        }
                    }
                    if ((nKt >= kPinnedKT) && ((nStep & (kBSubSteps - 1U)) + 1U == kBSubSteps)) {
                        const uint32_t nbSubIdx = (nKt - kPinnedKT) * 2U + (nStep >> 2U);
                        const uint32_t nbSlot = nbSubIdx & 1U;
                        SetEv23<PIPE_MTE1, PIPE_MTE2>(nbSlot);
                        bSlotFree[nbSlot] = true;
                    }
                }

                auto curL0A = l0A[l0Slot * kL0ASlotElems];
                auto curL0B = l0B[l0Slot * kBStepTotal];
                WaitEv34<PIPE_MTE1, PIPE_M>(l0Slot);
                mm.cmatrixInitVal = (gStep == 0U);
                mm.n = static_cast<uint16_t>(kN0);
                Mmad(l0C, curL0A, curL0B, mm);
                mm.n = static_cast<uint16_t>(kN1);
                Mmad(l0C[c0Size], curL0A, curL0B[kBStep0], mm);
                SetEv34<PIPE_M, PIPE_MTE1>(l0Slot);
                l0Used[l0Slot] = true;

                // Vector unit work overlapped with Cube: first drain previous tile's HcGates tail, then wbNorm!
                if (tailPending) {
                    stepOneHcTail();
                } else if (nextCursor < nextEnd) {
                    if (!wbPrimed) {
                        if (hcGatesUbBusy) {
                            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
                            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                            hcGatesUbBusy = false;
                        }
                        prefetchWbRow(nextCursor, wbIdx);
                        wbPrefetched = nextCursor + 1U;
                        if (wbPrefetched < nextEnd) {
                            prefetchWbRow(wbPrefetched, wbIdx + 1U);
                            ++wbPrefetched;
                        }
                        wbPrimed = true;
                    }
                    computeEmitWbRow(nextCursor, wbIdx);
                    ++nextCursor;
                    ++wbIdx;
                    if (nextCursor == nextEnd) {
                        drainWbNorm();
                        wbDrained = true;
                    }
                }
                tryEarlyNextAPrefetch();
            }
        }

        // Clean up any leftover tail / wbNorm (only if nextM > 240, defensive fallback) and L0/L1 flags.
        while (tailPending) {
            stepOneHcTail();
        }
        while (nextCursor < nextEnd) {
            if (!wbPrimed) {
                if (hcGatesUbBusy) {
                    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                    hcGatesUbBusy = false;
                }
                prefetchWbRow(nextCursor, wbIdx);
                wbPrefetched = nextCursor + 1U;
                if (wbPrefetched < nextEnd) {
                    prefetchWbRow(wbPrefetched, wbIdx + 1U);
                    ++wbPrefetched;
                }
                wbPrimed = true;
            } else if (wbPrefetched < nextEnd) {
                prefetchWbRow(wbPrefetched, wbIdx + (wbPrefetched - nextCursor));
                ++wbPrefetched;
            }
            computeEmitWbRow(nextCursor, wbIdx);
            ++nextCursor;
            ++wbIdx;
        }
        if (!wbDrained) {
            drainWbNorm();
            wbDrained = true;
        }
        if (hcGatesUbBusy) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            hcGatesUbBusy = false;
        }
        if (l0Used[0]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        }
        if (l0Used[1]) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
        }

        tryEarlyNextAPrefetch();
        // Drain any unused MTE1->MTE2 flags on the last tile (when nextM == 0).
        for (uint32_t s = 0U; s < 2U; ++s) {
            if (aSlotFree[s]) {
                WaitEv01<PIPE_MTE1, PIPE_MTE2>(s);
                aSlotFree[s] = false;
            }
            if (bSlotFree[s]) {
                WaitEv23<PIPE_MTE1, PIPE_MTE2>(s);
                bSlotFree[s] = false;
            }
        }
        if (nextM > 0U) {
            for (uint32_t s = 0U; s < 2U; ++s) {
                if (!nextAPrefetched[s]) {
                    if (!normMte3Synced) {
                        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
                        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
                        normMte3Synced = true;
                    }
                    prefetchASub(nextRow, nextM, s, s);
                    nextAPrefetched[s] = true;
                }
                if (!nextBPrefetched[s]) {
                    prefetchBSub(s, s);
                    nextBPrefetched[s] = true;
                }
            }
        }

        // Wait for current tile's Mmad + ensure workUb is free from wbNorm before FIX writes to it.
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID5);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5);

        auto* l0CPtr = reinterpret_cast<__cc__ half*>(l0C.GetPhyAddr());
        const uint64_t convM = (kNoQuantNz2Nd << 32U) | static_cast<uint64_t>(m);

        // Split HcGates: headRows (<= 112) runs now; tailRows (<= 128) copies from L0C and overlaps next tile's Cube!
        const uint32_t headRows = (m > kTailMaxRows) ? (m - kTailMaxRows) : 0U;
        const uint32_t tRows = m - headRows;

        if (headRows > 0U) {
            const uint32_t numBatches = (headRows + kGateBatch - 1U) / kGateBatch;
            bool gbVFixBusy[2] = {false, false};
            bool gbMte3VBusy[2] = {false, false};

            auto emitCcToUb = [&](uint32_t slot, uint32_t r0, uint32_t bRows) __aicore__ {
                auto dstSlot = workUb[slot * kGbSlotElems];
                const uint64_t geomP0 = (static_cast<uint64_t>(kN0) << 32U) | (static_cast<uint64_t>(bRows) << 16U) |
                                        (static_cast<uint64_t>(kN0) << 4U);
                const uint64_t geomP1 = (static_cast<uint64_t>(kN1) << 32U) | (static_cast<uint64_t>(bRows) << 16U) |
                                        (static_cast<uint64_t>(kN1) << 4U);
                copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(dstSlot[kGbProj0Off].GetPhyAddr()),
                                     l0CPtr + r0 * kFractal, geomP0, convM);
                copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(dstSlot[kGbProj1Off].GetPhyAddr()),
                                     l0CPtr + c0Size + r0 * kFractal, geomP1, convM);
                SetEv56<PIPE_FIX, PIPE_V>(slot);
            };

            const uint32_t bRows0 = (headRows < kGateBatch) ? headRows : kGateBatch;
            emitCcToUb(0U, 0U, bRows0);

            for (uint32_t bi = 0U; bi < numBatches; ++bi) {
                const uint32_t sl = bi & 1U;
                const uint32_t nsl = sl ^ 1U;
                const uint32_t r0 = bi * kGateBatch;
                const uint32_t bRows = (headRows - r0 < kGateBatch) ? (headRows - r0) : kGateBatch;
                auto curUb = workUb[sl * kGbSlotElems];

                if (bi + 1U < numBatches) {
                    const uint32_t nr0 = (bi + 1U) * kGateBatch;
                    const uint32_t nbRows = (headRows - nr0 < kGateBatch) ? (headRows - nr0) : kGateBatch;
                    if (gbVFixBusy[nsl]) {
                        WaitEv56<PIPE_V, PIPE_FIX>(nsl);
                        gbVFixBusy[nsl] = false;
                    }
                    emitCcToUb(nsl, nr0, nbRows);
                }

                WaitEv56<PIPE_FIX, PIPE_V>(sl);
                if (gbMte3VBusy[sl]) {
                    WaitEv56<PIPE_MTE3, PIPE_V>(sl);
                    gbMte3VBusy[sl] = false;
                }
                VF_CALL<HcGatesBatchSlotVF>(reinterpret_cast<__ubuf__ half*>(curUb.GetPhyAddr()), bRows);
                if (bi + 2U < numBatches) {
                    SetEv56<PIPE_V, PIPE_FIX>(sl);
                    gbVFixBusy[sl] = true;
                }
                SetEv56<PIPE_V, PIPE_MTE3>(sl);
                WaitEv56<PIPE_V, PIPE_MTE3>(sl);
                CopyContig2D(actGm[static_cast<uint64_t>(row + r0) * kActDim], curUb[kGbActOff], bRows * kActDim);
                CopyContig2D(postGatesGm[static_cast<uint64_t>(row + r0) * kGateStride], curUb[kGbGateOff],
                             bRows * kGateStride);
                if (bi + 2U < numBatches) {
                    SetEv56<PIPE_MTE3, PIPE_V>(sl);
                    gbMte3VBusy[sl] = true;
                }
            }
            if (gbVFixBusy[0]) {
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID5);
            }
            if (gbVFixBusy[1]) {
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
            }
            if (gbMte3VBusy[0]) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            }
            if (gbMte3VBusy[1]) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            }
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
            set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID5);
        }

        // Emit tailRows (<= 128) in 2 bulk L0C->UB copies, immediately freeing L0C for next tile's Cube!
        const uint64_t geomT0 = (static_cast<uint64_t>(kN0) << 32U) | (static_cast<uint64_t>(tRows) << 16U) |
                                (static_cast<uint64_t>(kN0) << 4U);
        const uint64_t geomT1 = (static_cast<uint64_t>(kN1) << 32U) | (static_cast<uint64_t>(tRows) << 16U) |
                                (static_cast<uint64_t>(kN1) << 4U);
        copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(workUb[0U].GetPhyAddr()), l0CPtr + headRows * kFractal,
                             geomT0, convM);
        copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(workUb[kTailProj0Elems].GetPhyAddr()),
                             l0CPtr + c0Size + headRows * kFractal, geomT1, convM);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID4);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
        fixMPending = true;

        tailPending = true;
        tailRowBase = row + headRows;
        tailTotalRows = tRows;
        tailBatches = (tRows + kTailBatch - 1U) / kTailBatch;
        tailBi = 0U;
        tailMte3VBusy[0] = false;
        tailMte3VBusy[1] = false;
    }

    // Drain final tile's tail HcGates & cleanup all pending flags!
    while (tailPending) {
        stepOneHcTail();
    }
    if (hcGatesUbBusy) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }
    if (fixMPending) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
    }
    if constexpr (Residual) {
        if (gateVBusy[0]) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
        }
        if (gateVBusy[1]) {
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
} // namespace

extern "C" __global__ __aicore__ void mhc_add_rms_norm_down_inject_local_lm(
    GM_ADDR residual, GM_ADDR gain, GM_ADDR w_down, GM_ADDR last_live_row, GM_ADDR delta, GM_ADDR prev_gates,
    GM_ADDR updated, GM_ADDR normalized, GM_ADDR hc_act, GM_ADDR post_gates, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MhcAddRmsNormDownInjectTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(t, tiling);
    static_cast<void>(workspace);
    if ((GetBlockIdx() != 0U) || (t.rows < kRowAlign) || (t.rows > kMaxRows) || ((t.rows % kRowAlign) != 0U) ||
        (residual == nullptr) || (gain == nullptr) || (w_down == nullptr) || (last_live_row == nullptr) ||
        (normalized == nullptr) || (hc_act == nullptr) || (post_gates == nullptr)) {
        return;
    }
    if ((t.hasResidual != 0U) && ((delta == nullptr) || (prev_gates == nullptr) || (updated == nullptr))) {
        return;
    }

    if (t.hasResidual != 0U) {
        RunWbHcNdg<true>(residual, gain, w_down, last_live_row, delta, prev_gates, updated, normalized, hc_act,
                         post_gates, t.rows, t.epsilon);
    } else {
        RunWbHcNdg<false>(residual, gain, w_down, last_live_row, nullptr, nullptr, nullptr, normalized, hc_act,
                          post_gates, t.rows, t.epsilon);
    }
}
