// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "kernel_operator.h"

namespace q3k_g16 {
using AscendC::DataCopyParams;
using AscendC::GlobalTensor;
using AscendC::LoadData2DParams;
using AscendC::LocalTensor;
using AscendC::RoundMode;
namespace MicroAPI = AscendC::MicroAPI;

constexpr uint32_t kCubeM = 16;
constexpr uint32_t kCubeK = 64;
constexpr uint32_t kSuperBlocks = 4; // 4 x K=64 = K=256 super-block per MTE2 burst
constexpr uint32_t kSubPerCube = 4;  // 4 x G=16 subgroups per K=64 Cube step
constexpr uint32_t kTileN = 256;
constexpr uint32_t kChunkN = 512; // Unpack & accumulate 512 cols (2 tiles) per burst
constexpr uint32_t kFractalN = 16;
constexpr uint32_t kFractalsPerTile = kTileN / kFractalN;     // 16
constexpr uint32_t kFractalsPerChunk = kChunkN / kFractalN;   // 32
constexpr uint32_t kW2ChunkBytes = kFractalsPerChunk * 256;   // 8,192 B
constexpr uint32_t kW3HiChunkBytes = kFractalsPerChunk * 128; // 4,096 B
constexpr uint32_t kS4TileBytes = kFractalsPerTile * 512;     // 8,192 B
constexpr uint32_t kS4ChunkBytes = kFractalsPerChunk * 512;   // 16,384 B
constexpr uint32_t kA1CubeBytes = kCubeM * kCubeK;            // 1,024 B
constexpr uint32_t kDotTile = kCubeM * kTileN;                // 4,096 int32 = 16 KiB
constexpr uint32_t kDepth = 3;                                // 3-slot K=256 L1 ring (696 KiB <= 1024 KiB)
constexpr uint32_t kSlotBytes = 232 * 1024;                   // Fits 4xK=64 W3/W2 Down (<=228K) & 1xK=64 W8 (72K)

constexpr MicroAPI::CastTrait kDotToFloat = {MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::UNKNOWN,
                                             MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kHalfToFloat = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                              MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kToHalf = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
                                         MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncPipe()
{
    set_flag(Src, Dst, EVENT_ID7);
    wait_flag(Src, Dst, EVENT_ID7);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetRingEv(uint32_t slot)
{
    if (slot == 0U)
        set_flag(Src, Dst, EVENT_ID0);
    else if (slot == 1U)
        set_flag(Src, Dst, EVENT_ID1);
    else
        set_flag(Src, Dst, EVENT_ID2);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitRingEv(uint32_t slot)
{
    if (slot == 0U)
        wait_flag(Src, Dst, EVENT_ID0);
    else if (slot == 1U)
        wait_flag(Src, Dst, EVENT_ID1);
    else
        wait_flag(Src, Dst, EVENT_ID2);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv45(uint32_t slot)
{
    if (slot == 0U)
        set_flag(Src, Dst, EVENT_ID4);
    else
        set_flag(Src, Dst, EVENT_ID5);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv45(uint32_t slot)
{
    if (slot == 0U)
        wait_flag(Src, Dst, EVENT_ID4);
    else
        wait_flag(Src, Dst, EVENT_ID5);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv67(uint32_t slot)
{
    if (slot == 0U)
        set_flag(Src, Dst, EVENT_ID6);
    else
        set_flag(Src, Dst, EVENT_ID7);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv67(uint32_t slot)
{
    if (slot == 0U)
        wait_flag(Src, Dst, EVENT_ID6);
    else
        wait_flag(Src, Dst, EVENT_ID7);
}

__aicore__ inline uint32_t NextRingSlot(uint32_t slot) { return (slot == 2U) ? 0U : (slot + 1U); }

// Safe GM->L1 DMA helper: dav-l300 1D DataCopy blockLen is 12-bit (max 4095 blocks = 131,040 B).
// Any >= 32 KiB multiple uses 2D DataCopyParams{bytes/32768, 1024, 0, 0} to avoid 4096->0 wraparound!
template <typename T>
__aicore__ inline void CopyGmToL1Safe(LocalTensor<T> dst, const GlobalTensor<T>& src, uint64_t elemOff, uint32_t elems)
{
    const uint32_t bytes = elems * static_cast<uint32_t>(sizeof(T));
    if (bytes >= 32768U && (bytes % 32768U) == 0U) {
        const DataCopyParams p{static_cast<uint16_t>(bytes / 32768U), 1024U, 0U, 0U};
        AscendC::DataCopy(dst, src[elemOff], p);
    } else {
        AscendC::DataCopy(dst, src[elemOff], elems);
    }
}

__aicore__ inline void CopyL0CToUbI32(LocalTensor<int32_t> dst, LocalTensor<int32_t> src, uint32_t mSize,
                                      uint16_t nSize, uint16_t srcStride)
{
    constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2);
    const uint64_t geom = (static_cast<uint64_t>(nSize) << 32) | (static_cast<uint64_t>(mSize) << 16) |
                          (static_cast<uint64_t>(nSize) << 4);
    const uint64_t conv = (kNoQuantNz2Nd << 32) | static_cast<uint64_t>(srcStride);
    copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
                         reinterpret_cast<__cc__ int32_t*>(src.GetPhyAddr()), geom, conv);
}

// Pre-pack ALL K/64 activation blocks from contiguous UB actUb[batch, K] into L1 a1[K/64, 16, 64] NZ
// AND compute ALL G=16 subgroup sums sxAll[batch, K/16] in 2 vector instructions per row (Mode==0 only)!
// Eliminates PackSubgroupsG16 completely from the inner k64 loop!
template <uint32_t K, int Mode>
__aicore__ inline void PrepackActivationsG16(LocalTensor<int8_t> a1Dst, LocalTensor<int8_t> actUb,
                                             LocalTensor<uint8_t> stageUb16K, LocalTensor<float> sxAll,
                                             LocalTensor<float> tmpF32Ub16K, uint32_t batch)
{
    constexpr uint32_t kBlocks = K / kCubeK; // 32 for Gate, 8 for Down
    constexpr uint32_t kSubGroups = K / 16U; // 128 for Gate, 32 for Down
    constexpr uint32_t kStageBlocks = 16U;   // 16 x 1 KiB = 16 KiB per MTE3 burst
    constexpr uint32_t kPasses = (kBlocks + kStageBlocks - 1U) / kStageBlocks;

    auto* srcU16 = reinterpret_cast<__ubuf__ uint16_t*>(actUb.GetPhyAddr());
    auto* dstU16 = reinterpret_cast<__ubuf__ uint16_t*>(stageUb16K.GetPhyAddr());
    uint32_t len8 = 8U;
    uint32_t len16 = 16U;
    const uint16_t batch16 = static_cast<uint16_t>(batch);

    for (uint32_t pass = 0U; pass < kPasses; ++pass) {
        const uint32_t k0 = pass * kStageBlocks;
        const uint32_t cnt = (k0 + kStageBlocks <= kBlocks) ? kStageBlocks : (kBlocks - k0);
        const uint16_t cnt16 = static_cast<uint16_t>(cnt);
        AscendC::Duplicate(stageUb16K.ReinterpretCast<int32_t>(), int32_t{0}, (cnt * kA1CubeBytes) / 4U);
        AscendC::PipeBarrier<PIPE_V>();

        __VEC_SCOPE__
        {
            auto m8 = MicroAPI::UpdateMask<uint16_t>(len8);
            auto m16 = MicroAPI::UpdateMask<uint16_t>(len16);
            MicroAPI::RegTensor<uint16_t> vOnes, vZero, vMaskEven, vMaskOdd;
            MicroAPI::Duplicate(vOnes, uint16_t(0xFFFF), m16);
            MicroAPI::Duplicate(vZero, uint16_t(0), m16);
            MicroAPI::Or(vMaskEven, vZero, vOnes, m8);
            MicroAPI::Xor(vMaskOdd, vOnes, vMaskEven, m16);
            for (uint16_t bk = 0U; bk < cnt16; ++bk) {
                const uint32_t k64 = k0 + static_cast<uint32_t>(bk);
                const uint32_t blkDst = static_cast<uint32_t>(bk) * 512U; // in uint16 (1024 B)
                for (uint16_t r = 0U; r < batch16; ++r) {
                    const uint32_t sRow = static_cast<uint32_t>(r) * (K / 2U) + k64 * 32U;
                    // nzBlk = 0 (bytes 0..31 -> sub 0 even, sub 1 odd)
                    MicroAPI::RegTensor<uint16_t> v0, v0e, v0o;
                    MicroAPI::DataCopy(v0, srcU16 + sRow);
                    MicroAPI::And(v0e, v0, vMaskEven, m16);
                    MicroAPI::And(v0o, v0, vMaskOdd, m16);
                    MicroAPI::DataCopy(dstU16 + blkDst + static_cast<uint32_t>(r) * 16U, v0e, m16);
                    MicroAPI::DataCopy(dstU16 + blkDst + (batch + static_cast<uint32_t>(r)) * 16U, v0o, m16);
                    // nzBlk = 1 (bytes 32..63 -> sub 2 even, sub 3 odd)
                    MicroAPI::RegTensor<uint16_t> v1, v1e, v1o;
                    MicroAPI::DataCopy(v1, srcU16 + sRow + 16U);
                    MicroAPI::And(v1e, v1, vMaskEven, m16);
                    MicroAPI::And(v1o, v1, vMaskOdd, m16);
                    MicroAPI::DataCopy(dstU16 + blkDst + 256U + (2U * batch + static_cast<uint32_t>(r)) * 16U, v1e,
                                       m16);
                    MicroAPI::DataCopy(dstU16 + blkDst + 256U + (3U * batch + static_cast<uint32_t>(r)) * 16U, v1o,
                                       m16);
                }
            }
        }
        SyncPipe<PIPE_V, PIPE_MTE3>();
        AscendC::DataCopy(a1Dst[k0 * kA1CubeBytes], stageUb16K.ReinterpretCast<int8_t>(), cnt * kA1CubeBytes);
        SyncPipe<PIPE_MTE3, PIPE_V>();
    }

    if constexpr (Mode == 0) {
        // Compute ALL sxAll[0..batch*kSubGroups) in a SINGLE batched Vector pass!
        // Caller passes sumsUb (32 KiB = 8192 float) as tmpF32Ub32K and stageUb16K (16 KiB = 8192 half) as rowHalf.
        const uint32_t totalElems = batch * K;
        auto rowHalf = stageUb16K.ReinterpretCast<half>();
        auto rowF32 = tmpF32Ub16K;
        auto blkSum = stageUb16K.ReinterpretCast<float>();
        AscendC::Cast(rowHalf, actUb, RoundMode::CAST_NONE, totalElems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(rowF32, rowHalf, RoundMode::CAST_NONE, totalElems);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::BlockReduceSum(blkSum, rowF32, totalElems / 64U, 64, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::PairReduceSum(sxAll, blkSum, (totalElems / 8U) / 64U, 64, 1, 1, 8);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(sxAll.ReinterpretCast<int32_t>(), sxAll, RoundMode::CAST_RINT, batch * kSubGroups);
        AscendC::PipeBarrier<PIPE_V>();
    }
    SyncPipe<PIPE_MTE3, PIPE_MTE1>();
}

// 1-shot 32-fractal (N=512) 0x3333 SIMD Vector unpack (2x unrolled to hide ALU latency): 8 KiB W2 -> 16 KiB s4.
__aicore__ inline void UnpackChunkW2(LocalTensor<uint8_t> dstS4, LocalTensor<uint8_t> srcW2)
{
    auto* src = reinterpret_cast<__ubuf__ uint16_t*>(srcW2.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ uint16_t*>(dstS4.GetPhyAddr());
    constexpr uint16_t kFracs16 = static_cast<uint16_t>(kFractalsPerChunk);
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<uint16_t>();
        MicroAPI::RegTensor<uint16_t> mask3333;
        MicroAPI::RegTensor<int16_t> vShift2;
        MicroAPI::Duplicate(mask3333, uint16_t(0x3333), all);
        MicroAPI::Duplicate(vShift2, int16_t(2), all);
        for (uint16_t f = 0U; f < kFracs16; f += 2U) {
            MicroAPI::RegTensor<uint16_t> p0, p1, lo0, lo1, hi0, hi1;
            const uint32_t sBase = static_cast<uint32_t>(f) * 128U;
            const uint32_t dBase = static_cast<uint32_t>(f) * 256U;
            MicroAPI::DataCopy(p0, src + sBase);
            MicroAPI::DataCopy(p1, src + sBase + 128U);
            MicroAPI::And(lo0, p0, mask3333, all);
            MicroAPI::And(lo1, p1, mask3333, all);
            MicroAPI::ShiftRight(hi0, p0, vShift2, all);
            MicroAPI::ShiftRight(hi1, p1, vShift2, all);
            MicroAPI::And(hi0, hi0, mask3333, all);
            MicroAPI::And(hi1, hi1, mask3333, all);
            MicroAPI::DataCopy(dst + dBase, lo0, all);
            MicroAPI::DataCopy(dst + dBase + 128U, hi0, all);
            MicroAPI::DataCopy(dst + dBase + 256U, lo1, all);
            MicroAPI::DataCopy(dst + dBase + 384U, hi1, all);
        }
    }
}

// Fused 1-pass 32-fractal (N=512) W3 unpack with 4-quarter interleaved scheduling to hide Vector ALU RAW latency.
__aicore__ inline void UnpackChunkW3(LocalTensor<uint8_t> dstS4, LocalTensor<uint8_t> srcLo2,
                                     LocalTensor<uint8_t> srcHi1)
{
    auto* loSrc = reinterpret_cast<__ubuf__ uint16_t*>(srcLo2.GetPhyAddr());
    auto* hiSrc = reinterpret_cast<__ubuf__ uint16_t*>(srcHi1.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ uint16_t*>(dstS4.GetPhyAddr());
    constexpr uint16_t kFracs16 = static_cast<uint16_t>(kFractalsPerChunk);
    uint32_t maskLen64 = 64U;
    __VEC_SCOPE__
    {
        auto mask64 = MicroAPI::UpdateMask<uint16_t>(maskLen64);
        MicroAPI::RegTensor<uint16_t> mask3333, mask1111, mulC;
        MicroAPI::RegTensor<int16_t> vShift1, vShift2;
        MicroAPI::Duplicate(mask3333, uint16_t(0x3333), mask64);
        MicroAPI::Duplicate(mask1111, uint16_t(0x1111), mask64);
        MicroAPI::Duplicate(mulC, uint16_t(0x000C), mask64);
        MicroAPI::Duplicate(vShift1, int16_t(1), mask64);
        MicroAPI::Duplicate(vShift2, int16_t(2), mask64);
        for (uint16_t f = 0U; f < kFracs16; ++f) {
            const uint32_t loBase = static_cast<uint32_t>(f) * 128U;
            const uint32_t dstBase = static_cast<uint32_t>(f) * 256U;
            MicroAPI::RegTensor<uint16_t> p0, p1, p0s, p1s, h0, h1, h2, h3;
            MicroAPI::RegTensor<uint16_t> b0, b1, b2, b3, q0, q1, q2, q3;
            MicroAPI::DataCopy(p0, loSrc + loBase);
            MicroAPI::DataCopy(p1, loSrc + loBase + 64U);
            MicroAPI::DataCopy(h0, hiSrc + static_cast<uint32_t>(f) * 64U);

            MicroAPI::ShiftRight(p0s, p0, vShift2, mask64);
            MicroAPI::ShiftRight(p1s, p1, vShift2, mask64);
            MicroAPI::ShiftRight(h1, h0, vShift1, mask64);
            MicroAPI::ShiftRight(h2, h1, vShift1, mask64);
            MicroAPI::ShiftRight(h3, h2, vShift1, mask64);

            MicroAPI::And(q0, p0, mask3333, mask64);
            MicroAPI::And(q1, p1, mask3333, mask64);
            MicroAPI::And(q2, p0s, mask3333, mask64);
            MicroAPI::And(q3, p1s, mask3333, mask64);

            MicroAPI::And(b0, h0, mask1111, mask64);
            MicroAPI::And(b1, h1, mask1111, mask64);
            MicroAPI::And(b2, h2, mask1111, mask64);
            MicroAPI::And(b3, h3, mask1111, mask64);

            MicroAPI::Mul(b0, b0, mulC, mask64);
            MicroAPI::Mul(b1, b1, mulC, mask64);
            MicroAPI::Mul(b2, b2, mulC, mask64);
            MicroAPI::Mul(b3, b3, mulC, mask64);

            MicroAPI::Or(q0, q0, b0, mask64);
            MicroAPI::Or(q1, q1, b1, mask64);
            MicroAPI::Or(q2, q2, b2, mask64);
            MicroAPI::Or(q3, q3, b3, mask64);

            MicroAPI::DataCopy(dst + dstBase, q0, mask64);
            MicroAPI::DataCopy(dst + dstBase + 64U, q1, mask64);
            MicroAPI::DataCopy(dst + dstBase + 128U, q2, mask64);
            MicroAPI::DataCopy(dst + dstBase + 192U, q3, mask64);
        }
    }
}

// Large contiguous K=256 super-block MTE2 burst with 12-bit-safe 2D DMA!
template <uint32_t N, int Mode>
__aicore__ inline void QueueK256(LocalTensor<uint8_t> bank, const GlobalTensor<uint8_t>& wLo,
                                 const GlobalTensor<uint8_t>& wHi, const GlobalTensor<uint8_t>& scales,
                                 const GlobalTensor<half>& super, uint32_t slot, uint64_t expert, uint32_t sbIdx,
                                 uint32_t numSuperBlocks, uint32_t superShift)
{
    constexpr uint32_t loBytes4 = kSuperBlocks * (N / kFractalN) * 256U;
    constexpr uint32_t hiBytes4 = (Mode == 1) ? (kSuperBlocks * (N / kFractalN) * 128U) : 0U;
    constexpr uint32_t scBytes4 = kSuperBlocks * kSubPerCube * N;
    constexpr uint32_t supElems = (Mode == 0) ? (2U * N) : N;
    const uint32_t supCount = kSuperBlocks >> superShift;
    static_assert(loBytes4 + hiBytes4 + scBytes4 + (Mode == 0 ? 4U : 1U) * supElems * sizeof(half) <= kSlotBytes);

    auto dst = bank[slot * kSlotBytes];
    const uint64_t sbGlobal = expert * numSuperBlocks + sbIdx;
    CopyGmToL1Safe(dst, wLo, sbGlobal * loBytes4, loBytes4);
    if constexpr (Mode == 1) {
        CopyGmToL1Safe(dst[loBytes4], wHi, sbGlobal * hiBytes4, hiBytes4);
    }
    CopyGmToL1Safe(dst[loBytes4 + hiBytes4], scales, sbGlobal * scBytes4, scBytes4);
    CopyGmToL1Safe(dst[loBytes4 + hiBytes4 + scBytes4].ReinterpretCast<half>(), super, sbGlobal * supCount * supElems,
                   supCount * supElems);
    SetRingEv<PIPE_MTE2, PIPE_MTE1>(slot);
}

// Zero-UB, Zero-PipeBarrier, Branchless-VLOOP 512-col (2-tile) accumulation:
//  1) 1x 256B scale load per sub (reused across all 4x64 cols via hardware UnPack — 4x fewer loads!)
//  2) 256-lane uint8_t And/ShiftRight for W2 lo4/hi4 split (4x wider!)
//  3) Exact int32_t dot*sc and mn*sx accumulation (0-ULP bit-exact, cuts int32->float Casts by 83-87.5%!)
//  4) ZERO branches inside __VEC_SCOPE__ sub-loops to preserve dav-l300 hardware VLOOP!
template <uint32_t N, uint32_t K, int Mode>
__aicore__ inline void AccumulateChunk512(LocalTensor<float> sums, LocalTensor<int32_t> dotSlot0,
                                          LocalTensor<int32_t> dotSlot1, LocalTensor<uint8_t> scalesUb,
                                          LocalTensor<half> superUb, LocalTensor<float> sxAll, uint32_t batch,
                                          uint32_t ch, uint32_t k64)
{
    constexpr uint32_t kSubGroups = K / 16U;
    const uint32_t chBase = ch * kChunkN;

    auto* accPtr = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
    auto* dotPtr0 = reinterpret_cast<__ubuf__ int32_t*>(dotSlot0.GetPhyAddr());
    auto* dotPtr1 = reinterpret_cast<__ubuf__ int32_t*>(dotSlot1.GetPhyAddr());
    auto* scU8Ptr = reinterpret_cast<__ubuf__ uint8_t*>(scalesUb.GetPhyAddr());
    auto* scS8Ptr = reinterpret_cast<__ubuf__ int8_t*>(scalesUb.GetPhyAddr());
    auto* supPtr = reinterpret_cast<__ubuf__ half*>(superUb.GetPhyAddr());
    auto* sxI32Ptr = reinterpret_cast<__ubuf__ int32_t*>(sxAll.GetPhyAddr());
    const uint32_t subStride = batch * kTileN;
    const bool firstK = (k64 == 0U);
    constexpr uint16_t kLanes16 = 64U;
    constexpr uint16_t kTileN16 = static_cast<uint16_t>(kTileN);
    constexpr uint16_t kSub16 = static_cast<uint16_t>(kSubPerCube);
    const uint16_t batch16 = static_cast<uint16_t>(batch);

    for (uint32_t t = 0U; t < 2U; ++t) {
        auto* dotPtr = (t == 0U) ? dotPtr0 : dotPtr1;
        const uint32_t nBase = chBase + t * kTileN;
        if (batch == 1U) {
            __VEC_SCOPE__
            {
                auto all32 = MicroAPI::CreateMask<int32_t>();
                auto allF = MicroAPI::CreateMask<float>();
                auto allB8 = MicroAPI::CreateMask<uint8_t>();
                MicroAPI::RegTensor<uint8_t> mask0fB8;
                MicroAPI::RegTensor<int8_t> shift4B8;
                MicroAPI::RegTensor<int32_t> accDot0, accDot1, accDot2, accDot3;
                MicroAPI::RegTensor<int32_t> accMin0, accMin1, accMin2, accMin3;
                MicroAPI::Duplicate(accDot0, int32_t(0), all32);
                MicroAPI::Duplicate(accDot1, int32_t(0), all32);
                MicroAPI::Duplicate(accDot2, int32_t(0), all32);
                MicroAPI::Duplicate(accDot3, int32_t(0), all32);
                if constexpr (Mode == 0) {
                    MicroAPI::Duplicate(mask0fB8, uint8_t(0x0F), allB8);
                    MicroAPI::Duplicate(shift4B8, int8_t(4), allB8);
                    MicroAPI::Duplicate(accMin0, int32_t(0), all32);
                    MicroAPI::Duplicate(accMin1, int32_t(0), all32);
                    MicroAPI::Duplicate(accMin2, int32_t(0), all32);
                    MicroAPI::Duplicate(accMin3, int32_t(0), all32);
                }

                for (uint16_t sub = 0U; sub < kSub16; ++sub) {
                    const uint32_t subU = static_cast<uint32_t>(sub);
                    const uint32_t dotBase = subU * kTileN;
                    const uint32_t scBase = subU * N + nBase;
                    MicroAPI::RegTensor<int32_t> dt0, dt1, dt2, dt3;
                    MicroAPI::DataCopy(dt0, dotPtr + dotBase);
                    MicroAPI::DataCopy(dt1, dotPtr + dotBase + 64U);
                    MicroAPI::DataCopy(dt2, dotPtr + dotBase + 128U);
                    MicroAPI::DataCopy(dt3, dotPtr + dotBase + 192U);

                    if constexpr (Mode == 0) {
                        MicroAPI::RegTensor<uint8_t> rawB8, scB8, mnB8;
                        MicroAPI::RegTensor<uint16_t> sc16L, sc16H, mn16L, mn16H;
                        MicroAPI::RegTensor<uint32_t> sc32_0, sc32_1, sc32_2, sc32_3;
                        MicroAPI::RegTensor<uint32_t> mn32_0, mn32_1, mn32_2, mn32_3;
                        MicroAPI::RegTensor<int32_t> vSx;

                        MicroAPI::DataCopy(rawB8, scU8Ptr + scBase);
                        MicroAPI::And(scB8, rawB8, mask0fB8, allB8);
                        MicroAPI::ShiftRight(mnB8, rawB8, shift4B8, allB8);

                        MicroAPI::UnPack<uint16_t, uint8_t, MicroAPI::HighLowPart::LOWEST>(sc16L, scB8);
                        MicroAPI::UnPack<uint16_t, uint8_t, MicroAPI::HighLowPart::HIGHEST>(sc16H, scB8);
                        MicroAPI::UnPack<uint32_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(sc32_0, sc16L);
                        MicroAPI::UnPack<uint32_t, uint16_t, MicroAPI::HighLowPart::HIGHEST>(sc32_1, sc16L);
                        MicroAPI::UnPack<uint32_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(sc32_2, sc16H);
                        MicroAPI::UnPack<uint32_t, uint16_t, MicroAPI::HighLowPart::HIGHEST>(sc32_3, sc16H);
                        MicroAPI::MulAddDst(accDot0, dt0, reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(sc32_0),
                                            all32);
                        MicroAPI::MulAddDst(accDot1, dt1, reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(sc32_1),
                                            all32);
                        MicroAPI::MulAddDst(accDot2, dt2, reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(sc32_2),
                                            all32);
                        MicroAPI::MulAddDst(accDot3, dt3, reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(sc32_3),
                                            all32);

                        MicroAPI::DataCopy<int32_t, MicroAPI::LoadDist::DIST_BRC_B32>(
                            vSx, sxI32Ptr + k64 * kSubPerCube + subU);
                        MicroAPI::UnPack<uint16_t, uint8_t, MicroAPI::HighLowPart::LOWEST>(mn16L, mnB8);
                        MicroAPI::UnPack<uint16_t, uint8_t, MicroAPI::HighLowPart::HIGHEST>(mn16H, mnB8);
                        MicroAPI::UnPack<uint32_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(mn32_0, mn16L);
                        MicroAPI::UnPack<uint32_t, uint16_t, MicroAPI::HighLowPart::HIGHEST>(mn32_1, mn16L);
                        MicroAPI::UnPack<uint32_t, uint16_t, MicroAPI::HighLowPart::LOWEST>(mn32_2, mn16H);
                        MicroAPI::UnPack<uint32_t, uint16_t, MicroAPI::HighLowPart::HIGHEST>(mn32_3, mn16H);
                        MicroAPI::MulAddDst(accMin0, reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(mn32_0), vSx,
                                            all32);
                        MicroAPI::MulAddDst(accMin1, reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(mn32_1), vSx,
                                            all32);
                        MicroAPI::MulAddDst(accMin2, reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(mn32_2), vSx,
                                            all32);
                        MicroAPI::MulAddDst(accMin3, reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(mn32_3), vSx,
                                            all32);
                    } else {
                        MicroAPI::RegTensor<int8_t> rawS8;
                        MicroAPI::RegTensor<int16_t> sc16L, sc16H;
                        MicroAPI::RegTensor<int32_t> s0, s1, s2, s3;
                        MicroAPI::DataCopy(rawS8, scS8Ptr + scBase);
                        MicroAPI::UnPack<int16_t, int8_t, MicroAPI::HighLowPart::LOWEST>(sc16L, rawS8);
                        MicroAPI::UnPack<int16_t, int8_t, MicroAPI::HighLowPart::HIGHEST>(sc16H, rawS8);
                        MicroAPI::UnPack<int32_t, int16_t, MicroAPI::HighLowPart::LOWEST>(s0, sc16L);
                        MicroAPI::UnPack<int32_t, int16_t, MicroAPI::HighLowPart::HIGHEST>(s1, sc16L);
                        MicroAPI::UnPack<int32_t, int16_t, MicroAPI::HighLowPart::LOWEST>(s2, sc16H);
                        MicroAPI::UnPack<int32_t, int16_t, MicroAPI::HighLowPart::HIGHEST>(s3, sc16H);
                        MicroAPI::MulAddDst(accDot0, dt0, s0, all32);
                        MicroAPI::MulAddDst(accDot1, dt1, s1, all32);
                        MicroAPI::MulAddDst(accDot2, dt2, s2, all32);
                        MicroAPI::MulAddDst(accDot3, dt3, s3, all32);
                    }
                }

#define Q3K_FINALIZE_64(ADOT, AMIN, COLOFF)                                                         \
    {                                                                                               \
        const uint32_t pos = nBase + (COLOFF);                                                      \
        MicroAPI::RegTensor<half> dH, dminH;                                                        \
        MicroAPI::RegTensor<float> dF, dminF, aDotF, aMinF;                                         \
        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(dH, supPtr + pos);            \
        MicroAPI::Cast<float, half, kHalfToFloat>(dF, dH, allF);                                    \
        MicroAPI::Cast<float, int32_t, kDotToFloat>(aDotF, (ADOT), allF);                           \
        MicroAPI::Mul(aDotF, aDotF, dF, allF);                                                      \
        if constexpr (Mode == 0) {                                                                  \
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(dminH, supPtr + N + pos); \
            MicroAPI::Cast<float, half, kHalfToFloat>(dminF, dminH, allF);                          \
            MicroAPI::Cast<float, int32_t, kDotToFloat>(aMinF, (AMIN), allF);                       \
            MicroAPI::Mul(aMinF, aMinF, dminF, allF);                                               \
            MicroAPI::Sub(aDotF, aDotF, aMinF, allF);                                               \
        }                                                                                           \
        if (firstK) {                                                                               \
            MicroAPI::DataCopy(accPtr + pos, aDotF, allF);                                          \
        } else {                                                                                    \
            MicroAPI::RegTensor<float> sum;                                                         \
            MicroAPI::DataCopy(sum, accPtr + pos);                                                  \
            MicroAPI::Add(sum, sum, aDotF, allF);                                                   \
            MicroAPI::DataCopy(accPtr + pos, sum, allF);                                            \
        }                                                                                           \
    }
                Q3K_FINALIZE_64(accDot0, accMin0, 0U);
                Q3K_FINALIZE_64(accDot1, accMin1, 64U);
                Q3K_FINALIZE_64(accDot2, accMin2, 128U);
                Q3K_FINALIZE_64(accDot3, accMin3, 192U);
#undef Q3K_FINALIZE_64
            }
        } else if (batch == 2U) {
            __VEC_SCOPE__
            {
                auto all32 = MicroAPI::CreateMask<int32_t>();
                auto allF = MicroAPI::CreateMask<float>();
                MicroAPI::RegTensor<uint32_t> mask0F;
                MicroAPI::RegTensor<int32_t> vShift4;
                if constexpr (Mode == 0) {
                    MicroAPI::Duplicate(mask0F, uint32_t(0x0000000F), all32);
                    MicroAPI::Duplicate(vShift4, int32_t(4), all32);
                }
                for (uint16_t col = 0U; col < kTileN16; col += kLanes16) {
                    const uint32_t cU = static_cast<uint32_t>(col);
                    const uint32_t pos0 = nBase + cU;
                    const uint32_t pos1 = N + pos0;
                    MicroAPI::RegTensor<int32_t> accDotI0, accDotI1, accMinI0, accMinI1;
                    MicroAPI::Duplicate(accDotI0, int32_t(0), all32);
                    MicroAPI::Duplicate(accDotI1, int32_t(0), all32);
                    if constexpr (Mode == 0) {
                        MicroAPI::Duplicate(accMinI0, int32_t(0), all32);
                        MicroAPI::Duplicate(accMinI1, int32_t(0), all32);
                    }
                    for (uint16_t sub = 0U; sub < kSub16; ++sub) {
                        MicroAPI::RegTensor<int32_t> dot0, dot1;
                        const uint32_t subOff = static_cast<uint32_t>(sub) * (2U * kTileN) + cU;
                        const uint32_t scOff = static_cast<uint32_t>(sub) * N + pos0;
                        MicroAPI::DataCopy(dot0, dotPtr + subOff);
                        MicroAPI::DataCopy(dot1, dotPtr + subOff + kTileN);
                        if constexpr (Mode == 0) {
                            MicroAPI::RegTensor<uint8_t> rawB8;
                            MicroAPI::RegTensor<uint32_t> scU, mnU;
                            MicroAPI::RegTensor<int32_t> vSx0, vSx1;
                            MicroAPI::DataCopy<uint8_t, MicroAPI::LoadDist::DIST_UNPACK4_B8>(rawB8, scU8Ptr + scOff);
                            auto& rawU32 = reinterpret_cast<MicroAPI::RegTensor<uint32_t>&>(rawB8);
                            MicroAPI::And(scU, rawU32, mask0F, all32);
                            MicroAPI::ShiftRight(mnU, rawU32, vShift4, all32);
                            auto& scI = reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(scU);
                            auto& mnI = reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(mnU);
                            const uint32_t gOff = k64 * kSubPerCube + static_cast<uint32_t>(sub);
                            MicroAPI::DataCopy<int32_t, MicroAPI::LoadDist::DIST_BRC_B32>(vSx0, sxI32Ptr + gOff);
                            MicroAPI::DataCopy<int32_t, MicroAPI::LoadDist::DIST_BRC_B32>(vSx1,
                                                                                          sxI32Ptr + kSubGroups + gOff);
                            MicroAPI::MulAddDst(accDotI0, dot0, scI, all32);
                            MicroAPI::MulAddDst(accDotI1, dot1, scI, all32);
                            MicroAPI::MulAddDst(accMinI0, mnI, vSx0, all32);
                            MicroAPI::MulAddDst(accMinI1, mnI, vSx1, all32);
                        } else {
                            MicroAPI::RegTensor<int8_t> rawS8;
                            MicroAPI::DataCopy<int8_t, MicroAPI::LoadDist::DIST_UNPACK4_B8>(rawS8, scS8Ptr + scOff);
                            auto& scI = reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(rawS8);
                            MicroAPI::MulAddDst(accDotI0, dot0, scI, all32);
                            MicroAPI::MulAddDst(accDotI1, dot1, scI, all32);
                        }
                    }
                    MicroAPI::RegTensor<half> dH, dminH;
                    MicroAPI::RegTensor<float> dF, dminF, accDot0, accDot1, accMin0, accMin1;
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(dH, supPtr + pos0);
                    MicroAPI::Cast<float, half, kHalfToFloat>(dF, dH, allF);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(accDot0, accDotI0, allF);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(accDot1, accDotI1, allF);
                    MicroAPI::Mul(accDot0, accDot0, dF, allF);
                    MicroAPI::Mul(accDot1, accDot1, dF, allF);
                    if constexpr (Mode == 0) {
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(dminH, supPtr + N + pos0);
                        MicroAPI::Cast<float, half, kHalfToFloat>(dminF, dminH, allF);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(accMin0, accMinI0, allF);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(accMin1, accMinI1, allF);
                        MicroAPI::Mul(accMin0, accMin0, dminF, allF);
                        MicroAPI::Mul(accMin1, accMin1, dminF, allF);
                        MicroAPI::Sub(accDot0, accDot0, accMin0, allF);
                        MicroAPI::Sub(accDot1, accDot1, accMin1, allF);
                    }
                    if (firstK) {
                        MicroAPI::DataCopy(accPtr + pos0, accDot0, allF);
                        MicroAPI::DataCopy(accPtr + pos1, accDot1, allF);
                    } else {
                        MicroAPI::RegTensor<float> sum0, sum1;
                        MicroAPI::DataCopy(sum0, accPtr + pos0);
                        MicroAPI::DataCopy(sum1, accPtr + pos1);
                        MicroAPI::Add(sum0, sum0, accDot0, allF);
                        MicroAPI::Add(sum1, sum1, accDot1, allF);
                        MicroAPI::DataCopy(accPtr + pos0, sum0, allF);
                        MicroAPI::DataCopy(accPtr + pos1, sum1, allF);
                    }
                }
            }
        } else {
            __VEC_SCOPE__
            {
                auto all32 = MicroAPI::CreateMask<int32_t>();
                auto allF = MicroAPI::CreateMask<float>();
                MicroAPI::RegTensor<uint32_t> mask0F;
                MicroAPI::RegTensor<int32_t> vShift4;
                if constexpr (Mode == 0) {
                    MicroAPI::Duplicate(mask0F, uint32_t(0x0000000F), all32);
                    MicroAPI::Duplicate(vShift4, int32_t(4), all32);
                }
                for (uint16_t col = 0U; col < kTileN16; col += kLanes16) {
                    const uint32_t cU = static_cast<uint32_t>(col);
                    MicroAPI::RegTensor<half> dH, dminH;
                    MicroAPI::RegTensor<float> dF, dminF;
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(dH, supPtr + nBase + cU);
                    MicroAPI::Cast<float, half, kHalfToFloat>(dF, dH, allF);
                    if constexpr (Mode == 0) {
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(dminH, supPtr + N + nBase + cU);
                        MicroAPI::Cast<float, half, kHalfToFloat>(dminF, dminH, allF);
                    }
                    for (uint16_t row = 0U; row < batch16; ++row) {
                        const uint32_t pos = static_cast<uint32_t>(row) * N + nBase + cU;
                        MicroAPI::RegTensor<int32_t> accDotI, accMinI;
                        MicroAPI::Duplicate(accDotI, int32_t(0), all32);
                        if constexpr (Mode == 0) {
                            MicroAPI::Duplicate(accMinI, int32_t(0), all32);
                        }
                        for (uint16_t sub = 0U; sub < kSub16; ++sub) {
                            MicroAPI::RegTensor<int32_t> dot;
                            const uint32_t dotOff = static_cast<uint32_t>(sub) * subStride +
                                                    static_cast<uint32_t>(row) * kTileN + cU;
                            const uint32_t scOff = static_cast<uint32_t>(sub) * N + nBase + cU;
                            MicroAPI::DataCopy(dot, dotPtr + dotOff);
                            if constexpr (Mode == 0) {
                                MicroAPI::RegTensor<uint8_t> rawB8;
                                MicroAPI::RegTensor<uint32_t> scU, mnU;
                                MicroAPI::RegTensor<int32_t> vSx;
                                MicroAPI::DataCopy<uint8_t, MicroAPI::LoadDist::DIST_UNPACK4_B8>(rawB8,
                                                                                                 scU8Ptr + scOff);
                                auto& rawU32 = reinterpret_cast<MicroAPI::RegTensor<uint32_t>&>(rawB8);
                                MicroAPI::And(scU, rawU32, mask0F, all32);
                                MicroAPI::ShiftRight(mnU, rawU32, vShift4, all32);
                                auto& scI = reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(scU);
                                auto& mnI = reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(mnU);
                                MicroAPI::DataCopy<int32_t, MicroAPI::LoadDist::DIST_BRC_B32>(
                                    vSx, sxI32Ptr + static_cast<uint32_t>(row) * kSubGroups + k64 * kSubPerCube +
                                             static_cast<uint32_t>(sub));
                                MicroAPI::MulAddDst(accDotI, dot, scI, all32);
                                MicroAPI::MulAddDst(accMinI, mnI, vSx, all32);
                            } else {
                                MicroAPI::RegTensor<int8_t> rawS8;
                                MicroAPI::DataCopy<int8_t, MicroAPI::LoadDist::DIST_UNPACK4_B8>(rawS8, scS8Ptr + scOff);
                                auto& scI = reinterpret_cast<MicroAPI::RegTensor<int32_t>&>(rawS8);
                                MicroAPI::MulAddDst(accDotI, dot, scI, all32);
                            }
                        }
                        MicroAPI::RegTensor<float> accDot, accMin;
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(accDot, accDotI, allF);
                        MicroAPI::Mul(accDot, accDot, dF, allF);
                        if constexpr (Mode == 0) {
                            MicroAPI::Cast<float, int32_t, kDotToFloat>(accMin, accMinI, allF);
                            MicroAPI::Mul(accMin, accMin, dminF, allF);
                            MicroAPI::Sub(accDot, accDot, accMin, allF);
                        }
                        if (firstK) {
                            MicroAPI::DataCopy(accPtr + pos, accDot, allF);
                        } else {
                            MicroAPI::RegTensor<float> sum;
                            MicroAPI::DataCopy(sum, accPtr + pos);
                            MicroAPI::Add(sum, sum, accDot, allF);
                            MicroAPI::DataCopy(accPtr + pos, sum, allF);
                        }
                    }
                }
            }
        }
    }
}

// Pack 2 x G=32 subgroups inside one K=64 block into 2*batch (<= 8) M-rows in L0A for W8_G32 (L38).
__aicore__ inline void PackSubgroupsG32(LocalTensor<int8_t> a2, LocalTensor<int8_t> a1Cube, LocalTensor<int8_t> srcA1,
                                        LocalTensor<int8_t> ubSrc, LocalTensor<int8_t> ubPacked,
                                        LocalTensor<float> sxUb, uint32_t k64, uint32_t batch)
{
    AscendC::DataCopy(ubSrc, srcA1[k64 * kA1CubeBytes], kA1CubeBytes);
    AscendC::Duplicate(ubPacked.ReinterpretCast<int32_t>(), int32_t{0}, kA1CubeBytes / 4U);
    auto* sxOut = reinterpret_cast<__ubuf__ float*>(sxUb.GetPhyAddr());
    SyncPipe<PIPE_MTE1, PIPE_S>();
    SyncPipe<PIPE_V, PIPE_S>();
    auto* src = reinterpret_cast<__ubuf__ int8_t*>(ubSrc.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ int8_t*>(ubPacked.GetPhyAddr());
    for (uint32_t r = 0U; r < batch; ++r) {
        for (uint32_t sub = 0U; sub < 2U; ++sub) {
            const uint32_t sBase = sub * 512U + r * 32U;
            const uint32_t dBase = sub * 512U + (sub * batch + r) * 32U;
            int32_t acc = 0;
            for (uint32_t k = 0U; k < 32U; ++k) {
                const int8_t v = src[sBase + k];
                dst[dBase + k] = v;
                acc += static_cast<int32_t>(v);
            }
            sxOut[(r * 2U + sub) * 8U] = static_cast<float>(acc);
        }
    }
    SyncPipe<PIPE_S, PIPE_MTE3>();
    AscendC::DataCopy(a1Cube, ubPacked, kA1CubeBytes);
    SyncPipe<PIPE_MTE3, PIPE_MTE1>();
    LoadData2DParams load{};
    load.repeatTimes = 2;
    load.srcStride = 1;
    AscendC::LoadData(a2, a1Cube, load);
    SyncPipe<PIPE_MTE1, PIPE_M>();
}

template <uint32_t N>
__aicore__ inline void QueueK64W8G32(LocalTensor<uint8_t> bank, const GlobalTensor<uint8_t>& w8,
                                     const GlobalTensor<uint8_t>& scales, const GlobalTensor<half>& super,
                                     uint32_t slot, uint64_t expert, uint32_t k64, uint32_t kBlocks,
                                     uint32_t superShift)
{
    constexpr uint32_t wBytes = N * kCubeK;
    constexpr uint32_t scBytes = 4U * N;
    constexpr uint32_t supElems = 2U * N;
    static_assert(wBytes + scBytes + supElems * sizeof(half) <= kSlotBytes);

    auto dst = bank[slot * kSlotBytes];
    const uint64_t blkIdx = expert * kBlocks + k64;
    CopyGmToL1Safe(dst, w8, blkIdx * wBytes, wBytes);
    CopyGmToL1Safe(dst[wBytes], scales, blkIdx * scBytes, scBytes);
    const uint64_t supBlocks = kBlocks >> superShift;
    const uint64_t supIdx = expert * supBlocks + (k64 >> superShift);
    CopyGmToL1Safe(dst[wBytes + scBytes].ReinterpretCast<half>(), super, supIdx * supElems, supElems);
    SetRingEv<PIPE_MTE2, PIPE_MTE1>(slot);
}

template <uint32_t N>
__aicore__ inline void AccumulateTile2SubW8(LocalTensor<float> sums, LocalTensor<int32_t> dotTile,
                                            LocalTensor<uint8_t> scalesUb, LocalTensor<half> superUb,
                                            LocalTensor<uint8_t> scratchUb, LocalTensor<float> sxUb, uint32_t batch,
                                            uint32_t tile, bool firstK)
{
    const uint32_t nBase = tile * kTileN;
    auto scF32Buf = scratchUb.ReinterpretCast<float>();
    auto mnF32Buf = scF32Buf[1024U];
    auto dF32 = scF32Buf[2048U];
    auto dminF32 = scF32Buf[2304U];
    auto tmpHalf = scratchUb[10240U].ReinterpretCast<half>();

    AscendC::Cast(dF32, superUb[nBase], AscendC::RoundMode::CAST_NONE, kTileN);
    AscendC::Cast(dminF32, superUb[N + nBase], AscendC::RoundMode::CAST_NONE, kTileN);
    AscendC::PipeBarrier<PIPE_V>();

    for (uint32_t sub = 0U; sub < 2U; ++sub) {
        AscendC::Cast(tmpHalf, scalesUb[(sub * 2U + 0U) * N + nBase], AscendC::RoundMode::CAST_NONE, kTileN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(scF32Buf[sub * kTileN], tmpHalf, AscendC::RoundMode::CAST_NONE, kTileN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(tmpHalf, scalesUb[(sub * 2U + 1U) * N + nBase], AscendC::RoundMode::CAST_NONE, kTileN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(mnF32Buf[sub * kTileN], tmpHalf, AscendC::RoundMode::CAST_NONE, kTileN);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mul(scF32Buf[sub * kTileN], scF32Buf[sub * kTileN], dF32, kTileN);
        AscendC::Mul(mnF32Buf[sub * kTileN], mnF32Buf[sub * kTileN], dminF32, kTileN);
        AscendC::PipeBarrier<PIPE_V>();
    }

    auto* accPtr = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
    auto* dotPtr = reinterpret_cast<__ubuf__ int32_t*>(dotTile.GetPhyAddr());
    auto* scF32 = reinterpret_cast<__ubuf__ float*>(scF32Buf.GetPhyAddr());
    auto* mnF32 = reinterpret_cast<__ubuf__ float*>(mnF32Buf.GetPhyAddr());
    auto* sxPtr = reinterpret_cast<__ubuf__ float*>(sxUb.GetPhyAddr());
    const uint32_t subStride = batch * kTileN;
    constexpr uint16_t kLanes16 = 64U;
    constexpr uint16_t kTileN16 = static_cast<uint16_t>(kTileN);
    const uint16_t batch16 = static_cast<uint16_t>(batch);

    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        for (uint16_t row = 0U; row < batch16; ++row) {
            for (uint16_t col = 0U; col < kTileN16; col += kLanes16) {
                const uint32_t pos = static_cast<uint32_t>(row) * N + nBase + static_cast<uint32_t>(col);
                MicroAPI::RegTensor<float> sum;
                if (firstK) {
                    MicroAPI::Duplicate(sum, 0.0f, all);
                } else {
                    MicroAPI::DataCopy(sum, accPtr + pos);
                }
                for (uint16_t sub = 0U; sub < 2U; ++sub) {
                    MicroAPI::RegTensor<int32_t> dot;
                    MicroAPI::RegTensor<float> val, sc, mn, vSx, mTerm;
                    const uint32_t dotOff = static_cast<uint32_t>(sub) * subStride +
                                            static_cast<uint32_t>(row) * kTileN + static_cast<uint32_t>(col);
                    const uint32_t scOff = static_cast<uint32_t>(sub) * kTileN + static_cast<uint32_t>(col);
                    MicroAPI::DataCopy(dot, dotPtr + dotOff);
                    MicroAPI::DataCopy(sc, scF32 + scOff);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(val, dot, all);
                    MicroAPI::Mul(val, val, sc, all);
                    MicroAPI::Add(sum, sum, val, all);
                    MicroAPI::DataCopy(mn, mnF32 + scOff);
                    MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(
                        vSx, sxPtr + (static_cast<uint32_t>(row) * 2U + static_cast<uint32_t>(sub)) * 8U);
                    MicroAPI::Mul(mTerm, mn, vSx, all);
                    MicroAPI::Sub(sum, sum, mTerm, all);
                }
                MicroAPI::DataCopy(accPtr + pos, sum, all);
            }
        }
    }
}

} // namespace q3k_g16
