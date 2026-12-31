// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"

namespace gate_w3 {
using AscendC::DataCopyParams;
using AscendC::GlobalTensor;
using AscendC::LoadData2DParams;
using AscendC::LocalTensor;
using AscendC::RoundMode;
namespace MicroAPI = AscendC::MicroAPI;

constexpr uint16_t kInput = 2048;
constexpr uint16_t kHidden = 512;
constexpr uint16_t kGateUp = 2 * kHidden; // 1024
constexpr uint16_t kTileN = 256;
constexpr uint16_t kHalfN = 512;                   // 2 tiles per unpack burst
constexpr uint16_t kGroupK = 64;                   // G=64 == kFractalK
constexpr uint16_t kGroups = kInput / kGroupK;     // 32
constexpr uint16_t kSlabGroups = 4;                // K=256 per MTE2 slab
constexpr uint16_t kSlabs = kGroups / kSlabGroups; // 8
#ifdef QWEN4_MEGA_GATE_SLOTS
constexpr uint16_t kSlabSlots = QWEN4_MEGA_GATE_SLOTS;
static_assert(kSlabSlots == 4 || kSlabSlots == 5);
#else
constexpr uint16_t kSlabSlots = 4;
#endif
constexpr uint16_t kS4RingSlots = 4;                // 4-slot 16 KiB s4L1Ring = 64 KiB
constexpr uint16_t kB2Slots = 4;                    // 4-slot 8 KiB L0B = 32 KiB
constexpr uint16_t kL0CSlots = 4;                   // 4-slot 16 KiB L0C = 64 KiB
constexpr uint32_t kW3DownSlabBytes = 192U * 1024U; // 128 KiB lo2 + 64 KiB hi1 = 192 KiB
constexpr uint16_t kCubeM = 16;
constexpr uint16_t kBatch = 4;
constexpr uint16_t kMaxRoutedRows = 64;
constexpr uint16_t kFractalK = 64;
constexpr uint16_t kFractalN = 16;
constexpr uint32_t kFractalBytes = kFractalK * kFractalN / 2;           // 512 B
constexpr uint32_t kWeightTile = kGroupK * kTileN / 2;                  // 8,192 B (8 KiB)
constexpr uint32_t kHalfS4Bytes = kGroupK * kHalfN / 2;                 // 16,384 B (16 KiB)
constexpr uint32_t kLo2GroupBytes = (kGateUp / kFractalN) * 256U;       // 16,384 B (16 KiB)
constexpr uint32_t kHi1GroupBytes = (kGateUp / (2 * kFractalN)) * 256U; // 8,192 B (8 KiB)
constexpr uint32_t kLo2HalfBytes = kLo2GroupBytes / 2U;                 // 8,192 B (8 KiB)
constexpr uint32_t kHi1HalfBytes = kHi1GroupBytes / 2U;                 // 4,096 B (4 KiB)
constexpr uint32_t kHalfPackedBytes = kLo2HalfBytes + kHi1HalfBytes;    // 12,288 B (12 KiB)
constexpr uint32_t kLo2SlabBytes = kSlabGroups * kLo2GroupBytes;        // 65,536 B (64 KiB)
constexpr uint32_t kHi1SlabBytes = kSlabGroups * kHi1GroupBytes;        // 32,768 B (32 KiB)
constexpr uint32_t kSlabBytes = kLo2SlabBytes + kHi1SlabBytes;          // 98,304 B (96 KiB)
constexpr uint32_t kLo2PerExpert = kSlabs * kLo2SlabBytes;              // 524,288 B (512 KiB)
constexpr uint32_t kHi1PerExpert = kSlabs * kHi1SlabBytes;              // 262,144 B (256 KiB)
constexpr uint32_t kScaleChunkGroups = 4;                               // 4 * 1024 * 2B = 8 KiB
constexpr uint32_t kDotTile = kCubeM * kTileN;                          // 4,096 int32 (16 KiB)
constexpr uint32_t kHalfDotElems = kBatch * kHalfN;                     // 2,048 int32 (8 KiB)

static_assert(kLo2SlabBytes == 64 * 1024 && kHi1SlabBytes == 32 * 1024);
static_assert(kSlabBytes == 96 * 1024 && 2 * kWeightTile <= 32 * 1024);

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncPipe()
{
    set_flag(Src, Dst, EVENT_ID7);
    wait_flag(Src, Dst, EVENT_ID7);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetSlabEv(uint32_t slot)
{
    if (slot == 0U)
        set_flag(Src, Dst, EVENT_ID0);
    else if (slot == 1U)
        set_flag(Src, Dst, EVENT_ID1);
    else if (slot == 2U)
        set_flag(Src, Dst, EVENT_ID2);
    else if (slot == 3U)
        set_flag(Src, Dst, EVENT_ID4);
    else
        set_flag(Src, Dst, EVENT_ID5);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitSlabEv(uint32_t slot)
{
    if (slot == 0U)
        wait_flag(Src, Dst, EVENT_ID0);
    else if (slot == 1U)
        wait_flag(Src, Dst, EVENT_ID1);
    else if (slot == 2U)
        wait_flag(Src, Dst, EVENT_ID2);
    else if (slot == 3U)
        wait_flag(Src, Dst, EVENT_ID4);
    else
        wait_flag(Src, Dst, EVENT_ID5);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv47(uint32_t slot)
{
    if (slot == 0U)
        set_flag(Src, Dst, EVENT_ID4);
    else if (slot == 1U)
        set_flag(Src, Dst, EVENT_ID5);
    else if (slot == 2U)
        set_flag(Src, Dst, EVENT_ID6);
    else
        set_flag(Src, Dst, EVENT_ID7);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv47(uint32_t slot)
{
    if (slot == 0U)
        wait_flag(Src, Dst, EVENT_ID4);
    else if (slot == 1U)
        wait_flag(Src, Dst, EVENT_ID5);
    else if (slot == 2U)
        wait_flag(Src, Dst, EVENT_ID6);
    else
        wait_flag(Src, Dst, EVENT_ID7);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv01(uint32_t slot)
{
    if (slot == 0U)
        set_flag(Src, Dst, EVENT_ID0);
    else
        set_flag(Src, Dst, EVENT_ID1);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv01(uint32_t slot)
{
    if (slot == 0U)
        wait_flag(Src, Dst, EVENT_ID0);
    else
        wait_flag(Src, Dst, EVENT_ID1);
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

constexpr uint32_t kW4GroupBytes = kGroupK * kGateUp / 2;      // 32,768 B (32 KiB)
constexpr uint32_t kW4SlabBytes = kSlabGroups * kW4GroupBytes; // 131,072 B (128 KiB)
constexpr uint32_t kW4PerExpert = kSlabs * kW4SlabBytes;       // 1,048,576 B (1 MiB)
constexpr uint32_t kW4SlabSlots = 2;                           // 2 * 128 KiB = 256 KiB <= 288 KiB
static_assert(kW4SlabSlots * kW4SlabBytes <= kSlabSlots * kSlabBytes);

__aicore__ inline void PrefetchW4Slab(LocalTensor<int8_t> dst, const GlobalTensor<int8_t>& w4, uint32_t expert,
                                      uint32_t slab)
{
    const uint64_t off = uint64_t(expert) * kW4PerExpert + uint64_t(slab) * kW4SlabBytes;
    const DataCopyParams kCopy{4, 1024, 0, 0}; // 128 KiB
    AscendC::DataCopy(dst, w4[off], kCopy);
}

__aicore__ inline void PrefetchW4FirstTwo(LocalTensor<int8_t> bank, const GlobalTensor<int8_t>& w4, uint32_t expert)
{
    PrefetchW4Slab(bank[0], w4, expert, 0U);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    PrefetchW4Slab(bank[kW4SlabBytes], w4, expert, 1U);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
}
__aicore__ inline void PrefetchSlab(LocalTensor<int8_t> dst, const GlobalTensor<int8_t>& wLo,
                                    const GlobalTensor<int8_t>& wHi, uint32_t expert, uint32_t slab)
{
    const uint64_t loOff = uint64_t(expert) * kLo2PerExpert + uint64_t(slab) * kLo2SlabBytes;
    const uint64_t hiOff = uint64_t(expert) * kHi1PerExpert + uint64_t(slab) * kHi1SlabBytes;
    const DataCopyParams kLoCopy{2, 1024, 0, 0}; // 64 KiB
    const DataCopyParams kHiCopy{1, 1024, 0, 0}; // 32 KiB
    AscendC::DataCopy(dst[0], wLo[loOff], kLoCopy);
    AscendC::DataCopy(dst[kLo2SlabBytes], wHi[hiOff], kHiCopy);
}

__aicore__ inline void PrefetchFirstFour(LocalTensor<int8_t> bank, const GlobalTensor<int8_t>& wLo,
                                         const GlobalTensor<int8_t>& wHi, uint32_t expert)
{
    PrefetchSlab(bank[0 * kSlabBytes], wLo, wHi, expert, 0U);
    SetSlabEv<PIPE_MTE2, PIPE_MTE1>(0U);
    PrefetchSlab(bank[1 * kSlabBytes], wLo, wHi, expert, 1U);
    SetSlabEv<PIPE_MTE2, PIPE_MTE1>(1U);
    PrefetchSlab(bank[2 * kSlabBytes], wLo, wHi, expert, 2U);
    SetSlabEv<PIPE_MTE2, PIPE_MTE1>(2U);
    PrefetchSlab(bank[3 * kSlabBytes], wLo, wHi, expert, 3U);
    SetSlabEv<PIPE_MTE2, PIPE_MTE1>(3U);
    // Event 3 is reserved for activations and 6/7 for Down. All callers,
    // including the next-expert path, must prime the same number of slots.
    if constexpr (kSlabSlots == 5) {
        PrefetchSlab(bank[4 * kSlabBytes], wLo, wHi, expert, 4U);
        SetSlabEv<PIPE_MTE2, PIPE_MTE1>(4U);
    }
}

__aicore__ inline void PrefetchFirstThree(LocalTensor<int8_t> bank, const GlobalTensor<int8_t>& wLo,
                                          const GlobalTensor<int8_t>& wHi, uint32_t expert)
{
    PrefetchFirstFour(bank, wLo, wHi, expert);
}

__aicore__ inline void CopyL0CToUbI32(LocalTensor<int32_t> dst, LocalTensor<int32_t> src, uint32_t batch)
{
    constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2);
    const uint64_t geom = (static_cast<uint64_t>(kTileN) << 32) | (static_cast<uint64_t>(batch) << 16) |
                          (static_cast<uint64_t>(kTileN) << 4);
    constexpr uint64_t conv = (kNoQuantNz2Nd << 32) | static_cast<uint64_t>(kCubeM);
    copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
                         reinterpret_cast<__cc__ int32_t*>(src.GetPhyAddr()), geom, conv);
}

// Full-rate 1-cycle Muls+Add planar W3 unpack (no MulAddDst) with 2x-unrolled
// LoadAlign/StoreAlign post-increment & shared ShiftRights(h, 2) (3 constant regs, 0-ULP exact).
template <bool DownIsW3>
__aicore__ inline void UnpackStreamW3(LocalTensor<uint8_t> dst, LocalTensor<uint8_t> lo, LocalTensor<uint8_t> hi)
{
    static_cast<void>(DownIsW3);
    using Word = uint16_t;
    constexpr uint16_t lanes = 256U / sizeof(Word);
    constexpr uint16_t plane = kHalfN * kGroupK / (8U * sizeof(Word));
    constexpr auto post = MicroAPI::PostLiteral::POST_MODE_UPDATE;
    static_assert(plane == 16U * lanes);
    auto* x = reinterpret_cast<__ubuf__ Word*>(lo.GetPhyAddr());
    auto* y = x + plane;
    auto* z = reinterpret_cast<__ubuf__ Word*>(hi.GetPhyAddr());
    auto* a = reinterpret_cast<__ubuf__ Word*>(dst.GetPhyAddr());
    auto* b = a + plane;
    auto* c = b + plane;
    auto* d = c + plane;
    __VEC_SCOPE__
    {
        auto mask = MicroAPI::CreateMask<Word>();
        MicroAPI::RegTensor<Word> low;
        MicroAPI::RegTensor<Word> bit0;
        MicroAPI::RegTensor<Word> bit1;
        MicroAPI::Duplicate(low, static_cast<Word>(0x3333), mask);
        MicroAPI::Duplicate(bit0, static_cast<Word>(0x1111), mask);
        MicroAPI::Duplicate(bit1, static_cast<Word>(0x2222), mask);
#pragma unroll 1
        for (uint16_t i = 0; i < plane / (2U * lanes); ++i) {
            MicroAPI::RegTensor<Word> h;
            MicroAPI::RegTensor<Word> hn;
            MicroAPI::RegTensor<Word> x0;
            MicroAPI::RegTensor<Word> y0;
            MicroAPI::RegTensor<Word> x1;
            MicroAPI::RegTensor<Word> y1;
            MicroAPI::RegTensor<Word> s0;
            MicroAPI::RegTensor<Word> s1;
            MicroAPI::RegTensor<Word> s2;
            MicroAPI::RegTensor<Word> s3;
            MicroAPI::RegTensor<Word> u;
            MicroAPI::RegTensor<Word> v;

            MicroAPI::LoadAlign<Word, post, MicroAPI::LoadDist::DIST_NORM>(h, z, lanes);
            MicroAPI::LoadAlign<Word, post, MicroAPI::LoadDist::DIST_NORM>(x0, x, lanes);
            MicroAPI::LoadAlign<Word, post, MicroAPI::LoadDist::DIST_NORM>(hn, z, lanes);
            MicroAPI::LoadAlign<Word, post, MicroAPI::LoadDist::DIST_NORM>(y0, y, lanes);
            MicroAPI::And(s0, h, bit0, mask);
            MicroAPI::And(s1, h, bit1, mask);
            MicroAPI::ShiftRights(h, h, static_cast<int16_t>(2), mask);
            MicroAPI::And(s2, h, bit0, mask);
            MicroAPI::And(s3, h, bit1, mask);
            MicroAPI::LoadAlign<Word, post, MicroAPI::LoadDist::DIST_NORM>(x1, x, lanes);
            MicroAPI::Muls(s0, s0, static_cast<Word>(12), mask);
            MicroAPI::Muls(s1, s1, static_cast<Word>(6), mask);
            MicroAPI::And(u, x0, low, mask);
            MicroAPI::And(v, y0, low, mask);
            MicroAPI::LoadAlign<Word, post, MicroAPI::LoadDist::DIST_NORM>(y1, y, lanes);
            MicroAPI::Muls(s2, s2, static_cast<Word>(12), mask);
            MicroAPI::Muls(s3, s3, static_cast<Word>(6), mask);
            MicroAPI::Add(s0, s0, u, mask);
            MicroAPI::Add(s1, s1, v, mask);
            MicroAPI::ShiftRights(x0, x0, static_cast<int16_t>(2), mask);
            MicroAPI::ShiftRights(y0, y0, static_cast<int16_t>(2), mask);
            MicroAPI::StoreAlign<Word, post>(a, s0, lanes, mask);
            MicroAPI::StoreAlign<Word, post>(b, s1, lanes, mask);
            MicroAPI::And(s0, hn, bit0, mask);
            MicroAPI::And(s1, hn, bit1, mask);
            MicroAPI::And(x0, x0, low, mask);
            MicroAPI::And(y0, y0, low, mask);
            MicroAPI::Muls(s0, s0, static_cast<Word>(12), mask);
            MicroAPI::Muls(s1, s1, static_cast<Word>(6), mask);
            MicroAPI::Add(s2, s2, x0, mask);
            MicroAPI::Add(s3, s3, y0, mask);
            MicroAPI::And(u, x1, low, mask);
            MicroAPI::And(v, y1, low, mask);
            MicroAPI::StoreAlign<Word, post>(c, s2, lanes, mask);
            MicroAPI::StoreAlign<Word, post>(d, s3, lanes, mask);
            MicroAPI::ShiftRights(hn, hn, static_cast<int16_t>(2), mask);
            MicroAPI::And(s2, hn, bit0, mask);
            MicroAPI::Add(s0, s0, u, mask);
            MicroAPI::Add(s1, s1, v, mask);
            MicroAPI::And(s3, hn, bit1, mask);
            MicroAPI::Muls(s2, s2, static_cast<Word>(12), mask);
            MicroAPI::ShiftRights(x1, x1, static_cast<int16_t>(2), mask);
            MicroAPI::ShiftRights(y1, y1, static_cast<int16_t>(2), mask);
            MicroAPI::Muls(s3, s3, static_cast<Word>(6), mask);
            MicroAPI::StoreAlign<Word, post>(a, s0, lanes, mask);
            MicroAPI::StoreAlign<Word, post>(b, s1, lanes, mask);
            MicroAPI::And(x1, x1, low, mask);
            MicroAPI::And(y1, y1, low, mask);
            MicroAPI::Add(s2, s2, x1, mask);
            MicroAPI::Add(s3, s3, y1, mask);
            MicroAPI::StoreAlign<Word, post>(c, s2, lanes, mask);
            MicroAPI::StoreAlign<Word, post>(d, s3, lanes, mask);
        }
    }
}

__aicore__ inline void StoreHalfToL1(LocalTensor<int8_t> dstS4L1, LocalTensor<uint8_t> srcS4Ub)
{
    // Scatter 4 planar 4 KiB quarters into 32 contiguous 512B FRACTAL_Z blocks (full 128B MTE3 burst width).
    const DataCopyParams kScatter{32, 4, 0, 12};
    AscendC::DataCopy(dstS4L1[0], srcS4Ub[0].ReinterpretCast<int8_t>(), kScatter);
    AscendC::DataCopy(dstS4L1[128], srcS4Ub[4096].ReinterpretCast<int8_t>(), kScatter);
    AscendC::DataCopy(dstS4L1[256], srcS4Ub[8192].ReinterpretCast<int8_t>(), kScatter);
    AscendC::DataCopy(dstS4L1[384], srcS4Ub[12288].ReinterpretCast<int8_t>(), kScatter);
}

constexpr MicroAPI::CastTrait kDotToFloat = {MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::UNKNOWN,
                                             MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kToHalf = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
                                         MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kHalfToFloat = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                              MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
constexpr MicroAPI::CastTrait kFloatToInt16 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                               MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kInt16ToHalf = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                              MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
constexpr MicroAPI::CastTrait kHalfToInt8Trunc = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
                                                  MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};

__aicore__ inline void AccumulateHalf(LocalTensor<float> sums, LocalTensor<int32_t> partials, LocalTensor<half> factors,
                                      uint32_t batch, uint32_t group, uint32_t halfIdx)
{
    auto* accumulated = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
    auto* dots = reinterpret_cast<__ubuf__ int32_t*>(partials.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ half*>(factors.GetPhyAddr());
    const auto rows = static_cast<uint16_t>(batch);
    const uint16_t colBase = static_cast<uint16_t>(halfIdx * kHalfN);
    constexpr uint16_t lanes = 64;
    constexpr auto post = MicroAPI::PostLiteral::POST_MODE_UPDATE;
    if (rows == 1U) {
        auto* dst = accumulated + colBase;
        auto* src = dots;
        auto* sc = scales + colBase;
        if (group == 0U) {
            __VEC_SCOPE__
            {
                auto all = MicroAPI::CreateMask<float>();
                for (uint16_t c = 0U; c < kHalfN; c += 2U * lanes) {
                    MicroAPI::RegTensor<int32_t> d0, d1;
                    MicroAPI::RegTensor<half> sh0, sh1;
                    MicroAPI::RegTensor<float> v0, v1, sf0, sf1;
                    MicroAPI::LoadAlign<int32_t, post, MicroAPI::LoadDist::DIST_NORM>(d0, src, lanes);
                    MicroAPI::LoadAlign<half, post, MicroAPI::LoadDist::DIST_UNPACK_B16>(sh0, sc, lanes);
                    MicroAPI::LoadAlign<int32_t, post, MicroAPI::LoadDist::DIST_NORM>(d1, src, lanes);
                    MicroAPI::LoadAlign<half, post, MicroAPI::LoadDist::DIST_UNPACK_B16>(sh1, sc, lanes);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(v0, d0, all);
                    MicroAPI::Cast<float, half, kHalfToFloat>(sf0, sh0, all);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(v1, d1, all);
                    MicroAPI::Cast<float, half, kHalfToFloat>(sf1, sh1, all);
                    MicroAPI::Mul(v0, v0, sf0, all);
                    MicroAPI::Mul(v1, v1, sf1, all);
                    MicroAPI::StoreAlign<float, post>(dst, v0, lanes, all);
                    MicroAPI::StoreAlign<float, post>(dst, v1, lanes, all);
                }
            }
        } else {
            auto* accR = dst;
            __VEC_SCOPE__
            {
                auto all = MicroAPI::CreateMask<float>();
                for (uint16_t c = 0U; c < kHalfN; c += 2U * lanes) {
                    MicroAPI::RegTensor<int32_t> d0, d1;
                    MicroAPI::RegTensor<half> sh0, sh1;
                    MicroAPI::RegTensor<float> s0, s1, v0, v1, sf0, sf1;
                    MicroAPI::LoadAlign<int32_t, post, MicroAPI::LoadDist::DIST_NORM>(d0, src, lanes);
                    MicroAPI::LoadAlign<half, post, MicroAPI::LoadDist::DIST_UNPACK_B16>(sh0, sc, lanes);
                    MicroAPI::LoadAlign<float, post, MicroAPI::LoadDist::DIST_NORM>(s0, accR, lanes);
                    MicroAPI::LoadAlign<int32_t, post, MicroAPI::LoadDist::DIST_NORM>(d1, src, lanes);
                    MicroAPI::LoadAlign<half, post, MicroAPI::LoadDist::DIST_UNPACK_B16>(sh1, sc, lanes);
                    MicroAPI::LoadAlign<float, post, MicroAPI::LoadDist::DIST_NORM>(s1, accR, lanes);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(v0, d0, all);
                    MicroAPI::Cast<float, half, kHalfToFloat>(sf0, sh0, all);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(v1, d1, all);
                    MicroAPI::Cast<float, half, kHalfToFloat>(sf1, sh1, all);
                    MicroAPI::Mul(v0, v0, sf0, all);
                    MicroAPI::Mul(v1, v1, sf1, all);
                    MicroAPI::Add(s0, s0, v0, all);
                    MicroAPI::Add(s1, s1, v1, all);
                    MicroAPI::StoreAlign<float, post>(dst, s0, lanes, all);
                    MicroAPI::StoreAlign<float, post>(dst, s1, lanes, all);
                }
            }
        }
        return;
    }
    if (group == 0U) {
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t tile = 0U; tile < 2U; ++tile) {
                for (uint16_t col = 0U; col < kTileN; col += lanes) {
                    const uint16_t n = colBase + tile * kTileN + col;
                    MicroAPI::RegTensor<half> scaleH;
                    MicroAPI::RegTensor<float> scaleF;
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scaleH, scales + n);
                    MicroAPI::Cast<float, half, kHalfToFloat>(scaleF, scaleH, all);
                    for (uint16_t row = 0U; row < rows; ++row) {
                        MicroAPI::RegTensor<int32_t> dot;
                        MicroAPI::RegTensor<float> value;
                        MicroAPI::DataCopy(dot, dots + (tile * rows + row) * kTileN + col);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(value, dot, all);
                        MicroAPI::Mul(value, value, scaleF, all);
                        MicroAPI::DataCopy(accumulated + static_cast<uint32_t>(row) * kGateUp + n, value, all);
                    }
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t tile = 0U; tile < 2U; ++tile) {
                for (uint16_t col = 0U; col < kTileN; col += lanes) {
                    const uint16_t n = colBase + tile * kTileN + col;
                    MicroAPI::RegTensor<half> scaleH;
                    MicroAPI::RegTensor<float> scaleF;
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scaleH, scales + n);
                    MicroAPI::Cast<float, half, kHalfToFloat>(scaleF, scaleH, all);
                    for (uint16_t row = 0U; row < rows; ++row) {
                        const uint32_t pos = static_cast<uint32_t>(row) * kGateUp + n;
                        MicroAPI::RegTensor<int32_t> dot;
                        MicroAPI::RegTensor<float> sum, value;
                        MicroAPI::DataCopy(dot, dots + (tile * rows + row) * kTileN + col);
                        MicroAPI::DataCopy(sum, accumulated + pos);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(value, dot, all);
                        MicroAPI::Mul(value, value, scaleF, all);
                        MicroAPI::Add(sum, sum, value, all);
                        MicroAPI::DataCopy(accumulated + pos, sum, all);
                    }
                }
            }
        }
    }
}

__simd_vf__ inline void FinishAndQuantizeRowsVF(__ubuf__ float* srcSums, __ubuf__ float* tokens, __ubuf__ float* tmpF32,
                                                __ubuf__ half* tmpHalf, __ubuf__ int8_t* dstCodes,
                                                __ubuf__ float* dstScales, uint16_t rows)
{
    constexpr uint16_t lanes = 64;
    constexpr uint16_t halfLanes = 128;
    auto all = MicroAPI::CreateMask<float>();
    auto first = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
    auto allHalf = MicroAPI::CreateMask<half>();
    MicroAPI::RegTensor<float> ones;
    MicroAPI::Duplicate(ones, 1.0f, all);

    for (uint16_t row = 0; row < rows; ++row) {
        MicroAPI::RegTensor<float> token, maxVec, reduced, stepVec;
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens + row);
        MicroAPI::Duplicate(maxVec, 0.0f, all);
        const uint32_t sumRowOff = static_cast<uint32_t>(row) * kGateUp;
        const uint32_t hiddenRowOff = static_cast<uint32_t>(row) * kHidden;

        for (uint16_t col = 0; col < kHidden; col += lanes) {
            MicroAPI::RegTensor<float> gF, uF, sF, expF, sigF, prodF, absF;
            MicroAPI::RegTensor<half> tmpH;
            MicroAPI::DataCopy(gF, srcSums + sumRowOff + col);
            MicroAPI::DataCopy(uF, srcSums + sumRowOff + kHidden + col);
            MicroAPI::Mul(gF, gF, token, all);
            MicroAPI::Mul(uF, uF, token, all);
            MicroAPI::Cast<half, float, kToHalf>(tmpH, gF, all);
            MicroAPI::Cast<float, half, kHalfToFloat>(gF, tmpH, all);
            MicroAPI::Cast<half, float, kToHalf>(tmpH, uF, all);
            MicroAPI::Cast<float, half, kHalfToFloat>(uF, tmpH, all);
            MicroAPI::Muls(sF, gF, -1.0f, all);
            MicroAPI::Exp(expF, sF, all);
            MicroAPI::Adds(expF, expF, 1.0f, all);
            MicroAPI::Div(sigF, ones, expF, all);
            MicroAPI::Cast<half, float, kToHalf>(tmpH, sigF, all);
            MicroAPI::Cast<float, half, kHalfToFloat>(sigF, tmpH, all);
            MicroAPI::Mul(gF, gF, sigF, all);
            MicroAPI::Cast<half, float, kToHalf>(tmpH, gF, all);
            MicroAPI::Cast<float, half, kHalfToFloat>(gF, tmpH, all);
            MicroAPI::Mul(prodF, gF, uF, all);
            MicroAPI::Cast<half, float, kToHalf>(tmpH, prodF, all);
            MicroAPI::Cast<float, half, kHalfToFloat>(prodF, tmpH, all);
            MicroAPI::DataCopy(tmpF32 + hiddenRowOff + col, prodF, all);
            MicroAPI::Abs(absF, prodF, all);
            MicroAPI::Max(maxVec, maxVec, absF, all);
        }

        MicroAPI::ReduceMax(reduced, maxVec, all);
        MicroAPI::Muls(reduced, reduced, 1.0f / 127.0f, first);
        MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dstScales + static_cast<uint32_t>(row) * 8U, reduced, first);
        MicroAPI::Duplicate(stepVec, reduced, all);
        MicroAPI::Maxs(stepVec, stepVec, 1e-30f, all);
        MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();

        for (uint16_t col = 0; col < kHidden; col += lanes) {
            MicroAPI::RegTensor<float> val;
            MicroAPI::RegTensor<int16_t> i16;
            MicroAPI::RegTensor<half> h16;
            MicroAPI::DataCopy(val, tmpF32 + hiddenRowOff + col);
            MicroAPI::Div(val, val, stepVec, all);
            MicroAPI::Cast<int16_t, float, kFloatToInt16>(i16, val, all);
            MicroAPI::Cast<half, int16_t, kInt16ToHalf>(h16, i16, all);
            MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(tmpHalf + hiddenRowOff + col, h16, all);
        }

        MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();

        for (uint16_t col = 0; col < kHidden; col += halfLanes) {
            MicroAPI::RegTensor<half> h128;
            MicroAPI::RegTensor<int8_t> c128;
            MicroAPI::DataCopy(h128, tmpHalf + hiddenRowOff + col);
            MicroAPI::Cast<int8_t, half, kHalfToInt8Trunc>(c128, h128, allHalf);
            MicroAPI::DataCopy<int8_t, MicroAPI::StoreDist::DIST_PACK_B16>(dstCodes + hiddenRowOff + col, c128,
                                                                           allHalf);
        }
    }
}

__aicore__ inline void FinishAndQuantizeRows(LocalTensor<float> sums, LocalTensor<float> tokenScales,
                                             LocalTensor<float> scratchBase, LocalTensor<float> scaledOut,
                                             LocalTensor<int8_t>& codesOut, uint32_t batch)
{
    constexpr uint32_t kScratchF32Elems = kBatch * kHidden;                       // 2048 floats (8 KiB)
    constexpr uint32_t kScratchHalfF32Off = kScratchF32Elems;                     // 4 KiB
    constexpr uint32_t kCodesF32Off = kScratchHalfF32Off + kBatch * kHidden / 2U; // 2 KiB
    auto scratchF32 = scratchBase;
    auto scratchHalf = scratchBase[kScratchHalfF32Off].ReinterpretCast<half>();
    auto quantized = scratchBase[kCodesF32Off].ReinterpretCast<int8_t>();

    AscendC::VF_CALL<FinishAndQuantizeRowsVF>(reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ float*>(tokenScales.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ float*>(scratchF32.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ half*>(scratchHalf.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ int8_t*>(quantized.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ float*>(scaledOut.GetPhyAddr()),
                                              static_cast<uint16_t>(batch));
    codesOut = quantized;
}

__aicore__ inline void CopyHalfFromL1(LocalTensor<uint8_t> dstLo2, LocalTensor<uint8_t> dstHi1,
                                      LocalTensor<int8_t> slabL1, uint32_t subInSlab, uint32_t halfIdx)
{
    const uint32_t loOff = subInSlab * kLo2GroupBytes + halfIdx * kLo2HalfBytes;
    const uint32_t hiOff = kLo2SlabBytes + subInSlab * kHi1GroupBytes + halfIdx * kHi1HalfBytes;
    // Gather q02 (bytes 0..127) and q13 (bytes 128..255) of all 32 fractals into two contiguous 4 KiB planes
    // so UnpackHalfW3 executes at full 128-lane (256B) width without changing offline weight packing.
    const DataCopyParams kGather{32, 4, 4, 0};
    AscendC::DataCopy(dstLo2[0], slabL1[loOff].ReinterpretCast<uint8_t>(), kGather);
    AscendC::DataCopy(dstLo2[4096], slabL1[loOff + 128U].ReinterpretCast<uint8_t>(), kGather);
    AscendC::DataCopy(dstHi1, slabL1[hiOff].ReinterpretCast<uint8_t>(), kHi1HalfBytes);
}

template <bool DownIsW3 = false>
__aicore__ inline void IssueCopyHalf(uint32_t s, uint32_t expert, LocalTensor<uint8_t> unpackSrc0,
                                     LocalTensor<uint8_t> unpackSrc1, LocalTensor<int8_t> gateBank,
                                     const GlobalTensor<int8_t>& wLo, const GlobalTensor<int8_t>& wHi,
                                     LocalTensor<int8_t> downBank, const GlobalTensor<int8_t>& downWeights,
                                     const GlobalTensor<int8_t>& downWHi, LocalTensor<half> downFactorsA,
                                     const GlobalTensor<half>& downFactors)
{
    const uint32_t g = s >> 1;
    const uint32_t h = s & 1U;
    const uint32_t slab = g >> 2;
    const uint32_t sub = g & 3U;
    const uint32_t slabSlot = slab % kSlabSlots;
    const uint32_t slot = s & 1U;
    auto src = (slot == 0U) ? unpackSrc0 : unpackSrc1;

    if (sub == 0U && h == 0U) {
        WaitSlabEv<PIPE_MTE2, PIPE_MTE1>(slabSlot);
    }
    if (s >= 2U) {
        WaitEv45<PIPE_V, PIPE_MTE1>(slot);
    }
    CopyHalfFromL1(src, src[kLo2HalfBytes], gateBank[slabSlot * kSlabBytes], sub, h);
    SetEv67<PIPE_MTE1, PIPE_V>(slot);

    if (sub == (kSlabGroups - 1U) && h == 1U && slab + kSlabSlots < kSlabs) {
        SetSlabEv<PIPE_MTE1, PIPE_MTE2>(slabSlot);
        WaitSlabEv<PIPE_MTE1, PIPE_MTE2>(slabSlot);
        PrefetchSlab(gateBank[slabSlot * kSlabBytes], wLo, wHi, expert, slab + kSlabSlots);
        SetSlabEv<PIPE_MTE2, PIPE_MTE1>(slabSlot);
    }
    // IssueCopyHalf runs three steps ahead. Queue W3 Down after the Gate scale
    // requests at steps 23 and 47 so those small reads do not wait on Down.
    constexpr uint32_t kDownFirst = DownIsW3 ? 27U : 24U;
    constexpr uint32_t kDownSecond = DownIsW3 ? 51U : 44U;
    if (s == kDownFirst) {
        if constexpr (DownIsW3) {
            const DataCopyParams kDownLoCopy{4, 1024, 0, 0}; // 128 KiB
            const DataCopyParams kDownHiCopy{2, 1024, 0, 0}; // 64 KiB
            AscendC::DataCopy(downBank[0], downWeights[uint64_t(expert) * 256 * 1024], kDownLoCopy);
            AscendC::DataCopy(downBank[128 * 1024], downWHi[uint64_t(expert) * 128 * 1024], kDownHiCopy);
        } else {
            const DataCopyParams kDownSlabCopy{8, 1024, 0, 0};
            AscendC::DataCopy(downBank[0], downWeights[uint64_t(expert) * 512 * 1024], kDownSlabCopy);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        AscendC::DataCopy(downFactorsA, downFactors[uint64_t(expert) * 8 * 2048], 4 * 2048);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    } else if (s == kDownSecond) {
        if constexpr (DownIsW3) {
            const DataCopyParams kDownLoCopy{4, 1024, 0, 0}; // 128 KiB
            const DataCopyParams kDownHiCopy{2, 1024, 0, 0}; // 64 KiB
            AscendC::DataCopy(downBank[kW3DownSlabBytes], downWeights[uint64_t(expert) * 256 * 1024 + 128 * 1024],
                              kDownLoCopy);
            AscendC::DataCopy(downBank[kW3DownSlabBytes + 128 * 1024],
                              downWHi[uint64_t(expert) * 128 * 1024 + 64 * 1024], kDownHiCopy);
        } else {
            const DataCopyParams kDownSlabCopy{8, 1024, 0, 0};
            AscendC::DataCopy(downBank[256 * 1024], downWeights[uint64_t(expert) * 512 * 1024 + 256 * 1024],
                              kDownSlabCopy);
        }
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    }
}

template <bool DownIsW3 = false>
__aicore__ inline void Produce(GlobalTensor<int8_t> activation, GlobalTensor<int8_t> wLo, GlobalTensor<int8_t> wHi,
                               GlobalTensor<half> factors, LocalTensor<float> tokenScale, LocalTensor<int8_t> a1,
                               LocalTensor<int8_t> a2, LocalTensor<int8_t> gateBank, LocalTensor<int8_t> s4L1Ring,
                               LocalTensor<int8_t> b2, LocalTensor<int32_t> c, LocalTensor<int32_t> ubPool,
                               uint32_t row, uint32_t expert, uint32_t batch, LocalTensor<int8_t>& codes,
                               LocalTensor<float> scaledOut, GlobalTensor<int8_t> downWeights,
                               GlobalTensor<int8_t> downWHi, LocalTensor<int8_t> downBank,
                               GlobalTensor<half> downFactors, bool prefetched, bool firstSlabsReady)
{
    using namespace AscendC;
    // UB layout (ubPool is 124 KiB = 31,744 int32):
    //   [0    .. 16K): sums (float[4096])
    //   [16K  .. 32K): groupScales (2 slots x 4 groups x 1024 half = 16 KiB)
    //   [32K  .. 48K): dotRing (2 slots x 2048 int32 = 16 KiB)
    //   [48K  .. 72K): unpackSrc (2 slots x 12 KiB = 24 KiB)
    //   [72K  .. 104K): unpackDst (2 slots x 16 KiB = 32 KiB)
    //   [104K .. 120K): downFactorsA (4 x 2048 half = 16 KiB)
    auto sums = ubPool.ReinterpretCast<float>();
    auto groupScales = ubPool[4096].ReinterpretCast<half>();
    auto dotRing0 = ubPool[8192];
    auto dotRing1 = ubPool[10240];
    auto unpackSrc0 = ubPool[12288].ReinterpretCast<uint8_t>();
    auto unpackSrc1 = ubPool[15360].ReinterpretCast<uint8_t>();
    auto unpackDst0 = ubPool[18432].ReinterpretCast<uint8_t>();
    auto unpackDst1 = ubPool[22528].ReinterpretCast<uint8_t>();
    auto downFactorsA = ubPool[26624].ReinterpretCast<half>();

    constexpr uint32_t kScaleChunkElems = kScaleChunkGroups * kGateUp; // 4096 half (8 KiB)
    const uint32_t tileSize = batch * kTileN;
    const uint64_t factorBase = uint64_t(expert) * kGroups * kGateUp;

    Nd2NzParams convert{};
    convert.ndNum = 1;
    convert.nValue = static_cast<uint16_t>(batch);
    convert.dValue = kInput;
    convert.srcDValue = kInput;
    convert.dstNzC0Stride = kCubeM;
    convert.dstNzNStride = 1;
    LoadData2DParams loadA{};
    loadA.repeatTimes = kInput / 32;
    loadA.srcStride = 1;

    LoadData2DParams loadB{};
    loadB.repeatTimes = kTileN / kFractalN; // 16 fractals = 8 KiB
    loadB.srcStride = 1;

    if (!prefetched && !firstSlabsReady) {
        DataCopy(a1, activation[uint64_t(row) * kInput], convert);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        PrefetchFirstThree(gateBank, wLo, wHi, expert);
        DataCopy(groupScales, factors[factorBase], kScaleChunkElems);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }

    // Wait for activation A1 -> A2
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    LoadData(a2, a1, loadA);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    // Prefetch second scale chunk (groups 4..7) into slot 1 immediately.
    DataCopy(groupScales[kScaleChunkElems], factors[factorBase + kScaleChunkElems], kScaleChunkElems);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

    // 4-deep staggered prologue: fills s4L1Ring[0] (s=0), unpackDst[1] (s=1), unpackSrc[0] (s=2)
    // so steady-state MTE3(step+1) || MTE1/Cube(step) || VEC(step+2) || MTE1(step+3) run 100% concurrently!
    IssueCopyHalf<DownIsW3>(0U, expert, unpackSrc0, unpackSrc1, gateBank, wLo, wHi, downBank, downWeights, downWHi,
                            downFactorsA, downFactors);
    IssueCopyHalf<DownIsW3>(1U, expert, unpackSrc0, unpackSrc1, gateBank, wLo, wHi, downBank, downWeights, downWHi,
                            downFactorsA, downFactors);
    WaitEv67<PIPE_MTE1, PIPE_V>(0U);
    UnpackStreamW3<DownIsW3>(unpackDst0, unpackSrc0, unpackSrc0[kLo2HalfBytes]);
    SetEv45<PIPE_V, PIPE_MTE1>(0U);
    SetEv67<PIPE_V, PIPE_MTE3>(0U);
    WaitEv67<PIPE_V, PIPE_MTE3>(0U);
    StoreHalfToL1(s4L1Ring[0], unpackDst0);
    SetEv47<PIPE_MTE3, PIPE_MTE1>(0U);
    SetEv45<PIPE_MTE3, PIPE_V>(0U);
    WaitEv67<PIPE_MTE1, PIPE_V>(1U);
    UnpackStreamW3<DownIsW3>(unpackDst1, unpackSrc1, unpackSrc1[kLo2HalfBytes]);
    SetEv45<PIPE_V, PIPE_MTE1>(1U);
    SetEv67<PIPE_V, PIPE_MTE3>(1U);
    IssueCopyHalf<DownIsW3>(2U, expert, unpackSrc0, unpackSrc1, gateBank, wLo, wHi, downBank, downWeights, downWHi,
                            downFactorsA, downFactors);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    constexpr uint32_t kTotalSteps = kGroups * 2U; // 64
    for (uint32_t step = 0U; step < kTotalSteps; ++step) {
        const uint32_t cur = step & 1U;
        const uint32_t nxt = cur ^ 1U;
        const uint32_t s4CurIdx = step & 3U;
        const uint32_t s4NxtIdx = (step + 1U) & 3U;
        const uint32_t t0 = cur * 2U;
        const uint32_t t1 = t0 + 1U;
        const uint32_t group = step >> 1;
        const uint32_t halfIdx = step & 1U;
        const uint32_t scaleChunk = group / kScaleChunkGroups;
        const uint32_t scaleSlot = scaleChunk & 1U;
        const uint32_t localGroup = group % kScaleChunkGroups;

        auto s4Cur = s4L1Ring[s4CurIdx * kHalfS4Bytes];
        auto dotCur = (cur == 0U) ? dotRing0 : dotRing1;
        const auto a2GroupAddr = a2.GetPhyAddr() + group * kGroupK * kCubeM;

        // 1. MTE3 StoreHalfToL1 for `step + 1` into 4-slot s4L1Ring (overlaps MTE1/Cube for `step`!)
        if (step + 1U < kTotalSteps) {
            if (step >= 3U) {
                WaitEv47<PIPE_MTE1, PIPE_MTE3>(s4NxtIdx);
            }
            WaitEv67<PIPE_V, PIPE_MTE3>(nxt);
            StoreHalfToL1(s4L1Ring[s4NxtIdx * kHalfS4Bytes], (nxt == 0U) ? unpackDst0 : unpackDst1);
            SetEv47<PIPE_MTE3, PIPE_MTE1>(s4NxtIdx);
            if (step + 3U < kTotalSteps) {
                SetEv45<PIPE_MTE3, PIPE_V>(nxt);
            }
        }

        // 2. MTE1 LoadData + Cube mad_s8s4 into 4-slot L0B / 4-slot L0C (zero back-to-back M_MTE1 / FIX_M stalls!)
        WaitEv47<PIPE_MTE3, PIPE_MTE1>(s4CurIdx);
        if (step >= 2U) {
            WaitEv47<PIPE_M, PIPE_MTE1>(t0);
        }
        LoadData(b2[t0 * kWeightTile], s4Cur[0], loadB);
        SetEv47<PIPE_MTE1, PIPE_M>(t0);
        if (step >= 2U) {
            WaitEv47<PIPE_M, PIPE_MTE1>(t1);
        }
        LoadData(b2[t1 * kWeightTile], s4Cur[kWeightTile], loadB);
        SetEv47<PIPE_MTE1, PIPE_M>(t1);
        if (step + 4U < kTotalSteps) {
            SetEv47<PIPE_MTE1, PIPE_MTE3>(s4CurIdx);
        }

        if (step >= 2U) {
            WaitEv47<PIPE_FIX, PIPE_M>(t0);
        }
        WaitEv47<PIPE_MTE1, PIPE_M>(t0);
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c[t0 * kDotTile].GetPhyAddr()),
                 reinterpret_cast<__ca__ int8_t*>(a2GroupAddr),
                 reinterpret_cast<__cb__ void*>(b2[t0 * kWeightTile].GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0,
                 false, false, true);
        SetEv47<PIPE_M, PIPE_FIX>(t0);
        SetEv47<PIPE_M, PIPE_MTE1>(t0);

        if (step >= 2U) {
            WaitEv47<PIPE_FIX, PIPE_M>(t1);
        }
        WaitEv47<PIPE_MTE1, PIPE_M>(t1);
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c[t1 * kDotTile].GetPhyAddr()),
                 reinterpret_cast<__ca__ int8_t*>(a2GroupAddr),
                 reinterpret_cast<__cb__ void*>(b2[t1 * kWeightTile].GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0,
                 false, false, true);
        SetEv47<PIPE_M, PIPE_FIX>(t1);
        SetEv47<PIPE_M, PIPE_MTE1>(t1);

        // 3. VEC UnpackHalfW3 for `step + 2` (100% concurrent with MTE3 `step+1` & Cube `step`!)
        if (step + 2U < kTotalSteps) {
            auto srcP2 = (cur == 0U) ? unpackSrc0 : unpackSrc1;
            auto dstP2 = (cur == 0U) ? unpackDst0 : unpackDst1;
            WaitEv45<PIPE_MTE3, PIPE_V>(cur);
            WaitEv67<PIPE_MTE1, PIPE_V>(cur);
            UnpackStreamW3<DownIsW3>(dstP2, srcP2, srcP2[kLo2HalfBytes]);
            if (step + 4U < kTotalSteps) {
                SetEv45<PIPE_V, PIPE_MTE1>(cur);
            }
            SetEv67<PIPE_V, PIPE_MTE3>(cur);
        }

        // 4. MTE1 CopyHalfFromL1 for `step + 3` (100% concurrent with VEC `step+2` & MTE3 `step+1`!)
        if (step + 3U < kTotalSteps) {
            IssueCopyHalf<DownIsW3>(step + 3U, expert, unpackSrc0, unpackSrc1, gateBank, wLo, wHi, downBank,
                                    downWeights, downWHi, downFactorsA, downFactors);
        }

        // 3. FIX copy L0C -> UB for `step`
        if (step >= 2U) {
            WaitEv01<PIPE_V, PIPE_FIX>(cur);
        }
        WaitEv47<PIPE_M, PIPE_FIX>(t0);
        CopyL0CToUbI32(dotCur[0], c[t0 * kDotTile], batch);
        if (step + 2U < kTotalSteps) {
            SetEv47<PIPE_FIX, PIPE_M>(t0);
        }
        WaitEv47<PIPE_M, PIPE_FIX>(t1);
        CopyL0CToUbI32(dotCur[tileSize], c[t1 * kDotTile], batch);
        if (step + 2U < kTotalSteps) {
            SetEv47<PIPE_FIX, PIPE_M>(t1);
        }
        SetEv01<PIPE_FIX, PIPE_V>(cur);

        // 4. Vector accumulate `step`
        if (localGroup == 0U && halfIdx == 0U) {
            WaitEv45<PIPE_MTE2, PIPE_V>(scaleSlot);
        }
        WaitEv01<PIPE_FIX, PIPE_V>(cur);
        AccumulateHalf(sums, dotCur, groupScales[(scaleSlot * kScaleChunkGroups + localGroup) * kGateUp], batch, group,
                       halfIdx);
        if (step + 2U < kTotalSteps) {
            SetEv01<PIPE_V, PIPE_FIX>(cur);
        }

        if (localGroup == (kScaleChunkGroups - 1U) && halfIdx == 1U &&
            (scaleChunk + 2U) < (kGroups / kScaleChunkGroups)) {
            SetEv45<PIPE_V, PIPE_MTE2>(scaleSlot);
            WaitEv45<PIPE_V, PIPE_MTE2>(scaleSlot);
            DataCopy(groupScales[scaleSlot * kScaleChunkElems],
                     factors[factorBase + static_cast<uint64_t>(scaleChunk + 2U) * kScaleChunkElems], kScaleChunkElems);
            SetEv45<PIPE_MTE2, PIPE_V>(scaleSlot);
        }
    }
    WaitEv47<PIPE_M, PIPE_MTE1>(0U);
    WaitEv47<PIPE_M, PIPE_MTE1>(1U);
    WaitEv47<PIPE_M, PIPE_MTE1>(2U);
    WaitEv47<PIPE_M, PIPE_MTE1>(3U);
    PipeBarrier<PIPE_V>();

    // Reuse [32K..46K) (dotRing0) for FinishAndQuantizeRows scratch; sums is at [0..16K), downFactorsA at [104K..120K).
    FinishAndQuantizeRows(sums, tokenScale, dotRing0.ReinterpretCast<float>(), scaledOut, codes, batch);
}

// Zero-unpack native FRACTAL_Z s4 Gate/Up stage for L38 (TILING_KEY=1, W4W4_G64).
__aicore__ inline void ProduceW4(GlobalTensor<int8_t> activation, GlobalTensor<int8_t> w4, GlobalTensor<half> factors,
                                 LocalTensor<float> tokenScale, LocalTensor<int8_t> a1, LocalTensor<int8_t> a2,
                                 LocalTensor<int8_t> gateBank, LocalTensor<int8_t> b2, LocalTensor<int32_t> c,
                                 LocalTensor<int32_t> ubPool, uint32_t row, uint32_t expert, uint32_t batch,
                                 LocalTensor<int8_t>& codes, LocalTensor<float> scaledOut,
                                 GlobalTensor<int8_t> downWeights, LocalTensor<int8_t> downBank,
                                 GlobalTensor<half> downFactors, bool prefetched, bool firstSlabsReady)
{
    using namespace AscendC;
    auto sums = ubPool.ReinterpretCast<float>();
    auto groupScales = ubPool[4096].ReinterpretCast<half>();
    auto dotRing0 = ubPool[8192];
    auto dotRing1 = ubPool[10240];
    auto downFactorsA = ubPool[26624].ReinterpretCast<half>();

    constexpr uint32_t kScaleChunkElems = kScaleChunkGroups * kGateUp;
    const uint32_t tileSize = batch * kTileN;
    const uint64_t factorBase = uint64_t(expert) * kGroups * kGateUp;

    Nd2NzParams convert{};
    convert.ndNum = 1;
    convert.nValue = static_cast<uint16_t>(batch);
    convert.dValue = kInput;
    convert.srcDValue = kInput;
    convert.dstNzC0Stride = kCubeM;
    convert.dstNzNStride = 1;
    LoadData2DParams loadA{};
    loadA.repeatTimes = kInput / 32;
    loadA.srcStride = 1;
    LoadData2DParams loadB{};
    loadB.repeatTimes = kTileN / kFractalN;
    loadB.srcStride = 1;

    if (!prefetched && !firstSlabsReady) {
        DataCopy(a1, activation[uint64_t(row) * kInput], convert);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        PrefetchW4FirstTwo(gateBank, w4, expert);
        DataCopy(groupScales, factors[factorBase], kScaleChunkElems);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    LoadData(a2, a1, loadA);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    DataCopy(groupScales[kScaleChunkElems], factors[factorBase + kScaleChunkElems], kScaleChunkElems);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    constexpr uint32_t kTotalSteps = kGroups * 2U; // 64
    for (uint32_t step = 0U; step < kTotalSteps; ++step) {
        const uint32_t cur = step & 1U;
        const uint32_t group = step >> 1;
        const uint32_t halfIdx = step & 1U;
        const uint32_t slab = group >> 2;
        const uint32_t subInSlab = group & 3U;
        const uint32_t slabSlot = slab & 1U;
        const uint32_t scaleChunk = group / kScaleChunkGroups;
        const uint32_t scaleSlot = scaleChunk & 1U;
        const uint32_t localGroup = group % kScaleChunkGroups;

        auto dotCur = (cur == 0U) ? dotRing0 : dotRing1;
        auto s4Src = gateBank[slabSlot * kW4SlabBytes + subInSlab * kW4GroupBytes + halfIdx * kHalfS4Bytes];
        const auto a2GroupAddr = a2.GetPhyAddr() + group * kGroupK * kCubeM;

        if (subInSlab == 0U && halfIdx == 0U) {
            WaitEv01<PIPE_MTE2, PIPE_MTE1>(slabSlot);
        }
        if (step > 0U) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
        }
        LoadData(b2[0], s4Src[0], loadB);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        if (step > 0U) {
            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
        }
        LoadData(b2[kWeightTile], s4Src[kWeightTile], loadB);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

        if (subInSlab == (kSlabGroups - 1U) && halfIdx == 1U && slab + kW4SlabSlots < kSlabs) {
            SetEv01<PIPE_MTE1, PIPE_MTE2>(slabSlot);
            WaitEv01<PIPE_MTE1, PIPE_MTE2>(slabSlot);
            PrefetchW4Slab(gateBank[slabSlot * kW4SlabBytes], w4, expert, slab + kW4SlabSlots);
            SetEv01<PIPE_MTE2, PIPE_MTE1>(slabSlot);
        }
        if (step == 24U) {
            const DataCopyParams kDownSlabCopy{8, 1024, 0, 0};
            DataCopy(downBank[0], downWeights[uint64_t(expert) * 512 * 1024], kDownSlabCopy);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
            DataCopy(downFactorsA, downFactors[uint64_t(expert) * 8 * 2048], 4 * 2048);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        } else if (step == 44U) {
            const DataCopyParams kDownSlabCopy{8, 1024, 0, 0};
            DataCopy(downBank[256 * 1024], downWeights[uint64_t(expert) * 512 * 1024 + 256 * 1024], kDownSlabCopy);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
        }

        if (step > 0U) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        }
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a2GroupAddr),
                 reinterpret_cast<__cb__ void*>(b2[0].GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0, false, false, true);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

        if (step > 0U) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        }
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c[kDotTile].GetPhyAddr()),
                 reinterpret_cast<__ca__ int8_t*>(a2GroupAddr),
                 reinterpret_cast<__cb__ void*>(b2[kWeightTile].GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0, false,
                 false, true);
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);

        if (step >= 2U) {
            WaitEv01<PIPE_V, PIPE_FIX>(cur);
        }
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        CopyL0CToUbI32(dotCur[0], c[0], batch);
        if (step + 1U < kTotalSteps) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        }
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        CopyL0CToUbI32(dotCur[tileSize], c[kDotTile], batch);
        if (step + 1U < kTotalSteps) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        }
        SetEv01<PIPE_FIX, PIPE_V>(cur);

        if (localGroup == 0U && halfIdx == 0U) {
            WaitEv45<PIPE_MTE2, PIPE_V>(scaleSlot);
        }
        WaitEv01<PIPE_FIX, PIPE_V>(cur);
        AccumulateHalf(sums, dotCur, groupScales[(scaleSlot * kScaleChunkGroups + localGroup) * kGateUp], batch, group,
                       halfIdx);
        if (step + 2U < kTotalSteps) {
            SetEv01<PIPE_V, PIPE_FIX>(cur);
        }

        if (localGroup == (kScaleChunkGroups - 1U) && halfIdx == 1U &&
            (scaleChunk + 2U) < (kGroups / kScaleChunkGroups)) {
            SetEv45<PIPE_V, PIPE_MTE2>(scaleSlot);
            WaitEv45<PIPE_V, PIPE_MTE2>(scaleSlot);
            DataCopy(groupScales[scaleSlot * kScaleChunkElems],
                     factors[factorBase + static_cast<uint64_t>(scaleChunk + 2U) * kScaleChunkElems], kScaleChunkElems);
            SetEv45<PIPE_MTE2, PIPE_V>(scaleSlot);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    PipeBarrier<PIPE_V>();
    FinishAndQuantizeRows(sums, tokenScale, dotRing0.ReinterpretCast<float>(), scaledOut, codes, batch);
}
} // namespace gate_w3
