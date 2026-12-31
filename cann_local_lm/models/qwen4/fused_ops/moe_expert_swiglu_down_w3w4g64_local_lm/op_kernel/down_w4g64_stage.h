// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"
#include "gate_w3g64_stage.h"

namespace down_w4 {
using AscendC::DataCopyParams;
using AscendC::GlobalTensor;
using AscendC::LoadData2DParams;
using AscendC::LocalTensor;
using AscendC::RoundMode;
namespace MicroAPI = AscendC::MicroAPI;

constexpr uint32_t kInput = 512;
constexpr uint32_t kOutput = 2048;
constexpr uint16_t kTileN = 256;
constexpr uint16_t kCubeM = 16;
constexpr uint16_t kGroupK = 64;                   // G=64 == kFractalK!
constexpr uint16_t kGroups = kInput / kGroupK;     // 8
constexpr uint16_t kSlabGroups = 4;                // 4 groups per K=256 slab
constexpr uint16_t kSlabs = kGroups / kSlabGroups; // 2
constexpr uint16_t kFractalK = 64;
constexpr uint16_t kFractalN = 16;
constexpr uint32_t kFractalBytes = kFractalK * kFractalN / 2; // 512 B
constexpr uint32_t kWeightTile = kGroupK * kTileN / 2;        // 8,192 B (8 KiB)
constexpr uint32_t kDotTile = kCubeM * kTileN;                // 4,096 int32
constexpr uint32_t kPanels = kOutput / kTileN;                // 8
constexpr uint32_t kFoldSlots = 2;
constexpr uint32_t kAccumSlots = 4;
constexpr uint32_t kAccumSlotElements = 4 * kTileN;        // 1024 float = 4 KiB
constexpr uint32_t kDotSlotElements = 4 * 4 * kTileN;      // 4 groups x 4 rows x 256 = 4096 int32 = 16 KiB
constexpr uint32_t kResultSlotElements = 4 * kTileN;       // 1024 half = 2 KiB
constexpr uint32_t kGroupBytes = kGroupK * kOutput / 2;    // 65,536 B (64 KiB)
constexpr uint32_t kSlabBytes = kSlabGroups * kGroupBytes; // 262,144 B (256 KiB)

static_assert(kGroups == 8 && kSlabs == 2 && kPanels == 8);
static_assert(2 * kWeightTile <= 32 * 1024);

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncPipe()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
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

__aicore__ inline void CopyL0CToUbI32(LocalTensor<int32_t> dst, LocalTensor<int32_t> src, uint32_t batch)
{
    constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2);
    const uint64_t geom = (static_cast<uint64_t>(kTileN) << 32) | (static_cast<uint64_t>(batch) << 16) |
                          (static_cast<uint64_t>(kTileN) << 4);
    constexpr uint64_t conv = (kNoQuantNz2Nd << 32) | static_cast<uint64_t>(kCubeM);
    copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ int32_t*>(dst.GetPhyAddr()),
                         reinterpret_cast<__cc__ int32_t*>(src.GetPhyAddr()), geom, conv);
}

// Single LoadData per K=64 group (zero unpack, native FRACTAL_Z s4!).
__aicore__ inline void LoadWeights(LocalTensor<int8_t> tile, LocalTensor<int8_t> groupBase, uint32_t column)
{
    LoadData2DParams copy{};
    copy.repeatTimes = kTileN / kFractalN; // 16 fractals = 8 KiB
    copy.srcStride = 1;
    const uint64_t byteOff = static_cast<uint64_t>(column / kFractalN) * kFractalBytes;
    AscendC::LoadData(tile, groupBase[byteOff], copy);
}

constexpr MicroAPI::CastTrait kDotToFloat = {MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::UNKNOWN,
                                             MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kToHalf = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
                                         MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kHalfToFloat = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                              MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};

__aicore__ inline void AccumPanelF32(LocalTensor<float> accumPanel, LocalTensor<half> expertPanel, float prob)
{
    auto* acc = reinterpret_cast<__ubuf__ float*>(accumPanel.GetPhyAddr());
    auto* src = reinterpret_cast<__ubuf__ half*>(expertPanel.GetPhyAddr());
    constexpr uint16_t lanes = 64;
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        for (uint16_t col = 0; col < kTileN; col += lanes) {
            MicroAPI::RegTensor<half> raw;
            MicroAPI::RegTensor<float> val, cur;
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(raw, src + col);
            MicroAPI::Cast<float, half, kHalfToFloat>(val, raw, all);
            MicroAPI::DataCopy(cur, acc + col);
            MicroAPI::Muls(val, val, prob, all);
            MicroAPI::Add(cur, cur, val, all);
            MicroAPI::DataCopy(acc + col, cur, all);
        }
    }
}

// Add 2 groups (g0, g1) into downSums (rows==1 post-inc fast path; rows>1 hoisted scaleF).
__aicore__ inline void FoldAdd2G(LocalTensor<float> downSums, LocalTensor<int32_t> dotPair,
                                 LocalTensor<half> factorsPair, uint32_t batch, uint32_t n0, bool initZero)
{
    auto* sums = reinterpret_cast<__ubuf__ float*>(downSums.GetPhyAddr());
    auto* dots = reinterpret_cast<__ubuf__ int32_t*>(dotPair.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ half*>(factorsPair.GetPhyAddr());
    const auto rows = static_cast<uint16_t>(batch);
    const uint32_t gStride = batch * kTileN;
    constexpr uint16_t lanes = 64;
    constexpr auto post = MicroAPI::PostLiteral::POST_MODE_UPDATE;
    if (rows == 1U) {
        auto* dst = sums + n0;
        auto* d0p = dots;
        auto* d1p = dots + kTileN;
        auto* s0p = scales + n0;
        auto* s1p = scales + kOutput + n0;
        if (initZero) {
            __VEC_SCOPE__
            {
                auto all = MicroAPI::CreateMask<float>();
                for (uint16_t col = 0U; col < kTileN; col += lanes) {
                    MicroAPI::RegTensor<int32_t> dot0, dot1;
                    MicroAPI::RegTensor<half> scH0, scH1;
                    MicroAPI::RegTensor<float> sum, val, scF0, scF1;
                    MicroAPI::LoadAlign<int32_t, post, MicroAPI::LoadDist::DIST_NORM>(dot0, d0p, lanes);
                    MicroAPI::LoadAlign<half, post, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH0, s0p, lanes);
                    MicroAPI::LoadAlign<int32_t, post, MicroAPI::LoadDist::DIST_NORM>(dot1, d1p, lanes);
                    MicroAPI::LoadAlign<half, post, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH1, s1p, lanes);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(sum, dot0, all);
                    MicroAPI::Cast<float, half, kHalfToFloat>(scF0, scH0, all);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(val, dot1, all);
                    MicroAPI::Cast<float, half, kHalfToFloat>(scF1, scH1, all);
                    MicroAPI::Mul(sum, sum, scF0, all);
                    MicroAPI::Mul(val, val, scF1, all);
                    MicroAPI::Add(sum, sum, val, all);
                    MicroAPI::StoreAlign<float, post>(dst, sum, lanes, all);
                }
            }
        } else {
            auto* accR = dst;
            __VEC_SCOPE__
            {
                auto all = MicroAPI::CreateMask<float>();
                for (uint16_t col = 0U; col < kTileN; col += lanes) {
                    MicroAPI::RegTensor<int32_t> dot0, dot1;
                    MicroAPI::RegTensor<half> scH0, scH1;
                    MicroAPI::RegTensor<float> sum, v0, v1, scF0, scF1;
                    MicroAPI::LoadAlign<float, post, MicroAPI::LoadDist::DIST_NORM>(sum, accR, lanes);
                    MicroAPI::LoadAlign<int32_t, post, MicroAPI::LoadDist::DIST_NORM>(dot0, d0p, lanes);
                    MicroAPI::LoadAlign<half, post, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH0, s0p, lanes);
                    MicroAPI::LoadAlign<int32_t, post, MicroAPI::LoadDist::DIST_NORM>(dot1, d1p, lanes);
                    MicroAPI::LoadAlign<half, post, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH1, s1p, lanes);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(v0, dot0, all);
                    MicroAPI::Cast<float, half, kHalfToFloat>(scF0, scH0, all);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(v1, dot1, all);
                    MicroAPI::Cast<float, half, kHalfToFloat>(scF1, scH1, all);
                    MicroAPI::Mul(v0, v0, scF0, all);
                    MicroAPI::Mul(v1, v1, scF1, all);
                    MicroAPI::Add(sum, sum, v0, all);
                    MicroAPI::Add(sum, sum, v1, all);
                    MicroAPI::StoreAlign<float, post>(dst, sum, lanes, all);
                }
            }
        }
        return;
    }
    if (initZero) {
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t col = 0U; col < kTileN; col += lanes) {
                MicroAPI::RegTensor<half> scH0, scH1;
                MicroAPI::RegTensor<float> scF0, scF1;
                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH0, scales + n0 + col);
                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH1, scales + kOutput + n0 + col);
                MicroAPI::Cast<float, half, kHalfToFloat>(scF0, scH0, all);
                MicroAPI::Cast<float, half, kHalfToFloat>(scF1, scH1, all);
                for (uint16_t row = 0U; row < rows; ++row) {
                    MicroAPI::RegTensor<int32_t> dot0, dot1;
                    MicroAPI::RegTensor<float> sum, val;
                    MicroAPI::DataCopy(dot0, dots + row * kTileN + col);
                    MicroAPI::DataCopy(dot1, dots + gStride + row * kTileN + col);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(sum, dot0, all);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(val, dot1, all);
                    MicroAPI::Mul(sum, sum, scF0, all);
                    MicroAPI::Mul(val, val, scF1, all);
                    MicroAPI::Add(sum, sum, val, all);
                    MicroAPI::DataCopy(sums + static_cast<uint32_t>(row) * kOutput + n0 + col, sum, all);
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t col = 0U; col < kTileN; col += lanes) {
                MicroAPI::RegTensor<half> scH0, scH1;
                MicroAPI::RegTensor<float> scF0, scF1;
                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH0, scales + n0 + col);
                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH1, scales + kOutput + n0 + col);
                MicroAPI::Cast<float, half, kHalfToFloat>(scF0, scH0, all);
                MicroAPI::Cast<float, half, kHalfToFloat>(scF1, scH1, all);
                for (uint16_t row = 0U; row < rows; ++row) {
                    const uint32_t pos = static_cast<uint32_t>(row) * kOutput + n0 + col;
                    MicroAPI::RegTensor<int32_t> dot0, dot1;
                    MicroAPI::RegTensor<float> sum, v0, v1;
                    MicroAPI::DataCopy(sum, sums + pos);
                    MicroAPI::DataCopy(dot0, dots + row * kTileN + col);
                    MicroAPI::DataCopy(dot1, dots + gStride + row * kTileN + col);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(v0, dot0, all);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(v1, dot1, all);
                    MicroAPI::Mul(v0, v0, scF0, all);
                    MicroAPI::Mul(v1, v1, scF1, all);
                    MicroAPI::Add(sum, sum, v0, all);
                    MicroAPI::Add(sum, sum, v1, all);
                    MicroAPI::DataCopy(sums + pos, sum, all);
                }
            }
        }
    }
}

__aicore__ inline void FoldPhaseA4G(LocalTensor<float> downSums, LocalTensor<int32_t> dotQuad,
                                    LocalTensor<half> factorsA, uint32_t batch, uint32_t n0)
{
    const uint32_t gStride = batch * kTileN;
    FoldAdd2G(downSums, dotQuad, factorsA, batch, n0, true);
    AscendC::PipeBarrier<PIPE_V>();
    FoldAdd2G(downSums, dotQuad[2U * gStride], factorsA[2U * kOutput], batch, n0, false);
}

__aicore__ inline void FoldPhaseB2G(LocalTensor<half> output, LocalTensor<float> downSums, LocalTensor<int32_t> dotPair,
                                    LocalTensor<half> factorsPair, LocalTensor<float> tokenScales, uint32_t batch,
                                    uint32_t n0)
{
    auto* dst = reinterpret_cast<__ubuf__ half*>(output.GetPhyAddr());
    auto* sums = reinterpret_cast<__ubuf__ float*>(downSums.GetPhyAddr());
    auto* dots = reinterpret_cast<__ubuf__ int32_t*>(dotPair.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ half*>(factorsPair.GetPhyAddr());
    auto* tokens = reinterpret_cast<__ubuf__ float*>(tokenScales.GetPhyAddr());
    const auto rows = static_cast<uint16_t>(batch);
    const uint32_t gStride = batch * kTileN;
    constexpr uint16_t lanes = 64;
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        for (uint16_t row = 0; row < rows; ++row) {
            MicroAPI::RegTensor<float> token;
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens + row * 8);
            for (uint16_t col = 0; col < kTileN; col += lanes) {
                MicroAPI::RegTensor<float> sum, val, scF;
                MicroAPI::RegTensor<int32_t> dot;
                MicroAPI::RegTensor<half> scH, y;
                MicroAPI::DataCopy(sum, sums + static_cast<uint32_t>(row) * kOutput + n0 + col);

                MicroAPI::DataCopy(dot, dots + row * kTileN + col);
                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH, scales + n0 + col);
                MicroAPI::Cast<float, int32_t, kDotToFloat>(val, dot, all);
                MicroAPI::Cast<float, half, kHalfToFloat>(scF, scH, all);
                MicroAPI::Mul(val, val, scF, all);
                MicroAPI::Add(sum, sum, val, all);

                MicroAPI::DataCopy(dot, dots + gStride + row * kTileN + col);
                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH, scales + kOutput + n0 + col);
                MicroAPI::Cast<float, int32_t, kDotToFloat>(val, dot, all);
                MicroAPI::Cast<float, half, kHalfToFloat>(scF, scH, all);
                MicroAPI::Mul(val, val, scF, all);
                MicroAPI::Add(sum, sum, val, all);

                MicroAPI::Mul(sum, sum, token, all);
                MicroAPI::Cast<half, float, kToHalf>(y, sum, all);
                MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(dst + row * kTileN + col, y, all);
            }
        }
    }
}

__aicore__ inline void FoldPhaseB4G(LocalTensor<half> output, LocalTensor<float> downSums, LocalTensor<int32_t> dotQuad,
                                    LocalTensor<half> factorsB, LocalTensor<float> tokenScales, uint32_t batch,
                                    uint32_t n0)
{
    const uint32_t gStride = batch * kTileN;
    FoldAdd2G(downSums, dotQuad, factorsB, batch, n0, false);
    AscendC::PipeBarrier<PIPE_V>();
    FoldPhaseB2G(output, downSums, dotQuad[2U * gStride], factorsB[2U * kOutput], tokenScales, batch, n0);
}

__simd_vf__ inline void FoldPhaseB2GAndAccumF32VF(__ubuf__ float* acc, __ubuf__ float* sums, __ubuf__ int32_t* dots,
                                                  __ubuf__ half* scales, __ubuf__ float* tokens, __ubuf__ float* probs,
                                                  uint16_t rows, uint32_t gStride, uint32_t n0)
{
    constexpr uint16_t lanes = 64;
    auto all = MicroAPI::CreateMask<float>();
    for (uint16_t row = 0; row < rows; ++row) {
        MicroAPI::RegTensor<float> token, prob;
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens + row * 8);
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(prob, probs + row);
        for (uint16_t col = 0; col < kTileN; col += lanes) {
            MicroAPI::RegTensor<float> sum, val, scF, cur;
            MicroAPI::RegTensor<int32_t> dot;
            MicroAPI::RegTensor<half> scH, y;
            MicroAPI::DataCopy(sum, sums + static_cast<uint32_t>(row) * kOutput + n0 + col);

            MicroAPI::DataCopy(dot, dots + row * kTileN + col);
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH, scales + n0 + col);
            MicroAPI::Cast<float, int32_t, kDotToFloat>(val, dot, all);
            MicroAPI::Cast<float, half, kHalfToFloat>(scF, scH, all);
            MicroAPI::Mul(val, val, scF, all);
            MicroAPI::Add(sum, sum, val, all);

            MicroAPI::DataCopy(dot, dots + gStride + row * kTileN + col);
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH, scales + kOutput + n0 + col);
            MicroAPI::Cast<float, int32_t, kDotToFloat>(val, dot, all);
            MicroAPI::Cast<float, half, kHalfToFloat>(scF, scH, all);
            MicroAPI::Mul(val, val, scF, all);
            MicroAPI::Add(sum, sum, val, all);

            MicroAPI::Mul(sum, sum, token, all);
            MicroAPI::Cast<half, float, kToHalf>(y, sum, all);
            MicroAPI::Cast<float, half, kHalfToFloat>(val, y, all);
            MicroAPI::DataCopy(cur, acc + row * kTileN + col);
            MicroAPI::Mul(val, val, prob, all);
            MicroAPI::Add(cur, cur, val, all);
            MicroAPI::DataCopy(acc + row * kTileN + col, cur, all);
        }
    }
}

__aicore__ inline void FoldPhaseB4GAndAccumF32(LocalTensor<float> accumPanel, LocalTensor<float> downSums,
                                               LocalTensor<int32_t> dotQuad, LocalTensor<half> factorsB,
                                               LocalTensor<float> tokenScales, LocalTensor<float> routeWeightsUb,
                                               uint32_t rowBase, uint32_t batch, uint32_t n0)
{
    const uint32_t gStride = batch * kTileN;
    FoldAdd2G(downSums, dotQuad, factorsB, batch, n0, false);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::VF_CALL<FoldPhaseB2GAndAccumF32VF>(
        reinterpret_cast<__ubuf__ float*>(accumPanel.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(downSums.GetPhyAddr()),
        reinterpret_cast<__ubuf__ int32_t*>(dotQuad[2U * gStride].GetPhyAddr()),
        reinterpret_cast<__ubuf__ half*>(factorsB[2U * kOutput].GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(tokenScales.GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(routeWeightsUb.GetPhyAddr()) + rowBase, static_cast<uint16_t>(batch), gStride,
        n0);
}

__aicore__ inline void PrefetchAccumPanel(LocalTensor<float> accumSlotUb, LocalTensor<float> accumL1,
                                          const uint8_t* routeToken, uint32_t rowBase, uint32_t batch, uint32_t n0)
{
    for (uint32_t b = 0U; b < batch; ++b) {
        const uint32_t tok = static_cast<uint32_t>(routeToken[rowBase + b]);
        AscendC::DataCopy(accumSlotUb[b * kTileN], accumL1[tok * kOutput + n0], kTileN);
    }
}

__aicore__ inline void StoreAccumPanel(LocalTensor<float> accumL1, LocalTensor<float> accumSlotUb,
                                       const uint8_t* routeToken, uint32_t rowBase, uint32_t batch, uint32_t n0)
{
    for (uint32_t b = 0U; b < batch; ++b) {
        const uint32_t tok = static_cast<uint32_t>(routeToken[rowBase + b]);
        AscendC::DataCopy(accumL1[tok * kOutput + n0], accumSlotUb[b * kTileN], kTileN);
    }
}

__aicore__ inline void PackLocalA8(LocalTensor<int8_t> target, LocalTensor<int8_t> input, uint32_t rows)
{
    constexpr uint32_t block = 32;
    static_assert(kInput == 512 && kCubeM == 16);
    SyncPipe<PIPE_V, PIPE_MTE3>();
    const DataCopyParams writeRow{kInput / block, 1, 0, kCubeM - 1};
    for (uint32_t row = 0; row < rows; ++row) {
        AscendC::DataCopy(target[row * block], input[row * kInput], writeRow);
    }
    SyncPipe<PIPE_MTE3, PIPE_MTE1>();
}

// Compute 4 groups (g0..g3) of panel p into dotSlot[0..3*gStride] with full L0B/L0C/FIX overlap.
__aicore__ inline void ComputePanel4G(LocalTensor<int8_t> a2, uint32_t a2BaseGroup, LocalTensor<int8_t> slabBank,
                                      LocalTensor<int8_t> b2, LocalTensor<int32_t> c, LocalTensor<int32_t> dotSlot,
                                      uint32_t batch, uint32_t n0)
{
    const uint32_t gStride = batch * kTileN;
    const auto a2Addr0 = a2.GetPhyAddr() + (a2BaseGroup + 0U) * kGroupK * kCubeM;
    const auto a2Addr1 = a2.GetPhyAddr() + (a2BaseGroup + 1U) * kGroupK * kCubeM;
    const auto a2Addr2 = a2.GetPhyAddr() + (a2BaseGroup + 2U) * kGroupK * kCubeM;
    const auto a2Addr3 = a2.GetPhyAddr() + (a2BaseGroup + 3U) * kGroupK * kCubeM;

    LoadWeights(b2[0], slabBank[0 * kGroupBytes], n0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    LoadWeights(b2[kWeightTile], slabBank[1 * kGroupBytes], n0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c[0].GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a2Addr0),
             reinterpret_cast<__cb__ void*>(b2[0].GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0, false, false, true);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c[kDotTile].GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a2Addr1),
             reinterpret_cast<__cb__ void*>(b2[kWeightTile].GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0, false, false,
             true);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    LoadWeights(b2[0], slabBank[2 * kGroupBytes], n0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);

    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
    CopyL0CToUbI32(dotSlot[0 * gStride], c[0], batch);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    LoadWeights(b2[kWeightTile], slabBank[3 * kGroupBytes], n0);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);

    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
    mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c[0].GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a2Addr2),
             reinterpret_cast<__cb__ void*>(b2[0].GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0, false, false, true);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);

    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
    CopyL0CToUbI32(dotSlot[1 * gStride], c[kDotTile], batch);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);

    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID3);
    mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c[kDotTile].GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a2Addr3),
             reinterpret_cast<__cb__ void*>(b2[kWeightTile].GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0, false, false,
             true);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);

    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
    CopyL0CToUbI32(dotSlot[2 * gStride], c[0], batch);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
    CopyL0CToUbI32(dotSlot[3 * gStride], c[kDotTile], batch);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
}

__aicore__ inline void FoldIssuedPanelB(GlobalTensor<half> output, LocalTensor<float> tokens,
                                        LocalTensor<float> downSums, LocalTensor<int32_t> dotSlot,
                                        LocalTensor<half> factorsB, LocalTensor<half> result,
                                        const DataCopyParams& outputCopy, uint32_t row, uint32_t batch, uint32_t n0,
                                        bool downResultPending, LocalTensor<float> accumL1,
                                        LocalTensor<float> accumRingUb, LocalTensor<float> routeWeightsUb,
                                        const uint8_t* routeToken, const float* routeWeight, uint32_t combineTokens,
                                        bool combineFast)
{
    const uint32_t panelIdx = n0 / kTileN;
    const uint32_t slot = panelIdx & 1U;
    if (panelIdx == 0U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7); // downFactorsB ready
    }
    WaitEv67<PIPE_FIX, PIPE_V>(slot);
    if (combineFast) {
        const uint32_t accSlot = panelIdx & 3U;
        auto accumSlotUb = accumRingUb[accSlot * kAccumSlotElements];
        WaitEv47<PIPE_MTE1, PIPE_V>(accSlot);
        FoldPhaseB4GAndAccumF32(accumSlotUb, downSums, dotSlot, factorsB, tokens, routeWeightsUb, row, batch, n0);
        if (panelIdx + kFoldSlots < kPanels) {
            SetEv67<PIPE_V, PIPE_FIX>(slot);
        }
        SetEv47<PIPE_V, PIPE_MTE3>(accSlot);
        WaitEv47<PIPE_V, PIPE_MTE3>(accSlot);
        StoreAccumPanel(accumL1, accumSlotUb, routeToken, row, batch, n0);
        if (panelIdx + kAccumSlots < kPanels) {
            SetEv47<PIPE_MTE3, PIPE_MTE1>(accSlot);
        }
    } else if (combineTokens == 0U) {
        auto slotResult = result[slot * kResultSlotElements];
        if (downResultPending || panelIdx >= kFoldSlots) {
            WaitEv67<PIPE_MTE3, PIPE_V>(slot);
        }
        FoldPhaseB4G(slotResult, downSums, dotSlot, factorsB, tokens, batch, n0);
        if (panelIdx + kFoldSlots < kPanels) {
            SetEv67<PIPE_V, PIPE_FIX>(slot);
        }
        SyncPipe<PIPE_V, PIPE_MTE3>();
        AscendC::DataCopy(output[uint64_t(row) * kOutput + n0], slotResult, outputCopy);
        SetEv67<PIPE_MTE3, PIPE_V>(slot);
    } else {
        auto slotResult = result[slot * kResultSlotElements];
        FoldPhaseB4G(slotResult, downSums, dotSlot, factorsB, tokens, batch, n0);
        if (panelIdx + kFoldSlots < kPanels) {
            SetEv67<PIPE_V, PIPE_FIX>(slot);
        }
        set_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID4);
        for (uint32_t b = 0U; b < batch; ++b) {
            const uint32_t tok = static_cast<uint32_t>(routeToken[row + b]);
            if (tok >= combineTokens)
                continue;
            const float prob = routeWeight[row + b];
            AscendC::DataCopy(accumRingUb, accumL1[tok * kOutput + n0], kTileN);
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);
            AccumPanelF32(accumRingUb, slotResult[b * kTileN], prob);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
            AscendC::DataCopy(accumL1[tok * kOutput + n0], accumRingUb, kTileN);
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID4);
        }
    }
}

template <bool GateIsW4>
__aicore__ inline void Project(GlobalTensor<half> output, LocalTensor<float> tokens, LocalTensor<int8_t> a1,
                               LocalTensor<int8_t> a2, LocalTensor<int8_t> downBank, LocalTensor<int8_t> b2,
                               LocalTensor<int32_t> c, LocalTensor<int32_t> ubPool, uint32_t row, uint32_t expert,
                               uint32_t batch, GlobalTensor<int8_t> gateWLo, GlobalTensor<int8_t> gateWHi,
                               LocalTensor<int8_t> gateBank, uint32_t nextExpert, bool hasNext,
                               GlobalTensor<int8_t> activation, GlobalTensor<half> gateFactors,
                               LocalTensor<int8_t> gateA1, GlobalTensor<half> downFactors, uint32_t nextRow,
                               uint32_t nextBatch, bool downResultPending, LocalTensor<float> accumL1,
                               LocalTensor<float> routeWeightsUb, const uint8_t* routeToken, const float* routeWeight,
                               uint32_t combineTokens)
{
    using namespace AscendC;
    // Down UB layout (ubPool is 124 KiB = 31,744 int32):
    //   [0    .. 16K): accumRingUb (float[4096]; non-combine uses first 4 KiB as result half[2048])
    //   [16K  .. 24K): nextGateScales (half[4096] == Gate groupScales[0]!)
    //   [24K  .. 56K): downSums (float[8192])
    //   [56K  .. 88K): downDots (2 slots x 4096 int32 = 32 KiB)
    //   [88K  .. 104K): downFactorsB (half[8192])
    //   [104K .. 120K): downFactorsA (half[8192] — already prefetched during Gate!)
    auto accumRingUb = ubPool.ReinterpretCast<float>();
    auto result = ubPool[30720].ReinterpretCast<half>(); // [120K..124K): disjoint from Gate sums!
    auto nextGateScales = ubPool[4096].ReinterpretCast<half>();
    auto downSums = ubPool[6144].ReinterpretCast<float>();
    auto downDots0 = ubPool[14336];
    auto downDots1 = ubPool[18432];
    auto downFactorsB = ubPool[22528].ReinterpretCast<half>();
    auto downFactorsA = ubPool[26624].ReinterpretCast<half>();

    LoadData2DParams loadA{};
    loadA.repeatTimes = kInput / 32; // 16
    loadA.srcStride = 1;
    const DataCopyParams outputCopy{static_cast<uint16_t>(batch), kTileN * sizeof(half) / 32, 0,
                                    (kOutput - kTileN) * sizeof(half) / 32};

    bool combineFast = (combineTokens > 0U);
    if (combineFast) {
        for (uint32_t b = 0U; b < batch; ++b) {
            const uint32_t tok = static_cast<uint32_t>(routeToken[row + b]);
            if (tok >= combineTokens) {
                combineFast = false;
                break;
            }
            for (uint32_t prev = 0U; prev < b; ++prev) {
                if (routeToken[row + prev] == routeToken[row + b]) {
                    combineFast = false;
                    break;
                }
            }
            if (!combineFast)
                break;
        }
    }

    // Wait for Gate PIPE_V (unpackDst1/groupScales) and PIPE_MTE3 before reusing [88K..104K) and [16K..24K) on MTE2!
    SyncPipe<PIPE_V, PIPE_MTE2>();
    SyncPipe<PIPE_MTE3, PIPE_MTE2>();
    // Issue Phase B downFactorsB (16 KiB) + nextExpert Gate prefetch (gateA1 + gateScales[0] + 3 Gate slabs)!
    // gateBank is physically disjoint from downBank, so ZERO L1 slot conflict!
    DataCopy(downFactorsB, downFactors[static_cast<uint64_t>(expert) * kGroups * kOutput + 4 * kOutput], 4 * kOutput);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    if (hasNext) {
        Nd2NzParams nextConvert{};
        nextConvert.ndNum = 1;
        nextConvert.nValue = static_cast<uint16_t>(nextBatch);
        nextConvert.dValue = 2048;
        nextConvert.srcDValue = 2048;
        nextConvert.dstNzC0Stride = 16;
        nextConvert.dstNzNStride = 1;
        DataCopy(gateA1, activation[static_cast<uint64_t>(nextRow) * 2048], nextConvert);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        if constexpr (GateIsW4) {
            gate_w3::PrefetchW4FirstTwo(gateBank, gateWLo, nextExpert);
        } else {
            gate_w3::PrefetchFirstFour(gateBank, gateWLo, gateWHi, nextExpert);
        }
        DataCopy(nextGateScales, gateFactors[static_cast<uint64_t>(nextExpert) * gate_w3::kGroups * gate_w3::kGateUp],
                 gate_w3::kScaleChunkGroups * gate_w3::kGateUp);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }

    // Load downA1 -> downA2
    LoadData(a2, a1, loadA);
    SyncPipe<PIPE_MTE1, PIPE_M>();

    // Wait for Down slab 0 (prefetched during Gate)
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

    // Phase A: panels 0..7 over groups 0..3 (slab 0)
    for (uint32_t p = 0U; p < kPanels; ++p) {
        const uint32_t slot = p & 1U;
        auto dotSlot = (slot == 0U) ? downDots0 : downDots1;
        if (p >= kFoldSlots) {
            WaitEv67<PIPE_V, PIPE_FIX>(slot);
        }
        ComputePanel4G(a2, 0U, downBank[0], b2, c, dotSlot, batch, p * kTileN);
        SetEv67<PIPE_FIX, PIPE_V>(slot);

        if (p > 0U) {
            const uint32_t prevP = p - 1U;
            const uint32_t prevSlot = prevP & 1U;
            auto prevDots = (prevSlot == 0U) ? downDots0 : downDots1;
            if (prevP == 0U) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6); // downFactorsA ready
            }
            WaitEv67<PIPE_FIX, PIPE_V>(prevSlot);
            FoldPhaseA4G(downSums, prevDots, downFactorsA, batch, prevP * kTileN);
            SetEv67<PIPE_V, PIPE_FIX>(prevSlot);
        }
    }
    WaitEv67<PIPE_FIX, PIPE_V>(1U);
    FoldPhaseA4G(downSums, downDots1, downFactorsA, batch, (kPanels - 1U) * kTileN);
    PipeBarrier<PIPE_V>();
    SetEv67<PIPE_V, PIPE_FIX>(1U);

    // Wait for Down slab 1 (prefetched during Gate)
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    if (combineFast) {
        PrefetchAccumPanel(accumRingUb[0], accumL1, routeToken, row, batch, 0U);
        SetEv47<PIPE_MTE1, PIPE_V>(0U);
    }

    // Phase B: panels 0..7 over groups 4..7 (slab 1)
    for (uint32_t p = 0U; p < kPanels; ++p) {
        const uint32_t slot = p & 1U;
        auto dotSlot = (slot == 0U) ? downDots0 : downDots1;
        WaitEv67<PIPE_V, PIPE_FIX>(slot);
        ComputePanel4G(a2, 4U, downBank[kSlabBytes], b2, c, dotSlot, batch, p * kTileN);
        SetEv67<PIPE_FIX, PIPE_V>(slot);

        if (combineFast && p + 1U < kPanels) {
            const uint32_t nextP = p + 1U;
            const uint32_t nextAccSlot = nextP & 3U;
            if (nextP >= kAccumSlots) {
                WaitEv47<PIPE_MTE3, PIPE_MTE1>(nextAccSlot);
            }
            PrefetchAccumPanel(accumRingUb[nextAccSlot * kAccumSlotElements], accumL1, routeToken, row, batch,
                               nextP * kTileN);
            SetEv47<PIPE_MTE1, PIPE_V>(nextAccSlot);
        }

        if (p > 0U) {
            const uint32_t prevP = p - 1U;
            const uint32_t prevSlot = prevP & 1U;
            auto prevDots = (prevSlot == 0U) ? downDots0 : downDots1;
            FoldIssuedPanelB(output, tokens, downSums, prevDots, downFactorsB, result, outputCopy, row, batch,
                             prevP * kTileN, downResultPending, accumL1, accumRingUb, routeWeightsUb, routeToken,
                             routeWeight, combineTokens, combineFast);
        }
    }
    FoldIssuedPanelB(output, tokens, downSums, downDots1, downFactorsB, result, outputCopy, row, batch,
                     (kPanels - 1U) * kTileN, downResultPending, accumL1, accumRingUb, routeWeightsUb, routeToken,
                     routeWeight, combineTokens, combineFast);

    if (hasNext) {
        SyncPipe<PIPE_V, PIPE_S>();
        if (combineTokens > 0U) {
            set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID4);
        }
    }
}

// --- W3_G64 Down projection helpers (TILING_KEY=2, W3W3_G64) ---
// Single-pass N=512 (32-fractal) continuous 32-step 4-deep staggered pipeline (half=0..3, g=0..7).
// Eliminates Phase A/B drain, halves MTE1/MTE3/VEC/SCALAR calls, and reuses gate_w3::UnpackHalfW3 + StoreHalfToL1.
constexpr uint32_t kW3HalfN = 512;                                   // 2 tiles of N=256 = 32 fractals
constexpr uint32_t kW3Halves = kOutput / kW3HalfN;                   // 4
constexpr uint32_t kW3Lo2GroupBytes = (kOutput / kFractalN) * 256U;  // 32,768 B (32 KiB)
constexpr uint32_t kW3Hi1GroupBytes = (kOutput / kFractalN) * 128U;  // 16,384 B (16 KiB)
constexpr uint32_t kW3Lo2SlabBytes = kSlabGroups * kW3Lo2GroupBytes; // 131,072 B (128 KiB)
constexpr uint32_t kW3HalfLo2Bytes = (kW3HalfN / kFractalN) * 256U;  // 8,192 B (8 KiB)
constexpr uint32_t kW3HalfHi1Bytes = (kW3HalfN / kFractalN) * 128U;  // 4,096 B (4 KiB)
constexpr uint32_t kW3HalfS4Bytes = (kW3HalfN / kFractalN) * 512U;   // 16,384 B (16 KiB)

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

__aicore__ inline void CopyDownHalfFromL1(LocalTensor<uint8_t> dstLo2, LocalTensor<uint8_t> dstHi1,
                                          LocalTensor<int8_t> downBank, uint32_t g, uint32_t halfIdx)
{
    const uint32_t slabBase = (g >> 2) * gate_w3::kW3DownSlabBytes; // 0 for g=0..3, 192 KiB for g=4..7
    const uint32_t gInSlab = g & 3U;
    const uint32_t loOff = slabBase + gInSlab * kW3Lo2GroupBytes + halfIdx * kW3HalfLo2Bytes;
    const uint32_t hiOff = slabBase + kW3Lo2SlabBytes + gInSlab * kW3Hi1GroupBytes + halfIdx * kW3HalfHi1Bytes;
    const DataCopyParams kGather{32, 4, 4, 0};
    AscendC::DataCopy(dstLo2[0], downBank[loOff].ReinterpretCast<uint8_t>(), kGather);
    AscendC::DataCopy(dstLo2[4096], downBank[loOff + 128U].ReinterpretCast<uint8_t>(), kGather);
    AscendC::DataCopy(dstHi1, downBank[hiOff].ReinterpretCast<uint8_t>(), kW3HalfHi1Bytes);
}

__aicore__ inline void AccumDownHalf(LocalTensor<float> halfSums, LocalTensor<int32_t> dotHalf,
                                     LocalTensor<half> factorRow, uint32_t batch, uint32_t halfBase, bool initZero)
{
    auto* sums = reinterpret_cast<__ubuf__ float*>(halfSums.GetPhyAddr());
    auto* dots = reinterpret_cast<__ubuf__ int32_t*>(dotHalf.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ half*>(factorRow.GetPhyAddr()) + halfBase;
    const auto rows = static_cast<uint16_t>(batch);
    constexpr uint16_t lanes = 64;
    constexpr auto post = MicroAPI::PostLiteral::POST_MODE_UPDATE;
    if (rows == 1U) {
        auto* dst = sums;
        auto* src = dots;
        auto* sc = scales;
        if (initZero) {
            __VEC_SCOPE__
            {
                auto all = MicroAPI::CreateMask<float>();
                for (uint16_t c = 0U; c < kW3HalfN; c += 2U * lanes) {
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
                for (uint16_t c = 0U; c < kW3HalfN; c += 2U * lanes) {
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
    if (initZero) {
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t tile = 0U; tile < 2U; ++tile) {
                for (uint16_t col = 0U; col < kTileN; col += lanes) {
                    const uint16_t localN = tile * kTileN + col;
                    MicroAPI::RegTensor<half> scH;
                    MicroAPI::RegTensor<float> scF;
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH, scales + localN);
                    MicroAPI::Cast<float, half, kHalfToFloat>(scF, scH, all);
                    for (uint16_t row = 0U; row < rows; ++row) {
                        MicroAPI::RegTensor<int32_t> dot;
                        MicroAPI::RegTensor<float> val;
                        MicroAPI::DataCopy(dot, dots + (tile * rows + row) * kTileN + col);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(val, dot, all);
                        MicroAPI::Mul(val, val, scF, all);
                        MicroAPI::DataCopy(sums + static_cast<uint32_t>(row) * kW3HalfN + localN, val, all);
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
                    const uint16_t localN = tile * kTileN + col;
                    MicroAPI::RegTensor<half> scH;
                    MicroAPI::RegTensor<float> scF;
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH, scales + localN);
                    MicroAPI::Cast<float, half, kHalfToFloat>(scF, scH, all);
                    for (uint16_t row = 0U; row < rows; ++row) {
                        const uint32_t pos = static_cast<uint32_t>(row) * kW3HalfN + localN;
                        MicroAPI::RegTensor<int32_t> dot;
                        MicroAPI::RegTensor<float> sum, val;
                        MicroAPI::DataCopy(sum, sums + pos);
                        MicroAPI::DataCopy(dot, dots + (tile * rows + row) * kTileN + col);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(val, dot, all);
                        MicroAPI::Mul(val, val, scF, all);
                        MicroAPI::Add(sum, sum, val, all);
                        MicroAPI::DataCopy(sums + pos, sum, all);
                    }
                }
            }
        }
    }
}

__aicore__ inline void FinishDownHalf(LocalTensor<half> halfOut, LocalTensor<float> halfSums,
                                      LocalTensor<int32_t> dotHalf, LocalTensor<half> factorHalf,
                                      LocalTensor<float> tokenScales, uint32_t batch)
{
    auto* dst = reinterpret_cast<__ubuf__ half*>(halfOut.GetPhyAddr());
    auto* sums = reinterpret_cast<__ubuf__ float*>(halfSums.GetPhyAddr());
    auto* dots = reinterpret_cast<__ubuf__ int32_t*>(dotHalf.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ half*>(factorHalf.GetPhyAddr());
    auto* tokens = reinterpret_cast<__ubuf__ float*>(tokenScales.GetPhyAddr());
    const auto rows = static_cast<uint16_t>(batch);
    constexpr uint16_t lanes = 64;
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        for (uint16_t row = 0U; row < rows; ++row) {
            MicroAPI::RegTensor<float> token;
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens + row * 8);
            for (uint16_t tile = 0U; tile < 2U; ++tile) {
                for (uint16_t col = 0U; col < kTileN; col += lanes) {
                    const uint16_t localN = tile * kTileN + col;
                    MicroAPI::RegTensor<int32_t> dot;
                    MicroAPI::RegTensor<half> scH, y;
                    MicroAPI::RegTensor<float> sum, val, scF;
                    MicroAPI::DataCopy(sum, sums + static_cast<uint32_t>(row) * kW3HalfN + localN);
                    MicroAPI::DataCopy(dot, dots + (tile * rows + row) * kTileN + col);
                    MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH, scales + localN);
                    MicroAPI::Cast<float, int32_t, kDotToFloat>(val, dot, all);
                    MicroAPI::Cast<float, half, kHalfToFloat>(scF, scH, all);
                    MicroAPI::Mul(val, val, scF, all);
                    MicroAPI::Add(sum, sum, val, all);
                    MicroAPI::Mul(sum, sum, token, all);
                    MicroAPI::Cast<half, float, kToHalf>(y, sum, all);
                    MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
                        dst + static_cast<uint32_t>(row) * kW3HalfN + localN, y, all);
                }
            }
        }
    }
}

__aicore__ inline void FinishDownHalfTileAndAccumF32Inline(LocalTensor<float> accTensor, LocalTensor<float> halfSums,
                                                           LocalTensor<int32_t> dotTile, LocalTensor<half> factorTile,
                                                           LocalTensor<float> tokenScales,
                                                           LocalTensor<float> routeWeightsUb, uint32_t rowBase,
                                                           uint32_t batch, uint32_t tileColOff)
{
    auto* acc = reinterpret_cast<__ubuf__ float*>(accTensor.GetPhyAddr());
    auto* sums = reinterpret_cast<__ubuf__ float*>(halfSums.GetPhyAddr());
    auto* dots = reinterpret_cast<__ubuf__ int32_t*>(dotTile.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ half*>(factorTile.GetPhyAddr());
    auto* tokens = reinterpret_cast<__ubuf__ float*>(tokenScales.GetPhyAddr());
    auto* probs = reinterpret_cast<__ubuf__ float*>(routeWeightsUb.GetPhyAddr()) + rowBase;
    const auto rows = static_cast<uint16_t>(batch);
    constexpr uint16_t lanes = 64;
    constexpr auto post = MicroAPI::PostLiteral::POST_MODE_UPDATE;
    if (rows == 1U) {
        auto* sPtr = sums + tileColOff;
        auto* dPtr = dots;
        auto* scPtr = scales;
        auto* aRd = acc;
        auto* aWr = acc;
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            MicroAPI::RegTensor<float> token, prob;
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens);
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(prob, probs);
            for (uint16_t col = 0U; col < kTileN; col += lanes) {
                MicroAPI::RegTensor<int32_t> dot;
                MicroAPI::RegTensor<half> scH, y;
                MicroAPI::RegTensor<float> sum, val, scF, cur;
                MicroAPI::LoadAlign<float, post, MicroAPI::LoadDist::DIST_NORM>(sum, sPtr, lanes);
                MicroAPI::LoadAlign<int32_t, post, MicroAPI::LoadDist::DIST_NORM>(dot, dPtr, lanes);
                MicroAPI::LoadAlign<half, post, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH, scPtr, lanes);
                MicroAPI::LoadAlign<float, post, MicroAPI::LoadDist::DIST_NORM>(cur, aRd, lanes);
                MicroAPI::Cast<float, int32_t, kDotToFloat>(val, dot, all);
                MicroAPI::Cast<float, half, kHalfToFloat>(scF, scH, all);
                MicroAPI::Mul(val, val, scF, all);
                MicroAPI::Add(sum, sum, val, all);
                MicroAPI::Mul(sum, sum, token, all);
                MicroAPI::Cast<half, float, kToHalf>(y, sum, all);
                MicroAPI::Cast<float, half, kHalfToFloat>(val, y, all);
                MicroAPI::Mul(val, val, prob, all);
                MicroAPI::Add(cur, cur, val, all);
                MicroAPI::StoreAlign<float, post>(aWr, cur, lanes, all);
            }
        }
        return;
    }
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        for (uint16_t row = 0U; row < rows; ++row) {
            MicroAPI::RegTensor<float> token, prob;
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens + row * 8);
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(prob, probs + row);
            for (uint16_t col = 0U; col < kTileN; col += lanes) {
                MicroAPI::RegTensor<int32_t> dot;
                MicroAPI::RegTensor<half> scH, y;
                MicroAPI::RegTensor<float> sum, val, scF, cur;
                MicroAPI::DataCopy(sum, sums + static_cast<uint32_t>(row) * kW3HalfN + tileColOff + col);
                MicroAPI::DataCopy(dot, dots + row * kTileN + col);
                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH, scales + col);
                MicroAPI::Cast<float, int32_t, kDotToFloat>(val, dot, all);
                MicroAPI::Cast<float, half, kHalfToFloat>(scF, scH, all);
                MicroAPI::Mul(val, val, scF, all);
                MicroAPI::Add(sum, sum, val, all);
                MicroAPI::Mul(sum, sum, token, all);
                MicroAPI::Cast<half, float, kToHalf>(y, sum, all);
                MicroAPI::Cast<float, half, kHalfToFloat>(val, y, all);
                MicroAPI::DataCopy(cur, acc + row * kTileN + col);
                MicroAPI::Mul(val, val, prob, all);
                MicroAPI::Add(cur, cur, val, all);
                MicroAPI::DataCopy(acc + row * kTileN + col, cur, all);
            }
        }
    }
}

__aicore__ inline void FinishDownHalfTile(LocalTensor<half> tileOut, LocalTensor<float> halfSums,
                                          LocalTensor<int32_t> dotTile, LocalTensor<half> factorTile,
                                          LocalTensor<float> tokenScales, uint32_t batch, uint32_t tileIdx)
{
    auto* dst = reinterpret_cast<__ubuf__ half*>(tileOut.GetPhyAddr());
    auto* sums = reinterpret_cast<__ubuf__ float*>(halfSums.GetPhyAddr());
    auto* dots = reinterpret_cast<__ubuf__ int32_t*>(dotTile.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ half*>(factorTile.GetPhyAddr());
    auto* tokens = reinterpret_cast<__ubuf__ float*>(tokenScales.GetPhyAddr());
    const auto rows = static_cast<uint16_t>(batch);
    const uint16_t tileColOff = static_cast<uint16_t>(tileIdx * kTileN);
    constexpr uint16_t lanes = 64;
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        for (uint16_t row = 0U; row < rows; ++row) {
            MicroAPI::RegTensor<float> token;
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens + row * 8);
            for (uint16_t col = 0U; col < kTileN; col += lanes) {
                MicroAPI::RegTensor<int32_t> dot;
                MicroAPI::RegTensor<half> scH, y;
                MicroAPI::RegTensor<float> sum, val, scF;
                MicroAPI::DataCopy(sum, sums + static_cast<uint32_t>(row) * kW3HalfN + tileColOff + col);
                MicroAPI::DataCopy(dot, dots + row * kTileN + col);
                MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(scH, scales + col);
                MicroAPI::Cast<float, int32_t, kDotToFloat>(val, dot, all);
                MicroAPI::Cast<float, half, kHalfToFloat>(scF, scH, all);
                MicroAPI::Mul(val, val, scF, all);
                MicroAPI::Add(sum, sum, val, all);
                MicroAPI::Mul(sum, sum, token, all);
                MicroAPI::Cast<half, float, kToHalf>(y, sum, all);
                MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(dst + row * kTileN + col, y, all);
            }
        }
    }
}

__aicore__ inline void ProjectW3(GlobalTensor<half> output, LocalTensor<float> tokens, LocalTensor<int8_t> a1,
                                 LocalTensor<int8_t> a2, LocalTensor<int8_t> downBank, LocalTensor<int8_t> s4L1Ring,
                                 LocalTensor<int8_t> b2, LocalTensor<int32_t> c, LocalTensor<int32_t> ubPool,
                                 uint32_t row, uint32_t expert, uint32_t batch, GlobalTensor<int8_t> gateWLo,
                                 GlobalTensor<int8_t> gateWHi, LocalTensor<int8_t> gateBank, uint32_t nextExpert,
                                 bool hasNext, GlobalTensor<int8_t> activation, GlobalTensor<half> gateFactors,
                                 LocalTensor<int8_t> gateA1, GlobalTensor<half> downFactorsGm, uint32_t nextRow,
                                 uint32_t nextBatch, bool downResultPending, LocalTensor<float> accumL1,
                                 LocalTensor<float> routeWeightsUb, const uint8_t* routeToken, const float* routeWeight,
                                 uint32_t combineTokens)
{
    using namespace AscendC;
    // Disjoint 124 KiB UB layout for single-pass N=512 W3 Down (32 continuous steps, zero Phase A/B drain):
    //   [0    .. 8K):  halfSums (4 rows x 512 float = 8 KiB)
    //   [8K   .. 16K): downDots0 (2 tiles x 4 rows x 256 int32 = 8 KiB)
    //   [16K  .. 24K): nextGateScales (half[4096], matches Gate groupScales[0])
    //   [24K  .. 32K): downDots1 (8 KiB)
    //   [32K  .. 44K): unpackSrc0 (8K lo2 + 4K hi1 = 12 KiB)
    //   [44K  .. 56K): unpackSrc1 (12 KiB)
    //   [56K  .. 72K): unpackDst0 (32 fractals x 512B = 16 KiB)
    //   [72K  .. 88K): unpackDst1 (16 KiB)
    //   [88K  .. 104K): downFactorsB (4 x 2048 half = 16 KiB, prefetched at entry!)
    //   [104K .. 120K): downFactorsA (4 x 2048 half = 16 KiB, prefetched in Gate!)
    //   [120K .. 124K): result (2 x 2 KiB; combine mode uses [122K..123K) as accumTmp float[256])
    auto halfSums = ubPool.ReinterpretCast<float>();
    auto downDots0 = ubPool[2048];
    auto nextGateScales = ubPool[4096].ReinterpretCast<half>();
    auto downDots1 = ubPool[6144];
    auto unpackSrc0 = ubPool[8192].ReinterpretCast<uint8_t>();
    auto unpackSrc1 = ubPool[11264].ReinterpretCast<uint8_t>();
    auto unpackDst0 = ubPool[14336].ReinterpretCast<uint8_t>();
    auto unpackDst1 = ubPool[18432].ReinterpretCast<uint8_t>();
    auto downFactorsB = ubPool[22528].ReinterpretCast<half>();
    auto downFactorsA = ubPool[26624].ReinterpretCast<half>();
    auto result = ubPool[30720].ReinterpretCast<half>();
    auto accumPanel = ubPool[30720].ReinterpretCast<float>();
    auto accumTmp = ubPool[31232].ReinterpretCast<float>();

    LoadData2DParams loadA{};
    loadA.repeatTimes = kInput / 32; // 16
    loadA.srcStride = 1;
    LoadData2DParams loadB{};
    loadB.repeatTimes = kTileN / kFractalN; // 16 fractals = 8 KiB
    loadB.srcStride = 1;
    const uint32_t tileSize = batch * kTileN;
    const DataCopyParams outputHalfCopy{static_cast<uint16_t>(batch), kW3HalfN * sizeof(half) / 32, 0,
                                        (kOutput - kW3HalfN) * sizeof(half) / 32};

    bool combineFast = (combineTokens > 0U);
    if (combineFast) {
        for (uint32_t b = 0U; b < batch; ++b) {
            const uint32_t tok = static_cast<uint32_t>(routeToken[row + b]);
            if (tok >= combineTokens) {
                combineFast = false;
                break;
            }
            for (uint32_t prev = 0U; prev < b; ++prev) {
                if (routeToken[row + prev] == routeToken[row + b]) {
                    combineFast = false;
                    break;
                }
            }
            if (!combineFast)
                break;
        }
    }

    SyncPipe<PIPE_V, PIPE_MTE2>();
    SyncPipe<PIPE_MTE3, PIPE_MTE2>();

    // Prefetch downFactorsB (16 KiB) + nextExpert Gate weights/scales concurrently with Down!
    DataCopy(downFactorsB, downFactorsGm[uint64_t(expert) * kGroups * kOutput + 4 * kOutput], 4 * kOutput);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    if (hasNext) {
        Nd2NzParams nextConvert{};
        nextConvert.ndNum = 1;
        nextConvert.nValue = static_cast<uint16_t>(nextBatch);
        nextConvert.dValue = 2048;
        nextConvert.srcDValue = 2048;
        nextConvert.dstNzC0Stride = 16;
        nextConvert.dstNzNStride = 1;
        DataCopy(gateA1, activation[uint64_t(nextRow) * 2048], nextConvert);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        gate_w3::PrefetchFirstFour(gateBank, gateWLo, gateWHi, nextExpert);
        DataCopy(nextGateScales, gateFactors[uint64_t(nextExpert) * gate_w3::kGroups * gate_w3::kGateUp],
                 gate_w3::kScaleChunkGroups * gate_w3::kGateUp);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    }

    LoadData(a2, a1, loadA);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    // Wait for Down slab 0 (groups 0..3) before prologue copies s=0,1,2 (all in slab 0).
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

    // 4-deep staggered prologue: fills s4L1Ring[0] (s=0), unpackDst[1] (s=1), unpackSrc[0] (s=2)
    CopyDownHalfFromL1(unpackSrc0, unpackSrc0[kW3HalfLo2Bytes], downBank, 0U, 0U);
    SetEv67<PIPE_MTE1, PIPE_V>(0U);
    CopyDownHalfFromL1(unpackSrc1, unpackSrc1[kW3HalfLo2Bytes], downBank, 1U, 0U);
    SetEv67<PIPE_MTE1, PIPE_V>(1U);

    WaitEv67<PIPE_MTE1, PIPE_V>(0U);
    gate_w3::UnpackStreamW3<true>(unpackDst0, unpackSrc0, unpackSrc0[kW3HalfLo2Bytes]);
    SetEv45<PIPE_V, PIPE_MTE1>(0U);
    SetEv67<PIPE_V, PIPE_MTE3>(0U);

    WaitEv67<PIPE_V, PIPE_MTE3>(0U);
    gate_w3::StoreHalfToL1(s4L1Ring[0], unpackDst0);
    gate_w3::SetEv47<PIPE_MTE3, PIPE_MTE1>(0U);
    SetEv45<PIPE_MTE3, PIPE_V>(0U);

    WaitEv67<PIPE_MTE1, PIPE_V>(1U);
    gate_w3::UnpackStreamW3<true>(unpackDst1, unpackSrc1, unpackSrc1[kW3HalfLo2Bytes]);
    SetEv45<PIPE_V, PIPE_MTE1>(1U);
    SetEv67<PIPE_V, PIPE_MTE3>(1U);

    WaitEv45<PIPE_V, PIPE_MTE1>(0U);
    CopyDownHalfFromL1(unpackSrc0, unpackSrc0[kW3HalfLo2Bytes], downBank, 2U, 0U);
    SetEv67<PIPE_MTE1, PIPE_V>(0U);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    constexpr uint32_t kTotalSteps = kW3Halves * kGroups; // 4 halves x 8 groups = 32 steps
    for (uint32_t step = 0U; step < kTotalSteps; ++step) {
        const uint32_t cur = step & 1U;
        const uint32_t nxt = cur ^ 1U;
        const uint32_t s4CurIdx = step & 3U;
        const uint32_t s4NxtIdx = (step + 1U) & 3U;
        const uint32_t t0 = cur * 2U;
        const uint32_t t1 = t0 + 1U;
        const uint32_t halfIdx = step >> 3;
        const uint32_t g = step & 7U;
        const uint32_t halfBase = halfIdx * kW3HalfN;

        auto s4Cur = s4L1Ring[s4CurIdx * kW3HalfS4Bytes];
        auto dotCur = (cur == 0U) ? downDots0 : downDots1;
        const auto a2Addr = a2.GetPhyAddr() + g * kGroupK * kCubeM;

        // 1. MTE3 StoreHalfToL1 for `step + 1` into 4-slot s4L1Ring
        if (step + 1U < kTotalSteps) {
            if (step >= 3U) {
                gate_w3::WaitEv47<PIPE_MTE1, PIPE_MTE3>(s4NxtIdx);
            }
            WaitEv67<PIPE_V, PIPE_MTE3>(nxt);
            gate_w3::StoreHalfToL1(s4L1Ring[s4NxtIdx * kW3HalfS4Bytes], (nxt == 0U) ? unpackDst0 : unpackDst1);
            gate_w3::SetEv47<PIPE_MTE3, PIPE_MTE1>(s4NxtIdx);
            if (step + 3U < kTotalSteps) {
                SetEv45<PIPE_MTE3, PIPE_V>(nxt);
            }
        }

        // 2. MTE1 LoadData + Cube mad_s8s4 (2 tiles of N=256) into 4-slot L0B / 4-slot L0C
        gate_w3::WaitEv47<PIPE_MTE3, PIPE_MTE1>(s4CurIdx);
        if (step >= 2U) {
            gate_w3::WaitEv47<PIPE_M, PIPE_MTE1>(t0);
        }
        LoadData(b2[t0 * kWeightTile], s4Cur[0], loadB);
        gate_w3::SetEv47<PIPE_MTE1, PIPE_M>(t0);
        if (step >= 2U) {
            gate_w3::WaitEv47<PIPE_M, PIPE_MTE1>(t1);
        }
        LoadData(b2[t1 * kWeightTile], s4Cur[kWeightTile], loadB);
        gate_w3::SetEv47<PIPE_MTE1, PIPE_M>(t1);
        if (step + 4U < kTotalSteps) {
            gate_w3::SetEv47<PIPE_MTE1, PIPE_MTE3>(s4CurIdx);
        }

        if (step >= 2U) {
            gate_w3::WaitEv47<PIPE_FIX, PIPE_M>(t0);
        }
        gate_w3::WaitEv47<PIPE_MTE1, PIPE_M>(t0);
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c[t0 * kDotTile].GetPhyAddr()),
                 reinterpret_cast<__ca__ int8_t*>(a2Addr),
                 reinterpret_cast<__cb__ void*>(b2[t0 * kWeightTile].GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0,
                 false, false, true);
        gate_w3::SetEv47<PIPE_M, PIPE_FIX>(t0);
        gate_w3::SetEv47<PIPE_M, PIPE_MTE1>(t0);

        if (step >= 2U) {
            gate_w3::WaitEv47<PIPE_FIX, PIPE_M>(t1);
        }
        gate_w3::WaitEv47<PIPE_MTE1, PIPE_M>(t1);
        mad_s8s4(reinterpret_cast<__cc__ int32_t*>(c[t1 * kDotTile].GetPhyAddr()),
                 reinterpret_cast<__ca__ int8_t*>(a2Addr),
                 reinterpret_cast<__cb__ void*>(b2[t1 * kWeightTile].GetPhyAddr()), 0, kCubeM, kGroupK, kTileN, 0,
                 false, false, true);
        gate_w3::SetEv47<PIPE_M, PIPE_FIX>(t1);
        gate_w3::SetEv47<PIPE_M, PIPE_MTE1>(t1);

        // 3. VEC UnpackHalfW3 for `step + 2`
        if (step + 2U < kTotalSteps) {
            auto srcP2 = (cur == 0U) ? unpackSrc0 : unpackSrc1;
            auto dstP2 = (cur == 0U) ? unpackDst0 : unpackDst1;
            WaitEv45<PIPE_MTE3, PIPE_V>(cur);
            WaitEv67<PIPE_MTE1, PIPE_V>(cur);
            gate_w3::UnpackStreamW3<true>(dstP2, srcP2, srcP2[kW3HalfLo2Bytes]);
            if (step + 4U < kTotalSteps) {
                SetEv45<PIPE_V, PIPE_MTE1>(cur);
            }
            SetEv67<PIPE_V, PIPE_MTE3>(cur);
        }

        // 4. MTE1 CopyDownHalfFromL1 for `step + 3` + early g==5 accumL1 prefetch for combineFast!
        if (step + 3U < kTotalSteps) {
            const uint32_t s3 = step + 3U;
            auto srcP3 = (nxt == 0U) ? unpackSrc0 : unpackSrc1;
            if (s3 == 4U) {
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7); // Down slab 1 (groups 4..7) ready!
            }
            WaitEv45<PIPE_V, PIPE_MTE1>(nxt);
            CopyDownHalfFromL1(srcP3, srcP3[kW3HalfLo2Bytes], downBank, s3 & 7U, s3 >> 3);
            SetEv67<PIPE_MTE1, PIPE_V>(nxt);
        }
        if (combineFast && (g == 5U)) {
            if (batch <= 2U) {
                if (halfIdx > 0U) {
                    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
                }
                PrefetchAccumPanel(accumPanel, accumL1, routeToken, row, batch, halfBase);
                PrefetchAccumPanel(accumTmp, accumL1, routeToken, row, batch, halfBase + kTileN);
                set_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
            } else {
                PrefetchAccumPanel(accumPanel, accumL1, routeToken, row, batch, halfBase);
                set_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
            }
        }

        // 5. FIX CopyL0CToUbI32 for `step` (2 tiles)
        if (step >= 2U) {
            WaitEv01<PIPE_V, PIPE_FIX>(cur);
        }
        gate_w3::WaitEv47<PIPE_M, PIPE_FIX>(t0);
        CopyL0CToUbI32(dotCur[0], c[t0 * kDotTile], batch);
        if (step + 2U < kTotalSteps) {
            gate_w3::SetEv47<PIPE_FIX, PIPE_M>(t0);
        }
        gate_w3::WaitEv47<PIPE_M, PIPE_FIX>(t1);
        CopyL0CToUbI32(dotCur[tileSize], c[t1 * kDotTile], batch);
        if (step + 2U < kTotalSteps) {
            gate_w3::SetEv47<PIPE_FIX, PIPE_M>(t1);
        }
        SetEv01<PIPE_FIX, PIPE_V>(cur);

        // 6. VEC Accumulate / Finish for `step`
        if (step == 0U) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6); // downFactorsA ready
        } else if (step == 4U) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7); // downFactorsB ready
        }
        WaitEv01<PIPE_FIX, PIPE_V>(cur);
        auto factorRow = (g < 4U) ? downFactorsA[g * kOutput] : downFactorsB[(g - 4U) * kOutput];
        if (g < 7U) {
            AccumDownHalf(halfSums, dotCur, factorRow, batch, halfBase, g == 0U);
            AscendC::PipeBarrier<PIPE_V>();
        } else {
            // Final group g=7 of halfIdx: single 512-col DMA (non-combine) or fused VF combineFast!
            if (combineTokens == 0U) {
                if (downResultPending && halfIdx == 0U) {
                    WaitEv67<PIPE_MTE3, PIPE_V>(0U);
                    WaitEv67<PIPE_MTE3, PIPE_V>(1U);
                } else if (halfIdx > 0U) {
                    WaitEv67<PIPE_MTE3, PIPE_V>(0U);
                }
                FinishDownHalf(result, halfSums, dotCur, factorRow[halfBase], tokens, batch);
                SyncPipe<PIPE_V, PIPE_MTE3>();
                DataCopy(output[static_cast<uint64_t>(row) * kOutput + halfBase], result, outputHalfCopy);
                SetEv67<PIPE_MTE3, PIPE_V>(0U);
                if (halfIdx == (kW3Halves - 1U)) {
                    SetEv67<PIPE_MTE3, PIPE_V>(1U);
                }
            } else if (combineFast) {
                if (batch <= 2U) {
                    wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
                    FinishDownHalfTileAndAccumF32Inline(accumPanel, halfSums, dotCur[0], factorRow[halfBase], tokens,
                                                        routeWeightsUb, row, batch, 0U);
                    FinishDownHalfTileAndAccumF32Inline(accumTmp, halfSums, dotCur[tileSize],
                                                        factorRow[halfBase + kTileN], tokens, routeWeightsUb, row,
                                                        batch, kTileN);
                    SyncPipe<PIPE_V, PIPE_MTE3>();
                    StoreAccumPanel(accumL1, accumPanel, routeToken, row, batch, halfBase);
                    StoreAccumPanel(accumL1, accumTmp, routeToken, row, batch, halfBase + kTileN);
                    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
                } else {
                    wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
                    FinishDownHalfTileAndAccumF32Inline(accumPanel, halfSums, dotCur[0], factorRow[halfBase], tokens,
                                                        routeWeightsUb, row, batch, 0U);
                    SyncPipe<PIPE_V, PIPE_MTE3>();
                    StoreAccumPanel(accumL1, accumPanel, routeToken, row, batch, halfBase);
                    SyncPipe<PIPE_MTE3, PIPE_MTE1>();
                    const uint32_t n1 = halfBase + kTileN;
                    PrefetchAccumPanel(accumPanel, accumL1, routeToken, row, batch, n1);
                    SyncPipe<PIPE_MTE1, PIPE_V>();
                    FinishDownHalfTileAndAccumF32Inline(accumPanel, halfSums, dotCur[tileSize], factorRow[n1], tokens,
                                                        routeWeightsUb, row, batch, kTileN);
                    SyncPipe<PIPE_V, PIPE_MTE3>();
                    StoreAccumPanel(accumL1, accumPanel, routeToken, row, batch, n1);
                    SyncPipe<PIPE_MTE3, PIPE_MTE1>();
                }
            } else {
                for (uint32_t t = 0U; t < 2U; ++t) {
                    const uint32_t n0 = halfBase + t * kTileN;
                    FinishDownHalfTile(result, halfSums, dotCur[t * tileSize], factorRow[n0], tokens, batch, t);
                    SyncPipe<PIPE_V, PIPE_MTE1>();
                    for (uint32_t b = 0U; b < batch; ++b) {
                        const uint32_t tok = static_cast<uint32_t>(routeToken[row + b]);
                        if (tok >= combineTokens)
                            continue;
                        const float prob = routeWeight[row + b];
                        DataCopy(accumTmp, accumL1[tok * kOutput + n0], kTileN);
                        SyncPipe<PIPE_MTE1, PIPE_V>();
                        AccumPanelF32(accumTmp, result[b * kTileN], prob);
                        SyncPipe<PIPE_V, PIPE_MTE3>();
                        DataCopy(accumL1[tok * kOutput + n0], accumTmp, kTileN);
                        SyncPipe<PIPE_MTE3, PIPE_MTE1>();
                    }
                }
            }
        }
        if (step + 2U < kTotalSteps) {
            SetEv01<PIPE_V, PIPE_FIX>(cur);
        }
    }
    gate_w3::WaitEv47<PIPE_M, PIPE_MTE1>(0U);
    gate_w3::WaitEv47<PIPE_M, PIPE_MTE1>(1U);
    gate_w3::WaitEv47<PIPE_M, PIPE_MTE1>(2U);
    gate_w3::WaitEv47<PIPE_M, PIPE_MTE1>(3U);
    if (combineFast && (batch <= 2U)) {
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
    }
    PipeBarrier<PIPE_V>();

    if (hasNext) {
        SyncPipe<PIPE_V, PIPE_S>();
        if (combineTokens > 0U) {
            set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID4);
        }
    }
}
} // namespace down_w4
