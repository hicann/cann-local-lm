// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_expert_ranges.h"
#include "qwen4_down_list_tiling.h"
#include "kernel_operator.h"

namespace down {
using AscendC::DataCopyParams;
using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::RoundMode;
namespace MicroAPI = AscendC::MicroAPI;

constexpr uint32_t kInput = 512;
constexpr uint32_t kOutput = 2048;
constexpr uint16_t kTileN = 256;
constexpr uint16_t kCubeM = 16;
constexpr uint16_t kGroupK = 32;
constexpr uint16_t kGroups = kInput / kGroupK;
constexpr uint16_t kCubeK = 128;
constexpr uint16_t kCubeBlocks = kInput / kCubeK;
constexpr uint16_t kSubPerCube = kCubeK / kGroupK;
constexpr uint16_t kFractalK = 64;
constexpr uint16_t kFractalN = 16;
constexpr uint32_t kFractalBytes = kFractalK * kFractalN / 2;
constexpr uint32_t kWeightTile = kCubeK * kTileN / 2;
constexpr uint32_t kWeightCube = kCubeK * kOutput / 2;
constexpr uint32_t kDotTile = kCubeM * kTileN;
constexpr uint32_t kA2SlotBytes = kCubeM * kCubeK;
static_assert(kCubeM == g32::kRows && kCubeK == g32::kCubeK && kSubPerCube == g32::kSubgroups);
static_assert(kCubeBlocks % g32::kDepth == 0 && kCubeM >= 4 * kSubPerCube);

constexpr uint32_t kQuarterSpan = 512;
constexpr uint32_t kQuarters = kOutput / kQuarterSpan;
constexpr uint32_t kPartialInt32 = 4 * kQuarterSpan;
constexpr uint32_t kSumOffsetInt32 = kPartialInt32;
constexpr uint32_t kSumFloatElems = 4 * kOutput;
constexpr uint32_t kScaleOffsetInt32 = kSumOffsetInt32 + kSumFloatElems;
constexpr uint32_t kDownUbBytes = (kScaleOffsetInt32 + kOutput) * sizeof(int32_t);
static_assert(kGroups == kCubeBlocks * kSubPerCube && 2 * kWeightTile <= 32 * 1024);
static_assert(kDownUbBytes == 48 * 1024);

__aicore__ inline void LoadWeights(LocalTensor<int8_t> tile, LocalTensor<int8_t> weightCube, uint32_t column)
{
    using namespace AscendC;
    LoadData2DParams copy{};
    copy.repeatTimes = kTileN / kFractalN;
    copy.srcStride = 1;
    for (uint32_t part = 0; part < kCubeK / kFractalK; ++part) {
        const auto sourceBlock = part * (kOutput / kFractalN) + column / kFractalN;
        LoadData(tile[part * kTileN * kFractalK / 2], weightCube[sourceBlock * kFractalBytes], copy);
    }
}

constexpr MicroAPI::CastTrait kDotToFloat = {MicroAPI::RegLayout::UNKNOWN, MicroAPI::SatMode::UNKNOWN,
                                             MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait kToHalf = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::SAT,
                                         MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__aicore__ inline void AccumulateTile4Sub(LocalTensor<float> sums, LocalTensor<int32_t> dotTile,
                                          LocalTensor<float> scaleAll, uint32_t batch, uint32_t tile, bool firstCube)
{
    auto* accumulated = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
    auto* dots = reinterpret_cast<__ubuf__ int32_t*>(dotTile.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ float*>(scaleAll.GetPhyAddr());
    const auto rows = static_cast<uint16_t>(batch);
    const uint32_t subStride = batch * kTileN;
    const uint32_t nBase = tile * kTileN;
    constexpr uint16_t lanes = 64;
    if (firstCube) {
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t row = 0; row < rows; ++row) {
                for (uint16_t col = 0; col < kTileN; col += lanes) {
                    const uint32_t n = nBase + col;
                    MicroAPI::RegTensor<float> sum;
                    {
                        MicroAPI::RegTensor<int32_t> dot;
                        MicroAPI::RegTensor<float> scale;
                        MicroAPI::DataCopy(dot, dots + row * kTileN + col);
                        MicroAPI::DataCopy(scale, scales + n);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(sum, dot, all);
                        MicroAPI::Mul(sum, sum, scale, all);
                    }
                    for (uint16_t sub = 1U; sub < kSubPerCube; ++sub) {
                        MicroAPI::RegTensor<int32_t> dot;
                        MicroAPI::RegTensor<float> value, scale;
                        MicroAPI::DataCopy(dot, dots + sub * subStride + row * kTileN + col);
                        MicroAPI::DataCopy(scale, scales + sub * kOutput + n);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(value, dot, all);
                        MicroAPI::Mul(value, value, scale, all);
                        MicroAPI::Add(sum, sum, value, all);
                    }
                    MicroAPI::DataCopy(accumulated + row * kOutput + n, sum, all);
                }
            }
        }
    } else {
        __VEC_SCOPE__
        {
            auto all = MicroAPI::CreateMask<float>();
            for (uint16_t row = 0; row < rows; ++row) {
                for (uint16_t col = 0; col < kTileN; col += lanes) {
                    const uint32_t n = nBase + col;
                    const uint32_t pos = row * kOutput + n;
                    MicroAPI::RegTensor<float> sum;
                    MicroAPI::DataCopy(sum, accumulated + pos);
                    for (uint16_t sub = 0U; sub < kSubPerCube; ++sub) {
                        MicroAPI::RegTensor<int32_t> dot;
                        MicroAPI::RegTensor<float> value, scale;
                        MicroAPI::DataCopy(dot, dots + sub * subStride + row * kTileN + col);
                        MicroAPI::DataCopy(scale, scales + sub * kOutput + n);
                        MicroAPI::Cast<float, int32_t, kDotToFloat>(value, dot, all);
                        MicroAPI::Mul(value, value, scale, all);
                        MicroAPI::Add(sum, sum, value, all);
                    }
                    MicroAPI::DataCopy(accumulated + pos, sum, all);
                }
            }
        }
    }
}

__aicore__ inline void FinishQuarter(LocalTensor<half> outHalf, LocalTensor<float> sums, LocalTensor<float> tokenScales,
                                     uint32_t batch, uint32_t n0)
{
    auto* dst = reinterpret_cast<__ubuf__ half*>(outHalf.GetPhyAddr());
    auto* src = reinterpret_cast<__ubuf__ float*>(sums.GetPhyAddr());
    auto* tokens = reinterpret_cast<__ubuf__ float*>(tokenScales.GetPhyAddr());
    const auto rows = static_cast<uint16_t>(batch);
    constexpr uint16_t lanes = 64;
    __VEC_SCOPE__
    {
        auto all = MicroAPI::CreateMask<float>();
        for (uint16_t row = 0; row < rows; ++row) {
            MicroAPI::RegTensor<float> token;
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(token, tokens + row * 8);
            for (uint16_t col = 0; col < kQuarterSpan; col += lanes) {
                MicroAPI::RegTensor<float> value;
                MicroAPI::RegTensor<half> y;
                MicroAPI::DataCopy(value, src + row * kOutput + n0 + col);
                MicroAPI::Mul(value, value, token, all);
                MicroAPI::Cast<half, float, kToHalf>(y, value, all);
                MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(dst + row * kQuarterSpan + col, y, all);
            }
        }
    }
}

__aicore__ inline void PackLocalA8(LocalTensor<int8_t> target, LocalTensor<int8_t> input, LocalTensor<int32_t> clear,
                                   uint32_t rows)
{
    using namespace AscendC;
    (void)clear;
    constexpr uint32_t block = 32;
    static_assert(kInput == 512 && kCubeM == 16);
    g32::SyncPipe<PIPE_V, PIPE_MTE3>();
    const DataCopyParams writeRow{kInput / block, 1, 0, kCubeM - 1};
    for (uint32_t row = 0; row < rows; ++row) {
        DataCopy(target[row * block], input[row * kInput], writeRow);
    }
    g32::SyncPipe<PIPE_MTE3, PIPE_MTE1>();
}

__aicore__ inline void Project(GlobalTensor<half> output, LocalTensor<float> tokens, LocalTensor<int8_t> a1,
                               LocalTensor<int8_t> a1Cube, LocalTensor<int8_t> a2, LocalTensor<int8_t> bank,
                               LocalTensor<int8_t> b, LocalTensor<int32_t> c, LocalTensor<int32_t> scratch,
                               LocalTensor<int32_t> tempUb, GlobalTensor<int8_t> downWeights,
                               GlobalTensor<float> downFactors, uint32_t row, uint32_t expert, uint32_t batch)
{
    using namespace AscendC;
    auto sums = scratch[kSumOffsetInt32].ReinterpretCast<float>();
    auto result = scratch.ReinterpretCast<half>();
    auto scaleAll = tempUb.ReinterpretCast<float>();
    auto dotSlot0 = tempUb[8192];
    auto dotSlot1 = tempUb[12288];
    const uint32_t mFix = batch * kSubPerCube;

    const DataCopyParams outputCopy{static_cast<uint16_t>(batch), kQuarterSpan * sizeof(half) / 32, 0,
                                    (kOutput - kQuarterSpan) * sizeof(half) / 32};

    const uint64_t first = uint64_t(expert) * kCubeBlocks;
    constexpr uint32_t kNumTiles = kOutput / kTileN;
    for (uint32_t g128 = 0; g128 < kCubeBlocks; ++g128) {
        const uint32_t slot = g128 % g32::kDepth;
        auto weightCube = bank[slot * g32::kSlotBytes];
        auto scaleRows = weightCube[kWeightCube].ReinterpretCast<float>();
        g32::WaitEv12<PIPE_MTE2, PIPE_MTE1>(slot);
        g32::PackSubgroups(a2, a1Cube, a1, tempUb, g128, batch);
        DataCopy(scaleAll, scaleRows, kSubPerCube * kOutput);
        g32::SyncPipe<PIPE_MTE1, PIPE_V>();
        g32::SyncPipe<PIPE_V, PIPE_FIX>();

        LoadWeights(b, weightCube, 0);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);
        for (uint32_t tile = 0; tile < kNumTiles; ++tile) {
            const uint32_t tSlot = tile & 1U;
            auto bCur = (tSlot == 0U) ? b : b[kWeightTile];
            auto cCur = (tSlot == 0U) ? c : c[kDotTile];
            auto dCur = (tSlot == 0U) ? dotSlot0 : dotSlot1;
            if (tile >= 2U) {
                g32::WaitEv45<PIPE_FIX, PIPE_M>(tSlot);
            }
            if (tSlot == 0U) {
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);
            } else {
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
            }
            mad_s8s4(
                reinterpret_cast<__cc__ int32_t*>(cCur.GetPhyAddr()), reinterpret_cast<__ca__ int8_t*>(a2.GetPhyAddr()),
                reinterpret_cast<__cb__ void*>(bCur.GetPhyAddr()), 0, kCubeM, kCubeK, kTileN, 0, false, false, true);
            g32::SetEv45<PIPE_M, PIPE_FIX>(tSlot);
            if (tSlot == 0U) {
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
            } else {
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
            }

            if (tile + 1U < kNumTiles) {
                const uint32_t nxt = (tile + 1U) & 1U;
                auto bNxt = (nxt == 0U) ? b : b[kWeightTile];
                if (tile >= 1U) {
                    if (nxt == 0U) {
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
                    } else {
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
                    }
                }
                LoadWeights(bNxt, weightCube, (tile + 1U) * kTileN);
                if (nxt == 0U) {
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID6);
                } else {
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
                }
            }

            if (tile >= 2U) {
                g32::WaitEv45<PIPE_V, PIPE_FIX>(tSlot);
            }
            g32::WaitEv45<PIPE_M, PIPE_FIX>(tSlot);
            g32::CopyL0CToUbI32(dCur, cCur, mFix, kTileN, kCubeM);
            if (tile + 2U < kNumTiles) {
                g32::SetEv45<PIPE_FIX, PIPE_M>(tSlot);
            }
            g32::SetEv45<PIPE_FIX, PIPE_V>(tSlot);

            if (tile > 0U) {
                const uint32_t prev = tile - 1U;
                const uint32_t pSlot = prev & 1U;
                auto dPrev = (pSlot == 0U) ? dotSlot0 : dotSlot1;
                g32::WaitEv45<PIPE_FIX, PIPE_V>(pSlot);
                AccumulateTile4Sub(sums, dPrev, scaleAll, batch, prev, g128 == 0U);
                if (prev + 2U < kNumTiles) {
                    g32::SetEv45<PIPE_V, PIPE_FIX>(pSlot);
                }
            }
        }
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID7);
        g32::WaitEv45<PIPE_FIX, PIPE_V>(1U);
        AccumulateTile4Sub(sums, dotSlot1, scaleAll, batch, kNumTiles - 1U, g128 == 0U);
        PipeBarrier<PIPE_V>();
        if (g128 + g32::kDepth < kCubeBlocks) {
            g32::SyncPipe<PIPE_MTE1, PIPE_MTE2>();
            g32::Queue<kOutput>(bank, downWeights, downFactors, slot, first + g128 + g32::kDepth);
        }
    }

    g32::SyncPipe<PIPE_MTE1, PIPE_MTE2>();
    for (uint32_t q = 0; q < kQuarters; ++q) {
        FinishQuarter(result, sums, tokens, batch, q * kQuarterSpan);
        g32::SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(output[uint64_t(row) * kOutput + q * kQuarterSpan], result, outputCopy);
        g32::SyncPipe<PIPE_MTE3, PIPE_V>();
    }
}
} // namespace down
