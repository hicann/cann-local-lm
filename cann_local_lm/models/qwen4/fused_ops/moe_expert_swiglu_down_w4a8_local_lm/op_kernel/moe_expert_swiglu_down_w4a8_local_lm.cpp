// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "qwen4_expert_ranges.h"
#include "moe_expert_swiglu_down_tiling.h"
#include "gate_prefetch.h"
#include "down_stage.h"
#include "gate_stage.h"

namespace {
using namespace AscendC;

constexpr uint32_t kExpertCapacity = 256;
constexpr uint32_t kRouteCapacity = gate::kMaxRoutedRows;
constexpr uint32_t kExpertBatch = gate::kBatch;
constexpr uint32_t kMaxCombineTokens = 4;
constexpr uint32_t kTopK = 8;
constexpr uint32_t kGateAB = gate::kInput * gate::kCubeM;
constexpr uint32_t kDownAB = down::kInput * down::kCubeM;
constexpr uint32_t kWeightBytes = 3 * down::kSlabBytes;
constexpr uint32_t kWeightSlotBytes = down::kSlabBytes;
constexpr uint32_t kAccumL1Bytes = kMaxCombineTokens * down::kOutput * sizeof(float);
constexpr uint32_t kGateAccumElements = 2 * gate::kDotTile;
constexpr uint32_t kSharedAccumElements = down::kAccumElements;
static_assert(kGateAccumElements <= kSharedAccumElements);
constexpr uint32_t kGateUbBytes = 64 * 1024;
constexpr uint32_t kDownUbBytes = 52 * 1024;
static_assert(2 * gate::kWeightSlab == kWeightSlotBytes);
static_assert(gate::kGroups == 16 && down::kGroups == 4 && down::kColumnPanels == 1 && kExpertBatch == 4);
static_assert(kGateAB + kDownAB + kWeightBytes + kAccumL1Bytes <= 1024 * 1024);
static_assert(kGateAB + kDownAB <= 64 * 1024);
static_assert(2 * gate::kWeightTile <= 32 * 1024);
static_assert(kSharedAccumElements * sizeof(int32_t) <= 128 * 1024);
static_assert(kGateUbBytes + kDownUbBytes + kExpertCapacity * sizeof(int64_t) + 3 * kRouteCapacity * sizeof(float) <=
              128 * 1024);
static_assert(8 * 1024 + kExpertBatch * down::kOutput <= kGateUbBytes / sizeof(float));
static_assert(kMaxCombineTokens * down::kOutput * (sizeof(float) + sizeof(half)) <= kDownUbBytes);
static_assert(kMaxCombineTokens * down::kOutput * (sizeof(float) + sizeof(half)) <= kGateUbBytes);

__simd_vf__ inline void InitSharedRowsF32VF(__ubuf__ float* dst, __ubuf__ half* src, __ubuf__ float* scales,
                                            uint16_t rowCount)
{
    constexpr uint16_t lanes = 64;
    auto all = MicroAPI::CreateMask<float>();
    for (uint16_t r = 0; r < rowCount; ++r) {
        MicroAPI::RegTensor<float> gateScale;
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(gateScale, scales + r);
        const uint32_t rowOff = static_cast<uint32_t>(r) * down::kOutput;
        for (uint16_t col = 0; col < static_cast<uint16_t>(down::kOutput); col += lanes) {
            MicroAPI::RegTensor<half> raw;
            MicroAPI::RegTensor<float> val;
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(raw, src + rowOff + col);
            MicroAPI::Cast<float, half, down::kHalfToFloat>(val, raw, all);
            MicroAPI::Mul(val, val, gateScale, all);
            MicroAPI::DataCopy(dst + rowOff + col, val, all);
        }
    }
}

__aicore__ inline void InitSharedRowsF32(LocalTensor<float> dstRows, LocalTensor<half> sharedHalf,
                                         LocalTensor<float> gateScales, uint32_t rows)
{
    auto* dst = reinterpret_cast<__ubuf__ float*>(dstRows.GetPhyAddr());
    auto* src = reinterpret_cast<__ubuf__ half*>(sharedHalf.GetPhyAddr());
    auto* scales = reinterpret_cast<__ubuf__ float*>(gateScales.GetPhyAddr());
    VF_CALL<InitSharedRowsF32VF>(dst, src, scales, static_cast<uint16_t>(rows));
}

__simd_vf__ inline void CastRowsF32ToHalfVF(__ubuf__ half* dst, __ubuf__ float* src, uint16_t total)
{
    constexpr uint16_t lanes = 64;
    auto all = MicroAPI::CreateMask<float>();
    for (uint16_t col = 0; col < total; col += lanes) {
        MicroAPI::RegTensor<float> val;
        MicroAPI::RegTensor<half> enc;
        MicroAPI::DataCopy(val, src + col);
        MicroAPI::Cast<half, float, down::kToHalf>(enc, val, all);
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(dst + col, enc, all);
    }
}

__aicore__ inline void CastRowsF32ToHalf(LocalTensor<half> dstHalf, LocalTensor<float> srcRows, uint32_t rows)
{
    auto* dst = reinterpret_cast<__ubuf__ half*>(dstHalf.GetPhyAddr());
    auto* src = reinterpret_cast<__ubuf__ float*>(srcRows.GetPhyAddr());
    VF_CALL<CastRowsF32ToHalfVF>(dst, src, static_cast<uint16_t>(rows * down::kOutput));
}
} // namespace

extern "C" __global__ __aicore__ void moe_expert_swiglu_down_w4a8_local_lm(
    GM_ADDR x, GM_ADDR gateWeights, GM_ADDR gateScales, GM_ADDR inputScales, GM_ADDR routes, GM_ADDR downWeights,
    GM_ADDR downScales, GM_ADDR expandedRowIdx, GM_ADDR probScales, GM_ADDR sharedExpert, GM_ADDR sharedGate, GM_ADDR y,
    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MoeExpertSwigluDownTiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if (plan.rows == 0 || plan.rows > kRouteCapacity || plan.experts == 0 || plan.experts > kExpertCapacity)
        return;
    InitSocState();

    const uint32_t combineTokens = (plan.combineTokens >= 1U && plan.combineTokens <= kMaxCombineTokens &&
                                    plan.rows == plan.combineTokens * kTopK && expandedRowIdx != nullptr &&
                                    probScales != nullptr && sharedExpert != nullptr && sharedGate != nullptr) ?
                                       plan.combineTokens :
                                       0U;
    if (plan.combineTokens > 0U && combineTokens == 0U) {
        return;
    }

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;
    const auto gateA1 = l1.Alloc<TPosition::A1, int8_t, kGateAB>();
    const auto downA1 = l1.Alloc<TPosition::A1, int8_t, kDownAB>();
    const auto bank = l1.Alloc<TPosition::B1, int8_t, kWeightBytes>();
    const auto accumL1 = l1.Alloc<TPosition::A1, float, kMaxCombineTokens * down::kOutput>();
    const auto gateA2 = l0a.Alloc<TPosition::A2, int8_t, kGateAB>();
    const auto downA2 = l0a.Alloc<TPosition::A2, int8_t, kDownAB>();
    const auto b2 = l0b.Alloc<TPosition::B2, int8_t, 2 * gate::kWeightTile>();
    const auto accum = l0c.Alloc<TPosition::CO1, int32_t, kSharedAccumElements>();
    const auto gateScratch = ub.Alloc<TPosition::VECCALC, int32_t, kGateUbBytes / sizeof(int32_t)>();
    const auto downScratch = ub.Alloc<TPosition::VECCALC, int32_t, kDownUbBytes / sizeof(int32_t)>();
    const auto tokens = ub.Alloc<TPosition::VECCALC, float, kRouteCapacity>();
    const auto scaled = ub.Alloc<TPosition::VECCALC, float, kRouteCapacity>();
    const auto routeWeightsUb = ub.Alloc<TPosition::VECCALC, float, kRouteCapacity>();
    const auto ranges = ub.Alloc<TPosition::VECCALC, int64_t, kExpertCapacity>();

    GlobalTensor<int8_t> activation, gatePacked, downPacked;
    GlobalTensor<float> gateFactors, downFactors, inputScale;
    GlobalTensor<int64_t> routeData;
    GlobalTensor<half> output;
    activation.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x), static_cast<uint64_t>(plan.rows) * gate::kInput);
    gatePacked.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(gateWeights));
    downPacked.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(downWeights));
    gateFactors.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gateScales));
    downFactors.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(downScales));
    inputScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputScales), plan.rows);
    routeData.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(routes), plan.experts);
    const uint32_t outRows = (combineTokens > 0U) ? combineTokens : plan.rows;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), static_cast<uint64_t>(outRows) * down::kOutput);

    const uint32_t listRows = plan.rows < plan.experts ? plan.rows : plan.experts;
    uint8_t routeToken[kMaxCombineTokens * kTopK];
    float routeWeight[kMaxCombineTokens * kTopK];
    bool firstSlabsReady = false;
    uint32_t item = 0;
    decltype(qwen4_expert_ranges::Read(ranges, 0)) range{};

    if (combineTokens > 0U) {
        GlobalTensor<int32_t> invGm;
        GlobalTensor<half> probGm, sharedGm, sgGm;
        invGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expandedRowIdx), plan.rows);
        probGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(probScales), plan.rows);
        sharedGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sharedExpert),
                                 static_cast<uint64_t>(combineTokens) * down::kOutput);
        sgGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sharedGate), combineTokens);

        // Disjoint prologue buffers:
        //   gateScratch[0..2047]    (8 KiB): downA1 zero buffer
        //   gateScratch[2048..2303] (1 KiB): inv/prob/sg metadata
        //   gateScratch[4096..8191] (16 KiB): early Expert-0 groupScales prefetch
        //   downScratch[0..8191]    (32 KiB): accumRowsUb (all combineTokens rows)
        //   downScratch[8192..12287](16 KiB): sharedHalfUb (all combineTokens rows)
        auto invUb = gateScratch[2048];
        auto probHalfUb = gateScratch[2112].ReinterpretCast<half>();
        auto sgHalfUb = gateScratch[2144].ReinterpretCast<half>();
        auto probF32Ub = gateScratch[2176].ReinterpretCast<float>();
        auto sgF32Ub = gateScratch[2240].ReinterpretCast<float>();
        auto accumRowsUb = downScratch.ReinterpretCast<float>();
        auto sharedHalfUb = downScratch[8192].ReinterpretCast<half>();

        // 1. Issue all metadata + shared-expert GM reads in one MTE2 burst.
        DataCopy(ranges, routeData, listRows);
        DataCopy(tokens, inputScale, plan.rows);
        DataCopyPad(invUb, invGm, {1U, plan.rows * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                    DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
        DataCopyPad(probHalfUb, probGm, {1U, plan.rows * static_cast<uint32_t>(sizeof(half)), 0U, 0U, 0U},
                    DataCopyPadExtParams<half>{false, 0U, 0U, static_cast<half>(0.0f)});
        DataCopyPad(sgHalfUb, sgGm, {1U, combineTokens * static_cast<uint32_t>(sizeof(half)), 0U, 0U, 0U},
                    DataCopyPadExtParams<half>{false, 0U, 0U, static_cast<half>(0.0f)});
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        DataCopy(sharedHalfUb, sharedGm, combineTokens * down::kOutput);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

        // 2. Overlap downA1 zeroing with metadata/shared DRAM reads.
        Duplicate(gateScratch, int32_t{0}, down::kCubeM * down::kInput / sizeof(int32_t));
        down::SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(downA1, gateScratch.ReinterpretCast<int8_t>(), down::kCubeM * down::kInput);

        // 3. Cast tiny metadata, read Expert 0 range, and immediately start Expert 0 DRAM prefetch.
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        Cast(probF32Ub, probHalfUb, RoundMode::CAST_NONE, 32U);
        Cast(sgF32Ub, sgHalfUb, RoundMode::CAST_NONE, 8U);
        down::SyncPipe<PIPE_V, PIPE_S>();
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

        range = qwen4_expert_ranges::Read(ranges, 0);
        if (0 >= range.begin && 0 < range.end && range.end <= plan.rows && range.expert < plan.experts) {
            const uint32_t batch0 = range.end < kExpertBatch ? range.end : kExpertBatch;
            Nd2NzParams convert0{};
            convert0.ndNum = 1;
            convert0.nValue = static_cast<uint16_t>(batch0);
            convert0.dValue = gate::kInput;
            convert0.srcDValue = gate::kInput;
            convert0.dstNzC0Stride = gate::kCubeM;
            convert0.dstNzNStride = 1;
            DataCopy(gateA1, activation[0], convert0);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            gate_dma::PrefetchFirst(bank, gatePacked, range.expert);
            auto firstScales = gateScratch[gate::kTileElements].ReinterpretCast<float>();
            DataCopy(firstScales, gateFactors[uint64_t(range.expert) * gate::kGroups * gate::kGateUp],
                     gate::kScaleChunkGroups * gate::kGateUp);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            firstSlabsReady = true;
        }

        for (uint32_t i = 0U; i < kMaxCombineTokens * kTopK; ++i) {
            routeToken[i] = 0U;
            routeWeight[i] = 0.0f;
            routeWeightsUb.SetValue(i, 0.0f);
        }
        for (uint32_t tok = 0U; tok < combineTokens; ++tok) {
            for (uint32_t rank = 0U; rank < kTopK; ++rank) {
                const uint32_t rt = static_cast<uint32_t>(invUb.GetValue(rank * combineTokens + tok));
                if (rt < plan.rows) {
                    const float w = probF32Ub.GetValue(tok * kTopK + rank);
                    routeToken[rt] = static_cast<uint8_t>(tok);
                    routeWeight[rt] = w;
                    routeWeightsUb.SetValue(rt, w);
                }
            }
        }
        down::SyncPipe<PIPE_S, PIPE_V>();

        // 4. Single-shot batched InitSharedRowsF32 + 32 KiB UB->L1 copy hidden behind Expert 0 DMA.
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        InitSharedRowsF32(accumRowsUb, sharedHalfUb, sgF32Ub, combineTokens);
        down::SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(accumL1, accumRowsUb, combineTokens * down::kOutput);
        down::SyncPipe<PIPE_MTE3, PIPE_MTE1>();
        down::SyncPipe<PIPE_MTE3, PIPE_V>();
        down::SyncPipe<PIPE_MTE3, PIPE_FIX>();
    } else {
        DataCopy(ranges, routeData, listRows);
        DataCopy(tokens, inputScale, plan.rows);
        Duplicate(downScratch, int32_t{0}, down::kCubeM * down::kInput / sizeof(int32_t));
        down::SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(downA1, downScratch.ReinterpretCast<int8_t>(), down::kCubeM * down::kInput);
        down::SyncPipe<PIPE_MTE3, PIPE_V>();
        down::SyncPipe<PIPE_MTE3, PIPE_FIX>();
        gate::SyncPipe<PIPE_MTE2, PIPE_S>();
        range = qwen4_expert_ranges::Read(ranges, 0);
    }

    bool prefetched = false;
    bool downResultPending = false;
    for (uint32_t row = 0; row < plan.rows;) {
        if (row == range.end && item + 1 < listRows)
            range = qwen4_expert_ranges::Read(ranges, ++item);
        if (row < range.begin || row >= range.end || range.end > plan.rows || range.expert >= plan.experts)
            break;
        const uint32_t count = range.end - row;
        const uint32_t batch = count < kExpertBatch ? count : kExpertBatch;
        const uint32_t following = row + batch;
        bool hasNext = following < plan.rows;
        uint32_t nextExpert = range.expert;
        uint32_t nextBatch = 0;
        if (hasNext) {
            if (following == range.end) {
                if (item + 1 >= listRows) {
                    hasNext = false;
                } else {
                    const auto next = qwen4_expert_ranges::Read(ranges, item + 1);
                    if (next.begin != following || next.end <= following || next.end > plan.rows ||
                        next.expert >= plan.experts) {
                        hasNext = false;
                    } else {
                        nextExpert = next.expert;
                        const uint32_t nextCount = next.end - next.begin;
                        nextBatch = nextCount < kExpertBatch ? nextCount : kExpertBatch;
                    }
                }
            } else {
                const uint32_t nextCount = range.end - following;
                nextBatch = nextCount < kExpertBatch ? nextCount : kExpertBatch;
            }
        }
        LocalTensor<int8_t> codes;
        const auto downBank = bank[kWeightSlotBytes];
        gate::Produce(activation, gatePacked, gateFactors, tokens[row], gateA1, gateA2, bank, b2, accum, gateScratch,
                      row, range.expert, batch, codes, scaled, downPacked, downBank, downFactors, downScratch,
                      prefetched, firstSlabsReady, nextExpert, hasNext);
        firstSlabsReady = false;
        down::PackLocalA8(downA1, codes, downScratch, batch);
        down::Project(output, scaled, downA1, downA2, downBank, b2, accum, downScratch, row, batch, gatePacked, bank,
                      nextExpert, hasNext, activation, gateFactors, gateA1, gateScratch, following, nextBatch,
                      downResultPending, accumL1, routeWeightsUb, routeToken, routeWeight, combineTokens);
        if (combineTokens == 0U) {
            downResultPending = true;
        }
        prefetched = hasNext;
        row = following;
    }
    if (combineTokens > 0U) {
        // Single-shot batched epilogue: 32 KiB L1->UB -> 1 VF Cast -> 16 KiB UB->GM.
        auto outHalfUb = gateScratch.ReinterpretCast<half>();
        auto accumRowsUb = gateScratch[4096].ReinterpretCast<float>();
        down::SyncPipe<PIPE_MTE3, PIPE_MTE1>();
        DataCopy(accumRowsUb, accumL1, combineTokens * down::kOutput);
        down::SyncPipe<PIPE_MTE1, PIPE_V>();
        CastRowsF32ToHalf(outHalfUb, accumRowsUb, combineTokens);
        down::SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(output, outHalfUb, combineTokens * down::kOutput);
    } else if (downResultPending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    }
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
