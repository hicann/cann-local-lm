// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "qwen4_expert_ranges.h"
#pragma once
#include "moe_expert_swiglu_down_w3w4g64_tiling.h"
#include "gate_w3g64_stage.h"
#include "down_w4g64_stage.h"

namespace mega_moe {

namespace detail {
using namespace AscendC;

constexpr uint32_t kExpertCapacity = 256;
constexpr uint32_t kRouteCapacity = gate_w3::kMaxRoutedRows;
constexpr uint32_t kExpertBatch = gate_w3::kBatch;
constexpr uint32_t kMaxCombineTokens = 4;
constexpr uint32_t kTopK = 8;

constexpr uint32_t kGateAB = gate_w3::kInput * gate_w3::kCubeM;                          // 32 KiB
constexpr uint32_t kDownAB = down_w4::kInput * down_w4::kCubeM;                          // 8 KiB
constexpr uint32_t kAccumL1Bytes = kMaxCombineTokens * down_w4::kOutput * sizeof(float); // 32 KiB
constexpr uint32_t kS4L1RingBytes = gate_w3::kS4RingSlots * gate_w3::kHalfS4Bytes;       // 4 x 16 KiB = 64 KiB
constexpr uint32_t kGateBankBytes = gate_w3::kSlabSlots * gate_w3::kSlabBytes;
constexpr uint32_t kDownBankBytes = 2 * gate_w3::kW3DownSlabBytes;                // 2 x 192 KiB = 384 KiB
constexpr uint32_t kSharedAccumElements = gate_w3::kL0CSlots * gate_w3::kDotTile; // 4 x 4096 int32 = 64 KiB
constexpr uint32_t kUbPoolBytes = 124 * 1024;                                     // 124 KiB

// Four Gate slots consume 904 KiB total L1. Five consume 1000 KiB.
static_assert(kGateAB + kDownAB + kAccumL1Bytes + kS4L1RingBytes + kDownBankBytes == 520 * 1024);
static_assert(kGateAB + kDownAB + kAccumL1Bytes + kS4L1RingBytes + kGateBankBytes + kDownBankBytes <= 1024 * 1024);
static_assert(kGateAB + kDownAB <= 64 * 1024);
static_assert(gate_w3::kB2Slots * gate_w3::kWeightTile <= 32 * 1024);
static_assert(kSharedAccumElements * sizeof(int32_t) <= 64 * 1024);
static_assert(kUbPoolBytes + kExpertCapacity * sizeof(int64_t) + 3 * kRouteCapacity * sizeof(float) <= 128 * 1024);

__simd_vf__ inline void InitSharedRowsF32VF(__ubuf__ float* dst, __ubuf__ half* src, __ubuf__ float* scales,
                                            uint16_t rowCount)
{
    constexpr uint16_t lanes = 64;
    auto all = MicroAPI::CreateMask<float>();
    for (uint16_t r = 0; r < rowCount; ++r) {
        MicroAPI::RegTensor<float> gateScale;
        MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(gateScale, scales + r);
        const uint32_t rowOff = static_cast<uint32_t>(r) * down_w4::kOutput;
        for (uint16_t col = 0; col < static_cast<uint16_t>(down_w4::kOutput); col += lanes) {
            MicroAPI::RegTensor<half> raw;
            MicroAPI::RegTensor<float> val;
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(raw, src + rowOff + col);
            MicroAPI::Cast<float, half, down_w4::kHalfToFloat>(val, raw, all);
            MicroAPI::Mul(val, val, gateScale, all);
            MicroAPI::DataCopy(dst + rowOff + col, val, all);
        }
    }
}

__aicore__ inline void InitSharedRowsF32(LocalTensor<float> dstRows, LocalTensor<half> sharedHalf,
                                         LocalTensor<float> gateScales, uint32_t rows)
{
    VF_CALL<InitSharedRowsF32VF>(reinterpret_cast<__ubuf__ float*>(dstRows.GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ half*>(sharedHalf.GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ float*>(gateScales.GetPhyAddr()),
                                 static_cast<uint16_t>(rows));
}

__simd_vf__ inline void CastRowsF32ToHalfVF(__ubuf__ half* dst, __ubuf__ float* src, uint16_t total)
{
    constexpr uint16_t lanes = 64;
    auto all = MicroAPI::CreateMask<float>();
    for (uint16_t col = 0; col < total; col += lanes) {
        MicroAPI::RegTensor<float> val;
        MicroAPI::RegTensor<half> enc;
        MicroAPI::DataCopy(val, src + col);
        MicroAPI::Cast<half, float, down_w4::kToHalf>(enc, val, all);
        MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(dst + col, enc, all);
    }
}

__aicore__ inline void CastRowsF32ToHalf(LocalTensor<half> dstHalf, LocalTensor<float> srcRows, uint32_t rows)
{
    VF_CALL<CastRowsF32ToHalfVF>(reinterpret_cast<__ubuf__ half*>(dstHalf.GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ float*>(srcRows.GetPhyAddr()),
                                 static_cast<uint16_t>(rows * down_w4::kOutput));
}
constexpr uint64_t kSlabOffGateLo2 = 0ULL;
constexpr uint64_t kSlabOffGateHi1 = 524288ULL;
constexpr uint64_t kSlabOffGateScale = 786432ULL;
constexpr uint64_t kSlabOffDownLo2 = 851968ULL;
constexpr uint64_t kSlabOffDownHi1 = 1114112ULL;
constexpr uint64_t kSlabOffDownScale = 1245184ULL;
constexpr uint64_t kSlabMinBytes = 1277952ULL;

__aicore__ inline GM_ADDR ResolvePagedSlabBase(const int32_t* slotMap, uint32_t expert, GM_ADDR hotBank,
                                               GM_ADDR coldStage, uint32_t hotSlots, uint64_t slabStride)
{
    const int32_t s = slotMap[expert];
    if (s >= 0 && static_cast<uint32_t>(s) < hotSlots) {
        return hotBank + static_cast<uint64_t>(s) * slabStride;
    }
    const uint32_t coldIdx = (s < 0) ? static_cast<uint32_t>(~s) : (static_cast<uint32_t>(s) - hotSlots);
    return coldStage + static_cast<uint64_t>(coldIdx) * slabStride;
}
} // namespace detail
using namespace AscendC;
using namespace detail;

template <bool GateIsW4, bool DownIsW3, bool PagedSlab = false>
__aicore__ __attribute__((noinline)) static void RunKernel(const MoeExpertSwigluDownW3w4g64Tiling& plan, GM_ADDR x,
                                                           GM_ADDR gateWLoAddr, GM_ADDR gateWHiAddr, GM_ADDR gateScales,
                                                           GM_ADDR inputScales, GM_ADDR routes, GM_ADDR downWeights,
                                                           GM_ADDR downWHiAddr, GM_ADDR downScales,
                                                           GM_ADDR expandedRowIdx, GM_ADDR probScales,
                                                           GM_ADDR sharedExpert, GM_ADDR sharedGate,
                                                           GM_ADDR slotMapAddr, GM_ADDR y)
{
    const uint64_t slabStride = PagedSlab ?
                                    ((plan.k >= kSlabMinBytes) ? static_cast<uint64_t>(plan.k) : kSlabMinBytes) :
                                    0ULL;
    const uint32_t hotSlots = PagedSlab ? plan.n : 0U;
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
    const auto accumL1 = l1.Alloc<TPosition::A1, float, kMaxCombineTokens * down_w4::kOutput>();
    const auto s4L1Ring = l1.Alloc<TPosition::B1, int8_t, kS4L1RingBytes>();
    const auto gateBank = l1.Alloc<TPosition::B1, int8_t, kGateBankBytes>();
    const auto downBank = l1.Alloc<TPosition::B1, int8_t, kDownBankBytes>();
    const auto gateA2 = l0a.Alloc<TPosition::A2, int8_t, kGateAB>();
    const auto downA2 = l0a.Alloc<TPosition::A2, int8_t, kDownAB>();
    const auto b2 = l0b.Alloc<TPosition::B2, int8_t, gate_w3::kB2Slots * gate_w3::kWeightTile>();
    const auto accum = l0c.Alloc<TPosition::CO1, int32_t, kSharedAccumElements>();
    const auto ubPool = ub.Alloc<TPosition::VECCALC, int32_t, kUbPoolBytes / sizeof(int32_t)>();
    const auto tokens = ub.Alloc<TPosition::VECCALC, float, kRouteCapacity>();
    const auto scaled = ub.Alloc<TPosition::VECCALC, float, kRouteCapacity>();
    const auto routeWeightsUb = ub.Alloc<TPosition::VECCALC, float, kRouteCapacity>();
    const auto ranges = ub.Alloc<TPosition::VECCALC, int64_t, kExpertCapacity>();

    GlobalTensor<int8_t> activation, gateWLo, gateWHi, downPacked, downWHi;
    GlobalTensor<half> gateFactors, downFactors, output;
    GlobalTensor<float> inputScale;
    GlobalTensor<int64_t> routeData;
    activation.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x), static_cast<uint64_t>(plan.rows) * gate_w3::kInput);
    gateWLo.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(gateWLoAddr));
    gateWHi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(gateWHiAddr));
    downPacked.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(downWeights));
    downWHi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(downWHiAddr));
    gateFactors.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gateScales));
    downFactors.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(downScales));
    inputScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputScales), plan.rows);
    routeData.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(routes), plan.experts);
    const uint32_t outRows = (combineTokens > 0U) ? combineTokens : plan.rows;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y), static_cast<uint64_t>(outRows) * down_w4::kOutput);

    const uint32_t listRows = plan.rows < plan.experts ? plan.rows : plan.experts;
    uint8_t routeToken[kMaxCombineTokens * kTopK];
    float routeWeight[kMaxCombineTokens * kTopK];
    int32_t slotMap[kExpertCapacity];
    bool firstSlabsReady = false;
    uint32_t item = 0;
    decltype(qwen4_expert_ranges::Read(ranges, 0)) range{};

    if constexpr (PagedSlab) {
        if (slotMapAddr == nullptr) {
            return;
        }
        GlobalTensor<int32_t> slotMapGm;
        slotMapGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(slotMapAddr), plan.experts);
        auto slotMapUb = ubPool[2560];
        DataCopyPad(slotMapUb, slotMapGm, {1U, plan.experts * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                    DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID6);
        for (uint32_t e = 0U; e < plan.experts; ++e) {
            slotMap[e] = slotMapUb.GetValue(e);
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID6);
    }

    if (combineTokens > 0U) {
        GlobalTensor<int32_t> invGm;
        GlobalTensor<half> probGm, sharedGm, sgGm;
        invGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expandedRowIdx), plan.rows);
        probGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(probScales), plan.rows);
        sharedGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sharedExpert),
                                 static_cast<uint64_t>(combineTokens) * down_w4::kOutput);
        sgGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sharedGate), combineTokens);

        // Disjoint prologue buffers in ubPool:
        //   [0    .. 8K):  downA1 zero buffer
        //   [8K   .. 10K): inv/prob/sg metadata
        //   [16K  .. 24K): early Expert-0 groupScales[0] prefetch (matches gate_w3::Produce offset!)
        //   [32K  .. 64K): accumRowsUb
        //   [64K  .. 80K): sharedHalfUb
        auto invUb = ubPool[2048];
        auto probHalfUb = ubPool[2112].ReinterpretCast<half>();
        auto sgHalfUb = ubPool[2144].ReinterpretCast<half>();
        auto probF32Ub = ubPool[2176].ReinterpretCast<float>();
        auto sgF32Ub = ubPool[2240].ReinterpretCast<float>();
        auto accumRowsUb = ubPool[8192].ReinterpretCast<float>();
        auto sharedHalfUb = ubPool[16384].ReinterpretCast<half>();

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
        DataCopy(sharedHalfUb, sharedGm, combineTokens * down_w4::kOutput);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

        Duplicate(ubPool, int32_t{0}, down_w4::kCubeM * down_w4::kInput / sizeof(int32_t));
        down_w4::SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(downA1, ubPool.ReinterpretCast<int8_t>(), down_w4::kCubeM * down_w4::kInput);

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        Cast(probF32Ub, probHalfUb, RoundMode::CAST_NONE, 32U);
        Cast(sgF32Ub, sgHalfUb, RoundMode::CAST_NONE, 8U);
        down_w4::SyncPipe<PIPE_V, PIPE_S>();
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

        range = qwen4_expert_ranges::Read(ranges, 0);
        if (0 >= range.begin && 0 < range.end && range.end <= plan.rows && range.expert < plan.experts) {
            const uint32_t batch0 = range.end < kExpertBatch ? range.end : kExpertBatch;
            Nd2NzParams convert0{};
            convert0.ndNum = 1;
            convert0.nValue = static_cast<uint16_t>(batch0);
            convert0.dValue = gate_w3::kInput;
            convert0.srcDValue = gate_w3::kInput;
            convert0.dstNzC0Stride = gate_w3::kCubeM;
            convert0.dstNzNStride = 1;
            DataCopy(gateA1, activation[0], convert0);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
            if constexpr (PagedSlab) {
                GM_ADDR base0 = ResolvePagedSlabBase(slotMap, range.expert, gateWLoAddr, gateWHiAddr, hotSlots,
                                                     slabStride);
                GlobalTensor<int8_t> gLo0, gHi0;
                GlobalTensor<half> gSc0;
                gLo0.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(base0 + kSlabOffGateLo2));
                gHi0.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(base0 + kSlabOffGateHi1));
                gSc0.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(base0 + kSlabOffGateScale));
                gate_w3::PrefetchFirstThree(gateBank, gLo0, gHi0, 0U);
                auto firstScales = ubPool[4096].ReinterpretCast<half>();
                DataCopy(firstScales, gSc0[0], gate_w3::kScaleChunkGroups * gate_w3::kGateUp);
            } else {
                if constexpr (GateIsW4) {
                    gate_w3::PrefetchW4FirstTwo(gateBank, gateWLo, range.expert);
                } else {
                    gate_w3::PrefetchFirstFour(gateBank, gateWLo, gateWHi, range.expert);
                }
                auto firstScales = ubPool[4096].ReinterpretCast<half>();
                DataCopy(firstScales, gateFactors[uint64_t(range.expert) * gate_w3::kGroups * gate_w3::kGateUp],
                         gate_w3::kScaleChunkGroups * gate_w3::kGateUp);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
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
        down_w4::SyncPipe<PIPE_S, PIPE_V>();

        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        InitSharedRowsF32(accumRowsUb, sharedHalfUb, sgF32Ub, combineTokens);
        down_w4::SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(accumL1, accumRowsUb, combineTokens * down_w4::kOutput);
        down_w4::SyncPipe<PIPE_MTE3, PIPE_MTE1>();
        down_w4::SyncPipe<PIPE_MTE3, PIPE_V>();
        down_w4::SyncPipe<PIPE_MTE3, PIPE_FIX>();
    } else {
        DataCopy(ranges, routeData, listRows);
        DataCopy(tokens, inputScale, plan.rows);
        Duplicate(ubPool, int32_t{0}, down_w4::kCubeM * down_w4::kInput / sizeof(int32_t));
        down_w4::SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(downA1, ubPool.ReinterpretCast<int8_t>(), down_w4::kCubeM * down_w4::kInput);
        down_w4::SyncPipe<PIPE_MTE3, PIPE_V>();
        down_w4::SyncPipe<PIPE_MTE3, PIPE_FIX>();
        gate_w3::SyncPipe<PIPE_MTE2, PIPE_S>();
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
        if constexpr (PagedSlab) {
            GM_ADDR curBase = ResolvePagedSlabBase(slotMap, range.expert, gateWLoAddr, gateWHiAddr, hotSlots,
                                                   slabStride);
            GlobalTensor<int8_t> curGLo, curGHi, curDLo, curDHi;
            GlobalTensor<half> curGSc, curDSc;
            curGLo.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(curBase + kSlabOffGateLo2));
            curGHi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(curBase + kSlabOffGateHi1));
            curGSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(curBase + kSlabOffGateScale));
            curDLo.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(curBase + kSlabOffDownLo2));
            curDHi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(curBase + kSlabOffDownHi1));
            curDSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(curBase + kSlabOffDownScale));

            gate_w3::Produce<true>(activation, curGLo, curGHi, curGSc, tokens[row], gateA1, gateA2, gateBank, s4L1Ring,
                                   b2, accum, ubPool, row, 0U, batch, codes, scaled, curDLo, curDHi, downBank, curDSc,
                                   prefetched, firstSlabsReady);
            firstSlabsReady = false;
            down_w4::PackLocalA8(downA1, codes, batch);

            GM_ADDR nxtBase = hasNext ? ResolvePagedSlabBase(slotMap, nextExpert, gateWLoAddr, gateWHiAddr, hotSlots,
                                                             slabStride) :
                                        curBase;
            GlobalTensor<int8_t> nxtGLo, nxtGHi;
            GlobalTensor<half> nxtGSc;
            nxtGLo.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(nxtBase + kSlabOffGateLo2));
            nxtGHi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(nxtBase + kSlabOffGateHi1));
            nxtGSc.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(nxtBase + kSlabOffGateScale));

            down_w4::ProjectW3(output, scaled, downA1, downA2, downBank, s4L1Ring, b2, accum, ubPool, row, 0U, batch,
                               nxtGLo, nxtGHi, gateBank, 0U, hasNext, activation, nxtGSc, gateA1, curDSc, following,
                               nextBatch, downResultPending, accumL1, routeWeightsUb, routeToken, routeWeight,
                               combineTokens);
        } else {
            if constexpr (GateIsW4) {
                gate_w3::ProduceW4(activation, gateWLo, gateFactors, tokens[row], gateA1, gateA2, gateBank, b2, accum,
                                   ubPool, row, range.expert, batch, codes, scaled, downPacked, downBank, downFactors,
                                   prefetched, firstSlabsReady);
            } else {
                gate_w3::Produce<DownIsW3>(activation, gateWLo, gateWHi, gateFactors, tokens[row], gateA1, gateA2,
                                           gateBank, s4L1Ring, b2, accum, ubPool, row, range.expert, batch, codes,
                                           scaled, downPacked, downWHi, downBank, downFactors, prefetched,
                                           firstSlabsReady);
            }
            firstSlabsReady = false;
            down_w4::PackLocalA8(downA1, codes, batch);
            if constexpr (DownIsW3) {
                down_w4::ProjectW3(output, scaled, downA1, downA2, downBank, s4L1Ring, b2, accum, ubPool, row,
                                   range.expert, batch, gateWLo, gateWHi, gateBank, nextExpert, hasNext, activation,
                                   gateFactors, gateA1, downFactors, following, nextBatch, downResultPending, accumL1,
                                   routeWeightsUb, routeToken, routeWeight, combineTokens);
            } else {
                down_w4::Project<GateIsW4>(
                    output, scaled, downA1, downA2, downBank, b2, accum, ubPool, row, range.expert, batch, gateWLo,
                    gateWHi, gateBank, nextExpert, hasNext, activation, gateFactors, gateA1, downFactors, following,
                    nextBatch, downResultPending, accumL1, routeWeightsUb, routeToken, routeWeight, combineTokens);
            }
        }
        if (combineTokens == 0U) {
            downResultPending = true;
        }
        prefetched = hasNext;
        row = following;
    }

    if (combineTokens > 0U) {
        auto outHalfUb = ubPool.ReinterpretCast<half>();
        auto accumRowsUb = ubPool[4096].ReinterpretCast<float>();
        down_w4::SyncPipe<PIPE_MTE3, PIPE_MTE1>();
        DataCopy(accumRowsUb, accumL1, combineTokens * down_w4::kOutput);
        down_w4::SyncPipe<PIPE_MTE1, PIPE_V>();
        CastRowsF32ToHalf(outHalfUb, accumRowsUb, combineTokens);
        down_w4::SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(output, outHalfUb, combineTokens * down_w4::kOutput);
    } else if (downResultPending) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID7);
    }
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}

__aicore__ inline void RunMoeW3w4g64(const MoeExpertSwigluDownW3w4g64Tiling& plan, uint32_t moeFmt, GM_ADDR x,
                                     GM_ADDR gateWLoAddr, GM_ADDR gateWHiAddr, GM_ADDR gateScales, GM_ADDR inputScales,
                                     GM_ADDR routes, GM_ADDR downWeights, GM_ADDR downWHiAddr, GM_ADDR downScales,
                                     GM_ADDR expandedRowIdx, GM_ADDR probScales, GM_ADDR sharedExpert,
                                     GM_ADDR sharedGate, GM_ADDR slotMapAddr, GM_ADDR y)
{
    using namespace AscendC;
    using namespace detail;
    if (plan.rows == 0 || plan.rows > kRouteCapacity || plan.experts == 0 || plan.experts > kExpertCapacity)
        return;
    InitSocState();
    set_nd_para(1ULL);
    set_loop3_para(1ULL);
#ifdef MEGA_ENABLE_LEGACY_MOE_FMT
    if (moeFmt == 2U) {
        RunKernel<true, false>(plan, x, gateWLoAddr, gateWHiAddr, gateScales, inputScales, routes, downWeights,
                               downWHiAddr, downScales, expandedRowIdx, probScales, sharedExpert, sharedGate,
                               slotMapAddr, y);
    } else if (moeFmt == 1U) {
        RunKernel<false, false>(plan, x, gateWLoAddr, gateWHiAddr, gateScales, inputScales, routes, downWeights,
                                downWHiAddr, downScales, expandedRowIdx, probScales, sharedExpert, sharedGate,
                                slotMapAddr, y);
    } else
#else
    static_cast<void>(moeFmt);
#endif
    {
        RunKernel<false, true>(plan, x, gateWLoAddr, gateWHiAddr, gateScales, inputScales, routes, downWeights,
                               downWHiAddr, downScales, expandedRowIdx, probScales, sharedExpert, sharedGate,
                               slotMapAddr, y);
    }
}
} // namespace mega_moe
