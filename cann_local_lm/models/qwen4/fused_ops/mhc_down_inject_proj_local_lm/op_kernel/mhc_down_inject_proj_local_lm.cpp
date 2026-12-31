// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_hc_contract.h"
#include "qwen4_hc_projection_cube.h"

namespace {
using namespace AscendC;
using namespace qwen4_hc;

template <HardEvent Ev>
__aicore__ inline void SetRingEv(uint32_t ring)
{
    if (ring == 0U) {
        SetFlag<Ev>(EVENT_ID4);
    } else if (ring == 1U) {
        SetFlag<Ev>(EVENT_ID5);
    } else if (ring == 2U) {
        SetFlag<Ev>(EVENT_ID6);
    } else {
        SetFlag<Ev>(EVENT_ID7);
    }
}

template <HardEvent Ev>
__aicore__ inline void WaitRingEv(uint32_t ring)
{
    if (ring == 0U) {
        WaitFlag<Ev>(EVENT_ID4);
    } else if (ring == 1U) {
        WaitFlag<Ev>(EVENT_ID5);
    } else if (ring == 2U) {
        WaitFlag<Ev>(EVENT_ID6);
    } else {
        WaitFlag<Ev>(EVENT_ID7);
    }
}

// 4-slot L1 ring-buffered ProjectDownBlock:
// Block 0 (TileInner=256, cols=128): 32 tiles, 4 x (8 KiB a + 64 KiB b) = 288 KiB L1 <= 1024 KiB.
// Block 1 (TileInner=128, cols=144): 64 tiles, 4 x (4 KiB a + 36 KiB b) = 160 KiB L1 <= 1024 KiB.
// Double-buffered L0A (2 x aValues <= 16 KiB), single L0B (<= 64 KiB), resident L0C FP32 accumulator.
template <uint32_t TileInner, uint32_t OutputStride, bool IncludeInjection = false>
__aicore__ inline void ProjectDownBlockRing(GM_ADDR activation, GM_ADDR weight, GM_ADDR injection, GM_ADDR output,
                                            uint32_t rows, uint32_t column)
{
    constexpr uint32_t kRingSlots = 4U;
    constexpr uint32_t columns = kDownTileColumns + (IncludeInjection ? kGateStride : 0U);
    constexpr uint32_t aValues = kFractal * TileInner;
    constexpr uint32_t bValues = TileInner * columns;
    constexpr uint32_t tiles = kResidual / TileInner;
    static_assert(kResidual % TileInner == 0 && TileInner % kFractal == 0 && bValues * sizeof(half) <= 64 * 1024);

    GlobalTensor<half> x, w, inject, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(activation), static_cast<uint64_t>(rows) * kResidual);
    w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight), static_cast<uint64_t>(kResidual) * kRank);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output), static_cast<uint64_t>(rows) * OutputStride);
    if constexpr (IncludeInjection) {
        inject.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(injection),
                               static_cast<uint64_t>(kResidual) * kGateStride);
    }

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a1Ring = l1.Alloc<TPosition::A1, half, kRingSlots * aValues>();
    auto b1Ring = l1.Alloc<TPosition::B1, half, kRingSlots * bValues>();
    auto a2 = l0a.Alloc<TPosition::A2, half, aValues>();
    auto b2 = l0b.Alloc<TPosition::B2, half, bValues>();
    // The FP16 Fixpipe view uses a physical FP32 accumulator.
    auto accumulator = l0c.Alloc<TPosition::CO1, half, 2U * kFractal * columns>();

    LoadData2DParams loadA{};
    loadA.repeatTimes = TileInner / kFractal;
    loadA.srcStride = 1;
    LoadData2dTransposeParams loadB{};
    loadB.repeatTimes = columns / kFractal;
    loadB.srcStride = TileInner / kFractal;
    MmadParams multiply{};
    multiply.m = kFractal;
    multiply.n = columns;
    multiply.k = TileInner;
    FixpipeParamsV220 store{};
    store.mSize = rows;
    store.nSize = columns;
    store.srcStride = kFractal;
    store.dstStride = OutputStride;
    store.ndNum = 1;

    const auto packA = ProjectionPack(rows, TileInner, kResidual, kFractal);
    const auto packB = ProjectionPack(TileInner, kDownTileColumns, kRank, TileInner);
    const auto packInject = ProjectionPack(TileInner, kGateStride, kGateStride, TileInner);

    // Prime 4 K-tiles into L1 ring
    for (uint32_t t = 0; t < kRingSlots; ++t) {
        const uint32_t offset = t * TileInner;
        DataCopy(a1Ring[t * aValues], x[offset], packA);
        DataCopy(b1Ring[t * bValues], w[static_cast<uint64_t>(offset) * kRank + column], packB);
        if constexpr (IncludeInjection) {
            DataCopy(b1Ring[t * bValues + kDownTileColumns * TileInner],
                     inject[static_cast<uint64_t>(offset) * kGateStride], packInject);
        }
        SetRingEv<HardEvent::MTE2_MTE1>(t);
    }

    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);

    for (uint32_t t = 0; t < tiles; ++t) {
        const uint32_t ring = t % kRingSlots;
        const uint32_t aBase = ring * aValues;
        const uint32_t bBase = ring * bValues;

        WaitRingEv<HardEvent::MTE2_MTE1>(ring);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);

        LoadData(a2, a1Ring[aBase], loadA);
        for (uint32_t inner = 0; inner < TileInner; inner += kFractal) {
            LoadDataWithTranspose(b2[inner * columns], b1Ring[bBase + inner * kFractal], loadB);
        }
        SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

        // Immediately re-issue next K-tile into this L1 ring slot once MTE1 finishes reading it!
        if (t + kRingSlots < tiles) {
            SetRingEv<HardEvent::MTE1_MTE2>(ring);
            WaitRingEv<HardEvent::MTE1_MTE2>(ring);
            const uint32_t nextOff = (t + kRingSlots) * TileInner;
            DataCopy(a1Ring[aBase], x[nextOff], packA);
            DataCopy(b1Ring[bBase], w[static_cast<uint64_t>(nextOff) * kRank + column], packB);
            if constexpr (IncludeInjection) {
                DataCopy(b1Ring[bBase + kDownTileColumns * TileInner],
                         inject[static_cast<uint64_t>(nextOff) * kGateStride], packInject);
            }
            SetRingEv<HardEvent::MTE2_MTE1>(ring);
        }

        WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
        multiply.cmatrixInitVal = (t == 0U);
        Mmad(accumulator, a2, b2, multiply);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    }

    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    Fixpipe<half, half, CFG_ROW_MAJOR>(y[column], accumulator, store);
    PipeBarrier<PIPE_FIX>();
}

} // namespace

extern "C" __global__ __aicore__ void mhc_down_inject_proj_local_lm(GM_ADDR activation, GM_ADDR weight,
                                                                    GM_ADDR injection, GM_ADDR output,
                                                                    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4HcProjectionTiling);
    GET_TILING_DATA(plan, tiling);
    (void)workspace;
    if (GetBlockIdx() == 0) {
        ProjectDownBlockRing<kDownFirstTileInner, kCombinedStride, false>(activation, weight, nullptr, output,
                                                                          plan.rows, 0);
    } else {
        ProjectDownBlockRing<kDownSecondTileInner, kCombinedStride, true>(activation, weight, injection, output,
                                                                          plan.rows, kDownTileColumns);
    }
}
