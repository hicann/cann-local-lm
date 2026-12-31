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

constexpr uint32_t kAValues = kFractal * kRank;
constexpr uint32_t kBValues = kRank * kUpTileColumns; // 32768 half (64 KiB)
static_assert(kResidual % kUpTileColumns == 0);
static_assert(kFractal == kUpWeightFractal);

template <HardEvent Ev>
__aicore__ inline void SetRingEv(uint32_t ring)
{
    if (ring == 0U) {
        SetFlag<Ev>(EVENT_ID4);
    } else if (ring == 1U) {
        SetFlag<Ev>(EVENT_ID5);
    } else {
        SetFlag<Ev>(EVENT_ID6);
    }
}

template <HardEvent Ev>
__aicore__ inline void WaitRingEv(uint32_t ring)
{
    if (ring == 0U) {
        WaitFlag<Ev>(EVENT_ID4);
    } else if (ring == 1U) {
        WaitFlag<Ev>(EVENT_ID5);
    } else {
        WaitFlag<Ev>(EVENT_ID6);
    }
}

// 3-slot x 256 KiB L1 ring buffer for PackedWeights=true (64 tiles of 64 KiB = 16 slabs of 256 KiB)
__aicore__ inline void ProjectUpPackedRing(GM_ADDR activation, GM_ADDR weight, GM_ADDR output, uint32_t rows)
{
    constexpr uint32_t kTiles = kResidual / kUpTileColumns;       // 64
    constexpr uint32_t kSlabTiles = 4U;                           // 4 x 64 KiB = 256 KiB
    constexpr uint32_t kSlabs = kTiles / kSlabTiles;              // 16
    constexpr uint32_t kSlabElems = kSlabTiles * kBValues;        // 131072 half (256 KiB)
    constexpr uint32_t kRingSlots = 3U;                           // 3 x 256 KiB = 768 KiB L1
    constexpr uint32_t kAccTile = 2U * kFractal * kUpTileColumns; // 4096 half-view (8 KiB L0C)
    static_assert(kTiles % kSlabTiles == 0);

    GlobalTensor<half> x, w, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(activation), static_cast<uint64_t>(rows) * kRank);
    w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight), static_cast<uint64_t>(kRank) * kResidual);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output), static_cast<uint64_t>(rows) * kResidual);

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    // L1: 8 KiB a1 + 768 KiB b1Ring = 776 KiB <= 1024 KiB
    auto a1 = l1.Alloc<TPosition::A1, half, kAValues>();
    auto b1Ring = l1.Alloc<TPosition::B1, half, kRingSlots * kSlabElems>();
    auto a2 = l0a.Alloc<TPosition::A2, half, kAValues>();
    auto b2 = l0b.Alloc<TPosition::B2, half, kBValues>();
    auto accumulator = l0c.Alloc<TPosition::CO1, half, 2U * kAccTile>();

    LoadData2DParams loadA{};
    loadA.repeatTimes = kRank / kFractal;
    loadA.srcStride = 1;
    LoadData2DParams loadB{};
    loadB.repeatTimes = kBValues / (kFractal * kFractal); // 128
    loadB.srcStride = 1;
    MmadParams multiply{};
    multiply.m = kFractal;
    multiply.n = kUpTileColumns;
    multiply.k = kRank;
    multiply.cmatrixInitVal = true;
    FixpipeParamsV220 store{};
    store.mSize = rows;
    store.nSize = kUpTileColumns;
    store.srcStride = kFractal;
    store.dstStride = kResidual;
    store.ndNum = 1;

    // 256 KiB contiguous burst: 8 blocks x 32 KiB (1024 x 32B)
    const DataCopyParams copySlab{8U, 1024U, 0U, 0U};

    // Load activation once into L0A
    DataCopy(a1, x, ProjectionPack(rows, kRank, kRank, kFractal));
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    LoadData(a2, a1, loadA);
    SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);

    // Prime 3 slabs into L1 ring
    for (uint32_t s = 0; s < kRingSlots; ++s) {
        DataCopy(b1Ring[s * kSlabElems], w[static_cast<uint64_t>(s) * kSlabElems], copySlab);
        SetRingEv<HardEvent::MTE2_MTE1>(s);
    }

    SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
    SetFlag<HardEvent::FIX_M>(EVENT_ID2);
    SetFlag<HardEvent::FIX_M>(EVENT_ID3);

    for (uint32_t s = 0; s < kSlabs; ++s) {
        const uint32_t ring = s % kRingSlots;
        WaitRingEv<HardEvent::MTE2_MTE1>(ring);
        const uint32_t slabBase = ring * kSlabElems;
        for (uint32_t lt = 0; lt < kSlabTiles; ++lt) {
            const uint32_t tile = s * kSlabTiles + lt;
            const uint32_t cSlot = tile & 1U;
            const event_t cEv = (cSlot == 0U) ? EVENT_ID2 : EVENT_ID3;
            auto dot = accumulator[cSlot * kAccTile];

            WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
            LoadData(b2, b1Ring[slabBase + lt * kBValues], loadB);
            SetFlag<HardEvent::MTE1_M>(EVENT_ID0);

            WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
            WaitFlag<HardEvent::FIX_M>(cEv);
            Mmad(dot, a2, b2, multiply);
            SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
            SetFlag<HardEvent::M_FIX>(cEv);

            WaitFlag<HardEvent::M_FIX>(cEv);
            Fixpipe<half, half, CFG_ROW_MAJOR>(y[static_cast<uint64_t>(tile) * kUpTileColumns], dot, store);
            SetFlag<HardEvent::FIX_M>(cEv);
        }
        if (s + kRingSlots < kSlabs) {
            SetRingEv<HardEvent::MTE1_MTE2>(ring);
            WaitRingEv<HardEvent::MTE1_MTE2>(ring);
            const uint32_t nextS = s + kRingSlots;
            DataCopy(b1Ring[ring * kSlabElems], w[static_cast<uint64_t>(nextS) * kSlabElems], copySlab);
            SetRingEv<HardEvent::MTE2_MTE1>(ring);
        }
    }

    WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID2);
    WaitFlag<HardEvent::FIX_M>(EVENT_ID3);
    PipeBarrier<PIPE_FIX>();
}

template <bool PackedWeights>
__aicore__ inline void ProjectUp(GM_ADDR activation, GM_ADDR weight, GM_ADDR output, uint32_t rows)
{
    if constexpr (PackedWeights) {
        ProjectUpPackedRing(activation, weight, output, rows);
        return;
    }
    GlobalTensor<half> x, w, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(activation), static_cast<uint64_t>(rows) * kRank);
    w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight), static_cast<uint64_t>(kRank) * kResidual);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output), static_cast<uint64_t>(rows) * kResidual);

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a1 = l1.Alloc<TPosition::A1, half, kAValues>();
    auto b1 = l1.Alloc<TPosition::B1, half, kBValues>();
    auto a2 = l0a.Alloc<TPosition::A2, half, kAValues>();
    auto b2 = l0b.Alloc<TPosition::B2, half, kBValues>();
    auto accumulator = l0c.Alloc<TPosition::CO1, half, 2 * kFractal * kUpTileColumns>();

    LoadData2DParams loadA{};
    loadA.repeatTimes = kRank / kFractal;
    loadA.srcStride = 1;
    LoadData2dTransposeParams loadB{};
    loadB.repeatTimes = kUpTileColumns / kFractal;
    loadB.srcStride = kRank / kFractal;
    MmadParams multiply{};
    multiply.m = kFractal;
    multiply.n = kUpTileColumns;
    multiply.k = kRank;
    multiply.cmatrixInitVal = true;
    FixpipeParamsV220 store{};
    store.mSize = rows;
    store.nSize = kUpTileColumns;
    store.srcStride = kFractal;
    store.dstStride = kResidual;
    store.ndNum = 1;

    DataCopy(a1, x, ProjectionPack(rows, kRank, kRank, kFractal));
    ProjectionFence<HardEvent::MTE2_MTE1>();
    LoadData(a2, a1, loadA);
    const auto packB = ProjectionPack(kRank, kUpTileColumns, kResidual, kRank);
    for (uint32_t column = GetBlockIdx() * kUpTileColumns; column < kResidual;
         column += GetBlockNum() * kUpTileColumns) {
        DataCopy(b1, w[column], packB);
        ProjectionFence<HardEvent::MTE2_MTE1>();
        for (uint32_t inner = 0; inner < kRank; inner += kFractal) {
            LoadDataWithTranspose(b2[inner * kUpTileColumns], b1[inner * kFractal], loadB);
        }
        ProjectionFence<HardEvent::MTE1_M>();
        Mmad(accumulator, a2, b2, multiply);
        ProjectionFence<HardEvent::M_FIX>();
        Fixpipe<half, half, CFG_ROW_MAJOR>(y[column], accumulator, store);
        // Full barrier: drain Fixpipe GM store before reusing L0C/L1 buffers for next column tile.
        PipeBarrier<PIPE_ALL>();
    }
}

__aicore__ inline void ProjectUpPipelined(GM_ADDR activation, GM_ADDR weight, GM_ADDR output, uint32_t rows)
{
    constexpr uint32_t columns = kUpPipelineColumns;
    constexpr uint32_t weightTile = kRank * columns;
    constexpr uint32_t accumulatorTile = 2 * kFractal * columns;
    constexpr uint32_t tiles = kResidual / columns;
    static_assert(2 * weightTile * sizeof(half) == 64 * 1024);
    GlobalTensor<half> x, w, y;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(activation), static_cast<uint64_t>(rows) * kRank);
    w.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight), static_cast<uint64_t>(kRank) * kResidual);
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output), static_cast<uint64_t>(rows) * kResidual);

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a1 = l1.Alloc<TPosition::A1, half, kAValues>();
    auto a2 = l0a.Alloc<TPosition::A2, half, kAValues>();
    auto b2 = l0b.Alloc<TPosition::B2, half, 2 * weightTile>();
    auto accumulator = l0c.Alloc<TPosition::CO1, half, 2 * accumulatorTile>();

    LoadData2DParams loadA{};
    loadA.repeatTimes = kRank / kFractal;
    loadA.srcStride = 1;
    LoadData2DParams loadB{};
    loadB.repeatTimes = weightTile / (kFractal * kFractal);
    loadB.srcStride = 1;
    MmadParams multiply{};
    multiply.m = kFractal;
    multiply.n = columns;
    multiply.k = kRank;
    multiply.cmatrixInitVal = true;
    FixpipeParamsV220 store{};
    store.mSize = rows;
    store.nSize = columns;
    store.srcStride = kFractal;
    store.dstStride = kResidual;
    store.ndNum = 1;

    DataCopy(a1, x, ProjectionPack(rows, kRank, kRank, kFractal));
    ProjectionFence<HardEvent::MTE2_MTE1>();
    LoadData(a2, a1, loadA);
    ProjectionFence<HardEvent::MTE1_M>();
    for (uint32_t tile = 0; tile < tiles; ++tile) {
        const auto slot = tile & 1U;
        const auto event = slot == 0 ? EVENT_ID2 : EVENT_ID3;
        const auto weights = b2[slot * weightTile];
        const auto dot = accumulator[slot * accumulatorTile];
        if (tile >= 2)
            WaitFlag<HardEvent::M_MTE2>(event);
        LoadData(weights, w[static_cast<uint64_t>(tile) * weightTile], loadB);
        SetFlag<HardEvent::MTE2_M>(event);
        if (tile >= 2)
            WaitFlag<HardEvent::FIX_M>(event);
        WaitFlag<HardEvent::MTE2_M>(event);
        Mmad(dot, a2, weights, multiply);
        if (tile + 2 < tiles)
            SetFlag<HardEvent::M_MTE2>(event);
        SetFlag<HardEvent::M_FIX>(event);
        WaitFlag<HardEvent::M_FIX>(event);
        Fixpipe<half, half, CFG_ROW_MAJOR>(y[static_cast<uint64_t>(tile) * columns], dot, store);
        if (tile + 2 < tiles)
            SetFlag<HardEvent::FIX_M>(event);
    }
    PipeBarrier<PIPE_FIX>();
}

} // namespace

extern "C" __global__ __aicore__ void mhc_up_proj_local_lm(GM_ADDR activation, GM_ADDR weight, GM_ADDR output,
                                                           GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    InitSocState();
    REGISTER_TILING_DEFAULT(Qwen4HcUpTiling);
    GET_TILING_DATA(plan, tiling);
    (void)workspace;
    if (plan.packedWeights == kUpPackingPipelined) {
        ProjectUpPipelined(activation, weight, output, plan.rows);
    } else if (plan.packedWeights) {
        ProjectUp<true>(activation, weight, output, plan.rows);
    } else {
        ProjectUp<false>(activation, weight, output, plan.rows);
    }
}
