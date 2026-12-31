// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qsa_gate_rows.h"
#include "w8a8_prefill_cube.h"

namespace {
using namespace AscendC;
using namespace w8a8_prefill;
using qsa_gate::GateRows;
using qsa_gate::kRows;
using qsa_gate::kTile;
using qsa_gate::kWidth;

constexpr uint32_t kOutput = 2048U;
constexpr uint32_t kMinRows = 128U;
constexpr uint32_t kMaxRows = 8192U;
constexpr uint32_t kSuperSubs = 3U;
constexpr uint32_t kSuperRows = kSuperSubs * kTileM; // 192 rows resident in L1 (768 KiB)
constexpr uint32_t kNumPanels = kOutput / kTileN;    // 16 N-panels
constexpr uint32_t kBatchesPerPanel = 6U;            // 6 x 2 rows = 12 rows/panel -> 192 rows / 16 panels
constexpr uint32_t kUbBudgetBytes = 118U * 1024U;

static_assert(kOutput * sizeof(half) == kWidth, "A8 and FP16 output rows must have equal byte widths");
static_assert(kWidth / kBankK == 16U, "K=4096 must span 16 K-banks");
static_assert(kBatchesPerPanel * kRows * kNumPanels == kSuperRows,
              "Each 16-panel N sweep must cover one 192-row supertile");
static_assert(kSuperSubs * kTileM * kWidth + kBBanks * kBBankBytes + kOutput * sizeof(uint64_t) +
                      kOutput * sizeof(half) <=
                  1024U * 1024U,
              "QsaGateW8a8Live L1 overflow");
// UB: 48 KiB (3x16K outUb) + 64 KiB (2x16K x/a8 alias + 2x16K gate) + 0.75 KiB (x1ScaleF)
//   + 0.75 KiB (2x x1ScaleH) + 0.5 KiB (2x biasUb) = 114.0 KiB <= 118 KiB
static_assert(kSuperSubs * kTileElems * sizeof(half) + 4U * kTile * sizeof(half) + kSuperRows * sizeof(float) +
                      2U * kSuperRows * sizeof(half) + 2U * kTileN * sizeof(half) <=
                  kUbBudgetBytes,
              "QsaGateW8a8Live UB overflow");

// Every core owns a disjoint stripe of supertiles. Before a stripe is projected its output bytes hold
// the quantized input; IssueSuperA consumes the entire stripe into L1 before the first output DMA.
// Only the core's *next* stripe is produced in parallel with Cube.
class GateProducer {
public:
    __aicore__ inline void Init(LocalMemAllocator<Hardware::UB>& ub, const LocalTensor<float>& scales,
                                GM_ADDR attention, GM_ADDR gate, GM_ADDR output, uint32_t rows)
    {
        const uint64_t total = static_cast<uint64_t>(rows) * kWidth;
        attention_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(attention), total);
        gate_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gate), total);
        codes_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(output), total);
        x_ = ub.Alloc<half>(2U * kTile);
        g_ = ub.Alloc<half>(2U * kTile);
        scales_ = scales;
    }

    __aicore__ inline void BeginTarget(uint32_t base, uint32_t count)
    {
        curBase_ = base;
        target_ = count;
        produced_ = 0U;
    }

    __aicore__ inline void StepBatch()
    {
        if (produced_ < target_) {
            IssuePair(produced_);
            produced_ += kRows;
        }
    }

    __aicore__ inline void DrainAndWait()
    {
        while (produced_ < target_) {
            IssuePair(produced_);
            produced_ += kRows;
        }
        for (uint32_t slot = 0U; slot < 2U; ++slot) {
            if (busy_[slot]) {
                Wait45<PIPE_MTE3, PIPE_MTE2>(slot);
                busy_[slot] = false;
            }
        }
    }

private:
    __aicore__ inline void IssuePair(uint32_t rowInTile)
    {
        const uint32_t slot = ping_;
        ping_ ^= 1U;
        const uint32_t offset = slot * kTile;
        const uint32_t remaining = target_ - rowInTile;
        const uint32_t count = (remaining == 1U) ? kWidth : kTile;
        const uint64_t gm = static_cast<uint64_t>(curBase_ + rowInTile) * kWidth;
        if (busy_[slot]) {
            Wait45<PIPE_MTE3, PIPE_MTE2>(slot);
            busy_[slot] = false;
        }
        DataCopy(x_[offset], attention_[gm], count);
        DataCopy(g_[offset], gate_[gm], count);
        Set45<PIPE_MTE2, PIPE_V>(slot);
        Wait45<PIPE_MTE2, PIPE_V>(slot);
        auto* xPtr = reinterpret_cast<__ubuf__ half*>(x_[offset].GetPhyAddr());
        auto* gPtr = reinterpret_cast<__ubuf__ half*>(g_[offset].GetPhyAddr());
        auto* sPtr = reinterpret_cast<__ubuf__ float*>(scales_[rowInTile].GetPhyAddr());
        if (remaining == 1U) {
            VF_CALL<GateRows<1U>>(xPtr, gPtr, sPtr);
        } else {
            VF_CALL<GateRows<kRows>>(xPtr, gPtr, sPtr);
        }
        PipeBarrier<PIPE_V>();
        // x_[offset] is dead after GateRows; reuse its lower 8 KiB as the INT8 staging buffer.
        auto a8Slot = x_[offset].ReinterpretCast<int8_t>();
        Cast(a8Slot, g_[offset], RoundMode::CAST_RINT, count);
        Set45<PIPE_V, PIPE_MTE3>(slot);
        Wait45<PIPE_V, PIPE_MTE3>(slot);
        DataCopy(codes_[gm], a8Slot, count);
        Set45<PIPE_MTE3, PIPE_MTE2>(slot);
        busy_[slot] = true;
    }

    GlobalTensor<half> attention_;
    GlobalTensor<half> gate_;
    GlobalTensor<int8_t> codes_;
    LocalTensor<half> x_;
    LocalTensor<half> g_;
    LocalTensor<float> scales_;
    uint32_t ping_ = 0U;
    bool busy_[2] = {false, false};
    uint32_t curBase_ = 0U;
    uint32_t target_ = 0U;
    uint32_t produced_ = 0U;
};

struct QsaFusedStepper {
    GateProducer* producer;
    DirectEpilogue<true>* epilogue;

    __aicore__ inline void Step(uint32_t bank)
    {
        // Interleave 6 producer pairs (banks 0,2,5,8,10,13) and 3 epilogue subs (banks 1,6,11).
        if (bank == 0U || bank == 2U || bank == 5U || bank == 8U || bank == 10U || bank == 13U) {
            producer->StepBatch();
        } else if (bank == 1U || bank == 6U || bank == 11U) {
            epilogue->StepOne();
        }
    }
};

__aicore__ inline void RunQsaGateW8a8LiveDirect(GM_ADDR attention, GM_ADDR gate, GM_ADDR packedX2, GM_ADDR bias,
                                                GM_ADDR x2Scale, GM_ADDR y, const W8a8DenseTiling& plan,
                                                uint32_t liveRows)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    if (coreIdx >= coreNum) {
        return;
    }

    uint32_t superM = kSuperRows;
    const uint32_t perCore = (liveRows + coreNum - 1U) / coreNum;
    if (perCore < superM) {
        superM = ((perCore + kFracM - 1U) / kFracM) * kFracM;
    }
    const uint32_t numSupers = (liveRows + superM - 1U) / superM;
    if (coreIdx >= numSupers) {
        return;
    }

    SuperCube cube;
    cube.Init<768U, false, kNumPanels, true>(y, nullptr, kWidth);
    auto biasL1 = cube.AllocateMeta(kOutput);
    cube.SetWeight(packedX2, bias, x2Scale, kOutput);

    LocalMemAllocator<Hardware::UB> ub;
    auto outUb = ub.Alloc<half>(kSuperSubs * kTileElems);
    auto x1ScaleF = ub.Alloc<float>(kSuperRows);
    auto x1ScaleH = ub.Alloc<half>(2U * kSuperRows);
    auto biasUb = ub.Alloc<half>(2U * kTileN);

    GlobalTensor<half> yGm;
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y),
                        static_cast<uint64_t>(plan.m) * static_cast<uint64_t>(kOutput));

    GateProducer producer;
    producer.Init(ub, x1ScaleF, attention, gate, y, plan.m);

    cube.CacheAllScales();
    cube.CacheAllBias(biasL1);
    set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

    DirectEpilogue<true> ep;
    ep.Init(outUb, x1ScaleH, biasUb, biasL1, yGm, kOutput, kSuperRows);
    QsaFusedStepper stepper{&producer, &ep};

    // Prime this core's first supertile into GM y[m0..m0+count) and x1ScaleF[0..count).
    const uint32_t firstM0 = coreIdx * superM;
    const uint32_t firstRem = liveRows - firstM0;
    producer.BeginTarget(firstM0, (firstRem < superM) ? firstRem : superM);
    producer.DrainAndWait();

    uint32_t curScalePing = 0U;
    for (uint32_t ms = coreIdx; ms < numSupers; ms += coreNum) {
        const uint32_t m0 = ms * superM;
        const uint32_t rem = liveRows - m0;
        const uint32_t superCount = (rem < superM) ? rem : superM;

        if (ms > coreIdx) {
            producer.DrainAndWait();
        }
        cube.IssueSuperA<true>(m0, superCount, x1ScaleF, false);
        cube.PrimePanelRing(0U);
        // Overlap previous supertile's final panel epilogue + GM store with aL1 + bL1 DMA.
        ep.DrainAll();
        cube.FinishSuperA<true>(superCount, x1ScaleF, x1ScaleH[curScalePing * kSuperRows]);

        const uint32_t nextBase = (ms + coreNum) * superM;
        if (nextBase < liveRows) {
            const uint32_t nextRem = liveRows - nextBase;
            producer.BeginTarget(nextBase, (nextRem < superM) ? nextRem : superM);
        } else {
            producer.BeginTarget(0U, 0U);
        }

        for (uint32_t nt = 0U; nt < kNumPanels; ++nt) {
            const uint32_t n0 = nt * kTileN;
            const bool hasNext = (nt + 1U < kNumPanels);
            const uint32_t nextN0 = hasNext ? ((nt + 1U) * kTileN) : 0U;
            cube.ComputePanelStream(n0, hasNext, nextN0, stepper);
            ep.FixpipeDrainPanel(cube, nt, m0, n0, curScalePing);
        }
        curScalePing ^= 1U;
    }

    producer.DrainAndWait();
    ep.Finish();
    PipeBarrier<PIPE_MTE3>();
    cube.DeinitDirectFix();
}
} // namespace

extern "C" __global__ __aicore__ void qsa_gate_w8a8_live_local_lm(GM_ADDR attention, GM_ADDR gate, GM_ADDR packed_x2,
                                                                  GM_ADDR bias, GM_ADDR x2_scale, GM_ADDR last_live_row,
                                                                  GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    REGISTER_TILING_DEFAULT(W8a8DenseTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if (GetBlockNum() == 0U || plan.m < kMinRows || plan.m > kMaxRows || (plan.m % kMinRows) != 0U ||
        plan.k != kWidth || plan.n != kOutput || !attention || !gate || !packed_x2 || !bias || !x2_scale ||
        !last_live_row || !y) {
        return;
    }
    const int32_t last = w8a8::ReadInt32(last_live_row);
    if (last < 0 || static_cast<uint32_t>(last) >= plan.m) {
        return;
    }
    RunQsaGateW8a8LiveDirect(attention, gate, packed_x2, bias, x2_scale, y, plan, static_cast<uint32_t>(last) + 1U);
}
