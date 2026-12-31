// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "w8a8_prefill_cube.h"

namespace {
using namespace AscendC;
using namespace w8a8_prefill;

constexpr uint32_t kMaxBiasN = 8192U;
constexpr uint32_t kMaxScalePanels = kMaxBiasN / kTileN; // 64 panels = 64 KiB in L1
constexpr uint32_t kScaleSlotRows = kMaxSubs * kTileM;   // 256 rows
constexpr uint32_t kUbBudgetBytes = 118U * 1024U;

static_assert(768U * 1024U + kStreamBBanks * kBBankBytes + kMaxScalePanels * kTileN * sizeof(uint64_t) <= 1024U * 1024U,
              "MatmulW8a8Live L1 overflow");
static_assert(kMaxSubs * kTileElems * sizeof(half) + kMaxBiasN * sizeof(half) + kScaleSlotRows * sizeof(float) +
                      2U * kScaleSlotRows * sizeof(half) <=
                  kUbBudgetBytes,
              "MatmulW8a8Live UB overflow");

struct EpilogueOnlyStepper {
    DirectEpilogue<false>* ep;
    uint32_t mask;

    __aicore__ inline void Step(uint32_t bank)
    {
        if ((bank & mask) == 0U) {
            ep->StepOne();
        }
    }
};

__aicore__ inline void RunMatmulW8a8LiveDirect(GM_ADDR x, GM_ADDR packedX2, GM_ADDR bias, GM_ADDR x1Scale,
                                               GM_ADDR x2Scale, GM_ADDR y, const W8a8DenseTiling& plan,
                                               uint32_t liveRows)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    if (coreIdx >= coreNum) {
        return;
    }

    const uint32_t superM = (plan.k <= 2048U) ? (4U * kTileM) : (3U * kTileM);
    const uint32_t numSupers = (liveRows + superM - 1U) / superM;
    const uint32_t numNTiles = plan.n / kTileN;
    const bool splitByM = (numSupers >= coreNum);

    const uint32_t mStart = splitByM ? coreIdx : 0U;
    const uint32_t mStep = splitByM ? coreNum : 1U;
    const uint32_t nStart = splitByM ? 0U : coreIdx;
    const uint32_t nStep = splitByM ? 1U : coreNum;
    if (mStart >= numSupers || nStart >= numNTiles) {
        return;
    }

    SuperCube cube;
    cube.Init<768U, false, kMaxScalePanels, true>(x, x1Scale, plan.k);
    cube.SetWeight(packedX2, bias, x2Scale, plan.n);

    // UB: 64 KiB (4x16K outUb) + 16 KiB (biasUb) + 1 KiB (x1ScaleF) + 1 KiB (2x x1ScaleH) = 82 KiB <= 118 KiB
    LocalMemAllocator<Hardware::UB> ub;
    auto outUb = ub.Alloc<half>(kMaxSubs * kTileElems);
    auto biasUb = ub.Alloc<half>(kMaxBiasN);
    auto x1ScaleF = ub.Alloc<float>(kScaleSlotRows);
    auto x1ScaleH = ub.Alloc<half>(2U * kScaleSlotRows);

    GlobalTensor<half> yGm;
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y),
                        static_cast<uint64_t>(plan.m) * static_cast<uint64_t>(plan.n));

    cube.CacheAllScales();
    cube.CacheAllBias(biasUb);
    set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);

    LocalTensor<half> unusedBiasL1;
    DirectEpilogue<false> ep;
    ep.Init(outUb, x1ScaleH, biasUb, unusedBiasL1, yGm, plan.n, kScaleSlotRows);
    const uint32_t totalBanks = plan.k / kBankK;
    EpilogueOnlyStepper stepper{&ep, (totalBanks >= 16U) ? 3U : 1U};

    uint32_t curScalePing = 0U;
    bool scaleFBusy = false;
    for (uint32_t ms = mStart; ms < numSupers; ms += mStep) {
        const uint32_t m0 = ms * superM;
        const uint32_t rem = liveRows - m0;
        const uint32_t superCount = (rem < superM) ? rem : superM;

        cube.IssueSuperA<false>(m0, superCount, x1ScaleF, scaleFBusy);
        cube.PrimePanelRing(nStart * kTileN);
        // Overlap previous supertile's final panel epilogue + GM store with aL1 + bL1 DMA.
        ep.DrainAll();
        cube.FinishSuperA<false>(superCount, x1ScaleF, x1ScaleH[curScalePing * kScaleSlotRows]);
        scaleFBusy = true;

        for (uint32_t nt = nStart; nt < numNTiles; nt += nStep) {
            const uint32_t n0 = nt * kTileN;
            const bool hasNext = (nt + nStep < numNTiles);
            const uint32_t nextN0 = hasNext ? ((nt + nStep) * kTileN) : 0U;
            cube.ComputePanelStream(n0, hasNext, nextN0, stepper);
            ep.FixpipeDrainPanel(cube, nt, m0, n0, curScalePing, hasNext);
        }
        curScalePing ^= 1U;
    }

    ep.Finish();
    if (scaleFBusy) {
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    }
    PipeBarrier<PIPE_MTE3>();
    cube.DeinitDirectFix();
}
} // namespace

extern "C" __global__ __aicore__ void matmul_w8a8_live_local_lm(GM_ADDR x, GM_ADDR packed_x2, GM_ADDR bias,
                                                                GM_ADDR x1_scale, GM_ADDR x2_scale,
                                                                GM_ADDR last_live_row, GM_ADDR y, GM_ADDR workspace,
                                                                GM_ADDR tiling)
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
    if (GetBlockNum() == 0U || (x == nullptr) || (packed_x2 == nullptr) || (bias == nullptr) || (x1_scale == nullptr) ||
        (x2_scale == nullptr) || (last_live_row == nullptr) || (y == nullptr) || plan.m < 64U || plan.m > 8192U ||
        plan.m % w8a8::kPrefillRows != 0U || (plan.k != 2048U && plan.k != 4096U) ||
        (plan.n != 512U && plan.n != 2048U && plan.n != 4096U && plan.n != 8192U)) {
        return;
    }
    const int32_t last = w8a8::ReadInt32(last_live_row);
    if (last < 0 || static_cast<uint32_t>(last) >= plan.m) {
        return;
    }
    RunMatmulW8a8LiveDirect(x, packed_x2, bias, x1_scale, x2_scale, y, plan, static_cast<uint32_t>(last) + 1U);
}
