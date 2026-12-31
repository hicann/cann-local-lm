// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "w8a8_prefill_cube.h"

namespace w8a8_prefill {
template <class Producer>
__aicore__ inline void RunMatmulW8a8Live(GM_ADDR x, GM_ADDR packed_x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale,
                                         GM_ADDR y, const W8a8DenseTiling& plan, uint32_t liveRows, Producer& producer)
{
    const uint32_t coreIdx = GetBlockIdx();
    const uint32_t coreNum = GetBlockNum();
    if (coreIdx >= coreNum) {
        return;
    }

    SuperCube cube;
    cube.Init(x, x1_scale, plan.k);
    cube.SetWeight(packed_x2, bias, x2_scale, plan.n);

    // UB: 2x16 KiB (outUb) + 1 KiB (x1ScaleF) + 0.5 KiB (x1ScaleH) + 0.5 KiB (2x bias) = 34 KiB <= 118 KiB
    LocalMemAllocator<Hardware::UB> ub;
    auto outUb = ub.Alloc<half>(2U * kTileElems);
    auto x1ScaleF = ub.Alloc<float>(kMaxSubs * kTileM);
    auto x1ScaleH = ub.Alloc<half>(kMaxSubs * kTileM);
    auto biasUb = ub.Alloc<half>(2U * kTileN);

    GlobalTensor<half> yGm;
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y),
                        static_cast<uint64_t>(plan.m) * static_cast<uint64_t>(plan.n));

    uint32_t superM = cube.SuperRows();
    if constexpr (Producer::kFused) {
        producer.Init(ub, x1ScaleF);
        const uint32_t perCore = (liveRows + coreNum - 1U) / coreNum;
        if (perCore < superM) {
            superM = (perCore + kFracM - 1U) / kFracM * kFracM;
        }
    }
    const uint32_t numSupers = (liveRows + superM - 1U) / superM;
    const uint32_t numNTiles = plan.n / kTileN;
    const bool splitByM = Producer::kFused || (numSupers >= coreNum);

    const uint32_t mStart = splitByM ? coreIdx : 0U;
    const uint32_t mStep = splitByM ? coreNum : 1U;
    const uint32_t nStart = splitByM ? 0U : coreIdx;
    const uint32_t nStep = splitByM ? 1U : coreNum;

    constexpr uint16_t kBlockElems = 16U; // 32 B / sizeof(half)
    const uint16_t dstGap = static_cast<uint16_t>((plan.n - kTileN) / kBlockElems);

    uint32_t epPing = 0U;
    bool epMte3Busy[2] = {false, false};
    uint32_t metaPing = 0U;

    for (uint32_t ms = mStart; ms < numSupers; ms += mStep) {
        const uint32_t m0 = ms * superM;
        const uint32_t rem = liveRows - m0;
        const uint32_t superCount = (rem < superM) ? rem : superM;

        // Wait for any in-flight V reading x1ScaleH before overwriting x1ScaleH
        if constexpr (Producer::kFused) {
            producer.Prepare(m0, superCount, m0 + mStep * superM, superM, liveRows);
        }
        cube.LoadSuperA<Producer::kFused>(m0, superCount, x1ScaleF, x1ScaleH);
        const uint32_t activeSubs = cube.ActiveSubs();

        for (uint32_t nt = nStart; nt < numNTiles; nt += nStep) {
            const uint32_t n0 = nt * kTileN;
            auto biasSlot = biasUb[metaPing * kTileN];

            // Load weight scale (L1) and bias (UB) for this N-panel
            set_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);
            wait_flag(PIPE_FIX, PIPE_MTE2, EVENT_ID4);
            set_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID4);
            cube.LoadPanelMeta(n0, metaPing, biasSlot);
            set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID4);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

            // Cube K-reduction into cL0[0 .. activeSubs-1]
            cube.ComputePanel(n0, producer);

            set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID4);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);

            for (uint32_t s = 0U; s < activeSubs; ++s) {
                const uint32_t rows = cube.SubRows(s);
                const uint32_t subM0 = m0 + s * kTileM;
                auto ubSlot = outUb[epPing * kTileElems];

                cube.FixpipeSubToL1(s, metaPing, epPing);
                Set45<PIPE_FIX, PIPE_MTE1>(epPing);

                if (epMte3Busy[epPing]) {
                    Wait45<PIPE_MTE3, PIPE_MTE1>(epPing);
                    epMte3Busy[epPing] = false;
                }
                Wait45<PIPE_FIX, PIPE_MTE1>(epPing);
                cube.CopyL1ToUb(ubSlot, epPing, rows);
                Set45<PIPE_MTE1, PIPE_FIX>(epPing);
                Set45<PIPE_MTE1, PIPE_V>(epPing);

                Wait45<PIPE_MTE1, PIPE_V>(epPing);
                auto* ubPtr = reinterpret_cast<__ubuf__ half*>(ubSlot.GetPhyAddr());
                auto* scPtr = reinterpret_cast<__ubuf__ half*>(x1ScaleH[s * kTileM].GetPhyAddr());
                auto* bPtr = reinterpret_cast<__ubuf__ half*>(biasSlot.GetPhyAddr());
                VF_CALL<EpilogueN128VF>(ubPtr, ubPtr, scPtr, bPtr, static_cast<uint16_t>(rows));
                Set45<PIPE_V, PIPE_MTE3>(epPing);

                Wait45<PIPE_V, PIPE_MTE3>(epPing);
                const DataCopyParams storeCopy{static_cast<uint16_t>(rows), kTileN / kBlockElems, 0U, dstGap};
                DataCopy(yGm[static_cast<uint64_t>(subM0) * plan.n + n0], ubSlot, storeCopy);
                Set45<PIPE_MTE3, PIPE_MTE1>(epPing);
                epMte3Busy[epPing] = true;

                Wait45<PIPE_MTE1, PIPE_FIX>(epPing);
                epPing ^= 1U;
            }
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            metaPing ^= 1U;
        }
    }

    if (epMte3Busy[0]) {
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID4);
    }
    if (epMte3Busy[1]) {
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
    }
    PipeBarrier<PIPE_MTE3>();
}
} // namespace w8a8_prefill
