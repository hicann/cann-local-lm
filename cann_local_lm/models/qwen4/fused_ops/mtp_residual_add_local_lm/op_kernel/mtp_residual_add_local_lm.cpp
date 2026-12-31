// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_hc_common.h"
#include "mtp_residual_add_tiling.h"

#include <cce_aicore_intrinsics.h>

namespace {
using namespace AscendC;
using namespace qwen4_hc;

constexpr uint32_t kSlots = 3U;
constexpr uint32_t kRowsPerTile = 2U;
constexpr uint32_t kLiveUbElems = 8U;
constexpr uint32_t kStreamTileElems = kRowsPerTile * kResidual;
constexpr uint32_t kTokenTileElems = kRowsPerTile * kHidden;
constexpr uint32_t kUbBudgetBytes = 128U * 1024U;
constexpr uint32_t kUbUsedBytes = kSlots * kStreamTileElems * sizeof(half) + kSlots * kTokenTileElems * sizeof(half) +
                                  kLiveUbElems * sizeof(int32_t);
static_assert(kUbUsedBytes <= kUbBudgetBytes, "KirinX90 UB capacity (128 KiB)");

// Compile-time immediate flag helpers (guarantees 0 register-form WAIT_FLAG.*.S / WAIT_FLAG Xr).
__aicore__ inline void WaitMte3Mte2Slot(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    } else if (slot == 1U) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    } else {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    }
}

__aicore__ inline void SetMte3Mte2Slot(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    } else if (slot == 1U) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    } else {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    }
}

__aicore__ inline void SetMte2VSlot(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    } else if (slot == 1U) {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    } else {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    }
}

__aicore__ inline void WaitMte2VSlot(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    } else if (slot == 1U) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    } else {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    }
}

__aicore__ inline void SetVMte3Slot(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    } else if (slot == 1U) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    }
}

__aicore__ inline void WaitVMte3Slot(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    } else if (slot == 1U) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    } else {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    }
}

__aicore__ inline void IssueTileLoad(LocalTensor<half> streamsPool, LocalTensor<half> tokenPool, GlobalTensor<half> h,
                                     GlobalTensor<half> t, uint32_t rowBegin, uint32_t localCount, uint32_t tile)
{
    const uint32_t slot = tile % kSlots;
    const uint32_t off = tile * kRowsPerTile;
    const uint32_t rows = ((localCount - off) < kRowsPerTile) ? (localCount - off) : kRowsPerTile;
    const uint64_t absRow = static_cast<uint64_t>(rowBegin + off);
    WaitMte3Mte2Slot(slot);
    DataCopy(streamsPool[slot * kStreamTileElems], h[absRow * kResidual], rows * kResidual);
    DataCopy(tokenPool[slot * kTokenTileElems], t[absRow * kHidden], rows * kHidden);
    SetMte2VSlot(slot);
}
} // namespace

extern "C" __global__ __aicore__ void mtp_residual_add_local_lm(GM_ADDR hidden, GM_ADDR token, GM_ADDR lastLiveRow,
                                                                GM_ADDR residual, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(MtpResidualAddTiling);
    GET_TILING_DATA(plan, tiling);
    (void)workspace;
    if ((plan.rows == 0U) || (hidden == nullptr) || (token == nullptr) || (residual == nullptr)) {
        return;
    }

    LocalMemAllocator<Hardware::UB> ub;
    auto streamsPool = ub.Alloc<half>(kSlots * kStreamTileElems);
    auto tokenPool = ub.Alloc<half>(kSlots * kTokenTileElems);
    auto liveUb = ub.Alloc<int32_t>(kLiveUbElems);

    uint32_t liveRows = plan.rows;
    if ((plan.hasLastLiveRow != 0U) && (lastLiveRow != nullptr)) {
        GlobalTensor<int32_t> liveGm;
        liveGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
        DataCopyExtParams liveParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPad(liveUb, liveGm, liveParams, DataCopyPadExtParams<int32_t>());
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        const int32_t last = liveUb.GetValue(0);
        if ((last >= 0) && (static_cast<uint32_t>(last) < plan.rows)) {
            liveRows = static_cast<uint32_t>(last) + 1U;
        }
    }

    const uint32_t blockIdx = GetBlockIdx();
    const uint32_t blockNum = GetBlockNum();
    const uint32_t rowsPerBlock = (liveRows + blockNum - 1U) / blockNum;
    const uint32_t rowBegin = blockIdx * rowsPerBlock;
    if (rowBegin >= liveRows) {
        return;
    }
    const uint32_t rowEnd = (rowBegin + rowsPerBlock < liveRows) ? (rowBegin + rowsPerBlock) : liveRows;
    const uint32_t localCount = rowEnd - rowBegin;
    const uint32_t numTiles = (localCount + kRowsPerTile - 1U) / kRowsPerTile;

    auto h = HalfTensor(hidden, static_cast<uint64_t>(plan.rows) * kResidual);
    auto t = HalfTensor(token, static_cast<uint64_t>(plan.rows) * kHidden);
    auto y = HalfTensor(residual, static_cast<uint64_t>(plan.rows) * kResidual);

    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);

    IssueTileLoad(streamsPool, tokenPool, h, t, rowBegin, localCount, 0U);
    if (numTiles > 1U) {
        IssueTileLoad(streamsPool, tokenPool, h, t, rowBegin, localCount, 1U);
    }

    for (uint32_t tile = 0U; tile < numTiles; ++tile) {
        if (tile + 2U < numTiles) {
            IssueTileLoad(streamsPool, tokenPool, h, t, rowBegin, localCount, tile + 2U);
        }
        const uint32_t slot = tile % kSlots;
        const uint32_t off = tile * kRowsPerTile;
        const uint32_t rows = ((localCount - off) < kRowsPerTile) ? (localCount - off) : kRowsPerTile;
        const uint64_t absRow = static_cast<uint64_t>(rowBegin + off);
        LocalTensor<half> sBuf = streamsPool[slot * kStreamTileElems];
        LocalTensor<half> tBuf = tokenPool[slot * kTokenTileElems];

        WaitMte2VSlot(slot);
        for (uint32_t r = 0U; r < rows; ++r) {
            LocalTensor<half> emb = tBuf[r * kHidden];
            const uint32_t base = r * kResidual;
            for (uint32_t stream = 0U; stream < kStreams; ++stream) {
                Add(sBuf[base + stream * kHidden], sBuf[base + stream * kHidden], emb, kHidden);
            }
        }
        SetVMte3Slot(slot);

        WaitVMte3Slot(slot);
        DataCopy(y[absRow * kResidual], sBuf, rows * kResidual);
        SetMte3Mte2Slot(slot);
    }

    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    pipe_barrier(PIPE_MTE3);
}
