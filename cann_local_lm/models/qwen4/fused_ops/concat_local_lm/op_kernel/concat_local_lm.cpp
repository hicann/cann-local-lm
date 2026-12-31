// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include <cce_aicore_intrinsics.h>
#include <cstdint>

struct EpairJoinTiling {
    uint32_t count;
    uint32_t outer;
    uint32_t bytes;
    uint32_t blocks;
};
static_assert(sizeof(EpairJoinTiling) == 16U);

using namespace AscendC;
namespace {
constexpr uint32_t kChunk = 32768U;

__aicore__ inline bool Supported(const EpairJoinTiling& t)
{
    const uint32_t n = t.count;
    const uint32_t b = t.bytes;
    if (b == 4U)
        return t.blocks == 1U && t.outer == 1U && (n == 2U || n == 3U);
    if (t.blocks == 1U)
        return t.outer == 1U && n == 3U && b == 4096U;
    if (t.blocks != 4U)
        return false;
    if (t.outer == 16U)
        return (n == 2U || n == 4U || n == 8U || n == 16U) && b == 512U * 512U;
    if (n == 4U && b == 4096U)
        return t.outer == 4U || t.outer == 1U || t.outer == 128U || t.outer == 256U || t.outer == 512U ||
               t.outer == 1024U || t.outer == 2048U || t.outer == 4096U || t.outer == 8192U;
    if (t.outer != 1U)
        return false;
    return (n == 10U && (b == 32U || b == 512U || b == 1048576U)) || (n == 16U && b == 16384U) ||
           (n == 4U && (b == 16384U || b == 1024U || b == 16777216U)) ||
           (n == 2U && (b == 16777216U || b == 33792U || b == 4096U || b == 524288U || b == 2097152U));
}

// Copy an exact 4-byte scalar from each input without reading padding or
// writing beyond the two-element output. Both stores belong to the same core.
__aicore__ inline void JoinScalars(GM_ADDR* inputs, GM_ADDR y, LocalTensor<int32_t> tmp, uint32_t count)
{
    GlobalTensor<int32_t> out;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(y), count);
    const DataCopyExtParams word{1U, 4U, 0U, 0U, 0U};
    for (uint32_t i = 0; i < count; ++i) {
        GlobalTensor<int32_t> in;
        in.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(inputs[i]), 1U);
        DataCopyPad(tmp[i * 8U], in, word, DataCopyPadExtParams<int32_t>{true, 0U, 7U, 0});
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        DataCopyPad(out[i], tmp[i * 8U], word);
    }
}

__aicore__ inline void JoinRows(GM_ADDR* inputs, GM_ADDR y, LocalTensor<uint8_t> tmp, const EpairJoinTiling& t)
{
    // Batch eight adjacent 2K-wide FP16 rows when concatenating along the last axis.
    const uint32_t rows = t.outer >= 128U ? 8U : 1U;
    const uint32_t chunks = (t.bytes + kChunk - 1U) / kChunk;
    const uint32_t tasks = t.count * (t.outer / rows) * chunks;
    const uint32_t block = GetBlockIdx();
    GlobalTensor<uint8_t> out;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y), static_cast<uint64_t>(t.outer) * t.count * t.bytes);
    uint32_t step = 0;
    for (uint32_t task = block; task < tasks; task += t.blocks, ++step) {
        const uint32_t part = task / chunks;
        const uint32_t port = part % t.count;
        const uint32_t row = (part / t.count) * rows;
        const uint32_t offset = (task % chunks) * kChunk;
        const uint32_t left = t.bytes - offset;
        const uint32_t size = left < kChunk ? left : kChunk;
        const uint32_t gap = rows == 1U ? 0U : (t.count - 1U) * t.bytes / 32U;
        const DataCopyParams write{static_cast<uint16_t>(rows), static_cast<uint16_t>(size / 32U), 0U,
                                   static_cast<uint16_t>(gap)};
        GlobalTensor<uint8_t> in;
        in.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(inputs[port]), static_cast<uint64_t>(t.outer) * t.bytes);
        const uint32_t slot = step & 1U;
        auto buf = tmp[slot * kChunk];
        if (step >= 2U) {
            if (slot == 0U) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            } else {
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            }
        }
        DataCopy(buf, in[static_cast<uint64_t>(row) * t.bytes + offset], size * rows);
        if (slot == 0U) {
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        } else {
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        }
        DataCopy(out[(static_cast<uint64_t>(row) * t.count + port) * t.bytes + offset], buf, write);
        if (task + 2U * t.blocks < tasks) {
            if (slot == 0U) {
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            } else {
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            }
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void concat_local_lm(GM_ADDR x0, GM_ADDR x1, GM_ADDR x2, GM_ADDR x3, GM_ADDR x4,
                                                      GM_ADDR x5, GM_ADDR x6, GM_ADDR x7, GM_ADDR x8, GM_ADDR x9,
                                                      GM_ADDR x10, GM_ADDR x11, GM_ADDR x12, GM_ADDR x13, GM_ADDR x14,
                                                      GM_ADDR x15, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(EpairJoinTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    GET_TILING_DATA(tile, tiling);
    (void)workspace;
    if (GetBlockIdx() >= tile.blocks) {
        return;
    }
    if (tile.bytes == 16384U && tile.count == 2U && tile.outer == 1U && tile.blocks == 4U) {
        InitSocState();
        const uint32_t i = GetBlockIdx();
        GlobalTensor<uint8_t> src, dst;
        src.SetGlobalBuffer(i == 0 ? x0 : x1 + static_cast<uint64_t>(i - 1) * 16384ULL, 16384);
        dst.SetGlobalBuffer(y + static_cast<uint64_t>(i) * 16384ULL, 16384);
        LocalMemAllocator<Hardware::UB> pool;
        auto buf = pool.Alloc<uint8_t>(16384);
        DataCopy(buf, src, 16384);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        DataCopy(dst, buf, 16384);
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        return;
    }
    if (!Supported(tile)) {
        return;
    }
    GM_ADDR inputs[] = {x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13, x14, x15};
    const uint64_t inBytes = uint64_t(tile.outer) * tile.bytes;
    const uint64_t outBytes = inBytes * tile.count;
    const uint64_t dst = reinterpret_cast<uint64_t>(y);
    const uint64_t mask = tile.bytes == 4U ? 3ULL : 31ULL;
    if (!dst || (dst & mask) || dst + outBytes < dst)
        return;
    // Inputs may share storage, but none may overlap the live output.
    for (uint32_t i = 0; i < tile.count; ++i) {
        const uint64_t src = reinterpret_cast<uint64_t>(inputs[i]);
        if (!src || (src & mask) || src + inBytes < src || (src < dst + outBytes && dst < src + inBytes))
            return;
    }
    static_assert(2U * kChunk <= 128U * 1024U, "ConcatLocalLM UB overflow");
    InitSocState();
    LocalMemAllocator<Hardware::UB> pool;
    auto tmp = pool.Alloc<uint8_t>(2U * kChunk);
    if (tile.bytes == 4U) {
        JoinScalars(inputs, y, tmp.ReinterpretCast<int32_t>(), tile.count);
    } else {
        JoinRows(inputs, y, tmp, tile);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
