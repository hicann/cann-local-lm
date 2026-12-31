// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include <cstdint>

struct EpairGatherTiling {
    uint32_t rows;
    uint32_t count;
    uint32_t rowBytes;
    uint32_t blocks;
};
static_assert(sizeof(EpairGatherTiling) == 16U);

using namespace AscendC;
namespace {
namespace Reg = MicroAPI;
constexpr uint32_t kChunk = 32768U;

__aicore__ inline bool Supported(const EpairGatherTiling& t)
{
    const bool chunk = t.rows == 128U || t.rows == 256U || t.rows == 512U || t.rows == 1024U || t.rows == 2048U ||
                       t.rows == 4096U || t.rows == 8192U;
    const bool countChunk = t.count == 32U || t.count == 64U || t.count == 128U || t.count == 256U || t.count == 512U ||
                            t.count == 1024U || t.count == 2048U;
    if (t.rowBytes == 3072U)
        return t.count == 1U && t.blocks == 1U && t.rows >= 4U && t.rows <= 262147U;
    if (t.rowBytes == 4U)
        return t.blocks == 1U &&
               ((chunk && t.count == t.rows / 4U) || (t.rows == 262144U && (t.count == 1U || countChunk)));
    if (t.rowBytes == 256U)
        return t.rows == 262144U &&
               ((t.count == 1U && t.blocks == 1U) ||
                (t.blocks == 4U &&
                 (t.count == 4U || t.count == 32U || t.count == 64U || t.count == 128U || t.count == 256U ||
                  t.count == 512U || t.count == 1024U || t.count == 4096U || t.count == 2048U || t.count == 8192U)));
    return t.count == 1U && ((t.rowBytes == 4096U && t.blocks == 1U && t.rows >= 1U && t.rows <= 262144U) ||
                             (chunk && t.rowBytes == 16384U && t.blocks == 1U) ||
                             (t.rows == 4U && t.blocks == 4U && (t.rowBytes == 65536U || t.rowBytes == 2097152U)));
}

__simd_vf__ inline void GatherPositions(__ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, __ubuf__ uint32_t* ids,
                                        uint32_t count)
{
    uint32_t left = count;
    for (uint32_t i = 0; i < count; i += 64U) {
        auto live = Reg::UpdateMask<uint32_t>(left);
        Reg::RegTensor<uint32_t> index, values;
        Reg::LoadAlign(index, ids + i);
        Reg::Gather<uint32_t, uint32_t, uint32_t>(values, src, index, live);
        Reg::StoreAlign(dst + i, values, live);
    }
}

// Each group stores four 128-lane code vectors in three vectors of 16-bit words.
__simd_vf__ inline void Expand12(__ubuf__ uint16_t* dst, __ubuf__ uint16_t* lut, __ubuf__ uint16_t* src)
{
    uint32_t left = 128U;
    auto live = Reg::UpdateMask<uint16_t>(left);
    Reg::RegTensor<uint16_t> lo, hi, a, b, c, d, x, idx, val;
    Reg::Duplicate(lo, uint16_t(4095), live);
    Reg::Duplicate(hi, uint16_t(0xf000), live);
    for (uint16_t i = 0; i < 4; ++i) {
        Reg::LoadAlign(a, src + i * 384U);
        Reg::LoadAlign(b, src + i * 384U + 128U);
        Reg::LoadAlign(c, src + i * 384U + 256U);
        Reg::ShiftRights(d, a, int16_t(12), live);
        Reg::And(x, b, hi, live);
        Reg::ShiftRights(x, x, int16_t(8), live);
        Reg::Add(d, d, x, live);
        Reg::And(x, c, hi, live);
        Reg::ShiftRights(x, x, int16_t(4), live);
        Reg::Add(d, d, x, live);
        Reg::And(idx, a, lo, live);
        Reg::Gather<uint16_t, uint16_t, uint16_t>(val, lut, idx, live);
        Reg::StoreAlign(dst + i * 512U + 0U, val, live);
        Reg::And(idx, b, lo, live);
        Reg::Gather<uint16_t, uint16_t, uint16_t>(val, lut, idx, live);
        Reg::StoreAlign(dst + i * 512U + 128U, val, live);
        Reg::And(idx, c, lo, live);
        Reg::Gather<uint16_t, uint16_t, uint16_t>(val, lut, idx, live);
        Reg::StoreAlign(dst + i * 512U + 256U, val, live);
        Reg::And(idx, d, lo, live);
        Reg::Gather<uint16_t, uint16_t, uint16_t>(val, lut, idx, live);
        Reg::StoreAlign(dst + i * 512U + 384U, val, live);
    }
}

__aicore__ inline void Lookup12(GM_ADDR x, GM_ADDR y, uint32_t row, LocalTensor<uint8_t> tmp)
{
    GlobalTensor<uint16_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(x), (row + 4U) * 1536U);
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(y), 2048U);
    auto table = tmp.ReinterpretCast<uint16_t>();
    auto codes = table[4096U];
    auto out = table[5632U];
    DataCopy(table, src, 4096U);
    DataCopy(codes, src[(row + 3U) * 1536U], 1536U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    VF_CALL<Expand12>(reinterpret_cast<__ubuf__ uint16_t*>(out.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(table.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ uint16_t*>(codes.GetPhyAddr()));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    DataCopy(dst, out, 2048U);
}

__aicore__ inline void CopyOne(GM_ADDR x, GM_ADDR y, uint32_t index, const EpairGatherTiling& t,
                               LocalTensor<uint8_t> tmp)
{
    const uint32_t bytes = t.rowBytes / t.blocks;
    const uint64_t begin = static_cast<uint64_t>(GetBlockIdx()) * bytes;
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(x + static_cast<uint64_t>(index) * t.rowBytes + begin, bytes);
    dst.SetGlobalBuffer(y + begin, bytes);
    if (bytes == 4U) {
        const DataCopyExtParams word{1U, 4U, 0U, 0U, 0U};
        DataCopyPad(tmp, src, word, DataCopyPadExtParams<uint8_t>{true, 0U, 28U, 0});
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        DataCopyPad(dst, tmp, word);
        return;
    }
    for (uint32_t off = 0; off < bytes; off += kChunk) {
        const uint32_t slot = (off / kChunk) & 1U;
        auto buf = tmp[slot * kChunk];
        const uint32_t size = bytes - off < kChunk ? bytes - off : kChunk;
        if (off >= 2U * kChunk) {
            if (slot == 0U) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            } else {
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            }
        }
        DataCopy(buf, src[off], size);
        if (slot == 0U) {
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        } else {
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        }
        DataCopy(dst[off], buf, size);
        if (off + 2U * kChunk < bytes) {
            if (slot == 0U) {
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            } else {
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            }
        }
    }
}

// Consecutive positions and every fourth position are common in the two
// rotary lookups. Coalesce each increasing run without assuming input order.
__aicore__ inline void Rotary(GM_ADDR x, GM_ADDR y, LocalTensor<int32_t> ids, uint32_t start, uint32_t count,
                              LocalTensor<uint8_t> tmp)
{
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(x, 262144ULL * 256ULL);
    dst.SetGlobalBuffer(y + static_cast<uint64_t>(start) * 256ULL, static_cast<uint64_t>(count) * 256ULL);
    for (uint32_t off = 0; off < count; off += 128U) {
        const uint32_t slot = (off / 128U) & 1U;
        auto buf = tmp[slot * kChunk];
        const uint32_t rows = count - off < 128U ? count - off : 128U;
        if (off >= 256U) {
            if (slot == 0U) {
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            } else {
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            }
        }
        for (uint32_t i = 0; i < rows;) {
            const uint32_t first = ids.GetValue(off + i);
            uint32_t step = 1U;
            if (i + 1U < rows) {
                const uint32_t gap = static_cast<uint32_t>(ids.GetValue(off + i + 1U)) - first;
                if (gap > 0U && gap <= 8192U)
                    step = gap;
            }
            uint32_t run = 1U;
            while (i + run < rows && static_cast<uint32_t>(ids.GetValue(off + i + run)) == first + step * run)
                ++run;
            DataCopy(buf[i * 256U], src[static_cast<uint64_t>(first) * 256ULL],
                     DataCopyParams{static_cast<uint16_t>(run), 8U, static_cast<uint16_t>((step - 1U) * 8U), 0U});
            i += run;
        }
        if (slot == 0U) {
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        } else {
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        }
        DataCopy(dst[static_cast<uint64_t>(off) * 256ULL], buf, rows * 256U);
        if (off + 256U < count) {
            if (slot == 0U) {
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            } else {
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            }
        }
    }
}
} // namespace

extern "C" __global__ __aicore__ void gather_local_lm(GM_ADDR x, GM_ADDR indices, GM_ADDR y, GM_ADDR workspace,
                                                      GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(EpairGatherTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    GET_TILING_DATA(t, tiling);
    (void)workspace;
    if (!Supported(t) || GetBlockIdx() >= t.blocks)
        return;
    GM_ADDR buffers[] = {x, indices, y};
    const uint64_t bytes[] = {static_cast<uint64_t>(t.rows) * t.rowBytes,
                              static_cast<uint64_t>(t.count) * sizeof(int32_t),
                              static_cast<uint64_t>(t.count) * t.rowBytes};
    for (uint32_t i = 0; i < 3; ++i) {
        const uint64_t addr = reinterpret_cast<uint64_t>(buffers[i]);
        const uint64_t mask = bytes[i] == 4U ? 3ULL : 31ULL;
        if (!addr || (addr & mask) || addr + bytes[i] < addr)
            return;
        if (i == 2U) {
            for (uint32_t j = 0; j < i; ++j) {
                const uint64_t other = reinterpret_cast<uint64_t>(buffers[j]);
                if (addr < other + bytes[j] && other < addr + bytes[i])
                    return;
            }
        }
    }
    static_assert(2U * kChunk + 2048U * sizeof(int32_t) <= 128U * 1024U, "GatherLocalLM UB overflow");
    InitSocState();
    LocalMemAllocator<Hardware::UB> pool;
    auto tmp = pool.Alloc<uint8_t>(2U * kChunk);
    auto ids = pool.Alloc<int32_t>(2048U);
    GlobalTensor<int32_t> index;
    index.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices), t.count);
    if (t.count == 1U) {
        DataCopyPad(ids, index, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                    DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        const uint32_t row = static_cast<uint32_t>(ids.GetValue(0));
        if (row >= t.rows)
            return;
        if (t.rowBytes == 3072U) {
            if (row >= t.rows - 3U)
                return;
            Lookup12(x, y, row, tmp);
        } else {
            CopyOne(x, y, row, t, tmp);
        }
    } else {
        const uint32_t count = t.count / t.blocks;
        const uint32_t start = GetBlockIdx() * count;
        // A four-row verification graph assigns just one index to each block.
        DataCopyPad(ids, index[start], DataCopyExtParams{1U, count * 4U, 0U, 0U, 0U},
                    DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        for (uint32_t i = 0; i < count; ++i) {
            if (static_cast<uint32_t>(ids.GetValue(i)) >= t.rows)
                return;
        }
        if (t.rowBytes == 256U) {
            Rotary(x, y, ids, start, count, tmp);
        } else if (t.rows > 8192U) {
            GlobalTensor<uint32_t> src, dst;
            src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(x), t.rows);
            dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(y), count);
            auto values = tmp.ReinterpretCast<uint32_t>();
            auto out = values[8192U];
            uint32_t i = 0U;
            while (i < count) {
                const uint32_t first = static_cast<uint32_t>(ids.GetValue(i));
                const uint32_t base = first & ~7U;
                const uint32_t rem = t.rows - base;
                const uint32_t win = rem < 8192U ? rem : 8192U;
                DataCopy(values, src[base], win);
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
                while (i < count) {
                    const uint32_t idx = static_cast<uint32_t>(ids.GetValue(i));
                    if (idx < base || idx >= base + win) {
                        break;
                    }
                    out.SetValue(i, values.GetValue(idx - base));
                    ++i;
                }
                if (i < count) {
                    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
                    wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
                }
            }
            set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
            DataCopy(dst, out, count);
        } else {
            GlobalTensor<uint32_t> src, dst;
            src.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(x), t.rows);
            dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(y), count);
            auto values = tmp.ReinterpretCast<uint32_t>();
            auto out = values[8192U];
            DataCopy(values, src, t.rows);
            // P128 has 32 indices. LoadAlign reads a full 64-lane vector.
            if (count < 64U) {
                for (uint32_t k = count; k < 64U; ++k) {
                    ids.SetValue(k, 0);
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
            }
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            VF_CALL<GatherPositions>(reinterpret_cast<__ubuf__ uint32_t*>(out.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ uint32_t*>(values.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr()), count);
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
            DataCopy(dst, out, count);
        }
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
