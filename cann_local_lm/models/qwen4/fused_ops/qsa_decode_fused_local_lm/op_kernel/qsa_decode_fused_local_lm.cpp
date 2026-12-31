// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "qwen4_qsa_rope.h"
#include "qwen4_qsa_index_topk_decode_fused_tiling.h"
#include "qwen4_qsa_sparse_attn_decode_tiling.h"
#include "qwen4_draft_kv_append.h"

using namespace AscendC;

// All 4 lists survive the split-union retry. Index UB ends below 104 KiB,
// and attention UB below 114 KiB. One list fits 256 group starts, up to
// three individual tail tokens, a sentinel and the valid token count.
constexpr uint32_t kVerifyStride = 264U;
static_assert(120U * 1024U + 4U * kVerifyStride * sizeof(int32_t) <= 128U * 1024U);
__aicore__ inline LocalTensor<int32_t> VerifyIndices()
{
    return LocalTensor<int32_t>(TPosition::VECCALC, 120U * 1024U, 4U * kVerifyStride);
}

#define QWEN4_QSA_VERIFY_FUSED 1
namespace decode_kv {
#include "qsa_kv_cache_append_local_lm_impl.h"

// UB [32,47) KiB aliases the radix scratch, unused during index scoring.
// The first four scores schedule one independent KV plane apiece. No
// MTE3 completion wait is placed on the index Cube or vector score path.
struct Append {
    static constexpr uint32_t width = 4U * kWidth;
    GlobalTensor<half> keyGm, valueGm;
    GlobalTensor<int8_t> codeGm, valGm;
    GlobalTensor<float> scaleGm;
    uint32_t capacity;
    uint32_t begin;
    uint32_t live;

    __aicore__ inline void Init(GM_ADDR keyUpdate, GM_ADDR valueUpdate, GM_ADDR values, GM_ADDR keys, GM_ADDR factors,
                                uint32_t kvCapacity)
    {
        capacity = kvCapacity;
        const uint64_t cap64 = static_cast<uint64_t>(capacity);
        keyGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(keyUpdate), kHeads * width);
        valueGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(valueUpdate), kHeads * width);
        codeGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(keys), static_cast<uint64_t>(kHeads) * cap64 * kWidth);
        valGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(values), static_cast<uint64_t>(kHeads) * cap64 * kWidth);
        scaleGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(factors), static_cast<uint64_t>(kPlanes) * cap64);
    }

    __aicore__ inline void Prefetch(uint32_t first, uint32_t count)
    {
        begin = first;
        live = count;
        if (live == 0U) {
            return;
        }
        LocalTensor<half> input(TPosition::VECCALC, 32U * 1024U, kPlanes * width);
        DataCopy(input, keyGm, kHeads * width);
        DataCopy(input[kHeads * width], valueGm, kHeads * width);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);
    }

    __aicore__ inline void Issue(uint32_t plane)
    {
        if (live == 0U) {
            return;
        }
        if (plane == 0U) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        }
        LocalTensor<half> input(TPosition::VECCALC, 32U * 1024U, kPlanes * width);
        LocalTensor<int8_t> bytes(TPosition::VECCALC, 40U * 1024U, kPlanes * width + 256U);
        LocalTensor<int8_t> packed(TPosition::VECCALC, 44U * 1024U + 256U, kHeads * width);
        LocalTensor<float> scales(TPosition::VECCALC, 46U * 1024U + 256U, kPlanes * kScaleBlock);
        const uint32_t head = plane % kHeads;
        auto rows = input[plane * width];
        auto quant = bytes[plane * width];
        auto scale = scales[plane * kScaleBlock];
        ScaleRowsFused(rows, scale, static_cast<uint16_t>(live));
        PipeBarrier<PIPE_V>();
        Cast(quant, rows, RoundMode::CAST_RINT, live * kWidth);
        if (plane < kHeads) {
            PipeBarrier<PIPE_V>();
            PackKeyStripes(packed[head * width], quant, static_cast<uint16_t>(live));
        }
        Sync<HardEvent::V_MTE3>();
        const uint64_t cap64 = static_cast<uint64_t>(capacity);
        if (plane < kHeads) {
            // At most two bursts, even if the append crosses a K8 tile boundary.
            for (uint32_t off = 0U; off < live;) {
                const uint32_t pos = begin + off;
                const uint32_t count = StepRows(pos, begin + live);
                const uint64_t base = (static_cast<uint64_t>(head) * cap64 +
                                       static_cast<uint64_t>(pos - (pos % kTile))) *
                                          kWidth +
                                      static_cast<uint64_t>(pos % kTile) * kStripe;
                const DataCopyParams burst{static_cast<uint16_t>(kStripes), static_cast<uint16_t>(count),
                                           static_cast<uint16_t>(live - count), static_cast<uint16_t>(kTile - count)};
                DataCopy(codeGm[base], packed[head * width + off * kStripe], burst);
                off += count;
            }
        } else {
            for (uint32_t off = 0U; off < live;) {
                const uint32_t pos = begin + off;
                const uint32_t count = StepRows(pos, begin + live);
                const uint64_t valOff = (static_cast<uint64_t>(head) * cap64 + static_cast<uint64_t>(pos)) * kWidth;
                DataCopy(valGm[valOff], quant[off * kWidth], count * kWidth);
                off += count;
            }
        }
        DataCopyPad(scaleGm[static_cast<uint64_t>(plane) * cap64 + static_cast<uint64_t>(begin)], scale,
                    DataCopyExtParams{1U, static_cast<uint32_t>(live * sizeof(float)), 0U, 0U, 0U});
    }
};
} // namespace decode_kv
namespace decode_index {
#include "qsa_index_topk_decode_fused_local_lm_impl.h"
}
// Keep the decode contract separate from the RoPE prefill constants.
namespace decode_sparse {
#include "qsa_sparse_attn_decode_local_lm_impl.h"
}
#undef QWEN4_QSA_VERIFY_FUSED

extern "C" __global__ __aicore__ void qsa_decode_fused_local_lm(
    GM_ADDR indexQuery, GM_ADDR raw, GM_ADDR tail, GM_ADDR groupRotary, GM_ADDR gain, GM_ADDR history, GM_ADDR extent,
    GM_ADDR keyUpdate, GM_ADDR valueUpdate, GM_ADDR draftValue, GM_ADDR draftKeyCodes, GM_ADDR draftKeyScales,
    GM_ADDR query, GM_ADDR gate, GM_ADDR y, GM_ADDR scale, GM_ADDR tailCheckpoints, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(QsaIndexTopkDecodeFusedTiling);
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    constexpr uint32_t kMinGroups = decode_kv::kMinCapacity / 4U;
    constexpr uint32_t kMaxGroups = decode_kv::kMaxCapacity / 4U;
    constexpr uint32_t kGroupsAlign = decode_kv::kCapacityAlign / 4U;
    if (plan.rows != 4U || plan.groups < kMinGroups || plan.groups > kMaxGroups || (plan.groups % kGroupsAlign) != 0U ||
        GetBlockNum() != 1U) {
        return;
    }
    const uint32_t capacity = plan.groups * 4U;
    uint32_t begin = 0U;
    uint32_t live = 0U;
    decode_kv::Append append;
    append.Init(keyUpdate, valueUpdate, draftValue, draftKeyCodes, draftKeyScales, capacity);
    decode_index::RunIndex(indexQuery, raw, tail, groupRotary, gain, history, extent, tailCheckpoints, plan, begin,
                           live, append);
    // KV writes must be visible before attention fetches K/V. Preserve the
    // dense path as well, which does not drain any Cube score tiles.
    decode_kv::Sync<HardEvent::MTE3_MTE2>();
    decode_kv::Sync<HardEvent::MTE3_V>();
    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
    decode_sparse::RunAttention(query, draftKeyCodes, draftKeyScales, draftValue, gate, y, scale, capacity);
}
