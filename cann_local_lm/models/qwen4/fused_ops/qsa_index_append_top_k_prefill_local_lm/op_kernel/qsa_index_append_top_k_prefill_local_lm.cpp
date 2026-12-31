// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_qsa_prefill_contract.h"
#include "qwen4_qsa_long_stream.h"
#include "qwen4_index_append.h"

namespace {
using namespace AscendC;
namespace Reg = AscendC::MicroAPI;
constexpr uint32_t kDenseRows = 32U;
constexpr uint32_t kBudget = qwen4_qsa::kGroupBudget;
constexpr uint32_t kGroup = qwen4_qsa::kGroupTokens;
constexpr uint32_t kDenseEnd = (kBudget + 1U) * kGroup - 1U;
static_assert(kBudget == 512U && kGroup == 4U);

// The append produces monotone token counts. No score is needed before group 513.
__simd_vf__ inline void FillDenseRows(__ubuf__ uint16_t* dst, uint32_t prefix, uint32_t rows)
{
    auto all = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<int16_t> lane, step;
    Reg::RegTensor<uint16_t> pad;
    Reg::Duplicate(pad, uint16_t(0xffffU), all);
    Reg::Duplicate(step, int16_t(128), all);
    Reg::Arange(lane, int16_t(0));
    for (uint32_t c = 0U; c < kBudget; c += 128U) {
        auto& id = reinterpret_cast<Reg::RegTensor<uint16_t>&>(lane);
        for (uint32_t row = 0U; row < rows; ++row) {
            Reg::RegTensor<uint16_t> lim, result;
            Reg::MaskReg keep;
            Reg::Duplicate(lim, static_cast<uint16_t>((prefix + row + 1U) / kGroup), all);
            Reg::Compare<uint16_t, CMPMODE::LT>(keep, id, lim, all);
            Reg::Select<uint16_t>(result, id, pad, keep);
            Reg::StoreAlign(dst + row * kBudget + c, result, all);
        }
        Reg::Add(lane, lane, step, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__aicore__ inline void DensePrefix(GM_ADDR output, uint32_t prefix, uint32_t rows)
{
    LocalMemAllocator<Hardware::UB> ub;
    auto tile = ub.Alloc<uint16_t>(2U * kDenseRows * kBudget);
    GlobalTensor<uint16_t> ids;
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(output), rows * kBudget);
    for (uint32_t first = 0U; first < rows; first += kDenseRows) {
        const uint32_t offset = first % (2U * kDenseRows) * kBudget;
        const uint32_t live = rows - first < kDenseRows ? rows - first : kDenseRows;
        if (first >= 2U * kDenseRows) {
            if (offset == 0U) {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            } else {
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            }
        }
        VF_CALL<FillDenseRows>(reinterpret_cast<__ubuf__ uint16_t*>(tile[offset].GetPhyAddr()), prefix + first, live);
        qwen4_hc::Fence<HardEvent::V_MTE3>();
        DataCopy(ids[first * kBudget], tile[offset], live * kBudget);
        if (first + 2U * kDenseRows < rows) {
            if (offset == 0U) {
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            } else {
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            }
        }
    }
    qwen4_hc::Fence<HardEvent::MTE3_V>();
    qwen4_hc::Fence<HardEvent::MTE3_MTE2>();
    qwen4_hc::Fence<HardEvent::MTE3_S>();
}
} // namespace

extern "C" __global__ __aicore__ void qsa_index_append_top_k_prefill_local_lm(GM_ADDR update, GM_ADDR history,
                                                                              GM_ADDR extent, GM_ADDR lastLiveRow,
                                                                              GM_ADDR indexQuery, GM_ADDR maskBits,
                                                                              GM_ADDR kvRange, GM_ADDR length,
                                                                              GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(QsaIndexTopKPrefillTilingData);
    GET_TILING_DATA(plan, tiling);
    if (GetBlockIdx() != 0U || workspace == nullptr) {
        return;
    }
    SetSysWorkspaceForce(workspace);
    GM_ADDR counts = GetUserWorkspace(workspace);
    if (counts == nullptr) {
        return;
    }
    const auto span = qwen4_index_append::Append(update, history, extent, lastLiveRow, counts, kvRange, length, plan);
    if (span.live == 0U) {
        return;
    }
    // Both the history and the temporary counts are produced by this same core.
    qwen4_hc::Fence<HardEvent::MTE3_MTE2>();
    qwen4_hc::Fence<HardEvent::MTE3_V>();
    const uint32_t prefix = span.end - span.live;
    const uint32_t dense = span.end <= kDenseEnd ?
                               span.live :
                               (prefix < kDenseEnd ?
                                    (kDenseEnd - prefix) / qwen4_qsa_stream::kQBlock * qwen4_qsa_stream::kQBlock :
                                    0U);
    if (dense != 0U) {
        DensePrefix(maskBits, prefix, dense);
    }
    if (dense == span.live) {
        return;
    }

    // Preserve the original 64-row block boundaries, including mixed dense/sparse blocks.
    auto sparsePlan = plan;
    sparsePlan.rows -= dense;
    constexpr uint32_t queryBytes = qwen4_qsa::kIndexHeads * qwen4_qsa::kIndexWidth * sizeof(half);
    qwen4_qsa_stream::RunLongStream(indexQuery + dense * queryBytes, history, counts + dense * sizeof(int32_t),
                                    maskBits + dense * kBudget * sizeof(uint16_t), sparsePlan, span.live - dense,
                                    span.end / kGroup);
}
