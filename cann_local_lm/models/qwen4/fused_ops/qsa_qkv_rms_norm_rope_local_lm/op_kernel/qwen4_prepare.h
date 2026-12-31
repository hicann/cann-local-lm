// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "qwen4_hc_common.h"
#include "qwen4_qsa_prefill_contract.h"

namespace qwen4_prepare {
using namespace AscendC;
using namespace qwen4_qsa;
using qwen4_hc::Fence;
using qwen4_hc::HalfTensor;
using qwen4_hc::LANES;
using qwen4_hc::Load;
using qwen4_hc::RefineInverse;
using qwen4_hc::RoundHalf;
using qwen4_hc::Store;
namespace V = AscendC::MicroAPI;

constexpr uint32_t QUERY_WIDTH = QUERY_HEADS * HEAD_WIDTH;
constexpr uint32_t KV_WIDTH = KV_HEADS * HEAD_WIDTH;
constexpr uint32_t INDEX_USED = (INDEX_HEADS + 1) * INDEX_WIDTH;
constexpr uint32_t NORM_HEADS = QUERY_HEADS + KV_HEADS + INDEX_HEADS;
constexpr uint32_t HALF_WIDTH = ROTARY_WIDTH / 2;
constexpr uint32_t MAX_BATCH = 2;

struct QsaPrepBatchCtx {
    __ubuf__ half* qgBase;
    __ubuf__ half* kInBase;
    __ubuf__ half* kOutBase;
    __ubuf__ half* iInBase;
    __ubuf__ half* iqOutBase;
    __ubuf__ half* ropeBase;
    __ubuf__ float* qScalePtr;
    __ubuf__ float* kScalePtr;
    __ubuf__ float* iScalePtr;
    __ubuf__ float* meansBuf;
    __ubuf__ float* invBuf;
    uint32_t batch;
    float epsilon;
};

template <uint32_t Width>
// NOLINTNEXTLINE(cpp/function-metrics)
__aicore__ inline void PreloadGainPlusOne(LocalTensor<float> dstTensor, LocalTensor<half> srcTensor)
{
    // LocalTensor::GetPhyAddr returns UB byte offset; cast to typed __ubuf__ pointers.
    auto* src = reinterpret_cast<__ubuf__ half*>(srcTensor.GetPhyAddr());
    // LocalTensor::GetPhyAddr returns UB byte offset; cast to typed __ubuf__ pointers.
    auto* dst = reinterpret_cast<__ubuf__ float*>(dstTensor.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        V::RegTensor<float> w;
#pragma unroll
        for (uint16_t p = 0; p < Width / LANES; ++p) {
            Load(w, src + p * LANES, mask);
            V::Adds(w, w, 1.0f, mask);
            V::DataCopy(dst + p * LANES, w, mask);
        }
    }
}

// NOLINTNEXTLINE(cpp/function-metrics)
__aicore__ inline void ProcessBatch(const QsaPrepBatchCtx& ctx)
{
    static_assert(ROTARY_WIDTH == 64);

    // Pass 1: RMS mean-of-squares for all heads across ctx.batch rows.
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> d0;
        V::RegTensor<float> d1;
        V::RegTensor<float> x0;
        V::RegTensor<float> x1;
        V::RegTensor<float> sum0;
        V::RegTensor<float> sum1;
        V::RegTensor<float> mean;

        for (uint16_t r = 0; r < static_cast<uint16_t>(ctx.batch); ++r) {
            __ubuf__ half* qgRow = ctx.qgBase + r * 2 * QUERY_WIDTH;
            __ubuf__ half* kInRow = ctx.kInBase + r * KV_WIDTH;
            __ubuf__ half* iInRow = ctx.iInBase + r * INDEX_USED;
            __ubuf__ float* meansRow = ctx.meansBuf + r * NORM_HEADS;

            for (uint16_t h = 0; h < QUERY_HEADS; ++h) {
                __ubuf__ half* src = qgRow + h * 2 * HEAD_WIDTH;
                Load(d0, src + 0 * LANES, mask);
                Load(d1, src + 1 * LANES, mask);
                V::Mul(sum0, d0, d0, mask);
                V::Mul(sum1, d1, d1, mask);
                Load(d0, src + 2 * LANES, mask);
                Load(d1, src + 3 * LANES, mask);
                V::Mul(x0, d0, d0, mask);
                V::Mul(x1, d1, d1, mask);
                V::Add(sum0, sum0, sum1, mask);
                V::Add(sum0, sum0, x0, mask);
                V::Add(sum0, sum0, x1, mask);
                V::ReduceSum(mean, sum0, mask);
                V::Muls(mean, mean, 1.0f / HEAD_WIDTH, first);
                V::Adds(mean, mean, ctx.epsilon, first);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansRow + h, mean, first);
            }
            for (uint16_t h = 0; h < KV_HEADS; ++h) {
                __ubuf__ half* src = kInRow + h * HEAD_WIDTH;
                Load(d0, src + 0 * LANES, mask);
                Load(d1, src + 1 * LANES, mask);
                V::Mul(sum0, d0, d0, mask);
                V::Mul(sum1, d1, d1, mask);
                Load(d0, src + 2 * LANES, mask);
                Load(d1, src + 3 * LANES, mask);
                V::Mul(x0, d0, d0, mask);
                V::Mul(x1, d1, d1, mask);
                V::Add(sum0, sum0, sum1, mask);
                V::Add(sum0, sum0, x0, mask);
                V::Add(sum0, sum0, x1, mask);
                V::ReduceSum(mean, sum0, mask);
                V::Muls(mean, mean, 1.0f / HEAD_WIDTH, first);
                V::Adds(mean, mean, ctx.epsilon, first);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansRow + QUERY_HEADS + h, mean, first);
            }
            for (uint16_t h = 0; h < INDEX_HEADS; ++h) {
                __ubuf__ half* src = iInRow + h * INDEX_WIDTH;
                Load(d0, src + 0 * LANES, mask);
                Load(d1, src + 1 * LANES, mask);
                V::Mul(sum0, d0, d0, mask);
                V::Mul(sum1, d1, d1, mask);
                V::Add(sum0, sum0, sum1, mask);
                V::ReduceSum(mean, sum0, mask);
                V::Muls(mean, mean, 1.0f / INDEX_WIDTH, first);
                V::Adds(mean, mean, ctx.epsilon, first);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansRow + QUERY_HEADS + KV_HEADS + h, mean,
                                                                         first);
            }
        }
    }

    PipeBarrier<PIPE_V>();

    // Pass 1b: Single VL64 RefineInverse for all 44 heads (2 rows x 22 heads) at once.
    __VEC_SCOPE__
    {
        auto m64 = V::CreateMask<float>();
        V::RegTensor<float> m;
        V::RegTensor<float> ones;
        V::RegTensor<float> inv;
        V::DataCopy(m, ctx.meansBuf);
        V::Duplicate(ones, 1.0f, m64);
        RefineInverse(inv, m, ones, m64);
        V::DataCopy(ctx.invBuf, inv, m64);
    }

    PipeBarrier<PIPE_V>();

    // Pass 2 + 3 FUSED: RMS norm + gain + RoPE in registers (0 extra UB loads/stores, 0 extra PipeBarrier).
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        auto m32 = V::CreateMask<float, V::MaskPattern::VL32>();
        V::RegTensor<float> qs0Lo;
        V::RegTensor<float> qs0Hi;
        V::RegTensor<float> qs1;
        V::RegTensor<float> qs2;
        V::RegTensor<float> qs3;
        V::RegTensor<float> c0;
        V::RegTensor<float> s0;
        V::RegTensor<float> c1;
        V::RegTensor<float> s1;
        V::RegTensor<float> d;
        V::RegTensor<float> a;
        V::RegTensor<float> b;
        V::RegTensor<float> p;
        V::RegTensor<float> q;
        V::RegTensor<float> bcast;

#define NORM_AND_ROT_64(SRC_PTR, DST_PTR)      \
    {                                          \
        Load(a, (SRC_PTR), m32);               \
        Load(b, (SRC_PTR) + HALF_WIDTH, m32);  \
        V::Mul(a, a, bcast, m32);              \
        V::Mul(b, b, bcast, m32);              \
        V::Mul(a, a, qs0Lo, m32);              \
        V::Mul(b, b, qs0Hi, m32);              \
        RoundHalf(a, m32);                     \
        RoundHalf(b, m32);                     \
        V::Mul(p, a, c0, m32);                 \
        V::Mul(q, b, s0, m32);                 \
        RoundHalf(p, m32);                     \
        RoundHalf(q, m32);                     \
        V::Sub(p, p, q, m32);                  \
        Store((DST_PTR), p, m32);              \
        V::Mul(p, b, c1, m32);                 \
        V::Mul(q, a, s1, m32);                 \
        RoundHalf(p, m32);                     \
        RoundHalf(q, m32);                     \
        V::Add(p, p, q, m32);                  \
        Store((DST_PTR) + HALF_WIDTH, p, m32); \
    }

        for (uint16_t r = 0; r < static_cast<uint16_t>(ctx.batch); ++r) {
            __ubuf__ half* qgRow = ctx.qgBase + r * 2 * QUERY_WIDTH;
            __ubuf__ half* kInRow = ctx.kInBase + r * KV_WIDTH;
            __ubuf__ half* iInRow = ctx.iInBase + r * INDEX_USED;
            __ubuf__ half* iqOutRow = ctx.iqOutBase + r * INDEX_HEADS * INDEX_WIDTH;
            __ubuf__ half* rope = ctx.ropeBase + r * 2 * ROTARY_WIDTH;
            __ubuf__ float* invRow = ctx.invBuf + r * NORM_HEADS;

            Load(c0, rope, m32);
            Load(s0, rope + ROTARY_WIDTH, m32);
            Load(c1, rope + HALF_WIDTH, m32);
            Load(s1, rope + ROTARY_WIDTH + HALF_WIDTH, m32);

            V::DataCopy(qs0Lo, ctx.qScalePtr);
            V::DataCopy(qs0Hi, ctx.qScalePtr + HALF_WIDTH);
            V::DataCopy(qs1, ctx.qScalePtr + 1 * LANES);
            V::DataCopy(qs2, ctx.qScalePtr + 2 * LANES);
            V::DataCopy(qs3, ctx.qScalePtr + 3 * LANES);
            for (uint16_t h = 0; h < QUERY_HEADS; ++h) {
                __ubuf__ half* src = qgRow + h * 2 * HEAD_WIDTH;
                __ubuf__ half* dst = src;
                V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(bcast, invRow + h);
                NORM_AND_ROT_64(src, dst);
                Load(d, src + 1 * LANES, mask);
                V::Mul(p, d, bcast, mask);
                V::Mul(p, p, qs1, mask);
                Store(dst + 1 * LANES, p, mask);
                Load(d, src + 2 * LANES, mask);
                V::Mul(p, d, bcast, mask);
                V::Mul(p, p, qs2, mask);
                Store(dst + 2 * LANES, p, mask);
                Load(d, src + 3 * LANES, mask);
                V::Mul(p, d, bcast, mask);
                V::Mul(p, p, qs3, mask);
                Store(dst + 3 * LANES, p, mask);
            }

            V::DataCopy(qs0Lo, ctx.kScalePtr);
            V::DataCopy(qs0Hi, ctx.kScalePtr + HALF_WIDTH);
            V::DataCopy(qs1, ctx.kScalePtr + 1 * LANES);
            V::DataCopy(qs2, ctx.kScalePtr + 2 * LANES);
            V::DataCopy(qs3, ctx.kScalePtr + 3 * LANES);
            // Store kOut in head-major layout: [head][row][HEAD_WIDTH] for contiguous 2-row MTE3 store.
            for (uint16_t h = 0; h < KV_HEADS; ++h) {
                __ubuf__ half* src = kInRow + h * HEAD_WIDTH;
                __ubuf__ half* dst = ctx.kOutBase + (h * ctx.batch + r) * HEAD_WIDTH;
                V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(bcast, invRow + QUERY_HEADS + h);
                NORM_AND_ROT_64(src, dst);
                Load(d, src + 1 * LANES, mask);
                V::Mul(p, d, bcast, mask);
                V::Mul(p, p, qs1, mask);
                Store(dst + 1 * LANES, p, mask);
                Load(d, src + 2 * LANES, mask);
                V::Mul(p, d, bcast, mask);
                V::Mul(p, p, qs2, mask);
                Store(dst + 2 * LANES, p, mask);
                Load(d, src + 3 * LANES, mask);
                V::Mul(p, d, bcast, mask);
                V::Mul(p, p, qs3, mask);
                Store(dst + 3 * LANES, p, mask);
            }

            V::DataCopy(qs0Lo, ctx.iScalePtr);
            V::DataCopy(qs0Hi, ctx.iScalePtr + HALF_WIDTH);
            V::DataCopy(qs1, ctx.iScalePtr + 1 * LANES);
            for (uint16_t h = 0; h < INDEX_HEADS; ++h) {
                __ubuf__ half* src = iInRow + h * INDEX_WIDTH;
                __ubuf__ half* dst = iqOutRow + h * INDEX_WIDTH;
                V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(bcast, invRow + QUERY_HEADS + KV_HEADS + h);
                NORM_AND_ROT_64(src, dst);
                Load(d, src + 1 * LANES, mask);
                V::Mul(p, d, bcast, mask);
                V::Mul(p, p, qs1, mask);
                Store(dst + 1 * LANES, p, mask);
            }
        }
#undef NORM_AND_ROT_64
    }
}

// NOLINTNEXTLINE(cpp/function-metrics)
template <bool EmitRaw>
__aicore__ inline void Prepare(GM_ADDR qAndGate, GM_ADDR kProjection, GM_ADDR vProjection, GM_ADDR indexProjection,
                               GM_ADDR rotary, GM_ADDR qGain, GM_ADDR kGain, GM_ADDR indexGain, GM_ADDR lastLiveRow,
                               GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR gate, GM_ADDR indexQuery,
                               GM_ADDR rawKey, const Qwen4QsaPrepareTiling& plan)
{
    if (plan.indexStride < INDEX_USED) {
        return;
    }
    uint32_t activeRows = plan.rows;
    static_assert(sizeof(Qwen4QsaPrepareTiling) % 8U == 0U, "Qwen4QsaPrepareTiling must be 8-byte aligned");
    if ((plan.reserved != 0U) && (lastLiveRow != nullptr)) {
        LocalMemAllocator<Hardware::UB> scalarUb;
        auto liveUb = scalarUb.Alloc<int32_t>(8U);
        GlobalTensor<int32_t> liveRow;
        liveRow.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
        DataCopyExtParams liveParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(liveUb, liveRow, liveParams, padParams);
        Fence<HardEvent::MTE2_S>();
        const int32_t last = liveUb.GetValue(0);
        if ((last >= 0) && (static_cast<uint32_t>(last) < plan.rows)) {
            activeRows = static_cast<uint32_t>(last) + 1U;
        }
    }

    auto qg = HalfTensor(qAndGate, static_cast<uint64_t>(plan.rows) * 2 * QUERY_WIDTH);
    auto kg = HalfTensor(kProjection, static_cast<uint64_t>(plan.rows) * KV_WIDTH);
    auto vg = HalfTensor(vProjection, static_cast<uint64_t>(plan.rows) * KV_WIDTH);
    auto ig = HalfTensor(indexProjection, static_cast<uint64_t>(plan.rows) * plan.indexStride);
    auto factors = HalfTensor(rotary, static_cast<uint64_t>(plan.rows) * 2 * ROTARY_WIDTH);
    auto qgWeight = HalfTensor(qGain, HEAD_WIDTH);
    auto kgWeight = HalfTensor(kGain, HEAD_WIDTH);
    auto iqWeight = HalfTensor(indexGain, INDEX_WIDTH);
    auto q = HalfTensor(query, static_cast<uint64_t>(plan.rows) * QUERY_WIDTH);
    auto k = HalfTensor(key, static_cast<uint64_t>(plan.rows) * KV_WIDTH);
    auto v = HalfTensor(value, static_cast<uint64_t>(plan.rows) * KV_WIDTH);
    auto g = HalfTensor(gate, static_cast<uint64_t>(plan.rows) * QUERY_WIDTH);
    auto iq = HalfTensor(indexQuery, static_cast<uint64_t>(plan.rows) * INDEX_HEADS * INDEX_WIDTH);
    auto ik = HalfTensor(EmitRaw ? rawKey : indexProjection, static_cast<uint64_t>(plan.rows) * INDEX_WIDTH);

    LocalMemAllocator<Hardware::UB> ub;
    auto qScale = ub.Alloc<float>(HEAD_WIDTH);
    auto kScale = ub.Alloc<float>(HEAD_WIDTH);
    auto iScale = ub.Alloc<float>(INDEX_WIDTH);
    auto means = ub.Alloc<float>(64);
    auto invs = ub.Alloc<float>(64);
    auto tmpGain = ub.Alloc<half>(HEAD_WIDTH * 2 + INDEX_WIDTH);

    LocalTensor<half> qgBuf[2];
    LocalTensor<half> kIn[2];
    LocalTensor<half> vIn[2];
    LocalTensor<half> kOut[2];
    LocalTensor<half> idxIn[2];
    LocalTensor<half> iqOut[2];
    LocalTensor<half> ropeIn[2];
    for (uint32_t s = 0; s < 2; ++s) {
        qgBuf[s] = ub.Alloc<half>(MAX_BATCH * 2 * QUERY_WIDTH);
        kIn[s] = ub.Alloc<half>(MAX_BATCH * KV_WIDTH);
        vIn[s] = ub.Alloc<half>(MAX_BATCH * KV_WIDTH);
        kOut[s] = ub.Alloc<half>(MAX_BATCH * KV_WIDTH);
        idxIn[s] = ub.Alloc<half>(MAX_BATCH * INDEX_USED);
        iqOut[s] = ub.Alloc<half>(MAX_BATCH * INDEX_HEADS * INDEX_WIDTH);
        ropeIn[s] = ub.Alloc<half>(MAX_BATCH * 2 * ROTARY_WIDTH);
    }

    DataCopy(tmpGain, qgWeight, HEAD_WIDTH);
    DataCopy(tmpGain[HEAD_WIDTH], kgWeight, HEAD_WIDTH);
    DataCopy(tmpGain[2 * HEAD_WIDTH], iqWeight, INDEX_WIDTH);
    Fence<HardEvent::MTE2_V>();
    PreloadGainPlusOne<HEAD_WIDTH>(qScale, tmpGain);
    PreloadGainPlusOne<HEAD_WIDTH>(kScale, tmpGain[HEAD_WIDTH]);
    PreloadGainPlusOne<INDEX_WIDTH>(iScale, tmpGain[2 * HEAD_WIDTH]);
    Duplicate(means, 1.0f, 64);
    PipeBarrier<PIPE_V>();

    QsaPrepBatchCtx ctx{};
    // LocalTensor::GetPhyAddr returns UB byte offset; cast to typed __ubuf__ pointers.
    ctx.qScalePtr = reinterpret_cast<__ubuf__ float*>(qScale.GetPhyAddr());
    // LocalTensor::GetPhyAddr returns UB byte offset; cast to typed __ubuf__ pointers.
    ctx.kScalePtr = reinterpret_cast<__ubuf__ float*>(kScale.GetPhyAddr());
    // LocalTensor::GetPhyAddr returns UB byte offset; cast to typed __ubuf__ pointers.
    ctx.iScalePtr = reinterpret_cast<__ubuf__ float*>(iScale.GetPhyAddr());
    // LocalTensor::GetPhyAddr returns UB byte offset; cast to typed __ubuf__ pointers.
    ctx.meansBuf = reinterpret_cast<__ubuf__ float*>(means.GetPhyAddr());
    // LocalTensor::GetPhyAddr returns UB byte offset; cast to typed __ubuf__ pointers.
    ctx.invBuf = reinterpret_cast<__ubuf__ float*>(invs.GetPhyAddr());
    ctx.epsilon = plan.epsilon;

    const bool idxContig = (plan.indexStride == INDEX_USED);
    const uint16_t idxGapBlocks = static_cast<uint16_t>((plan.indexStride - INDEX_USED) * sizeof(half) / 32);

#define ISSUE_LOAD(ROW, BATCH, SLOT)                                                                                   \
    do {                                                                                                               \
        const uint32_t issueLoadRow_ = (ROW);                                                                          \
        const uint32_t issueLoadBatch_ = (BATCH);                                                                      \
        const uint32_t issueLoadSlot_ = (SLOT);                                                                        \
        DataCopy(qgBuf[issueLoadSlot_], qg[static_cast<uint64_t>(issueLoadRow_) * 2 * QUERY_WIDTH],                    \
                 issueLoadBatch_ * 2 * QUERY_WIDTH);                                                                   \
        DataCopy(kIn[issueLoadSlot_], kg[static_cast<uint64_t>(issueLoadRow_) * KV_WIDTH], issueLoadBatch_* KV_WIDTH); \
        DataCopy(vIn[issueLoadSlot_], vg[static_cast<uint64_t>(issueLoadRow_) * KV_WIDTH], issueLoadBatch_* KV_WIDTH); \
        DataCopy(ropeIn[issueLoadSlot_], factors[static_cast<uint64_t>(issueLoadRow_) * 2 * ROTARY_WIDTH],             \
                 issueLoadBatch_ * 2 * ROTARY_WIDTH);                                                                  \
        if (idxContig || issueLoadBatch_ == 1U) {                                                                      \
            DataCopy(idxIn[issueLoadSlot_], ig[static_cast<uint64_t>(issueLoadRow_) * plan.indexStride],               \
                     issueLoadBatch_* INDEX_USED);                                                                     \
        } else {                                                                                                       \
            const DataCopyParams issueLoadIdxParams_{static_cast<uint16_t>(issueLoadBatch_),                           \
                                                     static_cast<uint16_t>(INDEX_USED * sizeof(half) / 32),            \
                                                     idxGapBlocks, 0};                                                 \
            DataCopy(idxIn[issueLoadSlot_], ig[static_cast<uint64_t>(issueLoadRow_) * plan.indexStride],               \
                     issueLoadIdxParams_);                                                                             \
        }                                                                                                              \
    } while (0)

#define ISSUE_STORE(ROW, BATCH, SLOT)                                                                                  \
    do {                                                                                                               \
        const uint32_t issueStoreRow_ = (ROW);                                                                         \
        const uint32_t issueStoreBatch_ = (BATCH);                                                                     \
        const uint32_t issueStoreSlot_ = (SLOT);                                                                       \
        const DataCopyParams issueStoreQgParams_{static_cast<uint16_t>(issueStoreBatch_ * QUERY_HEADS),                \
                                                 static_cast<uint16_t>(HEAD_WIDTH * sizeof(half) / 32),                \
                                                 static_cast<uint16_t>(HEAD_WIDTH * sizeof(half) / 32), 0};            \
        DataCopy(q[static_cast<uint64_t>(issueStoreRow_) * QUERY_WIDTH], qgBuf[issueStoreSlot_], issueStoreQgParams_); \
        DataCopy(g[static_cast<uint64_t>(issueStoreRow_) * QUERY_WIDTH], qgBuf[issueStoreSlot_][HEAD_WIDTH],           \
                 issueStoreQgParams_);                                                                                 \
        DataCopy(k[static_cast<uint64_t>(issueStoreRow_) * HEAD_WIDTH], kOut[issueStoreSlot_],                         \
                 issueStoreBatch_* HEAD_WIDTH);                                                                        \
        DataCopy(k[static_cast<uint64_t>(plan.rows + issueStoreRow_) * HEAD_WIDTH],                                    \
                 kOut[issueStoreSlot_][issueStoreBatch_ * HEAD_WIDTH], issueStoreBatch_* HEAD_WIDTH);                  \
        if (issueStoreBatch_ == 1U) {                                                                                  \
            DataCopy(v[static_cast<uint64_t>(issueStoreRow_) * HEAD_WIDTH], vIn[issueStoreSlot_], HEAD_WIDTH);         \
            DataCopy(v[static_cast<uint64_t>(plan.rows + issueStoreRow_) * HEAD_WIDTH],                                \
                     vIn[issueStoreSlot_][HEAD_WIDTH], HEAD_WIDTH);                                                    \
            if constexpr (EmitRaw) {                                                                                   \
                DataCopy(ik[static_cast<uint64_t>(issueStoreRow_) * INDEX_WIDTH],                                      \
                         idxIn[issueStoreSlot_][INDEX_HEADS * INDEX_WIDTH], INDEX_WIDTH);                              \
            }                                                                                                          \
        } else {                                                                                                       \
            const DataCopyParams issueStoreVParams_{static_cast<uint16_t>(issueStoreBatch_),                           \
                                                    static_cast<uint16_t>(HEAD_WIDTH * sizeof(half) / 32),             \
                                                    static_cast<uint16_t>(HEAD_WIDTH * sizeof(half) / 32), 0};         \
            DataCopy(v[static_cast<uint64_t>(issueStoreRow_) * HEAD_WIDTH], vIn[issueStoreSlot_], issueStoreVParams_); \
            DataCopy(v[static_cast<uint64_t>(plan.rows + issueStoreRow_) * HEAD_WIDTH],                                \
                     vIn[issueStoreSlot_][HEAD_WIDTH], issueStoreVParams_);                                            \
            const DataCopyParams issueStoreIkParams_{                                                                  \
                static_cast<uint16_t>(issueStoreBatch_), static_cast<uint16_t>(INDEX_WIDTH * sizeof(half) / 32),       \
                static_cast<uint16_t>(INDEX_HEADS * INDEX_WIDTH * sizeof(half) / 32), 0};                              \
            if constexpr (EmitRaw) {                                                                                   \
                DataCopy(ik[static_cast<uint64_t>(issueStoreRow_) * INDEX_WIDTH],                                      \
                         idxIn[issueStoreSlot_][INDEX_HEADS * INDEX_WIDTH], issueStoreIkParams_);                      \
            }                                                                                                          \
        }                                                                                                              \
        DataCopy(iq[static_cast<uint64_t>(issueStoreRow_) * INDEX_HEADS * INDEX_WIDTH], iqOut[issueStoreSlot_],        \
                 issueStoreBatch_* INDEX_HEADS* INDEX_WIDTH);                                                          \
    } while (0)

    const uint32_t numSteps = (activeRows + MAX_BATCH - 1U) / MAX_BATCH;
    if (numSteps > 0) {
        const uint32_t b0 = (activeRows < MAX_BATCH) ? activeRows : MAX_BATCH;
        ISSUE_LOAD(0U, b0, 0U);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }

    for (uint32_t step = 0; step < numSteps; ++step) {
        const uint32_t row = step * MAX_BATCH;
        const uint32_t bCnt = (activeRows - row < MAX_BATCH) ? (activeRows - row) : MAX_BATCH;
        const uint32_t s = step & 1U;
        const uint32_t ns = 1U - s;

        if (step + 1 < numSteps) {
            if (step >= 1) {
                if (ns == 0) {
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                } else {
                    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
                }
            }
            const uint32_t nextRow = (step + 1) * MAX_BATCH;
            const uint32_t nextBatch = (activeRows - nextRow < MAX_BATCH) ? (activeRows - nextRow) : MAX_BATCH;
            ISSUE_LOAD(nextRow, nextBatch, ns);
            if (ns == 0) {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
            }
        }

        if (s == 0) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        } else {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        if (step >= 2) {
            if (s == 0) {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            } else {
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
            }
        }

        // LocalTensor::GetPhyAddr returns UB byte offset; cast to typed __ubuf__ pointers.
        ctx.qgBase = reinterpret_cast<__ubuf__ half*>(qgBuf[s].GetPhyAddr());
        // LocalTensor::GetPhyAddr returns UB byte offset; cast to typed __ubuf__ pointers.
        ctx.kInBase = reinterpret_cast<__ubuf__ half*>(kIn[s].GetPhyAddr());
        // LocalTensor::GetPhyAddr returns UB byte offset; cast to typed __ubuf__ pointers.
        ctx.kOutBase = reinterpret_cast<__ubuf__ half*>(kOut[s].GetPhyAddr());
        // LocalTensor::GetPhyAddr returns UB byte offset; cast to typed __ubuf__ pointers.
        ctx.iInBase = reinterpret_cast<__ubuf__ half*>(idxIn[s].GetPhyAddr());
        // LocalTensor::GetPhyAddr returns UB byte offset; cast to typed __ubuf__ pointers.
        ctx.iqOutBase = reinterpret_cast<__ubuf__ half*>(iqOut[s].GetPhyAddr());
        // LocalTensor::GetPhyAddr returns UB byte offset; cast to typed __ubuf__ pointers.
        ctx.ropeBase = reinterpret_cast<__ubuf__ half*>(ropeIn[s].GetPhyAddr());
        ctx.batch = bCnt;
        ProcessBatch(ctx);

        if (s == 0) {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        } else {
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        }

        ISSUE_STORE(row, bCnt, s);

        if (step + 2 < numSteps) {
            if (s == 0) {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            } else {
                SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
        }
    }
#undef ISSUE_LOAD
#undef ISSUE_STORE
    PipeBarrier<PIPE_MTE3>();
}
} // namespace qwen4_prepare
