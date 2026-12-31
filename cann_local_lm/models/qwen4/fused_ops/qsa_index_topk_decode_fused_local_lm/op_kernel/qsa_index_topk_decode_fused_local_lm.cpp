// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * Fused QsaIndexTopkDecodeFusedLocalLM (Kirin X90, 1 AI Core, 0 reg-WAIT):
 *   Fuses QsaIndexKeyCompress + QsaIndexCacheAppend (in-place 256B RMW) +
 *   QsaIndexTopKDecode into a single AI Core launch for decode rows = 1..4:
 *     - Phase 0: Compress 0..1 newly completed group (mean + RMSNorm + 64-dim RoPE),
 *                update history[oldGroups] in-place, emit tail_checkpoints [5,4,128]
 *                and kv_range [3] for QsaKvCacheAppendLocalLM.
 *     - Fast path: Dense short-circuit when maxComplete <= 256 (0 Cube, 0 history reads!).
 *     - Sparse path: Pass 1 TILE_G=128 Cube scoring + Pass 2 Kirin X90 hardware
 *                    dhistv2 radix histogram + vsqz/vstur compaction (bit-exact parity).
 */
#include "kernel_operator.h"
#include "qwen4_qsa_rope.h"
#include "qwen4_qsa_index_topk_decode_fused_tiling.h"

namespace {
using namespace AscendC;
using qwen4_hc::HalfTensor;
using qwen4_hc::Load;
using qwen4_hc::RefineInverse;
using qwen4_hc::RoundHalf;
using qwen4_hc::Store;
namespace V = MicroAPI;

constexpr uint32_t K_DIM = 128U;
constexpr uint32_t IDX_FRAC = 16U;
constexpr uint32_t INDEX_HEADS = 4U;
constexpr uint32_t MAX_ROWS = 4U;
constexpr uint32_t Q_ROWS_MAX = MAX_ROWS * INDEX_HEADS; // 16
constexpr uint32_t GROUP_TOKENS = 4U;
constexpr uint32_t GROUP_BUDGET = 256U;
constexpr uint32_t TOKEN_BUDGET = GROUP_BUDGET * GROUP_TOKENS; // 1024
constexpr uint32_t OUT_SLOTS = 1032U;
constexpr uint32_t MAX_GROUPS = qwen4_qsa::kMaxContext / GROUP_TOKENS; // 65536
constexpr uint32_t GROUP_VALUES = GROUP_TOKENS * K_DIM;                // 512

constexpr uint32_t TILE_G = 128U;
constexpr uint32_t LANES32 = 64U;
constexpr uint32_t LANES16 = 128U;
constexpr uint32_t LANES8 = 256U;
constexpr uint32_t HALF_TILE_G = 64U;
constexpr uint32_t TILE_ELEMS = TILE_G * K_DIM;          // 16384 half (32 KiB)
constexpr uint32_t RING_TILES = 4U;                      // 4 x 128 = 512 groups/slab
constexpr uint32_t SLAB_G = RING_TILES * TILE_G;         // 512 groups/slab
constexpr uint32_t RING_ELEMS = RING_TILES * TILE_ELEMS; // 65536 half (128 KiB)
constexpr uint32_t RING_SLOTS = 2U;                      // 2 x 128 KiB = 256 KiB L1 ping-pong
constexpr uint32_t CL1_ELEMS = Q_ROWS_MAX * TILE_G;      // 2048 half (4 KiB)
constexpr uint32_t CHUNK_G = 32768U;                     // 64 KiB UB per chunk (<= 2 chunks for 256K)
constexpr uint32_t EQ_STRIP_G = 4096U;                   // 4096 groups/strip -> 8.5 KiB UB
constexpr uint32_t GT_BUF_ELEMS = 512U;
constexpr uint32_t EQ_BUF_ELEMS = EQ_STRIP_G + 256U;

constexpr V::CastTrait CAST_F16_F32 = {
    V::RegLayout::ZERO,
    V::SatMode::SAT,
    V::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE,
};
constexpr V::CastTrait CAST_I32_I16 = {
    V::RegLayout::ZERO,
    V::SatMode::NO_SAT,
    V::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE,
};

template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1>
__aicore__ inline void SetFlag2(uint32_t sel)
{
    if (sel == 0U) {
        set_flag(Src, Dst, E0);
    } else {
        set_flag(Src, Dst, E1);
    }
}

template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1>
__aicore__ inline void WaitFlag2(uint32_t sel)
{
    if (sel == 0U) {
        wait_flag(Src, Dst, E0);
    } else {
        wait_flag(Src, Dst, E1);
    }
}

__simd_vf__ inline void IdxFillNegOneI32VF(__ubuf__ int32_t* dst, uint32_t count)
{
    const uint32_t steps = (count + LANES32 - 1U) / LANES32;
    auto m32 = V::CreateMask<int32_t>();
    V::RegTensor<int32_t> neg;
    V::Duplicate(neg, static_cast<int32_t>(-1), m32);
    for (uint32_t i = 0U; i < steps; ++i) {
        V::DataCopy(dst + i * LANES32, neg, m32);
    }
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
}

__aicore__ inline void FillNegOneI32(__ubuf__ int32_t* dst, uint32_t count) { VF_CALL<IdxFillNegOneI32VF>(dst, count); }

__simd_vf__ inline void IdxFillDenseRowTokensVF(__ubuf__ int32_t* dst, uint32_t mainToks)
{
    constexpr uint32_t kSteps = (OUT_SLOTS + LANES32 - 1U) / LANES32;
    auto m32 = V::CreateMask<int32_t>();
    V::RegTensor<int32_t> idx, neg, lim, out;
    V::Arange(idx, static_cast<int32_t>(0));
    V::Duplicate(neg, static_cast<int32_t>(-1), m32);
    V::Duplicate(lim, static_cast<int32_t>(mainToks), m32);
    for (uint32_t i = 0U; i < kSteps; ++i) {
        V::MaskReg valid;
        V::Compare<int32_t, CMPMODE::LT>(valid, idx, lim, m32);
        V::Select(out, idx, neg, valid);
        V::DataCopy(dst + i * LANES32, out, m32);
        V::Adds(idx, idx, static_cast<int32_t>(LANES32), m32);
    }
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
}

__aicore__ inline void FillDenseRowTokens(__ubuf__ int32_t* dst, uint32_t complete, uint32_t visible)
{
    const uint32_t mainToks = complete * GROUP_TOKENS;
    const uint32_t tailToks = visible - mainToks;
    VF_CALL<IdxFillDenseRowTokensVF>(dst, mainToks);
    if (tailToks > 0U) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        for (uint32_t i = 0U; i < tailToks; ++i) {
            dst[TOKEN_BUDGET + i] = static_cast<int32_t>(mainToks + i);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
}

__simd_vf__ inline void IdxBuildTailCheckpointsVF(__ubuf__ half* srcWin, __ubuf__ half* ckptDst, uint32_t past,
                                                  uint32_t live)
{
    auto m16 = V::CreateMask<uint16_t>();
    V::RegTensor<uint16_t> z;
    V::Duplicate(z, static_cast<uint16_t>(0U), m16);
    auto* s16 = reinterpret_cast<__ubuf__ uint16_t*>(srcWin);
    auto* d16 = reinterpret_cast<__ubuf__ uint16_t*>(ckptDst);
    for (uint32_t slot = 0U; slot < 5U; ++slot) {
        const uint32_t pref = (slot == 4U || slot > live) ? live : slot;
        const uint32_t tailCount = (past + pref) % GROUP_TOKENS;
        const uint32_t srcStart = past + pref - tailCount;
        auto* slotDst = d16 + slot * GROUP_VALUES;
        for (uint32_t r = 0U; r < GROUP_TOKENS; ++r) {
            if (r < tailCount) {
                V::RegTensor<uint16_t> rowV;
                V::DataCopy(rowV, s16 + (srcStart + r) * K_DIM);
                V::DataCopy(slotDst + r * K_DIM, rowV, m16);
            } else {
                V::DataCopy(slotDst + r * K_DIM, z, m16);
            }
        }
    }
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
}

__aicore__ inline void MeanAndNorm(LocalTensor<half> group, LocalTensor<half> gain, LocalTensor<half> output,
                                   float epsilon)
{
    auto* raw = reinterpret_cast<__ubuf__ half*>(group.GetPhyAddr());
    auto* gamma = reinterpret_cast<__ubuf__ half*>(gain.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ half*>(output.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto all = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> values[2], a, norm;
#pragma unroll
        for (uint16_t part = 0U; part < 2U; ++part) {
            Load(values[part], raw + part * LANES32, all);
#pragma unroll
            for (uint16_t row = 1U; row < GROUP_TOKENS; ++row) {
                Load(a, raw + row * K_DIM + part * LANES32, all);
                V::Add(values[part], values[part], a, all);
            }
            V::Muls(values[part], values[part], 0.25f, all);
            RoundHalf(values[part], all);
        }
        V::RegTensor<float> b, inv, scale, ones;
        V::Mul(a, values[0], values[0], all);
        V::Mul(b, values[1], values[1], all);
        V::Add(a, a, b, all);
        V::ReduceSum(norm, a, all);
        V::Muls(norm, norm, 1.0f / static_cast<float>(K_DIM), first);
        V::Adds(norm, norm, epsilon, first);
        V::Duplicate(ones, 1.0f, first);
        RefineInverse(inv, norm, ones, first);
        V::Duplicate(scale, inv, all);
#pragma unroll
        for (uint16_t part = 0U; part < 2U; ++part) {
            Load(a, gamma + part * LANES32, all);
            V::Adds(a, a, 1.0f, all);
            V::Mul(b, values[part], scale, all);
            V::Mul(b, b, a, all);
            Store(dst + part * LANES32, b, all);
        }
    }
}

__aicore__ inline void Phase0CompressAndAppend(GM_ADDR rawAddr, GM_ADDR tailAddr, GM_ADDR grotAddr, GM_ADDR gainAddr,
                                               GM_ADDR histAddr, GM_ADDR extAddr, GM_ADDR ckptAddr, GM_ADDR kvRangeAddr,
                                               const QsaIndexTopkDecodeFusedTiling& plan, uint32_t& outBegin,
                                               uint32_t& outLive)
{
    const uint32_t rows = plan.rows;
    const uint32_t numGroups = plan.groups;
    const uint32_t capacity = numGroups * GROUP_TOKENS;

    auto newKeys = HalfTensor(rawAddr, static_cast<uint64_t>(rows) * K_DIM);
    auto oldTail = HalfTensor(tailAddr, GROUP_VALUES);
    auto rope = HalfTensor(grotAddr, static_cast<uint64_t>(2U * qwen4_qsa::kRotaryWidth));
    auto gamma = HalfTensor(gainAddr, K_DIM);
    auto histGm = HalfTensor(histAddr, static_cast<uint64_t>(numGroups) * K_DIM);
    auto tailBank = HalfTensor(ckptAddr, static_cast<uint64_t>(5U) * GROUP_VALUES);

    GlobalTensor<int32_t> extGm, rangeGm;
    extGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(extAddr), 2U);
#ifndef QWEN4_QSA_VERIFY_FUSED
    rangeGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(kvRangeAddr), 3U);
#endif

    LocalMemAllocator<Hardware::UB> ub0;
    auto ctlUb = ub0.Alloc<int32_t>(8U);
    auto rangeUb = ub0.Alloc<int32_t>(8U);
    auto srcWinUb = ub0.Alloc<half>(8U * K_DIM);
    auto ckptUb = ub0.Alloc<half>(5U * GROUP_VALUES);
    auto factorsUb = ub0.Alloc<half>(2U * qwen4_qsa::kRotaryWidth);
    auto gainUb = ub0.Alloc<half>(K_DIM);
    auto keyUb = ub0.Alloc<half>(K_DIM);

    DataCopyPad(ctlUb, extGm, DataCopyExtParams{1U, static_cast<uint32_t>(2U * sizeof(int32_t)), 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    const int32_t rawPrefix = ctlUb.GetValue(0);
    const int32_t rawRequested = ctlUb.GetValue(1);
    const bool legal = (rawPrefix >= 0) && (rawRequested >= 0) && (static_cast<uint32_t>(rawPrefix) <= capacity) &&
                       (static_cast<uint32_t>(rawRequested) <= rows) &&
                       (static_cast<uint32_t>(rawRequested) <= capacity - static_cast<uint32_t>(rawPrefix));
    const uint32_t begin = legal ? static_cast<uint32_t>(rawPrefix) : 0U;
    const uint32_t live = legal ? static_cast<uint32_t>(rawRequested) : 0U;
    const uint32_t end = begin + live;
    const uint32_t past = begin % GROUP_TOKENS;
    const uint32_t oldGroups = begin / GROUP_TOKENS;
    const uint32_t completed = (past + live) / GROUP_TOKENS; // 0 or 1 for rows <= 4

    outBegin = begin;
    outLive = live;

#ifndef QWEN4_QSA_VERIFY_FUSED
    // Emit kv_range = [begin, end, 0] for QsaKvCacheAppendLocalLM.
    rangeUb.SetValue(0, static_cast<int32_t>(begin));
    rangeUb.SetValue(1, static_cast<int32_t>(end));
    rangeUb.SetValue(2, 0);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    DataCopyPad(rangeGm, rangeUb, DataCopyExtParams{1U, static_cast<uint32_t>(3U * sizeof(int32_t)), 0U, 0U, 0U});
#endif

    // Single-shot GM prefetch for BOTH group compression (srcWinUb[0..4)) AND all 5 tail checkpoints!
    const bool needComp = (completed > 0U && oldGroups < numGroups);
    if (past > 0U) {
        DataCopy(srcWinUb[0], oldTail[0], past * K_DIM);
    }
    if (live > 0U) {
        DataCopy(srcWinUb[past * K_DIM], newKeys[0], live * K_DIM);
    }
    if (needComp) {
        DataCopy(gainUb, gamma, K_DIM);
        DataCopy(factorsUb, rope, 2U * qwen4_qsa::kRotaryWidth);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    if (needComp) {
        MeanAndNorm(srcWinUb, gainUb, keyUb, plan.epsilon);
        PipeBarrier<PIPE_V>();
        qwen4_qsa::Rotate(keyUb, factorsUb);
        PipeBarrier<PIPE_V>();
    }
    VF_CALL<IdxBuildTailCheckpointsVF>(reinterpret_cast<__ubuf__ half*>(srcWinUb.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ half*>(ckptUb.GetPhyAddr()), past, live);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (needComp) {
        DataCopy(histGm[static_cast<uint64_t>(oldGroups) * K_DIM], keyUb, K_DIM);
    }
    DataCopy(tailBank[0], ckptUb[0], 5U * GROUP_VALUES);

    // Ensure in-place history write, tail checkpoints, and kv_range drain before ub0 scope exits.
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

__aicore__ inline Nd2NzParams MakeGroupTileCopy()
{
    Nd2NzParams copy{};
    copy.ndNum = 1U;
    copy.nValue = TILE_G;
    copy.dValue = K_DIM;
    copy.srcDValue = K_DIM;
    copy.dstNzC0Stride = TILE_G;
    copy.dstNzNStride = 1U;
    return copy;
}

__aicore__ inline void QueueGroupSlab(LocalTensor<half>& bL1, const GlobalTensor<half>& groupsGm, uint32_t slabIdx,
                                      uint32_t totalTiles)
{
    const auto tileCopy = MakeGroupTileCopy();
    const uint32_t ring = slabIdx & 1U;
    const uint32_t tStart = slabIdx * RING_TILES;
    const uint32_t nTiles = (tStart + RING_TILES <= totalTiles) ? RING_TILES : (totalTiles - tStart);
    const uint32_t ringBase = ring * RING_ELEMS;
    for (uint32_t i = 0U; i < nTiles; ++i) {
        const uint64_t gmOff = static_cast<uint64_t>(tStart + i) * static_cast<uint64_t>(TILE_ELEMS);
        DataCopy(bL1[ringBase + i * TILE_ELEMS], groupsGm[gmOff], tileCopy);
    }
    SetFlag2<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(ring);
}

// Direct L0C->UB FP16 Fixpipe (zero BAR.F, zero cL1 bounce, zero MTE1 contention!).
__aicore__ inline void IdxDirectCcToUb(const LocalTensor<half>& dst, const LocalTensor<half>& src, uint16_t m,
                                       uint16_t n, uint16_t srcStride, uint32_t dstStride)
{
    copy_matrix_cc_to_ub(
        reinterpret_cast<__ubuf__ half*>(dst.GetPhyAddr()), reinterpret_cast<__cc__ half*>(src.GetPhyAddr()), 0U, n, m,
        dstStride, srcStride, 0U, 0U, static_cast<uint64_t>(QuantMode_t::NoQuant), 0U, false, true,
        static_cast<uint64_t>(QuantMode_post::NoConv), 0U, false, false, 0U, false, false, false, false);
}

// Fused ReLU + 4-head sum + in-place FP32->hi16 bit-extract (0 UB round-trip, 0 LocalMemBar, <=10 live regs!).
__simd_vf__ inline void IdxSumHeads128ToHi16VF(__ubuf__ half* src, __ubuf__ int16_t* dst, uint32_t rows)
{
    auto all = V::CreateMask<float>();
    V::RegTensor<float> zero;
    V::Duplicate(zero, 0.0f, all);
    for (uint32_t r = 0U; r < rows; ++r) {
        auto* rowSrc = src + r * INDEX_HEADS * TILE_G;
        auto* rowDst = dst + r * SLAB_G;
        for (uint32_t h = 0U; h < 2U; ++h) {
            const uint32_t off = h * HALF_TILE_G;
            V::RegTensor<half> h0, h1, h2, h3;
            V::RegTensor<float> a, b, c, d, sum;
            V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(h0, rowSrc + off);
            V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(h1, rowSrc + TILE_G + off);
            V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(h2, rowSrc + 2U * TILE_G + off);
            V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(h3, rowSrc + 3U * TILE_G + off);
            V::Cast<float, half, CAST_F16_F32>(a, h0, all);
            V::Cast<float, half, CAST_F16_F32>(b, h1, all);
            V::Cast<float, half, CAST_F16_F32>(c, h2, all);
            V::Cast<float, half, CAST_F16_F32>(d, h3, all);
            V::Max(a, a, zero, all);
            V::Max(b, b, zero, all);
            V::Max(c, c, zero, all);
            V::Max(d, d, zero, all);
            V::Add(sum, a, b, all);
            V::Add(sum, sum, c, all);
            V::Add(sum, sum, d, all);
            auto& bits = reinterpret_cast<V::RegTensor<int32_t>&>(sum);
            V::RegTensor<int16_t> hi16;
            V::ShiftRights(bits, bits, static_cast<int16_t>(16), all);
            V::Cast<int16_t, int32_t, CAST_I32_I16>(hi16, bits, all);
            V::DataCopy<int16_t, V::StoreDist::DIST_PACK_B32>(rowDst + off, hi16, all);
        }
    }
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
}

__simd_vf__ inline void IdxPadHi16TailVF(__ubuf__ int16_t* blockPtr, uint32_t rem)
{
    auto m16 = V::CreateMask<int16_t>();
    V::RegTensor<int16_t> neg1, id0, id1, v0, v1;
    V::MaskReg keep0, keep1;
    V::Duplicate(neg1, static_cast<int16_t>(-1), m16);
    V::Arange<int16_t>(id0, static_cast<int16_t>(0));
    V::Arange<int16_t>(id1, static_cast<int16_t>(128));
    V::DataCopy(v0, blockPtr);
    V::DataCopy(v1, blockPtr + 128U);
    V::CompareScalar<int16_t, CMPMODE::LT>(keep0, id0, static_cast<int16_t>(rem), m16);
    V::CompareScalar<int16_t, CMPMODE::LT>(keep1, id1, static_cast<int16_t>(rem), m16);
    V::Select(v0, v0, neg1, keep0);
    V::Select(v1, v1, neg1, keep1);
    V::DataCopy(blockPtr, v0, m16);
    V::DataCopy(blockPtr + 128U, v1, m16);
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
}

__simd_vf__ inline void IdxHistHi8ChunkVF(__ubuf__ uint8_t* rawPtr, uint32_t aligned256, __ubuf__ uint16_t* histOut)
{
    const uint32_t iters = aligned256 >> 8U;
    auto m8 = V::CreateMask<uint8_t>();
    auto m16 = V::CreateMask<uint16_t>();
    V::RegTensor<uint16_t> histReg;
    V::Duplicate(histReg, static_cast<uint16_t>(0U), m16);
    uint32_t it = 0U;
    for (; it + 2U <= iters; it += 2U) {
        const uint32_t b0 = it << 9U;
        const uint32_t b1 = b0 + 512U;
        V::RegTensor<uint8_t> r0, r1, r2, r3, lo0, hi0, lo1, hi1;
        V::DataCopy(r0, rawPtr + b0);
        V::DataCopy(r1, rawPtr + b0 + 256U);
        V::DataCopy(r2, rawPtr + b1);
        V::DataCopy(r3, rawPtr + b1 + 256U);
        V::DeInterleave(lo0, hi0, r0, r1);
        V::DeInterleave(lo1, hi1, r2, r3);
        V::Histograms<uint8_t, uint16_t, V::HistogramsBinType::BIN0, V::HistogramsType::FREQUENCY>(histReg, hi0, m8);
        V::Histograms<uint8_t, uint16_t, V::HistogramsBinType::BIN0, V::HistogramsType::FREQUENCY>(histReg, hi1, m8);
    }
    if (it < iters) {
        const uint32_t b0 = it << 9U;
        V::RegTensor<uint8_t> r0, r1, lo0, hi0;
        V::DataCopy(r0, rawPtr + b0);
        V::DataCopy(r1, rawPtr + b0 + 256U);
        V::DeInterleave(lo0, hi0, r0, r1);
        V::Histograms<uint8_t, uint16_t, V::HistogramsBinType::BIN0, V::HistogramsType::FREQUENCY>(histReg, hi0, m8);
    }
    V::DataCopy(histOut, histReg, m16);
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
}

__simd_vf__ inline void IdxHistLo8ChunkVF(__ubuf__ uint8_t* rawPtr, uint32_t aligned256, uint32_t targetHiU,
                                          __ubuf__ uint16_t* histOut)
{
    const uint32_t iters = aligned256 >> 8U;
    const uint8_t targetHi = static_cast<uint8_t>(targetHiU);
    auto m8 = V::CreateMask<uint8_t>();
    auto m16 = V::CreateMask<uint16_t>();
    V::RegTensor<uint16_t> hist0, hist1;
    V::Duplicate(hist0, static_cast<uint16_t>(0U), m16);
    V::Duplicate(hist1, static_cast<uint16_t>(0U), m16);
    uint32_t it = 0U;
    for (; it + 2U <= iters; it += 2U) {
        const uint32_t b0 = it << 9U;
        const uint32_t b1 = b0 + 512U;
        V::RegTensor<uint8_t> r0, r1, r2, r3, lo0, hi0, lo1, hi1;
        V::MaskReg mb0, mb1;
        V::DataCopy(r0, rawPtr + b0);
        V::DataCopy(r1, rawPtr + b0 + 256U);
        V::DataCopy(r2, rawPtr + b1);
        V::DataCopy(r3, rawPtr + b1 + 256U);
        V::DeInterleave(lo0, hi0, r0, r1);
        V::DeInterleave(lo1, hi1, r2, r3);
        V::CompareScalar<uint8_t, CMPMODE::EQ>(mb0, hi0, targetHi, m8);
        V::CompareScalar<uint8_t, CMPMODE::EQ>(mb1, hi1, targetHi, m8);
        V::Histograms<uint8_t, uint16_t, V::HistogramsBinType::BIN0, V::HistogramsType::FREQUENCY>(hist0, lo0, mb0);
        V::Histograms<uint8_t, uint16_t, V::HistogramsBinType::BIN1, V::HistogramsType::FREQUENCY>(hist1, lo0, mb0);
        V::Histograms<uint8_t, uint16_t, V::HistogramsBinType::BIN0, V::HistogramsType::FREQUENCY>(hist0, lo1, mb1);
        V::Histograms<uint8_t, uint16_t, V::HistogramsBinType::BIN1, V::HistogramsType::FREQUENCY>(hist1, lo1, mb1);
    }
    if (it < iters) {
        const uint32_t b0 = it << 9U;
        V::RegTensor<uint8_t> r0, r1, lo0, hi0;
        V::MaskReg mb0;
        V::DataCopy(r0, rawPtr + b0);
        V::DataCopy(r1, rawPtr + b0 + 256U);
        V::DeInterleave(lo0, hi0, r0, r1);
        V::CompareScalar<uint8_t, CMPMODE::EQ>(mb0, hi0, targetHi, m8);
        V::Histograms<uint8_t, uint16_t, V::HistogramsBinType::BIN0, V::HistogramsType::FREQUENCY>(hist0, lo0, mb0);
        V::Histograms<uint8_t, uint16_t, V::HistogramsBinType::BIN1, V::HistogramsType::FREQUENCY>(hist1, lo0, mb0);
    }
    V::DataCopy(histOut, hist0, m16);
    V::DataCopy(histOut + 128U, hist1, m16);
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
}

__simd_vf__ inline void IdxSqueezeGtChunkVF(__ubuf__ int16_t* hiPtr, uint32_t aligned128, int32_t cutoffI,
                                            __ubuf__ int16_t* dstIdsPtr)
{
    const uint32_t iters = aligned128 >> 7U;
    const int16_t cutoff = static_cast<int16_t>(cutoffI);
    auto m128 = V::CreateMask<int16_t>();
    V::RegTensor<int16_t> idVec;
    V::Arange<int16_t>(idVec, static_cast<int16_t>(0));
    V::UnalignReg ureg;
    V::ClearSpr<SpecialPurposeReg::AR>();
    for (uint32_t it = 0U; it < iters; ++it) {
        V::RegTensor<int16_t> sc, packed;
        V::MaskReg gtM;
        V::DataCopy(sc, hiPtr + (it << 7U));
        V::CompareScalar<int16_t, CMPMODE::GT>(gtM, sc, cutoff, m128);
        V::Squeeze<int16_t, V::GatherMaskMode::STORE_REG>(packed, idVec, gtM);
        V::StoreUnAlign(dstIdsPtr, packed, ureg);
        V::Adds(idVec, idVec, static_cast<int16_t>(128), m128);
    }
    V::StoreUnAlignPost(dstIdsPtr, ureg);
}

__aicore__ inline uint32_t SqueezeGtChunk(__ubuf__ int16_t* hiPtr, uint32_t aligned128, int16_t cutoff,
                                          __ubuf__ int16_t* dstIdsPtr)
{
    VF_CALL<IdxSqueezeGtChunkVF>(hiPtr, aligned128, static_cast<int32_t>(cutoff), dstIdsPtr);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    return static_cast<uint32_t>(V::GetSpr<SpecialPurposeReg::AR>()) >> 1U;
}

__simd_vf__ inline void IdxSqueezeEqStripVF(__ubuf__ int16_t* hiStripPtr, uint32_t aligned128, int32_t baseOffI,
                                            int32_t cutoffI, __ubuf__ int16_t* dstIdsPtr)
{
    const uint32_t iters = aligned128 >> 7U;
    const int16_t cutoff = static_cast<int16_t>(cutoffI);
    auto m128 = V::CreateMask<int16_t>();
    V::RegTensor<int16_t> idVec;
    V::Arange<int16_t>(idVec, static_cast<int16_t>(baseOffI));
    V::UnalignReg ureg;
    V::ClearSpr<SpecialPurposeReg::AR>();
    for (uint32_t it = 0U; it < iters; ++it) {
        V::RegTensor<int16_t> sc, packed;
        V::MaskReg eqM;
        V::DataCopy(sc, hiStripPtr + (it << 7U));
        V::CompareScalar<int16_t, CMPMODE::EQ>(eqM, sc, cutoff, m128);
        V::Squeeze<int16_t, V::GatherMaskMode::STORE_REG>(packed, idVec, eqM);
        V::StoreUnAlign(dstIdsPtr, packed, ureg);
        V::Adds(idVec, idVec, static_cast<int16_t>(128), m128);
    }
    V::StoreUnAlignPost(dstIdsPtr, ureg);
}

__aicore__ inline uint32_t SqueezeEqStrip(__ubuf__ int16_t* hiStripPtr, uint32_t aligned128, int16_t baseOff,
                                          int16_t cutoff, __ubuf__ int16_t* dstIdsPtr)
{
    VF_CALL<IdxSqueezeEqStripVF>(hiStripPtr, aligned128, static_cast<int32_t>(baseOff), static_cast<int32_t>(cutoff),
                                 dstIdsPtr);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    return static_cast<uint32_t>(V::GetSpr<SpecialPurposeReg::AR>()) >> 1U;
}

__aicore__ inline void WriteGroupTokens64(LocalTensor<uint64_t>& tokens64, uint32_t slot, uint32_t group)
{
    const uint64_t start = static_cast<uint64_t>(group) * static_cast<uint64_t>(GROUP_TOKENS);
    tokens64.SetValue((slot << 1U) + 0U, start | ((start + 1ULL) << 32U));
    tokens64.SetValue((slot << 1U) + 1U, (start + 2ULL) | ((start + 3ULL) << 32U));
}

__aicore__ inline uint32_t EnsureHi16Chunk(LocalTensor<int16_t>& hi16ChunkUb, LocalTensor<int16_t> rowHi16L1,
                                           uint32_t ch, uint32_t complete, uint32_t& loadedChunk)
{
    const uint32_t cStart = ch * CHUNK_G;
    const uint32_t cLive = (complete - cStart < CHUNK_G) ? (complete - cStart) : CHUNK_G;
    const uint32_t aligned256 = (cLive + LANES8 - 1U) & ~(LANES8 - 1U);
    if (loadedChunk != ch) {
        if (loadedChunk != 0xFFFFFFFFU) {
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
        }
        DataCopy(hi16ChunkUb, rowHi16L1[cStart], aligned256);
        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
        // Zero-round-trip SIMD tail pad on the final partial 256-entry block (replaces L1->UB->S->UB->L1!).
        const uint32_t rem = cLive & (LANES8 - 1U);
        if (rem != 0U) {
            const uint32_t blkOff = cLive - rem;
            VF_CALL<IdxPadHi16TailVF>(reinterpret_cast<__ubuf__ int16_t*>(hi16ChunkUb.GetPhyAddr()) + blkOff, rem);
            PipeBarrier<PIPE_V>();
        }
        loadedChunk = ch;
    }
    return aligned256;
}

#ifdef QWEN4_QSA_VERIFY_FUSED
__aicore__ inline void FinishGroups(LocalTensor<int32_t>& groups, uint32_t row, uint32_t slots, uint32_t complete,
                                    uint32_t visible)
{
    const uint32_t start = row * kVerifyStride;
    const uint32_t tail = visible - complete * GROUP_TOKENS;
    for (uint32_t j = 0U; j < tail; ++j) {
        groups.SetValue(start + slots + j, static_cast<int32_t>(complete * GROUP_TOKENS + j));
    }
    groups.SetValue(start + slots + tail, -1);
    groups.SetValue(start + kVerifyStride - 1U, static_cast<int32_t>(slots * GROUP_TOKENS + tail));
}

__aicore__ inline void DenseGroups(LocalTensor<int32_t>& groups, uint32_t row, uint32_t complete, uint32_t visible)
{
    for (uint32_t g = 0U; g < complete; ++g) {
        groups.SetValue(row * kVerifyStride + g, static_cast<int32_t>(g * GROUP_TOKENS));
    }
    FinishGroups(groups, row, complete, complete, visible);
}
#endif

#ifdef QWEN4_QSA_VERIFY_FUSED
__simd_vf__ inline void IdxSqueezeStableVF(__ubuf__ int16_t* src, uint32_t aligned128, int32_t cutoffI,
                                           int32_t lastTieI, __ubuf__ int16_t* dst)
{
    // For positions <= lastTie use >= (score > cutoff-1); later positions use >.
    // Works cleanly for complete <= 32767 (up to 128K context!) with zero int16_t overflow.
    const uint32_t steps = aligned128 >> 7U;
    const int16_t cutoff = static_cast<int16_t>(cutoffI);
    const int16_t lastTie = static_cast<int16_t>(lastTieI);
    auto all = V::CreateMask<int16_t>();
    V::RegTensor<int16_t> id, inclusive, exclusive;
    V::Arange<int16_t>(id, static_cast<int16_t>(0));
    V::Duplicate(inclusive, static_cast<int16_t>(cutoff - 1), all);
    V::Duplicate(exclusive, cutoff, all);
    V::UnalignReg ureg;
    V::ClearSpr<SpecialPurposeReg::AR>();
    for (uint32_t i = 0U; i < steps; ++i) {
        V::RegTensor<int16_t> score, limit, packed;
        V::MaskReg before, selected;
        V::DataCopy(score, src + (i << 7U));
        V::CompareScalar<int16_t, CMPMODE::LE>(before, id, lastTie, all);
        V::Select(limit, inclusive, exclusive, before);
        V::Compare<int16_t, CMPMODE::GT>(selected, score, limit, all);
        V::Squeeze<int16_t, V::GatherMaskMode::STORE_REG>(packed, id, selected);
        V::StoreUnAlign(dst, packed, ureg);
        if (i + 1U < steps) {
            V::Adds(id, id, static_cast<int16_t>(128), all);
        }
    }
    V::StoreUnAlignPost(dst, ureg);
}

__aicore__ inline uint32_t SqueezeStable(__ubuf__ int16_t* src, uint32_t aligned128, int16_t cutoff, int16_t lastTie,
                                         __ubuf__ int16_t* dst)
{
    VF_CALL<IdxSqueezeStableVF>(src, aligned128, static_cast<int32_t>(cutoff), static_cast<int32_t>(lastTie), dst);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    return static_cast<uint32_t>(V::GetSpr<SpecialPurposeReg::AR>()) >> 1U;
}

__simd_vf__ inline void IdxEmitSparseGroupsVF(__ubuf__ uint16_t* input, __ubuf__ uint32_t* output)
{
    // Widen uint16_t -> uint32_t BEFORE *4 so group >= 16384 (64K..128K) never overflows uint16_t!
    auto m16 = V::CreateMask<uint16_t>();
    auto m32 = V::CreateMask<uint32_t>();
    V::RegTensor<uint16_t> zero;
    V::Duplicate(zero, static_cast<uint16_t>(0U), m16);
    for (uint32_t i = 0U; i < GROUP_BUDGET; i += 128U) {
        V::RegTensor<uint16_t> group, lo, hi;
        V::DataCopy(group, input + i);
        V::Interleave<uint16_t>(lo, hi, group, zero);
        auto& lo32 = reinterpret_cast<V::RegTensor<uint32_t>&>(lo);
        auto& hi32 = reinterpret_cast<V::RegTensor<uint32_t>&>(hi);
        V::Add(lo32, lo32, lo32, m32);
        V::Add(hi32, hi32, hi32, m32);
        V::Add(lo32, lo32, lo32, m32);
        V::Add(hi32, hi32, hi32, m32);
        V::DataCopy(output + i, lo32, m32);
        V::DataCopy(output + i + 64U, hi32, m32);
    }
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
}

__aicore__ inline void EmitSparseGroups(LocalTensor<int16_t> ids, LocalTensor<int32_t> dst, uint32_t row)
{
    auto* input = reinterpret_cast<__ubuf__ uint16_t*>(ids.GetPhyAddr());
    auto* output = reinterpret_cast<__ubuf__ uint32_t*>(dst.GetPhyAddr()) + row * kVerifyStride;
    PipeBarrier<PIPE_V>();
    VF_CALL<IdxEmitSparseGroupsVF>(input, output);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
}
#endif

__aicore__ inline void SelectRowSparse(LocalTensor<int16_t> rowHi16L1, LocalTensor<int16_t>& hi16ChunkUb,
                                       LocalTensor<uint16_t>& histHiUb, LocalTensor<uint16_t>& histLoUb,
                                       LocalTensor<int16_t>& gtIdsUb, LocalTensor<int16_t>& eqIdsUb,
                                       LocalTensor<uint16_t>& eqFinalUb, LocalTensor<int32_t>& tokensUb,
#ifdef QWEN4_QSA_VERIFY_FUSED
                                       LocalTensor<int32_t>& outGm,
#else
                                       GlobalTensor<int32_t>& outGm,
#endif
                                       uint32_t row, uint32_t visible, uint32_t complete)
{
    if (complete <= GROUP_BUDGET) {
#ifdef QWEN4_QSA_VERIFY_FUSED
        DenseGroups(outGm, row, complete, visible);
#else
        FillDenseRowTokens(reinterpret_cast<__ubuf__ int32_t*>(tokensUb.GetPhyAddr()), complete, visible);
        DataCopy(outGm[static_cast<uint64_t>(row) * static_cast<uint64_t>(OUT_SLOTS)], tokensUb, OUT_SLOTS);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
#endif
        return;
    }

#ifndef QWEN4_QSA_VERIFY_FUSED
    FillNegOneI32(reinterpret_cast<__ubuf__ int32_t*>(tokensUb.GetPhyAddr()), OUT_SLOTS);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

#endif
    const uint32_t numChunks = (complete + CHUNK_G - 1U) / CHUNK_G;
    auto* hiPtr = reinterpret_cast<__ubuf__ int16_t*>(hi16ChunkUb.GetPhyAddr());
    auto* rawPtr = reinterpret_cast<__ubuf__ uint8_t*>(hi16ChunkUb.GetPhyAddr());
    auto* histHiPtr = reinterpret_cast<__ubuf__ uint16_t*>(histHiUb.GetPhyAddr());
    auto* histLoPtr = reinterpret_cast<__ubuf__ uint16_t*>(histLoUb.GetPhyAddr());
    auto* gtCh0Ptr = reinterpret_cast<__ubuf__ int16_t*>(gtIdsUb.GetPhyAddr());
    auto* gtCh1Ptr = gtCh0Ptr + GT_BUF_ELEMS;
    auto* eqStripPtr = reinterpret_cast<__ubuf__ int16_t*>(eqIdsUb.GetPhyAddr());

    uint32_t loadedChunk = 0xFFFFFFFFU;

    for (uint32_t ch = 0U; ch < numChunks; ++ch) {
        const uint32_t aligned256 = EnsureHi16Chunk(hi16ChunkUb, rowHi16L1, ch, complete, loadedChunk);
        VF_CALL<IdxHistHi8ChunkVF>(rawPtr, aligned256, histHiPtr + ch * 128U);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    // 64-bit zero-skipping descending scan over 128 uint16_t hi-byte bins (4x fewer UB loads!).
    uint32_t targetHi = 0U;
    uint32_t gtHigher = 0U;
    const auto* hi64_0 = reinterpret_cast<const __ubuf__ uint64_t*>(histHiPtr);
    const auto* hi64_1 = reinterpret_cast<const __ubuf__ uint64_t*>(histHiPtr + 128U);
    bool foundHi = false;
    for (int32_t w = 31; w >= 0 && !foundHi; --w) {
        const uint64_t a = hi64_0[w];
        const uint64_t c = (numChunks == 2U) ? hi64_1[w] : 0ULL;
        if ((a | c) == 0ULL) {
            continue;
        }
        for (int32_t k = 3; k >= 0; --k) {
            const uint32_t sh = static_cast<uint32_t>(k) * 16U;
            const uint32_t cnt = static_cast<uint32_t>((a >> sh) & 0xFFFFULL) +
                                 static_cast<uint32_t>((c >> sh) & 0xFFFFULL);
            if (gtHigher + cnt >= GROUP_BUDGET) {
                targetHi = static_cast<uint32_t>(w * 4 + k);
                foundHi = true;
                break;
            }
            gtHigher += cnt;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

    const uint32_t firstCh = (numChunks == 2U && loadedChunk == 1U) ? 1U : 0U;
    for (uint32_t k = 0U; k < numChunks; ++k) {
        const uint32_t ch = (numChunks == 2U) ? (firstCh ^ k) : k;
        const uint32_t aligned256 = EnsureHi16Chunk(hi16ChunkUb, rowHi16L1, ch, complete, loadedChunk);
        VF_CALL<IdxHistLo8ChunkVF>(rawPtr, aligned256, targetHi, histLoPtr + ch * 256U);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    // 64-bit zero-skipping descending scan over 256 uint16_t lo-byte bins.
    uint32_t targetLo = 0U;
    uint32_t gtTotalExact = gtHigher;
    const auto* lo64_0 = reinterpret_cast<const __ubuf__ uint64_t*>(histLoPtr);
    const auto* lo64_1 = reinterpret_cast<const __ubuf__ uint64_t*>(histLoPtr + 256U);
    bool foundLo = false;
    for (int32_t w = 63; w >= 0 && !foundLo; --w) {
        const uint64_t a = lo64_0[w];
        const uint64_t c = (numChunks == 2U) ? lo64_1[w] : 0ULL;
        if ((a | c) == 0ULL) {
            continue;
        }
        for (int32_t k = 3; k >= 0; --k) {
            const uint32_t sh = static_cast<uint32_t>(k) * 16U;
            const uint32_t cnt = static_cast<uint32_t>((a >> sh) & 0xFFFFULL) +
                                 static_cast<uint32_t>((c >> sh) & 0xFFFFULL);
            if (gtTotalExact + cnt >= GROUP_BUDGET) {
                targetLo = static_cast<uint32_t>(w * 4 + k);
                foundLo = true;
                break;
            }
            gtTotalExact += cnt;
        }
    }
    const int16_t cutoff = static_cast<int16_t>((targetHi << 8U) | targetLo);
    const uint32_t eqBudget = GROUP_BUDGET - gtTotalExact;
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);

#ifdef QWEN4_QSA_VERIFY_FUSED
    // Entire row (up to 32767 groups = 128K!) is resident in hi16ChunkUb after HistLo8Chunk.
    // Find the last tie allowed by the histogram threshold and squeeze in a single vector pass!
    if (complete <= 32767U) {
        uint32_t need = eqBudget;
        int16_t lastTie = -1;
        for (uint32_t off = 0U; off < complete && need > 0U; off += EQ_STRIP_G) {
            const uint32_t n = complete - off < EQ_STRIP_G ? complete - off : EQ_STRIP_G;
            const uint32_t width = (n + LANES16 - 1U) & ~(LANES16 - 1U);
            const uint32_t count = SqueezeEqStrip(hiPtr + off, width, static_cast<int16_t>(off), cutoff, eqStripPtr);
            if (count >= need) {
                lastTie = eqIdsUb.GetValue(need - 1U);
                need = 0U;
            } else {
                need -= count;
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }
        const uint32_t aligned = (complete + LANES16 - 1U) & ~(LANES16 - 1U);
        const uint32_t kept = SqueezeStable(hiPtr, aligned, cutoff, lastTie, gtCh0Ptr);
        EmitSparseGroups(gtIdsUb, outGm, row);
        FinishGroups(outGm, row, kept, complete, visible);
        return;
    }
#endif

    uint32_t gtCnt[2] = {0U, 0U};
    uint32_t gtTaken = 0U;
    uint32_t eqTaken = 0U;

    for (uint32_t ch = 0U; ch < numChunks; ++ch) {
        if (gtTaken >= gtTotalExact && eqTaken >= eqBudget) {
            break;
        }
        EnsureHi16Chunk(hi16ChunkUb, rowHi16L1, ch, complete, loadedChunk);
        const uint32_t cStart = ch * CHUNK_G;
        const uint32_t cLive = (complete - cStart < CHUNK_G) ? (complete - cStart) : CHUNK_G;
        const uint32_t aligned128 = (cLive + LANES16 - 1U) & ~(LANES16 - 1U);

        if (gtTaken < gtTotalExact) {
            auto* gtDst = (ch == 0U) ? gtCh0Ptr : gtCh1Ptr;
            uint32_t cnt = SqueezeGtChunk(hiPtr, aligned128, cutoff, gtDst);
            if (gtTaken + cnt > gtTotalExact) {
                cnt = gtTotalExact - gtTaken;
            }
            gtCnt[ch] = cnt;
            gtTaken += cnt;
        }

        for (uint32_t sOff = 0U; sOff < cLive && eqTaken < eqBudget; sOff += EQ_STRIP_G) {
            const uint32_t sLive = (cLive - sOff < EQ_STRIP_G) ? (cLive - sOff) : EQ_STRIP_G;
            const uint32_t sAligned128 = (sLive + LANES16 - 1U) & ~(LANES16 - 1U);
            const uint32_t cnt = SqueezeEqStrip(hiPtr + sOff, sAligned128, static_cast<int16_t>(sOff), cutoff,
                                                eqStripPtr);
            for (uint32_t i = 0U; i < cnt && eqTaken < eqBudget; ++i) {
                eqFinalUb.SetValue(eqTaken++,
                                   static_cast<uint16_t>(cStart + static_cast<uint32_t>(eqIdsUb.GetValue(i))));
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        }
    }
    set_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);

#ifndef QWEN4_QSA_VERIFY_FUSED
    auto tokens64 = tokensUb.ReinterpretCast<uint64_t>();
#endif
    uint32_t gi0 = 0U, gi1 = 0U, ei = 0U, slot = 0U;
    while (slot < GROUP_BUDGET) {
        const bool hasGt = (gi0 < gtCnt[0]) || (gi1 < gtCnt[1]);
        const uint32_t gtVal = (gi0 < gtCnt[0]) ?
                                   static_cast<uint32_t>(gtIdsUb.GetValue(gi0)) :
                                   ((gi1 < gtCnt[1]) ?
                                        (CHUNK_G + static_cast<uint32_t>(gtIdsUb.GetValue(GT_BUF_ELEMS + gi1))) :
                                        0xFFFFFFFFU);
        const uint32_t eqVal = (ei < eqTaken) ? static_cast<uint32_t>(eqFinalUb.GetValue(ei)) : 0xFFFFFFFFU;
        uint32_t grp = 0U;
        if (hasGt && gtVal < eqVal) {
            grp = gtVal;
            if (gi0 < gtCnt[0]) {
                ++gi0;
            } else {
                ++gi1;
            }
        } else if (ei < eqTaken) {
            grp = eqVal;
            ++ei;
        } else {
            break;
        }
#ifdef QWEN4_QSA_VERIFY_FUSED
        outGm.SetValue(row * kVerifyStride + slot++, static_cast<int32_t>(grp * GROUP_TOKENS));
#else
        WriteGroupTokens64(tokens64, slot++, grp);
#endif
    }

#ifdef QWEN4_QSA_VERIFY_FUSED
    FinishGroups(outGm, row, slot, complete, visible);
#else
    const uint32_t tail = visible - complete * GROUP_TOKENS;
    for (uint32_t i = 0U; i < tail; ++i) {
        tokensUb.SetValue(TOKEN_BUDGET + i, static_cast<int32_t>(complete * GROUP_TOKENS + i));
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    DataCopy(outGm[static_cast<uint64_t>(row) * static_cast<uint64_t>(OUT_SLOTS)], tokensUb, OUT_SLOTS);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
#endif
}

__aicore__ inline void DrainTileScore(uint32_t pIdx, uint32_t rows, uint32_t qRows, LocalTensor<half>& cL0,
                                      LocalTensor<half>& scoresUb, LocalTensor<int16_t>& hi16SlabSlot)
{
    const uint32_t pSlot = pIdx & 1U;
    WaitFlag2<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(pSlot);
    WaitFlag2<PIPE_V, PIPE_FIX, EVENT_ID0, EVENT_ID1>(pSlot);
    IdxDirectCcToUb(scoresUb[pSlot * CL1_ELEMS], cL0[pSlot * IDX_FRAC * TILE_G], static_cast<uint16_t>(IDX_FRAC),
                    static_cast<uint16_t>(TILE_G), static_cast<uint16_t>(IDX_FRAC), TILE_G);
    static_cast<void>(qRows);
    SetFlag2<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(pSlot);
    SetFlag2<PIPE_FIX, PIPE_V, EVENT_ID0, EVENT_ID1>(pSlot);
    WaitFlag2<PIPE_FIX, PIPE_V, EVENT_ID0, EVENT_ID1>(pSlot);
    VF_CALL<IdxSumHeads128ToHi16VF>(reinterpret_cast<__ubuf__ half*>(scoresUb[pSlot * CL1_ELEMS].GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ int16_t*>(hi16SlabSlot.GetPhyAddr()) + pIdx * TILE_G,
                                    rows);
    SetFlag2<PIPE_V, PIPE_FIX, EVENT_ID0, EVENT_ID1>(pSlot);
}

__aicore__ inline void RunTopKSparse(
#ifdef QWEN4_QSA_VERIFY_FUSED
    decode_kv::Append& append,
#endif
    GM_ADDR indexQueryAddr, GM_ADDR histAddr, GM_ADDR indicesAddr, uint32_t rows, uint32_t numGroups,
    const uint32_t (&visible)[MAX_ROWS], const uint32_t (&complete)[MAX_ROWS], uint32_t maxComplete)
{
    const uint32_t qRows = rows * INDEX_HEADS;
    GlobalTensor<half> qGm, groupsGm;
#ifdef QWEN4_QSA_VERIFY_FUSED
    auto outGm = VerifyIndices();
#else
    GlobalTensor<int32_t> outGm;
#endif
    qGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(indexQueryAddr),
                        static_cast<uint64_t>(qRows) * static_cast<uint64_t>(K_DIM));
    groupsGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(histAddr),
                             static_cast<uint64_t>(numGroups) * static_cast<uint64_t>(K_DIM));
#ifndef QWEN4_QSA_VERIFY_FUSED
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indicesAddr),
                          static_cast<uint64_t>(rows) * static_cast<uint64_t>(OUT_SLOTS));

#endif
    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    // L1: 4 + 256 + 512 = 772 KiB <= 1024 KiB (cL1 eliminated by Direct L0C->UB Fixpipe!)
    auto aL1 = l1.Alloc<TPosition::A1, half, IDX_FRAC * K_DIM>();
    auto bL1 = l1.Alloc<TPosition::B1, half, RING_SLOTS * RING_ELEMS>();
    auto hi16L1 = l1.Alloc<TPosition::C1, int16_t, MAX_ROWS * MAX_GROUPS>();

    auto aL0 = l0a.Alloc<TPosition::A2, half, IDX_FRAC * K_DIM>();
    auto bL0 = l0b.Alloc<TPosition::B2, half, 2U * TILE_ELEMS>();
    auto cL0 = l0c.Alloc<TPosition::CO1, half, 2U * IDX_FRAC * TILE_G>();

    // UB: ~99.6 KiB <= 104 KiB (< 120 KiB VerifyIndices!). Pass 1 live UB = 20 KiB < 32 KiB (Append aliases [32..47K)).
    static_assert((Q_ROWS_MAX * K_DIM + 2U * CL1_ELEMS + 2U * MAX_ROWS * SLAB_G) * sizeof(half) <= 32U * 1024U,
                  "Pass 1 live UB collides with Append [32,47) KiB");
    auto qUb = ub.Alloc<half>(Q_ROWS_MAX * K_DIM);
    auto scoresUb = ub.Alloc<half>(2U * CL1_ELEMS);
    auto hi16SlabUb = ub.Alloc<int16_t>(2U * MAX_ROWS * SLAB_G);
    auto hi16ChunkUb = ub.Alloc<int16_t>(CHUNK_G);
    auto histHiUb = ub.Alloc<uint16_t>(2U * 128U);
    auto histLoUb = ub.Alloc<uint16_t>(2U * 256U);
    auto gtIdsUb = ub.Alloc<int16_t>(2U * GT_BUF_ELEMS);
    auto eqIdsUb = ub.Alloc<int16_t>(EQ_BUF_ELEMS);
    auto eqFinalUb = ub.Alloc<uint16_t>(GROUP_BUDGET);
    auto tokensUb = ub.Alloc<int32_t>(OUT_SLOTS + 64U);

    // Configure LOOP3_PARA once for Direct L0C->UB Fixpipe (ndNum = 1).
    set_loop3_para(1ULL);

    DataCopy(qUb[0], qGm[0], qRows * K_DIM);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    const DataCopyParams qToA1{static_cast<uint16_t>(K_DIM / IDX_FRAC), 1U, 0U, static_cast<uint16_t>(IDX_FRAC - 1U)};
    for (uint32_t r = 0U; r < qRows; ++r) {
        DataCopy(aL1[r * IDX_FRAC], qUb[r * K_DIM], qToA1);
    }
    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);

    const uint32_t totalTiles = (maxComplete + TILE_G - 1U) / TILE_G;
    const uint32_t totalSlabs = (totalTiles + RING_TILES - 1U) / RING_TILES;
    QueueGroupSlab(bL1, groupsGm, 0U, totalTiles);

    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
    LoadData2DParams loadQ{};
    loadQ.repeatTimes = K_DIM / IDX_FRAC;
    loadQ.srcStride = 1U;
    LoadData(aL0[0], aL1[0], loadQ);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    LoadData2DParams loadK{};
    loadK.repeatTimes = TILE_ELEMS / (IDX_FRAC * IDX_FRAC);
    loadK.srcStride = 1U;

    MmadParams mul{};
    mul.m = IDX_FRAC;
    mul.n = TILE_G;
    mul.k = K_DIM;
    mul.cmatrixInitVal = true;

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);

    for (uint32_t slab = 0U; slab < totalSlabs; ++slab) {
        const uint32_t ring = slab & 1U;
        const uint32_t ringBase = ring * RING_ELEMS;
        const uint32_t tStart = slab * RING_TILES;
        const uint32_t nTiles = (tStart + RING_TILES <= totalTiles) ? RING_TILES : (totalTiles - tStart);

        if (slab + 1U < totalSlabs) {
            const uint32_t nextRing = ring ^ 1U;
            if (slab >= 1U) {
                WaitFlag2<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(nextRing);
            }
            QueueGroupSlab(bL1, groupsGm, slab + 1U, totalTiles);
        }

        WaitFlag2<PIPE_MTE2, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(ring);
        WaitFlag2<PIPE_MTE3, PIPE_V, EVENT_ID2, EVENT_ID3>(ring);
        auto hi16SlabSlot = hi16SlabUb[ring * MAX_ROWS * SLAB_G];

        for (uint32_t i = 0U; i < nTiles; ++i) {
            const uint32_t slot = i & 1U;
            WaitFlag2<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(slot);
            LoadData(bL0[slot * TILE_ELEMS], bL1[ringBase + i * TILE_ELEMS], loadK);
            SetFlag2<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(slot);

            WaitFlag2<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(slot);
            WaitFlag2<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(slot);
            Mmad(cL0[slot * IDX_FRAC * TILE_G], aL0[0], bL0[slot * TILE_ELEMS], mul);
            SetFlag2<PIPE_M, PIPE_MTE1, EVENT_ID2, EVENT_ID3>(slot);
            SetFlag2<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(slot);

#ifdef QWEN4_QSA_VERIFY_FUSED
            // Only 257+ complete groups enter this path: the first slab has
            // three or four tiles. Plane 3 joins tile 2 for a three-tile slab.
            if (slab == 0U) {
                append.Issue(i);
                if (nTiles == 3U && i == 2U) {
                    append.Issue(3U);
                }
            }
#endif
            if (i >= 1U) {
                DrainTileScore(i - 1U, rows, qRows, cL0, scoresUb, hi16SlabSlot);
            }
        }
        if (slab + 2U < totalSlabs) {
            SetFlag2<PIPE_MTE1, PIPE_MTE2, EVENT_ID4, EVENT_ID5>(ring);
        }
        DrainTileScore(nTiles - 1U, rows, qRows, cL0, scoresUb, hi16SlabSlot);

        const uint32_t curGroups = nTiles * TILE_G;
        SetFlag2<PIPE_V, PIPE_MTE3, EVENT_ID2, EVENT_ID3>(ring);
        WaitFlag2<PIPE_V, PIPE_MTE3, EVENT_ID2, EVENT_ID3>(ring);
        for (uint32_t r = 0U; r < rows; ++r) {
            DataCopy(hi16L1[r * MAX_GROUPS + slab * SLAB_G], hi16SlabSlot[r * SLAB_G], curGroups);
        }
        SetFlag2<PIPE_MTE3, PIPE_V, EVENT_ID2, EVENT_ID3>(ring);
    }

    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID2);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);

    for (uint32_t r = 0U; r < rows; ++r) {
        SelectRowSparse(hi16L1[r * MAX_GROUPS], hi16ChunkUb, histHiUb, histLoUb, gtIdsUb, eqIdsUb, eqFinalUb, tokensUb,
                        outGm, r, visible[r], complete[r]);
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
} // namespace

#ifdef QWEN4_QSA_VERIFY_FUSED
__aicore__ inline void RunIndex(GM_ADDR indexQueryAddr, GM_ADDR rawAddr, GM_ADDR tailAddr, GM_ADDR grotAddr,
                                GM_ADDR gainAddr, GM_ADDR histAddr, GM_ADDR extAddr, GM_ADDR ckptAddr,
                                const QsaIndexTopkDecodeFusedTiling& plan, uint32_t& begin, uint32_t& live,
                                decode_kv::Append& append)
{
    GM_ADDR indicesAddr = nullptr;
    GM_ADDR kvRangeAddr = nullptr;
#else
extern "C" __global__ __aicore__ void qsa_index_topk_decode_fused_local_lm(
    GM_ADDR indexQueryAddr, GM_ADDR rawAddr, GM_ADDR tailAddr, GM_ADDR grotAddr, GM_ADDR gainAddr, GM_ADDR histAddr,
    GM_ADDR extAddr, GM_ADDR indicesAddr, GM_ADDR ckptAddr, GM_ADDR kvRangeAddr, GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(QsaIndexTopkDecodeFusedTiling);
    GET_TILING_DATA(plan, tiling);
    (void)workspace;

    if (indexQueryAddr == nullptr || rawAddr == nullptr || tailAddr == nullptr || grotAddr == nullptr ||
        gainAddr == nullptr || histAddr == nullptr || extAddr == nullptr || indicesAddr == nullptr ||
        ckptAddr == nullptr || kvRangeAddr == nullptr || plan.rows == 0U || plan.rows > MAX_ROWS ||
        plan.groups < GROUP_BUDGET || plan.groups > MAX_GROUPS) {
        return;
    }

    uint32_t begin = 0U;
    uint32_t live = 0U;
#endif
    Phase0CompressAndAppend(rawAddr, tailAddr, grotAddr, gainAddr, histAddr, extAddr, ckptAddr, kvRangeAddr, plan,
                            begin, live);
#ifdef QWEN4_QSA_VERIFY_FUSED
    append.Prefetch(begin, live);
#endif

    const uint32_t rows = plan.rows;
    const uint32_t capacity = plan.groups * GROUP_TOKENS;
    uint32_t visible[MAX_ROWS] = {0U, 0U, 0U, 0U};
    uint32_t complete[MAX_ROWS] = {0U, 0U, 0U, 0U};
    uint32_t maxComplete = 0U;
    for (uint32_t r = 0U; r < rows; ++r) {
        const uint32_t vis = (r < live) ? (begin + 1U + r) : 0U;
        const uint32_t clamped = (vis <= capacity) ? vis : capacity;
        visible[r] = clamped;
        complete[r] = clamped / GROUP_TOKENS;
        if (complete[r] > maxComplete) {
            maxComplete = complete[r];
        }
    }

    // Dense short-circuit: zero Cube, zero index history GM reads!
    if (maxComplete <= GROUP_BUDGET) {
#ifdef QWEN4_QSA_VERIFY_FUSED
        auto outGm = VerifyIndices();
        for (uint32_t r = 0U; r < rows; ++r) {
            append.Issue(r);
            DenseGroups(outGm, r, complete[r], visible[r]);
        }
#else
        GlobalTensor<int32_t> outGm;
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indicesAddr),
                              static_cast<uint64_t>(rows) * static_cast<uint64_t>(OUT_SLOTS));
        LocalMemAllocator<Hardware::UB> ubDense;
        auto tokensUb = ubDense.Alloc<int32_t>(OUT_SLOTS + 64U);
        auto* tokPtr = reinterpret_cast<__ubuf__ int32_t*>(tokensUb.GetPhyAddr());
        for (uint32_t r = 0U; r < rows; ++r) {
            FillDenseRowTokens(tokPtr, complete[r], visible[r]);
            DataCopy(outGm[static_cast<uint64_t>(r) * static_cast<uint64_t>(OUT_SLOTS)], tokensUb, OUT_SLOTS);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        }
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
#endif
        return;
    }

    RunTopKSparse(
#ifdef QWEN4_QSA_VERIFY_FUSED
        append,
#endif
        indexQueryAddr, histAddr, indicesAddr, rows, plan.groups, visible, complete, maxComplete);
}
