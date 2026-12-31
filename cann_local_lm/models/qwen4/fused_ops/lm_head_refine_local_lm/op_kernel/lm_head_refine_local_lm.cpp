// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "qwen4_lm_head_refine_contract.h"

namespace {
using namespace AscendC;
using namespace qwen4_lm_head_refine;
namespace V = MicroAPI;
using Scores = V::RegTensor<float>;
using Ids = V::RegTensor<int32_t>;

constexpr uint32_t kLanes = 64;
constexpr uint32_t kCandidates = 2 * kLanes;
constexpr uint32_t kChunk = 16384;
constexpr uint32_t kTile = 16;
constexpr uint32_t kPanel = 128;
constexpr uint32_t kTileK = 128;
constexpr uint32_t kPanelTiles = kPanel / kTile;
constexpr uint32_t kStride = kTile * kTileK;
constexpr uint32_t kPanelElems = kPanel * kHidden;
constexpr uint32_t kSourceN = 512;
static_assert(kVocab % kCandidates == 0U && kChunk % kCandidates == 0U);
static_assert(kCandidates % kPanelTiles == 0U && kPanelElems * 2U <= 524288U);
static_assert(kDraftVocab == 49664U && kDraftVocab % kCandidates == 0U);
static_assert(kPrefixEnd % kSourceN == 0U && kMiddleStart % kSourceN == 0U && kMiddleEnd % kSourceN == 0U &&
              kTailStart % kSourceN == 0U);
constexpr V::CastTrait kWiden{V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

template <pipe_t From, pipe_t To>
__aicore__ inline void Fence()
{
    set_flag(From, To, EVENT_ID0);
    wait_flag(From, To, EVENT_ID0);
}

__simd_callee__ inline void LoadScore(Scores& dst, __ubuf__ half* ptr, V::MaskReg mask)
{
    V::RegTensor<half> words;
    V::LoadAlign<half, V::LoadDist::DIST_UNPACK_B16>(words, ptr);
    V::Cast<float, half, kWiden>(dst, words, mask);
}

// Keep the two highest scores per residue modulo 64 in each row. A tie
// keeps the earlier token. Verify rows share the nominated NZ16 tiles.
__simd_vf__ inline void Screen(__ubuf__ half* input, __ubuf__ float* best, __ubuf__ int32_t* ids, uint32_t offset,
                               uint32_t count)
{
    auto all = V::CreateMask<float>();
    Scores first, second;
    Ids winner, runner, index, alignment;
    V::LoadAlign(first, best);
    V::LoadAlign(second, best + kLanes);
    V::LoadAlign(winner, ids);
    V::LoadAlign(runner, ids + kLanes);
    V::Arange(index, int32_t{0});
    V::Adds(index, index, static_cast<int32_t>(offset), all);
    V::Duplicate(alignment, int32_t{-16}, all);
    for (uint16_t step = 0; step < count; step += kLanes) {
        Scores value;
        V::MaskReg lead, place;
        LoadScore(value, input + step, all);
        V::Compare<float, CMPMODE::GT>(lead, value, first, all);
        V::Compare<float, CMPMODE::GT>(place, value, second, all);
        V::Select(second, value, second, place);
        V::Select(runner, index, runner, place);
        V::Select(second, first, second, lead);
        V::Select(runner, winner, runner, lead);
        V::Select(first, value, first, lead);
        V::Select(winner, index, winner, lead);
        V::Adds(index, index, static_cast<int32_t>(kLanes), all);
    }
    V::And(winner, winner, alignment, all);
    V::And(runner, runner, alignment, all);
    V::StoreAlign(best, first, all);
    V::StoreAlign(best + kLanes, second, all);
    V::StoreAlign(ids, winner, all);
    V::StoreAlign(ids + kLanes, runner, all);
}

// Combine the exact FP16 scores across all selected panels, preserving the lowest ID on ties.
template <uint32_t Rows>
__simd_vf__ inline void Update(__ubuf__ half* logits, __ubuf__ int32_t* bases, __ubuf__ float* best,
                               __ubuf__ int32_t* ids)
{
    auto live = V::CreateMask<float, V::MaskPattern::VL16>();
    Ids lanes;
    V::Arange(lanes, int32_t{0});
    for (uint16_t row = 0; row < Rows; ++row) {
        Scores top;
        Ids winner;
        V::LoadAlign(top, best + row * kLanes);
        V::LoadAlign(winner, ids + row * kLanes);
        for (uint16_t i = 0; i < kPanelTiles; ++i) {
            Scores value;
            Ids token;
            V::MaskReg improve, tie, earlier;
            LoadScore(value, logits + row * kPanel + i * kTile, live);
            V::LoadAlign<int32_t, V::LoadDist::DIST_BRC_B32>(token, bases + i);
            V::Add(token, token, lanes, live);
            V::Compare<float, CMPMODE::GT>(improve, value, top, live);
            V::Compare<float, CMPMODE::EQ>(tie, value, top, live);
            V::Compare<int32_t, CMPMODE::LT>(earlier, token, winner, live);
            V::And(tie, tie, earlier, live);
            V::Or(improve, improve, tie, live);
            V::Select(top, value, top, improve);
            V::Select(winner, token, winner, improve);
        }
        V::StoreAlign(best + row * kLanes, top, live);
        V::StoreAlign(ids + row * kLanes, winner, live);
    }
}

template <uint32_t Rows>
__simd_vf__ inline void Finish(__ubuf__ float* best, __ubuf__ int32_t* ids, __ubuf__ int32_t* out)
{
    auto live = V::CreateMask<float, V::MaskPattern::VL16>();
    for (uint16_t row = 0; row < Rows; ++row) {
        Scores values, peak;
        Ids tokens, sentinel, result;
        V::MaskReg equal;
        V::LoadAlign(values, best + row * kLanes);
        V::LoadAlign(tokens, ids + row * kLanes);
        V::ReduceMax(peak, values, live);
        V::Duplicate(peak, peak, live);
        V::Compare<float, CMPMODE::EQ>(equal, values, peak, live);
        V::Duplicate(sentinel, static_cast<int32_t>(kVocab), live);
        V::Select(tokens, tokens, sentinel, equal);
        V::ReduceMin(result, tokens, live);
        V::DataCopy<int32_t, V::StoreDist::DIST_FIRST_ELEMENT_B32>(out + row * kLanes, result, live);
    }
}

template <uint32_t Rows>
struct Head {
    static constexpr uint32_t kGroups = Rows * kCandidates;
    static constexpr uint32_t kColumns = Rows == kDraftRows ? kDraftVocab : kVocab;
    GlobalTensor<half> x;
    GlobalTensor<half> weight;
    GlobalTensor<half> coarse;
    GlobalTensor<int32_t> output;
    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;
    LocalTensor<half> a1, b1, a2, b2, acc, stage, data;
    LocalTensor<int32_t> bases, ids, result;
    LocalTensor<float> best;

    __aicore__ inline void Init()
    {
        a1 = l1.Alloc<TPosition::A1, half, kTile * kHidden>();
        b1 = l1.Alloc<TPosition::B1, half, kPanelElems>();
        stage = l1.Alloc<TPosition::A1, half, Rows * kPanel>();
        a2 = l0a.Alloc<TPosition::A2, half, kTile * kTileK>();
        b2 = l0b.Alloc<TPosition::B2, half, kTileK * kPanel>();
        acc = l0c.Alloc<TPosition::CO1, half, 2U * kTile * kPanel>();
        data = ub.Alloc<half>(kChunk);
        bases = ub.Alloc<int32_t>(kGroups);
        ids = ub.Alloc<int32_t>(Rows * kLanes);
        result = ub.Alloc<int32_t>(Rows * kLanes);
        best = ub.Alloc<float>(kGroups);
    }

    __aicore__ inline void Nominate()
    {
        Duplicate(best, -__builtin_inff(), kGroups);
        Duplicate(bases, int32_t{0}, kGroups);
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0; row < Rows; ++row) {
            for (uint32_t off = 0; off < kColumns; off += kChunk) {
                const uint32_t count = kColumns - off < kChunk ? kColumns - off : kChunk;
                DataCopy(data, coarse[row * kColumns + off], count);
                Fence<PIPE_MTE2, PIPE_V>();
                VF_CALL<Screen>(reinterpret_cast<__ubuf__ half*>(data.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ float*>(best.GetPhyAddr()) + row * kCandidates,
                                reinterpret_cast<__ubuf__ int32_t*>(bases.GetPhyAddr()) + row * kCandidates, off,
                                count);
                Fence<PIPE_V, PIPE_MTE2>();
            }
        }
        Fence<PIPE_V, PIPE_S>();
    }

    __aicore__ inline void GatherPanel(uint32_t start)
    {
        // FP16 NZ: [485, 16, 32, 128, 16]. Gather K stripes directly into B1.
        const DataCopyParams copy{16, 128, 3968, 896};
        for (uint32_t i = 0; i < kPanelTiles; ++i) {
            // Keep nominations and tie-breaking in compact order. Only the DMA address uses a global ID.
            uint32_t base = static_cast<uint32_t>(bases.GetValue(start + i));
            if constexpr (Rows == kDraftRows) {
                if (base >= kCompactTail) {
                    base += kTailStart - kCompactTail;
                } else if (base >= kPrefixEnd) {
                    base += kMiddleStart - kPrefixEnd;
                }
            }
            const uint32_t offset = (base / kSourceN) * kSourceN * kHidden + (base % kSourceN) * kTileK;
            DataCopy(b1[i * kStride], weight[offset], copy);
        }
        Fence<PIPE_MTE2, PIPE_MTE1>();
    }

    __aicore__ inline void Multiply()
    {
        LoadData2DParams loadA{};
        loadA.repeatTimes = kTileK / kTile;
        loadA.srcStride = 1U;
        LoadData2dTransposeParams loadB{};
        loadB.repeatTimes = kPanelTiles;
        loadB.srcStride = kTileK / kTile;
        MmadParams mul{};
        mul.m = kTile;
        mul.n = kPanel;
        mul.k = kTileK;
        for (uint32_t k = 0; k < kHidden; k += kTileK) {
            LoadData(a2, a1[k * kTile], loadA);
            for (uint32_t inner = 0; inner < kTileK; inner += kTile) {
                LoadDataWithTranspose(b2[inner * kPanel], b1[k * kPanel + inner * kTile], loadB);
            }
            Fence<PIPE_MTE1, PIPE_M>();
            mul.cmatrixInitVal = (k == 0);
            Mmad(acc, a2, b2, mul);
            Fence<PIPE_M, PIPE_MTE1>();
        }
        Fence<PIPE_M, PIPE_FIX>();
        FixpipeParamsV220 fix{};
        fix.mSize = Rows;
        fix.nSize = kPanel;
        fix.srcStride = kTile;
        fix.dstStride = kPanel;
        fix.ndNum = 1;
        Fixpipe<half, half, CFG_ROW_MAJOR>(stage, acc, fix);
        Fence<PIPE_FIX, PIPE_MTE1>();
        DataCopy(data, stage, Rows * kPanel);
        Fence<PIPE_MTE1, PIPE_V>();
    }

    __aicore__ inline void Run()
    {
        Init();
        Nominate();
        Nd2NzParams pack{};
        pack.ndNum = 1;
        pack.nValue = Rows;
        pack.dValue = kHidden;
        pack.srcDValue = kHidden;
        pack.dstNzC0Stride = kTile;
        pack.dstNzNStride = 1;
        DataCopy(a1, x, pack);
        Duplicate(best, -__builtin_inff(), Rows * kLanes);
        Duplicate(ids, static_cast<int32_t>(kVocab), Rows * kLanes);
        PipeBarrier<PIPE_V>();
        auto* scores = reinterpret_cast<__ubuf__ float*>(best.GetPhyAddr());
        auto* tokens = reinterpret_cast<__ubuf__ int32_t*>(ids.GetPhyAddr());
        for (uint32_t start = 0; start < kGroups; start += kPanelTiles) {
            GatherPanel(start);
            Multiply();
            VF_CALL<Update<Rows>>(reinterpret_cast<__ubuf__ half*>(data.GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ int32_t*>(bases.GetPhyAddr()) + start, scores, tokens);
            Fence<PIPE_V, PIPE_MTE1>();
            Fence<PIPE_MTE1, PIPE_MTE2>();
        }
        VF_CALL<Finish<Rows>>(scores, tokens, reinterpret_cast<__ubuf__ int32_t*>(result.GetPhyAddr()));
        Fence<PIPE_V, PIPE_MTE3>();
        for (uint32_t row = 0; row < Rows; ++row) {
            DataCopyPad(output[row], result[row * kLanes], DataCopyExtParams{1U, 4U, 0U, 0U, 0U});
        }
        Fence<PIPE_MTE3, PIPE_S>();
    }
};
template <uint32_t Rows>
__aicore__ inline void Refine(GM_ADDR x, GM_ADDR weight, GM_ADDR coarse, GM_ADDR y)
{
    Head<Rows> head;
    head.x.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x), Rows * kHidden);
    head.weight.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(weight), kHidden * kVocab);
    head.coarse.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(coarse), Rows * Head<Rows>::kColumns);
    head.output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(y), Rows);
    head.Run();
}
} // namespace

extern "C" __global__ __aicore__ void lm_head_refine_local_lm(GM_ADDR x, GM_ADDR weight, GM_ADDR coarse, GM_ADDR y,
                                                              GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace qwen4_lm_head_refine;
    InitSocState();
    REGISTER_TILING_DEFAULT(TilingData);
    GET_TILING_DATA(plan, tiling);
    (void)workspace;
    if (x == nullptr || weight == nullptr || coarse == nullptr || y == nullptr || plan.hidden != kHidden ||
        GetBlockIdx() != 0) {
        return;
    }
    if (plan.rows == kRows && plan.vocab == kVocab) {
        Refine<kRows>(x, weight, coarse, y);
    } else if (plan.rows == kDraftRows && plan.vocab == kDraftVocab) {
        Refine<kDraftRows>(x, weight, coarse, y);
    }
}
