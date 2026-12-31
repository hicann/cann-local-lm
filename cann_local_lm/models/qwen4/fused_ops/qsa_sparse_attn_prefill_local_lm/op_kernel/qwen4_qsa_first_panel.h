// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * FirstPanel (prefix == 0) — Ported from Champion v5 `v5-c8` (Qwen4QsaP8192FlashSparseV9):
 *   1. 1-Shot Fixpipe<half, half, CFG_NZ>(64x256) with double-buffered 32 KiB sL0C0/1 & sC1_0/1,
 *      eliminating 4x strided 64x64 Fixpipe calls and barriers.
 *   2. NZ-Native OnlineSoftmaxTile256V15NzVF using 1-cycle dav-l300 ReduceMaxWithDataBlock /
 *      ReduceSumWithDataBlock, 4-step Interleave 2-token broadcast, 2x-interleaved Pass 1,
 *      per-tile MaskMode=0 fast path, and 1-shot linear 32 KiB DataCopy(pL1, workUb)
 *      (eliminating slow UB->L1 Nd2Nz!).
 *   3. True MTE1 || Cube L0A/L0B double-buffering + 3-bank L1 KV prefetch + bounded FP16
 *      skip-scale (kRescaleThres = 0.5f, kMaxPendingL = 384.0f, kMaxPendingTiles = 8U) +
 *      inter-group g=0->g=1 pre-priming + cross-Q-tile outGm MTE3 || next-Q-tile union overlap.
 *   4. Native 128-lane FP16 ScaleQHalfVF + Hoisted 1-vector Div FinalizeOutputFusedVF +
 *      density-gated exact BG=2 gap-bridging (100% lossless zero-weight on bridged pools).
 *   5. Supports ALL bucket sizes (16..8192), partial live < rows, BOTH compact DT_UINT16 [cap, 512]
 *      and legacy DT_INT32 [cap, maskWords] masks, BOTH 3D token-major and 4D head-major layouts.
 *   6. Kirin X90 (dav-l300) redlines: 960 KiB L1 <= 1 MiB, 124 KiB UB <= 128 KiB, 48 KiB L0A,
 *      64 KiB L0B, 96 KiB L0C <= 128 KiB, M_MTE1 uses EVENT_ID3..5 ONLY, raw immediate
 *      wait_flag(PIPE_*, PIPE_S, EVENT_IDk), 0 B GM workspace.
 */
#pragma once

#include <cce_aicore_intrinsics.h>
#include "kernel_operator.h"
#include "qwen4_fold_k8_half_context128_k_tiling.h"

namespace FirstPanel {

template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1>
__aicore__ inline void SetFlagRange2(uint32_t ev)
{
    if (ev == static_cast<uint32_t>(E0)) {
        set_flag(Src, Dst, E0);
    } else {
        set_flag(Src, Dst, E1);
    }
}
template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1>
__aicore__ inline void WaitFlagRange2(uint32_t ev)
{
    if (ev == static_cast<uint32_t>(E0)) {
        wait_flag(Src, Dst, E0);
    } else {
        wait_flag(Src, Dst, E1);
    }
}
template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1, event_t E2>
__aicore__ inline void SetFlagRange3(uint32_t ev)
{
    if (ev == static_cast<uint32_t>(E0)) {
        set_flag(Src, Dst, E0);
    } else if (ev == static_cast<uint32_t>(E1)) {
        set_flag(Src, Dst, E1);
    } else {
        set_flag(Src, Dst, E2);
    }
}
template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1, event_t E2>
__aicore__ inline void WaitFlagRange3(uint32_t ev)
{
    if (ev == static_cast<uint32_t>(E0)) {
        wait_flag(Src, Dst, E0);
    } else if (ev == static_cast<uint32_t>(E1)) {
        wait_flag(Src, Dst, E1);
    } else {
        wait_flag(Src, Dst, E2);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetFlagImmPipe(uint32_t ev)
{
    switch (ev) {
        case 0U:
            set_flag(Src, Dst, EVENT_ID0);
            break;
        case 1U:
            set_flag(Src, Dst, EVENT_ID1);
            break;
        case 2U:
            set_flag(Src, Dst, EVENT_ID2);
            break;
        case 3U:
            set_flag(Src, Dst, EVENT_ID3);
            break;
        case 4U:
            set_flag(Src, Dst, EVENT_ID4);
            break;
        case 5U:
            set_flag(Src, Dst, EVENT_ID5);
            break;
        case 6U:
            set_flag(Src, Dst, EVENT_ID6);
            break;
        default:
            set_flag(Src, Dst, EVENT_ID7);
            break;
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitFlagImmPipe(uint32_t ev)
{
    switch (ev) {
        case 0U:
            wait_flag(Src, Dst, EVENT_ID0);
            break;
        case 1U:
            wait_flag(Src, Dst, EVENT_ID1);
            break;
        case 2U:
            wait_flag(Src, Dst, EVENT_ID2);
            break;
        case 3U:
            wait_flag(Src, Dst, EVENT_ID3);
            break;
        case 4U:
            wait_flag(Src, Dst, EVENT_ID4);
            break;
        case 5U:
            wait_flag(Src, Dst, EVENT_ID5);
            break;
        case 6U:
            wait_flag(Src, Dst, EVENT_ID6);
            break;
        default:
            wait_flag(Src, Dst, EVENT_ID7);
            break;
    }
}

template <AscendC::HardEvent Ev>
__aicore__ inline void SetFlagImm(uint32_t ev)
{
    using AscendC::HardEvent;
    if constexpr (Ev == HardEvent::MTE2_V) {
        SetFlagImmPipe<PIPE_MTE2, PIPE_V>(ev);
    } else if constexpr (Ev == HardEvent::V_MTE2) {
        SetFlagImmPipe<PIPE_V, PIPE_MTE2>(ev);
    } else if constexpr (Ev == HardEvent::MTE2_MTE1) {
        SetFlagImmPipe<PIPE_MTE2, PIPE_MTE1>(ev);
    } else if constexpr (Ev == HardEvent::MTE1_MTE2) {
        SetFlagImmPipe<PIPE_MTE1, PIPE_MTE2>(ev);
    } else if constexpr (Ev == HardEvent::MTE1_V) {
        SetFlagImmPipe<PIPE_MTE1, PIPE_V>(ev);
    } else if constexpr (Ev == HardEvent::V_MTE1) {
        SetFlagImmPipe<PIPE_V, PIPE_MTE1>(ev);
    } else if constexpr (Ev == HardEvent::V_MTE3) {
        SetFlagImmPipe<PIPE_V, PIPE_MTE3>(ev);
    } else if constexpr (Ev == HardEvent::MTE3_V) {
        SetFlagImmPipe<PIPE_MTE3, PIPE_V>(ev);
    } else if constexpr (Ev == HardEvent::MTE1_MTE3) {
        SetFlagRange2<PIPE_MTE1, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(ev);
    } else if constexpr (Ev == HardEvent::MTE3_MTE1) {
        SetFlagImmPipe<PIPE_MTE3, PIPE_MTE1>(ev);
    } else if constexpr (Ev == HardEvent::MTE3_MTE2) {
        SetFlagImmPipe<PIPE_MTE3, PIPE_MTE2>(ev);
    } else if constexpr (Ev == HardEvent::MTE2_MTE3) {
        SetFlagImmPipe<PIPE_MTE2, PIPE_MTE3>(ev);
    } else if constexpr (Ev == HardEvent::MTE1_M) {
        SetFlagImmPipe<PIPE_MTE1, PIPE_M>(ev);
    } else if constexpr (Ev == HardEvent::M_MTE1) {
        SetFlagRange3<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4, EVENT_ID5>(ev);
    } else if constexpr (Ev == HardEvent::M_FIX) {
        SetFlagRange3<PIPE_M, PIPE_FIX, EVENT_ID0, EVENT_ID1, EVENT_ID2>(ev);
    } else if constexpr (Ev == HardEvent::FIX_M) {
        SetFlagRange3<PIPE_FIX, PIPE_M, EVENT_ID0, EVENT_ID1, EVENT_ID2>(ev);
    } else if constexpr (Ev == HardEvent::FIX_MTE1) {
        SetFlagRange3<PIPE_FIX, PIPE_MTE1, EVENT_ID0, EVENT_ID1, EVENT_ID2>(ev);
    } else if constexpr (Ev == HardEvent::MTE1_FIX) {
        SetFlagRange3<PIPE_MTE1, PIPE_FIX, EVENT_ID0, EVENT_ID1, EVENT_ID2>(ev);
    } else if constexpr (Ev == HardEvent::S_V) {
        SetFlagImmPipe<PIPE_S, PIPE_V>(ev);
    } else if constexpr (Ev == HardEvent::V_S) {
        SetFlagImmPipe<PIPE_V, PIPE_S>(ev);
    }
}

template <AscendC::HardEvent Ev>
__aicore__ inline void WaitFlagImm(uint32_t ev)
{
    using AscendC::HardEvent;
    if constexpr (Ev == HardEvent::MTE2_V) {
        WaitFlagImmPipe<PIPE_MTE2, PIPE_V>(ev);
    } else if constexpr (Ev == HardEvent::V_MTE2) {
        WaitFlagImmPipe<PIPE_V, PIPE_MTE2>(ev);
    } else if constexpr (Ev == HardEvent::MTE2_MTE1) {
        WaitFlagImmPipe<PIPE_MTE2, PIPE_MTE1>(ev);
    } else if constexpr (Ev == HardEvent::MTE1_MTE2) {
        WaitFlagImmPipe<PIPE_MTE1, PIPE_MTE2>(ev);
    } else if constexpr (Ev == HardEvent::MTE1_V) {
        WaitFlagImmPipe<PIPE_MTE1, PIPE_V>(ev);
    } else if constexpr (Ev == HardEvent::V_MTE1) {
        WaitFlagImmPipe<PIPE_V, PIPE_MTE1>(ev);
    } else if constexpr (Ev == HardEvent::V_MTE3) {
        WaitFlagImmPipe<PIPE_V, PIPE_MTE3>(ev);
    } else if constexpr (Ev == HardEvent::MTE3_V) {
        WaitFlagImmPipe<PIPE_MTE3, PIPE_V>(ev);
    } else if constexpr (Ev == HardEvent::MTE1_MTE3) {
        WaitFlagRange2<PIPE_MTE1, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(ev);
    } else if constexpr (Ev == HardEvent::MTE3_MTE1) {
        WaitFlagImmPipe<PIPE_MTE3, PIPE_MTE1>(ev);
    } else if constexpr (Ev == HardEvent::MTE3_MTE2) {
        WaitFlagImmPipe<PIPE_MTE3, PIPE_MTE2>(ev);
    } else if constexpr (Ev == HardEvent::MTE2_MTE3) {
        WaitFlagImmPipe<PIPE_MTE2, PIPE_MTE3>(ev);
    } else if constexpr (Ev == HardEvent::MTE1_M) {
        WaitFlagImmPipe<PIPE_MTE1, PIPE_M>(ev);
    } else if constexpr (Ev == HardEvent::M_MTE1) {
        WaitFlagRange3<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4, EVENT_ID5>(ev);
    } else if constexpr (Ev == HardEvent::M_FIX) {
        WaitFlagRange3<PIPE_M, PIPE_FIX, EVENT_ID0, EVENT_ID1, EVENT_ID2>(ev);
    } else if constexpr (Ev == HardEvent::FIX_M) {
        WaitFlagRange3<PIPE_FIX, PIPE_M, EVENT_ID0, EVENT_ID1, EVENT_ID2>(ev);
    } else if constexpr (Ev == HardEvent::FIX_MTE1) {
        WaitFlagRange3<PIPE_FIX, PIPE_MTE1, EVENT_ID0, EVENT_ID1, EVENT_ID2>(ev);
    } else if constexpr (Ev == HardEvent::MTE1_FIX) {
        WaitFlagRange3<PIPE_MTE1, PIPE_FIX, EVENT_ID0, EVENT_ID1, EVENT_ID2>(ev);
    } else if constexpr (Ev == HardEvent::S_V) {
        WaitFlagImmPipe<PIPE_S, PIPE_V>(ev);
    } else if constexpr (Ev == HardEvent::V_S) {
        WaitFlagImmPipe<PIPE_V, PIPE_S>(ev);
    }
}

using AscendC::CFG_NZ;
using AscendC::CMPMODE;
using AscendC::CO2Layout;
using AscendC::DataCopyParams;
using AscendC::FixpipeConfig;
using AscendC::FixpipeParamsV220;
using AscendC::GlobalTensor;
using AscendC::HardEvent;
using AscendC::Hardware;
using AscendC::LoadData2DParams;
using AscendC::LoadData2dTransposeParams;
using AscendC::LocalMemAllocator;
using AscendC::LocalTensor;
using AscendC::Nd2NzParams;
using AscendC::RoundMode;
using AscendC::SpecialPurposeReg;
using AscendC::TPosition;
namespace Reg = AscendC::Reg;

constexpr uint32_t kQTileToks = 8U;
constexpr uint32_t kHeadsPerGroup = 8U;
constexpr uint32_t kHeadDim = 256U;
constexpr uint32_t kBM = kQTileToks * kHeadsPerGroup; // 64 Q rows per UB/Cube pass
constexpr uint32_t kSubK = 64U;                       // 64 keys per Cube subtile
constexpr uint32_t kSubTiles = 4U;                    // 4 subtiles per outer FA2 tile
constexpr uint32_t kBK = kSubTiles * kSubK;           // 256 keys per outer FA2 tile
constexpr uint32_t kPoolSize = 4U;
constexpr uint32_t kTopKPools = 512U;
constexpr uint32_t kMaxPools = 2048U;               // 8192 / 4
constexpr uint32_t kMaxPoolsAligned = 2112U;        // 33 * 64 (64-lane vector aligned)
constexpr uint32_t kPoolsPerTile = kBK / kPoolSize; // 64 pools per outer tile
constexpr uint32_t kMaxTiles = 33U;                 // ceil(2048 / 64) + 1
constexpr uint32_t kSubElems = kSubK * kHeadDim;    // 16,384 halfs = 32 KiB
constexpr uint32_t kBankElems = kBK * kHeadDim;     // 65,536 halfs = 128 KiB
constexpr uint32_t kKvBanks = 3U;                   // 3 K + 3 V banks = 768 KiB L1

constexpr float kScaleVal = 0.0625f; // 1 / sqrt(256) = 2^-4 (exact in FP16)
constexpr float kNegInf = -1.0e30f;
constexpr float kValidMaxThreshold = -0.5e30f;
constexpr float kRescaleThres = 0.5f;
constexpr float kMaxPendingL = 384.0f;
constexpr uint32_t kMaxPendingTiles = 8U;
constexpr FixpipeConfig kRowMajor(CO2Layout::ROW_MAJOR);

constexpr Reg::CastTrait kH2F = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::UNKNOWN};
constexpr Reg::CastTrait kF2H = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::CAST_RINT};

template <typename T>
__aicore__ inline GlobalTensor<T> MakeGlobal(GM_ADDR addr, uint64_t count)
{
    GlobalTensor<T> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(addr), count);
    return t;
}

struct KvRun {
    uint16_t basePool;    // First GM pool ID in run
    uint8_t localPoolOff; // Pool offset within 64-pool tile (0..63)
    uint8_t runPools;     // Number of contiguous pools (1..64 -> nValue = runPools * 4)
};

// 128-lane uint16_t compact pool-ID union + 1-pass unpack to poolMask32 + hardware vsqz compaction!
// Leaves SPR_AR == numInterior * 4 (when minComplete > 0).
__simd_vf__ inline void BuildP8UnionCompact16VF(__ubuf__ uint16_t* poolIds16, __ubuf__ uint16_t* planesBase16,
                                                __ubuf__ uint16_t* poolMask16, __ubuf__ uint32_t* poolMask32,
                                                __ubuf__ uint32_t* activePacked, uint32_t qBasePos, uint32_t tileToks,
                                                uint32_t minComplete, uint32_t scanPools128)
{
    auto all16 = Reg::CreateMask<uint16_t>();
    auto allU = Reg::CreateMask<uint32_t>();
    auto allI = Reg::CreateMask<int32_t>();
    Reg::RegTensor<uint16_t> zero16;
    Reg::Duplicate(zero16, uint16_t(0U), all16);

    for (uint32_t b0 = 0U; b0 < tileToks; b0 += 4U) {
        const uint32_t batchCnt = (tileToks - b0 < 4U) ? (tileToks - b0) : 4U;
        for (uint32_t k = 0U; k < batchCnt; ++k) {
            __ubuf__ uint16_t* plane = planesBase16 + k * kMaxPoolsAligned;
            for (uint32_t p = 0U; p < scanPools128; p += 128U) {
                Reg::StoreAlign(plane + p, zero16, all16);
            }
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

        for (uint32_t k = 0U; k < batchCnt; ++k) {
            const uint32_t lt = b0 + k;
            const uint32_t complete = (qBasePos + lt + 1U) >> 2U;
            if (complete == 0U) {
                continue;
            }
            __ubuf__ uint16_t* plane = planesBase16 + k * kMaxPoolsAligned;
            Reg::RegTensor<uint32_t> compV32, bitV32;
            const uint32_t comp16u = complete & 0xFFFFU;
            const uint32_t bit16u = (1U << lt) & 0xFFFFU;
            Reg::Duplicate(compV32, comp16u | (comp16u << 16U), allU);
            Reg::Duplicate(bitV32, bit16u | (bit16u << 16U), allU);
            auto& compV = reinterpret_cast<Reg::RegTensor<uint16_t>&>(compV32);
            auto& bitV = reinterpret_cast<Reg::RegTensor<uint16_t>&>(bitV32);

            __ubuf__ uint16_t* tokIds = poolIds16 + lt * kTopKPools;
            for (uint32_t j = 0U; j < kTopKPools; j += 128U) {
                Reg::RegTensor<uint16_t> pid, safeIdx;
                Reg::MaskReg valid;
                Reg::LoadAlign(pid, tokIds + j);
                // complete <= 2048 < 0xFFFF: pid < complete filters 0xFFFF sentinels and enforces causality!
                Reg::Compare<uint16_t, CMPMODE::LT>(valid, pid, compV, all16);
                Reg::Select(safeIdx, pid, zero16, valid);
                Reg::Scatter(plane, bitV, safeIdx, valid);
            }
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

        __ubuf__ uint16_t* pl0 = planesBase16 + 0U * kMaxPoolsAligned;
        __ubuf__ uint16_t* pl1 = planesBase16 + 1U * kMaxPoolsAligned;
        __ubuf__ uint16_t* pl2 = planesBase16 + 2U * kMaxPoolsAligned;
        __ubuf__ uint16_t* pl3 = planesBase16 + 3U * kMaxPoolsAligned;
        if (batchCnt == 4U) {
            if (b0 == 0U) {
                for (uint32_t p = 0U; p < scanPools128; p += 128U) {
                    Reg::RegTensor<uint16_t> v0, v1, v2, v3, u01, u23, uAll;
                    Reg::LoadAlign(v0, pl0 + p);
                    Reg::LoadAlign(v1, pl1 + p);
                    Reg::LoadAlign(v2, pl2 + p);
                    Reg::LoadAlign(v3, pl3 + p);
                    Reg::Or(u01, v0, v1, all16);
                    Reg::Or(u23, v2, v3, all16);
                    Reg::Or(uAll, u01, u23, all16);
                    Reg::StoreAlign(poolMask16 + p, uAll, all16);
                }
            } else {
                for (uint32_t p = 0U; p < scanPools128; p += 128U) {
                    Reg::RegTensor<uint16_t> acc, v0, v1, v2, v3, u01, u23, uAll;
                    Reg::LoadAlign(acc, poolMask16 + p);
                    Reg::LoadAlign(v0, pl0 + p);
                    Reg::LoadAlign(v1, pl1 + p);
                    Reg::LoadAlign(v2, pl2 + p);
                    Reg::LoadAlign(v3, pl3 + p);
                    Reg::Or(u01, v0, v1, all16);
                    Reg::Or(u23, v2, v3, all16);
                    Reg::Or(uAll, u01, u23, all16);
                    Reg::Or(acc, acc, uAll, all16);
                    Reg::StoreAlign(poolMask16 + p, acc, all16);
                }
            }
        } else {
            for (uint32_t p = 0U; p < scanPools128; p += 128U) {
                Reg::RegTensor<uint16_t> acc, vk;
                if (b0 == 0U) {
                    acc = zero16;
                } else {
                    Reg::LoadAlign(acc, poolMask16 + p);
                }
                for (uint32_t k = 0U; k < batchCnt; ++k) {
                    Reg::LoadAlign(vk, planesBase16 + k * kMaxPoolsAligned + p);
                    Reg::Or(acc, acc, vk, all16);
                }
                Reg::StoreAlign(poolMask16 + p, acc, all16);
            }
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    // 1-pass unpack poolMask16 -> poolMask32 + hardware vsqz compaction of [0..minComplete) into activePacked!
    const uint32_t minCompCols = (minComplete + 63U) & ~63U;
    const int32_t minCompS = static_cast<int32_t>(minComplete);
    Reg::RegTensor<uint32_t> maskFFFF;
    Reg::RegTensor<int32_t> stepI, pIdx;
    Reg::Duplicate(maskFFFF, uint32_t(0xFFFFU), allU);
    Reg::Duplicate(stepI, int32_t(64), allI);
    Reg::Arange(pIdx, int32_t(0));

    Reg::UnalignRegForStore uregP;
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    for (uint32_t p = 0U; p < scanPools128; p += 64U) {
        Reg::RegTensor<uint16_t> pm16;
        Reg::RegTensor<uint32_t> pm32;
        Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_UNPACK_B16>(pm16, poolMask16 + p);
        Reg::And(pm32, reinterpret_cast<Reg::RegTensor<uint32_t>&>(pm16), maskFFFF, allU);
        Reg::StoreAlign(poolMask32 + p, pm32, allU);
        if (p < minCompCols) {
            Reg::RegTensor<uint32_t> pidHi, packed, sqzP;
            Reg::MaskReg mNz, mLt, mAct;
            Reg::Compares<uint32_t, CMPMODE::NE>(mNz, pm32, uint32_t(0U), allU);
            Reg::Compares<int32_t, CMPMODE::LT>(mLt, pIdx, minCompS, allI);
            Reg::And(mAct, mNz, mLt, allU);
            Reg::ShiftLefts(pidHi, reinterpret_cast<Reg::RegTensor<uint32_t>&>(pIdx), int16_t(16), allU);
            Reg::Or(packed, pidHi, pm32, allU);
            Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(sqzP, packed, mAct);
            Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(activePacked, sqzP, uregP);
        }
        Reg::Add(pIdx, pIdx, stepI, allI);
    }
    if (minComplete > 0U) {
        Reg::StoreUnAlignPost<uint32_t>(activePacked, uregP);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Legacy DT_INT32 bitmask [tileToks, 64] words -> poolMask32 + 1-pass hardware vsqz compaction into activePacked.
__simd_vf__ inline void BuildP8UnionBitmaskVF(__ubuf__ uint32_t* words, __ubuf__ uint32_t* poolMask32,
                                              __ubuf__ uint32_t* activePacked, uint32_t qBasePos, uint32_t tileToks,
                                              uint32_t minComplete, uint32_t scanPools64)
{
    auto allU = Reg::CreateMask<uint32_t>();
    auto allI = Reg::CreateMask<int32_t>();
    Reg::RegTensor<int32_t> lanes, stepI;
    Reg::Arange(lanes, int32_t(0));
    Reg::Duplicate(stepI, int32_t(64), allI);
    auto& index = reinterpret_cast<Reg::RegTensor<uint32_t>&>(lanes);
    Reg::RegTensor<uint32_t> low31, shifts, oneU, zeroU;
    Reg::Duplicate(low31, uint32_t(31U), allU);
    Reg::Duplicate(oneU, uint32_t(1U), allU);
    Reg::Duplicate(zeroU, uint32_t(0U), allU);
    Reg::And(shifts, index, low31, allU);

    const uint32_t minCompCols = (minComplete + 63U) & ~63U;
    const int32_t minCompS = static_cast<int32_t>(minComplete);

    Reg::UnalignRegForStore uregP;
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    for (uint32_t p = 0U; p < scanPools64; p += 64U) {
        Reg::RegTensor<uint32_t> offsets, acc;
        Reg::ShiftRights(offsets, index, int16_t(5), allU);
        acc = zeroU;
        for (uint32_t k = 0U; k < tileToks; ++k) {
            const uint32_t complete = (qBasePos + k + 1U) >> 2U;
            if (complete == 0U) {
                continue;
            }
            Reg::RegTensor<uint32_t> bits, bitV, merged;
            Reg::MaskReg sel, inComp;
            Reg::Gather<uint32_t, uint32_t, uint32_t>(bits, words + k * 64U, offsets, allU);
            Reg::ShiftRight(bits, bits, reinterpret_cast<Reg::RegTensor<int32_t>&>(shifts), allU);
            Reg::And(bits, bits, oneU, allU);
            Reg::Compares<uint32_t, CMPMODE::NE>(sel, bits, uint32_t(0U), allU);
            Reg::Compares<uint32_t, CMPMODE::LT>(inComp, index, complete, allU);
            Reg::And(sel, sel, inComp, allU);
            Reg::Duplicate(bitV, uint32_t(1U) << k, allU);
            Reg::Or(merged, acc, bitV, allU);
            Reg::Select(acc, merged, acc, sel);
        }
        Reg::StoreAlign(poolMask32 + p, acc, allU);
        if (p < minCompCols) {
            Reg::RegTensor<uint32_t> pidHi, packed, sqzP;
            Reg::MaskReg mNz, mLt, mAct;
            Reg::Compares<uint32_t, CMPMODE::NE>(mNz, acc, uint32_t(0U), allU);
            Reg::Compares<int32_t, CMPMODE::LT>(mLt, lanes, minCompS, allI);
            Reg::And(mAct, mNz, mLt, allU);
            Reg::ShiftLefts(pidHi, index, int16_t(16), allU);
            Reg::Or(packed, pidHi, acc, allU);
            Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(sqzP, packed, mAct);
            Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(activePacked, sqzP, uregP);
        }
        Reg::Add(lanes, lanes, stepI, allI);
    }
    if (minComplete > 0U) {
        Reg::StoreUnAlignPost<uint32_t>(activePacked, uregP);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Optional exact BG=2 gap-bridge re-compaction VF: ONLY invoked when scalar detects
// fragmented sparse union (rawActive * 10 < minComplete * 7 && minComplete > 640)!
// Zero approximation: bridged gap pools retain poolMask == 0 so softmax weight is strictly 0!
__simd_vf__ inline void BridgeGapAndRecompactVF(__ubuf__ uint32_t* poolMask, __ubuf__ uint32_t* activePacked,
                                                uint32_t minComplete, uint32_t bridgeGap)
{
    auto allU = Reg::CreateMask<uint32_t>();
    auto allI = Reg::CreateMask<int32_t>();
    Reg::RegTensor<uint32_t> zeroU;
    Reg::RegTensor<int32_t> stepI;
    Reg::Duplicate(zeroU, uint32_t(0U), allU);
    Reg::Duplicate(stepI, int32_t(64), allI);

    const uint32_t minCompCols = (minComplete + 63U) & ~63U;
    const int32_t minCompS = static_cast<int32_t>(minComplete);

    Reg::RegTensor<int16_t> idx16, tmp16, prevIdx16s, nextIdx16s;
    {
        auto all16s = Reg::CreateMask<int16_t>();
        Reg::Arange(idx16, int16_t(0));
        Reg::RegTensor<int16_t> c2s;
        Reg::Duplicate(c2s, int16_t(2), all16s);
        Reg::Sub(tmp16, idx16, c2s, all16s);
        Reg::MaskReg mEdge;
        Reg::Compares<int16_t, CMPMODE::LT>(mEdge, idx16, int16_t(2), all16s);
        Reg::Select(prevIdx16s, idx16, tmp16, mEdge);

        Reg::Add(tmp16, idx16, c2s, all16s);
        Reg::Compares<int16_t, CMPMODE::GE>(mEdge, idx16, int16_t(126), all16s);
        Reg::Select(nextIdx16s, idx16, tmp16, mEdge);
    }
    auto& prevIdx16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(prevIdx16s);
    auto& nextIdx16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(nextIdx16s);

    Reg::UnalignRegForStore uregP;
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    Reg::RegTensor<int32_t> pIdx;
    Reg::Arange(pIdx, int32_t(0));
    for (uint32_t p = 0U; p < minCompCols; p += 64U) {
        Reg::RegTensor<uint32_t> pm, pmClean, prevPm, nextPm, pidHi, packed, sqzP;
        Reg::MaskReg mLt, mNz, mPrev, mNext, mBr, mKeep;
        Reg::LoadAlign(pm, poolMask + p);
        Reg::Compares<int32_t, CMPMODE::LT>(mLt, pIdx, minCompS, allI);
        Reg::Select(pmClean, pm, zeroU, mLt);
        Reg::Compares<uint32_t, CMPMODE::NE>(mNz, pmClean, uint32_t(0U), allU);

        Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(prevPm),
                                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(pmClean), prevIdx16);
        Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(nextPm),
                                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(pmClean), nextIdx16);
        Reg::Compares<uint32_t, CMPMODE::NE>(mPrev, prevPm, uint32_t(0U), allU);
        Reg::Compares<uint32_t, CMPMODE::NE>(mNext, nextPm, uint32_t(0U), allU);
        Reg::And(mBr, mPrev, mNext, allU);

        if (bridgeGap >= 2U) {
            Reg::RegTensor<uint32_t> prev2Pm, next2Pm;
            Reg::MaskReg mPrev2, mNext2, mBrA, mBrB;
            Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(prev2Pm),
                                            reinterpret_cast<Reg::RegTensor<uint16_t>&>(prevPm), prevIdx16);
            Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(next2Pm),
                                            reinterpret_cast<Reg::RegTensor<uint16_t>&>(nextPm), nextIdx16);
            Reg::Compares<uint32_t, CMPMODE::NE>(mPrev2, prev2Pm, uint32_t(0U), allU);
            Reg::Compares<uint32_t, CMPMODE::NE>(mNext2, next2Pm, uint32_t(0U), allU);
            Reg::And(mBrA, mPrev, mNext2, allU);
            Reg::And(mBrB, mPrev2, mNext, allU);
            Reg::Or(mBr, mBr, mBrA, allU);
            Reg::Or(mBr, mBr, mBrB, allU);
        }

        Reg::Or(mKeep, mNz, mBr, allU);
        Reg::And(mKeep, mKeep, mLt, allU);
        Reg::ShiftLefts(pidHi, reinterpret_cast<Reg::RegTensor<uint32_t>&>(pIdx), int16_t(16), allU);
        Reg::Or(packed, pidHi, pmClean, allU);
        Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(sqzP, packed, mKeep);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(activePacked, sqzP, uregP);
        Reg::Add(pIdx, pIdx, stepI, allI);
    }
    Reg::StoreUnAlignPost<uint32_t>(activePacked, uregP);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void PackMasksAndSqueezeRunsVF(__ubuf__ uint32_t* activePacked, __ubuf__ uint16_t* tilePoolMask16,
                                                  __ubuf__ uint32_t* runWordsOut, uint32_t numInterior,
                                                  uint32_t numActivePools, uint32_t paddedPools)
{
    auto allI = Reg::CreateMask<int32_t>();
    auto allU = Reg::CreateMask<uint32_t>();

    Reg::RegTensor<int16_t> idx16, idxSub16, prevIdx16s;
    {
        auto all16s = Reg::CreateMask<int16_t>();
        Reg::Arange(idx16, int16_t(0));
        Reg::RegTensor<int16_t> c2s;
        Reg::Duplicate(c2s, int16_t(2), all16s);
        Reg::Sub(idxSub16, idx16, c2s, all16s);
        Reg::MaskReg mLt2;
        Reg::Compares<int16_t, CMPMODE::LT>(mLt2, idx16, int16_t(2), all16s);
        Reg::Select(prevIdx16s, idx16, idxSub16, mLt2);
    }
    auto& prevIdx16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(prevIdx16s);

    Reg::RegTensor<int32_t> lanes, c1, stepI, curIdx;
    Reg::RegTensor<uint32_t> zeroU, mask16U, laneShift16, tileWord, tileStep;
    Reg::Arange(lanes, int32_t(0));
    Reg::Arange(curIdx, int32_t(0));
    Reg::Duplicate(c1, int32_t(1), allI);
    Reg::Duplicate(stepI, int32_t(64), allI);
    Reg::Duplicate(zeroU, uint32_t(0U), allU);
    Reg::Duplicate(mask16U, uint32_t(0xFFFFU), allU);
    Reg::Duplicate(tileWord, uint32_t(0U), allU);
    Reg::Duplicate(tileStep, uint32_t(1U << 22U), allU);
    Reg::ShiftLefts(laneShift16, reinterpret_cast<Reg::RegTensor<uint32_t>&>(lanes), int16_t(16), allU);

    Reg::MaskReg mLane0;
    Reg::Compares<int32_t, CMPMODE::EQ>(mLane0, lanes, int32_t(0), allI);

    const int32_t numIntS = static_cast<int32_t>(numInterior);
    const int32_t numActS = static_cast<int32_t>(numActivePools);

    Reg::UnalignRegForStore uregR;
    Reg::ClearSpr<SpecialPurposeReg::AR>();

    for (uint32_t c = 0U; c < paddedPools; c += 64U) {
        Reg::RegTensor<uint32_t> packed, pidU, msk32, mskValid, word0, word1, sqzR;
        Reg::RegTensor<int32_t> prevPid, prevPlus1;
        Reg::MaskReg mInt, mValid, mBreak, mStart;

        Reg::LoadAlign(packed, activePacked + c);
        Reg::ShiftRights(pidU, packed, int16_t(16), allU);
        Reg::And(msk32, packed, mask16U, allU);
        auto& pid32 = reinterpret_cast<Reg::RegTensor<int32_t>&>(pidU);

        Reg::Compares<int32_t, CMPMODE::LT>(mInt, curIdx, numIntS, allI);
        Reg::Select(mskValid, msk32, zeroU, mInt);
        Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_PACK_B32>(
            tilePoolMask16 + c, reinterpret_cast<Reg::RegTensor<uint16_t>&>(mskValid), allU);

        Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(prevPid),
                                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(pid32), prevIdx16);
        Reg::Add(prevPlus1, prevPid, c1, allI);
        Reg::Compare<int32_t, CMPMODE::NE>(mBreak, pid32, prevPlus1, allI);
        Reg::Or(mStart, mBreak, mLane0, allU);
        Reg::Compares<int32_t, CMPMODE::LT>(mValid, curIdx, numActS, allI);
        Reg::And(mStart, mStart, mValid, allU);

        Reg::Or(word0, pidU, laneShift16, allU);
        Reg::Or(word1, word0, tileWord, allU);
        Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(sqzR, word1, mStart);
        Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(runWordsOut, sqzR, uregR);

        Reg::Add(curIdx, curIdx, stepI, allI);
        Reg::Add(tileWord, tileWord, tileStep, allU);
    }
    Reg::StoreUnAlignPost<uint32_t>(runWordsOut, uregR);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Native 128-lane FP16 pre-scale Q_tile[64, 256] by 0.0625f (exact 2^-4) and zero tail rows.
__simd_vf__ inline void ScaleQHalfVF(__ubuf__ half* qBuf, uint32_t validRows, float scaleVal)
{
    auto allH = Reg::CreateMask<half>();
    const half scaleH = static_cast<half>(scaleVal);
    const uint32_t validElems = validRows * kHeadDim;
    const uint32_t totalElems = kBM * kHeadDim;
    for (uint32_t i = 0U; i < validElems; i += 256U) {
        Reg::RegTensor<half> h0, h1, o0, o1;
        Reg::LoadAlign(h0, qBuf + i);
        Reg::LoadAlign(h1, qBuf + i + 128U);
        Reg::Muls(o0, h0, scaleH, allH);
        Reg::Muls(o1, h1, scaleH, allH);
        Reg::StoreAlign(qBuf + i, o0, allH);
        Reg::StoreAlign(qBuf + i + 128U, o1, allH);
    }
    if (validElems < totalElems) {
        Reg::RegTensor<half> zH;
        Reg::Duplicate(zH, static_cast<half>(0.0f), allH);
        for (uint32_t i = validElems; i < totalElems; i += 128U) {
            Reg::StoreAlign(qBuf + i, zH, allH);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Ultra-fast 3-vector-store online softmax metadata init (skips dead 64 KiB oAccUb zero!).
__simd_vf__ inline void InitOnlineMetaVF(__ubuf__ float* mScale, __ubuf__ float* lAcc, __ubuf__ float* lPend)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> negInf, zeroVec;
    Reg::Duplicate(negInf, kNegInf, all);
    Reg::Duplicate(zeroVec, 0.0f, all);
    Reg::StoreAlign(mScale, negInf, all);
    Reg::StoreAlign(lAcc, zeroVec, all);
    Reg::StoreAlign(lPend, zeroVec, all);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Champion v5 V15 Hardware BlockReduce + 4-Step Interleave Broadcast NZ-Native Online Softmax:
// - Operates in-place on [16, 64, 16] NZ from Fixpipe<CFG_NZ> -> 1-shot linear 32 KiB DataCopy to L1!
// - MaskMode == 0: zero-mask dense tile fast path
// - MaskMode == 1: per-pool 64-pool mask (2 tiles packed in 128 u16, selected by sl)
// - MaskMode == 2: per-key 256-key mask (tail / partial tile)
template <uint32_t MaskMode>
__simd_vf__ inline void OnlineSoftmaxTile256V15NzVF(__ubuf__ half* sHalf, __ubuf__ uint16_t* maskPtr,
                                                    __ubuf__ float* metaBase, uint32_t sl, uint32_t isFirst)
{
    auto all = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    auto all16 = Reg::CreateMask<uint16_t>();
    auto vl8 = Reg::CreateMask<float, Reg::MaskPattern::VL8>();

    __ubuf__ float* mScale = metaBase;
    __ubuf__ float* lAcc = metaBase + kBM;
    __ubuf__ float* lPend = metaBase + 2U * kBM;
    __ubuf__ float* alphaOut = metaBase + ((sl == 0U) ? 3U : 4U) * kBM;
    __ubuf__ float* mNewTmpF = metaBase + 5U * kBM;
    __ubuf__ float* tileSumTmp = metaBase + 6U * kBM;
    __ubuf__ half* sub64H = reinterpret_cast<__ubuf__ half*>(metaBase + 7U * kBM);
    __ubuf__ float* doRescaleOut = metaBase + 512U + sl * 8U;

    Reg::RegTensor<half> negInfH, zeroH;
    Reg::Duplicate(negInfH, static_cast<half>(-32768.0f), allH);
    Reg::Duplicate(zeroH, static_cast<half>(0.0f), allH);

    // 1. Pass 1: cb=0..15 outer, lt=0..7 inner -> ONLY 16 mask Gathers total (0 for MaskMode==0!)
    {
        Reg::RegTensor<half> mx0 = negInfH, mx1 = negInfH, mx2 = negInfH, mx3 = negInfH;
        Reg::RegTensor<half> mx4 = negInfH, mx5 = negInfH, mx6 = negInfH, mx7 = negInfH;
        Reg::RegTensor<uint16_t> km0, km1, kMod16, oneMask16;
        if constexpr (MaskMode != 0U) {
            if constexpr (MaskMode == 1U) {
                Reg::RegTensor<uint16_t> m128, a0, a1;
                Reg::LoadAlign(m128, maskPtr);
                Reg::Interleave<uint16_t>(a0, a1, m128, m128);
                if (sl == 0U) {
                    Reg::Interleave<uint16_t>(km0, km1, a0, a0);
                } else {
                    Reg::Interleave<uint16_t>(km0, km1, a1, a1);
                }
            } else {
                Reg::LoadAlign(km0, maskPtr + 0U);
                Reg::LoadAlign(km1, maskPtr + 128U);
            }
            Reg::RegTensor<int16_t> idxTmp;
            Reg::RegTensor<uint16_t> mask15;
            Reg::Arange(idxTmp, int16_t(0));
            Reg::Duplicate(mask15, uint16_t(15U), all16);
            Reg::And(kMod16, reinterpret_cast<Reg::RegTensor<uint16_t>&>(idxTmp), mask15, all16);
            Reg::Duplicate(oneMask16, uint16_t(1U), all16);
        }

        for (uint32_t cb = 0U; cb < 16U; ++cb) {
            __ubuf__ half* cbBase = sHalf + cb * 1024U;
            Reg::RegTensor<uint16_t> kM;
            if constexpr (MaskMode != 0U) {
                Reg::RegTensor<uint16_t> kIdx;
                Reg::Adds(kIdx, kMod16, static_cast<uint16_t>((cb & 7U) * 16U), all16);
                Reg::Gather<uint16_t, uint16_t>(kM, (cb < 8U) ? km0 : km1, kIdx);
            }
#define QSA_FP_V15_PAIR(LT0, MX0, LT1, MX1)                                        \
    do {                                                                           \
        Reg::RegTensor<half> x0_, x1_;                                             \
        Reg::LoadAlign(x0_, cbBase + (LT0) * 128U);                                \
        Reg::LoadAlign(x1_, cbBase + (LT1) * 128U);                                \
        if constexpr (MaskMode != 0U) {                                            \
            Reg::RegTensor<uint16_t> kA0_, kA1_;                                   \
            Reg::MaskReg vM0_, vM1_;                                               \
            Reg::And(kA0_, kM, oneMask16, all16);                                  \
            Reg::ShiftRights(kM, kM, int16_t(1), all16);                           \
            Reg::And(kA1_, kM, oneMask16, all16);                                  \
            if constexpr ((LT1) < 7U) {                                            \
                Reg::ShiftRights(kM, kM, int16_t(1), all16);                       \
            }                                                                      \
            Reg::Compares<uint16_t, CMPMODE::NE>(vM0_, kA0_, uint16_t(0U), all16); \
            Reg::Compares<uint16_t, CMPMODE::NE>(vM1_, kA1_, uint16_t(0U), all16); \
            Reg::Select<half>(x0_, x0_, negInfH, vM0_);                            \
            Reg::Select<half>(x1_, x1_, negInfH, vM1_);                            \
            Reg::StoreAlign(cbBase + (LT0) * 128U, x0_, allH);                     \
            Reg::StoreAlign(cbBase + (LT1) * 128U, x1_, allH);                     \
        }                                                                          \
        Reg::Max(MX0, MX0, x0_, allH);                                             \
        Reg::Max(MX1, MX1, x1_, allH);                                             \
    } while (0)
            QSA_FP_V15_PAIR(0U, mx0, 1U, mx1);
            QSA_FP_V15_PAIR(2U, mx2, 3U, mx3);
            QSA_FP_V15_PAIR(4U, mx4, 5U, mx5);
            QSA_FP_V15_PAIR(6U, mx6, 7U, mx7);
#undef QSA_FP_V15_PAIR
        }

#define QSA_FP_V15_BREDMAX(LT, MXACC)                    \
    do {                                                 \
        Reg::RegTensor<half> m8_, u0_, u1_;              \
        Reg::RegTensor<float> f8_;                       \
        Reg::ReduceMaxWithDataBlock(m8_, MXACC, allH);   \
        Reg::Interleave<half>(u0_, u1_, m8_, m8_);       \
        Reg::Cast<float, half, kH2F>(f8_, u0_, vl8);     \
        Reg::StoreAlign(mNewTmpF + (LT) * 8U, f8_, vl8); \
    } while (0)
        QSA_FP_V15_BREDMAX(0U, mx0);
        QSA_FP_V15_BREDMAX(1U, mx1);
        QSA_FP_V15_BREDMAX(2U, mx2);
        QSA_FP_V15_BREDMAX(3U, mx3);
        QSA_FP_V15_BREDMAX(4U, mx4);
        QSA_FP_V15_BREDMAX(5U, mx5);
        QSA_FP_V15_BREDMAX(6U, mx6);
        QSA_FP_V15_BREDMAX(7U, mx7);
#undef QSA_FP_V15_BREDMAX
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // 2. Compute FP32 vMNew + FP16 sub64H for ALL 64 heads in ONE 64-lane vector pass!
    Reg::RegTensor<float> negInf, zeroVec, oneVec;
    Reg::Duplicate(negInf, kNegInf, all);
    Reg::Duplicate(zeroVec, 0.0f, all);
    Reg::Duplicate(oneVec, 1.0f, all);

    Reg::RegTensor<float> vMNew, vMOld;
    {
        Reg::RegTensor<float> vTMax, vLPend, vPlus, vThr, vCand, vSubF, vMinF;
        Reg::RegTensor<half> hSub;
        Reg::MaskReg ex, mStillEmpty;
        Reg::Duplicate(vMinF, -32768.0f, all);
        Reg::LoadAlign(vTMax, mNewTmpF);
        Reg::LoadAlign(vMOld, mScale);
        if (isFirst == 0U) {
            Reg::MaskReg mHadPrev, mLPendOk, mCanSkip;
            Reg::LoadAlign(vLPend, lPend);
            Reg::Compares<float, CMPMODE::GT>(mHadPrev, vMOld, kValidMaxThreshold, all);
            Reg::Compares<float, CMPMODE::LE>(mLPendOk, vLPend, kMaxPendingL, all);
            Reg::And(mCanSkip, mHadPrev, mLPendOk, all);
            Reg::Adds(vPlus, vMOld, kRescaleThres, all);
            Reg::Select<float>(vThr, vPlus, vMinF, mCanSkip);
        } else {
            vThr = vMinF;
        }
        Reg::Max(vCand, vMOld, vTMax, all);
        Reg::Compare<float, CMPMODE::GT>(ex, vTMax, vThr, all);
        Reg::Select<float>(vMNew, vCand, vMOld, ex);
        Reg::Compares<float, CMPMODE::LE>(mStillEmpty, vMNew, -32000.0f, all);
        Reg::Select<float>(vMNew, negInf, vMNew, mStillEmpty);
        Reg::Maxs(vSubF, vMNew, -1000.0f, all);
        Reg::Cast<half, float, kF2H>(hSub, vSubF, all);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(sub64H, hSub, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // 3. Pass 2: 2-token 4-step Interleave broadcast + 2x-unrolled Sub->Exp->Store->Add + BlockReduceSum
    for (uint32_t ltPair = 0U; ltPair < kQTileToks; ltPair += 2U) {
        Reg::RegTensor<half> s16, a0, a1, b0, b1, c0, c1, subH0, subH1;
        Reg::LoadAlign(s16, sub64H + ltPair * 8U);
        Reg::Interleave<half>(a0, a1, s16, s16);
        Reg::Interleave<half>(b0, b1, a0, a0);
        Reg::Interleave<half>(c0, c1, b0, b0);
        Reg::Interleave<half>(subH0, subH1, c0, c0);

        {
            __ubuf__ half* tokBase = sHalf + ltPair * 128U;
            Reg::RegTensor<half> sum0 = zeroH, sum1 = zeroH;
            for (uint32_t cb = 0U; cb < 16U; cb += 2U) {
                Reg::RegTensor<half> x0, x1, d0, d1, e0, e1;
                Reg::LoadAlign(x0, tokBase + cb * 1024U);
                Reg::LoadAlign(x1, tokBase + (cb + 1U) * 1024U);
                Reg::Sub(d0, x0, subH0, allH);
                Reg::Sub(d1, x1, subH0, allH);
                Reg::Exp(e0, d0, allH);
                Reg::Exp(e1, d1, allH);
                Reg::StoreAlign(tokBase + cb * 1024U, e0, allH);
                Reg::StoreAlign(tokBase + (cb + 1U) * 1024U, e1, allH);
                Reg::Add(sum0, sum0, e0, allH);
                Reg::Add(sum1, sum1, e1, allH);
            }
            Reg::Add(sum0, sum0, sum1, allH);
            Reg::RegTensor<half> s8, u0, u1;
            Reg::RegTensor<float> f8;
            Reg::ReduceSumWithDataBlock(s8, sum0, allH);
            Reg::Interleave<half>(u0, u1, s8, s8);
            Reg::Cast<float, half, kH2F>(f8, u0, vl8);
            Reg::StoreAlign(tileSumTmp + ltPair * 8U, f8, vl8);
        }
        {
            __ubuf__ half* tokBase = sHalf + (ltPair + 1U) * 128U;
            Reg::RegTensor<half> sum0 = zeroH, sum1 = zeroH;
            for (uint32_t cb = 0U; cb < 16U; cb += 2U) {
                Reg::RegTensor<half> x0, x1, d0, d1, e0, e1;
                Reg::LoadAlign(x0, tokBase + cb * 1024U);
                Reg::LoadAlign(x1, tokBase + (cb + 1U) * 1024U);
                Reg::Sub(d0, x0, subH1, allH);
                Reg::Sub(d1, x1, subH1, allH);
                Reg::Exp(e0, d0, allH);
                Reg::Exp(e1, d1, allH);
                Reg::StoreAlign(tokBase + cb * 1024U, e0, allH);
                Reg::StoreAlign(tokBase + (cb + 1U) * 1024U, e1, allH);
                Reg::Add(sum0, sum0, e0, allH);
                Reg::Add(sum1, sum1, e1, allH);
            }
            Reg::Add(sum0, sum0, sum1, allH);
            Reg::RegTensor<half> s8, u0, u1;
            Reg::RegTensor<float> f8;
            Reg::ReduceSumWithDataBlock(s8, sum0, allH);
            Reg::Interleave<half>(u0, u1, s8, s8);
            Reg::Cast<float, half, kH2F>(f8, u0, vl8);
            Reg::StoreAlign(tileSumTmp + (ltPair + 1U) * 8U, f8, vl8);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // 4. Online FP32 state update
    Reg::RegTensor<float> vTileSum;
    Reg::LoadAlign(vTileSum, tileSumTmp);

    if (isFirst != 0U) {
        Reg::StoreAlign(mScale, vMNew, all);
        Reg::StoreAlign(lAcc, vTileSum, all);
        Reg::StoreAlign(lPend, vTileSum, all);
    } else {
        Reg::RegTensor<int16_t> idxTmp;
        Reg::RegTensor<uint16_t> one16, brcIdx;
        Reg::Arange(idxTmp, int16_t(0));
        Reg::Duplicate(one16, uint16_t(1U), all16);
        Reg::And(brcIdx, reinterpret_cast<Reg::RegTensor<uint16_t>&>(idxTmp), one16, all16);

        Reg::RegTensor<float> vLOld, vLPendOld;
        Reg::RegTensor<float> diffM, alphaExp, vAlpha, lScaled, vLNew, vLPendSum, vLPendNew;
        Reg::RegTensor<float> vNeedF, anyNeedS, bAnyNeed;
        Reg::MaskReg hadPrev, mChanged, mLPendHi, mRowNeed, mAnyNeed;

        Reg::LoadAlign(vLOld, lAcc);
        Reg::LoadAlign(vLPendOld, lPend);

        Reg::Compare<float, CMPMODE::GT>(mChanged, vMNew, vMOld, all);
        Reg::Compares<float, CMPMODE::GT>(mLPendHi, vLPendOld, kMaxPendingL, all);
        Reg::Or(mRowNeed, mChanged, mLPendHi, all);
        Reg::Select<float>(vNeedF, oneVec, zeroVec, mRowNeed);
        Reg::ReduceMax(anyNeedS, vNeedF, all);
        Reg::Gather<uint16_t, uint16_t>(reinterpret_cast<Reg::RegTensor<uint16_t>&>(bAnyNeed),
                                        reinterpret_cast<Reg::RegTensor<uint16_t>&>(anyNeedS), brcIdx);
        Reg::Compares<float, CMPMODE::GT>(mAnyNeed, bAnyNeed, 0.5f, all);

        Reg::Compares<float, CMPMODE::GT>(hadPrev, vMOld, kValidMaxThreshold, all);
        Reg::Sub(diffM, vMOld, vMNew, all);
        Reg::Exp(alphaExp, diffM, all);
        Reg::Select<float>(vAlpha, alphaExp, zeroVec, hadPrev);
        Reg::Mul(lScaled, vLOld, vAlpha, all);
        Reg::Add(vLNew, lScaled, vTileSum, all);

        Reg::Add(vLPendSum, vLPendOld, vTileSum, all);
        Reg::Select<float>(vLPendNew, vTileSum, vLPendSum, mAnyNeed);

        Reg::StoreAlign(mScale, vMNew, all);
        Reg::StoreAlign(lAcc, vLNew, all);
        Reg::StoreAlign(lPend, vLPendNew, all);
        Reg::StoreAlign(alphaOut, vAlpha, all);
        Reg::StoreAlign(doRescaleOut, bAnyNeed, vl8);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Unified skip-scale flush accumulator:
//   isFirstFlush != 0: oAcc = alpha * fp32(pvHalf)
//   isFirstFlush == 0: oAcc = alpha * (oAcc + fp32(pvHalf))
__simd_vf__ inline void FlushAccumOutputTileVF(__ubuf__ float* oAcc, __ubuf__ half* pvHalf, __ubuf__ float* alphaIn,
                                               uint32_t isFirstFlush)
{
    auto all = Reg::CreateMask<float>();
    if (isFirstFlush != 0U) {
        for (uint32_t r = 0U; r < kBM; ++r) {
            Reg::RegTensor<float> bAlpha;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(bAlpha, alphaIn + r);
            __ubuf__ float* oRow = oAcc + r * kHeadDim;
            __ubuf__ half* pvRow = pvHalf + r * kHeadDim;
            Reg::RegTensor<half> ph0, ph1, ph2, ph3;
            Reg::RegTensor<float> pf0, pf1, pf2, pf3, s0, s1, s2, s3;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph0, pvRow + 0U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph1, pvRow + 64U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph2, pvRow + 128U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph3, pvRow + 192U);
            Reg::Cast<float, half, kH2F>(pf0, ph0, all);
            Reg::Cast<float, half, kH2F>(pf1, ph1, all);
            Reg::Cast<float, half, kH2F>(pf2, ph2, all);
            Reg::Cast<float, half, kH2F>(pf3, ph3, all);
            Reg::Mul(s0, pf0, bAlpha, all);
            Reg::Mul(s1, pf1, bAlpha, all);
            Reg::Mul(s2, pf2, bAlpha, all);
            Reg::Mul(s3, pf3, bAlpha, all);
            Reg::StoreAlign(oRow + 0U, s0, all);
            Reg::StoreAlign(oRow + 64U, s1, all);
            Reg::StoreAlign(oRow + 128U, s2, all);
            Reg::StoreAlign(oRow + 192U, s3, all);
        }
    } else {
        for (uint32_t r = 0U; r < kBM; ++r) {
            Reg::RegTensor<float> bAlpha;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(bAlpha, alphaIn + r);
            __ubuf__ float* oRow = oAcc + r * kHeadDim;
            __ubuf__ half* pvRow = pvHalf + r * kHeadDim;
            Reg::RegTensor<half> ph0, ph1, ph2, ph3;
            Reg::RegTensor<float> pf0, pf1, pf2, pf3, o0, o1, o2, o3, s0, s1, s2, s3;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph0, pvRow + 0U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph1, pvRow + 64U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph2, pvRow + 128U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph3, pvRow + 192U);
            Reg::LoadAlign(o0, oRow + 0U);
            Reg::LoadAlign(o1, oRow + 64U);
            Reg::LoadAlign(o2, oRow + 128U);
            Reg::LoadAlign(o3, oRow + 192U);
            Reg::Cast<float, half, kH2F>(pf0, ph0, all);
            Reg::Cast<float, half, kH2F>(pf1, ph1, all);
            Reg::Cast<float, half, kH2F>(pf2, ph2, all);
            Reg::Cast<float, half, kH2F>(pf3, ph3, all);
            Reg::Add(s0, o0, pf0, all);
            Reg::Add(s1, o1, pf1, all);
            Reg::Add(s2, o2, pf2, all);
            Reg::Add(s3, o3, pf3, all);
            Reg::Mul(s0, s0, bAlpha, all);
            Reg::Mul(s1, s1, bAlpha, all);
            Reg::Mul(s2, s2, bAlpha, all);
            Reg::Mul(s3, s3, bAlpha, all);
            Reg::StoreAlign(oRow + 0U, s0, all);
            Reg::StoreAlign(oRow + 64U, s1, all);
            Reg::StoreAlign(oRow + 128U, s2, all);
            Reg::StoreAlign(oRow + 192U, s3, all);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Unified Fused 4-way Finalize (hoisted 1-vector Div, NaN-safe for empty rows):
//   hasFlushed == 0: pvAndOut = fp16(fp32(pvAndOut) / lAcc)         [ZERO oAccUb traffic!]
//   hasFlushed != 0: pvAndOut = fp16((oAcc + fp32(pvAndOut)) / lAcc)
__simd_vf__ inline void FinalizeOutputFusedVF(__ubuf__ float* oAcc, __ubuf__ float* lAcc, __ubuf__ half* pvAndOut,
                                              uint32_t hasFlushed)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> zeroVec, oneVec, vL, safeL, invRaw, vInvL;
    Reg::MaskReg posMask;
    Reg::Duplicate(zeroVec, 0.0f, all);
    Reg::Duplicate(oneVec, 1.0f, all);
    Reg::LoadAlign(vL, lAcc);
    Reg::Compares<float, CMPMODE::GT>(posMask, vL, 0.0f, all);
    Reg::Select<float>(safeL, vL, oneVec, posMask);
    Reg::Div(invRaw, oneVec, safeL, all);
    Reg::Select<float>(vInvL, invRaw, zeroVec, posMask);
    Reg::StoreAlign(lAcc, vInvL, all);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    if (hasFlushed == 0U) {
        for (uint32_t r = 0U; r < kBM; ++r) {
            Reg::RegTensor<float> invL;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invL, lAcc + r);
            __ubuf__ half* rowH = pvAndOut + r * kHeadDim;
            Reg::RegTensor<half> ph0, ph1, ph2, ph3, oh0, oh1, oh2, oh3;
            Reg::RegTensor<float> pf0, pf1, pf2, pf3, r0, r1, r2, r3;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph0, rowH + 0U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph1, rowH + 64U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph2, rowH + 128U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph3, rowH + 192U);
            Reg::Cast<float, half, kH2F>(pf0, ph0, all);
            Reg::Cast<float, half, kH2F>(pf1, ph1, all);
            Reg::Cast<float, half, kH2F>(pf2, ph2, all);
            Reg::Cast<float, half, kH2F>(pf3, ph3, all);
            Reg::Mul(r0, pf0, invL, all);
            Reg::Mul(r1, pf1, invL, all);
            Reg::Mul(r2, pf2, invL, all);
            Reg::Mul(r3, pf3, invL, all);
            Reg::Cast<half, float, kF2H>(oh0, r0, all);
            Reg::Cast<half, float, kF2H>(oh1, r1, all);
            Reg::Cast<half, float, kF2H>(oh2, r2, all);
            Reg::Cast<half, float, kF2H>(oh3, r3, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(rowH + 0U, oh0, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(rowH + 64U, oh1, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(rowH + 128U, oh2, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(rowH + 192U, oh3, all);
        }
    } else {
        for (uint32_t r = 0U; r < kBM; ++r) {
            Reg::RegTensor<float> invL;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invL, lAcc + r);
            __ubuf__ half* rowH = pvAndOut + r * kHeadDim;
            __ubuf__ float* oRow = oAcc + r * kHeadDim;
            Reg::RegTensor<half> ph0, ph1, ph2, ph3, oh0, oh1, oh2, oh3;
            Reg::RegTensor<float> pf0, pf1, pf2, pf3, o0, o1, o2, o3, r0, r1, r2, r3;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph0, rowH + 0U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph1, rowH + 64U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph2, rowH + 128U);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ph3, rowH + 192U);
            Reg::LoadAlign(o0, oRow + 0U);
            Reg::LoadAlign(o1, oRow + 64U);
            Reg::LoadAlign(o2, oRow + 128U);
            Reg::LoadAlign(o3, oRow + 192U);
            Reg::Cast<float, half, kH2F>(pf0, ph0, all);
            Reg::Cast<float, half, kH2F>(pf1, ph1, all);
            Reg::Cast<float, half, kH2F>(pf2, ph2, all);
            Reg::Cast<float, half, kH2F>(pf3, ph3, all);
            Reg::Add(pf0, o0, pf0, all);
            Reg::Add(pf1, o1, pf1, all);
            Reg::Add(pf2, o2, pf2, all);
            Reg::Add(pf3, o3, pf3, all);
            Reg::Mul(r0, pf0, invL, all);
            Reg::Mul(r1, pf1, invL, all);
            Reg::Mul(r2, pf2, invL, all);
            Reg::Mul(r3, pf3, invL, all);
            Reg::Cast<half, float, kF2H>(oh0, r0, all);
            Reg::Cast<half, float, kF2H>(oh1, r1, all);
            Reg::Cast<half, float, kF2H>(oh2, r2, all);
            Reg::Cast<half, float, kF2H>(oh3, r3, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(rowH + 0U, oh0, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(rowH + 64U, oh1, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(rowH + 128U, oh2, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(rowH + 192U, oh3, all);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Direct GM -> L1 [256, 256] NZ Multi-ND2NZ Gather2 loader with live-token bounds clipping.
__aicore__ inline void PrefetchKvBankGather2(LocalTensor<half> bankBase, GlobalTensor<half>& srcGm, uint64_t kvHeadBase,
                                             const __ubuf__ KvRun* runs, const uint16_t* tileRunOffsets,
                                             uint32_t tileIdx, uint32_t validKvTokens, event_t ev)
{
    using namespace AscendC;
    const uint32_t r0 = tileRunOffsets[tileIdx];
    const uint32_t r1 = tileRunOffsets[tileIdx + 1U];
    Nd2NzParams nd{};
    nd.dValue = kHeadDim;
    nd.srcDValue = kHeadDim;
    nd.dstNzC0Stride = kBK;
    nd.dstNzNStride = 1U;

    uint32_t r = r0;
    while (r < r1) {
        const uint32_t rp = runs[r].runPools;
        const uint32_t baseP = runs[r].basePool;
        const uint32_t off0 = runs[r].localPoolOff;
        const uint32_t baseTok = baseP << 2U;
        if (baseTok >= validKvTokens) {
            ++r;
            continue;
        }
        const uint32_t runEndTok = (baseP + rp) << 2U;
        const bool clipped = (runEndTok > validKvTokens);
        uint32_t cnt = 1U;
        uint32_t srcPoolStride = 0U;
        uint32_t dstPoolStride = 0U;

        if (!clipped && r + 1U < r1 && runs[r + 1U].runPools == rp) {
            const uint32_t nextBase = static_cast<uint32_t>(runs[r + 1U].basePool);
            const uint32_t dSrc = nextBase - baseP;
            if (dSrc > 0U && dSrc <= 63U && ((nextBase + rp) << 2U) <= validKvTokens) {
                srcPoolStride = dSrc;
                dstPoolStride = rp;
                cnt = 2U;
                while (r + cnt < r1 && runs[r + cnt].runPools == rp &&
                       ((static_cast<uint32_t>(runs[r + cnt].basePool) + rp) << 2U) <= validKvTokens &&
                       static_cast<uint32_t>(runs[r + cnt].basePool) -
                               static_cast<uint32_t>(runs[r + cnt - 1U].basePool) ==
                           dSrc) {
                    ++cnt;
                }
            }
        }
        nd.ndNum = static_cast<uint16_t>(cnt);
        nd.nValue = static_cast<uint16_t>(clipped ? (validKvTokens - baseTok) : (rp << 2U));
        nd.srcNdMatrixStride = static_cast<uint16_t>(srcPoolStride << 10U);
        nd.dstNzMatrixStride = static_cast<uint16_t>(dstPoolStride << 6U);
        DataCopy(bankBase[off0 << 6U], srcGm[kvHeadBase + (static_cast<uint64_t>(baseP) << 10U)], nd);
        r += cnt;
    }
    SetFlagImm<HardEvent::MTE2_MTE1>(static_cast<uint32_t>(ev));
}

__aicore__ inline void LoadAqFromL1(LocalTensor<half>& qL0A, LocalTensor<half>& qL1)
{
    using namespace AscendC;
    for (uint32_t m = 0U; m < kBM / 16U; ++m) {
        LoadData2DParams p{};
        p.startIndex = 0;
        p.repeatTimes = kHeadDim / 16U; // 16 k-fractals
        p.srcStride = kBM / 16U;        // 4 m-fractals
        p.dstGap = 0;
        p.ifTranspose = false;
        LoadData(qL0A[m * (kHeadDim / 16U) * 256U], qL1[m * 256U], p);
    }
}

__aicore__ inline void LoadApSubFromL1(LocalTensor<half> pL0A, LocalTensor<half> pL1, uint32_t sub)
{
    using namespace AscendC;
    const uint32_t kBlkBase = sub * (kSubK / 16U); // sub * 4
    for (uint32_t m = 0U; m < kBM / 16U; ++m) {
        LoadData2DParams p{};
        p.startIndex = 0;
        p.repeatTimes = kSubK / 16U; // 4 k-fractals
        p.srcStride = kBM / 16U;     // 4 m-fractals
        p.dstGap = 0;
        p.ifTranspose = false;
        LoadData(pL0A[m * (kSubK / 16U) * 256U], pL1[(kBlkBase * (kBM / 16U) + m) * 256U], p);
    }
}

__aicore__ inline void LoadBkSubFromL1(LocalTensor<half> kL0B, LocalTensor<half> kBank, uint32_t sub)
{
    using namespace AscendC;
    const uint32_t subFracBase = sub * (kSubK / 16U); // sub * 4
    for (uint32_t nFrac = 0U; nFrac < kSubK / 16U; ++nFrac) {
        LoadData2DParams p{};
        p.startIndex = 0;
        p.repeatTimes = kHeadDim / 16U; // 16 k-fractals
        p.srcStride = kBK / 16U;        // 16 fractals between k-blocks in [256, 256] NZ
        p.dstGap = (kSubK / 16U) - 1U;  // 3 -> stride 4 fractals in kL0B
        p.ifTranspose = false;
        LoadData(kL0B[nFrac * 256U], kBank[(subFracBase + nFrac) * 256U], p);
    }
}

__aicore__ inline void LoadBvSubFromL1(LocalTensor<half> vL0B, LocalTensor<half> vBank, uint32_t sub)
{
    using namespace AscendC;
    const uint32_t subFracBase = sub * (kSubK / 16U); // sub * 4
    for (uint32_t kLocal = 0U; kLocal < kSubK / 16U; ++kLocal) {
        LoadData2dTransposeParams p{};
        p.startIndex = 0;
        p.repeatTimes = kHeadDim / 16U; // 16 n-fractals
        p.srcStride = kBK / 16U;        // 16 fractals between n-blocks in [256, 256] NZ
        p.dstGap = 0;
        p.dstFracGap = 0;
        p.addrMode = 0;
        LoadDataWithTranspose(vL0B[kLocal * (kHeadDim / 16U) * 256U], vBank[(subFracBase + kLocal) * 256U], p);
    }
}

__aicore__ inline void LoadQTile(LocalTensor<half>& workUb, GlobalTensor<half>& qGm, uint32_t gIdx, uint32_t qBasePos,
                                 uint32_t tileToks, uint32_t cap, bool tokenMajor)
{
    using namespace AscendC;
    if (tokenMajor) {
        const DataCopyParams cpQTok{static_cast<uint16_t>(tileToks), 128U, 128U, 0U};
        const uint64_t qOff = (static_cast<uint64_t>(qBasePos) * 16U + gIdx * kHeadsPerGroup) * kHeadDim;
        DataCopy(workUb, qGm[qOff], cpQTok);
    } else {
        const DataCopyParams cpQHead{static_cast<uint16_t>(tileToks), 16U, 0U, 112U};
        for (uint32_t h = 0U; h < kHeadsPerGroup; ++h) {
            const uint64_t qOff = (static_cast<uint64_t>(gIdx * kHeadsPerGroup + h) * cap + qBasePos) * kHeadDim;
            DataCopy(workUb[h * kHeadDim], qGm[qOff], cpQHead);
        }
    }
}

__aicore__ inline void StoreQTileOut(GlobalTensor<half>& outGm, LocalTensor<half>& workUb, uint32_t gIdx, uint32_t t0,
                                     uint32_t tileToks, uint32_t m, bool tokenMajor)
{
    using namespace AscendC;
    if (tokenMajor) {
        const DataCopyParams cpOutTok{static_cast<uint16_t>(tileToks), 128U, 0U, 128U};
        const uint64_t outOff = (static_cast<uint64_t>(t0) * 16U + gIdx * kHeadsPerGroup) * kHeadDim;
        DataCopy(outGm[outOff], workUb, cpOutTok);
    } else {
        const DataCopyParams cpOutHead{static_cast<uint16_t>(tileToks), 16U, 112U, 0U};
        for (uint32_t h = 0U; h < kHeadsPerGroup; ++h) {
            const uint64_t outOff = (static_cast<uint64_t>(h) * m + t0) * kHeadDim;
            DataCopy(outGm[outOff], workUb[h * kHeadDim], cpOutHead);
        }
    }
}

// NOLINTNEXTLINE(cpp/function-metrics)
__aicore__ inline void Run(GM_ADDR query, GM_ADDR keys, GM_ADDR values, GM_ADDR mask, GM_ADDR result,
                           const Qwen4FoldK8HalfContext128KTiling& plan, uint32_t live)
{
    using namespace AscendC;
    const uint32_t m = plan.rows;
    const uint32_t cap = plan.parentRows;
    const uint32_t qPos = plan.queryOffset;
    if (qPos >= live) {
        return;
    }
    const uint32_t panelRem = live - qPos;
    const uint32_t bq = (panelRem < m) ? panelRem : m;
    const bool tokenMajor = (plan.layoutFlags & qwen4_fold_flags::kTokenMajor) != 0U;
    const bool compactMask = (plan.layoutFlags & qwen4_fold_flags::kCompactMask) != 0U;
    const uint32_t kvStart = tokenMajor ? 0U : (plan.queryHeadBase / kHeadsPerGroup);
    const uint32_t kvEnd = tokenMajor ? 2U : (kvStart + 1U);

    const uint64_t qElems = static_cast<uint64_t>(cap) * 16U * kHeadDim;
    auto qGm = MakeGlobal<half>(query, qElems);
    auto kGm = MakeGlobal<half>(keys, static_cast<uint64_t>(2U) * cap * kHeadDim);
    auto vGm = MakeGlobal<half>(values, static_cast<uint64_t>(2U) * cap * kHeadDim);
    auto maskGm = MakeGlobal<int32_t>(mask, static_cast<uint64_t>(cap) * plan.maskWords);
    auto maskGm16 = MakeGlobal<uint16_t>(mask, static_cast<uint64_t>(cap) * kTopKPools);
    auto outGm = MakeGlobal<half>(result, static_cast<uint64_t>(m) * (tokenMajor ? 16U : kHeadsPerGroup) * kHeadDim);
    const uint16_t maskRowStride = compactMask ? 0U : static_cast<uint16_t>(plan.maskWords / 8U - 8U);

    // On-chip allocation: 960 KiB L1, 48 KiB L0A, 64 KiB L0B, 96 KiB L0C, 124 KiB UB (0 B GM workspace).
    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    constexpr uint32_t kL1AHalfs = kBM * kHeadDim + 2U * kBM * kBK;  //  96 KiB
    constexpr uint32_t kL1KvHalfs = 2U * kKvBanks * kBankElems;      // 768 KiB
    constexpr uint32_t kL1C1Halfs = 2U * kBM * kBK + kBM * kHeadDim; //  96 KiB
    static_assert((kL1AHalfs + kL1KvHalfs + kL1C1Halfs) * sizeof(half) <= 1024U * 1024U);

    auto l1AAll = l1.Alloc<TPosition::A1, half, kL1AHalfs>();
    auto l1KvAll = l1.Alloc<TPosition::B1, half, kL1KvHalfs>();
    auto l1C1All = l1.Alloc<TPosition::C1, half, kL1C1Halfs>();
    auto qL0A = l0a.Alloc<TPosition::A2, half, kBM * kHeadDim + 2U * kBM * kSubK>(); // 48 KiB
    auto bL0_0 = l0b.Alloc<TPosition::B2, half, 2U * kSubElems>();                   // 64 KiB
    auto sL0C0 = l0c.Alloc<TPosition::CO1, half, 2U * kBM * kBK + kBM * kHeadDim>(); // 96 KiB

    constexpr uint32_t kUbOBytes = kBM * kHeadDim * sizeof(float);   // 64 KiB
    constexpr uint32_t kUbWorkBytes = kBM * kHeadDim * sizeof(half); // 32 KiB
    constexpr uint32_t kUbMetaBytes = 8192U;                         //  8 KiB
    constexpr uint32_t kUbUnionBytes = 20480U;                       // 20 KiB
    static_assert(kUbOBytes + kUbWorkBytes + kUbMetaBytes + kUbUnionBytes <= 128U * 1024U);
    auto ubAllU8 = ub.Alloc<TPosition::VECCALC, uint8_t, kUbOBytes + kUbWorkBytes + kUbMetaBytes + kUbUnionBytes>();

    auto qL1 = l1AAll[0U];
    auto pL1_0 = l1AAll[kBM * kHeadDim];
    auto pL1_1 = l1AAll[kBM * kHeadDim + kBM * kBK];

    LocalTensor<half> l1KvZeroDst(TPosition::A1, static_cast<uint32_t>(l1KvAll.GetPhyAddr()), kL1KvHalfs);
    auto sC1_0 = l1C1All[0U];
    auto sC1_1 = l1C1All[kBM * kBK];
    auto pvC1 = l1C1All[2U * kBM * kBK];
    LocalTensor<half> sC1AsA1_0(TPosition::A1, static_cast<uint32_t>(sC1_0.GetPhyAddr()), kBM * kBK);
    LocalTensor<half> sC1AsA1_1(TPosition::A1, static_cast<uint32_t>(sC1_1.GetPhyAddr()), kBM * kBK);
    LocalTensor<half> pvC1AsA1(TPosition::A1, static_cast<uint32_t>(pvC1.GetPhyAddr()), kBM * kHeadDim);

    auto pL0A_0 = qL0A[kBM * kHeadDim];
    auto pL0A_1 = pL0A_0[kBM * kSubK];
    auto bL0_1 = bL0_0[kSubElems];
    auto sL0C1 = sL0C0[kBM * kBK];
    auto pvL0C = sL0C0[2U * kBM * kBK];

    auto oAccUb = ubAllU8[0U].ReinterpretCast<float>();
    auto ids16Ub = ubAllU8[0U].ReinterpretCast<uint16_t>();
    auto ids32Ub = ubAllU8[0U].ReinterpretCast<int32_t>();
    auto workUb = ubAllU8[kUbOBytes].ReinterpretCast<half>();
    auto metaUb = ubAllU8[kUbOBytes + kUbWorkBytes].ReinterpretCast<float>();
    auto unionUb = ubAllU8[kUbOBytes + kUbWorkBytes + kUbMetaBytes];

    // ubOBuf (64 KiB): reused during union build before oAccUb is needed
    const uint64_t oBaseAddr = static_cast<uint64_t>(oAccUb.GetPhyAddr());
    __ubuf__ uint16_t* poolIds16Ptr = reinterpret_cast<__ubuf__ uint16_t*>(oBaseAddr);
    __ubuf__ uint32_t* poolIds32Ptr = reinterpret_cast<__ubuf__ uint32_t*>(oBaseAddr);
    __ubuf__ uint16_t* planesBase16Ptr = reinterpret_cast<__ubuf__ uint16_t*>(oBaseAddr + 16384U);
    __ubuf__ uint16_t* poolMask16Ptr = reinterpret_cast<__ubuf__ uint16_t*>(oBaseAddr + 33280U);
    __ubuf__ uint32_t* poolMask32Ptr = reinterpret_cast<__ubuf__ uint32_t*>(oBaseAddr + 50176U);
    static_assert(16384U + 4U * kMaxPoolsAligned * sizeof(uint16_t) <= 33280U);
    static_assert(33280U + kMaxPoolsAligned * sizeof(uint16_t) <= 50176U);
    static_assert(50176U + kMaxPoolsAligned * sizeof(uint32_t) <= kUbOBytes);

    // ubMetaBuf (8,192 B, all 256 B aligned):
    //   [0 .. 2,048):     mScale, lAcc, lPend, alpha0, alpha1, mNewTmp, tileSumTmp, sub64H
    //   [2,048 .. 2,304): doRescalePtr
    //   [2,304 .. 6,656): tilePoolMask16Ptr (34 * 64 u16 = 4,352 B)
    //   [6,656 .. 7,680): tailKeyMask16Ptr0/1 (2 * 256 u16 = 1,024 B)
    const uint64_t metaBaseAddr = static_cast<uint64_t>(metaUb.GetPhyAddr());
    __ubuf__ float* mScalePtr = reinterpret_cast<__ubuf__ float*>(metaBaseAddr);
    __ubuf__ float* lAccPtr = mScalePtr + kBM;
    __ubuf__ float* lPendPtr = lAccPtr + kBM;
    __ubuf__ float* alphaPtr0 = lPendPtr + kBM;
    __ubuf__ float* alphaPtr1 = alphaPtr0 + kBM;
    __ubuf__ float* doRescalePtr = reinterpret_cast<__ubuf__ float*>(metaBaseAddr + 2048U);
    __ubuf__ uint16_t* tilePoolMask16Ptr = reinterpret_cast<__ubuf__ uint16_t*>(metaBaseAddr + 2304U);
    __ubuf__ uint16_t* tailKeyMask16Ptr0 = reinterpret_cast<__ubuf__ uint16_t*>(metaBaseAddr + 6656U);
    __ubuf__ uint16_t* tailKeyMask16Ptr1 = tailKeyMask16Ptr0 + kBK;
    static_assert(6656U + 2U * kBK * sizeof(uint16_t) <= kUbMetaBytes);

    // ubUnionBuf (20 KiB, disjoint from workUb!):
    //   [0 .. 8,448):     activePackedPtr (reused as kvRuns after PackMasksAndSqueezeRunsVF!)
    //   [8,448 .. 16,896): runWordsPtr
    const uint64_t uBaseAddr = static_cast<uint64_t>(unionUb.GetPhyAddr());
    __ubuf__ uint32_t* activePackedPtr = reinterpret_cast<__ubuf__ uint32_t*>(uBaseAddr);
    __ubuf__ KvRun* kvRuns = reinterpret_cast<__ubuf__ KvRun*>(uBaseAddr);
    __ubuf__ uint32_t* runWordsPtr = reinterpret_cast<__ubuf__ uint32_t*>(uBaseAddr + 8448U);
    static_assert(8448U + kMaxPoolsAligned * sizeof(uint32_t) <= kUbUnionBytes);

    // Zero L1 K/V banks and sC1 ONCE at kernel start so padded tail slots never hold NaN/Inf.
    Duplicate(workUb, static_cast<half>(0.0f), kSubElems);
    SetFlagImm<HardEvent::V_MTE3>(static_cast<uint32_t>(EVENT_ID7));
    WaitFlagImm<HardEvent::V_MTE3>(static_cast<uint32_t>(EVENT_ID7));
    for (uint32_t s = 0U; s < 2U * kKvBanks * kSubTiles; ++s) {
        DataCopy(l1KvZeroDst[s * kSubElems], workUb, kSubElems);
    }
    DataCopy(sC1AsA1_0, workUb, kBM * kBK);
    DataCopy(sC1AsA1_1, workUb, kBM * kBK);
    SetFlagImm<HardEvent::MTE3_MTE2>(static_cast<uint32_t>(EVENT_ID7));
    WaitFlagImm<HardEvent::MTE3_MTE2>(static_cast<uint32_t>(EVENT_ID7));
    SetFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID7));
    WaitFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID7));
    SetFlagImm<HardEvent::MTE3_V>(static_cast<uint32_t>(EVENT_ID7));
    WaitFlagImm<HardEvent::MTE3_V>(static_cast<uint32_t>(EVENT_ID7));

    FixpipeParamsV220 fixS{};
    fixS.mSize = kBM;
    fixS.nSize = kBK;
    fixS.srcStride = kBM;
    fixS.dstStride = kBM * 16U;
    fixS.ndNum = 1U;

    FixpipeParamsV220 fixPv{};
    fixPv.mSize = kBM;
    fixPv.nSize = kHeadDim;
    fixPv.srcStride = kBM;
    fixPv.dstStride = kHeadDim;
    fixPv.ndNum = 1U;

    Nd2NzParams ndQ{};
    ndQ.ndNum = 1U;
    ndQ.nValue = kBM;
    ndQ.dValue = kHeadDim;
    ndQ.srcDValue = kHeadDim;
    ndQ.dstNzC0Stride = kBM;
    ndQ.dstNzNStride = 1U;

    uint16_t tileRunOffsets[kMaxTiles + 1U];
    uint8_t tileAllFull[kMaxTiles];

    auto tailBroadcast = [](uint32_t tail) __aicore__ -> uint64_t {
        if (tail == 1U)
            return 0x0000000000000001ULL;
        if (tail == 2U)
            return 0x0000000000010001ULL;
        if (tail == 3U)
            return 0x0000000100010001ULL;
        return 0ULL;
    };

    const uint64_t groupKvStride = static_cast<uint64_t>(cap) * kHeadDim;
    bool prevOutBusyMTE3 = false;

#pragma unroll 1
    for (uint32_t t0 = 0U; t0 < bq; t0 += kQTileToks) {
        const uint32_t tileToks = (bq - t0 < kQTileToks) ? (bq - t0) : kQTileToks;
        const uint32_t validRows = tileToks * kHeadsPerGroup;
        const uint32_t qBasePos = qPos + t0;
        const uint32_t minComplete = (qBasePos + 1U) >> 2U;
        const uint32_t maxVisible = qBasePos + tileToks;
        const uint32_t maxComplete = maxVisible >> 2U;
        const uint32_t maxTail = maxVisible & 3U;
        const uint32_t lastPossiblePool = (maxTail > 0U) ? maxComplete : (maxComplete > 0U ? (maxComplete - 1U) : 0U);
        const uint32_t scanPools128 = (maxVisible > 0U) ? (((lastPossiblePool + 1U) + 127U) & ~127U) : 128U;
        const uint32_t scanPools64 = (maxVisible > 0U) ? (((lastPossiblePool + 1U) + 63U) & ~63U) : 64U;

        // 1. Build 8-token union & kvRuns in ubOBuf + ubUnionBuf (100% overlapped with prev Q-tile outGm MTE3!).
        if (compactMask) {
            const uint64_t gmOff = static_cast<uint64_t>(qBasePos) * kTopKPools;
            DataCopy(ids16Ub, maskGm16[gmOff], tileToks * kTopKPools);
            SetFlagImm<HardEvent::MTE2_V>(static_cast<uint32_t>(EVENT_ID7));
            WaitFlagImm<HardEvent::MTE2_V>(static_cast<uint32_t>(EVENT_ID7));
            VF_CALL<BuildP8UnionCompact16VF>(poolIds16Ptr, planesBase16Ptr, poolMask16Ptr, poolMask32Ptr,
                                             activePackedPtr, qBasePos, tileToks, minComplete, scanPools128);
        } else {
            const DataCopyParams cpMask{static_cast<uint16_t>(tileToks), 8U, maskRowStride, 0U};
            DataCopy(ids32Ub, maskGm[static_cast<uint64_t>(qBasePos) * plan.maskWords], cpMask);
            SetFlagImm<HardEvent::MTE2_V>(static_cast<uint32_t>(EVENT_ID7));
            WaitFlagImm<HardEvent::MTE2_V>(static_cast<uint32_t>(EVENT_ID7));
            VF_CALL<BuildP8UnionBitmaskVF>(poolIds32Ptr, poolMask32Ptr, activePackedPtr, qBasePos, tileToks,
                                           minComplete, scanPools64);
        }
        set_flag(PIPE_V, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID6);

        uint32_t numInterior = (minComplete > 0U) ? static_cast<uint32_t>(Reg::GetSpr<SpecialPurposeReg::AR>() >> 2U) :
                                                    0U;

        // Density-gated exact BG=2 gap-bridging (100% lossless: bridged pools keep mask == 0!).
        if (minComplete > 640U && (numInterior * 10U < minComplete * 7U)) {
            VF_CALL<BridgeGapAndRecompactVF>(poolMask32Ptr, activePackedPtr, minComplete, 2U);
            set_flag(PIPE_V, PIPE_S, EVENT_ID6);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
            numInterior = static_cast<uint32_t>(Reg::GetSpr<SpecialPurposeReg::AR>() >> 2U);
        }

        uint32_t numActivePools = numInterior;
        uint64_t tailPoolWords[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        uint32_t tailPoolCnt = 0U;
        if (maxVisible > 0U) {
            for (uint32_t p = minComplete; p <= lastPossiblePool; ++p) {
                const uint8_t pb = static_cast<uint8_t>(poolMask32Ptr[p]);
                uint64_t word = 0ULL;
                for (uint32_t lt = 0U; lt < tileToks; ++lt) {
                    const uint32_t visible = qBasePos + lt + 1U;
                    const uint32_t complete = visible >> 2U;
                    const uint32_t tail = visible & 3U;
                    const uint64_t bit = static_cast<uint64_t>(1U << lt);
                    if (p < complete) {
                        if ((pb & static_cast<uint8_t>(bit)) != 0U) {
                            word |= bit * 0x0001000100010001ULL;
                        }
                    } else if (p == complete && tail > 0U) {
                        word |= bit * tailBroadcast(tail);
                    }
                }
                if (word != 0ULL) {
                    activePackedPtr[numActivePools++] = (p << 16U);
                    tailPoolWords[tailPoolCnt++] = word;
                }
            }
        }

        const uint32_t numTiles = (numActivePools + kPoolsPerTile - 1U) / kPoolsPerTile;
        const uint32_t paddedPools = numTiles * kPoolsPerTile;
        uint32_t firstTailTi = kMaxTiles;

        if (numTiles == 0U) {
            if (prevOutBusyMTE3) {
                WaitFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID6));
                prevOutBusyMTE3 = false;
                SetFlagImm<HardEvent::MTE3_V>(static_cast<uint32_t>(EVENT_ID7));
                WaitFlagImm<HardEvent::MTE3_V>(static_cast<uint32_t>(EVENT_ID7));
            }
            Duplicate(workUb, static_cast<half>(0.0f), validRows * kHeadDim);
            SetFlagImm<HardEvent::V_MTE3>(static_cast<uint32_t>(EVENT_ID7));
            WaitFlagImm<HardEvent::V_MTE3>(static_cast<uint32_t>(EVENT_ID7));
            for (uint32_t g = kvStart; g < kvEnd; ++g) {
                StoreQTileOut(outGm, workUb, g, t0, tileToks, m, tokenMajor);
            }
            SetFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID6));
            prevOutBusyMTE3 = true;
            continue;
        }

        set_flag(PIPE_S, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID6);
        VF_CALL<PackMasksAndSqueezeRunsVF>(activePackedPtr, tilePoolMask16Ptr, runWordsPtr, numInterior, numActivePools,
                                           paddedPools);
        set_flag(PIPE_V, PIPE_S, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID6);

        const uint32_t totalRuns = static_cast<uint32_t>(Reg::GetSpr<SpecialPurposeReg::AR>() >> 2U);

        if (tailPoolCnt > 0U) {
            firstTailTi = numInterior >> 6U;
            for (uint32_t ti = firstTailTi; ti < numTiles; ++ti) {
                const uint32_t blockStart = ti * kPoolsPerTile;
                const uint32_t rem = numActivePools - blockStart;
                const uint32_t curPools = (rem < kPoolsPerTile) ? rem : kPoolsPerTile;
                __ubuf__ uint64_t* tDst = reinterpret_cast<__ubuf__ uint64_t*>((ti == firstTailTi) ? tailKeyMask16Ptr0 :
                                                                                                     tailKeyMask16Ptr1);
                for (uint32_t pi = 0U; pi < curPools; ++pi) {
                    const uint32_t gIdx = blockStart + pi;
                    if (gIdx < numInterior) {
                        const uint64_t mb = static_cast<uint64_t>(tilePoolMask16Ptr[gIdx]);
                        tDst[pi] = mb * 0x0001000100010001ULL;
                    } else {
                        tDst[pi] = tailPoolWords[gIdx - numInterior];
                    }
                }
                for (uint32_t pi = curPools; pi < kPoolsPerTile; ++pi) {
                    tDst[pi] = 0ULL;
                }
            }
        }

        // Per-tile exact dense detection: unlocks zero-mask MaskMode=0 for both dense prefix AND full sparse tiles!
        for (uint32_t ti = 0U; ti < numTiles; ++ti) {
            if (ti < firstTailTi && tileToks == kQTileToks && (ti + 1U) * kPoolsPerTile <= numInterior) {
                const __ubuf__ uint64_t* pm64 = reinterpret_cast<const __ubuf__ uint64_t*>(tilePoolMask16Ptr +
                                                                                           ti * kPoolsPerTile);
                uint64_t and64 = ~0ULL;
                for (uint32_t k = 0U; k < kPoolsPerTile / 4U; ++k) {
                    and64 &= pm64[k];
                }
                tileAllFull[ti] = (and64 == 0x00FF00FF00FF00FFULL) ? 1U : 0U;
            } else {
                tileAllFull[ti] = 0U;
            }
        }

        // Decode runWordsPtr -> kvRuns (reusing dead activePackedPtr slot in ubUnionBuf!)
        const __ubuf__ uint64_t* rw64 = reinterpret_cast<const __ubuf__ uint64_t*>(runWordsPtr);
        uint32_t curTi = 0U;
        tileRunOffsets[0] = 0U;
        uint32_t r = 0U;
        if (totalRuns > 0U) {
            uint64_t pairWord = rw64[0U];
            uint32_t curW = static_cast<uint32_t>(pairWord);
            while (r < totalRuns) {
                uint32_t nextW = 0U;
                if (r + 1U < totalRuns) {
                    if ((r & 1U) == 0U) {
                        nextW = static_cast<uint32_t>(pairWord >> 32U);
                    } else {
                        pairWord = rw64[(r + 1U) >> 1U];
                        nextW = static_cast<uint32_t>(pairWord);
                    }
                }
                const uint32_t ti = curW >> 22U;
                const uint32_t off = (curW >> 16U) & 63U;
                const uint32_t pid = curW & 0xFFFFU;
                while (curTi < ti) {
                    ++curTi;
                    tileRunOffsets[curTi] = static_cast<uint16_t>(r);
                }
                uint32_t endOff;
                if (r + 1U < totalRuns && (nextW >> 22U) == ti) {
                    endOff = (nextW >> 16U) & 63U;
                } else {
                    const uint32_t rem = numActivePools - ti * kPoolsPerTile;
                    endOff = (rem < kPoolsPerTile) ? rem : kPoolsPerTile;
                }
                kvRuns[r].basePool = static_cast<uint16_t>(pid);
                kvRuns[r].localPoolOff = static_cast<uint8_t>(off);
                kvRuns[r].runPools = static_cast<uint8_t>(endOff - off);
                curW = nextW;
                ++r;
            }
        }
        while (curTi < numTiles) {
            ++curTi;
            tileRunOffsets[curTi] = static_cast<uint16_t>(totalRuns);
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID6);

        // 2. Cross-group pipeline state shared seamlessly between g = kvStart .. kvEnd-1.
        bool sL0CUsed[2] = {false, false};
        bool pvL0CUsed = false;
        bool sC1Used[2] = {false, false};
        bool pvC1Used = false;
        bool pL1Used[2] = {false, false};
        bool l0Used[2] = {false, false};
        uint32_t l0Step = 0U;
        bool workBusyV = false;
        bool workBusyMTE3 = prevOutBusyMTE3;
        prevOutBusyMTE3 = false;
        bool qL0ABusyM = false;
        bool g1KPre[2] = {false, false};
        bool g1VPre = false;

        auto loadQToL0A = [&](uint32_t gIdx) __aicore__ {
            const uint64_t kvHeadBase = static_cast<uint64_t>(gIdx) * groupKvStride;
            const bool isSecondGroup = (gIdx > kvStart);
            if (workBusyMTE3) {
                WaitFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID6));
                workBusyMTE3 = false;
                SetFlagImm<HardEvent::MTE3_MTE2>(static_cast<uint32_t>(EVENT_ID7));
                WaitFlagImm<HardEvent::MTE3_MTE2>(static_cast<uint32_t>(EVENT_ID7));
            }
            if (workBusyV) {
                WaitFlagImm<HardEvent::V_MTE1>(static_cast<uint32_t>(EVENT_ID6));
                workBusyV = false;
                SetFlagImm<HardEvent::V_MTE2>(static_cast<uint32_t>(EVENT_ID7));
                WaitFlagImm<HardEvent::V_MTE2>(static_cast<uint32_t>(EVENT_ID7));
            }
            // Issue LoadQ FIRST on MTE2 so it NEVER queues behind K/V banks!
            LoadQTile(workUb, qGm, gIdx, qBasePos, tileToks, cap, tokenMajor);
            SetFlagImm<HardEvent::MTE2_V>(static_cast<uint32_t>(EVENT_ID7));

            // Drain MTE1->MTE2 ONLY before overwriting non-pre-primed L1 KV banks on second group!
            if (isSecondGroup) {
                SetFlagImm<HardEvent::MTE1_MTE2>(static_cast<uint32_t>(EVENT_ID7));
                WaitFlagImm<HardEvent::MTE1_MTE2>(static_cast<uint32_t>(EVENT_ID7));
            }

            // Immediately prime remaining K/V banks for gIdx behind LoadQ on MTE2.
            const uint32_t primeCnt = (numTiles < kKvBanks) ? numTiles : kKvBanks;
            for (uint32_t s = 0U; s < 2U * primeCnt; ++s) {
                const uint32_t pt = s >> 1U;
                const bool isV = (s & 1U) != 0U;
                const bool skip = isV ? (isSecondGroup && pt == 0U && g1VPre) :
                                        (isSecondGroup && pt < 2U && g1KPre[pt]);
                if (!skip) {
                    const uint32_t bankIdx = isV ? (kKvBanks + pt) : pt;
                    const event_t ev = static_cast<event_t>((isV ? EVENT_ID3 : EVENT_ID0) + pt);
                    PrefetchKvBankGather2(l1KvAll[bankIdx * kBankElems], isV ? vGm : kGm, kvHeadBase, kvRuns,
                                          tileRunOffsets, pt, live, ev);
                }
            }

            WaitFlagImm<HardEvent::MTE2_V>(static_cast<uint32_t>(EVENT_ID7));
            VF_CALL<ScaleQHalfVF>(reinterpret_cast<__ubuf__ half*>(workUb.GetPhyAddr()), validRows, kScaleVal);
            SetFlagImm<HardEvent::V_MTE3>(static_cast<uint32_t>(EVENT_ID7));
            WaitFlagImm<HardEvent::V_MTE3>(static_cast<uint32_t>(EVENT_ID7));

            DataCopy(qL1, workUb, ndQ);
            SetFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID7));
            SetFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID6));
            workBusyMTE3 = true;

            WaitFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID7));
            if (qL0ABusyM) {
                WaitFlagImm<HardEvent::M_MTE1>(static_cast<uint32_t>(EVENT_ID5));
                qL0ABusyM = false;
            }
            LoadAqFromL1(qL0A, qL1);
            SetFlagImm<HardEvent::MTE1_M>(static_cast<uint32_t>(EVENT_ID7));
        };

        auto runQk = [&](uint32_t gIdx, uint32_t t) __aicore__ {
            const uint64_t kvHeadBase = static_cast<uint64_t>(gIdx) * groupKvStride;
            const bool hasNextGroup = (gIdx + 1U < kvEnd);
            const uint32_t sl = t & 1U;
            const uint32_t kvSl = t % kKvBanks;
            const event_t kEv = static_cast<event_t>(EVENT_ID0 + kvSl);
            const event_t sC1Ev = (sl == 0U) ? EVENT_ID0 : EVENT_ID1;
            auto curKBank = l1KvAll[kvSl * kBankElems];
            auto curSC1 = (sl == 0U) ? sC1_0 : sC1_1;
            auto curSL0C = (sl == 0U) ? sL0C0 : sL0C1;
            WaitFlagImm<HardEvent::MTE2_MTE1>(static_cast<uint32_t>(kEv));
            if (sL0CUsed[sl]) {
                WaitFlagImm<HardEvent::FIX_M>(static_cast<uint32_t>(sC1Ev));
                sL0CUsed[sl] = false;
            }
            // Preload sub=0 so MTE1(sub+1) overlaps Cube(sub) across all 4 sub-tiles!
            {
                const uint32_t s0 = l0Step & 1U;
                const event_t e0 = (s0 == 0U) ? EVENT_ID3 : EVENT_ID4;
                if (l0Used[s0]) {
                    WaitFlagImm<HardEvent::M_MTE1>(static_cast<uint32_t>(e0));
                    l0Used[s0] = false;
                }
                LoadBkSubFromL1((s0 == 0U) ? bL0_0 : bL0_1, curKBank, 0U);
                SetFlagImm<HardEvent::MTE1_M>(static_cast<uint32_t>(e0));
            }
            for (uint32_t sub = 0U; sub < kSubTiles; ++sub) {
                const uint32_t l0Slot = l0Step & 1U;
                const event_t mEv = (l0Slot == 0U) ? EVENT_ID3 : EVENT_ID4;
                auto curBL0 = (l0Slot == 0U) ? bL0_0 : bL0_1;

                if (sub + 1U < kSubTiles) {
                    const uint32_t nSlot = 1U - l0Slot;
                    const event_t nEv = (nSlot == 0U) ? EVENT_ID3 : EVENT_ID4;
                    if (l0Used[nSlot]) {
                        WaitFlagImm<HardEvent::M_MTE1>(static_cast<uint32_t>(nEv));
                        l0Used[nSlot] = false;
                    }
                    LoadBkSubFromL1((nSlot == 0U) ? bL0_0 : bL0_1, curKBank, sub + 1U);
                    SetFlagImm<HardEvent::MTE1_M>(static_cast<uint32_t>(nEv));
                    if (sub + 2U == kSubTiles) {
                        const bool hasNext = (t + kKvBanks < numTiles);
                        const bool doG1Pre = (!hasNext) && hasNextGroup && (kvSl < 2U) &&
                                             ((t + 1U < numTiles) || (numTiles == 1U && kvSl == 0U));
                        if (hasNext || doG1Pre) {
                            const uint64_t pHead = hasNext ? kvHeadBase :
                                                             (static_cast<uint64_t>(gIdx + 1U) * groupKvStride);
                            const uint32_t pTile = hasNext ? (t + kKvBanks) : kvSl;
                            SetFlagImm<HardEvent::MTE1_MTE2>(static_cast<uint32_t>(kEv));
                            WaitFlagImm<HardEvent::MTE1_MTE2>(static_cast<uint32_t>(kEv));
                            PrefetchKvBankGather2(curKBank, kGm, pHead, kvRuns, tileRunOffsets, pTile, live, kEv);
                            if (doG1Pre) {
                                g1KPre[kvSl] = true;
                            }
                        }
                    }
                }

                if (t == 0U && sub == 0U) {
                    WaitFlagImm<HardEvent::MTE1_M>(static_cast<uint32_t>(EVENT_ID7));
                }
                WaitFlagImm<HardEvent::MTE1_M>(static_cast<uint32_t>(mEv));
                mad(reinterpret_cast<__cc__ half*>(curSL0C[sub * kBM * kSubK].GetPhyAddr()),
                    reinterpret_cast<__ca__ half*>(qL0A.GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(curBL0.GetPhyAddr()), 0, kBM, kHeadDim, kSubK, 0, false, false,
                    true);
                SetFlagImm<HardEvent::M_MTE1>(static_cast<uint32_t>(mEv));
                if (hasNextGroup && t + 1U == numTiles && sub + 1U == kSubTiles) {
                    SetFlagImm<HardEvent::M_MTE1>(static_cast<uint32_t>(EVENT_ID5));
                    qL0ABusyM = true;
                }
                l0Used[l0Slot] = true;
                ++l0Step;
            }
            SetFlagImm<HardEvent::M_FIX>(static_cast<uint32_t>(sC1Ev));
            WaitFlagImm<HardEvent::M_FIX>(static_cast<uint32_t>(sC1Ev));
            if (sC1Used[sl]) {
                WaitFlagImm<HardEvent::MTE1_FIX>(static_cast<uint32_t>(sC1Ev));
                sC1Used[sl] = false;
            }
            Fixpipe<half, half, CFG_NZ>(curSC1, curSL0C, fixS);
            SetFlagImm<HardEvent::FIX_M>(static_cast<uint32_t>(sC1Ev));
            sL0CUsed[sl] = true;
            SetFlagImm<HardEvent::FIX_MTE1>(static_cast<uint32_t>(sC1Ev));
        };

        auto runSoftmaxPack = [&](uint32_t t, uint32_t isFirst) __aicore__ {
            const uint32_t sl = t & 1U;
            const event_t sC1Ev = (sl == 0U) ? EVENT_ID0 : EVENT_ID1;
            const event_t pEv = (sl == 0U) ? EVENT_ID4 : EVENT_ID5;
            auto curSC1A1 = (sl == 0U) ? sC1AsA1_0 : sC1AsA1_1;
            auto curPL1 = (sl == 0U) ? pL1_0 : pL1_1;

            WaitFlagImm<HardEvent::FIX_MTE1>(static_cast<uint32_t>(sC1Ev));
            if (workBusyMTE3) {
                WaitFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID6));
                workBusyMTE3 = false;
            }
            if (workBusyV) {
                WaitFlagImm<HardEvent::V_MTE1>(static_cast<uint32_t>(EVENT_ID6));
                workBusyV = false;
            }
            DataCopy(workUb, curSC1A1, kBM * kBK);
            SetFlagImm<HardEvent::MTE1_FIX>(static_cast<uint32_t>(sC1Ev));
            sC1Used[sl] = true;
            SetFlagImm<HardEvent::MTE1_V>(static_cast<uint32_t>(EVENT_ID6));
            WaitFlagImm<HardEvent::MTE1_V>(static_cast<uint32_t>(EVENT_ID6));

            if (tileAllFull[t] != 0U) {
                VF_CALL<OnlineSoftmaxTile256V15NzVF<0U>>(reinterpret_cast<__ubuf__ half*>(workUb.GetPhyAddr()),
                                                         tilePoolMask16Ptr, mScalePtr, sl, isFirst);
            } else if (t >= firstTailTi) {
                __ubuf__ uint16_t* tailMask = (t == firstTailTi) ? tailKeyMask16Ptr0 : tailKeyMask16Ptr1;
                VF_CALL<OnlineSoftmaxTile256V15NzVF<2U>>(reinterpret_cast<__ubuf__ half*>(workUb.GetPhyAddr()),
                                                         tailMask, mScalePtr, sl, isFirst);
            } else {
                VF_CALL<OnlineSoftmaxTile256V15NzVF<1U>>(reinterpret_cast<__ubuf__ half*>(workUb.GetPhyAddr()),
                                                         tilePoolMask16Ptr + (t & ~1U) * kPoolsPerTile, mScalePtr, sl,
                                                         isFirst);
            }
            if (isFirst == 0U) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID5);
            }

            SetFlagImm<HardEvent::V_MTE3>(static_cast<uint32_t>(EVENT_ID6));
            WaitFlagImm<HardEvent::V_MTE3>(static_cast<uint32_t>(EVENT_ID6));
            if (pL1Used[sl]) {
                WaitFlagImm<HardEvent::MTE1_MTE3>(static_cast<uint32_t>(pEv));
                pL1Used[sl] = false;
            }
            // 1-shot linear 32 KiB NZ copy (ZERO slow UB->L1 Nd2Nz!)
            DataCopy(curPL1, workUb, kBM * kBK);
            SetFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(pEv));
            SetFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID6));
            workBusyMTE3 = true;
        };

        auto flushPvL0CToC1 = [&]() __aicore__ {
            SetFlagImm<HardEvent::M_FIX>(static_cast<uint32_t>(EVENT_ID2));
            WaitFlagImm<HardEvent::M_FIX>(static_cast<uint32_t>(EVENT_ID2));
            if (pvC1Used) {
                WaitFlagImm<HardEvent::MTE1_FIX>(static_cast<uint32_t>(EVENT_ID2));
                pvC1Used = false;
            }
            Fixpipe<half, half, kRowMajor>(pvC1, pvL0C, fixPv);
            SetFlagImm<HardEvent::FIX_M>(static_cast<uint32_t>(EVENT_ID2));
            pvL0CUsed = true;
            SetFlagImm<HardEvent::FIX_MTE1>(static_cast<uint32_t>(EVENT_ID2));
        };

        auto runPvCheckSkip = [&](uint32_t gIdx, uint32_t t, bool isFirstTile, bool forceFlush,
                                  bool& didRescaleOut) __aicore__ {
            const uint64_t kvHeadBase = static_cast<uint64_t>(gIdx) * groupKvStride;
            const bool hasNextGroup = (gIdx + 1U < kvEnd);
            const uint32_t sl = t & 1U;
            const uint32_t kvSl = t % kKvBanks;
            const event_t vEv = static_cast<event_t>(EVENT_ID3 + kvSl);
            const event_t pEv = (sl == 0U) ? EVENT_ID4 : EVENT_ID5;
            auto curVBank = l1KvAll[(kKvBanks + kvSl) * kBankElems];
            auto curPL1 = (sl == 0U) ? pL1_0 : pL1_1;

            bool doRescale = false;
            WaitFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(pEv));
            WaitFlagImm<HardEvent::MTE2_MTE1>(static_cast<uint32_t>(vEv));
            // Preload sub=0 BEFORE wait_flag(V, S, 5) so MTE1(sub=0) overlaps Softmax tail!
            {
                const uint32_t s0 = l0Step & 1U;
                const event_t e0 = (s0 == 0U) ? EVENT_ID3 : EVENT_ID4;
                if (l0Used[s0]) {
                    WaitFlagImm<HardEvent::M_MTE1>(static_cast<uint32_t>(e0));
                    l0Used[s0] = false;
                }
                LoadApSubFromL1((s0 == 0U) ? pL0A_0 : pL0A_1, curPL1, 0U);
                LoadBvSubFromL1((s0 == 0U) ? bL0_0 : bL0_1, curVBank, 0U);
                SetFlagImm<HardEvent::MTE1_M>(static_cast<uint32_t>(e0));
            }
            if (!isFirstTile) {
                wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
                doRescale = forceFlush || (doRescalePtr[sl * 8U] > 0.5f);
                if (doRescale) {
                    flushPvL0CToC1();
                }
            }
            if (pvL0CUsed) {
                WaitFlagImm<HardEvent::FIX_M>(static_cast<uint32_t>(EVENT_ID2));
                pvL0CUsed = false;
            }
            for (uint32_t sub = 0U; sub < kSubTiles; ++sub) {
                const uint32_t l0Slot = l0Step & 1U;
                const event_t mEv = (l0Slot == 0U) ? EVENT_ID3 : EVENT_ID4;
                auto curPL0A = (l0Slot == 0U) ? pL0A_0 : pL0A_1;
                auto curBL0 = (l0Slot == 0U) ? bL0_0 : bL0_1;

                if (sub + 1U < kSubTiles) {
                    const uint32_t nSlot = 1U - l0Slot;
                    const event_t nEv = (nSlot == 0U) ? EVENT_ID3 : EVENT_ID4;
                    if (l0Used[nSlot]) {
                        WaitFlagImm<HardEvent::M_MTE1>(static_cast<uint32_t>(nEv));
                        l0Used[nSlot] = false;
                    }
                    LoadApSubFromL1((nSlot == 0U) ? pL0A_0 : pL0A_1, curPL1, sub + 1U);
                    LoadBvSubFromL1((nSlot == 0U) ? bL0_0 : bL0_1, curVBank, sub + 1U);
                    SetFlagImm<HardEvent::MTE1_M>(static_cast<uint32_t>(nEv));
                    if (sub + 2U == kSubTiles) {
                        SetFlagImm<HardEvent::MTE1_MTE3>(static_cast<uint32_t>(pEv));
                        pL1Used[sl] = true;
                        const bool hasNext = (t + kKvBanks < numTiles);
                        const bool doG1Pre = (!hasNext) && hasNextGroup && (kvSl == 0U) && (t + 1U < numTiles);
                        if (hasNext || doG1Pre) {
                            const uint64_t pHead = hasNext ? kvHeadBase :
                                                             (static_cast<uint64_t>(gIdx + 1U) * groupKvStride);
                            const uint32_t pTile = hasNext ? (t + kKvBanks) : 0U;
                            SetFlagImm<HardEvent::MTE1_MTE2>(static_cast<uint32_t>(vEv));
                            WaitFlagImm<HardEvent::MTE1_MTE2>(static_cast<uint32_t>(vEv));
                            PrefetchKvBankGather2(curVBank, vGm, pHead, kvRuns, tileRunOffsets, pTile, live, vEv);
                            if (doG1Pre) {
                                g1VPre = true;
                            }
                        }
                    }
                }

                WaitFlagImm<HardEvent::MTE1_M>(static_cast<uint32_t>(mEv));
                mad(reinterpret_cast<__cc__ half*>(pvL0C.GetPhyAddr()),
                    reinterpret_cast<__ca__ half*>(curPL0A.GetPhyAddr()),
                    reinterpret_cast<__cb__ half*>(curBL0.GetPhyAddr()), 0, kBM, kSubK, kHeadDim, 0, false, false,
                    (isFirstTile || doRescale) && (sub == 0U));
                SetFlagImm<HardEvent::M_MTE1>(static_cast<uint32_t>(mEv));
                l0Used[l0Slot] = true;
                ++l0Step;
            }
            didRescaleOut = doRescale;
        };

        auto runFlushAccum = [&](uint32_t t, uint32_t isFirstFlush) __aicore__ {
            const uint32_t sl = t & 1U;
            __ubuf__ float* curAlpha = (sl == 0U) ? alphaPtr0 : alphaPtr1;
            if (workBusyMTE3) {
                WaitFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID6));
                workBusyMTE3 = false;
            }
            if (workBusyV) {
                WaitFlagImm<HardEvent::V_MTE1>(static_cast<uint32_t>(EVENT_ID6));
                workBusyV = false;
            }
            WaitFlagImm<HardEvent::FIX_MTE1>(static_cast<uint32_t>(EVENT_ID2));
            DataCopy(workUb, pvC1AsA1, kBM * kHeadDim);
            SetFlagImm<HardEvent::MTE1_FIX>(static_cast<uint32_t>(EVENT_ID2));
            pvC1Used = true;
            SetFlagImm<HardEvent::MTE1_V>(static_cast<uint32_t>(EVENT_ID6));
            WaitFlagImm<HardEvent::MTE1_V>(static_cast<uint32_t>(EVENT_ID6));
            VF_CALL<FlushAccumOutputTileVF>(reinterpret_cast<__ubuf__ float*>(oAccUb.GetPhyAddr()),
                                            reinterpret_cast<__ubuf__ half*>(workUb.GetPhyAddr()), curAlpha,
                                            isFirstFlush);
            SetFlagImm<HardEvent::V_MTE1>(static_cast<uint32_t>(EVENT_ID6));
            workBusyV = true;
        };

        bool qk0PreIssued = false;
#pragma unroll 1
        for (uint32_t g = kvStart; g < kvEnd; ++g) {
            const bool hasNextGroup = (g + 1U < kvEnd);
            if (!qk0PreIssued) {
                loadQToL0A(g);
                runQk(g, 0U);
            } else {
                qk0PreIssued = false;
            }

            VF_CALL<InitOnlineMetaVF>(mScalePtr, lAccPtr, lPendPtr);
            PipeBarrier<PIPE_V>();

            uint32_t hasFlushed = 0U;
            uint32_t pendingTiles = 0U;

            // Prologue: Softmax[0] (isFirst=1, no V_S) overlapped with QK[1]!
            runSoftmaxPack(0U, 1U);
            if (numTiles > 1U) {
                runQk(g, 1U);
            }

            // 1-Step Deferred CV-Overlap Loop with bounded skip-scale!
#pragma unroll 1
            for (uint32_t ti = 0U; ti < numTiles; ++ti) {
                const bool isLast = (ti + 1U == numTiles);
                const bool forceFlush = (pendingTiles >= kMaxPendingTiles);
                bool didRescale = false;
                runPvCheckSkip(g, ti, /*isFirstTile=*/(ti == 0U), forceFlush, didRescale);
                if (didRescale) {
                    runFlushAccum(ti, /*isFirstFlush=*/(hasFlushed == 0U) ? 1U : 0U);
                    hasFlushed = 1U;
                    pendingTiles = 1U;
                } else {
                    ++pendingTiles;
                }
                if (isLast) {
                    flushPvL0CToC1();
                }
                if (ti + 1U < numTiles) {
                    runSoftmaxPack(ti + 1U, 0U);
                }
                if (ti + 2U < numTiles) {
                    runQk(g, ti + 2U);
                }
            }

            // Inter-group overlap: load g+1 Q + prime remaining K/V banks while g's final pvC1 finishes!
            if (hasNextGroup) {
                loadQToL0A(g + 1U);
            }

            // Fused FinalizeOutput: absorbs final pvC1 directly and writes outGm!
            if (workBusyMTE3) {
                WaitFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID6));
                workBusyMTE3 = false;
            }
            if (workBusyV) {
                WaitFlagImm<HardEvent::V_MTE1>(static_cast<uint32_t>(EVENT_ID6));
                workBusyV = false;
            }
            WaitFlagImm<HardEvent::FIX_MTE1>(static_cast<uint32_t>(EVENT_ID2));
            DataCopy(workUb, pvC1AsA1, kBM * kHeadDim);
            SetFlagImm<HardEvent::MTE1_FIX>(static_cast<uint32_t>(EVENT_ID2));
            pvC1Used = true;
            SetFlagImm<HardEvent::MTE1_V>(static_cast<uint32_t>(EVENT_ID6));
            WaitFlagImm<HardEvent::MTE1_V>(static_cast<uint32_t>(EVENT_ID6));

            VF_CALL<FinalizeOutputFusedVF>(reinterpret_cast<__ubuf__ float*>(oAccUb.GetPhyAddr()), lAccPtr,
                                           reinterpret_cast<__ubuf__ half*>(workUb.GetPhyAddr()), hasFlushed);
            SetFlagImm<HardEvent::V_MTE2>(static_cast<uint32_t>(EVENT_ID7));
            WaitFlagImm<HardEvent::V_MTE2>(static_cast<uint32_t>(EVENT_ID7));
            SetFlagImm<HardEvent::V_MTE3>(static_cast<uint32_t>(EVENT_ID7));
            WaitFlagImm<HardEvent::V_MTE3>(static_cast<uint32_t>(EVENT_ID7));

            StoreQTileOut(outGm, workUb, g, t0, tileToks, m, tokenMajor);
            SetFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID6));
            workBusyMTE3 = true;

            if (hasNextGroup) {
                runQk(g + 1U, 0U);
                qk0PreIssued = true;
            }
        }

        // Drain all cross-group pending flags cleanly once per Q-tile (ZERO dangling events!).
        if (l0Used[0])
            WaitFlagImm<HardEvent::M_MTE1>(static_cast<uint32_t>(EVENT_ID3));
        if (l0Used[1])
            WaitFlagImm<HardEvent::M_MTE1>(static_cast<uint32_t>(EVENT_ID4));
        if (qL0ABusyM)
            WaitFlagImm<HardEvent::M_MTE1>(static_cast<uint32_t>(EVENT_ID5));
        if (sL0CUsed[0])
            WaitFlagImm<HardEvent::FIX_M>(static_cast<uint32_t>(EVENT_ID0));
        if (sL0CUsed[1])
            WaitFlagImm<HardEvent::FIX_M>(static_cast<uint32_t>(EVENT_ID1));
        if (pvL0CUsed)
            WaitFlagImm<HardEvent::FIX_M>(static_cast<uint32_t>(EVENT_ID2));
        if (sC1Used[0])
            WaitFlagImm<HardEvent::MTE1_FIX>(static_cast<uint32_t>(EVENT_ID0));
        if (sC1Used[1])
            WaitFlagImm<HardEvent::MTE1_FIX>(static_cast<uint32_t>(EVENT_ID1));
        if (pvC1Used)
            WaitFlagImm<HardEvent::MTE1_FIX>(static_cast<uint32_t>(EVENT_ID2));
        if (pL1Used[0])
            WaitFlagImm<HardEvent::MTE1_MTE3>(static_cast<uint32_t>(EVENT_ID4));
        if (pL1Used[1])
            WaitFlagImm<HardEvent::MTE1_MTE3>(static_cast<uint32_t>(EVENT_ID5));
        // Keep last group's outGm MTE3 in flight across Q-tile boundary (workUb is disjoint from ubOBuf & ubUnionBuf!)
        if (workBusyMTE3) {
            if (t0 + kQTileToks < bq) {
                prevOutBusyMTE3 = true;
            } else {
                WaitFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID6));
                SetFlagImm<HardEvent::MTE3_MTE2>(static_cast<uint32_t>(EVENT_ID7));
                SetFlagImm<HardEvent::MTE3_V>(static_cast<uint32_t>(EVENT_ID7));
                WaitFlagImm<HardEvent::MTE3_MTE2>(static_cast<uint32_t>(EVENT_ID7));
                WaitFlagImm<HardEvent::MTE3_V>(static_cast<uint32_t>(EVENT_ID7));
            }
        }
        if (workBusyV) {
            WaitFlagImm<HardEvent::V_MTE1>(static_cast<uint32_t>(EVENT_ID6));
            SetFlagImm<HardEvent::V_MTE2>(static_cast<uint32_t>(EVENT_ID7));
            WaitFlagImm<HardEvent::V_MTE2>(static_cast<uint32_t>(EVENT_ID7));
        }
        SetFlagImm<HardEvent::MTE1_MTE2>(static_cast<uint32_t>(EVENT_ID7));
        WaitFlagImm<HardEvent::MTE1_MTE2>(static_cast<uint32_t>(EVENT_ID7));
    }

    if (prevOutBusyMTE3) {
        WaitFlagImm<HardEvent::MTE3_MTE1>(static_cast<uint32_t>(EVENT_ID6));
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
}
} // namespace FirstPanel
