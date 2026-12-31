// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * QsaSparseAttnPrefillLocalLM (256K K8/V8 Block-Union Sparse FlashAttention-2, R3-V1 Q_BLOCK=64 N_TILE=128):
 * - prefix == 0: Dispatches to HEAD's FirstPanel::Run (unmodified).
 * - prefix > 0 (8K -> 16K -> 48K -> 128K -> 256K):
 *   * Evolves silicon-proven V6.2 (2,804.4 ms @ P8K,P8K) to crush Vec=67.3% / S=60.2% / Wall-Vec=91.7 ms/L:
 *     1. Zero-VGATHER Hot Path via Native dav-l300 DIST_BLK + DIST_E2B_B16: loads kScale, vScale, and tileBits16
 *        directly via 1-cycle 32B block broadcast (DIST_BLK), deleting 16x Reg::Gather/tile in PrepareTile &
 *        8x Reg::Gather/sub in FoldQk<!AllValid>, skipping BuildTileBitsVF when all subs are AllValid, freeing 6 KiB
 *        UB (118 KiB <= 128 KiB), and replacing 4x Interleave/pair in FoldQk & OnlineSoftmax with DIST_E2B_B16!
 *     2. 4-Way Interleaved Exp OnlineSoftmax (12 live VREGs, 0-ULP exact sum0_0/sum0_1 order), Mul-interleaved
 *        FoldQk<true>, and elimination of redundant inactive-token mActTok masking in both FoldQk & OnlineSoftmax.
 *     3. Phase-A-Overlapped V Dequant (c=0,1 + loadPSub(0) hidden behind OnlineSoftmax(last), pL1[last] hidden
 *        behind mad(PV(0))), cutting V-dequant non-Vec critical path in half!
 *     4. Compact Struct-Arg noinline RunFlushSubDirect (eliminating 2x inlined stack spills + 4-pair 0xFF fast path
 *        + split 3-arg FlushChunk16AccumVF), 4x-unrolled PrepareTile64, and ZZ contiguous-pair qL1 (QueryEncodePanel
 *        named-VF in-register int8 encoders + Nd2Nz -> 3x fewer srcStride=1 load_cbuf_to_ca in LaunchQkCube!).
 *   * Kirin X90 (dav-l300) redlines: L1 = 1016 KiB <= 1024 KiB, L0A = 64 KiB, L0B = 64 KiB, L0C = 128 KiB,
 *     UB = 118.0 KiB <= 128 KiB, M_MTE1 uses EVENT_ID3..5 ONLY, raw immediate set_flag/wait_flag, 0 B workspace.
 */
#include <cce_aicore_intrinsics.h>
#include "kernel_operator.h"
#include "qwen4_qk_query_encode_panel.h"
#include "qwen4_fold_k8_half_context128_k_tiling.h"
#include "qwen4_runtime_kv_length.h"
#include "qwen4_qsa_prefill_contract.h"
#include "qwen4_qsa_first_panel.h"

namespace {
using namespace AscendC;
namespace Reg = AscendC::Reg;

constexpr uint32_t GQA = 8U;
constexpr uint32_t Q_BLOCK = 64U;
constexpr uint32_t Q_HALF = 32U;
constexpr uint32_t Q_SUB = 8U;
constexpr uint32_t NUM_SUB = Q_BLOCK / Q_SUB;     // 8 (subs 0..3 = half0, subs 4..7 = half1)
constexpr uint32_t NUM_SUB_HALF = Q_HALF / Q_SUB; // 4
constexpr uint32_t M_SUB = Q_SUB * GQA;           // 64
constexpr uint32_t KV_GROUPS = 32U;
constexpr uint32_t GROUP_TOKENS = 4U;
constexpr uint32_t N_TILE = KV_GROUPS * GROUP_TOKENS;        // 128
constexpr uint32_t DIM = qwen4_qk::kWidth;                   // 256
constexpr uint32_t MAX_CAPACITY = qwen4_qk::kMaxCapacity;    // 262144
constexpr uint32_t MAX_GROUPS = MAX_CAPACITY / GROUP_TOKENS; // 65536
constexpr uint32_t TOPK_POOLS = qwen4_qsa::kGroupBudget;     // 512
constexpr uint32_t SLAB_UNION = 1024U;                       // 1024 groups = 4096 keys = 32 tiles per slab
constexpr uint32_t L1_UNION_CAP64 = 4096U;                   // 64*64 groups (40.0 KiB L1, 512B aligned!)
constexpr uint32_t L1_UNION_RAW_CAP64 = 3968U;               // <=3968 raw + <=105 bucket alignment pad <= 4096!
constexpr uint32_t SUB_CHUNK_G = 2048U;                // 2048-group sub-window (<= 3968 -> always fits >= 1 chunk!)
constexpr uint32_t COMPACT_CHUNK = L1_UNION_RAW_CAP64; // 3968-slot single-pass compact scatter (4 planes = 31 KiB UB)
static_assert((COMPACT_CHUNK % 128U) == 0U, "COMPACT_CHUNK must be 128-u16 (256B) aligned");
constexpr uint32_t MAX_MERGED_UNION = Q_HALF * (TOPK_POOLS + 1U); // 16416 (for legacy DT_INT32 bitmask path)
constexpr uint32_t MAX_MERGED_ALIGNED = 16448U;                   // aligned to 64 (aliased in upper oAccL1!)
constexpr uint32_t WIN_GROUPS = 8192U; // 8192 groups/window (max Scatter/Gather off 16382B < 32768B!)
constexpr uint32_t MAX_WINDOWS = MAX_GROUPS / WIN_GROUPS; // 8 (covers up to 256K cleanly!)
constexpr uint32_t SCALE_WIN_GROUPS = 2048U;              // 2048 groups = 8192 f32 = 32 KiB (<32768B Gather range!)
constexpr uint32_t SCALE_WIN_KEYS = SCALE_WIN_GROUPS * GROUP_TOKENS; // 8192 keys/window
constexpr uint32_t QSA_FRAC = 16U;
constexpr uint32_t K_TILE_BYTES = N_TILE * DIM;     // 32 KiB (INT8)
constexpr uint32_t V_TILE_BYTES = N_TILE * DIM;     // 32 KiB (INT8)
constexpr uint32_t V_TILE_ELEMS = N_TILE * DIM;     // 32K half = 64 KiB
constexpr uint32_t QK_PLANE_ELEMS = M_SUB * N_TILE; // 8192 (16 KiB FP16)
constexpr float K_NEG_INF = -1.0e30f;
constexpr float K_VALID_MAX_THRES = -0.5e30f;
constexpr float V_SCALE_BOOST = 16.0f;
constexpr float INV_V_SCALE_BOOST = 0.0625f;
// Kirin X90 (dav-l300) direct L0C->UB Fixpipe conversion control modes:
//   QK: NZ output (nz2ndEn=0) + scalar DEQF16 (QUANT_PRE = 0x39800000 = 2^-12)
//   PV: ROW_MAJOR output (nz2ndEn=0x800) + NoQuant (FP16 -> FP16)
constexpr uint64_t kQkDeqF16NzMode = (static_cast<uint64_t>(QuantMode_t::DEQF16) << 2U);
constexpr uint64_t kPvNoQuantNdMode = static_cast<uint64_t>(0x800U) |
                                      (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2U);

constexpr Reg::CastTrait K_H2F{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                               RoundMode::CAST_NONE};
constexpr Reg::CastTrait K_F2H{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                               RoundMode::CAST_RINT};
constexpr Reg::CastTrait K_H2F_EVEN{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                    RoundMode::UNKNOWN};
constexpr Reg::CastTrait K_H2F_ODD{Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                   RoundMode::UNKNOWN};
constexpr Reg::CastTrait K_F2H_ODD{Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                   RoundMode::CAST_RINT};

struct SubTileInfo {
    uint8_t sub;      // 0..3
    uint8_t tokMask;  // 8-bit active token mask for this sub-block
    uint8_t pairMask; // 4-bit active 2-token pair mask (bit p = tokens 2p, 2p+1)
    uint8_t nPairs;   // 1..4 (mEff = nPairs * 16)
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

template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1, event_t E2>
__aicore__ inline void SetFlag3(uint32_t sel)
{
    if (sel == 0U) {
        set_flag(Src, Dst, E0);
    } else if (sel == 1U) {
        set_flag(Src, Dst, E1);
    } else {
        set_flag(Src, Dst, E2);
    }
}

template <pipe_t Src, pipe_t Dst, event_t E0, event_t E1, event_t E2>
__aicore__ inline void WaitFlag3(uint32_t sel)
{
    if (sel == 0U) {
        wait_flag(Src, Dst, E0);
    } else if (sel == 1U) {
        wait_flag(Src, Dst, E1);
    } else {
        wait_flag(Src, Dst, E2);
    }
}

template <HardEvent Ev>
__aicore__ inline void Fence()
{
    if constexpr (Ev == HardEvent::MTE2_V) {
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    } else if constexpr (Ev == HardEvent::V_MTE2) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    } else if constexpr (Ev == HardEvent::MTE2_MTE1) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    } else if constexpr (Ev == HardEvent::MTE1_MTE2) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    } else if constexpr (Ev == HardEvent::MTE1_V) {
        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
    } else if constexpr (Ev == HardEvent::V_MTE1) {
        set_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
    } else if constexpr (Ev == HardEvent::V_MTE3) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    } else if constexpr (Ev == HardEvent::MTE3_V) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    } else if constexpr (Ev == HardEvent::MTE1_MTE3) {
        set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID0);
    } else if constexpr (Ev == HardEvent::MTE3_MTE1) {
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
    } else if constexpr (Ev == HardEvent::MTE3_MTE2) {
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    } else if constexpr (Ev == HardEvent::MTE2_MTE3) {
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    }
}

template <typename T>
__aicore__ inline __ubuf__ T* UbPtr(const LocalTensor<T>& t)
{
    return reinterpret_cast<__ubuf__ T*>(t.GetPhyAddr());
}

template <typename T>
__aicore__ inline __cbuf__ T* CbufPtr(const LocalTensor<T>& t)
{
    return reinterpret_cast<__cbuf__ T*>(t.GetPhyAddr());
}

template <typename T>
__aicore__ inline __gm__ uint8_t* GmBytePtr(const GlobalTensor<T>& t)
{
    return reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ T*>(t.GetPhyAddr()));
}

__simd_vf__ inline void ZeroHalf256VF(__ubuf__ half* dst)
{
    auto allH = Reg::CreateMask<half>();
    Reg::RegTensor<half> zH;
    Reg::Duplicate(zH, static_cast<half>(0.0f), allH);
    Reg::StoreAlign(dst, zH, allH);
    Reg::StoreAlign(dst + 128U, zH, allH);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ZeroHalf32x256VF(__ubuf__ half* dst)
{
    auto allH = Reg::CreateMask<half>();
    Reg::RegTensor<half> zH;
    Reg::Duplicate(zH, static_cast<half>(0.0f), allH);
    for (uint32_t off = 0U; off < 32U * DIM; off += 128U) {
        Reg::StoreAlign(dst + off, zH, allH);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ZeroFloat8x256VF(__ubuf__ float* dst)
{
    auto allF = Reg::CreateMask<float>();
    Reg::RegTensor<float> zF;
    Reg::Duplicate(zF, 0.0f, allF);
    for (uint32_t off = 0U; off < 8U * DIM; off += 64U) {
        Reg::StoreAlign(dst + off, zF, allF);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ScaleQScale64VF(__ubuf__ float* scPtr)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> v;
    Reg::LoadAlign(v, scPtr);
    Reg::Muls(v, v, V_SCALE_BOOST, all);
    Reg::StoreAlign(scPtr, v, all);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// 5-stage 32x32 bit-matrix transpose in UB (for legacy DT_INT32 bitmask path with Q_BLOCK=32).
__aicore__ inline void TransposeBitMatrix32x32(__ubuf__ uint32_t* a)
{
    for (uint32_t k = 0U; k < 16U; ++k) {
        const uint32_t x = a[k];
        const uint32_t y = a[k + 16U];
        const uint32_t t = ((x >> 16U) ^ y) & 0x0000FFFFU;
        a[k + 16U] = y ^ t;
        a[k] = x ^ (t << 16U);
    }
    for (uint32_t i = 0U; i < 32U; i += 16U) {
        for (uint32_t k = 0U; k < 8U; ++k) {
            const uint32_t x = a[i + k];
            const uint32_t y = a[i + k + 8U];
            const uint32_t t = ((x >> 8U) ^ y) & 0x00FF00FFU;
            a[i + k + 8U] = y ^ t;
            a[i + k] = x ^ (t << 8U);
        }
    }
    for (uint32_t i = 0U; i < 32U; i += 8U) {
        for (uint32_t k = 0U; k < 4U; ++k) {
            const uint32_t x = a[i + k];
            const uint32_t y = a[i + k + 4U];
            const uint32_t t = ((x >> 4U) ^ y) & 0x0F0F0F0FU;
            a[i + k + 4U] = y ^ t;
            a[i + k] = x ^ (t << 4U);
        }
    }
    for (uint32_t i = 0U; i < 32U; i += 4U) {
        for (uint32_t k = 0U; k < 2U; ++k) {
            const uint32_t x = a[i + k];
            const uint32_t y = a[i + k + 2U];
            const uint32_t t = ((x >> 2U) ^ y) & 0x33333333U;
            a[i + k + 2U] = y ^ t;
            a[i + k] = x ^ (t << 2U);
        }
    }
    for (uint32_t i = 0U; i < 32U; i += 2U) {
        const uint32_t x = a[i];
        const uint32_t y = a[i + 1U];
        const uint32_t t = ((x >> 1U) ^ y) & 0x55555555U;
        a[i + 1U] = y ^ t;
        a[i] = x ^ (t << 1U);
    }
}

// Phase 1: Silicon-safe WIN_GROUPS=8192 single-pass 128-lane union presence mark for up to 64 rows.
// ZERO same-address intra-instruction VSCATTER collisions (all valid IDs per row are unique; max offset 16382B <
// 32768B!).
__simd_vf__ inline void MarkWindowPresenceVF(__ubuf__ uint16_t* ids16, __ubuf__ uint16_t* present16, uint32_t qMinPos,
                                             uint32_t validQ, uint32_t wIdxScalar, uint32_t scanLen)
{
    auto all16 = Reg::CreateMask<uint16_t>();
    auto all32 = Reg::CreateMask<uint32_t>();
    Reg::RegTensor<uint16_t> zero16, ffff16, mark16, localMask16;
    Reg::Duplicate(zero16, static_cast<uint16_t>(0U), all16);
    Reg::Duplicate(ffff16, static_cast<uint16_t>(0xFFFFU), all16);
    Reg::Duplicate(mark16, static_cast<uint16_t>(0xFFFEU), all16);
    Reg::Duplicate(localMask16, static_cast<uint16_t>(WIN_GROUPS - 1U), all16);
    for (uint32_t p = 0U; p < scanLen; p += 128U) {
        Reg::StoreAlign(present16 + p, ffff16, all16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::RegTensor<uint32_t> wTargetV32;
    const uint32_t w16u = wIdxScalar & 0xFFFFU;
    Reg::Duplicate(wTargetV32, w16u | (w16u << 16U), all32);
    auto& wTargetV = reinterpret_cast<Reg::RegTensor<uint16_t>&>(wTargetV32);

    for (uint32_t r = 0U; r < validQ; ++r) {
        const uint32_t qPos = qMinPos + r;
        const uint32_t comp32 = (qPos + 1U) >> 2U;
        if (comp32 == 0U) {
            continue;
        }
        const uint32_t compM1 = (comp32 >= 65535U) ? 65534U : (comp32 - 1U);
        Reg::RegTensor<uint32_t> compV32;
        Reg::Duplicate(compV32, compM1 | (compM1 << 16U), all32);
        auto& compV = reinterpret_cast<Reg::RegTensor<uint16_t>&>(compV32);

        __ubuf__ uint16_t* row = ids16 + r * TOPK_POOLS;
        for (uint32_t j = 0U; j < TOPK_POOLS; j += 128U) {
            Reg::RegTensor<uint16_t> pid, wCur, localIdx, safeIdx;
            Reg::MaskReg mValid, mWin, mKeep;
            Reg::LoadAlign(pid, row + j);
            Reg::Compare<uint16_t, CMPMODE::LE>(mValid, pid, compV, all16);
            Reg::ShiftRights(wCur, pid, static_cast<int16_t>(13), all16);
            Reg::Compare<uint16_t, CMPMODE::EQ>(mWin, wCur, wTargetV, all16);
            Reg::And(mKeep, mValid, mWin, all16);
            Reg::And(localIdx, pid, localMask16, all16);
            Reg::Select(safeIdx, localIdx, zero16, mKeep);
            Reg::Scatter(present16, mark16, safeIdx, mKeep);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Phase 2a: Hardware vsqz extraction of active global GIDs from a <=2048-group sub-chunk of present16.
// Leaves SPR_AR == nChunk * sizeof(uint16_t).
__simd_vf__ inline void ExtractChunkGidsVF(__ubuf__ uint16_t* presentChunk, __ubuf__ uint16_t* outGids, uint32_t gBase,
                                           uint32_t cLen)
{
    auto all16 = Reg::CreateMask<uint16_t>();
    const uint32_t scanC = (cLen + 127U) & ~127U;
    const uint16_t cLen16 = static_cast<uint16_t>(cLen);
    const uint16_t gBase16 = static_cast<uint16_t>(gBase);

    Reg::UnalignRegForStore uregG;
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    Reg::RegTensor<int16_t> ar16;
    Reg::Arange(ar16, static_cast<int16_t>(0));
    auto& localP = reinterpret_cast<Reg::RegTensor<uint16_t>&>(ar16);
    Reg::RegTensor<uint16_t> globalGid;
    Reg::Adds(globalGid, localP, gBase16, all16);
    for (uint32_t p = 0U; p < scanC; p += 128U) {
        Reg::RegTensor<uint16_t> val, sqzG;
        Reg::MaskReg mNz, mLt, mAct;
        Reg::LoadAlign(val, presentChunk + p);
        Reg::Compares<uint16_t, CMPMODE::NE>(mNz, val, static_cast<uint16_t>(0xFFFFU), all16);
        Reg::Compares<uint16_t, CMPMODE::LT>(mLt, localP, cLen16, all16);
        Reg::And(mAct, mNz, mLt, all16);
        Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(sqzG, globalGid, mAct);
        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(outGids, sqzG, uregG);
        Reg::Adds(localP, localP, static_cast<uint16_t>(128U), all16);
        Reg::Adds(globalGid, globalGid, static_cast<uint16_t>(128U), all16);
    }
    Reg::StoreUnAlignPost<uint16_t>(outGids, uregG);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Phase 2b: Scatter compact slot indices [slotBase .. slotBase + nChunk) into present16[gid & 8191].
// Uses bitmask AND (zero uint16_t wraparound!), strictly disjoint from uncommitted sub-chunks (still 0xFFFE).
__simd_vf__ inline void WriteSlotMapChunkVF(__ubuf__ uint16_t* present16, __ubuf__ uint16_t* winG, uint32_t slotBase,
                                            uint32_t nChunk)
{
    auto all16 = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<uint16_t> zero16, localMask16;
    Reg::Duplicate(zero16, static_cast<uint16_t>(0U), all16);
    Reg::Duplicate(localMask16, static_cast<uint16_t>(WIN_GROUPS - 1U), all16);
    Reg::RegTensor<int16_t> ar16;
    Reg::Arange(ar16, static_cast<int16_t>(0));
    auto& idx16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(ar16);
    Reg::RegTensor<uint16_t> slotV;
    Reg::Adds(slotV, idx16, static_cast<uint16_t>(slotBase), all16);
    const uint16_t nChunk16 = static_cast<uint16_t>(nChunk);
    const uint32_t scanN = (nChunk + 127U) & ~127U;

    for (uint32_t i = 0U; i < scanN; i += 128U) {
        Reg::RegTensor<uint16_t> gid, loc, safeLoc;
        Reg::MaskReg mValid;
        Reg::LoadAlign(gid, winG + i);
        Reg::Compares<uint16_t, CMPMODE::LT>(mValid, idx16, nChunk16, all16);
        Reg::And(loc, gid, localMask16, all16);
        Reg::Select(safeLoc, loc, zero16, mValid);
        Reg::Scatter(present16, slotV, safeLoc, mValid);
        Reg::Adds(idx16, idx16, static_cast<uint16_t>(128U), all16);
        Reg::Adds(slotV, slotV, static_cast<uint16_t>(128U), all16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Phase 3+4 Fused: Remaps up to 16 raw rows from ids16Half via present16 (ZERO ids16 clobber, ZERO GM reload!)
// and scatters 16-bit row masks directly into dstMask[0..scanS) using 4 compact planes (<= 3968 slots!).
// packedCfg = (validRows & 0xFF) | ((wIdx & 0xF) << 8) | ((winTotal & 0xFFFF) << 16).
__simd_vf__ inline void ScatterRemapped16VF(__ubuf__ uint16_t* ids16Half, __ubuf__ uint16_t* present16,
                                            __ubuf__ uint16_t* planesBase, __ubuf__ uint16_t* dstMask,
                                            uint32_t qBasePos, uint32_t packedCfg)
{
    const uint32_t validRows = packedCfg & 0xFFU;
    const uint32_t wIdxScalar = (packedCfg >> 8U) & 0xFU;
    const uint32_t winTotal = (packedCfg >> 16U) & 0xFFFFU;
    const uint32_t scanS = (winTotal + 127U) & ~127U;

    auto all16 = Reg::CreateMask<uint16_t>();
    auto all32 = Reg::CreateMask<uint32_t>();
    Reg::RegTensor<uint16_t> zero16, localMask16;
    Reg::Duplicate(zero16, static_cast<uint16_t>(0U), all16);
    Reg::Duplicate(localMask16, static_cast<uint16_t>(WIN_GROUPS - 1U), all16);

    for (uint32_t p = 0U; p < scanS; p += 128U) {
        Reg::StoreAlign(dstMask + p, zero16, all16);
    }
    if (validRows == 0U) {
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        return;
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    Reg::RegTensor<uint32_t> wTargetV32, winTotV32;
    Reg::Duplicate(wTargetV32, wIdxScalar | (wIdxScalar << 16U), all32);
    Reg::Duplicate(winTotV32, winTotal | (winTotal << 16U), all32);
    auto& wTargetV = reinterpret_cast<Reg::RegTensor<uint16_t>&>(wTargetV32);
    auto& winTotV = reinterpret_cast<Reg::RegTensor<uint16_t>&>(winTotV32);

    for (uint32_t b0 = 0U; b0 < validRows; b0 += 4U) {
        const uint32_t nibRows = (validRows - b0 < 4U) ? (validRows - b0) : 4U;
        for (uint32_t k = 0U; k < 4U; ++k) {
            __ubuf__ uint16_t* plane = planesBase + k * COMPACT_CHUNK;
            for (uint32_t p = 0U; p < scanS; p += 128U) {
                Reg::StoreAlign(plane + p, zero16, all16);
            }
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

        for (uint32_t k = 0U; k < nibRows; ++k) {
            const uint32_t lr = b0 + k;
            const uint32_t qPos = qBasePos + lr;
            const uint32_t comp32 = (qPos + 1U) >> 2U;
            if (comp32 == 0U) {
                continue;
            }
            const uint32_t compM1 = (comp32 >= 65535U) ? 65534U : (comp32 - 1U);
            Reg::RegTensor<uint32_t> compV32, bitV32;
            Reg::Duplicate(compV32, compM1 | (compM1 << 16U), all32);
            const uint32_t bit16 = 1U << lr;
            Reg::Duplicate(bitV32, bit16 | (bit16 << 16U), all32);
            auto& compV = reinterpret_cast<Reg::RegTensor<uint16_t>&>(compV32);
            auto& bitV = reinterpret_cast<Reg::RegTensor<uint16_t>&>(bitV32);

            __ubuf__ uint16_t* plane = planesBase + k * COMPACT_CHUNK;
            __ubuf__ uint16_t* row = ids16Half + lr * TOPK_POOLS;
            for (uint32_t j = 0U; j < TOPK_POOLS; j += 128U) {
                Reg::RegTensor<uint16_t> pid, wCur, localIdx, safeLoc, slotIdx, safeSlot;
                Reg::MaskReg mValid, mWin, mKeep, mSlotOk, mFinal;
                Reg::LoadAlign(pid, row + j);
                Reg::Compare<uint16_t, CMPMODE::LE>(mValid, pid, compV, all16);
                Reg::ShiftRights(wCur, pid, static_cast<int16_t>(13), all16);
                Reg::Compare<uint16_t, CMPMODE::EQ>(mWin, wCur, wTargetV, all16);
                Reg::And(mKeep, mValid, mWin, all16);
                Reg::And(localIdx, pid, localMask16, all16);
                Reg::Select(safeLoc, localIdx, zero16, mKeep);
                Reg::Gather<uint16_t, uint16_t, uint16_t>(slotIdx, present16, safeLoc, all16);
                Reg::Compare<uint16_t, CMPMODE::LT>(mSlotOk, slotIdx, winTotV, all16);
                Reg::And(mFinal, mKeep, mSlotOk, all16);
                Reg::Select(safeSlot, slotIdx, zero16, mFinal);
                Reg::Scatter(plane, bitV, safeSlot, mFinal);
            }
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

        __ubuf__ uint16_t* pl0 = planesBase + 0U * COMPACT_CHUNK;
        __ubuf__ uint16_t* pl1 = planesBase + 1U * COMPACT_CHUNK;
        __ubuf__ uint16_t* pl2 = planesBase + 2U * COMPACT_CHUNK;
        __ubuf__ uint16_t* pl3 = planesBase + 3U * COMPACT_CHUNK;
        for (uint32_t p = 0U; p < scanS; p += 128U) {
            Reg::RegTensor<uint16_t> acc, v0, v1, v2, v3, u01, u23, uAll;
            Reg::LoadAlign(acc, dstMask + p);
            Reg::LoadAlign(v0, pl0 + p);
            Reg::LoadAlign(v1, pl1 + p);
            Reg::LoadAlign(v2, pl2 + p);
            Reg::LoadAlign(v3, pl3 + p);
            Reg::Or(u01, v0, v1, all16);
            Reg::Or(u23, v2, v3, all16);
            Reg::Or(uAll, u01, u23, all16);
            Reg::Or(acc, acc, uAll, all16);
            Reg::StoreAlign(dstMask + p, acc, all16);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
}

// Phase 4b: Direct aligned interleave of compact poolMaskLo + poolMaskHi -> uint32_t outMasks (ZERO vsqz!).
__simd_vf__ inline void InterleaveMasks32VF(__ubuf__ uint16_t* poolMaskLo, __ubuf__ uint16_t* poolMaskHi,
                                            __ubuf__ uint32_t* outMasks, uint32_t scanS)
{
    auto all32 = Reg::CreateMask<uint32_t>();
    for (uint32_t p = 0U; p < scanS; p += 128U) {
        Reg::RegTensor<uint16_t> lo, hi, c0, c1;
        Reg::LoadAlign(lo, poolMaskLo + p);
        Reg::LoadAlign(hi, poolMaskHi + p);
        Reg::Interleave<uint16_t>(c0, c1, lo, hi);
        Reg::StoreAlign(outMasks + p, reinterpret_cast<Reg::RegTensor<uint32_t>&>(c0), all32);
        Reg::StoreAlign(outMasks + p + 64U, reinterpret_cast<Reg::RegTensor<uint32_t>&>(c1), all32);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Unified unaligned-to-aligned uint16_t shift copy in UB for both GIDs (full16) and masks (full16 * 2).
__simd_vf__ inline void ShiftCopyCarryU16VF(__ubuf__ uint16_t* dst16, __ubuf__ uint16_t* src16, uint32_t countU16)
{
    auto all16 = Reg::CreateMask<uint16_t>();
    Reg::UnalignRegForLoad uG;
    for (uint32_t i = 0U; i < countU16; i += 128U) {
        Reg::RegTensor<uint16_t> v;
        Reg::LoadUnAlignPre(uG, src16 + i);
        Reg::LoadUnAlign<uint16_t>(v, uG, src16 + i);
        Reg::StoreAlign(dst16 + i, v, all16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Silicon-safe WIN_GROUPS=8192 compact-slot streaming union builder for DT_UINT16 [parent, 512] ->
// unionGidsL1 + unionMasksLo/HiL1 (up to cap = 3968 groups per batch).
// ZERO ScanWinActive32VF, ZERO ids16 GM reloads across windows, 100% lossless Q_BLOCK=64 across 8K..256K!
__aicore__ inline uint32_t BuildUnionCompactBatch(const GlobalTensor<uint16_t>& maskGm16, LocalTensor<float>& work,
                                                  LocalTensor<uint16_t>& unionGidsL1,
                                                  LocalTensor<uint32_t>& unionMasksLoL1,
                                                  LocalTensor<uint32_t>& unionMasksHiL1, uint32_t absoluteRow,
                                                  uint32_t validQ, uint32_t prefix, uint32_t startWin,
                                                  uint32_t startCBase, uint32_t& nextWinOut, uint32_t& nextCBaseOut,
                                                  bool& doneOut)
{
    const bool hasHi = (validQ > Q_HALF);
    const uint32_t qLo = hasHi ? Q_HALF : validQ;
    const uint32_t qHi = hasHi ? (validQ - Q_HALF) : 0U;

    // UB layout (127.0 KiB <= 128 KiB, all 256B aligned, ids16 NEVER clobbered across windows!):
    //   [0..64K)     ids16T    (up to 64 * 512 u16 = 64 KiB, loaded ONCE per batch!)
    //   [64..80K)    presentT  (8192 u16 = 16 KiB, max byte offset 16382 B < 32768 B!)
    //   [80..88K)    poolLoT   (3968 u16 = 7.75 KiB) / aliased in Phase 2 by bufGT/winGT (256+2048 u16 = 4.5 KiB)
    //   [88..96K)    poolHiT   (3968 u16 = 7.75 KiB)
    //   [96..127K)   planesT   (4 * 3968 u16 = 31 KiB) / aliased in Phase 4b by bufMT/winMT (128+3968 u32 = 16 KiB)
    auto ids16T = work[0U].ReinterpretCast<uint16_t>();
    auto presentT = work[16384U].ReinterpretCast<uint16_t>();
    auto poolLoT = work[20480U].ReinterpretCast<uint16_t>();
    auto poolHiT = work[22528U].ReinterpretCast<uint16_t>();
    auto planesT = work[24576U].ReinterpretCast<uint16_t>();
    auto bufGT = work[20480U].ReinterpretCast<uint16_t>();
    auto winGT = bufGT[256U];
    auto bufMT = work[24576U].ReinterpretCast<uint32_t>();
    auto winMT = bufMT[128U];
    static_assert((256U + SUB_CHUNK_G) * sizeof(uint16_t) <= (22528U - 20480U) * sizeof(float));
    static_assert(COMPACT_CHUNK * sizeof(uint16_t) <= (22528U - 20480U) * sizeof(float));
    static_assert(COMPACT_CHUNK * sizeof(uint16_t) <= (24576U - 22528U) * sizeof(float));
    static_assert((24576U * 2U + 4U * COMPACT_CHUNK) * sizeof(uint16_t) <= 128U * 1024U);
    static_assert((24576U + 128U + COMPACT_CHUNK) * sizeof(uint32_t) <= 128U * 1024U);

    auto* ids16Ptr = UbPtr<uint16_t>(ids16T);
    auto* presentPtr = UbPtr<uint16_t>(presentT);
    auto* poolLoPtr = UbPtr<uint16_t>(poolLoT);
    auto* poolHiPtr = UbPtr<uint16_t>(poolHiT);
    auto* planesPtr = UbPtr<uint16_t>(planesT);
    auto* bufGPtr = UbPtr<uint16_t>(bufGT);
    auto* winGPtr = UbPtr<uint16_t>(winGT);
    auto* bufMPtr = UbPtr<uint32_t>(bufMT);
    auto* winMPtr = UbPtr<uint32_t>(winMT);

    // Single aligned GM->UB DMA for all validQ rows (<= 64 KiB = 2048 blocks < 4096!)
    copy_gm_to_ubuf_align(reinterpret_cast<__ubuf__ uint8_t*>(ids16Ptr),
                          GmBytePtr(maskGm16) + static_cast<uint64_t>(absoluteRow) * TOPK_POOLS * sizeof(uint16_t), 0,
                          1U, validQ * TOPK_POOLS * sizeof(uint16_t), 0U, 0U, 0U, 0U);
    Fence<HardEvent::MTE2_V>();

    const uint32_t qMinPos = prefix + absoluteRow;
    const uint32_t lastPos = qMinPos + validQ;
    const uint32_t maxGroups = (lastPos + GROUP_TOKENS - 1U) / GROUP_TOKENS;
    const uint32_t numWindows = (maxGroups + WIN_GROUPS - 1U) / WIN_GROUPS;

    const uint32_t firstTailGid = qMinPos >> 2U;
    const uint32_t lastTailGid = (qMinPos + validQ - 1U) >> 2U;

    uint32_t flushedG = 0U;
    uint32_t carryGLen = 0U;
    uint16_t carryG[16];

    uint32_t flushedM[2] = {0U, 0U};
    uint32_t carryMLen[2] = {0U, 0U};
    uint32_t carryM[2][16];

    bool hitCap = false;
    nextWinOut = numWindows;
    nextCBaseOut = 0U;

    for (uint32_t w = startWin; w < numWindows; ++w) {
        const uint32_t wBase = w * WIN_GROUPS;
        const uint32_t winLen = (maxGroups - wBase < WIN_GROUPS) ? (maxGroups - wBase) : WIN_GROUPS;
        const uint32_t scanLen = (winLen + 127U) & ~127U;
        const bool hasTailInWin = (lastTailGid >= wBase) && (firstTailGid < wBase + winLen);
        const uint32_t cInit = (w == startWin) ? startCBase : 0U;

        // Phase 1: Single-pass union presence mark across all validQ rows in window w
        VF_CALL<MarkWindowPresenceVF>(ids16Ptr, presentPtr, qMinPos, validQ, w, scanLen);
        if (hasTailInWin) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            for (uint32_t r = 0U; r < validQ; ++r) {
                const uint32_t qPos = qMinPos + r;
                const uint32_t tailGid = qPos >> 2U;
                // Also rescue group 65535 at final 256K position qPos == 262143, since uint16_t
                // 0xFFFF collides with the empty-slot sentinel rejected by MarkWindowPresenceVF.
                if ((((qPos + 1U) & (GROUP_TOKENS - 1U)) != 0U) || (tailGid >= 65535U)) {
                    if (tailGid >= wBase && tailGid < wBase + winLen) {
                        presentPtr[tailGid - wBase] = 0xFFFEU;
                    }
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
        } else {
            PipeBarrier<PIPE_V>();
        }

        // Phase 2: Squeeze sorted GIDs in 2048-group sub-chunks (<=3968 cap -> always makes forward progress!)
        uint32_t winTotal = 0U;
        for (uint32_t cBase = cInit; cBase < winLen; cBase += SUB_CHUNK_G) {
            const uint32_t cLen = (winLen - cBase < SUB_CHUNK_G) ? (winLen - cBase) : SUB_CHUNK_G;
            VF_CALL<ExtractChunkGidsVF>(presentPtr + cBase, winGPtr, wBase + cBase, cLen);
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            const uint32_t nChunk = static_cast<uint32_t>(Reg::GetSpr<SpecialPurposeReg::AR>() >> 1U);
            if (nChunk == 0U) {
                continue;
            }
            if (flushedG + carryGLen + nChunk > L1_UNION_RAW_CAP64) {
                nextWinOut = w;
                nextCBaseOut = cBase;
                hitCap = true;
                break;
            }

            VF_CALL<WriteSlotMapChunkVF>(presentPtr, winGPtr, winTotal, nChunk);
            winTotal += nChunk;

            const uint32_t combined = carryGLen + nChunk;
            const uint32_t full16 = combined & ~15U;
            const uint32_t newCarry = combined - full16;
            uint16_t nextCarryG[16];
            for (uint32_t c = 0U; c < newCarry; ++c) {
                const uint32_t idx = full16 + c;
                nextCarryG[c] = (idx < carryGLen) ? carryG[idx] : winGPtr[idx - carryGLen];
            }
            if (full16 > 0U) {
                auto* dstG = CbufPtr<uint16_t>(unionGidsL1) + flushedG;
                if (carryGLen == 0U) {
                    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                    Fence<HardEvent::MTE1_MTE3>();
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(dstG), reinterpret_cast<__ubuf__ void*>(winGPtr),
                                      0, 1U, static_cast<uint16_t>(full16 / 16U), 0U, 0U);
                    Fence<HardEvent::MTE3_V>();
                    Fence<HardEvent::MTE3_MTE1>();
                } else {
                    __ubuf__ uint16_t* prepG = winGPtr - carryGLen;
                    for (uint32_t c = 0U; c < carryGLen; ++c) {
                        prepG[c] = carryG[c];
                    }
                    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
                    VF_CALL<ShiftCopyCarryU16VF>(bufGPtr, prepG, full16);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
                    Fence<HardEvent::V_MTE3>();
                    Fence<HardEvent::MTE1_MTE3>();
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(dstG), reinterpret_cast<__ubuf__ void*>(bufGPtr),
                                      0, 1U, static_cast<uint16_t>(full16 / 16U), 0U, 0U);
                    Fence<HardEvent::MTE3_V>();
                    Fence<HardEvent::MTE3_MTE1>();
                }
                flushedG += full16;
            } else {
                set_flag(PIPE_S, PIPE_V, EVENT_ID7);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
            }
            PipeBarrier<PIPE_V>();
            carryGLen = newCarry;
            for (uint32_t c = 0U; c < carryGLen; ++c) {
                carryG[c] = nextCarryG[c];
            }
        }

        if (winTotal == 0U) {
            if (hitCap) {
                break;
            }
            continue;
        }

        uint16_t tailSlots[Q_BLOCK];
        if (hasTailInWin) {
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
            for (uint32_t r = 0U; r < validQ; ++r) {
                tailSlots[r] = 0xFFFFU;
                const uint32_t qPos = qMinPos + r;
                const uint32_t tailGid = qPos >> 2U;
                if ((((qPos + 1U) & (GROUP_TOKENS - 1U)) != 0U) || (tailGid >= 65535U)) {
                    if (tailGid >= wBase && tailGid < wBase + winLen) {
                        const uint16_t sl = presentPtr[tailGid - wBase];
                        if (sl < winTotal) {
                            tailSlots[r] = sl;
                        }
                    }
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
        } else {
            PipeBarrier<PIPE_V>();
        }

        // Phase 3+4: Fused compact-slot remap + 4-plane scatter + direct Interleave (ZERO vsqz, ZERO ids16 clobber!)
        const uint32_t scanS = (winTotal + 127U) & ~127U;
        const uint32_t numH = hasHi ? 2U : 1U;
        for (uint32_t h = 0U; h < numH; ++h) {
            const uint32_t qH = (h == 0U) ? qLo : qHi;
            const uint32_t r0Cnt = (qH < 16U) ? qH : 16U;
            const uint32_t r1Cnt = (qH > 16U) ? (qH - 16U) : 0U;
            __ubuf__ uint16_t* idsH = ids16Ptr + h * Q_HALF * TOPK_POOLS;
            const uint32_t cfgLo = (r0Cnt & 0xFFU) | ((w & 0xFU) << 8U) | ((winTotal & 0xFFFFU) << 16U);
            const uint32_t cfgHi = (r1Cnt & 0xFFU) | ((w & 0xFU) << 8U) | ((winTotal & 0xFFFFU) << 16U);

            VF_CALL<ScatterRemapped16VF>(idsH, presentPtr, planesPtr, poolLoPtr, qMinPos + h * Q_HALF, cfgLo);
            PipeBarrier<PIPE_V>();
            VF_CALL<ScatterRemapped16VF>(idsH + 16U * TOPK_POOLS, presentPtr, planesPtr, poolHiPtr,
                                         qMinPos + h * Q_HALF + 16U, cfgHi);

            if (hasTailInWin) {
                set_flag(PIPE_V, PIPE_S, EVENT_ID7);
                wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
                for (uint32_t r = 0U; r < qH; ++r) {
                    const uint32_t sl = static_cast<uint32_t>(tailSlots[h * Q_HALF + r]);
                    if (sl < winTotal) {
                        if (r < 16U) {
                            poolLoPtr[sl] |= static_cast<uint16_t>(1U << r);
                        } else {
                            poolHiPtr[sl] |= static_cast<uint16_t>(1U << (r - 16U));
                        }
                    }
                }
                set_flag(PIPE_S, PIPE_V, EVENT_ID7);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
            } else {
                PipeBarrier<PIPE_V>();
            }

            VF_CALL<InterleaveMasks32VF>(poolLoPtr, poolHiPtr, winMPtr, scanS);
            set_flag(PIPE_V, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_V, PIPE_S, EVENT_ID7);

            auto& dstMasksL1 = (h == 0U) ? unionMasksLoL1 : unionMasksHiL1;
            const uint32_t curCLen = carryMLen[h];
            const uint32_t combined = curCLen + winTotal;
            const uint32_t full16 = combined & ~15U;
            const uint32_t newCarry = combined - full16;
            uint32_t nextCarryM[16];
            for (uint32_t c = 0U; c < newCarry; ++c) {
                const uint32_t idx = full16 + c;
                nextCarryM[c] = (idx < curCLen) ? carryM[h][idx] : winMPtr[idx - curCLen];
            }
            if (full16 > 0U) {
                auto* dstM = CbufPtr<uint32_t>(dstMasksL1) + flushedM[h];
                if (curCLen == 0U) {
                    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                    Fence<HardEvent::MTE1_MTE3>();
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(dstM), reinterpret_cast<__ubuf__ void*>(winMPtr),
                                      0, 1U, static_cast<uint16_t>(full16 / 8U), 0U, 0U);
                    Fence<HardEvent::MTE3_V>();
                    Fence<HardEvent::MTE3_MTE1>();
                } else {
                    __ubuf__ uint32_t* prepM = winMPtr - curCLen;
                    for (uint32_t c = 0U; c < curCLen; ++c) {
                        prepM[c] = carryM[h][c];
                    }
                    set_flag(PIPE_S, PIPE_V, EVENT_ID7);
                    wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
                    VF_CALL<ShiftCopyCarryU16VF>(reinterpret_cast<__ubuf__ uint16_t*>(bufMPtr),
                                                 reinterpret_cast<__ubuf__ uint16_t*>(prepM), full16 * 2U);
                    set_flag(PIPE_V, PIPE_S, EVENT_ID7);
                    wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
                    Fence<HardEvent::V_MTE3>();
                    Fence<HardEvent::MTE1_MTE3>();
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(dstM), reinterpret_cast<__ubuf__ void*>(bufMPtr),
                                      0, 1U, static_cast<uint16_t>(full16 / 8U), 0U, 0U);
                    Fence<HardEvent::MTE3_V>();
                    Fence<HardEvent::MTE3_MTE1>();
                }
                flushedM[h] += full16;
            } else {
                set_flag(PIPE_S, PIPE_V, EVENT_ID7);
                wait_flag(PIPE_S, PIPE_V, EVENT_ID7);
            }
            carryMLen[h] = newCarry;
            for (uint32_t c = 0U; c < newCarry; ++c) {
                carryM[h][c] = nextCarryM[c];
            }
        }

        if (hitCap) {
            break;
        }
    }

    doneOut = !hitCap;
    const uint32_t total = flushedG + carryGLen;
    if (carryGLen > 0U) {
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        auto* tailGPtr = UbPtr<uint16_t>(work[0U].ReinterpretCast<uint16_t>());
        auto* tailMPtr = UbPtr<uint32_t>(work[64U].ReinterpretCast<uint32_t>());
        for (uint32_t c = 0U; c < carryGLen; ++c) {
            tailGPtr[c] = carryG[c];
            tailMPtr[c] = carryM[0][c];
            if (hasHi) {
                tailMPtr[16U + c] = carryM[1][c];
            }
        }
        for (uint32_t c = carryGLen; c < 16U; ++c) {
            tailGPtr[c] = 0U;
            tailMPtr[c] = 0U;
            if (hasHi) {
                tailMPtr[16U + c] = 0U;
            }
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        Fence<HardEvent::MTE1_MTE3>();
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(CbufPtr<uint16_t>(unionGidsL1) + flushedG),
                          reinterpret_cast<__ubuf__ void*>(tailGPtr), 0, 1U, 1U, 0U, 0U);
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(CbufPtr<uint32_t>(unionMasksLoL1) + flushedM[0]),
                          reinterpret_cast<__ubuf__ void*>(tailMPtr), 0, 1U, 2U, 0U, 0U);
        if (hasHi) {
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(CbufPtr<uint32_t>(unionMasksHiL1) + flushedM[1]),
                              reinterpret_cast<__ubuf__ void*>(tailMPtr + 16U), 0, 1U, 2U, 0U, 0U);
        }
        Fence<HardEvent::MTE3_MTE1>();
        Fence<HardEvent::MTE3_V>();
    }
    Fence<HardEvent::V_MTE2>();
    return total;
}

// Vectorized OR-skip across up to 32 rows x 64 words (2048 groups per slice!).
__simd_vf__ inline void OrReduce32RowsVF(__ubuf__ uint32_t* maskRows, __ubuf__ uint32_t* uOut, uint32_t rowStride,
                                         uint32_t validQ)
{
    auto allU = Reg::CreateMask<uint32_t>();
    Reg::RegTensor<uint32_t> acc;
    Reg::LoadAlign(acc, maskRows);
    for (uint32_t r = 1U; r < validQ; ++r) {
        Reg::RegTensor<uint32_t> v;
        Reg::LoadAlign(v, maskRows + r * rowStride);
        Reg::Or(acc, acc, v, allU);
    }
    Reg::StoreAlign(uOut, acc, allU);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Legacy DT_INT32 [parent, maskWords] bitmask scan for Q_BLOCK=32 -> unionGidsL1 + unionMasksL1.
__aicore__ inline uint32_t BuildUnionBitmask32(const GlobalTensor<int32_t>& maskGm, LocalTensor<float>& work,
                                               LocalTensor<uint16_t>& unionGidsL1, LocalTensor<uint32_t>& unionMasksL1,
                                               uint32_t absoluteRow, uint32_t validQ, uint32_t prefix,
                                               uint32_t maskWords)
{
    constexpr uint32_t SLICE_WORDS = 64U;
    constexpr uint32_t FLUSH_CAP = 8192U;
    auto maskUb = work[0U].ReinterpretCast<uint32_t>();
    auto uWordsT = work[2048U].ReinterpretCast<uint32_t>();
    auto rwT = work[2112U].ReinterpretCast<uint32_t>();
    auto outGidT = work[4096U].ReinterpretCast<uint16_t>();
    auto outMskT = work[8192U].ReinterpretCast<uint32_t>();
    static_assert((8192U + FLUSH_CAP) * sizeof(uint32_t) <= 128U * 1024U);

    auto* maskPtr = UbPtr<uint32_t>(maskUb);
    auto* uPtr = UbPtr<uint32_t>(uWordsT);
    auto* rw = UbPtr<uint32_t>(rwT);
    auto* outGPtr = UbPtr<uint16_t>(outGidT);
    auto* outMPtr = UbPtr<uint32_t>(outMskT);

    const uint32_t qMinPos = prefix + absoluteRow;
    const uint32_t lastPos = qMinPos + validQ;
    const uint32_t maxGroups = (lastPos + GROUP_TOKENS - 1U) / GROUP_TOKENS;
    const uint32_t wordsToRead = (maxGroups + 31U) / 32U;
    const uint32_t validMask32 = (validQ >= Q_HALF) ? 0xFFFFFFFFU : ((1U << validQ) - 1U);
    const uint32_t firstTailWord = qMinPos >> 7U;
    const uint32_t lastTailWord = (qMinPos + validQ - 1U) >> 7U;

    uint32_t flushed = 0U;
    uint32_t bufCnt = 0U;
    auto flushBuf = [&](bool finalFlush) __aicore__ {
        if (bufCnt == 0U) {
            return;
        }
        const uint32_t send = finalFlush ? ((bufCnt + 15U) & ~15U) : (bufCnt & ~15U);
        if (send == 0U) {
            return;
        }
        if (finalFlush) {
            for (uint32_t k = bufCnt; k < send; ++k) {
                outGPtr[k] = 0U;
                outMPtr[k] = 0U;
            }
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        Fence<HardEvent::MTE1_MTE3>();
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(CbufPtr<uint16_t>(unionGidsL1) + flushed),
                          reinterpret_cast<__ubuf__ void*>(outGPtr), 0, 1U, static_cast<uint16_t>(send / 16U), 0U, 0U);
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(CbufPtr<uint32_t>(unionMasksL1) + flushed),
                          reinterpret_cast<__ubuf__ void*>(outMPtr), 0, 1U, static_cast<uint16_t>(send / 8U), 0U, 0U);
        Fence<HardEvent::MTE3_MTE1>();
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        flushed += finalFlush ? bufCnt : send;
        if (!finalFlush) {
            const uint32_t rem = bufCnt - send;
            for (uint32_t k = 0U; k < rem; ++k) {
                outGPtr[k] = outGPtr[send + k];
                outMPtr[k] = outMPtr[send + k];
            }
            bufCnt = rem;
        } else {
            bufCnt = 0U;
        }
    };

    for (uint32_t wCursor = 0U; wCursor < wordsToRead && (flushed + bufCnt) < MAX_MERGED_UNION;
         wCursor += SLICE_WORDS) {
        const uint32_t wValid = (wordsToRead - wCursor < SLICE_WORDS) ? (wordsToRead - wCursor) : SLICE_WORDS;
        const uint32_t wAligned = (wValid + 7U) & ~7U;
        const uint16_t sliceBlocks = static_cast<uint16_t>(wAligned / 8U);
        const uint16_t srcGap = static_cast<uint16_t>(maskWords / 8U - sliceBlocks);
        const uint16_t dstGap = static_cast<uint16_t>(SLICE_WORDS / 8U - sliceBlocks);
        const DataCopyParams loadSlice{static_cast<uint16_t>(validQ), sliceBlocks, srcGap, dstGap};
        DataCopy(maskUb.ReinterpretCast<int32_t>(), maskGm[static_cast<uint64_t>(absoluteRow) * maskWords + wCursor],
                 loadSlice);

        const bool sliceHasTail = (wCursor + wValid > firstTailWord) && (wCursor <= lastTailWord);
        if (sliceHasTail) {
            set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
            for (uint32_t r = 0U; r < validQ; ++r) {
                const uint32_t qPos = qMinPos + r;
                if (((qPos + 1U) & (GROUP_TOKENS - 1U)) != 0U) {
                    const uint32_t tailGid = qPos >> 2U;
                    const uint32_t tw = tailGid >> 5U;
                    if (tw >= wCursor && tw < wCursor + wValid) {
                        maskPtr[r * SLICE_WORDS + (tw - wCursor)] |= (1U << (tailGid & 31U));
                    }
                }
            }
            set_flag(PIPE_S, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        } else {
            Fence<HardEvent::MTE2_V>();
        }

        VF_CALL<OrReduce32RowsVF>(maskPtr, uPtr, SLICE_WORDS, validQ);
        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);

        for (uint32_t w = 0U; w < wValid && (flushed + bufCnt) < MAX_MERGED_UNION; ++w) {
            if (bufCnt + 32U > FLUSH_CAP) {
                flushBuf(false);
            }
            uint32_t u = uPtr[w];
            if (u == 0U) {
                continue;
            }
            uint32_t a = 0xFFFFFFFFU;
            for (uint32_t r = 0U; r < validQ; ++r) {
                const uint32_t val = maskPtr[r * SLICE_WORDS + w];
                rw[r] = val;
                a &= val;
            }
            const uint32_t baseGid = (wCursor + w) << 5U;
            if (a == u) {
                while (u != 0U && (flushed + bufCnt) < MAX_MERGED_UNION) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctz(u));
                    u &= (u - 1U);
                    const uint32_t gid = baseGid + b;
                    if (gid >= maxGroups)
                        break;
                    outGPtr[bufCnt] = static_cast<uint16_t>(gid);
                    outMPtr[bufCnt] = validMask32;
                    ++bufCnt;
                }
            } else {
                for (uint32_t r = validQ; r < Q_HALF; ++r) {
                    rw[r] = 0U;
                }
                TransposeBitMatrix32x32(rw);
                while (u != 0U && (flushed + bufCnt) < MAX_MERGED_UNION) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctz(u));
                    u &= (u - 1U);
                    const uint32_t gid = baseGid + b;
                    if (gid >= maxGroups)
                        break;
                    outGPtr[bufCnt] = static_cast<uint16_t>(gid);
                    outMPtr[bufCnt] = rw[b] & validMask32;
                    ++bufCnt;
                }
            }
        }
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }

    flushBuf(true);
    return flushed;
}

// Helper: packs 64 union elements into [(grayKey << 16) | origIdx] for NonDiag, or 0x01000000U for Diag/Pad.
__simd_callee__ inline void ComputeGrayKey64(Reg::RegTensor<uint32_t>& gCur, __ubuf__ uint32_t* srcLo,
                                             __ubuf__ uint32_t* srcHi, __ubuf__ uint32_t* packedOut, uint32_t off,
                                             uint32_t totalUnion, uint32_t diagThresh, uint32_t use64Flag,
                                             Reg::RegTensor<uint32_t>& idxV, Reg::RegTensor<uint32_t>& z32,
                                             Reg::RegTensor<uint32_t>& ff32, Reg::RegTensor<uint32_t>& allOnesV,
                                             Reg::RegTensor<int32_t>& sh16I32, Reg::RegTensor<uint32_t>& padTagV,
                                             Reg::MaskReg all32, Reg::MaskReg all16)
{
    Reg::RegTensor<uint32_t> lo, t, sm = z32;
    Reg::MaskReg mB;
    Reg::LoadAlign(lo, srcLo + off);
    Reg::And(t, lo, ff32, all32);
    Reg::Compares<uint32_t, CMPMODE::NE>(mB, t, static_cast<uint32_t>(0U), all32);
    Reg::Adds(t, sm, static_cast<uint32_t>(1U), all32);
    Reg::Select<uint32_t>(sm, t, sm, mB);
    Reg::ShiftRights(t, lo, static_cast<int16_t>(8), all32);
    Reg::And(t, t, ff32, all32);
    Reg::Compares<uint32_t, CMPMODE::NE>(mB, t, static_cast<uint32_t>(0U), all32);
    Reg::Adds(t, sm, static_cast<uint32_t>(2U), all32);
    Reg::Select<uint32_t>(sm, t, sm, mB);
    Reg::ShiftRights(t, lo, static_cast<int16_t>(16), all32);
    Reg::And(t, t, ff32, all32);
    Reg::Compares<uint32_t, CMPMODE::NE>(mB, t, static_cast<uint32_t>(0U), all32);
    Reg::Adds(t, sm, static_cast<uint32_t>(4U), all32);
    Reg::Select<uint32_t>(sm, t, sm, mB);
    Reg::ShiftRights(t, lo, static_cast<int16_t>(24), all32);
    Reg::Compares<uint32_t, CMPMODE::NE>(mB, t, static_cast<uint32_t>(0U), all32);
    Reg::Adds(t, sm, static_cast<uint32_t>(8U), all32);
    Reg::Select<uint32_t>(sm, t, sm, mB);

    if (use64Flag != 0U) {
        Reg::LoadAlign(lo, srcHi + off);
        Reg::And(t, lo, ff32, all32);
        Reg::Compares<uint32_t, CMPMODE::NE>(mB, t, static_cast<uint32_t>(0U), all32);
        Reg::Adds(t, sm, static_cast<uint32_t>(16U), all32);
        Reg::Select<uint32_t>(sm, t, sm, mB);
        Reg::ShiftRights(t, lo, static_cast<int16_t>(8), all32);
        Reg::And(t, t, ff32, all32);
        Reg::Compares<uint32_t, CMPMODE::NE>(mB, t, static_cast<uint32_t>(0U), all32);
        Reg::Adds(t, sm, static_cast<uint32_t>(32U), all32);
        Reg::Select<uint32_t>(sm, t, sm, mB);
        Reg::ShiftRights(t, lo, static_cast<int16_t>(16), all32);
        Reg::And(t, t, ff32, all32);
        Reg::Compares<uint32_t, CMPMODE::NE>(mB, t, static_cast<uint32_t>(0U), all32);
        Reg::Adds(t, sm, static_cast<uint32_t>(64U), all32);
        Reg::Select<uint32_t>(sm, t, sm, mB);
        Reg::ShiftRights(t, lo, static_cast<int16_t>(24), all32);
        Reg::Compares<uint32_t, CMPMODE::NE>(mB, t, static_cast<uint32_t>(0U), all32);
        Reg::Adds(t, sm, static_cast<uint32_t>(128U), all32);
        Reg::Select<uint32_t>(sm, t, sm, mB);
    }

    // Inverse Gray code of (sm ^ allOnes): sm == 0xFF maps to key 0 (dense sinks/local FIRST!), adjacent keys flip 1
    // sub bit!
    auto& sm16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(sm);
    auto& t16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(t);
    auto& ao16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(allOnesV);
    Reg::Xor(sm16, sm16, ao16, all16);
    if (use64Flag != 0U) {
        Reg::ShiftRights(t, sm, static_cast<int16_t>(4), all32);
        Reg::Xor(sm16, sm16, t16, all16);
    }
    Reg::ShiftRights(t, sm, static_cast<int16_t>(2), all32);
    Reg::Xor(sm16, sm16, t16, all16);
    Reg::ShiftRights(t, sm, static_cast<int16_t>(1), all32);
    Reg::Xor(sm16, sm16, t16, all16);

    Reg::ShiftLeft(sm, sm, sh16I32, all32);
    Reg::Or(sm, sm, idxV, all32);

    Reg::MaskReg mNonDiag, mValid;
    Reg::Compares<uint32_t, CMPMODE::LT>(mNonDiag, gCur, diagThresh, all32);
    Reg::Select<uint32_t>(sm, sm, padTagV, mNonDiag);
    Reg::Compares<uint32_t, CMPMODE::LT>(mValid, idxV, totalUnion, all32);
    Reg::Select<uint32_t>(sm, sm, padTagV, mValid);
    Reg::StoreAlign(packedOut + off, sm, all32);
    Reg::Adds(idxV, idxV, static_cast<uint32_t>(64U), all32);
}

// Pass 0 of Lossless 8-Bit Submask Gray-Code Radix Sort:
// Classifies each NonDiag group (gid < diagThresh) into packedOut[i] = (inv_gray(sm ^ allOnes) << 16) | i.
// Diag groups (gid >= diagThresh) and tail padding receive 0x01000000U (filtered out by RadixPass16VF).
__simd_vf__ inline void ComputeGrayKeyVF(__ubuf__ uint16_t* srcG16, __ubuf__ uint32_t* srcLo, __ubuf__ uint32_t* srcHi,
                                         __ubuf__ uint32_t* packedOut, uint32_t totalUnion, uint32_t diagThresh,
                                         uint32_t scan128, uint32_t use64Flag)
{
    auto all16 = Reg::CreateMask<uint16_t>();
    auto all32 = Reg::CreateMask<uint32_t>();

    Reg::RegTensor<uint32_t> z32, ff32, allOnesV, padTagV;
    Reg::RegTensor<int32_t> sh16I32, idxS;
    Reg::Duplicate(z32, static_cast<uint32_t>(0U), all32);
    Reg::Duplicate(ff32, static_cast<uint32_t>(0xFFU), all32);
    Reg::Duplicate(allOnesV, (use64Flag != 0U) ? static_cast<uint32_t>(0xFFU) : static_cast<uint32_t>(0x0FU), all32);
    Reg::Duplicate(padTagV, static_cast<uint32_t>(0x01000000U), all32);
    Reg::Duplicate(sh16I32, static_cast<int32_t>(16), all32);
    Reg::Arange(idxS, static_cast<int32_t>(0));
    auto& idxV = reinterpret_cast<Reg::RegTensor<uint32_t>&>(idxS);
    auto& zero16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(z32);

    for (uint32_t p = 0U; p < scan128; p += 128U) {
        Reg::RegTensor<uint16_t> g16, gLo16, gHi16;
        Reg::LoadAlign(g16, srcG16 + p);
        Reg::Interleave<uint16_t>(gLo16, gHi16, g16, zero16);
        auto& g0 = reinterpret_cast<Reg::RegTensor<uint32_t>&>(gLo16);
        auto& g1 = reinterpret_cast<Reg::RegTensor<uint32_t>&>(gHi16);
        ComputeGrayKey64(g0, srcLo, srcHi, packedOut, p, totalUnion, diagThresh, use64Flag, idxV, z32, ff32, allOnesV,
                         sh16I32, padTagV, all32, all16);
        ComputeGrayKey64(g1, srcLo, srcHi, packedOut, p + 64U, totalUnion, diagThresh, use64Flag, idxV, z32, ff32,
                         allOnesV, sh16I32, padTagV, all32, all16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Single 16-way stable hardware-Squeeze radix pass on packed uint32_t [(grayKey << 16) | origIdx].
// bitShift = 16 (low nibble) or 20 (high nibble). Rejects sentinel bit 24 (0x01000000U).
// Leaves SPR_AR == nOut * sizeof(uint32_t). Only 4 live regs -> 0 spills, 100% VLOOPV2!
__simd_vf__ inline void RadixPass16VF(__ubuf__ uint32_t* src, __ubuf__ uint32_t* dst, uint32_t validCount,
                                      uint32_t bitShift, uint32_t padTail)
{
    auto all32 = Reg::CreateMask<uint32_t>();
    const uint32_t scan64 = (validCount + 63U) & ~63U;

    if (padTail != 0U) {
        const uint32_t rem = validCount & 63U;
        if (rem != 0U) {
            const uint32_t lastOff = validCount - rem;
            Reg::RegTensor<int32_t> arS;
            Reg::Arange(arS, static_cast<int32_t>(0));
            auto& arU = reinterpret_cast<Reg::RegTensor<uint32_t>&>(arS);
            Reg::RegTensor<uint32_t> tailV, padV;
            Reg::MaskReg mKeep;
            Reg::LoadAlign(tailV, src + lastOff);
            Reg::Duplicate(padV, static_cast<uint32_t>(0x01000000U), all32);
            Reg::Compares<uint32_t, CMPMODE::LT>(mKeep, arU, rem, all32);
            Reg::Select<uint32_t>(tailV, tailV, padV, mKeep);
            Reg::StoreAlign(src + lastOff, tailV, all32);
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        }
    }

    Reg::RegTensor<uint32_t> maskV;
    Reg::Duplicate(maskV, static_cast<uint32_t>(0x01000000U) | (static_cast<uint32_t>(0xFU) << bitShift), all32);
    Reg::UnalignRegForStore uOut;
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    for (uint32_t nib = 0U; nib < 16U; ++nib) {
        const uint32_t target = nib << bitShift;
        for (uint32_t i = 0U; i < scan64; i += 64U) {
            Reg::RegTensor<uint32_t> v, k, sqz;
            Reg::MaskReg m;
            Reg::LoadAlign(v, src + i);
            Reg::And(k, v, maskV, all32);
            Reg::Compares<uint32_t, CMPMODE::EQ>(m, k, target, all32);
            Reg::Squeeze<uint32_t, Reg::GatherMaskMode::STORE_REG>(sqz, v, m);
            Reg::StoreUnAlign<uint32_t, Reg::PostLiteral::POST_MODE_UPDATE>(dst, sqz, uOut);
        }
    }
    Reg::StoreUnAlignPost<uint32_t>(dst, uOut);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Final Gather pass of Gray-Code Radix Sort: materializes sorted GIDs, Lo masks, and Hi masks in 1 pass!
// Max element index < 3968 -> max byte offset 15,868 B < 32,768 B hardware Gather range!
__simd_vf__ inline void GatherSortedUnionVF(__ubuf__ uint32_t* sortedPacked, __ubuf__ uint16_t* srcG16,
                                            __ubuf__ uint32_t* srcLo, __ubuf__ uint32_t* srcHi,
                                            __ubuf__ uint16_t* dstG16, __ubuf__ uint32_t* dstLo,
                                            __ubuf__ uint32_t* dstHi, uint32_t nNonDiag, uint32_t use64Flag)
{
    auto all16 = Reg::CreateMask<uint16_t>();
    auto all32 = Reg::CreateMask<uint32_t>();
    const uint32_t scan128 = (nNonDiag + 127U) & ~127U;

    Reg::RegTensor<uint32_t> mask16V, z32;
    Reg::RegTensor<int32_t> posS;
    Reg::Duplicate(mask16V, static_cast<uint32_t>(0xFFFFU), all32);
    Reg::Duplicate(z32, static_cast<uint32_t>(0U), all32);
    Reg::Arange(posS, static_cast<int32_t>(0));
    auto& posV = reinterpret_cast<Reg::RegTensor<uint32_t>&>(posS);

    for (uint32_t p = 0U; p < scan128; p += 128U) {
        Reg::RegTensor<uint32_t> p0, p1, idx0, idx1, v0, v1;
        Reg::MaskReg m0, m1;
        Reg::LoadAlign(p0, sortedPacked + p);
        Reg::LoadAlign(p1, sortedPacked + p + 64U);
        Reg::And(idx0, p0, mask16V, all32);
        Reg::And(idx1, p1, mask16V, all32);
        Reg::Compares<uint32_t, CMPMODE::LT>(m0, posV, nNonDiag, all32);
        Reg::Select<uint32_t>(idx0, idx0, z32, m0);
        Reg::Adds(posV, posV, static_cast<uint32_t>(64U), all32);
        Reg::Compares<uint32_t, CMPMODE::LT>(m1, posV, nNonDiag, all32);
        Reg::Select<uint32_t>(idx1, idx1, z32, m1);
        Reg::Adds(posV, posV, static_cast<uint32_t>(64U), all32);

        Reg::Gather<uint32_t, uint32_t, uint32_t>(v0, srcLo, idx0, all32);
        Reg::Gather<uint32_t, uint32_t, uint32_t>(v1, srcLo, idx1, all32);
        Reg::StoreAlign(dstLo + p, v0, all32);
        Reg::StoreAlign(dstLo + p + 64U, v1, all32);

        if (use64Flag != 0U) {
            Reg::Gather<uint32_t, uint32_t, uint32_t>(v0, srcHi, idx0, all32);
            Reg::Gather<uint32_t, uint32_t, uint32_t>(v1, srcHi, idx1, all32);
            Reg::StoreAlign(dstHi + p, v0, all32);
            Reg::StoreAlign(dstHi + p + 64U, v1, all32);
        }

        Reg::RegTensor<uint16_t> idx16, dummy, g16;
        Reg::DeInterleave<uint16_t>(idx16, dummy, reinterpret_cast<Reg::RegTensor<uint16_t>&>(idx0),
                                    reinterpret_cast<Reg::RegTensor<uint16_t>&>(idx1));
        Reg::Gather<uint16_t, uint16_t, uint16_t>(g16, srcG16, idx16, all16);
        Reg::StoreAlign(dstG16 + p, g16, all16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Helper: gathers 64 key scales (16 groups) belonging to 2048-group window wIdx from 32 KiB winBufU32 into tmpScaleF.
// relG = gCur & 2047 -> localKey = (relG << 2) | (lane & 3) in [0..8191] (max byte off 32,764 B < 32,768 B!).
__simd_callee__ inline void GatherSlabWindowScales64(Reg::RegTensor<uint32_t>& gCur, __ubuf__ uint32_t* winBufU32,
                                                     __ubuf__ float* tmpScalePtr, uint32_t keyOff, uint32_t wIdx,
                                                     uint32_t firstWin, Reg::RegTensor<uint32_t>& mask2047U32,
                                                     Reg::RegTensor<uint32_t>& laneMod4,
                                                     Reg::RegTensor<int32_t>& twoI32, Reg::RegTensor<float>& zeroF,
                                                     Reg::MaskReg allU32, Reg::MaskReg allF)
{
    Reg::RegTensor<uint32_t> wCur, relG, rawU;
    Reg::MaskReg mInWin;
    Reg::ShiftRights(wCur, gCur, static_cast<int16_t>(11), allU32);
    Reg::Compares<uint32_t, CMPMODE::EQ>(mInWin, wCur, wIdx, allU32);
    Reg::And(relG, gCur, mask2047U32, allU32);
    Reg::ShiftLeft(relG, relG, twoI32, allU32);
    Reg::Or(relG, relG, laneMod4, allU32);
    Reg::Gather<uint32_t, uint32_t, uint32_t>(rawU, winBufU32, relG, allU32);
    auto& rawF = reinterpret_cast<Reg::RegTensor<float>&>(rawU);
    Reg::RegTensor<float> outF;
    if (firstWin != 0U) {
        Reg::Select<float>(outF, rawF, zeroF, mInWin);
    } else {
        Reg::RegTensor<float> curF;
        Reg::LoadAlign(curF, tmpScalePtr + keyOff);
        Reg::Select<float>(outF, rawF, curF, mInWin);
    }
    Reg::StoreAlign(tmpScalePtr + keyOff, outF, allF);
}

// Slab Prologue VF 1: gathers all scales belonging to 2048-group window wIdx for up to 1024 slab groups (<=4096 keys).
__simd_vf__ inline void GatherSlabWindowScalesVF(__ubuf__ uint16_t* gSlabPtr, __ubuf__ float* winBufPtr,
                                                 __ubuf__ float* tmpScalePtr, uint32_t count, uint32_t wIdx,
                                                 uint32_t firstWin)
{
    auto allF = Reg::CreateMask<float>();
    auto allU32 = Reg::CreateMask<uint32_t>();
    auto allU16 = Reg::CreateMask<uint16_t>();
    auto* winBufU32 = reinterpret_cast<__ubuf__ uint32_t*>(winBufPtr);

    Reg::RegTensor<float> zeroF;
    Reg::Duplicate(zeroF, 0.0f, allF);
    auto& zeroU16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(zeroF);

    Reg::RegTensor<uint32_t> mask2047U32, laneMod4;
    Reg::RegTensor<int32_t> twoI32, lanes32S;
    Reg::Duplicate(mask2047U32, static_cast<uint32_t>(SCALE_WIN_GROUPS - 1U), allU32);
    Reg::Duplicate(twoI32, static_cast<int32_t>(2), allU32);
    Reg::Arange(lanes32S, static_cast<int32_t>(0));
    {
        Reg::RegTensor<uint32_t> threeU32;
        Reg::Duplicate(threeU32, static_cast<uint32_t>(3U), allU32);
        Reg::And(laneMod4, reinterpret_cast<Reg::RegTensor<uint32_t>&>(lanes32S), threeU32, allU32);
    }

    Reg::RegTensor<int16_t> lanes16S;
    Reg::Arange(lanes16S, static_cast<int16_t>(0));
    Reg::RegTensor<uint16_t> gIdxBase16;
    Reg::ShiftRights(gIdxBase16, reinterpret_cast<Reg::RegTensor<uint16_t>&>(lanes16S), static_cast<int16_t>(2),
                     allU16);

    for (uint32_t gBase = 0U; gBase < count; gBase += 128U) {
        Reg::RegTensor<uint16_t> g128;
        Reg::LoadAlign(g128, gSlabPtr + gBase);
        const uint32_t nRemG = (count - gBase < 128U) ? (count - gBase) : 128U;
        const uint32_t nQuarters = (nRemG + 31U) >> 5U;
        for (uint32_t q = 0U; q < nQuarters; ++q) {
            Reg::RegTensor<uint16_t> gIdx, gRep16, gLo16, gHi16;
            Reg::Adds(gIdx, gIdxBase16, static_cast<uint16_t>(q * 32U), allU16);
            Reg::Gather<uint16_t, uint16_t>(gRep16, g128, gIdx);
            Reg::Interleave<uint16_t>(gLo16, gHi16, gRep16, zeroU16);
            auto& g0 = reinterpret_cast<Reg::RegTensor<uint32_t>&>(gLo16);
            auto& g1 = reinterpret_cast<Reg::RegTensor<uint32_t>&>(gHi16);
            const uint32_t keyOff = (gBase + q * 32U) * GROUP_TOKENS;
            GatherSlabWindowScales64(g0, winBufU32, tmpScalePtr, keyOff, wIdx, firstWin, mask2047U32, laneMod4, twoI32,
                                     zeroF, allU32, allF);
            GatherSlabWindowScales64(g1, winBufU32, tmpScalePtr, keyOff + 64U, wIdx, firstWin, mask2047U32, laneMod4,
                                     twoI32, zeroF, allU32, allF);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Slab Prologue VF 2: boosts gathered FP32 scales by 16.0f, zero-pads [countKeys..scanKeys), packs into FP16 UB!
__simd_vf__ inline void BoostCastScaleF32ToH16VF(__ubuf__ float* tmpScalePtr, __ubuf__ half* dstScaleHPtr,
                                                 uint32_t countKeys, uint32_t scanKeys)
{
    auto allF = Reg::CreateMask<float>();
    auto allU32 = Reg::CreateMask<uint32_t>();
    Reg::RegTensor<float> zeroF;
    Reg::Duplicate(zeroF, 0.0f, allF);

    for (uint32_t k = 0U; k < scanKeys; k += 128U) {
        Reg::RegTensor<float> f0, f1;
        Reg::RegTensor<half> h0, h1;
        Reg::LoadAlign(f0, tmpScalePtr + k);
        Reg::LoadAlign(f1, tmpScalePtr + k + 64U);
        {
            Reg::RegTensor<int32_t> lanesS;
            Reg::Arange(lanesS, static_cast<int32_t>(0));
            auto& lanesU = reinterpret_cast<Reg::RegTensor<uint32_t>&>(lanesS);
            Reg::RegTensor<uint32_t> pos0, pos1;
            Reg::MaskReg mV0, mV1;
            Reg::Adds(pos0, lanesU, k, allU32);
            Reg::Adds(pos1, lanesU, k + 64U, allU32);
            Reg::Compares<uint32_t, CMPMODE::LT>(mV0, pos0, countKeys, allU32);
            Reg::Compares<uint32_t, CMPMODE::LT>(mV1, pos1, countKeys, allU32);
            Reg::Select<float>(f0, f0, zeroF, mV0);
            Reg::Select<float>(f1, f1, zeroF, mV1);
        }
        Reg::Muls(f0, f0, V_SCALE_BOOST, allF);
        Reg::Muls(f1, f1, V_SCALE_BOOST, allF);
        Reg::Cast<half, float, K_F2H>(h0, f0, allF);
        Reg::Cast<half, float, K_F2H>(h1, f1, allF);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(dstScaleHPtr + k, h0, allF);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(dstScaleHPtr + k + 64U, h1, allF);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Lightweight per-tile bitmask builder (scales use direct DIST_BLK loads from slabKScaleH / slabVScaleH!).
// Only invoked when needBitsSubMask != 0U (skips entire VF on all-AllValid tiles; zero Reg::Gather!).
__simd_vf__ inline void BuildTileBitsVF(__ubuf__ uint32_t* unionMasksLoTilePtr, __ubuf__ uint32_t* unionMasksHiTilePtr,
                                        __ubuf__ uint16_t* tileBitsPtr, uint32_t validMaskLo, uint32_t validMaskHi,
                                        uint32_t packedCfg)
{
    const uint32_t tileGroups = packedCfg & 0xFFU;
    const uint32_t needBitsSubMask = (packedCfg >> 16U) & 0xFFU;

    auto allU32 = Reg::CreateMask<uint32_t>();
    auto allU16 = Reg::CreateMask<uint16_t>();

    Reg::RegTensor<uint32_t> ffU32, zeroU32;
    Reg::Duplicate(ffU32, static_cast<uint32_t>(0xFFU), allU32);
    Reg::Duplicate(zeroU32, static_cast<uint32_t>(0U), allU32);
    Reg::MaskReg mValidG;
    if (tileGroups < KV_GROUPS) {
        Reg::RegTensor<int32_t> lanes32S;
        Reg::Arange(lanes32S, static_cast<int32_t>(0));
        Reg::Compares<uint32_t, CMPMODE::LT>(mValidG, reinterpret_cast<Reg::RegTensor<uint32_t>&>(lanes32S), tileGroups,
                                             allU32);
    }
    for (uint32_t h = 0U; h < 2U; ++h) {
        const uint32_t halfMask = (h == 0U) ? (needBitsSubMask & 0x0FU) : ((needBitsSubMask >> 4U) & 0x0FU);
        if (halfMask == 0U) {
            continue;
        }
        __ubuf__ uint32_t* mTilePtr = (h == 0U) ? unionMasksLoTilePtr : unionMasksHiTilePtr;
        const uint32_t vMask = (h == 0U) ? validMaskLo : validMaskHi;
        Reg::RegTensor<uint32_t> mRaw, vmV, mMasked;
        Reg::LoadAlign(mRaw, mTilePtr);
        Reg::Duplicate(vmV, vMask, allU32);
        Reg::And(mMasked, mRaw, vmV, allU32);
        if (tileGroups < KV_GROUPS) {
            Reg::Select<uint32_t>(mMasked, mMasked, zeroU32, mValidG);
        }
        const uint32_t subBegin = h * NUM_SUB_HALF;
        for (uint32_t locSub = 0U; locSub < NUM_SUB_HALF; ++locSub) {
            if ((halfMask & (1U << locSub)) == 0U) {
                continue;
            }
            Reg::RegTensor<uint32_t> byteV;
            if (locSub == 0U) {
                Reg::And(byteV, mMasked, ffU32, allU32);
            } else {
                Reg::RegTensor<uint32_t> shV;
                Reg::ShiftRights(shV, mMasked, static_cast<int16_t>(locSub * 8U), allU32);
                Reg::And(byteV, shV, ffU32, allU32);
            }
            auto& byteAsU16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(byteV);
            Reg::RegTensor<uint16_t> e16, o16, dup2, dummy2, dup4, dummy4;
            Reg::DeInterleave<uint16_t>(e16, o16, byteAsU16, byteAsU16);
            Reg::Interleave<uint16_t>(dup2, dummy2, e16, e16);
            Reg::Interleave<uint16_t>(dup4, dummy4, dup2, dup2);
            Reg::StoreAlign(tileBitsPtr + (subBegin + locSub) * N_TILE, dup4, allU16);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void InitSubMetaAndCastQScaleVF(__ubuf__ float* qScaleBuf, __ubuf__ float* mScale,
                                                   __ubuf__ float* lAcc, uint32_t activeSubs)
{
    auto all = Reg::CreateMask<float>();
    auto* qScaleH = reinterpret_cast<__ubuf__ half*>(qScaleBuf);
    Reg::RegTensor<float> negInf, zeroV;
    Reg::Duplicate(negInf, K_NEG_INF, all);
    Reg::Duplicate(zeroV, 0.0f, all);
    for (uint32_t s = 0U; s < activeSubs; ++s) {
        Reg::RegTensor<float> qf;
        Reg::RegTensor<half> qh;
        Reg::LoadAlign(qf, qScaleBuf + s * M_SUB);
        Reg::Cast<half, float, K_F2H>(qh, qf, all);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(qScaleH + s * M_SUB, qh, all);
        Reg::StoreAlign(mScale + s * M_SUB, negInf, all);
        Reg::StoreAlign(lAcc + s * M_SUB, zeroV, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Step 1+2 VF: Zero-spill, zero-VGATHER compacted NZ-native 128-lane FP16 FoldQk + Mask + Max + sub64H!
// - Uses native DIST_BLK direct loads for tileKScaleH & tileBits16 (0 Reg::Gather, 0 UB scale/mask expansion!)
// - Uses native DIST_E2B_B16 direct loads for qScaleSubH (0 Interleave chains!)
// - Strictly <=12 live VREGs everywhere, 0 branches inside cb loop, 0-ULP bit-exact!
template <bool AllValid>
__simd_vf__ inline void FoldQkMaxCompactNzVF(__ubuf__ half* rawQk, __ubuf__ half* sAndP, __ubuf__ float* metaBase,
                                             __ubuf__ half* tileKScaleH, __ubuf__ uint16_t* tileBits16,
                                             uint32_t packedInfo)
{
    const uint32_t tokMask = packedInfo & 0xFFU;
    const uint32_t pairMask = (packedInfo >> 8U) & 0xFU;
    const uint32_t nPairs = (packedInfo >> 12U) & 0xFU;
    const uint32_t sub = (packedInfo >> 16U) & 0x7U;
    const uint32_t mEff = nPairs * QSA_FRAC;
    const uint32_t cbStride = mEff * QSA_FRAC; // 256, 512, 768, or 1024 halfs
    const uint32_t planeElems = mEff * N_TILE; // 2048, 4096, 6144, or 8192 halfs

    __ubuf__ half* qScaleSubH = reinterpret_cast<__ubuf__ half*>(metaBase) + sub * M_SUB;
    __ubuf__ float* mScale = metaBase + 512U + sub * M_SUB;
    __ubuf__ float* smScratch = metaBase + 2048U;

    __ubuf__ float* mNewTmpF = smScratch;
    __ubuf__ half* sub64H = reinterpret_cast<__ubuf__ half*>(smScratch + 128U);

    auto allF = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    auto allU16 = Reg::CreateMask<uint16_t>();
    auto vl8 = Reg::CreateMask<float, Reg::MaskPattern::VL8>();

    Reg::RegTensor<half> negInfH;
    Reg::Duplicate(negInfH, static_cast<half>(-32768.0f), allH);

    Reg::RegTensor<float> negInf;
    Reg::Duplicate(negInf, K_NEG_INF, allF);
    if (tokMask != 0xFFU) {
        Reg::StoreAlign(mNewTmpF, negInf, allF);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    // Step 1: Compacted Native 128-lane FP16 FoldQk + Mask + Max (<=12 live regs, zero VGATHER, branchless VLOOPV2!)
    {
        Reg::RegTensor<half> c1H;
        Reg::Duplicate(c1H, static_cast<half>(0.0078125f), allH);
        uint32_t cPair = 0U;
        for (uint32_t p = 0U; p < 4U; ++p) {
            if ((pairMask & (1U << p)) == 0U) {
                continue;
            }
            const uint32_t lt0 = p * 2U;
            const uint32_t lt1 = lt0 + 1U;
            const uint32_t cTok0 = cPair * 2U;
            const uint32_t cTok1 = cTok0 + 1U;
            const bool act0 = ((tokMask & (1U << lt0)) != 0U);
            const bool act1 = ((tokMask & (1U << lt1)) != 0U);

            if (act0 && act1) {
                Reg::RegTensor<half> qScH0, qScH1;
                Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(qScH0, qScaleSubH + lt0 * GQA);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(qScH1, qScaleSubH + lt1 * GQA);
                Reg::RegTensor<half> mx0 = negInfH, mx1 = negInfH;
                uint32_t off0 = cTok0 * 128U;
                uint32_t off1 = cTok1 * 128U;
                if constexpr (AllValid) {
                    // Interleaved 2-token AllValid loop: strictly 11 live regs, Mul overlaps rawQk loads!
                    for (uint32_t cb = 0U; cb < 8U; ++cb) {
                        Reg::RegTensor<half> kScH, h0_0, h1_0, sc0, h0_1, h1_1;
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_BLK>(kScH, tileKScaleH + cb * 16U);
                        Reg::LoadAlign(h0_0, rawQk + off0);
                        Reg::LoadAlign(h1_0, rawQk + planeElems + off0);
                        Reg::Mul(sc0, kScH, qScH0, allH);
                        Reg::Mul(kScH, kScH, qScH1, allH);
                        Reg::LoadAlign(h0_1, rawQk + off1);
                        Reg::MulAddDst(h0_0, h1_0, c1H, allH);
                        Reg::LoadAlign(h1_1, rawQk + planeElems + off1);
                        Reg::Mul(h0_0, h0_0, sc0, allH);
                        Reg::MulAddDst(h0_1, h1_1, c1H, allH);
                        Reg::StoreAlign(sAndP + off0, h0_0, allH);
                        Reg::Max(mx0, mx0, h0_0, allH);
                        Reg::Mul(h0_1, h0_1, kScH, allH);
                        Reg::StoreAlign(sAndP + off1, h0_1, allH);
                        Reg::Max(mx1, mx1, h0_1, allH);
                        off0 += cbStride;
                        off1 += cbStride;
                    }
                } else {
                    // Interleaved 2-token !AllValid loop: strictly <=12 live VREGs, direct DIST_BLK tileBits16!
                    Reg::RegTensor<uint16_t> bit0V, bit1V;
                    Reg::Duplicate(bit0V, static_cast<uint16_t>(1U << lt0), allU16);
                    Reg::Duplicate(bit1V, static_cast<uint16_t>(1U << lt1), allU16);
                    for (uint32_t cb = 0U; cb < 8U; ++cb) {
                        Reg::RegTensor<half> kScH;
                        Reg::MaskReg pred0, pred1;
                        {
                            Reg::RegTensor<uint16_t> kMBase, kM0;
                            Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_BLK>(kMBase, tileBits16 + cb * 16U);
                            Reg::LoadAlign<half, Reg::LoadDist::DIST_BLK>(kScH, tileKScaleH + cb * 16U);
                            Reg::And(kM0, kMBase, bit0V, allU16);
                            Reg::Compares<uint16_t, CMPMODE::NE>(pred0, kM0, static_cast<uint16_t>(0U), allU16);
                            Reg::And(kMBase, kMBase, bit1V, allU16);
                            Reg::Compares<uint16_t, CMPMODE::NE>(pred1, kMBase, static_cast<uint16_t>(0U), allU16);
                        }
                        Reg::RegTensor<half> h0_0, h1_0, sc0, h0_1, h1_1;
                        Reg::LoadAlign(h0_0, rawQk + off0);
                        Reg::LoadAlign(h1_0, rawQk + planeElems + off0);
                        Reg::Mul(sc0, kScH, qScH0, allH);
                        Reg::Mul(kScH, kScH, qScH1, allH);
                        Reg::MulAddDst(h0_0, h1_0, c1H, allH);
                        Reg::LoadAlign(h0_1, rawQk + off1);
                        Reg::Mul(h0_0, h0_0, sc0, allH);
                        Reg::LoadAlign(h1_1, rawQk + planeElems + off1);
                        Reg::Select<half>(h0_0, h0_0, negInfH, pred0);
                        Reg::MulAddDst(h0_1, h1_1, c1H, allH);
                        Reg::StoreAlign(sAndP + off0, h0_0, allH);
                        Reg::Max(mx0, mx0, h0_0, allH);
                        Reg::Mul(h0_1, h0_1, kScH, allH);
                        Reg::Select<half>(h0_1, h0_1, negInfH, pred1);
                        Reg::StoreAlign(sAndP + off1, h0_1, allH);
                        Reg::Max(mx1, mx1, h0_1, allH);
                        off0 += cbStride;
                        off1 += cbStride;
                    }
                }
                Reg::RegTensor<half> m8, u0, u1;
                Reg::RegTensor<float> f8;
                Reg::ReduceMaxWithDataBlock(m8, mx0, allH);
                Reg::Interleave<half>(u0, u1, m8, m8);
                Reg::Cast<float, half, K_H2F>(f8, u0, vl8);
                Reg::StoreAlign(mNewTmpF + lt0 * GQA, f8, vl8);
                Reg::ReduceMaxWithDataBlock(m8, mx1, allH);
                Reg::Interleave<half>(u0, u1, m8, m8);
                Reg::Cast<float, half, K_H2F>(f8, u0, vl8);
                Reg::StoreAlign(mNewTmpF + lt1 * GQA, f8, vl8);
            } else {
                const uint32_t actLt = act0 ? lt0 : lt1;
                const uint32_t actCTok = act0 ? cTok0 : cTok1;
                Reg::RegTensor<half> qScH;
                Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(qScH, qScaleSubH + actLt * GQA);
                Reg::RegTensor<half> mx = negInfH;
                Reg::RegTensor<uint16_t> bitLtV;
                if constexpr (!AllValid) {
                    Reg::Duplicate(bitLtV, static_cast<uint16_t>(1U << actLt), allU16);
                }
                uint32_t off = actCTok * 128U;
                for (uint32_t cb = 0U; cb < 8U; ++cb) {
                    Reg::RegTensor<half> kScH, h0, h1;
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BLK>(kScH, tileKScaleH + cb * 16U);
                    Reg::LoadAlign(h0, rawQk + off);
                    Reg::LoadAlign(h1, rawQk + planeElems + off);
                    Reg::MulAddDst(h0, h1, c1H, allH);
                    Reg::Mul(h1, kScH, qScH, allH);
                    Reg::Mul(h0, h0, h1, allH);
                    if constexpr (!AllValid) {
                        auto& kM = reinterpret_cast<Reg::RegTensor<uint16_t>&>(h1);
                        Reg::MaskReg pred;
                        Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_BLK>(kM, tileBits16 + cb * 16U);
                        Reg::And(kM, kM, bitLtV, allU16);
                        Reg::Compares<uint16_t, CMPMODE::NE>(pred, kM, static_cast<uint16_t>(0U), allU16);
                        Reg::Select<half>(h0, h0, negInfH, pred);
                    }
                    Reg::StoreAlign(sAndP + off, h0, allH);
                    Reg::Max(mx, mx, h0, allH);
                    off += cbStride;
                }
                Reg::RegTensor<half> m8, u0, u1;
                Reg::RegTensor<float> f8;
                Reg::ReduceMaxWithDataBlock(m8, mx, allH);
                Reg::Interleave<half>(u0, u1, m8, m8);
                Reg::Cast<float, half, K_H2F>(f8, u0, vl8);
                Reg::StoreAlign(mNewTmpF + actLt * GQA, f8, vl8);
            }
            ++cPair;
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // Step 2: Exact running max update (inactive tokens hold K_NEG_INF <= vMOld -> Max(vMOld, vTMax) === vMOld!)
    {
        Reg::RegTensor<float> vTMax, vMOld, vMNew, vSubF;
        Reg::RegTensor<half> hSub;
        Reg::MaskReg pred;
        Reg::LoadAlign(vTMax, mNewTmpF);
        Reg::LoadAlign(vMOld, mScale);
        Reg::Max(vMNew, vMOld, vTMax, allF);
        Reg::Compares<float, CMPMODE::LE>(pred, vMNew, -32000.0f, allF);
        Reg::Select<float>(vMNew, negInf, vMNew, pred);
        Reg::Maxs(vSubF, vMNew, -1000.0f, allF);
        Reg::Cast<half, float, K_F2H>(hSub, vSubF, allF);
        Reg::StoreAlign(mNewTmpF, vMNew, allF);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(sub64H, hSub, allF);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Step 3+4 VF: Zero-spill, zero-Interleave 4-way Exp-interleaved OnlineSoftmax (12 live VREGs, 0-ULP exact!).
// - Native DIST_E2B_B16 for sub64H and native DIST_BLK for tileVScaleH.
// - Interleaves 4 independent Exp chains (2 cb x 2 toks) preserving exact even/odd sum0_0/sum0_1 FP16 order!
__simd_vf__ inline void OnlineSoftmaxExpCompactNzVF(__ubuf__ half* sAndP, __ubuf__ float* metaBase,
                                                    __ubuf__ half* tileVScaleH, uint32_t packedInfo)
{
    const uint32_t tokMask = packedInfo & 0xFFU;
    const uint32_t pairMask = (packedInfo >> 8U) & 0xFU;
    const uint32_t nPairs = (packedInfo >> 12U) & 0xFU;
    const uint32_t sub = (packedInfo >> 16U) & 0x7U;
    const uint32_t mEff = nPairs * QSA_FRAC;
    const uint32_t cbStride = mEff * QSA_FRAC;

    __ubuf__ float* mScale = metaBase + 512U + sub * M_SUB;
    __ubuf__ float* lAcc = metaBase + 1024U + sub * M_SUB;
    __ubuf__ float* alphaOut = metaBase + 1536U + sub * M_SUB;
    __ubuf__ float* smScratch = metaBase + 2048U;

    __ubuf__ float* mNewTmpF = smScratch;
    __ubuf__ float* tileSumTmp = smScratch + 64U;
    __ubuf__ half* sub64H = reinterpret_cast<__ubuf__ half*>(smScratch + 128U);

    auto allF = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    auto vl8 = Reg::CreateMask<float, Reg::MaskPattern::VL8>();

    Reg::RegTensor<half> zeroH;
    Reg::Duplicate(zeroH, static_cast<half>(0.0f), allH);
    Reg::RegTensor<float> zeroVec;
    Reg::Duplicate(zeroVec, 0.0f, allF);
    if (tokMask != 0xFFU) {
        Reg::StoreAlign(tileSumTmp, zeroVec, allF);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    // Step 3: 4-way Exp-interleaved NZ in-place Exp + ReduceSum + V-scale boost (12 live VREGs!)
    {
        uint32_t cPair = 0U;
        for (uint32_t p = 0U; p < 4U; ++p) {
            if ((pairMask & (1U << p)) == 0U) {
                continue;
            }
            const uint32_t lt0 = p * 2U;
            const uint32_t lt1 = lt0 + 1U;
            const uint32_t cTok0 = cPair * 2U;
            const uint32_t cTok1 = cTok0 + 1U;
            const bool act0 = ((tokMask & (1U << lt0)) != 0U);
            const bool act1 = ((tokMask & (1U << lt1)) != 0U);

            if (act0 && act1) {
                Reg::RegTensor<half> subH0, subH1;
                Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(subH0, sub64H + lt0 * GQA);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(subH1, sub64H + lt1 * GQA);
                Reg::RegTensor<half> sum0_0 = zeroH, sum0_1 = zeroH;
                Reg::RegTensor<half> sum1_0 = zeroH, sum1_1 = zeroH;
                __ubuf__ half* base0 = sAndP + cTok0 * 128U;
                __ubuf__ half* base1 = sAndP + cTok1 * 128U;
                for (uint32_t cb = 0U; cb < 8U; cb += 2U) {
                    __ubuf__ half* p0_0 = base0 + cb * cbStride;
                    __ubuf__ half* p0_1 = p0_0 + cbStride;
                    __ubuf__ half* p1_0 = base1 + cb * cbStride;
                    __ubuf__ half* p1_1 = p1_0 + cbStride;
                    Reg::RegTensor<half> vSc0, vSc1, x0, x1, y0, y1;
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BLK>(vSc0, tileVScaleH + cb * 16U);
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BLK>(vSc1, tileVScaleH + (cb + 1U) * 16U);
                    Reg::LoadAlign(x0, p0_0);
                    Reg::LoadAlign(x1, p0_1);
                    Reg::LoadAlign(y0, p1_0);
                    Reg::LoadAlign(y1, p1_1);
                    Reg::Sub(x0, x0, subH0, allH);
                    Reg::Sub(x1, x1, subH0, allH);
                    Reg::Sub(y0, y0, subH1, allH);
                    Reg::Sub(y1, y1, subH1, allH);
                    Reg::Exp(x0, x0, allH);
                    Reg::Exp(x1, x1, allH);
                    Reg::Exp(y0, y0, allH);
                    Reg::Exp(y1, y1, allH);
                    Reg::Add(sum0_0, sum0_0, x0, allH);
                    Reg::Mul(x0, x0, vSc0, allH);
                    Reg::Add(sum0_1, sum0_1, x1, allH);
                    Reg::Mul(x1, x1, vSc1, allH);
                    Reg::StoreAlign(p0_0, x0, allH);
                    Reg::Add(sum1_0, sum1_0, y0, allH);
                    Reg::Mul(y0, y0, vSc0, allH);
                    Reg::StoreAlign(p0_1, x1, allH);
                    Reg::Add(sum1_1, sum1_1, y1, allH);
                    Reg::Mul(y1, y1, vSc1, allH);
                    Reg::StoreAlign(p1_0, y0, allH);
                    Reg::StoreAlign(p1_1, y1, allH);
                }
                Reg::Add(sum0_0, sum0_0, sum0_1, allH);
                Reg::Add(sum1_0, sum1_0, sum1_1, allH);
                Reg::RegTensor<half> s8, u0, u1;
                Reg::RegTensor<float> f8;
                Reg::ReduceSumWithDataBlock(s8, sum0_0, allH);
                Reg::Interleave<half>(u0, u1, s8, s8);
                Reg::Cast<float, half, K_H2F>(f8, u0, vl8);
                Reg::StoreAlign(tileSumTmp + lt0 * GQA, f8, vl8);
                Reg::ReduceSumWithDataBlock(s8, sum1_0, allH);
                Reg::Interleave<half>(u0, u1, s8, s8);
                Reg::Cast<float, half, K_H2F>(f8, u0, vl8);
                Reg::StoreAlign(tileSumTmp + lt1 * GQA, f8, vl8);
            } else {
                const uint32_t actLt = act0 ? lt0 : lt1;
                const uint32_t actCTok = act0 ? cTok0 : cTok1;
                const uint32_t zeroCTok = act0 ? cTok1 : cTok0;
                Reg::RegTensor<half> subH;
                Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(subH, sub64H + actLt * GQA);
                Reg::RegTensor<half> sum0 = zeroH, sum1 = zeroH;
                __ubuf__ half* aBase = sAndP + actCTok * 128U;
                __ubuf__ half* zBase = sAndP + zeroCTok * 128U;
                for (uint32_t cb = 0U; cb < 8U; cb += 2U) {
                    Reg::RegTensor<half> vSc0, vSc1, x0, x1;
                    __ubuf__ half* p0 = aBase + cb * cbStride;
                    __ubuf__ half* p1 = p0 + cbStride;
                    __ubuf__ half* z0 = zBase + cb * cbStride;
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BLK>(vSc0, tileVScaleH + cb * 16U);
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BLK>(vSc1, tileVScaleH + (cb + 1U) * 16U);
                    Reg::LoadAlign(x0, p0);
                    Reg::LoadAlign(x1, p1);
                    Reg::Sub(x0, x0, subH, allH);
                    Reg::Sub(x1, x1, subH, allH);
                    Reg::Exp(x0, x0, allH);
                    Reg::Exp(x1, x1, allH);
                    Reg::StoreAlign(z0, zeroH, allH);
                    Reg::StoreAlign(z0 + cbStride, zeroH, allH);
                    Reg::Add(sum0, sum0, x0, allH);
                    Reg::Mul(x0, x0, vSc0, allH);
                    Reg::Add(sum1, sum1, x1, allH);
                    Reg::Mul(x1, x1, vSc1, allH);
                    Reg::StoreAlign(p0, x0, allH);
                    Reg::StoreAlign(p1, x1, allH);
                }
                Reg::Add(sum0, sum0, sum1, allH);
                Reg::RegTensor<half> s8, u0, u1;
                Reg::RegTensor<float> f8;
                Reg::ReduceSumWithDataBlock(s8, sum0, allH);
                Reg::Interleave<half>(u0, u1, s8, s8);
                Reg::Cast<float, half, K_H2F>(f8, u0, vl8);
                Reg::StoreAlign(tileSumTmp + actLt * GQA, f8, vl8);
            }
            ++cPair;
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    // Step 4: Exact update of mScale, lAcc, and alphaOut (inactive tokens have vMNew === vMOld & vTileSum === 0 ->
    // vLNew === vLOld bit-for-bit without mActTok masking!)
    Reg::RegTensor<float> vMNew, vMOld, vTileSum, vLOld, diffM, alphaExp, vAlpha, lScaled, vLNew;
    Reg::MaskReg hadPrev;
    Reg::LoadAlign(vMNew, mNewTmpF);
    Reg::LoadAlign(vMOld, mScale);
    Reg::LoadAlign(vTileSum, tileSumTmp);
    Reg::LoadAlign(vLOld, lAcc);
    Reg::Compares<float, CMPMODE::GT>(hadPrev, vMOld, K_VALID_MAX_THRES, allF);
    Reg::Sub(diffM, vMOld, vMNew, allF);
    Reg::Exp(alphaExp, diffM, allF);
    Reg::Select<float>(vAlpha, alphaExp, zeroVec, hadPrev);
    Reg::Mul(lScaled, vLOld, vAlpha, allF);
    Reg::Add(vLNew, lScaled, vTileSum, allF);
    Reg::StoreAlign(mScale, vMNew, allF);
    Reg::StoreAlign(lAcc, vLNew, allF);
    Reg::StoreAlign(alphaOut, vAlpha, allF);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Native 4-reg 128-lane vector int8 -> fp16 cast for 32 V rows (HEAD-exact, zero spills!).
__simd_vf__ inline void CastV32RowsI8ToHalfVF(__ubuf__ half* dst, __ubuf__ int8_t* src)
{
    auto allH = Reg::CreateMask<half>();
    for (uint32_t i = 0U; i < 32U * DIM; i += 256U) {
        Reg::RegTensor<int8_t> vi0, vi1;
        Reg::RegTensor<half> vh0, vh1;
        Reg::LoadAlign<int8_t, Reg::LoadDist::DIST_UNPACK_B8>(vi0, src + i);
        Reg::LoadAlign<int8_t, Reg::LoadDist::DIST_UNPACK_B8>(vi1, src + i + 128U);
        Reg::Cast<half, int8_t, K_H2F>(vh0, vi0, allH);
        Reg::Cast<half, int8_t, K_H2F>(vh1, vi1, allH);
        Reg::StoreAlign(dst + i, vh0, allH);
        Reg::StoreAlign(dst + i + 128U, vh1, allH);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Hot 3-arg 16-row branchless VLOOPV2 dual-issue Even/Odd FP32 FMA accumulator update (~25 insns, 7 live regs!).
__simd_vf__ inline void FlushChunk16AccumVF(__ubuf__ float* oAccChunk, __ubuf__ half* pvHalfChunk,
                                            __ubuf__ float* alphaRowPtr)
{
    auto allF = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    __ubuf__ float* oRow = oAccChunk;
    __ubuf__ half* pvRow = pvHalfChunk;
    for (uint32_t r = 0U; r < 16U; ++r) {
        Reg::RegTensor<float> bAlpha, pf0, pf1, pf2, pf3, o0, o1, o2, o3;
        Reg::RegTensor<half> ph0, ph1;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(bAlpha, alphaRowPtr + r);
        Reg::LoadAlign(ph0, pvRow + 0U);
        Reg::LoadAlign(ph1, pvRow + 128U);
        Reg::Cast<float, half, K_H2F_EVEN>(pf0, ph0, allH);
        Reg::LoadAlign(o0, oRow + 0U);
        Reg::Cast<float, half, K_H2F_ODD>(pf1, ph0, allH);
        Reg::LoadAlign(o1, oRow + 64U);
        Reg::MulAddDst(pf0, o0, bAlpha, allF);
        Reg::LoadAlign(o2, oRow + 128U);
        Reg::Cast<float, half, K_H2F_EVEN>(pf2, ph1, allH);
        Reg::StoreAlign(oRow + 0U, pf0, allF);
        Reg::MulAddDst(pf1, o1, bAlpha, allF);
        Reg::LoadAlign(o3, oRow + 192U);
        Reg::Cast<float, half, K_H2F_ODD>(pf3, ph1, allH);
        Reg::StoreAlign(oRow + 64U, pf1, allF);
        Reg::MulAddDst(pf2, o2, bAlpha, allF);
        Reg::MulAddDst(pf3, o3, bAlpha, allF);
        Reg::StoreAlign(oRow + 128U, pf2, allF);
        Reg::StoreAlign(oRow + 192U, pf3, allF);
        oRow += DIM;
        pvRow += DIM;
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Mixed-mode Even/Odd FP32 accumulator update for first-tile (m==1) or half-pair (m==0/1/2) 16-row pairs.
__simd_vf__ inline void FlushChunk16MixedVF(__ubuf__ float* oAccChunk, __ubuf__ half* pvHalfChunk,
                                            __ubuf__ float* alphaRowPtr, uint32_t tokModes)
{
    auto allF = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    for (uint32_t tok = 0U; tok < 2U; ++tok) {
        const uint32_t m = (tokModes >> (tok * 2U)) & 3U;
        const uint32_t rBeg = tok * 8U;
        const uint32_t rEnd = rBeg + 8U;
        if (m == 1U) {
            for (uint32_t r = rBeg; r < rEnd; ++r) {
                __ubuf__ float* oRow = oAccChunk + r * DIM;
                __ubuf__ half* pvRow = pvHalfChunk + r * DIM;
                Reg::RegTensor<half> ph0, ph1;
                Reg::RegTensor<float> pf0, pf1, pf2, pf3;
                Reg::LoadAlign(ph0, pvRow + 0U);
                Reg::LoadAlign(ph1, pvRow + 128U);
                Reg::Cast<float, half, K_H2F_EVEN>(pf0, ph0, allH);
                Reg::Cast<float, half, K_H2F_ODD>(pf1, ph0, allH);
                Reg::StoreAlign(oRow + 0U, pf0, allF);
                Reg::Cast<float, half, K_H2F_EVEN>(pf2, ph1, allH);
                Reg::StoreAlign(oRow + 64U, pf1, allF);
                Reg::Cast<float, half, K_H2F_ODD>(pf3, ph1, allH);
                Reg::StoreAlign(oRow + 128U, pf2, allF);
                Reg::StoreAlign(oRow + 192U, pf3, allF);
            }
        } else if (m == 2U) {
            for (uint32_t r = rBeg; r < rEnd; ++r) {
                __ubuf__ float* oRow = oAccChunk + r * DIM;
                __ubuf__ half* pvRow = pvHalfChunk + r * DIM;
                Reg::RegTensor<float> bAlpha, pf0, pf1, pf2, pf3, o0, o1, o2, o3;
                Reg::RegTensor<half> ph0, ph1;
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(bAlpha, alphaRowPtr + r);
                Reg::LoadAlign(ph0, pvRow + 0U);
                Reg::LoadAlign(ph1, pvRow + 128U);
                Reg::Cast<float, half, K_H2F_EVEN>(pf0, ph0, allH);
                Reg::LoadAlign(o0, oRow + 0U);
                Reg::Cast<float, half, K_H2F_ODD>(pf1, ph0, allH);
                Reg::LoadAlign(o1, oRow + 64U);
                Reg::MulAddDst(pf0, o0, bAlpha, allF);
                Reg::LoadAlign(o2, oRow + 128U);
                Reg::Cast<float, half, K_H2F_EVEN>(pf2, ph1, allH);
                Reg::StoreAlign(oRow + 0U, pf0, allF);
                Reg::MulAddDst(pf1, o1, bAlpha, allF);
                Reg::LoadAlign(o3, oRow + 192U);
                Reg::Cast<float, half, K_H2F_ODD>(pf3, ph1, allH);
                Reg::StoreAlign(oRow + 64U, pf1, allF);
                Reg::MulAddDst(pf2, o2, bAlpha, allF);
                Reg::MulAddDst(pf3, o3, bAlpha, allF);
                Reg::StoreAlign(oRow + 128U, pf2, allF);
                Reg::StoreAlign(oRow + 192U, pf3, allF);
            }
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__simd_vf__ inline void ComputeInvLVF(__ubuf__ float* lAcc, __ubuf__ float* invLOut)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> zV, oneV, invBoostV, vL, safeL, invRaw, vInvL;
    Reg::MaskReg posMask;
    Reg::Duplicate(zV, 0.0f, all);
    Reg::Duplicate(oneV, 1.0f, all);
    Reg::Duplicate(invBoostV, INV_V_SCALE_BOOST, all);
    Reg::LoadAlign(vL, lAcc);
    Reg::Compares<float, CMPMODE::GT>(posMask, vL, 0.0f, all);
    Reg::Select<float>(safeL, vL, oneV, posMask);
    Reg::Div(invRaw, invBoostV, safeL, all);
    Reg::Select<float>(vInvL, invRaw, zV, posMask);
    Reg::StoreAlign(invLOut, vInvL, all);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// NaN-safe Even/Odd FP32 -> linear FP16 finalize for 32 rows (4 tokens). Zeroes oRow where invL <= 0 BEFORE Mul!
__simd_vf__ inline void FinalizeChunk32Fp32VF(__ubuf__ half* outHalfChunk, __ubuf__ float* oAccChunk,
                                              __ubuf__ float* invLIn, uint32_t rowBase)
{
    auto allF = Reg::CreateMask<float>();
    auto allH = Reg::CreateMask<half>();
    auto allU16 = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<float> zeroV;
    Reg::Duplicate(zeroV, 0.0f, allF);

    Reg::MaskReg evenMaskH;
    {
        Reg::RegTensor<int16_t> ar16;
        Reg::Arange(ar16, static_cast<int16_t>(0));
        Reg::RegTensor<uint16_t> oneU16;
        Reg::Duplicate(oneU16, static_cast<uint16_t>(1U), allU16);
        auto& arU16 = reinterpret_cast<Reg::RegTensor<uint16_t>&>(ar16);
        Reg::And(arU16, arU16, oneU16, allU16);
        Reg::Compares<uint16_t, CMPMODE::EQ>(evenMaskH, arU16, static_cast<uint16_t>(0U), allU16);
    }

    for (uint32_t r = 0U; r < 32U; ++r) {
        Reg::RegTensor<float> invL;
        Reg::MaskReg posMask;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(invL, invLIn + rowBase + r);
        Reg::Compares<float, CMPMODE::GT>(posMask, invL, 0.0f, allF);
        __ubuf__ float* oRow = oAccChunk + r * DIM;
        __ubuf__ half* dstRow = outHalfChunk + r * DIM;
        Reg::RegTensor<float> o0, o1, o2, o3;
        Reg::RegTensor<half> oh0, oh1, oh2, oh3;
        Reg::LoadAlign(o0, oRow + 0U);
        Reg::LoadAlign(o1, oRow + 64U);
        Reg::LoadAlign(o2, oRow + 128U);
        Reg::LoadAlign(o3, oRow + 192U);
        Reg::Select<float>(o0, o0, zeroV, posMask);
        Reg::Select<float>(o1, o1, zeroV, posMask);
        Reg::Select<float>(o2, o2, zeroV, posMask);
        Reg::Select<float>(o3, o3, zeroV, posMask);
        Reg::Mul(o0, o0, invL, allF);
        Reg::Mul(o1, o1, invL, allF);
        Reg::Mul(o2, o2, invL, allF);
        Reg::Mul(o3, o3, invL, allF);
        Reg::Cast<half, float, K_F2H>(oh0, o0, allF);
        Reg::Cast<half, float, K_F2H_ODD>(oh1, o1, allF);
        Reg::Cast<half, float, K_F2H>(oh2, o2, allF);
        Reg::Cast<half, float, K_F2H_ODD>(oh3, o3, allF);
        Reg::Select<half>(oh0, oh0, oh1, evenMaskH);
        Reg::Select<half>(oh2, oh2, oh3, evenMaskH);
        Reg::StoreAlign(dstRow + 0U, oh0, allH);
        Reg::StoreAlign(dstRow + 128U, oh2, allH);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

struct TilePrepCtx {
    const __ubuf__ uint16_t* gPtr;
    const __ubuf__ uint32_t* mLoPtr;
    const __ubuf__ uint32_t* mHiPtr;
    uint32_t count;
    uint32_t validMaskLo;
    uint32_t validMaskHi;
    uint32_t activeSubs;
    int32_t qMinPos;
    bool bktForceNonDiag;
};

struct TilePlan {
    uint32_t gids[KV_GROUPS];
    SubTileInfo act[NUM_SUB];
    uint32_t tileGroups;
    uint32_t allValidLo;
    uint32_t allValidHi;
    uint32_t nAct;
    bool isNonDiag;
};

// Fast 64-bit UB scan: decodes gids[0..tileGroups), active sub-blocks (0..7) + 2-token pairs, allValidLo/Hi, isNonDiag!
// Uses compact TilePrepCtx & TilePlan (3 register args, 0 stack args) + 4x-unrolled full-tile non-diag fast path!
__attribute__((noinline)) __aicore__ void PrepareTile64(const TilePrepCtx& ctx, uint32_t tileStart, TilePlan& out)
{
    const uint32_t validMaskLo = ctx.validMaskLo;
    const uint32_t validMaskHi = ctx.validMaskHi;
    const uint32_t activeSubs = ctx.activeSubs;
    const int32_t qMinPos = ctx.qMinPos;
    const bool hasLo = (validMaskLo != 0U);
    const bool hasHi = (activeSubs > NUM_SUB_HALF) && (validMaskHi != 0U);
    const auto* gPtr = ctx.gPtr + tileStart;
    const auto* mLoPtr = ctx.mLoPtr + tileStart;
    const auto* mHiPtr = ctx.mHiPtr + tileStart;
    const uint32_t rem = (tileStart < ctx.count) ? (ctx.count - tileStart) : 0U;
    const uint32_t tg = (rem < KV_GROUPS) ? rem : KV_GROUPS;
    out.tileGroups = tg;

    uint32_t unionOrLo = 0U;
    uint32_t unionOrHi = 0U;
    uint32_t allAndLo = hasLo ? validMaskLo : 0U;
    uint32_t allAndHi = hasHi ? validMaskHi : 0U;
    bool isNonDiag = true;

    const bool tileAllNonDiag = ctx.bktForceNonDiag || (tg == 0U) ||
                                (static_cast<int32_t>(gPtr[tg - 1U]) * static_cast<int32_t>(GROUP_TOKENS) + 3 <=
                                 qMinPos);

    if (tileAllNonDiag) {
        const auto* g32 = reinterpret_cast<const __ubuf__ uint32_t*>(gPtr);
        const auto* mLo64 = reinterpret_cast<const __ubuf__ uint64_t*>(mLoPtr);
        const auto* mHi64 = reinterpret_cast<const __ubuf__ uint64_t*>(mHiPtr);
        uint64_t uLo64 = 0ULL;
        uint64_t aLo64 = 0xFFFFFFFFFFFFFFFFULL;
        uint64_t uHi64 = 0ULL;
        uint64_t aHi64 = 0xFFFFFFFFFFFFFFFFULL;
        if (hasLo && hasHi && tg == KV_GROUPS) {
            // 98% hot path: full 32-group non-diag tile, 4x-unrolled 64-bit loads!
            for (uint32_t p = 0U; p < 16U; p += 4U) {
                const uint32_t gw0 = g32[p];
                const uint32_t gw1 = g32[p + 1U];
                const uint32_t gw2 = g32[p + 2U];
                const uint32_t gw3 = g32[p + 3U];
                const uint32_t g0 = p << 1U;
                out.gids[g0] = gw0 & 0xFFFFU;
                out.gids[g0 + 1U] = gw0 >> 16U;
                out.gids[g0 + 2U] = gw1 & 0xFFFFU;
                out.gids[g0 + 3U] = gw1 >> 16U;
                out.gids[g0 + 4U] = gw2 & 0xFFFFU;
                out.gids[g0 + 5U] = gw2 >> 16U;
                out.gids[g0 + 6U] = gw3 & 0xFFFFU;
                out.gids[g0 + 7U] = gw3 >> 16U;
                const uint64_t m0 = mLo64[p];
                const uint64_t m1 = mLo64[p + 1U];
                const uint64_t m2 = mLo64[p + 2U];
                const uint64_t m3 = mLo64[p + 3U];
                uLo64 |= (m0 | m1 | m2 | m3);
                aLo64 &= (m0 & m1 & m2 & m3);
                const uint64_t h0 = mHi64[p];
                const uint64_t h1 = mHi64[p + 1U];
                const uint64_t h2 = mHi64[p + 2U];
                const uint64_t h3 = mHi64[p + 3U];
                uHi64 |= (h0 | h1 | h2 | h3);
                aHi64 &= (h0 & h1 & h2 & h3);
            }
            unionOrLo = (static_cast<uint32_t>(uLo64) | static_cast<uint32_t>(uLo64 >> 32U)) & validMaskLo;
            allAndLo = static_cast<uint32_t>(aLo64) & static_cast<uint32_t>(aLo64 >> 32U) & validMaskLo;
            unionOrHi = (static_cast<uint32_t>(uHi64) | static_cast<uint32_t>(uHi64 >> 32U)) & validMaskHi;
            allAndHi = static_cast<uint32_t>(aHi64) & static_cast<uint32_t>(aHi64 >> 32U) & validMaskHi;
        } else {
            uint32_t g = 0U;
#pragma clang loop unroll(disable)
            for (uint32_t p = 0U; g + 2U <= tg; ++p, g += 2U) {
                const uint32_t gw = g32[p];
                out.gids[g] = gw & 0xFFFFU;
                out.gids[g + 1U] = gw >> 16U;
                if (hasLo) {
                    const uint64_t mw = mLo64[p];
                    uLo64 |= mw;
                    aLo64 &= mw;
                }
                if (hasHi) {
                    const uint64_t hw = mHi64[p];
                    uHi64 |= hw;
                    aHi64 &= hw;
                }
            }
            if (hasLo) {
                unionOrLo = (static_cast<uint32_t>(uLo64) | static_cast<uint32_t>(uLo64 >> 32U)) & validMaskLo;
                allAndLo = static_cast<uint32_t>(aLo64) & static_cast<uint32_t>(aLo64 >> 32U) & validMaskLo;
            }
            if (hasHi) {
                unionOrHi = (static_cast<uint32_t>(uHi64) | static_cast<uint32_t>(uHi64 >> 32U)) & validMaskHi;
                allAndHi = static_cast<uint32_t>(aHi64) & static_cast<uint32_t>(aHi64 >> 32U) & validMaskHi;
            }
            if (g < tg) {
                out.gids[g] = static_cast<uint32_t>(gPtr[g]);
                if (hasLo) {
                    const uint32_t mLo = mLoPtr[g] & validMaskLo;
                    unionOrLo |= mLo;
                    allAndLo &= mLo;
                }
                if (hasHi) {
                    const uint32_t mHi = mHiPtr[g] & validMaskHi;
                    unionOrHi |= mHi;
                    allAndHi &= mHi;
                }
            }
        }
    } else {
#pragma clang loop unroll(disable)
        for (uint32_t g = 0U; g < tg; ++g) {
            const uint32_t gid = static_cast<uint32_t>(gPtr[g]);
            out.gids[g] = gid;
            const uint32_t mLo = hasLo ? (mLoPtr[g] & validMaskLo) : 0U;
            const uint32_t mHi = hasHi ? (mHiPtr[g] & validMaskHi) : 0U;
            const int32_t basePos = static_cast<int32_t>(gid) * static_cast<int32_t>(GROUP_TOKENS);
            if (basePos + 3 <= qMinPos) {
                unionOrLo |= mLo;
                allAndLo &= mLo;
                if (hasHi) {
                    unionOrHi |= mHi;
                    allAndHi &= mHi;
                }
            } else {
                isNonDiag = false;
                allAndLo = 0U;
                allAndHi = 0U;
                const int32_t minR = basePos - qMinPos;
                if (hasLo) {
                    uint32_t cLo = 0U;
                    if (minR <= 0) {
                        cLo = 0xFFFFFFFFU;
                    } else if (minR < static_cast<int32_t>(Q_HALF)) {
                        cLo = (0xFFFFFFFFU << static_cast<uint32_t>(minR));
                    }
                    unionOrLo |= (mLo & cLo);
                }
                if (hasHi) {
                    const int32_t minRHi = minR - static_cast<int32_t>(Q_HALF);
                    uint32_t cHi = 0U;
                    if (minRHi <= 0) {
                        cHi = 0xFFFFFFFFU;
                    } else if (minRHi < static_cast<int32_t>(Q_HALF)) {
                        cHi = (0xFFFFFFFFU << static_cast<uint32_t>(minRHi));
                    }
                    unionOrHi |= (mHi & cHi);
                }
            }
        }
    }
    if (tg < KV_GROUPS) {
        allAndLo = 0U;
        allAndHi = 0U;
    }
    out.allValidLo = allAndLo;
    out.allValidHi = allAndHi;
    out.isNonDiag = isNonDiag;

    uint32_t nAct = 0U;
    for (uint32_t sub = 0U; sub < activeSubs; ++sub) {
        const uint32_t srcOr = (sub < NUM_SUB_HALF) ? unionOrLo : unionOrHi;
        const uint32_t sh = (sub & 3U) * Q_SUB;
        const uint32_t tm = (srcOr >> sh) & 0xFFU;
        if (tm == 0U) {
            continue;
        }
        const uint32_t pm = (((tm & 0x03U) != 0U) ? 1U : 0U) | (((tm & 0x0CU) != 0U) ? 2U : 0U) |
                            (((tm & 0x30U) != 0U) ? 4U : 0U) | (((tm & 0xC0U) != 0U) ? 8U : 0U);
        const uint32_t np = static_cast<uint32_t>(__builtin_popcount(pm));
        out.act[nAct++] = {static_cast<uint8_t>(sub), static_cast<uint8_t>(tm), static_cast<uint8_t>(pm),
                           static_cast<uint8_t>(np)};
    }
    if (nAct >= 2U) {
        uint32_t minIdx = 0U;
        for (uint32_t i = 1U; i < nAct; ++i) {
            if (out.act[i].nPairs < out.act[minIdx].nPairs) {
                minIdx = i;
            }
        }
        if (minIdx != 0U) {
            const SubTileInfo tmp = out.act[0];
            out.act[0] = out.act[minIdx];
            out.act[minIdx] = tmp;
        }
        if (nAct >= 3U) {
            uint32_t maxIdx = nAct - 1U;
            for (uint32_t i = 1U; i < nAct - 1U; ++i) {
                if (out.act[i].nPairs > out.act[maxIdx].nPairs) {
                    maxIdx = i;
                }
            }
            if (maxIdx != nAct - 1U) {
                const SubTileInfo tmp = out.act[nAct - 1U];
                out.act[nAct - 1U] = out.act[maxIdx];
                out.act[maxIdx] = tmp;
            }
        }
    }
    out.nAct = nAct;
}

// Prefetches ONLY K128 (skipping padding groups) into 1-slot kL1 -> signals MTE2_MTE1(1U).
// Fast-paths run==1 (common under Gray8) with compile-time constants to minimize scalar issue cycles.
__attribute__((noinline)) __aicore__ void PrefetchK128Only(const uint32_t gids[KV_GROUPS], uint32_t tileGroups,
                                                           const GlobalTensor<int8_t>& kG, LocalTensor<int8_t>& kL1)
{
    auto* dstBase = reinterpret_cast<__cbuf__ uint8_t*>(kL1.GetPhyAddr());
    auto* srcBase = GmBytePtr(kG);
    for (uint32_t g = 0U; g < tileGroups;) {
        const uint32_t g0 = gids[g];
        const uint64_t srcK = (static_cast<uint64_t>(g0 >> 5U) << 15U) + (static_cast<uint64_t>(g0 & 31U) << 7U);
        if (g + 1U >= tileGroups || gids[g + 1U] != g0 + 1U || ((g0 + 1U) & 31U) == 0U) {
            copy_gm_to_cbuf_align(dstBase + (g << 7U), srcBase + srcK, 0, 8U, 128U, 0U, 0U, 124U * 32U, 124U);
            ++g;
            continue;
        }
        uint32_t run = 2U;
        while (g + run < tileGroups && gids[g + run] == g0 + run && ((g0 + run) & 31U) != 0U) {
            ++run;
        }
        if (run == KV_GROUPS) {
            copy_gm_to_cbuf_align(dstBase, srcBase + srcK, 0, 1U, K_TILE_BYTES, 0U, 0U, 0U, 0U);
        } else {
            const uint32_t lenBlocks = run << 2U;
            const uint32_t gapBlocks = 128U - lenBlocks;
            copy_gm_to_cbuf_align(dstBase + (g << 7U), srcBase + srcK, 0, 8U, lenBlocks << 5U, 0U, 0U, gapBlocks << 5U,
                                  gapBlocks);
        }
        g += run;
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
}

// Preloads ALL boosted FP16 scales for a <=1024-group slab (<=32 tiles) via coalesced 2048-group (32 KiB) GM windows!
// Eliminates ~50 tiny 16B scale DMAs per tile (400x fewer scale DMAs on P8K,P8K; 50x fewer even at 256K!).
__attribute__((noinline)) __aicore__ void PreloadSlabScaleHalf(const GlobalTensor<float>& scaleG, uint32_t capacity,
                                                               uint32_t count, uint32_t winMask,
                                                               const LocalTensor<uint16_t>& unionGidsUb,
                                                               LocalTensor<float>& winBufF,
                                                               LocalTensor<float>& tmpScaleF,
                                                               LocalTensor<half>& dstSlabScaleH)
{
    auto* gSlabPtr = UbPtr<uint16_t>(unionGidsUb);
    auto* winBufPtr = UbPtr<float>(winBufF);
    auto* tmpScalePtr = UbPtr<float>(tmpScaleF);
    auto* dstScaleHPtr = UbPtr<half>(dstSlabScaleH);
    auto* scaleGmBytes = GmBytePtr(scaleG);

    const uint32_t countKeys = count * GROUP_TOKENS;
    const uint32_t scanKeys = (countKeys + 127U) & ~127U;
    bool isFirst = true;
    uint32_t wm = winMask;
    while (wm != 0U) {
        const uint32_t w = static_cast<uint32_t>(__builtin_ctz(wm));
        wm &= (wm - 1U);
        const uint32_t winBaseK = (w << 11U) * GROUP_TOKENS;
        const uint32_t remKeys = (winBaseK < capacity) ? (capacity - winBaseK) : 0U;
        const uint32_t winKeys = (remKeys < SCALE_WIN_KEYS) ? remKeys : SCALE_WIN_KEYS;
        if (winKeys > 0U) {
            copy_gm_to_ubuf_align(reinterpret_cast<__ubuf__ uint8_t*>(winBufPtr),
                                  scaleGmBytes + static_cast<uint64_t>(winBaseK) * sizeof(float), 0, 1U,
                                  winKeys * sizeof(float), 0U, 0U, 0U, 0U);
            Fence<HardEvent::MTE2_V>();
            VF_CALL<GatherSlabWindowScalesVF>(gSlabPtr, winBufPtr, tmpScalePtr, count, w, isFirst ? 1U : 0U);
            Fence<HardEvent::V_MTE2>();
            isFirst = false;
        }
    }
    if (!isFirst) {
        PipeBarrier<PIPE_V>();
        VF_CALL<BoostCastScaleF32ToH16VF>(tmpScalePtr, dstScaleHPtr, countKeys, scanKeys);
        PipeBarrier<PIPE_V>();
    }
}

// Wave-3 proven 1D contiguous-run PrefetchV128I8 into 1-slot vL1I8 -> MTE2_MTE1(3U).
// Fast-paths run==1 (common under Gray8) to reduce scalar issue cycles.
__attribute__((noinline)) __aicore__ void PrefetchV128I8(const uint32_t gids[KV_GROUPS], uint32_t tileGroups,
                                                         const GlobalTensor<int8_t>& vG, LocalTensor<int8_t>& vL1I8)
{
    auto* dstBase = reinterpret_cast<__cbuf__ uint8_t*>(vL1I8.GetPhyAddr());
    auto* srcBase = GmBytePtr(vG);
    constexpr uint32_t kGroupBytes = GROUP_TOKENS * DIM; // 1024 B
    for (uint32_t g = 0U; g < tileGroups;) {
        const uint32_t g0 = gids[g];
        if (g + 1U >= tileGroups || gids[g + 1U] != g0 + 1U || ((g0 + 1U) & 31U) == 0U) {
            copy_gm_to_cbuf_align(dstBase + (g << 10U), srcBase + (static_cast<uint64_t>(g0) << 10U), 0, 1U,
                                  kGroupBytes, 0U, 0U, 0U, 0U);
            ++g;
            continue;
        }
        uint32_t run = 2U;
        while (g + run < tileGroups && gids[g + run] == g0 + run && ((g0 + run) & 31U) != 0U) {
            ++run;
        }
        copy_gm_to_cbuf_align(dstBase + (g << 10U), srcBase + (static_cast<uint64_t>(g0) << 10U), 0, 1U, run << 10U, 0U,
                              0U, 0U, 0U);
        g += run;
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
}

// Rare scalar fallback ONLY for diagonal tiles (~1-2 tiles/panel where basePos + 3 > qMinPos).
__attribute__((noinline)) __aicore__ void BuildDiagTileBits64(uint32_t tileStart, uint32_t count, uint32_t validMaskLo,
                                                              uint32_t validMaskHi, uint32_t activeSubs,
                                                              int32_t qMinPos, const LocalTensor<uint16_t>& unionGidsUb,
                                                              const LocalTensor<uint32_t>& unionMasksLoUb,
                                                              const LocalTensor<uint32_t>& unionMasksHiUb,
                                                              LocalTensor<uint16_t>& tileBits16)
{
    const bool hasHi = (activeSubs > NUM_SUB_HALF);
    const auto* gPtr = UbPtr<uint16_t>(unionGidsUb);
    const auto* mLoPtr = UbPtr<uint32_t>(unionMasksLoUb);
    const auto* mHiPtr = UbPtr<uint32_t>(unionMasksHiUb);
    auto* tbPtr = UbPtr<uint16_t>(tileBits16);
#pragma clang loop unroll(disable)
    for (uint32_t g = 0U; g < KV_GROUPS; ++g) {
        const uint32_t idx = tileStart + g;
        const uint32_t c0 = g * GROUP_TOKENS;
        if (idx >= count) {
            for (uint32_t sub = 0U; sub < activeSubs; ++sub) {
                *reinterpret_cast<__ubuf__ uint64_t*>(tbPtr + sub * N_TILE + c0) = 0ULL;
            }
            continue;
        }
        const int32_t gid = static_cast<int32_t>(gPtr[idx]);
        const uint32_t mLo = mLoPtr[idx] & validMaskLo;
        const uint32_t mHi = hasHi ? (mHiPtr[idx] & validMaskHi) : 0U;
        const int32_t basePos = gid * static_cast<int32_t>(GROUP_TOKENS);
        uint32_t mLoTok[GROUP_TOKENS];
        uint32_t mHiTok[GROUP_TOKENS];
        for (uint32_t tok = 0U; tok < GROUP_TOKENS; ++tok) {
            const int32_t minR = basePos + static_cast<int32_t>(tok) - qMinPos;
            uint32_t cLo = 0U;
            if (minR <= 0) {
                cLo = 0xFFFFFFFFU;
            } else if (minR < static_cast<int32_t>(Q_HALF)) {
                cLo = (0xFFFFFFFFU << static_cast<uint32_t>(minR));
            }
            mLoTok[tok] = mLo & cLo;
            if (hasHi) {
                const int32_t minRHi = minR - static_cast<int32_t>(Q_HALF);
                uint32_t cHi = 0U;
                if (minRHi <= 0) {
                    cHi = 0xFFFFFFFFU;
                } else if (minRHi < static_cast<int32_t>(Q_HALF)) {
                    cHi = (0xFFFFFFFFU << static_cast<uint32_t>(minRHi));
                }
                mHiTok[tok] = mHi & cHi;
            }
        }
        for (uint32_t sub = 0U; sub < activeSubs; ++sub) {
            const uint32_t* mSrc = (sub < NUM_SUB_HALF) ? mLoTok : mHiTok;
            const uint32_t sh = (sub & 3U) * Q_SUB;
            const uint64_t v0 = static_cast<uint64_t>((mSrc[0] >> sh) & 0xFFU);
            const uint64_t v1 = static_cast<uint64_t>((mSrc[1] >> sh) & 0xFFU);
            const uint64_t v2 = static_cast<uint64_t>((mSrc[2] >> sh) & 0xFFU);
            const uint64_t v3 = static_cast<uint64_t>((mSrc[3] >> sh) & 0xFFU);
            *reinterpret_cast<__ubuf__ uint64_t*>(tbPtr + sub * N_TILE + c0) = v0 | (v1 << 16U) | (v2 << 32U) |
                                                                               (v3 << 48U);
        }
    }
}

// Direct copy_ubuf_to_gm_align (inline avoids bisheng caller-saved X4/X6 clobber bug across 9-arg CALL in VF loop!).
__aicore__ inline void StoreOutputChunk32(GlobalTensor<half>& outputGm, LocalTensor<half>& outHalf, uint32_t panel,
                                          uint32_t validQ, uint32_t sub, uint32_t ch, uint32_t kvHead, bool tokenMajor,
                                          uint32_t planRows)
{
    const uint32_t qr0 = sub * Q_SUB + ch * 4U;
    if (qr0 >= validQ) {
        return;
    }
    const uint32_t toks = (validQ - qr0 < 4U) ? (validQ - qr0) : 4U;
    auto* dstBase = GmBytePtr(outputGm);
    auto* srcBase = reinterpret_cast<__ubuf__ uint8_t*>(outHalf.GetPhyAddr());
    if (tokenMajor) {
        const uint64_t dstOffB = (static_cast<uint64_t>(panel + qr0) * (2U * GQA) + kvHead * GQA) * DIM * sizeof(half);
        copy_ubuf_to_gm_align(dstBase + dstOffB, srcBase, 0, static_cast<uint16_t>(toks), GQA * DIM * sizeof(half), 0U,
                              GQA * DIM * sizeof(half));
    } else {
        // P1-2 fix: per-head 64-bit addressing avoids uint16_t dstStride overflow when planRows > 4096!
        constexpr uint32_t kHeadBytes = DIM * sizeof(half);                    // 512 B
        constexpr uint32_t kTokSrcGapBlocks = (GQA - 1U) * (kHeadBytes / 32U); // 112 blocks
        for (uint32_t h = 0U; h < GQA; ++h) {
            const uint64_t dstOffB = (static_cast<uint64_t>(h) * planRows + (panel + qr0)) * kHeadBytes;
            copy_ubuf_to_gm_align(dstBase + dstOffB, srcBase + h * kHeadBytes, 0, static_cast<uint16_t>(toks),
                                  kHeadBytes, kTokSrcGapBlocks, 0U);
        }
    }
}

struct QkLaunchCtx {
    LocalTensor<int8_t> qL1;
    LocalTensor<int8_t> qL0_0;
    LocalTensor<int8_t> qL0_1;
    LocalTensor<int8_t> bL0I8;
    LocalTensor<int32_t> cL0Qk_0;
    LocalTensor<int32_t> cL0Qk_1;
};

// Cube-only compacted + L0A double-buffered QK launcher into 128 KiB double-buffered L0C (`cL0Qk_0` / `cL0Qk_1`).
// Uses ZZ contiguous-pair qL1 ([plane][pair][kBlock=0..7][16x32B]) -> 1..2 sequential srcStride=1 loads per plane!
__attribute__((noinline)) __aicore__ void LaunchQkCube(const QkLaunchCtx& ctx, const SubTileInfo& st, uint32_t cSl,
                                                       uint32_t qSl, bool qL0Used[2], bool cL0QkUsed[2])
{
    const uint32_t mEff = static_cast<uint32_t>(st.nPairs) * QSA_FRAC;
    auto curQL0 = (qSl == 0U) ? ctx.qL0_0 : ctx.qL0_1;
    auto curCL0 = (cSl == 0U) ? ctx.cL0Qk_0 : ctx.cL0Qk_1;
    const uint32_t qSubBase = static_cast<uint32_t>(st.sub) * qwen4_qk::kPlanes * M_SUB * DIM;

    auto* qL1Base = reinterpret_cast<__cbuf__ uint8_t*>(ctx.qL1.GetPhyAddr()) + qSubBase;
    auto* curQL0Base = reinterpret_cast<__ca__ uint8_t*>(curQL0.GetPhyAddr());
    constexpr uint32_t kPairBytes = QSA_FRAC * DIM; // 4096 B = 8 contiguous 512B fractals
    constexpr uint32_t kPlaneBytes = M_SUB * DIM;   // 16384 B
    if (qL0Used[qSl]) {
        WaitFlag2<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(qSl);
        qL0Used[qSl] = false;
    }
    if (st.pairMask == 0xFU) {
        load_cbuf_to_ca(curQL0Base, qL1Base, 0U, 32U, 1U, 0U, 0U, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        load_cbuf_to_ca(curQL0Base + kPlaneBytes, qL1Base + kPlaneBytes, 0U, 32U, 1U, 0U, 0U, inc);
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    } else {
        {
            uint32_t pm = st.pairMask;
            uint32_t cPair = 0U;
            while (pm != 0U) {
                const uint32_t p0 = static_cast<uint32_t>(__builtin_ctz(pm));
                uint32_t run = 1U;
                while (((pm >> (p0 + run)) & 1U) != 0U) {
                    ++run;
                }
                load_cbuf_to_ca(curQL0Base + cPair * kPairBytes, qL1Base + p0 * kPairBytes, 0U,
                                static_cast<uint8_t>(run * 8U), 1U, 0U, 0U, inc);
                cPair += run;
                pm &= ~(((1U << run) - 1U) << p0);
            }
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        }
        {
            uint32_t pm = st.pairMask;
            uint32_t cPair = 0U;
            while (pm != 0U) {
                const uint32_t p0 = static_cast<uint32_t>(__builtin_ctz(pm));
                uint32_t run = 1U;
                while (((pm >> (p0 + run)) & 1U) != 0U) {
                    ++run;
                }
                load_cbuf_to_ca(curQL0Base + kPlaneBytes + cPair * kPairBytes, qL1Base + kPlaneBytes + p0 * kPairBytes,
                                0U, static_cast<uint8_t>(run * 8U), 1U, 0U, 0U, inc);
                cPair += run;
                pm &= ~(((1U << run) - 1U) << p0);
            }
            set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        }
    }

    MmadParams qkMul{};
    qkMul.m = mEff;
    qkMul.n = N_TILE;
    qkMul.k = DIM;
    qkMul.cmatrixInitVal = true;

    if (cL0QkUsed[cSl]) {
        WaitFlag2<PIPE_FIX, PIPE_M, EVENT_ID0, EVENT_ID1>(cSl);
        cL0QkUsed[cSl] = false;
    }
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    Mmad(curCL0[0], curQL0[0], ctx.bL0I8, qkMul);
    if (mEff == QSA_FRAC) {
        PipeBarrier<PIPE_M>();
    }
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    Mmad(curCL0[QK_PLANE_ELEMS], curQL0[M_SUB * DIM], ctx.bL0I8, qkMul);
    SetFlag2<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(qSl);
    qL0Used[qSl] = true;
    SetFlag2<PIPE_M, PIPE_FIX, EVENT_ID0, EVENT_ID1>(cSl);
}

// Direct L0C->UB QK drain helper.
__aicore__ inline void DrainQkL0CToUb(const SubTileInfo& st, uint32_t cSl, LocalTensor<half>& rawQk,
                                      LocalTensor<int32_t>& cL0Qk_0, LocalTensor<int32_t>& cL0Qk_1, bool cL0QkUsed[2])
{
    auto curCL0 = (cSl == 0U) ? cL0Qk_0 : cL0Qk_1;
    const uint32_t mEff = static_cast<uint32_t>(st.nPairs) * QSA_FRAC;
    const uint32_t pe = mEff * N_TILE;
    const uint64_t geom = (static_cast<uint64_t>(mEff * QSA_FRAC) << 32U) | (static_cast<uint64_t>(mEff) << 16U) |
                          (static_cast<uint64_t>(N_TILE) << 4U);
    const uint64_t conv = (kQkDeqF16NzMode << 32U) | static_cast<uint64_t>(mEff);
    WaitFlag2<PIPE_M, PIPE_FIX, EVENT_ID0, EVENT_ID1>(cSl);
    copy_matrix_cc_to_ub(UbPtr<half>(rawQk), reinterpret_cast<__cc__ int32_t*>(curCL0[0].GetPhyAddr()), geom, conv);
    copy_matrix_cc_to_ub(UbPtr<half>(rawQk[pe]), reinterpret_cast<__cc__ int32_t*>(curCL0[QK_PLANE_ELEMS].GetPhyAddr()),
                         geom, conv);
    SetFlag2<PIPE_FIX, PIPE_M, EVENT_ID0, EVENT_ID1>(cSl);
    cL0QkUsed[cSl] = true;
    set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
}

struct FlushCtx {
    __cc__ half* pvL0C_0;
    __cc__ half* pvL0C_1;
    __ubuf__ half* rawQk;
    __ubuf__ float* oChunkUb;
    __cbuf__ float* oAccL1;
    __ubuf__ float* alphaUb;
    uint8_t* tokHasData;
};

struct FlushState {
    uint32_t oSlotCur;
    bool pvL0CUsed[2];
    bool oAccBusyMTE1[3];
    bool oAccBusyMTE3V[3];
    bool pvUbBusyV[2];
};

// 3-slot rolling Direct L0C->UB PV drain + per-token MTE1/MTE3 8-row half-pair skip FP32 FMA oAccL1 flush!
// Noinline with 4 register args eliminates 2x 2.5 KiB inlining & stack spills in main; fast-paths full 4-pair 0xFF!
__attribute__((noinline)) __aicore__ void RunFlushSubDirect(const FlushCtx& ctx, const SubTileInfo& st, uint32_t pvSl,
                                                            FlushState& fs)
{
    constexpr uint32_t CH16_ELEMS = 16U * DIM;
    constexpr uint32_t CH8_ELEMS = 8U * DIM;
    constexpr uint16_t kCh16Blocks = static_cast<uint16_t>((CH16_ELEMS * sizeof(float)) / 32U);
    constexpr uint16_t kCh8Blocks = static_cast<uint16_t>((CH8_ELEMS * sizeof(float)) / 32U);
    constexpr uint64_t kGeomPv16 = (static_cast<uint64_t>(DIM) << 32U) | (static_cast<uint64_t>(16U) << 16U) |
                                   (static_cast<uint64_t>(DIM) << 4U);

    const uint32_t sub = st.sub;
    const uint32_t mEff = static_cast<uint32_t>(st.nPairs) * QSA_FRAC;
    const uint8_t prevTok = ctx.tokHasData[sub];
    ctx.tokHasData[sub] = static_cast<uint8_t>(prevTok | st.tokMask);

    const uint64_t convPv = (kPvNoQuantNdMode << 32U) | static_cast<uint64_t>(mEff);
    __cc__ half* curPvPtr = (pvSl == 0U) ? ctx.pvL0C_0 : ctx.pvL0C_1;
    __cbuf__ float* oSubL1Ptr = ctx.oAccL1 + sub * M_SUB * DIM;
    __ubuf__ float* alphaSubPtr = ctx.alphaUb + sub * M_SUB;

    if (st.tokMask == 0xFFU && prevTok == 0xFFU) {
        // Hot branchless 4-pair full-accum fast path (~55%+ of calls under Gray8!)
        WaitFlag2<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(pvSl);
        if (fs.pvUbBusyV[0]) {
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
            fs.pvUbBusyV[0] = false;
        }
        copy_matrix_cc_to_ub(ctx.rawQk, curPvPtr, kGeomPv16, convPv);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
        {
            const uint32_t o0 = fs.oSlotCur;
            if (fs.oAccBusyMTE1[o0]) {
                WaitFlag3<PIPE_MTE3, PIPE_MTE1, EVENT_ID4, EVENT_ID5, EVENT_ID6>(o0);
                fs.oAccBusyMTE1[o0] = false;
            }
            copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(ctx.oChunkUb + o0 * CH16_ELEMS),
                              reinterpret_cast<__cbuf__ void*>(oSubL1Ptr), 0, 1U, kCh16Blocks, 0U, 0U);
            SetFlag3<PIPE_MTE1, PIPE_V, EVENT_ID3, EVENT_ID4, EVENT_ID5>(o0);
        }

        for (uint32_t cPair = 0U; cPair < 4U; ++cPair) {
            const uint32_t b = cPair & 1U;
            const uint32_t bNxt = b ^ 1U;
            const uint32_t oCur = fs.oSlotCur;
            const uint32_t oNxt = (oCur == 2U) ? 0U : (oCur + 1U);

            if (cPair < 3U) {
                if (fs.pvUbBusyV[bNxt]) {
                    WaitFlag2<PIPE_V, PIPE_FIX, EVENT_ID6, EVENT_ID7>(bNxt);
                    fs.pvUbBusyV[bNxt] = false;
                }
                copy_matrix_cc_to_ub(ctx.rawQk + bNxt * CH16_ELEMS, curPvPtr + (cPair + 1U) * 256U, kGeomPv16, convPv);
                if (cPair == 2U) {
                    SetFlag2<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(pvSl);
                    fs.pvL0CUsed[pvSl] = true;
                }
                SetFlag2<PIPE_FIX, PIPE_V, EVENT_ID6, EVENT_ID7>(bNxt);
                if (fs.oAccBusyMTE1[oNxt]) {
                    WaitFlag3<PIPE_MTE3, PIPE_MTE1, EVENT_ID4, EVENT_ID5, EVENT_ID6>(oNxt);
                    fs.oAccBusyMTE1[oNxt] = false;
                }
                copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(ctx.oChunkUb + oNxt * CH16_ELEMS),
                                  reinterpret_cast<__cbuf__ void*>(oSubL1Ptr + (cPair + 1U) * CH16_ELEMS), 0, 1U,
                                  kCh16Blocks, 0U, 0U);
                SetFlag3<PIPE_MTE1, PIPE_V, EVENT_ID3, EVENT_ID4, EVENT_ID5>(oNxt);
            }

            if (fs.oAccBusyMTE3V[oCur]) {
                WaitFlag3<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5, EVENT_ID6>(oCur);
                fs.oAccBusyMTE3V[oCur] = false;
            }
            WaitFlag2<PIPE_FIX, PIPE_V, EVENT_ID6, EVENT_ID7>(b);
            WaitFlag3<PIPE_MTE1, PIPE_V, EVENT_ID3, EVENT_ID4, EVENT_ID5>(oCur);
            __ubuf__ float* curOC = ctx.oChunkUb + oCur * CH16_ELEMS;
            VF_CALL<FlushChunk16AccumVF>(curOC, ctx.rawQk + b * CH16_ELEMS, alphaSubPtr + cPair * 16U);
            SetFlag2<PIPE_V, PIPE_FIX, EVENT_ID6, EVENT_ID7>(b);
            fs.pvUbBusyV[b] = true;

            SetFlag3<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5, EVENT_ID6>(oCur);
            WaitFlag3<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5, EVENT_ID6>(oCur);
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(oSubL1Ptr + cPair * CH16_ELEMS),
                              reinterpret_cast<__ubuf__ void*>(curOC), 0, 1U, kCh16Blocks, 0U, 0U);
            if (fs.oAccBusyMTE1[oCur]) {
                WaitFlag3<PIPE_MTE3, PIPE_MTE1, EVENT_ID4, EVENT_ID5, EVENT_ID6>(oCur);
                fs.oAccBusyMTE1[oCur] = false;
            }
            SetFlag3<PIPE_MTE3, PIPE_MTE1, EVENT_ID4, EVENT_ID5, EVENT_ID6>(oCur);
            SetFlag3<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5, EVENT_ID6>(oCur);
            fs.oAccBusyMTE1[oCur] = true;
            fs.oAccBusyMTE3V[oCur] = true;
            fs.oSlotCur = oNxt;
        }
        return;
    }

    uint8_t pList[4];
    uint8_t pModes[4];
    uint32_t nP = 0U;
    const uint8_t pMask = st.pairMask;
    for (uint32_t p = 0U; p < 4U; ++p) {
        if ((pMask & (1U << p)) != 0U) {
            const uint32_t b0 = 1U << (p * 2U);
            const uint32_t b1 = 1U << (p * 2U + 1U);
            const uint32_t m0 = ((st.tokMask & b0) != 0U) ? (((prevTok & b0) == 0U) ? 1U : 2U) : 0U;
            const uint32_t m1 = ((st.tokMask & b1) != 0U) ? (((prevTok & b1) == 0U) ? 1U : 2U) : 0U;
            pList[nP] = static_cast<uint8_t>(p);
            pModes[nP] = static_cast<uint8_t>(m0 | (m1 << 2U));
            ++nP;
        }
    }

    auto preloadOAcc = [&](uint32_t p, uint32_t modes, uint32_t oSlot) __aicore__ {
        const uint32_t m0 = modes & 3U;
        const uint32_t m1 = (modes >> 2U) & 3U;
        if (m0 != 2U && m1 != 2U) {
            return;
        }
        if (fs.oAccBusyMTE1[oSlot]) {
            WaitFlag3<PIPE_MTE3, PIPE_MTE1, EVENT_ID4, EVENT_ID5, EVENT_ID6>(oSlot);
            fs.oAccBusyMTE1[oSlot] = false;
        }
        auto* dstBase = ctx.oChunkUb + oSlot * CH16_ELEMS;
        auto* srcBase = oSubL1Ptr + p * CH16_ELEMS;
        if (m0 == 2U && m1 == 2U) {
            copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(dstBase), reinterpret_cast<__cbuf__ void*>(srcBase), 0,
                              1U, kCh16Blocks, 0U, 0U);
        } else if (m0 == 2U) {
            copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(dstBase), reinterpret_cast<__cbuf__ void*>(srcBase), 0,
                              1U, kCh8Blocks, 0U, 0U);
        } else {
            copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(dstBase + CH8_ELEMS),
                              reinterpret_cast<__cbuf__ void*>(srcBase + CH8_ELEMS), 0, 1U, kCh8Blocks, 0U, 0U);
        }
        SetFlag3<PIPE_MTE1, PIPE_V, EVENT_ID3, EVENT_ID4, EVENT_ID5>(oSlot);
    };

    WaitFlag2<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(pvSl);
    if (fs.pvUbBusyV[0]) {
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
        fs.pvUbBusyV[0] = false;
    }
    copy_matrix_cc_to_ub(ctx.rawQk, curPvPtr, kGeomPv16, convPv);
    if (nP == 1U) {
        SetFlag2<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(pvSl);
        fs.pvL0CUsed[pvSl] = true;
    }
    set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
    preloadOAcc(pList[0], pModes[0], fs.oSlotCur);

    for (uint32_t cPair = 0U; cPair < nP; ++cPair) {
        const uint32_t p = pList[cPair];
        const uint32_t modes = pModes[cPair];
        const uint32_t m0 = modes & 3U;
        const uint32_t m1 = (modes >> 2U) & 3U;
        const uint32_t b = cPair & 1U;
        const uint32_t bNxt = b ^ 1U;
        const uint32_t oCur = fs.oSlotCur;
        const uint32_t oNxt = (oCur == 2U) ? 0U : (oCur + 1U);

        if (cPair + 1U < nP) {
            if (fs.pvUbBusyV[bNxt]) {
                WaitFlag2<PIPE_V, PIPE_FIX, EVENT_ID6, EVENT_ID7>(bNxt);
                fs.pvUbBusyV[bNxt] = false;
            }
            copy_matrix_cc_to_ub(ctx.rawQk + bNxt * CH16_ELEMS, curPvPtr + (cPair + 1U) * 256U, kGeomPv16, convPv);
            if (cPair + 2U == nP) {
                SetFlag2<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(pvSl);
                fs.pvL0CUsed[pvSl] = true;
            }
            SetFlag2<PIPE_FIX, PIPE_V, EVENT_ID6, EVENT_ID7>(bNxt);
            preloadOAcc(pList[cPair + 1U], pModes[cPair + 1U], oNxt);
        }

        if (fs.oAccBusyMTE3V[oCur]) {
            WaitFlag3<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5, EVENT_ID6>(oCur);
            fs.oAccBusyMTE3V[oCur] = false;
        }
        WaitFlag2<PIPE_FIX, PIPE_V, EVENT_ID6, EVENT_ID7>(b);
        if (m0 == 2U || m1 == 2U) {
            WaitFlag3<PIPE_MTE1, PIPE_V, EVENT_ID3, EVENT_ID4, EVENT_ID5>(oCur);
        }
        __ubuf__ float* curOC = ctx.oChunkUb + oCur * CH16_ELEMS;
        __ubuf__ half* curPvUb = ctx.rawQk + b * CH16_ELEMS;
        if (modes == 0xAU) {
            VF_CALL<FlushChunk16AccumVF>(curOC, curPvUb, alphaSubPtr + p * 16U);
        } else {
            VF_CALL<FlushChunk16MixedVF>(curOC, curPvUb, alphaSubPtr + p * 16U, modes);
        }
        SetFlag2<PIPE_V, PIPE_FIX, EVENT_ID6, EVENT_ID7>(b);
        fs.pvUbBusyV[b] = true;

        SetFlag3<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5, EVENT_ID6>(oCur);
        WaitFlag3<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5, EVENT_ID6>(oCur);
        auto* dstSt = oSubL1Ptr + p * CH16_ELEMS;
        if (m0 != 0U && m1 != 0U) {
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(dstSt), reinterpret_cast<__ubuf__ void*>(curOC), 0, 1U,
                              kCh16Blocks, 0U, 0U);
        } else if (m0 != 0U) {
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(dstSt), reinterpret_cast<__ubuf__ void*>(curOC), 0, 1U,
                              kCh8Blocks, 0U, 0U);
        } else {
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(dstSt + CH8_ELEMS),
                              reinterpret_cast<__ubuf__ void*>(curOC + CH8_ELEMS), 0, 1U, kCh8Blocks, 0U, 0U);
        }
        if (fs.oAccBusyMTE1[oCur]) {
            WaitFlag3<PIPE_MTE3, PIPE_MTE1, EVENT_ID4, EVENT_ID5, EVENT_ID6>(oCur);
            fs.oAccBusyMTE1[oCur] = false;
        }
        SetFlag3<PIPE_MTE3, PIPE_MTE1, EVENT_ID4, EVENT_ID5, EVENT_ID6>(oCur);
        SetFlag3<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5, EVENT_ID6>(oCur);
        fs.oAccBusyMTE1[oCur] = true;
        fs.oAccBusyMTE3V[oCur] = true;
        fs.oSlotCur = oNxt;
    }
}
} // namespace

extern "C" __global__ __aicore__ void qsa_sparse_attn_prefill_local_lm(GM_ADDR query, GM_ADDR packedKey,
                                                                       GM_ADDR keyScale, GM_ADDR anchor, GM_ADDR value,
                                                                       GM_ADDR maskAddr, GM_ADDR validKvLength,
                                                                       GM_ADDR freshKey, GM_ADDR freshValue,
                                                                       GM_ADDR kvSync, GM_ADDR result,
                                                                       GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    REGISTER_TILING_DEFAULT(Qwen4FoldK8HalfContext128KTiling);
    static_assert(sizeof(Qwen4FoldK8HalfContext128KTiling) % 8U == 0U, "Tiling struct must be 8B aligned");
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(kvSync);
    static_cast<void>(workspace);
    if (GetBlockIdx() != 0U) {
        return;
    }
    if (plan.capacity < qwen4_qk::kMinCapacity || plan.capacity > qwen4_qk::kMaxCapacity ||
        (plan.capacity % qwen4_qk::kCapacityAlign) != 0U) {
        return;
    }
    if (query == nullptr || maskAddr == nullptr || validKvLength == nullptr || anchor == nullptr || result == nullptr) {
        return;
    }

    InitSocState();

    const uint32_t capacity = plan.capacity;
    const bool tokenMajor = (plan.layoutFlags & qwen4_fold_flags::kTokenMajor) != 0U;
    const bool compactMask = (plan.layoutFlags & qwen4_fold_flags::kCompactMask) != 0U;

    uint32_t valid = 0U;
    uint32_t prefix = 0U;
    uint32_t live = 0U;
    Qwen4ReadControlScalars(validKvLength, anchor, capacity, valid, prefix, live);
    if (prefix > valid || live > plan.parentRows || live != valid - prefix) {
        return;
    }
    if (!compactMask && valid > plan.maskWords * (qwen4_qsa::kGroupsPerWord * GROUP_TOKENS)) {
        return;
    }
    if (prefix == 0U && live > 0U && (freshKey == nullptr || freshValue == nullptr)) {
        return;
    }
    if (prefix > 0U && valid > 0U && (packedKey == nullptr || keyScale == nullptr || value == nullptr)) {
        return;
    }

    if (prefix == 0U && live > 0U && live <= plan.parentRows && plan.parentRows >= 16U && plan.parentRows <= 8192U &&
        (compactMask || plan.maskWords >= 64U)) {
        FirstPanel::Run(query, freshKey, freshValue, maskAddr, result, plan, live);
        return;
    }
    if (valid > 0U && plan.queryOffset >= live) {
        return;
    }

    const uint32_t kvStart = tokenMajor ? 0U : (plan.queryHeadBase / GQA);
    const uint32_t kvEnd = tokenMajor ? 2U : (kvStart + 1U);

    GlobalTensor<half> outputGm;
    GlobalTensor<int32_t> maskGm;
    GlobalTensor<uint16_t> maskGm16;
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(result),
                             static_cast<uint64_t>(tokenMajor ? (2U * GQA) : GQA) * plan.rows * DIM);
    maskGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(maskAddr),
                           static_cast<uint64_t>(plan.parentRows) * plan.maskWords);
    maskGm16.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(maskAddr),
                             static_cast<uint64_t>(plan.parentRows) * TOPK_POOLS);

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    qwen4_qk::QueryEncodePanel encoder;
    encoder.Init(query, plan.parentRows, plan.queryHeadBase, tokenMajor);

    // L1: 1016.0 KiB <= 1024 KiB (Q_BLOCK=64, 100% FP32 oAccL1, 1x16 KiB vL1Half, qScaleL1 aliases pL1!)
    //     Legacy bitmask aliases unionGidsL1_32/unionMasksL1_32 in unused upper oAccL1[256..512 KiB)!
    auto qL1 = l1.Alloc<TPosition::A1, int8_t, NUM_SUB * qwen4_qk::kPlanes * M_SUB * DIM>(); // 256 KiB (8 * 32 KiB)
    auto kL1 = l1.Alloc<TPosition::B1, int8_t, K_TILE_BYTES>();                              //  32 KiB (1-slot)
    auto vL1I8 = l1.Alloc<TPosition::B1, int8_t, V_TILE_BYTES>();                            //  32 KiB (1-slot)
    auto vL1Half = l1.Alloc<TPosition::B1, half, 32U * DIM>();                               //  16 KiB (1-slot)
    auto oAccL1 = l1.Alloc<TPosition::C1, float, NUM_SUB * M_SUB * DIM>();                   // 512 KiB (8 * 64K FP32!)
    auto pL1 = l1.Alloc<TPosition::A1, half, NUM_SUB * M_SUB * N_TILE>();                    // 128 KiB (8 * 16K NZ!)
    auto qScaleL1 = pL1.ReinterpretCast<float>();                                            //   2 KiB (aliases pL1)
    auto unionGidsL1_64 = l1.Alloc<TPosition::A1, uint16_t, L1_UNION_CAP64>();               //   8 KiB (4096 u16)
    auto unionMasksLoL1_64 = l1.Alloc<TPosition::A1, uint32_t, L1_UNION_CAP64>();            //  16 KiB (4096 u32)
    auto unionMasksHiL1_64 = l1.Alloc<TPosition::A1, uint32_t, L1_UNION_CAP64>();            //  16 KiB (4096 u32)
    auto unionGidsL1_32 = oAccL1[NUM_SUB_HALF * M_SUB * DIM].ReinterpretCast<uint16_t>();
    auto unionMasksL1_32 = oAccL1[NUM_SUB_HALF * M_SUB * DIM + MAX_MERGED_ALIGNED / 2U].ReinterpretCast<uint32_t>();
    constexpr uint32_t kL1TotalBytes = NUM_SUB * qwen4_qk::kPlanes * M_SUB * DIM * sizeof(int8_t) +
                                       K_TILE_BYTES * sizeof(int8_t) + V_TILE_BYTES * sizeof(int8_t) +
                                       32U * DIM * sizeof(half) + NUM_SUB * M_SUB * DIM * sizeof(float) +
                                       NUM_SUB * M_SUB * N_TILE * sizeof(half) +
                                       L1_UNION_CAP64 * (sizeof(uint16_t) + 2U * sizeof(uint32_t));
    static_assert(kL1TotalBytes <= 1024U * 1024U, "QSA L1 allocation exceeds 1024 KiB");
    static_assert(NUM_SUB * M_SUB * sizeof(float) <= NUM_SUB * M_SUB * N_TILE * sizeof(half),
                  "qScaleL1 alias exceeds pL1");
    static_assert(
        (MAX_MERGED_ALIGNED / 2U + MAX_MERGED_ALIGNED) * sizeof(uint32_t) <= NUM_SUB_HALF * M_SUB * DIM * sizeof(float),
        "32-tok fallback union exceeds upper oAccL1");

    // L0A: 64 KiB shared (Phase A: 2x32 KiB qL0, Phase B: 2x16 KiB pL0)
    // L0B: 64 KiB
    // L0C: 128 KiB aliased: Phase A uses 2x64 KiB cL0Qk_0/1; Phase B uses 2x32 KiB pvL0C_0/1 in [64..128 KiB)
    //      so QK(t+1, 0) in cL0Qk_0 [0..64 KiB) overlaps 100% with last PV drain from pvL0C [64..128 KiB)!
    auto l0aAll = l0a.Alloc<TPosition::A2, int8_t, 65536U>();                // 64 KiB
    auto qL0_0 = l0aAll[0U];                                                 // 32 KiB
    auto qL0_1 = l0aAll[32768U];                                             // 32 KiB
    auto pL0_0 = l0aAll[0U].ReinterpretCast<half>();                         // 16 KiB
    auto pL0_1 = l0aAll[16384U].ReinterpretCast<half>();                     // 16 KiB
    auto bL0H = l0b.Alloc<TPosition::B2, half, N_TILE * DIM>();              // 64 KiB
    auto bL0I8 = bL0H.ReinterpretCast<int8_t>();                             // 32 KiB
    auto l0cAll = l0c.Alloc<TPosition::CO1, int32_t, 4U * QK_PLANE_ELEMS>(); // 128 KiB
    auto cL0Qk_0 = l0cAll[0U];                                               // [0..64 KiB)
    auto cL0Qk_1 = l0cAll[2U * QK_PLANE_ELEMS];                              // [64..128 KiB)
    auto pvL0C_0 = l0cAll[2U * QK_PLANE_ELEMS].ReinterpretCast<half>();      // [64..96 KiB)
    auto pvL0C_1 = l0cAll[3U * QK_PLANE_ELEMS].ReinterpretCast<half>();      // [96..128 KiB)
    static_assert(65536U <= 64U * 1024U, "QSA L0A exceeds 64 KiB");
    static_assert(N_TILE * DIM * sizeof(half) <= 64U * 1024U, "QSA L0B exceeds 64 KiB");
    static_assert(4U * QK_PLANE_ELEMS * sizeof(int32_t) <= 128U * 1024U, "QSA L0C exceeds 128 KiB");

    // UB: 118.0 KiB resident in Phase 2 (128 KiB total work pool shared with union build & Q encode, all 256B aligned)
    //     kScExpH, vScExpH, and kMExp are eliminated via native dav-l300 DIST_BLK direct loads (6 KiB UB saved!)
    constexpr uint32_t UB_FLOATS = 32768U;
    auto work = ub.Alloc<TPosition::VECCALC, float, UB_FLOATS>();
    auto rawQk = work.ReinterpretCast<half>();            // [0..32 KiB)     (64x256 f16 / 2xQK / 2xVHalf)
    auto oChunkUb = work[8192U];                          // [32..80 KiB)    (3x16x256 f32 Phase B / Finalize)
    auto sAndP_0 = work[8192U].ReinterpretCast<half>();   // [32..48 KiB)    (64x128 f16 NZ slot 0)
    auto sAndP_1 = work[12288U].ReinterpretCast<half>();  // [48..64 KiB)    (64x128 f16 NZ slot 1)
    auto vI8Tmp = work[16384U].ReinterpretCast<int8_t>(); // [64..80 KiB)    (2x32x256 int8, disjoint from sAndP[2]!)
    auto unionGidsUb = work[20480U].ReinterpretCast<uint16_t>();    // [80..82 KiB)    (1024 u16)
    auto unionMasksLoUb = work[20992U].ReinterpretCast<uint32_t>(); // [82..86 KiB)    (1024 u32)
    auto unionMasksHiUb = work[22016U].ReinterpretCast<uint32_t>(); // [86..90 KiB)    (1024 u32)
    auto qScaleUb = work[23040U];                                   // [90..92 KiB)    (512 f32, metaBase + 0)
    auto mScaleUb = work[23552U];                                   // [92..94 KiB)    (512 f32, metaBase + 512)
    auto lAccUb = work[24064U];                                     // [94..96 KiB)    (512 f32, metaBase + 1024)
    auto alphaUb = work[24576U];                                    // [96..98 KiB)    (512 f32, metaBase + 1536)
    auto smScratchUb = work[25088U];                                // [98..99 KiB)    (256 f32, metaBase + 2048)
    auto tileBits16 = work[25344U].ReinterpretCast<uint16_t>();     // [99..101 KiB)   (8x128 u16)
    auto slabKScaleH = work[27648U].ReinterpretCast<half>();        // [108..116 KiB)  (4096 f16 = 8 KiB)
    auto slabVScaleH = work[29696U].ReinterpretCast<half>();        // [116..124 KiB)  (4096 f16 = 8 KiB)
    static_assert((29696U * sizeof(float) + SLAB_UNION * GROUP_TOKENS * sizeof(half)) <= 128U * 1024U,
                  "Phase 2 UB exceeds 128 KiB");

    if (valid == 0U) {
        auto zeroTile = work.ReinterpretCast<half>();
        auto* zPtr = UbPtr<half>(zeroTile);
        VF_CALL<ZeroHalf256VF>(zPtr);
        Fence<HardEvent::V_MTE3>();
        const uint32_t totalRows = (tokenMajor ? (2U * GQA) : GQA) * plan.rows;
        auto* outZeroGm = GmBytePtr(outputGm);
        for (uint32_t row = 0U; row < totalRows; ++row) {
            copy_ubuf_to_gm_align(outZeroGm + static_cast<uint64_t>(row) * DIM * sizeof(half),
                                  reinterpret_cast<__ubuf__ uint8_t*>(zPtr), 0, 1U, DIM * sizeof(half), 0U, 0U);
        }
        Fence<HardEvent::MTE3_V>();
        return;
    }

    const QkLaunchCtx qkCtx{qL1, qL0_0, qL0_1, bL0I8, cL0Qk_0, cL0Qk_1};

    LoadData2DParams loadK{};
    loadK.repeatTimes = K_TILE_BYTES / 512U;
    loadK.srcStride = 1;

    LoadData2dTransposeParams loadV{};
    loadV.repeatTimes = DIM / QSA_FRAC;
    loadV.srcStride = 2U;

    Nd2NzParams vChunkNd2Nz{};
    vChunkNd2Nz.ndNum = 1U;
    vChunkNd2Nz.nValue = 32U;
    vChunkNd2Nz.dValue = DIM;
    vChunkNd2Nz.srcDValue = DIM;
    vChunkNd2Nz.dstNzC0Stride = 32U;
    vChunkNd2Nz.dstNzNStride = 1U;

    // Configure Fixpipe SPRs ONCE for all prefix > 0 direct L0C->UB transfers!
    set_quant_pre(0x39800000ULL); // 2^-12 DEQF16 scalar for QK
    set_loop3_para(1ULL);         // ndNum = 1 for PV ROW_MAJOR
    PipeBarrier<PIPE_FIX>();

    // Streaming-batch Q_BLOCK=64 (100% lossless across 8K..256K with ZERO fallback to Q_BLOCK=32!).
    // Single-batch panels (totalUnion <= 3968) build & reorder ONCE in L1 and share across both KV heads!
    // Multi-batch panels (totalUnion > 3968, e.g. 48K/128K) stream <=3968-group batches while keeping Q in qL1!
    for (uint32_t panel = 0U; panel < plan.rows;) {
        const uint32_t absoluteRow = plan.queryOffset + panel;
        if (absoluteRow >= live) {
            break;
        }
        const uint32_t stepCap = compactMask ? Q_BLOCK : Q_HALF;
        const uint32_t blockRows = (plan.rows - panel < stepCap) ? (plan.rows - panel) : stepCap;
        const uint32_t validQ = (live - absoluteRow < blockRows) ? (live - absoluteRow) : blockRows;
        const bool use64 = (validQ > Q_HALF);
        const uint32_t activeSubs = (validQ + Q_SUB - 1U) / Q_SUB;
        const uint32_t validMaskLo = (validQ >= Q_HALF) ? 0xFFFFFFFFU : ((1U << validQ) - 1U);
        const uint32_t validMaskHi = (validQ <= Q_HALF) ?
                                         0U :
                                         ((validQ >= Q_BLOCK) ? 0xFFFFFFFFU : ((1U << (validQ - Q_HALF)) - 1U));
        const int32_t qMinPos = static_cast<int32_t>(prefix + absoluteRow);

        auto curUnionGidsL1 = compactMask ? unionGidsL1_64 : unionGidsL1_32;
        auto curUnionMasksLoL1 = compactMask ? unionMasksLoL1_64 : unionMasksL1_32;
        auto* curUnionGidsL1Ptr = CbufPtr<uint16_t>(curUnionGidsL1);
        auto* curUnionMasksLoL1Ptr = CbufPtr<uint32_t>(curUnionMasksLoL1);
        auto* unionMasksHiL1Ptr = CbufPtr<uint32_t>(unionMasksHiL1_64);

        bool sharedSingleBatch = false;
        uint32_t sharedUnion = 0U;
        uint32_t sharedNumBuckets = 0U;
        uint32_t sharedBktStart[2] = {0U, 0U};
        uint32_t sharedBktLen[2] = {0U, 0U};
        bool sharedBktNonDiag[2] = {false, false};

        for (uint32_t kvHead = kvStart; kvHead < kvEnd; ++kvHead) {
            const uint64_t cap64 = static_cast<uint64_t>(capacity);
            const uint64_t kvValOff = static_cast<uint64_t>(kvHead) * cap64;
            GlobalTensor<int8_t> kG, vG;
            GlobalTensor<float> kScaleG, vScaleG;
            kG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packedKey) + kvValOff * DIM, cap64 * DIM);
            kScaleG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(keyScale) + kvValOff, cap64);
            vG.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(value) + kvValOff * DIM, cap64 * DIM);
            vScaleG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(keyScale) + (2ULL * cap64 + kvValOff), cap64);

            uint8_t tokHasData[NUM_SUB] = {0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
            bool zeroPanelDone = false;
            uint32_t curWin = 0U;
            uint32_t curCBase = 0U;

            for (uint32_t batch = 0U;; ++batch) {
                uint32_t totalUnion = 0U;
                uint32_t nextWin = 0U;
                uint32_t nextCBase = 0U;
                bool batchDone = true;
                uint32_t bktStart[2] = {0U, 0U};
                uint32_t bktLen[2] = {0U, 0U};
                bool bktNonDiag[2] = {false, false};
                uint32_t numBuckets = 0U;

                if (kvHead > kvStart && batch == 0U && sharedSingleBatch) {
                    totalUnion = sharedUnion;
                    numBuckets = sharedNumBuckets;
                    for (uint32_t b = 0U; b < 2U; ++b) {
                        bktStart[b] = sharedBktStart[b];
                        bktLen[b] = sharedBktLen[b];
                        bktNonDiag[b] = sharedBktNonDiag[b];
                    }
                    batchDone = true;
                } else {
                    if (batch > 0U) {
                        // Stash contiguous 6 KiB (qScaleUb + mScaleUb + lAccUb) into idle pL1[0..6 KiB)
                        Fence<HardEvent::V_MTE3>();
                        Fence<HardEvent::MTE1_MTE3>();
                        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(pL1.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ void*>(UbPtr<float>(qScaleUb)), 0, 1U, 192U, 0U,
                                          0U);
                        Fence<HardEvent::MTE3_V>();
                        Fence<HardEvent::MTE3_MTE2>();
                        Fence<HardEvent::MTE3_MTE1>();
                    }

                    // 1. Build active KV union batch into L1
                    if (compactMask) {
                        totalUnion = BuildUnionCompactBatch(maskGm16, work, unionGidsL1_64, unionMasksLoL1_64,
                                                            unionMasksHiL1_64, absoluteRow, validQ, prefix, curWin,
                                                            curCBase, nextWin, nextCBase, batchDone);
                    } else {
                        totalUnion = BuildUnionBitmask32(maskGm, work, unionGidsL1_32, unionMasksL1_32, absoluteRow,
                                                         validQ, prefix, plan.maskWords);
                        batchDone = true;
                    }

                    // 1b. Vectorized 8-Bit Submask Gray-Code Radix Sort (112 KiB <= 128 KiB UB, 0 bucket padding!).
                    //     Separates NonDiag (sorted by inv_gray(sm ^ allOnes)) + Diag tail (<=18 groups, sorted asc!).
                    const uint32_t panelMaxGroups = (static_cast<uint32_t>(qMinPos) + validQ + GROUP_TOKENS - 1U) /
                                                    GROUP_TOKENS;
                    if (totalUnion > 64U && totalUnion <= L1_UNION_RAW_CAP64 && panelMaxGroups > TOPK_POOLS + 16U) {
                        auto* srcLoPtr = UbPtr<uint32_t>(work[0U].ReinterpretCast<uint32_t>());
                        auto* srcHiPtr = UbPtr<uint32_t>(work[4096U].ReinterpretCast<uint32_t>());
                        auto* srcG16Ptr = UbPtr<uint16_t>(work[8192U].ReinterpretCast<uint16_t>());
                        auto* packedAPtr = UbPtr<uint32_t>(work[10240U].ReinterpretCast<uint32_t>());
                        auto* packedBPtr = UbPtr<uint32_t>(work[14336U].ReinterpretCast<uint32_t>());
                        auto* tmpLoPtr = UbPtr<uint32_t>(work[18432U].ReinterpretCast<uint32_t>());
                        auto* tmpHiPtr = UbPtr<uint32_t>(work[22528U].ReinterpretCast<uint32_t>());
                        auto* tmpG16Ptr = UbPtr<uint16_t>(work[26624U].ReinterpretCast<uint16_t>());
                        static_assert((26624U * sizeof(float) + L1_UNION_CAP64 * sizeof(uint16_t)) <= 128U * 1024U,
                                      "Gray8 sort UB layout exceeds 128 KiB");

                        const uint32_t rawAligned = (totalUnion + 15U) & ~15U;
                        const uint32_t scan128 = (totalUnion + 127U) & ~127U;
                        const uint32_t diagThresh = (qMinPos >= 3) ? ((static_cast<uint32_t>(qMinPos - 3) >> 2U) + 1U) :
                                                                     0U;

                        Fence<HardEvent::V_MTE1>();
                        copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(srcG16Ptr),
                                          reinterpret_cast<__cbuf__ void*>(curUnionGidsL1Ptr), 0, 1U,
                                          static_cast<uint16_t>(rawAligned / 16U), 0U, 0U);
                        copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(srcLoPtr),
                                          reinterpret_cast<__cbuf__ void*>(curUnionMasksLoL1Ptr), 0, 1U,
                                          static_cast<uint16_t>(rawAligned / 8U), 0U, 0U);
                        if (use64) {
                            copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(srcHiPtr),
                                              reinterpret_cast<__cbuf__ void*>(unionMasksHiL1Ptr), 0, 1U,
                                              static_cast<uint16_t>(rawAligned / 8U), 0U, 0U);
                        }
                        Fence<HardEvent::MTE1_V>();

                        VF_CALL<ComputeGrayKeyVF>(srcG16Ptr, srcLoPtr, srcHiPtr, packedAPtr, totalUnion, diagThresh,
                                                  scan128, use64 ? 1U : 0U);
                        PipeBarrier<PIPE_V>();
                        VF_CALL<RadixPass16VF>(packedAPtr, packedBPtr, totalUnion, 16U, 0U);
                        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
                        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
                        const uint32_t nNonDiag = static_cast<uint32_t>(Reg::GetSpr<SpecialPurposeReg::AR>() >> 2U);
                        const uint32_t nDiag = totalUnion - nNonDiag;

                        if (nNonDiag > 0U) {
                            if (use64) {
                                VF_CALL<RadixPass16VF>(packedBPtr, packedAPtr, nNonDiag, 20U, 1U);
                                PipeBarrier<PIPE_V>();
                            }
                            __ubuf__ uint32_t* sortedPacked = use64 ? packedAPtr : packedBPtr;
                            VF_CALL<GatherSortedUnionVF>(sortedPacked, srcG16Ptr, srcLoPtr, srcHiPtr, tmpG16Ptr,
                                                         tmpLoPtr, tmpHiPtr, nNonDiag, use64 ? 1U : 0U);

                            const uint32_t nonDiagAligned = (nNonDiag + 15U) & ~15U;
                            Fence<HardEvent::V_MTE3>();
                            Fence<HardEvent::MTE1_MTE3>();
                            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(curUnionGidsL1Ptr),
                                              reinterpret_cast<__ubuf__ void*>(tmpG16Ptr), 0, 1U,
                                              static_cast<uint16_t>(nonDiagAligned / 16U), 0U, 0U);
                            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(curUnionMasksLoL1Ptr),
                                              reinterpret_cast<__ubuf__ void*>(tmpLoPtr), 0, 1U,
                                              static_cast<uint16_t>(nonDiagAligned / 8U), 0U, 0U);
                            if (use64) {
                                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(unionMasksHiL1Ptr),
                                                  reinterpret_cast<__ubuf__ void*>(tmpHiPtr), 0, 1U,
                                                  static_cast<uint16_t>(nonDiagAligned / 8U), 0U, 0U);
                            }
                            Fence<HardEvent::MTE3_V>();
                            Fence<HardEvent::MTE3_MTE1>();
                            bktStart[0] = 0U;
                            bktLen[0] = nNonDiag;
                            bktNonDiag[0] = true;
                            numBuckets = 1U;

                            if (nDiag > 0U) {
                                set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
                                wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
                                const uint32_t diagAligned = (nDiag + 15U) & ~15U;
                                for (uint32_t k = 0U; k < nDiag; ++k) {
                                    tmpG16Ptr[k] = srcG16Ptr[nNonDiag + k];
                                    tmpLoPtr[k] = srcLoPtr[nNonDiag + k];
                                    if (use64) {
                                        tmpHiPtr[k] = srcHiPtr[nNonDiag + k];
                                    }
                                }
                                for (uint32_t k = nDiag; k < diagAligned; ++k) {
                                    tmpG16Ptr[k] = 0U;
                                    tmpLoPtr[k] = 0U;
                                    if (use64) {
                                        tmpHiPtr[k] = 0U;
                                    }
                                }
                                set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                                wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
                                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(curUnionGidsL1Ptr + nonDiagAligned),
                                                  reinterpret_cast<__ubuf__ void*>(tmpG16Ptr), 0, 1U,
                                                  static_cast<uint16_t>(diagAligned / 16U), 0U, 0U);
                                copy_ubuf_to_cbuf(
                                    reinterpret_cast<__cbuf__ void*>(curUnionMasksLoL1Ptr + nonDiagAligned),
                                    reinterpret_cast<__ubuf__ void*>(tmpLoPtr), 0, 1U,
                                    static_cast<uint16_t>(diagAligned / 8U), 0U, 0U);
                                if (use64) {
                                    copy_ubuf_to_cbuf(
                                        reinterpret_cast<__cbuf__ void*>(unionMasksHiL1Ptr + nonDiagAligned),
                                        reinterpret_cast<__ubuf__ void*>(tmpHiPtr), 0, 1U,
                                        static_cast<uint16_t>(diagAligned / 8U), 0U, 0U);
                                }
                                Fence<HardEvent::MTE3_V>();
                                Fence<HardEvent::MTE3_MTE1>();
                                bktStart[1] = nonDiagAligned;
                                bktLen[1] = nDiag;
                                bktNonDiag[1] = false;
                                numBuckets = 2U;
                            }
                            Fence<HardEvent::MTE3_MTE2>();
                            Fence<HardEvent::V_MTE2>();
                        } else {
                            numBuckets = 1U;
                            bktStart[0] = 0U;
                            bktLen[0] = totalUnion;
                            bktNonDiag[0] = false;
                            Fence<HardEvent::V_MTE2>();
                        }
                    } else if (totalUnion > 0U) {
                        numBuckets = 1U;
                        bktStart[0] = 0U;
                        bktLen[0] = totalUnion;
                        bktNonDiag[0] = false;
                    }

                    if (batch == 0U && batchDone && kvHead == kvStart) {
                        sharedSingleBatch = true;
                        sharedUnion = totalUnion;
                        sharedNumBuckets = numBuckets;
                        for (uint32_t b = 0U; b < 2U; ++b) {
                            sharedBktStart[b] = bktStart[b];
                            sharedBktLen[b] = bktLen[b];
                            sharedBktNonDiag[b] = bktNonDiag[b];
                        }
                    }

                    if (batch > 0U) {
                        // Restore contiguous 6 KiB (qScaleUb + mScaleUb + lAccUb) from pL1[0..6 KiB)
                        Fence<HardEvent::V_MTE1>();
                        Fence<HardEvent::MTE3_MTE1>();
                        copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbPtr<float>(qScaleUb)),
                                          reinterpret_cast<__cbuf__ void*>(pL1.GetPhyAddr()), 0, 1U, 192U, 0U, 0U);
                        Fence<HardEvent::MTE1_V>();
                        Fence<HardEvent::MTE1_MTE3>();
                    }
                }

                if (batch == 0U) {
                    if (totalUnion == 0U && batchDone) {
                        auto zeroTile = work.ReinterpretCast<half>();
                        VF_CALL<ZeroHalf32x256VF>(UbPtr<half>(zeroTile));
                        Fence<HardEvent::V_MTE3>();
                        for (uint32_t sub = 0U; sub < activeSubs; ++sub) {
                            for (uint32_t ch = 0U; ch < 2U; ++ch) {
                                StoreOutputChunk32(outputGm, zeroTile, panel, validQ, sub, ch, kvHead, tokenMajor,
                                                   plan.rows);
                            }
                        }
                        Fence<HardEvent::MTE3_V>();
                        zeroPanelDone = true;
                        break;
                    }

                    // 2. Encode active Q sub-blocks (1..8) into qL1 & qScaleL1 (aliases pL1) ONCE per (panel, kvHead)!
                    encoder.SetHeadBase(kvHead * GQA);
                    for (uint32_t sub = 0U; sub < activeSubs; ++sub) {
                        const uint32_t subRow = absoluteRow + sub * Q_SUB;
                        if (subRow < plan.parentRows) {
                            auto scales = encoder.Pack(work, qL1[sub * qwen4_qk::kPlanes * M_SUB * DIM], subRow);
                            auto* scPtr = UbPtr<float>(scales);
                            VF_CALL<ScaleQScale64VF>(scPtr);
                            Fence<HardEvent::V_MTE3>();
                            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(CbufPtr<float>(qScaleL1) + sub * M_SUB),
                                              reinterpret_cast<__ubuf__ void*>(scPtr), 0, 1U,
                                              static_cast<uint16_t>((M_SUB * sizeof(float)) / 32U), 0U, 0U);
                            Fence<HardEvent::MTE3_V>();
                            Fence<HardEvent::V_MTE2>();
                        }
                    }
                    Fence<HardEvent::MTE3_MTE1>();
                    copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbPtr<float>(qScaleUb)),
                                      reinterpret_cast<__cbuf__ void*>(qScaleL1.GetPhyAddr()), 0, 1U,
                                      static_cast<uint16_t>((activeSubs * M_SUB * sizeof(float)) / 32U), 0U, 0U);
                    Fence<HardEvent::MTE1_V>();
                    Fence<HardEvent::MTE1_MTE3>();

                    // Initialize online softmax metadata & cast qScaleUb -> FP16 in-place (for 128-lane FP16 FoldQk)!
                    VF_CALL<InitSubMetaAndCastQScaleVF>(UbPtr<float>(qScaleUb), UbPtr<float>(mScaleUb),
                                                        UbPtr<float>(lAccUb), activeSubs);
                    PipeBarrier<PIPE_V>();
                }

                // 3. Stream buckets (NonDiag Gray8 first -> Diag tail) in <= SLAB_UNION (1024) group slabs
                for (uint32_t bkt = 0U; bkt < numBuckets; ++bkt) {
                    const uint32_t bBase = bktStart[bkt];
                    const uint32_t bCount = bktLen[bkt];
                    const bool bForceNonDiag = bktNonDiag[bkt];
                    if (bCount == 0U) {
                        continue;
                    }
                    const uint32_t bktValidLo = validMaskLo;
                    const uint32_t bktValidHi = validMaskHi;
                    for (uint32_t slabBase = 0U; slabBase < bCount; slabBase += SLAB_UNION) {
                        const uint32_t count = (bCount - slabBase < SLAB_UNION) ? (bCount - slabBase) : SLAB_UNION;
                        const uint32_t alignedCount = (count + 15U) & ~15U;
                        copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbPtr<uint16_t>(unionGidsUb)),
                                          reinterpret_cast<__cbuf__ void*>(curUnionGidsL1Ptr + bBase + slabBase), 0, 1U,
                                          static_cast<uint16_t>(alignedCount / 16U), 0U, 0U);
                        if (bktValidLo != 0U) {
                            copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbPtr<uint32_t>(unionMasksLoUb)),
                                              reinterpret_cast<__cbuf__ void*>(curUnionMasksLoL1Ptr + bBase + slabBase),
                                              0, 1U, static_cast<uint16_t>(alignedCount / 8U), 0U, 0U);
                        }
                        if (bktValidHi != 0U) {
                            copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbPtr<uint32_t>(unionMasksHiUb)),
                                              reinterpret_cast<__cbuf__ void*>(unionMasksHiL1Ptr + bBase + slabBase), 0,
                                              1U, static_cast<uint16_t>(alignedCount / 8U), 0U, 0U);
                        }
                        Fence<HardEvent::MTE1_V>();
                        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

                        // Preload ALL boosted FP16 kScale & vScale for this <=1024-group slab in coalesced 32 KiB
                        // windows (aliases idle work[0..48 KiB) before Phase A/B, eliminates ~50 DMAs/tile!).
                        {
                            uint32_t winMask = 0U;
                            const auto* gSlabPtr = UbPtr<uint16_t>(unionGidsUb);
                            const auto* gSlab32 = reinterpret_cast<const __ubuf__ uint32_t*>(gSlabPtr);
                            uint32_t i = 0U;
                            for (uint32_t p = 0U; i + 2U <= count; ++p, i += 2U) {
                                const uint32_t gw = gSlab32[p];
                                winMask |= (1U << ((gw & 0xFFFFU) >> 11U));
                                winMask |= (1U << (gw >> 27U));
                            }
                            if (i < count) {
                                winMask |= (1U << (static_cast<uint32_t>(gSlabPtr[i]) >> 11U));
                            }
                            auto winBufF = work[0U];
                            auto tmpScaleF = work[8192U];
                            Fence<HardEvent::MTE3_MTE2>();
                            Fence<HardEvent::MTE3_V>();
                            Fence<HardEvent::V_MTE2>();
                            PreloadSlabScaleHalf(kScaleG, capacity, count, winMask, unionGidsUb, winBufF, tmpScaleF,
                                                 slabKScaleH);
                            PreloadSlabScaleHalf(vScaleG, capacity, count, winMask, unionGidsUb, winBufF, tmpScaleF,
                                                 slabVScaleH);
                            set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                        }

                        const uint32_t numTiles = (count + KV_GROUPS - 1U) / KV_GROUPS;
                        const TilePrepCtx prepCtx{UbPtr<uint16_t>(unionGidsUb),
                                                  UbPtr<uint32_t>(unionMasksLoUb),
                                                  UbPtr<uint32_t>(unionMasksHiUb),
                                                  count,
                                                  bktValidLo,
                                                  bktValidHi,
                                                  activeSubs,
                                                  qMinPos,
                                                  bForceNonDiag};
                        const FlushCtx flushCtx{reinterpret_cast<__cc__ half*>(pvL0C_0.GetPhyAddr()),
                                                reinterpret_cast<__cc__ half*>(pvL0C_1.GetPhyAddr()),
                                                UbPtr<half>(rawQk),
                                                UbPtr<float>(oChunkUb),
                                                CbufPtr<float>(oAccL1),
                                                UbPtr<float>(alphaUb),
                                                tokHasData};
                        TilePlan plans[2];
                        PrepareTile64(prepCtx, 0U, plans[0]);
                        PrefetchK128Only(plans[0].gids, plans[0].tileGroups, kG, kL1);
                        PrefetchV128I8(plans[0].gids, plans[0].tileGroups, vG, vL1I8);

                        bool qL0Used[2] = {false, false};
                        bool cL0QkUsed[2] = {false, false};
                        FlushState fs{0U, {false, false}, {false, false, false}, {false, false, false}, {true, true}};

                        auto* pL0Base0 = reinterpret_cast<__ca__ uint8_t*>(pL0_0.GetPhyAddr());
                        auto* pL0Base1 = reinterpret_cast<__ca__ uint8_t*>(pL0_1.GetPhyAddr());
                        auto* pL1BasePtr = reinterpret_cast<__cbuf__ uint8_t*>(pL1.GetPhyAddr());
                        auto loadPSub = [&](uint32_t pSl, const SubTileInfo& st, bool emitFlag) __aicore__ {
                            auto* dstBase = (pSl == 0U) ? pL0Base0 : pL0Base1;
                            const uint32_t nP = st.nPairs;
                            auto* srcSub = pL1BasePtr + static_cast<uint32_t>(st.sub) * (M_SUB * N_TILE * sizeof(half));
                            constexpr uint8_t kRepP = static_cast<uint8_t>(N_TILE / QSA_FRAC);
                            for (uint32_t cPair = 0U; cPair < nP; ++cPair) {
                                load_cbuf_to_ca(dstBase + cPair * (QSA_FRAC * N_TILE * sizeof(half)),
                                                srcSub + cPair * (QSA_FRAC * QSA_FRAC * sizeof(half)), 0U, kRepP,
                                                static_cast<uint16_t>(nP), 0U, 0U, inc);
                            }
                            if (emitFlag) {
                                SetFlag2<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(pSl);
                            }
                        };

                        auto vL1Half_1 = vL1I8[0U].ReinterpretCast<half>();

                        // Prime K(0) -> L0B and QK(t=0, plans[0].act[0]) -> cL0Qk_0 [0..64 KiB)
                        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
                        if (plans[0].nAct > 0U) {
                            LoadData(bL0I8, kL1[0U], loadK);
                            if (numTiles > 1U) {
                                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                            }
                            LaunchQkCube(qkCtx, plans[0].act[0], 0U, 0U, qL0Used, cL0QkUsed);
                        } else if (numTiles > 1U) {
                            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                        }

                        for (uint32_t t = 0U; t < numTiles; ++t) {
                            const bool hasNext = (t + 1U < numTiles);
                            const TilePlan& curPlan = plans[t & 1U];
                            TilePlan& nxtPlan = plans[(t + 1U) & 1U];
                            const uint32_t curNAct = curPlan.nAct;
                            __ubuf__ half* tileKScaleHPtr = UbPtr<half>(slabKScaleH[t * N_TILE]);
                            __ubuf__ half* tileVScaleHPtr = UbPtr<half>(slabVScaleH[t * N_TILE]);

                            if (curNAct > 0U) {
                                // Overlap QK(t, 0) Fixpipe drain + QK(t, 1) Cube launch with BuildTileBitsVF!
                                DrainQkL0CToUb(curPlan.act[0], 0U, rawQk, cL0Qk_0, cL0Qk_1, cL0QkUsed);
                                if (curNAct > 1U) {
                                    LaunchQkCube(qkCtx, curPlan.act[1], 1U, 1U, qL0Used, cL0QkUsed);
                                }

                                uint32_t needBitsSubMask = 0U;
                                if (curPlan.isNonDiag) {
                                    for (uint32_t ai = 0U; ai < curNAct; ++ai) {
                                        const SubTileInfo& st = curPlan.act[ai];
                                        const uint32_t avWord = (st.sub < NUM_SUB_HALF) ? curPlan.allValidLo :
                                                                                          curPlan.allValidHi;
                                        const uint32_t sh = (st.sub & 3U) * Q_SUB;
                                        if (((avWord >> sh) & st.tokMask) != st.tokMask) {
                                            needBitsSubMask |= (1U << st.sub);
                                        }
                                    }
                                    if (needBitsSubMask != 0U) {
                                        const uint32_t packedCfg = (curPlan.tileGroups & 0xFFU) |
                                                                   ((needBitsSubMask & 0xFFU) << 16U);
                                        VF_CALL<BuildTileBitsVF>(UbPtr<uint32_t>(unionMasksLoUb[t * KV_GROUPS]),
                                                                 UbPtr<uint32_t>(unionMasksHiUb[t * KV_GROUPS]),
                                                                 UbPtr<uint16_t>(tileBits16), bktValidLo, bktValidHi,
                                                                 packedCfg);
                                        PipeBarrier<PIPE_V>();
                                    }
                                } else {
                                    if (t > 0U) {
                                        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
                                        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
                                    }
                                    BuildDiagTileBits64(t * KV_GROUPS, count, bktValidLo, bktValidHi, activeSubs,
                                                        qMinPos, unionGidsUb, unionMasksLoUb, unionMasksHiUb,
                                                        tileBits16);
                                    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                                    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                                }
                            }

                            bool nxtPrepared = false;
                            bool nxtKPrefetched = false;

                            auto runPrepNextTile = [&]() __aicore__ {
                                if (!hasNext || nxtPrepared) {
                                    return;
                                }
                                PrepareTile64(prepCtx, (t + 1U) * KV_GROUPS, nxtPlan);
                                nxtPrepared = true;
                            };
                            auto runPrefetchNextK = [&]() __aicore__ {
                                if (!hasNext || nxtKPrefetched) {
                                    return;
                                }
                                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                                PrefetchK128Only(nxtPlan.gids, nxtPlan.tileGroups, kG, kL1);
                                nxtKPrefetched = true;
                            };

                            // ===== PHASE A + OVERLAPPED V DEQUANT (c=0,1 & loadPSub(0) behind Softmax(last)) =====
                            constexpr uint32_t V_CHUNK_ELEMS = 32U * DIM;
                            if (curNAct > 0U) {
                                // Drain previous tile's oChunkUb->oAccL1 MTE3 AFTER BuildTileBitsVF!
                                if (fs.oAccBusyMTE3V[0]) {
                                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                                    fs.oAccBusyMTE3V[0] = false;
                                }
                                if (fs.oAccBusyMTE3V[1]) {
                                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                                    fs.oAccBusyMTE3V[1] = false;
                                }
                                if (fs.oAccBusyMTE3V[2]) {
                                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
                                    fs.oAccBusyMTE3V[2] = false;
                                }
                                bool sAndPBusyMte3[2] = {false, false};

                                for (uint32_t ai = 0U; ai < curNAct; ++ai) {
                                    const SubTileInfo& st = curPlan.act[ai];
                                    const uint32_t sub = st.sub;
                                    const uint32_t mEff = static_cast<uint32_t>(st.nPairs) * QSA_FRAC;
                                    const uint32_t planeElems = mEff * N_TILE;
                                    const uint32_t sCur = ai & 1U;
                                    const uint32_t sNxt = sCur ^ 1U;
                                    auto curSAndP = (sCur == 0U) ? sAndP_0 : sAndP_1;
                                    const bool isLastSub = (ai + 1U == curNAct);

                                    if (ai >= 1U && !isLastSub) {
                                        LaunchQkCube(qkCtx, curPlan.act[ai + 1U], sNxt, sNxt, qL0Used, cL0QkUsed);
                                    }

                                    // On final sub, prefetch vI8Tmp[0..1] BEFORE FoldQk(last) so it overlaps FoldQk!
                                    if (isLastSub) {
                                        if (qL0Used[0]) {
                                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
                                            qL0Used[0] = false;
                                        }
                                        if (qL0Used[1]) {
                                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                                            qL0Used[1] = false;
                                        }
                                        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
                                        copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbPtr<int8_t>(vI8Tmp)),
                                                          reinterpret_cast<__cbuf__ void*>(vL1I8.GetPhyAddr()), 0, 1U,
                                                          static_cast<uint16_t>(V_CHUNK_ELEMS / 32U), 0U, 0U);
                                        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);
                                        copy_cbuf_to_ubuf(
                                            reinterpret_cast<__ubuf__ void*>(UbPtr<int8_t>(vI8Tmp) + V_CHUNK_ELEMS),
                                            reinterpret_cast<__cbuf__ void*>(CbufPtr<int8_t>(vL1I8) + V_CHUNK_ELEMS), 0,
                                            1U, static_cast<uint16_t>(V_CHUNK_ELEMS / 32U), 0U, 0U);
                                        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID5);
                                        // vL1I8[0..16 KiB) is now 100% read -> reuse as 2nd 16 KiB ping-pong vL1Half!
                                        set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
                                    }

                                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                                    if (sAndPBusyMte3[sCur]) {
                                        WaitFlag2<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(sCur);
                                        sAndPBusyMte3[sCur] = false;
                                    }

                                    const uint32_t avWord = (sub < NUM_SUB_HALF) ? curPlan.allValidLo :
                                                                                   curPlan.allValidHi;
                                    const uint32_t avSh = (sub & 3U) * Q_SUB;
                                    const bool subAllValid = (((avWord >> avSh) & st.tokMask) == st.tokMask);
                                    const uint32_t packedInfo = static_cast<uint32_t>(st.tokMask) |
                                                                (static_cast<uint32_t>(st.pairMask) << 8U) |
                                                                (static_cast<uint32_t>(st.nPairs) << 12U) |
                                                                (sub << 16U);

                                    if (subAllValid) {
                                        VF_CALL<FoldQkMaxCompactNzVF<true>>(
                                            UbPtr<half>(rawQk), UbPtr<half>(curSAndP), UbPtr<float>(qScaleUb),
                                            tileKScaleHPtr, UbPtr<uint16_t>(tileBits16[sub * N_TILE]), packedInfo);
                                    } else {
                                        VF_CALL<FoldQkMaxCompactNzVF<false>>(
                                            UbPtr<half>(rawQk), UbPtr<half>(curSAndP), UbPtr<float>(qScaleUb),
                                            tileKScaleHPtr, UbPtr<uint16_t>(tileBits16[sub * N_TILE]), packedInfo);
                                    }

                                    if (!isLastSub) {
                                        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                                        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                                        DrainQkL0CToUb(curPlan.act[ai + 1U], sNxt, rawQk, cL0Qk_0, cL0Qk_1, cL0QkUsed);
                                    } else {
                                        // rawQk & bL0H are now 100% FREE -> launch V Dequant c=0,1 (+ loadPSub(0))
                                        // BEFORE OnlineSoftmax(last) so MTE3+MTE1 hide 100% behind OnlineSoftmax(last)!
                                        if (hasNext && curNAct == 1U) {
                                            runPrepNextTile();
                                            runPrefetchNextK();
                                        }
                                        PipeBarrier<PIPE_V>();
                                        for (uint32_t c = 0U; c < 2U; ++c) {
                                            auto curVL1Half = (c == 0U) ? vL1Half : vL1Half_1;
                                            WaitFlag2<PIPE_MTE1, PIPE_V, EVENT_ID4, EVENT_ID5>(c);
                                            VF_CALL<CastV32RowsI8ToHalfVF>(UbPtr<half>(rawQk[c * V_CHUNK_ELEMS]),
                                                                           UbPtr<int8_t>(vI8Tmp[c * V_CHUNK_ELEMS]));
                                            SetFlag2<PIPE_V, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(c);
                                            SetFlag2<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(c);
                                            WaitFlag2<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(c);
                                            if (c == 1U) {
                                                wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID7);
                                            }
                                            DataCopy(curVL1Half, rawQk[c * V_CHUNK_ELEMS], vChunkNd2Nz);
                                            SetFlag2<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5>(c);
                                            SetFlag2<PIPE_MTE3, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(c);
                                            WaitFlag2<PIPE_V, PIPE_MTE1, EVENT_ID4, EVENT_ID5>(c);
                                            copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbPtr<int8_t>(vI8Tmp) +
                                                                                               c * V_CHUNK_ELEMS),
                                                              reinterpret_cast<__cbuf__ void*>(
                                                                  CbufPtr<int8_t>(vL1I8) + (c + 2U) * V_CHUNK_ELEMS),
                                                              0, 1U, static_cast<uint16_t>(V_CHUNK_ELEMS / 32U), 0U,
                                                              0U);
                                            SetFlag2<PIPE_MTE1, PIPE_V, EVENT_ID4, EVENT_ID5>(c);
                                            WaitFlag2<PIPE_MTE3, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(c);
                                            const uint32_t kb0 = c * 2U;
                                            LoadDataWithTranspose(bL0H[kb0 * QSA_FRAC * DIM], curVL1Half[0U], loadV);
                                            LoadDataWithTranspose(bL0H[(kb0 + 1U) * QSA_FRAC * DIM], curVL1Half[256U],
                                                                  loadV);
                                            SetFlag2<PIPE_MTE1, PIPE_MTE3, EVENT_ID6, EVENT_ID7>(c);
                                        }
                                        if (curNAct >= 2U) {
                                            // pL1[curPlan.act[0]] completed before Nd2Nz(0) in MTE3 FIFO!
                                            loadPSub(0U, curPlan.act[0], false);
                                        }
                                    }

                                    PipeBarrier<PIPE_V>();
                                    VF_CALL<OnlineSoftmaxExpCompactNzVF>(UbPtr<half>(curSAndP), UbPtr<float>(qScaleUb),
                                                                         tileVScaleHPtr, packedInfo);
                                    SetFlag2<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(sCur);

                                    if (!isLastSub || curNAct == 1U) {
                                        WaitFlag2<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(sCur);
                                        copy_ubuf_to_cbuf(
                                            reinterpret_cast<__cbuf__ void*>(CbufPtr<half>(pL1) + sub * M_SUB * N_TILE),
                                            reinterpret_cast<__ubuf__ void*>(UbPtr<half>(curSAndP)), 0, 1U,
                                            static_cast<uint16_t>(planeElems / 16U), 0U, 0U);
                                        if (ai + 2U < curNAct) {
                                            SetFlag2<PIPE_MTE3, PIPE_V, EVENT_ID0, EVENT_ID1>(sCur);
                                            sAndPBusyMte3[sCur] = true;
                                        }
                                        if (curNAct == 1U) {
                                            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
                                        }
                                    }

                                    if (hasNext && curNAct >= 2U) {
                                        if (ai == 0U) {
                                            runPrepNextTile();
                                        }
                                        if (ai == 1U) {
                                            runPrefetchNextK();
                                        }
                                    }
                                }
                            }

                            // ===== V DEQUANT TAIL (c=2,3) + OVERLAPPED pL1[last] MTE3 BEHIND mad(PV(0)) =====
                            if (curNAct > 0U) {
                                PipeBarrier<PIPE_V>();
                                for (uint32_t c = 2U; c < 4U; ++c) {
                                    const uint32_t pCur = c & 1U;
                                    auto curVL1Half = (pCur == 0U) ? vL1Half : vL1Half_1;
                                    WaitFlag2<PIPE_MTE1, PIPE_V, EVENT_ID4, EVENT_ID5>(pCur);
                                    WaitFlag2<PIPE_MTE3, PIPE_V, EVENT_ID4, EVENT_ID5>(pCur);
                                    VF_CALL<CastV32RowsI8ToHalfVF>(UbPtr<half>(rawQk[pCur * V_CHUNK_ELEMS]),
                                                                   UbPtr<int8_t>(vI8Tmp[pCur * V_CHUNK_ELEMS]));
                                    SetFlag2<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(pCur);
                                    WaitFlag2<PIPE_V, PIPE_MTE3, EVENT_ID4, EVENT_ID5>(pCur);
                                    WaitFlag2<PIPE_MTE1, PIPE_MTE3, EVENT_ID6, EVENT_ID7>(pCur);
                                    DataCopy(curVL1Half, rawQk[pCur * V_CHUNK_ELEMS], vChunkNd2Nz);
                                    SetFlag2<PIPE_MTE3, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(pCur);
                                    WaitFlag2<PIPE_MTE3, PIPE_MTE1, EVENT_ID6, EVENT_ID7>(pCur);
                                    const uint32_t kb0 = c * 2U;
                                    LoadDataWithTranspose(bL0H[kb0 * QSA_FRAC * DIM], curVL1Half[0U], loadV);
                                    LoadDataWithTranspose(bL0H[(kb0 + 1U) * QSA_FRAC * DIM], curVL1Half[256U], loadV);
                                }
                                if (curNAct == 1U) {
                                    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
                                    loadPSub(0U, curPlan.act[0], false);
                                }
                                // Both pL0_0 AND all 8 blocks of bL0H are now ready -> launch mad(PV(0)) NOW!
                                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID2);
                                if (hasNext) {
                                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                                }
                                if (curNAct >= 2U) {
                                    // Overlap pL1[last] UB->L1 write on MTE3 behind LoadDataWithTranspose + PV(0)!
                                    const SubTileInfo& stLast = curPlan.act[curNAct - 1U];
                                    const uint32_t sLast = (curNAct - 1U) & 1U;
                                    const uint32_t lastElems = static_cast<uint32_t>(stLast.nPairs) * QSA_FRAC * N_TILE;
                                    auto lastSAndP = (sLast == 0U) ? sAndP_0 : sAndP_1;
                                    WaitFlag2<PIPE_V, PIPE_MTE3, EVENT_ID0, EVENT_ID1>(sLast);
                                    copy_ubuf_to_cbuf(
                                        reinterpret_cast<__cbuf__ void*>(
                                            CbufPtr<half>(pL1) + static_cast<uint32_t>(stLast.sub) * M_SUB * N_TILE),
                                        reinterpret_cast<__ubuf__ void*>(UbPtr<half>(lastSAndP)), 0, 1U,
                                        static_cast<uint16_t>(lastElems / 16U), 0U, 0U);
                                    set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID2);
                                }
                                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                                set_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
                                set_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
                            } else {
                                runPrepNextTile();
                                runPrefetchNextK();
                                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
                                if (hasNext) {
                                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                                }
                            }

                            // ===== PHASE B: Direct L0C->UB PV(ai) || 3-Slot FlushAccum(ai-1) || PrefetchV(t+1),
                            //                Flush(last) BEFORE LoadK+QK(t+1, 0) for zero MTE1->V startup stall! =====
                            if (curNAct > 0U) {
                                if (cL0QkUsed[0]) {
                                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                                    cL0QkUsed[0] = false;
                                }
                                if (cL0QkUsed[1]) {
                                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                                    cL0QkUsed[1] = false;
                                }

                                bool pL0Used[2] = {false, false};
                                fs.oSlotCur = 0U;
                                fs.pvL0CUsed[0] = false;
                                fs.pvL0CUsed[1] = false;
                                fs.oAccBusyMTE1[0] = false;
                                fs.oAccBusyMTE1[1] = false;
                                fs.oAccBusyMTE1[2] = false;
                                fs.pvUbBusyV[0] = true;
                                fs.pvUbBusyV[1] = true;
                                bool nxtVPrefetched = false;

                                auto runPrefetchNextV = [&]() __aicore__ {
                                    if (!hasNext || nxtVPrefetched) {
                                        return;
                                    }
                                    runPrepNextTile();
                                    runPrefetchNextK();
                                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                                    PrefetchV128I8(nxtPlan.gids, nxtPlan.tileGroups, vG, vL1I8);
                                    nxtVPrefetched = true;
                                };

                                for (uint32_t ai = 0U; ai <= curNAct; ++ai) {
                                    if (ai < curNAct) {
                                        const SubTileInfo& st = curPlan.act[ai];
                                        const uint32_t mEff = static_cast<uint32_t>(st.nPairs) * QSA_FRAC;
                                        const uint32_t pvSl = ai & 1U;
                                        const uint32_t nSl = pvSl ^ 1U;
                                        auto curPL0 = (pvSl == 0U) ? pL0_0 : pL0_1;
                                        auto curPvL0C = (pvSl == 0U) ? pvL0C_0 : pvL0C_1;

                                        if (ai >= 1U && ai + 1U < curNAct) {
                                            if (pL0Used[nSl]) {
                                                WaitFlag2<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(nSl);
                                                pL0Used[nSl] = false;
                                            }
                                            loadPSub(nSl, curPlan.act[ai + 1U], true);
                                        }

                                        if (fs.pvL0CUsed[pvSl]) {
                                            WaitFlag2<PIPE_FIX, PIPE_M, EVENT_ID2, EVENT_ID3>(pvSl);
                                            fs.pvL0CUsed[pvSl] = false;
                                        }
                                        WaitFlag2<PIPE_MTE1, PIPE_M, EVENT_ID2, EVENT_ID3>(pvSl);
                                        mad(reinterpret_cast<__cc__ half*>(curPvL0C.GetPhyAddr()),
                                            reinterpret_cast<__ca__ half*>(curPL0.GetPhyAddr()),
                                            reinterpret_cast<__cb__ half*>(bL0H.GetPhyAddr()), 0, mEff, N_TILE, DIM, 0,
                                            false, false, true);
                                        SetFlag2<PIPE_M, PIPE_MTE1, EVENT_ID3, EVENT_ID4>(pvSl);
                                        pL0Used[pvSl] = true;
                                        SetFlag2<PIPE_M, PIPE_FIX, EVENT_ID2, EVENT_ID3>(pvSl);

                                        if (ai == 0U && curNAct > 1U) {
                                            // Wait pL1[last] MTE3 -> MTE1 (EV2) AFTER launching mad(PV(0))!
                                            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID2);
                                            loadPSub(1U, curPlan.act[1], true);
                                        }

                                        if (ai > 0U) {
                                            RunFlushSubDirect(flushCtx, curPlan.act[ai - 1U], (ai - 1U) & 1U, fs);
                                            if (ai == 1U) {
                                                // All 5 other pipes busy -> overlap 30 scalar V-DMA issues 100% free!
                                                runPrefetchNextV();
                                            }
                                        }
                                    } else {
                                        // Issue final Flush BEFORE LoadK+QK(t+1, 0) so preloadOAcc(last) runs in
                                        // parallel with mad(PV(last)) and LoadK+QK(t+1, 0) overlaps Flush(last)!
                                        RunFlushSubDirect(flushCtx, curPlan.act[curNAct - 1U], (curNAct - 1U) & 1U, fs);

                                        if (pL0Used[0]) {
                                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
                                            pL0Used[0] = false;
                                        }
                                        if (pL0Used[1]) {
                                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                                            pL0Used[1] = false;
                                        }

                                        if (hasNext) {
                                            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
                                            if (nxtPlan.nAct > 0U) {
                                                LoadData(bL0I8, kL1[0U], loadK);
                                                if (t + 2U < numTiles) {
                                                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                                                }
                                                LaunchQkCube(qkCtx, nxtPlan.act[0], 0U, 0U, qL0Used, cL0QkUsed);
                                            } else if (t + 2U < numTiles) {
                                                set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                                            }
                                            runPrefetchNextV();
                                        }
                                    }
                                }

                                if (fs.pvL0CUsed[0]) {
                                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
                                    fs.pvL0CUsed[0] = false;
                                }
                                if (fs.pvL0CUsed[1]) {
                                    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
                                    fs.pvL0CUsed[1] = false;
                                }
                                if (fs.oAccBusyMTE1[0]) {
                                    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID4);
                                    fs.oAccBusyMTE1[0] = false;
                                }
                                if (fs.oAccBusyMTE1[1]) {
                                    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
                                    fs.oAccBusyMTE1[1] = false;
                                }
                                if (fs.oAccBusyMTE1[2]) {
                                    wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
                                    fs.oAccBusyMTE1[2] = false;
                                }
                                if (fs.pvUbBusyV[0]) {
                                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
                                    fs.pvUbBusyV[0] = false;
                                }
                                if (fs.pvUbBusyV[1]) {
                                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID7);
                                    fs.pvUbBusyV[1] = false;
                                }
                            } else if (hasNext) {
                                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
                                PrefetchV128I8(nxtPlan.gids, nxtPlan.tileGroups, vG, vL1I8);
                                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
                                if (nxtPlan.nAct > 0U) {
                                    LoadData(bL0I8, kL1[0U], loadK);
                                    if (t + 2U < numTiles) {
                                        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                                    }
                                    LaunchQkCube(qkCtx, nxtPlan.act[0], 0U, 0U, qL0Used, cL0QkUsed);
                                } else if (t + 2U < numTiles) {
                                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                                }
                            }
                        }

                        // Drain before next slab overwrites unionUb, kL1, vL1I8, or scale slots.
                        if (cL0QkUsed[0]) {
                            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            cL0QkUsed[0] = false;
                        }
                        if (cL0QkUsed[1]) {
                            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
                            cL0QkUsed[1] = false;
                        }
                        if (qL0Used[0]) {
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
                            qL0Used[0] = false;
                        }
                        if (qL0Used[1]) {
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                            qL0Used[1] = false;
                        }
                        if (fs.oAccBusyMTE3V[0]) {
                            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                            fs.oAccBusyMTE3V[0] = false;
                        }
                        if (fs.oAccBusyMTE3V[1]) {
                            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                            fs.oAccBusyMTE3V[1] = false;
                        }
                        if (fs.oAccBusyMTE3V[2]) {
                            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
                            fs.oAccBusyMTE3V[2] = false;
                        }
                        set_flag(PIPE_V, PIPE_S, EVENT_ID7);
                        wait_flag(PIPE_V, PIPE_S, EVENT_ID7);
                        Fence<HardEvent::MTE3_MTE1>();
                        Fence<HardEvent::MTE3_MTE2>();
                        Fence<HardEvent::MTE1_MTE2>();
                        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
                        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
                        Fence<HardEvent::V_MTE1>();
                        Fence<HardEvent::V_MTE2>();
                    }
                }

                if (batchDone) {
                    break;
                }
                curWin = nextWin;
                curCBase = nextCBase;
            }

            if (zeroPanelDone) {
                continue;
            }

            // 4. Finalize FP32 oAccL1[0..activeSubs-1] -> FP16 and store outputGm in 32-row (4-token) chunks!
            constexpr uint32_t CH8_ELEMS = 8U * DIM;
            for (uint32_t sub = 0U; sub < activeSubs; ++sub) {
                VF_CALL<ComputeInvLVF>(UbPtr<float>(lAccUb[sub * M_SUB]), UbPtr<float>(alphaUb[sub * M_SUB]));
                PipeBarrier<PIPE_V>();

                auto oSubL1 = oAccL1[sub * M_SUB * DIM];
                auto* oSubL1Ptr = CbufPtr<float>(oSubL1);
                for (uint32_t ch = 0U; ch < 2U; ++ch) {
                    if (sub * Q_SUB + ch * 4U >= validQ) {
                        break;
                    }
                    bool anyLoad = false;
                    bool anyZero = false;
                    for (uint32_t dt = 0U; dt < 4U; ++dt) {
                        const uint32_t tIdx = ch * 4U + dt;
                        if ((tokHasData[sub] & (1U << tIdx)) != 0U) {
                            copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(UbPtr<float>(oChunkUb[dt * CH8_ELEMS])),
                                              reinterpret_cast<__cbuf__ void*>(oSubL1Ptr + tIdx * CH8_ELEMS), 0, 1U,
                                              static_cast<uint16_t>((CH8_ELEMS * sizeof(float)) / 32U), 0U, 0U);
                            anyLoad = true;
                        } else {
                            VF_CALL<ZeroFloat8x256VF>(UbPtr<float>(oChunkUb[dt * CH8_ELEMS]));
                            anyZero = true;
                        }
                    }
                    if (anyLoad) {
                        Fence<HardEvent::MTE1_V>();
                    }
                    if (anyZero) {
                        PipeBarrier<PIPE_V>();
                    }
                    VF_CALL<FinalizeChunk32Fp32VF>(UbPtr<half>(rawQk), UbPtr<float>(oChunkUb),
                                                   UbPtr<float>(alphaUb[sub * M_SUB]), ch * 32U);
                    Fence<HardEvent::V_MTE3>();
                    StoreOutputChunk32(outputGm, rawQk, panel, validQ, sub, ch, kvHead, tokenMajor, plan.rows);
                    Fence<HardEvent::MTE3_V>();
                    Fence<HardEvent::MTE3_MTE1>();
                }
            }
            Fence<HardEvent::MTE3_MTE2>();
            Fence<HardEvent::V_MTE2>();
        }
        panel += blockRows;
    }
    PipeBarrier<PIPE_MTE3>();
}
