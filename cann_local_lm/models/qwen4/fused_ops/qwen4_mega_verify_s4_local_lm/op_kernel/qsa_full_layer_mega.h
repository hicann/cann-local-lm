// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"
#include "qwen4_hc_common.h"
#include "qwen4_qsa_rope.h"
#include "qwen4_qsa_index_topk_decode_fused_tiling.h"
#include "qwen4_qsa_sparse_attn_decode_tiling.h"
#include "qwen4_draft_kv_append.h"
#include "qwen4_prepare.h"
#include "qwen4_expert_ranges.h"
#include "qwen4_mega_contract.h"
#include "qwen4_gemv_m1_l1_burst.h"
#include "w8a8_decode_burst.h"
#include "gate_w3g64_stage.h"
#include "down_w4g64_stage.h"

// ============================================================================
// Reuse bit-exact QsaDecodeFusedLocalLM kernels (external 256K KV35 pointers)
// ============================================================================
constexpr uint32_t kVerifyStride = 264U;
static_assert(120U * 1024U + 4U * kVerifyStride * sizeof(int32_t) <= 128U * 1024U);
__aicore__ inline AscendC::LocalTensor<int32_t> VerifyIndices()
{
    return AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, 120U * 1024U, 4U * kVerifyStride);
}

#define QWEN4_QSA_VERIFY_FUSED 1
namespace decode_kv {
#include "qsa_kv_cache_append_local_lm_impl.h"

struct Append {
    static constexpr uint32_t width = 4U * kWidth;
    AscendC::GlobalTensor<half> keyGm, valueGm;
    AscendC::GlobalTensor<int8_t> codeGm, valGm;
    AscendC::GlobalTensor<float> scaleGm;
    uint32_t capacity;
    uint32_t begin;
    uint32_t live;
    bool enabled = true;

    __aicore__ inline void Init(GM_ADDR keyUpdate, GM_ADDR valueUpdate, GM_ADDR values, GM_ADDR keys, GM_ADDR factors,
                                uint32_t kvCapacity, bool enableAppend = true)
    {
        capacity = kvCapacity;
        enabled = enableAppend;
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
        live = enabled ? count : 0U;
        if (live == 0U) {
            return;
        }
        AscendC::LocalTensor<half> input(AscendC::TPosition::VECCALC, 32U * 1024U, kPlanes * width);
        AscendC::DataCopy(input, keyGm, kHeads * width);
        AscendC::DataCopy(input[kHeads * width], valueGm, kHeads * width);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
    }

    __aicore__ inline void Issue(uint32_t plane)
    {
        if (live == 0U) {
            return;
        }
        if (plane == 0U) {
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID4);
        }
        AscendC::LocalTensor<half> input(AscendC::TPosition::VECCALC, 32U * 1024U, kPlanes * width);
        AscendC::LocalTensor<int8_t> bytes(AscendC::TPosition::VECCALC, 40U * 1024U, kPlanes * width + 256U);
        AscendC::LocalTensor<int8_t> packed(AscendC::TPosition::VECCALC, 44U * 1024U + 256U, kHeads * width);
        AscendC::LocalTensor<float> scales(AscendC::TPosition::VECCALC, 46U * 1024U + 256U, kPlanes * kScaleBlock);
        const uint32_t head = plane % kHeads;
        auto rows = input[plane * width];
        auto quant = bytes[plane * width];
        auto scale = scales[plane * kScaleBlock];
        ScaleRowsFused(rows, scale, static_cast<uint16_t>(live));
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(quant, rows, AscendC::RoundMode::CAST_RINT, live * kWidth);
        if (plane < kHeads) {
            AscendC::PipeBarrier<PIPE_V>();
            PackKeyStripes(packed[head * width], quant, static_cast<uint16_t>(live));
        }
        Sync<AscendC::HardEvent::V_MTE3>();
        const uint64_t cap64 = static_cast<uint64_t>(capacity);
        if (plane < kHeads) {
            for (uint32_t off = 0U; off < live;) {
                const uint32_t pos = begin + off;
                const uint32_t count = StepRows(pos, begin + live);
                const uint64_t base = (static_cast<uint64_t>(head) * cap64 +
                                       static_cast<uint64_t>(pos - (pos % kTile))) *
                                          kWidth +
                                      static_cast<uint64_t>(pos % kTile) * kStripe;
                const AscendC::DataCopyParams burst{static_cast<uint16_t>(kStripes), static_cast<uint16_t>(count),
                                                    static_cast<uint16_t>(live - count),
                                                    static_cast<uint16_t>(kTile - count)};
                AscendC::DataCopy(codeGm[base], packed[head * width + off * kStripe], burst);
                off += count;
            }
        } else {
            for (uint32_t off = 0U; off < live;) {
                const uint32_t pos = begin + off;
                const uint32_t count = StepRows(pos, begin + live);
                const uint64_t valOff = (static_cast<uint64_t>(head) * cap64 + static_cast<uint64_t>(pos)) * kWidth;
                AscendC::DataCopy(valGm[valOff], quant[off * kWidth], count * kWidth);
                off += count;
            }
        }
        AscendC::DataCopyPad(scaleGm[static_cast<uint64_t>(plane) * cap64 + static_cast<uint64_t>(begin)], scale,
                             AscendC::DataCopyExtParams{1U, static_cast<uint32_t>(live * sizeof(float)), 0U, 0U, 0U});
    }
};
} // namespace decode_kv

namespace decode_index {
#include "qsa_index_topk_decode_fused_local_lm_impl.h"
}

namespace decode_sparse {
#include "qsa_sparse_attn_decode_local_lm_impl.h"
}
#undef QWEN4_QSA_VERIFY_FUSED

namespace qsa_mega {
using namespace AscendC;
using namespace qwen4_mega;
namespace V = AscendC::MicroAPI;

// Scratch sub-layout inside state_gm + kStActQsaTmpOff (1 MiB budget, all 4 KiB aligned):
constexpr uint64_t kQsaQGateRawOff = kStActQsaTmpOff + 0ULL;       // 4 x 8192 x 2B = 64 KiB
constexpr uint64_t kQsaKRawOff = kStActQsaTmpOff + 65536ULL;       // 4 x 512 x 2B  = 4 KiB
constexpr uint64_t kQsaVRawOff = kStActQsaTmpOff + 69632ULL;       // 4 x 512 x 2B  = 4 KiB
constexpr uint64_t kQsaIdxRawOff = kStActQsaTmpOff + 73728ULL;     // 4 x 640 x 2B  = 5 KiB -> 8 KiB
constexpr uint64_t kQsaQNormOff = kStActQsaTmpOff + 81920ULL;      // 4 x 4096 x 2B = 32 KiB
constexpr uint64_t kQsaGateOutOff = kStActQsaTmpOff + 114688ULL;   // 4 x 4096 x 2B = 32 KiB
constexpr uint64_t kQsaKNormOff = kStActQsaTmpOff + 147456ULL;     // 4 x 512 x 2B  = 4 KiB
constexpr uint64_t kQsaVOutOff = kStActQsaTmpOff + 151552ULL;      // 4 x 512 x 2B  = 4 KiB
constexpr uint64_t kQsaIdxQOff = kStActQsaTmpOff + 155648ULL;      // 4 x 512 x 2B  = 4 KiB -> 8 KiB
constexpr uint64_t kQsaIdxKRawOff = kStActQsaTmpOff + 163840ULL;   // 4 x 128 x 2B  = 1 KiB -> 4 KiB
constexpr uint64_t kQsaExtentOff = kStActQsaTmpOff + 167936ULL;    // int32[4]      = 4 KiB
constexpr uint64_t kQsaLastLiveOff = kStActQsaTmpOff + 180224ULL;  // int32[1]      = 4 KiB
constexpr uint64_t kQsaRoutedXOff = kStActQsaTmpOff + 184320ULL;   // 32 x 2048 x 1B= 64 KiB
constexpr uint64_t kQsaRoutedScOff = kStActQsaTmpOff + 249856ULL;  // 32 x 4B       = 4 KiB
constexpr uint64_t kQsaDummyBiasOff = kStActQsaTmpOff + 253952ULL; // 8192 x 2B     = 16 KiB

__aicore__ inline float BitsToFloat(uint32_t bits)
{
    union {
        uint32_t u;
        float f;
    } cvt;
    cvt.u = bits;
    return cvt.f;
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Sync()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
}

__aicore__ static inline void QueueFp16SlabMega(const LocalTensor<half>& bL1, const GlobalTensor<half>& wGm,
                                                uint32_t ringSlot, uint32_t nGlobalRow, uint32_t curN, uint32_t k,
                                                uint32_t slabElems)
{
    Nd2NzParams nd2nz{};
    nd2nz.ndNum = 1U;
    nd2nz.nValue = static_cast<uint16_t>(curN);
    nd2nz.dValue = static_cast<uint16_t>(k);
    nd2nz.srcDValue = static_cast<uint16_t>(k);
    nd2nz.dstNzC0Stride = static_cast<uint16_t>(curN);
    nd2nz.dstNzNStride = 1U;
    DataCopy(bL1[ringSlot * slabElems], wGm[static_cast<uint64_t>(nGlobalRow) * k], nd2nz);
    if (ringSlot == 0U) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    } else if (ringSlot == 1U) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    } else {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
    }
}

// ============================================================================
// High-Bandwidth Cube FP16 GEMV for [m, k] x [n, k]^T -> [m, n] (k <= 2048, n % 16 == 0)
// Ported verbatim from proven 0-ULP GemvFp16LocalLM (GemvRowsNk<false>): ~85-90 GB/s!
// Replaces pure-vector 4.1 GB/s loop for 10L QSA idx_proj (25 MiB) + ColdPle W_key/W_val (40 MiB): -31.4 ms!
// ============================================================================
__aicore__ __attribute__((noinline)) static void RunFp16GemvNkMega(GM_ADDR xAddr, GM_ADDR wNkAddr, GM_ADDR yAddr,
                                                                   uint32_t m, uint32_t k, uint32_t n)
{
    constexpr uint32_t kFrac = 16U;
    constexpr uint32_t kMaxK = 2048U;
    constexpr uint32_t kNTile = 64U;
    constexpr uint32_t kKTile = 256U;
    constexpr uint32_t kRingSlots = 3U;
    constexpr uint32_t kSlabElems = kNTile * kMaxK;   // 131,072 half = 256 KiB
    constexpr uint32_t kTileBElems = kNTile * kKTile; //  16,384 half =  32 KiB
    constexpr uint32_t kCElems = kFrac * kNTile;      //   1,024 half (2x stride = 4 KiB)
    if (m < 1U || m > kFrac || k < 64U || k > kMaxK || (k % 64U) != 0U || n < kFrac || (n % kFrac) != 0U) {
        return;
    }

    AscendC::InitSocState();
    set_nd_para(1ULL);
    set_loop3_para(1ULL);
    const uint32_t nBlocks = (n + kNTile - 1U) / kNTile;
    const uint32_t kTile = ((k % kKTile) == 0U) ? kKTile : 64U;
    const uint32_t kTiles = k / kTile;

    LocalTensor<half> aL1(TPosition::A1, 0U, kFrac * kMaxK);
    LocalTensor<half> bL1(TPosition::B1, kFrac * kMaxK * sizeof(half), kRingSlots * kSlabElems);
    LocalTensor<half> aL0(TPosition::A2, 0U, kFrac * kMaxK);
    LocalTensor<half> bL0(TPosition::B2, 0U, 2U * kTileBElems);
    LocalTensor<half> cL0(TPosition::CO1, 0U, 2U * 2U * kCElems);

    GlobalTensor<half> xGm, wGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xAddr), static_cast<uint64_t>(m) * k);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wNkAddr), static_cast<uint64_t>(n) * k);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr), static_cast<uint64_t>(m) * n);

    Nd2NzParams nd2nzA{};
    nd2nzA.ndNum = 1U;
    nd2nzA.nValue = static_cast<uint16_t>(m);
    nd2nzA.dValue = static_cast<uint16_t>(k);
    nd2nzA.srcDValue = static_cast<uint16_t>(k);
    nd2nzA.dstNzC0Stride = kFrac;
    nd2nzA.dstNzNStride = 1U;
    DataCopy(aL1, xGm, nd2nzA);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    LoadData2DParams loadA{};
    loadA.repeatTimes = static_cast<uint8_t>(k / kFrac);
    loadA.srcStride = 1U;
    LoadData(aL0, aL1, loadA);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);

    const uint32_t prime = (nBlocks < kRingSlots) ? nBlocks : kRingSlots;
    for (uint32_t s = 0U; s < prime; ++s) {
        const uint32_t off = s * kNTile;
        const uint32_t curN = (n - off < kNTile) ? (n - off) : kNTile;
        QueueFp16SlabMega(bL1, wGm, s, off, curN, k, kSlabElems);
    }

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);

    uint32_t globalTile = 0U;
    for (uint32_t nb = 0U; nb < nBlocks; ++nb) {
        const uint32_t ring = nb % kRingSlots;
        const uint32_t off = nb * kNTile;
        const uint32_t curN = (n - off < kNTile) ? (n - off) : kNTile;
        const uint32_t cSlot = nb & 1U;

        LoadData2DParams loadB{};
        loadB.repeatTimes = static_cast<uint8_t>((kTile / kFrac) * (curN / kFrac));
        loadB.srcStride = 1U;

        MmadParams mul{};
        mul.m = kFrac;
        mul.n = static_cast<uint16_t>(curN);
        mul.k = static_cast<uint16_t>(kTile);

        if (ring == 0U) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        } else if (ring == 1U) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        } else {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        }
        if (cSlot == 0U) {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        } else {
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        }

        for (uint32_t kt = 0U; kt < kTiles; ++kt, ++globalTile) {
            const uint32_t bSlot = globalTile & 1U;
            if (bSlot == 0U) {
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            } else {
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            }
            LoadData(bL0[bSlot * kTileBElems], bL1[ring * kSlabElems + kt * kTile * curN], loadB);
            if (bSlot == 0U) {
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            } else {
                set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
            }

            if (kt + 1U == kTiles && nb + kRingSlots < nBlocks) {
                const uint32_t nextNb = nb + kRingSlots;
                const uint32_t nextOff = nextNb * kNTile;
                const uint32_t nextN = (n - nextOff < kNTile) ? (n - nextOff) : kNTile;
                if (ring == 0U) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
                } else if (ring == 1U) {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
                } else {
                    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
                    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
                }
                QueueFp16SlabMega(bL1, wGm, ring, nextOff, nextN, k, kSlabElems);
            }

            if (bSlot == 0U) {
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
            } else {
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
            }
            mul.cmatrixInitVal = (kt == 0U);
            Mmad(cL0[cSlot * 2U * kCElems], aL0[kt * kFrac * kTile], bL0[bSlot * kTileBElems], mul);
            if (bSlot == 0U) {
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
            } else {
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
            }
        }

        if (cSlot == 0U) {
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
        } else {
            set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
            wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        }

        FixpipeParamsV220 fixParams{};
        fixParams.mSize = static_cast<uint16_t>(m);
        fixParams.nSize = static_cast<uint16_t>(curN);
        fixParams.srcStride = kFrac;
        fixParams.dstStride = (m == 1U) ? curN : n;
        fixParams.ndNum = 1U;
        Fixpipe<half, half, CFG_ROW_MAJOR>(yGm[static_cast<uint64_t>(off)], cL0[cSlot * 2U * kCElems], fixParams);
        // Prevent Kirin X90 AIC_ERROR 0x40000 L0C bank conflict on small mFrac (mFrac == 16 <= 32).
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        if (cSlot == 0U) {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        } else {
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        }
    }

    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    PipeBarrier<PIPE_FIX>();
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ static inline void SetZnRingEv(uint32_t ring, bool isMte2ToMte1)
{
    if (isMte2ToMte1) {
        if (ring == 0U) {
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        } else if (ring == 1U) {
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
        } else if (ring == 2U) {
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        } else if (ring == 3U) {
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        } else if (ring == 4U) {
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
        } else {
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
        }
    } else {
        if (ring == 0U) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        } else if (ring == 1U) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        } else if (ring == 2U) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        } else if (ring == 3U) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID3);
        } else if (ring == 4U) {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        } else {
            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        }
    }
}

__aicore__ static inline void WaitZnRingMte2(uint32_t ring)
{
    if (ring == 0U) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    } else if (ring == 1U) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    } else if (ring == 2U) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    } else if (ring == 3U) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
    } else if (ring == 4U) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }
}

// ============================================================================
// Wave 2.5 P0-1: 88-92 GB/s Contiguous 1D FRACTAL_ZN FP16 GEMV (ZERO Nd2NzParams!)
// 100% isomorphic to real-silicon-verified RunFusedAbProjFp16:
//   - Weight layout: [N/128, K/16, 8, n0=16, k0=16] FP16 (N % 128 == 0, K % 128 == 0, K <= 2048).
//   - 4-slot 32 KiB L1 ring (128 KiB, EVENT_ID0..3) + 2-slot 32 KiB L0B ping-pong (EVENT_ID4..5) + single cL0[0].
// ============================================================================
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv6Ring(uint32_t ring)
{
    if (ring == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (ring == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (ring == 2U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else if (ring == 3U) {
        set_flag(Src, Dst, EVENT_ID3);
    } else if (ring == 4U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv6Ring(uint32_t ring)
{
    if (ring == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (ring == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (ring == 2U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else if (ring == 3U) {
        wait_flag(Src, Dst, EVENT_ID3);
    } else if (ring == 4U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}

__aicore__ __attribute__((noinline)) static void RunFp16GemvZn128Mega(GM_ADDR xAddr, GM_ADDR wZnAddr, GM_ADDR yAddr,
                                                                      uint32_t m, uint32_t k, uint32_t n)
{
    constexpr uint32_t kFrac = 16U;
    constexpr uint32_t kMaxK = 2048U;
    constexpr uint32_t kNTile = 128U;
    constexpr uint32_t kSubK = 128U;                             // 8 K-blocks x 8 N-blocks = 64 fractals = 32 KiB
    constexpr uint32_t kSlabElems = kSubK * kNTile;              // 16,384 halfs = 32 KiB
    constexpr uint32_t kBundleSlabs = 4U;                        // 4 x 32 KiB = 128 KiB contiguous MTE2 burst
    constexpr uint32_t kBundleElems = kBundleSlabs * kSlabElems; // 65,536 halfs = 128 KiB
    constexpr uint32_t kRingSlots = 6U;          // 6 x 128 KiB = 768 KiB L1 (+64 KiB aL1 = 832 KiB <= 1024 KiB)
    constexpr uint32_t kCElems = kFrac * kNTile; // 2,048 halfs = 4 KiB single cL0 (0 L0C bank conflict on dav-l300)
    static_assert(65536U + kRingSlots * kBundleElems * sizeof(half) <= 1024U * 1024U, "Zn128 L1 overflow");
    static_assert(2U * kSlabElems * sizeof(half) <= 64U * 1024U, "Zn128 L0B overflow");
    static_assert(kCElems * sizeof(half) <= 128U * 1024U, "Zn128 L0C overflow");
    if (m < 1U || m > kFrac || k < kSubK || k > kMaxK || (k % (kSubK * kBundleSlabs)) != 0U || n < kNTile ||
        (n % kNTile) != 0U) {
        return;
    }

    AscendC::InitSocState();
    set_nd_para(1ULL);
    set_loop3_para(1ULL);

    const uint32_t nBlocks = n / kNTile;
    const uint32_t kSteps = k / kSubK; // 16 for K=2048
    const uint32_t totalSlabs = nBlocks * kSteps;
    const uint32_t totalBundles = totalSlabs / kBundleSlabs;

    LocalTensor<half> aL1(TPosition::A1, 0U, kFrac * kMaxK);                 //  64 KiB
    LocalTensor<half> bL1(TPosition::B1, 65536U, kRingSlots * kBundleElems); // 768 KiB
    LocalTensor<half> aL0(TPosition::A2, 0U, kFrac * kMaxK);                 //  64 KiB
    LocalTensor<half> bL0(TPosition::B2, 0U, 2U * kSlabElems);               //  64 KiB
    LocalTensor<half> cL0(TPosition::CO1, 0U, kCElems);                      //   4 KiB

    GlobalTensor<half> xGm, wGm, yGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xAddr), static_cast<uint64_t>(m) * k);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wZnAddr), static_cast<uint64_t>(n) * k);
    yGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yAddr), static_cast<uint64_t>(m) * n);

    Nd2NzParams nd2nzA{};
    nd2nzA.ndNum = 1U;
    nd2nzA.nValue = static_cast<uint16_t>(m);
    nd2nzA.dValue = static_cast<uint16_t>(k);
    nd2nzA.srcDValue = static_cast<uint16_t>(k);
    nd2nzA.dstNzC0Stride = kFrac;
    nd2nzA.dstNzNStride = 1U;
    DataCopy(aL1, xGm, nd2nzA);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);

    // 128 KiB contiguous linear bursts (4 x 32 KiB, blockLen = 1024 <= 1024 hardware limit)
    const DataCopyParams burst128K{4U, 1024U, 0U, 0U};
    const uint32_t prime = (totalBundles < kRingSlots) ? totalBundles : kRingSlots;
    for (uint32_t b = 0U; b < prime; ++b) {
        DataCopy(bL1[b * kBundleElems], wGm[static_cast<uint64_t>(b) * kBundleElems], burst128K);
        SetEv6Ring<PIPE_MTE2, PIPE_MTE1>(b);
    }

    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    LoadData2DParams loadA{};
    loadA.repeatTimes = static_cast<uint8_t>(k / kFrac);
    loadA.srcStride = 1U;
    LoadData(aL0, aL1, loadA);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID7);

    LoadData2DParams loadB{};
    loadB.repeatTimes = static_cast<uint8_t>((kSubK / kFrac) * (kNTile / kFrac)); // 64
    loadB.srcStride = 1U;

    MmadParams mul{};
    mul.m = kFrac;
    mul.n = kNTile;
    mul.k = kSubK;

    FixpipeParamsV220 fixParams{};
    fixParams.mSize = static_cast<uint16_t>(m);
    fixParams.nSize = kNTile;
    fixParams.srcStride = kFrac;
    fixParams.dstStride = (m == 1U) ? kNTile : n;
    fixParams.ndNum = 1U;

    // True 1-step lookahead on bL0[0/1] across all nBlocks x kSteps + single cL0 (prevents dav-l300 L0C bank conflict)!
    WaitEv6Ring<PIPE_MTE2, PIPE_MTE1>(0U);
    LoadData(bL0[0U], bL1[0U], loadB);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);

    uint32_t globalStep = 0U;
    for (uint32_t nb = 0U; nb < nBlocks; ++nb) {
        for (uint32_t st = 0U; st < kSteps; ++st, ++globalStep) {
            const uint32_t curB = globalStep & 1U;
            const uint32_t nxtB = curB ^ 1U;

            if (globalStep + 1U < totalSlabs) {
                const uint32_t nxtSlab = globalStep + 1U;
                const uint32_t nxtBundle = nxtSlab >> 2U;
                const uint32_t nxtSub = nxtSlab & 3U;
                const uint32_t nxtRing = nxtBundle % kRingSlots;
                if (nxtSub == 0U) {
                    WaitEv6Ring<PIPE_MTE2, PIPE_MTE1>(nxtRing);
                }
                if (globalStep >= 1U) {
                    if (nxtB == 0U) {
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                    } else {
                        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                    }
                }
                LoadData(bL0[nxtB * kSlabElems], bL1[nxtRing * kBundleElems + nxtSub * kSlabElems], loadB);
                if (nxtB == 0U) {
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
                } else {
                    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
                }
                if (nxtSub == (kBundleSlabs - 1U) && (nxtBundle + kRingSlots < totalBundles)) {
                    SetEv6Ring<PIPE_MTE1, PIPE_MTE2>(nxtRing);
                    WaitEv6Ring<PIPE_MTE1, PIPE_MTE2>(nxtRing);
                    const uint32_t pfBundle = nxtBundle + kRingSlots;
                    DataCopy(bL1[nxtRing * kBundleElems], wGm[static_cast<uint64_t>(pfBundle) * kBundleElems],
                             burst128K);
                    SetEv6Ring<PIPE_MTE2, PIPE_MTE1>(nxtRing);
                }
            }

            if (curB == 0U) {
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
            } else {
                wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID5);
            }
            mul.cmatrixInitVal = (st == 0U);
            Mmad(cL0, aL0[st * kFrac * kSubK], bL0[curB * kSlabElems], mul);
            if (globalStep + 2U < totalSlabs) {
                if (curB == 0U) {
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                } else {
                    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                }
            }
        }

        set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
        Fixpipe<half, half, CFG_ROW_MAJOR>(yGm[static_cast<uint64_t>(nb) * kNTile], cL0, fixParams);
        PipeBarrier<PIPE_FIX>();
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    }

    PipeBarrier<PIPE_FIX>();
    set_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_FIX, PIPE_S, EVENT_ID7);
    PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// In-kernel mHC Residual + Per-Stream RMSNorm + 4->1 Stream Mix + Dynamic A8 Quant
// Updates h_wide[m, 8192] in place and writes x_mixed[m, 2048], x_a8[m, 2048], x_scale[m].
// ============================================================================
constexpr V::CastTrait kF32ToI16 = {V::RegLayout::ZERO, V::SatMode::NO_SAT, V::MaskMergeMode::ZEROING,
                                    RoundMode::CAST_RINT};
constexpr V::CastTrait kI16ToF16 = {V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING,
                                    RoundMode::CAST_ROUND};
constexpr V::CastTrait kF16ToI8 = {V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING,
                                   RoundMode::CAST_TRUNC};

__aicore__ inline void RunMhcMixQuantMega(GM_ADDR hWideAddr, GM_ADDR layerOutAddr, GM_ADDR normGainAddr,
                                          GM_ADDR xMixedOutAddr, GM_ADDR xA8OutAddr, GM_ADDR xScaleOutAddr, uint32_t m,
                                          float epsilon, bool addResidual)
{
    constexpr uint32_t kH = kHiddenSize;     // 2048
    constexpr uint32_t kW = kWideHiddenSize; // 8192

    LocalTensor<half> ubWide(TPosition::VECCALC, 0U, kW);         // 16 KiB (1 row at a time)
    LocalTensor<half> ubLayer(TPosition::VECCALC, 16384U, kH);    // 4 KiB
    LocalTensor<half> ubGain(TPosition::VECCALC, 20480U, kW);     // 16 KiB
    LocalTensor<float> ubMixF32(TPosition::VECCALC, 36864U, kH);  // 8 KiB
    LocalTensor<half> ubMixF16(TPosition::VECCALC, 45056U, kH);   // 4 KiB
    LocalTensor<int8_t> ubCodes(TPosition::VECCALC, 49152U, kH);  // 2 KiB
    LocalTensor<float> ubScales(TPosition::VECCALC, 51200U, 16U); // 64 B

    GlobalTensor<half> wideGm, layerGm, gainGm, mixGm;
    GlobalTensor<int8_t> a8Gm;
    GlobalTensor<float> scGm;
    wideGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(hWideAddr), static_cast<uint64_t>(m) * kW);
    layerGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(layerOutAddr), static_cast<uint64_t>(m) * kH);
    gainGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(normGainAddr), kW);
    mixGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xMixedOutAddr), static_cast<uint64_t>(m) * kH);
    a8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(xA8OutAddr), static_cast<uint64_t>(m) * kH);
    scGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xScaleOutAddr), m);

    DataCopy(ubGain, gainGm, kW);
    Sync<PIPE_MTE2, PIPE_V>();

    auto* wBase = reinterpret_cast<__ubuf__ half*>(ubWide.GetPhyAddr());
    auto* lBase = reinterpret_cast<__ubuf__ half*>(ubLayer.GetPhyAddr());
    auto* gBase = reinterpret_cast<__ubuf__ half*>(ubGain.GetPhyAddr());
    auto* mF32 = reinterpret_cast<__ubuf__ float*>(ubMixF32.GetPhyAddr());
    auto* mF16 = reinterpret_cast<__ubuf__ half*>(ubMixF16.GetPhyAddr());
    auto* cPtr = reinterpret_cast<__ubuf__ int8_t*>(ubCodes.GetPhyAddr());
    auto* sPtr = reinterpret_cast<__ubuf__ float*>(ubScales.GetPhyAddr());

    for (uint32_t r = 0U; r < m; ++r) {
        DataCopy(ubWide, wideGm[static_cast<uint64_t>(r) * kW], kW);
        if (addResidual) {
            DataCopy(ubLayer, layerGm[static_cast<uint64_t>(r) * kH], kH);
        }
        Sync<PIPE_MTE2, PIPE_V>();

        // Optional residual add into all 4 streams (0.25 residual injection + in-place wide update)
        if (addResidual) {
            __VEC_SCOPE__
            {
                auto all = V::CreateMask<float>();
                for (uint16_t s = 0U; s < 4U; ++s) {
                    auto* dst = wBase + static_cast<uint32_t>(s) * kH;
                    for (uint16_t c = 0U; c < static_cast<uint16_t>(kH); c += 64U) {
                        V::RegTensor<float> a, b;
                        qwen4_hc::Load(a, dst + c, all);
                        qwen4_hc::Load(b, lBase + c, all);
                        V::Add(a, a, b, all);
                        qwen4_hc::Store(dst + c, a, all);
                    }
                }
            }
            Sync<PIPE_V, PIPE_MTE3>();
            DataCopy(wideGm[static_cast<uint64_t>(r) * kW], ubWide, kW);
            Sync<PIPE_MTE3, PIPE_V>();
        }

        // 4-stream Per-stream RMSNorm + uniform 4->1 mix + dynamic A8 quant
        __VEC_SCOPE__
        {
            auto all = V::CreateMask<float>();
            auto first = V::CreateMask<float, V::MaskPattern::VL1>();
            auto allHalf = V::CreateMask<half>();
            for (uint16_t c = 0U; c < static_cast<uint16_t>(kH); c += 64U) {
                V::RegTensor<float> z;
                V::Duplicate(z, 0.0f, all);
                V::DataCopy(mF32 + c, z, all);
            }
            V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

            for (uint16_t s = 0U; s < 4U; ++s) {
                auto* x = wBase + static_cast<uint32_t>(s) * kH;
                auto* g = gBase + static_cast<uint32_t>(s) * kH;
                V::RegTensor<float> sq0, sq1, mean, inv, factor, ones;
                V::Duplicate(sq0, 0.0f, all);
                V::Duplicate(sq1, 0.0f, all);
                for (uint16_t c = 0U; c < static_cast<uint16_t>(kH); c += 128U) {
                    V::RegTensor<float> v0, v1;
                    qwen4_hc::Load(v0, x + c, all);
                    qwen4_hc::Load(v1, x + c + 64U, all);
                    V::MulAddDst(sq0, v0, v0, all);
                    V::MulAddDst(sq1, v1, v1, all);
                }
                V::Add(sq0, sq0, sq1, all);
                V::ReduceSum(mean, sq0, all);
                V::Muls(mean, mean, 1.0f / static_cast<float>(kH), first);
                V::Adds(mean, mean, epsilon, first);
                V::Duplicate(ones, 1.0f, first);
                qwen4_hc::RefineInverse(inv, mean, ones, first);
                V::Duplicate(factor, inv, all);

                for (uint16_t c = 0U; c < static_cast<uint16_t>(kH); c += 64U) {
                    V::RegTensor<float> v, w, acc;
                    qwen4_hc::Load(v, x + c, all);
                    qwen4_hc::Load(w, g + c, all);
                    V::Adds(w, w, 1.0f, all);
                    V::Mul(v, v, factor, all);
                    V::Mul(v, v, w, all);
                    V::Muls(v, v, 0.25f, all);
                    V::DataCopy(acc, mF32 + c);
                    V::Add(acc, acc, v, all);
                    V::DataCopy(mF32 + c, acc, all);
                }
                V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
            }

            // Round mixed to FP16 & compute max_abs for A8 quant
            V::RegTensor<float> maxVec, red, stepVec;
            V::Duplicate(maxVec, 0.0f, all);
            for (uint16_t c = 0U; c < static_cast<uint16_t>(kH); c += 64U) {
                V::RegTensor<float> v, av;
                V::DataCopy(v, mF32 + c);
                qwen4_hc::Store(mF16 + c, v, all);
                qwen4_hc::RoundHalf(v, all);
                V::DataCopy(mF32 + c, v, all);
                V::Abs(av, v, all);
                V::Max(maxVec, maxVec, av, all);
            }
            V::ReduceMax(red, maxVec, all);
            V::Muls(red, red, 1.0f / 127.0f, first);
            V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(sPtr + r, red, first);
            V::Duplicate(stepVec, red, all);
            V::Maxs(stepVec, stepVec, 1e-30f, all);
            V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

            for (uint16_t c = 0U; c < static_cast<uint16_t>(kH); c += 64U) {
                V::RegTensor<float> v;
                V::RegTensor<int16_t> i16;
                V::RegTensor<half> h16;
                V::DataCopy(v, mF32 + c);
                V::Div(v, v, stepVec, all);
                V::Cast<int16_t, float, kF32ToI16>(i16, v, all);
                V::Cast<half, int16_t, kI16ToF16>(h16, i16, all);
                V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(wBase + c, h16, all);
            }
            V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
            for (uint16_t c = 0U; c < static_cast<uint16_t>(kH); c += 128U) {
                V::RegTensor<half> h128;
                V::RegTensor<int8_t> c128;
                V::DataCopy(h128, wBase + c);
                V::Cast<int8_t, half, kF16ToI8>(c128, h128, allHalf);
                V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(cPtr + c, c128, allHalf);
            }
        }
        Sync<PIPE_V, PIPE_MTE3>();
        DataCopy(mixGm[static_cast<uint64_t>(r) * kH], ubMixF16, kH);
        DataCopy(a8Gm[static_cast<uint64_t>(r) * kH], ubCodes, kH);
        Sync<PIPE_MTE3, PIPE_MTE2>();
    }
    DataCopyPad(scGm, ubScales, DataCopyExtParams{1U, static_cast<uint32_t>(m * sizeof(float)), 0U, 0U, 0U});
    PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// In-kernel MoE W3W3_G64 (reuses gate_w3::Produce<true> + down_w4::ProjectW3)
// ============================================================================
__aicore__ inline void RunMoeW3LayerMega(GM_ADDR xRoutedAddr, GM_ADDR tokenScalesAddr, GM_ADDR groupCountAddr,
                                         GM_ADDR expandedRowIdxAddr, GM_ADDR probScalesAddr, GM_ADDR sharedOutAddr,
                                         GM_ADDR sharedGateAddr, GM_ADDR moeGateLoAddr, GM_ADDR moeGateHiAddr,
                                         GM_ADDR moeGateScAddr, GM_ADDR moeDownLoAddr, GM_ADDR moeDownHiAddr,
                                         GM_ADDR moeDownScAddr, GM_ADDR yOutAddr, uint32_t combineTokens,
                                         uint32_t experts)
{
    constexpr uint32_t kTopK = 8U;
    const uint32_t rows = combineTokens * kTopK;
    if (rows == 0U || rows > gate_w3::kMaxRoutedRows || experts == 0U || experts > 256U) {
        return;
    }

    constexpr uint32_t kGateAB = gate_w3::kInput * gate_w3::kCubeM;
    constexpr uint32_t kDownAB = down_w4::kInput * down_w4::kCubeM;
    constexpr uint32_t kAccumL1Bytes = 4U * down_w4::kOutput * sizeof(float);
    constexpr uint32_t kS4L1RingBytes = 2U * gate_w3::kHalfS4Bytes;
    constexpr uint32_t kGateBankBytes = gate_w3::kSlabSlots * gate_w3::kSlabBytes;
    constexpr uint32_t kDownBankBytes = 2U * down_w4::kSlabBytes;
    constexpr uint32_t kSharedAccumElements = 2U * gate_w3::kDotTile;
    constexpr uint32_t kUbPoolBytes = 124U * 1024U;

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;
    const auto gateA1 = l1.Alloc<TPosition::A1, int8_t, kGateAB>();
    const auto downA1 = l1.Alloc<TPosition::A1, int8_t, kDownAB>();
    const auto accumL1 = l1.Alloc<TPosition::A1, float, 4U * down_w4::kOutput>();
    const auto s4L1Ring = l1.Alloc<TPosition::B1, int8_t, kS4L1RingBytes>();
    const auto gateBank = l1.Alloc<TPosition::B1, int8_t, kGateBankBytes>();
    const auto downBank = l1.Alloc<TPosition::B1, int8_t, kDownBankBytes>();
    const auto gateA2 = l0a.Alloc<TPosition::A2, int8_t, kGateAB>();
    const auto downA2 = l0a.Alloc<TPosition::A2, int8_t, kDownAB>();
    const auto b2 = l0b.Alloc<TPosition::B2, int8_t, 2U * gate_w3::kWeightTile>();
    const auto accum = l0c.Alloc<TPosition::CO1, int32_t, kSharedAccumElements>();
    const auto ubPool = ub.Alloc<TPosition::VECCALC, int32_t, kUbPoolBytes / sizeof(int32_t)>();
    const auto tokens = ub.Alloc<TPosition::VECCALC, float, gate_w3::kMaxRoutedRows>();
    const auto scaled = ub.Alloc<TPosition::VECCALC, float, gate_w3::kMaxRoutedRows>();
    const auto routeWeightsUb = ub.Alloc<TPosition::VECCALC, float, gate_w3::kMaxRoutedRows>();
    const auto ranges = ub.Alloc<TPosition::VECCALC, int64_t, 256U>();

    GlobalTensor<int8_t> activation, gateWLo, gateWHi, downPacked, downWHi;
    GlobalTensor<half> gateFactors, downFactors, output;
    GlobalTensor<float> inputScale;
    GlobalTensor<int64_t> routeData;
    activation.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(xRoutedAddr),
                               static_cast<uint64_t>(rows) * gate_w3::kInput);
    gateWLo.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(moeGateLoAddr));
    gateWHi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(moeGateHiAddr));
    downPacked.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(moeDownLoAddr));
    downWHi.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(moeDownHiAddr));
    gateFactors.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(moeGateScAddr));
    downFactors.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(moeDownScAddr));
    inputScale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tokenScalesAddr), rows);
    routeData.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(groupCountAddr), experts);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yOutAddr),
                           static_cast<uint64_t>(combineTokens) * down_w4::kOutput);

    const uint32_t listRows = rows < experts ? rows : experts;
    uint8_t routeToken[32];
    float routeWeight[32];

    GlobalTensor<int32_t> invGm;
    GlobalTensor<half> probGm, sharedGm, sgGm;
    invGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(expandedRowIdxAddr), rows);
    probGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(probScalesAddr), rows);
    sharedGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sharedOutAddr),
                             static_cast<uint64_t>(combineTokens) * down_w4::kOutput);
    sgGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(sharedGateAddr), combineTokens);

    auto invUb = ubPool[2048];
    auto probHalfUb = ubPool[2112].ReinterpretCast<half>();
    auto sgHalfUb = ubPool[2144].ReinterpretCast<half>();
    auto probF32Ub = ubPool[2176].ReinterpretCast<float>();
    auto sgF32Ub = ubPool[2240].ReinterpretCast<float>();
    auto accumRowsUb = ubPool[8192].ReinterpretCast<float>();
    auto sharedHalfUb = ubPool[16384].ReinterpretCast<half>();

    DataCopy(ranges, routeData, listRows);
    DataCopy(tokens, inputScale, rows);
    DataCopyPad(invUb, invGm, {1U, rows * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U},
                DataCopyPadExtParams<int32_t>{false, 0U, 0U, 0});
    DataCopyPad(probHalfUb, probGm, {1U, rows * static_cast<uint32_t>(sizeof(half)), 0U, 0U, 0U},
                DataCopyPadExtParams<half>{false, 0U, 0U, static_cast<half>(0.0f)});
    DataCopyPad(sgHalfUb, sgGm, {1U, combineTokens * static_cast<uint32_t>(sizeof(half)), 0U, 0U, 0U},
                DataCopyPadExtParams<half>{false, 0U, 0U, static_cast<half>(0.0f)});
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    DataCopy(sharedHalfUb, sharedGm, combineTokens * down_w4::kOutput);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);

    Duplicate(ubPool, int32_t{0}, down_w4::kCubeM * down_w4::kInput / sizeof(int32_t));
    down_w4::SyncPipe<PIPE_V, PIPE_MTE3>();
    DataCopy(downA1, ubPool.ReinterpretCast<int8_t>(), down_w4::kCubeM * down_w4::kInput);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    Cast(probF32Ub, probHalfUb, RoundMode::CAST_NONE, 32U);
    Cast(sgF32Ub, sgHalfUb, RoundMode::CAST_NONE, 8U);
    down_w4::SyncPipe<PIPE_V, PIPE_S>();
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    for (uint32_t i = 0U; i < 32U; ++i) {
        routeToken[i] = 0U;
        routeWeight[i] = 0.0f;
        routeWeightsUb.SetValue(i, 0.0f);
    }
    for (uint32_t tok = 0U; tok < combineTokens; ++tok) {
        for (uint32_t rank = 0U; rank < kTopK; ++rank) {
            const uint32_t rt = static_cast<uint32_t>(invUb.GetValue(rank * combineTokens + tok));
            if (rt < rows) {
                const float w = probF32Ub.GetValue(tok * kTopK + rank);
                routeToken[rt] = static_cast<uint8_t>(tok);
                routeWeight[rt] = w;
                routeWeightsUb.SetValue(rt, w);
            }
        }
    }
    down_w4::SyncPipe<PIPE_S, PIPE_V>();

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    {
        auto* dst = reinterpret_cast<__ubuf__ float*>(accumRowsUb.GetPhyAddr());
        auto* src = reinterpret_cast<__ubuf__ half*>(sharedHalfUb.GetPhyAddr());
        auto* sc = reinterpret_cast<__ubuf__ float*>(sgF32Ub.GetPhyAddr());
        __VEC_SCOPE__
        {
            auto all = V::CreateMask<float>();
            for (uint16_t r = 0U; r < static_cast<uint16_t>(combineTokens); ++r) {
                V::RegTensor<float> gs;
                V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(gs, sc + r);
                const uint32_t rowOff = static_cast<uint32_t>(r) * down_w4::kOutput;
                for (uint16_t col = 0U; col < static_cast<uint16_t>(down_w4::kOutput); col += 64U) {
                    V::RegTensor<half> raw;
                    V::RegTensor<float> val;
                    V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(raw, src + rowOff + col);
                    V::Cast<float, half, down_w4::kHalfToFloat>(val, raw, all);
                    V::Mul(val, val, gs, all);
                    V::DataCopy(dst + rowOff + col, val, all);
                }
            }
        }
    }
    down_w4::SyncPipe<PIPE_V, PIPE_MTE3>();
    DataCopy(accumL1, accumRowsUb, combineTokens * down_w4::kOutput);
    down_w4::SyncPipe<PIPE_MTE3, PIPE_MTE1>();
    down_w4::SyncPipe<PIPE_MTE3, PIPE_V>();
    down_w4::SyncPipe<PIPE_MTE3, PIPE_FIX>();

    uint32_t item = 0U;
    auto range = qwen4_expert_ranges::Read(ranges, 0);
    bool prefetched = false;
    for (uint32_t row = 0U; row < rows;) {
        if (row == range.end && item + 1U < listRows)
            range = qwen4_expert_ranges::Read(ranges, ++item);
        if (row < range.begin || row >= range.end || range.end > rows || range.expert >= experts)
            break;
        const uint32_t count = range.end - row;
        const uint32_t batch = count < gate_w3::kBatch ? count : gate_w3::kBatch;
        const uint32_t following = row + batch;
        bool hasNext = following < rows;
        uint32_t nextExpert = range.expert;
        uint32_t nextBatch = 0U;
        if (hasNext) {
            if (following == range.end) {
                if (item + 1U >= listRows) {
                    hasNext = false;
                } else {
                    const auto next = qwen4_expert_ranges::Read(ranges, item + 1U);
                    if (next.begin != following || next.end <= following || next.end > rows || next.expert >= experts) {
                        hasNext = false;
                    } else {
                        nextExpert = next.expert;
                        const uint32_t nextCount = next.end - next.begin;
                        nextBatch = nextCount < gate_w3::kBatch ? nextCount : gate_w3::kBatch;
                    }
                }
            } else {
                const uint32_t nextCount = range.end - following;
                nextBatch = nextCount < gate_w3::kBatch ? nextCount : gate_w3::kBatch;
            }
        }
        LocalTensor<int8_t> codes;
        gate_w3::Produce<true>(activation, gateWLo, gateWHi, gateFactors, tokens[row], gateA1, gateA2, gateBank,
                               s4L1Ring, b2, accum, ubPool, row, range.expert, batch, codes, scaled, downPacked,
                               downWHi, downBank, downFactors, prefetched, false);
        down_w4::PackLocalA8(downA1, codes, batch);
        down_w4::ProjectW3(output, scaled, downA1, downA2, downBank, s4L1Ring, b2, accum, ubPool, row, range.expert,
                           batch, gateWLo, gateWHi, gateBank, nextExpert, hasNext, activation, gateFactors, gateA1,
                           downFactors, following, nextBatch, false, accumL1, routeWeightsUb, routeToken, routeWeight,
                           combineTokens);
        prefetched = hasNext;
        row = following;
    }

    auto outHalfUb = ubPool.ReinterpretCast<half>();
    auto outF32Ub = ubPool[4096].ReinterpretCast<float>();
    down_w4::SyncPipe<PIPE_MTE3, PIPE_MTE1>();
    DataCopy(outF32Ub, accumL1, combineTokens * down_w4::kOutput);
    down_w4::SyncPipe<PIPE_MTE1, PIPE_V>();
    {
        auto* dst = reinterpret_cast<__ubuf__ half*>(outHalfUb.GetPhyAddr());
        auto* src = reinterpret_cast<__ubuf__ float*>(outF32Ub.GetPhyAddr());
        const uint16_t total = static_cast<uint16_t>(combineTokens * down_w4::kOutput);
        __VEC_SCOPE__
        {
            auto all = V::CreateMask<float>();
            for (uint16_t col = 0U; col < total; col += 64U) {
                V::RegTensor<float> val;
                V::RegTensor<half> enc;
                V::DataCopy(val, src + col);
                V::Cast<half, float, down_w4::kToHalf>(enc, val, all);
                V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(dst + col, enc, all);
            }
        }
    }
    down_w4::SyncPipe<PIPE_V, PIPE_MTE3>();
    DataCopy(output, outHalfUb, combineTokens * down_w4::kOutput);
    PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// QsaFullLayerMega: Full QSA Super-Layer (ZERO cross-op dispatch, external 256K KV35!)
//   1. mHC1 (Residual + Per-stream RMSNorm + Mix + Dynamic A8 Quant)
//   2. QSA Q+Gate (W4A8) + K (W4A8) + V (W4A8) + Idx (FP16) projections
//   3. QsaQkvRmsNormRope (qwen4_prepare::Prepare<true>)
//   4. QsaDecodeFused (external kv_arena / kv_scale_arena / idx_arena / rope_table -> 8K..256K!)
//   5. QSA Out o_proj (W4A8 [4, 4096] -> [4, 2048])
//   6. mHC2 (Residual + Per-stream RMSNorm + Mix + Dynamic A8 Quant)
//   7. Optional MoE W3W3_G64 (when desc.moeGateWLoOff != 0xFFFFFFFFU)
// ============================================================================
struct MegaW8a8DenseOutput {
    GlobalTensor<half> y;
    uint32_t n;

    __aicore__ inline void Prefetch(uint32_t, uint32_t) {}

    __aicore__ inline void Store(w8a8::DecodeChunk& data)
    {
        data.ProjectTo(data.values, 0U, data.cols);
        const DataCopyParams copy{data.rows, static_cast<uint16_t>(data.cols / 16U), 0U,
                                  static_cast<uint16_t>((n - data.cols) / 16U)};
        w8a8::Fence<HardEvent::V_MTE3>();
        DataCopy(y[data.base], data.values, copy);
    }
};

__aicore__ __attribute__((noinline)) static void RunW8a8DenseBurstMega(GM_ADDR xA8Addr, GM_ADDR packedWAddr,
                                                                       GM_ADDR zeroBiasAddr, GM_ADDR xScaleAddr,
                                                                       GM_ADDR wScaleAddr, GM_ADDR yOutAddr, uint32_t m,
                                                                       uint32_t k, uint32_t n)
{
    AscendC::InitSocState();
    set_nd_para(1ULL);
    set_loop3_para(1ULL);
    const W8a8DenseTiling plan{m, n, k, 0U};
    const w8a8::DenseArgs args{xA8Addr, packedWAddr, zeroBiasAddr, xScaleAddr, wScaleAddr, yOutAddr};
    LocalMemAllocator<Hardware::UB> ub;
    w8a8::DecodeBurst projection;
    projection.Init(ub, args, plan, false);
    MegaW8a8DenseOutput output;
    output.y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yOutAddr), static_cast<uint64_t>(m) * n);
    output.n = n;
    projection.Run(output);
    PipeBarrier<PIPE_ALL>();
}

__aicore__ __attribute__((noinline)) static void RunW8a8MultiProj3BurstMega(
    GM_ADDR xA8Addr, GM_ADDR xScaleAddr, GM_ADDR w0Addr, GM_ADDR sc0Addr, GM_ADDR y0Addr, uint32_t n0, GM_ADDR w1Addr,
    GM_ADDR sc1Addr, GM_ADDR y1Addr, uint32_t n1, GM_ADDR w2Addr, GM_ADDR sc2Addr, GM_ADDR y2Addr, uint32_t n2,
    uint32_t m, uint32_t k)
{
    AscendC::InitSocState();
    set_nd_para(1ULL);
    set_loop3_para(1ULL);
    const W8a8DenseTiling plan0{m, n0, k, 0U};
    const w8a8::DenseArgs args0{xA8Addr, w0Addr, nullptr, xScaleAddr, sc0Addr, y0Addr};
    LocalMemAllocator<Hardware::UB> ub;
    w8a8::DecodeBurst projection;
    projection.Init(ub, args0, plan0, false);

    MegaW8a8DenseOutput out0;
    out0.y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y0Addr), static_cast<uint64_t>(m) * n0);
    out0.n = n0;
    projection.Run(out0);

    projection.SwitchProjection(w1Addr, nullptr, sc1Addr, n1, false);
    MegaW8a8DenseOutput out1;
    out1.y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y1Addr), static_cast<uint64_t>(m) * n1);
    out1.n = n1;
    projection.RunReuseInput(out1);

    projection.SwitchProjection(w2Addr, nullptr, sc2Addr, n2, false);
    MegaW8a8DenseOutput out2;
    out2.y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y2Addr), static_cast<uint64_t>(m) * n2);
    out2.n = n2;
    projection.RunReuseInput(out2);

    PipeBarrier<PIPE_ALL>();
}

// Per-projection segment encoding: 0 = default (wAttnBase / weightSeg), 1..10 = wSegs[enc - 1] (w0..w9)
__aicore__ inline GM_ADDR PickW8a8SegBase(GM_ADDR* wSegs, GM_ADDR defaultBase, uint32_t packedSegs, uint32_t shift)
{
    if (wSegs == nullptr) {
        return defaultBase;
    }
    const uint32_t enc = (packedSegs >> shift) & 0xFFU;
    return (enc >= 1U && enc <= kMaxWeightSegs) ? wSegs[enc - 1U] : defaultBase;
}

__aicore__ __attribute__((noinline)) static void RunQsaFullLayerMega(
    const MegaCmdHeader& hdr, const LayerOffsetDesc& desc, GM_ADDR wAttnBase, GM_ADDR wMoeBase, GM_ADDR kCacheGm,
    GM_ADDR vCacheGm, GM_ADDR kvScaleGm, GM_ADDR idxHistGm, GM_ADDR ropeTable, GM_ADDR stateGm,
    bool addIncomingResidual, uint32_t compiledKvCap = 0U, bool doReplay = false, uint32_t prevAccepted = 1U,
    GM_ADDR* wSegs = nullptr)
{
    const uint32_t m = hdr.liveTokens;
    const float eps = BitsToFloat(desc.epsBits);
    const bool useTk1 = (desc.attnFmt == kAttnFmtW4a8Tk1);
    const uint32_t sMask = (hdr.reserved[0] != 0U) ? hdr.reserved[0] : 0x3FFU;
    set_nd_para(1ULL);

    GM_ADDR hWideAddr = stateGm + kStActHWideOff;
    GM_ADDR xMixedAddr = stateGm + kStActXNormOff;
    GM_ADDR xA8Addr = stateGm + kStActXA8Off;
    GM_ADDR xScaleAddr = stateGm + kStActXScaleOff;
    GM_ADDR oOutAddr = stateGm + kStActBlkOutOff;
    GM_ADDR qsaYA8Addr = stateGm + kStActGdnYA8Off;
    GM_ADDR qsaYScAddr = stateGm + kStActGdnYScaleOff;
    GM_ADDR moeOutAddr = stateGm + kStActMoeOutOff;

    GM_ADDR qGateRawAddr = stateGm + kQsaQGateRawOff;
    GM_ADDR kRawAddr = stateGm + kQsaKRawOff;
    GM_ADDR vRawAddr = stateGm + kQsaVRawOff;
    GM_ADDR idxRawAddr = stateGm + kQsaIdxRawOff;
    GM_ADDR qNormAddr = stateGm + kQsaQNormOff;
    GM_ADDR gateOutAddr = stateGm + kQsaGateOutOff;
    GM_ADDR kNormAddr = stateGm + kQsaKNormOff;
    GM_ADDR vOutAddr = stateGm + kQsaVOutOff;
    GM_ADDR idxQAddr = stateGm + kQsaIdxQOff;
    GM_ADDR idxKRawAddr = stateGm + kQsaIdxKRawOff;
    GM_ADDR extentAddr = stateGm + kQsaExtentOff;
    GM_ADDR lastLiveAddr = stateGm + kQsaLastLiveOff;
    GM_ADDR dummyBias = stateGm + kQsaDummyBiasOff;

    // 1. Pre-Attention mHC1: h_wide -> x_mixed, x_a8, x_scale (uses full W8A8/FP16 mHC when bound)
    GM_ADDR hWideAltAddr = stateGm + kStActHWideAltOff;
    GM_ADDR gates1Addr = stateGm + kStActGates1Off;
    GM_ADDR gates2Addr = stateGm + kStActGates2Off;
    if (((sMask & (1U << 0)) != 0U) && desc.mhc1DownOff != 0xFFFFFFFFU && desc.mhc1NormOff != 0xFFFFFFFFU) {
        Qwen4HcTiling mhc1{};
        mhc1.rows = m;
        mhc1.epsilon = eps;
        mhc1.reserved = addIncomingResidual ? 0U : 1U;
        GM_ADDR mhc1NormBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[4], 8U);
        if (desc.mhcFmt == kMhcFmtW8a8Pc) {
            mega_mhc::RunMhcDecodeW8a8(
                hWideAddr, moeOutAddr, gates2Addr, mhc1NormBase + desc.mhc1NormOff, wAttnBase + desc.mhc1DownOff,
                wAttnBase + desc.mhc1UpOff, wAttnBase + desc.mhc1InjectOff, wAttnBase + desc.mhc1DownScaleOff,
                wAttnBase + desc.mhc1UpScaleOff, hWideAltAddr, xMixedAddr, gates1Addr, xA8Addr, xScaleAddr, mhc1);
        } else {
            mega_mhc::RunMhcDecode(hWideAddr, moeOutAddr, gates2Addr, mhc1NormBase + desc.mhc1NormOff,
                                   wAttnBase + desc.mhc1DownOff, wAttnBase + desc.mhc1UpOff, hWideAltAddr, xMixedAddr,
                                   gates1Addr, xA8Addr, xScaleAddr, mhc1);
        }
        if (addIncomingResidual) {
            hWideAddr = hWideAltAddr;
        }
        PipeBarrier<PIPE_ALL>();
    } else if (((sMask & (1U << 0)) != 0U) && desc.mhc1NormOff != 0xFFFFFFFFU) {
        RunMhcMixQuantMega(hWideAddr, moeOutAddr, wAttnBase + desc.mhc1NormOff, xMixedAddr, xA8Addr, xScaleAddr, m, eps,
                           addIncomingResidual);
    }

    // 2. QSA Q+Gate (2048->8192), K (2048->512), V (2048->512) W4A8/W8A8 + Idx (2048->640) FP16
    if (((sMask & (1U << 1)) != 0U) && desc.attnOff[0] != 0xFFFFFFFFU && desc.attnOff[2] != 0xFFFFFFFFU &&
        desc.attnOff[3] != 0xFFFFFFFFU) {
        if (useTk1) {
            AscendC::InitSocState();
            set_nd_para(1ULL);
            set_loop3_para(1ULL);
            gemv_m1_burst::RunMultiProj3InterleavedInlineScale(
                xA8Addr, xScaleAddr, wAttnBase + desc.attnOff[0], qGateRawAddr, 8192U, wAttnBase + desc.attnOff[2],
                kRawAddr, 512U, wAttnBase + desc.attnOff[3], vRawAddr, 512U, m, 2048U);
            AscendC::PipeBarrier<PIPE_ALL>();
        } else if (desc.attnFmt == kAttnFmtW8a8 && desc.attnOff[1] != 0xFFFFFFFFU && desc.attnOff[6] != 0xFFFFFFFFU &&
                   desc.attnOff[7] != 0xFFFFFFFFU) {
            // Native da6bea98 weight_0.weight W8A8 (zero extra memory! cross-seg via desc.reserved[1]=W,
            // reserved[2]=Scale)
            GM_ADDR qBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[1], 0U);
            GM_ADDR kBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[1], 8U);
            GM_ADDR vBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[1], 16U);
            GM_ADDR qScBase = PickW8a8SegBase(wSegs, qBase, desc.reserved[2], 0U);
            GM_ADDR kScBase = PickW8a8SegBase(wSegs, kBase, desc.reserved[2], 8U);
            GM_ADDR vScBase = PickW8a8SegBase(wSegs, vBase, desc.reserved[2], 16U);
            RunW8a8MultiProj3BurstMega(xA8Addr, xScaleAddr, qBase + desc.attnOff[0], qScBase + desc.attnOff[1],
                                       qGateRawAddr, 8192U, kBase + desc.attnOff[2], kScBase + desc.attnOff[3],
                                       kRawAddr, 512U, vBase + desc.attnOff[6], vScBase + desc.attnOff[7], vRawAddr,
                                       512U, m, 2048U);
        } else {
            gemv_m1_burst::RunMultiRowContiguousL1Burst(xA8Addr, wAttnBase + desc.attnOff[0], dummyBias, xScaleAddr,
                                                        wAttnBase + desc.attnOff[1], qGateRawAddr, m, 2048U, 8192U, 0U);
            PipeBarrier<PIPE_ALL>();
            gemv_m1_burst::RunMultiRowContiguousL1Burst(xA8Addr, wAttnBase + desc.attnOff[2], dummyBias, xScaleAddr,
                                                        wAttnBase + desc.attnOff[3], kRawAddr, m, 2048U, 512U, 0U);
            PipeBarrier<PIPE_ALL>();
            gemv_m1_burst::RunMultiRowContiguousL1Burst(xA8Addr, wAttnBase + desc.attnOff[6], dummyBias, xScaleAddr,
                                                        wAttnBase + desc.attnOff[7], vRawAddr, m, 2048U, 512U, 0U);
            PipeBarrier<PIPE_ALL>();
        }
    }
    if (((sMask & (1U << 2)) != 0U) && desc.attnOff[12] != 0xFFFFFFFFU) {
        GM_ADDR idxProjBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[5], 24U);
        if ((desc.reserved[0] & 1U) != 0U) {
            RunFp16GemvZn128Mega(xMixedAddr, idxProjBase + desc.attnOff[12], idxRawAddr, m, 2048U, 640U);
        } else {
            RunFp16GemvNkMega(xMixedAddr, idxProjBase + desc.attnOff[12], idxRawAddr, m, 2048U, 640U);
        }
    }

    // Prepare extent & lastLiveRow (32B-aligned in UB) in state_gm scratch for QsaQkvRmsNormRope + QsaDecodeFused
    if ((sMask & ((1U << 3) | (1U << 4))) != 0U) {
        LocalTensor<int32_t> extUb(TPosition::VECCALC, 0U, 16U);
        extUb.SetValue(0, static_cast<int32_t>(hdr.pos));
        extUb.SetValue(1, static_cast<int32_t>(hdr.liveTokens));
        extUb.SetValue(8, static_cast<int32_t>(hdr.liveTokens - 1U));
        Sync<PIPE_S, PIPE_MTE3>();
        GlobalTensor<int32_t> extGm, lastGm;
        extGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(extentAddr), 4U);
        lastGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveAddr), 1U);
        DataCopyPad(extGm, extUb, DataCopyExtParams{1U, 16U, 0U, 0U, 0U});
        DataCopyPad(lastGm, extUb[8], DataCopyExtParams{1U, 4U, 0U, 0U, 0U});
        PipeBarrier<PIPE_ALL>();
    }

    // 3. QsaQkvRmsNormRope (bit-exact qwen4_prepare::Prepare<true>)
    if (((sMask & (1U << 3)) != 0U) && desc.attnOff[4] != 0xFFFFFFFFU && desc.attnOff[5] != 0xFFFFFFFFU &&
        desc.attnOff[10] != 0xFFFFFFFFU) {
        Qwen4QsaPrepareTiling prepPlan{};
        prepPlan.rows = 4U;
        prepPlan.indexStride = 640U;
        prepPlan.epsilon = eps;
        // Keep the fixed four-row K/V head stride used by Append, but only
        // normalize and rotate the live prefix. Four rows need no control DMA.
        prepPlan.reserved = (m < prepPlan.rows) ? 1U : 0U;
        GM_ADDR ropeCur = ropeTable + static_cast<uint64_t>(hdr.pos) * 128ULL * sizeof(half);
        GM_ADDR qGainBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[4], 24U);
        GM_ADDR kGainBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[5], 0U);
        GM_ADDR iqGainBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[5], 8U);
        qwen4_prepare::Prepare<true>(qGateRawAddr, kRawAddr, vRawAddr, idxRawAddr, ropeCur, qGainBase + desc.attnOff[4],
                                     kGainBase + desc.attnOff[5], iqGainBase + desc.attnOff[10], lastLiveAddr,
                                     qNormAddr, kNormAddr, vOutAddr, gateOutAddr, idxQAddr, idxKRawAddr, prepPlan);
        PipeBarrier<PIPE_ALL>();
    }

    // 4. QsaDecodeFused reading per-layer ZERO-COPY 256K external K/V/Scale/Index pointers!
    // CRITICAL (KV35): Physical pages are committed lazily within the compiled virtual stride
    // (k_0 dim1 = 262144), so head/plane stride MUST use compiledKvCap (NOT committed_len=8192!).
    if (((sMask & (1U << 4)) != 0U) && desc.attnOff[11] != 0xFFFFFFFFU) {
        const uint32_t cap = (compiledKvCap >= 2048U && compiledKvCap <= 262144U && (compiledKvCap % 2048U) == 0U) ?
                                 compiledKvCap :
                                 hdr.kvCap;
        if (cap < 2048U || cap > 262144U || (cap % 2048U) != 0U) {
            return;
        }
        const uint32_t rawMask = hdr.reserved[0];
        const bool skipAppend = ((rawMask & (1U << 9)) != 0U) && (rawMask != 0x3FFU);
        const bool skipIndex = (rawMask & (1U << 10)) != 0U;
        const bool skipAttn = (rawMask & (1U << 11)) != 0U;

        const uint64_t sub = static_cast<uint64_t>(desc.subLayerIdx);
        GM_ADDR idxTailInit = stateGm + kStQsaIdxTailBase + sub * kStQsaIdxTailStride;
        GM_ADDR idxTailCkptBase = stateGm + kStQsaIdxTailCkptBase + sub * kStQsaIdxTailCkptStride;
        const uint32_t safePrevAcc = (prevAccepted <= 4U) ? prevAccepted : 4U;
        GM_ADDR idxTailInput = doReplay ? (idxTailCkptBase + static_cast<uint64_t>(safePrevAcc) * 1024ULL) :
                                          idxTailInit;
        // Group-anchor RoPE row aligned to floor(pos / 4) * 4 (matches build_qwen4_single_omc.py add_group_rotary)
        GM_ADDR groupRopeCur = ropeTable + static_cast<uint64_t>((hdr.pos / 4U) * 4U) * 128ULL * sizeof(half);

        QsaIndexTopkDecodeFusedTiling idxPlan{};
        idxPlan.rows = 4U;
        idxPlan.groups = cap / 4U;
        idxPlan.epsilon = eps;
        idxPlan.reserved = 0U;

        // Reset SOC / Fixpipe / ND / Loop3 SPR state (matches standalone QsaDecodeFusedLocalLM entry)
        AscendC::InitSocState();
        set_nd_para(1ULL);
        set_loop3_para(1ULL);
        PipeBarrier<PIPE_ALL>();

        uint32_t begin = 0U;
        uint32_t live = 0U;
        decode_kv::Append append;
        append.Init(kNormAddr, vOutAddr, vCacheGm, kCacheGm, kvScaleGm, cap, !skipAppend);
        if (!skipIndex) {
            GM_ADDR ikGainBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[5], 16U);
            // Phase0CompressAndAppend reads the previous accepted slot into
            // srcWinUb, then fences MTE2 -> V -> MTE3 before writing all five
            // checkpoints. The input may therefore be a slot in this bank.
            static_assert(kStQsaIdxTailCkptStride >= 5U * 1024U, "QSA checkpoint bank too small");
            decode_index::RunIndex(idxQAddr, idxKRawAddr, idxTailInput, groupRopeCur, ikGainBase + desc.attnOff[11],
                                   idxHistGm, extentAddr, idxTailCkptBase, idxPlan, begin, live, append);
            decode_kv::Sync<HardEvent::MTE3_MTE2>();
            decode_kv::Sync<HardEvent::MTE3_V>();
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
        }
        if (!skipAttn) {
            decode_sparse::RunAttention(qNormAddr, kCacheGm, kvScaleGm, vCacheGm, gateOutAddr, qsaYA8Addr, qsaYScAddr,
                                        cap, m);
        }
        AscendC::InitSocState();
        set_nd_para(1ULL);
        PipeBarrier<PIPE_ALL>();
    }

    // 5. QSA Out (o_proj W4A8/W8A8 [m, 4096] -> [m, 2048])
    if (((sMask & (1U << 5)) != 0U) && desc.attnOff[8] != 0xFFFFFFFFU) {
        if (useTk1) {
            CallGemvW4a8Tk1(qsaYA8Addr, wAttnBase + desc.attnOff[8], qsaYScAddr, oOutAddr, m, 4096U, 2048U);
        } else if (desc.attnFmt == kAttnFmtW8a8 && desc.attnOff[9] != 0xFFFFFFFFU) {
            GM_ADDR oBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[1], 24U);
            GM_ADDR oScBase = PickW8a8SegBase(wSegs, oBase, desc.reserved[2], 24U);
            RunW8a8DenseBurstMega(qsaYA8Addr, oBase + desc.attnOff[8], dummyBias, qsaYScAddr, oScBase + desc.attnOff[9],
                                  oOutAddr, m, 4096U, 2048U);
        } else {
            gemv_m1_burst::RunMultiRowContiguousL1Burst(qsaYA8Addr, wAttnBase + desc.attnOff[8], dummyBias, qsaYScAddr,
                                                        wAttnBase + desc.attnOff[9], oOutAddr, m, 4096U, 2048U, 0U);
        }
        PipeBarrier<PIPE_ALL>();
    }

    // 6. Post-Attention / Pre-MoE mHC2: h_wide += o_out -> x_mixed, x_a8, x_scale
    if (((sMask & (1U << 6)) != 0U) && desc.mhc2DownOff != 0xFFFFFFFFU && desc.mhc2NormOff != 0xFFFFFFFFU) {
        GM_ADDR hDst2 = (hWideAddr == stateGm + kStActHWideOff) ? hWideAltAddr : (stateGm + kStActHWideOff);
        Qwen4HcTiling mhc2{};
        mhc2.rows = m;
        mhc2.epsilon = eps;
        mhc2.reserved = 0U;
        GM_ADDR mhc2NormBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[4], 16U);
        if (desc.mhcFmt == kMhcFmtW8a8Pc) {
            mega_mhc::RunMhcDecodeW8a8(
                hWideAddr, oOutAddr, gates1Addr, mhc2NormBase + desc.mhc2NormOff, wAttnBase + desc.mhc2DownOff,
                wAttnBase + desc.mhc2UpOff, wAttnBase + desc.mhc2InjectOff, wAttnBase + desc.mhc2DownScaleOff,
                wAttnBase + desc.mhc2UpScaleOff, hDst2, xMixedAddr, gates2Addr, xA8Addr, xScaleAddr, mhc2);
        } else {
            mega_mhc::RunMhcDecode(hWideAddr, oOutAddr, gates1Addr, mhc2NormBase + desc.mhc2NormOff,
                                   wAttnBase + desc.mhc2DownOff, wAttnBase + desc.mhc2UpOff, hDst2, xMixedAddr,
                                   gates2Addr, xA8Addr, xScaleAddr, mhc2);
        }
        // Keep canonical h_wide in kStActHWideOff on exit
        if (hDst2 != stateGm + kStActHWideOff) {
            LocalMemAllocator<Hardware::UB> ubCp;
            auto cpBuf = ubCp.Alloc<TPosition::VECCALC, half, 32768U>();
            GlobalTensor<half> sGm, dGm;
            sGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(hDst2), static_cast<uint64_t>(m) * 8192U);
            dGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(stateGm + kStActHWideOff),
                                static_cast<uint64_t>(m) * 8192U);
            DataCopy(cpBuf, sGm, m * 8192U);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            DataCopy(dGm, cpBuf, m * 8192U);
            PipeBarrier<PIPE_MTE3>();
        }
        PipeBarrier<PIPE_ALL>();
    } else if (((sMask & (1U << 6)) != 0U) && desc.mhc2NormOff != 0xFFFFFFFFU) {
        RunMhcMixQuantMega(hWideAddr, oOutAddr, wAttnBase + desc.mhc2NormOff, xMixedAddr, xA8Addr, xScaleAddr, m, eps,
                           true);
    }

    // 7. Router + Shared Expert SwiGLU (identical to GDN layer Stage 7)
    GM_ADDR expandedX = stateGm + kStActBase + 1638400ULL;
    GM_ADDR expandedScale = stateGm + kStActBase + 1703936ULL;
    if (((sMask & (1U << 7)) != 0U) && desc.routerWOff != 0xFFFFFFFFU && desc.sharedGateUpOff != 0xFFFFFFFFU &&
        desc.sharedDownOff != 0xFFFFFFFFU) {
        MoeRouterDispatchSharedDecodeTiling rCfg{};
        rCfg.rows = m;
        rCfg.applySharedSigmoid = 1U;
        GM_ADDR routerBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[3], 0U);
        GM_ADDR shGateWBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[3], 8U);
        GM_ADDR shGateNzBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[3], 16U);
        GM_ADDR shUpNzBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[3], 24U);
        GM_ADDR shDownNzBase = PickW8a8SegBase(wSegs, wAttnBase, desc.reserved[4], 0U);
        mega_router::RunRouterShared(xMixedAddr, routerBase + desc.routerWOff, shGateWBase + desc.sharedGateWOff,
                                     shGateNzBase + desc.sharedGateUpOff, shUpNzBase + desc.sharedGateUpScaleOff,
                                     shDownNzBase + desc.sharedDownOff, stateGm + kStActRouterWtOff,
                                     stateGm + kStActSharedGateOff, expandedX, stateGm + kStActRouterIdxOff,
                                     stateGm + kStActGroupCntOff, expandedScale, stateGm + kStActSharedOutOff, rCfg);
        PipeBarrier<PIPE_ALL>();
    }

    // 8. Routed MoE (W3W3_G64 / W3W4_G64 / W4W4_G64 switched by desc.moeFmt)
    if (((sMask & (1U << 8)) != 0U) && desc.moeGateWLoOff != 0xFFFFFFFFU && desc.routerWOff != 0xFFFFFFFFU) {
        MoeExpertSwigluDownW3w4g64Tiling mCfg{};
        mCfg.rows = m * 8U;
        mCfg.k = 2048U;
        mCfg.n = 1024U;
        mCfg.experts = (desc.residentExperts > 0U) ? desc.residentExperts : 256U;
        mCfg.combineTokens = m;
        mCfg.reserved = 0U;
        mega_moe::RunMoeW3w4g64(mCfg, desc.moeFmt, expandedX, wMoeBase + desc.moeGateWLoOff,
                                wMoeBase + desc.moeGateWHiOff, wMoeBase + desc.moeGateScaleOff, expandedScale,
                                stateGm + kStActGroupCntOff, wMoeBase + desc.moeDownWLoOff,
                                wMoeBase + desc.moeDownWHiOff, wMoeBase + desc.moeDownScaleOff,
                                stateGm + kStActRouterIdxOff, stateGm + kStActRouterWtOff, stateGm + kStActSharedOutOff,
                                stateGm + kStActSharedGateOff, nullptr, moeOutAddr);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
    }
}

} // namespace qsa_mega
