// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"
#include "qwen4_hc_residual.h"

namespace mega_ab {
using namespace AscendC;
namespace V = AscendC::MicroAPI;

constexpr V::CastTrait kAbH2F = {V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING,
                                 RoundMode::UNKNOWN};

constexpr uint16_t kAbSlabK = 16U;

// One 32-byte broadcast contains all 16 activation lanes. Replicate the
// low half into even lanes for the widening cast, once per row and K block.
__simd_vf__ inline void ExpandAbRows(__ubuf__ half* x, __ubuf__ float* out, uint32_t rows)
{
    auto all = V::CreateMask<float>();
    for (uint16_t r = 0; r < rows; ++r) {
        for (uint16_t sk = 0; sk < kAbSlabK; ++sk) {
            V::RegTensor<half> block, low, high;
            V::RegTensor<float> expanded;
            V::LoadAlign<half, V::LoadDist::DIST_BLK>(block, x + r * 2048U + sk * 16U);
            V::Interleave(low, high, block, block);
            V::Cast<float, half, kAbH2F>(expanded, low, all);
            V::DataCopy(out + sk * 256U + r * 64U, expanded, all);
        }
    }
}

__simd_vf__ inline void AbProjSlabVF(__ubuf__ half* wBuf,     // [16 K-blocks, 64 cols, 16 k0] = 16384 halfs = 32 KiB
                                     __ubuf__ float* xRepBuf, // [16 K-blocks, 4 rows, 64 floats] = 4096 floats = 16 KiB
                                     __ubuf__ float* accBuf,  // [4 rows, 64 cols, 16 k0] = 4096 floats = 16 KiB
                                     uint32_t rows)
{
    auto all = V::CreateMask<float>();

    // Reuse each activation vector across four adjacent groups of columns.
    // The K loop preserves the order of the FP32 multiply-adds for every lane.
    for (uint16_t cc = 0; cc < 1024U; cc += 256U) {
        V::RegTensor<float> sums[4][4];
#pragma unroll
        for (uint16_t r = 0; r < 4U; ++r) {
            if (r < rows) {
#pragma unroll
                for (uint16_t col = 0; col < 4U; ++col) {
                    V::DataCopy(sums[r][col], accBuf + r * 1024U + cc + col * 64U);
                }
            }
        }
        for (uint16_t sk = 0; sk < kAbSlabK; ++sk) {
            V::RegTensor<float> weights[4];
#pragma unroll
            for (uint16_t col = 0; col < 4U; ++col) {
                V::RegTensor<half> packed;
                V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(packed, wBuf + sk * 1024U + cc + col * 64U);
                V::Cast<float, half, kAbH2F>(weights[col], packed, all);
            }
#pragma unroll
            for (uint16_t r = 0; r < 4U; ++r) {
                if (r < rows) {
                    V::RegTensor<float> x;
                    V::DataCopy(x, xRepBuf + sk * 256U + r * 64U);
#pragma unroll
                    for (uint16_t col = 0; col < 4U; ++col) {
                        V::Mula(sums[r][col], weights[col], x, all);
                    }
                }
            }
        }
#pragma unroll
        for (uint16_t r = 0; r < 4U; ++r) {
            if (r < rows) {
#pragma unroll
                for (uint16_t col = 0; col < 4U; ++col) {
                    V::DataCopy(accBuf + r * 1024U + cc + col * 64U, sums[r][col], all);
                }
            }
        }
    }
}

// Fused FP16 a/b projection: [rows, 2048] x [2048, 128] (FRACTAL_ZN) -> a[rows, 64], b[rows, 64].
// Weight layout: [K/16=128, N/16=8, n0=16, k0=16] FP16 (n1=2,3,6,7 are zero-padded; only n1=0,1,4,5 are non-zero).
// Keep the FP32 accumulation order across eight double-buffered 32 KiB slabs.
__aicore__ __attribute__((noinline)) static void RunFusedAbProjFp16(GM_ADDR xNormAddr, GM_ADDR abWeightAddr,
                                                                    GM_ADDR aOutAddr, GM_ADDR bOutAddr, uint32_t rows)
{
    constexpr uint32_t kHidden = 2048U;
    constexpr uint32_t kHalfCols = 64U;
    constexpr uint32_t kBetaCols = 32U;
    constexpr uint32_t kValidCols = 64U; // 32 (a: n1=0,1) + 32 (b: n1=4,5)
    constexpr uint32_t kFractal = 16U;
    constexpr uint32_t kKBlocks = kHidden / kFractal;             // 128
    constexpr uint32_t kValidKBlockElems = kValidCols * kFractal; // 1024 halfs = 2 KiB per K-block
    constexpr uint32_t kSlabK = kAbSlabK;
    constexpr uint32_t kNumSlabs = kKBlocks / kSlabK;
    constexpr uint32_t kSlabElems = kSlabK * kValidKBlockElems;
    static_assert(kKBlocks % kSlabK == 0 && 2U * kSlabElems * sizeof(half) == 65536U);

    if (rows < 1U || rows > 4U) {
        return;
    }

    // UB ranges in KiB: weights [0,64), accumulators [64,80),
    // expanded activations [80,96), input [96,112), outputs [112,113).
    LocalTensor<half> ubWH(TPosition::VECCALC, 0U, 2U * kSlabElems);
    LocalTensor<float> ubAcc(TPosition::VECCALC, 65536U, 4U * kValidKBlockElems);
    LocalTensor<float> ubXRep(TPosition::VECCALC, 81920U, kSlabK * 4U * 64U);
    LocalTensor<half> ubXH(TPosition::VECCALC, 98304U, 4U * kHidden);
    LocalTensor<float> ubTmp512(TPosition::VECCALC, 98304U, 512U);
    LocalTensor<float> ubTmp256(TPosition::VECCALC, 100352U, 256U);
    LocalTensor<half> ubOutH(TPosition::VECCALC, 114688U, 4U * kValidCols);
    LocalTensor<half> ubZero32(TPosition::VECCALC, 115200U, kBetaCols);

    GlobalTensor<half> xGm, wGm, aOutGm, bOutGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xNormAddr), static_cast<uint64_t>(rows) * kHidden);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(abWeightAddr), static_cast<uint64_t>(kHidden) * 128U);
    aOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(aOutAddr), static_cast<uint64_t>(rows) * kHalfCols);
    bOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bOutAddr), static_cast<uint64_t>(rows) * kHalfCols);

    // Strided MTE2 copy: skip zero N-blocks n1=2,3,6,7 -> 256 KiB total DDR traffic!
    const DataCopyParams copySlab{static_cast<uint16_t>(2U * kSlabK), 32U, 32U, 0U};
    constexpr uint64_t kSlabGmElems = static_cast<uint64_t>(kSlabK) * 128U * kFractal;

    DataCopy(ubXH, xGm, rows * kHidden);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    DataCopy(ubWH[0U], wGm[0U], copySlab);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    DataCopy(ubWH[kSlabElems], wGm[kSlabGmElems], copySlab);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);

    Duplicate(ubAcc, 0.0f, rows * kValidKBlockElems);
    Duplicate(ubZero32, static_cast<half>(0.0f), kBetaCols);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    PipeBarrier<PIPE_V>();

    for (uint32_t sl = 0U; sl < kNumSlabs; ++sl) {
        const uint32_t buf = sl & 1U;
        const uint32_t xBase = sl * kSlabK * kFractal;
        VF_CALL<ExpandAbRows>(reinterpret_cast<__ubuf__ half*>(ubXH[xBase].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ float*>(ubXRep.GetPhyAddr()), rows);
        PipeBarrier<PIPE_V>();

        if (buf == 0U) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        } else {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }

        VF_CALL<AbProjSlabVF>(reinterpret_cast<__ubuf__ half*>(ubWH[buf * kSlabElems].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ float*>(ubXRep.GetPhyAddr()),
                              reinterpret_cast<__ubuf__ float*>(ubAcc.GetPhyAddr()), rows);
        PipeBarrier<PIPE_V>();

        if (sl + 2U < kNumSlabs) {
            const uint64_t nextOff = static_cast<uint64_t>(sl + 2U) * kSlabGmElems;
            if (buf == 0U) {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
                DataCopy(ubWH[0U], wGm[nextOff], copySlab);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
            } else {
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
                DataCopy(ubWH[kSlabElems], wGm[nextOff], copySlab);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
            }
        }
    }

    // Single reduction once after all K=2048: [rows, 64, 16] -> [rows, 64, 2] -> [rows, 64]
    BlockReduceSum<float>(ubTmp512, ubAcc, static_cast<uint8_t>(rows * 16U), 64U, 1U, 1U, 8U);
    PipeBarrier<PIPE_V>();
    PairReduceSum<float>(ubTmp256, ubTmp512, static_cast<uint8_t>(rows * 2U), 64U, 1U, 1U, 8U);
    PipeBarrier<PIPE_V>();
    Cast(ubOutH, ubTmp256, RoundMode::CAST_NONE, rows * kValidCols);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (uint32_t r = 0U; r < rows; ++r) {
        DataCopy(aOutGm[static_cast<uint64_t>(r) * kHalfCols], ubOutH[r * kValidCols], kBetaCols);
        DataCopy(aOutGm[static_cast<uint64_t>(r) * kHalfCols + kBetaCols], ubZero32, kBetaCols);
        // gdn_wy_cube reads beta at col offset (gateColumns - 32) = 32; mirror beta[0..31] to both [0..31] and
        // [32..63].
        DataCopy(bOutGm[static_cast<uint64_t>(r) * kHalfCols], ubOutH[r * kValidCols + kBetaCols], kBetaCols);
        DataCopy(bOutGm[static_cast<uint64_t>(r) * kHalfCols + kBetaCols], ubOutH[r * kValidCols + kBetaCols],
                 kBetaCols);
    }
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
}

// Final Post-MoE residual injection: out[r, s*2048..] = hWide[r, s*2048..] + gates[r, s] * layerOut[r, 0..2047]
__aicore__ __attribute__((noinline)) static void RunFinalResidualAdd(GM_ADDR hWideAddr, GM_ADDR layerOutAddr,
                                                                     GM_ADDR gatesAddr, GM_ADDR outAddr, uint32_t rows)
{
    constexpr uint32_t kStreams = 4U;
    constexpr uint32_t kHidden = 2048U;
    constexpr uint32_t kResidual = kStreams * kHidden; // 8192
    constexpr uint32_t kGateStride = 16U;

    LocalMemAllocator<Hardware::UB> ub;
    auto ubRes = ub.Alloc<TPosition::VECCALC, half, 4U * kResidual>();      // 64 KiB
    auto ubLayer = ub.Alloc<TPosition::VECCALC, half, 4U * kHidden>();      // 16 KiB
    auto ubGateH = ub.Alloc<TPosition::VECCALC, half, 4U * kGateStride>();  // 128 B
    auto ubGateF = ub.Alloc<TPosition::VECCALC, float, 4U * kGateStride>(); // 256 B

    GlobalTensor<half> resGm, layerGm, gateGm, outGm;
    resGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(hWideAddr), static_cast<uint64_t>(rows) * kResidual);
    layerGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(layerOutAddr), static_cast<uint64_t>(rows) * kHidden);
    gateGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(gatesAddr), static_cast<uint64_t>(rows) * kGateStride);
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(outAddr), static_cast<uint64_t>(rows) * kResidual);

    DataCopy(ubRes, resGm, rows * kResidual);
    DataCopy(ubLayer, layerGm, rows * kHidden);
    DataCopy(ubGateH, gateGm, rows * kGateStride);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    Cast(ubGateF, ubGateH, RoundMode::CAST_NONE, rows * kGateStride);
    PipeBarrier<PIPE_V>();
    for (uint32_t r = 0U; r < rows; ++r) {
        qwen4_hc::AddResidual<kStreams>(ubRes[r * kResidual], ubLayer[r * kHidden], ubGateF[r * kGateStride]);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    DataCopy(outGm, ubRes, rows * kResidual);
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}
} // namespace mega_ab
