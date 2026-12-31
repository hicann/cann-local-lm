// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include "kernel_operator.h"
#include "qwen4_fp16_prefill_live_matmul_contract.h"

#if defined(__has_include) && __has_include("micro_api/kernel_micro_intf.h")
#include "micro_api/kernel_micro_intf.h"
#else
namespace AscendC {
namespace MicroAPI = AscendC::Reg;
}
#endif

namespace {
using namespace AscendC;
using namespace qwen4_fp16_prefill_live;
namespace V = AscendC::MicroAPI;

constexpr uint32_t kA2SlotElems = kMTile * kTileK;          // 8192 halfs = 16 KiB
constexpr uint32_t kB2SlotElems = kTileK * kGdnGateN;       // 4096 halfs =  8 KiB
constexpr uint32_t kL0cSlotElems = kMTile * kGdnGateN;      // 8192 halfs = 16 KiB
constexpr uint32_t kAbSlotElems = kMTile * kGdnGateN + 64U; // 8256 halfs (+64 padding for safe DIST_UNPACK_B16)
constexpr uint32_t kBetaSlotElems = kMTile * kGdnHeads;     // 4096 halfs =  8 KiB
constexpr uint32_t kDecaySlotElems = kMTile * kGdnHeads;    // 4096 float = 16 KiB
constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800U};

constexpr V::CastTrait kExpandHalf{V::RegLayout::ZERO, V::SatMode::NO_SAT, V::MaskMergeMode::ZEROING,
                                   RoundMode::CAST_NONE};
constexpr V::CastTrait kRoundHalf{V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait01(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else {
        wait_flag(Src, Dst, EVENT_ID1);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set01(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else {
        set_flag(Src, Dst, EVENT_ID1);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait23(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set23(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Wait45(uint32_t slot)
{
    if (slot == 0U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}
template <pipe_t Src, pipe_t Dst>
__aicore__ inline void Set45(uint32_t slot)
{
    if (slot == 0U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}

__aicore__ inline uint32_t CeilDivU(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

__aicore__ inline int32_t ReadLastLiveRow(GM_ADDR lastLiveAddr)
{
    LocalMemAllocator<Hardware::UB> ub;
    auto buf = ub.Alloc<int32_t>(8U);
    GlobalTensor<int32_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveAddr), 1U);
    DataCopyExtParams copyParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
    DataCopyPad(buf, gm, copyParams, padParams);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    return buf.GetValue(0);
}

__aicore__ inline void ZeroTailHalf(GlobalTensor<half> dst, uint64_t count)
{
    constexpr uint32_t kZeroElems = 4096U;
    LocalMemAllocator<Hardware::UB> ub;
    auto zeros = ub.Alloc<half>(kZeroElems);
    Duplicate(zeros, static_cast<half>(0.0f), kZeroElems);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (uint64_t offset = 0U; offset < count; offset += kZeroElems) {
        const uint64_t remaining = count - offset;
        DataCopy(dst[offset], zeros, remaining < kZeroElems ? static_cast<uint32_t>(remaining) : kZeroElems);
    }
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
}

__aicore__ inline void ZeroTailFloat(GlobalTensor<float> dst, uint64_t count)
{
    constexpr uint32_t kZeroElems = 2048U;
    LocalMemAllocator<Hardware::UB> ub;
    auto zeros = ub.Alloc<float>(kZeroElems);
    Duplicate(zeros, 0.0f, kZeroElems);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    for (uint64_t offset = 0U; offset < count; offset += kZeroElems) {
        const uint64_t remaining = count - offset;
        DataCopy(dst[offset], zeros, remaining < kZeroElems ? static_cast<uint32_t>(remaining) : kZeroElems);
    }
    PipeBarrier<PIPE_MTE3>();
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
}

__aicore__ inline Nd2NzParams MakePackA(uint16_t rows, uint16_t cols, uint16_t srcStride, uint16_t alignedM)
{
    Nd2NzParams p{};
    p.ndNum = 1U;
    p.nValue = rows;
    p.dValue = cols;
    p.srcDValue = srcStride;
    p.dstNzC0Stride = alignedM;
    p.dstNzNStride = 1U;
    return p;
}

__aicore__ inline DataCopyParams LinearB(uint32_t elems)
{
    DataCopyParams p{};
    p.blockCount = static_cast<uint16_t>(elems / 512U);
    p.blockLen = 32U;
    p.srcStride = 0U;
    p.dstStride = 0U;
    return p;
}

__aicore__ inline void LoadLeft64(LocalTensor<half> a2Cur, LocalTensor<half> a1Sub, uint32_t mFrac)
{
    const LoadData2DParams ld{0U, static_cast<uint8_t>(mFrac / kFractal), 1U, 0U, 3U, false, 0U};
#pragma unroll 4
    for (uint32_t k = 0U; k < 4U; ++k) {
        LoadData(a2Cur[k * 256U], a1Sub[k * mFrac * kFractal], ld);
    }
}

__aicore__ inline void LoadRight64(LocalTensor<half> b2Cur, LocalTensor<half> b1Sub)
{
    LoadData2dTransposeParams loadB{};
    loadB.repeatTimes = static_cast<uint8_t>(kGdnGateN / kFractal); // 4
    loadB.srcStride = static_cast<uint16_t>(kTileK / kFractal);     // 4
#pragma unroll 4
    for (uint32_t inner = 0U; inner < kTileK; inner += kFractal) {
        LoadDataWithTranspose(b2Cur[inner * kGdnGateN], b1Sub[inner * kFractal], loadB);
    }
}

// Fused GDN beta & decay directly from L0C->UB ab[validRows, 64] FP16 (cols 0..31 = a, cols 32..63 = b).
// Exact bit-identical FP32 math matching GdnGateBetaDecayLocalLM:
//   decay = (max(a + dt_bias, 0) + ln(1 + exp(-|a + dt_bias|))) * negative_a
//   beta  = half(FastSigmoid(b))
__simd_vf__ inline void GdnGateFromAbVF(__ubuf__ half* ab, __ubuf__ float* dtBias, __ubuf__ float* negA,
                                        __ubuf__ half* betaOut, __ubuf__ float* decayOut, uint16_t nRows)
{
    auto m32 = V::CreateMask<float, V::MaskPattern::VL32>();
    V::RegTensor<float> shift, scale, zero;
    V::DataCopy(shift, dtBias);
    V::DataCopy(scale, negA);
    V::Duplicate(zero, 0.0f, m32);

    uint16_t r = 0U;
    for (; r + 2U <= nRows; r += 2U) {
        const uint32_t abOff0 = static_cast<uint32_t>(r) * kGdnGateN;
        const uint32_t abOff1 = static_cast<uint32_t>(r + 1U) * kGdnGateN;
        const uint32_t outOff0 = static_cast<uint32_t>(r) * kGdnHeads;
        const uint32_t outOff1 = static_cast<uint32_t>(r + 1U) * kGdnHeads;

        V::RegTensor<half> ha0, ha1, hb0, hb1, outB0, outB1;
        V::RegTensor<float> a0, a1, pos0, pos1, na0, na1, g0, g1;
        V::RegTensor<float> b0, b1, d0, d1, rc0, rc1, cr0, cr1;

        V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(ha0, ab + abOff0);
        V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(ha1, ab + abOff1);
        V::Cast<float, half, kExpandHalf>(a0, ha0, m32);
        V::Cast<float, half, kExpandHalf>(a1, ha1, m32);

        V::Add(a0, a0, shift, m32);
        V::Add(a1, a1, shift, m32);
        V::Max(pos0, a0, zero, m32);
        V::Max(pos1, a1, zero, m32);
        V::Abs(na0, a0, m32);
        V::Abs(na1, a1, m32);
        V::Muls(na0, na0, -1.0f, m32);
        V::Muls(na1, na1, -1.0f, m32);
        V::Exp(na0, na0, m32);
        V::Exp(na1, na1, m32);
        V::Adds(na0, na0, 1.0f, m32);
        V::Adds(na1, na1, 1.0f, m32);
        V::Ln(na0, na0, m32);
        V::Ln(na1, na1, m32);
        V::Add(pos0, pos0, na0, m32);
        V::Add(pos1, pos1, na1, m32);
        V::Mul(g0, pos0, scale, m32);
        V::Mul(g1, pos1, scale, m32);
        V::DataCopy(decayOut + outOff0, g0, m32);
        V::DataCopy(decayOut + outOff1, g1, m32);

        V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(hb0, ab + abOff0 + kGdnHeads);
        V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(hb1, ab + abOff1 + kGdnHeads);
        V::Cast<float, half, kExpandHalf>(b0, hb0, m32);
        V::Cast<float, half, kExpandHalf>(b1, hb1, m32);

        V::Muls(d0, b0, -1.0f, m32);
        V::Muls(d1, b1, -1.0f, m32);
        V::Mins(d0, d0, 80.0f, m32);
        V::Mins(d1, d1, 80.0f, m32);
        V::Exp(d0, d0, m32);
        V::Exp(d1, d1, m32);
        V::Adds(d0, d0, 1.0f, m32);
        V::Adds(d1, d1, 1.0f, m32);
        vrec(rc0, d0, m32, __cce_simd::MODE_ZEROING);
        vrec(rc1, d1, m32, __cce_simd::MODE_ZEROING);
        V::Mul(cr0, d0, rc0, m32);
        V::Mul(cr1, d1, rc1, m32);
        V::Muls(cr0, cr0, -1.0f, m32);
        V::Muls(cr1, cr1, -1.0f, m32);
        V::Adds(cr0, cr0, 2.0f, m32);
        V::Adds(cr1, cr1, 2.0f, m32);
        V::Mul(b0, rc0, cr0, m32);
        V::Mul(b1, rc1, cr1, m32);
        V::Cast<half, float, kRoundHalf>(outB0, b0, m32);
        V::Cast<half, float, kRoundHalf>(outB1, b1, m32);
        V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(betaOut + outOff0, outB0, m32);
        V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(betaOut + outOff1, outB1, m32);
    }
    if (r < nRows) {
        const uint32_t abOff = static_cast<uint32_t>(r) * kGdnGateN;
        const uint32_t outOff = static_cast<uint32_t>(r) * kGdnHeads;
        V::RegTensor<half> ha, hb, outB;
        V::RegTensor<float> a, pos, na, g, b, d, rc, cr;

        V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(ha, ab + abOff);
        V::Cast<float, half, kExpandHalf>(a, ha, m32);
        V::Add(a, a, shift, m32);
        V::Max(pos, a, zero, m32);
        V::Abs(na, a, m32);
        V::Muls(na, na, -1.0f, m32);
        V::Exp(na, na, m32);
        V::Adds(na, na, 1.0f, m32);
        V::Ln(na, na, m32);
        V::Add(pos, pos, na, m32);
        V::Mul(g, pos, scale, m32);
        V::DataCopy(decayOut + outOff, g, m32);

        V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(hb, ab + abOff + kGdnHeads);
        V::Cast<float, half, kExpandHalf>(b, hb, m32);
        V::Muls(d, b, -1.0f, m32);
        V::Mins(d, d, 80.0f, m32);
        V::Exp(d, d, m32);
        V::Adds(d, d, 1.0f, m32);
        vrec(rc, d, m32, __cce_simd::MODE_ZEROING);
        V::Mul(cr, d, rc, m32);
        V::Muls(cr, cr, -1.0f, m32);
        V::Adds(cr, cr, 2.0f, m32);
        V::Mul(b, rc, cr, m32);
        V::Cast<half, float, kRoundHalf>(outB, b, m32);
        V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(betaOut + outOff, outB, m32);
    }
}

struct PendingGateState {
    bool active = false;
    uint32_t slot = 0U;
    uint32_t m0 = 0U;
    uint32_t validRows = 0U;
};
} // namespace

extern "C" __global__ __aicore__ void matmul_fp16_gdn_gate_local_lm(GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR lastLiveAddr,
                                                                    GM_ADDR dtBiasAddr, GM_ADDR negAAddr,
                                                                    GM_ADDR betaAddr, GM_ADDR decayAddr,
                                                                    GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(Qwen4Fp16PrefillLiveMatmulTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(data, tiling);
    static_cast<void>(workspace);
    if ((GetBlockIdx() != 0U) || (xAddr == nullptr) || (wAddr == nullptr) || (lastLiveAddr == nullptr) ||
        (dtBiasAddr == nullptr) || (negAAddr == nullptr) || (betaAddr == nullptr) || (decayAddr == nullptr) ||
        (data.rows == 0U) || (data.k == 0U) || (data.k > 2048U) || ((data.k % kTileK) != 0U) || (data.n != kGdnGateN)) {
        return;
    }

    const int32_t lastLive = ReadLastLiveRow(lastLiveAddr);
    uint32_t liveRows = (lastLive < 0) ? 0U : (static_cast<uint32_t>(lastLive) + 1U);
    if (liveRows > data.rows) {
        liveRows = data.rows;
    }

    const uint32_t kSize = data.k;

    GlobalTensor<half> xGm, wGm, betaGm;
    GlobalTensor<float> dtBiasGm, negAGm, decayGm;
    xGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xAddr), static_cast<uint64_t>(data.rows) * kSize);
    wGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wAddr), static_cast<uint64_t>(kSize) * kGdnGateN);
    dtBiasGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dtBiasAddr), kGdnHeads);
    negAGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(negAAddr), kGdnHeads);
    betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(betaAddr), static_cast<uint64_t>(data.rows) * kGdnHeads);
    decayGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(decayAddr), static_cast<uint64_t>(data.rows) * kGdnHeads);

    if (liveRows < data.rows) {
        const uint64_t tailElems = static_cast<uint64_t>(data.rows - liveRows) * kGdnHeads;
        ZeroTailHalf(betaGm[static_cast<uint64_t>(liveRows) * kGdnHeads], tailElems);
        ZeroTailFloat(decayGm[static_cast<uint64_t>(liveRows) * kGdnHeads], tailElems);
    }
    if (liveRows == 0U) {
        return;
    }

    set_loop3_para(1ULL);

    const uint32_t bElems = kSize * kGdnGateN;
    const uint32_t aChunkK = MinU(kSize, 1024U);
    const uint32_t aSlotElems = kMTile * aChunkK;

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    constexpr uint32_t kL1CapBytes = 1024U * 1024U;
    constexpr uint32_t kL0ACapBytes = 64U * 1024U;
    constexpr uint32_t kL0BCapBytes = 64U * 1024U;
    constexpr uint32_t kL0CCapBytes = 128U * 1024U;
    constexpr uint32_t kUbCapBytes = 128U * 1024U;
    constexpr uint32_t kMaxGdnGateK = 2048U;
    constexpr uint32_t kMaxAChunkK = 1024U;
    static_assert((kMaxGdnGateK * kGdnGateN + 2U * kMTile * kMaxAChunkK) * sizeof(half) <= kL1CapBytes,
                  "MatmulFp16GdnGate L1 overflow");
    static_assert((2U * kA2SlotElems) * sizeof(half) <= kL0ACapBytes, "MatmulFp16GdnGate L0A overflow");
    static_assert((2U * kB2SlotElems) * sizeof(half) <= kL0BCapBytes, "MatmulFp16GdnGate L0B overflow");
    static_assert((2U * kL0cSlotElems) * sizeof(half) <= kL0CCapBytes, "MatmulFp16GdnGate L0C overflow");
    static_assert((2U * kAbSlotElems + 2U * kBetaSlotElems) * sizeof(half) +
                          (2U * kDecaySlotElems + 2U * kGdnHeads) * sizeof(float) <=
                      kUbCapBytes,
                  "MatmulFp16GdnGate UB overflow");

    // L1: <= 256 KiB (B) + 512 KiB (2xA) = 768 KiB <= 1024 KiB.
    auto b1Buf = l1.Alloc<TPosition::B1, half>(bElems);
    auto a1Buf = l1.Alloc<TPosition::A1, half>(2U * aSlotElems);
    auto a2Buf = l0a.Alloc<TPosition::A2, half, 2U * kA2SlotElems>();
    auto b2Buf = l0b.Alloc<TPosition::B2, half, 2U * kB2SlotElems>();
    auto accL0 = l0c.Alloc<TPosition::CO1, half, 2U * kL0cSlotElems>();

    // UB: 2*16.125 (ab) + 2*8 (beta) + 2*16 (decay) + 0.25 (bias/negA) = 80.5 KiB <= 128 KiB.
    auto abUb = ub.Alloc<half>(2U * kAbSlotElems);
    auto betaUb = ub.Alloc<half>(2U * kBetaSlotElems);
    auto decayUb = ub.Alloc<float>(2U * kDecaySlotElems);
    auto dtBiasUb = ub.Alloc<float>(kGdnHeads);
    auto negAUb = ub.Alloc<float>(kGdnHeads);

    DataCopy(b1Buf, wGm, LinearB(bElems));
    DataCopy(dtBiasUb, dtBiasGm, kGdnHeads);
    DataCopy(negAUb, negAGm, kGdnHeads);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

    auto* dtBiasPtr = reinterpret_cast<__ubuf__ float*>(dtBiasUb.GetPhyAddr());
    auto* negAPtr = reinterpret_cast<__ubuf__ float*>(negAUb.GetPhyAddr());

    const uint32_t mTiles = CeilDivU(liveRows, kMTile);
    const uint32_t kChunks = CeilDivU(kSize, aChunkK);
    const uint32_t totalTasks = mTiles * kChunks;

    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

    auto queueA = [&](uint32_t task) __aicore__ {
        const uint32_t aSlot = task & 1U;
        const uint32_t mTile = task / kChunks;
        const uint32_t ch = task % kChunks;
        const uint32_t m0 = mTile * kMTile;
        const uint32_t validRows = MinU(kMTile, liveRows - m0);
        const uint32_t mFrac = CeilDivU(validRows, kFractal) * kFractal;
        const uint32_t kBase = ch * aChunkK;
        const uint32_t kLen = MinU(aChunkK, kSize - kBase);
        Wait45<PIPE_MTE1, PIPE_MTE2>(aSlot);
        DataCopy(a1Buf[aSlot * aSlotElems], xGm[static_cast<uint64_t>(m0) * kSize + kBase],
                 MakePackA(static_cast<uint16_t>(validRows), static_cast<uint16_t>(kLen), static_cast<uint16_t>(kSize),
                           static_cast<uint16_t>(mFrac)));
        Set45<PIPE_MTE2, PIPE_MTE1>(aSlot);
    };

    auto drainGate = [&](PendingGateState& pg) __aicore__ {
        if (!pg.active) {
            return;
        }
        const uint32_t s = pg.slot;
        Wait01<PIPE_FIX, PIPE_V>(s);
        Wait01<PIPE_MTE3, PIPE_V>(s);
        auto abSlot = abUb[s * kAbSlotElems];
        auto betaSlot = betaUb[s * kBetaSlotElems];
        auto decaySlot = decayUb[s * kDecaySlotElems];
        VF_CALL<GdnGateFromAbVF>(reinterpret_cast<__ubuf__ half*>(abSlot.GetPhyAddr()), dtBiasPtr, negAPtr,
                                 reinterpret_cast<__ubuf__ half*>(betaSlot.GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ float*>(decaySlot.GetPhyAddr()),
                                 static_cast<uint16_t>(pg.validRows));
        Set01<PIPE_V, PIPE_FIX>(s);
        Set01<PIPE_V, PIPE_MTE3>(s);
        Wait01<PIPE_V, PIPE_MTE3>(s);
        const uint64_t outOff = static_cast<uint64_t>(pg.m0) * kGdnHeads;
        const uint32_t outElems = pg.validRows * kGdnHeads;
        DataCopy(betaGm[outOff], betaSlot, outElems);
        DataCopy(decayGm[outOff], decaySlot, outElems);
        Set01<PIPE_MTE3, PIPE_V>(s);
        pg.active = false;
    };

    queueA(0U);
    uint32_t subGlobal = 0U;
    PendingGateState pending{};

    for (uint32_t task = 0U; task < totalTasks; ++task) {
        const uint32_t aSlot = task & 1U;
        const uint32_t mTile = task / kChunks;
        const uint32_t ch = task % kChunks;
        const uint32_t m0 = mTile * kMTile;
        const uint32_t validRows = MinU(kMTile, liveRows - m0);
        const uint32_t mFrac = CeilDivU(validRows, kFractal) * kFractal;
        const uint32_t kBase = ch * aChunkK;
        const uint32_t kLen = MinU(aChunkK, kSize - kBase);
        const uint32_t nSubs = kLen / kTileK;
        const uint32_t cSlot = mTile & 1U;

        Wait45<PIPE_MTE2, PIPE_MTE1>(aSlot);
        if (task + 1U < totalTasks) {
            queueA(task + 1U);
        }

        auto a1Chunk = a1Buf[aSlot * aSlotElems];
        auto accCur = accL0[cSlot * kL0cSlotElems];

        MmadParams mul{};
        mul.m = static_cast<uint16_t>(mFrac);
        mul.n = static_cast<uint16_t>(kGdnGateN);
        mul.k = kTileK;

        for (uint32_t sub = 0U; sub < nSubs; ++sub) {
            const uint32_t l0Slot = subGlobal & 1U;
            ++subGlobal;

            Wait01<PIPE_M, PIPE_MTE1>(l0Slot);
            LoadLeft64(a2Buf[l0Slot * kA2SlotElems], a1Chunk[sub * mFrac * kTileK], mFrac);
            LoadRight64(b2Buf[l0Slot * kB2SlotElems], b1Buf[(kBase + sub * kTileK) * kGdnGateN]);
            Set01<PIPE_MTE1, PIPE_M>(l0Slot);
            Wait01<PIPE_MTE1, PIPE_M>(l0Slot);

            const bool isFirstK = (ch == 0U) && (sub == 0U);
            if (isFirstK) {
                Wait23<PIPE_FIX, PIPE_M>(cSlot);
            }
            mul.cmatrixInitVal = isFirstK;
            Mmad(accCur, a2Buf[l0Slot * kA2SlotElems], b2Buf[l0Slot * kB2SlotElems], mul);
            Set01<PIPE_M, PIPE_MTE1>(l0Slot);
        }

        Set45<PIPE_MTE1, PIPE_MTE2>(aSlot);

        // Drain previous mTile's gate AFTER queuing ch==0's MTE1/Cube work -> 100% overlapped with Cube & next MTE2!
        if ((ch == 0U) && pending.active) {
            drainGate(pending);
        }

        if (ch + 1U == kChunks) {
            const uint32_t vSlot = mTile & 1U;
            Set23<PIPE_M, PIPE_FIX>(cSlot);
            Wait23<PIPE_M, PIPE_FIX>(cSlot);
            Wait01<PIPE_V, PIPE_FIX>(vSlot);
            const uint64_t geom = (static_cast<uint64_t>(kGdnGateN) << 32U) |
                                  (static_cast<uint64_t>(validRows) << 16U) | (static_cast<uint64_t>(kGdnGateN) << 4U);
            const uint64_t conv = (kNoQuantNz2Nd << 32U) | static_cast<uint64_t>(mFrac);
            copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(abUb[vSlot * kAbSlotElems].GetPhyAddr()),
                                 reinterpret_cast<__cc__ half*>(accCur.GetPhyAddr()), geom, conv);
            Set23<PIPE_FIX, PIPE_M>(cSlot);
            Set01<PIPE_FIX, PIPE_V>(vSlot);
            pending.active = true;
            pending.slot = vSlot;
            pending.m0 = m0;
            pending.validRows = validRows;
        }
    }

    drainGate(pending);

    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
    PipeBarrier<PIPE_MTE3>();
    PipeBarrier<PIPE_FIX>();
}
