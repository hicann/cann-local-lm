// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "qwen4_hc_common.h"
#include "fp16_qsa_idx_prep_append_tiling.h"

using namespace AscendC;

namespace {
namespace V = AscendC::MicroAPI;
using qwen4_hc::Load;
using qwen4_hc::RefineInverse;
using qwen4_hc::RoundHalf;
using qwen4_hc::Store;

constexpr uint32_t kK = 2048U;
constexpr uint32_t kNPadded = 768U;
constexpr uint32_t kIndexHeads = 4U;
constexpr uint32_t kIndexWidth = 128U;
constexpr uint32_t kIndexQueryWidth = kIndexHeads * kIndexWidth; // 512
constexpr uint32_t kGroupTokens = 4U;
constexpr uint32_t kRotaryWidth = 64U;
constexpr uint32_t kHalfRotary = 32U;
constexpr uint32_t kLanes = 64U;

// FP16 NZ64 Cube geometry (matches MatmulFp16LiveLocalLM::RunAStationaryK2048,
// PLUS skips padded channels 640..767 on Panel 2 with 0 B weight repack!).
constexpr uint32_t kFractal = 16U;
constexpr uint32_t kMT = 128U;
constexpr uint32_t kMaxNT = 256U;
constexpr uint32_t kHalfK = 1024U;
constexpr uint32_t kBChunkK = 256U;
constexpr uint32_t kBChunks = kK / kBChunkK; // 8
constexpr uint32_t kTileK = 64U;
constexpr uint32_t kSubsPerChunk = kBChunkK / kTileK; // 4
constexpr uint32_t kPanels = 3U;

constexpr uint32_t kAHalfElems = kMT * kHalfK;       // 131072 halfs = 256 KiB
constexpr uint32_t kBChunkElems = kBChunkK * kMaxNT; // 65536 halfs  = 128 KiB
constexpr uint32_t kA2SlotElems = kMT * kTileK;      // 8192 halfs   = 16 KiB
constexpr uint32_t kB2SlotElems = kTileK * kMaxNT;   // 16384 halfs  = 32 KiB
constexpr uint32_t kL0cSlotElems = kMT * kMaxNT;     // 32768 halfs  = 64 KiB
constexpr uint32_t kTileUbElems = kMT * kMaxNT;      // 32768 halfs  = 64 KiB

constexpr uint64_t kNoQuantNz2Nd = uint64_t{0x800U} | (static_cast<uint64_t>(QuantMode_t::NoQuant) << 2U);

__aicore__ inline uint32_t MinU(uint32_t a, uint32_t b) { return a < b ? a : b; }
__aicore__ inline uint32_t CeilDivU(uint32_t a, uint32_t b) { return (a + b - 1U) / b; }

// Literal-event CCE helpers -> GUARANTEED 0 register-form WAIT_FLAG in ELF!
__aicore__ inline void WaitMte1Mte2A(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    } else if (s == 1U) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    } else {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    }
}
__aicore__ inline void SetMte1Mte2A(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    } else if (s == 1U) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    } else {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
    }
}
__aicore__ inline void WaitMte2Mte1A(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    } else if (s == 1U) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    }
}
__aicore__ inline void SetMte2Mte1A(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    } else if (s == 1U) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    } else {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    }
}

__aicore__ inline void WaitMte1Mte2B(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    } else {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
    }
}
__aicore__ inline void SetMte1Mte2B(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
    } else {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
    }
}
__aicore__ inline void WaitMte2Mte1B(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }
}
__aicore__ inline void SetMte2Mte1B(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    } else {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
    }
}

__aicore__ inline void WaitMMte1L0(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    } else {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }
}
__aicore__ inline void SetMMte1L0(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    } else {
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
    }
}
__aicore__ inline void WaitMte1ML0(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    } else {
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    }
}
__aicore__ inline void SetMte1ML0(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    } else {
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    }
}

__aicore__ inline void WaitFixML0C(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    } else {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    }
}
__aicore__ inline void SetFixML0C(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    } else {
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    }
}
__aicore__ inline void WaitMFixL0C(uint32_t s)
{
    if (s == 0U) {
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
    } else {
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
    }
}
__aicore__ inline void SetMFixL0C(uint32_t s)
{
    if (s == 0U) {
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
    } else {
        set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
    }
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

__aicore__ inline void LoadRight64(LocalTensor<half> b2Cur, LocalTensor<half> b1Sub, uint32_t nCur)
{
    LoadData2dTransposeParams loadB{};
    loadB.repeatTimes = static_cast<uint8_t>(nCur / kFractal);
    loadB.srcStride = static_cast<uint16_t>(kTileK / kFractal); // 4
#pragma unroll 4
    for (uint32_t inner = 0U; inner < kTileK; inner += kFractal) {
        LoadDataWithTranspose(b2Cur[inner * nCur], b1Sub[inner * kFractal], loadB);
    }
}

__aicore__ inline void PreloadGainPlusOne128(LocalTensor<float> dstTensor, LocalTensor<half> srcTensor)
{
    auto* src = reinterpret_cast<__ubuf__ half*>(srcTensor.GetPhyAddr());
    auto* dst = reinterpret_cast<__ubuf__ float*>(dstTensor.GetPhyAddr());
    __VEC_SCOPE__
    {
        auto mask = V::CreateMask<float>();
        V::RegTensor<float> w;
#pragma unroll
        for (uint16_t p = 0U; p < kIndexWidth / kLanes; ++p) {
            Load(w, src + p * kLanes, mask);
            V::Adds(w, w, 1.0f, mask);
            V::DataCopy(dst + p * kLanes, w, mask);
        }
    }
}

__aicore__ inline void CopyRow128(__ubuf__ half* dst, __ubuf__ half* src)
{
    __VEC_SCOPE__
    {
        auto maskH = V::CreateMask<half>();
        V::RegTensor<half> v;
        V::DataCopy(v, src);
        V::DataCopy(dst, v, maskH);
    }
}

__aicore__ inline void ZeroRow128(__ubuf__ half* dst)
{
    __VEC_SCOPE__
    {
        auto maskH = V::CreateMask<half>();
        V::RegTensor<half> z;
        V::Duplicate(z, static_cast<half>(0.0f), maskH);
        V::DataCopy(dst, z, maskH);
    }
}

// Bit-exact IdxQ RMSNorm(128) + 64-dim RoPE for 2 heads per row across `mRows` (<= 128) rows.
// Matches QsaQkvRmsNormRopeLocalLM!
__aicore__ inline void NormRopeIdxQPair(__ubuf__ half* tileBase, __ubuf__ half* ropeBase, __ubuf__ float* iqScalePtr,
                                        __ubuf__ float* meansBuf, __ubuf__ float* invBuf, uint32_t mRows, float eps)
{
    // Process in chunks of 32 rows (= 64 heads <= 64 FP32 lanes of RefineInverse).
    for (uint32_t r0 = 0U; r0 < mRows; r0 += 32U) {
        const uint16_t chunk = static_cast<uint16_t>(MinU(32U, mRows - r0));
        // Pass 1: mean-of-squares for 2 * chunk heads (<= 64).
        __VEC_SCOPE__
        {
            auto mask = V::CreateMask<float>();
            auto first = V::CreateMask<float, V::MaskPattern::VL1>();
            V::RegTensor<float> d0, d1, sum0, sum1, mean;
            for (uint16_t r = 0U; r < chunk; ++r) {
                __ubuf__ half* row = tileBase + (r0 + r) * 256U;
                for (uint16_t h = 0U; h < 2U; ++h) {
                    __ubuf__ half* src = row + h * kIndexWidth;
                    Load(d0, src + 0U * kLanes, mask);
                    Load(d1, src + 1U * kLanes, mask);
                    V::Mul(sum0, d0, d0, mask);
                    V::Mul(sum1, d1, d1, mask);
                    V::Add(sum0, sum0, sum1, mask);
                    V::ReduceSum(mean, sum0, mask);
                    V::Muls(mean, mean, 1.0f / static_cast<float>(kIndexWidth), first);
                    V::Adds(mean, mean, eps, first);
                    V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + r * 2U + h, mean, first);
                }
            }
        }
        PipeBarrier<PIPE_V>();

        // Pass 1b: VL64 RefineInverse across all 2*chunk heads!
        __VEC_SCOPE__
        {
            auto m64 = V::CreateMask<float>();
            V::RegTensor<float> m, ones, inv;
            V::DataCopy(m, meansBuf);
            V::Duplicate(ones, 1.0f, m64);
            RefineInverse(inv, m, ones, m64);
            V::DataCopy(invBuf, inv, m64);
        }
        PipeBarrier<PIPE_V>();

        // Pass 2+3: RMSNorm + gain + 64-dim RoPE for both heads per row.
        __VEC_SCOPE__
        {
            auto mask = V::CreateMask<float>();
            auto m32 = V::CreateMask<float, V::MaskPattern::VL32>();
            V::RegTensor<float> qs0Lo, qs0Hi, qs1;
            V::DataCopy(qs0Lo, iqScalePtr);
            V::DataCopy(qs0Hi, iqScalePtr + kHalfRotary);
            V::DataCopy(qs1, iqScalePtr + kLanes);

            V::RegTensor<float> c0, c1, s0, s1, bcast, a, b, p, q, d;
            for (uint16_t r = 0U; r < chunk; ++r) {
                __ubuf__ half* row = tileBase + (r0 + r) * 256U;
                __ubuf__ half* rope = ropeBase + (r0 + r) * (2U * kRotaryWidth);
                Load(c0, rope, m32);
                Load(c1, rope + kHalfRotary, m32);
                Load(s0, rope + kRotaryWidth, m32);
                Load(s1, rope + kRotaryWidth + kHalfRotary, m32);

#pragma unroll
                for (uint16_t h = 0U; h < 2U; ++h) {
                    __ubuf__ half* dst = row + h * kIndexWidth;
                    V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(bcast, invBuf + r * 2U + h);
                    Load(a, dst, m32);
                    Load(b, dst + kHalfRotary, m32);
                    V::Mul(a, a, bcast, m32);
                    V::Mul(b, b, bcast, m32);
                    V::Mul(a, a, qs0Lo, m32);
                    V::Mul(b, b, qs0Hi, m32);
                    RoundHalf(a, m32);
                    RoundHalf(b, m32);
                    V::Mul(p, a, c0, m32);
                    V::Mul(q, b, s0, m32);
                    RoundHalf(p, m32);
                    RoundHalf(q, m32);
                    V::Sub(p, p, q, m32);
                    Store(dst, p, m32);
                    V::Mul(p, b, c1, m32);
                    V::Mul(q, a, s1, m32);
                    RoundHalf(p, m32);
                    RoundHalf(q, m32);
                    V::Add(p, p, q, m32);
                    Store(dst + kHalfRotary, p, m32);

                    Load(d, dst + kLanes, mask);
                    V::Mul(p, d, bcast, mask);
                    V::Mul(p, p, qs1, mask);
                    Store(dst + kLanes, p, mask);
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }
}

// Bit-exact Mean-of-4 + RoundHalf + RMSNorm(128) + 64-dim RoPE for 1 group (matches QsaIndexKeyCompressLocalLM!).
__aicore__ inline void CompressAndRotateGroup128(__ubuf__ half* raw4, __ubuf__ half* rope, __ubuf__ float* ikScalePtr,
                                                 __ubuf__ half* dst, float eps)
{
    __VEC_SCOPE__
    {
        auto all = V::CreateMask<float>();
        auto first = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> v0, v1, a, b, norm, ones, inv, scale, g0, g1;

        Load(v0, raw4 + 0U * kLanes, all);
        Load(v1, raw4 + 1U * kLanes, all);
#pragma unroll
        for (uint16_t row = 1U; row < kGroupTokens; ++row) {
            Load(a, raw4 + row * kIndexWidth + 0U * kLanes, all);
            Load(b, raw4 + row * kIndexWidth + 1U * kLanes, all);
            V::Add(v0, v0, a, all);
            V::Add(v1, v1, b, all);
        }
        V::Muls(v0, v0, 0.25f, all);
        V::Muls(v1, v1, 0.25f, all);
        RoundHalf(v0, all);
        RoundHalf(v1, all);

        V::Mul(a, v0, v0, all);
        V::Mul(b, v1, v1, all);
        V::Add(a, a, b, all);
        V::ReduceSum(norm, a, all);
        V::Muls(norm, norm, 1.0f / static_cast<float>(kIndexWidth), first);
        V::Adds(norm, norm, eps, first);
        V::Duplicate(ones, 1.0f, first);
        RefineInverse(inv, norm, ones, first);
        V::Duplicate(scale, inv, all);

        V::DataCopy(g0, ikScalePtr + 0U * kLanes);
        V::DataCopy(g1, ikScalePtr + 1U * kLanes);
        V::Mul(v0, v0, scale, all);
        V::Mul(v0, v0, g0, all);
        V::Mul(v1, v1, scale, all);
        V::Mul(v1, v1, g1, all);
        Store(dst + 0U * kLanes, v0, all);
        Store(dst + 1U * kLanes, v1, all);
    }
    PipeBarrier<PIPE_V>();

    // Exact qwen4_qsa::Rotate on dst[0..63] using rope[0..127].
    __VEC_SCOPE__
    {
        auto m32 = V::CreateMask<float, V::MaskPattern::VL32>();
        V::RegTensor<float> a, b, c, s, p, q;
        Load(a, dst, m32);
        Load(b, dst + kHalfRotary, m32);
        Load(c, rope, m32);
        Load(s, rope + kRotaryWidth, m32);
        V::Mul(p, a, c, m32);
        V::Mul(q, b, s, m32);
        RoundHalf(p, m32);
        RoundHalf(q, m32);
        V::Sub(p, p, q, m32);
        Store(dst, p, m32);
        Load(c, rope + kHalfRotary, m32);
        Load(s, rope + kRotaryWidth + kHalfRotary, m32);
        V::Mul(p, b, c, m32);
        V::Mul(q, a, s, m32);
        RoundHalf(p, m32);
        RoundHalf(q, m32);
        V::Add(p, p, q, m32);
        Store(dst + kHalfRotary, p, m32);
    }
}
} // namespace

class Fp16QsaIdxPrepAppendKernel {
public:
    __aicore__ Fp16QsaIdxPrepAppendKernel() = default;

    __aicore__ inline void Init(GM_ADDR xAddr, GM_ADDR wAddr, GM_ADDR rotaryAddr, GM_ADDR iqGainAddr, GM_ADDR tailAddr,
                                GM_ADDR grpRotaryAddr, GM_ADDR ikGainAddr, GM_ADDR histAddr, GM_ADDR iqOutAddr,
                                GM_ADDR tailCkptAddr, GM_ADDR validAddr, GM_ADDR kvRangeAddr, GM_ADDR lengthAddr,
                                uint32_t m, uint32_t groups, uint32_t begin, uint32_t live, bool legal, float eps)
    {
        m_ = m;
        groups_ = groups;
        begin_ = begin;
        live_ = live;
        legal_ = legal;
        eps_ = eps;
        past_ = legal ? (begin % kGroupTokens) : 0U;
        oldGroups_ = begin / kGroupTokens;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xAddr), static_cast<uint64_t>(m_) * kK);
        wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wAddr), static_cast<uint64_t>(kK) * kNPadded);
        rotaryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rotaryAddr),
                                  static_cast<uint64_t>(m_) * (2U * kRotaryWidth));
        iqGainGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(iqGainAddr), kIndexWidth);
        tailGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(tailAddr), kGroupTokens * kIndexWidth);
        grpRotaryGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(grpRotaryAddr),
                                     static_cast<uint64_t>(m_ / kGroupTokens) * (2U * kRotaryWidth));
        ikGainGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(ikGainAddr), kIndexWidth);
        histGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(histAddr), static_cast<uint64_t>(groups_) * kIndexWidth);

        iqOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(iqOutAddr),
                                 static_cast<uint64_t>(m_) * kIndexQueryWidth);
        tailCkptGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(tailCkptAddr), 5ULL * kGroupTokens * kIndexWidth);
        validGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(validAddr), m_);
        kvRangeGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(kvRangeAddr), 3U);
        lengthGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(lengthAddr), 1U);

        constexpr uint32_t kL1CapBytes = 1024U * 1024U;
        constexpr uint32_t kL0ACapBytes = 64U * 1024U;
        constexpr uint32_t kL0BCapBytes = 64U * 1024U;
        constexpr uint32_t kL0CCapBytes = 128U * 1024U;
        constexpr uint32_t kUbCapBytes = 128U * 1024U;
        static_assert((3U * kAHalfElems + 2U * kBChunkElems) * sizeof(half) <= kL1CapBytes,
                      "Fp16QsaIdxPrepAppend L1 overflow");
        static_assert((2U * kA2SlotElems) * sizeof(half) <= kL0ACapBytes, "Fp16QsaIdxPrepAppend L0A overflow");
        static_assert((2U * kB2SlotElems) * sizeof(half) <= kL0BCapBytes, "Fp16QsaIdxPrepAppend L0B overflow");
        static_assert((2U * kL0cSlotElems) * sizeof(half) <= kL0CCapBytes, "Fp16QsaIdxPrepAppend L0C overflow");
        static_assert(kTileUbElems * sizeof(half) + kMT * (2U * kRotaryWidth) * sizeof(half) +
                              2U * kIndexWidth * sizeof(float) + 3U * (kGroupTokens * kIndexWidth) * sizeof(half) +
                              2U * kLanes * sizeof(float) <=
                          kUbCapBytes,
                      "Fp16QsaIdxPrepAppend UB overflow");

        // L1: 3*256 KiB A (768 KiB) + 2*128 KiB B (256 KiB) = 1024 KiB exact.
        a1Buf_ = l1_.Alloc<TPosition::A1, half, 3U * kAHalfElems>();
        b1Buf_ = l1_.Alloc<TPosition::B1, half, 2U * kBChunkElems>();
        a2Buf_ = l0a_.Alloc<TPosition::A2, half, 2U * kA2SlotElems>();
        b2Buf_ = l0b_.Alloc<TPosition::B2, half, 2U * kB2SlotElems>();
        accL0_ = l0c_.Alloc<TPosition::CO1, half, 2U * kL0cSlotElems>();

        // UB: tileUb(64 KiB) + ropeUb(32 KiB) + iqScale(0.5) + ikScale(0.5)
        //     + oldTail(1) + carry(1) + first3(1) + means(0.25) + inv(0.25) = 100.5 KiB <= 118 KiB!
        tileUb_ = ub_.Alloc<half>(kTileUbElems);
        ropeUb_ = ub_.Alloc<half>(kMT * (2U * kRotaryWidth));
        iqScaleF32_ = ub_.Alloc<float>(kIndexWidth);
        ikScaleF32_ = ub_.Alloc<float>(kIndexWidth);
        oldTailUb_ = ub_.Alloc<half>(kGroupTokens * kIndexWidth);
        carryUb_ = ub_.Alloc<half>(kGroupTokens * kIndexWidth);
        first3Ub_ = ub_.Alloc<half>(kGroupTokens * kIndexWidth);
        meansUb_ = ub_.Alloc<float>(kLanes);
        invUb_ = ub_.Alloc<float>(kLanes);
    }

    __aicore__ inline void Process()
    {
        // Preload iq_gain+1, ik_gain+1, oldTail, init carryUb_ = oldTailUb_, meansUb_ = 1.0f.
        DataCopy(tileUb_[0U], iqGainGm_, kIndexWidth);
        DataCopy(tileUb_[kIndexWidth], ikGainGm_, kIndexWidth);
        DataCopy(oldTailUb_, tailGm_, kGroupTokens * kIndexWidth);
        Duplicate(meansUb_, 1.0f, kLanes);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

        PreloadGainPlusOne128(iqScaleF32_, tileUb_[0U]);
        PreloadGainPlusOne128(ikScaleF32_, tileUb_[kIndexWidth]);
        auto* oldTailPtr = reinterpret_cast<__ubuf__ half*>(oldTailUb_.GetPhyAddr());
        auto* carryPtr = reinterpret_cast<__ubuf__ half*>(carryUb_.GetPhyAddr());
        for (uint32_t i = 0U; i < past_; ++i) {
            CopyRow128(carryPtr + i * kIndexWidth, oldTailPtr + i * kIndexWidth);
        }
        PipeBarrier<PIPE_V>();

        carryCount_ = past_;
        groupsEmitted_ = 0U;

        if (live_ > 0U) {
            RunCubeAndEpilogue();
        }

        EmitTailCheckpointsAndMetadata();
    }

private:
    __aicore__ inline void LoadAHalf(uint32_t aSlot, uint32_t mTile, uint32_t halfIdx)
    {
        const uint32_t m0 = mTile * kMT;
        const uint32_t validRows = MinU(kMT, live_ - m0);
        const uint32_t mFrac = CeilDivU(validRows, kFractal) * kFractal;
        WaitMte1Mte2A(aSlot);
        DataCopy(a1Buf_[aSlot * kAHalfElems], xGm_[static_cast<uint64_t>(m0) * kK + halfIdx * kHalfK],
                 MakePackA(static_cast<uint16_t>(validRows), static_cast<uint16_t>(kHalfK), static_cast<uint16_t>(kK),
                           static_cast<uint16_t>(mFrac)));
        SetMte2Mte1A(aSlot);
    }

    __aicore__ inline void LoadBChunk(uint32_t bSlot, uint32_t np, uint32_t ch)
    {
        WaitMte1Mte2B(bSlot);
        if (np < 2U) {
            // Panel 0 (IdxQ h0..1) or Panel 1 (IdxQ h2..3): full N=256 contiguous NZ64 chunk (128 KiB).
            const uint64_t base = static_cast<uint64_t>(np * kMaxNT) * kK +
                                  static_cast<uint64_t>(ch * kBChunkK) * kMaxNT;
            DataCopy(b1Buf_[bSlot * kBChunkElems], wGm_[base], LinearB(kBChunkElems));
        } else {
            // Panel 2 (IdxK): N=128 LIVE ONLY! Skip channels 640..767 zero-padding at runtime with 0 B weight repack!
            // Each k64-block in wGm has 16 KiB live (512 x 32B) followed by 16 KiB padding (512 x 32B).
            const uint64_t base = static_cast<uint64_t>(2U * kMaxNT) * kK +
                                  static_cast<uint64_t>(ch * kBChunkK) * kMaxNT;
            const DataCopyParams skipPad{4U, 512U, 512U, 0U};
            DataCopy(b1Buf_[bSlot * kBChunkElems], wGm_[base], skipPad);
        }
        SetMte2Mte1B(bSlot);
    }

    __aicore__ inline void RunCubeAndEpilogue()
    {
        set_loop3_para(1ULL);
        PipeBarrier<PIPE_FIX>();
        const uint32_t mTiles = CeilDivU(live_, kMT);

        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);

        auto npOf = [](uint32_t mTile, uint32_t step)
                        __aicore__ -> uint32_t { return ((mTile & 1U) != 0U) ? (kPanels - 1U - step) : step; };

        // Prime A[0]_h0, A[0]_h1, and B[panel0, ch0].
        LoadAHalf(0U, 0U, 0U);
        LoadAHalf(1U, 0U, 1U);
        LoadBChunk(0U, npOf(0U, 0U), 0U);

        uint32_t subGlobal = 0U;
        uint32_t tileIdx = 0U;

        auto* tilePtr = reinterpret_cast<__ubuf__ half*>(tileUb_.GetPhyAddr());
        auto* ropePtr = reinterpret_cast<__ubuf__ half*>(ropeUb_.GetPhyAddr());
        auto* iqScalePtr = reinterpret_cast<__ubuf__ float*>(iqScaleF32_.GetPhyAddr());
        auto* ikScalePtr = reinterpret_cast<__ubuf__ float*>(ikScaleF32_.GetPhyAddr());
        auto* carryPtr = reinterpret_cast<__ubuf__ half*>(carryUb_.GetPhyAddr());
        auto* first3Ptr = reinterpret_cast<__ubuf__ half*>(first3Ub_.GetPhyAddr());
        auto* meansPtr = reinterpret_cast<__ubuf__ float*>(meansUb_.GetPhyAddr());
        auto* invPtr = reinterpret_cast<__ubuf__ float*>(invUb_.GetPhyAddr());

        // Upper half of tileUb_ (16384..32767) is completely free during Panel 2 (which uses only 0..16383)!
        LocalTensor<half> grpRopeUb = tileUb_[16384U];  // up to 40 x 128 = 5120 halfs
        LocalTensor<half> histOutUb = tileUb_[21504U];  // up to 40 x 128 = 5120 halfs
        LocalTensor<half> tmpGroupUb = tileUb_[26624U]; // 4 x 128 = 512 halfs
        auto* grpRopePtr = reinterpret_cast<__ubuf__ half*>(grpRopeUb.GetPhyAddr());
        auto* histOutPtr = reinterpret_cast<__ubuf__ half*>(histOutUb.GetPhyAddr());
        auto* tmpGroupPtr = reinterpret_cast<__ubuf__ half*>(tmpGroupUb.GetPhyAddr());

        for (uint32_t mTile = 0U; mTile < mTiles; ++mTile) {
            const uint32_t aS0 = (2U * mTile) % 3U;
            const uint32_t aS1 = (2U * mTile + 1U) % 3U;
            const uint32_t aS2 = (2U * mTile + 2U) % 3U;
            const uint32_t m0 = mTile * kMT;
            const uint32_t validRows = MinU(kMT, live_ - m0);
            const uint32_t mFrac = CeilDivU(validRows, kFractal) * kFractal;

            WaitMte2Mte1A(aS0);
            // Prefetch rotary[m0..m0+validRows-1] ONCE per 128-row tile (reused by Panel 0 & Panel 1!).
            wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
            DataCopy(ropeUb_, rotaryGm_[static_cast<uint64_t>(m0) * (2U * kRotaryWidth)],
                     validRows * (2U * kRotaryWidth));
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);

            if (mTile + 1U < mTiles) {
                LoadAHalf(aS2, mTile + 1U, 0U);
            }

            uint32_t iqDoneInTile = 0U;
            for (uint32_t step = 0U; step < kPanels; ++step) {
                const uint32_t np = npOf(mTile, step);
                const uint32_t nCur = (np < 2U) ? kMaxNT : kIndexWidth; // 256 for IdxQ, 128 for IdxK!
                const uint32_t cSlot = tileIdx & 1U;
                ++tileIdx;

                auto accCur = accL0_[cSlot * kL0cSlotElems];
                MmadParams mul{};
                mul.m = static_cast<uint16_t>(mFrac);
                mul.n = static_cast<uint16_t>(nCur);
                mul.k = kTileK;

                for (uint32_t ch = 0U; ch < kBChunks; ++ch) {
                    const uint32_t bSlot = ch & 1U;
                    const uint32_t nextBSlot = bSlot ^ 1U;

                    WaitMte2Mte1B(bSlot);
                    if (ch + 1U < kBChunks) {
                        LoadBChunk(nextBSlot, np, ch + 1U);
                    } else if (step + 1U < kPanels) {
                        LoadBChunk(nextBSlot, npOf(mTile, step + 1U), 0U);
                    } else if (mTile + 1U < mTiles) {
                        LoadBChunk(nextBSlot, npOf(mTile + 1U, 0U), 0U);
                    }

                    if ((step == 0U) && (ch == 4U)) {
                        WaitMte2Mte1A(aS1);
                    }

                    const uint32_t aSlotCur = (ch < 4U) ? aS0 : aS1;
                    const uint32_t chInHalf = (ch < 4U) ? ch : (ch - 4U);
                    auto a1Chunk = a1Buf_[aSlotCur * kAHalfElems + chInHalf * kBChunkK * mFrac];
                    auto b1Chunk = b1Buf_[bSlot * kBChunkElems];

                    for (uint32_t sub = 0U; sub < kSubsPerChunk; ++sub) {
                        const uint32_t l0Slot = subGlobal & 1U;
                        ++subGlobal;

                        WaitMMte1L0(l0Slot);
                        LoadLeft64(a2Buf_[l0Slot * kA2SlotElems], a1Chunk[sub * mFrac * kTileK], mFrac);
                        LoadRight64(b2Buf_[l0Slot * kB2SlotElems], b1Chunk[sub * kTileK * nCur], nCur);
                        SetMte1ML0(l0Slot);
                        WaitMte1ML0(l0Slot);

                        const bool isFirstK = (ch == 0U) && (sub == 0U);
                        if (isFirstK) {
                            WaitFixML0C(cSlot);
                        }
                        mul.cmatrixInitVal = isFirstK;
                        Mmad(accCur, a2Buf_[l0Slot * kA2SlotElems], b2Buf_[l0Slot * kB2SlotElems], mul);
                        SetMMte1L0(l0Slot);
                    }

                    SetMte1Mte2B(bSlot);

                    if ((step + 1U == kPanels) && (ch == 3U)) {
                        SetMte1Mte2A(aS0);
                        if (mTile + 1U < mTiles) {
                            LoadAHalf(aS0, mTile + 1U, 1U);
                        }
                    }
                    if ((step + 1U == kPanels) && (ch == 7U)) {
                        SetMte1Mte2A(aS1);
                    }
                }

                // L0C -> UB (NZ2ND FP16, NoQuant!)
                SetMFixL0C(cSlot);
                WaitMFixL0C(cSlot);
                wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
                const uint64_t geom = (static_cast<uint64_t>(nCur) << 32U) | (static_cast<uint64_t>(validRows) << 16U) |
                                      (static_cast<uint64_t>(nCur) << 4U);
                const uint64_t conv = (kNoQuantNz2Nd << 32U) | static_cast<uint64_t>(mFrac);
                copy_matrix_cc_to_ub(tilePtr, reinterpret_cast<__cc__ half*>(accCur.GetPhyAddr()), geom, conv);
                SetFixML0C(cSlot);
                set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);

                if (np < 2U) {
                    // Panel 0 (IdxQ h0..1) or Panel 1 (IdxQ h2..3): RMSNorm(128) + 64-dim RoPE -> index_query!
                    if (iqDoneInTile == 0U) {
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
                    }
                    NormRopeIdxQPair(tilePtr, ropePtr, iqScalePtr, meansPtr, invPtr, validRows, eps_);
                    ++iqDoneInTile;
                    if (iqDoneInTile == 2U) {
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
                    }
                    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                    DataCopyExtParams iqParams{};
                    iqParams.blockCount = static_cast<uint16_t>(validRows);
                    iqParams.blockLen = kMaxNT * sizeof(half);
                    iqParams.srcStride = 0U;
                    iqParams.dstStride = (kIndexQueryWidth - kMaxNT) * sizeof(half);
                    DataCopyPad(iqOutGm_[static_cast<uint64_t>(m0) * kIndexQueryWidth + np * kMaxNT], tileUb_,
                                iqParams);
                    set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
                } else {
                    // Panel 2 (IdxK): save first3, compress 4-token groups + RoPE -> historyGm_ directly!
                    if (mTile == 0U) {
                        const uint32_t saveN = MinU(3U, validRows);
                        for (uint32_t i = 0U; i < saveN; ++i) {
                            CopyRow128(first3Ptr + i * kIndexWidth, tilePtr + i * kIndexWidth);
                        }
                        PipeBarrier<PIPE_V>();
                    }

                    const uint32_t totalAvail = carryCount_ + validRows;
                    const uint32_t newGroups = totalAvail / kGroupTokens;
                    const uint32_t newCarry = totalAvail % kGroupTokens;

                    if (newGroups > 0U) {
                        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
                        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID7);
                        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
                        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID7);
                        DataCopy(grpRopeUb, grpRotaryGm_[static_cast<uint64_t>(groupsEmitted_) * (2U * kRotaryWidth)],
                                 newGroups * (2U * kRotaryWidth));
                        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);
                        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID7);

                        for (uint32_t g = 0U; g < newGroups; ++g) {
                            __ubuf__ half* raw4Ptr = nullptr;
                            if ((g == 0U) && (carryCount_ > 0U)) {
                                for (uint32_t i = 0U; i < carryCount_; ++i) {
                                    CopyRow128(tmpGroupPtr + i * kIndexWidth, carryPtr + i * kIndexWidth);
                                }
                                for (uint32_t i = 0U; i < kGroupTokens - carryCount_; ++i) {
                                    CopyRow128(tmpGroupPtr + (carryCount_ + i) * kIndexWidth,
                                               tilePtr + i * kIndexWidth);
                                }
                                PipeBarrier<PIPE_V>();
                                raw4Ptr = tmpGroupPtr;
                            } else {
                                const uint32_t srcRow = g * kGroupTokens - carryCount_;
                                raw4Ptr = tilePtr + srcRow * kIndexWidth;
                            }
                            CompressAndRotateGroup128(raw4Ptr, grpRopePtr + g * (2U * kRotaryWidth), ikScalePtr,
                                                      histOutPtr + g * kIndexWidth, eps_);
                            PipeBarrier<PIPE_V>();
                        }
                    }

                    // Update carryUb_ for next mTile / final tail_checkpoints[4].
                    if (newCarry > 0U) {
                        if (validRows >= newCarry) {
                            const uint32_t tailStart = validRows - newCarry;
                            for (uint32_t i = 0U; i < newCarry; ++i) {
                                CopyRow128(carryPtr + i * kIndexWidth, tilePtr + (tailStart + i) * kIndexWidth);
                            }
                        } else {
                            // validRows < newCarry -> carryCount_ + validRows == newCarry < 4
                            for (uint32_t i = 0U; i < validRows; ++i) {
                                CopyRow128(carryPtr + (carryCount_ + i) * kIndexWidth, tilePtr + i * kIndexWidth);
                            }
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    carryCount_ = newCarry;

                    if (newGroups > 0U) {
                        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        DataCopy(histGm_[static_cast<uint64_t>(oldGroups_ + groupsEmitted_) * kIndexWidth], histOutUb,
                                 newGroups * kIndexWidth);
                        groupsEmitted_ += newGroups;
                        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
                    } else {
                        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
                        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
                    }
                }
            }
        }

        // Drain all pipeline events cleanly!
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID4);
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID5);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
        PipeBarrier<PIPE_MTE3>();
        PipeBarrier<PIPE_FIX>();
        // Ensure last panel's MTE3 read from tileUb_ completes before EmitTailCheckpointsAndMetadata reuses tileUb_ on
        // PIPE_V!
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    }

    __aicore__ inline void EmitTailCheckpointsAndMetadata()
    {
        // Reuse tileUb_ (64 KiB) cleanly now that Cube & history/index_query stores are completely drained!
        auto* ckptPtr = reinterpret_cast<__ubuf__ half*>(tileUb_.GetPhyAddr());
        auto* oldTailPtr = reinterpret_cast<__ubuf__ half*>(oldTailUb_.GetPhyAddr());
        auto* carryPtr = reinterpret_cast<__ubuf__ half*>(carryUb_.GetPhyAddr());
        auto* first3Ptr = reinterpret_cast<__ubuf__ half*>(first3Ub_.GetPhyAddr());

        // 1. tail_checkpoints[5, 4, 128] = 2560 halfs = 5 KiB.
        for (uint32_t slot = 0U; slot < 5U; ++slot) {
            __ubuf__ half* slotDst = ckptPtr + slot * (kGroupTokens * kIndexWidth);
            if ((slot == 4U) || (slot > live_)) {
                const uint32_t tailCount = carryCount_;
                for (uint32_t i = 0U; i < tailCount; ++i) {
                    CopyRow128(slotDst + i * kIndexWidth, carryPtr + i * kIndexWidth);
                }
                for (uint32_t i = tailCount; i < kGroupTokens; ++i) {
                    ZeroRow128(slotDst + i * kIndexWidth);
                }
            } else {
                const uint32_t prefix = slot; // <= 3 and <= live_
                const uint32_t tailCount = (past_ + prefix) % kGroupTokens;
                const uint32_t startPos = past_ + prefix - tailCount;
                for (uint32_t i = 0U; i < tailCount; ++i) {
                    const uint32_t idx = startPos + i;
                    __ubuf__ half* src = (idx < past_) ? (oldTailPtr + idx * kIndexWidth) :
                                                         (first3Ptr + (idx - past_) * kIndexWidth);
                    CopyRow128(slotDst + i * kIndexWidth, src);
                }
                for (uint32_t i = tailCount; i < kGroupTokens; ++i) {
                    ZeroRow128(slotDst + i * kIndexWidth);
                }
            }
        }
        PipeBarrier<PIPE_V>();
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        DataCopy(tailCkptGm_, tileUb_, 5U * kGroupTokens * kIndexWidth);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

        // 2. valid_tokens[0..m_-1] (INT32) in tileUb_ (up to 8192 int32 = 32 KiB <= 64 KiB -> ONE burst!).
        LocalTensor<int32_t> countsUb = tileUb_.ReinterpretCast<int32_t>();
        auto* cntPtr = reinterpret_cast<__ubuf__ int32_t*>(countsUb.GetPhyAddr());
        const uint16_t steps = static_cast<uint16_t>(CeilDivU(m_, kLanes));
        __VEC_SCOPE__
        {
            auto all = V::CreateMask<int32_t>();
            V::RegTensor<int32_t> idx, baseV, liveV, zeroV, vals;
            V::MaskReg active;
            V::Arange(idx, int32_t{0});
            V::Duplicate(baseV, static_cast<int32_t>(begin_ + 1U), all);
            V::Duplicate(liveV, static_cast<int32_t>(live_), all);
            V::Duplicate(zeroV, int32_t{0}, all);
            for (uint16_t s = 0U; s < steps; ++s) {
                V::Compare<int32_t, CMPMODE::LT>(active, idx, liveV, all);
                V::Add(vals, idx, baseV, all);
                V::Select(vals, vals, zeroV, active);
                V::DataCopy(cntPtr + static_cast<uint32_t>(s) * kLanes, vals, all);
                V::Adds(idx, idx, static_cast<int32_t>(kLanes), all);
            }
        }

        // 3. kv_range[3] & length[1] at upper half of tileUb_ (offset 8192 int32 = 32 KiB).
        LocalTensor<int32_t> rangeUb = countsUb[8192U];
        LocalTensor<int64_t> lenUb = countsUb[8208U].ReinterpretCast<int64_t>();
        const uint32_t end = begin_ + live_;
        rangeUb.SetValue(0, static_cast<int32_t>(begin_));
        rangeUb.SetValue(1, static_cast<int32_t>(end));
        rangeUb.SetValue(2, 0);
        lenUb.SetValue(0, static_cast<int64_t>(end));

        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);

        DataCopy(validGm_, countsUb, m_);
        DataCopyPad(kvRangeGm_, rangeUb,
                    DataCopyExtParams{1U, 3U * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U});
        DataCopyPad(lengthGm_, lenUb, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int64_t)), 0U, 0U, 0U});
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    }

    uint32_t m_ = 0U;
    uint32_t groups_ = 0U;
    uint32_t begin_ = 0U;
    uint32_t live_ = 0U;
    bool legal_ = false;
    float eps_ = 1e-6f;
    uint32_t past_ = 0U;
    uint32_t oldGroups_ = 0U;
    uint32_t carryCount_ = 0U;
    uint32_t groupsEmitted_ = 0U;

    GlobalTensor<half> xGm_, wGm_, rotaryGm_, iqGainGm_, tailGm_, grpRotaryGm_, ikGainGm_, histGm_;
    GlobalTensor<half> iqOutGm_, tailCkptGm_;
    GlobalTensor<int32_t> validGm_, kvRangeGm_;
    GlobalTensor<int64_t> lengthGm_;

    LocalMemAllocator<Hardware::L1> l1_;
    LocalMemAllocator<Hardware::L0A> l0a_;
    LocalMemAllocator<Hardware::L0B> l0b_;
    LocalMemAllocator<Hardware::L0C> l0c_;
    LocalMemAllocator<Hardware::UB> ub_;

    LocalTensor<half> a1Buf_, b1Buf_, a2Buf_, b2Buf_, accL0_;
    LocalTensor<half> tileUb_, ropeUb_, oldTailUb_, carryUb_, first3Ub_;
    LocalTensor<float> iqScaleF32_, ikScaleF32_, meansUb_, invUb_;
};

extern "C" __global__ __aicore__ void fp16_qsa_idx_prep_append_local_lm(
    GM_ADDR x, GM_ADDR weight, GM_ADDR rotary, GM_ADDR indexQueryGain, GM_ADDR tail, GM_ADDR groupRotary,
    GM_ADDR indexKeyGain, GM_ADDR history, GM_ADDR extent, GM_ADDR lastLiveRow, GM_ADDR indexQuery,
    GM_ADDR tailCheckpoints, GM_ADDR validTokens, GM_ADDR kvRange, GM_ADDR length, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    InitSocState();
    static_cast<void>(workspace);
    REGISTER_TILING_DEFAULT(Fp16QsaIdxPrepAppendTiling);
    GET_TILING_DATA(plan, tiling);

    if (GetBlockIdx() != 0U) {
        return;
    }
    if (x == nullptr || weight == nullptr || rotary == nullptr || indexQueryGain == nullptr || tail == nullptr ||
        groupRotary == nullptr || indexKeyGain == nullptr || history == nullptr || extent == nullptr ||
        lastLiveRow == nullptr || indexQuery == nullptr || tailCheckpoints == nullptr || validTokens == nullptr ||
        kvRange == nullptr || length == nullptr) {
        return;
    }

    int32_t rawPrefix = 0;
    int32_t rawRequested = 0;
    int32_t lastIdx = -1;
    {
        LocalMemAllocator<Hardware::UB> scalarUb;
        auto extUb = scalarUb.Alloc<int32_t>(8U);
        auto liveUb = scalarUb.Alloc<int32_t>(8U);
        GlobalTensor<int32_t> extGm, liveGm;
        extGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(extent), 2U);
        liveGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
        const DataCopyPadExtParams<int32_t> pad{false, 0U, 0U, 0};
        DataCopyPad(extUb, extGm, DataCopyExtParams{1U, 2U * static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U}, pad);
        DataCopyPad(liveUb, liveGm, DataCopyExtParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U}, pad);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        rawPrefix = extUb.GetValue(0);
        rawRequested = extUb.GetValue(1);
        lastIdx = liveUb.GetValue(0);
    }

    const uint32_t capacity = plan.groups * kGroupTokens;
    const bool legal = (rawPrefix >= 0) && (rawRequested >= 0) && (static_cast<uint32_t>(rawPrefix) <= capacity) &&
                       (static_cast<uint32_t>(rawRequested) <= plan.m) &&
                       (static_cast<uint32_t>(rawRequested) <= capacity - static_cast<uint32_t>(rawPrefix));
    const uint32_t begin = legal ? static_cast<uint32_t>(rawPrefix) : 0U;
    uint32_t live = legal ? static_cast<uint32_t>(rawRequested) : 0U;
    if (legal) {
        if (lastIdx < 0) {
            live = 0U;
        } else {
            const uint32_t cap = (static_cast<uint32_t>(lastIdx) < plan.m) ? (static_cast<uint32_t>(lastIdx) + 1U) :
                                                                             plan.m;
            if (live > cap) {
                live = cap;
            }
        }
    }

    Fp16QsaIdxPrepAppendKernel kernel;
    kernel.Init(x, weight, rotary, indexQueryGain, tail, groupRotary, indexKeyGain, history, indexQuery,
                tailCheckpoints, validTokens, kvRange, length, plan.m, plan.groups, begin, live, legal, plan.eps);
    kernel.Process();
}
