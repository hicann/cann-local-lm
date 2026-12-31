// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "gdn_recurrent_fused_tiling.h"
#include "gdn_recurrent_fused_math.h"

namespace gdn_wy_cube {
using namespace AscendC;
using namespace gdn_fused;
namespace V = AscendC::MicroAPI;

constexpr uint32_t kUbFloats = 31744U; // 124 KiB <= 128 KiB
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
constexpr uint32_t kBatchHeads = 8U; // 8 heads x 32 KiB = 256 KiB per L1 slot (dav-l300 1024 KiB L1)
constexpr uint32_t kL1MaxBytes = 1024U * 1024U;
#else
constexpr uint32_t kBatchHeads = 4U; // 4 heads x 32 KiB = 128 KiB per L1 slot (512 KiB L1)
constexpr uint32_t kL1MaxBytes = 512U * 1024U;
#endif
constexpr uint32_t kBatchElemsH = kBatchHeads * kStateSize; // 131072 halfs (256 KiB) on dav-l300
constexpr uint32_t kNumBatches = kHeads / kBatchHeads;      // 4 batches on dav-l300

static_assert(kUbFloats * sizeof(float) <= 128U * 1024U, "UB capacity exceeded");
static_assert((2U * kBatchElemsH + kCompactHeads * 2048U + kSlots * kChannels + 2U * 2048U + 2U * kStateSize +
               2U * 2048U) *
                      sizeof(half) <=
                  kL1MaxBytes,
              "L1 capacity exceeded");

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncP()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv(uint32_t ev)
{
    if (ev == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else if (ev == 1U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (ev == 2U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else {
        set_flag(Src, Dst, EVENT_ID3);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv(uint32_t ev)
{
    if (ev == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else if (ev == 1U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (ev == 2U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else {
        wait_flag(Src, Dst, EVENT_ID3);
    }
}

template <typename T>
__aicore__ inline GlobalTensor<T> BindGm(GM_ADDR address, uint64_t count)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address), count);
    return tensor;
}

__aicore__ inline void LoadL1ToL0B32K(const LocalTensor<half>& dstL0b, const LocalTensor<half>& srcL1)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
    load_cbuf_to_cb(reinterpret_cast<__cb__ uint8_t*>(dstL0b.GetPhyAddr()),
                    reinterpret_cast<__cbuf__ uint8_t*>(srcL1.GetPhyAddr()), 0, 64, 1, 0, 0, inc);
#else
    LoadData2DParams lp{};
    lp.startIndex = 0;
    lp.repeatTimes = 64;
    lp.srcStride = 1;
    lp.dstGap = 0;
    lp.ifTranspose = false;
    LoadData(dstL0b, srcL1, lp);
#endif
}

template <typename T1, typename T2>
__aicore__ inline void CopyL1ToUbFast(const LocalTensor<T1>& dstUb, const LocalTensor<T2>& srcL1, uint16_t blocks32B)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
    if (blocks32B == 1024U) {
        copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(dstUb.GetPhyAddr()),
                          reinterpret_cast<__cbuf__ void*>(srcL1.GetPhyAddr()), 0, 2, 512U, 0, 0);
    } else {
        copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(dstUb.GetPhyAddr()),
                          reinterpret_cast<__cbuf__ void*>(srcL1.GetPhyAddr()), 0, 1, blocks32B, 0, 0);
    }
#else
    DataCopy(dstUb, srcL1, DataCopyParams{1U, blocks32B, 0U, 0U});
#endif
}

template <typename T1, typename T2>
__aicore__ inline void CopyUbToL1Fast(const LocalTensor<T1>& dstL1, const LocalTensor<T2>& srcUb, uint16_t blocks32B)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(dstL1.GetPhyAddr()),
                      reinterpret_cast<__ubuf__ void*>(srcUb.GetPhyAddr()), 0, 1, blocks32B, 0, 0);
#else
    DataCopy(dstL1, srcUb, DataCopyParams{1U, blocks32B, 0U, 0U});
#endif
}

__aicore__ inline void CopyGmToL1Batch(const LocalTensor<half>& dstL1, const GlobalTensor<half>& srcGm)
{
    constexpr uint16_t kBursts32K = static_cast<uint16_t>(kBatchHeads);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
    copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void*>(dstL1.GetPhyAddr()),
                    reinterpret_cast<__gm__ void*>(const_cast<__gm__ half*>(srcGm.GetPhyAddr())), 0, kBursts32K, 1024U,
                    0, 0, PAD_NONE);
#else
    DataCopy(dstL1, srcGm, DataCopyParams{kBursts32K, 1024U, 0U, 0U});
#endif
}

__aicore__ inline void CopyGmToL1128K(const LocalTensor<half>& dstL1, const GlobalTensor<half>& srcGm)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
    copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void*>(dstL1.GetPhyAddr()),
                    reinterpret_cast<__gm__ void*>(const_cast<__gm__ half*>(srcGm.GetPhyAddr())), 0, 4U, 1024U, 0, 0,
                    PAD_NONE);
#else
    DataCopy(dstL1, srcGm, DataCopyParams{4U, 1024U, 0U, 0U});
#endif
}

__aicore__ inline void CopyGmToL164K(const LocalTensor<half>& dstL1, const GlobalTensor<half>& srcGm)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
    copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void*>(dstL1.GetPhyAddr()),
                    reinterpret_cast<__gm__ void*>(const_cast<__gm__ half*>(srcGm.GetPhyAddr())), 0, 2U, 1024U, 0, 0,
                    PAD_NONE);
#else
    DataCopy(dstL1, srcGm, DataCopyParams{2U, 1024U, 0U, 0U});
#endif
}

// Compute KK[j,i] (0 <= i < j < live, max 6) and QK[j,i] (0 <= i <= j < live, max 10)
// for all 16 compact heads, then assemble the 32x32 WY coefficient table in wyCoefF:
//   [0..3]   : cumDec[t][hv]
//   [4..7]   : beta[t][hv]
//   [8..11]  : dRatEnd[t][hv] = prod_{m=t+1..live-1} alpha[m][hv]
//   [12..15] : alpha[t][hv]
//   [16..21] : kk[j*(j-1)/2 + i][hv] = (k_j . k_i) * dRat[i->j]
//   [22..31] : kq[j*(j+1)/2 + i][hv] = (q_j . k_i) * dRat[i->j]
__aicore__ inline void BuildWyTable(LocalTensor<float> qF32, LocalTensor<float> kF32, LocalTensor<float> betaUb,
                                    LocalTensor<float> alphaUb, LocalTensor<float> wyCoefF,
                                    LocalTensor<float> dotScratch, uint32_t live)
{
    auto* qPtr = reinterpret_cast<__ubuf__ float*>(qF32.GetPhyAddr());
    auto* kPtr = reinterpret_cast<__ubuf__ float*>(kF32.GetPhyAddr());
    auto* kkRaw = reinterpret_cast<__ubuf__ float*>(dotScratch.GetPhyAddr());      // 6 x 32 = 192 floats
    auto* kqRaw = reinterpret_cast<__ubuf__ float*>(dotScratch[256].GetPhyAddr()); // 10 x 32 = 320 floats
    auto* bPtr = reinterpret_cast<__ubuf__ float*>(betaUb.GetPhyAddr());
    auto* aPtr = reinterpret_cast<__ubuf__ float*>(alphaUb.GetPhyAddr());
    auto* wPtr = reinterpret_cast<__ubuf__ float*>(wyCoefF.GetPhyAddr());
    const uint16_t nLive = static_cast<uint16_t>(live);

    __VEC_SCOPE__
    {
        auto m64 = V::CreateMask<float>();
        auto m1 = V::CreateMask<float, V::MaskPattern::VL1>();
        V::RegTensor<float> a0, a1, b0, b1, acc, red;

        // Flat constant-index KK[j,i] (0 <= i < j < live) and QK[j,i] (0 <= i <= j < live),
        // expanded directly to 32 value heads (hv = 2*hk and 2*hk + 1).
        for (uint16_t hk = 0U; hk < static_cast<uint16_t>(kCompactHeads); ++hk) {
            const uint32_t hOff = static_cast<uint32_t>(hk) * kWidth;
            const uint32_t hv2 = static_cast<uint32_t>(hk) * 2U;
            constexpr uint32_t kTokStride = kCompactHeads * kWidth; // 2048

            // KK: (1,0)->0, (2,0)->1, (2,1)->2, (3,0)->3, (3,1)->4, (3,2)->5
            if (nLive > 1U) {
                V::DataCopy(a0, kPtr + 1U * kTokStride + hOff);
                V::DataCopy(a1, kPtr + 1U * kTokStride + hOff + kHalfWidth);
                V::DataCopy(b0, kPtr + 0U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 0U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kkRaw + 0U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kkRaw + 0U * kHeads + hv2 + 1U, red, m1);
            }
            if (nLive > 2U) {
                V::DataCopy(a0, kPtr + 2U * kTokStride + hOff);
                V::DataCopy(a1, kPtr + 2U * kTokStride + hOff + kHalfWidth);
                V::DataCopy(b0, kPtr + 0U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 0U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kkRaw + 1U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kkRaw + 1U * kHeads + hv2 + 1U, red, m1);
                V::DataCopy(b0, kPtr + 1U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 1U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kkRaw + 2U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kkRaw + 2U * kHeads + hv2 + 1U, red, m1);
            }
            if (nLive > 3U) {
                V::DataCopy(a0, kPtr + 3U * kTokStride + hOff);
                V::DataCopy(a1, kPtr + 3U * kTokStride + hOff + kHalfWidth);
                V::DataCopy(b0, kPtr + 0U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 0U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kkRaw + 3U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kkRaw + 3U * kHeads + hv2 + 1U, red, m1);
                V::DataCopy(b0, kPtr + 1U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 1U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kkRaw + 4U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kkRaw + 4U * kHeads + hv2 + 1U, red, m1);
                V::DataCopy(b0, kPtr + 2U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 2U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kkRaw + 5U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kkRaw + 5U * kHeads + hv2 + 1U, red, m1);
            }

            // QK: (0,0)->0, (1,0..1)->1..2, (2,0..2)->3..5, (3,0..3)->6..9
            {
                V::DataCopy(a0, qPtr + 0U * kTokStride + hOff);
                V::DataCopy(a1, qPtr + 0U * kTokStride + hOff + kHalfWidth);
                V::DataCopy(b0, kPtr + 0U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 0U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 0U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 0U * kHeads + hv2 + 1U, red, m1);
            }
            if (nLive > 1U) {
                V::DataCopy(a0, qPtr + 1U * kTokStride + hOff);
                V::DataCopy(a1, qPtr + 1U * kTokStride + hOff + kHalfWidth);
                V::DataCopy(b0, kPtr + 0U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 0U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 1U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 1U * kHeads + hv2 + 1U, red, m1);
                V::DataCopy(b0, kPtr + 1U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 1U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 2U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 2U * kHeads + hv2 + 1U, red, m1);
            }
            if (nLive > 2U) {
                V::DataCopy(a0, qPtr + 2U * kTokStride + hOff);
                V::DataCopy(a1, qPtr + 2U * kTokStride + hOff + kHalfWidth);
                V::DataCopy(b0, kPtr + 0U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 0U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 3U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 3U * kHeads + hv2 + 1U, red, m1);
                V::DataCopy(b0, kPtr + 1U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 1U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 4U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 4U * kHeads + hv2 + 1U, red, m1);
                V::DataCopy(b0, kPtr + 2U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 2U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 5U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 5U * kHeads + hv2 + 1U, red, m1);
            }
            if (nLive > 3U) {
                V::DataCopy(a0, qPtr + 3U * kTokStride + hOff);
                V::DataCopy(a1, qPtr + 3U * kTokStride + hOff + kHalfWidth);
                V::DataCopy(b0, kPtr + 0U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 0U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 6U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 6U * kHeads + hv2 + 1U, red, m1);
                V::DataCopy(b0, kPtr + 1U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 1U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 7U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 7U * kHeads + hv2 + 1U, red, m1);
                V::DataCopy(b0, kPtr + 2U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 2U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 8U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 8U * kHeads + hv2 + 1U, red, m1);
                V::DataCopy(b0, kPtr + 3U * kTokStride + hOff);
                V::DataCopy(b1, kPtr + 3U * kTokStride + hOff + kHalfWidth);
                V::Mul(acc, a0, b0, m64);
                V::Mula(acc, a1, b1, m64);
                V::ReduceSum(red, acc, m64);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 9U * kHeads + hv2, red, m1);
                V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(kqRaw + 9U * kHeads + hv2 + 1U, red, m1);
            }
        }
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

        // 1-VF Vectorized 32-head WY table (ZERO scalar GetValue/SetValue!)
        auto m32 = V::CreateMask<float, V::MaskPattern::VL32>();
        V::RegTensor<float> prod, av, bv, dr, kv, qv, outv;
        V::Duplicate(prod, 1.0f, m32);
        for (uint16_t t = 0U; t < nLive; ++t) {
            V::DataCopy(av, aPtr + static_cast<uint32_t>(t) * kHeads);
            V::Mul(prod, prod, av, m32);
            V::DataCopy(wPtr + static_cast<uint32_t>(t) * kHeads, prod, m32);
            V::DataCopy(bv, bPtr + static_cast<uint32_t>(t) * kHeads);
            V::DataCopy(wPtr + (4U + static_cast<uint32_t>(t)) * kHeads, bv, m32);
            V::DataCopy(wPtr + (12U + static_cast<uint32_t>(t)) * kHeads, av, m32);
        }

        // i = 0
        V::DataCopy(qv, kqRaw + 0U * kHeads);
        V::DataCopy(wPtr + (22U + 0U) * kHeads, qv, m32);
        V::Duplicate(dr, 1.0f, m32);
        if (nLive > 1U) {
            V::DataCopy(av, aPtr + 1U * kHeads);
            V::Mul(dr, dr, av, m32);
            V::DataCopy(kv, kkRaw + 0U * kHeads);
            V::Mul(outv, dr, kv, m32);
            V::DataCopy(wPtr + (16U + 0U) * kHeads, outv, m32);
            V::DataCopy(qv, kqRaw + 1U * kHeads);
            V::Mul(outv, dr, qv, m32);
            V::DataCopy(wPtr + (22U + 1U) * kHeads, outv, m32);
        }
        if (nLive > 2U) {
            V::DataCopy(av, aPtr + 2U * kHeads);
            V::Mul(dr, dr, av, m32);
            V::DataCopy(kv, kkRaw + 1U * kHeads);
            V::Mul(outv, dr, kv, m32);
            V::DataCopy(wPtr + (16U + 1U) * kHeads, outv, m32);
            V::DataCopy(qv, kqRaw + 3U * kHeads);
            V::Mul(outv, dr, qv, m32);
            V::DataCopy(wPtr + (22U + 3U) * kHeads, outv, m32);
        }
        if (nLive > 3U) {
            V::DataCopy(av, aPtr + 3U * kHeads);
            V::Mul(dr, dr, av, m32);
            V::DataCopy(kv, kkRaw + 3U * kHeads);
            V::Mul(outv, dr, kv, m32);
            V::DataCopy(wPtr + (16U + 3U) * kHeads, outv, m32);
            V::DataCopy(qv, kqRaw + 6U * kHeads);
            V::Mul(outv, dr, qv, m32);
            V::DataCopy(wPtr + (22U + 6U) * kHeads, outv, m32);
        }
        V::DataCopy(wPtr + (8U + 0U) * kHeads, dr, m32);

        // i = 1
        if (nLive > 1U) {
            V::DataCopy(qv, kqRaw + 2U * kHeads);
            V::DataCopy(wPtr + (22U + 2U) * kHeads, qv, m32);
            V::Duplicate(dr, 1.0f, m32);
            if (nLive > 2U) {
                V::DataCopy(av, aPtr + 2U * kHeads);
                V::Mul(dr, dr, av, m32);
                V::DataCopy(kv, kkRaw + 2U * kHeads);
                V::Mul(outv, dr, kv, m32);
                V::DataCopy(wPtr + (16U + 2U) * kHeads, outv, m32);
                V::DataCopy(qv, kqRaw + 4U * kHeads);
                V::Mul(outv, dr, qv, m32);
                V::DataCopy(wPtr + (22U + 4U) * kHeads, outv, m32);
            }
            if (nLive > 3U) {
                V::DataCopy(av, aPtr + 3U * kHeads);
                V::Mul(dr, dr, av, m32);
                V::DataCopy(kv, kkRaw + 4U * kHeads);
                V::Mul(outv, dr, kv, m32);
                V::DataCopy(wPtr + (16U + 4U) * kHeads, outv, m32);
                V::DataCopy(qv, kqRaw + 7U * kHeads);
                V::Mul(outv, dr, qv, m32);
                V::DataCopy(wPtr + (22U + 7U) * kHeads, outv, m32);
            }
            V::DataCopy(wPtr + (8U + 1U) * kHeads, dr, m32);
        }

        // i = 2
        if (nLive > 2U) {
            V::DataCopy(qv, kqRaw + 5U * kHeads);
            V::DataCopy(wPtr + (22U + 5U) * kHeads, qv, m32);
            V::Duplicate(dr, 1.0f, m32);
            if (nLive > 3U) {
                V::DataCopy(av, aPtr + 3U * kHeads);
                V::Mul(dr, dr, av, m32);
                V::DataCopy(kv, kkRaw + 5U * kHeads);
                V::Mul(outv, dr, kv, m32);
                V::DataCopy(wPtr + (16U + 5U) * kHeads, outv, m32);
                V::DataCopy(qv, kqRaw + 8U * kHeads);
                V::Mul(outv, dr, qv, m32);
                V::DataCopy(wPtr + (22U + 8U) * kHeads, outv, m32);
            }
            V::DataCopy(wPtr + (8U + 2U) * kHeads, dr, m32);
        }

        // i = 3
        if (nLive > 3U) {
            V::DataCopy(qv, kqRaw + 9U * kHeads);
            V::DataCopy(wPtr + (22U + 9U) * kHeads, qv, m32);
            V::Duplicate(dr, 1.0f, m32);
            V::DataCopy(wPtr + (8U + 3U) * kHeads, dr, m32);
        }
    }
    PipeBarrier<PIPE_V>();
}

// Per-head FP32 WY block:
//   Input:  partialF[0..2*live*128-1] = kmOutF (row 2*t: k_t^T S0, row 2*t+1: q_t^T S0)
//           partialF[1024..1024+live*128-1] = vHeadF
//           wyCoefF[0..1023] = WY coefficients
//   Output: workF[0..live*128-1] = sq[0..live-1] (y_t)
//           workF[512..512+live*128-1] = delta[0..live-1] (unscaled delta_t)
//           partialF[2048..2048+live*128-1] = dScaled[0..live-1] (dRatEnd[t] * delta_t)
constexpr V::CastTrait kWyH2F = {V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING,
                                 RoundMode::UNKNOWN};
constexpr V::CastTrait kWyF2H = {V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <bool EmitSq, bool EmitDFlat>
__aicore__ inline void WyBlockHeadFused(LocalTensor<half> kmOutH, LocalTensor<half> vHeadH, LocalTensor<float> wyCoefF,
                                        LocalTensor<half> sqAllH, LocalTensor<half> dFlatH, uint32_t hv, uint32_t live)
{
    auto* km = reinterpret_cast<__ubuf__ half*>(kmOutH.GetPhyAddr());
    auto* vh = reinterpret_cast<__ubuf__ half*>(vHeadH.GetPhyAddr());
    auto* cf = reinterpret_cast<__ubuf__ float*>(wyCoefF.GetPhyAddr()) + hv;
    auto* sq = reinterpret_cast<__ubuf__ half*>(sqAllH.GetPhyAddr()) + hv * kWidth;
    auto* df = reinterpret_cast<__ubuf__ half*>(dFlatH.GetPhyAddr());
    const uint16_t nLive = static_cast<uint16_t>(live);

    __VEC_SCOPE__
    {
        auto m64 = V::CreateMask<float>();
        V::RegTensor<half> hTmp;
        V::RegTensor<float> k0, k1, q0, q1, v0, v1, coef;
        V::RegTensor<float> d0_0, d1_0, d0_1, d1_1, d0_2, d1_2, d0, d1;

        for (uint16_t t = 0U; t < nLive; ++t) {
            const uint32_t tu = static_cast<uint32_t>(t);
            const uint32_t kkBase = 16U + (tu * (tu - 1U)) / 2U;
            const uint32_t kqBase = 22U + (tu * (tu + 1U)) / 2U;

            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + t * kHeads);
            V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(hTmp, km + t * 256U);
            V::Cast<float, half, kWyH2F>(k0, hTmp, m64);
            V::Mul(k0, k0, coef, m64);
            V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(hTmp, km + t * 256U + kHalfWidth);
            V::Cast<float, half, kWyH2F>(k1, hTmp, m64);
            V::Mul(k1, k1, coef, m64);
            if constexpr (EmitSq) {
                V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(hTmp, km + t * 256U + kWidth);
                V::Cast<float, half, kWyH2F>(q0, hTmp, m64);
                V::Mul(q0, q0, coef, m64);
                V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(hTmp, km + t * 256U + kWidth + kHalfWidth);
                V::Cast<float, half, kWyH2F>(q1, hTmp, m64);
                V::Mul(q1, q1, coef, m64);
            }

            if (t >= 1U) {
                V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + (kkBase + 0U) * kHeads);
                V::Mula(k0, d0_0, coef, m64);
                V::Mula(k1, d1_0, coef, m64);
                if constexpr (EmitSq) {
                    V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + (kqBase + 0U) * kHeads);
                    V::Mula(q0, d0_0, coef, m64);
                    V::Mula(q1, d1_0, coef, m64);
                }
            }
            if (t >= 2U) {
                V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + (kkBase + 1U) * kHeads);
                V::Mula(k0, d0_1, coef, m64);
                V::Mula(k1, d1_1, coef, m64);
                if constexpr (EmitSq) {
                    V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + (kqBase + 1U) * kHeads);
                    V::Mula(q0, d0_1, coef, m64);
                    V::Mula(q1, d1_1, coef, m64);
                }
            }
            if (t >= 3U) {
                V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + (kkBase + 2U) * kHeads);
                V::Mula(k0, d0_2, coef, m64);
                V::Mula(k1, d1_2, coef, m64);
                if constexpr (EmitSq) {
                    V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + (kqBase + 2U) * kHeads);
                    V::Mula(q0, d0_2, coef, m64);
                    V::Mula(q1, d1_2, coef, m64);
                }
            }

            V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(hTmp, vh + t * kWidth);
            V::Cast<float, half, kWyH2F>(v0, hTmp, m64);
            V::Sub(v0, v0, k0, m64);
            V::DataCopy<half, V::LoadDist::DIST_UNPACK_B16>(hTmp, vh + t * kWidth + kHalfWidth);
            V::Cast<float, half, kWyH2F>(v1, hTmp, m64);
            V::Sub(v1, v1, k1, m64);

            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + (4U + t) * kHeads);
            V::Mul(d0, v0, coef, m64);
            V::Mul(d1, v1, coef, m64);

            if (t == 0U) {
                d0_0 = d0;
                d1_0 = d1;
            } else if (t == 1U) {
                d0_1 = d0;
                d1_1 = d1;
            } else if (t == 2U) {
                d0_2 = d0;
                d1_2 = d1;
            }

            if constexpr (EmitSq) {
                V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + (kqBase + t) * kHeads);
                V::Mula(q0, d0, coef, m64);
                V::Mula(q1, d1, coef, m64);
                V::Cast<half, float, kWyF2H>(hTmp, q0, m64);
                V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(sq + t * kChannels, hTmp, m64);
                V::Cast<half, float, kWyF2H>(hTmp, q1, m64);
                V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(sq + t * kChannels + kHalfWidth, hTmp, m64);
            }
            if constexpr (EmitDFlat) {
                V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + (8U + t) * kHeads);
                V::Mul(v0, d0, coef, m64);
                V::Mul(v1, d1, coef, m64);
                V::Cast<half, float, kWyF2H>(hTmp, v0, m64);
                V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(df + t * kWidth, hTmp, m64);
                V::Cast<half, float, kWyF2H>(hTmp, v1, m64);
                V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(df + t * kWidth + kHalfWidth, hTmp, m64);
            }
        }
    }
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void WyBlockHead(LocalTensor<float> partialF, LocalTensor<float> workF, LocalTensor<float> wyCoefF,
                                   uint32_t hv, uint32_t live)
{
    auto* pf = reinterpret_cast<__ubuf__ float*>(partialF.GetPhyAddr());
    auto* wf = reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr());
    auto* cf = reinterpret_cast<__ubuf__ float*>(wyCoefF.GetPhyAddr()) + hv;
    const uint32_t nLive = live;

    __VEC_SCOPE__
    {
        auto m64 = V::CreateMask<float>();
        V::RegTensor<float> k0, k1, q0, q1, d0, d1, v0, v1, coef;
        _Pragma("nounroll") for (uint32_t t = 0U; t < nLive; ++t)
        {
            const uint32_t kkBase = 16U + (t * (t - 1U)) / 2U;
            const uint32_t kqBase = 22U + (t * (t + 1U)) / 2U;
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + t * kHeads);
            V::DataCopy(k0, pf + t * 256U);
            V::Mul(k0, k0, coef, m64);
            V::DataCopy(k1, pf + t * 256U + kHalfWidth);
            V::Mul(k1, k1, coef, m64);
            V::DataCopy(q0, pf + t * 256U + kWidth);
            V::Mul(q0, q0, coef, m64);
            V::DataCopy(q1, pf + t * 256U + kWidth + kHalfWidth);
            V::Mul(q1, q1, coef, m64);

            _Pragma("nounroll") for (uint32_t i = 0U; i < t; ++i)
            {
                V::DataCopy(d0, wf + 512U + i * kWidth);
                V::DataCopy(d1, wf + 512U + i * kWidth + kHalfWidth);
                V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + (kkBase + i) * kHeads);
                V::Mula(k0, d0, coef, m64);
                V::Mula(k1, d1, coef, m64);
                V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + (kqBase + i) * kHeads);
                V::Mula(q0, d0, coef, m64);
                V::Mula(q1, d1, coef, m64);
            }

            V::DataCopy(v0, pf + 1024U + t * kWidth);
            V::Sub(v0, v0, k0, m64);
            V::DataCopy(v1, pf + 1024U + t * kWidth + kHalfWidth);
            V::Sub(v1, v1, k1, m64);
            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + (4U + t) * kHeads);
            V::Mul(d0, v0, coef, m64);
            V::Mul(d1, v1, coef, m64);
            V::DataCopy(wf + 512U + t * kWidth, d0, m64);
            V::DataCopy(wf + 512U + t * kWidth + kHalfWidth, d1, m64);

            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + (kqBase + t) * kHeads);
            V::Mula(q0, d0, coef, m64);
            V::Mula(q1, d1, coef, m64);
            V::DataCopy(wf + t * kWidth, q0, m64);
            V::DataCopy(wf + t * kWidth + kHalfWidth, q1, m64);

            V::DataCopy<float, V::LoadDist::DIST_BRC_B32>(coef, cf + (8U + t) * kHeads);
            V::Mul(v0, d0, coef, m64);
            V::Mul(v1, d1, coef, m64);
            V::DataCopy(pf + 2048U + t * kWidth, v0, m64);
            V::DataCopy(pf + 2048U + t * kWidth + kHalfWidth, v1, m64);
            V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
        }
    }
    PipeBarrier<PIPE_V>();
}

template <bool WriteAllSlots,
          void (*RunPhase3Fn)(LocalTensor<float>, const GlobalTensor<half>&, const GlobalTensor<half>&,
                              const GlobalTensor<int8_t>&, const GlobalTensor<float>&, uint32_t,
                              const GdnRecurrentFusedTiling&),
          bool SkipStateWrite = false, bool SkipPhase3 = false>
__aicore__ inline void RunWyCubeFp16(GM_ADDR packedQkv, GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR dtBiasAddr,
                                     GM_ADDR negAAddr, GM_ADDR initialState, GM_ADDR length, GM_ADDR committedSlot,
                                     GM_ADDR zAddr, GM_ADDR outGainAddr, GM_ADDR yA8Out, GM_ADDR yScaleOut,
                                     GM_ADDR finalState, const GdnRecurrentFusedTiling& data,
                                     GM_ADDR const * slotAddrs = nullptr)
{
    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    LocalMemAllocator<Hardware::UB> ub;

    auto sL1 = l1.Alloc<TPosition::A1, half, 2U * kBatchElemsH>();      // 256 KiB
    auto aL1H = l1.Alloc<TPosition::A1, half, kCompactHeads * 2048U>(); // 64 KiB
    auto vL1 = l1.Alloc<TPosition::A1, half, kSlots * kChannels>();     // 32 KiB
    auto outL1 = l1.Alloc<TPosition::A1, half, 2U * 2048U>();           // 8 KiB
    auto dsL1 = l1.Alloc<TPosition::A1, half, 2U * kStateSize>();       // 64 KiB
    auto a2L1 = l1.Alloc<TPosition::A1, half, 2U * 2048U>();            // 8 KiB
    auto aL0H = l0a.Alloc<TPosition::A2, half, 3U * 2048U>();           // 12 KiB
    auto bL0H = l0b.Alloc<TPosition::B2, half, 2U * kStateSize>();      // 64 KiB (2-slot ping-pong!)
    auto cL0H = l0c.Alloc<TPosition::CO1, half, kStateSize>();          // 32 KiB
    auto ubF = ub.Alloc<TPosition::VECCALC, float, kUbFloats>();        // 124 KiB

    auto scalarI32 = ubF.ReinterpretCast<int32_t>();
    const DataCopyExtParams wordParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    const DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
    DataCopyPad(scalarI32[0], BindGm<int32_t>(length, 1U), wordParams, padParams);
    DataCopyPad(scalarI32[8], BindGm<int32_t>(committedSlot, 1U), wordParams, padParams);
    SyncP<PIPE_MTE2, PIPE_S>();
    const int32_t liveVal = scalarI32.GetValue(0);
    const int32_t committed = scalarI32.GetValue(8);
    constexpr int32_t kStateSlots = WriteAllSlots ? static_cast<int32_t>(kSlots) : 1;
    if ((liveVal < 1) || (static_cast<uint32_t>(liveVal) > data.tokens) || (committed < 0) ||
        (committed >= kStateSlots)) {
        return;
    }
    const uint32_t live = static_cast<uint32_t>(liveVal);

    const auto qkvGm = BindGm<half>(packedQkv, static_cast<uint64_t>(data.tokens) * kPackedWidth);
    const auto aGm = BindGm<half>(aAddr, static_cast<uint64_t>(data.tokens) * data.gateColumns);
    const auto bGm = BindGm<half>(bAddr, static_cast<uint64_t>(data.tokens) * data.gateColumns);
    const auto dtBiasGm = BindGm<float>(dtBiasAddr, kHeads);
    const auto negAGm = BindGm<float>(negAAddr, kHeads);
    const bool useSplitSlots = (WriteAllSlots && (slotAddrs != nullptr));
    const auto stateGm = BindGm<half>(useSplitSlots ? slotAddrs[committed] : initialState,
                                      static_cast<uint64_t>(useSplitSlots ? 1 : kStateSlots) * kHeads * kStateSize);
    const auto ckptGm = BindGm<half>(useSplitSlots ? slotAddrs[0] : finalState,
                                     static_cast<uint64_t>(useSplitSlots ? 1 : kStateSlots) * kHeads * kStateSize);
    const auto zGm = BindGm<half>(zAddr, static_cast<uint64_t>(data.tokens) * kChannels);
    const auto gainGm = BindGm<half>(outGainAddr, kWidth);
    const auto yA8Gm = BindGm<int8_t>(yA8Out, static_cast<uint64_t>(data.tokens) * kChannels);
    const auto yScaleGm = BindGm<float>(yScaleOut, data.tokens);

    auto wyCoefF = ubF[8192]; // 1024 floats = 4 KiB, preserved across Phase 1 -> Phase 2

    // Phase 1: QKV split + L2-norm + Gate beta/decay + WY table + aL1H pack + batch-0 S prefetch.
    {
        auto ubH = ubF.ReinterpretCast<half>();
        auto qkUb = ubH[0];           // 16384 halfs = 32 KiB (ubF[0..8191])
        auto vUb = ubH[32768];        // 16384 halfs = 32 KiB (ubF[16384..24575])
        auto rstdUb = ubF[24576];     // 256 floats
        auto gateA = ubH[49664];      // 256 halfs
        auto gateB = ubH[49920];      // 256 halfs
        auto dt64 = ubF[25088];       // 64 floats
        auto alpha64 = ubF[25152];    // 64 floats
        auto betaUb = ubF[25216];     // 128 floats
        auto alphaUb = ubF[25344];    // 128 floats
        auto dotScratch = ubF[25600]; // 512 floats

        constexpr uint16_t kHalfRowBlocks = static_cast<uint16_t>((kChannels * sizeof(half)) / 32U);
        const DataCopyParams stridedQkv{static_cast<uint16_t>(live), kHalfRowBlocks, kHalfRowBlocks, 0U};
        const uint16_t gateBlocks = static_cast<uint16_t>((kHeads * sizeof(half)) / 32U);
        const uint16_t gateGap = static_cast<uint16_t>(((data.gateColumns - kHeads) * sizeof(half)) / 32U);
        const DataCopyParams stridedGate{static_cast<uint16_t>(live), gateBlocks, gateGap, 0U};
        const uint32_t betaCol = data.gateColumns - kHeads;

        SyncP<PIPE_S, PIPE_MTE2>();
        DataCopy(qkUb, qkvGm[0], stridedQkv);
        DataCopy(vUb, qkvGm[kChannels], stridedQkv);
        DataCopy(gateA, aGm[0], stridedGate);
        DataCopy(gateB, bGm[betaCol], stridedGate);
        DataCopy(dt64[0], dtBiasGm, kHeads);
        DataCopy(dt64[kHeads], dtBiasGm, kHeads);
        DataCopy(alpha64[0], negAGm, kHeads);
        DataCopy(alpha64[kHeads], negAGm, kHeads);
        SyncP<PIPE_MTE2, PIPE_MTE3>();
        CopyUbToL1Fast(vL1, vUb, static_cast<uint16_t>((live * kChannels * sizeof(half)) / 32U));
        SyncP<PIPE_MTE2, PIPE_V>();

        // Launch initial 2-slot double-buffered S GM->L1 prefetch (2 x 256 KiB on dav-l300) overlapped with Phase 1!
        const uint64_t commBaseH = useSplitSlots ? 0ULL : (static_cast<uint64_t>(committed) * kHeads * kStateSize);
        CopyGmToL1Batch(sL1[0], stateGm[commBaseH]);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        CopyGmToL1Batch(sL1[kBatchElemsH], stateGm[commBaseH + kBatchElemsH]);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);

        NormalizeQkUnitGain(qkUb, rstdUb, static_cast<uint16_t>(live * 2U * kCompactHeads));
        ComputeGateBetaDecayExp(gateA, gateB, dt64, alpha64, betaUb, alphaUb, live);
        PipeBarrier<PIPE_V>();

        // Repack Q[live, 2048] & K[live, 2048] into contiguous qF32 (ubF[9216..17407]) & kF32 (ubF[17408..25599])?
        // Note: betaUb/alphaUb are at ubF[25216..25471], so place qF32 at ubF[9216] (8192f) and kF32 at ubF[17408]
        // (7808? No, 8192f ends at 25600 -> overlaps betaUb at 25216!). Instead, copy betaUb/alphaUb to
        // ubF[25600..25855] and dotScratch to ubF[26000]!
        auto betaSave = ubF[25600];
        auto alphaSave = ubF[25728];
        auto dotBuf = ubF[26112];
        Adds(betaSave, betaUb, 0.0f, kSlots * kHeads);
        Adds(alphaSave, alphaUb, 0.0f, kSlots * kHeads);
        PipeBarrier<PIPE_V>();

        // Wait for vUb -> vL1 MTE3 transfer before qF32/kF32 reuse ubF[16384..24575] (vUb)!
        SyncP<PIPE_MTE3, PIPE_V>();

        auto qF32 = ubF[9216];                               // 8192 floats = 32 KiB (ubF[9216..17407])
        auto kF32 = ubF[17408];                              // 8192 floats = 32 KiB (ubF[17408..25599])
        constexpr uint32_t kHalfCh = kCompactHeads * kWidth; // 2048
        for (uint32_t t = 0U; t < live; ++t) {
            Cast(qF32[t * kHalfCh], qkUb[t * kChannels], RoundMode::CAST_NONE, kHalfCh);
            Cast(kF32[t * kHalfCh], qkUb[t * kChannels + kHalfCh], RoundMode::CAST_NONE, kHalfCh);
        }
        PipeBarrier<PIPE_V>();
        Muls(qF32, qF32, kInvRootWidth * data.queryScale, live * kHalfCh);
        Muls(kF32, kF32, kInvRootWidth, live * kHalfCh);
        PipeBarrier<PIPE_V>();

        BuildWyTable(qF32, kF32, betaSave, alphaSave, wyCoefF, dotBuf, live);

        // Cast scaled Q, K back to FP16 in qkUb[0..8191] (Q) and qkUb[8192..16383] (K)
        Cast(qkUb[0], qF32, RoundMode::CAST_NONE, live * kHalfCh);
        Cast(qkUb[kSlots * kHalfCh], kF32, RoundMode::CAST_NONE, live * kHalfCh);
        PipeBarrier<PIPE_V>();

        // Pack aL1H[0..32767] (16 compact heads x [k_0, q_0 .. k_3, q_3] in FRACTAL_ZZ)
        auto packUb = ubH[18432]; // 16384 halfs = 32 KiB (ubF[9216..17407])
        for (uint32_t halfG = 0U; halfG < 2U; ++halfG) {
            Duplicate(packUb, static_cast<half>(0.0f), 16384);
            PipeBarrier<PIPE_V>();
            auto* qSrcAll = reinterpret_cast<__ubuf__ half*>(qkUb[halfG * 1024U].GetPhyAddr());
            auto* kSrcAll = reinterpret_cast<__ubuf__ half*>(qkUb[kSlots * kHalfCh + halfG * 1024U].GetPhyAddr());
            auto* aDst = reinterpret_cast<__ubuf__ half*>(packUb.GetPhyAddr());
            const uint16_t nLive = static_cast<uint16_t>(live);
            __VEC_SCOPE__
            {
                uint32_t cnt16 = 16U;
                auto m16 = V::UpdateMask<half>(cnt16);
                V::RegTensor<half> vk, vq;
                _Pragma("nounroll") for (uint16_t t = 0U; t < nLive; ++t)
                {
                    const uint32_t tOff = static_cast<uint32_t>(t) * kHalfCh;
                    const uint32_t rOff = static_cast<uint32_t>(t) * 32U;
                    _Pragma("nounroll") for (uint16_t j = 0U; j < 8U; ++j)
                    {
                        _Pragma("nounroll") for (uint16_t k1 = 0U; k1 < 8U; ++k1)
                        {
                            const uint32_t srcOff = tOff + static_cast<uint32_t>(j) * kWidth +
                                                    static_cast<uint32_t>(k1) * 16U;
                            V::DataCopy(vk, kSrcAll + srcOff);
                            V::DataCopy(vq, qSrcAll + srcOff);
                            auto* dst = aDst + static_cast<uint32_t>(j) * 2048U + static_cast<uint32_t>(k1) * 256U +
                                        rOff;
                            V::DataCopy(dst, vk, m16);
                            V::DataCopy(dst + 16U, vq, m16);
                        }
                    }
                }
            }
            SyncP<PIPE_V, PIPE_MTE3>();
            CopyUbToL1Fast(aL1H[halfG * 16384U], packUb, 1024U);
            SyncP<PIPE_MTE3, PIPE_V>();
        }
        SyncP<PIPE_MTE3, PIPE_MTE1>();
    }

    // Phase 2: 32-head Dual-Pass Cube + FP32 WY + FRACTAL_ZN FP16 State Update.
    {
        auto ubH = ubF.ReinterpretCast<half>();
        auto sqAllH = ubH[0];    // 16384 halfs = 32 KiB (ubF[0..8191], preserved for Phase 3!)
        auto smH = ubH[18432];   // 16384 halfs = 32 KiB (ubF[9216..17407])
        auto dsH = ubH[34816];   // 8192 halfs = 16 KiB (ubF[17408..21503])
        auto workF = ubF[21504]; // 4096 floats = 16 KiB
        auto workH = workF.ReinterpretCast<half>();
        auto partialF = ubF[25600]; // 4096 floats = 16 KiB
        auto partialH = partialF.ReinterpretCast<half>();

        auto kmOut = workH[0];     // 1024 halfs
        auto vHead = workH[1024];  // 512 halfs
        auto dHMat = workH[2048];  // 2048 halfs
        auto a2Ub = workH[4096];   // 2048 halfs
        auto dFlatH = partialH[0]; // 512 halfs (live x 128), disjoint from partialF[2048] & workF[512]!

        uint64_t trSrcList[16], trDstList[16];
        for (uint32_t r = 0U; r < 16U; ++r) {
            trSrcList[r] = static_cast<uint64_t>(dHMat[r * 16U].GetPhyAddr());
            trDstList[r] = static_cast<uint64_t>(a2Ub[r * 16U].GetPhyAddr());
        }
        const TransDataTo5HDParams trP{false, false, 8U, 16U, 16U};
        const CopyRepeatParams cpRow0P{1U, 1U, 16U, 1U};

        LoadData2DParams lpA8{};
        lpA8.startIndex = 0;
        lpA8.repeatTimes = 8;
        lpA8.srcStride = 1;
        lpA8.dstGap = 0;
        lpA8.ifTranspose = false;

        LoadData2dTransposeParams lpB8T{};
        lpB8T.startIndex = 0;
        lpB8T.repeatTimes = 8;
        lpB8T.srcStride = 1;
        lpB8T.dstGap = 0;
        lpB8T.dstFracGap = 0;

        MmadParams mmP1{};
        mmP1.m = 16;
        mmP1.n = 128;
        mmP1.k = 128;
        mmP1.cmatrixInitVal = true;

        MmadParams mmP2{};
        mmP2.m = 128;
        mmP2.n = 128;
        mmP2.k = 16;
        mmP2.cmatrixInitVal = true;

        FixpipeParamsV220 fpP1{};
        fpP1.mSize = static_cast<uint16_t>(2U * live);
        fpP1.nSize = 128;
        fpP1.srcStride = 16;
        fpP1.dstStride = 128;
        fpP1.ndNum = 1;
        fpP1.quantPre = QuantMode_t::NoQuant;

        FixpipeParamsV220 fpP2{};
        fpP2.mSize = 128;
        fpP2.nSize = 128;
        fpP2.srcStride = 128;
        fpP2.dstStride = 2048;
        fpP2.ndNum = 0;
        fpP2.quantPre = QuantMode_t::NoQuant;

        const uint64_t commBaseH = useSplitSlots ? 0ULL : (static_cast<uint64_t>(committed) * kHeads * kStateSize);

        if constexpr (!WriteAllSlots) {
            // Wave 4 P2: 2-slot 8-head (256 KiB) double-buffered S prefetch (dav-l300) +
            //            disjoint Pass1/Pass2 bL0H + async MTE3 + double-buffered 32 KiB DRAIN_S_NEW!
            if constexpr (SkipStateWrite) {
                // Fast Read-Only Speculate Pass: 1R + 0W + 2x256 KiB S double-buffer + 64 KiB bL0H ping-pong + odd-head
                // aL0H reuse!
                SyncP<PIPE_V, PIPE_S>();
                set_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                LoadData(aL0H[0], aL1H[0], lpA8);
                LoadL1ToL0B32K(bL0H[0], sL1[0]);
                SyncP<PIPE_MTE1, PIPE_M>();
                Mmad(cL0H, aL0H[0], bL0H[0], mmP1);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                SyncP<PIPE_M, PIPE_FIX>();
                Fixpipe<half, half, CFG_ROW_MAJOR>(outL1[0], cL0H, fpP1);
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);

                for (uint32_t batch = 0U; batch < kNumBatches; ++batch) {
                    const uint32_t bp = batch & 1U;
                    const uint32_t bn = bp ^ 1U;
                    for (uint32_t loc = 0U; loc < kBatchHeads; ++loc) {
                        const uint32_t hv = batch * kBatchHeads + loc;
                        const uint32_t p1p = hv & 1U;
                        const uint32_t p1n = p1p ^ 1U;

                        WaitEv<PIPE_FIX, PIPE_MTE1>(p1p);
                        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
                        CopyL1ToUbFast(kmOut, outL1[p1p * 2048U], static_cast<uint16_t>(live * 16U));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                        copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(vHead.GetPhyAddr()),
                                          reinterpret_cast<__cbuf__ void*>(vL1[hv * kWidth].GetPhyAddr()), 0,
                                          static_cast<uint16_t>(live), 8U, 248U, 0);
#else
                        DataCopy(vHead, vL1[hv * kWidth], DataCopyParams{static_cast<uint16_t>(live), 8U, 248U, 0U});
#endif
                        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);

                        if (loc + 1U < kBatchHeads) {
                            const uint32_t nhv = hv + 1U;
                            const uint32_t nbSlot = nhv & 1U;
                            if (nbSlot == 1U) {
                                // Odd head shares exact same hk = hv >> 1U -> reuse aL0H[0], load into
                                // bL0H[kStateSize]!
                                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                                LoadL1ToL0B32K(bL0H[kStateSize], sL1[bp * kBatchElemsH + (loc + 1U) * kStateSize]);
                                if ((loc + 1U == kBatchHeads - 1U) && (batch + 2U < kNumBatches)) {
                                    SetEv<PIPE_MTE1, PIPE_MTE2>(bp);
                                    WaitEv<PIPE_MTE1, PIPE_MTE2>(bp);
                                    CopyGmToL1Batch(
                                        sL1[bp * kBatchElemsH],
                                        stateGm[commBaseH + static_cast<uint64_t>(batch + 2U) * kBatchElemsH]);
                                    SetEv<PIPE_MTE2, PIPE_MTE1>(bp);
                                }
                                SyncP<PIPE_MTE1, PIPE_M>();
                                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                                Mmad(cL0H, aL0H[0], bL0H[kStateSize], mmP1);
                                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                            } else {
                                const uint32_t nhk = nhv >> 1U;
                                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                                LoadData(aL0H[0], aL1H[nhk * 2048U], lpA8);
                                LoadL1ToL0B32K(bL0H[0], sL1[bp * kBatchElemsH + (loc + 1U) * kStateSize]);
                                SyncP<PIPE_MTE1, PIPE_M>();
                                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                                Mmad(cL0H, aL0H[0], bL0H[0], mmP1);
                                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                            }
                            SyncP<PIPE_M, PIPE_FIX>();
                            Fixpipe<half, half, CFG_ROW_MAJOR>(outL1[p1n * 2048U], cL0H, fpP1);
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            SetEv<PIPE_FIX, PIPE_MTE1>(p1n);
                        } else if (batch + 1U < kNumBatches) {
                            WaitEv<PIPE_MTE2, PIPE_MTE1>(bn);
                            const uint32_t nhk0 = ((batch + 1U) * kBatchHeads) >> 1U;
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                            LoadData(aL0H[0], aL1H[nhk0 * 2048U], lpA8);
                            LoadL1ToL0B32K(bL0H[0], sL1[bn * kBatchElemsH]);
                            SyncP<PIPE_MTE1, PIPE_M>();
                            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            Mmad(cL0H, aL0H[0], bL0H[0], mmP1);
                            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                            SyncP<PIPE_M, PIPE_FIX>();
                            Fixpipe<half, half, CFG_ROW_MAJOR>(outL1[p1n * 2048U], cL0H, fpP1);
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            SetEv<PIPE_FIX, PIPE_MTE1>(p1n);
                        }

                        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
                        WyBlockHeadFused<true, false>(kmOut, vHead, wyCoefF, sqAllH, dFlatH, hv, live);
                        set_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
                    }
                }
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
                PipeBarrier<PIPE_ALL>();
            } else {
                // Wave 4 P2 Commit Pass:
                //   - 2x 256 KiB (8-head) S double-buffer prefetch (4 bursts instead of 16)
                //   - Disjoint bL0H: Pass 1 uses bL0H[0] (EVENT_ID4), Pass 2 uses bL0H[kStateSize + p2c*2048]
                //   (EVENT_ID5/6)
                //   - Odd-head aL0H[0] reuse in Pass 1
                //   - Async MTE3->V for a2Ub (zero wait on previous head's 32 KiB GM drain before WY)
                //   - When SkipPhase3=true, double-buffered 32 KiB smBuf[0/1] (reusing unused sqAllH) + single 32 KiB
                //   GM write burst!
                SyncP<PIPE_V, PIPE_S>();
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
                set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID1);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID2);
                set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID3);
                set_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
                set_flag(PIPE_V, PIPE_MTE1, EVENT_ID1);
                set_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
                set_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);
                set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID2);
                set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID3);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);

#define GDN_DRAIN_HEAD(PHV, PL1OFF)                                                                       \
    do {                                                                                                  \
        const uint32_t _phv = (PHV);                                                                      \
        const uint32_t _pl1Off = (PL1OFF);                                                                \
        const uint32_t _p2p = _phv & 1U;                                                                  \
        const uint32_t _evDs = 2U + _p2p;                                                                 \
        const uint32_t _dsOff = _p2p * kStateSize;                                                        \
        if constexpr (SkipPhase3) {                                                                       \
            auto _curSm = (_p2p == 0U) ? smH : sqAllH;                                                    \
            WaitEv<PIPE_V, PIPE_MTE1>(_p2p);                                                              \
            WaitEv<PIPE_MTE3, PIPE_MTE1>(_p2p);                                                           \
            CopyL1ToUbFast(_curSm[0], sL1[_pl1Off], 512U);                                                \
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);                                                       \
            CopyL1ToUbFast(_curSm[8192], sL1[_pl1Off + 8192U], 512U);                                     \
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);                                                       \
            if ((_phv & (kBatchHeads - 1U)) == (kBatchHeads - 1U)) {                                      \
                const uint32_t _pb = _phv / kBatchHeads;                                                  \
                const uint32_t _pbp = _pb & 1U;                                                           \
                if (_pb + 2U < kNumBatches) {                                                             \
                    SetEv<PIPE_MTE1, PIPE_MTE2>(_pbp);                                                    \
                    WaitEv<PIPE_MTE1, PIPE_MTE2>(_pbp);                                                   \
                    CopyGmToL1Batch(sL1[_pbp * kBatchElemsH],                                             \
                                    stateGm[commBaseH + static_cast<uint64_t>(_pb + 2U) * kBatchElemsH]); \
                    SetEv<PIPE_MTE2, PIPE_MTE1>(_pbp);                                                    \
                }                                                                                         \
            }                                                                                             \
            const half _cDecH = static_cast<half>(wyCoefF.GetValue((live - 1U) * kHeads + _phv));         \
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);                                                      \
            Muls(_curSm[0], _curSm[0], _cDecH, 8192);                                                     \
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);                                                      \
            Muls(_curSm[8192], _curSm[8192], _cDecH, 8192);                                               \
            WaitEv<PIPE_FIX, PIPE_MTE1>(_evDs);                                                           \
            wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);                                                      \
            CopyL1ToUbFast(dsH[0], dsL1[_dsOff], 512U);                                                   \
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);                                                       \
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);                                                      \
            PipeBarrier<PIPE_V>();                                                                        \
            Add(_curSm[0], _curSm[0], dsH[0], 8192);                                                      \
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);                                                       \
            wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);                                                      \
            CopyL1ToUbFast(dsH[0], dsL1[_dsOff + 8192U], 512U);                                           \
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID5);                                                       \
            SetEv<PIPE_MTE1, PIPE_FIX>(_evDs);                                                            \
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID5);                                                      \
            PipeBarrier<PIPE_V>();                                                                        \
            Add(_curSm[8192], _curSm[8192], dsH[0], 8192);                                                \
            SetEv<PIPE_V, PIPE_MTE1>(_p2p);                                                               \
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);                                                       \
            SetEv<PIPE_V, PIPE_MTE3>(_p2p);                                                               \
            WaitEv<PIPE_V, PIPE_MTE3>(_p2p);                                                              \
            DataCopy(ckptGm[static_cast<uint64_t>(_phv) * kStateSize], _curSm[0], 16384U);                \
            SetEv<PIPE_MTE3, PIPE_MTE1>(_p2p);                                                            \
        } else {                                                                                          \
            wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);                                                      \
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);                                                   \
            CopyL1ToUbFast(smH[0], sL1[_pl1Off], 512U);                                                   \
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);                                                       \
            wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID1);                                                      \
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID1);                                                   \
            CopyL1ToUbFast(smH[8192], sL1[_pl1Off + 8192U], 512U);                                        \
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);                                                       \
            if ((_phv & (kBatchHeads - 1U)) == (kBatchHeads - 1U)) {                                      \
                const uint32_t _pb = _phv / kBatchHeads;                                                  \
                const uint32_t _pbp = _pb & 1U;                                                           \
                if (_pb + 2U < kNumBatches) {                                                             \
                    SetEv<PIPE_MTE1, PIPE_MTE2>(_pbp);                                                    \
                    WaitEv<PIPE_MTE1, PIPE_MTE2>(_pbp);                                                   \
                    CopyGmToL1Batch(sL1[_pbp * kBatchElemsH],                                             \
                                    stateGm[commBaseH + static_cast<uint64_t>(_pb + 2U) * kBatchElemsH]); \
                    SetEv<PIPE_MTE2, PIPE_MTE1>(_pbp);                                                    \
                }                                                                                         \
            }                                                                                             \
            const half _cDecH = static_cast<half>(wyCoefF.GetValue((live - 1U) * kHeads + _phv));         \
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);                                                      \
            Muls(smH[0], smH[0], _cDecH, 8192);                                                           \
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);                                                      \
            Muls(smH[8192], smH[8192], _cDecH, 8192);                                                     \
            WaitEv<PIPE_FIX, PIPE_MTE1>(_evDs);                                                           \
            wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);                                                      \
            CopyL1ToUbFast(dsH[0], dsL1[_dsOff], 512U);                                                   \
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);                                                       \
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID4);                                                      \
            PipeBarrier<PIPE_V>();                                                                        \
            Add(smH[0], smH[0], dsH[0], 8192);                                                            \
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);                                                       \
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);                                                       \
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);                                                       \
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);                                                      \
            DataCopy(ckptGm[static_cast<uint64_t>(_phv) * kStateSize], smH[0], 8192U);                    \
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);                                                    \
            wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);                                                      \
            CopyL1ToUbFast(dsH[0], dsL1[_dsOff + 8192U], 512U);                                           \
            set_flag(PIPE_MTE1, PIPE_V, EVENT_ID5);                                                       \
            SetEv<PIPE_MTE1, PIPE_FIX>(_evDs);                                                            \
            wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID5);                                                      \
            PipeBarrier<PIPE_V>();                                                                        \
            Add(smH[8192], smH[8192], dsH[0], 8192);                                                      \
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID1);                                                       \
            set_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);                                                       \
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);                                                       \
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);                                                      \
            DataCopy(ckptGm[static_cast<uint64_t>(_phv) * kStateSize + 8192U], smH[8192], 8192U);         \
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID1);                                                    \
        }                                                                                                 \
    } while (0)

                // Wait for batch 0 S[0..7] in sL1[0] (batch 1 already in flight from Phase 1!)
                wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

                // Prime Pass-1(hv=0) -> outL1[0]
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                LoadData(aL0H[0], aL1H[0], lpA8);
                LoadL1ToL0B32K(bL0H[0], sL1[0]);
                SyncP<PIPE_MTE1, PIPE_M>();
                Mmad(cL0H, aL0H[0], bL0H[0], mmP1);
                set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                SyncP<PIPE_M, PIPE_FIX>();
                Fixpipe<half, half, CFG_ROW_MAJOR>(outL1[0], cL0H, fpP1);
                set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);

                uint32_t prevL1HeadOff = 0U;
                for (uint32_t batch = 0U; batch < kNumBatches; ++batch) {
                    const uint32_t bp = batch & 1U;
                    const uint32_t bn = bp ^ 1U;
                    for (uint32_t loc = 0U; loc < kBatchHeads; ++loc) {
                        const uint32_t hv = batch * kBatchHeads + loc;
                        const uint32_t hk = hv >> 1U;
                        const uint32_t p1p = hv & 1U;
                        const uint32_t p1n = p1p ^ 1U;
                        const uint32_t l1HeadOff = bp * kBatchElemsH + loc * kStateSize;

                        // 1) Bring Pass-1(hv) kmOut + vHead -> workH[0..1535]
                        WaitEv<PIPE_FIX, PIPE_MTE1>(p1p);
                        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
                        CopyL1ToUbFast(kmOut, outL1[p1p * 2048U], static_cast<uint16_t>(live * 16U));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                        copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(vHead.GetPhyAddr()),
                                          reinterpret_cast<__cbuf__ void*>(vL1[hv * kWidth].GetPhyAddr()), 0,
                                          static_cast<uint16_t>(live), 8U, 248U, 0);
#else
                        DataCopy(vHead, vL1[hv * kWidth], DataCopyParams{static_cast<uint16_t>(live), 8U, 248U, 0U});
#endif
                        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);

                        // 2) Launch Pass-1(hv+1) -> outL1[p1n] overlapped with WY(hv) & DRAIN(hv-1)
                        //    (bL0H[0] is exclusive to Pass 1; odd head reuses aL0H[0]!)
                        if (loc + 1U < kBatchHeads) {
                            const uint32_t nhv = hv + 1U;
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                            if ((nhv & 1U) == 0U) {
                                LoadData(aL0H[0], aL1H[(nhv >> 1U) * 2048U], lpA8);
                            }
                            LoadL1ToL0B32K(bL0H[0], sL1[bp * kBatchElemsH + (loc + 1U) * kStateSize]);
                            SyncP<PIPE_MTE1, PIPE_M>();
                            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            Mmad(cL0H, aL0H[0], bL0H[0], mmP1);
                            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                            SyncP<PIPE_M, PIPE_FIX>();
                            Fixpipe<half, half, CFG_ROW_MAJOR>(outL1[p1n * 2048U], cL0H, fpP1);
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            SetEv<PIPE_FIX, PIPE_MTE1>(p1n);
                        } else if (batch + 1U < kNumBatches) {
                            WaitEv<PIPE_MTE2, PIPE_MTE1>(bn);
                            const uint32_t nhk0 = ((batch + 1U) * kBatchHeads) >> 1U;
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                            LoadData(aL0H[0], aL1H[nhk0 * 2048U], lpA8);
                            LoadL1ToL0B32K(bL0H[0], sL1[bn * kBatchElemsH]);
                            SyncP<PIPE_MTE1, PIPE_M>();
                            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            Mmad(cL0H, aL0H[0], bL0H[0], mmP1);
                            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                            SyncP<PIPE_M, PIPE_FIX>();
                            Fixpipe<half, half, CFG_ROW_MAJOR>(outL1[p1n * 2048U], cL0H, fpP1);
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            SetEv<PIPE_FIX, PIPE_MTE1>(p1n);
                        }

                        // 3) Register-resident FP32 WY + direct Cast sq/dFlat + TransDataTo5HD -> a2Ub
                        // (workH[4096..6143])
                        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
                        WyBlockHeadFused<!SkipPhase3, true>(kmOut, vHead, wyCoefF, sqAllH, dFlatH, hv, live);
                        Duplicate(dHMat, static_cast<half>(0.0f), 2048);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t t = 0U; t < live; ++t) {
                            Copy(dHMat[t * 32U], dFlatH[t * kWidth], 16, 8, cpRow0P);
                        }
                        // kmOut/vHead (workH[0..1535]) are now free for hv+1!
                        set_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
                        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                        PipeBarrier<PIPE_V>();
                        TransDataTo5HD<half>(trDstList, trSrcList, trP);

                        const uint32_t p2c = hv & 1U;
                        const uint32_t evDsCur = 2U + p2c;
                        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
                        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
                        WaitEv<PIPE_MTE1, PIPE_MTE3>(evDsCur);
                        CopyUbToL1Fast(a2L1[p2c * 2048U], a2Ub, 128U);
                        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID2);
                        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID2);

                        // 4) Launch Pass-2(hv) into disjoint aL0H[2048+p2c*2048] / bL0H[kStateSize+p2c*2048] /
                        // dsL1[p2c]
                        WaitEv<PIPE_MTE1, PIPE_FIX>(evDsCur);
                        if (p2c == 0U) {
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                        } else {
                            wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
                        }
                        LoadData(aL0H[2048U + p2c * 2048U], a2L1[p2c * 2048U], lpA8);
                        SetEv<PIPE_MTE1, PIPE_MTE3>(evDsCur);
                        LoadDataWithTranspose(bL0H[kStateSize + p2c * 2048U], aL1H[hk * 2048U], lpB8T);
                        SyncP<PIPE_MTE1, PIPE_M>();
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                        Mmad(cL0H, aL0H[2048U + p2c * 2048U], bL0H[kStateSize + p2c * 2048U], mmP2);
                        if (p2c == 0U) {
                            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                        } else {
                            set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
                        }
                        SyncP<PIPE_M, PIPE_FIX>();
                        Fixpipe<half, half, CFG_NZ>(dsL1[p2c * kStateSize], cL0H, fpP2);
                        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                        SetEv<PIPE_FIX, PIPE_MTE1>(evDsCur);

                        // 5) 1-Head Pipelined Drain of hv-1 IN PARALLEL with Cube+Fixpipe of Pass-2(hv)!
                        if (hv > 0U) {
                            GDN_DRAIN_HEAD(hv - 1U, prevL1HeadOff);
                        }
                        prevL1HeadOff = l1HeadOff;
                    }
                }
                GDN_DRAIN_HEAD(kHeads - 1U, prevL1HeadOff);
#undef GDN_DRAIN_HEAD

                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
                wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
                wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID0);
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID1);
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
                wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID1);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
                wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID2);
                wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID3);
                wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID2);
                wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID3);
                PipeBarrier<PIPE_ALL>();
            }
        } else {
            // Variant B1: 1-read + 4-write (5.0 MiB/layer)
            SyncP<PIPE_V, PIPE_S>();
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

            LoadData(aL0H[0], aL1H[0], lpA8);
            LoadL1ToL0B32K(bL0H[0], sL1[0]);
            SyncP<PIPE_MTE1, PIPE_M>();
            Mmad(cL0H, aL0H[0], bL0H[0], mmP1);
            SyncP<PIPE_M, PIPE_FIX>();
            Fixpipe<half, half, CFG_ROW_MAJOR>(outL1[0], cL0H, fpP1);
            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);

            for (uint32_t batch = 0U; batch < kNumBatches; ++batch) {
                const uint32_t bp = batch & 1U;
                const uint32_t bn = bp ^ 1U;

                for (uint32_t loc = 0U; loc < kBatchHeads; ++loc) {
                    const uint32_t hv = batch * kBatchHeads + loc;
                    const uint32_t hk = hv >> 1U;
                    const uint32_t p1p = hv & 1U;
                    const uint32_t p1n = p1p ^ 1U;
                    const uint32_t l1HeadOff = bp * kBatchElemsH + loc * kStateSize;

                    WaitEv<PIPE_FIX, PIPE_MTE1>(p1p);
                    CopyL1ToUbFast(kmOut, outL1[p1p * 2048U], static_cast<uint16_t>(live * 16U));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(vHead.GetPhyAddr()),
                                      reinterpret_cast<__cbuf__ void*>(vL1[hv * kWidth].GetPhyAddr()), 0,
                                      static_cast<uint16_t>(live), 8U, 248U, 0);
#else
                    DataCopy(vHead, vL1[hv * kWidth], DataCopyParams{static_cast<uint16_t>(live), 8U, 248U, 0U});
#endif
                    set_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);

                    CopyL1ToUbFast(smH[0], sL1[l1HeadOff], 512U);
                    set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
                    CopyL1ToUbFast(smH[8192], sL1[l1HeadOff + 8192U], 512U);
                    set_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);

                    if (loc + 1U < kBatchHeads) {
                        const uint32_t nhk = (hv + 1U) >> 1U;
                        LoadData(aL0H[0], aL1H[nhk * 2048U], lpA8);
                        LoadL1ToL0B32K(bL0H[0], sL1[bp * kBatchElemsH + (loc + 1U) * kStateSize]);
                        SyncP<PIPE_MTE1, PIPE_M>();
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                        Mmad(cL0H, aL0H[0], bL0H[0], mmP1);
                        SyncP<PIPE_M, PIPE_FIX>();
                        Fixpipe<half, half, CFG_ROW_MAJOR>(outL1[p1n * 2048U], cL0H, fpP1);
                        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                        SetEv<PIPE_FIX, PIPE_MTE1>(p1n);
                    } else {
                        if (batch + 2U < kNumBatches) {
                            set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
                            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
                            CopyGmToL1Batch(sL1[bp * kBatchElemsH],
                                            stateGm[commBaseH + static_cast<uint64_t>(batch + 2U) * kBatchElemsH]);
                            SetEv<PIPE_MTE2, PIPE_MTE1>(bp);
                        }
                        if (batch + 1U < kNumBatches) {
                            WaitEv<PIPE_MTE2, PIPE_MTE1>(bn);
                            const uint32_t nhk0 = ((batch + 1U) * kBatchHeads) >> 1U;
                            LoadData(aL0H[0], aL1H[nhk0 * 2048U], lpA8);
                            LoadL1ToL0B32K(bL0H[0], sL1[bn * kBatchElemsH]);
                            SyncP<PIPE_MTE1, PIPE_M>();
                            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            Mmad(cL0H, aL0H[0], bL0H[0], mmP1);
                            SyncP<PIPE_M, PIPE_FIX>();
                            Fixpipe<half, half, CFG_ROW_MAJOR>(outL1[p1n * 2048U], cL0H, fpP1);
                            set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                            SetEv<PIPE_FIX, PIPE_MTE1>(p1n);
                        }
                    }

                    wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
                    Cast(partialF[0], kmOut, RoundMode::CAST_NONE, static_cast<int32_t>(live * 256U));
                    Cast(partialF[1024], vHead, RoundMode::CAST_NONE, static_cast<int32_t>(live * 128U));
                    PipeBarrier<PIPE_V>();
                    WyBlockHead(partialF, workF, wyCoefF, hv, live);

                    if constexpr (!SkipPhase3) {
                        for (uint32_t t = 0U; t < live; ++t) {
                            Cast(sqAllH[t * kChannels + hv * kWidth], workF[t * kWidth], RoundMode::CAST_NONE, kWidth);
                        }
                    }

                    Cast(dFlatH[0], workF[512], RoundMode::CAST_NONE, static_cast<int32_t>(live * kWidth));
                    PipeBarrier<PIPE_V>();
                    wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID1);

                    for (uint32_t t = 0U; t < live; ++t) {
                        Duplicate(dHMat, static_cast<half>(0.0f), 2048);
                        PipeBarrier<PIPE_V>();
                        Copy(dHMat[t * 32U], dFlatH[t * kWidth], 16, 8, cpRow0P);
                        PipeBarrier<PIPE_V>();
                        TransDataTo5HD<half>(trDstList, trSrcList, trP);
                        SyncP<PIPE_V, PIPE_MTE3>();
                        CopyUbToL1Fast(a2L1[0], a2Ub, 128U);
                        SyncP<PIPE_MTE3, PIPE_MTE1>();

                        LoadData(aL0H[2048], a2L1[0], lpA8);
                        LoadDataWithTranspose(bL0H[0], aL1H[hk * 2048U], lpB8T);
                        SyncP<PIPE_MTE1, PIPE_M>();
                        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                        Mmad(cL0H, aL0H[2048], bL0H[0], mmP2);
                        SyncP<PIPE_M, PIPE_FIX>();
                        Fixpipe<half, half, CFG_NZ>(dsL1[0], cL0H, fpP2);
                        set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
                        set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID2);

                        const half alphaH = static_cast<half>(wyCoefF.GetValue((12U + t) * kHeads + hv));
                        Muls(smH[0], smH[0], alphaH, 8192);
                        Muls(smH[8192], smH[8192], alphaH, 8192);

                        const uint64_t dstOff = useSplitSlots ? (static_cast<uint64_t>(hv) * kStateSize) :
                                                                ((static_cast<uint64_t>(t) * kHeads + hv) * kStateSize);
                        const auto dstGm = useSplitSlots ?
                                               BindGm<half>(slotAddrs[t], static_cast<uint64_t>(kHeads) * kStateSize) :
                                               ckptGm;
                        wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID2);
                        CopyL1ToUbFast(dsH[0], dsL1[0], 512U);
                        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID3);
                        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID3);
                        PipeBarrier<PIPE_V>();
                        Add(smH[0], smH[0], dsH[0], 8192);
                        SyncP<PIPE_V, PIPE_MTE3>();
                        DataCopy(dstGm[dstOff], smH[0], 8192U);
                        SyncP<PIPE_V, PIPE_MTE1>();

                        CopyL1ToUbFast(dsH[0], dsL1[8192], 512U);
                        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID3);
                        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID3);
                        PipeBarrier<PIPE_V>();
                        Add(smH[8192], smH[8192], dsH[0], 8192);
                        SyncP<PIPE_V, PIPE_MTE3>();
                        DataCopy(dstGm[dstOff + 8192U], smH[8192], 8192U);
                        SyncP<PIPE_MTE3, PIPE_V>();
                    }
                    SyncP<PIPE_MTE3, PIPE_MTE1>();
                }
            }
            wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
            SyncP<PIPE_MTE3, PIPE_MTE1>();
            SyncP<PIPE_MTE3, PIPE_MTE2>();
            SyncP<PIPE_V, PIPE_MTE2>();
            SyncP<PIPE_V, PIPE_MTE1>();
        }
    }

    // Phase 3: RMSNorm + Sigmoid(z) Mul + Per-Row INT8 Quantization (yUb already at ubH[0]!)
    if constexpr (!SkipPhase3) {
        RunPhase3Fn(ubF, zGm, gainGm, yA8Gm, yScaleGm, live, data);
    }
}
} // namespace gdn_wy_cube
