// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "gdn_out_fused_w8a8_tiling.h"
#include "qwen4_gdn_batch_quant.h"
#include "w8a8_prefill_cube.h"

namespace {
using namespace AscendC;
using namespace w8a8_prefill;
using gdn_quant::kEven;
using gdn_quant::kOdd;
using gdn_quant::kRoundSat;
using qwen4_gdn::kChannels;
using qwen4_gdn::kHeads;
using qwen4_gdn::kHeadWidth;
using qwen4_hc::kRound;

constexpr uint32_t kInput = 4096U;
constexpr uint32_t kOutput = 2048U;
constexpr uint32_t kMinRows = 128U;
constexpr uint32_t kSuperSubs = 3U;
constexpr uint32_t kSuperRows = kSuperSubs * kTileM; // 192 rows resident in L1 (768 KiB)
constexpr uint32_t kNumPanels = kOutput / kTileN;    // 16 N-panels
constexpr uint32_t kUbBudgetBytes = 118U * 1024U;

// 7 producer steps per panel finish all 96 pairs by nt = 13 (zero producer traffic on nt = 14..15!).
constexpr uint32_t kEpBankMask = (1U << 0U) | (1U << 5U) | (1U << 10U);
constexpr uint32_t kProdBankMask = (1U << 1U) | (1U << 3U) | (1U << 6U) | (1U << 8U) | (1U << 11U) | (1U << 13U) |
                                   (1U << 15U);

static_assert(kOutput * sizeof(half) == kInput, "A8 and FP16 output rows must have equal byte widths");
static_assert(kInput / kBankK == 16U, "K=4096 must span 16 K-banks");
static_assert(kSuperSubs * kTileM * kInput + kStreamBBanks * kBBankBytes + kOutput * sizeof(uint64_t) +
                      kOutput * sizeof(half) <=
                  1024U * 1024U,
              "GdnOutFusedW8a8 L1 overflow");
// UB: 48 KiB (3x16K outUb) + 64 KiB (2x16K value + 2x16K gate/codes alias) + 0.75 KiB (2x steps)
//   + 0.75 KiB (scale) + 0.5 KiB (2x biasUb) + 0.25 KiB (gain) + 0.375 KiB (scratch) = 114.625 KiB <= 118 KiB
static_assert(kSuperSubs * kTileElems * sizeof(half) + 4U * (2U * kInput) * sizeof(half) +
                      2U * kSuperRows * sizeof(half) + kSuperRows * sizeof(float) + 2U * kTileN * sizeof(half) +
                      128U * sizeof(half) + 96U * sizeof(float) <=
                  kUbBudgetBytes,
              "GdnOutFusedW8a8 UB overflow");

// 0-ULP bit-exact 2x head-unrolled Phase 3 with <= 13 live VREGs (reuses z0/z1 for vrec & v0/v1 for Abs).
__simd_callee__ inline void ProcessRowNormGateFast(__ubuf__ half* xRow, __ubuf__ half* gRow, __ubuf__ half* invRow,
                                                   __ubuf__ float* stepOut, V::RegTensor<half>& scalesH,
                                                   V::RegTensor<half>& negClamp, V::RegTensor<half>& oneH,
                                                   V::RegTensor<half>& invVecOut, V::MaskReg hm, V::MaskReg fm,
                                                   V::MaskReg first)
{
    V::RegTensor<half> maxH0;
    V::RegTensor<half> maxH1;
    V::Duplicate(maxH0, static_cast<half>(0.0f), hm);
    V::Duplicate(maxH1, static_cast<half>(0.0f), hm);

    for (uint16_t h = 0U; h < static_cast<uint16_t>(kHeads); h += 2U) {
        V::RegTensor<half> f0;
        V::RegTensor<half> f1;
        V::RegTensor<half> v0;
        V::RegTensor<half> v1;
        V::RegTensor<half> z0;
        V::RegTensor<half> z1;
        V::RegTensor<half> d0;
        V::RegTensor<half> d1;

        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(f0, invRow + h);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(f1, invRow + h + 1U);

        const uint32_t off = static_cast<uint32_t>(h) * kHeadWidth;
        V::DataCopy(z0, gRow + off);
        V::DataCopy(z1, gRow + off + 128U);
        V::DataCopy(v0, xRow + off);
        V::DataCopy(v1, xRow + off + 128U);

        V::Max(z0, z0, negClamp, hm);
        V::Max(z1, z1, negClamp, hm);
        V::Muls(z0, z0, static_cast<half>(-1.0f), hm);
        V::Muls(z1, z1, static_cast<half>(-1.0f), hm);
        V::Exp(d0, z0, hm);
        V::Exp(d1, z1, hm);

        V::Mul(v0, v0, f0, hm);
        V::Mul(v1, v1, f1, hm);
        V::Mul(v0, v0, scalesH, hm);
        V::Mul(v1, v1, scalesH, hm);

        V::Add(d0, d0, oneH, hm);
        V::Add(d1, d1, oneH, hm);
        vrec(z0, d0, hm, __cce_simd::MODE_ZEROING);
        vrec(z1, d1, hm, __cce_simd::MODE_ZEROING);

        V::Mul(v0, v0, z0, hm);
        V::Mul(v1, v1, z1, hm);

        V::DataCopy(xRow + off, v0, hm);
        V::DataCopy(xRow + off + 128U, v1, hm);

        V::Abs(v0, v0, hm);
        V::Abs(v1, v1, hm);
        V::Max(maxH0, maxH0, v0, hm);
        V::Max(maxH1, maxH1, v1, hm);
    }

    V::Max(maxH0, maxH0, maxH1, hm);

    V::RegTensor<float> even;
    V::RegTensor<float> odd;
    V::RegTensor<float> rowScale;
    V::RegTensor<float> epsTiny;
    V::RegTensor<float> oneF;
    V::RegTensor<float> invQ;
    V::Cast<float, half, kEven>(even, maxH0, hm);
    V::Cast<float, half, kOdd>(odd, maxH0, hm);
    V::Max(even, even, odd, fm);
    V::ReduceMax(rowScale, even, fm);
    V::Muls(rowScale, rowScale, 1.0f / 127.0f, first);
    V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(stepOut, rowScale, first);
    V::Duplicate(epsTiny, 1e-30f, first);
    V::Max(rowScale, rowScale, epsTiny, first);
    V::Duplicate(oneF, 1.0f, first);
    V::Div(invQ, oneF, rowScale, first);

    V::RegTensor<half> invTmp;
    V::Cast<half, float, kRoundSat>(invTmp, invQ, first);
    V::Duplicate<half, V::HighLowPart::LOWEST>(invVecOut, invTmp, hm);
}

// 4x vector-unrolled 0-ULP FP16 -> INT8 quantize + pack store (9 live VREGs, zero spill).
__simd_callee__ inline void QuantizeRowDirectFast(__ubuf__ half* xRow, __ubuf__ int8_t* cRow,
                                                  V::RegTensor<half>& invVec, V::MaskReg hm)
{
    for (uint16_t col = 0U; col < static_cast<uint16_t>(kChannels); col += 512U) {
        V::RegTensor<half> q0;
        V::RegTensor<half> q1;
        V::RegTensor<half> q2;
        V::RegTensor<half> q3;
        V::RegTensor<int8_t> c0;
        V::RegTensor<int8_t> c1;
        V::RegTensor<int8_t> c2;
        V::RegTensor<int8_t> c3;
        V::DataCopy(q0, xRow + col);
        V::DataCopy(q1, xRow + col + 128U);
        V::DataCopy(q2, xRow + col + 256U);
        V::DataCopy(q3, xRow + col + 384U);
        V::Mul(q0, q0, invVec, hm);
        V::Mul(q1, q1, invVec, hm);
        V::Mul(q2, q2, invVec, hm);
        V::Mul(q3, q3, invVec, hm);
        V::Cast<int8_t, half, kRoundSat>(c0, q0, hm);
        V::Cast<int8_t, half, kRoundSat>(c1, q1, hm);
        V::Cast<int8_t, half, kRoundSat>(c2, q2, hm);
        V::Cast<int8_t, half, kRoundSat>(c3, q3, hm);
        V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(cRow + col, c0, hm);
        V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(cRow + col + 128U, c1, hm);
        V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(cRow + col + 256U, c2, hm);
        V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(cRow + col + 384U, c3, hm);
    }
}

template <uint32_t BatchRows>
__simd_vf__ inline void ProcessGdnBatchFastVF(__ubuf__ half* x, __ubuf__ half* gate, __ubuf__ half* gain,
                                              __ubuf__ int8_t* codes, __ubuf__ float* steps, __ubuf__ float* scratch,
                                              float epsilon)
{
    static_assert(BatchRows == 1U || BatchRows == 2U);
    static_assert(kHeads == 32U && kHeadWidth == 128U && kChannels == 4096U);
    constexpr uint16_t kTotalHeads = static_cast<uint16_t>(BatchRows * kHeads);

    __ubuf__ float* meansBuf = scratch;
    __ubuf__ half* invHalfBuf = reinterpret_cast<__ubuf__ half*>(scratch + 64U);

    auto hm = V::CreateMask<half>();
    auto fm = V::CreateMask<float>();
    auto first = V::CreateMask<float, V::MaskPattern::VL1>();

    // Phase 1: 4x head-unrolled mean-square (12 peak live VREGs, hides 4x ReduceSum latency!).
    for (uint16_t h = 0U; h < kTotalHeads; h += 4U) {
        const uint32_t off = static_cast<uint32_t>(h) * kHeadWidth;
        V::RegTensor<half> xh0;
        V::RegTensor<half> xh1;
        V::RegTensor<half> xh2;
        V::RegTensor<half> xh3;
        V::DataCopy(xh0, x + off);
        V::DataCopy(xh1, x + off + 128U);
        V::DataCopy(xh2, x + off + 256U);
        V::DataCopy(xh3, x + off + 384U);

        V::RegTensor<float> e0;
        V::RegTensor<float> o0;
        V::RegTensor<float> e1;
        V::RegTensor<float> o1;
        V::RegTensor<float> e2;
        V::RegTensor<float> o2;
        V::RegTensor<float> e3;
        V::RegTensor<float> o3;
        V::Cast<float, half, kEven>(e0, xh0, hm);
        V::Cast<float, half, kOdd>(o0, xh0, hm);
        V::Cast<float, half, kEven>(e1, xh1, hm);
        V::Cast<float, half, kOdd>(o1, xh1, hm);
        V::Cast<float, half, kEven>(e2, xh2, hm);
        V::Cast<float, half, kOdd>(o2, xh2, hm);
        V::Cast<float, half, kEven>(e3, xh3, hm);
        V::Cast<float, half, kOdd>(o3, xh3, hm);

        V::Mul(e0, e0, e0, fm);
        V::Mul(e1, e1, e1, fm);
        V::Mul(e2, e2, e2, fm);
        V::Mul(e3, e3, e3, fm);
        V::Mula(e0, o0, o0, fm);
        V::Mula(e1, o1, o1, fm);
        V::Mula(e2, o2, o2, fm);
        V::Mula(e3, o3, o3, fm);

        V::ReduceSum(o0, e0, fm);
        V::ReduceSum(o1, e1, fm);
        V::ReduceSum(o2, e2, fm);
        V::ReduceSum(o3, e3, fm);

        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h, o0, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h + 1U, o1, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h + 2U, o2, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h + 3U, o3, first);
    }

    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

    // Phase 2: Vectorized 1/sqrt(mean + eps) across all 64 (or 32) heads in one FP32 vector.
    {
        auto mHeads = (BatchRows == 2U) ? fm : V::CreateMask<float, V::MaskPattern::VL32>();
        V::RegTensor<float> m;
        V::RegTensor<float> root;
        V::RegTensor<float> ones;
        V::RegTensor<float> inv;
        V::RegTensor<half> invH;
        V::DataCopy(m, meansBuf);
        V::Muls(m, m, 1.0f / static_cast<float>(kHeadWidth), mHeads);
        V::Adds(m, m, epsilon, mHeads);
        V::Sqrt(root, m, mHeads);
        V::Duplicate(ones, 1.0f, mHeads);
        V::Div(inv, ones, root, mHeads);
        V::Cast<half, float, kRound>(invH, inv, mHeads);
        V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(invHalfBuf, invH, mHeads);
    }

    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

    V::RegTensor<half> scalesH;
    V::RegTensor<half> negClamp;
    V::RegTensor<half> oneH;
    V::DataCopy(scalesH, gain);
    V::Duplicate(negClamp, static_cast<half>(-10.5f), hm);
    V::Duplicate(oneH, static_cast<half>(1.0f), hm);

    V::RegTensor<half> invVec0;
    ProcessRowNormGateFast(x, gate, invHalfBuf, steps, scalesH, negClamp, oneH, invVec0, hm, fm, first);
    if constexpr (BatchRows == 2U) {
        V::RegTensor<half> invVec1;
        ProcessRowNormGateFast(x + kChannels, gate + kChannels, invHalfBuf + kHeads, steps + 1U, scalesH, negClamp,
                               oneH, invVec1, hm, fm, first);
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
        QuantizeRowDirectFast(x, codes, invVec0, hm);
        QuantizeRowDirectFast(x + kChannels, codes + kChannels, invVec1, hm);
    } else {
        V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();
        QuantizeRowDirectFast(x, codes, invVec0, hm);
    }
}

// Decoupled 1-step-ahead producer: prefetches next 2-row pair into alternate UB slot while computing/storing
// the already-loaded pair, hiding MTE2 latency completely from PIPE_V and finishing by nt=13.
struct Producer {
    GlobalTensor<half> recurrent;
    GlobalTensor<half> z;
    GlobalTensor<int8_t> codesGm;
    LocalTensor<half> value[2];
    LocalTensor<half> gate[2];
    LocalTensor<half> gain;
    LocalTensor<int8_t> codes[2];
    LocalTensor<float> scale;
    LocalTensor<float> scratch;
    float epsilon = 1e-6f;
    uint32_t prefetchPing = 0U;
    uint32_t computePing = 0U;
    bool busy[2] = {false, false};
    uint32_t curBase = 0U;
    uint32_t target = 0U;
    uint32_t prefetched = 0U;
    uint32_t computed = 0U;

    __aicore__ inline void Init(LocalMemAllocator<Hardware::UB>& ub, GM_ADDR rec, GM_ADDR zAddr, GM_ADDR gainAddr,
                                GM_ADDR yAddr, uint32_t planM, uint32_t live, float eps)
    {
        epsilon = eps;
        const uint64_t liveElems = static_cast<uint64_t>(live) * kInput;
        recurrent = qwen4_hc::HalfTensor(rec, liveElems);
        z = qwen4_hc::HalfTensor(zAddr, liveElems);
        codesGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(yAddr), static_cast<uint64_t>(planM) * kInput);
        for (uint32_t i = 0U; i < 2U; ++i) {
            value[i] = ub.Alloc<half>(2U * kInput);
            gate[i] = ub.Alloc<half>(2U * kInput);
            codes[i] = gate[i].ReinterpretCast<int8_t>();
        }
        gain = ub.Alloc<half>(128U);
        scratch = ub.Alloc<float>(96U);
        scale = ub.Alloc<float>(kSuperRows);
        DataCopy(gain, qwen4_hc::HalfTensor(gainAddr, 128U), 128U);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    }

    __aicore__ inline void PrefetchNext()
    {
        const uint32_t rowInTile = prefetched;
        const uint32_t slot = prefetchPing;
        prefetchPing ^= 1U;
        const uint32_t n = (rowInTile + 1U < target) ? 2U : 1U;
        prefetched += n;
        if (busy[slot]) {
            Wait45<PIPE_MTE3, PIPE_MTE2>(slot);
            busy[slot] = false;
        }
        const uint64_t offset = static_cast<uint64_t>(curBase + rowInTile) * kInput;
        DataCopy(value[slot], recurrent[offset], n * kInput);
        DataCopy(gate[slot], z[offset], n * kInput);
        Set45<PIPE_MTE2, PIPE_V>(slot);
    }

    __aicore__ inline void ComputeEmitNext()
    {
        const uint32_t rowInTile = computed;
        const uint32_t slot = computePing;
        computePing ^= 1U;
        const uint32_t n = (rowInTile + 1U < target) ? 2U : 1U;
        computed += n;
        Wait45<PIPE_MTE2, PIPE_V>(slot);
        auto* xPtr = reinterpret_cast<__ubuf__ half*>(value[slot].GetPhyAddr());
        auto* zPtr = reinterpret_cast<__ubuf__ half*>(gate[slot].GetPhyAddr());
        auto* gPtr = reinterpret_cast<__ubuf__ half*>(gain.GetPhyAddr());
        auto* cPtr = reinterpret_cast<__ubuf__ int8_t*>(codes[slot].GetPhyAddr());
        auto* sPtr = reinterpret_cast<__ubuf__ float*>(scale.GetPhyAddr()) + rowInTile;
        auto* tmp = reinterpret_cast<__ubuf__ float*>(scratch.GetPhyAddr());
        if (n == 2U) {
            VF_CALL<ProcessGdnBatchFastVF<2U>>(xPtr, zPtr, gPtr, cPtr, sPtr, tmp, epsilon);
        } else {
            VF_CALL<ProcessGdnBatchFastVF<1U>>(xPtr, zPtr, gPtr, cPtr, sPtr, tmp, epsilon);
        }
        Set45<PIPE_V, PIPE_MTE3>(slot);
        Wait45<PIPE_V, PIPE_MTE3>(slot);
        const uint64_t offset = static_cast<uint64_t>(curBase + rowInTile) * kInput;
        DataCopy(codesGm[offset], codes[slot], n * kInput);
        Set45<PIPE_MTE3, PIPE_MTE2>(slot);
        busy[slot] = true;
    }

    __aicore__ inline void BeginTarget(uint32_t base, uint32_t count)
    {
        curBase = base;
        target = count;
        prefetched = 0U;
        computed = 0U;
        prefetchPing = 0U;
        computePing = 0U;
        if (count > 0U) {
            PrefetchNext();
        }
    }

    __aicore__ inline void StepBatch()
    {
        if (computed < target) {
            if (prefetched < target) {
                PrefetchNext();
            }
            ComputeEmitNext();
        }
    }

    __aicore__ inline void DrainAndWait()
    {
        while (computed < target) {
            if (prefetched < target) {
                PrefetchNext();
            }
            ComputeEmitNext();
        }
        for (uint32_t s = 0U; s < 2U; ++s) {
            if (busy[s]) {
                Wait45<PIPE_MTE3, PIPE_MTE2>(s);
                busy[s] = false;
            }
        }
    }
};

struct FusedStepper {
    Producer* producer;
    DirectEpilogue<true>* epilogue;

    __aicore__ inline void Step(uint32_t bank)
    {
        if (((kProdBankMask >> bank) & 1U) != 0U) {
            producer->StepBatch();
        } else if (((kEpBankMask >> bank) & 1U) != 0U) {
            epilogue->StepOne();
        }
    }
};

struct Projection {
    SuperCube cube;
    Producer producer;
    DirectEpilogue<true> ep;
    LocalTensor<half> output;
    LocalTensor<half> steps;
    LocalTensor<half> biasUb;
    LocalTensor<half> biasL1;
    GlobalTensor<half> y;

    __aicore__ inline void Run(uint32_t live)
    {
        // Preload all weight scales (16 KiB) and biases (4 KiB) into L1 once.
        cube.CacheAllScales();
        cube.CacheAllBias(biasL1);
        set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID6);

        ep.Init(output, steps, biasUb, biasL1, y, kOutput, kSuperRows);
        FusedStepper stepper{&producer, &ep};

        // Minimum-count balanced supertile split (e.g. 8192 = 128 + 42x192 -> -33% startup serial bubble!).
        const uint32_t numSupers = (live + kSuperRows - 1U) / kSuperRows;
        uint32_t firstCount = live;
        uint32_t lastCount = live;
        if (numSupers > 1U) {
            const uint32_t rem = live - (numSupers - 1U) * kSuperRows;
            if (rem < kMinRows) {
                firstCount = kMinRows;
                lastCount = rem + (kSuperRows - kMinRows);
            } else {
                firstCount = rem;
                lastCount = kSuperRows;
            }
        }

        auto tileCount = [&](uint32_t si) __aicore__ -> uint32_t {
            if (si == 0U) {
                return firstCount;
            }
            if (si + 1U == numSupers) {
                return lastCount;
            }
            return kSuperRows;
        };

        producer.BeginTarget(0U, firstCount);
        producer.DrainAndWait();

        uint32_t curScalePing = 0U;
        uint32_t base = 0U;
        for (uint32_t si = 0U; si < numSupers; ++si) {
            const uint32_t count = tileCount(si);

            if (si > 0U) {
                producer.DrainAndWait();
            }
            cube.IssueSuperA<true>(base, count, producer.scale, false);
            cube.PrimePanelRing(0U);
            // Overlap previous supertile's final panel epilogue + GM store with aL1 + bL1 DMA.
            ep.DrainAll();
            cube.FinishSuperA<true>(count, producer.scale, steps[curScalePing * kSuperRows]);

            const uint32_t nextBase = base + count;
            if (si + 1U < numSupers) {
                producer.BeginTarget(nextBase, tileCount(si + 1U));
            } else {
                producer.BeginTarget(0U, 0U);
            }

            for (uint32_t nt = 0U; nt < kNumPanels; ++nt) {
                const uint32_t n0 = nt * kTileN;
                const bool hasNext = (nt + 1U < kNumPanels);
                const uint32_t nextN0 = hasNext ? ((nt + 1U) * kTileN) : 0U;
                cube.ComputePanelStream(n0, hasNext, nextN0, stepper);
                ep.FixpipeDrainPanel(cube, nt, base, n0, curScalePing, hasNext);
            }
            curScalePing ^= 1U;
            base = nextBase;
        }
        producer.DrainAndWait();
        ep.Finish();
        PipeBarrier<PIPE_MTE3>();
        cube.DeinitDirectFix();
    }
};
} // namespace

extern "C" __global__ __aicore__ void gdn_out_fused_w8a8_local_lm(GM_ADDR recurrent, GM_ADDR z, GM_ADDR gain,
                                                                  GM_ADDR weight, GM_ADDR bias, GM_ADDR scale,
                                                                  GM_ADDR lastLive, GM_ADDR y, GM_ADDR workspace,
                                                                  GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GdnOutFusedW8a8Tiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
    InitSocState();
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);
    if (GetBlockIdx() != 0U || plan.m < kMinRows || plan.m > 8192U || plan.m % kMinRows != 0U || plan.k != kInput ||
        plan.n != kOutput || !recurrent || !z || !gain || !weight || !bias || !scale || !lastLive || !y) {
        return;
    }
    const int32_t last = w8a8::ReadInt32(lastLive);
    if (last < 0 || static_cast<uint32_t>(last) >= plan.m) {
        return;
    }
    const uint32_t live = static_cast<uint32_t>(last) + 1U;
    Projection op;
    LocalMemAllocator<Hardware::UB> ub;
    op.output = ub.Alloc<half>(kSuperSubs * kTileElems);
    op.steps = ub.Alloc<half>(2U * kSuperRows);
    op.biasUb = ub.Alloc<half>(2U * kTileN);
    op.y = qwen4_hc::HalfTensor(y, static_cast<uint64_t>(plan.m) * kOutput);
    op.cube.Init<768U, false, kNumPanels, true>(y, nullptr, kInput);
    op.biasL1 = op.cube.AllocateMeta(kOutput);
    op.cube.SetWeight(weight, bias, scale, kOutput);
    op.producer.Init(ub, recurrent, z, gain, y, plan.m, live, plan.epsilon);
    op.Run(live);
}
