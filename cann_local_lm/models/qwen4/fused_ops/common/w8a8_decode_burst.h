// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "w8a8_projection.h"

namespace w8a8 {
constexpr uint32_t kBurstTileN = 256U;
constexpr uint32_t kMaxChunkN = 2048U;
constexpr uint32_t kDecodeRows = 4U;

template <HardEvent Ev>
__aicore__ inline void SetRingEv(uint32_t ring)
{
    if (ring == 0U) {
        SetFlag<Ev>(EVENT_ID0);
    } else if (ring == 1U) {
        SetFlag<Ev>(EVENT_ID1);
    } else if (ring == 2U) {
        SetFlag<Ev>(EVENT_ID2);
    } else if (ring == 3U) {
        SetFlag<Ev>(EVENT_ID3);
    } else if (ring == 4U) {
        SetFlag<Ev>(EVENT_ID4);
    } else {
        SetFlag<Ev>(EVENT_ID5);
    }
}

template <HardEvent Ev>
__aicore__ inline void WaitRingEv(uint32_t ring)
{
    if (ring == 0U) {
        WaitFlag<Ev>(EVENT_ID0);
    } else if (ring == 1U) {
        WaitFlag<Ev>(EVENT_ID1);
    } else if (ring == 2U) {
        WaitFlag<Ev>(EVENT_ID2);
    } else if (ring == 3U) {
        WaitFlag<Ev>(EVENT_ID3);
    } else if (ring == 4U) {
        WaitFlag<Ev>(EVENT_ID4);
    } else {
        WaitFlag<Ev>(EVENT_ID5);
    }
}

template <HardEvent Ev>
__aicore__ inline void SetBankEv(uint32_t bank)
{
    if (bank == 0U) {
        SetFlag<Ev>(EVENT_ID0);
    } else {
        SetFlag<Ev>(EVENT_ID1);
    }
}

template <HardEvent Ev>
__aicore__ inline void WaitBankEv(uint32_t bank)
{
    if (bank == 0U) {
        WaitFlag<Ev>(EVENT_ID0);
    } else {
        WaitFlag<Ev>(EVENT_ID1);
    }
}

template <HardEvent Ev>
__aicore__ inline void SetPipeEv23(uint32_t bank)
{
    if (bank == 0U) {
        SetFlag<Ev>(EVENT_ID2);
    } else {
        SetFlag<Ev>(EVENT_ID3);
    }
}

template <HardEvent Ev>
__aicore__ inline void WaitPipeEv23(uint32_t bank)
{
    if (bank == 0U) {
        WaitFlag<Ev>(EVENT_ID2);
    } else {
        WaitFlag<Ev>(EVENT_ID3);
    }
}

template <HardEvent Ev>
__aicore__ inline void SetPipeEv234(uint32_t bank)
{
    if (bank == 0U) {
        SetFlag<Ev>(EVENT_ID2);
    } else if (bank == 1U) {
        SetFlag<Ev>(EVENT_ID3);
    } else {
        SetFlag<Ev>(EVENT_ID4);
    }
}

template <HardEvent Ev>
__aicore__ inline void WaitPipeEv234(uint32_t bank)
{
    if (bank == 0U) {
        WaitFlag<Ev>(EVENT_ID2);
    } else if (bank == 1U) {
        WaitFlag<Ev>(EVENT_ID3);
    } else {
        WaitFlag<Ev>(EVENT_ID4);
    }
}

template <HardEvent Ev>
__aicore__ inline void SetPipeEv45(uint32_t bank)
{
    if (bank == 0U) {
        SetFlag<Ev>(EVENT_ID4);
    } else {
        SetFlag<Ev>(EVENT_ID5);
    }
}

template <HardEvent Ev>
__aicore__ inline void WaitPipeEv45(uint32_t bank)
{
    if (bank == 0U) {
        WaitFlag<Ev>(EVENT_ID4);
    } else {
        WaitFlag<Ev>(EVENT_ID5);
    }
}

// Fixpipe has already applied the per-channel weight scale. Keep the two FP16
// rounding points when writing either a dense row or a convolution window.
struct DecodeChunk {
    LocalTensor<half> values;
    LocalTensor<half> bias;
    LocalTensor<half> tokenScale;
    uint32_t base;
    uint32_t cols;
    uint16_t rows;
    bool hasBias = true;

    __aicore__ inline void ProjectTo(LocalTensor<half> dst, uint32_t offset, uint32_t width)
    {
        auto* src = reinterpret_cast<__ubuf__ half*>(values[offset].GetPhyAddr());
        auto* out = reinterpret_cast<__ubuf__ half*>(dst.GetPhyAddr());
        auto* biases = reinterpret_cast<__ubuf__ half*>(bias[offset].GetPhyAddr());
        auto* tokens = reinterpret_cast<__ubuf__ half*>(tokenScale.GetPhyAddr());
        const uint16_t count = static_cast<uint16_t>(width);
        const uint16_t stride = static_cast<uint16_t>(cols);
        const uint16_t live = rows;
        if (hasBias) {
            __VEC_SCOPE__
            {
                auto mask = V::CreateMask<half>();
                for (uint16_t row = 0U; row < live; ++row) {
                    V::RegTensor<half> scale;
                    V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(scale, tokens + row);
                    for (uint16_t col = 0U; col < count; col += 128U) {
                        V::RegTensor<half> value, addend;
                        V::DataCopy(value, src + row * stride + col);
                        V::DataCopy(addend, biases + col);
                        V::Mul<half>(value, value, scale, mask);
                        V::Add<half>(value, value, addend, mask);
                        V::DataCopy(out + row * count + col, value, mask);
                    }
                }
            }
        } else {
            __VEC_SCOPE__
            {
                auto mask = V::CreateMask<half>();
                for (uint16_t row = 0U; row < live; ++row) {
                    V::RegTensor<half> scale;
                    V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(scale, tokens + row);
                    for (uint16_t col = 0U; col < count; col += 128U) {
                        V::RegTensor<half> value;
                        V::DataCopy(value, src + row * stride + col);
                        V::Mul<half>(value, value, scale, mask);
                        V::Adds<half>(value, value, static_cast<half>(0.0f), mask);
                        V::DataCopy(out + row * count + col, value, mask);
                    }
                }
            }
        }
    }
};

// High-bandwidth Kirin X90 (dav-l300) W8A8 decode engine:
// - Uses full 128 KiB L0C (chunkN up to 2048) and 6-slot x 128 KiB L1 weight ring (768 KiB).
// - Streams N <= 2048 (512, 1024, 2048) in 100% contiguous linear 128 KiB DMA bursts (0 DDR stride).
// - Uses 64 KiB bursts for N = 4096 / 8192 (2x burst length, 2x fewer chunks).
// - Overlaps chunk[c] UB copy + Vector epilogue + MTE3 store behind chunk[c+1] MTE2/MTE1/Cube.
class DecodeBurst {
    static constexpr uint32_t kRingSlots = 6U;
    static constexpr uint32_t kPrefetch = kRingSlots - 1U;
    static constexpr uint32_t kMmadK = 64U;
    static constexpr uint32_t kSlotBytes = 128U * 1024U;
    static constexpr uint32_t kABank = kFracM * kMmadK;
    static constexpr uint32_t kBBank = kMmadK * kBurstTileN;
    static constexpr uint32_t kL0BSlots = 3U;
    static constexpr uint32_t kCElements = kFracM * kMaxChunkN;
    static constexpr uint32_t kScaleElems = 2U * kMaxChunkN;
    static constexpr uint32_t kBiasElems = 2U * kMaxChunkN;
    static constexpr uint32_t kOutputElems = kDecodeRows * kMaxChunkN;
    static_assert(kRingSlots * kSlotBytes + kFracM * kMaxK + kScaleElems * sizeof(uint64_t) +
                          2U * kOutputElems * sizeof(half) <=
                      920U * 1024U,
                  "L1 overflow");
    static_assert(kFracM * kMaxK <= 64U * 1024U && kL0BSlots * kBBank <= 64U * 1024U, "L0A/B overflow");
    static_assert(kCElements * sizeof(int32_t) <= 128U * 1024U, "L0C overflow");

public:
    static constexpr uint32_t kUbBytes = kBiasElems * sizeof(half) + kOutputElems * sizeof(half) +
                                         kFracM * (sizeof(float) + sizeof(half));

    __aicore__ inline void Init(LocalMemAllocator<Hardware::UB>& ub, const DenseArgs& args, const W8a8DenseTiling& plan,
                                bool hasBias = true)
    {
        rows_ = static_cast<uint16_t>(plan.m);
        k_ = plan.k;
        hasBias_ = hasBias && (args.bias != nullptr);
        ConfigureProjection(args.packed, args.bias, args.wScale, plan.n, hasBias_);

        scaleL1_ = l1_.Alloc<TPosition::A1, uint64_t, kScaleElems>();
        outL1_ = l1_.Alloc<TPosition::C1, half, 2U * kOutputElems>();
        aL1_ = l1_.Alloc<TPosition::A1, int8_t, kFracM * kMaxK>();
        bL1_ = l1_.Alloc<TPosition::B1, int8_t, kRingSlots * kSlotBytes>();

        aL0_ = l0a_.Alloc<TPosition::A2, int8_t, kFracM * kMaxK>();
        bL0_ = l0b_.Alloc<TPosition::B2, int8_t, kL0BSlots * kBBank>();
        cL0_ = l0c_.Alloc<TPosition::CO1, int32_t, kCElements>();

        scaleFloat_ = ub.Alloc<float>(kFracM);
        tokenScale_ = ub.Alloc<half>(kFracM);
        biasUb_ = ub.Alloc<half>(kBiasElems);
        outUb_ = ub.Alloc<half>(kOutputElems);
        StartLoadInput(args);
    }

    __aicore__ inline void SwitchProjection(GM_ADDR packed, GM_ADDR bias, GM_ADDR wScale, uint32_t n,
                                            bool hasBias = false)
    {
        hasBias_ = hasBias && (bias != nullptr);
        ConfigureProjection(packed, bias, wScale, n, hasBias_);
    }

    template <class Output>
    __aicore__ inline void Run(Output& output)
    {
        // Saturate DDR immediately before waiting on input activation/scale conversion.
        for (uint32_t u = 0U; u < kPrefetch && u < totalUnits_; ++u) {
            IssueWeight(u);
        }
        PrefetchChannels(0U, output);
        FinishLoadInput();
        RunStream(output);
    }

    // Reuse resident aL0_ and tokenScale_ across consecutive projections (e.g. QSA Q+Gate -> K -> V).
    template <class Output>
    __aicore__ inline void RunReuseInput(Output& output)
    {
        Fence<HardEvent::MTE1_MTE2>();
        Fence<HardEvent::FIX_MTE2>();
        for (uint32_t u = 0U; u < kPrefetch && u < totalUnits_; ++u) {
            IssueWeight(u);
        }
        PrefetchChannels(0U, output);
        RunStream(output);
    }

private:
    __aicore__ inline void ConfigureProjection(GM_ADDR packed, GM_ADDR bias, GM_ADDR wScale, uint32_t n, bool hasBias)
    {
        n_ = n;
        chunkN_ = n_ >= 2048U ? kMaxChunkN : (n_ >= 1024U ? 1024U : (n_ >= 512U ? 512U : kBurstTileN));
        chunks_ = (n_ + chunkN_ - 1U) / chunkN_;
        slotK_ = kSlotBytes / chunkN_;
        if (slotK_ > 256U) {
            slotK_ = 256U;
        }
        if (slotK_ > k_) {
            slotK_ = k_;
        }
        unitsPerChunk_ = k_ / slotK_;
        totalUnits_ = chunks_ * unitsPerChunk_;
        weight_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(packed));
        if (hasBias && bias != nullptr) {
            bias_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bias));
        }
        scale_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(wScale));
    }

    template <class Output>
    __aicore__ inline void RunStream(Output& output)
    {
        bool hasPending = false;
        uint32_t pendChunk = 0U;
        uint32_t pendCols = 0U;
        bool hasOutUbBusy = false;

        for (uint32_t u = 0U; u < totalUnits_; ++u) {
            const uint32_t chunk = u / unitsPerChunk_;
            const uint32_t slot = u % unitsPerChunk_;
            const uint32_t cols = Width(chunk * chunkN_);

            Accumulate(u, slot, cols);

            // Drain previous chunk's UB/Vector/MTE3 overlapped behind current chunk's MTE2 stream.
            if (hasPending && slot == 0U) {
                DrainPending(pendChunk, pendCols, hasOutUbBusy, output);
                hasPending = false;
                hasOutUbBusy = true;
            }
            if (slot == 0U && chunk + 1U < chunks_) {
                PrefetchChannels(chunk + 1U, output);
            }

            if (slot + 1U == unitsPerChunk_) {
                FixpipeChunk(chunk, cols);
                pendChunk = chunk;
                pendCols = cols;
                hasPending = true;
            }
        }

        if (hasPending) {
            DrainPending(pendChunk, pendCols, hasOutUbBusy, output);
        }
        PipeBarrier<PIPE_MTE3>();
    }
    __aicore__ inline uint32_t Width(uint32_t base) const { return n_ - base < chunkN_ ? n_ - base : chunkN_; }

    __aicore__ inline void StartLoadInput(const DenseArgs& args)
    {
        GlobalTensor<float> scales;
        scales.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(args.xScale), rows_);
        const DataCopyExtParams xScaleCopy{1U, static_cast<uint32_t>(rows_ * sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(scaleFloat_, scales[0], xScaleCopy, DataCopyPadExtParams<float>());
        SetFlag<HardEvent::MTE2_V>(EVENT_ID7);

        GlobalTensor<int8_t> x;
        x.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(args.x));
        Nd2NzParams pack{};
        pack.ndNum = 1U;
        pack.nValue = rows_;
        pack.dValue = static_cast<uint16_t>(k_);
        pack.srcDValue = pack.dValue;
        pack.dstNzC0Stride = kFracM;
        pack.dstNzNStride = 1U;
        DataCopy(aL1_, x[0], pack);
        SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
    }

    __aicore__ inline void FinishLoadInput()
    {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);
        Cast(tokenScale_, scaleFloat_, RoundMode::CAST_RINT, rows_);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID7);
        // Load entire x[16, k] into 64 KiB L0A once (k=2048 -> 32 KiB, k=4096 -> 64 KiB).
        LoadData2DParams loadAllA{};
        loadAllA.repeatTimes = static_cast<uint8_t>(k_ / kFracK);
        loadAllA.srcStride = 1U;
        LoadData(aL0_, aL1_, loadAllA);
        SetFlag<HardEvent::MTE1_M>(EVENT_ID7);
        WaitFlag<HardEvent::MTE1_M>(EVENT_ID7);
    }

    template <class Output>
    __aicore__ inline void PrefetchChannels(uint32_t chunk, Output& output)
    {
        const uint32_t base = chunk * chunkN_;
        const uint32_t cols = Width(base);
        const uint32_t bank = chunk & 1U;
        if (chunk >= 2U) {
            WaitBankEv<HardEvent::V_MTE2>(bank);
        }
        DataCopy(scaleL1_[bank * kMaxChunkN], scale_[base], cols);
        SetBankEv<HardEvent::MTE2_FIX>(bank);
        if (hasBias_) {
            DataCopy(biasUb_[bank * kMaxChunkN], bias_[base], cols);
        }
        output.Prefetch(base, bank);
        SetBankEv<HardEvent::MTE2_V>(bank);
    }

    __aicore__ inline void IssueWeight(uint32_t u)
    {
        const uint32_t ring = u % kRingSlots;
        const uint32_t base = (u / unitsPerChunk_) * chunkN_;
        const uint32_t cols = Width(base);
        const uint32_t k0 = (u % unitsPerChunk_) * slotK_;
        const bool chunked = (n_ > kMaxChunkN) && (n_ % kMaxChunkN == 0U);
        const uint64_t start = chunked ? (static_cast<uint64_t>(base) * k_ + static_cast<uint64_t>(k0) * kMaxChunkN) :
                                         (static_cast<uint64_t>(k0) * n_ + static_cast<uint64_t>(base) * kFracK);
        auto dst = bL1_[ring * kSlotBytes];
        if (u >= kRingSlots) {
            WaitRingEv<HardEvent::MTE1_MTE2>(ring);
        }
        if (cols == n_ || chunked) {
            // Contiguous linear DMA burst (64 KiB or 128 KiB, 0 DDR stride, blockLen <= 1024).
            const uint32_t totalBytes = slotK_ * cols;
            const uint16_t blocks = static_cast<uint16_t>(totalBytes / 32768U);
            const DataCopyParams linearBurst{blocks, 1024U, 0U, 0U};
            DataCopy(dst, weight_[start], linearBurst);
        } else if (cols <= 1024U) {
            const DataCopyParams burst{1U, static_cast<uint16_t>(cols), 0U, 0U};
            for (uint32_t k = 0U; k < slotK_; k += kFracK) {
                DataCopy(dst[k * cols], weight_[start + static_cast<uint64_t>(k) * n_], burst);
            }
        } else {
            // cols in (1024, 2048], multiple of 256 -> 2 contiguous blocks per K-fractal (64 KiB for cols=2048).
            const DataCopyParams burst{2U, static_cast<uint16_t>(cols / 2U), 0U, 0U};
            for (uint32_t k = 0U; k < slotK_; k += kFracK) {
                DataCopy(dst[k * cols], weight_[start + static_cast<uint64_t>(k) * n_], burst);
            }
        }
        SetRingEv<HardEvent::MTE2_MTE1>(ring);
    }

    __aicore__ inline void LoadBStep(const LocalTensor<int8_t>& weights, uint32_t s, uint32_t tiles, uint32_t cols,
                                     uint32_t bSlot, const LoadData2DParams& loadB)
    {
        const uint32_t part = s / tiles;
        const uint32_t tile = s % tiles;
        auto b = bL0_[bSlot * kBBank];
        const uint32_t offset = part * kMmadK * cols + tile * kBurstTileN * kFracK;
        LoadData(b, weights[offset], loadB);
        LoadData(b[kBurstTileN * kFracK], weights[offset + kFracK * cols], loadB);
        SetPipeEv234<HardEvent::MTE1_M>(bSlot);
    }

    __aicore__ inline void Accumulate(uint32_t u, uint32_t slot, uint32_t cols)
    {
        // Issue next weight prefetch at TOP of loop (async behind current MTE1/Cube).
        if (u + kPrefetch < totalUnits_) {
            IssueWeight(u + kPrefetch);
        }

        const uint32_t ring = u % kRingSlots;
        const uint32_t tiles = cols / kBurstTileN;
        const uint32_t parts = slotK_ / kMmadK;
        const uint32_t totalSteps = parts * tiles;
        auto weights = bL1_[ring * kSlotBytes];
        LoadData2DParams loadB{};
        loadB.repeatTimes = kBurstTileN * kFracK / kFracBytes;
        loadB.srcStride = 1U;
        MmadParams mad{};
        mad.m = kFracM;
        mad.n = kBurstTileN;
        mad.k = kMmadK;

        WaitRingEv<HardEvent::MTE2_MTE1>(ring);

        // 3-slot bL0 DEFER_B=2 true 2-step lookahead (eliminates serialized MTE1->M / M->MTE1 bubbles).
        const uint32_t primeB = (totalSteps < 2U) ? totalSteps : 2U;
        for (uint32_t p = 0U; p < primeB; ++p) {
            LoadBStep(weights, p, tiles, cols, p, loadB);
        }
        bool ringReleased = false;
        if (totalSteps <= 2U && (u + kRingSlots < totalUnits_)) {
            SetRingEv<HardEvent::MTE1_MTE2>(ring);
            ringReleased = true;
        }

        uint32_t curB = 0U;
        uint32_t nxtB2 = 2U;
        for (uint32_t s = 0U; s < totalSteps; ++s) {
            if (s + 2U < totalSteps) {
                if (s >= 1U) {
                    WaitPipeEv234<HardEvent::M_MTE1>(nxtB2);
                }
                LoadBStep(weights, s + 2U, tiles, cols, nxtB2, loadB);
                if (!ringReleased && (s + 3U == totalSteps) && (u + kRingSlots < totalUnits_)) {
                    SetRingEv<HardEvent::MTE1_MTE2>(ring);
                    ringReleased = true;
                }
            }
            const uint32_t part = s / tiles;
            const uint32_t tile = s % tiles;
            WaitPipeEv234<HardEvent::MTE1_M>(curB);
            auto a = aL0_[(slot * slotK_ + part * kMmadK) * kFracM];
            mad.cmatrixInitVal = (slot == 0U && part == 0U);
            Mmad(cL0_[tile * kFracM * kBurstTileN], a, bL0_[curB * kBBank], mad);
            if (s + 3U < totalSteps) {
                SetPipeEv234<HardEvent::M_MTE1>(curB);
            }
            curB = (curB == 2U) ? 0U : (curB + 1U);
            nxtB2 = (nxtB2 == 2U) ? 0U : (nxtB2 + 1U);
        }
        if (!ringReleased && (u + kRingSlots < totalUnits_)) {
            SetRingEv<HardEvent::MTE1_MTE2>(ring);
        }
        Fence<HardEvent::M_MTE1>();
    }

    __aicore__ inline void FixpipeChunk(uint32_t chunk, uint32_t cols)
    {
        const uint32_t bank = chunk & 1U;
        auto scale = scaleL1_[bank * kMaxChunkN];
        auto dstL1 = outL1_[bank * kOutputElems];
        FixpipeParamsV220 fix{};
        fix.mSize = rows_;
        fix.nSize = kBurstTileN;
        fix.srcStride = kFracM;
        fix.dstStride = cols;
        fix.ndNum = 1U;
        fix.quantPre = QuantMode_t::VDEQF16;
        if (chunk >= 2U) {
            WaitBankEv<HardEvent::MTE1_FIX>(bank);
        }
        WaitBankEv<HardEvent::MTE2_FIX>(bank);
        Fence<HardEvent::M_FIX>();
        for (uint32_t col = 0U; col < cols; col += kBurstTileN) {
            Fixpipe(dstL1[col], cL0_[col * kFracM], scale[col], fix);
        }
        Fence<HardEvent::FIX_M>();
        SetBankEv<HardEvent::FIX_MTE1>(bank);
    }

    template <class Output>
    __aicore__ inline void DrainPending(uint32_t chunk, uint32_t cols, bool waitPrevMte3, Output& output)
    {
        const uint32_t bank = chunk & 1U;
        WaitBankEv<HardEvent::FIX_MTE1>(bank);
        if (waitPrevMte3) {
            WaitFlag<HardEvent::MTE3_MTE1>(EVENT_ID6);
        }
        DataCopy(outUb_, outL1_[bank * kOutputElems], rows_ * cols);
        if (chunk + 2U < chunks_) {
            SetBankEv<HardEvent::MTE1_FIX>(bank);
        }
        SetFlag<HardEvent::MTE1_V>(EVENT_ID6);
        WaitFlag<HardEvent::MTE1_V>(EVENT_ID6);
        WaitBankEv<HardEvent::MTE2_V>(bank);
        DecodeChunk data{outUb_, biasUb_[bank * kMaxChunkN], tokenScale_, chunk * chunkN_, cols, rows_, hasBias_};
        output.Store(data);
        if (chunk + 2U < chunks_) {
            SetBankEv<HardEvent::V_MTE2>(bank);
        }
        if (chunk + 1U < chunks_) {
            SetFlag<HardEvent::MTE3_MTE1>(EVENT_ID6);
        }
    }

    GlobalTensor<int8_t> weight_;
    GlobalTensor<half> bias_;
    GlobalTensor<uint64_t> scale_;
    LocalMemAllocator<Hardware::L1> l1_;
    LocalMemAllocator<Hardware::L0A> l0a_;
    LocalMemAllocator<Hardware::L0B> l0b_;
    LocalMemAllocator<Hardware::L0C> l0c_;
    LocalTensor<uint64_t> scaleL1_;
    LocalTensor<half> outL1_;
    LocalTensor<int8_t> aL1_;
    LocalTensor<int8_t> bL1_;
    LocalTensor<int8_t> aL0_;
    LocalTensor<int8_t> bL0_;
    LocalTensor<int32_t> cL0_;
    LocalTensor<float> scaleFloat_;
    LocalTensor<half> tokenScale_;
    LocalTensor<half> biasUb_;
    LocalTensor<half> outUb_;
    uint32_t n_ = 0U;
    uint32_t k_ = 0U;
    uint32_t chunkN_ = 0U;
    uint32_t chunks_ = 0U;
    uint32_t slotK_ = 0U;
    uint32_t unitsPerChunk_ = 0U;
    uint32_t totalUnits_ = 0U;
    uint16_t rows_ = 0U;
    bool hasBias_ = true;
};
} // namespace w8a8
