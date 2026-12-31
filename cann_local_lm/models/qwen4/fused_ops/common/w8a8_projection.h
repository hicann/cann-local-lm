// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include "kernel_operator.h"
#include "w8a8_dense_tiling.h"
#if defined(__has_include) && __has_include("micro_api/kernel_micro_intf.h")
#include "micro_api/kernel_micro_intf.h"
#endif

namespace w8a8 {
using namespace AscendC;
#if defined(__has_include) && __has_include("micro_api/kernel_micro_intf.h")
namespace V = AscendC::MicroAPI;
#else
namespace V = AscendC::Reg;
#endif

constexpr uint32_t kFracM = 16U;
constexpr uint32_t kFracK = 32U;
constexpr uint32_t kFracBytes = kFracM * kFracK;
constexpr uint32_t kStepK = 128U;
constexpr uint32_t kWeightBank = kStepK * kTileN;

template <HardEvent Event>
__aicore__ inline void Fence()
{
    SetFlag<Event>(EVENT_ID0);
    WaitFlag<Event>(EVENT_ID0);
}

// Read the scalar before allocating any persistent UB tensors.
__aicore__ inline int32_t ReadInt32(GM_ADDR address)
{
    LocalMemAllocator<Hardware::UB> ub;
    auto value = ub.Alloc<int32_t>(8U);
    GlobalTensor<int32_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(address), 1U);
    const DataCopyExtParams copy{1U, sizeof(int32_t), 0U, 0U, 0U};
    DataCopyPad(value, source, copy, DataCopyPadExtParams<int32_t>());
    Fence<HardEvent::MTE2_S>();
    return value.GetValue(0);
}

// The two K banks allow the next GM and L1 reads to overlap the current MMAD.
// L0C holds the same INT32 tile throughout the entire K reduction.
template <uint32_t Rows>
class Projection {
    static constexpr uint32_t kInputBank = Rows * kStepK;
    static constexpr uint32_t kTileElems = Rows * kTileN;
    static constexpr uint32_t kScaleBytes = kTileN * sizeof(uint64_t);
    static constexpr uint32_t kTileBytes = kTileElems * sizeof(half);
    static_assert(Rows == kFracM || Rows == kPrefillRows, "Unsupported row tile");
    static_assert(2U * kInputBank <= 32U * 1024U && 2U * kWeightBank <= 32U * 1024U, "L0A/B overflow");
    static_assert(kTileElems * sizeof(int32_t) <= 64U * 1024U, "L0C overflow");
    static_assert(Rows * kMaxK + 2U * kWeightBank + kScaleBytes + kTileBytes <= 512U * 1024U, "L1 overflow");
    static_assert(kTileBytes + (Rows + kTileN) * sizeof(half) + Rows * sizeof(float) <= 17U * 1024U,
                  "Projection UB budget exceeded");

public:
    __aicore__ inline void Init(TPipe& pipe, GM_ADDR x, GM_ADDR xScale, uint32_t k, bool cacheInput)
    {
        k_ = k;
        cacheInput_ = cacheInput;
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x));
        xScale_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(xScale));
        pipe.InitBuffer(aL1_, cacheInput ? Rows * k : 2U * kInputBank);
        pipe.InitBuffer(bL1_, 2U * kWeightBank);
        pipe.InitBuffer(scaleL1_, kScaleBytes);
        pipe.InitBuffer(outputL1_, kTileBytes);
        pipe.InitBuffer(aL0_, 2U * kInputBank);
        pipe.InitBuffer(bL0_, 2U * kWeightBank);
        pipe.InitBuffer(cL0_, kTileElems * sizeof(int32_t));
        pipe.InitBuffer(scaleFloat_, Rows * sizeof(float));
        pipe.InitBuffer(scaleHalf_, Rows * sizeof(half));
        pipe.InitBuffer(biasUb_, kTileN * sizeof(half));
        pipe.InitBuffer(outputUb_, kTileBytes);
    }

    __aicore__ inline void SetWeight(GM_ADDR packed, GM_ADDR bias, GM_ADDR scale, uint32_t n)
    {
        n_ = n;
        weight_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(packed));
        bias_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(bias));
        weightScale_.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(scale));
    }

    __aicore__ inline void LoadRows(uint32_t m0, uint32_t rows)
    {
        rowBase_ = m0;
        rows_ = rows;
        paddedRows_ = (rows + kFracM - 1U) / kFracM * kFracM;
        Fence<HardEvent::V_MTE2>();
        const DataCopyExtParams copy{1U, static_cast<uint32_t>(rows * sizeof(float)), 0U, 0U, 0U};
        auto scales = scaleFloat_.Get<float>();
        auto tokenScale = TokenScale();
        DataCopyPad(scales, xScale_[m0], copy, DataCopyPadExtParams<float>());
        Fence<HardEvent::MTE2_V>();
        Cast(tokenScale, scales, RoundMode::CAST_RINT, rows);
        PipeBarrier<PIPE_V>();
        if (cacheInput_) {
            LoadInput(0U, 0U, k_);
        }
    }

    __aicore__ inline LocalTensor<half> TokenScale() { return scaleHalf_.Get<half>(); }

    __aicore__ inline LocalTensor<half> Bias() { return biasUb_.Get<half>(); }

    // The fused convolution consumes the dequantized tile, token scale and bias separately.
    __aicore__ inline LocalTensor<half> ProjectRaw(uint32_t n0)
    {
        const uint32_t cols = (n_ - n0 < kTileN) ? n_ - n0 : kTileN;
        auto bias = Bias();
        auto scale = scaleL1_.Get<uint64_t>();
        if (cols < kTileN) {
            // The vector epilogue reads full registers even on a short last tile.
            Fence<HardEvent::MTE3_V>();
            Duplicate(bias, static_cast<half>(0.0f), kTileN);
            Duplicate(outputUb_.Get<half>(), static_cast<half>(0.0f), rows_ * kTileN);
        }
        Fence<HardEvent::V_MTE2>();
        DataCopy(bias, bias_[n0], cols);
        DataCopy(scale, weightScale_[n0], cols);
        Accumulate(n0, cols);
        return Dequantize(cols);
    }

    // The returned UB tile is row-major with stride kTileN and lives until the next projection.
    __aicore__ inline LocalTensor<half> Project(uint32_t n0)
    {
        auto output = ProjectRaw(n0);
        auto* values = reinterpret_cast<__ubuf__ half*>(output.GetPhyAddr());
        auto* scales = reinterpret_cast<__ubuf__ half*>(TokenScale().GetPhyAddr());
        auto* biases = reinterpret_cast<__ubuf__ half*>(Bias().GetPhyAddr());
        const uint16_t rows = static_cast<uint16_t>(rows_);
        __VEC_SCOPE__
        {
            auto mask = V::CreateMask<half>();
            V::RegTensor<half> offset;
            V::DataCopy(offset, biases);
            for (uint16_t row = 0U; row < rows; ++row) {
                V::RegTensor<half> value, scale;
                V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(scale, scales + row);
                V::DataCopy(value, values + row * kTileN);
                V::Mul<half>(value, value, scale, mask);
                V::Add<half>(value, value, offset, mask);
                V::DataCopy(values + row * kTileN, value, mask);
            }
        }
        PipeBarrier<PIPE_V>();
        return output;
    }

private:
    __aicore__ inline void LoadInput(uint32_t offset, uint32_t k0, uint32_t width)
    {
        Nd2NzParams pack{};
        pack.ndNum = 1U;
        pack.nValue = static_cast<uint16_t>(rows_);
        pack.dValue = static_cast<uint16_t>(width);
        pack.srcDValue = static_cast<uint16_t>(k_);
        pack.dstNzC0Stride = static_cast<uint16_t>(paddedRows_);
        pack.dstNzNStride = 1U;
        DataCopy(aL1_.Get<int8_t>()[offset], x_[static_cast<uint64_t>(rowBase_) * k_ + k0], pack);
    }

    __aicore__ inline void LoadWeight(uint32_t bank, uint32_t k0, uint32_t n0, uint32_t cols)
    {
        // [K/32, N/16, 16, 32] (or [N/2048, K/32, 128, 16, 32] when N > 2048 and N % 2048 == 0).
        const bool chunked = (n_ > 2048U) && (n_ % 2048U == 0U);
        const uint32_t strideN = chunked ? 2048U : n_;
        const uint64_t offset = chunked ?
                                    (static_cast<uint64_t>(n0 / 2048U) * 2048U * k_ +
                                     static_cast<uint64_t>(k0) * 2048U + static_cast<uint64_t>(n0 % 2048U) * kFracK) :
                                    (static_cast<uint64_t>(k0) * n_ + static_cast<uint64_t>(n0) * kFracK);
        const DataCopyExtParams copy{static_cast<uint16_t>(kStepK / kFracK), cols * kFracK, (strideN - cols) * kFracK,
                                     0U, 0U};
        DataCopyPad(bL1_.Get<int32_t>()[bank * kWeightBank / sizeof(int32_t)], weight_[offset / sizeof(int32_t)], copy,
                    DataCopyPadExtParams<int32_t>());
    }

    __aicore__ inline void LoadCube(uint32_t bank, uint32_t inputOffset, uint32_t cols)
    {
        auto a = aL0_.Get<int8_t>()[bank * kInputBank];
        auto input = aL1_.Get<int8_t>()[inputOffset];
        LoadData2DParams loadA{};
        loadA.repeatTimes = static_cast<uint8_t>(kStepK / kFracK);
        loadA.srcStride = static_cast<uint16_t>(paddedRows_ / kFracM);
        for (uint32_t m = 0U; m < paddedRows_; m += kFracM) {
            LoadData(a[m * kStepK], input[m * kFracK], loadA);
        }
        LoadData2DParams loadB{};
        loadB.repeatTimes = static_cast<uint8_t>(kStepK * cols / kFracBytes);
        loadB.srcStride = 1U;
        const uint32_t offset = bank * kWeightBank;
        LoadData(bL0_.Get<int8_t>()[offset], bL1_.Get<int8_t>()[offset], loadB);
    }

    __aicore__ inline void Accumulate(uint32_t n0, uint32_t cols)
    {
        MmadParams multiply{};
        multiply.m = static_cast<uint16_t>(paddedRows_);
        multiply.n = static_cast<uint16_t>(cols);
        multiply.k = kStepK;
        auto aL0 = aL0_.Get<int8_t>();
        auto bL0 = bL0_.Get<int8_t>();
        auto cTile = cL0_.Get<int32_t>();
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID0);
        SetFlag<HardEvent::M_MTE1>(EVENT_ID1);
        for (uint32_t k0 = 0U; k0 < k_; k0 += kStepK) {
            const uint32_t bank = (k0 / kStepK) & 1U;
            const event_t event = (bank == 0U) ? EVENT_ID0 : EVENT_ID1;
            const uint32_t inputOffset = cacheInput_ ? k0 * paddedRows_ : bank * kInputBank;
            WaitFlag<HardEvent::MTE1_MTE2>(event);
            if (!cacheInput_) {
                LoadInput(inputOffset, k0, kStepK);
            }
            LoadWeight(bank, k0, n0, cols);
            SetFlag<HardEvent::MTE2_MTE1>(event);
            WaitFlag<HardEvent::MTE2_MTE1>(event);
            WaitFlag<HardEvent::M_MTE1>(event);
            LoadCube(bank, inputOffset, cols);
            SetFlag<HardEvent::MTE1_MTE2>(event);
            SetFlag<HardEvent::MTE1_M>(event);
            WaitFlag<HardEvent::MTE1_M>(event);
            multiply.cmatrixInitVal = (k0 == 0U);
            Mmad(cTile, aL0[bank * kInputBank], bL0[bank * kWeightBank], multiply);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(event);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE1_MTE2>(EVENT_ID1);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID0);
        WaitFlag<HardEvent::M_MTE1>(EVENT_ID1);
    }

    __aicore__ inline LocalTensor<half> Dequantize(uint32_t cols)
    {
        FixpipeParamsV220 fix{};
        fix.mSize = static_cast<uint16_t>(rows_);
        fix.nSize = static_cast<uint16_t>(cols);
        fix.srcStride = static_cast<uint16_t>(paddedRows_);
        fix.dstStride = kTileN;
        fix.ndNum = 1U;
        fix.quantPre = QuantMode_t::VDEQF16;
        auto cTile = cL0_.Get<int32_t>();
        auto scale = scaleL1_.Get<uint64_t>();
        auto outputL1 = outputL1_.Get<half>();
        auto output = outputUb_.Get<half>();
        Fence<HardEvent::M_FIX>();
        Fixpipe(outputL1, cTile, scale, fix);
        Fence<HardEvent::FIX_MTE1>();
        // Wait for consumers of the previous UB tile before reusing the same storage.
        Fence<HardEvent::V_MTE1>();
        Fence<HardEvent::MTE3_MTE1>();
        const uint16_t gap = static_cast<uint16_t>((kTileN - cols) / 16U);
        const DataCopyParams copy{static_cast<uint16_t>(rows_), static_cast<uint16_t>(cols / 16U), gap, gap};
        DataCopy(output, outputL1, copy);
        Fence<HardEvent::MTE1_V>();
        return output;
    }

    GlobalTensor<int8_t> x_;
    GlobalTensor<float> xScale_;
    GlobalTensor<int32_t> weight_;
    GlobalTensor<half> bias_;
    GlobalTensor<uint64_t> weightScale_;
    TBuf<TPosition::A1> aL1_;
    TBuf<TPosition::B1> bL1_;
    TBuf<TPosition::A1> scaleL1_;
    TBuf<TPosition::C1> outputL1_;
    TBuf<TPosition::A2> aL0_;
    TBuf<TPosition::B2> bL0_;
    TBuf<TPosition::CO1> cL0_;
    TBuf<TPosition::VECCALC> scaleFloat_;
    TBuf<TPosition::VECCALC> scaleHalf_;
    TBuf<TPosition::VECCALC> biasUb_;
    TBuf<TPosition::VECCALC> outputUb_;
    uint32_t k_ = 0U;
    uint32_t n_ = 0U;
    uint32_t rowBase_ = 0U;
    uint32_t rows_ = 0U;
    uint32_t paddedRows_ = 0U;
    bool cacheInput_ = false;
};

struct DenseArgs {
    GM_ADDR x;
    GM_ADDR packed;
    GM_ADDR bias;
    GM_ADDR xScale;
    GM_ADDR wScale;
    GM_ADDR y;
};

template <uint32_t Rows>
__aicore__ inline void RunDense(const DenseArgs& args, const W8a8DenseTiling& plan, uint32_t liveRows)
{
    TPipe pipe;
    Projection<Rows> projection;
    projection.Init(pipe, args.x, args.xScale, plan.k, plan.cacheInput != 0U);
    projection.SetWeight(args.packed, args.bias, args.wScale, plan.n);
    GlobalTensor<half> y;
    y.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(args.y));
    const uint32_t step = GetBlockNum() * kTileN;
    for (uint32_t m0 = 0U; m0 < liveRows; m0 += Rows) {
        const uint32_t rows = (liveRows - m0 < Rows) ? liveRows - m0 : Rows;
        projection.LoadRows(m0, rows);
        for (uint32_t n0 = GetBlockIdx() * kTileN; n0 < plan.n; n0 += step) {
            auto tile = projection.Project(n0);
            const uint32_t cols = (plan.n - n0 < kTileN) ? plan.n - n0 : kTileN;
            const DataCopyParams copy{static_cast<uint16_t>(rows), static_cast<uint16_t>(cols / 16U),
                                      static_cast<uint16_t>((kTileN - cols) / 16U),
                                      static_cast<uint16_t>((plan.n - cols) / 16U)};
            Fence<HardEvent::V_MTE3>();
            DataCopy(y[static_cast<uint64_t>(m0) * plan.n + n0], tile, copy);
        }
    }
    PipeBarrier<PIPE_MTE3>();
}
} // namespace w8a8
