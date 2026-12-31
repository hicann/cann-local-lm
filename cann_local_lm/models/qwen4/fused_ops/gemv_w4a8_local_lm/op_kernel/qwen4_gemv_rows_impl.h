#pragma once

/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4.cpp
 * \brief KirinX90 S8S4 kernel
 */

#include "kernel_operator.h"
#include "qwen4_gemv_rows_tiling.h"

#if defined(__has_include) && __has_include("micro_api/kernel_micro_intf.h")
#include "micro_api/kernel_micro_intf.h"
#endif

namespace {
using AscendC::GlobalTensor;
using AscendC::LocalTensor;
using AscendC::RoundMode;
using AscendC::TBuf;
using AscendC::TPipe;
using AscendC::TPosition;
#if defined(__has_include) && __has_include("micro_api/kernel_micro_intf.h")
namespace MicroAPI = AscendC::MicroAPI;
#else
namespace MicroAPI = AscendC::Reg;
#endif
constexpr uint32_t TILE_M = 64;
#ifndef QWEN4_GEMV_TILE_N
#define QWEN4_GEMV_TILE_N 256
#endif
constexpr uint32_t TILE_N = QWEN4_GEMV_TILE_N;
constexpr uint32_t A_FRAC_M = 16;
constexpr uint32_t A_FRAC_K = 32;
constexpr uint32_t B_FRAC_N = 16;
constexpr uint32_t B_FRAC_K = 64;
constexpr uint32_t B_FRACS_PER_TILE = TILE_N / B_FRAC_N;
constexpr uint32_t A_FRAC_BYTES = A_FRAC_M * A_FRAC_K;
constexpr uint32_t B_FRAC_BYTES = 512;
constexpr uint32_t INT4_NUMS_IN_INT32 = 8;
constexpr uint32_t INT32_PER_B_FRAC = B_FRAC_BYTES / sizeof(int32_t);
constexpr uint32_t L1_K_M1 = 256;
static_assert(TILE_N * L1_K_M1 <= 65536, "KirinX90 double-buffered L0B capacity");
static_assert(TILE_N * (16 * (4 + 8 + 4 + 2) + 8) + 576 <= 131072, "KirinX90 UB capacity");

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113)
constexpr uint32_t M1_K_L0A_LIMIT = 2048;
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
constexpr uint32_t M1_K_L0A_LIMIT = 4096;
#endif

constexpr uint8_t EVT_L1 = 4;
constexpr uint8_t EVT_L0AB = 0;
constexpr uint8_t EVT_L0C = 0;
constexpr uint8_t EVT_S_SYNC = 0;
constexpr uint8_t EVT_WS0 = 0;
constexpr uint8_t EVT_WS1 = 1;
constexpr uint8_t EVT_S1_0 = 0;
constexpr uint8_t EVT_S1_1 = 1;
constexpr uint8_t EVT_PAR0 = 0;
constexpr uint8_t EVT_PAR1 = 1;
constexpr uint8_t EVT_YOUT = 0;
constexpr uint8_t EVT_X1S = 2;
constexpr uint8_t EVT_BIAS = 4;
constexpr uint8_t EVT_S1_DRAIN = 0;
constexpr uint8_t EVT_FIXDRAIN = 0;
constexpr uint8_t EVT_NV_L1AB = 0;
constexpr uint8_t EVT_NV_L1 = 1;
constexpr uint8_t EVT_NV_INS = 0;
constexpr uint8_t EVT_NV_YOUT = 0;
constexpr uint8_t EVT_NV_PGD = 1;
constexpr uint8_t EVT_NV_PVU = 1;
constexpr uint8_t EVT_NV_FXM = 6;
constexpr uint8_t EVT_NV_MFX = 7;
constexpr uint8_t EVT_NV_X1S = 2;
constexpr uint8_t EVT_NV_BIAS = 4;
constexpr uint32_t PER_VEG_NUM = 64;

__aicore__ inline uint32_t CeilDivU(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

__aicore__ inline uint32_t AlignU(uint32_t a, uint32_t b) { return CeilDivU(a, b) * b; }
} // namespace

class QuantBatchMatmulV4NewTplBase {
public:
    static constexpr MicroAPI::CastTrait castF32F16_ = {
        MicroAPI::RegLayout::ZERO,
        MicroAPI::SatMode::SAT,
        MicroAPI::MaskMergeMode::ZEROING,
        RoundMode::CAST_RINT,
    };
    static constexpr MicroAPI::CastTrait castF16F32_ = {
        MicroAPI::RegLayout::ZERO,
        MicroAPI::SatMode::SAT,
        MicroAPI::MaskMergeMode::ZEROING,
        RoundMode::CAST_NONE,
    };

    __aicore__ inline QuantBatchMatmulV4NewTplBase() {}

protected:
    __aicore__ inline void InitCommon(GM_ADDR x1GmAddr, GM_ADDR x2GmAddr, GM_ADDR biasGmAddr, GM_ADDR x1ScaleGmAddr,
                                      GM_ADDR x2ScaleGmAddr, GM_ADDR yGmAddr, const Qwen4GemvRowsTiling& tiling)
    {
        using namespace AscendC;
        m_ = static_cast<uint32_t>(tiling.m);
        n_ = static_cast<uint32_t>(tiling.n);
        k_ = static_cast<uint32_t>(tiling.k);
        gs_ = static_cast<uint32_t>(tiling.groupSize);
        hasBias_ = (tiling.hasBias != 0);
        n1Total_ = CeilDivU(n_, B_FRAC_N);
        gt_ = CeilDivU(k_, gs_);

        x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1GmAddr));
        x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(x2GmAddr));
        biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(biasGmAddr));
        x1ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x1ScaleGmAddr));
        x2ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(x2ScaleGmAddr));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yGmAddr));
    }

    __aicore__ inline void CopyL1OutToUb(LocalTensor<half> partial, LocalTensor<half> l1Out, uint32_t mAct,
                                         uint32_t nAct)
    {
        using namespace AscendC;
        DataCopyParams l12ub;
        l12ub.blockCount = static_cast<uint16_t>(mAct);
        l12ub.blockLen = static_cast<uint16_t>(nAct * sizeof(half) / 32U);
        l12ub.srcStride = static_cast<uint16_t>((TILE_N - nAct) * sizeof(half) / 32U);
        l12ub.dstStride = static_cast<uint16_t>((TILE_N - nAct) * sizeof(half) / 32U);
        DataCopy(partial, l1Out, l12ub);
    }

    __aicore__ inline void LoadScaleToL1(LocalTensor<int64_t> dst, uint32_t g, uint32_t n0, uint32_t nAct)
    {
        using namespace AscendC;
        if (gt_ == 1U) {
            LocalTensor<int64_t> deqCompact = deqCompactUb_.Get<int64_t>();
            DataCopyExtParams sParams;
            sParams.blockCount = 1;
            sParams.blockLen = static_cast<uint32_t>(nAct * sizeof(uint64_t));
            sParams.srcStride = 0;
            sParams.dstStride = 0;
            DataCopyPad(deqCompact, x2ScaleGm_[static_cast<uint64_t>(n0)], sParams, DataCopyPadExtParams<int64_t>());
            SetFlag<HardEvent::MTE2_S>(EVT_NV_BIAS);
            WaitFlag<HardEvent::MTE2_S>(EVT_NV_BIAS);
            DataCopyParams ub2l1;
            ub2l1.blockCount = 1;
            ub2l1.blockLen = static_cast<uint16_t>(nAct * sizeof(uint64_t) / 32U);
            ub2l1.srcStride = 0;
            ub2l1.dstStride = 0;
            DataCopy(dst, deqCompact, ub2l1);
            SetFlag<HardEvent::MTE3_MTE2>(EVT_NV_BIAS);
            WaitFlag<HardEvent::MTE3_MTE2>(EVT_NV_BIAS);
            SetFlag<HardEvent::MTE3_S>(EVT_NV_BIAS);
            WaitFlag<HardEvent::MTE3_S>(EVT_NV_BIAS);
        } else {
            DataCopyParams gm2l1;
            gm2l1.blockCount = 1;
            gm2l1.blockLen = static_cast<uint16_t>(nAct * sizeof(uint64_t) / 32U);
            gm2l1.srcStride = 0;
            gm2l1.dstStride = 0;
            DataCopy(dst, x2ScaleGm_[static_cast<uint64_t>(g) * n_ + n0], gm2l1);
        }
    }

    __aicore__ inline void LoadX2ToL1(LocalTensor<int32_t> dst, uint32_t j0, uint32_t n0, uint32_t tAct,
                                      uint32_t jTotal)
    {
        using namespace AscendC;
        const uint32_t t0 = n0 / B_FRAC_N;
        const uint64_t srcBase = static_cast<uint64_t>(j0 * n1Total_ + t0) * INT32_PER_B_FRAC;
        DataCopyExtParams bParams;
        bParams.blockCount = static_cast<uint16_t>(jTotal);
        bParams.blockLen = static_cast<uint32_t>(tAct * B_FRAC_BYTES);
        bParams.srcStride = static_cast<uint32_t>((n1Total_ - tAct) * B_FRAC_BYTES);
        bParams.dstStride = 0;
        bParams.rsv = 0;
        DataCopyPad(dst, x2Gm_[srcBase], bParams, DataCopyPadExtParams<int32_t>());
    }

    __aicore__ inline void LoadL1ToL0A(LocalTensor<int8_t> aL0, LocalTensor<int8_t> aL1, uint32_t aSlot, uint32_t n1t,
                                       uint32_t k1t)
    {
        using namespace AscendC;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113)
        const uint32_t totalFracs = n1t * k1t;
        LoadData2DParamsV2 params;
        params.mStartPosition = 0;
        params.kStartPosition = 0;
        params.mStep = 1;
        params.kStep = static_cast<uint16_t>(totalFracs);
        params.srcStride = 1;
        params.dstStride = 1;
        params.ifTranspose = false;
        LoadData(aL0[0], aL1[aSlot], params);
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        for (uint32_t m1 = 0; m1 < n1t; ++m1) {
            LoadData2DParams params;
            params.startIndex = 0;
            params.repeatTimes = static_cast<uint8_t>(k1t);
            params.srcStride = static_cast<uint16_t>(n1t);
            params.dstGap = 0;
            params.ifTranspose = false;
            LoadData(aL0[m1 * k1t * A_FRAC_BYTES], aL1[aSlot + m1 * A_FRAC_BYTES], params);
        }
#endif
    }

    __aicore__ inline void LoadL1ToL0B(LocalTensor<int8_t> bL0, LocalTensor<int8_t> bL1, uint32_t bSlot, uint32_t tAct,
                                       uint32_t jTotal)
    {
        using namespace AscendC;
        const uint32_t totalFracs = jTotal * tAct;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        LoadData2DParams params;
        params.startIndex = 0;
        params.repeatTimes = static_cast<uint8_t>(totalFracs);
        params.srcStride = 1;
        params.dstGap = 0;
        params.ifTranspose = false;
        LoadData(bL0[0], bL1[bSlot], params);
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113)
        LoadData2DParamsV2 params;
        params.mStartPosition = 0;
        params.kStartPosition = 0;
        params.mStep = 1;
        params.kStep = static_cast<uint16_t>(totalFracs);
        params.srcStride = 1;
        params.dstStride = 1;
        params.ifTranspose = false;
        LoadData(bL0[0], bL1[bSlot], params);
#endif
    }

    __aicore__ inline uint32_t Min(uint32_t a, uint32_t b) { return (a < b) ? a : b; }

    GlobalTensor<int8_t> x1Gm_;
    GlobalTensor<int32_t> x2Gm_;
    GlobalTensor<half> biasGm_;
    GlobalTensor<float> x1ScaleGm_;
    GlobalTensor<int64_t> x2ScaleGm_;
    GlobalTensor<half> yGm_;

    TPipe pipe_;
    TBuf<TPosition::VECCALC> deqCompactUb_;

    uint32_t m_ = 0;
    uint32_t n_ = 0;
    uint32_t k_ = 0;
    uint32_t gs_ = 0;
    uint32_t n1Total_ = 0;
    uint32_t gt_ = 0;
    bool hasBias_ = false;
};

class QuantBatchMatmulV4M1Kernel : public QuantBatchMatmulV4NewTplBase {
public:
    __aicore__ inline QuantBatchMatmulV4M1Kernel() {}
    __aicore__ inline void Init(GM_ADDR x1GmAddr, GM_ADDR x2GmAddr, GM_ADDR biasGmAddr, GM_ADDR x1ScaleGmAddr,
                                GM_ADDR x2ScaleGmAddr, GM_ADDR yGmAddr, const Qwen4GemvRowsTiling& tiling)
    {
        using namespace AscendC;
        InitCommon(x1GmAddr, x2GmAddr, biasGmAddr, x1ScaleGmAddr, x2ScaleGmAddr, yGmAddr, tiling);
        nt_ = CeilDivU(n_, TILE_N);
        kOverL0a_ = (k_ > M1_K_L0A_LIMIT);
        l1kEff_ = L1_K_M1;
        if (kOverL0a_) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113)
            if (k_ % 256U == 0U) {
                l1kEff_ = 256U;
            } else {
                l1kEff_ = 128U;
            }
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            if (k_ % 512U == 0U) {
                l1kEff_ = 512U;
            } else if (k_ % 256U == 0U) {
                l1kEff_ = 256U;
            } else {
                l1kEff_ = 128U;
            }
#endif
        }
        k1t_ = k_ / l1kEff_;
        l0Loops_ = l1kEff_ / gs_;
        InitBuffers();
        InitTokens();
    }

    __aicore__ inline void Process()
    {
        using namespace AscendC;
        LoadX1AllToL1ThenL0A();
        LocalTensor<float> x1ScaleUb = x1ScaleUb_.Get<float>();
        DataCopyExtParams x1sParams;
        x1sParams.blockCount = 1;
        x1sParams.blockLen = static_cast<uint16_t>(m_ * sizeof(float));
        x1sParams.srcStride = 0;
        x1sParams.dstStride = 0;
        DataCopyPad(x1ScaleUb, x1ScaleGm_[0], x1sParams, DataCopyPadExtParams<float>());
        SetFlag<HardEvent::MTE2_V>(EVT_NV_X1S);
        WaitFlag<HardEvent::MTE2_V>(EVT_NV_X1S);
        // One 32-byte block per row allows an aligned vector broadcast.
        Brcb(x1ScaleBlocks_.Get<float>(), x1ScaleUb, 1, {1, 8});
        PipeBarrier<PIPE_V>();
        for (uint32_t nt = 0; nt < nt_; ++nt) {
            const uint32_t n0 = nt * TILE_N;
            const uint32_t nAct = Min(TILE_N, n_ - n0);
            LoadDeqScaleForNTile(n0, nAct);
            ProcessNTile(nt, n0, nAct);
        }
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        WaitFlag<HardEvent::V_MTE2>(EVT_NV_BIAS);
        WaitFlag<HardEvent::MTE3_V>(EVT_NV_YOUT);
        WaitFlag<HardEvent::M_MTE2>(0);
        WaitFlag<HardEvent::M_MTE2>(1);
        if (kOverL0a_) {
            WaitFlag<HardEvent::M_MTE1>(EVT_NV_L1AB);
        }
        WaitFlag<HardEvent::FIX_MTE2>(EVT_NV_L1);
        WaitFlag<HardEvent::V_MTE1>(EVT_NV_PVU);
        WaitFlag<HardEvent::MTE1_FIX>(EVT_NV_MFX);
    }

private:
    __aicore__ inline void InitBuffers()
    {
        using namespace AscendC;
        pipe_.InitBuffer(aBufL1_, k_ * A_FRAC_M);
        pipe_.InitBuffer(bBufL0_, 2U * l1kEff_ * TILE_N / 2);
        pipe_.InitBuffer(sBufL1_, gt_ * TILE_N * sizeof(uint64_t));
        pipe_.InitBuffer(outBufL1_, 4U * A_FRAC_M * TILE_N * sizeof(half));
        if (kOverL0a_) {
            pipe_.InitBuffer(aBufL0_, 2U * l1kEff_ * A_FRAC_M);
        } else {
            pipe_.InitBuffer(aBufL0_, k_ * A_FRAC_M);
        }
        pipe_.InitBuffer(cBufL0_, 2U * A_FRAC_M * TILE_N * sizeof(int32_t));
        pipe_.InitBuffer(accUb_, A_FRAC_M * TILE_N * sizeof(float));
        pipe_.InitBuffer(partialUb_, 4U * A_FRAC_M * TILE_N * sizeof(half));
        pipe_.InitBuffer(stagingFp32Ub_, A_FRAC_M * TILE_N * sizeof(float));
        pipe_.InitBuffer(yOutUb_, A_FRAC_M * TILE_N * sizeof(half));
        pipe_.InitBuffer(deqCompactUb_, TILE_N * sizeof(uint64_t));
        pipe_.InitBuffer(x1ScaleUb_, A_FRAC_M * sizeof(float));
        pipe_.InitBuffer(x1ScaleBlocks_, 8U * 32U);
        pipe_.InitBuffer(biasUb_, 512U);
    }

    __aicore__ inline void InitTokens()
    {
        using namespace AscendC;
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        SetFlag<HardEvent::V_MTE2>(EVT_NV_BIAS);
        SetFlag<HardEvent::MTE3_V>(EVT_NV_YOUT);
        SetFlag<HardEvent::M_MTE2>(0);
        SetFlag<HardEvent::M_MTE2>(1);
        if (kOverL0a_) {
            SetFlag<HardEvent::M_MTE1>(EVT_NV_L1AB);
        }
        SetFlag<HardEvent::FIX_MTE2>(EVT_NV_L1);
        SetFlag<HardEvent::V_MTE1>(EVT_NV_PVU);
        SetFlag<HardEvent::MTE1_FIX>(EVT_NV_MFX);
    }

    __aicore__ inline void LoadX1AllToL1ThenL0A()
    {
        using namespace AscendC;
        LocalTensor<int8_t> aL1 = aBufL1_.Get<int8_t>();
        LocalTensor<int8_t> aL0 = aBufL0_.Get<int8_t>();
        Nd2NzParams nd2nz;
        nd2nz.ndNum = 1;
        nd2nz.nValue = static_cast<uint16_t>(m_);
        nd2nz.dValue = static_cast<uint16_t>(k_);
        nd2nz.srcNdMatrixStride = 0;
        nd2nz.srcDValue = static_cast<uint16_t>(k_);
        nd2nz.dstNzC0Stride = static_cast<uint16_t>(A_FRAC_M);
        nd2nz.dstNzNStride = 1;
        nd2nz.dstNzMatrixStride = 0;
        DataCopy(aL1, x1Gm_[0], nd2nz);
        SetFlag<HardEvent::MTE2_MTE1>(EVT_NV_L1AB);
        WaitFlag<HardEvent::MTE2_MTE1>(EVT_NV_L1AB);

        if (kOverL0a_) {
            return;
        }
        const uint32_t k1tTotal = k_ / A_FRAC_K;
        LoadL1ToL0A(aL0, aL1, 0U, 1U, k1tTotal);
        SetFlag<HardEvent::MTE1_M>(EVT_NV_L1AB);
    }

    __aicore__ inline void LoadX1SegL1ToL0A(LocalTensor<int8_t> aL0, LocalTensor<int8_t> aL1, uint32_t srcOff,
                                            uint32_t dstOff, uint32_t k1tSeg)
    {
        using namespace AscendC;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113)
        LoadData2DParamsV2 params;
        params.mStartPosition = 0;
        params.kStartPosition = 0;
        params.mStep = 1;
        params.kStep = static_cast<uint16_t>(k1tSeg);
        params.srcStride = 1;
        params.dstStride = 1;
        params.ifTranspose = false;
        LoadData(aL0[dstOff], aL1[srcOff], params);
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        LoadData2DParams params;
        params.startIndex = 0;
        params.repeatTimes = static_cast<uint8_t>(k1tSeg);
        params.srcStride = 1;
        params.dstGap = 0;
        params.ifTranspose = false;
        LoadData(aL0[dstOff], aL1[srcOff], params);
#endif
    }

    __aicore__ inline void LoadDeqScaleForNTile(uint32_t n0, uint32_t nAct)
    {
        using namespace AscendC;
        WaitFlag<HardEvent::FIX_MTE2>(EVT_NV_L1);
        LocalTensor<int64_t> sL1I64 = sBufL1_.Get<int64_t>();
        if (gt_ == 1U) {
            LocalTensor<int64_t> deqCompact = deqCompactUb_.Get<int64_t>();
            DataCopyExtParams sParams;
            sParams.blockCount = 1;
            sParams.blockLen = static_cast<uint32_t>(nAct * sizeof(uint64_t));
            sParams.srcStride = 0;
            sParams.dstStride = 0;
            DataCopyPad(deqCompact, x2ScaleGm_[static_cast<uint64_t>(n0)], sParams, DataCopyPadExtParams<int64_t>());
            SetFlag<HardEvent::MTE2_S>(EVT_NV_BIAS);
            WaitFlag<HardEvent::MTE2_S>(EVT_NV_BIAS);
            DataCopyParams ub2l1;
            ub2l1.blockCount = 1;
            ub2l1.blockLen = static_cast<uint16_t>(nAct * sizeof(uint64_t) / 32U);
            ub2l1.srcStride = 0;
            ub2l1.dstStride = 0;
            DataCopy(sL1I64, deqCompact, ub2l1);
            SetFlag<HardEvent::MTE3_MTE2>(EVT_NV_BIAS);
            WaitFlag<HardEvent::MTE3_MTE2>(EVT_NV_BIAS);
            SetFlag<HardEvent::MTE3_S>(EVT_NV_BIAS);
            WaitFlag<HardEvent::MTE3_S>(EVT_NV_BIAS);
        } else {
            DataCopyParams gm2l1;
            gm2l1.blockCount = static_cast<uint16_t>(gt_);
            gm2l1.blockLen = static_cast<uint16_t>(nAct * sizeof(uint64_t) / 32U);
            gm2l1.srcStride = static_cast<uint16_t>((n_ - nAct) * sizeof(uint64_t) / 32U);
            gm2l1.dstStride = 0;
            DataCopy(sL1I64, x2ScaleGm_[static_cast<uint64_t>(n0)], gm2l1);
        }
        SetFlag<HardEvent::MTE2_FIX>(EVT_NV_L1);
    }

    __aicore__ inline void LoadX2GMToL0B(LocalTensor<int8_t> bL0, uint32_t bSlot, uint32_t j0Start, uint32_t t0,
                                         uint32_t tAct, uint32_t jTotal)
    {
        using namespace AscendC;
        const uint32_t bytesPerRow = tAct * B_FRAC_BYTES;
        __gm__ int8_t* gmByteBase = reinterpret_cast<__gm__ int8_t*>(const_cast<__gm__ int32_t*>(x2Gm_.GetPhyAddr()));

        for (uint32_t j = 0; j < jTotal; ++j) {
            const uint32_t j0 = j0Start + j;
            const uint64_t srcByteOffset = (static_cast<uint64_t>(j0) * n1Total_ + t0) * B_FRAC_BYTES;
            const uint32_t dstByteOffset = bSlot + static_cast<uint32_t>(j) * bytesPerRow;

            GlobalTensor<int8_t> srcView;
            srcView.SetGlobalBuffer(gmByteBase + srcByteOffset);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113)
            LoadData2DParamsV2 params;
            params.mStartPosition = 0;
            params.kStartPosition = 0;
            params.mStep = 1;
            params.kStep = static_cast<uint16_t>(tAct);
            params.srcStride = 1;
            params.dstStride = static_cast<uint16_t>(tAct);
            params.ifTranspose = false;
            params.sid = 0;
            LoadData(bL0[dstByteOffset], srcView, params);
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            LoadData2DParams params;
            params.startIndex = 0;
            params.repeatTimes = static_cast<uint8_t>(tAct);
            params.srcStride = 1;
            params.dstGap = 0;
            params.sid = 0;
            params.ifTranspose = false;
            params.addrMode = 0;
            LoadData(bL0[dstByteOffset], srcView, params);
#endif
        }
    }

    __aicore__ inline void QueueWeightSlab(LocalTensor<int8_t> bL0, uint32_t slot, uint32_t slab, uint32_t t0,
                                           uint32_t tAct, uint32_t jTotalL1)
    {
        using namespace AscendC;
        const uint32_t byteOffset = slot * l1kEff_ * TILE_N / 2;
        const uint32_t j0 = slab * (l1kEff_ / B_FRAC_K);
        WaitFlag<HardEvent::M_MTE2>(slot);
        LoadX2GMToL0B(bL0, byteOffset, j0, t0, tAct, jTotalL1);
        SetFlag<HardEvent::MTE2_M>(slot);
    }

    __aicore__ inline void ProcessNTile(uint32_t nt, uint32_t n0, uint32_t nAct)
    {
        using namespace AscendC;
        const uint32_t tAct = CeilDivU(nAct, B_FRAC_N);
        const uint32_t nFracAligned = tAct * B_FRAC_N;
        const uint32_t jTotalL1 = l1kEff_ / B_FRAC_K;

        LocalTensor<uint64_t> sU64 = sBufL1_.Get<uint64_t>();
        LocalTensor<int8_t> aL0 = aBufL0_.Get<int8_t>();
        LocalTensor<int8_t> aL1Local = aBufL1_.Get<int8_t>();
        LocalTensor<int8_t> bL0 = bBufL0_.Get<int8_t>();
        LocalTensor<int32_t> cL0 = cBufL0_.Get<int32_t>();
        LocalTensor<half> l1Out = outBufL1_.Get<half>();
        LocalTensor<half> partial = partialUb_.Get<half>();
        LocalTensor<float> acc = accUb_.Get<float>();
        LocalTensor<float> staging = stagingFp32Ub_.Get<float>();

        const uint32_t t0 = n0 / B_FRAC_N;
        if (nt == 0U) {
            QueueWeightSlab(bL0, 0, 0, t0, tAct, jTotalL1);
        }
        for (uint32_t j1 = 0; j1 < k1t_; ++j1) {
            const uint32_t bIndex = (nt * k1t_ + j1) % 2U;
            const uint32_t nextSlot = 1U - bIndex;
            if (j1 + 1U < k1t_) {
                QueueWeightSlab(bL0, nextSlot, j1 + 1U, t0, tAct, jTotalL1);
            } else if (nt + 1U < nt_) {
                const uint32_t nextN = n0 + TILE_N;
                const uint32_t nextFrac = CeilDivU(Min(TILE_N, n_ - nextN), B_FRAC_N);
                QueueWeightSlab(bL0, nextSlot, 0, nextN / B_FRAC_N, nextFrac, jTotalL1);
            }
            const uint32_t midPP = j1 % 2U;
            const uint32_t k1Base = j1 * l1kEff_;
            const uint32_t bSlot = bIndex * l1kEff_ * TILE_N / 2;
            const uint32_t l1Slot = midPP * A_FRAC_M * TILE_N;
            const uint32_t s1SegBase = j1 * (l1kEff_ / gs_) * TILE_N;
            if (kOverL0a_) {
                WaitFlag<HardEvent::M_MTE1>(EVT_NV_L1AB);
                LoadX1SegL1ToL0A(aL0, aL1Local, k1Base * A_FRAC_M, midPP * l1kEff_ * A_FRAC_M, l1kEff_ / A_FRAC_K);
                SetFlag<HardEvent::MTE1_M>(EVT_NV_L1AB);
            }

            for (uint32_t i0 = 0; i0 < l0Loops_; ++i0) {
                const uint32_t innerPP = (j1 * l0Loops_ + i0) % 4U;
                const uint32_t cSlot = innerPP % 2U;
                auto cTile = cL0[cSlot * A_FRAC_M * TILE_N];
                const uint32_t l1OutSlot = innerPP * A_FRAC_M * TILE_N;
                const uint32_t l0aOffset = kOverL0a_ ? (midPP * l1kEff_ + i0 * gs_) * A_FRAC_M :
                                                       (k1Base + i0 * gs_) * A_FRAC_M;
                const uint32_t s1Offset = s1SegBase + i0 * TILE_N;
                const uint32_t l0bOffset = i0 * (gs_ / B_FRAC_K * tAct * B_FRAC_BYTES);
                if (kOverL0a_) {
                    if (i0 == 0U) {
                        WaitFlag<HardEvent::MTE1_M>(EVT_NV_L1AB);
                    }
                } else if (nt == 0U && j1 == 0U && i0 == 0U) {
                    WaitFlag<HardEvent::MTE1_M>(EVT_NV_L1AB);
                }

                if (i0 == 0U) {
                    WaitFlag<HardEvent::MTE2_M>(bIndex);
                }
                WaitFlag<HardEvent::FIX_M>(cSlot);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cTile.GetPhyAddr()),
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + l0aOffset),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + bSlot + l0bOffset), 0,
                         static_cast<uint16_t>(A_FRAC_M), static_cast<uint16_t>(gs_),
                         static_cast<uint16_t>(nFracAligned), 0, false, false, true);
#else
#error "Unsupported NPU architecture for mad_s8s4"
#endif
                PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_FIX>(cSlot);
                WaitFlag<HardEvent::M_FIX>(cSlot);
                if (i0 == l0Loops_ - 1U) {
                    SetFlag<HardEvent::M_MTE2>(bIndex);
                    if (kOverL0a_) {
                        SetFlag<HardEvent::M_MTE1>(EVT_NV_L1AB);
                    }
                }
                if (j1 == 0U && i0 == 0U) {
                    WaitFlag<HardEvent::MTE2_FIX>(EVT_NV_L1);
                }
                WaitFlag<HardEvent::MTE1_FIX>(EVT_NV_MFX);
                FixpipeParamsV220 fixParams{};
                fixParams.mSize = static_cast<uint16_t>(m_);
                fixParams.nSize = static_cast<uint16_t>(nAct);
                fixParams.srcStride = static_cast<uint16_t>(A_FRAC_M);
                fixParams.dstStride = TILE_N;
                fixParams.ndNum = 1;
                fixParams.quantPre = QuantMode_t::VDEQF16;
                fixParams.deqScalar = 0;
                Fixpipe(l1Out[l1OutSlot], cTile, sU64[s1Offset], fixParams);
                // Keep the FIX-to-M/MTE1 fences and let S queue the next slab.
                SetFlag<HardEvent::FIX_M>(cSlot);
                SetFlag<HardEvent::FIX_MTE1>(EVT_NV_FXM);
                WaitFlag<HardEvent::FIX_MTE1>(EVT_NV_FXM);
                WaitFlag<HardEvent::V_MTE1>(EVT_NV_PVU);
                {
                    DataCopyParams l12ub;
                    l12ub.blockCount = static_cast<uint16_t>(m_);
                    l12ub.blockLen = static_cast<uint16_t>(nAct * sizeof(half) / 32U);
                    l12ub.srcStride = 0;
                    l12ub.dstStride = 0;
                    DataCopy(partial[innerPP * A_FRAC_M * TILE_N], l1Out[l1OutSlot], l12ub);
                }
                SetFlag<HardEvent::MTE1_FIX>(EVT_NV_MFX);
                SetFlag<HardEvent::MTE1_V>(EVT_NV_PGD);
                WaitFlag<HardEvent::MTE1_V>(EVT_NV_PGD);
                const bool isFirst = (j1 == 0U && i0 == 0U);
                if (isFirst) {
                    Cast(acc, partial[innerPP * A_FRAC_M * TILE_N], RoundMode::CAST_NONE,
                         static_cast<int32_t>(m_ * TILE_N));
                } else {
                    Cast(staging, partial[innerPP * A_FRAC_M * TILE_N], RoundMode::CAST_NONE,
                         static_cast<int32_t>(m_ * TILE_N));
                    Add(acc, acc, staging, static_cast<int32_t>(m_ * TILE_N));
                }
                SetFlag<HardEvent::V_MTE1>(EVT_NV_PVU);
            }
        }
        SetFlag<HardEvent::FIX_MTE2>(EVT_NV_L1);
        FinalizeTile(acc, n0, nAct);
    }

    __aicore__ inline void FinalizeTile(LocalTensor<float> acc, uint32_t n0, uint32_t nAct)
    {
        using namespace AscendC;
        LocalTensor<half> yOut = yOutUb_.Get<half>();
        WaitFlag<HardEvent::MTE3_V>(EVT_NV_YOUT);
        LocalTensor<float> x1ScaleUb = x1ScaleBlocks_.Get<float>();
        LocalTensor<half> biasUb = biasUb_.Get<half>();
        uint32_t biasWinStart = 0;
        uint32_t biasOffset = 0;
        if (hasBias_) {
            WaitFlag<HardEvent::V_MTE2>(EVT_NV_BIAS);
            biasWinStart = (n_ >= TILE_N) ? (n_ - TILE_N) : 0U;
            biasWinStart = Min(n0, biasWinStart);
            const uint32_t biasWinLen = Min(TILE_N, n_ - biasWinStart);
            biasOffset = n0 - biasWinStart;
            DataCopyExtParams biasParams;
            biasParams.blockCount = 1;
            biasParams.blockLen = static_cast<uint16_t>(biasWinLen * sizeof(half));
            biasParams.srcStride = 0;
            biasParams.dstStride = 0;
            DataCopyPad(biasUb, biasGm_[biasWinStart], biasParams, DataCopyPadExtParams<half>());
            SetFlag<HardEvent::MTE2_V>(EVT_NV_BIAS);
            WaitFlag<HardEvent::MTE2_V>(EVT_NV_BIAS);
        }
        const uint16_t activeRows = static_cast<uint16_t>(m_);
        __VEC_SCOPE__
        {
            __ubuf__ float* accAddr = reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr());
            __ubuf__ half* yOutAddr = reinterpret_cast<__ubuf__ half*>(yOut.GetPhyAddr());
            __ubuf__ float* scaleAddr = reinterpret_cast<__ubuf__ float*>(x1ScaleUb.GetPhyAddr());
            __ubuf__ half* biasAddr = reinterpret_cast<__ubuf__ half*>(biasUb.GetPhyAddr());
            uint16_t perRowLoopNum = static_cast<uint16_t>(CeilDivU(nAct, PER_VEG_NUM));
            uint16_t biasOn = static_cast<uint16_t>(hasBias_ ? 1U : 0U);
            uint16_t biasOff = static_cast<uint16_t>(biasOffset);
            for (uint16_t row = 0; row < activeRows; ++row) {
                MicroAPI::RegTensor<float> bcastReg;
                MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(bcastReg, scaleAddr + row * 8U);
                uint32_t remaining = nAct;
                for (uint16_t j = 0; j < perRowLoopNum; j++) {
                    MicroAPI::MaskReg preg = MicroAPI::UpdateMask<float>(remaining);
                    MicroAPI::RegTensor<float> accReg;
                    MicroAPI::DataCopy(accReg, accAddr + row * TILE_N + j * PER_VEG_NUM);
                    MicroAPI::Mul<float>(accReg, accReg, bcastReg, preg);
                    if (biasOn != 0U) {
                        MicroAPI::RegTensor<half> biasH;
                        MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(
                            biasH, biasAddr + biasOff + j * PER_VEG_NUM);
                        MicroAPI::RegTensor<float> biasF;
                        MicroAPI::Cast<float, half, castF16F32_>(biasF, biasH, preg);
                        MicroAPI::Add<float>(accReg, accReg, biasF, preg);
                    }
                    MicroAPI::RegTensor<half> yReg;
                    MicroAPI::Cast<half, float, castF32F16_>(yReg, accReg, preg);
                    MicroAPI::DataCopy<half, MicroAPI::StoreDist::DIST_PACK_B32>(
                        yOutAddr + row * TILE_N + j * PER_VEG_NUM, yReg, preg);
                }
            }
        }
        if (hasBias_) {
            SetFlag<HardEvent::V_MTE2>(EVT_NV_BIAS);
        }
        SetFlag<HardEvent::V_MTE3>(EVT_NV_YOUT);
        WaitFlag<HardEvent::V_MTE3>(EVT_NV_YOUT);

        DataCopyExtParams outParams;
        outParams.blockCount = static_cast<uint16_t>(m_);
        outParams.blockLen = static_cast<uint16_t>(nAct * sizeof(half));
        outParams.srcStride = 0;
        outParams.dstStride = static_cast<uint32_t>((n_ - nAct) * sizeof(half));
        DataCopyPad(yGm_[n0], yOut, outParams);
        SetFlag<HardEvent::MTE3_V>(EVT_NV_YOUT);
    }

    TBuf<TPosition::A1> aBufL1_;
    TBuf<TPosition::A1> sBufL1_;
    TBuf<TPosition::C1> outBufL1_;
    TBuf<TPosition::A2> aBufL0_;
    TBuf<TPosition::B2> bBufL0_;
    TBuf<TPosition::CO1> cBufL0_;
    TBuf<TPosition::VECCALC> accUb_;
    TBuf<TPosition::VECCALC> partialUb_;
    TBuf<TPosition::VECCALC> stagingFp32Ub_;
    TBuf<TPosition::VECCALC> yOutUb_;
    TBuf<TPosition::VECCALC> x1ScaleUb_;
    TBuf<TPosition::VECCALC> x1ScaleBlocks_;
    TBuf<TPosition::VECCALC> biasUb_;
    TBuf<TPosition::VECCALC> deqCompactUb_;

    uint32_t nt_ = 0;
    uint32_t k1t_ = 0;
    uint32_t l0Loops_ = 0;
    uint32_t l1kEff_ = L1_K_M1;
    bool kOverL0a_ = false;
};
