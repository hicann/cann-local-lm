// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "gdn_recurrent_fused_tiling.h"
#include "gdn_recurrent_fused_math.h"
#include "w8a8_decode_burst.h"

namespace {
using namespace AscendC;
using namespace gdn_fused;
namespace V = AscendC::MicroAPI;

constexpr uint32_t kUbArenaFloats = 31744U; // 124 KiB <= 128 KiB
static_assert(kUbArenaFloats * sizeof(float) <= 128U * 1024U, "UB capacity exceeded");
static_assert(3U * kSlots * kChannels * sizeof(half) <= 1024U * 1024U, "L1 capacity exceeded");

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SyncPipe()
{
    set_flag(Src, Dst, EVENT_ID0);
    wait_flag(Src, Dst, EVENT_ID0);
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void SetEv01(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID0);
    } else {
        set_flag(Src, Dst, EVENT_ID1);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ inline void WaitEv01(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID0);
    } else {
        wait_flag(Src, Dst, EVENT_ID1);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ __attribute__((noinline)) void SetEv17(uint32_t s)
{
    if (s == 0U) {
        set_flag(Src, Dst, EVENT_ID1);
    } else if (s == 1U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else if (s == 2U) {
        set_flag(Src, Dst, EVENT_ID3);
    } else if (s == 3U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else if (s == 4U) {
        set_flag(Src, Dst, EVENT_ID5);
    } else if (s == 5U) {
        set_flag(Src, Dst, EVENT_ID6);
    } else {
        set_flag(Src, Dst, EVENT_ID7);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ __attribute__((noinline)) void WaitEv17(uint32_t s)
{
    if (s == 0U) {
        wait_flag(Src, Dst, EVENT_ID1);
    } else if (s == 1U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else if (s == 2U) {
        wait_flag(Src, Dst, EVENT_ID3);
    } else if (s == 3U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else if (s == 4U) {
        wait_flag(Src, Dst, EVENT_ID5);
    } else if (s == 5U) {
        wait_flag(Src, Dst, EVENT_ID6);
    } else {
        wait_flag(Src, Dst, EVENT_ID7);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ __attribute__((noinline)) void SetEv25(uint32_t c)
{
    if (c == 0U) {
        set_flag(Src, Dst, EVENT_ID2);
    } else if (c == 1U) {
        set_flag(Src, Dst, EVENT_ID3);
    } else if (c == 2U) {
        set_flag(Src, Dst, EVENT_ID4);
    } else {
        set_flag(Src, Dst, EVENT_ID5);
    }
}

template <pipe_t Src, pipe_t Dst>
__aicore__ __attribute__((noinline)) void WaitEv25(uint32_t c)
{
    if (c == 0U) {
        wait_flag(Src, Dst, EVENT_ID2);
    } else if (c == 1U) {
        wait_flag(Src, Dst, EVENT_ID3);
    } else if (c == 2U) {
        wait_flag(Src, Dst, EVENT_ID4);
    } else {
        wait_flag(Src, Dst, EVENT_ID5);
    }
}

template <typename T>
__aicore__ inline GlobalTensor<T> Bind(GM_ADDR address, uint64_t count)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address), count);
    return tensor;
}

__simd_vf__ inline void ProcessGdnRowVF(__ubuf__ half* x, __ubuf__ half* gate, __ubuf__ half* gain,
                                        __ubuf__ int8_t* codes, __ubuf__ float* stepOut, __ubuf__ float* scratch,
                                        float epsilon)
{
    __ubuf__ float* meansBuf = scratch;
    __ubuf__ half* invHalfBuf = reinterpret_cast<__ubuf__ half*>(scratch + 64U);
    auto hm = V::CreateMask<half>();
    auto fm = V::CreateMask<float>();
    auto first = V::CreateMask<float, V::MaskPattern::VL1>();
    auto mHeads = V::CreateMask<float, V::MaskPattern::VL32>();

    for (uint16_t h = 0U; h < static_cast<uint16_t>(kHeads); h += 2U) {
        const uint32_t off = static_cast<uint32_t>(h) * kWidth;
        V::RegTensor<half> xh0, xh1;
        V::DataCopy(xh0, x + off);
        V::DataCopy(xh1, x + off + kWidth);
        V::RegTensor<float> e0, o0, e1, o1, s0, s1;
        V::Cast<float, half, kEven>(e0, xh0, hm);
        V::Cast<float, half, kOdd>(o0, xh0, hm);
        V::Cast<float, half, kEven>(e1, xh1, hm);
        V::Cast<float, half, kOdd>(o1, xh1, hm);
        V::Mul(e0, e0, e0, fm);
        V::Mul(e1, e1, e1, fm);
        V::Mula(e0, o0, o0, fm);
        V::Mula(e1, o1, o1, fm);
        V::ReduceSum(s0, e0, fm);
        V::ReduceSum(s1, e1, fm);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h, s0, first);
        V::DataCopy<float, V::StoreDist::DIST_FIRST_ELEMENT_B32>(meansBuf + h + 1U, s1, first);
    }
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

    {
        V::RegTensor<float> m, root, ones, inv;
        V::RegTensor<half> invH;
        V::DataCopy(m, meansBuf);
        V::Muls(m, m, 1.0f / static_cast<float>(kWidth), mHeads);
        V::Adds(m, m, epsilon, mHeads);
        V::Sqrt(root, m, mHeads);
        V::Duplicate(ones, 1.0f, mHeads);
        V::Div(inv, ones, root, mHeads);
        V::Cast<half, float, kRoundF2H>(invH, inv, mHeads);
        V::DataCopy<half, V::StoreDist::DIST_PACK_B32>(invHalfBuf, invH, mHeads);
    }
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

    V::RegTensor<half> scalesH, negClamp, oneH, maxH0, maxH1;
    V::DataCopy(scalesH, gain);
    V::Duplicate(negClamp, static_cast<half>(-10.5f), hm);
    V::Duplicate(oneH, static_cast<half>(1.0f), hm);
    V::Duplicate(maxH0, static_cast<half>(0.0f), hm);
    V::Duplicate(maxH1, static_cast<half>(0.0f), hm);

    for (uint16_t h = 0U; h < static_cast<uint16_t>(kHeads); h += 2U) {
        V::RegTensor<half> f0, f1, v0, v1, z0, z1, d0, d1, p0, p1, a0, a1;
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(f0, invHalfBuf + h);
        V::DataCopy<half, V::LoadDist::DIST_BRC_B16>(f1, invHalfBuf + h + 1U);
        const uint32_t off = static_cast<uint32_t>(h) * kWidth;
        V::DataCopy(z0, gate + off);
        V::DataCopy(z1, gate + off + kWidth);
        V::DataCopy(v0, x + off);
        V::DataCopy(v1, x + off + kWidth);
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
        vrec(p0, d0, hm, __cce_simd::MODE_ZEROING);
        vrec(p1, d1, hm, __cce_simd::MODE_ZEROING);
        V::Mul(v0, v0, p0, hm);
        V::Mul(v1, v1, p1, hm);
        V::DataCopy(x + off, v0, hm);
        V::DataCopy(x + off + kWidth, v1, hm);
        V::Abs(a0, v0, hm);
        V::Abs(a1, v1, hm);
        V::Max(maxH0, maxH0, a0, hm);
        V::Max(maxH1, maxH1, a1, hm);
    }
    V::Max(maxH0, maxH0, maxH1, hm);

    V::RegTensor<float> even, odd, rowScale, epsTiny, oneF, invQ;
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

    V::RegTensor<half> invTmp, invVec;
    V::Cast<half, float, kNarrow>(invTmp, invQ, first);
    V::Duplicate<half, V::HighLowPart::LOWEST>(invVec, invTmp, hm);
    V::LocalMemBar<V::MemType::VEC_STORE, V::MemType::VEC_LOAD>();

    for (uint16_t col = 0U; col < static_cast<uint16_t>(kChannels); col += 256U) {
        V::RegTensor<half> q0, q1;
        V::RegTensor<int8_t> c0, c1;
        V::DataCopy(q0, x + col);
        V::DataCopy(q1, x + col + 128U);
        V::Mul(q0, q0, invVec, hm);
        V::Mul(q1, q1, invVec, hm);
        V::Cast<int8_t, half, kNarrow>(c0, q0, hm);
        V::Cast<int8_t, half, kNarrow>(c1, q1, hm);
        V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(codes + col, c0, hm);
        V::DataCopy<int8_t, V::StoreDist::DIST_PACK_B16>(codes + col + 128U, c1, hm);
    }
}

// The existing NZ64 projection stores [K/64, N/16, 4, 16, 16]. Retain its
// original K=32 MMAD order and feed the FP16 result directly from L1 to UB.
constexpr uint32_t kGateWidth = 2U * kHeads;
constexpr uint32_t kGateHidden = 2048U;
constexpr uint32_t kFrac = 16U;
constexpr uint32_t kGateStep = 32U;
constexpr uint32_t kGateL1 = kGateHidden * (kFrac + kGateWidth) + kSlots * kGateWidth;
static_assert((3U * kSlots * kChannels + kGateL1) * sizeof(half) <= 1024U * 1024U);

__aicore__ inline void ProjectGate(LocalMemAllocator<Hardware::L1>& l1, const GlobalTensor<half>& mixed,
                                   const GlobalTensor<half>& weight, LocalTensor<half> gateA, LocalTensor<half> gateB,
                                   uint32_t live)
{
    auto x = l1.Alloc<TPosition::A1, half, kFrac * kGateHidden>();
    auto w = l1.Alloc<TPosition::B1, half, kGateHidden * kGateWidth>();
    auto result = l1.Alloc<TPosition::A1, half, kSlots * kGateWidth>();
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a = l0a.Alloc<TPosition::A2, half, kFrac * kGateHidden>();
    auto b = l0b.Alloc<TPosition::B2, half, 2U * kGateStep * kGateWidth>();
    auto acc = l0c.Alloc<TPosition::CO1, half, 2U * kFrac * kGateWidth>();
    Nd2NzParams pack{};
    pack.ndNum = 1U;
    pack.nValue = static_cast<uint16_t>(live);
    pack.dValue = kGateHidden;
    pack.srcDValue = kGateHidden;
    pack.dstNzC0Stride = kFrac;
    pack.dstNzNStride = 1U;
    DataCopy(x, mixed, pack);
    SyncPipe<PIPE_MTE2, PIPE_MTE1>();
    LoadData2DParams loadA{};
    loadA.repeatTimes = kGateHidden / kFrac;
    loadA.srcStride = 1U;
    LoadData(a, x, loadA);
    DataCopy(w, weight, DataCopyParams{8U, 1024U, 0U, 0U});
    SyncPipe<PIPE_MTE2, PIPE_MTE1>();

    LoadData2dTransposeParams loadB{};
    loadB.repeatTimes = kGateWidth / kFrac;
    loadB.srcStride = 4U;
    MmadParams mul{};
    mul.m = kFrac;
    mul.n = kGateWidth;
    mul.k = kGateStep;
    for (uint32_t k = 0U; k < kGateHidden; k += kGateStep) {
        const uint32_t slot = (k / kGateStep) & 1U;
        const uint32_t dst = slot * kGateStep * kGateWidth;
        const uint32_t src = (k / 64U) * 64U * kGateWidth + slot * kGateStep * kFrac;
        if (k >= 2U * kGateStep) {
            WaitEv01<PIPE_M, PIPE_MTE1>(slot);
        }
        LoadDataWithTranspose(b[dst], w[src], loadB);
        LoadDataWithTranspose(b[dst + kFrac * kGateWidth], w[src + kFrac * kFrac], loadB);
        SetEv01<PIPE_MTE1, PIPE_M>(slot);
        WaitEv01<PIPE_MTE1, PIPE_M>(slot);
        mul.cmatrixInitVal = (k == 0U);
        Mmad(acc, a[k * kFrac], b[dst], mul);
        SetEv01<PIPE_M, PIPE_MTE1>(slot);
    }
    WaitEv01<PIPE_M, PIPE_MTE1>(0U);
    WaitEv01<PIPE_M, PIPE_MTE1>(1U);
    SyncPipe<PIPE_M, PIPE_FIX>();
    FixpipeParamsV220 fix{};
    fix.mSize = static_cast<uint16_t>(live);
    fix.nSize = kGateWidth;
    fix.srcStride = kFrac;
    fix.dstStride = kGateWidth;
    fix.ndNum = 1U;
    Fixpipe<half, half, CFG_ROW_MAJOR>(result, acc, fix);
    SyncPipe<PIPE_FIX, PIPE_MTE1>();
    constexpr uint16_t blocks = kHeads * sizeof(half) / 32U;
    const DataCopyParams split{static_cast<uint16_t>(live), blocks, blocks, 0U};
    DataCopy(gateA, result, split);
    DataCopy(gateB, result[kHeads], split);
    SyncPipe<PIPE_MTE1, PIPE_V>();
}

// Z is only consumed after the entire state recurrence. Each head reserves
// two K=64 slices of one 2048-column chunk, interleaved with its vector work.
struct ZProjection {
    static constexpr uint32_t kN = 2048U;
    static constexpr uint32_t kK = 64U;
    static constexpr uint32_t kCols = 256U;
    static constexpr uint32_t kSlice = kK * kN;
    static constexpr uint32_t kBlock = kK * kCols;
    static constexpr uint32_t kSteps = kGateHidden / kK;
    static constexpr uint32_t kL1Bytes = kFrac * kGateHidden + 2U * kSlice +
                                         kChannels * (sizeof(uint64_t) + kSlots * sizeof(half));
    static_assert(kSteps == kHeads && kChannels == 2U * kN);
    static_assert((3U * kSlots * kChannels + kGateL1) * sizeof(half) + kL1Bytes <= 1024U * 1024U);
    static_assert(kFrac * kN * sizeof(int32_t) <= 128U * 1024U);
    static_assert(2U * kBlock <= 64U * 1024U && kFrac * kGateHidden <= 64U * 1024U);

    GlobalTensor<int8_t> weights;
    LocalTensor<int8_t> mixed, ring, a, b;
    LocalTensor<int32_t> acc;
    LocalTensor<uint64_t> scales;
    LocalTensor<half> output;
    uint16_t rows;

    __aicore__ inline void Init(LocalMemAllocator<Hardware::L1>& l1, GM_ADDR x, GM_ADDR packed, GM_ADDR channelScale,
                                uint32_t live)
    {
        rows = static_cast<uint16_t>(live);
        weights = Bind<int8_t>(packed, kGateHidden * kChannels);
        mixed = l1.Alloc<TPosition::A1, int8_t, kFrac * kGateHidden>();
        ring = l1.Alloc<TPosition::B1, int8_t, 2U * kSlice>();
        scales = l1.Alloc<TPosition::A1, uint64_t, kChannels>();
        output = l1.Alloc<TPosition::C1, half, kSlots * kChannels>();
        // The FP16 gate has already drained its MMAD and Fixpipe before this stage.
        LocalMemAllocator<Hardware::L0A> l0a;
        LocalMemAllocator<Hardware::L0B> l0b;
        LocalMemAllocator<Hardware::L0C> l0c;
        a = l0a.Alloc<TPosition::A2, int8_t, kFrac * kGateHidden>();
        b = l0b.Alloc<TPosition::B2, int8_t, 2U * kBlock>();
        acc = l0c.Alloc<TPosition::CO1, int32_t, kFrac * kN>();
        SyncPipe<PIPE_FIX, PIPE_M>();
        Nd2NzParams pack{};
        pack.ndNum = 1U;
        pack.nValue = rows;
        pack.dValue = kGateHidden;
        pack.srcDValue = kGateHidden;
        pack.dstNzC0Stride = kFrac;
        pack.dstNzNStride = 1U;
        DataCopy(mixed, Bind<int8_t>(x, live * kGateHidden), pack);
        SyncPipe<PIPE_MTE2, PIPE_MTE1>();
        LoadData2DParams load{};
        load.repeatTimes = kGateHidden / w8a8::kFracK;
        load.srcStride = 1U;
        LoadData(a, mixed, load);
        DataCopy(scales, Bind<uint64_t>(channelScale, kChannels), kChannels);
        set_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
        w8a8::SetPipeEv23<HardEvent::M_MTE1>(0U);
        w8a8::SetPipeEv23<HardEvent::M_MTE1>(1U);
    }

    __aicore__ inline void Prefetch(uint32_t head, uint32_t slot)
    {
        const DataCopyParams burst{4U, 1024U, 0U, 0U};
        if (head != 0U) {
            w8a8::WaitPipeEv45<HardEvent::MTE1_MTE2>(slot);
        }
        DataCopy(ring[slot * kSlice], weights[(2U * head + slot) * kSlice], burst);
        w8a8::SetPipeEv45<HardEvent::MTE2_MTE1>(slot);
    }

    // One K64 per launch. The next head's load follows the final read of
    // this slot, overlapping the remaining recurrent vector work.
    __aicore__ inline void Project(uint32_t head, uint32_t slot)
    {
        LoadData2DParams load{};
        load.repeatTimes = kCols / kFrac;
        load.srcStride = 1U;
        MmadParams mul{};
        mul.m = kFrac;
        mul.n = kCols;
        mul.k = kK;
        const uint32_t step = (head * 2U + slot) % kSteps;
        mul.cmatrixInitVal = (step == 0U);
        w8a8::WaitPipeEv45<HardEvent::MTE2_MTE1>(slot);
        for (uint32_t col = 0U; col < kN; col += kCols) {
            const uint32_t bank = (col / kCols) & 1U;
            auto dst = b[bank * kBlock];
            const uint32_t src = slot * kSlice + col * w8a8::kFracK;
            w8a8::WaitPipeEv23<HardEvent::M_MTE1>(bank);
            LoadData(dst, ring[src], load);
            LoadData(dst[kCols * w8a8::kFracK], ring[src + kN * w8a8::kFracK], load);
            w8a8::SetPipeEv23<HardEvent::MTE1_M>(bank);
            w8a8::WaitPipeEv23<HardEvent::MTE1_M>(bank);
            Mmad(acc[col * kFrac], a[step * kK * kFrac], dst, mul);
            w8a8::SetPipeEv23<HardEvent::M_MTE1>(bank);
        }
        if (head + 1U < kHeads) {
            w8a8::SetPipeEv45<HardEvent::MTE1_MTE2>(slot);
            Prefetch(head + 1U, slot);
        }
        if (slot == 1U && (head + 1U) % (kSteps / 2U) == 0U) {
            Drain(head / (kSteps / 2U));
        }
    }

    __aicore__ inline void Drain(uint32_t chunk)
    {
        if (chunk == 0U) {
            wait_flag(PIPE_MTE2, PIPE_FIX, EVENT_ID6);
        }
        SyncPipe<PIPE_M, PIPE_FIX>();
        FixpipeParamsV220 fix{};
        fix.mSize = rows;
        fix.nSize = kCols;
        fix.srcStride = kFrac;
        fix.dstStride = kN;
        fix.ndNum = 1U;
        fix.quantPre = QuantMode_t::VDEQF16;
        for (uint32_t col = 0U; col < kN; col += kCols) {
            Fixpipe(output[chunk * kSlots * kN + col], acc[col * kFrac], scales[chunk * kN + col], fix);
        }
        SyncPipe<PIPE_FIX, PIPE_M>();
    }

    __aicore__ inline void Finish(LocalTensor<half> z, LocalTensor<float> temp, GM_ADDR bias, GM_ADDR tokenScale)
    {
        w8a8::WaitPipeEv23<HardEvent::M_MTE1>(0U);
        w8a8::WaitPipeEv23<HardEvent::M_MTE1>(1U);
        SyncPipe<PIPE_FIX, PIPE_MTE1>();
        const DataCopyParams scatter{rows, kN / 16U, 0U, kN / 16U};
        DataCopy(z, output, scatter);
        DataCopy(z[kN], output[kSlots * kN], scatter);
        auto offsets = temp.ReinterpretCast<half>();
        auto steps = temp[kChannels / 2U];
        auto scalesH = temp[kChannels / 2U + kFrac].ReinterpretCast<half>();
        DataCopy(offsets, Bind<half>(bias, kChannels), kChannels);
        const DataCopyExtParams copy{1U, static_cast<uint32_t>(rows * sizeof(float)), 0U, 0U, 0U};
        DataCopyPad(steps, Bind<float>(tokenScale, rows), copy, DataCopyPadExtParams<float>());
        SyncPipe<PIPE_MTE2, PIPE_V>();
        Cast(scalesH, steps, RoundMode::CAST_RINT, rows);
        PipeBarrier<PIPE_V>();
        SyncPipe<PIPE_MTE1, PIPE_V>();
        w8a8::DecodeChunk packed{z, offsets, scalesH, 0U, kChannels, rows};
        packed.ProjectTo(z, 0U, kChannels);
        PipeBarrier<PIPE_V>();
    }
};
} // namespace

extern "C" __global__ __aicore__ void gdn_recurrent_zw8a8_local_lm(
    GM_ADDR packedQkv, GM_ADDR aAddr, GM_ADDR bAddr, GM_ADDR dtBiasAddr, GM_ADDR negAAddr, GM_ADDR initialState,
    GM_ADDR length, GM_ADDR committedSlot, GM_ADDR zAddr, GM_ADDR outGainAddr, GM_ADDR zWeight, GM_ADDR zBias,
    GM_ADDR zTokenScale, GM_ADDR zChannelScale, GM_ADDR yA8Out, GM_ADDR yScaleOut, GM_ADDR finalState,
    GM_ADDR workspace, GM_ADDR tiling)
{
    AscendC::InitSocState();
    REGISTER_TILING_DEFAULT(GdnRecurrentFusedTiling);
    GET_TILING_DATA(data, tiling);
    static_cast<void>(workspace);
    if ((data.tokens < 1U) || (data.tokens > kSlots) || (packedQkv == nullptr) || (aAddr == nullptr) ||
        (bAddr == nullptr) || (dtBiasAddr == nullptr) || (negAAddr == nullptr) || (initialState == nullptr) ||
        (length == nullptr) || (committedSlot == nullptr) || (zAddr == nullptr) || (outGainAddr == nullptr) ||
        (yA8Out == nullptr) || (yScaleOut == nullptr) || (finalState == nullptr) || data.gateColumns != kGateHidden ||
        !zWeight || !zBias || !zTokenScale || !zChannelScale || GetBlockIdx() != 0U) {
        return;
    }

    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::UB> ub;
    auto qkL1 = l1.Alloc<TPosition::A1, half, kSlots * kChannels>();
    auto vL1 = l1.Alloc<TPosition::A1, half, kSlots * kChannels>();
    auto yRecL1 = l1.Alloc<TPosition::A1, half, kSlots * kChannels>();
    auto ubF = ub.Alloc<TPosition::VECCALC, float, kUbArenaFloats>();

    auto scalarI32 = ubF.ReinterpretCast<int32_t>();
    const DataCopyExtParams wordParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
    const DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
    DataCopyPad(scalarI32[0], Bind<int32_t>(length, 1U), wordParams, padParams);
    DataCopyPad(scalarI32[8], Bind<int32_t>(committedSlot, 1U), wordParams, padParams);
    SyncPipe<PIPE_MTE2, PIPE_S>();
    const int32_t liveVal = scalarI32.GetValue(0);
    const int32_t committed = scalarI32.GetValue(8);
    if ((liveVal < 1) || (static_cast<uint32_t>(liveVal) > data.tokens) || (committed < 0) ||
        (committed >= static_cast<int32_t>(kSlots))) {
        return;
    }
    const uint32_t live = static_cast<uint32_t>(liveVal);

    const auto qkvGm = Bind<half>(packedQkv, static_cast<uint64_t>(data.tokens) * kPackedWidth);
    const auto aGm = Bind<half>(aAddr, static_cast<uint64_t>(data.tokens) * data.gateColumns);
    const uint32_t bElems = kGateHidden * kGateWidth;
    const auto bGm = Bind<half>(bAddr, bElems);
    const auto dtBiasGm = Bind<float>(dtBiasAddr, kHeads);
    const auto negAGm = Bind<float>(negAAddr, kHeads);
    const auto stateGm = Bind<float>(initialState, static_cast<uint64_t>(kSlots) * kHeads * kStateSize);
    const auto ckptGm = Bind<float>(finalState, static_cast<uint64_t>(kSlots) * kHeads * kStateSize);
    ZProjection zProjection;
    const auto gainGm = Bind<half>(outGainAddr, kWidth);
    const auto yA8Gm = Bind<int8_t>(yA8Out, static_cast<uint64_t>(data.tokens) * kChannels);
    const auto yScaleGm = Bind<float>(yScaleOut, data.tokens);

    constexpr uint32_t kScaleOffF = kRingSlots * kChunkStateSize; // 28672 floats = 112 KiB
    constexpr uint32_t kAlphaOffF = kScaleOffF + kSlots * kHeads; // 28800 floats = 112.5 KiB
    auto scaleUb = ubF[kScaleOffF];
    auto alphaUb = ubF[kAlphaOffF];

    // Phase 1: QKV split + L2-norm + Gate beta/decay/exp -> qkL1, vL1, scaleUb, alphaUb.
    {
        auto ubH = ubF.ReinterpretCast<half>();
        auto qkUb = ubH[0];
        auto vUb = ubH[kSlots * kChannels];
        auto rstdUb = ubF[16384];
        auto gateA = ubH[33024];
        auto gateB = ubH[33280];
        auto dt64 = ubF[16768];
        auto alpha64 = ubF[16832];

        constexpr uint16_t kHalfRowBlocks = static_cast<uint16_t>((kChannels * sizeof(half)) / 32U);
        const DataCopyParams stridedQkv{static_cast<uint16_t>(live), kHalfRowBlocks, kHalfRowBlocks, 0U};
        SyncPipe<PIPE_S, PIPE_MTE2>();
        DataCopy(qkUb, qkvGm[0], stridedQkv);
        DataCopy(vUb, qkvGm[kChannels], stridedQkv);
        DataCopy(dt64[0], dtBiasGm, kHeads);
        DataCopy(dt64[kHeads], dtBiasGm, kHeads);
        DataCopy(alpha64[0], negAGm, kHeads);
        DataCopy(alpha64[kHeads], negAGm, kHeads);
        SyncPipe<PIPE_MTE2, PIPE_MTE3>();
        DataCopy(vL1, vUb, live * kChannels);
        SyncPipe<PIPE_MTE2, PIPE_V>();
        NormalizeQkUnitGain(qkUb, rstdUb, static_cast<uint16_t>(live * 2U * kCompactHeads));
        ProjectGate(l1, aGm, bGm, gateA, gateB, live);
        ComputeGateBetaDecayExp(gateA, gateB, dt64, alpha64, scaleUb, alphaUb, live);
        SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(qkL1, qkUb, live * kChannels);
        SyncPipe<PIPE_MTE3, PIPE_MTE1>();
        SyncPipe<PIPE_MTE3, PIPE_MTE2>();
        SyncPipe<PIPE_V, PIPE_MTE2>();
    }

    zProjection.Init(l1, zAddr, zWeight, zChannelScale, live);

    // Phase 2: 32-head FP32 4-slot recurrence with 7-slot 112 KiB stateRing & L1 QKV/Y.
    {
        auto stateRing = ubF[0];
        auto ubH = ubF.ReinterpretCast<half>();
        constexpr uint32_t kQkvBaseH = (kAlphaOffF + kSlots * kHeads) * 2U;
        auto qHalfCur = ubH[kQkvBaseH];
        auto kHalfCur = ubH[kQkvBaseH + kSlots * kWidth];
        auto vHalfCur = ubH[kQkvBaseH + 2U * kSlots * kWidth];
        auto yRing = ubH[kQkvBaseH + 3U * kSlots * kWidth];
        constexpr uint32_t kF32Base = (kQkvBaseH + 5U * kSlots * kWidth) / 2U;
        auto qF32 = ubF[kF32Base];
        auto kF32 = ubF[kF32Base + kSlots * kWidth];
        auto sumBuf = ubF[kF32Base + 2U * kSlots * kWidth];
        auto deltaBuf = ubF[kF32Base + 2U * kSlots * kWidth + kWidth];
        auto outBuf = ubF[kF32Base + 2U * kSlots * kWidth + 2U * kWidth];

        constexpr uint16_t kHeadBlks = static_cast<uint16_t>((kWidth * sizeof(half)) / 32U);
        constexpr uint16_t kGapBlks = static_cast<uint16_t>(((kHeads - 1U) * kWidth * sizeof(half)) / 32U);
        const DataCopyParams loadHeadL1{static_cast<uint16_t>(live), kHeadBlks, kGapBlks, 0U};
        const DataCopyParams storeHeadL1{static_cast<uint16_t>(live), kHeadBlks, 0U, kGapBlks};

        for (uint32_t c = 0U; c < kChunks; ++c) {
            DataCopy(stateRing[c * kChunkStateSize],
                     stateGm[static_cast<uint64_t>(committed) * kHeads * kStateSize +
                             static_cast<uint64_t>(c) * kChunkStateSize],
                     kChunkStateSize);
            SetEv17<PIPE_MTE2, PIPE_V>(c);
        }

        zProjection.Prefetch(0U, 0U);
        zProjection.Prefetch(0U, 1U);
        for (uint32_t head = 0U; head < kHeads; ++head) {
            const uint32_t nextHead = head + 1U;
            const bool hasNext = (nextHead < kHeads);
            const bool hasNextNext = (head + 2U < kHeads);
            const uint32_t qPing = head & 1U;
            const uint32_t baseSlot = (head * kChunks) % kRingSlots;
            const uint32_t nextBaseSlot = ((head + 1U) * kChunks) % kRingSlots;
            const uint32_t hk = head >> 1;

            DataCopy(qHalfCur, qkL1[hk * kWidth], loadHeadL1);
            DataCopy(kHalfCur, qkL1[kCompactHeads * kWidth + hk * kWidth], loadHeadL1);
            DataCopy(vHalfCur, vL1[head * kWidth], loadHeadL1);
            SyncPipe<PIPE_MTE1, PIPE_V>();

            if (hasNext) {
                for (uint32_t c = 0U; c < kPrefetchChunks; ++c) {
                    const uint32_t slot = (nextBaseSlot + c) % kRingSlots;
                    if (head != 0U) {
                        WaitEv17<PIPE_MTE3, PIPE_MTE2>(slot);
                    }
                    DataCopy(stateRing[slot * kChunkStateSize],
                             stateGm[(static_cast<uint64_t>(committed) * kHeads + nextHead) * kStateSize +
                                     static_cast<uint64_t>(c) * kChunkStateSize],
                             kChunkStateSize);
                    SetEv17<PIPE_MTE2, PIPE_V>(slot);
                }
            }

            Cast(qF32, qHalfCur, RoundMode::CAST_NONE, live * kWidth);
            Cast(kF32, kHalfCur, RoundMode::CAST_NONE, live * kWidth);
            PipeBarrier<PIPE_V>();
            Muls(qF32, qF32, kInvRootWidth * data.queryScale, live * kWidth);
            Muls(kF32, kF32, kInvRootWidth, live * kWidth);
            PipeBarrier<PIPE_V>();

            if (head >= 2U) {
                WaitEv01<PIPE_MTE3, PIPE_V>(qPing);
            }
            auto yHalfCur = yRing[qPing * kSlots * kWidth];

            for (uint32_t c = 0U; c < kChunks; ++c) {
                const uint32_t s = (baseSlot + c) % kRingSlots;
                WaitEv17<PIPE_MTE2, PIPE_V>(s);
                DotChunkK(stateRing[s * kChunkStateSize], kF32[c * kChunkRows], sumBuf, (c == 0U));
            }

            for (uint32_t row = 0U; row < live; ++row) {
                const uint32_t index = row * kHeads + head;
                const bool isLastRow = (row + 1U == live);
                auto qRow = qF32[row * kWidth];
                auto kRow = kF32[row * kWidth];
                auto kNextRow = kF32[(isLastRow ? row : (row + 1U)) * kWidth];
                auto vRow = vHalfCur[row * kWidth];
                auto yRow = yHalfCur[row * kWidth];

                ComputeDelta(sumBuf, vRow, scaleUb[index], alphaUb[index], deltaBuf);

                for (uint32_t c = 0U; c < kChunks; ++c) {
                    const uint32_t s = (baseSlot + c) % kRingSlots;
                    if (row != 0U) {
                        WaitEv25<PIPE_MTE3, PIPE_V>(c);
                    }
                    const bool isFirstC = (c == 0U);
                    const bool isLastC = (c + 1U == kChunks);
                    if (!isLastRow) {
                        UpdateChunkOutAndNextDot<true>(stateRing[s * kChunkStateSize], qRow[c * kChunkRows],
                                                       kRow[c * kChunkRows], kNextRow[c * kChunkRows], deltaBuf,
                                                       alphaUb[index], outBuf, sumBuf, yRow, isFirstC, isLastC);
                    } else {
                        UpdateChunkOutAndNextDot<false>(stateRing[s * kChunkStateSize], qRow[c * kChunkRows],
                                                        kRow[c * kChunkRows], kNextRow[c * kChunkRows], deltaBuf,
                                                        alphaUb[index], outBuf, sumBuf, yRow, isFirstC, isLastC);
                    }
                    SetEv17<PIPE_V, PIPE_MTE3>(s);
                    WaitEv17<PIPE_V, PIPE_MTE3>(s);
                    DataCopy(
                        ckptGm[static_cast<uint64_t>(index) * kStateSize + static_cast<uint64_t>(c) * kChunkStateSize],
                        stateRing[s * kChunkStateSize], kChunkStateSize);
                    if (!isLastRow) {
                        SetEv25<PIPE_MTE3, PIPE_V>(c);
                        continue;
                    }
                    if (isFirstC ? hasNext : hasNextNext) {
                        SetEv17<PIPE_MTE3, PIPE_MTE2>(s);
                    }
                    if (hasNext && isFirstC) {
                        WaitEv17<PIPE_MTE3, PIPE_MTE2>(s);
                        const uint64_t offset = (static_cast<uint64_t>(committed) * kHeads + nextHead) * kStateSize;
                        DataCopy(stateRing[s * kChunkStateSize],
                                 stateGm[offset + static_cast<uint64_t>(kPrefetchChunks) * kChunkStateSize],
                                 kChunkStateSize);
                        SetEv17<PIPE_MTE2, PIPE_V>(s);
                    }
                }
                // Dispatch the recurrence VF before adding work to the Cube queues.
                if (row == 0U) {
                    zProjection.Project(head, 0U);
                }
                if (row == 1U || live == 1U) {
                    zProjection.Project(head, 1U);
                }
            }
            DataCopy(yRecL1[head * kWidth], yHalfCur, storeHeadL1);
            if (hasNextNext) {
                SetEv01<PIPE_MTE3, PIPE_V>(qPing);
            }
            if (hasNext) {
                SyncPipe<PIPE_V, PIPE_MTE1>();
            }
        }
        SyncPipe<PIPE_MTE3, PIPE_MTE1>();
        SyncPipe<PIPE_MTE3, PIPE_MTE2>();
        SyncPipe<PIPE_V, PIPE_MTE2>();
        SyncPipe<PIPE_V, PIPE_MTE1>();
    }

    // Phase 3: RMSNorm + Sigmoid(z) Mul + Per-Row INT8 Quantization -> y_a8, y_scale.
    {
        auto ubH = ubF.ReinterpretCast<half>();
        auto yUb = ubH[0];
        auto zUb = ubH[kSlots * kChannels];
        auto gainUb = ubH[2U * kSlots * kChannels];
        auto codesUb = ubF[16512].ReinterpretCast<int8_t>();
        auto stepsUb = ubF[20608];
        auto scratchUb = ubF[20736];

        DataCopy(yUb, yRecL1, live * kChannels);
        static_assert(20992U + kChannels / 2U + 2U * kFrac <= kUbArenaFloats);
        zProjection.Finish(zUb, ubF[20992], zBias, zTokenScale);
        DataCopy(gainUb, gainGm, kWidth);
        SyncPipe<PIPE_MTE1, PIPE_V>();
        SyncPipe<PIPE_MTE2, PIPE_V>();

        auto* yPtr = reinterpret_cast<__ubuf__ half*>(yUb.GetPhyAddr());
        auto* zPtr = reinterpret_cast<__ubuf__ half*>(zUb.GetPhyAddr());
        auto* gainPtr = reinterpret_cast<__ubuf__ half*>(gainUb.GetPhyAddr());
        auto* codesPtr = reinterpret_cast<__ubuf__ int8_t*>(codesUb.GetPhyAddr());
        auto* stepsPtr = reinterpret_cast<__ubuf__ float*>(stepsUb.GetPhyAddr());
        auto* scratchPtr = reinterpret_cast<__ubuf__ float*>(scratchUb.GetPhyAddr());

        for (uint32_t row = 0U; row < live; ++row) {
            VF_CALL<ProcessGdnRowVF>(yPtr + row * kChannels, zPtr + row * kChannels, gainPtr,
                                     codesPtr + row * kChannels, stepsPtr + row, scratchPtr, data.epsilon);
            if (row + 1U < live) {
                PipeBarrier<PIPE_V>();
            }
        }
        if (live < data.tokens) {
            auto codesI32 = codesUb.ReinterpretCast<int32_t>();
            Duplicate(codesI32[live * (kChannels / 4U)], int32_t{0}, (data.tokens - live) * (kChannels / 4U));
            SyncPipe<PIPE_V, PIPE_S>();
            for (uint32_t row = live; row < data.tokens; ++row) {
                stepsUb.SetValue(row, 0.0f);
            }
            SyncPipe<PIPE_S, PIPE_MTE3>();
        }
        SyncPipe<PIPE_V, PIPE_MTE3>();
        DataCopy(yA8Gm[0], codesUb, data.tokens * kChannels);
        DataCopyPad(yScaleGm[0], stepsUb,
                    DataCopyExtParams{1U, static_cast<uint32_t>(data.tokens * sizeof(float)), 0U, 0U, 0U});
        PipeBarrier<PIPE_MTE3>();
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
    }
}
