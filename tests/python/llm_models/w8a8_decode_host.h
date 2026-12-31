// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

// Synchronous host implementations of the primitives used by the two decode entry points.
// The real kernels drive the flags, offsets, MMAD reductions, vector code and stores.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

// NOLINTBEGIN(cpp/reserved-identifier) Host definitions of device compiler qualifiers.
#define __global__
#define __aicore__
#define __simd_vf__
#define __gm__
#define __ubuf__
#define __VEC_SCOPE__
// NOLINTEND(cpp/reserved-identifier)
#define ASCEND_IS_AIV (false)
#define REGISTER_TILING_DEFAULT(type)
#define KERNEL_TASK_TYPE_DEFAULT(type)
#define GET_TILING_DATA(name, addr) const auto& name = *static_cast<const W8a8DenseTiling*>(addr)

// NOLINTBEGIN(cpp/naming) Match the public kernel API type and event names.
using GM_ADDR = void*;
using half = _Float16;

namespace AscendC {
template <auto Function, class... Args>
void VF_CALL(Args... args)
{
    Function(args...);
}

enum pipe_t : unsigned { PIPE_V, PIPE_M, PIPE_MTE3, PIPE_MTE1, PIPE_MTE2, PIPE_S, PIPE_FIX, PIPE_COUNT };

constexpr unsigned EventIndex(pipe_t src, pipe_t dst) { return static_cast<unsigned>(src) * PIPE_COUNT + dst; }

enum class HardEvent : unsigned {
    MTE2_S = EventIndex(PIPE_MTE2, PIPE_S),
    S_V = EventIndex(PIPE_S, PIPE_V),
    V_MTE2 = EventIndex(PIPE_V, PIPE_MTE2),
    MTE2_V = EventIndex(PIPE_MTE2, PIPE_V),
    MTE2_MTE1 = EventIndex(PIPE_MTE2, PIPE_MTE1),
    MTE1_MTE2 = EventIndex(PIPE_MTE1, PIPE_MTE2),
    MTE1_M = EventIndex(PIPE_MTE1, PIPE_M),
    M_MTE1 = EventIndex(PIPE_M, PIPE_MTE1),
    M_FIX = EventIndex(PIPE_M, PIPE_FIX),
    FIX_M = EventIndex(PIPE_FIX, PIPE_M),
    MTE2_FIX = EventIndex(PIPE_MTE2, PIPE_FIX),
    FIX_MTE2 = EventIndex(PIPE_FIX, PIPE_MTE2),
    FIX_MTE1 = EventIndex(PIPE_FIX, PIPE_MTE1),
    MTE1_FIX = EventIndex(PIPE_MTE1, PIPE_FIX),
    V_MTE1 = EventIndex(PIPE_V, PIPE_MTE1),
    MTE1_V = EventIndex(PIPE_MTE1, PIPE_V),
    MTE3_MTE1 = EventIndex(PIPE_MTE3, PIPE_MTE1),
    V_MTE3 = EventIndex(PIPE_V, PIPE_MTE3),
    MTE3_V = EventIndex(PIPE_MTE3, PIPE_V),
    MTE3_S = EventIndex(PIPE_MTE3, PIPE_S),
    COUNT = PIPE_COUNT * PIPE_COUNT
};
enum class TPosition { A1, B1, C1, A2, B2, CO1, VECCALC };
enum class Hardware { UB, L1, L0A, L0B, L0C };
enum class RoundMode { CAST_RINT, CAST_NONE };
enum class QuantMode_t { VDEQF16 };
using event_t = unsigned;
enum : unsigned { EVENT_ID0, EVENT_ID1, EVENT_ID2, EVENT_ID3, EVENT_ID4, EVENT_ID5, EVENT_ID6, EVENT_ID7 };
// NOLINTEND(cpp/naming)

struct Trace {
    bool pending[static_cast<unsigned>(HardEvent::COUNT)][8]{};
    unsigned rows{};
    unsigned blocks{};
    unsigned block{};
    unsigned weightCopies{};
    unsigned firstLoad{};
    unsigned barriers{};
    unsigned badEvents{};
    unsigned outstanding{};
    unsigned sets{};
    unsigned fixedColumns{};
};
Trace trace;

extern "C" void ResetTrace(unsigned blocks, unsigned block)
{
    trace = {};
    trace.blocks = blocks;
    trace.block = block;
}

extern "C" void ReadTrace(unsigned* counts)
{
    counts[0] = trace.badEvents + trace.outstanding;
    counts[1] = trace.sets;
    counts[2] = trace.weightCopies;
    counts[3] = trace.firstLoad;
    counts[4] = trace.barriers;
    counts[5] = trace.fixedColumns;
}

void InitSocState() {}
unsigned GetBlockNum() { return trace.blocks; }
unsigned GetBlockIdx() { return trace.block; }

void RecordSet(unsigned event, event_t id)
{
    if (id >= 8 || trace.pending[event][id]) {
        ++trace.badEvents;
        return;
    }
    trace.pending[event][id] = true;
    ++trace.outstanding;
    ++trace.sets;
}

void RecordWait(unsigned event, event_t id)
{
    if (id >= 8 || !trace.pending[event][id]) {
        ++trace.badEvents;
        return;
    }
    trace.pending[event][id] = false;
    --trace.outstanding;
}

template <HardEvent Event>
void SetFlag(event_t id)
{
    RecordSet(static_cast<unsigned>(Event), id);
}

template <HardEvent Event>
void WaitFlag(event_t id)
{
    RecordWait(static_cast<unsigned>(Event), id);
}

void set_flag(pipe_t src, pipe_t dst, event_t id) { RecordSet(EventIndex(src, dst), id); }

void wait_flag(pipe_t src, pipe_t dst, event_t id) { RecordWait(EventIndex(src, dst), id); }

template <unsigned Pipe>
void PipeBarrier()
{
    trace.barriers += Pipe == PIPE_M;
}

// Static device views use byte offsets into shared banks, not per-view allocations.
template <size_t Bytes>
struct Bank {
    alignas(64) std::array<unsigned char, Bytes> storage{};
};

template <size_t Bytes>
unsigned char* View(Bank<Bytes>& bank, size_t offset, size_t size)
{
    if (offset > Bytes || size > Bytes - offset) {
        throw std::out_of_range("local tensor exceeds memory bank");
    }
    return bank.storage.data() + offset;
}

unsigned char* LocalAddress(TPosition position, size_t offset, size_t size)
{
    static Bank<1024 * 1024> l1;
    static Bank<64 * 1024> l0a, l0b;
    static Bank<128 * 1024> l0c, ub;
    switch (position) {
        case TPosition::A1:
        case TPosition::B1:
        case TPosition::C1:
            return View(l1, offset, size);
        case TPosition::A2:
            return View(l0a, offset, size);
        case TPosition::B2:
            return View(l0b, offset, size);
        case TPosition::CO1:
            return View(l0c, offset, size);
        case TPosition::VECCALC:
            return View(ub, offset, size);
    }
    throw std::invalid_argument("unknown memory bank");
}

template <class T>
struct LocalTensor {
    T* data{};
    LocalTensor() = default;
    LocalTensor(T* ptr) : data(ptr) {}
    LocalTensor(TPosition position, size_t offset, size_t count)
        : data(reinterpret_cast<T*>(LocalAddress(position, offset, count * sizeof(T))))
    {}
    LocalTensor operator[](size_t pos) const { return {data + pos}; }
    T* GetPhyAddr() const { return data; }
    T GetValue(unsigned i) const { return data[i]; }
    void SetValue(unsigned i, T value) { data[i] = value; }
};

template <class T>
struct GlobalTensor : LocalTensor<T> {
    void SetGlobalBuffer(T* ptr, size_t = 0) { this->data = ptr; }
    GlobalTensor operator[](size_t pos) const { return {{this->data + pos}}; }
};

template <TPosition Position>
struct TBuf {
    std::vector<uint64_t> words;
    template <class T>
    LocalTensor<T> Get()
    {
        // The buffer holds aligned storage shared by the signed byte and word views.
        return {reinterpret_cast<T*>(words.data())};
    }
};

struct TPipe {
    template <TPosition Position>
    void InitBuffer(TBuf<Position>& buf, size_t bytes)
    {
        buf.words.resize((bytes + 7) / 8);
    }
};

template <Hardware Memory>
struct LocalMemAllocator {
    std::vector<std::unique_ptr<TBuf<TPosition::VECCALC>>> buffers;
    template <class T>
    LocalTensor<T> Alloc(size_t count)
    {
        buffers.push_back(std::make_unique<TBuf<TPosition::VECCALC>>());
        TPipe().InitBuffer(*buffers.back(), count * sizeof(T));
        return buffers.back()->template Get<T>();
    }
    template <TPosition Position, class T, size_t Count>
    LocalTensor<T> Alloc()
    {
        return Alloc<T>(Count);
    }
};

struct DataCopyParams {
    unsigned blockCount;
    unsigned blockLen;
    unsigned srcStride;
    unsigned dstStride;
};
struct DataCopyExtParams : DataCopyParams {
    unsigned reserved;
};
template <class T>
struct DataCopyPadExtParams {};
struct Nd2NzParams {
    unsigned ndNum;
    unsigned nValue;
    unsigned dValue;
    unsigned srcDValue;
    unsigned dstNzC0Stride;
    unsigned dstNzNStride;
};
struct LoadData2DParams {
    unsigned repeatTimes;
    unsigned srcStride;
};
struct MmadParams {
    unsigned m;
    unsigned n;
    unsigned k;
    bool cmatrixInitVal;
};
struct FixpipeParamsV220 {
    unsigned mSize;
    unsigned nSize;
    unsigned srcStride;
    unsigned dstStride;
    unsigned ndNum;
    QuantMode_t quantPre;
};

template <class T>
void DataCopy(LocalTensor<T> dst, LocalTensor<T> src, unsigned count)
{
    std::copy_n(src.data, count, dst.data);
}

template <class T>
void DataCopy(LocalTensor<T> dst, LocalTensor<T> src, DataCopyParams p)
{
    const unsigned unit = 32 / sizeof(T);
    if (sizeof(T) == 1 && p.blockCount >= 1 && p.srcStride == 0 && p.dstStride == 0) {
        ++trace.weightCopies;
    }
    for (unsigned i = 0; i < p.blockCount; ++i) {
        DataCopy(dst[i * (p.blockLen + p.dstStride) * unit], src[i * (p.blockLen + p.srcStride) * unit],
                 p.blockLen * unit);
    }
}

template <class T>
void DataCopyPad(LocalTensor<T> dst, GlobalTensor<T> src, DataCopyExtParams p, DataCopyPadExtParams<T>)
{
    for (unsigned i = 0; i < p.blockCount; ++i) {
        DataCopy(dst[i * p.blockLen / sizeof(T)], src[i * (p.blockLen + p.srcStride) / sizeof(T)],
                 p.blockLen / sizeof(T));
    }
}

void DataCopy(LocalTensor<int8_t> dst, GlobalTensor<int8_t> src, Nd2NzParams p)
{
    trace.rows = p.nValue;
    for (unsigned row = 0; row < p.nValue; ++row) {
        for (unsigned col = 0; col < p.dValue; col += 32) {
            DataCopy(dst[col * p.dstNzC0Stride + row * p.dstNzNStride * 32], src[row * p.srcDValue + col], 32);
        }
    }
}

void LoadData(LocalTensor<int8_t> dst, LocalTensor<int8_t> src, LoadData2DParams p)
{
    if (trace.firstLoad == 0) {
        trace.firstLoad = trace.weightCopies;
    }
    for (unsigned i = 0; i < p.repeatTimes; ++i) {
        DataCopy(dst[512 * i], src[512 * i * p.srcStride], 512);
    }
}

void Mmad(LocalTensor<int32_t> dst, LocalTensor<int8_t> a, LocalTensor<int8_t> b, MmadParams p)
{
    for (unsigned row = 0; row < trace.rows; ++row) {
        for (unsigned col = 0; col < p.n; ++col) {
            auto& sum = dst.data[col * p.m + row];
            if (p.cmatrixInitVal) {
                sum = 0;
            }
            for (unsigned k = 0; k < p.k; k += 32) {
                const auto* x = a.data + k * p.m + row * 32;
                const auto* w = b.data + k * p.n + col * 32;
                sum = std::inner_product(x, x + 32, w, sum);
            }
        }
    }
}

void Fixpipe(LocalTensor<half> dst, LocalTensor<int32_t> src, LocalTensor<uint64_t> scale, FixpipeParamsV220 p)
{
    trace.fixedColumns += p.nSize;
    for (unsigned col = 0; col < p.nSize; ++col) {
        const float factor = std::bit_cast<float>(static_cast<uint32_t>(scale.data[col]));
        for (unsigned row = 0; row < p.mSize; ++row) {
            dst.data[row * p.dstStride + col] = static_cast<half>(src.data[col * p.srcStride + row] * factor);
        }
    }
}

void Cast(LocalTensor<half> dst, LocalTensor<float> src, RoundMode, unsigned count)
{
    std::copy_n(src.data, count, dst.data);
}
void Duplicate(LocalTensor<half> dst, half value, unsigned count) { std::fill_n(dst.data, count, value); }
void Gather(LocalTensor<half> dst, LocalTensor<half> src, LocalTensor<uint32_t> indices, int, unsigned count)
{
    for (unsigned i = 0; i < count; ++i) {
        dst.data[i] = src.data[indices.data[i] / sizeof(half)];
    }
}

namespace Reg {
// NOLINTBEGIN(cpp/naming) Device vector load and store modes.
enum class LoadDist { DEFAULT, DIST_BRC_B16, DIST_UNPACK_B16 };
enum class StoreDist { DEFAULT, DIST_PACK_B32 };
// NOLINTEND(cpp/naming)
enum class RegLayout { ZERO };
enum class SatMode { SAT };
enum class MaskMergeMode { ZEROING };
struct CastTrait {
    RegLayout layout;
    SatMode saturate;
    MaskMergeMode merge;
    RoundMode round;
};
template <class T>
using RegTensor = std::array<T, 256 / sizeof(T)>;
template <class T>
constexpr unsigned CreateMask()
{
    return 256 / sizeof(T);
}

template <class T, LoadDist Dist = LoadDist::DEFAULT>
void DataCopy(RegTensor<T>& dst, const T* src)
{
    if constexpr (Dist == LoadDist::DIST_BRC_B16) {
        dst.fill(*src);
    } else {
        dst.fill(0);
        std::copy_n(src, Dist == LoadDist::DIST_UNPACK_B16 ? 64 : dst.size(), dst.begin());
    }
}
template <class T, StoreDist Dist = StoreDist::DEFAULT>
void DataCopy(T* dst, const RegTensor<T>& src, unsigned count)
{
    std::copy_n(src.begin(), count, dst);
}
template <class T, class U, CastTrait Trait>
void Cast(RegTensor<T>& dst, const RegTensor<U>& src, unsigned count)
{
    dst.fill(0);
    std::copy_n(src.begin(), count, dst.begin());
}
template <class T>
void Duplicate(RegTensor<T>& dst, T value, unsigned)
{
    dst.fill(value);
}
template <class T>
void Add(RegTensor<T>& dst, const RegTensor<T>& x, const RegTensor<T>& y, unsigned)
{
    std::transform(x.begin(), x.end(), y.begin(), dst.begin(), std::plus<T>());
}
template <class T>
void Mul(RegTensor<T>& dst, const RegTensor<T>& x, const RegTensor<T>& y, unsigned)
{
    std::transform(x.begin(), x.end(), y.begin(), dst.begin(), std::multiplies<T>());
}
template <class T>
void Adds(RegTensor<T>& dst, const RegTensor<T>& x, T y, unsigned)
{
    std::transform(x.begin(), x.end(), dst.begin(), [y](T value) { return value + y; });
}
void Muls(RegTensor<float>& dst, const RegTensor<float>& x, float y, unsigned)
{
    std::transform(x.begin(), x.end(), dst.begin(), [y](float value) { return value * y; });
}
void Div(RegTensor<float>& dst, const RegTensor<float>& x, const RegTensor<float>& y, unsigned)
{
    std::transform(x.begin(), x.end(), y.begin(), dst.begin(), std::divides<float>());
}
void Exp(RegTensor<float>& dst, const RegTensor<float>& src, unsigned)
{
    std::transform(src.begin(), src.end(), dst.begin(),
                   [](float value) { return static_cast<float>(std::exp(static_cast<double>(value))); });
}
} // namespace Reg
} // namespace AscendC
