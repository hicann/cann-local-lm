// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "kernel_operator.h"
#include "gdn_resident_prefill_tiling.h"

#include <cce_aicore_intrinsics.h>
#include <cstdint>

#if __NPU_ARCH__ == 3003
namespace GdnResident32h {
using namespace AscendC;

// V2 Static on-chip memory map (ZERO TPipe -> ZERO register-form WAIT_FLAG, ZERO BAR.F!):
//   UB (VECCALC, 128 KiB = 131,072 B):
//     H(0..8191)     [0,     16 KiB): kk0/qk0 -> v0/Rhs0 -> corrUb (2 heads x 2 slots x 4 KiB) -> Weight<0>
//     H(8192..16383) [16,    32 KiB): gShared(cc2ub)->kk1/qk1 -> ks1(cc2ub) -> Weight<1>
//     H(16384..32767)[32,    64 KiB): Y output (OutputExport async MTE3)
//     H(32768..40959)[64,    80 KiB): qs0 (direct L0C->UB, resident through CausalOut!)
//     H(40960..49151)[80,    96 KiB): qs1 (direct L0C->UB, resident through CausalOut!)
//     H(49152..57343)[96,   112 KiB): CtlCache stage (j==0) -> ks0(cc2ub) -> v1/Rhs1
//     H(57344..61439)[112,  120 KiB): inverse (4 KiB) -> Diagonal (1 KiB)
//     H(61440..65535)[120,  128 KiB): Ctl (F(30720..32767), 8 KiB)
//
//   L1 (A1, 1 MiB = 1,048,576 B EXACT):
//     States:    [0,       524288)  512 KiB (16 slots x 128x128 half NZ)
//     Query:     [524288,  589824)   64 KiB (2 banks x 2 Q heads x 64x128 half NZ, 512 B burst!)
//     Key:       [589824,  655360)   64 KiB (2 banks x 2 K heads x 64x128 half NZ, 512 B burst!)
//     Value:     [655360,  786432)  128 KiB (2 banks x 4 V heads x 64x128 half NZ, 1024 B burst!)
//     Beta:      [786432,  790528)    4 KiB (64 rows x 32 heads half)
//     Gate:      [790528,  798720)    8 KiB (64 rows x 32 heads float)
//     CtlCache:  [798720,  806912)    8 KiB (7 pairs x 256 floats)
//     S:         [806912,  917504)  108 KiB (55,296 halfs compact scratch)
//     ResEven:   [917504,  983040)   64 KiB (ResEven FP32 for kHead == 8 even)
//     ResOdd:    [983040, 1048576)   64 KiB (ResOdd FP32 for kHead == 8 odd)
namespace StaticViews32 {
constexpr uint32_t kL1Bytes = 1048576U;

constexpr uint32_t kStatesOff = 0U;
constexpr uint32_t kQueryOff = 524288U;
constexpr uint32_t kKeyOff = 589824U;
constexpr uint32_t kValueOff = 655360U;
constexpr uint32_t kBetaOff = 786432U;
constexpr uint32_t kGateOff = 790528U;
constexpr uint32_t kCtlCacheOff = 798720U;
constexpr uint32_t kScratchOff = 806912U;
constexpr uint32_t kResEvenOff = 917504U;
constexpr uint32_t kResOddOff = 983040U;
constexpr uint32_t kL1End = kResOddOff + 65536U;

static_assert(kStatesOff + 524288U == kQueryOff, "L1 States layout");
static_assert(kQueryOff + 65536U == kKeyOff, "L1 Query layout");
static_assert(kKeyOff + 65536U == kValueOff, "L1 Key layout");
static_assert(kValueOff + 131072U == kBetaOff, "L1 Value layout");
static_assert(kBetaOff + 4096U == kGateOff, "L1 Beta layout");
static_assert(kGateOff + 8192U == kCtlCacheOff, "L1 Gate layout");
static_assert(kCtlCacheOff + 8192U == kScratchOff, "L1 CtlCache layout");
static_assert(kScratchOff + 110592U == kResEvenOff, "L1 Scratch layout");
static_assert(kResEvenOff + 65536U == kResOddOff, "L1 ResEven layout");
static_assert(kL1End == kL1Bytes, "L1 exact 1 MiB check");

// Compact S half offsets (total = 55,296 halfs = 108 KiB):
constexpr uint32_t kSKkQk0 = 0U;      // 8192 halfs (kk0: 0..4095, qk0: 4096..8191)
constexpr uint32_t kSKkQk1 = 8192U;   // 8192 halfs (kk1: 8192..12287, qk1: 12288..16383)
constexpr uint32_t kSWeight0 = 0U;    // 8192 halfs (reuses kk0/qk0 after CacheCoefficients!)
constexpr uint32_t kSWeight1 = 8192U; // 8192 halfs (reuses kk1/qk1 after CacheCoefficients!)
constexpr uint32_t kSInv = 16384U;    // 2048 halfs (16 x 128 NZ inverse)
constexpr uint32_t kSDiag = 16384U;   //  512 halfs (reuses kSInv after CausalOutputStream32!)
constexpr uint32_t kSPre0 = 18432U;   // 2048 halfs
constexpr uint32_t kSPre1 = 20480U;   // 2048 halfs
constexpr uint32_t kSRhs0 = 22528U;   // 8192 halfs
constexpr uint32_t kSRhs1 = 30720U;   // 8192 halfs
constexpr uint32_t kSD0 = 38912U;     // 8192 halfs
constexpr uint32_t kSD1 = 47104U;     // 8192 halfs
static_assert(kSD1 + 8192U == 55296U, "S layout overflow");

__aicore__ inline LocalTensor<half> H(uint32_t n = 0U)
{
    return LocalTensor<half>(TPosition::VECCALC, n * 2U, 65536U - n);
}
__aicore__ inline LocalTensor<float> F(uint32_t n = 0U)
{
    return LocalTensor<float>(TPosition::VECCALC, n * 4U, 32768U - n);
}
__aicore__ inline LocalTensor<half> States() { return LocalTensor<half>(TPosition::A1, kStatesOff, 262144U); }
__aicore__ inline LocalTensor<half> Query() { return LocalTensor<half>(TPosition::A1, kQueryOff, 32768U); }
__aicore__ inline LocalTensor<half> Key() { return LocalTensor<half>(TPosition::A1, kKeyOff, 32768U); }
__aicore__ inline LocalTensor<half> Value() { return LocalTensor<half>(TPosition::A1, kValueOff, 65536U); }
__aicore__ inline LocalTensor<half> Beta() { return LocalTensor<half>(TPosition::A1, kBetaOff, 2048U); }
__aicore__ inline LocalTensor<float> Gate() { return LocalTensor<float>(TPosition::A1, kGateOff, 2048U); }
__aicore__ inline LocalTensor<float> CtlCache(uint32_t n = 0U)
{
    return LocalTensor<float>(TPosition::A1, kCtlCacheOff + n * 4U, 2048U - n);
}
__aicore__ inline LocalTensor<half> S(uint32_t n = 0U)
{
    return LocalTensor<half>(TPosition::A1, kScratchOff + n * 2U, 55296U - n);
}
__aicore__ inline LocalTensor<half> ResEven(uint32_t n = 0U)
{
    return LocalTensor<half>(TPosition::A1, kResEvenOff + n * 2U, 32768U - n);
}
__aicore__ inline LocalTensor<half> ResOdd(uint32_t n = 0U)
{
    return LocalTensor<half>(TPosition::A1, kResOddOff + n * 2U, 32768U - n);
}
// Id128 aliases Query (during InitializeGroup) or S[kSRhs0..kSRhs1] (during Terminal) -> 0 B permanent L1!
__aicore__ inline LocalTensor<half> Id128Init() { return LocalTensor<half>(TPosition::A1, kQueryOff, 16384U); }
__aicore__ inline LocalTensor<half> Id128Term()
{
    return LocalTensor<half>(TPosition::A1, kScratchOff + kSRhs0 * 2U, 16384U);
}
__aicore__ inline LocalTensor<half> A(uint32_t n = 0U) { return LocalTensor<half>(TPosition::A2, n * 2U, 32768U - n); }
__aicore__ inline LocalTensor<half> B(uint32_t n = 0U) { return LocalTensor<half>(TPosition::B2, n * 2U, 32768U - n); }
__aicore__ inline LocalTensor<half> C(uint32_t n = 0U) { return LocalTensor<half>(TPosition::CO1, n * 2U, 32768U - n); }
} // namespace StaticViews32

// Compile-time immediate flag wrappers -> ZERO register-form WAIT_FLAG!
namespace PipeSync {
template <pipe_t Src, pipe_t Dst, event_t Ev>
__aicore__ inline void Sync()
{
    set_flag(Src, Dst, Ev);
    wait_flag(Src, Dst, Ev);
}
template <pipe_t Src, pipe_t Dst, uint16_t h, event_t Ev0 = EVENT_ID0, event_t Ev1 = EVENT_ID1>
__aicore__ inline void SetH()
{
    if constexpr (h == 0U) {
        set_flag(Src, Dst, Ev0);
    } else {
        set_flag(Src, Dst, Ev1);
    }
}
template <pipe_t Src, pipe_t Dst, uint16_t h, event_t Ev0 = EVENT_ID0, event_t Ev1 = EVENT_ID1>
__aicore__ inline void WaitH()
{
    if constexpr (h == 0U) {
        wait_flag(Src, Dst, Ev0);
    } else {
        wait_flag(Src, Dst, Ev1);
    }
}
template <pipe_t Src, pipe_t Dst, uint16_t h, event_t Ev0 = EVENT_ID0, event_t Ev1 = EVENT_ID1>
__aicore__ inline void SyncH()
{
    SetH<Src, Dst, h, Ev0, Ev1>();
    WaitH<Src, Dst, h, Ev0, Ev1>();
}
__aicore__ inline void SetMte1Mte2Bank(uint16_t bank)
{
    if (bank == 0U) {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    } else {
        set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    }
}
__aicore__ inline void WaitMte1Mte2Bank(uint16_t bank)
{
    if (bank == 0U) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    } else {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    }
}
} // namespace PipeSync

// Direct Kirin X90 Fixpipe intrinsics -> ZERO BAR.F, ZERO redundant set_loop3_para!
namespace DirectFix {
__aicore__ inline void CcToL1(const LocalTensor<half>& dst, const LocalTensor<half>& src, uint16_t m, uint16_t n,
                              uint16_t srcStride, uint32_t dstStride, bool nz2nd, uint8_t unitFlag = 0U)
{
    copy_matrix_cc_to_cbuf(
        reinterpret_cast<__cbuf__ half*>(dst.GetPhyAddr()), reinterpret_cast<__cc__ half*>(src.GetPhyAddr()), 0U, n, m,
        dstStride, srcStride, 0U, unitFlag, static_cast<uint64_t>(QuantMode_t::NoQuant), 0U, false, nz2nd,
        static_cast<uint64_t>(QuantMode_post::NoConv), 0U, false, false, 0U, false, false, false, false);
}

__aicore__ inline void CcToUb(const LocalTensor<half>& dst, const LocalTensor<half>& src, uint16_t m, uint16_t n,
                              uint16_t srcStride, uint32_t dstStride, bool nz2nd, uint8_t unitFlag = 0U)
{
    copy_matrix_cc_to_ub(
        reinterpret_cast<__ubuf__ half*>(dst.GetPhyAddr()), reinterpret_cast<__cc__ half*>(src.GetPhyAddr()), 0U, n, m,
        dstStride, srcStride, 0U, unitFlag, static_cast<uint64_t>(QuantMode_t::NoQuant), 0U, false, nz2nd,
        static_cast<uint64_t>(QuantMode_post::NoConv), 0U, false, false, 0U, false, false, false, false);
}
} // namespace DirectFix

namespace GdnNz64Matrix {
__aicore__ inline void A(const LocalTensor<half>& dst, const LocalTensor<half>& src, uint16_t m, uint16_t k,
                         uint16_t frameRows)
{
    LoadData2DParams ld;
    ld.startIndex = 0;
    ld.repeatTimes = k / 16;
    ld.srcStride = frameRows / 16;
    ld.dstGap = 0;
    ld.ifTranspose = false;
    for (uint16_t mb = 0; mb < m / 16; ++mb) {
        LoadData(dst[mb * k * 16], src[mb * 256], ld);
    }
}
__aicore__ inline void B(const LocalTensor<half>& dst, const LocalTensor<half>& src, uint16_t n, uint16_t k,
                         uint16_t frameRows)
{
    LoadData2dTransposeParams tr;
    tr.startIndex = 0;
    tr.repeatTimes = n / 16;
    tr.srcStride = frameRows / 16;
    tr.dstGap = 0;
    tr.dstFracGap = 0;
    for (uint16_t kb = 0; kb < k / 16; ++kb) {
        LoadDataWithTranspose(dst[kb * n * 16], src[kb * 256], tr);
    }
}
__aicore__ inline void AT(const LocalTensor<half>& dst, const LocalTensor<half>& src, uint16_t m, uint16_t k)
{
    LoadData2dTransposeParams tr;
    tr.startIndex = 0;
    tr.repeatTimes = static_cast<uint8_t>((m / 16) * (k / 16));
    tr.srcStride = 1;
    tr.dstGap = 0;
    tr.dstFracGap = 0;
    LoadDataWithTranspose(dst, src, tr);
}
__aicore__ inline void FixL1Nz(const LocalTensor<half>& dst, const LocalTensor<half>& c, uint16_t m, uint16_t n,
                               uint16_t frameRows)
{
    PipeSync::Sync<PIPE_M, PIPE_FIX, EVENT_ID0>();
    DirectFix::CcToL1(dst, c, m, n, m, static_cast<uint32_t>(frameRows) * 16U, false, 0U);
}
} // namespace GdnNz64Matrix

namespace GdnFusedHalf {
constexpr Reg::CastTrait HALF_RINT_SAT = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_RINT};
constexpr Reg::CastTrait HALF_TO_FLOAT = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                          RoundMode::CAST_NONE};

__simd_callee__ inline void LoadHalf(Reg::RegTensor<float>& value, __ubuf__ half* input, Reg::MaskReg& mask)
{
    Reg::RegTensor<half> narrow;
    Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(narrow, input);
    Reg::Cast<float, half, HALF_TO_FLOAT>(value, narrow, mask);
}
__simd_callee__ inline void StoreHalf(__ubuf__ half* output, Reg::RegTensor<float>& value, Reg::MaskReg& mask)
{
    Reg::RegTensor<half> narrow;
    Reg::Cast<half, float, HALF_RINT_SAT>(narrow, value, mask);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(output, narrow, mask);
}
template <uint16_t Elements, bool Normalize>
__simd_vf__ inline void Linear(__ubuf__ float* input, __ubuf__ float* inverse, __ubuf__ half* output)
{
    auto mask = Reg::CreateMask<float>();
    Reg::RegTensor<float> value, scale;
    Reg::RegTensor<half> narrow;
    if constexpr (Normalize) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scale, inverse);
    }
    for (uint16_t first = 0; first < Elements; first += 64) {
        Reg::LoadAlign(value, input + first);
        if constexpr (Normalize) {
            Reg::Mul(value, value, scale, mask);
        }
        Reg::Cast<half, float, HALF_RINT_SAT>(narrow, value, mask);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(output + first, narrow, mask);
    }
}
} // namespace GdnFusedHalf

namespace IdentityVf {
__simd_vf__ inline void BuildIdentity128Nz(__ubuf__ half* dst)
{
    auto hm = Reg::CreateMask<half>();
    Reg::RegTensor<half> zero, one, x0, x1;
    Reg::Duplicate(zero, static_cast<half>(0.0f), hm);
    Reg::Duplicate(one, static_cast<half>(1.0f), hm);
    for (uint16_t off = 0U; off < 16384U; off += 128U) {
        Reg::StoreAlign(dst + off, zero, hm);
    }
    Reg::RegTensor<uint16_t> lane, row, col, mask, r0, r1;
    Reg::MaskReg eq0, eq1;
    Reg::Arange<int16_t>(reinterpret_cast<Reg::RegTensor<int16_t>&>(lane), int16_t(0));
    Reg::ShiftRights(row, lane, int16_t(4), hm);
    Reg::Duplicate(mask, uint16_t(15), hm);
    Reg::And(col, lane, mask, hm);
    Reg::Sub(r0, row, col, hm);
    Reg::Compares<uint16_t, CMPMODE::EQ>(eq0, r0, uint16_t(0), hm);
    Reg::Select(x0, one, zero, eq0);
    Reg::Adds(r1, row, uint16_t(8), hm);
    Reg::Sub(r1, r1, col, hm);
    Reg::Compares<uint16_t, CMPMODE::EQ>(eq1, r1, uint16_t(0), hm);
    Reg::Select(x1, one, zero, eq1);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_STORE>();
    for (uint16_t b = 0U; b < 8U; ++b) {
        const uint16_t base = static_cast<uint16_t>(b * 2304U);
        Reg::StoreAlign(dst + base, x0, hm);
        Reg::StoreAlign(dst + base + 128U, x1, hm);
    }
}
} // namespace IdentityVf

namespace StateTransposeVf {
__simd_vf__ inline void Transpose128x128Fast(__ubuf__ float* mat, __ubuf__ float* scratch)
{
    auto m64 = Reg::CreateMask<float>();
    Reg::RegTensor<uint32_t> baseIdx, idx;
    Reg::Arange<int32_t>(reinterpret_cast<Reg::RegTensor<int32_t>&>(baseIdx), int32_t(0));
    Reg::ShiftLefts(baseIdx, baseIdx, int16_t(6), m64);

    __ubuf__ float* tmpA = scratch;
    __ubuf__ float* tmpB = scratch + 4096U;

    for (uint16_t r = 0U; r < 64U; ++r) {
        Reg::RegTensor<float> v;
        Reg::LoadAlign(v, mat + r * 128U);
        Reg::StoreAlign(tmpA + r * 64U, v, m64);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint16_t c = 0U; c < 64U; ++c) {
        Reg::RegTensor<float> v;
        Reg::Adds(idx, baseIdx, uint32_t(c), m64);
        Reg::Gather<float, float, uint32_t>(v, tmpA, idx, m64);
        Reg::StoreAlign(mat + c * 128U, v, m64);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    for (uint16_t r = 0U; r < 64U; ++r) {
        Reg::RegTensor<float> v;
        Reg::LoadAlign(v, mat + (64U + r) * 128U + 64U);
        Reg::StoreAlign(tmpA + r * 64U, v, m64);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint16_t c = 0U; c < 64U; ++c) {
        Reg::RegTensor<float> v;
        Reg::Adds(idx, baseIdx, uint32_t(c), m64);
        Reg::Gather<float, float, uint32_t>(v, tmpA, idx, m64);
        Reg::StoreAlign(mat + (64U + c) * 128U + 64U, v, m64);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    for (uint16_t r = 0U; r < 64U; ++r) {
        Reg::RegTensor<float> v01, v10;
        Reg::LoadAlign(v01, mat + r * 128U + 64U);
        Reg::LoadAlign(v10, mat + (64U + r) * 128U);
        Reg::StoreAlign(tmpA + r * 64U, v01, m64);
        Reg::StoreAlign(tmpB + r * 64U, v10, m64);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    for (uint16_t c = 0U; c < 64U; ++c) {
        Reg::RegTensor<float> t01, t10;
        Reg::Adds(idx, baseIdx, uint32_t(c), m64);
        Reg::Gather<float, float, uint32_t>(t01, tmpA, idx, m64);
        Reg::Gather<float, float, uint32_t>(t10, tmpB, idx, m64);
        Reg::StoreAlign(mat + (64U + c) * 128U, t01, m64);
        Reg::StoreAlign(mat + c * 128U + 64U, t10, m64);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}
} // namespace StateTransposeVf

namespace NzHalfVf {
__simd_callee__ inline void BroadcastHalf(Reg::RegTensor<half>& h, Reg::RegTensor<float>& f)
{
    auto m = Reg::CreateMask<float>();
    auto hm = Reg::CreateMask<half>();
    Reg::RegTensor<half> x;
    Reg::Cast<half, float, GdnFusedHalf::HALF_RINT_SAT>(x, f, m);
    Reg::Duplicate<half, Reg::HighLowPart::LOWEST>(h, x, hm);
}
} // namespace NzHalfVf

namespace FloatDecayHalfWeights {
// Supports separate src/dst pointers so h=0 writes H(0)/H(4096) from shared H(8192)/H(12288),
// eliminating the duplicate 16 KiB gShared copy!
__simd_vf__ inline void Coeff(__ubuf__ half* srcKk, __ubuf__ half* srcQk, __ubuf__ half* dstKk, __ubuf__ half* dstQk,
                              __ubuf__ float* beta, __ubuf__ float* decay, __ubuf__ float* prefix, __ubuf__ float* tail,
                              float invCk2, float qScale)
{
    auto m = Reg::CreateMask<float>();
    auto e = Reg::CreateMask<float, Reg::MaskPattern::VL8>();
    auto hm = Reg::CreateMask<half>();
    Reg::RegTensor<float> w, w0, p, a, one, bf;
    Reg::RegTensor<int32_t> col32;
    Reg::MaskReg diagonal, firstRow, lt, le;
    Reg::RegTensor<half> h0, h1, h0dup, h1dup, weight, be, b, x, y, zero, negative, invCk2H, qScaleH;
    Reg::RegTensor<uint16_t> lane, col, row, mask, relative, even, index;
    Reg::Arange<int32_t>(col32, int32_t(0));
    Reg::Duplicate(w, 0.0f, m);
    Reg::Duplicate(p, 1.0f, m);
    Reg::Duplicate(one, 1.0f, m);
    Reg::Arange<int16_t>(reinterpret_cast<Reg::RegTensor<int16_t>&>(lane), int16_t(0));
    Reg::Duplicate(mask, uint16_t(63), hm);
    Reg::And(col, lane, mask, hm);
    Reg::ShiftRights(row, lane, int16_t(6), hm);
    Reg::ShiftLefts(even, col, int16_t(1), hm);
    Reg::Sub(relative, col, row, hm);
    Reg::Compares<uint16_t, CMPMODE::EQ>(firstRow, row, uint16_t(0), hm);
    Reg::Duplicate(zero, static_cast<half>(0.0f), hm);
    Reg::Duplicate(invCk2H, static_cast<half>(invCk2), hm);
    Reg::Duplicate(qScaleH, static_cast<half>(qScale), hm);
    Reg::LoadAlign(bf, beta);
    Reg::Cast<half, float, GdnFusedHalf::HALF_RINT_SAT>(be, bf, m);
    for (uint16_t i = 0; i < 64; i += 2) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(a, decay + i);
        Reg::Mul(w, w, a, m);
        Reg::Compares<int32_t, CMPMODE::EQ>(diagonal, col32, int32_t(i), m);
        Reg::Select(w, one, w, diagonal);
        Reg::Mul(p, p, a, m);
        Reg::StoreAlign(prefix + i * 8, p, e);
        w0 = w;
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(a, decay + i + 1);
        Reg::Mul(w, w, a, m);
        Reg::Compares<int32_t, CMPMODE::EQ>(diagonal, col32, int32_t(i + 1), m);
        Reg::Select(w, one, w, diagonal);
        Reg::Mul(p, p, a, m);
        Reg::StoreAlign(prefix + (i + 1) * 8, p, e);
        Reg::Cast<half, float, GdnFusedHalf::HALF_RINT_SAT>(h0, w0, m);
        Reg::Cast<half, float, GdnFusedHalf::HALF_RINT_SAT>(h1, w, m);
        Reg::Gather<half, uint16_t>(h0dup, h0, even);
        Reg::Gather<half, uint16_t>(h1dup, h1, even);
        Reg::Select(weight, h0dup, h1dup, firstRow);
        Reg::Adds(index, row, uint16_t(i), hm);
        Reg::ShiftLefts(index, index, int16_t(1), hm);
        Reg::Gather<half, uint16_t>(b, be, index);
        Reg::LoadAlign(x, srcKk + i * 64);
        Reg::LoadAlign(y, srcQk + i * 64);
        Reg::Mul(x, x, invCk2H, hm);
        Reg::Mul(y, y, invCk2H, hm);
        Reg::Mul(y, y, qScaleH, hm);
        Reg::Mul(x, x, weight, hm);
        Reg::Mul(x, x, b, hm);
        Reg::Mul(y, y, weight, hm);
        Reg::Compares<int16_t, CMPMODE::LT>(lt, reinterpret_cast<Reg::RegTensor<int16_t>&>(relative), int16_t(i), hm);
        Reg::Compares<int16_t, CMPMODE::LE>(le, reinterpret_cast<Reg::RegTensor<int16_t>&>(relative), int16_t(i), hm);
        Reg::Select(x, x, zero, lt);
        Reg::Select(y, y, zero, le);
        Reg::Compares<uint16_t, CMPMODE::LT>(lt, col, uint16_t((i / 16) * 16), hm);
        Reg::Sub(negative, zero, x, hm);
        Reg::Select(x, negative, x, lt);
        Reg::StoreAlign(dstKk + i * 64, x, hm);
        Reg::StoreAlign(dstQk + i * 64, y, hm);
    }
    Reg::StoreAlign(tail, w, m);
}
} // namespace FloatDecayHalfWeights

namespace HomogeneousEpilogues {
using NzHalfVf::BroadcastHalf;
__simd_vf__ inline void Rhs(__ubuf__ half* ks, __ubuf__ half* v, __ubuf__ float* beta, __ubuf__ float* prefix,
                            __ubuf__ float* sigma, float invCk)
{
    auto m = Reg::CreateMask<float>();
    auto hm = Reg::CreateMask<half>();
    Reg::RegTensor<float> bf, pf, sf;
    Reg::RegTensor<uint32_t> pi;
    Reg::RegTensor<half> be, pe, s, b, p, x, y;
    Reg::RegTensor<uint16_t> lane, row, ix;
    Reg::Arange<int32_t>(reinterpret_cast<Reg::RegTensor<int32_t>&>(pi), int32_t(0));
    Reg::Muls(pi, pi, uint32_t(8), m);
    Reg::Gather<float, float, uint32_t>(pf, prefix, pi, m);
    Reg::LoadAlign(bf, beta);
    Reg::Muls(bf, bf, 128.0f, m);
    Reg::Cast<half, float, GdnFusedHalf::HALF_RINT_SAT>(be, bf, m);
    Reg::Cast<half, float, GdnFusedHalf::HALF_RINT_SAT>(pe, pf, m);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sf, sigma);
    Reg::Muls(sf, sf, invCk, m);
    BroadcastHalf(s, sf);
    Reg::Arange<int16_t>(reinterpret_cast<Reg::RegTensor<int16_t>&>(lane), int16_t(0));
    Reg::ShiftRights(row, lane, int16_t(4), hm);
    for (uint16_t first = 0; first < 64; first += 8) {
        Reg::Adds(ix, row, uint16_t(first), hm);
        Reg::ShiftLefts(ix, ix, int16_t(1), hm);
        Reg::Gather<half, uint16_t>(b, be, ix);
        Reg::Gather<half, uint16_t>(p, pe, ix);
        Reg::RegTensor<half> x1, y1;
        for (uint16_t nb = 0; nb < 8; nb += 2) {
            const uint16_t o0 = nb * 1024 + first * 16;
            const uint16_t o1 = (nb + 1) * 1024 + first * 16;
            Reg::LoadAlign(x, ks + o0);
            Reg::LoadAlign(y, v + o0);
            Reg::LoadAlign(x1, ks + o1);
            Reg::LoadAlign(y1, v + o1);
            Reg::Mul(x, x, s, hm);
            Reg::Mul(x1, x1, s, hm);
            Reg::Mul(x, x, p, hm);
            Reg::Mul(x1, x1, p, hm);
            Reg::Sub(y, y, x, hm);
            Reg::Sub(y1, y1, x1, hm);
            Reg::Mul(y, y, b, hm);
            Reg::Mul(y1, y1, b, hm);
            Reg::StoreAlign(v + o0, y, hm);
            Reg::StoreAlign(v + o1, y1, hm);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}
} // namespace HomogeneousEpilogues

namespace LegacyRank {
template <uint16_t startRow, uint16_t endRow>
__simd_vf__ inline void WeightSlice(__ubuf__ half* d, __ubuf__ float* tail, __ubuf__ half* output, float weightScale)
{
    auto mask = Reg::CreateMask<float>();
    Reg::RegTensor<float> x, w;
    Reg::RegTensor<uint32_t> lane, row, indices;
    Reg::Arange<int32_t>(reinterpret_cast<Reg::RegTensor<int32_t>&>(lane), int32_t{0});
    Reg::ShiftRights(row, lane, int16_t{4}, mask);
    for (uint16_t first = startRow; first < endRow; first += 4) {
        Reg::Adds(indices, row, uint32_t{first}, mask);
        Reg::Gather<float, float, uint32_t>(w, tail, indices, mask);
        Reg::Muls(w, w, weightScale, mask);
        Reg::RegTensor<float> x1;
        for (uint16_t block = 0; block < 8; block += 2) {
            const uint16_t at0 = block * 1024 + first * 16;
            const uint16_t at1 = (block + 1) * 1024 + first * 16;
            GdnFusedHalf::LoadHalf(x, d + at0, mask);
            GdnFusedHalf::LoadHalf(x1, d + at1, mask);
            Reg::Mul(x, x, w, mask);
            Reg::Mul(x1, x1, w, mask);
            GdnFusedHalf::StoreHalf(output + at0, x, mask);
            GdnFusedHalf::StoreHalf(output + at1, x1, mask);
        }
    }
}
template <uint16_t outputStride, uint16_t rows>
__simd_vf__ inline void OutputNd(__ubuf__ half* correction, __ubuf__ half* qs, __ubuf__ float* prefix,
                                 __ubuf__ half* output, float invCq)
{
    auto halfMask = Reg::CreateMask<half>();
    Reg::RegTensor<float> pf, pf1;
    Reg::RegTensor<half> p, p1, downscale, qScale, x, y, x1, y1;
    Reg::Duplicate(downscale, static_cast<half>(0x1p-7f), halfMask);
    Reg::Duplicate(qScale, static_cast<half>(invCq), halfMask);
    for (uint16_t row = 0; row < rows; row += 2) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pf, prefix + row * 8);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pf1, prefix + (row + 1) * 8);
        NzHalfVf::BroadcastHalf(p, pf);
        NzHalfVf::BroadcastHalf(p1, pf1);
        Reg::LoadAlign(x, correction + row * 128);
        Reg::LoadAlign(y, qs + row * 128);
        Reg::LoadAlign(x1, correction + (row + 1) * 128);
        Reg::LoadAlign(y1, qs + (row + 1) * 128);
        Reg::Mul(y, y, qScale, halfMask);
        Reg::Mul(y1, y1, qScale, halfMask);
        Reg::Mul(y, y, p, halfMask);
        Reg::Mul(y1, y1, p1, halfMask);
        Reg::Mul(x, x, downscale, halfMask);
        Reg::Mul(x1, x1, downscale, halfMask);
        Reg::Add(x, x, y, halfMask);
        Reg::Add(x1, x1, y1, halfMask);
        Reg::StoreAlign(output + row * outputStride, x, halfMask);
        Reg::StoreAlign(output + (row + 1) * outputStride, x1, halfMask);
    }
}
} // namespace LegacyRank

namespace CausalOutputStream32 {
using namespace StaticViews32;
template <uint16_t h>
__aicore__ inline void LoadBegin()
{
    PipeSync::WaitH<PIPE_M, PIPE_MTE1, h, EVENT_ID3, EVENT_ID4>();
}
template <uint16_t h, bool init = true, uint8_t flag = 3>
__aicore__ inline void Multiply(uint16_t n, uint16_t k)
{
    PipeSync::SyncH<PIPE_MTE1, PIPE_M, h, EVENT_ID0, EVENT_ID1>();
    MmadParams mm;
    mm.m = 16;
    mm.n = n;
    mm.k = k;
    mm.cmatrixInitVal = init;
    mm.unitFlag = flag;
    Mmad(C(h * 2048U), A(h * 2048U), B(h * 6144U), mm);
    PipeSync::SetH<PIPE_M, PIPE_MTE1, h, EVENT_ID3, EVENT_ID4>();
}
template <uint16_t h>
__aicore__ inline void FixL1(uint32_t dst, uint16_t n, uint16_t frameRows, bool signalMte1)
{
    DirectFix::CcToL1(S(dst), C(h * 2048U), 16U, n, 16U, static_cast<uint32_t>(frameRows) * 16U, false, 3U);
    if (signalMte1) {
        PipeSync::SetH<PIPE_FIX, PIPE_MTE1, h, EVENT_ID0, EVENT_ID1>();
    }
}
template <uint16_t h>
__aicore__ inline void Precondition(uint16_t first, bool isLast)
{
    LoadBegin<h>();
    GdnNz64Matrix::A(A(h * 2048U), S(kSInv + h * 1024U + first * 16U), 16U, 16U, 16U);
    GdnNz64Matrix::B(B(h * 6144U), S(h * 8192U + first * 16U), first, 16U, 64U);
    Multiply<h>(first, 16U);
    FixL1<h>((h == 0U ? kSPre0 : kSPre1) + first * (first - 16U) / 2U, first, 16U, isLast);
}
template <uint16_t h>
__aicore__ inline void First()
{
    LoadBegin<h>();
    PipeSync::WaitH<PIPE_MTE3, PIPE_MTE1, h, EVENT_ID0, EVENT_ID1>();
    GdnNz64Matrix::A(A(h * 2048U), S(kSInv + h * 1024U), 16U, 16U, 16U);
    GdnNz64Matrix::B(B(h * 6144U), S((h == 0U ? kSRhs0 : kSRhs1)), 128U, 16U, 64U);
    Multiply<h>(128U, 16U);
    FixL1<h>((h == 0U ? kSD0 : kSD1), 128U, 64U, true);
}
template <uint16_t h>
__aicore__ inline void Project(uint16_t first)
{
    LoadBegin<h>();
    GdnNz64Matrix::A(A(h * 2048U), S(kSInv + h * 1024U + first * 16U), 16U, 16U, 16U);
    GdnNz64Matrix::B(B(h * 6144U), S((h == 0U ? kSRhs0 : kSRhs1) + first * 16U), 128U, 16U, 64U);
    Multiply<h, true, 2>(128U, 16U);
}
template <uint16_t h>
__aicore__ inline void Cross(uint16_t first)
{
    LoadBegin<h>();
    GdnNz64Matrix::A(A(h * 2048U), S((h == 0U ? kSPre0 : kSPre1) + first * (first - 16U) / 2U), 16U, first, 16U);
    GdnNz64Matrix::B(B(h * 6144U), S((h == 0U ? kSD0 : kSD1)), 128U, first, 64U);
    Multiply<h, false, 3>(128U, first);
    FixL1<h>((h == 0U ? kSD0 : kSD1) + first * 16U, 128U, 64U, true);
}
__aicore__ inline void CacheCoefficients()
{
    GdnNz64Matrix::A(A(4096U), S(4096U), 64U, 64U, 64U);
    GdnNz64Matrix::A(A(8192U), S(12288U), 64U, 64U, 64U);
    set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID2); // kk/qk in S(0..16383) done -> free for Weight!
}
// Direct L0C -> UB double-buffered Output<h>(part): ZERO L1 write, ZERO L1->UB MTE1 copy, ZERO BAR.F!
template <uint16_t h, uint16_t part>
__aicore__ inline void OutputDirect()
{
    constexpr uint16_t slot = part & 1U;
    if constexpr (part != 0U) {
        PipeSync::WaitH<PIPE_M, PIPE_MTE1, h, EVENT_ID5, EVENT_ID6>();
    }
    PipeSync::WaitH<PIPE_FIX, PIPE_MTE1, h, EVENT_ID0, EVENT_ID1>();
    GdnNz64Matrix::B(B(12288U + h * 8192U + part * 2048U), S((h == 0U ? kSD0 : kSD1) + part * 256U), 128U, 16U, 64U);
    PipeSync::Sync<PIPE_MTE1, PIPE_M, EVENT_ID6>();
    MmadParams mm;
    mm.m = 16;
    mm.n = 128;
    mm.k = (part + 1U) * 16U;
    mm.cmatrixInitVal = true;
    mm.unitFlag = 3;
    Mmad(C(4096U + h * 8192U + part * 2048U), A(4096U + h * 4096U + part * 1024U), B(12288U + h * 8192U), mm);
    PipeSync::SetH<PIPE_M, PIPE_MTE1, h, EVENT_ID5, EVENT_ID6>();
    if constexpr (part >= 2U) {
        if constexpr (h == 0U) {
            PipeSync::WaitH<PIPE_V, PIPE_FIX, slot, EVENT_ID4, EVENT_ID5>();
        } else {
            PipeSync::WaitH<PIPE_V, PIPE_FIX, slot, EVENT_ID6, EVENT_ID7>();
        }
    }
    DirectFix::CcToUb(H(h * 4096U + slot * 2048U), C(4096U + h * 8192U + part * 2048U), 16U, 128U, 16U, 128U, true, 3U);
    if constexpr (h == 0U) {
        PipeSync::SetH<PIPE_FIX, PIPE_V, slot, EVENT_ID4, EVENT_ID5>();
    } else {
        PipeSync::SetH<PIPE_FIX, PIPE_V, slot, EVENT_ID6, EVENT_ID7>();
    }
    if constexpr (part == 3U) {
        PipeSync::SetH<PIPE_FIX, PIPE_M, h, EVENT_ID0, EVENT_ID1>();
    }
}
// Reads corr from H(h*4096 + slot*2048) and resident qs directly from H(32768 + h*8192 + part*2048)!
template <uint16_t h, uint16_t part>
__aicore__ inline void VectorComputeDirect(float invCq)
{
    constexpr uint16_t slot = part & 1U;
    if constexpr (h == 0U) {
        PipeSync::WaitH<PIPE_FIX, PIPE_V, slot, EVENT_ID4, EVENT_ID5>();
    } else {
        PipeSync::WaitH<PIPE_FIX, PIPE_V, slot, EVENT_ID6, EVENT_ID7>();
    }
    LegacyRank::OutputNd<256, 16>(
        reinterpret_cast<__ubuf__ half*>(H(h * 4096U + slot * 2048U).GetPhyAddr()),
        reinterpret_cast<__ubuf__ half*>(H(32768U + h * 8192U + part * 2048U).GetPhyAddr()),
        reinterpret_cast<__ubuf__ float*>(F(30720U + 512U + h * 512U + part * 128U).GetPhyAddr()),
        reinterpret_cast<__ubuf__ half*>(H(16384U + h * 128U + part * 4096U).GetPhyAddr()), invCq);
    if constexpr (part < 2U) {
        if constexpr (h == 0U) {
            PipeSync::SetH<PIPE_V, PIPE_FIX, slot, EVENT_ID4, EVENT_ID5>();
        } else {
            PipeSync::SetH<PIPE_V, PIPE_FIX, slot, EVENT_ID6, EVENT_ID7>();
        }
    }
}
__aicore__ inline void RetireOutputOperands()
{
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    set_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID5); // kSInv done -> free for kSDiag!
}
} // namespace CausalOutputStream32

namespace GdnEarlyGram {
__aicore__ inline void Project(const LocalTensor<half>& a, const LocalTensor<half>& b, const LocalTensor<half>& c,
                               uint16_t rows = 64)
{
    MmadParams mm;
    mm.m = rows;
    mm.n = 128;
    mm.k = 128;
    mm.cmatrixInitVal = true;
    Mmad(c[8192], a, b[8192], mm);
    Mmad(c[16384], a[8192], b[8192], mm);
}
} // namespace GdnEarlyGram

namespace SharedRawPair {
// V5: Split MTE1 loads (K -> K@K^T || Q -> Q@K^T || sEven(B[16384]) -> K@S_0 / Q@S_0)
// + split M->FIX (EV4 after K@S_0, EV5 after Q@S_0) + direct absorption of Append/StartFix waits!
// Places sEven in B(16384..32767) so B(0..16383) is 100% free right after Q@K^T for sOdd overlap!
template <bool fromAppend>
__aicore__ inline void Start(const LocalTensor<half>& a, const LocalTensor<half>& b, const LocalTensor<half>& c,
                             const LocalTensor<half>& k, const LocalTensor<half>& q, const LocalTensor<half>& sEven,
                             uint16_t rows0 = 64)
{
    if constexpr (fromAppend) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID3); // Append<0>(4) done -> A(0..8191) & B(0..8191) free!
    } else {
        PipeSync::Sync<PIPE_M, PIPE_MTE1, EVENT_ID7>();
    }
    GdnNz64Matrix::A(a, k, 64U, 128U, 64U);
    LoadData2DParams ld;
    ld.startIndex = 0;
    ld.srcStride = 1;
    ld.dstGap = 0;
    ld.ifTranspose = false;
    ld.repeatTimes = 32;
    LoadData(b, k, ld);
    PipeSync::Sync<PIPE_MTE1, PIPE_M, EVENT_ID0>();

    if constexpr (fromAppend) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0); // StartFix<0> done -> C(0..16383) free!
    } else {
        PipeSync::Sync<PIPE_FIX, PIPE_M, EVENT_ID0>();
    }
    MmadParams mm;
    mm.m = 64;
    mm.n = 64;
    mm.k = 128;
    mm.cmatrixInitVal = true;
    Mmad(c, a, b, mm); // K@K^T -> C(0..4095)

    // Load Q into A(8192) IN PARALLEL with K@K^T!
    if constexpr (fromAppend) {
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4); // Append<1>(4) done -> A(8192..16383) free!
    }
    GdnNz64Matrix::A(a[8192], q, 64U, 128U, 64U);
    PipeSync::Sync<PIPE_MTE1, PIPE_M, EVENT_ID1>();
    Mmad(c[4096], a[8192], b, mm);          // Q@K^T -> C(4096..8191)
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID3);  // K@K^T & Q@K^T ready!
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID5); // B(0..8191) free for sOdd!

    // Load sEven into B(16384..32767) IN PARALLEL with Q@K^T!
    ld.repeatTimes = 64;
    LoadData(b[16384], sEven, ld);
    PipeSync::Sync<PIPE_MTE1, PIPE_M, EVENT_ID2>();

    MmadParams mmP;
    mmP.m = rows0;
    mmP.n = 128;
    mmP.k = 128;
    mmP.cmatrixInitVal = true;
    Mmad(c[8192], a, b[16384], mmP);       // K@S_0 -> C(8192..16383)
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID4); // K@S_0 ready NOW (512 cyc earlier!)
    if constexpr (fromAppend) {
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1); // StartFix<1> done -> C(16384..32767) free!
    }
    Mmad(c[16384], a[8192], b[16384], mmP); // Q@S_0 -> C(16384..24575)
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID5);  // Q@S_0 ready!
}
// V5: Load sOdd into B(0..16383) IMMEDIATELY after Q@K^T (100% hidden behind K@S_0 & Q@S_0!),
// drain ks0 hidden behind Q@S_0, drain qs0 hidden behind K@S_1 -> ZERO Cube bubble across all 4 projections!
__aicore__ inline void Advance(const LocalTensor<half>& a, const LocalTensor<half>& b, const LocalTensor<half>& c,
                               const LocalTensor<half>& sOdd, uint16_t rows0 = 64, uint16_t rows1 = 64)
{
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID5);
    LoadData2DParams ld;
    ld.startIndex = 0;
    ld.srcStride = 1;
    ld.dstGap = 0;
    ld.ifTranspose = false;
    ld.repeatTimes = 64;
    LoadData(b, sOdd, ld);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);

    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
    DirectFix::CcToUb(StaticViews32::H(49152U), c[8192], rows0, 128U, rows0, static_cast<uint32_t>(rows0) * 16U, false);
    set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID5);

    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
    DirectFix::CcToUb(StaticViews32::H(32768U), c[16384], rows0, 128U, rows0, 128U, true);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);

    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    MmadParams mm;
    mm.m = rows1;
    mm.n = 128;
    mm.k = 128;
    mm.cmatrixInitVal = true;
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID5);
    Mmad(c[8192], a, b, mm);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    Mmad(c[16384], a[8192], b, mm);
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID3);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
}
// Split Finish: drain ks1 first (before Precondition) and qs1 right after Precondition (zero FIXP jam!)
__aicore__ inline void FinishKs1(const LocalTensor<half>& c, uint16_t rows1 = 64)
{
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID4);
    DirectFix::CcToUb(StaticViews32::H(8192U), c[8192], rows1, 128U, rows1, static_cast<uint32_t>(rows1) * 16U, false);
    set_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID2); // C(8192..16383) free!
}
__aicore__ inline void FinishQs1(const LocalTensor<half>& c, uint16_t rows1 = 64)
{
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID5);
    DirectFix::CcToUb(StaticViews32::H(40960U), c[16384], rows1, 128U, rows1, 128U, true);
    set_flag(PIPE_FIX, PIPE_V, EVENT_ID3); // qs1 ready for VectorComputeDirect<1, 0>!
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID7); // C(16384..24575) free for OutputDirect<1, 2>!
}
} // namespace SharedRawPair

namespace HalfInverse16Nd {
__simd_callee__ inline void Coefficient(Reg::RegTensor<half>& c, Reg::RegTensor<half>& row, uint16_t column,
                                        Reg::RegTensor<uint16_t>& field)
{
    auto m = Reg::CreateMask<half>();
    Reg::RegTensor<uint16_t> position;
    Reg::Adds(position, field, column, m);
    Reg::Gather<half, uint16_t>(c, row, position);
    Reg::Muls(c, c, static_cast<half>(-1.0f), m);
}
__simd_callee__ inline void RowIndex(Reg::RegTensor<uint16_t>& index)
{
    auto m = Reg::CreateMask<half>();
    Reg::RegTensor<uint16_t> lane, matrix, head, block, col, mask;
    Reg::Arange<int16_t>(reinterpret_cast<Reg::RegTensor<int16_t>&>(lane), int16_t(0));
    Reg::ShiftRights(matrix, lane, int16_t(4), m);
    Reg::ShiftRights(head, matrix, int16_t(2), m);
    Reg::ShiftLefts(head, head, int16_t(13), m);
    Reg::Duplicate(mask, uint16_t(3), m);
    Reg::And(block, matrix, mask, m);
    Reg::Muls(block, block, uint16_t(1040), m);
    Reg::Duplicate(mask, uint16_t(15), m);
    Reg::And(col, lane, mask, m);
    Reg::Add(index, head, block, m);
    Reg::Add(index, index, col, m);
}
__simd_callee__ inline void LoadRow(Reg::RegTensor<half>& row, __ubuf__ half* grams, uint16_t which,
                                    Reg::RegTensor<uint16_t>& index)
{
    auto m = Reg::CreateMask<half>();
    Reg::RegTensor<uint16_t> position;
    Reg::Adds(position, index, uint16_t(which * 64), m);
    Reg::Gather<half, half, uint16_t>(row, grams, position, m);
}
template <uint16_t first>
__simd_callee__ inline void Group8(__ubuf__ half* rows, __ubuf__ half* inverse)
{
    auto m = Reg::CreateMask<half>();
    Reg::RegTensor<int16_t> column, fifteen;
    Reg::RegTensor<uint16_t> index;
    Reg::Arange(column, int16_t(0));
    Reg::ShiftRights(index, reinterpret_cast<Reg::RegTensor<uint16_t>&>(column), int16_t(4), m);
    Reg::ShiftLefts(index, index, int16_t(4), m);
    Reg::Duplicate(fifteen, int16_t(15), m);
    Reg::And(column, column, fifteen, m);
    Reg::RegTensor<half> one, zero, c, previous;
    Reg::Duplicate(one, static_cast<half>(1.0f), m);
    Reg::Duplicate(zero, static_cast<half>(0.0f), m);
    Reg::MaskReg keep;
    Reg::RegTensor<half> x0, x1, x2, x3, x4, x5, x6, x7;
    Reg::Compares<int16_t, CMPMODE::EQ>(keep, column, int16_t(first + 0), m);
    Reg::Select(x0, one, zero, keep);
    Reg::Compares<int16_t, CMPMODE::EQ>(keep, column, int16_t(first + 1), m);
    Reg::Select(x1, one, zero, keep);
    Reg::Compares<int16_t, CMPMODE::EQ>(keep, column, int16_t(first + 2), m);
    Reg::Select(x2, one, zero, keep);
    Reg::Compares<int16_t, CMPMODE::EQ>(keep, column, int16_t(first + 3), m);
    Reg::Select(x3, one, zero, keep);
    Reg::Compares<int16_t, CMPMODE::EQ>(keep, column, int16_t(first + 4), m);
    Reg::Select(x4, one, zero, keep);
    Reg::Compares<int16_t, CMPMODE::EQ>(keep, column, int16_t(first + 5), m);
    Reg::Select(x5, one, zero, keep);
    Reg::Compares<int16_t, CMPMODE::EQ>(keep, column, int16_t(first + 6), m);
    Reg::Select(x6, one, zero, keep);
    Reg::Compares<int16_t, CMPMODE::EQ>(keep, column, int16_t(first + 7), m);
    Reg::Select(x7, one, zero, keep);
    Reg::RegTensor<uint16_t> sourceIndex;
    RowIndex(sourceIndex);
    Reg::RegTensor<half> r0, r1, r2, r3, r4, r5, r6, r7;
    LoadRow(r0, rows, uint16_t(first + 0), sourceIndex);
    LoadRow(r1, rows, uint16_t(first + 1), sourceIndex);
    LoadRow(r2, rows, uint16_t(first + 2), sourceIndex);
    LoadRow(r3, rows, uint16_t(first + 3), sourceIndex);
    LoadRow(r4, rows, uint16_t(first + 4), sourceIndex);
    LoadRow(r5, rows, uint16_t(first + 5), sourceIndex);
    LoadRow(r6, rows, uint16_t(first + 6), sourceIndex);
    LoadRow(r7, rows, uint16_t(first + 7), sourceIndex);
    if constexpr (first > 0) {
        for (uint16_t j = 0; j < first; ++j) {
            Reg::LoadAlign(previous, inverse + j * 128);
            Coefficient(c, r0, uint16_t(j), index);
            Reg::MulAddDst(x0, c, previous, m);
            Coefficient(c, r1, uint16_t(j), index);
            Reg::MulAddDst(x1, c, previous, m);
            Coefficient(c, r2, uint16_t(j), index);
            Reg::MulAddDst(x2, c, previous, m);
            Coefficient(c, r3, uint16_t(j), index);
            Reg::MulAddDst(x3, c, previous, m);
            Coefficient(c, r4, uint16_t(j), index);
            Reg::MulAddDst(x4, c, previous, m);
            Coefficient(c, r5, uint16_t(j), index);
            Reg::MulAddDst(x5, c, previous, m);
            Coefficient(c, r6, uint16_t(j), index);
            Reg::MulAddDst(x6, c, previous, m);
            Coefficient(c, r7, uint16_t(j), index);
            Reg::MulAddDst(x7, c, previous, m);
        }
    }
    Coefficient(c, r1, uint16_t(first + 0), index);
    Reg::MulAddDst(x1, c, x0, m);
    Coefficient(c, r2, uint16_t(first + 0), index);
    Reg::MulAddDst(x2, c, x0, m);
    Coefficient(c, r3, uint16_t(first + 0), index);
    Reg::MulAddDst(x3, c, x0, m);
    Coefficient(c, r4, uint16_t(first + 0), index);
    Reg::MulAddDst(x4, c, x0, m);
    Coefficient(c, r5, uint16_t(first + 0), index);
    Reg::MulAddDst(x5, c, x0, m);
    Coefficient(c, r6, uint16_t(first + 0), index);
    Reg::MulAddDst(x6, c, x0, m);
    Coefficient(c, r7, uint16_t(first + 0), index);
    Reg::MulAddDst(x7, c, x0, m);
    Coefficient(c, r2, uint16_t(first + 1), index);
    Reg::MulAddDst(x2, c, x1, m);
    Coefficient(c, r3, uint16_t(first + 1), index);
    Reg::MulAddDst(x3, c, x1, m);
    Coefficient(c, r4, uint16_t(first + 1), index);
    Reg::MulAddDst(x4, c, x1, m);
    Coefficient(c, r5, uint16_t(first + 1), index);
    Reg::MulAddDst(x5, c, x1, m);
    Coefficient(c, r6, uint16_t(first + 1), index);
    Reg::MulAddDst(x6, c, x1, m);
    Coefficient(c, r7, uint16_t(first + 1), index);
    Reg::MulAddDst(x7, c, x1, m);
    Coefficient(c, r3, uint16_t(first + 2), index);
    Reg::MulAddDst(x3, c, x2, m);
    Coefficient(c, r4, uint16_t(first + 2), index);
    Reg::MulAddDst(x4, c, x2, m);
    Coefficient(c, r5, uint16_t(first + 2), index);
    Reg::MulAddDst(x5, c, x2, m);
    Coefficient(c, r6, uint16_t(first + 2), index);
    Reg::MulAddDst(x6, c, x2, m);
    Coefficient(c, r7, uint16_t(first + 2), index);
    Reg::MulAddDst(x7, c, x2, m);
    Coefficient(c, r4, uint16_t(first + 3), index);
    Reg::MulAddDst(x4, c, x3, m);
    Coefficient(c, r5, uint16_t(first + 3), index);
    Reg::MulAddDst(x5, c, x3, m);
    Coefficient(c, r6, uint16_t(first + 3), index);
    Reg::MulAddDst(x6, c, x3, m);
    Coefficient(c, r7, uint16_t(first + 3), index);
    Reg::MulAddDst(x7, c, x3, m);
    Coefficient(c, r5, uint16_t(first + 4), index);
    Reg::MulAddDst(x5, c, x4, m);
    Coefficient(c, r6, uint16_t(first + 4), index);
    Reg::MulAddDst(x6, c, x4, m);
    Coefficient(c, r7, uint16_t(first + 4), index);
    Reg::MulAddDst(x7, c, x4, m);
    Coefficient(c, r6, uint16_t(first + 5), index);
    Reg::MulAddDst(x6, c, x5, m);
    Coefficient(c, r7, uint16_t(first + 5), index);
    Reg::MulAddDst(x7, c, x5, m);
    Coefficient(c, r7, uint16_t(first + 6), index);
    Reg::MulAddDst(x7, c, x6, m);
    Reg::StoreAlign(inverse + (first + 0) * 128, x0, m);
    Reg::StoreAlign(inverse + (first + 1) * 128, x1, m);
    Reg::StoreAlign(inverse + (first + 2) * 128, x2, m);
    Reg::StoreAlign(inverse + (first + 3) * 128, x3, m);
    Reg::StoreAlign(inverse + (first + 4) * 128, x4, m);
    Reg::StoreAlign(inverse + (first + 5) * 128, x5, m);
    Reg::StoreAlign(inverse + (first + 6) * 128, x6, m);
    Reg::StoreAlign(inverse + (first + 7) * 128, x7, m);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}
template <uint16_t first>
__simd_vf__ inline void InvertScope(__ubuf__ half* rows, __ubuf__ half* inverse)
{
    Group8<first>(rows, inverse);
}
} // namespace HalfInverse16Nd

namespace FixedIntermediate {
__simd_vf__ inline void SetScales(__ubuf__ float* sr0, __ubuf__ float* sr1, __ubuf__ float* sd0, __ubuf__ float* sd1)
{
    auto m = Reg::CreateMask<float, Reg::MaskPattern::VL8>();
    Reg::RegTensor<float> x;
    Reg::Duplicate(x, 0x1p-7f, m);
    Reg::StoreAlign(sr0, x, m);
    Reg::StoreAlign(sr1, x, m);
    Reg::StoreAlign(sd0, x, m);
    Reg::StoreAlign(sd1, x, m);
}
} // namespace FixedIntermediate

namespace Nz64Vf {
__simd_vf__ inline void Gather16(__ubuf__ float* b, __ubuf__ float* g, __ubuf__ float* bo, __ubuf__ float* go,
                                 uint16_t head16)
{
    auto m = Reg::CreateMask<float>();
    Reg::RegTensor<uint32_t> idx;
    Reg::RegTensor<float> x;
    Reg::Arange<int32_t>(reinterpret_cast<Reg::RegTensor<int32_t>&>(idx), int32_t(0));
    Reg::ShiftLefts(idx, idx, int16_t(4), m);
    Reg::Adds(idx, idx, uint32_t(head16), m);
    Reg::Gather<float, float, uint32_t>(x, b, idx, m);
    Reg::StoreAlign(bo, x, m);
    Reg::Gather<float, float, uint32_t>(x, g, idx, m);
    Reg::StoreAlign(go, x, m);
}
} // namespace Nz64Vf

namespace ResidentTerminalVf {
__simd_vf__ inline void Blend(__ubuf__ float* out, __ubuf__ half* oldest, __ubuf__ half* product, __ubuf__ float* decay,
                              __ubuf__ float* inverseScale)
{
    auto all = Reg::CreateMask<float>();
    Reg::RegTensor<float> alpha, scale;
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(alpha, decay);
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scale, inverseScale);
    for (uint16_t i = 0; i < 8192; i += 64) {
        Reg::RegTensor<float> carry, delta;
        GdnFusedHalf::LoadHalf(carry, oldest + i, all);
        GdnFusedHalf::LoadHalf(delta, product + i, all);
        Reg::Mul(carry, carry, alpha, all);
        Reg::Add(carry, carry, delta, all);
        Reg::Mul(carry, carry, scale, all);
        Reg::StoreAlign(out + i, carry, all);
    }
}
} // namespace ResidentTerminalVf

namespace FixedStateTailVf {
__simd_vf__ inline void Diagonal(__ubuf__ half* dst, __ubuf__ float* a0, __ubuf__ float* a1)
{
    auto hm = Reg::CreateMask<half>();
    Reg::RegTensor<uint16_t> lane, row, col, mask;
    Reg::RegTensor<half> a, z, x;
    Reg::RegTensor<float> f;
    Reg::MaskReg eq;
    Reg::Arange<int16_t>(reinterpret_cast<Reg::RegTensor<int16_t>&>(lane), int16_t(0));
    Reg::ShiftRights(row, lane, int16_t(4), hm);
    Reg::Duplicate(mask, uint16_t(15), hm);
    Reg::And(col, lane, mask, hm);
    Reg::Duplicate(z, static_cast<half>(0.0f), hm);
    for (uint16_t h = 0; h < 2; ++h) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(f, h == 0 ? a0 : a1);
        NzHalfVf::BroadcastHalf(a, f);
        for (uint16_t part = 0; part < 2; ++part) {
            Reg::RegTensor<uint16_t> r;
            Reg::Adds(r, row, uint16_t(part * 8), hm);
            Reg::Sub(r, r, col, hm);
            Reg::Compares<uint16_t, CMPMODE::EQ>(eq, r, uint16_t(0), hm);
            Reg::Select(x, a, z, eq);
            Reg::StoreAlign(dst + h * 256 + part * 128, x, hm);
        }
    }
}
} // namespace FixedStateTailVf

namespace ResidentState8Vf {
__simd_vf__ inline void Update(__ubuf__ float* state, __ubuf__ half* rank, __ubuf__ half* hi, __ubuf__ float* alpha)
{
    auto m = Reg::CreateMask<float>();
    Reg::RegTensor<float> h, p, a;
    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(a, alpha);
    for (uint16_t i = 0; i < 8192; i += 64) {
        Reg::LoadAlign(h, state + i);
        GdnFusedHalf::LoadHalf(p, rank + i, m);
        Reg::Mul(h, h, a, m);
        Reg::Add(h, h, p, m);
        Reg::StoreAlign(state + i, h, m);
        GdnFusedHalf::StoreHalf(hi + i, h, m);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}
} // namespace ResidentState8Vf

class PrefillNz64Shared32h {
public:
    __aicore__ inline PrefillNz64Shared32h(uint32_t rows, float scaleValue, bool qkRmsNormalized)
        : rows_(rows),
          invCk_(qkRmsNormalized ? gdn_resident_prefill::kInvRootDim : 1.0f),
          invCk2_(qkRmsNormalized ? gdn_resident_prefill::kInvDim : 1.0f),
          qScale_(scaleValue),
          invCq_((qkRmsNormalized ? gdn_resident_prefill::kInvRootDim : 1.0f) * scaleValue),
          weightScale_(0x1p-7f * (qkRmsNormalized ? gdn_resident_prefill::kInvRootDim : 1.0f)),
          rawPending_(false),
          inputPrefetched_(false),
          controlsPrefetched_(false),
          yPending_(false),
          bankBusy_{false, false}
    {}

    __aicore__ inline void Init(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR beta, GM_ADDR g, GM_ADDR rstateIn, GM_ADDR out,
                                GM_ADDR rstateOut)
    {
        const uint64_t qkElems = static_cast<uint64_t>(rows_) * 2048ULL;
        const uint64_t vElems = static_cast<uint64_t>(rows_) * 4096ULL;
        const uint64_t ctlElems = static_cast<uint64_t>(rows_) * 32ULL;
        constexpr uint64_t stateSlotElems = 32ULL * 128ULL * 128ULL;
        qgm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(q), qkElems);
        kgm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(k), qkElems);
        vgm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(v), vElems);
        bgm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(beta), ctlElems);
        ggm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(g), ctlElems);
        sgm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rstateIn), stateSlotElems);
        ygm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(out), vElems);
        fgm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rstateOut), stateSlotElems);
    }

    __aicore__ inline void Run(uint32_t active64, uint32_t liveRows)
    {
        // Set LOOP3_PARA once for all NZ2ND Fixpipe calls -> 0 BAR.F!
        set_loop3_para(1ULL);

        for (uint16_t group = 0U; group < 2U; ++group) {
            const uint16_t kBase = static_cast<uint16_t>(group * 8U);
            rawPending_ = false;
            inputPrefetched_ = false;
            controlsPrefetched_ = false;
            yPending_ = false;
            w1Mte3Busy_ = false;
            bankBusy_[0] = false;
            bankBusy_[1] = false;

            InitializeGroup(kBase);

            for (uint32_t chunk = 0U; chunk < active64; chunk += 64U) {
                const bool terminal = ((chunk + 64U) == active64);
                if (!controlsPrefetched_) {
                    LoadControlCache(chunk);
                }
                controlsPrefetched_ = false;
                if (!inputPrefetched_) {
                    LoadPair2(chunk, kBase, 0U);
                }
                inputPrefetched_ = false;

                for (uint16_t j = 0U; j < 8U; ++j) {
                    const uint16_t slot = static_cast<uint16_t>(j * 2U);
                    const uint16_t kHead = static_cast<uint16_t>(kBase + j);
                    const uint16_t pairIdx = j >> 1U;
                    const uint16_t sub = j & 1U;
                    const uint16_t bank = pairIdx & 1U;

                    if (!rawPending_) {
                        if (sub == 0U) {
                            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
                            if (terminal && (liveRows < active64)) {
                                ZeroTailPair2InL1(bank, liveRows - chunk);
                            }
                        }
                    }
                    if (j == 0U) {
                        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
                    }

                    // On sub == 0 (j = 0, 2, 4, 6), prefetch next 2-kHead batch (512B Q/K + 1024B V bursts!)
                    // into (1 - bank), giving MTE2 TWO full Blocks to hide completely!
                    if (sub == 0U) {
                        if (pairIdx + 1U < 4U) {
                            LoadPair2(chunk, static_cast<uint16_t>(kBase + (pairIdx + 1U) * 2U),
                                      static_cast<uint16_t>(1U - bank));
                        } else if (chunk + 64U < active64) {
                            LoadPair2(chunk + 64U, kBase, 0U);
                            inputPrefetched_ = true;
                        }
                    }

                    Block(chunk, j, slot, kHead, kBase, bank, sub, (j == 3U) && (chunk + 64U < active64), terminal,
                          active64, liveRows);
                }
            }

            RetireY();
            if (w1Mte3Busy_) {
                wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID6);
                w1Mte3Busy_ = false;
            }
            if (bankBusy_[0]) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
                bankBusy_[0] = false;
            }
            if (bankBusy_[1]) {
                wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
                bankBusy_[1] = false;
            }
            PipeSync::Sync<PIPE_MTE3, PIPE_MTE2, EVENT_ID7>();
            PipeSync::Sync<PIPE_MTE1, PIPE_MTE2, EVENT_ID7>();
            PipeSync::Sync<PIPE_V, PIPE_MTE2, EVENT_ID7>();
            PipeSync::Sync<PIPE_FIX, PIPE_MTE1, EVENT_ID7>();
            PipeSync::Sync<PIPE_M, PIPE_MTE1, EVENT_ID7>();
            PipeSync::Sync<PIPE_MTE3, PIPE_S, EVENT_ID7>();
        }
    }

private:
    __aicore__ inline void RetireY()
    {
        if (yPending_) {
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            yPending_ = false;
        }
    }
    __aicore__ inline LocalTensor<half> H(uint32_t n = 0U) { return StaticViews32::H(n); }
    __aicore__ inline LocalTensor<float> F(uint32_t n = 0U) { return StaticViews32::F(n); }
    __aicore__ inline __ubuf__ half* HP(uint32_t n = 0U) { return reinterpret_cast<__ubuf__ half*>(H(n).GetPhyAddr()); }
    __aicore__ inline __ubuf__ float* FP(uint32_t n = 0U)
    {
        return reinterpret_cast<__ubuf__ float*>(F(n).GetPhyAddr());
    }
    __aicore__ inline LocalTensor<float> Ctl(uint16_t n) { return F(30720U + n); }
    __aicore__ inline __ubuf__ float* CP(uint16_t n) { return FP(30720U + n); }
    __aicore__ inline LocalTensor<half> S(uint32_t n = 0U) { return StaticViews32::S(n); }

    __aicore__ inline void Pack(const LocalTensor<half>& dst, const LocalTensor<half>& src, uint16_t rows,
                                uint16_t cols)
    {
        PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID0>();
        Nd2NzParams nd;
        nd.ndNum = 1;
        nd.nValue = rows;
        nd.dValue = cols;
        nd.srcDValue = cols;
        nd.srcNdMatrixStride = 0;
        nd.dstNzC0Stride = rows;
        nd.dstNzNStride = 1;
        nd.dstNzMatrixStride = 0;
        DataCopy(dst, src, nd);
    }

    __aicore__ inline void BuildIdentity128Into(const LocalTensor<half>& dstL1)
    {
        VF_CALL<IdentityVf::BuildIdentity128Nz>(HP(0));
        PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID0>();
        DataCopy(dstL1, H(0), 16384U);
        PipeSync::Sync<PIPE_MTE3, PIPE_MTE1, EVENT_ID0>();
        PipeSync::Sync<PIPE_MTE3, PIPE_V, EVENT_ID0>();
    }

    template <bool IsOdd>
    __aicore__ inline void InitResidual()
    {
        PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID3>();
        DataCopyParams cp{128, 2, 14, 0};
        for (uint16_t nb = 0; nb < 8; ++nb) {
            if constexpr (!IsOdd) {
                DataCopy(StaticViews32::ResEven(static_cast<uint32_t>(nb) * 4096U), H(16384U + nb * 32U), cp);
            } else {
                DataCopy(StaticViews32::ResOdd(static_cast<uint32_t>(nb) * 4096U), H(16384U + nb * 32U), cp);
            }
        }
        PipeSync::Sync<PIPE_MTE3, PIPE_V, EVENT_ID3>();
    }

    __aicore__ inline void InitializeGroup(uint16_t kBase)
    {
        BuildIdentity128Into(StaticViews32::Id128Init());

        Duplicate(Ctl(1936), 1.0f, 8);
        PipeBarrier<PIPE_V>();

        LoadData2DParams ldId;
        ldId.startIndex = 0;
        ldId.repeatTimes = 64;
        ldId.srcStride = 1;
        ldId.dstGap = 0;
        ldId.ifTranspose = false;
        LoadData(StaticViews32::B(0), StaticViews32::Id128Init(), ldId);
        PipeSync::Sync<PIPE_MTE1, PIPE_M, EVENT_ID0>();

        for (uint16_t j = 0U; j < 8U; ++j) {
            const uint16_t kHead = static_cast<uint16_t>(kBase + j);
            const bool isPrecise = (kHead == 8U);
            for (uint16_t h = 0U; h < 2U; ++h) {
                const uint16_t slot = static_cast<uint16_t>(j * 2U + h);
                const uint32_t physHead = 2U * static_cast<uint32_t>(kHead) + h;
                PipeSync::Sync<PIPE_V, PIPE_MTE2, EVENT_ID0>();
                PipeSync::Sync<PIPE_MTE3, PIPE_MTE2, EVENT_ID0>();
                DataCopy(F(8192), sgm_[static_cast<uint64_t>(physHead) * 16384ULL], 16384U);
                PipeSync::Sync<PIPE_MTE2, PIPE_V, EVENT_ID0>();
                Duplicate(Ctl(slot * 16U), 1.0f, 8);
                Duplicate(Ctl(slot * 16U + 8U), 0.0f, 8);
                if (isPrecise) {
                    PipeBarrier<PIPE_V>();
                    VF_CALL<StateTransposeVf::Transpose128x128Fast>(FP(8192), FP(0));
                    PipeBarrier<PIPE_V>();
                    VF_CALL<GdnFusedHalf::Linear<16384, true>>(FP(8192), CP(1936), HP(0));
                    Pack(StaticViews32::States()[static_cast<uint32_t>(slot) * 16384U], H(0), 128U, 128U);
                    if (h == 0U) {
                        InitResidual<false>();
                    } else {
                        InitResidual<true>();
                    }
                    PipeSync::Sync<PIPE_MTE3, PIPE_V, EVENT_ID0>();
                } else {
                    PipeBarrier<PIPE_V>();
                    VF_CALL<GdnFusedHalf::Linear<16384, true>>(FP(8192), CP(1936), HP(0));
                    Pack(S(0U), H(0), 128U, 128U);
                    PipeSync::Sync<PIPE_MTE3, PIPE_MTE1, EVENT_ID0>();
                    PipeSync::Sync<PIPE_M, PIPE_MTE1, EVENT_ID7>();
                    GdnNz64Matrix::AT(StaticViews32::A(0), S(0U), 128U, 128U);
                    PipeSync::Sync<PIPE_FIX, PIPE_M, EVENT_ID0>();
                    PipeSync::Sync<PIPE_MTE1, PIPE_M, EVENT_ID0>();
                    MmadParams mm;
                    mm.m = 128;
                    mm.n = 128;
                    mm.k = 128;
                    mm.cmatrixInitVal = true;
                    Mmad(StaticViews32::C(0), StaticViews32::A(0), StaticViews32::B(0), mm);
                    GdnNz64Matrix::FixL1Nz(StaticViews32::States()[static_cast<uint32_t>(slot) * 16384U],
                                           StaticViews32::C(0), 128U, 128U, 128U);
                    PipeSync::Sync<PIPE_MTE3, PIPE_V, EVENT_ID0>();
                }
            }
        }
        PipeSync::Sync<PIPE_M, PIPE_MTE1, EVENT_ID7>();
        PipeSync::Sync<PIPE_FIX, PIPE_M, EVENT_ID0>();
        PipeSync::Sync<PIPE_FIX, PIPE_MTE1, EVENT_ID0>();
        PipeSync::Sync<PIPE_MTE1, PIPE_MTE2, EVENT_ID7>();
        VF_CALL<FixedIntermediate::SetScales>(CP(1664), CP(1680), CP(1696), CP(1712));
        PipeBarrier<PIPE_V>();
    }

    // Contiguous chunk-64 per-head tiles: [rows/64, 16, 64, 128] (Q/K) & [rows/64, 32, 64, 128] (V).
    // Every head is a 100% contiguous 16 KiB linear burst (dValue == srcDValue == 128, zero row-stride gaps!).
    __aicore__ inline void LoadPair2(uint32_t chunkStart, uint16_t kHeadEven, uint16_t bank)
    {
        if (bankBusy_[bank]) {
            PipeSync::WaitMte1Mte2Bank(bank);
            bankBusy_[bank] = false;
        }
        constexpr uint64_t kHeadTile = 64ULL * 128ULL; // 8192 halfs = 16 KiB
        const uint64_t chunkIdx = static_cast<uint64_t>(chunkStart) >> 6U;
        Nd2NzParams nd;
        nd.ndNum = 1;
        nd.nValue = 64;
        nd.dValue = 128;
        nd.srcDValue = 128;
        nd.srcNdMatrixStride = 0;
        nd.dstNzC0Stride = 64;
        nd.dstNzNStride = 1;
        nd.dstNzMatrixStride = 0;

        const uint64_t qkSrc = (chunkIdx * 16ULL + static_cast<uint64_t>(kHeadEven)) * kHeadTile;
        const uint32_t qkDst = static_cast<uint32_t>(bank) * 16384U;
        DataCopy(StaticViews32::Query()[qkDst], qgm_[qkSrc], nd);
        DataCopy(StaticViews32::Query()[qkDst + 8192U], qgm_[qkSrc + kHeadTile], nd);
        DataCopy(StaticViews32::Key()[qkDst], kgm_[qkSrc], nd);
        DataCopy(StaticViews32::Key()[qkDst + 8192U], kgm_[qkSrc + kHeadTile], nd);

        const uint64_t vSrc = (chunkIdx * 32ULL + static_cast<uint64_t>(2U * kHeadEven)) * kHeadTile;
        const uint32_t vDst = static_cast<uint32_t>(bank) * 32768U;
        DataCopy(StaticViews32::Value()[vDst], vgm_[vSrc], nd);
        DataCopy(StaticViews32::Value()[vDst + 8192U], vgm_[vSrc + kHeadTile], nd);
        DataCopy(StaticViews32::Value()[vDst + 16384U], vgm_[vSrc + 2ULL * kHeadTile], nd);
        DataCopy(StaticViews32::Value()[vDst + 24576U], vgm_[vSrc + 3ULL * kHeadTile], nd);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    }

    __aicore__ inline void LoadControlCache(uint32_t chunkStart)
    {
        PipeSync::Sync<PIPE_MTE1, PIPE_MTE2, EVENT_ID7>();
        const uint64_t ctlOff = static_cast<uint64_t>(chunkStart) * 32ULL;
        DataCopy(StaticViews32::Beta(), bgm_[ctlOff], 2048U);
        DataCopy(StaticViews32::Gate(), ggm_[ctlOff], 2048U);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    }

    __aicore__ inline void Controls(uint16_t j, uint16_t kBase, uint32_t chunkStart, uint32_t liveRows)
    {
        if (j == 0U) {
            PipeSync::Sync<PIPE_V, PIPE_MTE1, EVENT_ID0>();
            const uint32_t off = static_cast<uint32_t>(kBase) * 2U;
            DataCopyParams cpBeta{64U, 1U, 1U, 0U};
            DataCopyParams cpGate{64U, 2U, 2U, 0U};
            DataCopy(H(0), StaticViews32::Beta()[off], cpBeta);
            DataCopy(F(2048), StaticViews32::Gate()[off], cpGate);
            PipeSync::Sync<PIPE_MTE1, PIPE_V, EVENT_ID0>();
            Cast(F(4096), H(0), RoundMode::CAST_NONE, 1024U);
            const uint32_t validInChunk = (liveRows > chunkStart) ?
                                              (((liveRows - chunkStart) < 64U) ? (liveRows - chunkStart) : 64U) :
                                              0U;
            if (validInChunk < 64U) {
                PipeBarrier<PIPE_V>();
                const uint32_t padElems = (64U - validInChunk) * 16U;
                Duplicate(F(4096U + validInChunk * 16U), 0.0f, padElems);
                Duplicate(F(2048U + validInChunk * 16U), 0.0f, padElems);
                PipeBarrier<PIPE_V>();
            }
            Exp(F(2048), F(2048), 1024U);
            PipeBarrier<PIPE_V>();
            VF_CALL<Nz64Vf::Gather16>(FP(4096), FP(2048), CP(256), CP(384), 0U);
            VF_CALL<Nz64Vf::Gather16>(FP(4096), FP(2048), CP(320), CP(448), 1U);
            for (uint16_t p = 1U; p < 8U; ++p) {
                const uint16_t dstOff = static_cast<uint16_t>(26624U + (p - 1U) * 256U);
                VF_CALL<Nz64Vf::Gather16>(FP(4096), FP(2048), FP(dstOff), FP(dstOff + 128U),
                                          static_cast<uint16_t>(2U * p));
                VF_CALL<Nz64Vf::Gather16>(FP(4096), FP(2048), FP(dstOff + 64U), FP(dstOff + 192U),
                                          static_cast<uint16_t>(2U * p + 1U));
            }
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID6); // F(2048..5119) done -> H(8192..16383) safe for gShared!
            PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID0>();
            DataCopy(StaticViews32::CtlCache(), F(26624), 1792U);
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
            set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID7); // F(26624..28415) done -> H(49152..57343) safe for ks0!
        } else {
            if (j == 1U) {
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID7);
            }
            PipeSync::Sync<PIPE_V, PIPE_MTE1, EVENT_ID0>();
            DataCopy(Ctl(256), StaticViews32::CtlCache()[static_cast<uint32_t>(j - 1U) * 256U], 256U);
            PipeSync::Sync<PIPE_MTE1, PIPE_V, EVENT_ID0>();
        }
    }

    __aicore__ inline void ZeroTailPair2InL1(uint16_t bank, uint32_t validInChunk)
    {
        const uint32_t padRows = 64U - validInChunk;
        const uint32_t padElems = padRows * 16U;
        PipeSync::Sync<PIPE_MTE2, PIPE_MTE3, EVENT_ID5>();
        PipeSync::Sync<PIPE_MTE3, PIPE_V, EVENT_ID5>();
        Duplicate(H(0), static_cast<half>(0.0f), padElems);
        PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID5>();
        auto qDst = StaticViews32::Query()[static_cast<uint32_t>(bank) * 16384U];
        auto kDst = StaticViews32::Key()[static_cast<uint32_t>(bank) * 16384U];
        auto vDst = StaticViews32::Value()[static_cast<uint32_t>(bank) * 32768U];
        for (uint32_t c = 0U; c < 16U; ++c) {
            const uint32_t dstOff = c * 1024U + validInChunk * 16U;
            DataCopy(qDst[dstOff], H(0), padElems);
            DataCopy(kDst[dstOff], H(0), padElems);
        }
        for (uint32_t c = 0U; c < 32U; ++c) {
            const uint32_t dstOff = c * 1024U + validInChunk * 16U;
            DataCopy(vDst[dstOff], H(0), padElems);
        }
        PipeSync::Sync<PIPE_MTE3, PIPE_MTE1, EVENT_ID5>();
        PipeSync::Sync<PIPE_MTE3, PIPE_V, EVENT_ID5>();
    }

    template <bool fromAppend>
    __aicore__ inline void RawPair(uint16_t slot, uint16_t bank, uint16_t sub)
    {
        auto key = StaticViews32::Key()[static_cast<uint32_t>(bank) * 16384U + static_cast<uint32_t>(sub) * 8192U];
        auto query = StaticViews32::Query()[static_cast<uint32_t>(bank) * 16384U + static_cast<uint32_t>(sub) * 8192U];
        SharedRawPair::Start<fromAppend>(StaticViews32::A(), StaticViews32::B(), StaticViews32::C(), key, query,
                                         StaticViews32::States()[static_cast<uint32_t>(slot) * 16384U], 64U);
    }

    // Overlapped Direct CcToUb(gShared, ks0, qs0) + SharedRawPair::Advance + Coeff(0, 1) || MTE3 Pack + InvertScope!
    __aicore__ inline void GramsAndInvert(uint16_t j, uint16_t slot, uint16_t bank, uint16_t sub)
    {
        if (!rawPending_) {
            RawPair<false>(slot, bank, sub);
        }
        // Direct L0C -> UB for K@K^T and Q@K^T into H(8192..16383) (ZERO L1 hop, ZERO duplicate copy!)
        wait_flag(PIPE_M, PIPE_FIX, EVENT_ID3);
        if (j == 0U) {
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
        } else {
            // Ensure previous block's WeightLoad<1>/WeightComputeStore<1> finished using H(8192..16383)!
            PipeSync::Sync<PIPE_V, PIPE_FIX, EVENT_ID6>();
        }
        if (w1Mte3Busy_) {
            wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID6);
            w1Mte3Busy_ = false;
        }
        DirectFix::CcToUb(H(8192U), StaticViews32::C(0U), 64U, 64U, 64U, 64U, true);
        DirectFix::CcToUb(H(12288U), StaticViews32::C(4096U), 64U, 64U, 64U, 64U, true);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        set_flag(PIPE_FIX, PIPE_M, EVENT_ID7); // C(0..8191) free for Precondition/First/Cross/OutputDirect<0,0..1>!

        if (j == 0U) {
            wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID7); // CtlCache MTE3 done -> H(49152) safe for ks0!
        }
        // Direct L0C -> UB for ks0 (H(49152)) & qs0 (H(32768)) + advance Cube to S_odd projection!
        SharedRawPair::Advance(StaticViews32::A(), StaticViews32::B(), StaticViews32::C(),
                               StaticViews32::States()[static_cast<uint32_t>(slot + 1U) * 16384U], 64U, 64U);

        // V6: Preload BOTH v0 (H(16384)) & v1 (H(24576)) in ONE 32 KiB MTE1 DataCopy into idle Y buffer
        // right after previous block's OutputExport finishes (~t=1043), 100% hidden during Coeff + InvertScope!
        // Note: ONLY wait MTE3->MTE1 here (NOT MTE3->V!) so Coeff(0) on PIPE_V starts immediately at t=213!
        if (yPending_) {
            wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID4);
        }
        DataCopy(H(16384U),
                 StaticViews32::Value()[static_cast<uint32_t>(bank) * 32768U + static_cast<uint32_t>(sub) * 16384U],
                 16384U);
        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID0);

        Nd2NzParams nd;
        nd.ndNum = 1;
        nd.nValue = 64;
        nd.dValue = 64;
        nd.srcDValue = 64;
        nd.srcNdMatrixStride = 0;
        nd.dstNzC0Stride = 64;
        nd.dstNzNStride = 1;
        nd.dstNzMatrixStride = 0;

        // Coeff(0): read H(8192)/H(12288) -> write H(0)/H(4096), then IMMEDIATELY stream H(0)/H(4096) -> S(0)
        // on MTE3 IN PARALLEL with Coeff(1)!
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        VF_CALL<FloatDecayHalfWeights::Coeff>(HP(8192), HP(12288), HP(0), HP(4096), CP(256), CP(384), CP(512), CP(1536),
                                              invCk2_, qScale_);
        PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID2>();
        DataCopy(S(0U), H(0U), nd);
        DataCopy(S(4096U), H(4096U), nd);

        // Coeff(1): read H(8192)/H(12288) -> write H(8192)/H(12288) in-place, then IMMEDIATELY stream -> S(8192)
        // on MTE3 IN PARALLEL with InvertScope!
        VF_CALL<FloatDecayHalfWeights::Coeff>(HP(8192), HP(12288), HP(8192), HP(12288), CP(320), CP(448), CP(1024),
                                              CP(1600), invCk2_, qScale_);
        PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID3>();
        DataCopy(S(8192U), H(8192U), nd);
        DataCopy(S(12288U), H(12288U), nd);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2); // H(8192..16383) MTE3 done -> early FinishKs1!

        // InvertScope reads H(0..16383) (read-only, zero hazard with MTE3!) -> writes inverse to H(57344)!
        VF_CALL<HalfInverse16Nd::InvertScope<0>>(HP(0), HP(57344));
        VF_CALL<HalfInverse16Nd::InvertScope<8>>(HP(0), HP(57344));
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID2); // H(0..16383) V read done -> safe for FinishKs1 & corrUb!
        PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID4>();
        Nd2NzParams pi;
        pi.ndNum = 1;
        pi.nValue = 16;
        pi.dValue = 128;
        pi.srcDValue = 128;
        pi.srcNdMatrixStride = 0;
        pi.dstNzC0Stride = 16;
        pi.dstNzNStride = 1;
        pi.dstNzMatrixStride = 0;
        DataCopy(S(StaticViews32::kSInv), H(57344U), pi);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID2); // S(0..16383) & S(kSInv) ready for Precondition!
        rawPending_ = false;
    }

    __aicore__ inline void OutputExportSlice(uint32_t chunkStart, uint16_t kHead, uint16_t rowStart, uint16_t rowCount,
                                             bool isFinal)
    {
        PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID6>();
        const DataCopyParams outP{rowCount, 16U, 0U, 240U};
        const uint64_t rowOff = static_cast<uint64_t>(chunkStart + rowStart) * 4096ULL;
        const uint64_t colOff = static_cast<uint64_t>(2U * kHead) * 128ULL;
        DataCopy(ygm_[rowOff + colOff], H(16384U + static_cast<uint32_t>(rowStart) * 256U), outP);
        if (isFinal) {
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID4); // H(16384..32767) free for next block's v0/v1 MTE1 load!
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            yPending_ = true;
        }
    }

    template <uint16_t h, uint16_t startRow, uint16_t endRow>
    __aicore__ inline void WeightLoadSlice()
    {
        constexpr uint32_t hOff = (h == 0U) ? 49152U : 8192U;
        constexpr uint32_t sSrc = (h == 0U) ? StaticViews32::kSD0 : StaticViews32::kSD1;
        constexpr uint16_t lenBlocks = endRow - startRow;
        constexpr uint16_t strideBlocks = 64U - lenBlocks;
        constexpr uint32_t elemOff = static_cast<uint32_t>(startRow) * 16U;
        const DataCopyParams cp{8U, lenBlocks, strideBlocks, strideBlocks};
        DataCopy(H(hOff + elemOff), S(sSrc + elemOff), cp);
        if constexpr (startRow == 0U) {
            PipeSync::SetH<PIPE_MTE1, PIPE_V, h, EVENT_ID0, EVENT_ID1>();
        } else {
            PipeSync::SetH<PIPE_MTE1, PIPE_V, h, EVENT_ID4, EVENT_ID5>();
        }
    }

    template <uint16_t h, uint16_t startRow, uint16_t endRow>
    __aicore__ inline void WeightComputeStoreSlice(bool signalMte1)
    {
        constexpr uint32_t hOff = (h == 0U) ? 49152U : 8192U;
        constexpr uint32_t sDst = (h == 0U) ? StaticViews32::kSWeight0 : StaticViews32::kSWeight1;
        constexpr uint16_t lenBlocks = endRow - startRow;
        constexpr uint16_t strideBlocks = 64U - lenBlocks;
        constexpr uint32_t elemOff = static_cast<uint32_t>(startRow) * 16U;
        if constexpr (startRow == 0U) {
            PipeSync::WaitH<PIPE_MTE1, PIPE_V, h, EVENT_ID0, EVENT_ID1>();
        } else {
            PipeSync::WaitH<PIPE_MTE1, PIPE_V, h, EVENT_ID4, EVENT_ID5>();
        }
        VF_CALL<LegacyRank::WeightSlice<startRow, endRow>>(HP(hOff), CP(1536U + h * 64U), HP(hOff), weightScale_);
        PipeSync::SyncH<PIPE_V, PIPE_MTE3, h, EVENT_ID0, EVENT_ID1>();
        const DataCopyParams cp{8U, lenBlocks, strideBlocks, strideBlocks};
        DataCopy(S(sDst + elemOff), H(hOff + elemOff), cp);
        if (signalMte1) {
            PipeSync::SetH<PIPE_MTE3, PIPE_MTE1, h, EVENT_ID0, EVENT_ID1>();
        }
    }

    template <uint16_t h>
    __aicore__ inline void StateProduct()
    {
        constexpr uint16_t kk = 64;
        constexpr uint32_t sSrc = (h == 0U) ? StaticViews32::kSWeight0 : StaticViews32::kSWeight1;
        PipeSync::WaitH<PIPE_M, PIPE_MTE1, h, EVENT_ID3, EVENT_ID4>();
        PipeSync::WaitH<PIPE_MTE3, PIPE_MTE1, h, EVENT_ID0, EVENT_ID1>();
        GdnNz64Matrix::AT(StaticViews32::A()[h * 8192U], S(sSrc), 128U, kk);
        PipeSync::WaitH<PIPE_FIX, PIPE_M, h, EVENT_ID0, EVENT_ID1>();
        PipeSync::SyncH<PIPE_MTE1, PIPE_M, h, EVENT_ID0, EVENT_ID1>();
        MmadParams mm;
        mm.m = 128;
        mm.n = 128;
        mm.k = kk;
        mm.cmatrixInitVal = true;
        mm.unitFlag = 2;
        Mmad(StaticViews32::C()[h * 16384U], StaticViews32::A()[h * 8192U], StaticViews32::B()[16384U], mm);
        PipeSync::SetH<PIPE_M, PIPE_MTE1, h, EVENT_ID3, EVENT_ID4>();
    }

    template <uint16_t h, uint16_t nb>
    __aicore__ inline void AppendFast(uint16_t slot)
    {
        constexpr uint32_t aOff = (nb == 0U) ? (h * 8192U) : (16384U + h * 8192U);
        if constexpr (nb == 0U) {
            PipeSync::WaitH<PIPE_M, PIPE_MTE1, h, EVENT_ID3, EVENT_ID4>();
        }
        LoadData2DParams ld;
        ld.startIndex = 0;
        ld.srcStride = 1;
        ld.dstGap = 0;
        ld.ifTranspose = false;
        ld.repeatTimes = 32;
        LoadData(StaticViews32::A()[aOff],
                 StaticViews32::States()[static_cast<uint32_t>(slot + h) * 16384U + nb * 2048U], ld);
        if constexpr (nb == 0U) {
            ld.repeatTimes = 1;
            LoadData(StaticViews32::B()[h * 12288U], S(StaticViews32::kSDiag + h * 256U), ld);
        }
        if constexpr (nb == 0U) {
            PipeSync::SyncH<PIPE_MTE1, PIPE_M, h, EVENT_ID0, EVENT_ID1>();
        } else {
            PipeSync::SyncH<PIPE_MTE1, PIPE_M, h, EVENT_ID2, EVENT_ID3>();
        }
        MmadParams mm;
        mm.m = 512;
        mm.n = 16;
        mm.k = 16;
        mm.cmatrixInitVal = false;
        mm.unitFlag = 3;
        Mmad(StaticViews32::C()[h * 16384U + nb * 2048U], StaticViews32::A()[aOff], StaticViews32::B()[h * 12288U], mm);
        if constexpr (nb == 4U) {
            PipeSync::SetH<PIPE_M, PIPE_MTE1, h, EVENT_ID3, EVENT_ID4>();
        }
    }

    template <uint16_t h>
    __aicore__ inline void StartFix(uint16_t slot)
    {
        DirectFix::CcToL1(StaticViews32::States()[static_cast<uint32_t>(slot + h) * 16384U],
                          StaticViews32::C()[h * 16384U], 128U, 128U, 128U, 2048U, false, 3U);
        PipeSync::SetH<PIPE_FIX, PIPE_M, h, EVENT_ID0, EVENT_ID1>();
        PipeSync::SetH<PIPE_FIX, PIPE_MTE1, h, EVENT_ID0, EVENT_ID1>();
    }

    // Direct L0C -> UB Precise update (ZERO L1 delta scratch!)
    template <uint16_t h>
    __aicore__ inline void Precise(uint16_t slot, uint16_t kHead, bool terminal)
    {
        PipeSync::SyncH<PIPE_M, PIPE_FIX, h, EVENT_ID0, EVENT_ID1>();
        PipeSync::Sync<PIPE_V, PIPE_FIX, EVENT_ID3>();
        PipeSync::Sync<PIPE_MTE3, PIPE_FIX, EVENT_ID3>();
        DirectFix::CcToUb(H(0U), StaticViews32::C()[h * 16384U], 128U, 128U, 128U, 2048U, false, 0U);
        PipeSync::SetH<PIPE_FIX, PIPE_M, h, EVENT_ID0, EVENT_ID1>();
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID3);

        for (uint16_t part = 0U; part < 2U; ++part) {
            if (part != 0U) {
                wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
            }
            if constexpr (h == 0U) {
                DataCopy(H(32768U), StaticViews32::ResEven(static_cast<uint32_t>(part) * 16384U), 16384U);
            } else {
                DataCopy(H(32768U), StaticViews32::ResOdd(static_cast<uint32_t>(part) * 16384U), 16384U);
            }
            PipeSync::Sync<PIPE_MTE1, PIPE_V, EVENT_ID3>();
            VF_CALL<ResidentState8Vf::Update>(FP(16384U), HP(part * 8192U), HP(49152U), CP(1016U + h * 512U));
            PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID3>();
            if constexpr (h == 0U) {
                DataCopy(StaticViews32::ResEven(static_cast<uint32_t>(part) * 16384U), H(32768U), 16384U);
            } else {
                DataCopy(StaticViews32::ResOdd(static_cast<uint32_t>(part) * 16384U), H(32768U), 16384U);
            }
            DataCopy(StaticViews32::States()[static_cast<uint32_t>(slot + h) * 16384U + part * 8192U], H(49152U),
                     8192U);
            set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);
        }
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID3);

        if (terminal) {
            PipeSync::Sync<PIPE_V, PIPE_MTE1, EVENT_ID3>();
            DataCopyParams cp{128, 2, 0, 14};
            for (uint16_t nb = 0U; nb < 8U; ++nb) {
                if constexpr (h == 0U) {
                    DataCopy(H(16384U + nb * 32U), StaticViews32::ResEven(static_cast<uint32_t>(nb) * 4096U), cp);
                } else {
                    DataCopy(H(16384U + nb * 32U), StaticViews32::ResOdd(static_cast<uint32_t>(nb) * 4096U), cp);
                }
            }
            PipeSync::Sync<PIPE_MTE1, PIPE_V, EVENT_ID3>();
            VF_CALL<StateTransposeVf::Transpose128x128Fast>(FP(8192U), FP(0U));
            PipeBarrier<PIPE_V>();
            PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID3>();
            const uint32_t physHead = 2U * static_cast<uint32_t>(kHead) + h;
            DataCopy(fgm_[static_cast<uint64_t>(physHead) * 16384ULL], F(8192U), 16384U);
            PipeSync::Sync<PIPE_MTE3, PIPE_V, EVENT_ID3>();
            PipeSync::Sync<PIPE_MTE3, PIPE_MTE1, EVENT_ID3>();
        }
    }

    // Fast Terminal export: direct CcToUb for BOTH S_old^T -> H(0) and delta^T -> H(16384), ZERO BAR.F!
    template <uint16_t h>
    __aicore__ inline void Terminal(uint16_t slot, uint16_t kHead)
    {
        const uint32_t physHead = 2U * static_cast<uint32_t>(kHead) + h;

        PipeSync::Sync<PIPE_MTE1, PIPE_FIX, EVENT_ID5>();
        PipeSync::SyncH<PIPE_M, PIPE_FIX, h, EVENT_ID0, EVENT_ID1>();
        DirectFix::CcToL1(S(0U), StaticViews32::C()[h * 16384U], 128U, 128U, 128U, 2048U, false, 0U);
        PipeSync::SetH<PIPE_FIX, PIPE_M, h, EVENT_ID0, EVENT_ID1>();
        PipeSync::SetH<PIPE_FIX, PIPE_MTE1, h, EVENT_ID0, EVENT_ID1>();
        PipeSync::WaitH<PIPE_FIX, PIPE_MTE1, h, EVENT_ID0, EVENT_ID1>();

        PipeSync::WaitH<PIPE_M, PIPE_MTE1, h, EVENT_ID3, EVENT_ID4>();
        LoadData2DParams ldId;
        ldId.startIndex = 0;
        ldId.repeatTimes = 64;
        ldId.srcStride = 1;
        ldId.dstGap = 0;
        ldId.ifTranspose = false;
        LoadData(StaticViews32::B(0), StaticViews32::Id128Term(), ldId);
        GdnNz64Matrix::AT(StaticViews32::A(16384U), StaticViews32::States()[static_cast<uint32_t>(slot + h) * 16384U],
                          128U, 128U);
        PipeSync::WaitH<PIPE_FIX, PIPE_M, h, EVENT_ID0, EVENT_ID1>();
        PipeSync::SyncH<PIPE_MTE1, PIPE_M, h, EVENT_ID0, EVENT_ID1>();
        MmadParams mm;
        mm.m = 128;
        mm.n = 128;
        mm.k = 128;
        mm.cmatrixInitVal = true;
        Mmad(StaticViews32::C(h * 16384U), StaticViews32::A(16384U), StaticViews32::B(0), mm);
        PipeSync::SetH<PIPE_M, PIPE_MTE1, h, EVENT_ID3, EVENT_ID4>();
        PipeSync::SyncH<PIPE_M, PIPE_FIX, h, EVENT_ID0, EVENT_ID1>();
        PipeSync::Sync<PIPE_V, PIPE_FIX, EVENT_ID5>();
        DirectFix::CcToUb(H(0U), StaticViews32::C(h * 16384U), 128U, 128U, 128U, 128U, true, 0U);
        PipeSync::SetH<PIPE_FIX, PIPE_M, h, EVENT_ID0, EVENT_ID1>();

        PipeSync::WaitH<PIPE_M, PIPE_MTE1, h, EVENT_ID3, EVENT_ID4>();
        GdnNz64Matrix::AT(StaticViews32::A(16384U), S(0U), 128U, 128U);
        PipeSync::WaitH<PIPE_FIX, PIPE_M, h, EVENT_ID0, EVENT_ID1>();
        PipeSync::SyncH<PIPE_MTE1, PIPE_M, h, EVENT_ID0, EVENT_ID1>();
        Mmad(StaticViews32::C(h * 16384U), StaticViews32::A(16384U), StaticViews32::B(0), mm);
        PipeSync::SetH<PIPE_M, PIPE_MTE1, h, EVENT_ID3, EVENT_ID4>();
        PipeSync::SyncH<PIPE_M, PIPE_FIX, h, EVENT_ID0, EVENT_ID1>();
        DirectFix::CcToUb(H(16384U), StaticViews32::C(h * 16384U), 128U, 128U, 128U, 128U, true, 0U);
        PipeSync::SetH<PIPE_FIX, PIPE_M, h, EVENT_ID0, EVENT_ID1>();
        PipeSync::Sync<PIPE_FIX, PIPE_V, EVENT_ID5>();

        for (uint16_t part = 0U; part < 2U; ++part) {
            VF_CALL<ResidentTerminalVf::Blend>(FP(16384U), HP(part * 8192U), HP(16384U + part * 8192U),
                                               CP(1016U + h * 512U), CP((slot + h) * 16U));
            PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID5>();
            DataCopy(fgm_[static_cast<uint64_t>(physHead) * 16384ULL + static_cast<uint64_t>(part) * 8192ULL],
                     F(16384U), 8192U);
            PipeSync::Sync<PIPE_MTE3, PIPE_V, EVENT_ID5>();
        }
        PipeSync::Sync<PIPE_V, PIPE_MTE1, EVENT_ID5>(); // H(16384..32767) V read done -> safe for next block's v0/v1!
    }

    __aicore__ inline void NormalizedStateFinish(uint16_t slot, uint16_t kHead, bool terminal)
    {
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        const bool isPrecise = (kHead == 8U);
        if (terminal) {
            RetireY();
            if (isPrecise) {
                Precise<0>(slot, kHead, true);
                Precise<1>(slot, kHead, true);
            } else {
                // Rebuild Id128 into S(kSRhs0..kSRhs1) (32 KiB, 100% free in Terminal!).
                PipeSync::Sync<PIPE_MTE3, PIPE_V, EVENT_ID5>();
                BuildIdentity128Into(StaticViews32::Id128Term());
                Terminal<0>(slot, kHead);
                Terminal<1>(slot, kHead);
            }
            return;
        }
        if (isPrecise) {
            // Finish the vector read of qs before Precise reuses its UB storage.
            PipeSync::Sync<PIPE_V, PIPE_MTE1, EVENT_ID3>();
            Precise<0>(slot, kHead, false);
            Precise<1>(slot, kHead, false);
            return;
        }
        StartFix<0>(slot);
        StartFix<1>(slot);
        // Run h=0 (nb=0,4) back-to-back in disjoint L0A halves so StartFix<0> finishes ~13 cyc after Append<1>(4)!
        AppendFast<0, 0U>(slot);
        AppendFast<0, 4U>(slot);
        AppendFast<1, 0U>(slot);
        AppendFast<1, 4U>(slot);
    }

    template <uint16_t h>
    __aicore__ inline void CloseCompute()
    {
        PipeSync::WaitH<PIPE_M, PIPE_MTE1, h, EVENT_ID3, EVENT_ID4>();
        PipeSync::WaitH<PIPE_FIX, PIPE_M, h, EVENT_ID0, EVENT_ID1>();
    }

    __aicore__ inline void Block(uint32_t chunkStart, uint16_t j, uint16_t slot, uint16_t kHead, uint16_t kBase,
                                 uint16_t bank, uint16_t sub, bool nextControlCache, bool terminal, uint32_t active64,
                                 uint32_t liveRows)
    {
        Controls(j, kBase, chunkStart, liveRows);
        if (nextControlCache) {
            LoadControlCache(chunkStart + 64U);
            controlsPrefetched_ = true;
        }
        GramsAndInvert(j, slot, bank, sub);

        // Drain ks1 -> H(8192) early (before Precondition), defer qs1 -> H(40960) until after Precondition!
        wait_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID2);
        SharedRawPair::FinishKs1(StaticViews32::C(), 64U);

        // Launch ALL 6 Preconditions IMMEDIATELY when S(kSInv) lands (ZERO v0 MTE1 stall, ZERO ks1/qs1 FIX->M stall!)
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID2);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7); // C(0..8191) free since GramsAndInvert!
        CausalOutputStream32::Precondition<0>(16U, false);
        CausalOutputStream32::Precondition<1>(16U, false);
        CausalOutputStream32::Precondition<0>(32U, false);
        CausalOutputStream32::Precondition<1>(32U, false);
        CausalOutputStream32::Precondition<0>(48U, true);
        CausalOutputStream32::Precondition<1>(48U, true);

        // Drain qs1 -> H(40960) on FIXP in parallel with CacheCoefficients + First<0> (ZERO Precondition stall!)
        SharedRawPair::FinishQs1(StaticViews32::C(), 64U);

        // V6: PrepareRhs<0> & PrepareRhs<1> BOTH start immediately after InvertScope because v0 (H(16384))
        // and v1 (H(24576)) were preloaded back at t=1043! Eliminates 412-cyc First<0> & 252-cyc First<1> stalls!
        if (yPending_) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
            yPending_ = false;
        }
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);  // ks0 in H(49152) (ready since t=705!)
        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID0); // v0 (H(16384)) & v1 (H(24576)) (ready since t=1560!)
        VF_CALL<HomogeneousEpilogues::Rhs>(HP(49152U), HP(16384U), CP(256U), CP(512U), CP(slot * 16U), invCk_);
        PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID0>();
        DataCopy(S(StaticViews32::kSRhs0), H(16384U), 8192U);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID0);

        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID2); // ks1 in H(8192) (ready since t=2320!)
        VF_CALL<HomogeneousEpilogues::Rhs>(HP(8192U), HP(24576U), CP(320U), CP(1024U), CP((slot + 1U) * 16U), invCk_);
        PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID1>();
        DataCopy(S(StaticViews32::kSRhs1), H(24576U), 8192U);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID1);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6); // H(16384..32767) MTE3 done -> safe for Y (VectorComputeDirect)!

        // Wait final Precondition FIX_MTE1, cache qk0/qk1, start First<0>! (ZERO v1 MTE1 contention!)
        wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1);
        CausalOutputStream32::CacheCoefficients();
        CausalOutputStream32::First<0>();

        // part = 0:
        CausalOutputStream32::Project<0>(16U);
        CausalOutputStream32::OutputDirect<0, 0>();
        CausalOutputStream32::Cross<0>(16U);
        CausalOutputStream32::First<1>();
        CausalOutputStream32::Project<1>(16U);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2); // C(8192..16383) free from FinishKs1!
        CausalOutputStream32::OutputDirect<1, 0>();
        CausalOutputStream32::Cross<1>(16U);

        // Run VectorComputeDirect<*, 0> + OutputExportSlice(0, 16) RIGHT HERE (~180 cyc earlier -> zero Weight<0> MTE3
        // collision!)
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        CausalOutputStream32::VectorComputeDirect<0, 0>(invCq_);
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID3); // qs1 ready from FinishQs1!
        CausalOutputStream32::VectorComputeDirect<1, 0>(invCq_);
        OutputExportSlice(chunkStart, kHead, 0U, 16U, false);

        // part = 1:
        CausalOutputStream32::Project<0>(32U);
        CausalOutputStream32::Project<1>(32U);
        CausalOutputStream32::OutputDirect<0, 1>();
        CausalOutputStream32::OutputDirect<1, 1>();
        CausalOutputStream32::Cross<0>(32U);
        CausalOutputStream32::Cross<1>(32U);

        // part = 2: preload ONLY Weight<0>[0..47] (Weight<1> deferred past Cross(48) -> eliminates 158-cyc Cube gap!)
        CausalOutputStream32::Project<0>(48U);
        CausalOutputStream32::Project<1>(48U);
        CausalOutputStream32::OutputDirect<0, 2>();
        WeightLoadSlice<0, 0U, 48U>();
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID7); // C(16384..24575) free from FinishQs1!
        CausalOutputStream32::OutputDirect<1, 2>();
        CausalOutputStream32::VectorComputeDirect<0, 1>(invCq_);
        CausalOutputStream32::VectorComputeDirect<1, 1>(invCq_);
        CausalOutputStream32::Cross<0>(48U);
        CausalOutputStream32::Cross<1>(48U);

        wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID2); // S(0..16383) free for Weight!
        WeightComputeStoreSlice<0, 0U, 48U>(false);

        // part = 3:
        CausalOutputStream32::OutputDirect<0, 3>();
        WeightLoadSlice<0, 48U, 64U>();
        CausalOutputStream32::OutputDirect<1, 3>();
        CausalOutputStream32::RetireOutputOperands();

        // Hoist B[16384] <- Key + WeightLoadSlice<1, 0..32> DURING Weight<0, 48..64> VEC+MTE3!
        GdnNz64Matrix::B(
            StaticViews32::B()[16384U],
            StaticViews32::Key()[static_cast<uint32_t>(bank) * 16384U + static_cast<uint32_t>(sub) * 8192U], 128U, 64U,
            64U);
        if (sub == 1U) {
            PipeSync::SetMte1Mte2Bank(bank);
            bankBusy_[bank] = true;
        }
        WeightLoadSlice<1, 0U, 32U>();

        // Finish final 25% of Weight<0> -> Launch StateProduct<0> IMMEDIATELY (~0 cyc Cube gap!)
        WeightComputeStoreSlice<0, 48U, 64U>(true);
        StateProduct<0>();

        // Load second half of Weight<1> & run ALL of Weight<1> (0..32 + 32..64) DURING 533-cyc StateProduct<0>!
        WeightLoadSlice<1, 32U, 64U>();
        WeightComputeStoreSlice<1, 0U, 32U>(false);
        WeightComputeStoreSlice<1, 32U, 64U>(true);
        set_flag(PIPE_MTE3, PIPE_FIX, EVENT_ID6); // H(8192..16383) MTE3 done -> safe for next block's GramsAndInvert!
        w1Mte3Busy_ = true;
        StateProduct<1>();

        // Diagonal (tiny MTE3) BEFORE OutputExportSlice(16, 48)!
        wait_flag(PIPE_MTE1, PIPE_MTE3, EVENT_ID5); // S(kSDiag) free for Diagonal!
        VF_CALL<FixedStateTailVf::Diagonal>(HP(57344U), CP(1016U), CP(1528U));
        PipeSync::Sync<PIPE_V, PIPE_MTE3, EVENT_ID5>();
        DataCopy(S(StaticViews32::kSDiag), H(57344U), 512U);
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);

        // Deferred VectorComputeDirect<*, 2..3> + OutputExportSlice(16, 48) (hidden behind StateProduct<1> + Append +
        // RawPair!)
        CausalOutputStream32::VectorComputeDirect<0, 2>(invCq_);
        CausalOutputStream32::VectorComputeDirect<1, 2>(invCq_);
        CausalOutputStream32::VectorComputeDirect<0, 3>(invCq_);
        CausalOutputStream32::VectorComputeDirect<1, 3>(invCq_);
        OutputExportSlice(chunkStart, kHead, 16U, 48U, true);

        NormalizedStateFinish(slot, kHead, terminal);

        const bool doPrefetch = (sub == 0U) || (slot + 2U < 16U) || inputPrefetched_;
        const bool fastRaw = (!terminal && (kHead != 8U) && doPrefetch);
        if (!fastRaw) {
            CloseCompute<0>();
            CloseCompute<1>();
        }

        // Prefetch next block's RawPair (with fastRaw=true, overlaps MTE1 K/Q loads with Append<1>/StartFix<0>!)
        if (sub == 0U) {
            if (fastRaw) {
                RawPair<true>(static_cast<uint16_t>(slot + 2U), bank, 1U);
            } else {
                RawPair<false>(static_cast<uint16_t>(slot + 2U), bank, 1U);
            }
            rawPending_ = true;
        } else if (slot + 2U < 16U) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            if (terminal && (liveRows < active64)) {
                ZeroTailPair2InL1(static_cast<uint16_t>(1U - bank), liveRows - chunkStart);
            }
            if (fastRaw) {
                RawPair<true>(static_cast<uint16_t>(slot + 2U), static_cast<uint16_t>(1U - bank), 0U);
            } else {
                RawPair<false>(static_cast<uint16_t>(slot + 2U), static_cast<uint16_t>(1U - bank), 0U);
            }
            rawPending_ = true;
        } else if (inputPrefetched_) {
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
            const uint32_t nextChunk = chunkStart + 64U;
            if (((nextChunk + 64U) == active64) && (liveRows < active64)) {
                ZeroTailPair2InL1(0U, liveRows - nextChunk);
            }
            if (fastRaw) {
                RawPair<true>(0U, 0U, 0U);
            } else {
                RawPair<false>(0U, 0U, 0U);
            }
            rawPending_ = true;
        }

        if (!terminal && (kHead != 8U)) {
            wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID1);
        }
    }

    uint32_t rows_;
    float invCk_;
    float invCk2_;
    float qScale_;
    float invCq_;
    float weightScale_;
    bool rawPending_, inputPrefetched_, controlsPrefetched_, yPending_, w1Mte3Busy_;
    bool bankBusy_[2];
    GlobalTensor<half> qgm_, kgm_, vgm_, bgm_, ygm_;
    GlobalTensor<float> sgm_, ggm_, fgm_;
};
} // namespace GdnResident32h
#endif

// NOLINTNEXTLINE(cpp/function-metrics)
extern "C" __global__ __aicore__ void gdn_resident_prefill_local_lm(GM_ADDR query, GM_ADDR key, GM_ADDR value,
                                                                    GM_ADDR beta, GM_ADDR g, GM_ADDR rstateIn,
                                                                    GM_ADDR lastLiveRow, GM_ADDR out, GM_ADDR rstateOut,
                                                                    GM_ADDR workspace, GM_ADDR tiling)
{
    using namespace AscendC;
    REGISTER_TILING_DEFAULT(GdnResidentPrefillTiling);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIV {
        return;
    }
#if __NPU_ARCH__ == 3003
    using namespace gdn_resident_prefill;
    GET_TILING_DATA(plan, tiling);
    static_cast<void>(workspace);

    if ((GetBlockIdx() != 0U) || (plan.rows < kMinRows) || (plan.rows > kMaxRows) || ((plan.rows % kMinRows) != 0U) ||
        (query == nullptr) || (key == nullptr) || (value == nullptr) || (beta == nullptr) || (g == nullptr) ||
        (rstateIn == nullptr) || (lastLiveRow == nullptr) || (out == nullptr) || (rstateOut == nullptr)) {
        return;
    }

    InitSocState();

    // Read scalar last_live_row via MTE2 DataCopyPad into static UB + compile-time immediate wait_flag.
    int32_t last = -1;
    {
        LocalTensor<int32_t> liveUb(TPosition::VECCALC, 0U, 8U);
        GlobalTensor<int32_t> liveRowGm;
        liveRowGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(lastLiveRow), 1U);
        DataCopyExtParams liveParams{1U, static_cast<uint32_t>(sizeof(int32_t)), 0U, 0U, 0U};
        DataCopyPadExtParams<int32_t> padParams{false, 0U, 0U, 0};
        DataCopyPad(liveUb, liveRowGm, liveParams, padParams);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
        last = liveUb.GetValue(0);
    }
    if (last < 0) {
        return;
    }
    const uint32_t liveRows = (static_cast<uint32_t>(last) < plan.rows) ? (static_cast<uint32_t>(last) + 1U) :
                                                                          plan.rows;
    const uint32_t active64 = ((liveRows + 63U) / 64U) * 64U;

    GdnResident32h::PrefillNz64Shared32h recurrence(plan.rows, plan.scaleValue, plan.qkRmsNormalized != 0U);
    recurrence.Init(query, key, value, beta, g, rstateIn, out, rstateOut);
    recurrence.Run(active64, liveRows);
#else
    static_cast<void>(query);
    static_cast<void>(key);
    static_cast<void>(value);
    static_cast<void>(beta);
    static_cast<void>(g);
    static_cast<void>(rstateIn);
    static_cast<void>(lastLiveRow);
    static_cast<void>(out);
    static_cast<void>(rstateOut);
    static_cast<void>(workspace);
    static_cast<void>(tiling);
#endif
}
