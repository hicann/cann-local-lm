#pragma once
// Private KirinX90 (dav-l300) 128-wide .f16 high-throughput ISA helpers for pf70_hc_ap.cpp.
// Uses unlocked 128-wide FP16 VALU (VMUL.f16, VMULA.f16, VMULS.f16, VADD.f16, VEXP.f16, VDIV.f16)
// while strictly obeying all dav-l300 hardware laws (zero M_MTE1, transitive FIX->V->MTE1(7),
// anti-overflow delayed xScale in FP16 accumulators, and strict HiIPU audit 0/0).
#include "pf70_common_isa.h"

#if __NPU_ARCH__ == 3003
namespace pf70hc {
using namespace pf70isa;
using HVec = Reg::RegTensor<half>;
using Halves = __ubuf__ half*;

// Two rows share a pair of N128 weights. Keeping these as explicit operands
// lets BiSheng hoist the six pairs out of the row loop without a VF array.
__simd_callee__ inline void apBiasPair(HVec& a0, HVec& a1, HVec& a2, HVec& a3, HVec& lo, HVec& hi, Halves sums, Mask& m)
{
    HVec v;
    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, sums);
    Reg::Mula(a0, lo, v, m);
    Reg::Mula(a1, hi, v, m);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, sums + 1);
    Reg::Mula(a2, lo, v, m);
    Reg::Mula(a3, hi, v, m);
}

// The first VF finishes main groups 14,15 before adding bias 0..5. The
// second adds 6..11; only the last (12..15) multiplies by the row scale.
template <U Begin>
__aicore__ inline void apBias664(Halves acc, Halves fx, Halves sc, Halves weights, Halves sums, Halves row)
{
    static_assert(Begin == 0 || Begin == 6 || Begin == 12);
    auto w = weights + Begin * 256;
    auto g = sums + Begin * 64;
    __VEC_SCOPE__
    {
        U n = 128;
        Mask m = Reg::UpdateMask<half>(n);
        HVec s0, s1, s2, s3, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11;
        if constexpr (Begin == 0) {
            Reg::LoadAlign(s0, sc);
            Reg::LoadAlign(s1, sc + 128);
            Reg::LoadAlign(s2, sc + 256);
            Reg::LoadAlign(s3, sc + 384);
        }
        Reg::LoadAlign(w0, w);
        Reg::LoadAlign(w1, w + 128);
        Reg::LoadAlign(w2, w + 256);
        Reg::LoadAlign(w3, w + 384);
        Reg::LoadAlign(w4, w + 512);
        Reg::LoadAlign(w5, w + 640);
        Reg::LoadAlign(w6, w + 768);
        Reg::LoadAlign(w7, w + 896);
        if constexpr (Begin != 12) {
            Reg::LoadAlign(w8, w + 1024);
            Reg::LoadAlign(w9, w + 1152);
            Reg::LoadAlign(w10, w + 1280);
            Reg::LoadAlign(w11, w + 1408);
        }
#pragma nounroll
        for (U r = 0; r < 32; r += 2) {
            HVec a0, a1, a2, a3, v;
            U i = r * 256;
            Reg::LoadAlign(a0, acc + i);
            Reg::LoadAlign(a1, acc + i + 128);
            Reg::LoadAlign(a2, acc + i + 256);
            Reg::LoadAlign(a3, acc + i + 384);
            if constexpr (Begin == 0) {
                Reg::LoadAlign(v, fx + i);
                Reg::Mula(a0, v, s0, m);
                Reg::LoadAlign(v, fx + i + 128);
                Reg::Mula(a1, v, s1, m);
                Reg::LoadAlign(v, fx + i + 256);
                Reg::Mula(a2, v, s0, m);
                Reg::LoadAlign(v, fx + i + 384);
                Reg::Mula(a3, v, s1, m);
                Reg::LoadAlign(v, fx + i + 8192);
                Reg::Mula(a0, v, s2, m);
                Reg::LoadAlign(v, fx + i + 8320);
                Reg::Mula(a1, v, s3, m);
                Reg::LoadAlign(v, fx + i + 8448);
                Reg::Mula(a2, v, s2, m);
                Reg::LoadAlign(v, fx + i + 8576);
                Reg::Mula(a3, v, s3, m);
            }
            apBiasPair(a0, a1, a2, a3, w0, w1, g + r, m);
            apBiasPair(a0, a1, a2, a3, w2, w3, g + r + 64, m);
            apBiasPair(a0, a1, a2, a3, w4, w5, g + r + 128, m);
            apBiasPair(a0, a1, a2, a3, w6, w7, g + r + 192, m);
            if constexpr (Begin != 12) {
                apBiasPair(a0, a1, a2, a3, w8, w9, g + r + 256, m);
                apBiasPair(a0, a1, a2, a3, w10, w11, g + r + 320, m);
            } else {
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, row + r);
                Reg::Mul(a0, a0, v, m);
                Reg::Mul(a1, a1, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, row + r + 1);
                Reg::Mul(a2, a2, v, m);
                Reg::Mul(a3, a3, v, m);
            }
            Reg::StoreAlign(acc + i, a0, m);
            Reg::StoreAlign(acc + i + 128, a1, m);
            Reg::StoreAlign(acc + i + 256, a2, m);
            Reg::StoreAlign(acc + i + 384, a3, m);
        }
    }
    vectorDone();
}

constexpr Reg::CastTrait UnpackF16ToF32{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                        RoundMode::UNKNOWN};
constexpr Reg::CastTrait PackF32ToF16{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                      RoundMode::CAST_RINT};

// Interleaved 128-wide FP16 hardware sigmoid on PRE-NEGATED input nx = -x: 1 / (1 + exp(clamp(nx, -10.5, 10.5))).
// Clamping BOTH bounds guarantees VEXP.f16 never sees +/-INF on real-model activation outliers.
__simd_callee__ inline void sigmoidFastPairNegF16(HVec& out0, HVec& out1, HVec& nx0, HVec& nx1, half loH, half hiH,
                                                  half oneH, Mask& m128)
{
    HVec d0, d1;
    Reg::Maxs(d0, nx0, loH, m128);
    Reg::Maxs(d1, nx1, loH, m128);
    Reg::Mins(d0, d0, hiH, m128);
    Reg::Mins(d1, d1, hiH, m128);
    Reg::Exp(d0, d0, m128);
    Reg::Exp(d1, d1, m128);
    Reg::Adds(d0, d0, oneH, m128);
    Reg::Adds(d1, d1, oneH, m128);
    vrec(out0, d0, m128, std::integral_constant<::Mode, static_cast<::Mode>(Reg::MaskMergeMode::ZEROING)>());
    vrec(out1, d1, m128, std::integral_constant<::Mode, static_cast<::Mode>(Reg::MaskMergeMode::ZEROING)>());
}

// 128-wide FP16 max-abs reduction over [64, 2048] FP16 stored as 8 contiguous [64, 256] (32 KiB) blocks
// in L1 (`l1Base`, 256 KiB) -> [64] FP32 at `outMaxF`! ZERO strided pulls!
__aicore__ inline void maxAbs64x2048_Blocks_F16(Core& c, U l1Base, U outMaxF)
{
    for (U blk = 0; blk != 8; ++blk) {
        c.pull(0, l1Base + blk * 32768, 32768);
        auto xH = reinterpret_cast<Halves>(c.ptr(0));
        auto tH = reinterpret_cast<Halves>(c.ptr(64 * KiB));
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec a, b, cur;
#pragma nounroll
            for (U r = 0; r < 64; ++r) {
                U ro = r * 256;
                Reg::LoadAlign(a, xH + ro);
                Reg::Abs(a, a, m);
                Reg::LoadAlign(b, xH + ro + 128);
                Reg::Abs(b, b, m);
                Reg::Max(a, a, b, m);
                if (blk != 0) {
                    Reg::LoadAlign(cur, tH + r * 128);
                    Reg::Max(a, a, cur, m);
                }
                Reg::StoreAlign(tH + r * 128, a, m);
            }
        }
        vectorDone();
    }
    BlockReduceMax<half>(c.h(80 * KiB), c.h(64 * KiB), 64, 128, 1, 1, 8);
    vectorDone();
    Cast(c.f(82 * KiB), c.h(80 * KiB), RoundMode::CAST_NONE, 512);
    vectorDone();
    BlockReduceMax<float>(c.f(outMaxF), c.f(82 * KiB), 8, 64, 1, 1, 8);
    vectorDone();
}

// Gather-free 2-step BlockReduce over [64, 128] FP32 at `src` -> [64] FP32 at `rows`.
template <bool MaxAbs>
__aicore__ inline void fastReduce64x128(Core& c, U src, U rows, U tmp32k = 32 * KiB)
{
    auto x = c.fp(src), t = c.fp(tmp32k);
    __VEC_SCOPE__
    {
        U n = 64;
        Mask m = Reg::UpdateMask<float>(n);
        F a, b;
#pragma nounroll
        for (U r = 0; r < 64; ++r) {
            Reg::LoadAlign(a, x + r * 128);
            Reg::LoadAlign(b, x + r * 128 + 64);
            if constexpr (MaxAbs) {
                Reg::Abs(a, a, m);
                Reg::Abs(b, b, m);
                Reg::Max(a, a, b, m);
            } else {
                Reg::Mul(a, a, a, m);
                Reg::Mul(b, b, b, m);
                Reg::Add(a, a, b, m);
            }
            Reg::StoreAlign(t + r * 64, a, m);
        }
    }
    vectorDone();
    if constexpr (MaxAbs) {
        BlockReduceMax<float>(c.f(tmp32k + 16 * KiB), c.f(tmp32k), 64, 64, 1, 1, 8);
        vectorDone();
        BlockReduceMax<float>(c.f(rows), c.f(tmp32k + 16 * KiB), 8, 64, 1, 1, 8);
        vectorDone();
    } else {
        BlockReduceSum<float>(c.f(tmp32k + 16 * KiB), c.f(tmp32k), 64, 64, 1, 1, 8);
        vectorDone();
        BlockReduceSum<float>(c.f(rows), c.f(tmp32k + 16 * KiB), 8, 64, 1, 1, 8);
        vectorDone();
    }
}

// 128-wide FP16 max-abs reduction over [64, 2048] FP16 in L1 (`l1Base`, 256 KiB) -> [64] FP32 at `outMaxF`!
// Pulls 16 rows x 2048 halves (64 KiB) at a time -> 4 contiguous bursts (zero strided L1 pulls!).
__aicore__ inline void maxAbs64x2048_F16(Core& c, U l1Base, U outMaxF)
{
    for (U r16 = 0; r16 < 64; r16 += 16) {
        c.pull(0, l1Base + r16 * 4096, 65536);
        auto xH = reinterpret_cast<Halves>(c.ptr(0));
        auto tH = reinterpret_cast<Halves>(c.ptr(64 * KiB)) + r16 * 128;
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec a, b;
#pragma nounroll
            for (U r = 0; r < 16; ++r) {
                Halves row = xH + r * 2048;
                Reg::LoadAlign(a, row);
                Reg::Abs(a, a, m);
#pragma nounroll
                for (U k = 128; k < 2048; k += 128) {
                    Reg::LoadAlign(b, row + k);
                    Reg::Abs(b, b, m);
                    Reg::Max(a, a, b, m);
                }
                Reg::StoreAlign(tH + r * 128, a, m);
            }
        }
        vectorDone();
    }
    // 64 rows x 128 halves (16 KiB at 64K) -> Cast to FP32? No, BlockReduceMax<half> directly!
    // 64 repeats of 128 halves (8 blocks of 16 halves) -> 64 * 8 = 512 halves (1 KiB at 80K)
    // 4 repeats of 128 halves (each repeat = 16 rows x 8 halves -> 8 halves) -> 32? Wait:
    // For half (16 elems/block): BlockReduceMax<half>(dst, src, repeat, mask=128) outputs 8 halves per repeat (1 per 16
    // elems)! So repeat=64 produces 64 * 8 = 512 halves (each row = 8 halves). Cast those 512 halves to 512 floats (2
    // KiB at 82K), then 1 BlockReduceMax<float>(outMaxF, 82K, 8, 64, 1, 1, 8) -> [64] FP32!
    BlockReduceMax<half>(c.h(80 * KiB), c.h(64 * KiB), 64, 128, 1, 1, 8);
    vectorDone();
    Cast(c.f(82 * KiB), c.h(80 * KiB), RoundMode::CAST_NONE, 512);
    vectorDone();
    BlockReduceMax<float>(c.f(outMaxF), c.f(82 * KiB), 8, 64, 1, 1, 8);
    vectorDone();
}

// Fast 16-row reduction over [16, 128] FP32 at `src` -> [16] FP32 at `rows`.
template <bool MaxAbs>
__aicore__ inline void fastReduce16x128(Core& c, U src, U rows, U tmp = 32 * KiB)
{
    auto x = c.fp(src), t = c.fp(tmp);
    __VEC_SCOPE__
    {
        U n = 64;
        Mask m = Reg::UpdateMask<float>(n);
        F a, b;
#pragma nounroll
        for (U r = 0; r < 16; ++r) {
            Reg::LoadAlign(a, x + r * 128);
            Reg::LoadAlign(b, x + r * 128 + 64);
            if constexpr (MaxAbs) {
                Reg::Abs(a, a, m);
                Reg::Abs(b, b, m);
                Reg::Max(a, a, b, m);
            } else {
                Reg::Mul(a, a, a, m);
                Reg::Mul(b, b, b, m);
                Reg::Add(a, a, b, m);
            }
            Reg::StoreAlign(t + r * 64, a, m);
        }
    }
    vectorDone();
    if constexpr (MaxAbs) {
        BlockReduceMax<float>(c.f(tmp + 4 * KiB), c.f(tmp), 16, 64, 1, 1, 8);
        vectorDone();
        BlockReduceMax<float>(c.f(rows), c.f(tmp + 4 * KiB), 2, 64, 1, 1, 8);
        vectorDone();
    } else {
        BlockReduceSum<float>(c.f(tmp + 4 * KiB), c.f(tmp), 16, 64, 1, 1, 8);
        vectorDone();
        BlockReduceSum<float>(c.f(rows), c.f(tmp + 4 * KiB), 2, 64, 1, 1, 8);
        vectorDone();
    }
}

// Fast 128-wide FP16 ND [64, 128] (at `srcHOff` with row stride `rowStrideH` halves) -> NZ [4 kb, 64 rows, 32 B] int8!
// Supports custom `QuotOff` (32K or 40K) so callers can overlap async MTE3 GM writes across tiles!
template <bool WriteGm = true, U RowStrideH = 128, U QuotOff = 32 * KiB>
__aicore__ inline void fastPack128_F16(Core& c, U srcHOff, GM_ADDR nzDst, U invScalesH)
{
    constexpr U quot = QuotOff, halfOff = 64 * KiB, codeOff = 80 * KiB;
    auto xH = reinterpret_cast<Halves>(c.ptr(srcHOff));
    auto hDst = reinterpret_cast<Halves>(c.ptr(halfOff));
    auto invH = reinterpret_cast<Halves>(c.ptr(invScalesH));
    half loH = static_cast<half>(-127.0f), hiH = static_cast<half>(127.0f);
    __VEC_SCOPE__
    {
        U n = 128;
        Mask m = Reg::UpdateMask<half>(n);
        HVec v;
#pragma nounroll
        for (U r = 0; r < 64; ++r) {
            half s = invH[r];
            Reg::LoadAlign(v, xH + r * RowStrideH);
            Reg::Muls(v, v, s, m);
            Reg::Maxs(v, v, loH, m);
            Reg::Mins(v, v, hiH, m);
            Reg::StoreAlign(hDst + r * 128, v, m);
        }
    }
    vectorDone();
    Cast(c.ub.ReinterpretCast<int8_t>()[codeOff], c.h(halfOff), RoundMode::CAST_RINT, 8192);
    vectorDone();

    auto input = reinterpret_cast<__ubuf__ U*>(c.ptr(codeOff));
    auto packed = reinterpret_cast<__ubuf__ U*>(c.ptr(quot));
    __VEC_SCOPE__
    {
        U n = 64;
        Mask all = Reg::UpdateMask<U>(n);
        I lane, r, w, mask7, idx;
        Index bytes;
        Reg::Arange<int32_t>(lane, 0);
        Reg::ShiftRights(r, lane, int16_t(3), all);
        Reg::Muls(r, r, 32, all);
        Reg::Duplicate(mask7, 7, all);
        Reg::And(w, lane, mask7, all);
        Reg::Add(idx, r, w, all);
#pragma nounroll
        for (U kb = 0; kb < 4; ++kb) {
#pragma nounroll
            for (U rb = 0; rb < 8; ++rb) {
                Reg::Gather(bytes, input + rb * 256 + kb * 8, (Index&)idx, all);
                Reg::StoreAlign(packed + (kb * 8 + rb) * 64, bytes, all);
            }
        }
    }
    vectorDone();
    if constexpr (WriteGm) {
        c.write(nzDst, quot, 2048, 4, 2048);
    }
}

// Overflow-proof 128-wide FP16 ND [64, 256] (at UB 0) -> NZ [8 kb, 64 rows, 32 B] int8 (16 KiB at `QuotOff`)!
// Uses two finite FP16 factors (s1H in {0, 1, 2048}, s2H <= 65504, exact 0 on padding rows) so 0 * (+INF) = NaN
// is mathematically impossible for both padding rows and ultra-small real tokens (down to Maximum = 1e-6).
template <U QuotOff = 32 * KiB>
__aicore__ inline void fastPack256_F16(Core& c, U s1HOff, U s2HOff)
{
    constexpr U halfOff = 64 * KiB, codeOff = 96 * KiB;
    auto xH = reinterpret_cast<Halves>(c.ptr(0));
    auto hDst = reinterpret_cast<Halves>(c.ptr(halfOff));
    auto s1H = reinterpret_cast<Halves>(c.ptr(s1HOff));
    auto s2H = reinterpret_cast<Halves>(c.ptr(s2HOff));
    half loH = static_cast<half>(-127.0f), hiH = static_cast<half>(127.0f);
    __VEC_SCOPE__
    {
        U n = 128;
        Mask m = Reg::UpdateMask<half>(n);
        HVec v0, v1;
#pragma nounroll
        for (U r = 0; r < 64; ++r) {
            HVec s1, s2;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(s1, s1H + r);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(s2, s2H + r);
            U ro = r * 256;
            Reg::LoadAlign(v0, xH + ro);
            Reg::LoadAlign(v1, xH + ro + 128);
            Reg::Mul(v0, v0, s1, m);
            Reg::Mul(v1, v1, s1, m);
            Reg::Mul(v0, v0, s2, m);
            Reg::Mul(v1, v1, s2, m);
            Reg::Maxs(v0, v0, loH, m);
            Reg::Maxs(v1, v1, loH, m);
            Reg::Mins(v0, v0, hiH, m);
            Reg::Mins(v1, v1, hiH, m);
            Reg::StoreAlign(hDst + ro, v0, m);
            Reg::StoreAlign(hDst + ro + 128, v1, m);
        }
    }
    vectorDone();
    Cast(c.ub.ReinterpretCast<int8_t>()[codeOff], c.h(halfOff), RoundMode::CAST_RINT, 16384);
    vectorDone();

    auto input = reinterpret_cast<__ubuf__ U*>(c.ptr(codeOff));
    auto packed = reinterpret_cast<__ubuf__ U*>(c.ptr(QuotOff));
    __VEC_SCOPE__
    {
        U n = 64;
        Mask all = Reg::UpdateMask<U>(n);
        I lane, r, w, mask7, idx;
        Index bytes;
        Reg::Arange<int32_t>(lane, 0);
        Reg::ShiftRights(r, lane, int16_t(3), all);
        Reg::Muls(r, r, 64, all);
        Reg::Duplicate(mask7, 7, all);
        Reg::And(w, lane, mask7, all);
        Reg::Add(idx, r, w, all);
#pragma nounroll
        for (U kb = 0; kb < 8; ++kb) {
#pragma nounroll
            for (U rb = 0; rb < 8; ++rb) {
                Reg::Gather(bytes, input + rb * 512 + kb * 8, (Index&)idx, all);
                Reg::StoreAlign(packed + (kb * 8 + rb) * 64, bytes, all);
            }
        }
    }
    vectorDone();
}

// In-place overflow-proof 128-wide FP16 ND [64, 256] (at UB `SrcOff`, overwritten in-place!)
// -> NZ [8 kb, 64 rows, 32 B] int8 (16 KiB at `QuotOff`). Frees 32 KiB UB for direct GM->UB ping-pong!
template <U SrcOff, U CodeOff, U QuotOff>
__aicore__ inline void fastPack256_F16_InPlace(Core& c, U s1HOff, U s2HOff)
{
    auto xH = reinterpret_cast<Halves>(c.ptr(SrcOff));
    auto s1H = reinterpret_cast<Halves>(c.ptr(s1HOff));
    auto s2H = reinterpret_cast<Halves>(c.ptr(s2HOff));
    half loH = static_cast<half>(-127.0f), hiH = static_cast<half>(127.0f);
    __VEC_SCOPE__
    {
        U n = 128;
        Mask m = Reg::UpdateMask<half>(n);
        HVec v0, v1;
#pragma nounroll
        for (U r = 0; r < 64; ++r) {
            HVec s1, s2;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(s1, s1H + r);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(s2, s2H + r);
            U ro = r * 256;
            Reg::LoadAlign(v0, xH + ro);
            Reg::LoadAlign(v1, xH + ro + 128);
            Reg::Mul(v0, v0, s1, m);
            Reg::Mul(v1, v1, s1, m);
            Reg::Mul(v0, v0, s2, m);
            Reg::Mul(v1, v1, s2, m);
            Reg::Maxs(v0, v0, loH, m);
            Reg::Maxs(v1, v1, loH, m);
            Reg::Mins(v0, v0, hiH, m);
            Reg::Mins(v1, v1, hiH, m);
            Reg::StoreAlign(xH + ro, v0, m);
            Reg::StoreAlign(xH + ro + 128, v1, m);
        }
    }
    vectorDone();
    Cast(c.ub.ReinterpretCast<int8_t>()[CodeOff], c.h(SrcOff), RoundMode::CAST_RINT, 16384);
    vectorDone();

    auto input = reinterpret_cast<__ubuf__ U*>(c.ptr(CodeOff));
    auto packed = reinterpret_cast<__ubuf__ U*>(c.ptr(QuotOff));
    __VEC_SCOPE__
    {
        U n = 64;
        Mask all = Reg::UpdateMask<U>(n);
        I lane, r, w, mask7, idx;
        Index bytes;
        Reg::Arange<int32_t>(lane, 0);
        Reg::ShiftRights(r, lane, int16_t(3), all);
        Reg::Muls(r, r, 64, all);
        Reg::Duplicate(mask7, 7, all);
        Reg::And(w, lane, mask7, all);
        Reg::Add(idx, r, w, all);
#pragma nounroll
        for (U kb = 0; kb < 8; ++kb) {
#pragma nounroll
            for (U rb = 0; rb < 8; ++rb) {
                Reg::Gather(bytes, input + rb * 512 + kb * 8, (Index&)idx, all);
                Reg::StoreAlign(packed + (kb * 8 + rb) * 64, bytes, all);
            }
        }
    }
    vectorDone();
}

// In-place overflow-proof 128-wide FP16 NZ [16 k16, 64 rows, 16] (at UB `SrcOff`, reused from BA L1)
// -> NZ [8 kb, 64 rows, 32 B] int8 (16 KiB at `QuotOff`).
template <U SrcOff, U CodeOff, U QuotOff>
__aicore__ inline void nzPack(Core& c, U s1HOff, U s2HOff)
{
    auto xH = reinterpret_cast<Halves>(c.ptr(SrcOff));
    auto s1H = reinterpret_cast<Halves>(c.ptr(s1HOff));
    auto s2H = reinterpret_cast<Halves>(c.ptr(s2HOff));
    half loH = static_cast<half>(-127.0f), hiH = static_cast<half>(127.0f);
    __VEC_SCOPE__
    {
        U n = 128;
        Mask m = Reg::UpdateMask<half>(n);
        HVec v0, v1;
        Reg::RegTensor<int16_t> ix;
        Reg::Arange<int16_t>(ix, 0);
        Reg::ShiftRights(ix, ix, int16_t(4), m);
#pragma nounroll
        for (U rb = 0; rb < 8; ++rb) {
            HVec s1, s2;
            Reg::Gather(s1, s1H + rb * 8, (Reg::RegTensor<uint16_t>&)ix, m);
            Reg::Gather(s2, s2H + rb * 8, (Reg::RegTensor<uint16_t>&)ix, m);
#pragma nounroll
            for (U k = 0; k < 16; k += 2) {
                U ro = rb * 128 + k * 1024;
                Reg::LoadAlign(v0, xH + ro);
                Reg::LoadAlign(v1, xH + ro + 1024);
                Reg::Mul(v0, v0, s1, m);
                Reg::Mul(v1, v1, s1, m);
                Reg::Mul(v0, v0, s2, m);
                Reg::Mul(v1, v1, s2, m);
                Reg::Maxs(v0, v0, loH, m);
                Reg::Maxs(v1, v1, loH, m);
                Reg::Mins(v0, v0, hiH, m);
                Reg::Mins(v1, v1, hiH, m);
                Reg::StoreAlign(xH + ro, v0, m);
                Reg::StoreAlign(xH + ro + 1024, v1, m);
            }
        }
    }
    vectorDone();
    Cast(c.ub.ReinterpretCast<int8_t>()[CodeOff], c.h(SrcOff), RoundMode::CAST_RINT, 16384);
    vectorDone();

    auto input = reinterpret_cast<__ubuf__ U*>(c.ptr(CodeOff));
    auto packed = reinterpret_cast<__ubuf__ U*>(c.ptr(QuotOff));
    __VEC_SCOPE__
    {
        U n = 64;
        Mask all = Reg::UpdateMask<U>(n);
        I lane, r, w, mask7, idx, high;
        Index bytes;
        Reg::Arange<int32_t>(lane, 0);
        Reg::ShiftRights(r, lane, int16_t(3), all);
        Reg::Muls(r, r, 4, all);
        Reg::Duplicate(mask7, 4, all);
        Reg::And(high, lane, mask7, all);
        Reg::Muls(high, high, 64, all);
        Reg::Add(r, r, high, all);
        Reg::Duplicate(mask7, 3, all);
        Reg::And(w, lane, mask7, all);
        Reg::Add(idx, r, w, all);
#pragma nounroll
        for (U kb = 0; kb < 8; ++kb) {
#pragma nounroll
            for (U rb = 0; rb < 8; ++rb) {
                Reg::Gather(bytes, input + rb * 32 + kb * 512, (Index&)idx, all);
                Reg::StoreAlign(packed + (kb * 8 + rb) * 64, bytes, all);
            }
        }
    }
    vectorDone();
}

// Fast 1-VF fused FP32 ND [64, 256] (at UB 0..64K, overwritten in-place!) -> NZ [8 kb, 64 rows, 32 B] int8 (16 KiB at
// `QuotOff`).
template <U QuotOff>
__aicore__ inline void fastPack256_F32_InPlace(Core& c, U invScales)
{
    auto x = c.fp(0), inv = c.fp(invScales);
    auto hDst = reinterpret_cast<Halves>(c.ptr(0));
    __VEC_SCOPE__
    {
        U n = 64;
        Mask m = Reg::UpdateMask<float>(n);
        F v, s;
        HVec hv;
#pragma nounroll
        for (U r = 0; r < 64; ++r) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(s, inv + r);
            U ro = r * 256;
            Reg::LoadAlign(v, x + ro);
            Reg::Mul(v, v, s, m);
            Reg::Maxs(v, v, -127.f, m);
            Reg::Mins(v, v, 127.f, m);
            Reg::Cast<half, float, PackF32ToF16>(hv, v, m);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hDst + ro, hv, m);
            Reg::LoadAlign(v, x + ro + 64);
            Reg::Mul(v, v, s, m);
            Reg::Maxs(v, v, -127.f, m);
            Reg::Mins(v, v, 127.f, m);
            Reg::Cast<half, float, PackF32ToF16>(hv, v, m);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hDst + ro + 64, hv, m);
            Reg::LoadAlign(v, x + ro + 128);
            Reg::Mul(v, v, s, m);
            Reg::Maxs(v, v, -127.f, m);
            Reg::Mins(v, v, 127.f, m);
            Reg::Cast<half, float, PackF32ToF16>(hv, v, m);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hDst + ro + 128, hv, m);
            Reg::LoadAlign(v, x + ro + 192);
            Reg::Mul(v, v, s, m);
            Reg::Maxs(v, v, -127.f, m);
            Reg::Mins(v, v, 127.f, m);
            Reg::Cast<half, float, PackF32ToF16>(hv, v, m);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hDst + ro + 192, hv, m);
        }
    }
    vectorDone();
    Cast(c.ub.ReinterpretCast<int8_t>()[32 * KiB], c.h(0), RoundMode::CAST_RINT, 16384);
    vectorDone();

    auto input = reinterpret_cast<__ubuf__ U*>(c.ptr(32 * KiB));
    auto packed = reinterpret_cast<__ubuf__ U*>(c.ptr(QuotOff));
    __VEC_SCOPE__
    {
        U n = 64;
        Mask all = Reg::UpdateMask<U>(n);
        I lane, r, w, mask7, idx;
        Index bytes;
        Reg::Arange<int32_t>(lane, 0);
        Reg::ShiftRights(r, lane, int16_t(3), all);
        Reg::Muls(r, r, 64, all);
        Reg::Duplicate(mask7, 7, all);
        Reg::And(w, lane, mask7, all);
        Reg::Add(idx, r, w, all);
#pragma nounroll
        for (U kb = 0; kb < 8; ++kb) {
#pragma nounroll
            for (U rb = 0; rb < 8; ++rb) {
                Reg::Gather(bytes, input + rb * 512 + kb * 8, (Index&)idx, all);
                Reg::StoreAlign(packed + (kb * 8 + rb) * 64, bytes, all);
            }
        }
    }
    vectorDone();
}

// Fast 1-VF fused FP32 ND [64, 128] (at UB 0) -> NZ [4 kb, 64 rows, 32 B] int8 -> GM `nzDst` (or UB `QuotOff`).
template <bool WriteGm = true, U QuotOff = 32 * KiB>
__aicore__ inline void fastPack128(Core& c, GM_ADDR nzDst, U invScales)
{
    constexpr U quot = QuotOff, halfOff = 64 * KiB, codeOff = 80 * KiB;
    auto x = c.fp(0), inv = c.fp(invScales);
    auto hDst = reinterpret_cast<Halves>(c.ptr(halfOff));
    __VEC_SCOPE__
    {
        U n = 64;
        Mask m = Reg::UpdateMask<float>(n);
        F v, s;
        HVec hv;
#pragma nounroll
        for (U i = 0; i < 8192; i += 64) {
            Reg::LoadAlign(v, x + i);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(s, inv + (i >> 7));
            Reg::Mul(v, v, s, m);
            Reg::Maxs(v, v, -127.f, m);
            Reg::Mins(v, v, 127.f, m);
            Reg::Cast<half, float, PackF32ToF16>(hv, v, m);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hDst + i, hv, m);
        }
    }
    vectorDone();
    Cast(c.ub.ReinterpretCast<int8_t>()[codeOff], c.h(halfOff), RoundMode::CAST_RINT, 8192);
    vectorDone();

    auto input = reinterpret_cast<__ubuf__ U*>(c.ptr(codeOff));
    auto packed = reinterpret_cast<__ubuf__ U*>(c.ptr(quot));
    __VEC_SCOPE__
    {
        U n = 64;
        Mask all = Reg::UpdateMask<U>(n);
        I lane, r, w, mask7, idx;
        Index bytes;
        Reg::Arange<int32_t>(lane, 0);
        Reg::ShiftRights(r, lane, int16_t(3), all);
        Reg::Muls(r, r, 32, all);
        Reg::Duplicate(mask7, 7, all);
        Reg::And(w, lane, mask7, all);
        Reg::Add(idx, r, w, all);
#pragma nounroll
        for (U kb = 0; kb < 4; ++kb) {
#pragma nounroll
            for (U rb = 0; rb < 8; ++rb) {
                Reg::Gather(bytes, input + rb * 256 + kb * 8, (Index&)idx, all);
                Reg::StoreAlign(packed + (kb * 8 + rb) * 64, bytes, all);
            }
        }
    }
    vectorDone();
    if constexpr (WriteGm) {
        c.write(nzDst, quot, 2048, 4, 2048);
    }
}

// =========================================================================
// 2-GROUP FUSED 128-WIDE FP16 FMA DEQUANT FOR M=32 SymW4_B128 projectAP!
// - Contiguous fixBase (+0, +8192 halves) & scBase (+0, +256 halves) -> ONLY 3-4 pointer captures (zero PUSH_PB!)
// - Fuses 2 FIX tiles (g0, g1) into ONE AccH load/store -> 33% less vector UB traffic & 2x fewer VFs!
// - Anti-overflow law: NO xScale multiplication during pairs 0..6; multiplies SC2H[r] ONCE on LastPair!
// =========================================================================
template <bool FirstPair, bool LastPair>
__aicore__ __attribute__((always_inline)) inline void dequantM32_2G_F16(Core& c, U fixBaseOff, U scBaseOff, U accHOff,
                                                                        U sc2HOff = 0)
{
    auto fH = reinterpret_cast<Halves>(c.ptr(fixBaseOff));
    auto sH = reinterpret_cast<Halves>(c.ptr(scBaseOff));
    auto accH = reinterpret_cast<Halves>(c.ptr(accHOff));
    if constexpr (FirstPair) {
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0a, s0b, s1a, s1b, p0, p1, a0, a1;
            Reg::LoadAlign(s0a, sH + 0);
            Reg::LoadAlign(s0b, sH + 128);
            Reg::LoadAlign(s1a, sH + 256);
            Reg::LoadAlign(s1b, sH + 384);
#pragma nounroll
            for (U r = 0; r < 32; ++r) {
                U ro = r * 256;
                Reg::LoadAlign(p0, fH + ro);
                Reg::LoadAlign(p1, fH + ro + 128);
                Reg::Mul(a0, p0, s0a, m);
                Reg::Mul(a1, p1, s0b, m);
                Reg::LoadAlign(p0, fH + 8192 + ro);
                Reg::LoadAlign(p1, fH + 8192 + ro + 128);
                Reg::Mula(a0, p0, s1a, m);
                Reg::Mula(a1, p1, s1b, m);
                Reg::StoreAlign(accH + ro, a0, m);
                Reg::StoreAlign(accH + ro + 128, a1, m);
            }
        }
        vectorDone();
    } else if constexpr (!LastPair) {
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0a, s0b, s1a, s1b, p0, p1, a0, a1;
            Reg::LoadAlign(s0a, sH + 0);
            Reg::LoadAlign(s0b, sH + 128);
            Reg::LoadAlign(s1a, sH + 256);
            Reg::LoadAlign(s1b, sH + 384);
#pragma nounroll
            for (U r = 0; r < 32; ++r) {
                U ro = r * 256;
                Reg::LoadAlign(a0, accH + ro);
                Reg::LoadAlign(a1, accH + ro + 128);
                Reg::LoadAlign(p0, fH + ro);
                Reg::LoadAlign(p1, fH + ro + 128);
                Reg::Mula(a0, p0, s0a, m);
                Reg::Mula(a1, p1, s0b, m);
                Reg::LoadAlign(p0, fH + 8192 + ro);
                Reg::LoadAlign(p1, fH + 8192 + ro + 128);
                Reg::Mula(a0, p0, s1a, m);
                Reg::Mula(a1, p1, s1b, m);
                Reg::StoreAlign(accH + ro, a0, m);
                Reg::StoreAlign(accH + ro + 128, a1, m);
            }
        }
        vectorDone();
    } else {
        auto sc2H = reinterpret_cast<Halves>(c.ptr(sc2HOff));
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0a, s0b, s1a, s1b, p0, p1, a0, a1;
            Reg::LoadAlign(s0a, sH + 0);
            Reg::LoadAlign(s0b, sH + 128);
            Reg::LoadAlign(s1a, sH + 256);
            Reg::LoadAlign(s1b, sH + 384);
#pragma nounroll
            for (U r = 0; r < 32; ++r) {
                half sc = sc2H[r];
                U ro = r * 256;
                Reg::LoadAlign(a0, accH + ro);
                Reg::LoadAlign(a1, accH + ro + 128);
                Reg::LoadAlign(p0, fH + ro);
                Reg::LoadAlign(p1, fH + ro + 128);
                Reg::Mula(a0, p0, s0a, m);
                Reg::Mula(a1, p1, s0b, m);
                Reg::LoadAlign(p0, fH + 8192 + ro);
                Reg::LoadAlign(p1, fH + 8192 + ro + 128);
                Reg::Mula(a0, p0, s1a, m);
                Reg::Mula(a1, p1, s1b, m);
                Reg::Muls(a0, a0, sc, m);
                Reg::Muls(a1, a1, sc, m);
                Reg::StoreAlign(accH + ro, a0, m);
                Reg::StoreAlign(accH + ro + 128, a1, m);
            }
        }
        vectorDone();
    }
}

// Pack [16, 128] int8 ND slice (row stride 2048 B = 512 u32 words) from `srcI8Off` -> 4 NZ blocks [4, 16, 32B] at
// `dstOff`!
__aicore__ __attribute__((always_inline)) inline void packA8_16x128_FromI8(Core& c, U srcI8Off, U dstOff)
{
    auto input = reinterpret_cast<__ubuf__ U*>(c.ptr(srcI8Off));
    auto packed = reinterpret_cast<__ubuf__ U*>(c.ptr(dstOff));
    __VEC_SCOPE__
    {
        U n = 64;
        Mask all = Reg::UpdateMask<U>(n);
        I lane, r, w, mask7, idx;
        Index bytes;
        Reg::Arange<int32_t>(lane, 0);
        Reg::ShiftRights(r, lane, int16_t(3), all);
        Reg::Muls(r, r, 512, all);
        Reg::Duplicate(mask7, 7, all);
        Reg::And(w, lane, mask7, all);
        Reg::Add(idx, r, w, all);
#pragma nounroll
        for (U kb = 0; kb < 4; ++kb) {
            Reg::Gather(bytes, input + 0 + kb * 8, (Index&)idx, all);
            Reg::StoreAlign(packed + (kb * 2 + 0) * 64, bytes, all);
            Reg::Gather(bytes, input + 4096 + kb * 8, (Index&)idx, all);
            Reg::StoreAlign(packed + (kb * 2 + 1) * 64, bytes, all);
        }
    }
    vectorDone();
}

// 8-REGISTER 4-GROUP FUSED 128-wide FP16 dequant for M=16 SymW4_B128 (from dav_l300_roofline_probe
// BenchFixPlusRegAccG4)! Amortizes s0/s1 loads over 4 rows (8 vector acc regs a0..a7), holds Acc in UB across ALL 4
// quads (ZERO ACC_L1!)
template <bool FirstQuad, bool LastQuad>
__aicore__ __attribute__((always_inline)) inline void dequantM16_4G_8Reg_F16(Core& c, U fixBaseOff, U scHOff, U accHOff,
                                                                             U sc2HOff = 0)
{
    auto f0H = reinterpret_cast<Halves>(c.ptr(fixBaseOff));
    auto scH = reinterpret_cast<Halves>(c.ptr(scHOff));
    auto accH = reinterpret_cast<Halves>(c.ptr(accHOff));
    if constexpr (FirstQuad) {
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0, s1, p0, a0, a1, a2, a3, a4, a5, a6, a7;
#pragma nounroll
            for (U r4 = 0; r4 < 4; ++r4) {
                U ro = r4 * 1024;
                Reg::LoadAlign(s0, scH + 0);
                Reg::LoadAlign(s1, scH + 128);
                Reg::LoadAlign(p0, f0H + ro + 0);
                Reg::Mul(a0, p0, s0, m);
                Reg::LoadAlign(p0, f0H + ro + 128);
                Reg::Mul(a1, p0, s1, m);
                Reg::LoadAlign(p0, f0H + ro + 256);
                Reg::Mul(a2, p0, s0, m);
                Reg::LoadAlign(p0, f0H + ro + 384);
                Reg::Mul(a3, p0, s1, m);
                Reg::LoadAlign(p0, f0H + ro + 512);
                Reg::Mul(a4, p0, s0, m);
                Reg::LoadAlign(p0, f0H + ro + 640);
                Reg::Mul(a5, p0, s1, m);
                Reg::LoadAlign(p0, f0H + ro + 768);
                Reg::Mul(a6, p0, s0, m);
                Reg::LoadAlign(p0, f0H + ro + 896);
                Reg::Mul(a7, p0, s1, m);
#pragma nounroll
                for (U g = 1; g < 4; ++g) {
                    U go = g * 4096 + ro;
                    Reg::LoadAlign(s0, scH + g * 256);
                    Reg::LoadAlign(s1, scH + g * 256 + 128);
                    Reg::LoadAlign(p0, f0H + go + 0);
                    Reg::Mula(a0, p0, s0, m);
                    Reg::LoadAlign(p0, f0H + go + 128);
                    Reg::Mula(a1, p0, s1, m);
                    Reg::LoadAlign(p0, f0H + go + 256);
                    Reg::Mula(a2, p0, s0, m);
                    Reg::LoadAlign(p0, f0H + go + 384);
                    Reg::Mula(a3, p0, s1, m);
                    Reg::LoadAlign(p0, f0H + go + 512);
                    Reg::Mula(a4, p0, s0, m);
                    Reg::LoadAlign(p0, f0H + go + 640);
                    Reg::Mula(a5, p0, s1, m);
                    Reg::LoadAlign(p0, f0H + go + 768);
                    Reg::Mula(a6, p0, s0, m);
                    Reg::LoadAlign(p0, f0H + go + 896);
                    Reg::Mula(a7, p0, s1, m);
                }
                Reg::StoreAlign(accH + ro + 0, a0, m);
                Reg::StoreAlign(accH + ro + 128, a1, m);
                Reg::StoreAlign(accH + ro + 256, a2, m);
                Reg::StoreAlign(accH + ro + 384, a3, m);
                Reg::StoreAlign(accH + ro + 512, a4, m);
                Reg::StoreAlign(accH + ro + 640, a5, m);
                Reg::StoreAlign(accH + ro + 768, a6, m);
                Reg::StoreAlign(accH + ro + 896, a7, m);
            }
        }
        vectorDone();
    } else if constexpr (!LastQuad) {
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0, s1, p0, a0, a1, a2, a3, a4, a5, a6, a7;
#pragma nounroll
            for (U r4 = 0; r4 < 4; ++r4) {
                U ro = r4 * 1024;
                Reg::LoadAlign(a0, accH + ro + 0);
                Reg::LoadAlign(a1, accH + ro + 128);
                Reg::LoadAlign(a2, accH + ro + 256);
                Reg::LoadAlign(a3, accH + ro + 384);
                Reg::LoadAlign(a4, accH + ro + 512);
                Reg::LoadAlign(a5, accH + ro + 640);
                Reg::LoadAlign(a6, accH + ro + 768);
                Reg::LoadAlign(a7, accH + ro + 896);
#pragma nounroll
                for (U g = 0; g < 4; ++g) {
                    U go = g * 4096 + ro;
                    Reg::LoadAlign(s0, scH + g * 256);
                    Reg::LoadAlign(s1, scH + g * 256 + 128);
                    Reg::LoadAlign(p0, f0H + go + 0);
                    Reg::Mula(a0, p0, s0, m);
                    Reg::LoadAlign(p0, f0H + go + 128);
                    Reg::Mula(a1, p0, s1, m);
                    Reg::LoadAlign(p0, f0H + go + 256);
                    Reg::Mula(a2, p0, s0, m);
                    Reg::LoadAlign(p0, f0H + go + 384);
                    Reg::Mula(a3, p0, s1, m);
                    Reg::LoadAlign(p0, f0H + go + 512);
                    Reg::Mula(a4, p0, s0, m);
                    Reg::LoadAlign(p0, f0H + go + 640);
                    Reg::Mula(a5, p0, s1, m);
                    Reg::LoadAlign(p0, f0H + go + 768);
                    Reg::Mula(a6, p0, s0, m);
                    Reg::LoadAlign(p0, f0H + go + 896);
                    Reg::Mula(a7, p0, s1, m);
                }
                Reg::StoreAlign(accH + ro + 0, a0, m);
                Reg::StoreAlign(accH + ro + 128, a1, m);
                Reg::StoreAlign(accH + ro + 256, a2, m);
                Reg::StoreAlign(accH + ro + 384, a3, m);
                Reg::StoreAlign(accH + ro + 512, a4, m);
                Reg::StoreAlign(accH + ro + 640, a5, m);
                Reg::StoreAlign(accH + ro + 768, a6, m);
                Reg::StoreAlign(accH + ro + 896, a7, m);
            }
        }
        vectorDone();
    } else {
        auto sc2H = reinterpret_cast<Halves>(c.ptr(sc2HOff));
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0, s1, p0, a0, a1, a2, a3, a4, a5, a6, a7;
#pragma nounroll
            for (U r4 = 0; r4 < 4; ++r4) {
                U ro = r4 * 1024;
                Reg::LoadAlign(a0, accH + ro + 0);
                Reg::LoadAlign(a1, accH + ro + 128);
                Reg::LoadAlign(a2, accH + ro + 256);
                Reg::LoadAlign(a3, accH + ro + 384);
                Reg::LoadAlign(a4, accH + ro + 512);
                Reg::LoadAlign(a5, accH + ro + 640);
                Reg::LoadAlign(a6, accH + ro + 768);
                Reg::LoadAlign(a7, accH + ro + 896);
#pragma nounroll
                for (U g = 0; g < 4; ++g) {
                    U go = g * 4096 + ro;
                    Reg::LoadAlign(s0, scH + g * 256);
                    Reg::LoadAlign(s1, scH + g * 256 + 128);
                    Reg::LoadAlign(p0, f0H + go + 0);
                    Reg::Mula(a0, p0, s0, m);
                    Reg::LoadAlign(p0, f0H + go + 128);
                    Reg::Mula(a1, p0, s1, m);
                    Reg::LoadAlign(p0, f0H + go + 256);
                    Reg::Mula(a2, p0, s0, m);
                    Reg::LoadAlign(p0, f0H + go + 384);
                    Reg::Mula(a3, p0, s1, m);
                    Reg::LoadAlign(p0, f0H + go + 512);
                    Reg::Mula(a4, p0, s0, m);
                    Reg::LoadAlign(p0, f0H + go + 640);
                    Reg::Mula(a5, p0, s1, m);
                    Reg::LoadAlign(p0, f0H + go + 768);
                    Reg::Mula(a6, p0, s0, m);
                    Reg::LoadAlign(p0, f0H + go + 896);
                    Reg::Mula(a7, p0, s1, m);
                }
                half c0 = sc2H[r4 * 4 + 0], c1 = sc2H[r4 * 4 + 1], c2 = sc2H[r4 * 4 + 2], c3 = sc2H[r4 * 4 + 3];
                Reg::Muls(a0, a0, c0, m);
                Reg::Muls(a1, a1, c0, m);
                Reg::Muls(a2, a2, c1, m);
                Reg::Muls(a3, a3, c1, m);
                Reg::Muls(a4, a4, c2, m);
                Reg::Muls(a5, a5, c2, m);
                Reg::Muls(a6, a6, c3, m);
                Reg::Muls(a7, a7, c3, m);
                Reg::StoreAlign(accH + ro + 0, a0, m);
                Reg::StoreAlign(accH + ro + 128, a1, m);
                Reg::StoreAlign(accH + ro + 256, a2, m);
                Reg::StoreAlign(accH + ro + 384, a3, m);
                Reg::StoreAlign(accH + ro + 512, a4, m);
                Reg::StoreAlign(accH + ro + 640, a5, m);
                Reg::StoreAlign(accH + ro + 768, a6, m);
                Reg::StoreAlign(accH + ro + 896, a7, m);
            }
        }
        vectorDone();
    }
}

// 4-GROUP FUSED 128-wide FP16 FMA dequant for M=16 SymW4_B128 projectAP!
// Holds accumulator in vector register across ALL 4 groups (F0..F3 = 32 KiB) -> 1 UB write (8 KiB) per 256 Cube cyc!
// Single base pointer `ubH` -> zero PUSH_PB spills!
template <bool AddPart, bool MulSc>
__aicore__ __attribute__((always_inline)) inline void dequantM16_4G_Finish_F16(Core& c, U fixBaseOff, U scHOff,
                                                                               U accHOff, U partOff, U sc2HOff)
{
    auto f0H = reinterpret_cast<Halves>(c.ptr(fixBaseOff));
    auto scH = reinterpret_cast<Halves>(c.ptr(scHOff));
    auto accH = reinterpret_cast<Halves>(c.ptr(accHOff));
    if constexpr (!AddPart && !MulSc) {
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0a, s0b, s1a, s1b, s2a, s2b, s3a, s3b, p, a;
            Reg::LoadAlign(s0a, scH + 0);
            Reg::LoadAlign(s0b, scH + 128);
            Reg::LoadAlign(s1a, scH + 256);
            Reg::LoadAlign(s1b, scH + 384);
            Reg::LoadAlign(s2a, scH + 512);
            Reg::LoadAlign(s2b, scH + 640);
            Reg::LoadAlign(s3a, scH + 768);
            Reg::LoadAlign(s3b, scH + 896);
#pragma nounroll
            for (U r = 0; r < 16; ++r) {
                U ro = r * 256;
                Reg::LoadAlign(p, f0H + ro);
                Reg::Mul(a, p, s0a, m);
                Reg::LoadAlign(p, f0H + 4096 + ro);
                Reg::Mula(a, p, s1a, m);
                Reg::LoadAlign(p, f0H + 8192 + ro);
                Reg::Mula(a, p, s2a, m);
                Reg::LoadAlign(p, f0H + 12288 + ro);
                Reg::Mula(a, p, s3a, m);
                Reg::StoreAlign(accH + ro, a, m);
                Reg::LoadAlign(p, f0H + ro + 128);
                Reg::Mul(a, p, s0b, m);
                Reg::LoadAlign(p, f0H + 4096 + ro + 128);
                Reg::Mula(a, p, s1b, m);
                Reg::LoadAlign(p, f0H + 8192 + ro + 128);
                Reg::Mula(a, p, s2b, m);
                Reg::LoadAlign(p, f0H + 12288 + ro + 128);
                Reg::Mula(a, p, s3b, m);
                Reg::StoreAlign(accH + ro + 128, a, m);
            }
        }
        vectorDone();
    } else if constexpr (AddPart && !MulSc) {
        auto partH = reinterpret_cast<Halves>(c.ptr(partOff));
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0a, s0b, s1a, s1b, s2a, s2b, s3a, s3b, p, a;
            Reg::LoadAlign(s0a, scH + 0);
            Reg::LoadAlign(s0b, scH + 128);
            Reg::LoadAlign(s1a, scH + 256);
            Reg::LoadAlign(s1b, scH + 384);
            Reg::LoadAlign(s2a, scH + 512);
            Reg::LoadAlign(s2b, scH + 640);
            Reg::LoadAlign(s3a, scH + 768);
            Reg::LoadAlign(s3b, scH + 896);
#pragma nounroll
            for (U r = 0; r < 16; ++r) {
                U ro = r * 256;
                Reg::LoadAlign(a, partH + ro);
                Reg::LoadAlign(p, f0H + ro);
                Reg::Mula(a, p, s0a, m);
                Reg::LoadAlign(p, f0H + 4096 + ro);
                Reg::Mula(a, p, s1a, m);
                Reg::LoadAlign(p, f0H + 8192 + ro);
                Reg::Mula(a, p, s2a, m);
                Reg::LoadAlign(p, f0H + 12288 + ro);
                Reg::Mula(a, p, s3a, m);
                Reg::StoreAlign(accH + ro, a, m);
                Reg::LoadAlign(a, partH + ro + 128);
                Reg::LoadAlign(p, f0H + ro + 128);
                Reg::Mula(a, p, s0b, m);
                Reg::LoadAlign(p, f0H + 4096 + ro + 128);
                Reg::Mula(a, p, s1b, m);
                Reg::LoadAlign(p, f0H + 8192 + ro + 128);
                Reg::Mula(a, p, s2b, m);
                Reg::LoadAlign(p, f0H + 12288 + ro + 128);
                Reg::Mula(a, p, s3b, m);
                Reg::StoreAlign(accH + ro + 128, a, m);
            }
        }
        vectorDone();
    } else {
        auto partH = reinterpret_cast<Halves>(c.ptr(partOff));
        auto sc2H = reinterpret_cast<Halves>(c.ptr(sc2HOff));
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0a, s0b, s1a, s1b, s2a, s2b, s3a, s3b, p, a;
            Reg::LoadAlign(s0a, scH + 0);
            Reg::LoadAlign(s0b, scH + 128);
            Reg::LoadAlign(s1a, scH + 256);
            Reg::LoadAlign(s1b, scH + 384);
            Reg::LoadAlign(s2a, scH + 512);
            Reg::LoadAlign(s2b, scH + 640);
            Reg::LoadAlign(s3a, scH + 768);
            Reg::LoadAlign(s3b, scH + 896);
#pragma nounroll
            for (U r = 0; r < 16; ++r) {
                half sc = sc2H[r];
                U ro = r * 256;
                Reg::LoadAlign(a, partH + ro);
                Reg::LoadAlign(p, f0H + ro);
                Reg::Mula(a, p, s0a, m);
                Reg::LoadAlign(p, f0H + 4096 + ro);
                Reg::Mula(a, p, s1a, m);
                Reg::LoadAlign(p, f0H + 8192 + ro);
                Reg::Mula(a, p, s2a, m);
                Reg::LoadAlign(p, f0H + 12288 + ro);
                Reg::Mula(a, p, s3a, m);
                Reg::Muls(a, a, sc, m);
                Reg::StoreAlign(accH + ro, a, m);
                Reg::LoadAlign(a, partH + ro + 128);
                Reg::LoadAlign(p, f0H + ro + 128);
                Reg::Mula(a, p, s0b, m);
                Reg::LoadAlign(p, f0H + 4096 + ro + 128);
                Reg::Mula(a, p, s1b, m);
                Reg::LoadAlign(p, f0H + 8192 + ro + 128);
                Reg::Mula(a, p, s2b, m);
                Reg::LoadAlign(p, f0H + 12288 + ro + 128);
                Reg::Mula(a, p, s3b, m);
                Reg::Muls(a, a, sc, m);
                Reg::StoreAlign(accH + ro + 128, a, m);
            }
        }
        vectorDone();
    }
}

// 128-wide FP16 FMA dequant for M=32 W8_G256 / SymW4_B128 (1-row non-interleaved alternates UB R/W cleanly with FIX!).
template <bool FirstAcc>
__aicore__ __attribute__((always_inline)) inline void dequantM32_G1_F16(Core& c, U fixOff, U scHOff, U accHOff)
{
    auto fixH = reinterpret_cast<Halves>(c.ptr(fixOff));
    auto scH = reinterpret_cast<Halves>(c.ptr(scHOff));
    auto accH = reinterpret_cast<Halves>(c.ptr(accHOff));
    __VEC_SCOPE__
    {
        U n = 128;
        Mask m = Reg::UpdateMask<half>(n);
        HVec s0, s1, p0, p1, a0, a1;
        Reg::LoadAlign(s0, scH);
        Reg::LoadAlign(s1, scH + 128);
#pragma nounroll
        for (U r = 0; r < 32; ++r) {
            U ro = r * 256;
            if constexpr (FirstAcc) {
                Reg::LoadAlign(p0, fixH + ro);
                Reg::Mul(a0, p0, s0, m);
                Reg::StoreAlign(accH + ro, a0, m);
                Reg::LoadAlign(p1, fixH + ro + 128);
                Reg::Mul(a1, p1, s1, m);
                Reg::StoreAlign(accH + ro + 128, a1, m);
            } else {
                Reg::LoadAlign(a0, accH + ro);
                Reg::LoadAlign(p0, fixH + ro);
                Reg::Mula(a0, p0, s0, m);
                Reg::StoreAlign(accH + ro, a0, m);
                Reg::LoadAlign(a1, accH + ro + 128);
                Reg::LoadAlign(p1, fixH + ro + 128);
                Reg::Mula(a1, p1, s1, m);
                Reg::StoreAlign(accH + ro + 128, a1, m);
            }
        }
    }
    vectorDone();
}

// Fused g=3 epilogue for M=32 SymW4_B128: acc = (acc + fix*s + part) * sc2H in 1 VF!
template <bool AddPart, bool MulSc>
__aicore__ __attribute__((always_inline)) inline void dequantM32_G3_Finish_F16(Core& c, U fixOff, U scHOff, U accHOff,
                                                                               U partOff, U sc2HOff)
{
    auto fixH = reinterpret_cast<Halves>(c.ptr(fixOff));
    auto scH = reinterpret_cast<Halves>(c.ptr(scHOff));
    auto accH = reinterpret_cast<Halves>(c.ptr(accHOff));
    if constexpr (!AddPart && !MulSc) {
        dequantM32_G1_F16<false>(c, fixOff, scHOff, accHOff);
    } else if constexpr (AddPart && !MulSc) {
        auto partH = reinterpret_cast<Halves>(c.ptr(partOff));
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0, s1, p, a, q;
            Reg::LoadAlign(s0, scH);
            Reg::LoadAlign(s1, scH + 128);
#pragma nounroll
            for (U r = 0; r < 32; ++r) {
                U ro = r * 256;
                Reg::LoadAlign(a, accH + ro);
                Reg::LoadAlign(p, fixH + ro);
                Reg::Mula(a, p, s0, m);
                Reg::LoadAlign(q, partH + ro);
                Reg::Add(a, a, q, m);
                Reg::StoreAlign(accH + ro, a, m);
                Reg::LoadAlign(a, accH + ro + 128);
                Reg::LoadAlign(p, fixH + ro + 128);
                Reg::Mula(a, p, s1, m);
                Reg::LoadAlign(q, partH + ro + 128);
                Reg::Add(a, a, q, m);
                Reg::StoreAlign(accH + ro + 128, a, m);
            }
        }
        vectorDone();
    } else if constexpr (!AddPart && MulSc) {
        auto sc2H = reinterpret_cast<Halves>(c.ptr(sc2HOff));
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0, s1, p, a;
            Reg::LoadAlign(s0, scH);
            Reg::LoadAlign(s1, scH + 128);
#pragma nounroll
            for (U r = 0; r < 32; ++r) {
                half sc = sc2H[r];
                U ro = r * 256;
                Reg::LoadAlign(a, accH + ro);
                Reg::LoadAlign(p, fixH + ro);
                Reg::Mula(a, p, s0, m);
                Reg::Muls(a, a, sc, m);
                Reg::StoreAlign(accH + ro, a, m);
                Reg::LoadAlign(a, accH + ro + 128);
                Reg::LoadAlign(p, fixH + ro + 128);
                Reg::Mula(a, p, s1, m);
                Reg::Muls(a, a, sc, m);
                Reg::StoreAlign(accH + ro + 128, a, m);
            }
        }
        vectorDone();
    } else {
        auto partH = reinterpret_cast<Halves>(c.ptr(partOff));
        auto sc2H = reinterpret_cast<Halves>(c.ptr(sc2HOff));
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0, s1, p, a, q;
            Reg::LoadAlign(s0, scH);
            Reg::LoadAlign(s1, scH + 128);
#pragma nounroll
            for (U r = 0; r < 32; ++r) {
                half sc = sc2H[r];
                U ro = r * 256;
                Reg::LoadAlign(a, accH + ro);
                Reg::LoadAlign(p, fixH + ro);
                Reg::Mula(a, p, s0, m);
                Reg::LoadAlign(q, partH + ro);
                Reg::Add(a, a, q, m);
                Reg::Muls(a, a, sc, m);
                Reg::StoreAlign(accH + ro, a, m);
                Reg::LoadAlign(a, accH + ro + 128);
                Reg::LoadAlign(p, fixH + ro + 128);
                Reg::Mula(a, p, s1, m);
                Reg::LoadAlign(q, partH + ro + 128);
                Reg::Add(a, a, q, m);
                Reg::Muls(a, a, sc, m);
                Reg::StoreAlign(accH + ro + 128, a, m);
            }
        }
        vectorDone();
    }
}

// =========================================================================
// 128-WIDE FP16 FMA DEQUANT FOR M=64 SymW4_B128 projectAP!
// - 1 group of M=64 x N=256 = ONLY 128 VMULA.f16 cycles (vs 256 Cube cycles -> 100% HIDDEN!)
// - Anti-overflow law: NO xScale multiplication during g=0..14 (AccH = W @ x_q8 << 65,504!).
// - On LastG (g==15): multiplies AccH by SC2H[r] ONCE (exact FP16 AP output in-place at AccH!).
// =========================================================================
template <bool FirstG, bool LastG>
__aicore__ __attribute__((always_inline)) inline void dequantM64_G1_F16(Core& c, U fixOff, U scHOff, U accHOff,
                                                                        U sc2HOff)
{
    auto fixH = reinterpret_cast<Halves>(c.ptr(fixOff));
    auto scH = reinterpret_cast<Halves>(c.ptr(scHOff));
    auto accH = reinterpret_cast<Halves>(c.ptr(accHOff));
    if constexpr (FirstG) {
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0, s1, p0, p1, p2, p3;
            Reg::LoadAlign(s0, scH);
            Reg::LoadAlign(s1, scH + 128);
#pragma nounroll
            for (U r2 = 0; r2 < 32; ++r2) {
                U ro = r2 * 512;
                Reg::LoadAlign(p0, fixH + ro);
                Reg::LoadAlign(p1, fixH + ro + 128);
                Reg::Mul(p0, p0, s0, m);
                Reg::LoadAlign(p2, fixH + ro + 256);
                Reg::Mul(p1, p1, s1, m);
                Reg::LoadAlign(p3, fixH + ro + 384);
                Reg::StoreAlign(accH + ro, p0, m);
                Reg::Mul(p2, p2, s0, m);
                Reg::StoreAlign(accH + ro + 128, p1, m);
                Reg::Mul(p3, p3, s1, m);
                Reg::StoreAlign(accH + ro + 256, p2, m);
                Reg::StoreAlign(accH + ro + 384, p3, m);
            }
        }
        vectorDone();
    } else if constexpr (!LastG) {
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0, s1, p0, p1, p2, p3, a0, a1, a2, a3;
            Reg::LoadAlign(s0, scH);
            Reg::LoadAlign(s1, scH + 128);
#pragma nounroll
            for (U r2 = 0; r2 < 32; ++r2) {
                U ro = r2 * 512;
                Reg::LoadAlign(a0, accH + ro);
                Reg::LoadAlign(p0, fixH + ro);
                Reg::LoadAlign(a1, accH + ro + 128);
                Reg::LoadAlign(p1, fixH + ro + 128);
                Reg::Mula(a0, p0, s0, m);
                Reg::LoadAlign(a2, accH + ro + 256);
                Reg::LoadAlign(p2, fixH + ro + 256);
                Reg::Mula(a1, p1, s1, m);
                Reg::LoadAlign(a3, accH + ro + 384);
                Reg::LoadAlign(p3, fixH + ro + 384);
                Reg::StoreAlign(accH + ro, a0, m);
                Reg::Mula(a2, p2, s0, m);
                Reg::StoreAlign(accH + ro + 128, a1, m);
                Reg::Mula(a3, p3, s1, m);
                Reg::StoreAlign(accH + ro + 256, a2, m);
                Reg::StoreAlign(accH + ro + 384, a3, m);
            }
        }
        vectorDone();
    } else {
        auto sc2H = reinterpret_cast<Halves>(c.ptr(sc2HOff));
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0, s1, p0, p1, p2, p3, a0, a1, a2, a3;
            Reg::LoadAlign(s0, scH);
            Reg::LoadAlign(s1, scH + 128);
#pragma nounroll
            for (U r2 = 0; r2 < 32; ++r2) {
                half scA = sc2H[r2 * 2];
                half scB = sc2H[r2 * 2 + 1];
                U ro = r2 * 512;
                Reg::LoadAlign(a0, accH + ro);
                Reg::LoadAlign(p0, fixH + ro);
                Reg::LoadAlign(a1, accH + ro + 128);
                Reg::LoadAlign(p1, fixH + ro + 128);
                Reg::Mula(a0, p0, s0, m);
                Reg::Mula(a1, p1, s1, m);
                Reg::LoadAlign(a2, accH + ro + 256);
                Reg::LoadAlign(p2, fixH + ro + 256);
                Reg::Muls(a0, a0, scA, m);
                Reg::Muls(a1, a1, scA, m);
                Reg::LoadAlign(a3, accH + ro + 384);
                Reg::LoadAlign(p3, fixH + ro + 384);
                Reg::StoreAlign(accH + ro, a0, m);
                Reg::Mula(a2, p2, s0, m);
                Reg::StoreAlign(accH + ro + 128, a1, m);
                Reg::Mula(a3, p3, s1, m);
                Reg::Muls(a2, a2, scB, m);
                Reg::Muls(a3, a3, scB, m);
                Reg::StoreAlign(accH + ro + 256, a2, m);
                Reg::StoreAlign(accH + ro + 384, a3, m);
            }
        }
        vectorDone();
    }
}

// Variant for Wave-6G/8 continuous F0/F1 hidden-MTE3 projectAP: 2-row interleaved LastG writing to `outHOff`!
__aicore__ __attribute__((always_inline)) inline void dequantM64_G1_F16_LastTo(Core& c, U fixOff, U scHOff, U accHOff,
                                                                               U outHOff, U sc2HOff)
{
    auto ubH = reinterpret_cast<Halves>(c.ptr(0));
    auto scH = reinterpret_cast<Halves>(c.ptr(scHOff));
    auto sc2H = reinterpret_cast<Halves>(c.ptr(sc2HOff));
    U fBase = fixOff >> 1;
    U aBase = accHOff >> 1;
    U oBase = outHOff >> 1;
    __VEC_SCOPE__
    {
        U n = 128;
        Mask m = Reg::UpdateMask<half>(n);
        HVec s0, s1, p0, p1, p2, p3, a0, a1, a2, a3;
        Reg::LoadAlign(s0, scH);
        Reg::LoadAlign(s1, scH + 128);
#pragma nounroll
        for (U r2 = 0; r2 < 32; ++r2) {
            HVec scA, scB;
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(scA, sc2H + r2 * 2);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(scB, sc2H + r2 * 2 + 1);
            U ro = r2 * 512;
            Reg::LoadAlign(a0, ubH + aBase + ro);
            Reg::LoadAlign(p0, ubH + fBase + ro);
            Reg::LoadAlign(a1, ubH + aBase + ro + 128);
            Reg::LoadAlign(p1, ubH + fBase + ro + 128);
            Reg::Mula(a0, p0, s0, m);
            Reg::Mula(a1, p1, s1, m);
            Reg::LoadAlign(a2, ubH + aBase + ro + 256);
            Reg::LoadAlign(p2, ubH + fBase + ro + 256);
            Reg::Mul(a0, a0, scA, m);
            Reg::Mul(a1, a1, scA, m);
            Reg::LoadAlign(a3, ubH + aBase + ro + 384);
            Reg::LoadAlign(p3, ubH + fBase + ro + 384);
            Reg::StoreAlign(ubH + oBase + ro, a0, m);
            Reg::Mula(a2, p2, s0, m);
            Reg::StoreAlign(ubH + oBase + ro + 128, a1, m);
            Reg::Mula(a3, p3, s1, m);
            Reg::Mul(a2, a2, scB, m);
            Reg::Mul(a3, a3, scB, m);
            Reg::StoreAlign(ubH + oBase + ro + 256, a2, m);
            Reg::StoreAlign(ubH + oBase + ro + 384, a3, m);
        }
    }
    vectorDone();
}

// =========================================================================
// 128-WIDE FP16 M=64 2-GROUP W8_G256 SPAN (FOR downProject & pleProjectSuper)!
// L0C[0/1] (2 x 64 KiB) + FIX[0/1] (2 x 32 KiB) overlapped with 128-wide VMULA.f16!
// UB: [0..32K) AccH (M=64 x 256 FP16), [32..64K) FIX0, [64..96K) FIX1, [96..97K) scH.
// =========================================================================
template <bool FirstSpan>
__aicore__ inline void spanW8_M64_F16(Core& c, U panel, U pitch16, U row16, U weights, U scales)
{
    constexpr U fix0Off = 32 * KiB, fix1Off = 64 * KiB, scHOff = 96 * KiB;
    c.pull(scHOff, scales, 1024);
    auto ca = reinterpret_cast<__ca__ uint8_t*>(c.a.GetPhyAddr());
    auto cb = reinterpret_cast<__cb__ uint8_t*>(c.b.GetPhyAddr());
    auto cc = reinterpret_cast<__cc__ int32_t*>(c.c.GetPhyAddr());
    auto xa = reinterpret_cast<__ca__ int8_t*>(ca);
    auto yb = reinterpret_cast<__cb__ int8_t*>(cb);
    auto fix0H = reinterpret_cast<Halves>(c.ptr(fix0Off));
    auto fix1H = reinterpret_cast<Halves>(c.ptr(fix1Off));

    // Load M=64 x K=512 (32 KiB = 4 parts x 4 r16 tiles) into L0A!
    edge<HardEvent::V_MTE1>();
    for (U part = 0; part < 4; ++part)
        for (U r = 0; r < 4; ++r)
            load_cbuf_to_ca(ca + part * 8192 + r * 2048, c.cache(panel + (part * 4 * pitch16 + row16 + r) * 512), 0, 4,
                            pitch16, 0, 0, inc);
    // Group 0 -> L0C[0] (64 KiB) -> FIX0 (32 KiB)
    load_cbuf_to_cb(cb, c.cache(weights), 0, 128, 1, 0, 0, inc);
    edge<HardEvent::MTE1_M>();
    mad(cc, xa + 0, yb, 64, 128, 256, 0, 0, 0, false, false, true);
    mad(cc, xa + 8192, yb + 32768, 64, 128, 256, 0, 0, 0, false, false, false);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    set_fpc(0ULL);
    copy_matrix_cc_to_ub(fix0H, cc, 0, 256, 64, 256, 64, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false,
                         false, false, false);
    set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
    SetFlag<HardEvent::V_MTE1>(7);
    WaitFlag<HardEvent::V_MTE1>(7);
    edge<HardEvent::FIX_M>();

    // Overlap Group 1 (L0B + L0C[1]) with Group 0 Vector dequant!
    load_cbuf_to_cb(cb, c.cache(weights + 65536), 0, 128, 1, 0, 0, inc);
    edge<HardEvent::MTE1_M>();
    mad(cc + 16384, xa + 16384, yb, 64, 128, 256, 0, 0, 0, false, false, true);
    mad(cc + 16384, xa + 24576, yb + 32768, 64, 128, 256, 0, 0, 0, false, false, false);
    SetFlag<HardEvent::M_FIX>(1);

    dequantM64_G1_F16<FirstSpan, false>(c, fix0Off, scHOff, 0, 0);

    WaitFlag<HardEvent::M_FIX>(1);
    set_fpc(0ULL);
    copy_matrix_cc_to_ub(fix1H, cc + 16384, 0, 256, 64, 256, 64, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0,
                         false, false, false, false);
    set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
    SetFlag<HardEvent::V_MTE1>(7);
    WaitFlag<HardEvent::V_MTE1>(7);
    edge<HardEvent::FIX_M>();

    dequantM64_G1_F16<false, false>(c, fix1Off, scHOff + 512, 0, 0);
}

} // namespace pf70hc
#endif
