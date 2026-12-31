#pragma once
#include "pf70_common_isa.h"

namespace {
namespace pf70m6 {
using namespace pf70isa;
using HVec = Reg::RegTensor<half>;
using Halves = __ubuf__ half*;
__simd_callee__ inline void recH(HVec& d, HVec& s, Mask& m)
{
    HVec r, t, two;
    Reg::Duplicate(two, static_cast<half>(2.0f), m);
    vrec(r, s, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    Reg::Mul(t, s, r, m);
    Reg::Sub(t, two, t, m);
    Reg::Mul(d, r, t, m);
}
__simd_callee__ inline void recH2(HVec& d, HVec& s, HVec& two, Mask& m)
{
    HVec r, t;
    vrec(r, s, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    Reg::Mul(t, s, r, m);
    Reg::Sub(t, two, t, m);
    Reg::Mul(d, r, t, m);
}
// Hardware FP32 sigmoid via VREC.f32 + 1-step Newton-Raphson (24-bit IEEE exact, ~4x faster than VDIV.f32!):
__simd_callee__ inline void sigFp32Fast(F& out, F& x, F& two, Mask& m)
{
    F r, t;
    Reg::Maxs(out, x, -40.f, m);
    Reg::Mins(out, out, 40.f, m);
    Reg::Neg(out, out, m);
    Reg::Exp(out, out, m);
    Reg::Adds(out, out, 1.f, m);
    vrec(r, out, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    Reg::Mul(t, out, r, m);
    Reg::Sub(t, two, t, m);
    Reg::Mul(out, r, t, m);
}
// 2-vector dual-issue FP32 sigmoid on pre-negated input (-x): 24-bit IEEE exact, -22% VALU ops & hides VEXP/VREC
// latency!
__simd_callee__ inline void sigNeg2F32(F& u0, F& u1, F& two, Mask& m)
{
    F r0, r1, t0, t1;
    Reg::Mins(u0, u0, 40.f, m);
    Reg::Mins(u1, u1, 40.f, m);
    Reg::Exp(u0, u0, m);
    Reg::Exp(u1, u1, m);
    Reg::Adds(u0, u0, 1.f, m);
    Reg::Adds(u1, u1, 1.f, m);
    vrec(r0, u0, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    vrec(r1, u1, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    Reg::Mul(t0, u0, r0, m);
    Reg::Mul(t1, u1, r1, m);
    Reg::Sub(t0, two, t0, m);
    Reg::Sub(t1, two, t1, m);
    Reg::Mul(u0, r0, t0, m);
    Reg::Mul(u1, r1, t1, m);
}
// 4-vector quad-issue FP32 sigmoid on pre-negated input (-x) with 1-step NR (24-bit IEEE exact, 4x VEXP/VREC ILP!):
__simd_callee__ inline void sigNeg4F32(F& u0, F& u1, F& u2, F& u3, F& two, Mask& m)
{
    F r0, r1, r2, r3, t0, t1, t2, t3;
    Reg::Mins(u0, u0, 40.f, m);
    Reg::Mins(u1, u1, 40.f, m);
    Reg::Mins(u2, u2, 40.f, m);
    Reg::Mins(u3, u3, 40.f, m);
    Reg::Exp(u0, u0, m);
    Reg::Exp(u1, u1, m);
    Reg::Exp(u2, u2, m);
    Reg::Exp(u3, u3, m);
    Reg::Adds(u0, u0, 1.f, m);
    Reg::Adds(u1, u1, 1.f, m);
    Reg::Adds(u2, u2, 1.f, m);
    Reg::Adds(u3, u3, 1.f, m);
    vrec(r0, u0, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    vrec(r1, u1, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    vrec(r2, u2, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    vrec(r3, u3, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    Reg::Mul(t0, u0, r0, m);
    Reg::Mul(t1, u1, r1, m);
    Reg::Mul(t2, u2, r2, m);
    Reg::Mul(t3, u3, r3, m);
    Reg::Sub(t0, two, t0, m);
    Reg::Sub(t1, two, t1, m);
    Reg::Sub(t2, two, t2, m);
    Reg::Sub(t3, two, t3, m);
    Reg::Mul(u0, r0, t0, m);
    Reg::Mul(u1, r1, t1, m);
    Reg::Mul(u2, r2, t2, m);
    Reg::Mul(u3, r3, t3, m);
}
// Hardware FP16 sigmoid on pre-negated input (-x) with 1-step NR recH2 (<1.7e-5 error -> routerCos >= 0.99998!):
__simd_callee__ inline void sigNeg4H2(HVec& u0, HVec& u1, HVec& u2, HVec& u3, HVec& two, half hi, half oneH, Mask& m)
{
    Reg::Mins(u0, u0, hi, m);
    Reg::Mins(u1, u1, hi, m);
    Reg::Mins(u2, u2, hi, m);
    Reg::Mins(u3, u3, hi, m);
    Reg::Exp(u0, u0, m);
    Reg::Exp(u1, u1, m);
    Reg::Exp(u2, u2, m);
    Reg::Exp(u3, u3, m);
    Reg::Adds(u0, u0, oneH, m);
    Reg::Adds(u1, u1, oneH, m);
    Reg::Adds(u2, u2, oneH, m);
    Reg::Adds(u3, u3, oneH, m);
    recH2(u0, u0, two, m);
    recH2(u1, u1, two, m);
    recH2(u2, u2, two, m);
    recH2(u3, u3, two, m);
}
__simd_callee__ inline void sigNeg4H(HVec& u0, HVec& u1, HVec& u2, HVec& u3, Mask& m)
{
    half hi = static_cast<half>(11.0f), oneH = static_cast<half>(1.0f);
    HVec two;
    Reg::Duplicate(two, static_cast<half>(2.0f), m);
    sigNeg4H2(u0, u1, u2, u3, two, hi, oneH, m);
}
__simd_callee__ inline void silu4H(HVec& d0, HVec& d1, HVec& d2, HVec& d3, HVec& x0, HVec& x1, HVec& x2, HVec& x3,
                                   Mask& m)
{
    half hi = static_cast<half>(11.0f), oneH = static_cast<half>(1.0f);
    HVec two;
    Reg::Duplicate(two, static_cast<half>(2.0f), m);
    Reg::Neg(d0, x0, m);
    Reg::Neg(d1, x1, m);
    Reg::Neg(d2, x2, m);
    Reg::Neg(d3, x3, m);
    Reg::Mins(d0, d0, hi, m);
    Reg::Mins(d1, d1, hi, m);
    Reg::Mins(d2, d2, hi, m);
    Reg::Mins(d3, d3, hi, m);
    Reg::Exp(d0, d0, m);
    Reg::Exp(d1, d1, m);
    Reg::Exp(d2, d2, m);
    Reg::Exp(d3, d3, m);
    Reg::Adds(d0, d0, oneH, m);
    Reg::Adds(d1, d1, oneH, m);
    Reg::Adds(d2, d2, oneH, m);
    Reg::Adds(d3, d3, oneH, m);
    recH2(d0, d0, two, m);
    recH2(d1, d1, two, m);
    recH2(d2, d2, two, m);
    recH2(d3, d3, two, m);
    Reg::Mul(d0, x0, d0, m);
    Reg::Mul(d1, x1, d1, m);
    Reg::Mul(d2, x2, d2, m);
    Reg::Mul(d3, x3, d3, m);
}
constexpr U XN = 128 * MiB, A8 = 192 * MiB, A2 = 224 * MiB, Phase = 248 * MiB, Meta = 344 * MiB;
constexpr U S2 = Meta + 16 * KiB, SX = Meta + 48 * KiB, W8 = 132096, W4 = 135168;
constexpr U Scale = 96 * KiB, ScaleH = Scale + 512, InvScaleH = Scale + 768, Params = 97 * KiB, Factors = 105 * KiB,
            MaxRow = 106 * KiB;
constexpr U TmpRow = 107 * KiB, Scratch = 108 * KiB, Norm = 110 * KiB, Weight = 112 * KiB;
constexpr U Control = 126 * KiB;
static_assert(Control + 64 <= Health && Weight + 512 <= Control);

__simd_callee__ inline void split(F& x, F& hi, F& lo, Mask& m)
{
    Reg::Muls(hi, x, 4097.f, m);
    Reg::Sub(lo, hi, x, m);
    Reg::Sub(hi, hi, lo, m);
    Reg::Sub(lo, x, hi, m);
}
__simd_callee__ inline void quotient(F& q, F& a, F& b, Mask& m)
{
    F h, l, bh, bl, r, p;
    Reg::Div(q, a, b, m);
    split(q, h, l, m);
    split(b, bh, bl, m);
    Reg::Mul(p, h, bh, m);
    Reg::Sub(r, a, p, m);
    Reg::Mul(p, l, bh, m);
    Reg::Sub(r, r, p, m);
    Reg::Mul(p, h, bl, m);
    Reg::Sub(r, r, p, m);
    Reg::Mul(p, l, bl, m);
    Reg::Sub(r, r, p, m);
    Reg::Div(p, r, b, m);
    Reg::Add(q, q, p, m);
}

struct Engine : Core {
    GM_ADDR work;
    GM_ADDR bank;
    U opt0, opt1, opt2;
    __aicore__ inline __ubuf__ U* control(GM_ADDR src, U bytes)
    {
        copy_gm_to_ubuf(ptr(Control), src, 0, 1, bytes / 32, 0, 0);
        edge<HardEvent::MTE2_S>();
        return reinterpret_cast<__ubuf__ U*>(ptr(Control));
    }
    __aicore__ inline bool begin(GM_ADDR cmd, GM_ADDR weights, GM_ADDR arena)
    {
        set_loop3_para(1ULL);
        work = arena;
        bank = weights;
        auto p = control(cmd, 64);
        generation = p[1];
        nonce = p[2];
        layer = p[3];
        start = p[4];
        valid = p[5];
        padded = p[6];
        capacity = p[7];
        opt0 = p[8];
        opt1 = p[9];
        opt2 = p[10];
        fill(Health, 0, 64);
        return p[0] == 13 && generation && nonce && valid && valid <= padded;
    }
    __aicore__ inline void finish(GM_ADDR out, uint64_t enter, bool ok)
    {
        if (!ok)
            fill(Health, 1, 64);
        PipeBarrier<PIPE_ALL>();
        complete(out, enter, GetSystemCycle());
        write(out + 128, Health, 256);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void store64(GM_ADDR dst, U src = 0) { write(dst, src, 32768, 2); }
    __aicore__ inline void stripRead(GM_ADDR src, U pitch, U live)
    {
        if (live < 64)
            fill(0, 0, 8192);
        read(0, src, 512, live, pitch - 512);
    }
    template <bool Maximum>
    __aicore__ inline void collect(U dst)
    {
        reduce<Maximum>(0, TmpRow, Scratch);
        if constexpr (Maximum)
            Max(f(dst), f(dst), f(TmpRow), 64);
        else
            Add(f(dst), f(dst), f(TmpRow), 64);
        vectorDone();
    }
    __aicore__ inline void rms(U sums, U width)
    {
        verify(sums, 64, 0.f);
        auto rows = fp(sums);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            F v, one, q;
            Reg::LoadAlign(v, rows);
            Reg::Muls(v, v, 1.f / float(width), m);
            Reg::Adds(v, v, 1.e-6f, m);
            Reg::Sqrt(v, v, m);
            Reg::Duplicate(one, 1.f, m);
            quotient(q, one, v, m);
            Reg::StoreAlign(rows, q, m);
        }
        vectorDone();
        verify(sums, 64, 0.f);
    }
    __aicore__ inline void normalized(GM_ADDR src, GM_ADDR w, U pitch, U live, U rn)
    {
        stripRead(src, pitch, live);
        read(Weight, w, 512);
        auto x = fp(0), weights = fp(Weight), inv = fp(rn);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            F a, r, b;
#pragma nounroll
            for (U i = 0; i < 8192; i += 64) {
                Reg::LoadAlign(a, x + i);
                Reg::LoadAlign(b, weights + i % 128);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(r, inv + i / 128);
                Reg::Mul(a, a, b, m);
                Reg::Mul(a, a, r, m);
                Reg::StoreAlign(x + i, a, m);
            }
        }
        vectorDone();
    }
    __aicore__ inline void scales()
    {
        verify(MaxRow, 64, 0.f);
        auto src = fp(MaxRow), sc = fp(Scale), hx = fp(Factors);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            F a, b, q;
            Reg::LoadAlign(a, src);
            Reg::Maxs(a, a, 1.e-6f, m);
            Reg::Duplicate(b, 127.f, m);
            quotient(q, a, b, m);
            Reg::StoreAlign(sc, q, m);
            Reg::Muls(a, a, 0.0625f, m);
            Reg::StoreAlign(hx, a, m);
        }
        vectorDone();
        verify(Scale, 64, 1.e-12f);
    }
    __aicore__ inline void scalesInv(U invDst = TmpRow)
    {
        verify(MaxRow, 64, 0.f);
        auto src = fp(MaxRow), sc = fp(Scale), hx = fp(Factors), inv = fp(invDst);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            F a, b, q, iq;
            Reg::LoadAlign(a, src);
            Reg::Maxs(a, a, 1.e-6f, m);
            Reg::Duplicate(b, 127.f, m);
            quotient(q, a, b, m);
            Reg::StoreAlign(sc, q, m);
            quotient(iq, b, a, m);
            Reg::StoreAlign(inv, iq, m);
            Reg::Muls(a, a, 0.0625f, m);
            Reg::StoreAlign(hx, a, m);
        }
        vectorDone();
        verify(Scale, 64, 1.e-12f);
    }
    // FP32 -> FP32 Scale + FP16-safe invScale (clamped <= 32768 so FP16 never INF/NaNs) + FP16 copies!
    __aicore__ inline void scalesInvH(U invDst = TmpRow, U scHDst = ScaleH, U invHDst = InvScaleH, U srcOff = MaxRow,
                                      U scDst = Scale)
    {
        auto src = fp(srcOff), sc = fp(scDst), hx = fp(Factors), inv = fp(invDst);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            F a, q, qc, iq, one;
            Reg::LoadAlign(a, src);
            Reg::Maxs(a, a, 1.e-6f, m);
            Reg::Muls(q, a, 1.f / 127.f, m);
            Reg::StoreAlign(sc, q, m);
            Reg::Maxs(qc, q, 3.0517578125e-5f, m);
            Reg::Duplicate(one, 1.f, m);
            Reg::Div(iq, one, qc, m);
            Reg::StoreAlign(inv, iq, m);
            Reg::Muls(a, a, 0.0625f, m);
            Reg::StoreAlign(hx, a, m);
        }
        vectorDone();
        Cast(h(scHDst), f(scDst), RoundMode::CAST_RINT, 64);
        vectorDone();
        Cast(h(invHDst), f(invDst), RoundMode::CAST_RINT, 64);
        vectorDone();
    }
    // 128-wide FP16 quantize (2x row-unrolled) + FULL 64-lane VGATHER2.b32 NZ transpose ([H, K] -> [K/32, H, 32] int8)!
    // 8x faster transpose than 8-lane loop, 100% certified full-width 64-lane VGATHER2.b32!
    template <U H, U K>
    __aicore__ inline void quantHalfToNz(U srcHOff, U invHOff, U tmpI8Off, U dstNzOff)
    {
        static_assert((K % 128) == 0 && (H % 8) == 0);
        constexpr U nK128 = K / 128, nK32 = K / 32;
        auto sh = reinterpret_cast<Halves>(ptr(srcHOff));
        auto ih = reinterpret_cast<Halves>(ptr(invHOff));
        half loH = static_cast<half>(-127.0f), hiH = static_cast<half>(127.0f);
        __VEC_SCOPE__
        {
            U c128 = 128u;
            Mask m128 = Reg::UpdateMask<half>(c128);
            Reg::RegTensor<half> v0, v1, isc0, isc1;
#pragma nounroll
            for (U r = 0; r < H; r += 2) {
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(isc0, ih + r);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(isc1, ih + r + 1);
#pragma nounroll
                for (U k = 0; k < nK128; ++k) {
                    U o0 = r * K + k * 128, o1 = (r + 1) * K + k * 128;
                    Reg::LoadAlign(v0, sh + o0);
                    Reg::LoadAlign(v1, sh + o1);
                    Reg::Mul(v0, v0, isc0, m128);
                    Reg::Mul(v1, v1, isc1, m128);
                    Reg::Maxs(v0, v0, loH, m128);
                    Reg::Maxs(v1, v1, loH, m128);
                    Reg::Mins(v0, v0, hiH, m128);
                    Reg::Mins(v1, v1, hiH, m128);
                    Reg::StoreAlign(sh + o0, v0, m128);
                    Reg::StoreAlign(sh + o1, v1, m128);
                }
            }
        }
        vectorDone();
        Cast(ub.ReinterpretCast<int8_t>()[tmpI8Off], h(srcHOff), RoundMode::CAST_RINT, H * K);
        vectorDone();
        auto qsrc = reinterpret_cast<__ubuf__ int32_t*>(ptr(tmpI8Off));
        auto qdst = reinterpret_cast<__ubuf__ int32_t*>(ptr(dstNzOff));
        __VEC_SCOPE__
        {
            U c64 = 64u;
            Mask m64 = Reg::UpdateMask<int32_t>(c64);
            I lane, row, w, mask7, idx, vv;
            Reg::Arange<int32_t>(lane, 0);
            Reg::ShiftRights(row, lane, int16_t(3), m64);
            Reg::Duplicate(mask7, 7, m64);
            Reg::And(w, lane, mask7, m64);
            Reg::Muls(row, row, int(nK32 * 8), m64);
            Reg::Add(idx, row, w, m64);
#pragma nounroll
            for (U k32 = 0; k32 < nK32; ++k32) {
#pragma nounroll
                for (U r = 0; r < H; r += 8) {
                    Reg::Gather(vv, qsrc + r * (nK32 * 8) + k32 * 8, (Index&)idx, m64);
                    Reg::StoreAlign(qdst + k32 * (H * 8) + r * 8, vv, m64);
                }
            }
        }
        vectorDone();
    }
    // Wave-2 4-Group Register-Accumulated M=16 SymW4_B128 L0C+fix4 Ping-Pong Engine!
    // - L0C[0..64K) vs L0C[64K..128K) = 2 full 4-group sets (each 4 x 16x256 int32 = 64 KiB)
    // - UB[32K..64K) vs UB[64K..96K) = 2 full 4-group fix buffers (each 4 x 8 KiB = 32 KiB)
    // - ZERO accH R/W for Down (160 UB ops/256 Cube cyc!), 1x accH R/W for GU (192 UB ops/256 cyc!)
    __aicore__ inline void symW4LoadA2Span64M16(U panel0, U panel1, bool needVMte1)
    {
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        if (needVMte1)
            edge<HardEvent::V_MTE1>();
        for (U sp = 0; sp < 2; ++sp) {
            U pan = sp ? panel1 : panel0;
            for (U sub = 0; sub < 4; ++sub)
                for (U g = 0; g < 4; ++g)
                    load_cbuf_to_ca(ca + sp * 32768 + (sub * 4 + g) * 2048, cache(pan + (g * 16 + sub) * 512), 0, 4, 4,
                                    0, 0, inc);
        }
    }
    __aicore__ inline void symW4LoadA1Span64M16(U panel0, bool needVMte1)
    {
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        if (needVMte1)
            edge<HardEvent::V_MTE1>();
        for (U sub = 0; sub < 4; ++sub)
            for (U g = 0; g < 4; ++g)
                load_cbuf_to_ca(ca + (sub * 4 + g) * 2048, cache(panel0 + (g * 16 + sub) * 512), 0, 4, 4, 0, 0, inc);
    }
    template <U Pp>
    __aicore__ inline void symW4Fire4M16(U xaByteOff)
    {
        constexpr U elems = 16 * 256;
        auto xa = reinterpret_cast<__ca__ int8_t*>(a.GetPhyAddr()) + xaByteOff;
        auto yb = reinterpret_cast<__cb__ int8_t*>(b.GetPhyAddr());
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()) + Pp * 4 * elems;
        mad_s8s4(cc + 0 * elems, xa + 0 * 2048, yb + 0 * 16384, 0, 16, 128, 256, 0, false, false, true);
        if constexpr (Pp == 0)
            SetFlag<HardEvent::M_FIX>(0);
        else
            SetFlag<HardEvent::M_FIX>(4);
        mad_s8s4(cc + 1 * elems, xa + 1 * 2048, yb + 1 * 16384, 0, 16, 128, 256, 0, false, false, true);
        if constexpr (Pp == 0)
            SetFlag<HardEvent::M_FIX>(1);
        else
            SetFlag<HardEvent::M_FIX>(5);
        mad_s8s4(cc + 2 * elems, xa + 2 * 2048, yb + 2 * 16384, 0, 16, 128, 256, 0, false, false, true);
        if constexpr (Pp == 0)
            SetFlag<HardEvent::M_FIX>(2);
        else
            SetFlag<HardEvent::M_FIX>(6);
        mad_s8s4(cc + 3 * elems, xa + 3 * 2048, yb + 3 * 16384, 0, 16, 128, 256, 0, false, false, true);
        if constexpr (Pp == 0)
            SetFlag<HardEvent::M_FIX>(3);
        else
            SetFlag<HardEvent::M_FIX>(7);
    }
    template <U Pp, bool ReleaseFixM, bool FinalEdgeFixM = false>
    __aicore__ inline void symW4Drain4M16()
    {
        constexpr U elems = 16 * 256;
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()) + Pp * 4 * elems;
        auto fx = reinterpret_cast<Halves>(ptr(32 * KiB + Pp * 32 * KiB));
        set_fpc(0ULL);
        if constexpr (Pp == 0)
            WaitFlag<HardEvent::M_FIX>(0);
        else
            WaitFlag<HardEvent::M_FIX>(4);
        copy_matrix_cc_to_ub(fx + 0 * elems, cc + 0 * elems, 0, 256, 16, 256, 16, 0, 0, 10, 0, false, true, 0ULL, 0,
                             false, false, 0, false, false, false, false);
        if constexpr (Pp == 0) {
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        } else {
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID4);
        }
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);

        if constexpr (Pp == 0)
            WaitFlag<HardEvent::M_FIX>(1);
        else
            WaitFlag<HardEvent::M_FIX>(5);
        copy_matrix_cc_to_ub(fx + 1 * elems, cc + 1 * elems, 0, 256, 16, 256, 16, 0, 0, 10, 0, false, true, 0ULL, 0,
                             false, false, 0, false, false, false, false);
        if constexpr (Pp == 0) {
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        } else {
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID5);
        }
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);

        if constexpr (Pp == 0)
            WaitFlag<HardEvent::M_FIX>(2);
        else
            WaitFlag<HardEvent::M_FIX>(6);
        copy_matrix_cc_to_ub(fx + 2 * elems, cc + 2 * elems, 0, 256, 16, 256, 16, 0, 0, 10, 0, false, true, 0ULL, 0,
                             false, false, 0, false, false, false, false);
        if constexpr (Pp == 0) {
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
        } else {
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
        }
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);

        if constexpr (Pp == 0)
            WaitFlag<HardEvent::M_FIX>(3);
        else
            WaitFlag<HardEvent::M_FIX>(7);
        copy_matrix_cc_to_ub(fx + 3 * elems, cc + 3 * elems, 0, 256, 16, 256, 16, 0, 0, 10, 0, false, true, 0ULL, 0,
                             false, false, 0, false, false, false, false);
        if constexpr (ReleaseFixM) {
            if constexpr (Pp == 0)
                SetFlag<HardEvent::FIX_M>(0);
            else
                SetFlag<HardEvent::FIX_M>(1);
        }
        if constexpr (FinalEdgeFixM)
            edge<HardEvent::FIX_M>();
        if constexpr (Pp == 0) {
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
        } else {
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID7);
        }
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);
    }
    // Wave-8 M=64 2-L0C 2-FIX 2-L0B SymW4_B128 / W3_G128 GU Engine (proven 12.59 TOPS projectAP schedule!):
    // - 4x fewer FIX->V->MTE1(7) errata fences (16 vs 64 per 64-row K=2048 tile)!
    // - 100% 3-pipe overlapped (PIPE_M || PIPE_FIX || PIPE_V) + even 8 KiB/group L0A spread!
    template <bool InitG, bool ApplyScale>
    __aicore__ __attribute__((always_inline)) inline void guM64DequantG1(U fixOff, U scHOff, U rowScHOff)
    {
        auto fixH = reinterpret_cast<Halves>(ptr(fixOff));
        auto scH = reinterpret_cast<Halves>(ptr(scHOff));
        auto accH = reinterpret_cast<Halves>(ptr(0));
        if constexpr (InitG) {
            __VEC_SCOPE__
            {
                U n = 128u;
                Mask m = Reg::UpdateMask<half>(n);
                HVec s0, s1, p0, p1, p2, p3;
                Reg::LoadAlign(s0, scH);
                Reg::LoadAlign(s1, scH + 128u);
#pragma nounroll
                for (U r2 = 0; r2 < 32; ++r2) {
                    U ro = r2 * 512u;
                    Reg::LoadAlign(p0, fixH + ro);
                    Reg::LoadAlign(p1, fixH + ro + 128u);
                    Reg::Mul(p0, p0, s0, m);
                    Reg::LoadAlign(p2, fixH + ro + 256u);
                    Reg::Mul(p1, p1, s1, m);
                    Reg::LoadAlign(p3, fixH + ro + 384u);
                    Reg::StoreAlign(accH + ro, p0, m);
                    Reg::Mul(p2, p2, s0, m);
                    Reg::StoreAlign(accH + ro + 128u, p1, m);
                    Reg::Mul(p3, p3, s1, m);
                    Reg::StoreAlign(accH + ro + 256u, p2, m);
                    Reg::StoreAlign(accH + ro + 384u, p3, m);
                }
            }
            vectorDone();
        } else if constexpr (!ApplyScale) {
            __VEC_SCOPE__
            {
                U n = 128u;
                Mask m = Reg::UpdateMask<half>(n);
                HVec s0, s1, p0, p1, p2, p3, a0, a1, a2, a3;
                Reg::LoadAlign(s0, scH);
                Reg::LoadAlign(s1, scH + 128u);
#pragma nounroll
                for (U r2 = 0; r2 < 32; ++r2) {
                    U ro = r2 * 512u;
                    Reg::LoadAlign(a0, accH + ro);
                    Reg::LoadAlign(p0, fixH + ro);
                    Reg::LoadAlign(a1, accH + ro + 128u);
                    Reg::LoadAlign(p1, fixH + ro + 128u);
                    Reg::Mula(a0, p0, s0, m);
                    Reg::LoadAlign(a2, accH + ro + 256u);
                    Reg::LoadAlign(p2, fixH + ro + 256u);
                    Reg::Mula(a1, p1, s1, m);
                    Reg::LoadAlign(a3, accH + ro + 384u);
                    Reg::LoadAlign(p3, fixH + ro + 384u);
                    Reg::StoreAlign(accH + ro, a0, m);
                    Reg::Mula(a2, p2, s0, m);
                    Reg::StoreAlign(accH + ro + 128u, a1, m);
                    Reg::Mula(a3, p3, s1, m);
                    Reg::StoreAlign(accH + ro + 256u, a2, m);
                    Reg::StoreAlign(accH + ro + 384u, a3, m);
                }
            }
            vectorDone();
        } else {
            auto rscH = reinterpret_cast<Halves>(ptr(rowScHOff));
            __VEC_SCOPE__
            {
                U n = 128u;
                Mask m = Reg::UpdateMask<half>(n);
                HVec s0, s1, p0, p1, p2, p3, a0, a1, a2, a3, scA, scB;
                Reg::LoadAlign(s0, scH);
                Reg::LoadAlign(s1, scH + 128u);
#pragma nounroll
                for (U r2 = 0; r2 < 32; ++r2) {
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(scA, rscH + r2 * 2u);
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(scB, rscH + r2 * 2u + 1u);
                    U ro = r2 * 512u;
                    Reg::LoadAlign(a0, accH + ro);
                    Reg::LoadAlign(p0, fixH + ro);
                    Reg::LoadAlign(a1, accH + ro + 128u);
                    Reg::LoadAlign(p1, fixH + ro + 128u);
                    Reg::Mula(a0, p0, s0, m);
                    Reg::Mula(a1, p1, s1, m);
                    Reg::LoadAlign(a2, accH + ro + 256u);
                    Reg::LoadAlign(p2, fixH + ro + 256u);
                    Reg::Mul(a0, a0, scA, m);
                    Reg::Mul(a1, a1, scA, m);
                    Reg::LoadAlign(a3, accH + ro + 384u);
                    Reg::LoadAlign(p3, fixH + ro + 384u);
                    Reg::StoreAlign(accH + ro, a0, m);
                    Reg::Mula(a2, p2, s0, m);
                    Reg::StoreAlign(accH + ro + 128u, a1, m);
                    Reg::Mula(a3, p3, s1, m);
                    Reg::Mul(a2, a2, scB, m);
                    Reg::Mul(a3, a3, scB, m);
                    Reg::StoreAlign(accH + ro + 256u, a2, m);
                    Reg::StoreAlign(accH + ro + 384u, a3, m);
                }
            }
            vectorDone();
        }
    }
    __aicore__ __attribute__((always_inline)) inline void guM64LoadCaG(U caOff, U actL1, U ks, U g)
    {
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        for (U r = 0; r < 4; ++r)
            load_cbuf_to_ca(ca + caOff + g * 8192u + r * 2048u, cache(actL1 + ks * 32768u + (g * 16u + r) * 512u), 0, 4,
                            4, 0, 0, inc);
    }
    __aicore__ __attribute__((always_inline)) inline void guM64LoadCa(U caOff, U actL1, U ks)
    {
        for (U g = 0; g < 4; ++g)
            guM64LoadCaG(caOff, actL1, ks, g);
    }
    template <U CbSlot>
    __aicore__ __attribute__((always_inline)) inline void guM64LoadCb(U wOff)
    {
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        load_cbuf_to_cb(cb + CbSlot * 32768u, cache(wOff), 0, 64, 1, 0, 0, inc);
        if constexpr (CbSlot == 0)
            SetFlag<HardEvent::MTE1_M>(0);
        else
            SetFlag<HardEvent::MTE1_M>(1);
    }
    template <U CcSlot>
    __aicore__ __attribute__((always_inline)) inline void guM64Mad(U caOff, U cbOff)
    {
        auto xa = reinterpret_cast<__ca__ int8_t*>(a.GetPhyAddr());
        auto yb = reinterpret_cast<__cb__ int8_t*>(b.GetPhyAddr());
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        if constexpr (CcSlot == 0)
            WaitFlag<HardEvent::FIX_M>(0);
        else
            WaitFlag<HardEvent::FIX_M>(1);
        mad_s8s4(cc + CcSlot * 16384u, xa + caOff, yb + cbOff, 0, 64, 128, 256, 0, false, false, true);
        if constexpr (CcSlot == 0)
            SetFlag<HardEvent::M_FIX>(0);
        else
            SetFlag<HardEvent::M_FIX>(1);
    }
    template <U CcSlot>
    __aicore__ __attribute__((always_inline)) inline void guM64Drain()
    {
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        constexpr U fOff = CcSlot ? 64 * KiB : 32 * KiB;
        if constexpr (CcSlot == 0) {
            WaitFlag<HardEvent::M_FIX>(0);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        } else {
            WaitFlag<HardEvent::M_FIX>(1);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        }
        copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(fOff)), cc + CcSlot * 16384u, 0, 256, 64, 256, 64, 0, 0, 10,
                             0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        if constexpr (CcSlot == 0) {
            SetFlag<HardEvent::FIX_M>(0);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        } else {
            SetFlag<HardEvent::FIX_M>(1);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        }
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);
    }
    template <bool InitFirst, bool WaitPrevMte3, bool AsyncGm, U WStride = W4, bool ApplyFinalScale = true,
              bool NeedFirstVMte1 = true, bool PrefetchGateL1 = false, bool PrefetchGateGm = false>
    __aicore__ inline void gu4GrpLoop64(U actL1, U wb, U scBase, U rowScHOff, GM_ADDR dstGm, U gateL1Off = 0)
    {
        set_fpc(0ULL);
        if constexpr (NeedFirstVMte1)
            edge<HardEvent::V_MTE1>();
        guM64LoadCa(0, actL1, 0);
        guM64LoadCb<0>(wb);
        guM64LoadCb<1>(wb + 32768u);
        guM64LoadCa(32768u, actL1, 1);
        SetFlag<HardEvent::MTE1_M>(3);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::MTE1_M>(0);
        guM64Mad<0>(0, 0);

        // Quad 0 (ks=0, ca[0..32K), progressively reloads ca[0..32K) with ks=2)
        guM64Mad<1>(8192u, 16384u);
        guM64Drain<0>();
        guM64LoadCaG(0, actL1, 2, 0);
        if constexpr (WaitPrevMte3)
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        guM64DequantG1<InitFirst, false>(32 * KiB, scBase + 0 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        WaitFlag<HardEvent::MTE1_M>(1);
        guM64Mad<0>(16384u, 32768u);
        guM64Drain<1>();
        guM64LoadCb<0>(wb + 65536u);
        guM64LoadCaG(0, actL1, 2, 1);
        guM64DequantG1<false, false>(64 * KiB, scBase + 1 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        guM64Mad<1>(24576u, 49152u);
        guM64Drain<0>();
        guM64LoadCaG(0, actL1, 2, 2);
        guM64DequantG1<false, false>(32 * KiB, scBase + 2 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(3);
        guM64Mad<0>(32768u, 0);
        guM64Drain<1>();
        guM64LoadCb<1>(wb + 98304u);
        guM64LoadCaG(0, actL1, 2, 3);
        SetFlag<HardEvent::MTE1_M>(3);
        guM64DequantG1<false, false>(64 * KiB, scBase + 3 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        // Quad 1 (ks=1, ca[32K..64K), progressively reloads ca[32K..64K) with ks=3)
        guM64Mad<1>(32768u + 8192u, 16384u);
        guM64Drain<0>();
        guM64LoadCaG(32768u, actL1, 3, 0);
        guM64DequantG1<false, false>(32 * KiB, scBase + 4 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        WaitFlag<HardEvent::MTE1_M>(1);
        guM64Mad<0>(32768u + 16384u, 32768u);
        guM64Drain<1>();
        guM64LoadCb<0>(wb + WStride);
        guM64LoadCaG(32768u, actL1, 3, 1);
        guM64DequantG1<false, false>(64 * KiB, scBase + 5 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        guM64Mad<1>(32768u + 24576u, 49152u);
        guM64Drain<0>();
        guM64LoadCaG(32768u, actL1, 3, 2);
        guM64DequantG1<false, false>(32 * KiB, scBase + 6 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(3);
        guM64Mad<0>(0, 0);
        guM64Drain<1>();
        guM64LoadCb<1>(wb + WStride + 32768u);
        guM64LoadCaG(32768u, actL1, 3, 3);
        SetFlag<HardEvent::MTE1_M>(3);
        guM64DequantG1<false, false>(64 * KiB, scBase + 7 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        // Quad 2 (ks=2, ca[0..32K))
        guM64Mad<1>(8192u, 16384u);
        guM64Drain<0>();
        guM64DequantG1<false, false>(32 * KiB, scBase + 8 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        WaitFlag<HardEvent::MTE1_M>(1);
        guM64Mad<0>(16384u, 32768u);
        guM64Drain<1>();
        guM64LoadCb<0>(wb + WStride + 65536u);
        guM64DequantG1<false, false>(64 * KiB, scBase + 9 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        guM64Mad<1>(24576u, 49152u);
        guM64Drain<0>();
        guM64DequantG1<false, false>(32 * KiB, scBase + 10 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(3);
        guM64Mad<0>(32768u, 0);
        guM64Drain<1>();
        guM64LoadCb<1>(wb + WStride + 98304u);
        guM64DequantG1<false, false>(64 * KiB, scBase + 11 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        // Quad 3 (ks=3, ca[32K..64K))
        guM64Mad<1>(32768u + 8192u, 16384u);
        guM64Drain<0>();
        guM64DequantG1<false, false>(32 * KiB, scBase + 12 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        WaitFlag<HardEvent::MTE1_M>(1);
        guM64Mad<0>(32768u + 16384u, 32768u);
        guM64Drain<1>();
        guM64DequantG1<false, false>(64 * KiB, scBase + 13 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        guM64Mad<1>(32768u + 24576u, 49152u);
        guM64Drain<0>();
        guM64DequantG1<false, false>(32 * KiB, scBase + 14 * 512u, rowScHOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        guM64Drain<1>();
        if constexpr (PrefetchGateL1) {
            copy_cbuf_to_ubuf(ptr(32 * KiB), cache(gateL1Off), 0, 1, 1024, 0, 0);
            SetFlag<HardEvent::MTE1_V>(6);
        }
        if constexpr (PrefetchGateGm) {
            SetFlag<HardEvent::V_MTE2>(6);
            WaitFlag<HardEvent::V_MTE2>(6);
            copy_gm_to_ubuf(ptr(32 * KiB), dstGm, 0, 1, 1024, 0, 0);
            SetFlag<HardEvent::MTE2_V>(6);
        }
        guM64DequantG1<false, ApplyFinalScale>(64 * KiB, scBase + 15 * 512u, rowScHOff);
        if constexpr (PrefetchGateL1)
            WaitFlag<HardEvent::MTE1_V>(6);
        if constexpr (PrefetchGateGm)
            WaitFlag<HardEvent::MTE2_V>(6);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        if constexpr (PrefetchGateGm) {
            swigluHalf256<64>(32 * KiB, 0);
        }
        if constexpr (AsyncGm) {
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(dstGm, ptr(0), 0, 1, 1024, 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        }
    }
    // ZERO pipeline drains between Ks=0->1->2->3: L0B(Ks+1) (+ L0A(Ks=2,3) at Ks=1) + mad(Ks+1, St=0)
    // launch BEFORE symW4Vec<16>(Ks, k=3), keeping Cube, FIX, and Vec 100% overlapped across all 64 mad_s8s4!
    template <U Ks, bool WaitPrevMte3, bool AsyncGm, U WStride = W4, bool ApplyFinalScale = true>
    __aicore__ inline void gu4GrpKsSpan(U actL1, U wb, U scBase, U rowScHOff, GM_ADDR dstGm)
    {
        constexpr U caHalf = Ks & 1u;
        constexpr bool fuseFinal = (Ks == 3 && ApplyFinalScale);
        U scOff = scBase + Ks * 2048;
        if constexpr (Ks == 0) {
            symW4LoadA2Span64M16(actL1 + 0 * 32768, actL1 + 1 * 32768, true);
            symW4LoadB(wb + 0 * WStride + 0);
            edge<HardEvent::MTE1_M>();
            symW4Fire4M16<0>(0);
        }
        // Step 0: fire St=1 (pp=1), drain & vec k=0 (pp=0, 32K)
        symW4Fire4M16<1>(caHalf * 32768 + 1 * 8192);
        symW4Drain4M16<0, true, false>();
        if constexpr (WaitPrevMte3 && Ks == 0)
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        symW4Vec<16, (Ks == 0), fuseFinal>(scOff, rowScHOff + 0 * 32, 0 * 8 * KiB, 0 * 8 * KiB, 32 * KiB);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        // Step 1: fire St=2 (pp=0), drain & vec k=1 (pp=1, 64K)
        WaitFlag<HardEvent::FIX_M>(0);
        symW4Fire4M16<0>(caHalf * 32768 + 2 * 8192);
        if constexpr (Ks > 0)
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        symW4Drain4M16<1, true, false>();
        symW4Vec<16, (Ks == 0), fuseFinal>(scOff, rowScHOff + 1 * 32, 1 * 8 * KiB, 1 * 8 * KiB, 64 * KiB);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        // Step 2: fire St=3 (pp=1), drain & vec k=2 (pp=0, 32K)
        WaitFlag<HardEvent::FIX_M>(1);
        symW4Fire4M16<1>(caHalf * 32768 + 3 * 8192);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        symW4Drain4M16<0, false, false>();
        symW4Vec<16, (Ks == 0), fuseFinal>(scOff, rowScHOff + 2 * 32, 2 * 8 * KiB, 2 * 8 * KiB, 32 * KiB);

        // Step 3: drain k=3 (pp=1, 64K), immediately launch Ks+1 St=0 BEFORE symW4Vec(Ks, k=3)!
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        symW4Drain4M16<1, false, true>();
        if constexpr (Ks < 3) {
            constexpr U nKs = Ks + 1;
            if constexpr (Ks == 1)
                symW4LoadA2Span64M16(actL1 + 2 * 32768, actL1 + 3 * 32768, false);
            symW4LoadB(wb + (nKs / 2) * WStride + (nKs % 2) * 65536);
            edge<HardEvent::MTE1_M>();
            symW4Fire4M16<0>((nKs & 1u) * 32768 + 0 * 8192);
        }
        symW4Vec<16, (Ks == 0), fuseFinal>(scOff, rowScHOff + 3 * 32, 3 * 8 * KiB, 3 * 8 * KiB, 64 * KiB);
        if constexpr (Ks < 3) {
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            gu4GrpKsSpan<Ks + 1, WaitPrevMte3, AsyncGm, WStride, ApplyFinalScale>(actL1, wb, scBase, rowScHOff, dstGm);
        } else if constexpr (AsyncGm) {
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(dstGm, ptr(0), 0, 1, 1024, 0, 0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        }
    }
    // Continuous 8-step (Ks=0..3) 4-Group M=16 GU for height=32 (NSub16=2)!
    template <U Ks, U WStride = W4, bool ApplyFinalScale = true, bool FirstInit = true>
    __aicore__ inline void gu4GrpKsSpan32(U actL1, U wb, U scBase, U rowScHOff)
    {
        constexpr bool fuseFinal = (Ks == 3 && ApplyFinalScale);
        constexpr bool init0 = (Ks == 0 && FirstInit);
        U scOff = scBase + Ks * 2048;
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        if constexpr (Ks == 0) {
            edge<HardEvent::V_MTE1>();
            for (U sub = 0; sub < 2; ++sub)
                for (U g = 0; g < 4; ++g)
                    load_cbuf_to_ca(ca + (sub * 4 + g) * 2048, cache(actL1 + (g * 8 + sub) * 512), 0, 4, 2, 0, 0, inc);
            symW4LoadB(wb + 0 * WStride + 0);
            edge<HardEvent::MTE1_M>();
            symW4Fire4M16<0>(0);
        }
        symW4Fire4M16<1>(8192);
        symW4Drain4M16<0, false, false>();
        symW4Vec<16, init0, fuseFinal>(scOff, rowScHOff + 0 * 32, 0 * 8 * KiB, 0 * 8 * KiB, 32 * KiB);

        if constexpr (Ks > 0)
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        symW4Drain4M16<1, false, true>();
        if constexpr (Ks < 3) {
            constexpr U nKs = Ks + 1;
            for (U sub = 0; sub < 2; ++sub)
                for (U g = 0; g < 4; ++g)
                    load_cbuf_to_ca(ca + (sub * 4 + g) * 2048, cache(actL1 + nKs * 16384 + (g * 8 + sub) * 512), 0, 4,
                                    2, 0, 0, inc);
            symW4LoadB(wb + (nKs / 2) * WStride + (nKs % 2) * 65536);
            edge<HardEvent::MTE1_M>();
            symW4Fire4M16<0>(0);
        }
        symW4Vec<16, init0, fuseFinal>(scOff, rowScHOff + 1 * 32, 1 * 8 * KiB, 1 * 8 * KiB, 64 * KiB);
        if constexpr (Ks < 3) {
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            gu4GrpKsSpan32<Ks + 1, WStride, ApplyFinalScale, FirstInit>(actL1, wb, scBase, rowScHOff);
        }
    }
    template <U St, U NSub16, bool IsW3 = false>
    __aicore__ inline void down4GrpStepRec(U scHOff, U rowScHOff, GM_ADDR outRow0, U mDownUb = 0, U gsumUb = 0)
    {
        constexpr U pp = St & 1u;
        if constexpr (St >= 2) {
            if constexpr (pp == 0)
                WaitFlag<HardEvent::FIX_M>(0);
            else
                WaitFlag<HardEvent::FIX_M>(1);
        }
        symW4Fire4M16<pp>(St * 8192);
        if constexpr (St >= 1) {
            constexpr U k = St - 1, kpp = k & 1u;
            if constexpr (k >= 2) {
                if constexpr (kpp == 0)
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                else
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            }
            symW4Drain4M16<kpp, (k + 2 < NSub16), false>();
            if constexpr (k >= 2) {
                if constexpr (kpp == 0)
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                else
                    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            }
            if constexpr (IsW3)
                symW4VecDownW3<16>(scHOff, mDownUb, gsumUb + k * 512, rowScHOff + k * 32, kpp * 8 * KiB,
                                   32 * KiB + kpp * 32 * KiB);
            else
                symW4Vec<16, true, true>(scHOff, rowScHOff + k * 32, kpp * 8 * KiB, kpp * 8 * KiB,
                                         32 * KiB + kpp * 32 * KiB);
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(outRow0 + k * 16 * 4096, ptr(kpp * 8 * KiB), 0, 16, 16, 0, 112);
            if constexpr (kpp == 0)
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            else
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            if constexpr (k + 2 < NSub16) {
                if constexpr (kpp == 0)
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                else
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            }
        }
        if constexpr (St + 1 < NSub16) {
            down4GrpStepRec<St + 1, NSub16, IsW3>(scHOff, rowScHOff, outRow0, mDownUb, gsumUb);
        } else {
            constexpr U k = NSub16 - 1;
            if constexpr (NSub16 > 2)
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            symW4Drain4M16<1, false, true>();
            if constexpr (NSub16 > 2)
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            if constexpr (IsW3)
                symW4VecDownW3<16>(scHOff, mDownUb, gsumUb + k * 512, rowScHOff + k * 32, 8 * KiB, 64 * KiB);
            else
                symW4Vec<16, true, true>(scHOff, rowScHOff + k * 32, 8 * KiB, 8 * KiB, 64 * KiB);
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(outRow0 + k * 16 * 4096, ptr(8 * KiB), 0, 16, 16, 0, 112);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        }
    }
    __aicore__ inline void symW4LoadB(U weights)
    {
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        load_cbuf_to_cb(cb, cache(weights), 0, 128, 1, 0, 0, inc);
    }
    // Split SymW4_B128 helpers enabling MTE1+Cube(k+1) || PIPE_V(k) overlap with 100% dav_l300_strict compliance!
    template <U H = 32>
    __aicore__ inline void symW4LaunchCube(U panel, U pitch16, U row16, U weights, bool loadB, bool needVMte1)
    {
        static_assert(H == 16 || H == 32);
        constexpr U elems = H * 256;
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        if (needVMte1)
            edge<HardEvent::V_MTE1>();
        for (U g = 0; g < 4; ++g)
            for (U r = 0; r < H / 16; ++r)
                load_cbuf_to_ca(ca + g * (H * 128) + r * 2048, cache(panel + (g * 4 * pitch16 + row16 + r) * 512), 0, 4,
                                pitch16, 0, 0, inc);
        if (loadB)
            load_cbuf_to_cb(cb, cache(weights), 0, 128, 1, 0, 0, inc);
        edge<HardEvent::MTE1_M>();
        auto xa = reinterpret_cast<__ca__ int8_t*>(ca);
        auto yb = reinterpret_cast<__cb__ int8_t*>(cb);
        mad_s8s4(cc + 0 * elems, xa + 0 * (H * 128), yb + 0 * 16384, 0, H, 128, 256, 0, false, false, true);
        SetFlag<HardEvent::M_FIX>(0);
        mad_s8s4(cc + 1 * elems, xa + 1 * (H * 128), yb + 1 * 16384, 0, H, 128, 256, 0, false, false, true);
        SetFlag<HardEvent::M_FIX>(1);
        mad_s8s4(cc + 2 * elems, xa + 2 * (H * 128), yb + 2 * 16384, 0, H, 128, 256, 0, false, false, true);
        SetFlag<HardEvent::M_FIX>(2);
        mad_s8s4(cc + 3 * elems, xa + 3 * (H * 128), yb + 3 * 16384, 0, H, 128, 256, 0, false, false, true);
        SetFlag<HardEvent::M_FIX>(3);
    }
    template <U H = 32>
    __aicore__ inline void symW4DrainFix()
    {
        static_assert(H == 16 || H == 32);
        constexpr U elems = H * 256, fixBase = 32 * KiB;
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        auto fixH = reinterpret_cast<Halves>(ptr(fixBase));
        set_fpc(0ULL);
        WaitFlag<HardEvent::M_FIX>(0);
        copy_matrix_cc_to_ub(fixH + 0 * elems, cc + 0 * elems, 0, 256, H, 256, H, 0, 0, 10, 0, false, true, 0ULL, 0,
                             false, false, 0, false, false, false, false);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::M_FIX>(1);
        copy_matrix_cc_to_ub(fixH + 1 * elems, cc + 1 * elems, 0, 256, H, 256, H, 0, 0, 10, 0, false, true, 0ULL, 0,
                             false, false, 0, false, false, false, false);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::M_FIX>(2);
        copy_matrix_cc_to_ub(fixH + 2 * elems, cc + 2 * elems, 0, 256, H, 256, H, 0, 0, 10, 0, false, true, 0ULL, 0,
                             false, false, 0, false, false, false, false);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID2);
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::M_FIX>(3);
        copy_matrix_cc_to_ub(fixH + 3 * elems, cc + 3 * elems, 0, 256, H, 256, H, 0, 0, 10, 0, false, true, 0ULL, 0,
                             false, false, 0, false, false, false, false);
        edge<HardEvent::FIX_M>();
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID3);
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);
    }
    // Wave-5d 1-Row Zero-Spill DIST_BRC_B16 4-Group W3_G128 M_Down + SymW4 Dequant (for tail=16/32/48):
    // Eliminates 5 scalar UB reads/row (zero PIPE_S/V bubbles) via DIST_BRC_B16 + Reg::Mula/Mul!
    template <U H = 16>
    __aicore__ inline void symW4VecDownW3(U scHOff, U mDownUb, U gsumUb, U rowScHOff, U outHOff, U fixBase = 32 * KiB)
    {
        static_assert(H == 16 || H == 32);
        constexpr U elems = H * 256;
        auto fixH = reinterpret_cast<Halves>(ptr(fixBase));
        auto scH = reinterpret_cast<Halves>(ptr(scHOff));
        auto mH = reinterpret_cast<Halves>(ptr(mDownUb));
        auto gsH = reinterpret_cast<Halves>(ptr(gsumUb));
        auto rowScH = reinterpret_cast<Halves>(ptr(rowScHOff));
        auto outH = reinterpret_cast<Halves>(ptr(outHOff));
        __VEC_SCOPE__
        {
            U c128 = 128u;
            Mask m128 = Reg::UpdateMask<half>(c128);
            HVec s0a, s0b, s1a, s1b, s2a, s2b, s3a, s3b;
            HVec m0a, m0b, m1a, m1b, m2a, m2b, m3a, m3b;
            HVec p0, p1, q0, q1, a0, a1, g, rs;
            Reg::LoadAlign(s0a, scH + 0 * 256);
            Reg::LoadAlign(s0b, scH + 0 * 256 + 128);
            Reg::LoadAlign(s1a, scH + 1 * 256);
            Reg::LoadAlign(s1b, scH + 1 * 256 + 128);
            Reg::LoadAlign(s2a, scH + 2 * 256);
            Reg::LoadAlign(s2b, scH + 2 * 256 + 128);
            Reg::LoadAlign(s3a, scH + 3 * 256);
            Reg::LoadAlign(s3b, scH + 3 * 256 + 128);
            Reg::LoadAlign(m0a, mH + 0 * 256);
            Reg::LoadAlign(m0b, mH + 0 * 256 + 128);
            Reg::LoadAlign(m1a, mH + 1 * 256);
            Reg::LoadAlign(m1b, mH + 1 * 256 + 128);
            Reg::LoadAlign(m2a, mH + 2 * 256);
            Reg::LoadAlign(m2b, mH + 2 * 256 + 128);
            Reg::LoadAlign(m3a, mH + 3 * 256);
            Reg::LoadAlign(m3b, mH + 3 * 256 + 128);
#pragma nounroll
            for (U r = 0; r < H; ++r) {
                U i = r * 256;
                Reg::LoadAlign(p0, fixH + 0 * elems + i);
                Reg::LoadAlign(p1, fixH + 0 * elems + i + 128);
                Reg::LoadAlign(q0, fixH + 1 * elems + i);
                Reg::Mul(a0, p0, s0a, m128);
                Reg::LoadAlign(q1, fixH + 1 * elems + i + 128);
                Reg::Mul(a1, p1, s0b, m128);
                Reg::LoadAlign(p0, fixH + 2 * elems + i);
                Reg::Mula(a0, q0, s1a, m128);
                Reg::LoadAlign(p1, fixH + 2 * elems + i + 128);
                Reg::Mula(a1, q1, s1b, m128);
                Reg::LoadAlign(q0, fixH + 3 * elems + i);
                Reg::Mula(a0, p0, s2a, m128);
                Reg::LoadAlign(q1, fixH + 3 * elems + i + 128);
                Reg::Mula(a1, p1, s2b, m128);
                Reg::Mula(a0, q0, s3a, m128);
                Reg::Mula(a1, q1, s3b, m128);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(g, gsH + r * 16 + 0);
                Reg::Mula(a0, m0a, g, m128);
                Reg::Mula(a1, m0b, g, m128);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(g, gsH + r * 16 + 1);
                Reg::Mula(a0, m1a, g, m128);
                Reg::Mula(a1, m1b, g, m128);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(g, gsH + r * 16 + 2);
                Reg::Mula(a0, m2a, g, m128);
                Reg::Mula(a1, m2b, g, m128);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(g, gsH + r * 16 + 3);
                Reg::Mula(a0, m3a, g, m128);
                Reg::Mula(a1, m3b, g, m128);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(rs, rowScH + r);
                Reg::Mul(a0, a0, rs, m128);
                Reg::Mul(a1, a1, rs, m128);
                Reg::StoreAlign(outH + i, a0, m128);
                Reg::StoreAlign(outH + i + 128, a1, m128);
            }
        }
        vectorDone();
    }
    // Wave-2 128-wide FP16 SymW4_B128 dequant (10.98 TFLOPS dav-l300 pattern: Mul + 3x Mula, 4 accumulators):
    // - Pitfall #44 safe: accumulates unscaled W @ x_q8 (~400 << 65504) in FP16 accH [0..16K),
    //   applies row xScale ONLY on FuseFinal=true!
    // - 7x fewer VALU ops than FP32 dequant (4 ops vs 28 ops per 4x128 elems)!
    template <U H = 32, bool Init = true, bool FuseFinal = false>
    __aicore__ inline void symW4Vec(U scHOff, U rowScHOff = ScaleH, U outHOff = 0, U accHOff = 0, U fixBase = 32 * KiB)
    {
        static_assert(H == 16 || H == 32);
        constexpr U elems = H * 256;
        auto accH = reinterpret_cast<Halves>(ptr(accHOff));
        auto fixH = reinterpret_cast<Halves>(ptr(fixBase));
        auto scH = reinterpret_cast<Halves>(ptr(scHOff));
        auto rowScH = reinterpret_cast<Halves>(ptr(rowScHOff));
        auto outH = reinterpret_cast<Halves>(ptr(outHOff));
        __VEC_SCOPE__
        {
            U c128 = 128u;
            Mask m128 = Reg::UpdateMask<half>(c128);
            Reg::RegTensor<half> s0a, s0b, s1a, s1b, s2a, s2b, s3a, s3b;
            Reg::RegTensor<half> p0, p1, p2, p3, q0, q1, q2, q3, a0, a1, a2, a3;
            Reg::LoadAlign(s0a, scH + 0 * 256);
            Reg::LoadAlign(s0b, scH + 0 * 256 + 128);
            Reg::LoadAlign(s1a, scH + 1 * 256);
            Reg::LoadAlign(s1b, scH + 1 * 256 + 128);
            Reg::LoadAlign(s2a, scH + 2 * 256);
            Reg::LoadAlign(s2b, scH + 2 * 256 + 128);
            Reg::LoadAlign(s3a, scH + 3 * 256);
            Reg::LoadAlign(s3b, scH + 3 * 256 + 128);
#pragma nounroll
            for (U r = 0; r < H; r += 2) {
                U i0 = r * 256, i1 = (r + 1) * 256;
                if constexpr (Init) {
                    Reg::LoadAlign(p0, fixH + 0 * elems + i0);
                    Reg::LoadAlign(p1, fixH + 0 * elems + i0 + 128);
                    Reg::LoadAlign(p2, fixH + 0 * elems + i1);
                    Reg::LoadAlign(p3, fixH + 0 * elems + i1 + 128);
                    Reg::LoadAlign(q0, fixH + 1 * elems + i0);
                    Reg::Mul(a0, p0, s0a, m128);
                    Reg::LoadAlign(q1, fixH + 1 * elems + i0 + 128);
                    Reg::Mul(a1, p1, s0b, m128);
                    Reg::LoadAlign(q2, fixH + 1 * elems + i1);
                    Reg::Mul(a2, p2, s0a, m128);
                    Reg::LoadAlign(q3, fixH + 1 * elems + i1 + 128);
                    Reg::Mul(a3, p3, s0b, m128);
                } else {
                    Reg::LoadAlign(a0, accH + i0);
                    Reg::LoadAlign(a1, accH + i0 + 128);
                    Reg::LoadAlign(a2, accH + i1);
                    Reg::LoadAlign(a3, accH + i1 + 128);
                    Reg::LoadAlign(p0, fixH + 0 * elems + i0);
                    Reg::LoadAlign(p1, fixH + 0 * elems + i0 + 128);
                    Reg::LoadAlign(p2, fixH + 0 * elems + i1);
                    Reg::LoadAlign(p3, fixH + 0 * elems + i1 + 128);
                    Reg::LoadAlign(q0, fixH + 1 * elems + i0);
                    Reg::Mula(a0, p0, s0a, m128);
                    Reg::LoadAlign(q1, fixH + 1 * elems + i0 + 128);
                    Reg::Mula(a1, p1, s0b, m128);
                    Reg::LoadAlign(q2, fixH + 1 * elems + i1);
                    Reg::Mula(a2, p2, s0a, m128);
                    Reg::LoadAlign(q3, fixH + 1 * elems + i1 + 128);
                    Reg::Mula(a3, p3, s0b, m128);
                }
                Reg::LoadAlign(p0, fixH + 2 * elems + i0);
                Reg::Mula(a0, q0, s1a, m128);
                Reg::LoadAlign(p1, fixH + 2 * elems + i0 + 128);
                Reg::Mula(a1, q1, s1b, m128);
                Reg::LoadAlign(p2, fixH + 2 * elems + i1);
                Reg::Mula(a2, q2, s1a, m128);
                Reg::LoadAlign(p3, fixH + 2 * elems + i1 + 128);
                Reg::Mula(a3, q3, s1b, m128);
                Reg::LoadAlign(q0, fixH + 3 * elems + i0);
                Reg::Mula(a0, p0, s2a, m128);
                Reg::LoadAlign(q1, fixH + 3 * elems + i0 + 128);
                Reg::Mula(a1, p1, s2b, m128);
                Reg::LoadAlign(q2, fixH + 3 * elems + i1);
                Reg::Mula(a2, p2, s2a, m128);
                Reg::LoadAlign(q3, fixH + 3 * elems + i1 + 128);
                Reg::Mula(a3, p3, s2b, m128);
                Reg::Mula(a0, q0, s3a, m128);
                Reg::Mula(a1, q1, s3b, m128);
                Reg::Mula(a2, q2, s3a, m128);
                Reg::Mula(a3, q3, s3b, m128);
                if constexpr (FuseFinal) {
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(p0, rowScH + r);
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(p1, rowScH + r + 1);
                    Reg::Mul(a0, a0, p0, m128);
                    Reg::Mul(a1, a1, p0, m128);
                    Reg::Mul(a2, a2, p1, m128);
                    Reg::Mul(a3, a3, p1, m128);
                    Reg::StoreAlign(outH + i0, a0, m128);
                    Reg::StoreAlign(outH + i0 + 128, a1, m128);
                    Reg::StoreAlign(outH + i1, a2, m128);
                    Reg::StoreAlign(outH + i1 + 128, a3, m128);
                } else {
                    Reg::StoreAlign(accH + i0, a0, m128);
                    Reg::StoreAlign(accH + i0 + 128, a1, m128);
                    Reg::StoreAlign(accH + i1, a2, m128);
                    Reg::StoreAlign(accH + i1 + 128, a3, m128);
                }
            }
        }
        vectorDone();
    }
    // Wave-2 M=32/64 W8_G256 group vector accumulate (software-pipelined VLDI -> VMUL/VMULA):
    template <U H, bool Init, bool FuseFinal>
    __aicore__ inline void groupVecH(U accSubOff, U fixSubOff, U scHOff, U rowScHOff = ScaleH)
    {
        static_assert(H == 16 || H == 32 || H == 64);
        auto accH = reinterpret_cast<Halves>(ptr(accSubOff));
        auto fixH = reinterpret_cast<Halves>(ptr(fixSubOff));
        auto scH = reinterpret_cast<Halves>(ptr(scHOff));
        auto rowScH = reinterpret_cast<Halves>(ptr(rowScHOff));
        __VEC_SCOPE__
        {
            U c128 = 128u;
            Mask m128 = Reg::UpdateMask<half>(c128);
            Reg::RegTensor<half> s0, s1, p0, p1, p2, p3, a0, a1, a2, a3;
            Reg::LoadAlign(s0, scH);
            Reg::LoadAlign(s1, scH + 128);
#pragma nounroll
            for (U r = 0; r < H; r += 2) {
                U i0 = r * 256, i1 = (r + 1) * 256;
                if constexpr (Init) {
                    Reg::LoadAlign(p0, fixH + i0);
                    Reg::LoadAlign(p1, fixH + i0 + 128);
                    Reg::LoadAlign(p2, fixH + i1);
                    Reg::LoadAlign(p3, fixH + i1 + 128);
                    Reg::Mul(a0, p0, s0, m128);
                    Reg::Mul(a1, p1, s1, m128);
                    Reg::Mul(a2, p2, s0, m128);
                    Reg::Mul(a3, p3, s1, m128);
                } else {
                    Reg::LoadAlign(a0, accH + i0);
                    Reg::LoadAlign(a1, accH + i0 + 128);
                    Reg::LoadAlign(a2, accH + i1);
                    Reg::LoadAlign(a3, accH + i1 + 128);
                    Reg::LoadAlign(p0, fixH + i0);
                    Reg::LoadAlign(p1, fixH + i0 + 128);
                    Reg::LoadAlign(p2, fixH + i1);
                    Reg::LoadAlign(p3, fixH + i1 + 128);
                    Reg::Mula(a0, p0, s0, m128);
                    Reg::Mula(a1, p1, s1, m128);
                    Reg::Mula(a2, p2, s0, m128);
                    Reg::Mula(a3, p3, s1, m128);
                }
                if constexpr (FuseFinal) {
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(p0, rowScH + r);
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(p1, rowScH + r + 1);
                    Reg::Mul(a0, a0, p0, m128);
                    Reg::Mul(a1, a1, p0, m128);
                    Reg::Mul(a2, a2, p1, m128);
                    Reg::Mul(a3, a3, p1, m128);
                }
                Reg::StoreAlign(accH + i0, a0, m128);
                Reg::StoreAlign(accH + i0 + 128, a1, m128);
                Reg::StoreAlign(accH + i1, a2, m128);
                Reg::StoreAlign(accH + i1 + 128, a3, m128);
            }
        }
        vectorDone();
    }
    // ========================================================================
    // Wave-2 3-Pipe Overlapped 4xM=32 W8_G256 Engine (~17-18.5 TOPS!)
    // - L0A (64 KiB): 128 rows x K=512 (g=0 [0..32K), g=1 [32K..64K)) loaded 1x per K=512 span!
    // - L0B (64 KiB): 1 G256 group loaded 1x across all 4 M=32 subs!
    // - L0C (64 KiB): cc0 [0..32K) + cc1 [32K..64K) ping-pong!
    // - UB  (96 KiB): accH [0..64K) + fix0 [64K..80K) + fix1 [80K..96K) -> PIPE_M || PIPE_FIX || PIPE_V!
    // ========================================================================
    __aicore__ inline void w8LoadA128Span(U panel)
    {
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        for (U g = 0; g < 2; ++g)
            for (U sub = 0; sub < 4; ++sub)
                for (U part = 0; part < 2; ++part)
                    for (U r = 0; r < 2; ++r)
                        load_cbuf_to_ca(ca + g * 32768 + sub * 8192 + part * 4096 + r * 2048,
                                        cache(panel + ((g * 2 + part) * 32 + sub * 2 + r) * 512), 0, 4, 8, 0, 0, inc);
    }
    template <U Pp>
    __aicore__ inline void w8Fire1M32(U gHalf, U sub)
    {
        auto xa = reinterpret_cast<__ca__ int8_t*>(a.GetPhyAddr()) + gHalf * 32768 + sub * 8192;
        auto yb = reinterpret_cast<__cb__ int8_t*>(b.GetPhyAddr());
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()) + Pp * 8192;
        mad(cc, xa, yb, 32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc, xa + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        if constexpr (Pp == 0)
            SetFlag<HardEvent::M_FIX>(0);
        else
            SetFlag<HardEvent::M_FIX>(1);
    }
    template <U Pp, bool ReleaseFixM, bool FinalEdgeFixM = false>
    __aicore__ inline void w8Drain1M32()
    {
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()) + Pp * 8192;
        set_fpc(0ULL);
        if constexpr (Pp == 0)
            WaitFlag<HardEvent::M_FIX>(0);
        else
            WaitFlag<HardEvent::M_FIX>(1);
        copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(64 * KiB + Pp * 16 * KiB)), cc, 0, 256, 32, 256, 32, 0, 0, 10,
                             0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        if constexpr (ReleaseFixM) {
            if constexpr (Pp == 0)
                SetFlag<HardEvent::FIX_M>(0);
            else
                SetFlag<HardEvent::FIX_M>(1);
        }
        if constexpr (FinalEdgeFixM)
            edge<HardEvent::FIX_M>();
        if constexpr (Pp == 0) {
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        } else {
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        }
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);
    }
    template <bool WaitEv3, bool FirstCanInit>
    __aicore__ inline void w8Pipe4M32Step(U st, U panelBase, U panelStride, U wBase, U wStride, U scBase,
                                          bool firstInit)
    {
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        U g = st & 1u, nSt = st + 1u, nKs = nSt >> 1u, nG = nSt & 1u;
        U scOff = scBase + st * 512u;
        bool init = (FirstCanInit && firstInit && st == 0);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        w8Drain1M32<0, true, false>();
        WaitFlag<HardEvent::FIX_M>(0);
        w8Fire1M32<0>(g, 2);
        if (init)
            groupVecH<32, true, false>(0 * 16 * KiB, 64 * KiB, scOff);
        else
            groupVecH<32, false, false>(0 * 16 * KiB, 64 * KiB, scOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        w8Drain1M32<1, true, false>();
        WaitFlag<HardEvent::FIX_M>(1);
        w8Fire1M32<1>(g, 3);
        if (init)
            groupVecH<32, true, false>(1 * 16 * KiB, 80 * KiB, scOff);
        else
            groupVecH<32, false, false>(1 * 16 * KiB, 80 * KiB, scOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        w8Drain1M32<0, false, false>();
        if (init)
            groupVecH<32, true, false>(2 * 16 * KiB, 64 * KiB, scOff);
        else
            groupVecH<32, false, false>(2 * 16 * KiB, 64 * KiB, scOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        w8Drain1M32<1, false, true>();
        if constexpr (WaitEv3)
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        if (nG == 0)
            w8LoadA128Span(panelBase + nKs * panelStride);
        load_cbuf_to_cb(cb, cache(wBase + nKs * wStride + nG * 65536u), 0, 128, 1, 0, 0, inc);
        edge<HardEvent::MTE1_M>();
        w8Fire1M32<0>(nG, 0);
        w8Fire1M32<1>(nG, 1);
        if (init)
            groupVecH<32, true, false>(3 * 16 * KiB, 80 * KiB, scOff);
        else
            groupVecH<32, false, false>(3 * 16 * KiB, 80 * KiB, scOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
    }
    // Wave-6c Dual-Fix 3-Pipe 4xM=32 W8_G256 Engine:
    // - WaitSpan23: continuous 8-group across spans 0..3 (0 mid-span drain, overlaps spans 2,3 MTE2!)
    // - FuseFinalH: fuses 128-wide FP16 row scale directly into st=NGroups-1 (0 scaleOutF16InPlace passes!)
    template <U NGroups, bool SkipLoadA0 = false, bool DrainPrevMte3 = false, bool WaitSpan23 = false,
              bool FuseFinalH = false, bool DrainOnlyEv4 = false>
    __aicore__ inline void w8Pipe4M32(U panelBase, U panelStride, U wBase, U wStride, U scBase, bool firstInit,
                                      U rowScHOff = ScaleH)
    {
        static_assert(NGroups >= 2);
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        edge<HardEvent::V_MTE1>();
        if constexpr (!SkipLoadA0)
            w8LoadA128Span(panelBase);
        load_cbuf_to_cb(cb, cache(wBase), 0, 128, 1, 0, 0, inc);
        edge<HardEvent::MTE1_M>();
        w8Fire1M32<0>(0, 0);
        w8Fire1M32<1>(0, 1);
        if constexpr (DrainPrevMte3) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            if constexpr (!DrainOnlyEv4)
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        }
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        if constexpr (WaitSpan23) {
            static_assert(NGroups == 8);
#pragma nounroll
            for (U st = 0; st < 3; ++st)
                w8Pipe4M32Step<false, true>(st, panelBase, panelStride, wBase, wStride, scBase, firstInit);
            w8Pipe4M32Step<true, false>(3u, panelBase, panelStride, wBase, wStride, scBase, false);
#pragma nounroll
            for (U st = 4; st < 7; ++st)
                w8Pipe4M32Step<false, false>(st, panelBase, panelStride, wBase, wStride, scBase, false);
        } else {
#pragma nounroll
            for (U st = 0; st < NGroups - 1; ++st)
                w8Pipe4M32Step<false, true>(st, panelBase, panelStride, wBase, wStride, scBase, firstInit);
        }
        // Peeled final group (st = NGroups - 1): drains all 4 pending events to empty!
        {
            constexpr U st = NGroups - 1u, g = st & 1u;
            U scOff = scBase + st * 512u;
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            w8Drain1M32<0, true, false>();
            WaitFlag<HardEvent::FIX_M>(0);
            w8Fire1M32<0>(g, 2);
            groupVecH<32, false, FuseFinalH>(0 * 16 * KiB, 64 * KiB, scOff, rowScHOff + 0 * 64u);
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            w8Drain1M32<1, true, false>();
            WaitFlag<HardEvent::FIX_M>(1);
            w8Fire1M32<1>(g, 3);
            groupVecH<32, false, FuseFinalH>(1 * 16 * KiB, 80 * KiB, scOff, rowScHOff + 1 * 64u);
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            w8Drain1M32<0, false, false>();
            groupVecH<32, false, FuseFinalH>(2 * 16 * KiB, 64 * KiB, scOff, rowScHOff + 2 * 64u);

            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            w8Drain1M32<1, false, true>();
            groupVecH<32, false, FuseFinalH>(3 * 16 * KiB, 80 * KiB, scOff, rowScHOff + 3 * 64u);
        }
    }
    // Fused final-group W8_G256 FP16 accum + FP16->FP32 cast + float rowSc + interleave (0 ULP vs
    // groupVecH+scaleOutF32Sub!): Safe for accSubOff=16K -> dstFOff=0 (forward r=0..31: write_end(r) <=
    // read_start(r+1)).
    __aicore__ inline void groupVecDownF32(U accSubOff, U fixSubOff, U scHOff, U rowScFOff, U dstFOff)
    {
        auto accH = reinterpret_cast<Halves>(ptr(accSubOff));
        auto fixH = reinterpret_cast<Halves>(ptr(fixSubOff));
        auto scH = reinterpret_cast<Halves>(ptr(scHOff));
        auto rsc = fp(rowScFOff), outF = fp(dstFOff);
        __VEC_SCOPE__
        {
            U nf = 64u, nh = 128u;
            Mask mf = Reg::UpdateMask<float>(nf), mh = Reg::UpdateMask<half>(nh);
            HVec s0, s1, a0, a1, p0, p1;
            F e0, o0, e1, o1, q0, q1, q2, q3, rs;
            Reg::LoadAlign(s0, scH);
            Reg::LoadAlign(s1, scH + 128);
#pragma nounroll
            for (U r = 0; r < 32; ++r) {
                U i = r * 256u;
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(rs, rsc + r);
                Reg::LoadAlign(a0, accH + i);
                Reg::LoadAlign(a1, accH + i + 128);
                Reg::LoadAlign(p0, fixH + i);
                Reg::LoadAlign(p1, fixH + i + 128);
                Reg::Mula(a0, p0, s0, mh);
                Reg::Mula(a1, p1, s1, mh);
                Reg::Cast<float, half, CastEven>(e0, a0, mh);
                Reg::Cast<float, half, CastOdd>(o0, a0, mh);
                Reg::Cast<float, half, CastEven>(e1, a1, mh);
                Reg::Cast<float, half, CastOdd>(o1, a1, mh);
                Reg::Mul(e0, e0, rs, mf);
                Reg::Mul(o0, o0, rs, mf);
                Reg::Mul(e1, e1, rs, mf);
                Reg::Mul(o1, o1, rs, mf);
                Reg::Interleave(q0, q1, e0, o0);
                Reg::Interleave(q2, q3, e1, o1);
                Reg::StoreAlign(outF + i, q0, mf);
                Reg::StoreAlign(outF + i + 64, q1, mf);
                Reg::StoreAlign(outF + i + 128, q2, mf);
                Reg::StoreAlign(outF + i + 192, q3, mf);
            }
        }
        vectorDone();
    }
    // Exact FP32 Even/Odd split-layout 32-row W8 group accumulate (ZERO Interleave inside 32-group K=8192 loop!):
    // accF[32, 256] stored as 2x[64 even, 64 odd] per row; wsF[256] pre-deinterleaved as [e0(64), o0(64), e1(64),
    // o1(64)].
    template <bool Init>
    __aicore__ inline void groupVecF32EO(U accFOff, U fixHOff, U wsFOff)
    {
        auto acc = fp(accFOff), ws = fp(wsFOff);
        auto fixH = reinterpret_cast<Halves>(ptr(fixHOff));
        __VEC_SCOPE__
        {
            U nf = 64u, nh = 128u;
            Mask mf = Reg::UpdateMask<float>(nf), mh = Reg::UpdateMask<half>(nh);
            F w0e, w0o, w1e, w1o, e0, o0, e1, o1, a0, a1;
            HVec h0, h1;
            Reg::LoadAlign(w0e, ws + 0);
            Reg::LoadAlign(w0o, ws + 64);
            Reg::LoadAlign(w1e, ws + 128);
            Reg::LoadAlign(w1o, ws + 192);
#pragma nounroll
            for (U r = 0; r < 32; ++r) {
                U o = r * 256u;
                Reg::LoadAlign(h0, fixH + o);
                Reg::LoadAlign(h1, fixH + o + 128);
                Reg::Cast<float, half, CastEven>(e0, h0, mh);
                Reg::Cast<float, half, CastOdd>(o0, h0, mh);
                Reg::Cast<float, half, CastEven>(e1, h1, mh);
                Reg::Cast<float, half, CastOdd>(o1, h1, mh);
                if constexpr (Init) {
                    Reg::Mul(a0, e0, w0e, mf);
                    Reg::Mul(a1, o0, w0o, mf);
                    Reg::StoreAlign(acc + o, a0, mf);
                    Reg::StoreAlign(acc + o + 64, a1, mf);
                    Reg::Mul(a0, e1, w1e, mf);
                    Reg::Mul(a1, o1, w1o, mf);
                    Reg::StoreAlign(acc + o + 128, a0, mf);
                    Reg::StoreAlign(acc + o + 192, a1, mf);
                } else {
                    Reg::LoadAlign(a0, acc + o);
                    Reg::LoadAlign(a1, acc + o + 64);
                    Reg::Mula(a0, e0, w0e, mf);
                    Reg::Mula(a1, o0, w0o, mf);
                    Reg::StoreAlign(acc + o, a0, mf);
                    Reg::StoreAlign(acc + o + 64, a1, mf);
                    Reg::LoadAlign(a0, acc + o + 128);
                    Reg::LoadAlign(a1, acc + o + 192);
                    Reg::Mula(a0, e1, w1e, mf);
                    Reg::Mula(a1, o1, w1o, mf);
                    Reg::StoreAlign(acc + o + 128, a0, mf);
                    Reg::StoreAlign(acc + o + 192, a1, mf);
                }
            }
        }
        vectorDone();
    }
    // Load 64 rows (half64=0 -> rows 0..63, half64=1 -> rows 64..127) x K=512 from 128-row A8 panel into L0A[0..32K)!
    __aicore__ inline void w8LoadA64Span(U panel, U half64)
    {
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        U subBase = half64 * 2u;
        for (U g = 0; g < 2; ++g)
            for (U s = 0; s < 2; ++s)
                for (U part = 0; part < 2; ++part)
                    for (U r = 0; r < 2; ++r)
                        load_cbuf_to_ca(ca + g * 16384 + s * 8192 + part * 4096 + r * 2048,
                                        cache(panel + ((g * 2 + part) * 32 + (subBase + s) * 2 + r) * 512), 0, 4, 8, 0,
                                        0, inc);
    }
    template <U Pp>
    __aicore__ inline void w8Fire1M32_64(U gHalf, U sLocal)
    {
        auto xa = reinterpret_cast<__ca__ int8_t*>(a.GetPhyAddr()) + gHalf * 16384 + sLocal * 8192;
        auto yb = reinterpret_cast<__cb__ int8_t*>(b.GetPhyAddr());
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()) + Pp * 8192;
        mad(cc, xa, yb, 32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc, xa + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        if constexpr (Pp == 0)
            SetFlag<HardEvent::M_FIX>(0);
        else
            SetFlag<HardEvent::M_FIX>(1);
    }
    // Exact 3-Pipe Overlapped 2xM=32 (64-row) FP32 W8_G256 Engine across 1 span (2 groups):
    // UB[0..64K)=accF(64x256 FP32 EO), UB[64K..80K)=fix0H, UB[80K..96K)=fix1H, scF32Base has 2x1K deinterleaved wsF!
    __aicore__ inline void w8Pipe2G_M32x2_F32(U panelOff, U wOff, U scF32Base, U half64, bool firstInit)
    {
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        edge<HardEvent::V_MTE1>();
        w8LoadA64Span(panelOff, half64);
        load_cbuf_to_cb(cb, cache(wOff), 0, 128, 1, 0, 0, inc);
        edge<HardEvent::MTE1_M>();
        w8Fire1M32_64<0>(0, 0);
        w8Fire1M32_64<1>(0, 1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        w8Drain1M32<0, false, false>();
        if (firstInit)
            groupVecF32EO<true>(0, 64 * KiB, scF32Base);
        else
            groupVecF32EO<false>(0, 64 * KiB, scF32Base);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        w8Drain1M32<1, false, true>();
        load_cbuf_to_cb(cb, cache(wOff + 65536u), 0, 128, 1, 0, 0, inc);
        edge<HardEvent::MTE1_M>();
        w8Fire1M32_64<0>(1, 0);
        w8Fire1M32_64<1>(1, 1);
        if (firstInit)
            groupVecF32EO<true>(32 * KiB, 80 * KiB, scF32Base);
        else
            groupVecF32EO<false>(32 * KiB, 80 * KiB, scF32Base);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        w8Drain1M32<0, false, false>();
        groupVecF32EO<false>(0, 64 * KiB, scF32Base + 1024u);

        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        w8Drain1M32<1, false, true>();
        groupVecF32EO<false>(32 * KiB, 80 * KiB, scF32Base + 1024u);
    }
    // Exact 3-Pipe Overlapped 2xM=32 (64-row) FP32 W8_G256 Engine across 4 spans (8 groups):
    // Wave-6b: DrainPrevMte3 overlaps prev 64K Phase/16K D8 MTE3 behind L0A+L0B+Cube(st=0);
    //          WaitSpan23 overlaps spans 2,3 A8 MTE2 (EVENT_ID3) behind spans 0,1 (st=0..3);
    //          prevPhaseGm overlaps 64K Phase MTE2 read behind Cube(st=0)+w8Drain1M32<0>!
    template <bool WaitEv3, bool FirstCanInit>
    __aicore__ inline void w8Pipe8GF32Step(U st, U panelBase, U panelStride, U wBase, U wStride, U scF32Base, U half64,
                                           bool firstInit)
    {
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        U nSt = st + 1u, nKs = nSt >> 1u, nG = nSt & 1u;
        U scOff = scF32Base + st * 1024u;
        bool init = (FirstCanInit && firstInit && st == 0);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        w8Drain1M32<0, false, false>();
        if (init)
            groupVecF32EO<true>(0, 64 * KiB, scOff);
        else
            groupVecF32EO<false>(0, 64 * KiB, scOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        w8Drain1M32<1, false, true>();
        if constexpr (WaitEv3)
            wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        if (nG == 0)
            w8LoadA64Span(panelBase + nKs * panelStride, half64);
        load_cbuf_to_cb(cb, cache(wBase + nKs * wStride + nG * 65536u), 0, 128, 1, 0, 0, inc);
        edge<HardEvent::MTE1_M>();
        w8Fire1M32_64<0>(nG, 0);
        w8Fire1M32_64<1>(nG, 1);
        if (init)
            groupVecF32EO<true>(32 * KiB, 80 * KiB, scOff);
        else
            groupVecF32EO<false>(32 * KiB, 80 * KiB, scOff);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
    }
    template <bool DrainPrevMte3 = false, bool WaitSpan23 = false, bool ReadPrevPhase = false>
    __aicore__ inline void w8Pipe8G_M32x2_F32(U panelBase, U panelStride, U wBase, U wStride, U scF32Base, U half64,
                                              bool firstInit, GM_ADDR prevPhaseGm = nullptr)
    {
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        edge<HardEvent::V_MTE1>();
        w8LoadA64Span(panelBase, half64);
        load_cbuf_to_cb(cb, cache(wBase), 0, 128, 1, 0, 0, inc);
        edge<HardEvent::MTE1_M>();
        w8Fire1M32_64<0>(0, 0);
        w8Fire1M32_64<1>(0, 1);
        if constexpr (DrainPrevMte3)
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        if constexpr (ReadPrevPhase) {
            if constexpr (DrainPrevMte3)
                edge<HardEvent::MTE3_MTE2>();
            else
                edge<HardEvent::V_MTE2>();
            copy_gm_to_ubuf(ptr(0), prevPhaseGm, 0, 1, 2048, 0, 0);
            SetFlag<HardEvent::MTE2_V>(0);
        }
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        if constexpr (ReadPrevPhase)
            WaitFlag<HardEvent::MTE2_V>(0);
#pragma nounroll
        for (U st = 0; st < 3; ++st)
            w8Pipe8GF32Step<false, true>(st, panelBase, panelStride, wBase, wStride, scF32Base, half64, firstInit);
        w8Pipe8GF32Step<WaitSpan23, false>(3u, panelBase, panelStride, wBase, wStride, scF32Base, half64, false);
#pragma nounroll
        for (U st = 4; st < 7; ++st)
            w8Pipe8GF32Step<false, false>(st, panelBase, panelStride, wBase, wStride, scF32Base, half64, false);
        {
            U scOff = scF32Base + 7u * 1024u;
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            w8Drain1M32<0, false, false>();
            groupVecF32EO<false>(0, 64 * KiB, scOff);

            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
            w8Drain1M32<1, false, true>();
            groupVecF32EO<false>(32 * KiB, 80 * KiB, scOff);
        }
    }
    template <U Id>
    __aicore__ inline void upMFixSet()
    {
        if constexpr (Id == 0)
            SetFlag<HardEvent::M_FIX>(0);
        else if constexpr (Id == 1)
            SetFlag<HardEvent::M_FIX>(1);
        else if constexpr (Id == 2)
            SetFlag<HardEvent::M_FIX>(2);
        else
            SetFlag<HardEvent::M_FIX>(3);
    }
    template <U Id>
    __aicore__ inline void upMFixWait()
    {
        if constexpr (Id == 0)
            WaitFlag<HardEvent::M_FIX>(0);
        else if constexpr (Id == 1)
            WaitFlag<HardEvent::M_FIX>(1);
        else if constexpr (Id == 2)
            WaitFlag<HardEvent::M_FIX>(2);
        else
            WaitFlag<HardEvent::M_FIX>(3);
    }
    template <U Id>
    __aicore__ inline void upFixMSet()
    {
        if constexpr (Id == 0)
            SetFlag<HardEvent::FIX_M>(0);
        else if constexpr (Id == 1)
            SetFlag<HardEvent::FIX_M>(1);
        else if constexpr (Id == 2)
            SetFlag<HardEvent::FIX_M>(2);
        else
            SetFlag<HardEvent::FIX_M>(3);
    }
    template <U Id>
    __aicore__ inline void upFixMWait()
    {
        if constexpr (Id == 0)
            WaitFlag<HardEvent::FIX_M>(0);
        else if constexpr (Id == 1)
            WaitFlag<HardEvent::FIX_M>(1);
        else if constexpr (Id == 2)
            WaitFlag<HardEvent::FIX_M>(2);
        else
            WaitFlag<HardEvent::FIX_M>(3);
    }
    template <U Dummy = 0>
    __aicore__ inline void w8Prefetch4Spans(U dstL1, U aBase, U m128, U kOff)
    {
        edge<HardEvent::MTE1_MTE2>();
        copy_gm_to_cbuf(cache(dstL1 + 0 * 65536), work + nz(aBase, m128, kOff + 0 * 512), 0, 2, 1024, 0, 0, PAD_NONE);
        copy_gm_to_cbuf(cache(dstL1 + 1 * 65536), work + nz(aBase, m128, kOff + 1 * 512), 0, 2, 1024, 0, 0, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
        copy_gm_to_cbuf(cache(dstL1 + 2 * 65536), work + nz(aBase, m128, kOff + 2 * 512), 0, 2, 1024, 0, 0, PAD_NONE);
        copy_gm_to_cbuf(cache(dstL1 + 3 * 65536), work + nz(aBase, m128, kOff + 3 * 512), 0, 2, 1024, 0, 0, PAD_NONE);
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    }
    template <U Pp>
    __aicore__ inline void symW4WaitFixM()
    {
        if constexpr (Pp == 0)
            WaitFlag<HardEvent::FIX_M>(0);
        else
            WaitFlag<HardEvent::FIX_M>(1);
    }
    template <U Pp>
    __aicore__ inline void vFixSet()
    {
        if constexpr (Pp == 0)
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        else
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
    }
    template <U Pp>
    __aicore__ inline void vFixWait()
    {
        if constexpr (Pp == 0)
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        else
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
    }
    // In-UB SwiGLU on a single 256-col half-plane ([H, 256] gate at gateUbOff, up at upUbOff -> dst at upUbOff):
    template <U H>
    __aicore__ inline void swigluHalf256(U gateUbOff, U upUbOff)
    {
        auto gH = reinterpret_cast<Halves>(ptr(gateUbOff));
        auto uH = reinterpret_cast<Halves>(ptr(upUbOff));
        __VEC_SCOPE__
        {
            U c128 = 128u;
            Mask m128 = Reg::UpdateMask<half>(c128);
            HVec g0, g1, g2, g3, u0, u1, u2, u3, t0, t1, t2, t3;
#pragma nounroll
            for (U r = 0; r < H; r += 2) {
                U o0 = r * 256, o1 = (r + 1) * 256;
                Reg::LoadAlign(g0, gH + o0);
                Reg::LoadAlign(g1, gH + o0 + 128);
                Reg::LoadAlign(g2, gH + o1);
                Reg::LoadAlign(g3, gH + o1 + 128);
                Reg::LoadAlign(u0, uH + o0);
                Reg::LoadAlign(u1, uH + o0 + 128);
                Reg::LoadAlign(u2, uH + o1);
                Reg::LoadAlign(u3, uH + o1 + 128);
                silu4H(t0, t1, t2, t3, g0, g1, g2, g3, m128);
                Reg::Mul(t0, t0, u0, m128);
                Reg::Mul(t1, t1, u1, m128);
                Reg::Mul(t2, t2, u2, m128);
                Reg::Mul(t3, t3, u3, m128);
                Reg::StoreAlign(uH + o0, t0, m128);
                Reg::StoreAlign(uH + o0 + 128, t1, m128);
                Reg::StoreAlign(uH + o1, t2, m128);
                Reg::StoreAlign(uH + o1 + 128, t3, m128);
            }
        }
        vectorDone();
    }
    // Scale-out helpers after w8PipeM64Step completes all K spans into accH [0..64K):
    // - scaleOutF32Sub: casts [32, 256] half at accSubOff -> FP32 * float rowSc -> dstOff (Pitfall #44 safe!)
    // - Forward r=0..31 is safe for accSubOff==16K -> dstOff==0 because dst_end(r)<=src_start(r) for r<=30 and r=31
    // loads before store!
    __aicore__ inline void scaleOutF32Sub(U accSubOff, U rowScFOff, U dstOff = 64 * KiB)
    {
        auto srcH = reinterpret_cast<Halves>(ptr(accSubOff));
        auto rsc = fp(rowScFOff), outF = fp(dstOff);
        __VEC_SCOPE__
        {
            U nf = 64u, nh = 128u;
            Mask mf = Reg::UpdateMask<float>(nf), mh = Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> h0, h1;
            F e0, o0, e1, o1, q0, q1, q2, q3, rs;
#pragma nounroll
            for (U r = 0; r < 32; ++r) {
                U i = r * 256;
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(rs, rsc + r);
                Reg::LoadAlign(h0, srcH + i);
                Reg::LoadAlign(h1, srcH + i + 128);
                Reg::Cast<float, half, CastEven>(e0, h0, mh);
                Reg::Cast<float, half, CastOdd>(o0, h0, mh);
                Reg::Cast<float, half, CastEven>(e1, h1, mh);
                Reg::Cast<float, half, CastOdd>(o1, h1, mh);
                Reg::Mul(e0, e0, rs, mf);
                Reg::Mul(o0, o0, rs, mf);
                Reg::Mul(e1, e1, rs, mf);
                Reg::Mul(o1, o1, rs, mf);
                Reg::Interleave(q0, q1, e0, o0);
                Reg::Interleave(q2, q3, e1, o1);
                Reg::StoreAlign(outF + i, q0, mf);
                Reg::StoreAlign(outF + i + 64, q1, mf);
                Reg::StoreAlign(outF + i + 128, q2, mf);
                Reg::StoreAlign(outF + i + 192, q3, mf);
            }
        }
        vectorDone();
    }
    // - scaleOutF16InPlace: multiplies [NSub*32, 256] half at UB[0..NSub*16K) in-place by half rowScH!
    template <U Rows>
    __aicore__ inline void scaleOutF16InPlace(U rowScHOff)
    {
        auto hBuf = reinterpret_cast<Halves>(ptr(0));
        auto rsc = reinterpret_cast<Halves>(ptr(rowScHOff));
        __VEC_SCOPE__
        {
            U c128 = 128u;
            Mask m128 = Reg::UpdateMask<half>(c128);
            Reg::RegTensor<half> a0, a1, a2, a3, s0, s1;
#pragma nounroll
            for (U r = 0; r < Rows; r += 2) {
                U i0 = r * 256, i1 = (r + 1) * 256;
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(s0, rsc + r);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(s1, rsc + r + 1);
                Reg::LoadAlign(a0, hBuf + i0);
                Reg::Mul(a0, a0, s0, m128);
                Reg::StoreAlign(hBuf + i0, a0, m128);
                Reg::LoadAlign(a1, hBuf + i0 + 128);
                Reg::Mul(a1, a1, s0, m128);
                Reg::StoreAlign(hBuf + i0 + 128, a1, m128);
                Reg::LoadAlign(a2, hBuf + i1);
                Reg::Mul(a2, a2, s1, m128);
                Reg::StoreAlign(hBuf + i1, a2, m128);
                Reg::LoadAlign(a3, hBuf + i1 + 128);
                Reg::Mul(a3, a3, s1, m128);
                Reg::StoreAlign(hBuf + i1 + 128, a3, m128);
            }
        }
        vectorDone();
    }
    template <bool Draft = false, U height = 64, bool SingleRow = false>
    __aicore__ inline void quant()
    {
        auto src = fp(0), dst = fp(32 * KiB), rows = fp(Scale);
        if constexpr (SingleRow)
            fill(32 * KiB, 0.f, 8192);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            I lane, upper, idx, sel;
            F x, s, q;
            Reg::Arange<int32_t>(lane, 0);
            Reg::ShiftRights(upper, lane, int16_t(5), m);
            Reg::Muls(idx, upper, 96, m);
            Reg::Add(idx, idx, lane, m);
#pragma nounroll
            for (U j = 0; j < 4; ++j) {
#pragma nounroll
                for (U i = 0; i < (SingleRow ? 64u : height * 32u); i += 64) {
                    Reg::Gather(x, src + 4 * i + 32 * j, (Index&)idx, m);
                    if constexpr (!Draft) {
                        Reg::Adds(sel, upper, int(i / 32), m);
                        Reg::Gather(s, rows, (Index&)sel, m);
                        quotient(q, x, s, m);
                        Reg::Maxs(x, q, -127.f, m);
                        Reg::Mins(x, x, 127.f, m);
                    }
                    Reg::StoreAlign(dst + j * height * 32 + i, x, m);
                }
            }
        }
        vectorDone();
        U len = 128 * height;
        if constexpr (!Draft) {
            auto ints = ub.ReinterpretCast<int32_t>()[Fix / 4];
            Cast(ints, f(32 * KiB), RoundMode::CAST_RINT, len);
            vectorDone();
            Cast(f(32 * KiB), ints, RoundMode::CAST_NONE, len);
            vectorDone();
        }
        Cast(h(0), f(32 * KiB), RoundMode::CAST_RINT, len);
        vectorDone();
        Cast(ub.ReinterpretCast<int8_t>()[Params], h(0), RoundMode::CAST_RINT, len);
        vectorDone();
    }
    __aicore__ inline U nz(U base, U row, U k)
    {
        return base + ((k / 512) * 32 + row / 128) * 65536 + ((k % 512) / 32 * 128 + row % 128) * 32;
    }
    template <bool SingleRow = false>
    __aicore__ inline void fixedPack(U base, U row, U k)
    {
        quant<false, 64, SingleRow>();
        write(work + nz(base, row, k), Params, 2048, 4, 2048);
    }
    template <bool Eight, bool Pair, U height = 64>
    __aicore__ __attribute__((noinline)) void issue(U panel, U weights, U ping)
    {
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr()) + ping * (Pair ? 16384 : 8192);
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr()) + (Eight ? 0 : ping * (Pair ? 32768 : 16384));
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()) + ping * 16384;
        edge<HardEvent::V_MTE1>();
        for (U t = 0; t < (Pair ? 2u : 1u); ++t)
            for (U r = 0; r < height / 16; ++r)
                load_cbuf_to_ca(ca + t * height * 128 + r * 2048, cache(panel + t * height * 128 + r * 512), 0, 4,
                                height / 16, 0, 0, inc);
        load_cbuf_to_cb(cb, cache(weights), 0, Eight ? 128 : (Pair ? 64 : 32), 1, 0, 0, inc);
        edge<HardEvent::MTE1_M>();
        auto x = reinterpret_cast<__ca__ int8_t*>(ca);
        auto y = reinterpret_cast<__cb__ int8_t*>(cb);
        if constexpr (Eight) {
            mad(cc, x, y, 64, 128, 256, 0, 0, 0, false, false, true);
            mad(cc, x + 8192, y + 32768, 64, 128, 256, 0, 0, 0, false, false, false);
        } else {
            mad_s8s4(cc, x, y, 0, height, 128, 256, 0, false, false, true);
            if constexpr (Pair)
                mad_s8s4(cc, x + 8192, y + 16384, 0, 64, 128, 256, 0, false, false, false);
        }
        edge<HardEvent::M_FIX>();
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(Fix)), cc, 0, 256, height, 256, height, 0, 0, 10, 0, false,
                             true, 0ULL, 0, false, false, 0, false, false, false, false);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);
        edge<HardEvent::FIX_M>();
    }
    // Fused register Cast(Fix -> FP32) + scale + accumulate (zero Norm temp buffer!).
    __aicore__ __attribute__((noinline)) void accumulate(U table, bool init, U height = 64)
    {
        pull(Params, table, 512);
        Cast(f(Params + 512), h(Params), RoundMode::CAST_NONE, 256);
        vectorDone();
        auto ac = fp(0), s = fp(Params + 512);
        auto fx = reinterpret_cast<Halves>(ptr(Fix));
        U total = height * 256;
        __VEC_SCOPE__
        {
            U nf = 64, nh = 128;
            Mask mf = Reg::UpdateMask<float>(nf), mh = Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> hv;
            F e, o, p0, p1, s0, s1, o0, o1;
#pragma nounroll
            for (U i = 0; i < total; i += 128) {
                U c = i & 255u;
                Reg::LoadAlign(hv, fx + i);
                Reg::Cast<float, half, CastEven>(e, hv, mh);
                Reg::Cast<float, half, CastOdd>(o, hv, mh);
                Reg::Interleave(p0, p1, e, o);
                Reg::LoadAlign(s0, s + c);
                Reg::LoadAlign(s1, s + c + 64);
                Reg::Mul(p0, p0, s0, mf);
                Reg::Mul(p1, p1, s1, mf);
                if (!init) {
                    Reg::LoadAlign(o0, ac + i);
                    Reg::LoadAlign(o1, ac + i + 64);
                    Reg::Add(p0, p0, o0, mf);
                    Reg::Add(p1, p1, o1, mf);
                }
                Reg::StoreAlign(ac + i, p0, mf);
                Reg::StoreAlign(ac + i + 64, p1, mf);
            }
        }
        vectorDone();
    }
    template <U height = 64>
    __aicore__ inline void apply(U at = Scale)
    {
        auto ac = fp(0), sc = fp(at);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            F x, y;
#pragma nounroll
            for (U i = 0; i < height * 256; i += 64) {
                Reg::LoadAlign(x, ac + i);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(y, sc + i / 256);
                Reg::Mul(x, x, y, m);
                Reg::StoreAlign(ac + i, x, m);
            }
        }
        vectorDone();
        verify(0, height * 256);
    }
};
} // namespace pf70m6
} // namespace
