#pragma once
#include <stdint.h>
#include "kernel_operator.h"

#if __NPU_ARCH__ == 3003
namespace pf70isa {
using namespace AscendC;
using U = uint32_t;
using F = Reg::RegTensor<float>;
using I = Reg::RegTensor<int32_t>;
using Index = Reg::RegTensor<uint32_t>;
using Mask = Reg::MaskReg;
using Ub = __ubuf__ uint8_t*;
using Floats = __ubuf__ float*;
using L1 = __cbuf__ uint8_t*;
constexpr U KiB = 1024, MiB = 1024 * KiB, Acc = 0, Fix = 64 * KiB, Metadata = 96 * KiB;
constexpr U Health = 127 * KiB, Table = 1008 * KiB + 4096;
constexpr U W4Sym = 135168u, W4Aw4 = 139264u, W4Aw4Delta = 4096u;
static_assert(Table + 2048 <= 1016 * KiB && Health + 256 <= 128 * KiB && W4Aw4 == W4Sym + W4Aw4Delta);
constexpr Reg::CastTrait CastEven{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                  RoundMode::UNKNOWN};
constexpr Reg::CastTrait CastOdd{Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                 RoundMode::UNKNOWN};

template <HardEvent E>
__aicore__ inline void edge()
{
    SetFlag<E>(0);
    WaitFlag<E>(0);
}
__aicore__ inline void vectorDone() { PipeBarrier<PIPE_V>(); }

// Element indices, not byte offsets. A register spans eight rows of eight
// floats. Both the reduction and NZ writer consume the same logical strips.
__simd_callee__ inline void strip(I& index, int pitch, Mask& all)
{
    I lane, row;
    Reg::Arange<int32_t>(lane, 0);
    Reg::ShiftRights(row, lane, int16_t(3), all);
    Reg::Muls(row, row, pitch - 8, all);
    Reg::Add(index, row, lane, all);
}
__simd_callee__ inline void sigmoid(F& out, F& x, Mask& all)
{
    F one;
    Reg::Duplicate(one, 1.f, all);
    Reg::Maxs(out, x, -40.f, all);
    Reg::Mins(out, out, 40.f, all);
    Reg::Neg(out, out, all);
    Reg::Exp(out, out, all);
    Reg::Adds(out, out, 1.f, all);
    Reg::Div(out, one, out, all);
}
__simd_callee__ inline void checked(F& x, F& bad, float low, float high, Mask& all)
{
    F limit, one, zero;
    Mask good;
    Reg::Duplicate(one, 1.f, all);
    Reg::Duplicate(zero, 0.f, all);
    Reg::Duplicate(limit, low, all);
    Reg::Compare<float, CMPMODE::GE>(good, x, limit, all);
    Reg::Select(bad, bad, one, good);
    Reg::Select(x, x, zero, good);
    Reg::Duplicate(limit, high, all);
    Reg::Compare<float, CMPMODE::LE>(good, x, limit, all);
    Reg::Select(bad, bad, one, good);
    Reg::Select(x, x, zero, good);
}
__simd_callee__ inline void finiteCheck(F& x, F& bad, Mask& all)
{
    F ax, limit, one, zero;
    Mask good;
    Reg::Duplicate(one, 1.f, all);
    Reg::Duplicate(zero, 0.f, all);
    Reg::Duplicate(limit, 3.40282346e38f, all);
    Reg::Abs(ax, x, all);
    Reg::Compare<float, CMPMODE::LE>(good, ax, limit, all);
    Reg::Select(bad, bad, one, good);
    Reg::Select(x, x, zero, good);
}
// No numeric UB -> scalar crossings. The host must reject any nonzero lane.
struct Core {
    LocalTensor<uint8_t> ub, l1, a, b, c;
    __aicore__ inline Ub ptr(U off) { return reinterpret_cast<Ub>(ub.GetPhyAddr()) + off; }
    __aicore__ inline Floats fp(U off) { return reinterpret_cast<Floats>(ptr(off)); }
    __aicore__ inline L1 cache(U off) { return reinterpret_cast<L1>(l1.GetPhyAddr()) + off; }
    __aicore__ inline LocalTensor<float> f(U off) { return ub.ReinterpretCast<float>()[off / 4]; }
    __aicore__ inline LocalTensor<half> h(U off) { return ub.ReinterpretCast<half>()[off / 2]; }
    __aicore__ inline void fill(U off, float value, U count)
    {
        Duplicate(f(off), value, count);
        vectorDone();
    }
    __aicore__ inline void verify(U off, U elements, float low = -3.40282346e38f, float high = 3.40282346e38f)
    {
        auto data = fp(off), status = fp(Health);
        __VEC_SCOPE__
        {
            U count = 64;
            Mask all = Reg::UpdateMask<float>(count);
            F x, bad;
            Reg::LoadAlign(bad, status);
#pragma nounroll
            for (U i = 0; i < elements; i += 64) {
                Reg::LoadAlign(x, data + i);
                checked(x, bad, low, high, all);
                Reg::StoreAlign(data + i, x, all);
            }
            Reg::StoreAlign(status, bad, all);
        }
        vectorDone();
    }
    __aicore__ inline void narrow(U dst, U src, U elements)
    {
        verify(src, elements, -65504.f, 65504.f);
        Cast(h(dst), f(src), RoundMode::CAST_RINT, elements);
        vectorDone();
    }
    __aicore__ inline void widen(U dst, U src, U elements)
    {
        Cast(f(dst), h(src), RoundMode::CAST_NONE, elements);
        vectorDone();
        verify(dst, elements);
    }
    // Width and gaps in bytes. No burst exceeds 1024 blocks. The return
    // edges release the source as well as ordering a future GM reload.
    __aicore__ inline void read(U dst, GM_ADDR src, U width, U count = 1, U gap = 0)
    {
        edge<HardEvent::V_MTE2>();
        copy_gm_to_ubuf(ptr(dst), src, 0, count, width / 32, gap / 32, 0);
        edge<HardEvent::MTE2_V>();
    }
    __aicore__ inline void write(GM_ADDR dst, U src, U width, U count = 1, U gap = 0)
    {
        edge<HardEvent::V_MTE3>();
        copy_ubuf_to_gm(dst, ptr(src), 0, count, width / 32, 0, gap / 32);
        edge<HardEvent::MTE3_V>();
        edge<HardEvent::MTE3_MTE2>();
    }
    U generation, nonce, layer, capacity, start, valid, padded;
    // Only after the final drain: rebind dead UB [0,1024). Each scalar
    // clock word is duplicated to an aligned block, then packed by VF. The
    // second GM cache line is an in-place vector counter, not a host input.
    __aicore__ inline void complete(GM_ADDR out, uint64_t enter, uint64_t exit)
    {
        uint64_t elapsed = exit > enter ? exit - enter : 0;
        if (!elapsed)
            fill(Health, 1, 64);
        auto u = ub.ReinterpretCast<U>();
        Duplicate(u, U(13), 8);
        Duplicate(u[8], generation, 8);
        Duplicate(u[16], nonce, 8);
        Duplicate(u[24], layer, 8);
        Duplicate(u[32], start, 8);
        Duplicate(u[40], valid, 8);
        Duplicate(u[48], padded, 8);
        Duplicate(u[56], capacity, 8);
        Duplicate(u[64], U(enter), 8);
        Duplicate(u[72], U(enter >> 32), 8);
        Duplicate(u[80], U(exit), 8);
        Duplicate(u[88], U(exit >> 32), 8);
        Duplicate(u[96], U(elapsed), 8);
        Duplicate(u[104], U(elapsed >> 32), 8);
        Duplicate(u[112], U(!elapsed), 8);
        Duplicate(u[120], U(0), 8);
        vectorDone();
        fill(768, 0, 64);
        read(768, out + 64, 64);
        auto src = reinterpret_cast<__ubuf__ U*>(ptr(0));
        __VEC_SCOPE__
        {
            U n = 64;
            Mask all = Reg::UpdateMask<U>(n);
            I lane, mask;
            Index values, calls;
            Reg::Arange<int32_t>(lane, 0);
            Reg::Duplicate(mask, 15, all);
            Reg::And(lane, lane, mask, all);
            Reg::Muls(lane, lane, 8, all);
            Reg::Gather(values, src, (Index&)lane, all);
            Reg::StoreAlign(src + 128, values, all);
            Reg::LoadAlign(calls, src + 192);
            Reg::Adds(calls, calls, U(1), all);
            Reg::StoreAlign(src + 192, calls, all);
        }
        vectorDone();
        write(out + 64, 768, 64);
        write(out, 512, 64);
    }
    __aicore__ inline void pull(U dst, U src, U width, U count = 1, U gap = 0)
    {
        edge<HardEvent::V_MTE1>();
        copy_cbuf_to_ubuf(ptr(dst), cache(src), 0, count, width / 32, gap / 32, 0);
        edge<HardEvent::MTE1_V>();
    }
    __aicore__ inline void push(U dst, U src, U bytes)
    {
        edge<HardEvent::MTE1_MTE3>();
        edge<HardEvent::V_MTE3>();
        copy_ubuf_to_cbuf(cache(dst), ptr(src), 0, 1, bytes / 32, 0, 0);
        edge<HardEvent::MTE3_MTE1>();
        edge<HardEvent::MTE3_V>();
    }
    __aicore__ inline void ingress(U dst, GM_ADDR src, U bytes)
    {
        U bursts = bytes >> 15, rest = bytes & 32767;
        if (bursts) {
            edge<HardEvent::MTE1_MTE2>();
            copy_gm_to_cbuf(cache(dst), src, 0, bursts, 1024, 0, 0, PAD_NONE);
            edge<HardEvent::MTE2_MTE1>();
        }
        if (rest) {
            edge<HardEvent::MTE1_MTE2>();
            copy_gm_to_cbuf(cache(dst + bytes - rest), src + bytes - rest, 0, 1, rest / 32, 0, 0, PAD_NONE);
            edge<HardEvent::MTE2_MTE1>();
        }
    }
    __aicore__ inline void LoadFbufOnce()
    {
        constexpr U sDiv512 = 0x3B000000;
        auto tab = reinterpret_cast<__ubuf__ U*>(ptr(Metadata));
        __VEC_SCOPE__
        {
            U count = 64;
            Mask all = Reg::UpdateMask<U>(count);
            Index v, z, lo, hi;
            Reg::Duplicate(v, sDiv512, all);
            Reg::Duplicate(z, U(0), all);
            Reg::Interleave(lo, hi, v, z);
#pragma nounroll
            for (U j = 0; j < 512; j += 64)
                Reg::StoreAlign(tab + j, lo, all);
        }
        push(Table, Metadata, 2048);
        // Cold setup only. Directional flags alone left stale FB0 scales
        // in KirinX90 CAModel even with a correct L1 table readback.
        PipeBarrier<PIPE_ALL>();
        edge<HardEvent::FIX_MTE1>();
        copy_cbuf_to_fbuf(reinterpret_cast<__fbuf__ uint64_t*>(0), cache(Table), 1, 16, 0, 0);
        edge<HardEvent::MTE1_FIX>();
        PipeBarrier<PIPE_ALL>();
    }
    template <class Out, class In, U N, U Mode>
    __aicore__ inline void FixL0cToUb_M64(U dst, U src)
    {
        SetFlag<HardEvent::M_FIX>(1);
        WaitFlag<HardEvent::M_FIX>(1);
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ Out*>(ptr(dst)),
                             reinterpret_cast<__cc__ In*>(c.GetPhyAddr()) + src, 0, N, 64, N, 64, 0, 0, Mode, 0, false,
                             true, 0ULL, 0, false, false, 0, false, false, false, false);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);
        edge<HardEvent::FIX_M>();
    }
    // A: (m1,k1,m0,k0), B: (k1,n1,n0,k0). The inverse path reads
    // Bank-0 state directly, with no second permutation. Transposed A can
    // select either M64 half of the logical K^T using sourceCol.
    template <bool Bside, bool Transpose, bool Inverse = false>
    __aicore__ inline void fractal(U nd, U packed, U height, U width, U pitch, U sourceCol = 0)
    {
        auto base = fp(nd) + sourceCol, tile = fp(packed);
        __VEC_SCOPE__
        {
            U count = 64;
            Mask all = Reg::UpdateMask<float>(count);
            I lane, mask, inner, outer, idx, major, minor;
            F v;
            Reg::Arange<int32_t>(lane, 0);
            Reg::Duplicate(mask, 15, all);
            Reg::And(inner, lane, mask, all);
            Reg::ShiftRights(outer, lane, int16_t(4), all);
#pragma nounroll
            for (U block = 0; block < height * width; block += 64) {
                // Inverse B: ZN[k1,v1,v0,k0] -> ND[k,v]. For a 64-value
                // output strip the v offset inside ZN is exactly 16*lane.
                if constexpr (Inverse) {
                    static_assert(Bside && !Transpose);
                    U k = block / width, v0 = block % width;
                    Reg::Muls(idx, lane, 16, all);
                    Reg::Gather(v, tile + k / 16 * width * 16 + v0 * 16 + k % 16, (Index&)idx, all);
                    Reg::StoreAlign(base + block, v, all);
                } else {
                    U row = block / (16 * width) * 16, col = (block / 256) % (width / 16) * 16;
                    U delta = (block % 256) / 16;
                    if constexpr (Bside) {
                        Reg::Adds(major, inner, int(row), all);
                        Reg::Adds(minor, outer, int(col + delta), all);
                    } else {
                        Reg::Adds(major, outer, int(row + delta), all);
                        Reg::Adds(minor, inner, int(col), all);
                    }
                    if constexpr (Transpose) {
                        Reg::Muls(idx, minor, int(pitch), all);
                        Reg::Add(idx, idx, major, all);
                    } else {
                        Reg::Muls(idx, major, int(pitch), all);
                        Reg::Add(idx, idx, minor, all);
                    }
                    Reg::Gather(v, base, (Index&)idx, all);
                    Reg::StoreAlign(tile + block, v, all);
                }
            }
        }
        vectorDone();
    }
    // The private activation panel always has pitch 8, not 4. A W8 dot
    // consists of two separately packed K128 MADs sharing one L0C result.
    template <bool W8>
    __aicore__ inline void group(U panel, U first, U weights, U slot)
    {
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr()) + slot * (W8 ? 16384 : 8192);
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr()) + (W8 ? 0 : slot * 16384);
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()) + slot * 16384;
        // Last fixH reader -> next L0 loads -> MAD -> FIX. The erratum
        // fence after FIX alone does not order the preceding dequant VF.
        edge<HardEvent::V_MTE1>();
        for (U part = 0; part < (W8 ? 2u : 1u); ++part)
            for (U r = 0; r < 4; ++r)
                load_cbuf_to_ca(ca + part * 8192 + r * 2048, cache(panel + (first + part * 32 + r) * 512), 0, 4, 8, 0,
                                0, inc);
        load_cbuf_to_cb(cb, cache(weights), 0, W8 ? 128 : 32, 1, 0, 0, inc);
        edge<HardEvent::MTE1_M>();
        auto x = reinterpret_cast<__ca__ int8_t*>(ca);
        auto y = reinterpret_cast<__cb__ int8_t*>(cb);
        if constexpr (W8) {
            mad(cc, x, y, 64, 128, 256, 0, 0, 0, false, false, true);
            mad(cc, x + 8192, y + 32768, 64, 128, 256, 0, 0, 0, false, false, false);
        } else
            mad_s8s4(cc, x, y, 0, 64, 128, 256, 0, false, false, true);
        FixL0cToUb_M64<half, int32_t, 256, 10>(Fix, slot * 16384);
    }
    __aicore__ inline void dequant(U scales, bool init)
    {
        pull(Metadata, scales, 512);
        Cast(f(Metadata + 512), h(Metadata), RoundMode::CAST_NONE, 256);
        vectorDone();
        auto sum = fp(Acc), s = fp(Metadata + 512);
        auto fx = reinterpret_cast<__ubuf__ half*>(ptr(Fix));
        __VEC_SCOPE__
        {
            U nf = 64, nh = 128;
            Mask mf = Reg::UpdateMask<float>(nf), mh = Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> hv;
            F e, o, p0, p1, s0, s1, o0, o1;
#pragma nounroll
            for (U halfN = 0; halfN < 2; ++halfN) {
                U c = halfN * 128;
                Reg::LoadAlign(s0, s + c);
                Reg::LoadAlign(s1, s + c + 64);
#pragma nounroll
                for (U r = 0; r < 64; ++r) {
                    U i = r * 256 + c;
                    Reg::LoadAlign(hv, fx + i);
                    Reg::Cast<float, half, CastEven>(e, hv, mh);
                    Reg::Cast<float, half, CastOdd>(o, hv, mh);
                    Reg::Interleave(p0, p1, e, o);
                    Reg::Mul(p0, p0, s0, mf);
                    Reg::Mul(p1, p1, s1, mf);
                    if (!init) {
                        Reg::LoadAlign(o0, sum + i);
                        Reg::LoadAlign(o1, sum + i + 64);
                        Reg::Add(p0, p0, o0, mf);
                        Reg::Add(p1, p1, o1, mf);
                    }
                    Reg::StoreAlign(sum + i, p0, mf);
                    Reg::StoreAlign(sum + i + 64, p1, mf);
                }
            }
        }
        vectorDone();
    }
    // High-throughput M=16/32 4-group SymW4_B128 span (K=512, N=256):
    // - Pulls all 4 group scales (2 KiB) once before Cube/FIX (zero MTE1->UB in loop)
    // - Preloads all 4 A tiles + 64 KiB B chunk once into L0A/L0B
    // - Fires 4 mad_s8s4 into 128 KiB L0C[0..3] with overlapped FIX drain on slots 0..3
    // - Reduces all 4 half partials in registers via Reg::Cast -> 1 Acc read-write per K=512!
    // UB: [0..H*1024) Acc, [32K..32K+4*H*512) Fix0..3, [114K..116K) scalesH, [116K..120K) scalesF.
    template <U H = 32, bool SingleSiteLoop = false>
    __aicore__ inline void spanSymW4(U panel, U pitch16, U row16, U weights, U scales, bool init)
    {
        static_assert(H == 16 || H == 32);
        constexpr U elems = H * 256;
        constexpr U fixBase = 32 * KiB, scH = 114 * KiB, scF = 116 * KiB;
        pull(scH, scales, 2048);
        Cast(f(scF), h(scH), RoundMode::CAST_NONE, 1024);
        vectorDone();
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        auto fixH = reinterpret_cast<__ubuf__ half*>(ptr(fixBase));
        edge<HardEvent::V_MTE1>();
        for (U g = 0; g < 4; ++g)
            for (U r = 0; r < H / 16; ++r)
                load_cbuf_to_ca(ca + g * (H * 128) + r * 2048, cache(panel + (g * 4 * pitch16 + row16 + r) * 512), 0, 4,
                                pitch16, 0, 0, inc);
        load_cbuf_to_cb(cb, cache(weights), 0, 128, 1, 0, 0, inc);
        edge<HardEvent::MTE1_M>();
        auto xa = reinterpret_cast<__ca__ int8_t*>(ca);
        auto yb = reinterpret_cast<__cb__ int8_t*>(cb);
        if constexpr (SingleSiteLoop) {
#pragma nounroll
            for (U g = 0; g < 4; ++g) {
                mad_s8s4(cc + g * elems, xa + g * (H * 128), yb + g * 16384, 0, H, 128, 256, 0, false, false, true);
                SetFlag<HardEvent::M_FIX>(1);
                WaitFlag<HardEvent::M_FIX>(1);
                set_fpc(0ULL);
                copy_matrix_cc_to_ub(fixH + g * elems, cc + g * elems, 0, 256, H, 256, H, 0, 0, 10, 0, false, true,
                                     0ULL, 0, false, false, 0, false, false, false, false);
                set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                SetFlag<HardEvent::V_MTE1>(7);
                WaitFlag<HardEvent::V_MTE1>(7);
                edge<HardEvent::FIX_M>();
            }
        } else {
            mad_s8s4(cc + 0 * elems, xa + 0 * (H * 128), yb + 0 * 16384, 0, H, 128, 256, 0, false, false, true);
            SetFlag<HardEvent::M_FIX>(0);
            mad_s8s4(cc + 1 * elems, xa + 1 * (H * 128), yb + 1 * 16384, 0, H, 128, 256, 0, false, false, true);
            SetFlag<HardEvent::M_FIX>(1);
            mad_s8s4(cc + 2 * elems, xa + 2 * (H * 128), yb + 2 * 16384, 0, H, 128, 256, 0, false, false, true);
            SetFlag<HardEvent::M_FIX>(2);
            mad_s8s4(cc + 3 * elems, xa + 3 * (H * 128), yb + 3 * 16384, 0, H, 128, 256, 0, false, false, true);
            SetFlag<HardEvent::M_FIX>(3);
            set_fpc(0ULL);
            WaitFlag<HardEvent::M_FIX>(0);
            copy_matrix_cc_to_ub(fixH + 0 * elems, cc + 0 * elems, 0, 256, H, 256, H, 0, 0, 10, 0, false, true, 0ULL, 0,
                                 false, false, 0, false, false, false, false);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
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
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            SetFlag<HardEvent::V_MTE1>(7);
            WaitFlag<HardEvent::V_MTE1>(7);
            WaitFlag<HardEvent::M_FIX>(3);
            copy_matrix_cc_to_ub(fixH + 3 * elems, cc + 3 * elems, 0, 256, H, 256, H, 0, 0, 10, 0, false, true, 0ULL, 0,
                                 false, false, 0, false, false, false, false);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            SetFlag<HardEvent::V_MTE1>(7);
            WaitFlag<HardEvent::V_MTE1>(7);
            edge<HardEvent::FIX_M>();
        }
        auto acc = fp(0), sc = fp(scF);
        __VEC_SCOPE__
        {
            U nf = 64, nh = 128;
            Mask mf = Reg::UpdateMask<float>(nf), mh = Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> hv;
            F e, o, p0, p1, sum0, sum1;
            F s00, s01, s10, s11, s20, s21, s30, s31;
#pragma nounroll
            for (U halfN = 0; halfN < 2; ++halfN) {
                U cOff = halfN * 128;
                Reg::LoadAlign(s00, sc + 0 * 256 + cOff);
                Reg::LoadAlign(s01, sc + 0 * 256 + cOff + 64);
                Reg::LoadAlign(s10, sc + 1 * 256 + cOff);
                Reg::LoadAlign(s11, sc + 1 * 256 + cOff + 64);
                Reg::LoadAlign(s20, sc + 2 * 256 + cOff);
                Reg::LoadAlign(s21, sc + 2 * 256 + cOff + 64);
                Reg::LoadAlign(s30, sc + 3 * 256 + cOff);
                Reg::LoadAlign(s31, sc + 3 * 256 + cOff + 64);
#pragma nounroll
                for (U r = 0; r < H; ++r) {
                    U i = r * 256 + cOff;
                    Reg::LoadAlign(hv, fixH + i);
                    Reg::Cast<float, half, CastEven>(e, hv, mh);
                    Reg::Cast<float, half, CastOdd>(o, hv, mh);
                    Reg::Interleave(p0, p1, e, o);
                    Reg::Mul(sum0, p0, s00, mf);
                    Reg::Mul(sum1, p1, s01, mf);
                    if (!init) {
                        Reg::LoadAlign(p0, acc + i);
                        Reg::LoadAlign(p1, acc + i + 64);
                        Reg::Add(sum0, sum0, p0, mf);
                        Reg::Add(sum1, sum1, p1, mf);
                    }
                    Reg::LoadAlign(hv, fixH + 1 * elems + i);
                    Reg::Cast<float, half, CastEven>(e, hv, mh);
                    Reg::Cast<float, half, CastOdd>(o, hv, mh);
                    Reg::Interleave(p0, p1, e, o);
                    Reg::Mul(p0, p0, s10, mf);
                    Reg::Add(sum0, sum0, p0, mf);
                    Reg::Mul(p1, p1, s11, mf);
                    Reg::Add(sum1, sum1, p1, mf);
                    Reg::LoadAlign(hv, fixH + 2 * elems + i);
                    Reg::Cast<float, half, CastEven>(e, hv, mh);
                    Reg::Cast<float, half, CastOdd>(o, hv, mh);
                    Reg::Interleave(p0, p1, e, o);
                    Reg::Mul(p0, p0, s20, mf);
                    Reg::Add(sum0, sum0, p0, mf);
                    Reg::Mul(p1, p1, s21, mf);
                    Reg::Add(sum1, sum1, p1, mf);
                    Reg::LoadAlign(hv, fixH + 3 * elems + i);
                    Reg::Cast<float, half, CastEven>(e, hv, mh);
                    Reg::Cast<float, half, CastOdd>(o, hv, mh);
                    Reg::Interleave(p0, p1, e, o);
                    Reg::Mul(p0, p0, s30, mf);
                    Reg::Add(sum0, sum0, p0, mf);
                    Reg::Mul(p1, p1, s31, mf);
                    Reg::Add(sum1, sum1, p1, mf);
                    Reg::StoreAlign(acc + i, sum0, mf);
                    Reg::StoreAlign(acc + i + 64, sum1, mf);
                }
            }
        }
        vectorDone();
    }
    // High-throughput M=32 2-group W8_G256 span (K=512, N=256):
    // Pulls both group scales once, preloads all 16 KiB A tiles once into L0A,
    // executes 2x(2*mad -> FIX) into Fix0..Fix1, and fuses both in 1 register VF!
    __aicore__ inline void spanW8_M32(U panel, U pitch16, U row16, U weights, U scales, bool init)
    {
        constexpr U elems = 32 * 256;
        constexpr U fixBase = 32 * KiB, scH = 114 * KiB, scF = 116 * KiB;
        pull(scH, scales, 1024);
        Cast(f(scF), h(scH), RoundMode::CAST_NONE, 512);
        vectorDone();
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        auto fixH = reinterpret_cast<__ubuf__ half*>(ptr(fixBase));
        edge<HardEvent::V_MTE1>();
        for (U part = 0; part < 4; ++part)
            for (U r = 0; r < 2; ++r)
                load_cbuf_to_ca(ca + part * 4096 + r * 2048, cache(panel + (part * 4 * pitch16 + row16 + r) * 512), 0,
                                4, pitch16, 0, 0, inc);
        auto xa = reinterpret_cast<__ca__ int8_t*>(ca);
        auto yb = reinterpret_cast<__cb__ int8_t*>(cb);
        for (U g = 0; g < 2; ++g) {
            load_cbuf_to_cb(cb, cache(weights + g * 65536), 0, 128, 1, 0, 0, inc);
            edge<HardEvent::MTE1_M>();
            mad(cc + g * elems, xa + (g * 2 + 0) * 4096, yb, 32, 128, 256, 0, 0, 0, false, false, true);
            mad(cc + g * elems, xa + (g * 2 + 1) * 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
            SetFlag<HardEvent::M_FIX>(1);
            WaitFlag<HardEvent::M_FIX>(1);
            set_fpc(0ULL);
            copy_matrix_cc_to_ub(fixH + g * elems, cc + g * elems, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL,
                                 0, false, false, 0, false, false, false, false);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            SetFlag<HardEvent::V_MTE1>(7);
            WaitFlag<HardEvent::V_MTE1>(7);
            edge<HardEvent::FIX_M>();
        }
        auto acc = fp(0), sc = fp(scF);
        __VEC_SCOPE__
        {
            U nf = 64, nh = 128;
            Mask mf = Reg::UpdateMask<float>(nf), mh = Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> hv;
            F e, o, p0, p1, s00, s01, s10, s11, sum0, sum1;
#pragma nounroll
            for (U halfN = 0; halfN < 2; ++halfN) {
                U cOff = halfN * 128;
                Reg::LoadAlign(s00, sc + cOff);
                Reg::LoadAlign(s01, sc + cOff + 64);
                Reg::LoadAlign(s10, sc + 256 + cOff);
                Reg::LoadAlign(s11, sc + 256 + cOff + 64);
#pragma nounroll
                for (U r = 0; r < 32; ++r) {
                    U i = r * 256 + cOff;
                    Reg::LoadAlign(hv, fixH + i);
                    Reg::Cast<float, half, CastEven>(e, hv, mh);
                    Reg::Cast<float, half, CastOdd>(o, hv, mh);
                    Reg::Interleave(p0, p1, e, o);
                    Reg::Mul(sum0, p0, s00, mf);
                    Reg::Mul(sum1, p1, s01, mf);
                    if (!init) {
                        Reg::LoadAlign(p0, acc + i);
                        Reg::LoadAlign(p1, acc + i + 64);
                        Reg::Add(sum0, sum0, p0, mf);
                        Reg::Add(sum1, sum1, p1, mf);
                    }
                    Reg::LoadAlign(hv, fixH + elems + i);
                    Reg::Cast<float, half, CastEven>(e, hv, mh);
                    Reg::Cast<float, half, CastOdd>(o, hv, mh);
                    Reg::Interleave(p0, p1, e, o);
                    Reg::Mul(p0, p0, s10, mf);
                    Reg::Add(sum0, sum0, p0, mf);
                    Reg::Mul(p1, p1, s11, mf);
                    Reg::Add(sum1, sum1, p1, mf);
                    Reg::StoreAlign(acc + i, sum0, mf);
                    Reg::StoreAlign(acc + i + 64, sum1, mf);
                }
            }
        }
        vectorDone();
    }
    template <U H, U K>
    __aicore__ inline void rowMulH(U data, U factors)
    {
        static_assert(K == 64 || K == 128 || K == 256);
        auto x = fp(data), s = fp(factors);
        __VEC_SCOPE__
        {
            U count = 64;
            Mask all = Reg::UpdateMask<float>(count);
            F scale, val;
#pragma nounroll
            for (U offset = 0; offset < H * K; offset += 64) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scale, s + offset / K);
                Reg::LoadAlign(val, x + offset);
                Reg::Mul(val, val, scale, all);
                Reg::StoreAlign(x + offset, val, all);
            }
        }
        vectorDone();
    }
    // Expand a row factor only in registers. Each channel iteration consumes
    // the complete M64, including in the last physical tile.
    template <U K>
    __aicore__ inline void rowMul(U data, U factors)
    {
        static_assert(K == 64 || K == 128 || K == 256);
        auto x = fp(data), s = fp(factors);
        __VEC_SCOPE__
        {
            U count = 64;
            Mask all = Reg::UpdateMask<float>(count);
            F scale, val;
#pragma nounroll
            for (U offset = 0; offset < 64 * K; offset += 64) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scale, s + offset / K);
                Reg::LoadAlign(val, x + offset);
                Reg::Mul(val, val, scale, all);
                Reg::StoreAlign(x + offset, val, all);
            }
        }
        vectorDone();
    }
    // Source ND[64,128]. The four live accumulators are vertical over K/8;
    // the only horizontal reduction is within each block of eight lanes.
    template <bool Maximum>
    __aicore__ inline void reduce(U src, U rows, U scratch)
    {
        for (U halfId = 0; halfId < 2; ++halfId) {
            auto data = fp(src) + halfId * 4096, out = fp(scratch);
            __VEC_SCOPE__
            {
                U count = 64;
                Mask all = Reg::UpdateMask<float>(count);
                I idx;
                strip(idx, 128, all);
                F a0, a1, a2, a3;
                Reg::Duplicate(a0, 0.f, all);
                Reg::Duplicate(a1, 0.f, all);
                Reg::Duplicate(a2, 0.f, all);
                Reg::Duplicate(a3, 0.f, all);
#pragma nounroll
                for (U k = 0; k < 128; k += 8) {
                    vertical<Maximum>(a0, data + k, idx, all);
                    vertical<Maximum>(a1, data + 1024 + k, idx, all);
                    vertical<Maximum>(a2, data + 2048 + k, idx, all);
                    vertical<Maximum>(a3, data + 3072 + k, idx, all);
                }
                Reg::StoreAlign(out, a0, all);
                Reg::StoreAlign(out + 64, a1, all);
                Reg::StoreAlign(out + 128, a2, all);
                Reg::StoreAlign(out + 192, a3, all);
            }
            vectorDone();
            if constexpr (Maximum)
                BlockReduceMax<float>(f(rows + 128 * halfId), f(scratch), 4, 64, 1, 1, 8);
            else
                BlockReduceSum<float>(f(rows + 128 * halfId), f(scratch), 4, 64, 1, 1, 8);
            vectorDone();
        }
    }
    template <bool Maximum>
    __simd_callee__ static inline void vertical(F& acc, Floats x, I& idx, Mask& all)
    {
        F value;
        Reg::Gather(value, x, (Index&)idx, all);
        if constexpr (Maximum) {
            Reg::Abs(value, value, all);
            Reg::Max(acc, acc, value, all);
        } else {
            Reg::Mul(value, value, value, all);
            Reg::Add(acc, acc, value, all);
        }
    }
    __aicore__ inline void broadcast(U dst, U rows)
    {
        BrcbRepeatParams params{1, 8};
        for (U part = 0; part < 2; ++part)
            Brcb(f(dst + 1024 * part), f(rows + 128 * part), 4, params);
        vectorDone();
    }
    // 0..32 ND, 32..64 group-major quotient, 64..96 rounded int32,
    // 96..112 half, 112..120 packed bytes, 120..122 broadcast. RINT to
    // integer *before* narrowing: the half conversion is exact for [-127,127].
    __aicore__ inline void pack128(GM_ADDR nz, U scales)
    {
        constexpr U quot = 32 * KiB, integer = 64 * KiB, code = 112 * KiB, brc = 120 * KiB;
        broadcast(brc, scales);
        auto x = fp(0), s = fp(brc), q = fp(quot);
        __VEC_SCOPE__
        {
            U count = 64;
            Mask all = Reg::UpdateMask<float>(count);
            I idx;
            strip(idx, 128, all);
            F v, scale;
#pragma nounroll
            for (U g = 0; g < 16; ++g) {
#pragma nounroll
                for (U f8 = 0; f8 < 8; ++f8) {
                    Reg::Gather(v, x + f8 * 1024 + 8 * g, (Index&)idx, all);
                    Reg::LoadAlign(scale, s + 64 * f8);
                    Reg::Div(v, v, scale, all);
                    Reg::Maxs(v, v, -127.f, all);
                    Reg::Mins(v, v, 127.f, all);
                    Reg::StoreAlign(q + g * 512 + 64 * f8, v, all);
                }
            }
        }
        vectorDone();
        auto ints = ub.ReinterpretCast<int32_t>()[integer / 4];
        Cast(ints, f(quot), RoundMode::CAST_RINT, 8192);
        vectorDone();
        Cast(f(quot), ints, RoundMode::CAST_NONE, 8192);
        vectorDone();
        Cast(h(Metadata), f(quot), RoundMode::CAST_RINT, 8192);
        vectorDone();
        Cast(ub.ReinterpretCast<int8_t>()[code], h(Metadata), RoundMode::CAST_RINT, 8192);
        vectorDone();
        // Interleave four 8-byte groups in register pairs of u32. For word
        // w the source is [group=(w/2)%4, row=w/8, word=w%2].
        auto input = reinterpret_cast<__ubuf__ U*>(ptr(code));
        auto packed = reinterpret_cast<__ubuf__ U*>(ptr(quot));
        __VEC_SCOPE__
        {
            U count = 64;
            Mask all = Reg::UpdateMask<U>(count);
            I w, row, g, odd, mask, idx;
            Index bytes;
            Reg::Arange<int32_t>(w, 0);
            Reg::ShiftRights(row, w, int16_t(3), all);
            Reg::Muls(row, row, 2, all);
            Reg::Duplicate(mask, 6, all);
            Reg::And(g, w, mask, all);
            Reg::Muls(g, g, 64, all);
            Reg::Duplicate(mask, 1, all);
            Reg::And(odd, w, mask, all);
            Reg::Add(idx, row, g, all);
            Reg::Add(idx, idx, odd, all);
#pragma nounroll
            for (U j = 0; j < 32; ++j) {
                Reg::Gather(bytes, input + 512 * (j / 8) + 16 * (j % 8), (Index&)idx, all);
                Reg::StoreAlign(packed + 64 * j, bytes, all);
            }
        }
        vectorDone();
        write(nz, quot, 2048, 4, 2048);
    }
    // FlexAda AW4_B128 (139,264 B/ch, unscaled 1.0 * m_eff FP16) shared primitives:
    // 1. Fast 4-pull vectorized G_sum[16 groups, 64 rows] FP16 (2 KiB) from 4x32 KiB
    //    FRACTAL_NZ INT8 spans [k32=16, m64=64, k0=32] already resident in L1.
    //    Requires 50 KiB UB scratch at tmpUb (e.g. UB[0..50K) before main pipe loop),
    //    disjoint from dstGsumUb (2 KiB). Only 4 L1->UB pulls total (16x fewer barriers!).
    __aicore__ inline void aw4ComputeGsum2048ToUb(U aL1Base, U tmpUb, U dstGsumUb)
    {
        const U i8Buf = tmpUb;               // 32 KiB: full ks slice (4 groups x 8 KiB)
        const U hBuf = tmpUb + 32u * KiB;    // 16 KiB: Cast(8192 i8 -> 8192 f16) for 1 group
        const U pairRed = tmpUb + 48u * KiB; //  1 KiB: 4 x 256 B BlockReduceSum outputs
        auto dstH = reinterpret_cast<__ubuf__ half*>(ptr(dstGsumUb));
        auto red16 = reinterpret_cast<__ubuf__ uint16_t*>(ptr(pairRed));
        for (U ks = 0u; ks != 4u; ++ks) {
            pull(i8Buf, aL1Base + ks * 32768u, 32768u);
            for (U gInKs = 0u; gInKs != 4u; ++gInKs) {
                Cast(h(hBuf), ub.ReinterpretCast<int8_t>()[i8Buf + gInKs * 8192u], RoundMode::CAST_NONE, 8192u);
                vectorDone();
                Add(h(hBuf), h(hBuf), h(hBuf + 8192u), 4096u);
                vectorDone();
                Add(h(hBuf), h(hBuf), h(hBuf + 4096u), 2048u);
                vectorDone();
                BlockReduceSum<half>(h(pairRed + gInKs * 256u), h(hBuf), 16, 128, 1, 1, 8);
                vectorDone();
            }
            for (U p = 0u; p != 2u; ++p) {
                const U gPair = ks * 2u + p;
                auto src16 = red16 + p * 256u;
                __VEC_SCOPE__
                {
                    U nh = 128u, nu = 128u;
                    Mask mh = Reg::UpdateMask<half>(nh), m128 = Reg::UpdateMask<uint16_t>(nu);
                    Reg::RegTensor<int16_t> lane, idxE, idxO;
                    Reg::RegTensor<uint16_t> gE, gO;
                    Reg::RegTensor<half> vE, vO;
                    Reg::Arange<int16_t>(lane, int16_t(0));
                    Reg::Add(idxE, lane, lane, m128);
                    Reg::Adds(idxO, idxE, int16_t(1), m128);
                    Reg::Gather(gE, src16, (Reg::RegTensor<uint16_t>&)idxE, m128);
                    Reg::Gather(gO, src16, (Reg::RegTensor<uint16_t>&)idxO, m128);
                    vE = (Reg::RegTensor<half>&)gE;
                    vO = (Reg::RegTensor<half>&)gO;
                    Reg::Add(vE, vE, vO, mh);
                    Reg::StoreAlign(dstH + gPair * 128u, vE, mh);
                }
                vectorDone();
            }
        }
    }
    // Transpose one [16,Rows] half slab to [Rows/16,16,16]. Both the
    // group sums (Rows=64) and the real AW4 m_eff (Rows=256) are unscaled.
    // Unlike a packed s8 projection there is no FIX dequant factor here.
    template <U Rows>
    __aicore__ inline void aw4PackK16(U dst, U src)
    {
        static_assert(Rows == 64 || Rows == 256);
        auto in = reinterpret_cast<__ubuf__ uint16_t*>(ptr(src));
        auto out = reinterpret_cast<__ubuf__ uint16_t*>(ptr(dst));
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<uint16_t>(n);
            Reg::RegTensor<int16_t> lane, row, group, low;
            Reg::RegTensor<uint16_t> data;
            Reg::Arange<int16_t>(lane, int16_t(0));
            Reg::ShiftRights(row, lane, int16_t(4), m);
            Reg::Duplicate(low, int16_t(15), m);
            Reg::And(group, lane, low, m);
            Reg::Muls(group, group, int16_t(Rows), m);
            Reg::Add(group, group, row, m);
#pragma nounroll
            for (U r = 0; r < Rows; r += 8) {
                Reg::Gather(data, in + r, (Reg::RegTensor<uint16_t>&)group, m);
                Reg::StoreAlign(out + 16 * r, data, m);
            }
        }
        vectorDone();
    }
    // L1 contains native 136 KiB chunks, including both 8x256 bias slabs.
    // Scratch UB [0,16 KiB) is dead between planes / output tiles.
    __aicore__ inline void aw4PackBiasL1(U dst, U weights)
    {
        pull(0, weights + W4Sym, 4096);
        pull(4096, weights + W4Aw4 + W4Sym, 4096);
        aw4PackK16<256>(8192, 0);
        push(dst, 8192, 8192);
    }
    // Caller retires the last use of CA0/CB0 and CC0 via FIX->V->MTE1(7).
    // Input slabs are [K/16,64,16] and [K/16,256,16]; preserve K ordering.
    template <U K>
    __aicore__ inline void aw4LaunchBias(U sums, U weights)
    {
        static_assert(K == 16 || K == 32);
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        auto ccH = c.ReinterpretCast<half>(), caH = a.ReinterpretCast<half>(), cbH = b.ReinterpretCast<half>();
        MmadParams shape{};
        if constexpr (K == 16) {
            // HC requires a K128 reset. Only the first K16 of each A block
            // is live. Four N64 B windows start 2 KiB apart and overlap in
            // their zero-multiplied tails; initialize the union [0,22K).
            load_cbuf_to_ca(ca, cache(952 * KiB), 0, 32, 1, 0, 0, inc);
            for (U r = 0; r != 4; ++r)
                load_cbuf_to_ca(ca + r * 4096, cache(sums + r * 512), 0, 1, 1, 0, 0, inc);
            load_cbuf_to_cb(cb, cache(weights), 0, 16, 1, 0, 0, inc);
            load_cbuf_to_cb(cb + 8192, cache(952 * KiB), 0, 28, 1, 0, 0, inc);
            SetFlag<HardEvent::MTE1_M>(6);
            WaitFlag<HardEvent::MTE1_M>(6);
            shape.m = 64;
            shape.n = 64;
            shape.k = 128;
            shape.cmatrixInitVal = true;
            // All four outputs have the same M64 NZ pitch; one N256 FIX.
            Mmad(ccH, caH, cbH, shape);
            Mmad(ccH[4096], caH, cbH[1024], shape);
            Mmad(ccH[8192], caH, cbH[2048], shape);
            Mmad(ccH[12288], caH, cbH[3072], shape);
        } else {
            for (U r = 0; r != 4; ++r)
                load_cbuf_to_ca(ca + r * 1024, cache(sums + r * 512), 0, 2, 4, 0, 0, inc);
            load_cbuf_to_cb(cb, cache(weights), 0, 32, 1, 0, 0, inc);
            SetFlag<HardEvent::MTE1_M>(6);
            WaitFlag<HardEvent::MTE1_M>(6);
            shape.m = 64;
            shape.n = 256;
            shape.k = 32;
            shape.cmatrixInitVal = true;
            Mmad(ccH, caH, cbH, shape);
        }
        SetFlag<HardEvent::M_FIX>(6);
    }
    __aicore__ inline void aw4DrainBias(U dst)
    {
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID6);
        WaitFlag<HardEvent::M_FIX>(6);
        copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(ptr(dst)), reinterpret_cast<__cc__ half*>(c.GetPhyAddr()),
                             0, 256, 64, 256, 64, 0, 0, 0, 0, false, true, 0ULL, 0, false, false, 0, false, false,
                             false, false);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
        wait_flag(PIPE_FIX, PIPE_V, EVENT_ID6);
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);
    }
    // Reuse each broadcast across the two N128 halves of an N256 tile.
    template <bool ApplyScale = false>
    __aicore__ inline void aw4AddMBias8GroupsM32(U ao, U mo, U go, U so = 0)
    {
        auto a = (__ubuf__ half*)ptr(ao), w = (__ubuf__ half*)ptr(mo), g = (__ubuf__ half*)ptr(go),
             sc = (__ubuf__ half*)ptr(so);
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            Reg::RegTensor<half> v, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12, w13, w14, w15, a0, a1, a2,
                a3;
            Reg::LoadAlign(w0, w + 0u);
            Reg::LoadAlign(w1, w + 128u);
            Reg::LoadAlign(w2, w + 256u);
            Reg::LoadAlign(w3, w + 384u);
            Reg::LoadAlign(w4, w + 512u);
            Reg::LoadAlign(w5, w + 640u);
            Reg::LoadAlign(w6, w + 768u);
            Reg::LoadAlign(w7, w + 896u);
            Reg::LoadAlign(w8, w + 1024u);
            Reg::LoadAlign(w9, w + 1152u);
            Reg::LoadAlign(w10, w + 1280u);
            Reg::LoadAlign(w11, w + 1408u);
            Reg::LoadAlign(w12, w + 1536u);
            Reg::LoadAlign(w13, w + 1664u);
            Reg::LoadAlign(w14, w + 1792u);
            Reg::LoadAlign(w15, w + 1920u);
#pragma nounroll
            for (U r = 0; r < 32; r += 2) {
                Reg::LoadAlign(a0, a + r * 256 + 0u);
                Reg::LoadAlign(a1, a + r * 256 + 128u);
                Reg::LoadAlign(a2, a + r * 256 + 256u);
                Reg::LoadAlign(a3, a + r * 256 + 384u);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 0u + r + 0u);
                Reg::Mula(a0, w0, v, m);
                Reg::Mula(a1, w1, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 0u + r + 1u);
                Reg::Mula(a2, w0, v, m);
                Reg::Mula(a3, w1, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 64u + r + 0u);
                Reg::Mula(a0, w2, v, m);
                Reg::Mula(a1, w3, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 64u + r + 1u);
                Reg::Mula(a2, w2, v, m);
                Reg::Mula(a3, w3, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 128u + r + 0u);
                Reg::Mula(a0, w4, v, m);
                Reg::Mula(a1, w5, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 128u + r + 1u);
                Reg::Mula(a2, w4, v, m);
                Reg::Mula(a3, w5, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 192u + r + 0u);
                Reg::Mula(a0, w6, v, m);
                Reg::Mula(a1, w7, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 192u + r + 1u);
                Reg::Mula(a2, w6, v, m);
                Reg::Mula(a3, w7, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 256u + r + 0u);
                Reg::Mula(a0, w8, v, m);
                Reg::Mula(a1, w9, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 256u + r + 1u);
                Reg::Mula(a2, w8, v, m);
                Reg::Mula(a3, w9, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 320u + r + 0u);
                Reg::Mula(a0, w10, v, m);
                Reg::Mula(a1, w11, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 320u + r + 1u);
                Reg::Mula(a2, w10, v, m);
                Reg::Mula(a3, w11, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 384u + r + 0u);
                Reg::Mula(a0, w12, v, m);
                Reg::Mula(a1, w13, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 384u + r + 1u);
                Reg::Mula(a2, w12, v, m);
                Reg::Mula(a3, w13, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 448u + r + 0u);
                Reg::Mula(a0, w14, v, m);
                Reg::Mula(a1, w15, v, m);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + 448u + r + 1u);
                Reg::Mula(a2, w14, v, m);
                Reg::Mula(a3, w15, v, m);
                if constexpr (ApplyScale) {
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, sc + r + 0u);
                    Reg::Mul(a0, a0, v, m);
                    Reg::Mul(a1, a1, v, m);
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, sc + r + 1u);
                    Reg::Mul(a2, a2, v, m);
                    Reg::Mul(a3, a3, v, m);
                }
                Reg::StoreAlign(a + r * 256 + 0u, a0, m);
                Reg::StoreAlign(a + r * 256 + 128u, a1, m);
                Reg::StoreAlign(a + r * 256 + 256u, a2, m);
                Reg::StoreAlign(a + r * 256 + 384u, a3, m);
            }
        }
        vectorDone();
    }
    // 3. K=2048 (2 AW4 chunks, 16 groups) plane bias + final SC2H scale for pf70_hc_ap.
    //    Uses caller's free 8 KiB UB scratch (F_EV_OFF / F_OD_OFF before setVFix) for M0+M1
    //    and UB[120K..122K) for gsum[16,64] (pulled ONCE on sub0, reused on sub1!).
    template <bool PullGsum>
    __aicore__ inline void aw4ApplyPlaneMBiasFast(U accOff, U mScratch8K, U wCurL1, U gsumTileL1, U sc2HOff,
                                                  U subRowByteOff)
    {
        SetFlag<HardEvent::V_MTE1>(5);
        WaitFlag<HardEvent::V_MTE1>(5);
        if constexpr (PullGsum) {
            copy_cbuf_to_ubuf(ptr(120u * KiB), cache(gsumTileL1), 0, 1, 64, 0, 0);
        }
        copy_cbuf_to_ubuf(ptr(mScratch8K), cache(wCurL1 + 135168u), 0, 1, 128, 0, 0);
        copy_cbuf_to_ubuf(ptr(mScratch8K + 4u * KiB), cache(wCurL1 + W4Aw4 + 135168u), 0, 1, 128, 0, 0);
        SetFlag<HardEvent::MTE1_V>(5);
        WaitFlag<HardEvent::MTE1_V>(5);
        aw4AddMBias8GroupsM32<false>(accOff, mScratch8K, 120u * KiB + 0u + subRowByteOff, 0u);
        aw4AddMBias8GroupsM32<true>(accOff, mScratch8K + 4u * KiB, 120u * KiB + 1024u + subRowByteOff, sc2HOff);
    }
    // 4. K=4096 (4 AW4 chunks, 32 groups) N-tile bias for pf70_gdn_ao & pf70_qsa_ao.
    //    Uses precomputed gsumUb (4 KiB = [32,64] already pulled via async MTE2!) +
    //    mScratch16K (16 KiB in F_A / F_B before aoCastScaleCheck32!) with 1 single MTE1 wait!
    template <bool FourRows = false>
    __aicore__ inline void aw4ApplyChunk4MBiasFast(U accOff, U mScratch16K, U wSlot0, U wSlot1, U gsumUb,
                                                   U subRowByteOff)
    {
        SetFlag<HardEvent::V_MTE1>(5);
        WaitFlag<HardEvent::V_MTE1>(5);
        copy_cbuf_to_ubuf(ptr(mScratch16K + 0u * KiB), cache(wSlot0 + 135168u), 0, 1, 128, 0, 0);
        copy_cbuf_to_ubuf(ptr(mScratch16K + 4u * KiB), cache(wSlot0 + W4Aw4 + 135168u), 0, 1, 128, 0, 0);
        copy_cbuf_to_ubuf(ptr(mScratch16K + 8u * KiB), cache(wSlot1 + 135168u), 0, 1, 128, 0, 0);
        copy_cbuf_to_ubuf(ptr(mScratch16K + 12u * KiB), cache(wSlot1 + W4Aw4 + 135168u), 0, 1, 128, 0, 0);
        SetFlag<HardEvent::MTE1_V>(5);
        WaitFlag<HardEvent::MTE1_V>(5);
        if constexpr (FourRows) {
            // Four independent rows, but exactly the original group order per lane.
            auto acc = reinterpret_cast<__ubuf__ half*>(ptr(accOff));
            auto w = reinterpret_cast<__ubuf__ half*>(ptr(mScratch16K));
            auto g = reinterpret_cast<__ubuf__ half*>(ptr(gsumUb + subRowByteOff));
            __VEC_SCOPE__
            {
                U n = 128;
                Mask m = Reg::UpdateMask<half>(n);
                Reg::RegTensor<half> v, lo, hi, a0, a1, a2, a3, a4, a5, a6, a7;
#pragma nounroll
                for (U r = 0; r < 32; r += 4) {
                    auto row = acc + r * 256;
                    Reg::LoadAlign(a0, row);
                    Reg::LoadAlign(a1, row + 128);
                    Reg::LoadAlign(a2, row + 256);
                    Reg::LoadAlign(a3, row + 384);
                    Reg::LoadAlign(a4, row + 512);
                    Reg::LoadAlign(a5, row + 640);
                    Reg::LoadAlign(a6, row + 768);
                    Reg::LoadAlign(a7, row + 896);
#pragma nounroll
                    for (U k = 0; k < 32; ++k) {
                        Reg::LoadAlign(lo, w + k * 256);
                        Reg::LoadAlign(hi, w + k * 256 + 128);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + k * 64 + r);
                        Reg::Mula(a0, lo, v, m);
                        Reg::Mula(a1, hi, v, m);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + k * 64 + r + 1);
                        Reg::Mula(a2, lo, v, m);
                        Reg::Mula(a3, hi, v, m);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + k * 64 + r + 2);
                        Reg::Mula(a4, lo, v, m);
                        Reg::Mula(a5, hi, v, m);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(v, g + k * 64 + r + 3);
                        Reg::Mula(a6, lo, v, m);
                        Reg::Mula(a7, hi, v, m);
                    }
                    Reg::StoreAlign(row, a0, m);
                    Reg::StoreAlign(row + 128, a1, m);
                    Reg::StoreAlign(row + 256, a2, m);
                    Reg::StoreAlign(row + 384, a3, m);
                    Reg::StoreAlign(row + 512, a4, m);
                    Reg::StoreAlign(row + 640, a5, m);
                    Reg::StoreAlign(row + 768, a6, m);
                    Reg::StoreAlign(row + 896, a7, m);
                }
            }
            vectorDone();
            return;
        }
        aw4AddMBias8GroupsM32<false>(accOff, mScratch16K + 0u * KiB, gsumUb + 0u + subRowByteOff, 0u);
        aw4AddMBias8GroupsM32<false>(accOff, mScratch16K + 4u * KiB, gsumUb + 1024u + subRowByteOff, 0u);
        aw4AddMBias8GroupsM32<false>(accOff, mScratch16K + 8u * KiB, gsumUb + 2048u + subRowByteOff, 0u);
        aw4AddMBias8GroupsM32<false>(accOff, mScratch16K + 12u * KiB, gsumUb + 3072u + subRowByteOff, 0u);
    }
};
} // namespace pf70isa
#else
#error "pf70 requires KirinX90 dav-l300"
#endif
