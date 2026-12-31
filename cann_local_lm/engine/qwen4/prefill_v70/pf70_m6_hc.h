#pragma once
#include "pf70_m6_isa.h"

namespace {
namespace pf70m6 {
constexpr U Mixed = Phase + 6 * MiB, D8 = Phase + 4 * MiB, DS = Phase + 5 * MiB, Up = Phase + 54 * MiB;
constexpr U Input = 4 * W8;
struct Hyper : Engine {
    __aicore__ inline U liveRows(U row) { return valid - row < 64 ? valid - row : 64; }
    __aicore__ inline U xnOffset(U row, U k) { return XN + ((k / 2048 * 4096 + row) * 2048 + k % 2048) * 2; }
    __aicore__ inline void saveXn(U row, U k)
    {
        auto x = fp(0), s = fp(Factors), out = fp(32 * KiB);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            F a, b, q;
#pragma nounroll
            for (U i = 0; i < 8192; i += 64) {
                Reg::LoadAlign(a, x + i);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(b, s + i / 128);
                quotient(q, a, b, m);
                Reg::Maxs(q, q, -16.f, m);
                Reg::Mins(q, q, 16.f, m);
                Reg::StoreAlign(out + i, q, m);
            }
        }
        vectorDone();
        Cast(h(Fix), f(32 * KiB), RoundMode::CAST_RINT, 8192);
        vectorDone();
        write(work + xnOffset(row, k), Fix, 256, 64, 3840);
    }
    template <bool SingleRow = false>
    __aicore__ __attribute__((noinline)) void prepare(GM_ADDR master, U weights, U row)
    {
        U live = liveRows(row);
        fill(MaxRow, 0.f, 64);
        for (U s = 0; s < 4; ++s) {
            U rn = Norm + s * 256;
            fill(rn, 0.f, 64);
            for (U j = 0; j < 2048; j += 128) {
                stripRead(master + 4 * (s * 2048 + j), 32768, live);
                collect<false>(rn);
            }
            rms(rn, 2048);
            for (U k = s * 2048; k < (s + 1) * 2048; k += 128) {
                normalized(master + k * 4, bank + weights + k * 4, 32768, live, rn);
                collect<true>(MaxRow);
            }
        }
        scales();
        write(work + Meta + 4 * row, Scale, 256);
        write(work + SX + 4 * row, Factors, 256);
        for (U k = 0; k < 8192; k += 128) {
            normalized(master + k * 4, bank + weights + k * 4, 32768, live, Norm + (k / 2048) * 256);
            saveXn(row, k);
            fixedPack<SingleRow>(A8, row, k);
        }
    }
    __aicore__ inline void span(U l1dst, U base, U row, U k)
    {
        edge<HardEvent::MTE1_MTE2>();
        copy_gm_to_cbuf(cache(l1dst), work + nz(base, row, k), 0, 16, 64, 64, 0, PAD_NONE);
        edge<HardEvent::MTE2_MTE1>();
    }
    __aicore__ __attribute__((noinline)) void w8Window(U base, U row, U first)
    {
        for (U sp = 0; sp < 4; ++sp) {
            U slot = Input + 32768 * (sp % 2);
            span(slot, base, row, first * 512 + sp * 512);
            for (U g = 0; g < 2; ++g) {
                issue<true, true>(slot + 16384 * g, sp * W8 + 65536 * g, g);
                accumulate(sp * W8 + 131072 + 512 * g, !(first + sp + g));
            }
        }
    }
    __aicore__ inline void silu(U len)
    {
        auto x = fp(0);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            F a, b;
#pragma nounroll
            for (U i = 0; i < len; i += 64) {
                Reg::LoadAlign(a, x + i);
                Reg::Muls(a, a, 0.25f, m);
                sigmoid(b, a, m);
                Reg::Mul(a, a, b, m);
                Reg::StoreAlign(x + i, a, m);
            }
        }
        vectorDone();
    }
    // Weight-stationary M=32 2-group W8_G256 hc_down with M128 4-span A8 L1 reuse!
    template <bool SingleRow = false>
    __aicore__ __attribute__((noinline)) void down(U weights)
    {
        for (U first = 0; first < 16; first += 4) {
            ingress(0, bank + weights + first * W8, 4 * W8);
            for (U m128 = 0; m128 < valid; m128 += 128) {
                for (U ks = 0; ks < 4; ++ks)
                    ingress(Input + ks * 65536, work + nz(A8, m128, (first + ks) * 512), 65536);
                U rem = valid - m128;
                U nSub = rem < 128 ? (rem + 31) / 32 : 4;
                for (U sub = 0; sub < nSub; ++sub) {
                    U row = m128 + sub * 32;
                    auto partial = work + Phase + row * 1024;
                    if (first)
                        read(0, partial, 32768);
                    for (U ks = 0; ks < 4; ++ks)
                        spanW8_M32(Input + ks * 65536, 8, sub * 2, ks * W8, ks * W8 + 131072, first == 0 && ks == 0);
                    if (first == 12) {
                        read(Scale, work + Meta + row * 4, 128);
                        rowMulH<32, 256>(0, Scale);
                        verify(0, 8192);
                        silu(8192);
                    }
                    write(partial, 0, 32768);
                }
            }
        }
        for (U row = 0; row < valid; row += 64) {
            U live = liveRows(row);
            auto d = work + Phase + row * 1024;
            fill(MaxRow, 0, 64);
            for (U j = 0; j < 2; ++j) {
                stripRead(d + j * 512, 1024, live);
                collect<true>(MaxRow);
            }
            scales();
            write(work + DS + row * 4, Scale, 256);
            for (U j = 0; j < 2; ++j) {
                stripRead(d + j * 512, 1024, live);
                quant<false, 64, SingleRow>();
                write(work + D8 + row * 256 + j * 8192, Params, 8192);
            }
        }
    }
    // Fused 4-stream in-UB hc_up -> sigmoid * XN -> Mix (zero work+Up GM roundtrips & 1x Mix write!).
    // Captures only 4 base pointers (acc, fixH, ws, sd <= 5 -> zero PUSH_PB/DCCI spills).
    template <bool SingleRow = false>
    __aicore__ __attribute__((noinline)) void up(U weights)
    {
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        auto xa = reinterpret_cast<__ca__ int8_t*>(ca);
        auto yb = reinterpret_cast<__cb__ int8_t*>(cb);
        auto fixH = reinterpret_cast<Halves>(ptr(32 * KiB));

        for (U ctPair = 0; ctPair < 4; ++ctPair) {
            for (U s = 0; s < 4; ++s)
                ingress(s * W8, bank + weights + (s * 4 + ctPair) * W8, W8);
            for (U row = 0; row < valid; row += 64) {
                ingress(Input, work + D8 + row * 256, 16384);
                read(Weight, work + DS + row * 4, 256);
                read(Weight + 256, work + SX + row * 4, 256);
                U nSub = (valid - row < 64) ? (valid - row + 31) / 32 : 2;
                for (U sub = 0; sub < nSub; ++sub) {
                    U m = row + sub * 32;
                    U live32 = valid - m < 32 ? valid - m : 32;
                    edge<HardEvent::V_MTE1>();
                    for (U part = 0; part < 2; ++part)
                        for (U r = 0; r < 2; ++r)
                            load_cbuf_to_ca(ca + part * 4096 + r * 2048,
                                            cache(Input + part * 8192 + (sub * 2 + r) * 512), 0, 4, 4, 0, 0, inc);
                    for (U halfCt = 0; halfCt < 2; ++halfCt) {
                        U col = (ctPair * 2 + halfCt) * 256;
                        fill(0, 0, 8192);
                        for (U s = 0; s < 4; ++s) {
                            U wOff = s * W8 + halfCt * 65536, sOff = s * W8 + 131072 + halfCt * 512;
                            pull(96 * KiB, sOff, 512);
                            Cast(f(98 * KiB), h(96 * KiB), RoundMode::CAST_NONE, 256);
                            vectorDone();
                            edge<HardEvent::V_MTE1>();
                            load_cbuf_to_cb(cb, cache(wOff), 0, 128, 1, 0, 0, inc);
                            edge<HardEvent::MTE1_M>();
                            mad(cc, xa, yb, 32, 128, 256, 0, 0, 0, false, false, true);
                            mad(cc, xa + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
                            SetFlag<HardEvent::M_FIX>(1);
                            WaitFlag<HardEvent::M_FIX>(1);
                            set_fpc(0ULL);
                            copy_matrix_cc_to_ub(fixH, cc, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0,
                                                 false, false, 0, false, false, false, false);
                            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                            SetFlag<HardEvent::V_MTE1>(7);
                            WaitFlag<HardEvent::V_MTE1>(7);
                            edge<HardEvent::FIX_M>();
                            read(48 * KiB, work + xnOffset(m, s * 2048 + col), 512, 32, 3584);
                            auto acc = fp(0), ws = fp(98 * KiB), sd = fp(Weight) + sub * 32;
                            __VEC_SCOPE__
                            {
                                U nf = 64, nh = 128;
                                Mask mf = Reg::UpdateMask<float>(nf), mh = Reg::UpdateMask<half>(nh);
                                Reg::RegTensor<half> hu, hx;
                                F e, o, u0, u1, x0, x1, w0, w1, ds, rs, g0, g1, a0, a1;
#pragma nounroll
                                for (U i = 0; i < (SingleRow ? 256u : 8192u); i += 128) {
                                    U c0 = i & 255u, rIdx = i >> 8;
                                    Reg::LoadAlign(hu, fixH + i);
                                    Reg::Cast<float, half, CastEven>(e, hu, mh);
                                    Reg::Cast<float, half, CastOdd>(o, hu, mh);
                                    Reg::Interleave(u0, u1, e, o);
                                    Reg::LoadAlign(w0, ws + c0);
                                    Reg::LoadAlign(w1, ws + c0 + 64);
                                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(ds, sd + rIdx);
                                    Reg::Mul(u0, u0, w0, mf);
                                    Reg::Mul(u0, u0, ds, mf);
                                    Reg::Mul(u1, u1, w1, mf);
                                    Reg::Mul(u1, u1, ds, mf);
                                    sigmoid(g0, u0, mf);
                                    sigmoid(g1, u1, mf);
                                    Reg::LoadAlign(hx, fixH + 8192 + i);
                                    Reg::Cast<float, half, CastEven>(e, hx, mh);
                                    Reg::Cast<float, half, CastOdd>(o, hx, mh);
                                    Reg::Interleave(x0, x1, e, o);
                                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(rs, sd + 64 + rIdx);
                                    Reg::Mul(x0, x0, rs, mf);
                                    Reg::Mul(x1, x1, rs, mf);
                                    Reg::Mul(x0, x0, g0, mf);
                                    Reg::Mul(x1, x1, g1, mf);
                                    Reg::LoadAlign(a0, acc + i);
                                    Reg::LoadAlign(a1, acc + i + 64);
                                    Reg::Add(x0, x0, a0, mf);
                                    Reg::Add(x1, x1, a1, mf);
                                    Reg::StoreAlign(acc + i, x0, mf);
                                    Reg::StoreAlign(acc + i + 64, x1, mf);
                                }
                            }
                            vectorDone();
                        }
                        Muls(f(0), f(0), .25f, 8192);
                        vectorDone();
                        verify(0, 8192);
                        write(work + Mixed + m * 8192 + col * 4, 0, 1024, live32, 7168);
                    }
                }
            }
        }
    }
    template <bool SingleRow = false>
    __aicore__ __attribute__((noinline)) void publishX()
    {
        for (U row = 0; row < valid; row += 64) {
            U live = liveRows(row);
            auto x = work + Mixed + row * 8192;
            fill(MaxRow, 0, 64);
            for (U k = 0; k < 2048; k += 128) {
                stripRead(x + 4 * k, 8192, live);
                collect<true>(MaxRow);
            }
            scales();
            write(work + S2 + 4 * row, Scale, 256);
            for (U k = 0; k < 2048; k += 128) {
                stripRead(x + 4 * k, 8192, live);
                fixedPack<SingleRow>(A2, row, k);
            }
        }
    }
};
} // namespace pf70m6
} // namespace
