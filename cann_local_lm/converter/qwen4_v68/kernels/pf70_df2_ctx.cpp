// OMC 5 (v70-pf-mhc Wave-3): Weight-stationary DFlash2 Context Ingestion with
// 1-read L1 encodeStripe + fast int8 NZ packing, 2-L0C / 2-FIX overlapped Cube || Vector,
// native 128-wide .f16 contributionF16, and L1-fused RMSNorm+Encode!
#include "pf70_m6_isa.h"

namespace {
namespace pf70m6 {
constexpr U Tap = 352 * MiB, Rotary = Phase + 20 * MiB;
// Free 75 MiB region in PF70_PHASE_UNION [22..96 MiB) for weight-stationary encoded stripes:
// [2048, 10240] int8 = 20 MiB at Phase+22M; [2048, 80] {sc, gs} = 1.25 MiB at Phase+42M.
constexpr U StripeAll = Phase + 22 * MiB, CoeffAll = Phase + 42 * MiB;
constexpr U DraftA0 = 776 * KiB, DraftA1 = 840 * KiB;
constexpr U GSum = Scale + 256, Inverse = Scale + 512, One = Scale + 768;
constexpr U Groups = 100 * KiB, Values = 102 * KiB;
static_assert(DraftA1 + 64 * KiB <= 1008 * KiB && CoeffAll + 32 * 80 * 512 <= Phase + 96 * MiB);
static_assert(6 * W8 <= DraftA0 && 4 * 139264 <= DraftA0);

constexpr Reg::CastTrait UnpackF16ToF32{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                        RoundMode::UNKNOWN};
constexpr Reg::CastTrait PackF32ToF16{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                      RoundMode::CAST_RINT};

enum DraftFormat { W, A256, A128 };

struct Context : Engine {
    GM_ADDR aux;
    GM_ADDR state;
    __aicore__ inline void table(bool small)
    {
        U bits = small ? 0x3a000000u : 0x3b800000u;
        U offset = 1008 * KiB + (small ? 4096 : 0);
        auto p = reinterpret_cast<__ubuf__ U*>(ptr(0));
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<U>(n);
            Index b, z, l, h;
            Reg::Duplicate(b, bits, m);
            Reg::Duplicate(z, U(0), m);
            Reg::Interleave(l, h, b, z);
#pragma nounroll
            for (U i = 0; i < 512; i += 64)
                Reg::StoreAlign(p + i, l, m);
        }
        vectorDone();
        push(offset, 0, 2048);
        PipeBarrier<PIPE_ALL>();
        edge<HardEvent::FIX_MTE1>();
        copy_cbuf_to_fbuf(reinterpret_cast<__fbuf__ uint64_t*>(0), cache(offset), 1, 16, 0, 0);
        edge<HardEvent::MTE1_FIX>();
        PipeBarrier<PIPE_ALL>();
    }
    // Fused MaxAbs + Sum reduction over [64, 128] FP32 at UB 0 -> accumulates into MaxRow & GSum in 1 pass!
    __aicore__ inline void fastReduceMaxAndSum()
    {
        auto x = fp(0), tMax = fp(32 * KiB), tSum = fp(48 * KiB);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            F a, b, aa, ab;
#pragma nounroll
            for (U r = 0; r < 64; ++r) {
                Reg::LoadAlign(a, x + r * 128);
                Reg::LoadAlign(b, x + r * 128 + 64);
                Reg::Abs(aa, a, m);
                Reg::Abs(ab, b, m);
                Reg::Max(aa, aa, ab, m);
                Reg::StoreAlign(tMax + r * 64, aa, m);
                Reg::Add(a, a, b, m);
                Reg::StoreAlign(tSum + r * 64, a, m);
            }
        }
        vectorDone();
        BlockReduceMax<float>(f(64 * KiB), f(32 * KiB), 64, 64, 1, 1, 8);
        vectorDone();
        BlockReduceMax<float>(f(TmpRow), f(64 * KiB), 8, 64, 1, 1, 8);
        vectorDone();
        Max(f(MaxRow), f(MaxRow), f(TmpRow), 64);
        vectorDone();
        BlockReduceSum<float>(f(64 * KiB), f(48 * KiB), 64, 64, 1, 1, 8);
        vectorDone();
        BlockReduceSum<float>(f(TmpRow), f(64 * KiB), 8, 64, 1, 1, 8);
        vectorDone();
        Add(f(GSum), f(GSum), f(TmpRow), 64);
        vectorDone();
    }
    // Gather-free 2-step BlockReduce over [64, 128] -> [64] SumSq using ONLY [96K..105K) (preserves UB[32K..64K)!).
    __aicore__ inline void fastRowReduceSq96K(U dst)
    {
        auto x = fp(0), t = fp(96 * KiB);
        for (U r32 = 0; r32 != 2; ++r32) {
            __VEC_SCOPE__
            {
                U n = 64;
                Mask m = Reg::UpdateMask<float>(n);
                F a, b;
#pragma nounroll
                for (U r = 0; r < 32; ++r) {
                    U ro = (r32 * 32 + r) * 128;
                    Reg::LoadAlign(a, x + ro);
                    Reg::LoadAlign(b, x + ro + 64);
                    Reg::Mul(a, a, a, m);
                    Reg::Mul(b, b, b, m);
                    Reg::Add(a, a, b, m);
                    Reg::StoreAlign(t + r * 64, a, m);
                }
            }
            vectorDone();
            BlockReduceSum<float>(f(104 * KiB + r32 * 1024), f(96 * KiB), 32, 64, 1, 1, 8);
            vectorDone();
        }
        BlockReduceSum<float>(f(dst), f(104 * KiB), 8, 64, 1, 1, 8);
        vectorDone();
    }
    // Fast 1-pass scale + int8 + uint32 NZ pack [64, 128] FP32 (at UB 0) -> 8 KiB NZ at UB Params!
    __aicore__ inline void fastQuantDraft128()
    {
        auto x = fp(0), inv = fp(Inverse);
        auto hDst = reinterpret_cast<Halves>(ptr(64 * KiB));
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            F v, r;
            HVec hv;
#pragma nounroll
            for (U i = 0; i < 8192; i += 64) {
                Reg::LoadAlign(v, x + i);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(r, inv + (i >> 7));
                Reg::Mul(v, v, r, m);
                Reg::Cast<half, float, PackF32ToF16>(hv, v, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hDst + i, hv, m);
            }
        }
        vectorDone();
        Cast(ub.ReinterpretCast<int8_t>()[80 * KiB], h(64 * KiB), RoundMode::CAST_RINT, 8192);
        vectorDone();
        auto input = reinterpret_cast<__ubuf__ U*>(ptr(80 * KiB));
        auto packed = reinterpret_cast<__ubuf__ U*>(ptr(Params));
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
    }
    __aicore__ inline void activationScale()
    {
        auto mx = fp(MaxRow), sc = fp(Scale), gs = fp(GSum), inv = fp(Inverse);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n), tiny;
            F a, b, v, t, zero, s, q;
            Reg::LoadAlign(a, mx);
            Reg::LoadAlign(s, gs);
            Reg::Duplicate(zero, 0.f, m);
            Reg::Duplicate(t, 1.e-12f, m);
            Reg::Compare<float, CMPMODE::LE>(tiny, a, t, m);
            Reg::Max(v, a, t, m);
            Reg::Duplicate(b, 127.f, m);
            quotient(q, b, v, m);
            Reg::Select(q, zero, q, tiny);
            Reg::StoreAlign(inv, q, m);
            Reg::Muls(a, a, 4.f / 127.f, m);
            Reg::Select(a, zero, a, tiny);
            Reg::StoreAlign(sc, a, m);
            Reg::Muls(s, s, 0.25f, m);
            Reg::Mul(s, s, q, m);
            Reg::StoreAlign(gs, s, m);
        }
        vectorDone();
        verify(Scale, 192);
    }
    template <bool ComputeSum = true>
    __aicore__ inline void activationScaleFast()
    {
        auto mx = fp(MaxRow), sc = fp(Scale), gs = fp(GSum), inv = fp(Inverse);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n), tiny;
            F a, b, v, t, zero, s, q;
            Reg::LoadAlign(a, mx);
            Reg::Duplicate(zero, 0.f, m);
            Reg::Duplicate(t, 1.e-12f, m);
            Reg::Compare<float, CMPMODE::LE>(tiny, a, t, m);
            Reg::Max(v, a, t, m);
            Reg::Duplicate(b, 127.f, m);
            Reg::Div(q, b, v, m);
            Reg::Select(q, zero, q, tiny);
            Reg::StoreAlign(inv, q, m);
            Reg::Muls(a, a, 4.f / 127.f, m);
            Reg::Select(a, zero, a, tiny);
            Reg::StoreAlign(sc, a, m);
            if constexpr (ComputeSum) {
                Reg::LoadAlign(s, gs);
                Reg::Muls(s, s, 0.25f, m);
                Reg::Mul(s, s, q, m);
                Reg::StoreAlign(gs, s, m);
            } else {
                Reg::StoreAlign(gs, zero, m);
            }
        }
        vectorDone();
    }
    // WAVE-7D: Skips dead tSum + 3,840 BlockReduceSum VFs when ComputeSum==false (FC Kind==W, Affine==false!)
    // Uses UB[64K..80K) for 1-pass 64-row tMax (ZERO overlap with 80K..96K StripeAll MTE3!)
    template <bool ComputeSum = true>
    __aicore__ __attribute__((always_inline)) inline void encodeOneGroup256(U sBase, U cBase, U g)
    {
        if constexpr (!ComputeSum) {
            auto x = fp(0), tMax = fp(64 * KiB);
            __VEC_SCOPE__
            {
                U n = 64;
                Mask m = Reg::UpdateMask<float>(n);
                F a, b, c, d, mx, ab;
#pragma nounroll
                for (U r = 0; r < 64; ++r) {
                    U ro = r * 256;
                    Reg::LoadAlign(a, x + ro);
                    Reg::LoadAlign(b, x + ro + 64);
                    Reg::LoadAlign(c, x + ro + 128);
                    Reg::LoadAlign(d, x + ro + 192);
                    Reg::Abs(mx, a, m);
                    Reg::Abs(ab, b, m);
                    Reg::Max(mx, mx, ab, m);
                    Reg::Abs(ab, c, m);
                    Reg::Max(mx, mx, ab, m);
                    Reg::Abs(ab, d, m);
                    Reg::Max(mx, mx, ab, m);
                    Reg::StoreAlign(tMax + r * 64, mx, m);
                }
            }
            vectorDone();
            BlockReduceMax<float>(f(Params), f(64 * KiB), 64, 64, 1, 1, 8);
            vectorDone();
            BlockReduceMax<float>(f(MaxRow), f(Params), 8, 64, 1, 1, 8);
            vectorDone();
        } else {
            for (U r32 = 0; r32 != 2; ++r32) {
                auto x = fp(r32 * 32 * KiB), tMax = fp(64 * KiB), tSum = fp(72 * KiB);
                __VEC_SCOPE__
                {
                    U n = 64;
                    Mask m = Reg::UpdateMask<float>(n);
                    F a, b, c, d, mx, ab, sm;
#pragma nounroll
                    for (U r = 0; r < 32; ++r) {
                        U ro = r * 256;
                        Reg::LoadAlign(a, x + ro);
                        Reg::LoadAlign(b, x + ro + 64);
                        Reg::LoadAlign(c, x + ro + 128);
                        Reg::LoadAlign(d, x + ro + 192);
                        Reg::Abs(mx, a, m);
                        Reg::Abs(ab, b, m);
                        Reg::Max(mx, mx, ab, m);
                        Reg::Abs(ab, c, m);
                        Reg::Max(mx, mx, ab, m);
                        Reg::Abs(ab, d, m);
                        Reg::Max(mx, mx, ab, m);
                        Reg::StoreAlign(tMax + r * 64, mx, m);
                        Reg::Add(sm, a, b, m);
                        Reg::Add(sm, sm, c, m);
                        Reg::Add(sm, sm, d, m);
                        Reg::StoreAlign(tSum + r * 64, sm, m);
                    }
                }
                vectorDone();
                BlockReduceMax<float>(f(Params + r32 * 1024), f(64 * KiB), 32, 64, 1, 1, 8);
                vectorDone();
                BlockReduceSum<float>(f(Params + 2048 + r32 * 1024), f(72 * KiB), 32, 64, 1, 1, 8);
                vectorDone();
            }
            BlockReduceMax<float>(f(MaxRow), f(Params), 8, 64, 1, 1, 8);
            vectorDone();
            BlockReduceSum<float>(f(GSum), f(Params + 2048), 8, 64, 1, 1, 8);
            vectorDone();
        }
        WaitFlag<HardEvent::MTE3_V>(1);
        activationScaleFast<ComputeSum>();
        SetFlag<HardEvent::V_MTE3>(1);
        WaitFlag<HardEvent::V_MTE3>(1);
        copy_ubuf_to_gm(work + cBase + g * 512, ptr(Scale), 0, 1, 16, 0, 0);
        SetFlag<HardEvent::MTE3_V>(1);

        {
            auto x = fp(0), inv = fp(Inverse);
            auto hDst = reinterpret_cast<Halves>(ptr(0));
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
                    Reg::Cast<half, float, PackF32ToF16>(hv, v, m);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hDst + ro, hv, m);
                    Reg::LoadAlign(v, x + ro + 64);
                    Reg::Mul(v, v, s, m);
                    Reg::Cast<half, float, PackF32ToF16>(hv, v, m);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hDst + ro + 64, hv, m);
                    Reg::LoadAlign(v, x + ro + 128);
                    Reg::Mul(v, v, s, m);
                    Reg::Cast<half, float, PackF32ToF16>(hv, v, m);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hDst + ro + 128, hv, m);
                    Reg::LoadAlign(v, x + ro + 192);
                    Reg::Mul(v, v, s, m);
                    Reg::Cast<half, float, PackF32ToF16>(hv, v, m);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hDst + ro + 192, hv, m);
                }
            }
            vectorDone();
            Cast(ub.ReinterpretCast<int8_t>()[32 * KiB], h(0), RoundMode::CAST_RINT, 16384);
            vectorDone();
        }
        WaitFlag<HardEvent::MTE3_V>(0);
        {
            auto inp = reinterpret_cast<__ubuf__ U*>(ptr(32 * KiB));
            auto out = reinterpret_cast<__ubuf__ U*>(ptr(80 * KiB));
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
                        Reg::Gather(bytes, inp + rb * 512 + kb * 8, (Index&)idx, all);
                        Reg::StoreAlign(out + (kb * 8 + rb) * 64, bytes, all);
                    }
                }
            }
            vectorDone();
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        copy_ubuf_to_gm(work + sBase + g * 256 * 64, ptr(80 * KiB), 0, 1, 512, 0, 0);
        SetFlag<HardEvent::MTE3_V>(0);
    }
    // Async L1 ping-pong 4-group encodeStripe for width=10240, group=256 (FC is W8 non-affine -> ComputeSum=false!)
    __aicore__ __attribute__((noinline)) void encodeStripe10K_256(GM_ADDR src, U live, U stripeIdx)
    {
        U sBase = StripeAll + stripeIdx * 10240 * 64;
        U cBase = CoeffAll + stripeIdx * 40 * 512;
        constexpr U SLOT0 = 0, SLOT1 = 256 * KiB;
        edge<HardEvent::MTE1_MTE2>();
        copy_gm_to_cbuf(cache(SLOT0), src, 0, live, 128, (40960 - 4096) / 32, 0, PAD_NONE);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_V>(1);

        for (U pi = 0; pi != 4; ++pi) {
            U blk0 = pi * 2, blk1 = blk0 + 1;
            WaitFlag<HardEvent::MTE2_MTE1>(0);
            copy_gm_to_cbuf(cache(SLOT1), src + blk1 * 4096, 0, live, 128, (40960 - 4096) / 32, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(1);
            for (U sg = 0; sg != 4; ++sg) {
                if (live < 64)
                    fill(live * 1024, 0, (64 - live) * 256);
                pull(0, SLOT0 + sg * 1024, 1024, live, 3072);
                encodeOneGroup256<false>(sBase, cBase, blk0 * 4 + sg);
            }
            SetFlag<HardEvent::MTE1_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(0);

            WaitFlag<HardEvent::MTE2_MTE1>(1);
            copy_gm_to_cbuf(cache(SLOT0), src + (blk1 + 1) * 4096, 0, live, 128, (40960 - 4096) / 32, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            for (U sg = 0; sg != 4; ++sg) {
                if (live < 64)
                    fill(live * 1024, 0, (64 - live) * 256);
                pull(0, SLOT1 + sg * 1024, 1024, live, 3072);
                encodeOneGroup256<false>(sBase, cBase, blk1 * 4 + sg);
            }
            SetFlag<HardEvent::MTE1_MTE2>(1);
            WaitFlag<HardEvent::MTE1_MTE2>(1);
        }
        {
            WaitFlag<HardEvent::MTE2_MTE1>(0);
            copy_gm_to_cbuf(cache(SLOT1), src + 9 * 4096, 0, live, 128, (40960 - 4096) / 32, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(1);
            for (U sg = 0; sg != 4; ++sg) {
                if (live < 64)
                    fill(live * 1024, 0, (64 - live) * 256);
                pull(0, SLOT0 + sg * 1024, 1024, live, 3072);
                encodeOneGroup256<false>(sBase, cBase, 32 + sg);
            }
            SetFlag<HardEvent::MTE1_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(0);

            WaitFlag<HardEvent::MTE2_MTE1>(1);
            for (U sg = 0; sg != 4; ++sg) {
                if (live < 64)
                    fill(live * 1024, 0, (64 - live) * 256);
                pull(0, SLOT1 + sg * 1024, 1024, live, 3072);
                encodeOneGroup256<false>(sBase, cBase, 36 + sg);
            }
            SetFlag<HardEvent::MTE1_MTE2>(1);
            WaitFlag<HardEvent::MTE1_MTE2>(1);
        }
        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
        edge<HardEvent::MTE3_MTE2>();
    }
    // 1-READ L1-cached encodeStripe for small=true (A128):
    template <U width, U group>
    __aicore__ __attribute__((noinline)) void encodeStripe(GM_ADDR src, U live, U stripeIdx)
    {
        constexpr U nGroups = width / group;
        constexpr U rowBytes = group * 4;
        U sBase = StripeAll + stripeIdx * width * 64;
        U cBase = CoeffAll + stripeIdx * nGroups * 512;
        for (U k = 0; k < width; k += group) {
            // Single strided GM->L1 read of [live, group] floats (ZERO 2nd GM read of Tap!)
            edge<HardEvent::MTE1_MTE2>();
            copy_gm_to_cbuf(cache(0), src + 4 * k, 0, live, rowBytes / 32, (width * 4 - rowBytes) / 32, 0, PAD_NONE);
            edge<HardEvent::MTE2_MTE1>();
            if (live < 64) {
                fill(0, 0, group);
                for (U r = live; r < 64; ++r)
                    push(r * rowBytes, 0, rowBytes);
            }
            fill(MaxRow, 0, 64);
            fill(GSum, 0, 64);
            for (U d = 0; d < group; d += 128) {
                if constexpr (group == 128)
                    pull(0, 0, 32768);
                else
                    pull(0, d * 4, 512, 64, 512);
                fastReduceMaxAndSum();
            }
            activationScale();
            write(work + cBase + (k / group) * 512, Scale, 512);
            for (U d = 0; d < group; d += 128) {
                if constexpr (group != 128)
                    pull(0, d * 4, 512, 64, 512);
                fastQuantDraft128();
                write(work + sBase + (k + d) * 64, Params, 8192);
            }
        }
    }
    // Fused L1-resident RMSNorm + encodeStripe for Step 3 reading tile-major contiguous Phase [8 tiles, 2 MiB]!
    template <U group>
    __aicore__ __attribute__((noinline)) void normAndEncode2048(U row, U live, U stripeIdx)
    {
        constexpr U nGroups = 2048 / group;
        U sBase = StripeAll + stripeIdx * 2048 * 64;
        U cBase = CoeffAll + stripeIdx * nGroups * 512;
        // Read 8 contiguous tiles [live, 256] FP32 (<= 64 KiB each) into L1[t*64K] ONCE!
        for (U t = 0; t < 8; ++t) {
            ingress(t * 65536, work + Phase + t * 2 * MiB + row * 1024, live * 1024);
            if (live < 64) {
                fill(0, 0, 256);
                for (U r = live; r < 64; ++r)
                    push(t * 65536 + r * 1024, 0, 1024);
            }
        }
        ingress(512 * KiB, aux, 8192); // RMSNorm weight [2048] FP32
        // Pass 1: RMS sum over contiguous [64, 256] blocks in L1[t*64K] (1 pull + 1 VF per tile!)
        fill(64 * KiB, 0, 4096); // sq[64, 64] FP32
        for (U t = 0; t < 8; ++t) {
            pull(0, t * 65536, 32768, 2, 0);
            auto x = fp(0), sq = fp(64 * KiB);
            __VEC_SCOPE__
            {
                U n = 64;
                Mask m = Reg::UpdateMask<float>(n);
                F v, s;
#pragma nounroll
                for (U r = 0; r < 64; ++r) {
                    U ro = r * 256;
                    Reg::LoadAlign(s, sq + r * 64);
                    Reg::LoadAlign(v, x + ro);
                    Reg::Mula(s, v, v, m);
                    Reg::LoadAlign(v, x + ro + 64);
                    Reg::Mula(s, v, v, m);
                    Reg::LoadAlign(v, x + ro + 128);
                    Reg::Mula(s, v, v, m);
                    Reg::LoadAlign(v, x + ro + 192);
                    Reg::Mula(s, v, v, m);
                    Reg::StoreAlign(sq + r * 64, s, m);
                }
            }
            vectorDone();
        }
        BlockReduceSum<float>(f(80 * KiB), f(64 * KiB), 64, 64, 1, 1, 8);
        vectorDone();
        BlockReduceSum<float>(f(Norm), f(80 * KiB), 8, 64, 1, 1, 8);
        vectorDone();
        rms(Norm, 2048);
        // Pass 2+3 Fused per tile t (256 cols contiguous!):
        // For group==256: 1-pull 64 KiB -> normalize in-place in UB[0..64K) -> encodeOneGroup256 DIRECTLY (ZERO L1
        // push/re-pull!)
        if constexpr (group == 256) {
            SetFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_V>(1);
            for (U t = 0; t < 8; ++t) {
                pull(64 * KiB, 512 * KiB + t * 1024, 1024);
                pull(0, t * 65536, 32768, 2, 0);
                auto x = fp(0), wt = fp(64 * KiB), rn = fp(Norm);
                __VEC_SCOPE__
                {
                    U n = 64;
                    Mask m = Reg::UpdateMask<float>(n);
                    F v, w0, w1, w2, w3, s;
                    Reg::LoadAlign(w0, wt);
                    Reg::LoadAlign(w1, wt + 64);
                    Reg::LoadAlign(w2, wt + 128);
                    Reg::LoadAlign(w3, wt + 192);
#pragma nounroll
                    for (U r = 0; r < 64; ++r) {
                        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(s, rn + r);
                        U ro = r * 256;
                        Reg::LoadAlign(v, x + ro);
                        Reg::Mul(v, v, w0, m);
                        Reg::Mul(v, v, s, m);
                        Reg::StoreAlign(x + ro, v, m);
                        Reg::LoadAlign(v, x + ro + 64);
                        Reg::Mul(v, v, w1, m);
                        Reg::Mul(v, v, s, m);
                        Reg::StoreAlign(x + ro + 64, v, m);
                        Reg::LoadAlign(v, x + ro + 128);
                        Reg::Mul(v, v, w2, m);
                        Reg::Mul(v, v, s, m);
                        Reg::StoreAlign(x + ro + 128, v, m);
                        Reg::LoadAlign(v, x + ro + 192);
                        Reg::Mul(v, v, w3, m);
                        Reg::Mul(v, v, s, m);
                        Reg::StoreAlign(x + ro + 192, v, m);
                    }
                }
                vectorDone();
                encodeOneGroup256(sBase, cBase, t);
            }
            WaitFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(1);
            edge<HardEvent::MTE3_MTE2>();
        } else {
            for (U t = 0; t < 8; ++t) {
                pull(64 * KiB, 512 * KiB + t * 1024, 1024);
                for (U r32 = 0; r32 < 2; ++r32) {
                    pull(0, t * 65536 + r32 * 32768, 32768);
                    auto x = fp(0), wt = fp(64 * KiB), rn = fp(Norm) + r32 * 32;
                    __VEC_SCOPE__
                    {
                        U n = 64;
                        Mask m = Reg::UpdateMask<float>(n);
                        F v, w0, w1, w2, w3, s;
                        Reg::LoadAlign(w0, wt);
                        Reg::LoadAlign(w1, wt + 64);
                        Reg::LoadAlign(w2, wt + 128);
                        Reg::LoadAlign(w3, wt + 192);
#pragma nounroll
                        for (U r = 0; r < 32; ++r) {
                            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(s, rn + r);
                            U ro = r * 256;
                            Reg::LoadAlign(v, x + ro);
                            Reg::Mul(v, v, w0, m);
                            Reg::Mul(v, v, s, m);
                            Reg::StoreAlign(x + ro, v, m);
                            Reg::LoadAlign(v, x + ro + 64);
                            Reg::Mul(v, v, w1, m);
                            Reg::Mul(v, v, s, m);
                            Reg::StoreAlign(x + ro + 64, v, m);
                            Reg::LoadAlign(v, x + ro + 128);
                            Reg::Mul(v, v, w2, m);
                            Reg::Mul(v, v, s, m);
                            Reg::StoreAlign(x + ro + 128, v, m);
                            Reg::LoadAlign(v, x + ro + 192);
                            Reg::Mul(v, v, w3, m);
                            Reg::Mul(v, v, s, m);
                            Reg::StoreAlign(x + ro + 192, v, m);
                        }
                    }
                    vectorDone();
                    push(t * 65536 + r32 * 32768, 0, 32768);
                }
                for (U d0 = 0; d0 < 256; d0 += group) {
                    U k = t * 256 + d0;
                    fill(MaxRow, 0, 64);
                    fill(GSum, 0, 64);
                    for (U d = 0; d < group; d += 128) {
                        pull(0, t * 65536 + (d0 + d) * 4, 512, 64, 512);
                        fastReduceMaxAndSum();
                    }
                    activationScale();
                    write(work + cBase + (k / group) * 512, Scale, 512);
                    for (U d = 0; d < group; d += 128) {
                        if constexpr (group != 128)
                            pull(0, t * 65536 + (d0 + d) * 4, 512, 64, 512);
                        fastQuantDraft128();
                        write(work + sBase + (k + d) * 64, Params, 8192);
                    }
                }
            }
        }
    }
    template <bool Eight, U Slot>
    __aicore__ __attribute__((always_inline)) inline void madSlotM32(U aOff)
    {
        constexpr U cOff = Slot * 8192u;
        auto x = reinterpret_cast<__ca__ int8_t*>(a.GetPhyAddr()) + aOff;
        auto y = reinterpret_cast<__cb__ int8_t*>(b.GetPhyAddr());
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()) + cOff;
        WaitFlag<HardEvent::FIX_M>(Slot);
        if constexpr (Eight) {
            mad(cc, x, y, 32, 128, 256, 0, 0, 0, false, false, true);
            mad(cc, x + 4096, y + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        } else {
            mad_s8s4(cc, x, y, 0, 32, 128, 256, 0, false, false, true);
            mad_s8s4(cc, x + 4096, y + 16384, 0, 32, 128, 256, 0, false, false, false);
        }
        SetFlag<HardEvent::M_FIX>(Slot);
    }
    template <U Slot>
    __aicore__ __attribute__((always_inline)) inline void drainFixM32(U dstUb)
    {
        constexpr U cOff = Slot * 8192u;
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()) + cOff;
        WaitFlag<HardEvent::M_FIX>(Slot);
        copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(dstUb)), cc, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true,
                             0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(Slot);
        if constexpr (Slot == 0 || Slot == 2) {
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        } else {
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        }
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);
    }
    template <bool Eight, bool Pair, U Slot>
    __aicore__ __attribute__((always_inline)) inline void issueCubeOnly(U panel, U weights)
    {
        constexpr U aOff = Slot * (Pair ? 16384u : 8192u);
        constexpr U bOff = Eight ? 0u : Slot * (Pair ? 32768u : 16384u);
        constexpr U cOff = Slot * 16384u;
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr()) + aOff;
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr()) + bOff;
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()) + cOff;
        edge<HardEvent::V_MTE1>();
        for (U t = 0; t < (Pair ? 2u : 1u); ++t)
            for (U r = 0; r < 4; ++r)
                load_cbuf_to_ca(ca + t * 8192 + r * 2048, cache(panel + t * 8192 + r * 512), 0, 4, 4, 0, 0, inc);
        load_cbuf_to_cb(cb, cache(weights), 0, Eight ? 128 : (Pair ? 64 : 32), 1, 0, 0, inc);
        edge<HardEvent::MTE1_M>();
        WaitFlag<HardEvent::FIX_M>(Slot);
        auto x = reinterpret_cast<__ca__ int8_t*>(ca);
        auto y = reinterpret_cast<__cb__ int8_t*>(cb);
        if constexpr (Eight) {
            mad(cc, x, y, 64, 128, 256, 0, 0, 0, false, false, true);
            mad(cc, x + 8192, y + 32768, 64, 128, 256, 0, 0, 0, false, false, false);
        } else {
            mad_s8s4(cc, x, y, 0, 64, 128, 256, 0, false, false, true);
            if constexpr (Pair)
                mad_s8s4(cc, x + 8192, y + 16384, 0, 64, 128, 256, 0, false, false, false);
        }
        SetFlag<HardEvent::M_FIX>(Slot);
    }
    template <U Slot>
    __aicore__ __attribute__((always_inline)) inline void drainFixSlot(U dstUb)
    {
        constexpr U cOff = Slot * 16384u;
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()) + cOff;
        set_fpc(0ULL);
        WaitFlag<HardEvent::M_FIX>(Slot);
        copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(dstUb)), cc, 0, 256, 64, 256, 64, 0, 0, 10, 0, false, true,
                             0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(Slot);
        if constexpr (Slot == 0) {
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        } else {
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        }
        SetFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(7);
    }
    // Native 128-wide .f16 M=32 contribution with compile-time Init + FMA for !Affine!
    template <bool Affine, bool Init>
    __aicore__ __attribute__((always_inline)) inline void contributionM32Impl(U fixOff, U accOff, U qzBaseOff, U rowOff,
                                                                              U localG)
    {
        constexpr U wStride = Affine ? 1024u : 512u;
        auto fx = reinterpret_cast<Halves>(ptr(fixOff));
        auto smH = reinterpret_cast<Halves>(ptr(96 * KiB + localG * wStride));
        auto qzH = reinterpret_cast<Halves>(ptr(qzBaseOff + localG * 256));
        auto accH = reinterpret_cast<Halves>(ptr(accOff));
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec s0, s1, m0, m1, p0, p1, a0, a1;
            Reg::LoadAlign(s0, smH + 0);
            Reg::LoadAlign(s1, smH + 128);
            if constexpr (Affine) {
                Reg::LoadAlign(m0, smH + 256);
                Reg::LoadAlign(m1, smH + 384);
            }
#pragma nounroll
            for (U r = 0; r < 32; ++r) {
                HVec q;
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(q, qzH + rowOff + r);
                U ro = r * 256;
                Reg::LoadAlign(p0, fx + ro);
                Reg::LoadAlign(p1, fx + ro + 128);
                if constexpr (!Affine) {
                    if constexpr (Init) {
                        Reg::Mul(p0, p0, q, m);
                        Reg::Mul(p1, p1, q, m);
                        Reg::Mul(p0, p0, s0, m);
                        Reg::Mul(p1, p1, s1, m);
                        Reg::StoreAlign(accH + ro, p0, m);
                        Reg::StoreAlign(accH + ro + 128, p1, m);
                    } else {
                        Reg::LoadAlign(a0, accH + ro);
                        Reg::LoadAlign(a1, accH + ro + 128);
                        Reg::Mul(p0, p0, q, m);
                        Reg::Mul(p1, p1, q, m);
                        Reg::Mula(a0, p0, s0, m);
                        Reg::Mula(a1, p1, s1, m);
                        Reg::StoreAlign(accH + ro, a0, m);
                        Reg::StoreAlign(accH + ro + 128, a1, m);
                    }
                } else {
                    Reg::Mul(p0, p0, s0, m);
                    Reg::Mul(p1, p1, s1, m);
                    HVec z;
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(z, qzH + 64 + rowOff + r);
                    HVec y0, y1;
                    Reg::Mul(y0, m0, z, m);
                    Reg::Mul(y1, m1, z, m);
                    Reg::Add(p0, p0, y0, m);
                    Reg::Add(p1, p1, y1, m);
                    Reg::Mul(p0, p0, q, m);
                    Reg::Mul(p1, p1, q, m);
                    if constexpr (Init) {
                        Reg::StoreAlign(accH + ro, p0, m);
                        Reg::StoreAlign(accH + ro + 128, p1, m);
                    } else {
                        Reg::LoadAlign(a0, accH + ro);
                        Reg::LoadAlign(a1, accH + ro + 128);
                        Reg::Add(a0, a0, p0, m);
                        Reg::Add(a1, a1, p1, m);
                        Reg::StoreAlign(accH + ro, a0, m);
                        Reg::StoreAlign(accH + ro + 128, a1, m);
                    }
                }
            }
        }
        vectorDone();
    }
    template <bool Affine>
    __aicore__ __attribute__((always_inline)) inline void contributionM32(U fixOff, U accOff, U qzBaseOff, U rowOff,
                                                                          U localG, bool init)
    {
        if (init)
            contributionM32Impl<Affine, true>(fixOff, accOff, qzBaseOff, rowOff, localG);
        else
            contributionM32Impl<Affine, false>(fixOff, accOff, qzBaseOff, rowOff, localG);
    }
    // WAVE-7D: Zero-serialization 2-stripe M=128 (4xM=32) 4-L0C / 2-FIX direct V->FIX pipeline!
    template <bool Eight, bool Affine, bool HasPrev>
    __aicore__ __attribute__((always_inline)) inline void runGroupM128_4L0C(U panel0, U panel1, U weights, U localG,
                                                                            U prevG, bool prevInit)
    {
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        if constexpr (!HasPrev)
            edge<HardEvent::V_MTE1>();
        for (U kh = 0; kh != 2; ++kh)
            for (U r = 0; r != 2; ++r) {
                load_cbuf_to_ca(ca + 0 + kh * 4096 + r * 2048, cache(panel0 + kh * 8192 + r * 512), 0, 4, 4, 0, 0, inc);
                load_cbuf_to_ca(ca + 8192 + kh * 4096 + r * 2048, cache(panel0 + kh * 8192 + (2 + r) * 512), 0, 4, 4, 0,
                                0, inc);
            }
        load_cbuf_to_cb(cb, cache(weights), 0, Eight ? 128 : 64, 1, 0, 0, inc);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);

        madSlotM32<Eight, 0>(0);
        madSlotM32<Eight, 1>(8192);

        for (U kh = 0; kh != 2; ++kh)
            for (U r = 0; r != 2; ++r) {
                load_cbuf_to_ca(ca + 16384 + kh * 4096 + r * 2048, cache(panel1 + kh * 8192 + r * 512), 0, 4, 4, 0, 0,
                                inc);
                load_cbuf_to_ca(ca + 24576 + kh * 4096 + r * 2048, cache(panel1 + kh * 8192 + (2 + r) * 512), 0, 4, 4,
                                0, 0, inc);
            }
        SetFlag<HardEvent::MTE1_M>(1);

        if constexpr (HasPrev) {
            contributionM32<Affine>(80 * KiB, 48 * KiB, 107 * KiB, 32, prevG, prevInit);
        }
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        drainFixM32<0>(64 * KiB);
        WaitFlag<HardEvent::MTE1_M>(1);
        madSlotM32<Eight, 2>(16384);
        madSlotM32<Eight, 3>(24576);

        contributionM32Impl<Affine, !HasPrev>(64 * KiB, 0, 104 * KiB, 0, localG);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        drainFixM32<1>(80 * KiB);
        contributionM32Impl<Affine, !HasPrev>(80 * KiB, 16 * KiB, 104 * KiB, 32, localG);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        drainFixM32<2>(64 * KiB);
        contributionM32Impl<Affine, !HasPrev>(64 * KiB, 32 * KiB, 107 * KiB, 0, localG);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        drainFixM32<3>(80 * KiB);
    }
    // Bit-exact FP32 contribution for A128 (small==true): hoisted s0..s3/m0..m3 + per-row q/z + compile-time Init!
    template <bool Init>
    __aicore__ __attribute__((always_inline)) inline void contributionF32A128Impl(U facUb, U sUb, U mUb)
    {
        constexpr U ValF = 108 * KiB;
        static_assert(ValF + 2048 <= Weight);
        Cast(f(ValF), h(sUb), RoundMode::CAST_NONE, 256);
        vectorDone();
        Cast(f(ValF + 1024), h(mUb), RoundMode::CAST_NONE, 256);
        vectorDone();
        auto fx = reinterpret_cast<Halves>(ptr(Fix));
        auto params = fp(ValF), factors = fp(facUb), acc = fp(0);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            HVec hv;
            F s0, s1, s2, s3, m0, m1, m2, m3, p, q, z, y, a;
            Reg::LoadAlign(s0, params + 0);
            Reg::LoadAlign(s1, params + 64);
            Reg::LoadAlign(s2, params + 128);
            Reg::LoadAlign(s3, params + 192);
            Reg::LoadAlign(m0, params + 256);
            Reg::LoadAlign(m1, params + 320);
            Reg::LoadAlign(m2, params + 384);
            Reg::LoadAlign(m3, params + 448);
#pragma nounroll
            for (U r = 0; r < 64; ++r) {
                U ro = r * 256;
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(q, factors + r);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(z, factors + 64 + r);

                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, fx + ro);
                Reg::Cast<float, half, UnpackF16ToF32>(p, hv, m);
                Reg::Mul(p, p, s0, m);
                Reg::Mul(y, m0, z, m);
                Reg::Add(p, p, y, m);
                Reg::Mul(p, p, q, m);
                if constexpr (Init) {
                    Reg::StoreAlign(acc + ro, p, m);
                } else {
                    Reg::LoadAlign(a, acc + ro);
                    Reg::Add(a, a, p, m);
                    Reg::StoreAlign(acc + ro, a, m);
                }

                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, fx + ro + 64);
                Reg::Cast<float, half, UnpackF16ToF32>(p, hv, m);
                Reg::Mul(p, p, s1, m);
                Reg::Mul(y, m1, z, m);
                Reg::Add(p, p, y, m);
                Reg::Mul(p, p, q, m);
                if constexpr (Init) {
                    Reg::StoreAlign(acc + ro + 64, p, m);
                } else {
                    Reg::LoadAlign(a, acc + ro + 64);
                    Reg::Add(a, a, p, m);
                    Reg::StoreAlign(acc + ro + 64, a, m);
                }

                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, fx + ro + 128);
                Reg::Cast<float, half, UnpackF16ToF32>(p, hv, m);
                Reg::Mul(p, p, s2, m);
                Reg::Mul(y, m2, z, m);
                Reg::Add(p, p, y, m);
                Reg::Mul(p, p, q, m);
                if constexpr (Init) {
                    Reg::StoreAlign(acc + ro + 128, p, m);
                } else {
                    Reg::LoadAlign(a, acc + ro + 128);
                    Reg::Add(a, a, p, m);
                    Reg::StoreAlign(acc + ro + 128, a, m);
                }

                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, fx + ro + 192);
                Reg::Cast<float, half, UnpackF16ToF32>(p, hv, m);
                Reg::Mul(p, p, s3, m);
                Reg::Mul(y, m3, z, m);
                Reg::Add(p, p, y, m);
                Reg::Mul(p, p, q, m);
                if constexpr (Init) {
                    Reg::StoreAlign(acc + ro + 192, p, m);
                } else {
                    Reg::LoadAlign(a, acc + ro + 192);
                    Reg::Add(a, a, p, m);
                    Reg::StoreAlign(acc + ro + 192, a, m);
                }
            }
        }
        vectorDone();
    }
    __aicore__ __attribute__((always_inline)) inline void runA128Chunk(U aSlot, U at, U cBase, U first)
    {
        read(104 * KiB, work + cBase + first * 512, 4096);
        pull(96 * KiB, at + 131072, 8192);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        for (U j = 0; j != 8; j += 2) {
            issueCubeOnly<false, false, 0>(aSlot + j * 8192, at + j * 16384);
            drainFixSlot<0>(Fix);
            issueCubeOnly<false, false, 1>(aSlot + (j + 1) * 8192, at + (j + 1) * 16384);
            if (first == 0 && j == 0)
                contributionF32A128Impl<true>(104 * KiB + j * 512, 96 * KiB + j * 512, 100 * KiB + j * 512);
            else
                contributionF32A128Impl<false>(104 * KiB + j * 512, 96 * KiB + j * 512, 100 * KiB + j * 512);
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            drainFixSlot<1>(Fix);
            contributionF32A128Impl<false>(104 * KiB + (j + 1) * 512, 96 * KiB + (j + 1) * 512,
                                           100 * KiB + (j + 1) * 512);
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
            wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        }
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
    }
    __aicore__ inline void asyncDraftA(U l1Dst, GM_ADDR src, U bytes)
    {
        U bursts = bytes >> 15;
        copy_gm_to_cbuf(cache(l1Dst), src, 0, bursts, 1024, 0, 0, PAD_NONE);
    }
    __aicore__ inline void commitHalfRing(U srcUb, U plane, U row, U live)
    {
        U slot = (start + row) & 2047u, first = live < 2048u - slot ? live : 2048u - slot;
        auto ring = state + plane * MiB;
        write(ring + slot * 512, srcUb, first * 512);
        if (live > first)
            write(ring, srcUb + first * 512, (live - first) * 512);
    }
    // WAVE-7: Fused UnpackF16ToF32 + Add + checked() stripe commit in UB[64K..96K) (ZERO L1 push/pull of accH1!)
    __aicore__ inline void commitStripeAcc32(U accOff, U dst, bool accum, bool checkFinite)
    {
        for (U seg = 0; seg != 2; ++seg) {
            U dstOff = dst + seg * 32768;
            auto hSrc = reinterpret_cast<Halves>(ptr(accOff + seg * 16 * KiB));
            auto fBuf = fp(64 * KiB);
            if (accum) {
                read(64 * KiB, work + dstOff, 32768);
                if (checkFinite) {
                    auto status = fp(Health);
                    __VEC_SCOPE__
                    {
                        U n = 64;
                        Mask m = Reg::UpdateMask<float>(n), good;
                        HVec hv;
                        F a, v, ax, bad, z, one, lim;
                        Reg::LoadAlign(bad, status);
                        Reg::Duplicate(z, 0.f, m);
                        Reg::Duplicate(one, 1.f, m);
                        Reg::Duplicate(lim, 3.40282346e38f, m);
#pragma nounroll
                        for (U i = 0; i < 8192; i += 64) {
                            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, hSrc + i);
                            Reg::Cast<float, half, UnpackF16ToF32>(v, hv, m);
                            Reg::LoadAlign(a, fBuf + i);
                            Reg::Add(a, a, v, m);
                            Reg::Abs(ax, a, m);
                            Reg::Compare<float, CMPMODE::LE>(good, ax, lim, m);
                            Reg::Select(bad, bad, one, good);
                            Reg::Select(a, a, z, good);
                            Reg::StoreAlign(fBuf + i, a, m);
                        }
                        Reg::StoreAlign(status, bad, m);
                    }
                    vectorDone();
                } else {
                    __VEC_SCOPE__
                    {
                        U n = 64;
                        Mask m = Reg::UpdateMask<float>(n);
                        HVec hv;
                        F a, v;
#pragma nounroll
                        for (U i = 0; i < 8192; i += 64) {
                            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, hSrc + i);
                            Reg::Cast<float, half, UnpackF16ToF32>(v, hv, m);
                            Reg::LoadAlign(a, fBuf + i);
                            Reg::Add(a, a, v, m);
                            Reg::StoreAlign(fBuf + i, a, m);
                        }
                    }
                    vectorDone();
                }
            } else {
                Cast(f(64 * KiB), h(accOff + seg * 16 * KiB), RoundMode::CAST_NONE, 8192);
                vectorDone();
                if (checkFinite)
                    verify(64 * KiB, 8192);
            }
            write(work + dstOff, 64 * KiB, 32768);
        }
    }
    // WAVE-7D: Fused in-UB K RMSNorm + RoPE + Ring Commit directly from Acc[0..32K) or Acc[32K..64K)!
    // Preserves UB[96K..104K) (W scales) & UB[112K..112.5K) (K-norm weight) across stripes!
    // Eliminates 100% of Phase+16M FP32 GM write + read (20 MiB DRAM) + commitStripeAcc32 + stripRead for K!
    __aicore__ inline void directKeyCommit(U accOff, U plane, U row, U live)
    {
        if (live < 64)
            fill(64 * KiB, 0, 8192);
        read(64 * KiB, work + Rotary + row * 512, 512, live);
        auto accH = reinterpret_cast<Halves>(ptr(accOff));
        auto trig = fp(64 * KiB), wt = fp(Weight), tSq = fp(104 * KiB), rn = fp(115 * KiB);
        for (U head = 0; head != 2; ++head) {
            for (U r32 = 0; r32 != 2; ++r32) {
                __VEC_SCOPE__
                {
                    U n = 64;
                    Mask m = Reg::UpdateMask<float>(n);
                    HVec hv;
                    F a, b;
#pragma nounroll
                    for (U r = 0; r < 32; ++r) {
                        U ro = (r32 * 32 + r) * 256 + head * 128;
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, accH + ro);
                        Reg::Cast<float, half, UnpackF16ToF32>(a, hv, m);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, accH + ro + 64);
                        Reg::Cast<float, half, UnpackF16ToF32>(b, hv, m);
                        Reg::Mul(a, a, a, m);
                        Reg::Mula(a, b, b, m);
                        Reg::StoreAlign(tSq + r * 64, a, m);
                    }
                }
                vectorDone();
                BlockReduceSum<float>(f(113 * KiB + r32 * 1024), f(104 * KiB), 32, 64, 1, 1, 8);
                vectorDone();
            }
            BlockReduceSum<float>(f(115 * KiB), f(113 * KiB), 8, 64, 1, 1, 8);
            vectorDone();
            rms(115 * KiB, 128);
            __VEC_SCOPE__
            {
                U n = 64;
                Mask m = Reg::UpdateMask<float>(n);
                F w0, w1, a, b, s, c, si, t, u;
                HVec ha, hb;
                Reg::LoadAlign(w0, wt);
                Reg::LoadAlign(w1, wt + 64);
#pragma nounroll
                for (U r = 0; r < 64; ++r) {
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(s, rn + r);
                    U roH = r * 256 + head * 128, roT = r * 128;
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(ha, accH + roH);
                    Reg::Cast<float, half, UnpackF16ToF32>(a, ha, m);
                    Reg::Mul(a, a, w0, m);
                    Reg::Mul(a, a, s, m);
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hb, accH + roH + 64);
                    Reg::Cast<float, half, UnpackF16ToF32>(b, hb, m);
                    Reg::Mul(b, b, w1, m);
                    Reg::Mul(b, b, s, m);
                    Reg::LoadAlign(c, trig + roT);
                    Reg::LoadAlign(si, trig + roT + 64);
                    Reg::Mul(t, a, c, m);
                    Reg::Mul(u, b, si, m);
                    Reg::Sub(t, t, u, m);
                    Reg::Mul(a, a, si, m);
                    Reg::Mul(b, b, c, m);
                    Reg::Add(u, a, b, m);
                    Reg::Maxs(t, t, -65504.f, m);
                    Reg::Mins(t, t, 65504.f, m);
                    Reg::Maxs(u, u, -65504.f, m);
                    Reg::Mins(u, u, 65504.f, m);
                    Reg::Cast<half, float, PackF32ToF16>(ha, t, m);
                    Reg::Cast<half, float, PackF32ToF16>(hb, u, m);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(accH + roH, ha, m);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(accH + roH + 64, hb, m);
                }
            }
            vectorDone();
        }
        commitHalfRing(accOff, plane, row, live);
    }
    // Weight-stationary project across ALL stripes [0 .. nStripes):
    // DirectRing: V writes FP16 directly to ring; DirectKey: K runs RMSNorm+RoPE in-UB -> ring (ZERO Phase GM!)
    template <DraftFormat Kind, bool FC, bool DirectRing = false, bool DirectKey = false>
    __aicore__ __attribute__((noinline)) void projectAll(U offset, U dstBase, U pitch, U nStripes)
    {
        constexpr U group = Kind == A128 ? 128 : 256;
        constexpr U chunkBytes = Kind == W ? 132096 : (Kind == A256 ? 135168 : 139264);
        constexpr U chunkStride = chunkBytes;
        constexpr U perChunk = Kind == W ? 2 : (Kind == A256 ? 4 : 8);
        constexpr U width = FC ? 10240 : 2048;
        constexpr U count = width / group;
        constexpr U winChunks = (Kind == W) ? 6 : (Kind == A256 ? 2 : 4);
        constexpr U winGroups = winChunks * perChunk;
        constexpr U actBytes = perChunk * group * 64; // 32 KiB (W) or 64 KiB (A256/A128)
        constexpr U l1Slot0 = (Kind == A256) ? 272 * KiB : DraftA0;
        constexpr U l1Slot1 = (Kind == A256) ? 400 * KiB : DraftA1;

        for (U gBase = 0; gBase < count; gBase += winGroups) {
            U gEnd = gBase + winGroups < count ? gBase + winGroups : count;
            U nCh = (gEnd - gBase) / perChunk;
            U nG = gEnd - gBase;
            for (U c = 0; c < nCh; ++c)
                ingress(c * chunkStride, bank + offset + (gBase / perChunk + c) * chunkBytes, chunkBytes);
            if constexpr (Kind != A128) {
                constexpr U scPerCh = (Kind == A256) ? 4096u : 1024u;
                for (U c = 0; c < nCh; ++c)
                    pull(96 * KiB + c * scPerCh, c * chunkStride + 131072, scPerCh);
            }

            if constexpr (Kind == A128) {
                const U pairs = (nCh - 1) >> 1;
                const U remC = pairs * 2;
                for (U si = 0; si < nStripes; ++si) {
                    U row = si * 64, dst = dstBase + row * pitch;
                    U sBase = StripeAll + si * width * 64;
                    U cBase = CoeffAll + si * count * 512;
                    if (gBase)
                        read(0, work + dst, 1024, 64, pitch - 1024);
                    edge<HardEvent::MTE1_MTE2>();
                    asyncDraftA(DraftA0, work + sBase + gBase * group * 64, actBytes);
                    SetFlag<HardEvent::MTE2_MTE1>(0);
                    for (U pi = 0; pi != pairs; ++pi) {
                        const U c = pi * 2;
                        asyncDraftA(DraftA1, work + sBase + (gBase + (c + 1) * perChunk) * group * 64, actBytes);
                        SetFlag<HardEvent::MTE2_MTE1>(1);
                        WaitFlag<HardEvent::MTE2_MTE1>(0);
                        runA128Chunk(DraftA0, c * chunkStride, cBase, gBase + c * perChunk);
                        SetFlag<HardEvent::MTE1_MTE2>(0);
                        WaitFlag<HardEvent::MTE1_MTE2>(0);
                        asyncDraftA(DraftA0, work + sBase + (gBase + (c + 2) * perChunk) * group * 64, actBytes);
                        SetFlag<HardEvent::MTE2_MTE1>(0);
                        WaitFlag<HardEvent::MTE2_MTE1>(1);
                        runA128Chunk(DraftA1, (c + 1) * chunkStride, cBase, gBase + (c + 1) * perChunk);
                        SetFlag<HardEvent::MTE1_MTE2>(1);
                        WaitFlag<HardEvent::MTE1_MTE2>(1);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(0);
                    if (remC + 1 != nCh) {
                        asyncDraftA(DraftA1, work + sBase + (gBase + (remC + 1) * perChunk) * group * 64, actBytes);
                        SetFlag<HardEvent::MTE2_MTE1>(1);
                        runA128Chunk(DraftA0, remC * chunkStride, cBase, gBase + remC * perChunk);
                        WaitFlag<HardEvent::MTE2_MTE1>(1);
                        runA128Chunk(DraftA1, (remC + 1) * chunkStride, cBase, gBase + (remC + 1) * perChunk);
                    } else {
                        runA128Chunk(DraftA0, remC * chunkStride, cBase, gBase + remC * perChunk);
                    }
                    verify(0, 16384);
                    write(work + dst, 0, 1024, 64, pitch - 1024);
                }
            } else {
                constexpr bool affine = (Kind != W);
                set_fpc(0ULL);
                U nPairs = (nStripes + 1u) / 2u;
                for (U sp = 0; sp != nPairs; ++sp) {
                    U si0 = sp * 2u;
                    bool hasSi1 = (si0 + 1u < nStripes);
                    U si1 = hasSi1 ? (si0 + 1u) : si0;
                    U sBase0 = StripeAll + si0 * width * 64, sBase1 = StripeAll + si1 * width * 64;
                    U cBase0 = CoeffAll + si0 * count * 512, cBase1 = CoeffAll + si1 * count * 512;
                    read(64 * KiB, work + cBase0 + gBase * 512, nG * 512);
                    Cast(h(104 * KiB), f(64 * KiB), RoundMode::CAST_RINT, nG * 128);
                    vectorDone();
                    read(64 * KiB, work + cBase1 + gBase * 512, nG * 512);
                    Cast(h(107 * KiB), f(64 * KiB), RoundMode::CAST_RINT, nG * 128);
                    vectorDone();

                    const U pairs = (nCh - 1) >> 1;
                    SetFlag<HardEvent::FIX_M>(0);
                    SetFlag<HardEvent::FIX_M>(1);
                    SetFlag<HardEvent::FIX_M>(2);
                    SetFlag<HardEvent::FIX_M>(3);
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                    edge<HardEvent::MTE1_MTE2>();
                    asyncDraftA(l1Slot0, work + sBase0 + gBase * group * 64, actBytes);
                    asyncDraftA(l1Slot0 + actBytes, work + sBase1 + gBase * group * 64, actBytes);
                    SetFlag<HardEvent::MTE2_MTE1>(0);

                    U prevG = 0;
                    bool prevInit = false;
                    for (U pi = 0; pi != pairs; ++pi) {
                        const U c = pi * 2;
                        asyncDraftA(l1Slot1, work + sBase0 + (gBase + (c + 1) * perChunk) * group * 64, actBytes);
                        asyncDraftA(l1Slot1 + actBytes, work + sBase1 + (gBase + (c + 1) * perChunk) * group * 64,
                                    actBytes);
                        SetFlag<HardEvent::MTE2_MTE1>(1);
                        WaitFlag<HardEvent::MTE2_MTE1>(0);
                        {
                            U loc0 = c * perChunk, at = c * chunkStride;
                            if (pi == 0) {
                                runGroupM128_4L0C<Kind == W, affine, false>(l1Slot0, l1Slot0 + actBytes, at, loc0, 0,
                                                                            false);
                                prevInit = true;
                                prevG = loc0;
                                for (U j = 1; j != perChunk; ++j) {
                                    runGroupM128_4L0C<Kind == W, affine, true>(
                                        l1Slot0 + j * group * 64, l1Slot0 + actBytes + j * group * 64,
                                        at + j * (131072 / perChunk), loc0 + j, prevG, prevInit);
                                    prevInit = false;
                                    prevG = loc0 + j;
                                }
                            } else {
                                for (U j = 0; j != perChunk; ++j) {
                                    runGroupM128_4L0C<Kind == W, affine, true>(
                                        l1Slot0 + j * group * 64, l1Slot0 + actBytes + j * group * 64,
                                        at + j * (131072 / perChunk), loc0 + j, prevG, prevInit);
                                    prevInit = false;
                                    prevG = loc0 + j;
                                }
                            }
                        }
                        SetFlag<HardEvent::MTE1_MTE2>(0);
                        WaitFlag<HardEvent::MTE1_MTE2>(0);
                        asyncDraftA(l1Slot0, work + sBase0 + (gBase + (c + 2) * perChunk) * group * 64, actBytes);
                        asyncDraftA(l1Slot0 + actBytes, work + sBase1 + (gBase + (c + 2) * perChunk) * group * 64,
                                    actBytes);
                        SetFlag<HardEvent::MTE2_MTE1>(0);
                        WaitFlag<HardEvent::MTE2_MTE1>(1);
                        {
                            U loc0 = (c + 1) * perChunk, at = (c + 1) * chunkStride;
                            for (U j = 0; j != perChunk; ++j) {
                                runGroupM128_4L0C<Kind == W, affine, true>(
                                    l1Slot1 + j * group * 64, l1Slot1 + actBytes + j * group * 64,
                                    at + j * (131072 / perChunk), loc0 + j, prevG, prevInit);
                                prevInit = false;
                                prevG = loc0 + j;
                            }
                        }
                        SetFlag<HardEvent::MTE1_MTE2>(1);
                        WaitFlag<HardEvent::MTE1_MTE2>(1);
                    }
                    const U remC = pairs * 2;
                    WaitFlag<HardEvent::MTE2_MTE1>(0);
                    if (remC + 1 != nCh) {
                        asyncDraftA(l1Slot1, work + sBase0 + (gBase + (remC + 1) * perChunk) * group * 64, actBytes);
                        asyncDraftA(l1Slot1 + actBytes, work + sBase1 + (gBase + (remC + 1) * perChunk) * group * 64,
                                    actBytes);
                        SetFlag<HardEvent::MTE2_MTE1>(1);
                        {
                            U loc0 = remC * perChunk, at = remC * chunkStride;
                            if (pairs == 0) {
                                runGroupM128_4L0C<Kind == W, affine, false>(l1Slot0, l1Slot0 + actBytes, at, loc0, 0,
                                                                            false);
                                prevInit = true;
                                prevG = loc0;
                                for (U j = 1; j != perChunk; ++j) {
                                    runGroupM128_4L0C<Kind == W, affine, true>(
                                        l1Slot0 + j * group * 64, l1Slot0 + actBytes + j * group * 64,
                                        at + j * (131072 / perChunk), loc0 + j, prevG, prevInit);
                                    prevInit = false;
                                    prevG = loc0 + j;
                                }
                            } else {
                                for (U j = 0; j != perChunk; ++j) {
                                    runGroupM128_4L0C<Kind == W, affine, true>(
                                        l1Slot0 + j * group * 64, l1Slot0 + actBytes + j * group * 64,
                                        at + j * (131072 / perChunk), loc0 + j, prevG, prevInit);
                                    prevInit = false;
                                    prevG = loc0 + j;
                                }
                            }
                        }
                        WaitFlag<HardEvent::MTE2_MTE1>(1);
                        {
                            U loc0 = (remC + 1) * perChunk, at = (remC + 1) * chunkStride;
                            for (U j = 0; j != perChunk; ++j) {
                                runGroupM128_4L0C<Kind == W, affine, true>(
                                    l1Slot1 + j * group * 64, l1Slot1 + actBytes + j * group * 64,
                                    at + j * (131072 / perChunk), loc0 + j, prevG, prevInit);
                                prevInit = false;
                                prevG = loc0 + j;
                            }
                        }
                    } else {
                        U loc0 = remC * perChunk, at = remC * chunkStride;
                        if (pairs == 0) {
                            runGroupM128_4L0C<Kind == W, affine, false>(l1Slot0, l1Slot0 + actBytes, at, loc0, 0,
                                                                        false);
                            prevInit = true;
                            prevG = loc0;
                            for (U j = 1; j != perChunk; ++j) {
                                runGroupM128_4L0C<Kind == W, affine, true>(
                                    l1Slot0 + j * group * 64, l1Slot0 + actBytes + j * group * 64,
                                    at + j * (131072 / perChunk), loc0 + j, prevG, prevInit);
                                prevInit = false;
                                prevG = loc0 + j;
                            }
                        } else {
                            for (U j = 0; j != perChunk; ++j) {
                                runGroupM128_4L0C<Kind == W, affine, true>(
                                    l1Slot0 + j * group * 64, l1Slot0 + actBytes + j * group * 64,
                                    at + j * (131072 / perChunk), loc0 + j, prevG, prevInit);
                                prevInit = false;
                                prevG = loc0 + j;
                            }
                        }
                    }
                    contributionM32<affine>(80 * KiB, 48 * KiB, 107 * KiB, 32, prevG, prevInit);
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    WaitFlag<HardEvent::FIX_M>(0);
                    WaitFlag<HardEvent::FIX_M>(1);
                    WaitFlag<HardEvent::FIX_M>(2);
                    WaitFlag<HardEvent::FIX_M>(3);
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    if constexpr (DirectRing) {
                        U row0 = si0 * 64u, live0 = valid - row0 < 64u ? valid - row0 : 64u;
                        commitHalfRing(0, dstBase, row0, live0);
                        if (hasSi1) {
                            U row1 = si1 * 64u, live1 = valid - row1 < 64u ? valid - row1 : 64u;
                            commitHalfRing(32 * KiB, dstBase, row1, live1);
                        }
                    } else if constexpr (DirectKey) {
                        U row0 = si0 * 64u, live0 = valid - row0 < 64u ? valid - row0 : 64u;
                        directKeyCommit(0, dstBase, row0, live0);
                        if (hasSi1) {
                            U row1 = si1 * 64u, live1 = valid - row1 < 64u ? valid - row1 : 64u;
                            directKeyCommit(32 * KiB, dstBase, row1, live1);
                        }
                    } else {
                        bool isLastWin = (gEnd == count);
                        commitStripeAcc32(0, dstBase + si0 * 64 * pitch, gBase != 0, isLastWin);
                        if (hasSi1) {
                            commitStripeAcc32(32 * KiB, dstBase + si1 * 64 * pitch, gBase != 0, isLastWin);
                        }
                    }
                }
            }
        }
    }
    static constexpr double power(U i) { return i ? 0.7773650302387758 * power(i - 1) : 1.0; }
    template <U I0>
    static constexpr float frequency = static_cast<float>(power(I0));
    template <U I0>
    __aicore__ inline void frequencies()
    {
        Duplicate(f(Weight + 32 * I0), frequency<I0>, 8);
        if constexpr (I0 < 63)
            frequencies<I0 + 1>();
    }
    __simd_callee__ static inline void poly(F& v, F& square, float c, Mask& m)
    {
        Reg::Mul(v, v, square, m);
        Reg::Adds(v, v, c, m);
    }
    __aicore__ __attribute__((noinline)) void rotary(U row, U live)
    {
        auto pos = reinterpret_cast<__ubuf__ int32_t*>(ptr(0));
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<int32_t>(n);
            I lane;
            Reg::Arange<int32_t>(lane, 0);
            Reg::Adds(lane, lane, int(start + row), m);
            Reg::StoreAlign(pos, lane, m);
        }
        vectorDone();
        Cast(f(256), ub.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, 64);
        vectorDone();
        auto p = fp(256), freq = fp(Weight), cs = fp(32 * KiB);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            F time, w, x, y, t, z, co, si;
            Reg::LoadAlign(time, p);
#pragma nounroll
            for (U i = 0; i < 64; ++i) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(w, freq + 8 * i);
                Reg::Mul(x, time, w, m);
                Reg::Muls(y, x, 0.15915494309189534f, m);
                Reg::Adds(y, y, 12582912.f, m);
                Reg::Adds(y, y, -12582912.f, m);
                Reg::Muls(t, y, 6.28125f, m);
                Reg::Sub(x, x, t, m);
                Reg::Muls(t, y, 0.0019353071795864769f, m);
                Reg::Sub(x, x, t, m);
                Reg::Mul(z, x, x, m);
                Reg::Duplicate(co, 1.f / 20922789888000.f, m);
                poly(co, z, -1.f / 87178291200.f, m);
                poly(co, z, 1.f / 479001600.f, m);
                poly(co, z, -1.f / 3628800.f, m);
                poly(co, z, 1.f / 40320.f, m);
                poly(co, z, -1.f / 720.f, m);
                poly(co, z, 1.f / 24.f, m);
                poly(co, z, -0.5f, m);
                poly(co, z, 1.f, m);
                Reg::Duplicate(si, 1.f / 355687428096000.f, m);
                poly(si, z, -1.f / 1307674368000.f, m);
                poly(si, z, 1.f / 6227020800.f, m);
                poly(si, z, -1.f / 39916800.f, m);
                poly(si, z, 1.f / 362880.f, m);
                poly(si, z, -1.f / 5040.f, m);
                poly(si, z, 1.f / 120.f, m);
                poly(si, z, -1.f / 6.f, m);
                poly(si, z, 1.f, m);
                Reg::Mul(si, si, x, m);
                Reg::StoreAlign(cs + 64 * i, co, m);
                Reg::StoreAlign(cs + 4096 + 64 * i, si, m);
            }
        }
        vectorDone();
        auto nd = fp(0);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            I index;
            F y;
            Reg::Arange<int32_t>(index, 0);
            Reg::Muls(index, index, 64, m);
#pragma nounroll
            for (U offset = 0; offset < 8192; offset += 64) {
                Reg::Gather(y, cs + (offset / 128) + (offset / 64 % 2) * 4096, (Index&)index, m);
                Reg::StoreAlign(nd + offset, y, m);
            }
        }
        vectorDone();
        write(work + Rotary + row * 512, 0, 512, live);
    }
    // Fused 1-read RMSNorm + RoPE + direct interleaved FP16 ring commit (ZERO L1 push/pull, ZERO interleave VF!)
    __aicore__ __attribute__((noinline)) void rotateAndCommitKey(U dst, U plane, U row, U live)
    {
        if (live < 64)
            fill(Fix, 0, 8192);
        read(Fix, work + Rotary + row * 512, 512, live);
        for (U head = 0; head != 2; ++head) {
            stripRead(work + dst + head * 512, 1024, live);
            fastRowReduceSq96K(Norm);
            rms(Norm, 128);
            auto x = fp(0), wt = fp(Weight), rn = fp(Norm), trig = fp(Fix);
            auto hOut = reinterpret_cast<Halves>(ptr(32 * KiB)) + head * 128;
            __VEC_SCOPE__
            {
                U n = 64;
                Mask m = Reg::UpdateMask<float>(n);
                F w0, w1, a, b, s, c, si, t, u;
                HVec ha, hb;
                Reg::LoadAlign(w0, wt);
                Reg::LoadAlign(w1, wt + 64);
#pragma nounroll
                for (U r = 0; r < 64; ++r) {
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(s, rn + r);
                    U ro = r * 128, dstO = r * 256;
                    Reg::LoadAlign(a, x + ro);
                    Reg::Mul(a, a, w0, m);
                    Reg::Mul(a, a, s, m);
                    Reg::LoadAlign(b, x + ro + 64);
                    Reg::Mul(b, b, w1, m);
                    Reg::Mul(b, b, s, m);
                    Reg::LoadAlign(c, trig + ro);
                    Reg::LoadAlign(si, trig + ro + 64);
                    Reg::Mul(t, a, c, m);
                    Reg::Mul(u, b, si, m);
                    Reg::Sub(t, t, u, m);
                    Reg::Mul(a, a, si, m);
                    Reg::Mul(b, b, c, m);
                    Reg::Add(u, a, b, m);
                    Reg::Maxs(t, t, -65504.f, m);
                    Reg::Mins(t, t, 65504.f, m);
                    Reg::Maxs(u, u, -65504.f, m);
                    Reg::Mins(u, u, 65504.f, m);
                    Reg::Cast<half, float, PackF32ToF16>(ha, t, m);
                    Reg::Cast<half, float, PackF32ToF16>(hb, u, m);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hOut + dstO, ha, m);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hOut + dstO + 64, hb, m);
                }
            }
            vectorDone();
        }
        commitHalfRing(32 * KiB, plane, row, live);
    }
    __aicore__ inline void commitKV(U src, U plane, U row, U live)
    {
        read(0, work + src, 32768, 2);
        narrow(Fix, 0, 16384);
        U slot = (start + row) & 2047, first = live < 2048 - slot ? live : 2048 - slot;
        auto ring = state + plane * MiB;
        write(ring + slot * 512, Fix, first * 512);
        if (live > first)
            write(ring, Fix + first * 512, (live - first) * 512);
    }
    __aicore__ inline bool run(GM_ADDR params, GM_ADDR ring)
    {
        aux = params;
        state = ring;
        U flags = opt0 & 12;
        if (flags == 12 || layer != 5 || capacity < 128 || capacity > 2048 || (capacity & (capacity - 1)) ||
            padded != ((valid + 127) & ~127u) || padded > capacity || start > 262136u - valid || opt1 > 2048 - valid ||
            start < opt1)
            return false;
        bool small = (flags == 8);
        table(small);
        U nStripes = (valid + 63) / 64;
        // 1. Precompute rotary tables once (hoist frequencies<0>!), then encode all tap stripes [valid, 10240]
        frequencies<0>();
        vectorDone();
        for (U si = 0; si < nStripes; ++si) {
            U row = si * 64, live = valid - row < 64 ? valid - row : 64;
            rotary(row, live);
        }
        for (U si = 0; si < nStripes; ++si) {
            U row = si * 64, live = valid - row < 64 ? valid - row : 64;
            auto input = work + Tap + (opt1 + row) * 40960;
            if (small)
                encodeStripe<10240, 128>(input, live, si);
            else
                encodeStripe10K_256(input, live, si);
        }
        // 2. Weight-stationary FC [valid, 10240] -> tile-major contiguous Phase[8 tiles, 2 MiB] (pitch=1024!)
        for (U t = 0; t < 8; ++t) {
            if (small)
                projectAll<A128, true>(t * 10 * 139264, Phase + t * 2 * MiB, 1024, nStripes);
            else
                projectAll<W, true>(t * 20 * W8, Phase + t * 2 * MiB, 1024, nStripes);
        }
        // 3. Fused L1 RMSNorm + encode [valid, 2048] from tile-major Phase (ZERO strided L1 pulls!)
        for (U si = 0; si < nStripes; ++si) {
            U row = si * 64, live = valid - row < 64 ? valid - row : 64;
            if (small)
                normAndEncode2048<128>(row, live, si);
            else
                normAndEncode2048<256>(row, live, si);
        }
        // 4. Weight-stationary 5L K/V projections + fused 1-read RoPE/commit (V writes directly to ring!)
        for (U l = 0; l < 5; ++l) {
            // K (v == 0): DirectKey=true fuses RMSNorm+RoPE+ring commit directly in UB (ZERO Phase GM!)
            {
                read(Weight, aux + 4 * (4096 + 20736 * l + 2176), 512);
                if (small) {
                    U dstBase = Phase + 16 * MiB;
                    projectAll<A128, false>(11669504 + l * 27181056 + 3284992, dstBase, 1024, nStripes);
                    for (U si = 0; si < nStripes; ++si) {
                        U row = si * 64, live = valid - row < 64 ? valid - row : 64;
                        rotateAndCommitKey(dstBase + row * 1024, 2 * l, row, live);
                    }
                } else if (flags == 0 && l) {
                    projectAll<A256, false, false, true>(71331840 + (l - 1) * 26443776 + 3219456, 2 * l, 1024,
                                                         nStripes);
                } else {
                    projectAll<W, false, false, true>(21663744 + l * 49668096 + 5283840, 2 * l, 1024, nStripes);
                }
            }
            // V (v == 1): DirectRing=true writes accH FP16 directly to ring (ZERO Phase GM, ZERO commitKV!)
            {
                if (small) {
                    U dstBase = Phase + 18 * MiB;
                    projectAll<A128, false>(11669504 + l * 27181056 + 3284992 + 278528, dstBase, 1024, nStripes);
                    for (U si = 0; si < nStripes; ++si) {
                        U row = si * 64, live = valid - row < 64 ? valid - row : 64;
                        commitKV(dstBase + row * 1024, 2 * l + 1, row, live);
                    }
                } else if (flags == 0 && l) {
                    projectAll<A256, false, true>(71331840 + (l - 1) * 26443776 + 3219456 + 270336, 2 * l + 1, 1024,
                                                  nStripes);
                } else {
                    projectAll<W, false, true>(21663744 + l * 49668096 + 5283840 + 528384, 2 * l + 1, 1024, nStripes);
                }
            }
        }
        return true;
    }
};
} // namespace pf70m6
} // namespace

extern "C" __global__ __aicore__ void pf70_df2_ctx(GM_ADDR cmd, GM_ADDR bank, GM_ADDR aux, GM_ADDR df2_state_gm,
                                                   GM_ADDR pf70_work_gm, GM_ADDR result, GM_ADDR workspace,
                                                   GM_ADDR tiling)
{
    using namespace AscendC;
    uint64_t enter = GetSystemCycle();
    LocalTensor<uint8_t> ub(TPosition::VECCALC, 0, 131072);
    LocalTensor<uint8_t> l1(TPosition::A1, 0, 1040384);
    LocalTensor<uint8_t> a(TPosition::A2, 0, 65536);
    LocalTensor<uint8_t> b(TPosition::B2, 0, 65536);
    LocalTensor<uint8_t> c(TPosition::CO1, 0, 131072);
    pf70m6::Context op;
    op.ub = ub;
    op.l1 = l1;
    op.a = a;
    op.b = b;
    op.c = c;
    bool ok = op.begin(cmd, bank, pf70_work_gm) && op.run(aux, df2_state_gm);
    op.finish(result, enter, ok);
}
