// OMC 6 (v70-pf-mhc): 2-slot L1 async ping-pong + permanent L0A A2 + M=16 row-0-only
// 4-group SymW4_B128 zero-interleave dequant for pf70_outhc_lm (55 ms -> ~4 ms).
#include "pf70_m6_hc.h"

namespace {
namespace pf70m6 {
constexpr Reg::CastTrait UnpackF16ToF32{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                        RoundMode::UNKNOWN};

struct Terminal : Hyper {
    // 32 KiB streaming argmax (exact tie-break: earliest ID wins).
    __aicore__ __attribute__((noinline)) void anchor()
    {
        fill(32 * KiB, -3.40282346e38f, 64);
        auto ids = reinterpret_cast<__ubuf__ int32_t*>(ptr(33 * KiB));
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<int32_t>(n);
            I lane;
            Reg::Arange<int32_t>(lane, 0);
            Reg::StoreAlign(ids, lane, m);
        }
        vectorDone();
        // 248320 = 40 * 6208 (24832 B <= 32 KiB, constant trip count -> zero VF zero-trip guard)
        for (U base = 0; base < 248320; base += 6208) {
            read(0, work + Phase + base * 4, 6208 * 4);
            verify(0, 6208);
            auto scores = fp(0), best = fp(32 * KiB);
            __VEC_SCOPE__
            {
                U n = 64;
                Mask all = Reg::UpdateMask<float>(n), choose;
                F x, b;
                I id, v;
                Reg::LoadAlign(b, best);
                Reg::LoadAlign(id, ids);
                Reg::Arange<int32_t>(v, 0);
                Reg::Adds(v, v, int(base), all);
#pragma nounroll
                for (U i = 0; i < 6208; i += 64) {
                    Reg::LoadAlign(x, scores + i);
                    Reg::Compare<float, CMPMODE::GE>(choose, b, x, all);
                    Reg::Select(id, id, v, choose);
                    Reg::Max(b, b, x, all);
                    Reg::Adds(v, v, 64, all);
                }
                Reg::StoreAlign(best, b, all);
                Reg::StoreAlign(ids, id, all);
            }
            vectorDone();
        }
        Cast(f(0), ub.ReinterpretCast<int32_t>()[33 * KiB / 4], RoundMode::CAST_NONE, 64);
        vectorDone();
        auto best = fp(32 * KiB), tok = fp(0), top = fp(34 * KiB);
        __VEC_SCOPE__
        {
            U n = 64;
            Mask all = Reg::UpdateMask<float>(n);
            F x, y;
            Reg::LoadAlign(x, best);
            Reg::Reduce<Reg::ReduceType::MAX>(y, x, all);
            Reg::StoreAlign(top, y, all);
        }
        vectorDone();
        __VEC_SCOPE__
        {
            U n = 64;
            Mask all = Reg::UpdateMask<float>(n), ties;
            F x, id, y, v;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(v, top);
            Reg::LoadAlign(x, best);
            Reg::LoadAlign(id, tok);
            Reg::Compare<float, CMPMODE::EQ>(ties, v, x, all);
            Reg::Duplicate(y, 248320.f, all);
            Reg::Select(id, id, y, ties);
            Reg::Neg(id, id, all);
            Reg::Reduce<Reg::ReduceType::MAX>(y, id, all);
            Reg::Neg(y, y, all);
            Reg::StoreAlign(tok, y, all);
            Reg::StoreAlign(best, v, all);
        }
        vectorDone();
        __VEC_SCOPE__
        {
            U n = 64;
            Mask m = Reg::UpdateMask<float>(n);
            F id;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(id, tok);
            Reg::StoreAlign(tok, id, m);
        }
        vectorDone();
        Cast(ub.ReinterpretCast<int32_t>()[256], f(0), RoundMode::CAST_RINT, 64);
        vectorDone();
        write(work + Phase + MiB, 1024, 32);
        write(work + Phase + MiB + 32, 32 * KiB, 32);
    }

    __aicore__ inline void asyncLoadW4Tile(U slot, GM_ADDR src)
    {
        U dst = slot * 2 * W4;
        copy_gm_to_cbuf(cache(dst), src, 0, 8, 1056, 0, 0, PAD_NONE);
    }

    template <bool FirstKs, bool LastKs>
    __aicore__ inline void dequantRow0(U fixBase, U scRowOff)
    {
        auto fixH = reinterpret_cast<Halves>(ptr(fixBase));
        auto scRow = reinterpret_cast<Halves>(ptr(scRowOff));
        auto acc = fp(0);
        auto rowS = fp(Scale);
        __VEC_SCOPE__
        {
            U nf = 64;
            Mask mf = Reg::UpdateMask<float>(nf);
            HVec hv, sv;
            F p, s, sum, rs;
            if constexpr (LastKs)
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(rs, rowS);
#pragma nounroll
            for (U cOff = 0; cOff < 256; cOff += 64) {
                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, fixH + cOff);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(sv, scRow + cOff);
                Reg::Cast<float, half, UnpackF16ToF32>(p, hv, mf);
                Reg::Cast<float, half, UnpackF16ToF32>(s, sv, mf);
                Reg::Mul(p, p, s, mf);
                if constexpr (FirstKs) {
                    sum = p;
                } else {
                    Reg::LoadAlign(sum, acc + cOff);
                    Reg::Add(sum, sum, p, mf);
                }
                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, fixH + 4096 + cOff);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(sv, scRow + 256 + cOff);
                Reg::Cast<float, half, UnpackF16ToF32>(p, hv, mf);
                Reg::Cast<float, half, UnpackF16ToF32>(s, sv, mf);
                Reg::Mul(p, p, s, mf);
                Reg::Add(sum, sum, p, mf);

                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, fixH + 8192 + cOff);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(sv, scRow + 512 + cOff);
                Reg::Cast<float, half, UnpackF16ToF32>(p, hv, mf);
                Reg::Cast<float, half, UnpackF16ToF32>(s, sv, mf);
                Reg::Mul(p, p, s, mf);
                Reg::Add(sum, sum, p, mf);

                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, fixH + 12288 + cOff);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(sv, scRow + 768 + cOff);
                Reg::Cast<float, half, UnpackF16ToF32>(p, hv, mf);
                Reg::Cast<float, half, UnpackF16ToF32>(s, sv, mf);
                Reg::Mul(p, p, s, mf);
                Reg::Add(sum, sum, p, mf);

                if constexpr (LastKs)
                    Reg::Mul(sum, sum, rs, mf);
                Reg::StoreAlign(acc + cOff, sum, mf);
            }
        }
        vectorDone();
    }

    __aicore__ __attribute__((always_inline)) inline void computeTile(U slot, U nt, U scHBase, U fixBase)
    {
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        auto xa = reinterpret_cast<__ca__ int8_t*>(ca);
        auto yb = reinterpret_cast<__cb__ int8_t*>(cb);
        auto fixH = reinterpret_cast<Halves>(ptr(fixBase));
        const U wBase = slot * 2 * W4;

        edge<HardEvent::V_MTE1>();
        copy_cbuf_to_ubuf(ptr(scHBase), cache(wBase + 131072), 0, 1, 128, 0, 0);
        copy_cbuf_to_ubuf(ptr(scHBase + 4096), cache(wBase + W4 + 131072), 0, 1, 128, 0, 0);
        edge<HardEvent::MTE1_V>();

        for (U ks = 0; ks < 4; ++ks) {
            const U wChunk = wBase + (ks / 2) * W4 + (ks % 2) * 65536;
            if (ks == 0)
                edge<HardEvent::V_MTE1>();
            load_cbuf_to_cb(cb, cache(wChunk), 0, 128, 1, 0, 0, inc);
            edge<HardEvent::MTE1_M>();

            const U g0 = ks * 4;
            mad_s8s4(cc + 0 * 4096, xa + (g0 + 0) * 2048, yb + 0 * 16384, 0, 16, 128, 256, 0, false, false, true);
            SetFlag<HardEvent::M_FIX>(0);
            mad_s8s4(cc + 1 * 4096, xa + (g0 + 1) * 2048, yb + 1 * 16384, 0, 16, 128, 256, 0, false, false, true);
            SetFlag<HardEvent::M_FIX>(1);
            mad_s8s4(cc + 2 * 4096, xa + (g0 + 2) * 2048, yb + 2 * 16384, 0, 16, 128, 256, 0, false, false, true);
            SetFlag<HardEvent::M_FIX>(2);
            mad_s8s4(cc + 3 * 4096, xa + (g0 + 3) * 2048, yb + 3 * 16384, 0, 16, 128, 256, 0, false, false, true);
            SetFlag<HardEvent::M_FIX>(3);

            set_fpc(0ULL);
            WaitFlag<HardEvent::M_FIX>(0);
            copy_matrix_cc_to_ub(fixH + 0 * 4096, cc + 0 * 4096, 0, 256, 16, 256, 16, 0, 0, 10, 0, false, true, 0ULL, 0,
                                 false, false, 0, false, false, false, false);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            SetFlag<HardEvent::V_MTE1>(7);
            WaitFlag<HardEvent::V_MTE1>(7);
            WaitFlag<HardEvent::M_FIX>(1);
            copy_matrix_cc_to_ub(fixH + 1 * 4096, cc + 1 * 4096, 0, 256, 16, 256, 16, 0, 0, 10, 0, false, true, 0ULL, 0,
                                 false, false, 0, false, false, false, false);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            SetFlag<HardEvent::V_MTE1>(7);
            WaitFlag<HardEvent::V_MTE1>(7);
            WaitFlag<HardEvent::M_FIX>(2);
            copy_matrix_cc_to_ub(fixH + 2 * 4096, cc + 2 * 4096, 0, 256, 16, 256, 16, 0, 0, 10, 0, false, true, 0ULL, 0,
                                 false, false, 0, false, false, false, false);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            SetFlag<HardEvent::V_MTE1>(7);
            WaitFlag<HardEvent::V_MTE1>(7);
            WaitFlag<HardEvent::M_FIX>(3);
            copy_matrix_cc_to_ub(fixH + 3 * 4096, cc + 3 * 4096, 0, 256, 16, 256, 16, 0, 0, 10, 0, false, true, 0ULL, 0,
                                 false, false, 0, false, false, false, false);
            set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
            SetFlag<HardEvent::V_MTE1>(7);
            WaitFlag<HardEvent::V_MTE1>(7);
            edge<HardEvent::FIX_M>();

            if (ks == 0)
                dequantRow0<true, false>(fixBase, scHBase + ks * 2048);
            else if (ks < 3)
                dequantRow0<false, false>(fixBase, scHBase + ks * 2048);
            else
                dequantRow0<false, true>(fixBase, scHBase + ks * 2048);
        }
        verify(0, 256);
        write(work + Phase + nt * 1024, 0, 1024);
    }

    __aicore__ __attribute__((noinline)) void vocab(U offset, U stop)
    {
        constexpr U localA = 816 * KiB;
        constexpr U fixBase = 16 * KiB;
        constexpr U scHBase = 80 * KiB;
        static_assert(4 * W4 <= localA && localA + 128 * KiB <= 1008 * KiB);
        static_assert(scHBase + 8 * KiB <= Scale);

        for (U s = 0; s < 4; ++s)
            span(localA + s * 32768, A2, 0, s * 512);
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        edge<HardEvent::V_MTE1>();
        for (U g = 0; g < 16; ++g) {
            load_cbuf_to_ca(ca + g * 2048, cache(localA + g * 8192), 0, 4, 4, 0, 0, inc);
        }
        read(Scale, work + S2, 256);
        verify(Scale, 64, 1.e-12f);

        const U nTiles = stop - start;
        const U pairs = (nTiles - 1) >> 1;
        edge<HardEvent::MTE1_MTE2>();
        asyncLoadW4Tile(0, bank + offset + start * 2 * W4);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        for (U p = 0; p != pairs; ++p) {
            const U i = p * 2;
            asyncLoadW4Tile(1, bank + offset + (start + i + 1) * 2 * W4);
            SetFlag<HardEvent::MTE2_MTE1>(1);
            WaitFlag<HardEvent::MTE2_MTE1>(0);
            computeTile(0, start + i, scHBase, fixBase);
            SetFlag<HardEvent::MTE1_MTE2>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(0);
            asyncLoadW4Tile(0, bank + offset + (start + i + 2) * 2 * W4);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            WaitFlag<HardEvent::MTE2_MTE1>(1);
            computeTile(1, start + i + 1, scHBase, fixBase);
            SetFlag<HardEvent::MTE1_MTE2>(1);
            WaitFlag<HardEvent::MTE1_MTE2>(1);
        }
        const U rem0 = pairs * 2;
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        computeTile(0, start + rem0, scHBase, fixBase);
        if (rem0 + 1 != nTiles) {
            asyncLoadW4Tile(1, bank + offset + (start + rem0 + 1) * 2 * W4);
            SetFlag<HardEvent::MTE2_MTE1>(1);
            WaitFlag<HardEvent::MTE2_MTE1>(1);
            computeTile(1, start + rem0 + 1, scHBase, fixBase);
        }
        if (stop == 970)
            anchor();
    }

    __aicore__ inline bool run(GM_ADDR state)
    {
        if (layer != 40 || valid != 1 || padded != 64 || opt2 != 2 || start >= 970 || !opt1 || opt1 > 970 ||
            opt0 != U(start == 0) || (capacity != 256 && (capacity < 128 || capacity > 224)))
            return false;
        LoadFbufOnce();
        if (opt0) {
            U norm = capacity == 256 ? 262225920 : 0;
            prepare<true>(state + 104857600, norm, 0);
            down<true>(norm + 32768);
            up<true>(norm + 2146304);
            publishX<true>();
        }
        vocab(capacity == 256 ? 0 : 16777216, start + opt1 < 970 ? start + opt1 : 970);
        return true;
    }
};
} // namespace pf70m6
} // namespace

extern "C" __global__ __aicore__ void pf70_outhc_lm(GM_ADDR cmd, GM_ADDR bank, GM_ADDR pd_state_gm,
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
    pf70m6::Terminal op;
    op.ub = ub;
    op.l1 = l1;
    op.a = a;
    op.b = b;
    op.c = c;
    bool ok = op.begin(cmd, bank, pf70_work_gm) && op.run(pd_state_gm);
    op.finish(result, enter, ok);
}
