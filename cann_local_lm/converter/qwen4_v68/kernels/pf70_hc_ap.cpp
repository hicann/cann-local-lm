// Rev 20 (v70-pf-mhc Wave 5a), OMC 1: 128-wide .f16 VALU + M=64 Cube KirinX90 dav-l300 mHC + AP + PLE.
// - projectAP: M=64 dual-L0C/L0B/FIX ping-pong + 128-wide .f16 Reg::Mul/Mula + delayed anti-overflow SC2H (~11 ms)
// - upProject: m256-outer L0B-stationary + M=32 dual-L0C/FIX/XN ping-pong + 128-wide .f16 sigmoidF16/Mula + FP16 MixH
// (~3 ms)
// - downProject: M=64 128-wide .f16 spanW8_M64_F16 + FP16 Phase + fused window==3 in-UB silu/quantize (~1.6 ms)
// - injectGateF16: 64 KiB L1 W_inj + contiguous 32 KiB async ping-pong XN + 128-wide .f16 4x Reg::Mula (~1.1 ms)
// - tapQuantAndBa: 256 KiB contiguous FP16 MixH ingress + 128-wide .f16 maxAbs/fastPack128_F16 + 4-batched L0C ba (~1.2
// ms)
// - quantizeNormAll: 1-read 512 KiB contiguous H4 ingress + contiguous XN + fastPack128_F16 A8 from XN (~8 ms)
// - layerOne: M=64 128-wide .f16 pleProjectSuper (FP16 KeysSuper/ValSuper) + contiguous L1-cached pleStream
#include "pf70_hc_isa.h"

#if __NPU_ARCH__ == 3003
namespace pf70hc {
namespace {
using namespace pf70isa;
constexpr U XN = 128 * MiB, A8 = 192 * MiB, A2 = 224 * MiB, Phase = 248 * MiB, Meta = 344 * MiB, Taps = 352 * MiB;
constexpr U SC2 = Meta + 16 * KiB, SC16 = Meta + 48 * KiB, BA = Meta + 64 * KiB, Inj = Meta + 1088 * KiB;
constexpr U Ring = 16465920 * 4;
constexpr U D8 = Phase + 4 * MiB, SD = Phase + 5 * MiB, Mix = Phase + 6 * MiB, XNT = Phase + 22 * MiB,
            Up = Phase + 86 * MiB;
static_assert(XNT + 64 * MiB <= Meta);
constexpr U W8 = 132096, W4 = 135168, WA = 4 * W8, PA = 4 * W4, Side = 122 * KiB;
// Persistent row reductions in V.
constexpr U Inverse = Side, Maximum = Side + 1024, Scale = Side + 1280, InvScale = Side + 1536;
constexpr U HalfScale = Side + 1792, InvHalfScale = Side + 2048, Part = Side + 2304, Weights = Side + 2560,
            Gate = Side + 3072;
constexpr U InvScaleH = Side + 3328, InvHalfScaleH = Side + 3456;
static_assert(InvHalfScaleH + 128 <= Health && PA + 256 * KiB <= 1008 * KiB);

struct Hc : Core {
    GM_ADDR gm;
    GM_ADDR trunk;
    GM_ADDR ple;
    GM_ADDR ring;
    U prefix, flags, norm, down, up, extra;
    U apMode, argLo, argHi;
    U w3Trunk, aw4Attn, cubeAp;

    __aicore__ inline bool command(GM_ADDR input)
    {
        copy_gm_to_ubuf(ptr(0), input, 0, 1, 2, 0, 0);
        edge<HardEvent::MTE2_S>();
        auto fields = ub.ReinterpretCast<U>();
        U magic = fields.GetValue(0), l = fields.GetValue(3), cap = fields.GetValue(4);
        start = fields.GetValue(1);
        valid = fields.GetValue(2);
        generation = fields.GetValue(5);
        nonce = fields.GetValue(6);
        prefix = fields.GetValue(7);
        flags = fields.GetValue(8);
        if (magic != 0x34434650 || l >= 40 || start % 64 || !valid || valid > 4096 || start > 262136u - valid ||
            (cap != 256 && (cap < 128 || cap > 224)) || !generation || !nonce || prefix > 262136u ||
            prefix < start + valid || flags > 1)
            return false;
        U apSpec = fields.GetValue(9);
        if (apSpec & 0xFF0000C0u)
            return false;
        cubeAp = apSpec & 32u;
        if (cubeAp && (!(apSpec & 16u) || prefix <= 32768u))
            return false;
        U mode = apSpec & 7u;
        bool w3 = (apSpec & 8u) != 0u;
        bool aw4 = (apSpec & 16u) != 0u;
        if (!w3 && cap != 256 && cap < 192)
            return false;
        U lo = (apSpec >> 8) & 0xFFu;
        U hi = (apSpec >> 16) & 0xFFu;
        bool qsa = (l % 4 == 3);
        U nPlanes = qsa ? 36u : 48u;
        if (mode > 5u)
            return false;
        if (mode == 0u || mode == 1u) {
            if (lo != 0u || hi != 0u)
                return false;
        } else if (mode == 2u || mode == 3u) {
            if (qsa || !(lo < hi) || hi > 8u)
                return false;
        } else {
            if ((lo & 1u) || (hi & 1u) || !(lo < hi) || hi > nPlanes)
                return false;
        }
        apMode = mode;
        argLo = lo;
        argHi = hi;
        w3Trunk = w3;
        aw4Attn = aw4;
        layer = l;
        capacity = cap;
        padded = (valid + 127) & ~127u;
        U dW4 = aw4 ? W4Aw4Delta : 0u;
        norm = qsa ? (16146432u + 96u * dW4) : (20471808u + 128u * dW4);
        down = norm + 32768;
        up = down + 16 * W8 + 65536;
        extra = qsa ? (25333760u + 96u * dW4) : (29659136u + 128u * dW4);
        return true;
    }
#include "pf70_hc_norm_inject.inl"
#include "pf70_hc_up_down_ba.inl"
#include "pf70_hc_ple.inl"
#include "pf70_hc_ap_proj.inl"

    // AW4 only. Keep the original symmetric path and reuse its two-group
    // MAD, ordered FIX drains and dequant VFs. The last HC weight slot is
    // dead at this point. L1: W[0,544), A[544,800), sums[800,928),
    // scales[928,936), packed m_eff[936,952) KiB. No bank padding assumed.
    static constexpr U Sums = 800 * KiB, Rows = 928 * KiB, Bias = 936 * KiB;
    static constexpr U BiasUb = 112 * KiB, SumUb = 120 * KiB, RowUb = 122 * KiB;
    static_assert(Bias + 16 * KiB == 952 * KiB && 968 * KiB <= Table && RowUb + 128 <= Health);

    template <U Sub>
    __aicore__ inline void finish664(U scales, GM_ADDR dst)
    {
        constexpr U off = Sub * 16384;
        auto acc = apUb(off), fx = apUb((Sub + 1) * 32768), sc = apUb(scales);
        auto w = apUb(BiasUb), g = apUb(SumUb + Sub * 64), row = apUb(RowUb + Sub * 64);
        apBias664<0>(acc, fx, sc, w, g, row);
        apBias664<6>(acc, fx, sc, w, g, row);
        apBias664<12>(acc, fx, sc, w, g, row);
        SetFlag<HardEvent::V_MTE3>(5);
        WaitFlag<HardEvent::V_MTE3>(5);
        copy_ubuf_to_gm(dst + off, ptr(off), 0, 1, 512, 0, 0);
    }

    __aicore__ inline void finishCubeAp(GM_ADDR dst)
    {
        // Preserve the 16 main Mulas before joining the K16 correction.
        auto acc = apUb(0), corr = apUb(32 * KiB), row = apUb(RowUb);
        __VEC_SCOPE__
        {
            U n = 128;
            Mask m = Reg::UpdateMask<half>(n);
            HVec lo, hi, c0, c1, s;
#pragma nounroll
            for (U r = 0; r < 64; ++r) {
                U i = r * 256;
                Reg::LoadAlign(lo, acc + i);
                Reg::LoadAlign(hi, acc + i + 128);
                Reg::LoadAlign(c0, corr + i);
                Reg::LoadAlign(c1, corr + i + 128);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(s, row + r);
                Reg::Add(lo, lo, c0, m);
                Reg::Add(hi, hi, c1, m);
                Reg::Mul(lo, lo, s, m);
                Reg::Mul(hi, hi, s, m);
                Reg::StoreAlign(acc + i, lo, m);
                Reg::StoreAlign(acc + i + 128, hi, m);
            }
        }
        vectorDone();
        SetFlag<HardEvent::V_MTE3>(5);
        WaitFlag<HardEvent::V_MTE3>(5);
        copy_ubuf_to_gm(dst, ptr(0), 0, 1, 1024, 0, 0);
    }

    template <U Q, bool Plane1, bool Next, bool Cube>
    __aicore__ __attribute__((always_inline)) inline void awQuad(U cur, U next, U tile, GM_ADDR dst)
    {
        constexpr U ca = (Q % 2) * 32768, ks = (Q + 2) % 4;
        constexpr U sc = (Plane1 ? 104 : 96) * KiB + Q * 2048;
        constexpr U w = Plane1 ? 2 * W4Aw4 : 0;
        constexpr U refill = Q == 3 ? 2 * W4Aw4 - w : w + ((Q + 1) / 2) * W4Aw4 + ((Q + 1) % 2) * 65536;
        const U slot = Q < 2 || !Plane1 ? cur : next;
        apMadPair<1>(ca + 8192, 0);
        apDrainPair<0>();
        // Padded K16 uses CA0[0,16K) and CB0[0,22K) after quad 3's first pair.
        if constexpr ((Q < 2 || Next) && !(Cube && Q == 2))
            loadA2CaGPair(ca, slot, ks, 0);
        if constexpr (Q == 0)
            WaitFlag<HardEvent::MTE3_V>(5);
        apPairVF<Q == 0, false>(32768, 0, sc, 0);
        setVFix<false>();
        apWaitCb<1>();
        apMadPair<0>(ca + 16384, 32768);
        apDrainPair<1, 0, Q != 3 || (Next && !Cube)>(refill);
        if constexpr ((Q < 2 || Next) && !(Cube && Q == 2))
            loadA2CaGPair(ca, slot, ks, 1);
        if constexpr (Q == 0)
            WaitFlag<HardEvent::MTE3_V>(4);
        apPairVF<Q == 0, false>(65536, 16384, sc, 0);
        setVFix<true>();
        apMadPair<1>(ca + 24576, 32768);
        apDrainPair<0>();
        if constexpr (Q < 2 || Next)
            loadA2CaGPair(ca, slot, ks, 2);
        if constexpr (Q == 3 && Cube) {
            WaitFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::FIX_M>(2);
            aw4LaunchBias<16>(Sums + tile * 2048, Bias + Plane1 * 8192);
        }
        if constexpr (Q == 3 && (!Cube || !Plane1))
            WaitFlag<HardEvent::MTE1_V>(5);
        if constexpr (Q == 3 && !Cube)
            finish664<0>(sc + 1024, dst);
        else
            apPairVF<false, false>(32768, 0, sc + 1024, 0);
        if constexpr (Q != 3 || !Cube)
            setVFix<false>();
        if constexpr (Q != 3 || (Next && !Cube)) {
            apWaitCb<0>();
            apMadPair<0>(32768 - ca, 0);
        }
        apDrainPair<1, 1, Q != 3 || Next>(refill + 32768);
        if constexpr (Q < 2 || Next)
            loadA2CaGPair(ca, slot, ks, 3);
        if constexpr (Q == 3 && !Cube)
            finish664<1>(sc + 1024, dst);
        else
            apPairVF<false, false>(65536, 16384, sc + 1024, 0);
        setVFix<true>();
        if constexpr (Q == 3 && Cube) {
            aw4DrainBias(32 * KiB);
            SetFlag<HardEvent::FIX_M>(0);
            SetFlag<HardEvent::FIX_M>(2);
            if constexpr (Next) {
                loadA2CaGPair(0, slot, 0, 0);
                loadA2CaGPair(0, slot, 0, 1);
                load_cbuf_to_cb(reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr()), cache(refill), 0, 64, 1, 0, 0, inc);
                apSignalCb<0>();
                apWaitCb<0>();
                apMadPair<0>(0, 0);
            }
            finishCubeAp(dst);
            setVFix<false>();
        }
        if constexpr (Q == 3) {
            SetFlag<HardEvent::MTE3_V>(5);
            SetFlag<HardEvent::MTE3_V>(4);
        }
    }

    template <bool Plane1, bool Next, bool Cube>
    __aicore__ __attribute__((always_inline)) inline void awTile(U cur, U next, U tile, U count, GM_ADDR dst)
    {
        awQuad<0, Plane1, Next, Cube>(cur, next, tile, dst);
        awQuad<1, Plane1, Next, Cube>(cur, next, tile, dst);
        if constexpr (!Cube || !Plane1) {
            SetFlag<HardEvent::V_MTE1>(5);
            WaitFlag<HardEvent::V_MTE1>(5);
            if constexpr (!Cube) {
                constexpr U w = Plane1 ? 2 * W4Aw4 : 0;
                copy_cbuf_to_ubuf(ptr(BiasUb), cache(w + W4Sym), 0, 1, 128, 0, 0);
                copy_cbuf_to_ubuf(ptr(BiasUb + 4096), cache(w + W4Aw4 + W4Sym), 0, 1, 128, 0, 0);
                if constexpr (!Plane1)
                    copy_cbuf_to_ubuf(ptr(SumUb), cache(Sums + tile * 2048), 0, 1, 64, 0, 0);
            }
            if constexpr (!Plane1)
                copy_cbuf_to_ubuf(ptr(RowUb), cache(Rows + tile * 128), 0, 1, 4, 0, 0);
            SetFlag<HardEvent::MTE1_V>(5);
        }
        if constexpr (Plane1 && Next) {
            WaitFlag<HardEvent::MTE2_MTE1>(6);
            SetFlag<HardEvent::MTE1_MTE2>(6);
            WaitFlag<HardEvent::MTE1_MTE2>(6);
            if (tile + 2 < count)
                loadA2M64(cur, (tile + 2) * 64);
            SetFlag<HardEvent::MTE2_MTE1>(6);
        }
        awQuad<2, Plane1, Next, Cube>(cur, next, tile, dst);
        awQuad<3, Plane1, Next, Cube>(cur, next, tile, dst);
    }

    template <bool Cube>
    __aicore__ __attribute__((noinline)) void projectAw4()
    {
        set_fpc(0ULL);
        constexpr U a0 = 544 * KiB, a1 = 672 * KiB;
        const U count = (valid + 63) / 64;
        const bool qsa = layer % 4 == 3;
        const bool groups = apMode == 2 || apMode == 3;
        const U end = apMode == 0 ? (qsa ? 36u : 48u) : argHi;
        const U pairs = groups ? 3 * (end - argLo) : (end - argLo) / 2;
        read(0, gm + SC2, 16384);
        Cast(h(BiasUb), f(0), RoundMode::CAST_NONE, 4096);
        vectorDone();
        push(Rows, BiasUb, 8192);
        if constexpr (Cube) {
            fill(0, 0, 4096);
            push(952 * KiB, 0, 16384);
        }
        for (U h64 = 0; h64 < count; ++h64) {
            edge<HardEvent::MTE1_MTE2>();
            loadA2M64(a0, h64 * 64);
            edge<HardEvent::MTE2_MTE1>();
            aw4ComputeGsum2048ToUb(a0, 0, 65536);
            if constexpr (Cube)
                aw4PackK16<64>(67584, 65536);
            push(Sums + h64 * 2048, Cube ? 67584 : 65536, 2048);
        }
        for (U pi = 0; pi < pairs; ++pi) {
            // All six groups of eight planes include Z (32..47). QSA's
            // extra four planes, and only those, use the separate offset.
            U p0 = argLo + (groups ? (pi % 3) * 16 + pi / 3 : pi * 2);
            U p1 = p0 + (groups ? 8 : 1);
            for (U p = 0; p < 2; ++p) {
                U nt = p ? p1 : p0;
                U base = qsa && nt >= 32 ? extra + (nt - 32) * 2 * W4Aw4 : nt * 2 * W4Aw4;
                ingress(p * 2 * W4Aw4, trunk + base, 2 * W4Aw4);
                if constexpr (Cube)
                    aw4PackBiasL1(Bias + p * 8192, p * 2 * W4Aw4);
            }
            edge<HardEvent::V_MTE1>();
            for (U ch = 0; ch < 4; ++ch)
                copy_cbuf_to_ubuf(ptr(96 * KiB + ch * 4096), cache(ch * W4Aw4 + 131072), 0, 1, 128, 0, 0);
            edge<HardEvent::MTE1_V>();
            edge<HardEvent::MTE1_MTE2>();
            loadA2M64(a0, 0);
            edge<HardEvent::MTE2_MTE1>();
            if (count > 1)
                loadA2M64(a1, 64);
            SetFlag<HardEvent::MTE2_MTE1>(6);
            loadA2CaPair(0, a0, 0);
            auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
            load_cbuf_to_cb(cb, cache(0), 0, 64, 1, 0, 0, inc);
            apSignalCb<0>();
            load_cbuf_to_cb(cb + 32768, cache(32768), 0, 64, 1, 0, 0, inc);
            apSignalCb<1>();
            loadA2CaPair(32768, a0, 1);
            SetFlag<HardEvent::FIX_M>(0);
            SetFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::FIX_M>(2);
            SetFlag<HardEvent::FIX_M>(3);
            setVFix<false>();
            setVFix<true>();
            SetFlag<HardEvent::MTE3_V>(5);
            SetFlag<HardEvent::MTE3_V>(4);
            apWaitCb<0>();
            apMadPair<0>(0, 0);
            GM_ADDR dst0 = gm + Phase + p0 * 2 * MiB;
            GM_ADDR dst1 = gm + Phase + p1 * 2 * MiB;
            const U last = count - 1;
            for (U h64 = 0; h64 < last; ++h64) {
                U cur = (h64 & 1) ? a1 : a0, next = (h64 & 1) ? a0 : a1;
                awTile<false, true, Cube>(cur, next, h64, count, dst0 + h64 * 32768);
                awTile<true, true, Cube>(cur, next, h64, count, dst1 + h64 * 32768);
            }
            U cur = (last & 1) ? a1 : a0, next = (last & 1) ? a0 : a1;
            awTile<false, true, Cube>(cur, next, last, count, dst0 + last * 32768);
            awTile<true, false, Cube>(cur, next, last, count, dst1 + last * 32768);
            WaitFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::FIX_M>(1);
            WaitFlag<HardEvent::FIX_M>(2);
            WaitFlag<HardEvent::FIX_M>(3);
            waitVFix<false>();
            waitVFix<true>();
            WaitFlag<HardEvent::MTE3_V>(4);
            WaitFlag<HardEvent::MTE3_V>(5);
            WaitFlag<HardEvent::MTE2_MTE1>(6);
            if (count * 64 < padded) {
                fill(0, 0, 8192);
                edge<HardEvent::V_MTE3>();
                copy_ubuf_to_gm(dst0 + count * 32768, ptr(0), 0, 1, 1024, 0, 0);
                copy_ubuf_to_gm(dst1 + count * 32768, ptr(0), 0, 1, 1024, 0, 0);
                edge<HardEvent::MTE3_V>();
            }
            edge<HardEvent::MTE3_MTE2>();
        }
    }

    __aicore__ inline void stamp(U off, uint64_t tick)
    {
        auto u = ub.ReinterpretCast<U>();
        Duplicate(u[off * 16], U(tick), 8);
        Duplicate(u[off * 16 + 8], U(tick >> 32), 8);
    }
    __aicore__ __attribute__((noinline)) void execute(GM_ADDR result, uint64_t enter)
    {
        set_loop3_para(1ULL);
        fill(Health, 0, 64);
        LoadFbufOnce();
        bool runHc = (apMode != 3u && apMode != 5u);
        bool runAp = (apMode != 1u);
        if (runHc && layer == 1)
            layerOne();
        uint64_t t1 = GetSystemCycle();
        if (runHc && (layer <= 1 || flags))
            quantizeNormAll();
        uint64_t t2 = GetSystemCycle();
        uint64_t t3 = GetSystemCycle();
        if (runHc)
            downProject();
        uint64_t t4 = GetSystemCycle();
        if (runHc)
            upProject();
        uint64_t t5 = GetSystemCycle();
        if (runHc)
            tapQuantAndBa(layer % 4 != 3);
        uint64_t t6 = GetSystemCycle();
        uint64_t t7 = GetSystemCycle();
        if (runAp) {
            if (cubeAp)
                projectAw4<true>();
            else if (aw4Attn)
                projectAw4<false>();
            else
                projectAP();
        }
        PipeBarrier<PIPE_ALL>();
        uint64_t apEnd = GetSystemCycle();
        if (runHc)
            injectGateF16();
        PipeBarrier<PIPE_ALL>();
        uint64_t exit = GetSystemCycle();
        uint64_t dt = exit - apEnd;
        t3 += dt;
        t4 += dt;
        t5 += dt;
        t6 += dt;
        t7 += dt;
        stamp(0, t1);
        stamp(1, t2);
        stamp(2, t3);
        stamp(3, t4);
        stamp(4, t5);
        stamp(5, t6);
        stamp(6, t7);
        stamp(7, exit);
        vectorDone();
        auto words = reinterpret_cast<__ubuf__ U*>(ptr(0));
        __VEC_SCOPE__
        {
            U width = 64;
            Mask all = Reg::UpdateMask<U>(width);
            I lane, mask;
            Index ticks;
            Reg::Arange<int32_t>(lane, 0);
            Reg::Duplicate(mask, 15, all);
            Reg::And(lane, lane, mask, all);
            Reg::Muls(lane, lane, 8, all);
            Reg::Gather(ticks, words, (Index&)lane, all);
            Reg::StoreAlign(words + 128, ticks, all);
        }
        vectorDone();
        write(result + 384, 512, 64);
        complete(result, enter, exit);
        write(result + 128, Health, 256);
        PipeBarrier<PIPE_ALL>();
    }
};
} // namespace
} // namespace pf70hc

extern "C" __global__ __aicore__ void pf70_hc_ap(GM_ADDR cmd, GM_ADDR bank, GM_ADDR bank3, GM_ADDR pd_state_gm,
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
    pf70hc::Hc op;
    op.ub = ub;
    op.l1 = l1;
    op.a = a;
    op.b = b;
    op.c = c;
    if (op.command(cmd)) {
        op.gm = pf70_work_gm;
        uint64_t expStride = op.w3Trunk ? 1277952ULL : 1622016ULL;
        op.trunk = bank + static_cast<uint64_t>(op.capacity) * expStride;
        op.ple = bank3 + static_cast<uint64_t>(op.capacity) * expStride + (op.aw4Attn ? 26843136ULL : 26417152ULL);
        op.ring = pd_state_gm + pf70hc::Ring;
        op.execute(result, enter);
    }
}
#endif
