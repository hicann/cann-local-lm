// KirinX90 OMC 2 (Wave-3 Peak). One MIX block, one invocation per GDN layer/macro-chunk.
// cmd is one immutable cache line: magic, origin, valid, physical layer, C,
// generation, nonce, flags (reserved[0]:
//   bits [2:0] baseFlags: 0=full, 1=AO+inject, 2=full skip-inject,
//                         3=AO-only skip-inject, 4=WY-only skip-pack/AO/inject
//   bit  [3]   aoTo248:   1=write AO_F32 to work+248MiB (zero-alias with A8_8K @ 192MiB)
//   bit  [4]   w3Trunk:   1=use W3_G128_MTAIL expert stride (1,277,952 B) for trunk offsets
//   bit  [5]   dbLoop:    1=persistent multi-strip doorbell loop
//   bit  [6]   wireHalf:  1=write half-precision recurrence wires
//   bit  [7]   aw4Attn:   1=use FlexAda AW4_B128 (139,264 B/ch, unscaled m_eff) Attention weights
//   bit  [8]   cubeAo:    1=K32 compensation (AW4 only, host nPf > 32768),
// rowOff (reserved[1]: local row offset in macro-chunk),
// groupSpec (reserved[2]: 0=all 8 groups [0..8), else (gHi<<4)|gLo for g in [gLo, gHi)).
// Result: 64 FP32 error lanes, four 32-byte cycle records, completion and counter.
//
// Wave-3 Optimizations:
// 1. Conv1d: FP16 L1_Ring (0 Cast/chunk), ping-pong async MTE2 Raw0/Raw1, 4-row sliding window +
//    vrec 1-step NR silu4H, fused FP32 sumSq inside tapsH (0 32K FP32 Band passes),
//    128-lane VGATHER2.b16 direct-to-FRACTAL_NZ K^T transpose + contiguous push(8K).
// 2. WY Body: L1-cached BA (4x less GM), single-VF prefix scan + 128-wide VEXP.f16 E_H,
//    4-parallel 16x16 FP32 + 4xCube 64x64x64 (I-M)(I+M^2)D block-triangular inversion,
//    1-VF vrec scaledHalfH (0 VDIV, 0 Cast, 0 UB->scalar stall), 4-row sigNeg4H Z-Gate,
//    overlapped async MTE2 Z prefetch + async MTE3 Gated write-out behind next head WY.
// 3. AO Projection: Wave-2 V9 4-pipe overlapped 4-group M=16 ping-pong (PIPE_M||PIPE_FIX||PIPE_V)
//    across all ks=0..7 with L1-cached row scales, fused 1-pass Cast+rowMul+check, and
//    async double-buffered MTE3 FP32 write-out + zero-alias aoTo248 + w3Trunk support.
#include "pf70_common_isa.h"
using namespace pf70isa;
namespace {
constexpr U RawO = 128 * MiB, Scratch = 192 * MiB, A8 = 232 * MiB, Planes = 248 * MiB, Meta = 344 * MiB;
constexpr U Gated = RawO, Z = Planes + 32 * 4096 * 512;
static_assert(RawO + 64 * MiB == Scratch && Planes + 64 * MiB == Z && Z + 32 * MiB == Meta);
constexpr U Scales = Meta + 32 * KiB, BA = Meta + 64 * KiB, Injection = Meta + 1088 * KiB;
constexpr U Status = Meta + 6048 * KiB, RowMaxOut = Meta + 6064 * KiB;
constexpr U GdnDbOut = Meta + 6084 * KiB, GdnDbIn = Meta + 6088 * KiB;
constexpr U W4Chunk = 135168u;
constexpr uint64_t W4ExpStride = 1622016ULL, W3ExpStride = 1277952ULL;

// L1 SRAM Map [0..484 KiB) (<= 1008 KiB, ZERO external DRAM intermediate spills!):
constexpr U L1_StateNZ = 0;         // 128 KiB: [p0: S0_NZ(32K),S1_NZ(32K) | p1: S0_NZ,S1_NZ] NORMALIZED FRACTAL_NZ!
constexpr U L1_Q_NZ = 128 * KiB;    // 32 KiB: 2 pairs x 16 KiB FRACTAL_NZ(64,128)
constexpr U L1_K_NZ = 160 * KiB;    // 32 KiB: 2 pairs x 16 KiB FRACTAL_NZ(64,128) (16*K)
constexpr U L1_Slv = 192 * KiB;     // 32 KiB: dual 32x32 block-solve FRACTAL_NZ [B0,-B1,C,T10] (16K used)
constexpr U L1_VLo = 224 * KiB;     // 32 KiB: 2 pairs x 16 KiB FRACTAL_NZ(64,128)
constexpr U L1_VHi = 256 * KiB;     // 32 KiB: 2 pairs x 16 KiB FRACTAL_NZ(64,128)
constexpr U L1_Ring = 288 * KiB;    // 8 KiB: 4 planes x 2 KiB FP16 (1536 B used)
constexpr U L1_FiltH = 296 * KiB;   // 8 KiB: 4 planes x 2 KiB FP16
constexpr U L1_BA = 304 * KiB;      // 16 KiB: precomputed 4-head BA bundle (5,120 B used)
constexpr U L1_QK_NZ = 320 * KiB;   // 16 KiB: [QK0_NZ(8K) | QK1_NZ(8K)] FRACTAL_NZ(64,64)
constexpr U L1_QS_H = 336 * KiB;    // 32 KiB: [QS0_H(16K) | QS1_H(16K)] ND FP16
constexpr U L1_Wt_NZ = 368 * KiB;   // 32 KiB: [Wt0_NZ(16K) | Wt1_NZ(16K)] = FRACTAL_NZ(64,256)
constexpr U L1_R_NZ = 400 * KiB;    // 16 KiB: [R0_NZ(8K) | R1_NZ(8K)] FRACTAL_NZ(64,64)
constexpr U L1_W_NZ = 416 * KiB;    // 16 KiB: FRACTAL_NZ(64,128)
constexpr U L1_StageB = 432 * KiB;  // 32 KiB: [BK_NZ(16K)|BV_NZ(16K)] = FRACTAL_NZ(64,256) / Eff_NZ(16K)
constexpr U L1_RowMax = 464 * KiB;  // 16 KiB: 4096 FP32 row peaks
constexpr U L1_ScState = 480 * KiB; // 1 KiB: 4 x 256 B FP32 Sc_S [p0_h0,p0_h1,p1_h0,p1_h1]
constexpr U L1_NormH = 481 * KiB;   // 256 B: pre-converted FP16 RMSNorm weight
constexpr U L1_Ssm = 482 * KiB;     // 256 B
constexpr U L1_TabH = 483 * KiB;    // 768 B: 3x128 half index tables [j0H, row0H, zH]
constexpr U L1_StageB1 = 488 * KiB; // 32 KiB: h1's [BK1_NZ(16K)|BV1_NZ(16K)] overlapped behind [W0|U0]!
constexpr U L1_PrefRaw = 520 * KiB; // 128 KiB: 4 x 32 KiB async next-chunk raw planes overlapped behind StateUpd!
constexpr U L1_PrefBA = 648 * KiB;  // 16 KiB: async next-chunk BA overlapped behind StateUpd!
constexpr U L1_ScV = 664 * KiB;     // 2 KiB: 4 x 512 B [scF(256B) | invH(256B)] for [VLo_p0,VLo_p1,VHi_p0,VHi_p1]
static_assert(L1_ScV + 2 * KiB <= 1008 * KiB);

// WY UB Map [0..127 KiB = Health):
constexpr U P = 0, V = 32 * KiB, T0 = 64 * KiB, T1 = 80 * KiB, T2 = 96 * KiB, Aux = 112 * KiB;
constexpr U Log = Aux;                // 256 B  \ 1,280 B per-head BA bundle
constexpr U D = Log + 256;            // 256 B   | precomputed ONCE/chunk in prepGroupBA!
constexpr U LastCur = D + 256;        // 256 B   |
constexpr U BetaH = LastCur + 256;    // 128 B   |
constexpr U BDH = BetaH + 128;        // 128 B   |
constexpr U TailH2 = BDH + 128;       // 256 B  / FP32 Tail (converted to doubled H2 behind WS!)
constexpr U Last0 = TailH2 + 256;     // 256 B
constexpr U Last1 = Last0 + 256;      // 256 B
constexpr U Ssm = Last1 + 256;        // 256 B
constexpr U NormUbH = Ssm + 256;      // 256 B (FP16 RMSNorm weight, pulled once/chunk!)
constexpr U RowMaxUb = NormUbH + 256; // 256 B (FP32 chunk rowMax, pulled/pushed once/chunk!)
constexpr U Sc_R0 = RowMaxUb + 256;   // 256 B
constexpr U Sc_R1 = Sc_R0 + 256;      // 256 B
constexpr U Sc_QK0 = Sc_R1 + 256;     // 256 B
constexpr U Sc_QK1 = Sc_QK0 + 256;    // 256 B
constexpr U Sc_W = Sc_QK1 + 256;      // 256 B
constexpr U Sc_U = Sc_W + 256;        // 256 B
constexpr U Sc_S0 = Sc_U + 256;       // 256 B
constexpr U Sc_S1 = Sc_S0 + 256;      // 256 B
constexpr U Sc_Eff = Sc_S1 + 256;     // 256 B
constexpr U Sc_Wt0 = Sc_Eff + 256;    // 256 B
constexpr U Sc_Wt1 = Sc_Wt0 + 256;    // 256 B
constexpr U Sc_M = Sc_Wt1 + 256;      // 256 B
constexpr U Sc_Tmp = Sc_M + 256;      // 256 B
constexpr U EpsSc = Sc_Tmp + 256;     // 256 B (scaled RMSNorm eps)
constexpr U VecH = EpsSc + 256;       // 256 B (doubled uint32_t[64] for DIST_BRC_B32!)
constexpr U ScH = VecH + 256;         // 256 B (doubled scalar halfs for DIST_BRC_B32!)
constexpr U ScInvF = ScH + 256;       // 1024 B (4x64 FP32 scratch / TabH during solvePair64H)
constexpr U RedTmp = ScInvF + 1024;   // 2048 B (BlockReduce / h1 BA bundle during solvePair64H)
constexpr U RedOut = RedTmp + 2048;   // 512 B
static_assert(TailH2 + 256 - Log == 1280u && RedOut + 512 <= Health && Health + 256 <= 128 * KiB);

// Conv Phase UB Map (all disjoint, <= Health):
constexpr U ConvRaw0 = 0;                // [0..34304): 1536 B ring + 32768 B raw
constexpr U ConvRaw1 = 34304u;           // [34304..68608): ping-pong async MTE2 buffer (256B aligned)
constexpr U ConvRed = 68608u;            // [68608..71168): dedicated 2560 B BlockReduceSum (0 copyNz stall!)
constexpr U ConvOut0 = 70 * KiB;         // 16 KiB: 64x128 FP16 Conv+SiLU out
constexpr U ConvSq = 86 * KiB;           // 16 KiB: 64x64 FP32 sq OR pack scratch
constexpr U ConvTmp = 102 * KiB;         // 16 KiB: pack scratch
constexpr U ConvFilt = 118 * KiB;        // 8 KiB: all 4 planes x 2 KiB FP16 filters
constexpr U ConvInvH = 126 * KiB;        // 256 B: band-0 inv-norm / Sc_V0 / L1_Ssm for overlapped prepGroupBA
constexpr U ConvScTmp = ConvInvH + 256u; // 256 B: band-0 scratch
constexpr U ConvInvH1 = ConvInvH + 512u; // 256 B: band-1 Sc_V1 FP32 out (overlaps band-0 push!)
static_assert(ConvRaw0 + 34304u == ConvRaw1 && ConvRaw1 + 34304u == ConvRed && ConvRed + 2560u <= ConvOut0 &&
              ConvOut0 + 16384u == ConvSq && ConvSq + 16384u == ConvTmp && ConvTmp + 16384u == ConvFilt &&
              ConvFilt + 8192u == ConvInvH && ConvInvH1 + 512u <= Health);

using HVec = Reg::RegTensor<half>;
using Halves = __ubuf__ half*;

constexpr Reg::CastTrait Even{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                              RoundMode::UNKNOWN};
constexpr Reg::CastTrait Odd{Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                             RoundMode::UNKNOWN};
constexpr Reg::CastTrait PackF32ToF16{Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                      RoundMode::CAST_RINT};
constexpr Reg::CastTrait PackF32ToF16Odd{Reg::RegLayout::ONE, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                         RoundMode::CAST_RINT};

__simd_callee__ inline void packBrcH2(HVec& out, F& src, Mask& mf, Mask& mh)
{
    HVec odd;
    Reg::Cast<half, float, PackF32ToF16>(out, src, mf);
    Reg::Cast<half, float, PackF32ToF16Odd>(odd, src, mf);
    Reg::Add(out, out, odd, mh);
}

__simd_callee__ inline void ftzExp(F& value, Mask& all)
{
    F limit, z;
    Mask normal;
    Reg::Duplicate(limit, -87.33654475f, all);
    Reg::Duplicate(z, 0.f, all);
    Reg::Compare<float, CMPMODE::GE>(normal, value, limit, all);
    Reg::Exp(value, value, all);
    Reg::Select(value, value, z, normal);
}

__simd_callee__ inline void recF(F& d, F& s, Mask& m)
{
    F one;
    Reg::Duplicate(one, 1.f, m);
    Reg::Div(d, one, s, m);
}

// True 4-way interleaved 128-wide FP16 sigmoid (-x pre-negated, native 11-bit VREC.f16; exp(-large) underflows to 0!)
__simd_callee__ inline void sigNeg4H(HVec& u0, HVec& u1, HVec& u2, HVec& u3, HVec& oneV, half hi, Mask& m)
{
    Reg::Mins(u0, u0, hi, m);
    Reg::Mins(u1, u1, hi, m);
    Reg::Mins(u2, u2, hi, m);
    Reg::Mins(u3, u3, hi, m);
    Reg::Exp(u0, u0, m);
    Reg::Exp(u1, u1, m);
    Reg::Exp(u2, u2, m);
    Reg::Exp(u3, u3, m);
    Reg::Add(u0, u0, oneV, m);
    Reg::Add(u1, u1, oneV, m);
    Reg::Add(u2, u2, oneV, m);
    Reg::Add(u3, u3, oneV, m);
    vrec(u0, u0, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    vrec(u1, u1, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    vrec(u2, u2, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    vrec(u3, u3, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
}

// True 4-way interleaved 128-wide FP16 SiLU for Conv1d (native 11-bit VREC.f16!)
__simd_callee__ inline void silu4H(HVec& d0, HVec& d1, HVec& d2, HVec& d3, HVec& x0, HVec& x1, HVec& x2, HVec& x3,
                                   half hi, half oneH, Mask& m)
{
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
    vrec(d0, d0, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    vrec(d1, d1, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    vrec(d2, d2, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    vrec(d3, d3, m, GetMaskMergeMode<AscendC::Mode::ZEROING>());
    Reg::Mul(d0, x0, d0, m);
    Reg::Mul(d1, x1, d1, m);
    Reg::Mul(d2, x2, d2, m);
    Reg::Mul(d3, x3, d3, m);
}

struct Gdn : Core {
    GM_ADDR work;
    GM_ADDR history;
    GM_ADDR bank;
    GM_ADDR gm;
    GM_ADDR ssm;
    GM_ADDR ao;
    U slot, flags, rowOff, gLo, gHi, aoTo248, w3Trunk, dbLoop, wireHalf, aw4Attn, stripStep;
    U cubeAo;
    int64_t convTicks;

    __aicore__ inline __ubuf__ U* control(GM_ADDR src, U bytes)
    {
        copy_gm_to_ubuf(ptr(126 * KiB), src, 0, 1, bytes / 32, 0, 0);
        edge<HardEvent::MTE2_S>();
        return reinterpret_cast<__ubuf__ U*>(ptr(126 * KiB));
    }

    __aicore__ inline GM_ADDR plane(U p, U m) { return work + Planes + (p * 4096 + m) * 512; }
    __aicore__ inline GM_ADDR output(U view, U hv, U m)
    {
        return work + view + ((hv / 2 * 4096 + m) * 256 + (hv % 2) * 128) * 4;
    }
    __aicore__ inline bool init(GM_ADDR cmd, GM_ADDR weights, GM_ADDR state, GM_ADDR workspace)
    {
        work = workspace;
        bank = weights;
        copy_gm_to_ubuf(ptr(0), cmd, 0, 1, 2, 0, 0);
        edge<HardEvent::MTE2_S>();
        auto args = ub.ReinterpretCast<U>();
        U magic = args.GetValue(0), physical = args.GetValue(3), slots = args.GetValue(4);
        start = args.GetValue(1);
        valid = args.GetValue(2);
        generation = args.GetValue(5);
        nonce = args.GetValue(6);
        U rawFlags = args.GetValue(7);
        flags = rawFlags & 7u;
        aoTo248 = (rawFlags & 8u) != 0u ? 1u : 0u;
        w3Trunk = (rawFlags & 16u) != 0u ? 1u : 0u;
        dbLoop = (rawFlags & 32u) != 0u ? 1u : 0u;
        wireHalf = (rawFlags & 64u) != 0u ? 1u : 0u;
        aw4Attn = (rawFlags & 128u) != 0u ? 1u : 0u;
        cubeAo = rawFlags & 256u;
        rowOff = args.GetValue(8);
        stripStep = dbLoop ? rowOff : 0u;
        if (dbLoop)
            rowOff = 0u;
        U gSpec = args.GetValue(9);
        gLo = (gSpec == 0u) ? 0u : (gSpec & 15u);
        gHi = (gSpec == 0u) ? 8u : ((gSpec >> 4u) & 15u);
        const U minSlots = w3Trunk ? 128u : 192u;
        if (magic != 0x33444650 || physical >= 40 || physical % 4 == 3 || start % 64 || !valid || valid > 4096 ||
            start > 262136u - valid || (slots != 256 && (slots < minSlots || slots > 224)) || !generation || !nonce ||
            (rawFlags & ~511u) != 0u || (cubeAo && !aw4Attn) || flags > 4u || rowOff % 64 || rowOff + valid > 4096 ||
            (wireHalf && !dbLoop && flags != 4u) ||
            (!dbLoop && flags != 1u && flags != 3u && flags != 4u && rowOff != 0u) ||
            (dbLoop && (!stripStep || stripStep % 64 || stripStep > 4096 || (flags != 1u && flags != 3u))) ||
            gLo == gHi || gLo > gHi || gHi > 8u)
            return false;
        layer = physical;
        capacity = slots;
        padded = (valid + 127) & ~127u;
        gm = work + (aoTo248 ? Planes : Scratch);
        history = state + (layer - layer / 4) * 548864 * 4;
        uint64_t expStride = w3Trunk ? W3ExpStride : W4ExpStride;
        uint64_t w4Ch = aw4Attn ? uint64_t(W4Aw4) : uint64_t(W4Chunk);
        ao = bank + uint64_t(capacity) * expStride + 96ULL * w4Ch;
        ssm = ao + 32ULL * w4Ch + 92ULL * 132096ULL + 204800ULL;
        slot = 0;
        convTicks = 0;
        return true;
    }

#include "pf70_gdn_conv.inl"
#include "pf70_gdn_wy_solve.inl"
#include "pf70_gdn_recurrence.inl"
    // Opt in only for GDN; other AO users of Core retain their original VF.
    __aicore__ inline void aw4ApplyChunk4MBiasFast(U acc, U scratch, U w0, U w1, U sums, U sub)
    {
        Core::aw4ApplyChunk4MBiasFast<true>(acc, scratch, w0, w1, sums, sub);
    }
#include "pf70_gdn_ao_proj.inl"

    // K32 correction. Two 2048-row panels keep all sums on chip, so neither
    // the recurrent state nor CPU-visible Gated/doorbell storage is scratch.
    static constexpr U Act0 = 544 * KiB, Act1 = 672 * KiB, RowSc = 800 * KiB;
    static constexpr U Sums = 816 * KiB, Bias = 944 * KiB, Sc = 96 * KiB;
    static_assert(Sums + 32 * 4096 == Bias && Bias + 16384 <= Table);

    // The W4 projection and FP16 product each own a complete MAD/FIX
    // sequence. Neither live events nor L0 aliases cross this call boundary.
    __aicore__ __attribute__((noinline)) void applyAoCorrection(U sums)
    {
        aw4LaunchBias<32>(sums, Bias);
        aw4DrainBias(32768);
        Add(h(0), h(0), h(32768), 16384);
        vectorDone();
    }

    template <bool Next>
    __aicore__ __attribute__((always_inline)) inline void cubeAoTile(U nt, U m, U live, U sums)
    {
        // First pair is already in flight. Retain main-product accumulation
        // order and let the two A8 transfers overlap quads 0..1 and 2..7.
        loadA8Half64Pass(Act1, m / 64, 4);
        SetFlag<HardEvent::MTE2_MTE1>(6);
        aoMadPairB(4096, 0);
        aoSetVFix<0>();
        aoDrainPairA(0);
        aoDequant2M32<true>(0, 0, Sc, Sc + 512);
        aoWaitCb1();
        aoMadPairA(16384, 32768);
        WaitFlag<HardEvent::MTE3_V>(4);
        aoSetVFix<1>();
        aoDrainPairB(32768);
        aoLoadCb0(65536);
        aoDequant2M32<true>(16384, 32768, Sc, Sc + 512);
        aoSetVFix<0>();
        aoMadPairB(20480, 32768);
        aoDrainPairA(32768);
        aoDequant2M32<false>(0, 32768, Sc + 1024, Sc + 1536);
        aoSetVFix<0>();
        aoWaitCb0();
        aoWaitCa();
        aoMadPairA(32768, 0);
        WaitFlag<HardEvent::MTE3_V>(5);
        aoSetVFix<1>();
        aoDrainPairB(65536);
        aoLoadCb1(98304);
        aoLoadCa(0, Act0, 2);
        aoSignalCa();
        aoDequant2M32<false>(16384, 65536, Sc + 1024, Sc + 1536);
        aoSetVFix<1>();
        aoQuadMid<32768>(Sc + 2048, W4Aw4, Act0, 3);
        WaitFlag<HardEvent::MTE2_MTE1>(6);
        if constexpr (Next) {
            edge<HardEvent::MTE1_MTE2>();
            loadA8Half64Pass(Act0, m / 64 + 1, 0);
            SetFlag<HardEvent::MTE2_MTE1>(6);
        }
        aoQuadMid<0>(Sc + 4096, W4Aw4 + 65536, Act1, 0);
        aoQuadMid<32768>(Sc + 6144, 2 * W4Aw4, Act1, 1);
        aoQuadMid<0>(Sc + 8192, 2 * W4Aw4 + 65536, Act1, 2);
        aoQuadMid<32768>(Sc + 10240, 3 * W4Aw4, Act1, 3);
        // Quad 6 retires CA0. Do not prime the next A tile until the K32
        // MAD releases CA0 and CB0 through FIX -> V -> MTE1(7).
        aoMadPairB(4096, 0);
        aoDrainPairA(32768);
        aoDequant2M32<false>(0, 32768, Sc + 12288, Sc + 12800);
        aoSetVFix<0>();
        aoWaitCb1();
        aoMadPairA(16384, 32768);
        aoDrainPairB(65536);
        aoLoadCb0(3 * W4Aw4 + 65536);
        aoDequant2M32<false>(16384, 65536, Sc + 12288, Sc + 12800);
        aoSetVFix<1>();
        aoMadPairB(20480, 32768);
        aoDrainPairA(32768);
        aoDequant2M32<false>(0, 32768, Sc + 13312, Sc + 13824);
        aoSetVFix<0>();
        aoWaitCb0();
        aoWaitCa();
        aoMadPairA(32768, 0);
        aoDrainPairB(65536);
        aoLoadCb1(3 * W4Aw4 + 98304);
        aoDequant2M32<false>(16384, 65536, Sc + 13312, Sc + 13824);
        aoSetVFix<1>();
        aoMadPairB(36864, 0);
        aoDrainPairA(32768);
        aoDequant2M32<false>(0, 32768, Sc + 14336, Sc + 14848);
        aoSetVFix<0>();
        aoWaitCb1();
        aoMadPairA(49152, 32768);
        aoDrainPairB(65536);
        pull(112 * KiB, RowSc + m * 4, 256);
        aoDequant2M32<false>(16384, 65536, Sc + 14336, Sc + 14848);
        aoSetVFix<1>();
        aoMadPairB(53248, 32768);
        aoDrainPairA(32768);
        aoDequant2M32<false>(0, 32768, Sc + 15360, Sc + 15872);
        aoDrainPairB(65536);
        aoDequant2M32<false>(16384, 65536, Sc + 15360, Sc + 15872);
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        if constexpr (Next)
            WaitFlag<HardEvent::MTE2_MTE1>(6);
        applyAoCorrection(sums);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_M>(1);
        if constexpr (Next) {
            aoLoadCa(0, Act0, 0);
            aoLoadCb0(0);
            aoLoadCb1(32768);
            aoLoadCa(32768, Act0, 1);
            aoSignalCa();
            aoWaitCb0();
            aoMadPairA(0, 0);
            edge<HardEvent::MTE1_MTE2>();
        }
        aoCastScaleCheck32(32768, 0, 112 * KiB);
        SetFlag<HardEvent::V_MTE3>(4);
        WaitFlag<HardEvent::V_MTE3>(4);
        copy_ubuf_to_gm(gm + m * 8192 + nt * 1024, ptr(32768), 0, live > 32 ? 32 : live, 32, 0, 224);
        SetFlag<HardEvent::MTE3_V>(4);
        if (live > 32) {
            aoCastScaleCheck32(65536, 16384, 112 * KiB + 128);
            SetFlag<HardEvent::V_MTE3>(5);
            WaitFlag<HardEvent::V_MTE3>(5);
            copy_ubuf_to_gm(gm + (m + 32) * 8192 + nt * 1024, ptr(65536), 0, live - 32, 32, 0, 224);
        }
        SetFlag<HardEvent::MTE3_V>(5);
    }

    // Panelled AW4 overload of the projection, using absolute row offsets.
    __aicore__ __attribute__((noinline)) void project(U begin, U end)
    {
        LoadFbufOnce();
        set_fpc(0ULL);
        ingress(RowSc, work + Scales, 16384);
        for (U first = begin; first < end; first += 2048) {
            const U rem = end - first;
            const U rows = rem > 2048 ? 2048 : rem;
            const U tiles = (rows + 63) / 64;
            for (U h64 = 0; h64 < tiles; ++h64) {
                for (U k = 0; k < 2; ++k) {
                    edge<HardEvent::MTE1_MTE2>();
                    loadA8Half64Pass(Act0, first / 64 + h64, k * 4);
                    edge<HardEvent::MTE2_MTE1>();
                    aw4ComputeGsum2048ToUb(Act0, 0, 65536);
                    aw4PackK16<64>(67584, 65536);
                    push(Sums + h64 * 4096 + k * 2048, 67584, 2048);
                }
            }
            for (U nt = 0; nt < 8; ++nt) {
                ingress(0, ao + nt * 4 * W4Aw4, 4 * W4Aw4);
                aw4PackBiasL1(Bias, 0);
                aw4PackBiasL1(Bias + 8192, 2 * W4Aw4);
                edge<HardEvent::V_MTE1>();
                for (U ch = 0; ch < 4; ++ch)
                    copy_cbuf_to_ubuf(ptr(Sc + ch * 4096), cache(ch * W4Aw4 + 131072), 0, 1, 128, 0, 0);
                edge<HardEvent::MTE1_V>();
                edge<HardEvent::MTE1_MTE2>();
                loadA8Half64Pass(Act0, first / 64, 0);
                edge<HardEvent::MTE2_MTE1>();
                aoLoadCa(0, Act0, 0);
                aoLoadCb0(0);
                aoLoadCb1(32768);
                aoLoadCa(32768, Act0, 1);
                aoSignalCa();
                SetFlag<HardEvent::FIX_M>(0);
                SetFlag<HardEvent::FIX_M>(1);
                SetFlag<HardEvent::MTE3_V>(4);
                SetFlag<HardEvent::MTE3_V>(5);
                aoWaitCb0();
                aoMadPairA(0, 0);
                const U last = tiles - 1;
                for (U h64 = 0; h64 < last; ++h64)
                    cubeAoTile<true>(nt, first + h64 * 64, 64, Sums + h64 * 4096);
                cubeAoTile<false>(nt, first + last * 64, rows - last * 64, Sums + last * 4096);
                WaitFlag<HardEvent::FIX_M>(0);
                WaitFlag<HardEvent::FIX_M>(1);
                WaitFlag<HardEvent::MTE3_V>(4);
                WaitFlag<HardEvent::MTE3_V>(5);
                edge<HardEvent::MTE3_MTE2>();
            }
        }
    }

    __aicore__ inline void projectAo()
    {
        if (cubeAo)
            project(rowOff, rowOff + valid);
        else
            project();
    }

    // Stage P1-D: Persistent 1-call-per-chunk GDN doorbell (4x back-to-back strip recurrence -> AO project!).
    __aicore__ inline bool window(int64_t& wy, int64_t& gate)
    {
        const U origStart = start, origValid = valid, origPad = padded, origFlags = flags;
        const U nStrips = (origValid + stripStep - 1u) / stripStep;
        if (!nStrips || nStrips > 8u)
            return false;
        const U tickBase = 0x5B000000u | ((nonce & 0xFFFFu) << 8u);
        for (U si = 0u; si < nStrips; ++si) {
            rowOff = si * stripStep;
            start = origStart + rowOff;
            const U rem = origValid - rowOff;
            valid = rem < stripStep ? rem : stripStep;
            padded = (valid + 127u) & ~127u;
            flags = 4u;
            recurrence();
            const U stTick = tickBase | (si + 1u);
            Duplicate(ub.ReinterpretCast<U>()[0], stTick, 16);
            vectorDone();
            write(work + GdnDbOut + si * 64u, 0, 64);
            (void)control(work + GdnDbOut + si * 64u, 64u);
        }
        const U wantAo = tickBase | 0x80u;
        wy = GetSystemCycle();
        const uint64_t waitLimit = wy + 4480000ULL; // 700 ms cap (<< 1.0s watchdog, ZERO DCCI!)
        bool ready = false;
        for (U st = 0u; st < 256000000u; st += 64u) {
            auto p = control(work + GdnDbIn, 64u);
            const U got = p[0];
            if (got == wantAo) {
                ready = true;
                break;
            }
            if (got == 0xDEADBEEFu)
                break;
            if (((st >> 6u) & 255u) == 255u && GetSystemCycle() > waitLimit)
                break;
        }
        start = origStart;
        valid = origValid;
        padded = origPad;
        flags = origFlags;
        rowOff = 0u;
        if (!ready)
            return false;
        gate = GetSystemCycle();
        projectAo();
        if ((flags & 2u) == 0u)
            inject();
        return true;
    }

    __aicore__ inline int64_t mark()
    {
        PipeBarrier<PIPE_ALL>();
        return GetSystemCycle();
    }
};
} // namespace

extern "C" __global__ __aicore__ void pf70_gdn_ao(GM_ADDR cmd, GM_ADDR bank, GM_ADDR pd_state_gm, GM_ADDR pf70_work_gm,
                                                  GM_ADDR result, GM_ADDR, GM_ADDR)
{
    LocalTensor<uint8_t> l1(TPosition::A1, 0, 1040384);
    LocalTensor<uint8_t> a(TPosition::A2, 0, 65536);
    LocalTensor<uint8_t> b(TPosition::B2, 0, 65536);
    LocalTensor<uint8_t> c(TPosition::CO1, 0, 131072);
    LocalTensor<uint8_t> ub(TPosition::VECCALC, 0, 131072);
    set_loop3_para(1ULL);
    Gdn op;
    op.ub = ub;
    op.l1 = l1;
    op.a = a;
    op.b = b;
    op.c = c;
    if (op.init(cmd, bank, pd_state_gm, pf70_work_gm)) {
        op.fill(Health, 0, 64);
        const auto start = op.mark();
        int64_t wy = start, gate = start;
        bool ok = true;
        if (op.dbLoop) {
            ok = op.window(wy, gate);
        } else {
            if ((op.flags & 1u) == 0u) {
                op.recurrence();
                wy = op.mark();
                if (op.flags != 4u) {
                    op.gatedA8();
                    gate = op.mark();
                } else {
                    gate = wy;
                }
            }
            if (op.flags != 4u) {
                op.projectAo();
                if ((op.flags & 2u) == 0u)
                    op.inject();
            }
        }
        const auto end = op.mark();
        if (!ok)
            op.fill(Health, 1, 64);
        auto ticks = ub.ReinterpretCast<U>();
        Duplicate(ticks, U(op.convTicks), 8);
        Duplicate(ticks[8], U(wy - start - op.convTicks), 8);
        Duplicate(ticks[16], U(gate - wy), 8);
        Duplicate(ticks[24], U(end - gate), 8);
        vectorDone();
        op.write(pf70_work_gm + Status + 256, 0, 128);
        op.write(result + 256, 0, 128);
        op.complete(result + 384, start, end);
    } else
        op.fill(Health, 1, 64);
    op.write(pf70_work_gm + Status, Health, 256);
    op.write(result, Health, 256);
    PipeBarrier<PIPE_ALL>();
}
