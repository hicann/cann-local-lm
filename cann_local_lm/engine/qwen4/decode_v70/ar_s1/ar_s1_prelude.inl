static constexpr uint32_t DF2_STATE_FLOATS = 1u, DF2_FL_L23_SCORES = 0u, DF2_FL_L23_DOORBELL = 0u;
// Decode v70, TOC-v4 only. Coupled MIX; the host validates the complete command image.
// Only QIDX uses a state-relative weight view. All LM accesses bind bank 40.
#include <stdint.h>
#include "kernel_operator.h"
using namespace AscendC;

static constexpr Reg::CastTrait kF16ToF32Even{
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait kF16ToF32Odd{
    Reg::RegLayout::ONE,  Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait kF32ToF16Even{
    Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr Reg::CastTrait kF32ToF16OddZero{
    Reg::RegLayout::ONE,  Reg::SatMode::NO_SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// Decode-private word offsets in the 864 MiB state arena
static constexpr uint32_t SCR_BASE   = 24903680u;
static constexpr uint32_t SCR_QKVZ   = SCR_BASE + 8192u;   // 12288 floats (48 KB)
static constexpr uint32_t SCR_GHEAD  = SCR_BASE + 32768u;  // 4096 floats (16 KB)
static constexpr uint32_t SCR_BLK    = SCR_BASE + 36864u;  // 2048 floats (8 KB)
static constexpr uint32_t SCR_X      = SCR_BASE + 40960u;  // 2048 floats (8 KB)
static constexpr uint32_t SCR_Y_TMP  = SCR_BASE + 45056u;  // 16384 floats (64 KB)
static constexpr uint32_t SCR_KCUR   = SCR_BASE + 61440u;  // 512 floats  (2 KB)
static constexpr uint32_t SCR_VCUR   = SCR_BASE + 61952u;  // 512 floats  (2 KB)
static constexpr uint32_t SCR_PLE_E  = SCR_BASE + 62464u;  // 2048 floats (8 KB)
static constexpr uint32_t SCR_PLE_K  = SCR_BASE + 64512u;  // 8192 floats (32 KB)
static constexpr uint32_t SCR_PLE_V  = SCR_BASE + 72704u;  // 2048 floats (8 KB)
static constexpr uint32_t SCR_PLE_G  = SCR_BASE + 74752u;  // 8192 floats (32 KB)
static constexpr uint32_t SCR_XN_L1_BYTE  = 827392u;       // 32 KiB L1 slot inside bL1[827392..860159] (above 6x135168=811008)
static constexpr uint32_t SCR_MGU_L1_BYTE = 761856u;       // 36 KiB L1 slot inside bL1[761856..798719] (above 5x151552=757760)
static constexpr uint32_t AW4_GSUM_AUXH_OFF = 5120u;       // 512 halfs (8 tok x 64 halfs) in auxUb[10240..11264), disjoint from auxF[0..2559] & cmdHdr
static constexpr uint32_t X_FROM_L1_MAGIC = 0xFFFFFFFEu;

static constexpr uint64_t QIDX_VIEW_BASE  = 176ULL * 1048576ULL; // 184,549,376 B
static constexpr uint64_t STATE_MAX_FLOATS   = 226492416ULL;        // 864 MiB, FP16 KV in [176,536) MiB

static constexpr uint32_t SCR_B_H            = 26214400u;           // 100.00 MiB: 8 x 8192 = 65,536 floats
static constexpr uint32_t SCR_B_X            = 26349568u;           // 8 x 2048 = 16,384 floats
static constexpr uint32_t SCR_B_QKVZ         = 26365952u;           // 8 x 12288 = 98,304 floats
static constexpr uint32_t SCR_B_KCUR         = 26464256u;           // 8 x 512  = 4,096 floats
static constexpr uint32_t SCR_B_VCUR         = 26468352u;           // 8 x 512  = 4,096 floats
static constexpr uint32_t SCR_B_BA           = 26472448u;           // 8 x 64   = 512 floats
static constexpr uint32_t SCR_B_BLK          = 26472960u;           // 8 x 2048 = 16,384 floats
static constexpr uint32_t SCR_B_MGU          = 26489344u;           // 8 x 9216 = 73,728 floats (8 routed + 1 sh x 1024; also QSA 16 x 4096)
static constexpr uint32_t SCR_B_PLE_E        = 26599936u;           // 8 x 2048 = 16,384 floats
static constexpr uint32_t SCR_B_YOUT         = 26681856u;           // 8 x 3072 = 24,576 floats
static constexpr uint32_t SCR_B_PLE_SNAP     = 26706432u;           // 81,920 floats (320 KB pleHist snapshot after t=0)
static constexpr uint32_t SCR_B_PLE_RPL      = 26788352u;           // 8 x 8192 = 65,536 floats
static constexpr uint32_t SCR_B_CONV_RPL     = 26853888u;           // 30 x 8 x 8192 = 1,966,080 floats (7.50 MiB)
static constexpr uint32_t SCR_B_GDN_SNAP     = 28835840u;           // 110.00 MiB: 30 x 262,144 floats = 30.00 MiB (ping-pong GDN bank!)
static constexpr uint32_t SCR_B_CONV_SNAP    = 36700160u;           // 140.00 MiB: 30 x 24,576 = 737,280 floats (2.8125 MiB)
static constexpr uint32_t SCR_B_GDN_RPL      = 37486592u;           // 143 MiB: K/Q, unscaled FP16 U, FP32 decay
static constexpr uint32_t GDN_LR_STRIDE_F    = 33280u;
static constexpr uint32_t SCR_B_GDN_FULL     = SCR_B_GDN_RPL + 30u * GDN_LR_STRIDE_F;
static_assert(SCR_B_GDN_FULL + 30u * 16384u <= 151u * 262144u, "GDN replay overlaps MoE");
static constexpr uint32_t SCR_B_MOE_META     = 39583744u;           // 151.00 MiB: 256 int32s (CPU MoE kick metadata)
static constexpr uint32_t SCR_B_MOE_CPU      = 39584768u;           // 151.004 MiB: 8 x 2048 FP32 (CPU MoE output)
static constexpr uint32_t SCR_B_MB_TX        = 39601152u;           // 151.07 MiB: 8 int32s
static constexpr uint32_t SCR_B_MB_RX        = 39601184u;           // 151.07 MiB: 8 int32s

static constexpr uint32_t SCR_DF2_TAP        = 39845888u;           // 152.00 MiB: 8 x 5 x 2048 = 81,920 floats (320 KiB)

// Wide RoPE and sparse indexer share the 864 MiB state tensor.
static constexpr uint32_t SCR_ROPE_COS_16K   = 40894464u;
static constexpr uint32_t SCR_ROPE_SIN_16K   = 41484288u;
static constexpr uint32_t SCR_B_KIDLV_TX     = 42205184u; // 161 MiB, distinct from legacy mailbox
static constexpr uint32_t SCR_B_KIDLV_RX     = 42207232u;
static_assert(SCR_ROPE_SIN_16K + 18432u * 32u <= SCR_B_KIDLV_TX &&
              SCR_B_KIDLV_TX + 2048u <= SCR_B_KIDLV_RX && SCR_B_KIDLV_RX + 2048u <= 162u * 262144u,
              "RoPE / Ki-DLV overlap");
static constexpr uint32_t SPARSE_IDX_B41_OFF  = 620u * 1048576u;    // banks[41] begins at 176 MiB
static constexpr uint32_t SPARSE_IDX_STRIDE   = 1586176u;           // 12 x 132,096 B (W8_G256) + 512 B q_ln + 512 B k_ln
static constexpr uint32_t SPARSE_KRAW_F32_OFF = 812u * 262144u;
static constexpr uint32_t SPARSE_KBLK_F32_OFF = 813u * 262144u;
static_assert(SPARSE_KBLK_F32_OFF + 10u * 4608u * 64u <= STATE_MAX_FLOATS, "block cache overflow");

static constexpr uint64_t BANK_SPAN  = 700000000ULL;

// Vector bodies shared by scalar and batched projection pipelines.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
// Fused S=1 SymW4_B128 span drain directly into deinterleaved FP32 acc (100% bit-exact with FP16 4-grp + FP32 span sum).
// Stage 0: init acc; Stage 1: acc += span; Stage 2: acc += span, scale, interleave -> out;
// Stage 3: acc += span, inline exact ArgMax -> bestBuf[0]=bestVal, bestBuf[8]=bestTok (LM Head single-pass!).
template <uint32_t Stage>
__simd_vf__ inline void VfDrainSym4_S1(__ubuf__ half* pb, __ubuf__ half* sb, __ubuf__ float* acc,
                                       __ubuf__ float* out, float scalarArg) {
    uint32_t c128 = 128u, c64 = 64u, c1 = 1u;
    Reg::MaskReg mh = Reg::UpdateMask<half>(c128);
    Reg::MaskReg mf = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> a0, a1, p0, p1, s0, s1;
    Reg::RegTensor<float> e0, o0, e1, o1, f0, f1;
    Reg::LoadAlign(p0, pb);          Reg::LoadAlign(s0, sb);          Reg::Mul(a0, p0, s0, mh);
    Reg::LoadAlign(p1, pb + 128u);   Reg::LoadAlign(s1, sb + 128u);   Reg::Mul(a1, p1, s1, mh);
    #pragma nounroll
    for (uint16_t r = 1u; r < 4u; ++r) {
        uint32_t off = static_cast<uint32_t>(r) * 256u;
        Reg::LoadAlign(p0, pb + off);        Reg::LoadAlign(s0, sb + off);        Reg::Mula(a0, p0, s0, mh);
        Reg::LoadAlign(p1, pb + off + 128u); Reg::LoadAlign(s1, sb + off + 128u); Reg::Mula(a1, p1, s1, mh);
    }
    Reg::Cast<float, half, kF16ToF32Even>(e0, a0, mh);
    Reg::Cast<float, half, kF16ToF32Odd> (o0, a0, mh);
    Reg::Cast<float, half, kF16ToF32Even>(e1, a1, mh);
    Reg::Cast<float, half, kF16ToF32Odd> (o1, a1, mh);
    if constexpr (Stage != 0u) {
        Reg::LoadAlign(f0, acc);        Reg::Add(e0, f0, e0, mf);
        Reg::LoadAlign(f1, acc + 64u);  Reg::Add(o0, f1, o0, mf);
        Reg::LoadAlign(f0, acc + 128u); Reg::Add(e1, f0, e1, mf);
        Reg::LoadAlign(f1, acc + 192u); Reg::Add(o1, f1, o1, mf);
    }
    if constexpr (Stage == 2u) {
        Reg::Muls(e0, e0, scalarArg, mf); Reg::Muls(o0, o0, scalarArg, mf);
        Reg::Muls(e1, e1, scalarArg, mf); Reg::Muls(o1, o1, scalarArg, mf);
        Reg::Interleave(f0, f1, e0, o0);
        Reg::StoreAlign(out,        f0, mf); Reg::StoreAlign(out + 64u,  f1, mf);
        Reg::Interleave(f0, f1, e1, o1);
        Reg::StoreAlign(out + 128u, f0, mf); Reg::StoreAlign(out + 192u, f1, mf);
    } else if constexpr (Stage == 3u) {
        // Inline exact LM Head ArgMax (scalarArg = float(nt * 256u), out = bestBuf[0..15])
        Reg::MaskReg m1 = Reg::UpdateMask<float>(c1);
        Reg::RegTensor<float> l, r, pk, id, sent, curV, curT;
        Reg::MaskReg eq, gt;
        Reg::Duplicate(sent, 1e12f, mf);
        Reg::Max(l, e0, o0, mf); Reg::Max(r, e1, o1, mf); Reg::Max(l, l, r, mf);
        Reg::Reduce<Reg::ReduceType::MAX>(pk, l, mf);
        Reg::LoadAlign(curV, out);
        Reg::Compare<float, CMPMODE::GT>(gt, pk, curV, m1);
        Reg::Duplicate(r, pk, mf);
        Reg::Arange<float>(id, 0.0f);
        Reg::Muls(id, id, 2.0f, mf);
        Reg::Adds(id, id, scalarArg + 129.0f, mf);
        Reg::Compare<float, CMPMODE::EQ>(eq, o1, r, mf); Reg::Select(l, id, sent, eq);
        Reg::Adds(id, id, -1.0f, mf);
        Reg::Compare<float, CMPMODE::EQ>(eq, e1, r, mf); Reg::Select(l, id, l, eq);
        Reg::Adds(id, id, -127.0f, mf);
        Reg::Compare<float, CMPMODE::EQ>(eq, o0, r, mf); Reg::Select(l, id, l, eq);
        Reg::Adds(id, id, -1.0f, mf);
        Reg::Compare<float, CMPMODE::EQ>(eq, e0, r, mf); Reg::Select(l, id, l, eq);
        Reg::Reduce<Reg::ReduceType::MIN>(r, l, mf);
        Reg::LoadAlign(curT, out + 8u);
        Reg::Select(curV, pk, curV, gt);
        Reg::Select(curT, r,  curT, gt);
        Reg::StoreAlign(out,      curV, m1);
        Reg::StoreAlign(out + 8u, curT, m1);
    } else {
        Reg::StoreAlign(acc,        e0, mf); Reg::StoreAlign(acc + 64u,  o0, mf);
        Reg::StoreAlign(acc + 128u, e1, mf); Reg::StoreAlign(acc + 192u, o1, mf);
    }
}

// Fused S=1 AW4_B128 span drain directly into deinterleaved FP32 acc (100% bit-exact!).
// Stage 0: init acc; Stage 1: acc += span; Stage 2: acc += span, scale & interleave -> out!
// Only 4 pointer args + 1 float (5 total) -> ZERO VF parameter-buffer spill!
template <uint32_t Stage>
__simd_vf__ inline void VfDrainAW4_S1_F32(__ubuf__ half* pb, __ubuf__ half* sb, __ubuf__ half* gs,
                                          __ubuf__ float* acc, __ubuf__ float* out, float scale) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg mh = Reg::UpdateMask<half>(c128);
    Reg::MaskReg mf = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> a0, a1, p0, p1, s0, s1;
    Reg::RegTensor<float> e0, o0, e1, o1, f0, f1;
    half gs0 = gs[0];
    Reg::LoadAlign(p0, pb);          Reg::LoadAlign(s0, sb);          Reg::Mul(a0, p0, s0, mh);
    Reg::LoadAlign(p1, pb + 128u);   Reg::LoadAlign(s1, sb + 128u);   Reg::Mul(a1, p1, s1, mh);
    Reg::LoadAlign(s0, sb + 1024u);  Reg::Axpy(a0, s0, gs0, mh);
    Reg::LoadAlign(s1, sb + 1152u);  Reg::Axpy(a1, s1, gs0, mh);
    #pragma nounroll
    for (uint16_t r = 1u; r < 4u; ++r) {
        uint32_t off = static_cast<uint32_t>(r) * 256u;
        half gsr = gs[r];
        Reg::LoadAlign(p0, pb + off);          Reg::LoadAlign(s0, sb + off);          Reg::Mula(a0, p0, s0, mh);
        Reg::LoadAlign(p1, pb + off + 128u);   Reg::LoadAlign(s1, sb + off + 128u);   Reg::Mula(a1, p1, s1, mh);
        Reg::LoadAlign(s0, sb + 1024u + off);  Reg::Axpy(a0, s0, gsr, mh);
        Reg::LoadAlign(s1, sb + 1152u + off);  Reg::Axpy(a1, s1, gsr, mh);
    }
    Reg::Cast<float, half, kF16ToF32Even>(e0, a0, mh);
    Reg::Cast<float, half, kF16ToF32Odd> (o0, a0, mh);
    Reg::Cast<float, half, kF16ToF32Even>(e1, a1, mh);
    Reg::Cast<float, half, kF16ToF32Odd> (o1, a1, mh);
    if constexpr (Stage != 0u) {
        Reg::LoadAlign(f0, acc);        Reg::Add(e0, f0, e0, mf);
        Reg::LoadAlign(f1, acc + 64u);  Reg::Add(o0, f1, o0, mf);
        Reg::LoadAlign(f0, acc + 128u); Reg::Add(e1, f0, e1, mf);
        Reg::LoadAlign(f1, acc + 192u); Reg::Add(o1, f1, o1, mf);
    }
    if constexpr (Stage == 2u) {
        Reg::Muls(e0, e0, scale, mf); Reg::Muls(o0, o0, scale, mf);
        Reg::Muls(e1, e1, scale, mf); Reg::Muls(o1, o1, scale, mf);
        Reg::Interleave(f0, f1, e0, o0);
        Reg::StoreAlign(out,        f0, mf); Reg::StoreAlign(out + 64u,  f1, mf);
        Reg::Interleave(f0, f1, e1, o1);
        Reg::StoreAlign(out + 128u, f0, mf); Reg::StoreAlign(out + 192u, f1, mf);
    } else {
        Reg::StoreAlign(acc,        e0, mf); Reg::StoreAlign(acc + 64u,  o0, mf);
        Reg::StoreAlign(acc + 128u, e1, mf); Reg::StoreAlign(acc + 192u, o1, mf);
    }
}

// Fused S=1 W8_G256 burst drain directly from FP16 (partialH, smH) -> FP32 acc!
// Stage 0: init deinterleaved FP32 acc; Stage 1: acc += pb*sb;
// Stage 2: acc += pb*sb, scale & interleave -> out; Stage 3: (pb*sb)*scale & interleave -> out (1-burst tile).
template <uint32_t Stage>
__simd_vf__ inline void VfDrainW8_S1(__ubuf__ half* pb, __ubuf__ half* sb, __ubuf__ float* acc,
                                     __ubuf__ float* out, float scale) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg mh = Reg::UpdateMask<half>(c128);
    Reg::MaskReg mf = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> ph0, ph1, sh0, sh1;
    Reg::RegTensor<float> e0, o0, e1, o1, s0e, s0o, s1e, s1o, f0, f1;
    Reg::LoadAlign(ph0, pb);        Reg::LoadAlign(sh0, sb);
    Reg::LoadAlign(ph1, pb + 128u); Reg::LoadAlign(sh1, sb + 128u);
    Reg::Cast<float, half, kF16ToF32Even>(e0,  ph0, mh); Reg::Cast<float, half, kF16ToF32Even>(s0e, sh0, mh);
    Reg::Cast<float, half, kF16ToF32Odd> (o0,  ph0, mh); Reg::Cast<float, half, kF16ToF32Odd> (s0o, sh0, mh);
    Reg::Cast<float, half, kF16ToF32Even>(e1,  ph1, mh); Reg::Cast<float, half, kF16ToF32Even>(s1e, sh1, mh);
    Reg::Cast<float, half, kF16ToF32Odd> (o1,  ph1, mh); Reg::Cast<float, half, kF16ToF32Odd> (s1o, sh1, mh);
    if constexpr (Stage == 0u || Stage == 3u) {
        Reg::Mul(e0, e0, s0e, mf); Reg::Mul(o0, o0, s0o, mf);
        Reg::Mul(e1, e1, s1e, mf); Reg::Mul(o1, o1, s1o, mf);
    } else {
        Reg::LoadAlign(f0, acc);        Reg::Mula(f0, e0, s0e, mf); e0 = f0;
        Reg::LoadAlign(f1, acc + 64u);  Reg::Mula(f1, o0, s0o, mf); o0 = f1;
        Reg::LoadAlign(f0, acc + 128u); Reg::Mula(f0, e1, s1e, mf); e1 = f0;
        Reg::LoadAlign(f1, acc + 192u); Reg::Mula(f1, o1, s1o, mf); o1 = f1;
    }
    if constexpr (Stage == 2u || Stage == 3u) {
        Reg::Muls(e0, e0, scale, mf); Reg::Muls(o0, o0, scale, mf);
        Reg::Muls(e1, e1, scale, mf); Reg::Muls(o1, o1, scale, mf);
        Reg::Interleave(f0, f1, e0, o0);
        Reg::StoreAlign(out,        f0, mf); Reg::StoreAlign(out + 64u,  f1, mf);
        Reg::Interleave(f0, f1, e1, o1);
        Reg::StoreAlign(out + 128u, f0, mf); Reg::StoreAlign(out + 192u, f1, mf);
    } else {
        Reg::StoreAlign(acc,        e0, mf); Reg::StoreAlign(acc + 64u,  o0, mf);
        Reg::StoreAlign(acc + 128u, e1, mf); Reg::StoreAlign(acc + 192u, o1, mf);
    }
}

// Direct F16->F32 W8_G256 single-burst scale+mul+interleave into interleaved dst (used by HcMix up).
__simd_vf__ inline void VfW8BurstScale_S1(__ubuf__ half* pb, __ubuf__ half* sb, __ubuf__ float* out, float scale) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg mh = Reg::UpdateMask<half>(c128);
    Reg::MaskReg mf = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> ph0, ph1, sh0, sh1;
    Reg::RegTensor<float> e0, o0, e1, o1, s0e, s0o, s1e, s1o, f0, f1;
    Reg::LoadAlign(ph0, pb);        Reg::LoadAlign(sh0, sb);
    Reg::LoadAlign(ph1, pb + 128u); Reg::LoadAlign(sh1, sb + 128u);
    Reg::Cast<float, half, kF16ToF32Even>(e0,  ph0, mh); Reg::Cast<float, half, kF16ToF32Even>(s0e, sh0, mh);
    Reg::Cast<float, half, kF16ToF32Odd> (o0,  ph0, mh); Reg::Cast<float, half, kF16ToF32Odd> (s0o, sh0, mh);
    Reg::Cast<float, half, kF16ToF32Even>(e1,  ph1, mh); Reg::Cast<float, half, kF16ToF32Even>(s1e, sh1, mh);
    Reg::Cast<float, half, kF16ToF32Odd> (o1,  ph1, mh); Reg::Cast<float, half, kF16ToF32Odd> (s1o, sh1, mh);
    Reg::Mul(e0, e0, s0e, mf); Reg::Muls(e0, e0, scale, mf);
    Reg::Mul(o0, o0, s0o, mf); Reg::Muls(o0, o0, scale, mf);
    Reg::Interleave(f0, f1, e0, o0);
    Reg::StoreAlign(out, f0, mf); Reg::StoreAlign(out + 64u, f1, mf);
    Reg::Mul(e1, e1, s1e, mf); Reg::Muls(e1, e1, scale, mf);
    Reg::Mul(o1, o1, s1o, mf); Reg::Muls(o1, o1, scale, mf);
    Reg::Interleave(f0, f1, e1, o1);
    Reg::StoreAlign(out + 128u, f0, mf); Reg::StoreAlign(out + 192u, f1, mf);
}


__simd_vf__ inline void VfDrainSym4(__ubuf__ half* _pb, __ubuf__ half* _sb) {
    uint32_t cnt16 = 128u; Reg::MaskReg m16 = Reg::UpdateMask<half>(cnt16);
    Reg::RegTensor<half> a0, a1, p0, p1, s0, s1;
    Reg::LoadAlign(p0, _pb);        Reg::LoadAlign(s0, _sb);        Reg::Mul(a0, p0, s0, m16);
    Reg::LoadAlign(p1, _pb + 128u); Reg::LoadAlign(s1, _sb + 128u); Reg::Mul(a1, p1, s1, m16);
    #pragma nounroll
    for (uint16_t r = 1; r < 4; ++r) {
        uint32_t off = static_cast<uint32_t>(r) * 256u;
        Reg::LoadAlign(p0, _pb + off);        Reg::LoadAlign(s0, _sb + off);        Reg::Mula(a0, p0, s0, m16);
        Reg::LoadAlign(p1, _pb + off + 128u); Reg::LoadAlign(s1, _sb + off + 128u); Reg::Mula(a1, p1, s1, m16);
    }
    Reg::StoreAlign(_pb, a0, m16); Reg::StoreAlign(_pb + 128u, a1, m16);
}

// Compute per-G128 group sums of x_scaled (x_f32 / xScale, |sum| <= 128*127 = 16256 < 65504)
// and store 64 halfs (128 B aligned, lanes [0..nGrps-1] populated, rest zero) into gsumH.
__simd_vf__ inline void VfGrpSum128ToF16(__ubuf__ float* xF, __ubuf__ half* gsumH, uint32_t nGrps) {
    uint32_t c64 = 64u;
    Reg::MaskReg m64 = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<float> laneId, gVec, pack, v0, v1, sm, smAll;
    Reg::RegTensor<half>  ph;
    Reg::MaskReg mLane;
    Reg::Arange<float>(laneId, 0.0f);
    Reg::Duplicate(pack, 0.0f, m64);
    Reg::Duplicate(gVec, 0.0f, m64);
    #pragma nounroll
    for (uint32_t g = 0u; g < nGrps; ++g) {
        Reg::LoadAlign(v0, xF + g * 128u);
        Reg::LoadAlign(v1, xF + g * 128u + 64u);
        Reg::Add(v0, v0, v1, m64);
        Reg::Reduce<Reg::ReduceType::SUM>(sm, v0, m64);
        Reg::Duplicate(smAll, sm, m64);
        Reg::Compare<float, CMPMODE::EQ>(mLane, laneId, gVec, m64);
        Reg::Select(pack, smAll, pack, mLane);
        Reg::Adds(gVec, gVec, 1.0f, m64);
    }
    Reg::Cast<half, float, kF32ToF16Even>(ph, pack, m64);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(gsumH, ph, m64);
}

// Canonical AW4_B128 (fmt=9, 139,264 B/ch) S=1 span drain:
//   _sb[0..1023]    = FP16 S (scale * 512.0), _sb[1024..2047] = FP16 M (1.0 * m_eff)
//   _gs[0..3]       = FP16 sum(x / xScale) for the 4 G128 groups of this span
__simd_vf__ inline void VfDrainAW4_S1(__ubuf__ half* _pb, __ubuf__ half* _sb, __ubuf__ half* _gs) {
    uint32_t cnt16 = 128u; Reg::MaskReg m16 = Reg::UpdateMask<half>(cnt16);
    Reg::RegTensor<half> a0, a1, p0, p1, s0, s1;
    half gs0 = _gs[0];
    Reg::LoadAlign(p0, _pb);          Reg::LoadAlign(s0, _sb);          Reg::Mul(a0, p0, s0, m16);
    Reg::LoadAlign(p1, _pb + 128u);   Reg::LoadAlign(s1, _sb + 128u);   Reg::Mul(a1, p1, s1, m16);
    Reg::LoadAlign(s0, _sb + 1024u);  Reg::Axpy(a0, s0, gs0, m16);
    Reg::LoadAlign(s1, _sb + 1152u);  Reg::Axpy(a1, s1, gs0, m16);
    #pragma nounroll
    for (uint16_t r = 1; r < 4; ++r) {
        uint32_t off = static_cast<uint32_t>(r) * 256u;
        half gs = _gs[r];
        Reg::LoadAlign(p0, _pb + off);          Reg::LoadAlign(s0, _sb + off);          Reg::Mula(a0, p0, s0, m16);
        Reg::LoadAlign(p1, _pb + off + 128u);   Reg::LoadAlign(s1, _sb + off + 128u);   Reg::Mula(a1, p1, s1, m16);
        Reg::LoadAlign(s0, _sb + 1024u + off);  Reg::Axpy(a0, s0, gs, m16);
        Reg::LoadAlign(s1, _sb + 1152u + off);  Reg::Axpy(a1, s1, gs, m16);
    }
    Reg::StoreAlign(_pb, a0, m16); Reg::StoreAlign(_pb + 128u, a1, m16);
}

// Canonical AW4_B128 S=1..4 span drain (token t group sum at _gsBase[t*64 + r]).
__simd_vf__ inline void VfDrainAW4_Rows(__ubuf__ half* _pb, __ubuf__ half* _sb, __ubuf__ half* _gsBase, uint32_t _nTok) {
    uint32_t cnt16 = 128u; Reg::MaskReg m16 = Reg::UpdateMask<half>(cnt16);
    Reg::RegTensor<half> a0, a1, p0, p1, s0, s1;
    #pragma nounroll
    for (uint32_t _t = 0; _t < _nTok; ++_t) {
        uint32_t _tb = _t * 1024u;
        uint32_t _gb = _t * 64u;
        half gs0 = _gsBase[_gb];
        Reg::LoadAlign(p0, _pb + _tb);          Reg::LoadAlign(s0, _sb);          Reg::Mul(a0, p0, s0, m16);
        Reg::LoadAlign(p1, _pb + _tb + 128u);   Reg::LoadAlign(s1, _sb + 128u);   Reg::Mul(a1, p1, s1, m16);
        Reg::LoadAlign(s0, _sb + 1024u);        Reg::Axpy(a0, s0, gs0, m16);
        Reg::LoadAlign(s1, _sb + 1152u);        Reg::Axpy(a1, s1, gs0, m16);
        #pragma nounroll
        for (uint16_t r = 1; r < 4; ++r) {
            uint32_t ro = static_cast<uint32_t>(r) * 256u;
            half gs = _gsBase[_gb + r];
            Reg::LoadAlign(p0, _pb + _tb + ro);          Reg::LoadAlign(s0, _sb + ro);          Reg::Mula(a0, p0, s0, m16);
            Reg::LoadAlign(p1, _pb + _tb + ro + 128u);   Reg::LoadAlign(s1, _sb + ro + 128u);   Reg::Mula(a1, p1, s1, m16);
            Reg::LoadAlign(s0, _sb + 1024u + ro);        Reg::Axpy(a0, s0, gs, m16);
            Reg::LoadAlign(s1, _sb + 1152u + ro);        Reg::Axpy(a1, s1, gs, m16);
        }
        Reg::StoreAlign(_pb + _t * 256u, a0, m16); Reg::StoreAlign(_pb + _t * 256u + 128u, a1, m16);
    }
}

// Paired S=5..8 AW4_B128 span drain (Stage 0=init aux, Stage 1=acc aux).
// Only 4 VF args (pb, sb, gsBase, aux) + hoisted s00..s13 + #pragma nounroll over r=0..3 for M:
// keeps PUSH_PB strictly within 4 slots -> ZERO VF parameter-buffer spill / ZERO WAIT_FLAGI.V.S!
template <uint32_t Stage>
__simd_vf__ inline void VfPairedAW4Logits(__ubuf__ half* pb, __ubuf__ half* sb, __ubuf__ half* gsBase,
                                          __ubuf__ float* aux) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg mh = Reg::UpdateMask<half>(c128), mf = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> s00, s01, s02, s03, s10, s11, s12, s13, a0, a1, p0, p1;
    Reg::RegTensor<float> e0, o0, e1, o1, f0, f1;
    Reg::LoadAlign(s00, sb);        Reg::LoadAlign(s10, sb + 128u);
    Reg::LoadAlign(s01, sb + 256u); Reg::LoadAlign(s11, sb + 384u);
    Reg::LoadAlign(s02, sb + 512u); Reg::LoadAlign(s12, sb + 640u);
    Reg::LoadAlign(s03, sb + 768u); Reg::LoadAlign(s13, sb + 896u);
    #pragma nounroll
    for (uint16_t t = 0; t < 8; ++t) {
        uint32_t i  = static_cast<uint32_t>(t) * 512u;
        uint32_t o  = static_cast<uint32_t>(t) * 256u;
        uint32_t gb = static_cast<uint32_t>(t) * 64u;
        Reg::LoadAlign(p0, pb + i);         Reg::Mul(a0, p0, s00, mh);
        Reg::LoadAlign(p1, pb + i + 128u);  Reg::Mul(a1, p1, s10, mh);
        Reg::LoadAlign(p0, pb + i + 256u);  Reg::Mula(a0, p0, s01, mh);
        Reg::LoadAlign(p1, pb + i + 384u);  Reg::Mula(a1, p1, s11, mh);
        Reg::LoadAlign(p0, pb + i + 4096u); Reg::Mula(a0, p0, s02, mh);
        Reg::LoadAlign(p1, pb + i + 4224u); Reg::Mula(a1, p1, s12, mh);
        Reg::LoadAlign(p0, pb + i + 4352u); Reg::Mula(a0, p0, s03, mh);
        Reg::LoadAlign(p1, pb + i + 4480u); Reg::Mula(a1, p1, s13, mh);
        #pragma nounroll
        for (uint16_t r = 0; r < 4; ++r) {
            uint32_t mo = 1024u + static_cast<uint32_t>(r) * 256u;
            half gs = gsBase[gb + r];
            Reg::LoadAlign(p0, sb + mo);        Reg::Axpy(a0, p0, gs, mh);
            Reg::LoadAlign(p1, sb + mo + 128u); Reg::Axpy(a1, p1, gs, mh);
        }
        Reg::Cast<float, half, kF16ToF32Even>(e0, a0, mh); Reg::Cast<float, half, kF16ToF32Odd>(o0, a0, mh);
        Reg::Cast<float, half, kF16ToF32Even>(e1, a1, mh); Reg::Cast<float, half, kF16ToF32Odd>(o1, a1, mh);
        if constexpr (Stage != 0u) {
            Reg::LoadAlign(f0, aux + o);        Reg::Add(e0, f0, e0, mf);
            Reg::LoadAlign(f1, aux + o + 64u);  Reg::Add(o0, f1, o0, mf);
            Reg::LoadAlign(f0, aux + o + 128u); Reg::Add(e1, f0, e1, mf);
            Reg::LoadAlign(f1, aux + o + 192u); Reg::Add(o1, f1, o1, mf);
        }
        Reg::StoreAlign(aux + o, e0, mf);        Reg::StoreAlign(aux + o + 64u, o0, mf);
        Reg::StoreAlign(aux + o + 128u, e1, mf); Reg::StoreAlign(aux + o + 192u, o1, mf);
    }
}

__simd_vf__ inline void VfScaleInterleave8(__ubuf__ float* aux, __ubuf__ float* scales, __ubuf__ float* out) {
    uint32_t c64 = 64u;
    Reg::MaskReg mf = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<float> e0, o0, e1, o1, f0, f1, xs;
    #pragma nounroll
    for (uint16_t t = 0; t < 8; ++t) {
        uint32_t o = static_cast<uint32_t>(t) * 256u;
        Reg::LoadAlign(xs, scales + static_cast<uint32_t>(t) * 64u);
        Reg::LoadAlign(e0, aux + o);        Reg::Mul(e0, e0, xs, mf);
        Reg::LoadAlign(o0, aux + o + 64u);  Reg::Mul(o0, o0, xs, mf);
        Reg::LoadAlign(e1, aux + o + 128u); Reg::Mul(e1, e1, xs, mf);
        Reg::LoadAlign(o1, aux + o + 192u); Reg::Mul(o1, o1, xs, mf);
        Reg::Interleave(f0, f1, e0, o0);
        Reg::StoreAlign(out + o, f0, mf);        Reg::StoreAlign(out + o + 64u, f1, mf);
        Reg::Interleave(f0, f1, e1, o1);
        Reg::StoreAlign(out + o + 128u, f0, mf); Reg::StoreAlign(out + o + 192u, f1, mf);
    }
}

// Lossless t00574080 W3_G128_MTAIL on-chip unpack (12,288B W3 + 512B inline S -> 16,384B s4 + 512B S)
// Proven 121 GB/s W3 / 149.2 GB/s s4 256-lane uint8_t 0x77/0x88 2x-unrolled software-pipelined VF!
__simd_vf__ inline void VfUnpackW3_16K_S(__ubuf__ uint8_t* dst16K, __ubuf__ uint8_t* src12K8, __ubuf__ half* dstS) {
    uint32_t c256 = 256u, c128 = 128u;
    Reg::MaskReg m256 = Reg::UpdateMask<uint8_t>(c256);
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::RegTensor<uint8_t> m77, m88, a0, a1, a2, b0, b1, b2, o0, o1, o2, t0, t1, t2;
    Reg::Duplicate(m77, static_cast<uint8_t>(0x77u), m256);
    Reg::Duplicate(m88, static_cast<uint8_t>(0x88u), m256);
    #pragma nounroll
    for (uint16_t p = 0u; p < 8u; ++p) {
        uint32_t so = static_cast<uint32_t>(p) * 1536u;
        uint32_t vo = static_cast<uint32_t>(p) * 2048u;
        Reg::LoadAlign(a0, src12K8 + so);
        Reg::LoadAlign(a1, src12K8 + so + 256u);
        Reg::LoadAlign(a2, src12K8 + so + 512u);

        Reg::And(o0, a0, m77, m256); Reg::LoadAlign(b0, src12K8 + so + 768u);  Reg::StoreAlign(dst16K + vo,        o0, m256); Reg::And(t0, a0, m88, m256); Reg::ShiftRights(t0, t0, static_cast<int16_t>(1), m256);
        Reg::And(o1, a1, m77, m256); Reg::LoadAlign(b1, src12K8 + so + 1024u); Reg::StoreAlign(dst16K + vo + 256u, o1, m256); Reg::And(t1, a1, m88, m256); Reg::ShiftRights(t1, t1, static_cast<int16_t>(2), m256);
        Reg::And(o2, a2, m77, m256); Reg::LoadAlign(b2, src12K8 + so + 1280u); Reg::StoreAlign(dst16K + vo + 512u, o2, m256); Reg::And(t2, a2, m88, m256); Reg::ShiftRights(t2, t2, static_cast<int16_t>(3), m256);
        Reg::Or(t0, t0, t1, m256);   Reg::Or(t0, t0, t2, m256);                Reg::StoreAlign(dst16K + vo + 768u, t0, m256);

        Reg::And(o0, b0, m77, m256); Reg::StoreAlign(dst16K + vo + 1024u, o0, m256); Reg::And(t0, b0, m88, m256); Reg::ShiftRights(t0, t0, static_cast<int16_t>(1), m256);
        Reg::And(o1, b1, m77, m256); Reg::StoreAlign(dst16K + vo + 1280u, o1, m256); Reg::And(t1, b1, m88, m256); Reg::ShiftRights(t1, t1, static_cast<int16_t>(2), m256);
        Reg::And(o2, b2, m77, m256); Reg::StoreAlign(dst16K + vo + 1536u, o2, m256); Reg::And(t2, b2, m88, m256); Reg::ShiftRights(t2, t2, static_cast<int16_t>(3), m256);
        Reg::Or(t0, t0, t1, m256);   Reg::Or(t0, t0, t2, m256);                      Reg::StoreAlign(dst16K + vo + 1792u, t0, m256);
    }
    __ubuf__ half* sPtr = reinterpret_cast<__ubuf__ half*>(src12K8 + 12288u);
    Reg::RegTensor<half> s0, s1;
    Reg::LoadAlign(s0, sPtr); Reg::LoadAlign(s1, sPtr + 128u);
    Reg::StoreAlign(dstS, s0, m128); Reg::StoreAlign(dstS + 128u, s1, m128);
}
// 100% Bit-Exact uint8_t 8 KiB half-quarter W3 unpack (6,144 B W3 -> 8,192 B s4; S copy optional)
template <bool CopyS>
__simd_vf__ inline void VfUnpackW3_8K(__ubuf__ uint8_t* dst8K, __ubuf__ uint8_t* src6K, __ubuf__ half* dstS) {
    uint32_t c256 = 256u, c128 = 128u;
    Reg::MaskReg m256 = Reg::UpdateMask<uint8_t>(c256);
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::RegTensor<uint8_t> m77, m88, a0, a1, a2, b0, b1, b2, o0, o1, o2, t0, t1, t2;
    Reg::Duplicate(m77, static_cast<uint8_t>(0x77u), m256);
    Reg::Duplicate(m88, static_cast<uint8_t>(0x88u), m256);
    #pragma nounroll
    for (uint16_t p = 0u; p < 4u; ++p) {
        uint32_t so = static_cast<uint32_t>(p) * 1536u;
        uint32_t vo = static_cast<uint32_t>(p) * 2048u;
        Reg::LoadAlign(a0, src6K + so);
        Reg::LoadAlign(a1, src6K + so + 256u);
        Reg::LoadAlign(a2, src6K + so + 512u);

        Reg::And(o0, a0, m77, m256); Reg::LoadAlign(b0, src6K + so + 768u);  Reg::StoreAlign(dst8K + vo,        o0, m256); Reg::And(t0, a0, m88, m256); Reg::ShiftRights(t0, t0, static_cast<int16_t>(1), m256);
        Reg::And(o1, a1, m77, m256); Reg::LoadAlign(b1, src6K + so + 1024u); Reg::StoreAlign(dst8K + vo + 256u, o1, m256); Reg::And(t1, a1, m88, m256); Reg::ShiftRights(t1, t1, static_cast<int16_t>(2), m256);
        Reg::And(o2, a2, m77, m256); Reg::LoadAlign(b2, src6K + so + 1280u); Reg::StoreAlign(dst8K + vo + 512u, o2, m256); Reg::And(t2, a2, m88, m256); Reg::ShiftRights(t2, t2, static_cast<int16_t>(3), m256);
        Reg::Or(t0, t0, t1, m256);   Reg::Or(t0, t0, t2, m256);              Reg::StoreAlign(dst8K + vo + 768u, t0, m256);

        Reg::And(o0, b0, m77, m256); Reg::StoreAlign(dst8K + vo + 1024u, o0, m256); Reg::And(t0, b0, m88, m256); Reg::ShiftRights(t0, t0, static_cast<int16_t>(1), m256);
        Reg::And(o1, b1, m77, m256); Reg::StoreAlign(dst8K + vo + 1280u, o1, m256); Reg::And(t1, b1, m88, m256); Reg::ShiftRights(t1, t1, static_cast<int16_t>(2), m256);
        Reg::And(o2, b2, m77, m256); Reg::StoreAlign(dst8K + vo + 1536u, o2, m256); Reg::And(t2, b2, m88, m256); Reg::ShiftRights(t2, t2, static_cast<int16_t>(3), m256);
        Reg::Or(t0, t0, t1, m256);   Reg::Or(t0, t0, t2, m256);                    Reg::StoreAlign(dst8K + vo + 1792u, t0, m256);
    }
    if constexpr (CopyS) {
        __ubuf__ half* sPtr = reinterpret_cast<__ubuf__ half*>(src6K + 6144u);
        Reg::RegTensor<half> s0, s1;
        Reg::LoadAlign(s0, sPtr); Reg::LoadAlign(s1, sPtr + 128u);
        Reg::StoreAlign(dstS, s0, m128); Reg::StoreAlign(dstS + 128u, s1, m128);
    }
}


// Pure-vector scaled group sum (100% bit-exact with ComputeGsum16IntoUb: sum(x[g*128..+127]) * scale -> fp16)
__simd_vf__ inline void VfGrpSum128ToF16Scaled(__ubuf__ float* xF, __ubuf__ half* gsumH, uint32_t nGrps, float scale) {
    uint32_t c64 = 64u;
    Reg::MaskReg m64 = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<float> laneId, gVec, pack, v0, v1, sm, smAll;
    Reg::RegTensor<half>  ph;
    Reg::MaskReg mLane;
    Reg::Arange<float>(laneId, 0.0f);
    Reg::Duplicate(pack, 0.0f, m64);
    Reg::Duplicate(gVec, 0.0f, m64);
    #pragma nounroll
    for (uint32_t g = 0u; g < nGrps; ++g) {
        Reg::LoadAlign(v0, xF + g * 128u);
        Reg::LoadAlign(v1, xF + g * 128u + 64u);
        Reg::Add(v0, v0, v1, m64);
        Reg::Reduce<Reg::ReduceType::SUM>(sm, v0, m64);
        Reg::Duplicate(smAll, sm, m64);
        Reg::Compare<float, CMPMODE::EQ>(mLane, laneId, gVec, m64);
        Reg::Select(pack, smAll, pack, mLane);
        Reg::Adds(gVec, gVec, 1.0f, m64);
    }
    Reg::Muls(pack, pack, scale, m64);
    Reg::Cast<half, float, kF32ToF16Even>(ph, pack, m64);
    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(gsumH, ph, m64);
}
// 100% Bit-Exact S=1 W8_G256 Fused Drain VFs (ZERO Mula rounding drift, ZERO workF UB traffic, 1 PIPE_V barrier!)
// Stage 0: Mul + Muls -> even/odd acc | Stage 1: Mul + Axpy -> even/odd acc | Stage 2: Mul + Axpy + Interleave -> linear acc
template <uint32_t Stage>
__simd_vf__ inline void VfDrainW8_S1_Axpy(__ubuf__ half* pb, __ubuf__ half* sb, __ubuf__ float* acc, float scale) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg mh = Reg::UpdateMask<half>(c128), mf = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> p0, s0, p1, s1;
    Reg::RegTensor<float> pe0, po0, se0, so0, a0, a1, f0, f1;
    Reg::LoadAlign(p0, pb);        Reg::LoadAlign(s0, sb);
    Reg::LoadAlign(p1, pb + 128u); Reg::LoadAlign(s1, sb + 128u);

    Reg::Cast<float, half, kF16ToF32Even>(pe0, p0, mh); Reg::Cast<float, half, kF16ToF32Even>(se0, s0, mh);
    Reg::Cast<float, half, kF16ToF32Odd>(po0, p0, mh);  Reg::Cast<float, half, kF16ToF32Odd>(so0, s0, mh);
    Reg::Mul(pe0, pe0, se0, mf); Reg::Mul(po0, po0, so0, mf);
    if constexpr (Stage == 0u) {
        Reg::Muls(a0, pe0, scale, mf); Reg::Muls(a1, po0, scale, mf);
        Reg::StoreAlign(acc, a0, mf);  Reg::StoreAlign(acc + 64u, a1, mf);
    } else if constexpr (Stage == 1u) {
        Reg::LoadAlign(a0, acc);       Reg::Axpy(a0, pe0, scale, mf); Reg::StoreAlign(acc, a0, mf);
        Reg::LoadAlign(a1, acc + 64u); Reg::Axpy(a1, po0, scale, mf); Reg::StoreAlign(acc + 64u, a1, mf);
    } else {
        Reg::LoadAlign(a0, acc);       Reg::Axpy(a0, pe0, scale, mf);
        Reg::LoadAlign(a1, acc + 64u); Reg::Axpy(a1, po0, scale, mf);
        Reg::Interleave(f0, f1, a0, a1);
        Reg::StoreAlign(acc, f0, mf);  Reg::StoreAlign(acc + 64u, f1, mf);
    }

    Reg::Cast<float, half, kF16ToF32Even>(pe0, p1, mh); Reg::Cast<float, half, kF16ToF32Even>(se0, s1, mh);
    Reg::Cast<float, half, kF16ToF32Odd>(po0, p1, mh);  Reg::Cast<float, half, kF16ToF32Odd>(so0, s1, mh);
    Reg::Mul(pe0, pe0, se0, mf); Reg::Mul(po0, po0, so0, mf);
    if constexpr (Stage == 0u) {
        Reg::Muls(a0, pe0, scale, mf);       Reg::Muls(a1, po0, scale, mf);
        Reg::StoreAlign(acc + 128u, a0, mf); Reg::StoreAlign(acc + 192u, a1, mf);
    } else if constexpr (Stage == 1u) {
        Reg::LoadAlign(a0, acc + 128u); Reg::Axpy(a0, pe0, scale, mf); Reg::StoreAlign(acc + 128u, a0, mf);
        Reg::LoadAlign(a1, acc + 192u); Reg::Axpy(a1, po0, scale, mf); Reg::StoreAlign(acc + 192u, a1, mf);
    } else {
        Reg::LoadAlign(a0, acc + 128u); Reg::Axpy(a0, pe0, scale, mf);
        Reg::LoadAlign(a1, acc + 192u); Reg::Axpy(a1, po0, scale, mf);
        Reg::Interleave(f0, f1, a0, a1);
        Reg::StoreAlign(acc + 128u, f0, mf); Reg::StoreAlign(acc + 192u, f1, mf);
    }
}

// 100% Bit-Exact Router W8 Drain: Stage 0 = Mul, Stage 1 = Mul+Add, Stage 2 = Mul+Add+Muls(scale)+Interleave
template <uint32_t Stage>
__simd_vf__ inline void VfDrainW8_S1_Router(__ubuf__ half* pb, __ubuf__ half* sb, __ubuf__ float* acc, float scale) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg mh = Reg::UpdateMask<half>(c128), mf = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> p0, s0, p1, s1;
    Reg::RegTensor<float> pe0, po0, se0, so0, a0, a1, f0, f1;
    Reg::LoadAlign(p0, pb);        Reg::LoadAlign(s0, sb);
    Reg::LoadAlign(p1, pb + 128u); Reg::LoadAlign(s1, sb + 128u);

    Reg::Cast<float, half, kF16ToF32Even>(pe0, p0, mh); Reg::Cast<float, half, kF16ToF32Even>(se0, s0, mh);
    Reg::Cast<float, half, kF16ToF32Odd>(po0, p0, mh);  Reg::Cast<float, half, kF16ToF32Odd>(so0, s0, mh);
    Reg::Mul(pe0, pe0, se0, mf); Reg::Mul(po0, po0, so0, mf);
    if constexpr (Stage == 0u) {
        Reg::StoreAlign(acc, pe0, mf); Reg::StoreAlign(acc + 64u, po0, mf);
    } else if constexpr (Stage == 1u) {
        Reg::LoadAlign(a0, acc);       Reg::Add(a0, a0, pe0, mf); Reg::StoreAlign(acc, a0, mf);
        Reg::LoadAlign(a1, acc + 64u); Reg::Add(a1, a1, po0, mf); Reg::StoreAlign(acc + 64u, a1, mf);
    } else {
        Reg::LoadAlign(a0, acc);       Reg::Add(a0, a0, pe0, mf); Reg::Muls(a0, a0, scale, mf);
        Reg::LoadAlign(a1, acc + 64u); Reg::Add(a1, a1, po0, mf); Reg::Muls(a1, a1, scale, mf);
        Reg::Interleave(f0, f1, a0, a1);
        Reg::StoreAlign(acc, f0, mf);  Reg::StoreAlign(acc + 64u, f1, mf);
    }

    Reg::Cast<float, half, kF16ToF32Even>(pe0, p1, mh); Reg::Cast<float, half, kF16ToF32Even>(se0, s1, mh);
    Reg::Cast<float, half, kF16ToF32Odd>(po0, p1, mh);  Reg::Cast<float, half, kF16ToF32Odd>(so0, s1, mh);
    Reg::Mul(pe0, pe0, se0, mf); Reg::Mul(po0, po0, so0, mf);
    if constexpr (Stage == 0u) {
        Reg::StoreAlign(acc + 128u, pe0, mf); Reg::StoreAlign(acc + 192u, po0, mf);
    } else if constexpr (Stage == 1u) {
        Reg::LoadAlign(a0, acc + 128u); Reg::Add(a0, a0, pe0, mf); Reg::StoreAlign(acc + 128u, a0, mf);
        Reg::LoadAlign(a1, acc + 192u); Reg::Add(a1, a1, po0, mf); Reg::StoreAlign(acc + 192u, a1, mf);
    } else {
        Reg::LoadAlign(a0, acc + 128u); Reg::Add(a0, a0, pe0, mf); Reg::Muls(a0, a0, scale, mf);
        Reg::LoadAlign(a1, acc + 192u); Reg::Add(a1, a1, po0, mf); Reg::Muls(a1, a1, scale, mf);
        Reg::Interleave(f0, f1, a0, a1);
        Reg::StoreAlign(acc + 128u, f0, mf); Reg::StoreAlign(acc + 192u, f1, mf);
    }
}

// 100% Bit-Exact 1-Burst Scale + Interleave (for HcMix UP)
__simd_vf__ inline void VfDrainW8_S1_Scale(__ubuf__ half* pb, __ubuf__ half* sb, __ubuf__ float* dst, float scale) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg mh = Reg::UpdateMask<half>(c128), mf = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> p0, s0, p1, s1;
    Reg::RegTensor<float> pe0, po0, se0, so0, f0, f1;
    Reg::LoadAlign(p0, pb);        Reg::LoadAlign(s0, sb);
    Reg::LoadAlign(p1, pb + 128u); Reg::LoadAlign(s1, sb + 128u);

    Reg::Cast<float, half, kF16ToF32Even>(pe0, p0, mh); Reg::Cast<float, half, kF16ToF32Even>(se0, s0, mh);
    Reg::Cast<float, half, kF16ToF32Odd>(po0, p0, mh);  Reg::Cast<float, half, kF16ToF32Odd>(so0, s0, mh);
    Reg::Mul(pe0, pe0, se0, mf); Reg::Muls(pe0, pe0, scale, mf);
    Reg::Mul(po0, po0, so0, mf); Reg::Muls(po0, po0, scale, mf);
    Reg::Interleave(f0, f1, pe0, po0);
    Reg::StoreAlign(dst, f0, mf); Reg::StoreAlign(dst + 64u, f1, mf);

    Reg::Cast<float, half, kF16ToF32Even>(pe0, p1, mh); Reg::Cast<float, half, kF16ToF32Even>(se0, s1, mh);
    Reg::Cast<float, half, kF16ToF32Odd>(po0, p1, mh);  Reg::Cast<float, half, kF16ToF32Odd>(so0, s1, mh);
    Reg::Mul(pe0, pe0, se0, mf); Reg::Muls(pe0, pe0, scale, mf);
    Reg::Mul(po0, po0, so0, mf); Reg::Muls(po0, po0, scale, mf);
    Reg::Interleave(f0, f1, pe0, po0);
    Reg::StoreAlign(dst + 128u, f0, mf); Reg::StoreAlign(dst + 192u, f1, mf);
}


__simd_vf__ inline void VfDrainW3_F16_Init(__ubuf__ half* accH, __ubuf__ half* pb, __ubuf__ half* sb, uint32_t nTok) {
    uint32_t c128 = 128u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::RegTensor<half> s0a, s0b, s1a, s1b, s2a, s2b, s3a, s3b, p0, p1, a0, a1;
    Reg::LoadAlign(s0a, sb + 0u);   Reg::LoadAlign(s0b, sb + 128u);
    Reg::LoadAlign(s1a, sb + 256u); Reg::LoadAlign(s1b, sb + 384u);
    Reg::LoadAlign(s2a, sb + 512u); Reg::LoadAlign(s2b, sb + 640u);
    Reg::LoadAlign(s3a, sb + 768u); Reg::LoadAlign(s3b, sb + 896u);
    #pragma nounroll
    for (uint32_t t = 0u; t < nTok; ++t) {
        uint32_t to = t * 1024u, oo = t * 256u;
        Reg::LoadAlign(p0, pb + to);        Reg::Mul(a0, p0, s0a, m128);
        Reg::LoadAlign(p1, pb + to + 128u); Reg::Mul(a1, p1, s0b, m128);
        Reg::LoadAlign(p0, pb + to + 256u); Reg::Mula(a0, p0, s1a, m128);
        Reg::LoadAlign(p1, pb + to + 384u); Reg::Mula(a1, p1, s1b, m128);
        Reg::LoadAlign(p0, pb + to + 512u); Reg::Mula(a0, p0, s2a, m128);
        Reg::LoadAlign(p1, pb + to + 640u); Reg::Mula(a1, p1, s2b, m128);
        Reg::LoadAlign(p0, pb + to + 768u); Reg::Mula(a0, p0, s3a, m128);
        Reg::LoadAlign(p1, pb + to + 896u); Reg::Mula(a1, p1, s3b, m128);
        Reg::StoreAlign(accH + oo, a0, m128); Reg::StoreAlign(accH + oo + 128u, a1, m128);
    }
}

__simd_vf__ inline void VfDrainW3_F16_Acc(__ubuf__ half* accH, __ubuf__ half* pb, __ubuf__ half* sb, uint32_t nTok) {
    uint32_t c128 = 128u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::RegTensor<half> s0a, s0b, s1a, s1b, s2a, s2b, s3a, s3b, p0, p1, a0, a1;
    Reg::LoadAlign(s0a, sb + 0u);   Reg::LoadAlign(s0b, sb + 128u);
    Reg::LoadAlign(s1a, sb + 256u); Reg::LoadAlign(s1b, sb + 384u);
    Reg::LoadAlign(s2a, sb + 512u); Reg::LoadAlign(s2b, sb + 640u);
    Reg::LoadAlign(s3a, sb + 768u); Reg::LoadAlign(s3b, sb + 896u);
    #pragma nounroll
    for (uint32_t t = 0u; t < nTok; ++t) {
        uint32_t to = t * 1024u, oo = t * 256u;
        Reg::LoadAlign(a0, accH + oo);      Reg::LoadAlign(a1, accH + oo + 128u);
        Reg::LoadAlign(p0, pb + to);        Reg::Mula(a0, p0, s0a, m128);
        Reg::LoadAlign(p1, pb + to + 128u); Reg::Mula(a1, p1, s0b, m128);
        Reg::LoadAlign(p0, pb + to + 256u); Reg::Mula(a0, p0, s1a, m128);
        Reg::LoadAlign(p1, pb + to + 384u); Reg::Mula(a1, p1, s1b, m128);
        Reg::LoadAlign(p0, pb + to + 512u); Reg::Mula(a0, p0, s2a, m128);
        Reg::LoadAlign(p1, pb + to + 640u); Reg::Mula(a1, p1, s2b, m128);
        Reg::LoadAlign(p0, pb + to + 768u); Reg::Mula(a0, p0, s3a, m128);
        Reg::LoadAlign(p1, pb + to + 896u); Reg::Mula(a1, p1, s3b, m128);
        Reg::StoreAlign(accH + oo, a0, m128); Reg::StoreAlign(accH + oo + 128u, a1, m128);
    }
}

// Down has room for only one M16 FIX tile. Fold each pair before reusing it;
// the FP16 accumulator crosses the FIX boundary in the original G0,G1,G2,G3 order.
template <bool Init>
__simd_vf__ inline void VfDownK256W3(__ubuf__ half* accH, __ubuf__ half* pb, __ubuf__ half* sb, uint32_t nTok) {
    uint32_t c128 = 128u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::RegTensor<half> s0a, s0b, s1a, s1b, p0, p1, a0, a1;
    Reg::LoadAlign(s0a, sb);        Reg::LoadAlign(s0b, sb + 128u);
    Reg::LoadAlign(s1a, sb + 256u); Reg::LoadAlign(s1b, sb + 384u);
    #pragma nounroll
    for (uint32_t t = 0u; t < nTok; ++t) {
        uint32_t to = t * 512u, oo = t * 256u;
        Reg::LoadAlign(p0, pb + to); Reg::LoadAlign(p1, pb + to + 128u);
        if constexpr (Init) {
            Reg::Mul(a0, p0, s0a, m128); Reg::Mul(a1, p1, s0b, m128);
        } else {
            Reg::LoadAlign(a0, accH + oo); Reg::LoadAlign(a1, accH + oo + 128u);
            Reg::Mula(a0, p0, s0a, m128); Reg::Mula(a1, p1, s0b, m128);
        }
        Reg::LoadAlign(p0, pb + to + 256u); Reg::Mula(a0, p0, s1a, m128);
        Reg::LoadAlign(p1, pb + to + 384u); Reg::Mula(a1, p1, s1b, m128);
        Reg::StoreAlign(accH + oo, a0, m128); Reg::StoreAlign(accH + oo + 128u, a1, m128);
    }
}

__simd_vf__ inline void VfPairDrainW3_F16_Init(__ubuf__ half* accH, __ubuf__ half* pb, __ubuf__ half* sb, uint32_t nTok) {
    uint32_t c128 = 128u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::RegTensor<half> s0a, s0b, s1a, s1b, s2a, s2b, s3a, s3b, p0, p1, a0, a1;
    Reg::LoadAlign(s0a, sb + 0u);   Reg::LoadAlign(s0b, sb + 128u);
    Reg::LoadAlign(s1a, sb + 256u); Reg::LoadAlign(s1b, sb + 384u);
    Reg::LoadAlign(s2a, sb + 512u); Reg::LoadAlign(s2b, sb + 640u);
    Reg::LoadAlign(s3a, sb + 768u); Reg::LoadAlign(s3b, sb + 896u);
    #pragma nounroll
    for (uint32_t t = 0u; t < nTok; ++t) {
        uint32_t to = t * 512u, oo = t * 256u;
        Reg::LoadAlign(p0, pb + to);         Reg::Mul(a0, p0, s0a, m128);
        Reg::LoadAlign(p1, pb + to + 128u);  Reg::Mul(a1, p1, s0b, m128);
        Reg::LoadAlign(p0, pb + to + 256u);  Reg::Mula(a0, p0, s1a, m128);
        Reg::LoadAlign(p1, pb + to + 384u);  Reg::Mula(a1, p1, s1b, m128);
        Reg::LoadAlign(p0, pb + to + 4096u); Reg::Mula(a0, p0, s2a, m128);
        Reg::LoadAlign(p1, pb + to + 4224u); Reg::Mula(a1, p1, s2b, m128);
        Reg::LoadAlign(p0, pb + to + 4352u); Reg::Mula(a0, p0, s3a, m128);
        Reg::LoadAlign(p1, pb + to + 4480u); Reg::Mula(a1, p1, s3b, m128);
        Reg::StoreAlign(accH + oo, a0, m128); Reg::StoreAlign(accH + oo + 128u, a1, m128);
    }
}

__simd_vf__ inline void VfPairDrainW3_F16_Acc(__ubuf__ half* accH, __ubuf__ half* pb, __ubuf__ half* sb, uint32_t nTok) {
    uint32_t c128 = 128u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::RegTensor<half> s0a, s0b, s1a, s1b, s2a, s2b, s3a, s3b, p0, p1, a0, a1;
    Reg::LoadAlign(s0a, sb + 0u);   Reg::LoadAlign(s0b, sb + 128u);
    Reg::LoadAlign(s1a, sb + 256u); Reg::LoadAlign(s1b, sb + 384u);
    Reg::LoadAlign(s2a, sb + 512u); Reg::LoadAlign(s2b, sb + 640u);
    Reg::LoadAlign(s3a, sb + 768u); Reg::LoadAlign(s3b, sb + 896u);
    #pragma nounroll
    for (uint32_t t = 0u; t < nTok; ++t) {
        uint32_t to = t * 512u, oo = t * 256u;
        Reg::LoadAlign(a0, accH + oo);       Reg::LoadAlign(a1, accH + oo + 128u);
        Reg::LoadAlign(p0, pb + to);         Reg::Mula(a0, p0, s0a, m128);
        Reg::LoadAlign(p1, pb + to + 128u);  Reg::Mula(a1, p1, s0b, m128);
        Reg::LoadAlign(p0, pb + to + 256u);  Reg::Mula(a0, p0, s1a, m128);
        Reg::LoadAlign(p1, pb + to + 384u);  Reg::Mula(a1, p1, s1b, m128);
        Reg::LoadAlign(p0, pb + to + 4096u); Reg::Mula(a0, p0, s2a, m128);
        Reg::LoadAlign(p1, pb + to + 4224u); Reg::Mula(a1, p1, s2b, m128);
        Reg::LoadAlign(p0, pb + to + 4352u); Reg::Mula(a0, p0, s3a, m128);
        Reg::LoadAlign(p1, pb + to + 4480u); Reg::Mula(a1, p1, s3b, m128);
        Reg::StoreAlign(accH + oo, a0, m128); Reg::StoreAlign(accH + oo + 128u, a1, m128);
    }
}

__simd_vf__ inline void VfAddMGuScaleF32(__ubuf__ half* guH, __ubuf__ half* mtH, __ubuf__ float* dstF, float xSc) {
    uint32_t nh = 128u, nf = 64u;
    Reg::MaskReg mh = Reg::UpdateMask<half>(nh), mf = Reg::UpdateMask<float>(nf);
    Reg::RegTensor<half> a0, a1, m0, m1;
    Reg::RegTensor<float> e0, o0, e1, o1, q0, q1, q2, q3;
    Reg::LoadAlign(a0, guH);        Reg::LoadAlign(m0, mtH);        Reg::Add(a0, a0, m0, mh);
    Reg::LoadAlign(a1, guH + 128u); Reg::LoadAlign(m1, mtH + 128u); Reg::Add(a1, a1, m1, mh);
    Reg::Cast<float, half, kF16ToF32Even>(e0, a0, mh); Reg::Cast<float, half, kF16ToF32Odd>(o0, a0, mh);
    Reg::Cast<float, half, kF16ToF32Even>(e1, a1, mh); Reg::Cast<float, half, kF16ToF32Odd>(o1, a1, mh);
    Reg::Muls(e0, e0, xSc, mf); Reg::Muls(o0, o0, xSc, mf);
    Reg::Muls(e1, e1, xSc, mf); Reg::Muls(o1, o1, xSc, mf);
    Reg::Interleave(q0, q1, e0, o0); Reg::Interleave(q2, q3, e1, o1);
    Reg::StoreAlign(dstF,        q0, mf); Reg::StoreAlign(dstF + 64u,  q1, mf);
    Reg::StoreAlign(dstF + 128u, q2, mf); Reg::StoreAlign(dstF + 192u, q3, mf);
}

__simd_vf__ inline void VfAddMDownAxpyF32(__ubuf__ half* accH, __ubuf__ half* mDownH, __ubuf__ float* dstF,
                                          half g0, half g1, half g2, half g3, float weight) {
    uint32_t nh = 128u, nf = 64u;
    Reg::MaskReg mh = Reg::UpdateMask<half>(nh), mf = Reg::UpdateMask<float>(nf);
    Reg::RegTensor<half> a0, a1, m0, m1;
    Reg::RegTensor<float> e0, o0, e1, o1, q0, q1, q2, q3, prev;
    Reg::LoadAlign(a0, accH); Reg::LoadAlign(a1, accH + 128u);
    Reg::LoadAlign(m0, mDownH + 0u);   Reg::LoadAlign(m1, mDownH + 128u); Reg::Axpy(a0, m0, g0, mh); Reg::Axpy(a1, m1, g0, mh);
    Reg::LoadAlign(m0, mDownH + 256u); Reg::LoadAlign(m1, mDownH + 384u); Reg::Axpy(a0, m0, g1, mh); Reg::Axpy(a1, m1, g1, mh);
    Reg::LoadAlign(m0, mDownH + 512u); Reg::LoadAlign(m1, mDownH + 640u); Reg::Axpy(a0, m0, g2, mh); Reg::Axpy(a1, m1, g2, mh);
    Reg::LoadAlign(m0, mDownH + 768u); Reg::LoadAlign(m1, mDownH + 896u); Reg::Axpy(a0, m0, g3, mh); Reg::Axpy(a1, m1, g3, mh);
    Reg::Cast<float, half, kF16ToF32Even>(e0, a0, mh); Reg::Cast<float, half, kF16ToF32Odd>(o0, a0, mh);
    Reg::Cast<float, half, kF16ToF32Even>(e1, a1, mh); Reg::Cast<float, half, kF16ToF32Odd>(o1, a1, mh);
    Reg::Interleave(q0, q1, e0, o0); Reg::Interleave(q2, q3, e1, o1);
    Reg::LoadAlign(prev, dstF);        Reg::Axpy(prev, q0, weight, mf); Reg::StoreAlign(dstF,        prev, mf);
    Reg::LoadAlign(prev, dstF + 64u);  Reg::Axpy(prev, q1, weight, mf); Reg::StoreAlign(dstF + 64u,  prev, mf);
    Reg::LoadAlign(prev, dstF + 128u); Reg::Axpy(prev, q2, weight, mf); Reg::StoreAlign(dstF + 128u, prev, mf);
    Reg::LoadAlign(prev, dstF + 192u); Reg::Axpy(prev, q3, weight, mf); Reg::StoreAlign(dstF + 192u, prev, mf);
}

__simd_vf__ inline void VfInitW8H(__ubuf__ half* _ph, __ubuf__ half* _sh, __ubuf__ float* _af, uint16_t _S16) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> sh0, sh1, ph0, ph1;
    Reg::RegTensor<float> s0e, s0o, s1e, s1o, e0, o0, e1, o1;
    Reg::LoadAlign(sh0, _sh);        Reg::LoadAlign(sh1, _sh + 128u);
    Reg::Cast<float, half, kF16ToF32Even>(s0e, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s0o, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Even>(s1e, sh1, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s1o, sh1, m128);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        uint32_t o = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(ph0, _ph + o);        Reg::LoadAlign(ph1, _ph + o + 128u);
        Reg::Cast<float, half, kF16ToF32Even>(e0, ph0, m128); Reg::Mul(e0, e0, s0e, m64); Reg::StoreAlign(_af + o,        e0, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (o0, ph0, m128); Reg::Mul(o0, o0, s0o, m64); Reg::StoreAlign(_af + o + 64u,  o0, m64);
        Reg::Cast<float, half, kF16ToF32Even>(e1, ph1, m128); Reg::Mul(e1, e1, s1e, m64); Reg::StoreAlign(_af + o + 128u, e1, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (o1, ph1, m128); Reg::Mul(o1, o1, s1o, m64); Reg::StoreAlign(_af + o + 192u, o1, m64);
    }
}

__simd_vf__ inline void VfAccW8H(__ubuf__ half* _ph, __ubuf__ half* _sh, __ubuf__ float* _af, uint16_t _S16) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> sh0, sh1, ph0, ph1;
    Reg::RegTensor<float> s0e, s0o, s1e, s1o, e0, o0, a0, a1;
    Reg::LoadAlign(sh0, _sh);        Reg::LoadAlign(sh1, _sh + 128u);
    Reg::Cast<float, half, kF16ToF32Even>(s0e, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s0o, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Even>(s1e, sh1, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s1o, sh1, m128);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        uint32_t o = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(ph0, _ph + o);        Reg::LoadAlign(ph1, _ph + o + 128u);
        Reg::LoadAlign(a0, _af + o);         Reg::Cast<float, half, kF16ToF32Even>(e0, ph0, m128); Reg::Mula(a0, e0, s0e, m64); Reg::StoreAlign(_af + o,        a0, m64);
        Reg::LoadAlign(a1, _af + o + 64u);   Reg::Cast<float, half, kF16ToF32Odd> (o0, ph0, m128); Reg::Mula(a1, o0, s0o, m64); Reg::StoreAlign(_af + o + 64u,  a1, m64);
        Reg::LoadAlign(a0, _af + o + 128u);  Reg::Cast<float, half, kF16ToF32Even>(e0, ph1, m128); Reg::Mula(a0, e0, s1e, m64); Reg::StoreAlign(_af + o + 128u, a0, m64);
        Reg::LoadAlign(a1, _af + o + 192u);  Reg::Cast<float, half, kF16ToF32Odd> (o0, ph1, m128); Reg::Mula(a1, o0, s1o, m64); Reg::StoreAlign(_af + o + 192u, a1, m64);
    }
}

__simd_vf__ inline void VfAccW8InterleaveH(__ubuf__ half* _ph, __ubuf__ half* _sh, __ubuf__ float* _af, uint16_t _S16) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> sh0, sh1, ph0, ph1;
    Reg::RegTensor<float> s0e, s0o, s1e, s1o, e0, o0, a0, a1, q0, q1;
    Reg::LoadAlign(sh0, _sh);        Reg::LoadAlign(sh1, _sh + 128u);
    Reg::Cast<float, half, kF16ToF32Even>(s0e, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s0o, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Even>(s1e, sh1, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s1o, sh1, m128);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        uint32_t o = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(ph0, _ph + o);        Reg::LoadAlign(ph1, _ph + o + 128u);
        Reg::LoadAlign(a0, _af + o);         Reg::Cast<float, half, kF16ToF32Even>(e0, ph0, m128); Reg::Mula(a0, e0, s0e, m64);
        Reg::LoadAlign(a1, _af + o + 64u);   Reg::Cast<float, half, kF16ToF32Odd> (o0, ph0, m128); Reg::Mula(a1, o0, s0o, m64);
        Reg::Interleave(q0, q1, a0, a1);
        Reg::StoreAlign(_af + o, q0, m64);   Reg::StoreAlign(_af + o + 64u, q1, m64);
        Reg::LoadAlign(a0, _af + o + 128u);  Reg::Cast<float, half, kF16ToF32Even>(e0, ph1, m128); Reg::Mula(a0, e0, s1e, m64);
        Reg::LoadAlign(a1, _af + o + 192u);  Reg::Cast<float, half, kF16ToF32Odd> (o0, ph1, m128); Reg::Mula(a1, o0, s1o, m64);
        Reg::Interleave(q0, q1, a0, a1);
        Reg::StoreAlign(_af + o + 128u, q0, m64); Reg::StoreAlign(_af + o + 192u, q1, m64);
    }
}

__simd_vf__ inline void VfInitSharedH(__ubuf__ half* _ph, __ubuf__ half* _sh, __ubuf__ float* _hf, uint16_t _S16) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> sh0, sh1, ph0, ph1;
    Reg::RegTensor<float> s0e, s0o, s1e, s1o, e0, o0, e1, o1;
    Reg::LoadAlign(sh0, _sh);        Reg::LoadAlign(sh1, _sh + 128u);
    Reg::Cast<float, half, kF16ToF32Even>(s0e, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s0o, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Even>(s1e, sh1, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s1o, sh1, m128);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        uint32_t op = static_cast<uint32_t>(_t) * 256u;
        uint32_t oh = static_cast<uint32_t>(_t) * 1024u;
        Reg::LoadAlign(ph0, _ph + op);        Reg::LoadAlign(ph1, _ph + op + 128u);
        Reg::Cast<float, half, kF16ToF32Even>(e0, ph0, m128); Reg::Mul(e0, e0, s0e, m64); Reg::StoreAlign(_hf + oh,        e0, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (o0, ph0, m128); Reg::Mul(o0, o0, s0o, m64); Reg::StoreAlign(_hf + oh + 64u,  o0, m64);
        Reg::Cast<float, half, kF16ToF32Even>(e1, ph1, m128); Reg::Mul(e1, e1, s1e, m64); Reg::StoreAlign(_hf + oh + 128u, e1, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (o1, ph1, m128); Reg::Mul(o1, o1, s1o, m64); Reg::StoreAlign(_hf + oh + 192u, o1, m64);
    }
}

__simd_vf__ inline void VfAccSharedH(__ubuf__ half* _ph, __ubuf__ half* _sh, __ubuf__ float* _hf, uint16_t _S16) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> sh0, sh1, ph0, ph1;
    Reg::RegTensor<float> s0e, s0o, s1e, s1o, e0, o0, a0, a1;
    Reg::LoadAlign(sh0, _sh);        Reg::LoadAlign(sh1, _sh + 128u);
    Reg::Cast<float, half, kF16ToF32Even>(s0e, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s0o, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Even>(s1e, sh1, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s1o, sh1, m128);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        uint32_t op = static_cast<uint32_t>(_t) * 256u;
        uint32_t oh = static_cast<uint32_t>(_t) * 1024u;
        Reg::LoadAlign(ph0, _ph + op);        Reg::LoadAlign(ph1, _ph + op + 128u);
        Reg::LoadAlign(a0, _hf + oh);         Reg::Cast<float, half, kF16ToF32Even>(e0, ph0, m128); Reg::Mula(a0, e0, s0e, m64); Reg::StoreAlign(_hf + oh,        a0, m64);
        Reg::LoadAlign(a1, _hf + oh + 64u);   Reg::Cast<float, half, kF16ToF32Odd> (o0, ph0, m128); Reg::Mula(a1, o0, s0o, m64); Reg::StoreAlign(_hf + oh + 64u,  a1, m64);
        Reg::LoadAlign(a0, _hf + oh + 128u);  Reg::Cast<float, half, kF16ToF32Even>(e0, ph1, m128); Reg::Mula(a0, e0, s1e, m64); Reg::StoreAlign(_hf + oh + 128u, a0, m64);
        Reg::LoadAlign(a1, _hf + oh + 192u);  Reg::Cast<float, half, kF16ToF32Odd> (o0, ph1, m128); Reg::Mula(a1, o0, s1o, m64); Reg::StoreAlign(_hf + oh + 192u, a1, m64);
    }
}

__simd_vf__ inline void VfInitW8(__ubuf__ float* _pf, __ubuf__ float* _sf, __ubuf__ float* _af, uint16_t _S16) {
    uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
    Reg::RegTensor<float> s0, s1, s2, s3, p0, p1, p2, p3;
    Reg::LoadAlign(s0, _sf); Reg::LoadAlign(s1, _sf + 64u); Reg::LoadAlign(s2, _sf + 128u); Reg::LoadAlign(s3, _sf + 192u);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        uint32_t o = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(p0, _pf + o);        Reg::Mul(p0, p0, s0, m64); Reg::StoreAlign(_af + o,        p0, m64);
        Reg::LoadAlign(p1, _pf + o + 64u);  Reg::Mul(p1, p1, s1, m64); Reg::StoreAlign(_af + o + 64u,  p1, m64);
        Reg::LoadAlign(p2, _pf + o + 128u); Reg::Mul(p2, p2, s2, m64); Reg::StoreAlign(_af + o + 128u, p2, m64);
        Reg::LoadAlign(p3, _pf + o + 192u); Reg::Mul(p3, p3, s3, m64); Reg::StoreAlign(_af + o + 192u, p3, m64);
    }
}

__simd_vf__ inline void VfAccW8(__ubuf__ float* _pf, __ubuf__ float* _sf, __ubuf__ float* _af, uint16_t _S16) {
    uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
    Reg::RegTensor<float> s0, s1, s2, s3, p0, p1, p2, p3, a0, a1, a2, a3;
    Reg::LoadAlign(s0, _sf); Reg::LoadAlign(s1, _sf + 64u); Reg::LoadAlign(s2, _sf + 128u); Reg::LoadAlign(s3, _sf + 192u);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        uint32_t o = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(a0, _af + o);        Reg::LoadAlign(p0, _pf + o);        Reg::Mula(a0, p0, s0, m64); Reg::StoreAlign(_af + o,        a0, m64);
        Reg::LoadAlign(a1, _af + o + 64u);  Reg::LoadAlign(p1, _pf + o + 64u);  Reg::Mula(a1, p1, s1, m64); Reg::StoreAlign(_af + o + 64u,  a1, m64);
        Reg::LoadAlign(a2, _af + o + 128u); Reg::LoadAlign(p2, _pf + o + 128u); Reg::Mula(a2, p2, s2, m64); Reg::StoreAlign(_af + o + 128u, a2, m64);
        Reg::LoadAlign(a3, _af + o + 192u); Reg::LoadAlign(p3, _pf + o + 192u); Reg::Mula(a3, p3, s3, m64); Reg::StoreAlign(_af + o + 192u, a3, m64);
    }
}

__simd_vf__ inline void VfInitMix(__ubuf__ float* _up, __ubuf__ float* _xn, __ubuf__ float* _ax) {
    uint32_t cnt32 = 64u; Reg::MaskReg m32 = Reg::UpdateMask<float>(cnt32);
    Reg::RegTensor<float> u0, x0, a0;
    #pragma nounroll
    for (uint16_t j = 0; j < 32; ++j) {
        uint32_t o = static_cast<uint32_t>(j) * 64u;
        Reg::LoadAlign(u0, _up + o); Reg::LoadAlign(x0, _xn + o);
        Reg::Maxs(u0, u0, -40.0f, m32); Reg::Mins(u0, u0, 40.0f, m32);
        Reg::Neg(u0, u0, m32); Reg::Exp(u0, u0, m32);
        Reg::Adds(u0, u0, 1.0f, m32); Reg::Div(u0, x0, u0, m32);
        Reg::Muls(a0, u0, 0.25f, m32);
        Reg::StoreAlign(_ax + o, a0, m32);
    }
}

__simd_vf__ inline void VfAccMix(__ubuf__ float* _up, __ubuf__ float* _xn, __ubuf__ float* _ax) {
    uint32_t cnt32 = 64u; Reg::MaskReg m32 = Reg::UpdateMask<float>(cnt32);
    Reg::RegTensor<float> u0, x0, a0;
    #pragma nounroll
    for (uint16_t j = 0; j < 32; ++j) {
        uint32_t o = static_cast<uint32_t>(j) * 64u;
        Reg::LoadAlign(u0, _up + o); Reg::LoadAlign(x0, _xn + o);
        Reg::Maxs(u0, u0, -40.0f, m32); Reg::Mins(u0, u0, 40.0f, m32);
        Reg::Neg(u0, u0, m32); Reg::Exp(u0, u0, m32);
        Reg::Adds(u0, u0, 1.0f, m32); Reg::Div(u0, x0, u0, m32);
        Reg::LoadAlign(a0, _ax + o); Reg::Axpy(a0, u0, 0.25f, m32);
        Reg::StoreAlign(_ax + o, a0, m32);
    }
}

__simd_vf__ inline void VfDrainRows(__ubuf__ half* _pb, __ubuf__ half* _sb, uint32_t _nTok) {
    uint32_t cnt16 = 128u; Reg::MaskReg m16 = Reg::UpdateMask<half>(cnt16);
    Reg::RegTensor<half> a0, a1, p0, p1, s0, s1;
    #pragma nounroll
    for (uint32_t _t = 0; _t < _nTok; ++_t) {
        uint32_t _tb = _t * 1024u;
        Reg::LoadAlign(p0, _pb + _tb);        Reg::LoadAlign(s0, _sb);        Reg::Mul(a0, p0, s0, m16);
        Reg::LoadAlign(p1, _pb + _tb + 128u); Reg::LoadAlign(s1, _sb + 128u); Reg::Mul(a1, p1, s1, m16);
        #pragma nounroll
        for (uint16_t r = 1; r < 4; ++r) {
            uint32_t ro = static_cast<uint32_t>(r) * 256u;
            Reg::LoadAlign(p0, _pb + _tb + ro);        Reg::LoadAlign(s0, _sb + ro);        Reg::Mula(a0, p0, s0, m16);
            Reg::LoadAlign(p1, _pb + _tb + ro + 128u); Reg::LoadAlign(s1, _sb + ro + 128u); Reg::Mula(a1, p1, s1, m16);
        }
        Reg::StoreAlign(_pb + _t * 256u, a0, m16); Reg::StoreAlign(_pb + _t * 256u + 128u, a1, m16);
    }
}

__simd_vf__ inline void VfDrainFirst(__ubuf__ half* _pb, __ubuf__ half* _sb) {
    uint32_t cnt16 = 128u; Reg::MaskReg m16 = Reg::UpdateMask<half>(cnt16);
    Reg::RegTensor<half> a0, a1, p0, p1, s0, s1;
    #pragma nounroll
    for (uint32_t _t = 0; _t < 4u; ++_t) {
        uint32_t _tb = _t * 1024u;
        Reg::LoadAlign(p0, _pb + _tb);        Reg::LoadAlign(s0, _sb);        Reg::Mul(a0, p0, s0, m16);
        Reg::LoadAlign(p1, _pb + _tb + 128u); Reg::LoadAlign(s1, _sb + 128u); Reg::Mul(a1, p1, s1, m16);
        #pragma nounroll
        for (uint16_t r = 1; r < 4; ++r) {
            uint32_t ro = static_cast<uint32_t>(r) * 256u;
            Reg::LoadAlign(p0, _pb + _tb + ro);        Reg::LoadAlign(s0, _sb + ro);        Reg::Mula(a0, p0, s0, m16);
            Reg::LoadAlign(p1, _pb + _tb + ro + 128u); Reg::LoadAlign(s1, _sb + ro + 128u); Reg::Mula(a1, p1, s1, m16);
        }
        Reg::StoreAlign(_pb + _t * 256u, a0, m16); Reg::StoreAlign(_pb + _t * 256u + 128u, a1, m16);
    }
}

__simd_vf__ inline void VfDrainLast(__ubuf__ half* _pb, __ubuf__ half* _sb, uint32_t _nTok1) {
    uint32_t cnt16 = 128u; Reg::MaskReg m16 = Reg::UpdateMask<half>(cnt16);
    Reg::RegTensor<half> a0, a1, p0, p1, s0, s1;
    #pragma nounroll
    for (uint32_t _t = 0; _t < _nTok1; ++_t) {
        uint32_t _tb = _t * 1024u;
        Reg::LoadAlign(p0, _pb + _tb);        Reg::LoadAlign(s0, _sb);        Reg::Mul(a0, p0, s0, m16);
        Reg::LoadAlign(p1, _pb + _tb + 128u); Reg::LoadAlign(s1, _sb + 128u); Reg::Mul(a1, p1, s1, m16);
        #pragma nounroll
        for (uint16_t r = 1; r < 4; ++r) {
            uint32_t ro = static_cast<uint32_t>(r) * 256u;
            Reg::LoadAlign(p0, _pb + _tb + ro);        Reg::LoadAlign(s0, _sb + ro);        Reg::Mula(a0, p0, s0, m16);
            Reg::LoadAlign(p1, _pb + _tb + ro + 128u); Reg::LoadAlign(s1, _sb + ro + 128u); Reg::Mula(a1, p1, s1, m16);
        }
        Reg::StoreAlign(_pb + _t * 256u, a0, m16); Reg::StoreAlign(_pb + _t * 256u + 128u, a1, m16);
    }
}

// Two query heads share one V load. Four heads kept sixteen output addresses
// live across the inner loop, spilling scalar registers to the VF stack.
__simd_vf__ inline void VfQsaPV(__ubuf__ float* out, __ubuf__ float* prob, __ubuf__ float* kv, uint32_t len) {
    uint32_t count = 64u;
    Reg::MaskReg m = Reg::UpdateMask<float>(count);
    #pragma nounroll
    for (uint32_t g = 0; g < 8u; ++g) {
        uint32_t off = g * 512u;
        Reg::RegTensor<float> a0, a1, a2, a3, b0, b1, b2, b3, v;
        Reg::LoadAlign(a0, out + off);        Reg::LoadAlign(b0, out + off + 256u);
        Reg::LoadAlign(a1, out + off + 64u);  Reg::LoadAlign(b1, out + off + 320u);
        Reg::LoadAlign(a2, out + off + 128u); Reg::LoadAlign(b2, out + off + 384u);
        Reg::LoadAlign(a3, out + off + 192u); Reg::LoadAlign(b3, out + off + 448u);
        #pragma nounroll
        for (uint32_t j = 0; j < len; ++j) {
            float p = prob[off + j], q = prob[off + 256u + j];
            uint32_t vb = j * 512u + (g >> 2u) * 256u;
            Reg::LoadAlign(v, kv + vb);        Reg::Axpy(a0, v, p, m); Reg::Axpy(b0, v, q, m);
            Reg::LoadAlign(v, kv + vb + 64u);  Reg::Axpy(a1, v, p, m); Reg::Axpy(b1, v, q, m);
            Reg::LoadAlign(v, kv + vb + 128u); Reg::Axpy(a2, v, p, m); Reg::Axpy(b2, v, q, m);
            Reg::LoadAlign(v, kv + vb + 192u); Reg::Axpy(a3, v, p, m); Reg::Axpy(b3, v, q, m);
        }
        Reg::StoreAlign(out + off, a0, m);        Reg::StoreAlign(out + off + 256u, b0, m);
        Reg::StoreAlign(out + off + 64u, a1, m);  Reg::StoreAlign(out + off + 320u, b1, m);
        Reg::StoreAlign(out + off + 128u, a2, m); Reg::StoreAlign(out + off + 384u, b2, m);
        Reg::StoreAlign(out + off + 192u, a3, m); Reg::StoreAlign(out + off + 448u, b3, m);
    }
}

// Avoid overflowing the 16-entry VF parameter buffer with eight expanded
// gate/up/output addresses. Finish all stores before the scaling pass.
__simd_vf__ inline void VfExpertSwiGlu(__ubuf__ float* in, __ubuf__ float* out,
                                      __ubuf__ float* maxima, uint16_t rows) {
    uint32_t c64 = 64u, c1 = 1u;
    Reg::MaskReg m = Reg::UpdateMask<float>(c64), one = Reg::UpdateMask<float>(c1);
    Reg::RegTensor<float> g, up, tmp, mx, peak;
    #pragma nounroll
    for (uint16_t r = 0; r < rows; ++r) {
        Reg::Duplicate(mx, 0.0f, m);
        #pragma nounroll
        for (uint16_t q = 0; q < 8; ++q) {
            Reg::LoadAlign(g, in + r * 1024u + q * 64u);
            Reg::LoadAlign(up, in + r * 1024u + 512u + q * 64u);
            Reg::Maxs(tmp, g, -40.0f, m); Reg::Mins(tmp, tmp, 40.0f, m);
            Reg::Neg(tmp, tmp, m); Reg::Exp(tmp, tmp, m); Reg::Adds(tmp, tmp, 1.0f, m);
            Reg::Div(g, g, tmp, m); Reg::Mul(g, g, up, m);
            Reg::Abs(tmp, g, m); Reg::Max(mx, mx, tmp, m);
            Reg::StoreAlign(out + r * 512u + q * 64u, g, m);
        }
        Reg::Reduce<Reg::ReduceType::MAX>(peak, mx, m);
        Reg::Maxs(peak, peak, 1e-6f, one);
        Reg::StoreAlign(maxima + r * 8u, peak, one);
    }
}

__simd_vf__ inline void VfMergeSwiGluRow(__ubuf__ half* accRow, __ubuf__ half* corrRow,
                                        __ubuf__ float* outRow, __ubuf__ float* maxRow, float xSc) {
    uint32_t c128 = 128u, c64 = 64u, c1 = 1u;
    Reg::MaskReg mh = Reg::UpdateMask<half>(c128);
    Reg::MaskReg mf = Reg::UpdateMask<float>(c64);
    Reg::MaskReg one = Reg::UpdateMask<float>(c1);
    Reg::RegTensor<half> a, b, c, d;
    Reg::RegTensor<float> e, o, x, y, g0, g1, u0, u1, t0, t1, mx, peak;
    Reg::Duplicate(mx, 0.0f, mf);
    #pragma nounroll
    for (uint16_t q = 0u; q < 4u; ++q) {
        const uint32_t src = (static_cast<uint32_t>(q) >> 1u) * 2048u + (static_cast<uint32_t>(q) & 1u) * 128u;
        const uint32_t col = static_cast<uint32_t>(q) * 128u;
        Reg::LoadAlign(a, accRow + src);         Reg::LoadAlign(b, corrRow + col);
        Reg::LoadAlign(c, accRow + src + 4096u); Reg::LoadAlign(d, corrRow + col + 512u);
        Reg::Add(a, a, b, mh);                   Reg::Add(c, c, d, mh);
        Reg::Cast<float, half, kF16ToF32Even>(e, a, mh); Reg::Cast<float, half, kF16ToF32Odd>(o, a, mh);
        Reg::Cast<float, half, kF16ToF32Even>(x, c, mh); Reg::Cast<float, half, kF16ToF32Odd>(y, c, mh);
        Reg::Muls(e, e, xSc, mf); Reg::Muls(o, o, xSc, mf);
        Reg::Muls(x, x, xSc, mf); Reg::Muls(y, y, xSc, mf);
        Reg::Interleave(g0, g1, e, o); Reg::Interleave(u0, u1, x, y);
        Reg::Maxs(t0, g0, -40.0f, mf); Reg::Maxs(t1, g1, -40.0f, mf);
        Reg::Mins(t0, t0,  40.0f, mf); Reg::Mins(t1, t1,  40.0f, mf);
        Reg::Neg(t0, t0, mf);          Reg::Neg(t1, t1, mf);
        Reg::Exp(t0, t0, mf);          Reg::Exp(t1, t1, mf);
        Reg::Adds(t0, t0, 1.0f, mf);   Reg::Adds(t1, t1, 1.0f, mf);
        Reg::Div(g0, g0, t0, mf);      Reg::Div(g1, g1, t1, mf);
        Reg::Mul(g0, g0, u0, mf);      Reg::Mul(g1, g1, u1, mf);
        Reg::Abs(t0, g0, mf);          Reg::Abs(t1, g1, mf);
        Reg::Max(mx, mx, t0, mf);      Reg::Max(mx, mx, t1, mf);
        Reg::StoreAlign(outRow + col, g0, mf);
        Reg::StoreAlign(outRow + col + 64u, g1, mf);
    }
    Reg::Reduce<Reg::ReduceType::MAX>(peak, mx, mf);
    Reg::Maxs(peak, peak, 1e-6f, one);
    Reg::StoreAlign(maxRow, peak, one);
}

__simd_vf__ inline void VfExpertScaleCastF16(__ubuf__ float* inF, __ubuf__ float* maxima,
                                             __ubuf__ half* outH, uint16_t rows) {
    uint32_t c64 = 64u, c1 = 1u;
    Reg::MaskReg m = Reg::UpdateMask<float>(c64), one = Reg::UpdateMask<float>(c1);
    Reg::RegTensor<float> g0, g1, tmp, peak, inv, factor;
    Reg::RegTensor<half> h0, h1;
    Reg::Duplicate(factor, 127.0f, one);
    #pragma nounroll
    for (uint16_t r = 0; r < rows; ++r) {
        Reg::LoadAlign(peak, maxima + r * 8u);
        Reg::Div(tmp, factor, peak, one);
        Reg::Duplicate(inv, tmp, m);
        #pragma nounroll
        for (uint16_t q = 0; q < 4; ++q) {
            uint32_t o = static_cast<uint32_t>(r) * 512u + static_cast<uint32_t>(q) * 128u;
            Reg::LoadAlign(g0, inF + o);
            Reg::LoadAlign(g1, inF + o + 64u);
            Reg::Mul(g0, g0, inv, m);
            Reg::Mul(g1, g1, inv, m);
            Reg::Cast<half, float, kF32ToF16Even>(h0, g0, m);
            Reg::Cast<half, float, kF32ToF16Even>(h1, g1, m);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outH + o,       h0, m);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outH + o + 64u, h1, m);
        }
    }
}

__simd_vf__ inline void VfExpertScale(__ubuf__ float* out, __ubuf__ float* maxima, uint16_t rows) {
    uint32_t c64 = 64u, c1 = 1u;
    Reg::MaskReg m = Reg::UpdateMask<float>(c64), one = Reg::UpdateMask<float>(c1);
    Reg::RegTensor<float> g, tmp, peak, inv, factor;
    Reg::Duplicate(factor, 127.0f, one);
    #pragma nounroll
    for (uint16_t r = 0; r < rows; ++r) {
        Reg::LoadAlign(peak, maxima + r * 8u);
        Reg::Div(tmp, factor, peak, one);
        Reg::Duplicate(inv, tmp, m);
        #pragma nounroll
        for (uint16_t q = 0; q < 8; ++q) {
            Reg::LoadAlign(g, out + r * 512u + q * 64u);
            Reg::Mul(g, g, inv, m);
            Reg::StoreAlign(out + r * 512u + q * 64u, g, m);
        }
    }
}

__simd_vf__ inline void VfInitLogits(__ubuf__ half* _pb, __ubuf__ half* _sb, __ubuf__ float* _aux) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> s00, s01, s02, s03, s10, s11, s12, s13, a0, a1, p0, p1;
    Reg::RegTensor<float> e0, o0, e1, o1;
    Reg::LoadAlign(s00, _sb);        Reg::LoadAlign(s10, _sb + 128u);
    Reg::LoadAlign(s01, _sb + 256u); Reg::LoadAlign(s11, _sb + 384u);
    Reg::LoadAlign(s02, _sb + 512u); Reg::LoadAlign(s12, _sb + 640u);
    Reg::LoadAlign(s03, _sb + 768u); Reg::LoadAlign(s13, _sb + 896u);
    #pragma nounroll
    for (uint16_t _t = 0; _t < 4; ++_t) {
        uint32_t _tb = static_cast<uint32_t>(_t) * 1024u;
        uint32_t _ob = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(p0, _pb + _tb);        Reg::Mul(a0, p0, s00, m128);
        Reg::LoadAlign(p1, _pb + _tb + 128u); Reg::Mul(a1, p1, s10, m128);
        Reg::LoadAlign(p0, _pb + _tb + 256u); Reg::Mula(a0, p0, s01, m128);
        Reg::LoadAlign(p1, _pb + _tb + 384u); Reg::Mula(a1, p1, s11, m128);
        Reg::LoadAlign(p0, _pb + _tb + 512u); Reg::Mula(a0, p0, s02, m128);
        Reg::LoadAlign(p1, _pb + _tb + 640u); Reg::Mula(a1, p1, s12, m128);
        Reg::LoadAlign(p0, _pb + _tb + 768u); Reg::Mula(a0, p0, s03, m128);
        Reg::LoadAlign(p1, _pb + _tb + 896u); Reg::Mula(a1, p1, s13, m128);
        Reg::Cast<float, half, kF16ToF32Even>(e0, a0, m128);
        Reg::Cast<float, half, kF16ToF32Odd> (o0, a0, m128);
        Reg::Cast<float, half, kF16ToF32Even>(e1, a1, m128);
        Reg::Cast<float, half, kF16ToF32Odd> (o1, a1, m128);
        Reg::StoreAlign(_aux + _ob,        e0, m64); Reg::StoreAlign(_aux + _ob + 64u,  o0, m64);
        Reg::StoreAlign(_aux + _ob + 128u, e1, m64); Reg::StoreAlign(_aux + _ob + 192u, o1, m64);
    }
}

__simd_vf__ inline void VfAccLogits(__ubuf__ half* _pb, __ubuf__ half* _sb, __ubuf__ float* _aux) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> s00, s01, s02, s03, s10, s11, s12, s13, a0, a1, p0, p1;
    Reg::RegTensor<float> e0, o0, e1, o1, f0, f1;
    Reg::LoadAlign(s00, _sb);        Reg::LoadAlign(s10, _sb + 128u);
    Reg::LoadAlign(s01, _sb + 256u); Reg::LoadAlign(s11, _sb + 384u);
    Reg::LoadAlign(s02, _sb + 512u); Reg::LoadAlign(s12, _sb + 640u);
    Reg::LoadAlign(s03, _sb + 768u); Reg::LoadAlign(s13, _sb + 896u);
    #pragma nounroll
    for (uint16_t _t = 0; _t < 4; ++_t) {
        uint32_t _tb = static_cast<uint32_t>(_t) * 1024u;
        uint32_t _ob = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(p0, _pb + _tb);        Reg::Mul(a0, p0, s00, m128);
        Reg::LoadAlign(p1, _pb + _tb + 128u); Reg::Mul(a1, p1, s10, m128);
        Reg::LoadAlign(p0, _pb + _tb + 256u); Reg::Mula(a0, p0, s01, m128);
        Reg::LoadAlign(p1, _pb + _tb + 384u); Reg::Mula(a1, p1, s11, m128);
        Reg::LoadAlign(p0, _pb + _tb + 512u); Reg::Mula(a0, p0, s02, m128);
        Reg::LoadAlign(p1, _pb + _tb + 640u); Reg::Mula(a1, p1, s12, m128);
        Reg::LoadAlign(p0, _pb + _tb + 768u); Reg::Mula(a0, p0, s03, m128);
        Reg::LoadAlign(p1, _pb + _tb + 896u); Reg::Mula(a1, p1, s13, m128);
        Reg::Cast<float, half, kF16ToF32Even>(e0, a0, m128); Reg::LoadAlign(f0, _aux + _ob);        Reg::Add(e0, f0, e0, m64); Reg::StoreAlign(_aux + _ob,        e0, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (o0, a0, m128); Reg::LoadAlign(f1, _aux + _ob + 64u);  Reg::Add(o0, f1, o0, m64); Reg::StoreAlign(_aux + _ob + 64u,  o0, m64);
        Reg::Cast<float, half, kF16ToF32Even>(e1, a1, m128); Reg::LoadAlign(f0, _aux + _ob + 128u); Reg::Add(e1, f0, e1, m64); Reg::StoreAlign(_aux + _ob + 128u, e1, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (o1, a1, m128); Reg::LoadAlign(f1, _aux + _ob + 192u); Reg::Add(o1, f1, o1, m64); Reg::StoreAlign(_aux + _ob + 192u, o1, m64);
    }
}

__simd_vf__ inline void VfArgMax(__ubuf__ float* _aux, __ubuf__ float* _hf, float tileBase) {
    uint32_t c64 = 64u, c1 = 1u;
    Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
    Reg::MaskReg m1   = Reg::UpdateMask<float>(c1);
    Reg::RegTensor<float> e0, o0, e1, o1, l, r, pk, pkAll, id0, id1, id2, id3, sent, idx, curV, curT;
    Reg::MaskReg eq0, eq1, eq2, eq3, gt;
    Reg::Arange<float>(id0, 0.0f);
    Reg::Muls(id0, id0, 2.0f, m64);
    Reg::Adds(id0, id0, tileBase, m64);
    Reg::Adds(id1, id0, 1.0f, m64); Reg::Adds(id2, id0, 128.0f, m64); Reg::Adds(id3, id0, 129.0f, m64);
    Reg::Duplicate(sent, 1e12f, m64);
    #pragma nounroll
    for (uint16_t _t = 0; _t < 4; ++_t) {
        uint32_t _ob = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(e0, _aux + _ob); Reg::LoadAlign(o0, _aux + _ob + 64u);
        Reg::LoadAlign(e1, _aux + _ob + 128u); Reg::LoadAlign(o1, _aux + _ob + 192u);
        Reg::Max(l, e0, o0, m64); Reg::Max(r, e1, o1, m64); Reg::Max(l, l, r, m64);
        Reg::Reduce<Reg::ReduceType::MAX>(pk, l, m64);
        Reg::LoadAlign(curV, _hf + static_cast<uint32_t>(_t) * 16u);
        Reg::Compare<float, CMPMODE::GT>(gt, pk, curV, m1);
        Reg::Duplicate(pkAll, pk, m64);
        Reg::Compare<float, CMPMODE::EQ>(eq0, e0, pkAll, m64);
        Reg::Compare<float, CMPMODE::EQ>(eq1, o0, pkAll, m64);
        Reg::Compare<float, CMPMODE::EQ>(eq2, e1, pkAll, m64);
        Reg::Compare<float, CMPMODE::EQ>(eq3, o1, pkAll, m64);
        Reg::Select(l, id3, sent, eq3);
        Reg::Select(l, id2, l,    eq2);
        Reg::Select(l, id1, l,    eq1);
        Reg::Select(l, id0, l,    eq0);
        Reg::Reduce<Reg::ReduceType::MIN>(idx, l, m64);
        Reg::LoadAlign(curT, _hf + static_cast<uint32_t>(_t) * 16u + 8u);
        Reg::Select(curV, pk,  curV, gt);
        Reg::Select(curT, idx, curT, gt);
        Reg::StoreAlign(_hf + static_cast<uint32_t>(_t) * 16u,      curV, m1);
        Reg::StoreAlign(_hf + static_cast<uint32_t>(_t) * 16u + 8u, curT, m1);
    }
}

// Two K256 FIX tiles: row 2*t+(g&1) in tile g/2. As in the four-row
// layout, finish the four FP16 groups before adding this span in FP32.
// Stage 0 initializes aux, 1 accumulates, 2 scales and interleaves for GM.
template <uint32_t Stage>
__simd_vf__ inline void VfPairedLogits(__ubuf__ half* pb, __ubuf__ half* sb, __ubuf__ float* aux,
                                       __ubuf__ float* scales, __ubuf__ float* out) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg mh = Reg::UpdateMask<half>(c128), mf = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> s00, s01, s02, s03, s10, s11, s12, s13, a0, a1, p0, p1;
    Reg::RegTensor<float> e0, o0, e1, o1, f0, f1, xs;
    Reg::LoadAlign(s00, sb);        Reg::LoadAlign(s10, sb + 128u);
    Reg::LoadAlign(s01, sb + 256u); Reg::LoadAlign(s11, sb + 384u);
    Reg::LoadAlign(s02, sb + 512u); Reg::LoadAlign(s12, sb + 640u);
    Reg::LoadAlign(s03, sb + 768u); Reg::LoadAlign(s13, sb + 896u);
    #pragma nounroll
    for (uint16_t t = 0; t < 8; ++t) {
        uint32_t i = static_cast<uint32_t>(t) * 512u, o = static_cast<uint32_t>(t) * 256u;
        Reg::LoadAlign(p0, pb + i);         Reg::Mul(a0, p0, s00, mh);
        Reg::LoadAlign(p1, pb + i + 128u);  Reg::Mul(a1, p1, s10, mh);
        Reg::LoadAlign(p0, pb + i + 256u);  Reg::Mula(a0, p0, s01, mh);
        Reg::LoadAlign(p1, pb + i + 384u);  Reg::Mula(a1, p1, s11, mh);
        Reg::LoadAlign(p0, pb + i + 4096u); Reg::Mula(a0, p0, s02, mh);
        Reg::LoadAlign(p1, pb + i + 4224u); Reg::Mula(a1, p1, s12, mh);
        Reg::LoadAlign(p0, pb + i + 4352u); Reg::Mula(a0, p0, s03, mh);
        Reg::LoadAlign(p1, pb + i + 4480u); Reg::Mula(a1, p1, s13, mh);
        Reg::Cast<float, half, kF16ToF32Even>(e0, a0, mh); Reg::Cast<float, half, kF16ToF32Odd>(o0, a0, mh);
        Reg::Cast<float, half, kF16ToF32Even>(e1, a1, mh); Reg::Cast<float, half, kF16ToF32Odd>(o1, a1, mh);
        if constexpr (Stage != 0u) {
            Reg::LoadAlign(f0, aux + o);        Reg::Add(e0, f0, e0, mf);
            Reg::LoadAlign(f1, aux + o + 64u);  Reg::Add(o0, f1, o0, mf);
            Reg::LoadAlign(f0, aux + o + 128u); Reg::Add(e1, f0, e1, mf);
            Reg::LoadAlign(f1, aux + o + 192u); Reg::Add(o1, f1, o1, mf);
        }
        if constexpr (Stage == 2u) {
            Reg::LoadAlign(xs, scales + static_cast<uint32_t>(t) * 64u);
            Reg::Mul(e0, e0, xs, mf); Reg::Mul(o0, o0, xs, mf);
            Reg::Mul(e1, e1, xs, mf); Reg::Mul(o1, o1, xs, mf);
            Reg::Interleave(f0, f1, e0, o0);
            Reg::StoreAlign(out + o, f0, mf); Reg::StoreAlign(out + o + 64u, f1, mf);
            Reg::Interleave(f0, f1, e1, o1);
            Reg::StoreAlign(out + o + 128u, f0, mf); Reg::StoreAlign(out + o + 192u, f1, mf);
        } else {
            Reg::StoreAlign(aux + o, e0, mf);        Reg::StoreAlign(aux + o + 64u, o0, mf);
            Reg::StoreAlign(aux + o + 128u, e1, mf); Reg::StoreAlign(aux + o + 192u, o1, mf);
        }
    }
}

__simd_vf__ inline void VfAccArgMaxLogits(__ubuf__ half* _pb, __ubuf__ half* _sb, __ubuf__ float* _aux, __ubuf__ float* _hf, float tileBase) {
    uint32_t c128 = 128u, c64 = 64u, c1 = 1u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
    Reg::MaskReg m1   = Reg::UpdateMask<float>(c1);
    Reg::RegTensor<half> s0, s1, a0, a1, p0, p1;
    Reg::RegTensor<float> e0, o0, e1, o1, f0, f1, l, r, pk, id, sent, curV, curT;
    Reg::MaskReg eq, gt;
    Reg::Duplicate(sent, 1e12f, m64);
    #pragma nounroll
    for (uint16_t _t = 0; _t < 8; ++_t) {
        uint32_t _tb = static_cast<uint32_t>(_t) * 512u;
        uint32_t _ob = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(s0, _sb);        Reg::LoadAlign(p0, _pb + _tb);        Reg::Mul(a0, p0, s0, m128);
        Reg::LoadAlign(s1, _sb + 128u); Reg::LoadAlign(p1, _pb + _tb + 128u); Reg::Mul(a1, p1, s1, m128);
        Reg::LoadAlign(s0, _sb + 256u); Reg::LoadAlign(p0, _pb + _tb + 256u); Reg::Mula(a0, p0, s0, m128);
        Reg::LoadAlign(s1, _sb + 384u); Reg::LoadAlign(p1, _pb + _tb + 384u); Reg::Mula(a1, p1, s1, m128);
        Reg::LoadAlign(s0, _sb + 512u); Reg::LoadAlign(p0, _pb + _tb + 4096u); Reg::Mula(a0, p0, s0, m128);
        Reg::LoadAlign(s1, _sb + 640u); Reg::LoadAlign(p1, _pb + _tb + 4224u); Reg::Mula(a1, p1, s1, m128);
        Reg::LoadAlign(s0, _sb + 768u); Reg::LoadAlign(p0, _pb + _tb + 4352u); Reg::Mula(a0, p0, s0, m128);
        Reg::LoadAlign(s1, _sb + 896u); Reg::LoadAlign(p1, _pb + _tb + 4480u); Reg::Mula(a1, p1, s1, m128);
        Reg::Cast<float, half, kF16ToF32Even>(e0, a0, m128); Reg::LoadAlign(f0, _aux + _ob);        Reg::Add(e0, f0, e0, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (o0, a0, m128); Reg::LoadAlign(f1, _aux + _ob + 64u);  Reg::Add(o0, f1, o0, m64);
        Reg::Cast<float, half, kF16ToF32Even>(e1, a1, m128); Reg::LoadAlign(f0, _aux + _ob + 128u); Reg::Add(e1, f0, e1, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (o1, a1, m128); Reg::LoadAlign(f1, _aux + _ob + 192u); Reg::Add(o1, f1, o1, m64);
        Reg::Max(l, e0, o0, m64); Reg::Max(r, e1, o1, m64); Reg::Max(l, l, r, m64);
        Reg::Reduce<Reg::ReduceType::MAX>(pk, l, m64);
        Reg::LoadAlign(curV, _hf + static_cast<uint32_t>(_t) * 16u);
        Reg::Compare<float, CMPMODE::GT>(gt, pk, curV, m1);
        Reg::Duplicate(r, pk, m64);
        Reg::Arange<float>(id, 0.0f);
        Reg::Muls(id, id, 2.0f, m64);
        Reg::Adds(id, id, tileBase + 129.0f, m64);
        Reg::Compare<float, CMPMODE::EQ>(eq, o1, r, m64); Reg::Select(l, id, sent, eq);
        Reg::Adds(id, id, -1.0f, m64);
        Reg::Compare<float, CMPMODE::EQ>(eq, e1, r, m64); Reg::Select(l, id, l, eq);
        Reg::Adds(id, id, -127.0f, m64);
        Reg::Compare<float, CMPMODE::EQ>(eq, o0, r, m64); Reg::Select(l, id, l, eq);
        Reg::Adds(id, id, -1.0f, m64);
        Reg::Compare<float, CMPMODE::EQ>(eq, e0, r, m64); Reg::Select(l, id, l, eq);
        Reg::Reduce<Reg::ReduceType::MIN>(r, l, m64);
        Reg::LoadAlign(curT, _hf + static_cast<uint32_t>(_t) * 16u + 8u);
        Reg::Select(curV, pk, curV, gt);
        Reg::Select(curT, r,  curT, gt);
        Reg::StoreAlign(_hf + static_cast<uint32_t>(_t) * 16u,      curV, m1);
        Reg::StoreAlign(_hf + static_cast<uint32_t>(_t) * 16u + 8u, curT, m1);
    }
}

__simd_vf__ inline void VfStoreLogits(__ubuf__ half* _pb, __ubuf__ half* _sb, __ubuf__ float* _aux, __ubuf__ float* _hf, __ubuf__ float* _out) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> s00, s01, s02, s03, s10, s11, s12, s13, a0, a1, p0, p1;
    Reg::RegTensor<float> e0, o0, e1, o1, f0, f1, xsV;
    Reg::LoadAlign(s00, _sb);        Reg::LoadAlign(s10, _sb + 128u);
    Reg::LoadAlign(s01, _sb + 256u); Reg::LoadAlign(s11, _sb + 384u);
    Reg::LoadAlign(s02, _sb + 512u); Reg::LoadAlign(s12, _sb + 640u);
    Reg::LoadAlign(s03, _sb + 768u); Reg::LoadAlign(s13, _sb + 896u);
    #pragma nounroll
    for (uint16_t _t = 0; _t < 4; ++_t) {
        uint32_t _tb = static_cast<uint32_t>(_t) * 1024u;
        uint32_t _ob = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(xsV, _hf + static_cast<uint32_t>(_t) * 64u);
        Reg::LoadAlign(p0, _pb + _tb);        Reg::Mul(a0, p0, s00, m128);
        Reg::LoadAlign(p1, _pb + _tb + 128u); Reg::Mul(a1, p1, s10, m128);
        Reg::LoadAlign(p0, _pb + _tb + 256u); Reg::Mula(a0, p0, s01, m128);
        Reg::LoadAlign(p1, _pb + _tb + 384u); Reg::Mula(a1, p1, s11, m128);
        Reg::LoadAlign(p0, _pb + _tb + 512u); Reg::Mula(a0, p0, s02, m128);
        Reg::LoadAlign(p1, _pb + _tb + 640u); Reg::Mula(a1, p1, s12, m128);
        Reg::LoadAlign(p0, _pb + _tb + 768u); Reg::Mula(a0, p0, s03, m128);
        Reg::LoadAlign(p1, _pb + _tb + 896u); Reg::Mula(a1, p1, s13, m128);
        Reg::Cast<float, half, kF16ToF32Even>(e0, a0, m128); Reg::LoadAlign(f0, _aux + _ob);        Reg::Add(e0, f0, e0, m64); Reg::Mul(e0, e0, xsV, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (o0, a0, m128); Reg::LoadAlign(f1, _aux + _ob + 64u);  Reg::Add(o0, f1, o0, m64); Reg::Mul(o0, o0, xsV, m64);
        Reg::Interleave(f0, f1, e0, o0);
        Reg::StoreAlign(_out + _ob, f0, m64); Reg::StoreAlign(_out + _ob + 64u, f1, m64);
        Reg::Cast<float, half, kF16ToF32Even>(e1, a1, m128); Reg::LoadAlign(f0, _aux + _ob + 128u); Reg::Add(e1, f0, e1, m64); Reg::Mul(e1, e1, xsV, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (o1, a1, m128); Reg::LoadAlign(f1, _aux + _ob + 192u); Reg::Add(o1, f1, o1, m64); Reg::Mul(o1, o1, xsV, m64);
        Reg::Interleave(f0, f1, e1, o1);
        Reg::StoreAlign(_out + _ob + 128u, f0, m64); Reg::StoreAlign(_out + _ob + 192u, f1, m64);
    }
}

__simd_vf__ inline void VfInitMixRowsH(__ubuf__ half* _pb, __ubuf__ half* _xn, __ubuf__ half* _sb, __ubuf__ float* _sn, __ubuf__ float* _dst, uint16_t _S16) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> sh0, sh1, ph0, ph1, xh0, xh1;
    Reg::RegTensor<float> s0e, s0o, s1e, s1o, u0, x0;
    Reg::LoadAlign(sh0, _sb);        Reg::LoadAlign(sh1, _sb + 128u);
    Reg::Cast<float, half, kF16ToF32Even>(s0e, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s0o, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Even>(s1e, sh1, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s1o, sh1, m128);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        float _sc = _sn[_t];
        uint32_t o = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(ph0, _pb + o);        Reg::LoadAlign(xh0, _xn + o);
        Reg::Cast<float, half, kF16ToF32Even>(u0, ph0, m128); Reg::Mul(u0, u0, s0e, m64); Reg::Muls(u0, u0, _sc, m64);
        Reg::Maxs(u0, u0, -40.0f, m64);      Reg::Mins(u0, u0, 40.0f, m64); Reg::Exp(u0, u0, m64); Reg::Adds(u0, u0, 1.0f, m64);
        Reg::Cast<float, half, kF16ToF32Even>(x0, xh0, m128); Reg::Div(u0, x0, u0, m64); Reg::Muls(u0, u0, 0.25f, m64); Reg::StoreAlign(_dst + o, u0, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (u0, ph0, m128); Reg::Mul(u0, u0, s0o, m64); Reg::Muls(u0, u0, _sc, m64);
        Reg::Maxs(u0, u0, -40.0f, m64);      Reg::Mins(u0, u0, 40.0f, m64); Reg::Exp(u0, u0, m64); Reg::Adds(u0, u0, 1.0f, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (x0, xh0, m128); Reg::Div(u0, x0, u0, m64); Reg::Muls(u0, u0, 0.25f, m64); Reg::StoreAlign(_dst + o + 64u, u0, m64);
        Reg::LoadAlign(ph1, _pb + o + 128u); Reg::LoadAlign(xh1, _xn + o + 128u);
        Reg::Cast<float, half, kF16ToF32Even>(u0, ph1, m128); Reg::Mul(u0, u0, s1e, m64); Reg::Muls(u0, u0, _sc, m64);
        Reg::Maxs(u0, u0, -40.0f, m64);      Reg::Mins(u0, u0, 40.0f, m64); Reg::Exp(u0, u0, m64); Reg::Adds(u0, u0, 1.0f, m64);
        Reg::Cast<float, half, kF16ToF32Even>(x0, xh1, m128); Reg::Div(u0, x0, u0, m64); Reg::Muls(u0, u0, 0.25f, m64); Reg::StoreAlign(_dst + o + 128u, u0, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (u0, ph1, m128); Reg::Mul(u0, u0, s1o, m64); Reg::Muls(u0, u0, _sc, m64);
        Reg::Maxs(u0, u0, -40.0f, m64);      Reg::Mins(u0, u0, 40.0f, m64); Reg::Exp(u0, u0, m64); Reg::Adds(u0, u0, 1.0f, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (x0, xh1, m128); Reg::Div(u0, x0, u0, m64); Reg::Muls(u0, u0, 0.25f, m64); Reg::StoreAlign(_dst + o + 192u, u0, m64);
    }
}

__simd_vf__ inline void VfAccMixRowsH(__ubuf__ half* _pb, __ubuf__ half* _xn, __ubuf__ half* _sb, __ubuf__ float* _sn, __ubuf__ float* _dst, uint16_t _S16) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> sh0, sh1, ph0, ph1, xh0, xh1;
    Reg::RegTensor<float> s0e, s0o, s1e, s1o, u0, x0, a0;
    Reg::LoadAlign(sh0, _sb);        Reg::LoadAlign(sh1, _sb + 128u);
    Reg::Cast<float, half, kF16ToF32Even>(s0e, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s0o, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Even>(s1e, sh1, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s1o, sh1, m128);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        float _sc = _sn[_t];
        uint32_t o = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(ph0, _pb + o);        Reg::LoadAlign(xh0, _xn + o);
        Reg::Cast<float, half, kF16ToF32Even>(u0, ph0, m128); Reg::Mul(u0, u0, s0e, m64); Reg::Muls(u0, u0, _sc, m64);
        Reg::Maxs(u0, u0, -40.0f, m64);      Reg::Mins(u0, u0, 40.0f, m64); Reg::Exp(u0, u0, m64); Reg::Adds(u0, u0, 1.0f, m64);
        Reg::Cast<float, half, kF16ToF32Even>(x0, xh0, m128); Reg::Div(u0, x0, u0, m64); Reg::LoadAlign(a0, _dst + o);        Reg::Axpy(a0, u0, 0.25f, m64); Reg::StoreAlign(_dst + o, a0, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (u0, ph0, m128); Reg::Mul(u0, u0, s0o, m64); Reg::Muls(u0, u0, _sc, m64);
        Reg::Maxs(u0, u0, -40.0f, m64);      Reg::Mins(u0, u0, 40.0f, m64); Reg::Exp(u0, u0, m64); Reg::Adds(u0, u0, 1.0f, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (x0, xh0, m128); Reg::Div(u0, x0, u0, m64); Reg::LoadAlign(a0, _dst + o + 64u);  Reg::Axpy(a0, u0, 0.25f, m64); Reg::StoreAlign(_dst + o + 64u, a0, m64);
        Reg::LoadAlign(ph1, _pb + o + 128u); Reg::LoadAlign(xh1, _xn + o + 128u);
        Reg::Cast<float, half, kF16ToF32Even>(u0, ph1, m128); Reg::Mul(u0, u0, s1e, m64); Reg::Muls(u0, u0, _sc, m64);
        Reg::Maxs(u0, u0, -40.0f, m64);      Reg::Mins(u0, u0, 40.0f, m64); Reg::Exp(u0, u0, m64); Reg::Adds(u0, u0, 1.0f, m64);
        Reg::Cast<float, half, kF16ToF32Even>(x0, xh1, m128); Reg::Div(u0, x0, u0, m64); Reg::LoadAlign(a0, _dst + o + 128u); Reg::Axpy(a0, u0, 0.25f, m64); Reg::StoreAlign(_dst + o + 128u, a0, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (u0, ph1, m128); Reg::Mul(u0, u0, s1o, m64); Reg::Muls(u0, u0, _sc, m64);
        Reg::Maxs(u0, u0, -40.0f, m64);      Reg::Mins(u0, u0, 40.0f, m64); Reg::Exp(u0, u0, m64); Reg::Adds(u0, u0, 1.0f, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (x0, xh1, m128); Reg::Div(u0, x0, u0, m64); Reg::LoadAlign(a0, _dst + o + 192u); Reg::Axpy(a0, u0, 0.25f, m64); Reg::StoreAlign(_dst + o + 192u, a0, m64);
    }
}

__simd_vf__ inline void VfAccMixRowsInterleaveH(__ubuf__ half* _pb, __ubuf__ half* _xn, __ubuf__ half* _sb, __ubuf__ float* _sn, __ubuf__ float* _dst, uint16_t _S16) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> sh0, sh1, ph0, ph1, xh0, xh1;
    Reg::RegTensor<float> s0e, s0o, s1e, s1o, u0, x0, a0, a1, q0, q1;
    Reg::LoadAlign(sh0, _sb);        Reg::LoadAlign(sh1, _sb + 128u);
    Reg::Cast<float, half, kF16ToF32Even>(s0e, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s0o, sh0, m128);
    Reg::Cast<float, half, kF16ToF32Even>(s1e, sh1, m128);
    Reg::Cast<float, half, kF16ToF32Odd> (s1o, sh1, m128);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        float _sc = _sn[_t];
        uint32_t o = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(ph0, _pb + o);        Reg::LoadAlign(xh0, _xn + o);
        Reg::Cast<float, half, kF16ToF32Even>(u0, ph0, m128); Reg::Mul(u0, u0, s0e, m64); Reg::Muls(u0, u0, _sc, m64);
        Reg::Maxs(u0, u0, -40.0f, m64);      Reg::Mins(u0, u0, 40.0f, m64); Reg::Exp(u0, u0, m64); Reg::Adds(u0, u0, 1.0f, m64);
        Reg::Cast<float, half, kF16ToF32Even>(x0, xh0, m128); Reg::Div(u0, x0, u0, m64); Reg::LoadAlign(a0, _dst + o);       Reg::Axpy(a0, u0, 0.25f, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (u0, ph0, m128); Reg::Mul(u0, u0, s0o, m64); Reg::Muls(u0, u0, _sc, m64);
        Reg::Maxs(u0, u0, -40.0f, m64);      Reg::Mins(u0, u0, 40.0f, m64); Reg::Exp(u0, u0, m64); Reg::Adds(u0, u0, 1.0f, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (x0, xh0, m128); Reg::Div(u0, x0, u0, m64); Reg::LoadAlign(a1, _dst + o + 64u); Reg::Axpy(a1, u0, 0.25f, m64);
        Reg::Interleave(q0, q1, a0, a1);
        Reg::StoreAlign(_dst + o, q0, m64);  Reg::StoreAlign(_dst + o + 64u, q1, m64);
        Reg::LoadAlign(ph1, _pb + o + 128u); Reg::LoadAlign(xh1, _xn + o + 128u);
        Reg::Cast<float, half, kF16ToF32Even>(u0, ph1, m128); Reg::Mul(u0, u0, s1e, m64); Reg::Muls(u0, u0, _sc, m64);
        Reg::Maxs(u0, u0, -40.0f, m64);      Reg::Mins(u0, u0, 40.0f, m64); Reg::Exp(u0, u0, m64); Reg::Adds(u0, u0, 1.0f, m64);
        Reg::Cast<float, half, kF16ToF32Even>(x0, xh1, m128); Reg::Div(u0, x0, u0, m64); Reg::LoadAlign(a0, _dst + o + 128u); Reg::Axpy(a0, u0, 0.25f, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (u0, ph1, m128); Reg::Mul(u0, u0, s1o, m64); Reg::Muls(u0, u0, _sc, m64);
        Reg::Maxs(u0, u0, -40.0f, m64);      Reg::Mins(u0, u0, 40.0f, m64); Reg::Exp(u0, u0, m64); Reg::Adds(u0, u0, 1.0f, m64);
        Reg::Cast<float, half, kF16ToF32Odd> (x0, xh1, m128); Reg::Div(u0, x0, u0, m64); Reg::LoadAlign(a1, _dst + o + 192u); Reg::Axpy(a1, u0, 0.25f, m64);
        Reg::Interleave(q0, q1, a0, a1);
        Reg::StoreAlign(_dst + o + 128u, q0, m64); Reg::StoreAlign(_dst + o + 192u, q1, m64);
    }
}

__simd_vf__ inline void VfInitMixRows(__ubuf__ float* _pb, __ubuf__ float* _xn, __ubuf__ float* _sb, __ubuf__ float* _sn, __ubuf__ float* _dst, uint16_t _S16) {
    uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
    Reg::RegTensor<float> s0, s1, s2, s3, u0, u1, u2, u3, x0;
    Reg::LoadAlign(s0, _sb); Reg::LoadAlign(s1, _sb + 64u); Reg::LoadAlign(s2, _sb + 128u); Reg::LoadAlign(s3, _sb + 192u);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        float _sc = _sn[_t];
        uint32_t o = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(u0, _pb + o);        Reg::Mul(u0, u0, s0, m64); Reg::Muls(u0, u0, _sc, m64);
        Reg::Maxs(u0, u0, -40.0f, m64);     Reg::Mins(u0, u0, 40.0f, m64); Reg::Exp(u0, u0, m64); Reg::Adds(u0, u0, 1.0f, m64);
        Reg::LoadAlign(x0, _xn + o);        Reg::Div(u0, x0, u0, m64); Reg::Muls(u0, u0, 0.25f, m64); Reg::StoreAlign(_dst + o, u0, m64);
        Reg::LoadAlign(u1, _pb + o + 64u);  Reg::Mul(u1, u1, s1, m64); Reg::Muls(u1, u1, _sc, m64);
        Reg::Maxs(u1, u1, -40.0f, m64);     Reg::Mins(u1, u1, 40.0f, m64); Reg::Exp(u1, u1, m64); Reg::Adds(u1, u1, 1.0f, m64);
        Reg::LoadAlign(x0, _xn + o + 64u);  Reg::Div(u1, x0, u1, m64); Reg::Muls(u1, u1, 0.25f, m64); Reg::StoreAlign(_dst + o + 64u, u1, m64);
        Reg::LoadAlign(u2, _pb + o + 128u); Reg::Mul(u2, u2, s2, m64); Reg::Muls(u2, u2, _sc, m64);
        Reg::Maxs(u2, u2, -40.0f, m64);     Reg::Mins(u2, u2, 40.0f, m64); Reg::Exp(u2, u2, m64); Reg::Adds(u2, u2, 1.0f, m64);
        Reg::LoadAlign(x0, _xn + o + 128u); Reg::Div(u2, x0, u2, m64); Reg::Muls(u2, u2, 0.25f, m64); Reg::StoreAlign(_dst + o + 128u, u2, m64);
        Reg::LoadAlign(u3, _pb + o + 192u); Reg::Mul(u3, u3, s3, m64); Reg::Muls(u3, u3, _sc, m64);
        Reg::Maxs(u3, u3, -40.0f, m64);     Reg::Mins(u3, u3, 40.0f, m64); Reg::Exp(u3, u3, m64); Reg::Adds(u3, u3, 1.0f, m64);
        Reg::LoadAlign(x0, _xn + o + 192u); Reg::Div(u3, x0, u3, m64); Reg::Muls(u3, u3, 0.25f, m64); Reg::StoreAlign(_dst + o + 192u, u3, m64);
    }
}

__simd_vf__ inline void VfAccMixRows(__ubuf__ float* _pb, __ubuf__ float* _xn, __ubuf__ float* _sb, __ubuf__ float* _sn, __ubuf__ float* _dst, uint16_t _S16) {
    uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
    Reg::RegTensor<float> s0, s1, s2, s3, u0, u1, u2, u3, x0, a0;
    Reg::LoadAlign(s0, _sb); Reg::LoadAlign(s1, _sb + 64u); Reg::LoadAlign(s2, _sb + 128u); Reg::LoadAlign(s3, _sb + 192u);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        float _sc = _sn[_t];
        uint32_t o = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(u0, _pb + o);        Reg::Mul(u0, u0, s0, m64); Reg::Muls(u0, u0, _sc, m64);
        Reg::Maxs(u0, u0, -40.0f, m64);     Reg::Mins(u0, u0, 40.0f, m64); Reg::Exp(u0, u0, m64); Reg::Adds(u0, u0, 1.0f, m64);
        Reg::LoadAlign(x0, _xn + o);        Reg::Div(u0, x0, u0, m64); Reg::LoadAlign(a0, _dst + o);        Reg::Axpy(a0, u0, 0.25f, m64); Reg::StoreAlign(_dst + o, a0, m64);
        Reg::LoadAlign(u1, _pb + o + 64u);  Reg::Mul(u1, u1, s1, m64); Reg::Muls(u1, u1, _sc, m64);
        Reg::Maxs(u1, u1, -40.0f, m64);     Reg::Mins(u1, u1, 40.0f, m64); Reg::Exp(u1, u1, m64); Reg::Adds(u1, u1, 1.0f, m64);
        Reg::LoadAlign(x0, _xn + o + 64u);  Reg::Div(u1, x0, u1, m64); Reg::LoadAlign(a0, _dst + o + 64u);  Reg::Axpy(a0, u1, 0.25f, m64); Reg::StoreAlign(_dst + o + 64u, a0, m64);
        Reg::LoadAlign(u2, _pb + o + 128u); Reg::Mul(u2, u2, s2, m64); Reg::Muls(u2, u2, _sc, m64);
        Reg::Maxs(u2, u2, -40.0f, m64);     Reg::Mins(u2, u2, 40.0f, m64); Reg::Exp(u2, u2, m64); Reg::Adds(u2, u2, 1.0f, m64);
        Reg::LoadAlign(x0, _xn + o + 128u); Reg::Div(u2, x0, u2, m64); Reg::LoadAlign(a0, _dst + o + 128u); Reg::Axpy(a0, u2, 0.25f, m64); Reg::StoreAlign(_dst + o + 128u, a0, m64);
        Reg::LoadAlign(u3, _pb + o + 192u); Reg::Mul(u3, u3, s3, m64); Reg::Muls(u3, u3, _sc, m64);
        Reg::Maxs(u3, u3, -40.0f, m64);     Reg::Mins(u3, u3, 40.0f, m64); Reg::Exp(u3, u3, m64); Reg::Adds(u3, u3, 1.0f, m64);
        Reg::LoadAlign(x0, _xn + o + 192u); Reg::Div(u3, x0, u3, m64); Reg::LoadAlign(a0, _dst + o + 192u); Reg::Axpy(a0, u3, 0.25f, m64); Reg::StoreAlign(_dst + o + 192u, a0, m64);
    }
}

__simd_vf__ inline void VfInitShared(__ubuf__ float* _pf, __ubuf__ float* _sf, __ubuf__ float* _hf, uint16_t _S16) {
    uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
    Reg::RegTensor<float> s0, s1, s2, s3, p0, p1, p2, p3;
    Reg::LoadAlign(s0, _sf); Reg::LoadAlign(s1, _sf + 64u); Reg::LoadAlign(s2, _sf + 128u); Reg::LoadAlign(s3, _sf + 192u);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        uint32_t op = static_cast<uint32_t>(_t) * 256u;
        uint32_t oh = static_cast<uint32_t>(_t) * 1024u;
        Reg::LoadAlign(p0, _pf + op);        Reg::Mul(p0, p0, s0, m64); Reg::StoreAlign(_hf + oh,        p0, m64);
        Reg::LoadAlign(p1, _pf + op + 64u);  Reg::Mul(p1, p1, s1, m64); Reg::StoreAlign(_hf + oh + 64u,  p1, m64);
        Reg::LoadAlign(p2, _pf + op + 128u); Reg::Mul(p2, p2, s2, m64); Reg::StoreAlign(_hf + oh + 128u, p2, m64);
        Reg::LoadAlign(p3, _pf + op + 192u); Reg::Mul(p3, p3, s3, m64); Reg::StoreAlign(_hf + oh + 192u, p3, m64);
    }
}

__simd_vf__ inline void VfAccShared(__ubuf__ float* _pf, __ubuf__ float* _sf, __ubuf__ float* _hf, uint16_t _S16) {
    uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
    Reg::RegTensor<float> s0, s1, s2, s3, p0, p1, p2, p3, a0, a1, a2, a3;
    Reg::LoadAlign(s0, _sf); Reg::LoadAlign(s1, _sf + 64u); Reg::LoadAlign(s2, _sf + 128u); Reg::LoadAlign(s3, _sf + 192u);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        uint32_t op = static_cast<uint32_t>(_t) * 256u;
        uint32_t oh = static_cast<uint32_t>(_t) * 1024u;
        Reg::LoadAlign(a0, _hf + oh);        Reg::LoadAlign(p0, _pf + op);        Reg::Mula(a0, p0, s0, m64); Reg::StoreAlign(_hf + oh,        a0, m64);
        Reg::LoadAlign(a1, _hf + oh + 64u);  Reg::LoadAlign(p1, _pf + op + 64u);  Reg::Mula(a1, p1, s1, m64); Reg::StoreAlign(_hf + oh + 64u,  a1, m64);
        Reg::LoadAlign(a2, _hf + oh + 128u); Reg::LoadAlign(p2, _pf + op + 128u); Reg::Mula(a2, p2, s2, m64); Reg::StoreAlign(_hf + oh + 128u, a2, m64);
        Reg::LoadAlign(a3, _hf + oh + 192u); Reg::LoadAlign(p3, _pf + op + 192u); Reg::Mula(a3, p3, s3, m64); Reg::StoreAlign(_hf + oh + 192u, a3, m64);
    }
}

__simd_vf__ inline void VfInitSharedTile(__ubuf__ float* _pf, __ubuf__ float* _sf, __ubuf__ float* _hf, uint16_t _S16) {
    uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
    Reg::RegTensor<float> s0, s1, s2, s3, p0, p1, p2, p3;
    Reg::LoadAlign(s0, _sf); Reg::LoadAlign(s1, _sf + 64u); Reg::LoadAlign(s2, _sf + 128u); Reg::LoadAlign(s3, _sf + 192u);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        uint32_t o = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(p0, _pf + o);        Reg::Mul(p0, p0, s0, m64); Reg::StoreAlign(_hf + o,        p0, m64);
        Reg::LoadAlign(p1, _pf + o + 64u);  Reg::Mul(p1, p1, s1, m64); Reg::StoreAlign(_hf + o + 64u,  p1, m64);
        Reg::LoadAlign(p2, _pf + o + 128u); Reg::Mul(p2, p2, s2, m64); Reg::StoreAlign(_hf + o + 128u, p2, m64);
        Reg::LoadAlign(p3, _pf + o + 192u); Reg::Mul(p3, p3, s3, m64); Reg::StoreAlign(_hf + o + 192u, p3, m64);
    }
}

__simd_vf__ inline void VfAccSharedTile(__ubuf__ float* _pf, __ubuf__ float* _sf, __ubuf__ float* _hf, uint16_t _S16) {
    uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
    Reg::RegTensor<float> s0, s1, s2, s3, p0, p1, p2, p3, a0, a1, a2, a3;
    Reg::LoadAlign(s0, _sf); Reg::LoadAlign(s1, _sf + 64u); Reg::LoadAlign(s2, _sf + 128u); Reg::LoadAlign(s3, _sf + 192u);
    #pragma nounroll
    for (uint16_t _t = 0; _t < _S16; ++_t) {
        uint32_t o = static_cast<uint32_t>(_t) * 256u;
        Reg::LoadAlign(a0, _hf + o);        Reg::LoadAlign(p0, _pf + o);        Reg::Mula(a0, p0, s0, m64); Reg::StoreAlign(_hf + o,        a0, m64);
        Reg::LoadAlign(a1, _hf + o + 64u);  Reg::LoadAlign(p1, _pf + o + 64u);  Reg::Mula(a1, p1, s1, m64); Reg::StoreAlign(_hf + o + 64u,  a1, m64);
        Reg::LoadAlign(a2, _hf + o + 128u); Reg::LoadAlign(p2, _pf + o + 128u); Reg::Mula(a2, p2, s2, m64); Reg::StoreAlign(_hf + o + 128u, a2, m64);
        Reg::LoadAlign(a3, _hf + o + 192u); Reg::LoadAlign(p3, _pf + o + 192u); Reg::Mula(a3, p3, s3, m64); Reg::StoreAlign(_hf + o + 192u, a3, m64);
    }
}
#endif
