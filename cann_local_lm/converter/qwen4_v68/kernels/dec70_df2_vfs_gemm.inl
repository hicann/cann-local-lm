
// ---- v6 Clean BF16 Bank Exact Byte Offsets (supports Hybrid v2 [flags&4==0] & All-W8 [flags&4!=0]) ----
static constexpr uint64_t DF2_W8_CHUNK      = 132096ULL;   // 1 K=512 span (128K W8 + 1K S)
static constexpr uint64_t DF2_W4_CHUNK      = 135168ULL;   // 2 K=512 spans (128K W4 + 4K S/M)

static constexpr uint64_t DF2_BOFF_FC       = 0ULL;        // W8_G256: N=2048(8t), K=10240(20sp) -> 21,135,360 B
static constexpr uint64_t DF2_BOFF_SEL      = 21135360ULL; // W8_G256: N=256(1t),  K=2048(4sp)   ->    528,384 B

// Per-layer W8_G256 layout (L0 always; L1..L4 when flags & 4u = All-W8!)
static constexpr uint64_t DF2_L0_BASE       = 21663744ULL;
static constexpr uint64_t DF2_W8_LSTRIDE    = 49668096ULL; // 376 x 132,096 B
static constexpr uint64_t DF2_W8_ACONVP     = 0ULL;
static constexpr uint64_t DF2_W8_Q          = 1056768ULL;
static constexpr uint64_t DF2_W8_K          = 5283840ULL;
static constexpr uint64_t DF2_W8_V          = 5812224ULL;
static constexpr uint64_t DF2_W8_O          = 6340608ULL;
static constexpr uint64_t DF2_W8_FCONVP     = 10567680ULL;
static constexpr uint64_t DF2_W8_GATE       = 11624448ULL;
static constexpr uint64_t DF2_W8_UP         = 24305664ULL;
static constexpr uint64_t DF2_W8_DOWN       = 36986880ULL;

// Hybrid v2 Layers 1..4 (flags & 4u == 0: conv_proj = W8, rest = clean BF16 -> MSE-clipped AW4)
static constexpr uint64_t DF2_L1_BASE       = 71331840ULL; // 21,663,744 + 49,668,096
static constexpr uint64_t DF2_L14_STRIDE    = 26443776ULL;
static constexpr uint64_t DF2_L14_ACONVP    = 0ULL;
static constexpr uint64_t DF2_L14_Q         = 1056768ULL;
static constexpr uint64_t DF2_L14_K         = 3219456ULL;
static constexpr uint64_t DF2_L14_V         = 3489792ULL;
static constexpr uint64_t DF2_L14_O         = 3760128ULL;
static constexpr uint64_t DF2_L14_FCONVP    = 5922816ULL;
static constexpr uint64_t DF2_L14_GATE      = 6979584ULL;
static constexpr uint64_t DF2_L14_UP        = 13467648ULL;
static constexpr uint64_t DF2_L14_DOWN      = 19955712ULL;

// ---- v65 t00574080 Uniform AW4_G128 Bank (flags & 8u: 147,574,784 B = 140.738 MiB) ----
static constexpr uint64_t DF2_AW4G128_CHUNK = 139264ULL;    // 2 K=512 spans (128K W4 + 4K S*512 + 4K M)
static constexpr uint64_t DF2_T57_BOFF_FC   = 0ULL;         // AW4_G128: N=2048(8t), K=10240(20sp) -> 80 ch = 11,141,120 B
static constexpr uint64_t DF2_T57_BOFF_SEL  = 11141120ULL;  // W8_G256:  N=256(1t),  K=2048(4sp)   ->  4 ch =    528,384 B
static constexpr uint64_t DF2_T57_L0_BASE   = 11669504ULL;  // 11,141,120 + 528,384
static constexpr uint64_t DF2_T57_LSTRIDE   = 27181056ULL;  // Uniform for ALL L0..L4
static constexpr uint64_t DF2_T57_OFF_ACONVP= 0ULL;         // W8_G256:  N=512(2t),  K=2048(4sp) ->  8 ch = 1,056,768 B
static constexpr uint64_t DF2_T57_OFF_Q     = 1056768ULL;   // AW4_G128: N=2048(8t), K=2048(4sp) -> 16 ch = 2,228,224 B
static constexpr uint64_t DF2_T57_OFF_K     = 3284992ULL;   // AW4_G128: N=256(1t),  K=2048(4sp) ->  2 ch =   278,528 B
static constexpr uint64_t DF2_T57_OFF_V     = 3563520ULL;   // AW4_G128: N=256(1t),  K=2048(4sp) ->  2 ch =   278,528 B
static constexpr uint64_t DF2_T57_OFF_O     = 3842048ULL;   // AW4_G128: N=2048(8t), K=2048(4sp) -> 16 ch = 2,228,224 B
static constexpr uint64_t DF2_T57_OFF_FCONVP= 6070272ULL;   // W8_G256:  N=512(2t),  K=2048(4sp) ->  8 ch = 1,056,768 B
static constexpr uint64_t DF2_T57_OFF_GATE  = 7127040ULL;   // AW4_G128: N=6144(24t),K=2048(4sp) -> 48 ch = 6,684,672 B
static constexpr uint64_t DF2_T57_OFF_UP    = 13811712ULL;  // AW4_G128: N=6144(24t),K=2048(4sp) -> 48 ch = 6,684,672 B
static constexpr uint64_t DF2_T57_OFF_DOWN  = 20496384ULL;  // AW4_G128: N=2048(8t), K=6144(12sp)-> 48 ch = 6,684,672 B

// ---- Aux FP32 float offsets (df2_real_fp32_aux.bin, 107,776 floats) ----
static constexpr uint32_t DF2_AUX_ENC_NORM  = 0u;
static constexpr uint32_t DF2_AUX_OUT_NORM  = 2048u;
static constexpr uint32_t DF2_AUX_L0        = 4096u;
static constexpr uint32_t DF2_AUX_LSTRIDE   = 20736u;
static constexpr uint32_t DF2_AUX_ANORM     = 0u;
static constexpr uint32_t DF2_AUX_QNORM     = 2048u;
static constexpr uint32_t DF2_AUX_KNORM     = 2176u;
static constexpr uint32_t DF2_AUX_ACONVB    = 2304u;
static constexpr uint32_t DF2_AUX_FNORM     = 10496u;
static constexpr uint32_t DF2_AUX_FCONVB    = 12544u;

// ---- State + Scratch layout inside 16 MiB state_kv (4,194,304 floats) ----
static constexpr uint32_t DF2_KV_WIN        = 2048u;
static constexpr uint32_t DF2_KV_MASK       = 2047u;
static constexpr uint32_t DF2_STATE_FLOATS  = 4194304u;
static constexpr uint32_t DF2_SCR_RES       = 2621440u;
static constexpr uint32_t DF2_SCR_X         = 2637824u;
static constexpr uint32_t DF2_SCR_COEF      = 2654208u;
static constexpr uint32_t DF2_SCR_CONVX     = 2658304u;
static constexpr uint32_t DF2_SCR_Q         = 2674688u;
static constexpr uint32_t DF2_SCR_K         = 2691072u;
static constexpr uint32_t DF2_SCR_V         = 2693120u;
static constexpr uint32_t DF2_SCR_ATTNO     = 2695168u;
static constexpr uint32_t DF2_SCR_OPROJ     = 2711552u;
static constexpr uint32_t DF2_SCR_GATE      = 2727936u;
static constexpr uint32_t DF2_SCR_UP        = 2777088u;
static constexpr uint32_t DF2_SCR_DOWN      = 2875392u;
static constexpr uint32_t DF2_SCR_CTX_CAT   = 2891776u;
static constexpr uint32_t DF2_SCR_CTX_H     = 2973696u;
static constexpr uint32_t DF2_SCR_HFINAL    = 2990080u;
static constexpr uint32_t DF2_SCR_SEL       = 3006464u;
static constexpr uint32_t DF2_SCR_ROPE      = 3010560u; // 8 * 128 floats (cos[64], sin[64] per pos)
static constexpr uint32_t DF2_SCR_LOC_K_H   = 6029312u; // half offset (float 3014656): 8*256 halfs
static constexpr uint32_t DF2_SCR_LOC_V_H   = 6031360u; // half offset (float 3015680): 8*256 halfs
// Stage D2 Mega-OMC mailbox & zero-ION output tail inside df2::ReservedTail (3,027,008 .. 4,194,303):
static constexpr uint32_t DF2_MEGA_TX         = 3027008u; // 16 floats (64 B): L40 -> CPU doorbell
static constexpr uint32_t DF2_MEGA_RX         = 3027024u; // 16 floats (64 B): CPU -> NPU anchor-ready
static constexpr uint32_t DF2_MEGA_MASK_EMB   = 3027040u; // 2048 floats (8 KiB): pre-staged [MASK]
static constexpr uint32_t DF2_MEGA_ANCHOR_EMB = 3029088u; // 2048 floats (8 KiB): per-step anchor emb
static constexpr uint32_t DF2_MEGA_YOUT       = 3031136u; // 2368 floats (9472 B): maps gY[16384..18751]
// Issue #13 FreeLong L23->L36->L39 async sideband inside df2::ReservedTail (18.5 KiB):
static constexpr uint32_t DF2_FL_L23_DOORBELL = 3033600u; // 16 words (64 B): [tag, safeBlkEnd, startPos, S]
static constexpr uint32_t DF2_FL_L36_DOORBELL = 3033616u; // 16 words (64 B): [tag, 0x36, startPos, S]
static constexpr uint32_t DF2_FL_L23_SCORES   = 3033632u; // 4608 floats (18 KiB): L23 QSA Indexer block scores
static constexpr uint32_t DF2_FLAG_FREELONG_TRUNC = 256u;

// ---- Fused dav-l300 __simd_vf__ Micro-Kernels (1 VF launch instead of 16..512!) ----
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
__simd_vf__ inline void VfDrainAW4_F16(
        __ubuf__ half* acc, __ubuf__ half* partial,
        __ubuf__ half* sm, __ubuf__ half* gsumRow,
        __ubuf__ half* scaleRow, uint32_t B, uint32_t initAcc) {
    using RegH = Reg::RegTensor<half>;
    uint32_t cnt = 128u;
    Reg::MaskReg mAll = Reg::UpdateMask<half, RegH::trait>(cnt);
    RegH s0, s1, m0, m1, p0, p1, a0, a1;
    Reg::LoadAlign(s0, sm);
    Reg::LoadAlign(s1, sm + 128u);
    Reg::LoadAlign(m0, sm + 256u);
    Reg::LoadAlign(m1, sm + 384u);
    #pragma nounroll
    for (uint32_t t = 0u; t < B; ++t) {
        half gs = gsumRow[t];
        half sc = scaleRow[t];
        Reg::LoadAlign(p0, partial + t * 256u);
        Reg::LoadAlign(p1, partial + t * 256u + 128u);
        Reg::Mul(p0, p0, s0, mAll);
        Reg::Mul(p1, p1, s1, mAll);
        Reg::Axpy(p0, m0, gs, mAll);
        Reg::Axpy(p1, m1, gs, mAll);
        if (initAcc) {
            Reg::Muls(a0, p0, sc, mAll);
            Reg::Muls(a1, p1, sc, mAll);
        } else {
            Reg::LoadAlign(a0, acc + t * 256u);
            Reg::LoadAlign(a1, acc + t * 256u + 128u);
            Reg::Axpy(a0, p0, sc, mAll);
            Reg::Axpy(a1, p1, sc, mAll);
        }
        Reg::StoreAlign(acc + t * 256u,        a0, mAll);
        Reg::StoreAlign(acc + t * 256u + 128u, a1, mAll);
    }
}

__simd_vf__ inline void VfDrainAW4G128_Pair_F16(
        __ubuf__ half* acc, __ubuf__ half* partial,
        __ubuf__ half* sVec0, __ubuf__ half* mVec0,
        __ubuf__ half* gsumRow0, __ubuf__ half* scaleRow0,
        uint32_t B, uint32_t initAcc) {
    using RegH = Reg::RegTensor<half>;
    uint32_t cnt = 128u;
    Reg::MaskReg mAll = Reg::UpdateMask<half, RegH::trait>(cnt);
    RegH s0a, s0b, m0a, m0b, s1a, s1b, m1a, m1b, p0, p1, a0, a1;
    Reg::LoadAlign(s0a, sVec0);        Reg::LoadAlign(s0b, sVec0 + 128u);
    Reg::LoadAlign(m0a, mVec0);        Reg::LoadAlign(m0b, mVec0 + 128u);
    Reg::LoadAlign(s1a, sVec0 + 256u); Reg::LoadAlign(s1b, sVec0 + 384u);
    Reg::LoadAlign(m1a, mVec0 + 256u); Reg::LoadAlign(m1b, mVec0 + 384u);
    if (initAcc) {
        #pragma nounroll
        for (uint32_t t = 0u; t < B; ++t) {
            half gs0 = gsumRow0[t];
            half sc0 = scaleRow0[t];
            half gs1 = gsumRow0[8u + t];
            half sc1 = scaleRow0[8u + t];
            __ubuf__ half* pt0 = partial + (2u * t) * 256u;
            __ubuf__ half* pt1 = pt0 + 256u;
            Reg::LoadAlign(p0, pt0);        Reg::LoadAlign(p1, pt0 + 128u);
            Reg::Mul(p0, p0, s0a, mAll);    Reg::Mul(p1, p1, s0b, mAll);
            Reg::Axpy(p0, m0a, gs0, mAll);  Reg::Axpy(p1, m0b, gs0, mAll);
            Reg::Muls(a0, p0, sc0, mAll);   Reg::Muls(a1, p1, sc0, mAll);
            Reg::LoadAlign(p0, pt1);        Reg::LoadAlign(p1, pt1 + 128u);
            Reg::Mul(p0, p0, s1a, mAll);    Reg::Mul(p1, p1, s1b, mAll);
            Reg::Axpy(p0, m1a, gs1, mAll);  Reg::Axpy(p1, m1b, gs1, mAll);
            Reg::Axpy(a0, p0, sc1, mAll);   Reg::Axpy(a1, p1, sc1, mAll);
            Reg::StoreAlign(acc + t * 256u,        a0, mAll);
            Reg::StoreAlign(acc + t * 256u + 128u, a1, mAll);
        }
    } else {
        #pragma nounroll
        for (uint32_t t = 0u; t < B; ++t) {
            half gs0 = gsumRow0[t];
            half sc0 = scaleRow0[t];
            half gs1 = gsumRow0[8u + t];
            half sc1 = scaleRow0[8u + t];
            __ubuf__ half* pt0 = partial + (2u * t) * 256u;
            __ubuf__ half* pt1 = pt0 + 256u;
            Reg::LoadAlign(p0, pt0);        Reg::LoadAlign(p1, pt0 + 128u);
            Reg::LoadAlign(a0, acc + t * 256u);
            Reg::LoadAlign(a1, acc + t * 256u + 128u);
            Reg::Mul(p0, p0, s0a, mAll);    Reg::Mul(p1, p1, s0b, mAll);
            Reg::Axpy(p0, m0a, gs0, mAll);  Reg::Axpy(p1, m0b, gs0, mAll);
            Reg::Axpy(a0, p0, sc0, mAll);   Reg::Axpy(a1, p1, sc0, mAll);
            Reg::LoadAlign(p0, pt1);        Reg::LoadAlign(p1, pt1 + 128u);
            Reg::Mul(p0, p0, s1a, mAll);    Reg::Mul(p1, p1, s1b, mAll);
            Reg::Axpy(p0, m1a, gs1, mAll);  Reg::Axpy(p1, m1b, gs1, mAll);
            Reg::Axpy(a0, p0, sc1, mAll);   Reg::Axpy(a1, p1, sc1, mAll);
            Reg::StoreAlign(acc + t * 256u,        a0, mAll);
            Reg::StoreAlign(acc + t * 256u + 128u, a1, mAll);
        }
    }
}

static constexpr Reg::CastTrait kDf2F16ToF32Even{
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait kDf2F16ToF32Odd{
    Reg::RegLayout::ONE,  Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

template <uint32_t kMode>
__simd_vf__ inline void VfAccumAW4G128_Pair_H(
        __ubuf__ float* acc, __ubuf__ half* partialH,
        __ubuf__ half* smPairH, __ubuf__ float* gsumRow0, __ubuf__ float* scaleRow0,
        uint32_t B) {
    uint32_t c128 = 128u, c64 = 64u;
    Reg::MaskReg m128 = Reg::UpdateMask<half>(c128);
    Reg::MaskReg m64  = Reg::UpdateMask<float>(c64);
    Reg::RegTensor<half> sh, mh, p0h, p1h;
    Reg::RegTensor<float> s0e, s0o, m0e, m0o, s1e, s1o, m1e, m1o, pe, po, ae, ao, q0, q1;
    #pragma nounroll
    for (uint32_t h = 0u; h < 2u; ++h) {
        uint32_t ho = h * 128u;
        Reg::LoadAlign(sh, smPairH + ho);
        Reg::Cast<float, half, kDf2F16ToF32Even>(s0e, sh, m128);
        Reg::Cast<float, half, kDf2F16ToF32Odd> (s0o, sh, m128);
        Reg::LoadAlign(mh, smPairH + 512u + ho);
        Reg::Cast<float, half, kDf2F16ToF32Even>(m0e, mh, m128);
        Reg::Cast<float, half, kDf2F16ToF32Odd> (m0o, mh, m128);
        Reg::LoadAlign(sh, smPairH + 256u + ho);
        Reg::Cast<float, half, kDf2F16ToF32Even>(s1e, sh, m128);
        Reg::Cast<float, half, kDf2F16ToF32Odd> (s1o, sh, m128);
        Reg::LoadAlign(mh, smPairH + 768u + ho);
        Reg::Cast<float, half, kDf2F16ToF32Even>(m1e, mh, m128);
        Reg::Cast<float, half, kDf2F16ToF32Odd> (m1o, mh, m128);
        #pragma nounroll
        for (uint32_t t = 0u; t < B; ++t) {
            float gs0 = gsumRow0[t],      sc0 = scaleRow0[t];
            float gs1 = gsumRow0[8u + t], sc1 = scaleRow0[8u + t];
            __ubuf__ half*  pt0 = partialH + (2u * t) * 256u + ho;
            __ubuf__ half*  pt1 = pt0 + 256u;
            __ubuf__ float* at  = acc + t * 256u + ho;
            Reg::LoadAlign(p0h, pt0);
            Reg::Cast<float, half, kDf2F16ToF32Even>(pe, p0h, m128);
            Reg::Cast<float, half, kDf2F16ToF32Odd> (po, p0h, m128);
            Reg::Mul(pe, pe, s0e, m64); Reg::Axpy(pe, m0e, gs0, m64);
            Reg::Mul(po, po, s0o, m64); Reg::Axpy(po, m0o, gs0, m64);
            if constexpr (kMode == 0u) {
                Reg::Muls(ae, pe, sc0, m64);
                Reg::Muls(ao, po, sc0, m64);
            } else {
                Reg::LoadAlign(ae, at);       Reg::Axpy(ae, pe, sc0, m64);
                Reg::LoadAlign(ao, at + 64u); Reg::Axpy(ao, po, sc0, m64);
            }
            Reg::LoadAlign(p1h, pt1);
            Reg::Cast<float, half, kDf2F16ToF32Even>(pe, p1h, m128);
            Reg::Cast<float, half, kDf2F16ToF32Odd> (po, p1h, m128);
            Reg::Mul(pe, pe, s1e, m64); Reg::Axpy(pe, m1e, gs1, m64); Reg::Axpy(ae, pe, sc1, m64);
            Reg::Mul(po, po, s1o, m64); Reg::Axpy(po, m1o, gs1, m64); Reg::Axpy(ao, po, sc1, m64);
            if constexpr (kMode == 2u) {
                Reg::Interleave(q0, q1, ae, ao);
                Reg::StoreAlign(at,       q0, m64);
                Reg::StoreAlign(at + 64u, q1, m64);
            } else {
                Reg::StoreAlign(at,       ae, m64);
                Reg::StoreAlign(at + 64u, ao, m64);
            }
        }
    }
}

__simd_vf__ inline void VfAccumAW4G128_Pair_F32(
        __ubuf__ float* acc, __ubuf__ float* partial,
        __ubuf__ float* sPair, __ubuf__ float* gsumRow0, __ubuf__ float* scaleRow0,
        uint32_t B, uint32_t initAcc) {
    using RegF = Reg::RegTensor<float>;
    uint32_t cnt = 64u;
    Reg::MaskReg mAll = Reg::UpdateMask<float, RegF::trait>(cnt);
    __ubuf__ float* s0Ptr = sPair;
    __ubuf__ float* s1Ptr = sPair + 256u;
    // The second half of the 1024-element workF cast holds the intercepts.
    // One 64-lane slice per iteration avoids spilling VF address registers.
    __ubuf__ float* m0Ptr = sPair + 512u;
    __ubuf__ float* m1Ptr = sPair + 768u;
    RegF s0a, m0a, s1a, m1a, pa, aa;
    #pragma nounroll
    for (uint32_t h = 0u; h < 4u; ++h) {
        uint32_t qo = h * 64u;
        Reg::LoadAlign(s0a, s0Ptr + qo); Reg::LoadAlign(m0a, m0Ptr + qo);
        Reg::LoadAlign(s1a, s1Ptr + qo); Reg::LoadAlign(m1a, m1Ptr + qo);
        #pragma nounroll
        for (uint32_t t = 0u; t < B; ++t) {
            float gs0 = gsumRow0[t],      sc0 = scaleRow0[t];
            float gs1 = gsumRow0[8u + t], sc1 = scaleRow0[8u + t];
            __ubuf__ float* pt0 = partial + (2u * t) * 256u + qo;
            __ubuf__ float* pt1 = pt0 + 256u;
            __ubuf__ float* at  = acc + t * 256u + qo;
            Reg::LoadAlign(pa, pt0);
            Reg::Mul(pa, pa, s0a, mAll);
            Reg::Axpy(pa, m0a, gs0, mAll);
            if (initAcc) {
                Reg::Muls(aa, pa, sc0, mAll);
            } else {
                Reg::LoadAlign(aa, at);
                Reg::Axpy(aa, pa, sc0, mAll);
            }
            Reg::LoadAlign(pa, pt1);
            Reg::Mul(pa, pa, s1a, mAll);
            Reg::Axpy(pa, m1a, gs1, mAll);
            Reg::Axpy(aa, pa, sc1, mAll);
            Reg::StoreAlign(at, aa, mAll);
        }
    }
}

__simd_vf__ inline void VfDrainW8_F16(
        __ubuf__ half* acc, __ubuf__ half* partial,
        __ubuf__ half* sm, __ubuf__ half* scaleRow,
        uint32_t B, uint32_t initAcc) {
    using RegH = Reg::RegTensor<half>;
    uint32_t cnt = 128u;
    Reg::MaskReg mAll = Reg::UpdateMask<half, RegH::trait>(cnt);
    RegH s0, s1, p0, p1, a0, a1;
    Reg::LoadAlign(s0, sm);
    Reg::LoadAlign(s1, sm + 128u);
    #pragma nounroll
    for (uint32_t t = 0u; t < B; ++t) {
        half sc = scaleRow[t];
        Reg::LoadAlign(p0, partial + t * 256u);
        Reg::LoadAlign(p1, partial + t * 256u + 128u);
        Reg::Mul(p0, p0, s0, mAll);
        Reg::Mul(p1, p1, s1, mAll);
        if (initAcc) {
            Reg::Muls(a0, p0, sc, mAll);
            Reg::Muls(a1, p1, sc, mAll);
        } else {
            Reg::LoadAlign(a0, acc + t * 256u);
            Reg::LoadAlign(a1, acc + t * 256u + 128u);
            Reg::Axpy(a0, p0, sc, mAll);
            Reg::Axpy(a1, p1, sc, mAll);
        }
        Reg::StoreAlign(acc + t * 256u,        a0, mAll);
        Reg::StoreAlign(acc + t * 256u + 128u, a1, mAll);
    }
}

__simd_vf__ inline void VfAccumW8_F32(
        __ubuf__ float* acc, __ubuf__ float* partial,
        __ubuf__ float* sVec, __ubuf__ float* scaleRow,
        uint32_t bAndInit) {
    using RegF = Reg::RegTensor<float>;
    uint32_t B = bAndInit & 0xFFu;
    uint32_t initAcc = bAndInit >> 8u;
    uint32_t cnt = 64u;
    Reg::MaskReg mAll = Reg::UpdateMask<float, RegF::trait>(cnt);
    RegF s0, s1, s2, s3, p0, p1, p2, p3, a0, a1, a2, a3;
    Reg::LoadAlign(s0, sVec);        Reg::LoadAlign(s1, sVec + 64u);
    Reg::LoadAlign(s2, sVec + 128u); Reg::LoadAlign(s3, sVec + 192u);
    #pragma nounroll
    for (uint32_t t = 0u; t < B; ++t) {
        float sc = scaleRow[t];
        __ubuf__ float* pt = partial + t * 256u;
        __ubuf__ float* at = acc     + t * 256u;
        Reg::LoadAlign(p0, pt);        Reg::LoadAlign(p1, pt + 64u);
        Reg::LoadAlign(p2, pt + 128u); Reg::LoadAlign(p3, pt + 192u);
        Reg::Mul(p0, p0, s0, mAll);    Reg::Mul(p1, p1, s1, mAll);
        Reg::Mul(p2, p2, s2, mAll);    Reg::Mul(p3, p3, s3, mAll);
        if (initAcc) {
            Reg::Muls(a0, p0, sc, mAll); Reg::Muls(a1, p1, sc, mAll);
            Reg::Muls(a2, p2, sc, mAll); Reg::Muls(a3, p3, sc, mAll);
        } else {
            Reg::LoadAlign(a0, at);        Reg::LoadAlign(a1, at + 64u);
            Reg::LoadAlign(a2, at + 128u); Reg::LoadAlign(a3, at + 192u);
            Reg::Axpy(a0, p0, sc, mAll);   Reg::Axpy(a1, p1, sc, mAll);
            Reg::Axpy(a2, p2, sc, mAll);   Reg::Axpy(a3, p3, sc, mAll);
        }
        Reg::StoreAlign(at,        a0, mAll); Reg::StoreAlign(at + 64u,  a1, mAll);
        Reg::StoreAlign(at + 128u, a2, mAll); Reg::StoreAlign(at + 192u, a3, mAll);
    }
}

__simd_vf__ inline void VfInitFbufAndZero_F32(__ubuf__ float* dst) {
    using RegF = Reg::RegTensor<float>;
    uint32_t cnt64 = 64u;
    Reg::MaskReg m64 = Reg::UpdateMask<float, RegF::trait>(cnt64);
    RegF z, v256, v512, v2048, lo, hi;
    Reg::Duplicate(z,     0.0f,           m64);
    Reg::Duplicate(v256,  1.0f / 256.0f,  m64);
    Reg::Duplicate(v512,  1.0f / 512.0f,  m64);
    Reg::Duplicate(v2048, 1.0f / 2048.0f, m64);
    Reg::Interleave(lo, hi, v256, z);
    #pragma nounroll
    for (uint32_t i = 0u; i < 8u; ++i) Reg::StoreAlign(dst + i * 64u, lo, m64);
    Reg::Interleave(lo, hi, v512, z);
    #pragma nounroll
    for (uint32_t i = 0u; i < 8u; ++i) Reg::StoreAlign(dst + 512u + i * 64u, lo, m64);
    Reg::Interleave(lo, hi, v2048, z);
    #pragma nounroll
    for (uint32_t i = 0u; i < 8u; ++i) Reg::StoreAlign(dst + 1024u + i * 64u, lo, m64);
    #pragma nounroll
    for (uint32_t i = 0u; i < 32u; ++i) Reg::StoreAlign(dst + 2048u + i * 64u, z, m64);
}

// VDIV can be one ulp away from scalar DIV on dav-l300. Recover the
// residual with a split product (2^12+1 for float), then correct the
// quotient. A rounded q*b alone would lose the residual at quant ties.
__simd_callee__ inline void VfDivCorrected(Reg::RegTensor<float>& q,
        Reg::RegTensor<float>& a, Reg::RegTensor<float>& b, Reg::MaskReg& m) {
    Reg::RegTensor<float> qh, ql, bh, bl, rem, prod;
    Reg::Div(q, a, b, m);
    Reg::Muls(qh, q, 4097.0f, m);
    Reg::Sub(ql, qh, q, m);
    Reg::Sub(qh, qh, ql, m);
    Reg::Sub(ql, q, qh, m);
    Reg::Muls(bh, b, 4097.0f, m);
    Reg::Sub(bl, bh, b, m);
    Reg::Sub(bh, bh, bl, m);
    Reg::Sub(bl, b, bh, m);
    Reg::Mul(prod, qh, bh, m);
    Reg::Sub(rem, a, prod, m);
    Reg::Mul(prod, ql, bh, m);
    Reg::Sub(rem, rem, prod, m);
    Reg::Mul(prod, qh, bl, m);
    Reg::Sub(rem, rem, prod, m);
    Reg::Mul(prod, ql, bl, m);
    Reg::Sub(rem, rem, prod, m);
    Reg::Div(rem, rem, b, m);
    Reg::Add(q, q, rem, m);
}

__simd_vf__ inline void VfRmsNorm2048_F32(
        __ubuf__ float* xPtr, __ubuf__ float* wPtr, __ubuf__ float* sums, uint32_t nRows) {
    using RegF = Reg::RegTensor<float>;
    uint32_t cnt64 = 64u;
    Reg::MaskReg m64 = Reg::UpdateMask<float, RegF::trait>(cnt64);
    RegF oneVec;
    Reg::Duplicate(oneVec, 1.0f, m64);
    #pragma nounroll
    for (uint32_t r = 0u; r < nRows; ++r) {
        __ubuf__ float* row = xPtr + r * 2048u;
        RegF meanAll, rrms;
        Reg::Duplicate(meanAll, sums[r], m64);
        Reg::Muls(meanAll, meanAll, 1.0f / 2048.0f, m64);
        Reg::Adds(meanAll, meanAll, 1e-6f, m64);
        Reg::Sqrt(meanAll, meanAll, m64);
        VfDivCorrected(rrms, oneVec, meanAll, m64);
        #pragma nounroll
        for (uint32_t b = 0u; b < 32u; ++b) {
            RegF xv, wv;
            Reg::LoadAlign(xv, row  + b * 64u);
            Reg::LoadAlign(wv, wPtr + b * 64u);
            Reg::Mul(xv, xv, rrms, m64);
            Reg::Mul(xv, xv, wv,   m64);
            Reg::StoreAlign(row + b * 64u, xv, m64);
        }
    }
}

__simd_vf__ inline void VfNormRope128_F32(
        __ubuf__ float* xPtr, __ubuf__ float* w128,
        __ubuf__ float* csRows, uint32_t nRows, uint32_t nHeads) {
    using RegF = Reg::RegTensor<float>;
    uint32_t cnt64 = 64u;
    Reg::MaskReg m64 = Reg::UpdateMask<float, RegF::trait>(cnt64);
    RegF w0, w1;
    Reg::LoadAlign(w0, w128);
    Reg::LoadAlign(w1, w128 + 64u);
    uint32_t rowElems = nHeads * 128u;
    #pragma nounroll
    for (uint32_t r = 0u; r < nRows; ++r) {
        RegF cReg, sReg;
        Reg::LoadAlign(cReg, csRows + r * 128u);
        Reg::LoadAlign(sReg, csRows + r * 128u + 64u);
        __ubuf__ float* row = xPtr + r * rowElems;
        #pragma nounroll
        for (uint32_t h = 0u; h < nHeads; ++h) {
            __ubuf__ float* p = row + h * 128u;
            RegF x0, x1, sq, sum0, inv, a0, a1, b0, b1;
            Reg::LoadAlign(x0, p);
            Reg::LoadAlign(x1, p + 64u);
            Reg::Mul(sq, x0, x0, m64);
            Reg::Reduce<Reg::ReduceType::SUM>(sum0, sq, m64);
            Reg::Mul(sq, x1, x1, m64);
            Reg::Reduce<Reg::ReduceType::SUM>(a0, sq, m64);
            Reg::Add(sum0, sum0, a0, m64);
            Reg::Duplicate(inv, sum0, m64);
            Reg::Muls(inv, inv, 1.0f / 128.0f, m64);
            Reg::Adds(inv, inv, 1e-6f, m64);
            Reg::Sqrt(inv, inv, m64);
            // The original head norm uses Reciprocal (VREC), not 1/x (VDIV).
            vrec(inv, inv, m64, std::integral_constant<::Mode, static_cast<::Mode>(Reg::MaskMergeMode::ZEROING)>());
            Reg::Mul(x0, x0, inv, m64);
            Reg::Mul(x0, x0, w0,  m64);
            Reg::Mul(x1, x1, inv, m64);
            Reg::Mul(x1, x1, w1,  m64);

            Reg::Mul(a0, x0, cReg, m64);
            Reg::Mul(a1, x1, sReg, m64);
            Reg::Sub(a0, a0, a1,   m64);
            Reg::Mul(b0, x1, cReg, m64);
            Reg::Mul(b1, x0, sReg, m64);
            Reg::Add(b0, b0, b1,   m64);
            Reg::StoreAlign(p,       a0, m64);
            Reg::StoreAlign(p + 64u, b0, m64);
        }
    }
}

__simd_vf__ inline void VfSiluMulInPlace_F32(
        __ubuf__ float* gatePtr, __ubuf__ float* upPtr, uint32_t nBlocks64) {
    using RegF = Reg::RegTensor<float>;
    uint32_t cnt64 = 64u;
    Reg::MaskReg m64 = Reg::UpdateMask<float, RegF::trait>(cnt64);
    #pragma nounroll
    for (uint32_t i = 0u; i < nBlocks64; ++i) {
        uint32_t off = i * 64u;
        RegF g, u, e;
        Reg::LoadAlign(g, gatePtr + off);
        Reg::LoadAlign(u, upPtr   + off);
        Reg::Neg(e, g, m64);
        Reg::Mins(e, e, 30.0f, m64);
        Reg::Exp(e, e, m64);
        Reg::Adds(e, e, 1.0f, m64);
        vrec(e, e, m64, std::integral_constant<::Mode, static_cast<::Mode>(Reg::MaskMergeMode::ZEROING)>());
        Reg::Mul(g, g, e, m64);
        Reg::Mul(g, g, u, m64);
        Reg::StoreAlign(gatePtr + off, g, m64);
    }
}

__simd_vf__ inline void VfQuantScaleG256_F32(
        __ubuf__ float* workPtr, __ubuf__ float* scaleOut8,
        __ubuf__ float* gsumOut8, uint32_t nb, uint32_t B) {
    using RegF = Reg::RegTensor<float>;
    uint32_t cnt64 = 64u, cnt8 = 8u;
    Reg::MaskReg m64 = Reg::UpdateMask<float, RegF::trait>(cnt64);
    Reg::MaskReg m8  = Reg::UpdateMask<float, RegF::trait>(cnt8);
    RegF laneId, zeroVec, c127, inv508, epsVec;
    Reg::Arange<float>(laneId, 0.0f);
    Reg::Duplicate(zeroVec, 0.0f,         m64);
    Reg::Duplicate(c127,    127.0f,       m64);
    Reg::Duplicate(inv508,  4.0f / 127.0f,m64);
    Reg::Duplicate(epsVec,  1e-12f,       m64);
    uint32_t tStride = nb * 256u;

    #pragma nounroll
    for (uint32_t lb = 0u; lb < nb; ++lb) {
        RegF scPack, gsPack, tVec;
        Reg::Duplicate(scPack, 0.0f, m64);
        Reg::Duplicate(gsPack, 0.0f, m64);
        Reg::Duplicate(tVec,   0.0f, m64);
        #pragma nounroll
        for (uint32_t t = 0u; t < B; ++t) {
            __ubuf__ float* p = workPtr + t * tStride + lb * 256u;
            RegF v0, v1, v2, v3, s0, s1, a0, a1, m0, m1;
            RegF bSum0, bMax0, bSumAll, bMaxAll, safeMax, invAll, s4All, gsAll;
            Reg::MaskReg mGt, mLane;

            Reg::LoadAlign(v0, p);        Reg::LoadAlign(v1, p + 64u);
            Reg::LoadAlign(v2, p + 128u); Reg::LoadAlign(v3, p + 192u);

            Reg::Reduce<Reg::ReduceType::SUM>(s0, v0, m64);
            Reg::Reduce<Reg::ReduceType::SUM>(s1, v1, m64);
            Reg::Add(bSum0, s0, s1, m64);
            Reg::Reduce<Reg::ReduceType::SUM>(s0, v2, m64);
            Reg::Reduce<Reg::ReduceType::SUM>(s1, v3, m64);
            Reg::Add(bSum0, bSum0, s0, m64);
            Reg::Add(bSum0, bSum0, s1, m64);
            Reg::Duplicate(bSumAll, bSum0, m64);

            Reg::Abs(a0, v0, m64);        Reg::Abs(a1, v1, m64);
            Reg::Max(m0, a0, a1, m64);
            Reg::Abs(a0, v2, m64);        Reg::Abs(a1, v3, m64);
            Reg::Max(m1, a0, a1, m64);
            Reg::Max(m0, m0, m1, m64);
            Reg::Reduce<Reg::ReduceType::MAX>(bMax0, m0, m64);
            Reg::Duplicate(bMaxAll, bMax0, m64);

            Reg::Compare<float, CMPMODE::GT>(mGt, bMaxAll, epsVec, m64);
            Reg::Max(safeMax, bMaxAll, epsVec, m64);
            VfDivCorrected(invAll, c127, safeMax, m64);
            Reg::Select(invAll, invAll, zeroVec, mGt);

            Reg::Mul(s4All, bMaxAll, inv508, m64);
            Reg::Select(s4All, s4All, zeroVec, mGt);

            Reg::Muls(gsAll, bSumAll, 0.25f, m64);
            Reg::Mul(gsAll, gsAll, invAll, m64);

            Reg::Mul(v0, v0, invAll, m64); Reg::Mul(v1, v1, invAll, m64);
            Reg::Mul(v2, v2, invAll, m64); Reg::Mul(v3, v3, invAll, m64);
            Reg::StoreAlign(p,        v0, m64); Reg::StoreAlign(p + 64u,  v1, m64);
            Reg::StoreAlign(p + 128u, v2, m64); Reg::StoreAlign(p + 192u, v3, m64);

            Reg::Compare<float, CMPMODE::EQ>(mLane, laneId, tVec, m64);
            Reg::Select(scPack, s4All, scPack, mLane);
            Reg::Select(gsPack, gsAll, gsPack, mLane);
            Reg::Adds(tVec, tVec, 1.0f, m64);
        }
        Reg::StoreAlign(scaleOut8 + lb * 8u, scPack, m8);
        Reg::StoreAlign(gsumOut8  + lb * 8u, gsPack, m8);
    }
}

__simd_vf__ inline void VfQuantScaleG128_F32(
        __ubuf__ float* workPtr, __ubuf__ float* scaleOut8,
        __ubuf__ float* gsumOut8, uint32_t ng, uint32_t B) {
    using RegF = Reg::RegTensor<float>;
    uint32_t cnt64 = 64u, cnt8 = 8u;
    Reg::MaskReg m64 = Reg::UpdateMask<float, RegF::trait>(cnt64);
    Reg::MaskReg m8  = Reg::UpdateMask<float, RegF::trait>(cnt8);
    RegF laneId, zeroVec, c127, inv508, epsVec;
    Reg::Arange<float>(laneId, 0.0f);
    Reg::Duplicate(zeroVec, 0.0f,         m64);
    Reg::Duplicate(c127,    127.0f,       m64);
    Reg::Duplicate(inv508,  4.0f / 127.0f,m64);
    Reg::Duplicate(epsVec,  1e-12f,       m64);
    uint32_t tStride = ng * 128u;

    #pragma nounroll
    for (uint32_t lg = 0u; lg < ng; ++lg) {
        RegF scPack, gsPack, tVec;
        Reg::Duplicate(scPack, 0.0f, m64);
        Reg::Duplicate(gsPack, 0.0f, m64);
        Reg::Duplicate(tVec,   0.0f, m64);
        #pragma nounroll
        for (uint32_t t = 0u; t < B; ++t) {
            __ubuf__ float* p = workPtr + t * tStride + lg * 128u;
            RegF v0, v1, s0, a0, a1, m0;
            RegF gSum0, gMax0, gSumAll, gMaxAll, safeMax, invAll, s4All, gsAll;
            Reg::MaskReg mGt, mLane;

            Reg::LoadAlign(v0, p);
            Reg::LoadAlign(v1, p + 64u);
            Reg::Reduce<Reg::ReduceType::SUM>(s0, v0, m64);
            Reg::Reduce<Reg::ReduceType::SUM>(gSum0, v1, m64);
            Reg::Add(gSum0, s0, gSum0, m64);
            Reg::Duplicate(gSumAll, gSum0, m64);

            Reg::Abs(a0, v0, m64);
            Reg::Abs(a1, v1, m64);
            Reg::Max(m0, a0, a1, m64);
            Reg::Reduce<Reg::ReduceType::MAX>(gMax0, m0, m64);
            Reg::Duplicate(gMaxAll, gMax0, m64);

            Reg::Compare<float, CMPMODE::GT>(mGt, gMaxAll, epsVec, m64);
            Reg::Max(safeMax, gMaxAll, epsVec, m64);
            VfDivCorrected(invAll, c127, safeMax, m64);
            Reg::Select(invAll, invAll, zeroVec, mGt);

            Reg::Mul(s4All, gMaxAll, inv508, m64);
            Reg::Select(s4All, s4All, zeroVec, mGt);

            Reg::Muls(gsAll, gSumAll, 0.25f, m64);
            Reg::Mul(gsAll, gsAll, invAll, m64);

            Reg::Mul(v0, v0, invAll, m64);
            Reg::Mul(v1, v1, invAll, m64);
            Reg::StoreAlign(p,       v0, m64);
            Reg::StoreAlign(p + 64u, v1, m64);

            Reg::Compare<float, CMPMODE::EQ>(mLane, laneId, tVec, m64);
            Reg::Select(scPack, s4All, scPack, mLane);
            Reg::Select(gsPack, gsAll, gsPack, mLane);
            Reg::Adds(tVec, tVec, 1.0f, m64);
        }
        Reg::StoreAlign(scaleOut8 + lg * 8u, scPack, m8);
        Reg::StoreAlign(gsumOut8  + lg * 8u, gsPack, m8);
    }
}

__simd_vf__ inline void VfQuantSymPerTok2048_F32(
        __ubuf__ float* workPtr, __ubuf__ float* xScaleOut8, uint32_t nTok) {
    using RegF = Reg::RegTensor<float>;
    uint32_t cnt64 = 64u, cnt1 = 1u;
    Reg::MaskReg m64 = Reg::UpdateMask<float, RegF::trait>(cnt64);
    Reg::MaskReg m1  = Reg::UpdateMask<float, RegF::trait>(cnt1);
    RegF c127;
    Reg::Duplicate(c127, 127.0f, m64);
    #pragma nounroll
    for (uint32_t t = 0u; t < nTok; ++t) {
        __ubuf__ float* row = workPtr + t * 2048u;
        RegF mAcc, v, av, mx0, mxAll, sc, inv;
        Reg::Duplicate(mAcc, 1e-6f, m64);
        #pragma nounroll
        for (uint32_t b = 0u; b < 32u; ++b) {
            Reg::LoadAlign(v, row + b * 64u);
            Reg::Abs(av, v, m64);
            Reg::Max(mAcc, mAcc, av, m64);
        }
        Reg::Reduce<Reg::ReduceType::MAX>(mx0, mAcc, m64);
        Reg::Duplicate(mxAll, mx0, m64);
        VfDivCorrected(sc, mxAll, c127, m64);
        Reg::StoreAlign(xScaleOut8 + t * 8u, sc, m1);
        VfDivCorrected(inv, c127, mxAll, m64);
        #pragma nounroll
        for (uint32_t b = 0u; b < 32u; ++b) {
            Reg::LoadAlign(v, row + b * 64u);
            Reg::Mul(v, v, inv, m64);
            Reg::StoreAlign(row + b * 64u, v, m64);
        }
    }
}
#endif
