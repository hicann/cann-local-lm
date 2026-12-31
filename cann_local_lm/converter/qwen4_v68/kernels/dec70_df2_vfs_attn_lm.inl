#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
__simd_vf__ inline void VfPackQ1TileBothKh_F16(
        __ubuf__ half* dstKh0, __ubuf__ half* dstKh1,
        __ubuf__ half* srcTokPair, uint32_t hasT1) {
    using RegH = Reg::RegTensor<half>;
    uint32_t cnt16 = 16u;
    Reg::MaskReg m16 = Reg::UpdateMask<half, RegH::trait>(cnt16);
    RegH v, z16;
    Reg::Duplicate(z16, static_cast<half>(0.0f), m16);
    #pragma nounroll
    for (uint32_t m0 = 0u; m0 < 8u; ++m0) {
        #pragma nounroll
        for (uint32_t d1 = 0u; d1 < 8u; ++d1) {
            Reg::LoadAlign(v, srcTokPair + m0 * 128u + d1 * 16u);
            Reg::StoreAlign(dstKh0 + (d1 * 16u + m0) * 16u, v, m16);
            Reg::LoadAlign(v, srcTokPair + 1024u + m0 * 128u + d1 * 16u);
            Reg::StoreAlign(dstKh1 + (d1 * 16u + m0) * 16u, v, m16);
        }
    }
    if (hasT1) {
        __ubuf__ half* s1 = srcTokPair + 2048u;
        #pragma nounroll
        for (uint32_t m0 = 0u; m0 < 8u; ++m0) {
            #pragma nounroll
            for (uint32_t d1 = 0u; d1 < 8u; ++d1) {
                Reg::LoadAlign(v, s1 + m0 * 128u + d1 * 16u);
                Reg::StoreAlign(dstKh0 + (d1 * 16u + 8u + m0) * 16u, v, m16);
                Reg::LoadAlign(v, s1 + 1024u + m0 * 128u + d1 * 16u);
                Reg::StoreAlign(dstKh1 + (d1 * 16u + 8u + m0) * 16u, v, m16);
            }
        }
    } else {
        #pragma nounroll
        for (uint32_t m0 = 0u; m0 < 8u; ++m0) {
            #pragma nounroll
            for (uint32_t d1 = 0u; d1 < 8u; ++d1) {
                Reg::StoreAlign(dstKh0 + (d1 * 16u + 8u + m0) * 16u, z16, m16);
                Reg::StoreAlign(dstKh1 + (d1 * 16u + 8u + m0) * 16u, z16, m16);
            }
        }
    }
}

__simd_vf__ inline void VfBuildRamp128_F32(__ubuf__ float* dst128F) {
    using RegF = Reg::RegTensor<float>;
    uint32_t cnt64 = 64u;
    Reg::MaskReg m64 = Reg::UpdateMask<float, RegF::trait>(cnt64);
    RegF f0, f1;
    Reg::Arange<float>(f0, 0.0f);
    Reg::Adds(f1, f0, 64.0f, m64);
    Reg::StoreAlign(dst128F,       f0, m64);
    Reg::StoreAlign(dst128F + 64u, f1, m64);
}

__simd_vf__ inline void VfAttnPreMaskLo0_F16(
        __ubuf__ half* ph, __ubuf__ half* ramp, half negHi1) {
    using RegH = Reg::RegTensor<half>;
    uint32_t cnt128 = 128u;
    Reg::MaskReg m128 = Reg::UpdateMask<half, RegH::trait>(cnt128);
    const half zMaskH = static_cast<half>(0.0f);
    const half oMaskH = static_cast<half>(1.0f);
    const half nOneH  = static_cast<half>(-1.0f);
    const half nInfH  = static_cast<half>(-60000.0f);
    RegH mk, imk, v0;
    Reg::LoadAlign(mk, ramp);
    Reg::Adds(mk, mk, negHi1, m128);
    Reg::Maxs(mk, mk, zMaskH, m128);
    Reg::Mins(mk, mk, oMaskH, m128);
    Reg::Muls(imk, mk, nOneH, m128);
    Reg::Adds(imk, imk, oMaskH, m128);
    #pragma nounroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        Reg::LoadAlign(v0, ph + g * 128u);
        Reg::Mul(v0, v0, imk, m128);
        Reg::Axpy(v0, mk, nInfH, m128);
        Reg::StoreAlign(ph + g * 128u, v0, m128);
    }
}

__simd_vf__ inline void VfAttnPreMaskWin_F16(
        __ubuf__ half* ph, __ubuf__ half* ramp, half negHi1, half hLo) {
    using RegH = Reg::RegTensor<half>;
    uint32_t cnt128 = 128u;
    Reg::MaskReg m128 = Reg::UpdateMask<half, RegH::trait>(cnt128);
    const half zMaskH = static_cast<half>(0.0f);
    const half oMaskH = static_cast<half>(1.0f);
    const half nOneH  = static_cast<half>(-1.0f);
    const half nInfH  = static_cast<half>(-60000.0f);
    RegH rmp, mkR, mkL, mk, imk, v0;
    Reg::LoadAlign(rmp, ramp);
    Reg::Adds(mkR, rmp, negHi1, m128);
    Reg::Maxs(mkR, mkR, zMaskH, m128);
    Reg::Mins(mkR, mkR, oMaskH, m128);
    Reg::Muls(mkL, rmp, nOneH, m128);
    Reg::Adds(mkL, mkL, hLo, m128);
    Reg::Maxs(mkL, mkL, zMaskH, m128);
    Reg::Mins(mkL, mkL, oMaskH, m128);
    Reg::Add(mk, mkL, mkR, m128);
    Reg::Mins(mk, mk, oMaskH, m128);
    Reg::Muls(imk, mk, nOneH, m128);
    Reg::Adds(imk, imk, oMaskH, m128);
    #pragma nounroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        Reg::LoadAlign(v0, ph + g * 128u);
        Reg::Mul(v0, v0, imk, m128);
        Reg::Axpy(v0, mk, nInfH, m128);
        Reg::StoreAlign(ph + g * 128u, v0, m128);
    }
}

__simd_vf__ inline void VfAttnPostMaskLo0_F16(
        __ubuf__ half* ph, __ubuf__ half* ramp, half negHi1) {
    using RegH = Reg::RegTensor<half>;
    uint32_t cnt128 = 128u;
    Reg::MaskReg m128 = Reg::UpdateMask<half, RegH::trait>(cnt128);
    const half zMaskH = static_cast<half>(0.0f);
    const half oMaskH = static_cast<half>(1.0f);
    const half nOneH  = static_cast<half>(-1.0f);
    RegH mk, imk, v0;
    Reg::LoadAlign(mk, ramp);
    Reg::Adds(mk, mk, negHi1, m128);
    Reg::Maxs(mk, mk, zMaskH, m128);
    Reg::Mins(mk, mk, oMaskH, m128);
    Reg::Muls(imk, mk, nOneH, m128);
    Reg::Adds(imk, imk, oMaskH, m128);
    #pragma nounroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        Reg::LoadAlign(v0, ph + g * 128u);
        Reg::Mul(v0, v0, imk, m128);
        Reg::StoreAlign(ph + g * 128u, v0, m128);
    }
}

__simd_vf__ inline void VfAttnPostMaskWin_F16(
        __ubuf__ half* ph, __ubuf__ half* ramp, half negHi1, half hLo) {
    using RegH = Reg::RegTensor<half>;
    uint32_t cnt128 = 128u;
    Reg::MaskReg m128 = Reg::UpdateMask<half, RegH::trait>(cnt128);
    const half zMaskH = static_cast<half>(0.0f);
    const half oMaskH = static_cast<half>(1.0f);
    const half nOneH  = static_cast<half>(-1.0f);
    RegH rmp, mkR, mkL, mk, imk, v0;
    Reg::LoadAlign(rmp, ramp);
    Reg::Adds(mkR, rmp, negHi1, m128);
    Reg::Maxs(mkR, mkR, zMaskH, m128);
    Reg::Mins(mkR, mkR, oMaskH, m128);
    Reg::Muls(mkL, rmp, nOneH, m128);
    Reg::Adds(mkL, mkL, hLo, m128);
    Reg::Maxs(mkL, mkL, zMaskH, m128);
    Reg::Mins(mkL, mkL, oMaskH, m128);
    Reg::Add(mk, mkL, mkR, m128);
    Reg::Mins(mk, mk, oMaskH, m128);
    Reg::Muls(imk, mk, nOneH, m128);
    Reg::Adds(imk, imk, oMaskH, m128);
    #pragma nounroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        Reg::LoadAlign(v0, ph + g * 128u);
        Reg::Mul(v0, v0, imk, m128);
        Reg::StoreAlign(ph + g * 128u, v0, m128);
    }
}

__simd_vf__ inline void VfAttnAlphaBeta_F32(
        __ubuf__ float* mOld, __ubuf__ float* bm, __ubuf__ float* alpBetNbm) {
    using RegF = Reg::RegTensor<float>;
    uint32_t cnt64 = 64u;
    Reg::MaskReg m64 = Reg::UpdateMask<float, RegF::trait>(cnt64);
    RegF mo, mb, mn, dA, dB, al, be, nb;
    Reg::LoadAlign(mo, mOld);
    Reg::LoadAlign(mb, bm);
    Reg::Max(mn, mo, mb, m64);
    Reg::StoreAlign(mOld, mn, m64);
    Reg::Sub(dA, mo, mn, m64); Reg::Maxs(dA, dA, -60.0f, m64); Reg::Exp(al, dA, m64);
    Reg::Sub(dB, mb, mn, m64); Reg::Maxs(dB, dB, -60.0f, m64); Reg::Exp(be, dB, m64);
    Reg::Neg(nb, mb, m64);
    Reg::StoreAlign(alpBetNbm,        al, m64);
    Reg::StoreAlign(alpBetNbm + 64u,  be, m64);
    Reg::StoreAlign(alpBetNbm + 128u, nb, m64);
}

__simd_vf__ inline void VfAttnExp128_F16(__ubuf__ half* ph, __ubuf__ half* nbm) {
    using RegH = Reg::RegTensor<half>;
    uint32_t cnt128 = 128u;
    Reg::MaskReg m128 = Reg::UpdateMask<half, RegH::trait>(cnt128);
    const half loExpH = static_cast<half>(-14.0f);
    RegH v0;
    #pragma nounroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        half negM = nbm[r];
        Reg::LoadAlign(v0, ph + r * 128u);
        Reg::Adds(v0, v0, negM, m128);
        Reg::Maxs(v0, v0, loExpH, m128);
        Reg::Exp(v0, v0, m128);
        Reg::StoreAlign(ph + r * 128u, v0, m128);
    }
}

__simd_vf__ inline void VfAttnWeights_F32(
        __ubuf__ float* lOld, __ubuf__ float* alpBet,
        __ubuf__ float* rsPtr, __ubuf__ float* woWn) {
    using RegF = Reg::RegTensor<float>;
    uint32_t cnt64 = 64u;
    Reg::MaskReg m64 = Reg::UpdateMask<float, RegF::trait>(cnt64);
    RegF lo, al, be, rs, alo, blr, ln, lsafe, invL, wo, wn, vOne, pGate;
    Reg::Duplicate(vOne, 1.0f, m64);
    Reg::LoadAlign(lo, lOld);
    Reg::LoadAlign(al, alpBet);
    Reg::LoadAlign(be, alpBet + 64u);
    Reg::LoadAlign(rs, rsPtr);
    Reg::Mul(alo, al, lo, m64);
    Reg::Mul(blr, be, rs, m64);
    Reg::Add(ln, alo, blr, m64);
    Reg::StoreAlign(lOld, ln, m64);
    Reg::Maxs(lsafe, ln, 1e-12f, m64);
    Reg::Div(invL, vOne, lsafe, m64);
    Reg::Mul(wo, alo, invL, m64);
    Reg::Mul(wn, be,  invL, m64);
    Reg::Mins(pGate, rs, 1.0f, m64);
    Reg::Mul(wn, wn, pGate, m64);
    Reg::StoreAlign(woWn,       wo, m64);
    Reg::StoreAlign(woWn + 64u, wn, m64);
}

__simd_vf__ inline void VfAttnInitO128_F16(
        __ubuf__ half* oPtr, __ubuf__ half* doPtr, __ubuf__ half* wnPtr) {
    using RegH = Reg::RegTensor<half>;
    uint32_t cnt128 = 128u;
    Reg::MaskReg m128 = Reg::UpdateMask<half, RegH::trait>(cnt128);
    RegH o0, d0;
    #pragma nounroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        half wn = wnPtr[r];
        uint32_t off = r * 128u;
        Reg::LoadAlign(d0, doPtr + off);
        Reg::Muls(o0, d0, wn, m128);
        Reg::StoreAlign(oPtr + off, o0, m128);
    }
}

__simd_vf__ inline void VfAttnUpdateO128_F16(
        __ubuf__ half* oPtr, __ubuf__ half* doPtr,
        __ubuf__ half* woPtr, __ubuf__ half* wnPtr) {
    using RegH = Reg::RegTensor<half>;
    uint32_t cnt128 = 128u;
    Reg::MaskReg m128 = Reg::UpdateMask<half, RegH::trait>(cnt128);
    RegH o0, d0;
    #pragma nounroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        half wo = woPtr[r];
        half wn = wnPtr[r];
        uint32_t off = r * 128u;
        Reg::LoadAlign(o0, oPtr  + off);
        Reg::LoadAlign(d0, doPtr + off);
        Reg::Muls(o0, o0, wo, m128);
        Reg::Axpy(o0, d0, wn, m128);
        Reg::StoreAlign(oPtr + off, o0, m128);
    }
}

// Seed each row from the first vector before compacting the first tile group.
// Without a finite threshold every logit in that group reaches the serial
// insertion loop. Consume these lanes once, in the original token order.
// Tiles use [row][slot][col256] layout (1024 floats/row) with even/odd split (no Interleave!).
__simd_vf__ inline void VfLmSeed(__ubuf__ float* tiles, __ubuf__ float* pairs, uint32_t rows) {
    using F = Reg::RegTensor<float>;
    uint32_t n = 64u;
    Reg::MaskReg all = Reg::UpdateMask<float>(n);
    F x, id, lo, hi, empty;
    Reg::Arange<float>(id, 0.0f);
    Reg::Muls(id, id, 2.0f, all);
    Reg::Duplicate(empty, -1e30f, all);
    #pragma nounroll
    for (uint32_t r = 0; r < rows; ++r) {
        Reg::LoadAlign(x, tiles + r * 1024u);
        Reg::Interleave(lo, hi, x, id);
        Reg::StoreAlign(pairs + r * 128u, lo, all);
        Reg::StoreAlign(pairs + r * 128u + 64u, hi, all);
        Reg::StoreAlign(tiles + r * 1024u, empty, all);
        Reg::Adds(id, id, 262144.0f, all);
    }
}

__simd_vf__ inline void VfLmInitColTable(__ubuf__ float* colF) {
    using F = Reg::RegTensor<float>;
    uint32_t n = 64u, c4 = 4u;
    Reg::MaskReg all = Reg::UpdateMask<float>(n);
    Reg::MaskReg m4  = Reg::UpdateMask<float>(c4);
    F e, o, r;
    Reg::Arange<float>(e, 0.0f);
    Reg::Muls(e, e, 2.0f, all);
    Reg::Adds(o, e, 1.0f, all);
    #pragma nounroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        Reg::StoreAlign(colF + k * 128u,       e, all);
        Reg::StoreAlign(colF + k * 128u + 64u, o, all);
        Reg::Adds(e, e, 128.0f, all);
        Reg::Adds(o, o, 128.0f, all);
    }
    Reg::Arange<float>(r, 0.0f);
    Reg::Muls(r, r, 262144.0f, m4);
    Reg::StoreAlign(colF + 1024u, r, m4);
}

// Zero-copy candidate scan directly on ping-pong [row][slot][col256] tiles.
__simd_vf__ inline void VfLmCandidates(__ubuf__ float* tiles, __ubuf__ float* best,
                                      __ubuf__ int32_t* hits,
                                      uint32_t rows, uint32_t count) {
    using F = Reg::RegTensor<float>;
    uint32_t n = 64u;
    Reg::MaskReg all = Reg::UpdateMask<float>(n);
    Reg::UnalignRegForStore stream;
    Reg::ClearSpr<SpecialPurposeReg::AR>();
    Reg::RegTensor<int32_t> rowLane, lane, packed, advance, rowAdv;
    Reg::Arange<int32_t>(rowLane, 0);
    Reg::Duplicate(advance, 64, all);
    Reg::Duplicate(rowAdv, 1024, all);
    #pragma nounroll
    for (uint32_t row = 0; row < rows; ++row) {
        F threshold;
        Reg::Duplicate(threshold, best[row * 16u + 15u], all);
        Reg::Adds(lane, rowLane, 0, all);
        __ubuf__ float* tile = tiles + row * 1024u;
        #pragma nounroll
        for (uint32_t t = 0; t < count; ++t, tile += 256u) {
#define DF2_CANDIDATES_64(offset) { \
                F x; \
                Reg::MaskReg gt; \
                Reg::LoadAlign(x, tile + offset); \
                Reg::Compare<float, CMPMODE::GT>(gt, x, threshold, all); \
                Reg::Squeeze<int32_t, Reg::GatherMaskMode::STORE_REG>(packed, lane, gt); \
                Reg::StoreUnAlign<int32_t>(hits, packed, stream); \
                Reg::Add(lane, lane, advance, all); \
            }
            DF2_CANDIDATES_64(0u)
            DF2_CANDIDATES_64(64u)
            DF2_CANDIDATES_64(128u)
            DF2_CANDIDATES_64(192u)
#undef DF2_CANDIDATES_64
        }
        Reg::Add(rowLane, rowLane, rowAdv, all);
    }
    Reg::StoreUnAlignPost(hits, stream);
}

// Four sorted 16-lane rows in two registers. VSELR on dav-l300 supports
// b16, not b32: move both halves of each FP32 lane together. Rank zero
// never shifts from the preceding row. No scalar UB reads in the merge.
template<bool INDEXED>
__simd_vf__ inline void VfLmMerge(__ubuf__ float* best, __ubuf__ float* pairs, __ubuf__ int32_t* hits,
                                  uint32_t count, float first = 0.0f, __ubuf__ float* colF = nullptr) {
    using F = Reg::RegTensor<float>;
    using H = Reg::RegTensor<uint16_t>;
    uint32_t n = 64u, nh = 128u;
    Reg::MaskReg all = Reg::UpdateMask<float>(n), full = Reg::UpdateMask<uint16_t>(nh);
    H prev, wrap;
    Reg::Arange<int16_t>((Reg::RegTensor<int16_t>&)prev, static_cast<int16_t>(126));
    Reg::Duplicate(wrap, static_cast<uint16_t>(127), full);
    Reg::And(prev, prev, wrap, full);
    F val, tok, lane, base, end, tmp, prevBase;
    Reg::LoadAlign(val, best);
    Reg::LoadAlign(tok, best + 64u);
    Reg::Arange<float>(lane, 0.0f);
    Reg::Duplicate(base, 0.0f, all);
    // The AIV loop engine cannot convert a scalar induction variable to float.
    Reg::MaskReg after;
    Reg::CompareScalar<float, CMPMODE::GE>(after, lane, 16.0f, all);
    Reg::Adds(tmp, base, 262144.0f, all);
    Reg::Select(base, tmp, base, after);
    Reg::CompareScalar<float, CMPMODE::GE>(after, lane, 32.0f, all);
    Reg::Adds(tmp, base, 262144.0f, all);
    Reg::Select(base, tmp, base, after);
    Reg::CompareScalar<float, CMPMODE::GE>(after, lane, 48.0f, all);
    Reg::Adds(tmp, base, 262144.0f, all);
    Reg::Select(base, tmp, base, after);
    Reg::Adds(end, base, 262144.0f, all);
    Reg::Gather((H&)prevBase, (H&)base, prev);
    Reg::MaskReg notFirst;
    Reg::Compare<float, CMPMODE::EQ>(notFirst, base, prevBase, all);
    #pragma nounroll
    for (uint32_t i = 0; i < count; ++i) {
        F x, id, pv, pt;
        Reg::MaskReg here, below, take, shift;
        if constexpr (INDEXED) {
            uint32_t j = static_cast<uint32_t>(hits[i]);
            Reg::Duplicate(x,  pairs[j], all);
            Reg::Duplicate(id, colF[j & 1023u], all);
            Reg::Adds(id, id, first, all);
            Reg::Duplicate(pv, colF[1024u + (j >> 10u)], all);
            Reg::Add(id, id, pv, all);
        } else {
            Reg::Duplicate(x, pairs[i * 2u], all);
            Reg::Duplicate(id, pairs[i * 2u + 1u], all);
        }
        Reg::Compare<float, CMPMODE::GE>(here, id, base, all);
        Reg::Compare<float, CMPMODE::LT>(below, id, end, all);
        Reg::And(here, here, below, all);
        Reg::Sub(id, id, base, all);
        Reg::Compare<float, CMPMODE::GT>(take, x, val, here);
        Reg::Gather((H&)pv, (H&)val, prev);
        Reg::Gather((H&)pt, (H&)tok, prev);
        Reg::Compare<float, CMPMODE::GT>(shift, x, pv, notFirst);
        Reg::Select(pv, pv, x, shift);
        Reg::Select(pt, pt, id, shift);
        Reg::Select(val, pv, val, take);
        Reg::Select(tok, pt, tok, take);
    }
    Reg::StoreAlign(best, val, all);
    Reg::StoreAlign(best + 64u, tok, all);
}

// Keep the four group products in half as in the original reduction. Hoist all 8
// scale vectors outside the token loop, keep even/odd layout for spans 0..2, and
// interleave ONCE on span 3!
static constexpr Reg::CastTrait kLmEven{
    Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait kLmOdd{
    Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
template<uint32_t kMode>
__simd_vf__ inline void VfLmSpanReduce_F16(
        __ubuf__ half* pb, __ubuf__ half* sb, __ubuf__ float* tile, uint32_t nTok) {
    using RegH = Reg::RegTensor<half>;
    using RegF = Reg::RegTensor<float>;
    uint32_t cnt64 = 64u;
    Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
    uint32_t cnt128 = 128u;
    Reg::MaskReg m128 = Reg::UpdateMask<half, RegH::trait>(cnt128);
    RegH s00, s01, s02, s03, s10, s11, s12, s13, a0, a1, p0, p1;
    Reg::LoadAlign(s00, sb);        Reg::LoadAlign(s10, sb + 128u);
    Reg::LoadAlign(s01, sb + 256u); Reg::LoadAlign(s11, sb + 384u);
    Reg::LoadAlign(s02, sb + 512u); Reg::LoadAlign(s12, sb + 640u);
    Reg::LoadAlign(s03, sb + 768u); Reg::LoadAlign(s13, sb + 896u);
    #pragma nounroll
    for (uint32_t t = 0u; t < nTok; ++t) {
        uint32_t tb = t * 1024u;
        Reg::LoadAlign(p0, pb + tb);        Reg::Mul(a0, p0, s00, m128);
        Reg::LoadAlign(p1, pb + tb + 128u); Reg::Mul(a1, p1, s10, m128);
        Reg::LoadAlign(p0, pb + tb + 256u); Reg::Mula(a0, p0, s01, m128);
        Reg::LoadAlign(p1, pb + tb + 384u); Reg::Mula(a1, p1, s11, m128);
        Reg::LoadAlign(p0, pb + tb + 512u); Reg::Mula(a0, p0, s02, m128);
        Reg::LoadAlign(p1, pb + tb + 640u); Reg::Mula(a1, p1, s12, m128);
        Reg::LoadAlign(p0, pb + tb + 768u); Reg::Mula(a0, p0, s03, m128);
        Reg::LoadAlign(p1, pb + tb + 896u); Reg::Mula(a1, p1, s13, m128);
        RegF e0, o0, e1, o1;
        Reg::Cast<float, half, kLmEven>(e0, a0, m128);
        Reg::Cast<float, half, kLmOdd> (o0, a0, m128);
        Reg::Cast<float, half, kLmEven>(e1, a1, m128);
        Reg::Cast<float, half, kLmOdd> (o1, a1, m128);
        __ubuf__ float* out = tile + t * 1024u;
        if constexpr (kMode == 0u) {
            Reg::StoreAlign(out,        e0, m64);
            Reg::StoreAlign(out + 64u,  o0, m64);
            Reg::StoreAlign(out + 128u, e1, m64);
            Reg::StoreAlign(out + 192u, o1, m64);
        } else {
            RegF v0, v1;
            Reg::LoadAlign(v0, out);        Reg::Add(e0, v0, e0, m64); Reg::StoreAlign(out,        e0, m64);
            Reg::LoadAlign(v1, out + 64u);  Reg::Add(o0, v1, o0, m64); Reg::StoreAlign(out + 64u,  o0, m64);
            Reg::LoadAlign(v0, out + 128u); Reg::Add(e1, v0, e1, m64); Reg::StoreAlign(out + 128u, e1, m64);
            Reg::LoadAlign(v1, out + 192u); Reg::Add(o1, v1, o1, m64); Reg::StoreAlign(out + 192u, o1, m64);
        }
    }
}

#endif
