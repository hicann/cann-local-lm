#pragma once
// Private dav-l300 VF primitives. Include after kernel_operator.h. The caller
// owns the DMA/V fences and provides 32-byte aligned, non-overlapping UB views.
namespace pf70kv4 {
using namespace AscendC;
using H = Reg::RegTensor<half>;
using I = Reg::RegTensor<int16_t>;
constexpr Reg::CastTrait kToHalf{Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                 Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// 128 lanes. Bits above bit 3 are don't-care (also accepts the unsplit byte).
__simd_callee__ inline void decode128(H& out, I& code, I& magMask, I& signMask,
                                     H& stepHalf, Reg::MaskReg& all) {
    I mag, sign;
    Reg::And(mag, code, magMask, all);
    Reg::And(sign, code, signMask, all);
    // VMULS.s16 implements the wrapping <<12 without a variable shift.
    Reg::Muls(sign, sign, int16_t(4096), all);

    // Seven VALU instructions from m to 2*E2M1(m): convert, double twice,
    // two offsets and two maxima. All intermediates are exact binary16.
    H m, twice, four;
    uint32_t count = 256;
    auto bytes = Reg::UpdateMask<uint8_t>(count);
    Reg::Cast<half, uint8_t, kToHalf>(m, reinterpret_cast<Reg::RegTensor<uint8_t>&>(mag), bytes);
    Reg::Add(twice, m, m, all);
    Reg::Add(four, twice, twice, all);
    Reg::Adds(twice, twice, half(-4), all);
    Reg::Adds(four, four, half(-16), all);
    Reg::Max(m, m, twice, all);
    Reg::Max(m, m, four, all);
    auto& bits = reinterpret_cast<I&>(m);
    Reg::Or(bits, bits, sign, all);  // includes code 8 = negative zero
    Reg::Mul(out, m, stepHalf, all);
}

// One 160-byte head-token: 128 bytes low-even/high-odd, then sixteen
// fp16(step/2) values, one per contiguous 16 dimensions. Output stays rotated.
__simd_vf__ inline void dequantHad16(__ubuf__ half* dst, __ubuf__ uint8_t* packed) {
    uint32_t n = 128;
    auto all = Reg::UpdateMask<half>(n);
    Reg::RegTensor<uint8_t> bytes;
    Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_UNPACK_B8>(bytes, packed);
    auto& lo = reinterpret_cast<I&>(bytes);
    I hi, first, second, magMask, signMask;
    Reg::ShiftRights(hi, lo, int16_t(4), all);
    Reg::Interleave(first, second, lo, hi);
    Reg::Duplicate(magMask, int16_t(7), all);
    Reg::Duplicate(signMask, int16_t(8), all);
    auto* scales = reinterpret_cast<__ubuf__ half*>(packed + 128);
    H s0, s1, a, b;
    Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(s0, scales);
    Reg::LoadAlign<half, Reg::LoadDist::DIST_E2B_B16>(s1, scales + 8);
    decode128(a, first, magMask, signMask, s0, all);
    decode128(b, second, magMask, signMask, s1, all);
    Reg::StoreAlign(dst, a, all);
    Reg::StoreAlign(dst + 128, b, all);
}

// Deinterleave rotates the low index bit to the top of the register pair.
// Four stages therefore touch exactly the four within-block bits. Undo the
// layout rotation with four interleaves, not another Hadamard transform.
template<class Vec>
__simd_callee__ inline void butterfly(Vec& a, Vec& b, Reg::MaskReg& all) {
    Vec even, odd;
    Reg::DeInterleave(even, odd, a, b);
    Reg::Add(a, even, odd, all);
    Reg::Sub(b, even, odd, all);
}

template<class T>
__simd_callee__ inline void hadPair(__ubuf__ T* x, Reg::MaskReg& all) {
    constexpr uint32_t lanes = 256 / sizeof(T);
    Reg::RegTensor<T> a, b, c, d;
    Reg::LoadAlign(a, x);
    Reg::LoadAlign(b, x + lanes);
    butterfly(a, b, all);
    butterfly(a, b, all);
    butterfly(a, b, all);
    butterfly(a, b, all);
    Reg::Interleave(c, d, a, b);
    Reg::Interleave(a, b, c, d);
    Reg::Interleave(c, d, a, b);
    Reg::Interleave(a, b, c, d);
    Reg::Muls(a, a, T(0.25f), all);
    Reg::Muls(b, b, T(0.25f), all);
    Reg::StoreAlign(x, a, all);
    Reg::StoreAlign(x + lanes, b, all);
}

// In-place on one 256-dim Q or final O_had only. No per-K/V inverse.
// Keep the two independent FP32 pairs in one straight-line VF (no VLOOP).
template<class T>
__simd_vf__ inline void applyHad16Vec(__ubuf__ T* x) {
    static_assert(sizeof(T) == 2 || sizeof(T) == 4, "Expected fp16 or fp32 lanes");
    uint32_t n = 256 / sizeof(T);
    auto all = Reg::UpdateMask<T>(n);
    hadPair(x, all);
    if constexpr (sizeof(T) == 4) hadPair(x + 128, all);
}
} // namespace pf70kv4
