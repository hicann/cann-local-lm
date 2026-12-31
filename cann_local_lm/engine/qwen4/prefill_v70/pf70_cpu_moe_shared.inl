// Private modular unit included by pf70_cpu_moe.h — do not include directly.

constexpr u32 kW8Chunk   = 132096u;
constexpr u32 kW4Chunk   = 135168u;
constexpr u32 kSymW4Exp  = 1622016u;  // 12 * 135,168
constexpr u32 kW3Chunk   = 102400u;   // 8 * 12,800
constexpr u32 kW3Grp     = 12800u;    // 12,288 W3 + 512 FP16 S*512
constexpr u32 kW3MTail   = 49152u;    // 3 * 16,384 (Gate, Up, Down M*16)
constexpr u32 kW3Exp     = 12u * kW3Chunk + kW3MTail; // 1,277,952
constexpr u32 kBigCores  = 8u;        // KirinX90 physical big cores {18,16,14,12,10,8,6,4}

inline float fp16BitsToF32(uint16_t bits) noexcept {
    _Float16 h;
    std::memcpy(&h, &bits, 2);
    return float(h);
}

inline uint16_t f32ToFp16Bits(float v) noexcept {
    _Float16 h = static_cast<_Float16>(v);
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

inline int8_t quantRint8(float x) noexcept {
    float a = std::min(127.f, std::abs(x));
    int n = int(a);
    if (a - float(n) > 0.5f || (a - float(n) == 0.5f && (n & 1))) ++n;
    return int8_t(x < 0.f ? -n : n);
}

inline float siluF32(float x) noexcept {
    float c = x < -40.f ? -40.f : (x > 40.f ? 40.f : x);
    return x / (1.f + std::exp(-c));
}

#if PF70_HAS_NEON
// Fast 4-wide NEON FP32 SiLU(x) = x / (1 + exp(-clamp(x, -40, 40))), rel err < 2e-6 (cos > 0.99999999)
inline float32x4_t siluF32x4(float32x4_t x) noexcept {
    const float32x4_t z = vminq_f32(vdupq_n_f32(40.f), vmaxq_f32(vdupq_n_f32(-40.f), vnegq_f32(x)));
    const int32x4_t k = vcvtnq_s32_f32(vmulq_f32(z, vdupq_n_f32(1.44269504088896341f)));
    const float32x4_t kf = vcvtq_f32_s32(k);
    float32x4_t r = vfmsq_f32(z, kf, vdupq_n_f32(0.693145751953125f));
    r = vfmsq_f32(r, kf, vdupq_n_f32(1.428606765330187e-6f));
    float32x4_t p = vdupq_n_f32(1.f / 120.f);
    p = vfmaq_f32(vdupq_n_f32(1.f / 24.f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f / 6.f),  p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),       p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f),        p, r);
    p = vfmaq_f32(vdupq_n_f32(1.f),        p, r);
    const float32x4_t sc = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23));
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.f), vmulq_f32(p, sc)));
}

// Fast NEON FP16->FP32 scale conversion (256 entries * (1/512))
inline void loadScales256(const uint16_t *__restrict__ scGrp, float *__restrict__ scOut) noexcept {
    const float32x4_t vInv512 = vdupq_n_f32(1.f / 512.f);
    for (u32 n = 0; n < 256u; n += 8u) {
        float16x8_t h = vreinterpretq_f16_u16(vld1q_u16(scGrp + n));
        vst1q_f32(scOut + n,      vmulq_f32(vcvt_f32_f16(vget_low_f16(h)),  vInv512));
        vst1q_f32(scOut + n + 4u, vmulq_f32(vcvt_f32_f16(vget_high_f16(h)), vInv512));
    }
}

// Fast NEON sum of 128 signed int8 values scaled by 1/16 (for W3_G128_MTAIL gsumIn / gsumAct)
inline float sumS8x128Div16(const int8_t *__restrict__ p) noexcept {
    int16x8_t acc0 = vpaddlq_s8(vld1q_s8(p + 0u));
    int16x8_t acc1 = vpaddlq_s8(vld1q_s8(p + 16u));
    acc0 = vpadalq_s8(acc0, vld1q_s8(p + 32u));
    acc1 = vpadalq_s8(acc1, vld1q_s8(p + 48u));
    acc0 = vpadalq_s8(acc0, vld1q_s8(p + 64u));
    acc1 = vpadalq_s8(acc1, vld1q_s8(p + 80u));
    acc0 = vpadalq_s8(acc0, vld1q_s8(p + 96u));
    acc1 = vpadalq_s8(acc1, vld1q_s8(p + 112u));
    return float(vaddlvq_s16(vaddq_s16(acc0, acc1))) * (1.f / 16.f);
}
#endif

// Portable 16-byte signed int8 dot-product accumulator (ARMv8.2 sdot on KirinX90, NEON/scalar fallback)
#if PF70_HAS_NEON
inline int32x4_t dotS8x16(int32x4_t acc, int8x16_t a, int8x16_t b) noexcept {
#if PF70_HAS_SDOT
    return vdotq_s32(acc, a, b);
#else
    int16x8_t p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    int16x8_t p1 = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vpadalq_s16(vpadalq_s16(acc, p0), p1);
#endif
}
#endif

// Unpack PF70_A8_2K NZ layout ([4 ks, 32 m128, 16 k32, 128 m0, 32 k0]) -> contiguous row-major [valid, 2048] int8_t.
inline void unpackA2NzToRowMajor(csr::Cpu12 &cpu12, u32 valid, const int8_t *__restrict__ a2Nz,
                                 int8_t *__restrict__ a2RowMajor) {
    require(a2Nz && a2RowMajor && valid && valid <= 4096u);
    cpu12.parallelForTop(valid, valid >= 256u ? 32u : 16u, kBigCores, [&](u32 lo, u32 hi) {
        for (u32 t = lo; t < hi; ++t) {
            const int8_t *__restrict__ tokBase = a2Nz + (t >> 7) * 65536u + (t & 127u) * 32u;
            int8_t *__restrict__ dst = a2RowMajor + size_t(t) * 2048u;
            for (u32 ks = 0; ks < 4u; ++ks) {
                const int8_t *__restrict__ sp = tokBase + ks * (32u * 65536u);
                int8_t *__restrict__ dp = dst + ks * 512u;
                for (u32 kb = 0; kb < 16u; ++kb) {
                    const int8_t *s = sp + kb * 4096u;
                    int8_t *d = dp + kb * 32u;
#if PF70_HAS_NEON
                    vst1q_s8(d,      vld1q_s8(s));
                    vst1q_s8(d + 16, vld1q_s8(s + 16));
#else
                    std::memcpy(d, s, 32);
#endif
                }
            }
        }
    });
}

// ============================================================================
// 1. W8_G256 Microkernels (32-col L1D-tiled, 4-row x 4-col sdot register-blocked)
//    Weight group layout: [8(kf), 256(n), 32(k0)] int8_t + [256] fp16 scale*512
//    Tiling n in 32-col blocks (8 KiB) outer keeps every weight slice 100% L1D-hot
//    across all 64 rows (~1.4x faster than row-outer L2 streaming!).
// ============================================================================
inline void w8GroupAccum(const int8_t *__restrict__ aBlock, u32 nRows, u32 aRowStride,
                         const int8_t *__restrict__ wGrp, const uint16_t *__restrict__ scGrp,
                         float *__restrict__ yBlock, u32 yRowStride, bool init) noexcept {
    alignas(64) float sc[256];
    for (u32 n = 0; n < 256u; ++n) sc[n] = fp16BitsToF32(scGrp[n]) * (1.f / 512.f);

#if PF70_HAS_NEON
    const u32 nRows4 = nRows & ~3u;
    for (u32 n0 = 0; n0 < 256u; n0 += 32u) {
        for (u32 r = 0; r < nRows4; r += 4u) {
            const int8_t *a0 = aBlock + size_t(r + 0u) * aRowStride;
            const int8_t *a1 = aBlock + size_t(r + 1u) * aRowStride;
            const int8_t *a2 = aBlock + size_t(r + 2u) * aRowStride;
            const int8_t *a3 = aBlock + size_t(r + 3u) * aRowStride;
            float *y0 = yBlock + size_t(r + 0u) * yRowStride;
            float *y1 = yBlock + size_t(r + 1u) * yRowStride;
            float *y2 = yBlock + size_t(r + 2u) * yRowStride;
            float *y3 = yBlock + size_t(r + 3u) * yRowStride;

            for (u32 n = n0; n < n0 + 32u; n += 4u) {
                int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
                int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
                int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
                int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);
                const int8_t *wn = wGrp + n * 32u;
                for (u32 kf = 0; kf < 8u; ++kf) {
                    const int8_t *wk = wn + kf * 8192u;
                    const u32 kOff = kf * 32u;
                    int8x16_t w0a = vld1q_s8(wk + 0u * 32u),      w0b = vld1q_s8(wk + 0u * 32u + 16u);
                    int8x16_t w1a = vld1q_s8(wk + 1u * 32u),      w1b = vld1q_s8(wk + 1u * 32u + 16u);
                    int8x16_t w2a = vld1q_s8(wk + 2u * 32u),      w2b = vld1q_s8(wk + 2u * 32u + 16u);
                    int8x16_t w3a = vld1q_s8(wk + 3u * 32u),      w3b = vld1q_s8(wk + 3u * 32u + 16u);

                    int8x16_t x0a = vld1q_s8(a0 + kOff),          x0b = vld1q_s8(a0 + kOff + 16u);
                    c00 = dotS8x16(dotS8x16(c00, x0a, w0a), x0b, w0b);
                    c01 = dotS8x16(dotS8x16(c01, x0a, w1a), x0b, w1b);
                    c02 = dotS8x16(dotS8x16(c02, x0a, w2a), x0b, w2b);
                    c03 = dotS8x16(dotS8x16(c03, x0a, w3a), x0b, w3b);

                    int8x16_t x1a = vld1q_s8(a1 + kOff),          x1b = vld1q_s8(a1 + kOff + 16u);
                    c10 = dotS8x16(dotS8x16(c10, x1a, w0a), x1b, w0b);
                    c11 = dotS8x16(dotS8x16(c11, x1a, w1a), x1b, w1b);
                    c12 = dotS8x16(dotS8x16(c12, x1a, w2a), x1b, w2b);
                    c13 = dotS8x16(dotS8x16(c13, x1a, w3a), x1b, w3b);

                    int8x16_t x2a = vld1q_s8(a2 + kOff),          x2b = vld1q_s8(a2 + kOff + 16u);
                    c20 = dotS8x16(dotS8x16(c20, x2a, w0a), x2b, w0b);
                    c21 = dotS8x16(dotS8x16(c21, x2a, w1a), x2b, w1b);
                    c22 = dotS8x16(dotS8x16(c22, x2a, w2a), x2b, w2b);
                    c23 = dotS8x16(dotS8x16(c23, x2a, w3a), x2b, w3b);

                    int8x16_t x3a = vld1q_s8(a3 + kOff),          x3b = vld1q_s8(a3 + kOff + 16u);
                    c30 = dotS8x16(dotS8x16(c30, x3a, w0a), x3b, w0b);
                    c31 = dotS8x16(dotS8x16(c31, x3a, w1a), x3b, w1b);
                    c32 = dotS8x16(dotS8x16(c32, x3a, w2a), x3b, w2b);
                    c33 = dotS8x16(dotS8x16(c33, x3a, w3a), x3b, w3b);
                }
                float32x4_t vs = vld1q_f32(sc + n);
                auto hsum4 = [](int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d) -> float32x4_t {
                    int32x4_t ab = vpaddq_s32(a, b);
                    int32x4_t cd = vpaddq_s32(c, d);
                    return vcvtq_f32_s32(vpaddq_s32(ab, cd));
                };
                float32x4_t f0 = vmulq_f32(hsum4(c00, c01, c02, c03), vs);
                float32x4_t f1 = vmulq_f32(hsum4(c10, c11, c12, c13), vs);
                float32x4_t f2 = vmulq_f32(hsum4(c20, c21, c22, c23), vs);
                float32x4_t f3 = vmulq_f32(hsum4(c30, c31, c32, c33), vs);
                if (!init) {
                    f0 = vaddq_f32(vld1q_f32(y0 + n), f0);
                    f1 = vaddq_f32(vld1q_f32(y1 + n), f1);
                    f2 = vaddq_f32(vld1q_f32(y2 + n), f2);
                    f3 = vaddq_f32(vld1q_f32(y3 + n), f3);
                }
                vst1q_f32(y0 + n, f0);
                vst1q_f32(y1 + n, f1);
                vst1q_f32(y2 + n, f2);
                vst1q_f32(y3 + n, f3);
            }
        }
    }
    u32 r = nRows4;
#else
    u32 r = 0;
#endif
    for (; r < nRows; ++r) {
        const int8_t *ar = aBlock + size_t(r) * aRowStride;
        float *yr = yBlock + size_t(r) * yRowStride;
        for (u32 n = 0; n < 256u; ++n) {
            int32_t sum = 0;
#if PF70_HAS_NEON
            int32x4_t c = vdupq_n_s32(0);
            const int8_t *wn = wGrp + n * 32u;
            for (u32 kf = 0; kf < 8u; ++kf) {
                const int8_t *wk = wn + kf * 8192u;
                c = dotS8x16(c, vld1q_s8(ar + kf * 32u),       vld1q_s8(wk));
                c = dotS8x16(c, vld1q_s8(ar + kf * 32u + 16u), vld1q_s8(wk + 16u));
            }
            sum = vaddvq_s32(c);
#else
            for (u32 kf = 0; kf < 8u; ++kf) {
                const int8_t *wk = wGrp + (kf * 256u + n) * 32u;
                const int8_t *ak = ar + kf * 32u;
                for (u32 k0 = 0; k0 < 32u; ++k0) sum += int32_t(ak[k0]) * int32_t(wk[k0]);
            }
#endif
            float val = float(sum) * sc[n];
            yr[n] = init ? val : (yr[n] + val);
        }
    }
}

inline void cleanInvalidateRange(void *ptr, size_t bytes) noexcept {
#if defined(__aarch64__)
    uintptr_t p = reinterpret_cast<uintptr_t>(ptr) & ~uintptr_t(63u);
    const uintptr_t end = (reinterpret_cast<uintptr_t>(ptr) + bytes + 63u) & ~uintptr_t(63u);
    for (; p < end; p += 64u) asm volatile("dc civac, %0" :: "r"(p) : "memory");
    asm volatile("dsb sy" ::: "memory");
#else
    (void)ptr; (void)bytes;
#endif
}

// ============================================================================
// 2. Shared FFN on 8 Big Taishan Cores (W8_G256 shared_gu + SwiGLU + shared_down)
//    Deterministic row-partitioned execution (det = 0); writes or accumulates outBlock[valid * 2048] FP32.
// ============================================================================
inline void runSharedFfnCpuTileRange(csr::Cpu12 &cpu12, u32 layer, u32 valid, u32 tileLo, u32 tileHi,
                                     u32 capacity, bool isW3,
                                     const uint8_t *__restrict__ layerBank,
                                     const int8_t *__restrict__ a2RowMajor,
                                     const float *__restrict__ s2,
                                     const float *__restrict__ shGate,
                                     float *__restrict__ outBlock,
                                     bool addToBlock = false,
                                     bool aw4Attn = false) {
    require(layer < 40u && valid && valid <= 4096u && layerBank && a2RowMajor && s2 && shGate && outBlock);
    constexpr u32 kTileM = 32u;
    const u32 nTilesAll = (valid + kTileM - 1u) / kTileM;
    require(tileLo <= tileHi && tileHi <= nTilesAll);
    if (tileLo == tileHi) return;
    const u64 expStride = isW3 ? u64(kW3Exp) : u64(kSymW4Exp);
    const u64 w4Ch      = aw4Attn ? 139264ULL : u64(kW4Chunk);
    const u64 guOff     = u64(capacity) * expStride + u64(layer % 4u == 3u ? 96u : 128u) * w4Ch;
    const u64 downOff   = guOff + 16u * kW8Chunk;
    const uint8_t *guBase   = layerBank + guOff;
    const uint8_t *downBase = layerBank + downOff;

    const u32 subTiles = tileHi - tileLo;
    cpu12.parallelForTop(subTiles, 1u, kBigCores, [&](u32 subLo, u32 subHi) {
        const u32 tLo = tileLo + subLo, tHi = tileLo + subHi;
        alignas(64) float gateBuf[kTileM * 512u];
        alignas(64) float upBuf[kTileM * 512u];
        alignas(64) float downTmp[kTileM * 256u];
        alignas(64) int8_t actQ[kTileM * 512u];
        alignas(64) float actSc[kTileM];

        for (u32 ti = tLo; ti < tHi; ++ti) {
            const u32 m0 = ti * kTileM;
            const u32 mN = (valid - m0) < kTileM ? (valid - m0) : kTileM;
            const int8_t *aTile = a2RowMajor + size_t(m0) * 2048u;

            // shared_gu: nt=0,1 -> gateBuf[mN, 512]; nt=2,3 -> upBuf[mN, 512]
            for (u32 nt = 0; nt < 4u; ++nt) {
                float *dst = (nt < 2u) ? (gateBuf + nt * 256u) : (upBuf + (nt - 2u) * 256u);
                const uint8_t *wNt = guBase + size_t(nt) * 4u * kW8Chunk;
                for (u32 ks = 0; ks < 4u; ++ks) {
                    const uint8_t *ch = wNt + size_t(ks) * kW8Chunk;
                    for (u32 g = 0; g < 2u; ++g) {
                        const int8_t *wGrp = reinterpret_cast<const int8_t*>(ch + g * 65536u);
                        const uint16_t *scGrp = reinterpret_cast<const uint16_t*>(ch + 131072u + g * 512u);
                        w8GroupAccum(aTile + (ks * 2u + g) * 256u, mN, 2048u, wGrp, scGrp, dst, 512u, ks == 0u && g == 0u);
                    }
                }
            }

            // SwiGLU + row-wise A8 quantization (exact match with m6ref::expert)
            for (u32 r = 0; r < mN; ++r) {
                const float rs = s2[m0 + r];
                float *gr = gateBuf + size_t(r) * 512u;
                const float *ur = upBuf + size_t(r) * 512u;
                float mx = 0.f;
                for (u32 c = 0; c < 512u; ++c) {
                    float gv = float(_Float16(gr[c] * rs));
                    float uv = float(_Float16(ur[c] * rs));
                    float v = siluF32(gv) * uv;
                    gr[c] = v;
                    float av = std::abs(v);
                    if (av > mx) mx = av;
                }
                const float sc = (mx > 1.e-6f ? mx : 1.e-6f) * (1.f / 127.f);
                const float inv = 1.f / sc;
                actSc[r] = sc * shGate[m0 + r];
                int8_t *qr = actQ + size_t(r) * 512u;
#if PF70_HAS_NEON
                const float32x4_t vinv = vdupq_n_f32(inv);
                const float32x4_t vlo = vdupq_n_f32(-127.f), vhi = vdupq_n_f32(127.f);
                for (u32 c = 0; c < 512u; c += 16u) {
                    int32x4_t i0 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(gr + c + 0u),  vinv))));
                    int32x4_t i1 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(gr + c + 4u),  vinv))));
                    int32x4_t i2 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(gr + c + 8u),  vinv))));
                    int32x4_t i3 = vcvtnq_s32_f32(vminq_f32(vhi, vmaxq_f32(vlo, vmulq_f32(vld1q_f32(gr + c + 12u), vinv))));
                    int16x8_t h01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
                    int16x8_t h23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
                    vst1q_s8(qr + c, vcombine_s8(vqmovn_s16(h01), vqmovn_s16(h23)));
                }
#else
                for (u32 c = 0; c < 512u; ++c) qr[c] = quantRint8(gr[c] * inv);
#endif
            }

            // shared_down: 8 N-tiles x 1 W8 chunk (K=512 = 2 groups of 256) -> outBlock[m0..m0+mN, 2048]
            float *outTile = outBlock + size_t(m0) * 2048u;
            for (u32 nt = 0; nt < 8u; ++nt) {
                const uint8_t *ch = downBase + size_t(nt) * kW8Chunk;
                float *dst = outTile + nt * 256u;
                float *accDst = addToBlock ? downTmp : dst;
                const u32 accStride = addToBlock ? 256u : 2048u;
                for (u32 g = 0; g < 2u; ++g) {
                    const int8_t *wGrp = reinterpret_cast<const int8_t*>(ch + g * 65536u);
                    const uint16_t *scGrp = reinterpret_cast<const uint16_t*>(ch + 131072u + g * 512u);
                    w8GroupAccum(actQ + g * 256u, mN, 512u, wGrp, scGrp, accDst, accStride, g == 0u);
                }
                for (u32 r = 0; r < mN; ++r) {
                    const float sc = actSc[r];
                    const float *sr = accDst + size_t(r) * accStride;
                    float *yr = dst + size_t(r) * 2048u;
#if PF70_HAS_NEON
                    float32x4_t vsc = vdupq_n_f32(sc);
                    if (addToBlock) {
                        for (u32 c = 0; c < 256u; c += 4u)
                            vst1q_f32(yr + c, vfmaq_f32(vld1q_f32(yr + c), vld1q_f32(sr + c), vsc));
                    } else {
                        for (u32 c = 0; c < 256u; c += 4u)
                            vst1q_f32(yr + c, vmulq_f32(vld1q_f32(sr + c), vsc));
                    }
#else
                    if (addToBlock) {
                        for (u32 c = 0; c < 256u; ++c) yr[c] += sr[c] * sc;
                    } else {
                        for (u32 c = 0; c < 256u; ++c) yr[c] = sr[c] * sc;
                    }
#endif
                }
            }
        }
    });
}

inline void runSharedFfnCpuFromRowMajor(csr::Cpu12 &cpu12, u32 layer, u32 valid, u32 capacity, bool isW3,
                                        const uint8_t *__restrict__ layerBank,
                                        const int8_t *__restrict__ a2RowMajor,
                                        const float *__restrict__ s2,
                                        const float *__restrict__ shGate,
                                        float *__restrict__ outBlock,
                                        bool addToBlock = false,
                                        bool aw4Attn = false) {
    runSharedFfnCpuTileRange(cpu12, layer, valid, 0u, (valid + 31u) / 32u,
                             capacity, isW3, layerBank, a2RowMajor, s2, shGate, outBlock, addToBlock, aw4Attn);
}

// Parallel 8-Big-Core fused invalidate + Block[0..valid, 2048] += sharedStage + clean/invalidate!
inline void addSharedBlockParallel(csr::Cpu12 &cpu12, uint8_t *workArena,
                                   const float *__restrict__ sharedStage, u32 valid) {
    require(workArena && sharedStage && valid && valid <= 4096u);
    float *blkBase = reinterpret_cast<float*>(workArena + 248ULL * 1024ULL * 1024ULL);
    constexpr u32 kTileM = 32u;
    const u32 nTiles = (valid + kTileM - 1u) / kTileM;
    cpu12.parallelForTop(nTiles, 1u, kBigCores, [&](u32 tLo, u32 tHi) {
        for (u32 ti = tLo; ti < tHi; ++ti) {
            const u32 m0 = ti * kTileM;
            const u32 mN = (valid - m0) < kTileM ? (valid - m0) : kTileM;
            float *dst = blkBase + size_t(m0) * 2048ULL;
            const float *src = sharedStage + size_t(m0) * 2048ULL;
            const size_t bytes = size_t(mN) * 2048ULL * sizeof(float);
            (void)bytes;
#if defined(__OHOS__) && defined(__aarch64__)
            csr::civacNoBar(dst, 0, bytes);
            csr::civacBarrier();
#endif
            const size_t elems = size_t(mN) * 2048ULL;
            size_t i = 0;
#if PF70_HAS_NEON
            for (; i + 16ULL <= elems; i += 16ULL) {
                vst1q_f32(dst + i + 0u,  vaddq_f32(vld1q_f32(dst + i + 0u),  vld1q_f32(src + i + 0u)));
                vst1q_f32(dst + i + 4u,  vaddq_f32(vld1q_f32(dst + i + 4u),  vld1q_f32(src + i + 4u)));
                vst1q_f32(dst + i + 8u,  vaddq_f32(vld1q_f32(dst + i + 8u),  vld1q_f32(src + i + 8u)));
                vst1q_f32(dst + i + 12u, vaddq_f32(vld1q_f32(dst + i + 12u), vld1q_f32(src + i + 12u)));
            }
#endif
            for (; i < elems; ++i) dst[i] += src[i];
#if defined(__OHOS__) && defined(__aarch64__)
            csr::civacNoBar(dst, 0, bytes);
#endif
        }
#if defined(__OHOS__) && defined(__aarch64__)
        csr::civacBarrier();
#endif
    });
}

inline void runSharedFfnCpu(csr::Cpu12 &cpu12, u32 layer, u32 valid, u32 capacity, bool isW3,
                            const uint8_t *__restrict__ layerBank,
                            const int8_t *__restrict__ a2Nz,
                            const float *__restrict__ s2,
                            const float *__restrict__ shGate,
                            float *__restrict__ outBlock,
                            bool addToBlock = false,
                            bool aw4Attn = false) {
    thread_local std::vector<int8_t> a2Row;
    const size_t need = size_t(valid) * 2048u;
    if (a2Row.size() < need) a2Row.resize(need);
    unpackA2NzToRowMajor(cpu12, valid, a2Nz, a2Row.data());
    runSharedFfnCpuFromRowMajor(cpu12, layer, valid, capacity, isW3, layerBank, a2Row.data(), s2, shGate, outBlock, addToBlock, aw4Attn);
}

// Arena convenience wrapper for Tri-IP runner: reads A2/S2/shGate from workArena,
// writes (or accumulates if addToBlock=true) sharedBlock at workArena + 248 MiB + optional dc civac.
inline void runSharedFfnCpu(csr::Cpu12 &cpu12, u32 layer, u32 valid, u32 capacity, bool w3Trunk,
                            const uint8_t *__restrict__ layerBank,
                            uint8_t *__restrict__ workArena,
                            bool addToBlock = false, bool flushCache = true,
                            bool aw4Attn = false) {
    constexpr size_t kA2Off   = 224ULL * 1024ULL * 1024ULL;
    constexpr size_t kBlkOff  = 248ULL * 1024ULL * 1024ULL;
    constexpr size_t kS2Off   = 344ULL * 1024ULL * 1024ULL + 16ULL * 1024ULL;
    constexpr size_t kGateOff = 344ULL * 1024ULL * 1024ULL + 5248ULL * 1024ULL;
    const auto *a2Nz   = reinterpret_cast<const int8_t*>(workArena + kA2Off);
    const auto *s2     = reinterpret_cast<const float*>(workArena + kS2Off);
    const auto *shGate = reinterpret_cast<const float*>(workArena + kGateOff);
    auto *outBlock     = reinterpret_cast<float*>(workArena + kBlkOff);
    runSharedFfnCpu(cpu12, layer, valid, capacity, w3Trunk, layerBank, a2Nz, s2, shGate, outBlock, addToBlock, aw4Attn);
    if (flushCache) cleanInvalidateRange(outBlock, size_t(valid) * 2048u * sizeof(float));
}
