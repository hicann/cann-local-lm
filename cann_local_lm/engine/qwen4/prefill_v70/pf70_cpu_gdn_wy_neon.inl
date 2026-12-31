// Private modular unit included by pf70_cpu_gdn.h — do not include directly.

#if PF70_HAS_FP16_NEON
// Wave-2 Direct-FP16 NEON: convert lower-triangular FP32 [CHUNK,CHUNK] -> FP16 [CHUNK,CHUNK] in 1 pass
template<u32 CHUNK = 64u>
inline void convertLowerToHalf(const float *__restrict__ src, float16_t *__restrict__ dst, u32 count, float gain = 1.f) noexcept {
    if (gain == 1.f) {
        for (u32 i = 0; i < count; ++i) {
            const float *row = src + i * CHUNK;
            float16_t *drow = dst + i * CHUNK;
            const u32 n8 = (i + 8) & ~7u;
            for (u32 j = 0; j < n8; j += 8) {
                vst1q_f16(drow + j, vcombine_f16(vcvt_f16_f32(vld1q_f32(row + j)), vcvt_f16_f32(vld1q_f32(row + j + 4))));
            }
        }
    } else {
        const float32x4_t vg = vdupq_n_f32(gain);
        for (u32 i = 0; i < count; ++i) {
            const float *row = src + i * CHUNK;
            float16_t *drow = dst + i * CHUNK;
            const u32 n8 = (i + 8) & ~7u;
            for (u32 j = 0; j < n8; j += 8) {
                vst1q_f16(drow + j, vcombine_f16(vcvt_f16_f32(vmulq_f32(vld1q_f32(row + j), vg)),
                                                 vcvt_f16_f32(vmulq_f32(vld1q_f32(row + j + 4), vg))));
            }
        }
    }
}

// Wave-5 Dual-Scaled Lower-Triangular FP32 -> FP16 converter:
// Fuses R -> hMw = R * diag(beta*d) and hMu = R * diag(beta*8) in ONE 512-elem pass,
// zero-padding strictly above diagonal up to 8-aligned column so 8x16 lowerTriMul runs branch-free!
template<u32 CHUNK>
inline void convertLowerScaledDual(const float *__restrict__ R,
                                   const float *__restrict__ sW, float16_t *__restrict__ hMw,
                                   const float *__restrict__ sU, float16_t *__restrict__ hMu,
                                   u32 count) noexcept {
    for (u32 i = 0; i < count; ++i) {
        const float *row = R + i * CHUNK;
        float16_t *dw = hMw + i * CHUNK, *du = hMu + i * CHUNK;
        const u32 n8 = (i + 8u) & ~7u;
        for (u32 j = 0; j < n8; j += 8u) {
            float32x4_t r0 = vld1q_f32(row + j), r1 = vld1q_f32(row + j + 4);
            vst1q_f16(dw + j, vcombine_f16(vcvt_f16_f32(vmulq_f32(r0, vld1q_f32(sW + j))),
                                           vcvt_f16_f32(vmulq_f32(r1, vld1q_f32(sW + j + 4)))));
            vst1q_f16(du + j, vcombine_f16(vcvt_f16_f32(vmulq_f32(r0, vld1q_f32(sU + j))),
                                           vcvt_f16_f32(vmulq_f32(r1, vld1q_f32(sU + j + 4)))));
        }
        for (u32 j = i + 1u; j < n8; ++j) { dw[j] = float16_t(0.f); du[j] = float16_t(0.f); }
    }
}

// Wave-5 Peak-Roofline 8x16 d-Outer Lower-Triangular FP16 GEMM (5.33 FMAs/load, 26 NEON regs, 0 spills!).
// Requires L[i, j] == 0 for i < j < ((i + 8) & ~7u) so the diagonal 8x8 block fuses into the main loop!
template<u32 CHUNK, u32 NCOLS>
inline void lowerTriMul8x16_f16H(const float16_t *__restrict__ L, const float16_t *__restrict__ X,
                                 float16_t *__restrict__ C, u32 count) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    for (u32 d = 0; d < NCOLS; d += 16u) {
        u32 i0 = 0;
        for (; i0 + 8u <= count; i0 += 8u) {
            const float16_t *l0 = L + (i0 + 0) * CHUNK, *l1 = L + (i0 + 1) * CHUNK;
            const float16_t *l2 = L + (i0 + 2) * CHUNK, *l3 = L + (i0 + 3) * CHUNK;
            const float16_t *l4 = L + (i0 + 4) * CHUNK, *l5 = L + (i0 + 5) * CHUNK;
            const float16_t *l6 = L + (i0 + 6) * CHUNK, *l7 = L + (i0 + 7) * CHUNK;
            float16x8_t c00 = z, c01 = z, c10 = z, c11 = z, c20 = z, c21 = z, c30 = z, c31 = z;
            float16x8_t c40 = z, c41 = z, c50 = z, c51 = z, c60 = z, c61 = z, c70 = z, c71 = z;
            for (u32 m = 0; m <= i0; m += 8u) {
                float16x8_t v0 = vld1q_f16(l0 + m), v1 = vld1q_f16(l1 + m);
                float16x8_t v2 = vld1q_f16(l2 + m), v3 = vld1q_f16(l3 + m);
                float16x8_t v4 = vld1q_f16(l4 + m), v5 = vld1q_f16(l5 + m);
                float16x8_t v6 = vld1q_f16(l6 + m), v7 = vld1q_f16(l7 + m);
#define LT8_STEP(P) do { \
                    const float16_t *xm = X + (m + (P)) * NCOLS + d; \
                    float16x8_t x0 = vld1q_f16(xm + 0), x1 = vld1q_f16(xm + 8); \
                    c00 = vfmaq_laneq_f16(c00, x0, v0, P); c01 = vfmaq_laneq_f16(c01, x1, v0, P); \
                    c10 = vfmaq_laneq_f16(c10, x0, v1, P); c11 = vfmaq_laneq_f16(c11, x1, v1, P); \
                    c20 = vfmaq_laneq_f16(c20, x0, v2, P); c21 = vfmaq_laneq_f16(c21, x1, v2, P); \
                    c30 = vfmaq_laneq_f16(c30, x0, v3, P); c31 = vfmaq_laneq_f16(c31, x1, v3, P); \
                    c40 = vfmaq_laneq_f16(c40, x0, v4, P); c41 = vfmaq_laneq_f16(c41, x1, v4, P); \
                    c50 = vfmaq_laneq_f16(c50, x0, v5, P); c51 = vfmaq_laneq_f16(c51, x1, v5, P); \
                    c60 = vfmaq_laneq_f16(c60, x0, v6, P); c61 = vfmaq_laneq_f16(c61, x1, v6, P); \
                    c70 = vfmaq_laneq_f16(c70, x0, v7, P); c71 = vfmaq_laneq_f16(c71, x1, v7, P); \
                } while (0)
                LT8_STEP(0); LT8_STEP(1); LT8_STEP(2); LT8_STEP(3);
                LT8_STEP(4); LT8_STEP(5); LT8_STEP(6); LT8_STEP(7);
#undef LT8_STEP
            }
            vst1q_f16(C + (i0 + 0) * NCOLS + d + 0, c00); vst1q_f16(C + (i0 + 0) * NCOLS + d + 8, c01);
            vst1q_f16(C + (i0 + 1) * NCOLS + d + 0, c10); vst1q_f16(C + (i0 + 1) * NCOLS + d + 8, c11);
            vst1q_f16(C + (i0 + 2) * NCOLS + d + 0, c20); vst1q_f16(C + (i0 + 2) * NCOLS + d + 8, c21);
            vst1q_f16(C + (i0 + 3) * NCOLS + d + 0, c30); vst1q_f16(C + (i0 + 3) * NCOLS + d + 8, c31);
            vst1q_f16(C + (i0 + 4) * NCOLS + d + 0, c40); vst1q_f16(C + (i0 + 4) * NCOLS + d + 8, c41);
            vst1q_f16(C + (i0 + 5) * NCOLS + d + 0, c50); vst1q_f16(C + (i0 + 5) * NCOLS + d + 8, c51);
            vst1q_f16(C + (i0 + 6) * NCOLS + d + 0, c60); vst1q_f16(C + (i0 + 6) * NCOLS + d + 8, c61);
            vst1q_f16(C + (i0 + 7) * NCOLS + d + 0, c70); vst1q_f16(C + (i0 + 7) * NCOLS + d + 8, c71);
        }
        for (u32 i = i0; i < count; ++i) {
            const float16_t *lRow = L + i * CHUNK;
            float16x8_t a0 = z, a1 = z;
            u32 m = 0;
            for (; m + 8u <= i + 1u; m += 8u) {
                float16x8_t lv = vld1q_f16(lRow + m);
#define LT1_STEP(P) do { \
                    const float16_t *xm = X + (m + (P)) * NCOLS + d; \
                    a0 = vfmaq_laneq_f16(a0, vld1q_f16(xm + 0), lv, P); \
                    a1 = vfmaq_laneq_f16(a1, vld1q_f16(xm + 8), lv, P); \
                } while (0)
                LT1_STEP(0); LT1_STEP(1); LT1_STEP(2); LT1_STEP(3);
                LT1_STEP(4); LT1_STEP(5); LT1_STEP(6); LT1_STEP(7);
#undef LT1_STEP
            }
            for (; m <= i; ++m) {
                float16x8_t lv = vdupq_n_f16(lRow[m]);
                const float16_t *xm = X + m * NCOLS + d;
                a0 = vfmaq_f16(a0, lv, vld1q_f16(xm + 0));
                a1 = vfmaq_f16(a1, lv, vld1q_f16(xm + 8));
            }
            vst1q_f16(C + i * NCOLS + d + 0, a0);
            vst1q_f16(C + i * NCOLS + d + 8, a1);
        }
    }
}

// Wave-5 Single-Pass Column-Slab Fused Q@S + (U - W@S) + StateUpdate!
// Reads each 4 KiB contiguous column-slab S_slab[vb] ONCE from L2 into L1D, runs 8x16 Q@S,
// 8x16 W@S -> Eff & stack-resident 1 KiB wtSlab, then 8x16 S_slab = dLast*S_slab + 0.125*KhT@wtSlab!
// 5.33 FMAs/load across all 3.14M MACs/chunk, zero 256B-strided state accesses, zero hWt buffer!
template<u32 CHUNK, u32 NCOLS>
inline void fusedQsWsUpdateState_f16H(const float16_t *__restrict__ Qh,
                                      const float16_t *__restrict__ W,
                                      const float16_t *__restrict__ U,
                                      const float16_t *__restrict__ KhT,
                                      const float *__restrict__ tail,
                                      float dLast,
                                      float16_t *__restrict__ sSlab,
                                      float16_t *__restrict__ QS,
                                      float16_t *__restrict__ Eff,
                                      u32 M) noexcept {
    static constexpr u32 NSLABS = NCOLS / 16u;
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    const float16x8_t vd = vdupq_n_f16(float16_t(dLast));
    const float16x8_t vUnlift = vdupq_n_f16(float16_t(0.125f));
    alignas(64) float16_t wtSlab[CHUNK * 16u];
    alignas(64) float16_t tailH[CHUNK];
    for (u32 r = 0; r < M; ++r) tailH[r] = float16_t(tail[r] * 0.125f);

    for (u32 vb = 0; vb < NSLABS; ++vb) {
        float16_t *slab = sSlab + vb * 2048u;
        const u32 n = vb * 16u;

        // Phase A: QS[0..M-1, n..n+15] = Qh[0..M-1, 0..127] @ slab[0..127, 0..15] (8x16)
        u32 i = 0;
        for (; i + 8u <= M; i += 8u) {
            const float16_t *a0 = Qh + (i + 0) * 128, *a1 = Qh + (i + 1) * 128;
            const float16_t *a2 = Qh + (i + 2) * 128, *a3 = Qh + (i + 3) * 128;
            const float16_t *a4 = Qh + (i + 4) * 128, *a5 = Qh + (i + 5) * 128;
            const float16_t *a6 = Qh + (i + 6) * 128, *a7 = Qh + (i + 7) * 128;
            float16x8_t c00 = z, c01 = z, c10 = z, c11 = z, c20 = z, c21 = z, c30 = z, c31 = z;
            float16x8_t c40 = z, c41 = z, c50 = z, c51 = z, c60 = z, c61 = z, c70 = z, c71 = z;
            for (u32 k = 0; k < 128u; k += 8u) {
                float16x8_t va0 = vld1q_f16(a0 + k), va1 = vld1q_f16(a1 + k);
                float16x8_t va2 = vld1q_f16(a2 + k), va3 = vld1q_f16(a3 + k);
                float16x8_t va4 = vld1q_f16(a4 + k), va5 = vld1q_f16(a5 + k);
                float16x8_t va6 = vld1q_f16(a6 + k), va7 = vld1q_f16(a7 + k);
#define STEP_FQS8(L) do { \
                    const float16_t *bk = slab + (k + (L)) * 16u; \
                    float16x8_t b0 = vld1q_f16(bk + 0), b1 = vld1q_f16(bk + 8); \
                    c00 = vfmaq_laneq_f16(c00, b0, va0, L); c01 = vfmaq_laneq_f16(c01, b1, va0, L); \
                    c10 = vfmaq_laneq_f16(c10, b0, va1, L); c11 = vfmaq_laneq_f16(c11, b1, va1, L); \
                    c20 = vfmaq_laneq_f16(c20, b0, va2, L); c21 = vfmaq_laneq_f16(c21, b1, va2, L); \
                    c30 = vfmaq_laneq_f16(c30, b0, va3, L); c31 = vfmaq_laneq_f16(c31, b1, va3, L); \
                    c40 = vfmaq_laneq_f16(c40, b0, va4, L); c41 = vfmaq_laneq_f16(c41, b1, va4, L); \
                    c50 = vfmaq_laneq_f16(c50, b0, va5, L); c51 = vfmaq_laneq_f16(c51, b1, va5, L); \
                    c60 = vfmaq_laneq_f16(c60, b0, va6, L); c61 = vfmaq_laneq_f16(c61, b1, va6, L); \
                    c70 = vfmaq_laneq_f16(c70, b0, va7, L); c71 = vfmaq_laneq_f16(c71, b1, va7, L); \
                } while (0)
                STEP_FQS8(0); STEP_FQS8(1); STEP_FQS8(2); STEP_FQS8(3);
                STEP_FQS8(4); STEP_FQS8(5); STEP_FQS8(6); STEP_FQS8(7);
#undef STEP_FQS8
            }
            vst1q_f16(QS + (i + 0) * NCOLS + n + 0, c00); vst1q_f16(QS + (i + 0) * NCOLS + n + 8, c01);
            vst1q_f16(QS + (i + 1) * NCOLS + n + 0, c10); vst1q_f16(QS + (i + 1) * NCOLS + n + 8, c11);
            vst1q_f16(QS + (i + 2) * NCOLS + n + 0, c20); vst1q_f16(QS + (i + 2) * NCOLS + n + 8, c21);
            vst1q_f16(QS + (i + 3) * NCOLS + n + 0, c30); vst1q_f16(QS + (i + 3) * NCOLS + n + 8, c31);
            vst1q_f16(QS + (i + 4) * NCOLS + n + 0, c40); vst1q_f16(QS + (i + 4) * NCOLS + n + 8, c41);
            vst1q_f16(QS + (i + 5) * NCOLS + n + 0, c50); vst1q_f16(QS + (i + 5) * NCOLS + n + 8, c51);
            vst1q_f16(QS + (i + 6) * NCOLS + n + 0, c60); vst1q_f16(QS + (i + 6) * NCOLS + n + 8, c61);
            vst1q_f16(QS + (i + 7) * NCOLS + n + 0, c70); vst1q_f16(QS + (i + 7) * NCOLS + n + 8, c71);
        }
        for (; i < M; ++i) {
            const float16_t *ai = Qh + i * 128;
            float16x8_t c0 = z, c1 = z;
            for (u32 k = 0; k < 128u; k += 8u) {
                float16x8_t va = vld1q_f16(ai + k);
#define STEP_FQS1(L) do { \
                    const float16_t *bk = slab + (k + (L)) * 16u; \
                    c0 = vfmaq_laneq_f16(c0, vld1q_f16(bk + 0), va, L); \
                    c1 = vfmaq_laneq_f16(c1, vld1q_f16(bk + 8), va, L); \
                } while (0)
                STEP_FQS1(0); STEP_FQS1(1); STEP_FQS1(2); STEP_FQS1(3);
                STEP_FQS1(4); STEP_FQS1(5); STEP_FQS1(6); STEP_FQS1(7);
#undef STEP_FQS1
            }
            vst1q_f16(QS + i * NCOLS + n + 0, c0); vst1q_f16(QS + i * NCOLS + n + 8, c1);
        }

        // Phase B: Eff = U - W @ slab, wtSlab = (tail*0.125) * Eff (8x16, slab still 100% L1D-hot!)
        auto epiRow = [&](u32 r, float16x8_t p0, float16x8_t p1) {
            const float16_t *ur = U + r * NCOLS + n;
            float16_t *er = Eff + r * NCOLS + n;
            float16_t *wr = wtSlab + r * 16u;
            const float16x8_t vtt = vdupq_n_f16(tailH[r]);
            float16x8_t d0 = vsubq_f16(vld1q_f16(ur + 0), p0);
            float16x8_t d1 = vsubq_f16(vld1q_f16(ur + 8), p1);
            vst1q_f16(er + 0, d0); vst1q_f16(er + 8, d1);
            vst1q_f16(wr + 0, vmulq_f16(d0, vtt)); vst1q_f16(wr + 8, vmulq_f16(d1, vtt));
        };
        i = 0;
        for (; i + 8u <= M; i += 8u) {
            const float16_t *a0 = W + (i + 0) * 128, *a1 = W + (i + 1) * 128;
            const float16_t *a2 = W + (i + 2) * 128, *a3 = W + (i + 3) * 128;
            const float16_t *a4 = W + (i + 4) * 128, *a5 = W + (i + 5) * 128;
            const float16_t *a6 = W + (i + 6) * 128, *a7 = W + (i + 7) * 128;
            float16x8_t c00 = z, c01 = z, c10 = z, c11 = z, c20 = z, c21 = z, c30 = z, c31 = z;
            float16x8_t c40 = z, c41 = z, c50 = z, c51 = z, c60 = z, c61 = z, c70 = z, c71 = z;
            for (u32 k = 0; k < 128u; k += 8u) {
                float16x8_t va0 = vld1q_f16(a0 + k), va1 = vld1q_f16(a1 + k);
                float16x8_t va2 = vld1q_f16(a2 + k), va3 = vld1q_f16(a3 + k);
                float16x8_t va4 = vld1q_f16(a4 + k), va5 = vld1q_f16(a5 + k);
                float16x8_t va6 = vld1q_f16(a6 + k), va7 = vld1q_f16(a7 + k);
#define STEP_FWS8(L) do { \
                    const float16_t *bk = slab + (k + (L)) * 16u; \
                    float16x8_t b0 = vld1q_f16(bk + 0), b1 = vld1q_f16(bk + 8); \
                    c00 = vfmaq_laneq_f16(c00, b0, va0, L); c01 = vfmaq_laneq_f16(c01, b1, va0, L); \
                    c10 = vfmaq_laneq_f16(c10, b0, va1, L); c11 = vfmaq_laneq_f16(c11, b1, va1, L); \
                    c20 = vfmaq_laneq_f16(c20, b0, va2, L); c21 = vfmaq_laneq_f16(c21, b1, va2, L); \
                    c30 = vfmaq_laneq_f16(c30, b0, va3, L); c31 = vfmaq_laneq_f16(c31, b1, va3, L); \
                    c40 = vfmaq_laneq_f16(c40, b0, va4, L); c41 = vfmaq_laneq_f16(c41, b1, va4, L); \
                    c50 = vfmaq_laneq_f16(c50, b0, va5, L); c51 = vfmaq_laneq_f16(c51, b1, va5, L); \
                    c60 = vfmaq_laneq_f16(c60, b0, va6, L); c61 = vfmaq_laneq_f16(c61, b1, va6, L); \
                    c70 = vfmaq_laneq_f16(c70, b0, va7, L); c71 = vfmaq_laneq_f16(c71, b1, va7, L); \
                } while (0)
                STEP_FWS8(0); STEP_FWS8(1); STEP_FWS8(2); STEP_FWS8(3);
                STEP_FWS8(4); STEP_FWS8(5); STEP_FWS8(6); STEP_FWS8(7);
#undef STEP_FWS8
            }
            epiRow(i + 0, c00, c01); epiRow(i + 1, c10, c11);
            epiRow(i + 2, c20, c21); epiRow(i + 3, c30, c31);
            epiRow(i + 4, c40, c41); epiRow(i + 5, c50, c51);
            epiRow(i + 6, c60, c61); epiRow(i + 7, c70, c71);
        }
        for (; i < M; ++i) {
            const float16_t *ai = W + i * 128;
            float16x8_t c0 = z, c1 = z;
            for (u32 k = 0; k < 128u; k += 8u) {
                float16x8_t va = vld1q_f16(ai + k);
#define STEP_FWS1(L) do { \
                    const float16_t *bk = slab + (k + (L)) * 16u; \
                    c0 = vfmaq_laneq_f16(c0, vld1q_f16(bk + 0), va, L); \
                    c1 = vfmaq_laneq_f16(c1, vld1q_f16(bk + 8), va, L); \
                } while (0)
                STEP_FWS1(0); STEP_FWS1(1); STEP_FWS1(2); STEP_FWS1(3);
                STEP_FWS1(4); STEP_FWS1(5); STEP_FWS1(6); STEP_FWS1(7);
#undef STEP_FWS1
            }
            epiRow(i, c0, c1);
        }

        // Phase C: slab = dLast * slab + 0.125 * (KhT[128, M] @ wtSlab[M, 16]) (8x16, both L1D-hot!)
        if (M == CHUNK && CHUNK == 16u) {
            for (u32 k = 0; k < 128u; k += 8u) {
                const float16_t *kt0 = KhT + (k + 0u) * 16u, *kt1 = KhT + (k + 1u) * 16u;
                const float16_t *kt2 = KhT + (k + 2u) * 16u, *kt3 = KhT + (k + 3u) * 16u;
                const float16_t *kt4 = KhT + (k + 4u) * 16u, *kt5 = KhT + (k + 5u) * 16u;
                const float16_t *kt6 = KhT + (k + 6u) * 16u, *kt7 = KhT + (k + 7u) * 16u;
                float16x8_t a00 = z, a01 = z, a10 = z, a11 = z, a20 = z, a21 = z, a30 = z, a31 = z;
                float16x8_t a40 = z, a41 = z, a50 = z, a51 = z, a60 = z, a61 = z, a70 = z, a71 = z;
                for (u32 t = 0; t < 16u; t += 8u) {
                    float16x8_t vk0 = vld1q_f16(kt0 + t), vk1 = vld1q_f16(kt1 + t);
                    float16x8_t vk2 = vld1q_f16(kt2 + t), vk3 = vld1q_f16(kt3 + t);
                    float16x8_t vk4 = vld1q_f16(kt4 + t), vk5 = vld1q_f16(kt5 + t);
                    float16x8_t vk6 = vld1q_f16(kt6 + t), vk7 = vld1q_f16(kt7 + t);
#define STEP_FUT16(L) do { \
                        const float16_t *wt = wtSlab + (t + (L)) * 16u; \
                        float16x8_t w0 = vld1q_f16(wt + 0), w1 = vld1q_f16(wt + 8); \
                        a00 = vfmaq_laneq_f16(a00, w0, vk0, L); a01 = vfmaq_laneq_f16(a01, w1, vk0, L); \
                        a10 = vfmaq_laneq_f16(a10, w0, vk1, L); a11 = vfmaq_laneq_f16(a11, w1, vk1, L); \
                        a20 = vfmaq_laneq_f16(a20, w0, vk2, L); a21 = vfmaq_laneq_f16(a21, w1, vk2, L); \
                        a30 = vfmaq_laneq_f16(a30, w0, vk3, L); a31 = vfmaq_laneq_f16(a31, w1, vk3, L); \
                        a40 = vfmaq_laneq_f16(a40, w0, vk4, L); a41 = vfmaq_laneq_f16(a41, w1, vk4, L); \
                        a50 = vfmaq_laneq_f16(a50, w0, vk5, L); a51 = vfmaq_laneq_f16(a51, w1, vk5, L); \
                        a60 = vfmaq_laneq_f16(a60, w0, vk6, L); a61 = vfmaq_laneq_f16(a61, w1, vk6, L); \
                        a70 = vfmaq_laneq_f16(a70, w0, vk7, L); a71 = vfmaq_laneq_f16(a71, w1, vk7, L); \
                    } while (0)
                    STEP_FUT16(0); STEP_FUT16(1); STEP_FUT16(2); STEP_FUT16(3);
                    STEP_FUT16(4); STEP_FUT16(5); STEP_FUT16(6); STEP_FUT16(7);
#undef STEP_FUT16
                }
#define UPD_SLAB16(R, u0, u1) do { \
                    float16_t *sr = slab + (k + (R)) * 16u; \
                    vst1q_f16(sr + 0, vfmaq_f16(vmulq_f16(vld1q_f16(sr + 0), vd), u0, vUnlift)); \
                    vst1q_f16(sr + 8, vfmaq_f16(vmulq_f16(vld1q_f16(sr + 8), vd), u1, vUnlift)); \
                } while (0)
                UPD_SLAB16(0, a00, a01); UPD_SLAB16(1, a10, a11);
                UPD_SLAB16(2, a20, a21); UPD_SLAB16(3, a30, a31);
                UPD_SLAB16(4, a40, a41); UPD_SLAB16(5, a50, a51);
                UPD_SLAB16(6, a60, a61); UPD_SLAB16(7, a70, a71);
#undef UPD_SLAB16
            }
            continue;
        }
        for (u32 k = 0; k < 128u; k += 8u) {
            const float16_t *kt0 = KhT + (k + 0u) * CHUNK, *kt1 = KhT + (k + 1u) * CHUNK;
            const float16_t *kt2 = KhT + (k + 2u) * CHUNK, *kt3 = KhT + (k + 3u) * CHUNK;
            const float16_t *kt4 = KhT + (k + 4u) * CHUNK, *kt5 = KhT + (k + 5u) * CHUNK;
            const float16_t *kt6 = KhT + (k + 6u) * CHUNK, *kt7 = KhT + (k + 7u) * CHUNK;
            float16x8_t a00 = z, a01 = z, a10 = z, a11 = z, a20 = z, a21 = z, a30 = z, a31 = z;
            float16x8_t a40 = z, a41 = z, a50 = z, a51 = z, a60 = z, a61 = z, a70 = z, a71 = z;
            u32 t = 0;
            for (; t + 8u <= M; t += 8u) {
                float16x8_t vk0 = vld1q_f16(kt0 + t), vk1 = vld1q_f16(kt1 + t);
                float16x8_t vk2 = vld1q_f16(kt2 + t), vk3 = vld1q_f16(kt3 + t);
                float16x8_t vk4 = vld1q_f16(kt4 + t), vk5 = vld1q_f16(kt5 + t);
                float16x8_t vk6 = vld1q_f16(kt6 + t), vk7 = vld1q_f16(kt7 + t);
#define STEP_FUT8(L) do { \
                    const float16_t *wt = wtSlab + (t + (L)) * 16u; \
                    float16x8_t w0 = vld1q_f16(wt + 0), w1 = vld1q_f16(wt + 8); \
                    a00 = vfmaq_laneq_f16(a00, w0, vk0, L); a01 = vfmaq_laneq_f16(a01, w1, vk0, L); \
                    a10 = vfmaq_laneq_f16(a10, w0, vk1, L); a11 = vfmaq_laneq_f16(a11, w1, vk1, L); \
                    a20 = vfmaq_laneq_f16(a20, w0, vk2, L); a21 = vfmaq_laneq_f16(a21, w1, vk2, L); \
                    a30 = vfmaq_laneq_f16(a30, w0, vk3, L); a31 = vfmaq_laneq_f16(a31, w1, vk3, L); \
                    a40 = vfmaq_laneq_f16(a40, w0, vk4, L); a41 = vfmaq_laneq_f16(a41, w1, vk4, L); \
                    a50 = vfmaq_laneq_f16(a50, w0, vk5, L); a51 = vfmaq_laneq_f16(a51, w1, vk5, L); \
                    a60 = vfmaq_laneq_f16(a60, w0, vk6, L); a61 = vfmaq_laneq_f16(a61, w1, vk6, L); \
                    a70 = vfmaq_laneq_f16(a70, w0, vk7, L); a71 = vfmaq_laneq_f16(a71, w1, vk7, L); \
                } while (0)
                STEP_FUT8(0); STEP_FUT8(1); STEP_FUT8(2); STEP_FUT8(3);
                STEP_FUT8(4); STEP_FUT8(5); STEP_FUT8(6); STEP_FUT8(7);
#undef STEP_FUT8
            }
            for (; t < M; ++t) {
                const float16_t *wt = wtSlab + t * 16u;
                float16x8_t w0 = vld1q_f16(wt + 0), w1 = vld1q_f16(wt + 8);
                a00 = vfmaq_f16(a00, w0, vdupq_n_f16(kt0[t])); a01 = vfmaq_f16(a01, w1, vdupq_n_f16(kt0[t]));
                a10 = vfmaq_f16(a10, w0, vdupq_n_f16(kt1[t])); a11 = vfmaq_f16(a11, w1, vdupq_n_f16(kt1[t]));
                a20 = vfmaq_f16(a20, w0, vdupq_n_f16(kt2[t])); a21 = vfmaq_f16(a21, w1, vdupq_n_f16(kt2[t]));
                a30 = vfmaq_f16(a30, w0, vdupq_n_f16(kt3[t])); a31 = vfmaq_f16(a31, w1, vdupq_n_f16(kt3[t]));
                a40 = vfmaq_f16(a40, w0, vdupq_n_f16(kt4[t])); a41 = vfmaq_f16(a41, w1, vdupq_n_f16(kt4[t]));
                a50 = vfmaq_f16(a50, w0, vdupq_n_f16(kt5[t])); a51 = vfmaq_f16(a51, w1, vdupq_n_f16(kt5[t]));
                a60 = vfmaq_f16(a60, w0, vdupq_n_f16(kt6[t])); a61 = vfmaq_f16(a61, w1, vdupq_n_f16(kt6[t]));
                a70 = vfmaq_f16(a70, w0, vdupq_n_f16(kt7[t])); a71 = vfmaq_f16(a71, w1, vdupq_n_f16(kt7[t]));
            }
#define UPD_SLAB8(R, u0, u1) do { \
                float16_t *sr = slab + (k + (R)) * 16u; \
                vst1q_f16(sr + 0, vfmaq_f16(vmulq_f16(vld1q_f16(sr + 0), vd), u0, vUnlift)); \
                vst1q_f16(sr + 8, vfmaq_f16(vmulq_f16(vld1q_f16(sr + 8), vd), u1, vUnlift)); \
            } while (0)
            UPD_SLAB8(0, a00, a01); UPD_SLAB8(1, a10, a11);
            UPD_SLAB8(2, a20, a21); UPD_SLAB8(3, a30, a31);
            UPD_SLAB8(4, a40, a41); UPD_SLAB8(5, a50, a51);
            UPD_SLAB8(6, a60, a61); UPD_SLAB8(7, a70, a71);
#undef UPD_SLAB8
        }
    }
}

// Single-V-Head Direct-FP16 4x32 GEMM: C_h[M,128] = A_h[M,128] * B_h[128,128] (for overflow V-head tasks!)
inline void gemmMx128x128_f16H(const float16_t *__restrict__ A, const float16_t *__restrict__ B,
                               float16_t *__restrict__ C, u32 M) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    u32 i = 0;
    for (; i + 4 <= M; i += 4) {
        const float16_t *a0 = A + (i + 0) * 128, *a1 = A + (i + 1) * 128;
        const float16_t *a2 = A + (i + 2) * 128, *a3 = A + (i + 3) * 128;
        for (u32 n = 0; n < 128; n += 32) {
            float16x8_t c00 = z, c01 = z, c02 = z, c03 = z;
            float16x8_t c10 = z, c11 = z, c12 = z, c13 = z;
            float16x8_t c20 = z, c21 = z, c22 = z, c23 = z;
            float16x8_t c30 = z, c31 = z, c32 = z, c33 = z;
            for (u32 k = 0; k < 128; k += 8) {
                float16x8_t va0 = vld1q_f16(a0 + k), va1 = vld1q_f16(a1 + k);
                float16x8_t va2 = vld1q_f16(a2 + k), va3 = vld1q_f16(a3 + k);
#define STEP_KH128(L) do { \
                    const float16_t *bk = B + (k + (L)) * 128 + n; \
                    float16x8_t b0 = vld1q_f16(bk + 0), b1 = vld1q_f16(bk + 8); \
                    float16x8_t b2 = vld1q_f16(bk + 16), b3 = vld1q_f16(bk + 24); \
                    c00 = vfmaq_laneq_f16(c00, b0, va0, L); c01 = vfmaq_laneq_f16(c01, b1, va0, L); \
                    c02 = vfmaq_laneq_f16(c02, b2, va0, L); c03 = vfmaq_laneq_f16(c03, b3, va0, L); \
                    c10 = vfmaq_laneq_f16(c10, b0, va1, L); c11 = vfmaq_laneq_f16(c11, b1, va1, L); \
                    c12 = vfmaq_laneq_f16(c12, b2, va1, L); c13 = vfmaq_laneq_f16(c13, b3, va1, L); \
                    c20 = vfmaq_laneq_f16(c20, b0, va2, L); c21 = vfmaq_laneq_f16(c21, b1, va2, L); \
                    c22 = vfmaq_laneq_f16(c22, b2, va2, L); c23 = vfmaq_laneq_f16(c23, b3, va2, L); \
                    c30 = vfmaq_laneq_f16(c30, b0, va3, L); c31 = vfmaq_laneq_f16(c31, b1, va3, L); \
                    c32 = vfmaq_laneq_f16(c32, b2, va3, L); c33 = vfmaq_laneq_f16(c33, b3, va3, L); \
                } while (0)
                STEP_KH128(0); STEP_KH128(1); STEP_KH128(2); STEP_KH128(3);
                STEP_KH128(4); STEP_KH128(5); STEP_KH128(6); STEP_KH128(7);
#undef STEP_KH128
            }
            vst1q_f16(C + (i + 0) * 128 + n + 0, c00); vst1q_f16(C + (i + 0) * 128 + n + 8, c01);
            vst1q_f16(C + (i + 0) * 128 + n + 16, c02); vst1q_f16(C + (i + 0) * 128 + n + 24, c03);
            vst1q_f16(C + (i + 1) * 128 + n + 0, c10); vst1q_f16(C + (i + 1) * 128 + n + 8, c11);
            vst1q_f16(C + (i + 1) * 128 + n + 16, c12); vst1q_f16(C + (i + 1) * 128 + n + 24, c13);
            vst1q_f16(C + (i + 2) * 128 + n + 0, c20); vst1q_f16(C + (i + 2) * 128 + n + 8, c21);
            vst1q_f16(C + (i + 2) * 128 + n + 16, c22); vst1q_f16(C + (i + 2) * 128 + n + 24, c23);
            vst1q_f16(C + (i + 3) * 128 + n + 0, c30); vst1q_f16(C + (i + 3) * 128 + n + 8, c31);
            vst1q_f16(C + (i + 3) * 128 + n + 16, c32); vst1q_f16(C + (i + 3) * 128 + n + 24, c33);
        }
    }
    for (; i < M; ++i) {
        const float16_t *ai = A + i * 128;
        for (u32 n = 0; n < 128; n += 32) {
            float16x8_t c0 = z, c1 = z, c2 = z, c3 = z;
            for (u32 k = 0; k < 128; k += 8) {
                float16x8_t va = vld1q_f16(ai + k);
#define STEP_KH128S(L) do { \
                    const float16_t *bk = B + (k + (L)) * 128 + n; \
                    c0 = vfmaq_laneq_f16(c0, vld1q_f16(bk + 0), va, L); c1 = vfmaq_laneq_f16(c1, vld1q_f16(bk + 8), va, L); \
                    c2 = vfmaq_laneq_f16(c2, vld1q_f16(bk + 16), va, L); c3 = vfmaq_laneq_f16(c3, vld1q_f16(bk + 24), va, L); \
                } while (0)
                STEP_KH128S(0); STEP_KH128S(1); STEP_KH128S(2); STEP_KH128S(3);
                STEP_KH128S(4); STEP_KH128S(5); STEP_KH128S(6); STEP_KH128S(7);
#undef STEP_KH128S
            }
            vst1q_f16(C + i * 128 + n + 0, c0); vst1q_f16(C + i * 128 + n + 8, c1);
            vst1q_f16(C + i * 128 + n + 16, c2); vst1q_f16(C + i * 128 + n + 24, c3);
        }
    }
}

// Wave-2 Direct-FP16 Paired16 N=256 GEMM -> stores FP16 QS0[M,128], QS1[M,128] directly (6x lighter epilogue!)
inline void gemmMx128x256_f16H(const float16_t *__restrict__ A,
                               const float16_t *__restrict__ B0, const float16_t *__restrict__ B1,
                               float16_t *__restrict__ C0, float16_t *__restrict__ C1, u32 M) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    u32 i = 0;
    for (; i + 4 <= M; i += 4) {
        const float16_t *a0 = A + (i + 0) * 128, *a1 = A + (i + 1) * 128;
        const float16_t *a2 = A + (i + 2) * 128, *a3 = A + (i + 3) * 128;
        for (u32 n = 0; n < 128; n += 16) {
            float16x8_t c00 = z, c01 = z, d00 = z, d01 = z;
            float16x8_t c10 = z, c11 = z, d10 = z, d11 = z;
            float16x8_t c20 = z, c21 = z, d20 = z, d21 = z;
            float16x8_t c30 = z, c31 = z, d30 = z, d31 = z;
            for (u32 k = 0; k < 128; k += 8) {
                float16x8_t va0 = vld1q_f16(a0 + k), va1 = vld1q_f16(a1 + k);
                float16x8_t va2 = vld1q_f16(a2 + k), va3 = vld1q_f16(a3 + k);
#define STEP_KH256(L) do { \
                    const float16_t *b0k = B0 + (k + (L)) * 128 + n; \
                    const float16_t *b1k = B1 + (k + (L)) * 128 + n; \
                    float16x8_t b00 = vld1q_f16(b0k + 0), b01 = vld1q_f16(b0k + 8); \
                    float16x8_t b10 = vld1q_f16(b1k + 0), b11 = vld1q_f16(b1k + 8); \
                    c00 = vfmaq_laneq_f16(c00, b00, va0, L); c01 = vfmaq_laneq_f16(c01, b01, va0, L); \
                    d00 = vfmaq_laneq_f16(d00, b10, va0, L); d01 = vfmaq_laneq_f16(d01, b11, va0, L); \
                    c10 = vfmaq_laneq_f16(c10, b00, va1, L); c11 = vfmaq_laneq_f16(c11, b01, va1, L); \
                    d10 = vfmaq_laneq_f16(d10, b10, va1, L); d11 = vfmaq_laneq_f16(d11, b11, va1, L); \
                    c20 = vfmaq_laneq_f16(c20, b00, va2, L); c21 = vfmaq_laneq_f16(c21, b01, va2, L); \
                    d20 = vfmaq_laneq_f16(d20, b10, va2, L); d21 = vfmaq_laneq_f16(d21, b11, va2, L); \
                    c30 = vfmaq_laneq_f16(c30, b00, va3, L); c31 = vfmaq_laneq_f16(c31, b01, va3, L); \
                    d30 = vfmaq_laneq_f16(d30, b10, va3, L); d31 = vfmaq_laneq_f16(d31, b11, va3, L); \
                } while (0)
                STEP_KH256(0); STEP_KH256(1); STEP_KH256(2); STEP_KH256(3);
                STEP_KH256(4); STEP_KH256(5); STEP_KH256(6); STEP_KH256(7);
#undef STEP_KH256
            }
            vst1q_f16(C0 + (i + 0) * 128 + n + 0, c00); vst1q_f16(C0 + (i + 0) * 128 + n + 8, c01);
            vst1q_f16(C1 + (i + 0) * 128 + n + 0, d00); vst1q_f16(C1 + (i + 0) * 128 + n + 8, d01);
            vst1q_f16(C0 + (i + 1) * 128 + n + 0, c10); vst1q_f16(C0 + (i + 1) * 128 + n + 8, c11);
            vst1q_f16(C1 + (i + 1) * 128 + n + 0, d10); vst1q_f16(C1 + (i + 1) * 128 + n + 8, d11);
            vst1q_f16(C0 + (i + 2) * 128 + n + 0, c20); vst1q_f16(C0 + (i + 2) * 128 + n + 8, c21);
            vst1q_f16(C1 + (i + 2) * 128 + n + 0, d20); vst1q_f16(C1 + (i + 2) * 128 + n + 8, d21);
            vst1q_f16(C0 + (i + 3) * 128 + n + 0, c30); vst1q_f16(C0 + (i + 3) * 128 + n + 8, c31);
            vst1q_f16(C1 + (i + 3) * 128 + n + 0, d30); vst1q_f16(C1 + (i + 3) * 128 + n + 8, d31);
        }
    }
    for (; i < M; ++i) {
        const float16_t *ai = A + i * 128;
        for (u32 n = 0; n < 128; n += 16) {
            float16x8_t c0 = z, c1 = z, d0 = z, d1 = z;
            for (u32 k = 0; k < 128; k += 8) {
                float16x8_t va = vld1q_f16(ai + k);
#define STEP_KH1(L) do { \
                    const float16_t *b0k = B0 + (k + (L)) * 128 + n; \
                    const float16_t *b1k = B1 + (k + (L)) * 128 + n; \
                    c0 = vfmaq_laneq_f16(c0, vld1q_f16(b0k + 0), va, L); c1 = vfmaq_laneq_f16(c1, vld1q_f16(b0k + 8), va, L); \
                    d0 = vfmaq_laneq_f16(d0, vld1q_f16(b1k + 0), va, L); d1 = vfmaq_laneq_f16(d1, vld1q_f16(b1k + 8), va, L); \
                } while (0)
                STEP_KH1(0); STEP_KH1(1); STEP_KH1(2); STEP_KH1(3);
                STEP_KH1(4); STEP_KH1(5); STEP_KH1(6); STEP_KH1(7);
#undef STEP_KH1
            }
            vst1q_f16(C0 + i * 128 + n + 0, c0); vst1q_f16(C0 + i * 128 + n + 8, c1);
            vst1q_f16(C1 + i * 128 + n + 0, d0); vst1q_f16(C1 + i * 128 + n + 8, d1);
        }
    }
}

// Wave-2 Direct-FP16 Lower-Triangular GEMM -> stores FP16 C[count, 128] directly (zero FP32 write + rescale!)
template<u32 CHUNK = 64u>
inline void lowerTriMul128_f16H(const float16_t *__restrict__ L, const float16_t *__restrict__ X,
                                float16_t *__restrict__ C, u32 count) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    u32 i0 = 0;
    for (; i0 + 4 <= count; i0 += 4) {
        const float16_t *l0 = L + (i0 + 0) * CHUNK, *l1 = L + (i0 + 1) * CHUNK;
        const float16_t *l2 = L + (i0 + 2) * CHUNK, *l3 = L + (i0 + 3) * CHUNK;
        for (u32 d = 0; d < 128; d += 32) {
            float16x8_t c00 = z, c01 = z, c02 = z, c03 = z;
            float16x8_t c10 = z, c11 = z, c12 = z, c13 = z;
            float16x8_t c20 = z, c21 = z, c22 = z, c23 = z;
            float16x8_t c30 = z, c31 = z, c32 = z, c33 = z;
            for (u32 m = 0; m < i0; m += 4) {
                float16x4_t v0 = vld1_f16(l0 + m), v1 = vld1_f16(l1 + m);
                float16x4_t v2 = vld1_f16(l2 + m), v3 = vld1_f16(l3 + m);
#define LT4H_STEP(P) do { \
                    const float16_t *xm = X + (m + (P)) * 128 + d; \
                    float16x8_t x0 = vld1q_f16(xm + 0), x1 = vld1q_f16(xm + 8); \
                    float16x8_t x2 = vld1q_f16(xm + 16), x3 = vld1q_f16(xm + 24); \
                    c00 = vfmaq_lane_f16(c00, x0, v0, P); c01 = vfmaq_lane_f16(c01, x1, v0, P); \
                    c02 = vfmaq_lane_f16(c02, x2, v0, P); c03 = vfmaq_lane_f16(c03, x3, v0, P); \
                    c10 = vfmaq_lane_f16(c10, x0, v1, P); c11 = vfmaq_lane_f16(c11, x1, v1, P); \
                    c12 = vfmaq_lane_f16(c12, x2, v1, P); c13 = vfmaq_lane_f16(c13, x3, v1, P); \
                    c20 = vfmaq_lane_f16(c20, x0, v2, P); c21 = vfmaq_lane_f16(c21, x1, v2, P); \
                    c22 = vfmaq_lane_f16(c22, x2, v2, P); c23 = vfmaq_lane_f16(c23, x3, v2, P); \
                    c30 = vfmaq_lane_f16(c30, x0, v3, P); c31 = vfmaq_lane_f16(c31, x1, v3, P); \
                    c32 = vfmaq_lane_f16(c32, x2, v3, P); c33 = vfmaq_lane_f16(c33, x3, v3, P); \
                } while (0)
                LT4H_STEP(0); LT4H_STEP(1); LT4H_STEP(2); LT4H_STEP(3);
#undef LT4H_STEP
            }
            {
                const float16_t *xm = X + (i0 + 0) * 128 + d;
                float16x8_t x0 = vld1q_f16(xm + 0), x1 = vld1q_f16(xm + 8), x2 = vld1q_f16(xm + 16), x3 = vld1q_f16(xm + 24);
                float16x8_t s0 = vdupq_n_f16(l0[i0]), s1 = vdupq_n_f16(l1[i0]), s2 = vdupq_n_f16(l2[i0]), s3 = vdupq_n_f16(l3[i0]);
                c00 = vfmaq_f16(c00, x0, s0); c01 = vfmaq_f16(c01, x1, s0); c02 = vfmaq_f16(c02, x2, s0); c03 = vfmaq_f16(c03, x3, s0);
                c10 = vfmaq_f16(c10, x0, s1); c11 = vfmaq_f16(c11, x1, s1); c12 = vfmaq_f16(c12, x2, s1); c13 = vfmaq_f16(c13, x3, s1);
                c20 = vfmaq_f16(c20, x0, s2); c21 = vfmaq_f16(c21, x1, s2); c22 = vfmaq_f16(c22, x2, s2); c23 = vfmaq_f16(c23, x3, s2);
                c30 = vfmaq_f16(c30, x0, s3); c31 = vfmaq_f16(c31, x1, s3); c32 = vfmaq_f16(c32, x2, s3); c33 = vfmaq_f16(c33, x3, s3);
            }
            {
                const float16_t *xm = X + (i0 + 1) * 128 + d;
                float16x8_t x0 = vld1q_f16(xm + 0), x1 = vld1q_f16(xm + 8), x2 = vld1q_f16(xm + 16), x3 = vld1q_f16(xm + 24);
                float16x8_t s1 = vdupq_n_f16(l1[i0 + 1]), s2 = vdupq_n_f16(l2[i0 + 1]), s3 = vdupq_n_f16(l3[i0 + 1]);
                c10 = vfmaq_f16(c10, x0, s1); c11 = vfmaq_f16(c11, x1, s1); c12 = vfmaq_f16(c12, x2, s1); c13 = vfmaq_f16(c13, x3, s1);
                c20 = vfmaq_f16(c20, x0, s2); c21 = vfmaq_f16(c21, x1, s2); c22 = vfmaq_f16(c22, x2, s2); c23 = vfmaq_f16(c23, x3, s2);
                c30 = vfmaq_f16(c30, x0, s3); c31 = vfmaq_f16(c31, x1, s3); c32 = vfmaq_f16(c32, x2, s3); c33 = vfmaq_f16(c33, x3, s3);
            }
            {
                const float16_t *xm = X + (i0 + 2) * 128 + d;
                float16x8_t x0 = vld1q_f16(xm + 0), x1 = vld1q_f16(xm + 8), x2 = vld1q_f16(xm + 16), x3 = vld1q_f16(xm + 24);
                float16x8_t s2 = vdupq_n_f16(l2[i0 + 2]), s3 = vdupq_n_f16(l3[i0 + 2]);
                c20 = vfmaq_f16(c20, x0, s2); c21 = vfmaq_f16(c21, x1, s2); c22 = vfmaq_f16(c22, x2, s2); c23 = vfmaq_f16(c23, x3, s2);
                c30 = vfmaq_f16(c30, x0, s3); c31 = vfmaq_f16(c31, x1, s3); c32 = vfmaq_f16(c32, x2, s3); c33 = vfmaq_f16(c33, x3, s3);
            }
            {
                const float16_t *xm = X + (i0 + 3) * 128 + d;
                float16x8_t s3 = vdupq_n_f16(l3[i0 + 3]);
                c30 = vfmaq_f16(c30, vld1q_f16(xm + 0), s3); c31 = vfmaq_f16(c31, vld1q_f16(xm + 8), s3);
                c32 = vfmaq_f16(c32, vld1q_f16(xm + 16), s3); c33 = vfmaq_f16(c33, vld1q_f16(xm + 24), s3);
            }
            vst1q_f16(C + (i0 + 0) * 128 + d + 0, c00); vst1q_f16(C + (i0 + 0) * 128 + d + 8, c01);
            vst1q_f16(C + (i0 + 0) * 128 + d + 16, c02); vst1q_f16(C + (i0 + 0) * 128 + d + 24, c03);
            vst1q_f16(C + (i0 + 1) * 128 + d + 0, c10); vst1q_f16(C + (i0 + 1) * 128 + d + 8, c11);
            vst1q_f16(C + (i0 + 1) * 128 + d + 16, c12); vst1q_f16(C + (i0 + 1) * 128 + d + 24, c13);
            vst1q_f16(C + (i0 + 2) * 128 + d + 0, c20); vst1q_f16(C + (i0 + 2) * 128 + d + 8, c21);
            vst1q_f16(C + (i0 + 2) * 128 + d + 16, c22); vst1q_f16(C + (i0 + 2) * 128 + d + 24, c23);
            vst1q_f16(C + (i0 + 3) * 128 + d + 0, c30); vst1q_f16(C + (i0 + 3) * 128 + d + 8, c31);
            vst1q_f16(C + (i0 + 3) * 128 + d + 16, c32); vst1q_f16(C + (i0 + 3) * 128 + d + 24, c33);
        }
    }
    for (u32 i = i0; i < count; ++i) {
        const float16_t *lRow = L + i * CHUNK;
        float16_t *cRow = C + i * 128;
        for (u32 d = 0; d < 128; d += 32) {
            float16x8_t a0 = z, a1 = z, a2 = z, a3 = z;
            u32 m = 0;
            for (; m + 4 <= i + 1; m += 4) {
                float16x4_t lv = vld1_f16(lRow + m);
#define LTH_STEP(P) do { \
                    const float16_t *xm = X + (m + (P)) * 128 + d; \
                    a0 = vfmaq_lane_f16(a0, vld1q_f16(xm + 0),  lv, P); \
                    a1 = vfmaq_lane_f16(a1, vld1q_f16(xm + 8),  lv, P); \
                    a2 = vfmaq_lane_f16(a2, vld1q_f16(xm + 16), lv, P); \
                    a3 = vfmaq_lane_f16(a3, vld1q_f16(xm + 24), lv, P); \
                } while (0)
                LTH_STEP(0); LTH_STEP(1); LTH_STEP(2); LTH_STEP(3);
#undef LTH_STEP
            }
            for (; m <= i; ++m) {
                float16x8_t lv = vdupq_n_f16(lRow[m]);
                const float16_t *xm = X + m * 128 + d;
                a0 = vfmaq_f16(a0, lv, vld1q_f16(xm + 0)); a1 = vfmaq_f16(a1, lv, vld1q_f16(xm + 8));
                a2 = vfmaq_f16(a2, lv, vld1q_f16(xm + 16)); a3 = vfmaq_f16(a3, lv, vld1q_f16(xm + 24));
            }
            vst1q_f16(cRow + d + 0, a0); vst1q_f16(cRow + d + 8, a1);
            vst1q_f16(cRow + d + 16, a2); vst1q_f16(cRow + d + 24, a3);
        }
    }
}

// Wave-2 Direct-FP16 Fused WS = W @ S, Eff_h = U_h - WS, Wt_h = tail * Eff_h (native FP16 epilogue: 3 ops vs 12 ops!)
inline void gemmSubUAndWeight_f16H(const float16_t *__restrict__ W, const float16_t *__restrict__ S,
                                   const float16_t *__restrict__ U, const float *__restrict__ tail,
                                   float16_t *__restrict__ Eff, float16_t *__restrict__ Wt, u32 M) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    auto epilogueRow = [&](u32 r, u32 n, float16x8_t p0, float16x8_t p1, float16x8_t p2, float16x8_t p3) {
        const float16_t *ur = U + r * 128 + n;
        float16_t *er = Eff + r * 128 + n, *wr = Wt + r * 128 + n;
        const float16x8_t vtt = vdupq_n_f16(float16_t(tail[r] * 0.125f));
        auto do8 = [&](u32 off, float16x8_t pv) {
            float16x8_t diff = vsubq_f16(vld1q_f16(ur + off), pv);
            vst1q_f16(er + off, diff);
            vst1q_f16(wr + off, vmulq_f16(diff, vtt));
        };
        do8(0, p0); do8(8, p1); do8(16, p2); do8(24, p3);
    };
    u32 i = 0;
    for (; i + 4 <= M; i += 4) {
        const float16_t *a0 = W + (i + 0) * 128, *a1 = W + (i + 1) * 128;
        const float16_t *a2 = W + (i + 2) * 128, *a3 = W + (i + 3) * 128;
        for (u32 n = 0; n < 128; n += 32) {
            float16x8_t c00 = z, c01 = z, c02 = z, c03 = z;
            float16x8_t c10 = z, c11 = z, c12 = z, c13 = z;
            float16x8_t c20 = z, c21 = z, c22 = z, c23 = z;
            float16x8_t c30 = z, c31 = z, c32 = z, c33 = z;
            for (u32 k = 0; k < 128; k += 8) {
                float16x8_t va0 = vld1q_f16(a0 + k), va1 = vld1q_f16(a1 + k);
                float16x8_t va2 = vld1q_f16(a2 + k), va3 = vld1q_f16(a3 + k);
#define STEP_KEH(L) do { \
                    const float16_t *bk = S + (k + (L)) * 128 + n; \
                    float16x8_t b0 = vld1q_f16(bk + 0), b1 = vld1q_f16(bk + 8); \
                    float16x8_t b2 = vld1q_f16(bk + 16), b3 = vld1q_f16(bk + 24); \
                    c00 = vfmaq_laneq_f16(c00, b0, va0, L); c01 = vfmaq_laneq_f16(c01, b1, va0, L); \
                    c02 = vfmaq_laneq_f16(c02, b2, va0, L); c03 = vfmaq_laneq_f16(c03, b3, va0, L); \
                    c10 = vfmaq_laneq_f16(c10, b0, va1, L); c11 = vfmaq_laneq_f16(c11, b1, va1, L); \
                    c12 = vfmaq_laneq_f16(c12, b2, va1, L); c13 = vfmaq_laneq_f16(c13, b3, va1, L); \
                    c20 = vfmaq_laneq_f16(c20, b0, va2, L); c21 = vfmaq_laneq_f16(c21, b1, va2, L); \
                    c22 = vfmaq_laneq_f16(c22, b2, va2, L); c23 = vfmaq_laneq_f16(c23, b3, va2, L); \
                    c30 = vfmaq_laneq_f16(c30, b0, va3, L); c31 = vfmaq_laneq_f16(c31, b1, va3, L); \
                    c32 = vfmaq_laneq_f16(c32, b2, va3, L); c33 = vfmaq_laneq_f16(c33, b3, va3, L); \
                } while (0)
                STEP_KEH(0); STEP_KEH(1); STEP_KEH(2); STEP_KEH(3);
                STEP_KEH(4); STEP_KEH(5); STEP_KEH(6); STEP_KEH(7);
#undef STEP_KEH
            }
            epilogueRow(i + 0, n, c00, c01, c02, c03);
            epilogueRow(i + 1, n, c10, c11, c12, c13);
            epilogueRow(i + 2, n, c20, c21, c22, c23);
            epilogueRow(i + 3, n, c30, c31, c32, c33);
        }
    }
    for (; i < M; ++i) {
        const float16_t *ai = W + i * 128;
        for (u32 n = 0; n < 128; n += 32) {
            float16x8_t c0 = z, c1 = z, c2 = z, c3 = z;
            for (u32 k = 0; k < 128; k += 8) {
                float16x8_t va = vld1q_f16(ai + k);
#define STEP_KEH1(L) do { \
                    const float16_t *bk = S + (k + (L)) * 128 + n; \
                    c0 = vfmaq_laneq_f16(c0, vld1q_f16(bk + 0),  va, L); \
                    c1 = vfmaq_laneq_f16(c1, vld1q_f16(bk + 8),  va, L); \
                    c2 = vfmaq_laneq_f16(c2, vld1q_f16(bk + 16), va, L); \
                    c3 = vfmaq_laneq_f16(c3, vld1q_f16(bk + 24), va, L); \
                } while (0)
                STEP_KEH1(0); STEP_KEH1(1); STEP_KEH1(2); STEP_KEH1(3);
                STEP_KEH1(4); STEP_KEH1(5); STEP_KEH1(6); STEP_KEH1(7);
#undef STEP_KEH1
            }
            epilogueRow(i, n, c0, c1, c2, c3);
        }
    }
}

// Wave-2 Direct-FP16 Paired16 N=256 state update: S_h = dLast * S_h + K^T @ Wt_h (zero peak tracking!)
inline void updateState128x256_f16Direct(float16_t *__restrict__ S0, float16_t *__restrict__ S1,
                                         float dLast0, float dLast1,
                                         const float16_t *__restrict__ K,
                                         const float16_t *__restrict__ W0, const float16_t *__restrict__ W1,
                                         u32 count) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    const float32x4_t vd0 = vdupq_n_f32(dLast0), vd1 = vdupq_n_f32(dLast1);
    for (u32 k = 0; k < 128; k += 4) {
        for (u32 n = 0; n < 128; n += 16) {
            float16x8_t a00 = z, a01 = z, b00 = z, b01 = z;
            float16x8_t a10 = z, a11 = z, b10 = z, b11 = z;
            float16x8_t a20 = z, a21 = z, b20 = z, b21 = z;
            float16x8_t a30 = z, a31 = z, b30 = z, b31 = z;
            for (u32 t = 0; t < count; ++t) {
                const float16_t *w0t = W0 + t * 128 + n, *w1t = W1 + t * 128 + n;
                float16x8_t w00 = vld1q_f16(w0t + 0), w01 = vld1q_f16(w0t + 8);
                float16x8_t w10 = vld1q_f16(w1t + 0), w11 = vld1q_f16(w1t + 8);
                float16x4_t vk = vld1_f16(K + t * 128 + k);
                a00 = vfmaq_lane_f16(a00, w00, vk, 0); a01 = vfmaq_lane_f16(a01, w01, vk, 0);
                b00 = vfmaq_lane_f16(b00, w10, vk, 0); b01 = vfmaq_lane_f16(b01, w11, vk, 0);
                a10 = vfmaq_lane_f16(a10, w00, vk, 1); a11 = vfmaq_lane_f16(a11, w01, vk, 1);
                b10 = vfmaq_lane_f16(b10, w10, vk, 1); b11 = vfmaq_lane_f16(b11, w11, vk, 1);
                a20 = vfmaq_lane_f16(a20, w00, vk, 2); a21 = vfmaq_lane_f16(a21, w01, vk, 2);
                b20 = vfmaq_lane_f16(b20, w10, vk, 2); b21 = vfmaq_lane_f16(b21, w11, vk, 2);
                a30 = vfmaq_lane_f16(a30, w00, vk, 3); a31 = vfmaq_lane_f16(a31, w01, vk, 3);
                b30 = vfmaq_lane_f16(b30, w10, vk, 3); b31 = vfmaq_lane_f16(b31, w11, vk, 3);
            }
#define UPD_DIR8(R, u0, u1, v0, v1) do { \
                float16_t *sr0 = S0 + (k + (R)) * 128 + n; \
                float16_t *sr1 = S1 + (k + (R)) * 128 + n; \
                auto upd8 = [](float16_t *sr, u32 off, float16x8_t u, float32x4_t vd) { \
                    float16x8_t cur = vld1q_f16(sr + off); \
                    const float32x4_t vUnlift = vdupq_n_f32(0.125f); \
                    float32x4_t lo = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(cur)), vd), vcvt_f32_f16(vget_low_f16(u)), vUnlift); \
                    float32x4_t hi = vfmaq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(cur)), vd), vcvt_f32_f16(vget_high_f16(u)), vUnlift); \
                    vst1q_f16(sr + off, vcombine_f16(vcvt_f16_f32(lo), vcvt_f16_f32(hi))); \
                }; \
                upd8(sr0, 0, u0, vd0); upd8(sr0, 8, u1, vd0); \
                upd8(sr1, 0, v0, vd1); upd8(sr1, 8, v1, vd1); \
            } while (0)
            UPD_DIR8(0, a00, a01, b00, b01);
            UPD_DIR8(1, a10, a11, b10, b11);
            UPD_DIR8(2, a20, a21, b20, b21);
            UPD_DIR8(3, a30, a31, b30, b31);
#undef UPD_DIR8
        }
    }
}

// Fast NEON 4x4 FP16 transpose: Kh[count, 128] -> KhT[128, CHUNK] (8 KiB @ C=32 -> 100% L1D-hot!)
// Eliminates 256-byte strided K loads inside updateState and unlocks 8-wide sequential vfmaq_laneq_f16!
template<u32 CHUNK>
inline void transposeKh_f16(const float16_t *__restrict__ Kh, float16_t *__restrict__ KhT, u32 count) noexcept {
    const uint16_t *src = reinterpret_cast<const uint16_t*>(Kh);
    uint16_t *dst = reinterpret_cast<uint16_t*>(KhT);
    const u32 cPad = (count + 15u) & ~15u;
    for (u32 t = 0; t < cPad; t += 4u) {
        const uint16_t *s0 = src + (t + 0u) * 128u;
        const uint16_t *s1 = src + (t + 1u) * 128u;
        const uint16_t *s2 = src + (t + 2u) * 128u;
        const uint16_t *s3 = src + (t + 3u) * 128u;
        for (u32 k = 0; k < 128u; k += 4u) {
            uint16x4_t r0 = vld1_u16(s0 + k), r1 = vld1_u16(s1 + k);
            uint16x4_t r2 = vld1_u16(s2 + k), r3 = vld1_u16(s3 + k);
            uint16x4_t t0 = vtrn1_u16(r0, r1), t1 = vtrn2_u16(r0, r1);
            uint16x4_t t2 = vtrn1_u16(r2, r3), t3 = vtrn2_u16(r2, r3);
            vst1_u16(dst + (k + 0u) * CHUNK + t, vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2))));
            vst1_u16(dst + (k + 1u) * CHUNK + t, vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3))));
            vst1_u16(dst + (k + 2u) * CHUNK + t, vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2))));
            vst1_u16(dst + (k + 3u) * CHUNK + t, vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3))));
        }
    }
}

// Peak-efficiency 4x32 sequential-KhT state update: S[128,128] = dLast * S + 0.125 * (KhT[128,count] @ W[count,128])
// Uses sequential 16B KhT loads + 8-unrolled vfmaq_laneq_f16 + native FP16 epilogue (2 ops vs 11 ops!).
template<u32 CHUNK>
inline void updateState128_f16T(float16_t *__restrict__ S, float dLast,
                                const float16_t *__restrict__ KhT,
                                const float16_t *__restrict__ W, u32 count) noexcept {
    const float16x8_t z = vdupq_n_f16(float16_t(0.f));
    const float16x8_t vd = vdupq_n_f16(float16_t(dLast));
    const float16x8_t vUnlift = vdupq_n_f16(float16_t(0.125f));
    for (u32 k = 0; k < 128u; k += 4u) {
        const float16_t *kt0 = KhT + (k + 0u) * CHUNK;
        const float16_t *kt1 = KhT + (k + 1u) * CHUNK;
        const float16_t *kt2 = KhT + (k + 2u) * CHUNK;
        const float16_t *kt3 = KhT + (k + 3u) * CHUNK;
        for (u32 n = 0; n < 128u; n += 32u) {
            float16x8_t a00 = z, a01 = z, a02 = z, a03 = z;
            float16x8_t a10 = z, a11 = z, a12 = z, a13 = z;
            float16x8_t a20 = z, a21 = z, a22 = z, a23 = z;
            float16x8_t a30 = z, a31 = z, a32 = z, a33 = z;
            u32 t = 0;
            for (; t + 8u <= count; t += 8u) {
                float16x8_t vk0 = vld1q_f16(kt0 + t), vk1 = vld1q_f16(kt1 + t);
                float16x8_t vk2 = vld1q_f16(kt2 + t), vk3 = vld1q_f16(kt3 + t);
#define STEP_UT(L) do { \
                    const float16_t *wt = W + (t + (L)) * 128u + n; \
                    float16x8_t w0 = vld1q_f16(wt + 0), w1 = vld1q_f16(wt + 8); \
                    float16x8_t w2 = vld1q_f16(wt + 16), w3 = vld1q_f16(wt + 24); \
                    a00 = vfmaq_laneq_f16(a00, w0, vk0, L); a01 = vfmaq_laneq_f16(a01, w1, vk0, L); \
                    a02 = vfmaq_laneq_f16(a02, w2, vk0, L); a03 = vfmaq_laneq_f16(a03, w3, vk0, L); \
                    a10 = vfmaq_laneq_f16(a10, w0, vk1, L); a11 = vfmaq_laneq_f16(a11, w1, vk1, L); \
                    a12 = vfmaq_laneq_f16(a12, w2, vk1, L); a13 = vfmaq_laneq_f16(a13, w3, vk1, L); \
                    a20 = vfmaq_laneq_f16(a20, w0, vk2, L); a21 = vfmaq_laneq_f16(a21, w1, vk2, L); \
                    a22 = vfmaq_laneq_f16(a22, w2, vk2, L); a23 = vfmaq_laneq_f16(a23, w3, vk2, L); \
                    a30 = vfmaq_laneq_f16(a30, w0, vk3, L); a31 = vfmaq_laneq_f16(a31, w1, vk3, L); \
                    a32 = vfmaq_laneq_f16(a32, w2, vk3, L); a33 = vfmaq_laneq_f16(a33, w3, vk3, L); \
                } while (0)
                STEP_UT(0); STEP_UT(1); STEP_UT(2); STEP_UT(3);
                STEP_UT(4); STEP_UT(5); STEP_UT(6); STEP_UT(7);
#undef STEP_UT
            }
            for (; t < count; ++t) {
                const float16_t *wt = W + t * 128u + n;
                float16x8_t w0 = vld1q_f16(wt + 0), w1 = vld1q_f16(wt + 8);
                float16x8_t w2 = vld1q_f16(wt + 16), w3 = vld1q_f16(wt + 24);
                float16x8_t s0 = vdupq_n_f16(kt0[t]), s1 = vdupq_n_f16(kt1[t]);
                float16x8_t s2 = vdupq_n_f16(kt2[t]), s3 = vdupq_n_f16(kt3[t]);
                a00 = vfmaq_f16(a00, w0, s0); a01 = vfmaq_f16(a01, w1, s0); a02 = vfmaq_f16(a02, w2, s0); a03 = vfmaq_f16(a03, w3, s0);
                a10 = vfmaq_f16(a10, w0, s1); a11 = vfmaq_f16(a11, w1, s1); a12 = vfmaq_f16(a12, w2, s1); a13 = vfmaq_f16(a13, w3, s1);
                a20 = vfmaq_f16(a20, w0, s2); a21 = vfmaq_f16(a21, w1, s2); a22 = vfmaq_f16(a22, w2, s2); a23 = vfmaq_f16(a23, w3, s2);
                a30 = vfmaq_f16(a30, w0, s3); a31 = vfmaq_f16(a31, w1, s3); a32 = vfmaq_f16(a32, w2, s3); a33 = vfmaq_f16(a33, w3, s3);
            }
#define UPD_TROW(R, u0, u1, u2, u3) do { \
                float16_t *sr = S + (k + (R)) * 128u + n; \
                vst1q_f16(sr + 0,  vfmaq_f16(vmulq_f16(vld1q_f16(sr + 0),  vd), u0, vUnlift)); \
                vst1q_f16(sr + 8,  vfmaq_f16(vmulq_f16(vld1q_f16(sr + 8),  vd), u1, vUnlift)); \
                vst1q_f16(sr + 16, vfmaq_f16(vmulq_f16(vld1q_f16(sr + 16), vd), u2, vUnlift)); \
                vst1q_f16(sr + 24, vfmaq_f16(vmulq_f16(vld1q_f16(sr + 24), vd), u3, vUnlift)); \
            } while (0)
            UPD_TROW(0, a00, a01, a02, a03);
            UPD_TROW(1, a10, a11, a12, a13);
            UPD_TROW(2, a20, a21, a22, a23);
            UPD_TROW(3, a30, a31, a32, a33);
#undef UPD_TROW
        }
    }
}
#endif
