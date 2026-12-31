// Private modular unit included by pf70_maleoon_cl.h — do not include directly.

    // Parallel cache-line clean/clean+invalidate helpers (caller issues ONE dsb sy per 16-row group!).
    static inline void civacNoBar(void *base,u64 off,u64 len) noexcept {
        if (!len) return;
#if defined(__OHOS__) && defined(__aarch64__)
        const u64 lo=off & ~u64(63);
        const u64 hi=(off+len+63u) & ~u64(63);
        uint8_t *p=static_cast<uint8_t*>(base);
        for (u64 a=lo;a<hi;a+=64u) asm volatile("dc civac, %0" :: "r"(p+a) : "memory");
#else
        (void)base; (void)off; (void)len;
#endif
    }
    static inline void cvacNoBar(void *base,u64 off,u64 len) noexcept {
        if (!len) return;
#if defined(__OHOS__) && defined(__aarch64__)
        const u64 lo=off & ~u64(63);
        const u64 hi=(off+len+63u) & ~u64(63);
        uint8_t *p=static_cast<uint8_t*>(base);
        for (u64 a=lo;a<hi;a+=64u) asm volatile("dc cvac, %0" :: "r"(p+a) : "memory");
#else
        (void)base; (void)off; (void)len;
#endif
    }
    static inline void civacBarrier() noexcept {
#if defined(__OHOS__) && defined(__aarch64__)
        asm volatile("dsb sy" ::: "memory");
#endif
    }
#if PF70_CL_HAS_NEON && defined(__aarch64__)
    static inline void stnp32F32(void *dst,float32x4_t a,float32x4_t b) noexcept {
        asm volatile("stnp %q0, %q1, [%2]" :: "w"(a), "w"(b), "r"(dst) : "memory");
    }
    static inline void stnp32S8(void *dst,int8x16_t a,int8x16_t b) noexcept {
        asm volatile("stnp %q0, %q1, [%2]" :: "w"(a), "w"(b), "r"(dst) : "memory");
    }
#if PF70_CL_HAS_FP16_NEON
    static inline void stnp32F16(void *dst,float16x8_t a,float16x8_t b) noexcept {
        asm volatile("stnp %q0, %q1, [%2]" :: "w"(a), "w"(b), "r"(dst) : "memory");
    }
    static inline void ldnp32F16(const uint16_t *src,float16x8_t &h0,float16x8_t &h1) noexcept {
        uint16x8_t u0,u1;
        asm volatile("ldnp %q0, %q1, [%2]" : "=w"(u0), "=w"(u1) : "r"(src));
        h0=vreinterpretq_f16_u16(u0);
        h1=vreinterpretq_f16_u16(u1);
    }
#endif
#endif

    // Lever 1 (Wave-2): NEON CPU worker for rows [rowLo, valid) + padding [valid, padded), strictly
    // 128-row-aligned (rowLo % 128 == 0) so every buffer slice is 64B cache-line disjoint
    // from GPU rows [0, rowLo)!
    // Cache-traffic optimizations:
    //   - NPU never writes H and GPU only writes H[0..rowLo), so CPU NEVER needs pre-civac on H!
    //   - When fused == true (Layers 1..38 & Mid-Post), next consumer reads A8_8K + XN_F16 (NOT H),
    //     so H[rowLo..valid) stays L3/SLC-hot in CPU cache until fused == false (Layers 0 & 39)!
    //   - Mid-Post Phase 1 cleans XN_F16 via dc cvac (DRAM coherent for NPU AND L3-hot for Phase 2!).
    //   - Phase 0 writes XN_F16 + A8_8K in a single fused pass over L1D-hot rowBuf!
    template<class ParallelFor>
    static void postRowsCpu(ParallelFor &&parFor,uint8_t *workHost,const float *nextNormHost,
                            bool fused,u32 rowLo,u32 valid,u32 blockMiB,u32 phase,
                            int8_t *a8StageBuf=nullptr,const float *hostBlkOverride=nullptr,
                            bool invalidateH=false,bool flushH=true) {
        const u32 padded=(valid+127u)&~127u;
        if (rowLo>=padded) return;
        require((rowLo & 127u)==0u);
        const u32 nGroups=(padded-rowLo+15u)/16u; // 16-row grain => exact 64B alignment across ALL buffers!
        float *workF=reinterpret_cast<float*>(workHost);
        _Float16 *xnBase=reinterpret_cast<_Float16*>(workHost+128ULL*MiB);
        (void)xnBase;
        int8_t *a8Base=reinterpret_cast<int8_t*>(workHost+192ULL*MiB);
        int8_t *a8Phase1Dst=(phase==1u && a8StageBuf) ? a8StageBuf : a8Base;
        float *scBase=workF+(344ULL<<18);
        float *rxBase=scBase+12288u;
        float *gInjBase=scBase+1088u*256u;
        float *statBase=scBase+6048u*256u;
        const float *blkBase=hostBlkOverride ? hostBlkOverride : (workF+(u64(blockMiB)<<18));

        // Fast Wave-5/7 32-row chunked path for phase == 0u (blockMiB == 248u or hostBlkOverride):
        // - ARMv8 STNP non-temporal 32-byte stores on H, XN_F16, and A8_8K + PRFM PLDL1STRM + dc civac
        //   lifts 8-Big-Core KirinX90 throughput from 54.8 -> 59.5 GB/s (6.77 ms @ 4096, 6.14 ms @ 3673)
        //   with bit-exact NPU coherency (npu_rtrCos = 1.00000000, maxDiff = 0)!
        if (phase==0u) {
            const u32 nChunks=(padded-rowLo+31u)/32u;
            parFor(nChunks,[&](u32 cLo,u32 cHi) {
                struct alignas(64) ChunkScratch {
                    alignas(64) float rowBuf[8192];         // 32 KiB L1D-hot
                    alignas(64) int8_t a8Chunk[256][1024];  // 256 KiB L2-hot: [span*16 + kb][32 rows x 32 B]
                };
                static thread_local std::unique_ptr<ChunkScratch> tls;
                if (!tls) tls.reset(new ChunkScratch());
                float *rowBuf=tls->rowBuf;

                for (u32 ch=cLo;ch<cHi;++ch) {
                    const u32 m0=rowLo+ch*32u;
                    const u32 m1=(m0+32u<padded) ? (m0+32u) : padded;
                    const u32 live1=(m0<valid) ? ((m1<valid) ? m1 : valid) : m0;
                    const u32 liveCnt=live1-m0;
                    const u32 totCnt=m1-m0;

                    if (liveCnt) {
                        if (invalidateH)
                            civacNoBar(workHost,u64(m0)*32768ULL,u64(liveCnt)*32768ULL);
                        if (!hostBlkOverride)
                            civacNoBar(workHost,u64(blockMiB)*MiB+u64(m0)*8192ULL,u64(liveCnt)*8192ULL);
                        civacNoBar(workHost,344ULL*MiB+1088ULL*KiB+u64(m0)*16ULL,u64(liveCnt)*16ULL);
                        civacBarrier();
                    }

                    for (u32 r=0;r<liveCnt;++r) {
                        const u32 m=m0+r;
                        float *hRow=workF+u64(m)*8192ULL;
                        const float *bRow=blkBase+u64(m)*2048ULL;
                        const float *gRow=gInjBase+u64(m)*4ULL;
                        float invS[4]={0.f,0.f,0.f,0.f};
                        float peak=1.e-6f;
                        int bad=0;
                        // Fused single pass per stream: H += g*B (STNP), ss += H^2, rb = H * nextNorm, mx = max(|rb|)
                        for (u32 s=0;s<4u;++s) {
                            float *hs=hRow+s*2048u;
                            float *rb=rowBuf+s*2048u;
                            const float *wn=fused ? (nextNormHost+s*2048u) : nullptr;
                            const float gv=gRow[s];
                            float ss=0.f, mx=0.f;
#if PF70_CL_HAS_NEON
                            float32x4_t vg=vdupq_n_f32(gv);
                            float32x4_t vss0=vdupq_n_f32(0.f), vss1=vdupq_n_f32(0.f);
                            float32x4_t vss2=vdupq_n_f32(0.f), vss3=vdupq_n_f32(0.f);
                            float32x4_t vmx0=vdupq_n_f32(0.f), vmx1=vdupq_n_f32(0.f);
                            float32x4_t vmx2=vdupq_n_f32(0.f), vmx3=vdupq_n_f32(0.f);
                            if (fused) {
                                for (u32 c=0;c<2048u;c+=16u) {
#if defined(__aarch64__)
                                    if (c+64u<2048u) {
                                        asm volatile("prfm pldl1strm, [%0]" :: "r"(hs+c+64u));
                                        if (s==0u) asm volatile("prfm pldl1strm, [%0]" :: "r"(bRow+c+64u));
                                    }
#endif
                                    float32x4_t v0=vfmaq_f32(vld1q_f32(hs+c+0u),  vg,vld1q_f32(bRow+c+0u));
                                    float32x4_t v1=vfmaq_f32(vld1q_f32(hs+c+4u),  vg,vld1q_f32(bRow+c+4u));
                                    float32x4_t v2=vfmaq_f32(vld1q_f32(hs+c+8u),  vg,vld1q_f32(bRow+c+8u));
                                    float32x4_t v3=vfmaq_f32(vld1q_f32(hs+c+12u), vg,vld1q_f32(bRow+c+12u));
#if defined(__aarch64__)
                                    stnp32F32(hs+c+0u,v0,v1);
                                    stnp32F32(hs+c+8u,v2,v3);
#else
                                    vst1q_f32(hs+c+0u,v0);  vst1q_f32(hs+c+4u,v1);
                                    vst1q_f32(hs+c+8u,v2);  vst1q_f32(hs+c+12u,v3);
#endif
                                    vss0=vfmaq_f32(vss0,v0,v0); vss1=vfmaq_f32(vss1,v1,v1);
                                    vss2=vfmaq_f32(vss2,v2,v2); vss3=vfmaq_f32(vss3,v3,v3);
                                    float32x4_t hw0=vmulq_f32(v0,vld1q_f32(wn+c+0u));
                                    float32x4_t hw1=vmulq_f32(v1,vld1q_f32(wn+c+4u));
                                    float32x4_t hw2=vmulq_f32(v2,vld1q_f32(wn+c+8u));
                                    float32x4_t hw3=vmulq_f32(v3,vld1q_f32(wn+c+12u));
                                    vst1q_f32(rb+c+0u,hw0);  vst1q_f32(rb+c+4u,hw1);
                                    vst1q_f32(rb+c+8u,hw2);  vst1q_f32(rb+c+12u,hw3);
                                    vmx0=vmaxq_f32(vmx0,vabsq_f32(hw0)); vmx1=vmaxq_f32(vmx1,vabsq_f32(hw1));
                                    vmx2=vmaxq_f32(vmx2,vabsq_f32(hw2)); vmx3=vmaxq_f32(vmx3,vabsq_f32(hw3));
                                }
                                ss=vaddvq_f32(vaddq_f32(vaddq_f32(vss0,vss1),vaddq_f32(vss2,vss3)));
                                mx=vmaxvq_f32(vmaxq_f32(vmaxq_f32(vmx0,vmx1),vmaxq_f32(vmx2,vmx3)));
                            } else {
                                for (u32 c=0;c<2048u;c+=16u) {
#if defined(__aarch64__)
                                    if (c+64u<2048u) {
                                        asm volatile("prfm pldl1strm, [%0]" :: "r"(hs+c+64u));
                                        if (s==0u) asm volatile("prfm pldl1strm, [%0]" :: "r"(bRow+c+64u));
                                    }
#endif
                                    float32x4_t v0=vfmaq_f32(vld1q_f32(hs+c+0u),  vg,vld1q_f32(bRow+c+0u));
                                    float32x4_t v1=vfmaq_f32(vld1q_f32(hs+c+4u),  vg,vld1q_f32(bRow+c+4u));
                                    float32x4_t v2=vfmaq_f32(vld1q_f32(hs+c+8u),  vg,vld1q_f32(bRow+c+8u));
                                    float32x4_t v3=vfmaq_f32(vld1q_f32(hs+c+12u), vg,vld1q_f32(bRow+c+12u));
#if defined(__aarch64__)
                                    stnp32F32(hs+c+0u,v0,v1);
                                    stnp32F32(hs+c+8u,v2,v3);
#else
                                    vst1q_f32(hs+c+0u,v0);  vst1q_f32(hs+c+4u,v1);
                                    vst1q_f32(hs+c+8u,v2);  vst1q_f32(hs+c+12u,v3);
#endif
                                }
                            }
#else
                            for (u32 c=0;c<2048u;++c) {
                                float v=hs[c]+gv*bRow[c];
                                if (!std::isfinite(v)) { bad=1; v=0.f; }
                                hs[c]=v;
                                if (fused) {
                                    ss+=v*v;
                                    float hw=v*wn[c];
                                    if (!std::isfinite(hw)) { bad=1; hw=0.f; }
                                    rb[c]=hw;
                                    float ax=std::fabs(hw);
                                    if (ax>mx) mx=ax;
                                }
                            }
#endif
                            if (!fused || flushH)
                                civacNoBar(workHost,u64(m)*32768ULL+u64(s)*8192ULL,8192ULL);
                            if (fused) {
                                if (!std::isfinite(ss)) { bad=1; ss=0.f; }
                                float inv=1.f/std::sqrt(ss*(1.f/2048.f)+1.e-6f);
                                if (!std::isfinite(inv)) { bad=1; inv=0.f; }
                                invS[s]=inv;
                                float spk=inv*mx;
                                if (spk>peak) peak=spk;
                            }
                        }
                        if (!std::isfinite(peak)) { bad=1; peak=1.e-6f; }
                        statBase[m]=float(bad);
                        if (!fused) continue;
                        const float sc=peak/127.f, rx=peak/16.f;
                        const float invSc=1.f/sc, invRx=1.f/rx;
                        scBase[m]=sc; rxBase[m]=rx;

                        // Single pass over L1D-hot rowBuf: stream XN_F16 via STNP + quantize A8 into L2-hot a8Chunk!
#if PF70_CL_HAS_NEON && PF70_CL_HAS_FP16_NEON
                        const float32x4_t vlos=vdupq_n_f32(-127.f), vhis=vdupq_n_f32(127.f);
                        const float32x4_t vlor=vdupq_n_f32(-16.f), vhir=vdupq_n_f32(16.f);
                        for (u32 s=0;s<4u;++s) {
                            const float32x4_t vis=vdupq_n_f32(invS[s]*invSc), vir=vdupq_n_f32(invS[s]*invRx);
                            const u64 xnRowOff=128ULL*MiB+(u64(s)*4096ULL+m)*4096ULL;
                            float16_t *xnRow=reinterpret_cast<float16_t*>(workHost+xnRowOff);
                            for (u32 sSpan=0;sSpan<4u;++sSpan) {
                                const u32 span=s*4u+sSpan;
                                for (u32 kb=0;kb<16u;++kb) {
                                    const u32 c=sSpan*512u+kb*32u;
                                    const float *src=rowBuf+s*2048u+c;
                                    int8_t *dst=tls->a8Chunk[span*16u+kb]+r*32u;
                                    float32x4_t r0=vld1q_f32(src+0u),  r1=vld1q_f32(src+4u);
                                    float32x4_t r2=vld1q_f32(src+8u),  r3=vld1q_f32(src+12u);
                                    float16x8_t h0=vcombine_f16(vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r0,vir),vlor),vhir)),
                                                                vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r1,vir),vlor),vhir)));
                                    float16x8_t h1=vcombine_f16(vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r2,vir),vlor),vhir)),
                                                                vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r3,vir),vlor),vhir)));
#if defined(__aarch64__)
                                    stnp32F16(xnRow+c+0u,h0,h1);
#else
                                    vst1q_f16(xnRow+c+0u,h0); vst1q_f16(xnRow+c+8u,h1);
#endif
                                    int32x4_t q0=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r0,vis),vlos),vhis));
                                    int32x4_t q1=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r1,vis),vlos),vhis));
                                    int32x4_t q2=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r2,vis),vlos),vhis));
                                    int32x4_t q3=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r3,vis),vlos),vhis));
                                    vst1q_s8(dst,vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0),vqmovn_s32(q1))),
                                                             vqmovn_s16(vcombine_s16(vqmovn_s32(q2),vqmovn_s32(q3)))));

                                    float32x4_t r4=vld1q_f32(src+16u), r5=vld1q_f32(src+20u);
                                    float32x4_t r6=vld1q_f32(src+24u), r7=vld1q_f32(src+28u);
                                    float16x8_t h2=vcombine_f16(vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r4,vir),vlor),vhir)),
                                                                vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r5,vir),vlor),vhir)));
                                    float16x8_t h3=vcombine_f16(vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r6,vir),vlor),vhir)),
                                                                vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r7,vir),vlor),vhir)));
#if defined(__aarch64__)
                                    stnp32F16(xnRow+c+16u,h2,h3);
#else
                                    vst1q_f16(xnRow+c+16u,h2); vst1q_f16(xnRow+c+24u,h3);
#endif
                                    int32x4_t q4=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r4,vis),vlos),vhis));
                                    int32x4_t q5=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r5,vis),vlos),vhis));
                                    int32x4_t q6=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r6,vis),vlos),vhis));
                                    int32x4_t q7=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r7,vis),vlos),vhis));
                                    vst1q_s8(dst+16u,vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q4),vqmovn_s32(q5))),
                                                                 vqmovn_s16(vcombine_s16(vqmovn_s32(q6),vqmovn_s32(q7)))));
                                }
                            }
                            civacNoBar(workHost,xnRowOff,4096ULL);
                        }
#else
                        for (u32 s=0;s<4u;++s) {
                            const float mulRx=invS[s]*invRx;
                            const float invSVal=invS[s];
                            for (u32 c=0;c<2048u;++c) {
                                const u32 k=s*2048u+c;
                                float y=rowBuf[k]*mulRx;
                                xnBase[xn(m,k)]=_Float16(y<-16.f ? -16.f : (y>16.f ? 16.f : y));
                                const u32 span=k>>9, kb=(k&511u)>>5, c32=k&31u;
                                tls->a8Chunk[span*16u+kb][r*32u+c32]=code(rowBuf[k]*invSVal,sc);
                            }
                        }
#endif
                    }

                    if (fused) {
                        if (liveCnt<totCnt) {
                            for (u32 p=live1;p<m1;++p) {
                                scBase[p]=0.f; rxBase[p]=0.f;
                                for (u32 s=0;s<4u;++s) {
                                    const u64 pOff=128ULL*MiB+(u64(s)*4096ULL+p)*4096ULL;
                                    std::memset(workHost+pOff,0,4096u);
                                    civacNoBar(workHost,pOff,4096ULL);
                                }
                            }
                            const size_t padBytes=size_t(totCnt-liveCnt)*32ULL;
                            for (u32 blk=0;blk<256u;++blk)
                                std::memset(tls->a8Chunk[blk]+liveCnt*32u,0,padBytes);
                        }
                        // Stream 1,024 B (16 exact contiguous 64B cache lines) per (span, kb) via STNP + dc civac!
                        const u32 pIdx=m0>>7, r0=m0&127u;
                        const size_t copyBytes=size_t(totCnt)*32ULL;
                        for (u32 span=0;span<16u;++span) {
                            const u64 spOff=(u64(span)*32ULL+pIdx)*65536ULL;
                            for (u32 kb=0;kb<16u;++kb) {
                                const u64 dstOff=spOff+(u64(kb)*128ULL+r0)*32ULL;
#if PF70_CL_HAS_NEON && defined(__aarch64__)
                                const int8_t *sp=tls->a8Chunk[span*16u+kb];
                                int8_t *dp=a8Base+dstOff;
                                for (size_t b=0;b<copyBytes;b+=32u)
                                    stnp32S8(dp+b,vld1q_s8(sp+b),vld1q_s8(sp+b+16u));
#else
                                std::memcpy(a8Base+dstOff,tls->a8Chunk[span*16u+kb],copyBytes);
#endif
                                civacNoBar(workHost,192ULL*MiB+dstOff,copyBytes);
                            }
                        }
                        civacNoBar(workHost,344ULL*MiB+u64(m0)*4ULL,u64(totCnt)*4ULL);
                        civacNoBar(workHost,344ULL*MiB+48ULL*KiB+u64(m0)*4ULL,u64(totCnt)*4ULL);
                    }
                    if (liveCnt) civacNoBar(workHost,344ULL*MiB+6048ULL*KiB+u64(m0)*4ULL,u64(liveCnt)*4ULL);
                    civacBarrier();
                }
            });
            return;
        }

        parFor(nGroups,[&](u32 gLo,u32 gHi) {
            alignas(64) float rowBuf[8192]; // 32 KiB L1D-hot per-thread buffer!
            for (u32 g=gLo;g<gHi;++g) {
                const u32 m0=rowLo+g*16u;
                const u32 m1=(m0+16u<padded) ? (m0+16u) : padded;
                const u32 live1=(m0<valid) ? ((m1<valid) ? m1 : valid) : m0;
                const u32 liveCnt=live1-m0;

                if (phase==0u || phase==1u) {
                    if (liveCnt) {
                        // Invalidate H, Block/AO, gInj on [m0, live1) with ONE dsb sy!
                        civacNoBar(workHost,u64(m0)*32768ULL,u64(liveCnt)*32768ULL);
                        civacNoBar(workHost,u64(blockMiB)*MiB+u64(m0)*8192ULL,u64(liveCnt)*8192ULL);
                        civacNoBar(workHost,344ULL*MiB+1088ULL*KiB+u64(m0)*16ULL,u64(liveCnt)*16ULL);
                        civacBarrier();
                    }
                    for (u32 m=m0;m<live1;++m) {
                        float *hRow=workF+u64(m)*8192ULL;
                        const float *bRow=blkBase+u64(m)*2048ULL;
                        const float *gRow=gInjBase+u64(m)*4ULL;
                        float peak=1.e-6f;
                        int bad=0;
                        for (u32 s=0;s<4u;++s) {
                            float *hs=hRow+s*2048u;
                            float *rb=rowBuf+s*2048u;
                            const float gv=gRow[s];
                            float ss=0.f;
#if PF70_CL_HAS_NEON
                            float32x4_t vg=vdupq_n_f32(gv);
                            float32x4_t vss0=vdupq_n_f32(0.f), vss1=vdupq_n_f32(0.f);
                            for (u32 c=0;c<2048u;c+=8u) {
                                float32x4_t v0=vfmaq_f32(vld1q_f32(hs+c),vg,vld1q_f32(bRow+c));
                                float32x4_t v1=vfmaq_f32(vld1q_f32(hs+c+4u),vg,vld1q_f32(bRow+c+4u));
                                vst1q_f32(hs+c,v0);
                                vst1q_f32(hs+c+4u,v1);
                                if (fused) {
                                    vss0=vfmaq_f32(vss0,v0,v0);
                                    vss1=vfmaq_f32(vss1,v1,v1);
                                }
                            }
                            if (fused) ss=vaddvq_f32(vaddq_f32(vss0,vss1));
#else
                            for (u32 c=0;c<2048u;++c) {
                                float v=hs[c]+gv*bRow[c];
                                if (!std::isfinite(v)) { bad=1; v=0.f; }
                                hs[c]=v;
                                if (fused) ss+=v*v;
                            }
#endif
                            if (fused) {
                                if (!std::isfinite(ss)) { bad=1; ss=0.f; }
                                float inv=1.f/std::sqrt(ss*(1.f/2048.f)+1.e-6f);
                                if (!std::isfinite(inv)) { bad=1; inv=0.f; }
                                const float *wn=nextNormHost+s*2048u;
#if PF70_CL_HAS_NEON
                                float32x4_t vinv=vdupq_n_f32(inv);
                                float32x4_t vpk0=vdupq_n_f32(peak), vpk1=vpk0;
                                for (u32 c=0;c<2048u;c+=8u) {
                                    float32x4_t x0=vmulq_f32(vmulq_f32(vld1q_f32(hs+c),vld1q_f32(wn+c)),vinv);
                                    float32x4_t x1=vmulq_f32(vmulq_f32(vld1q_f32(hs+c+4u),vld1q_f32(wn+c+4u)),vinv);
                                    vst1q_f32(rb+c,x0);
                                    vst1q_f32(rb+c+4u,x1);
                                    vpk0=vmaxq_f32(vpk0,vabsq_f32(x0));
                                    vpk1=vmaxq_f32(vpk1,vabsq_f32(x1));
                                }
                                peak=vmaxvq_f32(vmaxq_f32(vpk0,vpk1));
#else
                                for (u32 c=0;c<2048u;++c) {
                                    float x=hs[c]*wn[c]*inv;
                                    if (!std::isfinite(x)) { bad=1; x=0.f; }
                                    rb[c]=x;
                                    float ax=std::fabs(x);
                                    if (ax>peak) peak=ax;
                                }
#endif
                            }
                        }
                        if (!std::isfinite(peak)) { bad=1; peak=1.e-6f; }
                        statBase[m]=float(bad);
                        if (!fused) continue;
                        const float sc=peak/127.f, rx=peak/16.f;
                        const float invSc=1.f/sc, invRx=1.f/rx;
                        scBase[m]=sc; rxBase[m]=rx;

                        if (phase==1u && !a8StageBuf) {
                            // Mid-Post Phase 1 fallback (no host staging buffer): write XN_F16 only (AO at 192 MiB in use!)
                            for (u32 s=0;s<4u;++s) {
                                const float *rb=rowBuf+s*2048u;
                                _Float16 *xnRow=xnBase+(u64(s)*4096ULL+m)*2048ULL;
#if PF70_CL_HAS_NEON && PF70_CL_HAS_FP16_NEON
                                float32x4_t vir=vdupq_n_f32(invRx);
                                float32x4_t vlo=vdupq_n_f32(-16.f), vhi=vdupq_n_f32(16.f);
                                for (u32 c=0;c<2048u;c+=8u) {
                                    float32x4_t y0=vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(rb+c),vir),vlo),vhi);
                                    float32x4_t y1=vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(rb+c+4u),vir),vlo),vhi);
                                    vst1q_f16(reinterpret_cast<float16_t*>(xnRow+c),vcombine_f16(vcvt_f16_f32(y0),vcvt_f16_f32(y1)));
                                }
#else
                                for (u32 c=0;c<2048u;++c) {
                                    float y=rb[c]*invRx;
                                    xnRow[c]=_Float16(y<-16.f ? -16.f : (y>16.f ? 16.f : y));
                                }
#endif
                            }
                        } else {
                            // Phase 0 (post248 -> A8_8K directly) OR Phase 1 with cached host a8StageBuf (NEVER DMA-BUF 248 MiB!):
                            // SINGLE fused pass over L1D-hot rowBuf writing BOTH XN_F16 and exact FP32-quantized A8_8K!
                            const u32 pIdx=m>>7, rInP=m&127u;
#if PF70_CL_HAS_NEON && PF70_CL_HAS_FP16_NEON
                            float32x4_t vis=vdupq_n_f32(invSc), vir=vdupq_n_f32(invRx);
                            float32x4_t vlos=vdupq_n_f32(-127.f), vhis=vdupq_n_f32(127.f);
                            float32x4_t vlor=vdupq_n_f32(-16.f), vhir=vdupq_n_f32(16.f);
                            for (u32 s=0;s<4u;++s) {
                                float16_t *xnRow=reinterpret_cast<float16_t*>(xnBase+(u64(s)*4096ULL+m)*2048ULL);
                                for (u32 sSpan=0;sSpan<4u;++sSpan) {
                                    const u32 span=s*4u+sSpan;
                                    int8_t *spDst=a8Phase1Dst+(u64(span)*32ULL+pIdx)*65536ULL;
                                    for (u32 kb=0;kb<16u;++kb) {
                                        const u32 c=sSpan*512u+kb*32u;
                                        const float *src=rowBuf+s*2048u+c;
                                        int8_t *dst=spDst+(kb*128u+rInP)*32u;
                                        float32x4_t r0=vld1q_f32(src+0u), r1=vld1q_f32(src+4u);
                                        float32x4_t r2=vld1q_f32(src+8u), r3=vld1q_f32(src+12u);
                                        vst1q_f16(xnRow+c+0u, vcombine_f16(vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r0,vir),vlor),vhir)),
                                                                           vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r1,vir),vlor),vhir))));
                                        vst1q_f16(xnRow+c+8u, vcombine_f16(vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r2,vir),vlor),vhir)),
                                                                           vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r3,vir),vlor),vhir))));
                                        int32x4_t q0=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r0,vis),vlos),vhis));
                                        int32x4_t q1=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r1,vis),vlos),vhis));
                                        int32x4_t q2=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r2,vis),vlos),vhis));
                                        int32x4_t q3=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r3,vis),vlos),vhis));
                                        vst1q_s8(dst,vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0),vqmovn_s32(q1))),
                                                                 vqmovn_s16(vcombine_s16(vqmovn_s32(q2),vqmovn_s32(q3)))));

                                        float32x4_t r4=vld1q_f32(src+16u), r5=vld1q_f32(src+20u);
                                        float32x4_t r6=vld1q_f32(src+24u), r7=vld1q_f32(src+28u);
                                        vst1q_f16(xnRow+c+16u, vcombine_f16(vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r4,vir),vlor),vhir)),
                                                                            vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r5,vir),vlor),vhir))));
                                        vst1q_f16(xnRow+c+24u, vcombine_f16(vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r6,vir),vlor),vhir)),
                                                                            vcvt_f16_f32(vminq_f32(vmaxq_f32(vmulq_f32(r7,vir),vlor),vhir))));
                                        int32x4_t q4=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r4,vis),vlos),vhis));
                                        int32x4_t q5=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r5,vis),vlos),vhis));
                                        int32x4_t q6=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r6,vis),vlos),vhis));
                                        int32x4_t q7=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(r7,vis),vlos),vhis));
                                        vst1q_s8(dst+16u,vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q4),vqmovn_s32(q5))),
                                                                     vqmovn_s16(vcombine_s16(vqmovn_s32(q6),vqmovn_s32(q7)))));
                                    }
                                }
                            }
#else
                            for (u32 k=0;k<8192u;++k) {
                                float y=rowBuf[k]*invRx;
                                xnBase[xn(m,k)]=_Float16(y<-16.f ? -16.f : (y>16.f ? 16.f : y));
                                a8Phase1Dst[nz(m,k)]=code(rowBuf[k],sc);
                            }
#endif
                        }
                    }
                    // Zero padding rows [live1, m1)
                    if (fused && live1<m1) {
                        for (u32 p=live1;p<m1;++p) {
                            scBase[p]=0.f; rxBase[p]=0.f;
                            for (u32 s=0;s<4u;++s)
                                std::memset(xnBase+(u64(s)*4096ULL+p)*2048ULL,0,4096u);
                            if (phase==0u) {
                                const u32 pIdx=p>>7, rInP=p&127u;
                                for (u32 span=0;span<16u;++span) {
                                    int8_t *spDst=a8Base+(u64(span)*32ULL+pIdx)*65536ULL;
                                    for (u32 kb=0;kb<16u;++kb)
                                        std::memset(spDst+(kb*128u+rInP)*32u,0,32u);
                                }
                            }
                        }
                    }
                    // Publish CPU writes to DRAM with ONE single dsb sy per 16-row group!
                    // Note: pf70_hc_ap ALWAYS reads H (even flags=0), so H MUST be cleaned+invalidated!
                    if (liveCnt) {
                        civacNoBar(workHost,u64(m0)*32768ULL,u64(liveCnt)*32768ULL);
                        civacNoBar(workHost,344ULL*MiB+6048ULL*KiB+u64(m0)*4ULL,u64(liveCnt)*4ULL);
                    }
                    if (fused) {
                        const u32 totCnt=m1-m0;
                        civacNoBar(workHost,344ULL*MiB+u64(m0)*4ULL,u64(totCnt)*4ULL);
                        civacNoBar(workHost,344ULL*MiB+48ULL*KiB+u64(m0)*4ULL,u64(totCnt)*4ULL);
                        for (u32 s=0;s<4u;++s) {
                            if (phase==1u && !a8StageBuf) {
                                // Clean XN_F16 to PoC for NPU while keeping it HOT in CPU L2/L3 for Phase 2 fallback!
                                cvacNoBar(workHost,128ULL*MiB+(u64(s)*4096ULL+m0)*4096ULL,u64(totCnt)*4096ULL);
                            } else {
                                civacNoBar(workHost,128ULL*MiB+(u64(s)*4096ULL+m0)*4096ULL,u64(totCnt)*4096ULL);
                            }
                        }
                        if (phase==0u) {
                            const u32 pIdx=m0>>7, r0=m0&127u;
                            for (u32 span=0;span<16u;++span) {
                                const u64 spOff=192ULL*MiB+(u64(span)*32ULL+pIdx)*65536ULL;
                                for (u32 kb=0;kb<16u;++kb)
                                    civacNoBar(workHost,spOff+(u64(kb)*128ULL+r0)*32ULL,u64(totCnt)*32ULL);
                            }
                        }
                    }
                    civacBarrier();
                } else {
                    // phase == 2: Mid-Post Phase 2 (after AO barrier) — publish A8_8K + padding!
                    const u32 pIdx=m0>>7, r0=m0&127u, totCnt=m1-m0;
                    if (a8StageBuf) {
                        // Fast contiguous copy from cached host RAM a8StageBuf -> DMA-BUF A8_8K (192 MiB)!
                        for (u32 span=0;span<16u;++span) {
                            const u64 spBase=(u64(span)*32ULL+pIdx)*65536ULL;
                            const int8_t *spSrc=a8StageBuf+spBase;
                            int8_t *spDst=a8Base+spBase;
                            for (u32 kb=0;kb<16u;++kb) {
                                const u64 kbOff=(u64(kb)*128ULL+r0)*32ULL;
                                if (liveCnt) std::memcpy(spDst+kbOff,spSrc+kbOff,u64(liveCnt)*32ULL);
                                if (liveCnt<totCnt) std::memset(spDst+kbOff+u64(liveCnt)*32ULL,0,u64(totCnt-liveCnt)*32ULL);
                            }
                        }
                    } else {
                        // Fallback (no host staging): convert XN_F16 -> A8_8K
                        for (u32 m=m0;m<live1;++m) {
                            const u32 rInP=m&127u;
                            for (u32 s=0;s<4u;++s) {
                                const _Float16 *xnRow=xnBase+(u64(s)*4096ULL+m)*2048ULL;
#if PF70_CL_HAS_NEON && PF70_CL_HAS_FP16_NEON
                                const float32x4_t v7=vdupq_n_f32(7.9375f);
                                const float32x4_t vlo=vdupq_n_f32(-127.f), vhi=vdupq_n_f32(127.f);
                                const float16_t *xr=reinterpret_cast<const float16_t*>(xnRow);
                                for (u32 sSpan=0;sSpan<4u;++sSpan) {
                                    const u32 span=s*4u+sSpan;
                                    int8_t *spDst=a8Base+(u64(span)*32ULL+pIdx)*65536ULL;
                                    for (u32 kb=0;kb<16u;++kb) {
                                        const u32 c=sSpan*512u+kb*32u;
                                        int8_t *dst=spDst+(kb*128u+rInP)*32u;
                                        float16x8_t x0=vld1q_f16(xr+c+0u), x1=vld1q_f16(xr+c+8u);
                                        int32x4_t q0=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(x0)),v7),vlo),vhi));
                                        int32x4_t q1=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(x0)),v7),vlo),vhi));
                                        int32x4_t q2=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(x1)),v7),vlo),vhi));
                                        int32x4_t q3=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(x1)),v7),vlo),vhi));
                                        vst1q_s8(dst,vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0),vqmovn_s32(q1))),
                                                                 vqmovn_s16(vcombine_s16(vqmovn_s32(q2),vqmovn_s32(q3)))));
                                        float16x8_t x2=vld1q_f16(xr+c+16u), x3=vld1q_f16(xr+c+24u);
                                        int32x4_t q4=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(x2)),v7),vlo),vhi));
                                        int32x4_t q5=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(x2)),v7),vlo),vhi));
                                        int32x4_t q6=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_low_f16(x3)),v7),vlo),vhi));
                                        int32x4_t q7=vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vcvt_f32_f16(vget_high_f16(x3)),v7),vlo),vhi));
                                        vst1q_s8(dst+16u,vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q4),vqmovn_s32(q5))),
                                                                     vqmovn_s16(vcombine_s16(vqmovn_s32(q6),vqmovn_s32(q7)))));
                                    }
                                }
#else
                                for (u32 c=0;c<2048u;++c)
                                    a8Base[nz(m,s*2048u+c)]=code(float(xnRow[c])*7.9375f,1.f);
#endif
                            }
                        }
                        for (u32 p=live1;p<m1;++p) {
                            const u32 rInP=p&127u;
                            for (u32 span=0;span<16u;++span) {
                                int8_t *spDst=a8Base+(u64(span)*32ULL+pIdx)*65536ULL;
                                for (u32 kb=0;kb<16u;++kb) std::memset(spDst+(kb*128u+rInP)*32u,0,32u);
                            }
                        }
                    }
                    for (u32 span=0;span<16u;++span) {
                        const u64 spOff=192ULL*MiB+(u64(span)*32ULL+pIdx)*65536ULL;
                        for (u32 kb=0;kb<16u;++kb)
                            civacNoBar(workHost,spOff+(u64(kb)*128ULL+r0)*32ULL,u64(totCnt)*32ULL);
                    }
                    civacBarrier();
                }
            }
        });
    }

    // Wave-5e/7 Zero-OpenCL CPU Post wrapper reading cached hostBlock directly (8-Big-Core STNP + PRFM + dc civac).
    template<class ParallelFor>
    static void runPostCpuFromHostBlock(ParallelFor &&parFor,uint8_t *workHost,
                                        const float *hostBlock,const float *nextNormHost,
                                        bool fused,u32 valid,bool invalidateH=false) {
        require(workHost && hostBlock && valid && valid<=4096u && (!fused || nextNormHost));
        postRowsCpu(parFor,workHost,nextNormHost,fused,0u,valid,248u,0u,nullptr,hostBlock,invalidateH);
    }
