// Private modular unit included by pf70_maleoon_cl.h — do not include directly.

    // ========================================================================
    // Wave-10 Zero-Bubble End-of-Layer Fusion (0 ULP bit-exact to foldLast + foldTail + postRowsCpu!):
    //   - Eliminates writing hostBlock in foldLast + read/writing hostBlock in foldTail + re-reading
    //     hostBlock in postRowsCpu (-243 MiB/layer = -9.7 GiB DRAM traffic across 40L!).
    //   - Chunk-0-first execution allows nextHc0 (layer+1, ch=0, slot 0) to launch immediately after
    //     Chunk 0 finishes, hiding 100% of Chunk 1 fused foldLast+foldTail+post underneath nextHc0!
    //   - copyLastOutToHostCpu() copies Output[lastPar] (<=16 MiB, ~0.2 ms or hidden behind NPU opt0=4)
    //     into cached host RAM so Chunk 1 never races with nextHc0 writing AP into slot 0 [248..344 MiB)!
    // ========================================================================
    struct FoldEntryPod { u32 rowIdx; float weight; };
    static_assert(sizeof(FoldEntryPod)==8u);

    struct FusedFoldSources {
        const float *hostBlock=nullptr;          // [validTotal, 2048] FP32 (windows 0..nW-2), or nullptr if initFromSharedDma
        bool initFromSharedDma=false;            // true when nW <= 1 (base comes from workHost + 248 MiB)
        uint8_t *routedArena=nullptr;            // slot-0 DMA-BUF holding Output[lastPar] at (296 + 16*par) MiB
        u32 lastPar=0u;
        u32 lastCutReal=0u;
        u32 lastCutPadded=0u;                    // optional exact lastCut.padded (avoids 3x over-copying when lastCut is partial!)
        const void *lastFoldTbl=nullptr;         // FoldEntryPod[validTotal * 8] (hostFoldTbl[lastCut.ordinal % 3])
        const uint16_t *lastOutHostOverride=nullptr; // optional cached host copy of Output[lastPar] (race-free with nextHc0!)
        bool bulkInvLastOut=true;                // bulk-invalidate Output[lastPar] once before reading from routedArena
        const uint16_t *tailOut=nullptr;         // TailPlan::tailOut.data() (or nullptr)
        const void *tailHits=nullptr;            // FoldEntryPod[validTotal * 8] (TailPlan::hits.data())
        const u32 *tailHitCnt=nullptr;           // u32[validTotal] (TailPlan::hitCnt.data())
        u32 tokBase=0u;                          // global token offset for this chunk (0 for Chunk 0, valid0 for Chunk 1)
    };

    static inline u32 boundLastOutRows(u32 cutReal,u32 cutPadded=0u) noexcept {
        if (cutPadded>0u && cutPadded<=4096u) return cutPadded;
        return (cutReal>0u && cutReal<=4096u)
            ? std::min<u32>(4096u,cutReal+std::min<u32>(cutReal,256u)*15u) : 0u;
    }

    // Bulk-invalidate Output[par][0..boundRow) and copy into cached host dstHostU16 (4096*2048 uint16_t cap)
    // so Chunk 1 fused post can safely run concurrently with nextHc0(slot 0) (~0.18 ms when lastCutPadded is passed!).
    template<class ParallelFor>
    static void copyLastOutToHostCpu(ParallelFor &&parFor,uint8_t *routedArena,u32 lastPar,u32 lastCutReal,
                                     uint16_t *__restrict__ dstHostU16,bool doCivac=true,u32 lastCutPadded=0u) {
        const u32 boundRow=boundLastOutRows(lastCutReal,lastCutPadded);
        if (!boundRow) return;
        require(routedArena && dstHostU16);
        const size_t outByteOff=(248ULL+48ULL+16ULL*u64(lastPar & 1u))*MiB;
        const size_t totalBytes=size_t(boundRow)*4096ULL;
        const size_t sliceBytes=((totalBytes/8ULL)+63ULL)&~size_t(63);
        const uint8_t *srcBase=routedArena+outByteOff;
        uint8_t *dstBase=reinterpret_cast<uint8_t*>(dstHostU16);
        parFor(8u,[&](u32 tLo,u32 tHi) {
            for (u32 t=tLo;t<tHi;++t) {
                const size_t lo=size_t(t)*sliceBytes;
                if (lo>=totalBytes) continue;
                const size_t len=std::min(sliceBytes,totalBytes-lo);
                if (doCivac) {
                    civacNoBar(routedArena,outByteOff+lo,len);
                    civacBarrier();
                }
                std::memcpy(dstBase+lo,srcBase+lo,len);
            }
        });
    }

    static inline float fp16ToF32Scalar(uint16_t bits) noexcept {
        _Float16 h; std::memcpy(&h,&bits,2); return float(h);
    }

    // 0-ULP bit-exact fused row assembly: dstBlk[0..2047] = base[c] + sum(lastCut hits) + sum(tailPlan hits).
    // Uses register-only asm barrier to prevent FMLA contraction -> 0 ULP bit-identical to foldWindowToHostMulti + foldTailPlanToHost!
    template<bool StnpDst>
    static inline void assembleFusedRow(const float *__restrict__ basePtr,
                                        const uint16_t *__restrict__ lastOutH,bool lastIsDma,
                                        const FoldEntryPod *__restrict__ lastEntries,
                                        const uint16_t *__restrict__ tailOutH,
                                        const FoldEntryPod *__restrict__ tailEntries,u32 nTailIn,
                                        float *__restrict__ dstBlk) noexcept {
        const uint16_t *srcPtr[16];
        float hitW[16];
        bool isDmaSrc[16];
        u32 nHits=0u;
        if (lastOutH && lastEntries) {
            for (u32 k=0;k<8u;++k) {
                const u32 rIdx=lastEntries[k].rowIdx;
                if (rIdx==0xffffffffu) break;
                srcPtr[nHits]=lastOutH+size_t(rIdx)*2048ULL;
                hitW[nHits]=lastEntries[k].weight;
                isDmaSrc[nHits]=lastIsDma;
                ++nHits;
            }
        }
        if (tailOutH && tailEntries && nTailIn) {
            const u32 nt=(nTailIn<8u) ? nTailIn : 8u;
            for (u32 k=0;k<nt;++k) {
                srcPtr[nHits]=tailOutH+size_t(tailEntries[k].rowIdx)*2048ULL;
                hitW[nHits]=tailEntries[k].weight;
                isDmaSrc[nHits]=false;
                ++nHits;
            }
        }
        if (!nHits) {
            if (dstBlk!=basePtr) {
#if PF70_CL_HAS_NEON && defined(__aarch64__)
                if constexpr (StnpDst) {
                    for (u32 c=0;c<2048u;c+=16u) {
                        stnp32F32(dstBlk+c+0u, vld1q_f32(basePtr+c+0u), vld1q_f32(basePtr+c+4u));
                        stnp32F32(dstBlk+c+8u, vld1q_f32(basePtr+c+8u), vld1q_f32(basePtr+c+12u));
                    }
                    return;
                }
#endif
                std::memcpy(dstBlk,basePtr,8192ULL);
            }
            return;
        }
#if PF70_CL_HAS_NEON && PF70_CL_HAS_FP16_NEON
        if (nHits==1u) {
            const uint16_t *__restrict__ s0=srcPtr[0];
            const float32x4_t w0=vdupq_n_f32(hitW[0]);
            const bool d0=isDmaSrc[0];
            for (u32 c=0;c<2048u;c+=16u) {
                if (c+64u<2048u) {
                    __builtin_prefetch(basePtr+c+64u,0,0);
                    __builtin_prefetch(s0+c+64u,0,0);
                }
                float32x4_t a0=vld1q_f32(basePtr+c+0u),  a1=vld1q_f32(basePtr+c+4u);
                float32x4_t a2=vld1q_f32(basePtr+c+8u),  a3=vld1q_f32(basePtr+c+12u);
                float16x8_t h0,h1;
#if defined(__aarch64__)
                if (d0) ldnp32F16(s0+c,h0,h1);
                else { h0=vreinterpretq_f16_u16(vld1q_u16(s0+c)); h1=vreinterpretq_f16_u16(vld1q_u16(s0+c+8u)); }
#else
                (void)d0;
                h0=vreinterpretq_f16_u16(vld1q_u16(s0+c)); h1=vreinterpretq_f16_u16(vld1q_u16(s0+c+8u));
#endif
                float32x4_t p0=vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)), w0);
                float32x4_t p1=vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)),w0);
                float32x4_t p2=vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)), w0);
                float32x4_t p3=vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)),w0);
                asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                a0=vaddq_f32(a0,p0); a1=vaddq_f32(a1,p1); a2=vaddq_f32(a2,p2); a3=vaddq_f32(a3,p3);
#if defined(__aarch64__)
                if constexpr (StnpDst) { stnp32F32(dstBlk+c+0u,a0,a1); stnp32F32(dstBlk+c+8u,a2,a3); }
                else { vst1q_f32(dstBlk+c+0u,a0); vst1q_f32(dstBlk+c+4u,a1); vst1q_f32(dstBlk+c+8u,a2); vst1q_f32(dstBlk+c+12u,a3); }
#else
                vst1q_f32(dstBlk+c+0u,a0); vst1q_f32(dstBlk+c+4u,a1); vst1q_f32(dstBlk+c+8u,a2); vst1q_f32(dstBlk+c+12u,a3);
#endif
            }
        } else if (nHits==2u) {
            const uint16_t *__restrict__ s0=srcPtr[0], *__restrict__ s1=srcPtr[1];
            const float32x4_t w0=vdupq_n_f32(hitW[0]), w1=vdupq_n_f32(hitW[1]);
            const bool d0=isDmaSrc[0], d1=isDmaSrc[1];
            for (u32 c=0;c<2048u;c+=16u) {
                if (c+64u<2048u) {
                    __builtin_prefetch(basePtr+c+64u,0,0);
                    __builtin_prefetch(s0+c+64u,0,0);
                    __builtin_prefetch(s1+c+64u,0,0);
                }
                float32x4_t a0=vld1q_f32(basePtr+c+0u),  a1=vld1q_f32(basePtr+c+4u);
                float32x4_t a2=vld1q_f32(basePtr+c+8u),  a3=vld1q_f32(basePtr+c+12u);
                {
                    float16x8_t h0,h1;
#if defined(__aarch64__)
                    if (d0) ldnp32F16(s0+c,h0,h1);
                    else { h0=vreinterpretq_f16_u16(vld1q_u16(s0+c)); h1=vreinterpretq_f16_u16(vld1q_u16(s0+c+8u)); }
#else
                    (void)d0;
                    h0=vreinterpretq_f16_u16(vld1q_u16(s0+c)); h1=vreinterpretq_f16_u16(vld1q_u16(s0+c+8u));
#endif
                    float32x4_t p0=vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)), w0);
                    float32x4_t p1=vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)),w0);
                    float32x4_t p2=vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)), w0);
                    float32x4_t p3=vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)),w0);
                    asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                    a0=vaddq_f32(a0,p0); a1=vaddq_f32(a1,p1); a2=vaddq_f32(a2,p2); a3=vaddq_f32(a3,p3);
                }
                {
                    float16x8_t h0,h1;
#if defined(__aarch64__)
                    if (d1) ldnp32F16(s1+c,h0,h1);
                    else { h0=vreinterpretq_f16_u16(vld1q_u16(s1+c)); h1=vreinterpretq_f16_u16(vld1q_u16(s1+c+8u)); }
#else
                    (void)d1;
                    h0=vreinterpretq_f16_u16(vld1q_u16(s1+c)); h1=vreinterpretq_f16_u16(vld1q_u16(s1+c+8u));
#endif
                    float32x4_t p0=vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)), w1);
                    float32x4_t p1=vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)),w1);
                    float32x4_t p2=vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)), w1);
                    float32x4_t p3=vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)),w1);
                    asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                    a0=vaddq_f32(a0,p0); a1=vaddq_f32(a1,p1); a2=vaddq_f32(a2,p2); a3=vaddq_f32(a3,p3);
                }
#if defined(__aarch64__)
                if constexpr (StnpDst) { stnp32F32(dstBlk+c+0u,a0,a1); stnp32F32(dstBlk+c+8u,a2,a3); }
                else { vst1q_f32(dstBlk+c+0u,a0); vst1q_f32(dstBlk+c+4u,a1); vst1q_f32(dstBlk+c+8u,a2); vst1q_f32(dstBlk+c+12u,a3); }
#else
                vst1q_f32(dstBlk+c+0u,a0); vst1q_f32(dstBlk+c+4u,a1); vst1q_f32(dstBlk+c+8u,a2); vst1q_f32(dstBlk+c+12u,a3);
#endif
            }
        } else {
            float32x4_t vW[16];
            for (u32 k=0;k<nHits;++k) vW[k]=vdupq_n_f32(hitW[k]);
            for (u32 c=0;c<2048u;c+=16u) {
                if (c+64u<2048u) __builtin_prefetch(basePtr+c+64u,0,0);
                float32x4_t a0=vld1q_f32(basePtr+c+0u),  a1=vld1q_f32(basePtr+c+4u);
                float32x4_t a2=vld1q_f32(basePtr+c+8u),  a3=vld1q_f32(basePtr+c+12u);
                for (u32 k=0;k<nHits;++k) {
                    const uint16_t *sk=srcPtr[k]+c;
                    if (c+64u<2048u) __builtin_prefetch(sk+64u,0,0);
                    float16x8_t h0,h1;
#if defined(__aarch64__)
                    if (isDmaSrc[k]) ldnp32F16(sk,h0,h1);
                    else { h0=vreinterpretq_f16_u16(vld1q_u16(sk)); h1=vreinterpretq_f16_u16(vld1q_u16(sk+8u)); }
#else
                    h0=vreinterpretq_f16_u16(vld1q_u16(sk)); h1=vreinterpretq_f16_u16(vld1q_u16(sk+8u));
#endif
                    const float32x4_t wk=vW[k];
                    float32x4_t p0=vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)), wk);
                    float32x4_t p1=vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)),wk);
                    float32x4_t p2=vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)), wk);
                    float32x4_t p3=vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)),wk);
                    asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                    a0=vaddq_f32(a0,p0); a1=vaddq_f32(a1,p1); a2=vaddq_f32(a2,p2); a3=vaddq_f32(a3,p3);
                }
#if defined(__aarch64__)
                if constexpr (StnpDst) { stnp32F32(dstBlk+c+0u,a0,a1); stnp32F32(dstBlk+c+8u,a2,a3); }
                else { vst1q_f32(dstBlk+c+0u,a0); vst1q_f32(dstBlk+c+4u,a1); vst1q_f32(dstBlk+c+8u,a2); vst1q_f32(dstBlk+c+12u,a3); }
#else
                vst1q_f32(dstBlk+c+0u,a0); vst1q_f32(dstBlk+c+4u,a1); vst1q_f32(dstBlk+c+8u,a2); vst1q_f32(dstBlk+c+12u,a3);
#endif
            }
        }
#else
        (void)isDmaSrc;
        for (u32 c=0;c<2048u;++c) {
            float acc=basePtr[c];
            for (u32 k=0;k<nHits;++k) {
                volatile float prod=fp16ToF32Scalar(srcPtr[k][c])*hitW[k];
                acc+=prod;
            }
            dstBlk[c]=acc;
        }
#endif
    }

    // Wave-10 Helper A (2-IP Chunk-0 Pre-Step): Fuses base + lastCut + tailPlan for rows [rowLo, rowHi)
    // and streams directly into workHost + 248 MiB (DMA-BUF Block) via STNP + dc civac so NPU opt0=4 can
    // execute post248 on [rowLo, rowHi) concurrently with 8-Big-Core CPU postRowsFusedFoldCpu on [rowHi, valid)!
    template<class ParallelFor>
    static void foldFusedRangeToDma248Cpu(ParallelFor &&parFor,uint8_t *workHost,
                                          u32 rowLo,u32 rowHi,const FusedFoldSources &src) {
        require(workHost && rowLo<=rowHi && rowHi<=4096u && (src.initFromSharedDma || src.hostBlock));
        if (rowLo==rowHi) return;
        const bool useDmaLast=(src.lastOutHostOverride==nullptr && src.routedArena!=nullptr && src.lastFoldTbl!=nullptr);
        const uint16_t *lastOutH=src.lastOutHostOverride
            ? src.lastOutHostOverride
            : (useDmaLast ? reinterpret_cast<const uint16_t*>(src.routedArena+(248ULL+48ULL+16ULL*u64(src.lastPar & 1u))*MiB) : nullptr);
        if (useDmaLast && src.bulkInvLastOut) {
            const u32 boundRow=boundLastOutRows(src.lastCutReal,src.lastCutPadded);
            if (boundRow) {
                const size_t outByteOff=(248ULL+48ULL+16ULL*u64(src.lastPar & 1u))*MiB;
                const size_t totalBytes=size_t(boundRow)*4096ULL;
                const size_t sliceBytes=((totalBytes/8ULL)+63ULL)&~size_t(63);
                parFor(8u,[&](u32 tLo,u32 tHi) {
                    for (u32 t=tLo;t<tHi;++t) {
                        const size_t lo=size_t(t)*sliceBytes;
                        if (lo<totalBytes) civacNoBar(src.routedArena,outByteOff+lo,std::min(sliceBytes,totalBytes-lo));
                    }
                    civacBarrier();
                });
            }
        }
        const FoldEntryPod *lastTbl=reinterpret_cast<const FoldEntryPod*>(src.lastFoldTbl);
        const FoldEntryPod *tailTbl=reinterpret_cast<const FoldEntryPod*>(src.tailHits);
        float *dmaBlk=reinterpret_cast<float*>(workHost+248ULL*MiB);
        const u32 nChunks=(rowHi-rowLo+15u)/16u;
        parFor(nChunks,[&](u32 cLo,u32 cHi) {
            for (u32 ch=cLo;ch<cHi;++ch) {
                const u32 m0=rowLo+ch*16u;
                const u32 m1=(m0+16u<rowHi) ? (m0+16u) : rowHi;
                if (src.initFromSharedDma) {
                    civacNoBar(workHost,248ULL*MiB+u64(m0)*8192ULL,u64(m1-m0)*8192ULL);
                    civacBarrier();
                }
                for (u32 m=m0;m<m1;++m) {
                    const u32 gTok=src.tokBase+m;
                    const float *basePtr=src.initFromSharedDma ? (dmaBlk+u64(m)*2048ULL) : (src.hostBlock+u64(gTok)*2048ULL);
                    const FoldEntryPod *le=lastTbl ? (lastTbl+u64(gTok)*8ULL) : nullptr;
                    const FoldEntryPod *te=(src.tailOut && tailTbl && src.tailHitCnt) ? (tailTbl+u64(gTok)*8ULL) : nullptr;
                    const u32 nt=te ? src.tailHitCnt[gTok] : 0u;
                    assembleFusedRow<true>(basePtr,lastOutH,useDmaLast,le,src.tailOut,te,nt,dmaBlk+u64(m)*2048ULL);
                    civacNoBar(workHost,248ULL*MiB+u64(m)*8192ULL,8192ULL);
                }
                civacBarrier();
            }
        });
    }

    // Wave-10 Helper B (Single-Pass L1D-Fused foldLast + foldTail + postRowsCpu!):
    // Processes [rowLo, valid) + padding [valid, padded) for ONE work slot (rowLo % 128 == 0).
    // Assembles each token's final bRow into 8 KiB L1D scratch (0 writeback to hostBlock!) and
    // immediately streams H += gInj*bRow, RMSNorm, XN_F16, A8_8K via STNP + PRFM + dc civac!
    template<class ParallelFor>
    static void postRowsFusedFoldCpu(ParallelFor &&parFor,uint8_t *workHost,const float *nextNormHost,
                                     bool fused,u32 rowLo,u32 valid,const FusedFoldSources &src,
                                     bool invalidateH=false,bool flushH=true) {
        const u32 padded=(valid+127u)&~127u;
        if (rowLo>=padded) return;
        require(workHost && valid && valid<=4096u && (rowLo & 127u)==0u &&
                (!fused || nextNormHost) && (src.initFromSharedDma || src.hostBlock));

        const bool useDmaLast=(src.lastOutHostOverride==nullptr && src.routedArena!=nullptr && src.lastFoldTbl!=nullptr);
        const uint16_t *lastOutH=src.lastOutHostOverride
            ? src.lastOutHostOverride
            : (useDmaLast ? reinterpret_cast<const uint16_t*>(src.routedArena+(248ULL+48ULL+16ULL*u64(src.lastPar & 1u))*MiB) : nullptr);
        if (useDmaLast && src.bulkInvLastOut) {
            const u32 boundRow=boundLastOutRows(src.lastCutReal,src.lastCutPadded);
            if (boundRow) {
                const size_t outByteOff=(248ULL+48ULL+16ULL*u64(src.lastPar & 1u))*MiB;
                const size_t totalBytes=size_t(boundRow)*4096ULL;
                const size_t sliceBytes=((totalBytes/8ULL)+63ULL)&~size_t(63);
                parFor(8u,[&](u32 tLo,u32 tHi) {
                    for (u32 t=tLo;t<tHi;++t) {
                        const size_t lo=size_t(t)*sliceBytes;
                        if (lo<totalBytes) civacNoBar(src.routedArena,outByteOff+lo,std::min(sliceBytes,totalBytes-lo));
                    }
                    civacBarrier();
                });
            }
        }

        const FoldEntryPod *lastTbl=reinterpret_cast<const FoldEntryPod*>(src.lastFoldTbl);
        const FoldEntryPod *tailTbl=reinterpret_cast<const FoldEntryPod*>(src.tailHits);
        float *workF=reinterpret_cast<float*>(workHost);
        _Float16 *xnBase=reinterpret_cast<_Float16*>(workHost+128ULL*MiB);
        (void)xnBase;
        int8_t *a8Base=reinterpret_cast<int8_t*>(workHost+192ULL*MiB);
        float *scBase=workF+(344ULL<<18);
        float *rxBase=scBase+12288u;
        float *gInjBase=scBase+1088u*256u;
        float *statBase=scBase+6048u*256u;
        const float *sharedDma=workF+(248ULL<<18);

        const u32 nChunks=(padded-rowLo+31u)/32u;
        parFor(nChunks,[&](u32 cLo,u32 cHi) {
            struct alignas(64) FusedChunkScratch {
                alignas(64) float blkBuf[2048];         // 8 KiB L1D-hot assembled Block row!
                alignas(64) float rowBuf[8192];         // 32 KiB L1D-hot normalized row
                alignas(64) int8_t a8Chunk[256][1024];  // 256 KiB L2-hot: [span*16 + kb][32 rows x 32 B]
            };
            static thread_local std::unique_ptr<FusedChunkScratch> tls;
            if (!tls) tls.reset(new FusedChunkScratch());
            float *blkBuf=tls->blkBuf;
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
                    if (src.initFromSharedDma)
                        civacNoBar(workHost,248ULL*MiB+u64(m0)*8192ULL,u64(liveCnt)*8192ULL);
                    civacNoBar(workHost,344ULL*MiB+1088ULL*KiB+u64(m0)*16ULL,u64(liveCnt)*16ULL);
                    civacBarrier();
                }

                for (u32 r=0;r<liveCnt;++r) {
                    const u32 m=m0+r;
                    const u32 gTok=src.tokBase+m;
                    const float *basePtr=src.initFromSharedDma ? (sharedDma+u64(m)*2048ULL) : (src.hostBlock+u64(gTok)*2048ULL);
                    const FoldEntryPod *le=lastTbl ? (lastTbl+u64(gTok)*8ULL) : nullptr;
                    const FoldEntryPod *te=(src.tailOut && tailTbl && src.tailHitCnt) ? (tailTbl+u64(gTok)*8ULL) : nullptr;
                    const u32 nt=te ? src.tailHitCnt[gTok] : 0u;
                    const bool hasLast=(lastOutH && le && le[0].rowIdx!=0xffffffffu);
                    const float *bRow=basePtr;
                    if (hasLast || nt) {
                        assembleFusedRow<false>(basePtr,lastOutH,useDmaLast,le,src.tailOut,te,nt,blkBuf);
                        bRow=blkBuf;
                    }

                    float *hRow=workF+u64(m)*8192ULL;
                    const float *gRow=gInjBase+u64(m)*4ULL;
                    float invS[4]={0.f,0.f,0.f,0.f};
                    float peak=1.e-6f;
                    int bad=0;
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
                                    if (s==0u && bRow==basePtr) asm volatile("prfm pldl1strm, [%0]" :: "r"(bRow+c+64u));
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
                                    if (s==0u && bRow==basePtr) asm volatile("prfm pldl1strm, [%0]" :: "r"(bRow+c+64u));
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
                                const float *srcR=rowBuf+s*2048u+c;
                                int8_t *dst=tls->a8Chunk[span*16u+kb]+r*32u;
                                float32x4_t r0=vld1q_f32(srcR+0u),  r1=vld1q_f32(srcR+4u);
                                float32x4_t r2=vld1q_f32(srcR+8u),  r3=vld1q_f32(srcR+12u);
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

                                float32x4_t r4=vld1q_f32(srcR+16u), r5=vld1q_f32(srcR+20u);
                                float32x4_t r6=vld1q_f32(srcR+24u), r7=vld1q_f32(srcR+28u);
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
    }
