// Private modular unit included by pf70_cpu_csr_pack.h — do not include directly.

inline float halfToFloat(uint16_t bits) {
    _Float16 h; std::memcpy(&h,&bits,2); return float(h);
}
inline void weightedAdd(float *dst,const uint16_t *src,float weight) {
    // The product is a rounding boundary even on a compiler targeting FMLA.
#if PF70_HAS_NEON
    for (u32 k=0;k<2048;k+=4) {
        float32x4_t x=vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src+k)));
        volatile float32x4_t product=vmulq_n_f32(x,weight);
        vst1q_f32(dst+k,vaddq_f32(vld1q_f32(dst+k),product));
    }
#else
    for (u32 k=0;k<2048;++k) {
        volatile float product=halfToFloat(src[k])*weight;
        dst[k]+=product;
    }
#endif
}
// 8-Big-Core Cached-Host Window Fold (eliminates 45 GiB GPU shared-DRAM contention + all OpenCL fold calls!).
// - Single sequential 8-core bulk invalidate of Output[par][0..boundRow) (and SharedBlock when initFromSharedDma),
//   where boundRow = min(4096, cutReal + min(cutReal, 256) * 15) >= cut.padded (exact tight upper bound -> 8 dsb sy total!).
// - Skips tokens with 0 hits in O(1) when !initFromSharedDma && !zeroInitHost.
// - Accumulates all H (1..8) hits per token in a single register-resident pass over hostBlock in exact ascending
//   k = 0..H-1 order using separate mul + add (0 ULP bit-identical to pf70_fold_window and Fold::add, det = 0!).
inline void foldWindowToHost(Cpu12 &cpu,uint8_t *workArena,u32 par,u32 cutReal,
                             const GpuFoldEntry *__restrict__ foldTbl,u32 valid,
                             float *__restrict__ hostBlock,
                             bool initFromSharedDma,bool zeroInitHost=false,u32 cutPadded=0u,
                             const uint16_t *coherentRing=nullptr,u32 sharedRow=0u) {
    require(workArena && foldTbl && hostBlock && valid && valid<=4096u && sharedRow<=4096u-valid &&
            !(initFromSharedDma && zeroInitHost));
    const u32 parity=par & 1u;
    const size_t outByteOff=(248ULL+48ULL+16ULL*u64(parity))*MiB;
    const uint16_t *__restrict__ outH=coherentRing ? coherentRing : reinterpret_cast<const uint16_t*>(workArena+outByteOff);
    const size_t sharedOff=248ULL*MiB+size_t(sharedRow)*8192ULL;
    const float *__restrict__ sharedDma=reinterpret_cast<const float*>(workArena+sharedOff);
    const u32 boundRow=coherentRing ? 0u : (cutPadded>0u && cutPadded<=4096u) ? cutPadded
        : ((cutReal>0u && cutReal<=4096u) ? std::min<u32>(4096u,cutReal+std::min<u32>(cutReal,256u)*15u) : 0u);
    if (boundRow>0u || initFromSharedDma) {
        const size_t outBytes=size_t(boundRow)*4096ULL;
        const size_t outSlice=((outBytes/8ULL)+63ULL)&~size_t(63);
        const size_t shBytes=initFromSharedDma ? size_t(valid)*8192ULL : 0ULL;
        const size_t shSlice=((shBytes/8ULL)+63ULL)&~size_t(63);
        cpu.parallelForTop(8u,1u,8u,[&](u32 tLo,u32 tHi) {
            for (u32 t=tLo;t<tHi;++t) {
                if (outBytes) {
                    const size_t lo=size_t(t)*outSlice;
                    if (lo<outBytes) civacNoBar(workArena,outByteOff+lo,std::min(outSlice,outBytes-lo));
                }
                if (shBytes) {
                    const size_t lo=size_t(t)*shSlice;
                    if (lo<shBytes) civacNoBar(workArena,sharedOff+lo,std::min(shSlice,shBytes-lo));
                }
            }
            civacBarrier();
        });
    }
    const u32 nChunks=(valid+15u)/16u;

    cpu.parallelForTop(nChunks,1u,8u,[&](u32 cLo,u32 cHi) {
        u32 hitRow[16][8];
        float hitW[16][8];
        u32 hitN[16];
        for (u32 ch=cLo;ch<cHi;++ch) {
            const u32 m0=ch*16u;
            const u32 mCnt=(valid-m0)<16u ? (valid-m0) : 16u;
            bool needBar=false;
            for (u32 r=0;r<mCnt;++r) {
                const GpuFoldEntry *te=foldTbl+size_t(m0+r)*8ULL;
                u32 h=0;
                for (;h<8u;++h) {
                    const u32 rIdx=te[h].rowIdx;
                    if (rIdx==invalid) break;
                    require(rIdx<(coherentRing ? 432u*256u : 4096u));
                    hitRow[r][h]=rIdx;
                    hitW[r][h]=te[h].weight;
                    if (!coherentRing && rIdx>=boundRow) {
                        civacNoBar(const_cast<uint16_t*>(outH),size_t(rIdx)*4096ULL,4096ULL);
                        needBar=true;
                    }
                }
                hitN[r]=h;
            }
            if (needBar) civacBarrier();

            for (u32 r=0;r<mCnt;++r) {
                const u32 m=m0+r;
                const u32 h=hitN[r];
                float *__restrict__ dst=hostBlock+size_t(m)*2048ULL;
                if (!h) {
                    if (initFromSharedDma) std::memcpy(dst,sharedDma+size_t(m)*2048ULL,8192ULL);
                    else if (zeroInitHost) std::memset(dst,0,8192ULL);
                    continue;
                }
                const float *__restrict__ baseSrc=initFromSharedDma ? (sharedDma+size_t(m)*2048ULL) : dst;
                const uint16_t *srcPtr[8];
                for (u32 k=0;k<h;++k) srcPtr[k]=outH+size_t(hitRow[r][k])*2048ULL;
#if PF70_HAS_NEON
                if (h==1u) {
                    const uint16_t *__restrict__ s0=srcPtr[0];
                    const float32x4_t w0=vdupq_n_f32(hitW[r][0]);
                    for (u32 c=0;c<2048u;c+=16u) {
                        if (c+64u<2048u) {
                            __builtin_prefetch(s0+c+64u,0,0);
                            if (!zeroInitHost) __builtin_prefetch(baseSrc+c+64u,0,0);
                            __builtin_prefetch(dst+c+128u,1,0);
                        }
                        float32x4_t a0,a1,a2,a3;
                        if (zeroInitHost) { a0=vdupq_n_f32(0.f); a1=a0; a2=a0; a3=a0; }
                        else {
                            a0=vld1q_f32(baseSrc+c+0u); a1=vld1q_f32(baseSrc+c+4u);
                            a2=vld1q_f32(baseSrc+c+8u); a3=vld1q_f32(baseSrc+c+12u);
                        }
                        float16x8_t h0,h1;
#if defined(__aarch64__)
                        ldnp32F16(s0+c,h0,h1);
#else
                        h0=vreinterpretq_f16_u16(vld1q_u16(s0+c));
                        h1=vreinterpretq_f16_u16(vld1q_u16(s0+c+8u));
#endif
                        float32x4_t p0=vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)), w0);
                        float32x4_t p1=vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)),w0);
                        float32x4_t p2=vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)), w0);
                        float32x4_t p3=vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)),w0);
                        asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                        vst1q_f32(dst+c+0u, vaddq_f32(a0,p0)); vst1q_f32(dst+c+4u, vaddq_f32(a1,p1));
                        vst1q_f32(dst+c+8u, vaddq_f32(a2,p2)); vst1q_f32(dst+c+12u,vaddq_f32(a3,p3));
                    }
                } else if (h==2u) {
                    const uint16_t *__restrict__ s0=srcPtr[0], *__restrict__ s1=srcPtr[1];
                    const float32x4_t w0=vdupq_n_f32(hitW[r][0]), w1=vdupq_n_f32(hitW[r][1]);
                    for (u32 c=0;c<2048u;c+=16u) {
                        if (c+64u<2048u) {
                            __builtin_prefetch(s0+c+64u,0,0); __builtin_prefetch(s1+c+64u,0,0);
                            if (!zeroInitHost) __builtin_prefetch(baseSrc+c+64u,0,0);
                            __builtin_prefetch(dst+c+128u,1,0);
                        }
                        float32x4_t a0,a1,a2,a3;
                        if (zeroInitHost) { a0=vdupq_n_f32(0.f); a1=a0; a2=a0; a3=a0; }
                        else {
                            a0=vld1q_f32(baseSrc+c+0u); a1=vld1q_f32(baseSrc+c+4u);
                            a2=vld1q_f32(baseSrc+c+8u); a3=vld1q_f32(baseSrc+c+12u);
                        }
                        {
                            float16x8_t hh0,hh1;
#if defined(__aarch64__)
                            ldnp32F16(s0+c,hh0,hh1);
#else
                            hh0=vreinterpretq_f16_u16(vld1q_u16(s0+c));
                            hh1=vreinterpretq_f16_u16(vld1q_u16(s0+c+8u));
#endif
                            float32x4_t p0=vmulq_f32(vcvt_f32_f16(vget_low_f16(hh0)), w0);
                            float32x4_t p1=vmulq_f32(vcvt_f32_f16(vget_high_f16(hh0)),w0);
                            float32x4_t p2=vmulq_f32(vcvt_f32_f16(vget_low_f16(hh1)), w0);
                            float32x4_t p3=vmulq_f32(vcvt_f32_f16(vget_high_f16(hh1)),w0);
                            asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                            a0=vaddq_f32(a0,p0); a1=vaddq_f32(a1,p1); a2=vaddq_f32(a2,p2); a3=vaddq_f32(a3,p3);
                        }
                        {
                            float16x8_t hh0,hh1;
#if defined(__aarch64__)
                            ldnp32F16(s1+c,hh0,hh1);
#else
                            hh0=vreinterpretq_f16_u16(vld1q_u16(s1+c));
                            hh1=vreinterpretq_f16_u16(vld1q_u16(s1+c+8u));
#endif
                            float32x4_t p0=vmulq_f32(vcvt_f32_f16(vget_low_f16(hh0)), w1);
                            float32x4_t p1=vmulq_f32(vcvt_f32_f16(vget_high_f16(hh0)),w1);
                            float32x4_t p2=vmulq_f32(vcvt_f32_f16(vget_low_f16(hh1)), w1);
                            float32x4_t p3=vmulq_f32(vcvt_f32_f16(vget_high_f16(hh1)),w1);
                            asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                            a0=vaddq_f32(a0,p0); a1=vaddq_f32(a1,p1); a2=vaddq_f32(a2,p2); a3=vaddq_f32(a3,p3);
                        }
                        vst1q_f32(dst+c+0u, a0); vst1q_f32(dst+c+4u, a1);
                        vst1q_f32(dst+c+8u, a2); vst1q_f32(dst+c+12u,a3);
                    }
                } else {
                    float32x4_t vW[8];
                    for (u32 k=0;k<h;++k) vW[k]=vdupq_n_f32(hitW[r][k]);
                    for (u32 c=0;c<2048u;c+=16u) {
                        float32x4_t a0,a1,a2,a3;
                        if (zeroInitHost) {
                            a0=vdupq_n_f32(0.f); a1=a0; a2=a0; a3=a0;
                        } else {
                            a0=vld1q_f32(baseSrc+c+0u);  a1=vld1q_f32(baseSrc+c+4u);
                            a2=vld1q_f32(baseSrc+c+8u);  a3=vld1q_f32(baseSrc+c+12u);
                        }
                        for (u32 k=0;k<h;++k) {
                            const uint16_t *sk=srcPtr[k]+c;
                            if (c+64u<2048u) __builtin_prefetch(sk+64u,0,0);
                            const float16x8_t h0=vreinterpretq_f16_u16(vld1q_u16(sk));
                            const float16x8_t h1=vreinterpretq_f16_u16(vld1q_u16(sk+8u));
                            const float32x4_t wk=vW[k];
                            float32x4_t p0=vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)), wk);
                            float32x4_t p1=vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)),wk);
                            float32x4_t p2=vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)), wk);
                            float32x4_t p3=vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)),wk);
                            asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                            a0=vaddq_f32(a0,p0); a1=vaddq_f32(a1,p1);
                            a2=vaddq_f32(a2,p2); a3=vaddq_f32(a3,p3);
                        }
                        vst1q_f32(dst+c+0u, a0); vst1q_f32(dst+c+4u, a1);
                        vst1q_f32(dst+c+8u, a2); vst1q_f32(dst+c+12u,a3);
                    }
                }
#else
                for (u32 c=0;c<2048u;++c) {
                    float acc=zeroInitHost ? 0.f : baseSrc[c];
                    for (u32 k=0;k<h;++k) {
                        volatile float prod=halfToFloat(srcPtr[k][c])*hitW[r][k];
                        acc+=prod;
                    }
                    dst[c]=acc;
                }
#endif
            }
        }
    });
}

// One table per logical window. Rows in a merged table are relative to the
// start of work_gm, never to a bank in a different allocation.
struct RoutedRing {
    std::vector<GpuFoldEntry> table[16];
    u32 count=0;

    void reset(const std::vector<Wave> &waves,u32 tokens,bool enabled,bool unified) {
        count=0;
        if (!enabled || waves.size()!=1u || (unified ? tokens<=4096u || tokens>8192u : tokens!=4096u)) return;
        const auto &cuts=waves.front().windows;
        const u32 n=u32(cuts.size());
        if (unified ? n!=16u : (n!=8u && n!=9u)) return;
        for (u32 i=0;i<n;++i) {
            if (cuts[i].ordinal!=i || !cuts[i].padded || cuts[i].padded>4096u) return;
        }
        for (u32 i=0;i<n;++i) table[i].resize(size_t(tokens)*8u);
        count=n;
    }
    // Exact4K: 8 slots per arena, with the partial ninth window in retired
    // A4. Never borrow DF2 taps in this mode, including the final KV4 pass.
    // LM2: only arena 1 owns taps. Slots 6/7 retire before publishing 14/15.
    u32 offset(u32 i) const {
        require(i<count);
        if (i<6u) return 128u+16u*i;
        if (i<8u || i>=14u) return 296u+16u*(i&1u);
        if (count!=16u || i==13u) return 232u;
        return 352u+16u*(i-8u);
    }
    u32 selector(u32 i) const {
        const u32 off=offset(i);
        if (off==232u) return 0x464e3400u;
        if (off>=352u) return 0x464e3203u+(off-352u)/32u;
        return off<224u ? 0x464e3200u+(off-128u)/32u : 0u;
    }
    static void sync(Cpu12 &cpu,uint8_t *arena,u32 off,size_t bytes) {
        require(size_t(off)*MiB+bytes<=pf70_work_gm.n && bytes%512u==0u);
        cpu.parallelForTop(8u,1u,8u,[&](u32 lo,u32 hi) {
            civacNoBar(arena,size_t(off)*MiB+lo*(bytes/8u),(hi-lo)*(bytes/8u));
            civacBarrier();
        });
    }
    void acquire(Cpu12 &cpu,uint8_t *arena,const Cut &cut) const {
        sync(cpu,arena,offset(cut.ordinal),size_t(cut.padded)*4096u);
    }
    // Merge in place only after all source windows have completed. The
    // accumulator stays FP32; never reorder hits or contract mul and add.
    GpuFoldEntry *merge(Cpu12 &cpu,const std::vector<Cut> &cuts,u32 first,u32 end,u32 lo,u32 hi) {
        require(first<end && end<=count && lo<hi && size_t(hi)*8u<=table[end-1u].size());
        auto *dst=table[end-1u].data();
        u32 base[16];
        for (u32 i=first;i<end;++i) base[i]=offset(i)*256u;
        cpu.parallelForTop(hi-lo,128u,8u,[&](u32 a,u32 b) {
            for (u32 m=lo+a;m<lo+b;++m) {
                GpuFoldEntry tmp[8];
                u32 n=0;
                for (u32 i=first;i<end;++i) {
                    const auto *src=table[i].data()+size_t(m)*8u;
                    for (u32 k=0;k<8u && src[k].rowIdx!=invalid;++k) {
                        require(n<8u && src[k].rowIdx<cuts[i].padded);
                        tmp[n++]={base[i]+src[k].rowIdx,src[k].weight};
                    }
                }
                auto *row=dst+size_t(m)*8u;
                std::copy_n(tmp,n,row);
                if (n<8u) row[n].rowIdx=invalid;
            }
        });
        return dst+size_t(lo)*8u;
    }
    void fold(Cpu12 &cpu,uint8_t *arena,uint8_t *shared,const std::vector<Cut> &cuts,
              float *block,u32 first,u32 end,u32 lo,u32 hi,u32 chunkBase=0u) {
        const auto *entries=merge(cpu,cuts,first,end,lo,hi);
        foldWindowToHost(cpu,shared,0,0,entries,hi-lo,block+size_t(lo)*2048u,
                         first==0u,false,0u,reinterpret_cast<const uint16_t*>(arena),lo-chunkBase);
    }
};

// Multi-chunk 0-ULP cached-host window fold across [0, splitTok) (sharedArena0) and [splitTok, validTokens) (sharedArena1).
inline void foldWindowToHostMulti(Cpu12 &cpu,uint8_t *routedArena,u32 par,u32 cutReal,
                                  const GpuFoldEntry *__restrict__ foldTbl,
                                  u32 validTokens,u32 splitTok,
                                  uint8_t *sharedArena0,uint8_t *sharedArena1,
                                  float *__restrict__ hostBlock,
                                  bool initFromSharedDma,bool zeroInitHost=false,u32 cutPadded=0u) {
    require(routedArena && foldTbl && sharedArena0 && sharedArena1 && hostBlock &&
            splitTok && splitTok<=4096u && validTokens>splitTok && validTokens-splitTok<=4096u &&
            !(initFromSharedDma && zeroInitHost));
    const u32 parity=par & 1u;
    const size_t outByteOff=(248ULL+48ULL+16ULL*u64(parity))*MiB;
    const uint16_t *__restrict__ outH=reinterpret_cast<const uint16_t*>(routedArena+outByteOff);
    const float *__restrict__ sharedDma0=reinterpret_cast<const float*>(sharedArena0+248ULL*MiB);
    const float *__restrict__ sharedDma1=reinterpret_cast<const float*>(sharedArena1+248ULL*MiB);
    // Exact padded row bound when caller passes cut.padded; fallback to tight upper bound otherwise.
    const u32 boundRow=(cutPadded>0u && cutPadded<=4096u) ? cutPadded
        : ((cutReal>0u && cutReal<=4096u) ? std::min<u32>(4096u,cutReal+std::min<u32>(cutReal,256u)*15u) : 0u);
    if (boundRow>0u || initFromSharedDma) {
        // Wave-8: single sequential 8-core bulk invalidate of Output[par][0..boundRow) + SharedBlock0/1 (8 dsb sy vs 486!)
        const size_t outBytes=size_t(boundRow)*4096ULL;
        const size_t outSlice=((outBytes/8ULL)+63ULL)&~size_t(63);
        const size_t sh0Bytes=initFromSharedDma ? size_t(splitTok)*8192ULL : 0ULL;
        const size_t sh0Slice=((sh0Bytes/8ULL)+63ULL)&~size_t(63);
        const size_t sh1Bytes=initFromSharedDma ? size_t(validTokens-splitTok)*8192ULL : 0ULL;
        const size_t sh1Slice=((sh1Bytes/8ULL)+63ULL)&~size_t(63);
        cpu.parallelForTop(8u,1u,8u,[&](u32 tLo,u32 tHi) {
            for (u32 t=tLo;t<tHi;++t) {
                if (outBytes) {
                    const size_t lo=size_t(t)*outSlice;
                    if (lo<outBytes) civacNoBar(routedArena,outByteOff+lo,std::min(outSlice,outBytes-lo));
                }
                if (sh0Bytes) {
                    const size_t lo=size_t(t)*sh0Slice;
                    if (lo<sh0Bytes) civacNoBar(sharedArena0,248ULL*MiB+lo,std::min(sh0Slice,sh0Bytes-lo));
                }
                if (sh1Bytes) {
                    const size_t lo=size_t(t)*sh1Slice;
                    if (lo<sh1Bytes) civacNoBar(sharedArena1,248ULL*MiB+lo,std::min(sh1Slice,sh1Bytes-lo));
                }
            }
            civacBarrier();
        });
    }
    const u32 nChunks=(validTokens+15u)/16u;

    cpu.parallelForTop(nChunks,1u,8u,[&](u32 cLo,u32 cHi) {
        u32 hitRow[16][8];
        float hitW[16][8];
        u32 hitN[16];
        for (u32 ch=cLo;ch<cHi;++ch) {
            const u32 m0=ch*16u;
            const u32 mCnt=(validTokens-m0)<16u ? (validTokens-m0) : 16u;
            bool needBar=false;
            for (u32 r=0;r<mCnt;++r) {
                const GpuFoldEntry *te=foldTbl+size_t(m0+r)*8ULL;
                u32 h=0;
                for (;h<8u;++h) {
                    const u32 rIdx=te[h].rowIdx;
                    if (rIdx==invalid) break;
                    require(rIdx<4096u);
                    hitRow[r][h]=rIdx;
                    hitW[r][h]=te[h].weight;
                    if (rIdx>=boundRow) {
                        civacNoBar(const_cast<uint16_t*>(outH),size_t(rIdx)*4096ULL,4096ULL);
                        needBar=true;
                    }
                }
                hitN[r]=h;
            }
            if (needBar) civacBarrier();

            for (u32 r=0;r<mCnt;++r) {
                const u32 m=m0+r;
                const u32 h=hitN[r];
                float *__restrict__ dst=hostBlock+size_t(m)*2048ULL;
                const float *__restrict__ shRow=(m<splitTok)
                    ? (sharedDma0+size_t(m)*2048ULL)
                    : (sharedDma1+size_t(m-splitTok)*2048ULL);
                if (!h) {
                    if (initFromSharedDma) std::memcpy(dst,shRow,8192ULL);
                    else if (zeroInitHost) std::memset(dst,0,8192ULL);
                    continue;
                }
                const float *__restrict__ baseSrc=initFromSharedDma ? shRow : dst;
                const uint16_t *srcPtr[8];
                for (u32 k=0;k<h;++k) srcPtr[k]=outH+size_t(hitRow[r][k])*2048ULL;
#if PF70_HAS_NEON
                if (h==1u) {
                    const uint16_t *__restrict__ s0=srcPtr[0];
                    const float32x4_t w0=vdupq_n_f32(hitW[r][0]);
                    for (u32 c=0;c<2048u;c+=16u) {
                        if (c+64u<2048u) {
                            __builtin_prefetch(s0+c+64u,0,0);
                            if (!zeroInitHost) __builtin_prefetch(baseSrc+c+64u,0,0);
                            __builtin_prefetch(dst+c+128u,1,0);
                        }
                        float32x4_t a0,a1,a2,a3;
                        if (zeroInitHost) { a0=vdupq_n_f32(0.f); a1=a0; a2=a0; a3=a0; }
                        else {
                            a0=vld1q_f32(baseSrc+c+0u); a1=vld1q_f32(baseSrc+c+4u);
                            a2=vld1q_f32(baseSrc+c+8u); a3=vld1q_f32(baseSrc+c+12u);
                        }
                        float16x8_t h0,h1;
#if defined(__aarch64__)
                        ldnp32F16(s0+c,h0,h1);
#else
                        h0=vreinterpretq_f16_u16(vld1q_u16(s0+c));
                        h1=vreinterpretq_f16_u16(vld1q_u16(s0+c+8u));
#endif
                        float32x4_t p0=vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)), w0);
                        float32x4_t p1=vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)),w0);
                        float32x4_t p2=vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)), w0);
                        float32x4_t p3=vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)),w0);
                        asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                        vst1q_f32(dst+c+0u, vaddq_f32(a0,p0)); vst1q_f32(dst+c+4u, vaddq_f32(a1,p1));
                        vst1q_f32(dst+c+8u, vaddq_f32(a2,p2)); vst1q_f32(dst+c+12u,vaddq_f32(a3,p3));
                    }
                } else if (h==2u) {
                    const uint16_t *__restrict__ s0=srcPtr[0], *__restrict__ s1=srcPtr[1];
                    const float32x4_t w0=vdupq_n_f32(hitW[r][0]), w1=vdupq_n_f32(hitW[r][1]);
                    for (u32 c=0;c<2048u;c+=16u) {
                        if (c+64u<2048u) {
                            __builtin_prefetch(s0+c+64u,0,0); __builtin_prefetch(s1+c+64u,0,0);
                            if (!zeroInitHost) __builtin_prefetch(baseSrc+c+64u,0,0);
                            __builtin_prefetch(dst+c+128u,1,0);
                        }
                        float32x4_t a0,a1,a2,a3;
                        if (zeroInitHost) { a0=vdupq_n_f32(0.f); a1=a0; a2=a0; a3=a0; }
                        else {
                            a0=vld1q_f32(baseSrc+c+0u); a1=vld1q_f32(baseSrc+c+4u);
                            a2=vld1q_f32(baseSrc+c+8u); a3=vld1q_f32(baseSrc+c+12u);
                        }
                        {
                            float16x8_t hh0,hh1;
#if defined(__aarch64__)
                            ldnp32F16(s0+c,hh0,hh1);
#else
                            hh0=vreinterpretq_f16_u16(vld1q_u16(s0+c));
                            hh1=vreinterpretq_f16_u16(vld1q_u16(s0+c+8u));
#endif
                            float32x4_t p0=vmulq_f32(vcvt_f32_f16(vget_low_f16(hh0)), w0);
                            float32x4_t p1=vmulq_f32(vcvt_f32_f16(vget_high_f16(hh0)),w0);
                            float32x4_t p2=vmulq_f32(vcvt_f32_f16(vget_low_f16(hh1)), w0);
                            float32x4_t p3=vmulq_f32(vcvt_f32_f16(vget_high_f16(hh1)),w0);
                            asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                            a0=vaddq_f32(a0,p0); a1=vaddq_f32(a1,p1); a2=vaddq_f32(a2,p2); a3=vaddq_f32(a3,p3);
                        }
                        {
                            float16x8_t hh0,hh1;
#if defined(__aarch64__)
                            ldnp32F16(s1+c,hh0,hh1);
#else
                            hh0=vreinterpretq_f16_u16(vld1q_u16(s1+c));
                            hh1=vreinterpretq_f16_u16(vld1q_u16(s1+c+8u));
#endif
                            float32x4_t p0=vmulq_f32(vcvt_f32_f16(vget_low_f16(hh0)), w1);
                            float32x4_t p1=vmulq_f32(vcvt_f32_f16(vget_high_f16(hh0)),w1);
                            float32x4_t p2=vmulq_f32(vcvt_f32_f16(vget_low_f16(hh1)), w1);
                            float32x4_t p3=vmulq_f32(vcvt_f32_f16(vget_high_f16(hh1)),w1);
                            asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                            a0=vaddq_f32(a0,p0); a1=vaddq_f32(a1,p1); a2=vaddq_f32(a2,p2); a3=vaddq_f32(a3,p3);
                        }
                        vst1q_f32(dst+c+0u, a0); vst1q_f32(dst+c+4u, a1);
                        vst1q_f32(dst+c+8u, a2); vst1q_f32(dst+c+12u,a3);
                    }
                } else {
                    float32x4_t vW[8];
                    for (u32 k=0;k<h;++k) vW[k]=vdupq_n_f32(hitW[r][k]);
                    for (u32 c=0;c<2048u;c+=16u) {
                        float32x4_t a0,a1,a2,a3;
                        if (zeroInitHost) {
                            a0=vdupq_n_f32(0.f); a1=a0; a2=a0; a3=a0;
                        } else {
                            a0=vld1q_f32(baseSrc+c+0u);  a1=vld1q_f32(baseSrc+c+4u);
                            a2=vld1q_f32(baseSrc+c+8u);  a3=vld1q_f32(baseSrc+c+12u);
                        }
                        for (u32 k=0;k<h;++k) {
                            const uint16_t *sk=srcPtr[k]+c;
                            if (c+64u<2048u) __builtin_prefetch(sk+64u,0,0);
                            const float16x8_t h0=vreinterpretq_f16_u16(vld1q_u16(sk));
                            const float16x8_t h1=vreinterpretq_f16_u16(vld1q_u16(sk+8u));
                            const float32x4_t wk=vW[k];
                            float32x4_t p0=vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)), wk);
                            float32x4_t p1=vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)),wk);
                            float32x4_t p2=vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)), wk);
                            float32x4_t p3=vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)),wk);
                            asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                            a0=vaddq_f32(a0,p0); a1=vaddq_f32(a1,p1);
                            a2=vaddq_f32(a2,p2); a3=vaddq_f32(a3,p3);
                        }
                        vst1q_f32(dst+c+0u, a0); vst1q_f32(dst+c+4u, a1);
                        vst1q_f32(dst+c+8u, a2); vst1q_f32(dst+c+12u,a3);
                    }
                }
#else
                for (u32 c=0;c<2048u;++c) {
                    float acc=zeroInitHost ? 0.f : baseSrc[c];
                    for (u32 k=0;k<h;++k) {
                        volatile float prod=halfToFloat(srcPtr[k][c])*hitW[r][k];
                        acc+=prod;
                    }
                    dst[c]=acc;
                }
#endif
            }
        }
    });
}

class Fold {
    u32 next=0,consumed=0;
public:
    void add(Cpu12 &cpu,const Csr &csr,const Cut &cut,const Window *records,const uint16_t *output,float *block) {
        require(cut.ordinal==next && records && block && output && cut.padded<=4096 &&
                cut.fragments.size()==cut.csrFirst.size());
        u32 cursor=consumed,rows=0;
        for (u32 i=0;i<cut.fragments.size();++i) {
            const auto &f=cut.fragments[i];
            require(f.first==rows && f.valid && f.valid<=f.padded && f.padded<=cut.padded-rows &&
                    cut.csrFirst[i]==cursor && fits(cursor,f.valid,csr.rows.size()));
            for (u32 j=0;j<f.padded;++j) {
                const auto &rec=records[rows++]; require(rec.slot==f.slot);
                if (j>=f.valid) { require(rec.token==invalid); continue; }
                const auto &a=csr.rows[cursor++];
                require(rec.token==a.token && rec.weight==a.weight);
            }
        }
        require(rows==cut.padded && cursor-consumed==cut.real);
        cpu.run(csr.numTokens,[&](u32 lo,u32 hi) {
            for (u32 r=0;r<cut.padded;++r) {
                u32 t=records[r].token;
                if (lo<=t && t<hi) weightedAdd(block+t*2048,output+r*2048,records[r].weight);
            }
        });
        ++next; consumed=cursor;
    }
    bool complete(const Csr &csr) const { return consumed==csr.rows.size(); }
};

// Logical history is independent of parity, watchdog cuts and slot I/O.
class W24ExactLayer {
    u32 C;
    PlannerLayer p{};
    bool pinned(u32 s) const { return p.pins[s/32]&(1u<<(s%32)); }
    void pin(u32 s) { p.pins[s/32]|=1u<<(s%32); }
    u32 victim() const {
        u32 pick=C;
        for (u32 s=0;s<C;++s) if (!pinned(s)) {
            if (p.slot[s]<0) return s;
            if (pick==C || p.scores[p.slot[s]]<p.scores[p.slot[pick]] ||
                (p.scores[p.slot[s]]==p.scores[p.slot[pick]] && p.ages[s]<p.ages[pick])) pick=s;
        }
        require(pick<C); return pick;
    }
public:
    explicit W24ExactLayer(u32 capacitySlots,bool w3Offload=false):C(capacitySlots) {
        require(capacityFor(Board::W24,C,w3Offload)); std::fill_n(p.inverse,256,-1); std::fill_n(p.slot,224,-1);
        for (u32 s=0;s<C;++s) p.slot[s]=p.inverse[s]=int32_t(s);
    }
    const PlannerLayer &snapshot() const { return p; }
    void observe(u32 pos,const Top8 &r,bool kv4Mode=false) {
        const u32 maxPos = kv4Mode ? 262136u : (maxCtx - 8u);
        check(r,false); require(pos==p.strataPasses && pos<maxPos && !p.pending && !p.inflight && !p.quarantined);
        if (!(pos%8)) std::fill_n(p.pins,7,0u);
        ++p.epoch;
        for (u32 k=0;k<8;++k) {
            if (r.weight[k]<=0.f) continue;
            u32 e=r.id[k]; int32_t s=p.inverse[e];
            if (s>=0) { p.ages[s]=p.epoch; pin(u32(s)); }
            p.scores[e]+=std::floor(r.weight[k]*65536.f+0.5f)/65536.f;
        }
        if (!(++p.strataPasses%4)) for (auto &v:p.scores) v*=0.70f;
        for (u32 k=0;k<8;++k) {
            if (r.weight[k]<=0.f) continue;
            u32 e=r.id[k];
            if (p.inverse[e]<0) {
                u32 s=victim(); int32_t old=p.slot[s]; if (old>=0) p.inverse[old]=-1;
                p.slot[s]=int32_t(e); p.inverse[e]=int32_t(s); ++p.slotGen[s]; ++p.generation; pin(s);
            }
        }
        ++p.epoch;
        for (u32 k=0;k<8;++k) {
            if (r.weight[k]<=0.f) continue;
            p.ages[p.inverse[r.id[k]]]=p.epoch;
        }
    }
    void syncPhysicalSlots(const Slots &actual) {
        require(actual.size() == C);
        invert(actual);
        std::fill_n(p.inverse, 256, -1);
        std::fill_n(p.slot, 224, -1);
        std::fill_n(p.pins, 7, 0u);
        for (u32 s = 0; s < C; ++s) {
            p.slot[s] = actual[s];
            p.inverse[u32(actual[s])] = int32_t(s);
        }
    }
    void rebaseForDecodeWindow(u32 decodePos) {
        require(decodePos <= maxCtx - 8u);
        if (p.strataPasses == decodePos && p.epoch == 2u * decodePos) return;
        p.strataPasses = decodePos;
        p.epoch = 2u * decodePos;
        u64 gen = 0;
        for (u32 s = 0; s < C; ++s) {
            if (p.ages[s] > p.epoch) p.ages[s] = p.epoch;
            if (p.slotGen[s] > decodePos) p.slotGen[s] = decodePos;
            gen += p.slotGen[s];
        }
        p.generation = gen;
        for (auto &v : p.scores) if (v > float(decodePos)) v = float(decodePos);
    }
    std::vector<Reload> reconcile(const Slots &actual) const {
        require(actual.size()==C); invert(actual); std::vector<Reload> jobs;
        for (u32 s=0;s<C;++s) if (actual[s]!=p.slot[s]) jobs.push_back({s,u32(p.slot[s])});
        return jobs;
    }
};
using PdW24PlannerSeal=W24PlannerSnapshot;
struct ConfirmedBank {
    Slots slots;
    bool hashesVerified=false,drained=false,poisoned=false;
    u64 inflightSeq=0;
    u32 pending=0,quarantined=0;
};
inline PdW24PlannerSeal seal(const std::vector<W24ExactLayer> &logical,const std::vector<ConfirmedBank> &physical,
                             u32 C,u32 pos,const Digest &policy,bool w3Offload=false) {
    require(logical.size()==40 && physical.size()==40 && pos<=maxCtx-8);
    PdW24PlannerSeal out{}; out.policy=policy;
    for (u32 l=0;l<40;++l) {
        const auto &b=physical[l];
        require(b.slots.size()==C && b.hashesVerified && b.drained && !b.poisoned && !b.inflightSeq &&
                !b.pending && !b.quarantined && logical[l].reconcile(b.slots).empty());
        out.layer[l]=logical[l].snapshot();
    }
    require(validPlanner(out,policy,C,pos,w3Offload)); return out;
}
