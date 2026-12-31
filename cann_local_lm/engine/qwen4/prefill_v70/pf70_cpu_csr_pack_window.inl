// Private modular unit included by pf70_cpu_csr_pack.h — do not include directly.

constexpr u32 nz(u32 token,u32 k) {
    return ((k/512)*32+token/128)*65536+((k%512)/32*128+token%128)*32+k%32;
}
// Deterministic per-token lookup entry for atomic-free Maleoon 916 GPU fold.
// Stored in PF70_META[Unused] (7344 KiB + par*256 KiB): 4096 * 8 * 8 B = 256 KiB.
struct GpuFoldEntry { u32 rowIdx; float weight; };
static_assert(sizeof(GpuFoldEntry)==8);

inline void initGpuFoldTable(GpuFoldEntry *__restrict__ dst,u32 validTokens) noexcept {
#if PF70_HAS_NEON
    const uint32x4_t vInit={invalid,0u,invalid,0u};
    uint32_t *p=reinterpret_cast<uint32_t*>(dst);
    const u32 totalVec=validTokens*4u;
    for (u32 i=0;i<totalVec;++i) vst1q_u32(p+i*4u,vInit);
#else
    for (u32 t=0;t<validTokens;++t)
        for (u32 k=0;k<8;++k) dst[t*8+k]={invalid,0.f};
#endif
}

inline void buildGpuFoldTableScratch(const Window *__restrict__ records,u32 paddedRows,u32 validTokens,
                                     GpuFoldEntry *__restrict__ dst,u32 *__restrict__ counts) {
    require(records && dst && counts && paddedRows<=4096 && validTokens && validTokens<=4096);
    std::memset(counts,0,size_t(validTokens)*sizeof(u32));
    initGpuFoldTable(dst,validTokens);
    // Scan records in exact ascending padded-row order so GPU accumulates
    // every token's hits in the exact same deterministic order as Fold::add.
    for (u32 r=0;r<paddedRows;++r) {
        u32 t=records[r].token;
        if (t==invalid) continue;
        require(t<validTokens);
        u32 slot=counts[t]++;
        require(slot<8);
        dst[t*8+slot]={r,records[r].weight};
    }
}

inline void buildGpuFoldTable(const Window *records,u32 paddedRows,u32 validTokens,GpuFoldEntry *dst) {
    u32 counts[4096];
    buildGpuFoldTableScratch(records,paddedRows,validTokens,dst,counts);
}

// Parallel 4-Prime-Core DMA-BUF acquire for CSR inputs (A2 + S2 + Router logits + optional Shared block).
// Cuts single-threaded 12 MiB syncWork (~1.8 ms) to ~0.45 ms without 8-core DSU snoop contention!
inline void syncCsrInputsParallel(Cpu12 &cpu,uint8_t *workArena,u32 valid,u32 padded,bool syncSharedBlock=false) {
    require(workArena && valid && valid<=4096 && padded<=4096 && (padded&127u)==0u);
    struct Slice { size_t off; size_t len; };
    Slice tasks[20];
    u32 nTasks=0;
    const size_t a2Bytes=size_t(padded>>7)*65536ULL;
    const size_t a2Half=(a2Bytes/2u) & ~size_t(63);
    for (u32 ks=0;ks<4u;++ks) {
        const size_t base=224ULL*MiB+size_t(ks)*2ULL*MiB;
        if (a2Half) {
            tasks[nTasks++]={base,a2Half};
            tasks[nTasks++]={base+a2Half,a2Bytes-a2Half};
        } else if (a2Bytes) {
            tasks[nTasks++]={base,a2Bytes};
        }
    }
    const size_t rtrTotal=size_t(valid)*1024ULL;
    const size_t rtrChunk=(rtrTotal+3u)/4u;
    for (u32 i=0;i<4u;++i) {
        const size_t lo=size_t(i)*rtrChunk;
        if (lo<rtrTotal) tasks[nTasks++]={344ULL*MiB+1152ULL*KiB+lo,std::min(rtrChunk,rtrTotal-lo)};
    }
    tasks[nTasks++]={344ULL*MiB+16ULL*KiB,size_t(padded)*4ULL};
    tasks[nTasks++]={344ULL*MiB+5248ULL*KiB,size_t(padded)*4ULL};
    if (syncSharedBlock) {
        const size_t sbTotal=size_t(valid)*8192ULL;
        const size_t sbChunk=(sbTotal+3u)/4u;
        for (u32 i=0;i<4u;++i) {
            const size_t lo=size_t(i)*sbChunk;
            if (lo<sbTotal) tasks[nTasks++]={248ULL*MiB+lo,std::min(sbChunk,sbTotal-lo)};
        }
    }
    cpu.parallelForTop(nTasks,1u,6u,[&](u32 tLo,u32 tHi) {
        for (u32 t=tLo;t<tHi;++t) civacNoBar(workArena,tasks[t].off,tasks[t].len);
        civacBarrier();
    });
}

// Parallel 4-Prime-Core DMA-BUF publish for a packed CSR window (packOff + recOff + fragOff + optional foldTblOff).
inline void syncCsrWindowParallel(Cpu12 &cpu,uint8_t *workArena,u32 par,u32 padded,u32 nFrag,u32 validTokens=0) {
    require(workArena && par<2u && padded<=4096);
    struct Slice { size_t off; size_t len; };
    Slice tasks[8];
    u32 nTasks=0;
    const size_t packOff=248ULL*MiB+(32ULL+8ULL*par)*MiB;
    const size_t packTotal=size_t(padded)*2048ULL;
    const size_t packChunk=(packTotal+3u)/4u;
    for (u32 i=0;i<4u;++i) {
        const size_t lo=size_t(i)*packChunk;
        if (lo<packTotal) tasks[nTasks++]={packOff+lo,std::min(packChunk,packTotal-lo)};
    }
    tasks[nTasks++]={344ULL*MiB+(5776ULL+64ULL*par)*KiB,size_t(padded)*sizeof(phase::Window)};
    if (nFrag) tasks[nTasks++]={344ULL*MiB+(5920ULL+64ULL*par)*KiB,(size_t(nFrag)*sizeof(phase::Fragment)+63u)&~size_t(63)};
    if (validTokens) tasks[nTasks++]={344ULL*MiB+(7344ULL+256ULL*par)*KiB,size_t(validTokens)*8ULL*sizeof(GpuFoldEntry)};
    cpu.parallelForTop(nTasks,1u,6u,[&](u32 tLo,u32 tHi) {
        for (u32 t=tLo;t<tHi;++t) civacNoBar(workArena,tasks[t].off,tasks[t].len);
        civacBarrier();
    });
}

#if PF70_HAS_NEON && defined(__aarch64__)
inline void stnp32S8(void *dst,int8x16_t a,int8x16_t b) noexcept {
    asm volatile("stnp %q0, %q1, [%2]" :: "w"(a), "w"(b), "r"(dst) : "memory");
}
inline void ldnp32F16(const uint16_t *src,float16x8_t &h0,float16x8_t &h1) noexcept {
    uint16x8_t u0,u1;
    asm volatile("ldnp %q0, %q1, [%2]" : "=w"(u0), "=w"(u1) : "r"(src));
    h0=vreinterpretq_f16_u16(u0);
    h1=vreinterpretq_f16_u16(u1);
}
#endif
struct Packed { int8_t *a; Window *records; Fragment *fragments; };
inline void pack(Cpu12 &cpu,const Csr &csr,const Cut &cut,const int8_t *__restrict__ src,
                 const float *__restrict__ sc,Packed out,
                 GpuFoldEntry *__restrict__ foldDst=nullptr,u32 validTokens=0,u32 *__restrict__ foldCounts=nullptr,
                 bool doCacheSync=false,bool syncFoldDst=true) {
    require(src && sc && out.a && out.records && out.fragments && cut.padded<=4096 &&
            cut.fragments.size()==cut.csrFirst.size());
    u32 rows=0,real=0; bool slots[256]{};
    const u32 nFrag=u32(cut.fragments.size());
    const u32 maxTok=csr.numTokens;
    if (foldDst) require(validTokens && validTokens<=4096);
    // Validate fragments + collect exact 64-row tile list (zero heap alloc, zero single-threaded foldDst pass!).
    struct TileDesc { u32 fi; u32 tile; u32 height; };
    TileDesc tiles[256];
    u32 nTiles=0;
    for (u32 i=0;i<nFrag;++i) {
        const auto &f=cut.fragments[i]; u32 index=cut.csrFirst[i];
        require(f.first==rows && f.valid && f.valid<=4096 && f.slot<256 && !slots[f.slot] &&
                f.padded==((f.valid+15)&~15u) && fits(index,f.valid,csr.rows.size()));
        u32 e=csr.rows[index].expert;
        require(e<256 && index>=csr.offset[e] && (index-csr.offset[e])%64==0 &&
                index+f.valid<=csr.offset[e+1] && (index+f.valid==csr.offset[e+1] || !(f.valid%64)) &&
                index==cut.csrFirst.front()+real);
        slots[f.slot]=true;
        for (u32 tile=0;tile<f.padded;tile+=64u) {
            require(nTiles<256u);
            tiles[nTiles++]={i,tile,std::min(64u,f.padded-tile)};
        }
        rows+=f.padded; real+=f.valid;
    }
    require(rows==cut.padded && real==cut.real);
    std::copy(cut.fragments.begin(),cut.fragments.end(),out.fragments);

    // Parallelize BOTH GpuFoldEntry table (init + deterministic ascending build + L1D-hot civac) AND
    // tile-blocked sequential-write NEON packing in ONE single parallelForTop fork-join across 8 Big Cores!
    // Use 4 fold bands (<=1024 tokens = 64 KiB each) for 4x parallel init+civac with minimal csrRows scan!
    const u32 nFoldBands=foldDst ? (validTokens>=256u ? 4u : 1u) : 0u;
    const u32 foldBandTok=nFoldBands ? ((validTokens+nFoldBands-1u)/nFoldBands) : 0u;
    const u32 totalWork=nFoldBands+nTiles;
    const Assignment *__restrict__ csrRows=csr.rows.data();
    const Fragment *__restrict__ frags=cut.fragments.data();
    const u32 *__restrict__ csrFirsts=cut.csrFirst.data();

    cpu.parallelForTop(totalWork,1u,8u,[&](u32 wLo,u32 wHi) {
#if PF70_HAS_NEON
        const int8x16_t vZero=vdupq_n_s8(0);
#endif
        const int8_t *tokBase[64];
        u32 bandCnt[1024];
        for (u32 wi=wLo;wi<wHi;++wi) {
            if (wi<nFoldBands) {
                const u32 tokLo=wi*foldBandTok;
                if (tokLo>=validTokens) continue;
                const u32 tokHi=std::min(validTokens,tokLo+foldBandTok);
                const u32 tokSpan=tokHi-tokLo;
                u32 *__restrict__ cPtr=foldCounts ? (foldCounts+tokLo) : bandCnt;
                std::memset(cPtr,0,size_t(tokSpan)*sizeof(u32));
                initGpuFoldTable(foldDst+size_t(tokLo)*8ULL,tokSpan);
                // Exact ascending padded-row order filtered to [tokLo, tokHi) -> 100% bit-exact & L1D-hot!
                for (u32 fi=0;fi<nFrag;++fi) {
                    const u32 rBase=frags[fi].first;
                    const u32 fValid=frags[fi].valid;
                    const Assignment *__restrict__ ar=csrRows+csrFirsts[fi];
                    for (u32 j=0;j<fValid;++j) {
                        const u32 t=ar[j].token;
                        if (wi==0u) require(t<validTokens);
                        const u32 rel=t-tokLo;
                        if (rel<tokSpan) {
                            const u32 slot=cPtr[rel]++;
                            require(slot<8u);
                            foldDst[size_t(t)*8ULL+slot]={rBase+j,ar[j].weight};
                        }
                    }
                }
                if (doCacheSync && syncFoldDst)
                    civacNoBar(foldDst,size_t(tokLo)*8ULL*sizeof(GpuFoldEntry),size_t(tokSpan)*8ULL*sizeof(GpuFoldEntry));
                continue;
            }
            const TileDesc td=tiles[wi-nFoldBands];
            const auto &f=frags[td.fi];
            const u32 baseRow=f.first+td.tile;
            const u32 h=td.height;
            const u32 csrBase=csrFirsts[td.fi]+td.tile;
            u32 live=0;
            for (u32 jj=0;jj<h;++jj) {
                const u32 j=td.tile+jj;
                if (j>=f.valid) {
                    out.records[baseRow+jj]={invalid,f.slot,0,0};
                    tokBase[jj]=nullptr;
                } else {
                    const auto &a=csrRows[csrBase+jj];
                    require(a.token<maxTok && sc[a.token]>0 && std::isfinite(sc[a.token]));
                    out.records[baseRow+jj]={a.token,f.slot,a.weight,sc[a.token]};
                    tokBase[jj]=src+(a.token>>7)*65536u+(a.token&127u)*32u;
                    live=jj+1u;
                }
            }
            int8_t *__restrict__ dst=out.a+size_t(baseRow)*2048ULL;
            for (u32 ks=0;ks<4u;++ks) {
                const size_t ksOff=size_t(ks)*(32ULL*65536ULL);
                for (u32 kb=0;kb<16u;++kb) {
                    const size_t blkOff=ksOff+size_t(kb)*4096ULL;
                    u32 jj=0;
                    for (;jj+1u<live;jj+=2u) {
                        if (jj+8u<live) __builtin_prefetch(tokBase[jj+8u]+blkOff,0,0);
                        if (jj+9u<live) __builtin_prefetch(tokBase[jj+9u]+blkOff,0,0);
                        const int8_t *s0=tokBase[jj]+blkOff;
                        const int8_t *s1=tokBase[jj+1u]+blkOff;
#if PF70_HAS_NEON
                        int8x16_t a0=vld1q_s8(s0),    a1=vld1q_s8(s0+16);
                        int8x16_t b0=vld1q_s8(s1),    b1=vld1q_s8(s1+16);
#if defined(__aarch64__)
                        stnp32S8(dst,    a0, a1);
                        stnp32S8(dst+32, b0, b1);
#else
                        vst1q_s8(dst,    a0); vst1q_s8(dst+16,a1);
                        vst1q_s8(dst+32, b0); vst1q_s8(dst+48,b1);
#endif
#else
                        std::memcpy(dst,s0,32);
                        std::memcpy(dst+32,s1,32);
#endif
                        dst+=64;
                    }
                    if (jj<live) {
                        const int8_t *s=tokBase[jj]+blkOff;
#if PF70_HAS_NEON
                        vst1q_s8(dst,vld1q_s8(s));
                        vst1q_s8(dst+16,vld1q_s8(s+16));
#else
                        std::memcpy(dst,s,32);
#endif
                        dst+=32;
                    }
                    for (u32 pj=live;pj<h;++pj) {
#if PF70_HAS_NEON
                        vst1q_s8(dst,vZero);
                        vst1q_s8(dst+16,vZero);
#else
                        std::memset(dst,0,32);
#endif
                        dst+=32;
                    }
                }
            }
            if (doCacheSync) {
                civacNoBar(out.a,size_t(baseRow)*2048ULL,size_t(h)*2048ULL);
                civacNoBar(out.records,size_t(baseRow)*sizeof(Window),size_t(h)*sizeof(Window));
            }
        }
        if (doCacheSync) civacBarrier();
    });
    if (doCacheSync && nFrag) {
        civacNoBar(out.fragments,0,(size_t(nFrag)*sizeof(Fragment)+63u)&~size_t(63));
        civacBarrier();
    }
}

// Multi-chunk layer-major CSR packer: gathers A2/S2 across two 4096-capped macro arenas ([0, splitTok) & [splitTok, validTokens))
// into a single <=4096-row NPU window so each layer unpacks its 256 W3_G128 experts ONCE across 8K tokens instead of TWICE!
inline void packMulti(Cpu12 &cpu,const Csr &csr,const Cut &cut,
                      const int8_t *__restrict__ src0,const float *__restrict__ sc0,u32 splitTok,
                      const int8_t *__restrict__ src1,const float *__restrict__ sc1,
                      Packed out,
                      GpuFoldEntry *__restrict__ foldDst,u32 validTokens,u32 *__restrict__ foldCounts=nullptr,
                      bool doCacheSync=false) {
    require(src0 && sc0 && src1 && sc1 && out.a && out.records && out.fragments && cut.padded<=4096 &&
            cut.fragments.size()==cut.csrFirst.size() && splitTok && splitTok<=4096u &&
            validTokens>splitTok && validTokens-splitTok<=4096u && csr.numTokens==validTokens && foldDst);
    u32 rows=0,real=0; bool slots[256]{};
    const u32 nFrag=u32(cut.fragments.size());
    struct TileDesc { u32 fi; u32 tile; u32 height; };
    TileDesc tiles[256];
    u32 nTiles=0;
    for (u32 i=0;i<nFrag;++i) {
        const auto &f=cut.fragments[i]; u32 index=cut.csrFirst[i];
        require(f.first==rows && f.valid && f.valid<=4096 && f.slot<256 && !slots[f.slot] &&
                f.padded==((f.valid+15)&~15u) && fits(index,f.valid,csr.rows.size()));
        u32 e=csr.rows[index].expert;
        require(e<256 && index>=csr.offset[e] && (index-csr.offset[e])%64==0 &&
                index+f.valid<=csr.offset[e+1] && (index+f.valid==csr.offset[e+1] || !(f.valid%64)) &&
                index==cut.csrFirst.front()+real);
        slots[f.slot]=true;
        for (u32 tile=0;tile<f.padded;tile+=64u) {
            require(nTiles<256u);
            tiles[nTiles++]={i,tile,std::min(64u,f.padded-tile)};
        }
        rows+=f.padded; real+=f.valid;
    }
    require(rows==cut.padded && real==cut.real);
    std::copy(cut.fragments.begin(),cut.fragments.end(),out.fragments);

    const u32 nFoldBands=(validTokens+1023u)/1024u;
    const u32 foldBandTok=1024u;
    const u32 totalWork=nFoldBands+nTiles;
    const Assignment *__restrict__ csrRows=csr.rows.data();
    const Fragment *__restrict__ frags=cut.fragments.data();
    const u32 *__restrict__ csrFirsts=cut.csrFirst.data();

    cpu.parallelForTop(totalWork,1u,8u,[&](u32 wLo,u32 wHi) {
#if PF70_HAS_NEON
        const int8x16_t vZero=vdupq_n_s8(0);
#endif
        const int8_t *tokBase[64];
        u32 bandCnt[1024];
        for (u32 wi=wLo;wi<wHi;++wi) {
            if (wi<nFoldBands) {
                const u32 tokLo=wi*foldBandTok;
                if (tokLo>=validTokens) continue;
                const u32 tokHi=std::min(validTokens,tokLo+foldBandTok);
                const u32 tokSpan=tokHi-tokLo;
                u32 *__restrict__ cPtr=foldCounts ? (foldCounts+tokLo) : bandCnt;
                std::memset(cPtr,0,size_t(tokSpan)*sizeof(u32));
                initGpuFoldTable(foldDst+size_t(tokLo)*8ULL,tokSpan);
                for (u32 fi=0;fi<nFrag;++fi) {
                    const u32 rBase=frags[fi].first;
                    const u32 fValid=frags[fi].valid;
                    const Assignment *__restrict__ ar=csrRows+csrFirsts[fi];
                    for (u32 j=0;j<fValid;++j) {
                        const u32 t=ar[j].token;
                        if (wi==0u) require(t<validTokens);
                        const u32 rel=t-tokLo;
                        if (rel<tokSpan) {
                            const u32 slot=cPtr[rel]++;
                            require(slot<8u);
                            foldDst[size_t(t)*8ULL+slot]={rBase+j,ar[j].weight};
                        }
                    }
                }
                continue;
            }
            const TileDesc td=tiles[wi-nFoldBands];
            const auto &f=frags[td.fi];
            const u32 baseRow=f.first+td.tile;
            const u32 h=td.height;
            const u32 csrBase=csrFirsts[td.fi]+td.tile;
            u32 live=0;
            for (u32 jj=0;jj<h;++jj) {
                const u32 j=td.tile+jj;
                if (j>=f.valid) {
                    out.records[baseRow+jj]={invalid,f.slot,0,0};
                    tokBase[jj]=nullptr;
                } else {
                    const auto &a=csrRows[csrBase+jj];
                    require(a.token<validTokens);
                    float tokSc=0.f;
                    if (a.token<splitTok) {
                        tokSc=sc0[a.token];
                        tokBase[jj]=src0+(a.token>>7)*65536u+(a.token&127u)*32u;
                    } else {
                        const u32 lt=a.token-splitTok;
                        tokSc=sc1[lt];
                        tokBase[jj]=src1+(lt>>7)*65536u+(lt&127u)*32u;
                    }
                    require(tokSc>0.f && std::isfinite(tokSc));
                    out.records[baseRow+jj]={a.token,f.slot,a.weight,tokSc};
                    live=jj+1u;
                }
            }
            int8_t *__restrict__ dst=out.a+size_t(baseRow)*2048ULL;
            for (u32 ks=0;ks<4u;++ks) {
                const size_t ksOff=size_t(ks)*(32ULL*65536ULL);
                for (u32 kb=0;kb<16u;++kb) {
                    const size_t blkOff=ksOff+size_t(kb)*4096ULL;
                    u32 jj=0;
                    for (;jj+1u<live;jj+=2u) {
                        if (jj+8u<live) __builtin_prefetch(tokBase[jj+8u]+blkOff,0,0);
                        if (jj+9u<live) __builtin_prefetch(tokBase[jj+9u]+blkOff,0,0);
                        const int8_t *s0=tokBase[jj]+blkOff;
                        const int8_t *s1=tokBase[jj+1u]+blkOff;
#if PF70_HAS_NEON
                        int8x16_t a0=vld1q_s8(s0),    a1=vld1q_s8(s0+16);
                        int8x16_t b0=vld1q_s8(s1),    b1=vld1q_s8(s1+16);
#if defined(__aarch64__)
                        stnp32S8(dst,    a0, a1);
                        stnp32S8(dst+32, b0, b1);
#else
                        vst1q_s8(dst,    a0); vst1q_s8(dst+16,a1);
                        vst1q_s8(dst+32, b0); vst1q_s8(dst+48,b1);
#endif
#else
                        std::memcpy(dst,s0,32);
                        std::memcpy(dst+32,s1,32);
#endif
                        dst+=64;
                    }
                    if (jj<live) {
                        const int8_t *s=tokBase[jj]+blkOff;
#if PF70_HAS_NEON
                        vst1q_s8(dst,vld1q_s8(s));
                        vst1q_s8(dst+16,vld1q_s8(s+16));
#else
                        std::memcpy(dst,s,32);
#endif
                        dst+=32;
                    }
                    for (u32 pj=live;pj<h;++pj) {
#if PF70_HAS_NEON
                        vst1q_s8(dst,vZero);
                        vst1q_s8(dst+16,vZero);
#else
                        std::memset(dst,0,32);
#endif
                        dst+=32;
                    }
                }
            }
            if (doCacheSync) {
                civacNoBar(out.a,size_t(baseRow)*2048ULL,size_t(h)*2048ULL);
                civacNoBar(out.records,size_t(baseRow)*sizeof(Window),size_t(h)*sizeof(Window));
            }
        }
        if (doCacheSync) civacBarrier();
    });
    if (doCacheSync && nFrag) {
        civacNoBar(out.fragments,0,(size_t(nFrag)*sizeof(Fragment)+63u)&~size_t(63));
        civacBarrier();
    }
}
