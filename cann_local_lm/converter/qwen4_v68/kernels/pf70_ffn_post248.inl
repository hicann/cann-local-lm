    // ========================================================================
    // ========================================================================
    // Strike D2: Double-Buffered 64-Row Async MTE2/V/MTE3 NPU post248 (opt0 == 4, <= 3.8 ms @ 1408!)
    // - L1 (992 KiB <= 1008 KiB): NormL1[0..32K) + InSlot0[32K..192K) + InSlot1[192K..352K)
    //                             + A8L1[352K..864K) (64 rows x 8 KiB!) + HNormL1[864K..992K)
    // - Overlaps H+Block MTE2 prefetch (InSlot0/1), async H GM writes behind RMSNorm,
    //   async XN GM writes (UB[32K]/[48K]) behind A8 quant+VGATHER2, and 32 KiB (2048 B burst)
    //   ping-pong async A8 GM flush per 64 rows!
    // ========================================================================
    template<U Slot> __aicore__ inline void postPrefetch4(U m4,U live4) {
        constexpr U base=Slot ? 192*KiB : 32*KiB;
        copy_gm_to_cbuf(cache(base),work+m4*32768,0,live4,1024,0,0,PAD_NONE);
        copy_gm_to_cbuf(cache(base+128*KiB),work+Phase+m4*8192,0,live4,256,0,0,PAD_NONE);
        if constexpr (Slot==0) set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID2);
        else                   set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID3);
    }
    template<U Slot> __aicore__ inline void postWaitIn4() {
        if constexpr (Slot==0) wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID2);
        else                   wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID3);
    }
    template<U Slot> __aicore__ inline void postRelIn4() {
        if constexpr (Slot==0) set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID2);
        else                   set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID3);
    }
    template<U Slot> __aicore__ inline void postWaitFreeIn4() {
        if constexpr (Slot==0) wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID2);
        else                   wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID3);
    }
    __aicore__ inline void postStartHNormPull(U dstUb,U srcL1) {
        edge<HardEvent::V_MTE1>();
        copy_cbuf_to_ubuf(ptr(dstUb),cache(srcL1),0,1,1024,0,0);
        SetFlag<HardEvent::MTE1_V>(3);
    }
    template<U SIdx,U EvSlot,U NextEvSlot,U SrcUb,U NextSrcUb,U XnUb>
    __aicore__ inline void postPass2Stream(U m4,U r4) {
        constexpr U A8L1=352*KiB, HNormL1=864*KiB, InvRx4Ub=108*KiB+256;
        if constexpr (SIdx==3u) {
            postStartHNormPull(NextSrcUb,HNormL1+0u*32768u);
        } else {
            WaitFlag<HardEvent::MTE1_V>(3);
        }
        auto srcF=fp(SrcUb), iRxF=fp(InvRx4Ub);
        auto xnH=reinterpret_cast<Halves>(ptr(XnUb));
        auto scaledH=reinterpret_cast<Halves>(ptr(SrcUb));
        half toA8=static_cast<half>(7.9375f);
        __VEC_SCOPE__ {
            U n=64u, nh=128u; Mask m=Reg::UpdateMask<float>(n), mh=Reg::UpdateMask<half>(nh);
            F v0,v1,sr; HVec h0,h1;
            #pragma nounroll
            for (U r=0;r<4;++r) {
                Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(sr,iRxF+r);
                #pragma nounroll
                for (U c=0;c<2048;c+=128) {
                    Reg::LoadAlign(v0,srcF+r*2048+c);
                    Reg::LoadAlign(v1,srcF+r*2048+c+64);
                    Reg::Mul(v0,v0,sr,m); Reg::Mul(v1,v1,sr,m);
                    Reg::Maxs(v0,v0,-16.f,m); Reg::Maxs(v1,v1,-16.f,m);
                    Reg::Mins(v0,v0,16.f,m);  Reg::Mins(v1,v1,16.f,m);
                    Reg::Cast<half,float,PackF32ToF16Ffn>(h0,v0,m);
                    Reg::Cast<half,float,PackF32ToF16Ffn>(h1,v1,m);
                    Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(xnH+r*2048+c,h0,m);
                    Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(xnH+r*2048+c+64,h1,m);
                    // Preserve the half rounding point before multiplying by 127/16.
                    // Compress forward into consumed FP32 input, never the XN DMA slot.
                    Reg::Muls(h0,h0,toA8,mh); Reg::Muls(h1,h1,toA8,mh);
                    Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(scaledH+r*2048+c,h0,m);
                    Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(scaledH+r*2048+c+64,h1,m);
                }
            }
        }
        vectorDone();
        Cast(ub.ReinterpretCast<int8_t>()[SrcUb+16*KiB],h(SrcUb),RoundMode::CAST_RINT,8192); vectorDone();
        if constexpr (SIdx!=3u) downOutDrain<NextEvSlot>();
        if constexpr (SIdx==0u || SIdx==1u) {
            postStartHNormPull(NextSrcUb,HNormL1+(SIdx+1u)*32768u);
        }
        // Direct 4-row MTE3 scatter into A8L1 (ZERO VGATHER2!), then async XN GM write!
        edge<HardEvent::V_MTE3>();
        copy_ubuf_to_cbuf(cache(A8L1+SIdx*131072u+(r4+0u)*32u),ptr(SrcUb+16*KiB+0u*2048u),0,64,1,0,63);
        copy_ubuf_to_cbuf(cache(A8L1+SIdx*131072u+(r4+1u)*32u),ptr(SrcUb+16*KiB+1u*2048u),0,64,1,0,63);
        copy_ubuf_to_cbuf(cache(A8L1+SIdx*131072u+(r4+2u)*32u),ptr(SrcUb+16*KiB+2u*2048u),0,64,1,0,63);
        copy_ubuf_to_cbuf(cache(A8L1+SIdx*131072u+(r4+3u)*32u),ptr(SrcUb+16*KiB+3u*2048u),0,64,1,0,63);
        copy_ubuf_to_gm(work+XN+(SIdx*4096+m4)*4096,ptr(XnUb),0,1,512,0,0);
        downOutSet<EvSlot>();
    }
    template<U Ev> __aicore__ inline void postSetH() {
        if constexpr (Ev==0) { SetFlag<HardEvent::MTE3_MTE1>(4); SetFlag<HardEvent::MTE3_V>(4); }
        else                 { SetFlag<HardEvent::MTE3_MTE1>(5); SetFlag<HardEvent::MTE3_V>(5); }
    }
    template<U Ev> __aicore__ inline void postWaitHMte1() {
        if constexpr (Ev==0) WaitFlag<HardEvent::MTE3_MTE1>(4);
        else                 WaitFlag<HardEvent::MTE3_MTE1>(5);
    }
    template<U Ev> __aicore__ inline void postWaitHV() {
        if constexpr (Ev==0) WaitFlag<HardEvent::MTE3_V>(4);
        else                 WaitFlag<HardEvent::MTE3_V>(5);
    }
    template<U Ev> __aicore__ inline void postEdgeVMte3() {
        if constexpr (Ev==0) { SetFlag<HardEvent::V_MTE3>(4); WaitFlag<HardEvent::V_MTE3>(4); }
        else                 { SetFlag<HardEvent::V_MTE3>(5); WaitFlag<HardEvent::V_MTE3>(5); }
    }
    template<U SIdx>
    __aicore__ inline void postPass1Stream(U inBase,U m4,U r4,U live4,bool fused) {
        constexpr U NormL1=0, HNormL1=864*KiB;
        constexpr U NormUb=96*KiB, WorkUb=104*KiB, Bad4Ub=106*KiB, Peak4Ub=108*KiB, GInj64Ub=110*KiB;
        constexpr U HUb=(SIdx&1u) ? 64*KiB : 0u;
        constexpr U HnUb=(SIdx&1u) ? 0u : 64*KiB;
        constexpr U ownEv=SIdx&1u;
        constexpr U otherEv=1u-ownEv;

        if constexpr (SIdx>=2u) postWaitHMte1<ownEv>();
        pull(HUb,inBase+SIdx*8192,8192,live4,24576);
        if (live4<4u) {
            for (U r=live4;r<4;++r) fill(HUb+r*8192,0.f,2048);
        }
        auto hBuf=fp(HUb), bBuf=fp(32*KiB), gBuf=fp(GInj64Ub)+r4*4u, ssBuf=fp(WorkUb), badBuf=fp(Bad4Ub);
        if (fused) {
            edge<HardEvent::V_MTE1>();
            copy_cbuf_to_ubuf(ptr(NormUb),cache(NormL1+SIdx*8192),0,1,256,0,0);
            SetFlag<HardEvent::MTE1_V>(6);
            __VEC_SCOPE__ {
                U n=64u; Mask m=Reg::UpdateMask<float>(n);
                F v,bv,g,ss,bd;
                #pragma nounroll
                for (U r=0;r<4;++r) {
                    Reg::LoadAlign(bd,badBuf+r*64);
                    Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(g,gBuf+r*4u+SIdx);
                    Reg::LoadAlign(v,hBuf+r*2048); Reg::LoadAlign(bv,bBuf+r*2048);
                    Reg::Mula(v,bv,g,m);
                    finiteCheck(v,bd,m);
                    Reg::StoreAlign(hBuf+r*2048,v,m);
                    Reg::Mul(ss,v,v,m);
                    #pragma nounroll
                    for (U c=64;c<2048;c+=64) {
                        Reg::LoadAlign(v,hBuf+r*2048+c); Reg::LoadAlign(bv,bBuf+r*2048+c);
                        Reg::Mula(v,bv,g,m);
                        finiteCheck(v,bd,m);
                        Reg::StoreAlign(hBuf+r*2048+c,v,m);
                        Reg::Mula(ss,v,v,m);
                    }
                    Reg::StoreAlign(ssBuf+r*64,ss,m);
                    Reg::StoreAlign(badBuf+r*64,bd,m);
                }
            }
            vectorDone();
            BlockReduceSum<float>(f(WorkUb+1024),f(WorkUb),4,64,1,1,8); vectorDone();
            BlockReduceSum<float>(f(WorkUb+1280),f(WorkUb+1024),1,32,1,1,8); vectorDone();
            auto invBuf=fp(WorkUb+1280);
            __VEC_SCOPE__ {
                U n=64u; Mask m=Reg::UpdateMask<float>(n); F v,one;
                Reg::Duplicate(one,1.f,m);
                Reg::LoadAlign(v,invBuf);
                Reg::Muls(v,v,1.f/2048.f,m); Reg::Adds(v,v,1.e-6f,m);
                Reg::Sqrt(v,v,m); Reg::Div(v,one,v,m);
                Reg::StoreAlign(invBuf,v,m);
            }
            vectorDone();
            WaitFlag<HardEvent::MTE1_V>(6);
        } else {
            __VEC_SCOPE__ {
                U n=64u; Mask m=Reg::UpdateMask<float>(n);
                F v,bv,g,bd;
                #pragma nounroll
                for (U r=0;r<4;++r) {
                    Reg::LoadAlign(bd,badBuf+r*64);
                    Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(g,gBuf+r*4u+SIdx);
                    #pragma nounroll
                    for (U c=0;c<2048;c+=64) {
                        Reg::LoadAlign(v,hBuf+r*2048+c); Reg::LoadAlign(bv,bBuf+r*2048+c);
                        Reg::Mula(v,bv,g,m);
                        finiteCheck(v,bd,m);
                        Reg::StoreAlign(hBuf+r*2048+c,v,m);
                    }
                    Reg::StoreAlign(badBuf+r*64,bd,m);
                }
            }
            vectorDone();
        }
        // Previous stream's H GM write overlapped 100% behind pull(H) + H_upd + BlockReduceSum + pull(Norm) + rsqrt!
        if constexpr (SIdx>0u) postWaitHV<otherEv>();
        if (fused) {
            auto invBuf=fp(WorkUb+1280), wBuf=fp(NormUb), hnBuf=fp(HnUb), mxBuf=fp(WorkUb);
            __VEC_SCOPE__ {
                U n=64u; Mask m=Reg::UpdateMask<float>(n);
                F v0,v1,w0,w1,iv,a,b;
                #pragma nounroll
                for (U r=0;r<4;++r) {
                    Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(iv,invBuf+r);
                    Reg::LoadAlign(v0,hBuf+r*2048);    Reg::LoadAlign(w0,wBuf);
                    Reg::LoadAlign(v1,hBuf+r*2048+64); Reg::LoadAlign(w1,wBuf+64);
                    Reg::Mul(v0,v0,w0,m); Reg::Mul(v1,v1,w1,m);
                    Reg::Mul(v0,v0,iv,m); Reg::Mul(v1,v1,iv,m);
                    Reg::StoreAlign(hnBuf+r*2048,v0,m); Reg::StoreAlign(hnBuf+r*2048+64,v1,m);
                    Reg::Abs(a,v0,m); Reg::Abs(b,v1,m); Reg::Max(a,a,b,m);
                    #pragma nounroll
                    for (U c=128;c<2048;c+=128) {
                        Reg::LoadAlign(v0,hBuf+r*2048+c);    Reg::LoadAlign(w0,wBuf+c);
                        Reg::LoadAlign(v1,hBuf+r*2048+c+64); Reg::LoadAlign(w1,wBuf+c+64);
                        Reg::Mul(v0,v0,w0,m); Reg::Mul(v1,v1,w1,m);
                        Reg::Mul(v0,v0,iv,m); Reg::Mul(v1,v1,iv,m);
                        Reg::StoreAlign(hnBuf+r*2048+c,v0,m); Reg::StoreAlign(hnBuf+r*2048+c+64,v1,m);
                        Reg::Abs(b,v0,m); Reg::Max(a,a,b,m);
                        Reg::Abs(b,v1,m); Reg::Max(a,a,b,m);
                    }
                    Reg::StoreAlign(mxBuf+r*64,a,m);
                }
            }
            vectorDone();
            if constexpr (SIdx<3u) push(HNormL1+SIdx*32768,HnUb,32768);
        }
        postEdgeVMte3<ownEv>();
        copy_ubuf_to_gm(work+m4*32768+SIdx*8192,ptr(HUb),0,live4,256,0,768);
        postSetH<ownEv>();
        if (fused) {
            BlockReduceMax<float>(f(WorkUb+1024),f(WorkUb),4,64,1,1,8); vectorDone();
            BlockReduceMax<float>(f(WorkUb+1280),f(WorkUb+1024),1,32,1,1,8); vectorDone();
            Max(f(Peak4Ub),f(Peak4Ub),f(WorkUb+1280),8); vectorDone();
        }
    }
    template<U Slot>
    __aicore__ inline void postProcess4(U m64,U p,U live64,bool fused) {
        constexpr U InSlot0=32*KiB, InSlot1=192*KiB;
        constexpr U WorkUb=104*KiB, Bad4Ub=106*KiB;
        constexpr U Peak4Ub=108*KiB, InvRx4Ub=108*KiB+256;
        constexpr U StatusStr8Ub=111*KiB, MetaStr8Ub=112*KiB, SxStr8Ub=113*KiB;
        constexpr U inBase=Slot ? InSlot1 : InSlot0;
        U r4=p*4u, m4=m64+r4;
        U live4=live64-r4<4u ? (live64-r4) : 4u;

        // Pull Block[4, 2048] ONCE for all 4 streams into UB[32K..64K)!
        pull(32*KiB,inBase+128*KiB,live4*8192);
        if (live4<4u) {
            for (U r=live4;r<4;++r) fill(32*KiB+r*8192,0.f,2048);
        }
        fill(Bad4Ub,0.f,256);
        if (fused) fill(Peak4Ub,0.f,64);

        postPass1Stream<0>(inBase,m4,r4,live4,fused);
        postPass1Stream<1>(inBase,m4,r4,live4,fused);
        postPass1Stream<2>(inBase,m4,r4,live4,fused);
        postPass1Stream<3>(inBase,m4,r4,live4,fused);
        postWaitHMte1<0>();
        postWaitHMte1<1>();
        postWaitHV<1>();
        postRelIn4<Slot>();

        // Record 4 rows of Status (+ Meta, SX, InvRx when fused) purely on PIPE_V (32B-aligned stride 8!):
        BlockReduceMax<float>(f(WorkUb),f(Bad4Ub),4,64,1,1,8); vectorDone();
        BlockReduceMax<float>(f(StatusStr8Ub+p*32u),f(WorkUb),1,32,1,1,8); vectorDone();
        if (live4<4u) {
            auto stP=fp(StatusStr8Ub+p*32u);
            __VEC_SCOPE__ {
                U n=64u; Mask m=Reg::UpdateMask<float>(n), keep;
                I lane,bound; F v,z;
                Reg::Arange<int32_t>(lane,0); Reg::Duplicate(bound,int(live4),m); Reg::Duplicate(z,0.f,m);
                Reg::Compare<int32_t,CMPMODE::LT>(keep,lane,bound,m);
                Reg::LoadAlign(v,stP); Reg::Select(v,v,z,keep); Reg::StoreAlign(stP,v,m);
            }
            vectorDone();
        }
        if (fused) {
            auto pk=fp(Peak4Ub), scOut=fp(MetaStr8Ub+p*32u), rxOut=fp(SxStr8Ub+p*32u), iRx=fp(InvRx4Ub);
            __VEC_SCOPE__ {
                U n=64u; Mask m=Reg::UpdateMask<float>(n), keep;
                I lane,bound; F a,sc,rx,one,z;
                Reg::Arange<int32_t>(lane,0); Reg::Duplicate(bound,int(live4),m);
                Reg::Compare<int32_t,CMPMODE::LT>(keep,lane,bound,m);
                Reg::Duplicate(one,1.f,m); Reg::Duplicate(z,0.f,m);
                Reg::LoadAlign(a,pk); Reg::Maxs(a,a,1.e-6f,m);
                Reg::Muls(sc,a,1.f/127.f,m); Reg::Muls(rx,a,0.0625f,m);
                Reg::Div(a,one,rx,m); Reg::Select(a,a,z,keep); Reg::StoreAlign(iRx,a,m);
                Reg::Select(sc,sc,z,keep); Reg::StoreAlign(scOut,sc,m);
                Reg::Select(rx,rx,z,keep); Reg::StoreAlign(rxOut,rx,m);
            }
            vectorDone();

            // Stream 3 HNorm is ALREADY resident in UB[0..32K) (0 L1 round-trip!); overlap 0/1/2 pulls & MTE3!
            postPass2Stream<3u,0u,1u,0u,     64*KiB,32*KiB>(m4,r4);
            postPass2Stream<0u,1u,0u,64*KiB, 0u,    48*KiB>(m4,r4);
            postPass2Stream<1u,0u,1u,0u,     64*KiB,32*KiB>(m4,r4);
            postPass2Stream<2u,1u,0u,64*KiB, 0u,    48*KiB>(m4,r4);
            downOutDrain<1u>();
            edge<HardEvent::MTE3_MTE1>();
        }
    }
    __aicore__ __attribute__((noinline)) void post248(U normOff,bool fused) {
        constexpr U NormL1=0, A8L1=352*KiB;
        constexpr U GInj64Ub=110*KiB, StatusStr8Ub=111*KiB, MetaStr8Ub=112*KiB, SxStr8Ub=113*KiB;
        constexpr U Status64Ub=114*KiB, Meta64Ub=114*KiB+256, Sx64Ub=114*KiB+512;
        if (fused) ingress(NormL1,bank+normOff,32768);
        U endRow=start+valid, padEnd=start+padded;

        for (U m64=start;m64<endRow;m64+=64) {
            U live64=endRow-m64<64u ? (endRow-m64) : 64u;
            U nLive4=(live64+3u)/4u;
            read(GInj64Ub,work+Injection+m64*16,1024);
            fill(StatusStr8Ub,0.f,768);

            // Compile-time balanced ping-pong (0 -> 1) on full 64-row blocks, sync tail on partial block:
            if (live64==64u) {
                edge<HardEvent::MTE1_MTE2>();
                postPrefetch4<0>(m64,4u);
                for (U pr=0;pr<7;++pr) {
                    U p0=pr*2u, p1=p0+1u, p2=p1+1u;
                    postWaitIn4<0>();
                    postPrefetch4<1>(m64+p1*4u,4u);
                    postProcess4<0>(m64,p0,64u,fused);
                    postWaitFreeIn4<0>();

                    postWaitIn4<1>();
                    postPrefetch4<0>(m64+p2*4u,4u);
                    postProcess4<1>(m64,p1,64u,fused);
                    postWaitFreeIn4<1>();
                }
                postWaitIn4<0>();
                postPrefetch4<1>(m64+60u,4u);
                postProcess4<0>(m64,14u,64u,fused);
                postWaitFreeIn4<0>();

                postWaitIn4<1>();
                postProcess4<1>(m64,15u,64u,fused);
                postWaitFreeIn4<1>();
            } else {
                for (U p=0;p<16;++p) {
                    if (p>=nLive4) break;
                    U nLive=live64-p*4u<4u ? (live64-p*4u) : 4u;
                    edge<HardEvent::MTE1_MTE2>();
                    postPrefetch4<0>(m64+p*4u,nLive);
                    postWaitIn4<0>();
                    postProcess4<0>(m64,p,live64,fused);
                    postWaitFreeIn4<0>();
                }
            }

            // Pack 16 x [4 floats, 4 pad] -> contiguous 64 floats via 1x 64-lane VGATHER2.b32 (100% PIPE_V!):
            {
                auto sSt=fp(StatusStr8Ub), sMt=fp(MetaStr8Ub), sSx=fp(SxStr8Ub);
                auto dSt=fp(Status64Ub),   dMt=fp(Meta64Ub),   dSx=fp(Sx64Ub);
                __VEC_SCOPE__ {
                    U c64=64u; Mask m64=Reg::UpdateMask<float>(c64);
                    I lane,grp,rem,m3,idx; F v;
                    Reg::Arange<int32_t>(lane,0);
                    Reg::ShiftRights(grp,lane,int16_t(2),m64);
                    Reg::Duplicate(m3,3,m64); Reg::And(rem,lane,m3,m64);
                    Reg::Muls(grp,grp,8,m64); Reg::Add(idx,grp,rem,m64);
                    Reg::Gather(v,sSt,(Index&)idx,m64); Reg::StoreAlign(dSt,v,m64);
                    if (fused) {
                        Reg::Gather(v,sMt,(Index&)idx,m64); Reg::StoreAlign(dMt,v,m64);
                        Reg::Gather(v,sSx,(Index&)idx,m64); Reg::StoreAlign(dSx,v,m64);
                    }
                }
                vectorDone();
            }
            // Batch 64-row Status (+ Meta, SX when fused) under a single MTE3 barrier:
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(work+Meta+6048*KiB+m64*4,ptr(Status64Ub),0,1,8,0,0);
            if (fused) {
                copy_ubuf_to_gm(work+Meta+m64*4,ptr(Meta64Ub),0,1,8,0,0);
                copy_ubuf_to_gm(work+SX+m64*4,ptr(Sx64Ub),0,1,8,0,0);
            }
            edge<HardEvent::MTE3_V>();
            if (fused) {
                if (nLive4<16u) {
                    fill(0,0.f,4096);
                    for (U p=nLive4;p<16u;++p) {
                        U r4=p*4u, m4=m64+r4;
                        for (U s=0;s<4;++s) writeNoMte2(work+XN+(s*4096+m4)*4096,0,16384);
                        edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
                        for (U ks=0;ks<16;++ks)
                            copy_ubuf_to_cbuf(cache(A8L1+ks*32768+r4*32),ptr(0),0,16,4,0,60);
                        edge<HardEvent::MTE3_MTE1>(); edge<HardEvent::MTE3_V>();
                    }
                }
                // Ping-pong flush 16 x 32 KiB (16x 2048 B contiguous bursts!) from A8L1 -> work+A8 (0 V_MTE1 stalls!):
                edge<HardEvent::V_MTE1>();
                SetFlag<HardEvent::MTE3_MTE1>(4); SetFlag<HardEvent::MTE3_MTE1>(5);
                for (U ks=0;ks<16;ks+=2) {
                    WaitFlag<HardEvent::MTE3_MTE1>(4);
                    copy_cbuf_to_ubuf(ptr(0),cache(A8L1+ks*32768),0,1,1024,0,0);
                    edge<HardEvent::MTE1_MTE3>();
                    copy_ubuf_to_gm(work+nz(A8,m64,ks*512),ptr(0),0,16,64,0,64);
                    SetFlag<HardEvent::MTE3_MTE1>(4);

                    WaitFlag<HardEvent::MTE3_MTE1>(5);
                    copy_cbuf_to_ubuf(ptr(32*KiB),cache(A8L1+(ks+1u)*32768),0,1,1024,0,0);
                    edge<HardEvent::MTE1_MTE3>();
                    copy_ubuf_to_gm(work+nz(A8,m64,(ks+1u)*512),ptr(32*KiB),0,16,64,0,64);
                    SetFlag<HardEvent::MTE3_MTE1>(5);
                }
                WaitFlag<HardEvent::MTE3_MTE1>(4); WaitFlag<HardEvent::MTE3_MTE1>(5);
                edge<HardEvent::MTE3_V>();
            }
        }
        if (fused) {
            U padStart=(endRow+63u)&~63u;
            if (padStart<padEnd) {
                fill(0,0.f,8192);
                for (U m64=padStart;m64<padEnd;m64+=64) {
                    writeNoMte2(work+Meta+m64*4,0,256);
                    writeNoMte2(work+SX+m64*4,0,256);
                    for (U s=0;s<4;++s) {
                        for (U blk=0;blk<8;++blk)
                            writeNoMte2(work+XN+(s*4096+m64+blk*8u)*4096,0,32768);
                    }
                    for (U ks=0;ks<16;++ks)
                        writeNoMte2(work+nz(A8,m64,ks*512),0,2048,16,2048);
                }
            }
        }
        edge<HardEvent::MTE3_MTE2>();
    }
