    // Single-VF FP32->FP16 Scale/InvScale (replaces 2x Cast + 2x vectorDone with fused DIST_PACK_B32!):
    template<bool NeedScaleH=true,U InvDst=InvScaleH>
    __aicore__ inline void scalesInvHFast() {
        auto src=fp(MaxRow), sc=fp(Scale);
        auto scH=reinterpret_cast<Halves>(ptr(ScaleH)), invH=reinterpret_cast<Halves>(ptr(InvDst));
        __VEC_SCOPE__ {
            U n=64u; Mask m=Reg::UpdateMask<float>(n); F a,q,qc,iq,one; HVec hv;
            Reg::LoadAlign(a,src); Reg::Maxs(a,a,1.e-6f,m);
            Reg::Muls(q,a,1.f/127.f,m); Reg::StoreAlign(sc,q,m);
            if constexpr (NeedScaleH) {
                Reg::Cast<half,float,PackF32ToF16Ffn>(hv,q,m);
                Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(scH,hv,m);
            }
            Reg::Maxs(qc,q,3.0517578125e-5f,m);
            Reg::Duplicate(one,1.f,m); Reg::Div(iq,one,qc,m);
            Reg::Cast<half,float,PackF32ToF16Ffn>(hv,iq,m);
            Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(invH,hv,m);
        }
        vectorDone();
    }
    // Fused broadcast-scale half->s8 quant + padded bank-conflict-free NZ gather (q313):
    // Eliminates 64 KiB FP16 round-trip, separate Cast(int8, half), and 16-way UB gather conflicts!
    template<U H,U K>
    __aicore__ inline void quantHalfToNzBrc(U srcHOff,U invHOff,U tmpI8Off,U dstNzOff) {
        static_assert((K%128)==0 && (H%8)==0);
        constexpr U nK128=K/128, nK32=K/32;
        if constexpr (K==512u && (H==16u || H==32u || H==48u || H==64u)) {
            constexpr U pad=(H==16u) ? 32u : 64u;
            constexpr U pitch=(K+pad)/4u;
            constexpr U scratch=(H==16u) ? Params : 64u*KiB;
            static_assert(H!=16u || scratch+H*pitch*4u<=MaxRow);
            static_assert(H==16u || scratch+H*pitch*4u<=104u*KiB);
            auto sh=reinterpret_cast<Halves>(ptr(srcHOff));
            auto ih=reinterpret_cast<Halves>(ptr(invHOff));
            auto qout=reinterpret_cast<__ubuf__ int8_t*>(ptr(scratch));
            half loH=static_cast<half>(-127.0f), hiH=static_cast<half>(127.0f);
            __VEC_SCOPE__ {
                U c128=128u; Mask m128=Reg::UpdateMask<half>(c128);
                Reg::RegTensor<half> v0,v1;
                Reg::RegTensor<int8_t> b0,b1;
                #pragma nounroll
                for (U r=0;r<H;r+=2) {
                    Reg::RegTensor<half> isc0,isc1;
                    Reg::LoadAlign<half,Reg::LoadDist::DIST_BRC_B16>(isc0,ih+r);
                    Reg::LoadAlign<half,Reg::LoadDist::DIST_BRC_B16>(isc1,ih+r+1);
                    #pragma nounroll
                    for (U k=0;k<nK128;++k) {
                        U o0=r*K+k*128, o1=(r+1)*K+k*128;
                        Reg::LoadAlign(v0,sh+o0); Reg::LoadAlign(v1,sh+o1);
                        Reg::Mul(v0,v0,isc0,m128); Reg::Mul(v1,v1,isc1,m128);
                        Reg::Maxs(v0,v0,loH,m128); Reg::Maxs(v1,v1,loH,m128);
                        Reg::Mins(v0,v0,hiH,m128); Reg::Mins(v1,v1,hiH,m128);
                        Reg::Cast<int8_t,half,PackF32ToF16Ffn>(b0,v0,m128);
                        Reg::Cast<int8_t,half,PackF32ToF16Ffn>(b1,v1,m128);
                        Reg::StoreAlign<int8_t,Reg::StoreDist::DIST_PACK_B16>(qout+o0+r*pad,b0,m128);
                        Reg::StoreAlign<int8_t,Reg::StoreDist::DIST_PACK_B16>(qout+o1+(r+1)*pad,b1,m128);
                    }
                }
            }
            vectorDone();
            auto qsrc=reinterpret_cast<__ubuf__ int32_t*>(ptr(scratch));
            auto qdst=reinterpret_cast<__ubuf__ int32_t*>(ptr(dstNzOff));
            __VEC_SCOPE__ {
                U c64=64u; Mask m64=Reg::UpdateMask<int32_t>(c64);
                I lane,row,w,mask7,idx,vv;
                Reg::Arange<int32_t>(lane,0);
                Reg::ShiftRights(row,lane,int16_t(3),m64);
                Reg::Duplicate(mask7,7,m64);
                Reg::And(w,lane,mask7,m64);
                Reg::Muls(row,row,int(pitch),m64);
                Reg::Add(idx,row,w,m64);
                #pragma nounroll
                for (U k32=0;k32<nK32;++k32) {
                    #pragma nounroll
                    for (U r=0;r<H;r+=8) {
                        Reg::Gather(vv,qsrc+r*pitch+k32*8,(Index&)idx,m64);
                        Reg::StoreAlign(qdst+k32*(H*8)+r*8,vv,m64);
                    }
                }
            }
            vectorDone();
            return;
        }
        auto sh=reinterpret_cast<Halves>(ptr(srcHOff));
        auto ih=reinterpret_cast<Halves>(ptr(invHOff));
        half loH=static_cast<half>(-127.0f), hiH=static_cast<half>(127.0f);
        __VEC_SCOPE__ {
            U c128=128u; Mask m128=Reg::UpdateMask<half>(c128);
            Reg::RegTensor<half> v0,v1;
            #pragma nounroll
            for (U r=0;r<H;r+=2) {
                Reg::RegTensor<half> isc0,isc1;
                Reg::LoadAlign<half,Reg::LoadDist::DIST_BRC_B16>(isc0,ih+r);
                Reg::LoadAlign<half,Reg::LoadDist::DIST_BRC_B16>(isc1,ih+r+1);
                #pragma nounroll
                for (U k=0;k<nK128;++k) {
                    U o0=r*K+k*128, o1=(r+1)*K+k*128;
                    Reg::LoadAlign(v0,sh+o0); Reg::LoadAlign(v1,sh+o1);
                    Reg::Mul(v0,v0,isc0,m128); Reg::Mul(v1,v1,isc1,m128);
                    Reg::Maxs(v0,v0,loH,m128); Reg::Maxs(v1,v1,loH,m128);
                    Reg::Mins(v0,v0,hiH,m128); Reg::Mins(v1,v1,hiH,m128);
                    Reg::StoreAlign(sh+o0,v0,m128); Reg::StoreAlign(sh+o1,v1,m128);
                }
            }
        }
        vectorDone();
        Cast(ub.ReinterpretCast<int8_t>()[tmpI8Off],h(srcHOff),RoundMode::CAST_RINT,H*K); vectorDone();
        auto qsrc=reinterpret_cast<__ubuf__ int32_t*>(ptr(tmpI8Off));
        auto qdst=reinterpret_cast<__ubuf__ int32_t*>(ptr(dstNzOff));
        __VEC_SCOPE__ {
            U c64=64u; Mask m64=Reg::UpdateMask<int32_t>(c64);
            I lane,row,w,mask7,idx,vv;
            Reg::Arange<int32_t>(lane,0);
            Reg::ShiftRights(row,lane,int16_t(3),m64);
            Reg::Duplicate(mask7,7,m64);
            Reg::And(w,lane,mask7,m64);
            Reg::Muls(row,row,int(nK32*8),m64);
            Reg::Add(idx,row,w,m64);
            #pragma nounroll
            for (U k32=0;k32<nK32;++k32) {
                #pragma nounroll
                for (U r=0;r<H;r+=8) {
                    Reg::Gather(vv,qsrc+r*(nK32*8)+k32*8,(Index&)idx,m64);
                    Reg::StoreAlign(qdst+k32*(H*8)+r*8,vv,m64);
                }
            }
        }
        vectorDone();
    }
    // Broadcast-scale shared_gu final & shared_down dequant+cast (DIST_BRC_B16/B32!)
    template<U H,bool Init,bool FuseFinal>
    __aicore__ inline void sharedFinal104(U accSubOff,U fixSubOff,U scHOff,U rowScHOff=ScaleH) {
        static_assert(H==16 || H==32 || H==64);
        auto accH=reinterpret_cast<Halves>(ptr(accSubOff));
        auto fixH=reinterpret_cast<Halves>(ptr(fixSubOff));
        auto scH=reinterpret_cast<Halves>(ptr(scHOff));
        auto rowScH=reinterpret_cast<Halves>(ptr(rowScHOff));
        __VEC_SCOPE__ {
            U c128=128u; Mask m128=Reg::UpdateMask<half>(c128);
            Reg::RegTensor<half> s0,s1,p0,p1,p2,p3,a0,a1,a2,a3;
            Reg::LoadAlign(s0,scH); Reg::LoadAlign(s1,scH+128);
            #pragma nounroll
            for (U r=0;r<H;r+=2) {
                U i0=r*256, i1=(r+1)*256;
                if constexpr (Init) {
                    Reg::LoadAlign(p0,fixH+i0);     Reg::LoadAlign(p1,fixH+i0+128);
                    Reg::LoadAlign(p2,fixH+i1);     Reg::LoadAlign(p3,fixH+i1+128);
                    Reg::Mul(a0,p0,s0,m128); Reg::Mul(a1,p1,s1,m128);
                    Reg::Mul(a2,p2,s0,m128); Reg::Mul(a3,p3,s1,m128);
                } else {
                    Reg::LoadAlign(a0,accH+i0);     Reg::LoadAlign(a1,accH+i0+128);
                    Reg::LoadAlign(a2,accH+i1);     Reg::LoadAlign(a3,accH+i1+128);
                    Reg::LoadAlign(p0,fixH+i0);     Reg::LoadAlign(p1,fixH+i0+128);
                    Reg::LoadAlign(p2,fixH+i1);     Reg::LoadAlign(p3,fixH+i1+128);
                    Reg::Mula(a0,p0,s0,m128); Reg::Mula(a1,p1,s1,m128);
                    Reg::Mula(a2,p2,s0,m128); Reg::Mula(a3,p3,s1,m128);
                }
                if constexpr (FuseFinal) {
                    HVec rs0,rs1;
                    Reg::LoadAlign<half,Reg::LoadDist::DIST_BRC_B16>(rs0,rowScH+r);
                    Reg::LoadAlign<half,Reg::LoadDist::DIST_BRC_B16>(rs1,rowScH+r+1);
                    Reg::Mul(a0,a0,rs0,m128); Reg::Mul(a1,a1,rs0,m128);
                    Reg::Mul(a2,a2,rs1,m128); Reg::Mul(a3,a3,rs1,m128);
                }
                Reg::StoreAlign(accH+i0,a0,m128); Reg::StoreAlign(accH+i0+128,a1,m128);
                Reg::StoreAlign(accH+i1,a2,m128); Reg::StoreAlign(accH+i1+128,a3,m128);
            }
        }
        vectorDone();
    }
    __aicore__ inline void sharedDown104(U accSubOff,U fixSubOff,U scHOff,U rowScFOff,U dstFOff) {
        auto accH=reinterpret_cast<Halves>(ptr(accSubOff));
        auto fixH=reinterpret_cast<Halves>(ptr(fixSubOff));
        auto scH=reinterpret_cast<Halves>(ptr(scHOff));
        auto rsc=fp(rowScFOff), outF=fp(dstFOff);
        __VEC_SCOPE__ {
            U nf=64u, nh=128u; Mask mf=Reg::UpdateMask<float>(nf), mh=Reg::UpdateMask<half>(nh);
            HVec s0,s1,a0,a1,p0,p1; F e0,o0,e1,o1,q0,q1,q2,q3;
            Reg::LoadAlign(s0,scH); Reg::LoadAlign(s1,scH+128);
            #pragma nounroll
            for (U r=0;r<32;++r) {
                U i=r*256u; F rs; Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(rs,rsc+r);
                Reg::LoadAlign(a0,accH+i);     Reg::LoadAlign(a1,accH+i+128);
                Reg::LoadAlign(p0,fixH+i);     Reg::LoadAlign(p1,fixH+i+128);
                Reg::Mula(a0,p0,s0,mh);        Reg::Mula(a1,p1,s1,mh);
                Reg::Cast<float,half,CastEven>(e0,a0,mh); Reg::Cast<float,half,CastOdd>(o0,a0,mh);
                Reg::Cast<float,half,CastEven>(e1,a1,mh); Reg::Cast<float,half,CastOdd>(o1,a1,mh);
                Reg::Mul(e0,e0,rs,mf);        Reg::Mul(o0,o0,rs,mf);
                Reg::Mul(e1,e1,rs,mf);        Reg::Mul(o1,o1,rs,mf);
                Reg::Interleave(q0,q1,e0,o0);  Reg::Interleave(q2,q3,e1,o1);
                Reg::StoreAlign(outF+i,q0,mf);     Reg::StoreAlign(outF+i+64,q1,mf);
                Reg::StoreAlign(outF+i+128,q2,mf); Reg::StoreAlign(outF+i+192,q3,mf);
            }
        }
        vectorDone();
    }
    // Double-buffered 16-row Shared-FFN SwiGLU + Quant directly into L1[528K..784K) (overlaps ResGu GM MTE2 + L1 MTE3!):
    template<U Step,U Slot,U NextSlot>
    __aicore__ inline void sharedSwiglu16Step(U absRowBase,U actL1Dst,U scL1Dst) {
        swigluGmWait<Slot>();
        if constexpr (Step>0) swigluGmWaitFree<NextSlot>();
        if constexpr (Step+1<8) swigluGmPrefetch<NextSlot>(absRowBase+(Step+1)*16u);
        swigluCompute16(32*KiB+Slot*32*KiB);
        if constexpr (Step+1<8) swigluGmRelease<Slot>();
        WaitFlag<HardEvent::MTE3_V>(6);
        scalesInvHFast<false>();
        edge<HardEvent::V_MTE3>();
        copy_ubuf_to_cbuf(cache(scL1Dst+Step*64u),ptr(Scale),0,1,2,0,0);
        quantHalfToNzBrc<16,512>(0,InvScaleH,16*KiB,24*KiB);
        edge<HardEvent::V_MTE3>();
        copy_ubuf_to_cbuf(cache(actL1Dst+Step*512u),ptr(24*KiB),0,16,16,0,112);
        SetFlag<HardEvent::MTE3_V>(6);
    }
    __aicore__ __attribute__((noinline)) void sharedSwiglu128ToL1(U absRowBase,U actL1Dst,U scL1Dst) {
        fill(MaxRow,0.f,64);
        edge<HardEvent::V_MTE2>();
        edge<HardEvent::MTE1_MTE3>();
        SetFlag<HardEvent::MTE3_V>(6);
        swigluGmPrefetch<0>(absRowBase);
        sharedSwiglu16Step<0,0,1>(absRowBase,actL1Dst,scL1Dst);
        sharedSwiglu16Step<1,1,0>(absRowBase,actL1Dst,scL1Dst);
        sharedSwiglu16Step<2,0,1>(absRowBase,actL1Dst,scL1Dst);
        sharedSwiglu16Step<3,1,0>(absRowBase,actL1Dst,scL1Dst);
        sharedSwiglu16Step<4,0,1>(absRowBase,actL1Dst,scL1Dst);
        sharedSwiglu16Step<5,1,0>(absRowBase,actL1Dst,scL1Dst);
        sharedSwiglu16Step<6,0,1>(absRowBase,actL1Dst,scL1Dst);
        sharedSwiglu16Step<7,1,0>(absRowBase,actL1Dst,scL1Dst);
        WaitFlag<HardEvent::MTE3_V>(6);
        edge<HardEvent::MTE3_MTE1>();
    }

    // Fused 1-VF 4-Plane SwiGLU + Paired In-L1 SwiGLU Quantizer:
    template<U Slot> __aicore__ inline void swigluGmPrefetch(U srcRow) {
        constexpr U dst=32*KiB+Slot*32*KiB;
        U o=srcRow*512;
        copy_gm_to_ubuf(ptr(dst+0*KiB),work+ResGu+0*MiB+o,0,1,256,0,0);
        copy_gm_to_ubuf(ptr(dst+8*KiB),work+ResGu+4*MiB+o,0,1,256,0,0);
        copy_gm_to_ubuf(ptr(dst+16*KiB),work+ResGu+2*MiB+o,0,1,256,0,0);
        copy_gm_to_ubuf(ptr(dst+24*KiB),work+ResGu+6*MiB+o,0,1,256,0,0);
        if constexpr (Slot==0) set_flag(PIPE_MTE2,PIPE_V,EVENT_ID2);
        else                   set_flag(PIPE_MTE2,PIPE_V,EVENT_ID3);
    }
    template<U Slot> __aicore__ inline void swigluGmWait() {
        if constexpr (Slot==0) wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID2);
        else                   wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID3);
    }
    template<U Slot> __aicore__ inline void swigluGmRelease() {
        if constexpr (Slot==0) set_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);
        else                   set_flag(PIPE_V,PIPE_MTE2,EVENT_ID3);
    }
    template<U Slot> __aicore__ inline void swigluGmWaitFree() {
        if constexpr (Slot==0) wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID2);
        else                   wait_flag(PIPE_V,PIPE_MTE2,EVENT_ID3);
    }
    __aicore__ inline void swigluCompute16(U inBufOff) {
        auto dstH=reinterpret_cast<Halves>(ptr(0));
        auto inH=reinterpret_cast<Halves>(ptr(inBufOff));
        auto mxH=reinterpret_cast<Halves>(ptr(Params)); // 16*128 half = 4 KiB [97K..101K)
        half epsH=static_cast<half>(1e-5f);
        __VEC_SCOPE__ {
            U c128=128u; Mask m128=Reg::UpdateMask<half>(c128);
            Reg::RegTensor<half> g0,g1,g2,g3,u0,u1,u2,u3,t0,t1,t2,t3,a0,a1,vEps;
            Reg::Duplicate(vEps,epsH,m128);
            #pragma nounroll
            for (U r=0;r<16;++r) {
                U i=r*256, d=r*512;
                Reg::LoadAlign(g0,inH+i);           Reg::LoadAlign(g1,inH+i+128);
                Reg::LoadAlign(g2,inH+8192+i);      Reg::LoadAlign(g3,inH+8192+i+128);
                Reg::LoadAlign(u0,inH+4096+i);      Reg::LoadAlign(u1,inH+4096+i+128);
                Reg::LoadAlign(u2,inH+12288+i);     Reg::LoadAlign(u3,inH+12288+i+128);
                silu4H(t0,t1,t2,t3,g0,g1,g2,g3,m128);
                Reg::Mul(t0,t0,u0,m128); Reg::Mul(t1,t1,u1,m128);
                Reg::Mul(t2,t2,u2,m128); Reg::Mul(t3,t3,u3,m128);
                Reg::StoreAlign(dstH+d,t0,m128);     Reg::StoreAlign(dstH+d+128,t1,m128);
                Reg::StoreAlign(dstH+d+256,t2,m128); Reg::StoreAlign(dstH+d+384,t3,m128);
                Reg::Abs(a0,t0,m128); Reg::Abs(a1,t1,m128); Reg::Max(a0,a0,a1,m128);
                Reg::Abs(a1,t2,m128); Reg::Max(a0,a0,a1,m128);
                Reg::Abs(a1,t3,m128); Reg::Max(a0,a0,a1,m128);
                Reg::Max(a0,a0,vEps,m128);
                Reg::StoreAlign(mxH+r*128,a0,m128);
            }
        }
        vectorDone();
        BlockReduceMax<half>(h(Params+4*KiB),h(Params),16,128,1,1,8); vectorDone();
        Cast(f(Params+5*KiB),h(Params+4*KiB),RoundMode::CAST_NONE,128); vectorDone();
        BlockReduceMax<float>(f(MaxRow),f(Params+5*KiB),2,64,1,1,8); vectorDone();
    }
    template<bool FromGm,bool ActToL1>
    __aicore__ inline void swigluQuantOut16(U srcBase,U actBase,U scBase,U rowOff,U tileH) {
        scalesInvHFast<ActToL1>();
        if constexpr (ActToL1) {
            if constexpr (FromGm) push(scBase+(srcBase+rowOff)*2,ScaleH,32);
            else                  push(scBase+rowOff*2,ScaleH,32);
        } else {
            writeNoMte2(work+scBase+(srcBase+rowOff)*4,Scale,64);
        }
        quantHalfToNzBrc<16,512>(0,InvScaleH,16*KiB,24*KiB);
        if constexpr (ActToL1) {
            edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
            if (tileH==16) copy_ubuf_to_cbuf(cache(actBase),ptr(24*KiB),0,1,256,0,0);
            else copy_ubuf_to_cbuf(cache(actBase+rowOff*32),ptr(24*KiB),0,16,16,0,tileH-16);
            edge<HardEvent::MTE3_MTE1>(); edge<HardEvent::MTE3_V>();
        } else {
            if (tileH==16) writeNoMte2(work+actBase,24*KiB,8192);
            else writeNoMte2(work+actBase+rowOff*32,24*KiB,512,16,(tileH-16)*32);
        }
    }
    template<U Step,U N16,U Slot,U NextSlot,bool ActToL1>
    __aicore__ inline void swigluGmStep(U srcBase,U actBase,U scBase) {
        swigluGmWait<Slot>();
        if constexpr (Step>0) swigluGmWaitFree<NextSlot>();
        if constexpr (Step+1<N16) swigluGmPrefetch<NextSlot>(srcBase+(Step+1)*16);
        swigluCompute16(32*KiB+Slot*32*KiB);
        if constexpr (Step+1<N16) swigluGmRelease<Slot>();
        swigluQuantOut16<true,ActToL1>(srcBase,actBase,scBase,Step*16,N16*16);
    }
    template<bool ActToL1,U PlaneStride=65536u>
    __aicore__ __attribute__((noinline)) void swigluL1Sub16(U srcBase,U actBase,U scBase,U rowOff,U tileH) {
        U s=srcBase+rowOff*512;
        edge<HardEvent::V_MTE1>();
        copy_cbuf_to_ubuf(ptr(32*KiB),cache(s+0*PlaneStride),0,1,256,0,0);
        copy_cbuf_to_ubuf(ptr(40*KiB),cache(s+2*PlaneStride),0,1,256,0,0);
        copy_cbuf_to_ubuf(ptr(48*KiB),cache(s+1*PlaneStride),0,1,256,0,0);
        copy_cbuf_to_ubuf(ptr(56*KiB),cache(s+3*PlaneStride),0,1,256,0,0);
        edge<HardEvent::MTE1_V>();
        swigluCompute16(32*KiB);
        swigluQuantOut16<false,ActToL1>(srcBase,actBase,scBase,rowOff,tileH);
    }
    template<U height,bool FromGm,bool ActToL1=!FromGm,bool IsW3=false,U PlaneStride=65536u>
    __aicore__ __attribute__((noinline)) void swigluTile(U srcBase,U actBase,U scBase,U gsumL1Dst=W3GsumL1) {
        (void)gsumL1Dst;
        fill(MaxRow,0.f,64);
        if constexpr (FromGm) {
            constexpr U n16=height/16;
            edge<HardEvent::V_MTE2>();
            swigluGmPrefetch<0>(srcBase);
            if constexpr (n16==1) {
                swigluGmStep<0,1,0,1,ActToL1>(srcBase,actBase,scBase);
            } else if constexpr (n16==2) {
                swigluGmStep<0,2,0,1,ActToL1>(srcBase,actBase,scBase);
                swigluGmStep<1,2,1,0,ActToL1>(srcBase,actBase,scBase);
            } else if constexpr (n16==3) {
                swigluGmStep<0,3,0,1,ActToL1>(srcBase,actBase,scBase);
                swigluGmStep<1,3,1,0,ActToL1>(srcBase,actBase,scBase);
                swigluGmStep<2,3,0,1,ActToL1>(srcBase,actBase,scBase);
            } else if constexpr (n16==4) {
                swigluGmStep<0,4,0,1,ActToL1>(srcBase,actBase,scBase);
                swigluGmStep<1,4,1,0,ActToL1>(srcBase,actBase,scBase);
                swigluGmStep<2,4,0,1,ActToL1>(srcBase,actBase,scBase);
                swigluGmStep<3,4,1,0,ActToL1>(srcBase,actBase,scBase);
            } else {
                swigluGmStep<0,8,0,1,ActToL1>(srcBase,actBase,scBase);
                swigluGmStep<1,8,1,0,ActToL1>(srcBase,actBase,scBase);
                swigluGmStep<2,8,0,1,ActToL1>(srcBase,actBase,scBase);
                swigluGmStep<3,8,1,0,ActToL1>(srcBase,actBase,scBase);
                swigluGmStep<4,8,0,1,ActToL1>(srcBase,actBase,scBase);
                swigluGmStep<5,8,1,0,ActToL1>(srcBase,actBase,scBase);
                swigluGmStep<6,8,0,1,ActToL1>(srcBase,actBase,scBase);
                swigluGmStep<7,8,1,0,ActToL1>(srcBase,actBase,scBase);
            }
        } else {
            for (U r=0;r<height;r+=16) swigluL1Sub16<ActToL1,PlaneStride>(srcBase,actBase,scBase,r,height);
        }
    }
    template<U tileH>
    __aicore__ inline void quantSwigluPair32Sub(U loL1,U hiL1,U actBase,U scBase,U r32) {
        half epsH=static_cast<half>(1e-5f);
        edge<HardEvent::V_MTE1>();
        copy_cbuf_to_ubuf(ptr(0),  cache(loL1+r32*512),0,32,16,0,16);
        copy_cbuf_to_ubuf(ptr(512),cache(hiL1+r32*512),0,32,16,0,16);
        edge<HardEvent::MTE1_V>();
        auto srcH=reinterpret_cast<Halves>(ptr(0));
        auto mxH=reinterpret_cast<Halves>(ptr(32*KiB));
        __VEC_SCOPE__ {
            U c128=128u; Mask m128=Reg::UpdateMask<half>(c128);
            HVec v0,v1,a0,a1,vEps;
            Reg::Duplicate(vEps,epsH,m128);
            #pragma nounroll
            for (U r=0;r<32;++r) {
                U d=r*512;
                Reg::LoadAlign(v0,srcH+d);     Reg::Abs(a0,v0,m128);
                Reg::LoadAlign(v1,srcH+d+128); Reg::Abs(a1,v1,m128); Reg::Max(a0,a0,a1,m128);
                Reg::LoadAlign(v0,srcH+d+256); Reg::Abs(a1,v0,m128); Reg::Max(a0,a0,a1,m128);
                Reg::LoadAlign(v1,srcH+d+384); Reg::Abs(a1,v1,m128); Reg::Max(a0,a0,a1,m128);
                Reg::Max(a0,a0,vEps,m128);
                Reg::StoreAlign(mxH+r*128,a0,m128);
            }
        }
        vectorDone();
        BlockReduceMax<half>(h(40*KiB),h(32*KiB),32,128,1,1,8); vectorDone();
        Cast(f(42*KiB),h(40*KiB),RoundMode::CAST_NONE,256); vectorDone();
        BlockReduceMax<float>(f(MaxRow),f(42*KiB),4,64,1,1,8); vectorDone();
        scalesInvHFast<true>();
        push(scBase+r32*2,ScaleH,64);
        quantHalfToNzBrc<32,512>(0,InvScaleH,32*KiB,48*KiB);
        edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
        if constexpr (tileH==32) copy_ubuf_to_cbuf(cache(actBase),ptr(48*KiB),0,1,512,0,0);
        else                     copy_ubuf_to_cbuf(cache(actBase+r32*32),ptr(48*KiB),0,16,32,0,tileH-32);
        edge<HardEvent::MTE3_MTE1>(); edge<HardEvent::MTE3_V>();
    }
    // Single-pass 16/32/48/64-row GM SwiGLU-pair quantizer (reads 2 pre-SwiGLU planes instead of 4, 1x contiguous Act write!):
    template<U tileH,bool ActToL1>
    __aicore__ inline void quantSwigluPairGm(U off,U actBase,U scBase) {
        static_assert(tileH==16u || tileH==32u || tileH==48u || tileH==64u);
        half epsH=static_cast<half>(1e-5f);
        if constexpr (tileH<64u) fill(MaxRow,0.f,64);
        edge<HardEvent::V_MTE2>();
        copy_gm_to_ubuf(ptr(0),  work+ResGu+0*2*MiB+off*512,0,tileH,16,0,16);
        copy_gm_to_ubuf(ptr(512),work+ResGu+1*2*MiB+off*512,0,tileH,16,0,16);
        edge<HardEvent::MTE2_V>();
        auto srcH=reinterpret_cast<Halves>(ptr(0));
        auto mxH=reinterpret_cast<Halves>(ptr(64*KiB));
        __VEC_SCOPE__ {
            U c128=128u; Mask m128=Reg::UpdateMask<half>(c128);
            HVec v0,v1,a0,a1,vEps;
            Reg::Duplicate(vEps,epsH,m128);
            #pragma nounroll
            for (U r=0;r<tileH;++r) {
                U d=r*512;
                Reg::LoadAlign(v0,srcH+d);     Reg::Abs(a0,v0,m128);
                Reg::LoadAlign(v1,srcH+d+128); Reg::Abs(a1,v1,m128); Reg::Max(a0,a0,a1,m128);
                Reg::LoadAlign(v0,srcH+d+256); Reg::Abs(a1,v0,m128); Reg::Max(a0,a0,a1,m128);
                Reg::LoadAlign(v1,srcH+d+384); Reg::Abs(a1,v1,m128); Reg::Max(a0,a0,a1,m128);
                Reg::Max(a0,a0,vEps,m128);
                Reg::StoreAlign(mxH+r*128,a0,m128);
            }
        }
        vectorDone();
        BlockReduceMax<half>(h(80*KiB),h(64*KiB),tileH,128,1,1,8); vectorDone();
        Cast(f(82*KiB),h(80*KiB),RoundMode::CAST_NONE,tileH*8); vectorDone();
        BlockReduceMax<float>(f(MaxRow),f(82*KiB),tileH/8,64,1,1,8); vectorDone();
        scalesInvHFast<ActToL1,(tileH==64u ? 107u*KiB : InvScaleH)>();
        if constexpr (ActToL1) push(scBase+off*2,ScaleH,tileH*2);
        else                   writeNoMte2(work+scBase+off*4,Scale,tileH*4);
        quantHalfToNzBrc<tileH,512>(0,(tileH==64u ? 107u*KiB : InvScaleH),64*KiB,0);
        if constexpr (ActToL1) push(actBase,0,tileH*512);
        else                   writeNoMte2(work+actBase,0,tileH*512);
    }
    // Single-pass 64-row SwiGLU-pair quantizer (BlockReduceMax<half>, ZERO scalar Reduce<MAX>!):
    template<U tileH,bool IsW3=false>
    __aicore__ inline void quantSwigluPairL1(U loL1,U hiL1,U actBase,U scBase,U gsumL1Base=0) {
        (void)gsumL1Base;
        if constexpr (tileH==64) {
            half epsH=static_cast<half>(1e-5f);
            edge<HardEvent::V_MTE1>();
            copy_cbuf_to_ubuf(ptr(0),  cache(loL1),0,64,16,0,16);
            copy_cbuf_to_ubuf(ptr(512),cache(hiL1),0,64,16,0,16);
            edge<HardEvent::MTE1_V>();
            auto srcH=reinterpret_cast<Halves>(ptr(0));
            auto mxH=reinterpret_cast<Halves>(ptr(64*KiB));
            __VEC_SCOPE__ {
                U c128=128u; Mask m128=Reg::UpdateMask<half>(c128);
                HVec v0,v1,a0,a1,vEps;
                Reg::Duplicate(vEps,epsH,m128);
                #pragma nounroll
                for (U r=0;r<64;++r) {
                    U d=r*512;
                    Reg::LoadAlign(v0,srcH+d);     Reg::Abs(a0,v0,m128);
                    Reg::LoadAlign(v1,srcH+d+128); Reg::Abs(a1,v1,m128); Reg::Max(a0,a0,a1,m128);
                    Reg::LoadAlign(v0,srcH+d+256); Reg::Abs(a1,v0,m128); Reg::Max(a0,a0,a1,m128);
                    Reg::LoadAlign(v1,srcH+d+384); Reg::Abs(a1,v1,m128); Reg::Max(a0,a0,a1,m128);
                    Reg::Max(a0,a0,vEps,m128);
                    Reg::StoreAlign(mxH+r*128,a0,m128);
                }
            }
            vectorDone();
            BlockReduceMax<half>(h(80*KiB),h(64*KiB),64,128,1,1,8); vectorDone();
            Cast(f(82*KiB),h(80*KiB),RoundMode::CAST_NONE,512); vectorDone();
            BlockReduceMax<float>(f(MaxRow),f(82*KiB),8,64,1,1,8); vectorDone();
            scalesInvHFast<true,107u*KiB>();
            push(scBase,ScaleH,128);
            quantHalfToNzBrc<64,512>(0,107u*KiB,64*KiB,0);
            push(actBase,0,32768);
            return;
        }
        fill(MaxRow,0.f,64);
        constexpr U n32=tileH/32u, rem16=tileH-n32*32u;
        if constexpr (n32>=1) quantSwigluPair32Sub<tileH>(loL1,hiL1,actBase,scBase,0);
        if constexpr (rem16==16) {
            constexpr U r16=n32*32u;
            half epsH=static_cast<half>(1e-5f);
            edge<HardEvent::V_MTE1>();
            copy_cbuf_to_ubuf(ptr(0),  cache(loL1+r16*512),0,16,16,0,16);
            copy_cbuf_to_ubuf(ptr(512),cache(hiL1+r16*512),0,16,16,0,16);
            edge<HardEvent::MTE1_V>();
            auto srcH=reinterpret_cast<Halves>(ptr(0));
            auto mxH=reinterpret_cast<Halves>(ptr(Params));
            __VEC_SCOPE__ {
                U c128=128u; Mask m128=Reg::UpdateMask<half>(c128);
                HVec v0,v1,a0,a1,vEps;
                Reg::Duplicate(vEps,epsH,m128);
                #pragma nounroll
                for (U r=0;r<16;++r) {
                    U d=r*512;
                    Reg::LoadAlign(v0,srcH+d);     Reg::Abs(a0,v0,m128);
                    Reg::LoadAlign(v1,srcH+d+128); Reg::Abs(a1,v1,m128); Reg::Max(a0,a0,a1,m128);
                    Reg::LoadAlign(v0,srcH+d+256); Reg::Abs(a1,v0,m128); Reg::Max(a0,a0,a1,m128);
                    Reg::LoadAlign(v1,srcH+d+384); Reg::Abs(a1,v1,m128); Reg::Max(a0,a0,a1,m128);
                    Reg::Max(a0,a0,vEps,m128);
                    Reg::StoreAlign(mxH+r*128,a0,m128);
                }
            }
            vectorDone();
            BlockReduceMax<half>(h(Params+4*KiB),h(Params),16,128,1,1,8); vectorDone();
            Cast(f(Params+5*KiB),h(Params+4*KiB),RoundMode::CAST_NONE,128); vectorDone();
            BlockReduceMax<float>(f(MaxRow),f(Params+5*KiB),2,64,1,1,8); vectorDone();
            swigluQuantOut16<false,true>(0,actBase,scBase,r16,tileH);
        }
    }

    // Double-buffered MTE3 FP32 128-row scale-out (LeaveLastInFlight=true overlaps last 64 KiB MTE3 behind next A2 MTE2!):
    template<bool Strided,bool LeaveLastInFlight=false>
    __aicore__ inline void writeF32M128(U m128,GM_ADDR baseDst,U rowStride) {
        U rem=valid-m128;
        if (rem>=128) {
            scaleOutF32Sub(0,Scale,64*KiB);
            if constexpr (Strided) asyncWriteIssue<0>(baseDst+m128*rowStride,64*KiB,1024,32,rowStride-1024);
            else                   asyncWriteIssue<0>(baseDst+m128*1024,64*KiB,32768);
            scaleOutF32Sub(16*KiB,Scale+128,0);
            if constexpr (Strided) asyncWriteIssue<1>(baseDst+(m128+32)*rowStride,0,1024,32,rowStride-1024);
            else                   asyncWriteIssue<1>(baseDst+(m128+32)*1024,0,32768);
            downOutDrain<0>();
            scaleOutF32Sub(32*KiB,Scale+256,64*KiB);
            if constexpr (Strided) asyncWriteIssue<0>(baseDst+(m128+64)*rowStride,64*KiB,1024,32,rowStride-1024);
            else                   asyncWriteIssue<0>(baseDst+(m128+64)*1024,64*KiB,32768);
            downOutDrain<1>();
            scaleOutF32Sub(48*KiB,Scale+384,0);
            if constexpr (Strided) asyncWriteIssue<1>(baseDst+(m128+96)*rowStride,0,1024,32,rowStride-1024);
            else                   asyncWriteIssue<1>(baseDst+(m128+96)*1024,0,32768);
            if constexpr (!LeaveLastInFlight) { downOutDrain<0>(); downOutDrain<1>(); }
        } else {
            U nSub=(rem+31)/32;
            for (U sub=0;sub<nSub;++sub) {
                U m=m128+sub*32, live32=32;
                if (valid-m<=32) live32=valid-m;
                scaleOutF32Sub(sub*16*KiB,Scale+sub*128,64*KiB);
                if constexpr (Strided) writeNoMte2(baseDst+m*rowStride,64*KiB,1024,live32,rowStride-1024);
                else                   writeNoMte2(baseDst+m*1024,64*KiB,live32*1024);
            }
            if constexpr (LeaveLastInFlight) { downOutSet<0>(); downOutSet<1>(); }
        }
    }
    // Two W8 tiles per bank. MTE2 can fill the inactive bank while all rows
    // consume the active one. The bank is released only after its last L0B load.
    __aicore__ inline void sharedDownPrefetch(U dst,GM_ADDR src) {
        edge<HardEvent::MTE1_MTE2>();
        copy_gm_to_cbuf(cache(dst),src,0,8,1024,0,0,PAD_NONE);
        copy_gm_to_cbuf(cache(dst+256*KiB),src+256*KiB,0,1,64,0,0,PAD_NONE);
    }
    __aicore__ inline void sharedDown64Fused(U wBase,U localRow,U m64,GM_ADDR phaseBase) {
        auto cb=reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        U rowScale=104*KiB+localRow*4;
        U live0=(m64<valid) ? ((valid-m64<32u) ? (valid-m64) : 32u) : 0u;
        U live1=(m64+32u<valid) ? ((valid-m64-32u<32u) ? (valid-m64-32u) : 32u) : 0u;
        edge<HardEvent::V_MTE1>();
        w8LoadA64Span(528*KiB+(localRow/128)*65536,(localRow/64)&1u);
        load_cbuf_to_cb(cb,cache(wBase),0,128,1,0,0,inc);
        edge<HardEvent::MTE1_M>();
        w8Fire1M32_64<0>(0,0);
        w8Fire1M32_64<1>(0,1);
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
        {
            U ntLoc=0u;
            U sc0=ScBatchUb+ntLoc*1024u, sc1=sc0+512u;
            wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
            w8Drain1M32<0,false,false>();
            downOutDrain<1>();
            groupVecH<32,true,false>(0,64*KiB,sc0);
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID0);

            wait_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
            w8Drain1M32<1,false,true>();
            load_cbuf_to_cb(cb,cache(wBase+65536u),0,128,1,0,0,inc);
            edge<HardEvent::MTE1_M>();
            w8Fire1M32_64<0>(1,0);
            w8Fire1M32_64<1>(1,1);
            groupVecH<32,true,false>(16*KiB,80*KiB,sc0);
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID1);

            wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
            w8Drain1M32<0,false,false>();
            downOutDrain<0>();
            sharedDown104(0,64*KiB,sc1,rowScale,32*KiB);
            if (live0) asyncWriteIssue<0>(phaseBase+ntLoc*1024u+m64*8192u,32*KiB,1024,live0,7168);
            else       downOutSet<0>();
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID0);

            wait_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
            w8Drain1M32<1,false,true>();
            load_cbuf_to_cb(cb,cache(wBase+W8),0,128,1,0,0,inc);
            edge<HardEvent::MTE1_M>();
            w8Fire1M32_64<0>(0,0);
            w8Fire1M32_64<1>(0,1);
            sharedDown104(16*KiB,80*KiB,sc1,rowScale+128u,0);
            if (live1) asyncWriteIssue<1>(phaseBase+ntLoc*1024u+(m64+32u)*8192u,0,1024,live1,7168);
            else       downOutSet<1>();
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
        }
        // Last N tile consumes both V_FIX flags without rearming them.
        {
            U ntLoc=1u;
            U sc0=ScBatchUb+ntLoc*1024u, sc1=sc0+512u;
            wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
            w8Drain1M32<0,false,false>();
            downOutDrain<1>();
            groupVecH<32,true,false>(0,64*KiB,sc0);
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID0);

            wait_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
            w8Drain1M32<1,false,true>();
            load_cbuf_to_cb(cb,cache(wBase+W8+65536u),0,128,1,0,0,inc);
            edge<HardEvent::MTE1_M>();
            w8Fire1M32_64<0>(1,0);
            w8Fire1M32_64<1>(1,1);
            groupVecH<32,true,false>(16*KiB,80*KiB,sc0);
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID1);

            wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
            w8Drain1M32<0,false,false>();
            downOutDrain<0>();
            sharedDown104(0,64*KiB,sc1,rowScale,32*KiB);
            if (live0) asyncWriteIssue<0>(phaseBase+ntLoc*1024u+m64*8192u,32*KiB,1024,live0,7168);
            else       downOutSet<0>();

            wait_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
            w8Drain1M32<1,false,true>();
            sharedDown104(16*KiB,80*KiB,sc1,rowScale+128u,0);
            if (live1) asyncWriteIssue<1>(phaseBase+ntLoc*1024u+(m64+32u)*8192u,0,1024,live1,7168);
            else       downOutSet<1>();
        }
    }
    __aicore__ inline void sharedDownBank(U base,U n128,U pair) {
        U wBase=(pair&1u)*2*W8;
        pull(ScBatchUb,wBase+131072,1024,2,W8-1024);
        for (U localRow=0;localRow<n128*128;localRow+=64) {
            if (base+localRow>=valid) break;
            sharedDown64Fused(wBase,localRow,base+localRow,work+Phase+pair*2048u);
        }
    }
    template<U Id=0> __aicore__ inline void a2S1Signal() { set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID6); }
    template<U Id=0> __aicore__ inline void a2S1Acquire() { wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID6); }
    template<U Id=0> __aicore__ inline void a2S1Release() { set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID6); }
    template<U Id=0> __aicore__ inline void a2S1WaitFree() { wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID6); }
    template<U Mode>
    __aicore__ inline void w8Pipe4M32RingStep(U st,U pan01,U pan23,U wBase,U wStride,U scBase) {
        auto cb=reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        U g=st&1u, nSt=st+1u, nKs=nSt>>1u, nG=nSt&1u;
        U scOff=scBase+st*512u;
        bool init=(Mode==0 && st==0);
        vFixWait<0>();
        w8Drain1M32<0,true,false>();
        symW4WaitFixM<0>();
        w8Fire1M32<0>(g,2);
        if (init) groupVecH<32,true,false>(0*16*KiB,64*KiB,scOff);
        else      groupVecH<32,false,false>(0*16*KiB,64*KiB,scOff);
        vFixSet<0>();

        vFixWait<1>();
        w8Drain1M32<1,true,false>();
        symW4WaitFixM<1>();
        w8Fire1M32<1>(g,3);
        if (init) groupVecH<32,true,false>(1*16*KiB,80*KiB,scOff);
        else      groupVecH<32,false,false>(1*16*KiB,80*KiB,scOff);
        vFixSet<1>();

        vFixWait<0>();
        w8Drain1M32<0,false,false>();
        if (init) groupVecH<32,true,false>(2*16*KiB,64*KiB,scOff);
        else      groupVecH<32,false,false>(2*16*KiB,64*KiB,scOff);
        vFixSet<0>();

        vFixWait<1>();
        w8Drain1M32<1,false,true>();
        if constexpr (Mode==1) {
            w8LoadA128Span(pan01+65536u);
            mte1Release<0>();
        } else if constexpr (Mode==2) {
            w8LoadA128Span(pan01+65536u);
            mte1Release<1>();
        } else if constexpr (Mode==3) {
            a2S1Acquire();
            w8LoadA128Span(pan23);
        } else if constexpr (Mode==4) {
            w8LoadA128Span(pan23+65536u);
            a2S1Release();
        }
        load_cbuf_to_cb(cb,cache(wBase+nKs*wStride+nG*65536u),0,128,1,0,0,inc);
        edge<HardEvent::MTE1_M>();
        w8Fire1M32<0>(nG,0);
        w8Fire1M32<1>(nG,1);
        if (init) groupVecH<32,true,false>(3*16*KiB,80*KiB,scOff);
        else      groupVecH<32,false,false>(3*16*KiB,80*KiB,scOff);
        vFixSet<1>();
    }
    template<bool FuseFinalH,bool DrainOnlyEv4,bool RelEv2>
    __aicore__ inline void w8Pipe4M32Ring(U pan01,U pan23,U wBase,U wStride,U scBase,U rowScHOff=ScaleH) {
        auto cb=reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        edge<HardEvent::V_MTE1>();
        w8LoadA128Span(pan01);
        load_cbuf_to_cb(cb,cache(wBase),0,128,1,0,0,inc);
        edge<HardEvent::MTE1_M>();
        w8Fire1M32<0>(0,0);
        w8Fire1M32<1>(0,1);
        downOutDrain<0>();
        if constexpr (!DrainOnlyEv4) downOutDrain<1>();
        vFixSet<0>();
        vFixSet<1>();
        w8Pipe4M32RingStep<0>(0u,pan01,pan23,wBase,wStride,scBase);
        w8Pipe4M32RingStep<RelEv2 ? 1u : 2u>(1u,pan01,pan23,wBase,wStride,scBase);
        w8Pipe4M32RingStep<5>(2u,pan01,pan23,wBase,wStride,scBase);
        w8Pipe4M32RingStep<3>(3u,pan01,pan23,wBase,wStride,scBase);
        w8Pipe4M32RingStep<5>(4u,pan01,pan23,wBase,wStride,scBase);
        w8Pipe4M32RingStep<4>(5u,pan01,pan23,wBase,wStride,scBase);
        w8Pipe4M32RingStep<5>(6u,pan01,pan23,wBase,wStride,scBase);
        {
            U scOff=scBase+7u*512u;
            vFixWait<0>();
            w8Drain1M32<0,true,false>();
            symW4WaitFixM<0>();
            w8Fire1M32<0>(1u,2u);
            sharedFinal104<32,false,FuseFinalH>(0*16*KiB,64*KiB,scOff,rowScHOff+0*64u);
            vFixSet<0>();

            vFixWait<1>();
            w8Drain1M32<1,true,false>();
            symW4WaitFixM<1>();
            w8Fire1M32<1>(1u,3u);
            sharedFinal104<32,false,FuseFinalH>(1*16*KiB,80*KiB,scOff,rowScHOff+1*64u);
            vFixSet<1>();

            vFixWait<0>();
            w8Drain1M32<0,false,false>();
            sharedFinal104<32,false,FuseFinalH>(2*16*KiB,64*KiB,scOff,rowScHOff+2*64u);

            vFixWait<1>();
            w8Drain1M32<1,false,true>();
            sharedFinal104<32,false,FuseFinalH>(3*16*KiB,80*KiB,scOff,rowScHOff+3*64u);
        }
    }
    // Paired 256-row A2-ring helper (0 MTE2 A2 wait stalls, 100% G4 static CFG-join & lexical-event clean!):
    template<bool IsGu>
    __aicore__ inline void sharedA2Ring256Loop(U full256,U scL1,GM_ADDR dstBase) {
        constexpr U A2S0=528*KiB, A2S1=656*KiB, A2S2=784*KiB;
        edge<HardEvent::MTE1_MTE2>();
        copy_gm_to_cbuf(cache(A2S0),      work+nz(A2,0,0),  0,2,1024,0,0,PAD_NONE);
        copy_gm_to_cbuf(cache(A2S0+65536),work+nz(A2,0,512),0,2,1024,0,0,PAD_NONE);
        mte2Signal<0>();
        mte1Release<1>();
        a2S1Release();
        for (U m256=0;m256+256u<full256;m256+=256u) {
            if constexpr (IsGu) pull(ScaleH,scL1+m256*2u,256);
            mte2Acquire<0>();
            a2S1WaitFree();
            copy_gm_to_cbuf(cache(A2S1),      work+nz(A2,m256,1024),0,2,1024,0,0,PAD_NONE);
            copy_gm_to_cbuf(cache(A2S1+65536),work+nz(A2,m256,1536),0,2,1024,0,0,PAD_NONE);
            a2S1Signal();
            mte1WaitFree<1>();
            copy_gm_to_cbuf(cache(A2S2),      work+nz(A2,m256+128u,0),  0,2,1024,0,0,PAD_NONE);
            copy_gm_to_cbuf(cache(A2S2+65536),work+nz(A2,m256+128u,512),0,2,1024,0,0,PAD_NONE);
            mte2Signal<1>();
            if constexpr (IsGu) {
                w8Pipe4M32Ring<true,true,true>(A2S0,A2S1,0,W8,ScBatchUb,ScaleH);
                asyncWriteIssue<0>(dstBase+m256*512u,0,32768,2);
            } else {
                w8Pipe4M32Ring<false,false,true>(A2S0,A2S1,0,W8,ScBatchUb);
                pull(Scale,scL1+m256*4u,512);
                writeF32M128<false,true>(m256,dstBase,1024);
            }

            if constexpr (IsGu) pull(ScaleH,scL1+(m256+128u)*2u,256);
            mte2Acquire<1>();
            a2S1WaitFree();
            copy_gm_to_cbuf(cache(A2S1),      work+nz(A2,m256+128u,1024),0,2,1024,0,0,PAD_NONE);
            copy_gm_to_cbuf(cache(A2S1+65536),work+nz(A2,m256+128u,1536),0,2,1024,0,0,PAD_NONE);
            a2S1Signal();
            mte1WaitFree<0>();
            copy_gm_to_cbuf(cache(A2S0),      work+nz(A2,m256+256u,0),  0,2,1024,0,0,PAD_NONE);
            copy_gm_to_cbuf(cache(A2S0+65536),work+nz(A2,m256+256u,512),0,2,1024,0,0,PAD_NONE);
            mte2Signal<0>();
            if constexpr (IsGu) {
                w8Pipe4M32Ring<true,true,false>(A2S2,A2S1,0,W8,ScBatchUb,ScaleH);
                asyncWriteIssue<0>(dstBase+(m256+128u)*512u,0,32768,2);
            } else {
                w8Pipe4M32Ring<false,false,false>(A2S2,A2S1,0,W8,ScBatchUb);
                pull(Scale,scL1+(m256+128u)*4u,512);
                writeF32M128<false,true>(m256+128u,dstBase,1024);
            }
        }
        // Peeled final pair [full256-256, full256):
        {
            U m256=full256-256u;
            if constexpr (IsGu) pull(ScaleH,scL1+m256*2u,256);
            mte2Acquire<0>();
            a2S1WaitFree();
            copy_gm_to_cbuf(cache(A2S1),      work+nz(A2,m256,1024),0,2,1024,0,0,PAD_NONE);
            copy_gm_to_cbuf(cache(A2S1+65536),work+nz(A2,m256,1536),0,2,1024,0,0,PAD_NONE);
            a2S1Signal();
            mte1WaitFree<1>();
            copy_gm_to_cbuf(cache(A2S2),      work+nz(A2,m256+128u,0),  0,2,1024,0,0,PAD_NONE);
            copy_gm_to_cbuf(cache(A2S2+65536),work+nz(A2,m256+128u,512),0,2,1024,0,0,PAD_NONE);
            mte2Signal<1>();
            if constexpr (IsGu) {
                w8Pipe4M32Ring<true,true,true>(A2S0,A2S1,0,W8,ScBatchUb,ScaleH);
                asyncWriteIssue<0>(dstBase+m256*512u,0,32768,2);
            } else {
                w8Pipe4M32Ring<false,false,true>(A2S0,A2S1,0,W8,ScBatchUb);
                pull(Scale,scL1+m256*4u,512);
                writeF32M128<false,true>(m256,dstBase,1024);
            }

            if constexpr (IsGu) pull(ScaleH,scL1+(m256+128u)*2u,256);
            mte2Acquire<1>();
            a2S1WaitFree();
            copy_gm_to_cbuf(cache(A2S1),      work+nz(A2,m256+128u,1024),0,2,1024,0,0,PAD_NONE);
            copy_gm_to_cbuf(cache(A2S1+65536),work+nz(A2,m256+128u,1536),0,2,1024,0,0,PAD_NONE);
            a2S1Signal();
            if constexpr (IsGu) {
                w8Pipe4M32Ring<true,true,false>(A2S2,A2S1,0,W8,ScBatchUb,ScaleH);
                asyncWriteIssue<0>(dstBase+(m256+128u)*512u,0,32768,2);
            } else {
                w8Pipe4M32Ring<false,false,false>(A2S2,A2S1,0,W8,ScBatchUb);
                pull(Scale,scL1+(m256+128u)*4u,512);
                writeF32M128<false,true>(m256+128u,dstBase,1024);
            }
        }
        mte1WaitFree<0>();
        mte1WaitFree<1>();
        a2S1WaitFree();
    }
    // Wave-8 Ultra-Fast W8_G256 sharedAll (mode: 0=router+shared, 1=routerOnly, 2=sharedOnly):
    // - 3-slot overlapped A2 L1 ring (0 MTE2 A2 wait stalls across m256 pairs in router & shared_gu!)
    // - Double-buffered 16-row sharedSwiglu128ToL1 (overlaps 8 MiB ResGu GM MTE2 behind silu4H+quant!)
    // - 4-pipe fused sharedDown64Fused (overlaps Cube + FIX + V(dequant+F32+scale) + strided MTE3!)
    __aicore__ __attribute__((noinline)) void sharedAll(U gu,U downW,U router,U mode=0) {
        constexpr U ShActL1=528*KiB, ShScL1=976*KiB, RtrS2HL1=968*KiB, RtrS2L1=976*KiB, ShGateL1=992*KiB;
        // The A2 ring and both RtrS2 regions are dead before SwiGLU starts.
        static_assert(4*W8<=ShActL1 && ShActL1+7*65536<=ShScL1 && ShScL1+7*512<=ShGateL1);
        U full256=valid&~255u;
        ingress(RtrS2L1,work+S2,padded*4);
        if (mode!=2) {
            ingress(0,bank+router,4*W8);
            pull(ScBatchUb,131072,1024,4,W8-1024);
            downOutSet<0>(); downOutSet<1>();
            if (full256) sharedA2Ring256Loop<false>(full256,RtrS2L1,work+Router);
            for (U m128=full256;m128<valid;m128+=128) {
                w8Run4SpanAsyncM32<true,false,false>(A2,m128,0,true);
                pull(Scale,RtrS2L1+m128*4,512);
                writeF32M128<false,true>(m128,work+Router,1024);
            }
            downOutDrain<0>(); downOutDrain<1>();
            edge<HardEvent::MTE3_MTE2>();
            if (mode==1) return;
        }
        // Pre-cast all padded S2 scales to FP16 ONCE into RtrS2HL1 (8 KiB) for fused FuseFinalH shared_gu!
        pull(0,RtrS2L1,padded*4);
        Cast(h(16*KiB),f(0),RoundMode::CAST_RINT,padded); vectorDone();
        push(RtrS2HL1,16*KiB,padded*2);
        ingress(ShGateL1,work+Gate,padded*4);

        // nt-outer shared_gu: loads each 516 KiB weight tile ONCE per layer (4x) + 3-slot A2 ring (0 MTE2 stalls!)
        for (U nt=0;nt<4;++nt) {
            ingress(0,bank+gu+nt*4*W8,4*W8);
            pull(ScBatchUb,131072,1024,4,W8-1024);
            downOutSet<0>();
            if (full256) sharedA2Ring256Loop<true>(full256,RtrS2HL1,work+ResGu+nt*2*MiB);
            for (U m128=full256;m128<valid;m128+=128) {
                pull(ScaleH,RtrS2HL1+m128*2,256);
                w8Run4SpanAsyncM32<true,true,true>(A2,m128,0,true,ScaleH);
                U rem=valid-m128;
                if (rem<128) {
                    fill(rem*512,0.f,(128-rem)*128);
                }
                asyncWriteIssue<0>(work+ResGu+nt*2*MiB+m128*512,0,32768,2);
            }
            downOutDrain<0>();
        }
        edge<HardEvent::MTE3_MTE2>();

        for (U base=0;base<valid;base+=896) {
            U n128=valid-base<896 ? (valid-base+127)/128 : 7;
            for (U h128=0;h128<n128;++h128)
                sharedSwiglu128ToL1(base+h128*128,ShActL1+h128*65536,ShScL1+h128*512);

            sharedDownPrefetch(0,bank+downW);
            // Keep the gated scales in UB [104,108) across all four bank visits.
            pull(104*KiB,ShScL1,n128*512);
            pull(108*KiB,ShGateL1+base*4,n128*512);
            Mul(f(104*KiB),f(104*KiB),f(108*KiB),n128*128); vectorDone();
            downOutSet<0>(); downOutSet<1>();
            #pragma nounroll
            for (U pair=0;pair<4;++pair) {
                edge<HardEvent::MTE2_MTE1>();
                if (pair<3) sharedDownPrefetch(((pair+1)&1u)*2*W8,bank+downW+(pair+1)*2*W8);
                sharedDownBank(base,n128,pair);
            }
            downOutDrain<0>(); downOutDrain<1>();
        }
        edge<HardEvent::MTE3_MTE2>();
    }
