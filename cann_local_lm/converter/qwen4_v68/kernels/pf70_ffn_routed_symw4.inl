    // ========================================================================
    // Shared Routed Helpers + Zero-Bubble 1-Group Ping-Pong M=64 Engine
    // ========================================================================
    __aicore__ inline void inputScales(U first,U height,U scHDst=ScaleH) {
        if (height<64) fill(Params,0,256);
        read(Params,work+Meta+(5776+64*opt1)*KiB+first*16,height*16);
        auto records=fp(Params);
        auto dstH=reinterpret_cast<Halves>(ptr(scHDst));
        __VEC_SCOPE__ {
            U n=64u; Mask m=Reg::UpdateMask<float>(n); I idx; F v; HVec hv;
            Reg::Arange<int32_t>(idx,0); Reg::Muls(idx,idx,4,m); Reg::Adds(idx,idx,3,m);
            Reg::Gather(v,records,(Index&)idx,m);
            Reg::Cast<half,float,PackF32ToF16Ffn>(hv,v,m);
            Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(dstH,hv,m);
        }
        vectorDone();
    }
    // Async UB-resident FP16 row-scale prefetch for extent<=1024 (overlaps GM read behind RI/W3/MTail MTE2!):
    __aicore__ inline void inputScalesAsyncStart(U first,U extent) {
        if (extent&63u) fill(Params+(extent&~63u)*16u,0.f,256u);
        edge<HardEvent::V_MTE2>();
        copy_gm_to_ubuf(ptr(Params),work+Meta+(5776+64*opt1)*KiB+first*16u,0,1,extent/2u,0,0);
        SetFlag<HardEvent::MTE2_V>(3);
    }
    __aicore__ inline void inputScalesAsyncFinish(U extent,U dstUb=CacheSc) {
        WaitFlag<HardEvent::MTE2_V>(3);
        U blocks=(extent+63u)>>6u;
        auto records=fp(Params);
        auto dstH=reinterpret_cast<Halves>(ptr(dstUb));
        __VEC_SCOPE__ {
            U n=64u; Mask m=Reg::UpdateMask<float>(n); I idx; F v; HVec hv;
            Reg::Arange<int32_t>(idx,0); Reg::Muls(idx,idx,4,m); Reg::Adds(idx,idx,3,m);
            #pragma nounroll
            for (U b=0;b<blocks;++b) {
                Reg::Gather(v,records+b*256u,(Index&)idx,m);
                Reg::Cast<half,float,PackF32ToF16Ffn>(hv,v,m);
                Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(dstH+b*64u,hv,m);
            }
        }
        vectorDone();
    }
    // Single-burst UB-resident FP16 row-scale loader into CacheSc[122K..126K) (up to 2048 rows, ZERO ScL1 traffic!):
    __aicore__ inline void inputScalesBatch(U first,U extent,U dstUb=CacheSc) {
        for (U cOff=0;cOff<extent;cOff+=512u) {
            U cLen=extent-cOff<512u ? (extent-cOff) : 512u;
            U blocks=(cLen+63u)>>6u;
            if (cLen&63u) fill(Params+(blocks-1u)*1024u,0,256);
            read(Params,work+Meta+(5776+64*opt1)*KiB+(first+cOff)*16u,cLen*16u);
            auto records=fp(Params);
            auto dstH=reinterpret_cast<Halves>(ptr(dstUb+cOff*2u));
            __VEC_SCOPE__ {
                U n=64u; Mask m=Reg::UpdateMask<float>(n); I idx; F v; HVec hv;
                Reg::Arange<int32_t>(idx,0); Reg::Muls(idx,idx,4,m); Reg::Adds(idx,idx,3,m);
                #pragma nounroll
                for (U b=0;b<blocks;++b) {
                    Reg::Gather(v,records+b*256u,(Index&)idx,m);
                    Reg::Cast<half,float,PackF32ToF16Ffn>(hv,v,m);
                    Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(dstH+b*64u,hv,m);
                }
            }
            vectorDone();
        }
    }
    __aicore__ inline void pullSymW4Scales(U wb) {
        pull(ScBatchUb+0*2048,wb+0*W4+131072+0*2048,2048);
        pull(ScBatchUb+1*2048,wb+0*W4+131072+1*2048,2048);
        pull(ScBatchUb+2*2048,wb+1*W4+131072+0*2048,2048);
        pull(ScBatchUb+3*2048,wb+1*W4+131072+1*2048,2048);
    }
    template<U H,U pitch16,U Ks>
    __aicore__ inline void guKsStepSmall(U actL1,U spanBytes,U row16,U wb,U accHOff,U rowScUb=ScaleH) {
        if constexpr (Ks==0) symW4LaunchCube<H>(actL1,pitch16,row16,wb,true,true);
        symW4DrainFix<H>();
        if constexpr (Ks<3) {
            constexpr U nks=Ks+1;
            symW4LaunchCube<H>(actL1+nks*spanBytes,pitch16,row16,wb+(nks/2)*W4+(nks%2)*65536,true,false);
            symW4Vec<H,Ks==0,false>(ScBatchUb+Ks*2048,rowScUb+row16*32,accHOff,accHOff);
            edgeVFix();
        } else {
            symW4Vec<H,false,true>(ScBatchUb+3*2048,rowScUb+row16*32,accHOff,accHOff);
        }
    }
    template<U height,bool FuseSwigluL1=false>
    __aicore__ inline void guTileFast(U actL1,U wb,U dstL1OrGm,bool toGm,U rowScUb=ScaleH) {
        constexpr U pitch16=height/16, spanBytes=height*512;
        if constexpr (height==16) {
            guKsStepSmall<16,pitch16,0>(actL1,spanBytes,0,wb,0,rowScUb);
            guKsStepSmall<16,pitch16,1>(actL1,spanBytes,0,wb,0,rowScUb);
            guKsStepSmall<16,pitch16,2>(actL1,spanBytes,0,wb,0,rowScUb);
            guKsStepSmall<16,pitch16,3>(actL1,spanBytes,0,wb,0,rowScUb);
        } else if constexpr (height==32) {
            gu4GrpKsSpan32<0>(actL1,wb,ScBatchUb,rowScUb);
        } else if constexpr (height==48) {
            guKsStepSmall<32,pitch16,0>(actL1,spanBytes,0,wb,0,rowScUb);
            guKsStepSmall<32,pitch16,1>(actL1,spanBytes,0,wb,0,rowScUb);
            guKsStepSmall<32,pitch16,2>(actL1,spanBytes,0,wb,0,rowScUb);
            guKsStepSmall<32,pitch16,3>(actL1,spanBytes,0,wb,0,rowScUb);
            guKsStepSmall<16,pitch16,0>(actL1,spanBytes,2,wb,16*KiB,rowScUb);
            guKsStepSmall<16,pitch16,1>(actL1,spanBytes,2,wb,16*KiB,rowScUb);
            guKsStepSmall<16,pitch16,2>(actL1,spanBytes,2,wb,16*KiB,rowScUb);
            guKsStepSmall<16,pitch16,3>(actL1,spanBytes,2,wb,16*KiB,rowScUb);
        } else {
            gu4GrpLoop64<true,false,false,W4,true,true,FuseSwigluL1>(actL1,wb,ScBatchUb,rowScUb,nullptr,dstL1OrGm);
        }
        if constexpr (FuseSwigluL1) {
            if constexpr (height!=64) pull(32*KiB,dstL1OrGm,height*512);
            swigluHalf256<height>(32*KiB,0);
            push(dstL1OrGm,0,height*512);
        } else {
            if (toGm) writeNoMte2(work+dstL1OrGm,0,height*512);
            else push(dstL1OrGm,0,height*512);
        }
    }
    template<bool WaitPrevMte3>
    __aicore__ inline void guTile64AsyncGm(U actL1,U wb,U dstGm,U rowScUb=ScaleH) {
        gu4GrpLoop64<true,WaitPrevMte3,true,W4,true>(actL1,wb,ScBatchUb,rowScUb,work+dstGm);
    }

    template<U H,U pitch16,U NtLoc>
    __aicore__ inline void downStepSmall(U actL1,U first,U wb,U ntBase,GM_ADDR outBase) {
        constexpr U Slot=NtLoc&1u;
        if constexpr (NtLoc==0) symW4LaunchCube<H>(actL1,pitch16,0,wb,true,true);
        symW4DrainFix<H>();
        if constexpr (NtLoc<3) {
            constexpr U nLoc=NtLoc+1;
            symW4LaunchCube<H>(actL1,pitch16,0,wb+(nLoc/2)*W4+(nLoc%2)*65536,true,false);
        }
        if constexpr (NtLoc>=2) downOutDrain<Slot>();
        symW4Vec<H,true,true>(ScBatchUb+NtLoc*2048,ScaleH,Slot*16*KiB);
        downOutIssue<Slot>(outBase+first*4096+(ntBase+NtLoc)*512,H);
        if constexpr (NtLoc<3) edgeVFix();
        else { downOutDrain<0>(); downOutDrain<1>(); }
    }
    template<U NtLoc>
    __aicore__ inline void downStep48(U actL1,U first,U wb,U ntBase,GM_ADDR outBase) {
        if constexpr (NtLoc==0) symW4LaunchCube<32>(actL1,3,0,wb,true,true);
        symW4DrainFix<32>();
        symW4LaunchCube<16>(actL1,3,2,0,false,false);
        if constexpr (NtLoc>0) downOutDrain<0>();
        symW4Vec<32,true,true>(ScBatchUb+NtLoc*2048,ScaleH,0);
        downOutIssue<0>(outBase+first*4096+(ntBase+NtLoc)*512,32);
        edgeVFix();

        symW4DrainFix<16>();
        if constexpr (NtLoc<3) {
            constexpr U nLoc=NtLoc+1;
            symW4LaunchCube<32>(actL1,3,0,wb+(nLoc/2)*W4+(nLoc%2)*65536,true,false);
        }
        if constexpr (NtLoc>0) downOutDrain<1>();
        symW4Vec<16,true,true>(ScBatchUb+NtLoc*2048,ScaleH+64,16*KiB);
        downOutIssue<1>(outBase+(first+32)*4096+(ntBase+NtLoc)*512,16);
        if constexpr (NtLoc<3) edgeVFix();
        else { downOutDrain<0>(); downOutDrain<1>(); }
    }
    template<U height>
    __aicore__ inline void downHalfTile(U actL1,U first,U wb,U ntBase) {
        GM_ADDR outBase=work+(fnBankMiB+16*opt1)*MiB;
        if constexpr (height==16) {
            downStepSmall<16,1,0>(actL1,first,wb,ntBase,outBase);
            downStepSmall<16,1,1>(actL1,first,wb,ntBase,outBase);
            downStepSmall<16,1,2>(actL1,first,wb,ntBase,outBase);
            downStepSmall<16,1,3>(actL1,first,wb,ntBase,outBase);
        } else if constexpr (height==32) {
            auto ca=reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
            edge<HardEvent::V_MTE1>();
            for (U sub=0;sub<2;++sub)
                for (U g=0;g<4;++g)
                    load_cbuf_to_ca(ca+(sub*4+g)*2048,cache(actL1+(g*8+sub)*512),0,4,2,0,0,inc);
            for (U ntLoc=0;ntLoc<4;++ntLoc) {
                if (ntLoc>0) edge<HardEvent::V_MTE1>();
                symW4LoadB(wb+(ntLoc/2)*W4+(ntLoc%2)*65536);
                edge<HardEvent::MTE1_M>();
                down4GrpStepRec<0,2>(ScBatchUb+ntLoc*2048,ScaleH,outBase+first*4096+(ntBase+ntLoc)*512);
            }
        } else {
            downStep48<0>(actL1,first,wb,ntBase,outBase); downStep48<1>(actL1,first,wb,ntBase,outBase);
            downStep48<2>(actL1,first,wb,ntBase,outBase); downStep48<3>(actL1,first,wb,ntBase,outBase);
        }
    }
    // 2x-unrolled zero-stall M_Down += 0.125*S shift in UB (pairs with centered q_s4 = q_u3 - 4!):
    __aicore__ __attribute__((always_inline)) inline void w3ShiftMDownInUb(U mUb,U sUb,U nHalf) {
        auto mH=reinterpret_cast<Halves>(ptr(mUb));
        auto sH=reinterpret_cast<Halves>(ptr(sUb));
        half c0125=static_cast<half>(0.125f);
        __VEC_SCOPE__ {
            U c128=128u; Mask m128=Reg::UpdateMask<half>(c128);
            HVec m0,m1,s0,s1;
            #pragma nounroll
            for (U i=0;i<nHalf;i+=256) {
                Reg::LoadAlign(m0,mH+i);      Reg::LoadAlign(s0,sH+i);
                Reg::LoadAlign(m1,mH+i+128u); Reg::LoadAlign(s1,sH+i+128u);
#if defined(ASCENDC_MODULE_OPERATOR_H)
                Reg::Axpy(m0,s0,c0125,m128);  Reg::Axpy(m1,s1,c0125,m128);
#else
                Reg::Muls(s0,s0,c0125,m128);  Reg::Muls(s1,s1,c0125,m128);
                Reg::Add(m0,m0,s0,m128);      Reg::Add(m1,m1,s1,m128);
#endif
                Reg::StoreAlign(mH+i,m0,m128);Reg::StoreAlign(mH+i+128u,m1,m128);
            }
        }
        vectorDone();
    }
    // Fast 128-wide uint16_t VGATHER2.b16 M_Down packer (ZERO Casts, ZERO VCMP.s16, ZERO scalar SetValue, 4x faster!):
    __aicore__ __attribute__((always_inline)) inline void w3PackMDown4Tiles(U ntBase,U mTailL1,U dstL1) {
        pull(0,mTailL1+32768u+ntBase*2048u,8192);
        w3ShiftMDownInUb(0,ScBatchUb,4096);
        auto src16=reinterpret_cast<__ubuf__ uint16_t*>(ptr(0));
        auto dst16=reinterpret_cast<__ubuf__ int16_t*>(ptr(16*KiB));
        __VEC_SCOPE__ {
            U c128=128u; Mask m128=Reg::UpdateMask<int16_t>(c128);
            Reg::RegTensor<int16_t> lane,rn,g,m15,m3,idx,km,w0,w1,w2,w3;
            Reg::RegTensor<uint16_t> v0,v1,v2,v3;
            Reg::Arange<int16_t>(lane,int16_t(0));
            Reg::ShiftRights(rn,lane,int16_t(4),m128);
            Reg::Duplicate(m15,int16_t(15),m128); Reg::And(g,lane,m15,m128);
            Reg::Duplicate(m3,int16_t(3),m128);   Reg::And(idx,g,m3,m128);
            Reg::Muls(idx,idx,int16_t(256),m128); Reg::Add(idx,idx,rn,m128);
            Reg::Adds(km,g,int16_t(-4),m128);     Reg::ShiftRights(km,km,int16_t(15),m128);
            #pragma nounroll
            for (U n8=0;n8<32;++n8) {
                Reg::Gather(v0,src16+0*1024+n8*8,(Reg::RegTensor<uint16_t>&)idx,m128);
                Reg::Gather(v1,src16+1*1024+n8*8,(Reg::RegTensor<uint16_t>&)idx,m128);
                Reg::Gather(v2,src16+2*1024+n8*8,(Reg::RegTensor<uint16_t>&)idx,m128);
                Reg::Gather(v3,src16+3*1024+n8*8,(Reg::RegTensor<uint16_t>&)idx,m128);
                Reg::And(w0,(Reg::RegTensor<int16_t>&)v0,km,m128); Reg::StoreAlign(dst16+0*4096+n8*128,w0,m128);
                Reg::And(w1,(Reg::RegTensor<int16_t>&)v1,km,m128); Reg::StoreAlign(dst16+1*4096+n8*128,w1,m128);
                Reg::And(w2,(Reg::RegTensor<int16_t>&)v2,km,m128); Reg::StoreAlign(dst16+2*4096+n8*128,w2,m128);
                Reg::And(w3,(Reg::RegTensor<int16_t>&)v3,km,m128); Reg::StoreAlign(dst16+3*4096+n8*128,w3,m128);
            }
        }
        vectorDone();
        push(dstL1,16*KiB,32768);
    }
    // Broadcast-scale routed down dequant (DIST_BRC_B16 instead of scalar rowScH[r]!)
    template<U H=16,bool Init=true,bool FuseFinal=false>
    __aicore__ inline void downVec105(U scHOff,U rowScHOff=ScaleH,U outHOff=0,U accHOff=0,U fixBase=32*KiB) {
        static_assert(H==16 || H==32);
        constexpr U elems=H*256;
        auto accH=reinterpret_cast<Halves>(ptr(accHOff));
        auto fixH=reinterpret_cast<Halves>(ptr(fixBase));
        auto scH=reinterpret_cast<Halves>(ptr(scHOff));
        auto rowScH=reinterpret_cast<Halves>(ptr(rowScHOff));
        auto outH=reinterpret_cast<Halves>(ptr(outHOff));
        __VEC_SCOPE__ {
            U c128=128u; Mask m128=Reg::UpdateMask<half>(c128);
            Reg::RegTensor<half> s0a,s0b,s1a,s1b,s2a,s2b,s3a,s3b;
            Reg::RegTensor<half> p0,p1,p2,p3,q0,q1,q2,q3,a0,a1,a2,a3;
            Reg::LoadAlign(s0a,scH+0*256); Reg::LoadAlign(s0b,scH+0*256+128);
            Reg::LoadAlign(s1a,scH+1*256); Reg::LoadAlign(s1b,scH+1*256+128);
            Reg::LoadAlign(s2a,scH+2*256); Reg::LoadAlign(s2b,scH+2*256+128);
            Reg::LoadAlign(s3a,scH+3*256); Reg::LoadAlign(s3b,scH+3*256+128);
            #pragma nounroll
            for (U r=0;r<H;r+=2) {
                U i0=r*256, i1=(r+1)*256;
                if constexpr (Init) {
                    Reg::LoadAlign(p0,fixH+0*elems+i0);     Reg::LoadAlign(p1,fixH+0*elems+i0+128);
                    Reg::LoadAlign(p2,fixH+0*elems+i1);     Reg::LoadAlign(p3,fixH+0*elems+i1+128);
                    Reg::LoadAlign(q0,fixH+1*elems+i0);     Reg::Mul(a0,p0,s0a,m128);
                    Reg::LoadAlign(q1,fixH+1*elems+i0+128); Reg::Mul(a1,p1,s0b,m128);
                    Reg::LoadAlign(q2,fixH+1*elems+i1);     Reg::Mul(a2,p2,s0a,m128);
                    Reg::LoadAlign(q3,fixH+1*elems+i1+128); Reg::Mul(a3,p3,s0b,m128);
                } else {
                    Reg::LoadAlign(a0,accH+i0);             Reg::LoadAlign(a1,accH+i0+128);
                    Reg::LoadAlign(a2,accH+i1);             Reg::LoadAlign(a3,accH+i1+128);
                    Reg::LoadAlign(p0,fixH+0*elems+i0);     Reg::LoadAlign(p1,fixH+0*elems+i0+128);
                    Reg::LoadAlign(p2,fixH+0*elems+i1);     Reg::LoadAlign(p3,fixH+0*elems+i1+128);
                    Reg::LoadAlign(q0,fixH+1*elems+i0);     Reg::Mula(a0,p0,s0a,m128);
                    Reg::LoadAlign(q1,fixH+1*elems+i0+128); Reg::Mula(a1,p1,s0b,m128);
                    Reg::LoadAlign(q2,fixH+1*elems+i1);     Reg::Mula(a2,p2,s0a,m128);
                    Reg::LoadAlign(q3,fixH+1*elems+i1+128); Reg::Mula(a3,p3,s0b,m128);
                }
                Reg::LoadAlign(p0,fixH+2*elems+i0);     Reg::Mula(a0,q0,s1a,m128);
                Reg::LoadAlign(p1,fixH+2*elems+i0+128); Reg::Mula(a1,q1,s1b,m128);
                Reg::LoadAlign(p2,fixH+2*elems+i1);     Reg::Mula(a2,q2,s1a,m128);
                Reg::LoadAlign(p3,fixH+2*elems+i1+128); Reg::Mula(a3,q3,s1b,m128);
                Reg::LoadAlign(q0,fixH+3*elems+i0);     Reg::Mula(a0,p0,s2a,m128);
                Reg::LoadAlign(q1,fixH+3*elems+i0+128); Reg::Mula(a1,p1,s2b,m128);
                Reg::LoadAlign(q2,fixH+3*elems+i1);     Reg::Mula(a2,p2,s2a,m128);
                Reg::LoadAlign(q3,fixH+3*elems+i1+128); Reg::Mula(a3,p3,s2b,m128);
                Reg::Mula(a0,q0,s3a,m128); Reg::Mula(a1,q1,s3b,m128);
                Reg::Mula(a2,q2,s3a,m128); Reg::Mula(a3,q3,s3b,m128);
                if constexpr (FuseFinal) {
                    HVec rs0,rs1;
                    Reg::LoadAlign<half,Reg::LoadDist::DIST_BRC_B16>(rs0,rowScH+r);
                    Reg::LoadAlign<half,Reg::LoadDist::DIST_BRC_B16>(rs1,rowScH+r+1);
                    Reg::Mul(a0,a0,rs0,m128); Reg::Mul(a1,a1,rs0,m128);
                    Reg::Mul(a2,a2,rs1,m128); Reg::Mul(a3,a3,rs1,m128);
                    Reg::StoreAlign(outH+i0,a0,m128); Reg::StoreAlign(outH+i0+128,a1,m128);
                    Reg::StoreAlign(outH+i1,a2,m128); Reg::StoreAlign(outH+i1+128,a3,m128);
                } else {
                    Reg::StoreAlign(accH+i0,a0,m128); Reg::StoreAlign(accH+i0+128,a1,m128);
                    Reg::StoreAlign(accH+i1,a2,m128); Reg::StoreAlign(accH+i1+128,a3,m128);
                }
            }
        }
        vectorDone();
    }
    // Broadcast-scale W3 Down small-row/tail dequant (DIST_BRC_B16, zero scalar UB loads!)
    template<U H=16>
    __aicore__ inline void tail108(U scHOff,U mDownUb,U gsumUb,U rowScHOff,U outHOff,U fixBase=32*KiB) {
        static_assert(H==16 || H==32);
        constexpr U elems=H*256;
        auto fixH=reinterpret_cast<Halves>(ptr(fixBase));
        auto scH=reinterpret_cast<Halves>(ptr(scHOff));
        auto mH=reinterpret_cast<Halves>(ptr(mDownUb));
        auto gsH=reinterpret_cast<Halves>(ptr(gsumUb));
        auto rowScH=reinterpret_cast<Halves>(ptr(rowScHOff));
        auto outH=reinterpret_cast<Halves>(ptr(outHOff));
        __VEC_SCOPE__ {
            U c128=128u; Mask m128=Reg::UpdateMask<half>(c128);
            HVec s0a,s0b,s1a,s1b,s2a,s2b,s3a,s3b;
            HVec m0a,m0b,m1a,m1b,m2a,m2b,m3a,m3b;
            HVec p0,p1,q0,q1,a0,a1;
            Reg::LoadAlign(s0a,scH+0*256); Reg::LoadAlign(s0b,scH+0*256+128);
            Reg::LoadAlign(s1a,scH+1*256); Reg::LoadAlign(s1b,scH+1*256+128);
            Reg::LoadAlign(s2a,scH+2*256); Reg::LoadAlign(s2b,scH+2*256+128);
            Reg::LoadAlign(s3a,scH+3*256); Reg::LoadAlign(s3b,scH+3*256+128);
            Reg::LoadAlign(m0a,mH+0*256);  Reg::LoadAlign(m0b,mH+0*256+128);
            Reg::LoadAlign(m1a,mH+1*256);  Reg::LoadAlign(m1b,mH+1*256+128);
            Reg::LoadAlign(m2a,mH+2*256);  Reg::LoadAlign(m2b,mH+2*256+128);
            Reg::LoadAlign(m3a,mH+3*256);  Reg::LoadAlign(m3b,mH+3*256+128);
            #pragma nounroll
            for (U r=0;r<H;++r) {
                U i=r*256;
                HVec g0,g1,g2,g3,rs;
                Reg::LoadAlign<half,Reg::LoadDist::DIST_BRC_B16>(g0,gsH+r*16+0);
                Reg::LoadAlign<half,Reg::LoadDist::DIST_BRC_B16>(g1,gsH+r*16+1);
                Reg::LoadAlign<half,Reg::LoadDist::DIST_BRC_B16>(g2,gsH+r*16+2);
                Reg::LoadAlign<half,Reg::LoadDist::DIST_BRC_B16>(g3,gsH+r*16+3);
                Reg::LoadAlign<half,Reg::LoadDist::DIST_BRC_B16>(rs,rowScH+r);
                Reg::LoadAlign(p0,fixH+0*elems+i);     Reg::LoadAlign(p1,fixH+0*elems+i+128);
                Reg::LoadAlign(q0,fixH+1*elems+i);     Reg::Mul(a0,p0,s0a,m128);
                Reg::LoadAlign(q1,fixH+1*elems+i+128); Reg::Mul(a1,p1,s0b,m128);
                Reg::LoadAlign(p0,fixH+2*elems+i);     Reg::Mula(a0,q0,s1a,m128);
                Reg::LoadAlign(p1,fixH+2*elems+i+128); Reg::Mula(a1,q1,s1b,m128);
                Reg::LoadAlign(q0,fixH+3*elems+i);     Reg::Mula(a0,p0,s2a,m128);
                Reg::LoadAlign(q1,fixH+3*elems+i+128); Reg::Mula(a1,p1,s2b,m128);
                Reg::Mula(a0,q0,s3a,m128);             Reg::Mula(a1,q1,s3b,m128);
                Reg::Mula(a0,m0a,g0,m128); Reg::Mula(a1,m0b,g0,m128);
                Reg::Mula(a0,m1a,g1,m128); Reg::Mula(a1,m1b,g1,m128);
                Reg::Mula(a0,m2a,g2,m128); Reg::Mula(a1,m2b,g2,m128);
                Reg::Mula(a0,m3a,g3,m128); Reg::Mula(a1,m3b,g3,m128);
                Reg::Mul(a0,a0,rs,m128);   Reg::Mul(a1,a1,rs,m128);
                Reg::StoreAlign(outH+i,a0,m128);       Reg::StoreAlign(outH+i+128,a1,m128);
            }
        }
        vectorDone();
    }
    // Wave-7c 4-Pipe Overlapped 4-Group Ping-Pong M=16 Down (overlaps ScaleH + MDown0 MTE1 behind FIX drain!):
    template<bool IsW3,bool WaitPrevMte3,bool LaunchNext,bool PullMDown=true>
    __aicore__ inline void down4GrpM64Step(U actNextL1,U sOff,U scHL1Off,U mDownL1Off,GM_ADDR outRow0) {
        edge<HardEvent::V_MTE1>();
        copy_cbuf_to_ubuf(ptr(ScaleH),cache(scHL1Off),0,1,4,0,0);
        if constexpr (IsW3 && PullMDown) copy_cbuf_to_ubuf(ptr(0),cache(mDownL1Off),0,1,256,0,0);
        SetFlag<HardEvent::MTE1_V>(5);
        vFixWait<0>();
        symW4Drain4M16<0,true,false>();
        symW4WaitFixM<0>();
        symW4Fire4M16<0>(2*8192u);
        WaitFlag<HardEvent::MTE1_V>(5);
        if constexpr (IsW3 && PullMDown) {
            copy_cbuf_to_ubuf(ptr(8*KiB),cache(mDownL1Off+8192u),0,1,256,0,0);
            mDownPullSet<0>();
        }
        downVec105<16,!IsW3,true>(sOff,ScaleH+0*32,0*8*KiB,0*8*KiB,32*KiB);
        if constexpr (WaitPrevMte3) downOutDrain<0>();
        asyncWriteIssue<0>(outRow0+0*16*4096,0*8*KiB,512,16,3584);
        vFixSet<0>();

        vFixWait<1>();
        symW4Drain4M16<1,true,false>();
        symW4WaitFixM<1>();
        symW4Fire4M16<1>(3*8192u);
        if constexpr (IsW3 && PullMDown) {
            mDownPullWait<0>();
            copy_cbuf_to_ubuf(ptr(16*KiB),cache(mDownL1Off+16384u),0,1,256,0,0);
            mDownPullSet<0>();
        }
        downVec105<16,!IsW3,true>(sOff,ScaleH+1*32,1*8*KiB,1*8*KiB,64*KiB);
        if constexpr (WaitPrevMte3) downOutDrain<1>();
        asyncWriteIssue<1>(outRow0+1*16*4096,1*8*KiB,512,16,3584);
        vFixSet<1>();

        vFixWait<0>();
        symW4Drain4M16<0,false,false>();
        if constexpr (IsW3 && PullMDown) {
            mDownPullWait<0>();
            copy_cbuf_to_ubuf(ptr(24*KiB),cache(mDownL1Off+24576u),0,1,256,0,0);
            mDownPullSet<0>();
        }
        downVec105<16,!IsW3,true>(sOff,ScaleH+2*32,2*8*KiB,2*8*KiB,32*KiB);
        downOutDrain<0>();
        asyncWriteIssue<0>(outRow0+2*16*4096,2*8*KiB,512,16,3584);
        if constexpr (LaunchNext) vFixSet<0>();

        vFixWait<1>();
        symW4Drain4M16<1,false,true>();
        if constexpr (LaunchNext) {
            symW4LoadA1Span64M16(actNextL1,false);
            edge<HardEvent::MTE1_M>();
            symW4Fire4M16<0>(0);
            symW4Fire4M16<1>(8192u);
        }
        if constexpr (IsW3 && PullMDown) mDownPullWait<0>();
        downVec105<16,!IsW3,true>(sOff,ScaleH+3*32,3*8*KiB,3*8*KiB,64*KiB);
        downOutDrain<1>();
        asyncWriteIssue<1>(outRow0+3*16*4096,3*8*KiB,512,16,3584);
        if constexpr (LaunchNext) vFixSet<1>();
    }
    template<bool IsW3,U MaxFull=256u>
    __aicore__ inline void downCachedL1M64(U actL1Base,U scHL1Base,U wb,U first,U cLen,U ntBase,
                                           U mTailL1=W3MTailL1,U gsumL1Base=W3GsumL1) {
        // When IsW3 && MaxFull==256u (wide Down), M_GateUp at W3MTailL1[456K..488K) is dead (M_Down is at [488K..504K)),
        // and MDownBufL1 only writes [900K..996K) (never [868K..900K)) -> frees [528K..900K) for 736-row L1-resident Act!
        constexpr U MDownPackL1=(IsW3 && MaxFull==256u) ? W3MTailL1 : 836*KiB;
        constexpr U MDownBufL1=868*KiB;
        static_assert(((IsW3 && MaxFull==256u) ? (MDownPackL1==W3MTailL1) : (MDownPackL1+32*KiB==MDownBufL1))
                      && MDownBufL1+128*KiB==W3OnesL1);
        GM_ADDR outBase=work+(fnBankMiB+16*opt1)*MiB;
        U full=cLen&~63u, tail=cLen-full;
        if constexpr (IsW3) {
            if (full) w3PackMDown4Tiles(ntBase,mTailL1,MDownPackL1);
        }
        downOutSet<0>(); downOutSet<1>();
        #pragma nounroll
        for (U ntLoc=0;ntLoc<4;++ntLoc) {
            U wOff=IsW3 ? (ntLoc*65536) : (wb+(ntLoc/2)*W4+(ntLoc%2)*65536);
            U sOff=ScBatchUb+ntLoc*2048;
            U mPackL1=MDownPackL1+ntLoc*8192u;
            bool loadB=true;
            if (full) {
                if constexpr (IsW3) {
                    auto caH=a.ReinterpretCast<half>();
                    auto cbH=b.ReinterpretCast<half>();
                    auto ccH=c.ReinterpretCast<half>();
                    for (U bOff=0;bOff<full;bOff+=256) {
                        U bLen=full-bOff<256 ? full-bOff : 256u;
                        edge<HardEvent::V_MTE1>();
                        LoadData2DParams pb{}; pb.srcStride=1; pb.repeatTimes=16;
                        LoadData(cbH,l1.ReinterpretCast<half>()[mPackL1/2],pb);
                        downOutDrain<0>(); downOutDrain<1>();
                        edgeVFix();
                        if constexpr (MaxFull>=256u) {
                            if (bLen==256) {
                                LoadData2DParams pa{}; pa.srcStride=1; pa.repeatTimes=16;
                                LoadData(caH,l1.ReinterpretCast<half>()[(gsumL1Base+bOff*32)/2],pa);
                                edge<HardEvent::MTE1_M>();
                                MmadParams mm{}; mm.m=64; mm.k=16; mm.n=256; mm.cmatrixInitVal=true;
                                Mmad(ccH,caH[2048],cbH,mm);
                                SetFlag<HardEvent::M_FIX>(0);
                                Mmad(ccH[32768],caH[3072],cbH,mm);
                                SetFlag<HardEvent::M_FIX>(1);
                                set_fpc(0ULL);
                                WaitFlag<HardEvent::M_FIX>(0);
                                copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(64*KiB)),reinterpret_cast<__cc__ half*>(c.GetPhyAddr()),
                                                     0,256,64,256,64,0,0,0ULL,0,false,true,0ULL,0,false,false,0,false,false,false,false);
                                set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0);
                                SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                                edge<HardEvent::V_MTE3>();
                                copy_ubuf_to_cbuf(cache(MDownBufL1+128u*512u),ptr(64*KiB),0,1,1024,0,0);
                                WaitFlag<HardEvent::M_FIX>(1);
                                copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(32*KiB)),reinterpret_cast<__cc__ half*>(c.GetPhyAddr())+32768,
                                                     0,256,64,256,64,0,0,0ULL,0,false,true,0ULL,0,false,false,0,false,false,false,false);
                                edge<HardEvent::FIX_M>();
                                set_flag(PIPE_FIX,PIPE_V,EVENT_ID1); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID1);
                                SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                                edge<HardEvent::V_MTE3>();
                                copy_ubuf_to_cbuf(cache(MDownBufL1+192u*512u),ptr(32*KiB),0,1,1024,0,0);
                                edge<HardEvent::MTE3_MTE1>(); edge<HardEvent::MTE3_V>();
                                edgeVFix();
                            }
                        }
                        if constexpr (MaxFull>=192u) {
                            if (bLen==192) {
                                LoadData2DParams pa{}; pa.srcStride=1; pa.repeatTimes=4;
                                LoadData(caH,l1.ReinterpretCast<half>()[(gsumL1Base+(bOff+128u)*32)/2],pa);
                                edge<HardEvent::MTE1_M>();
                                MmadParams mm{}; mm.m=64; mm.k=16; mm.n=256; mm.cmatrixInitVal=true;
                                Mmad(ccH,caH,cbH,mm);
                                SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
                                set_fpc(0ULL);
                                copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(0)),reinterpret_cast<__cc__ half*>(c.GetPhyAddr()),
                                                     0,256,64,256,64,0,0,0ULL,0,false,true,0ULL,0,false,false,0,false,false,false,false);
                                edge<HardEvent::FIX_M>();
                                set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0);
                                SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                                push(MDownBufL1+128u*512u,0,32768);
                                edge<HardEvent::V_MTE1>();
                            }
                        }
                        if constexpr (MaxFull==64u) {
                            LoadData2DParams pa{}; pa.srcStride=1; pa.repeatTimes=4;
                            LoadData(caH,l1.ReinterpretCast<half>()[(gsumL1Base+bOff*32)/2],pa);
                            edge<HardEvent::MTE1_M>();
                            MmadParams mm{}; mm.m=64; mm.k=16; mm.n=256; mm.cmatrixInitVal=true;
                            Mmad(ccH,caH,cbH,mm);
                            SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
                            set_fpc(0ULL);
                            copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(0)),reinterpret_cast<__cc__ half*>(c.GetPhyAddr()),
                                                 0,256,64,256,64,0,0,0ULL,0,false,true,0ULL,0,false,false,0,false,false,false,false);
                            edge<HardEvent::FIX_M>();
                            set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0);
                            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                            symW4LoadA1Span64M16(actL1Base+bOff*512,false);
                            symW4LoadB(wOff);
                            edge<HardEvent::MTE1_M>();
                            symW4Fire4M16<0>(0);
                            symW4Fire4M16<1>(8192u);
                            vFixSet<0>();
                            vFixSet<1>();
                            loadB=false;
                            down4GrpM64Step<true,false,false,false>(0,sOff,scHL1Base+bOff*2,MDownBufL1,
                                                                    outBase+(first+bOff)*4096+(ntBase+ntLoc)*512);
                        } else if (bLen==64u) {
                            LoadData2DParams pa{}; pa.srcStride=1; pa.repeatTimes=4;
                            LoadData(caH,l1.ReinterpretCast<half>()[(gsumL1Base+bOff*32)/2],pa);
                            edge<HardEvent::MTE1_M>();
                            MmadParams mm{}; mm.m=64; mm.k=16; mm.n=256; mm.cmatrixInitVal=true;
                            Mmad(ccH,caH,cbH,mm);
                            SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
                            set_fpc(0ULL);
                            copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(0)),reinterpret_cast<__cc__ half*>(c.GetPhyAddr()),
                                                 0,256,64,256,64,0,0,0ULL,0,false,true,0ULL,0,false,false,0,false,false,false,false);
                            edge<HardEvent::FIX_M>();
                            set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0);
                            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                            symW4LoadA1Span64M16(actL1Base+bOff*512,false);
                            symW4LoadB(wOff);
                            edge<HardEvent::MTE1_M>();
                            symW4Fire4M16<0>(0);
                            symW4Fire4M16<1>(8192u);
                            vFixSet<0>();
                            vFixSet<1>();
                            loadB=false;
                            down4GrpM64Step<true,false,false,false>(0,sOff,scHL1Base+bOff*2,MDownBufL1,
                                                                    outBase+(first+bOff)*4096+(ntBase+ntLoc)*512);
                        } else {
                            if (bLen!=256u) {
                                LoadData2DParams pa{}; pa.srcStride=1; pa.repeatTimes=8;
                                LoadData(caH,l1.ReinterpretCast<half>()[(gsumL1Base+bOff*32)/2],pa);
                                edge<HardEvent::MTE1_M>();
                            }
                            MmadParams mm{}; mm.m=64; mm.k=16; mm.n=256; mm.cmatrixInitVal=true;
                            Mmad(ccH,caH,cbH,mm);
                            SetFlag<HardEvent::M_FIX>(0);
                            Mmad(ccH[32768],caH[1024],cbH,mm);
                            SetFlag<HardEvent::M_FIX>(1);
                            set_fpc(0ULL);
                            WaitFlag<HardEvent::M_FIX>(0);
                            copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(0)),reinterpret_cast<__cc__ half*>(c.GetPhyAddr()),
                                                 0,256,64,256,64,0,0,0ULL,0,false,true,0ULL,0,false,false,0,false,false,false,false);
                            set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0);
                            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                            WaitFlag<HardEvent::M_FIX>(1);
                            copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(32*KiB)),reinterpret_cast<__cc__ half*>(c.GetPhyAddr())+32768,
                                                 0,256,64,256,64,0,0,0ULL,0,false,true,0ULL,0,false,false,0,false,false,false,false);
                            edge<HardEvent::FIX_M>();
                            set_flag(PIPE_FIX,PIPE_V,EVENT_ID1); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID1);
                            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                            edge<HardEvent::V_MTE3>();
                            copy_ubuf_to_cbuf(cache(MDownBufL1+32*KiB),ptr(32*KiB),0,1,1024,0,0);
                            SetFlag<HardEvent::MTE3_V>(6);
                            SetFlag<HardEvent::MTE3_MTE1>(6);
                            symW4LoadA1Span64M16(actL1Base+bOff*512,false);
                            symW4LoadB(wOff);
                            edge<HardEvent::MTE1_M>();
                            symW4Fire4M16<0>(0);
                            symW4Fire4M16<1>(8192u);
                            WaitFlag<HardEvent::MTE3_V>(6);
                            vFixSet<0>();
                            vFixSet<1>();
                            loadB=false;
                            down4GrpM64Step<true,false,true,false>(actL1Base+(bOff+64)*512,sOff,scHL1Base+bOff*2,MDownBufL1,
                                                                   outBase+(first+bOff)*4096+(ntBase+ntLoc)*512);
                            WaitFlag<HardEvent::MTE3_MTE1>(6);
                            for (U loc=64;loc+64<bLen;loc+=64) {
                                down4GrpM64Step<true,true,true,true>(actL1Base+(bOff+loc+64)*512,sOff,scHL1Base+(bOff+loc)*2,
                                                                     MDownBufL1+loc*512,outBase+(first+bOff+loc)*4096+(ntBase+ntLoc)*512);
                            }
                            U last=bLen-64;
                            down4GrpM64Step<true,true,false,true>(0,sOff,scHL1Base+(bOff+last)*2,MDownBufL1+last*512,
                                                                  outBase+(first+bOff+last)*4096+(ntBase+ntLoc)*512);
                        }
                    }
                } else {
                    if (ntLoc==0 || full>64u || tail) symW4LoadA1Span64M16(actL1Base,true);
                    else                              edge<HardEvent::V_MTE1>();
                    symW4LoadB(wOff);
                    edge<HardEvent::MTE1_M>();
                    symW4Fire4M16<0>(0);
                    symW4Fire4M16<1>(8192u);
                    vFixSet<0>();
                    vFixSet<1>();
                    loadB=false;
                    if (full==64u) {
                        down4GrpM64Step<false,true,false>(0,sOff,scHL1Base,0,outBase+first*4096+(ntBase+ntLoc)*512);
                    } else {
                        down4GrpM64Step<false,true,true>(actL1Base+64*512,sOff,scHL1Base,0,outBase+first*4096+(ntBase+ntLoc)*512);
                        for (U off=64;off+64<full;off+=64) {
                            down4GrpM64Step<false,true,true>(actL1Base+(off+64)*512,sOff,scHL1Base+off*2,0,
                                                             outBase+(first+off)*4096+(ntBase+ntLoc)*512);
                        }
                        U last=full-64;
                        down4GrpM64Step<false,true,false>(0,sOff,scHL1Base+last*2,0,
                                                          outBase+(first+last)*4096+(ntBase+ntLoc)*512);
                    }
                }
            }
            if constexpr (MaxFull!=64u) {
            if (tail) {
                if constexpr (IsW3) {
                    if (tail==16)      symW4LaunchCube<16>(actL1Base+full*512,1,0,wOff,loadB,true);
                    else if (tail==32) symW4LaunchCube<32>(actL1Base+full*512,2,0,wOff,loadB,true);
                    else               symW4LaunchCube<32>(actL1Base+full*512,3,0,wOff,loadB,true);
                }
                pull(ScaleH,scHL1Base+full*2,tail*2);
                if constexpr (IsW3) {
                    pull(W3MDownUb,mTailL1+32768u+(ntBase+ntLoc)*2048u,2048);
                    w3ShiftMDownInUb(W3MDownUb,sOff,1024);
                    pull(W3GsumActUb,gsumL1Base+full*32,tail*32);
                }
                if (tail==16) {
                    if constexpr (!IsW3) symW4LaunchCube<16>(actL1Base+full*512,1,0,wOff,loadB,true);
                    symW4DrainFix<16>();
                    downOutDrain<0>(); downOutDrain<1>();
                    if constexpr (IsW3) tail108<16>(sOff,W3MDownUb,W3GsumActUb,ScaleH,0,32*KiB);
                    else                symW4Vec<16,true,true>(sOff,ScaleH,0);
                    asyncWriteIssue<0>(outBase+(first+full)*4096+(ntBase+ntLoc)*512,0,512,16,3584);
                    downOutSet<1>();
                } else if (tail==32) {
                    if constexpr (!IsW3) symW4LaunchCube<32>(actL1Base+full*512,2,0,wOff,loadB,true);
                    symW4DrainFix<32>();
                    downOutDrain<0>(); downOutDrain<1>();
                    if constexpr (IsW3) tail108<32>(sOff,W3MDownUb,W3GsumActUb,ScaleH,0,32*KiB);
                    else                symW4Vec<32,true,true>(sOff,ScaleH,0);
                    asyncWriteIssue<0>(outBase+(first+full)*4096+(ntBase+ntLoc)*512,0,512,32,3584);
                    downOutSet<1>();
                } else {
                    if constexpr (!IsW3) symW4LaunchCube<32>(actL1Base+full*512,3,0,wOff,loadB,true);
                    symW4DrainFix<32>();
                    symW4LaunchCube<16>(actL1Base+full*512,3,2,0,false,false);
                    downOutDrain<0>(); downOutDrain<1>();
                    if constexpr (IsW3) tail108<32>(sOff,W3MDownUb,W3GsumActUb,ScaleH,0,32*KiB);
                    else                symW4Vec<32,true,true>(sOff,ScaleH,0);
                    downOutIssue<0>(outBase+(first+full)*4096+(ntBase+ntLoc)*512,32);
                    edgeVFix();
                    symW4DrainFix<16>();
                    if constexpr (IsW3) tail108<16>(sOff,W3MDownUb,W3GsumActUb+1024,ScaleH+64,16*KiB,32*KiB);
                    else                symW4Vec<16,true,true>(sOff,ScaleH+64,16*KiB,16*KiB);
                    downOutIssue<1>(outBase+(first+full+32)*4096+(ntBase+ntLoc)*512,16);
                }
            }
            }
        }
        downOutDrain<0>(); downOutDrain<1>();
    }

    // ========================================================================
    // SymW4_B128 Routed Expert Engine (opt0 == 1)
    // ========================================================================
    template<U height,U Nt,U Slot,U NextSlot>
    __aicore__ inline void routedGuStep(U base) {
        constexpr U wb=slotOff<Slot>();
        mte2Acquire<Slot>();
        if constexpr (Nt>0) mte1WaitFree<NextSlot>();
        wPrefetch<NextSlot>(bank+base+(Nt<3 ? (Nt+1)*2*W4 : 8*W4));
        pullSymW4Scales(wb);
        guTileFast<height>(RouteInput,wb,GU+Nt*65536,false);
        mte1Release<Slot>();
    }
    template<U height>
    __aicore__ __attribute__((noinline)) void routedTile(U slot,U first) {
        U base=slot*1622016;
        ingress(RouteInput,work+Phase+(32+8*opt1)*MiB+first*2048,height*2048);
        inputScales(first,height);
        wPrefetch<0>(bank+base);
        routedGuStep<height,0,0,1>(base);
        routedGuStep<height,1,1,0>(base);
        routedGuStep<height,2,0,1>(base);
        routedGuStep<height,3,1,0>(base);
        mte2Acquire<0>(); mte1WaitFree<1>();
        swigluTile<height,false,true>(GU,Act,ScHL1);
        pull(ScaleH,ScHL1,height*2);
        wPrefetch<1>(bank+base+10*W4);
        pullSymW4Scales(slotOff<0>());
        if constexpr (height==64) downCachedL1M64<false,64u>(Act,ScHL1,slotOff<0>(),first,64,0);
        else                      downHalfTile<height>(Act,first,slotOff<0>(),0);
        mte2Acquire<1>();
        pullSymW4Scales(slotOff<1>());
        if constexpr (height==64) downCachedL1M64<false,64u>(Act,ScHL1,slotOff<1>(),first,64,4);
        else                      downHalfTile<height>(Act,first,slotOff<1>(),4);
    }
    // Paired (Nt=0->2, Nt=1->3) extent<=160 100% L1-resident RI + in-UB SwiGLU!
    // ZERO RI re-reads, ZERO ResGu GM spill, ZERO ResAct GM spill, 100% weight prefetch overlap!
    template<U StepIdx,U NextWChunk,U Slot,U NextSlot,U DstPlaneL1,bool FuseSwiglu>
    __aicore__ inline void routed160PairedStep(U base,U full,U tail) {
        constexpr U wb=slotOff<Slot>();
        mte2Acquire<Slot>();
        if constexpr (StepIdx>0) mte1WaitFree<NextSlot>();
        wPrefetch<NextSlot>(bank+base+NextWChunk*W4);
        pullSymW4Scales(wb);
        for (U off=0;off<full;off+=64)
            guTileFast<64,FuseSwiglu>(RouteInput+off*2048,wb,DstPlaneL1+off*512,false,CacheSc+off*2);
        if (tail) {
            if (tail==16) guTileFast<16,FuseSwiglu>(RouteInput+full*2048,wb,DstPlaneL1+full*512,false,CacheSc+full*2);
            if (tail==32) guTileFast<32,FuseSwiglu>(RouteInput+full*2048,wb,DstPlaneL1+full*512,false,CacheSc+full*2);
            if (tail==48) guTileFast<48,FuseSwiglu>(RouteInput+full*2048,wb,DstPlaneL1+full*512,false,CacheSc+full*2);
        }
        mte1Release<Slot>();
    }
    __aicore__ __attribute__((noinline)) void routedTile160(U slot,U first,U extent) {
        U base=slot*1622016;
        U full=extent&~63u, tail=extent-full;
        inputScalesBatch(first,extent,CacheSc);
        ingress(RouteInput,work+Phase+(32+8*opt1)*MiB+first*2048,extent*2048);
        wPrefetch<0>(bank+base+0*W4);                                        // Nt=0 (Gate_lo)
        routed160PairedStep<0,4,0,1,Gate0L1,false>(base,full,tail);          // run Nt=0, prefetch Nt=2 (Up_lo)
        routed160PairedStep<1,2,1,0,Gate0L1,true> (base,full,tail);          // run Nt=2+SwiGLU_lo, prefetch Nt=1 (Gate_hi)
        routed160PairedStep<2,6,0,1,Gate1L1,false>(base,full,tail);          // run Nt=1, prefetch Nt=3 (Up_hi)
        routed160PairedStep<3,8,1,0,Gate1L1,true> (base,full,tail);          // run Nt=3+SwiGLU_hi, prefetch Down0!
        mte2Acquire<0>(); mte1WaitFree<1>();
        for (U off=0;off<full;off+=64)
            quantSwigluPairL1<64>(Gate0L1+off*512,Gate1L1+off*512,RouteInput+off*512,ScHL1+off*2);
        if (tail==16) quantSwigluPairL1<16>(Gate0L1+full*512,Gate1L1+full*512,RouteInput+full*512,ScHL1+full*2);
        if (tail==32) quantSwigluPairL1<32>(Gate0L1+full*512,Gate1L1+full*512,RouteInput+full*512,ScHL1+full*2);
        if (tail==48) quantSwigluPairL1<48>(Gate0L1+full*512,Gate1L1+full*512,RouteInput+full*512,ScHL1+full*2);
        wPrefetch<1>(bank+base+10*W4);
        pullSymW4Scales(slotOff<0>());
        downCachedL1M64<false>(RouteInput,ScHL1,slotOff<0>(),first,extent,0);
        mte2Acquire<1>();
        pullSymW4Scales(slotOff<1>());
        downCachedL1M64<false>(RouteInput,ScHL1,slotOff<1>(),first,extent,4);
    }
    // 1-Slot L1-Resident SymW4 routedTile224 (extent in (160..224], or <=224 chunks of extent>224):
    // ZERO ResGu GM spill, ZERO 4x RouteInput reloads, ZERO ResAct GM, 2-slot ping-pong Down!
    template<U DstPlaneL1,bool FuseSwiglu>
    __aicore__ inline void routed224GuStep(U base,U wChunkOff,U full,U tail) {
        ingress(0,bank+base+wChunkOff*W4,2*W4);
        pullSymW4Scales(0);
        for (U off=0;off<full;off+=64)
            guTileFast<64,FuseSwiglu>(R224_RI+off*2048,0,DstPlaneL1+off*512,false,CacheSc+off*2);
        if (tail) {
            if (tail==16) guTileFast<16,FuseSwiglu>(R224_RI+full*2048,0,DstPlaneL1+full*512,false,CacheSc+full*2);
            if (tail==32) guTileFast<32,FuseSwiglu>(R224_RI+full*2048,0,DstPlaneL1+full*512,false,CacheSc+full*2);
            if (tail==48) guTileFast<48,FuseSwiglu>(R224_RI+full*2048,0,DstPlaneL1+full*512,false,CacheSc+full*2);
        }
    }
    __aicore__ __attribute__((noinline)) void routedTile224(U slot,U first,U extent) {
        U base=slot*1622016;
        U full=extent&~63u, tail=extent-full;
        inputScalesBatch(first,extent,CacheSc);
        ingress(R224_RI,work+Phase+(32+8*opt1)*MiB+first*2048,extent*2048);
        routed224GuStep<R224_G0,false>(base,0,full,tail);
        routed224GuStep<R224_G0,true> (base,4,full,tail);
        routed224GuStep<R224_G1,false>(base,2,full,tail);
        routed224GuStep<R224_G1,true> (base,6,full,tail);
        for (U off=0;off<full;off+=64)
            quantSwigluPairL1<64>(R224_G0+off*512,R224_G1+off*512,RouteInput+off*512,ScHL1+off*2);
        if (tail==16) quantSwigluPairL1<16>(R224_G0+full*512,R224_G1+full*512,RouteInput+full*512,ScHL1+full*2);
        if (tail==32) quantSwigluPairL1<32>(R224_G0+full*512,R224_G1+full*512,RouteInput+full*512,ScHL1+full*2);
        if (tail==48) quantSwigluPairL1<48>(R224_G0+full*512,R224_G1+full*512,RouteInput+full*512,ScHL1+full*2);
        ingress(0,bank+base+8*W4,2*W4);
        wPrefetch<1>(bank+base+10*W4);
        pullSymW4Scales(slotOff<0>());
        downCachedL1M64<false>(RouteInput,ScHL1,slotOff<0>(),first,extent,0);
        mte2Acquire<1>();
        pullSymW4Scales(slotOff<1>());
        downCachedL1M64<false>(RouteInput,ScHL1,slotOff<1>(),first,extent,4);
    }
    // Non-chunked SymW4 wide path (extent > 224): 1x expert DRAM load, 2-slot weight & RI ping-pong, UB-cached scales!
    template<U Nt,U Slot,U NextSlot>
    __aicore__ inline void wideGuStep(U base,U first,U full,U tail,bool scInUb) {
        constexpr U wb=slotOff<Slot>();
        GM_ADDR riGm=work+Phase+(32+8*opt1)*MiB;
        mte2Acquire<Slot>();
        if constexpr (Nt>0) mte1WaitFree<NextSlot>();
        wPrefetch<NextSlot>(bank+base+(Nt<3 ? (Nt+1)*2*W4 : 8*W4));
        pullSymW4Scales(wb);
        U full128=full&~127u;
        edge<HardEvent::MTE1_MTE2>();
        downOutSet<0>();
        if (full128) {
            riPrefetch<0>(riGm+first*2048);
            for (U off=0;off+128<full128;off+=128) {
                riAcquire<0>();
                riPrefetch<1>(riGm+(first+off+64)*2048);
                U sc0=scInUb ? (CacheSc+off*2) : ScaleH;
                if (!scInUb) inputScales(first+off,64,ScaleH);
                guTile64AsyncGm<true>(riSlotOff<0>(),wb,ResGu+Nt*2*MiB+off*512,sc0);
                riRelease<0>();
                riAcquire<1>();
                riWaitFree<0>();
                riPrefetch<0>(riGm+(first+off+128)*2048);
                U sc1=scInUb ? (CacheSc+(off+64)*2) : ScaleH;
                if (!scInUb) inputScales(first+off+64,64,ScaleH);
                guTile64AsyncGm<true>(riSlotOff<1>(),wb,ResGu+Nt*2*MiB+(off+64)*512,sc1);
                riRelease<1>();
                riWaitFree<1>();
            }
            U last128=full128-128;
            riAcquire<0>();
            riPrefetch<1>(riGm+(first+last128+64)*2048);
            U sc0=scInUb ? (CacheSc+last128*2) : ScaleH;
            if (!scInUb) inputScales(first+last128,64,ScaleH);
            guTile64AsyncGm<true>(riSlotOff<0>(),wb,ResGu+Nt*2*MiB+last128*512,sc0);
            riAcquire<1>();
            U sc1=scInUb ? (CacheSc+(last128+64)*2) : ScaleH;
            if (!scInUb) inputScales(first+last128+64,64,ScaleH);
            guTile64AsyncGm<true>(riSlotOff<1>(),wb,ResGu+Nt*2*MiB+(last128+64)*512,sc1);
        }
        if (full!=full128) {
            ingress(RouteInput,riGm+(first+full128)*2048,64*2048);
            U scF=scInUb ? (CacheSc+full128*2) : ScaleH;
            if (!scInUb) inputScales(first+full128,64,ScaleH);
            guTile64AsyncGm<true>(RouteInput,wb,ResGu+Nt*2*MiB+full128*512,scF);
        }
        downOutDrain<0>();
        if (tail) {
            ingress(RouteInput,riGm+(first+full)*2048,tail*2048);
            U scT=scInUb ? (CacheSc+full*2) : ScaleH;
            if (!scInUb) inputScales(first+full,tail,ScaleH);
            if (tail==16) guTileFast<16>(RouteInput,wb,ResGu+Nt*2*MiB+full*512,true,scT);
            if (tail==32) guTileFast<32>(RouteInput,wb,ResGu+Nt*2*MiB+full*512,true,scT);
            if (tail==48) guTileFast<48>(RouteInput,wb,ResGu+Nt*2*MiB+full*512,true,scT);
        }
        mte1Release<Slot>();
    }
    __aicore__ __attribute__((noinline)) void routedFragmentWide(U slot,U first,U extent) {
        U base=slot*1622016;
        U full=extent&~63u, tail=extent-full;
        bool scInUb=(extent<=2048u);
        if (scInUb) inputScalesBatch(first,extent,CacheSc);
        wPrefetch<0>(bank+base);
        wideGuStep<0,0,1>(base,first,full,tail,scInUb);
        wideGuStep<1,1,0>(base,first,full,tail,scInUb);
        wideGuStep<2,0,1>(base,first,full,tail,scInUb);
        wideGuStep<3,1,0>(base,first,full,tail,scInUb);
        mte2Acquire<0>(); mte1WaitFree<1>();
        edge<HardEvent::MTE3_MTE2>();
        if (extent<=736) {
            for (U off=0;off<full;off+=64) swigluTile<64,true,true>(off,RouteInput+off*512,ScHL1);
            if (tail==16) swigluTile<16,true,true>(full,RouteInput+full*512,ScHL1);
            if (tail==32) swigluTile<32,true,true>(full,RouteInput+full*512,ScHL1);
            if (tail==48) swigluTile<48,true,true>(full,RouteInput+full*512,ScHL1);
            wPrefetch<1>(bank+base+10*W4);
            pullSymW4Scales(slotOff<0>());
            downCachedL1M64<false>(RouteInput,ScHL1,slotOff<0>(),first,extent,0);
            mte2Acquire<1>();
            pullSymW4Scales(slotOff<1>());
            downCachedL1M64<false>(RouteInput,ScHL1,slotOff<1>(),first,extent,4);
        } else {
            for (U off=0;off<full;off+=64) swigluTile<64,true,false>(off,ResAct+off*512,ResSc);
            if (tail==16) swigluTile<16,true,false>(full,ResAct+full*512,ResSc);
            if (tail==32) swigluTile<32,true,false>(full,ResAct+full*512,ResSc);
            if (tail==48) swigluTile<48,true,false>(full,ResAct+full*512,ResSc);
            edge<HardEvent::MTE3_MTE2>();
            wPrefetch<1>(bank+base+10*W4);
            pullSymW4Scales(slotOff<0>());
            for (U ch=0;ch<extent;ch+=704) {
                U cLen=extent-ch<704 ? extent-ch : 704;
                ingress(RouteInput,work+ResAct+ch*512,cLen*512);
                read(0,work+ResSc+ch*4,cLen*4); Cast(h(4*KiB),f(0),RoundMode::CAST_RINT,cLen); vectorDone();
                push(ScHL1,4*KiB,cLen*2);
                downCachedL1M64<false>(RouteInput,ScHL1,slotOff<0>(),first+ch,cLen,0);
            }
            mte2Acquire<1>();
            pullSymW4Scales(slotOff<1>());
            for (U ch=0;ch<extent;ch+=704) {
                U cLen=extent-ch<704 ? extent-ch : 704;
                ingress(RouteInput,work+ResAct+ch*512,cLen*512);
                read(0,work+ResSc+ch*4,cLen*4); Cast(h(4*KiB),f(0),RoundMode::CAST_RINT,cLen); vectorDone();
                push(ScHL1,4*KiB,cLen*2);
                downCachedL1M64<false>(RouteInput,ScHL1,slotOff<1>(),first+ch,cLen,4);
            }
        }
    }
