    // M64 is issued as two M32 subtiles (ZERO M_MTE1, full V_MTE1(7)!):
    // UB [0,32) FP32 acc, [32,48) XSlot1 / [32,64) Mixed out, [64,80) FixSlot0, [80,96) XSlot0,
    // [96,97) DS/SX, [97,99) Shg0/1, [99,100) ShgAcc/MaxAcc, [100,102) Red, [102,110) W8 scales,
    // [110,126) FixSlot1 / gTmp+mTmp (KiB).
    // Each Drain<S> completes M_FIX -> FIX -> FIX_V -> V_MTE1(7), releasing L0B so Launch<S+1>
    // overlaps M(S+1) + X(S+1) 100% behind Consume<S> (and next subtile's Launch<0> behind Finalize)!
    template<bool Init>
    __aicore__ inline void upVec32Fp32(U accOff,U fixOff,U xnOff,U dsUbOff,U wsFOff) {
        auto acc=fp(accOff);
        auto fixH=reinterpret_cast<Halves>(ptr(fixOff));
        auto xnH=reinterpret_cast<Halves>(ptr(xnOff));
        auto dsP=fp(dsUbOff);
        auto wsF=fp(wsFOff);
        __VEC_SCOPE__ {
            U nf=64u, nh=128u;
            Mask mf=Reg::UpdateMask<float>(nf), mh=Reg::UpdateMask<half>(nh);
            F w0e,w0o,w1e,w1o,two,dsVal,u0,u1,u2,u3,x0,x1,x2,x3,r0,r1,r2,r3,t0,t1,t2,t3,a0,a1,a2,a3;
            HVec fh0,fh1,xh0,xh1;
            Reg::LoadAlign(w0e,wsF+0);   Reg::LoadAlign(w0o,wsF+64);
            Reg::LoadAlign(w1e,wsF+128); Reg::LoadAlign(w1o,wsF+192);
            Reg::Duplicate(two,2.f,mf);
            #pragma nounroll
            for (U r=0;r<32;++r) {
                U o=r*256u;
                Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(dsVal,dsP+r);
                Reg::LoadAlign(fh0,fixH+o); Reg::LoadAlign(fh1,fixH+o+128);
                Reg::Cast<float,half,CastEven>(u0,fh0,mh); Reg::Cast<float,half,CastOdd>(u1,fh0,mh);
                Reg::Cast<float,half,CastEven>(u2,fh1,mh); Reg::Cast<float,half,CastOdd>(u3,fh1,mh);
                Reg::Mul(u0,u0,w0e,mf); Reg::Mul(u1,u1,w0o,mf);
                Reg::Mul(u2,u2,w1e,mf); Reg::Mul(u3,u3,w1o,mf);
                Reg::Mul(u0,u0,dsVal,mf); Reg::Mul(u1,u1,dsVal,mf);
                Reg::Mul(u2,u2,dsVal,mf); Reg::Mul(u3,u3,dsVal,mf);
                Reg::Mins(u0,u0,40.f,mf); Reg::Mins(u1,u1,40.f,mf); Reg::Mins(u2,u2,40.f,mf); Reg::Mins(u3,u3,40.f,mf);
                Reg::Exp(u0,u0,mf);       Reg::Exp(u1,u1,mf);       Reg::Exp(u2,u2,mf);       Reg::Exp(u3,u3,mf);
                Reg::LoadAlign(xh0,xnH+o); Reg::LoadAlign(xh1,xnH+o+128);
                Reg::Adds(u0,u0,1.f,mf);  Reg::Adds(u1,u1,1.f,mf);  Reg::Adds(u2,u2,1.f,mf);  Reg::Adds(u3,u3,1.f,mf);
                vrec(r0,u0,mf,GetMaskMergeMode<AscendC::Mode::ZEROING>());
                vrec(r1,u1,mf,GetMaskMergeMode<AscendC::Mode::ZEROING>());
                vrec(r2,u2,mf,GetMaskMergeMode<AscendC::Mode::ZEROING>());
                vrec(r3,u3,mf,GetMaskMergeMode<AscendC::Mode::ZEROING>());
                Reg::Cast<float,half,CastEven>(x0,xh0,mh); Reg::Cast<float,half,CastOdd>(x1,xh0,mh);
                Reg::Mul(t0,u0,r0,mf);    Reg::Mul(t1,u1,r1,mf);    Reg::Mul(t2,u2,r2,mf);    Reg::Mul(t3,u3,r3,mf);
                Reg::Cast<float,half,CastEven>(x2,xh1,mh); Reg::Cast<float,half,CastOdd>(x3,xh1,mh);
                Reg::Sub(t0,two,t0,mf);   Reg::Sub(t1,two,t1,mf);   Reg::Sub(t2,two,t2,mf);   Reg::Sub(t3,two,t3,mf);
                Reg::Mul(u0,r0,t0,mf);    Reg::Mul(u1,r1,t1,mf);    Reg::Mul(u2,r2,t2,mf);    Reg::Mul(u3,r3,t3,mf);
                if constexpr (Init) {
                    Reg::Mul(a0,x0,u0,mf); Reg::Mul(a1,x1,u1,mf);
                    Reg::StoreAlign(acc+o,a0,mf);     Reg::StoreAlign(acc+o+64,a1,mf);
                    Reg::Mul(a2,x2,u2,mf); Reg::Mul(a3,x3,u3,mf);
                    Reg::StoreAlign(acc+o+128,a2,mf); Reg::StoreAlign(acc+o+192,a3,mf);
                } else {
                    Reg::LoadAlign(a0,acc+o);     Reg::LoadAlign(a1,acc+o+64);
                    Reg::Mula(a0,x0,u0,mf);       Reg::Mula(a1,x1,u1,mf);
                    Reg::StoreAlign(acc+o,a0,mf); Reg::StoreAlign(acc+o+64,a1,mf);
                    Reg::LoadAlign(a2,acc+o+128); Reg::LoadAlign(a3,acc+o+192);
                    Reg::Mula(a2,x2,u2,mf);       Reg::Mula(a3,x3,u3,mf);
                    Reg::StoreAlign(acc+o+128,a2,mf); Reg::StoreAlign(acc+o+192,a3,mf);
                }
            }
        }
        vectorDone();
    }
    template<U Sub1,bool Last115>
    __aicore__ inline void upSub32FinalizeS3M64(U ct,U m32,U accOff,U shgUbOff) {
        constexpr U sxUbOff=96*KiB+256u+Sub1*128u;
        constexpr U shgAccOff=99*KiB+Sub1*128u, maxAccOff=99*KiB+256u+Sub1*128u;
        auto acc=fp(accOff), sxP=fp(sxUbOff), shgP=fp(shgUbOff);
        auto gTmp=fp(110*KiB), mTmp=fp(118*KiB);
        __VEC_SCOPE__ {
            U nf=64u; Mask mf=Reg::UpdateMask<float>(nf);
            F s0,s1,s2,s3,sx,a0,a1,a2,a3,x0,x1,o0,o1;
            Reg::LoadAlign(s0,shgP+0);   Reg::LoadAlign(s1,shgP+64);
            Reg::LoadAlign(s2,shgP+128); Reg::LoadAlign(s3,shgP+192);
            #pragma nounroll
            for (U r=0;r<32;++r) {
                U o=r*256u;
                Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(sx,sxP+r);
                Reg::LoadAlign(a0,acc+o);     Reg::LoadAlign(a1,acc+o+64);
                Reg::LoadAlign(a2,acc+o+128); Reg::LoadAlign(a3,acc+o+192);
                Reg::Mul(a0,a0,sx,mf); Reg::Mul(a1,a1,sx,mf);
                Reg::Mul(a2,a2,sx,mf); Reg::Mul(a3,a3,sx,mf);
                Reg::Mul(x0,a0,s0,mf); Reg::Mula(x0,a1,s1,mf);
                Reg::Mula(x0,a2,s2,mf); Reg::Mula(x0,a3,s3,mf);
                Reg::StoreAlign(gTmp+r*64u,x0,mf);
                Reg::Abs(x0,a0,mf); Reg::Abs(x1,a1,mf); Reg::Max(x0,x0,x1,mf);
                Reg::Abs(x1,a2,mf); Reg::Max(x0,x0,x1,mf);
                Reg::Abs(x1,a3,mf); Reg::Max(x0,x0,x1,mf);
                Reg::StoreAlign(mTmp+r*64u,x0,mf);
                Reg::Interleave(o0,o1,a0,a1);
                Reg::StoreAlign(acc+8192u+o,o0,mf);     Reg::StoreAlign(acc+8192u+o+64,o1,mf);
                Reg::Interleave(o0,o1,a2,a3);
                Reg::StoreAlign(acc+8192u+o+128,o0,mf); Reg::StoreAlign(acc+8192u+o+192,o1,mf);
            }
        }
        vectorDone();
        U live32=m32<valid ? (valid-m32<32 ? valid-m32 : 32) : 0;
        if (live32<32) {
            fill(32*KiB+live32*1024,0.f,(32-live32)*256);
            fill(110*KiB+live32*256,0.f,(32-live32)*64);
            fill(118*KiB+live32*256,0.f,(32-live32)*64);
        }
        if constexpr (!Last115) {
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(work+Mixed+(ct*4096u+m32)*1024u,ptr(32*KiB),0,1,1024,0,0);
            if constexpr (Sub1==0) downOutSet<1>();
            else                   downOutSet<0>();
        }
        BlockReduceSum<float>(f(100*KiB),f(110*KiB),32,64,1,1,8);
        BlockReduceMax<float>(f(101*KiB),f(118*KiB),32,64,1,1,8); vectorDone();
        BlockReduceSum<float>(f(110*KiB),f(100*KiB),4,64,1,1,8);
        BlockReduceMax<float>(f(110*KiB+256),f(101*KiB),4,64,1,1,8); vectorDone();
        if (ct==0) {
            Adds(f(shgAccOff),f(110*KiB),0.f,32);
            Adds(f(maxAccOff),f(110*KiB+256),0.f,32);
        } else {
            Add(f(shgAccOff),f(shgAccOff),f(110*KiB),32);
            Max(f(maxAccOff),f(maxAccOff),f(110*KiB+256),32);
        }
        vectorDone();
        if constexpr (Last115) {
            push(904*KiB+(m32-32u)*4,99*KiB,256);
            push(920*KiB+(m32-32u)*4,99*KiB+256,256);
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(work+Mixed+(ct*4096u+m32)*1024u,ptr(32*KiB),0,1,1024,0,0);
            downOutSet<0>();
        } else {
            vFixSet<1>();
        }
    }
    template<U SIdx,bool Half1,U Subtile>
    __aicore__ inline void frontUpLaunch(U cp,U mNext) {
        constexpr U PairSlot=SIdx&1u;
        constexpr U WBase=Half1 ? 256*KiB : 0u, XnL1=512*KiB;
        constexpr U ColOff=Half1 ? 512u : 0u;
        constexpr U XSlot=PairSlot ? 32*KiB : 80*KiB;
        auto cb=reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        auto cc=reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr())+PairSlot*8192u;
        auto xa0=reinterpret_cast<__ca__ int8_t*>(a.GetPhyAddr())+Subtile*8192u;
        auto yb=reinterpret_cast<__cb__ int8_t*>(cb);
        if constexpr (!Half1 && Subtile==0) {
            if constexpr (SIdx==0)      WaitFlag<HardEvent::MTE2_MTE1>(1);
            else if constexpr (SIdx==1) WaitFlag<HardEvent::MTE2_MTE1>(2);
            else if constexpr (SIdx==2) WaitFlag<HardEvent::MTE2_MTE1>(3);
            else                        WaitFlag<HardEvent::MTE2_MTE1>(4);
        }
        load_cbuf_to_cb(cb,cache(WBase+SIdx*65536u),0,128,1,0,0,inc);
        edge<HardEvent::MTE1_M>();
        mad(cc,xa0,     yb,      32,128,256,0,0,0,false,false,true);
        mad(cc,xa0+4096,yb+32768,32,128,256,0,0,0,false,false,false);
        upMFixSet<PairSlot>();
        if constexpr (SIdx==1) edge<HardEvent::MTE3_MTE1>();
        copy_cbuf_to_ubuf(ptr(XSlot),cache(XnL1+SIdx*65536u+Subtile*32768u+ColOff),0,32,16,16,0);
        SetFlag<HardEvent::MTE1_V>(PairSlot);
        if constexpr (Half1) {
            if constexpr (SIdx==0) {
                SetFlag<HardEvent::MTE1_MTE2>(1); WaitFlag<HardEvent::MTE1_MTE2>(1);
                if (mNext!=0) copy_gm_to_cbuf(cache(XnL1+0*65536u+Subtile*32768u),work+XN+(0*4096u+mNext+Subtile*32u)*4096u+cp*1024u,0,32,32,96,0,PAD_NONE);
                if constexpr (Subtile==1) SetFlag<HardEvent::MTE2_MTE1>(1);
            } else if constexpr (SIdx==1) {
                SetFlag<HardEvent::MTE1_MTE2>(2); WaitFlag<HardEvent::MTE1_MTE2>(2);
                if (mNext!=0) copy_gm_to_cbuf(cache(XnL1+1*65536u+Subtile*32768u),work+XN+(1*4096u+mNext+Subtile*32u)*4096u+cp*1024u,0,32,32,96,0,PAD_NONE);
                if constexpr (Subtile==1) SetFlag<HardEvent::MTE2_MTE1>(2);
            } else if constexpr (SIdx==2) {
                SetFlag<HardEvent::MTE1_MTE2>(3); WaitFlag<HardEvent::MTE1_MTE2>(3);
                if (mNext!=0) copy_gm_to_cbuf(cache(XnL1+2*65536u+Subtile*32768u),work+XN+(2*4096u+mNext+Subtile*32u)*4096u+cp*1024u,0,32,32,96,0,PAD_NONE);
                if constexpr (Subtile==1) SetFlag<HardEvent::MTE2_MTE1>(3);
            } else {
                SetFlag<HardEvent::MTE1_MTE2>(4); WaitFlag<HardEvent::MTE1_MTE2>(4);
                if (mNext!=0) copy_gm_to_cbuf(cache(XnL1+3*65536u+Subtile*32768u),work+XN+(3*4096u+mNext+Subtile*32u)*4096u+cp*1024u,0,32,32,96,0,PAD_NONE);
                if constexpr (Subtile==1) SetFlag<HardEvent::MTE2_MTE1>(4);
            }
        }
    }
    template<U SIdx>
    __aicore__ inline void frontUpDrain() {
        constexpr U PairSlot=SIdx&1u;
        constexpr U FixSlot=PairSlot ? 110*KiB : 64*KiB;
        auto cc=reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr())+PairSlot*8192u;
        vFixWait<PairSlot>();
        upMFixWait<PairSlot>();
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(FixSlot)),cc,
                             0,256,32,256,32,0,0,10,0,false,true,0ULL,0,false,false,0,false,false,false,false);
        edge<HardEvent::FIX_M>();
        if constexpr (PairSlot==0) { set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0); }
        else                       { set_flag(PIPE_FIX,PIPE_V,EVENT_ID1); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID1); }
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
    }
    template<U SIdx,bool Half1,U Subtile>
    __aicore__ inline void frontUpConsume() {
        constexpr U PairSlot=SIdx&1u;
        constexpr U FixSlot=PairSlot ? 110*KiB : 64*KiB, XSlot=PairSlot ? 32*KiB : 80*KiB;
        constexpr U WsBase=102*KiB+(Half1 ? 4096u : 0u);
        WaitFlag<HardEvent::MTE1_V>(PairSlot);
        if constexpr (SIdx==0) {
            if constexpr (Subtile==0) downOutDrain<1>();
            else                      downOutDrain<0>();
        }
        upVec32Fp32<(SIdx==0)>(0,FixSlot,XSlot,96*KiB+Subtile*128u,WsBase+SIdx*1024u);
        if constexpr (SIdx<2 || (SIdx==2 && !(Half1 && Subtile==1))) {
            vFixSet<PairSlot>();
        }
    }
    template<bool Half1,U Subtile>
    __aicore__ inline void frontUpRunSubtile(U cp,U m64,U mNext) {
        if constexpr (!Half1 && Subtile==0) {
            edge<HardEvent::V_MTE1>();
            frontUpLaunch<0,Half1,Subtile>(cp,mNext);
        }
        frontUpDrain<0>();
        frontUpLaunch<1,Half1,Subtile>(cp,mNext);
        frontUpConsume<0,Half1,Subtile>();

        frontUpDrain<1>();
        frontUpLaunch<2,Half1,Subtile>(cp,mNext);
        frontUpConsume<1,Half1,Subtile>();

        frontUpDrain<2>();
        frontUpLaunch<3,Half1,Subtile>(cp,mNext);
        frontUpConsume<2,Half1,Subtile>();

        frontUpDrain<3>();
        if constexpr (Subtile==0)       frontUpLaunch<0,Half1,1>(cp,mNext);
        else if constexpr (!Half1)      frontUpLaunch<0,true,0>(cp,mNext);
        frontUpConsume<3,Half1,Subtile>();
        upSub32FinalizeS3M64<Subtile,(Half1 && Subtile==1)>(cp*2u+(Half1 ? 1u : 0u),m64+Subtile*32u,0,
                                                            Half1 ? 98*KiB : 97*KiB);
    }
    template<bool Half1>
    __aicore__ inline void upTileM64_Fp32(U cp,U m64,U mNext) {
        if constexpr (!Half1) {
            vFixSet<0>();
            vFixSet<1>();
        }
        frontUpRunSubtile<Half1,0>(cp,m64,mNext);
        frontUpRunSubtile<Half1,1>(cp,m64,mNext);
    }
    template<U Slot> __aicore__ inline void pubMte2Set() {
        if constexpr (Slot==0) SetFlag<HardEvent::MTE2_V>(0);
        else                   SetFlag<HardEvent::MTE2_V>(1);
    }
    template<U Slot> __aicore__ inline void pubMte2Wait() {
        if constexpr (Slot==0) WaitFlag<HardEvent::MTE2_V>(0);
        else                   WaitFlag<HardEvent::MTE2_V>(1);
    }
    // 3-Pipe Overlapped Exact-FP32 32-Row Mixed (32 MiB) -> Exact INT8 A2 (a2Cos=1.0, routerCos=0.99999985, ffnCos=0.999985!)
    template<U Ct,U InSlot,U OutSlot>
    __aicore__ inline void publishA2F32Step(U m32,U invFOff) {
        constexpr U inUb=InSlot ? 32*KiB : 0u;
        constexpr U nextInUb=InSlot ? 0u : 32*KiB;
        constexpr U outUb=OutSlot ? 88*KiB : 80*KiB;
        pubMte2Wait<InSlot>();
        if constexpr (Ct+1<8) {
            if constexpr (Ct>=1) {
                if constexpr (InSlot==0) WaitFlag<HardEvent::V_MTE2>(1);
                else                     WaitFlag<HardEvent::V_MTE2>(0);
            }
            copy_gm_to_ubuf(ptr(nextInUb),work+Mixed+((Ct+1u)*4096u+m32)*1024u,0,1,1024,0,0);
            pubMte2Set<1u-InSlot>();
        }
        frontQuant256<32>(inUb,invFOff);
        if constexpr (Ct+2<8) {
            if constexpr (InSlot==0) SetFlag<HardEvent::V_MTE2>(0);
            else                     SetFlag<HardEvent::V_MTE2>(1);
        }
        if constexpr (Ct>=2) downOutDrain<OutSlot>();
        Cast(ub.ReinterpretCast<int8_t>()[outUb],h(64*KiB),RoundMode::CAST_RINT,8192); vectorDone();
        edge<HardEvent::V_MTE3>();
        // A2 NZ [k32][row][32]: m32 is 32-row aligned and never straddles an M128 tile (ZERO VGATHER2!).
        GM_ADDR targetA2=work+nz(A2,m32,Ct*256u);
        #pragma unroll
        for (U k32=0;k32<8u;++k32) {
            copy_ubuf_to_gm(targetA2+k32*4096u,ptr(outUb+k32*32u),0,32,1,7,0);
        }
        downOutSet<OutSlot>();
    }
    __aicore__ __attribute__((noinline)) void upMixAndPublishF16(U weights,U shgW) {
        constexpr U UpW0=0, UpW1=256*KiB, UpXnL1=512*KiB, UpD8=768*KiB, UpShg=896*KiB;
        constexpr U UpShgAcc=904*KiB, UpMaxAcc=920*KiB, UpDsF=936*KiB, UpSxF=952*KiB, UpInvF=968*KiB;
        static_assert(UpInvF+16*KiB<=1008*KiB);
        auto ca=reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());

        read(0,bank+shgW,8192);
        {
            auto swIn=fp(0), swOut=fp(8*KiB);
            __VEC_SCOPE__ {
                U c64=64u; Mask m64=Reg::UpdateMask<float>(c64);
                I lane,idxE,idxO; F ve,vo;
                Reg::Arange<int32_t>(lane,0);
                Reg::Muls(idxE,lane,2,m64);
                Reg::Adds(idxO,idxE,1,m64);
                #pragma nounroll
                for (U blk=0;blk<16;++blk) {
                    Reg::Gather(ve,swIn+blk*128,(Index&)idxE,m64);
                    Reg::Gather(vo,swIn+blk*128,(Index&)idxO,m64);
                    Reg::StoreAlign(swOut+blk*128,ve,m64);
                    Reg::StoreAlign(swOut+blk*128+64,vo,m64);
                }
            }
            vectorDone();
        }
        push(UpShg,8*KiB,8192);
        read(0,work+DS,padded*4);
        Muls(f(0),f(0),-1.f,padded); vectorDone();
        push(UpDsF,0,padded*4);
        read(0,work+SX,padded*4);
        Muls(f(0),f(0),0.25f,padded); vectorDone();
        push(UpSxF,0,padded*4);

        for (U cp=0;cp<4;++cp) {
            // One MTE2 ownership interval for both weight banks and the scales.
            edge<HardEvent::MTE1_MTE2>(); edge<HardEvent::V_MTE2>();
            for (U s=0;s<4;++s) {
                GM_ADDR wBase=bank+weights+(s*4+cp)*W8;
                copy_gm_to_cbuf(cache(UpW0+s*65536),wBase,0,2,1024,0,0,PAD_NONE);
                copy_gm_to_cbuf(cache(UpW1+s*65536),wBase+65536,0,2,1024,0,0,PAD_NONE);
                copy_gm_to_ubuf(ptr(s*512),wBase+131072,0,2,16,0,48);
            }
            edge<HardEvent::MTE2_MTE1>(); edge<HardEvent::MTE2_V>();
            {
                auto sh=reinterpret_cast<Halves>(ptr(0));
                auto df=fp(102*KiB);
                __VEC_SCOPE__ {
                    U nf=64u, nh=128u; Mask mf=Reg::UpdateMask<float>(nf), mh=Reg::UpdateMask<half>(nh);
                    HVec h0,h1; F e,o;
                    #pragma nounroll
                    for (U s=0;s<8;++s) {
                        Reg::LoadAlign(h0,sh+s*256u); Reg::LoadAlign(h1,sh+s*256u+128u);
                        Reg::Cast<float,half,CastEven>(e,h0,mh); Reg::Cast<float,half,CastOdd>(o,h0,mh);
                        Reg::StoreAlign(df+s*256u,e,mf); Reg::StoreAlign(df+s*256u+64u,o,mf);
                        Reg::Cast<float,half,CastEven>(e,h1,mh); Reg::Cast<float,half,CastOdd>(o,h1,mh);
                        Reg::StoreAlign(df+s*256u+128u,e,mf); Reg::StoreAlign(df+s*256u+192u,o,mf);
                    }
                }
                vectorDone();
            }
            pull(97*KiB,UpShg+cp*2048,2048);

            // Prefetch m64=0 XN_L1 (4 streams x 64 rows x 1024 B = 256 KiB)!
            edge<HardEvent::MTE1_MTE2>();
            copy_gm_to_cbuf(cache(UpXnL1+0*65536u),work+XN+(0*4096u+0u)*4096u+cp*1024u,0,64,32,96,0,PAD_NONE); SetFlag<HardEvent::MTE2_MTE1>(1);
            copy_gm_to_cbuf(cache(UpXnL1+1*65536u),work+XN+(1*4096u+0u)*4096u+cp*1024u,0,64,32,96,0,PAD_NONE); SetFlag<HardEvent::MTE2_MTE1>(2);
            copy_gm_to_cbuf(cache(UpXnL1+2*65536u),work+XN+(2*4096u+0u)*4096u+cp*1024u,0,64,32,96,0,PAD_NONE); SetFlag<HardEvent::MTE2_MTE1>(3);
            copy_gm_to_cbuf(cache(UpXnL1+3*65536u),work+XN+(3*4096u+0u)*4096u+cp*1024u,0,64,32,96,0,PAD_NONE); SetFlag<HardEvent::MTE2_MTE1>(4);
            downOutSet<0>();
            downOutSet<1>();

            for (U m512=0;m512<valid;m512+=512) {
                U rem512=valid-m512;
                U n64=rem512<512 ? (rem512+63)/64 : 8u;
                ingress(UpD8,work+D8+m512*256,n64*16384);
                for (U h64=0;h64<n64;++h64) {
                    U m64=m512+h64*64u;
                    U mNext=(m64+64u<valid) ? (m64+64u) : 0u;
                    pull(96*KiB,UpDsF+m64*4,256,2,UpSxF-UpDsF-256);
                    if (cp!=0) pull(99*KiB,UpShgAcc+m64*4,256,2,UpMaxAcc-UpShgAcc-256);
                    // Load 64 rows D8 -> L0A ONCE, reused across BOTH Half0 (4 streams) & Half1 (4 streams)!
                    edge<HardEvent::V_MTE1>();
                    for (U sub=0;sub<2;++sub)
                        for (U part=0;part<2;++part)
                            for (U r=0;r<2;++r)
                                load_cbuf_to_ca(ca+sub*8192+part*4096+r*2048,
                                                cache(UpD8+h64*16384+part*8192+(sub*2+r)*512),0,4,4,0,0,inc);
                    upTileM64_Fp32<false>(cp,m64,mNext);
                    upTileM64_Fp32<true> (cp,m64,mNext);
                }
            }
            WaitFlag<HardEvent::MTE2_MTE1>(1); WaitFlag<HardEvent::MTE2_MTE1>(2);
            WaitFlag<HardEvent::MTE2_MTE1>(3); WaitFlag<HardEvent::MTE2_MTE1>(4);
            downOutDrain<0>();
            downOutDrain<1>();
        }
        edge<HardEvent::MTE3_MTE2>();

        // Finalize Gate & S2 + exact FP32 InvScale into L1, then 3-pipe 32-row FP32 Mixed -> 8 MiB A2!
        for (U m64=0;m64<padded;m64+=64) {
            if (m64<valid) {
                U live64=valid-m64<64 ? valid-m64 : 64u;
                pull(98*KiB,UpShgAcc+m64*4,256);
                {
                    auto gSums=fp(98*KiB);
                    __VEC_SCOPE__ {
                        U n=64u; Mask m=Reg::UpdateMask<float>(n), keep;
                        I lane,bound; F x,y,z,two;
                        Reg::Arange<int32_t>(lane,0); Reg::Duplicate(bound,int(live64),m);
                        Reg::Duplicate(z,0.f,m); Reg::Duplicate(two,2.f,m);
                        Reg::LoadAlign(x,gSums); sigFp32Fast(y,x,two,m);
                        Reg::Compare<int32_t,CMPMODE::LT>(keep,lane,bound,m);
                        Reg::Select(y,y,z,keep);
                        Reg::StoreAlign(gSums,y,m);
                    }
                    vectorDone();
                }
                writeNoMte2(work+Gate+m64*4,98*KiB,256);

                pull(MaxRow,UpMaxAcc+m64*4,256);
                scalesInv();
                writeNoMte2(work+S2+m64*4,Scale,256);
                push(UpInvF+m64*4,TmpRow,256);
            } else {
                fill(Scale,0.f,64);
                writeNoMte2(work+Gate+m64*4,Scale,256);
                writeNoMte2(work+S2+m64*4,Scale,256);
            }
        }
        for (U m64=0;m64<padded;m64+=64) {
            if (m64<valid) {
                pull(112*KiB,UpInvF+m64*4,256);
                for (U sub=0;sub<2;++sub) {
                    U m32=m64+sub*32u;
                    if (m32<valid) {
                        edge<HardEvent::V_MTE2>();
                        copy_gm_to_ubuf(ptr(0),work+Mixed+(0u*4096u+m32)*1024u,0,1,1024,0,0);
                        pubMte2Set<0>();
                        publishA2F32Step<0,0,0>(m32,112*KiB+sub*128u);
                        publishA2F32Step<1,1,1>(m32,112*KiB+sub*128u);
                        publishA2F32Step<2,0,0>(m32,112*KiB+sub*128u);
                        publishA2F32Step<3,1,1>(m32,112*KiB+sub*128u);
                        publishA2F32Step<4,0,0>(m32,112*KiB+sub*128u);
                        publishA2F32Step<5,1,1>(m32,112*KiB+sub*128u);
                        publishA2F32Step<6,0,0>(m32,112*KiB+sub*128u);
                        publishA2F32Step<7,1,1>(m32,112*KiB+sub*128u);
                        downOutDrain<0>(); downOutDrain<1>();
                    } else {
                        fill(80*KiB,0.f,2048);
                        for (U ct=0;ct<8;++ct) writeNoMte2(work+nz(A2,m32,ct*256),80*KiB,1024,8,3072);
                    }
                }
            } else {
                fill(80*KiB,0.f,4096);
                for (U ct=0;ct<8;++ct) writeNoMte2(work+nz(A2,m64,ct*256),80*KiB,2048,8,2048);
            }
        }
        edge<HardEvent::MTE3_MTE2>();
    }
