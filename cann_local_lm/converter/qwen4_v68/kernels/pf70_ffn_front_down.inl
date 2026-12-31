    template<U Slot> __aicore__ static constexpr U slotOff() { return Slot ? 2*W4 : 0u; }
    template<U Slot> __aicore__ static constexpr U riSlotOff() { return Slot ? (RouteInput+128*KiB) : RouteInput; }

    template<U Slot> __aicore__ inline void mte2Signal() {
        if constexpr (Slot==0) set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID2);
        else                   set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID3);
    }
    template<U Slot> __aicore__ inline void mte2Acquire() {
        if constexpr (Slot==0) wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID2);
        else                   wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID3);
    }
    template<U Slot> __aicore__ inline void mte1Release() {
        if constexpr (Slot==0) set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID2);
        else                   set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID3);
    }
    template<U Slot> __aicore__ inline void mte1WaitFree() {
        if constexpr (Slot==0) wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID2);
        else                   wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID3);
    }
    template<U Slot> __aicore__ inline void riPrefetch(GM_ADDR addr) {
        copy_gm_to_cbuf(cache(riSlotOff<Slot>()),addr,0,4,1024,0,0,PAD_NONE);
        if constexpr (Slot==0) set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID4);
        else                   set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID5);
    }
    template<U Slot> __aicore__ inline void riAcquire() {
        if constexpr (Slot==0) wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID4);
        else                   wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID5);
    }
    template<U Slot> __aicore__ inline void riRelease() {
        if constexpr (Slot==0) set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID4);
        else                   set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID5);
    }
    template<U Slot> __aicore__ inline void riWaitFree() {
        if constexpr (Slot==0) wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID4);
        else                   wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID5);
    }
    template<U Slot> __aicore__ inline void wPrefetch(GM_ADDR addr) {
        constexpr U dst=slotOff<Slot>();
        copy_gm_to_cbuf(cache(dst),addr,0,8,1056,0,0,PAD_NONE);
        mte2Signal<Slot>();
    }
    template<U Slot=0> __aicore__ static constexpr U w3RawSlotOff() {
        return Slot==0 ? W3RawL1 : (Slot==1 ? W3Raw1L1 : R160W3_Raw1);
    }
    template<U Slot=0> __aicore__ inline void w3RawPrefetch(GM_ADDR addr,bool skipCopy=false) {
        constexpr U dst=w3RawSlotOff<Slot>();
        if (!skipCopy) copy_gm_to_cbuf(cache(dst),addr,0,1,6400,0,0,PAD_NONE);
        mte2Signal<Slot>();
    }
    template<U Id=0> __aicore__ inline void mTailPrefetch(U dstL1,GM_ADDR addr) {
        copy_gm_to_cbuf(cache(dstL1),addr,0,1,1536,0,0,PAD_NONE);
        set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID5);
    }
    template<U Id=0> __aicore__ inline void mTailWait() { wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID5); }
    template<U Id=0> __aicore__ inline void riBulkPrefetch(U dstL1,GM_ADDR addr,U nBlocks32) {
        copy_gm_to_cbuf(cache(dstL1),addr,0,1,nBlocks32,0,0,PAD_NONE);
        set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID4);
    }
    template<U Id=0> __aicore__ inline void riBulkWait() { wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID4); }
    template<U Slot=0> __aicore__ inline void w3RawWait() {
        mte2Acquire<Slot>();
    }
    __aicore__ inline void edgeVFix() {
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID0); wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
    }
    template<U Slot> __aicore__ inline void downOutSet() {
        if constexpr (Slot==0) set_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
        else                   set_flag(PIPE_MTE3,PIPE_V,EVENT_ID5);
    }
    template<U Slot> __aicore__ inline void downOutDrain() {
        if constexpr (Slot==0) wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID4);
        else                   wait_flag(PIPE_MTE3,PIPE_V,EVENT_ID5);
    }
    template<U Id=0> __aicore__ inline void mDownPullSet() { SetFlag<HardEvent::MTE1_V>(6); }
    template<U Id=0> __aicore__ inline void mDownPullWait() { WaitFlag<HardEvent::MTE1_V>(6); }
    template<U Slot> __aicore__ inline void asyncWriteIssue(GM_ADDR dst,U src,U width,U count=1,U gap=0) {
        edge<HardEvent::V_MTE3>();
        copy_ubuf_to_gm(dst,ptr(src),0,count,width/32,0,gap/32);
        downOutSet<Slot>();
    }
    template<U Slot> __aicore__ inline void downOutIssue(GM_ADDR dst,U H) {
        asyncWriteIssue<Slot>(dst,Slot*16*KiB,512,H,3584);
    }
    __aicore__ inline void writeNoMte2(GM_ADDR dst,U src,U width,U count=1,U gap=0) {
        edge<HardEvent::V_MTE3>();
        copy_ubuf_to_gm(dst,ptr(src),0,count,width/32,0,gap/32);
        edge<HardEvent::MTE3_V>();
    }
    __aicore__ inline void packStride8To64(U srcOff,U dstOff,U live=64) {
        auto src=fp(srcOff), dst=fp(dstOff);
        __VEC_SCOPE__ {
            U n=64u; Mask m=Reg::UpdateMask<float>(n), keep;
            I lane,idx,bound; F v,z;
            Reg::Arange<int32_t>(lane,0); Reg::Muls(idx,lane,8,m);
            Reg::Gather(v,src,(Index&)idx,m);
            Reg::Duplicate(bound,int(live),m); Reg::Duplicate(z,0.f,m);
            Reg::Compare<int32_t,CMPMODE::LT>(keep,lane,bound,m);
            Reg::Select(v,v,z,keep);
            Reg::StoreAlign(dst,v,m);
        }
        vectorDone();
    }

    // Fast 1x-GM-read L1-buffered prepareFast (opt1=0):
    __aicore__ __attribute__((noinline)) void prepareFast(U norm) {
        ingress(512*KiB,bank+norm,32768);
        for (U row=0;row<valid;row+=16) {
            U live16=valid-row<16 ? valid-row : 16;
            edge<HardEvent::MTE1_MTE2>();
            copy_gm_to_cbuf(cache(0),work+row*32768,0,live16,1024,0,0,PAD_NONE);
            edge<HardEvent::MTE2_MTE1>();

            fill(MaxRow,0.f,64);
            fill(76*KiB,0.f,512);
            for (U s=0;s<4;++s) {
                fill(72*KiB,0.f,512);
                for (U j=0;j<2048;j+=256) {
                    pull(0,s*8192+j*4,1024,live16,31744);
                    auto x=fp(0), sq=fp(72*KiB);
                    __VEC_SCOPE__ {
                        U n=64u, c1=1u; Mask m=Reg::UpdateMask<float>(n), m1=Reg::UpdateMask<float>(c1);
                        F v0,v1,v2,v3,acc,sm,prev;
                        #pragma nounroll
                        for (U r=0;r<live16;++r) {
                            U b=r*256;
                            Reg::LoadAlign(v0,x+b);     Reg::Mul(acc,v0,v0,m);
                            Reg::LoadAlign(v1,x+b+64);  Reg::Mul(v1,v1,v1,m); Reg::Add(acc,acc,v1,m);
                            Reg::LoadAlign(v2,x+b+128); Reg::Mul(v2,v2,v2,m); Reg::Add(acc,acc,v2,m);
                            Reg::LoadAlign(v3,x+b+192); Reg::Mul(v3,v3,v3,m); Reg::Add(acc,acc,v3,m);
                            Reg::Reduce<Reg::ReduceType::SUM>(sm,acc,m);
                            Reg::LoadAlign(prev,sq+r*8); Reg::Add(sm,sm,prev,m1);
                            Reg::StoreAlign(sq+r*8,sm,m1);
                        }
                    }
                    vectorDone();
                }
                packStride8To64(72*KiB,Norm+s*256);
                auto rn=fp(Norm+s*256);
                __VEC_SCOPE__ {
                    U n=64u; Mask m=Reg::UpdateMask<float>(n); F v,one;
                    Reg::Duplicate(one,1.f,m);
                    Reg::LoadAlign(v,rn); Reg::Muls(v,v,1.f/2048.f,m); Reg::Adds(v,v,1.e-6f,m);
                    Reg::Sqrt(v,v,m); Reg::Div(v,one,v,m); Reg::StoreAlign(rn,v,m);
                }
                vectorDone();
                pull(64*KiB,512*KiB+s*8192,8192);
                for (U j=0;j<2048;j+=256) {
                    pull(0,s*8192+j*4,1024,live16,31744);
                    auto x=fp(0), nw=fp(64*KiB)+j, ir=fp(Norm+s*256), mx=fp(76*KiB);
                    __VEC_SCOPE__ {
                        U n=64u, c1=1u; Mask m=Reg::UpdateMask<float>(n), m1=Reg::UpdateMask<float>(c1);
                        F w0,w1,w2,w3,v0,v1,v2,v3,am,rm,prev;
                        Reg::LoadAlign(w0,nw);     Reg::LoadAlign(w1,nw+64);
                        Reg::LoadAlign(w2,nw+128); Reg::LoadAlign(w3,nw+192);
                        #pragma nounroll
                        for (U r=0;r<live16;++r) {
                            float invR=ir[r]; U b=r*256;
                            Reg::LoadAlign(v0,x+b);     Reg::Muls(v0,v0,invR,m); Reg::Mul(v0,v0,w0,m); Reg::Abs(am,v0,m);
                            Reg::LoadAlign(v1,x+b+64);  Reg::Muls(v1,v1,invR,m); Reg::Mul(v1,v1,w1,m); Reg::Abs(v1,v1,m); Reg::Max(am,am,v1,m);
                            Reg::LoadAlign(v2,x+b+128); Reg::Muls(v2,v2,invR,m); Reg::Mul(v2,v2,w2,m); Reg::Abs(v2,v2,m); Reg::Max(am,am,v2,m);
                            Reg::LoadAlign(v3,x+b+192); Reg::Muls(v3,v3,invR,m); Reg::Mul(v3,v3,w3,m); Reg::Abs(v3,v3,m); Reg::Max(am,am,v3,m);
                            Reg::Reduce<Reg::ReduceType::MAX>(rm,am,m);
                            Reg::LoadAlign(prev,mx+r*8); Reg::Max(rm,rm,prev,m1);
                            Reg::StoreAlign(mx+r*8,rm,m1);
                        }
                    }
                    vectorDone();
                }
            }
            packStride8To64(76*KiB,MaxRow);
            scalesInvH();
            {
                auto fac=fp(Factors), ifac=fp(80*KiB);
                __VEC_SCOPE__ {
                    U n=64u; Mask m=Reg::UpdateMask<float>(n); F v,one;
                    Reg::Duplicate(one,1.f,m); Reg::LoadAlign(v,fac);
                    Reg::Maxs(v,v,1.e-12f,m); Reg::Div(v,one,v,m); Reg::StoreAlign(ifac,v,m);
                }
                vectorDone();
            }
            write(work+Meta+row*4,Scale,64);
            write(work+SX+row*4,Factors,64);

            for (U s=0;s<4;++s) {
                pull(64*KiB,512*KiB+s*8192,8192);
                for (U j=0;j<2048;j+=256) {
                    pull(0,s*8192+j*4,1024,live16,31744);
                    if (live16<16) {
                        for (U r=live16;r<16;++r) fill(r*1024,0.f,256);
                    }
                    auto x=fp(0), nw=fp(64*KiB)+j, ir=fp(Norm+s*256), ifac=fp(80*KiB), isc=fp(TmpRow);
                    auto xnF=fp(16*KiB), a8F=fp(32*KiB);
                    __VEC_SCOPE__ {
                        U n=64u; Mask m=Reg::UpdateMask<float>(n);
                        F w0,w1,w2,w3,v,q;
                        Reg::LoadAlign(w0,nw);     Reg::LoadAlign(w1,nw+64);
                        Reg::LoadAlign(w2,nw+128); Reg::LoadAlign(w3,nw+192);
                        #pragma nounroll
                        for (U r=0;r<16;++r) {
                            float invR=ir[r], fInv=ifac[r], sInv=isc[r];
                            U b=r*256;
                            Reg::LoadAlign(v,x+b);     Reg::Muls(v,v,invR,m); Reg::Mul(v,v,w0,m);
                            Reg::Muls(q,v,fInv,m); Reg::Maxs(q,q,-16.f,m); Reg::Mins(q,q,16.f,m); Reg::StoreAlign(xnF+b,q,m);
                            Reg::Muls(q,v,sInv,m); Reg::Maxs(q,q,-127.f,m); Reg::Mins(q,q,127.f,m); Reg::StoreAlign(a8F+b,q,m);

                            Reg::LoadAlign(v,x+b+64);  Reg::Muls(v,v,invR,m); Reg::Mul(v,v,w1,m);
                            Reg::Muls(q,v,fInv,m); Reg::Maxs(q,q,-16.f,m); Reg::Mins(q,q,16.f,m); Reg::StoreAlign(xnF+b+64,q,m);
                            Reg::Muls(q,v,sInv,m); Reg::Maxs(q,q,-127.f,m); Reg::Mins(q,q,127.f,m); Reg::StoreAlign(a8F+b+64,q,m);

                            Reg::LoadAlign(v,x+b+128); Reg::Muls(v,v,invR,m); Reg::Mul(v,v,w2,m);
                            Reg::Muls(q,v,fInv,m); Reg::Maxs(q,q,-16.f,m); Reg::Mins(q,q,16.f,m); Reg::StoreAlign(xnF+b+128,q,m);
                            Reg::Muls(q,v,sInv,m); Reg::Maxs(q,q,-127.f,m); Reg::Mins(q,q,127.f,m); Reg::StoreAlign(a8F+b+128,q,m);

                            Reg::LoadAlign(v,x+b+192); Reg::Muls(v,v,invR,m); Reg::Mul(v,v,w3,m);
                            Reg::Muls(q,v,fInv,m); Reg::Maxs(q,q,-16.f,m); Reg::Mins(q,q,16.f,m); Reg::StoreAlign(xnF+b+192,q,m);
                            Reg::Muls(q,v,sInv,m); Reg::Maxs(q,q,-127.f,m); Reg::Mins(q,q,127.f,m); Reg::StoreAlign(a8F+b+192,q,m);
                        }
                    }
                    vectorDone();
                    Cast(h(48*KiB),f(16*KiB),RoundMode::CAST_RINT,4096); vectorDone();
                    write(work+xnOffset(row,s*2048+j),48*KiB,512,live16,3584);
                    auto ints=ub.ReinterpretCast<int32_t>()[16*KiB/4];
                    Cast(ints,f(32*KiB),RoundMode::CAST_RINT,4096); vectorDone();
                    Cast(f(32*KiB),ints,RoundMode::CAST_NONE,4096); vectorDone();
                    Cast(h(48*KiB),f(32*KiB),RoundMode::CAST_RINT,4096); vectorDone();
                    Cast(ub.ReinterpretCast<int8_t>()[56*KiB],h(48*KiB),RoundMode::CAST_RINT,4096); vectorDone();
                    auto qsrc=reinterpret_cast<__ubuf__ int32_t*>(ptr(56*KiB));
                    auto qdst=reinterpret_cast<__ubuf__ int32_t*>(ptr(48*KiB));
                    __VEC_SCOPE__ {
                        U c8=8u; Mask m8=Reg::UpdateMask<int32_t>(c8);
                        Reg::RegTensor<int32_t> vv;
                        #pragma nounroll
                        for (U r=0;r<16;++r) {
                            #pragma nounroll
                            for (U k32=0;k32<8;++k32) {
                                Reg::LoadAlign(vv,qsrc+r*64+k32*8);
                                Reg::StoreAlign(qdst+k32*128+r*8,vv,m8);
                            }
                        }
                    }
                    vectorDone();
                    write(work+nz(A8,row,s*2048+j),48*KiB,512,8,3584);
                }
            }
        }
        U rowPad=(valid+15)&~15u;
        if (rowPad<padded) {
            fill(48*KiB,0.f,1024);
            for (U row=rowPad;row<padded;row+=16) {
                write(work+Meta+row*4,48*KiB,64);
                write(work+SX+row*4,48*KiB,64);
                for (U k=0;k<8192;k+=256) write(work+nz(A8,row,k),48*KiB,512,8,3584);
            }
        }
    }

    // Wave-6c Async 2-span A2 prefetch + continuous 8-group Dual-Fix 4xM=32 W8_G256 (0 mid-span drain, optional fused FP16 scale-out!):
    template<bool DrainPrevMte3=false,bool FuseFinalH=false,bool DrainOnlyEv4=false>
    __aicore__ inline void w8Run4SpanAsyncM32(U aBase,U m128,U kOff,bool firstInit,U rowScHOff=ScaleH) {
        w8Prefetch4Spans(Input,aBase,m128,kOff);
        w8Pipe4M32<8,false,DrainPrevMte3,true,FuseFinalH,DrainOnlyEv4>(Input,65536,0,W8,ScBatchUb,firstInit,rowScHOff);
    }

    // Round in FP32 before narrowing, identically for D8 and A2. The packed
    // half tile is disjoint from the input, so A2 can release MTE2 early.
    template<U Rows>
    __aicore__ inline void frontQuant256(U inOff,U invOff) {
        auto x=fp(inOff), inv=fp(invOff);
        auto q=reinterpret_cast<Halves>(ptr(64*KiB));
        __VEC_SCOPE__ {
            U n=64; Mask m=Reg::UpdateMask<float>(n);
            F v0,v1,v2,v3,iv; I i0,i1,i2,i3; HVec h0,h1,h2,h3;
            #pragma nounroll
            for (U r=0;r<Rows;++r) {
                U o=r*256u;
                Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(iv,inv+r);
                Reg::LoadAlign(v0,x+o);     Reg::LoadAlign(v1,x+o+64);
                Reg::LoadAlign(v2,x+o+128); Reg::LoadAlign(v3,x+o+192);
                Reg::Mul(v0,v0,iv,m); Reg::Mul(v1,v1,iv,m); Reg::Mul(v2,v2,iv,m); Reg::Mul(v3,v3,iv,m);
                Reg::Maxs(v0,v0,-127.f,m); Reg::Maxs(v1,v1,-127.f,m); Reg::Maxs(v2,v2,-127.f,m); Reg::Maxs(v3,v3,-127.f,m);
                Reg::Mins(v0,v0,127.f,m); Reg::Mins(v1,v1,127.f,m); Reg::Mins(v2,v2,127.f,m); Reg::Mins(v3,v3,127.f,m);
                Reg::Cast<int32_t,float,CastF2IRint>(i0,v0,m); Reg::Cast<int32_t,float,CastF2IRint>(i1,v1,m);
                Reg::Cast<int32_t,float,CastF2IRint>(i2,v2,m); Reg::Cast<int32_t,float,CastF2IRint>(i3,v3,m);
                Reg::Cast<float,int32_t,CastI2FRint>(v0,i0,m); Reg::Cast<float,int32_t,CastI2FRint>(v1,i1,m);
                Reg::Cast<float,int32_t,CastI2FRint>(v2,i2,m); Reg::Cast<float,int32_t,CastI2FRint>(v3,i3,m);
                Reg::Cast<half,float,PackF32ToF16Ffn>(h0,v0,m); Reg::Cast<half,float,PackF32ToF16Ffn>(h1,v1,m);
                Reg::Cast<half,float,PackF32ToF16Ffn>(h2,v2,m); Reg::Cast<half,float,PackF32ToF16Ffn>(h3,v3,m);
                Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(q+o,h0,m);
                Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(q+o+64,h1,m);
                Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(q+o+128,h2,m);
                Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(q+o+192,h3,m);
            }
        }
        vectorDone();
    }
    template<U Rows>
    __aicore__ inline void frontNz256(U dstOff) {
        constexpr U temp=Rows==64 ? 0u : 96*KiB;
        Cast(ub.ReinterpretCast<int8_t>()[temp],h(64*KiB),RoundMode::CAST_RINT,Rows*256); vectorDone();
        auto src=reinterpret_cast<__ubuf__ int32_t*>(ptr(temp));
        auto dst=reinterpret_cast<__ubuf__ int32_t*>(ptr(dstOff));
        __VEC_SCOPE__ {
            U n=64; Mask m=Reg::UpdateMask<int32_t>(n);
            I idx,v; strip(idx,64,m);
            #pragma nounroll
            for (U k=0;k<8;++k) {
                #pragma nounroll
                for (U r=0;r<Rows;r+=8) {
                    Reg::Gather(v,src+r*64+k*8,(Index&)idx,m);
                    Reg::StoreAlign(dst+k*Rows*8+r*8,v,m);
                }
            }
        }
        vectorDone();
    }
    __aicore__ inline void downFinalizeF32(U row64,U live64,U metaL1Off) {
        if (!live64) {
            fill(Scale,0.f,64); writeNoMte2(work+DS+row64*4,Scale,256);
            fill(16*KiB,0.f,4096);
        } else {
            pull(Scale,metaL1Off,256);
            Muls(f(Scale),f(Scale),0.25f,64); vectorDone();
            auto acc=fp(0), scF=fp(Scale), mxF=fp(64*KiB);
            __VEC_SCOPE__ {
                U nf=64u; Mask mf=Reg::UpdateMask<float>(nf);
                F a0,a1,a2,a3,v0,v1,v2,v3,n0,n1,n2,n3,am,bm,two,rs;
                Reg::Duplicate(two,2.f,mf);
                #pragma nounroll
                for (U r=0;r<64;++r) {
                    U o=r*256u;
                    Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(rs,scF+r);
                    Reg::LoadAlign(a0,acc+o);     Reg::LoadAlign(a1,acc+o+64);
                    Reg::LoadAlign(a2,acc+o+128); Reg::LoadAlign(a3,acc+o+192);
                    Reg::Interleave(v0,v1,a0,a1); Reg::Interleave(v2,v3,a2,a3);
                    Reg::Mul(v0,v0,rs,mf); Reg::Mul(v1,v1,rs,mf);
                    Reg::Mul(v2,v2,rs,mf); Reg::Mul(v3,v3,rs,mf);
                    Reg::Neg(n0,v0,mf); Reg::Neg(n1,v1,mf);
                    Reg::Neg(n2,v2,mf); Reg::Neg(n3,v3,mf);
                    sigNeg4F32(n0,n1,n2,n3,two,mf);
                    Reg::Mul(v0,v0,n0,mf); Reg::Mul(v1,v1,n1,mf);
                    Reg::Mul(v2,v2,n2,mf); Reg::Mul(v3,v3,n3,mf);
                    Reg::StoreAlign(acc+o,v0,mf);     Reg::StoreAlign(acc+o+64,v1,mf);
                    Reg::StoreAlign(acc+o+128,v2,mf); Reg::StoreAlign(acc+o+192,v3,mf);
                    Reg::Abs(am,v0,mf); Reg::Abs(bm,v1,mf); Reg::Max(am,am,bm,mf);
                    Reg::Abs(bm,v2,mf); Reg::Max(am,am,bm,mf);
                    Reg::Abs(bm,v3,mf); Reg::Max(am,am,bm,mf);
                    Reg::StoreAlign(mxF+r*64u,am,mf);
                }
            }
            vectorDone();
            if (live64<64) {
                for (U r=live64;r<64;++r) { fill(r*1024,0.f,256); fill(64*KiB+r*256,0.f,64); }
            }
            BlockReduceMax<float>(f(80*KiB),f(64*KiB),64,64,1,1,8); vectorDone();
            BlockReduceMax<float>(f(MaxRow),f(80*KiB),8,64,1,1,8); vectorDone();
            scalesInvH();
            writeNoMte2(work+DS+row64*4,Scale,256);
            frontQuant256<64>(0,TmpRow);
            frontNz256<64>(16*KiB);
        }
        asyncWriteIssue<0>(work+D8+row64*256,16*KiB,16384);
    }
    // Two spans per A8 bank. Dual-L0C + Dual-L0A + K0/K1-split L0B (ZERO M_MTE1, full V_MTE1(7)!):
    // K0 runs for sub0 & sub1 before K1; Drain<0> (M_FIX(0/2) -> FIX_V -> V_MTE1(7)) proves K0 is done
    // so MTE1 reloads L0B[0..32K) + other L0A half while V runs sub0 and M finishes sub1 K1!
    __aicore__ inline void w8LoadA64SpanTo(U caBase,U panel,U half64) {
        auto ca=reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr())+caBase;
        U subBase=half64*2u;
        for (U g=0;g<2;++g)
            for (U s=0;s<2;++s)
                for (U part=0;part<2;++part)
                    for (U r=0;r<2;++r)
                        load_cbuf_to_ca(ca+g*16384+s*8192+part*4096+r*2048,
                                        cache(panel+((g*2+part)*32+(subBase+s)*2+r)*512),0,4,8,0,0,inc);
    }
    template<U Ks,U G>
    __aicore__ inline void frontDownFireBank() {
        auto xa=reinterpret_cast<__ca__ int8_t*>(a.GetPhyAddr())+(Ks&1u)*32768u+G*16384u;
        auto yb=reinterpret_cast<__cb__ int8_t*>(b.GetPhyAddr());
        auto cc=reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr())+G*16384u;
        mad(cc,      xa,       yb,      32,128,256,0,0,0,false,false,true);
        mad(cc,      xa+4096,  yb+32768,32,128,256,0,0,0,false,false,false);
        if constexpr (G!=0u) SetFlag<HardEvent::M_FIX>(2); else SetFlag<HardEvent::M_FIX>(0);
        mad(cc+8192, xa+8192,  yb,      32,128,256,0,0,0,false,false,true);
        mad(cc+8192, xa+12288, yb+32768,32,128,256,0,0,0,false,false,false);
        if constexpr (G!=0u) SetFlag<HardEvent::M_FIX>(3); else SetFlag<HardEvent::M_FIX>(1);
    }
    template<U Pp,U G>
    __aicore__ inline void frontDownDrainBank() {
        auto cc=reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr())+G*16384u+Pp*8192u;
        set_fpc(0ULL);
        if constexpr (Pp==0u) {
            if constexpr (G!=0u) WaitFlag<HardEvent::M_FIX>(2); else WaitFlag<HardEvent::M_FIX>(0);
        } else {
            if constexpr (G!=0u) WaitFlag<HardEvent::M_FIX>(3); else WaitFlag<HardEvent::M_FIX>(1);
        }
        copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(64*KiB+Pp*16*KiB)),cc,
                             0,256,32,256,32,0,0,10,0,false,true,0ULL,0,false,false,0,false,false,false,false);
        if constexpr (Pp==1) {
            if constexpr (G!=0u) set_flag(PIPE_FIX,PIPE_M,EVENT_ID3);
            else                 set_flag(PIPE_FIX,PIPE_M,EVENT_ID2);
        }
        if constexpr (Pp==0) {
            set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0);
        } else {
            set_flag(PIPE_FIX,PIPE_V,EVENT_ID1); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID1);
        }
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
    }
    template<U G> __aicore__ inline void fdFixMWait() {
        if constexpr (G!=0u) wait_flag(PIPE_FIX,PIPE_M,EVENT_ID3);
        else                 wait_flag(PIPE_FIX,PIPE_M,EVENT_ID2);
    }
    template<U Id> __aicore__ inline void fdPhaseMte2Set() {
        if constexpr (Id==6u) SetFlag<HardEvent::MTE2_MTE1>(6);
        else                  SetFlag<HardEvent::MTE2_MTE1>(7);
    }
    template<U Id> __aicore__ inline void fdPhaseMte2Wait() {
        if constexpr (Id==6u) WaitFlag<HardEvent::MTE2_MTE1>(6);
        else                  WaitFlag<HardEvent::MTE2_MTE1>(7);
    }
    template<U St,bool WaitEv3,bool FirstCanInit>
    __aicore__ inline void frontDownStep(U panelBase,U panelStride,U wBase,U wStride,U scF32Base,U half64,bool firstInit) {
        auto cb=reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        constexpr U G=St&1u, NSt=St+1u, NKs=NSt>>1u, NG=NSt&1u;
        U scOff=scF32Base+St*1024u;
        bool init=(FirstCanInit && firstInit && St==0u);
        wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
        frontDownDrainBank<0,G>();
        // Other L0A half ((NKs&1u)*32768u) is disjoint from current ks -> preload A8 span behind sub0 Vector!
        if constexpr (WaitEv3) mte2Acquire<1>();
        if constexpr (NG==0u) w8LoadA64SpanTo((NKs&1u)*32768u,panelBase+NKs*panelStride,half64);
        if (init) groupVecF32EO<true>(0,64*KiB,scOff);
        else      groupVecF32EO<false>(0,64*KiB,scOff);
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID0);

        wait_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
        frontDownDrainBank<1,G>();
        // M_FIX(1/3) -> FIX_V -> V_MTE1(7) proves sub1 MAD finished -> L0B is 100% free (ZERO M_MTE1!)
        load_cbuf_to_cb(cb,cache(wBase+NKs*wStride+NG*65536u),0,128,1,0,0,inc);
        edge<HardEvent::MTE1_M>();
        if constexpr (St>0u) fdFixMWait<NG>();
        frontDownFireBank<NKs,NG>();
        if (init) groupVecF32EO<true>(32*KiB,80*KiB,scOff);
        else      groupVecF32EO<false>(32*KiB,80*KiB,scOff);
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
    }
    template<bool DrainPrevMte3=false,bool WaitSpan23=false,bool ReadPrevPhase=false,bool PrefNext=false>
    __aicore__ inline void frontDownSpan(U panelBase,U panelStride,U wBase,U wStride,U scF32Base,U half64,
                                         bool firstInit,GM_ADDR nextPhaseGm,U next109,U kw109) {
        auto cb=reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        edge<HardEvent::V_MTE1>();
        w8LoadA64SpanTo(0u,panelBase,half64);
        load_cbuf_to_cb(cb,cache(wBase),0,128,1,0,0,inc);
        edge<HardEvent::MTE1_M>();
        frontDownFireBank<0u,0u>();
        if constexpr (DrainPrevMte3) downOutDrain<0>();
        if constexpr (ReadPrevPhase) {
            if constexpr (DrainPrevMte3) edge<HardEvent::MTE3_MTE1>();
            else                         edge<HardEvent::V_MTE1>();
            constexpr U phaseSlot=WaitSpan23 ? 800*KiB : 864*KiB;
            if constexpr (WaitSpan23) fdPhaseMte2Wait<6>();
            else                      fdPhaseMte2Wait<7>();
            copy_cbuf_to_ubuf(ptr(0),cache(phaseSlot),0,2,1024,0,0);
            SetFlag<HardEvent::MTE1_V>(0);
            if constexpr (WaitSpan23 && PrefNext) {
                edge<HardEvent::MTE1_MTE2>();
                copy_gm_to_cbuf(cache(phaseSlot),nextPhaseGm,0,2,1024,0,0,PAD_NONE);
                fdPhaseMte2Set<6>();
            }
        }
        if constexpr (ReadPrevPhase) WaitFlag<HardEvent::MTE1_V>(0);
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
        if constexpr (!WaitSpan23 && PrefNext) {
            edge<HardEvent::MTE1_MTE2>();
            copy_gm_to_cbuf(cache(panelBase+0*65536),work+nz(A8,next109,kw109+0*512),0,2,1024,0,0,PAD_NONE);
        }
        frontDownStep<0u,false,true>(panelBase,panelStride,wBase,wStride,scF32Base,half64,firstInit);
        frontDownStep<1u,false,false>(panelBase,panelStride,wBase,wStride,scF32Base,half64,false);
        if constexpr (!WaitSpan23 && PrefNext) {
            edge<HardEvent::MTE1_MTE2>();
            copy_gm_to_cbuf(cache(panelBase+1*65536),work+nz(A8,next109,kw109+1*512),0,2,1024,0,0,PAD_NONE);
            mte2Signal<0>();
        }
        frontDownStep<2u,false,false>(panelBase,panelStride,wBase,wStride,scF32Base,half64,false);
        frontDownStep<3u,WaitSpan23,false>(panelBase,panelStride,wBase,wStride,scF32Base,half64,false);
        if constexpr (!WaitSpan23 && PrefNext) {
            edge<HardEvent::MTE1_MTE2>();
            copy_gm_to_cbuf(cache(panelBase+2*65536),work+nz(A8,next109,kw109+2*512),0,2,1024,0,0,PAD_NONE);
        }
        frontDownStep<4u,false,false>(panelBase,panelStride,wBase,wStride,scF32Base,half64,false);
        frontDownStep<5u,false,false>(panelBase,panelStride,wBase,wStride,scF32Base,half64,false);
        if constexpr (!WaitSpan23 && PrefNext) {
            edge<HardEvent::MTE1_MTE2>();
            copy_gm_to_cbuf(cache(panelBase+3*65536),work+nz(A8,next109,kw109+3*512),0,2,1024,0,0,PAD_NONE);
            mte2Signal<1>();
        }
        if constexpr (ReadPrevPhase && !WaitSpan23 && PrefNext) {
            edge<HardEvent::MTE1_MTE2>();
            copy_gm_to_cbuf(cache(864*KiB),nextPhaseGm,0,2,1024,0,0,PAD_NONE);
            fdPhaseMte2Set<7>();
        }
        frontDownStep<6u,false,false>(panelBase,panelStride,wBase,wStride,scF32Base,half64,false);
        {
            U scOff=scF32Base+7u*1024u;
            wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
            frontDownDrainBank<0,1u>();
            groupVecF32EO<false>(0,64*KiB,scOff);

            wait_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
            frontDownDrainBank<1,1u>();
            fdFixMWait<0>();
            fdFixMWait<1>();
            groupVecF32EO<false>(32*KiB,80*KiB,scOff);
        }
    }
    template<bool FirstW,bool LastW>
    __aicore__ inline void downProjectW(U w,U weights) {
        constexpr U DownA8_4=528*KiB, DownMetaL1=784*KiB;
        ingress(0,bank+weights+w*4*W8,4*W8);
        pull(0,131072,1024,4,W8-1024);
        {
            auto sh=reinterpret_cast<Halves>(ptr(0));
            auto df=fp(ScBatchUb);
            __VEC_SCOPE__ {
                U nf=64u, nh=128u; Mask mf=Reg::UpdateMask<float>(nf), mh=Reg::UpdateMask<half>(nh);
                HVec h0,h1; F e,o;
                #pragma nounroll
                for (U g=0;g<8;++g) {
                    Reg::LoadAlign(h0,sh+g*256u); Reg::LoadAlign(h1,sh+g*256u+128u);
                    Reg::Cast<float,half,CastEven>(e,h0,mh); Reg::Cast<float,half,CastOdd>(o,h0,mh);
                    Reg::StoreAlign(df+g*256u,e,mf); Reg::StoreAlign(df+g*256u+64u,o,mf);
                    Reg::Cast<float,half,CastEven>(e,h1,mh); Reg::Cast<float,half,CastOdd>(o,h1,mh);
                    Reg::StoreAlign(df+g*256u+128u,e,mf); Reg::StoreAlign(df+g*256u+192u,o,mf);
                }
            }
            vectorDone();
        }
        downOutSet<0>();
        // Prime m128=0 A8 + Phase into L1 before loop so loop entry & exit states are 100% invariant!
        edge<HardEvent::MTE1_MTE2>();
        if constexpr (!FirstW) {
            copy_gm_to_cbuf(cache(800*KiB),work+Phase,0,2,1024,0,0,PAD_NONE);
            fdPhaseMte2Set<6>();
        }
        copy_gm_to_cbuf(cache(DownA8_4),         work+nz(A8,0,w*2048u+0u),   0,2,1024,0,0,PAD_NONE);
        copy_gm_to_cbuf(cache(DownA8_4+65536),   work+nz(A8,0,w*2048u+512u), 0,2,1024,0,0,PAD_NONE);
        mte2Signal<0>();
        copy_gm_to_cbuf(cache(DownA8_4+2*65536), work+nz(A8,0,w*2048u+1024u),0,2,1024,0,0,PAD_NONE);
        copy_gm_to_cbuf(cache(DownA8_4+3*65536), work+nz(A8,0,w*2048u+1536u),0,2,1024,0,0,PAD_NONE);
        mte2Signal<1>();
        if constexpr (!FirstW) {
            copy_gm_to_cbuf(cache(864*KiB),work+Phase+(valid>64u ? 65536u : 0u),0,2,1024,0,0,PAD_NONE);
            fdPhaseMte2Set<7>();
        }
        for (U m128=0;m128+128u<valid;m128+=128u) {
            mte2Acquire<0>();
            frontDownSpan<true,true,!FirstW,true>(DownA8_4,65536,0,W8,ScBatchUb,0,FirstW,
                                                  work+Phase+(m128+128u)*1024u,m128+128u,w*2048u);
            if constexpr (!LastW) asyncWriteIssue<0>(work+Phase+m128*1024u,0,32768,2);
            else                  downFinalizeF32(m128,64u,DownMetaL1+m128*4u);

            U p1Next=(m128+192u<valid) ? (m128+192u) : (m128+128u);
            frontDownSpan<true,false,!FirstW,true>(DownA8_4,65536,0,W8,ScBatchUb,1,FirstW,
                                                   work+Phase+p1Next*1024u,m128+128u,w*2048u);
            if constexpr (!LastW) asyncWriteIssue<0>(work+Phase+(m128+64u)*1024u,0,32768,2);
            else                  downFinalizeF32(m128+64u,64u,DownMetaL1+(m128+64u)*4u);
        }
        // Final m128 block (PrefNext=false -> drains all pending MTE2_MTE1 flags cleanly!)
        U last128=(valid-1u)&~127u;
        U rem=valid-last128;
        U live0=rem<64u ? rem : 64u;
        U live1=rem>64u ? (rem-64u<64u ? rem-64u : 64u) : 0u;
        mte2Acquire<0>();
        frontDownSpan<true,true,!FirstW,false>(DownA8_4,65536,0,W8,ScBatchUb,0,FirstW,
                                               work+Phase,0u,w*2048u);
        if constexpr (!LastW) asyncWriteIssue<0>(work+Phase+last128*1024u,0,32768,2);
        else                  downFinalizeF32(last128,live0,DownMetaL1+last128*4u);
        if (live1) {
            frontDownSpan<true,false,!FirstW,false>(DownA8_4,65536,0,W8,ScBatchUb,1,FirstW,
                                                    work+Phase,0u,w*2048u);
            if constexpr (!LastW) asyncWriteIssue<0>(work+Phase+(last128+64u)*1024u,0,32768,2);
            else                  downFinalizeF32(last128+64u,live1,DownMetaL1+(last128+64u)*4u);
        } else {
            if constexpr (!FirstW) fdPhaseMte2Wait<7>();
            if constexpr (LastW) {
                downOutDrain<0>();
                downFinalizeF32(last128+64u,0u,DownMetaL1+(last128+64u)*4u);
            }
        }
        downOutDrain<0>();
        edge<HardEvent::MTE3_MTE2>();
    }
    __aicore__ __attribute__((noinline)) void downProjectF32(U weights) {
        constexpr U DownMetaL1=784*KiB;
        static_assert(DownMetaL1+16*KiB==800*KiB && 864*KiB+64*KiB<=1008*KiB);
        ingress(DownMetaL1,work+Meta,padded*4);
        downProjectW<true, false>(0u,weights);
        downProjectW<false,false>(1u,weights);
        downProjectW<false,false>(2u,weights);
        downProjectW<false,true >(3u,weights);
    }

    // 2. Proven 4-Row k-Outer injectGateF16 (4x fewer w loads, 16-way Mula ILP, <=24 VREGS!)
    __aicore__ inline void injBlock8FromUb(U xUbOff,U r8) {
        auto xH=reinterpret_cast<Halves>(ptr(xUbOff));
        auto wH=reinterpret_cast<Halves>(ptr(64*KiB));
        auto outH=reinterpret_cast<Halves>(ptr(80*KiB));
        __VEC_SCOPE__ {
            U n=128u; Mask m=Reg::UpdateMask<half>(n);
            HVec w0,w1,w2,w3,x0,x1,x2,x3;
            HVec a00,a01,a02,a03,a10,a11,a12,a13,a20,a21,a22,a23,a30,a31,a32,a33;
            #pragma nounroll
            for (U r4=0;r4<8;r4+=4) {
                U xr0=r4*2048, xr1=(r4+1)*2048, xr2=(r4+2)*2048, xr3=(r4+3)*2048;
                Reg::LoadAlign(w0,wH);      Reg::LoadAlign(w1,wH+2048);
                Reg::LoadAlign(w2,wH+4096); Reg::LoadAlign(w3,wH+6144);
                Reg::LoadAlign(x0,xH+xr0); Reg::LoadAlign(x1,xH+xr1);
                Reg::LoadAlign(x2,xH+xr2); Reg::LoadAlign(x3,xH+xr3);
                Reg::Mul(a00,x0,w0,m); Reg::Mul(a01,x0,w1,m); Reg::Mul(a02,x0,w2,m); Reg::Mul(a03,x0,w3,m);
                Reg::Mul(a10,x1,w0,m); Reg::Mul(a11,x1,w1,m); Reg::Mul(a12,x1,w2,m); Reg::Mul(a13,x1,w3,m);
                Reg::Mul(a20,x2,w0,m); Reg::Mul(a21,x2,w1,m); Reg::Mul(a22,x2,w2,m); Reg::Mul(a23,x2,w3,m);
                Reg::Mul(a30,x3,w0,m); Reg::Mul(a31,x3,w1,m); Reg::Mul(a32,x3,w2,m); Reg::Mul(a33,x3,w3,m);
                #pragma nounroll
                for (U k=128;k<2048;k+=128) {
                    Reg::LoadAlign(w0,wH+k);      Reg::LoadAlign(w1,wH+2048+k);
                    Reg::LoadAlign(w2,wH+4096+k); Reg::LoadAlign(w3,wH+6144+k);
                    Reg::LoadAlign(x0,xH+xr0+k); Reg::LoadAlign(x1,xH+xr1+k);
                    Reg::LoadAlign(x2,xH+xr2+k); Reg::LoadAlign(x3,xH+xr3+k);
                    Reg::Mula(a00,x0,w0,m); Reg::Mula(a01,x0,w1,m); Reg::Mula(a02,x0,w2,m); Reg::Mula(a03,x0,w3,m);
                    Reg::Mula(a10,x1,w0,m); Reg::Mula(a11,x1,w1,m); Reg::Mula(a12,x1,w2,m); Reg::Mula(a13,x1,w3,m);
                    Reg::Mula(a20,x2,w0,m); Reg::Mula(a21,x2,w1,m); Reg::Mula(a22,x2,w2,m); Reg::Mula(a23,x2,w3,m);
                    Reg::Mula(a30,x3,w0,m); Reg::Mula(a31,x3,w1,m); Reg::Mula(a32,x3,w2,m); Reg::Mula(a33,x3,w3,m);
                }
                U o0=r4*512;
                Reg::StoreAlign(outH+o0+0*128,a00,m);  Reg::StoreAlign(outH+o0+1*128,a01,m);
                Reg::StoreAlign(outH+o0+2*128,a02,m);  Reg::StoreAlign(outH+o0+3*128,a03,m);
                Reg::StoreAlign(outH+o0+4*128,a10,m);  Reg::StoreAlign(outH+o0+5*128,a11,m);
                Reg::StoreAlign(outH+o0+6*128,a12,m);  Reg::StoreAlign(outH+o0+7*128,a13,m);
                Reg::StoreAlign(outH+o0+8*128,a20,m);  Reg::StoreAlign(outH+o0+9*128,a21,m);
                Reg::StoreAlign(outH+o0+10*128,a22,m); Reg::StoreAlign(outH+o0+11*128,a23,m);
                Reg::StoreAlign(outH+o0+12*128,a30,m); Reg::StoreAlign(outH+o0+13*128,a31,m);
                Reg::StoreAlign(outH+o0+14*128,a32,m); Reg::StoreAlign(outH+o0+15*128,a33,m);
            }
        }
        vectorDone();
        BlockReduceSum<half>(h(88*KiB+r8*512),h(80*KiB),32,128,1,1,8); vectorDone();
    }
    __aicore__ __attribute__((noinline)) void injectGateF16(U injW) {
        constexpr U INJ_L1=0, SX_L1=64*KiB;
        ingress(SX_L1,work+SX,padded*4);
        for (U s=0;s<4;++s) {
            read(64*KiB,bank+injW+s*4096,4096,4,12288);
            GM_ADDR xnStream=work+XN+s*4096*4096;
            U nBlocks=padded/8;
            edge<HardEvent::V_MTE2>();
            copy_gm_to_ubuf(ptr(0),xnStream,0,1,1024,0,0);
            SetFlag<HardEvent::MTE2_V>(0);
            for (U m64=0;m64<padded;m64+=64) {
                U bBase=m64/8;
                // Both reductions overwrite all 64 x 4 partial sums.
                for (U r8=0;r8<8;r8+=2) {
                    U b1=bBase+r8+1;
                    U bNext=(b1+1!=nBlocks) ? (b1+1) : 0;
                    copy_gm_to_ubuf(ptr(32*KiB),xnStream+b1*32768,0,1,1024,0,0);
                    SetFlag<HardEvent::MTE2_V>(1);
                    WaitFlag<HardEvent::MTE2_V>(0);
                    injBlock8FromUb(0,r8);
                    SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                    copy_gm_to_ubuf(ptr(0),xnStream+bNext*32768,0,1,1024,0,0);
                    SetFlag<HardEvent::MTE2_V>(0);
                    WaitFlag<HardEvent::MTE2_V>(1);
                    injBlock8FromUb(32*KiB,r8+1);
                    SetFlag<HardEvent::V_MTE2>(1); WaitFlag<HardEvent::V_MTE2>(1);
                }
                Cast(f(96*KiB),h(88*KiB),RoundMode::CAST_NONE,2048); vectorDone();
                BlockReduceSum<float>(f(106*KiB),f(96*KiB),32,64,1,1,8); vectorDone();
                if (s!=0) {
                    pull(108*KiB,INJ_L1+m64*16,1024);
                    Add(f(106*KiB),f(106*KiB),f(108*KiB),256); vectorDone();
                }
                push(INJ_L1+m64*16,106*KiB,1024);
            }
            WaitFlag<HardEvent::MTE2_V>(0);
        }
        for (U m256=0;m256<padded;m256+=256) {
            U chunk=padded-m256<256 ? padded-m256 : 256u;
            U count=m256<valid ? (valid-m256<chunk ? valid-m256 : chunk) : 0u;
            if (count) {
                pull(0,INJ_L1+m256*16,chunk*16);
                pull(96*KiB,SX_L1+m256*4,chunk*4);
                auto x=fp(0), rx=fp(96*KiB), y=fp(48*KiB);
                U totalF=chunk*4u;
                __VEC_SCOPE__ {
                    U n=64u; Mask all=Reg::UpdateMask<float>(n), keep;
                    I lane,row,bound; F v,s,g,z,two;
                    Reg::Arange<int32_t>(lane,0);
                    Reg::ShiftRights(row,lane,int16_t(2),all);
                    Reg::Duplicate(z,0.f,all);
                    Reg::Duplicate(two,2.f,all);
                    Reg::Duplicate(bound,int(count)*4,all);
                    #pragma nounroll
                    for (U j=0;j<totalF;j+=64) {
                        Reg::LoadAlign(v,x+j);
                        Reg::Gather(s,rx+(j>>2),(Index&)row,all);
                        Reg::Mul(v,v,s,all);
                        Reg::Muls(v,v,0.25f,all);
                        sigFp32Fast(g,v,two,all);
                        Reg::Muls(g,g,2.f,all);
                        Reg::Compare<int32_t,CMPMODE::LT>(keep,lane,bound,all);
                        Reg::Adds(lane,lane,64,all);
                        Reg::Select(g,g,z,keep);
                        Reg::StoreAlign(y+j,g,all);
                    }
                }
                vectorDone();
                writeNoMte2(work+Injection+m256*16,48*KiB,chunk*16);
            } else {
                fill(48*KiB,0.f,chunk*4);
                writeNoMte2(work+Injection+m256*16,48*KiB,chunk*16);
            }
        }
        edge<HardEvent::MTE3_MTE2>();
    }
