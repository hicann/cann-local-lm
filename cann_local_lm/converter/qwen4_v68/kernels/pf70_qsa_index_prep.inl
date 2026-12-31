    __aicore__ inline void rows16(U out,GM_ADDR src,U rows,U pitch,U height=64) {
        if (rows<height) fill(T,0,height*64);
        read(T,src,256,rows,pitch-256);
        Cast(f(out),h(T),RoundMode::CAST_NONE,height*128); vectorDone();
    }
    __aicore__ inline void apHead(U p,U m,U rows) {
        for (U part=0;part<2;++part) rows16(part*D,plane(p,m)+part*256,rows,512);
    }

    template<bool Maximum> __aicore__ inline void rowReduce128(U src,U dstRows,U scratch,U tmp8) {
        auto s=fp(src), out=fp(scratch);
        __VEC_SCOPE__ {
            U n=64; Mask all=Reg::UpdateMask<float>(n);
            F a,b;
            #pragma nounroll
            for (U r=0;r<64;++r) {
                Reg::LoadAlign(a,s+r*128); Reg::LoadAlign(b,s+r*128+64);
                if constexpr (Maximum) {
                    Reg::Abs(a,a,all); Reg::Abs(b,b,all); Reg::Max(a,a,b,all);
                } else {
                    Reg::Mul(a,a,a,all); Reg::Mul(b,b,b,all); Reg::Add(a,a,b,all);
                }
                Reg::StoreAlign(out+r*64,a,all);
            }
        }
        vectorDone();
        if constexpr (Maximum) {
            BlockReduceMax<float>(f(tmp8),f(scratch),64,64,1,1,8); vectorDone();
            BlockReduceMax<float>(f(dstRows),f(tmp8),8,64,1,1,8); vectorDone();
        } else {
            BlockReduceSum<float>(f(tmp8),f(scratch),64,64,1,1,8); vectorDone();
            BlockReduceSum<float>(f(dstRows),f(tmp8),8,64,1,1,8); vectorDone();
        }
    }

    // RMSNorm + Split-Half RoPE. When ScaleQ is true, folds 0.0625f (1/sqrt(256)) directly into invDen!
    template<U Width,bool ScaleQ=false>
    __aicore__ __attribute__((noinline)) void normalize(GM_ADDR norm,U pos,U rows,U step) {
        constexpr U Sum=Tmp, Aux=Sum+256, W=Aux+2048, Cos=T, Sin=T+8192;
        rowReduce128<false>(0,Sum,T,Aux);
        if constexpr (Width==256) {
            rowReduce128<false>(D,W,T,Aux); Add(f(Sum),f(Sum),f(W),64); vectorDone();
        }
        Muls(f(Sum),f(Sum),1.f/Width,64); vectorDone(); Adds(f(Sum),f(Sum),1.e-6f,64); vectorDone();
        Sqrt(f(Sum),f(Sum),64); vectorDone();
        auto den=fp(Sum);
        __VEC_SCOPE__ {
            U n=64; Mask all=Reg::UpdateMask<float>(n);
            F d,num; Reg::Duplicate(num,ScaleQ ? 0.0625f : 1.f,all); Reg::LoadAlign(d,den);
            Reg::Div(d,num,d,all); Reg::StoreAlign(den,d,all);
        }
        vectorDone();
        read(W,norm,Width*4);
        auto data=fp(0),w=fp(W);
        __VEC_SCOPE__ {
            U n=64; Mask all=Reg::UpdateMask<float>(n);
            F x,w0,w1,d;
            Reg::LoadAlign(w0,w); Reg::LoadAlign(w1,w+64);
            #pragma nounroll
            for (U r=0;r<64;++r) {
                brc(d,den+r);
                Reg::LoadAlign(x,data+r*128); Reg::Mul(x,x,w0,all); Reg::Mul(x,x,d,all); Reg::StoreAlign(data+r*128,x,all);
                Reg::LoadAlign(x,data+r*128+64); Reg::Mul(x,x,w1,all); Reg::Mul(x,x,d,all); Reg::StoreAlign(data+r*128+64,x,all);
            }
        }
        vectorDone();
        if constexpr (Width==256) {
            auto data1=fp(D),wHi=fp(W)+128;
            __VEC_SCOPE__ {
                U n=64; Mask all=Reg::UpdateMask<float>(n);
                F x,w0,w1,d;
                Reg::LoadAlign(w0,wHi); Reg::LoadAlign(w1,wHi+64);
                #pragma nounroll
                for (U r=0;r<64;++r) {
                    brc(d,den+r);
                    Reg::LoadAlign(x,data1+r*128); Reg::Mul(x,x,w0,all); Reg::Mul(x,x,d,all); Reg::StoreAlign(data1+r*128,x,all);
                    Reg::LoadAlign(x,data1+r*128+64); Reg::Mul(x,x,w1,all); Reg::Mul(x,x,d,all); Reg::StoreAlign(data1+r*128+64,x,all);
                }
            }
            vectorDone();
        }
        if (rows<64) fill(Cos,0,4096);
        read(Cos,pd+40894464*4+pos*128,128,rows,(step-1)*128);
        read(Sin,pd+41484288*4+pos*128,128,rows,(step-1)*128);
        auto cs=fp(Cos),sn=fp(Sin);
        __VEC_SCOPE__ {
            U n=64; Mask all=Reg::UpdateMask<float>(n),lower;
            I lane,limit,mask,idx,other; F x,y,co,si,neg;
            Reg::Arange<int32_t>(lane,0); Reg::Duplicate(limit,32,all); Reg::Duplicate(mask,31,all);
            Reg::Compare<int32_t,CMPMODE::LT>(lower,lane,limit,all);
            Reg::And(idx,lane,mask,all); Reg::Adds(other,idx,32,all); Reg::Select(other,other,idx,lower);
            #pragma nounroll
            for (U j=0;j<8192;j+=128) {
                Reg::LoadAlign(x,data+j); Reg::Gather(y,data+j,(Index&)other,all);
                Reg::Gather(co,cs+j/4,(Index&)idx,all); Reg::Gather(si,sn+j/4,(Index&)idx,all);
                Reg::Neg(neg,y,all); Reg::Select(y,neg,y,lower);
                Reg::Mul(x,x,co,all); Reg::Mul(y,y,si,all); Reg::Add(x,x,y,all);
                Reg::StoreAlign(data+j,x,all);
            }
        }
        vectorDone();
    }

    __aicore__ __attribute__((noinline)) void publishKV() {
        const U kvBasePos = kv4Window ? 0u : start;
        for (U m=0;m<valid;m+=64) {
            U rows=valid-m<64 ? valid-m : 64;
            for (U head=0;head<2;++head) {
                auto dst=kv+(kvBasePos+m)*1024+head*512;
                apHead(32+head,m,rows); normalize<256,false>(weights+qnormOff()+1024,kvBasePos+m,rows,1);
                narrow(T,0,16384);
                for (U part=0;part<2;++part) write(dst+part*256,T+part*16384,256,rows,768);
                if (rows<64) fill(T,0,8192);
                read(T,plane(34+head,m),512,rows);
                write(dst+Context*1024,T,512,rows,512);
            }
        }
    }

    // 128-wide .f16 W8_G256 M=64 span with Cube || Vector overlap (AccH in UB[0..32K), fixH in UB[32K..96K))
    __aicore__ inline void spanW8_M64_H(U panel,U row16,U wOff,U sOff,bool init) {
        constexpr U elems=64*256;
        constexpr U fixBase=32*KiB, scH=114*KiB;
        pull(scH,sOff,1024);
        auto ca=reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        auto cb=reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        auto cc=reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        auto fixH=reinterpret_cast<__ubuf__ half*>(ptr(fixBase));
        auto xa=reinterpret_cast<__ca__ int8_t*>(ca);
        auto yb=reinterpret_cast<__cb__ int8_t*>(cb);
        edge<HardEvent::V_MTE1>();
        for (U p=0;p<4;++p)
            for (U r=0;r<4;++r)
                load_cbuf_to_ca(ca+p*8192+r*2048,cache(panel+(p*32+row16+r)*512),0,4,8,0,0,inc);
        load_cbuf_to_cb(cb,cache(wOff),0,128,1,0,0,inc);
        edge<HardEvent::MTE1_M>();
        mad(cc,xa+0*8192,yb+0*32768,64,128,256,0,0,0,false,false,true);
        mad(cc,xa+1*8192,yb+1*32768,64,128,256,0,0,0,false,false,false);
        SetFlag<HardEvent::M_FIX>(1); WaitFlag<HardEvent::M_FIX>(1);
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(fixH+0*elems,cc,0,256,64,256,64,0,0,10,0,false,true,0ULL,0,false,false,0,false,false,false,false);
        set_flag(PIPE_FIX,PIPE_V,EVENT_ID1); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        edge<HardEvent::FIX_M>();

        // Overlap g=1 Cube MAD with g=0 .f16 Dequant VF!
        load_cbuf_to_cb(cb,cache(wOff+65536),0,128,1,0,0,inc);
        edge<HardEvent::MTE1_M>();
        mad(cc,xa+2*8192,yb+0*32768,64,128,256,0,0,0,false,false,true);
        mad(cc,xa+3*8192,yb+1*32768,64,128,256,0,0,0,false,false,false);
        SetFlag<HardEvent::M_FIX>(1);

        auto accH=reinterpret_cast<__ubuf__ half*>(ptr(0));
        auto sPtr=reinterpret_cast<__ubuf__ half*>(ptr(scH));
        __VEC_SCOPE__ {
            U nh=128; Mask mh=Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> s00,s01,p0,p1,a0,a1;
            Reg::LoadAlign(s00,sPtr); Reg::LoadAlign(s01,sPtr+128);
            #pragma nounroll
            for (U r=0;r<64;++r) {
                U i=r*256;
                Reg::LoadAlign(p0,fixH+i); Reg::LoadAlign(p1,fixH+i+128);
                Reg::Mul(a0,p0,s00,mh); Reg::Mul(a1,p1,s01,mh);
                if (!init) {
                    Reg::LoadAlign(p0,accH+i); Reg::LoadAlign(p1,accH+i+128);
                    Reg::Add(a0,a0,p0,mh); Reg::Add(a1,a1,p1,mh);
                }
                Reg::StoreAlign(accH+i,a0,mh); Reg::StoreAlign(accH+i+128,a1,mh);
            }
        }
        vectorDone();
        WaitFlag<HardEvent::M_FIX>(1);
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(fixH+1*elems,cc,0,256,64,256,64,0,0,10,0,false,true,0ULL,0,false,false,0,false,false,false,false);
        set_flag(PIPE_FIX,PIPE_V,EVENT_ID1); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        edge<HardEvent::FIX_M>();

        __VEC_SCOPE__ {
            U nh=128; Mask mh=Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> s10,s11,p0,p1,a0,a1;
            Reg::LoadAlign(s10,sPtr+256); Reg::LoadAlign(s11,sPtr+384);
            #pragma nounroll
            for (U r=0;r<64;++r) {
                U i=r*256;
                Reg::LoadAlign(a0,accH+i); Reg::LoadAlign(a1,accH+i+128);
                Reg::LoadAlign(p0,fixH+elems+i); Reg::LoadAlign(p1,fixH+elems+i+128);
                Reg::Mula(a0,p0,s10,mh); Reg::Mula(a1,p1,s11,mh);
                Reg::StoreAlign(accH+i,a0,mh); Reg::StoreAlign(accH+i+128,a1,mh);
            }
        }
        vectorDone();
    }

    __aicore__ inline void scaleIdxHeadF32(U dstF,U srcH,U colOff,U sc2Ub) {
        auto sH=reinterpret_cast<__ubuf__ half*>(ptr(srcH))+colOff;
        auto dF=fp(dstF), rSc=fp(sc2Ub), badP=fp(Health);
        __VEC_SCOPE__ {
            U nh=128, nf=64;
            Mask mh=Reg::UpdateMask<half>(nh), mf=Reg::UpdateMask<float>(nf);
            Reg::RegTensor<half> hv;
            F bad,sc,e,o,v0,v1;
            Reg::LoadAlign(bad,badP);
            #pragma nounroll
            for (U r=0;r<64u;++r) {
                Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(sc,rSc+r);
                Reg::LoadAlign(hv,sH+r*256u);
                Reg::Cast<float,half,CastEven>(e,hv,mh); Reg::Cast<float,half,CastOdd>(o,hv,mh);
                Reg::Interleave(v0,v1,e,o);
                Reg::Mul(v0,v0,sc,mf); Reg::Mul(v1,v1,sc,mf);
                finiteCheck(v0,bad,mf);
                finiteCheck(v1,bad,mf);
                Reg::StoreAlign(dF+r*128u,v0,mf); Reg::StoreAlign(dF+r*128u+64u,v1,mf);
            }
            Reg::StoreAlign(badP,bad,mf);
        }
        vectorDone();
    }

    // Fused Sc2-scale + RMSNorm + Split-Half RoPE for QidxH (reads W once + Cos/Sin once for both h2=0,1!)
    __aicore__ __attribute__((always_inline)) void scaleNormRopeIdx128(U dstH,U srcH,U colOff,U sc2Ub,U rows) {
        constexpr U W=96*KiB, Sum=97*KiB, Cos=98*KiB, Sin=106*KiB;
        static_assert(Sin+8*KiB<=114*KiB);
        auto sH=reinterpret_cast<__ubuf__ half*>(ptr(srcH))+colOff;
        auto dF=fp(0u), rSc=fp(sc2Ub), badP=fp(Health), sumP=fp(Sum);
        // Pass 1: FP16->FP32 * Sc2 + health check + exact FP32 sumSq -> invRms in one fused VF!
        __VEC_SCOPE__ {
            U nh=128, nf=64;
            Mask mh=Reg::UpdateMask<half>(nh), mf=Reg::UpdateMask<float>(nf);
            Reg::RegTensor<half> hv;
            F bad,sc,e,o,v0,v1,sq,d,one;
            Reg::UnalignReg ureg;
            auto writeP=sumP;
            Reg::LoadAlign(bad,badP);
            #pragma nounroll
            for (U r=0;r<64u;++r) {
                Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(sc,rSc+r);
                Reg::LoadAlign(hv,sH+r*256u);
                Reg::Cast<float,half,CastEven>(e,hv,mh); Reg::Cast<float,half,CastOdd>(o,hv,mh);
                Reg::Interleave(v0,v1,e,o);
                Reg::Mul(v0,v0,sc,mf); Reg::Mul(v1,v1,sc,mf);
                finiteCheck(v0,bad,mf);
                finiteCheck(v1,bad,mf);
                Reg::StoreAlign(dF+r*128u,v0,mf); Reg::StoreAlign(dF+r*128u+64u,v1,mf);
                Reg::Mul(v0,v0,v0,mf); Reg::Mula(v0,v1,v1,mf);
                Reg::ReduceSum<float,float,Reg::MaskMergeMode::ZEROING>(sq,v0,mf);
                Reg::DataCopyUnAlign(writeP,sq,ureg,1);
            }
            Reg::DataCopyUnAlignPost(writeP,ureg,0);
            Reg::StoreAlign(badP,bad,mf);
            mem_bar(VST_VLD);
            Reg::LoadAlign(d,sumP);
            Reg::Muls(d,d,1.f/128.f,mf);
            Reg::Adds(d,d,1.e-6f,mf);
            Reg::Sqrt(d,d,mf);
            Reg::Duplicate(one,1.f,mf);
            Reg::Div(d,one,d,mf);
            Reg::StoreAlign(sumP,d,mf);
        }
        vectorDone();
        if (rows<64u) fill(rows*512u,0,(64u-rows)*128u);
        // Pass 2: Fused RMSNorm * W + Split-Half RoPE (0..63) + Pack directly to FP16 dstH!
        auto wP=fp(W), cs=fp(Cos), sn=fp(Sin);
        auto outH=reinterpret_cast<__ubuf__ half*>(ptr(dstH));
        __VEC_SCOPE__ {
            U nf=64; Mask mf=Reg::UpdateMask<float>(nf), lower;
            I lane,limit,mask,idx,other;
            Reg::Arange<int32_t>(lane,0); Reg::Duplicate(limit,32,mf); Reg::Duplicate(mask,31,mf);
            Reg::Compare<int32_t,CMPMODE::LT>(lower,lane,limit,mf);
            Reg::And(idx,lane,mask,mf); Reg::Adds(other,idx,32,mf); Reg::Select(other,other,idx,lower);
            F w0,w1,d,x,y,co,si,neg,x1;
            Reg::RegTensor<half> h0,h1;
            Reg::LoadAlign(w0,wP); Reg::LoadAlign(w1,wP+64u);
            #pragma nounroll
            for (U r=0;r<64u;++r) {
                brc(d,sumP+r);
                Reg::LoadAlign(x,dF+r*128u); Reg::LoadAlign(x1,dF+r*128u+64u);
                Reg::Mul(x,x,w0,mf); Reg::Mul(x,x,d,mf);
                Reg::Mul(x1,x1,w1,mf); Reg::Mul(x1,x1,d,mf);
                Reg::StoreAlign(dF+r*128u,x,mf);
                mem_bar(VST_VLD);
                Reg::Gather(y,dF+r*128u,(Index&)other,mf);
                Reg::Gather(co,cs+r*32u,(Index&)idx,mf);
                Reg::Gather(si,sn+r*32u,(Index&)idx,mf);
                Reg::Neg(neg,y,mf); Reg::Select(y,neg,y,lower);
                Reg::Mul(x,x,co,mf); Reg::Mul(y,y,si,mf); Reg::Add(x,x,y,mf);
                Reg::Cast<half,float,PackF32ToF16>(h0,x,mf);
                Reg::Cast<half,float,PackF32ToF16>(h1,x1,mf);
                Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(outH+r*128u,h0,mf);
                Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(outH+r*128u+64u,h1,mf);
            }
        }
        vectorDone();
    }

    __aicore__ __attribute__((noinline)) void publishIndexAll() {
        if (!sparse) return;
        constexpr U Sc2L1=784*KiB, IdxAccL1=800*KiB, Sc2Ub=116*KiB;
        constexpr U W=96*KiB, Cos=98*KiB, Sin=106*KiB;
        static_assert(IdxAccL1+32*KiB<=1008*KiB && Sin+8*KiB<=114*KiB && Sc2Ub+256<=Health);
        ingress(Sc2L1,work+Sc2,16384u);
        read(W,side+1585152,512u);
        // nt=0,1 -> fuse Sc2 scale + RMSNorm + RoPE directly into QidxH (1x W + 1x Cos/Sin + async MTE3!)
        for (U nt=0;nt<2;++nt) {
            ingress(0,side+nt*4*W8,4*W8);
            for (U m128=0;m128<valid;m128+=128) {
                for (U ks=0;ks<4;++ks) ingress(Wslot+ks*65536,work+X+(ks*32+m128/128)*65536,65536);
                U rem=valid-m128;
                U nSub=rem<128 ? (rem+63)/64 : 2;
                for (U sub=0;sub<nSub;++sub) {
                    U m=m128+sub*64;
                    U rows=valid-m<64 ? valid-m : 64;
                    for (U ks=0;ks<4;++ks)
                        spanW8_M64_H(Wslot+ks*65536,sub*4,ks*W8,ks*W8+131072,ks==0);
                    push(IdxAccL1,0,32768u);
                    pull(Sc2Ub,Sc2L1+m*4u,256u);
                    if (rows<64u) { fill(Cos,0,2048u); fill(Sin,0,2048u); }
                    const U kvBasePos = kv4Window ? 0u : start;
                    read(Cos,pd+40894464*4+(kvBasePos+m)*128u,128u,rows,0u);
                    read(Sin,pd+41484288*4+(kvBasePos+m)*128u,128u,rows,0u);
                    pull(32*KiB,IdxAccL1,32768u);
                    scaleNormRopeIdx128(T,32*KiB,0u,Sc2Ub,rows);
                    edge<HardEvent::V_MTE3>();
                    copy_ubuf_to_gm(ws+QidxH+((nt*2u+0u)*4096u+m)*256u,ptr(T),0,rows,8,0,0);
                    SetFlag<HardEvent::MTE3_V>(0);
                    scaleNormRopeIdx128(T+16*KiB,32*KiB,128u,Sc2Ub,rows);
                    edge<HardEvent::V_MTE3>();
                    copy_ubuf_to_gm(ws+QidxH+((nt*2u+1u)*4096u+m)*256u,ptr(T+16*KiB),0,rows,8,0,0);
                    WaitFlag<HardEvent::MTE3_V>(0);
                    edge<HardEvent::MTE3_V>();
                    edge<HardEvent::MTE3_MTE2>();
                }
            }
        }
        // nt=2 -> fuse Sc2 scale + 4-row block pool + normalize<128> directly into blk & raw (ZERO IdxTmp DRAM!)
        ingress(0,side+2*4*W8,4*W8);
        for (U m128=0;m128<valid;m128+=128) {
            for (U ks=0;ks<4;++ks) ingress(Wslot+ks*65536,work+X+(ks*32+m128/128)*65536,65536);
            U rem=valid-m128;
            U nSub=rem<128 ? (rem+63)/64 : 2;
            for (U sub=0;sub<nSub;++sub) {
                U m=m128+sub*64;
                U rows=valid-m<64 ? valid-m : 64;
                for (U ks=0;ks<4;++ks)
                    spanW8_M64_H(Wslot+ks*65536,sub*4,ks*W8,ks*W8+131072,ks==0);
                pull(Sc2Ub,Sc2L1+m*4u,256u);
                scaleIdxHeadF32(D,0u,0u,Sc2Ub);
                if (rows<64) fill(D+rows*512u,0,(64u-rows)*128u);
                U done=rows/4;
                if (done) {
                    fill(0,0,8192);
                    auto input=fp(D),output=fp(0);
                    __VEC_SCOPE__ {
                        U n=64; Mask all=Reg::UpdateMask<float>(n);
                        F a0,a1,a2,a3;
                        #pragma nounroll
                        for (U j=0;j<2048;j+=64) {
                            U at=(j/128)*512+j%128;
                            Reg::LoadAlign(a0,input+at); Reg::LoadAlign(a1,input+at+128);
                            Reg::LoadAlign(a2,input+at+256); Reg::LoadAlign(a3,input+at+384);
                            Reg::Add(a0,a0,a1,all); Reg::Add(a2,a2,a3,all); Reg::Add(a0,a0,a2,all);
                            Reg::Muls(a0,a0,0.25f,all); Reg::StoreAlign(output+j,a0,all);
                        }
                    }
                    vectorDone();
                    if (done<16) fill(done*512,0,128);
                    const U kvBasePos = kv4Window ? 0u : start;
                    normalize<128,false>(side+1585664,kvBasePos+m,done,4); verify(0,8192,-16.f,16.f);
                    narrow(T,0,8192); write(blk+(kvBasePos+m)/4*256,T,256,done);
                }
                U first=rows>16 ? rows-16 : 0, slot=first%16;
                U n=rows-first-slot;
                write(raw+slot*512,D+first*512,512,n);
                if (slot) write(raw,D+(first+n)*512,512,slot);
            }
        }
    }

    template<U H> __aicore__ inline void pushNz128(U dstL1,U srcUb,U k1StrideBytes) {
        edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
        for (U k1=0;k1<8;++k1)
            copy_ubuf_to_cbuf(cache(dstL1+k1*k1StrideBytes),ptr(srcUb+k1*32),0,H,1,7,0);
        edge<HardEvent::MTE3_MTE1>(); edge<HardEvent::MTE3_V>();
    }

    __aicore__ inline void readScoreH(U dstUb,U base,U bytes=8192u) {
        pull(dstUb,ScoreL1+base*128u,bytes);
    }
    __aicore__ inline void writeScoreH(U base,U srcUb,U bytes=8192u) {
        push(ScoreL1+base*128u,srcUb,bytes);
    }

    __aicore__ __attribute__((always_inline)) void issueIndexB(U dstL1,U base,U blocks) {
        U live256=blocks-base<256 ? blocks-base : 256;
        if (live256<256) {
            fill(T,0,8192);
            push(dstL1,T,32768); push(dstL1+32768,T,32768);
            edge<HardEvent::MTE3_MTE2>();
        }
        copy_gm_to_cbuf_multi_nd2nz_b16(
            reinterpret_cast<__cbuf__ half*>(cache(dstL1)),
            reinterpret_cast<__gm__ half*>(blk+base*256),
            0,1u,static_cast<uint16_t>(live256),128u,0u,128u,256u,1u,0u);
    }

    __aicore__ __attribute__((always_inline)) void FixL0cToUb_M64_Slot(U dst,U ccHalfOff) {
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(ptr(dst)),
            reinterpret_cast<__cc__ half*>(c.GetPhyAddr())+ccHalfOff,0,256,64,256,64,0,0,0,0,false,true,
            0ULL,0,false,false,0,false,false,false,false);
        set_flag(PIPE_FIX,PIPE_V,EVENT_ID1); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        edge<HardEvent::FIX_M>();
    }

    __aicore__ __attribute__((always_inline)) void reluScoreAcc(U srcUb,bool init) {
        auto sH=reinterpret_cast<__ubuf__ half*>(ptr(srcUb));
        auto dstH=reinterpret_cast<__ubuf__ half*>(ptr(0));
        half zH=static_cast<half>(0.f);
        if (init) {
            __VEC_SCOPE__ {
                U nh=128; Mask mh=Reg::UpdateMask<half>(nh);
                Reg::RegTensor<half> hv0,hv1;
                #pragma nounroll
                for (U j=0;j<16384;j+=256) {
                    Reg::LoadAlign(hv0,sH+j); Reg::LoadAlign(hv1,sH+j+128);
                    Reg::Maxs(hv0,hv0,zH,mh); Reg::Maxs(hv1,hv1,zH,mh);
                    Reg::StoreAlign(dstH+j,hv0,mh); Reg::StoreAlign(dstH+j+128,hv1,mh);
                }
            }
        } else {
            __VEC_SCOPE__ {
                U nh=128; Mask mh=Reg::UpdateMask<half>(nh);
                Reg::RegTensor<half> hv0,hv1,av0,av1;
                #pragma nounroll
                for (U j=0;j<16384;j+=256) {
                    Reg::LoadAlign(hv0,sH+j); Reg::LoadAlign(hv1,sH+j+128);
                    Reg::Maxs(hv0,hv0,zH,mh); Reg::Maxs(hv1,hv1,zH,mh);
                    Reg::LoadAlign(av0,dstH+j); Reg::LoadAlign(av1,dstH+j+128);
                    Reg::Add(hv0,hv0,av0,mh); Reg::Add(hv1,hv1,av1,mh);
                    Reg::StoreAlign(dstH+j,hv0,mh); Reg::StoreAlign(dstH+j+128,hv1,mh);
                }
            }
        }
        vectorDone();
    }

    // 2-Slot L0A + 2-Slot L0C + 2-Slot UB (32K/64K) Ping-Pong 4-head Cube+FIX||V + single 32 KiB ScoreL1 push!
    __aicore__ __attribute__((always_inline)) void scoreTile256(U base,U blocks,U idxB) {
        constexpr U T0=32*KiB, T1=64*KiB;
        auto ca=a.ReinterpretCast<half>(); auto cb=b.ReinterpretCast<half>(); auto cc=c.ReinterpretCast<half>();
        LoadData2DParams pa{}; pa.srcStride=4; pa.repeatTimes=8;
        LoadData2DParams pb{}; pb.srcStride=1; pb.repeatTimes=128;
        MmadParams shape{}; shape.m=64; shape.k=128; shape.n=256; shape.cmatrixInitVal=true;
        edge<HardEvent::V_MTE1>();
        LoadData(cb,l1.ReinterpretCast<half>()[idxB/2],pb);
        for (U m1=0;m1<4;++m1) LoadData(ca[m1*2048],l1.ReinterpretCast<half>()[0*8192+m1*256],pa);
        edge<HardEvent::MTE1_M>(); Mmad(cc[0],ca[0],cb,shape); SetFlag<HardEvent::M_FIX>(0);
        for (U m1=0;m1<4;++m1) LoadData(ca[8192+m1*2048],l1.ReinterpretCast<half>()[1*8192+m1*256],pa);
        edge<HardEvent::MTE1_M>(); Mmad(cc[16384],ca[8192],cb,shape); SetFlag<HardEvent::M_FIX>(1);

        // Drain head=0 -> T0, launch head=2
        WaitFlag<HardEvent::M_FIX>(0);
        FixL0cToUb_M64_Slot(T0,0u);
        for (U m1=0;m1<4;++m1) LoadData(ca[m1*2048],l1.ReinterpretCast<half>()[2*8192+m1*256],pa);
        edge<HardEvent::MTE1_M>(); Mmad(cc[0],ca[0],cb,shape); SetFlag<HardEvent::M_FIX>(0);
        reluScoreAcc(T0,true);
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID0);

        // Drain head=1 -> T1 (no stall on T0!), launch head=3
        WaitFlag<HardEvent::M_FIX>(1);
        FixL0cToUb_M64_Slot(T1,16384u);
        for (U m1=0;m1<4;++m1) LoadData(ca[8192+m1*2048],l1.ReinterpretCast<half>()[3*8192+m1*256],pa);
        edge<HardEvent::MTE1_M>(); Mmad(cc[16384],ca[8192],cb,shape); SetFlag<HardEvent::M_FIX>(1);
        reluScoreAcc(T1,false);
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID1);

        // Drain head=2 -> T0
        WaitFlag<HardEvent::M_FIX>(0);
        wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
        FixL0cToUb_M64_Slot(T0,0u);
        reluScoreAcc(T0,false);

        // Drain head=3 -> T1
        WaitFlag<HardEvent::M_FIX>(1);
        wait_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
        FixL0cToUb_M64_Slot(T1,16384u);
        reluScoreAcc(T1,false);

        // Single-VF 128-lane FP16 VGATHER2.b16 transpose [64 tok, nCols*64 blk] -> UB[32K..64K) -> 1 ScoreL1 push!
        U nCols=(blocks>base) ? ((blocks-base+63u)/64u) : 0u;
        if (nCols>4u) nCols=4u;
        if (nCols) {
            auto srcPad=reinterpret_cast<__ubuf__ uint16_t*>(ptr(0));
            auto s16=reinterpret_cast<__ubuf__ uint16_t*>(ptr(40*KiB));
            __VEC_SCOPE__ {
                U countP=128; Mask mp=Reg::UpdateMask<uint16_t>(countP);
                Reg::RegTensor<uint16_t> l,r;
                #pragma nounroll
                for (U row=0;row<64u;++row) {
                    Reg::LoadAlign(l,srcPad+row*256u); Reg::LoadAlign(r,srcPad+row*256u+128u);
                    Reg::StoreAlign(s16+row*272u,l,mp); Reg::StoreAlign(s16+row*272u+128u,r,mp);
                }
            }
            vectorDone();
            auto d16=reinterpret_cast<__ubuf__ uint16_t*>(ptr(0));
            __VEC_SCOPE__ {
                U nu=128; Mask m128=Reg::UpdateMask<uint16_t>(nu);
                Reg::RegTensor<int16_t> lane,db,tok,m63,idxBase,idx;
                Reg::RegTensor<uint16_t> v;
                Reg::Arange<int16_t>(lane,int16_t(0));
                Reg::ShiftRights(db,lane,int16_t(6),m128);
                Reg::Duplicate(m63,int16_t(63),m128);
                Reg::And(tok,lane,m63,m128);
                Reg::Muls(tok,tok,int16_t(272),m128);
                Reg::Add(idxBase,tok,db,m128);
                #pragma nounroll
                for (U c=0;c<nCols;++c) {
                    idx=idxBase;
                    auto srcCol=s16+c*64u;
                    auto dstCol=d16+c*4096u;
                    #pragma nounroll
                    for (U db2=0;db2<64u;db2+=2u) {
                        Reg::Gather(v,srcCol,(Reg::RegTensor<uint16_t>&)idx,m128);
                        Reg::StoreAlign(dstCol+db2*64u,v,m128);
                        Reg::Adds(idx,idx,int16_t(2),m128);
                    }
                }
            }
            vectorDone();
            writeScoreH(base,0,nCols*8192u);
        }
        // Serialize V (head 3 + transpose) -> MTE3 (writeScoreH) -> V -> FIX before next tile's T0/T1 FixL0cToUb!
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID0); wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
    }

    // 128-wide .f16 Indexer scores + Ping-Pong ND2NZ IndexB0/IndexB1 (MTE2 || Cube+Transpose!)
    __aicore__ __attribute__((noinline)) void scores(U m,U rows,U blocks) {
        for (U head=0;head<4;++head) {
            if (rows<64) fill(T,0,4096);
            read(T,ws+QidxH+(head*4096+m)*256,256,rows,0);
            pushNz128<64>(head*16384,T,2048);
        }
        if (!blocks) return;
        edge<HardEvent::MTE1_MTE2>();
        issueIndexB(IndexB,0,blocks);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        U base=0;
        for (;base+512<blocks;base+=512) {
            WaitFlag<HardEvent::MTE2_MTE1>(0);
            issueIndexB(IndexB1,base+256,blocks);
            SetFlag<HardEvent::MTE2_MTE1>(1);
            scoreTile256(base,blocks,IndexB);
            edge<HardEvent::MTE1_MTE2>();
            WaitFlag<HardEvent::MTE2_MTE1>(1);
            issueIndexB(IndexB,base+512,blocks);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            scoreTile256(base+256,blocks,IndexB1);
            edge<HardEvent::MTE1_MTE2>();
        }
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        if (base+256<blocks) {
            issueIndexB(IndexB1,base+256,blocks);
            SetFlag<HardEvent::MTE2_MTE1>(1);
            scoreTile256(base,blocks,IndexB);
            edge<HardEvent::MTE1_MTE2>();
            WaitFlag<HardEvent::MTE2_MTE1>(1);
            scoreTile256(base+256,blocks,IndexB1);
        } else {
            scoreTile256(base,blocks,IndexB);
        }
    }
