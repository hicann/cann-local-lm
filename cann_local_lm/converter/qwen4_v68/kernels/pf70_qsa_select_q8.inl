    static constexpr U Scan=16384, Other=32768, Strict=49152, Lo=81920, Hi=Lo+256;
    static constexpr U Pivots=Hi+256, Counts=Pivots+7*256, Need=Counts+7*256, Carry=Need+256;
    static constexpr U PivotsH=88*KiB, TmpCntH=90*KiB, HiH=92*KiB;
    static_assert(Carry+256<=PivotsH && HiH+512<=112*KiB);

    template<bool Pin> __aicore__ __attribute__((noinline)) void prepare(U pos,U rows,U blocks) {
        if constexpr (!Pin) {
            fill(Hi,0,64);
            U minEnd=(rows==64u && pos>=2099u) ? ((pos+1u)/4u) : 0u;
            U fastEnd=(minEnd & ~63u);
            if (fastEnd>blocks) fastEnd=(blocks & ~63u);
            if (fastEnd) {
                Duplicate(h(HiH),static_cast<half>(0.f),128u); vectorDone();
                for (U base=0;base<fastEnd;base+=256u) {
                    U rem=fastEnd-base;
                    U nTiles=rem/64u;
                    if (nTiles>4u) nTiles=4u;
                    readScoreH(0u,base,nTiles*8192u);
                    auto sH=reinterpret_cast<__ubuf__ half*>(ptr(0u));
                    auto topH=reinterpret_cast<__ubuf__ half*>(ptr(HiH));
                    U nHalves=nTiles*4096u;
                    __VEC_SCOPE__ {
                        U nh=128; Mask mh=Reg::UpdateMask<half>(nh);
                        Reg::RegTensor<half> mx,x;
                        Reg::LoadAlign(mx,topH);
                        #pragma nounroll
                        for (U j=0;j<nHalves;j+=128u) {
                            Reg::LoadAlign(x,sH+j); Reg::Max(mx,mx,x,mh);
                        }
                        Reg::StoreAlign(topH,mx,mh);
                    }
                    vectorDone();
                }
                {
                    auto topH=reinterpret_cast<__ubuf__ half*>(ptr(HiH));
                    auto hiP=fp(Hi);
                    __VEC_SCOPE__ {
                        U nh=128, nf=64; Mask mh=Reg::UpdateMask<half>(nh), mf=Reg::UpdateMask<float>(nf);
                        Reg::RegTensor<half> a,b,lo2,hi2,zH; F mF;
                        Reg::Duplicate(zH,static_cast<half>(0.f),mh);
                        Reg::StoreAlign(topH+128u,zH,mh);
                        mem_bar(VST_VLD);
                        Reg::LoadAlign(a,topH); Reg::LoadAlign(b,topH+64u);
                        Reg::Max(a,a,b,mh);
                        Reg::Interleave(lo2,hi2,a,a);
                        Reg::Cast<float,half,CastEven>(mF,lo2,mh);
                        Reg::StoreAlign(hiP,mF,mf);
                    }
                    vectorDone();
                }
            }
            for (U base=fastEnd;base<blocks;base+=64u) {
                readScoreH(T,base,8192u);
                Cast(f(0),h(T),RoundMode::CAST_NONE,4096u); vectorDone();
                auto src=fp(0),top=fp(Hi);
                __VEC_SCOPE__ {
                    U n=64,v=rows; Mask all=Reg::UpdateMask<float>(n),active=Reg::UpdateMask<float>(v),take;
                    I end,b,bound; F x,invalid,mx;
                    Reg::Arange<int32_t>(end,int(pos+1)); Reg::ShiftRights(end,end,int16_t(2),all);
                    Reg::Duplicate(bound,524,all); Reg::Compare<int32_t,CMPMODE::GT>(take,end,bound,all);
                    Reg::Duplicate(bound,0,all); Reg::Select(end,end,bound,take); Reg::Select(end,end,bound,active);
                    Reg::Duplicate(invalid,-1.f,all);
                    Reg::LoadAlign(mx,top);
                    #pragma nounroll
                    for (U j=0;j<4096u;j+=64u) {
                        Reg::LoadAlign(x,src+j); Reg::Duplicate(b,int(base+j/64u),all);
                        Reg::Compare<int32_t,CMPMODE::LT>(take,b,end,all); Reg::Select(x,x,invalid,take);
                        Reg::Max(mx,mx,x,all);
                    }
                    Reg::StoreAlign(top,mx,all);
                }
                vectorDone();
            }
            return;
        }
        U startBase=0u;
        if (rows==64u && pos>=2099u) {
            U minEnd=(pos+1u)/4u;
            startBase=(minEnd>16u) ? ((minEnd-16u)&~63u) : 0u;
        }
        for (U base=startBase;base<blocks;base+=64u) {
            readScoreH(T,base,8192u);
            Cast(f(0),h(T),RoundMode::CAST_NONE,4096u); vectorDone();
            auto src=fp(0),out=fp(Scan),top=fp(Hi);
            __VEC_SCOPE__ {
                U n=64,v=rows; Mask all=Reg::UpdateMask<float>(n),active=Reg::UpdateMask<float>(v),take;
                I end,b,bound; F x,invalid,pinned;
                Reg::Arange<int32_t>(end,int(pos+1)); Reg::ShiftRights(end,end,int16_t(2),all);
                Reg::Duplicate(bound,524,all); Reg::Compare<int32_t,CMPMODE::GT>(take,end,bound,all);
                Reg::Duplicate(bound,0,all); Reg::Select(end,end,bound,take); Reg::Select(end,end,bound,active);
                Reg::Duplicate(invalid,-1.f,all);
                Reg::LoadAlign(pinned,top); Reg::Adds(pinned,pinned,16.f,all); Reg::Mins(pinned,pinned,65504.f,all);
                #pragma nounroll
                for (U j=0;j<4096u;j+=64u) {
                    Reg::LoadAlign(x,src+j); Reg::Duplicate(b,int(base+j/64u),all);
                    Reg::Adds(bound,b,16,all); Reg::Compare<int32_t,CMPMODE::GE>(take,bound,end,all);
                    Reg::Select(x,pinned,x,take);
                    Reg::Compare<int32_t,CMPMODE::LT>(take,b,end,all); Reg::Select(x,x,invalid,take);
                    Reg::StoreAlign(out+j,x,all);
                }
            }
            vectorDone();
            Cast(h(T),f(Scan),RoundMode::CAST_RINT,4096u); vectorDone();
            writeScoreH(base,T,8192u);
        }
    }

    __aicore__ __attribute__((always_inline)) void countChunk8Way(U srcUb,U nHalves) {
        auto srcH=reinterpret_cast<__ubuf__ half*>(ptr(srcUb));
        auto pivH=reinterpret_cast<__ubuf__ half*>(ptr(PivotsH));
        auto tmpH=reinterpret_cast<__ubuf__ half*>(ptr(TmpCntH));
        auto cnt=fp(Counts);
        __VEC_SCOPE__ {
            U nh=128, nf=64;
            Mask mh=Reg::UpdateMask<half>(nh), mf=Reg::UpdateMask<float>(nf), take;
            Reg::RegTensor<half> x,oneH,zH,inc,p1,p2,p3,p4,p5,p6,p7,c1,c2,c3,c4,c5,c6,c7;
            Reg::Duplicate(oneH,static_cast<half>(1.f),mh); Reg::Duplicate(zH,static_cast<half>(0.f),mh);
            Reg::LoadAlign(p1,pivH+0*128u); Reg::LoadAlign(p2,pivH+1*128u); Reg::LoadAlign(p3,pivH+2*128u);
            Reg::LoadAlign(p4,pivH+3*128u); Reg::LoadAlign(p5,pivH+4*128u); Reg::LoadAlign(p6,pivH+5*128u);
            Reg::LoadAlign(p7,pivH+6*128u);
            c1=zH; c2=zH; c3=zH; c4=zH; c5=zH; c6=zH; c7=zH;
            #pragma nounroll
            for (U j=0;j<nHalves;j+=128u) {
                Reg::LoadAlign(x,srcH+j);
                Reg::Compare<half,CMPMODE::GE>(take,x,p1,mh); Reg::Select(inc,oneH,zH,take); Reg::Add(c1,c1,inc,mh);
                Reg::Compare<half,CMPMODE::GE>(take,x,p2,mh); Reg::Select(inc,oneH,zH,take); Reg::Add(c2,c2,inc,mh);
                Reg::Compare<half,CMPMODE::GE>(take,x,p3,mh); Reg::Select(inc,oneH,zH,take); Reg::Add(c3,c3,inc,mh);
                Reg::Compare<half,CMPMODE::GE>(take,x,p4,mh); Reg::Select(inc,oneH,zH,take); Reg::Add(c4,c4,inc,mh);
                Reg::Compare<half,CMPMODE::GE>(take,x,p5,mh); Reg::Select(inc,oneH,zH,take); Reg::Add(c5,c5,inc,mh);
                Reg::Compare<half,CMPMODE::GE>(take,x,p6,mh); Reg::Select(inc,oneH,zH,take); Reg::Add(c6,c6,inc,mh);
                Reg::Compare<half,CMPMODE::GE>(take,x,p7,mh); Reg::Select(inc,oneH,zH,take); Reg::Add(c7,c7,inc,mh);
            }
            Reg::StoreAlign(tmpH+0*128u,c1,mh); Reg::StoreAlign(tmpH+1*128u,c2,mh); Reg::StoreAlign(tmpH+2*128u,c3,mh);
            Reg::StoreAlign(tmpH+3*128u,c4,mh); Reg::StoreAlign(tmpH+4*128u,c5,mh); Reg::StoreAlign(tmpH+5*128u,c6,mh);
            Reg::StoreAlign(tmpH+6*128u,c7,mh);
            Reg::StoreAlign(tmpH+7*128u,zH,mh);
            mem_bar(VST_VLD);
            #pragma nounroll
            for (U k=0;k<7u;++k) {
                Reg::RegTensor<half> a,b,lo2,hi2; F cF,addF;
                Reg::LoadAlign(a,tmpH+k*128u); Reg::LoadAlign(b,tmpH+k*128u+64u);
                Reg::Add(a,a,b,mh);
                Reg::Interleave(lo2,hi2,a,a);
                Reg::Cast<float,half,CastEven>(addF,lo2,mh);
                Reg::LoadAlign(cF,cnt+k*64u); Reg::Add(cF,cF,addF,mf); Reg::StoreAlign(cnt+k*64u,cF,mf);
            }
        }
        vectorDone();
    }

    // Double-buffered MTE1 || V 128-wide FP16 8-way pivot counting (256-block / 32 KiB 2-step ping-pong!)
    __aicore__ __attribute__((noinline)) void countPass8Way(U blocks) {
        fill(Counts,0,7*64);
        U totalTiles=(blocks+63u)/64u;
        if (!totalTiles) return;
        U totalBlocks=totalTiles*64u;
        U n0=totalTiles<4u ? totalTiles : 4u;
        edge<HardEvent::V_MTE1>();
        copy_cbuf_to_ubuf(ptr(0u),cache(ScoreL1),0,1,n0*256u,0,0);
        SetFlag<HardEvent::MTE1_V>(0);
        U base=0u;
        for (;base+512u<totalBlocks;base+=512u) {
            copy_cbuf_to_ubuf(ptr(32*KiB),cache(ScoreL1+(base+256u)*128u),0,1,4u*256u,0,0);
            SetFlag<HardEvent::MTE1_V>(1);
            WaitFlag<HardEvent::MTE1_V>(0);
            countChunk8Way(0u,4u*4096u);
            edge<HardEvent::V_MTE1>();
            WaitFlag<HardEvent::MTE1_V>(1);
            U rem=(totalBlocks-(base+512u))>>6;
            U n2=rem<4u ? rem : 4u;
            copy_cbuf_to_ubuf(ptr(0u),cache(ScoreL1+(base+512u)*128u),0,1,n2*256u,0,0);
            SetFlag<HardEvent::MTE1_V>(0);
            countChunk8Way(32*KiB,4u*4096u);
            edge<HardEvent::V_MTE1>();
        }
        WaitFlag<HardEvent::MTE1_V>(0);
        if (base+256u<totalBlocks) {
            U n1=(totalBlocks-(base+256u))>>6;
            copy_cbuf_to_ubuf(ptr(32*KiB),cache(ScoreL1+(base+256u)*128u),0,1,n1*256u,0,0);
            SetFlag<HardEvent::MTE1_V>(1);
            countChunk8Way(0u,4u*4096u);
            edge<HardEvent::V_MTE1>();
            WaitFlag<HardEvent::MTE1_V>(1);
            countChunk8Way(32*KiB,n1*4096u);
        } else {
            countChunk8Way(0u,((totalBlocks-base)>>6)*4096u);
        }
    }

    __aicore__ __attribute__((always_inline)) void countChunkStrict(U srcUb,U nHalves) {
        auto srcH=reinterpret_cast<__ubuf__ half*>(ptr(srcUb));
        auto hiH=reinterpret_cast<__ubuf__ half*>(ptr(HiH));
        auto tmpH=reinterpret_cast<__ubuf__ half*>(ptr(TmpCntH));
        auto cnt=fp(Counts);
        __VEC_SCOPE__ {
            U nh=128, nf=64;
            Mask mh=Reg::UpdateMask<half>(nh), mf=Reg::UpdateMask<float>(nf), take;
            Reg::RegTensor<half> x,t,c,oneH,zH,inc,a,b,lo2,hi2;
            F cF,addF;
            Reg::LoadAlign(t,hiH);
            Reg::Duplicate(oneH,static_cast<half>(1.f),mh); Reg::Duplicate(zH,static_cast<half>(0.f),mh);
            c=zH;
            #pragma nounroll
            for (U j=0;j<nHalves;j+=128u) {
                Reg::LoadAlign(x,srcH+j);
                Reg::Compare<half,CMPMODE::LE>(take,x,t,mh);
                Reg::Select(inc,zH,oneH,take); Reg::Add(c,c,inc,mh);
            }
            Reg::StoreAlign(tmpH,c,mh);
            Reg::StoreAlign(tmpH+128u,zH,mh);
            mem_bar(VST_VLD);
            Reg::LoadAlign(a,tmpH); Reg::LoadAlign(b,tmpH+64u);
            Reg::Add(a,a,b,mh);
            Reg::Interleave(lo2,hi2,a,a);
            Reg::Cast<float,half,CastEven>(addF,lo2,mh);
            Reg::LoadAlign(cF,cnt); Reg::Add(cF,cF,addF,mf); Reg::StoreAlign(cnt,cF,mf);
        }
        vectorDone();
    }

    __aicore__ __attribute__((noinline)) void countStrictGreater(U blocks) {
        fill(Counts,0,64);
        {
            auto hiP=fp(Hi);
            auto hiH=reinterpret_cast<__ubuf__ half*>(ptr(HiH));
            __VEC_SCOPE__ {
                U nf=64; Mask mf=Reg::UpdateMask<float>(nf);
                F t; Reg::RegTensor<half> th;
                Reg::LoadAlign(t,hiP);
                Reg::Cast<half,float,PackF32ToF16>(th,t,mf);
                Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(hiH,th,mf);
                Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(hiH+64u,th,mf);
            }
            vectorDone();
        }
        U totalTiles=(blocks+63u)/64u;
        if (!totalTiles) return;
        U totalBlocks=totalTiles*64u;
        U n0=totalTiles<4u ? totalTiles : 4u;
        edge<HardEvent::V_MTE1>();
        copy_cbuf_to_ubuf(ptr(0u),cache(ScoreL1),0,1,n0*256u,0,0);
        SetFlag<HardEvent::MTE1_V>(0);
        U base=0u;
        for (;base+512u<totalBlocks;base+=512u) {
            copy_cbuf_to_ubuf(ptr(32*KiB),cache(ScoreL1+(base+256u)*128u),0,1,4u*256u,0,0);
            SetFlag<HardEvent::MTE1_V>(1);
            WaitFlag<HardEvent::MTE1_V>(0);
            countChunkStrict(0u,4u*4096u);
            edge<HardEvent::V_MTE1>();
            WaitFlag<HardEvent::MTE1_V>(1);
            U rem=(totalBlocks-(base+512u))>>6;
            U n2=rem<4u ? rem : 4u;
            copy_cbuf_to_ubuf(ptr(0u),cache(ScoreL1+(base+512u)*128u),0,1,n2*256u,0,0);
            SetFlag<HardEvent::MTE1_V>(0);
            countChunkStrict(32*KiB,4u*4096u);
            edge<HardEvent::V_MTE1>();
        }
        WaitFlag<HardEvent::MTE1_V>(0);
        if (base+256u<totalBlocks) {
            U n1=(totalBlocks-(base+256u))>>6;
            copy_cbuf_to_ubuf(ptr(32*KiB),cache(ScoreL1+(base+256u)*128u),0,1,n1*256u,0,0);
            SetFlag<HardEvent::MTE1_V>(1);
            countChunkStrict(0u,4u*4096u);
            edge<HardEvent::V_MTE1>();
            WaitFlag<HardEvent::MTE1_V>(1);
            countChunkStrict(32*KiB,n1*4096u);
        } else {
            countChunkStrict(0u,((totalBlocks-base)>>6)*4096u);
        }
    }

    template<bool WriteSel,U Ev>
    __aicore__ __attribute__((always_inline)) void finishMaskTile(U base,U srcUb,U skipSelHLim,U blocks) {
        if constexpr (!WriteSel) {
            if constexpr (Ev==3u) WaitFlag<HardEvent::MTE3_MTE1>(3);
            else                  WaitFlag<HardEvent::MTE3_MTE1>(4);
        }
        readScoreH(srcUb,base,8192u);
        {
            auto tH=reinterpret_cast<__ubuf__ half*>(ptr(srcUb));
            auto oH=reinterpret_cast<__ubuf__ half*>(ptr(Other));
            auto rF=fp(Scan), ctrl=fp(Lo), state=fp(Need);
            __VEC_SCOPE__ {
                U nh=128, nf=64;
                Mask mh=Reg::UpdateMask<half>(nh), all=Reg::UpdateMask<float>(nf), within, above, take;
                F lo,hi,need,carry,one,z,neg1,s32k,m0,m1,x,a,b;
                Reg::RegTensor<half> xh,lo2,hi2,ah;
                Reg::LoadAlign(lo,ctrl); Reg::LoadAlign(hi,ctrl+64u);
                Reg::LoadAlign(need,state); Reg::LoadAlign(carry,state+64u);
                Reg::Duplicate(one,1.f,all); Reg::Duplicate(z,0.f,all);
                Reg::Duplicate(neg1,-1.f,all); Reg::Duplicate(s32k,32000.f,all);
                m0=z; m1=z;
                #pragma nounroll
                for (U j=0;j<2048u;j+=64u) {
                    Reg::LoadAlign(xh,tH+j);
                    Reg::Interleave(lo2,hi2,xh,xh);
                    Reg::Cast<float,half,CastEven>(x,lo2,mh);
                    Reg::Compare<float,CMPMODE::LE>(within,x,hi,all);
                    Reg::Compare<float,CMPMODE::GE>(above,x,lo,all);
                    Reg::Select(a,z,one,within);
                    Reg::Select(b,one,z,above);
                    Reg::Select(b,b,z,within);
                    Reg::Add(carry,carry,b,all);
                    Reg::Compare<float,CMPMODE::LE>(take,carry,need,all);
                    Reg::Select(b,b,z,take);
                    Reg::Add(a,a,b,all);
                    Reg::Max(m0,m0,a,all);
                    Reg::Cast<half,float,PackF32ToF16>(ah,a,all);
                    Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(tH+j,ah,all);
                    Reg::Add(a,a,neg1,all);
                    Reg::Mul(a,a,s32k,all);
                    Reg::Cast<half,float,PackF32ToF16>(ah,a,all);
                    Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(oH+j,ah,all);
                }
                #pragma nounroll
                for (U j=2048u;j<4096u;j+=64u) {
                    Reg::LoadAlign(xh,tH+j);
                    Reg::Interleave(lo2,hi2,xh,xh);
                    Reg::Cast<float,half,CastEven>(x,lo2,mh);
                    Reg::Compare<float,CMPMODE::LE>(within,x,hi,all);
                    Reg::Compare<float,CMPMODE::GE>(above,x,lo,all);
                    Reg::Select(a,z,one,within);
                    Reg::Select(b,one,z,above);
                    Reg::Select(b,b,z,within);
                    Reg::Add(carry,carry,b,all);
                    Reg::Compare<float,CMPMODE::LE>(take,carry,need,all);
                    Reg::Select(b,b,z,take);
                    Reg::Add(a,a,b,all);
                    Reg::Max(m1,m1,a,all);
                    Reg::Cast<half,float,PackF32ToF16>(ah,a,all);
                    Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(tH+j,ah,all);
                    Reg::Add(a,a,neg1,all);
                    Reg::Mul(a,a,s32k,all);
                    Reg::Cast<half,float,PackF32ToF16>(ah,a,all);
                    Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(oH+j,ah,all);
                }
                Reg::StoreAlign(state+64u,carry,all);
                Reg::StoreAlign(rF,m0,all);
                Reg::StoreAlign(rF+64u,m1,all);
            }
            vectorDone();
        }
        if constexpr (!WriteSel) {
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(ws+SelectedH+base*128u,ptr(srcUb),0,1,256,0,0);
            if constexpr (Ev==3u) SetFlag<HardEvent::MTE3_MTE1>(3);
            else                  SetFlag<HardEvent::MTE3_MTE1>(4);
        } else {
            write(ws+SelectedH+base*128,T,8192);
            Cast(ub.ReinterpretCast<int8_t>()[T+8192],h(T),RoundMode::CAST_RINT,4096); vectorDone();
            write(ws+Selected+base*64,T+8192,4096);
        }
        BlockReduceMax<float>(f(Scan+1024u),f(Scan),2,64,1,1,8); vectorDone();
        Cast(h(Bits+(base/32u)*16u),f(Scan+1024u),RoundMode::CAST_RINT,64); vectorDone();
        // Single-VF VGATHER2.b16 transpose (Other -> 0u) + async SelectedT MTE3 overlapped with next tile!
        U nSub=0u;
        if ((base/32u)*128u<skipSelHLim) {
            nSub=1u;
            if (base+32u<blocks && (base/32u+1u)*128u<skipSelHLim) nSub=2u;
        }
        if (nSub) {
            WaitFlag<HardEvent::MTE3_V>(2);
            auto s16=reinterpret_cast<__ubuf__ uint16_t*>(ptr(Other));
            auto d16=reinterpret_cast<__ubuf__ uint16_t*>(ptr(0u));
            __VEC_SCOPE__ {
                U nu=128; Mask m128=Reg::UpdateMask<uint16_t>(nu);
                Reg::RegTensor<int16_t> lane,dt,blkId,m31,idxBase,idx;
                Reg::RegTensor<uint16_t> v;
                Reg::Arange<int16_t>(lane,int16_t(0));
                Reg::ShiftRights(dt,lane,int16_t(5),m128);
                Reg::Duplicate(m31,int16_t(31),m128);
                Reg::And(blkId,lane,m31,m128);
                Reg::Muls(idxBase,blkId,int16_t(64),m128);
                Reg::Add(idxBase,idxBase,dt,m128);
                #pragma nounroll
                for (U subT=0;subT<nSub;++subT) {
                    idx=idxBase;
                    auto sSub=s16+subT*2048u;
                    auto dSub=d16+subT*2048u;
                    #pragma nounroll
                    for (U r=0;r<64u;r+=4u) {
                        Reg::Gather(v,sSub,(Reg::RegTensor<uint16_t>&)idx,m128);
                        Reg::StoreAlign(dSub+r*32u,v,m128);
                        Reg::Adds(idx,idx,int16_t(4),m128);
                    }
                }
            }
            vectorDone();
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(ws+SelectedT+(base/32u)*4096u,ptr(0u),0,1,nSub*128u,0,0);
            SetFlag<HardEvent::MTE3_V>(2);
        }
    }

    // Single-VF exact FP32 finishMask + batched TileActive in Bits + async SelectedH/SelectedT MTE3 ping-pong!
    __aicore__ __attribute__((noinline)) void finishMask(U pos,U rows,U blocks,bool writeSel) {
        fill(Carry,0,64);
        U skipSelHLim=(rows==64u && pos>=2099u) ? ((pos<blocks*4u ? pos : blocks*4u)&~127u) : 0u;
        SetFlag<HardEvent::MTE3_V>(2);
        if (!writeSel) {
            SetFlag<HardEvent::MTE3_MTE1>(3);
            SetFlag<HardEvent::MTE3_MTE1>(4);
            for (U base=0;base<blocks;base+=128u) {
                finishMaskTile<false,3u>(base,T,skipSelHLim,blocks);
                if (base+64u<blocks) finishMaskTile<false,4u>(base+64u,Strict,skipSelHLim,blocks);
            }
            WaitFlag<HardEvent::MTE3_MTE1>(3);
            WaitFlag<HardEvent::MTE3_MTE1>(4);
        } else {
            for (U base=0;base<blocks;base+=64u)
                finishMaskTile<true,3u>(base,T,skipSelHLim,blocks);
        }
        WaitFlag<HardEvent::MTE3_V>(2);
        edge<HardEvent::MTE3_MTE2>();
        write(ws+TileActive,Bits,((blocks+63u)/64u)*32u);
        Sub(f(Counts),f(Carry),f(Need),64); vectorDone(); verify(Counts,64,0.f,4608.f);
    }

    // Skip-empty, format-selective, async-MTE3 unpack of 1-bit host block mask using host-precomputed TileActive:
    //   - Empty tiles (spMask==0 && t<f15LimTile): skipped completely (0 VF, 0 GM write)
    //   - Full-15 tiles (spMask==15 && t<f15LimTile): unpack + transpose SelectedT ONLY (0 SelectedH write)
    //   - Partial/tail tiles: unpack SelectedH ONLY (0 SelectedT transpose/write)
    __aicore__ __attribute__((noinline)) void unpackHostMask(U panelIdx,U virtualPos,U rows,U virtualBlocks) {
        constexpr U TmpUnpack=32*KiB, MaskChunk=80*KiB;
        static_assert(TmpUnpack+4096u<=MaskChunk && MaskChunk+16*KiB<=Bits);
        U nTiles=(virtualBlocks+31u)/32u;
        U actBytes=((nTiles*16u)+31u)&~31u;
        GM_ADDR slotBase=ws+HostMask+hostMaskSlot*HostMaskSlotStride;
        GM_ADDR actSrc=slotBase+HostTileActOffset+panelIdx*(batchCount ? 4096u : HostTileActPanelStride);
        GM_ADDR maskBase=slotBase+panelIdx*(batchCount ? 65536u : HostMaskPanelStride);
        read(Bits,actSrc,actBytes);
        edge<HardEvent::MTE2_S>();
        write(ws+TileActive,Bits,actBytes);

        uint64_t ubBase=static_cast<uint64_t>(ub.GetPhyAddr());
        U limP1=(virtualPos<virtualBlocks*4u) ? virtualPos : (virtualBlocks*4u);
        U f15LimTile=(rows==64u && virtualPos>=2099u) ? (limP1/128u) : 0u;
        for (U tile=0u;tile<nTiles;tile+=64u) {
            U cTiles=(nTiles-tile<64u) ? (nTiles-tile) : 64u;
            uint64_t nzBits=0ULL, f15Bits=0ULL;
            for (U p=0u;p<cTiles;++p) {
                U t=tile+p;
                uint64_t off=ubBase+Bits+static_cast<uint64_t>(t)*16ULL;
                uint64_t w0=ubLd64(off);
                uint64_t w1=ubLd64(off+8u);
                U spMask=0u;
                if (w0 & 0xFFFFFFFFULL) spMask |= 1u;
                if (w0 >> 32)           spMask |= 2u;
                if (w1 & 0xFFFFFFFFULL) spMask |= 4u;
                if (w1 >> 32)           spMask |= 8u;
                if (t>=f15LimTile || spMask!=0u) nzBits |= (1ULL<<p);
                if (t<f15LimTile && spMask!=0u) f15Bits |= (1ULL<<p);
            }
            if (!nzBits) continue;
            read(MaskChunk,maskBase+tile*256u,cTiles*256u);
            SetFlag<HardEvent::MTE3_V>(2);
            for (U p=0u;p<cTiles;++p) {
                if (!((nzBits>>p)&1ULL)) continue;
                U t=tile+p;
                auto mPtr=reinterpret_cast<__ubuf__ int32_t*>(ptr(MaskChunk+p*256u));
                if ((f15Bits>>p)&1ULL) {
                    // Full-15 tile -> Pass1 reads SelectedT ONLY! Unpack into TmpUnpack while prior MTE3 drains!
                    auto othH=reinterpret_cast<__ubuf__ half*>(ptr(TmpUnpack));
                    __VEC_SCOPE__ {
                        U nf=64; Mask all=Reg::UpdateMask<float>(nf), isZero;
                        I wv,zI,oneI,bit;
                        F zF,neg32kF,tF;
                        Reg::RegTensor<half> tH;
                        Reg::Duplicate(zI,0,all); Reg::Duplicate(oneI,1,all);
                        Reg::Duplicate(zF,0.f,all); Reg::Duplicate(neg32kF,MaskAddVal,all);
                        Reg::LoadAlign(wv,mPtr);
                        #pragma nounroll
                        for (U blk=0u;blk<32u;++blk) {
                            Reg::And(bit,wv,oneI,all);
                            Reg::ShiftRights(wv,wv,int16_t(1),all);
                            Reg::Compare<int32_t,CMPMODE::EQ>(isZero,bit,zI,all);
                            Reg::Select(tF,neg32kF,zF,isZero);
                            Reg::Cast<half,float,PackF32ToF16>(tH,tF,all);
                            Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(othH+blk*64u,tH,all);
                        }
                    }
                    vectorDone();
                    WaitFlag<HardEvent::MTE3_V>(2);
                    auto s16=reinterpret_cast<__ubuf__ uint16_t*>(ptr(TmpUnpack));
                    auto d16=reinterpret_cast<__ubuf__ uint16_t*>(ptr(0u));
                    __VEC_SCOPE__ {
                        U nu=128; Mask m128=Reg::UpdateMask<uint16_t>(nu);
                        Reg::RegTensor<int16_t> lane,dt,blkId,m31,idx;
                        Reg::RegTensor<uint16_t> v;
                        Reg::Arange<int16_t>(lane,int16_t(0));
                        Reg::ShiftRights(dt,lane,int16_t(5),m128);
                        Reg::Duplicate(m31,int16_t(31),m128);
                        Reg::And(blkId,lane,m31,m128);
                        Reg::Muls(idx,blkId,int16_t(64),m128);
                        Reg::Add(idx,idx,dt,m128);
                        #pragma nounroll
                        for (U r=0u;r<64u;r+=4u) {
                            Reg::Gather(v,s16,(Reg::RegTensor<uint16_t>&)idx,m128);
                            Reg::StoreAlign(d16+r*32u,v,m128);
                            Reg::Adds(idx,idx,int16_t(4),m128);
                        }
                    }
                    vectorDone();
                    edge<HardEvent::V_MTE3>();
                    copy_ubuf_to_gm(selTiles+t*4096u,ptr(0u),0,1,128u,0,0);
                    SetFlag<HardEvent::MTE3_V>(2);
                } else {
                    // Partial or tail tile -> Pass2 reads SelectedH ONLY!
                    WaitFlag<HardEvent::MTE3_V>(2);
                    auto selH=reinterpret_cast<__ubuf__ half*>(ptr(0u));
                    __VEC_SCOPE__ {
                        U nf=64; Mask all=Reg::UpdateMask<float>(nf), isZero;
                        I wv,zI,oneI,bit;
                        F zF,oneF,hF;
                        Reg::RegTensor<half> hH;
                        Reg::Duplicate(zI,0,all); Reg::Duplicate(oneI,1,all);
                        Reg::Duplicate(zF,0.f,all); Reg::Duplicate(oneF,1.f,all);
                        Reg::LoadAlign(wv,mPtr);
                        #pragma nounroll
                        for (U blk=0u;blk<32u;++blk) {
                            Reg::And(bit,wv,oneI,all);
                            Reg::ShiftRights(wv,wv,int16_t(1),all);
                            Reg::Compare<int32_t,CMPMODE::EQ>(isZero,bit,zI,all);
                            Reg::Select(hF,zF,oneF,isZero);
                            Reg::Cast<half,float,PackF32ToF16>(hH,hF,all);
                            Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(selH+blk*64u,hH,all);
                        }
                    }
                    vectorDone();
                    edge<HardEvent::V_MTE3>();
                    copy_ubuf_to_gm(ws+SelectedH+t*4096u,ptr(0u),0,1,128u,0,0);
                    SetFlag<HardEvent::MTE3_V>(2);
                }
            }
            WaitFlag<HardEvent::MTE3_V>(2);
            edge<HardEvent::MTE3_MTE2>();
        }
    }

    static __aicore__ __attribute__((noinline)) uint64_t ubLd64(uint64_t addr) {
        return *reinterpret_cast<__ubuf__ uint64_t*>(addr);
    }

    __aicore__ __attribute__((noinline)) void selectBlocks(U pos,U rows,U blocks,bool writeSel) {
        fill(Lo,0,128); prepare<false>(pos,rows,blocks); prepare<true>(pos,rows,blocks);
        auto ctrl=fp(Lo), piv=fp(Pivots), cnt=fp(Counts);
        auto pivH=reinterpret_cast<__ubuf__ half*>(ptr(PivotsH));
        for (U step=0;step<4;++step) {
            __VEC_SCOPE__ {
                U n=64, nh=128; Mask all=Reg::UpdateMask<float>(n), mh=Reg::UpdateMask<half>(nh);
                F lo,hi,m1,m2,m3,m4,m5,m6,m7;
                Reg::RegTensor<half> ph,lo2,hi2;
                Reg::LoadAlign(lo,ctrl); Reg::LoadAlign(hi,ctrl+64);
                Reg::Add(m4,lo,hi,all); Reg::Muls(m4,m4,0.5f,all);
                Reg::Add(m2,lo,m4,all); Reg::Muls(m2,m2,0.5f,all);
                Reg::Add(m6,m4,hi,all); Reg::Muls(m6,m6,0.5f,all);
                Reg::Add(m1,lo,m2,all); Reg::Muls(m1,m1,0.5f,all);
                Reg::Add(m3,m2,m4,all); Reg::Muls(m3,m3,0.5f,all);
                Reg::Add(m5,m4,m6,all); Reg::Muls(m5,m5,0.5f,all);
                Reg::Add(m7,m6,hi,all); Reg::Muls(m7,m7,0.5f,all);
                #define EMIT_PIV(K, MV) { \
                    Reg::Cast<half,float,PackF32ToF16>(ph,(MV),all); \
                    Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(pivH+(K)*128u,ph,all); \
                    Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(pivH+(K)*128u+64u,ph,all); \
                }
                EMIT_PIV(0,m1); EMIT_PIV(1,m2); EMIT_PIV(2,m3); EMIT_PIV(3,m4);
                EMIT_PIV(4,m5); EMIT_PIV(5,m6); EMIT_PIV(6,m7);
                #undef EMIT_PIV
                mem_bar(VST_VLD);
                #pragma nounroll
                for (U k=0;k<7u;++k) {
                    Reg::LoadAlign(ph,pivH+k*128u);
                    Reg::Interleave(lo2,hi2,ph,ph);
                    Reg::Cast<float,half,CastEven>(m1,lo2,mh);
                    Reg::StoreAlign(piv+k*64u,m1,all);
                }
            }
            vectorDone();
            countPass8Way(blocks);
            __VEC_SCOPE__ {
                U n=64; Mask all=Reg::UpdateMask<float>(n),many;
                F lo,hi,k,mA,mB,cA,cB,m15,c15,m37,c37;
                Reg::LoadAlign(lo,ctrl); Reg::LoadAlign(hi,ctrl+64);
                Reg::Duplicate(k,508.f,all);
                Reg::LoadAlign(mA,piv+3*64); Reg::LoadAlign(cA,cnt+3*64);
                Reg::Compare<float,CMPMODE::GE>(many,cA,k,all);
                Reg::Select(lo,mA,lo,many); Reg::Select(hi,hi,mA,many);
                Reg::LoadAlign(mA,piv+1*64); Reg::LoadAlign(mB,piv+5*64); Reg::Select(mA,mB,mA,many);
                Reg::LoadAlign(cA,cnt+1*64); Reg::LoadAlign(cB,cnt+5*64); Reg::Select(cA,cB,cA,many);
                Reg::LoadAlign(m15,piv+0*64); Reg::LoadAlign(mB,piv+4*64); Reg::Select(m15,mB,m15,many);
                Reg::LoadAlign(c15,cnt+0*64); Reg::LoadAlign(cB,cnt+4*64); Reg::Select(c15,cB,c15,many);
                Reg::LoadAlign(m37,piv+2*64); Reg::LoadAlign(mB,piv+6*64); Reg::Select(m37,mB,m37,many);
                Reg::LoadAlign(c37,cnt+2*64); Reg::LoadAlign(cB,cnt+6*64); Reg::Select(c37,cB,c37,many);
                Reg::Compare<float,CMPMODE::GE>(many,cA,k,all);
                Reg::Select(lo,mA,lo,many); Reg::Select(hi,hi,mA,many);
                Reg::Select(mA,m37,m15,many); Reg::Select(cA,c37,c15,many);
                Reg::Compare<float,CMPMODE::GE>(many,cA,k,all);
                Reg::Select(lo,mA,lo,many); Reg::Select(hi,hi,mA,many);
                Reg::StoreAlign(ctrl,lo,all); Reg::StoreAlign(ctrl+64,hi,all);
            }
            vectorDone();
        }
        countStrictGreater(blocks);
        auto needP=fp(Need);
        __VEC_SCOPE__ {
            U n=64,v=rows; Mask all=Reg::UpdateMask<float>(n),active=Reg::UpdateMask<float>(v),rank;
            F z,need,c; I q,limit; Reg::Arange<int32_t>(q,int(pos)); Reg::Duplicate(limit,2099,all);
            Reg::Compare<int32_t,CMPMODE::GE>(rank,q,limit,all);
            Reg::Duplicate(z,0.f,all); Reg::Duplicate(need,508.f,all); Reg::LoadAlign(c,cnt);
            Reg::Select(need,need,z,rank); Reg::Select(need,need,z,active); Reg::Sub(need,need,c,all);
            Reg::StoreAlign(needP,need,all);
        }
        vectorDone(); verify(Need,64,0.f,508.f); finishMask(pos,rows,blocks,writeSel);
    }

    __aicore__ __attribute__((always_inline)) void issueQ8Load(U dstUb,U groupHead,U m,U q,U rows) {
        U rowStart=q*8u;
        U live8=rows>rowStart ? (rows-rowStart<8u ? rows-rowStart : 8u) : 0u;
        if (live8<8u) {
            Duplicate(h(dstUb),static_cast<half>(0.f),16384u);
            vectorDone();
        }
        if (live8) {
            edge<HardEvent::V_MTE2>();
            for (U hq=0;hq<8u;++hq)
                copy_gm_to_ubuf(ptr(dstUb+hq*4096u),plane(2u*(groupHead+hq),m+rowStart),0,1,live8*16u,0,0);
        }
    }

    __aicore__ __attribute__((always_inline)) void normRopePackQ8(U srcUb,U dstUb,U q) {
        constexpr U W=96*KiB, WH=97*KiB, InvF=98*KiB, InvH=InvF+256u, QCos=100*KiB, QSin=108*KiB;
        auto xH=reinterpret_cast<__ubuf__ half*>(ptr(srcUb));
        auto wF=fp(W);
        auto wH=reinterpret_cast<__ubuf__ half*>(ptr(WH));
        auto invF=fp(InvF);
        auto invH=reinterpret_cast<__ubuf__ half*>(ptr(InvH));
        auto cs=fp(QCos)+q*256u;
        auto sn=fp(QSin)+q*256u;
        // Pass 1: exact FP32 sumSq across all 64 rows (8 heads x 8 tok) -> 1 vector invRms = 0.0625 / sqrt(mean + 1e-6)
        __VEC_SCOPE__ {
            U nh=128, nf=64;
            Mask mh=Reg::UpdateMask<half>(nh), mf=Reg::UpdateMask<float>(nf);
            Reg::RegTensor<half> h0,h1,ih;
            F e0,o0,e1,o1,sq,d,num;
            Reg::UnalignReg ureg;
            auto sumP=invF;
            #pragma nounroll
            for (U row=0;row<64u;++row) {
                U ro=row*256u;
                Reg::LoadAlign(h0,xH+ro); Reg::LoadAlign(h1,xH+ro+128u);
                Reg::Cast<float,half,CastEven>(e0,h0,mh); Reg::Cast<float,half,CastOdd>(o0,h0,mh);
                Reg::Cast<float,half,CastEven>(e1,h1,mh); Reg::Cast<float,half,CastOdd>(o1,h1,mh);
                Reg::Mul(e0,e0,e0,mf); Reg::Mula(e0,o0,o0,mf);
                Reg::Mula(e0,e1,e1,mf); Reg::Mula(e0,o1,o1,mf);
                Reg::ReduceSum<float,float,Reg::MaskMergeMode::ZEROING>(sq,e0,mf);
                Reg::DataCopyUnAlign(sumP,sq,ureg,1);
            }
            Reg::DataCopyUnAlignPost(sumP,ureg,0);
            mem_bar(VST_VLD);
            Reg::LoadAlign(d,invF);
            Reg::Muls(d,d,1.f/256.f,mf);
            Reg::Adds(d,d,1.e-6f,mf);
            Reg::Sqrt(d,d,mf);
            Reg::Duplicate(num,0.0625f,mf);
            Reg::Div(d,num,d,mf);
            Reg::StoreAlign(invF,d,mf);
            Reg::Cast<half,float,PackF32ToF16>(ih,d,mf);
            Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(invH,ih,mf);
        }
        vectorDone();
        // Pass 2: 128-wide FP16 norm+scale on dims 0..255 + exact FP32 norm+RoPE overwrite on dims 0..63
        __VEC_SCOPE__ {
            U nh=128, nf=64;
            Mask mh=Reg::UpdateMask<half>(nh), mf=Reg::UpdateMask<float>(nf), lower;
            I lane,limit,mask,idx,other;
            Reg::Arange<int32_t>(lane,0); Reg::Duplicate(limit,32,mf); Reg::Duplicate(mask,31,mf);
            Reg::Compare<int32_t,CMPMODE::LT>(lower,lane,limit,mf);
            Reg::And(idx,lane,mask,mf); Reg::Adds(other,idx,32,mf); Reg::Select(other,other,idx,lower);
            Reg::RegTensor<half> wH0,wH1,h0,h1,lo2,hi2,dH,r0H;
            F wF0,dF,x,y,co,si,neg;
            Reg::LoadAlign(wH0,wH); Reg::LoadAlign(wH1,wH+128u);
            Reg::LoadAlign(wF0,wF);
            // dt-outer hoists Cos/Sin gathers 8x (16 instead of 128) and pairs 2 heads per mem_bar(VST_VLD) (32 instead of 64)!
            #pragma nounroll
            for (U dt=0;dt<8u;++dt) {
                Reg::Gather(co,cs+dt*32u,(Index&)idx,mf);
                Reg::Gather(si,sn+dt*32u,(Index&)idx,mf);
                #pragma nounroll
                for (U hq=0;hq<8u;hq+=2u) {
                    U r0=hq*8u+dt, ro0=r0*256u;
                    U r1=(hq+1u)*8u+dt, ro1=r1*256u;
                    brcH(dH,invH+r0); brc(dF,invF+r0);
                    Reg::LoadAlign(h0,xH+ro0); Reg::LoadAlign(h1,xH+ro0+128u);
                    Reg::Interleave(lo2,hi2,h0,h0);
                    Reg::Cast<float,half,CastEven>(x,lo2,mh);
                    Reg::Mul(h0,h0,wH0,mh); Reg::Mul(h0,h0,dH,mh);
                    Reg::Mul(h1,h1,wH1,mh); Reg::Mul(h1,h1,dH,mh);
                    Reg::StoreAlign(xH+ro0,h0,mh); Reg::StoreAlign(xH+ro0+128u,h1,mh);
                    Reg::Mul(x,x,wF0,mf); Reg::Mul(x,x,dF,mf);
                    Reg::StoreAlign(wF+128u,x,mf);

                    brcH(dH,invH+r1); brc(dF,invF+r1);
                    Reg::LoadAlign(h0,xH+ro1); Reg::LoadAlign(h1,xH+ro1+128u);
                    Reg::Interleave(lo2,hi2,h0,h0);
                    Reg::Cast<float,half,CastEven>(y,lo2,mh);
                    Reg::Mul(h0,h0,wH0,mh); Reg::Mul(h0,h0,dH,mh);
                    Reg::Mul(h1,h1,wH1,mh); Reg::Mul(h1,h1,dH,mh);
                    Reg::StoreAlign(xH+ro1,h0,mh); Reg::StoreAlign(xH+ro1+128u,h1,mh);
                    Reg::Mul(y,y,wF0,mf); Reg::Mul(y,y,dF,mf);
                    Reg::StoreAlign(wF+192u,y,mf);
                    mem_bar(VST_VLD);

                    F y0, y1;
                    Reg::Gather(y0,wF+128u,(Index&)other,mf);
                    Reg::Gather(y1,wF+192u,(Index&)other,mf);
                    Reg::Neg(neg,y0,mf); Reg::Select(y0,neg,y0,lower);
                    Reg::Mul(x,x,co,mf); Reg::Mul(y0,y0,si,mf); Reg::Add(x,x,y0,mf);
                    Reg::Cast<half,float,PackF32ToF16>(r0H,x,mf);
                    Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(xH+ro0,r0H,mf);

                    Reg::Neg(neg,y1,mf); Reg::Select(y1,neg,y1,lower);
                    Reg::Mul(y,y,co,mf); Reg::Mul(y1,y1,si,mf); Reg::Add(y,y,y1,mf);
                    Reg::Cast<half,float,PackF32ToF16>(r0H,y,mf);
                    Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(xH+ro1,r0H,mf);
                }
            }
        }
        vectorDone();
        // Pass 3: 128-lane VGATHER2.b16 pack [8 heads, 8 tok, 256] -> FRACTAL_ZZ [4(m1), 16(k1), 16, 16] (32 KiB)
        auto s16=reinterpret_cast<__ubuf__ uint16_t*>(ptr(srcUb));
        auto d16=reinterpret_cast<__ubuf__ uint16_t*>(ptr(dstUb));
        __VEC_SCOPE__ {
            U nu=128; Mask m128=Reg::UpdateMask<uint16_t>(nu);
            Reg::RegTensor<int16_t> lane,hqId,k0,m15,idx;
            Reg::RegTensor<uint16_t> v0,v1;
            Reg::Arange<int16_t>(lane,int16_t(0));
            Reg::ShiftRights(hqId,lane,int16_t(4),m128);
            Reg::Duplicate(m15,int16_t(15),m128);
            Reg::And(k0,lane,m15,m128);
            Reg::Muls(hqId,hqId,int16_t(2048),m128);
            Reg::Add(idx,hqId,k0,m128);
            #pragma nounroll
            for (U m1=0;m1<4u;++m1) {
                #pragma nounroll
                for (U k1=0;k1<16u;++k1) {
                    Reg::Gather(v0,s16+(m1*2u)*256u+k1*16u,(Reg::RegTensor<uint16_t>&)idx,m128);
                    Reg::Gather(v1,s16+(m1*2u+1u)*256u+k1*16u,(Reg::RegTensor<uint16_t>&)idx,m128);
                    Reg::StoreAlign(d16+m1*4096u+k1*256u,v0,m128);
                    Reg::StoreAlign(d16+m1*4096u+k1*256u+128u,v1,m128);
                }
            }
        }
        vectorDone();
    }

    // Pack 8 Q-heads into 8 contiguous 32 KiB M_Q=64 FRACTAL_ZZ tiles in L1[0..256K)!
    // Ping-pongs MTE2(q+1) || V(normRopePackQ8, q) || contiguous 32 KiB MTE3(q): 1024x fewer MTE3 bursts!
    __aicore__ __attribute__((noinline)) void queries8(U m,U rows,U groupHead) {
        constexpr U W=96*KiB, WH=97*KiB, QCos=100*KiB, QSin=108*KiB;
        static_assert(QSin+8192<=Bits);
        read(W,weights+qnormOff(),1024);
        Cast(h(WH),f(W),RoundMode::CAST_RINT,256); vectorDone();
        if (rows<64) fill(QCos,0,4096);
        const U ropePos=(kv4Window ? 0u : start)+m;
        read(QCos,pd+40894464*4+ropePos*128,128,rows,0);
        read(QSin,pd+41484288*4+ropePos*128,128,rows,0);
        edge<HardEvent::MTE1_MTE3>();
        issueQ8Load(0u,groupHead,m,0u,rows);
        SetFlag<HardEvent::MTE2_V>(0);
        SetFlag<HardEvent::MTE3_V>(0);
        for (U q=0;q<7u;++q) {
            U curSrc=(q&1u) ? 64*KiB : 0u;
            U nxtSrc=(q&1u) ? 0u : 64*KiB;
            WaitFlag<HardEvent::MTE2_V>(0);
            issueQ8Load(nxtSrc,groupHead,m,q+1u,rows);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
            normRopePackQ8(curSrc,32*KiB,q);
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_cbuf(cache(q*32768u),ptr(32*KiB),0,1,1024,0,0);
            SetFlag<HardEvent::MTE3_V>(0);
        }
        WaitFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
        normRopePackQ8(64*KiB,32*KiB,7u);
        edge<HardEvent::V_MTE3>();
        copy_ubuf_to_cbuf(cache(7u*32768u),ptr(32*KiB),0,1,1024,0,0);
        edge<HardEvent::MTE3_MTE1>(); edge<HardEvent::MTE3_V>();
        fill(Mall,Empty,512); fill(Lall,0,512);
    }

    // Returns 4-bit active mask (bit q = 16-tok block q active) using preloaded UB[Bits] TileActive (ZERO GM reads!)
    __aicore__ inline U getTileActiveMaskUb(U key,U blocks,U pos,U nSubQ,uint64_t ubBase) {
        U mask=(1u<<nSubQ)-1u;
        for (U q=0;q<nSubQ;++q)
            if (key>pos+q*16+15) mask &= ~(1u<<q);
        if (!mask || blocks<=524) return mask;
        if (2099<=pos && key+128<=blocks*4 && key+127<pos) {
            uint64_t off=ubBase+Bits+static_cast<uint64_t>(key/128)*16ULL;
            uint64_t w0=ubLd64(off);
            uint64_t w1=ubLd64(off+8);
            U spMask=0;
            if (w0&0xFFFFFFFFULL) spMask|=1u;
            if (w0>>32)           spMask|=2u;
            if (w1&0xFFFFFFFFULL) spMask|=4u;
            if (w1>>32)           spMask|=8u;
            mask &= spMask;
        }
        return mask;
    }

    // Build [64, 128] ADDITIVE FP16 causal mask (0.0h valid, -32000.0h masked) into L1[MaskL1]
    __aicore__ __attribute__((always_inline)) void buildDenseMask(U pos,U rows,U key) {
        auto mOut=fp(MaskF);
        __VEC_SCOPE__ {
            U n=64; Mask all=Reg::UpdateMask<float>(n),ok0,ok1;
            I lane,k0,k1,qI;
            F zero,negM,m0,m1;
            Reg::Arange<int32_t>(lane,0);
            Reg::Adds(k0,lane,int(key),all); Reg::Adds(k1,lane,int(key+64),all);
            Reg::Duplicate(zero,0.f,all); Reg::Duplicate(negM,MaskAddVal,all);
            #pragma nounroll
            for (U r=0;r<64;++r) {
                Reg::Duplicate(qI,int(pos+r),all);
                Reg::Compare<int32_t,CMPMODE::GE>(ok0,qI,k0,all);
                Reg::Compare<int32_t,CMPMODE::GE>(ok1,qI,k1,all);
                Reg::Select(m0,zero,negM,ok0); Reg::Select(m1,zero,negM,ok1);
                Reg::StoreAlign(mOut+r*128,m0,all);
                Reg::StoreAlign(mOut+r*128+64,m1,all);
            }
        }
        vectorDone();
        for (U r=rows;r<64;++r) fill(MaskF+r*512,MaskAddVal,128);
        Cast(h(48*KiB),f(MaskF),RoundMode::CAST_RINT,8192); vectorDone();
        push(MaskL1,48*KiB,16384);
        SetFlag<HardEvent::MTE3_S>(2); WaitFlag<HardEvent::MTE3_S>(2);
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID0); wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
    }

    // Read <= 4 KiB SelectedH into UB[0..4K) before issuing next KV MTE2
    __aicore__ __attribute__((always_inline)) void readSelectedH(U key,U blocks) {
        edge<HardEvent::MTE3_MTE2>();
        U b0=key/4;
        U nBlk=b0<blocks ? (blocks-b0<32 ? blocks-b0 : 32) : 0;
        if (nBlk<32) fill(0,0,1024);
        if (nBlk) read(0,ws+SelectedH+b0*128,nBlk*128);
    }

    // Build exact ADDITIVE FP16 sparse mask from UB[selSrcUb..+4K) (runs OVERLAPPED with Mmad(QK, q0)!).
    // Writes q0 directly to UB[MaskH] (when qActMask!=15) and active q's to MaskL1.
    __aicore__ __attribute__((always_inline)) void buildSparse128MaskBody(U pos,U rows,U key,U blocks,U qActMask,U q0,U selSrcUb=0u) {
        U b0=key/4;
        if (rows==64 && pos>=2099 && key+127<pos && key+128<=blocks*4) {
            auto sH=reinterpret_cast<__ubuf__ half*>(ptr(selSrcUb));
            half negOneH=static_cast<half>(-1.f), scaleH=static_cast<half>(32000.f);
            __VEC_SCOPE__ {
                U nh=128; Mask mh=Reg::UpdateMask<half>(nh);
                Reg::RegTensor<half> hv0,hv1;
                #pragma nounroll
                for (U j=0;j<2048;j+=256) {
                    Reg::LoadAlign(hv0,sH+j); Reg::LoadAlign(hv1,sH+j+128);
                    Reg::Adds(hv0,hv0,negOneH,mh); Reg::Adds(hv1,hv1,negOneH,mh);
                    Reg::Muls(hv0,hv0,scaleH,mh); Reg::Muls(hv1,hv1,scaleH,mh);
                    Reg::StoreAlign(sH+j,hv0,mh); Reg::StoreAlign(sH+j+128,hv1,mh);
                }
            }
            vectorDone();
            Cast(f(4096),h(selSrcUb),RoundMode::CAST_NONE,2048); vectorDone();
            auto selF=fp(4096), mOut=fp(MaskF);
            if (qActMask==15u) {
                __VEC_SCOPE__ {
                    U n=64; Mask all=Reg::UpdateMask<float>(n);
                    I lane,bIdx0,sIdx0,sIdx1,sIdx2,sIdx3; F m0,m1,m2,m3;
                    Reg::Arange<int32_t>(lane,0);
                    Reg::ShiftRights(bIdx0,lane,int16_t(2),all);
                    Reg::Muls(sIdx0,bIdx0,64,all);
                    Reg::Adds(sIdx1,sIdx0,1024,all);
                    Reg::Adds(sIdx2,sIdx0,1,all);
                    Reg::Adds(sIdx3,sIdx1,1,all);
                    #pragma nounroll
                    for (U r=0;r<64;r+=2) {
                        Reg::Gather(m0,selF,(Index&)sIdx0,all);
                        Reg::Gather(m1,selF,(Index&)sIdx1,all);
                        Reg::Gather(m2,selF,(Index&)sIdx2,all);
                        Reg::Gather(m3,selF,(Index&)sIdx3,all);
                        Reg::Adds(sIdx0,sIdx0,2,all); Reg::Adds(sIdx1,sIdx1,2,all);
                        Reg::Adds(sIdx2,sIdx2,2,all); Reg::Adds(sIdx3,sIdx3,2,all);
                        Reg::StoreAlign(mOut+r*128,m0,all);
                        Reg::StoreAlign(mOut+r*128+64,m1,all);
                        Reg::StoreAlign(mOut+(r+1)*128,m2,all);
                        Reg::StoreAlign(mOut+(r+1)*128+64,m3,all);
                    }
                }
                vectorDone();
                Cast(h(48*KiB),f(MaskF),RoundMode::CAST_RINT,8192); vectorDone();
                push(MaskL1,48*KiB,16384);
                SetFlag<HardEvent::MTE3_S>(2); WaitFlag<HardEvent::MTE3_S>(2);
                set_flag(PIPE_V,PIPE_FIX,EVENT_ID0); wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
                return;
            }
            for (U q=0;q<4;++q) {
                if (!((qActMask>>q)&1u)) continue;
                U rStart=q*16u;
                __VEC_SCOPE__ {
                    U n=64; Mask all=Reg::UpdateMask<float>(n);
                    I lane,bIdx0,sIdx0,sIdx1; F m0,m1;
                    Reg::Arange<int32_t>(lane,0);
                    Reg::ShiftRights(bIdx0,lane,int16_t(2),all);
                    Reg::Muls(sIdx0,bIdx0,64,all);
                    Reg::Adds(sIdx0,sIdx0,int(rStart),all);
                    Reg::Adds(sIdx1,sIdx0,1024,all);
                    #pragma nounroll
                    for (U r=0;r<16;++r) {
                        Reg::Gather(m0,selF,(Index&)sIdx0,all);
                        Reg::Gather(m1,selF,(Index&)sIdx1,all);
                        Reg::Adds(sIdx0,sIdx0,1,all);
                        Reg::Adds(sIdx1,sIdx1,1,all);
                        Reg::StoreAlign(mOut+r*128,m0,all);
                        Reg::StoreAlign(mOut+r*128+64,m1,all);
                    }
                }
                vectorDone();
                if (q==q0) {
                    Cast(h(MaskH),f(MaskF),RoundMode::CAST_RINT,2048); vectorDone();
                } else {
                    Cast(h(48*KiB),f(MaskF),RoundMode::CAST_RINT,2048); vectorDone();
                    push(MaskL1+q*4096,48*KiB,4096);
                }
            }
            SetFlag<HardEvent::MTE3_S>(2); WaitFlag<HardEvent::MTE3_S>(2);
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID0); wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
            return;
        }

        Cast(f(4096),h(selSrcUb),RoundMode::CAST_NONE,2048); vectorDone();
        auto selF=fp(4096), mOut=fp(MaskF);
        if (rows==64u && pos>=2099u && qActMask==15u) {
            constexpr U rStart=0u;
            __VEC_SCOPE__ {
                U n=64; Mask all=Reg::UpdateMask<float>(n),take,ok0,ok1;
                I lane,bIdx0,bIdx1,sIdx0,sIdx1,k0,k1,bv0,bv1,qI,bqI;
                F zero,negM,one,halfV,m0,m1;
                Reg::Arange<int32_t>(lane,0);
                Reg::ShiftRights(bIdx0,lane,int16_t(2),all);
                Reg::Adds(bIdx1,bIdx0,16,all);
                Reg::Muls(sIdx0,bIdx0,64,all);
                Reg::Adds(sIdx0,sIdx0,int(rStart),all);
                Reg::Adds(sIdx1,sIdx0,1024,all);
                Reg::Adds(k0,lane,int(key),all); Reg::Adds(k1,lane,int(key+64),all);
                Reg::Adds(bv0,bIdx0,int(b0),all); Reg::Adds(bv1,bIdx1,int(b0),all);
                Reg::Duplicate(zero,0.f,all); Reg::Duplicate(negM,MaskAddVal,all);
                Reg::Duplicate(one,1.f,all); Reg::Duplicate(halfV,0.5f,all);
                #pragma nounroll
                for (U r=0;r<64u;++r) {
                    Reg::Gather(m0,selF,(Index&)sIdx0,all);
                    Reg::Gather(m1,selF,(Index&)sIdx1,all);
                    Reg::Adds(sIdx0,sIdx0,1,all);
                    Reg::Adds(sIdx1,sIdx1,1,all);
                    Reg::Duplicate(qI,int(pos+rStart+r),all);
                    Reg::Compare<int32_t,CMPMODE::GE>(ok0,qI,k0,all);
                    Reg::Compare<int32_t,CMPMODE::GE>(ok1,qI,k1,all);
                    Reg::Adds(bqI,qI,1,all); Reg::ShiftRights(bqI,bqI,int16_t(2),all);
                    Reg::Compare<int32_t,CMPMODE::GE>(take,bv0,bqI,all); Reg::Select(m0,one,m0,take);
                    Reg::Compare<int32_t,CMPMODE::GE>(take,bv1,bqI,all); Reg::Select(m1,one,m1,take);
                    Reg::Select(m0,m0,zero,ok0); Reg::Select(m1,m1,zero,ok1);
                    Reg::Compare<float,CMPMODE::GE>(take,m0,halfV,all); Reg::Select(m0,zero,negM,take);
                    Reg::Compare<float,CMPMODE::GE>(take,m1,halfV,all); Reg::Select(m1,zero,negM,take);
                    Reg::StoreAlign(mOut+r*128u,m0,all);
                    Reg::StoreAlign(mOut+r*128u+64u,m1,all);
                }
            }
            vectorDone();
            Cast(h(48*KiB),f(MaskF),RoundMode::CAST_RINT,8192); vectorDone();
            push(MaskL1,48*KiB,16384);
        } else for (U q=0;q<4;++q) {
            if (!((qActMask>>q)&1u)) continue;
            U rStart=q*16u;
            __VEC_SCOPE__ {
                U n=64; Mask all=Reg::UpdateMask<float>(n),take,ok0,ok1,rowOk;
                I lane,bIdx0,bIdx1,sIdx0,sIdx1,k0,k1,bv0,bv1,qI,bqI,zI,limI,endRowI;
                F zero,negM,one,halfV,m0,m1;
                Reg::Arange<int32_t>(lane,0);
                Reg::ShiftRights(bIdx0,lane,int16_t(2),all);
                Reg::Adds(bIdx1,bIdx0,16,all);
                Reg::Muls(sIdx0,bIdx0,64,all);
                Reg::Adds(sIdx0,sIdx0,int(rStart),all);
                Reg::Adds(sIdx1,sIdx0,1024,all);
                Reg::Adds(k0,lane,int(key),all); Reg::Adds(k1,lane,int(key+64),all);
                Reg::Adds(bv0,bIdx0,int(b0),all); Reg::Adds(bv1,bIdx1,int(b0),all);
                Reg::Duplicate(zero,0.f,all); Reg::Duplicate(negM,MaskAddVal,all);
                Reg::Duplicate(one,1.f,all); Reg::Duplicate(halfV,0.5f,all);
                Reg::Duplicate(zI,0,all); Reg::Duplicate(limI,524,all);
                Reg::Duplicate(endRowI,int(pos+rows),all);
                #pragma nounroll
                for (U r=0;r<16;++r) {
                    Reg::Gather(m0,selF,(Index&)sIdx0,all);
                    Reg::Gather(m1,selF,(Index&)sIdx1,all);
                    Reg::Adds(sIdx0,sIdx0,1,all);
                    Reg::Adds(sIdx1,sIdx1,1,all);
                    Reg::Duplicate(qI,int(pos+rStart+r),all);
                    Reg::Compare<int32_t,CMPMODE::LT>(rowOk,qI,endRowI,all);
                    Reg::Compare<int32_t,CMPMODE::GE>(ok0,qI,k0,all);
                    Reg::Compare<int32_t,CMPMODE::GE>(ok1,qI,k1,all);
                    Reg::Adds(bqI,qI,1,all); Reg::ShiftRights(bqI,bqI,int16_t(2),all);
                    Reg::Compare<int32_t,CMPMODE::GT>(take,bqI,limI,all); Reg::Select(bqI,bqI,zI,take);
                    Reg::Compare<int32_t,CMPMODE::GE>(take,bv0,bqI,all); Reg::Select(m0,one,m0,take);
                    Reg::Compare<int32_t,CMPMODE::GE>(take,bv1,bqI,all); Reg::Select(m1,one,m1,take);
                    Reg::Select(m0,m0,zero,ok0); Reg::Select(m1,m1,zero,ok1);
                    Reg::Select(m0,m0,zero,rowOk); Reg::Select(m1,m1,zero,rowOk);
                    Reg::Compare<float,CMPMODE::GE>(take,m0,halfV,all); Reg::Select(m0,zero,negM,take);
                    Reg::Compare<float,CMPMODE::GE>(take,m1,halfV,all); Reg::Select(m1,zero,negM,take);
                    Reg::StoreAlign(mOut+r*128,m0,all);
                    Reg::StoreAlign(mOut+r*128+64,m1,all);
                }
            }
            vectorDone();
            if (q==q0 && qActMask!=15u) {
                Cast(h(MaskH),f(MaskF),RoundMode::CAST_RINT,2048); vectorDone();
            } else {
                Cast(h(48*KiB),f(MaskF),RoundMode::CAST_RINT,2048); vectorDone();
                push(MaskL1+q*4096,48*KiB,4096);
            }
        }
        SetFlag<HardEvent::MTE3_S>(2); WaitFlag<HardEvent::MTE3_S>(2);
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID0); wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
    }
