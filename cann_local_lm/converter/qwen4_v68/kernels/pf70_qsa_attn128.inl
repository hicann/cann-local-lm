    template<U N>
    __aicore__ __attribute__((always_inline)) void FixL0cToUb_M128_Slot(U dst,U ccHalfOff) {
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(ptr(dst)),
            reinterpret_cast<__cc__ half*>(c.GetPhyAddr())+ccHalfOff,0,N,128,N,128,0,0,0,0,false,true,
            0ULL,0,false,false,0,false,false,false,false);
        set_flag(PIPE_FIX,PIPE_V,EVENT_ID1); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        edge<HardEvent::FIX_M>();
    }

    template<U N>
    __aicore__ __attribute__((always_inline)) void FixL0cToUb_M128_Body(U dst) {
        FixL0cToUb_M128_Slot<N>(dst,0);
    }

    template<U N>
    __aicore__ __attribute__((always_inline)) void FixL0cToUb_M128(U dst) {
        SetFlag<HardEvent::M_FIX>(1); WaitFlag<HardEvent::M_FIX>(1);
        FixL0cToUb_M128_Slot<N>(dst,0);
    }

    __aicore__ __attribute__((always_inline)) void wholeReduceMaxH(U dst,U src,U repeat) {
        AscendC::WholeReduceUnalignCall<true,false,false,false,
            Reg::ReduceMax<half,Reg::MaskMergeMode::ZEROING,Reg::RegTensor<half>>,half,half>(
            reinterpret_cast<__ubuf__ half*>(ptr(dst)),reinterpret_cast<__ubuf__ half*>(ptr(src)),
            static_cast<int32_t>(repeat),1u,0u,1u,8u,128u,nullptr,ReduceOrder::ORDER_ONLY_VALUE);
        vectorDone();
    }

    __aicore__ __attribute__((always_inline)) void reduceMax128(U sUb,U dstFOff) {
        auto sH=reinterpret_cast<__ubuf__ half*>(ptr(sUb));
        auto rH=reinterpret_cast<__ubuf__ half*>(ptr(RedH));
        __VEC_SCOPE__ {
            U nh=128; Mask mh=Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> v0,v1,v2,v3;
            Reg::UnalignReg ureg;
            #pragma nounroll
            for (U r=0;r<128;r+=4) {
                Reg::LoadAlign(v0,sH+r*128);     Reg::LoadAlign(v1,sH+(r+1)*128);
                Reg::LoadAlign(v2,sH+(r+2)*128); Reg::LoadAlign(v3,sH+(r+3)*128);
                Reg::ReduceMax(v0,v0,mh); Reg::ReduceMax(v1,v1,mh);
                Reg::ReduceMax(v2,v2,mh); Reg::ReduceMax(v3,v3,mh);
                Reg::DataCopyUnAlign(rH,v0,ureg,1); Reg::DataCopyUnAlign(rH,v1,ureg,1);
                Reg::DataCopyUnAlign(rH,v2,ureg,1); Reg::DataCopyUnAlign(rH,v3,ureg,1);
            }
            Reg::DataCopyUnAlignPost(rH,ureg,0);
        }
        vectorDone();
        Cast(f(dstFOff),h(RedH),RoundMode::CAST_NONE,128); vectorDone();
    }

    // Fused r+=4 unrolled VEXP.f16 + VCADD.f16 (ZERO 32 KiB UB reload for row-sum!).
    // When FullValid==true, S - m_new - Ln8 <= -2.08 is finite & negative, so VMAXS(-20) is skipped!
    template<bool FullValid>
    __aicore__ __attribute__((always_inline)) void expAndSum128Unroll4(U sUb,U redUb) {
        auto sH=reinterpret_cast<__ubuf__ half*>(ptr(sUb));
        auto nmH=reinterpret_cast<__ubuf__ half*>(ptr(NegMsH));
        auto rH=reinterpret_cast<__ubuf__ half*>(ptr(redUb));
        half loH=static_cast<half>(-20.f);
        __VEC_SCOPE__ {
            U nh=128; Mask mh=Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> v0,v1,v2,v3,m0,m1,m2,m3;
            Reg::UnalignReg ureg;
            #pragma nounroll
            for (U r=0;r<128;r+=4) {
                brcH(m0,nmH+r);     brcH(m1,nmH+r+1);
                brcH(m2,nmH+r+2);   brcH(m3,nmH+r+3);
                Reg::LoadAlign(v0,sH+r*128);       Reg::LoadAlign(v1,sH+(r+1)*128);
                Reg::LoadAlign(v2,sH+(r+2)*128);   Reg::LoadAlign(v3,sH+(r+3)*128);
                Reg::Add(v0,v0,m0,mh); Reg::Add(v1,v1,m1,mh);
                Reg::Add(v2,v2,m2,mh); Reg::Add(v3,v3,m3,mh);
                if constexpr (!FullValid) {
                    Reg::Maxs(v0,v0,loH,mh); Reg::Maxs(v1,v1,loH,mh);
                    Reg::Maxs(v2,v2,loH,mh); Reg::Maxs(v3,v3,loH,mh);
                }
                Reg::Exp(v0,v0,mh); Reg::Exp(v1,v1,mh);
                Reg::Exp(v2,v2,mh); Reg::Exp(v3,v3,mh);
                Reg::StoreAlign(sH+r*128,v0,mh);       Reg::StoreAlign(sH+(r+1)*128,v1,mh);
                Reg::StoreAlign(sH+(r+2)*128,v2,mh);   Reg::StoreAlign(sH+(r+3)*128,v3,mh);
                Reg::ReduceSum<half,half,Reg::MaskMergeMode::ZEROING>(v0,v0,mh);
                Reg::ReduceSum<half,half,Reg::MaskMergeMode::ZEROING>(v1,v1,mh);
                Reg::ReduceSum<half,half,Reg::MaskMergeMode::ZEROING>(v2,v2,mh);
                Reg::ReduceSum<half,half,Reg::MaskMergeMode::ZEROING>(v3,v3,mh);
                Reg::DataCopyUnAlign(rH,v0,ureg,1); Reg::DataCopyUnAlign(rH,v1,ureg,1);
                Reg::DataCopyUnAlign(rH,v2,ureg,1); Reg::DataCopyUnAlign(rH,v3,ureg,1);
            }
            Reg::DataCopyUnAlignPost(rH,ureg,0);
        }
    }

    // Fused Additive FP16 Mask + VCMAX.f16 row-max in ONE single pass (ZERO 32 KiB UB re-read!)
    __aicore__ __attribute__((always_inline)) void addMaskAndReduceMax128(U q,U sUb,bool maskInUb,U maskUbOff,U dstFOff) {
        if (!maskInUb) pull(maskUbOff,MaskL1+q*4096,4096);
        auto sH=reinterpret_cast<__ubuf__ half*>(ptr(sUb));
        auto mkH=reinterpret_cast<__ubuf__ half*>(ptr(maskUbOff));
        auto rH=reinterpret_cast<__ubuf__ half*>(ptr(RedH));
        __VEC_SCOPE__ {
            U nh=128; Mask mh=Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> sv0,sv1,sv2,sv3,mv;
            Reg::UnalignReg ureg;
            #pragma nounroll
            for (U qt=0;qt<16;++qt) {
                Reg::LoadAlign(mv,mkH+qt*128);
                U baseR=qt*1024;
                Reg::LoadAlign(sv0,sH+baseR);     Reg::LoadAlign(sv1,sH+baseR+128);
                Reg::LoadAlign(sv2,sH+baseR+256); Reg::LoadAlign(sv3,sH+baseR+384);
                Reg::Add(sv0,sv0,mv,mh); Reg::Add(sv1,sv1,mv,mh);
                Reg::Add(sv2,sv2,mv,mh); Reg::Add(sv3,sv3,mv,mh);
                Reg::StoreAlign(sH+baseR,sv0,mh);     Reg::StoreAlign(sH+baseR+128,sv1,mh);
                Reg::StoreAlign(sH+baseR+256,sv2,mh); Reg::StoreAlign(sH+baseR+384,sv3,mh);
                Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh);
                Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                Reg::DataCopyUnAlign(rH,sv0,ureg,1); Reg::DataCopyUnAlign(rH,sv1,ureg,1);
                Reg::DataCopyUnAlign(rH,sv2,ureg,1); Reg::DataCopyUnAlign(rH,sv3,ureg,1);
                Reg::LoadAlign(sv0,sH+baseR+512); Reg::LoadAlign(sv1,sH+baseR+640);
                Reg::LoadAlign(sv2,sH+baseR+768); Reg::LoadAlign(sv3,sH+baseR+896);
                Reg::Add(sv0,sv0,mv,mh); Reg::Add(sv1,sv1,mv,mh);
                Reg::Add(sv2,sv2,mv,mh); Reg::Add(sv3,sv3,mv,mh);
                Reg::StoreAlign(sH+baseR+512,sv0,mh); Reg::StoreAlign(sH+baseR+640,sv1,mh);
                Reg::StoreAlign(sH+baseR+768,sv2,mh); Reg::StoreAlign(sH+baseR+896,sv3,mh);
                Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh);
                Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                Reg::DataCopyUnAlign(rH,sv0,ureg,1); Reg::DataCopyUnAlign(rH,sv1,ureg,1);
                Reg::DataCopyUnAlign(rH,sv2,ureg,1); Reg::DataCopyUnAlign(rH,sv3,ureg,1);
            }
            Reg::DataCopyUnAlignPost(rH,ureg,0);
        }
        vectorDone();
        Cast(f(dstFOff),h(RedH),RoundMode::CAST_NONE,128); vectorDone();
    }

    // Zero-MaskL1 inline VINTLV.b16 4x expansion of SelectedT[q] ([16 tok, 32 blk] FP16) + VADD.f16 + VCMAX.f16!
    __aicore__ __attribute__((always_inline)) void addMaskSelTAndReduceMax128(U q,U sUb,U selTUb,U dstFOff) {
        auto sH=reinterpret_cast<__ubuf__ half*>(ptr(sUb));
        auto selT=reinterpret_cast<__ubuf__ half*>(ptr(selTUb))+q*512u;
        auto rH=reinterpret_cast<__ubuf__ half*>(ptr(RedH));
        __VEC_SCOPE__ {
            U nh=128; Mask mh=Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> vRaw,lo2,hi2,m0,m1,m2,m3,sv0,sv1,sv2,sv3;
            Reg::UnalignReg ureg;
            #pragma nounroll
            for (U qt4=0;qt4<4;++qt4) {
                Reg::LoadAlign(vRaw,selT+qt4*128u);
                Reg::Interleave(lo2,hi2,vRaw,vRaw);
                Reg::Interleave(m0,m1,lo2,lo2);
                Reg::Interleave(m2,m3,hi2,hi2);
                U base0=(qt4*4u+0u)*1024u;
                Reg::LoadAlign(sv0,sH+base0);     Reg::LoadAlign(sv1,sH+base0+128);
                Reg::LoadAlign(sv2,sH+base0+256); Reg::LoadAlign(sv3,sH+base0+384);
                Reg::Add(sv0,sv0,m0,mh); Reg::Add(sv1,sv1,m0,mh); Reg::Add(sv2,sv2,m0,mh); Reg::Add(sv3,sv3,m0,mh);
                Reg::StoreAlign(sH+base0,sv0,mh);     Reg::StoreAlign(sH+base0+128,sv1,mh);
                Reg::StoreAlign(sH+base0+256,sv2,mh); Reg::StoreAlign(sH+base0+384,sv3,mh);
                Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh);
                Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                Reg::DataCopyUnAlign(rH,sv0,ureg,1); Reg::DataCopyUnAlign(rH,sv1,ureg,1);
                Reg::DataCopyUnAlign(rH,sv2,ureg,1); Reg::DataCopyUnAlign(rH,sv3,ureg,1);
                Reg::LoadAlign(sv0,sH+base0+512); Reg::LoadAlign(sv1,sH+base0+640);
                Reg::LoadAlign(sv2,sH+base0+768); Reg::LoadAlign(sv3,sH+base0+896);
                Reg::Add(sv0,sv0,m0,mh); Reg::Add(sv1,sv1,m0,mh); Reg::Add(sv2,sv2,m0,mh); Reg::Add(sv3,sv3,m0,mh);
                Reg::StoreAlign(sH+base0+512,sv0,mh); Reg::StoreAlign(sH+base0+640,sv1,mh);
                Reg::StoreAlign(sH+base0+768,sv2,mh); Reg::StoreAlign(sH+base0+896,sv3,mh);
                Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh);
                Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                Reg::DataCopyUnAlign(rH,sv0,ureg,1); Reg::DataCopyUnAlign(rH,sv1,ureg,1);
                Reg::DataCopyUnAlign(rH,sv2,ureg,1); Reg::DataCopyUnAlign(rH,sv3,ureg,1);

                U base1=base0+1024u;
                Reg::LoadAlign(sv0,sH+base1);     Reg::LoadAlign(sv1,sH+base1+128);
                Reg::LoadAlign(sv2,sH+base1+256); Reg::LoadAlign(sv3,sH+base1+384);
                Reg::Add(sv0,sv0,m1,mh); Reg::Add(sv1,sv1,m1,mh); Reg::Add(sv2,sv2,m1,mh); Reg::Add(sv3,sv3,m1,mh);
                Reg::StoreAlign(sH+base1,sv0,mh);     Reg::StoreAlign(sH+base1+128,sv1,mh);
                Reg::StoreAlign(sH+base1+256,sv2,mh); Reg::StoreAlign(sH+base1+384,sv3,mh);
                Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh);
                Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                Reg::DataCopyUnAlign(rH,sv0,ureg,1); Reg::DataCopyUnAlign(rH,sv1,ureg,1);
                Reg::DataCopyUnAlign(rH,sv2,ureg,1); Reg::DataCopyUnAlign(rH,sv3,ureg,1);
                Reg::LoadAlign(sv0,sH+base1+512); Reg::LoadAlign(sv1,sH+base1+640);
                Reg::LoadAlign(sv2,sH+base1+768); Reg::LoadAlign(sv3,sH+base1+896);
                Reg::Add(sv0,sv0,m1,mh); Reg::Add(sv1,sv1,m1,mh); Reg::Add(sv2,sv2,m1,mh); Reg::Add(sv3,sv3,m1,mh);
                Reg::StoreAlign(sH+base1+512,sv0,mh); Reg::StoreAlign(sH+base1+640,sv1,mh);
                Reg::StoreAlign(sH+base1+768,sv2,mh); Reg::StoreAlign(sH+base1+896,sv3,mh);
                Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh);
                Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                Reg::DataCopyUnAlign(rH,sv0,ureg,1); Reg::DataCopyUnAlign(rH,sv1,ureg,1);
                Reg::DataCopyUnAlign(rH,sv2,ureg,1); Reg::DataCopyUnAlign(rH,sv3,ureg,1);

                U base2=base0+2048u;
                Reg::LoadAlign(sv0,sH+base2);     Reg::LoadAlign(sv1,sH+base2+128);
                Reg::LoadAlign(sv2,sH+base2+256); Reg::LoadAlign(sv3,sH+base2+384);
                Reg::Add(sv0,sv0,m2,mh); Reg::Add(sv1,sv1,m2,mh); Reg::Add(sv2,sv2,m2,mh); Reg::Add(sv3,sv3,m2,mh);
                Reg::StoreAlign(sH+base2,sv0,mh);     Reg::StoreAlign(sH+base2+128,sv1,mh);
                Reg::StoreAlign(sH+base2+256,sv2,mh); Reg::StoreAlign(sH+base2+384,sv3,mh);
                Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh);
                Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                Reg::DataCopyUnAlign(rH,sv0,ureg,1); Reg::DataCopyUnAlign(rH,sv1,ureg,1);
                Reg::DataCopyUnAlign(rH,sv2,ureg,1); Reg::DataCopyUnAlign(rH,sv3,ureg,1);
                Reg::LoadAlign(sv0,sH+base2+512); Reg::LoadAlign(sv1,sH+base2+640);
                Reg::LoadAlign(sv2,sH+base2+768); Reg::LoadAlign(sv3,sH+base2+896);
                Reg::Add(sv0,sv0,m2,mh); Reg::Add(sv1,sv1,m2,mh); Reg::Add(sv2,sv2,m2,mh); Reg::Add(sv3,sv3,m2,mh);
                Reg::StoreAlign(sH+base2+512,sv0,mh); Reg::StoreAlign(sH+base2+640,sv1,mh);
                Reg::StoreAlign(sH+base2+768,sv2,mh); Reg::StoreAlign(sH+base2+896,sv3,mh);
                Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh);
                Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                Reg::DataCopyUnAlign(rH,sv0,ureg,1); Reg::DataCopyUnAlign(rH,sv1,ureg,1);
                Reg::DataCopyUnAlign(rH,sv2,ureg,1); Reg::DataCopyUnAlign(rH,sv3,ureg,1);

                U base3=base0+3072u;
                Reg::LoadAlign(sv0,sH+base3);     Reg::LoadAlign(sv1,sH+base3+128);
                Reg::LoadAlign(sv2,sH+base3+256); Reg::LoadAlign(sv3,sH+base3+384);
                Reg::Add(sv0,sv0,m3,mh); Reg::Add(sv1,sv1,m3,mh); Reg::Add(sv2,sv2,m3,mh); Reg::Add(sv3,sv3,m3,mh);
                Reg::StoreAlign(sH+base3,sv0,mh);     Reg::StoreAlign(sH+base3+128,sv1,mh);
                Reg::StoreAlign(sH+base3+256,sv2,mh); Reg::StoreAlign(sH+base3+384,sv3,mh);
                Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh);
                Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                Reg::DataCopyUnAlign(rH,sv0,ureg,1); Reg::DataCopyUnAlign(rH,sv1,ureg,1);
                Reg::DataCopyUnAlign(rH,sv2,ureg,1); Reg::DataCopyUnAlign(rH,sv3,ureg,1);
                Reg::LoadAlign(sv0,sH+base3+512); Reg::LoadAlign(sv1,sH+base3+640);
                Reg::LoadAlign(sv2,sH+base3+768); Reg::LoadAlign(sv3,sH+base3+896);
                Reg::Add(sv0,sv0,m3,mh); Reg::Add(sv1,sv1,m3,mh); Reg::Add(sv2,sv2,m3,mh); Reg::Add(sv3,sv3,m3,mh);
                Reg::StoreAlign(sH+base3+512,sv0,mh); Reg::StoreAlign(sH+base3+640,sv1,mh);
                Reg::StoreAlign(sH+base3+768,sv2,mh); Reg::StoreAlign(sH+base3+896,sv3,mh);
                Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh);
                Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                Reg::DataCopyUnAlign(rH,sv0,ureg,1); Reg::DataCopyUnAlign(rH,sv1,ureg,1);
                Reg::DataCopyUnAlign(rH,sv2,ureg,1); Reg::DataCopyUnAlign(rH,sv3,ureg,1);
            }
            Reg::DataCopyUnAlignPost(rH,ureg,0);
        }
        vectorDone();
        Cast(f(dstFOff),h(RedH),RoundMode::CAST_NONE,128); vectorDone();
    }

    template<bool FullValid,bool UseSelT=false>
    __aicore__ __attribute__((always_inline)) void softmaxPreExpAndIssuePush(U q,U sUb,bool maskInUb,U maskUbOff=MaskH,U probsL1Off=Probs) {
        if constexpr (UseSelT)         addMaskSelTAndReduceMax128(q,sUb,maskUbOff,RedF+4096);
        else if constexpr (!FullValid) addMaskAndReduceMax128(q,sUb,maskInUb,maskUbOff,RedF+4096);
        else                           reduceMax128(sUb,RedF+4096);

        auto mOldP=fp(Mall+q*512), lOldP=fp(Lall+q*512), woFP=fp(WoF), msFP=fp(MsF), mtP=fp(RedF+4096);
        __VEC_SCOPE__ {
            U n=64; Mask all=Reg::UpdateMask<float>(n),masked,first;
            F old,mt,mnew,l,al,negMs,sent,z,one;
            Reg::Duplicate(sent,-16000.f,all); Reg::Duplicate(z,0.f,all); Reg::Duplicate(one,1.f,all);
            #pragma nounroll
            for (U p2=0;p2<2;++p2) {
                U o=p2*64;
                Reg::LoadAlign(old,mOldP+o); Reg::LoadAlign(mt,mtP+o); Reg::LoadAlign(l,lOldP+o);
                Reg::Compare<float,CMPMODE::LE>(masked,mt,sent,all);
                Reg::Max(mnew,mt,old,all);
                Reg::Sub(al,old,mnew,all); Reg::Exp(al,al,all);
                Reg::Compare<float,CMPMODE::EQ>(first,l,z,all); Reg::Select(al,z,al,first);
                Reg::Select(al,one,al,masked);
                Reg::Adds(negMs,mnew,Ln8,all); Reg::Neg(negMs,negMs,all);
                Reg::Select(negMs,z,negMs,masked);
                Reg::StoreAlign(mOldP+o,mnew,all); Reg::StoreAlign(woFP+o,al,all); Reg::StoreAlign(msFP+o,negMs,all);
            }
        }
        vectorDone();
        Cast(h(NegMsH),f(MsF),RoundMode::CAST_RINT,128);
        Cast(h(WoHall+q*256),f(WoF),RoundMode::CAST_RINT,128); vectorDone();

        expAndSum128Unroll4<FullValid>(sUb,RedH);
        edge<HardEvent::V_MTE3>();
        for (U k1=0;k1<8;++k1)
            copy_ubuf_to_cbuf(cache(probsL1Off+k1*4096),ptr(sUb+k1*32),0,128,1,7,0);
    }

    __aicore__ __attribute__((always_inline)) void finishUpdateL(U q) {
        vectorDone();
        Cast(f(RedF+4096),h(RedH),RoundMode::CAST_NONE,128); vectorDone();
        auto lOldP=fp(Lall+q*512), woFP=fp(WoF), mtP=fp(RedF+4096);
        __VEC_SCOPE__ {
            U n=64; Mask all=Reg::UpdateMask<float>(n);
            F l,al,lt;
            #pragma nounroll
            for (U p2=0;p2<2;++p2) {
                U o=p2*64;
                Reg::LoadAlign(l,lOldP+o); Reg::LoadAlign(al,woFP+o); Reg::LoadAlign(lt,mtP+o);
                Reg::Muls(lt,lt,8.f,all);
                Reg::Mula(lt,l,al,all);
                Reg::StoreAlign(lOldP+o,lt,all);
            }
        }
        vectorDone();
    }

    template<bool FullValid>
    __aicore__ __attribute__((always_inline)) void softmaxAndPushQ(U q,U sUb,bool maskInUb=false) {
        softmaxPreExpAndIssuePush<FullValid>(q,sUb,maskInUb,MaskH,Probs+q*32768);
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_MTE1>(0);
        finishUpdateL(q);
        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_MTE1>(0);
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
        wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
    }

    // FlashAttention-2 single-FMA OutH update: r+=2 unrolled O_new = PV + alpha * O_old!
    __aicore__ __attribute__((always_inline)) void updateOutStrip16K(U pvUb,U oaUb,__ubuf__ half *alP,U r0) {
        auto pvH=reinterpret_cast<__ubuf__ half*>(ptr(pvUb));
        auto oaH=reinterpret_cast<__ubuf__ half*>(ptr(oaUb));
        __VEC_SCOPE__ {
            U nh=128; Mask mh=Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> p0,p1,p2,p3,o0,o1,o2,o3,al0,al1;
            #pragma nounroll
            for (U r=0;r<32;r+=2) {
                brcH(al0,alP+r0+r); brcH(al1,alP+r0+r+1);
                U ro0=r*256, ro1=ro0+256;
                Reg::LoadAlign(o0,oaH+ro0);     Reg::LoadAlign(p0,pvH+ro0);
                Reg::LoadAlign(o1,oaH+ro0+128); Reg::LoadAlign(p1,pvH+ro0+128);
                Reg::LoadAlign(o2,oaH+ro1);     Reg::LoadAlign(p2,pvH+ro1);
                Reg::LoadAlign(o3,oaH+ro1+128); Reg::LoadAlign(p3,pvH+ro1+128);
                Reg::Mula(p0,o0,al0,mh); Reg::Mula(p1,o1,al0,mh);
                Reg::Mula(p2,o2,al1,mh); Reg::Mula(p3,o3,al1,mh);
                Reg::StoreAlign(oaH+ro0,p0,mh);     Reg::StoreAlign(oaH+ro0+128,p1,mh);
                Reg::StoreAlign(oaH+ro1,p2,mh);     Reg::StoreAlign(oaH+ro1+128,p3,mh);
            }
        }
    }

    // Zero-Stall 4-Buffer Ping-Pong OutH update: st=0->64K, st=1->80K, st=2->0K (dead PV0!), st=3->16K (dead PV1!).
    // Eliminates MTE3_MTE1 stalls between st=0->2 and st=1->3 so MTE1 || V || MTE3 run 100% concurrently!
    __aicore__ __attribute__((always_inline)) void updateOutPingPong(U q,bool qFirst) {
        auto alP=reinterpret_cast<__ubuf__ half*>(ptr(WoHall+q*256));
        U outBase=OutH+q*65536;
        if (qFirst) {
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_cbuf(cache(outBase),ptr(0),0,2,1024,0,0);
            edge<HardEvent::MTE3_V>(); edge<HardEvent::MTE3_MTE1>(); edge<HardEvent::MTE3_MTE2>();
        } else {
            edge<HardEvent::V_MTE1>();
            copy_cbuf_to_ubuf(ptr(OutPing0),cache(outBase+0),0,1,512,0,0);
            SetFlag<HardEvent::MTE1_V>(0);
            copy_cbuf_to_ubuf(ptr(OutPing1),cache(outBase+16384),0,1,512,0,0);
            SetFlag<HardEvent::MTE1_V>(1);
            // st=0: PV[0..16K) + Out[64K..80K) -> push 64K..80K; immediately pull st=2 into dead UB[0..16K)!
            WaitFlag<HardEvent::MTE1_V>(0);
            updateOutStrip16K(0,OutPing0,alP,0);
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
            copy_ubuf_to_cbuf(cache(outBase+0),ptr(OutPing0),0,1,512,0,0);
            SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
            copy_cbuf_to_ubuf(ptr(0),cache(outBase+32768),0,1,512,0,0);
            SetFlag<HardEvent::MTE1_V>(0);
            // st=1: PV[16K..32K) + Out[80K..96K) -> push 80K..96K; immediately pull st=3 into dead UB[16K..32K)!
            WaitFlag<HardEvent::MTE1_V>(1);
            updateOutStrip16K(16384,OutPing1,alP,32);
            SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
            copy_ubuf_to_cbuf(cache(outBase+16384),ptr(OutPing1),0,1,512,0,0);
            SetFlag<HardEvent::V_MTE1>(1); WaitFlag<HardEvent::V_MTE1>(1);
            copy_cbuf_to_ubuf(ptr(16384),cache(outBase+49152),0,1,512,0,0);
            SetFlag<HardEvent::MTE1_V>(1);
            // st=2: PV[32K..48K) + Out[0..16K) -> push 0..16K
            WaitFlag<HardEvent::MTE1_V>(0);
            updateOutStrip16K(32768,0,alP,64);
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
            copy_ubuf_to_cbuf(cache(outBase+32768),ptr(0),0,1,512,0,0);
            // st=3: PV[48K..64K) + Out[16K..32K) -> push 16K..32K
            WaitFlag<HardEvent::MTE1_V>(1);
            updateOutStrip16K(49152,16384,alP,96);
            SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
            copy_ubuf_to_cbuf(cache(outBase+49152),ptr(16384),0,1,512,0,0);
            edge<HardEvent::MTE3_V>();
            edge<HardEvent::MTE3_MTE1>();
            edge<HardEvent::MTE3_MTE2>();
        }
    }

    // Unified Overlapped M_Q=128 FlashAttention:
    // MaskMode: 0 = fullValid, 1 = dense mask (hidden behind Mmad QK0), 2 = sparse mask (hidden behind Mmad QK0, q0 direct to MaskH).
    // Fast path nAct==4 (q=0,1,2,3): 4-way Ping-Pong MTE3_S(0/1) + MTE3_MTE1(0/1) hides ALL 4 pushNz128 bursts!
    template<U MaskMode>
    __aicore__ __attribute__((always_inline)) void attend128(U kL1,U vL1,U pos,U rows,U key,U blocks,U qActMask,U &qInitMask) {
        constexpr bool fullValid=(MaskMode==0);
        auto ca=a.ReinterpretCast<half>(); auto cb=b.ReinterpretCast<half>(); auto cc=c.ReinterpretCast<half>();
        LoadData2DParams pbK{}; pbK.srcStride=1; pbK.repeatTimes=128;
        LoadData2DParams paQ{}; paQ.srcStride=1; paQ.repeatTimes=128;
        MmadParams mmQK{}; mmQK.m=128; mmQK.k=256; mmQK.n=128; mmQK.cmatrixInitVal=true;
        LoadData2DParams paP{}; paP.srcStride=8; paP.repeatTimes=8;
        LoadData3DParamsV2Pro pbV{};
        pbV.channelSize=256u; pbV.extConfig=(128ULL<<16)|256ULL; pbV.fMatrixCtrl=true;
        MmadParams mmPV{}; mmPV.m=128; mmPV.k=128; mmPV.n=256; mmPV.cmatrixInitVal=true;

        if (qActMask==15u) {
            // FAST PATH: all 4 Q-blocks active (98% Dense, ~65% Sparse) — full Ping-Pong MTE3_S(0/1) overlap!
            edge<HardEvent::MTE1_MTE3>();
            edge<HardEvent::V_MTE1>();
            LoadData(cb,l1.ReinterpretCast<half>()[kL1/2],pbK);
            LoadData(ca,l1.ReinterpretCast<half>()[0],paQ);
            edge<HardEvent::MTE1_M>();
            Mmad(cc,ca,cb,mmQK);
            SetFlag<HardEvent::M_FIX>(1);
            if constexpr (MaskMode==1) buildDenseMask(pos,rows,key);
            if constexpr (MaskMode==2) buildSparse128MaskBody(pos,rows,key,blocks,15u,0u);

            // q=0 (sUb=0, ev=0)
            WaitFlag<HardEvent::M_FIX>(1);
            FixL0cToUb_M128_Body<128>(0);
            LoadData(ca,l1.ReinterpretCast<half>()[32768u],paQ);
            edge<HardEvent::MTE1_M>();
            Mmad(cc,ca,cb,mmQK);
            SetFlag<HardEvent::M_FIX>(1);
            softmaxPreExpAndIssuePush<fullValid>(0,0,false,MaskH,Probs+0u);
            set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
            SetFlag<HardEvent::MTE3_MTE1>(0);
            finishUpdateL(0);

            // q=1 (sUb=32K, ev=1)
            WaitFlag<HardEvent::M_FIX>(1);
            FixL0cToUb_M128_Body<128>(32768u);
            LoadData(ca,l1.ReinterpretCast<half>()[65536u],paQ);
            edge<HardEvent::MTE1_M>();
            Mmad(cc,ca,cb,mmQK);
            SetFlag<HardEvent::M_FIX>(1);
            softmaxPreExpAndIssuePush<fullValid>(1,32768u,false,MaskH,Probs+32768u);
            set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
            finishUpdateL(1);

            // q=2 (sUb=0, ev=0): drain MTE3(q=0) via PIPE_MTE3->PIPE_FIX(0)
            wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
            WaitFlag<HardEvent::M_FIX>(1);
            FixL0cToUb_M128_Body<128>(0);
            LoadData(ca,l1.ReinterpretCast<half>()[98304u],paQ);
            edge<HardEvent::MTE1_M>();
            Mmad(cc,ca,cb,mmQK);
            SetFlag<HardEvent::M_FIX>(1);
            softmaxPreExpAndIssuePush<fullValid>(2,0,false,MaskH,Probs+65536u);
            set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
            finishUpdateL(2);

            // q=3 (sUb=32K, ev=1): drain MTE3(q=1) via PIPE_MTE3->PIPE_FIX(1)
            wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
            WaitFlag<HardEvent::M_FIX>(1);
            FixL0cToUb_M128_Body<128>(32768u);

            // OVERLAP Phase1->Phase2 + 2-Slot L0A (ca[0]/ca[16K]) + 2-Slot L0C (cc[0]/cc[32K]) PV Ping-Pong!
            LoadData(cb,l1.ReinterpretCast<half>()[vL1/2],pbV);
            WaitFlag<HardEvent::MTE3_MTE1>(0);
            for (U m1=0;m1<8;++m1)
                LoadData(ca[m1*2048],l1.ReinterpretCast<half>()[Probs/2+m1*256],paP);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[0],ca[0],cb,mmPV);
            SetFlag<HardEvent::M_FIX>(0);

            softmaxPreExpAndIssuePush<fullValid>(3,32768u,false,MaskH,Probs+98304u);
            set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
            SetFlag<HardEvent::MTE3_MTE1>(1);
            finishUpdateL(3);

            // Drain remaining MTE3(q=2,3) behind Mmad(PV, 0), launch PV(1) back-to-back into ca[16K]->cc[32K]!
            wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
            wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
            WaitFlag<HardEvent::MTE3_MTE1>(1);

            for (U m1=0;m1<8;++m1)
                LoadData(ca[16384u+m1*2048],l1.ReinterpretCast<half>()[(Probs+32768u)/2+m1*256],paP);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[32768u],ca[16384u],cb,mmPV);
            SetFlag<HardEvent::M_FIX>(1);

            // q=0 (cc[0]) -> launch PV(2) into ca[0]->cc[0]
            WaitFlag<HardEvent::M_FIX>(0);
            FixL0cToUb_M128_Slot<256>(0,0u);
            for (U m1=0;m1<8;++m1)
                LoadData(ca[m1*2048],l1.ReinterpretCast<half>()[(Probs+65536u)/2+m1*256],paP);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[0],ca[0],cb,mmPV);
            SetFlag<HardEvent::M_FIX>(0);
            { bool qf=((qInitMask>>0u)&1u)==0; qInitMask |= 1u; updateOutPingPong(0u,qf); }
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID0); wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);

            // q=1 (cc[32K]) -> launch PV(3) into ca[16K]->cc[32K]
            WaitFlag<HardEvent::M_FIX>(1);
            FixL0cToUb_M128_Slot<256>(0,32768u);
            for (U m1=0;m1<8;++m1)
                LoadData(ca[16384u+m1*2048],l1.ReinterpretCast<half>()[(Probs+98304u)/2+m1*256],paP);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[32768u],ca[16384u],cb,mmPV);
            SetFlag<HardEvent::M_FIX>(1);
            { bool qf=((qInitMask>>1u)&1u)==0; qInitMask |= 2u; updateOutPingPong(1u,qf); }
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID0); wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);

            // q=2 (cc[0])
            WaitFlag<HardEvent::M_FIX>(0);
            FixL0cToUb_M128_Slot<256>(0,0u);
            { bool qf=((qInitMask>>2u)&1u)==0; qInitMask |= 4u; updateOutPingPong(2u,qf); }
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID0); wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);

            // q=3 (cc[32K])
            WaitFlag<HardEvent::M_FIX>(1);
            FixL0cToUb_M128_Slot<256>(0,32768u);
            { bool qf=((qInitMask>>3u)&1u)==0; qInitMask |= 8u; updateOutPingPong(3u,qf); }
            return;
        }

        // General path (1..3 active Q-blocks): mask build hidden behind Mmad(QK, q0) + WholeReduceMax/Sum<half>
        U qPack=0, nAct=0;
        for (U q=0;q<4;++q) if ((qActMask>>q)&1u) { qPack |= (q<<(nAct*4u)); ++nAct; }
        if (!nAct) return;
        U q0=qPack&3u;

        edge<HardEvent::MTE1_MTE3>();
        edge<HardEvent::V_MTE1>();
        LoadData(cb,l1.ReinterpretCast<half>()[kL1/2],pbK);
        LoadData(ca,l1.ReinterpretCast<half>()[q0*32768u],paQ);
        edge<HardEvent::MTE1_M>();
        Mmad(cc,ca,cb,mmQK);
        SetFlag<HardEvent::M_FIX>(1);
        if constexpr (MaskMode==1) buildDenseMask(pos,rows,key);
        if constexpr (MaskMode==2) buildSparse128MaskBody(pos,rows,key,blocks,qActMask,q0);

        for (U i=0;i+1<nAct;++i) {
            U qCur=(qPack>>(i*4u))&3u, qNxt=(qPack>>((i+1u)*4u))&3u;
            U sUb=(i&1u)*32768u;
            WaitFlag<HardEvent::M_FIX>(1);
            FixL0cToUb_M128_Body<128>(sUb);
            LoadData(ca,l1.ReinterpretCast<half>()[qNxt*32768u],paQ);
            edge<HardEvent::MTE1_M>();
            Mmad(cc,ca,cb,mmQK);
            SetFlag<HardEvent::M_FIX>(1);
            softmaxAndPushQ<fullValid>(qCur,sUb,(MaskMode==2 && i==0));
        }
        {
            U qLast=(qPack>>((nAct-1u)*4u))&3u;
            U lastUb=((nAct-1u)&1u)*32768u;
            WaitFlag<HardEvent::M_FIX>(1);
            FixL0cToUb_M128_Body<128>(lastUb);
            softmaxAndPushQ<fullValid>(qLast,lastUb,(MaskMode==2 && nAct==1u));
        }

        edge<HardEvent::V_MTE1>();
        LoadData(cb,l1.ReinterpretCast<half>()[vL1/2],pbV);
        for (U m1=0;m1<8;++m1)
            LoadData(ca[m1*2048],l1.ReinterpretCast<half>()[(Probs+q0*32768u)/2+m1*256],paP);
        edge<HardEvent::MTE1_M>();
        Mmad(cc,ca,cb,mmPV);
        SetFlag<HardEvent::M_FIX>(1);
        for (U i=0;i+1<nAct;++i) {
            U qCur=(qPack>>(i*4u))&3u, qNxt=(qPack>>((i+1u)*4u))&3u;
            WaitFlag<HardEvent::M_FIX>(1);
            FixL0cToUb_M128_Body<256>(0);
            for (U m1=0;m1<8;++m1)
                LoadData(ca[m1*2048],l1.ReinterpretCast<half>()[(Probs+qNxt*32768u)/2+m1*256],paP);
            edge<HardEvent::MTE1_M>();
            Mmad(cc,ca,cb,mmPV);
            SetFlag<HardEvent::M_FIX>(1);
            bool qFirst=((qInitMask>>qCur)&1u)==0;
            qInitMask |= (1u<<qCur);
            updateOutPingPong(qCur,qFirst);
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID0); wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
        }
        WaitFlag<HardEvent::M_FIX>(1);
        FixL0cToUb_M128_Body<256>(0);
        {
            U qLast=(qPack>>((nAct-1u)*4u))&3u;
            bool qFirst=((qInitMask>>qLast)&1u)==0;
            qInitMask |= (1u<<qLast);
            updateOutPingPong(qLast,qFirst);
        }
    }

    template<U H>
    __aicore__ __attribute__((always_inline)) void gateHalfFast(U hq,__ubuf__ half *invAllH,__ubuf__ half *rH) {
        half loH=static_cast<half>(-40.f), hiH=static_cast<half>(40.f), oneH=static_cast<half>(1.f);
        auto gH=reinterpret_cast<__ubuf__ half*>(ptr(T+H*16384u));
        auto oH=reinterpret_cast<__ubuf__ half*>(ptr(H*16384u));
        auto dstH=reinterpret_cast<__ubuf__ half*>(ptr(32*KiB+H*16384u));
        auto facF=fp(Factor);
        __VEC_SCOPE__ {
            U nh=128, nf=64; Mask mh=Reg::UpdateMask<half>(nh), mf=Reg::UpdateMask<float>(nf);
            Reg::RegTensor<half> g0,g1,o0,o1,t0,t1,a0,a1,vOne,vInv,lo2,hi2;
            F mF,fOld;
            Reg::UnalignReg ureg;
            auto rWr=rH+H*32u;
            Reg::Duplicate(vOne,oneH,mh);
            #pragma nounroll
            for (U r=0;r<32u;++r) {
                brcH(vInv,invAllH+(r+H*32u)*8u+hq);
                U ro=r*256u;
                Reg::LoadAlign(g0,gH+ro);     Reg::LoadAlign(g1,gH+ro+128u);
                Reg::LoadAlign(o0,oH+ro);     Reg::LoadAlign(o1,oH+ro+128u);
                Reg::Mul(o0,o0,vInv,mh);      Reg::Mul(o1,o1,vInv,mh);
                Reg::Maxs(t0,g0,loH,mh);      Reg::Maxs(t1,g1,loH,mh);
                Reg::Mins(t0,t0,hiH,mh);      Reg::Mins(t1,t1,hiH,mh);
                Reg::Neg(t0,t0,mh);           Reg::Neg(t1,t1,mh);
                Reg::Exp(t0,t0,mh);           Reg::Exp(t1,t1,mh);
                Reg::Add(t0,t0,vOne,mh);      Reg::Add(t1,t1,vOne,mh);
                Reg::Div(o0,o0,t0,mh);        Reg::Div(o1,o1,t1,mh);
                Reg::StoreAlign(dstH+ro,o0,mh); Reg::StoreAlign(dstH+ro+128u,o1,mh);
                Reg::Abs(a0,o0,mh);           Reg::Abs(a1,o1,mh);
                Reg::Max(a0,a0,a1,mh);
                Reg::ReduceMax(a0,a0,mh);     Reg::DataCopyUnAlign(rWr,a0,ureg,1);
            }
            Reg::DataCopyUnAlignPost(rWr,ureg,0);
            if constexpr (H==1u) {
                mem_bar(VST_VLD);
                Reg::LoadAlign(a0,rH);
                Reg::Interleave(lo2,hi2,a0,a0);
                Reg::Cast<float,half,CastEven>(mF,lo2,mh);
                Reg::LoadAlign(fOld,facF);
                Reg::Max(fOld,fOld,mF,mf);
                Reg::StoreAlign(facF,fOld,mf);
            }
        }
        vectorDone();
    }
    template<U H> __aicore__ inline void gateReadFast(U first,U m,U hq) {
        copy_gm_to_ubuf(ptr(T+H*16384u),plane(2u*(first+hq)+1u,m+H*32u),0,1,512,0,0);
        SetFlag<HardEvent::MTE2_V>(H);
        for (U q=0;q<2u;++q)
            copy_cbuf_to_ubuf(ptr(H*16384u+q*8192u),cache(OutH+(2u*H+q)*65536u+hq*512u),0,16,16,112,0);
        SetFlag<HardEvent::MTE1_V>(H);
    }
    template<U H,bool HasNext>
    __aicore__ inline void gateStepFast(U first,U m,U hq,__ubuf__ half *inv,__ubuf__ half *r) {
        WaitFlag<HardEvent::MTE2_V>(H);
        WaitFlag<HardEvent::MTE1_V>(H);
        WaitFlag<HardEvent::MTE3_V>(H);
        gateHalfFast<H>(hq,inv,r);
        edge<HardEvent::V_MTE3>();
        copy_ubuf_to_gm(ws+PanelGatedH+(first+hq)*32768u+H*16384u,ptr(32*KiB+H*16384u),0,1,512,0,0);
        SetFlag<HardEvent::MTE3_V>(H);
        if constexpr (HasNext) {
            edge<HardEvent::V_MTE2>();
            edge<HardEvent::V_MTE1>();
            gateReadFast<H>(first,m,hq+1u);
        }
    }
    __aicore__ __attribute__((noinline)) void fastGate8(U first,U m,U rows) {
        (void)rows;
        edge<HardEvent::V_MTE1>();
        edge<HardEvent::V_MTE2>();
        gateReadFast<0>(first,m,0u);
        gateReadFast<1>(first,m,0u);
        {
            auto lSrc=fp(Lall), invF=fp(WoF);
            __VEC_SCOPE__ {
                U n=64; Mask all=Reg::UpdateMask<float>(n);
                F lv,eight,inv;
                Reg::Duplicate(eight,8.f,all);
                #pragma nounroll
                for (U o=0;o<512u;o+=64u) {
                    Reg::LoadAlign(lv,lSrc+o);
                    Reg::Maxs(lv,lv,1.e-12f,all);
                    Reg::Div(inv,eight,lv,all);
                    Reg::StoreAlign(invF+o,inv,all);
                }
            }
        }
        vectorDone();
        Cast(h(Bits+2048),f(WoF),RoundMode::CAST_RINT,512); vectorDone();
        auto invAllH=reinterpret_cast<__ubuf__ half*>(ptr(Bits+2048));
        auto rH=reinterpret_cast<__ubuf__ half*>(ptr(Bits));
        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_V>(1);
        #pragma nounroll
        for (U hq=0;hq<7u;++hq) {
            gateStepFast<0,true>(first,m,hq,invAllH,rH);
            gateStepFast<1,true>(first,m,hq,invAllH,rH);
        }
        gateStepFast<0,false>(first,m,7u,invAllH,rH);
        gateStepFast<1,false>(first,m,7u,invAllH,rH);
        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
        edge<HardEvent::MTE3_MTE2>();
    }

    __aicore__ __attribute__((always_inline)) void gateHeadVec(U hq,U rows,__ubuf__ half *invAllH,__ubuf__ half *rH) {
        half loH=static_cast<half>(-40.f), hiH=static_cast<half>(40.f), oneH=static_cast<half>(1.f);
        auto gH=reinterpret_cast<__ubuf__ half*>(ptr(T));
        auto oH=reinterpret_cast<__ubuf__ half*>(ptr(0));
        auto dstH=reinterpret_cast<__ubuf__ half*>(ptr(32*KiB));
        auto facF=fp(Factor);
        __VEC_SCOPE__ {
            U nh=128, nf=64; Mask mh=Reg::UpdateMask<half>(nh), mf=Reg::UpdateMask<float>(nf);
            Reg::RegTensor<half> g0,g1,o0,o1,t0,t1,a0,a1,vOne,vInv,lo2,hi2;
            F mF,fOld;
            Reg::UnalignReg ureg;
            auto rWr=rH;
            Reg::Duplicate(vOne,oneH,mh);
            #pragma nounroll
            for (U r=0;r<64;++r) {
                brcH(vInv,invAllH+r*8u+hq);
                U ro=r*256u;
                Reg::LoadAlign(g0,gH+ro);     Reg::LoadAlign(g1,gH+ro+128);
                Reg::LoadAlign(o0,oH+ro);     Reg::LoadAlign(o1,oH+ro+128);
                Reg::Mul(o0,o0,vInv,mh);      Reg::Mul(o1,o1,vInv,mh);
                Reg::Maxs(t0,g0,loH,mh);      Reg::Maxs(t1,g1,loH,mh);
                Reg::Mins(t0,t0,hiH,mh);      Reg::Mins(t1,t1,hiH,mh);
                Reg::Neg(t0,t0,mh);           Reg::Neg(t1,t1,mh);
                Reg::Exp(t0,t0,mh);           Reg::Exp(t1,t1,mh);
                Reg::Add(t0,t0,vOne,mh);      Reg::Add(t1,t1,vOne,mh);
                Reg::Div(o0,o0,t0,mh);        Reg::Div(o1,o1,t1,mh);
                Reg::StoreAlign(dstH+ro,o0,mh); Reg::StoreAlign(dstH+ro+128,o1,mh);
                Reg::Abs(a0,o0,mh);           Reg::Abs(a1,o1,mh);
                Reg::Max(a0,a0,a1,mh);
                Reg::ReduceMax(a0,a0,mh);     Reg::DataCopyUnAlign(rWr,a0,ureg,1);
            }
            Reg::DataCopyUnAlignPost(rWr,ureg,0);
            mem_bar(VST_VLD);
            Reg::LoadAlign(a0,rH);
            Reg::Interleave(lo2,hi2,a0,a0);
            Reg::Cast<float,half,CastEven>(mF,lo2,mh);
            Reg::LoadAlign(fOld,facF);
            Reg::Max(fOld,fOld,mF,mf);
            Reg::StoreAlign(facF,fOld,mf);
        }
        vectorDone();
        if (rows<64) fill(32*KiB+rows*512,0,(64-rows)*128);
    }

    // Fused 128-wide .f16 Gate + FlashAttention-2 8.0/L_acc + inline VCMAX.f16 (ZERO redH store / wholeReduceMaxH!)
    // For skipInject==1 (m6_e2e), pipelines MTE3(PanelGatedH, hq) || MTE2(T, hq+1) || MTE1(OutH, hq+1)!
    __aicore__ __attribute__((noinline)) void gate8(U first,U m,U rows) {
        {
            auto lSrc=fp(Lall), invF=fp(0);
            __VEC_SCOPE__ {
                U n=64; Mask all=Reg::UpdateMask<float>(n);
                F lv,eight,inv;
                Reg::Duplicate(eight,8.f,all);
                #pragma nounroll
                for (U o=0;o<512;o+=64) {
                    Reg::LoadAlign(lv,lSrc+o);
                    Reg::Maxs(lv,lv,1.e-12f,all);
                    Reg::Div(inv,eight,lv,all);
                    Reg::StoreAlign(invF+o,inv,all);
                }
            }
        }
        vectorDone();
        Cast(h(Bits+2048),f(0),RoundMode::CAST_RINT,512); vectorDone();
        auto invAllH=reinterpret_cast<__ubuf__ half*>(ptr(Bits+2048));
        auto rH=reinterpret_cast<__ubuf__ half*>(ptr(Bits));

        if (skipInject) {
            if (rows<64) fill(T,0,8192);
            edge<HardEvent::V_MTE2>();
            copy_gm_to_ubuf(ptr(T),plane(2*first+1,m),0,rows,16,0,0);
            SetFlag<HardEvent::MTE2_V>(0);
            edge<HardEvent::V_MTE1>();
            for (U q=0;q<4;++q)
                copy_cbuf_to_ubuf(ptr(q*8192u),cache(OutH+q*65536u),0,16,16,112,0);
            SetFlag<HardEvent::MTE1_V>(0);
            for (U hq=0;hq<7;++hq) {
                U head=first+hq;
                WaitFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE1_V>(0);
                gateHeadVec(hq,rows,invAllH,rH);
                edge<HardEvent::V_MTE3>();
                copy_ubuf_to_gm(ws+PanelGatedH+head*32768,ptr(32*KiB),0,1,1024,0,0);
                edge<HardEvent::V_MTE2>();
                copy_gm_to_ubuf(ptr(T),plane(2*(head+1u)+1u,m),0,rows,16,0,0);
                SetFlag<HardEvent::MTE2_V>(0);
                edge<HardEvent::V_MTE1>();
                for (U q=0;q<4;++q)
                    copy_cbuf_to_ubuf(ptr(q*8192u),cache(OutH+q*65536u+(hq+1u)*512u),0,16,16,112,0);
                SetFlag<HardEvent::MTE1_V>(0);
                edge<HardEvent::MTE3_V>();
            }
            WaitFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE1_V>(0);
            gateHeadVec(7u,rows,invAllH,rH);
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(ws+PanelGatedH+(first+7u)*32768,ptr(32*KiB),0,1,1024,0,0);
            edge<HardEvent::MTE3_V>();
            edge<HardEvent::MTE3_MTE2>();
            return;
        }

        // Standard path (skipInject==0, standalone M5 test): writes both PanelGatedH FP16 and work+Gated FP32
        for (U hq=0;hq<8;++hq) {
            U head=first+hq;
            if (rows<64) fill(T,0,8192);
            read(T,plane(2*head+1,m),512,rows);
            edge<HardEvent::V_MTE1>();
            for (U q=0;q<4;++q)
                copy_cbuf_to_ubuf(ptr(q*8192u),cache(OutH+q*65536u+hq*512u),0,16,16,112,0);
            edge<HardEvent::MTE1_V>();
            gateHeadVec(hq,rows,invAllH,rH);
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(ws+PanelGatedH+head*32768,ptr(32*KiB),0,1,1024,0,0);
            U r0=rows<32 ? rows : 32;
            Cast(f(0),h(32*KiB),RoundMode::CAST_NONE,8192); vectorDone();
            verify(0,8192);
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_gm(gated(head,m),ptr(0),0,r0,32,0,0);
            if (rows>32) {
                Cast(f(T),h(48*KiB),RoundMode::CAST_NONE,8192); vectorDone();
                verify(T,8192);
                edge<HardEvent::V_MTE3>();
                copy_ubuf_to_gm(gated(head,m+32),ptr(T),0,rows-32,32,0,0);
            }
            edge<HardEvent::MTE3_V>(); edge<HardEvent::MTE3_MTE2>();
        }
    }

    __aicore__ inline void verifyLall(U rows) {
        U activeLanes=rows*8;
        auto den=fp(Lall);
        for (U o=0;o<512;o+=64) {
            U v=activeLanes>o ? (activeLanes-o<64 ? activeLanes-o : 64) : 0;
            if (v==0) {
                fill(Lall+o*4,1.f,64);
            } else if (v<64) {
                __VEC_SCOPE__ {
                    U n=64,act=v; Mask all=Reg::UpdateMask<float>(n),mAct=Reg::UpdateMask<float>(act);
                    F l,one; Reg::LoadAlign(l,den+o); Reg::Duplicate(one,1.f,all);
                    Reg::Select(l,l,one,mAct); Reg::StoreAlign(den+o,l,all);
                }
                vectorDone();
            }
        }
        verify(Lall,512,0.5f,65504.f);
    }
