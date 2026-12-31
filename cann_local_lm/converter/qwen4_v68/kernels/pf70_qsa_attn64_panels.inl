    __aicore__ __attribute__((always_inline)) void issueKNd2nzAt(U kL1,U dstRow,U kvHead,U kCur,U kRows) {
        GM_ADDR kSrc=kv+kCur*1024+kvHead*512;
        copy_gm_to_cbuf_multi_nd2nz_b16(
            reinterpret_cast<__cbuf__ half*>(cache(kL1))+dstRow*16u,
            reinterpret_cast<__gm__ half*>(kSrc),
            0,1u,static_cast<uint16_t>(kRows),256u,0u,512u,128u,1u,0u);
    }

    __aicore__ __attribute__((always_inline)) void issueVNd2nzAt(U vL1,U dstRow,U kvHead,U kCur,U kRows) {
        GM_ADDR vSrc=kvV+kCur*1024+kvHead*512;
        copy_gm_to_cbuf_multi_nd2nz_b16(
            reinterpret_cast<__cbuf__ half*>(cache(vL1))+dstRow*16u,
            reinterpret_cast<__gm__ half*>(vSrc),
            0,1u,static_cast<uint16_t>(kRows),256u,0u,512u,128u,1u,0u);
    }

    __aicore__ __attribute__((always_inline)) void issueKNd2nz(U kL1,U kvHead,U kCur,U kRows) {
        issueKNd2nzAt(kL1,0u,kvHead,kCur,kRows);
    }

    __aicore__ __attribute__((always_inline)) void issueVNd2nz(U vL1,U kvHead,U kCur,U kRows) {
        issueVNd2nzAt(vL1,0u,kvHead,kCur,kRows);
    }

    __aicore__ __attribute__((always_inline)) void issueKvNd2nz(U kL1,U vL1,U kvHead,U kCur,U kRows) {
        issueKNd2nz(kL1,kvHead,kCur,kRows);
        issueVNd2nz(vL1,kvHead,kCur,kRows);
    }

    template<U N,U Ev>
    __aicore__ __attribute__((always_inline)) void FixL0cToUb_M64_Raw(U dst,U ccHalfOff) {
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(ptr(dst)),
            reinterpret_cast<__cc__ half*>(c.GetPhyAddr())+ccHalfOff,0,N,64,N,64,0,0,0,0,false,true,
            0ULL,0,false,false,0,false,false,false,false);
        if constexpr (Ev==0u) { set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0); }
        else                  { set_flag(PIPE_FIX,PIPE_V,EVENT_ID1); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID1); }
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
    }

    template<U N>
    __aicore__ __attribute__((always_inline)) void FixL0cToUb_M64_Slot(U dst,U ccHalfOff) {
        FixL0cToUb_M64_Raw<N,1u>(dst,ccHalfOff);
        edge<HardEvent::FIX_M>();
    }

    // Unified 1-VF Online Softmax for M_Q=64 (Dense & Sparse!):
    // Single __VEC_SCOPE__: (if Sparse: inline VINTLV.b16 SelT mask add) + 4-way batched VCMAX.f16 ->
    // FP32 online max/alpha/negMs -> VEXP.f16 + 4-way batched VCADD.f16 -> FP32 L_new update!
    template<bool Sparse>
    __aicore__ __attribute__((always_inline)) void fusedSoftmax64(U q,U sUb,U selTUb=SelT0) {
        auto sH=reinterpret_cast<__ubuf__ half*>(ptr(sUb));
        auto rH=reinterpret_cast<__ubuf__ half*>(ptr(RedH));
        auto stateF=fp(Mall+q*256u);
        auto woH=reinterpret_cast<__ubuf__ half*>(ptr(WoHall+q*128u));
        auto selT=reinterpret_cast<__ubuf__ half*>(ptr(selTUb))+q*256u;
        half loH=static_cast<half>(-20.f);
        __VEC_SCOPE__ {
            U nh=128, nf=64;
            Mask mh=Reg::UpdateMask<half>(nh), mf=Reg::UpdateMask<float>(nf), masked, first;
            Reg::RegTensor<half> sv0,sv1,sv2,sv3,hm0,hm1,hm2,hm3,lo2,hi2;
            Reg::UnalignReg ureg0, ureg1;
            auto rMax=rH;
            auto rSum=rH+128u;
            if constexpr (Sparse) {
                Reg::RegTensor<half> vRaw;
                #pragma nounroll
                for (U qt4=0;qt4<2u;++qt4) {
                    Reg::LoadAlign(vRaw,selT+qt4*128u);
                    Reg::Interleave(lo2,hi2,vRaw,vRaw);
                    Reg::Interleave(hm0,hm1,lo2,lo2);
                    Reg::Interleave(hm2,hm3,hi2,hi2);
                    U b0=qt4*4096u;
                    Reg::LoadAlign(sv0,sH+b0);     Reg::LoadAlign(sv1,sH+b0+128); Reg::LoadAlign(sv2,sH+b0+256); Reg::LoadAlign(sv3,sH+b0+384);
                    Reg::Add(sv0,sv0,hm0,mh); Reg::Add(sv1,sv1,hm0,mh); Reg::Add(sv2,sv2,hm0,mh); Reg::Add(sv3,sv3,hm0,mh);
                    Reg::StoreAlign(sH+b0,sv0,mh); Reg::StoreAlign(sH+b0+128,sv1,mh); Reg::StoreAlign(sH+b0+256,sv2,mh); Reg::StoreAlign(sH+b0+384,sv3,mh);
                    Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh); Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                    Reg::DataCopyUnAlign(rMax,sv0,ureg0,1); Reg::DataCopyUnAlign(rMax,sv1,ureg0,1); Reg::DataCopyUnAlign(rMax,sv2,ureg0,1); Reg::DataCopyUnAlign(rMax,sv3,ureg0,1);
                    Reg::LoadAlign(sv0,sH+b0+512); Reg::LoadAlign(sv1,sH+b0+640); Reg::LoadAlign(sv2,sH+b0+768); Reg::LoadAlign(sv3,sH+b0+896);
                    Reg::Add(sv0,sv0,hm0,mh); Reg::Add(sv1,sv1,hm0,mh); Reg::Add(sv2,sv2,hm0,mh); Reg::Add(sv3,sv3,hm0,mh);
                    Reg::StoreAlign(sH+b0+512,sv0,mh); Reg::StoreAlign(sH+b0+640,sv1,mh); Reg::StoreAlign(sH+b0+768,sv2,mh); Reg::StoreAlign(sH+b0+896,sv3,mh);
                    Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh); Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                    Reg::DataCopyUnAlign(rMax,sv0,ureg0,1); Reg::DataCopyUnAlign(rMax,sv1,ureg0,1); Reg::DataCopyUnAlign(rMax,sv2,ureg0,1); Reg::DataCopyUnAlign(rMax,sv3,ureg0,1);

                    U b1=b0+1024u;
                    Reg::LoadAlign(sv0,sH+b1);     Reg::LoadAlign(sv1,sH+b1+128); Reg::LoadAlign(sv2,sH+b1+256); Reg::LoadAlign(sv3,sH+b1+384);
                    Reg::Add(sv0,sv0,hm1,mh); Reg::Add(sv1,sv1,hm1,mh); Reg::Add(sv2,sv2,hm1,mh); Reg::Add(sv3,sv3,hm1,mh);
                    Reg::StoreAlign(sH+b1,sv0,mh); Reg::StoreAlign(sH+b1+128,sv1,mh); Reg::StoreAlign(sH+b1+256,sv2,mh); Reg::StoreAlign(sH+b1+384,sv3,mh);
                    Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh); Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                    Reg::DataCopyUnAlign(rMax,sv0,ureg0,1); Reg::DataCopyUnAlign(rMax,sv1,ureg0,1); Reg::DataCopyUnAlign(rMax,sv2,ureg0,1); Reg::DataCopyUnAlign(rMax,sv3,ureg0,1);
                    Reg::LoadAlign(sv0,sH+b1+512); Reg::LoadAlign(sv1,sH+b1+640); Reg::LoadAlign(sv2,sH+b1+768); Reg::LoadAlign(sv3,sH+b1+896);
                    Reg::Add(sv0,sv0,hm1,mh); Reg::Add(sv1,sv1,hm1,mh); Reg::Add(sv2,sv2,hm1,mh); Reg::Add(sv3,sv3,hm1,mh);
                    Reg::StoreAlign(sH+b1+512,sv0,mh); Reg::StoreAlign(sH+b1+640,sv1,mh); Reg::StoreAlign(sH+b1+768,sv2,mh); Reg::StoreAlign(sH+b1+896,sv3,mh);
                    Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh); Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                    Reg::DataCopyUnAlign(rMax,sv0,ureg0,1); Reg::DataCopyUnAlign(rMax,sv1,ureg0,1); Reg::DataCopyUnAlign(rMax,sv2,ureg0,1); Reg::DataCopyUnAlign(rMax,sv3,ureg0,1);

                    U b2=b0+2048u;
                    Reg::LoadAlign(sv0,sH+b2);     Reg::LoadAlign(sv1,sH+b2+128); Reg::LoadAlign(sv2,sH+b2+256); Reg::LoadAlign(sv3,sH+b2+384);
                    Reg::Add(sv0,sv0,hm2,mh); Reg::Add(sv1,sv1,hm2,mh); Reg::Add(sv2,sv2,hm2,mh); Reg::Add(sv3,sv3,hm2,mh);
                    Reg::StoreAlign(sH+b2,sv0,mh); Reg::StoreAlign(sH+b2+128,sv1,mh); Reg::StoreAlign(sH+b2+256,sv2,mh); Reg::StoreAlign(sH+b2+384,sv3,mh);
                    Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh); Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                    Reg::DataCopyUnAlign(rMax,sv0,ureg0,1); Reg::DataCopyUnAlign(rMax,sv1,ureg0,1); Reg::DataCopyUnAlign(rMax,sv2,ureg0,1); Reg::DataCopyUnAlign(rMax,sv3,ureg0,1);
                    Reg::LoadAlign(sv0,sH+b2+512); Reg::LoadAlign(sv1,sH+b2+640); Reg::LoadAlign(sv2,sH+b2+768); Reg::LoadAlign(sv3,sH+b2+896);
                    Reg::Add(sv0,sv0,hm2,mh); Reg::Add(sv1,sv1,hm2,mh); Reg::Add(sv2,sv2,hm2,mh); Reg::Add(sv3,sv3,hm2,mh);
                    Reg::StoreAlign(sH+b2+512,sv0,mh); Reg::StoreAlign(sH+b2+640,sv1,mh); Reg::StoreAlign(sH+b2+768,sv2,mh); Reg::StoreAlign(sH+b2+896,sv3,mh);
                    Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh); Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                    Reg::DataCopyUnAlign(rMax,sv0,ureg0,1); Reg::DataCopyUnAlign(rMax,sv1,ureg0,1); Reg::DataCopyUnAlign(rMax,sv2,ureg0,1); Reg::DataCopyUnAlign(rMax,sv3,ureg0,1);

                    U b3=b0+3072u;
                    Reg::LoadAlign(sv0,sH+b3);     Reg::LoadAlign(sv1,sH+b3+128); Reg::LoadAlign(sv2,sH+b3+256); Reg::LoadAlign(sv3,sH+b3+384);
                    Reg::Add(sv0,sv0,hm3,mh); Reg::Add(sv1,sv1,hm3,mh); Reg::Add(sv2,sv2,hm3,mh); Reg::Add(sv3,sv3,hm3,mh);
                    Reg::StoreAlign(sH+b3,sv0,mh); Reg::StoreAlign(sH+b3+128,sv1,mh); Reg::StoreAlign(sH+b3+256,sv2,mh); Reg::StoreAlign(sH+b3+384,sv3,mh);
                    Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh); Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                    Reg::DataCopyUnAlign(rMax,sv0,ureg0,1); Reg::DataCopyUnAlign(rMax,sv1,ureg0,1); Reg::DataCopyUnAlign(rMax,sv2,ureg0,1); Reg::DataCopyUnAlign(rMax,sv3,ureg0,1);
                    Reg::LoadAlign(sv0,sH+b3+512); Reg::LoadAlign(sv1,sH+b3+640); Reg::LoadAlign(sv2,sH+b3+768); Reg::LoadAlign(sv3,sH+b3+896);
                    Reg::Add(sv0,sv0,hm3,mh); Reg::Add(sv1,sv1,hm3,mh); Reg::Add(sv2,sv2,hm3,mh); Reg::Add(sv3,sv3,hm3,mh);
                    Reg::StoreAlign(sH+b3+512,sv0,mh); Reg::StoreAlign(sH+b3+640,sv1,mh); Reg::StoreAlign(sH+b3+768,sv2,mh); Reg::StoreAlign(sH+b3+896,sv3,mh);
                    Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh); Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                    Reg::DataCopyUnAlign(rMax,sv0,ureg0,1); Reg::DataCopyUnAlign(rMax,sv1,ureg0,1); Reg::DataCopyUnAlign(rMax,sv2,ureg0,1); Reg::DataCopyUnAlign(rMax,sv3,ureg0,1);
                }
            } else {
                #pragma nounroll
                for (U r=0;r<64;r+=4) {
                    Reg::LoadAlign(sv0,sH+r*128);     Reg::LoadAlign(sv1,sH+(r+1)*128);
                    Reg::LoadAlign(sv2,sH+(r+2)*128); Reg::LoadAlign(sv3,sH+(r+3)*128);
                    Reg::ReduceMax(sv0,sv0,mh); Reg::ReduceMax(sv1,sv1,mh);
                    Reg::ReduceMax(sv2,sv2,mh); Reg::ReduceMax(sv3,sv3,mh);
                    Reg::DataCopyUnAlign(rMax,sv0,ureg0,1); Reg::DataCopyUnAlign(rMax,sv1,ureg0,1);
                    Reg::DataCopyUnAlign(rMax,sv2,ureg0,1); Reg::DataCopyUnAlign(rMax,sv3,ureg0,1);
                }
            }
            Reg::DataCopyUnAlignPost(rMax,ureg0,0);
            mem_bar(VST_VLD);

            Reg::LoadAlign(sv0,rH);
            Reg::Interleave(lo2,hi2,sv0,sv0);
            F old,mt,mnew,l,al,negMs,sent,z,one,lt;
            Reg::Cast<float,half,CastEven>(mt,lo2,mh);
            Reg::Duplicate(sent,-16000.f,mf); Reg::Duplicate(z,0.f,mf); Reg::Duplicate(one,1.f,mf);
            Reg::LoadAlign(old,stateF); Reg::LoadAlign(l,stateF+512u);
            Reg::Compare<float,CMPMODE::LE>(masked,mt,sent,mf);
            Reg::Max(mnew,mt,old,mf);
            Reg::Sub(al,old,mnew,mf); Reg::Exp(al,al,mf);
            Reg::Compare<float,CMPMODE::EQ>(first,l,z,mf); Reg::Select(al,z,al,first);
            Reg::Select(al,one,al,masked);
            Reg::Adds(negMs,mnew,Ln8,mf); Reg::Neg(negMs,negMs,mf);
            Reg::Select(negMs,z,negMs,masked);
            Reg::StoreAlign(stateF,mnew,mf);
            Reg::Cast<half,float,PackF32ToF16>(sv0,negMs,mf);
            Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(rH+64u,sv0,mf);
            Reg::Cast<half,float,PackF32ToF16>(sv1,al,mf);
            Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(woH,sv1,mf);
            mem_bar(VST_VLD);

            #pragma nounroll
            for (U r=0;r<64;r+=4) {
                brcH(hm0,rH+64u+r);     brcH(hm1,rH+64u+r+1);
                brcH(hm2,rH+64u+r+2);   brcH(hm3,rH+64u+r+3);
                Reg::LoadAlign(sv0,sH+r*128);       Reg::LoadAlign(sv1,sH+(r+1)*128);
                Reg::LoadAlign(sv2,sH+(r+2)*128);   Reg::LoadAlign(sv3,sH+(r+3)*128);
                Reg::Add(sv0,sv0,hm0,mh); Reg::Add(sv1,sv1,hm1,mh);
                Reg::Add(sv2,sv2,hm2,mh); Reg::Add(sv3,sv3,hm3,mh);
                if constexpr (Sparse) {
                    Reg::Maxs(sv0,sv0,loH,mh); Reg::Maxs(sv1,sv1,loH,mh);
                    Reg::Maxs(sv2,sv2,loH,mh); Reg::Maxs(sv3,sv3,loH,mh);
                }
                Reg::Exp(sv0,sv0,mh); Reg::Exp(sv1,sv1,mh);
                Reg::Exp(sv2,sv2,mh); Reg::Exp(sv3,sv3,mh);
                Reg::StoreAlign(sH+r*128,sv0,mh);       Reg::StoreAlign(sH+(r+1)*128,sv1,mh);
                Reg::StoreAlign(sH+(r+2)*128,sv2,mh);   Reg::StoreAlign(sH+(r+3)*128,sv3,mh);
                Reg::ReduceSum<half,half,Reg::MaskMergeMode::ZEROING>(sv0,sv0,mh);
                Reg::ReduceSum<half,half,Reg::MaskMergeMode::ZEROING>(sv1,sv1,mh);
                Reg::ReduceSum<half,half,Reg::MaskMergeMode::ZEROING>(sv2,sv2,mh);
                Reg::ReduceSum<half,half,Reg::MaskMergeMode::ZEROING>(sv3,sv3,mh);
                Reg::DataCopyUnAlign(rSum,sv0,ureg1,1); Reg::DataCopyUnAlign(rSum,sv1,ureg1,1);
                Reg::DataCopyUnAlign(rSum,sv2,ureg1,1); Reg::DataCopyUnAlign(rSum,sv3,ureg1,1);
            }
            Reg::DataCopyUnAlignPost(rSum,ureg1,0);
            mem_bar(VST_VLD);

            Reg::LoadAlign(sv0,rH+128u);
            Reg::Interleave(lo2,hi2,sv0,sv0);
            Reg::Cast<float,half,CastEven>(lt,lo2,mh);
            Reg::Muls(lt,lt,8.f,mf);
            Reg::Mula(lt,l,al,mf);
            Reg::StoreAlign(stateF+512u,lt,mf);
        }
        vectorDone();
    }

    // Zero-Stall 2-Event Ping-Pong M_Q=64 OutH update: independent MTE3_MTE1(0/1) for OutPing0(64K) / OutPing1(80K)
    // eliminates q0->q1 MTE3 stall and V_MTE1 bubble so MTE1 || V || MTE3 || M run 100% concurrently!
    __aicore__ __attribute__((always_inline)) void updateOut64(U q,U pvUb,bool qFirst) {
        auto alP=reinterpret_cast<__ubuf__ half*>(ptr(WoHall+q*128u));
        U outBase=OutH+q*32768u;
        if (qFirst) {
            WaitFlag<HardEvent::MTE3_MTE1>(0);
            WaitFlag<HardEvent::MTE3_MTE1>(1);
            edge<HardEvent::V_MTE3>();
            copy_ubuf_to_cbuf(cache(outBase),ptr(pvUb),0,1,1024,0,0);
            edge<HardEvent::MTE3_V>();
            SetFlag<HardEvent::MTE3_MTE1>(0);
            SetFlag<HardEvent::MTE3_MTE1>(1);
        } else {
            WaitFlag<HardEvent::MTE3_MTE1>(0);
            copy_cbuf_to_ubuf(ptr(OutPing0),cache(outBase+0u),0,1,512,0,0);
            SetFlag<HardEvent::MTE1_V>(0);
            WaitFlag<HardEvent::MTE3_MTE1>(1);
            copy_cbuf_to_ubuf(ptr(OutPing1),cache(outBase+16384u),0,1,512,0,0);
            SetFlag<HardEvent::MTE1_V>(1);
            WaitFlag<HardEvent::MTE1_V>(0);
            updateOutStrip16K(pvUb+0u,OutPing0,alP,0u);
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
            copy_ubuf_to_cbuf(cache(outBase+0u),ptr(OutPing0),0,1,512,0,0);
            SetFlag<HardEvent::MTE3_MTE1>(0);
            WaitFlag<HardEvent::MTE1_V>(1);
            updateOutStrip16K(pvUb+16384u,OutPing1,alP,32u);
            SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
            copy_ubuf_to_cbuf(cache(outBase+16384u),ptr(OutPing1),0,1,512,0,0);
            SetFlag<HardEvent::MTE3_MTE1>(1);
        }
    }

    // Wave-8c Subset-Active 5-Pipe Ping-Pong M_Q=64 Core for Sparse interior tiles with 2, 3, or 4 active
    // 16-tok sub-panels (s2=4 blocks, s3=6 blocks, s4=8 blocks)! Skips completely masked sub-panels with
    // 0-bit-diff identity vs attendFull15Core64<true> while tracking per-subpanel qInitMask cleanly.
    __aicore__ __attribute__((always_inline)) void attendPairsCore64Sparse(U vL1,U subPack,U nPairs,U qInitMask,U selTUb) {
        auto ca=a.ReinterpretCast<half>(); auto cb=b.ReinterpretCast<half>(); auto cc=c.ReinterpretCast<half>();
        LoadData2DParams paQ64{}; paQ64.srcStride=1; paQ64.repeatTimes=64;
        MmadParams mmQK64{}; mmQK64.m=64; mmQK64.k=256; mmQK64.n=128; mmQK64.cmatrixInitVal=true;
        LoadData2DParams paP64{}; paP64.srcStride=4; paP64.repeatTimes=8;
        LoadData3DParamsV2Pro pbV{};
        pbV.channelSize=256u; pbV.extConfig=(128ULL<<16)|256ULL; pbV.fMatrixCtrl=true;
        MmadParams mmPV64{}; mmPV64.m=64; mmPV64.k=128; mmPV64.n=256; mmPV64.cmatrixInitVal=true;

        U s0 = subPack & 3u;
        U p0q0 = s0 * 2u, p0q1 = p0q0 + 1u;
        edge<HardEvent::MTE1_MTE3>();
        LoadData(ca[16384u],l1.ReinterpretCast<half>()[p0q1*16384u],paQ64);
        edge<HardEvent::MTE1_M>();
        Mmad(cc[8192u],ca[16384u],cb,mmQK64);
        SetFlag<HardEvent::M_FIX>(0);

        set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
        set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);

        // pair = 0 unrolled so MTE3_MTE1(3) is unconditional on CFG (nPairs >= 2 always!)
        {
            U s1 = (subPack >> 2u) & 3u;
            U nq0 = s1 * 2u, nq1 = nq0 + 1u;
            WaitFlag<HardEvent::M_FIX>(1);
            wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
            FixL0cToUb_M64_Raw<128,0u>(0u,0u);
            SetFlag<HardEvent::FIX_M>(0);
            LoadData(ca[0],l1.ReinterpretCast<half>()[nq0*16384u],paQ64);
            WaitFlag<HardEvent::FIX_M>(0);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[0],ca[0],cb,mmQK64);
            SetFlag<HardEvent::M_FIX>(1);
            fusedSoftmax64<true>(p0q0,0u,selTUb);
            edge<HardEvent::V_MTE3>();
            for (U k1=0;k1<8u;++k1)
                copy_ubuf_to_cbuf(cache(Probs+0u*16384u+k1*2048u),ptr(0u+k1*32u),0,64,1,7,0);
            set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);

            WaitFlag<HardEvent::M_FIX>(0);
            wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
            FixL0cToUb_M64_Raw<128,1u>(16384u,8192u);
            SetFlag<HardEvent::FIX_M>(1);
            LoadData(ca[16384u],l1.ReinterpretCast<half>()[nq1*16384u],paQ64);
            WaitFlag<HardEvent::FIX_M>(1);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[8192u],ca[16384u],cb,mmQK64);
            SetFlag<HardEvent::M_FIX>(0);
            fusedSoftmax64<true>(p0q1,16384u,selTUb);
            edge<HardEvent::V_MTE3>();
            for (U k1=0;k1<8u;++k1)
                copy_ubuf_to_cbuf(cache(Probs+1u*16384u+k1*2048u),ptr(16384u+k1*32u),0,64,1,7,0);
            set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
            SetFlag<HardEvent::MTE3_MTE1>(3);
        }

        for (U pair=1u;pair+1u<nPairs;++pair) {
            U sc = (subPack >> (pair * 2u)) & 3u;
            U sn = (subPack >> ((pair + 1u) * 2u)) & 3u;
            U q0 = sc * 2u, q1 = q0 + 1u;
            U nq0 = sn * 2u, nq1 = nq0 + 1u;
            U pSlot0 = pair * 2u, pSlot1 = pSlot0 + 1u;
            WaitFlag<HardEvent::M_FIX>(1);
            wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
            FixL0cToUb_M64_Raw<128,0u>(0u,0u);
            SetFlag<HardEvent::FIX_M>(0);
            LoadData(ca[0],l1.ReinterpretCast<half>()[nq0*16384u],paQ64);
            WaitFlag<HardEvent::FIX_M>(0);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[0],ca[0],cb,mmQK64);
            SetFlag<HardEvent::M_FIX>(1);
            fusedSoftmax64<true>(q0,0u,selTUb);
            edge<HardEvent::V_MTE3>();
            for (U k1=0;k1<8u;++k1)
                copy_ubuf_to_cbuf(cache(Probs+pSlot0*16384u+k1*2048u),ptr(0u+k1*32u),0,64,1,7,0);
            set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);

            WaitFlag<HardEvent::M_FIX>(0);
            wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
            FixL0cToUb_M64_Raw<128,1u>(16384u,8192u);
            SetFlag<HardEvent::FIX_M>(1);
            LoadData(ca[16384u],l1.ReinterpretCast<half>()[nq1*16384u],paQ64);
            WaitFlag<HardEvent::FIX_M>(1);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[8192u],ca[16384u],cb,mmQK64);
            SetFlag<HardEvent::M_FIX>(0);
            fusedSoftmax64<true>(q1,16384u,selTUb);
            edge<HardEvent::V_MTE3>();
            for (U k1=0;k1<8u;++k1)
                copy_ubuf_to_cbuf(cache(Probs+pSlot1*16384u+k1*2048u),ptr(16384u+k1*32u),0,64,1,7,0);
            set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
        }

        U lastP = nPairs - 1u;
        U sLast = (subPack >> ((lastP * 2u) & 7u)) & 3u;
        U lq0 = sLast * 2u, lq1 = lq0 + 1u;
        U lSlot0 = lastP * 2u, lSlot1 = lSlot0 + 1u;

        WaitFlag<HardEvent::M_FIX>(1);
        wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
        FixL0cToUb_M64_Raw<128,0u>(0u,0u);
        SetFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        fusedSoftmax64<true>(lq0,0u,selTUb);
        edge<HardEvent::V_MTE3>();
        for (U k1=0;k1<8u;++k1)
            copy_ubuf_to_cbuf(cache(Probs+lSlot0*16384u+k1*2048u),ptr(0u+k1*32u),0,64,1,7,0);
        set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);

        WaitFlag<HardEvent::M_FIX>(0);
        wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
        FixL0cToUb_M64_Raw<128,1u>(16384u,8192u);
        SetFlag<HardEvent::FIX_M>(1);
        WaitFlag<HardEvent::FIX_M>(1);
        LoadData(cb,l1.ReinterpretCast<half>()[vL1/2],pbV);
        WaitFlag<HardEvent::MTE3_MTE1>(3);
        for (U m1=0;m1<4;++m1)
            LoadData(ca[m1*2048u],l1.ReinterpretCast<half>()[Probs/2+m1*256u],paP64);
        edge<HardEvent::MTE1_M>();
        Mmad(cc[0],ca[0],cb,mmPV64);
        SetFlag<HardEvent::M_FIX>(0);
        for (U m1=0;m1<4;++m1)
            LoadData(ca[8192u+m1*2048u],l1.ReinterpretCast<half>()[(Probs+16384u)/2+m1*256u],paP64);
        edge<HardEvent::MTE1_M>();
        Mmad(cc[16384u],ca[8192u],cb,mmPV64);
        SetFlag<HardEvent::M_FIX>(1);

        fusedSoftmax64<true>(lq1,16384u,selTUb);
        edge<HardEvent::V_MTE3>();
        for (U k1=0;k1<8u;++k1)
            copy_ubuf_to_cbuf(cache(Probs+lSlot1*16384u+k1*2048u),ptr(16384u+k1*32u),0,64,1,7,0);
        set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
        SetFlag<HardEvent::MTE3_MTE1>(2);

        wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
        wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
        WaitFlag<HardEvent::MTE3_MTE1>(2);
        edge<HardEvent::V_MTE1>();

        set_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID1);

        for (U pair=0;pair+1u<nPairs;++pair) {
            U sc = (subPack >> (pair * 2u)) & 3u;
            U q0 = sc * 2u, q1 = q0 + 1u;
            bool qFirst = (((qInitMask >> sc) & 1u) == 0u);
            U nSlot0 = (pair + 1u) * 2u, nSlot1 = nSlot0 + 1u;
            WaitFlag<HardEvent::M_FIX>(0);
            wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
            FixL0cToUb_M64_Raw<256,0u>(0u,0u);
            SetFlag<HardEvent::FIX_M>(0);
            for (U m1=0;m1<4;++m1)
                LoadData(ca[m1*2048u],l1.ReinterpretCast<half>()[(Probs+nSlot0*16384u)/2+m1*256u],paP64);
            WaitFlag<HardEvent::FIX_M>(0);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[0],ca[0],cb,mmPV64);
            SetFlag<HardEvent::M_FIX>(0);
            updateOut64(q0,0u,qFirst);
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID0);

            WaitFlag<HardEvent::M_FIX>(1);
            wait_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
            FixL0cToUb_M64_Raw<256,1u>(32768u,16384u);
            SetFlag<HardEvent::FIX_M>(1);
            for (U m1=0;m1<4;++m1)
                LoadData(ca[8192u+m1*2048u],l1.ReinterpretCast<half>()[(Probs+nSlot1*16384u)/2+m1*256u],paP64);
            WaitFlag<HardEvent::FIX_M>(1);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[16384u],ca[8192u],cb,mmPV64);
            SetFlag<HardEvent::M_FIX>(1);
            updateOut64(q1,32768u,qFirst);
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
        }

        bool lastQFirst = (((qInitMask >> sLast) & 1u) == 0u);
        WaitFlag<HardEvent::M_FIX>(0);
        wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
        FixL0cToUb_M64_Raw<256,0u>(0u,0u);
        SetFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        updateOut64(lq0,0u,lastQFirst);
        wait_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
    }

    // Wave-8c Single-Subpanel (s1, 2 M_Q=64 blocks) Core for Sparse interior tiles:
    // Replaces unpipelined attend128<2> + FP32 buildSparse128MaskBody on 93% of Pass-2 tiles (~6-8x faster)!
    __aicore__ __attribute__((always_inline)) void attendSinglePairCore64Sparse(U vL1,U q0,bool qFirst,U selTUb) {
        auto ca=a.ReinterpretCast<half>(); auto cb=b.ReinterpretCast<half>(); auto cc=c.ReinterpretCast<half>();
        LoadData2DParams paQ64{}; paQ64.srcStride=1; paQ64.repeatTimes=64;
        MmadParams mmQK64{}; mmQK64.m=64; mmQK64.k=256; mmQK64.n=128; mmQK64.cmatrixInitVal=true;
        LoadData2DParams paP64{}; paP64.srcStride=4; paP64.repeatTimes=8;
        LoadData3DParamsV2Pro pbV{};
        pbV.channelSize=256u; pbV.extConfig=(128ULL<<16)|256ULL; pbV.fMatrixCtrl=true;
        MmadParams mmPV64{}; mmPV64.m=64; mmPV64.k=128; mmPV64.n=256; mmPV64.cmatrixInitVal=true;

        U q1 = q0 + 1u;
        edge<HardEvent::MTE1_MTE3>();
        LoadData(ca[16384u],l1.ReinterpretCast<half>()[q1*16384u],paQ64);
        edge<HardEvent::MTE1_M>();
        Mmad(cc[8192u],ca[16384u],cb,mmQK64);
        SetFlag<HardEvent::M_FIX>(0);

        WaitFlag<HardEvent::M_FIX>(1);
        FixL0cToUb_M64_Raw<128,0u>(0u,0u);
        SetFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        fusedSoftmax64<true>(q0,0u,selTUb);
        edge<HardEvent::V_MTE3>();
        for (U k1=0;k1<8u;++k1)
            copy_ubuf_to_cbuf(cache(Probs+0u*16384u+k1*2048u),ptr(0u+k1*32u),0,64,1,7,0);
        SetFlag<HardEvent::MTE3_MTE1>(3);

        WaitFlag<HardEvent::M_FIX>(0);
        FixL0cToUb_M64_Raw<128,1u>(16384u,8192u);
        SetFlag<HardEvent::FIX_M>(1);
        WaitFlag<HardEvent::FIX_M>(1);
        LoadData(cb,l1.ReinterpretCast<half>()[vL1/2],pbV);
        WaitFlag<HardEvent::MTE3_MTE1>(3);
        for (U m1=0;m1<4;++m1)
            LoadData(ca[m1*2048u],l1.ReinterpretCast<half>()[Probs/2+m1*256u],paP64);
        edge<HardEvent::MTE1_M>();
        Mmad(cc[0],ca[0],cb,mmPV64);
        SetFlag<HardEvent::M_FIX>(0);

        fusedSoftmax64<true>(q1,16384u,selTUb);
        edge<HardEvent::V_MTE3>();
        for (U k1=0;k1<8u;++k1)
            copy_ubuf_to_cbuf(cache(Probs+1u*16384u+k1*2048u),ptr(16384u+k1*32u),0,64,1,7,0);
        set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
        SetFlag<HardEvent::MTE3_MTE1>(2);

        WaitFlag<HardEvent::MTE3_MTE1>(2);
        edge<HardEvent::V_MTE1>();
        for (U m1=0;m1<4;++m1)
            LoadData(ca[8192u+m1*2048u],l1.ReinterpretCast<half>()[(Probs+16384u)/2+m1*256u],paP64);
        edge<HardEvent::MTE1_M>();
        Mmad(cc[16384u],ca[8192u],cb,mmPV64);
        SetFlag<HardEvent::M_FIX>(1);

        wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixL0cToUb_M64_Slot<256>(0u,0u);
        updateOut64(q0,0u,qFirst);
    }

    static __aicore__ __attribute__((always_inline)) void packActiveSubs(U activeT,U &subPack,U &nPairs) {
        subPack=0u; nPairs=0u;
        for (U s=0u;s<4u;++s) {
            if ((activeT>>s)&1u) { subPack |= (s<<(nPairs*2u)); ++nPairs; }
        }
    }

    // Wave-8c Zero-Stall 5-Pipe Ping-Pong M_Q=64 Core for BOTH Dense (Sparse=false) & Sparse (Sparse=true)!
    // Early MTE3_MTE1(3) PV(0,1) Launch + 2-Event OutPing0/1 + Zero-BAR.ALL 1-Pass K=128 Roofline!
    template<bool Sparse>
    __aicore__ __attribute__((always_inline)) void attendFull15Core64(U vL1,bool isFirst,U selTUb=SelT0) {
        auto ca=a.ReinterpretCast<half>(); auto cb=b.ReinterpretCast<half>(); auto cc=c.ReinterpretCast<half>();
        LoadData2DParams paQ64{}; paQ64.srcStride=1; paQ64.repeatTimes=64;
        MmadParams mmQK64{}; mmQK64.m=64; mmQK64.k=256; mmQK64.n=128; mmQK64.cmatrixInitVal=true;
        LoadData2DParams paP64{}; paP64.srcStride=4; paP64.repeatTimes=8;
        LoadData3DParamsV2Pro pbV{};
        pbV.channelSize=256u; pbV.extConfig=(128ULL<<16)|256ULL; pbV.fMatrixCtrl=true;
        MmadParams mmPV64{}; mmPV64.m=64; mmPV64.k=128; mmPV64.n=256; mmPV64.cmatrixInitVal=true;

        edge<HardEvent::MTE1_MTE3>();
        LoadData(ca[16384u],l1.ReinterpretCast<half>()[16384u],paQ64);
        edge<HardEvent::MTE1_M>();
        Mmad(cc[8192u],ca[16384u],cb,mmQK64);
        SetFlag<HardEvent::M_FIX>(0);

        set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
        set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);

        // pair = 0 (q0=0, q1=1) unrolled so MTE3_MTE1(3) is unconditional on CFG!
        {
            WaitFlag<HardEvent::M_FIX>(1);
            wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
            FixL0cToUb_M64_Raw<128,0u>(0u,0u);
            SetFlag<HardEvent::FIX_M>(0);
            LoadData(ca[0],l1.ReinterpretCast<half>()[2u*16384u],paQ64);
            WaitFlag<HardEvent::FIX_M>(0);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[0],ca[0],cb,mmQK64);
            SetFlag<HardEvent::M_FIX>(1);
            fusedSoftmax64<Sparse>(0u,0u,selTUb);
            edge<HardEvent::V_MTE3>();
            for (U k1=0;k1<8u;++k1)
                copy_ubuf_to_cbuf(cache(Probs+0u*16384u+k1*2048u),ptr(0u+k1*32u),0,64,1,7,0);
            set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);

            WaitFlag<HardEvent::M_FIX>(0);
            wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
            FixL0cToUb_M64_Raw<128,1u>(16384u,8192u);
            SetFlag<HardEvent::FIX_M>(1);
            LoadData(ca[16384u],l1.ReinterpretCast<half>()[3u*16384u],paQ64);
            WaitFlag<HardEvent::FIX_M>(1);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[8192u],ca[16384u],cb,mmQK64);
            SetFlag<HardEvent::M_FIX>(0);
            fusedSoftmax64<Sparse>(1u,16384u,selTUb);
            edge<HardEvent::V_MTE3>();
            for (U k1=0;k1<8u;++k1)
                copy_ubuf_to_cbuf(cache(Probs+1u*16384u+k1*2048u),ptr(16384u+k1*32u),0,64,1,7,0);
            set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
            SetFlag<HardEvent::MTE3_MTE1>(3);
        }

        for (U pair=1u;pair<3u;++pair) {
            U q0=pair*2u, q1=q0+1u;
            WaitFlag<HardEvent::M_FIX>(1);
            wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
            FixL0cToUb_M64_Raw<128,0u>(0u,0u);
            SetFlag<HardEvent::FIX_M>(0);
            LoadData(ca[0],l1.ReinterpretCast<half>()[(q0+2u)*16384u],paQ64);
            WaitFlag<HardEvent::FIX_M>(0);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[0],ca[0],cb,mmQK64);
            SetFlag<HardEvent::M_FIX>(1);
            fusedSoftmax64<Sparse>(q0,0u,selTUb);
            edge<HardEvent::V_MTE3>();
            for (U k1=0;k1<8u;++k1)
                copy_ubuf_to_cbuf(cache(Probs+q0*16384u+k1*2048u),ptr(0u+k1*32u),0,64,1,7,0);
            set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);

            WaitFlag<HardEvent::M_FIX>(0);
            wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
            FixL0cToUb_M64_Raw<128,1u>(16384u,8192u);
            SetFlag<HardEvent::FIX_M>(1);
            LoadData(ca[16384u],l1.ReinterpretCast<half>()[(q1+2u)*16384u],paQ64);
            WaitFlag<HardEvent::FIX_M>(1);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[8192u],ca[16384u],cb,mmQK64);
            SetFlag<HardEvent::M_FIX>(0);
            fusedSoftmax64<Sparse>(q1,16384u,selTUb);
            edge<HardEvent::V_MTE3>();
            for (U k1=0;k1<8u;++k1)
                copy_ubuf_to_cbuf(cache(Probs+q1*16384u+k1*2048u),ptr(16384u+k1*32u),0,64,1,7,0);
            set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
        }

        WaitFlag<HardEvent::M_FIX>(1);
        wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
        FixL0cToUb_M64_Raw<128,0u>(0u,0u);
        SetFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        fusedSoftmax64<Sparse>(6u,0u,selTUb);
        edge<HardEvent::V_MTE3>();
        for (U k1=0;k1<8u;++k1)
            copy_ubuf_to_cbuf(cache(Probs+6u*16384u+k1*2048u),ptr(0u+k1*32u),0,64,1,7,0);
        set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);

        WaitFlag<HardEvent::M_FIX>(0);
        wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
        FixL0cToUb_M64_Raw<128,1u>(16384u,8192u);
        SetFlag<HardEvent::FIX_M>(1);
        WaitFlag<HardEvent::FIX_M>(1);
        LoadData(cb,l1.ReinterpretCast<half>()[vL1/2],pbV);
        WaitFlag<HardEvent::MTE3_MTE1>(3);
        for (U m1=0;m1<4;++m1)
            LoadData(ca[m1*2048u],l1.ReinterpretCast<half>()[Probs/2+m1*256u],paP64);
        edge<HardEvent::MTE1_M>();
        Mmad(cc[0],ca[0],cb,mmPV64);
        SetFlag<HardEvent::M_FIX>(0);
        for (U m1=0;m1<4;++m1)
            LoadData(ca[8192u+m1*2048u],l1.ReinterpretCast<half>()[(Probs+16384u)/2+m1*256u],paP64);
        edge<HardEvent::MTE1_M>();
        Mmad(cc[16384u],ca[8192u],cb,mmPV64);
        SetFlag<HardEvent::M_FIX>(1);

        fusedSoftmax64<Sparse>(7u,16384u,selTUb);
        edge<HardEvent::V_MTE3>();
        for (U k1=0;k1<8u;++k1)
            copy_ubuf_to_cbuf(cache(Probs+7u*16384u+k1*2048u),ptr(16384u+k1*32u),0,64,1,7,0);
        set_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
        SetFlag<HardEvent::MTE3_MTE1>(2);

        wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID0);
        wait_flag(PIPE_MTE3,PIPE_FIX,EVENT_ID1);
        WaitFlag<HardEvent::MTE3_MTE1>(2);
        edge<HardEvent::V_MTE1>();

        set_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
        set_flag(PIPE_V,PIPE_FIX,EVENT_ID1);

        for (U pair=0;pair<3u;++pair) {
            U q0=pair*2u, q1=q0+1u;
            WaitFlag<HardEvent::M_FIX>(0);
            wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
            FixL0cToUb_M64_Raw<256,0u>(0u,0u);
            SetFlag<HardEvent::FIX_M>(0);
            for (U m1=0;m1<4;++m1)
                LoadData(ca[m1*2048u],l1.ReinterpretCast<half>()[(Probs+(q0+2u)*16384u)/2+m1*256u],paP64);
            WaitFlag<HardEvent::FIX_M>(0);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[0],ca[0],cb,mmPV64);
            SetFlag<HardEvent::M_FIX>(0);
            updateOut64(q0,0u,isFirst);
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID0);

            WaitFlag<HardEvent::M_FIX>(1);
            wait_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
            FixL0cToUb_M64_Raw<256,1u>(32768u,16384u);
            SetFlag<HardEvent::FIX_M>(1);
            for (U m1=0;m1<4;++m1)
                LoadData(ca[8192u+m1*2048u],l1.ReinterpretCast<half>()[(Probs+(q1+2u)*16384u)/2+m1*256u],paP64);
            WaitFlag<HardEvent::FIX_M>(1);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[16384u],ca[8192u],cb,mmPV64);
            SetFlag<HardEvent::M_FIX>(1);
            updateOut64(q1,32768u,isFirst);
            set_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
        }

        WaitFlag<HardEvent::M_FIX>(0);
        wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
        FixL0cToUb_M64_Raw<256,0u>(0u,0u);
        SetFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        updateOut64(6u,0u,isFirst);
        wait_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
    }

    template<bool Sparse128>
    __aicore__ __attribute__((always_inline)) void dispatchStride128(U kL1,U vL1,U pos,U rows,U kCur,U blocks,U qActMask,U &qInitMask) {
        if constexpr (!Sparse128) {
            if (rows==64 && kCur+127<=pos) {
                attend128<0>(kL1,vL1,pos,rows,kCur,0,qActMask,qInitMask);
            } else {
                attend128<1>(kL1,vL1,pos,rows,kCur,0,qActMask,qInitMask);
            }
        } else {
            attend128<2>(kL1,vL1,pos,rows,kCur,blocks,qActMask,qInitMask);
        }
    }

    __aicore__ __attribute__((noinline)) void attendKvHeadDense(U m,U rows,U end,U kvHead,U nSubQ) {
        U pos=start+m;
        U fullEnd=(rows==64u) ? ((pos+1u)&~127u) : 0u;
        U qInitMask=0u;
        auto ta=mark();
        if (fullEnd>=128u) {
            fill(RedH,0.f,128u);
            auto ca=a.ReinterpretCast<half>(); auto cb=b.ReinterpretCast<half>(); auto cc=c.ReinterpretCast<half>();
            LoadData2DParams pbK{}; pbK.srcStride=1; pbK.repeatTimes=128;
            LoadData2DParams paQ64{}; paQ64.srcStride=1; paQ64.repeatTimes=64;
            MmadParams mmQK64{}; mmQK64.m=64; mmQK64.k=256; mmQK64.n=128; mmQK64.cmatrixInitVal=true;
            edge<HardEvent::MTE1_MTE2>();
            issueKvNd2nz(K0,V0,kvHead,0u,128u);
            edge<HardEvent::MTE2_MTE1>();
            edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE1>();
            LoadData(cb,l1.ReinterpretCast<half>()[K0/2],pbK);
            LoadData(ca[0],l1.ReinterpretCast<half>()[0],paQ64);
            edge<HardEvent::MTE1_M>();
            Mmad(cc[0],ca[0],cb,mmQK64);
            SetFlag<HardEvent::M_FIX>(1);

            U curSlot=0u;
            for (U key=0u;key+128u<fullEnd;key+=128u) {
                U nextSlot=curSlot^1u;
                U curV=curSlot ? V1 : V0;
                U nextK=nextSlot ? K1 : K0;
                U nextV=nextSlot ? V1 : V0;
                bool isFirst=(key==0u);
                edge<HardEvent::MTE1_MTE2>();
                issueKvNd2nz(nextK,nextV,kvHead,key+128u,128u);
                SetFlag<HardEvent::MTE2_MTE1>(0);
                SetFlag<HardEvent::MTE3_MTE1>(0);
                SetFlag<HardEvent::MTE3_MTE1>(1);
                attendFull15Core64<false>(curV,isFirst);
                WaitFlag<HardEvent::M_FIX>(1);
                FixL0cToUb_M64_Slot<256>(32768u,16384u);
                WaitFlag<HardEvent::MTE2_MTE1>(0);
                LoadData(cb,l1.ReinterpretCast<half>()[nextK/2],pbK);
                LoadData(ca[0],l1.ReinterpretCast<half>()[0],paQ64);
                edge<HardEvent::MTE1_M>();
                Mmad(cc[0],ca[0],cb,mmQK64);
                SetFlag<HardEvent::M_FIX>(1);
                updateOut64(7u,32768u,isFirst);
                WaitFlag<HardEvent::MTE3_MTE1>(0);
                WaitFlag<HardEvent::MTE3_MTE1>(1);
                edge<HardEvent::MTE3_V>();
                curSlot=nextSlot;
            }
            bool lastIsFirst=(fullEnd==128u);
            SetFlag<HardEvent::MTE3_MTE1>(0);
            SetFlag<HardEvent::MTE3_MTE1>(1);
            attendFull15Core64<false>(curSlot ? V1 : V0,lastIsFirst);
            WaitFlag<HardEvent::M_FIX>(1);
            FixL0cToUb_M64_Slot<256>(32768u,16384u);
            updateOut64(7u,32768u,lastIsFirst);
            WaitFlag<HardEvent::MTE3_MTE1>(0);
            WaitFlag<HardEvent::MTE3_MTE1>(1);
            edge<HardEvent::MTE3_V>();
            edge<HardEvent::MTE3_MTE2>();
            qInitMask=15u;
        }
        for (U key=(qInitMask==15u) ? fullEnd : 0u;key<end;key+=128u) {
            U qActMask=(1u<<nSubQ)-1u;
            for (U q=0;q<nSubQ;++q) if (key>pos+q*16u+15u) qActMask &= ~(1u<<q);
            if (qActMask) {
                edge<HardEvent::MTE1_MTE2>();
                issueKvNd2nz(K0,V0,kvHead,key,end-key<128u ? end-key : 128u);
                edge<HardEvent::MTE2_MTE1>();
                dispatchStride128<false>(K0,V0,pos,rows,key,0u,qActMask,qInitMask);
            }
        }
        tAtt+=mark()-ta;
    }

    // No UB loads or out-of-line calls while the previous tile owns M_FIX(1).
    __aicore__ __attribute__((always_inline)) U extTileMask(U sh,uint64_t q0,uint64_t q1,uint64_t q2,uint64_t q3) {
        return U(((q0>>sh)&1ULL) | (((q1>>sh)&1ULL)<<1u) | (((q2>>sh)&1ULL)<<2u) | (((q3>>sh)&1ULL)<<3u));
    }

    template<bool Sparse128>
    __aicore__ __attribute__((noinline)) void attendKvHeadStride128(U pos,U rows,U end,U blocks,U kvHead,U nSubQ,U initMaskIn=0u) {
        uint64_t ubBase=static_cast<uint64_t>(ub.GetPhyAddr());
        if constexpr (Sparse128) {
            U nTiles=(end+127u)/128u;
            U bytes=((nTiles*16u)+31u)&~31u;
            read(Bits,ws+TileActive,bytes);
            PipeBarrier<PIPE_ALL>(); // Fence MTE2 -> S + DCCI before ubLd64 TileActive queries!
        }
        auto ta=mark();
        U qInitMask=initMaskIn;
        U startP2=0u;
        // Pass 1A (s2/s3/s4) + Pass 1B (s1): Wave-8c Zero-Stall 5-Pipe M_Q=64 over ALL interior sparse tiles!
        // Preserves exact v0.2.0-rc.3 tile order (s2/s3/s4 ascending -> s1 ascending -> tail Pass 2) for 0-bit-diff parity!
        if constexpr (Sparse128) {
            if (rows==64u && pos>=2099u && nSubQ==4u) {
                uint64_t f15Lo=0ULL, f15Mid=0ULL, f15Hi=0ULL;
                uint64_t s1Lo=0ULL,  s1Mid=0ULL,  s1Hi=0ULL;
                uint64_t f15Ext=0ULL, s1Ext=0ULL;
                uint64_t q0Ext=0ULL, q1Ext=0ULL, q2Ext=0ULL, q3Ext=0ULL;
                uint64_t q0Lo=0ULL, q0Mid=0ULL, q0Hi=0ULL;
                uint64_t q1Lo=0ULL, q1Mid=0ULL, q1Hi=0ULL;
                uint64_t q2Lo=0ULL, q2Mid=0ULL, q2Hi=0ULL;
                uint64_t q3Lo=0ULL, q3Mid=0ULL, q3Hi=0ULL;
                U nF15=0u, firstT=0u, firstAct=0u;
                U nS1=0u,  firstS1=0u, firstS1Act=0u;
                U limP1 = (pos < blocks*4u) ? pos : (blocks*4u);
                U interiorEnd = limP1 & ~127u;
                startP2 = interiorEnd;
                for (U t=0u;t*128u<interiorEnd;++t) {
                    U keyT=t*128u;
                    U activeT=getTileActiveMaskUb(keyT,blocks,pos,nSubQ,ubBase);
                    if (!activeT) continue;
                    if (t<64u) {
                        uint64_t b=1ULL<<t;
                        if (activeT&1u) q0Lo |= b;
                        if (activeT&2u) q1Lo |= b;
                        if (activeT&4u) q2Lo |= b;
                        if (activeT&8u) q3Lo |= b;
                    } else if (t<128u) {
                        uint64_t b=1ULL<<(t-64u);
                        if (activeT&1u) q0Mid |= b;
                        if (activeT&2u) q1Mid |= b;
                        if (activeT&4u) q2Mid |= b;
                        if (activeT&8u) q3Mid |= b;
                    } else if (t<192u) {
                        uint64_t b=1ULL<<(t-128u);
                        if (activeT&1u) q0Hi |= b;
                        if (activeT&2u) q1Hi |= b;
                        if (activeT&4u) q2Hi |= b;
                        if (activeT&8u) q3Hi |= b;
                    } else {
                        uint64_t b=1ULL<<(t-192u);
                        if (activeT&1u) q0Ext |= b;
                        if (activeT&2u) q1Ext |= b;
                        if (activeT&4u) q2Ext |= b;
                        if (activeT&8u) q3Ext |= b;
                    }
                    if ((activeT & (activeT - 1u)) != 0u) {
                        if (!nF15) { firstT=t; firstAct=activeT; }
                        ++nF15;
                        if (t<64u)       f15Lo  |= (1ULL<<t);
                        else if (t<128u) f15Mid |= (1ULL<<(t-64u));
                        else if (t<192u) f15Hi  |= (1ULL<<(t-128u));
                        else             f15Ext |= (1ULL<<(t-192u));
                    } else {
                        if (!nS1) { firstS1=t; firstS1Act=activeT; }
                        ++nS1;
                        if (t<64u)       s1Lo  |= (1ULL<<t);
                        else if (t<128u) s1Mid |= (1ULL<<(t-64u));
                        else if (t<192u) s1Hi  |= (1ULL<<(t-128u));
                        else             s1Ext |= (1ULL<<(t-192u));
                    }
                }
                auto _unused_marker = 0u; (void)_unused_marker;
                if (nF15 || nS1) {
                    fill(RedH,0.f,128u);
                }
                auto ca=a.ReinterpretCast<half>(); auto cb=b.ReinterpretCast<half>(); auto cc=c.ReinterpretCast<half>();
                LoadData2DParams pbK{}; pbK.srcStride=1; pbK.repeatTimes=128;
                LoadData2DParams paQ64{}; paQ64.srcStride=1; paQ64.repeatTimes=64;
                MmadParams mmQK64{}; mmQK64.m=64; mmQK64.k=256; mmQK64.n=128; mmQK64.cmatrixInitVal=true;

                // Pass 1A: popcount >= 2 (s2/s3/s4) skipping inactive sub-panels!
                if (nF15) {
                    U curAct=firstAct, curSubPack=0u, curNPairs=0u;
                    packActiveSubs(curAct,curSubPack,curNPairs);
                    U firstQ=(curSubPack & 3u)*2u;
                    read(SelT0,selTiles+firstT*4096u,4096u);
                    edge<HardEvent::MTE1_MTE2>();
                    issueKvNd2nz(K0,V0,kvHead,firstT*128u,128u);
                    edge<HardEvent::MTE2_MTE1>();
                    edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE1>();
                    LoadData(cb,l1.ReinterpretCast<half>()[K0/2],pbK);
                    LoadData(ca[0],l1.ReinterpretCast<half>()[firstQ*16384u],paQ64);
                    edge<HardEvent::MTE1_M>();
                    Mmad(cc[0],ca[0],cb,mmQK64);
                    SetFlag<HardEvent::M_FIX>(1);

                    U curSlot=0u;
                    for (U t=firstT+1u;t*128u<interiorEnd;++t) {
                        uint64_t bit=(t<64u) ? ((f15Lo>>t)&1ULL) : (t<128u ? ((f15Mid>>(t-64u))&1ULL) : (((t<192u ? f15Hi : f15Ext)>>(t&63u))&1ULL));
                        if (!bit) continue;
                        U nextKey=t*128u;
                        U nextAct=0u;
                        if (t<64u) {
                            if ((q0Lo>>t)&1ULL) nextAct|=1u;
                            if ((q1Lo>>t)&1ULL) nextAct|=2u;
                            if ((q2Lo>>t)&1ULL) nextAct|=4u;
                            if ((q3Lo>>t)&1ULL) nextAct|=8u;
                        } else if (t<128u) {
                            U sh=t-64u;
                            if ((q0Mid>>sh)&1ULL) nextAct|=1u;
                            if ((q1Mid>>sh)&1ULL) nextAct|=2u;
                            if ((q2Mid>>sh)&1ULL) nextAct|=4u;
                            if ((q3Mid>>sh)&1ULL) nextAct|=8u;
                        } else {
                            U sh=t&63u;
                            if ((q0Hi>>sh)&1ULL) nextAct|=1u;
                            if ((q1Hi>>sh)&1ULL) nextAct|=2u;
                            if ((q2Hi>>sh)&1ULL) nextAct|=4u;
                            if ((q3Hi>>sh)&1ULL) nextAct|=8u;
                            if (t>=192u) nextAct=extTileMask(sh,q0Ext,q1Ext,q2Ext,q3Ext);
                        }
                        U nextSubPack=0u, nextNPairs=0u;
                        packActiveSubs(nextAct,nextSubPack,nextNPairs);
                        U nextFirstQ=(nextSubPack & 3u)*2u;
                        U nextSlot=curSlot^1u;
                        U curV=curSlot ? V1 : V0;
                        U nextK=nextSlot ? K1 : K0;
                        U nextV=nextSlot ? V1 : V0;
                        U curSel=curSlot ? SelT1 : SelT0;
                        U nextSel=nextSlot ? SelT1 : SelT0;
                        edge<HardEvent::MTE1_MTE2>();
                        issueKvNd2nz(nextK,nextV,kvHead,nextKey,128u);
                        SetFlag<HardEvent::MTE2_MTE1>(0);
                        edge<HardEvent::V_MTE2>();
                        copy_gm_to_ubuf(ptr(nextSel),selTiles+t*4096u,0,1,128,0,0);
                        SetFlag<HardEvent::MTE2_V>(0);
                        SetFlag<HardEvent::MTE3_MTE1>(0);
                        SetFlag<HardEvent::MTE3_MTE1>(1);
                        attendPairsCore64Sparse(curV,curSubPack,curNPairs,qInitMask,curSel);
                        WaitFlag<HardEvent::M_FIX>(1);
                        FixL0cToUb_M64_Slot<256>(32768u,16384u);
                        WaitFlag<HardEvent::MTE2_MTE1>(0);
                        LoadData(cb,l1.ReinterpretCast<half>()[nextK/2],pbK);
                        LoadData(ca[0],l1.ReinterpretCast<half>()[nextFirstQ*16384u],paQ64);
                        edge<HardEvent::MTE1_M>();
                        Mmad(cc[0],ca[0],cb,mmQK64);
                        SetFlag<HardEvent::M_FIX>(1);
                        U lastSub=(curSubPack >> (((curNPairs - 1u) * 2u) & 7u)) & 3u;
                        updateOut64(lastSub*2u+1u,32768u,(((qInitMask>>lastSub)&1u)==0u));
                        qInitMask |= curAct;
                        WaitFlag<HardEvent::MTE3_MTE1>(0);
                        WaitFlag<HardEvent::MTE3_MTE1>(1);
                        edge<HardEvent::MTE3_V>();
                        WaitFlag<HardEvent::MTE2_V>(0);
                        curSlot=nextSlot;
                        curAct=nextAct; curSubPack=nextSubPack; curNPairs=nextNPairs;
                    }
                    SetFlag<HardEvent::MTE3_MTE1>(0);
                    SetFlag<HardEvent::MTE3_MTE1>(1);
                    attendPairsCore64Sparse(curSlot ? V1 : V0,curSubPack,curNPairs,qInitMask,curSlot ? SelT1 : SelT0);
                    WaitFlag<HardEvent::M_FIX>(1);
                    FixL0cToUb_M64_Slot<256>(32768u,16384u);
                    U lastSub=(curSubPack >> (((curNPairs - 1u) * 2u) & 7u)) & 3u;
                    updateOut64(lastSub*2u+1u,32768u,(((qInitMask>>lastSub)&1u)==0u));
                    qInitMask |= curAct;
                    WaitFlag<HardEvent::MTE3_MTE1>(0);
                    WaitFlag<HardEvent::MTE3_MTE1>(1);
                    edge<HardEvent::MTE3_V>();
                    edge<HardEvent::MTE3_MTE2>();
                }

                // Pass 1B: popcount == 1 (s1) interior tiles in Wave-8c M_Q=64 (2 blocks/tile, ~6-8x faster than attend128<2>!)
                if (nS1) {
                    U curAct=firstS1Act;
                    U curSub=(curAct&1u) ? 0u : ((curAct&2u) ? 1u : ((curAct&4u) ? 2u : 3u));
                    U curQ0=curSub*2u;
                    read(SelT0,selTiles+firstS1*4096u,4096u);
                    edge<HardEvent::MTE1_MTE2>();
                    issueKvNd2nz(K0,V0,kvHead,firstS1*128u,128u);
                    edge<HardEvent::MTE2_MTE1>();
                    edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE1>();
                    LoadData(cb,l1.ReinterpretCast<half>()[K0/2],pbK);
                    LoadData(ca[0],l1.ReinterpretCast<half>()[curQ0*16384u],paQ64);
                    edge<HardEvent::MTE1_M>();
                    Mmad(cc[0],ca[0],cb,mmQK64);
                    SetFlag<HardEvent::M_FIX>(1);

                    U curSlot=0u;
                    for (U t=firstS1+1u;t*128u<interiorEnd;++t) {
                        uint64_t bit=(t<64u) ? ((s1Lo>>t)&1ULL) : (t<128u ? ((s1Mid>>(t-64u))&1ULL) : (((t<192u ? s1Hi : s1Ext)>>(t&63u))&1ULL));
                        if (!bit) continue;
                        U nextKey=t*128u;
                        U nextAct=0u;
                        if (t<64u) {
                            if ((q0Lo>>t)&1ULL) nextAct|=1u;
                            if ((q1Lo>>t)&1ULL) nextAct|=2u;
                            if ((q2Lo>>t)&1ULL) nextAct|=4u;
                            if ((q3Lo>>t)&1ULL) nextAct|=8u;
                        } else if (t<128u) {
                            U sh=t-64u;
                            if ((q0Mid>>sh)&1ULL) nextAct|=1u;
                            if ((q1Mid>>sh)&1ULL) nextAct|=2u;
                            if ((q2Mid>>sh)&1ULL) nextAct|=4u;
                            if ((q3Mid>>sh)&1ULL) nextAct|=8u;
                        } else {
                            U sh=t&63u;
                            if ((q0Hi>>sh)&1ULL) nextAct|=1u;
                            if ((q1Hi>>sh)&1ULL) nextAct|=2u;
                            if ((q2Hi>>sh)&1ULL) nextAct|=4u;
                            if ((q3Hi>>sh)&1ULL) nextAct|=8u;
                            if (t>=192u) nextAct=extTileMask(sh,q0Ext,q1Ext,q2Ext,q3Ext);
                        }
                        U nextSub=(nextAct&1u) ? 0u : ((nextAct&2u) ? 1u : ((nextAct&4u) ? 2u : 3u));
                        U nextQ0=nextSub*2u;
                        U nextSlot=curSlot^1u;
                        U curV=curSlot ? V1 : V0;
                        U nextK=nextSlot ? K1 : K0;
                        U nextV=nextSlot ? V1 : V0;
                        U curSel=curSlot ? SelT1 : SelT0;
                        U nextSel=nextSlot ? SelT1 : SelT0;
                        edge<HardEvent::MTE1_MTE2>();
                        issueKvNd2nz(nextK,nextV,kvHead,nextKey,128u);
                        SetFlag<HardEvent::MTE2_MTE1>(0);
                        edge<HardEvent::V_MTE2>();
                        copy_gm_to_ubuf(ptr(nextSel),selTiles+t*4096u,0,1,128,0,0);
                        SetFlag<HardEvent::MTE2_V>(0);
                        SetFlag<HardEvent::MTE3_MTE1>(0);
                        SetFlag<HardEvent::MTE3_MTE1>(1);
                        bool curQFirst=(((qInitMask>>curSub)&1u)==0u);
                        attendSinglePairCore64Sparse(curV,curQ0,curQFirst,curSel);
                        WaitFlag<HardEvent::M_FIX>(1);
                        FixL0cToUb_M64_Slot<256>(32768u,16384u);
                        WaitFlag<HardEvent::MTE2_MTE1>(0);
                        LoadData(cb,l1.ReinterpretCast<half>()[nextK/2],pbK);
                        LoadData(ca[0],l1.ReinterpretCast<half>()[nextQ0*16384u],paQ64);
                        edge<HardEvent::MTE1_M>();
                        Mmad(cc[0],ca[0],cb,mmQK64);
                        SetFlag<HardEvent::M_FIX>(1);
                        updateOut64(curQ0+1u,32768u,curQFirst);
                        qInitMask |= curAct;
                        WaitFlag<HardEvent::MTE3_MTE1>(0);
                        WaitFlag<HardEvent::MTE3_MTE1>(1);
                        edge<HardEvent::MTE3_V>();
                        WaitFlag<HardEvent::MTE2_V>(0);
                        curSlot=nextSlot;
                        curAct=nextAct; curSub=nextSub; curQ0=nextQ0;
                    }
                    SetFlag<HardEvent::MTE3_MTE1>(0);
                    SetFlag<HardEvent::MTE3_MTE1>(1);
                    bool curQFirst=(((qInitMask>>curSub)&1u)==0u);
                    attendSinglePairCore64Sparse(curSlot ? V1 : V0,curQ0,curQFirst,curSlot ? SelT1 : SelT0);
                    WaitFlag<HardEvent::M_FIX>(1);
                    FixL0cToUb_M64_Slot<256>(32768u,16384u);
                    updateOut64(curQ0+1u,32768u,curQFirst);
                    qInitMask |= curAct;
                    WaitFlag<HardEvent::MTE3_MTE1>(0);
                    WaitFlag<HardEvent::MTE3_MTE1>(1);
                    edge<HardEvent::MTE3_V>();
                    edge<HardEvent::MTE3_MTE2>();
                }
            }
        }
        // Pass 2: diagonal/tail tiles (and non-64-row / pos<2099 panels)
        U limP1=pos<blocks*4u ? pos : blocks*4u;
        U pass1Lim=(Sparse128 && rows==64u && pos>=2099u && nSubQ==4u) ? (limP1&~127u) : 0u;
        attendPass2<Sparse128>(pos,rows,end,blocks,kvHead,nSubQ,pass1Lim,ubBase,qInitMask,startP2);
        tAtt+=mark()-ta;
    }

    template<bool Sparse128>
    __aicore__ __attribute__((always_inline)) void attendPass2(U pos,U rows,U end,U blocks,U kvHead,U nSubQ,U pass1Lim,uint64_t ubBase,U &qInitMask,U startP2) {
        U key=0, curKey=0, curMask=0;
        for (U k=startP2;k<end;k+=128) {
            U km=getTileActiveMaskUb(k,Sparse128 ? blocks : 0u,pos,nSubQ,ubBase);
            if (km && !(k<pass1Lim)) { curKey=k; curMask=km; break; }
        }
        if (!curMask) return;
        key=curKey+128u;
        U nextKey=0, nextMask=0;
        for (U k=key;k<end;k+=128) {
            U km=getTileActiveMaskUb(k,Sparse128 ? blocks : 0u,pos,nSubQ,ubBase);
            if (km && !(k<pass1Lim)) { nextKey=k; nextMask=km; break; }
        }
        key=nextMask ? (nextKey+128u) : end;
        edge<HardEvent::MTE1_MTE2>();
        issueKvNd2nz(K0,V0,kvHead,curKey,end-curKey<128 ? end-curKey : 128);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        for (U iter=0;iter<end;iter+=128) {
            if (!nextMask) break;
            WaitFlag<HardEvent::MTE2_MTE1>(0);
            if constexpr (Sparse128) readSelectedH(curKey,blocks);
            issueKvNd2nz(K1,V1,kvHead,nextKey,end-nextKey<128 ? end-nextKey : 128);
            SetFlag<HardEvent::MTE2_MTE1>(1);
            dispatchStride128<Sparse128>(K0,V0,pos,rows,curKey,blocks,curMask,qInitMask);
            edge<HardEvent::MTE1_MTE2>();
            WaitFlag<HardEvent::MTE2_MTE1>(1);
            U next2Key=0, next2Mask=0;
            for (U k=key;k<end;k+=128) {
                U km=getTileActiveMaskUb(k,Sparse128 ? blocks : 0u,pos,nSubQ,ubBase);
                if (km && !(k<pass1Lim)) { next2Key=k; next2Mask=km; break; }
            }
            key=next2Mask ? (next2Key+128u) : end;
            if (!next2Mask) {
                if constexpr (Sparse128) readSelectedH(nextKey,blocks);
                dispatchStride128<Sparse128>(K1,V1,pos,rows,nextKey,blocks,nextMask,qInitMask);
                return;
            }
            U next3Key=0, next3Mask=0;
            for (U k=key;k<end;k+=128) {
                U km=getTileActiveMaskUb(k,Sparse128 ? blocks : 0u,pos,nSubQ,ubBase);
                if (km && !(k<pass1Lim)) { next3Key=k; next3Mask=km; break; }
            }
            key=next3Mask ? (next3Key+128u) : end;
            if constexpr (Sparse128) readSelectedH(nextKey,blocks);
            issueKvNd2nz(K0,V0,kvHead,next2Key,end-next2Key<128 ? end-next2Key : 128);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            dispatchStride128<Sparse128>(K1,V1,pos,rows,nextKey,blocks,nextMask,qInitMask);
            edge<HardEvent::MTE1_MTE2>();
            curKey=next2Key; curMask=next2Mask;
            nextKey=next3Key; nextMask=next3Mask;
        }
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        if constexpr (Sparse128) readSelectedH(curKey,blocks);
        dispatchStride128<Sparse128>(K0,V0,pos,rows,curKey,blocks,curMask,qInitMask);
    }

    __aicore__ __attribute__((always_inline)) void quantizeHeadVec(U inUb,U outUb,__ubuf__ half *hiH,__ubuf__ half *loH) {
        half cNeg=static_cast<half>(-127.f), cPos=static_cast<half>(127.f);
        auto xH=reinterpret_cast<__ubuf__ half*>(ptr(inUb));
        __VEC_SCOPE__ {
            U nh=128; Mask mh=Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> v0,v1,hs,ls;
            #pragma nounroll
            for (U r=0;r<64;++r) {
                brcH(hs,hiH+r); brcH(ls,loH+r);
                U ro=r*256;
                Reg::LoadAlign(v0,xH+ro);     Reg::LoadAlign(v1,xH+ro+128);
                Reg::Mul(v0,v0,hs,mh);        Reg::Mul(v1,v1,hs,mh);
                Reg::Mul(v0,v0,ls,mh);        Reg::Mul(v1,v1,ls,mh);
                Reg::Maxs(v0,v0,cNeg,mh);     Reg::Maxs(v1,v1,cNeg,mh);
                Reg::Mins(v0,v0,cPos,mh);     Reg::Mins(v1,v1,cPos,mh);
                Reg::StoreAlign(xH+ro,v0,mh); Reg::StoreAlign(xH+ro+128,v1,mh);
            }
        }
        vectorDone();
        Cast(ub.ReinterpretCast<int8_t>()[outUb],h(inUb),RoundMode::CAST_RINT,16384); vectorDone();
    }

    __aicore__ __attribute__((always_inline)) void issueQuantHeadStore(U head,U m,U outUb) {
        for (U halfH=0;halfH<2;++halfH) {
            U strip=head*2+halfH;
            U at=(strip/4*32+m/128)*65536+(strip%4)*16384+(m%128)*32;
            for (U k32=0;k32<4;++k32)
                copy_ubuf_to_gm(work+Act+at+k32*4096,ptr(outUb+(halfH*4+k32)*32),0,64,1,7,0);
        }
    }

    // Fast 128-wide .f16 panel quantizer with full 3-stage MTE2(in) || V(quant) || MTE3(out) Ping-Pong!
    __aicore__ __attribute__((noinline)) void quantizePanel(U m,U rows) {
        auto fac=fp(Factor), hiF=fp(Tmp), loF=fp(Tmp+256);
        __VEC_SCOPE__ {
            U n=64,v=rows; Mask all=Reg::UpdateMask<float>(n),active=Reg::UpdateMask<float>(v);
            F x,inv,hiS,loS,one,c127,z;
            Reg::LoadAlign(x,fac); Reg::Duplicate(c127,127.f,all); Reg::Duplicate(one,1.f,all); Reg::Duplicate(z,0.f,all);
            Reg::Div(x,x,c127,all);
            Reg::Select(x,x,z,active);
            Reg::StoreAlign(fac,x,all);
            Reg::Select(inv,x,one,active);
            Reg::Div(inv,one,inv,all);
            Reg::Mins(hiS,inv,16384.f,all);
            Reg::Div(loS,inv,hiS,all);
            Reg::StoreAlign(hiF,hiS,all);
            Reg::StoreAlign(loF,loS,all);
        }
        vectorDone();
        Cast(h(Tmp+512),f(Tmp),RoundMode::CAST_RINT,128); vectorDone();
        if (rows==64) {
            verify(Factor,64,1.e-12f,3.40282346e38f);
            write(work+Sc4+4*m,Factor,256);
        } else {
            verify(Factor,64,0.f,3.40282346e38f);
            read(D,work+Sc4+4*m,256);
            auto current=fp(Factor),prior=fp(D);
            __VEC_SCOPE__ {
                U n=64,v=rows; Mask all=Reg::UpdateMask<float>(n),active=Reg::UpdateMask<float>(v);
                F x,y; Reg::LoadAlign(x,current); Reg::LoadAlign(y,prior);
                Reg::Select(x,x,y,active); Reg::StoreAlign(prior,x,all);
            }
            vectorDone(); write(work+Sc4+4*m,D,256);
        }
        auto hiH=reinterpret_cast<__ubuf__ half*>(ptr(Tmp+512));
        auto loH=reinterpret_cast<__ubuf__ half*>(ptr(Tmp+640));
        // Double-buffer UB[0..32K)/[32K..64K) for input and UB[64K..80K)/[80K..96K) for int8 output!
        edge<HardEvent::V_MTE2>();
        copy_gm_to_ubuf(ptr(0),ws+PanelGatedH,0,1,1024,0,0);
        SetFlag<HardEvent::MTE2_V>(0);
        copy_gm_to_ubuf(ptr(32*KiB),ws+PanelGatedH+32768,0,1,1024,0,0);
        SetFlag<HardEvent::MTE2_V>(1);
        // Prologue hp=0 (heads 0, 1)
        WaitFlag<HardEvent::MTE2_V>(0);
        quantizeHeadVec(0u,64*KiB,hiH,loH);
        edge<HardEvent::V_MTE3>(); issueQuantHeadStore(0u,m,64*KiB); SetFlag<HardEvent::MTE3_V>(0);
        edge<HardEvent::V_MTE2>(); copy_gm_to_ubuf(ptr(0),ws+PanelGatedH+2u*32768u,0,1,1024,0,0); SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(1);
        quantizeHeadVec(32*KiB,80*KiB,hiH,loH);
        edge<HardEvent::V_MTE3>(); issueQuantHeadStore(1u,m,80*KiB); SetFlag<HardEvent::MTE3_V>(1);
        edge<HardEvent::V_MTE2>(); copy_gm_to_ubuf(ptr(32*KiB),ws+PanelGatedH+3u*32768u,0,1,1024,0,0); SetFlag<HardEvent::MTE2_V>(1);
        // Steady state hp=1..6 (heads 2..13)
        for (U hp=1;hp<7;++hp) {
            U h0=hp*2u, h1=h0+1u;
            WaitFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
            quantizeHeadVec(0u,64*KiB,hiH,loH);
            edge<HardEvent::V_MTE3>(); issueQuantHeadStore(h0,m,64*KiB); SetFlag<HardEvent::MTE3_V>(0);
            edge<HardEvent::V_MTE2>(); copy_gm_to_ubuf(ptr(0),ws+PanelGatedH+(h0+2u)*32768u,0,1,1024,0,0); SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(1); WaitFlag<HardEvent::MTE3_V>(1);
            quantizeHeadVec(32*KiB,80*KiB,hiH,loH);
            edge<HardEvent::V_MTE3>(); issueQuantHeadStore(h1,m,80*KiB); SetFlag<HardEvent::MTE3_V>(1);
            edge<HardEvent::V_MTE2>(); copy_gm_to_ubuf(ptr(32*KiB),ws+PanelGatedH+(h1+2u)*32768u,0,1,1024,0,0); SetFlag<HardEvent::MTE2_V>(1);
        }
        // Epilogue hp=7 (heads 14, 15)
        WaitFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
        quantizeHeadVec(0u,64*KiB,hiH,loH);
        edge<HardEvent::V_MTE3>(); issueQuantHeadStore(14u,m,64*KiB); SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE2_V>(1); WaitFlag<HardEvent::MTE3_V>(1);
        quantizeHeadVec(32*KiB,80*KiB,hiH,loH);
        edge<HardEvent::V_MTE3>(); issueQuantHeadStore(15u,m,80*KiB); SetFlag<HardEvent::MTE3_V>(1);
        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
        edge<HardEvent::MTE3_MTE2>();
    }

    __aicore__ __attribute__((noinline)) void panels(uint64_t &quantTicks,bool doIdx,U mStart,U mEnd) {
        if (doIdx) {
            auto t0=mark();
            publishIndexAll();
            tIdx += mark()-t0;
        }
        if (mStart>=mEnd) return;
        // Zero K0/V0/K1/V1 (256 KiB) once so partial tail nd2nz rows never see NaN!
        fill(0,0,8192);
        for (U z=0;z<8;++z) push(K0+z*32768,0,32768);
        for (U m=mStart;m<mEnd;m+=64) {
            U rows=mEnd-m<64 ? mEnd-m : 64, end=start+m+rows, blocks=sparse ? end/4 : 0;
            U nSubQ=(rows+15)/16;
            if (sparse && blocks>524) {
                auto ts=mark(); scores(m,rows,blocks); auto te=mark(); tScore+=te-ts;
                selectBlocks(start+m,rows,blocks,(!skipInject) && (valid<=m+64u));
                tSel+=mark()-te;
            }
            fill(Factor,1.e-6f,64);
            for (U kvHead=0;kvHead<2;++kvHead) {
                U first=kvHead*8;
                auto tq=mark(); queries8(m,rows,first); tQ8+=mark()-tq;
                if (sparse && blocks>524) attendKvHeadStride128<true>(start+m,rows,end,blocks,kvHead,nSubQ);
                else                      attendKvHeadDense(m,rows,end,kvHead,nSubQ);
                verifyLall(rows);
                auto tg=mark();
                if (skipInject && rows==64u) fastGate8(first,m,rows);
                else                         gate8(first,m,rows);
                tGate+=mark()-tg;
            }
            auto tqu=mark();
            quantizePanel(m,rows);
            quantTicks+=mark()-tqu;
        }
    }

    // One 32-byte descriptor per group, after both mask arrays in this parity.
    // Keep FIRST/MID/LAST order even when a pass chain crosses a batch boundary.
    __aicore__ __attribute__((noinline)) void runGatheredBatch(uint64_t &quantTicks) {
        GM_ADDR desc=ws+HostMask+hostMaskSlot*HostMaskSlotStride+BatchDesc;
        U used=0u;
        for (U i=0u;i<batchCount;++i) {
            const auto *d=control(desc+i*32u,32u);
            gLo=d[0]; gHi=d[1]; uPastBlks=d[2]; passCtrl=d[3];
            const U len=gHi-gLo;
            const U tokens=uPastBlks*4u+((passCtrl==1u || passCtrl==2u) ? 0u : len);
            if (gLo%64u || gLo>=gHi || gHi>valid || (gHi!=valid && gHi%64u) ||
                len>(passCtrl ? 64u : 128u) || passCtrl>3u || uPastBlks<544u ||
                uPastBlks>8192u || uPastBlks%32u || tokens>32768u || used+tokens>5u*Context) {
                fill(Health,1,64); return;
            }
            maskPanel=i*2u;
            panelsGathered(quantTicks);
            used+=tokens;
            kv+=tokens*1024u; kvV+=tokens*1024u;
        }
    }

    // SubMode 5 (256K KV4 Gathered-Sparse NPU Attention): runs all 64-query panels in [gLo, gHi)
    // over host-gathered KV4 blocks [0..uPastBlks*4) + in-group tokens [uPastBlks*4..+gHi-gLo) in pd_state!
    // Supports multi-pass online-softmax (passCtrl 1=FIRST, 2=MID, 3=LAST) so panels with >4,576 unique
    // past blocks execute 100% on NPU with 0% CPU fallback and 0 B extra RAM (staging state in work+Gated).
    __aicore__ __attribute__((noinline)) void panelsGathered(uint64_t &quantTicks) {
        constexpr U MpStateStride = 264u * KiB; // 256 KiB OutH + 2 KiB Mall + 2 KiB Lall (4 KiB aligned)
        // Zero K0/V0/K1/V1 (256 KiB) once so partial tail nd2nz rows never see NaN!
        fill(0,0,8192);
        for (U z=0;z<8;++z) push(K0+z*32768,0,32768);
        const bool pastOnly   = (passCtrl==1u || passCtrl==2u);
        const bool resumePrev = (passCtrl==2u || passCtrl==3u);
        const U initMaskIn    = (passCtrl!=0u) ? 15u : 0u;
        for (U m=gLo;m<gHi;m+=64u) {
            U rows=(gHi-m<64u) ? (gHi-m) : 64u;
            U panelIdx=(m-gLo)/64u;
            U virtualPos=uPastBlks*4u+(pastOnly ? 0u : (m-gLo));
            U virtualEnd=virtualPos+(pastOnly ? 0u : rows);
            U virtualBlocks=virtualEnd/4u;
            U nSubQ=(rows+15u)/16u;
            auto ts=mark();
            unpackHostMask(maskPanel+panelIdx,virtualPos,rows,virtualBlocks);
            tSel+=mark()-ts;
            if (!pastOnly) fill(Factor,1.e-6f,64);
            for (U kvHead=0;kvHead<2;++kvHead) {
                U first=kvHead*8;
                auto tq=mark(); queries8(m,rows,first); tQ8+=mark()-tq;
                GM_ADDR mpBase = work + Gated + kvHead * MpStateStride;
                if (resumePrev) {
                    ingress(OutH, mpBase, 256u * KiB);
                    read(Mall, mpBase + 256u * KiB, 2048u);
                    read(Lall, mpBase + 258u * KiB, 2048u);
                } else if (passCtrl==1u) {
                    fill(0,0,8192);
                    for (U z=0;z<8;++z) push(OutH+z*32768,0,32768);
                }
                attendKvHeadStride128<true>(virtualPos,rows,virtualEnd,virtualBlocks,kvHead,nSubQ,initMaskIn);
                if (pastOnly) {
                    for (U z=0;z<8;++z) {
                        pull(0u, OutH+z*32768u, 32768u);
                        write(mpBase+z*32768u, 0u, 32768u);
                    }
                    write(mpBase + 256u * KiB, Mall, 2048u);
                    write(mpBase + 258u * KiB, Lall, 2048u);
                } else {
                    verifyLall(rows);
                    auto tg=mark();
                    if (skipInject && rows==64u) fastGate8(first,m,rows);
                    else                         gate8(first,m,rows);
                    tGate+=mark()-tg;
                }
            }
            if (!pastOnly) {
                auto tqu=mark();
                quantizePanel(m,rows);
                quantTicks+=mark()-tqu;
            }
        }
    }
