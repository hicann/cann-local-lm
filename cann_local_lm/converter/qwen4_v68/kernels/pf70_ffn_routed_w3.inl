    // ========================================================================
    // Lossless t00574080 W3_G128_MTAIL Routed Expert Engine (opt0 == 3)
    // ========================================================================
    template<U S> __aicore__ inline void w3Mte1Sig() {
        if constexpr (S==0) SetFlag<HardEvent::MTE1_V>(2);
        else                SetFlag<HardEvent::MTE1_V>(3);
    }
    template<U S> __aicore__ inline void w3Mte1Wait() {
        if constexpr (S==0) WaitFlag<HardEvent::MTE1_V>(2);
        else                WaitFlag<HardEvent::MTE1_V>(3);
    }
    template<U S> __aicore__ inline void w3Vmte1Sig() {
        if constexpr (S==0) SetFlag<HardEvent::V_MTE1>(2);
        else                SetFlag<HardEvent::V_MTE1>(3);
    }
    template<U S> __aicore__ inline void w3Vmte1Wait() {
        if constexpr (S==0) WaitFlag<HardEvent::V_MTE1>(2);
        else                WaitFlag<HardEvent::V_MTE1>(3);
    }
    template<U S> __aicore__ inline void w3Mte3Sig() {
        if constexpr (S==0) SetFlag<HardEvent::MTE3_V>(2);
        else                SetFlag<HardEvent::MTE3_V>(3);
    }
    template<U S> __aicore__ inline void w3Mte3Wait() {
        if constexpr (S==0) WaitFlag<HardEvent::MTE3_V>(2);
        else                WaitFlag<HardEvent::MTE3_V>(3);
    }
    // Compact 4-iteration ping-pong L1->UB->VfUnpackW3->L1 (4x smaller .text, 100% unconditional event balance!):
    template<U RawSlot=0,bool CenterS4=false>
    __aicore__ inline void w3UnpackFromL1() {
        constexpr U rawBase=w3RawSlotOff<RawSlot>();
        edge<HardEvent::V_MTE1>();
        edge<HardEvent::MTE1_MTE3>();
        copy_cbuf_to_ubuf(ptr(0),cache(rawBase),0,1,W3Half/32,0,0);
        w3Mte1Sig<0>();
        w3Vmte1Sig<1>();
        w3Mte3Sig<0>();
        w3Mte3Sig<1>();
        #pragma nounroll
        for (U p=0;p<4;++p) {
            U h0=p*2u, h1=h0+1u;
            w3Vmte1Wait<1>();
            copy_cbuf_to_ubuf(ptr(W3Half),cache(rawBase+h1*W3Half),0,1,W3Half/32,0,0);
            w3Mte1Sig<1>();
            w3Mte1Wait<0>();
            w3Mte3Wait<0>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            VfUnpackW3_32K_2S<CenterS4>(ptr(2*W3Half),ptr(0),reinterpret_cast<Halves>(ptr(ScBatchUb+h0*1024)));
#endif
            w3Vmte1Sig<0>();
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
            copy_ubuf_to_cbuf(cache(W3S4L1+h0*32768),ptr(2*W3Half),0,1,1024,0,0);
            w3Mte3Sig<0>();

            w3Vmte1Wait<0>();
            if (p<3) copy_cbuf_to_ubuf(ptr(0),cache(rawBase+(h1+1u)*W3Half),0,1,W3Half/32,0,0);
            w3Mte1Sig<0>();
            w3Mte1Wait<1>();
            w3Mte3Wait<1>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            VfUnpackW3_32K_2S<CenterS4>(ptr(2*W3Half+32768),ptr(W3Half),reinterpret_cast<Halves>(ptr(ScBatchUb+h1*1024)));
#endif
            w3Vmte1Sig<1>();
            SetFlag<HardEvent::V_MTE3>(3); WaitFlag<HardEvent::V_MTE3>(3);
            copy_ubuf_to_cbuf(cache(W3S4L1+h1*32768),ptr(2*W3Half+32768),0,1,1024,0,0);
            w3Mte3Sig<1>();
        }
        // Raw L1 is free after the last input copy. Only the S4 consumer
        // needs to wait for the two outstanding UB -> L1 writes.
        edge<HardEvent::MTE1_MTE2>();
        w3Mte1Wait<0>();
        w3Vmte1Wait<1>();
        w3Mte3Wait<0>();
        w3Mte3Wait<1>();
        edge<HardEvent::MTE3_MTE1>();
    }
    template<U S> __aicore__ inline void w3Mte2Sig() {
        if constexpr (S==0) SetFlag<HardEvent::MTE2_V>(2);
        else                SetFlag<HardEvent::MTE2_V>(3);
    }
    template<U S> __aicore__ inline void w3Mte2Wait() {
        if constexpr (S==0) WaitFlag<HardEvent::MTE2_V>(2);
        else                WaitFlag<HardEvent::MTE2_V>(3);
    }
    template<U S> __aicore__ inline void w3Vmte2Sig() {
        if constexpr (S==0) SetFlag<HardEvent::V_MTE2>(2);
        else                SetFlag<HardEvent::V_MTE2>(3);
    }
    template<U S> __aicore__ inline void w3Vmte2Wait() {
        if constexpr (S==0) WaitFlag<HardEvent::V_MTE2>(2);
        else                WaitFlag<HardEvent::V_MTE2>(3);
    }
    // Compact 4-iteration 3-Pipe DirectUb W3->s4 Unpack: MTE2(25.6K GM->UB) || VfUnpackW3 || MTE3(32K UB->L1)!
    template<bool CenterS4=false>
    __aicore__ inline void w3UnpackDirectUb(GM_ADDR rawGm) {
        edge<HardEvent::V_MTE2>();
        edge<HardEvent::MTE1_MTE3>();
        copy_gm_to_ubuf(ptr(0),rawGm,0,1,W3Half/32,0,0);
        w3Mte2Sig<0>();
        w3Vmte2Sig<1>();
        w3Mte3Sig<0>();
        w3Mte3Sig<1>();
        #pragma nounroll
        for (U p=0;p<4;++p) {
            U h0=p*2u, h1=h0+1u;
            w3Vmte2Wait<1>();
            copy_gm_to_ubuf(ptr(W3Half),rawGm+h1*W3Half,0,1,W3Half/32,0,0);
            w3Mte2Sig<1>();
            w3Mte2Wait<0>();
            w3Mte3Wait<0>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            VfUnpackW3_32K_2S<CenterS4>(ptr(2*W3Half),ptr(0),reinterpret_cast<Halves>(ptr(ScBatchUb+h0*1024)));
#endif
            w3Vmte2Sig<0>();
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
            copy_ubuf_to_cbuf(cache(W3S4L1+h0*32768),ptr(2*W3Half),0,1,1024,0,0);
            w3Mte3Sig<0>();

            w3Vmte2Wait<0>();
            if (p<3) copy_gm_to_ubuf(ptr(0),rawGm+(h1+1u)*W3Half,0,1,W3Half/32,0,0);
            w3Mte2Sig<0>();
            w3Mte2Wait<1>();
            w3Mte3Wait<1>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            VfUnpackW3_32K_2S<CenterS4>(ptr(2*W3Half+32768),ptr(W3Half),reinterpret_cast<Halves>(ptr(ScBatchUb+h1*1024)));
#endif
            w3Vmte2Sig<1>();
            SetFlag<HardEvent::V_MTE3>(3); WaitFlag<HardEvent::V_MTE3>(3);
            copy_ubuf_to_cbuf(cache(W3S4L1+h1*32768),ptr(2*W3Half+32768),0,1,1024,0,0);
            w3Mte3Sig<1>();
        }
        w3Mte2Wait<0>();
        w3Vmte2Wait<1>();
        w3Mte3Wait<0>();
        w3Mte3Wait<1>();
        edge<HardEvent::MTE3_MTE1>();
    }
    // Build [K=1024, N=16] INT8 FRACTAL_ZN ([K/32=32, N/16=1, N0=16, K0=32]) diagonal-1s matrix (16 KiB) at W3OnesL1!
    // Group g in 0..7 owns k32 = g*4..g*4+3 -> column n0 = g (first 8 KiB is also exact K=512 g=0..3 for w3ComputeGsumActCube!)
    __aicore__ __attribute__((noinline)) void w3BuildOnesL1() {
        fill(0,0.f,4096);
        auto u=ub.ReinterpretCast<U>();
        for (U g=0;g<8;++g)
            for (U k=0;k<4;++k)
                Duplicate(u[(g*4+k)*128+g*8],0x01010101u,8);
        vectorDone();
        push(W3OnesL1,0,16384);
    }
    // Wave-7b 2x-Faster K=1024 Cube MMAD.s8 G128 activation sum: ONLY 2x Mmad(64, 1024, 16) + 2x FIX + 2x V_MTE1(7)!
    template<bool LoadOnes=true>
    __aicore__ inline void w3ComputeGsumIn(U actL1,U dstGsumL1,U H) {
        U pitch16=H/16, spanBytes=H*512;
        auto ca=reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        auto cb=reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        auto caI8=a.ReinterpretCast<int8_t>();
        auto cbI8=b.ReinterpretCast<int8_t>();
        auto ccI32=c.ReinterpretCast<int32_t>();
        edge<HardEvent::V_MTE1>();
        if constexpr (LoadOnes) load_cbuf_to_cb(cb,cache(W3OnesL1),0,32,1,0,0,inc);
        for (U pair=0;pair<2;++pair) {
            if (pair>0) edge<HardEvent::V_MTE1>();
            for (U sp=0;sp<2;++sp) {
                U pan=actL1+(pair*2+sp)*spanBytes;
                load_cbuf_to_ca(ca+0*16384+sp*8192,cache(pan+0*512),0,16,pitch16,0,0,inc);
                if (pitch16>=2) load_cbuf_to_ca(ca+1*16384+sp*8192,cache(pan+1*512),0,16,pitch16,0,0,inc);
                if (pitch16>=3) load_cbuf_to_ca(ca+2*16384+sp*8192,cache(pan+2*512),0,16,pitch16,0,0,inc);
                if (pitch16>=4) load_cbuf_to_ca(ca+3*16384+sp*8192,cache(pan+3*512),0,16,pitch16,0,0,inc);
            }
            edge<HardEvent::MTE1_M>();
            MmadParams mm{}; mm.m=64; mm.k=1024; mm.n=16; mm.cmatrixInitVal=true;
            Mmad(ccI32,caI8,cbI8,mm);
            SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
            set_fpc(0ULL);
            copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(32*KiB+pair*2048)),
                                 reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()),
                                 0,16,64,16,64,0,0,10,0,false,true,0ULL,0,false,false,0,false,false,false,false);
            edge<HardEvent::FIX_M>();
            set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0);
            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        }
        Muls(h(32*KiB),h(32*KiB),static_cast<half>(32.0f),2048); vectorDone();
        auto s32=reinterpret_cast<__ubuf__ int32_t*>(ptr(32*KiB));
        auto d32=reinterpret_cast<__ubuf__ int32_t*>(ptr(40*KiB));
        U nR8=H/8;
        __VEC_SCOPE__ {
            U c64=64u; Mask m64=Reg::UpdateMask<int32_t>(c64);
            I lane,row,col,halfSel,cInH,m7,m3,idx,v;
            Reg::Arange<int32_t>(lane,0);
            Reg::ShiftRights(row,lane,int16_t(3),m64);
            Reg::Duplicate(m7,7,m64); Reg::And(col,lane,m7,m64);
            Reg::ShiftRights(halfSel,col,int16_t(2),m64);
            Reg::Duplicate(m3,3,m64); Reg::And(cInH,col,m3,m64);
            Reg::Muls(halfSel,halfSel,512,m64);
            Reg::Muls(row,row,8,m64);
            Reg::Add(idx,halfSel,row,m64); Reg::Add(idx,idx,cInH,m64);
            #pragma nounroll
            for (U r8=0;r8<nR8;++r8) {
                Reg::Gather(v,s32+r8*64,(Index&)idx,m64);
                Reg::StoreAlign(d32+r8*64,v,m64);
            }
        }
        vectorDone();
        push(dstGsumL1,40*KiB,H*32);
    }
    template<bool LoadOnes>
    __aicore__ inline void w3GsumInCubeOnly(U actL1,U dstUb,U H) {
        U pitch16=H/16u, spanBytes=H*512u;
        auto ca=reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        auto cb=reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        auto caI8=a.ReinterpretCast<int8_t>();
        auto cbI8=b.ReinterpretCast<int8_t>();
        auto ccI32=c.ReinterpretCast<int32_t>();
        edge<HardEvent::V_MTE1>();
        if constexpr (LoadOnes) load_cbuf_to_cb(cb,cache(W3OnesL1),0,32,1,0,0,inc);
        for (U pair=0;pair<2;++pair) {
            if (pair>0) edge<HardEvent::V_MTE1>();
            for (U sp=0;sp<2;++sp) {
                U pan=actL1+(pair*2+sp)*spanBytes;
                load_cbuf_to_ca(ca+0*16384+sp*8192,cache(pan+0*512),0,16,pitch16,0,0,inc);
                if (pitch16>=2) load_cbuf_to_ca(ca+1*16384+sp*8192,cache(pan+1*512),0,16,pitch16,0,0,inc);
                if (pitch16>=3) load_cbuf_to_ca(ca+2*16384+sp*8192,cache(pan+2*512),0,16,pitch16,0,0,inc);
                if (pitch16>=4) load_cbuf_to_ca(ca+3*16384+sp*8192,cache(pan+3*512),0,16,pitch16,0,0,inc);
            }
            edge<HardEvent::MTE1_M>();
            MmadParams mm{}; mm.m=64; mm.k=1024; mm.n=16; mm.cmatrixInitVal=true;
            Mmad(ccI32,caI8,cbI8,mm);
            SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
            set_fpc(0ULL);
            copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(dstUb+pair*2048u)),
                                 reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()),
                                 0,16,64,16,64,0,0,10,0,false,true,0ULL,0,false,false,0,false,false,false,false);
            edge<HardEvent::FIX_M>();
            set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0);
            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        }
    }
    // Batched K=1024 Cube MMAD.s8 G128 activation sum for extent<=224 (1x W3OnesL1 load, 1x Muls, 1x Gather, 1x L1 push!):
    __aicore__ inline void w3ComputeGsumInBatch(U actL1Base,U dstGsumL1,U extent) {
        U full=extent&~63u, tail=extent-full;
        U nSlabs=full/64u+(tail ? 1u : 0u);
        w3GsumInCubeOnly<true>(actL1Base,32*KiB,64u);
        for (U off=64u;off<full;off+=64u) w3GsumInCubeOnly<false>(actL1Base+off*2048u,32*KiB+(off/64u)*4096u,64u);
        if (tail) w3GsumInCubeOnly<false>(actL1Base+full*2048u,32*KiB+(full/64u)*4096u,tail);
        Muls(h(32*KiB),h(32*KiB),static_cast<half>(32.0f),nSlabs*2048u); vectorDone();
        auto s32=reinterpret_cast<__ubuf__ int32_t*>(ptr(32*KiB));
        auto d32=reinterpret_cast<__ubuf__ int32_t*>(ptr(48*KiB));
        U nR8=extent/8u;
        __VEC_SCOPE__ {
            U c64=64u; Mask m64=Reg::UpdateMask<int32_t>(c64);
            I lane,row,col,halfSel,cInH,m7,m3,idx,v;
            Reg::Arange<int32_t>(lane,0);
            Reg::ShiftRights(row,lane,int16_t(3),m64);
            Reg::Duplicate(m7,7,m64); Reg::And(col,lane,m7,m64);
            Reg::ShiftRights(halfSel,col,int16_t(2),m64);
            Reg::Duplicate(m3,3,m64); Reg::And(cInH,col,m3,m64);
            Reg::Muls(halfSel,halfSel,512,m64);
            Reg::Muls(row,row,8,m64);
            Reg::Add(idx,halfSel,row,m64); Reg::Add(idx,idx,cInH,m64);
            #pragma nounroll
            for (U r8=0;r8<nR8;++r8) {
                U sOff=(r8>>3u)*1024u+(r8&7u)*64u;
                Reg::Gather(v,s32+sOff,(Index&)idx,m64);
                Reg::StoreAlign(d32+r8*64u,v,m64);
            }
        }
        vectorDone();
        push(dstGsumL1,48*KiB,extent*32u);
    }
    // Compile-time MPad Cube MMAD.s8 G128 activation sum for K=512 (Act -> M_Down): 70x less PIPE_V work than Vec!
    template<bool LoadOnes=true>
    __aicore__ inline void w3ComputeGsumActCube(U actL1,U dstGsumL1,U H) {
        U pitch16=H/16;
        auto ca=reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        auto cb=reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        auto caI8=a.ReinterpretCast<int8_t>();
        auto cbI8=b.ReinterpretCast<int8_t>();
        auto ccI32=c.ReinterpretCast<int32_t>();
        edge<HardEvent::V_MTE1>();
        if constexpr (LoadOnes) load_cbuf_to_cb(cb,cache(W3OnesL1),0,16,1,0,0,inc);
        load_cbuf_to_ca(ca+0*8192,cache(actL1+0*512),0,16,pitch16,0,0,inc);
        if (pitch16>=2) load_cbuf_to_ca(ca+1*8192,cache(actL1+1*512),0,16,pitch16,0,0,inc);
        if (pitch16>=3) load_cbuf_to_ca(ca+2*8192,cache(actL1+2*512),0,16,pitch16,0,0,inc);
        if (pitch16>=4) load_cbuf_to_ca(ca+3*8192,cache(actL1+3*512),0,16,pitch16,0,0,inc);
        edge<HardEvent::MTE1_M>();
        MmadParams mm{}; mm.m=64; mm.k=512; mm.n=16; mm.cmatrixInitVal=true;
        Mmad(ccI32,caI8,cbI8,mm);
        SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(0)),reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()),
                             0,16,64,16,64,0,0,10,0,false,true,0ULL,0,false,false,0,false,false,false,false);
        edge<HardEvent::FIX_M>();
        set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        Muls(h(0),h(0),static_cast<half>(32.0f),1024); vectorDone();
        push(dstGsumL1,0,H*32);
    }
    template<U MPad,bool WaitPrevMte3=false>
    __aicore__ inline void w3InitMGateUp(U gsumL1,U mTileL1) {
        edge<HardEvent::V_MTE1>();
        auto caH=a.ReinterpretCast<half>();
        auto cbH=b.ReinterpretCast<half>();
        auto ccH=c.ReinterpretCast<half>();
        LoadData2DParams p{}; p.srcStride=1; p.repeatTimes=MPad/16;
        LoadData(caH,l1.ReinterpretCast<half>()[gsumL1/2],p);
        p.repeatTimes=16;
        LoadData(cbH,l1.ReinterpretCast<half>()[mTileL1/2],p);
        edge<HardEvent::MTE1_M>();
        MmadParams mm{}; mm.m=MPad; mm.k=16; mm.n=256; mm.cmatrixInitVal=true;
        Mmad(ccH,caH,cbH,mm);
        SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
        if constexpr (WaitPrevMte3) {
            downOutDrain<0>();
            edgeVFix();
        }
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(0)),reinterpret_cast<__cc__ half*>(c.GetPhyAddr()),
                             0,256,MPad,256,MPad,0,0,0ULL,0,false,true,0ULL,0,false,false,0,false,false,false,false);
        edge<HardEvent::FIX_M>();
        set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
    }
    template<U H,U MPad>
    __aicore__ inline void w3AddMGateUpAndScale(U gsumL1,U mTileL1,U rowScHOff) {
        edge<HardEvent::V_MTE1>();
        auto caH=a.ReinterpretCast<half>();
        auto cbH=b.ReinterpretCast<half>();
        auto ccH=c.ReinterpretCast<half>();
        LoadData2DParams p{}; p.srcStride=1; p.repeatTimes=MPad/16;
        LoadData(caH,l1.ReinterpretCast<half>()[gsumL1/2],p);
        p.repeatTimes=16;
        LoadData(cbH,l1.ReinterpretCast<half>()[mTileL1/2],p);
        edge<HardEvent::MTE1_M>();
        MmadParams mm{}; mm.m=MPad; mm.k=16; mm.n=256; mm.cmatrixInitVal=true;
        Mmad(ccH,caH,cbH,mm);
        SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(32*KiB)),reinterpret_cast<__cc__ half*>(c.GetPhyAddr()),
                             0,256,MPad,256,MPad,0,0,0ULL,0,false,true,0ULL,0,false,false,0,false,false,false,false);
        edge<HardEvent::FIX_M>();
        set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        auto accH=reinterpret_cast<Halves>(ptr(0));
        auto mtH=reinterpret_cast<Halves>(ptr(32*KiB));
        auto rsc=reinterpret_cast<Halves>(ptr(rowScHOff));
        __VEC_SCOPE__ {
            U c128=128u; Mask m128=Reg::UpdateMask<half>(c128);
            Reg::RegTensor<half> a0,a1,m0,m1,rs;
            #pragma nounroll
            for (U r=0;r<H;++r) {
                U o=r*256;
                Reg::LoadAlign<half,Reg::LoadDist::DIST_BRC_B16>(rs,rsc+r);
                Reg::LoadAlign(a0,accH+o);     Reg::LoadAlign(m0,mtH+o);     Reg::Add(a0,a0,m0,m128); Reg::Mul(a0,a0,rs,m128); Reg::StoreAlign(accH+o,a0,m128);
                Reg::LoadAlign(a1,accH+o+128); Reg::LoadAlign(m1,mtH+o+128); Reg::Add(a1,a1,m1,m128); Reg::Mul(a1,a1,rs,m128); Reg::StoreAlign(accH+o+128,a1,m128);
            }
        }
        vectorDone();
    }
    // Two 32 KiB K256 transfers per span. Unlike the sparse probe, dense
    // rows need no diagonal zeros: issue two independent G128 MADs per half.
    // M48 keeps both halves resident for rows 32..47 (one B load, not two).
    template<U H,U G>
    __aicore__ inline void w3GuMadGroup() {
        auto xa=reinterpret_cast<__ca__ int8_t*>(a.GetPhyAddr());
        auto yb=reinterpret_cast<__cb__ int8_t*>(b.GetPhyAddr());
        auto cc=reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        mad_s8s4(cc+G*H*256,xa+G*H*128,yb+G*16384,0,H,128,256,0,false,false,true);
        SetFlag<HardEvent::M_FIX>(G);
    }
    template<U H,U G>
    __aicore__ inline void w3GuFixGroup() {
        auto cc=reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        auto fx=reinterpret_cast<Halves>(ptr(32*KiB));
        WaitFlag<HardEvent::M_FIX>(G);
        copy_matrix_cc_to_ub(fx+G*H*256,cc+G*H*256,0,256,H,256,H,0,0,10,0,false,true,0ULL,0,false,false,0,false,false,false,false);
        if constexpr (G==3) edge<HardEvent::FIX_M>();
        set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
    }
    template<U Height>
    __aicore__ inline void w3GuLaunchSpan(U panel,U wb) {
        static_assert(Height==16 || Height==48);
        constexpr U H=Height==16 ? 16 : 32, pitch=Height/16;
        auto ca=reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        auto cb=reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        for (U g=0;g<4;++g) {
            for (U r=0;r<H/16;++r)
                load_cbuf_to_ca(ca+g*H*128+r*2048,cache(panel+(g*4*pitch+r)*512),0,4,pitch,0,0,inc);
            if constexpr (Height==48)
                load_cbuf_to_ca(ca+16384+g*2048,cache(panel+(g*4*pitch+2)*512),0,4,pitch,0,0,inc);
        }
        load_cbuf_to_cb(cb,cache(wb),0,64,1,0,0,inc);
        SetFlag<HardEvent::MTE1_M>(0);
        load_cbuf_to_cb(cb+32768,cache(wb+32768),0,64,1,0,0,inc);
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::MTE1_M>(0);
        w3GuMadGroup<H,0>(); w3GuMadGroup<H,1>();
        WaitFlag<HardEvent::MTE1_M>(1);
        w3GuMadGroup<H,2>(); w3GuMadGroup<H,3>();
    }
    template<U Height,bool Last>
    __aicore__ inline void w3GuSpan(U actL1,U rowScUb,U ks) {
        constexpr U H=Height==16 ? 16 : 32;
        set_fpc(0ULL);
        w3GuFixGroup<H,0>(); w3GuFixGroup<H,1>();
        w3GuFixGroup<H,2>(); w3GuFixGroup<H,3>();
        if constexpr (Height==48) {
            symW4Fire4M16<0>(16384);
            symW4Vec<32,false,Last>(ScBatchUb+ks*2048,rowScUb,0,0);
            edgeVFix();
            symW4DrainFix<16>();
        }
        if constexpr (!Last) w3GuLaunchSpan<Height>(actL1+(ks+1)*Height*512,(ks+1)*65536);
        constexpr U off=(Height-16)*512;
        symW4Vec<16,false,Last>(ScBatchUb+ks*2048,rowScUb+(Height-16)*2,off,off);
        if constexpr (!Last) edgeVFix();
    }
    template<U height,bool FuseSwigluL1=false,bool FuseSwigluGm=false>
    __aicore__ inline void guTileW3(U actL1,U gsumL1,U mTileL1,U dstL1OrGm,bool toGm,U rowScUb=ScaleH) {
        w3InitMGateUp<(height<=32 ? 32 : 64),false>(gsumL1,mTileL1);
        if constexpr (height==64) {
            gu4GrpLoop64<false,false,false,131072u,true,false,FuseSwigluL1>(actL1,0,ScBatchUb,rowScUb,nullptr,dstL1OrGm);
        } else if constexpr (height==32) {
            gu4GrpKsSpan32<0,131072u,true,false>(actL1,0,ScBatchUb,rowScUb);
        } else {
            w3GuLaunchSpan<height>(actL1,0);
            #pragma nounroll
            for (U ks=0;ks<3;++ks) w3GuSpan<height,false>(actL1,rowScUb,ks);
            w3GuSpan<height,true>(actL1,rowScUb,3);
        }
        if constexpr (FuseSwigluL1) {
            if constexpr (height!=64) pull(32*KiB,dstL1OrGm,height*512);
            swigluHalf256<height>(32*KiB,0);
            push(dstL1OrGm,0,height*512);
        } else if constexpr (FuseSwigluGm) {
            read(32*KiB,work+dstL1OrGm,height*512);
            swigluHalf256<height>(32*KiB,0);
            writeNoMte2(work+dstL1OrGm,0,height*512);
        } else {
            if (toGm) writeNoMte2(work+dstL1OrGm,0,height*512);
            else push(dstL1OrGm,0,height*512);
        }
    }
    template<bool WaitPrevMte3,bool FuseSwigluGm=false>
    __aicore__ inline void guTile64AsyncGmW3(U actL1,U gsumL1,U mTileL1,U dstGm,U rowScUb=ScaleH) {
        w3InitMGateUp<64,WaitPrevMte3>(gsumL1,mTileL1);
        gu4GrpLoop64<false,false,true,131072u,true,false,false,FuseSwigluGm>(actL1,0,ScBatchUb,rowScUb,work+dstGm);
    }
    // 4-Pipe Overlapped Fused W3 Down for height=16/32/48 (identical overlap to SymW4 downStepSmall/down4GrpStepRec!):
    template<U H,U pitch16,U NtLoc>
    __aicore__ inline void downStepSmallW3(U actL1,U first,U ntBase,U mTailL1,GM_ADDR outBase) {
        constexpr U Slot=NtLoc&1u;
        if constexpr (NtLoc==0) symW4LaunchCube<H>(actL1,pitch16,0,0,true,true);
        symW4DrainFix<H>();
        if constexpr (NtLoc<3) symW4LaunchCube<H>(actL1,pitch16,0,(NtLoc+1)*65536u,true,false);
        pull(W3MDownUb,mTailL1+32768u+(ntBase+NtLoc)*2048u,2048);
        w3ShiftMDownInUb(W3MDownUb,ScBatchUb+NtLoc*2048,1024);
        if constexpr (NtLoc>=2) downOutDrain<Slot>();
        tail108<H>(ScBatchUb+NtLoc*2048,W3MDownUb,W3GsumActUb,ScaleH,Slot*16*KiB,32*KiB);
        downOutIssue<Slot>(outBase+first*4096+(ntBase+NtLoc)*512,H);
        if constexpr (NtLoc<3) edgeVFix();
        else { downOutDrain<0>(); downOutDrain<1>(); }
    }
    template<U NtLoc>
    __aicore__ inline void downStep48W3(U actL1,U first,U ntBase,U mTailL1,GM_ADDR outBase) {
        if constexpr (NtLoc==0) symW4LaunchCube<32>(actL1,3,0,0,true,true);
        symW4DrainFix<32>();
        symW4LaunchCube<16>(actL1,3,2,0,false,false);
        pull(W3MDownUb,mTailL1+32768u+(ntBase+NtLoc)*2048u,2048);
        w3ShiftMDownInUb(W3MDownUb,ScBatchUb+NtLoc*2048,1024);
        if constexpr (NtLoc>0) downOutDrain<0>();
        tail108<32>(ScBatchUb+NtLoc*2048,W3MDownUb,W3GsumActUb,ScaleH,0,32*KiB);
        downOutIssue<0>(outBase+first*4096+(ntBase+NtLoc)*512,32);
        edgeVFix();

        symW4DrainFix<16>();
        if constexpr (NtLoc<3) symW4LaunchCube<32>(actL1,3,0,(NtLoc+1)*65536u,true,false);
        if constexpr (NtLoc>0) downOutDrain<1>();
        tail108<16>(ScBatchUb+NtLoc*2048,W3MDownUb,W3GsumActUb+1024,ScaleH+64,16*KiB,32*KiB);
        downOutIssue<1>(outBase+(first+32)*4096+(ntBase+NtLoc)*512,16);
        if constexpr (NtLoc<3) edgeVFix();
        else { downOutDrain<0>(); downOutDrain<1>(); }
    }
    template<U height>
    __aicore__ inline void downHalfTileW3(U actL1,U first,U ntBase,U mTailL1=R64W3_MTail,U gsumL1=R64W3_Gsum) {
        GM_ADDR outBase=work+(fnBankMiB+16*opt1)*MiB;
        pull(W3GsumActUb,gsumL1,height*32);
        if constexpr (height==16) {
            downStepSmallW3<16,1,0>(actL1,first,ntBase,mTailL1,outBase);
            downStepSmallW3<16,1,1>(actL1,first,ntBase,mTailL1,outBase);
            downStepSmallW3<16,1,2>(actL1,first,ntBase,mTailL1,outBase);
            downStepSmallW3<16,1,3>(actL1,first,ntBase,mTailL1,outBase);
        } else if constexpr (height==32) {
            auto ca=reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
            edge<HardEvent::V_MTE1>();
            for (U sub=0;sub<2;++sub)
                for (U g=0;g<4;++g)
                    load_cbuf_to_ca(ca+(sub*4+g)*2048,cache(actL1+(g*8+sub)*512),0,4,2,0,0,inc);
            for (U ntLoc=0;ntLoc<4;++ntLoc) {
                pull(W3MDownUb,mTailL1+32768u+(ntBase+ntLoc)*2048u,2048);
                w3ShiftMDownInUb(W3MDownUb,ScBatchUb+ntLoc*2048,1024);
                if (ntLoc>0) edge<HardEvent::V_MTE1>();
                symW4LoadB(ntLoc*65536u);
                edge<HardEvent::MTE1_M>();
                down4GrpStepRec<0,2,true>(ScBatchUb+ntLoc*2048,ScaleH,outBase+first*4096+(ntBase+ntLoc)*512,W3MDownUb,W3GsumActUb);
            }
        } else {
            downStep48W3<0>(actL1,first,ntBase,mTailL1,outBase); downStep48W3<1>(actL1,first,ntBase,mTailL1,outBase);
            downStep48W3<2>(actL1,first,ntBase,mTailL1,outBase); downStep48W3<3>(actL1,first,ntBase,mTailL1,outBase);
        }
    }
    __aicore__ inline void w3ComputeGsumActAll(U actL1Base,U cLen,U gsumL1Base=W3GsumL1) {
        U full=cLen&~63u, tail=cLen-full;
        if (full) {
            w3ComputeGsumActCube<true>(actL1Base,gsumL1Base,64);
            for (U off=64;off<full;off+=64) w3ComputeGsumActCube<false>(actL1Base+off*512,gsumL1Base+off*32,64);
            if (tail) w3ComputeGsumActCube<false>(actL1Base+full*512,gsumL1Base+full*32,tail);
        } else if (tail) {
            w3ComputeGsumActCube<true>(actL1Base,gsumL1Base,tail);
        }
    }
    // Paired (Nt=0->2, Nt=1->3) Dual-Slot W3Raw0/1 Ping-Pong routedTileW3 (extent <= 64):
    // Hides RI + W3Raw0 + MTail async on MTE2, in-UB SwiGLU + 64-row quantSwigluPairL1!
    template<U height,U CurSlot,U NextSlot,bool FuseSwiglu>
    __aicore__ inline void routedW3GuStep(U base,U nt,U nextChunk,U dstL1) {
        w3RawWait<CurSlot>();
        w3RawPrefetch<NextSlot>(bank+base+nextChunk*W3Chunk);
        w3UnpackFromL1<CurSlot,false>();
        guTileW3<height,FuseSwiglu>(R64W3_RI,R64W3_Gsum,R64W3_MTail+nt*8192u,dstL1,false,CacheSc);
    }
    template<U height>
    __aicore__ __attribute__((noinline)) void routedTileW3(U slot,U first) {
        U base=slot*W3Exp;
        edge<HardEvent::MTE1_MTE2>();
        inputScalesAsyncStart(first,height);
        riBulkPrefetch(R64W3_RI,work+Phase+(32+8*opt1)*MiB+first*2048,height*64u);
        w3RawPrefetch<0>(bank+base);
        mTailPrefetch(R64W3_MTail,bank+base+12*W3Chunk);
        inputScalesAsyncFinish(height,CacheSc);
        riBulkWait();
        w3ComputeGsumIn(R64W3_RI,R64W3_Gsum,height);
        mTailWait();
        #pragma nounroll
        for (U pair=0;pair<2;++pair) {
            U dst=pair ? R64W3_G1 : R64W3_G0;
            routedW3GuStep<height,0,1,false>(base,pair,    pair ? 6u : 4u,dst);
            routedW3GuStep<height,1,0,true> (base,pair+2u, pair ? 8u : 2u,dst);
        }
        quantSwigluPairL1<height,false>(R64W3_G0,R64W3_G1,R64W3_Act,ScHL1);
        w3RawPrefetch<1>(bank+base+10*W3Chunk);
        w3ComputeGsumActCube<true>(R64W3_Act,R64W3_Gsum,height);
        w3RawWait<0>();
        w3UnpackFromL1<0,true>();
        pull(ScaleH,ScHL1,height*2);
        if constexpr (height==64) downCachedL1M64<true,64u>(R64W3_Act,ScHL1,0,first,64,0,R64W3_MTail,R64W3_Gsum);
        else                      downHalfTileW3<height>(R64W3_Act,first,0,R64W3_MTail,R64W3_Gsum);
        w3RawWait<1>();
        w3UnpackFromL1<1,true>();
        pull(ScaleH,ScHL1,height*2);
        if constexpr (height==64) downCachedL1M64<true,64u>(R64W3_Act,ScHL1,0,first,64,4,R64W3_MTail,R64W3_Gsum);
        else                      downHalfTileW3<height>(R64W3_Act,first,4,R64W3_MTail,R64W3_Gsum);
    }
    // Paired (Nt=0->2, Nt=1->3) W3 extent<=160: compact 2-pair nounroll loop, UB-resident CacheSc, batched GsumIn!
    template<bool FuseSwiglu>
    __aicore__ inline void routed160W3PairedStep(U base,U nt,U nextChunk,U dstPlaneL1,U full,U tail) {
        U mTile=W3MTailL1+nt*8192u;
        w3RawWait<0>();
        w3UnpackFromL1<0,false>();
        w3RawPrefetch<0>(bank+base+nextChunk*W3Chunk);
        if (full) {
            downOutSet<0>();
            for (U off=0;off<full;off+=64) {
                w3InitMGateUp<64,true>(W3GsumL1+off*32,mTile);
                gu4GrpLoop64<false,false,false,131072u,true,false,FuseSwiglu>(R160W3_RI+off*2048,0,ScBatchUb,CacheSc+off*2,nullptr,dstPlaneL1+off*512);
                if constexpr (FuseSwiglu) swigluHalf256<64>(32*KiB,0);
                edge<HardEvent::V_MTE3>();
                copy_ubuf_to_cbuf(cache(dstPlaneL1+off*512),ptr(0),0,1,1024,0,0);
                downOutSet<0>();
            }
            downOutDrain<0>();
            edge<HardEvent::MTE3_MTE1>();
        }
        if (tail) {
            if (tail==16) guTileW3<16,FuseSwiglu>(R160W3_RI+full*2048,W3GsumL1+full*32,mTile,dstPlaneL1+full*512,false,CacheSc+full*2);
            if (tail==32) guTileW3<32,FuseSwiglu>(R160W3_RI+full*2048,W3GsumL1+full*32,mTile,dstPlaneL1+full*512,false,CacheSc+full*2);
            if (tail==48) guTileW3<48,FuseSwiglu>(R160W3_RI+full*2048,W3GsumL1+full*32,mTile,dstPlaneL1+full*512,false,CacheSc+full*2);
        }
    }
    __aicore__ __attribute__((noinline)) void routedTile160W3(U slot,U first,U extent,
            bool pref119=false,U next119=0u,U slot119=0u) {
        U base=slot*W3Exp;
        U full=extent&~63u, tail=extent-full;
        GM_ADDR riGm=work+Phase+(32+8*opt1)*MiB;
        edge<HardEvent::MTE1_MTE2>();
        inputScalesAsyncStart(first,extent);
        riBulkPrefetch(R160W3_RI,riGm+first*2048,(pref119 ? 40u : extent)*64u);
        w3RawPrefetch<0>(bank+base,pref119);
        mTailPrefetch(W3MTailL1,bank+base+12*W3Chunk);
        inputScalesAsyncFinish(extent,CacheSc);
        riBulkWait();
        w3ComputeGsumInBatch(R160W3_RI,W3GsumL1,extent);
        mTailWait();
        #pragma nounroll
        for (U pair=0;pair<2;++pair) {
            U dst=pair ? R160W3_G1 : R160W3_G0;
            routed160W3PairedStep<false>(base,pair,    pair ? 6u : 4u,dst,full,tail);
            routed160W3PairedStep<true> (base,pair+2u, pair ? 8u : 2u,dst,full,tail);
        }
        for (U off=0;off<full;off+=64)
            quantSwigluPairL1<64,false>(R160W3_G0+off*512,R160W3_G1+off*512,R160W3_RI+off*512,ScHL1+off*2);
        if (tail==16) quantSwigluPairL1<16,false>(R160W3_G0+full*512,R160W3_G1+full*512,R160W3_RI+full*512,ScHL1+full*2);
        if (tail==32) quantSwigluPairL1<32,false>(R160W3_G0+full*512,R160W3_G1+full*512,R160W3_RI+full*512,ScHL1+full*2);
        if (tail==48) quantSwigluPairL1<48,false>(R160W3_G0+full*512,R160W3_G1+full*512,R160W3_RI+full*512,ScHL1+full*2);
        w3RawPrefetch<2>(bank+base+10*W3Chunk);
        w3ComputeGsumActAll(R160W3_RI,extent,W3GsumL1);
        w3RawWait<0>();
        w3UnpackFromL1<0,true>();
        downCachedL1M64<true,128u>(R160W3_RI,ScHL1,0,first,extent,0,W3MTailL1,W3GsumL1);
        w3RawWait<2>();
        w3UnpackFromL1<2,true>();
        // Unpack<2> ended with MTE1->MTE2; cross-expert prefetch hides next expert's RI[40..] + W3 chunk0 behind Down[4..7]!
        static_assert(W3RawL1==256*KiB && W3RawL1+2*W3Chunk==W3MTailL1);
        static_assert(R160W3_RI+160*512==R160W3_Raw1 && R160W3_Raw1==R160W3_RI+40*2048);
        static_assert(R160W3_RI+160*2048<=836*KiB);
        if (next119) {
            copy_gm_to_cbuf(cache(R160W3_Raw1),riGm+(first+extent+40u)*2048u,0,1,(next119-40u)*64u,0,0,PAD_NONE);
            copy_gm_to_cbuf(cache(W3RawL1),bank+slot119*W3Exp,0,1,6400,0,0,PAD_NONE);
        }
        downCachedL1M64<true,128u>(R160W3_RI,ScHL1,0,first,extent,4,W3MTailL1,W3GsumL1);
        if (next119) edge<HardEvent::MTE2_MTE1>();
    }
    // 100% L1-Resident W3 routedTile224W3 (extent in (160..224]): UB-resident CacheSc, batched GsumIn!
    template<bool FuseSwiglu>
    __aicore__ inline void routed224W3PairedStep(U base,U nt,U dstPlaneL1,U full,U tail) {
        U mTile=R224W3_MTail+nt*8192u;
        w3UnpackDirectUb<false>(bank+base+nt*2*W3Chunk);
        if (full) {
            downOutSet<0>();
            for (U off=0;off<full;off+=64) {
                w3InitMGateUp<64,true>(R224W3_Gsum+off*32,mTile);
                gu4GrpLoop64<false,false,false,131072u,true,false,FuseSwiglu>(R224W3_RI+off*2048,0,ScBatchUb,CacheSc+off*2,nullptr,dstPlaneL1+off*512);
                if constexpr (FuseSwiglu) swigluHalf256<64>(32*KiB,0);
                edge<HardEvent::V_MTE3>();
                copy_ubuf_to_cbuf(cache(dstPlaneL1+off*512),ptr(0),0,1,1024,0,0);
                downOutSet<0>();
            }
            downOutDrain<0>();
            edge<HardEvent::MTE3_MTE1>();
        }
        if (tail) {
            if (tail==16) guTileW3<16,FuseSwiglu>(R224W3_RI+full*2048,R224W3_Gsum+full*32,mTile,dstPlaneL1+full*512,false,CacheSc+full*2);
            if (tail==32) guTileW3<32,FuseSwiglu>(R224W3_RI+full*2048,R224W3_Gsum+full*32,mTile,dstPlaneL1+full*512,false,CacheSc+full*2);
            if (tail==48) guTileW3<48,FuseSwiglu>(R224W3_RI+full*2048,R224W3_Gsum+full*32,mTile,dstPlaneL1+full*512,false,CacheSc+full*2);
        }
    }
    __aicore__ __attribute__((noinline)) void routedTile224W3(U slot,U first,U extent) {
        U base=slot*W3Exp;
        U full=extent&~63u, tail=extent-full;
        GM_ADDR riGm=work+Phase+(32+8*opt1)*MiB;
        edge<HardEvent::MTE1_MTE2>();
        inputScalesAsyncStart(first,extent);
        riBulkPrefetch(R224W3_RI,riGm+first*2048,extent*64u);
        mTailPrefetch(R224W3_MTail,bank+base+12*W3Chunk);
        inputScalesAsyncFinish(extent,CacheSc);
        riBulkWait();
        w3ComputeGsumInBatch(R224W3_RI,R224W3_Gsum,extent);
        mTailWait();
        #pragma nounroll
        for (U pair=0;pair<2;++pair) {
            U dst=pair ? R224W3_G1 : R224W3_G0;
            routed224W3PairedStep<false>(base,pair,    dst,full,tail);
            routed224W3PairedStep<true> (base,pair+2u, dst,full,tail);
        }
        // Relocate 16 KiB M_Down -> [376K..392K) & hide Down0 prefetch [456K..656K) behind quantSwigluPairL1 + Cube gsumAct!
        pull(0,R224W3_MTail+32768u,16384u);
        push(R224W3_MDownBase+32768u,0,16384u);
        edge<HardEvent::MTE1_MTE2>();
        w3RawPrefetch<1>(bank+base+8*W3Chunk);
        for (U off=0;off<full;off+=64)
            quantSwigluPairL1<64,false>(R224W3_G0+off*512,R224W3_G1+off*512,R224W3_RI+off*512,ScHL1+off*2);
        if (tail==16) quantSwigluPairL1<16,false>(R224W3_G0+full*512,R224W3_G1+full*512,R224W3_RI+full*512,ScHL1+full*2);
        if (tail==32) quantSwigluPairL1<32,false>(R224W3_G0+full*512,R224W3_G1+full*512,R224W3_RI+full*512,ScHL1+full*2);
        if (tail==48) quantSwigluPairL1<48,false>(R224W3_G0+full*512,R224W3_G1+full*512,R224W3_RI+full*512,ScHL1+full*2);
        w3ComputeGsumActAll(R224W3_RI,extent,R224W3_GsumAct);
        w3RawWait<1>();
        w3UnpackFromL1<1,true>();
        w3RawPrefetch<1>(bank+base+10*W3Chunk);
        downCachedL1M64<true,192u>(R224W3_RI,ScHL1,0,first,extent,0,R224W3_MDownBase,R224W3_GsumAct);
        w3RawWait<1>();
        w3UnpackFromL1<1,true>();
        downCachedL1M64<true,192u>(R224W3_RI,ScHL1,0,first,extent,4,R224W3_MDownBase,R224W3_GsumAct);
    }
    __aicore__ inline void routedWideW3DownHalf(U first,U extent,U half) {
        constexpr U stride=704u;
        for (U step=0;step<extent;step+=stride) {
            // Order ch==0 last on half==0 so half==1 starts with ch==0 hot in L1!
            U ch=half ? step : ((step+stride<extent) ? (step+stride) : 0u);
            U cLen=extent-ch<stride ? extent-ch : stride;
            if (!half || ch) {
                ingress(RouteInput,work+ResAct+ch*512,cLen*512);
                read(0,work+ResSc+ch*4,cLen*4); Cast(h(4*KiB),f(0),RoundMode::CAST_RINT,cLen); vectorDone();
                push(ScHL1,4*KiB,cLen*2);
                w3ComputeGsumActAll(RouteInput,cLen);
            }
            downCachedL1M64<true,256u>(RouteInput,ScHL1,0,first+ch,cLen,half*4u);
        }
    }
    // L1-resident RI path for extent in [240..304] (Mid0/Mid1/RTail loaded ONCE, R alternates 0<->192!):
    template<bool IsFirst,bool FuseSwigluGm,bool Full256,bool OddStep>
    __aicore__ inline void routedWideW3Step240(U base,U first,U full,U tail,U nt,U nextChunk,U dstPlane) {
        constexpr U Mid0=516*KiB, Mid1=644*KiB, R=772*KiB, RTail=900*KiB;
        static_assert(W3GsumL1+304u*32u<=Mid0 && Mid0+128u*KiB==Mid1 && Mid1+128u*KiB==R &&
                      R+128u*KiB==RTail && RTail+48u*2048u==W3OnesL1);
        GM_ADDR riGm=work+Phase+(32+8*opt1)*MiB;
        U mTile=W3MTailL1+nt*8192u;
        constexpr U begin=(Full256 && OddStep) ? 192u : 0u;
        constexpr U finish=192u-begin;
        w3RawWait();
        w3UnpackFromL1<0,false>();
        w3RawPrefetch(bank+base+nextChunk*W3Chunk);
        edge<HardEvent::MTE1_MTE2>();
        downOutSet<0>();
        if constexpr (IsFirst) {
            wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID6);
            w3ComputeGsumIn(R,W3GsumL1+begin*32u,64u);
        }
        guTile64AsyncGmW3<true,FuseSwigluGm>(R,W3GsumL1+begin*32u,mTile,dstPlane+begin*512u,CacheSc+begin*2u);
        if constexpr (Full256) {
            edge<HardEvent::MTE1_MTE2>();
            copy_gm_to_cbuf(cache(R),riGm+(first+finish)*2048u,0,4,1024,0,0,PAD_NONE);
            set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID6);
        }
        if constexpr (IsFirst) {
            wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID4);
            w3ComputeGsumIn(Mid0,W3GsumL1+64u*32u,64u);
        }
        guTile64AsyncGmW3<true,FuseSwigluGm>(Mid0,W3GsumL1+64u*32u,mTile,dstPlane+64u*512u,CacheSc+64u*2u);
        if constexpr (IsFirst) {
            wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID5);
            w3ComputeGsumIn(Mid1,W3GsumL1+128u*32u,64u);
        }
        guTile64AsyncGmW3<true,FuseSwigluGm>(Mid1,W3GsumL1+128u*32u,mTile,dstPlane+128u*512u,CacheSc+128u*2u);
        if constexpr (Full256) {
            wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID6);
            if constexpr (IsFirst) w3ComputeGsumIn(R,W3GsumL1+finish*32u,64u);
            guTile64AsyncGmW3<true,FuseSwigluGm>(R,W3GsumL1+finish*32u,mTile,dstPlane+finish*512u,CacheSc+finish*2u);
        }
        downOutDrain<0>();
        if (tail) {
            if constexpr (IsFirst) {
                ingress(RTail,riGm+(first+full)*2048u,tail*2048u);
                w3ComputeGsumIn(RTail,W3GsumL1+full*32u,tail);
            }
            if (tail==16) guTileW3<16,false,FuseSwigluGm>(RTail,W3GsumL1+full*32u,mTile,dstPlane+full*512u,true,CacheSc+full*2u);
            if (tail==32) guTileW3<32,false,FuseSwigluGm>(RTail,W3GsumL1+full*32u,mTile,dstPlane+full*512u,true,CacheSc+full*2u);
            if (tail==48) guTileW3<48,false,FuseSwigluGm>(RTail,W3GsumL1+full*32u,mTile,dstPlane+full*512u,true,CacheSc+full*2u);
        }
    }
    template<bool IsFirst,bool FuseSwigluGm>
    __aicore__ inline void routedWideW3GuStep(U base,U first,U extent,U full,U full128,U tail,U nt,U nextChunk,U dstPlane,
                                              bool scInUb) {
        constexpr U GsBase=784*KiB, TailBase=900*KiB;
        static_assert(RouteInput+256u*KiB==GsBase && GsBase+4096u*32u<=W3OnesL1);
        static_assert(GsBase+3584u*32u<=TailBase && TailBase+48u*2048u==W3OnesL1);
        GM_ADDR riGm=work+Phase+(32+8*opt1)*MiB;
        U mTile=W3MTailL1+nt*8192u;
        U wideTail=(extent<=3584u) ? TailBase : RouteInput;
        w3RawWait();
        w3UnpackFromL1<0,false>();
        w3RawPrefetch(bank+base+nextChunk*W3Chunk);
        edge<HardEvent::MTE1_MTE2>();
        downOutSet<0>();
        if (full128) {
            riPrefetch<0>(riGm+first*2048);
            for (U off=0;off+128<full128;off+=128) {
                riAcquire<0>();
                riPrefetch<1>(riGm+(first+off+64)*2048);
                U gs0=GsBase+off*32;
                if constexpr (IsFirst) w3ComputeGsumIn(riSlotOff<0>(),gs0,64);
                U sc0=scInUb ? (CacheSc+off*2) : ScaleH;
                if (!scInUb) inputScales(first+off,64,ScaleH);
                guTile64AsyncGmW3<true,FuseSwigluGm>(riSlotOff<0>(),gs0,mTile,dstPlane+off*512,sc0);
                riRelease<0>();
                riAcquire<1>();
                riWaitFree<0>();
                riPrefetch<0>(riGm+(first+off+128)*2048);
                U gs1=GsBase+(off+64)*32;
                if constexpr (IsFirst) w3ComputeGsumIn(riSlotOff<1>(),gs1,64);
                U sc1=scInUb ? (CacheSc+(off+64)*2) : ScaleH;
                if (!scInUb) inputScales(first+off+64,64,ScaleH);
                guTile64AsyncGmW3<true,FuseSwigluGm>(riSlotOff<1>(),gs1,mTile,dstPlane+(off+64)*512,sc1);
                riRelease<1>();
                riWaitFree<1>();
            }
            U last128=full128-128;
            riAcquire<0>();
            riPrefetch<1>(riGm+(first+last128+64)*2048);
            U gs0=GsBase+last128*32;
            if constexpr (IsFirst) w3ComputeGsumIn(riSlotOff<0>(),gs0,64);
            U sc0=scInUb ? (CacheSc+last128*2) : ScaleH;
            if (!scInUb) inputScales(first+last128,64,ScaleH);
            guTile64AsyncGmW3<true,FuseSwigluGm>(riSlotOff<0>(),gs0,mTile,dstPlane+last128*512,sc0);
            riAcquire<1>();
            U gs1=GsBase+(last128+64)*32;
            if constexpr (IsFirst) w3ComputeGsumIn(riSlotOff<1>(),gs1,64);
            U sc1=scInUb ? (CacheSc+(last128+64)*2) : ScaleH;
            if (!scInUb) inputScales(first+last128+64,64,ScaleH);
            guTile64AsyncGmW3<true,FuseSwigluGm>(riSlotOff<1>(),gs1,mTile,dstPlane+(last128+64)*512,sc1);
        }
        if (full!=full128) {
            ingress(RouteInput,riGm+(first+full128)*2048,64*2048);
            U gsF=GsBase+full128*32;
            if constexpr (IsFirst) w3ComputeGsumIn(RouteInput,gsF,64);
            U scF=scInUb ? (CacheSc+full128*2) : ScaleH;
            if (!scInUb) inputScales(first+full128,64,ScaleH);
            guTile64AsyncGmW3<true,FuseSwigluGm>(RouteInput,gsF,mTile,dstPlane+full128*512,scF);
        }
        downOutDrain<0>();
        if (tail) {
            if (IsFirst || extent>3584u) ingress(wideTail,riGm+(first+full)*2048,tail*2048);
            U gsT=GsBase+full*32;
            if constexpr (IsFirst) w3ComputeGsumIn(wideTail,gsT,tail);
            U scT=scInUb ? (CacheSc+full*2) : ScaleH;
            if (!scInUb) inputScales(first+full,tail,ScaleH);
            if (tail==16) guTileW3<16,false,FuseSwigluGm>(wideTail,gsT,mTile,dstPlane+full*512,true,scT);
            if (tail==32) guTileW3<32,false,FuseSwigluGm>(wideTail,gsT,mTile,dstPlane+full*512,true,scT);
            if (tail==48) guTileW3<48,false,FuseSwigluGm>(wideTail,gsT,mTile,dstPlane+full*512,true,scT);
        }
    }
    // Paired Gate+Up SwiGLU-Fused W3_G128_MTAIL wide path (extent > 224):
    // - Order: Gate0(nt=0) -> Up0+SwiGLU0(nt=2) -> Gate1(nt=1) -> Up1+SwiGLU1(nt=3) -> quantSwigluPairGm!
    // - L1-resident RI cache for [240..304] (Mid0/Mid1/RTail 1x load, alternating R 0<->192)!
    // - L1-resident GsBase (<=4096 rows), L1-resident TailBase (<=3584 rows), UB-resident CacheSc (<=2048 rows)!
    __aicore__ __attribute__((noinline)) void routedFragmentWideW3(U slot,U first,U extent,
            U reuse120=0u,U next120=0u,U slot120=0u) {
        U base=slot*W3Exp;
        U full=extent&~63u, full128=full&~127u, tail=extent-full;
        GM_ADDR riGm=work+Phase+(32+8*opt1)*MiB;
        edge<HardEvent::MTE1_MTE2>();
        bool scInUb=(extent<=2048u);
        if (extent<=1024u) {
            inputScalesAsyncStart(first,extent);
            mTailPrefetch(W3MTailL1,bank+base+12*W3Chunk);
            w3RawPrefetch<0>(bank+base,reuse120!=0u);
            inputScalesAsyncFinish(extent,CacheSc);
        } else {
            mTailPrefetch(W3MTailL1,bank+base+12*W3Chunk);
            w3RawPrefetch<0>(bank+base,reuse120!=0u);
            if (scInUb) inputScalesBatch(first,extent,CacheSc);
        }
        static_assert(W3GsumL1+768u*32u<=RouteInput && RouteInput+736u*512u<=900u*KiB && ScHL1+736u*2u<=1016u*KiB);
        mTailWait();
        if (extent<=304u) {
            constexpr U Mid0=516*KiB, Mid1=644*KiB, R=772*KiB;
            copy_gm_to_cbuf(cache(R),riGm+first*2048u,0,4,1024,0,0,PAD_NONE);
            set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID6);
            copy_gm_to_cbuf(cache(Mid0),riGm+(first+64u)*2048u,0,4,1024,0,0,PAD_NONE);
            set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID4);
            copy_gm_to_cbuf(cache(Mid1),riGm+(first+128u)*2048u,0,4,1024,0,0,PAD_NONE);
            set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID5);
            if (full==256u) {
                routedWideW3Step240<true, false,true,false>(base,first,full,tail,0u,4u,ResGu+0*2*MiB);
                edge<HardEvent::MTE3_MTE2>();
                routedWideW3Step240<false,true, true,true> (base,first,full,tail,2u,2u,ResGu+0*2*MiB);
                routedWideW3Step240<false,false,true,false>(base,first,full,tail,1u,6u,ResGu+1*2*MiB);
                edge<HardEvent::MTE3_MTE2>();
                routedWideW3Step240<false,true, true,true> (base,first,full,tail,3u,8u,ResGu+1*2*MiB);
            } else {
                routedWideW3Step240<true, false,false,false>(base,first,full,tail,0u,4u,ResGu+0*2*MiB);
                edge<HardEvent::MTE3_MTE2>();
                routedWideW3Step240<false,true, false,true> (base,first,full,tail,2u,2u,ResGu+0*2*MiB);
                routedWideW3Step240<false,false,false,false>(base,first,full,tail,1u,6u,ResGu+1*2*MiB);
                edge<HardEvent::MTE3_MTE2>();
                routedWideW3Step240<false,true, false,true> (base,first,full,tail,3u,8u,ResGu+1*2*MiB);
            }
        } else {
            routedWideW3GuStep<true, false>(base,first,extent,full,full128,tail,0u,4u,ResGu+0*2*MiB,scInUb);
            edge<HardEvent::MTE3_MTE2>();
            routedWideW3GuStep<false,true> (base,first,extent,full,full128,tail,2u,2u,ResGu+0*2*MiB,scInUb);
            routedWideW3GuStep<false,false>(base,first,extent,full,full128,tail,1u,6u,ResGu+1*2*MiB,scInUb);
            edge<HardEvent::MTE3_MTE2>();
            routedWideW3GuStep<false,true> (base,first,extent,full,full128,tail,3u,8u,ResGu+1*2*MiB,scInUb);
        }
        w3RawWait();
        edge<HardEvent::MTE3_MTE2>();
        if (extent<=736) {
            for (U off=0;off<full;off+=64) quantSwigluPairGm<64,true>(off,RouteInput+off*512,ScHL1);
            if (tail==16) quantSwigluPairGm<16,true>(full,RouteInput+full*512,ScHL1);
            if (tail==32) quantSwigluPairGm<32,true>(full,RouteInput+full*512,ScHL1);
            if (tail==48) quantSwigluPairGm<48,true>(full,RouteInput+full*512,ScHL1);
            w3UnpackFromL1<0,true>();
            w3RawPrefetch(bank+base+10*W3Chunk);
            w3ComputeGsumActAll(RouteInput,extent,W3GsumL1);
            downCachedL1M64<true,256u>(RouteInput,ScHL1,0,first,extent,0);
            w3RawWait();
            w3UnpackFromL1<0,true>();
            // L1 [256,456) retired at Unpack<0>; cross-expert prefetch hides next wide expert's W3 chunk0 behind Down[4..7]!
            static_assert(W3RawL1==256*KiB && W3RawL1+2*W3Chunk==W3MTailL1);
            if (next120) {
                copy_gm_to_cbuf(cache(W3RawL1),bank+slot120*W3Exp,0,1,6400,0,0,PAD_NONE);
            }
            downCachedL1M64<true,256u>(RouteInput,ScHL1,0,first,extent,4);
            if (next120) edge<HardEvent::MTE2_MTE1>();
        } else {
            for (U off=0;off<full;off+=64) quantSwigluPairGm<64,false>(off,ResAct+off*512,ResSc);
            if (tail==16) quantSwigluPairGm<16,false>(full,ResAct+full*512,ResSc);
            if (tail==32) quantSwigluPairGm<32,false>(full,ResAct+full*512,ResSc);
            if (tail==48) quantSwigluPairGm<48,false>(full,ResAct+full*512,ResSc);
            edge<HardEvent::MTE3_MTE2>();
            w3UnpackFromL1<0,true>();
            w3RawPrefetch(bank+base+10*W3Chunk);
            routedWideW3DownHalf(first,extent,0u);
            w3RawWait();
            w3UnpackFromL1<0,true>();
            routedWideW3DownHalf(first,extent,1u);
        }
    }
