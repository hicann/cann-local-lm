    // Wave-6A3 AO Projection: Continuous M=32 2-Group-Fused Ping-Pong Engine
    // (Slot A=sub0[0..31] || Slot B=sub1[32..63]: 100% overlapped PIPE_M ||
    //  PIPE_FIX || PIPE_V || MTE1 || MTE2 || MTE3, 2x L0B reuse, -50% AccH
    //  UB traffic, 2x fewer FIX->V->MTE1(7) flushes, split loadW264, zero M_MTE1!)
    __aicore__ __attribute__((always_inline)) inline void loadA8Half64Pass(U aSlot,U h64,U ksBase) {
        const U m128Idx=h64>>1u;
        const U half64=h64&1u;
        for (U k=0;k<4u;++k) {
            const U ks=ksBase+k;
            copy_gm_to_cbuf(cache(aSlot+k*32768u),
                            work+Act+(ks*32u+m128Idx)*65536u+half64*2048u,
                            0,16,64,64,0,PAD_NONE);
        }
    }
    __aicore__ __attribute__((always_inline)) inline void loadW2Pair(U wSlot,GM_ADDR src,bool isAw4) {
        copy_gm_to_cbuf(cache(wSlot),src,0,8,1024,0,0,PAD_NONE);
        copy_gm_to_cbuf(cache(wSlot+262144u),src+262144u,0,1,isAw4 ? 512 : 256,0,0,PAD_NONE);
    }
    __aicore__ __attribute__((always_inline)) inline void aoLoadCa(U caOff,U aSlot,U kLocal) {
        auto ca=reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        for (U g=0;g<4u;++g)
            for (U r=0;r<4u;++r)
                load_cbuf_to_ca(ca+caOff+g*8192u+r*2048u,
                                cache(aSlot+kLocal*32768u+(g*16u+r)*512u),
                                0,4,4,0,0,inc);
    }
    template<bool T=true>
    __aicore__ __attribute__((always_inline)) inline void aoLoadCb0(U wOff) {
        auto cb=reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        load_cbuf_to_cb(cb,cache(wOff),0,64,1,0,0,inc);
        SetFlag<HardEvent::MTE1_M>(0);
    }
    template<bool T=true>
    __aicore__ __attribute__((always_inline)) inline void aoLoadCb1(U wOff) {
        auto cb=reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        load_cbuf_to_cb(cb+32768u,cache(wOff),0,64,1,0,0,inc);
        SetFlag<HardEvent::MTE1_M>(1);
    }
    template<bool T=true> __aicore__ __attribute__((always_inline)) inline void aoWaitCb0()  { WaitFlag<HardEvent::MTE1_M>(0); }
    template<bool T=true> __aicore__ __attribute__((always_inline)) inline void aoWaitCb1()  { WaitFlag<HardEvent::MTE1_M>(1); }
    template<bool T=true> __aicore__ __attribute__((always_inline)) inline void aoSignalCa() { SetFlag<HardEvent::MTE1_M>(3); }
    template<bool T=true> __aicore__ __attribute__((always_inline)) inline void aoWaitCa()   { WaitFlag<HardEvent::MTE1_M>(3); }

    template<U Id>
    __aicore__ __attribute__((always_inline)) inline void aoSetVFix() {
        if constexpr (Id==0u) set_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
        else                  set_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
    }
    template<U Id>
    __aicore__ __attribute__((always_inline)) inline void aoWaitVFix() {
        if constexpr (Id==0u) wait_flag(PIPE_V,PIPE_FIX,EVENT_ID0);
        else                  wait_flag(PIPE_V,PIPE_FIX,EVENT_ID1);
    }

    // Slot A (L0C[0..64K)): 2 groups of M=32 (sub0: rows 0..31)
    template<bool T=true>
    __aicore__ __attribute__((always_inline)) inline void aoMadPairA(U caOff,U cbOff) {
        auto xa=reinterpret_cast<__ca__ int8_t*>(a.GetPhyAddr());
        auto yb=reinterpret_cast<__cb__ int8_t*>(b.GetPhyAddr());
        auto cc=reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        WaitFlag<HardEvent::FIX_M>(0);
        mad_s8s4(cc+0u,    xa+caOff,        yb+cbOff,        0,32,128,256,0,false,false,true);
        SetFlag<HardEvent::M_FIX>(0);
        mad_s8s4(cc+8192u, xa+caOff+8192u,  yb+cbOff+16384u, 0,32,128,256,0,false,false,true);
        SetFlag<HardEvent::M_FIX>(2);
    }
    // Slot B (L0C[64K..128K)): 2 groups of M=32 (sub1: rows 32..63)
    template<bool T=true>
    __aicore__ __attribute__((always_inline)) inline void aoMadPairB(U caOff,U cbOff) {
        auto xa=reinterpret_cast<__ca__ int8_t*>(a.GetPhyAddr());
        auto yb=reinterpret_cast<__cb__ int8_t*>(b.GetPhyAddr());
        auto cc=reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        WaitFlag<HardEvent::FIX_M>(1);
        mad_s8s4(cc+16384u,xa+caOff,        yb+cbOff,        0,32,128,256,0,false,false,true);
        SetFlag<HardEvent::M_FIX>(1);
        mad_s8s4(cc+24576u,xa+caOff+8192u,  yb+cbOff+16384u, 0,32,128,256,0,false,false,true);
        SetFlag<HardEvent::M_FIX>(3);
    }
    template<bool T=true>
    __aicore__ __attribute__((always_inline)) inline void aoDrainPairA(U fOff) {
        auto cc=reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        auto fx=reinterpret_cast<__ubuf__ half*>(ptr(fOff));
        WaitFlag<HardEvent::M_FIX>(0);
        aoWaitVFix<0u>();
        copy_matrix_cc_to_ub(fx+0u,    cc+0u,    0,256,32,256,32,0,0,10,0,
                             false,true,0ULL,0,false,false,0,false,false,false,false);
        set_flag(PIPE_FIX,PIPE_V,EVENT_ID2); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID2);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::M_FIX>(2);
        copy_matrix_cc_to_ub(fx+8192u, cc+8192u, 0,256,32,256,32,0,0,10,0,
                             false,true,0ULL,0,false,false,0,false,false,false,false);
        SetFlag<HardEvent::FIX_M>(0);
        set_flag(PIPE_FIX,PIPE_V,EVENT_ID0); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
    }
    template<bool T=true>
    __aicore__ __attribute__((always_inline)) inline void aoDrainPairB(U fOff) {
        auto cc=reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        auto fx=reinterpret_cast<__ubuf__ half*>(ptr(fOff));
        WaitFlag<HardEvent::M_FIX>(1);
        aoWaitVFix<1u>();
        copy_matrix_cc_to_ub(fx+0u,    cc+16384u,0,256,32,256,32,0,0,10,0,
                             false,true,0ULL,0,false,false,0,false,false,false,false);
        set_flag(PIPE_FIX,PIPE_V,EVENT_ID3); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID3);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::M_FIX>(3);
        copy_matrix_cc_to_ub(fx+8192u, cc+24576u,0,256,32,256,32,0,0,10,0,
                             false,true,0ULL,0,false,false,0,false,false,false,false);
        SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_FIX,PIPE_V,EVENT_ID1); wait_flag(PIPE_FIX,PIPE_V,EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
    }

    // 2-Group Fused 4-way interleaved 128-wide .f16 M=32 dequant+accum (12 V-regs, 1 ptr capture!)
    template<bool Init>
    __aicore__ __attribute__((always_inline)) inline void aoDequant2M32(U accOff,U fPairOff,U sc0Off,U sc1Off) {
        auto ubH=reinterpret_cast<__ubuf__ half*>(ptr(0));
        const U accW=accOff>>1u;
        const U f0W =fPairOff>>1u;
        const U f1W =f0W+8192u;
        const U sc0W=sc0Off>>1u;
        const U sc1W=sc1Off>>1u;
        __VEC_SCOPE__ {
            U c128=128u; Mask m128=Reg::UpdateMask<half>(c128);
            Reg::RegTensor<half> s0a,s0b,s1a,s1b,p0,p1,p2,p3,a0,a1,a2,a3;
            Reg::LoadAlign(s0a,ubH+sc0W); Reg::LoadAlign(s0b,ubH+sc0W+128u);
            Reg::LoadAlign(s1a,ubH+sc1W); Reg::LoadAlign(s1b,ubH+sc1W+128u);
            #pragma nounroll
            for (U r=0;r<32u;r+=2u) {
                U i0=r*256u, i1=(r+1u)*256u;
                Reg::LoadAlign(p0,ubH+f0W+i0);       Reg::LoadAlign(p1,ubH+f0W+i0+128u);
                Reg::LoadAlign(p2,ubH+f0W+i1);       Reg::LoadAlign(p3,ubH+f0W+i1+128u);
                if constexpr (!Init) {
                    Reg::LoadAlign(a0,ubH+accW+i0);  Reg::LoadAlign(a1,ubH+accW+i0+128u);
                    Reg::LoadAlign(a2,ubH+accW+i1);  Reg::LoadAlign(a3,ubH+accW+i1+128u);
                }
                if constexpr (Init) { Reg::Mul(a0,p0,s0a,m128); } else { Reg::Mula(a0,p0,s0a,m128); }
                Reg::LoadAlign(p0,ubH+f1W+i0);
                if constexpr (Init) { Reg::Mul(a1,p1,s0b,m128); } else { Reg::Mula(a1,p1,s0b,m128); }
                Reg::LoadAlign(p1,ubH+f1W+i0+128u);
                if constexpr (Init) { Reg::Mul(a2,p2,s0a,m128); } else { Reg::Mula(a2,p2,s0a,m128); }
                Reg::LoadAlign(p2,ubH+f1W+i1);
                if constexpr (Init) { Reg::Mul(a3,p3,s0b,m128); } else { Reg::Mula(a3,p3,s0b,m128); }
                Reg::LoadAlign(p3,ubH+f1W+i1+128u);
                Reg::Mula(a0,p0,s1a,m128);             Reg::Mula(a1,p1,s1b,m128);
                Reg::Mula(a2,p2,s1a,m128);             Reg::Mula(a3,p3,s1b,m128);
                Reg::StoreAlign(ubH+accW+i0,a0,m128);  Reg::StoreAlign(ubH+accW+i0+128u,a1,m128);
                Reg::StoreAlign(ubH+accW+i1,a2,m128);  Reg::StoreAlign(ubH+accW+i1+128u,a3,m128);
            }
        }
        vectorDone();
    }

    // Fused 1-pass Cast(half->float) + rowSc Mul + finite check (2 ptr captures, 9 V-regs!)
    __aicore__ __attribute__((always_inline)) inline void aoCastScaleCheck32(
            U dstFOff,U srcHOff,U rowScOff) {
        auto ubH=reinterpret_cast<__ubuf__ half*>(ptr(0));
        auto ubF=fp(0);
        const U dstW=dstFOff>>2u;
        const U srcW=srcHOff>>1u;
        const U rScW=rowScOff>>2u;
        __VEC_SCOPE__ {
            U nf=64u; Mask mf=Reg::UpdateMask<float>(nf);
            F bad,sc,zeroF,oneF,limF;
            Reg::Duplicate(zeroF,0.f,mf); Reg::Duplicate(oneF,1.f,mf);
            Reg::Duplicate(limF,3.40282346e38f,mf);
            Reg::LoadAlign(bad,ubF+(Health>>2u));
            #pragma nounroll
            for (U r=0;r<32u;++r) {
                const U ro=r*256u;
                Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(sc,ubF+rScW+r);
                Reg::RegTensor<half> h0,h1,h2,h3;
                F x0,x1,x2,x3,abs0,abs1,abs2,abs3;
                Mask pass0,pass1,pass2,pass3;
                Reg::LoadAlign<half,Reg::LoadDist::DIST_UNPACK_B16>(h0,ubH+srcW+ro+0u);
                Reg::LoadAlign<half,Reg::LoadDist::DIST_UNPACK_B16>(h1,ubH+srcW+ro+64u);
                Reg::LoadAlign<half,Reg::LoadDist::DIST_UNPACK_B16>(h2,ubH+srcW+ro+128u);
                Reg::LoadAlign<half,Reg::LoadDist::DIST_UNPACK_B16>(h3,ubH+srcW+ro+192u);
                Reg::Cast<float,half,CastEven>(x0,h0,mf);
                Reg::Cast<float,half,CastEven>(x1,h1,mf);
                Reg::Cast<float,half,CastEven>(x2,h2,mf);
                Reg::Cast<float,half,CastEven>(x3,h3,mf);
                Reg::Mul(x0,x0,sc,mf); Reg::Mul(x1,x1,sc,mf);
                Reg::Mul(x2,x2,sc,mf); Reg::Mul(x3,x3,sc,mf);
                Reg::Abs(abs0,x0,mf); Reg::Abs(abs1,x1,mf);
                Reg::Abs(abs2,x2,mf); Reg::Abs(abs3,x3,mf);
                Reg::Compare<float,CMPMODE::LE>(pass0,abs0,limF,mf);
                Reg::Compare<float,CMPMODE::LE>(pass1,abs1,limF,mf);
                Reg::Compare<float,CMPMODE::LE>(pass2,abs2,limF,mf);
                Reg::Compare<float,CMPMODE::LE>(pass3,abs3,limF,mf);
                Reg::Select(x0,x0,zeroF,pass0);
                Reg::Select(x1,x1,zeroF,pass1);
                Reg::Select(x2,x2,zeroF,pass2);
                Reg::Select(x3,x3,zeroF,pass3);
                Reg::StoreAlign(ubF+dstW+ro+0u,  x0,mf);
                Reg::StoreAlign(ubF+dstW+ro+64u, x1,mf);
                Reg::StoreAlign(ubF+dstW+ro+128u,x2,mf);
                Reg::StoreAlign(ubF+dstW+ro+192u,x3,mf);
                Reg::Select(bad,bad,oneF,pass0);
                Reg::Select(bad,bad,oneF,pass1);
                Reg::Select(bad,bad,oneF,pass2);
                Reg::Select(bad,bad,oneF,pass3);
            }
            Reg::StoreAlign(ubF+(Health>>2u),bad,mf);
        }
        vectorDone();
    }

    // Uniform mid-quad (ks=1,3,4,5): 4 ping-pong M=32 2-group steps (100% overlapped Cube || FIX || Vec || MTE1!)
    template<U CaCur>
    __aicore__ __attribute__((always_inline)) inline void aoQuadMid(
            U scBase,U wNext,U aNextSlot,U kLocalNext) {
        constexpr U CaNxt=(CaCur==0u) ? 32768u : 0u;
        aoMadPairB(CaCur+4096u,0u);
        aoDrainPairA(32*KiB);
        aoDequant2M32<false>(0u,32*KiB,scBase+0u*512u,scBase+1u*512u);
        aoSetVFix<0u>();

        aoWaitCb1(); aoMadPairA(CaCur+16384u,32768u);
        aoDrainPairB(64*KiB);
        aoLoadCb0(wNext);
        aoDequant2M32<false>(16*KiB,64*KiB,scBase+0u*512u,scBase+1u*512u);
        aoSetVFix<1u>();

        aoMadPairB(CaCur+16384u+4096u,32768u);
        aoDrainPairA(32*KiB);
        aoDequant2M32<false>(0u,32*KiB,scBase+2u*512u,scBase+3u*512u);
        aoSetVFix<0u>();

        aoWaitCb0(); aoWaitCa(); aoMadPairA(CaNxt+0u,0u);
        aoDrainPairB(64*KiB);
        aoLoadCb1(wNext+32768u);
        aoLoadCa(CaCur,aNextSlot,kLocalNext);
        aoSignalCa();
        aoDequant2M32<false>(16*KiB,64*KiB,scBase+2u*512u,scBase+3u*512u);
        aoSetVFix<1u>();
    }

    template<bool HasNext, bool IsAw4>
    __aicore__ __attribute__((always_inline)) inline void aoTileCont(
            U nt,U m,U live64,U curH64,U nxtH64,GM_ADDR aoOut) {
        constexpr U wCh     =IsAw4 ? W4Aw4 : W4;
        constexpr U wSlot0  =0u;
        constexpr U wSlot1  =IsAw4 ? 272u*KiB : 264u*KiB;
        constexpr U aSlot0  =IsAw4 ? 544u*KiB : 528u*KiB;
        constexpr U aSlot1  =IsAw4 ? 672u*KiB : 656u*KiB;
        constexpr U rowScL1 =IsAw4 ? 800u*KiB : 784u*KiB;
        constexpr U gsumUb=113u*KiB;
        constexpr U scAllH=96u*KiB, rowScUb=112u*KiB;
        constexpr U gsumGmBase=Meta+6144u*KiB;

        loadA8Half64Pass(aSlot1,curH64,4u);
        SetFlag<HardEvent::MTE2_MTE1>(6);
        if constexpr (IsAw4) {
            SetFlag<HardEvent::V_MTE2>(7); WaitFlag<HardEvent::V_MTE2>(7);
            copy_gm_to_ubuf(ptr(gsumUb),work+gsumGmBase+curH64*4096u,0,1,128,0,0);
            SetFlag<HardEvent::MTE2_V>(7);
        }

        // Quad 0 (ks=0, g=0..3)
        aoMadPairB(4096u,0u);
        aoSetVFix<0u>();

        aoDrainPairA(0u);
        aoDequant2M32<true>(0u,0u,scAllH+0u*512u,scAllH+1u*512u);
        aoWaitCb1(); aoMadPairA(16384u,32768u);
        WaitFlag<HardEvent::MTE3_V>(4);
        aoSetVFix<1u>();
        aoDrainPairB(32*KiB);
        aoLoadCb0(wSlot0+65536u);
        aoDequant2M32<true>(16*KiB,32*KiB,scAllH+0u*512u,scAllH+1u*512u);
        aoSetVFix<0u>();

        aoMadPairB(16384u+4096u,32768u);
        aoDrainPairA(32*KiB);
        aoDequant2M32<false>(0u,32*KiB,scAllH+2u*512u,scAllH+3u*512u);
        aoSetVFix<0u>();

        aoWaitCb0(); aoWaitCa(); aoMadPairA(32768u+0u,0u);
        WaitFlag<HardEvent::MTE3_V>(5);
        aoSetVFix<1u>();
        aoDrainPairB(64*KiB);
        aoLoadCb1(wSlot0+65536u+32768u);
        aoLoadCa(0u,aSlot0,2u);
        aoSignalCa();
        aoDequant2M32<false>(16*KiB,64*KiB,scAllH+2u*512u,scAllH+3u*512u);
        aoSetVFix<1u>();

        // Quad 1 (ks=1, g=4..7)
        aoQuadMid<32768u>(scAllH+4u*512u,wSlot0+wCh,aSlot0,3u);

        // Quad 2 (ks=2, g=8..11)
        aoMadPairB(4096u,0u);
        aoDrainPairA(32*KiB);
        aoDequant2M32<false>(0u,32*KiB,scAllH+8u*512u,scAllH+9u*512u);
        aoSetVFix<0u>();

        aoWaitCb1(); aoMadPairA(16384u,32768u);
        aoDrainPairB(64*KiB);
        aoLoadCb0(wSlot0+wCh+65536u);
        aoDequant2M32<false>(16*KiB,64*KiB,scAllH+8u*512u,scAllH+9u*512u);
        aoSetVFix<1u>();

        aoMadPairB(16384u+4096u,32768u);
        aoDrainPairA(32*KiB);
        aoDequant2M32<false>(0u,32*KiB,scAllH+10u*512u,scAllH+11u*512u);
        aoSetVFix<0u>();

        aoWaitCb0(); aoWaitCa(); aoMadPairA(32768u+0u,0u);
        aoDrainPairB(64*KiB);
        aoLoadCb1(wSlot0+wCh+65536u+32768u);
        WaitFlag<HardEvent::MTE2_MTE1>(6);
        if constexpr (HasNext) {
            SetFlag<HardEvent::MTE1_MTE2>(6); WaitFlag<HardEvent::MTE1_MTE2>(6);
            loadA8Half64Pass(aSlot0,nxtH64,0u);
            SetFlag<HardEvent::MTE2_MTE1>(6);
        }
        aoLoadCa(0u,aSlot1,0u);
        aoSignalCa();
        aoDequant2M32<false>(16*KiB,64*KiB,scAllH+10u*512u,scAllH+11u*512u);
        aoSetVFix<1u>();

        // Quads 3, 4, 5 (ks=3..5)
        aoQuadMid<32768u>(scAllH+12u*512u,wSlot1+0u,     aSlot1,1u);
        aoQuadMid<0u>    (scAllH+16u*512u,wSlot1+65536u, aSlot1,2u);
        aoQuadMid<32768u>(scAllH+20u*512u,wSlot1+wCh,    aSlot1,3u);

        // Quad 6 (ks=6, g=24..27)
        aoMadPairB(4096u,0u);
        aoDrainPairA(32*KiB);
        aoDequant2M32<false>(0u,32*KiB,scAllH+24u*512u,scAllH+25u*512u);
        aoSetVFix<0u>();

        aoWaitCb1(); aoMadPairA(16384u,32768u);
        aoDrainPairB(64*KiB);
        aoLoadCb0(wSlot1+wCh+65536u);
        aoDequant2M32<false>(16*KiB,64*KiB,scAllH+24u*512u,scAllH+25u*512u);
        aoSetVFix<1u>();

        aoMadPairB(16384u+4096u,32768u);
        aoDrainPairA(32*KiB);
        aoDequant2M32<false>(0u,32*KiB,scAllH+26u*512u,scAllH+27u*512u);
        aoSetVFix<0u>();

        aoWaitCb0(); aoWaitCa(); aoMadPairA(32768u+0u,0u);
        aoDrainPairB(64*KiB);
        aoLoadCb1(wSlot1+wCh+65536u+32768u);
        if constexpr (HasNext) {
            WaitFlag<HardEvent::MTE2_MTE1>(6);
            aoLoadCa(0u,aSlot0,0u);
            aoSignalCa();
        }
        aoDequant2M32<false>(16*KiB,64*KiB,scAllH+26u*512u,scAllH+27u*512u);
        aoSetVFix<1u>();

        // Quad 7 (ks=7, g=28..31)
        aoMadPairB(32768u+4096u,0u);
        aoDrainPairA(32*KiB);
        aoDequant2M32<false>(0u,32*KiB,scAllH+28u*512u,scAllH+29u*512u);
        aoSetVFix<0u>();

        aoWaitCb1(); aoMadPairA(32768u+16384u,32768u);
        aoDrainPairB(64*KiB);
        if constexpr (HasNext) aoLoadCb0(wSlot0+0u);
        copy_cbuf_to_ubuf(ptr(rowScUb),cache(rowScL1+m*4u),0,1,8,0,0);
        set_flag(PIPE_MTE1,PIPE_V,EVENT_ID4);
        aoDequant2M32<false>(16*KiB,64*KiB,scAllH+28u*512u,scAllH+29u*512u);
        aoSetVFix<1u>();

        aoMadPairB(32768u+16384u+4096u,32768u);
        aoDrainPairA(32*KiB);
        aoDequant2M32<false>(0u,32*KiB,scAllH+30u*512u,scAllH+31u*512u);
        wait_flag(PIPE_MTE1,PIPE_V,EVENT_ID4);
        if constexpr (IsAw4) {
            WaitFlag<HardEvent::MTE2_V>(7);
            aw4ApplyChunk4MBiasFast(0u,32u*KiB,wSlot0,wSlot1,gsumUb,0u);
        }
        const U live0=(live64>32u) ? 32u : live64;
        aoCastScaleCheck32(32*KiB,0u,rowScUb);
        SetFlag<HardEvent::V_MTE3>(4); WaitFlag<HardEvent::V_MTE3>(4);
        copy_ubuf_to_gm(aoOut+m*8192u+nt*1024u,ptr(32*KiB),0,live0,32,0,224);
        SetFlag<HardEvent::MTE3_V>(4);

        if constexpr (HasNext) {
            aoWaitCb0(); aoWaitCa(); aoMadPairA(0u,0u);
        }
        aoDrainPairB(64*KiB);
        if constexpr (HasNext) {
            aoLoadCb1(wSlot0+32768u);
            aoLoadCa(32768u,aSlot0,1u);
            aoSignalCa();
            SetFlag<HardEvent::MTE1_MTE2>(6); WaitFlag<HardEvent::MTE1_MTE2>(6);
        }
        if (live64>32u) {
            aoDequant2M32<false>(16*KiB,64*KiB,scAllH+30u*512u,scAllH+31u*512u);
            if constexpr (IsAw4) {
                aw4ApplyChunk4MBiasFast(16u*KiB,64u*KiB,wSlot0,wSlot1,gsumUb,64u);
            }
            aoCastScaleCheck32(64*KiB,16*KiB,rowScUb+128u);
            SetFlag<HardEvent::V_MTE3>(5); WaitFlag<HardEvent::V_MTE3>(5);
            copy_ubuf_to_gm(aoOut+(m+32u)*8192u+nt*1024u,ptr(64*KiB),0,live64-32u,32,0,224);
        }
        SetFlag<HardEvent::MTE3_V>(5);
    }

    __aicore__ __attribute__((noinline)) void residual() {
        LoadFbufOnce();
        set_fpc(0ULL);
        const bool isAw4=(aw4Attn!=0u);
        const U wCh     =isAw4 ? W4Aw4 : W4;
        const U wStride=2u*wCh, ntBytes=4u*wCh;
        constexpr U wSlot0=0u;
        const U wSlot1  =isAw4 ? 272u*KiB : 264u*KiB;
        const U aSlot0  =isAw4 ? 544u*KiB : 528u*KiB;
        const U rowScL1 =isAw4 ? 800u*KiB : 784u*KiB;
        constexpr U scAllH=96u*KiB, rowScUb=112u*KiB;
        static_assert(2u*W4Aw4==272u*KiB && 816u*KiB+2u*KiB<=1008u*KiB && rowScUb+256u<=Health);
        GM_ADDR aoW=weights+64ULL*wCh;
        GM_ADDR aoOut=work+(aoTo248 ? Ap : Ao);
        const U totalH64=(valid+63u)/64u;
        const U lastM=(totalH64-1u)*64u;

        ingress(rowScL1,work+Sc4,16384u);
        if (isAw4) {
            constexpr U gsumGmBase=Meta+6144u*KiB;
            for (U t=0u;t<totalH64;++t) {
                edge<HardEvent::MTE1_MTE2>();
                loadA8Half64Pass(aSlot0,t,0u);
                edge<HardEvent::MTE2_MTE1>();
                aw4ComputeGsum2048ToUb(aSlot0,0u,64u*KiB);
                edge<HardEvent::MTE1_MTE2>();
                loadA8Half64Pass(aSlot0,t,4u);
                edge<HardEvent::MTE2_MTE1>();
                aw4ComputeGsum2048ToUb(aSlot0,0u,66u*KiB);
                write(work+gsumGmBase+t*4096u,64u*KiB,4096u);
            }
            edge<HardEvent::MTE3_MTE2>();
        }
        loadW2Pair(wSlot0,aoW,isAw4);
        SetFlag<HardEvent::MTE2_MTE1>(0);

        for (U nt=0;nt<8u;++nt) {
            WaitFlag<HardEvent::MTE2_MTE1>(0);
            loadW2Pair(wSlot1,aoW+nt*ntBytes+wStride,isAw4);
            SetFlag<HardEvent::MTE2_MTE1>(1);

            edge<HardEvent::V_MTE1>();
            copy_cbuf_to_ubuf(ptr(scAllH+0u*KiB), cache(wSlot0+131072u),     0,1,128,0,0);
            copy_cbuf_to_ubuf(ptr(scAllH+4u*KiB), cache(wSlot0+wCh+131072u), 0,1,128,0,0);
            WaitFlag<HardEvent::MTE2_MTE1>(1);
            copy_cbuf_to_ubuf(ptr(scAllH+8u*KiB), cache(wSlot1+131072u),     0,1,128,0,0);
            copy_cbuf_to_ubuf(ptr(scAllH+12u*KiB),cache(wSlot1+wCh+131072u), 0,1,128,0,0);
            edge<HardEvent::MTE1_V>();

            edge<HardEvent::MTE1_MTE2>();
            loadA8Half64Pass(aSlot0,0u,0u);
            SetFlag<HardEvent::MTE2_MTE1>(6); WaitFlag<HardEvent::MTE2_MTE1>(6);
            edge<HardEvent::V_MTE1>();
            aoLoadCa(0u,aSlot0,0u);
            aoLoadCb0(wSlot0+0u);
            aoLoadCb1(wSlot0+32768u);
            aoLoadCa(32768u,aSlot0,1u);
            aoSignalCa();

            SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::MTE3_V>(4); SetFlag<HardEvent::MTE3_V>(5);
            aoWaitCb0();
            aoMadPairA(0u,0u);

            if (isAw4) {
                for (U m=0u;m<lastM;m+=64u) {
                    const U gH64=m/64u;
                    aoTileCont<true, true>(nt,m,64u,gH64,gH64+1u,aoOut);
                }
                {
                    const U gH64=lastM/64u;
                    const U rem=valid-lastM;
                    const U liveL=(rem>64u) ? 64u : rem;
                    aoTileCont<false, true>(nt,lastM,liveL,gH64,gH64,aoOut);
                }
            } else {
                for (U m=0u;m<lastM;m+=64u) {
                    const U gH64=m/64u;
                    aoTileCont<true, false>(nt,m,64u,gH64,gH64+1u,aoOut);
                }
                {
                    const U gH64=lastM/64u;
                    const U rem=valid-lastM;
                    const U liveL=(rem>64u) ? 64u : rem;
                    aoTileCont<false, false>(nt,lastM,liveL,gH64,gH64,aoOut);
                }
            }

            WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
            WaitFlag<HardEvent::MTE3_V>(4); WaitFlag<HardEvent::MTE3_V>(5);

            edge<HardEvent::MTE1_MTE2>();
            const U nextNt=(nt==7u) ? 7u : (nt+1u);
            loadW2Pair(wSlot0,aoW+nextNt*ntBytes,isAw4);
            SetFlag<HardEvent::MTE2_MTE1>(0);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        edge<HardEvent::MTE3_MTE2>();
        if (skipInject) return;
        for (U m=0;m<valid;m+=64) {
            U rows=valid-m<64 ? valid-m : 64;
            read(T,work+Inj+m*16,1024);
            for (U stream=0;stream<4;++stream) {
                auto coeff=fp(T)+stream,scale=fp(Tmp);
                __VEC_SCOPE__ {
                    U n=64,v=rows; Mask all=Reg::UpdateMask<float>(n),active=Reg::UpdateMask<float>(v);
                    I idx; F g,z; Reg::Arange<int32_t>(idx,0); Reg::Muls(idx,idx,4,all);
                    Reg::Gather(g,coeff,(Index&)idx,all); Reg::Duplicate(z,0.f,all);
                    Reg::Select(g,g,z,active); Reg::StoreAlign(scale,g,all);
                }
                vectorDone(); verify(Tmp,64,0.f,2.f);
                if (rows<64) fill(0,0,16384);
                for (U col=0;col<2048;col+=128) {
                    auto dst=work+(m*8192+stream*2048+col)*4;
                    read(0,work+Ao+(m*2048+col)*4,512,rows,7680);
                    read(D,dst,512,rows,32256); rowMul<128>(0,Tmp);
                    Add(f(0),f(0),f(D),8192); vectorDone(); verify(0,8192); write(dst,0,512,rows,32256);
                }
            }
        }
    }
