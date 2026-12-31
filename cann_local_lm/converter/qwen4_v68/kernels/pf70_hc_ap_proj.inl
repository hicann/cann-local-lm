    // AP: two M32 passes share each pair of K128 weights. The five LocalTensors
    // in pf70_hc_ap all start at byte zero in distinct CCE address spaces. Use
    // their byte offsets directly in the unrolled loop: re-reading the tensor
    // descriptors after each intrinsic otherwise costs ~10 LD_IOs per VF.
    __aicore__ __attribute__((always_inline)) inline __cbuf__ uint8_t* apL1(U off) {
        return reinterpret_cast<__cbuf__ uint8_t*>(uintptr_t(off));
    }
    __aicore__ __attribute__((always_inline)) inline Halves apUb(U off) {
        return reinterpret_cast<Halves>(uintptr_t(off));
    }
    __aicore__ __attribute__((always_inline)) inline void loadA2M64(U a2Slot, U m64) {
        for (U ks = 0; ks != 4; ++ks)
            copy_gm_to_cbuf(cache(a2Slot + ks * 32768), gm + nz(A2, m64, ks * 512), 0, 16, 64, 64, 0, PAD_NONE);
    }
    template<U Slot> __aicore__ __attribute__((always_inline)) inline void apSignalCb() { SetFlag<HardEvent::MTE1_M>(Slot); }
    template<U Slot> __aicore__ __attribute__((always_inline)) inline void apWaitCb() { WaitFlag<HardEvent::MTE1_M>(Slot); }
    template<bool IsId1> __aicore__ __attribute__((always_inline)) inline void setVFix()  { if constexpr (IsId1) set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);  else set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); }
    template<bool IsId1> __aicore__ __attribute__((always_inline)) inline void waitVFix() { if constexpr (IsId1) wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1); else wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); }

    __aicore__ __attribute__((always_inline)) inline void loadA2CaGPair(U caOff, U a2Slot, U ks, U g) {
        auto ca = reinterpret_cast<__ca__ uint8_t*>(uintptr_t(caOff + g * 8192u));
        U base = a2Slot + ks * 32768u + (g & 2u) * 8192u + (g & 1u) * 1024u;
        load_cbuf_to_ca(ca,        apL1(base),         0, 4, 4, 0, 0, inc);
        load_cbuf_to_ca(ca + 2048, apL1(base + 512u),  0, 4, 4, 0, 0, inc);
        load_cbuf_to_ca(ca + 4096, apL1(base + 8192u), 0, 4, 4, 0, 0, inc);
        load_cbuf_to_ca(ca + 6144, apL1(base + 8704u), 0, 4, 4, 0, 0, inc);
    }
    __aicore__ __attribute__((always_inline)) inline void loadA2CaPair(U caOff, U a2Slot, U ks) {
        for (U g = 0; g != 4; ++g) loadA2CaGPair(caOff, a2Slot, ks, g);
    }
    template<U Sub>
    __aicore__ __attribute__((always_inline)) inline void apMadPair(U caOff, U cbOff) {
        auto xa = reinterpret_cast<__ca__ int8_t*>(uintptr_t(caOff));
        auto yb = reinterpret_cast<__cb__ int8_t*>(uintptr_t(cbOff));
        auto cc = reinterpret_cast<__cc__ int32_t*>(uintptr_t(Sub * 65536));
        WaitFlag<HardEvent::FIX_M>(Sub + 2);
        mad_s8s4(cc,        xa,        yb,         0, 32, 128, 256, 0, false, false, true);
        SetFlag<HardEvent::M_FIX>(Sub + 2);
        WaitFlag<HardEvent::FIX_M>(Sub);
        mad_s8s4(cc + 8192, xa + 4096, yb + 16384, 0, 32, 128, 256, 0, false, false, true);
        SetFlag<HardEvent::M_FIX>(Sub);
    }
    template<U Sub, U Slot = 0, bool Refill = false>
    __aicore__ __attribute__((always_inline)) inline void apDrainPair(U wOff = 0) {
        constexpr bool IsId1 = Sub != 0;
        constexpr U fOff = (Sub + 1) * 32768;
        auto cc = reinterpret_cast<__cc__ int32_t*>(uintptr_t(Sub * 65536));
        auto cb = reinterpret_cast<__cb__ uint8_t*>(uintptr_t(Slot * 32768));
        WaitFlag<HardEvent::M_FIX>(Sub + 2); waitVFix<IsId1>();
        copy_matrix_cc_to_ub(apUb(fOff), cc, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(Sub + 2);
        if constexpr (IsId1) { set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1); }
        else                 { set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0); }
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        // Only sub1 retires B. Its first MAD has released the low 16 KiB;
        // overlap that refill with the second drain, not the second B read.
        static_assert(!Refill || Sub == 1);
        if constexpr (Refill) load_cbuf_to_cb(cb, apL1(wOff), 0, 32, 1, 0, 0, inc);
        WaitFlag<HardEvent::M_FIX>(Sub);
        copy_matrix_cc_to_ub(apUb(fOff + 16384), cc + 8192, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(Sub);
        if constexpr (IsId1) { set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1); }
        else                 { set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0); }
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        if constexpr (Refill) {
            load_cbuf_to_cb(cb + 16384, apL1(wOff + 16384), 0, 32, 1, 0, 0, inc);
            apSignalCb<Slot>();
        }
    }
    template<bool First, bool Last>
    __aicore__ __attribute__((always_inline)) inline void apPairVF(U fOff, U aOff, U sOff, U tOff) {
        auto fx = apUb(fOff), acc = apUb(aOff);
        auto sc = apUb(sOff), row = apUb(tOff);
        __VEC_SCOPE__ {
            U n = 128; Mask m = Reg::UpdateMask<half>(n);
            HVec s0, s1, s2, s3;
            Reg::LoadAlign(s0, sc);       Reg::LoadAlign(s1, sc + 128);
            Reg::LoadAlign(s2, sc + 256); Reg::LoadAlign(s3, sc + 384);
            #pragma nounroll
            for (U r = 0; r < 32; r += 2) {
                HVec p0, q0, a0, p1, q1, a1, p2, q2, a2, p3, q3, a3;
                HVec rs0, rs1;
                if constexpr (Last) {
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(rs0, row + r + 0u);
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(rs1, row + r + 1u);
                }
                if constexpr (!First) Reg::LoadAlign(a0, acc + r * 256 + 0u);
                Reg::LoadAlign(p0, fx + r * 256 + 0u);
                if constexpr (!First) Reg::LoadAlign(a1, acc + r * 256 + 128u);
                Reg::LoadAlign(p1, fx + r * 256 + 128u);
                if constexpr (!First) Reg::LoadAlign(a2, acc + r * 256 + 256u);
                Reg::LoadAlign(p2, fx + r * 256 + 256u);
                if constexpr (!First) Reg::LoadAlign(a3, acc + r * 256 + 384u);
                Reg::LoadAlign(p3, fx + r * 256 + 384u);
                if constexpr (First) { Reg::Mul(a0, p0, s0, m); } else { Reg::Mula(a0, p0, s0, m); }
                if constexpr (First) { Reg::Mul(a1, p1, s1, m); } else { Reg::Mula(a1, p1, s1, m); }
                if constexpr (First) { Reg::Mul(a2, p2, s0, m); } else { Reg::Mula(a2, p2, s0, m); }
                if constexpr (First) { Reg::Mul(a3, p3, s1, m); } else { Reg::Mula(a3, p3, s1, m); }
                Reg::LoadAlign(q0, fx + r * 256 + 8192u);
                Reg::LoadAlign(q1, fx + r * 256 + 8320u);
                Reg::LoadAlign(q2, fx + r * 256 + 8448u);
                Reg::LoadAlign(q3, fx + r * 256 + 8576u);
                Reg::Mula(a0, q0, s2, m); Reg::Mula(a1, q1, s3, m);
                Reg::Mula(a2, q2, s2, m); Reg::Mula(a3, q3, s3, m);
                if constexpr (Last) {
                    Reg::Mul(a0, a0, rs0, m); Reg::Mul(a1, a1, rs0, m);
                    Reg::Mul(a2, a2, rs1, m); Reg::Mul(a3, a3, rs1, m);
                }
                Reg::StoreAlign(acc + r * 256 + 0u,   a0, m);
                Reg::StoreAlign(acc + r * 256 + 128u, a1, m);
                Reg::StoreAlign(acc + r * 256 + 256u, a2, m);
                Reg::StoreAlign(acc + r * 256 + 384u, a3, m);
            }
        }
        vectorDone();
    }

    template<bool Plane1, bool HasNext>
    __aicore__ __attribute__((always_inline)) inline void apTileCont(
            U a2Cur, U a2Nxt, U sc2HOff, GM_ADDR outGm, U mPrefetch, U mTile) {
        const U wCh            = aw4Attn ? W4Aw4 : W4;
        const U wStride        = aw4Attn ? 272u * KiB : 264u * KiB;
        constexpr U ACC_OFF    = 0;
        constexpr U F_EV_OFF   = 32 * KiB;
        constexpr U F_OD_OFF   = 64 * KiB;
        constexpr bool F_EV_ID = false;
        constexpr bool F_OD_ID = true;
        constexpr U SCH        = Plane1 ? 104 * KiB : 96 * KiB;
        const U wCur           = Plane1 ? wStride : 0u;
        const U wNxt           = Plane1 ? 0u      : wStride;
        U a2NextTile = Plane1 ? a2Nxt : a2Cur;

        // Quad 0 (reads ca[0..32K), progressively reloads ca[0..32K) with ks=2 of a2Cur)
        {
            apMadPair<1>(8192, 0);
            apDrainPair<0>();
            loadA2CaGPair(0, a2Cur, 2, 0);
            WaitFlag<HardEvent::MTE3_V>(5);
            apPairVF<true, false>(F_EV_OFF, ACC_OFF + 0, SCH + 0, sc2HOff + 0);
            setVFix<F_EV_ID>();

            apWaitCb<1>(); apMadPair<0>(16384, 32768);
            apDrainPair<1, 0, true>(wCur + 65536);
            loadA2CaGPair(0, a2Cur, 2, 1);
            WaitFlag<HardEvent::MTE3_V>(4);
            apPairVF<true, false>(F_OD_OFF, ACC_OFF + 16384, SCH + 0, sc2HOff + 64);
            setVFix<F_OD_ID>();

            apMadPair<1>(24576, 32768);
            apDrainPair<0>();
            loadA2CaGPair(0, a2Cur, 2, 2);
            apPairVF<false, false>(F_EV_OFF, ACC_OFF + 0, SCH + 1024, sc2HOff + 0);
            setVFix<F_EV_ID>();

            // B0 was issued after the preceding quad's last CA load (also
            // true at tile boundaries). Its MTE1_M covers both operands.
            apWaitCb<0>(); apMadPair<0>(32768, 0);
            apDrainPair<1, 1, true>(wCur + 65536 + 32768);
            loadA2CaGPair(0, a2Cur, 2, 3);
            apPairVF<false, false>(F_OD_OFF, ACC_OFF + 16384, SCH + 1024, sc2HOff + 64);
            setVFix<F_OD_ID>();
        }

        // Quad 1 (reads ca[32K..64K), progressively reloads ca[32K..64K) with ks=3 of a2Cur)
        {
            apMadPair<1>(32768 + 8192, 0);
            apDrainPair<0>();
            loadA2CaGPair(32768, a2Cur, 3, 0);
            apPairVF<false, false>(F_EV_OFF, ACC_OFF + 0, SCH + 2048, sc2HOff + 0);
            setVFix<F_EV_ID>();

            apWaitCb<1>(); apMadPair<0>(32768 + 16384, 32768);
            apDrainPair<1, 0, true>(wCur + wCh);
            loadA2CaGPair(32768, a2Cur, 3, 1);
            apPairVF<false, false>(F_OD_OFF, ACC_OFF + 16384, SCH + 2048, sc2HOff + 64);
            setVFix<F_OD_ID>();

            apMadPair<1>(32768 + 24576, 32768);
            apDrainPair<0>();
            loadA2CaGPair(32768, a2Cur, 3, 2);
            apPairVF<false, false>(F_EV_OFF, ACC_OFF + 0, SCH + 3072, sc2HOff + 0);
            setVFix<F_EV_ID>();

            apWaitCb<0>(); apMadPair<0>(0, 0);
            apDrainPair<1, 1, true>(wCur + wCh + 32768);
            loadA2CaGPair(32768, a2Cur, 3, 3);
            apPairVF<false, false>(F_OD_OFF, ACC_OFF + 16384, SCH + 3072, sc2HOff + 64);
            setVFix<F_OD_ID>();
        }

        // Quad 2 (reads ca[0..32K), progressively reloads ca[0..32K) with next tile ks=0!)
        if constexpr (Plane1 && HasNext) {
            WaitFlag<HardEvent::MTE2_MTE1>(6);
            // All reads of a2Cur finished with ks=3 above. Start the next
            // 128 KiB ingress now, before either next-tile CA quad.
            SetFlag<HardEvent::MTE1_MTE2>(6); WaitFlag<HardEvent::MTE1_MTE2>(6);
            if (mPrefetch) loadA2M64(a2Cur, mPrefetch);
            SetFlag<HardEvent::MTE2_MTE1>(6);
        }
        {
            apMadPair<1>(8192, 0);
            apDrainPair<0>();
            if constexpr (HasNext) loadA2CaGPair(0, a2NextTile, 0, 0);
            apPairVF<false, false>(F_EV_OFF, ACC_OFF + 0, SCH + 4096, sc2HOff + 0);
            setVFix<F_EV_ID>();

            apWaitCb<1>(); apMadPair<0>(16384, 32768);
            apDrainPair<1, 0, true>(wCur + wCh + 65536);
            if constexpr (HasNext) loadA2CaGPair(0, a2NextTile, 0, 1);
            apPairVF<false, false>(F_OD_OFF, ACC_OFF + 16384, SCH + 4096, sc2HOff + 64);
            setVFix<F_OD_ID>();

            apMadPair<1>(24576, 32768);
            apDrainPair<0>();
            if constexpr (HasNext) loadA2CaGPair(0, a2NextTile, 0, 2);
            apPairVF<false, false>(F_EV_OFF, ACC_OFF + 0, SCH + 5120, sc2HOff + 0);
            setVFix<F_EV_ID>();

            apWaitCb<0>(); apMadPair<0>(32768, 0);
            apDrainPair<1, 1, true>(wCur + wCh + 65536 + 32768);
            if constexpr (HasNext) loadA2CaGPair(0, a2NextTile, 0, 3);
            apPairVF<false, false>(F_OD_OFF, ACC_OFF + 16384, SCH + 5120, sc2HOff + 64);
            setVFix<F_OD_ID>();
        }

        // Quad 3: next tile ks=1 + early half-tile MTE3.
        {
            apMadPair<1>(32768 + 8192, 0);
            apDrainPair<0>();
            if constexpr (HasNext) loadA2CaGPair(32768, a2NextTile, 1, 0);
            apPairVF<false, false>(F_EV_OFF, ACC_OFF + 0, SCH + 6144, sc2HOff + 0);
            setVFix<F_EV_ID>();

            apWaitCb<1>(); apMadPair<0>(32768 + 16384, 32768);
            apDrainPair<1, 0, HasNext>(wNxt);
            if constexpr (HasNext) loadA2CaGPair(32768, a2NextTile, 1, 1);
            apPairVF<false, false>(F_OD_OFF, ACC_OFF + 16384, SCH + 6144, sc2HOff + 64);
            setVFix<F_OD_ID>();

            apMadPair<1>(32768 + 24576, 32768);
            apDrainPair<0>();
            if constexpr (HasNext) loadA2CaGPair(32768, a2NextTile, 1, 2);
            if (aw4Attn) {
                apPairVF<false, false>(F_EV_OFF, ACC_OFF + 0, SCH + 7168, sc2HOff + 0);
                aw4ApplyPlaneMBiasFast<true>(ACC_OFF + 0, F_EV_OFF, wCur, 800u * KiB + mTile * 2048u, sc2HOff + 0, 0u);
            } else {
                apPairVF<false, true>(F_EV_OFF, ACC_OFF + 0, SCH + 7168, sc2HOff + 0);
            }
            SetFlag<HardEvent::V_MTE3>(5); WaitFlag<HardEvent::V_MTE3>(5);
            copy_ubuf_to_gm(outGm, ptr(ACC_OFF), 0, 1, 512, 0, 0);
            SetFlag<HardEvent::MTE3_V>(5);
            setVFix<F_EV_ID>();

            if constexpr (HasNext) {
                apWaitCb<0>(); apMadPair<0>(0, 0);
            }
            apDrainPair<1, 1, HasNext>(wNxt + 32768);
            if constexpr (HasNext) loadA2CaGPair(32768, a2NextTile, 1, 3);
            if (aw4Attn) {
                apPairVF<false, false>(F_OD_OFF, ACC_OFF + 16384, SCH + 7168, sc2HOff + 64);
                aw4ApplyPlaneMBiasFast<false>(ACC_OFF + 16384, F_OD_OFF, wCur, 800u * KiB + mTile * 2048u, sc2HOff + 64, 64u);
            } else {
                apPairVF<false, true>(F_OD_OFF, ACC_OFF + 16384, SCH + 7168, sc2HOff + 64);
            }
            setVFix<F_OD_ID>();

            SetFlag<HardEvent::V_MTE3>(5); WaitFlag<HardEvent::V_MTE3>(5);
            copy_ubuf_to_gm(outGm + 16384, ptr(ACC_OFF + 16384), 0, 1, 512, 0, 0);
            SetFlag<HardEvent::MTE3_V>(4);
        }
    }

    __aicore__ __attribute__((noinline)) void projectAP() {
        const U wCh      = aw4Attn ? W4Aw4 : W4;
        const U wStride  = aw4Attn ? 272u * KiB : 264u * KiB;
        const U a2Slot0  = aw4Attn ? 544u * KiB : 528u * KiB;
        const U a2Slot1  = aw4Attn ? 672u * KiB : 656u * KiB;
        constexpr U GSUM_L1  = 800u * KiB; // 128 KiB [800K..928K): ALL 4096 rows x 16 groups FP16 G_sum!
        constexpr U SC2H_UB  = 112u * KiB; //   8 KiB [112K..120K): ALL 4096 FP16 SC2H UB-resident!
        static_assert(2u * W4 == 264u * KiB && 2u * W4Aw4 == 272u * KiB &&
                      GSUM_L1 + 128u * KiB <= 1008u * KiB && SC2H_UB + 8u * KiB <= Side);
        set_fpc(0ULL);

        bool qsa = layer % 4 == 3;
        U nPlanes = qsa ? 36u : 48u;
        bool grpMode = (apMode == 2u || apMode == 3u);
        U pLo = (apMode == 0u ? 0u : argLo);
        U pHi = (apMode == 0u ? nPlanes : argHi);
        U nPairs = grpMode ? 3u * (argHi - argLo) : ((pHi - pLo) / 2u);

        read(0, gm + SC2, 16 * KiB);
        Cast(h(SC2H_UB), f(0), RoundMode::CAST_NONE, 4096); vectorDone();

        U valid64 = (valid + 63u) / 64u;
        U nMain   = (valid64 - 1u) / 2u;
        U mRem    = nMain * 2u;

        // Precompute G_sum[valid64, 16, 64] FP16 ONCE into L1[800K..928K) for ALL planes!
        if (aw4Attn) {
            for (U mt = 0u; mt != valid64; ++mt) {
                edge<HardEvent::MTE1_MTE2>();
                loadA2M64(a2Slot0, mt * 64u);
                edge<HardEvent::MTE2_MTE1>();
                aw4ComputeGsum2048ToUb(a2Slot0, 0u, 64u * KiB);
                push(GSUM_L1 + mt * 2048u, 64u * KiB, 2048u);
            }
        }

        U grp = argLo, sub = 0u;
        for (U pi = 0; pi != nPairs; ++pi) {
            U plane0 = grpMode ? (2u * sub) * 8u + grp : pLo + 2u * pi;
            U plane1 = grpMode ? (2u * sub + 1u) * 8u + grp : plane0 + 1u;
            for (U p = 0; p != 2; ++p) {
                U nt = (p == 0) ? plane0 : plane1;
                U base = qsa && nt >= 32 ? extra + (nt - 32) * 2 * wCh : nt * 2 * wCh;
                ingress(p * wStride, trunk + base, 2 * wCh);
            }
            edge<HardEvent::V_MTE1>();
            copy_cbuf_to_ubuf(ptr(96 * KiB),  cache(131072),                   0, 1, 128, 0, 0);
            copy_cbuf_to_ubuf(ptr(100 * KiB), cache(wCh + 131072),             0, 1, 128, 0, 0);
            copy_cbuf_to_ubuf(ptr(104 * KiB), cache(wStride + 131072),         0, 1, 128, 0, 0);
            copy_cbuf_to_ubuf(ptr(108 * KiB), cache(wStride + wCh + 131072),   0, 1, 128, 0, 0);
            edge<HardEvent::MTE1_V>();

            edge<HardEvent::MTE1_MTE2>();
            loadA2M64(a2Slot0, 0);
            SetFlag<HardEvent::MTE2_MTE1>(6); WaitFlag<HardEvent::MTE2_MTE1>(6);
            if (valid64 > 1u) loadA2M64(a2Slot1, 64u);
            SetFlag<HardEvent::MTE2_MTE1>(6);

            edge<HardEvent::V_MTE1>();
            loadA2CaPair(0, a2Slot0, 0);
            load_cbuf_to_cb(reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr()), cache(0), 0, 64, 1, 0, 0, inc);
            apSignalCb<0>();
            load_cbuf_to_cb(reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr()) + 32768, cache(32768), 0, 64, 1, 0, 0, inc);
            apSignalCb<1>();
            loadA2CaPair(32768, a2Slot0, 1);

            SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::FIX_M>(2); SetFlag<HardEvent::FIX_M>(3);
            setVFix<false>(); setVFix<true>();
            SetFlag<HardEvent::MTE3_V>(5); SetFlag<HardEvent::MTE3_V>(4);
            apWaitCb<0>(); apMadPair<0>(0, 0);

            for (U p2 = 0; p2 != nMain; ++p2) {
                U m0 = p2 * 2u;
                U m1 = m0 + 1u;
                U pf0 = (m0 + 2u < valid64) ? (m0 + 2u) * 64u : 0u;
                U pf1 = (m1 + 2u < valid64) ? (m1 + 2u) * 64u : 0u;
                apTileCont<false, true>(a2Slot0, a2Slot1, SC2H_UB + m0 * 128, gm + Phase + (plane0 * 4096 + m0 * 64) * 512, 0,   m0);
                apTileCont<true,  true>(a2Slot0, a2Slot1, SC2H_UB + m0 * 128, gm + Phase + (plane1 * 4096 + m0 * 64) * 512, pf0, m0);
                apTileCont<false, true>(a2Slot1, a2Slot0, SC2H_UB + m1 * 128, gm + Phase + (plane0 * 4096 + m1 * 64) * 512, 0,   m1);
                apTileCont<true,  true>(a2Slot1, a2Slot0, SC2H_UB + m1 * 128, gm + Phase + (plane1 * 4096 + m1 * 64) * 512, pf1, m1);
            }
            if (mRem + 1u == valid64) {
                apTileCont<false, true> (a2Slot0, a2Slot1, SC2H_UB + mRem * 128, gm + Phase + (plane0 * 4096 + mRem * 64) * 512, 0, mRem);
                apTileCont<true,  false>(a2Slot0, a2Slot1, SC2H_UB + mRem * 128, gm + Phase + (plane1 * 4096 + mRem * 64) * 512, 0, mRem);
            } else {
                apTileCont<false, true> (a2Slot0, a2Slot1, SC2H_UB + mRem * 128,        gm + Phase + (plane0 * 4096 + mRem * 64) * 512, 0, mRem);
                apTileCont<true,  true> (a2Slot0, a2Slot1, SC2H_UB + mRem * 128,        gm + Phase + (plane1 * 4096 + mRem * 64) * 512, 0, mRem);
                apTileCont<false, true> (a2Slot1, a2Slot0, SC2H_UB + (mRem + 1u) * 128, gm + Phase + (plane0 * 4096 + (mRem + 1u) * 64) * 512, 0, mRem + 1u);
                apTileCont<true,  false>(a2Slot1, a2Slot0, SC2H_UB + (mRem + 1u) * 128, gm + Phase + (plane1 * 4096 + (mRem + 1u) * 64) * 512, 0, mRem + 1u);
            }

            WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
            WaitFlag<HardEvent::FIX_M>(2); WaitFlag<HardEvent::FIX_M>(3);
            waitVFix<false>(); waitVFix<true>();
            WaitFlag<HardEvent::MTE3_V>(4); WaitFlag<HardEvent::MTE3_V>(5);
            WaitFlag<HardEvent::MTE2_MTE1>(6);

            U padRow = valid64 * 64u;
            if (padRow < padded) {
                fill(0, 0, 8192);
                edge<HardEvent::V_MTE3>();
                for (U row = padRow; row < padded; row += 64u) {
                    copy_ubuf_to_gm(gm + Phase + (plane0 * 4096 + row) * 512, ptr(0), 0, 1, 1024, 0, 0);
                    copy_ubuf_to_gm(gm + Phase + (plane1 * 4096 + row) * 512, ptr(0), 0, 1, 1024, 0, 0);
                }
                edge<HardEvent::MTE3_V>();
            }
            edge<HardEvent::MTE3_MTE2>();
            if (grpMode) {
                ++sub;
                if (sub == 3u) { sub = 0u; ++grp; }
            }
        }
    }
