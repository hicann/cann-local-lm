    // WAVE-6F: M=32 5-pipe overlapped upVecFused writing M_raw (|M_raw|<=16) + fused maxH!
    template<bool FirstS, bool LastS, bool FirstHalf, bool Sub1>
    __aicore__ __attribute__((always_inline)) inline void upVecFused_M32_Raw(
            U fixOff, U xnOff, U accOff, U wsHalfOff) {
        half loH = static_cast<half>(-10.5f), hiH = static_cast<half>(10.5f), oneH = static_cast<half>(1.0f);
        half qH  = static_cast<half>(0.25f);
        auto fixH  = reinterpret_cast<Halves>(ptr(fixOff));
        auto xnH   = reinterpret_cast<Halves>(ptr(xnOff));
        auto accH  = reinterpret_cast<Halves>(ptr(accOff));
        auto metaH = reinterpret_cast<Halves>(ptr(96 * KiB));
        constexpr U SD_BASE  = Sub1 ? 2080u : 2048u;
        constexpr U MAX_BASE = Sub1 ? 6400u : 2304u;
        if constexpr (!LastS) {
            __VEC_SCOPE__ {
                U n = 128; Mask m = Reg::UpdateMask<half>(n);
                HVec w0, w1, u0, u1, g0, g1, x0, x1, a0, a1;
                Reg::LoadAlign(w0, metaH + wsHalfOff); Reg::LoadAlign(w1, metaH + wsHalfOff + 128);
                #pragma nounroll
                for (U r = 0; r < 32; ++r) {
                    HVec nds; Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(nds, metaH + SD_BASE + r);
                    U ro = r * 256;
                    Reg::LoadAlign(u0, fixH + ro);       Reg::LoadAlign(u1, fixH + ro + 128);
                    Reg::Mul(u0, u0, w0, m);             Reg::Mul(u1, u1, w1, m);
                    Reg::Mul(u0, u0, nds, m);            Reg::Mul(u1, u1, nds, m);
                    sigmoidFastPairNegF16(g0, g1, u0, u1, loH, hiH, oneH, m);
                    Reg::LoadAlign(x0, xnH + ro);        Reg::LoadAlign(x1, xnH + ro + 128);
                    if constexpr (FirstS) {
                        Reg::Mul(a0, x0, g0, m);         Reg::Mul(a1, x1, g1, m);
                    } else {
                        Reg::LoadAlign(a0, accH + ro);   Reg::LoadAlign(a1, accH + ro + 128);
                        Reg::Mula(a0, x0, g0, m);        Reg::Mula(a1, x1, g1, m);
                    }
                    Reg::StoreAlign(accH + ro, a0, m);   Reg::StoreAlign(accH + ro + 128, a1, m);
                }
            }
        } else {
            __VEC_SCOPE__ {
                U n = 128; Mask m = Reg::UpdateMask<half>(n);
                HVec w0, w1, u0, u1, g0, g1, x0, x1, a0, a1;
                Reg::LoadAlign(w0, metaH + wsHalfOff); Reg::LoadAlign(w1, metaH + wsHalfOff + 128);
                #pragma nounroll
                for (U r = 0; r < 32; ++r) {
                    HVec nds; Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(nds, metaH + SD_BASE + r);
                    U ro = r * 256;
                    Reg::LoadAlign(u0, fixH + ro);       Reg::LoadAlign(u1, fixH + ro + 128);
                    Reg::Mul(u0, u0, w0, m);             Reg::Mul(u1, u1, w1, m);
                    Reg::Mul(u0, u0, nds, m);            Reg::Mul(u1, u1, nds, m);
                    sigmoidFastPairNegF16(g0, g1, u0, u1, loH, hiH, oneH, m);
                    Reg::LoadAlign(x0, xnH + ro);        Reg::LoadAlign(x1, xnH + ro + 128);
                    Reg::LoadAlign(a0, accH + ro);       Reg::LoadAlign(a1, accH + ro + 128);
                    Reg::Mula(a0, x0, g0, m);            Reg::Mula(a1, x1, g1, m);
                    Reg::Muls(a0, a0, qH, m);            Reg::Muls(a1, a1, qH, m);
                    Reg::StoreAlign(accH + ro, a0, m);   Reg::StoreAlign(accH + ro + 128, a1, m);
                    Reg::Abs(u0, a0, m);                 Reg::Abs(u1, a1, m);
                    Reg::Max(u0, u0, u1, m);
                    if constexpr (!FirstHalf) {
                        Reg::LoadAlign(u1, metaH + MAX_BASE + r * 128);
                        Reg::Max(u0, u0, u1, m);
                    }
                    Reg::StoreAlign(metaH + MAX_BASE + r * 128, u0, m);
                }
            }
        }
        vectorDone();
    }

    // =========================================================================
    // 2B. WAVE-6H: M=64 SPLIT-32 5-PIPE PING-PONG upProject (2x fewer L0B loads & cold starts!)
    //     - Loads W[s] (64 KiB) into L0B ONCE for BOTH sub0 (rows 0..31) & sub1 (rows 32..63)!
    //     - FIX0/FIX1 (2x16K) + XN0/XN1 (2x16K) + ACC0+ACC1 (32K contig) + SC_W (4K once/cp)
    //     - Cube(s+1) + FIX + MTE1(XN) + MTE2(XN next m64) + MTE3(32K Mix) all run under VEXP+VREC!
    // =========================================================================
    template<bool Half1>
    __aicore__ __attribute__((always_inline)) inline void upTileM64_Split32(
            U cp, U m64, U count, U mNext) {
        constexpr U W_BASE   = Half1 ? 256 * KiB : 0;
        constexpr U XN_L1    = 512 * KiB;
        const U rot = (m64 >> 6) % 5u;
        const U ix0 = (0u + 5u - rot) % 5u; const U off0 = ix0 == 4u ? 928u * KiB : (XN_L1 + ix0 * 65536);
        const U ix1 = (1u + 5u - rot) % 5u; const U off1 = ix1 == 4u ? 928u * KiB : (XN_L1 + ix1 * 65536);
        const U ix2 = (2u + 5u - rot) % 5u; const U off2 = ix2 == 4u ? 928u * KiB : (XN_L1 + ix2 * 65536);
        const U ix3 = (3u + 5u - rot) % 5u; const U off3 = ix3 == 4u ? 928u * KiB : (XN_L1 + ix3 * 65536);
        const U ix4 = (4u + 5u - rot) % 5u; const U off4 = ix4 == 4u ? 928u * KiB : (XN_L1 + ix4 * 65536);
        constexpr U COL_OFF  = Half1 ? 512 : 0;
        constexpr U WS_BASE  = Half1 ? 1024u : 0u;
        constexpr U MAX_UB   = 100 * KiB + 512;
        auto cb    = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        auto cc    = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        auto xa0   = reinterpret_cast<__ca__ int8_t*>(a.GetPhyAddr());
        auto xa1   = xa0 + 8192;
        auto yb    = reinterpret_cast<__cb__ int8_t*>(cb);
        auto fix0H = reinterpret_cast<Halves>(ptr(0));
        auto fix1H = reinterpret_cast<Halves>(ptr(16 * KiB));
        U ct = cp * 2 + (Half1 ? 1u : 0u);

        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        edge<HardEvent::V_MTE1>();

        // --- Stream 0: load W[0] ONCE -> mad(sub0) + mad(sub1) -> FIX0/XN0 -> Vec(sub0) || FIX1/XN1 -> W[1]+mad(s1) -> Vec(sub1) ---
        load_cbuf_to_cb(cb, cache(W_BASE + 0 * 65536), 0, 128, 1, 0, 0, inc);
        SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
        mad(cc + 0,    xa0 + 0,    yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 0,    xa0 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(0);
        mad(cc + 8192, xa1 + 0,    yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 8192, xa1 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(1);

        if constexpr (!Half1) {
            WaitFlag<HardEvent::MTE2_MTE1>(1);
            SetFlag<HardEvent::MTE1_MTE2>(1); WaitFlag<HardEvent::MTE1_MTE2>(1);
            if (mNext) copy_gm_to_cbuf(cache(off4), gm + XN + (0 * 4096 + mNext) * 4096 + cp * 1024, 0, 64, 32, 96, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(1);
        }
        copy_cbuf_to_ubuf(ptr(32 * KiB), cache(off0 + COL_OFF),         0, 32, 16, 16, 0);
        SetFlag<HardEvent::MTE1_V>(0);
        copy_cbuf_to_ubuf(ptr(48 * KiB), cache(off0 + 32768 + COL_OFF), 0, 32, 16, 16, 0);
        SetFlag<HardEvent::MTE1_V>(1);
        if constexpr (Half1) {
            SetFlag<HardEvent::MTE1_MTE2>(1); WaitFlag<HardEvent::MTE1_MTE2>(1);
            if (mNext) copy_gm_to_cbuf(cache(off0), gm + XN + (1 * 4096 + mNext) * 4096 + cp * 1024, 0, 64, 32, 96, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(2);
        }

        WaitFlag<HardEvent::M_FIX>(0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        copy_matrix_cc_to_ub(fix0H, cc + 0, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(0);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);

        WaitFlag<HardEvent::MTE1_V>(0);
        WaitFlag<HardEvent::MTE3_V>(5);
        upVecFused_M32_Raw<true, false, false, false>(0, 32 * KiB, 64 * KiB, WS_BASE + 0);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(0);

        WaitFlag<HardEvent::M_FIX>(1); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        copy_matrix_cc_to_ub(fix1H, cc + 8192, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);

        // --- Stream 1 Cube + XN0 (overlapped with Stream 0 sub1 Vector!) ---
        load_cbuf_to_cb(cb, cache(W_BASE + 1 * 65536), 0, 128, 1, 0, 0, inc);
        SetFlag<HardEvent::MTE1_M>(1); WaitFlag<HardEvent::MTE1_M>(1);
        mad(cc + 16384, xa0 + 0,    yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 16384, xa0 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(2);
        mad(cc + 24576, xa1 + 0,    yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 24576, xa1 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(3);
        if constexpr (!Half1) WaitFlag<HardEvent::MTE2_MTE1>(2);
        WaitFlag<HardEvent::V_MTE1>(0);
        copy_cbuf_to_ubuf(ptr(32 * KiB), cache(off1 + COL_OFF), 0, 32, 16, 16, 0);
        SetFlag<HardEvent::MTE1_V>(0);

        WaitFlag<HardEvent::MTE1_V>(1);
        WaitFlag<HardEvent::MTE3_V>(6);
        upVecFused_M32_Raw<true, false, false, true>(16 * KiB, 48 * KiB, 80 * KiB, WS_BASE + 0);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(1);

        // --- Stream 1 FIX0 + XN1 -> Vec(sub0) || FIX1 -> W[2]+mad(s2) -> Vec(sub1) ---
        WaitFlag<HardEvent::M_FIX>(2); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        copy_matrix_cc_to_ub(fix0H, cc + 16384, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(2);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(1);
        copy_cbuf_to_ubuf(ptr(48 * KiB), cache(off1 + 32768 + COL_OFF), 0, 32, 16, 16, 0);
        SetFlag<HardEvent::MTE1_V>(1);
        if constexpr (Half1) {
            SetFlag<HardEvent::MTE1_MTE2>(2); WaitFlag<HardEvent::MTE1_MTE2>(2);
            if (mNext) copy_gm_to_cbuf(cache(off1), gm + XN + (2 * 4096 + mNext) * 4096 + cp * 1024, 0, 64, 32, 96, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(3);
        }

        WaitFlag<HardEvent::MTE1_V>(0);
        upVecFused_M32_Raw<false, false, false, false>(0, 32 * KiB, 64 * KiB, WS_BASE + 256);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(0);

        WaitFlag<HardEvent::M_FIX>(3); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        copy_matrix_cc_to_ub(fix1H, cc + 24576, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(3);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);

        // --- Stream 2 Cube + XN0 (overlapped with Stream 1 sub1 Vector!) ---
        load_cbuf_to_cb(cb, cache(W_BASE + 2 * 65536), 0, 128, 1, 0, 0, inc);
        SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::FIX_M>(0);
        mad(cc + 0,    xa0 + 0,    yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 0,    xa0 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::FIX_M>(1);
        mad(cc + 8192, xa1 + 0,    yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 8192, xa1 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(1);
        if constexpr (!Half1) WaitFlag<HardEvent::MTE2_MTE1>(3);
        WaitFlag<HardEvent::V_MTE1>(0);
        copy_cbuf_to_ubuf(ptr(32 * KiB), cache(off2 + COL_OFF), 0, 32, 16, 16, 0);
        SetFlag<HardEvent::MTE1_V>(0);

        WaitFlag<HardEvent::MTE1_V>(1);
        upVecFused_M32_Raw<false, false, false, true>(16 * KiB, 48 * KiB, 80 * KiB, WS_BASE + 256);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(1);

        // --- Stream 2 FIX0 + XN1 -> Vec(sub0) || FIX1 -> W[3]+mad(s3) -> Vec(sub1) ---
        WaitFlag<HardEvent::M_FIX>(0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        copy_matrix_cc_to_ub(fix0H, cc + 0, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(0);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(1);
        copy_cbuf_to_ubuf(ptr(48 * KiB), cache(off2 + 32768 + COL_OFF), 0, 32, 16, 16, 0);
        SetFlag<HardEvent::MTE1_V>(1);
        if constexpr (Half1) {
            SetFlag<HardEvent::MTE1_MTE2>(3); WaitFlag<HardEvent::MTE1_MTE2>(3);
            if (mNext) copy_gm_to_cbuf(cache(off2), gm + XN + (3 * 4096 + mNext) * 4096 + cp * 1024, 0, 64, 32, 96, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(4);
        }

        WaitFlag<HardEvent::MTE1_V>(0);
        upVecFused_M32_Raw<false, false, false, false>(0, 32 * KiB, 64 * KiB, WS_BASE + 512);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(0);

        WaitFlag<HardEvent::M_FIX>(1); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        copy_matrix_cc_to_ub(fix1H, cc + 8192, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);

        // --- Stream 3 Cube + XN0 (overlapped with Stream 2 sub1 Vector!) ---
        load_cbuf_to_cb(cb, cache(W_BASE + 3 * 65536), 0, 128, 1, 0, 0, inc);
        SetFlag<HardEvent::MTE1_M>(1); WaitFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::FIX_M>(2);
        mad(cc + 16384, xa0 + 0,    yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 16384, xa0 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(2);
        WaitFlag<HardEvent::FIX_M>(3);
        mad(cc + 24576, xa1 + 0,    yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 24576, xa1 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(3);
        if constexpr (!Half1) WaitFlag<HardEvent::MTE2_MTE1>(4);
        WaitFlag<HardEvent::V_MTE1>(0);
        copy_cbuf_to_ubuf(ptr(32 * KiB), cache(off3 + COL_OFF), 0, 32, 16, 16, 0);
        SetFlag<HardEvent::MTE1_V>(0);

        WaitFlag<HardEvent::MTE1_V>(1);
        upVecFused_M32_Raw<false, false, false, true>(16 * KiB, 48 * KiB, 80 * KiB, WS_BASE + 512);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(1);

        // --- Stream 3 FIX0 + XN1 -> Vec(sub0) || FIX1 -> Vec(sub1) ---
        WaitFlag<HardEvent::M_FIX>(2); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        copy_matrix_cc_to_ub(fix0H, cc + 16384, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(2);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::V_MTE1>(1);
        copy_cbuf_to_ubuf(ptr(48 * KiB), cache(off3 + 32768 + COL_OFF), 0, 32, 16, 16, 0);
        SetFlag<HardEvent::MTE1_V>(1);
        if constexpr (Half1) {
            SetFlag<HardEvent::MTE1_MTE2>(4); WaitFlag<HardEvent::MTE1_MTE2>(4);
        }

        WaitFlag<HardEvent::MTE1_V>(0);
        upVecFused_M32_Raw<false, true, !Half1, false>(0, 32 * KiB, 64 * KiB, WS_BASE + 768);
        if (count < 32) fill(64 * KiB + count * 512, 0, (32 - count) * 128);
        SetFlag<HardEvent::V_MTE3>(5); WaitFlag<HardEvent::V_MTE3>(5);
        copy_ubuf_to_gm(gm + Mix + (ct * 4096 + m64) * 512, ptr(64 * KiB), 0, 1, 512, 0, 0);
        SetFlag<HardEvent::MTE3_V>(5);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        WaitFlag<HardEvent::M_FIX>(3); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        copy_matrix_cc_to_ub(fix1H, cc + 24576, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(3);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);

        WaitFlag<HardEvent::MTE1_V>(1);
        upVecFused_M32_Raw<false, true, !Half1, true>(16 * KiB, 48 * KiB, 80 * KiB, WS_BASE + 768);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        if (count != 64) {
            U tailLo = count < 32u ? 32u : count;
            fill(64 * KiB + tailLo * 512, 0, (64 - tailLo) * 128);
            if constexpr (Half1) fill(MAX_UB + count * 256, 0, (64 - count) * 64);
        }
        SetFlag<HardEvent::V_MTE3>(5); WaitFlag<HardEvent::V_MTE3>(5);
        copy_ubuf_to_gm(gm + Mix + (ct * 4096 + m64 + 32) * 512, ptr(80 * KiB), 0, 1, 512, 0, 0);
        SetFlag<HardEvent::MTE3_V>(6);

        WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
        WaitFlag<HardEvent::FIX_M>(2); WaitFlag<HardEvent::FIX_M>(3);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
    }

    __aicore__ __attribute__((noinline)) void upProject() {
        constexpr U W_L1     = 0;          // 512 KiB [0..512K): 2 halfCts x 4 streams x 64 KiB
        constexpr U XN_L1    = 512 * KiB;  // 256 KiB [512K..768K): 4 streams x [64, 512] FP16
        constexpr U D8_L1    = 768 * KiB;  // 128 KiB [768K..896K): 512 rows
        constexpr U SC_W_L1  = 896 * KiB;  //   4 KiB [896K..900K): 2 halfCts x 4 streams x 512 B
        constexpr U SD_H_L1  = 900 * KiB;  //   8 KiB [900K..908K): pre-negated -SD FP16
        constexpr U MAX_L1   = 908 * KiB;  //  16 KiB [908K..924K): [4096] FP32 running maxAbs(|M_raw|)
        static_assert(MAX_L1 + 16 * KiB <= 928 * KiB && 928 * KiB + 64 * KiB <= 1008 * KiB);
        set_fpc(0ULL);
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());

        read(0, gm + SD, padded * 4);
        Muls(f(0), f(0), -1.f, padded); vectorDone();
        Cast(h(16 * KiB), f(0), RoundMode::CAST_NONE, padded); vectorDone();
        push(SD_H_L1, 16 * KiB, padded * 2);

        for (U cp = 0; cp != 4; ++cp) {
            edge<HardEvent::MTE1_MTE2>();
            for (U s = 0; s != 4; ++s) {
                GM_ADDR wBase = trunk + up + (s * 4 + cp) * W8;
                copy_gm_to_cbuf(cache(W_L1 + 0 * 256 * KiB + s * 65536), wBase + 0,     0, 2, 1024, 0, 0, PAD_NONE);
                copy_gm_to_cbuf(cache(W_L1 + 1 * 256 * KiB + s * 65536), wBase + 65536, 0, 2, 1024, 0, 0, PAD_NONE);
                copy_gm_to_cbuf(cache(SC_W_L1 + 0 * 2048 + s * 512), wBase + 131072 + 0,   0, 1, 16, 0, 0, PAD_NONE);
                copy_gm_to_cbuf(cache(SC_W_L1 + 1 * 2048 + s * 512), wBase + 131072 + 512, 0, 1, 16, 0, 0, PAD_NONE);
            }
            edge<HardEvent::MTE2_MTE1>();
            pull(96 * KiB, SC_W_L1, 4096);

            edge<HardEvent::MTE1_MTE2>();
            copy_gm_to_cbuf(cache(XN_L1 + 0 * 65536), gm + XN + (0 * 4096 + 0) * 4096 + cp * 1024, 0, 64, 32, 96, 0, PAD_NONE); SetFlag<HardEvent::MTE2_MTE1>(1);
            copy_gm_to_cbuf(cache(XN_L1 + 1 * 65536), gm + XN + (1 * 4096 + 0) * 4096 + cp * 1024, 0, 64, 32, 96, 0, PAD_NONE); SetFlag<HardEvent::MTE2_MTE1>(2);
            copy_gm_to_cbuf(cache(XN_L1 + 2 * 65536), gm + XN + (2 * 4096 + 0) * 4096 + cp * 1024, 0, 64, 32, 96, 0, PAD_NONE); SetFlag<HardEvent::MTE2_MTE1>(3);
            copy_gm_to_cbuf(cache(XN_L1 + 3 * 65536), gm + XN + (3 * 4096 + 0) * 4096 + cp * 1024, 0, 64, 32, 96, 0, PAD_NONE); SetFlag<HardEvent::MTE2_MTE1>(4);
            SetFlag<HardEvent::MTE3_V>(5); SetFlag<HardEvent::MTE3_V>(6);

            for (U m512 = 0; m512 < padded; m512 += 512) {
                U rem512 = padded - m512;
                U n64 = rem512 < 512 ? rem512 / 64 : 8;
                ingress(D8_L1, gm + D8 + m512 * 256, n64 * 16384);

                if (cp != 0) pull(120 * KiB, MAX_L1 + m512 * 4, n64 * 256);
                for (U h64 = 0; h64 != n64; ++h64) {
                    U m64 = m512 + h64 * 64;
                    U count = live(m64);
                    U mNext = (m64 + 64 != padded) ? (m64 + 64) : 0;

                    edge<HardEvent::V_MTE1>();
                    for (U sub = 0; sub != 2; ++sub)
                        for (U part = 0; part != 2; ++part)
                            for (U r = 0; r != 2; ++r)
                                load_cbuf_to_ca(ca + (sub * 2 + part) * 4096 + r * 2048,
                                                cache(D8_L1 + h64 * 16384 + part * 8192 + (sub * 2 + r) * 512),
                                                0, 4, 4, 0, 0, inc);
                    pull(100 * KiB, SD_H_L1 + m64 * 2, 128);

                    upTileM64_Split32<false>(cp, m64, count, mNext);
                    upTileM64_Split32<true> (cp, m64, count, mNext);

                    BlockReduceMax<half>(h(116 * KiB + 512), h(100 * KiB + 512), 64, 128, 1, 1, 8); vectorDone();
                    Cast(f(117 * KiB + 512), h(116 * KiB + 512), RoundMode::CAST_NONE, 512); vectorDone();
                    U maxOff = 120 * KiB + h64 * 256;
                    U red = cp ? (119 * KiB + 512) : maxOff;
                    BlockReduceMax<float>(f(red), f(117 * KiB + 512), 8, 64, 1, 1, 8); vectorDone();
                    if (cp != 0) {
                        Max(f(maxOff), f(red), f(maxOff), 64); vectorDone();
                    }
                }
                push(MAX_L1 + m512 * 4, 120 * KiB, n64 * 256);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(1);
            WaitFlag<HardEvent::MTE2_MTE1>(2);
            WaitFlag<HardEvent::MTE2_MTE1>(3);
            WaitFlag<HardEvent::MTE2_MTE1>(4);
            WaitFlag<HardEvent::MTE3_V>(5); WaitFlag<HardEvent::MTE3_V>(6);
            edge<HardEvent::MTE3_MTE2>();
        }
        pull(0, MAX_L1, 16 * KiB);
        write(gm + Up, 0, 16 * KiB);
    }

    // =========================================================================
    // 3. OVERLAPPED M=32 W8_G256 L0B-STATIONARY downProject (ZERO Phase DRAM!)
    //    - m512 outer: AccH[512, 256] FP16 (256 KiB) lives in L1[516K..772K) -> ZERO Phase GM!
    //    - Inside each h128 (4 x M=32), AccH[128, 256] (64 KiB) stays in UB[0..64K) across ALL 8 groups!
    //    - True L0C[0/1] overlap: mad(t) runs in parallel with FIX(t-1) + dequantM32_G1_F16(t-1)!
    //    - window==3 fuses in-UB .f16 silu (sigmoidNegF16) + maxAbs + SD + fastPack128_F16 -> D8!
    // =========================================================================
    __aicore__ __attribute__((always_inline)) inline void downFinalize64(U m64) {
        U cnt64 = live(m64);
        if (!cnt64) {
            fill(Maximum, 0, 64); factors(m64, SD, false);
            fill(32 * KiB, 0, 2048);
            write(gm + D8 + m64 * 256, 32 * KiB, 8192);
            write(gm + D8 + m64 * 256 + 8192, 32 * KiB, 8192);
            return;
        }
        if (valid == 4096u) pull(Side, 912 * KiB + m64 * 4, 256);
        else readScale(m64, Meta, Side, 64);
        Muls(f(Side), f(Side), 0.25f, 64); vectorDone();
        Cast(h(117 * KiB), f(Side), RoundMode::CAST_NONE, 64); vectorDone();
        auto accH = reinterpret_cast<Halves>(ptr(0));
        auto scH  = reinterpret_cast<Halves>(ptr(117 * KiB));
        auto tH   = reinterpret_cast<Halves>(ptr(96 * KiB));
        half loH = static_cast<half>(-10.5f), hiH = static_cast<half>(10.5f), oneH = static_cast<half>(1.0f);
        __VEC_SCOPE__ {
            U n = 128; Mask m = Reg::UpdateMask<half>(n);
            HVec v0, v1, n0, n1, g0, g1, a0, a1;
            #pragma nounroll
            for (U r = 0; r < 64; ++r) {
                HVec s; Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(s, scH + r);
                U ro = r * 256;
                Reg::LoadAlign(v0, accH + ro);       Reg::LoadAlign(v1, accH + ro + 128);
                Reg::Mul(v0, v0, s, m);              Reg::Mul(v1, v1, s, m);
                Reg::Neg(n0, v0, m);                 Reg::Neg(n1, v1, m);
                sigmoidFastPairNegF16(g0, g1, n0, n1, loH, hiH, oneH, m);
                Reg::Mul(v0, v0, g0, m);             Reg::Mul(v1, v1, g1, m);
                Reg::StoreAlign(accH + ro, v0, m);   Reg::StoreAlign(accH + ro + 128, v1, m);
                Reg::Abs(a0, v0, m);                 Reg::Abs(a1, v1, m);
                Reg::Max(a0, a0, a1, m);
                Reg::StoreAlign(tH + r * 128, a0, m);
            }
        }
        vectorDone();
        BlockReduceMax<half>(h(116 * KiB), h(96 * KiB), 64, 128, 1, 1, 8); vectorDone();
        Cast(f(118 * KiB), h(116 * KiB), RoundMode::CAST_NONE, 512); vectorDone();
        BlockReduceMax<float>(f(Maximum), f(118 * KiB), 8, 64, 1, 1, 8); vectorDone();
        factors(m64, SD, false);
        // 1-shot fused 256-col pack with overflow-proof 2-scale FP16 (exact 0 on padding rows, zero NaN!)
        fastPack256_F16<32 * KiB>(*this, InvScaleH, InvHalfScaleH);
        write(gm + D8 + m64 * 256, 32 * KiB, 16384);
    }

    // =========================================================================
    // 3. WAVE-7D: CONTINUOUS ZERO-BUBBLE M=128 (4xM=32) 4-L0C 2-FIX W8 ENGINE (downProject & pleProjectSuper)!
    //    - Proven 46% faster than M=64 for W8 (2x less L1->L0B 64 KiB load traffic!)
    //    - Chains ks=0..3 continuously: ks-1's t=3 dequant overlaps 100% with ks's xa0+W[0] MTE1 + mad(0..1)!
    //    - Drains FIX_M(0..3) + V_FIX(0..1) ONCE per m128 (4x fewer pipeline stalls!)
    // =========================================================================
    template<bool FirstAcc, bool LastSc = false, bool WaitMte3 = false, bool HasPrev = false>
    __aicore__ __attribute__((always_inline)) inline void downPairContM128_4L0C(
            U wOff0, U scOff0, U curA8L1, U prevScOff = 0) {
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        auto cb = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        auto xa0 = reinterpret_cast<__ca__ int8_t*>(ca);
        auto xa1 = xa0 + 32768;
        auto yb  = reinterpret_cast<__cb__ int8_t*>(cb);
        auto fix0H = reinterpret_cast<Halves>(ptr(64 * KiB));
        auto fix1H = reinterpret_cast<Halves>(ptr(80 * KiB));

        if constexpr (!HasPrev) edge<HardEvent::V_MTE1>();
        for (U t = 0; t != 4; ++t)
            for (U p = 0; p != 2; ++p)
                for (U r = 0; r != 2; ++r)
                    load_cbuf_to_ca(ca + t * 8192 + p * 4096 + r * 2048,
                                    cache(curA8L1 + (p * 32 + t * 2 + r) * 512),
                                    0, 4, 8, 0, 0, inc);
        load_cbuf_to_cb(cb, cache(wOff0), 0, 128, 1, 0, 0, inc);
        edge<HardEvent::MTE1_M>();

        WaitFlag<HardEvent::FIX_M>(0);
        mad(cc + 0,     xa0 + 0 * 8192,        yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 0,     xa0 + 0 * 8192 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(0);

        WaitFlag<HardEvent::FIX_M>(1);
        mad(cc + 8192,  xa0 + 1 * 8192,        yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 8192,  xa0 + 1 * 8192 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(1);

        // Previous ks's t=3 dequant runs 100% IN PARALLEL with xa0 + W[0] MTE1 + mad(0..1)!
        if constexpr (HasPrev) {
            dequantM32_G1_F16<false>(*this, 80 * KiB, prevScOff, 48 * KiB);
        }
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        WaitFlag<HardEvent::M_FIX>(0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        copy_matrix_cc_to_ub(fix0H, cc + 0, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(0);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);

        WaitFlag<HardEvent::FIX_M>(2);
        mad(cc + 16384, xa0 + 2 * 8192,        yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 16384, xa0 + 2 * 8192 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(2);

        for (U t = 0; t != 4; ++t)
            for (U p = 0; p != 2; ++p)
                for (U r = 0; r != 2; ++r)
                    load_cbuf_to_ca(ca + (4 + t) * 8192 + p * 4096 + r * 2048,
                                    cache(curA8L1 + ((2 + p) * 32 + t * 2 + r) * 512),
                                    0, 4, 8, 0, 0, inc);

        if constexpr (WaitMte3) WaitFlag<HardEvent::MTE3_V>(5);
        dequantM32_G1_F16<FirstAcc>(*this, 64 * KiB, scOff0, 0 * KiB);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        WaitFlag<HardEvent::M_FIX>(1); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        copy_matrix_cc_to_ub(fix1H, cc + 8192, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);

        WaitFlag<HardEvent::FIX_M>(3);
        mad(cc + 24576, xa0 + 3 * 8192,        yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 24576, xa0 + 3 * 8192 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(3);

        dequantM32_G1_F16<FirstAcc>(*this, 80 * KiB, scOff0, 16 * KiB);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        WaitFlag<HardEvent::M_FIX>(2); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        copy_matrix_cc_to_ub(fix0H, cc + 16384, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(2);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        dequantM32_G1_F16<FirstAcc>(*this, 64 * KiB, scOff0, 32 * KiB);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        WaitFlag<HardEvent::M_FIX>(3); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        copy_matrix_cc_to_ub(fix1H, cc + 24576, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(3);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);

        load_cbuf_to_cb(cb, cache(wOff0 + 65536), 0, 128, 1, 0, 0, inc);
        edge<HardEvent::MTE1_M>();
        WaitFlag<HardEvent::FIX_M>(0);
        mad(cc + 0,     xa1 + 0 * 8192,        yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 0,     xa1 + 0 * 8192 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(0);

        WaitFlag<HardEvent::FIX_M>(1);
        mad(cc + 8192,  xa1 + 1 * 8192,        yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 8192,  xa1 + 1 * 8192 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(1);

        dequantM32_G1_F16<FirstAcc>(*this, 80 * KiB, scOff0, 48 * KiB);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        WaitFlag<HardEvent::M_FIX>(0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        copy_matrix_cc_to_ub(fix0H, cc + 0, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(0);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);

        WaitFlag<HardEvent::FIX_M>(2);
        mad(cc + 16384, xa1 + 2 * 8192,        yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 16384, xa1 + 2 * 8192 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(2);

        if constexpr (LastSc) dequantM32_G3_Finish_F16<false, true>(*this, 64 * KiB, scOff0 + 512, 0 * KiB, 0, prevScOff + 0);
        else                  dequantM32_G1_F16<false>(*this, 64 * KiB, scOff0 + 512, 0 * KiB);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        WaitFlag<HardEvent::M_FIX>(1); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        copy_matrix_cc_to_ub(fix1H, cc + 8192, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);

        WaitFlag<HardEvent::FIX_M>(3);
        mad(cc + 24576, xa1 + 3 * 8192,        yb,         32, 128, 256, 0, 0, 0, false, false, true);
        mad(cc + 24576, xa1 + 3 * 8192 + 4096, yb + 32768, 32, 128, 256, 0, 0, 0, false, false, false);
        SetFlag<HardEvent::M_FIX>(3);

        if constexpr (LastSc) dequantM32_G3_Finish_F16<false, true>(*this, 80 * KiB, scOff0 + 512, 16 * KiB, 0, prevScOff + 64);
        else                  dequantM32_G1_F16<false>(*this, 80 * KiB, scOff0 + 512, 16 * KiB);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        WaitFlag<HardEvent::M_FIX>(2); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        copy_matrix_cc_to_ub(fix0H, cc + 16384, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(2);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        if constexpr (LastSc) dequantM32_G3_Finish_F16<false, true>(*this, 64 * KiB, scOff0 + 512, 32 * KiB, 0, prevScOff + 128);
        else                  dequantM32_G1_F16<false>(*this, 64 * KiB, scOff0 + 512, 32 * KiB);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        WaitFlag<HardEvent::M_FIX>(3); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        copy_matrix_cc_to_ub(fix1H, cc + 24576, 0, 256, 32, 256, 32, 0, 0, 10, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
        SetFlag<HardEvent::FIX_M>(3);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        // Leaves t=3 (80K -> 48K) pending with (ID0=1, ID1=0) for next ks (or epilogue)!
    }

    // The first M128 streams W8[ks+1] alongside A8[ks+1] under the current
    // eight M32 drains. Later M128s reuse all four W8s. Keep the scale panel
    // above both the finalizer scratch and fastPack's [96,112) KiB codes.
    static constexpr U DownSc = 112 * KiB;
    __aicore__ __attribute__((always_inline)) inline void downFetch(
            U slot, U m128, U window, U ks, bool cold) {
        if (cold) {
            GM_ADDR w = trunk + down + window * WA + ks * W8;
            copy_gm_to_cbuf(cache(ks * W8), w, 0, 4, 1024, 0, 0, PAD_NONE);
            copy_gm_to_cbuf(cache(ks * W8 + 131072), w + 131072, 0, 1, 32, 0, 0, PAD_NONE);
        }
        copy_gm_to_cbuf(cache(slot), gm + nz(A8, m128, (window * 4 + ks) * 512), 0, 2, 1024, 0, 0, PAD_NONE);
        SetFlag<HardEvent::MTE2_MTE1>(6);
    }
    __aicore__ __attribute__((always_inline)) inline void downReady(U ks, bool cold) {
        WaitFlag<HardEvent::MTE2_MTE1>(6);
        if (cold) pull(DownSc + ks * 1024, ks * W8 + 131072, 1024);
    }

    __aicore__ __attribute__((noinline)) void downProject() {
        constexpr U ACC_L1  = 516 * KiB; // 4 x 64 KiB = 256 KiB [516K..772K)
        constexpr U A8_L1_0 = 772 * KiB; // 64 KiB [772K..836K) ping-pong 0
        constexpr U A8_L1_1 = 836 * KiB; // 64 KiB [836K..900K) ping-pong 1
        static_assert(WA <= ACC_L1 && A8_L1_1 + 64 * KiB <= 912 * KiB && 912 * KiB + 16 * KiB <= 1008 * KiB);
        if (valid == 4096u) { checkedScaleBatch(Meta, 64 * KiB); push(912 * KiB, 64 * KiB, 16384); }
        set_fpc(0ULL);

        for (U m512 = 0; m512 < padded; m512 += 512) {
            U rem512 = padded - m512;
            U n128 = rem512 < 512 ? rem512 / 128 : 4;
            for (U window = 0; window != 4; ++window) {
                for (U h128 = 0; h128 != n128; ++h128) {
                    U m128 = m512 + h128 * 128;
                    bool cold = h128 == 0;
                    SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1);
                    SetFlag<HardEvent::FIX_M>(2); SetFlag<HardEvent::FIX_M>(3);
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                    edge<HardEvent::MTE1_MTE2>();
                    downFetch(A8_L1_0, m128, window, 0, cold);
                    if (window != 0) pull(0, ACC_L1 + h128 * 65536, 32768, 2, 0);
                    downReady(0, cold);
                    downFetch(A8_L1_1, m128, window, 1, cold);
                    if (window == 0) downPairContM128_4L0C<true>(0, DownSc, A8_L1_0);
                    else             downPairContM128_4L0C<false>(0, DownSc, A8_L1_0);
                    for (U ks = 1; ks != 3; ++ks) {
                        U curA8 = (ks & 1) ? A8_L1_1 : A8_L1_0;
                        U nxtA8 = (ks & 1) ? A8_L1_0 : A8_L1_1;
                        downReady(ks, cold);
                        SetFlag<HardEvent::MTE1_MTE2>(6); WaitFlag<HardEvent::MTE1_MTE2>(6);
                        downFetch(nxtA8, m128, window, ks + 1, cold);
                        downPairContM128_4L0C<false, false, false, true>(ks * W8, DownSc + ks * 1024, curA8, DownSc + (ks - 1) * 1024 + 512);
                    }
                    downReady(3, cold);
                    downPairContM128_4L0C<false, false, false, true>(3 * W8, DownSc + 3072, A8_L1_1, DownSc + 2560);
                    dequantM32_G1_F16<false>(*this, 80 * KiB, DownSc + 3584, 48 * KiB);
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
                    WaitFlag<HardEvent::FIX_M>(2); WaitFlag<HardEvent::FIX_M>(3);
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    if (window != 3) {
                        push(ACC_L1 + h128 * 65536,         0,        32768);
                        push(ACC_L1 + h128 * 65536 + 32768, 32 * KiB, 32768);
                    } else {
                        push(A8_L1_0, 32 * KiB, 32768);
                        downFinalize64(m128);
                        pull(0, A8_L1_0, 32768);
                        downFinalize64(m128 + 64);
                    }
                }
            }
        }
    }

    // WAVE 7F: 1-READ 128-WIDE .f16 packWeightsBa64x2048 (256 KiB contiguous L1 ingress, K128 cmatrixInitVal=true!)
    __aicore__ __attribute__((noinline)) void packWeightsBa64x2048(GM_ADDR bank) {
        constexpr U W_RAW_L1 = 512 * KiB; // 256 KiB [512K..768K)
        ingress(W_RAW_L1, bank, 256 * KiB);
        maxAbs64x2048_F16(*this, W_RAW_L1, Maximum);
        Maxs(f(Maximum), f(Maximum), 1.e-6f, 64); vectorDone();
        Muls(f(Maximum), f(Maximum), 0.0625f, 64); vectorDone();
        fill(Part, 1.f, 64); Div(f(InvHalfScale), f(Part), f(Maximum), 64); vectorDone();
        makeSafeInvScaleH(InvHalfScale, 64, InvScaleH, InvHalfScaleH);
        half loH = static_cast<half>(-16.0f), hiH = static_cast<half>(16.0f);
        for (U col = 0; col != 2048; col += 128) {
            pull(0, W_RAW_L1 + col * 2, 256, 64, 3840);
            auto xH  = reinterpret_cast<Halves>(ptr(0));
            auto s1H = reinterpret_cast<Halves>(ptr(InvScaleH));
            auto s2H = reinterpret_cast<Halves>(ptr(InvHalfScaleH));
            __VEC_SCOPE__ {
                U n = 128; Mask mk = Reg::UpdateMask<half>(n); HVec v;
                #pragma nounroll
                for (U r = 0; r < 64; ++r) {
                    half s1 = s1H[r], s2 = s2H[r];
                    Reg::LoadAlign(v, xH + r * 128);
                    Reg::Muls(v, v, s1, mk);
                    Reg::Muls(v, v, s2, mk);
                    Reg::Maxs(v, v, loH, mk); Reg::Mins(v, v, hiH, mk);
                    Reg::StoreAlign(xH + r * 128, v, mk);
                }
            }
            vectorDone();
            packBlocks<true, 64>(0, 80 * KiB);
            push(col * 128, 80 * KiB, 16384);
        }
    }
    template<bool Bside,U Height> __aicore__ inline void packBlocks(U from,U to) {
        auto x=reinterpret_cast<__ubuf__ uint16_t*>(ptr(from));
        auto y=reinterpret_cast<__ubuf__ uint16_t*>(ptr(to));
        __VEC_SCOPE__ {
            U width=128; Mask all=Reg::UpdateMask<uint16_t>(width);
            Reg::RegTensor<int16_t> lane,idx;
            Reg::RegTensor<uint16_t> data;
            Reg::Arange<int16_t>(lane,int16_t(0)); Reg::ShiftRights(idx,lane,int16_t(4),all);
            Reg::Muls(idx,idx,int16_t(112),all); Reg::Add(idx,idx,lane,all);
            #pragma nounroll
            for (U j=0;j<Height*128;j+=128) {
                U block=j/256;
                U row=(Bside ? block%(Height/16) : block/8)*16+(j/128%2)*8;
                U col=(Bside ? block/(Height/16) : block%8)*16;
                Reg::Gather(data,x+row*128+col,(Reg::RegTensor<uint16_t>&)idx,all);
                Reg::StoreAlign(y+j,data,all);
            }
        }
        vectorDone();
    }

    // Capture contiguous [8 colTiles, 4096, 256] FP16 M_raw * SC16 -> FP32 Taps ONLY for layers 20,24,28,32,36 & tokens >= prefix - 2048!
    __aicore__ inline void captureRaw(U m, U sc16L1) {
        if (layer<20 || layer>36 || layer%4 || m>=valid) return;
        U w=prefix>2048 ? prefix-2048 : 0;
        U lo=start+m,hi=lo+live(m);
        if (hi<=w) return;
        if (lo<w) lo=w;
        U rows = hi - lo;
        U rowOff = lo - (start + m);
        U dst=Taps+((lo-w)*5+(layer-20)/4)*8192;
        pull(96 * KiB, sc16L1 + m * 4, 256);
        for (U ct=0;ct<8;++ct) {
            read(64*KiB, gm+Mix+(ct*4096+(lo-start))*512, rows*512);
            Cast(f(0), h(64*KiB), RoundMode::CAST_NONE, rows * 256); vectorDone();
            auto x = fp(0), sc = fp(96 * KiB) + rowOff;
            __VEC_SCOPE__ {
                U n = 64; Mask mk = Reg::UpdateMask<float>(n); F v, s;
                #pragma nounroll
                for (U r = 0; r < rows; ++r) {
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(s, sc + r);
                    U ro = r * 256;
                    Reg::LoadAlign(v, x + ro +   0); Reg::Mul(v, v, s, mk); Reg::StoreAlign(x + ro +   0, v, mk);
                    Reg::LoadAlign(v, x + ro +  64); Reg::Mul(v, v, s, mk); Reg::StoreAlign(x + ro +  64, v, mk);
                    Reg::LoadAlign(v, x + ro + 128); Reg::Mul(v, v, s, mk); Reg::StoreAlign(x + ro + 128, v, mk);
                    Reg::LoadAlign(v, x + ro + 192); Reg::Mul(v, v, s, mk); Reg::StoreAlign(x + ro + 192, v, mk);
                }
            }
            vectorDone();
            write(gm+dst+ct*1024, 0, 1024, rows, 40960-1024);
        }
    }

    // =========================================================================
    // 5. WAVE-4B: ZERO-maxAbs + ZERO-scaleHalf + ASYNC MIX + OVERLAPPED BA||A2 tapQuantAndBa!
    //    - Mix in GM holds M_raw (|M_raw| <= 16.0 always!) -> ZERO BA scaleHalf VF!
    //    - maxRaw[4096] precomputed in upProject (gm + Up) -> ZERO maxAbs pass!
    //    - Async ping-pong L1 MIX_0/1 (32 KiB each) overlaps 16 MiB Mix read 100% with V/MTE3!
    //    - GDN: copy_ubuf_to_cbuf (BA L1 pack) executes IN PARALLEL with fastPack128_F16 (A2 pack)!
    // =========================================================================
    __aicore__ __attribute__((noinline)) void tapQuantAndBa(bool isGdn) {
        constexpr U BA_A_L1_0  = 512 * KiB;  // 64 KiB [512K..576K) ping 0
        constexpr U BA_A_L1_1  = 576 * KiB;  // 64 KiB [576K..640K) ping 1
        constexpr U BA_SC_L1   = 800 * KiB;  // 256 B
        constexpr U MAX_RAW_L1 = 804 * KiB;  // 16 KiB [804K..820K)
        constexpr U SC16_L1    = 820 * KiB;  // 16 KiB [820K..836K)
        static_assert(SC16_L1 + 16 * KiB <= 1008 * KiB);

        if (isGdn) {
            set_fpc(0ULL);
            packWeightsBa64x2048(trunk + extra + 131840);
            push(BA_SC_L1, Maximum, 256);
        }
        ingress(MAX_RAW_L1, gm + Up, 16 * KiB);
        // Keep the per-row checks and Health update order, but transfer the
        // entire contiguous scale panel in one GM read and one L1 push.
        if (valid == 4096u) {
            checkedScaleBatch(SC16, 96 * KiB);
        } else {
            read(96 * KiB, gm + SC16, padded * 4);
            for (U m = 0; m != padded; m += 64) checkScale(m, 96 * KiB + m * 4, 64);
        }
        push(SC16_L1, 96 * KiB, padded * 4);

        auto ca0 = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        auto cb0 = reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr());
        auto ccH = reinterpret_cast<__cc__ half*>(c.GetPhyAddr());
        MmadParams p0{}; p0.m = 64; p0.n = 64; p0.k = 128; p0.cmatrixInitVal = true;

        for (U m = 0; m != padded; m += 64) {
            captureRaw(m, SC16_L1);
            // Compute overflow-proof 2-scale FP16 (s1H=InvScaleH, s2H=InvHalfScaleH, exact 0 on padding rows!)
            // and SC2 = max(maxRaw * SC16, 1e-6) / 127 from precomputed maxRaw!
            U cnt64 = live(m);
            pull(Maximum, MAX_RAW_L1 + m * 4, 256);
            pull(96 * KiB, SC16_L1 + m * 4, 256);
            Maxs(f(Maximum), f(Maximum), 1.e-6f, 64); vectorDone();
            fill(Part, 127.f, 64);
            Div(f(InvScale), f(Part), f(Maximum), 64); vectorDone();
            makeSafeInvScaleH(InvScale, cnt64, InvScaleH, InvHalfScaleH);
            Mul(f(Scale), f(Maximum), f(96 * KiB), 64); vectorDone();
            Maxs(f(Scale), f(Scale), 1.e-6f, 64); vectorDone();
            Div(f(Scale), f(Scale), f(Part), 64); vectorDone();
            publish(SC2 + 4 * m, Scale, cnt64);

            if (!isGdn) {
                // QSA: Direct GM->UB ping-pong Mix (ZERO MIX L1 hop!) + in-place fastPack256_F16_InPlace!
                edge<HardEvent::V_MTE2>();
                copy_gm_to_ubuf(ptr(0), gm + Mix + (0 * 4096 + m) * 512, 0, 1, 1024, 0, 0);
                SetFlag<HardEvent::MTE2_V>(0);
                SetFlag<HardEvent::MTE3_V>(0); SetFlag<HardEvent::MTE3_V>(1);
                for (U ctPair = 0; ctPair != 4; ++ctPair) {
                    U ct0 = ctPair * 2, ct1 = ct0 + 1;
                    U ct2 = (ctPair != 3) ? (ct1 + 1) : 0;
                    copy_gm_to_ubuf(ptr(32 * KiB), gm + Mix + (ct1 * 4096 + m) * 512, 0, 1, 1024, 0, 0);
                    SetFlag<HardEvent::MTE2_V>(1);

                    WaitFlag<HardEvent::MTE2_V>(0);
                    WaitFlag<HardEvent::MTE3_V>(0);
                    fastPack256_F16_InPlace<0, 64 * KiB, 80 * KiB>(*this, InvScaleH, InvHalfScaleH);
                    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                    copy_ubuf_to_gm(gm + nz(A2, m, ct0 * 256), ptr(80 * KiB), 0, 8, 64, 0, 64);
                    SetFlag<HardEvent::MTE3_V>(0);

                    SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                    if (ct2) copy_gm_to_ubuf(ptr(0), gm + Mix + (ct2 * 4096 + m) * 512, 0, 1, 1024, 0, 0);
                    SetFlag<HardEvent::MTE2_V>(0);

                    WaitFlag<HardEvent::MTE2_V>(1);
                    WaitFlag<HardEvent::MTE3_V>(1);
                    fastPack256_F16_InPlace<32 * KiB, 64 * KiB, 96 * KiB>(*this, InvScaleH, InvHalfScaleH);
                    SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
                    copy_ubuf_to_gm(gm + nz(A2, m, ct1 * 256), ptr(96 * KiB), 0, 8, 64, 0, 64);
                    SetFlag<HardEvent::MTE3_V>(1);
                    SetFlag<HardEvent::V_MTE2>(1); WaitFlag<HardEvent::V_MTE2>(1);
                }
                WaitFlag<HardEvent::MTE2_V>(0);
                WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1);
                edge<HardEvent::MTE3_MTE2>();
            } else {
                // WAVE-8C GDN: Hardware nd2nz (GM->BA_A_L1_0/1) + K=512 single-drain Mmad 100% overlapped
                // with direct GM->UB fastPack256_F16_InPlace! ZERO MIX L1 hop, ZERO 16x copy_ubuf_to_cbuf!
                edge<HardEvent::V_MTE2>();
                edge<HardEvent::MTE1_MTE2>();
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    reinterpret_cast<__cbuf__ half*>(cache(BA_A_L1_0)),
                    reinterpret_cast<__gm__ half*>(gm + Mix + (0 * 4096 + m) * 512),
                    0, 1u, 64u, 256u, 0u, 256u, 64u, 1u, 0u);
                copy_gm_to_cbuf_multi_nd2nz_b16(
                    reinterpret_cast<__cbuf__ half*>(cache(BA_A_L1_0 + 32768)),
                    reinterpret_cast<__gm__ half*>(gm + Mix + (1 * 4096 + m) * 512),
                    0, 1u, 64u, 256u, 0u, 256u, 64u, 1u, 0u);
                SetFlag<HardEvent::MTE2_MTE1>(0);
                SetFlag<HardEvent::MTE3_V>(0);

                for (U ctPair = 0; ctPair != 4; ++ctPair) {
                    U k = ctPair * 512, ct0 = ctPair * 2, ct1 = ct0 + 1;
                    U ct2 = (ctPair != 3) ? (ct1 + 1) : 0;
                    U ct3 = ct2 + 1;
                    U baCur = (ctPair & 1) ? BA_A_L1_1 : BA_A_L1_0;
                    U baNxt = (ctPair & 1) ? BA_A_L1_0 : BA_A_L1_1;

                    WaitFlag<HardEvent::MTE2_MTE1>(0);
                    edge<HardEvent::V_MTE1>();
                    for (U j = 0; j != 4; ++j) {
                        for (U r = 0; r != 4; ++r)
                            load_cbuf_to_ca(ca0 + j * 16384 + r * 4096, cache(baCur + j * 16384 + r * 512), 0, 8, 4, 0, 0, inc);
                        load_cbuf_to_cb(cb0 + j * 16384, cache((k + j * 128) * 128), 0, 32, 1, 0, 0, inc);
                    }
                    edge<HardEvent::MTE1_M>();
                    copy_cbuf_to_ubuf(ptr(0),        cache(baCur),         0, 1, 1024, 0, 0); SetFlag<HardEvent::MTE1_V>(0);
                    copy_cbuf_to_ubuf(ptr(32 * KiB), cache(baCur + 32768), 0, 1, 1024, 0, 0); SetFlag<HardEvent::MTE1_V>(1);
                    SetFlag<HardEvent::MTE1_MTE2>(4); WaitFlag<HardEvent::MTE1_MTE2>(4);
                    // The last pair still releases its events, but never
                    // re-fetches pair zero into either L1 or UB.
                    if (ct2) {
                        copy_gm_to_cbuf_multi_nd2nz_b16(
                            reinterpret_cast<__cbuf__ half*>(cache(baNxt)),
                            reinterpret_cast<__gm__ half*>(gm + Mix + (ct2 * 4096 + m) * 512),
                            0, 1u, 64u, 256u, 0u, 256u, 64u, 1u, 0u);
                        copy_gm_to_cbuf_multi_nd2nz_b16(
                            reinterpret_cast<__cbuf__ half*>(cache(baNxt + 32768)),
                            reinterpret_cast<__gm__ half*>(gm + Mix + (ct3 * 4096 + m) * 512),
                            0, 1u, 64u, 256u, 0u, 256u, 64u, 1u, 0u);
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(0);

                    Mmad(c.ReinterpretCast<half>()[0 * 4096], a.ReinterpretCast<half>()[0 * 8192], b.ReinterpretCast<half>()[0 * 8192], p0); SetFlag<HardEvent::M_FIX>(0);
                    Mmad(c.ReinterpretCast<half>()[1 * 4096], a.ReinterpretCast<half>()[1 * 8192], b.ReinterpretCast<half>()[1 * 8192], p0); SetFlag<HardEvent::M_FIX>(1);
                    Mmad(c.ReinterpretCast<half>()[2 * 4096], a.ReinterpretCast<half>()[2 * 8192], b.ReinterpretCast<half>()[2 * 8192], p0); SetFlag<HardEvent::M_FIX>(2);
                    Mmad(c.ReinterpretCast<half>()[3 * 4096], a.ReinterpretCast<half>()[3 * 8192], b.ReinterpretCast<half>()[3 * 8192], p0); SetFlag<HardEvent::M_FIX>(3);

                    // Run A2 nzPack (ct0 + ct1) IN PARALLEL with 4x K=128 BA Mmad + next ctPair nd2nz!
                    WaitFlag<HardEvent::MTE1_V>(0);
                    WaitFlag<HardEvent::MTE3_V>(0);
                    nzPack<0, 64 * KiB, 80 * KiB>(*this, InvScaleH, InvHalfScaleH);
                    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                    copy_ubuf_to_gm(gm + nz(A2, m, ct0 * 256), ptr(80 * KiB), 0, 8, 64, 0, 64);
                    SetFlag<HardEvent::MTE3_V>(0);

                    WaitFlag<HardEvent::MTE1_V>(1);
                    WaitFlag<HardEvent::MTE3_V>(0);
                    nzPack<32 * KiB, 64 * KiB, 80 * KiB>(*this, InvScaleH, InvHalfScaleH);
                    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                    copy_ubuf_to_gm(gm + nz(A2, m, ct1 * 256), ptr(80 * KiB), 0, 8, 64, 0, 64);
                    SetFlag<HardEvent::MTE3_V>(0);

                    // [32K..64K) is free after nzPack(ct1) -> sync V->FIX before draining BA L0C into [32K..64K)!
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                    WaitFlag<HardEvent::M_FIX>(0);
                    copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(32 * KiB)), ccH + 0 * 4096, 0, 64, 64, 64, 64, 0, 0, 0, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                    WaitFlag<HardEvent::M_FIX>(1);
                    copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(40 * KiB)), ccH + 1 * 4096, 0, 64, 64, 64, 64, 0, 0, 0, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                    WaitFlag<HardEvent::M_FIX>(2);
                    copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(48 * KiB)), ccH + 2 * 4096, 0, 64, 64, 64, 64, 0, 0, 0, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                    WaitFlag<HardEvent::M_FIX>(3);
                    copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(56 * KiB)), ccH + 3 * 4096, 0, 64, 64, 64, 64, 0, 0, 0, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                    edge<HardEvent::FIX_M>();
                    auto vecBa = reinterpret_cast<Halves>(ptr(32 * KiB));
                    __VEC_SCOPE__ {
                        U n = 128; Mask m = Reg::UpdateMask<half>(n);
                        HVec x, y, z, r;
                        #pragma nounroll
                        for (U kb = 0; kb < 4096; kb += 128) {
                            Reg::LoadAlign(x, vecBa + kb);         Reg::LoadAlign(y, vecBa + 4096 + kb);
                            Reg::LoadAlign(z, vecBa + 8192 + kb);  Reg::LoadAlign(r, vecBa + 12288 + kb);
                            Reg::Add(x, x, y, m); Reg::Add(x, x, z, m); Reg::Add(x, x, r, m);
                            Reg::StoreAlign(vecBa + kb, x, m);
                        }
                    }
                    vectorDone();

                    if (ctPair == 0) {
                        Cast(f(96 * KiB), h(32 * KiB), RoundMode::CAST_NONE, 4096); vectorDone();
                    } else {
                        Cast(f(64 * KiB), h(32 * KiB), RoundMode::CAST_NONE, 4096); vectorDone();
                        Add(f(96 * KiB), f(96 * KiB), f(64 * KiB), 4096); vectorDone();
                    }
                }
                WaitFlag<HardEvent::MTE2_MTE1>(0);
                WaitFlag<HardEvent::MTE3_V>(0);
                edge<HardEvent::MTE3_MTE2>();
                pull(64 * KiB + 256, BA_SC_L1, 256);
                pull(64 * KiB, SC16_L1 + m * 4, 256);
                auto x = fp(96 * KiB), rx = fp(64 * KiB), rw = fp(64 * KiB + 256), y = fp(0);
                __VEC_SCOPE__ {
                    U n = 64; Mask all = Reg::UpdateMask<float>(n); F v, s, t;
                    Reg::LoadAlign(t, rw);
                    #pragma nounroll
                    for (U j = 0; j < 4096; j += 64) {
                        Reg::LoadAlign(v, x + j);
                        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(s, rx + (j >> 6));
                        Reg::Mul(s, s, t, all); Reg::Mul(v, v, s, all); Reg::StoreAlign(y + j, v, all);
                    }
                }
                vectorDone(); verify(0, 4096);
                write(gm + BA + m * 256, 0, 16384);
            }
        }
    }
