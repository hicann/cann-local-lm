    // =========================================================================
    // 6. WAVE-7D: CONTINUOUS ZERO-BUBBLE M=128 4-L0C 2-FIX pleProjectSuper + FUSED SC2H & ValSq!
    // =========================================================================
    __aicore__ __attribute__((noinline)) void pleProjectSuper() {
        constexpr U KeysSuper = Phase, ValSuper = Phase + 64 * MiB, ValSq = Phase + 80 * MiB;
        constexpr U A2_L1_0 = 516 * KiB, A2_L1_1 = 580 * KiB, VALSQ_L1 = 644 * KiB;
        constexpr U SC2H_UB = 112 * KiB; // 8 KiB [112K..120K) UB-resident across all 40 nt!
        static_assert(WA <= A2_L1_0 && VALSQ_L1 + 16 * KiB <= 1008 * KiB && ValSuper + 16 * MiB <= Meta);
        set_fpc(0ULL);
        read(0, gm + SC2, 16 * KiB);
        Cast(h(SC2H_UB), f(0), RoundMode::CAST_NONE, 4096); vectorDone();

        for (U nt = 0; nt != 40; ++nt) {
            ingress(0, ple + nt * WA, WA);
            for (U ks = 0; ks != 4; ++ks) pull(96 * KiB + ks * 1024, ks * W8 + 131072, 1024);
            U dstBase = nt < 32 ? KeysSuper + nt * 2 * MiB : ValSuper + (nt - 32) * 2 * MiB;
            edge<HardEvent::MTE1_MTE2>();
            copy_gm_to_cbuf(cache(A2_L1_0), gm + nz(A2, 0, 0), 0, 2, 1024, 0, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(6);
            SetFlag<HardEvent::MTE3_V>(5);
            for (U m128 = 0; m128 < valid; m128 += 128) {
                U rem = valid - m128;
                U mNext = (m128 + 128 < valid) ? (m128 + 128) : 0;
                SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1);
                SetFlag<HardEvent::FIX_M>(2); SetFlag<HardEvent::FIX_M>(3);
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
                {
                    WaitFlag<HardEvent::MTE2_MTE1>(6);
                    SetFlag<HardEvent::MTE1_MTE2>(6); WaitFlag<HardEvent::MTE1_MTE2>(6);
                    copy_gm_to_cbuf(cache(A2_L1_1), gm + nz(A2, m128, 1 * 512), 0, 2, 1024, 0, 0, PAD_NONE);
                    SetFlag<HardEvent::MTE2_MTE1>(6);
                    downPairContM128_4L0C<true, false, true, false>(0 * W8, 96 * KiB + 0 * 1024, A2_L1_0);
                }
                for (U ks = 1; ks != 3; ++ks) {
                    U curA2 = (ks & 1) ? A2_L1_1 : A2_L1_0;
                    U nxtA2 = (ks & 1) ? A2_L1_0 : A2_L1_1;
                    WaitFlag<HardEvent::MTE2_MTE1>(6);
                    SetFlag<HardEvent::MTE1_MTE2>(6); WaitFlag<HardEvent::MTE1_MTE2>(6);
                    copy_gm_to_cbuf(cache(nxtA2), gm + nz(A2, m128, (ks + 1) * 512), 0, 2, 1024, 0, 0, PAD_NONE);
                    SetFlag<HardEvent::MTE2_MTE1>(6);
                    downPairContM128_4L0C<false, false, false, true>(ks * W8, 96 * KiB + ks * 1024, curA2, 96 * KiB + (ks - 1) * 1024 + 512);
                }
                {
                    WaitFlag<HardEvent::MTE2_MTE1>(6);
                    SetFlag<HardEvent::MTE1_MTE2>(6); WaitFlag<HardEvent::MTE1_MTE2>(6);
                    copy_gm_to_cbuf(cache(A2_L1_0), gm + nz(A2, mNext, 0), 0, 2, 1024, 0, 0, PAD_NONE);
                    SetFlag<HardEvent::MTE2_MTE1>(6);
                    // Wait: ks=3 needs prevScOff for ks=2 t=3 (96K + 2560) AND sc2HOff for ks=3 t=0..2!
                    // Keep ks=2 t=3 explicit (only 1 call) so LastSc uses SC2H_UB cleanly!
                    dequantM32_G1_F16<false>(*this, 80 * KiB, 96 * KiB + 2 * 1024 + 512, 48 * KiB);
                    downPairContM128_4L0C<false, true, false, false>(3 * W8, 96 * KiB + 3 * 1024, A2_L1_1, SC2H_UB + 2 * m128);
                }
                dequantM32_G3_Finish_F16<false, true>(*this, 80 * KiB, 96 * KiB + 3 * 1024 + 512, 48 * KiB, 0, SC2H_UB + 2 * m128 + 192);
                set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
                WaitFlag<HardEvent::FIX_M>(2); WaitFlag<HardEvent::FIX_M>(3);
                wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

                // Launch 64 KiB GM write FIRST so MTE3 runs IN PARALLEL with ValSq AND next m128's ks==0 Cube!
                SetFlag<HardEvent::V_MTE3>(5); WaitFlag<HardEvent::V_MTE3>(5);
                copy_ubuf_to_gm(gm + dstBase + m128 * 512, ptr(0), 0, rem > 64 ? 2 : 1, 1024, 0, 0);
                SetFlag<HardEvent::MTE3_V>(5);
                if (nt >= 32) {
                    auto vH  = reinterpret_cast<Halves>(ptr(0));
                    auto sqF = fp(64 * KiB);
                    __VEC_SCOPE__ {
                        U n = 64; Mask mk = Reg::UpdateMask<float>(n); HVec hv; F a, b;
                        #pragma nounroll
                        for (U r = 0; r < 128; ++r) {
                            U ro = r * 256;
                            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, vH + ro);       Reg::Cast<float, half, UnpackF16ToF32>(a, hv, mk); Reg::Mul(a, a, a, mk);
                            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, vH + ro +  64); Reg::Cast<float, half, UnpackF16ToF32>(b, hv, mk); Reg::Mula(a, b, b, mk);
                            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, vH + ro + 128); Reg::Cast<float, half, UnpackF16ToF32>(b, hv, mk); Reg::Mula(a, b, b, mk);
                            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, vH + ro + 192); Reg::Cast<float, half, UnpackF16ToF32>(b, hv, mk); Reg::Mula(a, b, b, mk);
                            Reg::StoreAlign(sqF + r * 64, a, mk);
                        }
                    }
                    vectorDone();
                    BlockReduceSum<float>(f(100 * KiB), f(64 * KiB),  128, 64, 1, 1, 8); vectorDone();
                    BlockReduceSum<float>(f(104 * KiB), f(100 * KiB),  16, 64, 1, 1, 8); vectorDone();
                    if (nt != 32) {
                        pull(105 * KiB, VALSQ_L1 + m128 * 4, 512);
                        Add(f(104 * KiB), f(104 * KiB), f(105 * KiB), 128); vectorDone();
                    }
                    push(VALSQ_L1 + m128 * 4, 104 * KiB, 512);
                }
            }
            WaitFlag<HardEvent::MTE2_MTE1>(6);
            WaitFlag<HardEvent::MTE3_V>(5);
            edge<HardEvent::MTE3_MTE2>();
        }
        pull(0, VALSQ_L1, 16 * KiB);
        write(gm + ValSq, 0, 16 * KiB);
    }

    // WAVE-7 PITFALL #44 SAFE pleBlock32Impl<LastTile>:
    // - Pass 1 fuses UnpackF16ToF32 of KeysSuper directly inside FP32 VF (eliminates 4,096 Cast(8192) VFs!)
    // - Pass 1->3 transition fused into 2 compact VFs (eliminates 11,000+ tiny VFs!)
    // - Pass 3 overlaps HISTH_L1 MTE3 (4608 B) with conv+SiLU VF (for !LastTile)!
    // - Final writeback fuses UnpackF16ToF32 of H4H_L1 directly inside Add+checked VF (eliminates 4,096 Cast VFs!)
    template<bool LastTile>
    __aicore__ __attribute__((always_inline)) inline void pleBlock32Impl(U stream, U m32, U hL1Base, U count) {
        constexpr U KeysSuper = Phase, ValSuper = Phase + 64 * MiB, ValSq = Phase + 80 * MiB;
        constexpr U H4H_L1   = 512 * KiB;  // 128 KiB [512K..640K): delta_H [8 nt, 32, 256] FP16
        constexpr U W01F_L1  = 640 * KiB;  //   8 KiB [640K..648K): (w0*w1) FP32 (Pitfall #44 safe!)
        constexpr U W2H_L1   = 648 * KiB;  //   4 KiB [648K..652K)
        constexpr U CWH_L1   = 652 * KiB;  //  16 KiB [652K..668K): [8 nt, 4, 256] CONTIGUOUS per nt!
        constexpr U HISTH_L1 = 668 * KiB;  //  36 KiB [668K..704K): [8 nt, 9, 256] CONTIGUOUS per nt!
        constexpr U PF_L1_0  = 704 * KiB;  //  16 KiB [704K..720K)
        constexpr U PF_L1_1  = 720 * KiB;  //  16 KiB [720K..736K)
        half loH = static_cast<half>(-10.5f), hiH = static_cast<half>(10.5f), oneH = static_cast<half>(1.0f);

        if (count != 32) {
            fill(0, 0, 2048);
            for (U r = count; r != 32; ++r) push(hL1Base + r * 8192, 0, 8192);
        }

        // Pass 1 (100% FP32 tK/tH/tD with FUSED UnpackF16ToF32 of KeysSuper -> ZERO Cast(8192) VFs!)
        edge<HardEvent::MTE1_MTE2>();
        copy_gm_to_cbuf(cache(PF_L1_0), gm + KeysSuper + (stream * 8 + 0) * 2 * MiB + m32 * 512, 0, 1, 512, 0, 0, PAD_NONE);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        for (U np = 0; np != 4; ++np) {
            U nt0 = np * 2, nt1 = nt0 + 1;
            WaitFlag<HardEvent::MTE2_MTE1>(0);
            copy_gm_to_cbuf(cache(PF_L1_1), gm + KeysSuper + (stream * 8 + nt1) * 2 * MiB + m32 * 512, 0, 1, 512, 0, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(1);
            edge<HardEvent::V_MTE1>();
            copy_cbuf_to_ubuf(ptr(64 * KiB), cache(PF_L1_0), 0, 1, 512, 0, 0);
            copy_cbuf_to_ubuf(ptr(32 * KiB), cache(hL1Base + nt0 * 1024), 0, 32, 32, 224, 0);
            copy_cbuf_to_ubuf(ptr(80 * KiB), cache(W01F_L1 + nt0 * 1024), 0, 1, 32, 0, 0);
            edge<HardEvent::MTE1_V>();
            SetFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(0);
            if (np == 0) {
                auto kH = reinterpret_cast<Halves>(ptr(64 * KiB));
                auto hF = fp(32 * KiB), wF = fp(80 * KiB), tB = fp(82 * KiB);
                __VEC_SCOPE__ {
                    U n = 64; Mask mk = Reg::UpdateMask<float>(n);
                    HVec hv; F w0, w1, w2, w3, x, y, sk, sh, sd, p;
                    Reg::LoadAlign(w0, wF +   0); Reg::LoadAlign(w1, wF +  64);
                    Reg::LoadAlign(w2, wF + 128); Reg::LoadAlign(w3, wF + 192);
                    #pragma nounroll
                    for (U r = 0; r < 32; ++r) {
                        U ro = r * 256;
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, kH + ro +   0); Reg::Cast<float, half, UnpackF16ToF32>(x, hv, mk);
                        Reg::LoadAlign(y, hF + ro +   0);
                        Reg::Mul(sk, x, x, mk); Reg::Mul(sh, y, y, mk); Reg::Mul(p, x, y, mk); Reg::Mul(sd, p, w0, mk);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, kH + ro +  64); Reg::Cast<float, half, UnpackF16ToF32>(x, hv, mk);
                        Reg::LoadAlign(y, hF + ro +  64);
                        Reg::Mula(sk, x, x, mk); Reg::Mula(sh, y, y, mk); Reg::Mul(p, x, y, mk); Reg::Mula(sd, p, w1, mk);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, kH + ro + 128); Reg::Cast<float, half, UnpackF16ToF32>(x, hv, mk);
                        Reg::LoadAlign(y, hF + ro + 128);
                        Reg::Mula(sk, x, x, mk); Reg::Mula(sh, y, y, mk); Reg::Mul(p, x, y, mk); Reg::Mula(sd, p, w2, mk);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, kH + ro + 192); Reg::Cast<float, half, UnpackF16ToF32>(x, hv, mk);
                        Reg::LoadAlign(y, hF + ro + 192);
                        Reg::Mula(sk, x, x, mk); Reg::Mula(sh, y, y, mk); Reg::Mul(p, x, y, mk); Reg::Mula(sd, p, w3, mk);
                        Reg::StoreAlign(tB +        r * 64, sk, mk);
                        Reg::StoreAlign(tB + 2048 + r * 64, sh, mk);
                        Reg::StoreAlign(tB + 4096 + r * 64, sd, mk);
                    }
                }
                vectorDone();
            } else {
                auto kH = reinterpret_cast<Halves>(ptr(64 * KiB));
                auto hF = fp(32 * KiB), wF = fp(80 * KiB), tB = fp(82 * KiB);
                __VEC_SCOPE__ {
                    U n = 64; Mask mk = Reg::UpdateMask<float>(n);
                    HVec hv; F w0, w1, w2, w3, x, y, sk, sh, sd, p;
                    Reg::LoadAlign(w0, wF +   0); Reg::LoadAlign(w1, wF +  64);
                    Reg::LoadAlign(w2, wF + 128); Reg::LoadAlign(w3, wF + 192);
                    #pragma nounroll
                    for (U r = 0; r < 32; ++r) {
                        U ro = r * 256;
                        Reg::LoadAlign(sk, tB +        r * 64);
                        Reg::LoadAlign(sh, tB + 2048 + r * 64);
                        Reg::LoadAlign(sd, tB + 4096 + r * 64);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, kH + ro +   0); Reg::Cast<float, half, UnpackF16ToF32>(x, hv, mk);
                        Reg::LoadAlign(y, hF + ro +   0);
                        Reg::Mula(sk, x, x, mk); Reg::Mula(sh, y, y, mk); Reg::Mul(p, x, y, mk); Reg::Mula(sd, p, w0, mk);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, kH + ro +  64); Reg::Cast<float, half, UnpackF16ToF32>(x, hv, mk);
                        Reg::LoadAlign(y, hF + ro +  64);
                        Reg::Mula(sk, x, x, mk); Reg::Mula(sh, y, y, mk); Reg::Mul(p, x, y, mk); Reg::Mula(sd, p, w1, mk);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, kH + ro + 128); Reg::Cast<float, half, UnpackF16ToF32>(x, hv, mk);
                        Reg::LoadAlign(y, hF + ro + 128);
                        Reg::Mula(sk, x, x, mk); Reg::Mula(sh, y, y, mk); Reg::Mul(p, x, y, mk); Reg::Mula(sd, p, w2, mk);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, kH + ro + 192); Reg::Cast<float, half, UnpackF16ToF32>(x, hv, mk);
                        Reg::LoadAlign(y, hF + ro + 192);
                        Reg::Mula(sk, x, x, mk); Reg::Mula(sh, y, y, mk); Reg::Mul(p, x, y, mk); Reg::Mula(sd, p, w3, mk);
                        Reg::StoreAlign(tB +        r * 64, sk, mk);
                        Reg::StoreAlign(tB + 2048 + r * 64, sh, mk);
                        Reg::StoreAlign(tB + 4096 + r * 64, sd, mk);
                    }
                }
                vectorDone();
            }

            WaitFlag<HardEvent::MTE2_MTE1>(1);
            U nextNt = (np != 3) ? (nt1 + 1) : 0;
            copy_gm_to_cbuf(cache(PF_L1_0), gm + KeysSuper + (stream * 8 + nextNt) * 2 * MiB + m32 * 512, 0, 1, 512, 0, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            edge<HardEvent::V_MTE1>();
            copy_cbuf_to_ubuf(ptr(64 * KiB), cache(PF_L1_1), 0, 1, 512, 0, 0);
            copy_cbuf_to_ubuf(ptr(32 * KiB), cache(hL1Base + nt1 * 1024), 0, 32, 32, 224, 0);
            copy_cbuf_to_ubuf(ptr(80 * KiB), cache(W01F_L1 + nt1 * 1024), 0, 1, 32, 0, 0);
            edge<HardEvent::MTE1_V>();
            SetFlag<HardEvent::MTE1_MTE2>(1); WaitFlag<HardEvent::MTE1_MTE2>(1);
            {
                auto kH = reinterpret_cast<Halves>(ptr(64 * KiB));
                auto hF = fp(32 * KiB), wF = fp(80 * KiB), tB = fp(82 * KiB);
                __VEC_SCOPE__ {
                    U n = 64; Mask mk = Reg::UpdateMask<float>(n);
                    HVec hv; F w0, w1, w2, w3, x, y, sk, sh, sd, p;
                    Reg::LoadAlign(w0, wF +   0); Reg::LoadAlign(w1, wF +  64);
                    Reg::LoadAlign(w2, wF + 128); Reg::LoadAlign(w3, wF + 192);
                    #pragma nounroll
                    for (U r = 0; r < 32; ++r) {
                        U ro = r * 256;
                        Reg::LoadAlign(sk, tB +        r * 64);
                        Reg::LoadAlign(sh, tB + 2048 + r * 64);
                        Reg::LoadAlign(sd, tB + 4096 + r * 64);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, kH + ro +   0); Reg::Cast<float, half, UnpackF16ToF32>(x, hv, mk);
                        Reg::LoadAlign(y, hF + ro +   0);
                        Reg::Mula(sk, x, x, mk); Reg::Mula(sh, y, y, mk); Reg::Mul(p, x, y, mk); Reg::Mula(sd, p, w0, mk);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, kH + ro +  64); Reg::Cast<float, half, UnpackF16ToF32>(x, hv, mk);
                        Reg::LoadAlign(y, hF + ro +  64);
                        Reg::Mula(sk, x, x, mk); Reg::Mula(sh, y, y, mk); Reg::Mul(p, x, y, mk); Reg::Mula(sd, p, w1, mk);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, kH + ro + 128); Reg::Cast<float, half, UnpackF16ToF32>(x, hv, mk);
                        Reg::LoadAlign(y, hF + ro + 128);
                        Reg::Mula(sk, x, x, mk); Reg::Mula(sh, y, y, mk); Reg::Mul(p, x, y, mk); Reg::Mula(sd, p, w2, mk);
                        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, kH + ro + 192); Reg::Cast<float, half, UnpackF16ToF32>(x, hv, mk);
                        Reg::LoadAlign(y, hF + ro + 192);
                        Reg::Mula(sk, x, x, mk); Reg::Mula(sh, y, y, mk); Reg::Mul(p, x, y, mk); Reg::Mula(sd, p, w3, mk);
                        Reg::StoreAlign(tB +        r * 64, sk, mk);
                        Reg::StoreAlign(tB + 2048 + r * 64, sh, mk);
                        Reg::StoreAlign(tB + 4096 + r * 64, sd, mk);
                    }
                }
                vectorDone();
            }
        }
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        // 1-shot BlockReduceSum + 2 compact fused VFs (replaces 24 separate tiny VFs!)
        BlockReduceSum<float>(f(106 * KiB), f(82 * KiB), 96, 64, 1, 1, 8); vectorDone();
        BlockReduceSum<float>(f(110 * KiB), f(106 * KiB), 12, 64, 1, 1, 8); vectorDone();
        read(96 * KiB, gm + ValSq + m32 * 4, 128);
        {
            auto red    = fp(110 * KiB);
            auto vsq    = fp(96 * KiB);
            auto status = fp(Health);
            auto outH   = reinterpret_cast<Halves>(ptr(82 * KiB));
            __VEC_SCOPE__ {
                U width = 64; Mask all = Reg::UpdateMask<float>(width), keep, nonneg;
                I lane, b32; F sk, sh, sd, vs, bad, z, one, x, neg, g, inv; HVec hc, hg;
                Reg::Arange<int32_t>(lane, 0); Reg::Duplicate(b32, 32, all);
                Reg::Compare<int32_t, CMPMODE::LT>(keep, lane, b32, all);
                Reg::Duplicate(z, 0.f, all); Reg::Duplicate(one, 1.f, all);
                Reg::LoadAlign(bad, status);
                Reg::LoadAlign(sk, red +  0); Reg::Select(sk, sk, z, keep); checked(sk, bad, 0.f, 3.40282346e38f, all);
                Reg::LoadAlign(sh, red + 32); Reg::Select(sh, sh, z, keep); checked(sh, bad, 0.f, 3.40282346e38f, all);
                Reg::LoadAlign(sd, red + 64); Reg::Select(sd, sd, z, keep);
                Reg::Muls(sk, sk, 1.f / 2048.f, all); Reg::Adds(sk, sk, 1.e-6f, all); Reg::Sqrt(sk, sk, all); Reg::Div(sk, one, sk, all);
                Reg::Muls(sh, sh, 1.f / 2048.f, all); Reg::Adds(sh, sh, 1.e-6f, all); Reg::Sqrt(sh, sh, all); Reg::Div(sh, one, sh, all);
                Reg::Mul(sk, sk, sh, all); Reg::Mul(sd, sd, sk, all);
                checked(sd, bad, -3.40282346e38f, 3.40282346e38f, all);
                Reg::Muls(sd, sd, 0.02209708691f, all);
                Reg::Compare<float, CMPMODE::GE>(nonneg, sd, z, all);
                Reg::Abs(x, sd, all); Reg::Maxs(x, x, 1.e-6f, all); Reg::Sqrt(x, x, all);
                Reg::Neg(neg, x, all); Reg::Select(x, x, neg, nonneg); sigmoid(g, x, all);
                Reg::LoadAlign(vs, vsq); Reg::Select(vs, vs, z, keep);
                Reg::Mul(inv, g, g, all); Reg::Mul(inv, inv, vs, all);
                checked(inv, bad, 0.f, 3.40282346e38f, all);
                Reg::Muls(inv, inv, 1.f / 2048.f, all); Reg::Adds(inv, inv, 1.e-6f, all); Reg::Sqrt(inv, inv, all);
                Reg::Div(inv, g, inv, all);
                Reg::Cast<half, float, PackF32ToF16>(hc, inv, all);
                Reg::Cast<half, float, PackF32ToF16>(hg, g,   all);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outH +  0, hc, all);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(outH + 64, hg, all);
                Reg::StoreAlign(status, bad, all);
            }
            vectorDone();
        }

        // Pass 3 (WAVE-7: ping-pong 48K/64K async H4H_L1 MTE3 + overlapped HISTH_L1 MTE3 || conv+SiLU VF!)
        U take = valid < 10 ? valid : 10;
        edge<HardEvent::MTE1_MTE2>();
        copy_gm_to_cbuf(cache(PF_L1_0), gm + ValSuper + 0 * 2 * MiB + m32 * 512, 0, 1, 512, 0, 0, PAD_NONE);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        SetFlag<HardEvent::MTE3_MTE1>(2);
        SetFlag<HardEvent::MTE3_MTE1>(3);
        if constexpr (!LastTile) SetFlag<HardEvent::MTE3_V>(4);
        for (U np = 0; np != 4; ++np) {
            U nt0 = np * 2, nt1 = nt0 + 1;
            {
                U nt = nt0, band = stream * 8 + nt;
                WaitFlag<HardEvent::MTE2_MTE1>(0);
                copy_gm_to_cbuf(cache(PF_L1_1), gm + ValSuper + nt1 * 2 * MiB + m32 * 512, 0, 1, 512, 0, 0, PAD_NONE);
                SetFlag<HardEvent::MTE2_MTE1>(1);
                WaitFlag<HardEvent::MTE3_MTE1>(2);
                if constexpr (!LastTile) WaitFlag<HardEvent::MTE3_V>(4);
                edge<HardEvent::V_MTE1>();
                copy_cbuf_to_ubuf(ptr(48 * KiB), cache(PF_L1_0), 0, 1, 512, 0, 0);
                copy_cbuf_to_ubuf(ptr(80 * KiB), cache(W2H_L1   + nt * 512),  0, 1, 16,  0, 0);
                copy_cbuf_to_ubuf(ptr(0),        cache(HISTH_L1 + nt * 4608), 0, 1, 144, 0, 0);
                copy_cbuf_to_ubuf(ptr(38 * KiB), cache(CWH_L1   + nt * 2048), 0, 1, 64,  0, 0);
                edge<HardEvent::MTE1_V>();
                SetFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(0);
                {
                    auto vH = reinterpret_cast<Halves>(ptr(48 * KiB));
                    auto cH = reinterpret_cast<Halves>(ptr(4608));
                    auto wH = reinterpret_cast<Halves>(ptr(80 * KiB));
                    auto cs = reinterpret_cast<Halves>(ptr(82 * KiB));
                    __VEC_SCOPE__ {
                        U n = 128; Mask mk = Reg::UpdateMask<half>(n); HVec w0, w1, x0, x1;
                        Reg::LoadAlign(w0, wH); Reg::LoadAlign(w1, wH + 128);
                        #pragma nounroll
                        for (U r = 0; r < 32; ++r) {
                            half s = cs[r]; U ro = r * 256;
                            Reg::LoadAlign(x0, vH + ro);       Reg::Mul(x0, x0, w0, mk); Reg::Muls(x0, x0, s, mk); Reg::StoreAlign(cH + ro,       x0, mk);
                            Reg::LoadAlign(x1, vH + ro + 128); Reg::Mul(x1, x1, w1, mk); Reg::Muls(x1, x1, s, mk); Reg::StoreAlign(cH + ro + 128, x1, mk);
                        }
                    }
                    vectorDone();
                }
                if constexpr (!LastTile) {
                    SetFlag<HardEvent::V_MTE3>(4); WaitFlag<HardEvent::V_MTE3>(4);
                    copy_ubuf_to_cbuf(cache(HISTH_L1 + nt * 4608), ptr(16384), 0, 1, 144, 0, 0);
                    SetFlag<HardEvent::MTE3_V>(4);
                } else if (take) {
                    Cast(f(84 * KiB), h((9 + count - take) * 512), RoundMode::CAST_NONE, take * 256); vectorDone();
                    U rSlot = (start + valid - take) % 10;
                    U first = rSlot + take > 10 ? 10 - rSlot : take;
                    write(ring + rSlot * 32768 + band * 1024, 84 * KiB, 1024, first, 31744);
                    if (first < take) write(ring + band * 1024, 84 * KiB + first * 1024, 1024, take - first, 31744);
                }
                {
                    auto srcH = reinterpret_cast<Halves>(ptr(0));
                    auto cwH  = reinterpret_cast<Halves>(ptr(38 * KiB));
                    auto vdH  = reinterpret_cast<Halves>(ptr(48 * KiB));
                    auto gH   = reinterpret_cast<Halves>(ptr(82 * KiB + 128));
                    __VEC_SCOPE__ {
                        U n = 128; Mask mk = Reg::UpdateMask<half>(n);
                        HVec w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
                        HVec s0, s1, x0, x1, n0, n1, g0, g1;
                        Reg::LoadAlign(w0a, cwH +   0); Reg::LoadAlign(w0b, cwH + 128);
                        Reg::LoadAlign(w1a, cwH + 256); Reg::LoadAlign(w1b, cwH + 384);
                        Reg::LoadAlign(w2a, cwH + 512); Reg::LoadAlign(w2b, cwH + 640);
                        Reg::LoadAlign(w3a, cwH + 768); Reg::LoadAlign(w3b, cwH + 896);
                        #pragma nounroll
                        for (U r = 0; r < 32; ++r) {
                            U ro = r * 256;
                            Reg::LoadAlign(x0, srcH + ro);            Reg::LoadAlign(x1, srcH + ro + 128);
                            Reg::Mul(s0, x0, w0a, mk);                Reg::Mul(s1, x1, w0b, mk);
                            Reg::LoadAlign(x0, srcH + ro +  768);     Reg::LoadAlign(x1, srcH + ro +  896);
                            Reg::Mula(s0, x0, w1a, mk);               Reg::Mula(s1, x1, w1b, mk);
                            Reg::LoadAlign(x0, srcH + ro + 1536);     Reg::LoadAlign(x1, srcH + ro + 1664);
                            Reg::Mula(s0, x0, w2a, mk);               Reg::Mula(s1, x1, w2b, mk);
                            Reg::LoadAlign(x0, srcH + ro + 2304);     Reg::LoadAlign(x1, srcH + ro + 2432);
                            Reg::Mula(s0, x0, w3a, mk);               Reg::Mula(s1, x1, w3b, mk);
                            Reg::Neg(n0, s0, mk);                     Reg::Neg(n1, s1, mk);
                            sigmoidFastPairNegF16(g0, g1, n0, n1, loH, hiH, oneH, mk);
                            Reg::Mul(s0, s0, g0, mk);                 Reg::Mul(s1, s1, g1, mk);
                            half gv = gH[r];
                            Reg::LoadAlign(x0, vdH + ro);             Reg::LoadAlign(x1, vdH + ro + 128);
                            Reg::Muls(x0, x0, gv, mk);                Reg::Muls(x1, x1, gv, mk);
                            Reg::Add(s0, s0, x0, mk);                 Reg::Add(s1, s1, x1, mk);
                            Reg::StoreAlign(vdH + ro, s0, mk);        Reg::StoreAlign(vdH + ro + 128, s1, mk);
                        }
                    }
                    vectorDone();
                }
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
                copy_ubuf_to_cbuf(cache(H4H_L1 + nt * 16384), ptr(48 * KiB), 0, 1, 512, 0, 0);
                SetFlag<HardEvent::MTE3_MTE1>(2);
            }
            {
                U nt = nt1, band = stream * 8 + nt;
                WaitFlag<HardEvent::MTE2_MTE1>(1);
                U nextNt = (np != 3) ? (nt1 + 1) : 0;
                copy_gm_to_cbuf(cache(PF_L1_0), gm + ValSuper + nextNt * 2 * MiB + m32 * 512, 0, 1, 512, 0, 0, PAD_NONE);
                SetFlag<HardEvent::MTE2_MTE1>(0);
                WaitFlag<HardEvent::MTE3_MTE1>(3);
                if constexpr (!LastTile) WaitFlag<HardEvent::MTE3_V>(4);
                edge<HardEvent::V_MTE1>();
                copy_cbuf_to_ubuf(ptr(64 * KiB), cache(PF_L1_1), 0, 1, 512, 0, 0);
                copy_cbuf_to_ubuf(ptr(80 * KiB), cache(W2H_L1   + nt * 512),  0, 1, 16,  0, 0);
                copy_cbuf_to_ubuf(ptr(0),        cache(HISTH_L1 + nt * 4608), 0, 1, 144, 0, 0);
                copy_cbuf_to_ubuf(ptr(38 * KiB), cache(CWH_L1   + nt * 2048), 0, 1, 64,  0, 0);
                edge<HardEvent::MTE1_V>();
                SetFlag<HardEvent::MTE1_MTE2>(1); WaitFlag<HardEvent::MTE1_MTE2>(1);
                {
                    auto vH = reinterpret_cast<Halves>(ptr(64 * KiB));
                    auto cH = reinterpret_cast<Halves>(ptr(4608));
                    auto wH = reinterpret_cast<Halves>(ptr(80 * KiB));
                    auto cs = reinterpret_cast<Halves>(ptr(82 * KiB));
                    __VEC_SCOPE__ {
                        U n = 128; Mask mk = Reg::UpdateMask<half>(n); HVec w0, w1, x0, x1;
                        Reg::LoadAlign(w0, wH); Reg::LoadAlign(w1, wH + 128);
                        #pragma nounroll
                        for (U r = 0; r < 32; ++r) {
                            half s = cs[r]; U ro = r * 256;
                            Reg::LoadAlign(x0, vH + ro);       Reg::Mul(x0, x0, w0, mk); Reg::Muls(x0, x0, s, mk); Reg::StoreAlign(cH + ro,       x0, mk);
                            Reg::LoadAlign(x1, vH + ro + 128); Reg::Mul(x1, x1, w1, mk); Reg::Muls(x1, x1, s, mk); Reg::StoreAlign(cH + ro + 128, x1, mk);
                        }
                    }
                    vectorDone();
                }
                if constexpr (!LastTile) {
                    SetFlag<HardEvent::V_MTE3>(4); WaitFlag<HardEvent::V_MTE3>(4);
                    copy_ubuf_to_cbuf(cache(HISTH_L1 + nt * 4608), ptr(16384), 0, 1, 144, 0, 0);
                    SetFlag<HardEvent::MTE3_V>(4);
                } else if (take) {
                    Cast(f(84 * KiB), h((9 + count - take) * 512), RoundMode::CAST_NONE, take * 256); vectorDone();
                    U rSlot = (start + valid - take) % 10;
                    U first = rSlot + take > 10 ? 10 - rSlot : take;
                    write(ring + rSlot * 32768 + band * 1024, 84 * KiB, 1024, first, 31744);
                    if (first < take) write(ring + band * 1024, 84 * KiB + first * 1024, 1024, take - first, 31744);
                }
                {
                    auto srcH = reinterpret_cast<Halves>(ptr(0));
                    auto cwH  = reinterpret_cast<Halves>(ptr(38 * KiB));
                    auto vdH  = reinterpret_cast<Halves>(ptr(64 * KiB));
                    auto gH   = reinterpret_cast<Halves>(ptr(82 * KiB + 128));
                    __VEC_SCOPE__ {
                        U n = 128; Mask mk = Reg::UpdateMask<half>(n);
                        HVec w0a, w0b, w1a, w1b, w2a, w2b, w3a, w3b;
                        HVec s0, s1, x0, x1, n0, n1, g0, g1;
                        Reg::LoadAlign(w0a, cwH +   0); Reg::LoadAlign(w0b, cwH + 128);
                        Reg::LoadAlign(w1a, cwH + 256); Reg::LoadAlign(w1b, cwH + 384);
                        Reg::LoadAlign(w2a, cwH + 512); Reg::LoadAlign(w2b, cwH + 640);
                        Reg::LoadAlign(w3a, cwH + 768); Reg::LoadAlign(w3b, cwH + 896);
                        #pragma nounroll
                        for (U r = 0; r < 32; ++r) {
                            U ro = r * 256;
                            Reg::LoadAlign(x0, srcH + ro);            Reg::LoadAlign(x1, srcH + ro + 128);
                            Reg::Mul(s0, x0, w0a, mk);                Reg::Mul(s1, x1, w0b, mk);
                            Reg::LoadAlign(x0, srcH + ro +  768);     Reg::LoadAlign(x1, srcH + ro +  896);
                            Reg::Mula(s0, x0, w1a, mk);               Reg::Mula(s1, x1, w1b, mk);
                            Reg::LoadAlign(x0, srcH + ro + 1536);     Reg::LoadAlign(x1, srcH + ro + 1664);
                            Reg::Mula(s0, x0, w2a, mk);               Reg::Mula(s1, x1, w2b, mk);
                            Reg::LoadAlign(x0, srcH + ro + 2304);     Reg::LoadAlign(x1, srcH + ro + 2432);
                            Reg::Mula(s0, x0, w3a, mk);               Reg::Mula(s1, x1, w3b, mk);
                            Reg::Neg(n0, s0, mk);                     Reg::Neg(n1, s1, mk);
                            sigmoidFastPairNegF16(g0, g1, n0, n1, loH, hiH, oneH, mk);
                            Reg::Mul(s0, s0, g0, mk);                 Reg::Mul(s1, s1, g1, mk);
                            half gv = gH[r];
                            Reg::LoadAlign(x0, vdH + ro);             Reg::LoadAlign(x1, vdH + ro + 128);
                            Reg::Muls(x0, x0, gv, mk);                Reg::Muls(x1, x1, gv, mk);
                            Reg::Add(s0, s0, x0, mk);                 Reg::Add(s1, s1, x1, mk);
                            Reg::StoreAlign(vdH + ro, s0, mk);        Reg::StoreAlign(vdH + ro + 128, s1, mk);
                        }
                    }
                    vectorDone();
                }
                SetFlag<HardEvent::V_MTE3>(3); WaitFlag<HardEvent::V_MTE3>(3);
                copy_ubuf_to_cbuf(cache(H4H_L1 + nt * 16384), ptr(64 * KiB), 0, 1, 512, 0, 0);
                SetFlag<HardEvent::MTE3_MTE1>(3);
            }
        }
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE3_MTE1>(2);
        WaitFlag<HardEvent::MTE3_MTE1>(3);
        if constexpr (!LastTile) WaitFlag<HardEvent::MTE3_V>(4);

        // Fused H4_L1 + UnpackF16ToF32(delta_H) + checked() -> GM H4 (ZERO Cast(8192) VFs, ZERO verify() pass!)
        SetFlag<HardEvent::MTE3_V>(0); SetFlag<HardEvent::MTE3_V>(1);
        for (U blk = 0; blk < count; blk += 8) {
            U n0 = count - blk < 4 ? count - blk : 4;
            WaitFlag<HardEvent::MTE3_V>(0);
            edge<HardEvent::V_MTE1>();
            copy_cbuf_to_ubuf(ptr(0), cache(hL1Base + blk * 8192), 0, 1, n0 * 256, 0, 0);
            for (U nt = 0; nt != 8; ++nt)
                copy_cbuf_to_ubuf(ptr(64 * KiB + nt * n0 * 512), cache(H4H_L1 + nt * 16384 + blk * 512), 0, 1, n0 * 16, 0, 0);
            edge<HardEvent::MTE1_V>();
            {
                auto hP = fp(0), status = fp(Health);
                auto dH = reinterpret_cast<Halves>(ptr(64 * KiB));
                __VEC_SCOPE__ {
                    U n = 64; Mask mk = Reg::UpdateMask<float>(n), good;
                    HVec hv; F a, b, ax, bad, z, one, lim;
                    Reg::LoadAlign(bad, status);
                    Reg::Duplicate(z, 0.f, mk); Reg::Duplicate(one, 1.f, mk);
                    Reg::Duplicate(lim, 3.40282346e38f, mk);
                    #pragma nounroll
                    for (U nt = 0; nt < 8; ++nt) {
                        U dBase = nt * n0 * 256;
                        #pragma nounroll
                        for (U r = 0; r < n0; ++r) {
                            U ho = r * 2048 + nt * 256, doff = dBase + r * 256;
                            Reg::LoadAlign(a, hP + ho);       Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, dH + doff);       Reg::Cast<float, half, UnpackF16ToF32>(b, hv, mk); Reg::Add(a, a, b, mk); Reg::Abs(ax, a, mk); Reg::Compare<float, CMPMODE::LE>(good, ax, lim, mk); Reg::Select(bad, bad, one, good); Reg::Select(a, a, z, good); Reg::StoreAlign(hP + ho,       a, mk);
                            Reg::LoadAlign(a, hP + ho + 64);  Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, dH + doff + 64);  Reg::Cast<float, half, UnpackF16ToF32>(b, hv, mk); Reg::Add(a, a, b, mk); Reg::Abs(ax, a, mk); Reg::Compare<float, CMPMODE::LE>(good, ax, lim, mk); Reg::Select(bad, bad, one, good); Reg::Select(a, a, z, good); Reg::StoreAlign(hP + ho + 64,  a, mk);
                            Reg::LoadAlign(a, hP + ho + 128); Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, dH + doff + 128); Reg::Cast<float, half, UnpackF16ToF32>(b, hv, mk); Reg::Add(a, a, b, mk); Reg::Abs(ax, a, mk); Reg::Compare<float, CMPMODE::LE>(good, ax, lim, mk); Reg::Select(bad, bad, one, good); Reg::Select(a, a, z, good); Reg::StoreAlign(hP + ho + 128, a, mk);
                            Reg::LoadAlign(a, hP + ho + 192); Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, dH + doff + 192); Reg::Cast<float, half, UnpackF16ToF32>(b, hv, mk); Reg::Add(a, a, b, mk); Reg::Abs(ax, a, mk); Reg::Compare<float, CMPMODE::LE>(good, ax, lim, mk); Reg::Select(bad, bad, one, good); Reg::Select(a, a, z, good); Reg::StoreAlign(hP + ho + 192, a, mk);
                        }
                    }
                    Reg::StoreAlign(status, bad, mk);
                }
                vectorDone();
            }
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
            copy_ubuf_to_gm(gm + (m32 + blk) * 32768 + stream * 8192, ptr(0), 0, n0, 256, 0, 768);
            SetFlag<HardEvent::MTE3_V>(0);

            if (blk + 4 < count) {
                U n1 = count - (blk + 4) < 4 ? count - (blk + 4) : 4;
                WaitFlag<HardEvent::MTE3_V>(1);
                edge<HardEvent::V_MTE1>();
                copy_cbuf_to_ubuf(ptr(32 * KiB), cache(hL1Base + (blk + 4) * 8192), 0, 1, n1 * 256, 0, 0);
                for (U nt = 0; nt != 8; ++nt)
                    copy_cbuf_to_ubuf(ptr(64 * KiB + nt * n1 * 512), cache(H4H_L1 + nt * 16384 + (blk + 4) * 512), 0, 1, n1 * 16, 0, 0);
                edge<HardEvent::MTE1_V>();
                {
                    auto hP = fp(32 * KiB), status = fp(Health);
                    auto dH = reinterpret_cast<Halves>(ptr(64 * KiB));
                    __VEC_SCOPE__ {
                        U n = 64; Mask mk = Reg::UpdateMask<float>(n), good;
                        HVec hv; F a, b, ax, bad, z, one, lim;
                        Reg::LoadAlign(bad, status);
                        Reg::Duplicate(z, 0.f, mk); Reg::Duplicate(one, 1.f, mk);
                        Reg::Duplicate(lim, 3.40282346e38f, mk);
                        #pragma nounroll
                        for (U nt = 0; nt < 8; ++nt) {
                            U dBase = nt * n1 * 256;
                            #pragma nounroll
                            for (U r = 0; r < n1; ++r) {
                                U ho = r * 2048 + nt * 256, doff = dBase + r * 256;
                                Reg::LoadAlign(a, hP + ho);       Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, dH + doff);       Reg::Cast<float, half, UnpackF16ToF32>(b, hv, mk); Reg::Add(a, a, b, mk); Reg::Abs(ax, a, mk); Reg::Compare<float, CMPMODE::LE>(good, ax, lim, mk); Reg::Select(bad, bad, one, good); Reg::Select(a, a, z, good); Reg::StoreAlign(hP + ho,       a, mk);
                                Reg::LoadAlign(a, hP + ho + 64);  Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, dH + doff + 64);  Reg::Cast<float, half, UnpackF16ToF32>(b, hv, mk); Reg::Add(a, a, b, mk); Reg::Abs(ax, a, mk); Reg::Compare<float, CMPMODE::LE>(good, ax, lim, mk); Reg::Select(bad, bad, one, good); Reg::Select(a, a, z, good); Reg::StoreAlign(hP + ho + 64,  a, mk);
                                Reg::LoadAlign(a, hP + ho + 128); Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, dH + doff + 128); Reg::Cast<float, half, UnpackF16ToF32>(b, hv, mk); Reg::Add(a, a, b, mk); Reg::Abs(ax, a, mk); Reg::Compare<float, CMPMODE::LE>(good, ax, lim, mk); Reg::Select(bad, bad, one, good); Reg::Select(a, a, z, good); Reg::StoreAlign(hP + ho + 128, a, mk);
                                Reg::LoadAlign(a, hP + ho + 192); Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hv, dH + doff + 192); Reg::Cast<float, half, UnpackF16ToF32>(b, hv, mk); Reg::Add(a, a, b, mk); Reg::Abs(ax, a, mk); Reg::Compare<float, CMPMODE::LE>(good, ax, lim, mk); Reg::Select(bad, bad, one, good); Reg::Select(a, a, z, good); Reg::StoreAlign(hP + ho + 192, a, mk);
                            }
                        }
                        Reg::StoreAlign(status, bad, mk);
                    }
                    vectorDone();
                }
                SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
                copy_ubuf_to_gm(gm + (m32 + blk + 4) * 32768 + stream * 8192, ptr(32 * KiB), 0, n1, 256, 0, 768);
                SetFlag<HardEvent::MTE3_V>(1);
            }
        }
        WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1);
        edge<HardEvent::MTE3_MTE2>();
    }
    __aicore__ __attribute__((always_inline)) inline void pleBlock32(U stream, U m32, U hL1Base, U count) {
        if (m32 + 32 >= valid) pleBlock32Impl<true>(stream, m32, hL1Base, count);
        else                   pleBlock32Impl<false>(stream, m32, hL1Base, count);
    }

    __aicore__ __attribute__((noinline)) void pleStreamDirect(U stream) {
        constexpr U H4_L1_0  = 0;          // 256 KiB [0..256K): [32, 2048] FP32 ping-pong 0
        constexpr U H4_L1_1  = 256 * KiB;  // 256 KiB [256K..512K): [32, 2048] FP32 ping-pong 1
        constexpr U W01F_L1  = 640 * KiB;  //   8 KiB [640K..648K): (w0*w1) FP32 (Pitfall #44 safe!)
        constexpr U W2H_L1   = 648 * KiB;  //   4 KiB [648K..652K)
        constexpr U CWH_L1   = 652 * KiB;  //  16 KiB [652K..668K): [8 nt, 4, 256] CONTIGUOUS per nt!
        constexpr U HISTH_L1 = 668 * KiB;  //  36 KiB [668K..704K): [8 nt, 9, 256] CONTIGUOUS per nt!
        static_assert(HISTH_L1 + 68 * KiB <= 1008 * KiB);

        // Load weights + initial ring history into CONTIGUOUS per-nt L1 slots ONCE per stream!
        GM_ADDR wBase = ple + 160 * W8 + stream * 8192;
        read(0, wBase,         8192);
        read(8 * KiB, wBase + 32768, 8192);
        Mul(f(0), f(0), f(8 * KiB), 2048); vectorDone();
        push(W01F_L1, 0, 8192);

        read(0, wBase + 65536, 8192);
        Cast(h(16 * KiB), f(0), RoundMode::CAST_RINT, 2048); vectorDone();
        push(W2H_L1, 16 * KiB, 4096);

        read(0, ple + 160 * W8 + 98304 + stream * 8192, 8192, 4, 24576);
        Cast(h(32 * KiB), f(0), RoundMode::CAST_RINT, 8192); vectorDone();
        edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
        for (U nt = 0; nt != 8; ++nt)
            copy_ubuf_to_cbuf(cache(CWH_L1 + nt * 2048), ptr(32 * KiB + nt * 512), 0, 4, 16, 112, 0);
        edge<HardEvent::MTE3_MTE1>(); edge<HardEvent::MTE3_V>();

        if (!start) {
            fill(0, 0, 1152);
            for (U nt = 0; nt != 8; ++nt) push(HISTH_L1 + nt * 4608, 0, 4608);
        } else {
            U slot = (start - 9) % 10, first = slot > 1 ? 10 - slot : 9;
            read(0, ring + slot * 32768 + stream * 8192, 8192, first, 24576);
            if (first < 9) read(first * 8192, ring + stream * 8192, 8192, 9 - first, 24576);
            Cast(h(72 * KiB),        f(0),        RoundMode::CAST_RINT, 8192); vectorDone();
            Cast(h(72 * KiB + 16384), f(32 * KiB), RoundMode::CAST_RINT, 8192); vectorDone();
            Cast(h(72 * KiB + 32768), f(64 * KiB), RoundMode::CAST_RINT, 2048); vectorDone();
            edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
            for (U nt = 0; nt != 8; ++nt)
                copy_ubuf_to_cbuf(cache(HISTH_L1 + nt * 4608), ptr(72 * KiB + nt * 512), 0, 9, 16, 112, 0);
            edge<HardEvent::MTE3_MTE1>(); edge<HardEvent::MTE3_V>();
        }

        U cInit = valid < 32 ? valid : 32;
        edge<HardEvent::MTE1_MTE2>();
        copy_gm_to_cbuf(cache(H4_L1_0), gm + 0 * 32768 + stream * 8192, 0, cInit ? cInit : 1, 256, 768, 0, PAD_NONE);
        SetFlag<HardEvent::MTE2_MTE1>(5);

        for (U m64 = 0; m64 < valid; m64 += 64) {
            U m0 = m64, m1 = m64 + 32;
            U c0 = (valid > m0) ? ((valid - m0 < 32) ? (valid - m0) : 32) : 0;
            U c1 = (valid > m1) ? ((valid - m1 < 32) ? (valid - m1) : 32) : 0;
            U m2 = (m64 + 64 < valid) ? (m64 + 64) : 0;
            U c2 = (valid > m2) ? ((valid - m2 < 32) ? (valid - m2) : 32) : 0;

            WaitFlag<HardEvent::MTE2_MTE1>(5);
            copy_gm_to_cbuf(cache(H4_L1_1), gm + (c1 ? m1 : 0) * 32768 + stream * 8192, 0, c1 ? c1 : 1, 256, 768, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(6);
            pleBlock32(stream, m0, H4_L1_0, c0);
            SetFlag<HardEvent::MTE1_MTE2>(5); WaitFlag<HardEvent::MTE1_MTE2>(5);

            WaitFlag<HardEvent::MTE2_MTE1>(6);
            copy_gm_to_cbuf(cache(H4_L1_0), gm + (c2 ? m2 : 0) * 32768 + stream * 8192, 0, c2 ? c2 : 1, 256, 768, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(5);
            if (c1) pleBlock32(stream, m1, H4_L1_1, c1);
            SetFlag<HardEvent::MTE1_MTE2>(6); WaitFlag<HardEvent::MTE1_MTE2>(6);
        }
        WaitFlag<HardEvent::MTE2_MTE1>(5);
    }

    __aicore__ __attribute__((noinline)) void layerOne() {
        for (U m = 0; m < padded; m += 64) quantize2K_L1(m, Phase + m * 8192, A2, SC2);
        pleProjectSuper();
        for (U stream = 0; stream != 4; ++stream) pleStreamDirect(stream);
    }
