    __aicore__ inline U live(U m) { return m>=valid ? 0 : (valid-m<64 ? valid-m : 64); }
    __aicore__ inline U nz(U base,U m,U k) {
        return base+(k/512*32+m/128)*65536+(k%512/32*128+m%128)*32;
    }
    __aicore__ inline void stripIn(U dst,U src,U pitch,U count) {
        if (count<64) fill(dst,0,8192);
        if (count) read(dst,gm+src,512,count,pitch-512);
    }
    __aicore__ inline void publish(U dst,U src,U count,U bytes=256) {
        auto x=fp(src),y=fp(Part);
        __VEC_SCOPE__ {
            U width=64; Mask all=Reg::UpdateMask<float>(width),keep;
            I lane,bound; F z,v;
            Reg::Arange<int32_t>(lane,0); Reg::Duplicate(bound,int(count),all);
            Reg::Compare<int32_t,CMPMODE::LT>(keep,lane,bound,all);
            Reg::Duplicate(z,0.f,all); Reg::LoadAlign(v,x); Reg::Select(v,v,z,keep);
            Reg::StoreAlign(y,v,all);
        }
        vectorDone(); write(gm+dst,Part,bytes);
    }
    // Split FP32 InvScale -> two finite FP16 factors (s1H in {0,1,2048}, s2H <= 65504, exact 0 on r >= count)
    // so 0.0h * (+INF) = NaN is mathematically impossible on padding rows and tiny real rows!
    __aicore__ inline void makeSafeInvScaleH(U invF, U count, U s1HOff, U s2HOff) {
        auto inv = fp(invF);
        auto s1H = reinterpret_cast<Halves>(ptr(s1HOff));
        auto s2H = reinterpret_cast<Halves>(ptr(s2HOff));
        __VEC_SCOPE__ {
            U n = 64; Mask all = Reg::UpdateMask<float>(n), keep, big;
            I lane, bound; F v, z, one, p2048, thr, inv2048, s1, s2;
            HVec h1, h2;
            Reg::Arange<int32_t>(lane, 0);
            Reg::Duplicate(bound, int(count), all);
            Reg::Compare<int32_t, CMPMODE::LT>(keep, lane, bound, all);
            Reg::Duplicate(z, 0.f, all);
            Reg::Duplicate(one, 1.f, all);
            Reg::Duplicate(p2048, 2048.f, all);
            Reg::Duplicate(thr, 32768.f, all);
            Reg::LoadAlign(v, inv);
            Reg::Compare<float, CMPMODE::GT>(big, v, thr, all);
            Reg::Select(s1, p2048, one, big);
            Reg::Muls(inv2048, v, 1.f / 2048.f, all);
            Reg::Select(s2, inv2048, v, big);
            Reg::Mins(s2, s2, 65504.f, all);
            Reg::Select(s1, s1, z, keep);
            Reg::Select(s2, s2, z, keep);
            Reg::Cast<half, float, PackF32ToF16>(h1, s1, all);
            Reg::Cast<half, float, PackF32ToF16>(h2, s2, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(s1H, h1, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(s2H, h2, all);
        }
        vectorDone();
    }
    __aicore__ inline void factors(U m,U dst,bool halfOutput) {
        U cnt = live(m);
        Maxs(f(Maximum),f(Maximum),1.e-6f,64); vectorDone();
        fill(Part,127.f,64); Div(f(Scale),f(Maximum),f(Part),64); vectorDone();
        fill(Part,1.f,64); Div(f(InvScale),f(Part),f(Scale),64); vectorDone();
        makeSafeInvScaleH(InvScale, cnt, InvScaleH, InvHalfScaleH);
        publish(dst+4*m,Scale,cnt);
        if (halfOutput) {
            Muls(f(HalfScale),f(Maximum),0.0625f,64); vectorDone();
            fill(Part,1.f,64); Div(f(InvHalfScale),f(Part),f(HalfScale),64); vectorDone();
            publish(SC16+4*m,HalfScale,cnt);
        }
    }
    __aicore__ inline void rms(U src,U pitch,U count,U dst) {
        fill(dst,0,64);
        for (U k=0;k<2048;k+=128) {
            stripIn(0,src+4*k,pitch,count);
            fastReduce64x128<false>(*this,0,Part);
            Add(f(dst),f(dst),f(Part),64); vectorDone();
        }
        verify(dst,64,0.f);
        Muls(f(dst),f(dst),1.f/2048.f,64); vectorDone();
        Adds(f(dst),f(dst),1.e-6f,64); vectorDone();
        Sqrt(f(dst),f(dst),64); vectorDone(); fill(Part,1.f,64);
        Div(f(dst),f(Part),f(dst),64); vectorDone();
    }
    __aicore__ inline void scaleHalf(U dst,U src,U invFactorsBase) {
        auto x=fp(src),r=fp(invFactorsBase);
        auto hDst=reinterpret_cast<Halves>(ptr(dst));
        __VEC_SCOPE__ {
            U width=64; Mask all=Reg::UpdateMask<float>(width); F v,s; HVec hv;
            #pragma nounroll
            for (U j=0;j<8192;j+=64) {
                Reg::LoadAlign(v,x+j); Reg::LoadAlign<float,Reg::LoadDist::DIST_BRC_B32>(s,r+(j>>7));
                Reg::Mul(v,v,s,all); Reg::Maxs(v,v,-16.f,all); Reg::Mins(v,v,16.f,all);
                Reg::Cast<half,float,PackF32ToF16>(hv,v,all);
                Reg::StoreAlign<half,Reg::StoreDist::DIST_PACK_B32>(hDst+j,hv,all);
            }
        }
        vectorDone();
    }

    // =========================================================================
    // 1. WAVE-7B PITFALL #44 SAFE + ZERO-NaN quantizeNormAll:
    //    - Async H_L1_0/1 [256K x 2] overlaps 128 MiB H read
    //    - Scales rn64 = rn * (1/64) BEFORE storing FP16 HN_L1 [128K] -> handles |H*wt*rn| up to 4.19M (64x65504)
    //      with ZERO FP16 overflow (Pitfall #44 BOS 113,137.1 -> 1,767.8 in FP16!)
    //    - Pass C runs 100% in 128-wide .f16 (2x throughput!) using makeSafeInvScaleH (zero 0*INF NaN, exact 0 padding!)
    //      fusing XN [64K..96K) + a8H = xnH * 7.9375h in ONE 128-wide VF!
    // =========================================================================
    template<U Sub2>
    __aicore__ __attribute__((always_inline)) inline void quantNormBlock8(U m8, U hL1Base) {
        constexpr U W_L1  = 512 * KiB;
        constexpr U HN_L1 = 544 * KiB; // 128 KiB [544K..672K): 4 streams x [8, 2048] FP16 (1/64-scaled, Pitfall #44 safe!)
        constexpr U A8_L1 = 800 * KiB; // 128 KiB [800K..928K): 4 streams x 4 kp x [16 kb, 16 rows, 32 B]
        U rem = valid > m8 ? valid - m8 : 0;
        U cnt8 = rem < 8 ? rem : 8;
        if (cnt8 != 8) {
            fill(0, 0, 8192);
            for (U r = cnt8; r != 8; ++r) push(hL1Base + r * 32768, 0, 32768);
        }
        SetFlag<HardEvent::MTE3_V>(1);
        for (U stream = 0; stream != 4; ++stream) {
            pull(64 * KiB, W_L1 + stream * 8192, 8192);
            pull(0, hL1Base + stream * 8192, 8192, 8, 24576);
            auto x = fp(0), sq = fp(104 * KiB);
            __VEC_SCOPE__ {
                U n = 64; Mask m = Reg::UpdateMask<float>(n); F v, s;
                #pragma nounroll
                for (U r = 0; r < 8; ++r) {
                    Reg::LoadAlign(v, x + r * 2048); Reg::Mul(s, v, v, m);
                    #pragma nounroll
                    for (U c = 64; c < 2048; c += 64) {
                        Reg::LoadAlign(v, x + r * 2048 + c);
                        Reg::Mula(s, v, v, m);
                    }
                    Reg::StoreAlign(sq + r * 64, s, m);
                }
            }
            vectorDone();
            BlockReduceSum<float>(f(108 * KiB), f(104 * KiB), 8, 64, 1, 1, 8); vectorDone();
            fill(108 * KiB + 256, 0, 64);
            BlockReduceSum<float>(f(Inverse), f(108 * KiB), 2, 64, 1, 1, 8); vectorDone();
            // Fused 1-VF verify + rn64 = (1/64) / rms (exact power-of-2 shift prevents FP16 overflow up to 4.19M!)
            {
                auto rn = fp(Inverse), status = fp(Health);
                __VEC_SCOPE__ {
                    U n = 64; Mask m = Reg::UpdateMask<float>(n), keep;
                    I lane, b8; F v, bad, c64, z;
                    Reg::LoadAlign(v, rn); Reg::LoadAlign(bad, status);
                    Reg::Arange<int32_t>(lane, 0); Reg::Duplicate(b8, 8, m);
                    Reg::Compare<int32_t, CMPMODE::LT>(keep, lane, b8, m);
                    Reg::Duplicate(z, 0.f, m); Reg::Select(v, v, z, keep);
                    checked(v, bad, 0.f, 3.40282346e38f, m);
                    Reg::Muls(v, v, 1.f / 2048.f, m);
                    Reg::Adds(v, v, 1.e-6f, m);
                    Reg::Sqrt(v, v, m);
                    Reg::Duplicate(c64, 0.015625f, m);
                    Reg::Div(v, c64, v, m);
                    Reg::StoreAlign(rn, v, m); Reg::StoreAlign(status, bad, m);
                }
                vectorDone();
            }

            WaitFlag<HardEvent::MTE3_V>(1);
            auto w = fp(64 * KiB), rn = fp(Inverse), t = fp(106 * KiB);
            auto hOut = reinterpret_cast<Halves>(ptr(72 * KiB));
            if (stream == 0) {
                __VEC_SCOPE__ {
                    U n = 64; Mask m = Reg::UpdateMask<float>(n); F v, wt, s, a, b; HVec hv;
                    #pragma nounroll
                    for (U r = 0; r < 8; ++r) {
                        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(s, rn + r);
                        U ro = r * 2048;
                        Reg::LoadAlign(v, x + ro); Reg::LoadAlign(wt, w);
                        Reg::Mul(v, v, wt, m); Reg::Mul(v, v, s, m);
                        Reg::Cast<half, float, PackF32ToF16>(hv, v, m);
                        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hOut + ro, hv, m);
                        Reg::Abs(a, v, m);
                        #pragma nounroll
                        for (U c = 64; c < 2048; c += 64) {
                            Reg::LoadAlign(v, x + ro + c); Reg::LoadAlign(wt, w + c);
                            Reg::Mul(v, v, wt, m); Reg::Mul(v, v, s, m);
                            Reg::Cast<half, float, PackF32ToF16>(hv, v, m);
                            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hOut + ro + c, hv, m);
                            Reg::Abs(b, v, m); Reg::Max(a, a, b, m);
                        }
                        Reg::StoreAlign(t + r * 64, a, m);
                    }
                }
            } else {
                __VEC_SCOPE__ {
                    U n = 64; Mask m = Reg::UpdateMask<float>(n); F v, wt, s, a, b; HVec hv;
                    #pragma nounroll
                    for (U r = 0; r < 8; ++r) {
                        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(s, rn + r);
                        Reg::LoadAlign(a, t + r * 64);
                        U ro = r * 2048;
                        #pragma nounroll
                        for (U c = 0; c < 2048; c += 64) {
                            Reg::LoadAlign(v, x + ro + c); Reg::LoadAlign(wt, w + c);
                            Reg::Mul(v, v, wt, m); Reg::Mul(v, v, s, m);
                            Reg::Cast<half, float, PackF32ToF16>(hv, v, m);
                            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hOut + ro + c, hv, m);
                            Reg::Abs(b, v, m); Reg::Max(a, a, b, m);
                        }
                        Reg::StoreAlign(t + r * 64, a, m);
                    }
                }
            }
            vectorDone();
            SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
            copy_ubuf_to_cbuf(cache(HN_L1 + stream * 32768), ptr(72 * KiB), 0, 1, 1024, 0, 0);
            SetFlag<HardEvent::MTE3_V>(1);
        }
        WaitFlag<HardEvent::MTE3_V>(1);
        edge<HardEvent::MTE3_MTE1>();
        // Single deferred BlockReduceMax across all 4 streams (t holds max(|v/64|)!)
        BlockReduceMax<float>(f(108 * KiB), f(106 * KiB), 8, 64, 1, 1, 8); vectorDone();
        fill(108 * KiB + 256, 0, 64);
        BlockReduceMax<float>(f(Maximum), f(108 * KiB), 2, 64, 1, 1, 8); vectorDone();
        // Fused 1-VF Scale + HalfScale + Inv64 (= 64 / HalfScale = 1024 / Maximum_true) + safe 2-factor FP16!
        {
            auto mx = fp(Maximum), sc = fp(Scale), hs = fp(HalfScale), ih = fp(InvHalfScale);
            __VEC_SCOPE__ {
                U n = 64; Mask all = Reg::UpdateMask<float>(n), keep;
                I lane, bound; F v, z, c64, c127, s, h, iv;
                Reg::Arange<int32_t>(lane, 0); Reg::Duplicate(bound, int(cnt8), all);
                Reg::Compare<int32_t, CMPMODE::LT>(keep, lane, bound, all);
                Reg::Duplicate(z, 0.f, all); Reg::Duplicate(c64, 64.f, all); Reg::Duplicate(c127, 127.f, all);
                Reg::LoadAlign(v, mx); Reg::Muls(v, v, 64.f, all); Reg::Maxs(v, v, 1.e-6f, all);
                Reg::Div(s, v, c127, all);  Reg::Select(s, s, z, keep); Reg::StoreAlign(sc, s, all);
                Reg::Muls(h, v, 0.0625f, all);
                Reg::Div(iv, c64, h, all);  Reg::Select(iv, iv, z, keep); Reg::StoreAlign(ih, iv, all);
                Reg::Select(h, h, z, keep); Reg::StoreAlign(hs, h, all);
            }
            vectorDone();
        }
        makeSafeInvScaleH(InvHalfScale, cnt8, InvScaleH, InvHalfScaleH);
        write(gm + Meta + 4 * m8, Scale, 32);
        write(gm + SC16 + 4 * m8, HalfScale, 32);

        // Pass C: 100% 128-WIDE .f16! Pull 32 KiB HN_L1 -> 1 fused 128-wide VF writes XN [64K..96K) + a8H [0..32K)
        //         -> async XN GM write || Cast -> VGATHER2 -> async A8_L1 write!
        half loH = static_cast<half>(-16.0f), hiH = static_cast<half>(16.0f), qScaleH = static_cast<half>(7.9375f);
        SetFlag<HardEvent::MTE3_V>(2); SetFlag<HardEvent::MTE3_V>(3);
        for (U stream = 0; stream != 4; ++stream) {
            pull(0, HN_L1 + stream * 32768, 32768);
            WaitFlag<HardEvent::MTE3_V>(2);
            {
                auto xH  = reinterpret_cast<Halves>(ptr(0));
                auto xnH = reinterpret_cast<Halves>(ptr(64 * KiB));
                auto s1H = reinterpret_cast<Halves>(ptr(InvScaleH));
                auto s2H = reinterpret_cast<Halves>(ptr(InvHalfScaleH));
                __VEC_SCOPE__ {
                    U n = 128; Mask m = Reg::UpdateMask<half>(n); HVec v;
                    #pragma nounroll
                    for (U r = 0; r < 8; ++r) {
                        half s1 = s1H[r], s2 = s2H[r];
                        U ro = r * 2048;
                        #pragma nounroll
                        for (U c = 0; c < 2048; c += 128) {
                            Reg::LoadAlign(v, xH + ro + c);
                            Reg::Muls(v, v, s1, m);
                            Reg::Muls(v, v, s2, m);
                            Reg::Maxs(v, v, loH, m); Reg::Mins(v, v, hiH, m);
                            Reg::StoreAlign(xnH + ro + c, v, m);
                            Reg::Muls(v, v, qScaleH, m);
                            Reg::StoreAlign(xH + ro + c, v, m);
                        }
                    }
                }
                vectorDone();
            }
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
            copy_ubuf_to_gm(gm + XN + (stream * 4096 + m8) * 4096, ptr(64 * KiB), 0, 1, 1024, 0, 0);
            SetFlag<HardEvent::MTE3_V>(2);

            Cast(ub.ReinterpretCast<int8_t>()[32 * KiB], h(0), RoundMode::CAST_RINT, 16384); vectorDone();
            WaitFlag<HardEvent::MTE3_V>(3);
            {
                auto input  = reinterpret_cast<__ubuf__ U*>(ptr(32 * KiB));
                auto packed = reinterpret_cast<__ubuf__ U*>(ptr(96 * KiB));
                __VEC_SCOPE__ {
                    U n = 64; Mask all = Reg::UpdateMask<U>(n);
                    I lane, r, w, mask7, idx; Index bytes;
                    Reg::Arange<int32_t>(lane, 0);
                    Reg::ShiftRights(r, lane, int16_t(3), all);
                    Reg::Muls(r, r, 512, all);
                    Reg::Duplicate(mask7, 7, all);
                    Reg::And(w, lane, mask7, all);
                    Reg::Add(idx, r, w, all);
                    #pragma nounroll
                    for (U kp = 0; kp < 4; ++kp) {
                        #pragma nounroll
                        for (U kb = 0; kb < 16; ++kb) {
                            Reg::Gather(bytes, input + kp * 128 + kb * 8, (Index&)idx, all);
                            Reg::StoreAlign(packed + (kp * 16 + kb) * 64, bytes, all);
                        }
                    }
                }
                vectorDone();
            }
            SetFlag<HardEvent::V_MTE3>(3); WaitFlag<HardEvent::V_MTE3>(3);
            for (U kp = 0; kp != 4; ++kp)
                copy_ubuf_to_cbuf(cache(A8_L1 + (stream * 4 + kp) * 8192 + Sub2 * 256),
                                  ptr(96 * KiB + kp * 4096), 0, 16, 8, 0, 8);
            SetFlag<HardEvent::MTE3_V>(3);
        }
        WaitFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(3);
        if constexpr (Sub2 == 1) {
            U m16 = m8 - 8;
            edge<HardEvent::MTE3_MTE1>();
            SetFlag<HardEvent::MTE3_V>(2); SetFlag<HardEvent::MTE3_V>(3);
            for (U sp = 0; sp != 4; sp += 2) {
                WaitFlag<HardEvent::MTE3_V>(2);
                pull(0, A8_L1 + (sp * 4) * 8192, 32768);
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
                for (U kp = 0; kp != 4; ++kp)
                    copy_ubuf_to_gm(gm + nz(A8, m16, sp * 2048 + kp * 512), ptr(kp * 8192), 0, 16, 16, 0, 112);
                SetFlag<HardEvent::MTE3_V>(2);

                WaitFlag<HardEvent::MTE3_V>(3);
                pull(32 * KiB, A8_L1 + ((sp + 1) * 4) * 8192, 32768);
                SetFlag<HardEvent::V_MTE3>(3); WaitFlag<HardEvent::V_MTE3>(3);
                for (U kp = 0; kp != 4; ++kp)
                    copy_ubuf_to_gm(gm + nz(A8, m16, (sp + 1) * 2048 + kp * 512), ptr(32 * KiB + kp * 8192), 0, 16, 16, 0, 112);
                SetFlag<HardEvent::MTE3_V>(3);
            }
            WaitFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(3);
        }
        // Only padded blocks write back to the H slot being recycled by
        // MTE2. XN/A8 and scales are not consumed until quantizeNormAll exits.
        if (cnt8 != 8) edge<HardEvent::MTE3_MTE2>();
    }

    __aicore__ __attribute__((noinline)) void quantizeNormAll() {
        constexpr U H_L1_0 = 0;          // 256 KiB [0..256K)
        constexpr U H_L1_1 = 256 * KiB;  // 256 KiB [256K..512K)
        constexpr U W_L1   = 512 * KiB;  //  32 KiB [512K..544K)
        static_assert(W_L1 + 416 * KiB <= 1008 * KiB);
        ingress(W_L1, trunk + norm, 32768);

        edge<HardEvent::MTE1_MTE2>();
        copy_gm_to_cbuf(cache(H_L1_0), gm + 0, 0, 8, 1024, 0, 0, PAD_NONE);
        SetFlag<HardEvent::MTE2_MTE1>(5);

        for (U m64 = 0; m64 != padded; m64 += 64) {
            for (U h16 = 0; h16 != 4; ++h16) {
                U mBase = m64 + h16 * 16;
                U m0 = mBase, m1 = mBase + 8;
                U m2 = mBase + 16;

                WaitFlag<HardEvent::MTE2_MTE1>(5);
                copy_gm_to_cbuf(cache(H_L1_1), gm + m1 * 32768, 0, 8, 1024, 0, 0, PAD_NONE);
                SetFlag<HardEvent::MTE2_MTE1>(6);
                quantNormBlock8<0>(m0, H_L1_0);
                SetFlag<HardEvent::MTE1_MTE2>(5); WaitFlag<HardEvent::MTE1_MTE2>(5);

                WaitFlag<HardEvent::MTE2_MTE1>(6);
                if (m2 < padded) copy_gm_to_cbuf(cache(H_L1_0), gm + m2 * 32768, 0, 8, 1024, 0, 0, PAD_NONE);
                SetFlag<HardEvent::MTE2_MTE1>(5);
                quantNormBlock8<1>(m1, H_L1_1);
                SetFlag<HardEvent::MTE1_MTE2>(6); WaitFlag<HardEvent::MTE1_MTE2>(6);
            }
        }
        WaitFlag<HardEvent::MTE2_MTE1>(5);
        edge<HardEvent::MTE3_MTE2>();
    }

    __aicore__ __attribute__((noinline)) void quantize2K_L1(U m,U src,U codes,U sc) {
        U count = live(m);
        if (count) ingress(0, gm + src, count * 8192);
        if (count != 64) {
            fill(0, 0, 2048);
            for (U r = count; r != 64; ++r) push(r * 8192, 0, 8192);
        }
        for (U grp = 0; grp != 8; ++grp) {
            U r8 = grp * 8;
            pull(0, r8 * 8192, 32768, 2, 0);
            auto x = fp(0), t = fp(64 * KiB) + r8 * 64;
            __VEC_SCOPE__ {
                U n = 64; Mask mk = Reg::UpdateMask<float>(n); F a, b;
                #pragma nounroll
                for (U r = 0; r < 8; ++r) {
                    Reg::LoadAlign(a, x + r * 2048); Reg::Abs(a, a, mk);
                    #pragma nounroll
                    for (U c = 64; c < 2048; c += 64) {
                        Reg::LoadAlign(b, x + r * 2048 + c); Reg::Abs(b, b, mk);
                        Reg::Max(a, a, b, mk);
                    }
                    Reg::StoreAlign(t + r * 64, a, mk);
                }
            }
            vectorDone();
        }
        BlockReduceMax<float>(f(80 * KiB), f(64 * KiB), 64, 64, 1, 1, 8); vectorDone();
        BlockReduceMax<float>(f(Maximum), f(80 * KiB), 8, 64, 1, 1, 8); vectorDone();
        factors(m, sc, false);
        SetFlag<HardEvent::MTE3_V>(0); SetFlag<HardEvent::MTE3_V>(1);
        for (U k = 0; k != 2048; k += 512) {
            pull(0, k * 4, 1024, 64, 7168);
            WaitFlag<HardEvent::MTE3_V>(0);
            fastPack256_F32_InPlace<64 * KiB>(*this, InvScale);
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
            copy_ubuf_to_gm(gm + nz(codes, m, k), ptr(64 * KiB), 0, 8, 64, 0, 64);
            SetFlag<HardEvent::MTE3_V>(0);

            pull(0, (k + 256) * 4, 1024, 64, 7168);
            WaitFlag<HardEvent::MTE3_V>(1);
            fastPack256_F32_InPlace<80 * KiB>(*this, InvScale);
            SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
            copy_ubuf_to_gm(gm + nz(codes, m, k + 256), ptr(80 * KiB), 0, 8, 64, 0, 64);
            SetFlag<HardEvent::MTE3_V>(1);
        }
        WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1);
        edge<HardEvent::MTE3_MTE2>();
    }
    __aicore__ __attribute__((always_inline)) inline void checkScale(U m,U dst,U count) {
        U liveN=m>=valid ? 0 : (valid-m<count ? valid-m : count);
        auto src=fp(dst),status=fp(Health);
        __VEC_SCOPE__ {
            U width=64; Mask all=Reg::UpdateMask<float>(width),keep;
            F x,bad,z,one; I lane,bound;
            Reg::LoadAlign(x,src); Reg::LoadAlign(bad,status);
            Reg::Arange<int32_t>(lane,0); Reg::Duplicate(bound,int(liveN),all);
            Reg::Compare<int32_t,CMPMODE::LT>(keep,lane,bound,all);
            Reg::Duplicate(z,0.f,all); Reg::Duplicate(one,1.f,all);
            Reg::Select(x,x,one,keep); checked(x,bad,1.e-9f,3.40282346e38f,all);
            Reg::Select(x,x,z,keep); Reg::StoreAlign(src,x,all); Reg::StoreAlign(status,bad,all);
        }
        vectorDone();
    }
    __aicore__ inline void readScale(U m,U base,U dst,U count=64) {
        read(dst,gm+base+m*4,count==32 ? 128 : 256);
        checkScale(m,dst,count);
    }
    __aicore__ inline void checkedScaleBatch(U gmOff,U off) {
        read(off,gm+gmOff,4096u*4);
        auto src=fp(off), status=fp(Health);
        __VEC_SCOPE__ {
            U width=64; Mask all=Reg::UpdateMask<float>(width);
            F x, bad;
            Reg::LoadAlign(bad,status);
            #pragma nounroll
            for (U k=0;k<4096;k+=64) {
                Reg::LoadAlign(x,src+k);
                checked(x,bad,1.e-9f,3.40282346e38f,all);
                Reg::StoreAlign(src+k,x,all);
            }
            Reg::StoreAlign(status,bad,all);
        }
        vectorDone();
    }
    __aicore__ inline void activation(U data,U elements,float factor) {
        auto x=fp(data);
        __VEC_SCOPE__ {
            U width=64; Mask all=Reg::UpdateMask<float>(width); F v,s;
            #pragma nounroll
            for (U j=0;j<elements;j+=64) {
                Reg::LoadAlign(v,x+j); Reg::Muls(v,v,factor,all); sigmoid(s,v,all);
                Reg::Mul(v,v,s,all); Reg::StoreAlign(x+j,v,all);
            }
        }
        vectorDone();
    }

    // =========================================================================
    // 2A. WAVE-4B: 4-ROW REGISTER-STATIONARY w0..w3 + DIRECT GM->UB ASYNC PING-PONG injectGateF16
    //     - Flips k-outer across 4 rows -> loads w0..w3 ONCE per 4 rows (33% fewer VALU insts!)
    // =========================================================================
    __aicore__ __attribute__((always_inline)) inline void injBlock8FromUb(U xUbOff, U r8) {
        auto xH   = reinterpret_cast<Halves>(ptr(xUbOff));
        auto wH   = reinterpret_cast<Halves>(ptr(64 * KiB));
        auto outH = reinterpret_cast<Halves>(ptr(80 * KiB));
        __VEC_SCOPE__ {
            U n = 128; Mask m = Reg::UpdateMask<half>(n);
            HVec xv, w0, w1, w2, w3;
            HVec a00, a01, a02, a03, a10, a11, a12, a13;
            HVec a20, a21, a22, a23, a30, a31, a32, a33;
            #pragma nounroll
            for (U rb = 0; rb < 8; rb += 4) {
                U x0 = rb * 2048, x1 = (rb + 1) * 2048, x2 = (rb + 2) * 2048, x3 = (rb + 3) * 2048;
                Reg::LoadAlign(w0, wH + 0);    Reg::LoadAlign(w1, wH + 2048);
                Reg::LoadAlign(w2, wH + 4096); Reg::LoadAlign(w3, wH + 6144);
                Reg::LoadAlign(xv, xH + x0); Reg::Mul(a00, xv, w0, m); Reg::Mul(a01, xv, w1, m); Reg::Mul(a02, xv, w2, m); Reg::Mul(a03, xv, w3, m);
                Reg::LoadAlign(xv, xH + x1); Reg::Mul(a10, xv, w0, m); Reg::Mul(a11, xv, w1, m); Reg::Mul(a12, xv, w2, m); Reg::Mul(a13, xv, w3, m);
                Reg::LoadAlign(xv, xH + x2); Reg::Mul(a20, xv, w0, m); Reg::Mul(a21, xv, w1, m); Reg::Mul(a22, xv, w2, m); Reg::Mul(a23, xv, w3, m);
                Reg::LoadAlign(xv, xH + x3); Reg::Mul(a30, xv, w0, m); Reg::Mul(a31, xv, w1, m); Reg::Mul(a32, xv, w2, m); Reg::Mul(a33, xv, w3, m);
                #pragma nounroll
                for (U k = 128; k < 2048; k += 128) {
                    Reg::LoadAlign(w0, wH + 0 + k);    Reg::LoadAlign(w1, wH + 2048 + k);
                    Reg::LoadAlign(w2, wH + 4096 + k); Reg::LoadAlign(w3, wH + 6144 + k);
                    Reg::LoadAlign(xv, xH + x0 + k); Reg::Mula(a00, xv, w0, m); Reg::Mula(a01, xv, w1, m); Reg::Mula(a02, xv, w2, m); Reg::Mula(a03, xv, w3, m);
                    Reg::LoadAlign(xv, xH + x1 + k); Reg::Mula(a10, xv, w0, m); Reg::Mula(a11, xv, w1, m); Reg::Mula(a12, xv, w2, m); Reg::Mula(a13, xv, w3, m);
                    Reg::LoadAlign(xv, xH + x2 + k); Reg::Mula(a20, xv, w0, m); Reg::Mula(a21, xv, w1, m); Reg::Mula(a22, xv, w2, m); Reg::Mula(a23, xv, w3, m);
                    Reg::LoadAlign(xv, xH + x3 + k); Reg::Mula(a30, xv, w0, m); Reg::Mula(a31, xv, w1, m); Reg::Mula(a32, xv, w2, m); Reg::Mula(a33, xv, w3, m);
                }
                Reg::StoreAlign(outH + ((rb + 0) * 4 + 0) * 128, a00, m); Reg::StoreAlign(outH + ((rb + 0) * 4 + 1) * 128, a01, m);
                Reg::StoreAlign(outH + ((rb + 0) * 4 + 2) * 128, a02, m); Reg::StoreAlign(outH + ((rb + 0) * 4 + 3) * 128, a03, m);
                Reg::StoreAlign(outH + ((rb + 1) * 4 + 0) * 128, a10, m); Reg::StoreAlign(outH + ((rb + 1) * 4 + 1) * 128, a11, m);
                Reg::StoreAlign(outH + ((rb + 1) * 4 + 2) * 128, a12, m); Reg::StoreAlign(outH + ((rb + 1) * 4 + 3) * 128, a13, m);
                Reg::StoreAlign(outH + ((rb + 2) * 4 + 0) * 128, a20, m); Reg::StoreAlign(outH + ((rb + 2) * 4 + 1) * 128, a21, m);
                Reg::StoreAlign(outH + ((rb + 2) * 4 + 2) * 128, a22, m); Reg::StoreAlign(outH + ((rb + 2) * 4 + 3) * 128, a23, m);
                Reg::StoreAlign(outH + ((rb + 3) * 4 + 0) * 128, a30, m); Reg::StoreAlign(outH + ((rb + 3) * 4 + 1) * 128, a31, m);
                Reg::StoreAlign(outH + ((rb + 3) * 4 + 2) * 128, a32, m); Reg::StoreAlign(outH + ((rb + 3) * 4 + 3) * 128, a33, m);
            }
        }
        vectorDone();
        // Store 256 reduced halves (512 B) per r8 into [88K..92K); Cast + final BlockReduceSum runs ONCE per m64!
        BlockReduceSum<half>(h(88 * KiB + r8 * 512), h(80 * KiB), 32, 128, 1, 1, 8); vectorDone();
    }

    __aicore__ __attribute__((noinline)) void injectGateF16() {
        constexpr U INJ_L1  = 0;          // 64 KiB [0..64K)
        static_assert(INJ_L1 + 64 * KiB <= 1008 * KiB);
        GM_ADDR wInjBank = trunk + down + 16 * W8;

        for (U s = 0; s != 4; ++s) {
            for (U o = 0; o != 4; ++o)
                read(64 * KiB + o * 4 * KiB, wInjBank + (o * 8192 + s * 2048) * 2, 4096);

            GM_ADDR xnStream = gm + XN + s * 4096 * 4096;
            U nBlocks = padded / 8; // padded is multiple of 128 -> nBlocks is multiple of 16!
            edge<HardEvent::V_MTE2>();
            copy_gm_to_ubuf(ptr(0), xnStream, 0, 1, 1024, 0, 0);
            SetFlag<HardEvent::MTE2_V>(0);

            for (U m64 = 0; m64 != padded; m64 += 64) {
                U bBase = m64 / 8;
                U offset = m64 & 511u;
                U base = m64 - offset;
                U span = padded - base < 512u ? (padded - base) : 512u;
                U slot = 108 * KiB + offset * 16;
                if (s != 0 && offset == 0) pull(108 * KiB, INJ_L1 + base * 16, span * 16);
                for (U r8 = 0; r8 != 8; r8 += 2) {
                    U b1 = bBase + r8 + 1;
                    U bNext = b1 + 1;
                    copy_gm_to_ubuf(ptr(32 * KiB), xnStream + b1 * 32768, 0, 1, 1024, 0, 0);
                    SetFlag<HardEvent::MTE2_V>(1);

                    WaitFlag<HardEvent::MTE2_V>(0);
                    injBlock8FromUb(0, r8);
                    SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                    if (bNext < nBlocks) copy_gm_to_ubuf(ptr(0), xnStream + bNext * 32768, 0, 1, 1024, 0, 0);
                    SetFlag<HardEvent::MTE2_V>(0);

                    WaitFlag<HardEvent::MTE2_V>(1);
                    injBlock8FromUb(32 * KiB, r8 + 1);
                    SetFlag<HardEvent::V_MTE2>(1); WaitFlag<HardEvent::V_MTE2>(1);
                }
                // Batched 1-shot Cast(2048) + BlockReduceSum<float>(32, 64) for all 64 rows!
                Cast(f(96 * KiB), h(88 * KiB), RoundMode::CAST_NONE, 2048); vectorDone();
                BlockReduceSum<float>(f(s == 0 ? slot : 106 * KiB), f(96 * KiB), 32, 64, 1, 1, 8); vectorDone();
                if (s != 0) {
                    Add(f(slot), f(106 * KiB), f(slot), 256); vectorDone();
                }
                if (offset + 64 == span) push(INJ_L1 + base * 16, 108 * KiB, span * 16);
            }
            WaitFlag<HardEvent::MTE2_V>(0);
        }

        if (valid == 4096u) checkedScaleBatch(SC16, 64 * KiB);
        for (U m = 0; m != padded; m += 64) {
            U count = live(m);
            if (valid != 4096u) readScale(m, SC16, 96 * KiB, 64);
            if (count) {
                if ((m & 511u) == 0) pull(0, INJ_L1 + m * 16, (padded - m < 512u ? (padded - m) : 512u) * 16);
                auto x = fp((m & 511u) * 16), rx = fp(valid == 4096u ? 64 * KiB + m * 4 : 96 * KiB), y = fp(48 * KiB);
                __VEC_SCOPE__ {
                    U n = 64; Mask all = Reg::UpdateMask<float>(n), keep;
                    I lane, row, bound; F v, s, g, z;
                    Reg::Arange<int32_t>(lane, 0);
                    Reg::ShiftRights(row, lane, int16_t(2), all);
                    Reg::Duplicate(z, 0.f, all);
                    Reg::Duplicate(bound, int(count) * 4, all);
                    #pragma nounroll
                    for (U j = 0; j < 256; j += 64) {
                        Reg::LoadAlign(v, x + j);
                        Reg::Gather(s, rx + (j >> 2), (Index&)row, all);
                        Reg::Mul(v, v, s, all);
                        Reg::Muls(v, v, 0.25f, all);
                        sigmoid(g, v, all);
                        Reg::Muls(g, g, 2.f, all);
                        Reg::Compare<int32_t, CMPMODE::LT>(keep, lane, bound, all);
                        Reg::Adds(lane, lane, 64, all);
                        Reg::Select(g, g, z, keep);
                        Reg::StoreAlign(y + j, g, all);
                    }
                }
                vectorDone(); verify(48 * KiB, 256);
                write(gm + Inj + m * 16, 48 * KiB, 1024);
            } else {
                fill(48 * KiB, 0, 256);
                write(gm + Inj + m * 16, 48 * KiB, 1024);
            }
        }
    }
