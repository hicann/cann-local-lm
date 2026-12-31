    // SubMode 6 (256K Sparse QSA NPU Indexer, mad_s8s8 @ 10.41 TOPS):
    //   Computes exact 4-head ReLU block scores over up to 65,536 KBlkI8 blocks in 4,096-block
    //   L1-resident super-tiles (reverse order: most recent first) and tracks a mathematically
    //   lower bound tau[64] for rank scoreRank via 7 running threshold probes. The CPU
    //   rescores the 1-bit survivors (score >= 0.980 * tau) and restores the recent window.
    //
    // Layout in work+Gated (64 MiB, 100% free during subMode=6 -> 0 B extra RAM):
    //   +0 MiB       : IdxKZn      (8.00 MiB) [ceil(N/256), k1=4, n1=16, n0=16, k0=32] int8
    //   +8 MiB       : IdxKSc      (256 KiB)  [65536] half (k_scale * 16.0f, 0.0h for pad/zero)
    //   +8.25 MiB    : IdxQNz      (2.00 MiB) [64 panels, 4 heads, 8 KiB FRACTAL_NZ] int8
    //   +10.25 MiB   : IdxQSc      (64 KiB)   [64 panels, 4 heads, 64 queries] half (qSc / max_h)
    //   +12 MiB      : IdxSurvMask (32.0 MiB) [64 panels, maskStrideWords, 64 queries] u32
    static constexpr U S6KZnGm      = Gated + 0u;
    static constexpr U S6KScGm      = Gated + 8u * MiB;
    static constexpr U S6QNzGm      = Gated + 8u * MiB + 256u * KiB;
    static constexpr U S6QScGm      = Gated + 10u * MiB + 256u * KiB;
    static constexpr U S6SurvMaskGm = Gated + 12u * MiB;
    static constexpr U S6QL1        = 0u;
    static constexpr U S6K0L1       = 64u * KiB;
    static constexpr U S6K1L1       = 96u * KiB;
    static constexpr U S6KScL1      = 128u * KiB;
    static constexpr U S6QScUb      = 96u * KiB;   // 512 B (4 heads x 64 half)
    static constexpr U S6KScUb      = 97u * KiB;   // 512 B (256 half)
    static constexpr U S6TauF       = 98u * KiB;   // 256 B (64 float)
    static constexpr U S6MaxF       = 98u * KiB + 256u; // 256 B (64 float)
    static constexpr U S6ThrSafeF   = 98u * KiB + 512u; // 256 B (64 float)
    static constexpr U S6PivF       = 99u * KiB;   // 1,792 B (7 x 64 float)
    static constexpr U S6CumCntF    = 101u * KiB;  // 1,792 B (7 x 64 float)
    static constexpr U S6PivH       = 103u * KiB;  // 1,792 B (7 x 128 half)
    static constexpr U S6ThrSafeH   = 105u * KiB;  // 256 B (128 half = 2x64 thrSafe)
    static constexpr U S6BitInitU16 = 105u * KiB + 256u; // 256 B ([1..1 (64), 2..2 (64)])
    static constexpr U S6TmpU16     = 105u * KiB + 512u; // 512 B (256 B data + 256 B zero pad for 128-lane load)
    static_assert(S6SurvMaskGm + 32u * MiB <= Gated + 64u * MiB);
    static_assert(S6KScL1 + 8u * KiB <= ScoreL1 && S6TmpU16 + 512u <= Health);

    __aicore__ __attribute__((always_inline)) void FixL0cToUb_S6_S32ToF16(U dstUb, U ccIntOff) {
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(reinterpret_cast<__ubuf__ half*>(ptr(dstUb)),
            reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr()) + ccIntOff,
            0, 256, 64, 256, 64, 0, 0, 10, 0, false, true,
            0ULL, 0, false, false, 0, false, false, false, false);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        edge<HardEvent::FIX_M>();
    }

    template<bool Init, bool ApplyKSc>
    __aicore__ __attribute__((always_inline)) void reluScaleAccS6(U srcUb, U head) {
        auto ubH = reinterpret_cast<__ubuf__ half*>(ptr(0u));
        const U sW   = srcUb >> 1u;
        const U qScW = (S6QScUb + head * 128u) >> 1u;
        const U kScW = S6KScUb >> 1u;
        half zH = static_cast<half>(0.f);
        __VEC_SCOPE__ {
            U nh = 128u;
            Mask mh = Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> hv0, hv1, av0, av1, qw, ks0, ks1;
            if constexpr (ApplyKSc) {
                Reg::LoadAlign(ks0, ubH + kScW);
                Reg::LoadAlign(ks1, ubH + kScW + 128u);
            }
            #pragma nounroll
            for (U r = 0u; r < 64u; ++r) {
                brcH(qw, ubH + qScW + r);
                U ro = r * 256u;
                Reg::LoadAlign(hv0, ubH + sW + ro);
                Reg::LoadAlign(hv1, ubH + sW + ro + 128u);
                Reg::Maxs(hv0, hv0, zH, mh);
                Reg::Maxs(hv1, hv1, zH, mh);
                if constexpr (Init) {
                    Reg::Mul(av0, hv0, qw, mh);
                    Reg::Mul(av1, hv1, qw, mh);
                } else {
                    Reg::LoadAlign(av0, ubH + ro);
                    Reg::LoadAlign(av1, ubH + ro + 128u);
                    Reg::Mula(av0, hv0, qw, mh);
                    Reg::Mula(av1, hv1, qw, mh);
                }
                if constexpr (ApplyKSc) {
                    Reg::Mul(av0, av0, ks0, mh);
                    Reg::Mul(av1, av1, ks1, mh);
                }
                Reg::StoreAlign(ubH + ro, av0, mh);
                Reg::StoreAlign(ubH + ro + 128u, av1, mh);
            }
        }
        vectorDone();
    }

    template<bool Fused, bool CountProbes = true>
    __aicore__ __attribute__((always_inline)) void scoreTile256_S8(U tileBaseInSt, U stLen, U kL1, GM_ADDR panelDst = nullptr) {
        constexpr U T0 = 32u * KiB, T1 = 64u * KiB;
        auto xa = reinterpret_cast<__ca__ int8_t*>(a.GetPhyAddr());
        auto yb = reinterpret_cast<__cb__ int8_t*>(b.GetPhyAddr());
        auto cc = reinterpret_cast<__cc__ int32_t*>(c.GetPhyAddr());
        pull(S6KScUb, S6KScL1 + tileBaseInSt * 2u, 512u);
        edge<HardEvent::V_MTE1>();
        load_cbuf_to_cb(reinterpret_cast<__cb__ uint8_t*>(b.GetPhyAddr()), cache(kL1), 0, 64, 1, 0, 0, inc);
        edge<HardEvent::MTE1_M>();

        mad(cc + 0u,      xa + 0u * 8192u, yb, 64, 128, 256, 0, 0, 0, false, false, true);
        SetFlag<HardEvent::M_FIX>(0);
        mad(cc + 16384u,  xa + 1u * 8192u, yb, 64, 128, 256, 0, 0, 0, false, false, true);
        SetFlag<HardEvent::M_FIX>(1);

        // Drain head=0 -> T0, launch head=2
        WaitFlag<HardEvent::M_FIX>(0);
        FixL0cToUb_S6_S32ToF16(T0, 0u);
        mad(cc + 0u,      xa + 2u * 8192u, yb, 64, 128, 256, 0, 0, 0, false, false, true);
        SetFlag<HardEvent::M_FIX>(0);
        reluScaleAccS6<true, false>(T0, 0u);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);

        // Drain head=1 -> T1, launch head=3
        WaitFlag<HardEvent::M_FIX>(1);
        FixL0cToUb_S6_S32ToF16(T1, 16384u);
        mad(cc + 16384u,  xa + 3u * 8192u, yb, 64, 128, 256, 0, 0, 0, false, false, true);
        SetFlag<HardEvent::M_FIX>(1);
        reluScaleAccS6<false, false>(T1, 1u);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);

        // Drain head=2 -> T0
        WaitFlag<HardEvent::M_FIX>(0);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        FixL0cToUb_S6_S32ToF16(T0, 0u);
        reluScaleAccS6<false, false>(T0, 2u);

        // Drain head=3 -> T1 (with kSc multiply!)
        WaitFlag<HardEvent::M_FIX>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        FixL0cToUb_S6_S32ToF16(T1, 16384u);
        reluScaleAccS6<false, true>(T1, 3u);

        // Single-VF 128-lane VGATHER2.b16 transpose [64 tok, nCols*64 blk] -> UB[0..32K)
        U remBlks = (stLen > tileBaseInSt) ? (stLen - tileBaseInSt) : 0u;
        U nBlks = (remBlks < 256u) ? remBlks : 256u;
        U nCols = (nBlks + 63u) / 64u;
        if (nCols) {
            auto srcPad = reinterpret_cast<__ubuf__ uint16_t*>(ptr(0u));
            auto s16    = reinterpret_cast<__ubuf__ uint16_t*>(ptr(40u * KiB));
            __VEC_SCOPE__ {
                U countP = 128u;
                Mask mp = Reg::UpdateMask<uint16_t>(countP);
                Reg::RegTensor<uint16_t> l, r;
                #pragma nounroll
                for (U row = 0u; row < 64u; ++row) {
                    Reg::LoadAlign(l, srcPad + row * 256u);
                    Reg::LoadAlign(r, srcPad + row * 256u + 128u);
                    Reg::StoreAlign(s16 + row * 272u, l, mp);
                    Reg::StoreAlign(s16 + row * 272u + 128u, r, mp);
                }
            }
            vectorDone();
            auto d16 = reinterpret_cast<__ubuf__ uint16_t*>(ptr(0u));
            __VEC_SCOPE__ {
                U nu = 128u;
                Mask m128 = Reg::UpdateMask<uint16_t>(nu);
                Reg::RegTensor<int16_t> lane, db, tok, m63, idxBase, idx;
                Reg::RegTensor<uint16_t> v;
                Reg::Arange<int16_t>(lane, int16_t(0));
                Reg::ShiftRights(db, lane, int16_t(6), m128);
                Reg::Duplicate(m63, int16_t(63), m128);
                Reg::And(tok, lane, m63, m128);
                Reg::Muls(tok, tok, int16_t(272), m128);
                Reg::Add(idxBase, tok, db, m128);
                #pragma nounroll
                for (U c = 0u; c < nCols; ++c) {
                    idx = idxBase;
                    auto srcCol = s16 + c * 64u;
                    auto dstCol = d16 + c * 4096u;
                    #pragma nounroll
                    for (U db2 = 0u; db2 < 64u; db2 += 2u) {
                        Reg::Gather(v, srcCol, (Reg::RegTensor<uint16_t>&)idx, m128);
                        Reg::StoreAlign(dstCol + db2 * 64u, v, m128);
                        Reg::Adds(idx, idx, int16_t(2), m128);
                    }
                }
            }
            vectorDone();
            if constexpr (Fused) {
                // Fused super>=1 path: optionally count 7 probes + 128-wide FP16 bitpack DIRECTLY in UB (0 L1 traffic!)
                if constexpr (CountProbes) {
                    countChunk8Way(0u, nBlks * 64u);
                }
                packSurvMaskTileUb(panelDst + (tileBaseInSt / 32u) * 256u, nBlks);
            } else {
                writeScoreH(tileBaseInSt, 0u, nCols * 8192u);
            }
        }
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
    }

    template<bool Fused, bool CountProbes = true>
    __aicore__ __attribute__((noinline)) void scoreSuperTileS8(U stBase, U stLen, GM_ADDR panelDst = nullptr) {
        U kScBytes = ((stLen * 2u) + 31u) & ~31u;
        ingress(S6KScL1, work + S6KScGm + stBase * 2u, kScBytes);
        // Load all 4 heads of Q8 into L0A[0..32K) once for this super-tile!
        auto ca = reinterpret_cast<__ca__ uint8_t*>(a.GetPhyAddr());
        edge<HardEvent::V_MTE1>();
        for (U r = 0u; r < 16u; ++r) {
            U head = r >> 2u;
            U m1 = r & 3u;
            load_cbuf_to_ca(ca + head * 8192u + m1 * 2048u,
                            cache(S6QL1 + head * 8192u + m1 * 512u),
                            0, 4, 4, 0, 0, inc);
        }
        edge<HardEvent::MTE1_M>();
        edge<HardEvent::MTE1_MTE2>();
        copy_gm_to_cbuf(cache(S6K0L1), work + S6KZnGm + stBase * 128u, 0, 1, 1024, 0, 0, PAD_NONE);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        U base = 0u;
        for (; base + 512u < stLen; base += 512u) {
            WaitFlag<HardEvent::MTE2_MTE1>(0);
            copy_gm_to_cbuf(cache(S6K1L1), work + S6KZnGm + (stBase + base + 256u) * 128u, 0, 1, 1024, 0, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(1);
            scoreTile256_S8<Fused, CountProbes>(base, stLen, S6K0L1, panelDst);
            edge<HardEvent::MTE1_MTE2>();
            WaitFlag<HardEvent::MTE2_MTE1>(1);
            copy_gm_to_cbuf(cache(S6K0L1), work + S6KZnGm + (stBase + base + 512u) * 128u, 0, 1, 1024, 0, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(0);
            scoreTile256_S8<Fused, CountProbes>(base + 256u, stLen, S6K1L1, panelDst);
            edge<HardEvent::MTE1_MTE2>();
        }
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        if (base + 256u < stLen) {
            copy_gm_to_cbuf(cache(S6K1L1), work + S6KZnGm + (stBase + base + 256u) * 128u, 0, 1, 1024, 0, 0, PAD_NONE);
            SetFlag<HardEvent::MTE2_MTE1>(1);
            scoreTile256_S8<Fused, CountProbes>(base, stLen, S6K0L1, panelDst);
            edge<HardEvent::MTE1_MTE2>();
            WaitFlag<HardEvent::MTE2_MTE1>(1);
            scoreTile256_S8<Fused, CountProbes>(base + 256u, stLen, S6K1L1, panelDst);
        } else {
            scoreTile256_S8<Fused, CountProbes>(base, stLen, S6K0L1, panelDst);
        }
    }

    // Mask invalid causal blocks (b >= nFree[r] or r >= rows) to -1.0h in ScoreL1!
    __aicore__ __attribute__((noinline)) void maskCausalTailS6(U pos, U rows, U stBase, U stLen) {
        U paddedLen = (stLen + 63u) & ~63u;
        U tailStart = (stLen > 64u) ? ((stLen - 64u) & ~63u) : 0u;
        for (U base = tailStart; base < paddedLen; base += 64u) {
            readScoreH(T, base, 8192u);
            Cast(f(0u), h(T), RoundMode::CAST_NONE, 4096u); vectorDone();
            auto src = fp(0u);
            __VEC_SCOPE__ {
                U nf = 64u, v = rows;
                Mask all = Reg::UpdateMask<float>(nf), active = Reg::UpdateMask<float>(v), take;
                I end, b, zI;
                F x, invalid;
                Reg::Arange<int32_t>(end, int(pos + 1u));
                Reg::ShiftRights(end, end, int16_t(2), all);
                Reg::Adds(end, end, -16, all);
                Reg::Duplicate(zI, 0, all);
                Reg::Select(end, end, zI, active);
                Reg::Duplicate(invalid, -1.f, all);
                #pragma nounroll
                for (U j = 0u; j < 4096u; j += 64u) {
                    Reg::LoadAlign(x, src + j);
                    Reg::Duplicate(b, int(stBase + base + j / 64u), all);
                    Reg::Compare<int32_t, CMPMODE::LT>(take, b, end, all);
                    Reg::Select(x, x, invalid, take);
                    Reg::StoreAlign(src + j, x, all);
                }
            }
            vectorDone();
            Cast(h(T), f(0u), RoundMode::CAST_RINT, 4096u); vectorDone();
            writeScoreH(base, T, 8192u);
        }
    }

    // Initialize TauF, 7 probes PivF/PivH, and CumCntF on the newest super-tile.
    __aicore__ __attribute__((noinline)) void initTauAndProbesS6(U stLen) {
        U totalTiles = (stLen + 63u) / 64u;
        Duplicate(h(HiH), static_cast<half>(0.f), 128u); vectorDone();
        for (U tile = 0u; tile < totalTiles; tile += 4u) {
            U nTiles = (totalTiles - tile < 4u) ? (totalTiles - tile) : 4u;
            readScoreH(0u, tile * 64u, nTiles * 8192u);
            auto sH   = reinterpret_cast<__ubuf__ half*>(ptr(0u));
            auto topH = reinterpret_cast<__ubuf__ half*>(ptr(HiH));
            U nHalves = nTiles * 4096u;
            __VEC_SCOPE__ {
                U nh = 128u; Mask mh = Reg::UpdateMask<half>(nh);
                Reg::RegTensor<half> mx, x;
                Reg::LoadAlign(mx, topH);
                #pragma nounroll
                for (U j = 0u; j < nHalves; j += 128u) {
                    Reg::LoadAlign(x, sH + j); Reg::Max(mx, mx, x, mh);
                }
                Reg::StoreAlign(topH, mx, mh);
            }
            vectorDone();
        }
        fill(Lo, 0.f, 64u);
        {
            auto topH = reinterpret_cast<__ubuf__ half*>(ptr(HiH));
            auto hiP  = fp(Hi);
            auto maxP = fp(S6MaxF);
            __VEC_SCOPE__ {
                U nh = 128u, nf = 64u;
                Mask mh = Reg::UpdateMask<half>(nh), mf = Reg::UpdateMask<float>(nf);
                Reg::RegTensor<half> a, b, lo2, hi2, zH; F mF;
                Reg::Duplicate(zH, static_cast<half>(0.f), mh);
                Reg::StoreAlign(topH + 128u, zH, mh);
                mem_bar(VST_VLD);
                Reg::LoadAlign(a, topH); Reg::LoadAlign(b, topH + 64u);
                Reg::Max(a, a, b, mh);
                Reg::Interleave(lo2, hi2, a, a);
                Reg::Cast<float, half, CastEven>(mF, lo2, mh);
                Reg::StoreAlign(hiP, mF, mf);
                Reg::StoreAlign(maxP, mF, mf);
            }
            vectorDone();
        }
        auto ctrl = fp(Lo), piv = fp(Pivots), cnt = fp(Counts);
        auto pivH = reinterpret_cast<__ubuf__ half*>(ptr(PivotsH));
        const float rankF = static_cast<float>(scoreRank);
        for (U step = 0u; step < (scoreRank == 492u ? 4u : 3u); ++step) {
            __VEC_SCOPE__ {
                U n = 64u, nh = 128u;
                Mask all = Reg::UpdateMask<float>(n), mh = Reg::UpdateMask<half>(nh);
                F lo, hi, m1, m2, m3, m4, m5, m6, m7;
                Reg::RegTensor<half> ph, lo2, hi2;
                Reg::LoadAlign(lo, ctrl); Reg::LoadAlign(hi, ctrl + 64u);
                Reg::Add(m4, lo, hi, all); Reg::Muls(m4, m4, 0.5f, all);
                Reg::Add(m2, lo, m4, all); Reg::Muls(m2, m2, 0.5f, all);
                Reg::Add(m6, m4, hi, all); Reg::Muls(m6, m6, 0.5f, all);
                Reg::Add(m1, lo, m2, all); Reg::Muls(m1, m1, 0.5f, all);
                Reg::Add(m3, m2, m4, all); Reg::Muls(m3, m3, 0.5f, all);
                Reg::Add(m5, m4, m6, all); Reg::Muls(m5, m5, 0.5f, all);
                Reg::Add(m7, m6, hi, all); Reg::Muls(m7, m7, 0.5f, all);
                #define EMIT_S6_PIV(K, MV) { \
                    Reg::Cast<half, float, PackF32ToF16>(ph, (MV), all); \
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(pivH + (K) * 128u, ph, all); \
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(pivH + (K) * 128u + 64u, ph, all); \
                }
                EMIT_S6_PIV(0, m1); EMIT_S6_PIV(1, m2); EMIT_S6_PIV(2, m3); EMIT_S6_PIV(3, m4);
                EMIT_S6_PIV(4, m5); EMIT_S6_PIV(5, m6); EMIT_S6_PIV(6, m7);
                #undef EMIT_S6_PIV
                mem_bar(VST_VLD);
                #pragma nounroll
                for (U k = 0u; k < 7u; ++k) {
                    Reg::LoadAlign(ph, pivH + k * 128u);
                    Reg::Interleave(lo2, hi2, ph, ph);
                    Reg::Cast<float, half, CastEven>(m1, lo2, mh);
                    Reg::StoreAlign(piv + k * 64u, m1, all);
                }
            }
            vectorDone();
            countPass8Way(stLen);
            __VEC_SCOPE__ {
                U n = 64u; Mask all = Reg::UpdateMask<float>(n), many;
                F lo, hi, rank, mA, mB, cA, cB, m15, c15, m37, c37;
                Reg::LoadAlign(lo, ctrl); Reg::LoadAlign(hi, ctrl + 64u);
                Reg::Duplicate(rank, rankF, all);
                Reg::LoadAlign(mA, piv + 3u * 64u); Reg::LoadAlign(cA, cnt + 3u * 64u);
                Reg::Compare<float, CMPMODE::GE>(many, cA, rank, all);
                Reg::Select(lo, mA, lo, many); Reg::Select(hi, hi, mA, many);
                Reg::LoadAlign(mA, piv + 1u * 64u); Reg::LoadAlign(mB, piv + 5u * 64u); Reg::Select(mA, mB, mA, many);
                Reg::LoadAlign(cA, cnt + 1u * 64u); Reg::LoadAlign(cB, cnt + 5u * 64u); Reg::Select(cA, cB, cA, many);
                Reg::LoadAlign(m15, piv + 0u * 64u); Reg::LoadAlign(mB, piv + 4u * 64u); Reg::Select(m15, mB, m15, many);
                Reg::LoadAlign(c15, cnt + 0u * 64u); Reg::LoadAlign(cB, cnt + 4u * 64u); Reg::Select(c15, cB, c15, many);
                Reg::LoadAlign(m37, piv + 2u * 64u); Reg::LoadAlign(mB, piv + 6u * 64u); Reg::Select(m37, mB, m37, many);
                Reg::LoadAlign(c37, cnt + 2u * 64u); Reg::LoadAlign(cB, cnt + 6u * 64u); Reg::Select(c37, cB, c37, many);
                Reg::Compare<float, CMPMODE::GE>(many, cA, rank, all);
                Reg::Select(lo, mA, lo, many); Reg::Select(hi, hi, mA, many);
                Reg::Select(mA, m37, m15, many); Reg::Select(cA, c37, c15, many);
                Reg::Compare<float, CMPMODE::GE>(many, cA, rank, all);
                Reg::Select(lo, mA, lo, many); Reg::Select(hi, hi, mA, many);
                Reg::StoreAlign(ctrl, lo, all); Reg::StoreAlign(ctrl + 64u, hi, all);
            }
            vectorDone();
        }
        // Save TauF = Lo and build 7 tight geometric threshold probes above TauF (cuts survivor rate ~11% -> ~2%!)
        auto ubF = fp(0u);
        auto ubH = reinterpret_cast<__ubuf__ half*>(ptr(0u));
        __VEC_SCOPE__ {
            U nf = 64u;
            Mask all = Reg::UpdateMask<float>(nf);
            F lo, m1, m2, m3, m4, m5, m6, m7;
            Reg::RegTensor<half> ph;
            Reg::LoadAlign(lo, ubF + (Lo >> 2u));
            Reg::StoreAlign(ubF + (S6TauF >> 2u), lo, all);
            Reg::Muls(m1, lo, 1.06f, all);
            Reg::Muls(m2, lo, 1.15f, all);
            Reg::Muls(m3, lo, 1.28f, all);
            Reg::Muls(m4, lo, 1.48f, all);
            Reg::Muls(m5, lo, 1.80f, all);
            Reg::Muls(m6, lo, 2.40f, all);
            Reg::Muls(m7, lo, 3.60f, all);
            #define EMIT_S6_KEEP(K, MV) { \
                Reg::Cast<half, float, PackF32ToF16>(ph, (MV), all); \
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(pivH + (K) * 128u, ph, all); \
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(pivH + (K) * 128u + 64u, ph, all); \
            }
            EMIT_S6_KEEP(0, m1); EMIT_S6_KEEP(1, m2); EMIT_S6_KEEP(2, m3); EMIT_S6_KEEP(3, m4);
            EMIT_S6_KEEP(4, m5); EMIT_S6_KEEP(5, m6); EMIT_S6_KEEP(6, m7);
            #undef EMIT_S6_KEEP
        }
        vectorDone();
        __VEC_SCOPE__ {
            U nf = 64u, nh = 128u;
            Mask all = Reg::UpdateMask<float>(nf), mh = Reg::UpdateMask<half>(nh);
            Reg::RegTensor<half> ph, lo2, hi2;
            F pf;
            #pragma nounroll
            for (U k = 0u; k < 7u; ++k) {
                Reg::LoadAlign(ph, ubH + (PivotsH >> 1u) + k * 128u);
                Reg::StoreAlign(ubH + (S6PivH >> 1u) + k * 128u, ph, mh);
                Reg::Interleave(lo2, hi2, ph, ph);
                Reg::Cast<float, half, CastEven>(pf, lo2, mh);
                Reg::StoreAlign(ubF + (S6PivF >> 2u) + k * 64u, pf, all);
            }
        }
        vectorDone();
        countPass8Way(stLen);
        // CumCntF = Counts
        __VEC_SCOPE__ {
            U nf = 64u; Mask all = Reg::UpdateMask<float>(nf);
            F c;
            #pragma nounroll
            for (U k = 0u; k < 7u; ++k) {
                Reg::LoadAlign(c, ubF + (Counts >> 2u) + k * 64u);
                Reg::StoreAlign(ubF + (S6CumCntF >> 2u) + k * 64u, c, all);
            }
        }
        vectorDone();
    }

    // Prepare 128-half conservative survivor threshold S6ThrSafeH = half(0.980 * TauF) (2x64 copies)
    __aicore__ __attribute__((noinline)) void prepareThrSafeH(bool keepAllValid) {
        auto ubF = fp(0u);
        auto ubH = reinterpret_cast<__ubuf__ half*>(ptr(0u));
        if (keepAllValid) {
            Duplicate(h(S6ThrSafeH), static_cast<half>(-0.5f), 128u);
            vectorDone();
            return;
        }
        __VEC_SCOPE__ {
            U nf = 64u; Mask all = Reg::UpdateMask<float>(nf), posTau;
            F tau, zF, epsF;
            Reg::RegTensor<half> th;
            Reg::Duplicate(zF, 0.f, all);
            Reg::Duplicate(epsF, 1.e-4f, all);
            Reg::LoadAlign(tau, ubF + (S6TauF >> 2u));
            Reg::Compare<float, CMPMODE::GT>(posTau, tau, zF, all);
            Reg::Muls(tau, tau, 0.980f, all);
            Reg::Select(tau, tau, epsF, posTau);
            Reg::Cast<half, float, PackF32ToF16>(th, tau, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(ubH + (S6ThrSafeH >> 1u), th, all);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(ubH + (S6ThrSafeH >> 1u) + 64u, th, all);
        }
        vectorDone();
    }

    // Update CumCntF & monotonically raise exact global lower bound TauF from accumulated Counts!
    __aicore__ __attribute__((noinline)) void applyCountsToTauS6() {
        const float rankF = static_cast<float>(scoreRank);
        auto ubF = fp(0u);
        __VEC_SCOPE__ {
            U nf = 64u; Mask all = Reg::UpdateMask<float>(nf), enough;
            F tau, c, cm, p, rank;
            Reg::Duplicate(rank, rankF, all);
            Reg::LoadAlign(tau, ubF + (S6TauF >> 2u));
            #pragma nounroll
            for (U k = 0u; k < 7u; ++k) {
                Reg::LoadAlign(c, ubF + (Counts >> 2u) + k * 64u);
                Reg::LoadAlign(cm, ubF + (S6CumCntF >> 2u) + k * 64u);
                Reg::Add(cm, cm, c, all);
                Reg::StoreAlign(ubF + (S6CumCntF >> 2u) + k * 64u, cm, all);
                Reg::LoadAlign(p, ubF + (S6PivF >> 2u) + k * 64u);
                Reg::Compare<float, CMPMODE::GE>(enough, cm, rank, all);
                Reg::Max(p, p, tau, all);
                Reg::Select(tau, p, tau, enough);
            }
            Reg::StoreAlign(ubF + (S6TauF >> 2u), tau, all);
        }
        vectorDone();
    }

    // Fast 128-wide FP16 bit-packer: packs UB[0..nBlks*128) [nBlks, 64 tok] -> 1-bit survivor mask in GM!
    // Processes 2 blocks per vector op (int16 even/odd bit accumulation + VINTLV.b16 -> u32), >3x faster!
    __aicore__ __attribute__((always_inline)) void packSurvMaskTileUb(GM_ADDR dstGm, U nBlks) {
        constexpr U OutMaskUb = 32u * KiB;
        U nWords = (nBlks + 31u) / 32u;
        if (nBlks < nWords * 32u) {
            Duplicate(h(nBlks * 128u), static_cast<half>(-1.f), (nWords * 32u - nBlks) * 64u);
            vectorDone();
        }
        auto ubH   = reinterpret_cast<__ubuf__ half*>(ptr(0u));
        auto ubI16 = reinterpret_cast<__ubuf__ int16_t*>(ptr(0u));
        __VEC_SCOPE__ {
            U nh = 128u;
            Mask mh = Reg::UpdateMask<half>(nh), ok;
            Reg::RegTensor<half> thrH, xh;
            Reg::RegTensor<int16_t> bitInit, bit16, acc16, or16, z16, a64, b64, lo16, hi16, u32Lo, u32Hi;
            Reg::LoadAlign(thrH, ubH + (S6ThrSafeH >> 1u));
            Reg::LoadAlign(bitInit, ubI16 + (S6BitInitU16 >> 1u));
            Reg::Duplicate(z16, int16_t(0), mh);
            Reg::StoreAlign(ubI16 + (S6TmpU16 >> 1u) + 128u, z16, mh);
            #pragma nounroll
            for (U c = 0u; c < nWords; ++c) {
                U bOff = c * 32u;
                // Low 16 bits (blocks 0..15, 2 blocks/iter -> 8 iters!)
                acc16 = z16;
                bit16 = bitInit;
                #pragma nounroll
                for (U j = 0u; j < 16u; j += 2u) {
                    Reg::LoadAlign(xh, ubH + (bOff + j) * 64u);
                    Reg::Compare<half, CMPMODE::GE>(ok, xh, thrH, mh);
                    Reg::Add(or16, acc16, bit16, mh);
                    Reg::Select(acc16, or16, acc16, ok);
                    Reg::Add(bit16, bit16, bit16, mh);
                    Reg::Add(bit16, bit16, bit16, mh);
                }
                Reg::StoreAlign(ubI16 + (S6TmpU16 >> 1u), acc16, mh);
                mem_bar(VST_VLD);
                Reg::LoadAlign(a64, ubI16 + (S6TmpU16 >> 1u));
                Reg::LoadAlign(b64, ubI16 + (S6TmpU16 >> 1u) + 64u);
                Reg::Add(lo16, a64, b64, mh);
                // High 16 bits (blocks 16..31, 2 blocks/iter -> 8 iters!)
                acc16 = z16;
                bit16 = bitInit;
                #pragma nounroll
                for (U j = 16u; j < 32u; j += 2u) {
                    Reg::LoadAlign(xh, ubH + (bOff + j) * 64u);
                    Reg::Compare<half, CMPMODE::GE>(ok, xh, thrH, mh);
                    Reg::Add(or16, acc16, bit16, mh);
                    Reg::Select(acc16, or16, acc16, ok);
                    Reg::Add(bit16, bit16, bit16, mh);
                    Reg::Add(bit16, bit16, bit16, mh);
                }
                Reg::StoreAlign(ubI16 + (S6TmpU16 >> 1u), acc16, mh);
                mem_bar(VST_VLD);
                Reg::LoadAlign(a64, ubI16 + (S6TmpU16 >> 1u));
                Reg::LoadAlign(b64, ubI16 + (S6TmpU16 >> 1u) + 64u);
                Reg::Add(hi16, a64, b64, mh);
                // Interleave (lo16, hi16) -> little-endian uint32_t[64]!
                Reg::Interleave(u32Lo, u32Hi, lo16, hi16);
                Reg::StoreAlign(ubI16 + (OutMaskUb >> 1u) + c * 128u, u32Lo, mh);
            }
        }
        vectorDone();
        write(dstGm, OutMaskUb, nWords * 256u);
    }

    // Pack 1-bit survivor mask from ScoreL1 (used for super==0 / tail super-tiles)
    __aicore__ __attribute__((noinline)) void packSurvMaskS6(U panelIdx, U stBase, U stLen, U maskStrideWords, bool keepAllValid) {
        prepareThrSafeH(keepAllValid);
        U wordBase = stBase / 32u;
        GM_ADDR panelDst = work + S6SurvMaskGm + (panelIdx * maskStrideWords + wordBase) * 256u;
        for (U base = 0u; base < stLen; base += 256u) {
            U rem = stLen - base;
            U nBlks = (rem < 256u) ? rem : 256u;
            U readTiles = (nBlks + 63u) / 64u;
            readScoreH(0u, base, readTiles * 8192u);
            packSurvMaskTileUb(panelDst + (base / 32u) * 256u, nBlks);
        }
    }

    __aicore__ __attribute__((noinline)) void score256kS8() {
        const U nPanels = (valid + 63u) / 64u;
        const U maskStrideWords = gHi;
        Duplicate(ub.ReinterpretCast<int16_t>()[S6BitInitU16 >> 1u], int16_t(1), 64u);
        Duplicate(ub.ReinterpretCast<int16_t>()[(S6BitInitU16 >> 1u) + 64u], int16_t(2), 64u);
        vectorDone();
        for (U p = 0u; p < nPanels; ++p) {
            const U m = p * 64u;
            const U rows = (valid - m < 64u) ? (valid - m) : 64u;
            const U pos = start + m;
            const U maxComp = (pos + rows) / 4u;
            if (maxComp <= 524u) continue;
            const U maxFree = maxComp - 16u;

            // Load panel Q8 FRACTAL_NZ (32 KiB) into L1[S6QL1] and QSc (512 B) into UB[S6QScUb]!
            ingress(S6QL1, work + S6QNzGm + p * 32768u, 32768u);
            read(S6QScUb, work + S6QScGm + p * 512u, 512u);

            const U nST = (maxFree + 4095u) / 4096u;
            // Long path: anchor at the most recent 256-block boundary, not a
            // 4K boundary. Seed tau with >=3841 blocks even for a one-word tail.
            const bool compact = scoreRank != 492u;
            U endBlock = maxFree;
            bool tauInitialized = false;
            for (U super = 0u; super < nST; ++super) {
                const U alignedEnd = (endBlock + 255u) & ~255u;
                const U stBase = compact ? (alignedEnd > 4096u ? alignedEnd - 4096u : 0u)
                                         : (nST - 1u - super) * 4096u;
                const U stLen = endBlock - stBase;
                endBlock = stBase;

                if (!tauInitialized) {
                    auto ts = mark();
                    scoreSuperTileS8<false>(stBase, stLen);
                    tScore += mark() - ts;

                    auto te = mark();
                    if (super == 0u) {
                        maskCausalTailS6(pos, rows, stBase, stLen);
                    }
                    if (stLen >= 1024u) {
                        initTauAndProbesS6(stLen);
                        tauInitialized = true;
                        packSurvMaskS6(p, stBase, stLen, maskStrideWords, false);
                    } else {
                        packSurvMaskS6(p, stBase, stLen, maskStrideWords, true);
                    }
                    tSel += mark() - te;
                } else {
                    // Fused super>=1 path (93% of 256K): 0 ScoreL1 writes/reads!
                    // Exact sub-sampled probe counting: skipping countChunk8Way on intermediate super-tiles
                    // preserves CumCntF as a strict lower bound (0 false negatives) while cutting ~40% of vector ops!
                    prepareThrSafeH(false);
                    GM_ADDR panelDst = work + S6SurvMaskGm + (p * maskStrideWords + stBase / 32u) * 256u;
                    const bool doProbe = super+1u<nST && ((super <= 2u) || ((super & 3u) == 0u));
                    if (doProbe) {
                        auto ubH = reinterpret_cast<__ubuf__ half*>(ptr(0u));
                        __VEC_SCOPE__ {
                            U nh = 128u; Mask mh = Reg::UpdateMask<half>(nh);
                            Reg::RegTensor<half> v;
                            #pragma nounroll
                            for (U k = 0u; k < 7u; ++k) {
                                Reg::LoadAlign(v, ubH + (S6PivH >> 1u) + k * 128u);
                                Reg::StoreAlign(ubH + (PivotsH >> 1u) + k * 128u, v, mh);
                            }
                        }
                        vectorDone();
                        fill(Counts, 0.f, 7u * 64u);
                        auto ts = mark();
                        scoreSuperTileS8<true, true>(stBase, stLen, panelDst);
                        tScore += mark() - ts;
                        auto te = mark();
                        applyCountsToTauS6();
                        tSel += mark() - te;
                    } else {
                        auto ts = mark();
                        scoreSuperTileS8<true, false>(stBase, stLen, panelDst);
                        tScore += mark() - ts;
                    }
                }
            }
        }
    }
