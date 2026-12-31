    template<U K, U N, bool TB = false>
    __aicore__ inline void launchMmadNz64(U l1A, U l1B) {
        static_assert((K == 64 || K == 128) && (N == 64 || N == 128 || N == 256));
        auto ca = a.ReinterpretCast<half>()[0];
        auto cb = b.ReinterpretCast<half>()[0];
        auto cc = c.ReinterpretCast<half>()[0];
        edge<HardEvent::V_MTE1>();
        LoadData2DParams lpA{};
        lpA.repeatTimes = K / 16;
        lpA.srcStride = 4;
        for (U m1 = 0; m1 < 4; ++m1) {
            LoadData(ca[m1 * (K / 16) * 256], l1.ReinterpretCast<half>()[(l1A + m1 * 512) / 2], lpA);
        }
        if constexpr (TB) {
            static_assert(K == 128 && N == 64);
            LoadData2DParams lpB{};
            lpB.repeatTimes = 32;
            lpB.srcStride = 1;
            LoadData(cb, l1.ReinterpretCast<half>()[l1B / 2], lpB);
        } else {
            set_fmatrix_b(static_cast<uint64_t>(K) | (1ULL << 16));
            LoadData3DParamsV2Pro lpB{};
            lpB.channelSize = N;
            lpB.extConfig = (static_cast<uint64_t>(K) << 16) | static_cast<uint64_t>(N);
            lpB.fMatrixCtrl = true;
            LoadData(cb, l1.ReinterpretCast<half>()[l1B / 2], lpB);
        }
        edge<HardEvent::MTE1_M>();
        MmadParams shape{}; shape.m = 64; shape.n = N; shape.k = K; shape.cmatrixInitVal = true;
        Mmad(cc, ca, cb, shape);
        SetFlag<HardEvent::M_FIX>(5);
    }

    template<U N, bool NeedVFix = false>
    __aicore__ inline void drainMmadNz64(U dstUb) {
        if constexpr (NeedVFix) {
            set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        }
        WaitFlag<HardEvent::M_FIX>(5);
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(dstUb)),
            reinterpret_cast<__cc__ half*>(c.GetPhyAddr()), 0, N, 64, N, 64, 0, 0, 0, 0, false, true,
            0ULL, 0, false, false, 0, false, false, false, false);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        edge<HardEvent::FIX_M>();
    }

    template<U K, U N, bool TB = false>
    __aicore__ inline void mmadNz64(U l1A, U l1B, U dstUb) {
        launchMmadNz64<K, N, TB>(l1A, l1B);
        drainMmadNz64<N, false>(dstUb);
    }

    // Back-to-back dual 64x256x64 Cube launch for K^T[128,64] @ [Wt0_NZ|Wt1_NZ][64,256]:
    // 1 HARDWARE load_cbuf_to_ca(transpose=1) transposes L1_K_NZ -> K^T in L0A (ZERO transposeKToNzH!),
    // loads Wt ONCE into L0B via LoadData3DParamsV2Pro, fires BOTH halves into L0C[0..32K) & L0C[32K..64K)!
    __aicore__ inline void LaunchKtWtDual128(U l1KNz, U l1WtNz) {
        auto caH = reinterpret_cast<__ca__ half*>(a.GetPhyAddr());
        auto l1KH = reinterpret_cast<__cbuf__ half*>(cache(l1KNz));
        auto ca = a.ReinterpretCast<half>()[0];
        auto cb = b.ReinterpretCast<half>()[0];
        auto cc = c.ReinterpretCast<half>()[0];
        edge<HardEvent::V_MTE1>();
        load_cbuf_to_ca(caH, l1KH, 0, 32, 1, 0, 1, inc);
        set_fmatrix_b(static_cast<uint64_t>(64u) | (1ULL << 16));
        LoadData3DParamsV2Pro lpB{};
        lpB.channelSize = 256u;
        lpB.extConfig = (64ULL << 16) | 256ULL;
        lpB.fMatrixCtrl = true;
        LoadData(cb, l1.ReinterpretCast<half>()[l1WtNz / 2], lpB);
        edge<HardEvent::MTE1_M>();
        MmadParams shape{}; shape.m = 64; shape.n = 256; shape.k = 64; shape.cmatrixInitVal = true;
        Mmad(cc,         ca,        cb, shape);
        SetFlag<HardEvent::M_FIX>(5);
        Mmad(cc[16384u], ca[4096u], cb, shape);
        SetFlag<HardEvent::M_FIX>(6);
    }

    __aicore__ inline void DrainKtWtDual128(U dst0, U dst1) {
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(5);
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(dst0)),
            reinterpret_cast<__cc__ half*>(c.GetPhyAddr()), 0, 256, 64, 256, 64, 0, 0, 0, 0, false, true,
            0ULL, 0, false, false, 0, false, false, false, false);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        WaitFlag<HardEvent::M_FIX>(6);
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(dst1)),
            reinterpret_cast<__cc__ half*>(c.GetPhyAddr()) + 16384u, 0, 256, 64, 256, 64, 0, 0, 0, 0, false, true,
            0ULL, 0, false, false, 0, false, false, false, false);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        edge<HardEvent::FIX_M>();
    }

    // Direct rPair(P) -> 4-way interleaved VGATHER2 [R0_NZ | R1_NZ] (T1, upper-tri zero-skip, 1 contiguous 16K push!)
    __aicore__ inline void packScaledRPairNz64() {
        auto rPair   = reinterpret_cast<Halves>(ptr(P));
        auto rPair16 = reinterpret_cast<__ubuf__ uint16_t*>(ptr(P));
        auto dstNz   = reinterpret_cast<Halves>(ptr(T1));
        auto auxB    = fp(Aux);
        __VEC_SCOPE__ {
            U nh = 128, nu = 128, nf = 64;
            Mask mh = Reg::UpdateMask<half>(nh), m128 = Reg::UpdateMask<uint16_t>(nu), mf = Reg::UpdateMask<float>(nf);
            auto scTmp16   = reinterpret_cast<__ubuf__ uint16_t*>(auxB + (ScH - Aux) / 4u);
            auto scTmp16_1 = reinterpret_cast<__ubuf__ uint16_t*>(auxB + (ScInvF - Aux) / 4u);
            Reg::RegTensor<int16_t> lane, r0, c0, m15, m63, idxE, idxO;
            Reg::RegTensor<uint16_t> g0, g1, g2, g3, zIdx, brc16;
            HVec p0, p1, p2, p3, pk0, pk1, zH, rmxH, invH0, invH1;
            Reg::Arange<int16_t>(lane, int16_t(0));
            Reg::Duplicate(zH,  static_cast<half>(0.f), mh);
            Reg::LoadAlign(p0, rPair + 8192u);
            Reg::StoreAlign(reinterpret_cast<Halves>(scTmp16), p0, mh); mem_bar(VST_VLD);
            Reg::Duplicate(m63, int16_t(63), m128);
            Reg::And(idxE, lane, m63, m128);
            Reg::Add(idxE, idxE, idxE, m128);
            Reg::Adds(idxO, idxE, int16_t(1), m128);
            Reg::Gather(g0, scTmp16, (Reg::RegTensor<uint16_t>&)idxE, m128); pk0 = (HVec&)g0;
            Reg::Gather(g1, scTmp16, (Reg::RegTensor<uint16_t>&)idxO, m128); pk1 = (HVec&)g1;
            F rmxF, scF, oneF, invF;
            Reg::Duplicate(oneF, 1.f, mf);

            Reg::Reduce<Reg::ReduceType::MAX>(rmxH, pk0, mh);
            Reg::StoreAlign(reinterpret_cast<Halves>(scTmp16), rmxH, mh); mem_bar(VST_VLD);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(rmxH, reinterpret_cast<Halves>(scTmp16));
            Reg::Cast<float, half, Even>(rmxF, rmxH, mh);
            Reg::Muls(scF, rmxF, 0.0625f, mf); Reg::Maxs(scF, scF, 3.0517578125e-5f, mf);
            Reg::Div(invF, oneF, scF, mf); Reg::StoreAlign(auxB + (Sc_R0 - Aux) / 4u, scF, mf);
            packBrcH2(invH0, invF, mf, mh);

            Reg::Reduce<Reg::ReduceType::MAX>(rmxH, pk1, mh);
            Reg::StoreAlign(reinterpret_cast<Halves>(scTmp16_1), rmxH, mh); mem_bar(VST_VLD);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(rmxH, reinterpret_cast<Halves>(scTmp16_1));
            Reg::Cast<float, half, Even>(rmxF, rmxH, mh);
            Reg::Muls(scF, rmxF, 0.0625f, mf); Reg::Maxs(scF, scF, 3.0517578125e-5f, mf);
            Reg::Div(invF, oneF, scF, mf); Reg::StoreAlign(auxB + (Sc_R1 - Aux) / 4u, scF, mf);
            packBrcH2(invH1, invF, mf, mh);

            Reg::ShiftRights(r0, lane, int16_t(4), m128);
            Reg::Duplicate(m15, int16_t(15), m128);
            Reg::And(c0, lane, m15, m128);
            Reg::Muls(r0, r0, int16_t(128), m128);
            Reg::Add(c0, c0, c0, m128);
            Reg::Add(idxE, r0, c0, m128);
            Reg::Adds(idxO, idxE, int16_t(1), m128);
            #pragma nounroll
            for (U n1 = 0u; n1 < 2u; ++n1) {
                auto sb = rPair16 + n1 * 32u;
                auto d0 = dstNz + n1 * 1024u;
                auto d1 = d0 + 4096u;
                #pragma nounroll
                for (U m8 = 0u; m8 < 8u; m8 += 2u) {
                    Reg::Gather(g0, sb + (m8 + 0u) * 1024u, (Reg::RegTensor<uint16_t>&)idxE, m128);
                    Reg::Gather(g1, sb + (m8 + 0u) * 1024u, (Reg::RegTensor<uint16_t>&)idxO, m128);
                    Reg::Gather(g2, sb + (m8 + 1u) * 1024u, (Reg::RegTensor<uint16_t>&)idxE, m128);
                    Reg::Gather(g3, sb + (m8 + 1u) * 1024u, (Reg::RegTensor<uint16_t>&)idxO, m128);
                    Reg::Mul(p0, (HVec&)g0, invH0, mh); Reg::Mul(p1, (HVec&)g1, invH1, mh);
                    Reg::Mul(p2, (HVec&)g2, invH0, mh); Reg::Mul(p3, (HVec&)g3, invH1, mh);
                    Reg::StoreAlign(d0 + (m8 + 0u) * 128u, p0, mh); Reg::StoreAlign(d1 + (m8 + 0u) * 128u, p1, mh);
                    Reg::StoreAlign(d0 + (m8 + 1u) * 128u, p2, mh); Reg::StoreAlign(d1 + (m8 + 1u) * 128u, p3, mh);
                }
            }
            #pragma nounroll
            for (U n1 = 2u; n1 < 4u; ++n1) {
                auto sb = rPair16 + n1 * 32u;
                auto d0 = dstNz + n1 * 1024u;
                auto d1 = d0 + 4096u;
                Reg::StoreAlign(d0 + 0u, zH, mh);   Reg::StoreAlign(d1 + 0u, zH, mh);
                Reg::StoreAlign(d0 + 128u, zH, mh); Reg::StoreAlign(d1 + 128u, zH, mh);
                Reg::StoreAlign(d0 + 256u, zH, mh); Reg::StoreAlign(d1 + 256u, zH, mh);
                Reg::StoreAlign(d0 + 384u, zH, mh); Reg::StoreAlign(d1 + 384u, zH, mh);
                #pragma nounroll
                for (U m8 = 4u; m8 < 8u; m8 += 2u) {
                    Reg::Gather(g0, sb + (m8 + 0u) * 1024u, (Reg::RegTensor<uint16_t>&)idxE, m128);
                    Reg::Gather(g1, sb + (m8 + 0u) * 1024u, (Reg::RegTensor<uint16_t>&)idxO, m128);
                    Reg::Gather(g2, sb + (m8 + 1u) * 1024u, (Reg::RegTensor<uint16_t>&)idxE, m128);
                    Reg::Gather(g3, sb + (m8 + 1u) * 1024u, (Reg::RegTensor<uint16_t>&)idxO, m128);
                    Reg::Mul(p0, (HVec&)g0, invH0, mh); Reg::Mul(p1, (HVec&)g1, invH1, mh);
                    Reg::Mul(p2, (HVec&)g2, invH0, mh); Reg::Mul(p3, (HVec&)g3, invH1, mh);
                    Reg::StoreAlign(d0 + (m8 + 0u) * 128u, p0, mh); Reg::StoreAlign(d1 + (m8 + 0u) * 128u, p1, mh);
                    Reg::StoreAlign(d0 + (m8 + 1u) * 128u, p2, mh); Reg::StoreAlign(d1 + (m8 + 1u) * 128u, p3, mh);
                }
            }
        }
        vectorDone();
    }

    // 4-way interleaved VGATHER2 [QKm0 | QKm1] (T0) -> [QK0_NZ | QK1_NZ] (T2, upper-tri zero-skip, 1 contiguous 16K push!)
    __aicore__ inline void packScaledQKmPairNz64() {
        auto qk16  = reinterpret_cast<__ubuf__ uint16_t*>(ptr(T0));
        auto dstNz = reinterpret_cast<Halves>(ptr(T2));
        auto sc16  = reinterpret_cast<__ubuf__ uint16_t*>(ptr(VecH));
        __VEC_SCOPE__ {
            U nh = 128, nu = 128;
            Mask mh = Reg::UpdateMask<half>(nh), m128 = Reg::UpdateMask<uint16_t>(nu);
            Reg::RegTensor<int16_t> lane, r0, c0, m15, idx;
            Reg::RegTensor<uint16_t> g0, g1, g2, g3, zIdx;
            HVec inv0, inv1, zH, x0, x1, x2, x3;
            Reg::Duplicate(zH, static_cast<half>(0.f), mh);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(inv0, reinterpret_cast<Halves>(sc16 + 0u));
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(inv1, reinterpret_cast<Halves>(sc16 + 640u));
            Reg::Arange<int16_t>(lane, int16_t(0));
            Reg::ShiftRights(r0, lane, int16_t(4), m128);
            Reg::Duplicate(m15, int16_t(15), m128);
            Reg::And(c0, lane, m15, m128);
            Reg::Muls(r0, r0, int16_t(64), m128);
            Reg::Add(idx, r0, c0, m128);
            #pragma nounroll
            for (U n1 = 0u; n1 < 2u; ++n1) {
                auto s0 = qk16 + n1 * 16u;
                auto s1 = s0 + 4096u;
                auto d0 = dstNz + n1 * 1024u;
                auto d1 = d0 + 4096u;
                #pragma nounroll
                for (U m8 = 0u; m8 < 8u; m8 += 2u) {
                    Reg::Gather(g0, s0 + (m8 + 0u) * 512u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Gather(g1, s1 + (m8 + 0u) * 512u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Gather(g2, s0 + (m8 + 1u) * 512u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Gather(g3, s1 + (m8 + 1u) * 512u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Mul(x0, (HVec&)g0, inv0, mh); Reg::Mul(x1, (HVec&)g1, inv1, mh);
                    Reg::Mul(x2, (HVec&)g2, inv0, mh); Reg::Mul(x3, (HVec&)g3, inv1, mh);
                    Reg::StoreAlign(d0 + (m8 + 0u) * 128u, x0, mh); Reg::StoreAlign(d1 + (m8 + 0u) * 128u, x1, mh);
                    Reg::StoreAlign(d0 + (m8 + 1u) * 128u, x2, mh); Reg::StoreAlign(d1 + (m8 + 1u) * 128u, x3, mh);
                }
            }
            #pragma nounroll
            for (U n1 = 2u; n1 < 4u; ++n1) {
                auto s0 = qk16 + n1 * 16u;
                auto s1 = s0 + 4096u;
                auto d0 = dstNz + n1 * 1024u;
                auto d1 = d0 + 4096u;
                Reg::StoreAlign(d0 + 0u, zH, mh);   Reg::StoreAlign(d1 + 0u, zH, mh);
                Reg::StoreAlign(d0 + 128u, zH, mh); Reg::StoreAlign(d1 + 128u, zH, mh);
                Reg::StoreAlign(d0 + 256u, zH, mh); Reg::StoreAlign(d1 + 256u, zH, mh);
                Reg::StoreAlign(d0 + 384u, zH, mh); Reg::StoreAlign(d1 + 384u, zH, mh);
                #pragma nounroll
                for (U m8 = 4u; m8 < 8u; m8 += 2u) {
                    Reg::Gather(g0, s0 + (m8 + 0u) * 512u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Gather(g1, s1 + (m8 + 0u) * 512u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Gather(g2, s0 + (m8 + 1u) * 512u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Gather(g3, s1 + (m8 + 1u) * 512u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Mul(x0, (HVec&)g0, inv0, mh); Reg::Mul(x1, (HVec&)g1, inv1, mh);
                    Reg::Mul(x2, (HVec&)g2, inv0, mh); Reg::Mul(x3, (HVec&)g3, inv1, mh);
                    Reg::StoreAlign(d0 + (m8 + 0u) * 128u, x0, mh); Reg::StoreAlign(d1 + (m8 + 0u) * 128u, x1, mh);
                    Reg::StoreAlign(d0 + (m8 + 1u) * 128u, x2, mh); Reg::StoreAlign(d1 + (m8 + 1u) * 128u, x3, mh);
                }
            }
        }
        vectorDone();
    }

    // Wave-5 Dual-Head Interleaved 128-Wide FP16 Solve (Batched MTE1 scalar pulls -> 12 fewer barriers/pair!)
    __aicore__ inline void solvePair64H(U p, U validC) {
        // 1. ONE FUSED VF: diff0/E0 -> QKm0(T0[0..8K)) & L0(P[0..8K)),
        //                  diff1/E1 -> QKm1(T0[8K..16K)) & interleaved L_pair(V[0..16K))! (5 captures!)
        {
            auto qkOut = reinterpret_cast<Halves>(ptr(T0));
            auto rawH  = reinterpret_cast<Halves>(ptr(T1));
            auto l0H   = reinterpret_cast<Halves>(ptr(P));
            auto lPair = reinterpret_cast<Halves>(ptr(P + 16384u));
            auto auxB  = fp(Aux);
            const half vLimH = static_cast<half>(float(validC));
            __VEC_SCOPE__ {
                U nh = 128, nu = 128, nf = 64;
                Mask mh = Reg::UpdateMask<half>(nh), m128 = Reg::UpdateMask<uint16_t>(nu), mf = Reg::UpdateMask<float>(nf);
                Mask lowerEq, inRange;
                auto log0P = auxB + (Log - Aux) / 4;
                auto b0_16 = reinterpret_cast<__ubuf__ uint16_t*>(auxB + (BetaH - Aux) / 4);
                auto log1P = auxB + (RedTmp - Aux) / 4;
                auto b1_16 = reinterpret_cast<__ubuf__ uint16_t*>(auxB + (RedTmp + 768u - Aux) / 4);
                auto tabH  = reinterpret_cast<Halves>(auxB + (ScInvF - Aux) / 4);
                F pref, pi0, pi1, pi2, pi3, df0, df1, df2, df3, loLim, z; HVec dfH0, dfH1, dfH2, dfH3;
                Reg::Duplicate(loLim, -15.f, mf);
                Reg::Duplicate(z, 0.f, mf);

                Reg::LoadAlign(pref, log0P);
                #pragma nounroll
                for (U r = 0; r < 64u; r += 4u) {
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pi0, log0P + r + 0u);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pi1, log0P + r + 1u);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pi2, log0P + r + 2u);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pi3, log0P + r + 3u);
                    Reg::Sub(df0, pi0, pref, mf); Reg::Sub(df1, pi1, pref, mf); Reg::Sub(df2, pi2, pref, mf); Reg::Sub(df3, pi3, pref, mf);
                    Reg::Max(df0, df0, loLim, mf); Reg::Max(df1, df1, loLim, mf); Reg::Max(df2, df2, loLim, mf); Reg::Max(df3, df3, loLim, mf);
                    Reg::Min(df0, df0, z, mf); Reg::Min(df1, df1, z, mf); Reg::Min(df2, df2, z, mf); Reg::Min(df3, df3, z, mf);
                    Reg::Cast<half, float, PackF32ToF16>(dfH0, df0, mf); Reg::Cast<half, float, PackF32ToF16>(dfH1, df1, mf);
                    Reg::Cast<half, float, PackF32ToF16>(dfH2, df2, mf); Reg::Cast<half, float, PackF32ToF16>(dfH3, df3, mf);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(l0H + (r + 0u) * 64u, dfH0, mf);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(l0H + (r + 1u) * 64u, dfH1, mf);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(l0H + (r + 2u) * 64u, dfH2, mf);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(l0H + (r + 3u) * 64u, dfH3, mf);
                }
                Reg::LoadAlign(pref, log1P);
                #pragma nounroll
                for (U r = 0; r < 64u; r += 4u) {
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pi0, log1P + r + 0u);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pi1, log1P + r + 1u);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pi2, log1P + r + 2u);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pi3, log1P + r + 3u);
                    Reg::Sub(df0, pi0, pref, mf); Reg::Sub(df1, pi1, pref, mf); Reg::Sub(df2, pi2, pref, mf); Reg::Sub(df3, pi3, pref, mf);
                    Reg::Max(df0, df0, loLim, mf); Reg::Max(df1, df1, loLim, mf); Reg::Max(df2, df2, loLim, mf); Reg::Max(df3, df3, loLim, mf);
                    Reg::Min(df0, df0, z, mf); Reg::Min(df1, df1, z, mf); Reg::Min(df2, df2, z, mf); Reg::Min(df3, df3, z, mf);
                    Reg::Cast<half, float, PackF32ToF16>(dfH0, df0, mf); Reg::Cast<half, float, PackF32ToF16>(dfH1, df1, mf);
                    Reg::Cast<half, float, PackF32ToF16>(dfH2, df2, mf); Reg::Cast<half, float, PackF32ToF16>(dfH3, df3, mf);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(l0H + 4096u + (r + 0u) * 64u, dfH0, mf);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(l0H + 4096u + (r + 1u) * 64u, dfH1, mf);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(l0H + 4096u + (r + 2u) * 64u, dfH2, mf);
                    Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(l0H + 4096u + (r + 3u) * 64u, dfH3, mf);
                }
                mem_bar(VST_VLD);

                Reg::RegTensor<int16_t> lane, hiIdx;
                Reg::RegTensor<uint16_t> gBeta0, gBeta1, zIdx, brc16;
                HVec j0H, row0H, row1H, vLim, dH0, dH1, qv, kv, l0v, lp0, lp1, zH, ax0, ax1, pkQ0, pkQ1, rmxH, invH;
                Reg::Arange<int16_t>(lane, int16_t(0));
                Reg::ShiftRights(hiIdx, lane, int16_t(6), m128);
                Reg::LoadAlign(j0H,   tabH + 0);
                Reg::LoadAlign(row0H, tabH + 128);
                Reg::Duplicate(zH, static_cast<half>(0.f), mh);
                Reg::Duplicate(vLim, vLimH, mh);
                Reg::Duplicate(pkQ0, static_cast<half>(0.f), mh);
                Reg::Duplicate(pkQ1, static_cast<half>(0.f), mh);
                row1H = row0H;
                half inv256 = static_cast<half>(1.f / 256.f);

                #pragma nounroll
                for (U r2 = 0; r2 < 32u; ++r2) {
                    Reg::Compare<half, CMPMODE::LT>(inRange, row1H, vLim, mh);
                    Reg::Compare<half, CMPMODE::GE>(lowerEq, row1H, j0H, inRange);
                    Reg::LoadAlign(dH0, l0H + r2 * 128u);
                    Reg::LoadAlign(dH1, l0H + 4096u + r2 * 128u);
                    Reg::LoadAlign(qv, rawH + 4096u + r2 * 128u);
                    Reg::LoadAlign(kv, rawH + r2 * 128u);
                    Reg::Gather(gBeta0, b0_16, (Reg::RegTensor<uint16_t>&)hiIdx, m128);
                    Reg::Gather(gBeta1, b1_16, (Reg::RegTensor<uint16_t>&)hiIdx, m128);
                    Reg::Exp(dH0, dH0, mh); Reg::Exp(dH1, dH1, mh);
                    Reg::Muls(kv, kv, inv256, mh);
                    Reg::Select(dH0, dH0, zH, lowerEq); Reg::Select(dH1, dH1, zH, lowerEq);
                    Reg::Mul(lp0, qv, dH0, mh); Reg::Mul(lp1, qv, dH1, mh);
                    Reg::StoreAlign(qkOut + r2 * 128u, lp0, mh); Reg::StoreAlign(qkOut + 4096u + r2 * 128u, lp1, mh);
                    Reg::Abs(ax0, lp0, mh); Reg::Abs(ax1, lp1, mh);
                    Reg::Max(pkQ0, pkQ0, ax0, mh); Reg::Max(pkQ1, pkQ1, ax1, mh);
                    Reg::Mul(l0v, kv, dH0, mh); Reg::Mul(kv, kv, dH1, mh);
                    Reg::Mul(l0v, l0v, (HVec&)gBeta0, mh); Reg::Mul(kv, kv, (HVec&)gBeta1, mh);
                    Reg::Compare<half, CMPMODE::GT>(lowerEq, row1H, j0H, mh);
                    Reg::Select(l0v, l0v, zH, lowerEq); Reg::Select(kv, kv, zH, lowerEq);
                    Reg::Interleave(lp0, lp1, l0v, kv);
                    Reg::StoreAlign(lPair + (r2 * 2u + 0u) * 128u, lp0, mh);
                    Reg::StoreAlign(lPair + (r2 * 2u + 1u) * 128u, lp1, mh);
                    Reg::Adds(row1H, row1H, static_cast<half>(2.f), mh);
                    Reg::Adds(hiIdx, hiIdx, int16_t(2), m128);
                }
                auto vh16  = reinterpret_cast<__ubuf__ uint16_t*>(auxB + (VecH - Aux) / 4);
                auto vh16b = reinterpret_cast<__ubuf__ uint16_t*>(auxB + (ScInvF + 768u - Aux) / 4);
                Reg::Duplicate(zIdx, uint16_t(0), m128);
                F rmxF, scF, oneF, invF, outF;
                Reg::Duplicate(oneF, 1.f, mf);

                Reg::Reduce<Reg::ReduceType::MAX>(rmxH, pkQ0, mh);
                Reg::StoreAlign(reinterpret_cast<Halves>(vh16), rmxH, mh); mem_bar(VST_VLD);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(rmxH, reinterpret_cast<Halves>(vh16));
                Reg::Cast<float, half, Even>(rmxF, rmxH, mh);
                Reg::Muls(scF, rmxF, 0.0625f, mf); Reg::Maxs(scF, scF, 3.0517578125e-5f, mf);
                Reg::Div(invF, oneF, scF, mf); Reg::Muls(outF, scF, 1.f / 2048.f, mf);
                Reg::StoreAlign(auxB + (Sc_QK0 - Aux) / 4, outF, mf);
                Reg::Cast<half, float, PackF32ToF16>(invH, invF, mf);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(reinterpret_cast<Halves>(vh16), invH, mf);

                Reg::Reduce<Reg::ReduceType::MAX>(rmxH, pkQ1, mh);
                Reg::StoreAlign(reinterpret_cast<Halves>(vh16b), rmxH, mh); mem_bar(VST_VLD);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(rmxH, reinterpret_cast<Halves>(vh16b));
                Reg::Cast<float, half, Even>(rmxF, rmxH, mh);
                Reg::Muls(scF, rmxF, 0.0625f, mf); Reg::Maxs(scF, scF, 3.0517578125e-5f, mf);
                Reg::Div(invF, oneF, scF, mf); Reg::Muls(outF, scF, 1.f / 2048.f, mf);
                Reg::StoreAlign(auxB + (Sc_QK1 - Aux) / 4, outF, mf);
                Reg::Cast<half, float, PackF32ToF16>(invH, invF, mf);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(reinterpret_cast<Halves>(vh16b), invH, mf);
            }
            vectorDone();
        }

        // 2. Drain QS FIX -> async L1_QS_H push (overlapped behind Step 2 8-Row Blocked Solve, V untouched!):
        drainMmadNz64<256, true>(V);
        edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
        copy_ubuf_to_cbuf(cache(L1_QS_H),          ptr(V),       0, 64, 8, 8, 0);
        copy_ubuf_to_cbuf(cache(L1_QS_H + 16384u), ptr(V + 256), 0, 64, 8, 8, 0);
        signalPush6();
        {
            auto lPair32 = reinterpret_cast<__ubuf__ uint32_t*>(ptr(P + 16384u));
            auto rH      = reinterpret_cast<Halves>(ptr(P));
            auto tabH    = reinterpret_cast<Halves>(ptr(ScInvF));
            __VEC_SCOPE__ {
                U nh = 128; Mask mh = Reg::UpdateMask<half>(nh), diag;
                HVec j0H, colH, tmpH, rowH, zH, oneH, rm, s0, s1, s2, s3, s4, s5, s6, s7, r0, peak0, peak1, ax;
                Reg::RegTensor<uint32_t> c0, c1, c2, c3;
                Reg::LoadAlign(j0H, tabH);
                Reg::Interleave(colH, tmpH, j0H, j0H);
                Reg::Duplicate(zH,   static_cast<half>(0.f), mh);
                Reg::Duplicate(oneH, static_cast<half>(1.f), mh);
                Reg::Duplicate(rowH, static_cast<half>(0.f), mh);
                peak0 = zH; peak1 = zH;
                #pragma nounroll
                for (U i0 = 0; i0 < 64u; i0 += 8u) {
                    auto lb = lPair32 + i0 * 64u;
                    auto rb = rH + i0 * 128u;
                    Reg::Duplicate(s0, static_cast<half>(0.f), mh); Reg::Duplicate(s1, static_cast<half>(0.f), mh);
                    Reg::Duplicate(s2, static_cast<half>(0.f), mh); Reg::Duplicate(s3, static_cast<half>(0.f), mh);
                    Reg::Duplicate(s4, static_cast<half>(0.f), mh); Reg::Duplicate(s5, static_cast<half>(0.f), mh);
                    Reg::Duplicate(s6, static_cast<half>(0.f), mh); Reg::Duplicate(s7, static_cast<half>(0.f), mh);
                    if (i0 != 0u) {
                        #pragma nounroll
                        for (U m = 0; m < i0; ++m) {
                            Reg::LoadAlign(rm, rH + m * 128u);
                            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(c0, lb + 0u   + m);
                            Reg::Mula(s0, (HVec&)c0, rm, mh);
                            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(c0, lb + 64u  + m);
                            Reg::Mula(s1, (HVec&)c0, rm, mh);
                            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(c0, lb + 128u + m);
                            Reg::Mula(s2, (HVec&)c0, rm, mh);
                            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(c0, lb + 192u + m);
                            Reg::Mula(s3, (HVec&)c0, rm, mh);
                            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(c0, lb + 256u + m);
                            Reg::Mula(s4, (HVec&)c0, rm, mh);
                            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(c0, lb + 320u + m);
                            Reg::Mula(s5, (HVec&)c0, rm, mh);
                            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(c0, lb + 384u + m);
                            Reg::Mula(s6, (HVec&)c0, rm, mh);
                            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(c0, lb + 448u + m);
                            Reg::Mula(s7, (HVec&)c0, rm, mh);
                        }
                    }
                    auto lbi = lb + i0;
                    #define SLV_ROW(K, SK) { \
                        Reg::Compare<half, CMPMODE::EQ>(diag, colH, rowH, mh); \
                        Reg::Select(r0, oneH, zH, diag); \
                        Reg::Sub(r0, r0, (SK), mh); \
                        Reg::StoreAlign(rb + (K) * 128u, r0, mh); \
                        Reg::Abs(ax, r0, mh); \
                        if constexpr (((K) & 1u) == 0u) { Reg::Max(peak0, peak0, ax, mh); } \
                        else                            { Reg::Max(peak1, peak1, ax, mh); } \
                        Reg::Adds(rowH, rowH, static_cast<half>(1.f), mh); \
                    }
                    #define SLV_L(C, OFF) Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>((C), lbi + (OFF))
                    SLV_ROW(0u, s0);
                    SLV_L(c0, 64u); SLV_L(c1, 128u); SLV_L(c2, 192u); SLV_L(c3, 256u);
                    Reg::Mula(s1, (HVec&)c0, r0, mh); SLV_L(c0, 320u);
                    Reg::Mula(s2, (HVec&)c1, r0, mh); SLV_L(c1, 384u);
                    Reg::Mula(s3, (HVec&)c2, r0, mh); SLV_L(c2, 448u);
                    Reg::Mula(s4, (HVec&)c3, r0, mh);
                    Reg::Mula(s5, (HVec&)c0, r0, mh); Reg::Mula(s6, (HVec&)c1, r0, mh); Reg::Mula(s7, (HVec&)c2, r0, mh);

                    SLV_ROW(1u, s1);
                    SLV_L(c0, 129u); SLV_L(c1, 193u); SLV_L(c2, 257u); SLV_L(c3, 321u);
                    Reg::Mula(s2, (HVec&)c0, r0, mh); SLV_L(c0, 385u);
                    Reg::Mula(s3, (HVec&)c1, r0, mh); SLV_L(c1, 449u);
                    Reg::Mula(s4, (HVec&)c2, r0, mh); Reg::Mula(s5, (HVec&)c3, r0, mh);
                    Reg::Mula(s6, (HVec&)c0, r0, mh); Reg::Mula(s7, (HVec&)c1, r0, mh);

                    SLV_ROW(2u, s2);
                    SLV_L(c0, 194u); SLV_L(c1, 258u); SLV_L(c2, 322u); SLV_L(c3, 386u);
                    Reg::Mula(s3, (HVec&)c0, r0, mh); SLV_L(c0, 450u);
                    Reg::Mula(s4, (HVec&)c1, r0, mh); Reg::Mula(s5, (HVec&)c2, r0, mh);
                    Reg::Mula(s6, (HVec&)c3, r0, mh); Reg::Mula(s7, (HVec&)c0, r0, mh);

                    SLV_ROW(3u, s3);
                    SLV_L(c0, 259u); SLV_L(c1, 323u); SLV_L(c2, 387u); SLV_L(c3, 451u);
                    Reg::Mula(s4, (HVec&)c0, r0, mh); Reg::Mula(s5, (HVec&)c1, r0, mh);
                    Reg::Mula(s6, (HVec&)c2, r0, mh); Reg::Mula(s7, (HVec&)c3, r0, mh);

                    SLV_ROW(4u, s4);
                    SLV_L(c0, 324u); SLV_L(c1, 388u); SLV_L(c2, 452u);
                    Reg::Mula(s5, (HVec&)c0, r0, mh); Reg::Mula(s6, (HVec&)c1, r0, mh); Reg::Mula(s7, (HVec&)c2, r0, mh);

                    SLV_ROW(5u, s5);
                    SLV_L(c0, 389u); SLV_L(c1, 453u);
                    Reg::Mula(s6, (HVec&)c0, r0, mh); Reg::Mula(s7, (HVec&)c1, r0, mh);

                    SLV_ROW(6u, s6);
                    SLV_L(c0, 454u);
                    Reg::Mula(s7, (HVec&)c0, r0, mh);

                    SLV_ROW(7u, s7);
                    #undef SLV_ROW
                    #undef SLV_L
                    mem_bar(VST_VLD);
                }
                Reg::Max(peak0, peak0, peak1, mh);
                Reg::StoreAlign(rH + 8192u, peak0, mh);
            }
            vectorDone();
        }

        // 3. Finish async L1_QS_H push, then [R0_NZ|R1_NZ] & [QK0_NZ|QK1_NZ]!
        waitPush6();
        packScaledRPairNz64();
        edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
        copy_ubuf_to_cbuf(cache(L1_R_NZ), ptr(T1), 0, 1, 512, 0, 0);
        signalPush6();
        packScaledQKmPairNz64();
        waitPush6();
        edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
        copy_ubuf_to_cbuf(cache(L1_QK_NZ), ptr(T2), 0, 1, 512, 0, 0);
        signalPush6();
    }
