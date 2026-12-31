    // Per-head C=64 WY body (Wave-5 Peak: Dual-Head Overlapped [W|U] Cube + 4-way VGATHER2 Eff/W + Async copyNz Wt!)
    template<U HIdx>
    __aicore__ inline void head64(U hv, U p, U l1V, U chunkOff, U validC) {
        constexpr U scSUb  = (HIdx == 0u) ? Sc_S0 : Sc_S1;
        constexpr U scWtUb = (HIdx == 0u) ? Sc_Wt0 : Sc_Wt1;
        constexpr U scRUb  = (HIdx == 0u) ? Sc_R0 : Sc_R1;
        constexpr U scQkUb = (HIdx == 0u) ? Sc_QK0 : Sc_QK1;

        if constexpr (HIdx == 0u) {
            // 1+2. h0 BK0+BV0 overlaps async L1_QS_H push (ID6) -> launch [W0|U0] Cube OVERLAPPED behind h1's BK1+BV1!
            edge<HardEvent::V_MTE1>();
            copy_cbuf_to_ubuf(ptr(Sc_Tmp), cache(L1_ScV + p * 512u),        0, 1, 8,   0, 0);
            copy_cbuf_to_ubuf(ptr(ScH),    cache(L1_ScV + p * 512u + 256u), 0, 1, 8,   0, 0);
            copy_cbuf_to_ubuf(ptr(T0),     cache(L1_K_NZ + p * 16384u),     0, 1, 512, 0, 0);
            copy_cbuf_to_ubuf(ptr(T1),     cache(l1V),                      0, 1, 512, 0, 0);
            edge<HardEvent::MTE1_V>();
            rowMulPairNz128<false>();
            waitPush6();
            push(L1_StageB, T0, 32768u);
            launchMmadNz64<64, 256, false>(L1_R_NZ + 0u, L1_StageB);
            // Overlap h1 BK1+BV1 (using RedTmp BA bundle already in UB!) behind [W0|U0] Cube MMAD!
            edge<HardEvent::V_MTE1>();
            copy_cbuf_to_ubuf(ptr(ScH), cache(L1_ScV + (2u + p) * 512u + 256u), 0, 1, 8,   0, 0);
            copy_cbuf_to_ubuf(ptr(T0),  cache(L1_K_NZ + p * 16384u),            0, 1, 512, 0, 0);
            copy_cbuf_to_ubuf(ptr(T1),  cache(L1_VHi  + p * 16384u),            0, 1, 512, 0, 0);
            edge<HardEvent::MTE1_V>();
            rowMulPairNz128<true>();
            push(L1_StageB1, T0, 32768u);
            drainMmadNz64<256, true>(V);
        } else {
            // h1's [W1|U1] Cube MMAD was ALREADY launched at end of head64<0> behind h0's RawO + Z-Gate!
            edge<HardEvent::V_MTE1>();
            copy_cbuf_to_ubuf(ptr(Log),    cache(L1_BA  + (p * 2u + 1u) * 1280u), 0, 1, 40, 0, 0);
            copy_cbuf_to_ubuf(ptr(Sc_Tmp), cache(L1_ScV + (2u + p) * 512u),       0, 1, 8,  0, 0);
            edge<HardEvent::MTE1_V>();
            drainMmadNz64<256, true>(V);
        }

        // 3. Split [W|U] -> U_H(T1) + 4-way VGATHER2 W_NZ(T2) -> 1 contiguous 16K burst!
        splitNormWAndU_Nz<HIdx>();
        push(L1_W_NZ, T2, 16384u);

        // 4. Launch WS = W @ S_h OVERLAPPED behind Z MTE2 prefetch + Sc_M/a/b prep + Z sigNeg4H!
        launchMmadNz64<128, 128, false>(L1_W_NZ, L1_StateNZ + (p * 2u + HIdx) * 32768u);
        if (validC < 64) { fill(V, 0.f, 4096); }
        edge<HardEvent::V_MTE2>();
        copy_gm_to_ubuf(ptr(V), plane(32 + hv / 2, rowOff + chunkOff) + (hv & 1u) * 256, 0, validC, 8, 8, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        {
            auto auxB = fp(Aux);
            __VEC_SCOPE__ {
                U nf = 64, nh = 128;
                Mask mf = Reg::UpdateMask<float>(nf), mh = Reg::UpdateMask<half>(nh);
                F su, sw, ss, sws, m, invM, aF, bF, tF; HVec aH2, bH2, tH2;
                Reg::LoadAlign(tF, auxB + (TailH2 - Aux) / 4);
                packBrcH2(tH2, tF, mf, mh);
                Reg::StoreAlign(reinterpret_cast<Halves>(auxB + (VecH - Aux) / 4), tH2, mh);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(su, auxB + (Sc_U - Aux) / 4);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sw, auxB + (Sc_W - Aux) / 4);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(ss, auxB + (scSUb - Aux) / 4);
                Reg::Mul(sws, sw, ss, mf);
                Reg::Max(m, su, sws, mf);
                Reg::Maxs(m, m, 1.e-12f, mf);
                Reg::StoreAlign(auxB + (Sc_M - Aux) / 4, m, mf);
                recF(invM, m, mf);
                Reg::Mul(aF, su, invM, mf);
                Reg::Mul(bF, sws, invM, mf);
                packBrcH2(aH2, aF, mf, mh);
                packBrcH2(bH2, bF, mf, mh);
                auto scHP = reinterpret_cast<Halves>(auxB + (ScH - Aux) / 4);
                Reg::StoreAlign(scHP,       aH2, mh);
                Reg::StoreAlign(scHP + 128u, bH2, mh);
            }
            vectorDone();
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            {
                auto zH = reinterpret_cast<Halves>(ptr(V));
                half hiH = static_cast<half>(10.0f);
                __VEC_SCOPE__ {
                    U nh = 128; Mask mh = Reg::UpdateMask<half>(nh);
                    HVec z0, z1, z2, z3, oneV;
                    Reg::Duplicate(oneV, static_cast<half>(1.0f), mh);
                    #pragma nounroll
                    for (U r = 0u; r < 64u; r += 4u) {
                        Reg::LoadAlign(z0, zH + (r + 0u) * 128u); Reg::LoadAlign(z1, zH + (r + 1u) * 128u);
                        Reg::LoadAlign(z2, zH + (r + 2u) * 128u); Reg::LoadAlign(z3, zH + (r + 3u) * 128u);
                        Reg::Neg(z0, z0, mh); Reg::Neg(z1, z1, mh); Reg::Neg(z2, z2, mh); Reg::Neg(z3, z3, mh);
                        sigNeg4H(z0, z1, z2, z3, oneV, hiH, mh);
                        Reg::StoreAlign(zH + (r + 0u) * 128u, z0, mh); Reg::StoreAlign(zH + (r + 1u) * 128u, z1, mh);
                        Reg::StoreAlign(zH + (r + 2u) * 128u, z2, mh); Reg::StoreAlign(zH + (r + 3u) * 128u, z3, mh);
                    }
                }
                vectorDone();
            }
            drainMmadNz64<128, false>(T0); // T0 = WS_H, T1 = U_H (untouched!)

            // FUSED 1-VF Eff_NZ (4-way VGATHER2 -> T2, 64-cyc push!) + Wt_ND (4-way ND -> V+16K, async copyNz!)
            auto wsH   = reinterpret_cast<Halves>(ptr(T0));
            auto uH    = reinterpret_cast<Halves>(ptr(T1));
            auto vOut  = reinterpret_cast<Halves>(ptr(V));
            auto effNz = reinterpret_cast<Halves>(ptr(T2));
            __VEC_SCOPE__ {
                U nh = 128, nu = 128, nf = 64;
                Mask mh = Reg::UpdateMask<half>(nh), m128 = Reg::UpdateMask<uint16_t>(nu);
                Mask mf = Reg::UpdateMask<float>(nf);
                auto t32   = reinterpret_cast<__ubuf__ uint32_t*>(auxB + (VecH - Aux) / 4);
                auto ab32  = reinterpret_cast<__ubuf__ uint32_t*>(auxB + (ScH - Aux) / 4);
                auto abH   = reinterpret_cast<__ubuf__ uint16_t*>(auxB + (ScH - Aux) / 4);
                auto tSc16 = reinterpret_cast<__ubuf__ uint16_t*>(auxB + (ScInvF - Aux) / 4);
                auto ws16  = reinterpret_cast<__ubuf__ uint16_t*>(wsH);
                HVec aV, bV, tV0, tV1, vu0, vw0, ve0, vt0, vu1, vw1, ve1, vt1, ax, pkE, pkW, rmx, invE, tScH;
                Reg::RegTensor<int16_t> lane, r0, c0, m15, idx;
                Reg::RegTensor<uint32_t> b32;
                Reg::RegTensor<uint16_t> zIdx, brc16, g0, g1, g2, g3;
                Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b32, ab32 + 0u);  aV = (HVec&)b32;
                Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b32, ab32 + 64u); bV = (HVec&)b32;
                Reg::Duplicate(pkE, static_cast<half>(0.f), mh);
                Reg::Duplicate(pkW, static_cast<half>(0.f), mh);
                #pragma nounroll
                for (U r = 0; r < 64u; r += 2u) {
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b32, t32 + r);      tV0 = (HVec&)b32;
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b32, t32 + r + 1u); tV1 = (HVec&)b32;
                    Reg::LoadAlign(vu0, uH + r * 128u);        Reg::LoadAlign(vw0, wsH + r * 128u);
                    Reg::LoadAlign(vu1, uH + (r + 1u) * 128u); Reg::LoadAlign(vw1, wsH + (r + 1u) * 128u);
                    Reg::Mul(vu0, vu0, aV, mh); Reg::Mul(vw0, vw0, bV, mh); Reg::Sub(ve0, vu0, vw0, mh);
                    Reg::Mul(vu1, vu1, aV, mh); Reg::Mul(vw1, vw1, bV, mh); Reg::Sub(ve1, vu1, vw1, mh);
                    Reg::Abs(ax, ve0, mh); Reg::Max(pkE, pkE, ax, mh);
                    Reg::Abs(ax, ve1, mh); Reg::Max(pkE, pkE, ax, mh);
                    Reg::StoreAlign(wsH + r * 128u, ve0, mh);        Reg::Mul(vt0, ve0, tV0, mh);
                    Reg::StoreAlign(wsH + (r + 1u) * 128u, ve1, mh); Reg::Mul(vt1, ve1, tV1, mh);
                    Reg::StoreAlign(vOut + 8192u + r * 128u,        vt0, mh);
                    Reg::StoreAlign(vOut + 8192u + (r + 1u) * 128u, vt1, mh);
                    Reg::Abs(ax, vt0, mh); Reg::Max(pkW, pkW, ax, mh);
                    Reg::Abs(ax, vt1, mh); Reg::Max(pkW, pkW, ax, mh);
                }
                F rmxF, scF, oneF, invF, scM, outSc;
                Reg::Duplicate(zIdx, uint16_t(0), m128);
                Reg::Duplicate(oneF, 1.f, mf);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scM, auxB + (Sc_M - Aux) / 4);

                Reg::Reduce<Reg::ReduceType::MAX>(rmx, pkE, mh);
                Reg::StoreAlign(reinterpret_cast<Halves>(abH), rmx, mh); mem_bar(VST_VLD);
                Reg::Gather(brc16, abH, zIdx, m128); rmx = (HVec&)brc16;
                Reg::Cast<float, half, Even>(rmxF, rmx, mh);
                Reg::Muls(scF, rmxF, 0.0625f, mf); Reg::Maxs(scF, scF, 3.0517578125e-5f, mf);
                Reg::Div(invF, oneF, scF, mf);
                Reg::Mul(outSc, scF, scM, mf); Reg::StoreAlign(auxB + (Sc_Eff - Aux) / 4, outSc, mf);
                Reg::Cast<half, float, PackF32ToF16>(invE, invF, mf);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(reinterpret_cast<Halves>(abH + 64u), invE, mf);

                Reg::Reduce<Reg::ReduceType::MAX>(rmx, pkW, mh);
                Reg::StoreAlign(reinterpret_cast<Halves>(abH), rmx, mh); mem_bar(VST_VLD);
                Reg::Gather(brc16, abH, zIdx, m128); rmx = (HVec&)brc16;
                Reg::Cast<float, half, Even>(rmxF, rmx, mh);
                Reg::Muls(scF, rmxF, 0.0625f, mf); Reg::Maxs(scF, scF, 3.0517578125e-5f, mf);
                Reg::Div(invF, oneF, scF, mf);
                Reg::Mul(outSc, scF, scM, mf); Reg::StoreAlign(auxB + (scWtUb - Aux) / 4, outSc, mf);
                Reg::Cast<half, float, PackF32ToF16>(tScH, invF, mf);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(reinterpret_cast<Halves>(tSc16), tScH, mf);
                mem_bar(VST_VLD);

                Reg::Gather(brc16, abH + 64u, zIdx, m128); invE = (HVec&)brc16;
                Reg::Gather(brc16, tSc16,     zIdx, m128); tScH = (HVec&)brc16;
                // 4a: 4-way interleaved VGATHER2 Eff_NZ -> T2 (64 VGATHER2 + 64-cyc push!)
                Reg::Arange<int16_t>(lane, int16_t(0));
                Reg::ShiftRights(r0, lane, int16_t(4), m128);
                Reg::Duplicate(m15, int16_t(15), m128);
                Reg::And(c0, lane, m15, m128);
                Reg::Muls(r0, r0, int16_t(128), m128);
                Reg::Add(idx, r0, c0, m128);
                #pragma nounroll
                for (U n1 = 0u; n1 < 8u; ++n1) {
                    auto sb = ws16  + n1 * 16u;
                    auto db = effNz + n1 * 1024u;
                    Reg::Gather(g0, sb + 0u * 1024u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Gather(g1, sb + 1u * 1024u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Gather(g2, sb + 2u * 1024u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Gather(g3, sb + 3u * 1024u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Mul(ve0, (HVec&)g0, invE, mh); Reg::Mul(ve1, (HVec&)g1, invE, mh);
                    Reg::Mul(vt0, (HVec&)g2, invE, mh); Reg::Mul(vt1, (HVec&)g3, invE, mh);
                    Reg::StoreAlign(db + 0u, ve0, mh);   Reg::StoreAlign(db + 128u, ve1, mh);
                    Reg::StoreAlign(db + 256u, vt0, mh); Reg::StoreAlign(db + 384u, vt1, mh);
                    Reg::Gather(g0, sb + 4u * 1024u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Gather(g1, sb + 5u * 1024u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Gather(g2, sb + 6u * 1024u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Gather(g3, sb + 7u * 1024u, (Reg::RegTensor<uint16_t>&)idx, m128);
                    Reg::Mul(ve0, (HVec&)g0, invE, mh); Reg::Mul(ve1, (HVec&)g1, invE, mh);
                    Reg::Mul(vt0, (HVec&)g2, invE, mh); Reg::Mul(vt1, (HVec&)g3, invE, mh);
                    Reg::StoreAlign(db + 512u, ve0, mh); Reg::StoreAlign(db + 640u, ve1, mh);
                    Reg::StoreAlign(db + 768u, vt0, mh); Reg::StoreAlign(db + 896u, vt1, mh);
                }
                // 4b: ZERO-VGATHER2 4-way in-place scalar scale Wt -> V[16K..32K) (0 VLD_BRC_B32!)
                HVec x0, x1, x2, x3;
                #pragma nounroll
                for (U r = 0u; r < 64u; r += 4u) {
                    Reg::LoadAlign(x0, vOut + 8192u + (r + 0u) * 128u); Reg::LoadAlign(x1, vOut + 8192u + (r + 1u) * 128u);
                    Reg::LoadAlign(x2, vOut + 8192u + (r + 2u) * 128u); Reg::LoadAlign(x3, vOut + 8192u + (r + 3u) * 128u);
                    Reg::Mul(x0, x0, tScH, mh); Reg::Mul(x1, x1, tScH, mh);
                    Reg::Mul(x2, x2, tScH, mh); Reg::Mul(x3, x3, tScH, mh);
                    Reg::StoreAlign(vOut + 8192u + (r + 0u) * 128u, x0, mh); Reg::StoreAlign(vOut + 8192u + (r + 1u) * 128u, x1, mh);
                    Reg::StoreAlign(vOut + 8192u + (r + 2u) * 128u, x2, mh); Reg::StoreAlign(vOut + 8192u + (r + 3u) * 128u, x3, mh);
                }
            }
            vectorDone();
        }
        // 5. Fast contiguous Eff_NZ push (64 cyc!) -> Overlap Intra || async copyNz(Wt_NZ, ID6) || L1_QS_H (ID3) || Z (ID2) || RawO coeff!
        push(L1_StageB, T2, 16384u);
        launchMmadNz64<64, 128, false>(L1_QK_NZ + HIdx * 8192u, L1_StageB);
        edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
        copyNz64x128(L1_Wt_NZ + HIdx * 16384u, V + 16384u);
        signalPush6();
        edge<HardEvent::V_MTE1>();
        copy_cbuf_to_ubuf(ptr(T1), cache(L1_QS_H + HIdx * 16384u), 0, 1, 512, 0, 0);
        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID3);

        // Compute scale-invariant RawO_H coefficients (1 VF, doubled dH2/aH2 for DIST_BRC_B32!) while Intra completes!
        {
            auto auxB = fp(Aux);
            __VEC_SCOPE__ {
                U nf = 64, nh = 128;
                Mask mf = Reg::UpdateMask<float>(nf), mh = Reg::UpdateMask<half>(nh);
                F scI, sb, scQBase, mR, invMR, aR, dR, dV, epsV; HVec dH2, aH2;
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scI, auxB + (scQkUb - Aux) / 4);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sb,  auxB + (Sc_Eff - Aux) / 4);
                Reg::Mul(scI, scI, sb, mf);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scQBase, auxB + (scSUb - Aux) / 4);
                Reg::Muls(scQBase, scQBase, 1.f / 128.f, mf);
                Reg::Max(mR, scI, scQBase, mf);
                Reg::Maxs(mR, mR, 1.e-12f, mf);
                recF(invMR, mR, mf);
                Reg::Mul(aR, scI, invMR, mf);
                Reg::Mul(dR, scQBase, invMR, mf);
                Reg::LoadAlign(dV, auxB + (D - Aux) / 4);
                Reg::Mul(dV, dV, dR, mf);
                Reg::Mul(epsV, invMR, invMR, mf);
                Reg::Muls(epsV, epsV, 1.e-6f, mf);
                Reg::StoreAlign(auxB + (EpsSc - Aux) / 4, epsV, mf);
                packBrcH2(dH2, dV, mf, mh);
                packBrcH2(aH2, aR, mf, mh);
                Reg::StoreAlign(reinterpret_cast<Halves>(auxB + (VecH - Aux) / 4), dH2, mh);
                Reg::StoreAlign(reinterpret_cast<Halves>(auxB + (ScH - Aux) / 4),  aH2, mh);
            }
            vectorDone();
        }
        drainMmadNz64<128, false>(T0);
        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID3);
        if constexpr (HIdx == 0u) {
            // Overlap h1's [W1|U1] Cube MMAD behind h0's RawO + BlockReduceSum + Z-Gate + BlockReduceMax!
            launchMmadNz64<64, 256, false>(L1_R_NZ + 8192u, L1_StageB1);
        }

        // 6. True 4-row interleaved RawO_H + fast 72-cycle BlockReduceSum (overlaps async copyNz64x128(Wt) on ID6!)
        {
            auto inH = reinterpret_cast<Halves>(ptr(T0));
            auto qsH = reinterpret_cast<Halves>(ptr(T1));
            auto sqP = fp(T2);
            auto d32 = reinterpret_cast<__ubuf__ uint32_t*>(ptr(VecH));
            __VEC_SCOPE__ {
                U nh = 128, nf = 64;
                Mask mh = Reg::UpdateMask<half>(nh), mf = Reg::UpdateMask<float>(nf);
                Reg::RegTensor<uint32_t> b0, b1, b2, b3;
                HVec aV, hi0, hi1, hi2, hi3, hq0, hq1, hq2, hq3;
                F e0, o0, e1, o1, e2, o2, e3, o3, s0, s1, s2, s3;
                Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b0, d32 + 64u); aV = (HVec&)b0;
                #pragma nounroll
                for (U r = 0; r < 64u; r += 4u) {
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b0, d32 + r + 0u);
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b1, d32 + r + 1u);
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b2, d32 + r + 2u);
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b3, d32 + r + 3u);
                    Reg::LoadAlign(hq0, qsH + (r + 0u) * 128u); Reg::LoadAlign(hq1, qsH + (r + 1u) * 128u);
                    Reg::LoadAlign(hq2, qsH + (r + 2u) * 128u); Reg::LoadAlign(hq3, qsH + (r + 3u) * 128u);
                    Reg::LoadAlign(hi0, inH + (r + 0u) * 128u); Reg::LoadAlign(hi1, inH + (r + 1u) * 128u);
                    Reg::LoadAlign(hi2, inH + (r + 2u) * 128u); Reg::LoadAlign(hi3, inH + (r + 3u) * 128u);
                    Reg::Mul(hq0, hq0, (HVec&)b0, mh); Reg::Mul(hq1, hq1, (HVec&)b1, mh);
                    Reg::Mul(hq2, hq2, (HVec&)b2, mh); Reg::Mul(hq3, hq3, (HVec&)b3, mh);
                    Reg::Mula(hq0, hi0, aV, mh); Reg::Mula(hq1, hi1, aV, mh);
                    Reg::Mula(hq2, hi2, aV, mh); Reg::Mula(hq3, hi3, aV, mh);
                    Reg::StoreAlign(inH + (r + 0u) * 128u, hq0, mh); Reg::StoreAlign(inH + (r + 1u) * 128u, hq1, mh);
                    Reg::StoreAlign(inH + (r + 2u) * 128u, hq2, mh); Reg::StoreAlign(inH + (r + 3u) * 128u, hq3, mh);
                    Reg::Cast<float, half, Even>(e0, hq0, mh); Reg::Cast<float, half, Odd>(o0, hq0, mh);
                    Reg::Cast<float, half, Even>(e1, hq1, mh); Reg::Cast<float, half, Odd>(o1, hq1, mh);
                    Reg::Cast<float, half, Even>(e2, hq2, mh); Reg::Cast<float, half, Odd>(o2, hq2, mh);
                    Reg::Cast<float, half, Even>(e3, hq3, mh); Reg::Cast<float, half, Odd>(o3, hq3, mh);
                    Reg::Mul(s0, e0, e0, mf); Reg::Mul(s1, e1, e1, mf); Reg::Mul(s2, e2, e2, mf); Reg::Mul(s3, e3, e3, mf);
                    Reg::Mula(s0, o0, o0, mf); Reg::Mula(s1, o1, o1, mf); Reg::Mula(s2, o2, o2, mf); Reg::Mula(s3, o3, o3, mf);
                    Reg::StoreAlign(sqP + (r + 0u) * 64u, s0, mf); Reg::StoreAlign(sqP + (r + 1u) * 64u, s1, mf);
                    Reg::StoreAlign(sqP + (r + 2u) * 64u, s2, mf); Reg::StoreAlign(sqP + (r + 3u) * 64u, s3, mf);
                }
            }
            vectorDone();
        }
        BlockReduceSum<float>(f(RedTmp), f(T2), 64, 64, 1, 1, 8); vectorDone();
        BlockReduceSum<float>(f(RedOut), f(RedTmp), 8, 64, 1, 1, 8); vectorDone();
        // Wt copyNz64x128 (ID6) is now 100% hidden behind Intra + RawO_H + BlockReduceSum -> launch DUAL KT@Wt behind Z-Gate!
        waitPush6();
        if constexpr (HIdx == 1u) {
            LaunchKtWtDual128(L1_K_NZ + p * 16384u, L1_Wt_NZ);
        }

        // 7. True 4-row interleaved Z-Gate (Z sigmoid precomputed in V behind WS Cube!)
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        if (wireHalf) {
            auto core = reinterpret_cast<Halves>(ptr(P));
            auto midMax = fp(T2), auxB = fp(Aux);
            auto rawH = reinterpret_cast<Halves>(ptr(T0));
            auto zH   = reinterpret_cast<Halves>(ptr(V));
            __VEC_SCOPE__ {
                U nf = 64, nh = 128;
                Mask mf = Reg::UpdateMask<float>(nf), mh = Reg::UpdateMask<half>(nh);
                auto normHP = reinterpret_cast<Halves>(auxB + (NormUbH - Aux) / 4);
                auto ir32   = reinterpret_cast<__ubuf__ uint32_t*>(auxB + (VecH - Aux) / 4);
                auto errP   = auxB + (Health - Aux) / 4;
                Reg::RegTensor<uint32_t> b0, b1, b2, b3;
                HVec z0, z1, z2, z3, x0h, x1h, x2h, x3h, wH, irV;
                F v, rF, ep, bad, chk, e0, o0, e1, o1, f0, f1, f2, f3, ax0, ax1, ax2, ax3;
                Reg::LoadAlign(v, auxB + (RedOut - Aux) / 4);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(ep, auxB + (EpsSc - Aux) / 4);
                Reg::Muls(v, v, 1.f / 128.f, mf);
                Reg::Add(v, v, ep, mf);
                Reg::Sqrt(v, v, mf);
                recF(rF, v, mf);
                Reg::Mins(rF, rF, 65504.f, mf);
                packBrcH2(irV, rF, mf, mh);
                Reg::StoreAlign(reinterpret_cast<Halves>(ir32), irV, mh);
                mem_bar(VST_VLD);

                Reg::LoadAlign(wH, normHP);
                Reg::LoadAlign(bad, errP);
                Reg::Duplicate(chk, 0.f, mf);
                #pragma nounroll
                for (U r = 0; r < 64u; r += 4u) {
                    Reg::LoadAlign(z0, zH + (r + 0u) * 128u); Reg::LoadAlign(z1, zH + (r + 1u) * 128u);
                    Reg::LoadAlign(z2, zH + (r + 2u) * 128u); Reg::LoadAlign(z3, zH + (r + 3u) * 128u);
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b0, ir32 + r + 0u);
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b1, ir32 + r + 1u);
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b2, ir32 + r + 2u);
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b3, ir32 + r + 3u);
                    Reg::LoadAlign(x0h, rawH + (r + 0u) * 128u); Reg::LoadAlign(x1h, rawH + (r + 1u) * 128u);
                    Reg::LoadAlign(x2h, rawH + (r + 2u) * 128u); Reg::LoadAlign(x3h, rawH + (r + 3u) * 128u);

                    Reg::Mul(z0, z0, (HVec&)b0, mh); Reg::Mul(z1, z1, (HVec&)b1, mh);
                    Reg::Mul(z2, z2, (HVec&)b2, mh); Reg::Mul(z3, z3, (HVec&)b3, mh);
                    Reg::Mul(x0h, x0h, wH, mh);      Reg::Mul(x1h, x1h, wH, mh);
                    Reg::Mul(x2h, x2h, wH, mh);      Reg::Mul(x3h, x3h, wH, mh);
                    Reg::Mul(x0h, x0h, z0, mh);      Reg::Mul(x1h, x1h, z1, mh);
                    Reg::Mul(x2h, x2h, z2, mh);      Reg::Mul(x3h, x3h, z3, mh);

                    Reg::Cast<float, half, Even>(e0, x0h, mh); Reg::Cast<float, half, Odd>(o0, x0h, mh);
                    Reg::Cast<float, half, Even>(e1, x1h, mh); Reg::Cast<float, half, Odd>(o1, x1h, mh);
                    Reg::Interleave(f0, f1, e0, o0); Reg::Interleave(f2, f3, e1, o1);
                    Reg::StoreAlign(core + (r + 0u) * 128u, x0h, mh);
                    Reg::StoreAlign(core + (r + 1u) * 128u, x1h, mh);
                    Reg::Abs(ax0, f0, mf); Reg::Abs(ax1, f1, mf); Reg::Abs(ax2, f2, mf); Reg::Abs(ax3, f3, mf);
                    Reg::Max(ax0, ax0, ax1, mf); Reg::Max(ax2, ax2, ax3, mf);
                    Reg::StoreAlign(midMax + (r + 0u) * 64u, ax0, mf); Reg::StoreAlign(midMax + (r + 1u) * 64u, ax2, mf);
                    Reg::Max(chk, chk, ax0, mf); Reg::Max(chk, chk, ax2, mf);

                    Reg::Cast<float, half, Even>(e0, x2h, mh); Reg::Cast<float, half, Odd>(o0, x2h, mh);
                    Reg::Cast<float, half, Even>(e1, x3h, mh); Reg::Cast<float, half, Odd>(o1, x3h, mh);
                    Reg::Interleave(f0, f1, e0, o0); Reg::Interleave(f2, f3, e1, o1);
                    Reg::StoreAlign(core + (r + 2u) * 128u, x2h, mh);
                    Reg::StoreAlign(core + (r + 3u) * 128u, x3h, mh);
                    Reg::Abs(ax0, f0, mf); Reg::Abs(ax1, f1, mf); Reg::Abs(ax2, f2, mf); Reg::Abs(ax3, f3, mf);
                    Reg::Max(ax0, ax0, ax1, mf); Reg::Max(ax2, ax2, ax3, mf);
                    Reg::StoreAlign(midMax + (r + 2u) * 64u, ax0, mf); Reg::StoreAlign(midMax + (r + 3u) * 64u, ax2, mf);
                    Reg::Max(chk, chk, ax0, mf); Reg::Max(chk, chk, ax2, mf);
                }
                finiteCheck(chk, bad, mf);
                Reg::StoreAlign(errP, bad, mf);
            }
            vectorDone();
        } else {
            auto core = fp(P), midMax = fp(T2), auxB = fp(Aux);
            auto rawH = reinterpret_cast<Halves>(ptr(T0));
            auto zH   = reinterpret_cast<Halves>(ptr(V));
            __VEC_SCOPE__ {
                U nf = 64, nh = 128;
                Mask mf = Reg::UpdateMask<float>(nf), mh = Reg::UpdateMask<half>(nh);
                auto normHP = reinterpret_cast<Halves>(auxB + (NormUbH - Aux) / 4);
                auto ir32   = reinterpret_cast<__ubuf__ uint32_t*>(auxB + (VecH - Aux) / 4);
                auto errP   = auxB + (Health - Aux) / 4;
                Reg::RegTensor<uint32_t> b0, b1, b2, b3;
                HVec z0, z1, z2, z3, x0h, x1h, x2h, x3h, wH, irV;
                F v, rF, ep, bad, chk, e0, o0, e1, o1, f0, f1, f2, f3, ax0, ax1, ax2, ax3;
                Reg::LoadAlign(v, auxB + (RedOut - Aux) / 4);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(ep, auxB + (EpsSc - Aux) / 4);
                Reg::Muls(v, v, 1.f / 128.f, mf);
                Reg::Add(v, v, ep, mf);
                Reg::Sqrt(v, v, mf);
                recF(rF, v, mf);
                Reg::Mins(rF, rF, 65504.f, mf);
                packBrcH2(irV, rF, mf, mh);
                Reg::StoreAlign(reinterpret_cast<Halves>(ir32), irV, mh);
                mem_bar(VST_VLD);

                Reg::LoadAlign(wH, normHP);
                Reg::LoadAlign(bad, errP);
                Reg::Duplicate(chk, 0.f, mf);
                #pragma nounroll
                for (U r = 0; r < 64u; r += 4u) {
                    Reg::LoadAlign(z0, zH + (r + 0u) * 128u); Reg::LoadAlign(z1, zH + (r + 1u) * 128u);
                    Reg::LoadAlign(z2, zH + (r + 2u) * 128u); Reg::LoadAlign(z3, zH + (r + 3u) * 128u);

                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b0, ir32 + r + 0u);
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b1, ir32 + r + 1u);
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b2, ir32 + r + 2u);
                    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b3, ir32 + r + 3u);
                    Reg::LoadAlign(x0h, rawH + (r + 0u) * 128u); Reg::LoadAlign(x1h, rawH + (r + 1u) * 128u);
                    Reg::LoadAlign(x2h, rawH + (r + 2u) * 128u); Reg::LoadAlign(x3h, rawH + (r + 3u) * 128u);

                    Reg::Mul(z0, z0, (HVec&)b0, mh); Reg::Mul(z1, z1, (HVec&)b1, mh);
                    Reg::Mul(z2, z2, (HVec&)b2, mh); Reg::Mul(z3, z3, (HVec&)b3, mh);
                    Reg::Mul(x0h, x0h, wH, mh);      Reg::Mul(x1h, x1h, wH, mh);
                    Reg::Mul(x2h, x2h, wH, mh);      Reg::Mul(x3h, x3h, wH, mh);
                    Reg::Mul(x0h, x0h, z0, mh);      Reg::Mul(x1h, x1h, z1, mh);
                    Reg::Mul(x2h, x2h, z2, mh);      Reg::Mul(x3h, x3h, z3, mh);

                    Reg::Cast<float, half, Even>(e0, x0h, mh); Reg::Cast<float, half, Odd>(o0, x0h, mh);
                    Reg::Cast<float, half, Even>(e1, x1h, mh); Reg::Cast<float, half, Odd>(o1, x1h, mh);
                    Reg::Interleave(f0, f1, e0, o0); Reg::Interleave(f2, f3, e1, o1);
                    Reg::StoreAlign(core + (r + 0u) * 128u, f0, mf); Reg::StoreAlign(core + (r + 0u) * 128u + 64u, f1, mf);
                    Reg::StoreAlign(core + (r + 1u) * 128u, f2, mf); Reg::StoreAlign(core + (r + 1u) * 128u + 64u, f3, mf);
                    Reg::Abs(ax0, f0, mf); Reg::Abs(ax1, f1, mf); Reg::Abs(ax2, f2, mf); Reg::Abs(ax3, f3, mf);
                    Reg::Max(ax0, ax0, ax1, mf); Reg::Max(ax2, ax2, ax3, mf);
                    Reg::StoreAlign(midMax + (r + 0u) * 64u, ax0, mf); Reg::StoreAlign(midMax + (r + 1u) * 64u, ax2, mf);
                    Reg::Max(chk, chk, ax0, mf); Reg::Max(chk, chk, ax2, mf);

                    Reg::Cast<float, half, Even>(e0, x2h, mh); Reg::Cast<float, half, Odd>(o0, x2h, mh);
                    Reg::Cast<float, half, Even>(e1, x3h, mh); Reg::Cast<float, half, Odd>(o1, x3h, mh);
                    Reg::Interleave(f0, f1, e0, o0); Reg::Interleave(f2, f3, e1, o1);
                    Reg::StoreAlign(core + (r + 2u) * 128u, f0, mf); Reg::StoreAlign(core + (r + 2u) * 128u + 64u, f1, mf);
                    Reg::StoreAlign(core + (r + 3u) * 128u, f2, mf); Reg::StoreAlign(core + (r + 3u) * 128u + 64u, f3, mf);
                    Reg::Abs(ax0, f0, mf); Reg::Abs(ax1, f1, mf); Reg::Abs(ax2, f2, mf); Reg::Abs(ax3, f3, mf);
                    Reg::Max(ax0, ax0, ax1, mf); Reg::Max(ax2, ax2, ax3, mf);
                    Reg::StoreAlign(midMax + (r + 2u) * 64u, ax0, mf); Reg::StoreAlign(midMax + (r + 3u) * 64u, ax2, mf);
                    Reg::Max(chk, chk, ax0, mf); Reg::Max(chk, chk, ax2, mf);
                }
                finiteCheck(chk, bad, mf);
                Reg::StoreAlign(errP, bad, mf);
            }
            vectorDone();
        }
        // Async MTE3 Gated write-out (overlaps behind 72-cycle BlockReduceMax + RowMaxUb + next head!)
        edge<HardEvent::V_MTE3>();
        if (wireHalf) {
            copy_ubuf_to_gm(work + Gated + ((hv / 2 * 4096 + rowOff + chunkOff) * 256 + (hv % 2) * 128) * 2,
                            ptr(P), 0, validC, 8, 0, 8);
        } else {
            copy_ubuf_to_gm(output(Gated, hv, rowOff + chunkOff), ptr(P), 0, validC, 16, 0, 16);
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);

        BlockReduceMax<float>(f(RedTmp), f(T2), 64, 64, 1, 1, 8); vectorDone();
        BlockReduceMax<float>(f(RedOut), f(RedTmp), 8, 64, 1, 1, 8); vectorDone();
        Max(f(RowMaxUb), f(RowMaxUb), f(RedOut), 64); vectorDone();
    }

    template<bool DoRenorm>
    __aicore__ inline void stateUpdateHead(U hIdx, U scSO, U lO, U wO) {
        auto stH  = reinterpret_cast<Halves>(ptr(P));
        auto nxt0 = reinterpret_cast<__ubuf__ uint16_t*>(ptr(V))  + hIdx * 128u;
        auto nxt1 = reinterpret_cast<__ubuf__ uint16_t*>(ptr(T0)) + hIdx * 128u;
        auto auxB = fp(Aux);
        __VEC_SCOPE__ {
            U nh = 128, nu = 128, nf = 64;
            Mask mh = Reg::UpdateMask<half>(nh), m128 = Reg::UpdateMask<uint16_t>(nu), mf = Reg::UpdateMask<float>(nf);
            auto cfgF    = auxB + (ScInvF - Aux) / 4u;
            auto scTmp16 = reinterpret_cast<__ubuf__ uint16_t*>(auxB + (ScH - Aux) / 4u);
            F scS, lV, wV, aF, bF, bLim, mF, invM, aN, bN;
            HVec aNH, bNH, shv;
            Reg::RegTensor<uint16_t> g16, zIdx, brc16;
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scS, auxB + scSO);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(lV,  auxB + lO);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(wV,  auxB + wO);
            Reg::Mul(aF, lV, scS, mf);
            Reg::Muls(bF, wV, 1.f / 16.f, mf);
            if constexpr (DoRenorm) {
                Reg::Max(mF, aF, bF, mf);
            } else {
                Reg::Muls(bLim, bF, 4.f, mf);
                Reg::Max(mF, aF, bLim, mf);
            }
            Reg::Maxs(mF, mF, 1.e-12f, mf);
            recF(invM, mF, mf);
            Reg::Mul(aN, aF, invM, mf);
            Reg::Mul(bN, bF, invM, mf);
            if constexpr (!DoRenorm) {
                Reg::StoreAlign(cfgF + 192u, mF, mf);
            }
            packBrcH2(aNH, aN, mf, mh);
            packBrcH2(bNH, bN, mf, mh);

            Reg::RegTensor<int16_t> lane, kLoc, n0, m15, idx;
            Reg::Arange<int16_t>(lane, int16_t(0));
            Reg::ShiftRights(kLoc, lane, int16_t(4), m128);
            Reg::Duplicate(m15, int16_t(15), m128);
            Reg::And(n0, lane, m15, m128);
            Reg::Muls(kLoc, kLoc, int16_t(256), m128);
            Reg::Add(idx, kLoc, n0, m128);
            if constexpr (DoRenorm) {
                HVec shv0, shv1, shv2, shv3, ax0, ax1, ax2, ax3, pk0, pk1, rmxH, invH, h0, h1, h2, h3;
                Reg::RegTensor<uint16_t> g0, g1, g2, g3;
                F rmxF, scF, oneF, invF, outF;
                Reg::Duplicate(pk0, static_cast<half>(0.f), mh);
                Reg::Duplicate(pk1, static_cast<half>(0.f), mh);
                #pragma nounroll
                for (U n1 = 0; n1 < 8u; ++n1) {
                    auto stB0 = stH  + n1 * 2048u;
                    auto stB1 = stB0 + 1024u;
                    auto n0B  = nxt0 + n1 * 16u;
                    auto n1B  = nxt1 + n1 * 16u;
                    #define SU_K4(SB, NB, K0, K1, K2, K3, PKA, PKB) { \
                        Reg::LoadAlign(shv0, (SB) + (K0) * 128u); Reg::LoadAlign(shv1, (SB) + (K1) * 128u); \
                        Reg::LoadAlign(shv2, (SB) + (K2) * 128u); Reg::LoadAlign(shv3, (SB) + (K3) * 128u); \
                        Reg::Gather(g0, (NB) + (K0) * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128); \
                        Reg::Gather(g1, (NB) + (K1) * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128); \
                        Reg::Gather(g2, (NB) + (K2) * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128); \
                        Reg::Gather(g3, (NB) + (K3) * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128); \
                        Reg::Mul(shv0, shv0, aNH, mh); Reg::Mul(shv1, shv1, aNH, mh); \
                        Reg::Mul(shv2, shv2, aNH, mh); Reg::Mul(shv3, shv3, aNH, mh); \
                        Reg::Mula(shv0, (HVec&)g0, bNH, mh); Reg::Mula(shv1, (HVec&)g1, bNH, mh); \
                        Reg::Mula(shv2, (HVec&)g2, bNH, mh); Reg::Mula(shv3, (HVec&)g3, bNH, mh); \
                        Reg::StoreAlign((SB) + (K0) * 128u, shv0, mh); Reg::StoreAlign((SB) + (K1) * 128u, shv1, mh); \
                        Reg::StoreAlign((SB) + (K2) * 128u, shv2, mh); Reg::StoreAlign((SB) + (K3) * 128u, shv3, mh); \
                        Reg::Abs(ax0, shv0, mh); Reg::Abs(ax1, shv1, mh); Reg::Abs(ax2, shv2, mh); Reg::Abs(ax3, shv3, mh); \
                        Reg::Max((PKA), (PKA), ax0, mh); Reg::Max((PKB), (PKB), ax1, mh); \
                        Reg::Max((PKA), (PKA), ax2, mh); Reg::Max((PKB), (PKB), ax3, mh); \
                    }
                    SU_K4(stB0, n0B, 0u, 1u, 2u, 3u, pk0, pk1);
                    SU_K4(stB0, n0B, 4u, 5u, 6u, 7u, pk0, pk1);
                    SU_K4(stB1, n1B, 0u, 1u, 2u, 3u, pk0, pk1);
                    SU_K4(stB1, n1B, 4u, 5u, 6u, 7u, pk0, pk1);
                    #undef SU_K4
                }
                Reg::Max(pk0, pk0, pk1, mh);
                Reg::Reduce<Reg::ReduceType::MAX>(rmxH, pk0, mh);
                Reg::StoreAlign(reinterpret_cast<Halves>(scTmp16), rmxH, mh);
                mem_bar(VST_VLD);
                Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(rmxH, reinterpret_cast<Halves>(scTmp16));
                Reg::Cast<float, half, Even>(rmxF, rmxH, mh);
                Reg::Muls(scF, rmxF, 0.0625f, mf);
                Reg::Maxs(scF, scF, 3.0517578125e-5f, mf);
                Reg::Duplicate(oneF, 1.f, mf);
                Reg::Div(invF, oneF, scF, mf);
                Reg::Mul(outF, scF, mF, mf);
                Reg::StoreAlign(cfgF + 192u, outF, mf);
                packBrcH2(invH, invF, mf, mh);
                #pragma nounroll
                for (U i = 0; i < 16384u; i += 512u) {
                    Reg::LoadAlign(h0, stH + i + 0u);   Reg::LoadAlign(h1, stH + i + 128u);
                    Reg::LoadAlign(h2, stH + i + 256u); Reg::LoadAlign(h3, stH + i + 384u);
                    Reg::Mul(h0, h0, invH, mh);         Reg::Mul(h1, h1, invH, mh);
                    Reg::Mul(h2, h2, invH, mh);         Reg::Mul(h3, h3, invH, mh);
                    Reg::StoreAlign(stH + i + 0u, h0, mh);   Reg::StoreAlign(stH + i + 128u, h1, mh);
                    Reg::StoreAlign(stH + i + 256u, h2, mh); Reg::StoreAlign(stH + i + 384u, h3, mh);
                }
            } else {
                // Fast periodic-skip path — 4-way register interleaved (hides VLDI + VGATHER2 + VMUL + VMULA!)
                HVec shv0, shv1, shv2, shv3;
                Reg::RegTensor<uint16_t> g0, g1, g2, g3;
                #pragma nounroll
                for (U n1 = 0; n1 < 8u; ++n1) {
                    auto stB0 = stH  + n1 * 2048u;
                    auto stB1 = stB0 + 1024u;
                    auto n0B  = nxt0 + n1 * 16u;
                    auto n1B  = nxt1 + n1 * 16u;
                    #define SUF_K4(SB, NB, K0, K1, K2, K3) { \
                        Reg::LoadAlign(shv0, (SB) + (K0) * 128u); Reg::LoadAlign(shv1, (SB) + (K1) * 128u); \
                        Reg::LoadAlign(shv2, (SB) + (K2) * 128u); Reg::LoadAlign(shv3, (SB) + (K3) * 128u); \
                        Reg::Gather(g0, (NB) + (K0) * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128); \
                        Reg::Gather(g1, (NB) + (K1) * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128); \
                        Reg::Gather(g2, (NB) + (K2) * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128); \
                        Reg::Gather(g3, (NB) + (K3) * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128); \
                        Reg::Mul(shv0, shv0, aNH, mh); Reg::Mul(shv1, shv1, aNH, mh); \
                        Reg::Mul(shv2, shv2, aNH, mh); Reg::Mul(shv3, shv3, aNH, mh); \
                        Reg::Mula(shv0, (HVec&)g0, bNH, mh); Reg::Mula(shv1, (HVec&)g1, bNH, mh); \
                        Reg::Mula(shv2, (HVec&)g2, bNH, mh); Reg::Mula(shv3, (HVec&)g3, bNH, mh); \
                        Reg::StoreAlign((SB) + (K0) * 128u, shv0, mh); Reg::StoreAlign((SB) + (K1) * 128u, shv1, mh); \
                        Reg::StoreAlign((SB) + (K2) * 128u, shv2, mh); Reg::StoreAlign((SB) + (K3) * 128u, shv3, mh); \
                    }
                    SUF_K4(stB0, n0B, 0u, 1u, 2u, 3u);
                    SUF_K4(stB0, n0B, 4u, 5u, 6u, 7u);
                    SUF_K4(stB1, n1B, 0u, 1u, 2u, 3u);
                    SUF_K4(stB1, n1B, 4u, 5u, 6u, 7u);
                    #undef SUF_K4
                }
            }
        }
        vectorDone();
    }

    __aicore__ inline void pairChunk64Pre(U g, U p, U chunkOff, U validC) {
        const U hq = 2u * g + p;

        // 1. T1 ALREADY holds [KKRawH; QKRawH] (overlapped behind prepGroupBA for p=0 or StateUpd(p=0) for p=1!)
        edge<HardEvent::V_MTE1>();
        copy_cbuf_to_ubuf(ptr(Sc_S0),  cache(L1_ScState + p * 512u),                0, 1, 16, 0, 0);
        copy_cbuf_to_ubuf(ptr(Last0),  cache(L1_BA + (p * 2u + 0u) * 1280u + 512u), 0, 1, 8,  0, 0);
        copy_cbuf_to_ubuf(ptr(Last1),  cache(L1_BA + (p * 2u + 1u) * 1280u + 512u), 0, 1, 8,  0, 0);
        copy_cbuf_to_ubuf(ptr(Log),    cache(L1_BA + (p * 2u + 0u) * 1280u),        0, 1, 40, 0, 0);
        copy_cbuf_to_ubuf(ptr(RedTmp), cache(L1_BA + (p * 2u + 1u) * 1280u),        0, 1, 40, 0, 0);
        copy_cbuf_to_ubuf(ptr(ScInvF), cache(L1_TabH),                              0, 1, 24, 0, 0);
        edge<HardEvent::MTE1_V>();

        // 2. Launch MERGED N=256 QS = Q_NZ @ [S0_NZ|S1_NZ] OVERLAPPED behind Dual-Head FP16 Solve!
        launchMmadNz64<128, 256, false>(L1_Q_NZ + p * 16384u, L1_StateNZ + p * 65536u);
        solvePair64H(p, validC);

        // 3. Per-head WY + Output Gate (h1 launches DUAL KT@Wt behind RawO+Z-Gate!)
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
        head64<0u>(hq,       p, L1_VLo + p * 16384u, chunkOff, validC);
        head64<1u>(hq + 16u, p, L1_VHi + p * 16384u, chunkOff, validC);

        // 4a. Drain DUAL KT@Wt -> V, T0
        DrainKtWtDual128(V, T0);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }

    __aicore__ inline void stateUpdatePair(U p, bool doRenorm) {
        // 4b. MERGED DUAL-128 State Update in 128-wide FP16 FRACTAL_NZ (periodic renorm!)
        for (U hIdx = 0; hIdx < 2u; ++hIdx) {
            const U stL1   = L1_StateNZ + (p * 2u + hIdx) * 32768u;
            const U scSO   = (((hIdx == 0u) ? Sc_S0 : Sc_S1) - Aux) / 4u;
            const U lO     = (((hIdx == 0u) ? Last0 : Last1) - Aux) / 4u;
            const U wO     = (((hIdx == 0u) ? Sc_Wt0 : Sc_Wt1) - Aux) / 4u;
            pull(P, stL1, 32768u);
            if (doRenorm) stateUpdateHead<true>(hIdx, scSO, lO, wO);
            else          stateUpdateHead<false>(hIdx, scSO, lO, wO);
            edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
            copy_ubuf_to_cbuf(cache(stL1), ptr(P), 0, 1, 1024, 0, 0);
            copy_ubuf_to_cbuf(cache(L1_ScState + (p * 2u + hIdx) * 256u), ptr(ScInvF + 768u), 0, 1, 8, 0, 0);
            edge<HardEvent::MTE3_MTE1>(); edge<HardEvent::MTE3_V>();
        }
    }

    __aicore__ __attribute__((noinline)) void recurrence() {
        read(Ssm, ssm, 256); verify(Ssm, 64); push(L1_Ssm, Ssm, 256);
        read(T0, ssm + 256 + 131072, 512); verify(T0, 128);
        Cast(h(NormUbH), f(T0), RoundMode::CAST_RINT, 128); vectorDone();
        push(L1_NormH, NormUbH, 256);
        // Build 3x128 half index tables [j0H, row0H, col32H] ONCE into L1_TabH (768 B)!
        {
            auto tabI = reinterpret_cast<__ubuf__ int32_t*>(ptr(T0));
            __VEC_SCOPE__ {
                U nf = 64; Mask mf = Reg::UpdateMask<float>(nf);
                I lane, zI, oI, c32;
                Reg::Arange<int32_t>(lane, 0);
                Reg::Duplicate(zI, 0, mf); Reg::Duplicate(oI, 1, mf);
                Reg::ShiftRights(c32, lane, int16_t(1), mf);
                Reg::StoreAlign(tabI + 0,   lane, mf); Reg::StoreAlign(tabI + 64,  lane, mf);
                Reg::StoreAlign(tabI + 128, zI,   mf); Reg::StoreAlign(tabI + 192, oI,   mf);
                Reg::StoreAlign(tabI + 256, c32,  mf); Reg::StoreAlign(tabI + 320, c32,  mf);
            }
            vectorDone();
            Cast(f(T1), ub.ReinterpretCast<int32_t>()[T0 / 4], RoundMode::CAST_NONE, 384u); vectorDone();
            Cast(h(T0), f(T1), RoundMode::CAST_RINT, 384u); vectorDone();
            push(L1_TabH, T0, 768u);
        }
        fill(T0, 1.e-6f, 64);
        for (U chunkOff = 0; chunkOff < padded; chunkOff += 64) push(L1_RowMax + chunkOff * 4, T0, 256);

        for (U g = gLo; g != gHi; ++g) {
            const U pIds[4] = {g, 8 + g, 16 + g, 24 + g};
            for (U pi = 0; pi < 4; ++pi) {
                read(T0, ssm + 256 + pIds[pi] * 1024, 1024, 4, 31744); verify(T0, 1024);
                Cast(h(T1), f(T0), RoundMode::CAST_RINT, 1024); vectorDone();
                push(L1_FiltH + pi * 2048, T1, 2048);
                if (start) ring<false>(pIds[pi], start - 3, 3, T0); else fill(T0, 0, 768);
                Cast(h(T1), f(T0), RoundMode::CAST_RINT, 768); vectorDone();
                push(L1_Ring + pi * 2048, T1, 1536);
            }
            auto bank0 = history + 24576 * 4 + g * 65536;
            if (start) {
                for (U idx = 0; idx < 4; ++idx) {
                    auto gmS = bank0 + ((idx >> 1u) + ((idx & 1u) * 16u)) * 32768u;
                    read(V, gmS, 32768u);
                    swapZnNz128<false>(P, V);
                    scaledHalfH<16384u>(P, Sc_S0, 0u, 1.f);
                    push(L1_StateNZ + idx * 32768u, P, 32768u);
                    push(L1_ScState + idx * 256u, Sc_S0, 256u);
                }
            } else {
                fill(P, 0, 8192);
                fill(Sc_S0, 1.f, 64);
                for (U idx = 0; idx < 4; ++idx) {
                    push(L1_StateNZ + idx * 32768u, P, 32768u);
                    push(L1_ScState + idx * 256u, Sc_S0, 256u);
                }
            }

            // Prime chunk 0 raw planes (128 KiB) + BA (16 KiB) into L1_PrefRaw / L1_PrefBA!
            edge<HardEvent::MTE1_MTE2>();
            const U v0 = valid < 64u ? valid : 64u;
            prefetchConvRawL1(0u, g,       0u, v0);
            prefetchConvRawL1(1u, 8u + g,  0u, v0);
            prefetchConvRawL1(2u, 16u + g, 0u, v0);
            prefetchConvRawL1(3u, 24u + g, 0u, v0);
            prefetchBAL1(0u, v0);
            SetFlag<HardEvent::MTE2_MTE1>(6);

            const U validEnd = ((valid + 63u) / 64u) * 64u;
            for (U chunkOff = 0; chunkOff < validEnd; chunkOff += 64u) {
                const U validC = valid - chunkOff < 64u ? valid - chunkOff : 64u;
                const U nxtOff = (chunkOff + 64u < valid) ? (chunkOff + 64u) : chunkOff;
                const U nxtV   = valid - nxtOff < 64u ? valid - nxtOff : 64u;
                const bool doRenorm = ((chunkOff & 448u) == 448u) || (chunkOff + 64u >= valid);
                const int64_t tc0 = GetSystemCycle();
                WaitFlag<HardEvent::MTE2_MTE1>(6);
                convGroupChunk(g, validC);
                convTicks += GetSystemCycle() - tc0;
                edge<HardEvent::MTE1_MTE2>();
                // convGroupChunk already ran prepGroupBA + overlapped p=0 KKQK -> T1! Pull NormUbH & RowMaxUb once/chunk!
                edge<HardEvent::V_MTE1>();
                copy_cbuf_to_ubuf(ptr(NormUbH),  cache(L1_NormH),                 0, 1, 8, 0, 0);
                copy_cbuf_to_ubuf(ptr(RowMaxUb), cache(L1_RowMax + chunkOff * 4), 0, 1, 8, 0, 0);
                edge<HardEvent::MTE1_V>();
                // Overlap ALL next-chunk raw planes + BA L1 prefetch across BOTH Pair 0 & Pair 1!
                prefetchConvRawL1(0u, g,       nxtOff, nxtV);
                prefetchConvRawL1(1u, 8u + g,  nxtOff, nxtV);
                prefetchConvRawL1(2u, 16u + g, nxtOff, nxtV);
                prefetchConvRawL1(3u, 24u + g, nxtOff, nxtV);
                prefetchBAL1(nxtOff, nxtV);
                SetFlag<HardEvent::MTE2_MTE1>(6);
                pairChunk64Pre(g, 0u, chunkOff, validC);
                launchMmadKKQK128(L1_K_NZ + 16384u, L1_Q_NZ + 16384u);
                stateUpdatePair(0u, doRenorm);
                drainMmadKKQK128(T1);
                pairChunk64Pre(g, 1u, chunkOff, validC);
                stateUpdatePair(1u, doRenorm);
                push(L1_RowMax + chunkOff * 4, RowMaxUb, 256);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(6);

            for (U idx = 0; idx < 4; ++idx) {
                auto gmS = bank0 + ((idx >> 1u) + ((idx & 1u) * 16u)) * 32768u;
                pull(P, L1_StateNZ + idx * 32768u, 32768u);
                pull(Sc_S0, L1_ScState + idx * 256u, 256u);
                swapZnNz128<true>(V, P, Sc_S0);
                write(gmS, V, 32768u);
            }
            const U keep = valid < 3 ? valid : 3;
            for (U pi = 0; pi < 4; ++pi) {
                pull(T1, L1_Ring + pi * 2048, 1536);
                Cast(f(T0), h(T1), RoundMode::CAST_NONE, 768); vectorDone();
                ring<true>(pIds[pi], start + valid - keep, keep, T0 + (3 - keep) * 1024);
            }
        }
        edge<HardEvent::MTE3_MTE2>();

        if (flags == 4u) {
            for (U chunkOff = 0; chunkOff < padded; chunkOff += 64) {
                pull(T0, L1_RowMax + chunkOff * 4, 256);
                write(work + RowMaxOut + (rowOff + chunkOff) * 4, T0, 256);
            }
        }
    }

    __aicore__ inline void packGatedSlot(U inUb, U outUb, U invUb, GM_ADDR dstGm) {
        constexpr U tmpH = 64 * KiB, code = 80 * KiB;
        auto x = fp(inUb), invS = fp(invUb);
        auto hOut = reinterpret_cast<Halves>(ptr(tmpH));
        __VEC_SCOPE__ {
            U n = 64; Mask m = Reg::UpdateMask<float>(n);
            F sc0, sc1, sc2, sc3, v0, v1, v2, v3, v4, v5, v6, v7;
            HVec h0, h1, h2, h3, h4, h5, h6, h7;
            #pragma nounroll
            for (U r = 0; r < 64u; r += 4u) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sc0, invS + r + 0u);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sc1, invS + r + 1u);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sc2, invS + r + 2u);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(sc3, invS + r + 3u);
                Reg::LoadAlign(v0, x + r * 128u + 0u);
                Reg::LoadAlign(v1, x + r * 128u + 64u);
                Reg::LoadAlign(v2, x + r * 128u + 128u);
                Reg::LoadAlign(v3, x + r * 128u + 192u);
                Reg::LoadAlign(v4, x + r * 128u + 256u);
                Reg::LoadAlign(v5, x + r * 128u + 320u);
                Reg::LoadAlign(v6, x + r * 128u + 384u);
                Reg::LoadAlign(v7, x + r * 128u + 448u);
                Reg::Mul(v0, v0, sc0, m); Reg::Mul(v1, v1, sc0, m);
                Reg::Mul(v2, v2, sc1, m); Reg::Mul(v3, v3, sc1, m);
                Reg::Mul(v4, v4, sc2, m); Reg::Mul(v5, v5, sc2, m);
                Reg::Mul(v6, v6, sc3, m); Reg::Mul(v7, v7, sc3, m);
                Reg::Maxs(v0, v0, -127.f, m); Reg::Maxs(v1, v1, -127.f, m);
                Reg::Maxs(v2, v2, -127.f, m); Reg::Maxs(v3, v3, -127.f, m);
                Reg::Maxs(v4, v4, -127.f, m); Reg::Maxs(v5, v5, -127.f, m);
                Reg::Maxs(v6, v6, -127.f, m); Reg::Maxs(v7, v7, -127.f, m);
                Reg::Mins(v0, v0, 127.f, m); Reg::Mins(v1, v1, 127.f, m);
                Reg::Mins(v2, v2, 127.f, m); Reg::Mins(v3, v3, 127.f, m);
                Reg::Mins(v4, v4, 127.f, m); Reg::Mins(v5, v5, 127.f, m);
                Reg::Mins(v6, v6, 127.f, m); Reg::Mins(v7, v7, 127.f, m);
                Reg::Cast<half, float, PackF32ToF16>(h0, v0, m);
                Reg::Cast<half, float, PackF32ToF16>(h1, v1, m);
                Reg::Cast<half, float, PackF32ToF16>(h2, v2, m);
                Reg::Cast<half, float, PackF32ToF16>(h3, v3, m);
                Reg::Cast<half, float, PackF32ToF16>(h4, v4, m);
                Reg::Cast<half, float, PackF32ToF16>(h5, v5, m);
                Reg::Cast<half, float, PackF32ToF16>(h6, v6, m);
                Reg::Cast<half, float, PackF32ToF16>(h7, v7, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hOut + r * 128u + 0u,   h0, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hOut + r * 128u + 64u,  h1, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hOut + r * 128u + 128u, h2, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hOut + r * 128u + 192u, h3, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hOut + r * 128u + 256u, h4, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hOut + r * 128u + 320u, h5, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hOut + r * 128u + 384u, h6, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(hOut + r * 128u + 448u, h7, m);
            }
        }
        vectorDone();
        Cast(ub.ReinterpretCast<int8_t>()[code], h(tmpH), RoundMode::CAST_RINT, 8192u); vectorDone();
        auto input = reinterpret_cast<__ubuf__ U*>(ptr(code));
        auto packed = reinterpret_cast<__ubuf__ U*>(ptr(outUb));
        __VEC_SCOPE__ {
            U n = 64; Mask m = Reg::UpdateMask<U>(n);
            I idx; strip(idx, 64, m);
            Index g0, g1, g2, g3;
            #pragma nounroll
            for (U b = 0; b < 8u; ++b) {
                U srcB = (b % 4u) * 512u + (b / 4u) * 32u;
                U dstB = (b % 4u) * 64u + (b / 4u) * 1024u;
                Reg::Gather(g0, input + srcB + 0u,  (Index&)idx, m);
                Reg::Gather(g1, input + srcB + 8u,  (Index&)idx, m);
                Reg::Gather(g2, input + srcB + 16u, (Index&)idx, m);
                Reg::Gather(g3, input + srcB + 24u, (Index&)idx, m);
                Reg::StoreAlign(packed + dstB + 0u,   g0, m);
                Reg::StoreAlign(packed + dstB + 256u, g1, m);
                Reg::StoreAlign(packed + dstB + 512u, g2, m);
                Reg::StoreAlign(packed + dstB + 768u, g3, m);
            }
        }
        vectorDone();
        edge<HardEvent::V_MTE3>();
        copy_ubuf_to_gm(dstGm, ptr(outUb), 0, 8, 32, 0, 96);
    }

    __aicore__ __attribute__((noinline)) void gatedA8() {
        constexpr U in0 = 0, in1 = 32 * KiB, out0 = 88 * KiB, out1 = 96 * KiB;
        constexpr U invBrc = 104 * KiB, scale = 106 * KiB, invSc = 107 * KiB, peak = 108 * KiB;
        fill(peak, 127.f, 64);
        for (U chunkOff = 0; chunkOff < padded; chunkOff += 64) {
            if (chunkOff >= valid) continue;
            const U validC = valid - chunkOff < 64 ? valid - chunkOff : 64;
            const U m = rowOff + chunkOff;
            pull(invSc, L1_RowMax + chunkOff * 4, 256);
            Div(f(scale), f(invSc), f(peak), 64); vectorDone();
            write(work + Scales + m * 4, scale, 256);
            Div(f(invSc), f(peak), f(invSc), 64); vectorDone();
            {
                auto s = fp(invSc), d = fp(invBrc);
                __VEC_SCOPE__ {
                    U fN = 64; Mask full = Reg::UpdateMask<float>(fN);
                    F vv, q0, q1; Reg::LoadAlign(vv, s);
                    Reg::Interleave(q0, q1, vv, vv);
                    Reg::StoreAlign(d, q0, full); Reg::StoreAlign(d + 64u, q1, full);
                }
                vectorDone();
            }
            const U n0 = validC < 32u ? validC : 32u, n1 = validC - n0;

            // Ping-pong contiguous dual-head MTE2 (in0/in1, ID2/ID3) || PIPE_V pack || async MTE3 (out0/out1, ID4/ID5)!
            if (validC < 64) { fill(in0, 0, 8192); fill(in1, 0, 8192); }
            edge<HardEvent::V_MTE2>();
            copy_gm_to_ubuf(ptr(in0), output(Gated, 0u, m), 0, 1, n0 * 32u, 0, 0);
            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);

            for (U hv = 0; hv < 32u; hv += 2u) {
                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                if (n1) copy_gm_to_ubuf(ptr(in1), output(Gated, hv, m + 32u), 0, 1, n1 * 32u, 0, 0);
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                U idx0 = (hv / 4u * 32u + m / 128u) * 65536u + (hv % 4u) * 16384u + (m % 128u) * 32u;
                packGatedSlot(in0, out0, invBrc, work + A8 + idx0);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);

                wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
                if (hv + 2u < 32u) {
                    copy_gm_to_ubuf(ptr(in0), output(Gated, hv + 2u, m), 0, 1, n0 * 32u, 0, 0);
                }
                set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
                wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                packGatedSlot(in1, out1, invBrc + 256u, work + A8 + idx0 + 1024u);
                set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
                set_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
                wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID3);
            }
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
        }
        edge<HardEvent::MTE3_MTE2>();
    }
