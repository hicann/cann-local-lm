    template<bool Commit> __aicore__ inline void ring(U planeId,U pos,U rows,U buf) {
        U room=3-pos%3, first=rows<room ? rows : room;
        auto base=history+planeId*1024;
        if constexpr (Commit) {
            write(base+pos%3*32768,buf,1024,first,31744);
            if (first<rows) write(base,buf+first*1024,1024,rows-first,31744);
        } else {
            read(buf,base+pos%3*32768,1024,first,31744);
            if (first<rows) read(buf+first*1024,base,1024,rows-first,31744);
        }
    }

    __aicore__ inline void signalPush6() {
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
    }

    __aicore__ inline void waitPush6() {
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID6);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
    }

    template<bool T = true>
    __aicore__ inline void signalPush4() {
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID4);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }

    template<bool T = true>
    __aicore__ inline void waitPush4() {
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID4);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID4);
    }

    template<bool T = true>
    __aicore__ inline void signalPush5() {
        set_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    }

    template<bool T = true>
    __aicore__ inline void waitPush5() {
        wait_flag(PIPE_MTE3, PIPE_MTE1, EVENT_ID5);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
    }

    // Hardware MTE3 ND -> FRACTAL_NZ DMA helper (used ONLY where 100% async overlapped: Conv & Wt!)
    __aicore__ inline void copyNz64x128(U l1Dst, U ubSrc) {
        for (U n1 = 0; n1 < 8u; ++n1) {
            copy_ubuf_to_cbuf(cache(l1Dst + n1 * 2048u), ptr(ubSrc + n1 * 32u), 0, 64, 1, 7, 0);
        }
    }

    // Fused dual FRACTAL_NZ(64,128) row-scale for BK(T0, BDH) + BV(T1, BetaH * invScV) — 4-way interleaved (2 captures!)
    template<bool UseRedTmp = false>
    __aicore__ inline void rowMulPairNz128() {
        auto t0 = reinterpret_cast<Halves>(ptr(T0));
        auto auxB = reinterpret_cast<__ubuf__ uint16_t*>(ptr(Aux));
        __VEC_SCOPE__ {
            U nh = 128, nu = 128;
            Mask mh = Reg::UpdateMask<half>(nh), m128 = Reg::UpdateMask<uint16_t>(nu);
            constexpr U bdhOff  = UseRedTmp ? ((RedTmp + 896u - Aux) / 2u) : ((BDH   - Aux) / 2u);
            constexpr U betaOff = UseRedTmp ? ((RedTmp + 768u - Aux) / 2u) : ((BetaH - Aux) / 2u);
            auto bdh16  = auxB + bdhOff;
            auto beta16 = auxB + betaOff;
            auto invVHP = reinterpret_cast<Halves>(auxB + (ScH - Aux) / 2u);
            auto t1 = t0 + 8192u;
            Reg::RegTensor<int16_t> lane, rBase, rLoc;
            Reg::RegTensor<uint16_t> g0, g1, g2, g3, g4, g5, g6, g7;
            HVec s0, s1, s2, s3, s4, s5, s6, s7, v0, v1, v2, v3;
            Reg::Arange<int16_t>(lane, int16_t(0));
            Reg::ShiftRights(rBase, lane, int16_t(4), m128);
            rLoc = rBase;
            Reg::Gather(g0, bdh16, (Reg::RegTensor<uint16_t>&)rLoc, m128); s0 = (HVec&)g0; Reg::Adds(rLoc, rLoc, int16_t(8), m128);
            Reg::Gather(g1, bdh16, (Reg::RegTensor<uint16_t>&)rLoc, m128); s1 = (HVec&)g1; Reg::Adds(rLoc, rLoc, int16_t(8), m128);
            Reg::Gather(g2, bdh16, (Reg::RegTensor<uint16_t>&)rLoc, m128); s2 = (HVec&)g2; Reg::Adds(rLoc, rLoc, int16_t(8), m128);
            Reg::Gather(g3, bdh16, (Reg::RegTensor<uint16_t>&)rLoc, m128); s3 = (HVec&)g3; Reg::Adds(rLoc, rLoc, int16_t(8), m128);
            Reg::Gather(g4, bdh16, (Reg::RegTensor<uint16_t>&)rLoc, m128); s4 = (HVec&)g4; Reg::Adds(rLoc, rLoc, int16_t(8), m128);
            Reg::Gather(g5, bdh16, (Reg::RegTensor<uint16_t>&)rLoc, m128); s5 = (HVec&)g5; Reg::Adds(rLoc, rLoc, int16_t(8), m128);
            Reg::Gather(g6, bdh16, (Reg::RegTensor<uint16_t>&)rLoc, m128); s6 = (HVec&)g6; Reg::Adds(rLoc, rLoc, int16_t(8), m128);
            Reg::Gather(g7, bdh16, (Reg::RegTensor<uint16_t>&)rLoc, m128); s7 = (HVec&)g7;
            #pragma nounroll
            for (U c = 0; c < 8u; ++c) {
                auto p = t0 + c * 1024u;
                Reg::LoadAlign(v0, p + 0u);   Reg::LoadAlign(v1, p + 128u); Reg::LoadAlign(v2, p + 256u); Reg::LoadAlign(v3, p + 384u);
                Reg::Mul(v0, v0, s0, mh);     Reg::Mul(v1, v1, s1, mh);     Reg::Mul(v2, v2, s2, mh);     Reg::Mul(v3, v3, s3, mh);
                Reg::StoreAlign(p + 0u, v0, mh); Reg::StoreAlign(p + 128u, v1, mh); Reg::StoreAlign(p + 256u, v2, mh); Reg::StoreAlign(p + 384u, v3, mh);
                Reg::LoadAlign(v0, p + 512u); Reg::LoadAlign(v1, p + 640u); Reg::LoadAlign(v2, p + 768u); Reg::LoadAlign(v3, p + 896u);
                Reg::Mul(v0, v0, s4, mh);     Reg::Mul(v1, v1, s5, mh);     Reg::Mul(v2, v2, s6, mh);     Reg::Mul(v3, v3, s7, mh);
                Reg::StoreAlign(p + 512u, v0, mh); Reg::StoreAlign(p + 640u, v1, mh); Reg::StoreAlign(p + 768u, v2, mh); Reg::StoreAlign(p + 896u, v3, mh);
            }
            Reg::LoadAlign(v0, invVHP);
            rLoc = rBase;
            Reg::Gather(g0, beta16, (Reg::RegTensor<uint16_t>&)rLoc, m128); Reg::Mul(s0, (HVec&)g0, v0, mh); Reg::Adds(rLoc, rLoc, int16_t(8), m128);
            Reg::Gather(g1, beta16, (Reg::RegTensor<uint16_t>&)rLoc, m128); Reg::Mul(s1, (HVec&)g1, v0, mh); Reg::Adds(rLoc, rLoc, int16_t(8), m128);
            Reg::Gather(g2, beta16, (Reg::RegTensor<uint16_t>&)rLoc, m128); Reg::Mul(s2, (HVec&)g2, v0, mh); Reg::Adds(rLoc, rLoc, int16_t(8), m128);
            Reg::Gather(g3, beta16, (Reg::RegTensor<uint16_t>&)rLoc, m128); Reg::Mul(s3, (HVec&)g3, v0, mh); Reg::Adds(rLoc, rLoc, int16_t(8), m128);
            Reg::Gather(g4, beta16, (Reg::RegTensor<uint16_t>&)rLoc, m128); Reg::Mul(s4, (HVec&)g4, v0, mh); Reg::Adds(rLoc, rLoc, int16_t(8), m128);
            Reg::Gather(g5, beta16, (Reg::RegTensor<uint16_t>&)rLoc, m128); Reg::Mul(s5, (HVec&)g5, v0, mh); Reg::Adds(rLoc, rLoc, int16_t(8), m128);
            Reg::Gather(g6, beta16, (Reg::RegTensor<uint16_t>&)rLoc, m128); Reg::Mul(s6, (HVec&)g6, v0, mh); Reg::Adds(rLoc, rLoc, int16_t(8), m128);
            Reg::Gather(g7, beta16, (Reg::RegTensor<uint16_t>&)rLoc, m128); Reg::Mul(s7, (HVec&)g7, v0, mh);
            #pragma nounroll
            for (U c = 0; c < 8u; ++c) {
                auto p = t1 + c * 1024u;
                Reg::LoadAlign(v0, p + 0u);   Reg::LoadAlign(v1, p + 128u); Reg::LoadAlign(v2, p + 256u); Reg::LoadAlign(v3, p + 384u);
                Reg::Mul(v0, v0, s0, mh);     Reg::Mul(v1, v1, s1, mh);     Reg::Mul(v2, v2, s2, mh);     Reg::Mul(v3, v3, s3, mh);
                Reg::StoreAlign(p + 0u, v0, mh); Reg::StoreAlign(p + 128u, v1, mh); Reg::StoreAlign(p + 256u, v2, mh); Reg::StoreAlign(p + 384u, v3, mh);
                Reg::LoadAlign(v0, p + 512u); Reg::LoadAlign(v1, p + 640u); Reg::LoadAlign(v2, p + 768u); Reg::LoadAlign(v3, p + 896u);
                Reg::Mul(v0, v0, s4, mh);     Reg::Mul(v1, v1, s5, mh);     Reg::Mul(v2, v2, s6, mh);     Reg::Mul(v3, v3, s7, mh);
                Reg::StoreAlign(p + 512u, v0, mh); Reg::StoreAlign(p + 640u, v1, mh); Reg::StoreAlign(p + 768u, v2, mh); Reg::StoreAlign(p + 896u, v3, mh);
            }
        }
        vectorDone();
    }

    // 128-lane VGATHER2.b16 involution: FRACTAL_ZN [8(k1),8(n1),16(n0),16(k0)] <-> FRACTAL_NZ [8(n1),8(k1),16(k0),16(n0)]
    template<bool ApplyScale>
    __aicore__ inline void swapZnNz128(U dstUb, U srcUb, U scFUb = 0u) {
        if constexpr (ApplyScale) {
            Cast(h(ScH), f(scFUb), RoundMode::CAST_RINT, 64); vectorDone();
        }
        auto src = reinterpret_cast<__ubuf__ uint16_t*>(ptr(srcUb));
        auto dst = reinterpret_cast<__ubuf__ uint16_t*>(ptr(dstUb));
        auto sc16 = reinterpret_cast<__ubuf__ uint16_t*>(ptr(ScH));
        __VEC_SCOPE__ {
            U nu = 128, nh = 128; Mask m128 = Reg::UpdateMask<uint16_t>(nu), mh = Reg::UpdateMask<half>(nh);
            Reg::RegTensor<int16_t> lane, row, col, m15, idx0, idx1;
            Reg::RegTensor<uint16_t> v0, v1, zIdx, gSc;
            HVec scV;
            Reg::Arange<int16_t>(lane, int16_t(0));
            Reg::ShiftRights(row, lane, int16_t(4), m128);
            Reg::Duplicate(m15, int16_t(15), m128);
            Reg::And(col, lane, m15, m128);
            Reg::Muls(col, col, int16_t(16), m128);
            Reg::Add(idx0, col, row, m128);
            Reg::Adds(idx1, idx0, int16_t(8), m128);
            if constexpr (ApplyScale) {
                Reg::Duplicate(zIdx, uint16_t(0), m128);
                Reg::Gather(gSc, sc16, zIdx, m128);
                scV = (HVec&)gSc;
            }
            #pragma nounroll
            for (U o = 0; o < 8u; ++o) {
                #pragma nounroll
                for (U i = 0; i < 8u; ++i) {
                    Reg::Gather(v0, src + i * 2048u + o * 256u, (Reg::RegTensor<uint16_t>&)idx0, m128);
                    Reg::Gather(v1, src + i * 2048u + o * 256u, (Reg::RegTensor<uint16_t>&)idx1, m128);
                    if constexpr (ApplyScale) {
                        HVec h0 = (HVec&)v0, h1 = (HVec&)v1;
                        Reg::Mul(h0, h0, scV, mh); Reg::Mul(h1, h1, scV, mh);
                        Reg::StoreAlign(reinterpret_cast<Halves>(dst) + o * 2048u + i * 256u,       h0, mh);
                        Reg::StoreAlign(reinterpret_cast<Halves>(dst) + o * 2048u + i * 256u + 128, h1, mh);
                    } else {
                        Reg::StoreAlign(dst + o * 2048u + i * 256u,       v0, m128);
                        Reg::StoreAlign(dst + o * 2048u + i * 256u + 128, v1, m128);
                    }
                }
            }
        }
        vectorDone();
    }

    // 1-VF exact FP32 reciprocal 128-wide FP16 homogeneous scaling (0 recH2 inaccuracy, 0 2nd VF!)
    template<U elements, bool HasPrev = false>
    __aicore__ inline void scaledHalfH(U ubH, U scOutF, U prevScF = 0u, float prevFactor = 1.f) {
        auto data = reinterpret_cast<Halves>(ptr(ubH));
        auto scOut = fp(scOutF);
        auto scTmp16 = reinterpret_cast<__ubuf__ uint16_t*>(ptr(ScH));
        auto prevP = fp(HasPrev ? prevScF : Sc_Tmp);
        __VEC_SCOPE__ {
            U nh = 128, nu = 128, nf = 64;
            Mask mh = Reg::UpdateMask<half>(nh), m128 = Reg::UpdateMask<uint16_t>(nu), mf = Reg::UpdateMask<float>(nf);
            HVec x0, x1, ax0, ax1, pk0, pk1, rmxH, invH;
            Reg::RegTensor<uint16_t> zIdx, brc16;
            Reg::Duplicate(pk0, static_cast<half>(0.f), mh);
            Reg::Duplicate(pk1, static_cast<half>(0.f), mh);
            #pragma nounroll
            for (U i = 0; i < elements; i += 256) {
                Reg::LoadAlign(x0, data + i);
                Reg::LoadAlign(x1, data + i + 128);
                Reg::Abs(ax0, x0, mh); Reg::Max(pk0, pk0, ax0, mh);
                Reg::Abs(ax1, x1, mh); Reg::Max(pk1, pk1, ax1, mh);
            }
            Reg::Max(pk0, pk0, pk1, mh);
            Reg::Reduce<Reg::ReduceType::MAX>(rmxH, pk0, mh);
            Reg::StoreAlign(reinterpret_cast<Halves>(scTmp16), rmxH, mh);
            mem_bar(VST_VLD);
            Reg::Duplicate(zIdx, uint16_t(0), m128);
            Reg::Gather(brc16, scTmp16, zIdx, m128);
            rmxH = (HVec&)brc16;
            F rmxF, scF, oneF, invF, outF, prevF;
            Reg::Cast<float, half, Even>(rmxF, rmxH, mh);
            Reg::Muls(scF, rmxF, 0.0625f, mf);
            Reg::Maxs(scF, scF, 3.0517578125e-5f, mf);
            Reg::Duplicate(oneF, 1.f, mf);
            Reg::Div(invF, oneF, scF, mf);
            Reg::Muls(outF, scF, prevFactor, mf);
            if constexpr (HasPrev) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(prevF, prevP);
                Reg::Mul(outF, outF, prevF, mf);
            }
            Reg::StoreAlign(scOut, outF, mf);
            Reg::Cast<half, float, PackF32ToF16>(invH, invF, mf);
            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(reinterpret_cast<Halves>(scTmp16), invH, mf);
            mem_bar(VST_VLD);
            Reg::Gather(brc16, scTmp16, zIdx, m128);
            invH = (HVec&)brc16;
            half lo = static_cast<half>(-16.f), hi = static_cast<half>(16.f);
            #pragma nounroll
            for (U i = 0; i < elements; i += 256) {
                Reg::LoadAlign(x0, data + i);
                Reg::LoadAlign(x1, data + i + 128);
                Reg::Mul(x0, x0, invH, mh); Reg::Maxs(x0, x0, lo, mh); Reg::Mins(x0, x0, hi, mh);
                Reg::Mul(x1, x1, invH, mh); Reg::Maxs(x1, x1, lo, mh); Reg::Mins(x1, x1, hi, mh);
                Reg::StoreAlign(data + i, x0, mh);
                Reg::StoreAlign(data + i + 128, x1, mh);
            }
        }
        vectorDone();
    }

    // Split [W|U] (V, 64x256 ND) -> U_H(T1) + 4-way interleaved VGATHER2 W_NZ(T2) + fused Sc_W & Sc_U!
    // Pushed via 1 contiguous 16K burst (64 cyc vs ~1000 cyc sync copyNz!)
    template<U HIdx>
    __aicore__ inline void splitNormWAndU_Nz() {
        constexpr U scRUb = (HIdx == 0u) ? Sc_R0 : Sc_R1;
        auto vP    = reinterpret_cast<Halves>(ptr(V));
        auto uOut  = reinterpret_cast<Halves>(ptr(T1));
        auto wNz   = reinterpret_cast<Halves>(ptr(T2));
        auto auxB  = fp(Aux);
        __VEC_SCOPE__ {
            U nh = 128, nu = 128, nf = 64;
            Mask mh = Reg::UpdateMask<half>(nh), m128 = Reg::UpdateMask<uint16_t>(nu), mf = Reg::UpdateMask<float>(nf);
            auto scTmp16 = reinterpret_cast<__ubuf__ uint16_t*>(auxB + (ScH - Aux) / 4);
            auto v16     = reinterpret_cast<__ubuf__ uint16_t*>(vP);
            HVec w0, w1, u0, u1, ax0, ax1, pk0, pk1, rmxH, invH;
            Reg::RegTensor<int16_t> lane, r0, c0, m15, idx;
            Reg::RegTensor<uint16_t> zIdx, brc16, g0, g1, g2, g3;
            Reg::Duplicate(pk0, static_cast<half>(0.f), mh);
            Reg::Duplicate(pk1, static_cast<half>(0.f), mh);
            #pragma nounroll
            for (U r = 0; r < 64u; r += 2u) {
                Reg::LoadAlign(w0, vP + r * 256u + 0u);
                Reg::LoadAlign(u0, vP + r * 256u + 128u);
                Reg::LoadAlign(w1, vP + (r + 1u) * 256u + 0u);
                Reg::LoadAlign(u1, vP + (r + 1u) * 256u + 128u);
                Reg::Abs(ax0, w0, mh); Reg::Max(pk0, pk0, ax0, mh);
                Reg::Abs(ax1, w1, mh); Reg::Max(pk1, pk1, ax1, mh);
                Reg::StoreAlign(uOut + r * 128u,        u0, mh);
                Reg::StoreAlign(uOut + (r + 1u) * 128u, u1, mh);
            }
            Reg::Max(pk0, pk0, pk1, mh);
            Reg::Reduce<Reg::ReduceType::MAX>(rmxH, pk0, mh);
            Reg::StoreAlign(reinterpret_cast<Halves>(scTmp16), rmxH, mh);
            mem_bar(VST_VLD);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(rmxH, reinterpret_cast<Halves>(scTmp16));
            F rmxF, scF, oneF, invF, outF, prevF, tmpF, scUF;
            Reg::Cast<float, half, Even>(rmxF, rmxH, mh);
            Reg::Muls(scF, rmxF, 0.0625f, mf);
            Reg::Maxs(scF, scF, 3.0517578125e-5f, mf);
            Reg::Duplicate(oneF, 1.f, mf);
            Reg::Div(invF, oneF, scF, mf);
            Reg::Muls(outF, scF, 1.f / 16.f, mf);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(prevF, auxB + (scRUb - Aux) / 4);
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(tmpF,  auxB + (Sc_Tmp - Aux) / 4);
            Reg::Mul(outF, outF, prevF, mf);
            Reg::Mul(scUF, prevF, tmpF, mf);
            Reg::StoreAlign(auxB + (Sc_W - Aux) / 4, outF, mf);
            Reg::StoreAlign(auxB + (Sc_U - Aux) / 4, scUF, mf);
            packBrcH2(invH, invF, mf, mh);

            Reg::Arange<int16_t>(lane, int16_t(0));
            Reg::ShiftRights(r0, lane, int16_t(4), m128);
            Reg::Duplicate(m15, int16_t(15), m128);
            Reg::And(c0, lane, m15, m128);
            Reg::Muls(r0, r0, int16_t(256), m128);
            Reg::Add(idx, r0, c0, m128);
            #pragma nounroll
            for (U n1 = 0; n1 < 8u; ++n1) {
                auto sb = v16 + n1 * 16u;
                auto db = wNz + n1 * 1024u;
                Reg::Gather(g0, sb + 0u * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128);
                Reg::Gather(g1, sb + 1u * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128);
                Reg::Gather(g2, sb + 2u * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128);
                Reg::Gather(g3, sb + 3u * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128);
                Reg::Mul(w0, (HVec&)g0, invH, mh); Reg::Mul(w1, (HVec&)g1, invH, mh);
                Reg::Mul(u0, (HVec&)g2, invH, mh); Reg::Mul(u1, (HVec&)g3, invH, mh);
                Reg::StoreAlign(db + 0u, w0, mh);   Reg::StoreAlign(db + 128u, w1, mh);
                Reg::StoreAlign(db + 256u, u0, mh); Reg::StoreAlign(db + 384u, u1, mh);
                Reg::Gather(g0, sb + 4u * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128);
                Reg::Gather(g1, sb + 5u * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128);
                Reg::Gather(g2, sb + 6u * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128);
                Reg::Gather(g3, sb + 7u * 2048u, (Reg::RegTensor<uint16_t>&)idx, m128);
                Reg::Mul(w0, (HVec&)g0, invH, mh); Reg::Mul(w1, (HVec&)g1, invH, mh);
                Reg::Mul(u0, (HVec&)g2, invH, mh); Reg::Mul(u1, (HVec&)g3, invH, mh);
                Reg::StoreAlign(db + 512u, w0, mh); Reg::StoreAlign(db + 640u, w1, mh);
                Reg::StoreAlign(db + 768u, u0, mh); Reg::StoreAlign(db + 896u, u1, mh);
            }
        }
        vectorDone();
    }

    // =========================================================================
    // 1. Wave-5 Conv1d: 4-row sliding window + BlockReduceSum (72 cyc!) +
    //    all-async Band-0/Band-1 L1 pushes + async BA prefetch overlapping VHi!
    // =========================================================================
    __aicore__ inline void tapsWindowH(U rawUb, U filtUb, U band, U sqUb) {
        auto input  = reinterpret_cast<Halves>(ptr(rawUb)) + 128 * band;
        auto filter = reinterpret_cast<Halves>(ptr(filtUb)) + 128 * band;
        auto out    = reinterpret_cast<Halves>(ptr(ConvOut0));
        auto sqOut  = fp(sqUb);
        half hi = static_cast<half>(11.0f), oneH = static_cast<half>(1.0f);
        __VEC_SCOPE__ {
            U nh = 128, nf = 64;
            Mask mh = Reg::UpdateMask<half>(nh), mf = Reg::UpdateMask<float>(nf);
            HVec w0, w1, w2, w3, x0, x1, x2, x3, x4, x5, x6;
            HVec a0, a1, a2, a3, g0, g1, g2, g3;
            Reg::LoadAlign(w0, filter + 0 * 256);
            Reg::LoadAlign(w1, filter + 1 * 256);
            Reg::LoadAlign(w2, filter + 2 * 256);
            Reg::LoadAlign(w3, filter + 3 * 256);
            Reg::LoadAlign(x0, input + 0 * 256);
            Reg::LoadAlign(x1, input + 1 * 256);
            Reg::LoadAlign(x2, input + 2 * 256);
            #pragma nounroll
            for (U t = 0; t < 64u; t += 8u) {
                HVec x7, x8, x9, x10, a4, a5, a6, a7, g4, g5, g6, g7;
                Reg::LoadAlign(x3, input + (t + 3u) * 256u);
                Reg::LoadAlign(x4, input + (t + 4u) * 256u);
                Reg::LoadAlign(x5, input + (t + 5u) * 256u);
                Reg::LoadAlign(x6, input + (t + 6u) * 256u);
                Reg::LoadAlign(x7, input + (t + 7u) * 256u);
                Reg::LoadAlign(x8, input + (t + 8u) * 256u);
                Reg::LoadAlign(x9, input + (t + 9u) * 256u);
                Reg::LoadAlign(x10, input + (t + 10u) * 256u);
                Reg::Mul(a0, x0, w0, mh); Reg::Mula(a0, x1, w1, mh); Reg::Mula(a0, x2, w2, mh); Reg::Mula(a0, x3, w3, mh);
                Reg::Mul(a1, x1, w0, mh); Reg::Mula(a1, x2, w1, mh); Reg::Mula(a1, x3, w2, mh); Reg::Mula(a1, x4, w3, mh);
                Reg::Mul(a2, x2, w0, mh); Reg::Mula(a2, x3, w1, mh); Reg::Mula(a2, x4, w2, mh); Reg::Mula(a2, x5, w3, mh);
                Reg::Mul(a3, x3, w0, mh); Reg::Mula(a3, x4, w1, mh); Reg::Mula(a3, x5, w2, mh); Reg::Mula(a3, x6, w3, mh);
                Reg::Mul(a4, x4, w0, mh); Reg::Mula(a4, x5, w1, mh); Reg::Mula(a4, x6, w2, mh); Reg::Mula(a4, x7, w3, mh);
                Reg::Mul(a5, x5, w0, mh); Reg::Mula(a5, x6, w1, mh); Reg::Mula(a5, x7, w2, mh); Reg::Mula(a5, x8, w3, mh);
                Reg::Mul(a6, x6, w0, mh); Reg::Mula(a6, x7, w1, mh); Reg::Mula(a6, x8, w2, mh); Reg::Mula(a6, x9, w3, mh);
                Reg::Mul(a7, x7, w0, mh); Reg::Mula(a7, x8, w1, mh); Reg::Mula(a7, x9, w2, mh); Reg::Mula(a7, x10, w3, mh);
                silu4H(g0, g1, g2, g3, a0, a1, a2, a3, hi, oneH, mh);
                silu4H(g4, g5, g6, g7, a4, a5, a6, a7, hi, oneH, mh);
                {
                    Reg::StoreAlign(out + (t + 0u) * 128u, g0, mh);
                    Reg::StoreAlign(out + (t + 1u) * 128u, g1, mh);
                    Reg::StoreAlign(out + (t + 2u) * 128u, g2, mh);
                    Reg::StoreAlign(out + (t + 3u) * 128u, g3, mh);

                    F e0, o0, e1, o1, e2, o2, e3, o3, s0, s1, s2, s3;
                    Reg::Cast<float, half, Even>(e0, g0, mh); Reg::Cast<float, half, Odd>(o0, g0, mh);
                    Reg::Cast<float, half, Even>(e1, g1, mh); Reg::Cast<float, half, Odd>(o1, g1, mh);
                    Reg::Cast<float, half, Even>(e2, g2, mh); Reg::Cast<float, half, Odd>(o2, g2, mh);
                    Reg::Cast<float, half, Even>(e3, g3, mh); Reg::Cast<float, half, Odd>(o3, g3, mh);
                    Reg::Mul(s0, e0, e0, mf); Reg::Mul(s1, e1, e1, mf); Reg::Mul(s2, e2, e2, mf); Reg::Mul(s3, e3, e3, mf);
                    Reg::Mula(s0, o0, o0, mf); Reg::Mula(s1, o1, o1, mf); Reg::Mula(s2, o2, o2, mf); Reg::Mula(s3, o3, o3, mf);
                    Reg::StoreAlign(sqOut + (t + 0u) * 64u, s0, mf);
                    Reg::StoreAlign(sqOut + (t + 1u) * 64u, s1, mf);
                    Reg::StoreAlign(sqOut + (t + 2u) * 64u, s2, mf);
                    Reg::StoreAlign(sqOut + (t + 3u) * 64u, s3, mf);
                }
                {
                    Reg::StoreAlign(out + (t + 4u) * 128u, g4, mh);
                    Reg::StoreAlign(out + (t + 5u) * 128u, g5, mh);
                    Reg::StoreAlign(out + (t + 6u) * 128u, g6, mh);
                    Reg::StoreAlign(out + (t + 7u) * 128u, g7, mh);

                    F e0, o0, e1, o1, e2, o2, e3, o3, s0, s1, s2, s3;
                    Reg::Cast<float, half, Even>(e0, g4, mh); Reg::Cast<float, half, Odd>(o0, g4, mh);
                    Reg::Cast<float, half, Even>(e1, g5, mh); Reg::Cast<float, half, Odd>(o1, g5, mh);
                    Reg::Cast<float, half, Even>(e2, g6, mh); Reg::Cast<float, half, Odd>(o2, g6, mh);
                    Reg::Cast<float, half, Even>(e3, g7, mh); Reg::Cast<float, half, Odd>(o3, g7, mh);
                    Reg::Mul(s0, e0, e0, mf); Reg::Mul(s1, e1, e1, mf); Reg::Mul(s2, e2, e2, mf); Reg::Mul(s3, e3, e3, mf);
                    Reg::Mula(s0, o0, o0, mf); Reg::Mula(s1, o1, o1, mf); Reg::Mula(s2, o2, o2, mf); Reg::Mula(s3, o3, o3, mf);
                    Reg::StoreAlign(sqOut + (t + 4u) * 64u, s0, mf);
                    Reg::StoreAlign(sqOut + (t + 5u) * 64u, s1, mf);
                    Reg::StoreAlign(sqOut + (t + 6u) * 64u, s2, mf);
                    Reg::StoreAlign(sqOut + (t + 7u) * 64u, s3, mf);
                }
                x0 = x8; x1 = x9; x2 = x10;
            }
        }
        vectorDone();
    }

    // ZERO-VGATHER2 4-way interleaved ND row-scale for Q/K (MTE3 copyNz64x128 converts ND->FRACTAL_NZ overlapped!)
    __aicore__ inline void normAndScaleNd64(U sqUb, U redUb, float scaleNum, U dstUb, U invUb) {
        BlockReduceSum<float>(f(redUb),        f(sqUb),  64, 64, 1, 1, 8); vectorDone();
        BlockReduceSum<float>(f(redUb + 2048), f(redUb), 8,  64, 1, 1, 8); vectorDone();
        auto src    = reinterpret_cast<Halves>(ptr(ConvOut0));
        auto rs     = fp(redUb + 2048);
        auto invOut = reinterpret_cast<Halves>(ptr(invUb));
        auto dst    = reinterpret_cast<Halves>(ptr(dstUb));
        __VEC_SCOPE__ {
            U nf = 64, nh = 128;
            Mask mf = Reg::UpdateMask<float>(nf), mh = Reg::UpdateMask<half>(nh);
            F vf, rf, num; HVec irH2, x0, x1, x2, x3;
            Reg::RegTensor<uint32_t> b0, b1, b2, b3;
            Reg::LoadAlign(vf, rs);
            Reg::Adds(vf, vf, 1.e-6f, mf);
            Reg::Sqrt(vf, vf, mf);
            recF(rf, vf, mf);
            Reg::Duplicate(num, scaleNum, mf);
            Reg::Mul(rf, rf, num, mf);
            packBrcH2(irH2, rf, mf, mh);
            Reg::StoreAlign(invOut, irH2, mh);
            mem_bar(VST_VLD);
            auto s32 = reinterpret_cast<__ubuf__ uint32_t*>(invOut);
            #pragma nounroll
            for (U r = 0; r < 64u; r += 4u) {
                Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b0, s32 + r + 0u);
                Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b1, s32 + r + 1u);
                Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b2, s32 + r + 2u);
                Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B32>(b3, s32 + r + 3u);
                Reg::LoadAlign(x0, src + (r + 0u) * 128u); Reg::LoadAlign(x1, src + (r + 1u) * 128u);
                Reg::LoadAlign(x2, src + (r + 2u) * 128u); Reg::LoadAlign(x3, src + (r + 3u) * 128u);
                Reg::Mul(x0, x0, (HVec&)b0, mh); Reg::Mul(x1, x1, (HVec&)b1, mh);
                Reg::Mul(x2, x2, (HVec&)b2, mh); Reg::Mul(x3, x3, (HVec&)b3, mh);
                Reg::StoreAlign(dst + (r + 0u) * 128u, x0, mh); Reg::StoreAlign(dst + (r + 1u) * 128u, x1, mh);
                Reg::StoreAlign(dst + (r + 2u) * 128u, x2, mh); Reg::StoreAlign(dst + (r + 3u) * 128u, x3, mh);
            }
        }
        vectorDone();
    }

    // Single-pass Conv1d + SiLU + [scF(256B)|invH(256B)] for VLo/VHi (Pass 2 fused into rowMulPairNz128: -64 MiB UB!)
    __aicore__ inline void tapsNormNd64(U rawUb, U filtUb, U band, U dstUb, U scDstUb) {
        auto input  = reinterpret_cast<Halves>(ptr(rawUb)) + 128 * band;
        auto filter = reinterpret_cast<Halves>(ptr(filtUb)) + 128 * band;
        auto dst    = reinterpret_cast<Halves>(ptr(dstUb));
        auto scOut  = fp(scDstUb);
        half hi = static_cast<half>(11.0f), oneH = static_cast<half>(1.0f);
        __VEC_SCOPE__ {
            U nh = 128, nu = 128, nf = 64;
            Mask mh = Reg::UpdateMask<half>(nh), m128 = Reg::UpdateMask<uint16_t>(nu), mf = Reg::UpdateMask<float>(nf);
            HVec w0, w1, w2, w3, x0, x1, x2, x3, x4, x5, x6;
            HVec a0, a1, a2, a3, g0, g1, g2, g3, ax0, ax1, pk0, pk1, rmxH, invH;
            Reg::LoadAlign(w0, filter + 0 * 256);
            Reg::LoadAlign(w1, filter + 1 * 256);
            Reg::LoadAlign(w2, filter + 2 * 256);
            Reg::LoadAlign(w3, filter + 3 * 256);
            Reg::LoadAlign(x0, input + 0 * 256);
            Reg::LoadAlign(x1, input + 1 * 256);
            Reg::LoadAlign(x2, input + 2 * 256);
            Reg::Duplicate(pk0, static_cast<half>(0.f), mh);
            Reg::Duplicate(pk1, static_cast<half>(0.f), mh);
            #pragma nounroll
            for (U t = 0; t < 64u; t += 8u) {
                HVec x7, x8, x9, x10, a4, a5, a6, a7, g4, g5, g6, g7;
                Reg::LoadAlign(x3, input + (t + 3u) * 256u);
                Reg::LoadAlign(x4, input + (t + 4u) * 256u);
                Reg::LoadAlign(x5, input + (t + 5u) * 256u);
                Reg::LoadAlign(x6, input + (t + 6u) * 256u);
                Reg::LoadAlign(x7, input + (t + 7u) * 256u);
                Reg::LoadAlign(x8, input + (t + 8u) * 256u);
                Reg::LoadAlign(x9, input + (t + 9u) * 256u);
                Reg::LoadAlign(x10, input + (t + 10u) * 256u);
                Reg::Mul(a0, x0, w0, mh); Reg::Mula(a0, x1, w1, mh); Reg::Mula(a0, x2, w2, mh); Reg::Mula(a0, x3, w3, mh);
                Reg::Mul(a1, x1, w0, mh); Reg::Mula(a1, x2, w1, mh); Reg::Mula(a1, x3, w2, mh); Reg::Mula(a1, x4, w3, mh);
                Reg::Mul(a2, x2, w0, mh); Reg::Mula(a2, x3, w1, mh); Reg::Mula(a2, x4, w2, mh); Reg::Mula(a2, x5, w3, mh);
                Reg::Mul(a3, x3, w0, mh); Reg::Mula(a3, x4, w1, mh); Reg::Mula(a3, x5, w2, mh); Reg::Mula(a3, x6, w3, mh);
                Reg::Mul(a4, x4, w0, mh); Reg::Mula(a4, x5, w1, mh); Reg::Mula(a4, x6, w2, mh); Reg::Mula(a4, x7, w3, mh);
                Reg::Mul(a5, x5, w0, mh); Reg::Mula(a5, x6, w1, mh); Reg::Mula(a5, x7, w2, mh); Reg::Mula(a5, x8, w3, mh);
                Reg::Mul(a6, x6, w0, mh); Reg::Mula(a6, x7, w1, mh); Reg::Mula(a6, x8, w2, mh); Reg::Mula(a6, x9, w3, mh);
                Reg::Mul(a7, x7, w0, mh); Reg::Mula(a7, x8, w1, mh); Reg::Mula(a7, x9, w2, mh); Reg::Mula(a7, x10, w3, mh);
                silu4H(g0, g1, g2, g3, a0, a1, a2, a3, hi, oneH, mh);
                silu4H(g4, g5, g6, g7, a4, a5, a6, a7, hi, oneH, mh);
                {
                    Reg::StoreAlign(dst + (t + 0u) * 128u, g0, mh);
                    Reg::StoreAlign(dst + (t + 1u) * 128u, g1, mh);
                    Reg::StoreAlign(dst + (t + 2u) * 128u, g2, mh);
                    Reg::StoreAlign(dst + (t + 3u) * 128u, g3, mh);
                    Reg::Abs(ax0, g0, mh); Reg::Max(pk0, pk0, ax0, mh);
                    Reg::Abs(ax1, g1, mh); Reg::Max(pk1, pk1, ax1, mh);
                    Reg::Abs(ax0, g2, mh); Reg::Max(pk0, pk0, ax0, mh);
                    Reg::Abs(ax1, g3, mh); Reg::Max(pk1, pk1, ax1, mh);
                }
                {
                    Reg::StoreAlign(dst + (t + 4u) * 128u, g4, mh);
                    Reg::StoreAlign(dst + (t + 5u) * 128u, g5, mh);
                    Reg::StoreAlign(dst + (t + 6u) * 128u, g6, mh);
                    Reg::StoreAlign(dst + (t + 7u) * 128u, g7, mh);
                    Reg::Abs(ax0, g4, mh); Reg::Max(pk0, pk0, ax0, mh);
                    Reg::Abs(ax1, g5, mh); Reg::Max(pk1, pk1, ax1, mh);
                    Reg::Abs(ax0, g6, mh); Reg::Max(pk0, pk0, ax0, mh);
                    Reg::Abs(ax1, g7, mh); Reg::Max(pk1, pk1, ax1, mh);
                }
                x0 = x8; x1 = x9; x2 = x10;
            }
            auto scTmp16 = reinterpret_cast<__ubuf__ uint16_t*>(scOut + 64u);
            Reg::Max(pk0, pk0, pk1, mh);
            Reg::Reduce<Reg::ReduceType::MAX>(rmxH, pk0, mh);
            Reg::StoreAlign(reinterpret_cast<Halves>(scTmp16), rmxH, mh);
            mem_bar(VST_VLD);
            Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(rmxH, reinterpret_cast<Halves>(scTmp16));
            F rmxF, scF, oneF, invF;
            Reg::Cast<float, half, Even>(rmxF, rmxH, mh);
            Reg::Muls(scF, rmxF, 0.0625f, mf);
            Reg::Maxs(scF, scF, 3.0517578125e-5f, mf);
            Reg::Duplicate(oneF, 1.f, mf);
            Reg::Div(invF, oneF, scF, mf);
            Reg::StoreAlign(scOut, scF, mf);
            packBrcH2(invH, invF, mf, mh);
            Reg::StoreAlign(reinterpret_cast<Halves>(scTmp16), invH, mh);
        }
        vectorDone();
    }

    // Dual-event ping-pong MTE3 (ID6=Band0 ConvSq || ID5=Band1 ConvTmp): ZERO copyNz stall between Band 0 & Band 1!
    template<bool WaitPrev, bool SigNext>
    __aicore__ inline void processConvPlane(U rawUb, U filtUb, U l1Ring, U l1Dst, U validC, U kind, U l1ScV = 0u) {
        if (kind == 2u) {
            if constexpr (WaitPrev) waitPush6();
            tapsNormNd64(rawUb, filtUb, 0u, ConvSq, ConvInvH);
            edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
            copy_ubuf_to_cbuf(cache(l1Ring), ptr(rawUb + validC * 512u), 0, 1, 48, 0, 0);
            copy_ubuf_to_cbuf(cache(l1ScV),  ptr(ConvInvH), 0, 1, 16, 0, 0);
            copyNz64x128(l1Dst, ConvSq);
            if constexpr (SigNext) signalPush6();
            else { edge<HardEvent::MTE3_MTE1>(); edge<HardEvent::MTE3_V>(); }

            if constexpr (WaitPrev) waitPush5();
            tapsNormNd64(rawUb, filtUb, 1u, ConvTmp, ConvInvH1);
            edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
            copy_ubuf_to_cbuf(cache(l1ScV + 512u), ptr(ConvInvH1), 0, 1, 16, 0, 0);
            copyNz64x128(l1Dst + 16384u, ConvTmp);
            if constexpr (SigNext) signalPush5();
            else { edge<HardEvent::MTE3_MTE1>(); edge<HardEvent::MTE3_V>(); }
        } else {
            const float scaleNum = (kind == 0u) ? 11.313708499f : 16.f;
            if constexpr (WaitPrev) waitPush6();
            tapsWindowH(rawUb, filtUb, 0u, ConvSq);
            normAndScaleNd64(ConvSq, ConvRed, scaleNum, ConvSq, ConvInvH);
            edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
            copy_ubuf_to_cbuf(cache(l1Ring), ptr(rawUb + validC * 512u), 0, 1, 48, 0, 0);
            copyNz64x128(l1Dst, ConvSq);
            if constexpr (SigNext) signalPush6();
            else { edge<HardEvent::MTE3_MTE1>(); edge<HardEvent::MTE3_V>(); }

            if constexpr (WaitPrev) waitPush5();
            tapsWindowH(rawUb, filtUb, 1u, ConvTmp);
            normAndScaleNd64(ConvTmp, ConvRed, scaleNum, ConvTmp, ConvInvH1);
            edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
            copyNz64x128(l1Dst + 16384u, ConvTmp);
            if constexpr (SigNext) signalPush5();
            else { edge<HardEvent::MTE3_MTE1>(); edge<HardEvent::MTE3_V>(); }
        }
    }

    __aicore__ inline void prefetchConvRawL1(U pIdx, U planeId, U chunkOff, U validC) {
        copy_gm_to_cbuf(cache(L1_PrefRaw + pIdx * 32768u), plane(planeId, rowOff + chunkOff),
                        0, 1, validC * 16u, 0, 0, PAD_NONE);
    }

    __aicore__ inline void prefetchBAL1(U chunkOff, U validC) {
        copy_gm_to_cbuf(cache(L1_PrefBA), work + BA + (rowOff + chunkOff) * 256u,
                        0, 1, validC * 8u, 0, 0, PAD_NONE);
    }

    __aicore__ inline void pullConvRawL1(U rawUb, U pIdx, U l1Ring, U validC) {
        if (validC < 64u) {
            fill(rawUb + 1536u, 0.f, 8192u);
            edge<HardEvent::V_MTE1>();
        }
        copy_cbuf_to_ubuf(ptr(rawUb),         cache(l1Ring),                      0, 1, 48,           0, 0);
        copy_cbuf_to_ubuf(ptr(rawUb + 1536u), cache(L1_PrefRaw + pIdx * 32768u), 0, 1, validC * 16u, 0, 0);
    }

    // 2-phase prepGroupBA: (1) 0-spill 4-head beta+alpha+checked; (2) 2-head paired Hillis-Steele + tail (halves mem_bar 24->12!)
    __aicore__ inline void prepGroupBA(U g, U validC) {
        auto baP = fp(P), ssmP = fp(ConvFilt + 1024u), outP = fp(16u * KiB), errors = fp(Health);
        const U vLast = validC - 1u;
        __VEC_SCOPE__ {
            U n = 64, v = validC;
            Mask all = Reg::UpdateMask<float>(n), active = Reg::UpdateMask<float>(v), small, take;
            I i, row, shift, safe, zero;
            F b, x, y, tmp, cut, approx, z, one, bad, pref0, pref1, dec0, dec1, pi0, pi1;
            HVec h0, h1;
            Reg::Arange<int32_t>(i, 0);
            Reg::Muls(row, i, 64, all);
            Reg::Duplicate(zero, 0, all);
            Reg::Duplicate(z, 0.f, all);
            Reg::Duplicate(one, 1.f, all);
            Reg::LoadAlign(bad, errors);
            auto dst = outP;
            #pragma nounroll
            for (U idx = 0; idx < 4u; ++idx) {
                const U hv = 2u * g + (idx >> 1u) + (idx & 1u) * 16u;
                auto data = baP + hv, params = ssmP + hv;
                Reg::Gather(x, data, (Index&)row, all);
                Reg::Maxs(b, x, -40.f, all); Reg::Mins(b, b, 40.f, all);
                Reg::Neg(b, b, all); Reg::Exp(b, b, all); Reg::Adds(b, b, 1.f, all);
                recF(b, b, all); Reg::Select(b, b, z, active);
                Reg::StoreAlign(dst + 128u, b, all);

                Reg::Gather(x, data + 32, (Index&)row, all);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(tmp, params + 32);
                Reg::Add(x, x, tmp, all); Reg::Select(x, x, z, active);
                finiteCheck(x, bad, all);
                Reg::Abs(y, x, all); Reg::Neg(y, y, all); Reg::Exp(y, y, all);
                Reg::Adds(tmp, y, 1.f, all); Reg::Ln(approx, tmp, all);
                Reg::Adds(cut, tmp, -1.f, all); Reg::Compare<float, CMPMODE::EQ>(small, cut, z, all);
                Reg::Select(cut, one, cut, small);
                recF(tmp, cut, all); Reg::Mul(tmp, y, tmp, all); Reg::Mul(approx, approx, tmp, all);
                Reg::Select(approx, y, approx, small);
                Reg::Maxs(x, x, 0.f, all); Reg::Add(pref0, x, approx, all);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(tmp, params);
                Reg::Mul(pref0, pref0, tmp, all);
                Reg::Select(pref0, pref0, z, active); checked(pref0, bad, -1048576.f, 0.f, all);
                Reg::StoreAlign(dst + 64u, pref0, all);
                dst += 320u;
            }
            Reg::StoreAlign(errors, bad, all);
            mem_bar(VST_VLD);

            auto dst0 = outP;
            #pragma nounroll
            for (U p2 = 0; p2 < 2u; ++p2) {
                auto dst1 = dst0 + 320u;
                Reg::LoadAlign(pref0, dst0 + 64u);
                Reg::LoadAlign(pref1, dst1 + 64u);
                int negDist = -1;
                #pragma nounroll
                for (U st = 0; st < 6u; ++st) {
                    Reg::Adds(shift, i, negDist, all); Reg::Max(safe, shift, zero, all);
                    Reg::Gather(x, dst0 + 64u, (Index&)safe, all);
                    Reg::Gather(y, dst1 + 64u, (Index&)safe, all);
                    Reg::Compare<int32_t, CMPMODE::GE>(take, shift, zero, all);
                    Reg::Select(x, x, z, take);     Reg::Select(y, y, z, take);
                    Reg::Add(pref0, pref0, x, all); Reg::Add(pref1, pref1, y, all);
                    Reg::StoreAlign(dst0 + 64u, pref0, all);
                    Reg::StoreAlign(dst1 + 64u, pref1, all);
                    mem_bar(VST_VLD);
                    negDist += negDist;
                }
                Reg::StoreAlign(dst0 + 0u, pref0, all);
                Reg::StoreAlign(dst1 + 0u, pref1, all);
                dec0 = pref0; dec1 = pref1;
                ftzExp(dec0, all); ftzExp(dec1, all);
                Reg::Select(dec0, dec0, z, active); Reg::Select(dec1, dec1, z, active);
                Reg::StoreAlign(dst0 + 64u, dec0, all);
                Reg::StoreAlign(dst1 + 64u, dec1, all);
                mem_bar(VST_VLD);

                Reg::LoadAlign(b,   dst0 + 128u);
                Reg::LoadAlign(tmp, dst1 + 128u);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pi0, dst0 + 64u + vLast);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pi1, dst1 + 64u + vLast);
                Reg::StoreAlign(dst0 + 128u, pi0, all);
                Reg::StoreAlign(dst1 + 128u, pi1, all);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pi0, dst0 + vLast);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(pi1, dst1 + vLast);
                Reg::Sub(x, pi0, pref0, all); Reg::Sub(y, pi1, pref1, all);
                ftzExp(x, all);               ftzExp(y, all);
                Reg::Select(x, x, z, active); Reg::Select(y, y, z, active);
                Reg::StoreAlign(dst0 + 256u, x, all);
                Reg::StoreAlign(dst1 + 256u, y, all);

                Reg::Mul(cut,    b,   dec0, all);
                Reg::Mul(approx, tmp, dec1, all);
                Reg::Cast<half, float, PackF32ToF16>(h0, b,      all);
                Reg::Cast<half, float, PackF32ToF16>(h1, cut,    all);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(reinterpret_cast<Halves>(dst0 + 192u), h0, all);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(reinterpret_cast<Halves>(dst0 + 224u), h1, all);
                Reg::Cast<half, float, PackF32ToF16>(h0, tmp,    all);
                Reg::Cast<half, float, PackF32ToF16>(h1, approx, all);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(reinterpret_cast<Halves>(dst1 + 192u), h0, all);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(reinterpret_cast<Halves>(dst1 + 224u), h1, all);
                dst0 += 640u;
            }
        }
        vectorDone();
    }

    // Split M=128 K=128 N=64 [KKRawH; QKRawH] = [K_NZ; Q_NZ] @ K_NZ^T for 100% overlap behind prepGroupBA & StateUpd!
    __aicore__ inline void launchMmadKKQK128(U l1K, U l1Q) {
        auto ca = a.ReinterpretCast<half>()[0];
        auto cb = b.ReinterpretCast<half>()[0];
        auto cc = c.ReinterpretCast<half>()[0];
        edge<HardEvent::V_MTE1>();
        LoadData2DParams lpA{};
        lpA.repeatTimes = 8;
        lpA.srcStride = 4;
        for (U m1 = 0; m1 < 4; ++m1) {
            LoadData(ca[m1 * 2048u],         l1.ReinterpretCast<half>()[(l1K + m1 * 512u) / 2], lpA);
            LoadData(ca[(4u + m1) * 2048u],  l1.ReinterpretCast<half>()[(l1Q + m1 * 512u) / 2], lpA);
        }
        LoadData2DParams lpB{};
        lpB.repeatTimes = 32;
        lpB.srcStride = 1;
        LoadData(cb, l1.ReinterpretCast<half>()[l1K / 2], lpB);
        edge<HardEvent::MTE1_M>();
        MmadParams shape{}; shape.m = 128; shape.n = 64; shape.k = 128; shape.cmatrixInitVal = true;
        Mmad(cc, ca, cb, shape);
        SetFlag<HardEvent::M_FIX>(5);
    }

    __aicore__ inline void drainMmadKKQK128(U dstUb) {
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        WaitFlag<HardEvent::M_FIX>(5);
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(reinterpret_cast<Halves>(ptr(dstUb)),
            reinterpret_cast<__cc__ half*>(c.GetPhyAddr()), 0, 64, 128, 64, 128, 0, 0, 0, 0, false, true,
            0ULL, 0, false, false, 0, false, false, false, false);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
        edge<HardEvent::FIX_M>();
    }

    __aicore__ __attribute__((noinline)) void convGroupChunk(U g, U validC) {
        // L1_PrefRaw[0..3] & L1_PrefBA are ALREADY prefetched in L1 behind prev StateUpd (0 GM stalls!)
        edge<HardEvent::V_MTE1>();
        copy_cbuf_to_ubuf(ptr(ConvFilt), cache(L1_FiltH), 0, 1, 256, 0, 0);
        pullConvRawL1(ConvRaw0, 0u, L1_Ring + 0u, validC);
        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);

        // Plane 0: Q (overlaps Plane 1 MTE1 pull from L1!)
        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
        pullConvRawL1(ConvRaw1, 1u, L1_Ring + 2048u, validC);
        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID3);
        processConvPlane<false, true>(ConvRaw0, ConvFilt + 0u, L1_Ring + 0u, L1_Q_NZ, validC, 0u);
        set_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);

        // Plane 1: K (overlaps Plane 2 MTE1 pull from L1!)
        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
        pullConvRawL1(ConvRaw0, 2u, L1_Ring + 4096u, validC);
        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
        processConvPlane<true, true>(ConvRaw1, ConvFilt + 2048u, L1_Ring + 2048u, L1_K_NZ, validC, 1u);
        set_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);

        // Plane 2: VLo (3-buffer zero-stall MTE3 rotation: Band0->ConvSq[ID6], Band1->ConvOut0[ID4]!)
        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID3);
        pullConvRawL1(ConvRaw1, 3u, L1_Ring + 6144u, validC);
        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID3);
        waitPush6();
        tapsNormNd64(ConvRaw0, ConvFilt + 4096u, 0u, ConvSq, ConvInvH);
        edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
        copy_ubuf_to_cbuf(cache(L1_Ring + 4096u), ptr(ConvRaw0 + validC * 512u), 0, 1, 48, 0, 0);
        copy_ubuf_to_cbuf(cache(L1_ScV + 0u),     ptr(ConvInvH), 0, 1, 16, 0, 0);
        copyNz64x128(L1_VLo + 0u, ConvSq);
        signalPush6();
        tapsNormNd64(ConvRaw0, ConvFilt + 4096u, 1u, ConvOut0, ConvInvH1);
        edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
        copy_ubuf_to_cbuf(cache(L1_ScV + 512u),   ptr(ConvInvH1), 0, 1, 16, 0, 0);
        copyNz64x128(L1_VLo + 16384u, ConvOut0);
        signalPush4();
        set_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);

        // Plane 3: VHi (overlaps p=0 KKQK Cube behind VHi_0 + BA/Ssm MTE1 pull behind VHi_1 + 3-buf MTE3 behind prepGroupBA!)
        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE1, EVENT_ID2);
        waitPush5();
        launchMmadKKQK128(L1_K_NZ, L1_Q_NZ);
        tapsNormNd64(ConvRaw1, ConvFilt + 6144u, 0u, ConvTmp, ConvFilt + 0u);
        edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
        copy_ubuf_to_cbuf(cache(L1_Ring + 6144u), ptr(ConvRaw1 + validC * 512u), 0, 1, 48, 0, 0);
        copy_ubuf_to_cbuf(cache(L1_ScV + 1024u),  ptr(ConvFilt + 0u), 0, 1, 16, 0, 0);
        copyNz64x128(L1_VHi + 0u, ConvTmp);
        signalPush5();
        waitPush6();
        if (validC < 64u) { fill(P, 0, 4096); edge<HardEvent::V_MTE1>(); }
        copy_cbuf_to_ubuf(ptr(P),                cache(L1_PrefBA), 0, 1, validC * 8u, 0, 0);
        copy_cbuf_to_ubuf(ptr(ConvFilt + 1024u), cache(L1_Ssm),    0, 1, 8,           0, 0);
        set_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
        tapsNormNd64(ConvRaw1, ConvFilt + 6144u, 1u, ConvSq, ConvInvH);
        edge<HardEvent::MTE1_MTE3>(); edge<HardEvent::V_MTE3>();
        copy_ubuf_to_cbuf(cache(L1_ScV + 1536u),  ptr(ConvInvH), 0, 1, 16, 0, 0);
        copyNz64x128(L1_VHi + 16384u, ConvSq);
        signalPush6();
        wait_flag(PIPE_MTE1, PIPE_V, EVENT_ID2);
        prepGroupBA(g, validC);
        waitPush4();
        waitPush5();
        waitPush6();
        push(L1_BA, 16u * KiB, 5120u);
        drainMmadKKQK128(T1);
    }
