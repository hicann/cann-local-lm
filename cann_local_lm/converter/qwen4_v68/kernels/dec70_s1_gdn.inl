    // L1-Resident Double-Buffered EXACT FP32 GDN:
    //   Reads S ONCE from DRAM per head into bL1[0/1] (64KB ping-pong overlapped with V+MTE3!),
    //   2-row unrolled FP32 __VEC_SCOPE__ with overlapped L1->UB (smF[0/4096]) & UB->GM!

    //   - Launches t=0 x load FIRST (+ MTE2_V(0)), then immediately 256 KiB nd2nz GM->L1 burst in parallel!
    //   - Uses verified HcMix_F16_Batch control regs (set_loop3_para/set_fmatrix_b + load_cbuf_to_ca/cb)!
    //   - Entry & Exit PipeBarrier<PIPE_ALL>() guarantees 100% GM coherency for RunGdn/RunGdn_Batch SCR_Y_TMP readback!
    __aicore__ __attribute__((noinline)) void RunBaCubeFp16(
            uint32_t bank_id, uint32_t ba_off, uint32_t xBase, uint32_t xStride,
            uint32_t yBase, uint32_t yStride, uint32_t S) {
        LocalTensor<half> aL1H = aBufL1.Get<half>();
        LocalTensor<half> aL0H = aBufL0.Get<half>();
        LocalTensor<half> bL0H = bBufL0.Get<half>();
        LocalTensor<half> cL0H = cBufL0.Get<half>();

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        set_loop3_para(1ULL);
        set_fmatrix_b(static_cast<uint64_t>(128u) | (1ULL << 16));
#endif
        PipeBarrier<PIPE_ALL>();

        // 1) Launch tiny 8 KiB t=0 x load FIRST, then immediately 256 KiB nd2nz GM->L1 burst right behind it!
        DataCopy(workF[0], gSt[xBase], 2048u);
        SetFlag<HardEvent::MTE2_V>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_gm_to_cbuf_multi_nd2nz_b16(
            reinterpret_cast<__cbuf__ half*>(bL1Half[0].GetPhyAddr()),
            reinterpret_cast<__gm__   half*>(banks[bank_id] + ba_off),
            0, 1u, 64u, 2048u, 0u, 2048u, 64u, 1u, 0u);
#endif
        SetFlag<HardEvent::MTE2_MTE1>(0);

        // 2) Zero aL1H (64 KiB) + pack all S<=8 normalized FP16 x[t, 2048] into FRACTAL_ZZ -> aL0H!
        Duplicate(smH[0], static_cast<half>(0.0f), 8192);
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        #pragma nounroll
        for (uint32_t z = 0; z < 4u; ++z) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1H[z * 8192u].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ void*>(smH[0].GetPhyAddr()), 0, 1, 512u, 0, 0);
#endif
        }
        PipeBarrier<PIPE_MTE3>();

        float xMax[8];
        #pragma nounroll
        for (uint32_t t = 0; t < S; ++t) {
            if (t > 0u) {
                DataCopy(workF[0], gSt[xBase + t * xStride], 2048u);
                SetFlag<HardEvent::MTE2_V>(0);
            }
            WaitFlag<HardEvent::MTE2_V>(0);
            Abs(workF[2048], workF[0], 2048);
            PipeBarrier<PIPE_V>();
            ReduceMax(auxF[3008], workF[2048], partialF[0], 2048, false);
            PipeBarrier<PIPE_ALL>();
            float mx = auxF.GetValue(3008); if (mx < 1e-6f) mx = 1e-6f;
            xMax[t] = mx;
            Muls(workF[0], workF[0], 1.0f / mx, 2048);
            PipeBarrier<PIPE_V>();
            Cast(partialH[0], workF[0], RoundMode::CAST_NONE, 2048);
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_ubuf_to_cbuf(
                reinterpret_cast<__cbuf__ void*>(aL1H[t * 16u].GetPhyAddr()),
                reinterpret_cast<__ubuf__ void*>(partialH[0].GetPhyAddr()),
                0, 128u, 1u, 0u, 15u);
#endif
            SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
        }
        SetFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        load_cbuf_to_ca(
            reinterpret_cast<__ca__ half*>(aL0H[0].GetPhyAddr()),
            reinterpret_cast<__cbuf__ half*>(aL1H[0].GetPhyAddr()),
            0, 128u, 1u, 0u, 0u, inc);
#endif

        // 3) 4x Cube FP16 Mmad (K=512, N=64 per split -> 64 KiB exact bL0H) with FP32 UB accumulation
        Duplicate(smF[0], 0.0f, static_cast<int32_t>(S * 64u));
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        MmadParams mmBa{}; mmBa.m = 16u; mmBa.k = 512u; mmBa.n = 64u; mmBa.cmatrixInitVal = true;
        #pragma nounroll
        for (uint32_t ks = 0; ks < 4u; ++ks) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            load_cbuf_to_cb(
                reinterpret_cast<__cb__ half*>(bL0H[0].GetPhyAddr()),
                reinterpret_cast<__cbuf__ half*>(bL1Half[ks * 32768u].GetPhyAddr()),
                0, 128u, 1u, 0u, 0u, inc);
#endif
            SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
            Mmad(cL0H[0], aL0H[ks * 8192u], bL0H[0], mmBa);
            SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_matrix_cc_to_cbuf(
                reinterpret_cast<__cbuf__ half*>(outL1[0].GetPhyAddr()),
                reinterpret_cast<__cc__ half*>(cL0H[0].GetPhyAddr()),
                0, 64u, static_cast<uint16_t>(S), 64u, 16u,
                0, 0, 0ULL, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
#endif
            SetFlag<HardEvent::FIX_MTE1>(0); WaitFlag<HardEvent::FIX_MTE1>(0);
            CopyL1ToUb_Fast(partialH[0], outL1[0], static_cast<uint16_t>(S * 4u));
            SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
            Cast(workF[0], partialH[0], RoundMode::CAST_NONE, static_cast<int32_t>(S * 64u));
            SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
            PipeBarrier<PIPE_V>();
            Add(smF[0], smF[0], workF[0], static_cast<int32_t>(S * 64u));
            PipeBarrier<PIPE_V>();
        }
        #pragma nounroll
        for (uint32_t t = 0; t < S; ++t) {
            Muls(auxF[t * 64u], smF[t * 64u], xMax[t], 64);
        }
        PipeBarrier<PIPE_ALL>();
        #pragma nounroll
        for (uint32_t t = 0; t < S; ++t) {
            DataCopy(gSt[yBase + t * yStride], auxF[t * 64u], 64u);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ __attribute__((noinline)) void RunBaCubeFp16_FastFromL1(
            uint32_t bank_id, uint32_t ba_off, uint32_t yBase, uint32_t yStride, uint32_t S) {
        LocalTensor<half> aL1H = aBufL1.Get<half>();
        LocalTensor<half> aL0H = aBufL0.Get<half>();
        LocalTensor<half> bL0H = bBufL0.Get<half>();
        LocalTensor<half> cL0H = cBufL0.Get<half>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        set_loop3_para(1ULL);
        set_fmatrix_b(static_cast<uint64_t>(128u) | (1ULL << 16));
        copy_gm_to_cbuf_multi_nd2nz_b16(
            reinterpret_cast<__cbuf__ half*>(bL1Half[0].GetPhyAddr()),
            reinterpret_cast<__gm__   half*>(banks[bank_id] + ba_off),
            0, 1u, 64u, 2048u, 0u, 2048u, 64u, 1u, 0u);
#endif
        SetFlag<HardEvent::MTE2_MTE1>(0);

        Duplicate(smH[0], static_cast<half>(0.0f), 8192);
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        for (uint32_t z = 0; z < 4u; ++z) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1H[z * 8192u].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ void*>(smH[0].GetPhyAddr()), 0, 1, 512u, 0, 0);
#endif
        }
        PipeBarrier<PIPE_MTE3>();

        for (uint32_t grp = 0; grp < 2u; ++grp) {
            if (grp == 1u && S <= 4u) break;
            uint32_t t0 = grp * 4u, cnt = (grp == 0u) ? ((S < 4u) ? S : 4u) : (S - 4u);
            CopyL1ToUb_Fast(workF[0], bLoL1[t0 * 8192u], static_cast<uint16_t>(cnt * 256u));
            SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
            for (uint32_t j = 0; j < cnt; ++j) {
                float invMx = 1.0f / (bCachedXScales[t0 + j] * 127.0f);
                Muls(workF[j * 2048u], workF[j * 2048u], invMx, 2048);
            }
            PipeBarrier<PIPE_V>();
            Cast(partialH[0], workF[0], RoundMode::CAST_NONE, static_cast<int32_t>(cnt * 2048u));
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
            for (uint32_t j = 0; j < cnt; ++j) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1H[(t0 + j) * 16u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(partialH[j * 2048u].GetPhyAddr()), 0, 128u, 1u, 0u, 15u);
#endif
            }
            SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
        }
        SetFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        load_cbuf_to_ca(reinterpret_cast<__ca__ half*>(aL0H[0].GetPhyAddr()),
                        reinterpret_cast<__cbuf__ half*>(aL1H[0].GetPhyAddr()), 0, 128u, 1u, 0u, 0u, inc);
#endif
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        for (uint32_t ks = 0; ks < 4u; ++ks) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            load_cbuf_to_cb(reinterpret_cast<__cb__ half*>(bL0H[0].GetPhyAddr()),
                            reinterpret_cast<__cbuf__ half*>(bL1Half[ks * 32768u].GetPhyAddr()), 0, 128u, 1u, 0u, 0u, inc);
#endif
            SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
            MmadParams mmBa{}; mmBa.m = 16u; mmBa.k = 512u; mmBa.n = 64u; mmBa.cmatrixInitVal = (ks == 0u);
            Mmad(cL0H[0], aL0H[ks * 8192u], bL0H[0], mmBa);
            SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_matrix_cc_to_cbuf(reinterpret_cast<__cbuf__ half*>(outL1[ks * 512u].GetPhyAddr()),
                                   reinterpret_cast<__cc__ half*>(cL0H[0].GetPhyAddr()),
                                   0, 64u, static_cast<uint16_t>(S), 64u, 16u,
                                   0, 0, 0ULL, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
#endif
            SetFlag<HardEvent::FIX_MTE1>(0); WaitFlag<HardEvent::FIX_MTE1>(0);
        }
        CopyL1ToUb_Fast(partialH[0], outL1[3u * 512u], static_cast<uint16_t>(S * 4u));
        SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
        Cast(workF[0], partialH[0], RoundMode::CAST_NONE, static_cast<int32_t>(S * 64u));
        PipeBarrier<PIPE_V>();
        for (uint32_t t = 0; t < S; ++t) {
            Muls(auxF[t * 64u], workF[t * 64u], bCachedXScales[t] * 127.0f, 64);
        }
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        if (yStride == 64u) {
            DataCopy(gSt[yBase], auxF[0], S * 64u);
        } else {
            for (uint32_t t = 0; t < S; ++t) DataCopy(gSt[yBase + t * yStride], auxF[t * 64u], 64u);
        }
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
    }

    //   - 2x 128 KiB CopyGmToL1_Fast ping-pong (Pitfall #76 safe!), ZERO nd2nz, ZERO 64 KiB aL1H zero!
    //   - Writes 64 FP32 outputs directly into auxF[0..63] via WholeReduceSum (ZERO SCR_Y_TMP GM round-trip!)
    __aicore__ __attribute__((noinline)) void RunBaVecFp16_S1(uint32_t bank_id, uint32_t ba_off, uint32_t xBase) {
        GM_ADDR gBa = banks[bank_id] + ba_off;
        // 1) Launch tiny 8 KiB x load FIRST, then immediately 2x 128 KiB ba bursts right behind it!
        DataCopy(workF[0], gSt[xBase], 2048u);
        SetFlag<HardEvent::MTE2_V>(0);
        CopyGmToL1_Fast(bL1[0],       gBa,           131072u);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        CopyGmToL1_Fast(bL1[131072u], gBa + 131072u, 131072u);
        SetFlag<HardEvent::MTE2_MTE1>(1);

        // Normalize x by maxAbs (Pitfall #44 BF16 outlier immunity) & cast to FP16 in smH[0..2047] (4 KiB)
        WaitFlag<HardEvent::MTE2_V>(0);
        Abs(workF[2048], workF[0], 2048);
        PipeBarrier<PIPE_V>();
        ReduceMax(auxF[3008], workF[2048], partialF[0], 2048, false);
        PipeBarrier<PIPE_ALL>();
        float xMax = auxF.GetValue(3008); if (xMax < 1e-6f) xMax = 1e-6f;
        Muls(workF[0], workF[0], 1.0f / xMax, 2048);
        PipeBarrier<PIPE_V>();
        Cast(smH[0], workF[0], RoundMode::CAST_NONE, 2048);
        PipeBarrier<PIPE_V>();

        // 2) Process 2 halves x 8 sub-batches of 4 rows (16 KiB each, ping-pong partialH[0] / workH[8192])
        LocalTensor<half> wPing1 = workUb.Get<half>()[8192]; // workUb[16384..32767] (16 KiB)
        SetFlag<HardEvent::V_MTE1>(0); SetFlag<HardEvent::V_MTE1>(1);
        for (uint32_t h = 0; h < 2u; ++h) {
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(h));
            uint32_t l1BaseH = h * 65536u;
            WaitFlag<HardEvent::V_MTE1>(0);
            CopyL1ToUb_Fast(partialH[0], bL1Half[l1BaseH], 512u);
            SetFlag<HardEvent::MTE1_V>(0);
            for (uint32_t sb = 0; sb < 8u; ++sb) {
                uint8_t cur = static_cast<uint8_t>(sb & 1u);
                uint8_t nxt = static_cast<uint8_t>(cur ^ 1u);
                if (sb + 1u < 8u) {
                    WaitFlag<HardEvent::V_MTE1>(nxt);
                    CopyL1ToUb_Fast((nxt == 0u) ? partialH[0] : wPing1, bL1Half[l1BaseH + (sb + 1u) * 8192u], 512u);
                    SetFlag<HardEvent::MTE1_V>(nxt);
                }
                WaitFlag<HardEvent::MTE1_V>(cur);
                {
                    __ubuf__ half*  _wb  = reinterpret_cast<__ubuf__ half*>(((cur == 0u) ? partialH[0] : wPing1).GetPhyAddr());
                    __ubuf__ half*  _xh  = reinterpret_cast<__ubuf__ half*>(smH[0].GetPhyAddr());
                    __ubuf__ float* _out = reinterpret_cast<__ubuf__ float*>(smF[4096u + sb * 256u].GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t cnt128 = 128u, cnt64 = 64u;
                        Reg::MaskReg m128 = Reg::UpdateMask<half>(cnt128);
                        Reg::MaskReg m64  = Reg::UpdateMask<float>(cnt64);
                        Reg::RegTensor<half> wv, xv, accH;
                        Reg::RegTensor<float> f0, f1;
                        #pragma nounroll
                        for (uint32_t r = 0; r < 4u; ++r) {
                            uint32_t rb = r * 2048u;
                            Reg::LoadAlign(wv, _wb + rb); Reg::LoadAlign(xv, _xh);
                            Reg::Mul(accH, wv, xv, m128);
                            #pragma nounroll
                            for (uint32_t i = 1; i < 16u; ++i) {
                                uint32_t o = i * 128u;
                                Reg::LoadAlign(wv, _wb + rb + o); Reg::LoadAlign(xv, _xh + o);
                                Reg::Mula(accH, wv, xv, m128);
                            }
                            Reg::Cast<float, half, kF16ToF32Even>(f0, accH, m128);
                            Reg::Cast<float, half, kF16ToF32Odd>(f1, accH, m128);
                            Reg::Add(f0, f0, f1, m64);
                            Reg::StoreAlign(_out + r * 64u, f0, m64);
                        }
                    }
                }
                SetFlag<HardEvent::V_MTE1>(cur);
            }
            PipeBarrier<PIPE_V>();
            WholeReduceSum(auxF[h * 32u], smF[4096], 64, 32, 1, 1, 8);
            PipeBarrier<PIPE_V>();
        }
        Muls(auxF[0], auxF[0], xMax, 64);
        PipeBarrier<PIPE_V>();
        WaitFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(1);
        SetFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(0);
        SetFlag<HardEvent::MTE1_MTE2>(1); WaitFlag<HardEvent::MTE1_MTE2>(1);
    }

    __aicore__ __attribute__((noinline)) void RunGdn(uint32_t tb, uint32_t stOff, uint32_t pos, uint32_t aFmt, uint32_t bFmt, uint32_t aOff, uint32_t bOff, uint32_t ssmAOff, uint32_t ssmDtOff, uint32_t cwOff, uint32_t ssmNormOff, uint32_t baOff) {
        int64_t t0 = GetSystemCycle();
        {
            GemvQuant(aFmt, tb, aOff, 12288u, 2048u, SCR_X, SCR_QKVZ);
            int64_t txBa = GetSystemCycle();
            if (cmdHdr.GetValue(18) == 2) xray[3] += txBa - t0;
            RunBaVecFp16_S1(tb, baOff, SCR_X);
            if (cmdHdr.GetValue(18) == 2) xray[4] += GetSystemCycle() - txBa;
        }
        pmu[2] += GetSystemCycle() - t0;

        int64_t t1 = GetSystemCycle();
        // Patch C1a: Contiguous GM->L1 Conv1d + 1-VF FP32 Conv1d/SiLU + 1-VF Q/K L2-norm/qkDot + 1-VF Beta/Decay
        //   Eliminates 96 KB/layer (2.88 MB/tok) SCR_CONV & SCR_GHEAD GM roundtrips + 8x BAR.ALL+DCCI + 65 VFs!
        uint32_t r0 = pos % 3u;
        uint32_t r1 = (r0 == 2u) ? 0u : (r0 + 1u);
        uint32_t r2 = (r1 == 2u) ? 0u : (r1 + 1u);
        GlobalTensor<float> gSsmA, gSsmDt, gSsmNorm;
        gSsmA.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[tb] + ssmAOff), 32u);
        gSsmDt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[tb] + ssmDtOff), 32u);
        gSsmNorm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[tb] + ssmNormOff), 128u);

        // 3 contiguous GM->L1 bursts (128KB cw + 96KB convState + 32KB QKV = 256KB) + overlap 3 tiny control DMAs
        CopyGmToL1_Fast(bL1[0],      banks[tb] + cwOff, 131072u);
        CopyGmToL1_Fast(bL1[131072], state_gm + static_cast<uint64_t>(stOff) * 4ULL, 98304u);
        CopyGmToL1_Fast(bL1[229376], state_gm + static_cast<uint64_t>(SCR_QKVZ) * 4ULL, 32768u);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        DataCopy(auxF[64],  gSsmA[0], 32u);
        DataCopy(auxF[96],  gSsmDt[0], 32u);
        DataCopy(auxF[256], gSsmNorm[0], 128u);
        SetFlag<HardEvent::MTE2_V>(2);

        LocalTensor<float> bL1F = bBufL1.Get<float>();
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        SetFlag<HardEvent::V_MTE1>(0);    SetFlag<HardEvent::V_MTE1>(1);
#define LOAD_CONV_CH(CH) do { \
    uint32_t _ch = (CH); uint32_t _pp = _ch & 1u; uint32_t _c0 = _ch * 512u; \
    uint8_t _ev = static_cast<uint8_t>(_pp); \
    WaitFlag<HardEvent::V_MTE1>(_ev); \
    CopyL1ToUb_Fast(partialF[_pp * 2048u],         bL1F[0u     + _c0], 64u); \
    CopyL1ToUb_Fast(partialF[_pp * 2048u + 512u],  bL1F[8192u  + _c0], 64u); \
    CopyL1ToUb_Fast(partialF[_pp * 2048u + 1024u], bL1F[16384u + _c0], 64u); \
    CopyL1ToUb_Fast(partialF[_pp * 2048u + 1536u], bL1F[24576u + _c0], 64u); \
    CopyL1ToUb_Fast(smF[_pp * 2048u],              bL1F[32768u + r0 * 8192u + _c0], 64u); \
    CopyL1ToUb_Fast(smF[_pp * 2048u + 512u],       bL1F[32768u + r1 * 8192u + _c0], 64u); \
    CopyL1ToUb_Fast(smF[_pp * 2048u + 1024u],      bL1F[32768u + r2 * 8192u + _c0], 64u); \
    CopyL1ToUb_Fast(smF[_pp * 2048u + 1536u],      bL1F[57344u + _c0], 64u); \
    SetFlag<HardEvent::MTE1_V>(_ev); \
} while (0)
        LOAD_CONV_CH(0u);
        for (uint32_t ch = 0; ch < 16u; ++ch) {
            if (ch + 1u < 16u) { LOAD_CONV_CH(ch + 1u); }
            uint32_t pp = ch & 1u; uint32_t c0 = ch * 512u;
            uint8_t ev = static_cast<uint8_t>(pp);
            WaitFlag<HardEvent::MTE1_V>(ev);
            {
                __ubuf__ float* _w = reinterpret_cast<__ubuf__ float*>(partialF[pp * 2048u].GetPhyAddr());
                __ubuf__ float* _s = reinterpret_cast<__ubuf__ float*>(smF[pp * 2048u].GetPhyAddr());
                __ubuf__ float* _o = reinterpret_cast<__ubuf__ float*>(workF[c0].GetPhyAddr());
                __VEC_SCOPE__ {
                    uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                    Reg::RegTensor<float> w0, s0, acc0, t0;
                    #pragma nounroll
                    for (uint32_t i = 0; i < 8u; ++i) {
                        uint32_t o = i * 64u;
                        Reg::LoadAlign(w0, _w + o);          Reg::LoadAlign(s0, _s + o);          Reg::Mul(acc0, w0, s0, m64);
                        Reg::LoadAlign(w0, _w + 512u + o);   Reg::LoadAlign(s0, _s + 512u + o);   Reg::Mula(acc0, w0, s0, m64);
                        Reg::LoadAlign(w0, _w + 1024u + o);  Reg::LoadAlign(s0, _s + 1024u + o);  Reg::Mula(acc0, w0, s0, m64);
                        Reg::LoadAlign(w0, _w + 1536u + o);  Reg::LoadAlign(s0, _s + 1536u + o);  Reg::Mula(acc0, w0, s0, m64);
                        Reg::Maxs(t0, acc0, -40.0f, m64);    Reg::Mins(t0, t0, 40.0f, m64);
                        Reg::Neg(t0, t0, m64);               Reg::Exp(t0, t0, m64);
                        Reg::Adds(t0, t0, 1.0f, m64);        Reg::Div(acc0, acc0, t0, m64);
                        Reg::StoreAlign(_o + o, acc0, m64);
                    }
                }
            }
            SetFlag<HardEvent::V_MTE1>(ev);
        }
#undef LOAD_CONV_CH
        WaitFlag<HardEvent::V_MTE1>(0);    WaitFlag<HardEvent::V_MTE1>(1);
        // 1 contiguous 32KB convState ring write (2x 16KB L1->UB->GM overlapped with Q/K L2-norm, leaves smF[4096] free!)
        CopyL1ToUb_Fast(partialF[0], bL1F[57344u], 512u);
        SetFlag<HardEvent::MTE1_MTE3>(0); WaitFlag<HardEvent::MTE1_MTE3>(0);
        DataCopy(gSt[stOff + r0 * 8192u], partialF[0], 4096u);
        SetFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(0);
        CopyL1ToUb_Fast(partialF[0], bL1F[61440u], 512u);
        SetFlag<HardEvent::MTE1_MTE3>(0); WaitFlag<HardEvent::MTE1_MTE3>(0);
        DataCopy(gSt[stOff + r0 * 8192u + 4096u], partialF[0], 4096u);
        SetFlag<HardEvent::MTE3_V>(3);
        SetFlag<HardEvent::MTE1_MTE2>(0);  WaitFlag<HardEvent::MTE1_MTE2>(0);

        int64_t tConvEnd = GetSystemCycle();
        if (cmdHdr.GetValue(18) == 1) pmu[4] += tConvEnd - t1;
        // 1-VF Fused Q/K L2-Norm + qkDot[0..15] directly in workF[0..4095] (ZERO SCR_GHEAD GM roundtrip!)
        PipeBarrier<PIPE_V>();
        {
            __ubuf__ float* _qf  = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
            __ubuf__ float* _kf  = reinterpret_cast<__ubuf__ float*>(workF[2048].GetPhyAddr());
            __ubuf__ float* _dot = reinterpret_cast<__ubuf__ float*>(smF[4096].GetPhyAddr());
            __VEC_SCOPE__ {
                uint32_t cnt64 = 64u, cnt1 = 1u;
                Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                Reg::RegTensor<float> q0, q1, k0, k1, s0, r0v, sc, vOne, vInv128;
                Reg::Duplicate(vOne, 1.0f, m1);
                Reg::Duplicate(vInv128, 0.0883883476f, m1);
                #pragma nounroll
                for (uint32_t hk = 0; hk < 16u; ++hk) {
                    uint32_t o = hk * 128u;
                    Reg::LoadAlign(q0, _qf + o);        Reg::LoadAlign(q1, _qf + o + 64u);
                    Reg::Mul(s0, q0, q0, m64);          Reg::Mula(s0, q1, q1, m64);
                    Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                    Reg::Adds(r0v, r0v, 1e-6f, m1);     Reg::Sqrt(r0v, r0v, m1);
                    Reg::Div(r0v, vInv128, r0v, m1);    Reg::Duplicate(sc, r0v, m64);
                    Reg::Mul(q0, q0, sc, m64);          Reg::Mul(q1, q1, sc, m64);
                    Reg::StoreAlign(_qf + o, q0, m64);  Reg::StoreAlign(_qf + o + 64u, q1, m64);

                    Reg::LoadAlign(k0, _kf + o);        Reg::LoadAlign(k1, _kf + o + 64u);
                    Reg::Mul(s0, k0, k0, m64);          Reg::Mula(s0, k1, k1, m64);
                    Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                    Reg::Adds(r0v, r0v, 1e-6f, m1);     Reg::Sqrt(r0v, r0v, m1);
                    Reg::Div(r0v, vOne, r0v, m1);       Reg::Duplicate(sc, r0v, m64);
                    Reg::Mul(k0, k0, sc, m64);          Reg::Mul(k1, k1, sc, m64);
                    Reg::StoreAlign(_kf + o, k0, m64);  Reg::StoreAlign(_kf + o + 64u, k1, m64);

                    Reg::Mul(s0, q0, k0, m64);          Reg::Mula(s0, q1, k1, m64);
                    Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                    Reg::StoreAlign(_dot + hk * 8u, r0v, m1);
                }
            }
        }
        // 1-VF Fused Beta & Decay (32 floats, 0 loops, 0 BAR.ALL!)
        WaitFlag<HardEvent::MTE2_V>(2);
        {
            __ubuf__ float* _ax = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
            __VEC_SCOPE__ {
                uint32_t cnt32 = 32u; Reg::MaskReg m32 = Reg::UpdateMask<float>(cnt32);
                Reg::RegTensor<float> vb, va, vsa, vdt, t, x, ax, mx, vOne;
                Reg::Duplicate(vOne, 1.0f, m32);
                Reg::LoadAlign(vb,  _ax);
                Reg::LoadAlign(va,  _ax + 32u);
                Reg::LoadAlign(vsa, _ax + 64u);
                Reg::LoadAlign(vdt, _ax + 96u);
                Reg::Maxs(t, vb, -40.0f, m32);  Reg::Mins(t, t, 40.0f, m32);
                Reg::Neg(t, t, m32);            Reg::Exp(t, t, m32);
                Reg::Adds(t, t, 1.0f, m32);     Reg::Div(t, vOne, t, m32);
                Reg::StoreAlign(_ax + 128u, t, m32);
                Reg::Add(x, va, vdt, m32);
                Reg::Abs(ax, x, m32);           Reg::Neg(ax, ax, m32);
                Reg::Exp(ax, ax, m32);          Reg::Adds(ax, ax, 1.0f, m32);
                Reg::Ln(ax, ax, m32);           Reg::Maxs(mx, x, 0.0f, m32);
                Reg::Add(ax, ax, mx, m32);      Reg::Mul(ax, ax, vsa, m32);
                Reg::Exp(ax, ax, m32);
                Reg::StoreAlign(_ax + 192u, ax, m32);
            }
        }
        PipeBarrier<PIPE_ALL>();
        float qkDots[16];
        for (uint32_t hk = 0; hk < 16u; ++hk) qkDots[hk] = smF.GetValue(4096u + hk * 8u);
        float betas[32], decs[32];
        for (uint32_t hv = 0; hv < 32u; ++hv) {
            betas[hv] = auxF.GetValue(128u + hv);
            decs[hv]  = auxF.GetValue(192u + hv);
        }

        int64_t tNorm1End = GetSystemCycle();
        if (cmdHdr.GetValue(18) == 1) pmu[5] += tNorm1End - tConvEnd;
        if (cmdHdr.GetValue(18) == 2) xray[5] += tNorm1End - t1;
        uint32_t sBaseF = stOff + 24576u;
        {
            // V30 BIT-EXACT FRACTAL_ZN HYBRID CUBE-PASS1 + VECTOR-PASS2 FP16 GDN:
            //   - S layout in GM/L1/UB: [k1=0..7, v1=0..7, v0=0..15, k0=0..15] == native L0B FRACTAL_ZN!
            //   - Pass 1: ONE single LoadData(bL0H[0], bL1Half[l1HeadOff], repeatTimes=64, srcStride=1)
            //             (dav-l300 LoadData2DL12L0BCal hardcodes transpose=0 -> FRACTAL_ZN is exact & fastest!)
            //   - Pass 2: kRep (Copy 8x16) + dRep (Brcb d[0..127] x16) -> 4-stripe k1=0..3 & k1=4..7 vector update!
            uint32_t sBaseH = sBaseF * 2u;
            DataCopyParams gm2l1_256k{8, 1024, 0, 0};
            DataCopyParams l12ub_16k{1, 512, 0, 0};
            DataCopyParams cp4k{1, 128, 0, 0};
            DataCopyParams cpOut2{1, 16, 0, 0};
            BrcbRepeatParams brcbP{1, 8};
            CopyRepeatParams cpRow0P{1, 1, 16, 1};
            CopyRepeatParams repKP{1, 1, 1, 0};
            LocalTensor<half> workH = workUb.Get<half>();
            LocalTensor<half> aL1H  = aBufL1.Get<half>();
            LocalTensor<half> aL0H  = aBufL0.Get<half>();
            LocalTensor<half> bL0H  = bBufL0.Get<half>();
            LocalTensor<half> cL0H  = cBufL0.Get<half>();

            LoadData2DParams lpA8{};  lpA8.startIndex = 0;  lpA8.repeatTimes = 8;  lpA8.srcStride = 1; lpA8.dstGap = 0; lpA8.ifTranspose = false;
            LoadData2DParams lpB64{}; lpB64.startIndex = 0; lpB64.repeatTimes = 64; lpB64.srcStride = 1; lpB64.dstGap = 0; lpB64.ifTranspose = false;
            MmadParams mmP1{}; mmP1.m = 16; mmP1.n = 128; mmP1.k = 128; mmP1.cmatrixInitVal = true;
            FixpipeParamsV220 fpP1{};
            fpP1.mSize = 2; fpP1.nSize = 128; fpP1.srcStride = 16; fpP1.dstStride = 128;
            fpP1.ndNum = 1; fpP1.quantPre = QuantMode_t::NoQuant;

            WaitFlag<HardEvent::MTE3_V>(3);
            Cast(partialH[0], workF[0], RoundMode::CAST_NONE, 8192);
            PipeBarrier<PIPE_V>();
            LocalTensor<half> a1Ub  = workH[0];
            LocalTensor<half> kmOut = workH[2048];
            LocalTensor<half> kRep  = workH[4096]; // 8 x 128 = 1024 halfs (2 KiB)
            LocalTensor<half> dRep  = workH[6144]; // 128 x 16 = 2048 halfs (4 KiB)
            Duplicate(a1Ub, static_cast<half>(0.0f), 2048);

            // Patch C1b: Overlap batch-0 256KB DMA with 1-VF kRep prebuild (bL1[524288]) + 2-batch 32KB aL1H pack
            //   + CopyGmToL1_Fast/CopyL1ToUb_Fast/LoadL1ToL0B_32K + bL0H ping-pong! (Kills 256 Copy VFs + 16 MTE3 stalls/L!)
            SetFlag<HardEvent::MTE1_MTE2>(0); SetFlag<HardEvent::MTE1_MTE2>(1);
            SetFlag<HardEvent::V_MTE1>(0);    SetFlag<HardEvent::V_MTE1>(1);
            SetFlag<HardEvent::MTE3_MTE1>(0); SetFlag<HardEvent::MTE3_MTE1>(1);

            WaitFlag<HardEvent::MTE1_MTE2>(0);
            CopyGmToL1_Fast(bL1[0], state_gm + static_cast<uint64_t>(sBaseH) * 2ULL, 262144u);
            SetFlag<HardEvent::MTE2_MTE1>(0);

            // 1-VF prebuild ALL 16 hk kReps (32 KiB) into smH -> bL1[524288..557055] (kills 256 Copy VFs/layer!)
            {
                __ubuf__ half* _kSrc = reinterpret_cast<__ubuf__ half*>(partialH[2048].GetPhyAddr());
                __ubuf__ half* _kDst = reinterpret_cast<__ubuf__ half*>(smH[0].GetPhyAddr());
                __VEC_SCOPE__ {
                    uint32_t cnt16b = 16u; Reg::MaskReg m16b = Reg::UpdateMask<half>(cnt16b);
                    Reg::RegTensor<half> v;
                    #pragma nounroll
                    for (uint32_t hk = 0; hk < 16u; ++hk) {
                        #pragma nounroll
                        for (uint32_t k1 = 0; k1 < 8u; ++k1) {
                            Reg::LoadAlign(v, _kSrc + hk * 128u + k1 * 16u);
                            __ubuf__ half* dst = _kDst + hk * 1024u + k1 * 128u;
                            Reg::StoreAlign(dst,        v, m16b); Reg::StoreAlign(dst + 16u,  v, m16b);
                            Reg::StoreAlign(dst + 32u,  v, m16b); Reg::StoreAlign(dst + 48u,  v, m16b);
                            Reg::StoreAlign(dst + 64u,  v, m16b); Reg::StoreAlign(dst + 80u,  v, m16b);
                            Reg::StoreAlign(dst + 96u,  v, m16b); Reg::StoreAlign(dst + 112u, v, m16b);
                        }
                    }
                }
            }
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[524288].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ void*>(smH[0].GetPhyAddr()), 0, 1, 1024u, 0, 0);
#endif
            SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);

            // 2-batch 32KB aL1H pack (2 VFs + 2 MTE3 bursts instead of 32 Copy VFs + 16 serial MTE3 stalls!)
            Duplicate(smH[0], static_cast<half>(0.0f), 16384);
            PipeBarrier<PIPE_V>();
            for (uint32_t halfG = 0; halfG < 2u; ++halfG) {
                __ubuf__ half* _qSrc = reinterpret_cast<__ubuf__ half*>(partialH[halfG * 1024u].GetPhyAddr());
                __ubuf__ half* _kSrc = reinterpret_cast<__ubuf__ half*>(partialH[2048u + halfG * 1024u].GetPhyAddr());
                __ubuf__ half* _aDst = reinterpret_cast<__ubuf__ half*>(smH[0].GetPhyAddr());
                __VEC_SCOPE__ {
                    uint32_t cnt16b = 16u; Reg::MaskReg m16b = Reg::UpdateMask<half>(cnt16b);
                    Reg::RegTensor<half> vk, vq;
                    #pragma nounroll
                    for (uint32_t j = 0; j < 8u; ++j) {
                        #pragma nounroll
                        for (uint32_t k1 = 0; k1 < 8u; ++k1) {
                            Reg::LoadAlign(vk, _kSrc + j * 128u + k1 * 16u);
                            Reg::LoadAlign(vq, _qSrc + j * 128u + k1 * 16u);
                            __ubuf__ half* dst = _aDst + j * 2048u + k1 * 256u;
                            Reg::StoreAlign(dst,       vk, m16b);
                            Reg::StoreAlign(dst + 16u, vq, m16b);
                        }
                    }
                }
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1H[halfG * 16384u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(smH[0].GetPhyAddr()), 0, 1, 1024u, 0, 0);
#endif
                SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);
            }
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            LoadData2DParams lpA128{}; lpA128.startIndex = 0; lpA128.repeatTimes = 128; lpA128.srcStride = 1; lpA128.dstGap = 0; lpA128.ifTranspose = false;
            LoadData(aL0H[0], aL1H[0], lpA128);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);

            __ubuf__ half* _s0    = reinterpret_cast<__ubuf__ half*>(smH[0].GetPhyAddr());
            __ubuf__ half* _s1    = reinterpret_cast<__ubuf__ half*>(smH[8192].GetPhyAddr());
            __ubuf__ half* _dRepP = reinterpret_cast<__ubuf__ half*>(dRep[0].GetPhyAddr());
            __ubuf__ half* _dHp   = reinterpret_cast<__ubuf__ half*>(workH[12160].GetPhyAddr());

            // Patch C1c: Zero-stall reordered Cube+Vector+MTE3 pipeline + fpP1.mSize=2 + cross-batch loc==7 prefetch!
            // Prime batch 0 ready + launch batch 1 DMA + prime Cube Pass 1 for (batch=0, loc=0)
            WaitFlag<HardEvent::MTE2_MTE1>(0);
            WaitFlag<HardEvent::MTE1_MTE2>(1);
            CopyGmToL1_Fast(bL1[262144u], state_gm + static_cast<uint64_t>(sBaseH + 8u * 16384u) * 2ULL, 262144u);
            SetFlag<HardEvent::MTE2_MTE1>(1);
            LoadL1ToL0B_32K(bL0[0], bL1[0]);
            SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
            Mmad(cL0H, aL0H[0], bL0H[0], mmP1);
            SetFlag<HardEvent::M_FIX>(0);

            for (uint32_t batch = 0; batch < 4u; ++batch) {
                uint32_t bp = batch & 1u, bn = bp ^ 1u;

                for (uint32_t loc = 0; loc < 8u; ++loc) {
                    uint32_t hv = batch * 8u + loc;
                    uint32_t hk = hv & 15u;
                    uint32_t pp = loc & 1u;
                    uint32_t npp = pp ^ 1u;
                    half  decH    = static_cast<half>(decs[hv]);
                    half  negDecH = static_cast<half>(-decs[hv]);
                    half  betaH   = static_cast<half>(betas[hv]);
                    half  qkDotH  = static_cast<half>(qkDots[hk]);
                    uint32_t hOffH = sBaseH + hv * 16384u;
                    uint32_t l1HeadOff = bp * 131072u + loc * 16384u;

                    // 1) Drain Cube Pass 1 (mSize=2 -> 512B) IMMEDIATELY with ZERO wait on prev head's MTE3!
                    WaitFlag<HardEvent::M_FIX>(0);
                    Fixpipe<half, half, CFG_ROW_MAJOR>(outL1[pp * 2048u], cL0H, fpP1);
                    SetFlag<HardEvent::FIX_M>(0);
                    SetFlag<HardEvent::FIX_MTE1>(0); WaitFlag<HardEvent::FIX_MTE1>(0);
                    CopyL1ToUb_Fast(kmOut[pp * 256u], outL1[pp * 2048u], 16u);
                    SetFlag<HardEvent::MTE1_V>(2);

                    // 2) Launch Cube Pass 1 for loc+1 IMMEDIATELY (while prev head's MTE3 finishes in background!)
                    if (loc + 1u < 8u) {
                        uint32_t nhv = hv + 1u;
                        uint32_t nhk = nhv & 15u;
                        LoadL1ToL0B_32K(bL0[npp * 32768u], bL1[bp * 262144u + (loc + 1u) * 32768u]);
                        SetFlag<HardEvent::MTE1_M>(static_cast<uint8_t>(npp));
                        WaitFlag<HardEvent::MTE1_M>(static_cast<uint8_t>(npp));
                        WaitFlag<HardEvent::FIX_M>(0);
                        Mmad(cL0H, aL0H[nhk * 2048u], bL0H[npp * 16384u], mmP1);
                        SetFlag<HardEvent::M_FIX>(0);
                    }

                    // 3) Load smH[0] + ping-pong kRep[pp] on MTE1, overlapped with dH/qA + Brcb on PIPE_V!
                    WaitFlag<HardEvent::V_MTE1>(0);
                    WaitFlag<HardEvent::MTE3_MTE1>(0);
                    CopyL1ToUb_Fast(smH[0], bL1Half[l1HeadOff], 512u);
                    CopyL1ToUb_Fast(kRep[pp * 1024u], bL1Half[262144u + hk * 1024u], 64u);
                    SetFlag<HardEvent::MTE1_V>(0);

                    __ubuf__ half* _vHp     = reinterpret_cast<__ubuf__ half*>(partialH[4096u + hv * 128u].GetPhyAddr());
                    __ubuf__ half* _sqOutH  = reinterpret_cast<__ubuf__ half*>(workH[12288u + hv * 128u].GetPhyAddr());
                    __ubuf__ half* _kmP     = reinterpret_cast<__ubuf__ half*>(kmOut[pp * 256u].GetPhyAddr());
                    __ubuf__ half* _sqP     = reinterpret_cast<__ubuf__ half*>(kmOut[pp * 256u + 128u].GetPhyAddr());
                    __ubuf__ half* _kRepCur = reinterpret_cast<__ubuf__ half*>(kRep[pp * 1024u].GetPhyAddr());

                    WaitFlag<HardEvent::MTE1_V>(2);
                    __VEC_SCOPE__ {
                        uint32_t cnt16 = 128u; Reg::MaskReg m16 = Reg::UpdateMask<half>(cnt16);
                        Reg::RegTensor<half> kA, qA, dH;
                        Reg::LoadAlign(kA, _kmP);
                        Reg::LoadAlign(qA, _sqP);
                        Reg::LoadAlign(dH, _vHp);
                        Reg::Axpy(dH, kA, negDecH, m16);
                        Reg::Muls(dH, dH, betaH, m16);
                        Reg::Muls(qA, qA, decH, m16);
                        Reg::Axpy(qA, dH, qkDotH, m16);
                        Reg::StoreAlign(_sqOutH, qA, m16);
                        Reg::StoreAlign(_dHp, dH, m16);
                    }
                    PipeBarrier<PIPE_V>();
                    Brcb(dRep, workH[12160], 16, brcbP);
                    PipeBarrier<PIPE_V>();

                    // 4) Load smH[8192] on MTE1 (overlapped with smH[0] VF!) + cross-batch prefetch at loc==7!
                    WaitFlag<HardEvent::V_MTE1>(1);
                    WaitFlag<HardEvent::MTE3_MTE1>(1);
                    CopyL1ToUb_Fast(smH[8192], bL1Half[l1HeadOff + 8192u], 512u);
                    SetFlag<HardEvent::MTE1_V>(1);

                    if (loc == 7u) {
                        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(bp));
                        if (batch + 1u < 4u) {
                            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(bn));
                            if (batch + 2u < 4u) {
                                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(bp));
                                CopyGmToL1_Fast(bL1[bp * 262144u], state_gm + static_cast<uint64_t>(sBaseH + (batch + 2u) * 8u * 16384u) * 2ULL, 262144u);
                                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(bp));
                            }
                            uint32_t nhv0 = (batch + 1u) * 8u;
                            uint32_t nhk0 = nhv0 & 15u;
                            LoadL1ToL0B_32K(bL0[0], bL1[bn * 262144u]);
                            SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
                            WaitFlag<HardEvent::FIX_M>(0);
                            Mmad(cL0H, aL0H[nhk0 * 2048u], bL0H[0], mmP1);
                            SetFlag<HardEvent::M_FIX>(0);
                        } else {
                            WaitFlag<HardEvent::FIX_M>(0);
                        }
                    }

                    WaitFlag<HardEvent::MTE1_V>(0);
                    __VEC_SCOPE__ {
                        uint32_t cnt16 = 128u; Reg::MaskReg m16 = Reg::UpdateMask<half>(cnt16);
                        Reg::RegTensor<half> k0v, k1v, k2v, k3v, dv, sh0, sh1, sh2, sh3;
                        Reg::LoadAlign(k0v, _kRepCur);        Reg::LoadAlign(k1v, _kRepCur + 128u);
                        Reg::LoadAlign(k2v, _kRepCur + 256u); Reg::LoadAlign(k3v, _kRepCur + 384u);
                        #pragma nounroll
                        for (uint16_t rr = 0; rr < 16; ++rr) {
                            uint32_t ro = static_cast<uint32_t>(rr) * 128u;
                            Reg::LoadAlign(dv, _dRepP + ro);
                            Reg::LoadAlign(sh0, _s0 + ro);         Reg::LoadAlign(sh1, _s0 + 2048u + ro);
                            Reg::LoadAlign(sh2, _s0 + 4096u + ro); Reg::LoadAlign(sh3, _s0 + 6144u + ro);
                            Reg::Muls(sh0, sh0, decH, m16); Reg::Muls(sh1, sh1, decH, m16);
                            Reg::Muls(sh2, sh2, decH, m16); Reg::Muls(sh3, sh3, decH, m16);
                            Reg::Mula(sh0, dv, k0v, m16); Reg::Mula(sh1, dv, k1v, m16);
                            Reg::Mula(sh2, dv, k2v, m16); Reg::Mula(sh3, dv, k3v, m16);
                            Reg::StoreAlign(_s0 + ro,         sh0, m16); Reg::StoreAlign(_s0 + 2048u + ro, sh1, m16);
                            Reg::StoreAlign(_s0 + 4096u + ro, sh2, m16); Reg::StoreAlign(_s0 + 6144u + ro, sh3, m16);
                        }
                    }
                    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                    DataCopy(gStH[hOffH], smH[0], 8192u);
                    SetFlag<HardEvent::MTE3_MTE1>(0);
                    SetFlag<HardEvent::V_MTE1>(0);

                    WaitFlag<HardEvent::MTE1_V>(1);
                    __VEC_SCOPE__ {
                        uint32_t cnt16 = 128u; Reg::MaskReg m16 = Reg::UpdateMask<half>(cnt16);
                        Reg::RegTensor<half> k0v, k1v, k2v, k3v, dv, sh0, sh1, sh2, sh3;
                        Reg::LoadAlign(k0v, _kRepCur + 512u); Reg::LoadAlign(k1v, _kRepCur + 640u);
                        Reg::LoadAlign(k2v, _kRepCur + 768u); Reg::LoadAlign(k3v, _kRepCur + 896u);
                        #pragma nounroll
                        for (uint16_t rr = 0; rr < 16; ++rr) {
                            uint32_t ro = static_cast<uint32_t>(rr) * 128u;
                            Reg::LoadAlign(dv, _dRepP + ro);
                            Reg::LoadAlign(sh0, _s1 + ro);         Reg::LoadAlign(sh1, _s1 + 2048u + ro);
                            Reg::LoadAlign(sh2, _s1 + 4096u + ro); Reg::LoadAlign(sh3, _s1 + 6144u + ro);
                            Reg::Muls(sh0, sh0, decH, m16); Reg::Muls(sh1, sh1, decH, m16);
                            Reg::Muls(sh2, sh2, decH, m16); Reg::Muls(sh3, sh3, decH, m16);
                            Reg::Mula(sh0, dv, k0v, m16); Reg::Mula(sh1, dv, k1v, m16);
                            Reg::Mula(sh2, dv, k2v, m16); Reg::Mula(sh3, dv, k3v, m16);
                            Reg::StoreAlign(_s1 + ro,         sh0, m16); Reg::StoreAlign(_s1 + 2048u + ro, sh1, m16);
                            Reg::StoreAlign(_s1 + 4096u + ro, sh2, m16); Reg::StoreAlign(_s1 + 6144u + ro, sh3, m16);
                        }
                    }
                    SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
                    DataCopy(gStH[hOffH + 8192u], smH[8192], 8192u);
                    SetFlag<HardEvent::MTE3_MTE1>(1);
                    SetFlag<HardEvent::V_MTE1>(1);
                }
            }
            WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
            WaitFlag<HardEvent::V_MTE1>(0);    WaitFlag<HardEvent::V_MTE1>(1);
            WaitFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(1);
            PipeBarrier<PIPE_ALL>();
        }
        int64_t tSEnd = GetSystemCycle();
        if (cmdHdr.GetValue(18) == 1) pmu[6] += tSEnd - tNorm1End;
        if (cmdHdr.GetValue(18) == 2) xray[6] += tSEnd - tNorm1End;
        // Patch C1a: 1-VF Fused zg (per-head RmsNorm + ssmNorm + sigmoid(z) gate; kills 76 VFs + 4 BAR.ALL+DCCI!)
        {
            DataCopy(smF[0], gSt[SCR_QKVZ + 8192u], 4096u);
            SetFlag<HardEvent::MTE2_V>(0);
        }
        {
            Cast(workF[0], workUb.Get<half>()[12288], RoundMode::CAST_NONE, 4096);
            PipeBarrier<PIPE_V>();
        }
        WaitFlag<HardEvent::MTE2_V>(0);
        {
            __ubuf__ float* _wf = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
            __ubuf__ float* _zf = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
            __ubuf__ float* _nw = reinterpret_cast<__ubuf__ float*>(auxF[256].GetPhyAddr());
            __VEC_SCOPE__ {
                uint32_t cnt64 = 64u, cnt1 = 1u;
                Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                Reg::RegTensor<float> nw0, nw1, x0, x1, z0, z1, s0, r0v, sc, vOne;
                Reg::Duplicate(vOne, 1.0f, m1);
                Reg::LoadAlign(nw0, _nw); Reg::LoadAlign(nw1, _nw + 64u);
                #pragma nounroll
                for (uint32_t hv = 0; hv < 32u; ++hv) {
                    uint32_t o = hv * 128u;
                    Reg::LoadAlign(x0, _wf + o);    Reg::LoadAlign(x1, _wf + o + 64u);
                    Reg::Mul(s0, x0, x0, m64);      Reg::Mula(s0, x1, x1, m64);
                    Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                    Reg::Muls(r0v, r0v, 0.0078125f, m1);
                    Reg::Adds(r0v, r0v, 1e-6f, m1); Reg::Sqrt(r0v, r0v, m1);
                    Reg::Div(r0v, vOne, r0v, m1);   Reg::Duplicate(sc, r0v, m64);
                    Reg::Mul(x0, x0, sc, m64);      Reg::Mul(x1, x1, sc, m64);
                    Reg::Mul(x0, x0, nw0, m64);     Reg::Mul(x1, x1, nw1, m64);
                    Reg::LoadAlign(z0, _zf + o);    Reg::LoadAlign(z1, _zf + o + 64u);
                    Reg::Maxs(z0, z0, -40.0f, m64); Reg::Mins(z0, z0, 40.0f, m64);
                    Reg::Neg(z0, z0, m64);          Reg::Exp(z0, z0, m64);
                    Reg::Adds(z0, z0, 1.0f, m64);   Reg::Div(x0, x0, z0, m64);
                    Reg::Maxs(z1, z1, -40.0f, m64); Reg::Mins(z1, z1, 40.0f, m64);
                    Reg::Neg(z1, z1, m64);          Reg::Exp(z1, z1, m64);
                    Reg::Adds(z1, z1, 1.0f, m64);   Reg::Div(x1, x1, z1, m64);
                    Reg::StoreAlign(_wf + o, x0, m64); Reg::StoreAlign(_wf + o + 64u, x1, m64);
                }
            }
        }
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[SCR_XN_L1_BYTE].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ void*>(workF[0].GetPhyAddr()), 0, 1, 512u, 0, 0);
#endif
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
        }
        int64_t tGdnEnd = GetSystemCycle();
        if (cmdHdr.GetValue(18) == 1) pmu[5] += tGdnEnd - tSEnd;
        if (cmdHdr.GetValue(18) == 2) xray[7] += tGdnEnd - tSEnd;
        pmu[3] += tGdnEnd - t1;

        int64_t t2 = GetSystemCycle();
        if (bFmt == 9u) {
            GemvFlexW4_B128(tb, bOff, 8u, 8u, X_FROM_L1_MAGIC, SCR_BLK, 0u, 1.0f, false);
        } else {
            GemvSymW4_B128(tb, bOff, 8u, 8u, X_FROM_L1_MAGIC, SCR_BLK, 0u, 1.0f, false);
        }
        int64_t dtAoG = GetSystemCycle() - t2;
        pmu[2] += dtAoG;
        if (cmdHdr.GetValue(18) == 2) xray[8] += dtAoG;
    }
