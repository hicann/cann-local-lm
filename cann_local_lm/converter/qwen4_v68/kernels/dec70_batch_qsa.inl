    __aicore__ __attribute__((noinline)) void RunQsa_Batch(uint32_t tb, uint32_t stOff, uint32_t startPos, uint32_t maxCtx, uint32_t aFmt, uint32_t bFmt, uint32_t kvFmt, uint32_t aOff, uint32_t bOff, uint32_t kOff, uint32_t vOff, uint32_t qNormOff, uint32_t kNormOff, uint32_t S) {
        int64_t t0 = GetSystemCycle();
        // 1) Batched Q, K, V (1x DRAM for ALL S tokens!)
        if (aFmt == 9u) {
            GemvFlexW4_B128_Batch(tb, aOff, 32u, 4u, SCR_B_X, 2048u, SCR_B_QKVZ, 12288u, S, false);
        } else {
            GemvSymW4_B128_Batch(tb, aOff, 32u, 4u, SCR_B_X, 2048u, SCR_B_QKVZ, 12288u, S, false);
        }
        if (kvFmt == 9u) {
            GemvFlexW4_B128_Batch(tb, kOff, 2u, 4u, SCR_B_X, 2048u, SCR_B_KCUR, 512u, S, (aFmt == 9u));
            GemvFlexW4_B128_Batch(tb, vOff, 2u, 4u, SCR_B_X, 2048u, SCR_B_VCUR, 512u, S, true);
        } else {
            GemvSymW4_B128_Batch(tb, kOff, 2u, 4u, SCR_B_X, 2048u, SCR_B_KCUR, 512u, S, (aFmt == 7u));
            GemvSymW4_B128_Batch(tb, vOff, 2u, 4u, SCR_B_X, 2048u, SCR_B_VCUR, 512u, S, true);
        }
        {
            int64_t _dap = GetSystemCycle() - t0;
            pmu[2] += _dap;
            xray24[13] += _dap;
        }

        int64_t t1 = GetSystemCycle();
        uint32_t sparseSelChB = 0u, sparseSafeEndB = 0u;
        {
            uint32_t flB = static_cast<uint32_t>(cmdHdr.GetValue(3));
            if (((flB & 524288u) != 0u) && ((flB & 2048u) != 0u)) {
                sparseSelChB = RunSparseIndexer_Prepare(curLayerIdx >> 2u, startPos, maxCtx, S, SCR_B_X, flB, sparseSafeEndB);
            }
        }
        int64_t tPre0 = GetSystemCycle();
        // 2) Exact FP32 Q/K Norm + RoPE + Causal KV Append + 1x L1 KV Preload Attention for t = 0..S-1
        GlobalTensor<float> gQn, gKn;
        gQn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[tb] + qNormOff), 256u);
        gKn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[tb] + kNormOff), 256u);
        const bool fp16Kv = (static_cast<uint32_t>(cmdHdr.GetValue(3)) & 2048u) != 0u;
        const uint32_t ropeCosBase = SCR_ROPE_COS_16K;
        const uint32_t ropeSinBase = SCR_ROPE_SIN_16K;
        uint32_t kBase  = stOff;
        uint32_t vBase  = stOff + maxCtx * 512u;
        uint32_t kBaseH = stOff * 2u;
        uint32_t vBaseH = stOff * 2u + maxCtx * 512u;
        uint32_t endLen = startPos + S;

        if (!fp16Kv && endLen <= 400u) {
            DataCopy(auxF[0],   gQn[0], 256u);
            DataCopy(auxF[256], gKn[0], 256u);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t t = 0; t < S; ++t) {
                uint32_t posT = startPos + t;
                DataCopy(ropeCos, gSt[ropeCosBase + posT * 32u], 32u);
                DataCopy(ropeSin, gSt[ropeSinBase + posT * 32u], 32u);
                DataCopy(workF[0], gSt[SCR_B_QKVZ + t * 12288u], 8192u);
                DataCopy(smF[0],   gSt[SCR_B_KCUR + t * 512u],   512u);
                DataCopy(smF[512], gSt[SCR_B_VCUR + t * 512u],   512u);
                PipeBarrier<PIPE_ALL>();

                Mul(smF[1024], smF[0], smF[0], 512); PipeBarrier<PIPE_V>();
                BlockReduceSum(partialF[0], smF[1024], 8, 64, 1, 1, 8); PipeBarrier<PIPE_V>();
                WholeReduceSum(partialF[64], partialF[0], 32, 2, 1, 1, 4); PipeBarrier<PIPE_V>();
                Muls(partialF[64], partialF[64], 0.00390625f, 8); PipeBarrier<PIPE_V>();
                Adds(partialF[64], partialF[64], 1e-6f, 8); PipeBarrier<PIPE_V>();
                Sqrt(partialF[72], partialF[64], 8); PipeBarrier<PIPE_ALL>();
                for (uint32_t kh = 0; kh < 2u; ++kh) Muls(smF[kh * 256u], smF[kh * 256u], 1.0f / partialF.GetValue(72u + kh), 256);
                PipeBarrier<PIPE_V>();
                for (uint32_t kh = 0; kh < 2u; ++kh) Mul(smF[kh * 256u], smF[kh * 256u], auxF[256], 256);
                PipeBarrier<PIPE_V>();
                for (uint32_t kh = 0; kh < 2u; ++kh) {
                    uint32_t kb = kh * 256u;
                    Mul(partialF[kh * 128u + 0u],  smF[kb],       ropeCos, 32);
                    Mul(partialF[kh * 128u + 32u], smF[kb + 32u], ropeSin, 32);
                    Mul(partialF[kh * 128u + 64u], smF[kb + 32u], ropeCos, 32);
                    Mul(partialF[kh * 128u + 96u], smF[kb],       ropeSin, 32);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t kh = 0; kh < 2u; ++kh) {
                    uint32_t kb = kh * 256u;
                    Sub(smF[kb],       partialF[kh * 128u + 0u],  partialF[kh * 128u + 32u], 32);
                    Add(smF[kb + 32u], partialF[kh * 128u + 64u], partialF[kh * 128u + 96u], 32);
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(gSt[kBase + posT * 512u], smF[0],   512u);
                DataCopy(gSt[vBase + posT * 512u], smF[512], 512u);
                PipeBarrier<PIPE_ALL>();

                for (uint32_t qh = 0; qh < 16u; ++qh) Mul(smF[qh * 256u], workF[qh * 512u], workF[qh * 512u], 256);
                PipeBarrier<PIPE_V>();
                BlockReduceSum(partialF[0], smF[0], 64, 64, 1, 1, 8); PipeBarrier<PIPE_V>();
                WholeReduceSum(smF[4096], partialF[0], 32, 16, 1, 1, 4); PipeBarrier<PIPE_V>();
                Muls(smF[4096], smF[4096], 0.00390625f, 16); PipeBarrier<PIPE_V>();
                Adds(smF[4096], smF[4096], 1e-6f, 16); PipeBarrier<PIPE_V>();
                Sqrt(smF[4160], smF[4096], 16); PipeBarrier<PIPE_ALL>();
                for (uint32_t qh = 0; qh < 16u; ++qh) Muls(smF[qh * 256u], workF[qh * 512u], 1.0f / smF.GetValue(4160u + qh), 256);
                PipeBarrier<PIPE_V>();
                for (uint32_t qh = 0; qh < 16u; ++qh) Mul(smF[qh * 256u], smF[qh * 256u], auxF[0], 256);
                PipeBarrier<PIPE_V>();
                for (uint32_t qh = 0; qh < 16u; ++qh) {
                    uint32_t qb = qh * 256u;
                    Mul(partialF[qh * 128u + 0u],  smF[qb],       ropeCos, 32);
                    Mul(partialF[qh * 128u + 32u], smF[qb + 32u], ropeSin, 32);
                    Mul(partialF[qh * 128u + 64u], smF[qb + 32u], ropeCos, 32);
                    Mul(partialF[qh * 128u + 96u], smF[qb],       ropeSin, 32);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t qh = 0; qh < 16u; ++qh) {
                    uint32_t qb = qh * 256u;
                    Sub(smF[qb],       partialF[qh * 128u + 0u],  partialF[qh * 128u + 32u], 32);
                    Add(smF[qb + 32u], partialF[qh * 128u + 64u], partialF[qh * 128u + 96u], 32);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t qh = 0; qh < 16u; ++qh) Adds(partialF[qh * 256u], workF[qh * 512u + 256u], 0.0f, 256);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gSt[SCR_B_QKVZ + t * 12288u],         smF[0],      4096u);
                DataCopy(gSt[SCR_B_QKVZ + t * 12288u + 4096u], partialF[0], 4096u);
                PipeBarrier<PIPE_ALL>();
            }
            LocalTensor<float> bL1F = bBufL1.Get<float>();
            CopyGmToL1_Fast(bL1[0], state_gm + static_cast<uint64_t>(kBase) * 4ULL, endLen * 2048u);
            PipeBarrier<PIPE_ALL>();
            const float qSc = 0.0625f;
            for (uint32_t t = 0; t < S; ++t) {
                uint32_t seqLen = startPos + t + 1u;
                uint32_t nBlks = (seqLen + 255u) >> 8u;
                DataCopy(workF[0], gSt[SCR_B_QKVZ + t * 12288u], 4096u);
                PipeBarrier<PIPE_ALL>();
                float qMx[16];
                for (uint32_t qh = 0; qh < 16u; ++qh) { qMx[qh] = -1e30f; auxF.SetValue(1536u + t * 16u + qh, 0.0f); }
                for (uint32_t blk = 0; blk < nBlks; ++blk) {
                    uint32_t bt0 = blk * 256u;
                    uint32_t blen = (seqLen - bt0 < 256u) ? (seqLen - bt0) : 256u;
                    uint32_t padLen = (blen + 63u) & ~63u;
                    uint32_t nChunks = (blen + 7u) >> 3u;
                    SetFlag<HardEvent::V_MTE1>(0); SetFlag<HardEvent::V_MTE1>(1);
                    WaitFlag<HardEvent::V_MTE1>(0);
                    uint32_t cLen0 = (blen < 8u) ? blen : 8u;
                    CopyL1ToUb_Fast(smF[0], bL1F[bt0 * 512u], static_cast<uint16_t>(cLen0 * 64u));
                    SetFlag<HardEvent::MTE1_V>(0);
                    __ubuf__ float* _qf    = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
                    __ubuf__ float* _scTmp = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
                    for (uint32_t c = 0; c < nChunks; ++c) {
                        uint32_t pp = c & 1u, pn = pp ^ 1u;
                        uint32_t cLen = (blen - c * 8u < 8u) ? (blen - c * 8u) : 8u;
                        if (c + 1u < nChunks) {
                            uint32_t nLen = (blen - (c + 1u) * 8u < 8u) ? (blen - (c + 1u) * 8u) : 8u;
                            WaitFlag<HardEvent::V_MTE1>(static_cast<uint8_t>(pn));
                            if (pn == 0u) CopyL1ToUb_Fast(smF[0],      bL1F[(bt0 + (c + 1u) * 8u) * 512u], static_cast<uint16_t>(nLen * 64u));
                            else          CopyL1ToUb_Fast(partialF[0], bL1F[(bt0 + (c + 1u) * 8u) * 512u], static_cast<uint16_t>(nLen * 64u));
                            SetFlag<HardEvent::MTE1_V>(static_cast<uint8_t>(pn));
                        }
                        WaitFlag<HardEvent::MTE1_V>(static_cast<uint8_t>(pp));
                        __ubuf__ float* _kv = reinterpret_cast<__ubuf__ float*>((pp == 0u ? smF[0] : partialF[0]).GetPhyAddr());
                        __VEC_SCOPE__ {
                            uint32_t cnt64 = 64u, cnt1 = 1u;
                            Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                            Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                            Reg::RegTensor<float> q00, q01, q02, q03, q10, q11, q12, q13;
                            Reg::RegTensor<float> q20, q21, q22, q23, q30, q31, q32, q33;
                            Reg::RegTensor<float> k0, k1, a0, a1, a2, a3, r0;
                            #pragma nounroll
                            for (uint32_t g = 0; g < 4u; ++g) {
                                uint32_t qh0 = g * 4u, kh = g >> 1u;
                                uint32_t qb0 = qh0 * 256u, qb1 = qb0 + 256u, qb2 = qb0 + 512u, qb3 = qb0 + 768u;
                                Reg::LoadAlign(q00, _qf + qb0);        Reg::LoadAlign(q01, _qf + qb0 + 64u);
                                Reg::LoadAlign(q02, _qf + qb0 + 128u); Reg::LoadAlign(q03, _qf + qb0 + 192u);
                                Reg::LoadAlign(q10, _qf + qb1);        Reg::LoadAlign(q11, _qf + qb1 + 64u);
                                Reg::LoadAlign(q12, _qf + qb1 + 128u); Reg::LoadAlign(q13, _qf + qb1 + 192u);
                                Reg::LoadAlign(q20, _qf + qb2);        Reg::LoadAlign(q21, _qf + qb2 + 64u);
                                Reg::LoadAlign(q22, _qf + qb2 + 128u); Reg::LoadAlign(q23, _qf + qb2 + 192u);
                                Reg::LoadAlign(q30, _qf + qb3);        Reg::LoadAlign(q31, _qf + qb3 + 64u);
                                Reg::LoadAlign(q32, _qf + qb3 + 128u); Reg::LoadAlign(q33, _qf + qb3 + 192u);
                                #pragma nounroll
                                for (uint32_t j = 0; j < cLen; ++j) {
                                    uint32_t kb = j * 512u + kh * 256u;
                                    Reg::LoadAlign(k0, _kv + kb);        Reg::LoadAlign(k1, _kv + kb + 64u);
                                    Reg::Mul(a0, q00, k0, m64);  Reg::Mul(a1, q10, k0, m64);
                                    Reg::Mul(a2, q20, k0, m64);  Reg::Mul(a3, q30, k0, m64);
                                    Reg::LoadAlign(k0, _kv + kb + 128u);
                                    Reg::Mula(a0, q01, k1, m64); Reg::Mula(a1, q11, k1, m64);
                                    Reg::Mula(a2, q21, k1, m64); Reg::Mula(a3, q31, k1, m64);
                                    Reg::LoadAlign(k1, _kv + kb + 192u);
                                    Reg::Mula(a0, q02, k0, m64); Reg::Mula(a1, q12, k0, m64);
                                    Reg::Mula(a2, q22, k0, m64); Reg::Mula(a3, q32, k0, m64);
                                    Reg::Mula(a0, q03, k1, m64); Reg::Mula(a1, q13, k1, m64);
                                    Reg::Mula(a2, q23, k1, m64); Reg::Mula(a3, q33, k1, m64);
                                    Reg::Reduce<Reg::ReduceType::SUM>(r0, a0, m64); Reg::Muls(r0, r0, qSc, m1);
                                    Reg::StoreAlign(_scTmp + ((qh0 + 0u) * 8u + j) * 8u, r0, m1);
                                    Reg::Reduce<Reg::ReduceType::SUM>(r0, a1, m64); Reg::Muls(r0, r0, qSc, m1);
                                    Reg::StoreAlign(_scTmp + ((qh0 + 1u) * 8u + j) * 8u, r0, m1);
                                    Reg::Reduce<Reg::ReduceType::SUM>(r0, a2, m64); Reg::Muls(r0, r0, qSc, m1);
                                    Reg::StoreAlign(_scTmp + ((qh0 + 2u) * 8u + j) * 8u, r0, m1);
                                    Reg::Reduce<Reg::ReduceType::SUM>(r0, a3, m64); Reg::Muls(r0, r0, qSc, m1);
                                    Reg::StoreAlign(_scTmp + ((qh0 + 3u) * 8u + j) * 8u, r0, m1);
                                }
                            }
                        }
                        SetFlag<HardEvent::V_MTE1>(static_cast<uint8_t>(pp));
                        PipeBarrier<PIPE_V>();
                        WholeReduceSum(auxF[1024], auxF[0], 1, 128, 1, 1, 1);
                        PipeBarrier<PIPE_V>();
                        {
                            __ubuf__ float* _src8 = reinterpret_cast<__ubuf__ float*>(auxF[1024].GetPhyAddr());
                            __ubuf__ float* _dst8 = reinterpret_cast<__ubuf__ float*>(smF[4096u + c * 8u].GetPhyAddr());
                            __VEC_SCOPE__ {
                                uint32_t cnt8 = 8u; Reg::MaskReg m8 = Reg::UpdateMask<float>(cnt8);
                                Reg::RegTensor<float> v8;
                                #pragma nounroll
                                for (uint32_t qh = 0; qh < 16u; ++qh) {
                                    Reg::LoadAlign(v8, _src8 + qh * 8u);
                                    Reg::StoreAlign(_dst8 + qh * 256u, v8, m8);
                                }
                            }
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    WaitFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(1);
                    if (blen < padLen) {
                        PipeBarrier<PIPE_ALL>();
                        for (uint32_t qh = 0; qh < 16u; ++qh)
                            for (uint32_t i = blen; i < padLen; ++i) smF.SetValue(4096u + qh * 256u + i, -1e30f);
                        PipeBarrier<PIPE_ALL>();
                    }
                    for (uint32_t qh = 0; qh < 16u; ++qh)
                        ReduceMax(auxF[1024u + qh * 8u], smF[4096u + qh * 256u], auxF[qh * 64u], static_cast<int32_t>(padLen), false);
                    PipeBarrier<PIPE_ALL>();
                    for (uint32_t qh = 0; qh < 16u; ++qh) {
                        float bm = auxF.GetValue(1024u + qh * 8u);
                        if (bm > qMx[qh]) qMx[qh] = bm;
                    }
                    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                    DataCopy(gSt[SCR_B_MGU + (t * 2u + blk) * 4096u], smF[4096], 4096u);
                    SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
                    SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
                }
                for (uint32_t blk = 0; blk < nBlks; ++blk) {
                    uint32_t bt0 = blk * 256u;
                    uint32_t blen = (seqLen - bt0 < 256u) ? (seqLen - bt0) : 256u;
                    uint32_t padLen = (blen + 63u) & ~63u;
                    if (nBlks > 1u) {
                        DataCopy(smF[4096], gSt[SCR_B_MGU + (t * 2u + blk) * 4096u], 4096u);
                        PipeBarrier<PIPE_ALL>();
                    }
                    if (blen < padLen) {
                        for (uint32_t qh = 0; qh < 16u; ++qh)
                            for (uint32_t i = blen; i < padLen; ++i) smF.SetValue(4096u + qh * 256u + i, qMx[qh] - 60.0f);
                        PipeBarrier<PIPE_ALL>();
                    }
                    for (uint32_t qh = 0; qh < 16u; ++qh) Adds(smF[4096u + qh * 256u], smF[4096u + qh * 256u], -qMx[qh], static_cast<int32_t>(padLen));
                    PipeBarrier<PIPE_V>();
                    for (uint32_t qh = 0; qh < 16u; ++qh) Maxs(smF[4096u + qh * 256u], smF[4096u + qh * 256u], -60.0f, static_cast<int32_t>(padLen));
                    PipeBarrier<PIPE_V>();
                    for (uint32_t qh = 0; qh < 16u; ++qh) Exp(smF[4096u + qh * 256u], smF[4096u + qh * 256u], static_cast<int32_t>(padLen));
                    if (blen < padLen) {
                        PipeBarrier<PIPE_ALL>();
                        for (uint32_t qh = 0; qh < 16u; ++qh)
                            for (uint32_t i = blen; i < padLen; ++i) smF.SetValue(4096u + qh * 256u + i, 0.0f);
                        PipeBarrier<PIPE_ALL>();
                    } else { PipeBarrier<PIPE_V>(); }
                    if (padLen == 64u) WholeReduceSum(auxF[1024], smF[4096], 64, 16, 1, 1, 32);
                    else for (uint32_t qh = 0; qh < 16u; ++qh) ReduceToUb(auxF[1024u + qh * 8u], smF[4096u + qh * 256u], auxF[qh * 64u], padLen);
                    PipeBarrier<PIPE_ALL>();
                    for (uint32_t qh = 0; qh < 16u; ++qh) auxF.SetValue(1536u + t * 16u + qh, auxF.GetValue(1536u + t * 16u + qh) + auxF.GetValue(1024u + ((padLen == 64u) ? qh : (qh * 8u))));
                    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                    DataCopy(gSt[SCR_B_MGU + (t * 2u + blk) * 4096u], smF[4096], 4096u);
                    SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
                    SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
                }
            }
            CopyGmToL1_Fast(bL1[0], state_gm + static_cast<uint64_t>(vBase) * 4ULL, endLen * 2048u);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t t = 0; t < S; ++t) {
                uint32_t seqLen = startPos + t + 1u;
                uint32_t nBlks = (seqLen + 255u) >> 8u;
                Duplicate(workF[0], 0.0f, 4096);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t blk = 0; blk < nBlks; ++blk) {
                    uint32_t bt0 = blk * 256u;
                    uint32_t blen = (seqLen - bt0 < 256u) ? (seqLen - bt0) : 256u;
                    DataCopy(smF[4096], gSt[SCR_B_MGU + (t * 2u + blk) * 4096u], 4096u);
                    PipeBarrier<PIPE_ALL>();
                    uint32_t nChunks = (blen + 7u) >> 3u;
                    SetFlag<HardEvent::V_MTE1>(0); SetFlag<HardEvent::V_MTE1>(1);
                    WaitFlag<HardEvent::V_MTE1>(0);
                    uint32_t cLen0 = (blen < 8u) ? blen : 8u;
                    CopyL1ToUb_Fast(smF[0], bL1F[bt0 * 512u], static_cast<uint16_t>(cLen0 * 64u));
                    SetFlag<HardEvent::MTE1_V>(0);
                    __ubuf__ float* _of = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
                    __ubuf__ float* _pf = reinterpret_cast<__ubuf__ float*>(smF[4096].GetPhyAddr());
                    for (uint32_t c = 0; c < nChunks; ++c) {
                        uint32_t pp = c & 1u, pn = pp ^ 1u;
                        uint32_t tC = c * 8u;
                        uint32_t cLen = (blen - tC < 8u) ? (blen - tC) : 8u;
                        if (c + 1u < nChunks) {
                            uint32_t nLen = (blen - (c + 1u) * 8u < 8u) ? (blen - (c + 1u) * 8u) : 8u;
                            WaitFlag<HardEvent::V_MTE1>(static_cast<uint8_t>(pn));
                            if (pn == 0u) CopyL1ToUb_Fast(smF[0],      bL1F[(bt0 + (c + 1u) * 8u) * 512u], static_cast<uint16_t>(nLen * 64u));
                            else          CopyL1ToUb_Fast(partialF[0], bL1F[(bt0 + (c + 1u) * 8u) * 512u], static_cast<uint16_t>(nLen * 64u));
                            SetFlag<HardEvent::MTE1_V>(static_cast<uint8_t>(pn));
                        }
                        WaitFlag<HardEvent::MTE1_V>(static_cast<uint8_t>(pp));
                        __ubuf__ float* _kv = reinterpret_cast<__ubuf__ float*>((pp == 0u ? smF[0] : partialF[0]).GetPhyAddr());
                        VfQsaPV(_of, _pf + tC, _kv, cLen);
                        SetFlag<HardEvent::V_MTE1>(static_cast<uint8_t>(pp));
                        PipeBarrier<PIPE_V>();
                    }
                    WaitFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(1);
                }
                DataCopy(workF[4096], gSt[SCR_B_QKVZ + t * 12288u + 4096u], 4096u);
                for (uint32_t qh = 0; qh < 16u; ++qh) {
                    float qsv = auxF.GetValue(1536u + t * 16u + qh);
                    float invS = (qsv > 1e-12f) ? (1.0f / qsv) : 0.0f;
                    Muls(workF[qh * 256u], workF[qh * 256u], invS, 256);
                }
                PipeBarrier<PIPE_ALL>();
                VecSigmoid(workF[4096], workF[4096], smF[0], 4096);
                Mul(workF[0], workF[0], workF[4096], 4096);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gSt[SCR_B_QKVZ + t * 12288u], workF[0], 4096u);
                PipeBarrier<PIPE_ALL>();
            }
        } else if (fp16Kv) {

            //   CRITICAL: auxF[1024..1839] (auxUb[4096..7359]) holds Sparse Top-K run tables -> ONLY use auxF[0..1023]!
            const bool qGatePrepacked = (S >= 2u);
            const bool useDirectAo    = qGatePrepacked && (S > 4u) && (bFmt == 7u || bFmt == 9u);
            DataCopy(auxF[0],    gQn[0], 256u);
            DataCopy(auxF[256],  gKn[0], 256u);
            DataCopy(auxF[512],  gSt[ropeCosBase + startPos * 32u], S * 32u);
            DataCopy(auxF[768],  gSt[ropeSinBase + startPos * 32u], S * 32u);
            DataCopy(smF[0],     gSt[SCR_B_KCUR], S * 512u);
            DataCopy(smF[4096],  gSt[SCR_B_VCUR], S * 512u);
            SetFlag<HardEvent::MTE2_V>(0);
            // Neither KV normalization nor append uses the Q/G ping-pong rows.
            DataCopy(workF[0], gSt[SCR_B_QKVZ], 8192u);
            SetFlag<HardEvent::MTE2_V>(1);
            WaitFlag<HardEvent::MTE2_V>(0);

            // 1) Batched Single-VF K Norm + RoPE across ALL S tokens + 2 contiguous DataCopy KV writes!
            {
                __ubuf__ float* _k  = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
                __ubuf__ float* _kn = reinterpret_cast<__ubuf__ float*>(auxF[256].GetPhyAddr());
                __ubuf__ float* _cs = reinterpret_cast<__ubuf__ float*>(auxF[512].GetPhyAddr());
                __ubuf__ float* _sn = reinterpret_cast<__ubuf__ float*>(auxF[768].GetPhyAddr());
                uint32_t _S = S;
                __VEC_SCOPE__ {
                    uint32_t cnt64 = 64u, cnt32 = 32u, cnt1 = 1u;
                    Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                    Reg::MaskReg m32 = Reg::UpdateMask<float>(cnt32);
                    Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                    Reg::RegTensor<float> w0, w1, w2, w3, v0, v1, v2, v3, s0, r0v, vOne, sc, cs, sn, a0, a1;
                    Reg::Duplicate(vOne, 1.0f, m1);
                    Reg::LoadAlign(w0, _kn);        Reg::LoadAlign(w1, _kn + 64u);
                    Reg::LoadAlign(w2, _kn + 128u); Reg::LoadAlign(w3, _kn + 192u);
                    #pragma nounroll
                    for (uint32_t t = 0u; t < _S; ++t) {
                        Reg::LoadAlign(cs, _cs + t * 32u);
                        Reg::LoadAlign(sn, _sn + t * 32u);
                        #pragma nounroll
                        for (uint32_t kh = 0u; kh < 2u; ++kh) {
                            uint32_t kb = (t * 2u + kh) * 256u;
                            Reg::LoadAlign(v0, _k + kb);        Reg::Mul(s0, v0, v0, m64);
                            Reg::LoadAlign(v1, _k + kb + 64u);  Reg::Mula(s0, v1, v1, m64);
                            Reg::LoadAlign(v2, _k + kb + 128u); Reg::Mula(s0, v2, v2, m64);
                            Reg::LoadAlign(v3, _k + kb + 192u); Reg::Mula(s0, v3, v3, m64);
                            Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                            Reg::Muls(r0v, r0v, 0.00390625f, m1);
                            Reg::Adds(r0v, r0v, 1e-6f, m1);
                            Reg::Sqrt(r0v, r0v, m1);
                            Reg::Div(r0v, vOne, r0v, m1);
                            Reg::Duplicate(sc, r0v, m64);
                            Reg::Mul(v0, v0, sc, m64); Reg::Mul(v0, v0, w0, m64);
                            Reg::Mul(v1, v1, sc, m64); Reg::Mul(v1, v1, w1, m64);
                            Reg::Mul(v2, v2, sc, m64); Reg::Mul(v2, v2, w2, m64);
                            Reg::Mul(v3, v3, sc, m64); Reg::Mul(v3, v3, w3, m64);
                            // Rotate the first 64 lanes without reloading a just-stored VF result.
                            Reg::LoadAlign(a1, _k + kb + 32u); Reg::LoadAlign(a0, _kn + 32u);
                            Reg::Mul(a1, a1, sc, m32); Reg::Mul(a1, a1, a0, m32);
                            Reg::StoreAlign(_k + kb + 64u,  v1, m64);
                            Reg::StoreAlign(_k + kb + 128u, v2, m64);
                            Reg::StoreAlign(_k + kb + 192u, v3, m64);
                            Reg::Mul(a0, v0, cs, m32); Reg::Mul(v1, a1, sn, m32); Reg::Sub(a0, a0, v1, m32);
                            Reg::Mul(v1, a1, cs, m32); Reg::Mula(v1, v0, sn, m32);
                            Reg::StoreAlign(_k + kb,       a0, m32);
                            Reg::StoreAlign(_k + kb + 32u, v1, m32);
                        }
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            Cast(partialH[0],    smF[0],    RoundMode::CAST_NONE, static_cast<int32_t>(S * 512u));
            Cast(partialH[4096], smF[4096], RoundMode::CAST_NONE, static_cast<int32_t>(S * 512u));
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(gStH[kBaseH + startPos * 512u], partialH[0],    S * 512u);
            DataCopy(gStH[vBaseH + startPos * 512u], partialH[4096], S * 512u);
            SetFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(0);
            SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);

            // 2) Single-VF Q Norm + RoPE (+ *0.0625f + direct aL1H ZZ pack + L1 sigmoid(Gate) when S >= 2!)
            LocalTensor<half> aL1HQ = aBufL1.Get<half>();
            for (uint32_t t = 0u; t < S; ++t) {
                LocalTensor<float>& qg = (t & 1u) ? hF : workF;
                if (t + 1u < S) {
                    LocalTensor<float>& next = (t & 1u) ? workF : hF;
                    DataCopy(next[0], gSt[SCR_B_QKVZ + (t + 1u) * 12288u], 8192u);
                    SetFlag<HardEvent::MTE2_V>(static_cast<uint8_t>(1u + ((t + 1u) & 1u)));
                }
                WaitFlag<HardEvent::MTE2_V>(static_cast<uint8_t>(1u + (t & 1u)));
                {
                    __ubuf__ float* _qg   = reinterpret_cast<__ubuf__ float*>(qg[0].GetPhyAddr());
                    __ubuf__ float* _qn   = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
                    __ubuf__ float* _cs   = reinterpret_cast<__ubuf__ float*>(auxF[512u + t * 32u].GetPhyAddr());
                    __ubuf__ float* _sn   = reinterpret_cast<__ubuf__ float*>(auxF[768u + t * 32u].GetPhyAddr());
                    __ubuf__ float* _qOut = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u, cnt32 = 32u, cnt1 = 1u;
                        Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                        Reg::MaskReg m32 = Reg::UpdateMask<float>(cnt32);
                        Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                        Reg::RegTensor<float> w0, w1, w2, w3, v0, v1, v2, v3, s0, r0v, vOne, sc, cs, sn, a0, a1;
                        Reg::Duplicate(vOne, 1.0f, m1);
                        Reg::LoadAlign(w0, _qn);        Reg::LoadAlign(w1, _qn + 64u);
                        Reg::LoadAlign(w2, _qn + 128u); Reg::LoadAlign(w3, _qn + 192u);
                        Reg::LoadAlign(cs, _cs);        Reg::LoadAlign(sn, _sn);
                        #pragma nounroll
                        for (uint32_t qh = 0u; qh < 16u; ++qh) {
                            uint32_t ib = qh * 512u, ob = qh * 256u;
                            Reg::LoadAlign(v0, _qg + ib);        Reg::Mul(s0, v0, v0, m64);
                            Reg::LoadAlign(v1, _qg + ib + 64u);  Reg::Mula(s0, v1, v1, m64);
                            Reg::LoadAlign(v2, _qg + ib + 128u); Reg::Mula(s0, v2, v2, m64);
                            Reg::LoadAlign(v3, _qg + ib + 192u); Reg::Mula(s0, v3, v3, m64);
                            Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                            Reg::Muls(r0v, r0v, 0.00390625f, m1);
                            Reg::Adds(r0v, r0v, 1e-6f, m1);
                            Reg::Sqrt(r0v, r0v, m1);
                            Reg::Div(r0v, vOne, r0v, m1);
                            Reg::Duplicate(sc, r0v, m64);
                            Reg::Mul(v0, v0, sc, m64); Reg::Mul(v0, v0, w0, m64);
                            Reg::Mul(v1, v1, sc, m64); Reg::Mul(v1, v1, w1, m64);
                            Reg::Mul(v2, v2, sc, m64); Reg::Mul(v2, v2, w2, m64);
                            Reg::Mul(v3, v3, sc, m64); Reg::Mul(v3, v3, w3, m64);
                            Reg::LoadAlign(a1, _qg + ib + 32u); Reg::LoadAlign(a0, _qn + 32u);
                            Reg::Mul(a1, a1, sc, m32); Reg::Mul(a1, a1, a0, m32);
                            Reg::StoreAlign(_qOut + ob + 64u,  v1, m64);
                            Reg::StoreAlign(_qOut + ob + 128u, v2, m64);
                            Reg::StoreAlign(_qOut + ob + 192u, v3, m64);
                            Reg::Mul(a0, v0, cs, m32); Reg::Mul(v1, a1, sn, m32); Reg::Sub(a0, a0, v1, m32);
                            Reg::Mul(v1, a1, cs, m32); Reg::Mula(v1, v0, sn, m32);
                            Reg::StoreAlign(_qOut + ob,       a0, m32);
                            Reg::StoreAlign(_qOut + ob + 32u, v1, m32);
                            Reg::LoadAlign(v0, _qg + ib + 256u); Reg::StoreAlign(_qg + ob,        v0, m64);
                            Reg::LoadAlign(v1, _qg + ib + 320u); Reg::StoreAlign(_qg + ob + 64u,  v1, m64);
                            Reg::LoadAlign(v2, _qg + ib + 384u); Reg::StoreAlign(_qg + ob + 128u, v2, m64);
                            Reg::LoadAlign(v3, _qg + ib + 448u); Reg::StoreAlign(_qg + ob + 192u, v3, m64);
                        }
                    }
                }
                PipeBarrier<PIPE_V>();
                if (qGatePrepacked) {
                    Muls(smF[0], smF[0], 0.0625f, 4096);
                    PipeBarrier<PIPE_V>();
                    Cast(partialH[(t & 1u) * 4096u], smF[0], RoundMode::CAST_NONE, 4096);
                    VecSigmoid(qg[0], qg[0], qg[4096], 4096);
                    SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[720896u + t * 16384u].GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ void*>(qg[0].GetPhyAddr()), 0, 1u, 512u, 0u, 0u);
#endif
                    SetFlag<HardEvent::MTE3_V>(1); WaitFlag<HardEvent::MTE3_V>(1);
                    // Release qg to the t+2 refill, not the in-flight t+1 load.
                    SetFlag<HardEvent::MTE3_MTE2>(1); WaitFlag<HardEvent::MTE3_MTE2>(1);

                    if (((t & 1u) == 1u) || (t + 1u == S)) {
                        uint32_t mt = t >> 1u;
                        if (!(t & 1u)) Duplicate(partialH[4096], static_cast<half>(0.0f), 4096);
                        SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                        // MTE3 places each head's 16 D-fractals directly into
                        // its ZZ row. Rows 0..7 and 8..15 are the token pair.
                        for (uint32_t kh = 0u; kh < 2u; ++kh) {
                            uint32_t dst = kh * 16384u + mt * 4096u;
                            for (uint32_t m0 = 0u; m0 < 8u; ++m0) {
                                uint32_t src = kh * 2048u + m0 * 256u;
                                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1HQ[dst + m0 * 16u].GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ void*>(partialH[src].GetPhyAddr()), 0, 16u, 1u, 0u, 15u);
                                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1HQ[dst + (8u + m0) * 16u].GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ void*>(partialH[src + 4096u].GetPhyAddr()), 0, 16u, 1u, 0u, 15u);
                            }
                        }
#endif
                        SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);
                    }
                } else {
                    SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
                    DataCopy(gSt[SCR_B_QKVZ + t * 12288u],         smF[0],   4096u);
                    DataCopy(gSt[SCR_B_QKVZ + t * 12288u + 4096u], workF[0], 4096u);
                    SetFlag<HardEvent::MTE3_V>(1);    WaitFlag<HardEvent::MTE3_V>(1);
                    SetFlag<HardEvent::MTE3_MTE2>(1); WaitFlag<HardEvent::MTE3_MTE2>(1);
                }
                SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
            }
            if (qGatePrepacked) {
                SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            }
            int64_t tFl0 = GetSystemCycle();
            xray24[17] += tFl0 - tPre0;
            int64_t g0Prev = xray24[19];
            RunQsaFlashCubeFp16(stOff, startPos, maxCtx, S, false, sparseSelChB, sparseSafeEndB,
                                qGatePrepacked, useDirectAo ? bFmt : 0u);
            xray24[18] += (GetSystemCycle() - tFl0) - (xray24[19] - g0Prev);
        } else {
        for (uint32_t t = 0; t < S; ++t) {
            uint32_t posT = startPos + t;
            DataCopy(ropeCos, gSt[ropeCosBase + posT * 32u], 32u);
            DataCopy(ropeSin, gSt[ropeSinBase + posT * 32u], 32u);
            DataCopy(auxF[0],   gQn[0], 256u);
            DataCopy(auxF[256], gKn[0], 256u);
            DataCopy(workF[0],  gSt[SCR_B_QKVZ + t * 12288u], 8192u);
            DataCopy(smF[0],    gSt[SCR_B_KCUR + t * 512u],   512u);
            DataCopy(smF[512],  gSt[SCR_B_VCUR + t * 512u],   512u);
            PipeBarrier<PIPE_ALL>();

            // K norm + RoPE + KV write at posT
            Mul(smF[1024], smF[0], smF[0], 512);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(partialF[0], smF[1024], 8, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(partialF[64], partialF[0], 32, 2, 1, 1, 4);
            PipeBarrier<PIPE_V>();
            Muls(partialF[64], partialF[64], 0.00390625f, 8);
            PipeBarrier<PIPE_V>();
            Adds(partialF[64], partialF[64], 1e-6f, 8);
            PipeBarrier<PIPE_V>();
            Sqrt(partialF[72], partialF[64], 8);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t kh = 0; kh < 2u; ++kh) {
                float inv = 1.0f / partialF.GetValue(72u + kh);
                Muls(smF[kh * 256u], smF[kh * 256u], inv, 256);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t kh = 0; kh < 2u; ++kh) Mul(smF[kh * 256u], smF[kh * 256u], auxF[256], 256);
            PipeBarrier<PIPE_V>();
            for (uint32_t kh = 0; kh < 2u; ++kh) {
                uint32_t kb = kh * 256u;
                Mul(partialF[kh * 128u + 0u],  smF[kb],       ropeCos, 32);
                Mul(partialF[kh * 128u + 32u], smF[kb + 32u], ropeSin, 32);
                Mul(partialF[kh * 128u + 64u], smF[kb + 32u], ropeCos, 32);
                Mul(partialF[kh * 128u + 96u], smF[kb],       ropeSin, 32);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t kh = 0; kh < 2u; ++kh) {
                uint32_t kb = kh * 256u;
                Sub(smF[kb],       partialF[kh * 128u + 0u],  partialF[kh * 128u + 32u], 32);
                Add(smF[kb + 32u], partialF[kh * 128u + 64u], partialF[kh * 128u + 96u], 32);
            }
            PipeBarrier<PIPE_ALL>();
            if (fp16Kv) {
                Cast(partialH[0], smF[0], RoundMode::CAST_NONE, 1024);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gStH[kBaseH + posT * 512u], partialH[0],   512u);
                DataCopy(gStH[vBaseH + posT * 512u], partialH[512], 512u);
            } else {
                DataCopy(gSt[kBase + posT * 512u], smF[0],   512u);
                DataCopy(gSt[vBase + posT * 512u], smF[512], 512u);
            }
            PipeBarrier<PIPE_ALL>();

            // Q norm + RoPE + compact Q -> workF[0..4095], Gate -> workF[4096..8191]
            for (uint32_t qh = 0; qh < 16u; ++qh) Mul(smF[qh * 256u], workF[qh * 512u], workF[qh * 512u], 256);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(partialF[0], smF[0], 64, 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(smF[4096], partialF[0], 32, 16, 1, 1, 4);
            PipeBarrier<PIPE_V>();
            Muls(smF[4096], smF[4096], 0.00390625f, 16);
            PipeBarrier<PIPE_V>();
            Adds(smF[4096], smF[4096], 1e-6f, 16);
            PipeBarrier<PIPE_V>();
            Sqrt(smF[4160], smF[4096], 16);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t qh = 0; qh < 16u; ++qh) {
                float inv = 1.0f / smF.GetValue(4160u + qh);
                Muls(smF[qh * 256u], workF[qh * 512u], inv, 256);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t qh = 0; qh < 16u; ++qh) Mul(smF[qh * 256u], smF[qh * 256u], auxF[0], 256);
            PipeBarrier<PIPE_V>();
            for (uint32_t qh = 0; qh < 16u; ++qh) {
                uint32_t qb = qh * 256u;
                Mul(partialF[qh * 128u + 0u],  smF[qb],       ropeCos, 32);
                Mul(partialF[qh * 128u + 32u], smF[qb + 32u], ropeSin, 32);
                Mul(partialF[qh * 128u + 64u], smF[qb + 32u], ropeCos, 32);
                Mul(partialF[qh * 128u + 96u], smF[qb],       ropeSin, 32);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t qh = 0; qh < 16u; ++qh) {
                uint32_t qb = qh * 256u;
                Sub(smF[qb],       partialF[qh * 128u + 0u],  partialF[qh * 128u + 32u], 32);
                Add(smF[qb + 32u], partialF[qh * 128u + 64u], partialF[qh * 128u + 96u], 32);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t qh = 0; qh < 16u; ++qh) Adds(partialF[qh * 256u], workF[qh * 512u + 256u], 0.0f, 256);
            PipeBarrier<PIPE_V>();
            Adds(workF[0],    smF[0],      0.0f, 4096);
            Adds(workF[4096], partialF[0], 0.0f, 4096);
            PipeBarrier<PIPE_ALL>();

            // Exact FP32 Causal Attention over 0..posT (reusing bL1F for >256 tokens!)
            uint32_t seqLen = posT + 1u;
            const float qSc = 0.0625f;
            uint32_t nBlks = (seqLen + 255u) >> 8u;
            LocalTensor<float> bL1F = bBufL1.Get<float>();
            float qMx[16], qSum[16];
            for (uint32_t qh = 0; qh < 16u; ++qh) { qMx[qh] = -1e30f; qSum[qh] = 0.0f; }

            for (uint32_t blk = 0; blk < nBlks; ++blk) {
                uint32_t bt0 = blk * 256u;
                uint32_t blen = (seqLen - bt0 < 256u) ? (seqLen - bt0) : 256u;
                uint32_t padLen = (blen + 63u) & ~63u;
                uint32_t nChunks = (blen + 7u) >> 3u;
                SetFlag<HardEvent::V_MTE2>(0); SetFlag<HardEvent::V_MTE2>(1);
                WaitFlag<HardEvent::V_MTE2>(0);
                uint32_t cLen0 = (blen < 8u) ? blen : 8u;
                if (fp16Kv) DataCopy(partialH[0], gStH[kBaseH + bt0 * 512u], cLen0 * 512u);
                else        DataCopy(smF[0],      gSt[kBase  + bt0 * 512u], cLen0 * 512u);
                SetFlag<HardEvent::MTE2_V>(0);
                __ubuf__ float* _qf    = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
                __ubuf__ float* _scTmp = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
                for (uint32_t c = 0; c < nChunks; ++c) {
                    uint32_t pp = c & 1u, pn = pp ^ 1u;
                    uint32_t cLen = (blen - c * 8u < 8u) ? (blen - c * 8u) : 8u;
                    if (c + 1u < nChunks) {
                        uint32_t nLen = (blen - (c + 1u) * 8u < 8u) ? (blen - (c + 1u) * 8u) : 8u;
                        WaitFlag<HardEvent::V_MTE2>(static_cast<uint8_t>(pn));
                        if (fp16Kv) {
                            DataCopy(partialH[pn * 4096u], gStH[kBaseH + (bt0 + (c + 1u) * 8u) * 512u], nLen * 512u);
                        } else {
                            if (pn == 0u) { DataCopy(smF[0],      gSt[kBase + (bt0 + (c + 1u) * 8u) * 512u], nLen * 512u); }
                            else          { DataCopy(partialF[0], gSt[kBase + (bt0 + (c + 1u) * 8u) * 512u], nLen * 512u); }
                        }
                        SetFlag<HardEvent::MTE2_V>(static_cast<uint8_t>(pn));
                    }
                    WaitFlag<HardEvent::MTE2_V>(static_cast<uint8_t>(pp));
                    if (fp16Kv) {
                        Cast(smF[0], partialH[pp * 4096u], RoundMode::CAST_NONE, static_cast<int32_t>(cLen * 512u));
                        PipeBarrier<PIPE_V>();
                    }
                    __ubuf__ float* _kv = reinterpret_cast<__ubuf__ float*>((fp16Kv || pp == 0u ? smF[0] : partialF[0]).GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u, cnt1 = 1u;
                        Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                        Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                        Reg::RegTensor<float> q00, q01, q02, q03, q10, q11, q12, q13;
                        Reg::RegTensor<float> q20, q21, q22, q23, q30, q31, q32, q33;
                        Reg::RegTensor<float> k0, k1, a0, a1, a2, a3, r0;
                        #pragma nounroll
                        for (uint32_t g = 0; g < 4u; ++g) {
                            uint32_t qh0 = g * 4u, kh = g >> 1u;
                            uint32_t qb0 = qh0 * 256u, qb1 = qb0 + 256u, qb2 = qb0 + 512u, qb3 = qb0 + 768u;
                            Reg::LoadAlign(q00, _qf + qb0);        Reg::LoadAlign(q01, _qf + qb0 + 64u);
                            Reg::LoadAlign(q02, _qf + qb0 + 128u); Reg::LoadAlign(q03, _qf + qb0 + 192u);
                            Reg::LoadAlign(q10, _qf + qb1);        Reg::LoadAlign(q11, _qf + qb1 + 64u);
                            Reg::LoadAlign(q12, _qf + qb1 + 128u); Reg::LoadAlign(q13, _qf + qb1 + 192u);
                            Reg::LoadAlign(q20, _qf + qb2);        Reg::LoadAlign(q21, _qf + qb2 + 64u);
                            Reg::LoadAlign(q22, _qf + qb2 + 128u); Reg::LoadAlign(q23, _qf + qb2 + 192u);
                            Reg::LoadAlign(q30, _qf + qb3);        Reg::LoadAlign(q31, _qf + qb3 + 64u);
                            Reg::LoadAlign(q32, _qf + qb3 + 128u); Reg::LoadAlign(q33, _qf + qb3 + 192u);
                            #pragma nounroll
                            for (uint32_t j = 0; j < cLen; ++j) {
                                uint32_t kb = j * 512u + kh * 256u;
                                Reg::LoadAlign(k0, _kv + kb);        Reg::LoadAlign(k1, _kv + kb + 64u);
                                Reg::Mul(a0, q00, k0, m64);  Reg::Mul(a1, q10, k0, m64);
                                Reg::Mul(a2, q20, k0, m64);  Reg::Mul(a3, q30, k0, m64);
                                Reg::LoadAlign(k0, _kv + kb + 128u);
                                Reg::Mula(a0, q01, k1, m64); Reg::Mula(a1, q11, k1, m64);
                                Reg::Mula(a2, q21, k1, m64); Reg::Mula(a3, q31, k1, m64);
                                Reg::LoadAlign(k1, _kv + kb + 192u);
                                Reg::Mula(a0, q02, k0, m64); Reg::Mula(a1, q12, k0, m64);
                                Reg::Mula(a2, q22, k0, m64); Reg::Mula(a3, q32, k0, m64);
                                Reg::Mula(a0, q03, k1, m64); Reg::Mula(a1, q13, k1, m64);
                                Reg::Mula(a2, q23, k1, m64); Reg::Mula(a3, q33, k1, m64);
                                Reg::Reduce<Reg::ReduceType::SUM>(r0, a0, m64); Reg::Muls(r0, r0, qSc, m1);
                                Reg::StoreAlign(_scTmp + ((qh0 + 0u) * 8u + j) * 8u, r0, m1);
                                Reg::Reduce<Reg::ReduceType::SUM>(r0, a1, m64); Reg::Muls(r0, r0, qSc, m1);
                                Reg::StoreAlign(_scTmp + ((qh0 + 1u) * 8u + j) * 8u, r0, m1);
                                Reg::Reduce<Reg::ReduceType::SUM>(r0, a2, m64); Reg::Muls(r0, r0, qSc, m1);
                                Reg::StoreAlign(_scTmp + ((qh0 + 2u) * 8u + j) * 8u, r0, m1);
                                Reg::Reduce<Reg::ReduceType::SUM>(r0, a3, m64); Reg::Muls(r0, r0, qSc, m1);
                                Reg::StoreAlign(_scTmp + ((qh0 + 3u) * 8u + j) * 8u, r0, m1);
                            }
                        }
                    }
                    SetFlag<HardEvent::V_MTE2>(static_cast<uint8_t>(pp));
                    PipeBarrier<PIPE_V>();
                    WholeReduceSum(auxF[1024], auxF[0], 1, 128, 1, 1, 1);
                    PipeBarrier<PIPE_V>();
                    {
                        __ubuf__ float* _src8 = reinterpret_cast<__ubuf__ float*>(auxF[1024].GetPhyAddr());
                        __ubuf__ float* _dst8 = reinterpret_cast<__ubuf__ float*>(smF[4096u + c * 8u].GetPhyAddr());
                        __VEC_SCOPE__ {
                            uint32_t cnt8 = 8u;
                            Reg::MaskReg m8 = Reg::UpdateMask<float>(cnt8);
                            Reg::RegTensor<float> v8;
                            #pragma nounroll
                            for (uint32_t qh = 0; qh < 16u; ++qh) {
                                Reg::LoadAlign(v8, _src8 + qh * 8u);
                                Reg::StoreAlign(_dst8 + qh * 256u, v8, m8);
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }
                WaitFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(1);
                if (blen < padLen) {
                    PipeBarrier<PIPE_ALL>();
                    for (uint32_t qh = 0; qh < 16u; ++qh)
                        for (uint32_t i = blen; i < padLen; ++i) smF.SetValue(4096u + qh * 256u + i, -1e30f);
                    PipeBarrier<PIPE_ALL>();
                }
                for (uint32_t qh = 0; qh < 16u; ++qh)
                    ReduceMax(auxF[1024u + qh * 8u], smF[4096u + qh * 256u], auxF[qh * 64u], static_cast<int32_t>(padLen), false);
                PipeBarrier<PIPE_ALL>();
                for (uint32_t qh = 0; qh < 16u; ++qh) {
                    float bm = auxF.GetValue(1024u + qh * 8u);
                    if (bm > qMx[qh]) qMx[qh] = bm;
                }
                if (nBlks > 1u) {
                    PipeBarrier<PIPE_ALL>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1F[blk * 4096u].GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ void*>(smF[4096].GetPhyAddr()), 0, 1, 512u, 0, 0);
#endif
                    PipeBarrier<PIPE_ALL>();
                }
            }
            // Pass 2: Softmax + double-buffered 8-token V DMA + 4-head fused __VEC_SCOPE__ P*V!
            Duplicate(workF[0], 0.0f, 4096);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t blk = 0; blk < nBlks; ++blk) {
                uint32_t bt0 = blk * 256u;
                uint32_t blen = (seqLen - bt0 < 256u) ? (seqLen - bt0) : 256u;
                uint32_t padLen = (blen + 63u) & ~63u;
                if (nBlks > 1u) {
                    PipeBarrier<PIPE_ALL>();
                    CopyL1ToUb_Fast(smF[4096], bL1F[blk * 4096u], 512u);
                    SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
                    PipeBarrier<PIPE_ALL>();
                }
                if (blen < padLen) {
                    for (uint32_t qh = 0; qh < 16u; ++qh)
                        for (uint32_t i = blen; i < padLen; ++i) smF.SetValue(4096u + qh * 256u + i, qMx[qh] - 60.0f);
                    PipeBarrier<PIPE_ALL>();
                }
                for (uint32_t qh = 0; qh < 16u; ++qh)
                    Adds(smF[4096u + qh * 256u], smF[4096u + qh * 256u], -qMx[qh], static_cast<int32_t>(padLen));
                PipeBarrier<PIPE_V>();
                for (uint32_t qh = 0; qh < 16u; ++qh)
                    Maxs(smF[4096u + qh * 256u], smF[4096u + qh * 256u], -60.0f, static_cast<int32_t>(padLen));
                PipeBarrier<PIPE_V>();
                for (uint32_t qh = 0; qh < 16u; ++qh)
                    Exp(smF[4096u + qh * 256u], smF[4096u + qh * 256u], static_cast<int32_t>(padLen));
                if (blen < padLen) {
                    PipeBarrier<PIPE_ALL>();
                    for (uint32_t qh = 0; qh < 16u; ++qh)
                        for (uint32_t i = blen; i < padLen; ++i) smF.SetValue(4096u + qh * 256u + i, 0.0f);
                    PipeBarrier<PIPE_ALL>();
                } else {
                    PipeBarrier<PIPE_V>();
                }
                if (padLen == 64u) {
                    WholeReduceSum(auxF[1024], smF[4096], 64, 16, 1, 1, 32);
                } else {
                    for (uint32_t qh = 0; qh < 16u; ++qh)
                        ReduceToUb(auxF[1024u + qh * 8u], smF[4096u + qh * 256u], auxF[qh * 64u], padLen);
                }
                PipeBarrier<PIPE_ALL>();
                for (uint32_t qh = 0; qh < 16u; ++qh) qSum[qh] += auxF.GetValue(1024u + ((padLen == 64u) ? qh : (qh * 8u)));

                uint32_t nChunks = (blen + 7u) >> 3u;
                SetFlag<HardEvent::V_MTE2>(0); SetFlag<HardEvent::V_MTE2>(1);
                WaitFlag<HardEvent::V_MTE2>(0);
                uint32_t cLen0 = (blen < 8u) ? blen : 8u;
                if (fp16Kv) DataCopy(partialH[0], gStH[vBaseH + bt0 * 512u], cLen0 * 512u);
                else        DataCopy(smF[0],      gSt[vBase  + bt0 * 512u], cLen0 * 512u);
                SetFlag<HardEvent::MTE2_V>(0);

                __ubuf__ float* _of = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
                __ubuf__ float* _pf = reinterpret_cast<__ubuf__ float*>(smF[4096].GetPhyAddr());
                for (uint32_t c = 0; c < nChunks; ++c) {
                    uint32_t pp = c & 1u, pn = pp ^ 1u;
                    uint32_t tC = c * 8u;
                    uint32_t cLen = (blen - tC < 8u) ? (blen - tC) : 8u;
                    if (c + 1u < nChunks) {
                        uint32_t nLen = (blen - (c + 1u) * 8u < 8u) ? (blen - (c + 1u) * 8u) : 8u;
                        WaitFlag<HardEvent::V_MTE2>(static_cast<uint8_t>(pn));
                        if (fp16Kv) {
                            DataCopy(partialH[pn * 4096u], gStH[vBaseH + (bt0 + (c + 1u) * 8u) * 512u], nLen * 512u);
                        } else {
                            if (pn == 0u) { DataCopy(smF[0],      gSt[vBase + (bt0 + (c + 1u) * 8u) * 512u], nLen * 512u); }
                            else          { DataCopy(partialF[0], gSt[vBase + (bt0 + (c + 1u) * 8u) * 512u], nLen * 512u); }
                        }
                        SetFlag<HardEvent::MTE2_V>(static_cast<uint8_t>(pn));
                    }
                    WaitFlag<HardEvent::MTE2_V>(static_cast<uint8_t>(pp));
                    if (fp16Kv) {
                        Cast(smF[0], partialH[pp * 4096u], RoundMode::CAST_NONE, static_cast<int32_t>(cLen * 512u));
                        PipeBarrier<PIPE_V>();
                    }
                    __ubuf__ float* _kv = reinterpret_cast<__ubuf__ float*>((fp16Kv || pp == 0u ? smF[0] : partialF[0]).GetPhyAddr());
                    VfQsaPV(_of, _pf + tC, _kv, cLen);
                    SetFlag<HardEvent::V_MTE2>(static_cast<uint8_t>(pp));
                    PipeBarrier<PIPE_V>();
                }
                WaitFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(1);
            }
            for (uint32_t qh = 0; qh < 16u; ++qh) {
                float invS = (qSum[qh] > 1e-12f) ? (1.0f / qSum[qh]) : 0.0f;
                Muls(workF[qh * 256u], workF[qh * 256u], invS, 256);
            }
            PipeBarrier<PIPE_V>();
            VecSigmoid(workF[4096], workF[4096], smF[0], 4096);
            Mul(workF[0], workF[0], workF[4096], 4096);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gSt[SCR_B_QKVZ + t * 12288u], workF[0], 4096u);
            PipeBarrier<PIPE_ALL>();
        }
        }
        { int64_t _dq = GetSystemCycle() - t1; pmu[3] += _dq; bpmu[1] += _dq; }

        int64_t t2 = GetSystemCycle();
        const bool aoReuseDirect = fp16Kv && (S > 4u) && (bFmt == 7u || bFmt == 9u);
        if (bFmt == 9u) {
            GemvFlexW4_B128_Batch(tb, bOff, 8u, 8u, SCR_B_QKVZ, 12288u, SCR_B_BLK, 2048u, S, aoReuseDirect);
        } else {
            GemvSymW4_B128_Batch(tb, bOff, 8u, 8u, SCR_B_QKVZ, 12288u, SCR_B_BLK, 2048u, S, aoReuseDirect);
        }
        pmu[4] += GetSystemCycle() - t2;
    }
