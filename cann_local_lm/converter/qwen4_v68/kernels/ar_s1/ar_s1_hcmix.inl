    __aicore__ __attribute__((noinline)) void HcMix_W8_G256_Fused(
            uint32_t bank_id, uint32_t norm_off, uint32_t down_off, uint32_t up_off,
            bool has_inj, uint32_t combine_blk = 0xFFFFFFFFu) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 128u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, W8_CHUNK = 132096u, C_ELEMS = 4096u, RING_N = 5u;
        constexpr uint32_t GINJ_L1 = RING_N * W8_CHUNK; // 660,480 B (+65,536 = 726,016 <= 860,160!)
        GM_ADDR gDn = banks[bank_id] + down_off;
        GM_ADDR gUp = banks[bank_id] + up_off;
        GlobalTensor<float> gNorm;
        gNorm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[bank_id] + norm_off), 8192u);
#define HC1_W8_ADDR(CH) (((CH) < 16u) ? (gDn + static_cast<uint64_t>(CH) * W8_CHUNK) : \
                                        (gUp + static_cast<uint64_t>((CH) - 16u) * W8_CHUNK))

        if (combine_blk != 0xFFFFFFFFu) {
            DataCopy(auxF[0], gSt[combine_blk], 2048u);
            SetFlag<HardEvent::MTE2_V>(1);
        }
        DataCopy(smF[0], gNorm[0], 8192u);
        SetFlag<HardEvent::MTE2_V>(0);
        if (has_inj) {
            CopyGmToL1_Fast(bL1[GINJ_L1], gDn + 16u * W8_CHUNK, 65536u);
            SetFlag<HardEvent::MTE2_MTE1>(5);
        }
        CopyGmToL1_Fast(bL1[0u], HC1_W8_ADDR(0u), W8_CHUNK);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        LoadFbufOnce(sDiv512);

        if (combine_blk != 0xFFFFFFFFu) {
            WaitFlag<HardEvent::MTE2_V>(1);
            __ubuf__ float* _h = reinterpret_cast<__ubuf__ float*>(hF[0].GetPhyAddr());
            __ubuf__ float* _b = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
            float s0 = inj[0], s1 = inj[1], s2 = inj[2], s3 = inj[3];
            __VEC_SCOPE__ {
                uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                Reg::RegTensor<float> bv, hv;
                #pragma nounroll
                for (uint32_t i = 0; i < 32u; ++i) {
                    uint32_t o = i * 64u;
                    Reg::LoadAlign(bv, _b + o);
                    Reg::LoadAlign(hv, _h + o);         Reg::Axpy(hv, bv, s0, m64); Reg::StoreAlign(_h + o,         hv, m64);
                    Reg::LoadAlign(hv, _h + 2048u + o); Reg::Axpy(hv, bv, s1, m64); Reg::StoreAlign(_h + 2048u + o, hv, m64);
                    Reg::LoadAlign(hv, _h + 4096u + o); Reg::Axpy(hv, bv, s2, m64); Reg::StoreAlign(_h + 4096u + o, hv, m64);
                    Reg::LoadAlign(hv, _h + 6144u + o); Reg::Axpy(hv, bv, s3, m64); Reg::StoreAlign(_h + 6144u + o, hv, m64);
                }
            }
            PipeBarrier<PIPE_V>();
        }

        // GroupedRmsNorm4 -> workF[0..8191] + maxAbs -> auxF[3008]
        {
            __ubuf__ float* _hf = reinterpret_cast<__ubuf__ float*>(hF[0].GetPhyAddr());
            __ubuf__ float* _iv = reinterpret_cast<__ubuf__ float*>(partialF[0].GetPhyAddr());
            __VEC_SCOPE__ {
                uint32_t cnt64 = 64u, cnt1 = 1u;
                Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                Reg::RegTensor<float> x0, s0, r0v, vOne;
                Reg::Duplicate(vOne, 1.0f, m1);
                #pragma nounroll
                for (uint32_t s = 0; s < 4u; ++s) {
                    uint32_t base = s * 2048u;
                    Reg::LoadAlign(x0, _hf + base);
                    Reg::Mul(s0, x0, x0, m64);
                    #pragma nounroll
                    for (uint32_t i = 1; i < 32u; ++i) {
                        Reg::LoadAlign(x0, _hf + base + i * 64u);
                        Reg::Mula(s0, x0, x0, m64);
                    }
                    Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                    Reg::Muls(r0v, r0v, 1.0f / 2048.0f, m1);
                    Reg::Adds(r0v, r0v, 1e-6f, m1);
                    Reg::Sqrt(r0v, r0v, m1);
                    Reg::Div(r0v, vOne, r0v, m1);
                    Reg::StoreAlign(_iv + s * 8u, r0v, m1);
                }
            }
        }
        WaitFlag<HardEvent::MTE2_V>(0);
        PipeBarrier<PIPE_V>();
        {
            __ubuf__ float* _hf = reinterpret_cast<__ubuf__ float*>(hF[0].GetPhyAddr());
            __ubuf__ float* _nf = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
            __ubuf__ float* _wf = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
            __ubuf__ float* _iv = reinterpret_cast<__ubuf__ float*>(partialF[0].GetPhyAddr());
            __ubuf__ float* _mx = reinterpret_cast<__ubuf__ float*>(auxF[3008].GetPhyAddr());
            __VEC_SCOPE__ {
                uint32_t cnt64 = 64u, cnt1 = 1u;
                Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                Reg::RegTensor<float> x0, w0, r0v, sc, ax, mxv;
                Reg::Duplicate(mxv, 0.0f, m64);
                #pragma nounroll
                for (uint32_t s = 0; s < 4u; ++s) {
                    uint32_t base = s * 2048u;
                    Reg::LoadAlign(r0v, _iv + s * 8u);
                    Reg::Duplicate(sc, r0v, m64);
                    #pragma nounroll
                    for (uint32_t i = 0; i < 32u; ++i) {
                        uint32_t o = base + i * 64u;
                        Reg::LoadAlign(x0, _hf + o); Reg::LoadAlign(w0, _nf + o);
                        Reg::Mul(x0, x0, sc, m64);   Reg::Mul(x0, x0, w0, m64);
                        Reg::StoreAlign(_wf + o, x0, m64);
                        Reg::Abs(ax, x0, m64);
                        Reg::Max(mxv, mxv, ax, m64);
                    }
                }
                Reg::Reduce<Reg::ReduceType::MAX>(r0v, mxv, m64);
                Reg::StoreAlign(_mx, r0v, m1);
            }
        }
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bLoL1[0].GetPhyAddr()),
                          reinterpret_cast<__ubuf__ void*>(workF[0].GetPhyAddr()), 0, 1, 1024u, 0, 0);
#endif
        SetFlag<HardEvent::MTE3_V>(0);

        if (has_inj) {
            Cast(smH[0], workF[0], RoundMode::CAST_NONE, 8192);
            PipeBarrier<PIPE_V>();
            WaitFlag<HardEvent::MTE2_MTE1>(5);
            SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
            LocalTensor<half> injB1 = smH[8192];
            uint32_t injL1H = GINJ_L1 >> 1u;
            CopyL1ToUb_Fast(partialH[0], bL1Half[injL1H], 512u);
            SetFlag<HardEvent::MTE1_V>(0);
            SetFlag<HardEvent::V_MTE1>(1);
            for (uint32_t r = 0; r < 4u; ++r) {
                uint8_t cur = static_cast<uint8_t>(r & 1u);
                uint8_t nxt = static_cast<uint8_t>(cur ^ 1u);
                if (r + 1u < 4u) {
                    WaitFlag<HardEvent::V_MTE1>(nxt);
                    CopyL1ToUb_Fast((nxt == 0u) ? partialH[0] : injB1, bL1Half[injL1H + (r + 1u) * 8192u], 512u);
                    SetFlag<HardEvent::MTE1_V>(nxt);
                }
                WaitFlag<HardEvent::MTE1_V>(cur);
                __ubuf__ half*  _bf  = reinterpret_cast<__ubuf__ half*>(((cur == 0u) ? partialH[0] : injB1).GetPhyAddr());
                __ubuf__ half*  _xh  = reinterpret_cast<__ubuf__ half*>(smH[0].GetPhyAddr());
                __ubuf__ float* _dst = reinterpret_cast<__ubuf__ float*>(auxF[3016u + r * 8u].GetPhyAddr());
                __VEC_SCOPE__ {
                    uint32_t cnt128 = 128u, cnt64 = 64u, cnt1 = 1u;
                    Reg::MaskReg m128 = Reg::UpdateMask<half>(cnt128);
                    Reg::MaskReg m64  = Reg::UpdateMask<float>(cnt64);
                    Reg::MaskReg m1   = Reg::UpdateMask<float>(cnt1);
                    Reg::RegTensor<half> wv, xv, accH;
                    Reg::RegTensor<float> f0, f1, r0v, vTwo;
                    Reg::LoadAlign(wv, _bf); Reg::LoadAlign(xv, _xh);
                    Reg::Mul(accH, wv, xv, m128);
                    #pragma nounroll
                    for (uint16_t i = 1; i < 64u; ++i) {
                        uint32_t o = static_cast<uint32_t>(i) * 128u;
                        Reg::LoadAlign(wv, _bf + o); Reg::LoadAlign(xv, _xh + o);
                        Reg::Mula(accH, wv, xv, m128);
                    }
                    Reg::Cast<float, half, kF16ToF32Even>(f0, accH, m128);
                    Reg::Cast<float, half, kF16ToF32Odd>(f1, accH, m128);
                    Reg::Add(f0, f0, f1, m64);
                    Reg::Reduce<Reg::ReduceType::SUM>(r0v, f0, m64);
                    Reg::Duplicate(vTwo, 2.0f, m1);
                    Reg::Muls(r0v, r0v, 0.25f, m1);
                    Reg::Maxs(r0v, r0v, -40.0f, m1); Reg::Mins(r0v, r0v, 40.0f, m1);
                    Reg::Neg(r0v, r0v, m1);          Reg::Exp(r0v, r0v, m1);
                    Reg::Adds(r0v, r0v, 1.0f, m1);   Reg::Div(r0v, vTwo, r0v, m1);
                    Reg::StoreAlign(_dst, r0v, m1);
                }
                SetFlag<HardEvent::V_MTE1>(cur);
            }
            WaitFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(1);
        }
        WaitFlag<HardEvent::MTE3_V>(0);
        PipeBarrier<PIPE_ALL>();
        if (has_inj) {
            for (uint32_t r = 0; r < 4u; ++r) { inj[r] = auxF.GetValue(3016u + r * 8u); }
        }
        float mx = auxF.GetValue(3008); if (mx < 1e-6f) mx = 1e-6f;
        const float dnScale = (mx / 127.0f) * 0.25f;
        for (uint32_t p = 1u; p < RING_N - 1u; ++p) {
            CopyGmToL1_Fast(bL1[p * W8_CHUNK], HC1_W8_ADDR(p), W8_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(RING_N - 1u));

        // Quantize workF[0..8191] -> qU[0..8191], save qU[4096..8191] to bLoL1[32768..36863], pack bursts 0..15 -> aL0!
        Muls(workF[0], workF[0], 127.0f / mx, 8192);
        PipeBarrier<PIPE_V>();
        {
            LocalTensor<half>   qH = partialH[0];
            LocalTensor<int8_t> qU = smUb.Get<int8_t>()[0];
            LocalTensor<int8_t> zU = smUb.Get<int8_t>()[8192];
            Cast(qH, workF[0], RoundMode::CAST_RINT, 8192);
            PipeBarrier<PIPE_V>();
            Cast(qU, qH, RoundMode::CAST_RINT, 8192);
            Duplicate(zU, static_cast<int8_t>(0), 4096);
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bLoL1[32768u].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ void*>(qU[4096].GetPhyAddr()), 0, 1, 128u, 0, 0);
#endif
            DataCopyParams zP{1, 128, 0, 0};
            for (uint32_t b = 0u; b < 16u; ++b) DataCopy(aL1[b * 4096u], zU, zP);
            PipeBarrier<PIPE_MTE3>();
            DataCopyParams dP8{8, 1, 0, 15};
            for (uint32_t b = 0u; b < 16u; ++b) DataCopy(aL1[b * 4096u], qU[b * 256u], dP8);
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            LoadData2DParams lp128{}; lp128.startIndex = 0; lp128.repeatTimes = 128u; lp128.srcStride = 1; lp128.dstGap = 0; lp128.ifTranspose = false;
            LoadData(aL0[0], aL1[0], lp128);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
            // Immediately pack bursts 16..31 into aL1[0..65535] (aL0 already consumed bursts 0..15!)
            CopyL1ToUb_Fast(qU[0], bLoL1[32768u], 128u);
            SetFlag<HardEvent::MTE1_MTE3>(2); WaitFlag<HardEvent::MTE1_MTE3>(2);
            for (uint32_t b = 0u; b < 16u; ++b) DataCopy(aL1[b * 4096u], qU[b * 256u], dP8);
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
        }

        SetFlag<HardEvent::FIX_M>(0);          SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);         SetFlag<HardEvent::V_MTE1>(3);

        // Phase 2: hc_down (16 chunks = 32 bursts -> auxF[0..255], cross-phase prefetching hc_up[0..3]!)
#define HC1_W8_DN_FIX(PBI) do { \
    uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * 1024u], cL0[_pp * C_ELEMS], 4u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define HC1_W8_DN_VEC(PBI) do { \
    uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    __ubuf__ half*  _pb = reinterpret_cast<__ubuf__ half*>(partialH[_pp * 1024u].GetPhyAddr()); \
    __ubuf__ half*  _sb = reinterpret_cast<__ubuf__ half*>(smH[_pp * 512u].GetPhyAddr()); \
    __ubuf__ float* _ac = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr()); \
    if      (_p == 0u)  { VfDrainW8_S1_Axpy<0u>(_pb, _sb, _ac, dnScale); } \
    else if (_p == 31u) { VfDrainW8_S1_Axpy<2u>(_pb, _sb, _ac, dnScale); } \
    else                { VfDrainW8_S1_Axpy<1u>(_pb, _sb, _ac, dnScale); } \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(_se); \
} while (0)

        for (uint32_t ch = 0u; ch < 16u; ++ch) {
            if (ch == 8u) {

                HC1_W8_DN_FIX(15u);
                HC1_W8_DN_VEC(15u);
                LoadData2DParams lp128{}; lp128.startIndex = 0; lp128.repeatTimes = 128u; lp128.srcStride = 1; lp128.dstGap = 0; lp128.ifTranspose = false;
                LoadData(aL0[0], aL1[0], lp128);
                SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
            }
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch <= 12u) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * W8_CHUNK], HC1_W8_ADDR(ch + (RING_N - 1u)), W8_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t b = 0u; b < 2u; ++b) {
                uint32_t bi = ch * 2u + b;
                uint32_t bLoc = bi & 15u;
                uint32_t pp = bi & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                bool hasPrev = (bi > 0u && bi != 16u);
                if (hasPrev) { HC1_W8_DN_FIX(bi - 1u); }
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * W8_CHUNK + (b * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * W8_CHUNK + (b * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[pp * 512u], bL1Half[(l1pp * W8_CHUNK + W_BYTES + b * 512u) >> 1u], 16u);
                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(pEvt);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + bLoc * 4096u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr()),
                    M, K_BURST, N_TILE, 0, 0, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + bLoc * 4096u + 2048u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr() + B_BYTES),
                    M, K_BURST, N_TILE, 0, 0, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);
                if (hasPrev) { HC1_W8_DN_VEC(bi - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        HC1_W8_DN_FIX(31u);
        HC1_W8_DN_VEC(31u);
#undef HC1_W8_DN_FIX
#undef HC1_W8_DN_VEC

        // Phase 2.5: SiLU(auxF[0..255]) -> quant 256 -> aL0[0..4095] (while hc_up[0..3] already in flight!)
        VecSilu(workF[0], auxF[0], smF[0], N_TILE);
        Abs(smF[0], workF[0], N_TILE);
        PipeBarrier<PIPE_V>();
        ReduceMax(auxF[3008], smF[0], partialF[0], N_TILE, false);
        PipeBarrier<PIPE_ALL>();
        float mxUp = auxF.GetValue(3008); if (mxUp < 1e-6f) mxUp = 1e-6f;
        const float upScale = mxUp / 127.0f;
        for (uint32_t upP = 1u; upP < RING_N - 1u; ++upP) {
            uint32_t uCh = 16u + upP;
            uint32_t uSlot = uCh % RING_N;
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(uSlot));
            CopyGmToL1_Fast(bL1[uSlot * W8_CHUNK], HC1_W8_ADDR(uCh), W8_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(uSlot));
        }
        Muls(workF[0], workF[0], 127.0f / mxUp, N_TILE);
        PipeBarrier<PIPE_V>();
        {
            LocalTensor<half>   qH = partialH[0];
            LocalTensor<int8_t> qU = smUb.Get<int8_t>()[0];
            LocalTensor<int8_t> zU = smUb.Get<int8_t>()[4096];
            Cast(qH, workF[0], RoundMode::CAST_RINT, N_TILE);
            PipeBarrier<PIPE_V>();
            Cast(qU, qH, RoundMode::CAST_RINT, N_TILE);
            Duplicate(zU, static_cast<int8_t>(0), 4096);
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
            DataCopyParams zP{1, 128, 0, 0};
            DataCopy(aL1[0], zU, zP);
            PipeBarrier<PIPE_MTE3>();
            DataCopyParams dP8{8, 1, 0, 15};
            DataCopy(aL1[0], qU[0], dP8);
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::FIX_M>(0);  SetFlag<HardEvent::FIX_M>(1);
            LoadData2DParams lp8{}; lp8.startIndex = 0; lp8.repeatTimes = 8u; lp8.srcStride = 1; lp8.dstGap = 0; lp8.ifTranspose = false;
            LoadData(aL0[0], aL1[0], lp8);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
        }

        // Phase 3: hc_up (16 chunks = 32 tiles of K=256) -> 4-stream sigmoid*x_norm*0.25 -> auxF[0..2047] -> SCR_X!
#define HC1_W8_UP_FIX(PNT) do { \
    uint32_t _p = (PNT); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * 1024u], cL0[_pp * C_ELEMS], 4u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define HC1_W8_UP_VEC(PNT) do { \
    uint32_t _p = (PNT); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    uint32_t _strm = _p >> 3u; uint32_t _sub = _p & 7u; \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    VfDrainW8_S1_Scale(reinterpret_cast<__ubuf__ half*>(partialH[_pp * 1024u].GetPhyAddr()), \
                       reinterpret_cast<__ubuf__ half*>(smH[_pp * 512u].GetPhyAddr()), \
                       reinterpret_cast<__ubuf__ float*>(workF[4096u + _sub * N_TILE].GetPhyAddr()), upScale); \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    if (_sub == 0u) { \
        if (_strm > 0u) { WaitFlag<HardEvent::V_MTE1>(1); } \
        CopyL1ToUb_Fast(workF[2048], bLoL1[_strm * 8192u], 256u); \
        SetFlag<HardEvent::MTE1_V>(1); \
    } \
    if (_sub == 7u) { \
        WaitFlag<HardEvent::MTE1_V>(1); \
        PipeBarrier<PIPE_V>(); \
        __ubuf__ float* _up = reinterpret_cast<__ubuf__ float*>(workF[4096].GetPhyAddr()); \
        __ubuf__ float* _xn = reinterpret_cast<__ubuf__ float*>(workF[2048].GetPhyAddr()); \
        __ubuf__ float* _ax = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr()); \
        if (_strm == 0u) { \
            VfInitMix(_up, _xn, _ax); \
        } else { \
            VfAccMix(_up, _xn, _ax); \
        } \
        PipeBarrier<PIPE_V>(); \
        SetFlag<HardEvent::V_MTE1>(1); \
    } \
} while (0)

        for (uint32_t ch = 16u; ch < 32u; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < 32u) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * W8_CHUNK], HC1_W8_ADDR(ch + (RING_N - 1u)), W8_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t b = 0u; b < 2u; ++b) {
                uint32_t nt = (ch - 16u) * 2u + b;
                uint32_t pp = nt & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (nt > 0u) { HC1_W8_UP_FIX(nt - 1u); }
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * W8_CHUNK + (b * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * W8_CHUNK + (b * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[pp * 512u], bL1Half[(l1pp * W8_CHUNK + W_BYTES + b * 512u) >> 1u], 16u);
                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(pEvt);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr()),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr()),
                    M, K_BURST, N_TILE, 0, 0, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + 2048u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr() + B_BYTES),
                    M, K_BURST, N_TILE, 0, 0, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);
                if (nt > 0u) { HC1_W8_UP_VEC(nt - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        HC1_W8_UP_FIX(31u);
        HC1_W8_UP_VEC(31u);
#undef HC1_W8_UP_FIX
#undef HC1_W8_UP_VEC
#undef HC1_W8_ADDR
        WaitFlag<HardEvent::FIX_M>(0);          WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(1);         WaitFlag<HardEvent::V_MTE1>(2); WaitFlag<HardEvent::V_MTE1>(3);
        for (uint8_t e = 0u; e < RING_N; ++e) WaitFlag<HardEvent::MTE1_MTE2>(e);
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(gSt[SCR_X], auxF[0], 2048u);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
    }

    // BATCHED HcMix: 1-pass GroupedRmsNorm4 (1 x 32KB copy!) + batched 16KB gInj (4 rows at once, 1 barrier!)
    __aicore__ __attribute__((noinline)) void HcMix(uint32_t bank_id, uint32_t norm_off, uint32_t down_off, uint32_t up_off,
                                                    uint32_t hc_fmt, bool has_inj, uint32_t combine_blk = 0xFFFFFFFFu) {
        int64_t tx0 = GetSystemCycle();
        HcMix_W8_G256_Fused(bank_id, norm_off, down_off, up_off, has_inj, combine_blk);
    }

    __aicore__ __attribute__((noinline)) void HcCombine(uint32_t blk_off_f32) {
        DataCopy(auxF[0], gSt[blk_off_f32], 2048u);
        SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
        __ubuf__ float* _h = reinterpret_cast<__ubuf__ float*>(hF[0].GetPhyAddr());
        __ubuf__ float* _b = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
        float s0 = inj[0], s1 = inj[1], s2 = inj[2], s3 = inj[3];
        __VEC_SCOPE__ {
            uint32_t cnt64 = 64u;
            Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
            Reg::RegTensor<float> bv, hv;
            #pragma nounroll
            for (uint32_t i = 0; i < 32u; ++i) {
                uint32_t o = i * 64u;
                Reg::LoadAlign(bv, _b + o);
                Reg::LoadAlign(hv, _h + o);         Reg::Axpy(hv, bv, s0, m64); Reg::StoreAlign(_h + o,         hv, m64);
                Reg::LoadAlign(hv, _h + 2048u + o); Reg::Axpy(hv, bv, s1, m64); Reg::StoreAlign(_h + 2048u + o, hv, m64);
                Reg::LoadAlign(hv, _h + 4096u + o); Reg::Axpy(hv, bv, s2, m64); Reg::StoreAlign(_h + 4096u + o, hv, m64);
                Reg::LoadAlign(hv, _h + 6144u + o); Reg::Axpy(hv, bv, s3, m64); Reg::StoreAlign(_h + 6144u + o, hv, m64);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    // On-Chip Layer-1 PLE inside Stage 0 (IN-PLACE pleHist: ZERO 320 KB history copying!)
    __aicore__ __attribute__((noinline)) void RunLayer1Ple(uint32_t pos) {
        uint32_t pb   = static_cast<uint32_t>(cmdHdr.GetValue(13));
        uint32_t pOff = static_cast<uint32_t>(cmdHdr.GetValue(14));
        uint32_t hOff = static_cast<uint32_t>(cmdHdr.GetValue(15));

        constexpr uint32_t pleVOff = 128u * 132096u, pleNormBase = 160u * 132096u;
        (void)pleVOff;
        GemvW8_G256_Batch(pb, pOff, 40u, 4u, SCR_PLE_E, 2048u, SCR_PLE_K, 10240u, 1u, false, 0u, 1.0f);

        GlobalTensor<float> gNk, gNq, gNc, gCw;
        gNk.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[pb] + pOff + pleNormBase), 8192u);
        gNq.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[pb] + pOff + pleNormBase + 32768u), 8192u);
        gNc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[pb] + pOff + pleNormBase + 65536u), 8192u);
        gCw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[pb] + pOff + pleNormBase + 98304u), 32768u);

        DataCopy(auxF[0], gSt[SCR_PLE_V], 2048u);
        PipeBarrier<PIPE_ALL>();
        const float invSqrt2048 = 0.0220970869f;
        for (uint32_t s = 0; s < 4u; ++s) {
            DataCopy(workF[0],    gSt[SCR_PLE_K + s * 2048u], 2048u);
            DataCopy(workF[2048], gNk[s * 2048u], 2048u);
            DataCopy(workF[4096], gNq[s * 2048u], 2048u);
            DataCopy(workF[6144], gNc[s * 2048u], 2048u);
            PipeBarrier<PIPE_ALL>();
            RmsNormInUb(partialF[0], workF[0],      workF[2048], smF[0], 2048);
            RmsNormInUb(workF[0],    hF[s * 2048u], workF[4096], smF[0], 2048);
            Mul(workF[2048], partialF[0], workF[0], 2048);
            PipeBarrier<PIPE_V>();
            ReduceToUb(auxF[3008], workF[2048], smF[0], 2048);
            PipeBarrier<PIPE_ALL>();
            float dv = auxF.GetValue(3008) * invSqrt2048;
            float adv = (dv >= 0.0f) ? dv : -dv;
            if (adv < 1e-6f) adv = 1e-6f;
            auxF.SetValue(3008, adv);
            PipeBarrier<PIPE_ALL>();
            Sqrt(auxF[3016], auxF[3008], 8);
            PipeBarrier<PIPE_ALL>();
            float sdv = ((dv >= 0.0f) ? 1.0f : -1.0f) * auxF.GetValue(3016);
            float gv = ScalarSigmoid(sdv);
            Muls(workF[0], auxF[0], gv, 2048);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gSt[SCR_PLE_G + s * 2048u], workF[0], 2048u);
            RmsNormInUb(workF[2048], workF[0], workF[6144], smF[0], 2048);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gSt[hOff + (pos % 10u) * 8192u + s * 2048u], workF[2048], 2048u);
            PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t s = 0; s < 4u; ++s) {
            uint32_t c0 = s * 2048u;
            Duplicate(auxF[0], 0.0f, 2048);
            PipeBarrier<PIPE_V>();
            for (int32_t k = 0; k < 4; ++k) {
                int32_t srcT = static_cast<int32_t>(pos) - (3 - k) * 3;
                if (srcT >= 0) {
                    DataCopy(workF[0],    gCw[static_cast<uint32_t>(k) * 8192u + c0], 2048u);
                    DataCopy(workF[2048], gSt[hOff + static_cast<uint32_t>(srcT % 10) * 8192u + c0], 2048u);
                    PipeBarrier<PIPE_ALL>();
                    Mul(workF[0], workF[0], workF[2048], 2048);
                    PipeBarrier<PIPE_V>();
                    Add(auxF[0], auxF[0], workF[0], 2048);
                    PipeBarrier<PIPE_ALL>();
                }
            }
            VecSilu(workF[0], auxF[0], smF[0], 2048);
            PipeBarrier<PIPE_ALL>();
            DataCopy(workF[2048], gSt[SCR_PLE_G + c0], 2048u);
            PipeBarrier<PIPE_ALL>();
            Add(workF[0], workF[0], workF[2048], 2048);
            PipeBarrier<PIPE_V>();
            Add(hF[c0], hF[c0], workF[0], 2048);
            PipeBarrier<PIPE_ALL>();
        }
        PipeBarrier<PIPE_ALL>();
    }

    // L1-Resident Double-Buffered EXACT FP32 GDN:
    //   Reads S ONCE from DRAM per head into bL1[0/1] (64KB ping-pong overlapped with V+MTE3!),
    //   2-row unrolled FP32 __VEC_SCOPE__ with overlapped L1->UB (smF[0/4096]) & UB->GM!

    //   - Launches t=0 x load FIRST (+ MTE2_V(0)), then immediately 256 KiB nd2nz GM->L1 burst in parallel!
    //   - Uses verified HcMix_F16_Batch control regs (set_loop3_para/set_fmatrix_b + load_cbuf_to_ca/cb)!
    //   - Entry & Exit PipeBarrier<PIPE_ALL>() guarantees 100% GM coherency for RunGdn/RunGdn_Batch SCR_Y_TMP readback!
