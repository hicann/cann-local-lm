    //   - When reuse_a == true (immediately after rFmt==10u Router), reuses aL0[0..32767] + rSc with ZERO input prep!
    //   - Single-shot S-token SwiGLU + quant (1 pipeline fence + 1 V_MTE3) + 1 strided DataCopy per tile!
    // The first five chunks are all from the eight-chunk gate projection.
    // MTE2->MTE1 events 0..4 transfer ownership to the shared expert ring.
    __aicore__ inline void PrefetchSharedGate(GM_ADDR gate) {
        constexpr uint32_t chunk = 132096u;
        for (uint8_t p = 0; p < 5; ++p) {
            CopyGmToL1_Fast(bL1[p * chunk], gate + p * chunk, chunk);
            SetFlag<HardEvent::MTE2_MTE1>(p);
        }
    }

    __aicore__ __attribute__((noinline)) void RunSharedExpert_W8_G256_Batch(
            uint32_t tb, uint32_t shGOff, uint32_t shUOff, uint32_t shDOff, uint32_t S,
            bool reuse_a = false, const float* reuseSc = nullptr, bool prefetched = false) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 128u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, W8_CHUNK = 132096u, C_ELEMS = 4096u, RING_N = 6u;
        GM_ADDR gGu0 = banks[tb] + shGOff;
        GM_ADDR gGu1 = banks[tb] + shUOff;
        GM_ADDR gDn  = banks[tb] + shDOff;
#define SHB_W8_ADDR(CH) (((CH) < 8u)  ? (gGu0 + static_cast<uint64_t>(CH) * W8_CHUNK) : \
                        (((CH) < 16u) ? (gGu1 + static_cast<uint64_t>((CH) - 8u) * W8_CHUNK) : \
                                        (gDn  + static_cast<uint64_t>((CH) - 16u) * W8_CHUNK)))

        static_assert(RING_N == 6u && W8_CHUNK == 132096u, "shared gate prefetch layout");
        if (!prefetched) PrefetchSharedGate(gGu0);
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(RING_N - 1u));
        LoadFbufOnce(sDiv512);

        const DataCopyParams dP8{8, 1, 0, 15};
        float qSc[8];
        if (reuse_a && reuseSc != nullptr) {
            for (uint32_t t = 0u; t < S; ++t) qSc[t] = reuseSc[t];
        } else {
            {
                LocalTensor<int8_t> zU = smUb.Get<int8_t>()[4096];
                Duplicate(zU, static_cast<int8_t>(0), 4096);
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
                DataCopyParams zP{1, 128, 0, 0};
                for (uint32_t b = 0u; b < 8u; ++b) DataCopy(aL1[b * 4096u], zU, zP);
                PipeBarrier<PIPE_MTE3>();
                SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
                SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);
            }
            const uint32_t c0 = (S <= 4u) ? S : 4u;
            CopyL1ToUb_Fast(hF[0], bLoL1[0], static_cast<uint16_t>(c0 * 256u));
            if (S > 4u) CopyL1ToUb_Fast(smF[0], bLoL1[32768u], static_cast<uint16_t>((S - 4u) * 256u));
            SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
            for (uint32_t t = 0u; t < S; ++t) {
                __ubuf__ float* _xt = reinterpret_cast<__ubuf__ float*>(
                    ((t < 4u) ? hF[t * 2048u] : smF[(t - 4u) * 2048u]).GetPhyAddr());
                __ubuf__ float* _mx = reinterpret_cast<__ubuf__ float*>(auxF[2944u + t * 8u].GetPhyAddr());
                __VEC_SCOPE__ {
                    uint32_t cnt64 = 64u, cnt1 = 1u;
                    Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                    Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                    Reg::RegTensor<float> x0, ax, mxv, r0v, v127, inv;
                    Reg::Duplicate(v127, 127.0f, m1);
                    Reg::LoadAlign(x0, _xt); Reg::Abs(mxv, x0, m64);
                    #pragma nounroll
                    for (uint16_t i = 1; i < 32u; ++i) {
                        Reg::LoadAlign(x0, _xt + static_cast<uint32_t>(i) * 64u);
                        Reg::Abs(ax, x0, m64); Reg::Max(mxv, mxv, ax, m64);
                    }
                    Reg::Reduce<Reg::ReduceType::MAX>(r0v, mxv, m64);
                    Reg::Maxs(r0v, r0v, 1e-6f, m1);
                    Reg::StoreAlign(_mx, r0v, m1);
                    Reg::Div(r0v, v127, r0v, m1);
                    Reg::Duplicate(inv, r0v, m64);
                    #pragma nounroll
                    for (uint16_t i = 0; i < 32u; ++i) {
                        uint32_t o = static_cast<uint32_t>(i) * 64u;
                        Reg::LoadAlign(x0, _xt + o); Reg::Mul(x0, x0, inv, m64); Reg::StoreAlign(_xt + o, x0, m64);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            LocalTensor<int8_t> qUAll = workUb.Get<int8_t>()[0];
            Cast(partialH[0], hF[0], RoundMode::CAST_RINT, static_cast<int32_t>(c0 * 2048u));
            PipeBarrier<PIPE_V>();
            Cast(qUAll[0], partialH[0], RoundMode::CAST_RINT, static_cast<int32_t>(c0 * 2048u));
            if (S > 4u) {
                PipeBarrier<PIPE_V>();
                Cast(partialH[0], smF[0], RoundMode::CAST_RINT, static_cast<int32_t>((S - 4u) * 2048u));
                PipeBarrier<PIPE_V>();
                Cast(qUAll[8192], partialH[0], RoundMode::CAST_RINT, static_cast<int32_t>((S - 4u) * 2048u));
            }
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
            for (uint32_t t = 0u; t < S; ++t) {
                for (uint32_t b = 0u; b < 8u; ++b) DataCopy(aL1[b * 4096u + t * 32u], qUAll[t * 2048u + b * 256u], dP8);
            }
            SetFlag<HardEvent::MTE3_MTE1>(2);
            SetFlag<HardEvent::MTE3_V>(2);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t t = 0u; t < S; ++t) qSc[t] = auxF.GetValue(2944u + t * 8u) / 127.0f;
            WaitFlag<HardEvent::MTE3_MTE1>(2);
            WaitFlag<HardEvent::MTE3_V>(2);
            SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
            LoadData2DParams lpA64{}; lpA64.startIndex = 0; lpA64.repeatTimes = 64u; lpA64.srcStride = 1; lpA64.dstGap = 0; lpA64.ifTranspose = false;
            LoadData(aL0[0], aL1[0], lpA64);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
        }

        SetFlag<HardEvent::FIX_M>(0);          SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);         SetFlag<HardEvent::V_MTE1>(3);

        // 1) sh_gate + sh_up (16 chunks = 32 bursts = 4 tiles x 8 bursts) -> hF[t*1024 + nt*256]!
#define SHB_W8_GU_FIX(PBI) do { \
    uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * 4096u], cL0[_pp * C_ELEMS], 16u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define SHB_W8_GU_VEC(PBI) do { \
    uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    uint32_t _bId = _p & 7u; uint32_t _nt = _p >> 3u; \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    { \
        __ubuf__ half*  _ph = reinterpret_cast<__ubuf__ half*>(partialH[_pp * 4096u].GetPhyAddr()); \
        __ubuf__ half*  _sh = reinterpret_cast<__ubuf__ half*>(smH[_pp * 512u].GetPhyAddr()); \
        __ubuf__ float* _hf = reinterpret_cast<__ubuf__ float*>(hF[_nt * N_TILE].GetPhyAddr()); \
        uint16_t _S16 = static_cast<uint16_t>(S); \
        if (_bId == 0u) { \
            VfInitSharedH(_ph, _sh, _hf, _S16); \
        } else { \
            VfAccSharedH(_ph, _sh, _hf, _S16); \
        } \
    } \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(_se); \
} while (0)

        for (uint32_t ch = 0u; ch < 16u; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
            CopyGmToL1_Fast(bL1[l1pf * W8_CHUNK], SHB_W8_ADDR(ch + (RING_N - 1u)), W8_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t b = 0u; b < 2u; ++b) {
                uint32_t bi = ch * 2u + b;
                uint32_t bId = bi & 7u;
                uint32_t pp = bi & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (bi > 0u) { SHB_W8_GU_FIX(bi - 1u); }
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
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + bId * 4096u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr()),
                    M, K_BURST, N_TILE, 0, 0, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + bId * 4096u + 2048u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr() + B_BYTES),
                    M, K_BURST, N_TILE, 0, 0, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);
                if (bi > 0u) { SHB_W8_GU_VEC(bi - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        SHB_W8_GU_FIX(31u);
        SHB_W8_GU_VEC(31u);
#undef SHB_W8_GU_FIX
#undef SHB_W8_GU_VEC

        // 1.5) SINGLE-SHOT In-UB SwiGLU + Interleave + AbsMax + quant ALL S tokens -> aL0[0..8191] (ZERO PIPE_ALL, ZERO aL1 zeroing!)
        float dnSc[8];
        {
            for (uint32_t t = 0u; t < S; ++t) {
                float qs = qSc[t];
                __ubuf__ float* _hf = reinterpret_cast<__ubuf__ float*>(hF[t * 1024u].GetPhyAddr());
                __ubuf__ float* _wf = reinterpret_cast<__ubuf__ float*>(workF[t * 512u].GetPhyAddr());
                __ubuf__ float* _mx = reinterpret_cast<__ubuf__ float*>(auxF[2944u + t * 8u].GetPhyAddr());
                __VEC_SCOPE__ {
                    uint32_t cnt64 = 64u, cnt1 = 1u;
                    Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                    Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                    Reg::RegTensor<float> ge, go, ue, uo, t0, q0, q1, ax, mxv, r0v;
                    Reg::Duplicate(mxv, 0.0f, m64);
                    #pragma nounroll
                    for (uint16_t j = 0; j < 4u; ++j) {
                        uint32_t o = static_cast<uint32_t>(j) * 128u;
                        Reg::LoadAlign(ge, _hf + o);             Reg::LoadAlign(ue, _hf + 512u + o);
                        Reg::Muls(ge, ge, qs, m64);              Reg::Muls(ue, ue, qs, m64);
                        Reg::Maxs(t0, ge, -40.0f, m64);          Reg::Mins(t0, t0, 40.0f, m64);
                        Reg::Neg(t0, t0, m64);                   Reg::Exp(t0, t0, m64);
                        Reg::Adds(t0, t0, 1.0f, m64);            Reg::Div(ge, ge, t0, m64);
                        Reg::Mul(ge, ge, ue, m64);
                        Reg::LoadAlign(go, _hf + o + 64u);       Reg::LoadAlign(uo, _hf + 512u + o + 64u);
                        Reg::Muls(go, go, qs, m64);              Reg::Muls(uo, uo, qs, m64);
                        Reg::Maxs(t0, go, -40.0f, m64);          Reg::Mins(t0, t0, 40.0f, m64);
                        Reg::Neg(t0, t0, m64);                   Reg::Exp(t0, t0, m64);
                        Reg::Adds(t0, t0, 1.0f, m64);            Reg::Div(go, go, t0, m64);
                        Reg::Mul(go, go, uo, m64);
                        Reg::Interleave(q0, q1, ge, go);
                        Reg::StoreAlign(_wf + o,       q0, m64);
                        Reg::StoreAlign(_wf + o + 64u, q1, m64);
                        Reg::Abs(ax, q0, m64); Reg::Max(mxv, mxv, ax, m64);
                        Reg::Abs(ax, q1, m64); Reg::Max(mxv, mxv, ax, m64);
                    }
                    Reg::Reduce<Reg::ReduceType::MAX>(r0v, mxv, m64);
                    Reg::Maxs(r0v, r0v, 1e-6f, m1);
                    Reg::StoreAlign(_mx, r0v, m1);
                }
            }
            SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
            for (uint32_t t = 0u; t < S; ++t) {
                float mx = auxF.GetValue(2944u + t * 8u); if (mx < 1e-6f) mx = 1e-6f;
                dnSc[t] = (mx / 127.0f) * bShGate[t];
                Muls(workF[t * 512u], workF[t * 512u], 127.0f / mx, 512);
            }
            PipeBarrier<PIPE_V>();
            LocalTensor<half>   qH = workUb.Get<half>()[8192]; // workUb[16384..24575] (4096 halfs = 8 KiB)
            LocalTensor<int8_t> qU = smUb.Get<int8_t>()[0];    // 4096 bytes
            Cast(qH, workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(S * 512u));
            PipeBarrier<PIPE_V>();
            Cast(qU, qH, RoundMode::CAST_RINT, static_cast<int32_t>(S * 512u));
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
            for (uint32_t t = 0u; t < S; ++t) {
                DataCopy(aL1[0u    + t * 32u], qU[t * 512u],       dP8);
                DataCopy(aL1[4096u + t * 32u], qU[t * 512u + 256u], dP8);
            }
            SetFlag<HardEvent::MTE3_V>(2);    WaitFlag<HardEvent::MTE3_V>(2);
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::FIX_M>(0);  SetFlag<HardEvent::FIX_M>(1);
            LoadData2DParams lpA16{}; lpA16.startIndex = 0; lpA16.repeatTimes = 16u; lpA16.srcStride = 1; lpA16.dstGap = 0; lpA16.ifTranspose = false;
            LoadData(aL0[0], aL1[0], lpA16);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
        }

        // 2) sh_down (8 chunks = 16 bursts = 8 tiles x 2 bursts) -> hF[as] -> gSt[SCR_B_BLK + t*2048 + nt*256]!
        bool mte3Pend[2] = {false, false};
        const DataCopyParams blkOutP{static_cast<uint16_t>(S), 32u, 0u, 224u};
#define SHB_W8_DN_FIX(PBI) do { \
    uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * 4096u], cL0[_pp * C_ELEMS], 16u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define SHB_W8_DN_VEC(PBI) do { \
    uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    uint32_t _bId = _p & 1u; uint32_t _nt = _p >> 1u; \
    uint32_t _as = (_nt & 1u) * 2048u; uint8_t _ae = static_cast<uint8_t>(_nt & 1u); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    if (_bId == 0u && mte3Pend[_ae]) { WaitFlag<HardEvent::MTE3_V>(_ae); mte3Pend[_ae] = false; } \
    { \
        __ubuf__ half*  _ph = reinterpret_cast<__ubuf__ half*>(partialH[_pp * 4096u].GetPhyAddr()); \
        __ubuf__ half*  _sh = reinterpret_cast<__ubuf__ half*>(smH[_pp * 512u].GetPhyAddr()); \
        __ubuf__ float* _hf = reinterpret_cast<__ubuf__ float*>(hF[_as].GetPhyAddr()); \
        uint16_t _S16 = static_cast<uint16_t>(S); \
        if (_bId == 0u) { \
            VfInitW8H(_ph, _sh, _hf, _S16); \
        } else { \
            VfAccW8InterleaveH(_ph, _sh, _hf, _S16); \
        } \
    } \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    if (_bId == 1u) { \
        for (uint32_t _t = 0u; _t < S; ++_t) { Muls(hF[_as + _t * N_TILE], hF[_as + _t * N_TILE], dnSc[_t], N_TILE); } \
        SetFlag<HardEvent::V_MTE3>(_ae); WaitFlag<HardEvent::V_MTE3>(_ae); \
        DataCopy(gSt[SCR_B_BLK + _nt * N_TILE], hF[_as], blkOutP); \
        SetFlag<HardEvent::MTE3_V>(_ae); \
        mte3Pend[_ae] = true; \
    } \
} while (0)

        for (uint32_t ch = 16u; ch < 24u; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < 24u) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * W8_CHUNK], SHB_W8_ADDR(ch + (RING_N - 1u)), W8_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t b = 0u; b < 2u; ++b) {
                uint32_t bi = (ch - 16u) * 2u + b;
                uint32_t pp = bi & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (bi > 0u) { SHB_W8_DN_FIX(bi - 1u); }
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
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + b * 4096u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr()),
                    M, K_BURST, N_TILE, 0, 0, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + b * 4096u + 2048u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr() + B_BYTES),
                    M, K_BURST, N_TILE, 0, 0, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);
                if (bi > 0u) { SHB_W8_DN_VEC(bi - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        SHB_W8_DN_FIX(15u);
        SHB_W8_DN_VEC(15u);
#undef SHB_W8_DN_FIX
#undef SHB_W8_DN_VEC
#undef SHB_W8_ADDR
        if (mte3Pend[0]) { WaitFlag<HardEvent::MTE3_V>(0); }
        if (mte3Pend[1]) { WaitFlag<HardEvent::MTE3_V>(1); }
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::FIX_M>(0);          WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);         WaitFlag<HardEvent::V_MTE1>(3);
        for (uint8_t e = 0u; e < RING_N; ++e) WaitFlag<HardEvent::MTE1_MTE2>(e);
    }
    // Only the diagonal G128 rows are consumed. The two slots are zeroed once per
    // layer; stale diagonal rows beyond nAct never reach the cropped Fixpipe.
    __aicore__ inline void StageExpertA(const uint32_t* tokens, uint32_t count, uint32_t slot) {
        LocalTensor<int8_t> raw = workUb.Get<int8_t>()[16384];
        LoadData2DParams lp{};
        lp.repeatTimes = 64u; lp.srcStride = 1;
        for (uint32_t i = 0; i < count; ++i) {
            for (uint32_t s = 0; s < 4u; ++s) {
                for (uint32_t g = 0; g < 4u; ++g) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    uint32_t dst = slot + (i >> 2u) * 32768u + s * 8192u + g * 2080u + (i & 3u) * 128u;
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[dst].GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ void*>(raw[tokens[i] * 2048u + s * 512u + g * 128u].GetPhyAddr()),
                                      0, 4, 1, 0, 15);
#endif
                }
            }
        }
        SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
        LoadData(aL0[slot], aL1[slot], lp);
        if (count > 4u) LoadData(aL0[32768], aL1[32768], lp);
        SetFlag<HardEvent::MTE1_M>(2);
    }

    // Preserve the four FP16 group products and their order. Widen only
    // the completed span; do not round-trip it via partialH and workF.
    template<bool DOWN>
    __aicore__ inline void AccumulateSymExpert(__ubuf__ half* p, __ubuf__ half* s,
                                               LocalTensor<float> dst, uint32_t rows,
                                               uint32_t span, float weight) {
        __ubuf__ float* out = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
        __VEC_SCOPE__ {
            uint32_t nh = 128u, nf = 64u;
            Reg::MaskReg mh = Reg::UpdateMask<half>(nh), mf = Reg::UpdateMask<float>(nf);
            Reg::RegTensor<half> a0, a1, pv, sv;
            Reg::RegTensor<float> even, odd, x0, x1, x2, x3, prev;
            #pragma nounroll
            for (uint32_t t = 0u; t < rows; ++t) {
                __ubuf__ half* row = p + t * 1024u;
                Reg::LoadAlign(pv, row); Reg::LoadAlign(sv, s); Reg::Mul(a0, pv, sv, mh);
                Reg::LoadAlign(pv, row + 128u); Reg::LoadAlign(sv, s + 128u); Reg::Mul(a1, pv, sv, mh);
                #pragma nounroll
                for (uint16_t r = 1u; r < 4u; ++r) {
                    uint32_t k = r * 256u;
                    Reg::LoadAlign(pv, row + k); Reg::LoadAlign(sv, s + k); Reg::Mula(a0, pv, sv, mh);
                    Reg::LoadAlign(pv, row + k + 128u); Reg::LoadAlign(sv, s + k + 128u); Reg::Mula(a1, pv, sv, mh);
                }
                Reg::Cast<float, half, kF16ToF32Even>(even, a0, mh);
                Reg::Cast<float, half, kF16ToF32Odd>(odd, a0, mh);
                Reg::Interleave(x0, x1, even, odd);
                Reg::Cast<float, half, kF16ToF32Even>(even, a1, mh);
                Reg::Cast<float, half, kF16ToF32Odd>(odd, a1, mh);
                Reg::Interleave(x2, x3, even, odd);
                __ubuf__ float* d = out + t * 256u;
                if constexpr (DOWN) {
#define EXPERT_AXPY(X, O) Reg::LoadAlign(prev, d + O); Reg::Axpy(prev, X, weight, mf); Reg::StoreAlign(d + O, prev, mf)
                    EXPERT_AXPY(x0, 0u); EXPERT_AXPY(x1, 64u); EXPERT_AXPY(x2, 128u); EXPERT_AXPY(x3, 192u);
#undef EXPERT_AXPY
                } else {
                    if (span != 0u) {
                        Reg::LoadAlign(prev, d); Reg::Add(x0, prev, x0, mf);
                        Reg::LoadAlign(prev, d + 64u); Reg::Add(x1, prev, x1, mf);
                        Reg::LoadAlign(prev, d + 128u); Reg::Add(x2, prev, x2, mf);
                        Reg::LoadAlign(prev, d + 192u); Reg::Add(x3, prev, x3, mf);
                    }
                    Reg::StoreAlign(d, x0, mf); Reg::StoreAlign(d + 64u, x1, mf);
                    Reg::StoreAlign(d + 128u, x2, mf); Reg::StoreAlign(d + 192u, x3, mf);
                }
            }
        }
    }

    //   - Reads SCR_B_X from on-chip bLoL1 (ZERO GM activation read, ZERO startup PIPE_ALL!)
    //   - Packs up to 4 active tokens into 1 M=16 mad_s8s4 (4x fewer Cube/Fixpipe/V_MTE1(7) ops!)
    //   - Keep quantized SwiGLU rows in expert-major, ascending-token order in bLoL1.
    //   - Bridge-prefetches Down[0..3] during the final four GU chunks.
    //   - Double-buffered aL0[(u&1)*16384] in Down from on-chip bLoL1 (ZERO GM reads, ZERO quant, ZERO expert flush!)
    __aicore__ __attribute__((noinline)) void GemvSymW4_B128_BatchUnique_GUDown(
            uint32_t eb, uint32_t expBaseOff, uint32_t expStride, uint32_t expDnOff,
            uint32_t shBank, uint32_t shGOff, uint32_t shDOff,
            uint32_t nUniq, uint32_t S, bool includeShared, bool initFromBlk,
            bool reuse_router_q8 = false, const float* reuseSc = nullptr) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u, RING_N = 6u;
        constexpr uint32_t PACK_CHUNK  = 135168u;
        constexpr uint32_t SM_STRIDE   = 1024u;
        constexpr uint32_t C_ELEMS = M * N_TILE, OUT_ELEMS = 4096u;
        constexpr uint32_t X_Q8_RAW_L1 = 819200u; // above the shared W8 ring
        static_assert(RING_N * PACK_CHUNK <= X_Q8_RAW_L1, "weight ring overlaps router rows");
        static_assert(RING_N - 1u <= 8u, "GU priming must fit even one expert");
        const uint32_t N_TOT_EXP   = nUniq + (includeShared ? 1u : 0u);
        const uint32_t TOTAL_GU_CH = N_TOT_EXP * 8u;
        const uint32_t TOTAL_DN_CH = N_TOT_EXP * 4u;
        if (N_TOT_EXP == 0u) return;

#define GUD_GU_ADDR(CH) ((((CH) >> 3u) == nUniq) ? \
            (banks[shBank] + static_cast<uint64_t>(shGOff) + static_cast<uint64_t>((CH) & 7u) * PACK_CHUNK) : \
            (banks[eb] + static_cast<uint64_t>(expBaseOff) + static_cast<uint64_t>(bUniqE[(CH) >> 3u]) * expStride + static_cast<uint64_t>((CH) & 7u) * PACK_CHUNK))
#define GUD_DN_ADDR(CH) ((((CH) >> 2u) == nUniq) ? \
            (banks[shBank] + static_cast<uint64_t>(shDOff) + static_cast<uint64_t>((CH) & 3u) * PACK_CHUNK) : \
            (banks[eb] + static_cast<uint64_t>(expBaseOff) + static_cast<uint64_t>(bUniqE[(CH) >> 2u]) * expStride + static_cast<uint64_t>(expDnOff) + static_cast<uint64_t>((CH) & 3u) * PACK_CHUNK))

        // Five SymW4 chunks in flight, including all of Down expert 0 at the bridge.
        PipeBarrier<PIPE_ALL>();
        for (uint32_t p = 0; p < (RING_N - 1u); ++p) {
            CopyGmToL1_Fast(bL1[p * PACK_CHUNK], GUD_GU_ADDR(p), PACK_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(RING_N - 1u));
        LoadFbufOnce(sDiv512);

        float bSc[8];
        {
            LocalTensor<int8_t> pU = smUb.Get<int8_t>()[16384];
            Duplicate(pU, static_cast<int8_t>(0), 8192);
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            for (uint32_t s = 0; s < 8u; ++s) {
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[s * 8192u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(pU[0].GetPhyAddr()), 0, 1u, 256u, 0u, 0u);
            }
#endif
            PipeBarrier<PIPE_MTE3>();
            SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);
        }
        if (reuse_router_q8 && reuseSc != nullptr) {
            //   Eliminates 8x Abs/ReduceMax + 8x pipeline fence stalls + 8x Muls/Cast across all 40 MoE layers!
            for (uint32_t t = 0; t < S; ++t) { bSc[t] = reuseSc[t]; }

        } else {
            for (uint32_t t = 0; t < S; ++t) {
                CopyL1ToUb_Fast(workF[0], bLoL1[t * 8192u], 256u);
                SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
                Abs(workF[4096], workF[0], 2048);
                PipeBarrier<PIPE_V>();
                ReduceMax(auxF[3008], workF[4096], partialF[2048], 2048, false);
                PipeBarrier<PIPE_ALL>();
                float mx = auxF.GetValue(3008); if (mx < 1e-6f) mx = 1e-6f;
                bSc[t] = mx / 127.0f;
                Muls(workF[0], workF[0], 1.0f / bSc[t], 2048);
                PipeBarrier<PIPE_V>();

                LocalTensor<half>   qH = workUb.Get<half>()[8192];
                LocalTensor<int8_t> qU = smUb.Get<int8_t>()[0];
                Cast(qH, workF[0], RoundMode::CAST_RINT, 2048);
                PipeBarrier<PIPE_V>();
                Cast(qU, qH, RoundMode::CAST_RINT, 2048);
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[X_Q8_RAW_L1 + t * 2048u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(qU[0].GetPhyAddr()), 0, 1, 64u, 0, 0);
#endif
                SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);
                SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
            }
        }
        SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);

        // Keep all eight raw rows in the upper half of workUb until Down starts.
        CopyL1ToUb_Fast(workUb.Get<int8_t>()[16384], bL1[X_Q8_RAW_L1], static_cast<uint16_t>(S * 64u));
        SetFlag<HardEvent::MTE1_MTE3>(2); WaitFlag<HardEvent::MTE1_MTE3>(2);
        SetFlag<HardEvent::FIX_M>(0);          SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);         SetFlag<HardEvent::V_MTE1>(3);

        uint32_t stepCnt = 0u, guSlot = 0u, nextSlot = 0u;
        uint32_t prevGrpBase = 0u, prevGrpCnt = 0u, prevASpan = 0u, prevNt = 0u, prevSpPP = 0u;
        uint32_t prevActT[4] = {0u, 0u, 0u, 0u};
        bool prevFirstInSpan = false, prevLastInSpan = false, hasPrev = false;

#define DRAIN_BGUD_GU_FIX() do { \
    uint32_t _cpp = (stepCnt - 1u) & 1u; uint8_t _pe = static_cast<uint8_t>(_cpp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_cpp * OUT_ELEMS], cL0[_cpp * C_ELEMS], static_cast<uint16_t>(4u * prevGrpCnt)); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define DRAIN_BGUD_GU_VEC() do { \
    uint32_t _cpp = (stepCnt - 1u) & 1u; uint8_t _pe = static_cast<uint8_t>(_cpp); \
    uint8_t _se = static_cast<uint8_t>(2u + prevSpPP); \
    if (prevFirstInSpan) { WaitFlag<HardEvent::MTE1_V>(_se); } \
    __ubuf__ half* _pb = reinterpret_cast<__ubuf__ half*>(partialH[_cpp * OUT_ELEMS].GetPhyAddr()); \
    __ubuf__ half* _sb = reinterpret_cast<__ubuf__ half*>(smH[prevSpPP * SM_STRIDE].GetPhyAddr()); \
    { \
        AccumulateSymExpert<false>(_pb, _sb, auxF[prevGrpBase * N_TILE], prevGrpCnt, prevASpan, 0.0f); \
        if (prevLastInSpan) { SetFlag<HardEvent::V_MTE1>(_se); } \
    } \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    if (prevASpan == 3u) { \
        for (uint32_t _gt = 0; _gt < prevGrpCnt; ++_gt) { \
            uint32_t _ai = prevGrpBase + _gt; \
            Muls(hF[_ai * 1024u + prevNt * N_TILE], auxF[_ai * N_TILE], bSc[prevActT[_gt]], N_TILE); \
        } \
        PipeBarrier<PIPE_V>(); \
    } \
} while (0)

        // 1) BatchUnique GU, SwiGLU+quant and next-expert A preload.
        uint32_t actT[8], nAct = 0u, nGrps = 1u;
        uint32_t nxtActTGu[8], nxtNActGu = 0u, nxtNGrpsGu = 1u;
        // Symmetric scale tiles end at smF[1024]; Down outputs start at
        // smF[2048]. The 72 padded maxima fit in this gap across both phases.
        constexpr uint32_t peakBase = 1024u;
        uint32_t pairCursor = 0u;
        bool guA0Preloaded = false, reuseExpertRows = false;
        const bool profileExperts = cmdHdr.GetValue(18) == 4;
        SetFlag<HardEvent::MTE3_V>(0); // qSwU is free for the first expert.
        for (uint32_t ch = 0; ch < TOTAL_GU_CH; ++ch) {
            uint32_t l1pp = ch % RING_N, l1pf = (ch + (RING_N - 1u)) % RING_N;
            uint32_t nch = ch + (RING_N - 1u);
            // A one-expert batch only has four Down chunks. Leave the
            // unused slot's free event for the common final drain.
            if (nch < TOTAL_GU_CH + TOTAL_DN_CH) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                if (nch < TOTAL_GU_CH) {
                    CopyGmToL1_Fast(bL1[l1pf * PACK_CHUNK], GUD_GU_ADDR(nch), PACK_CHUNK);
                } else {
                    uint32_t dnCh = nch - TOTAL_GU_CH;
                    CopyGmToL1_Fast(bL1[l1pf * PACK_CHUNK], GUD_DN_ADDR(dnCh), PACK_CHUNK);
                }
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }

            uint32_t u = ch >> 3u;
            if ((ch & 7u) == 0u) {
                if (u == 0u) {
                    for (uint32_t t = 0; t < S; ++t) if (bUniqMask[u] & (1u << t)) actT[nAct++] = t;
                    nGrps = (nAct + 3u) >> 2u;
                    StageExpertA(actT, nAct, 0u);
                } else {
                    guSlot = nextSlot;
                    nAct = nxtNActGu;
                    nGrps = nxtNGrpsGu;
                    for (uint32_t i = 0u; i < nAct; ++i) actT[i] = nxtActTGu[i];
                }
                if (!reuseExpertRows) WaitFlag<HardEvent::MTE1_M>(2);
            } else if ((ch & 7u) == 6u && u + 1u < N_TOT_EXP) {
                int64_t setup = profileExperts ? GetSystemCycle() : 0;
                nxtNActGu = 0u;
                for (uint32_t t = 0; t < S; ++t) if (bUniqMask[u + 1u] & (1u << t)) nxtActTGu[nxtNActGu++] = t;
                nxtNGrpsGu = (nxtNActGu + 3u) >> 2u;
                // Identical masks imply identical ascending token rows. Only GU
                // uses the original router input; Down is expert-specific.
                reuseExpertRows = bUniqMask[u] == bUniqMask[u + 1u];
                guA0Preloaded = reuseExpertRows || (nGrps == 1u && nxtNGrpsGu == 1u);
                nextSlot = reuseExpertRows ? guSlot : (guA0Preloaded ? (guSlot ^ 32768u) : 0u);
                if (guA0Preloaded && !reuseExpertRows) StageExpertA(nxtActTGu, nxtNActGu, nextSlot);
                if (profileExperts) {
                    moeDetail[0] += GetSystemCycle() - setup;
                    moeDetail[3] += reuseExpertRows ? 1 : 0;
                }
            }

            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t s = 0; s < 2u; ++s) {
                uint32_t spanIdx = ch * 2u + s;
                uint32_t spPP    = spanIdx & 1u;
                uint32_t locSpan = (ch & 7u) * 2u + s;
                uint32_t aSpan   = locSpan & 3u;
                uint32_t nt      = locSpan >> 2u;
                uint8_t  sEvt    = static_cast<uint8_t>(2u + spPP);

                for (uint32_t grp = 0; grp < nGrps; ++grp) {
                    uint32_t gBase = grp * 4u;
                    uint32_t gCnt  = (gBase + 4u <= nAct) ? 4u : (nAct - gBase);
                    bool didFix = false;
                    if (hasPrev) { DRAIN_BGUD_GU_FIX(); didFix = true; }
                    if (grp == 0u) {
                        LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]);
                        SetFlag<HardEvent::MTE1_M>(0);
                        LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                        WaitFlag<HardEvent::V_MTE1>(sEvt);
                        CopyL1ToUb_Fast(smH[spPP * SM_STRIDE], bL1Half[(l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN) / 2u], 64u);

                        SetFlag<HardEvent::MTE1_V>(sEvt);
                        SetFlag<HardEvent::MTE1_M>(1);
                    }
                    uint32_t cpp = stepCnt & 1u; uint8_t pEvt = static_cast<uint8_t>(cpp);
                    WaitFlag<HardEvent::FIX_M>(pEvt);
                    if (grp == 0u) { WaitFlag<HardEvent::MTE1_M>(0); }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + cpp * C_ELEMS,
                             reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + guSlot + grp * 32768u + aSpan * 8192u),
                             reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                             0, M, K_BURST, N_TILE, 0, false, false, true);
#endif
                    if (grp == 0u) { WaitFlag<HardEvent::MTE1_M>(1); }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + cpp * C_ELEMS,
                             reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + guSlot + grp * 32768u + aSpan * 8192u + 4096u),
                             reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                             0, M, K_BURST, N_TILE, 0, false, false, false);
#endif
                    SetFlag<HardEvent::M_FIX>(pEvt);
                    if (didFix) { DRAIN_BGUD_GU_VEC(); }
                    prevGrpBase = gBase; prevGrpCnt = gCnt; prevASpan = aSpan; prevNt = nt; prevSpPP = spPP;
                    for (uint32_t gt = 0; gt < gCnt; ++gt) prevActT[gt] = actT[gBase + gt];
                    prevFirstInSpan = (grp == 0u);
                    prevLastInSpan  = (grp + 1u == nGrps);
                    hasPrev = true;
                    ++stepCnt;
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));

            // End of expert u: drain last group + ZERO-pipeline fence Single-VF SwiGLU + Abs/Max + Scale (-> smF[4096..]/smH[9472..]) + INT8 -> bLoL1!
            // MTE2 can prefetch four chunks while the last GU group drains.
            if ((ch & 7u) == 7u) {
                if (hasPrev) { DRAIN_BGUD_GU_FIX(); DRAIN_BGUD_GU_VEC(); hasPrev = false; }
                int64_t activation = profileExperts ? GetSystemCycle() : 0;
                uint32_t curPairBase = pairCursor;
                pairCursor += nAct;
                // Finish activation before reading maxima and scaling in the next VF.
                __ubuf__ float* in = reinterpret_cast<__ubuf__ float*>(hF[0].GetPhyAddr());
                __ubuf__ float* out = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
                __ubuf__ float* maxima = reinterpret_cast<__ubuf__ float*>(smF[peakBase + curPairBase * 8u].GetPhyAddr());
                uint16_t rows = static_cast<uint16_t>(nAct);
                VfExpertSwiGlu(in, out, maxima, rows);
                PipeBarrier<PIPE_V>();
                VfExpertScale(out, maxima, rows);
                PipeBarrier<PIPE_V>();

                LocalTensor<half>   qSwH = smH[4096];

                // Unlike auxF, this stays untouched by the next GU accumulator.
                LocalTensor<int8_t> qSwU = smUb.Get<int8_t>()[24576];
                Cast(qSwH, workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(nAct * 512u));
                PipeBarrier<PIPE_V>();
                WaitFlag<HardEvent::MTE3_V>(0);
                Cast(qSwU, qSwH, RoundMode::CAST_RINT, static_cast<int32_t>(nAct * 512u));
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bLoL1[curPairBase * 512u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(qSwU.GetPhyAddr()), 0, 1, nAct * 16u, 0, 0);
#endif
                SetFlag<HardEvent::MTE3_V>(0);

                if (profileExperts) moeDetail[1] += GetSystemCycle() - activation;
                // A two-group expert owns both slots; wait for its final FIX before reuse.
                if (u + 1u < N_TOT_EXP && !guA0Preloaded) {
                    int64_t setup = profileExperts ? GetSystemCycle() : 0;
                    StageExpertA(nxtActTGu, nxtNActGu, 0u);
                    if (profileExperts) moeDetail[0] += GetSystemCycle() - setup;
                }
            }
        }
#undef DRAIN_BGUD_GU_FIX
#undef DRAIN_BGUD_GU_VEC
        int64_t transition = profileExperts ? GetSystemCycle() : 0;
        WaitFlag<HardEvent::MTE3_V>(0);

        // instead be consumed one expert at a time under the weight DMA.
        PipeBarrier<PIPE_ALL>();

        SetFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(0);
        int64_t tGudMid = GetSystemCycle();

        // GU and Down share the same 8192-byte tile diagonal:
        // g*2080 + row*128 + k*512. GU never touched the off-diagonal
        // zeros, and Down replaces every live row before loading it.
        SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
        if (initFromBlk) {
            DataCopy(hF[0], gSt[SCR_B_BLK], ((S < 4u) ? S : 4u) * 2048u);
            if (S > 4u) DataCopy(smF[2048], gSt[SCR_B_BLK + 4u * 2048u], ((S < 7u) ? (S - 4u) : 3u) * 2048u);
            if (S >= 8u) DataCopy(auxF[0], gSt[SCR_B_BLK + 7u * 2048u], 2048u);
            SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
        } else {
            Duplicate(hF[0], 0.0f, static_cast<int32_t>(((S < 4u) ? S : 4u) * 2048u));
            if (S > 4u) Duplicate(smF[2048], 0.0f, static_cast<int32_t>(((S < 7u) ? (S - 4u) : 3u) * 2048u));
            if (S >= 8u) Duplicate(auxF[0], 0.0f, 2048);
            PipeBarrier<PIPE_V>();
        }

        LoadData2DParams lpA16{}; lpA16.startIndex = 0; lpA16.repeatTimes = 16u; lpA16.srcStride = 1; lpA16.dstGap = 0; lpA16.ifTranspose = false;
        uint32_t prevU = 0u;
        hasPrev = false;

#define DRAIN_BGUD_DN_FIX() do { \
    uint32_t _cpp = (stepCnt - 1u) & 1u; uint8_t _pe = static_cast<uint8_t>(_cpp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_cpp * OUT_ELEMS], cL0[_cpp * C_ELEMS], static_cast<uint16_t>(4u * prevGrpCnt)); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define DRAIN_BGUD_DN_VEC() do { \
    uint32_t _cpp = (stepCnt - 1u) & 1u; uint8_t _pe = static_cast<uint8_t>(_cpp); \
    uint8_t _se = static_cast<uint8_t>(2u + prevSpPP); \
    if (prevFirstInSpan) { WaitFlag<HardEvent::MTE1_V>(_se); } \
    __ubuf__ half* _pb = reinterpret_cast<__ubuf__ half*>(partialH[_cpp * OUT_ELEMS].GetPhyAddr()); \
    __ubuf__ half* _sb = reinterpret_cast<__ubuf__ half*>(smH[prevSpPP * SM_STRIDE].GetPhyAddr()); \
     \
    for (uint32_t _gt = 0; _gt < prevGrpCnt; ++_gt) { \
        uint32_t _t  = prevActT[_gt]; \
        float    _sc = bSwSc[_t][(bUniqSlot[prevU] >> (4u * _t)) & 15u]; \
        LocalTensor<float> _dst = _t < 4u ? hF[_t * 2048u] : (_t < 7u ? smF[(_t - 3u) * 2048u] : auxF[0]); \
        { AccumulateSymExpert<true>(_pb + _gt * 1024u, _sb, _dst[prevNt * N_TILE], 1u, 0u, _sc); } \
    } \
    PipeBarrier<PIPE_V>(); \
    { \
        if (prevLastInSpan) { SetFlag<HardEvent::V_MTE1>(_se); } \
        set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    } \
} while (0)

        uint32_t nxtActTDn[8], nxtNActDn = 0u, nxtNGrpsDn = 1u;
        uint32_t downPair = 0u; // same expert and mask traversal as GU
        for (uint32_t ch = 0; ch < TOTAL_DN_CH; ++ch) {
            uint32_t gCh  = TOTAL_GU_CH + ch;
            uint32_t l1pp = gCh % RING_N, l1pf = (gCh + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < TOTAL_DN_CH) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * PACK_CHUNK], GUD_DN_ADDR(ch + (RING_N - 1u)), PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }

            uint32_t u = ch >> 2u;
            uint32_t aSlotOff = (u & 1u) * 16384u;
            if ((ch & 3u) == 0u) {
                if (u == 0u) {
                    uint32_t mask = bUniqMask[0];
                    nAct = 0u;
                    for (uint32_t t = 0; t < S; ++t) if (mask & (1u << t)) actT[nAct++] = t;
                    nGrps = (nAct + 3u) >> 2u;
                    SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
                    LocalTensor<int8_t> qDn = workUb.Get<int8_t>()[16384];
                    CopyL1ToUb_Fast(qDn, bLoL1[0], static_cast<uint16_t>(nAct * 16u));
                    downPair = nAct;
                    SetFlag<HardEvent::MTE1_MTE3>(2); WaitFlag<HardEvent::MTE1_MTE3>(2);
                    for (uint32_t grp = 0; grp < nGrps; ++grp) {
                        uint32_t gBase = grp * 4u;
                        uint32_t gCnt  = (gBase + 4u <= nAct) ? 4u : (nAct - gBase);
                        for (uint32_t gt = 0; gt < gCnt; ++gt) {
                            for (uint32_t g = 0; g < 4u; ++g) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[grp * 8192u + g * 2048u + (gt * 4u + g) * 32u].GetPhyAddr()),
                                                  reinterpret_cast<__ubuf__ void*>(qDn[(gBase + gt) * 512u + g * 128u].GetPhyAddr()),
                                                  0, 4, 1, 0, 15);
#endif
                            }
                        }
                    }
                    SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
                    for (uint32_t grp = 0; grp < nGrps; ++grp) {
                        LoadData(aL0[grp * 8192u], aL1[grp * 8192u], lpA16);
                    }
                    SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
                    if (profileExperts) moeDetail[2] += GetSystemCycle() - transition;
                } else {
                    // Pre-staged at (ch & 3) == 2 of expert u-1 -> ZERO pipeline drain across expert boundary!
                    nAct  = nxtNActDn;
                    nGrps = nxtNGrpsDn;
                    for (uint32_t i = 0u; i < nAct; ++i) actT[i] = nxtActTDn[i];
                    WaitFlag<HardEvent::MTE1_M>(2);
                }
                {
                    for (uint32_t i = 0; i < nAct; ++i) {
                        uint32_t t = actT[i], slot = (bUniqSlot[u] >> (4u * t)) & 15u;
                        float mx = smF.GetValue(peakBase + (downPair - nAct + i) * 8u);
                        float wAcc = (u == nUniq) ? bShGate[t] : bTopW[t][slot];
                        bSwSc[t][slot] = wAcc * (mx / 127.0f);
                    }
                }
            } else if ((ch & 3u) == 2u && (u + 1u < N_TOT_EXP)) {
                // Expert u-1 ALREADY retired via PIPE_M->FIX->V->MTE1(7) at ch=4*u; safe to stage u+1 into alternate aSlot!
                uint32_t nxtU    = u + 1u;
                uint32_t nxtSlot = (nxtU & 1u) * 16384u;
                uint32_t nMask   = bUniqMask[nxtU];
                nxtNActDn = 0u;
                for (uint32_t t = 0; t < S; ++t) if (nMask & (1u << t)) nxtActTDn[nxtNActDn++] = t;
                nxtNGrpsDn = (nxtNActDn + 3u) >> 2u;
                SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
                LocalTensor<int8_t> qDn = workUb.Get<int8_t>()[16384];
                CopyL1ToUb_Fast(qDn, bLoL1[downPair * 512u], static_cast<uint16_t>(nxtNActDn * 16u));
                downPair += nxtNActDn;
                SetFlag<HardEvent::MTE1_MTE3>(2); WaitFlag<HardEvent::MTE1_MTE3>(2);
                for (uint32_t grp = 0; grp < nxtNGrpsDn; ++grp) {
                    uint32_t gBase = grp * 4u;
                    uint32_t gCnt  = (gBase + 4u <= nxtNActDn) ? 4u : (nxtNActDn - gBase);
                    for (uint32_t gt = 0; gt < gCnt; ++gt) {
                        for (uint32_t g = 0; g < 4u; ++g) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[nxtSlot + grp * 8192u + g * 2048u + (gt * 4u + g) * 32u].GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ void*>(qDn[(gBase + gt) * 512u + g * 128u].GetPhyAddr()),
                                              0, 4, 1, 0, 15);
#endif
                        }
                    }
                }
                SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
                for (uint32_t grp = 0; grp < nxtNGrpsDn; ++grp) {
                    LoadData(aL0[nxtSlot + grp * 8192u], aL1[nxtSlot + grp * 8192u], lpA16);
                }
                SetFlag<HardEvent::MTE1_M>(2);
            }

            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t s = 0; s < 2u; ++s) {
                uint32_t spanIdx = ch * 2u + s;
                uint32_t spPP    = spanIdx & 1u;
                uint32_t nt      = (ch & 3u) * 2u + s;
                uint8_t  sEvt    = static_cast<uint8_t>(2u + spPP);

                for (uint32_t grp = 0; grp < nGrps; ++grp) {
                    uint32_t gBase = grp * 4u;
                    uint32_t gCnt  = (gBase + 4u <= nAct) ? 4u : (nAct - gBase);
                    bool didFix = false;
                    if (hasPrev) { DRAIN_BGUD_DN_FIX(); didFix = true; }
                    if (grp == 0u) {
                        LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]);
                        SetFlag<HardEvent::MTE1_M>(0);
                        LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                        WaitFlag<HardEvent::V_MTE1>(sEvt);
                        CopyL1ToUb_Fast(smH[spPP * SM_STRIDE], bL1Half[(l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN) / 2u], 64u);

                        SetFlag<HardEvent::MTE1_V>(sEvt);
                        SetFlag<HardEvent::MTE1_M>(1);
                    }
                    uint32_t cpp = stepCnt & 1u; uint8_t pEvt = static_cast<uint8_t>(cpp);
                    WaitFlag<HardEvent::FIX_M>(pEvt);
                    if (grp == 0u) { WaitFlag<HardEvent::MTE1_M>(0); }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + cpp * C_ELEMS,
                             reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aSlotOff + grp * 8192u),
                             reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                             0, M, K_BURST, N_TILE, 0, false, false, true);
#endif
                    if (grp == 0u) { WaitFlag<HardEvent::MTE1_M>(1); }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + cpp * C_ELEMS,
                             reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aSlotOff + grp * 8192u + 4096u),
                             reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                             0, M, K_BURST, N_TILE, 0, false, false, false);
#endif
                    SetFlag<HardEvent::M_FIX>(pEvt);
                    if (didFix) { DRAIN_BGUD_DN_VEC(); }
                    prevU = u; prevGrpCnt = gCnt; prevNt = nt; prevSpPP = spPP;
                    for (uint32_t gt = 0; gt < gCnt; ++gt) prevActT[gt] = actT[gBase + gt];
                    prevFirstInSpan = (grp == 0u);
                    prevLastInSpan  = (grp + 1u == nGrps);
                    hasPrev = true;
                    ++stepCnt;
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        if (hasPrev) { DRAIN_BGUD_DN_FIX(); DRAIN_BGUD_DN_VEC(); }
#undef DRAIN_BGUD_DN_FIX
#undef DRAIN_BGUD_DN_VEC
#undef GUD_GU_ADDR
#undef GUD_DN_ADDR
        WaitFlag<HardEvent::FIX_M>(0);          WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);         WaitFlag<HardEvent::V_MTE1>(3);
        for (uint8_t _e = 0; _e < RING_N; ++_e) WaitFlag<HardEvent::MTE1_MTE2>(_e);
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(gSt[SCR_B_BLK], hF[0], ((S < 4u) ? S : 4u) * 2048u);
        if (S > 4u) DataCopy(gSt[SCR_B_BLK + 4u * 2048u], smF[2048], ((S < 7u) ? (S - 4u) : 3u) * 2048u);
        if (S >= 8u) DataCopy(gSt[SCR_B_BLK + 7u * 2048u], auxF[0], 2048u);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
        PipeBarrier<PIPE_ALL>();
        xray24[23] += GetSystemCycle() - tGudMid;
    }
