    // Native FlexAda AW4_B128 (fmt=9, 139,264 B/ch, unscaled 1.0*m_eff FP16) Batch S=1..4 GEMV.
    // RING_N=6 (6*139264 = 835,584 <= 860,160 B), SM_STRIDE=2048 (S+M ping-pong in smH[0..4095]).
    __aicore__ __attribute__((noinline)) void GemvFlexW4_B128_Batch_Sub4(
            uint32_t bank_id, uint32_t w_byte_off, uint32_t n_tiles, uint32_t k_spans,
            uint32_t xBase, uint32_t xStride, uint32_t yBase, uint32_t yStride,
            uint32_t S, bool reuse_a = false, uint32_t mode_out = 0u) {
        if (mode_out == 2u) { PipeBarrier<PIPE_ALL>(); }
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u;
        constexpr uint32_t PACK_CHUNK = 139264u;
        constexpr uint32_t RING_N     = 6u;
        constexpr uint32_t SM_STRIDE  = 2048u;
        constexpr uint32_t C_ELEMS = M * N_TILE, OUT_ELEMS = 4096u, MAX_KB = 8u;

        uint32_t total_spans  = n_tiles * k_spans;
        uint32_t total_chunks = total_spans >> 1u;
        GM_ADDR gWBase = banks[bank_id] + w_byte_off;
        LocalTensor<half> auxH = auxUb.Get<half>();
        LoadFbufOnce(sDiv512);

        uint32_t loaded_kb = 0xFFFFFFFFu;
        uint32_t preN = (total_chunks < (RING_N - 1u)) ? total_chunks : (RING_N - 1u);

#define LOAD_KB_AW4_BATCH(KB_IDX, DO_PREFETCH) do { \
    uint32_t _kb  = (KB_IDX); \
    uint32_t _sp0 = _kb * MAX_KB; \
    uint32_t _nsp = (k_spans - _sp0 < MAX_KB) ? (k_spans - _sp0) : MAX_KB; \
    uint32_t _kl  = _nsp * 512u; \
    if (DO_PREFETCH) { \
        for (uint32_t _p = 0; _p < preN; ++_p) { \
            CopyGmToL1_Fast(bL1[_p * PACK_CHUNK], gWBase + static_cast<uint64_t>(_p) * PACK_CHUNK, PACK_CHUNK); \
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(_p)); \
        } \
        for (uint32_t _p = preN; _p < RING_N; ++_p) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(_p)); \
    } \
    LocalTensor<half>   _qH = workUb.Get<half>()[8192]; \
    LocalTensor<int8_t> _qU = smUb.Get<int8_t>()[0]; \
    LocalTensor<int8_t> _pU = smUb.Get<int8_t>()[4096]; \
    if (_kb == 0u) { \
        Duplicate(_pU, static_cast<int8_t>(0), 8192); \
        SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2); \
        for (uint32_t _s = 0; _s < _nsp; ++_s) UploadPanel(aL1[_s * 8192u], _pU, 256u); \
        PipeBarrier<PIPE_MTE3>(); \
    } \
    for (uint32_t _t = 0; _t < S; ++_t) { \
        uint32_t _xOffT = xBase + _t * xStride; \
        DataCopy(workF[0], gSt[_xOffT + _sp0 * 512u], _kl); \
        if (_kb == 0u && k_spans > MAX_KB) { \
            DataCopy(workF[4096], gSt[_xOffT + MAX_KB * 512u], (k_spans - MAX_KB) * 512u); \
        } \
        SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0); \
        if (_kb == 0u) { \
            if (k_spans > MAX_KB) { \
                Abs(smF[0], workF[0], static_cast<int32_t>(_kl)); \
                Abs(workF[4096], workF[4096], static_cast<int32_t>((k_spans - MAX_KB) * 512u)); \
                PipeBarrier<PIPE_V>(); \
                ReduceMax(auxF[3008], smF[0], partialF[0], static_cast<int32_t>(_kl), false); \
                PipeBarrier<PIPE_V>(); \
                ReduceMax(auxF[3016], workF[4096], partialF[0], static_cast<int32_t>((k_spans - MAX_KB) * 512u), false); \
                PipeBarrier<PIPE_ALL>(); \
                float _mx = auxF.GetValue(3008); float _mx2 = auxF.GetValue(3016); \
                if (_mx2 > _mx) _mx = _mx2; \
                if (_mx < 1e-6f) _mx = 1e-6f; \
                bCachedXScales[_t] = _mx / 127.0f; \
            } else { \
                Abs(workF[4096], workF[0], static_cast<int32_t>(_kl)); \
                PipeBarrier<PIPE_V>(); \
                ReduceMax(auxF[3008], workF[4096], partialF[0], static_cast<int32_t>(_kl), false); \
                PipeBarrier<PIPE_ALL>(); \
                float _mx = auxF.GetValue(3008); \
                if (_mx < 1e-6f) _mx = 1e-6f; \
                bCachedXScales[_t] = _mx / 127.0f; \
            } \
        } \
        Muls(workF[0], workF[0], 1.0f / bCachedXScales[_t], static_cast<int32_t>(_kl)); \
        PipeBarrier<PIPE_V>(); \
        VfGrpSum128ToF16(reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr()), \
                         reinterpret_cast<__ubuf__ half*>(auxH[AW4_GSUM_AUXH_OFF + _t * 64u].GetPhyAddr()), _nsp * 4u); \
        Cast(_qH, workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(_kl)); \
        PipeBarrier<PIPE_V>(); \
        Cast(_qU, _qH, RoundMode::CAST_RINT, static_cast<int32_t>(_kl)); \
        SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2); \
        for (uint32_t _s = 0; _s < _nsp; ++_s) { \
            for (uint32_t _g = 0; _g < 4u; ++_g) { \
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[_s * 8192u + _g * 2048u + (_t * 4u + _g) * 32u].GetPhyAddr()), \
                                  reinterpret_cast<__ubuf__ void*>(_qU[_s * 512u + _g * 128u].GetPhyAddr()), \
                                  0, 4, 1, 0, 15); \
            } \
        } \
        SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2); \
        SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0); \
    } \
    PipeBarrier<PIPE_ALL>(); \
    SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2); \
    LoadData2DParams _lpA{}; _lpA.startIndex = 0; _lpA.repeatTimes = static_cast<uint8_t>(_nsp * 16u); \
    _lpA.srcStride = 1; _lpA.dstGap = 0; _lpA.ifTranspose = false; \
    LoadData(aL0, aL1, _lpA); \
    SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2); \
    loaded_kb = _kb; \
} while (0)

        SetFlag<HardEvent::FIX_M>(0);    SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);   SetFlag<HardEvent::V_MTE1>(3);
        SetFlag<HardEvent::MTE3_V>(0);   SetFlag<HardEvent::MTE3_V>(1);

        if (!reuse_a || k_spans > MAX_KB) {
            LOAD_KB_AW4_BATCH(0u, true);
        } else {
            loaded_kb = 0u;
            for (uint32_t p = 0; p < preN; ++p) {
                CopyGmToL1_Fast(bL1[p * PACK_CHUNK], gWBase + static_cast<uint64_t>(p) * PACK_CHUNK, PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
            }
            for (uint32_t p = preN; p < RING_N; ++p) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
        }

        const uint16_t mFix = static_cast<uint16_t>(4u * S);

#define DRAIN_AW4_BATCH(PREV_SPAN, LOAD_OPS) do { \
    uint32_t _spIdx = (PREV_SPAN); uint32_t _pp = _spIdx & 1u; \
    uint32_t _sp = _spIdx % k_spans; uint32_t _nt = _spIdx / k_spans; \
    uint32_t _spLoc = _sp % MAX_KB; \
    uint8_t _pe = static_cast<uint8_t>(_pp); uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * OUT_ELEMS], cL0[_pp * C_ELEMS], mFix); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); \
    WaitFlag<HardEvent::V_MTE1>(7); \
    { LOAD_OPS; } \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    __ubuf__ half* _pb = reinterpret_cast<__ubuf__ half*>(partialH[_pp * OUT_ELEMS].GetPhyAddr()); \
    __ubuf__ half* _sb = reinterpret_cast<__ubuf__ half*>(smH[_pp * SM_STRIDE].GetPhyAddr()); \
    __ubuf__ half* _gs = reinterpret_cast<__ubuf__ half*>(auxH[AW4_GSUM_AUXH_OFF + _spLoc * 4u].GetPhyAddr()); \
    VfDrainAW4_Rows(_pb, _sb, _gs, S); \
    PipeBarrier<PIPE_V>(); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    if (_sp == 0u) { \
        Cast(auxF[0], partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, static_cast<int32_t>(S * N_TILE)); \
    } else { \
        Cast(auxF[1024], partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, static_cast<int32_t>(S * N_TILE)); \
        PipeBarrier<PIPE_V>(); \
        Add(auxF[0], auxF[0], auxF[1024], static_cast<int32_t>(S * N_TILE)); \
    } \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    if (_sp == k_spans - 1u) { \
        if (mode_out == 2u) { \
            for (uint32_t _t = 0; _t < S; ++_t) { \
                ReduceMax(workF[_t * 8u], auxF[_t * N_TILE], workF[256u + _t * 256u], N_TILE, false); \
            } \
            PipeBarrier<PIPE_ALL>(); \
            for (uint32_t _t = 0; _t < S; ++_t) { \
                hF.SetValue(_t * 1024u + _nt, workF.GetValue(_t * 8u) * bCachedXScales[_t]); \
            } \
        } else { \
            uint8_t _ye = static_cast<uint8_t>(_nt & 1u); \
            WaitFlag<HardEvent::MTE3_V>(_ye); \
            for (uint32_t _t = 0; _t < S; ++_t) { \
                Muls(workF[_ye * 1024u + _t * N_TILE], auxF[_t * N_TILE], bCachedXScales[_t], N_TILE); \
            } \
            SetFlag<HardEvent::V_MTE3>(_ye); WaitFlag<HardEvent::V_MTE3>(_ye); \
            for (uint32_t _t = 0; _t < S; ++_t) { \
                DataCopy(gSt[yBase + _t * yStride + _nt * N_TILE], workF[_ye * 1024u + _t * N_TILE], N_TILE); \
            } \
            SetFlag<HardEvent::MTE3_V>(_ye); \
        } \
    } \
} while (0)

        for (uint32_t ch = 0; ch < total_chunks; ++ch) {
            uint32_t l1pp = ch % RING_N, l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < total_chunks) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * PACK_CHUNK], gWBase + static_cast<uint64_t>(ch + (RING_N - 1u)) * PACK_CHUNK, PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t s = 0; s < 2u; ++s) {
                uint32_t spanIdx = ch * 2u + s;
                if (spanIdx >= total_spans) break;
                uint32_t sp = spanIdx % k_spans;
                uint32_t need_kb = sp / MAX_KB;
                bool already_drained = false;
                if (need_kb != loaded_kb) {
                    if (spanIdx > 0u) { DRAIN_AW4_BATCH(spanIdx - 1u, (void)0); already_drained = true; }
                    WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1); SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1);
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE1>(2); WaitFlag<HardEvent::V_MTE1>(3); SetFlag<HardEvent::V_MTE1>(2); SetFlag<HardEvent::V_MTE1>(3);
                    WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1); SetFlag<HardEvent::MTE3_V>(0); SetFlag<HardEvent::MTE3_V>(1);
                    PipeBarrier<PIPE_ALL>();
                    LOAD_KB_AW4_BATCH(need_kb, false);
                    PipeBarrier<PIPE_ALL>();
                }
                uint32_t sp_loc = sp % MAX_KB;
                uint32_t pp = spanIdx & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (spanIdx > 0u && !already_drained) {
                    DRAIN_AW4_BATCH(spanIdx - 1u,
                        WaitFlag<HardEvent::V_MTE1>(sEvt);
                        CopyL1ToUb_AW4_SM(smH[pp * SM_STRIDE], bL1[l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN]);
                        SetFlag<HardEvent::MTE1_V>(sEvt);
                        LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]);
                        SetFlag<HardEvent::MTE1_M>(0);
                        LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                        SetFlag<HardEvent::MTE1_M>(1));
                } else {
                    WaitFlag<HardEvent::V_MTE1>(sEvt);
                    CopyL1ToUb_AW4_SM(smH[pp * SM_STRIDE], bL1[l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN]);
                    SetFlag<HardEvent::MTE1_V>(sEvt);
                    LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]);
                    SetFlag<HardEvent::MTE1_M>(0);
                    LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                    SetFlag<HardEvent::MTE1_M>(1);
                }
                WaitFlag<HardEvent::FIX_M>(pEvt);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (sp_loc * 2u + 0u) * (M * K_BURST)),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (sp_loc * 2u + 1u) * (M * K_BURST)),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        if (total_spans > 0u) { DRAIN_AW4_BATCH(total_spans - 1u, (void)0); }
#undef DRAIN_AW4_BATCH
#undef LOAD_KB_AW4_BATCH
        WaitFlag<HardEvent::FIX_M>(0);    WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);   WaitFlag<HardEvent::V_MTE1>(3);
        WaitFlag<HardEvent::MTE3_V>(0);   WaitFlag<HardEvent::MTE3_V>(1);
        for (uint8_t _e = 0; _e < RING_N; ++_e) WaitFlag<HardEvent::MTE1_MTE2>(_e);
        PipeBarrier<PIPE_ALL>();
        if (mode_out == 2u) {
            for (uint32_t t = 0; t < S; ++t) {
                for (uint32_t nt = n_tiles; nt < 1024u; ++nt) hF.SetValue(t * 1024u + nt, -1e30f);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gSt[yBase + t * 3072u + 2048u], hF[t * 1024u], 1024u);
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

    // Native FlexAda AW4_B128 (fmt=9, 139,264 B/ch) Fast Paired Batch S=5..8 GEMV (k_spans <= 8).
    // - L1: k_spans<=4 -> RING_N=6 (835,584 <= 860,160 B), leaves bLoL1 + bCachedXScales for RunBaCubeFp16_FastFromL1!
    //       k_spans==8 -> RING_N=5 (696,320 <= 794,624 B), x[4..7] staged at bL1[794624..860160).
    // - UB: partialH[0..8191] (spPP=0), smH[0..4095] (S+M ping-pong), smH[4096..12287] (spPP=1),
    //       auxH[5120..5631] (per-token G128 group sums, untouched across reuse_a!).
    // - Always paired (both !reuse_a and QSA Direct AO directAoFmt==9u pack aL0[0..k_spans*8192) paired!).
    __aicore__ __attribute__((noinline)) void GemvFlexW4_B128_Batch_Dual8_Fast(
            uint32_t bank_id, uint32_t w_byte_off, uint32_t n_tiles, uint32_t k_spans,
            uint32_t xBase, uint32_t xStride, uint32_t yBase, uint32_t yStride,
            uint32_t S, bool reuse_a = false, uint32_t replay = 0u) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u, PACK_CHUNK = 139264u;
        constexpr uint32_t SM_STRIDE = 2048u;
        constexpr uint32_t C_ELEMS = M * N_TILE, OUT_ELEMS = 4096u;
        const uint32_t S1 = S - 4u;
        const bool aAllInL0 = (k_spans <= 4u);
        const uint32_t RING_N = aAllInL0 ? 6u : 5u;
        const uint32_t total_spans  = n_tiles * k_spans;
        const uint32_t total_chunks = total_spans >> 1u;
        const uint32_t preN = (total_chunks < (RING_N - 1u)) ? total_chunks : (RING_N - 1u);
        GM_ADDR gWBase = banks[bank_id] + w_byte_off;
        LocalTensor<half> auxH = auxUb.Get<half>();
        LoadFbufOnce(sDiv512);

        SetFlag<HardEvent::FIX_M>(0);    SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);   SetFlag<HardEvent::V_MTE1>(3);
        SetFlag<HardEvent::MTE3_V>(0);   SetFlag<HardEvent::MTE3_V>(1);

        if (!reuse_a) {
            const uint32_t kl = k_spans * 512u;
            const uint32_t xBytes = kl * 4u;
            if (aAllInL0) {
                if (xStride == kl) {
                    CopyGmToL1_Fast(bLoL1[0], state_gm + static_cast<uint64_t>(xBase) * 4ULL, S * xBytes);
                } else {
                    for (uint32_t t = 0; t < S; ++t) {
                        CopyGmToL1_Fast(bLoL1[t * xBytes], state_gm + static_cast<uint64_t>(xBase + t * xStride) * 4ULL, xBytes);
                    }
                }
            } else {
                for (uint32_t t = 0; t < 4u; ++t) {
                    CopyGmToL1_Fast(bLoL1[t * xBytes], state_gm + static_cast<uint64_t>(xBase + t * xStride) * 4ULL, xBytes);
                }
                for (uint32_t t = 4u; t < S; ++t) {
                    CopyGmToL1_Fast(bL1[794624u + (t - 4u) * xBytes], state_gm + static_cast<uint64_t>(xBase + t * xStride) * 4ULL, xBytes);
                }
            }
            SetFlag<HardEvent::MTE2_MTE1>(7);
            for (uint32_t p = 0; p < preN; ++p) {
                CopyGmToL1_Fast(bL1[p * PACK_CHUNK], gWBase + static_cast<uint64_t>(p) * PACK_CHUNK, PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
            }
            for (uint32_t p = preN; p < RING_N; ++p) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));

            {
                LocalTensor<int8_t> pU = smUb.Get<int8_t>()[4096];
                Duplicate(pU, static_cast<int8_t>(0), 8192);
                Duplicate(auxH[AW4_GSUM_AUXH_OFF], static_cast<half>(0.0f), 512);
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
                for (uint32_t s = 0; s < k_spans; ++s) {
                    UploadPanel(aL1[s * 8192u], pU, 256u);
                }
                PipeBarrier<PIPE_MTE3>();
            }
            WaitFlag<HardEvent::MTE2_MTE1>(7);

            // Pass 1: Pipelined 1-VF MaxAbs across ALL S tokens
            uint16_t xBlk32 = static_cast<uint16_t>(xBytes >> 5u);
            if (aAllInL0) {
                for (uint32_t grp = 0; grp < 2u; ++grp) {
                    uint32_t t0 = grp * 4u, cnt = (grp == 0u) ? 4u : S1;
                    CopyL1ToUb_Fast(workF[0], bLoL1[t0 * xBytes], static_cast<uint16_t>(cnt * xBlk32));
                    SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
                    for (uint32_t j = 0; j < cnt; ++j) {
                        __ubuf__ float* _xp = reinterpret_cast<__ubuf__ float*>(workF[j * kl].GetPhyAddr());
                        __ubuf__ float* _op = reinterpret_cast<__ubuf__ float*>(auxF[3008u + (t0 + j) * 8u].GetPhyAddr());
                        if (k_spans == 4u) {
                            __VEC_SCOPE__ {
                                uint32_t c64 = 64u, c1 = 1u;
                                Reg::MaskReg m64 = Reg::UpdateMask<float>(c64);
                                Reg::MaskReg m1  = Reg::UpdateMask<float>(c1);
                                Reg::RegTensor<float> x0, x1, x2, x3, a0, a1, mx, pk;
                                Reg::LoadAlign(x0, _xp);        Reg::Abs(mx, x0, m64);
                                Reg::LoadAlign(x1, _xp + 64u);  Reg::Abs(a1, x1, m64); Reg::Max(mx, mx, a1, m64);
                                Reg::LoadAlign(x2, _xp + 128u); Reg::Abs(a0, x2, m64); Reg::Max(mx, mx, a0, m64);
                                Reg::LoadAlign(x3, _xp + 192u); Reg::Abs(a1, x3, m64); Reg::Max(mx, mx, a1, m64);
                                #pragma nounroll
                                for (uint16_t k = 1; k < 8; ++k) {
                                    uint32_t ko = static_cast<uint32_t>(k) * 256u;
                                    Reg::LoadAlign(x0, _xp + ko);        Reg::Abs(a0, x0, m64); Reg::Max(mx, mx, a0, m64);
                                    Reg::LoadAlign(x1, _xp + ko + 64u);  Reg::Abs(a1, x1, m64); Reg::Max(mx, mx, a1, m64);
                                    Reg::LoadAlign(x2, _xp + ko + 128u); Reg::Abs(a0, x2, m64); Reg::Max(mx, mx, a0, m64);
                                    Reg::LoadAlign(x3, _xp + ko + 192u); Reg::Abs(a1, x3, m64); Reg::Max(mx, mx, a1, m64);
                                }
                                Reg::Reduce<Reg::ReduceType::MAX>(pk, mx, m64);
                                Reg::StoreAlign(_op, pk, m1);
                            }
                        } else {
                            Abs(smF[0], workF[j * kl], static_cast<int32_t>(kl));
                            PipeBarrier<PIPE_V>();
                            ReduceMax(auxF[3008u + (t0 + j) * 8u], smF[0], partialF[0], static_cast<int32_t>(kl), false);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                    SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
                }
            } else {
                SetFlag<HardEvent::V_MTE1>(0); SetFlag<HardEvent::V_MTE1>(1);
                WaitFlag<HardEvent::V_MTE1>(0);
                CopyL1ToUb_Fast(workF[0], bLoL1[0], xBlk32);
                SetFlag<HardEvent::MTE1_V>(0);
                for (uint32_t t = 0; t < S; ++t) {
                    uint8_t cur = static_cast<uint8_t>(t & 1u);
                    uint8_t nxt = static_cast<uint8_t>(cur ^ 1u);
                    if (t + 1u < S) {
                        WaitFlag<HardEvent::V_MTE1>(nxt);
                        if (t + 1u < 4u) CopyL1ToUb_Fast(workF[nxt * 4096u], bLoL1[(t + 1u) * xBytes], xBlk32);
                        else             CopyL1ToUb_Fast(workF[nxt * 4096u], bL1[794624u + (t + 1u - 4u) * xBytes], xBlk32);
                        SetFlag<HardEvent::MTE1_V>(nxt);
                    }
                    WaitFlag<HardEvent::MTE1_V>(cur);
                    __ubuf__ float* _xp = reinterpret_cast<__ubuf__ float*>(workF[cur * 4096u].GetPhyAddr());
                    __ubuf__ float* _op = reinterpret_cast<__ubuf__ float*>(auxF[3008u + t * 8u].GetPhyAddr());
                    if (k_spans == 8u) {
                        __VEC_SCOPE__ {
                            uint32_t c64 = 64u, c1 = 1u;
                            Reg::MaskReg m64 = Reg::UpdateMask<float>(c64);
                            Reg::MaskReg m1  = Reg::UpdateMask<float>(c1);
                            Reg::RegTensor<float> x0, x1, x2, x3, a0, a1, mx, pk;
                            Reg::LoadAlign(x0, _xp);        Reg::Abs(mx, x0, m64);
                            Reg::LoadAlign(x1, _xp + 64u);  Reg::Abs(a1, x1, m64); Reg::Max(mx, mx, a1, m64);
                            Reg::LoadAlign(x2, _xp + 128u); Reg::Abs(a0, x2, m64); Reg::Max(mx, mx, a0, m64);
                            Reg::LoadAlign(x3, _xp + 192u); Reg::Abs(a1, x3, m64); Reg::Max(mx, mx, a1, m64);
                            #pragma nounroll
                            for (uint16_t k = 1; k < 16; ++k) {
                                uint32_t ko = static_cast<uint32_t>(k) * 256u;
                                Reg::LoadAlign(x0, _xp + ko);        Reg::Abs(a0, x0, m64); Reg::Max(mx, mx, a0, m64);
                                Reg::LoadAlign(x1, _xp + ko + 64u);  Reg::Abs(a1, x1, m64); Reg::Max(mx, mx, a1, m64);
                                Reg::LoadAlign(x2, _xp + ko + 128u); Reg::Abs(a0, x2, m64); Reg::Max(mx, mx, a0, m64);
                                Reg::LoadAlign(x3, _xp + ko + 192u); Reg::Abs(a1, x3, m64); Reg::Max(mx, mx, a1, m64);
                            }
                            Reg::Reduce<Reg::ReduceType::MAX>(pk, mx, m64);
                            Reg::StoreAlign(_op, pk, m1);
                        }
                    } else {
                        Abs(smF[0], workF[cur * 4096u], static_cast<int32_t>(kl));
                        PipeBarrier<PIPE_V>();
                        ReduceMax(auxF[3008u + t * 8u], smF[0], partialF[0], static_cast<int32_t>(kl), false);
                        PipeBarrier<PIPE_V>();
                    }
                    SetFlag<HardEvent::V_MTE1>(cur);
                }
                WaitFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(1);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t t = 0; t < S; ++t) {
                float mx = auxF.GetValue(3008u + t * 8u);
                if (mx < 1e-6f) mx = 1e-6f;
                bCachedXScales[t] = mx / 127.0f;
            }
            for (uint32_t t = S; t < 8u; ++t) bCachedXScales[t] = 0.0f;

            // Pass 2: 3-Pipe Overlapped Ping-Pong Quant + GroupSum + Paired Scatter
            LocalTensor<half>   qH   = hUb.Get<half>()[0];
            LocalTensor<int8_t> smS8 = smUb.Get<int8_t>();
            SetFlag<HardEvent::V_MTE1>(0); SetFlag<HardEvent::V_MTE1>(1);
            SetFlag<HardEvent::MTE3_V>(2); SetFlag<HardEvent::MTE3_V>(3);
            WaitFlag<HardEvent::V_MTE1>(0);
            CopyL1ToUb_Fast(workF[0], bLoL1[0], xBlk32);
            SetFlag<HardEvent::MTE1_V>(0);
            for (uint32_t t = 0; t < S; ++t) {
                uint8_t cur = static_cast<uint8_t>(t & 1u);
                uint8_t nxt = static_cast<uint8_t>(cur ^ 1u);
                uint8_t mEvt = static_cast<uint8_t>(2u + cur);
                if (t + 1u < S) {
                    WaitFlag<HardEvent::V_MTE1>(nxt);
                    if (t + 1u < 4u || aAllInL0) CopyL1ToUb_Fast(workF[nxt * 4096u], bLoL1[(t + 1u) * xBytes], xBlk32);
                    else                         CopyL1ToUb_Fast(workF[nxt * 4096u], bL1[794624u + (t + 1u - 4u) * xBytes], xBlk32);
                    SetFlag<HardEvent::MTE1_V>(nxt);
                }
                WaitFlag<HardEvent::MTE1_V>(cur);
                Muls(workF[cur * 4096u], workF[cur * 4096u], 1.0f / bCachedXScales[t], static_cast<int32_t>(kl));
                PipeBarrier<PIPE_V>();
                VfGrpSum128ToF16(reinterpret_cast<__ubuf__ float*>(workF[cur * 4096u].GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ half*>(auxH[AW4_GSUM_AUXH_OFF + t * 64u].GetPhyAddr()),
                                 k_spans * 4u);
                Cast(qH[0], workF[cur * 4096u], RoundMode::CAST_RINT, static_cast<int32_t>(kl));
                SetFlag<HardEvent::V_MTE1>(cur);
                WaitFlag<HardEvent::MTE3_V>(mEvt);
                PipeBarrier<PIPE_V>();
                Cast(smS8[cur * 4096u], qH[0], RoundMode::CAST_RINT, static_cast<int32_t>(kl));
                SetFlag<HardEvent::V_MTE3>(mEvt); WaitFlag<HardEvent::V_MTE3>(mEvt);
                for (uint32_t s = 0; s < k_spans; ++s) {
                    for (uint32_t g = 0; g < 4u; ++g) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                        uint32_t dst = s * 8192u + (g >> 1u) * 4096u + (g & 1u) * 2080u + t * 64u;
                        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[dst].GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ void*>(smS8[cur * 4096u + s * 512u + g * 128u].GetPhyAddr()),
                                          0, 4, 1, 0, 15);
#endif
                    }
                }
                SetFlag<HardEvent::MTE3_V>(mEvt);
            }
            WaitFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(1);
            WaitFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(3);
            PipeBarrier<PIPE_ALL>();
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            LoadData2DParams lpA{};
            lpA.repeatTimes = static_cast<uint8_t>(k_spans * 16u);
            lpA.srcStride = 1;
            LoadData(aL0[0], aL1[0], lpA);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
        } else {
            for (uint32_t p = 0; p < preN; ++p) {
                CopyGmToL1_Fast(bL1[p * PACK_CHUNK], gWBase + static_cast<uint64_t>(p) * PACK_CHUNK, PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
            }
            for (uint32_t p = preN; p < RING_N; ++p) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
        }

        for (uint32_t t = 0; t < 8u; ++t) {
            Duplicate(hF[t * 64u], bCachedXScales[t], 64);
        }
        PipeBarrier<PIPE_V>();

        if (total_spans > 0u) {
            WaitFlag<HardEvent::MTE2_MTE1>(0);
            LoadL1ToL0B_32K(bL0[0], bL1[0]);
            SetFlag<HardEvent::MTE1_M>(0);
        }
        for (uint32_t ch = 0; ch < total_chunks; ++ch) {
            uint32_t l1pp = ch % RING_N, l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < total_chunks) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * PACK_CHUNK], gWBase + static_cast<uint64_t>(ch + (RING_N - 1u)) * PACK_CHUNK, PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            for (uint32_t s = 0; s < 2u; ++s) {
                uint32_t spanIdx = ch * 2u + s;
                if (spanIdx >= total_spans) break;
                uint32_t sp   = spanIdx % k_spans;
                uint32_t spPP = spanIdx & 1u;
                uint8_t  sEvt = static_cast<uint8_t>(2u + spPP);
                bool hasNext  = (spanIdx + 1u < total_spans);
                uint32_t nextCh = (spanIdx + 1u) >> 1u;
                uint32_t nextS  = (spanIdx + 1u) & 1u;
                uint32_t l1next = nextCh % RING_N;

                // UB: partialH[0..8191] (16 KiB), smH[0..4095] (8 KiB S+M ping-pong),
                // smH[4096..12287] (16 KiB second partial). Zero overlap!
                auto part = spPP ? smH[4096u] : partialH[0];
                const event_t ev = spPP ? EVENT_ID1 : EVENT_ID0;
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_AW4_SM(smH[spPP * SM_STRIDE], bL1[l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN]);
                set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID3);
                if (s == 1u) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));

                WaitFlag<HardEvent::FIX_M>(0);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()),
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + sp * 8192u),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
#endif
                SetFlag<HardEvent::M_FIX>(0);
                WaitFlag<HardEvent::FIX_M>(1);
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + sp * 8192u + 4096u),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
#endif
                SetFlag<HardEvent::M_FIX>(1);

                wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID3);
                wait_flag(PIPE_V, PIPE_FIX, ev);
                WaitFlag<HardEvent::M_FIX>(0);
                FixL0cToUb_Direct(part, cL0[0], 16u);
                SetFlag<HardEvent::FIX_M>(0);
                set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                if (hasNext) {
                    if (nextS == 0u) WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1next));
                    LoadL1ToL0B_32K(bL0[0], bL1[l1next * PACK_CHUNK + nextS * 2u * B_BYTES]);
                    SetFlag<HardEvent::MTE1_M>(0);
                }
                WaitFlag<HardEvent::M_FIX>(1);
                FixL0cToUb_Direct(part[OUT_ELEMS], cL0[C_ELEMS], 16u);
                SetFlag<HardEvent::FIX_M>(1);
                set_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1);
                SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);

                auto pb  = reinterpret_cast<__ubuf__ half*>(part.GetPhyAddr());
                auto sb  = reinterpret_cast<__ubuf__ half*>(smH[spPP * SM_STRIDE].GetPhyAddr());
                auto gs  = reinterpret_cast<__ubuf__ half*>(auxH[AW4_GSUM_AUXH_OFF + sp * 4u].GetPhyAddr());
                auto ax  = reinterpret_cast<__ubuf__ float*>(auxF.GetPhyAddr());
                const uint32_t nt = spanIdx / k_spans;
                if (sp == 0u) {
                    VfPairedAW4Logits<0u>(pb, sb, gs, ax);
                } else {
                    VfPairedAW4Logits<1u>(pb, sb, gs, ax);
                }
                if (sp + 1u == k_spans) {
                    WaitFlag<HardEvent::MTE3_V>(0);
                    PipeBarrier<PIPE_V>();
                    VfScaleInterleave8(ax,
                                       reinterpret_cast<__ubuf__ float*>(hF.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()));
                    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                    StoreDualRows(workF[0], 0u, S, nt, yBase, yStride, replay);
                    SetFlag<HardEvent::MTE3_V>(0);
                }
                SetFlag<HardEvent::V_MTE1>(sEvt);
                set_flag(PIPE_V, PIPE_FIX, ev);
            }
        }

        WaitFlag<HardEvent::FIX_M>(0);    WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);   WaitFlag<HardEvent::V_MTE1>(3);
        WaitFlag<HardEvent::MTE3_V>(0);   WaitFlag<HardEvent::MTE3_V>(1);
        for (uint8_t _e = 0; _e < RING_N; ++_e) WaitFlag<HardEvent::MTE1_MTE2>(_e);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
    }

    __aicore__ inline void GemvFlexW4_B128_Batch(
            uint32_t bank_id, uint32_t w_byte_off, uint32_t n_tiles, uint32_t k_spans,
            uint32_t xBase, uint32_t xStride, uint32_t yBase, uint32_t yStride,
            uint32_t S, bool reuse_a = false, uint32_t mode_out = 0u) {
        if (S > 4u && k_spans <= 8u && mode_out == 0u) {
            GemvFlexW4_B128_Batch_Dual8_Fast(bank_id, w_byte_off, n_tiles, k_spans, xBase, xStride, yBase, yStride, S, reuse_a, 0u);
        } else {
            GemvFlexW4_B128_Batch_Sub4(bank_id, w_byte_off, n_tiles, k_spans, xBase, xStride, yBase, yStride, S, reuse_a, mode_out);
        }
    }
