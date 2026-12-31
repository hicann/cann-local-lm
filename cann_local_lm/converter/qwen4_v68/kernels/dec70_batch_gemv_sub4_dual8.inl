    __aicore__ __attribute__((noinline)) void GemvSymW4_B128_Batch_Sub4(
            uint32_t bank_id, uint32_t w_byte_off, uint32_t n_tiles, uint32_t k_spans,
            uint32_t xBase, uint32_t xStride, uint32_t yBase, uint32_t yStride,
            uint32_t S, bool reuse_a = false, uint32_t mode_out = 0u) {
        if (mode_out == 2u) { PipeBarrier<PIPE_ALL>(); }
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u;
        constexpr uint32_t PACK_CHUNK = 135168u;
        constexpr uint32_t RING_N     = 6u;
        constexpr uint32_t SM_STRIDE  = 1024u;
        constexpr uint32_t C_ELEMS = M * N_TILE, OUT_ELEMS = 4096u, MAX_KB = 8u;

        uint32_t total_spans  = n_tiles * k_spans;
        uint32_t total_chunks = total_spans >> 1u;
        GM_ADDR gWBase = banks[bank_id] + w_byte_off;
        LoadFbufOnce(sDiv512);

        uint32_t loaded_kb = 0xFFFFFFFFu;
        uint32_t preN = (total_chunks < (RING_N - 1u)) ? total_chunks : (RING_N - 1u);

#define LOAD_KB_W4B_BATCH(KB_IDX, DO_PREFETCH) do { \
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
         \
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
            LOAD_KB_W4B_BATCH(0u, true);
        } else {
            loaded_kb = 0u;
            for (uint32_t p = 0; p < preN; ++p) {
                CopyGmToL1_Fast(bL1[p * PACK_CHUNK], gWBase + static_cast<uint64_t>(p) * PACK_CHUNK, PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
            }
            for (uint32_t p = preN; p < RING_N; ++p) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
        }

        const uint16_t mFix = static_cast<uint16_t>(4u * S);

#define DRAIN_W4B_BATCH(PREV_SPAN, LOAD_OPS) do { \
    uint32_t _spIdx = (PREV_SPAN); uint32_t _pp = _spIdx & 1u; \
    uint32_t _sp = _spIdx % k_spans; uint32_t _nt = _spIdx / k_spans; \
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
    { \
        uint32_t _nTok = S; \
        VfDrainRows(_pb, _sb, _nTok); \
    } \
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
                    if (spanIdx > 0u) { DRAIN_W4B_BATCH(spanIdx - 1u, (void)0); already_drained = true; }
                    WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1); SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1);
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE1>(2); WaitFlag<HardEvent::V_MTE1>(3); SetFlag<HardEvent::V_MTE1>(2); SetFlag<HardEvent::V_MTE1>(3);
                    WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1); SetFlag<HardEvent::MTE3_V>(0); SetFlag<HardEvent::MTE3_V>(1);
                    PipeBarrier<PIPE_ALL>();
                    LOAD_KB_W4B_BATCH(need_kb, false);
                    PipeBarrier<PIPE_ALL>();
                }
                uint32_t sp_loc = sp % MAX_KB;
                uint32_t pp = spanIdx & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (spanIdx > 0u && !already_drained) {
                    DRAIN_W4B_BATCH(spanIdx - 1u,
                        WaitFlag<HardEvent::V_MTE1>(sEvt);
                        CopyL1ToUb_Fast(smH[pp * SM_STRIDE], bL1Half[(l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN) / 2u], 64u);

                        SetFlag<HardEvent::MTE1_V>(sEvt);
                        LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]);
                        SetFlag<HardEvent::MTE1_M>(0);
                        LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                        SetFlag<HardEvent::MTE1_M>(1));
                } else {
                    WaitFlag<HardEvent::V_MTE1>(sEvt);
                    CopyL1ToUb_Fast(smH[pp * SM_STRIDE], bL1Half[(l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN) / 2u], 64u);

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
        if (total_spans > 0u) { DRAIN_W4B_BATCH(total_spans - 1u, (void)0); }
#undef DRAIN_W4B_BATCH
#undef LOAD_KB_W4B_BATCH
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

    //   1x DRAM load into bL1 (RING_N=5) + 1x L1->L0B load + 1x smH load per span!
    //   Runs sub0 (tokens 0..3 -> cL0[0]) & sub1 (tokens 4..S-1 -> cL0[1]) reusing bL0[0/1] & smH!
    //   For k_spans <= 4 (qkvz/q/k/v), BOTH sub0 & sub1 stay resident in aL0[0] & aL0[32768] (ZERO L1->L0A reload)!
    //   For k_spans == 8 (ao), sub0 stays in aL1 & sub1 stays in bL1[675840] (ZERO GM re-read, ZERO mid-loop BAR.ALL)!
    __aicore__ __attribute__((noinline)) void GemvSymW4_B128_Batch_Dual8(
            uint32_t bank_id, uint32_t w_byte_off, uint32_t n_tiles, uint32_t k_spans,
            uint32_t xBase, uint32_t xStride, uint32_t yBase, uint32_t yStride,
            uint32_t S, bool reuse_a = false, uint32_t mode_out = 0u) {
        if (mode_out == 2u) { PipeBarrier<PIPE_ALL>(); }
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u, RING_N = 5u;
        constexpr uint32_t PACK_CHUNK = 135168u;
        constexpr uint32_t A_SUB1_L1  = 675840u; // 5*139264=696320; +65536=761856 <= 860160!
        constexpr uint32_t SM_STRIDE  = 1024u;
        constexpr uint32_t C_ELEMS = M * N_TILE, OUT_ELEMS = 4096u, MAX_KB = 8u;

        const uint32_t S0 = 4u;
        const uint32_t S1 = S - 4u;
        const bool aAllInL0 = (k_spans <= 4u);
        uint32_t total_spans  = n_tiles * k_spans;
        uint32_t total_chunks = total_spans >> 1u;
        GM_ADDR gWBase = banks[bank_id] + w_byte_off;
        LoadFbufOnce(sDiv512);

        uint32_t loaded_kb = 0xFFFFFFFFu;
        uint32_t preN = (total_chunks < (RING_N - 1u)) ? total_chunks : (RING_N - 1u);
        LoadData2DParams lpA16{}; lpA16.startIndex = 0; lpA16.repeatTimes = 16u; lpA16.srcStride = 1; lpA16.dstGap = 0; lpA16.ifTranspose = false;

#define LOAD_KB_W4B_DUAL8(KB_IDX, DO_PREFETCH) do { \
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
        for (uint32_t _s = 0; _s < _nsp; ++_s) { \
            UploadPanel(aL1[_s * 8192u], _pU, 256u); \
            UploadPanel(bL1[A_SUB1_L1 + _s * 8192u], _pU, 256u); \
        } \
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
         \
        Cast(_qH, workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(_kl)); \
        PipeBarrier<PIPE_V>(); \
        Cast(_qU, _qH, RoundMode::CAST_RINT, static_cast<int32_t>(_kl)); \
        SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2); \
        uint32_t _locT = _t & 3u; \
        if (_t < 4u) { \
            for (uint32_t _s = 0; _s < _nsp; ++_s) { \
                for (uint32_t _g = 0; _g < 4u; ++_g) { \
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[_s * 8192u + _g * 2048u + (_locT * 4u + _g) * 32u].GetPhyAddr()), \
                                      reinterpret_cast<__ubuf__ void*>(_qU[_s * 512u + _g * 128u].GetPhyAddr()), \
                                      0, 4, 1, 0, 15); \
                } \
            } \
        } else { \
            for (uint32_t _s = 0; _s < _nsp; ++_s) { \
                for (uint32_t _g = 0; _g < 4u; ++_g) { \
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[A_SUB1_L1 + _s * 8192u + _g * 2048u + (_locT * 4u + _g) * 32u].GetPhyAddr()), \
                                      reinterpret_cast<__ubuf__ void*>(_qU[_s * 512u + _g * 128u].GetPhyAddr()), \
                                      0, 4, 1, 0, 15); \
                } \
            } \
        } \
        SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2); \
        SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0); \
    } \
    SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2); \
    if (aAllInL0) { \
        LoadData2DParams _lpA{}; _lpA.startIndex = 0; _lpA.repeatTimes = static_cast<uint8_t>(_nsp * 16u); \
        _lpA.srcStride = 1; _lpA.dstGap = 0; _lpA.ifTranspose = false; \
        LoadData(aL0[0],      aL1[0],          _lpA); \
        LoadData(aL0[32768u], bL1[A_SUB1_L1],  _lpA); \
        SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2); \
    } \
    loaded_kb = _kb; \
} while (0)

        SetFlag<HardEvent::FIX_M>(0);    SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);   SetFlag<HardEvent::V_MTE1>(3);
        SetFlag<HardEvent::MTE3_V>(0);   SetFlag<HardEvent::MTE3_V>(1);

        if (!reuse_a || !aAllInL0) {
            LOAD_KB_W4B_DUAL8(0u, true);
        } else {
            loaded_kb = 0u;
            for (uint32_t p = 0; p < preN; ++p) {
                CopyGmToL1_Fast(bL1[p * PACK_CHUNK], gWBase + static_cast<uint64_t>(p) * PACK_CHUNK, PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
            }
            for (uint32_t p = preN; p < RING_N; ++p) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
        }

        const uint16_t mFix0 = 16u;
        const uint16_t mFix1 = static_cast<uint16_t>(4u * S1);

#define DRAIN_W4B_DUAL8_SUB0(CUR_SPAN) do { \
    uint32_t _spIdx = (CUR_SPAN); uint32_t _spPP = _spIdx & 1u; \
    uint32_t _sp = _spIdx % k_spans; uint32_t _nt = _spIdx / k_spans; \
    uint8_t _se = static_cast<uint8_t>(2u + _spPP); \
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0); \
    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); \
    FixL0cToUb_Direct(partialH[0], cL0[0], mFix0); \
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0); \
    set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); \
    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0); \
    SetFlag<HardEvent::V_MTE1>(7); \
    WaitFlag<HardEvent::V_MTE1>(7); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    __ubuf__ half* _pb = reinterpret_cast<__ubuf__ half*>(partialH[0].GetPhyAddr()); \
    __ubuf__ half* _sb = reinterpret_cast<__ubuf__ half*>(smH[_spPP * SM_STRIDE].GetPhyAddr()); \
    { \
        VfDrainFirst(_pb, _sb); \
    } \
    PipeBarrier<PIPE_V>(); \
    if (_sp == 0u) { \
        Cast(auxF[0], partialH[0], RoundMode::CAST_NONE, static_cast<int32_t>(S0 * N_TILE)); \
    } else { \
        Cast(workF[4096], partialH[0], RoundMode::CAST_NONE, static_cast<int32_t>(S0 * N_TILE)); \
        PipeBarrier<PIPE_V>(); \
        Add(auxF[0], auxF[0], workF[4096], static_cast<int32_t>(S0 * N_TILE)); \
    } \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); \
    if (_sp == k_spans - 1u) { \
        if (mode_out == 2u) { \
            for (uint32_t _t = 0; _t < S0; ++_t) { \
                ReduceMax(workF[_t * 8u], auxF[_t * N_TILE], workF[256u + _t * 256u], N_TILE, false); \
            } \
            PipeBarrier<PIPE_ALL>(); \
            for (uint32_t _t = 0; _t < S0; ++_t) { \
                hF.SetValue(_t * 1024u + _nt, workF.GetValue(_t * 8u) * bCachedXScales[_t]); \
            } \
        } else { \
            WaitFlag<HardEvent::MTE3_V>(0); \
            for (uint32_t _t = 0; _t < S0; ++_t) { \
                Muls(workF[_t * N_TILE], auxF[_t * N_TILE], bCachedXScales[_t], N_TILE); \
            } \
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0); \
            for (uint32_t _t = 0; _t < S0; ++_t) { \
                DataCopy(gSt[yBase + _t * yStride + _nt * N_TILE], workF[_t * N_TILE], N_TILE); \
            } \
            SetFlag<HardEvent::MTE3_V>(0); \
        } \
    } \
} while (0)

#define DRAIN_W4B_DUAL8_SUB1(PREV_SPAN, LOAD_OPS) do { \
    uint32_t _spIdx = (PREV_SPAN); uint32_t _spPP = _spIdx & 1u; \
    uint32_t _sp = _spIdx % k_spans; uint32_t _nt = _spIdx / k_spans; \
    uint8_t _se = static_cast<uint8_t>(2u + _spPP); \
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1); \
    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1); \
    FixL0cToUb_Direct(partialH[OUT_ELEMS], cL0[C_ELEMS], mFix1); \
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1); \
    set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); \
    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1); \
    SetFlag<HardEvent::V_MTE1>(7); \
    WaitFlag<HardEvent::V_MTE1>(7); \
    { LOAD_OPS; } \
    __ubuf__ half* _pb = reinterpret_cast<__ubuf__ half*>(partialH[OUT_ELEMS].GetPhyAddr()); \
    __ubuf__ half* _sb = reinterpret_cast<__ubuf__ half*>(smH[_spPP * SM_STRIDE].GetPhyAddr()); \
    { \
        uint32_t _nTok1 = S1; \
        VfDrainLast(_pb, _sb, _nTok1); \
    } \
    PipeBarrier<PIPE_V>(); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    if (_sp == 0u) { \
        Cast(auxF[1024], partialH[OUT_ELEMS], RoundMode::CAST_NONE, static_cast<int32_t>(S1 * N_TILE)); \
    } else { \
        Cast(workF[4096], partialH[OUT_ELEMS], RoundMode::CAST_NONE, static_cast<int32_t>(S1 * N_TILE)); \
        PipeBarrier<PIPE_V>(); \
        Add(auxF[1024], auxF[1024], workF[4096], static_cast<int32_t>(S1 * N_TILE)); \
    } \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID1); \
    if (_sp == k_spans - 1u) { \
        if (mode_out == 2u) { \
            for (uint32_t _t = 0; _t < S1; ++_t) { \
                ReduceMax(workF[2048u + _t * 8u], auxF[1024u + _t * N_TILE], workF[2304u + _t * 256u], N_TILE, false); \
            } \
            PipeBarrier<PIPE_ALL>(); \
            for (uint32_t _t = 0; _t < S1; ++_t) { \
                hF.SetValue((4u + _t) * 1024u + _nt, workF.GetValue(2048u + _t * 8u) * bCachedXScales[4u + _t]); \
            } \
        } else { \
            WaitFlag<HardEvent::MTE3_V>(1); \
            for (uint32_t _t = 0; _t < S1; ++_t) { \
                Muls(workF[2048u + _t * N_TILE], auxF[1024u + _t * N_TILE], bCachedXScales[4u + _t], N_TILE); \
            } \
            SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1); \
            for (uint32_t _t = 0; _t < S1; ++_t) { \
                DataCopy(gSt[yBase + (4u + _t) * yStride + _nt * N_TILE], workF[2048u + _t * N_TILE], N_TILE); \
            } \
            SetFlag<HardEvent::MTE3_V>(1); \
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
                    if (spanIdx > 0u) { DRAIN_W4B_DUAL8_SUB1(spanIdx - 1u, (void)0); already_drained = true; }
                    WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1); SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1);
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE1>(2); WaitFlag<HardEvent::V_MTE1>(3); SetFlag<HardEvent::V_MTE1>(2); SetFlag<HardEvent::V_MTE1>(3);
                    WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1); SetFlag<HardEvent::MTE3_V>(0); SetFlag<HardEvent::MTE3_V>(1);
                    PipeBarrier<PIPE_ALL>();
                    LOAD_KB_W4B_DUAL8(need_kb, false);
                    PipeBarrier<PIPE_ALL>();
                }
                uint32_t sp_loc = sp % MAX_KB;
                uint32_t spPP = spanIdx & 1u;
                uint8_t  sEvt = static_cast<uint8_t>(2u + spPP);
#define DUAL8_LOAD_SPAN_OPS() do { \
                    WaitFlag<HardEvent::V_MTE1>(sEvt); \
                    CopyL1ToUb_Fast(smH[spPP * SM_STRIDE], bL1Half[(l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN) / 2u], 64u); \
                     \
                    SetFlag<HardEvent::MTE1_V>(sEvt); \
                    if (!aAllInL0) { \
                        LoadData(aL0[0],     aL1[sp_loc * 8192u],              lpA16); \
                        LoadData(aL0[8192u], bL1[A_SUB1_L1 + sp_loc * 8192u],  lpA16); \
                    } \
                    LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]); \
                    SetFlag<HardEvent::MTE1_M>(0); \
                    LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]); \
                    SetFlag<HardEvent::MTE1_M>(1); \
                } while (0)
                if (spanIdx > 0u && !already_drained) {
                    DRAIN_W4B_DUAL8_SUB1(spanIdx - 1u, DUAL8_LOAD_SPAN_OPS());
                } else {
                    DUAL8_LOAD_SPAN_OPS();
                }
#undef DUAL8_LOAD_SPAN_OPS
                uint64_t a0Base = aAllInL0 ? (static_cast<uint64_t>(sp_loc) * 8192ULL) : 0ULL;
                uint64_t a1Base = aAllInL0 ? (32768ULL + static_cast<uint64_t>(sp_loc) * 8192ULL) : 8192ULL;
                WaitFlag<HardEvent::FIX_M>(0);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()),
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + a0Base),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()),
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + a0Base + 4096ULL),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(0);
                WaitFlag<HardEvent::FIX_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + a1Base),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + a1Base + 4096ULL),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(1);
                DRAIN_W4B_DUAL8_SUB0(spanIdx);
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        if (total_spans > 0u) { DRAIN_W4B_DUAL8_SUB1(total_spans - 1u, (void)0); }
#undef DRAIN_W4B_DUAL8_SUB0
#undef DRAIN_W4B_DUAL8_SUB1
#undef LOAD_KB_W4B_DUAL8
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
