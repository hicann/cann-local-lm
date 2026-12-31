    __aicore__ __attribute__((noinline)) void GemvSymW4_B128(uint32_t bank_id, uint32_t w_byte_off, uint32_t n_tiles, uint32_t k_spans,
                                                             uint32_t x_off_f32, uint32_t y_off_f32,
                                                             uint32_t mode_out, float weight_acc, bool reuse_a = false,
                                                             int32_t* best_id_out = nullptr, float* best_val_out = nullptr) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u;
        constexpr uint32_t PACK_CHUNK = 135168u;
        constexpr uint32_t RING_N     = 6u;
        constexpr uint32_t SM_STRIDE  = 1024u;
        constexpr uint32_t C_ELEMS = M * N_TILE, OUT_ELEMS = 1024u, MAX_KB = 8u;

        uint32_t total_spans = n_tiles * k_spans;
        uint32_t total_chunks = total_spans >> 1u;
        GlobalTensor<int8_t> gW;
        gW.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(banks[bank_id] + w_byte_off), BANK_SPAN);

        uint32_t loaded_kb = 0xFFFFFFFFu;
        float effScale = cachedXScale;
        GM_ADDR gWBase = banks[bank_id] + w_byte_off;

        uint32_t preN = (total_chunks < (RING_N - 1u)) ? total_chunks : (RING_N - 1u);
#define LOAD_KB_W4B32(KB_IDX, DO_PREFETCH) do { \
    uint32_t _kb = (KB_IDX); \
    uint32_t _sp0 = _kb * MAX_KB; \
    uint32_t _nsp = (k_spans - _sp0 < MAX_KB) ? (k_spans - _sp0) : MAX_KB; \
    uint32_t _kl  = _nsp * 512u; \
    const bool _fromL1 = x_off_f32 == X_FROM_L1_MAGIC; \
    if (_fromL1) { \
        CopyL1ToUb_Fast(workF[0], bL1[SCR_XN_L1_BYTE + _sp0 * 2048u], static_cast<uint16_t>(_kl >> 3u)); \
        if (_kb == 0u && k_spans > MAX_KB) { \
            CopyL1ToUb_Fast(workF[4096], bL1[SCR_XN_L1_BYTE + MAX_KB * 2048u], static_cast<uint16_t>(((k_spans - MAX_KB) * 512u) >> 3u)); \
        } \
        SetFlag<HardEvent::MTE1_V>(0); \
    } else { \
        DataCopy(workF[0], gSt[x_off_f32 + _sp0 * 512u], _kl); \
        if (_kb == 0u && k_spans > MAX_KB) { \
            DataCopy(workF[4096], gSt[x_off_f32 + MAX_KB * 512u], (k_spans - MAX_KB) * 512u); \
        } \
        SetFlag<HardEvent::MTE2_V>(0); \
    } \
    if (DO_PREFETCH) { \
        for (uint32_t _p = 0; _p < preN; ++_p) { \
            CopyGmToL1_Fast(bL1[_p * PACK_CHUNK], gWBase + static_cast<uint64_t>(_p) * PACK_CHUNK, PACK_CHUNK); \
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(_p)); \
        } \
        for (uint32_t _p = preN; _p < RING_N; ++_p) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(_p)); \
    } \
    if (_fromL1) { WaitFlag<HardEvent::MTE1_V>(0); } else { WaitFlag<HardEvent::MTE2_V>(0); } \
    if (_kb == 0u) { \
        if (k_spans > MAX_KB) { \
            Abs(smF[0], workF[0], static_cast<int32_t>(_kl)); \
            Abs(workF[4096], workF[4096], static_cast<int32_t>((k_spans - MAX_KB) * 512u)); \
            PipeBarrier<PIPE_V>(); \
            ReduceMax(auxF[3008], smF[0], partialF[0], static_cast<int32_t>(_kl), false); \
            ReduceMax(auxF[3016], workF[4096], partialF[1024], static_cast<int32_t>((k_spans - MAX_KB) * 512u), false); \
            PipeBarrier<PIPE_ALL>(); \
            float _mx = auxF.GetValue(3008); float _mx2 = auxF.GetValue(3016); \
            if (_mx2 > _mx) _mx = _mx2; \
            if (_mx < 1e-6f) _mx = 1e-6f; \
            effScale = _mx / 127.0f; cachedXScale = effScale; \
        } else { \
            Abs(workF[4096], workF[0], static_cast<int32_t>(_kl)); \
            PipeBarrier<PIPE_V>(); \
            ReduceMax(auxF[3008], workF[4096], partialF[0], static_cast<int32_t>(_kl), false); \
            PipeBarrier<PIPE_ALL>(); \
            float _mx = auxF.GetValue(3008); \
            if (_mx < 1e-6f) _mx = 1e-6f; \
            effScale = _mx / 127.0f; cachedXScale = effScale; \
        } \
    } \
    LocalTensor<half>   _qH = workUb.Get<half>()[8192]; \
    LocalTensor<int8_t> _qU = smUb.Get<int8_t>()[0]; \
    LocalTensor<int8_t> _pU = smUb.Get<int8_t>()[4096]; \
    Muls(workF[0], workF[0], 1.0f / effScale, static_cast<int32_t>(_kl)); \
    PipeBarrier<PIPE_V>(); \
     \
    Cast(_qH, workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(_kl)); \
    PipeBarrier<PIPE_V>(); \
    Cast(_qU, _qH, RoundMode::CAST_RINT, static_cast<int32_t>(_kl)); \
    if (_kb == 0u) { Duplicate(_pU, static_cast<int8_t>(0), 8192); } \
    SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2); \
    if (_kb == 0u) { \
        for (uint32_t _s = 0; _s < _nsp; ++_s) UploadPanel(aL1[_s * 8192u], _pU, 256u); \
        PipeBarrier<PIPE_MTE3>(); \
    } \
    for (uint32_t _s = 0; _s < _nsp; ++_s) { \
        for (uint32_t _g = 0; _g < 4u; ++_g) { \
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[_s * 8192u + _g * 2080u].GetPhyAddr()), \
                              reinterpret_cast<__ubuf__ void*>(_qU[_s * 512u + _g * 128u].GetPhyAddr()), \
                              0, 4, 1, 0, 15); \
        } \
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
            LOAD_KB_W4B32(0u, true);
        } else {
            loaded_kb = 0u;
            for (uint32_t p = 0; p < preN; ++p) {
                CopyGmToL1_Fast(bL1[p * PACK_CHUNK], gWBase + static_cast<uint64_t>(p) * PACK_CHUNK, PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
            }
            for (uint32_t p = preN; p < RING_N; ++p) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
        }

        LoadFbufOnce(sDiv512);
        const float finalScale = effScale;

#define DRAIN_W4B32_FIX(PREV_SPAN) do { \
    uint32_t _spIdx = (PREV_SPAN); uint32_t _pp = _spIdx & 1u; \
    uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * OUT_ELEMS], cL0[_pp * C_ELEMS], 4u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); \
    WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define DRAIN_W4B32_VEC(PREV_SPAN) do { \
    uint32_t _spIdx = (PREV_SPAN); uint32_t _pp = _spIdx & 1u; \
    uint32_t _sp = _spIdx % k_spans; uint32_t _nt = _spIdx / k_spans; \
    uint8_t _pe = static_cast<uint8_t>(_pp); uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    __ubuf__ half* _pb = reinterpret_cast<__ubuf__ half*>(partialH[_pp * OUT_ELEMS].GetPhyAddr()); \
    __ubuf__ half* _sb = reinterpret_cast<__ubuf__ half*>(smH[_pp * SM_STRIDE].GetPhyAddr()); \
    { \
        VfDrainSym4(_pb, _sb); \
    } \
    PipeBarrier<PIPE_V>(); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    if (_sp == 0u) { Cast(acc, partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, N_TILE); } \
    else { Cast(tmp, partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, N_TILE); PipeBarrier<PIPE_V>(); Add(acc, acc, tmp, N_TILE); } \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    if (_sp == k_spans - 1u) { \
        if (mode_out == 0u) { \
            uint8_t _ye = static_cast<uint8_t>(_nt & 1u); \
            WaitFlag<HardEvent::MTE3_V>(_ye); \
            Muls(auxF[_ye * 256u], acc, finalScale, N_TILE); \
            SetFlag<HardEvent::V_MTE3>(_ye); WaitFlag<HardEvent::V_MTE3>(_ye); \
            DataCopy(gSt[y_off_f32 + _nt * N_TILE], auxF[_ye * 256u], N_TILE); \
            SetFlag<HardEvent::MTE3_V>(_ye); \
        } else if (mode_out == 1u) { \
            Axpy(auxF[_nt * N_TILE], acc, finalScale * weight_acc, N_TILE); \
            PipeBarrier<PIPE_V>(); \
        } else if (mode_out == 3u) { \
            Muls(workF[0], acc, finalScale, N_TILE); \
            PipeBarrier<PIPE_V>(); \
        } else { \
            ReduceMax(hF[_nt * 8u], acc, tmp, N_TILE, false); \
            PipeBarrier<PIPE_V>(); \
        } \
    } \
} while (0)

#define DRAIN_W4B32(PREV_SPAN, LOAD_OPS) do { \
    uint32_t _spIdx = (PREV_SPAN); uint32_t _pp = _spIdx & 1u; \
    uint32_t _sp = _spIdx % k_spans; uint32_t _nt = _spIdx / k_spans; \
    uint8_t _pe = static_cast<uint8_t>(_pp); uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * OUT_ELEMS], cL0[_pp * C_ELEMS], 4u); \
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
        VfDrainSym4(_pb, _sb); \
    } \
    PipeBarrier<PIPE_V>(); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    if (_sp == 0u) { Cast(acc, partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, N_TILE); } \
    else { Cast(tmp, partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, N_TILE); PipeBarrier<PIPE_V>(); Add(acc, acc, tmp, N_TILE); } \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    if (_sp == k_spans - 1u) { \
        if (mode_out == 0u) { \
            uint8_t _ye = static_cast<uint8_t>(_nt & 1u); \
            WaitFlag<HardEvent::MTE3_V>(_ye); \
            Muls(auxF[_ye * 256u], acc, finalScale, N_TILE); \
            SetFlag<HardEvent::V_MTE3>(_ye); WaitFlag<HardEvent::V_MTE3>(_ye); \
            DataCopy(gSt[y_off_f32 + _nt * N_TILE], auxF[_ye * 256u], N_TILE); \
            SetFlag<HardEvent::MTE3_V>(_ye); \
        } else if (mode_out == 1u) { \
            Axpy(auxF[_nt * N_TILE], acc, finalScale * weight_acc, N_TILE); \
            PipeBarrier<PIPE_V>(); \
        } else if (mode_out == 3u) { \
            Muls(workF[0], acc, finalScale, N_TILE); \
            PipeBarrier<PIPE_V>(); \
        } else { \
            ReduceMax(hF[_nt * 8u], acc, tmp, N_TILE, false); \
            PipeBarrier<PIPE_V>(); \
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
                    if (spanIdx > 0u) { DRAIN_W4B32(spanIdx - 1u, (void)0); already_drained = true; }
                    WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1); SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1);
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE1>(2); WaitFlag<HardEvent::V_MTE1>(3); SetFlag<HardEvent::V_MTE1>(2); SetFlag<HardEvent::V_MTE1>(3);
                    SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
                    LOAD_KB_W4B32(need_kb, false);
                }
                uint32_t sp_loc = sp % MAX_KB;
                uint32_t pp = spanIdx & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                bool doPrevVec = (spanIdx > 0u && !already_drained);
                if (doPrevVec) {
                    DRAIN_W4B32_FIX(spanIdx - 1u);
                }
                // Issue bL0[0] FIRST to unblock mad #0 ASAP, then bL0[32K], then 2 KiB smH!
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[pp * SM_STRIDE], bL1Half[(l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN) / 2u], 64u);

                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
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
                // Overlap (spanIdx - 1) PIPE_V + PIPE_MTE3 drain with current span's Cube mad_s8s4!
                if (doPrevVec) {
                    DRAIN_W4B32_VEC(spanIdx - 1u);
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        if (total_spans > 0u) { DRAIN_W4B32(total_spans - 1u, (void)0); }
#undef DRAIN_W4B32
#undef DRAIN_W4B32_FIX
#undef DRAIN_W4B32_VEC
#undef LOAD_KB_W4B32
        WaitFlag<HardEvent::FIX_M>(0);    WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);   WaitFlag<HardEvent::V_MTE1>(3);
        WaitFlag<HardEvent::MTE3_V>(0);   WaitFlag<HardEvent::MTE3_V>(1);
        for (uint8_t _e = 0; _e < RING_N; ++_e) WaitFlag<HardEvent::MTE1_MTE2>(_e);
        if (mode_out == 3u) {
            PipeBarrier<PIPE_V>();
        } else if (mode_out == 0u) {
            SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
        } else {
            PipeBarrier<PIPE_ALL>();
        }
        if (mode_out == 2u && best_id_out && best_val_out) {
            uint32_t bestNt = 0u; float bestTileMax = hF.GetValue(0);
            for (uint32_t nt = 1u; nt < n_tiles; ++nt) {
                float v = hF.GetValue(nt * 8u);
                if (v > bestTileMax) { bestTileMax = v; bestNt = nt; }
            }
            *best_id_out = static_cast<int32_t>(bestNt);
            *best_val_out = bestTileMax * finalScale;
        }
    }

    //   ZERO cold startup for K/V, ZERO tail drain between Q->K->V, ZERO PIPE_ALL, early-mad overlap!
    __aicore__ __attribute__((noinline)) void GemvSymW4_B128_QKV(
            uint32_t bank_id, uint32_t qOff, uint32_t kOff, uint32_t vOff,
            uint32_t x_off_f32, uint32_t q_y_off, uint32_t k_y_off, uint32_t v_y_off) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u;
        constexpr uint32_t PACK_CHUNK = 135168u;
        constexpr uint32_t RING_N     = 6u;
        constexpr uint32_t SM_STRIDE  = 1024u;
        constexpr uint32_t C_ELEMS = M * N_TILE, OUT_ELEMS = 1024u;
        constexpr uint32_t Q_CH = 64u, K_CH = 4u, V_CH = 4u;
        constexpr uint32_t TOTAL_CH = Q_CH + K_CH + V_CH; // 72 chunks = 144 spans
        constexpr uint32_t TOTAL_SP = TOTAL_CH * 2u;

        GM_ADDR gBase = banks[bank_id];
#define QKV_CH_ADDR(CH) (((CH) < Q_CH) ? (gBase + static_cast<uint64_t>(qOff) + static_cast<uint64_t>(CH) * PACK_CHUNK) : \
            (((CH) < Q_CH + K_CH) ? (gBase + static_cast<uint64_t>(kOff) + static_cast<uint64_t>((CH) - Q_CH) * PACK_CHUNK) : \
            (gBase + static_cast<uint64_t>(vOff) + static_cast<uint64_t>((CH) - Q_CH - K_CH) * PACK_CHUNK)))

        // 1) Launch 8 KiB x load FIRST, then immediately 5x 135 KiB Q prefetch right behind it!
        DataCopy(workF[0], gSt[x_off_f32], 2048u);
        SetFlag<HardEvent::MTE2_V>(0);
        for (uint32_t p = 0; p < (RING_N - 1u); ++p) {
            CopyGmToL1_Fast(bL1[p * PACK_CHUNK], QKV_CH_ADDR(p), PACK_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(RING_N - 1u));
        LoadFbufOnce(sDiv512);

        WaitFlag<HardEvent::MTE2_V>(0);
        Abs(workF[4096], workF[0], 2048);
        PipeBarrier<PIPE_V>();
        ReduceMax(auxF[3008], workF[4096], partialF[0], 2048, false);
        PipeBarrier<PIPE_ALL>();
        float mx = auxF.GetValue(3008); if (mx < 1e-6f) mx = 1e-6f;
        const float finalScale = mx / 127.0f;
        cachedXScale = finalScale;

        LocalTensor<half>   qH = workUb.Get<half>()[8192];
        LocalTensor<int8_t> qU = smUb.Get<int8_t>()[0];
        LocalTensor<int8_t> pU = smUb.Get<int8_t>()[4096];
        Muls(workF[0], workF[0], 1.0f / finalScale, 2048);
        PipeBarrier<PIPE_V>();

        Cast(qH, workF[0], RoundMode::CAST_RINT, 2048);
        PipeBarrier<PIPE_V>();
        Cast(qU, qH, RoundMode::CAST_RINT, 2048);
        Duplicate(pU, static_cast<int8_t>(0), 8192);
        SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
        for (uint32_t s = 0; s < 4u; ++s) UploadPanel(aL1[s * 8192u], pU, 256u);
        PipeBarrier<PIPE_MTE3>();
        for (uint32_t s = 0; s < 4u; ++s) {
            for (uint32_t g = 0; g < 4u; ++g) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[s * 8192u + g * 2080u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(qU[s * 512u + g * 128u].GetPhyAddr()),
                                  0, 4, 1, 0, 15);
#endif
            }
        }
        SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
        LoadData2DParams lpA{}; lpA.startIndex = 0; lpA.repeatTimes = 64u; lpA.srcStride = 1; lpA.dstGap = 0; lpA.ifTranspose = false;
        LoadData(aL0, aL1, lpA);
        SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);

        SetFlag<HardEvent::FIX_M>(0);    SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);   SetFlag<HardEvent::V_MTE1>(3);
        SetFlag<HardEvent::MTE3_V>(0);   SetFlag<HardEvent::MTE3_V>(1);

#define DRAIN_QKV_FIX(PREV_SPAN) do { \
    uint32_t _si = (PREV_SPAN); uint32_t _pp = _si & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * OUT_ELEMS], cL0[_pp * C_ELEMS], 4u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define DRAIN_QKV_VEC(PREV_SPAN) do { \
    uint32_t _si = (PREV_SPAN); uint32_t _pp = _si & 1u; \
    uint32_t _sp = _si & 3u; uint32_t _nt = _si >> 2u; \
    uint8_t _pe = static_cast<uint8_t>(_pp); uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    __ubuf__ half* _pb = reinterpret_cast<__ubuf__ half*>(partialH[_pp * OUT_ELEMS].GetPhyAddr()); \
    __ubuf__ half* _sb = reinterpret_cast<__ubuf__ half*>(smH[_pp * SM_STRIDE].GetPhyAddr()); \
    { \
        VfDrainSym4(_pb, _sb); \
    } \
    PipeBarrier<PIPE_V>(); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    if (_sp == 0u) { Cast(acc, partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, N_TILE); } \
    else { Cast(tmp, partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, N_TILE); PipeBarrier<PIPE_V>(); Add(acc, acc, tmp, N_TILE); } \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    if (_sp == 3u) { \
        uint8_t _ye = static_cast<uint8_t>(_nt & 1u); \
        WaitFlag<HardEvent::MTE3_V>(_ye); \
        Muls(auxF[_ye * 256u], acc, finalScale, N_TILE); \
        SetFlag<HardEvent::V_MTE3>(_ye); WaitFlag<HardEvent::V_MTE3>(_ye); \
        uint32_t _dstOff = (_nt < 32u) ? (q_y_off + _nt * N_TILE) : ((_nt < 34u) ? (k_y_off + (_nt - 32u) * N_TILE) : (v_y_off + (_nt - 34u) * N_TILE)); \
        DataCopy(gSt[_dstOff], auxF[_ye * 256u], N_TILE); \
        SetFlag<HardEvent::MTE3_V>(_ye); \
    } \
} while (0)

        for (uint32_t ch = 0; ch < TOTAL_CH; ++ch) {
            uint32_t l1pp = ch % RING_N, l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < TOTAL_CH) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * PACK_CHUNK], QKV_CH_ADDR(ch + (RING_N - 1u)), PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t s = 0; s < 2u; ++s) {
                uint32_t spanIdx = ch * 2u + s;
                uint32_t sp_loc = spanIdx & 3u;
                uint32_t pp = spanIdx & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (spanIdx > 0u) { DRAIN_QKV_FIX(spanIdx - 1u); }
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[pp * SM_STRIDE], bL1Half[(l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN) / 2u], 64u);

                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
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
                if (spanIdx > 0u) { DRAIN_QKV_VEC(spanIdx - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        DRAIN_QKV_FIX(TOTAL_SP - 1u);
        DRAIN_QKV_VEC(TOTAL_SP - 1u);
#undef DRAIN_QKV_FIX
#undef DRAIN_QKV_VEC
#undef QKV_CH_ADDR
        WaitFlag<HardEvent::FIX_M>(0);    WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);   WaitFlag<HardEvent::V_MTE1>(3);
        WaitFlag<HardEvent::MTE3_V>(0);   WaitFlag<HardEvent::MTE3_V>(1);
        for (uint8_t _e = 0; _e < RING_N; ++_e) WaitFlag<HardEvent::MTE1_MTE2>(_e);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
    }
    __aicore__ __attribute__((noinline)) void GemvSymW4_B128_Fused8Exp_GUDown(
            uint32_t eb, uint32_t expBaseOff, uint32_t expStride, uint32_t expDnOff,
            uint32_t xBaseOff,
            uint32_t nExp, uint32_t shBank, uint32_t shGOff, uint32_t shDOff,
            float shScale, bool initFromLoL1) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u;
        constexpr uint32_t PACK_CHUNK = 135168u;
        constexpr uint32_t EXPERT_RING_N     = 5u;
        constexpr uint32_t SM_STRIDE  = 1024u;
        constexpr uint32_t C_ELEMS = M * N_TILE, OUT_ELEMS = 1024u;
        const uint32_t TOTAL_GU_CH = nExp * 8u, TOTAL_GU_SP = nExp * 16u;
        const uint32_t TOTAL_DN_CH = nExp * 4u, TOTAL_DN_SP = nExp * 8u;
        const uint32_t nRouted = (nExp <= 8u) ? nExp : 8u;

        uint32_t eGuOffs[8], eDnOffs[8];
        for (uint32_t k = 0; k < 8u; ++k) {
            uint32_t eid = static_cast<uint32_t>(topE[k]);
            eGuOffs[k] = expBaseOff + eid * expStride;
            eDnOffs[k] = eGuOffs[k] + expDnOff;
        }
#define F8_GU_ADDR(CH) ((((CH) >> 3u) == 8u) ? \
            (banks[shBank] + static_cast<uint64_t>(shGOff) + static_cast<uint64_t>((CH) & 7u) * PACK_CHUNK) : \
            (banks[eb] + static_cast<uint64_t>(eGuOffs[(CH) >> 3u]) + static_cast<uint64_t>((CH) & 7u) * PACK_CHUNK))
#define F8_DN_ADDR(CH) ((((CH) >> 2u) == 8u) ? \
            (banks[shBank] + static_cast<uint64_t>(shDOff) + static_cast<uint64_t>((CH) & 3u) * PACK_CHUNK) : \
            (banks[eb] + static_cast<uint64_t>(eDnOffs[(CH) >> 2u]) + static_cast<uint64_t>((CH) & 3u) * PACK_CHUNK))

        // 0) Launch tiny x (8 KiB) FIRST, then 4x 135 KiB GU prefetch right behind it!
        DataCopy(workF[0], gSt[xBaseOff], 2048u);
        SetFlag<HardEvent::MTE2_V>(0);
        for (uint32_t p = 0; p < (EXPERT_RING_N - 1u); ++p) {
            CopyGmToL1_Fast(bL1[p * PACK_CHUNK], F8_GU_ADDR(p), PACK_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(EXPERT_RING_N - 1u));
        LoadFbufOnce(sDiv512);

        WaitFlag<HardEvent::MTE2_V>(0);
        Abs(workF[4096], workF[0], 2048);
        PipeBarrier<PIPE_V>();
        ReduceMax(auxF[3008], workF[4096], partialF[0], 2048, false);
        PipeBarrier<PIPE_ALL>();
        float mx = auxF.GetValue(3008); if (mx < 1e-6f) mx = 1e-6f;
        const float finalScale = mx / 127.0f;
        cachedXScale = finalScale;
        Muls(workF[0], workF[0], 1.0f / finalScale, 2048);
        PipeBarrier<PIPE_V>();

        LocalTensor<half>   qH = workUb.Get<half>()[8192];
        LocalTensor<int8_t> qU = smUb.Get<int8_t>()[0];
        LocalTensor<int8_t> pU = smUb.Get<int8_t>()[4096];
        Cast(qH, workF[0], RoundMode::CAST_RINT, 2048);
        PipeBarrier<PIPE_V>();
        Cast(qU, qH, RoundMode::CAST_RINT, 2048);
        Duplicate(pU, static_cast<int8_t>(0), 8192);
        SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
        for (uint32_t s = 0; s < 8u; ++s) UploadPanel(aL1[s * 8192u], pU, 256u);
        PipeBarrier<PIPE_MTE3>();
        for (uint32_t s = 0; s < 4u; ++s) {
            for (uint32_t g = 0; g < 4u; ++g) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[s * 8192u + g * 2080u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(qU[s * 512u + g * 128u].GetPhyAddr()),
                                  0, 4, 1, 0, 15);
#endif
            }
        }
        SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
        LoadData2DParams lpA64{}; lpA64.startIndex = 0; lpA64.repeatTimes = 64u; lpA64.srcStride = 1; lpA64.dstGap = 0; lpA64.ifTranspose = false;
        LoadData(aL0, aL1, lpA64);
        SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);

        SetFlag<HardEvent::FIX_M>(0);          SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);         SetFlag<HardEvent::V_MTE1>(3);
        SetFlag<HardEvent::MTE3_V>(0);         SetFlag<HardEvent::MTE3_V>(1);

#define DRAIN_GUD_GU_FIX(SI) do { \
    uint32_t _pp = (SI) & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * OUT_ELEMS], cL0[_pp * C_ELEMS], 4u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define DRAIN_GUD_GU_VEC(SI) do { \
    uint32_t _si = (SI); uint32_t _pp = _si & 1u; \
    uint32_t _ek = _si >> 4u; uint32_t _loc = _si & 15u; \
    uint32_t _sp = _loc & 3u; uint32_t _nt = _loc >> 2u; \
    uint8_t _pe = static_cast<uint8_t>(_pp); uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    __ubuf__ half* _pb = reinterpret_cast<__ubuf__ half*>(partialH[_pp * OUT_ELEMS].GetPhyAddr()); \
    __ubuf__ half* _sb = reinterpret_cast<__ubuf__ half*>(smH[_pp * SM_STRIDE].GetPhyAddr()); \
    { \
        VfDrainSym4(_pb, _sb); \
    } \
    PipeBarrier<PIPE_V>(); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    if (_sp == 0u) { Cast(acc, partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, N_TILE); } \
    else { Cast(tmp, partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, N_TILE); PipeBarrier<PIPE_V>(); Add(acc, acc, tmp, N_TILE); } \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    if (_sp == 3u) { \
        uint8_t _ye = static_cast<uint8_t>((_ek * 4u + _nt) & 1u); \
        WaitFlag<HardEvent::MTE3_V>(_ye); \
        Muls(auxF[_ye * 256u], acc, finalScale, N_TILE); \
        SetFlag<HardEvent::V_MTE3>(_ye); WaitFlag<HardEvent::V_MTE3>(_ye); \
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[SCR_MGU_L1_BYTE + (_ek * 1024u + _nt * N_TILE) * 4u].GetPhyAddr()), \
                          reinterpret_cast<__ubuf__ void*>(auxF[_ye * 256u].GetPhyAddr()), 0, 1, 32u, 0, 0); \
        SetFlag<HardEvent::MTE3_V>(_ye); \
    } \
} while (0)

        // 1) GU (64 or 72 chunks; last 4 chunks bridge-prefetch Down[0..3]!)
        for (uint32_t ch = 0; ch < TOTAL_GU_CH; ++ch) {
            uint32_t l1pp = ch % EXPERT_RING_N, l1pf = (ch + (EXPERT_RING_N - 1u)) % EXPERT_RING_N;
            uint32_t nch = ch + (EXPERT_RING_N - 1u);
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
            if (nch < TOTAL_GU_CH) {
                CopyGmToL1_Fast(bL1[l1pf * PACK_CHUNK], F8_GU_ADDR(nch), PACK_CHUNK);
            } else {
                uint32_t dnCh = nch - TOTAL_GU_CH;
                CopyGmToL1_Fast(bL1[l1pf * PACK_CHUNK], F8_DN_ADDR(dnCh), PACK_CHUNK);
            }
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t s = 0; s < 2u; ++s) {
                uint32_t spanIdx = ch * 2u + s;
                uint32_t aSpan = spanIdx & 3u;
                uint32_t pp = spanIdx & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (spanIdx > 0u) { DRAIN_GUD_GU_FIX(spanIdx - 1u); }
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[pp * SM_STRIDE], bL1Half[(l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN) / 2u], 64u);

                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(pEvt);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (aSpan * 2u + 0u) * (M * K_BURST)),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (aSpan * 2u + 1u) * (M * K_BURST)),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);
                if (spanIdx > 0u) { DRAIN_GUD_GU_VEC(spanIdx - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        DRAIN_GUD_GU_FIX(TOTAL_GU_SP - 1u);
        DRAIN_GUD_GU_VEC(TOTAL_GU_SP - 1u);
#undef DRAIN_GUD_GU_FIX
#undef DRAIN_GUD_GU_VEC
        WaitFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(1);
        SetFlag<HardEvent::MTE3_MTE1>(3); WaitFlag<HardEvent::MTE3_MTE1>(3);

        // 2) Overlapped SwiGLU + Abs/ReduceMax + int8 Quant -> aL0[0..65535] (while Down[0..3] flies!)
        CopyL1ToUb_Fast(workF[0], bL1[SCR_MGU_L1_BYTE], static_cast<uint16_t>(nRouted * 128u));
        SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
        {
            __ubuf__ float* _inF  = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
            __ubuf__ float* _outF = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
            __ubuf__ float* _mx   = reinterpret_cast<__ubuf__ float*>(auxF[3008].GetPhyAddr());
            uint32_t _nE = nRouted;
            __VEC_SCOPE__ {
                uint32_t cnt64 = 64u, cnt1 = 1u;
                Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                Reg::RegTensor<float> g0, u0, t0, ax, mxv, r0v;
                #pragma nounroll
                for (uint32_t k = 0; k < _nE; ++k) {
                    uint32_t ib = k * 1024u, ob = k * 512u;
                    Reg::Duplicate(mxv, 0.0f, m64);
                    #pragma nounroll
                    for (uint32_t j = 0; j < 8u; ++j) {
                        uint32_t jo = j * 64u;
                        Reg::LoadAlign(g0, _inF + ib + jo);
                        Reg::LoadAlign(u0, _inF + ib + 512u + jo);
                        Reg::Maxs(t0, g0, -40.0f, m64); Reg::Mins(t0, t0, 40.0f, m64);
                        Reg::Neg(t0, t0, m64);          Reg::Exp(t0, t0, m64);
                        Reg::Adds(t0, t0, 1.0f, m64);   Reg::Div(g0, g0, t0, m64);
                        Reg::Mul(g0, g0, u0, m64);
                        Reg::StoreAlign(_outF + ob + jo, g0, m64);
                        Reg::Abs(ax, g0, m64);
                        Reg::Max(mxv, mxv, ax, m64);
                    }
                    Reg::Reduce<Reg::ReduceType::MAX>(r0v, mxv, m64);
                    Reg::StoreAlign(_mx + k * 8u, r0v, m1);
                }
            }
        }
        if (nExp == 9u) {
            SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
            CopyL1ToUb_Fast(workF[0], bL1[SCR_MGU_L1_BYTE + 32768u], 128u);
            SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
            __ubuf__ float* _inF  = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
            __ubuf__ float* _outF = reinterpret_cast<__ubuf__ float*>(smF[4096].GetPhyAddr());
            __ubuf__ float* _mx   = reinterpret_cast<__ubuf__ float*>(auxF[3000].GetPhyAddr());
            __VEC_SCOPE__ {
                uint32_t cnt64 = 64u, cnt1 = 1u;
                Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                Reg::RegTensor<float> g0, u0, t0, ax, mxv, r0v;
                Reg::Duplicate(mxv, 0.0f, m64);
                #pragma nounroll
                for (uint32_t j = 0; j < 8u; ++j) {
                    uint32_t jo = j * 64u;
                    Reg::LoadAlign(g0, _inF + jo);
                    Reg::LoadAlign(u0, _inF + 512u + jo);
                    Reg::Maxs(t0, g0, -40.0f, m64); Reg::Mins(t0, t0, 40.0f, m64);
                    Reg::Neg(t0, t0, m64);          Reg::Exp(t0, t0, m64);
                    Reg::Adds(t0, t0, 1.0f, m64);   Reg::Div(g0, g0, t0, m64);
                    Reg::Mul(g0, g0, u0, m64);
                    Reg::StoreAlign(_outF + jo, g0, m64);
                    Reg::Abs(ax, g0, m64);
                    Reg::Max(mxv, mxv, ax, m64);
                }
                Reg::Reduce<Reg::ReduceType::MAX>(r0v, mxv, m64);
                Reg::StoreAlign(_mx, r0v, m1);
            }
        }
        PipeBarrier<PIPE_ALL>();
        float expScales[9];
        for (uint32_t j = 0; j < nRouted; ++j) {
            float m = auxF.GetValue(3008u + j * 8u); if (m < 1e-6f) m = 1e-6f;
            expScales[j] = topW[j] * (m / 127.0f);
            Muls(smF[j * 512u], smF[j * 512u], 127.0f / m, 512);
        }
        if (nExp == 9u) {
            float m = auxF.GetValue(3000u); if (m < 1e-6f) m = 1e-6f;
            expScales[8] = shScale * (m / 127.0f);
            Muls(smF[4096], smF[4096], 127.0f / m, 512);
        }
        PipeBarrier<PIPE_V>();

        const int32_t totF = static_cast<int32_t>(nExp * 512u);
        LocalTensor<half>   workH = workUb.Get<half>();
        LocalTensor<int8_t> qAll  = workUb.Get<int8_t>()[16384];
        Cast(workH[0], smF[0], RoundMode::CAST_RINT, totF);
        PipeBarrier<PIPE_V>();
        Cast(qAll, workH[0], RoundMode::CAST_RINT, totF);
        SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
        if (nExp == 9u) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bLoL1[8192u].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ void*>(qAll[4096].GetPhyAddr()), 0, 1, 16u, 0, 0);
#endif
        }
        // aL1[0..65535] off-diagonals were ALREADY zeroed in step 0!
        for (uint32_t ek = 0; ek < nRouted; ++ek) {
            for (uint32_t g = 0; g < 4u; ++g) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[ek * 8192u + g * 2080u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(qAll[ek * 512u + g * 128u].GetPhyAddr()),
                                  0, 4, 1, 0, 15);
#endif
            }
        }
        SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
        WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
        SetFlag<HardEvent::FIX_M>(0);  SetFlag<HardEvent::FIX_M>(1);
        LoadData2DParams lpADn{}; lpADn.startIndex = 0; lpADn.repeatTimes = static_cast<uint8_t>(nRouted * 16u);
        lpADn.srcStride = 1; lpADn.dstGap = 0; lpADn.ifTranspose = false;
        LoadData(aL0, aL1, lpADn);
        SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);

        if (initFromLoL1) {
            CopyL1ToUb_Fast(auxF[0], bLoL1[0], 256u);
            SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
        } else {
            Duplicate(auxF[0], 0.0f, 2048);
            PipeBarrier<PIPE_V>();
        }

#define DRAIN_GUD_DN_FIX(SI) do { \
    uint32_t _pp = (SI) & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * OUT_ELEMS], cL0[_pp * C_ELEMS], 4u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define DRAIN_GUD_DN_VEC(SI) do { \
    uint32_t _idx = (SI); uint32_t _ek = _idx >> 3u; uint32_t _nt = _idx & 7u; \
    uint32_t _pp = _idx & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    __ubuf__ half* _pb = reinterpret_cast<__ubuf__ half*>(partialH[_pp * OUT_ELEMS].GetPhyAddr()); \
    __ubuf__ half* _sb = reinterpret_cast<__ubuf__ half*>(smH[_pp * SM_STRIDE].GetPhyAddr()); \
    { \
        VfDrainSym4(_pb, _sb); \
    } \
    PipeBarrier<PIPE_V>(); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    Cast(acc, partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, N_TILE); \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    Axpy(auxF[_nt * N_TILE], acc, expScales[_ek], N_TILE); \
    PipeBarrier<PIPE_V>(); \
} while (0)

        // 3) Down (32 or 36 chunks on the SAME 5-slot ring, continuing seamlessly from TOTAL_GU_CH!)
        for (uint32_t ch = 0; ch < TOTAL_DN_CH; ++ch) {
            if (ch == 32u) {
                DRAIN_GUD_DN_FIX(63u);
                DRAIN_GUD_DN_VEC(63u);
                LocalTensor<int8_t> rSh = workUb.Get<int8_t>()[16384];
                CopyL1ToUb_Fast(rSh, bLoL1[8192u], 16u);
                SetFlag<HardEvent::MTE1_MTE3>(2); WaitFlag<HardEvent::MTE1_MTE3>(2);
                for (uint32_t g = 0; g < 4u; ++g) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[g * 2080u].GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ void*>(rSh[g * 128u].GetPhyAddr()),
                                      0, 4, 1, 0, 15);
#endif
                }
                SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
                WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
                SetFlag<HardEvent::FIX_M>(0);  SetFlag<HardEvent::FIX_M>(1);
                LoadData2DParams lpASh{}; lpASh.startIndex = 0; lpASh.repeatTimes = 16u; lpASh.srcStride = 1; lpASh.dstGap = 0; lpASh.ifTranspose = false;
                LoadData(aL0, aL1, lpASh);
                SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
            }
            uint32_t gCh  = TOTAL_GU_CH + ch;
            uint32_t l1pp = gCh % EXPERT_RING_N, l1pf = (gCh + (EXPERT_RING_N - 1u)) % EXPERT_RING_N;
            if (ch + (EXPERT_RING_N - 1u) < TOTAL_DN_CH) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * PACK_CHUNK], F8_DN_ADDR(ch + (EXPERT_RING_N - 1u)), PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t s = 0; s < 2u; ++s) {
                uint32_t spanIdx = ch * 2u + s;
                uint32_t ek = spanIdx >> 3u;
                uint32_t locEk = (ek < 8u) ? ek : 0u;
                uint32_t pp = spanIdx & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                bool doPrev = (spanIdx > 0u && spanIdx != 64u);
                if (doPrev) { DRAIN_GUD_DN_FIX(spanIdx - 1u); }
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[pp * SM_STRIDE], bL1Half[(l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN) / 2u], 64u);

                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(pEvt);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (locEk * 2u + 0u) * (M * K_BURST)),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (locEk * 2u + 1u) * (M * K_BURST)),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);
                if (doPrev) { DRAIN_GUD_DN_VEC(spanIdx - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        DRAIN_GUD_DN_FIX(TOTAL_DN_SP - 1u);
        DRAIN_GUD_DN_VEC(TOTAL_DN_SP - 1u);
#undef DRAIN_GUD_DN_FIX
#undef DRAIN_GUD_DN_VEC
#undef F8_GU_ADDR
#undef F8_DN_ADDR
        WaitFlag<HardEvent::FIX_M>(0);          WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);         WaitFlag<HardEvent::V_MTE1>(3);
        for (uint8_t _e = 0; _e < EXPERT_RING_N; ++_e) WaitFlag<HardEvent::MTE1_MTE2>(_e);
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(gSt[SCR_BLK], auxF[0], 2048u);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
    }

    // Native FlexAda AW4_B128 (fmt=9, 139,264 B/ch, unscaled 1.0*m_eff FP16) S=1 GEMV.
    // RING_N=5 (5*139264=696,320 B << SCR_XN_L1_BYTE=827,392 B) preserves X_FROM_L1_MAGIC.
    __aicore__ __attribute__((noinline)) void GemvFlexW4_B128(uint32_t bank_id, uint32_t w_byte_off, uint32_t n_tiles, uint32_t k_spans,
                                                           uint32_t x_off_f32, uint32_t y_off_f32,
                                                           uint32_t mode_out, float weight_acc, bool reuse_a = false,
                                                           int32_t* best_id_out = nullptr, float* best_val_out = nullptr) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u;
        constexpr uint32_t PACK_CHUNK = 139264u;
        constexpr uint32_t RING_N     = 5u;
        constexpr uint32_t SM_STRIDE  = 2048u;
        constexpr uint32_t C_ELEMS = M * N_TILE, OUT_ELEMS = 1024u, MAX_KB = 8u;

        uint32_t total_spans = n_tiles * k_spans;
        uint32_t total_chunks = total_spans >> 1u;
        uint32_t loaded_kb = 0xFFFFFFFFu;
        float effScale = cachedXScale;
        GM_ADDR gWBase = banks[bank_id] + w_byte_off;
        LocalTensor<half> auxH = auxUb.Get<half>();

        uint32_t preN = (total_chunks < (RING_N - 1u)) ? total_chunks : (RING_N - 1u);
#define LOAD_KB_AW4B32(KB_IDX, DO_PREFETCH) do { \
    uint32_t _kb = (KB_IDX); \
    uint32_t _sp0 = _kb * MAX_KB; \
    uint32_t _nsp = (k_spans - _sp0 < MAX_KB) ? (k_spans - _sp0) : MAX_KB; \
    uint32_t _kl  = _nsp * 512u; \
    const bool _fromL1 = x_off_f32 == X_FROM_L1_MAGIC; \
    if (_fromL1) { \
        CopyL1ToUb_Fast(workF[0], bL1[SCR_XN_L1_BYTE + _sp0 * 2048u], static_cast<uint16_t>(_kl >> 3u)); \
        if (_kb == 0u && k_spans > MAX_KB) { \
            CopyL1ToUb_Fast(workF[4096], bL1[SCR_XN_L1_BYTE + MAX_KB * 2048u], static_cast<uint16_t>(((k_spans - MAX_KB) * 512u) >> 3u)); \
        } \
        SetFlag<HardEvent::MTE1_V>(0); \
    } else { \
        DataCopy(workF[0], gSt[x_off_f32 + _sp0 * 512u], _kl); \
        if (_kb == 0u && k_spans > MAX_KB) { \
            DataCopy(workF[4096], gSt[x_off_f32 + MAX_KB * 512u], (k_spans - MAX_KB) * 512u); \
        } \
        SetFlag<HardEvent::MTE2_V>(0); \
    } \
    if (DO_PREFETCH) { \
        for (uint32_t _p = 0; _p < preN; ++_p) { \
            CopyGmToL1_Fast(bL1[_p * PACK_CHUNK], gWBase + static_cast<uint64_t>(_p) * PACK_CHUNK, PACK_CHUNK); \
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(_p)); \
        } \
        for (uint32_t _p = preN; _p < RING_N; ++_p) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(_p)); \
    } \
    if (_fromL1) { WaitFlag<HardEvent::MTE1_V>(0); } else { WaitFlag<HardEvent::MTE2_V>(0); } \
    if (_kb == 0u) { \
        if (k_spans > MAX_KB) { \
            Abs(smF[0], workF[0], static_cast<int32_t>(_kl)); \
            Abs(workF[4096], workF[4096], static_cast<int32_t>((k_spans - MAX_KB) * 512u)); \
            PipeBarrier<PIPE_V>(); \
            ReduceMax(auxF[3008], smF[0], partialF[0], static_cast<int32_t>(_kl), false); \
            ReduceMax(auxF[3016], workF[4096], partialF[1024], static_cast<int32_t>((k_spans - MAX_KB) * 512u), false); \
            PipeBarrier<PIPE_ALL>(); \
            float _mx = auxF.GetValue(3008); float _mx2 = auxF.GetValue(3016); \
            if (_mx2 > _mx) _mx = _mx2; \
            if (_mx < 1e-6f) _mx = 1e-6f; \
            effScale = _mx / 127.0f; cachedXScale = effScale; \
        } else { \
            Abs(workF[4096], workF[0], static_cast<int32_t>(_kl)); \
            PipeBarrier<PIPE_V>(); \
            ReduceMax(auxF[3008], workF[4096], partialF[0], static_cast<int32_t>(_kl), false); \
            PipeBarrier<PIPE_ALL>(); \
            float _mx = auxF.GetValue(3008); \
            if (_mx < 1e-6f) _mx = 1e-6f; \
            effScale = _mx / 127.0f; cachedXScale = effScale; \
        } \
    } \
    LocalTensor<half>   _qH = workUb.Get<half>()[8192]; \
    LocalTensor<int8_t> _qU = smUb.Get<int8_t>()[0]; \
    LocalTensor<int8_t> _pU = smUb.Get<int8_t>()[4096]; \
    Muls(workF[0], workF[0], 1.0f / effScale, static_cast<int32_t>(_kl)); \
    PipeBarrier<PIPE_V>(); \
    VfGrpSum128ToF16(reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr()), \
                     reinterpret_cast<__ubuf__ half*>(auxH[AW4_GSUM_AUXH_OFF].GetPhyAddr()), _nsp * 4u); \
    Cast(_qH, workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(_kl)); \
    PipeBarrier<PIPE_V>(); \
    Cast(_qU, _qH, RoundMode::CAST_RINT, static_cast<int32_t>(_kl)); \
    if (_kb == 0u) { Duplicate(_pU, static_cast<int8_t>(0), 8192); } \
    PipeBarrier<PIPE_ALL>(); \
    SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2); \
    if (_kb == 0u) { \
        for (uint32_t _s = 0; _s < _nsp; ++_s) UploadPanel(aL1[_s * 8192u], _pU, 256u); \
        PipeBarrier<PIPE_MTE3>(); \
    } \
    for (uint32_t _s = 0; _s < _nsp; ++_s) { \
        for (uint32_t _g = 0; _g < 4u; ++_g) { \
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[_s * 8192u + _g * 2080u].GetPhyAddr()), \
                              reinterpret_cast<__ubuf__ void*>(_qU[_s * 512u + _g * 128u].GetPhyAddr()), \
                              0, 4, 1, 0, 15); \
        } \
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
            LOAD_KB_AW4B32(0u, true);
        } else {
            loaded_kb = 0u;
            for (uint32_t p = 0; p < preN; ++p) {
                CopyGmToL1_Fast(bL1[p * PACK_CHUNK], gWBase + static_cast<uint64_t>(p) * PACK_CHUNK, PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
            }
            for (uint32_t p = preN; p < RING_N; ++p) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
        }

        LoadFbufOnce(sDiv512);
        const float finalScale = effScale;

#define DRAIN_AW4B32_FIX(PREV_SPAN) do { \
    uint32_t _spIdx = (PREV_SPAN); uint32_t _pp = _spIdx & 1u; \
    uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * OUT_ELEMS], cL0[_pp * C_ELEMS], 4u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); \
    WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define DRAIN_AW4B32_VEC(PREV_SPAN) do { \
    uint32_t _spIdx = (PREV_SPAN); uint32_t _pp = _spIdx & 1u; \
    uint32_t _sp = _spIdx % k_spans; uint32_t _nt = _spIdx / k_spans; \
    uint32_t _spLoc = _sp % MAX_KB; \
    uint8_t _pe = static_cast<uint8_t>(_pp); uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    __ubuf__ half* _pb = reinterpret_cast<__ubuf__ half*>(partialH[_pp * OUT_ELEMS].GetPhyAddr()); \
    __ubuf__ half* _sb = reinterpret_cast<__ubuf__ half*>(smH[_pp * SM_STRIDE].GetPhyAddr()); \
    __ubuf__ half* _gs = reinterpret_cast<__ubuf__ half*>(auxH[AW4_GSUM_AUXH_OFF + _spLoc * 4u].GetPhyAddr()); \
    VfDrainAW4_S1(_pb, _sb, _gs); \
    PipeBarrier<PIPE_V>(); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    if (_sp == 0u) { Cast(acc, partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, N_TILE); } \
    else { Cast(tmp, partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, N_TILE); PipeBarrier<PIPE_V>(); Add(acc, acc, tmp, N_TILE); } \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    if (_sp == k_spans - 1u) { \
        if (mode_out == 0u) { \
            uint8_t _ye = static_cast<uint8_t>(_nt & 1u); \
            WaitFlag<HardEvent::MTE3_V>(_ye); \
            Muls(auxF[_ye * 256u], acc, finalScale, N_TILE); \
            SetFlag<HardEvent::V_MTE3>(_ye); WaitFlag<HardEvent::V_MTE3>(_ye); \
            DataCopy(gSt[y_off_f32 + _nt * N_TILE], auxF[_ye * 256u], N_TILE); \
            SetFlag<HardEvent::MTE3_V>(_ye); \
        } else if (mode_out == 1u) { \
            Axpy(auxF[_nt * N_TILE], acc, finalScale * weight_acc, N_TILE); \
            PipeBarrier<PIPE_V>(); \
        } else if (mode_out == 3u) { \
            Muls(workF[0], acc, finalScale, N_TILE); \
            PipeBarrier<PIPE_V>(); \
        } else { \
            ReduceMax(hF[_nt * 8u], acc, tmp, N_TILE, false); \
            PipeBarrier<PIPE_V>(); \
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
                    if (spanIdx > 0u) { DRAIN_AW4B32_FIX(spanIdx - 1u); DRAIN_AW4B32_VEC(spanIdx - 1u); already_drained = true; }
                    WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1); SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1);
                    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE1>(2); WaitFlag<HardEvent::V_MTE1>(3); SetFlag<HardEvent::V_MTE1>(2); SetFlag<HardEvent::V_MTE1>(3);
                    SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
                    LOAD_KB_AW4B32(need_kb, false);
                }
                uint32_t sp_loc = sp % MAX_KB;
                uint32_t pp = spanIdx & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                bool doPrevVec = (spanIdx > 0u && !already_drained);
                if (doPrevVec) {
                    DRAIN_AW4B32_FIX(spanIdx - 1u);
                }
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_AW4_SM(smH[pp * SM_STRIDE], bL1[l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN]);
                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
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
                if (doPrevVec) {
                    DRAIN_AW4B32_VEC(spanIdx - 1u);
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        if (total_spans > 0u) {
            DRAIN_AW4B32_FIX(total_spans - 1u);
            DRAIN_AW4B32_VEC(total_spans - 1u);
        }
#undef DRAIN_AW4B32_FIX
#undef DRAIN_AW4B32_VEC
#undef LOAD_KB_AW4B32
        WaitFlag<HardEvent::FIX_M>(0);    WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);   WaitFlag<HardEvent::V_MTE1>(3);
        WaitFlag<HardEvent::MTE3_V>(0);   WaitFlag<HardEvent::MTE3_V>(1);
        for (uint8_t _e = 0; _e < RING_N; ++_e) WaitFlag<HardEvent::MTE1_MTE2>(_e);
        if (mode_out == 3u) {
            PipeBarrier<PIPE_V>();
        } else if (mode_out == 0u) {
            SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
        } else {
            PipeBarrier<PIPE_ALL>();
        }
        if (mode_out == 2u && best_id_out && best_val_out) {
            uint32_t bestNt = 0u; float bestTileMax = hF.GetValue(0);
            for (uint32_t nt = 1u; nt < n_tiles; ++nt) {
                float v = hF.GetValue(nt * 8u);
                if (v > bestTileMax) { bestTileMax = v; bestNt = nt; }
            }
            *best_id_out = static_cast<int32_t>(bestNt);
            *best_val_out = bestTileMax * finalScale;
        }
    }

    // Fused S=1 QSA Q+K+V in native FlexAda AW4_B128 (RING_N=6: 6*139264 = 835,584 <= 860,160 B).
    __aicore__ __attribute__((noinline)) void GemvFlexW4_B128_QKV(
            uint32_t bank_id, uint32_t qOff, uint32_t kOff, uint32_t vOff,
            uint32_t x_off_f32, uint32_t q_y_off, uint32_t k_y_off, uint32_t v_y_off) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u;
        constexpr uint32_t PACK_CHUNK = 139264u;
        constexpr uint32_t RING_N     = 6u;
        constexpr uint32_t SM_STRIDE  = 2048u;
        constexpr uint32_t C_ELEMS = M * N_TILE, OUT_ELEMS = 1024u;
        constexpr uint32_t Q_CH = 64u, K_CH = 4u, V_CH = 4u;
        constexpr uint32_t TOTAL_CH = Q_CH + K_CH + V_CH;
        constexpr uint32_t TOTAL_SP = TOTAL_CH * 2u;

        GM_ADDR gBase = banks[bank_id];
        LocalTensor<half> auxH = auxUb.Get<half>();
#define AW4_QKV_CH_ADDR(CH) (((CH) < Q_CH) ? (gBase + static_cast<uint64_t>(qOff) + static_cast<uint64_t>(CH) * PACK_CHUNK) : \
            (((CH) < Q_CH + K_CH) ? (gBase + static_cast<uint64_t>(kOff) + static_cast<uint64_t>((CH) - Q_CH) * PACK_CHUNK) : \
            (gBase + static_cast<uint64_t>(vOff) + static_cast<uint64_t>((CH) - Q_CH - K_CH) * PACK_CHUNK)))

        DataCopy(workF[0], gSt[x_off_f32], 2048u);
        SetFlag<HardEvent::MTE2_V>(0);
        for (uint32_t p = 0; p < (RING_N - 1u); ++p) {
            CopyGmToL1_Fast(bL1[p * PACK_CHUNK], AW4_QKV_CH_ADDR(p), PACK_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(RING_N - 1u));
        LoadFbufOnce(sDiv512);

        WaitFlag<HardEvent::MTE2_V>(0);
        Abs(workF[4096], workF[0], 2048);
        PipeBarrier<PIPE_V>();
        ReduceMax(auxF[3008], workF[4096], partialF[0], 2048, false);
        PipeBarrier<PIPE_ALL>();
        float mx = auxF.GetValue(3008); if (mx < 1e-6f) mx = 1e-6f;
        const float finalScale = mx / 127.0f;
        cachedXScale = finalScale;

        LocalTensor<half>   qH = workUb.Get<half>()[8192];
        LocalTensor<int8_t> qU = smUb.Get<int8_t>()[0];
        LocalTensor<int8_t> pU = smUb.Get<int8_t>()[4096];
        Muls(workF[0], workF[0], 1.0f / finalScale, 2048);
        PipeBarrier<PIPE_V>();
        VfGrpSum128ToF16(reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr()),
                         reinterpret_cast<__ubuf__ half*>(auxH[AW4_GSUM_AUXH_OFF].GetPhyAddr()), 16u);
        Cast(qH, workF[0], RoundMode::CAST_RINT, 2048);
        PipeBarrier<PIPE_V>();
        Cast(qU, qH, RoundMode::CAST_RINT, 2048);
        Duplicate(pU, static_cast<int8_t>(0), 8192);
        PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
        for (uint32_t s = 0; s < 4u; ++s) UploadPanel(aL1[s * 8192u], pU, 256u);
        PipeBarrier<PIPE_MTE3>();
        for (uint32_t s = 0; s < 4u; ++s) {
            for (uint32_t g = 0; g < 4u; ++g) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[s * 8192u + g * 2080u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(qU[s * 512u + g * 128u].GetPhyAddr()),
                                  0, 4, 1, 0, 15);
#endif
            }
        }
        SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
        LoadData2DParams lpA{}; lpA.startIndex = 0; lpA.repeatTimes = 64u; lpA.srcStride = 1; lpA.dstGap = 0; lpA.ifTranspose = false;
        LoadData(aL0, aL1, lpA);
        SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);

        SetFlag<HardEvent::FIX_M>(0);    SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);   SetFlag<HardEvent::V_MTE1>(3);
        SetFlag<HardEvent::MTE3_V>(0);   SetFlag<HardEvent::MTE3_V>(1);

#define DRAIN_AW4_QKV_FIX(PREV_SPAN) do { \
    uint32_t _si = (PREV_SPAN); uint32_t _pp = _si & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * OUT_ELEMS], cL0[_pp * C_ELEMS], 4u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define DRAIN_AW4_QKV_VEC(PREV_SPAN) do { \
    uint32_t _si = (PREV_SPAN); uint32_t _pp = _si & 1u; \
    uint32_t _sp = _si & 3u; uint32_t _nt = _si >> 2u; \
    uint8_t _pe = static_cast<uint8_t>(_pp); uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    __ubuf__ half* _pb = reinterpret_cast<__ubuf__ half*>(partialH[_pp * OUT_ELEMS].GetPhyAddr()); \
    __ubuf__ half* _sb = reinterpret_cast<__ubuf__ half*>(smH[_pp * SM_STRIDE].GetPhyAddr()); \
    __ubuf__ half* _gs = reinterpret_cast<__ubuf__ half*>(auxH[AW4_GSUM_AUXH_OFF + _sp * 4u].GetPhyAddr()); \
    VfDrainAW4_S1(_pb, _sb, _gs); \
    PipeBarrier<PIPE_V>(); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    if (_sp == 0u) { Cast(acc, partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, N_TILE); } \
    else { Cast(tmp, partialH[_pp * OUT_ELEMS], RoundMode::CAST_NONE, N_TILE); PipeBarrier<PIPE_V>(); Add(acc, acc, tmp, N_TILE); } \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    if (_sp == 3u) { \
        uint8_t _ye = static_cast<uint8_t>(_nt & 1u); \
        WaitFlag<HardEvent::MTE3_V>(_ye); \
        Muls(auxF[_ye * 256u], acc, finalScale, N_TILE); \
        SetFlag<HardEvent::V_MTE3>(_ye); WaitFlag<HardEvent::V_MTE3>(_ye); \
        uint32_t _dstOff = (_nt < 32u) ? (q_y_off + _nt * N_TILE) : ((_nt < 34u) ? (k_y_off + (_nt - 32u) * N_TILE) : (v_y_off + (_nt - 34u) * N_TILE)); \
        DataCopy(gSt[_dstOff], auxF[_ye * 256u], N_TILE); \
        SetFlag<HardEvent::MTE3_V>(_ye); \
    } \
} while (0)

        for (uint32_t ch = 0; ch < TOTAL_CH; ++ch) {
            uint32_t l1pp = ch % RING_N, l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < TOTAL_CH) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * PACK_CHUNK], AW4_QKV_CH_ADDR(ch + (RING_N - 1u)), PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t s = 0; s < 2u; ++s) {
                uint32_t spanIdx = ch * 2u + s;
                uint32_t sp_loc = spanIdx & 3u;
                uint32_t pp = spanIdx & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (spanIdx > 0u) { DRAIN_AW4_QKV_FIX(spanIdx - 1u); }
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_AW4_SM(smH[pp * SM_STRIDE], bL1[l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN]);
                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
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
                if (spanIdx > 0u) { DRAIN_AW4_QKV_VEC(spanIdx - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        DRAIN_AW4_QKV_FIX(TOTAL_SP - 1u);
        DRAIN_AW4_QKV_VEC(TOTAL_SP - 1u);
#undef DRAIN_AW4_QKV_FIX
#undef DRAIN_AW4_QKV_VEC
#undef AW4_QKV_CH_ADDR
        WaitFlag<HardEvent::FIX_M>(0);    WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);   WaitFlag<HardEvent::V_MTE1>(3);
        WaitFlag<HardEvent::MTE3_V>(0);   WaitFlag<HardEvent::MTE3_V>(1);
        for (uint8_t _e = 0; _e < RING_N; ++_e) WaitFlag<HardEvent::MTE1_MTE2>(_e);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
    }

    //   - Preserves hF[0..8191] (safe for S=1 RunLayer1Ple & GemvQuant(10u)!).
    //   - Supports K <= 4096 (k_spans <= 8 -> nBursts <= 16 -> 100% preloaded in aL0[0..65535]!).
    //   - mode_out == 0u: write gSt[yBase + t*yStride + nt*256] (S = 1..8).
    //   - mode_out == 1u: accumulate weight_acc * out into auxF[nt*256] (S == 1 only).
    __aicore__ __attribute__((noinline)) void GemvW8_G256_Batch(
            uint32_t bank_id, uint32_t w_byte_off, uint32_t n_tiles, uint32_t k_spans,
            uint32_t xBase, uint32_t xStride, uint32_t yBase, uint32_t yStride,
            uint32_t S, bool reuse_a = false, uint32_t mode_out = 0u, float weight_acc = 1.0f) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 128u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, W8_CHUNK = 132096u, C_ELEMS = 4096u, RING_N = 6u;
        const uint32_t nBursts      = k_spans * 2u;
        const uint32_t total_chunks = n_tiles * k_spans;
        const uint32_t total_bursts = total_chunks * 2u;
        const uint32_t kLen         = k_spans * 512u;
        const uint32_t preN         = (total_chunks < (RING_N - 1u)) ? total_chunks : (RING_N - 1u);
        GM_ADDR gWBase              = banks[bank_id] + w_byte_off;

        PipeBarrier<PIPE_ALL>();
        LoadFbufOnce(sDiv512);

        // Launch initial weight ring prefetch immediately so MTE2 overlaps with activation quant!
        for (uint32_t p = 0u; p < preN; ++p) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[p * W8_CHUNK].GetPhyAddr()),
                            reinterpret_cast<__gm__ void*>(gWBase + static_cast<uint64_t>(p) * W8_CHUNK),
                            0, 8u, 516u, 0, 0, PAD_NONE);
#endif
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        for (uint32_t p = preN; p < RING_N; ++p) {
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
        }

        float xSc[8];
        if (!reuse_a) {
            LocalTensor<int8_t> zU = smUb.Get<int8_t>()[4096];
            Duplicate(zU, static_cast<int8_t>(0), 4096);
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
            DataCopyParams zP{1, 128, 0, 0};
            for (uint32_t b = 0u; b < nBursts; ++b) DataCopy(aL1[b * 4096u], zU, zP);
            PipeBarrier<PIPE_MTE3>();
            SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);

            DataCopyParams dP8{8, 1, 0, 15};
            LocalTensor<half>   qH = workUb.Get<half>()[8192];
            LocalTensor<int8_t> qU = smUb.Get<int8_t>()[0];
            for (uint32_t t = 0u; t < S; ++t) {
                DataCopy(workF[0], gSt[xBase + t * xStride], kLen);
                SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
                Abs(smF[0], workF[0], static_cast<int32_t>(kLen));
                PipeBarrier<PIPE_V>();
                ReduceMax(auxF[3008], smF[0], partialF[0], static_cast<int32_t>(kLen), false);
                PipeBarrier<PIPE_ALL>();
                float mx = auxF.GetValue(3008); if (mx < 1e-6f) mx = 1e-6f;
                xSc[t] = (mx / 127.0f) * ((mode_out == 1u) ? weight_acc : 1.0f);
                if (t == 0u) { cachedXScale = mx / 127.0f; }
                Muls(workF[0], workF[0], 127.0f / mx, static_cast<int32_t>(kLen));
                PipeBarrier<PIPE_V>();
                Cast(qH, workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(kLen));
                // MTE2 can issue the next row before V finishes reading workF.
                // MTE3_V below only protects qU; it does not order MTE2.
                if (t + 1u < S) { SetFlag<HardEvent::V_MTE2>(3); WaitFlag<HardEvent::V_MTE2>(3); }
                PipeBarrier<PIPE_V>();
                Cast(qU, qH, RoundMode::CAST_RINT, static_cast<int32_t>(kLen));
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
                for (uint32_t b = 0u; b < nBursts; ++b) {
                    DataCopy(aL1[b * 4096u + t * 32u], qU[b * 256u], dP8);
                }
                SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);
            }
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            LoadData2DParams lpAll{};
            lpAll.startIndex = 0; lpAll.repeatTimes = static_cast<uint8_t>(nBursts * 8u);
            lpAll.srcStride = 1; lpAll.dstGap = 0; lpAll.ifTranspose = false;
            LoadData(aL0[0], aL1[0], lpAll);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
        } else {
            // reuse_a == true: aL1[0..nBursts*4096-1] ALREADY holds quantized A (reload aL0 in case sh_down touched aL0!)
            LoadData2DParams lpAll{};
            lpAll.startIndex = 0; lpAll.repeatTimes = static_cast<uint8_t>(nBursts * 8u);
            lpAll.srcStride = 1; lpAll.dstGap = 0; lpAll.ifTranspose = false;
            LoadData(aL0[0], aL1[0], lpAll);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
            xSc[0] = cachedXScale * ((mode_out == 1u) ? weight_acc : 1.0f);
        }

        // Accumulate completed tiles in workF[0..2047] (slot 0) and workF[2048..4095] (slot 1) -> hF & auxF untouched!
        // Scratch during V drain: workF[4096..6143] (cast partialH), workF[6144..6399] (cast smH)!
        SetFlag<HardEvent::FIX_M>(0);          SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);         SetFlag<HardEvent::V_MTE1>(3);
        bool mte3Pend[2] = {false, false};

#define W8B_FIX(PREV_BI) do { \
    uint32_t _pbi = (PREV_BI); uint32_t _ppp = _pbi & 1u; uint8_t _pe = static_cast<uint8_t>(_ppp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_ppp * 4096u], cL0[_ppp * C_ELEMS], 16u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define W8B_VEC(PREV_BI) do { \
    uint32_t _pbi = (PREV_BI); uint32_t _ppp = _pbi & 1u; uint8_t _pe = static_cast<uint8_t>(_ppp); \
    uint8_t _se = static_cast<uint8_t>(2u + _ppp); \
    uint32_t _bId = _pbi % nBursts; uint32_t _nt = _pbi / nBursts; \
    uint32_t _as = (_nt & 1u) * 2048u; uint8_t _ae = static_cast<uint8_t>(_nt & 1u); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    Cast(workF[4096], partialH[_ppp * 4096u], RoundMode::CAST_NONE, static_cast<int32_t>(S * N_TILE)); \
    Cast(workF[6144], smH[_ppp * 512u],       RoundMode::CAST_NONE, N_TILE); \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    if (_bId == 0u && mte3Pend[_ae]) { WaitFlag<HardEvent::MTE3_V>(_ae); mte3Pend[_ae] = false; } \
    { \
        __ubuf__ float* _pf = reinterpret_cast<__ubuf__ float*>(workF[4096].GetPhyAddr()); \
        __ubuf__ float* _sf = reinterpret_cast<__ubuf__ float*>(workF[6144].GetPhyAddr()); \
        __ubuf__ float* _af = reinterpret_cast<__ubuf__ float*>(workF[_as].GetPhyAddr()); \
        uint16_t _S16 = static_cast<uint16_t>(S); \
        if (_bId == 0u) { \
            VfInitW8(_pf, _sf, _af, _S16); \
        } else { \
            VfAccW8(_pf, _sf, _af, _S16); \
        } \
    } \
    PipeBarrier<PIPE_V>(); \
    if (_bId + 1u == nBursts) { \
        if (mode_out == 1u) { \
            Axpy(auxF[_nt * N_TILE], workF[_as], xSc[0], N_TILE); \
            PipeBarrier<PIPE_V>(); \
        } else if (mode_out == 2u) { \
            for (uint32_t _t = 0u; _t < S; ++_t) { \
                Muls(workF[_as + _t * N_TILE], workF[_as + _t * N_TILE], xSc[_t], N_TILE); \
            } \
            SetFlag<HardEvent::V_MTE3>(_ae); WaitFlag<HardEvent::V_MTE3>(_ae); \
            for (uint32_t _t = 0u; _t < S; ++_t) { \
                copy_ubuf_to_cbuf( \
                    reinterpret_cast<__cbuf__ void*>(bL1[yBase + (_t * yStride + _nt * N_TILE) * 4u].GetPhyAddr()), \
                    reinterpret_cast<__ubuf__ void*>(workF[_as + _t * N_TILE].GetPhyAddr()), \
                    0, 1u, static_cast<uint16_t>(N_TILE >> 3u), 0u, 0u); \
            } \
            SetFlag<HardEvent::MTE3_V>(_ae); \
            mte3Pend[_ae] = true; \
        } else { \
            for (uint32_t _t = 0u; _t < S; ++_t) { \
                Muls(workF[_as + _t * N_TILE], workF[_as + _t * N_TILE], xSc[_t], N_TILE); \
            } \
            SetFlag<HardEvent::V_MTE3>(_ae); WaitFlag<HardEvent::V_MTE3>(_ae); \
            for (uint32_t _t = 0u; _t < S; ++_t) { \
                DataCopy(gSt[yBase + _t * yStride + _nt * N_TILE], workF[_as + _t * N_TILE], N_TILE); \
            } \
            SetFlag<HardEvent::MTE3_V>(_ae); \
            mte3Pend[_ae] = true; \
        } \
    } \
} while (0)

        for (uint32_t ch = 0u; ch < total_chunks; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < total_chunks) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[l1pf * W8_CHUNK].GetPhyAddr()),
                                reinterpret_cast<__gm__ void*>(gWBase + static_cast<uint64_t>(ch + (RING_N - 1u)) * W8_CHUNK),
                                0, 8u, 516u, 0, 0, PAD_NONE);
#endif
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t b = 0u; b < 2u; ++b) {
                uint32_t bi = ch * 2u + b;
                uint32_t bId = bi % nBursts;
                uint32_t pp = bi & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (bi > 0u) { W8B_FIX(bi - 1u); }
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
                if (bi > 0u) { W8B_VEC(bi - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        if (total_bursts > 0u) {
            W8B_FIX(total_bursts - 1u);
            W8B_VEC(total_bursts - 1u);
        }
#undef W8B_FIX
#undef W8B_VEC
        WaitFlag<HardEvent::FIX_M>(0);          WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);         WaitFlag<HardEvent::V_MTE1>(3);
        for (uint32_t e = 0u; e < 2u; ++e) {
            if (mte3Pend[e]) { WaitFlag<HardEvent::MTE3_V>(static_cast<uint8_t>(e)); }
        }
        for (uint8_t e = 0u; e < RING_N; ++e) WaitFlag<HardEvent::MTE1_MTE2>(e);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ __attribute__((noinline)) void GemvSymW4_B128_S1(
            uint32_t bank_id, uint32_t w_byte_off, uint32_t n_tiles, uint32_t k_spans,
            uint32_t x_off_f32, uint32_t y_off_f32, uint32_t mode_out, bool reuse_a = false,
            int32_t* best_id_out = nullptr, float* best_val_out = nullptr) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u, PACK_CHUNK = 135168u;
        constexpr uint32_t RING_N = 6u, SM_STRIDE = 1024u, C_ELEMS = M * N_TILE, OUT_ELEMS = 1024u;

        const uint32_t total_spans  = n_tiles * k_spans;
        const uint32_t total_chunks = total_spans >> 1u;
        const uint32_t preN = (total_chunks < (RING_N - 1u)) ? total_chunks : (RING_N - 1u);
        GM_ADDR gWBase = banks[bank_id] + w_byte_off;

        LoadFbufOnce(sDiv512);
        const bool fromL1 = (x_off_f32 == X_FROM_L1_MAGIC);
        float effScale = cachedXScale;
        uint32_t pre0 = (!reuse_a && preN > 0u) ? 1u : 0u;
        if (!reuse_a) {
            const uint32_t kl = k_spans * 512u;
            if (fromL1) {
                CopyL1ToUb_Fast(workF[0], bL1[SCR_XN_L1_BYTE], static_cast<uint16_t>(kl >> 3u));
                SetFlag<HardEvent::MTE1_V>(0);
            } else {
                DataCopy(workF[0], gSt[x_off_f32], kl);
                SetFlag<HardEvent::MTE2_V>(0);
            }
            for (uint32_t p = 0u; p < pre0; ++p) {
                CopyGmToL1_Fast(bL1[p * PACK_CHUNK], gWBase + static_cast<uint64_t>(p) * PACK_CHUNK, PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
            }
            if (fromL1) { WaitFlag<HardEvent::MTE1_V>(0); } else { WaitFlag<HardEvent::MTE2_V>(0); }
            Abs(workF[4096], workF[0], static_cast<int32_t>(kl));
            PipeBarrier<PIPE_V>();
            ReduceMax(auxF[3008], workF[4096], partialF[0], static_cast<int32_t>(kl), false);
            PipeBarrier<PIPE_ALL>();
            float mx = auxF.GetValue(3008); if (mx < 1e-6f) mx = 1e-6f;
            effScale = mx / 127.0f; cachedXScale = effScale;
        }
        for (uint32_t p = pre0; p < preN; ++p) {
            CopyGmToL1_Fast(bL1[p * PACK_CHUNK], gWBase + static_cast<uint64_t>(p) * PACK_CHUNK, PACK_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        for (uint32_t p = preN; p < RING_N; ++p) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));

        if (!reuse_a) {
            const uint32_t kl = k_spans * 512u;
            LocalTensor<half>   qH = workUb.Get<half>()[8192];
            LocalTensor<int8_t> qU = smUb.Get<int8_t>()[0];
            LocalTensor<int8_t> pU = smUb.Get<int8_t>()[4096];
            Muls(workF[0], workF[0], 1.0f / effScale, static_cast<int32_t>(kl));
            PipeBarrier<PIPE_V>();
            Cast(qH, workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(kl));
            PipeBarrier<PIPE_V>();
            Cast(qU, qH, RoundMode::CAST_RINT, static_cast<int32_t>(kl));
            Duplicate(pU, static_cast<int8_t>(0), 8192);
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
            for (uint32_t s = 0u; s < k_spans; ++s) UploadPanel(aL1[s * 8192u], pU, 256u);
            PipeBarrier<PIPE_MTE3>();
            for (uint32_t s = 0u; s < k_spans; ++s) {
                for (uint32_t g = 0u; g < 4u; ++g) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[s * 8192u + g * 2080u].GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ void*>(qU[s * 512u + g * 128u].GetPhyAddr()),
                                      0, 4, 1, 0, 15);
#endif
                }
            }
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            LoadData2DParams lpA{}; lpA.startIndex = 0; lpA.repeatTimes = static_cast<uint8_t>(k_spans * 16u);
            lpA.srcStride = 1; lpA.dstGap = 0; lpA.ifTranspose = false;
            LoadData(aL0, aL1, lpA);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
        }
        const float finalScale = effScale;
        if (mode_out == 2u) {
            Duplicate(workF[0], -1e30f, 16);
            PipeBarrier<PIPE_V>();
        }

        SetFlag<HardEvent::FIX_M>(0);          SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);         SetFlag<HardEvent::V_MTE1>(3);
        SetFlag<HardEvent::MTE3_V>(0);         SetFlag<HardEvent::MTE3_V>(1);

#define SYM1_FIX(PREV_SPAN) do { \
    uint32_t _si = (PREV_SPAN); uint32_t _pp = _si & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * OUT_ELEMS], cL0[_pp * C_ELEMS], 4u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define SYM1_VEC(PREV_SPAN) do { \
    uint32_t _si = (PREV_SPAN); uint32_t _pp = _si & 1u; \
    uint32_t _sp = _si % k_spans; uint32_t _nt = _si / k_spans; \
    uint8_t _pe = static_cast<uint8_t>(_pp); uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    __ubuf__ half*  _pb = reinterpret_cast<__ubuf__ half*>(partialH[_pp * OUT_ELEMS].GetPhyAddr()); \
    __ubuf__ half*  _sb = reinterpret_cast<__ubuf__ half*>(smH[_pp * SM_STRIDE].GetPhyAddr()); \
    __ubuf__ float* _ac = reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr()); \
    if (_sp == 0u) { \
        VfDrainSym4_S1<0u>(_pb, _sb, _ac, _ac, finalScale); \
        PipeBarrier<PIPE_V>(); \
        SetFlag<HardEvent::V_MTE1>(_se); \
        set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    } else if (_sp + 1u < k_spans) { \
        VfDrainSym4_S1<1u>(_pb, _sb, _ac, _ac, finalScale); \
        PipeBarrier<PIPE_V>(); \
        SetFlag<HardEvent::V_MTE1>(_se); \
        set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    } else if (mode_out == 2u) { \
        VfDrainSym4_S1<3u>(_pb, _sb, _ac, reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr()), static_cast<float>(_nt * 256u)); \
        PipeBarrier<PIPE_V>(); \
        SetFlag<HardEvent::V_MTE1>(_se); \
        set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    } else { \
        uint8_t _ye = static_cast<uint8_t>(_nt & 1u); \
        WaitFlag<HardEvent::MTE3_V>(_ye); \
        VfDrainSym4_S1<2u>(_pb, _sb, _ac, reinterpret_cast<__ubuf__ float*>(auxF[_ye * 256u].GetPhyAddr()), finalScale); \
        SetFlag<HardEvent::V_MTE1>(_se); \
        set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
        SetFlag<HardEvent::V_MTE3>(_ye); WaitFlag<HardEvent::V_MTE3>(_ye); \
        DataCopy(gSt[y_off_f32 + _nt * N_TILE], auxF[_ye * 256u], N_TILE); \
        SetFlag<HardEvent::MTE3_V>(_ye); \
    } \
} while (0)

        for (uint32_t ch = 0u; ch < total_chunks; ++ch) {
            uint32_t l1pp = ch % RING_N, l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < total_chunks) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * PACK_CHUNK], gWBase + static_cast<uint64_t>(ch + (RING_N - 1u)) * PACK_CHUNK, PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t s = 0u; s < 2u; ++s) {
                uint32_t spanIdx = ch * 2u + s;
                if (spanIdx >= total_spans) break;
                uint32_t sp = spanIdx % k_spans;
                uint32_t pp = spanIdx & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (spanIdx > 0u) { SYM1_FIX(spanIdx - 1u); }
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[pp * SM_STRIDE], bL1Half[(l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN) >> 1u], 64u);
                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(pEvt);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (sp * 2u + 0u) * (M * K_BURST)),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (sp * 2u + 1u) * (M * K_BURST)),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);
                if (spanIdx > 0u) { SYM1_VEC(spanIdx - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        if (total_spans > 0u) {
            SYM1_FIX(total_spans - 1u);
            SYM1_VEC(total_spans - 1u);
        }
#undef SYM1_FIX
#undef SYM1_VEC
        WaitFlag<HardEvent::FIX_M>(0);          WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);         WaitFlag<HardEvent::V_MTE1>(3);
        WaitFlag<HardEvent::MTE3_V>(0);         WaitFlag<HardEvent::MTE3_V>(1);
        for (uint8_t e = 0u; e < RING_N; ++e) WaitFlag<HardEvent::MTE1_MTE2>(e);
        if (mode_out == 2u && best_id_out && best_val_out) {
            PipeBarrier<PIPE_ALL>();
            *best_val_out = workF.GetValue(0) * finalScale;
            *best_id_out  = static_cast<int32_t>(workF.GetValue(8));
        } else if (mode_out == 0u) {
            SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
    }

    // Native FlexAda AW4_B128 (fmt=9, 139,264 B/ch) S=1 Streaming GEMV (1,185 MB/tok!).
    // Zero PIPE_ALL during MTE2 prefetch + fused VfDrainAW4_S1_F32 (1 VF/span!).
    __aicore__ __attribute__((noinline)) void GemvFlexW4_B128_S1(
            uint32_t bank_id, uint32_t w_byte_off, uint32_t n_tiles, uint32_t k_spans,
            uint32_t x_off_f32, uint32_t y_off_f32, bool reuse_a = false) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u, PACK_CHUNK = 139264u;
        constexpr uint32_t RING_N = 5u, SM_STRIDE = 2048u, C_ELEMS = M * N_TILE, OUT_ELEMS = 1024u;

        const uint32_t total_spans  = n_tiles * k_spans;
        const uint32_t total_chunks = total_spans >> 1u;
        const uint32_t preN = (total_chunks < (RING_N - 1u)) ? total_chunks : (RING_N - 1u);
        GM_ADDR gWBase = banks[bank_id] + w_byte_off;
        LocalTensor<half> auxH = auxUb.Get<half>();

        LoadFbufOnce(sDiv512);
        const bool fromL1 = (x_off_f32 == X_FROM_L1_MAGIC);
        float effScale = cachedXScale;
        uint32_t pre0 = (!reuse_a && preN > 0u) ? 1u : 0u;
        uint32_t pre1 = (!reuse_a && preN > 1u) ? 2u : pre0;
        if (!reuse_a) {
            const uint32_t kl = k_spans * 512u;
            if (fromL1) {
                CopyL1ToUb_Fast(workF[0], bL1[SCR_XN_L1_BYTE], static_cast<uint16_t>(kl >> 3u));
                SetFlag<HardEvent::MTE1_V>(0);
            } else {
                DataCopy(workF[0], gSt[x_off_f32], kl);
                SetFlag<HardEvent::MTE2_V>(0);
            }
            for (uint32_t p = 0u; p < pre0; ++p) {
                CopyGmToL1_Fast(bL1[p * PACK_CHUNK], gWBase + static_cast<uint64_t>(p) * PACK_CHUNK, PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
            }
            if (fromL1) { WaitFlag<HardEvent::MTE1_V>(0); } else { WaitFlag<HardEvent::MTE2_V>(0); }
            Abs(workF[4096], workF[0], static_cast<int32_t>(kl));
            PipeBarrier<PIPE_V>();
            ReduceMax(auxF[3008], workF[4096], partialF[0], static_cast<int32_t>(kl), false);
            PipeBarrier<PIPE_ALL>();
            float mx = auxF.GetValue(3008); if (mx < 1e-6f) mx = 1e-6f;
            effScale = mx / 127.0f; cachedXScale = effScale;
            for (uint32_t p = pre0; p < pre1; ++p) {
                CopyGmToL1_Fast(bL1[p * PACK_CHUNK], gWBase + static_cast<uint64_t>(p) * PACK_CHUNK, PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
            }
            Muls(workF[0], workF[0], 1.0f / effScale, static_cast<int32_t>(kl));
            PipeBarrier<PIPE_V>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            VfGrpSum128ToF16(reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr()),
                             reinterpret_cast<__ubuf__ half*>(auxH[AW4_GSUM_AUXH_OFF].GetPhyAddr()), k_spans * 4u);
#endif
            // MANDATORY scalar-visibility fence for gs[r] reads inside VfDrainAW4_S1_F32!
            PipeBarrier<PIPE_ALL>();
        }
        for (uint32_t p = pre1; p < preN; ++p) {
            CopyGmToL1_Fast(bL1[p * PACK_CHUNK], gWBase + static_cast<uint64_t>(p) * PACK_CHUNK, PACK_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        for (uint32_t p = preN; p < RING_N; ++p) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));

        if (!reuse_a) {
            const uint32_t kl = k_spans * 512u;
            LocalTensor<half>   qH = workUb.Get<half>()[8192];
            LocalTensor<int8_t> qU = smUb.Get<int8_t>()[0];
            LocalTensor<int8_t> pU = smUb.Get<int8_t>()[4096];
            Cast(qH, workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(kl));
            PipeBarrier<PIPE_V>();
            Cast(qU, qH, RoundMode::CAST_RINT, static_cast<int32_t>(kl));
            Duplicate(pU, static_cast<int8_t>(0), 8192);
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
            for (uint32_t s = 0u; s < k_spans; ++s) UploadPanel(aL1[s * 8192u], pU, 256u);
            PipeBarrier<PIPE_MTE3>();
            for (uint32_t s = 0u; s < k_spans; ++s) {
                for (uint32_t g = 0u; g < 4u; ++g) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[s * 8192u + g * 2080u].GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ void*>(qU[s * 512u + g * 128u].GetPhyAddr()),
                                      0, 4, 1, 0, 15);
#endif
                }
            }
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            LoadData2DParams lpA{}; lpA.startIndex = 0; lpA.repeatTimes = static_cast<uint8_t>(k_spans * 16u);
            lpA.srcStride = 1; lpA.dstGap = 0; lpA.ifTranspose = false;
            LoadData(aL0, aL1, lpA);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
        }
        const float finalScale = effScale;

        SetFlag<HardEvent::FIX_M>(0);          SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);         SetFlag<HardEvent::V_MTE1>(3);
        SetFlag<HardEvent::MTE3_V>(0);         SetFlag<HardEvent::MTE3_V>(1);

#define AW4S1_FIX(PREV_SPAN) do { \
    uint32_t _si = (PREV_SPAN); uint32_t _pp = _si & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * OUT_ELEMS], cL0[_pp * C_ELEMS], 4u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define AW4S1_VEC(PREV_SPAN) do { \
    uint32_t _si = (PREV_SPAN); uint32_t _pp = _si & 1u; \
    uint32_t _sp = _si % k_spans; uint32_t _nt = _si / k_spans; \
    uint8_t _pe = static_cast<uint8_t>(_pp); uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    __ubuf__ half*  _pb = reinterpret_cast<__ubuf__ half*>(partialH[_pp * OUT_ELEMS].GetPhyAddr()); \
    __ubuf__ half*  _sb = reinterpret_cast<__ubuf__ half*>(smH[_pp * SM_STRIDE].GetPhyAddr()); \
    __ubuf__ half*  _gs = reinterpret_cast<__ubuf__ half*>(auxH[AW4_GSUM_AUXH_OFF + _sp * 4u].GetPhyAddr()); \
    __ubuf__ float* _ac = reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr()); \
    if (_sp == 0u) { \
        VfDrainAW4_S1_F32<0u>(_pb, _sb, _gs, _ac, _ac, finalScale); \
        PipeBarrier<PIPE_V>(); \
        SetFlag<HardEvent::V_MTE1>(_se); \
        set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    } else if (_sp + 1u < k_spans) { \
        VfDrainAW4_S1_F32<1u>(_pb, _sb, _gs, _ac, _ac, finalScale); \
        PipeBarrier<PIPE_V>(); \
        SetFlag<HardEvent::V_MTE1>(_se); \
        set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    } else { \
        uint8_t _ye = static_cast<uint8_t>(_nt & 1u); \
        WaitFlag<HardEvent::MTE3_V>(_ye); \
        VfDrainAW4_S1_F32<2u>(_pb, _sb, _gs, _ac, reinterpret_cast<__ubuf__ float*>(auxF[_ye * 256u].GetPhyAddr()), finalScale); \
        SetFlag<HardEvent::V_MTE1>(_se); \
        set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
        SetFlag<HardEvent::V_MTE3>(_ye); WaitFlag<HardEvent::V_MTE3>(_ye); \
        DataCopy(gSt[y_off_f32 + _nt * N_TILE], auxF[_ye * 256u], N_TILE); \
        SetFlag<HardEvent::MTE3_V>(_ye); \
    } \
} while (0)

        for (uint32_t ch = 0u; ch < total_chunks; ++ch) {
            uint32_t l1pp = ch % RING_N, l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < total_chunks) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * PACK_CHUNK], gWBase + static_cast<uint64_t>(ch + (RING_N - 1u)) * PACK_CHUNK, PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t s = 0u; s < 2u; ++s) {
                uint32_t spanIdx = ch * 2u + s;
                if (spanIdx >= total_spans) break;
                uint32_t sp = spanIdx % k_spans;
                uint32_t pp = spanIdx & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (spanIdx > 0u) { AW4S1_FIX(spanIdx - 1u); }
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_AW4_SM(smH[pp * SM_STRIDE], bL1[l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN]);
                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(pEvt);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (sp * 2u + 0u) * (M * K_BURST)),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + (sp * 2u + 1u) * (M * K_BURST)),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);
                if (spanIdx > 0u) { AW4S1_VEC(spanIdx - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        if (total_spans > 0u) {
            AW4S1_FIX(total_spans - 1u);
            AW4S1_VEC(total_spans - 1u);
        }
#undef AW4S1_FIX
#undef AW4S1_VEC
        WaitFlag<HardEvent::FIX_M>(0);          WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);         WaitFlag<HardEvent::V_MTE1>(3);
        WaitFlag<HardEvent::MTE3_V>(0);         WaitFlag<HardEvent::MTE3_V>(1);
        for (uint8_t e = 0u; e < RING_N; ++e) WaitFlag<HardEvent::MTE1_MTE2>(e);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
    }

    // Fused S=1 QSA Q+K+V in native FlexAda AW4_B128 (RING_N=6: 6*139264 = 835,584 <= 860,160 B).
    __aicore__ __attribute__((noinline)) void GemvFlexW4_B128_QKV_S1(
            uint32_t bank_id, uint32_t qOff, uint32_t kOff, uint32_t vOff,
            uint32_t x_off_f32, uint32_t q_y_off, uint32_t k_y_off, uint32_t v_y_off) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u, PACK_CHUNK = 139264u;
        constexpr uint32_t RING_N = 6u, SM_STRIDE = 2048u, C_ELEMS = M * N_TILE, OUT_ELEMS = 1024u;
        constexpr uint32_t Q_CH = 64u, K_CH = 4u, V_CH = 4u, TOTAL_CH = 72u, TOTAL_SP = 144u;

        GM_ADDR gBase = banks[bank_id];
        LocalTensor<half> auxH = auxUb.Get<half>();
#define AW4QKV_ADDR(CH) (((CH) < Q_CH) ? (gBase + static_cast<uint64_t>(qOff) + static_cast<uint64_t>(CH) * PACK_CHUNK) : \
            (((CH) < Q_CH + K_CH) ? (gBase + static_cast<uint64_t>(kOff) + static_cast<uint64_t>((CH) - Q_CH) * PACK_CHUNK) : \
            (gBase + static_cast<uint64_t>(vOff) + static_cast<uint64_t>((CH) - Q_CH - K_CH) * PACK_CHUNK)))

        LoadFbufOnce(sDiv512);
        DataCopy(workF[0], gSt[x_off_f32], 2048u);
        SetFlag<HardEvent::MTE2_V>(0);
        CopyGmToL1_Fast(bL1[0], AW4QKV_ADDR(0u), PACK_CHUNK);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
        Abs(workF[4096], workF[0], 2048);
        PipeBarrier<PIPE_V>();
        ReduceMax(auxF[3008], workF[4096], partialF[0], 2048, false);
        PipeBarrier<PIPE_ALL>();
        float mx = auxF.GetValue(3008); if (mx < 1e-6f) mx = 1e-6f;
        const float finalScale = mx / 127.0f;
        cachedXScale = finalScale;

        CopyGmToL1_Fast(bL1[PACK_CHUNK], AW4QKV_ADDR(1u), PACK_CHUNK);
        SetFlag<HardEvent::MTE2_MTE1>(1);
        Muls(workF[0], workF[0], 1.0f / finalScale, 2048);
        PipeBarrier<PIPE_V>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        VfGrpSum128ToF16(reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr()),
                         reinterpret_cast<__ubuf__ half*>(auxH[AW4_GSUM_AUXH_OFF].GetPhyAddr()), 16u);
#endif
        // MANDATORY scalar-visibility fence for gs[r] reads inside VfDrainAW4_S1_F32!
        PipeBarrier<PIPE_ALL>();

        for (uint32_t p = 2u; p < (RING_N - 1u); ++p) {
            CopyGmToL1_Fast(bL1[p * PACK_CHUNK], AW4QKV_ADDR(p), PACK_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(RING_N - 1u));

        LocalTensor<half>   qH = workUb.Get<half>()[8192];
        LocalTensor<int8_t> qU = smUb.Get<int8_t>()[0];
        LocalTensor<int8_t> pU = smUb.Get<int8_t>()[4096];
        Cast(qH, workF[0], RoundMode::CAST_RINT, 2048);
        PipeBarrier<PIPE_V>();
        Cast(qU, qH, RoundMode::CAST_RINT, 2048);
        Duplicate(pU, static_cast<int8_t>(0), 8192);
        SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
        for (uint32_t s = 0u; s < 4u; ++s) UploadPanel(aL1[s * 8192u], pU, 256u);
        PipeBarrier<PIPE_MTE3>();
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t g = 0u; g < 4u; ++g) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[s * 8192u + g * 2080u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(qU[s * 512u + g * 128u].GetPhyAddr()),
                                  0, 4, 1, 0, 15);
#endif
            }
        }
        SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
        LoadData2DParams lpA{}; lpA.startIndex = 0; lpA.repeatTimes = 64u; lpA.srcStride = 1; lpA.dstGap = 0; lpA.ifTranspose = false;
        LoadData(aL0, aL1, lpA);
        SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);

        SetFlag<HardEvent::FIX_M>(0);          SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);         SetFlag<HardEvent::V_MTE1>(3);
        SetFlag<HardEvent::MTE3_V>(0);         SetFlag<HardEvent::MTE3_V>(1);

#define AW4QKV_FIX(PREV_SPAN) do { \
    uint32_t _si = (PREV_SPAN); uint32_t _pp = _si & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * OUT_ELEMS], cL0[_pp * C_ELEMS], 4u); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define AW4QKV_VEC(PREV_SPAN) do { \
    uint32_t _si = (PREV_SPAN); uint32_t _pp = _si & 1u; \
    uint32_t _sp = _si & 3u; uint32_t _nt = _si >> 2u; \
    uint8_t _pe = static_cast<uint8_t>(_pp); uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    __ubuf__ half*  _pb = reinterpret_cast<__ubuf__ half*>(partialH[_pp * OUT_ELEMS].GetPhyAddr()); \
    __ubuf__ half*  _sb = reinterpret_cast<__ubuf__ half*>(smH[_pp * SM_STRIDE].GetPhyAddr()); \
    __ubuf__ half*  _gs = reinterpret_cast<__ubuf__ half*>(auxH[AW4_GSUM_AUXH_OFF + _sp * 4u].GetPhyAddr()); \
    __ubuf__ float* _ac = reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr()); \
    if (_sp == 0u) { \
        VfDrainAW4_S1_F32<0u>(_pb, _sb, _gs, _ac, _ac, finalScale); \
        PipeBarrier<PIPE_V>(); \
        SetFlag<HardEvent::V_MTE1>(_se); \
        set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    } else if (_sp < 3u) { \
        VfDrainAW4_S1_F32<1u>(_pb, _sb, _gs, _ac, _ac, finalScale); \
        PipeBarrier<PIPE_V>(); \
        SetFlag<HardEvent::V_MTE1>(_se); \
        set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    } else { \
        uint8_t _ye = static_cast<uint8_t>(_nt & 1u); \
        WaitFlag<HardEvent::MTE3_V>(_ye); \
        VfDrainAW4_S1_F32<2u>(_pb, _sb, _gs, _ac, reinterpret_cast<__ubuf__ float*>(auxF[_ye * 256u].GetPhyAddr()), finalScale); \
        SetFlag<HardEvent::V_MTE1>(_se); \
        set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
        SetFlag<HardEvent::V_MTE3>(_ye); WaitFlag<HardEvent::V_MTE3>(_ye); \
        uint32_t _dstOff = (_nt < 32u) ? (q_y_off + _nt * N_TILE) : ((_nt < 34u) ? (k_y_off + (_nt - 32u) * N_TILE) : (v_y_off + (_nt - 34u) * N_TILE)); \
        DataCopy(gSt[_dstOff], auxF[_ye * 256u], N_TILE); \
        SetFlag<HardEvent::MTE3_V>(_ye); \
    } \
} while (0)

        for (uint32_t ch = 0u; ch < TOTAL_CH; ++ch) {
            uint32_t l1pp = ch % RING_N, l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < TOTAL_CH) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * PACK_CHUNK], AW4QKV_ADDR(ch + (RING_N - 1u)), PACK_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t s = 0u; s < 2u; ++s) {
                uint32_t spanIdx = ch * 2u + s;
                uint32_t sp_loc = spanIdx & 3u;
                uint32_t pp = spanIdx & 1u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (spanIdx > 0u) { AW4QKV_FIX(spanIdx - 1u); }
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * PACK_CHUNK + (s * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_AW4_SM(smH[pp * SM_STRIDE], bL1[l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN]);
                SetFlag<HardEvent::MTE1_V>(sEvt);
                SetFlag<HardEvent::MTE1_M>(1);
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
                if (spanIdx > 0u) { AW4QKV_VEC(spanIdx - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        AW4QKV_FIX(TOTAL_SP - 1u);
        AW4QKV_VEC(TOTAL_SP - 1u);
#undef AW4QKV_FIX
#undef AW4QKV_VEC
#undef AW4QKV_ADDR
        WaitFlag<HardEvent::FIX_M>(0);          WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);         WaitFlag<HardEvent::V_MTE1>(3);
        WaitFlag<HardEvent::MTE3_V>(0);         WaitFlag<HardEvent::MTE3_V>(1);
        for (uint8_t e = 0u; e < RING_N; ++e) WaitFlag<HardEvent::MTE1_MTE2>(e);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
    }

    // SymW4_B128 QKV fallback (TOC v6 backward compatibility).
    __aicore__ __attribute__((noinline)) void GemvSymW4_B128_QKV_S1(
            uint32_t bank_id, uint32_t qOff, uint32_t kOff, uint32_t vOff,
            uint32_t x_off_f32, uint32_t q_y_off, uint32_t k_y_off, uint32_t v_y_off) {
        GemvSymW4_B128_S1(bank_id, qOff, 32u, 4u, x_off_f32, q_y_off, 0u, false);
        GemvSymW4_B128_S1(bank_id, kOff,  2u, 4u, x_off_f32, k_y_off, 0u, true);
        GemvSymW4_B128_S1(bank_id, vOff,  2u, 4u, x_off_f32, v_y_off, 0u, true);
    }

    __aicore__ inline void GemvQuant(uint32_t fmt, uint32_t bank_id, uint32_t w_byte_off,
                                     uint32_t N, uint32_t K, uint32_t x_off_f32, uint32_t y_off_f32,
                                     uint32_t mode_out = 0u, float weight_acc = 1.0f, bool reuse_a = false,
                                     int32_t* best_id_out = nullptr, float* best_val_out = nullptr) {
        uint32_t n_tiles = N >> 8u;
        if (fmt == 7u) {
            GemvSymW4_B128(bank_id, w_byte_off, n_tiles, K >> 9u, x_off_f32, y_off_f32, mode_out, weight_acc, reuse_a, best_id_out, best_val_out);
        } else if (fmt == 9u) {
            if (mode_out == 0u && weight_acc == 1.0f && (K >> 9u) <= 8u) {
                GemvFlexW4_B128_S1(bank_id, w_byte_off, n_tiles, K >> 9u, x_off_f32, y_off_f32, reuse_a);
            } else {
                GemvFlexW4_B128(bank_id, w_byte_off, n_tiles, K >> 9u, x_off_f32, y_off_f32, mode_out, weight_acc, reuse_a, best_id_out, best_val_out);
            }
        } else {
            GemvW8_G256_Batch(bank_id, w_byte_off, n_tiles, K >> 9u, x_off_f32, K, y_off_f32, N, 1u, reuse_a, mode_out, weight_acc);
        }
    }
