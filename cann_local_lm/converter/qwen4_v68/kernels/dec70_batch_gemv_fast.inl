    //   - Leaves bLoL1[0..S*8192) + bCachedXScales[0..S-1] populated when k_spans<=4 for RunBaCubeFp16_FastFromL1!
    __aicore__ __attribute__((noinline)) void GemvSymW4_B128_Batch_Dual8_Fast(
            uint32_t bank_id, uint32_t w_byte_off, uint32_t n_tiles, uint32_t k_spans,
            uint32_t xBase, uint32_t xStride, uint32_t yBase, uint32_t yStride,
            uint32_t S, bool reuse_a = false, uint32_t mode_out = 0u,
            int32_t* best_tok_out = nullptr, float* best_val_out = nullptr, uint32_t replay = 0u) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 256u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, SC_SPAN = 2048u, PACK_CHUNK = 135168u;
        constexpr uint32_t C_ELEMS = M * N_TILE, OUT_ELEMS = 4096u;
        const uint32_t S0 = 4u, S1 = S - 4u;
        const bool aAllInL0 = (k_spans <= 4u);
        // Only direct QSA AO arrives externally packed as two four-token panels.
        // QSA Q/K/V reuse the same paired K2048 panel; K4096 now fits in 64 KiB too.
        const bool paired = aAllInL0 || !reuse_a;
        const uint32_t RING_N = aAllInL0 ? 6u : 5u;
        constexpr uint32_t A_SUB1_L1 = 675840u;
        const uint32_t total_spans  = n_tiles * k_spans;
        const uint32_t total_chunks = total_spans >> 1u;
        const uint32_t preN = (total_chunks < (RING_N - 1u)) ? total_chunks : (RING_N - 1u);
        GM_ADDR gWBase = banks[bank_id] + w_byte_off;
        LoadFbufOnce(sDiv512);

        SetFlag<HardEvent::FIX_M>(0);    SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2);   SetFlag<HardEvent::V_MTE1>(3);
        SetFlag<HardEvent::MTE3_V>(0);   SetFlag<HardEvent::MTE3_V>(1);

        // 1) X-FIRST L1 STAGING + OVERLAPPED WEIGHT PREFETCH + 3-PIPE PING-PONG QUANT!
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
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
                for (uint32_t s = 0; s < k_spans; ++s) {
                    UploadPanel(aL1[s * 8192u], pU, 256u);
                }
                PipeBarrier<PIPE_MTE3>();
            }
            WaitFlag<HardEvent::MTE2_MTE1>(7);

            // Pass 1: Pipelined 1-VF MaxAbs across ALL S tokens -> ONE single pipeline fence!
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
            SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
            for (uint32_t t = 0; t < S; ++t) {
                float mx = auxF.GetValue(3008u + t * 8u);
                if (mx < 1e-6f) mx = 1e-6f;
                bCachedXScales[t] = mx / 127.0f;
            }

            // Pass 2: 3-Pipe Overlapped Ping-Pong Quant + Scatter (MTE1 || PIPE_V || MTE3!)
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

        if (mode_out == 3u) {
            Duplicate(hF[0], -1e30f, 128);
            PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t t = 0; t < 8u; ++t) {
                Duplicate(hF[t * 64u], bCachedXScales[t], 64);
            }
            PipeBarrier<PIPE_V>();
        }

        LoadData2DParams lpA64{}; lpA64.startIndex = 0; lpA64.repeatTimes = 64u; lpA64.srcStride = 1; lpA64.dstGap = 0; lpA64.ifTranspose = false;

#define V67B_FUSED_SUB_VF(PB_PTR, SB_PTR, AUX_PTR, OUT_PTR, HF_PTR, IS_FIRST, IS_LAST, MODE_OUT, NT_EXPR) do { \
    __ubuf__ half*  _pb  = (PB_PTR); \
    __ubuf__ half*  _sb  = (SB_PTR); \
    __ubuf__ float* _aux = (AUX_PTR); \
    __ubuf__ float* _out = (OUT_PTR); \
    __ubuf__ float* _hf  = (HF_PTR); \
    if (!(IS_LAST)) { \
        if (IS_FIRST) { \
            VfInitLogits(_pb, _sb, _aux); \
        } else { \
            VfAccLogits(_pb, _sb, _aux); \
        } \
    } else { \
        VfStoreLogits(_pb, _sb, _aux, _hf, _out); \
    } \
} while (0)

#define V67B_SUB1_FIX() do { \
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID1); \
    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1); \
    FixL0cToUb_Direct(partialH[OUT_ELEMS], cL0[C_ELEMS], 16u); \
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID1); \
    set_flag(PIPE_FIX, PIPE_V, EVENT_ID1); \
    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID1); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define V67B_SUB1_VEC(PREV_SPAN) do { \
    uint32_t _spIdx = (PREV_SPAN); uint32_t _spPP = _spIdx & 1u; \
    uint32_t _sp = _spIdx % k_spans; uint32_t _nt = _spIdx / k_spans; \
    uint8_t _se = static_cast<uint8_t>(2u + _spPP); \
    bool _isLast = (_sp == k_spans - 1u); \
    if (_isLast && mode_out == 0u) { WaitFlag<HardEvent::MTE3_V>(1); } \
    V67B_FUSED_SUB_VF( \
        reinterpret_cast<__ubuf__ half*>(partialH[OUT_ELEMS].GetPhyAddr()), \
        reinterpret_cast<__ubuf__ half*>(smH[_spPP * 1024u].GetPhyAddr()), \
        reinterpret_cast<__ubuf__ float*>(auxF[1024].GetPhyAddr()), \
        reinterpret_cast<__ubuf__ float*>(workF[2048].GetPhyAddr()), \
        reinterpret_cast<__ubuf__ float*>(hF[(mode_out == 0u) ? 256u : 64u].GetPhyAddr()), \
        (_sp == 0u), _isLast, mode_out, _nt); \
    SetFlag<HardEvent::V_MTE1>(_se); \
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID1); \
    if (_isLast && mode_out == 0u) { \
        SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1); \
        StoreDualRows(workF[2048u], 4u, S1, _nt, yBase, yStride, replay); \
        SetFlag<HardEvent::MTE3_V>(1); \
    } \
} while (0)

#define V67B_SUB0_FIX() do { \
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0); \
    wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); \
    FixL0cToUb_Direct(partialH[0], cL0[0], 16u); \
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0); \
    set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); \
    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define V67B_SUB0_VEC(CUR_SPAN) do { \
    uint32_t _spIdx = (CUR_SPAN); uint32_t _spPP = _spIdx & 1u; \
    uint32_t _sp = _spIdx % k_spans; uint32_t _nt = _spIdx / k_spans; \
    uint8_t _se = static_cast<uint8_t>(2u + _spPP); \
    bool _isLast = (_sp == k_spans - 1u); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    if (_isLast && mode_out == 0u) { WaitFlag<HardEvent::MTE3_V>(0); } \
    V67B_FUSED_SUB_VF( \
        reinterpret_cast<__ubuf__ half*>(partialH[0].GetPhyAddr()), \
        reinterpret_cast<__ubuf__ half*>(smH[_spPP * 1024u].GetPhyAddr()), \
        reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr()), \
        reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr()), \
        reinterpret_cast<__ubuf__ float*>(hF[0].GetPhyAddr()), \
        (_sp == 0u), _isLast, mode_out, _nt); \
    set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); \
    if (_isLast && mode_out == 0u) { \
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0); \
        StoreDualRows(workF[0], 0u, S0, _nt, yBase, yStride, replay); \
        SetFlag<HardEvent::MTE3_V>(0); \
    } \
} while (0)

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
                bool hasPrev1 = (spanIdx > 0u);
                bool hasNext  = (spanIdx + 1u < total_spans);
                uint32_t nextCh = (spanIdx + 1u) >> 1u;
                uint32_t nextS  = (spanIdx + 1u) & 1u;
                uint32_t l1next = nextCh % RING_N;

                if (paired) {
                    // UB: partial[0..16 KiB), scales[16..20 KiB), second partial
                    // [20..36 KiB) in retired quant scratch. One VF owns both pairs.
                    auto part = spPP ? smH[2048u] : partialH[0];
                    const event_t ev = spPP ? EVENT_ID1 : EVENT_ID0;
                    LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                    SetFlag<HardEvent::MTE1_M>(1);
                    WaitFlag<HardEvent::V_MTE1>(sEvt);
                    CopyL1ToUb_Fast(smH[spPP * 1024u], bL1Half[(l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN) / 2u], 64u);
                    // FIX0 must also wait for this span's scale DMA: the V->FIX
                    // release below only protects the previous owner of part.
                    set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID3);
                    if (s == 1u) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));

                    WaitFlag<HardEvent::FIX_M>(0);
                    WaitFlag<HardEvent::MTE1_M>(0);
                    mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()),
                             reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + sp * 8192u),
                             reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                             0, M, K_BURST, N_TILE, 0, false, false, true);
                    SetFlag<HardEvent::M_FIX>(0);
                    WaitFlag<HardEvent::FIX_M>(1);
                    WaitFlag<HardEvent::MTE1_M>(1);
                    mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + C_ELEMS,
                             reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + sp * 8192u + 4096u),
                             reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                             0, M, K_BURST, N_TILE, 0, false, false, true);
                    SetFlag<HardEvent::M_FIX>(1);

                    wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID3);
                    wait_flag(PIPE_V, PIPE_FIX, ev);
                    WaitFlag<HardEvent::M_FIX>(0);
                    FixL0cToUb_Direct(part, cL0[0], 16u);
                    SetFlag<HardEvent::FIX_M>(0);
                    set_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                    wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
                    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
                    // B0 is retired; reload it in parallel with FIX1, not after the VF.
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

                    auto pb = reinterpret_cast<__ubuf__ half*>(part.GetPhyAddr());
                    auto sb = reinterpret_cast<__ubuf__ half*>(smH[spPP * 1024u].GetPhyAddr());
                    auto ax = reinterpret_cast<__ubuf__ float*>(auxF.GetPhyAddr());
                    auto hf = reinterpret_cast<__ubuf__ float*>(hF.GetPhyAddr());
                    auto out = reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr());
                    const uint32_t nt = spanIdx / k_spans;
                    if (sp == 0u) VfPairedLogits<0u>(pb, sb, ax, hf, out);
                    else if (sp + 1u < k_spans) VfPairedLogits<1u>(pb, sb, ax, hf, out);
                    else if (mode_out == 3u) VfAccArgMaxLogits(pb, sb, ax, hf, static_cast<float>(nt * 256u));
                    else {
                        WaitFlag<HardEvent::MTE3_V>(0);
                        VfPairedLogits<2u>(pb, sb, ax, hf, out);
                        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                        StoreDualRows(workF[0], 0u, S, nt, yBase, yStride, replay);
                        SetFlag<HardEvent::MTE3_V>(0);
                    }
                    SetFlag<HardEvent::V_MTE1>(sEvt);
                    set_flag(PIPE_V, PIPE_FIX, ev);
                    continue;
                }

                if (hasPrev1) { V67B_SUB1_FIX(); }

                if (!aAllInL0 && ((sp & 3u) == 0u)) {
                    uint32_t halfOff = (sp >> 2u) * 32768u;
                    LoadData(aL0[0],      aL1[halfOff],             lpA64);
                    LoadData(aL0[32768u], bL1[A_SUB1_L1 + halfOff], lpA64);
                    SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
                }

                uint64_t a0Base = static_cast<uint64_t>(sp & 3u) * 8192ULL;
                uint64_t a1Base = 32768ULL + a0Base;
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * PACK_CHUNK + (s * 2u + 1u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[spPP * 1024u], bL1Half[(l1pp * PACK_CHUNK + W_BYTES + s * SC_SPAN) / 2u], 64u);
                SetFlag<HardEvent::MTE1_V>(sEvt);
                if (s == 1u) { SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp)); }

                WaitFlag<HardEvent::FIX_M>(0);
                WaitFlag<HardEvent::FIX_M>(1);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()),
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + a0Base),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr()),
                         0, M, K_BURST, N_TILE, 0, false, false, true);
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + a1Base),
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
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad_s8s4(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + C_ELEMS,
                         reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + a1Base + 4096ULL),
                         reinterpret_cast<__cb__ void*>(bL0.GetPhyAddr() + B_BYTES),
                         0, M, K_BURST, N_TILE, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(1);

                if (hasPrev1) { V67B_SUB1_VEC(spanIdx - 1u); }

                V67B_SUB0_FIX();

                if (hasNext) {
                    if (nextS == 0u) { WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1next)); }
                    LoadL1ToL0B_32K(bL0[0], bL1[l1next * PACK_CHUNK + (nextS * 2u + 0u) * B_BYTES]);
                    SetFlag<HardEvent::MTE1_M>(0);
                }

                V67B_SUB0_VEC(spanIdx);
            }
        }
        if (!paired && total_spans > 0u) { V67B_SUB1_FIX(); V67B_SUB1_VEC(total_spans - 1u); }
#undef V67B_FUSED_SUB_VF
#undef V67B_SUB1_FIX
#undef V67B_SUB1_VEC
#undef V67B_SUB0_FIX
#undef V67B_SUB0_VEC

        WaitFlag<HardEvent::FIX_M>(0);    WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);   WaitFlag<HardEvent::V_MTE1>(3);
        WaitFlag<HardEvent::MTE3_V>(0);   WaitFlag<HardEvent::MTE3_V>(1);
        for (uint8_t _e = 0; _e < RING_N; ++_e) WaitFlag<HardEvent::MTE1_MTE2>(_e);
        if (mode_out == 3u) {
            PipeBarrier<PIPE_ALL>();
            if (best_tok_out && best_val_out) {
                for (uint32_t t = 0; t < S; ++t) {
                    best_val_out[t] = hF.GetValue(t * 16u) * bCachedXScales[t];
                    best_tok_out[t] = static_cast<int32_t>(hF.GetValue(t * 16u + 8u));
                }
            }
        } else {
            SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
    }
    __aicore__ inline void GemvSymW4_B128_Batch(
            uint32_t bank_id, uint32_t w_byte_off, uint32_t n_tiles, uint32_t k_spans,
            uint32_t xBase, uint32_t xStride, uint32_t yBase, uint32_t yStride,
            uint32_t S, bool reuse_a = false, uint32_t mode_out = 0u) {
        if (S > 4u) {
                if (k_spans <= 8u && mode_out == 0u) {
                    GemvSymW4_B128_Batch_Dual8_Fast(bank_id, w_byte_off, n_tiles, k_spans, xBase, xStride, yBase, yStride, S, reuse_a, 0u);
                    return;
                }
            GemvSymW4_B128_Batch_Dual8(bank_id, w_byte_off, n_tiles, k_spans, xBase, xStride, yBase, yStride, S, reuse_a, mode_out);
        } else {
            GemvSymW4_B128_Batch_Sub4(bank_id, w_byte_off, n_tiles, k_spans, xBase, xStride, yBase, yStride, S, reuse_a, mode_out);
        }
    }
