    __aicore__ __attribute__((noinline)) void RunQsaFlashCubeFp16(
            uint32_t stOff, uint32_t startPos, uint32_t maxCtx, uint32_t S, bool isSingleMode,
            uint32_t sparseSelChunks = 0u, uint32_t sparseSafeEnd = 0u,
            bool qGatePrepacked = false, uint32_t directAoFmt = 0u) {
        const uint32_t kBaseH  = stOff * 2u;
        const uint32_t vBaseH  = stOff * 2u + maxCtx * 512u;
        const uint32_t endLen  = startPos + S;
        const bool isSparse    = (sparseSelChunks > 0u);
        const uint32_t tailLen = isSparse ? (endLen - sparseSafeEnd) : 0u;
        const uint32_t M_TILES = (S + 1u) >> 1u; // 1..4
        const uint32_t M_TOT   = M_TILES * 16u;  // 16, 32, 48, 64
        LocalTensor<uint16_t> runStartU16 = auxUb.Get<uint16_t>()[2688];
        LocalTensor<uint8_t>  runRowsU8   = auxUb.Get<uint8_t>()[6656];
        LocalTensor<uint16_t> chunkOffU16 = auxUb.Get<uint16_t>()[3648];
        uint32_t lastChRows = 0u;
        if (isSparse) {
            uint32_t r0 = static_cast<uint32_t>(chunkOffU16.GetValue(sparseSelChunks - 1u));
            uint32_t r1 = static_cast<uint32_t>(chunkOffU16.GetValue(sparseSelChunks));
            for (uint32_t r = r0; r < r1; ++r) lastChRows += static_cast<uint32_t>(runRowsU8.GetValue(r));
        }
        const bool foldTail    = (isSparse && tailLen > 0u && lastChRows + tailLen <= 128u);
        const uint32_t nChunks = (!isSparse) ? ((endLen + 127u) >> 7u)
                                             : (foldTail ? sparseSelChunks : (sparseSelChunks + ((tailLen > 0u) ? 1u : 0u)));
        // bBufL1 layout (840 KiB): [0..256K) K pp0/1, [256K..512K) V pp0/1, [512K..544K) dO = PV staging!
        constexpr uint32_t DO_L1_BASE_H = 262144u; // 524,288 B (512B aligned, +32 KiB = 557,056 <= 860,160 B!)

        LocalTensor<half>  aL1H   = aBufL1.Get<half>();
        LocalTensor<half>  bLoL1H = bLoBufL1.Get<half>();
        LocalTensor<half>  aL0H   = aBufL0.Get<half>();
        LocalTensor<half>  bL0H   = bBufL0.Get<half>();
        LocalTensor<half>  cL0H   = cBufL0.Get<half>();
        LocalTensor<half>  workH  = workUb.Get<half>();
        LocalTensor<half>  hH     = hUb.Get<half>();
        LocalTensor<half>  auxH   = auxUb.Get<half>();

        // 1) Pre-scale Q by 1/sqrt(256)=0.0625f, cast to FP16, pack FRACTAL_ZZ -> aL1H[kh*16384 + mt*4096]
        if (isSingleMode) {
            // workF[0..4095] = Q[16,256], workF[4096..8191] = Gate[16,256]; NEVER touch hUb!
            DataCopy(gSt[SCR_GHEAD], workF[4096], 4096u);
            PipeBarrier<PIPE_ALL>();
            Muls(workF[0], workF[0], 0.0625f, 4096);
            PipeBarrier<PIPE_V>();
            Cast(partialH[0], workF[0], RoundMode::CAST_NONE, 4096);
            PipeBarrier<PIPE_V>();
            for (uint32_t kh = 0; kh < 2u; ++kh) {
                Duplicate(smH[0], static_cast<half>(0.0f), 4096);
                PipeBarrier<PIPE_V>();
                __ubuf__ half* _qRow = reinterpret_cast<__ubuf__ half*>(partialH[kh * 2048u].GetPhyAddr());
                __ubuf__ half* _qZz  = reinterpret_cast<__ubuf__ half*>(smH[0].GetPhyAddr());
                __VEC_SCOPE__ {
                    uint32_t cnt16 = 16u; Reg::MaskReg m16 = Reg::UpdateMask<half>(cnt16);
                    Reg::RegTensor<half> v;
                    #pragma nounroll
                    for (uint32_t m0 = 0; m0 < 8u; ++m0) {
                        #pragma nounroll
                        for (uint32_t d1 = 0; d1 < 16u; ++d1) {
                            Reg::LoadAlign(v, _qRow + m0 * 256u + d1 * 16u);
                            Reg::StoreAlign(_qZz + (d1 * 16u + m0) * 16u, v, m16);
                        }
                    }
                }
                PipeBarrier<PIPE_ALL>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1H[kh * 16384u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(smH[0].GetPhyAddr()), 0, 1, 256u, 0, 0);
#endif
                PipeBarrier<PIPE_ALL>();
            }
        } else if (!qGatePrepacked) {
            for (uint32_t mt = 0; mt < M_TILES; ++mt) {
                uint32_t t0 = mt * 2u, t1 = mt * 2u + 1u;
                bool hasT1 = (t1 < S);
                DataCopy(workF[0], gSt[SCR_B_QKVZ + t0 * 12288u], 4096u);
                if (hasT1) DataCopy(workF[4096], gSt[SCR_B_QKVZ + t1 * 12288u], 4096u);
                PipeBarrier<PIPE_ALL>();
                Muls(workF[0], workF[0], 0.0625f, hasT1 ? 8192 : 4096);
                PipeBarrier<PIPE_V>();
                for (uint32_t kh = 0; kh < 2u; ++kh) {
                    Cast(partialH[0], workF[kh * 2048u], RoundMode::CAST_NONE, 2048);
                    if (hasT1) Cast(partialH[2048], workF[4096u + kh * 2048u], RoundMode::CAST_NONE, 2048);
                    else       Duplicate(smH[0], static_cast<half>(0.0f), 4096);
                    PipeBarrier<PIPE_V>();
                    __ubuf__ half* _qRow = reinterpret_cast<__ubuf__ half*>(partialH[0].GetPhyAddr());
                    __ubuf__ half* _qZz  = reinterpret_cast<__ubuf__ half*>(smH[0].GetPhyAddr());
                    if (hasT1) {
                        __VEC_SCOPE__ {
                            uint32_t cnt16 = 16u; Reg::MaskReg m16 = Reg::UpdateMask<half>(cnt16);
                            Reg::RegTensor<half> v;
                            #pragma nounroll
                            for (uint32_t m0 = 0; m0 < 16u; ++m0) {
                                #pragma nounroll
                                for (uint32_t d1 = 0; d1 < 16u; ++d1) {
                                    Reg::LoadAlign(v, _qRow + m0 * 256u + d1 * 16u);
                                    Reg::StoreAlign(_qZz + (d1 * 16u + m0) * 16u, v, m16);
                                }
                            }
                        }
                    } else {
                        __VEC_SCOPE__ {
                            uint32_t cnt16 = 16u; Reg::MaskReg m16 = Reg::UpdateMask<half>(cnt16);
                            Reg::RegTensor<half> v;
                            #pragma nounroll
                            for (uint32_t m0 = 0; m0 < 8u; ++m0) {
                                #pragma nounroll
                                for (uint32_t d1 = 0; d1 < 16u; ++d1) {
                                    Reg::LoadAlign(v, _qRow + m0 * 256u + d1 * 16u);
                                    Reg::StoreAlign(_qZz + (d1 * 16u + m0) * 16u, v, m16);
                                }
                            }
                        }
                    }
                    PipeBarrier<PIPE_ALL>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1H[kh * 16384u + mt * 4096u].GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ void*>(smH[0].GetPhyAddr()), 0, 1, 256u, 0, 0);
#endif
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }

        LoadData2DParams lpQ{};  lpQ.startIndex  = 0; lpQ.repeatTimes  = static_cast<uint8_t>(M_TILES * 16u); lpQ.srcStride  = 1; lpQ.dstGap  = 0; lpQ.ifTranspose  = false;
        LoadData2DParams lpPm{}; lpPm.startIndex = 0; lpPm.repeatTimes = 8u;                                  lpPm.srcStride = static_cast<uint16_t>(M_TILES); lpPm.dstGap = 0; lpPm.ifTranspose = false;
        if (M_TILES <= 2u) {
            LoadData(aL0H[0],               aL1H[0],     lpQ);
            LoadData(aL0H[M_TILES * 4096u], aL1H[16384], lpQ);
        }

        // 2) Init running FlashAttention state (100% UB-resident in auxUb + hUb/workUb -> ZERO O_acc L1<->UB!)
        //    auxF[0..127]:    qMx[kh=0..1][0..63]   (init -1e30f)
        //    auxF[128..255]:  qSum[kh=0..1][0..63]  (init 0.0f)
        //    auxF[256..319]:  bmF[0..63]
        //    auxF[320..383]:  alphaF[0..63]
        //    auxF[384..447]:  betaF[0..63]
        //    auxF[448..511]:  negBmF[0..63]
        //    auxF[512..575]:  rowSumF[0..63]
        //    auxF[576..639]:  woF[0..63]
        //    auxF[640..703]:  wnF[0..63]
        //    auxH[1536..1599]: negBmH[0..63]
        //    auxH[1600..1663]: woH[0..63]
        //    auxH[1664..1727]: wnH[0..63]
        //    auxH[1792..1919]: causalRampH[0..127] = [0..127]
        //    auxH[1920..2047]: smRedH[0..127]
        Duplicate(auxF[0],   -1e30f, 128);
        Duplicate(auxF[128],  0.0f,  128);
        if (S == 1u) {
            Duplicate(workF[4096], 0.0f, 4096);
        }
        PipeBarrier<PIPE_ALL>();
        // Precompute FP16 causal ramp [0, 1, ..., 127] ONCE before the chunk loop
        for (uint32_t j = 0; j < 128u; ++j) {
            auxH.SetValue(1792u + j, static_cast<half>(static_cast<float>(j)));
        }
        PipeBarrier<PIPE_ALL>();
        // P8v4: Zero partial final K/V slot when nChunks <= 2 && endLen % 128 != 0 (prevents 0.0h * NaN in Cube Mmad!)
        if (nChunks <= 2u && (endLen & 127u) != 0u) {
            Duplicate(smF[0], 0.0f, 4096);
            PipeBarrier<PIPE_ALL>();
            uint32_t lastSlot = (nChunks - 1u) & 1u;
            for (uint32_t zi = 0; zi < 8u; ++zi) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1Half[lastSlot * 65536u + zi * 8192u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(smF[0].GetPhyAddr()), 0, 1, 512u, 0, 0);
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1Half[131072u + lastSlot * 65536u + zi * 8192u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(smF[0].GetPhyAddr()), 0, 1, 512u, 0, 0);
#endif
            }
        }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        set_loop3_para(1ULL);
        set_fmatrix_b(static_cast<uint64_t>(128u) | (1ULL << 16));
#endif
        PipeBarrier<PIPE_ALL>();

#define LOAD_K_CHUNK_ND2NZ(SLOT, CH_IDX) do { \
    uint32_t _chI = (CH_IDX); uint32_t _sl = (SLOT); \
    if (!isSparse) { \
        uint32_t _cs = _chI * 128u; \
        uint16_t _cl = static_cast<uint16_t>((endLen - _cs < 128u) ? (endLen - _cs) : 128u); \
        copy_gm_to_cbuf_multi_nd2nz_b16( \
            reinterpret_cast<__cbuf__ half*>(bL1Half[_sl * 65536u].GetPhyAddr()), \
            reinterpret_cast<__gm__   half*>(state_gm + static_cast<uint64_t>(kBaseH + _cs * 512u) * 2ULL), \
            0, 1u, _cl, 512u, 0u, 512u, 128u, 1u, 0u); \
    } else if (_chI == sparseSelChunks) { \
        copy_gm_to_cbuf_multi_nd2nz_b16( \
            reinterpret_cast<__cbuf__ half*>(bL1Half[_sl * 65536u].GetPhyAddr()), \
            reinterpret_cast<__gm__   half*>(state_gm + static_cast<uint64_t>(kBaseH + sparseSafeEnd * 512u) * 2ULL), \
            0, 1u, static_cast<uint16_t>(tailLen), 512u, 0u, 512u, 128u, 1u, 0u); \
    } else { \
        uint32_t _r0 = static_cast<uint32_t>(chunkOffU16.GetValue(_chI)); \
        uint32_t _r1 = static_cast<uint32_t>(chunkOffU16.GetValue(_chI + 1u)); \
        uint32_t _ro = 0u; \
        for (uint32_t _r = _r0; _r < _r1; ++_r) { \
            uint32_t _bSt = static_cast<uint32_t>(runStartU16.GetValue(_r)); \
            uint16_t _nr  = static_cast<uint16_t>(runRowsU8.GetValue(_r)); \
            copy_gm_to_cbuf_multi_nd2nz_b16( \
                reinterpret_cast<__cbuf__ half*>(bL1Half[_sl * 65536u + _ro * 16u].GetPhyAddr()), \
                reinterpret_cast<__gm__   half*>(state_gm + static_cast<uint64_t>(kBaseH + _bSt * 2048u) * 2ULL), \
                0, 1u, _nr, 512u, 0u, 512u, 128u, 1u, 0u); \
            _ro += _nr; \
        } \
        if (foldTail && _chI + 1u == sparseSelChunks) { \
            copy_gm_to_cbuf_multi_nd2nz_b16( \
                reinterpret_cast<__cbuf__ half*>(bL1Half[_sl * 65536u + _ro * 16u].GetPhyAddr()), \
                reinterpret_cast<__gm__   half*>(state_gm + static_cast<uint64_t>(kBaseH + sparseSafeEnd * 512u) * 2ULL), \
                0, 1u, static_cast<uint16_t>(tailLen), 512u, 0u, 512u, 128u, 1u, 0u); \
        } \
    } \
} while (0)

#define LOAD_V_CHUNK_ND2NZ(SLOT, CH_IDX) do { \
    uint32_t _chI = (CH_IDX); uint32_t _sl = (SLOT); \
    if (!isSparse) { \
        uint32_t _cs = _chI * 128u; \
        uint16_t _cl = static_cast<uint16_t>((endLen - _cs < 128u) ? (endLen - _cs) : 128u); \
        copy_gm_to_cbuf_multi_nd2nz_b16( \
            reinterpret_cast<__cbuf__ half*>(bL1Half[131072u + _sl * 65536u].GetPhyAddr()), \
            reinterpret_cast<__gm__   half*>(state_gm + static_cast<uint64_t>(vBaseH + _cs * 512u) * 2ULL), \
            0, 1u, _cl, 512u, 0u, 512u, 128u, 1u, 0u); \
    } else if (_chI == sparseSelChunks) { \
        copy_gm_to_cbuf_multi_nd2nz_b16( \
            reinterpret_cast<__cbuf__ half*>(bL1Half[131072u + _sl * 65536u].GetPhyAddr()), \
            reinterpret_cast<__gm__   half*>(state_gm + static_cast<uint64_t>(vBaseH + sparseSafeEnd * 512u) * 2ULL), \
            0, 1u, static_cast<uint16_t>(tailLen), 512u, 0u, 512u, 128u, 1u, 0u); \
    } else { \
        uint32_t _r0 = static_cast<uint32_t>(chunkOffU16.GetValue(_chI)); \
        uint32_t _r1 = static_cast<uint32_t>(chunkOffU16.GetValue(_chI + 1u)); \
        uint32_t _ro = 0u; \
        for (uint32_t _r = _r0; _r < _r1; ++_r) { \
            uint32_t _bSt = static_cast<uint32_t>(runStartU16.GetValue(_r)); \
            uint16_t _nr  = static_cast<uint16_t>(runRowsU8.GetValue(_r)); \
            copy_gm_to_cbuf_multi_nd2nz_b16( \
                reinterpret_cast<__cbuf__ half*>(bL1Half[131072u + _sl * 65536u + _ro * 16u].GetPhyAddr()), \
                reinterpret_cast<__gm__   half*>(state_gm + static_cast<uint64_t>(vBaseH + _bSt * 2048u) * 2ULL), \
                0, 1u, _nr, 512u, 0u, 512u, 128u, 1u, 0u); \
            _ro += _nr; \
        } \
        if (foldTail && _chI + 1u == sparseSelChunks) { \
            copy_gm_to_cbuf_multi_nd2nz_b16( \
                reinterpret_cast<__cbuf__ half*>(bL1Half[131072u + _sl * 65536u + _ro * 16u].GetPhyAddr()), \
                reinterpret_cast<__gm__   half*>(state_gm + static_cast<uint64_t>(vBaseH + sparseSafeEnd * 512u) * 2ULL), \
                0, 1u, static_cast<uint16_t>(tailLen), 512u, 0u, 512u, 128u, 1u, 0u); \
        } \
    } \
} while (0)

#define LOAD_KV_CHUNK_ND2NZ(SLOT, CH_IDX) do { \
    LOAD_K_CHUNK_ND2NZ(SLOT, CH_IDX); \
    LOAD_V_CHUNK_ND2NZ(SLOT, CH_IDX); \
} while (0)

#define LAUNCH_QSA_QK(PP_SLOT, KH_IDX) do {     uint32_t _khQ = (KH_IDX);     uint32_t _qL0 = 0u;     if (M_TILES <= 2u) { _qL0 = _khQ * M_TILES * 4096u; }     else               { LoadData(aL0H[0], aL1H[_khQ * 16384u], lpQ); }     load_cbuf_to_cb(         reinterpret_cast<__cb__ half*>(bL0H[0].GetPhyAddr()),         reinterpret_cast<__cbuf__ half*>(bL1Half[(PP_SLOT) * 65536u + _khQ * 32768u].GetPhyAddr()),         0, 128u, 1u, 0u, 0u, inc);     SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);     Mmad(cL0H[0], aL0H[_qL0], bL0H[0], mmS);     SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);     copy_matrix_cc_to_cbuf(         reinterpret_cast<__cbuf__ half*>(outL1[0].GetPhyAddr()),         reinterpret_cast<__cc__ half*>(cL0H[0].GetPhyAddr()),         0, 128u, static_cast<uint16_t>(M_TOT), 128u, static_cast<uint16_t>(M_TOT),         0, 0, 0ULL, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);     SetFlag<HardEvent::FIX_MTE1>(0);     SetFlag<HardEvent::FIX_M>(0); } while (0)

        MmadParams mmS{};   mmS.m   = M_TOT; mmS.k   = 256u; mmS.n   = 128u; mmS.cmatrixInitVal   = true;
        MmadParams mmO{};   mmO.m   = M_TOT; mmO.k   = 128u; mmO.n   = 256u; mmO.cmatrixInitVal   = true;
        MmadParams mmO32{}; mmO32.m = 32u;   mmO32.k = 128u; mmO32.n = 256u; mmO32.cmatrixInitVal = true;

        // Prime ping-pong K/V slots 0 & 1 and launch initial QK(c=0, kh=0)
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        LOAD_KV_CHUNK_ND2NZ(0u, 0u);
#endif
        SetFlag<HardEvent::MTE2_MTE1>(0);
        if (nChunks > 1u) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            LOAD_KV_CHUNK_ND2NZ(1u, 1u);
#endif
            SetFlag<HardEvent::MTE2_MTE1>(1);
        }
        SetFlag<HardEvent::V_MTE1>(1);
        SetFlag<HardEvent::MTE1_FIX>(1);
        SetFlag<HardEvent::MTE1_MTE3>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        LAUNCH_QSA_QK(0u, 0u);
#endif

        //    - 1-shot M_TOT FP16 Softmax + FP32 m/l/wo/wn + vectorized causal mask
        //    - 8-call hardware MTE3 FRACTAL_ZN P upload + single M=M_TOT PV Mmad
        //    - 100% UB-resident O_acc (ZERO L1<->UB RMW!) overlapped with Cube QK[next]!
        const half loExpH = static_cast<half>(-14.0f);
        const half zMaskH = static_cast<half>(0.0f);
        const half oMaskH = static_cast<half>(1.0f);
        const half nOneH  = static_cast<half>(-1.0f);
        const half nInfH  = static_cast<half>(-60000.0f);

        for (uint32_t c = 0; c < nChunks; ++c) {
            uint32_t pp = c & 1u;
            uint32_t cStart = isSparse ? sparseSafeEnd : (c * 128u);
            const bool lastSelected    = isSparse && (c + 1u == sparseSelChunks);
            const bool partialSelected = lastSelected && (lastChRows < 128u);
            const bool separateTail    = isSparse && !foldTail && (c == sparseSelChunks);
            const bool isCausalChunk   = (!isSparse)
                                             ? (cStart + 128u > startPos)
                                             : (partialSelected || (foldTail && lastSelected) || separateTail);

            for (uint32_t kh = 0; kh < 2u; ++kh) {
                uint32_t qMxOff  = kh * 64u;
                uint32_t qSumOff = 128u + kh * 64u;

                // ---- Stage A: 1-Shot Full-M_TOT Softmax in partialH[0..M_TOT*128-1] ----
                WaitFlag<HardEvent::FIX_MTE1>(0);
                CopyL1ToUb_Fast(partialH[0], outL1[0], static_cast<uint16_t>(M_TOT * 8u));
                SetFlag<HardEvent::MTE1_V>(0);
                SetFlag<HardEvent::MTE1_FIX>(0);
                WaitFlag<HardEvent::MTE1_V>(0);

                // Vectorized branchless FP16 causal mask (ZERO PIPE_ALL, ZERO SetValue, fixed 8-head VF!)
                if (isCausalChunk) {
                    for (uint32_t t = 0; t < S; ++t) {
                        uint32_t posT = startPos + t;
                        uint32_t visibleTail = (posT < sparseSafeEnd) ? 0u : (posT - sparseSafeEnd + 1u);
                        uint32_t valid = (!isSparse)
                            ? ((posT < cStart) ? 0u : ((posT - cStart + 1u < 128u) ? (posT - cStart + 1u) : 128u))
                            : (lastSelected ? (lastChRows + (foldTail ? visibleTail : 0u)) : visibleTail);
                        if (valid > 128u) valid = 128u;
                        if (valid < 128u) {
                            half negV1 = static_cast<half>(1.0f - static_cast<float>(valid));
                            __ubuf__ half* _ph   = reinterpret_cast<__ubuf__ half*>(partialH[t * 1024u].GetPhyAddr());
                            __ubuf__ half* _ramp = reinterpret_cast<__ubuf__ half*>(auxH[1792].GetPhyAddr());
                            __VEC_SCOPE__ {
                                uint32_t cnt128 = 128u; Reg::MaskReg m128 = Reg::UpdateMask<half>(cnt128);
                                Reg::RegTensor<half> mk, imk, v0;
                                Reg::LoadAlign(mk, _ramp);
                                Reg::Adds(mk, mk, negV1, m128);
                                Reg::Maxs(mk, mk, zMaskH, m128);
                                Reg::Mins(mk, mk, oMaskH, m128);
                                Reg::Muls(imk, mk, nOneH, m128);
                                Reg::Adds(imk, imk, oMaskH, m128);
                                #pragma nounroll
                                for (uint32_t g = 0; g < 8u; ++g) {
                                    Reg::LoadAlign(v0, _ph + g * 128u);
                                    Reg::Mul(v0, v0, imk, m128);
                                    Reg::Axpy(v0, mk, nInfH, m128);
                                    Reg::StoreAlign(_ph + g * 128u, v0, m128);
                                }
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }

                // 1-Shot 128-wide FP16 row max -> FP32 mNew, alpha, beta, negBm in ONE m64 register op!
                // Same value-only 128-wide reduction without WholeReduceMax's
                // implicit PopStackBuffer for the unused GetReduceMaxMinCount.
                ReduceTemplate<true, false, Reg::ReduceMax<half, Reg::MaskMergeMode::ZEROING, Reg::RegTensor<half>>>(
                    reinterpret_cast<__ubuf__ half*>(auxH[1920].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ half*>(partialH.GetPhyAddr()),
                    M_TOT, 1, 1, 1, 8, 128, ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_V>();
                Cast(auxF[256], auxH[1920], RoundMode::CAST_NONE, static_cast<int32_t>(M_TOT));
                PipeBarrier<PIPE_V>();
                {
                    __ubuf__ float* _mOld = reinterpret_cast<__ubuf__ float*>(auxF[qMxOff].GetPhyAddr());
                    __ubuf__ float* _bm   = reinterpret_cast<__ubuf__ float*>(auxF[256].GetPhyAddr());
                    __ubuf__ float* _alp  = reinterpret_cast<__ubuf__ float*>(auxF[320].GetPhyAddr());
                    __ubuf__ float* _bet  = reinterpret_cast<__ubuf__ float*>(auxF[384].GetPhyAddr());
                    __ubuf__ float* _nbm  = reinterpret_cast<__ubuf__ float*>(auxF[448].GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                        Reg::RegTensor<float> mo, mb, mn, dA, dB, al, be, nb;
                        Reg::LoadAlign(mo, _mOld); Reg::LoadAlign(mb, _bm);
                        Reg::Max(mn, mo, mb, m64);
                        Reg::StoreAlign(_mOld, mn, m64);
                        Reg::Sub(dA, mo, mn, m64); Reg::Maxs(dA, dA, -60.0f, m64); Reg::Exp(al, dA, m64);
                        Reg::Sub(dB, mb, mn, m64); Reg::Maxs(dB, dB, -60.0f, m64); Reg::Exp(be, dB, m64);
                        Reg::Neg(nb, mb, m64);
                        Reg::StoreAlign(_alp, al, m64);
                        Reg::StoreAlign(_bet, be, m64);
                        Reg::StoreAlign(_nbm, nb, m64);
                    }
                }
                PipeBarrier<PIPE_V>();
                Cast(auxH[1536], auxF[448], RoundMode::CAST_NONE, static_cast<int32_t>(M_TOT));
                SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);

                // Fused 128-wide FP16 P = exp(max(S - bm, -14h)) (fixed 16-row VF, outer M_TILES loop!)
                for (uint32_t mt = 0; mt < M_TILES; ++mt) {
                    __ubuf__ half* _ph  = reinterpret_cast<__ubuf__ half*>(partialH[mt * 2048u].GetPhyAddr());
                    __ubuf__ half* _nbm = reinterpret_cast<__ubuf__ half*>(auxH[1536u + mt * 16u].GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t cnt128 = 128u; Reg::MaskReg m128 = Reg::UpdateMask<half>(cnt128);
                        Reg::RegTensor<half> v0;
                        #pragma nounroll
                        for (uint32_t r = 0; r < 16u; ++r) {
                            half negM = _nbm[r];
                            Reg::LoadAlign(v0, _ph + r * 128u);
                            Reg::Adds(v0, v0, negM, m128);
                            Reg::Maxs(v0, v0, loExpH, m128);
                            Reg::Exp(v0, v0, m128);
                            Reg::StoreAlign(_ph + r * 128u, v0, m128);
                        }
                    }
                }
                PipeBarrier<PIPE_V>();

                // Vectorized post-Exp causal zeroing (NaN-safe even when valid == 0!)
                if (isCausalChunk) {
                    for (uint32_t t = 0; t < S; ++t) {
                        uint32_t posT = startPos + t;
                        uint32_t visibleTail = (posT < sparseSafeEnd) ? 0u : (posT - sparseSafeEnd + 1u);
                        uint32_t valid = (!isSparse)
                            ? ((posT < cStart) ? 0u : ((posT - cStart + 1u < 128u) ? (posT - cStart + 1u) : 128u))
                            : (lastSelected ? (lastChRows + (foldTail ? visibleTail : 0u)) : visibleTail);
                        if (valid > 128u) valid = 128u;
                        if (valid < 128u) {
                            half negV1 = static_cast<half>(1.0f - static_cast<float>(valid));
                            __ubuf__ half* _ph   = reinterpret_cast<__ubuf__ half*>(partialH[t * 1024u].GetPhyAddr());
                            __ubuf__ half* _ramp = reinterpret_cast<__ubuf__ half*>(auxH[1792].GetPhyAddr());
                            __VEC_SCOPE__ {
                                uint32_t cnt128 = 128u; Reg::MaskReg m128 = Reg::UpdateMask<half>(cnt128);
                                Reg::RegTensor<half> mk, imk, v0;
                                Reg::LoadAlign(mk, _ramp);
                                Reg::Adds(mk, mk, negV1, m128);
                                Reg::Maxs(mk, mk, zMaskH, m128);
                                Reg::Mins(mk, mk, oMaskH, m128);
                                Reg::Muls(imk, mk, nOneH, m128);
                                Reg::Adds(imk, imk, oMaskH, m128);
                                #pragma nounroll
                                for (uint32_t g = 0; g < 8u; ++g) {
                                    Reg::LoadAlign(v0, _ph + g * 128u);
                                    Reg::Mul(v0, v0, imk, m128);
                                    Reg::StoreAlign(_ph + g * 128u, v0, m128);
                                }
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }

                // Launch 8-call hardware MTE3 FRACTAL_ZN P upload in PARALLEL with rowSum/lNew/wo/wn!
                SetFlag<HardEvent::V_MTE3>(0);
                WholeReduceSum(auxH[1920], partialH[0], 128, static_cast<int32_t>(M_TOT), 1, 1, 8);
                WaitFlag<HardEvent::V_MTE3>(0);
                WaitFlag<HardEvent::MTE1_MTE3>(0);
                for (uint32_t k1 = 0; k1 < 8u; ++k1) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    copy_ubuf_to_cbuf(
                        reinterpret_cast<__cbuf__ void*>(bLoL1H[k1 * M_TOT * 16u].GetPhyAddr()),
                        reinterpret_cast<__ubuf__ void*>(partialH[k1 * 16u].GetPhyAddr()),
                        0, static_cast<uint16_t>(M_TOT), 1u, 7u, 0u);
#endif
                }
                SetFlag<HardEvent::MTE3_MTE1>(0);
                SetFlag<HardEvent::MTE3_V>(0);

                PipeBarrier<PIPE_V>();
                Cast(auxF[512], auxH[1920], RoundMode::CAST_NONE, static_cast<int32_t>(M_TOT));
                PipeBarrier<PIPE_V>();
                {
                    __ubuf__ float* _lOld = reinterpret_cast<__ubuf__ float*>(auxF[qSumOff].GetPhyAddr());
                    __ubuf__ float* _alp  = reinterpret_cast<__ubuf__ float*>(auxF[320].GetPhyAddr());
                    __ubuf__ float* _bet  = reinterpret_cast<__ubuf__ float*>(auxF[384].GetPhyAddr());
                    __ubuf__ float* _rs   = reinterpret_cast<__ubuf__ float*>(auxF[512].GetPhyAddr());
                    __ubuf__ float* _wo   = reinterpret_cast<__ubuf__ float*>(auxF[576].GetPhyAddr());
                    __ubuf__ float* _wn   = reinterpret_cast<__ubuf__ float*>(auxF[640].GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                        Reg::RegTensor<float> lo, al, be, rs, alo, blr, ln, lsafe, invL, wo, wn, vOne, pGate;
                        Reg::Duplicate(vOne, 1.0f, m64);
                        Reg::LoadAlign(lo, _lOld); Reg::LoadAlign(al, _alp);
                        Reg::LoadAlign(be, _bet);  Reg::LoadAlign(rs, _rs);
                        Reg::Mul(alo, al, lo, m64);
                        Reg::Mul(blr, be, rs, m64);
                        Reg::Add(ln, alo, blr, m64);
                        Reg::StoreAlign(_lOld, ln, m64);
                        Reg::Maxs(lsafe, ln, 1e-12f, m64);
                        Reg::Div(invL, vOne, lsafe, m64);
                        Reg::Mul(wo, alo, invL, m64);
                        Reg::Mul(wn, be,  invL, m64);
                        Reg::Mins(pGate, rs, 1.0f, m64);
                        Reg::Mul(wn, wn, pGate, m64);
                        Reg::StoreAlign(_wo, wo, m64);
                        Reg::StoreAlign(_wn, wn, m64);
                    }
                }
                if (S > 1u) {
                    PipeBarrier<PIPE_V>();
                    Cast(auxH[1600], auxF[576], RoundMode::CAST_NONE, static_cast<int32_t>(M_TOT));
                    Cast(auxH[1664], auxF[640], RoundMode::CAST_NONE, static_cast<int32_t>(M_TOT));
                }
                SetFlag<HardEvent::V_S>(0);

                // ---- Stage B: Single M=M_TOT Cube PV (aL0H[16384] @ V -> bL1Half[DO_L1_BASE_H]) ----
                WaitFlag<HardEvent::MTE3_MTE1>(0);
                for (uint32_t m1 = 0; m1 < M_TILES; ++m1) {
                    LoadData(aL0H[16384u + m1 * 2048u], bLoL1H[m1 * 256u], lpPm);
                }
                {
                    LoadData3DParamsV2Pro lpV3d;
                    lpV3d.channelSize = 256u;
                    lpV3d.extConfig   = (128ULL << 16) | 256ULL;
                    lpV3d.fMatrixCtrl = true;
                    LoadData(bL0H[0], bL1Half[131072u + pp * 65536u + kh * 32768u], lpV3d);
                }
                SetFlag<HardEvent::MTE1_MTE3>(0);
                SetFlag<HardEvent::MTE1_M>(1);

                // Launch overlapped MTE2 V prefetch for chunk c+2 as soon as kh==1 finishes reading V[pp]!
                if (kh == 1u && c + 2u < nChunks) {
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(pp));
                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(pp));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    LOAD_V_CHUNK_ND2NZ(pp, c + 2u);
#endif
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(pp));
                }

                WaitFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(0);
                if (M_TOT == 64u) {
                    // Split M=64 PV into 2x M=32 (overlapped with smH[0] MTE1 copy -> ZERO latency penalty,
                    // stays strictly within proven M=32 L0C footprint!)
                    Mmad(cL0H[0], aL0H[16384], bL0H[0], mmO32);
                    SetFlag<HardEvent::M_FIX>(1); WaitFlag<HardEvent::M_FIX>(1);
                    WaitFlag<HardEvent::MTE1_FIX>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    copy_matrix_cc_to_cbuf(
                        reinterpret_cast<__cbuf__ half*>(bL1Half[DO_L1_BASE_H].GetPhyAddr()),
                        reinterpret_cast<__cc__ half*>(cL0H[0].GetPhyAddr()),
                        0, 256u, 32u, 256u, 32u,
                        0, 0, 0ULL, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
#endif
                    SetFlag<HardEvent::FIX_M>(1);
                    SetFlag<HardEvent::FIX_MTE1>(1);
                    WaitFlag<HardEvent::FIX_M>(1);
                    Mmad(cL0H[0], aL0H[20480], bL0H[0], mmO32);
                    SetFlag<HardEvent::M_FIX>(1);
                    WaitFlag<HardEvent::FIX_MTE1>(1);
                    WaitFlag<HardEvent::V_MTE1>(1);
                    CopyL1ToUb_Fast(smH[0], bL1Half[DO_L1_BASE_H], 512u);
                    WaitFlag<HardEvent::M_FIX>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    copy_matrix_cc_to_cbuf(
                        reinterpret_cast<__cbuf__ half*>(bL1Half[DO_L1_BASE_H + 8192u].GetPhyAddr()),
                        reinterpret_cast<__cc__ half*>(cL0H[0].GetPhyAddr()),
                        0, 256u, 32u, 256u, 32u,
                        0, 0, 0ULL, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
#endif
                    SetFlag<HardEvent::FIX_MTE1>(1);
                    SetFlag<HardEvent::FIX_M>(1);
                    WaitFlag<HardEvent::FIX_MTE1>(1);
                    WaitFlag<HardEvent::FIX_M>(1);
                    CopyL1ToUb_Fast(smH[8192], bL1Half[DO_L1_BASE_H + 8192u], 512u);
                    SetFlag<HardEvent::MTE1_V>(1);
                    SetFlag<HardEvent::MTE1_FIX>(1);
                } else {
                    Mmad(cL0H[0], aL0H[16384], bL0H[0], mmO);
                    SetFlag<HardEvent::M_FIX>(1); WaitFlag<HardEvent::M_FIX>(1);
                    WaitFlag<HardEvent::MTE1_FIX>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    copy_matrix_cc_to_cbuf(
                        reinterpret_cast<__cbuf__ half*>(bL1Half[DO_L1_BASE_H].GetPhyAddr()),
                        reinterpret_cast<__cc__ half*>(cL0H[0].GetPhyAddr()),
                        0, 256u, static_cast<uint16_t>(M_TOT), 256u, static_cast<uint16_t>(M_TOT),
                        0, 0, 0ULL, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false);
#endif
                    SetFlag<HardEvent::FIX_MTE1>(1);
                    SetFlag<HardEvent::FIX_M>(1);
                    WaitFlag<HardEvent::FIX_MTE1>(1);
                    WaitFlag<HardEvent::FIX_M>(1);
                    WaitFlag<HardEvent::V_MTE1>(1);
                    CopyL1ToUb_Fast(smH[0], bL1Half[DO_L1_BASE_H], static_cast<uint16_t>((S == 1u ? 8u : M_TOT) * 16u));
                    SetFlag<HardEvent::MTE1_V>(1);
                    SetFlag<HardEvent::MTE1_FIX>(1);
                }

                WaitFlag<HardEvent::MTE1_FIX>(0);
                if (kh == 0u) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    LAUNCH_QSA_QK(pp, 1u);
#endif
                    if (c + 2u < nChunks) {
                        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(pp));
                        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(pp));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                        LOAD_K_CHUNK_ND2NZ(pp, c + 2u);
#endif
                    }
                } else if (c + 1u < nChunks) {
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(pp ^ 1u));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    LAUNCH_QSA_QK(pp ^ 1u, 0u);
#endif
                }

                // Update 100% UB-resident O_acc (ZERO L1<->UB RMW!) while QK[next] runs on Cube!
                WaitFlag<HardEvent::MTE1_V>(1);
                WaitFlag<HardEvent::MTE3_V>(0);
                WaitFlag<HardEvent::V_S>(0);
                if (S == 1u) {
                    Cast(workF[0], smH[0], RoundMode::CAST_NONE, 2048);
                    PipeBarrier<PIPE_V>();
                    __ubuf__ float* _oPtr  = reinterpret_cast<__ubuf__ float*>(workF[4096u + kh * 2048u].GetPhyAddr());
                    __ubuf__ float* _doPtr = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
                    __ubuf__ float* _aPtr  = reinterpret_cast<__ubuf__ float*>(auxF[320].GetPhyAddr());
                    __ubuf__ float* _bPtr  = reinterpret_cast<__ubuf__ float*>(auxF[384].GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                        Reg::RegTensor<float> o0, o1, o2, o3, d0, d1, d2, d3;
                        #pragma nounroll
                        for (uint32_t r = 0; r < 8u; ++r) {
                            float a = _aPtr[r];
                            float b = _bPtr[r];
                            uint32_t off = r * 256u;
                            Reg::LoadAlign(o0, _oPtr  + off);        Reg::LoadAlign(o1, _oPtr  + off + 64u);
                            Reg::LoadAlign(o2, _oPtr  + off + 128u); Reg::LoadAlign(o3, _oPtr  + off + 192u);
                            Reg::LoadAlign(d0, _doPtr + off);        Reg::LoadAlign(d1, _doPtr + off + 64u);
                            Reg::LoadAlign(d2, _doPtr + off + 128u); Reg::LoadAlign(d3, _doPtr + off + 192u);
                            Reg::Muls(o0, o0, a, m64); Reg::Muls(o1, o1, a, m64);
                            Reg::Muls(o2, o2, a, m64); Reg::Muls(o3, o3, a, m64);
                            Reg::Axpy(o0, d0, b, m64); Reg::Axpy(o1, d1, b, m64);
                            Reg::Axpy(o2, d2, b, m64); Reg::Axpy(o3, d3, b, m64);
                            Reg::StoreAlign(_oPtr + off,        o0, m64); Reg::StoreAlign(_oPtr + off + 64u,  o1, m64);
                            Reg::StoreAlign(_oPtr + off + 128u, o2, m64); Reg::StoreAlign(_oPtr + off + 192u, o3, m64);
                        }
                    }
                } else {
                    __ubuf__ half* _oBase = reinterpret_cast<__ubuf__ half*>(((kh == 0u) ? hH[0] : workH[0]).GetPhyAddr());
                    if (c == 0u) {
                        for (uint32_t mt = 0; mt < M_TILES; ++mt) {
                            __ubuf__ half* _oPtr  = _oBase + mt * 4096u;
                            __ubuf__ half* _doPtr = reinterpret_cast<__ubuf__ half*>(smH[mt * 4096u].GetPhyAddr());
                            __ubuf__ half* _wnPtr = reinterpret_cast<__ubuf__ half*>(auxH[1664u + mt * 16u].GetPhyAddr());
                            __VEC_SCOPE__ {
                                uint32_t cnt128 = 128u; Reg::MaskReg m128 = Reg::UpdateMask<half>(cnt128);
                                Reg::RegTensor<half> o0, o1, d0, d1;
                                #pragma nounroll
                                for (uint32_t r = 0; r < 16u; ++r) {
                                    half wn = _wnPtr[r];
                                    uint32_t off = r * 256u;
                                    Reg::LoadAlign(d0, _doPtr + off);        Reg::Muls(o0, d0, wn, m128); Reg::StoreAlign(_oPtr + off,        o0, m128);
                                    Reg::LoadAlign(d1, _doPtr + off + 128u); Reg::Muls(o1, d1, wn, m128); Reg::StoreAlign(_oPtr + off + 128u, o1, m128);
                                }
                            }
                        }
                    } else {
                        for (uint32_t mt = 0; mt < M_TILES; ++mt) {
                            __ubuf__ half* _oPtr  = _oBase + mt * 4096u;
                            __ubuf__ half* _doPtr = reinterpret_cast<__ubuf__ half*>(smH[mt * 4096u].GetPhyAddr());
                            __ubuf__ half* _woPtr = reinterpret_cast<__ubuf__ half*>(auxH[1600u + mt * 16u].GetPhyAddr());
                            __ubuf__ half* _wnPtr = reinterpret_cast<__ubuf__ half*>(auxH[1664u + mt * 16u].GetPhyAddr());
                            __VEC_SCOPE__ {
                                uint32_t cnt128 = 128u; Reg::MaskReg m128 = Reg::UpdateMask<half>(cnt128);
                                Reg::RegTensor<half> o0, o1, d0, d1;
                                #pragma nounroll
                                for (uint32_t r = 0; r < 16u; ++r) {
                                    half wo = _woPtr[r];
                                    half wn = _wnPtr[r];
                                    uint32_t off = r * 256u;
                                    Reg::LoadAlign(o0, _oPtr  + off);        Reg::LoadAlign(d0, _doPtr + off);
                                    Reg::Muls(o0, o0, wo, m128);             Reg::Axpy(o0, d0, wn, m128);
                                    Reg::StoreAlign(_oPtr + off, o0, m128);
                                    Reg::LoadAlign(o1, _oPtr  + off + 128u); Reg::LoadAlign(d1, _doPtr + off + 128u);
                                    Reg::Muls(o1, o1, wo, m128);             Reg::Axpy(o1, d1, wn, m128);
                                    Reg::StoreAlign(_oPtr + off + 128u, o1, m128);
                                }
                            }
                        }
                    }
                }
                SetFlag<HardEvent::V_MTE1>(1);
            }
        }
        WaitFlag<HardEvent::V_MTE1>(1);
        WaitFlag<HardEvent::MTE1_FIX>(1);
        WaitFlag<HardEvent::MTE1_MTE3>(0);
#undef LAUNCH_QSA_QK
#undef LOAD_KV_CHUNK_ND2NZ
#undef LOAD_K_CHUNK_ND2NZ
#undef LOAD_V_CHUNK_ND2NZ

        // 4) Finalize O (+ Gate Sigmoid & Mul for Batch mode)
        PipeBarrier<PIPE_ALL>();
        int64_t tGate0 = GetSystemCycle();
        if (isSingleMode) {
            for (uint32_t qh = 0; qh < 16u; ++qh) {
                float qsv  = auxF.GetValue(128u + (qh >> 3u) * 64u + (qh & 7u));
                float invS = (qsv > 1e-12f) ? (1.0f / qsv) : 0.0f;
                Muls(workF[qh * 256u], workF[4096u + qh * 256u], invS, 256);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(workF[4096], gSt[SCR_GHEAD], 4096u);
            PipeBarrier<PIPE_ALL>();
        } else if (S == 1u) {
            for (uint32_t qh = 0; qh < 16u; ++qh) {
                float qsv  = auxF.GetValue(128u + (qh >> 3u) * 64u + (qh & 7u));
                float invS = (qsv > 1e-12f) ? (1.0f / qsv) : 0.0f;
                Muls(workF[qh * 256u], workF[4096u + qh * 256u], invS, 256);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(workF[4096], gSt[SCR_B_QKVZ + 4096u], 4096u);
            PipeBarrier<PIPE_ALL>();
            VecSigmoid(workF[4096], workF[4096], smF[0], 4096);
            Mul(workF[0], workF[0], workF[4096], 4096);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gSt[SCR_B_QKVZ], workF[0], 4096u);
            PipeBarrier<PIPE_ALL>();
        } else if (!qGatePrepacked) {
            // S > 1 legacy: hH[t*2048] (kh=0) & workH[t*2048] (kh=1) ALREADY hold final normalized O in UB!
            for (uint32_t t = 0; t < S; ++t) {
                DataCopy(smF[4096], gSt[SCR_B_QKVZ + t * 12288u + 4096u], 4096u);
                PipeBarrier<PIPE_ALL>();
                Cast(smF[0],    hH[t * 2048u],    RoundMode::CAST_NONE, 2048);
                Cast(smF[2048], workH[t * 2048u], RoundMode::CAST_NONE, 2048);
                PipeBarrier<PIPE_ALL>();
                VecSigmoid(smF[4096], smF[4096], partialF[0], 4096);
                Mul(smF[0], smF[0], smF[4096], 4096);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gSt[SCR_B_QKVZ + t * 12288u], smF[0], 4096u);
                PipeBarrier<PIPE_ALL>();
            }
        } else if (directAoFmt == 7u) {

            constexpr uint32_t aoSub1L1 = 675840u;
            LocalTensor<int8_t> qS8 = partialUb.Get<int8_t>()[8192];
            Duplicate(qS8, static_cast<int8_t>(0), 8192);
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            for (uint32_t s = 0u; s < 8u; ++s) {
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[s * 8192u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(qS8[0].GetPhyAddr()), 0, 1u, 256u, 0u, 0u);
            }
#endif
            PipeBarrier<PIPE_MTE3>();
            SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);

            for (uint32_t t = 0u; t < S; ++t) {
                if (t == 4u) {
                    // t=0..3 finished reading bL1[720896..786432); safe to zero bL1[aoSub1L1..+65536)!
                    Duplicate(qS8, static_cast<int8_t>(0), 8192);
                    SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[aoSub1L1 + s * 8192u].GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ void*>(qS8[0].GetPhyAddr()), 0, 1u, 256u, 0u, 0u);
                    }
#endif
                    PipeBarrier<PIPE_MTE3>();
                    SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);
                }
                CopyL1ToUb_Fast(smF[4096], bL1[720896u + t * 16384u], 512u);
                SetFlag<HardEvent::MTE1_V>(0);
                Cast(smF[0],    hH[t * 2048u],    RoundMode::CAST_NONE, 2048);
                Cast(smF[2048], workH[t * 2048u], RoundMode::CAST_NONE, 2048);
                WaitFlag<HardEvent::MTE1_V>(0);
                PipeBarrier<PIPE_V>();
                {
                    __ubuf__ float* _o  = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
                    __ubuf__ float* _g  = reinterpret_cast<__ubuf__ float*>(smF[4096].GetPhyAddr());
                    __ubuf__ float* _sc = reinterpret_cast<__ubuf__ float*>(auxF[3008u + t * 8u].GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t c64 = 64u, c1 = 1u;
                        Reg::MaskReg m64 = Reg::UpdateMask<float>(c64);
                        Reg::MaskReg m1  = Reg::UpdateMask<float>(c1);
                        Reg::RegTensor<float> x0, g0, ax, mxv, r0v, vOne, v127, sc0, inv0, invV;
                        Reg::Duplicate(vOne, 1.0f, m1);
                        Reg::Duplicate(v127, 127.0f, m1);
                        Reg::Duplicate(mxv, 0.0f, m64);
                        #pragma nounroll
                        for (uint16_t i = 0; i < 64u; ++i) {
                            uint32_t o = static_cast<uint32_t>(i) * 64u;
                            Reg::LoadAlign(x0, _o + o); Reg::LoadAlign(g0, _g + o);
                            Reg::Mul(x0, x0, g0, m64);
                            Reg::StoreAlign(_o + o, x0, m64);
                            Reg::Abs(ax, x0, m64);
                            Reg::Max(mxv, mxv, ax, m64);
                        }
                        Reg::Reduce<Reg::ReduceType::MAX>(r0v, mxv, m64);
                        Reg::Maxs(r0v, r0v, 1e-6f, m1);
                        Reg::Div(sc0, r0v, v127, m1);
                        Reg::StoreAlign(_sc, sc0, m1);
                        Reg::Div(inv0, vOne, sc0, m1);
                        Reg::Duplicate(invV, inv0, m64);
                        #pragma nounroll
                        for (uint16_t i = 0; i < 64u; ++i) {
                            uint32_t o = static_cast<uint32_t>(i) * 64u;
                            Reg::LoadAlign(x0, _o + o);
                            Reg::Mul(x0, x0, invV, m64);
                            Reg::StoreAlign(_o + o, x0, m64);
                        }
                    }
                }
                PipeBarrier<PIPE_V>();
                Cast(auxH[0], smF[0], RoundMode::CAST_RINT, 4096);
                PipeBarrier<PIPE_V>();
                Cast(qS8, auxH[0], RoundMode::CAST_RINT, 4096);
                SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
                uint32_t locT = t & 3u;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                if (t < 4u) {
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        for (uint32_t g = 0u; g < 4u; ++g) {
                            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[s * 8192u + g * 2048u + (locT * 4u + g) * 32u].GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ void*>(qS8[s * 512u + g * 128u].GetPhyAddr()),
                                              0, 4, 1, 0, 15);
                        }
                    }
                } else {
                    for (uint32_t s = 0u; s < 8u; ++s) {
                        for (uint32_t g = 0u; g < 4u; ++g) {
                            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[aoSub1L1 + s * 8192u + g * 2048u + (locT * 4u + g) * 32u].GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ void*>(qS8[s * 512u + g * 128u].GetPhyAddr()),
                                              0, 4, 1, 0, 15);
                        }
                    }
                }
#endif
                SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);
            }
            SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
            for (uint32_t t = 0u; t < S; ++t) {
                bCachedXScales[t] = auxF.GetValue(3008u + t * 8u);
            }
            for (uint32_t t = S; t < 8u; ++t) {
                bCachedXScales[t] = 0.0f;
            }
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
        } else if (directAoFmt == 9u) {
            // Direct AW4_B128 AO: pack paired layout directly into aL1[0..65536) -> aL0[0..65536)
            // + compute per-G128 group sums in auxH[AW4_GSUM_AUXH_OFF + t*64u] (zero bL1[aoSub1L1]!).
            LocalTensor<int8_t> qS8 = partialUb.Get<int8_t>()[8192];
            Duplicate(qS8, static_cast<int8_t>(0), 8192);
            Duplicate(auxH[AW4_GSUM_AUXH_OFF], static_cast<half>(0.0f), 512);
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            for (uint32_t s = 0u; s < 8u; ++s) {
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[s * 8192u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(qS8[0].GetPhyAddr()), 0, 1u, 256u, 0u, 0u);
            }
#endif
            PipeBarrier<PIPE_MTE3>();
            SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);

            for (uint32_t t = 0u; t < S; ++t) {
                CopyL1ToUb_Fast(smF[4096], bL1[720896u + t * 16384u], 512u);
                SetFlag<HardEvent::MTE1_V>(0);
                Cast(smF[0],    hH[t * 2048u],    RoundMode::CAST_NONE, 2048);
                Cast(smF[2048], workH[t * 2048u], RoundMode::CAST_NONE, 2048);
                WaitFlag<HardEvent::MTE1_V>(0);
                PipeBarrier<PIPE_V>();
                {
                    __ubuf__ float* _o  = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
                    __ubuf__ float* _g  = reinterpret_cast<__ubuf__ float*>(smF[4096].GetPhyAddr());
                    __ubuf__ float* _sc = reinterpret_cast<__ubuf__ float*>(auxF[3008u + t * 8u].GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t c64 = 64u, c1 = 1u;
                        Reg::MaskReg m64 = Reg::UpdateMask<float>(c64);
                        Reg::MaskReg m1  = Reg::UpdateMask<float>(c1);
                        Reg::RegTensor<float> x0, g0, ax, mxv, r0v, vOne, v127, sc0, inv0, invV;
                        Reg::Duplicate(vOne, 1.0f, m1);
                        Reg::Duplicate(v127, 127.0f, m1);
                        Reg::Duplicate(mxv, 0.0f, m64);
                        #pragma nounroll
                        for (uint16_t i = 0; i < 64u; ++i) {
                            uint32_t o = static_cast<uint32_t>(i) * 64u;
                            Reg::LoadAlign(x0, _o + o); Reg::LoadAlign(g0, _g + o);
                            Reg::Mul(x0, x0, g0, m64);
                            Reg::StoreAlign(_o + o, x0, m64);
                            Reg::Abs(ax, x0, m64);
                            Reg::Max(mxv, mxv, ax, m64);
                        }
                        Reg::Reduce<Reg::ReduceType::MAX>(r0v, mxv, m64);
                        Reg::Maxs(r0v, r0v, 1e-6f, m1);
                        Reg::Div(sc0, r0v, v127, m1);
                        Reg::StoreAlign(_sc, sc0, m1);
                        Reg::Div(inv0, vOne, sc0, m1);
                        Reg::Duplicate(invV, inv0, m64);
                        #pragma nounroll
                        for (uint16_t i = 0; i < 64u; ++i) {
                            uint32_t o = static_cast<uint32_t>(i) * 64u;
                            Reg::LoadAlign(x0, _o + o);
                            Reg::Mul(x0, x0, invV, m64);
                            Reg::StoreAlign(_o + o, x0, m64);
                        }
                    }
                }
                PipeBarrier<PIPE_V>();
                VfGrpSum128ToF16(reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr()),
                                 reinterpret_cast<__ubuf__ half*>(auxH[AW4_GSUM_AUXH_OFF + t * 64u].GetPhyAddr()), 32u);
                Cast(auxH[0], smF[0], RoundMode::CAST_RINT, 4096);
                PipeBarrier<PIPE_V>();
                Cast(qS8, auxH[0], RoundMode::CAST_RINT, 4096);
                SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                for (uint32_t s = 0u; s < 8u; ++s) {
                    for (uint32_t g = 0u; g < 4u; ++g) {
                        uint32_t dst = s * 8192u + (g >> 1u) * 4096u + (g & 1u) * 2080u + t * 64u;
                        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[dst].GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ void*>(qS8[s * 512u + g * 128u].GetPhyAddr()),
                                          0, 4, 1, 0, 15);
                    }
                }
#endif
                SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t t = 0u; t < S; ++t) {
                bCachedXScales[t] = auxF.GetValue(3008u + t * 8u);
            }
            for (uint32_t t = S; t < 8u; ++t) {
                bCachedXScales[t] = 0.0f;
            }
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            LoadData2DParams lpAo{};
            lpAo.repeatTimes = 128u;
            lpAo.srcStride = 1;
            LoadData(aL0[0], aL1[0], lpAo);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
        } else {
            // qGatePrepacked && S <= 4 (or non-W4 AO): sigmoid(Gate) already in bL1[720896 + t*16384]!
            for (uint32_t t = 0u; t < S; ++t) {
                CopyL1ToUb_Fast(smF[4096], bL1[720896u + t * 16384u], 512u);
                SetFlag<HardEvent::MTE1_V>(0);
                Cast(smF[0],    hH[t * 2048u],    RoundMode::CAST_NONE, 2048);
                Cast(smF[2048], workH[t * 2048u], RoundMode::CAST_NONE, 2048);
                WaitFlag<HardEvent::MTE1_V>(0);
                PipeBarrier<PIPE_V>();
                Mul(smF[0], smF[0], smF[4096], 4096);
                SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(gSt[SCR_B_QKVZ + t * 12288u], smF[0], 4096u);
                SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
            }
            SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
        if (!isSingleMode) { xray24[19] += GetSystemCycle() - tGate0; }
    }

    // ========================================================================

    //       Stage 2+3 Batched q_ln/RoPE + Overlapped Cube Q_idx@K_blk^T +
    //       12-Iter Vector Select Binary-Search Top-K -> auxUb[4096..7359])
    //   - ZERO scalar stack growth (run tables in auxUb[4096..7359])
    //   - ZERO hUb (hF) touch (safe for S=1 RunQsa h_wide preservation!)

    //   - Returns nSelChunks (>0) if sparse path should run, or 0u for Dense bypass!
    // ========================================================================
    __aicore__ __attribute__((noinline)) uint32_t RunSparseIndexer_Prepare(
            uint32_t qsaIdx, uint32_t startPos, uint32_t maxCtx, uint32_t S,
            uint32_t xBase, uint32_t flags, uint32_t& outSafeEnd) {
        if (qsaIdx >= 10u) qsaIdx = 9u;
        const uint32_t idxLayerB41 = SPARSE_IDX_B41_OFF + 64u + qsaIdx * SPARSE_IDX_STRIDE;
        const uint64_t idxLayerGm  = QIDX_VIEW_BASE + static_cast<uint64_t>(idxLayerB41);
        const uint32_t maxBlk      = maxCtx >> 2u;
        const uint32_t kRawBaseF   = SPARSE_KRAW_F32_OFF + qsaIdx * 2048u; // 16 x 128 floats
        const uint32_t kBlkBaseH   = SPARSE_KBLK_F32_OFF * 2u + qsaIdx * maxBlk * 128u;
        const uint32_t ropeCosBase = SCR_ROPE_COS_16K;
        const uint32_t ropeSinBase = SCR_ROPE_SIN_16K;
        int64_t tIdx0 = GetSystemCycle();

        // Stage 1: index_qk_proj [768 (640 valid + 128 zero), 2048] W8_G256 -> ON-CHIP bL1[794624..819200) (ZERO SCR_IDX_QK GM!)
        constexpr uint32_t IDX_QK_L1 = 794624u;
        GemvW8_G256_Batch(41u, idxLayerB41, 3u, 4u, xBase, 2048u, IDX_QK_L1, 768u, S, false, 2u, 1.0f);

        // Update 16-slot rollback-safe kRawRing + finalize any completed 4-token block -> k_blk FP16 cache!
        GlobalTensor<float> gIdxLn;
        gIdxLn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(state_gm + idxLayerGm + 12ULL * 132096ULL), 256u);
        DataCopy(auxF[0],   gIdxLn[0],   128u); // q_ln (+1.0 pre-shifted)
        DataCopy(auxF[128], gIdxLn[128], 128u); // k_ln (+1.0 pre-shifted)
        SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);

        for (uint32_t t = 0u; t < S; ++t) {
            CopyL1ToUb_Fast(smF[t * 128u], bL1[IDX_QK_L1 + (t * 768u + 512u) * 4u], 16u);
        }
        SetFlag<HardEvent::MTE1_MTE3>(0); WaitFlag<HardEvent::MTE1_MTE3>(0);
        for (uint32_t t = 0u; t < S; ++t) {
            uint32_t posT = startPos + t;
            DataCopy(gSt[kRawBaseF + (posT & 15u) * 128u], smF[t * 128u], 128u);
        }
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
        SetFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(0);

        for (uint32_t t = 0u; t < S; ++t) {
            uint32_t posT = startPos + t;
            if ((posT & 3u) == 3u) {
                uint32_t bPos = posT - 3u;
                uint32_t bIdx = posT >> 2u;
                DataCopy(workF[0],   gSt[kRawBaseF + ((bPos + 0u) & 15u) * 128u], 128u);
                DataCopy(workF[128], gSt[kRawBaseF + ((bPos + 1u) & 15u) * 128u], 128u);
                DataCopy(workF[256], gSt[kRawBaseF + ((bPos + 2u) & 15u) * 128u], 128u);
                DataCopy(workF[384], gSt[kRawBaseF + ((bPos + 3u) & 15u) * 128u], 128u);
                DataCopy(auxF[256],  gSt[ropeCosBase + bPos * 32u], 32u);
                DataCopy(auxF[288],  gSt[ropeSinBase + bPos * 32u], 32u);
                SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
                {
                    __ubuf__ float* _wf  = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
                    __ubuf__ float* _kln = reinterpret_cast<__ubuf__ float*>(auxF[128].GetPhyAddr());
                    __ubuf__ float* _cs  = reinterpret_cast<__ubuf__ float*>(auxF[256].GetPhyAddr());
                    __ubuf__ float* _sn  = reinterpret_cast<__ubuf__ float*>(auxF[288].GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u, cnt32 = 32u, cnt1 = 1u;
                        Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                        Reg::MaskReg m32 = Reg::UpdateMask<float>(cnt32);
                        Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                        Reg::RegTensor<float> v0, v1, t0, t1, s0, r0v, vOne, sc, w0, w1, cs, sn, a0, a1;
                        Reg::Duplicate(vOne, 1.0f, m1);
                        Reg::LoadAlign(v0, _wf);        Reg::LoadAlign(t0, _wf + 128u); Reg::Add(v0, v0, t0, m64);
                        Reg::LoadAlign(t0, _wf + 256u); Reg::LoadAlign(t1, _wf + 384u); Reg::Add(t0, t0, t1, m64);
                        Reg::Add(v0, v0, t0, m64);      Reg::Muls(v0, v0, 0.25f, m64);
                        Reg::LoadAlign(v1, _wf + 64u);  Reg::LoadAlign(t0, _wf + 192u); Reg::Add(v1, v1, t0, m64);
                        Reg::LoadAlign(t0, _wf + 320u); Reg::LoadAlign(t1, _wf + 448u); Reg::Add(t0, t0, t1, m64);
                        Reg::Add(v1, v1, t0, m64);      Reg::Muls(v1, v1, 0.25f, m64);
                        Reg::Mul(s0, v0, v0, m64);      Reg::Mula(s0, v1, v1, m64);
                        Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                        Reg::Muls(r0v, r0v, 0.0078125f, m1);
                        Reg::Adds(r0v, r0v, 1e-6f, m1);
                        Reg::Sqrt(r0v, r0v, m1);
                        Reg::Div(r0v, vOne, r0v, m1);
                        Reg::Duplicate(sc, r0v, m64);
                        Reg::LoadAlign(w0, _kln); Reg::LoadAlign(w1, _kln + 64u);
                        Reg::Mul(v0, v0, sc, m64); Reg::Mul(v0, v0, w0, m64);
                        Reg::Mul(v1, v1, sc, m64); Reg::Mul(v1, v1, w1, m64);
                        // Recompute lanes 32..63 from the original inputs; a VF
                        // store followed by a load is not a dependency fence.
                        Reg::LoadAlign(a1, _wf + 32u);  Reg::LoadAlign(a0, _wf + 160u); Reg::Add(a1, a1, a0, m32);
                        Reg::LoadAlign(t0, _wf + 288u); Reg::LoadAlign(t1, _wf + 416u); Reg::Add(t0, t0, t1, m32);
                        Reg::Add(a1, a1, t0, m32); Reg::Muls(a1, a1, 0.25f, m32);
                        Reg::LoadAlign(a0, _kln + 32u);
                        Reg::Mul(a1, a1, sc, m32); Reg::Mul(a1, a1, a0, m32);
                        Reg::StoreAlign(_wf + 64u, v1, m64);
                        Reg::LoadAlign(cs, _cs); Reg::LoadAlign(sn, _sn);
                        Reg::Mul(t0, v0, cs, m32); Reg::Mul(t1, a1, sn, m32); Reg::Sub(t0, t0, t1, m32);
                        Reg::Mul(t1, a1, cs, m32); Reg::Mula(t1, v0, sn, m32);
                        Reg::StoreAlign(_wf,       t0, m32);
                        Reg::StoreAlign(_wf + 32u, t1, m32);
                    }
                }
                PipeBarrier<PIPE_V>();
                Cast(partialH[0], workF[0], RoundMode::CAST_NONE, 128);
                SetFlag<HardEvent::V_MTE2>(0); WaitFlag<HardEvent::V_MTE2>(0);
                if (bIdx < maxBlk) {
                    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                    DataCopy(gStH[kBlkBaseH + bIdx * 128u], partialH[0], 128u);
                    SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
                    SetFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(0);
                }
            }
        }

        int64_t tIdx1 = GetSystemCycle();
        xray24[14] += tIdx1 - tIdx0;
        const uint32_t safeBlkEnd = (S == 1u) ? ((startPos + 1u) >> 2u) : (startPos >> 2u);
        outSafeEnd = safeBlkEnd << 2u;
        constexpr uint32_t K_keep = 508u;
        const bool exportL23 = (qsaIdx == 5u && flStepTag != 0u && df2_state_gm != nullptr);
        const uint32_t denseLimit = exportL23 ? K_keep : (K_keep + 16u);
        // Dense bypass for short contexts (<= budget + 64 tokens -> 0 accuracy loss, faster dense!)
        if (safeBlkEnd <= denseLimit || safeBlkEnd > 4608u) {
            return 0u;
        }

        // One strict score source: the anchor. Only S1 includes its own completed block.
        constexpr uint32_t nScoreTok = 1u, M_IDX = 16u;
        const uint32_t M_TILES_I = M_IDX >> 4u;
        const uint32_t nIdxCh    = (safeBlkEnd + 255u) >> 8u;
        const uint32_t padN      = nIdxCh * 256u; // <= 4608
        LocalTensor<half> aL1H = aBufL1.Get<half>();
        LocalTensor<half> aL0H = aBufL0.Get<half>();
        LocalTensor<half> bL0H = bBufL0.Get<half>();
        LocalTensor<half> cL0H = cBufL0.Get<half>();
        LocalTensor<half> workH = workUb.Get<half>();

        // Finalizing a block reads workF[0..511] on V. The Q copy below
        // reuses it on MTE1, independently of the GM/rope MTE2 dependencies.
        SetFlag<HardEvent::V_MTE1>(4); WaitFlag<HardEvent::V_MTE1>(4);
        // q_ln already in auxF[0..127]; load RoPE cos -> auxF[128..383], sin -> auxF[384..639], Q_idx from on-chip bL1!
        DataCopy(auxF[128], gSt[ropeCosBase + startPos * 32u], nScoreTok * 32u);
        DataCopy(auxF[384], gSt[ropeSinBase + startPos * 32u], nScoreTok * 32u);
        for (uint32_t t = 0u; t < nScoreTok; ++t) {
            CopyL1ToUb_Fast(workF[t * 512u], bL1[IDX_QK_L1 + t * 768u * 4u], 64u);
        }
        Duplicate(smH[0], static_cast<half>(0.0f), M_IDX * 128u);
        SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
        SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
        PipeBarrier<PIPE_V>();

        {
            const int32_t totQ = static_cast<int32_t>(nScoreTok * 512u);
            const uint32_t nHeads = nScoreTok * 4u;
            Mul(workF[4096], workF[0], workF[0], totQ);
            PipeBarrier<PIPE_V>();
            BlockReduceSum(partialF[0], workF[4096], static_cast<int32_t>(nScoreTok * 8u), 64, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(partialF[512], partialF[0], 16, static_cast<int32_t>(nHeads), 1, 1, 2);
            PipeBarrier<PIPE_V>();
            Muls(partialF[512], partialF[512], 0.0078125f, 32);
            PipeBarrier<PIPE_V>();
            Adds(partialF[512], partialF[512], 1e-6f, 32);
            PipeBarrier<PIPE_V>();
            Sqrt(partialF[544], partialF[512], 32);
            PipeBarrier<PIPE_V>();
            Duplicate(partialF[576], 1.0f, 32);
            PipeBarrier<PIPE_V>();
            Div(partialF[576], partialF[576], partialF[544], 32);
            PipeBarrier<PIPE_V>();
            {
                __ubuf__ float* _wf  = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
                __ubuf__ float* _qln = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
                __ubuf__ float* _inv = reinterpret_cast<__ubuf__ float*>(partialF[576].GetPhyAddr());
                uint32_t _S = nScoreTok;
                __VEC_SCOPE__ {
                    uint32_t cnt64 = 64u, cnt32 = 32u;
                    Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                    Reg::MaskReg m32 = Reg::UpdateMask<float>(cnt32);
                    Reg::RegTensor<float> w0, w1, v0, v1, cs, sn, r0, r1, a0, a1;
                    Reg::LoadAlign(w0, _qln); Reg::LoadAlign(w1, _qln + 64u);
                    #pragma nounroll
                    for (uint32_t t = 0u; t < _S; ++t) {
                        Reg::LoadAlign(cs, _qln + 128u + t * 32u);
                        Reg::LoadAlign(sn, _qln + 384u + t * 32u);
                        #pragma nounroll
                        for (uint32_t h = 0u; h < 4u; ++h) {
                            uint32_t idx = t * 4u + h;
                            float inv = _inv[idx];
                            uint32_t o = idx * 128u;
                            Reg::LoadAlign(v0, _wf + o);
                            Reg::LoadAlign(v1, _wf + o + 64u);
                            Reg::Muls(v0, v0, inv, m64); Reg::Mul(v0, v0, w0, m64);
                            Reg::Muls(v1, v1, inv, m64); Reg::Mul(v1, v1, w1, m64);
                            Reg::LoadAlign(a1, _wf + o + 32u); Reg::LoadAlign(a0, _qln + 32u);
                            Reg::Muls(a1, a1, inv, m32); Reg::Mul(a1, a1, a0, m32);
                            Reg::StoreAlign(_wf + o + 64u, v1, m64);
                            Reg::Mul(r0, v0, cs, m32); Reg::Mul(r1, a1, sn, m32); Reg::Sub(r0, r0, r1, m32);
                            Reg::Mul(r1, a1, cs, m32); Reg::Mula(r1, v0, sn, m32);
                            Reg::StoreAlign(_wf + o,       r0, m32);
                            Reg::StoreAlign(_wf + o + 32u, r1, m32);
                        }
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            // Causal decay [1.0, 0.75, 0.50, 0.25] on Q_idx[t=1..3] (positive homogeneity of ReLU(w_t * q_t @ k_b) == w_t * ReLU(q_t @ k_b)!)
        }
        Cast(partialH[0], workF[0], RoundMode::CAST_NONE, static_cast<int32_t>(nScoreTok * 512u));
        PipeBarrier<PIPE_V>();
        {
            __ubuf__ half* _qRow = reinterpret_cast<__ubuf__ half*>(partialH[0].GetPhyAddr());
            __ubuf__ half* _qZz  = reinterpret_cast<__ubuf__ half*>(smH[0].GetPhyAddr());
            uint32_t _nR = nScoreTok * 4u;
            __VEC_SCOPE__ {
                uint32_t cnt16 = 16u; Reg::MaskReg m16 = Reg::UpdateMask<half>(cnt16);
                Reg::RegTensor<half> v;
                #pragma nounroll
                for (uint32_t r = 0u; r < _nR; ++r) {
                    uint32_t mt = r >> 4u, m0 = r & 15u;
                    #pragma nounroll
                    for (uint32_t k1 = 0u; k1 < 8u; ++k1) {
                        Reg::LoadAlign(v, _qRow + r * 128u + k1 * 16u);
                        Reg::StoreAlign(_qZz + mt * 2048u + (k1 * 16u + m0) * 16u, v, m16);
                    }
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1H[0].GetPhyAddr()),
                          reinterpret_cast<__ubuf__ void*>(smH[0].GetPhyAddr()),
                          0, 1u, static_cast<uint16_t>(M_TILES_I * 128u), 0, 0);
#endif
        PipeBarrier<PIPE_ALL>();
        LoadData2DParams lpQ{};
        lpQ.startIndex = 0; lpQ.repeatTimes = static_cast<uint8_t>(M_TILES_I * 8u);
        lpQ.srcStride = 1; lpQ.dstGap = 0; lpQ.ifTranspose = false;
        LoadData(aL0H[0], aL1H[0], lpQ);
        PipeBarrier<PIPE_ALL>();

        // Overlapped Cube Q_idx [M_IDX, 128] @ K_blk^T [128, 256] + Vector ReLU/4-head/Max_t -> smF[0..padN-1]!
        // bBufL1[0..256K): K_blk RING4 (4 x 64K); bBufL1[256K..288K): Fixpipe out ping-pong (2 x 16K)!
        constexpr uint32_t IDX_RING = 4u;
        constexpr uint32_t IDX_OUT_L1_H = 131072u; // byte 262,144 (above 4x64K=262,144)
        const uint32_t preCh = (nIdxCh < (IDX_RING - 1u)) ? nIdxCh : (IDX_RING - 1u);
        MmadParams mmIdx{}; mmIdx.m = M_IDX; mmIdx.k = 128u; mmIdx.n = 256u; mmIdx.cmatrixInitVal = true;
        const half zH = static_cast<half>(0.0f);

        for (uint32_t p = 0u; p < preCh; ++p) {
            uint32_t b0c = p * 256u;
            uint16_t cl  = static_cast<uint16_t>((safeBlkEnd - b0c < 256u) ? (safeBlkEnd - b0c) : 256u);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_gm_to_cbuf_multi_nd2nz_b16(
                reinterpret_cast<__cbuf__ half*>(bL1Half[p * 32768u].GetPhyAddr()),
                reinterpret_cast<__gm__   half*>(state_gm + static_cast<uint64_t>(kBlkBaseH + b0c * 128u) * 2ULL),
                0, 1u, cl, 128u, 0u, 128u, 256u, 1u, 0u);
#endif
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        for (uint32_t p = preCh; p < IDX_RING; ++p) SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
        SetFlag<HardEvent::MTE1_FIX>(0); SetFlag<HardEvent::MTE1_FIX>(1);
        SetFlag<HardEvent::FIX_M>(0);

#define V67C_LAUNCH_IDX_CUBE(CH_I) do { \
    uint32_t _ci = (CH_I); uint32_t _sl = _ci & 3u; uint32_t _opp = _ci & 1u; \
    uint32_t _pf = (_ci + (IDX_RING - 1u)) & 3u; \
    if (_ci + (IDX_RING - 1u) < nIdxCh) { \
        uint32_t _bN = (_ci + (IDX_RING - 1u)) * 256u; \
        uint16_t _cN = static_cast<uint16_t>((safeBlkEnd - _bN < 256u) ? (safeBlkEnd - _bN) : 256u); \
        WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(_pf)); \
        copy_gm_to_cbuf_multi_nd2nz_b16( \
            reinterpret_cast<__cbuf__ half*>(bL1Half[_pf * 32768u].GetPhyAddr()), \
            reinterpret_cast<__gm__   half*>(state_gm + static_cast<uint64_t>(kBlkBaseH + _bN * 128u) * 2ULL), \
            0, 1u, _cN, 128u, 0u, 128u, 256u, 1u, 0u); \
        SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(_pf)); \
    } \
    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(_sl)); \
    load_cbuf_to_cb( \
        reinterpret_cast<__cb__ half*>(bL0H[0].GetPhyAddr()), \
        reinterpret_cast<__cbuf__ half*>(bL1Half[_sl * 32768u].GetPhyAddr()), \
        0, 128u, 1u, 0u, 0u, inc); \
    SetFlag<HardEvent::MTE1_M>(0); \
    SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(_sl)); \
    WaitFlag<HardEvent::FIX_M>(0); \
    WaitFlag<HardEvent::MTE1_M>(0); \
    Mmad(cL0H[0], aL0H[0], bL0H[0], mmIdx); \
    SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0); \
    WaitFlag<HardEvent::MTE1_FIX>(static_cast<uint8_t>(_opp)); \
    copy_matrix_cc_to_cbuf( \
        reinterpret_cast<__cbuf__ half*>(bL1Half[IDX_OUT_L1_H + _opp * 8192u].GetPhyAddr()), \
        reinterpret_cast<__cc__ half*>(cL0H[0].GetPhyAddr()), \
        0, 256u, static_cast<uint16_t>(M_IDX), 256u, static_cast<uint16_t>(M_IDX), \
        0, 0, 0ULL, 0, false, true, 0ULL, 0, false, false, 0, false, false, false, false); \
    SetFlag<HardEvent::FIX_MTE1>(static_cast<uint8_t>(_opp)); \
    SetFlag<HardEvent::FIX_M>(0); \
} while (0)

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        V67C_LAUNCH_IDX_CUBE(0u);
#endif
        for (uint32_t ch = 0u; ch < nIdxCh; ++ch) {
            uint32_t opp = ch & 1u;
            WaitFlag<HardEvent::FIX_MTE1>(static_cast<uint8_t>(opp));
            // FIX alternates L1 slots but MTE1 always writes partialH[0].
            if (ch) WaitFlag<HardEvent::V_MTE1>(4);
            CopyL1ToUb_Fast(partialH[0], bL1Half[IDX_OUT_L1_H + opp * 8192u], static_cast<uint16_t>(M_IDX * 16u));
            SetFlag<HardEvent::MTE1_V>(0);
            SetFlag<HardEvent::MTE1_FIX>(static_cast<uint8_t>(opp));
            if (ch + 1u < nIdxCh) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                V67C_LAUNCH_IDX_CUBE(ch + 1u);
#endif
            }
            WaitFlag<HardEvent::MTE1_V>(0);
            {
                __ubuf__ half* _ph = reinterpret_cast<__ubuf__ half*>(partialH[0].GetPhyAddr());
                __ubuf__ half* _oh = reinterpret_cast<__ubuf__ half*>(workH[0].GetPhyAddr());
                uint32_t _S = nScoreTok;
                __VEC_SCOPE__ {
                    uint32_t cnt128 = 128u; Reg::MaskReg m128 = Reg::UpdateMask<half>(cnt128);
                    Reg::RegTensor<half> h0, h1, h2, h3, sum, best0, best1;
                    Reg::LoadAlign(h0, _ph + 0u);   Reg::Maxs(h0, h0, zH, m128);
                    Reg::LoadAlign(h1, _ph + 256u); Reg::Maxs(h1, h1, zH, m128); Reg::Add(best0, h0, h1, m128);
                    Reg::LoadAlign(h2, _ph + 512u); Reg::Maxs(h2, h2, zH, m128); Reg::Add(best0, best0, h2, m128);
                    Reg::LoadAlign(h3, _ph + 768u); Reg::Maxs(h3, h3, zH, m128); Reg::Add(best0, best0, h3, m128);
                    Reg::LoadAlign(h0, _ph + 128u); Reg::Maxs(h0, h0, zH, m128);
                    Reg::LoadAlign(h1, _ph + 384u); Reg::Maxs(h1, h1, zH, m128); Reg::Add(best1, h0, h1, m128);
                    Reg::LoadAlign(h2, _ph + 640u); Reg::Maxs(h2, h2, zH, m128); Reg::Add(best1, best1, h2, m128);
                    Reg::LoadAlign(h3, _ph + 896u); Reg::Maxs(h3, h3, zH, m128); Reg::Add(best1, best1, h3, m128);
                    #pragma nounroll
                    for (uint32_t t = 1u; t < _S; ++t) {
                        uint32_t tb = t * 1024u;
                        Reg::LoadAlign(h0, _ph + tb + 0u);   Reg::Maxs(h0, h0, zH, m128);
                        Reg::LoadAlign(h1, _ph + tb + 256u); Reg::Maxs(h1, h1, zH, m128); Reg::Add(sum, h0, h1, m128);
                        Reg::LoadAlign(h2, _ph + tb + 512u); Reg::Maxs(h2, h2, zH, m128); Reg::Add(sum, sum, h2, m128);
                        Reg::LoadAlign(h3, _ph + tb + 768u); Reg::Maxs(h3, h3, zH, m128); Reg::Add(sum, sum, h3, m128);
                        Reg::Max(best0, best0, sum, m128);
                        Reg::LoadAlign(h0, _ph + tb + 128u); Reg::Maxs(h0, h0, zH, m128);
                        Reg::LoadAlign(h1, _ph + tb + 384u); Reg::Maxs(h1, h1, zH, m128); Reg::Add(sum, h0, h1, m128);
                        Reg::LoadAlign(h2, _ph + tb + 640u); Reg::Maxs(h2, h2, zH, m128); Reg::Add(sum, sum, h2, m128);
                        Reg::LoadAlign(h3, _ph + tb + 896u); Reg::Maxs(h3, h3, zH, m128); Reg::Add(sum, sum, h3, m128);
                        Reg::Max(best1, best1, sum, m128);
                    }
                    Reg::StoreAlign(_oh,        best0, m128);
                    Reg::StoreAlign(_oh + 128u, best1, m128);
                }
            }
            if (ch + 1u < nIdxCh) SetFlag<HardEvent::V_MTE1>(4);
            PipeBarrier<PIPE_V>();
            Cast(smF[ch * 256u], workH[0], RoundMode::CAST_NONE, 256);
            PipeBarrier<PIPE_V>();
        }
#undef V67C_LAUNCH_IDX_CUBE
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::MTE1_FIX>(0); WaitFlag<HardEvent::MTE1_FIX>(1);
        for (uint32_t p = 0u; p < IDX_RING; ++p) WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
        PipeBarrier<PIPE_ALL>();
        int64_t tIdx2 = GetSystemCycle();
        xray24[15] += tIdx2 - tIdx1;

        // Issue #13 FreeLong L23 score export (~8 KB at 8K): export raw pre-pin L23 block scores
        // and ring DF2_FL_L23_DOORBELL so Host FreeLong worker overlaps behind L24..L35!
        if (exportL23 && safeBlkEnd > 0u) {
            GlobalTensor<float> gFlSc;
            gFlSc.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(df2_state_gm), DF2_STATE_FLOATS);
            uint32_t copyN = (safeBlkEnd + 7u) & ~7u;
            if (copyN > 4608u) copyN = 4608u;
            DataCopy(gFlSc[DF2_FL_L23_SCORES], smF[0], copyN);
            SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
            DataCopy(workF[0], gFlSc[DF2_FL_L23_SCORES + (copyN > 16u ? (copyN - 16u) : 0u)], 16u);
            GlobalTensor<uint32_t> gFlU;
            gFlU.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(df2_state_gm), DF2_STATE_FLOATS);
            LocalTensor<uint32_t> db = auxUb.Get<uint32_t>()[0];
            db.SetValue(0, flStepTag);
            db.SetValue(1, safeBlkEnd);
            db.SetValue(2, startPos);
            db.SetValue(3, S);
            for (uint32_t di = 4u; di < 16u; ++di) db.SetValue(di, 0u);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gFlU[DF2_FL_L23_DOORBELL], db[0], 16u);
            SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
            DataCopy(db[0], gFlU[DF2_FL_L23_DOORBELL], 16u);
            PipeBarrier<PIPE_ALL>();
        }

        if (safeBlkEnd < padN) {
            for (uint32_t i = safeBlkEnd; i < padN; ++i) smF.SetValue(i, -1e9f);
            PipeBarrier<PIPE_ALL>();
        }

        // Stage 3: 4-Pass 8-Way Exact IEEE-754 Binary-Tree VF (12 exact levels, ZERO Select scratch, ZERO PIPE_ALL!)
        LocalTensor<uint8_t>  geMaskU8  = partialUb.Get<uint8_t>()[0];
        LocalTensor<uint32_t> geMaskU32 = partialUb.Get<uint32_t>()[0];
        LocalTensor<uint8_t>  gtMaskU8  = partialUb.Get<uint8_t>()[576];
        LocalTensor<uint32_t> gtMaskU32 = partialUb.Get<uint32_t>()[144];
        ReduceMax(auxF[64], smF[0], workF[0], static_cast<int32_t>(padN), false);
        SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
        float lo = 0.0f;
        float hi = auxF.GetValue(64);
        if (hi < 0.0f) hi = 0.0f;
        // Mandatory 16-block (64-token) local causal window (pinned strictly > hi AFTER ReduceMax so 12-level tree keeps full [0, hi] resolution!)
        if (safeBlkEnd > 16u) {
            const float pinVal = hi + 16.0f;
            for (uint32_t b = safeBlkEnd - 16u; b < safeBlkEnd; ++b) smF.SetValue(b, pinVal);
            PipeBarrier<PIPE_ALL>();
        }

        __ubuf__ float* _sm  = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
        __ubuf__ float* _cnt = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
        const uint32_t nVec  = padN >> 6u;
        for (uint32_t pass = 0u; pass < 4u; ++pass) {
            float m4 = 0.5f * (lo + hi);
            float m2 = 0.5f * (lo + m4);
            float m6 = 0.5f * (m4 + hi);
            float m1 = 0.5f * (lo + m2);
            float m3 = 0.5f * (m2 + m4);
            float m5 = 0.5f * (m4 + m6);
            float m7 = 0.5f * (m6 + hi);
            __VEC_SCOPE__ {
                uint32_t cnt64 = 64u, cnt1 = 1u;
                Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                Reg::MaskReg m1m = Reg::UpdateMask<float>(cnt1);
                Reg::MaskReg pm;
                Reg::RegTensor<float> x, vOne, vZero, sel, c1, c2, c3, c4, c5, c6, c7, r0;
                Reg::Duplicate(vOne,  1.0f, m64);
                Reg::Duplicate(vZero, 0.0f, m64);
                Reg::Duplicate(c1, 0.0f, m64); Reg::Duplicate(c2, 0.0f, m64);
                Reg::Duplicate(c3, 0.0f, m64); Reg::Duplicate(c4, 0.0f, m64);
                Reg::Duplicate(c5, 0.0f, m64); Reg::Duplicate(c6, 0.0f, m64);
                Reg::Duplicate(c7, 0.0f, m64);
                #pragma nounroll
                for (uint32_t i = 0u; i < nVec; ++i) {
                    Reg::LoadAlign(x, _sm + i * 64u);
                    Reg::CompareScalar<float, CMPMODE::GE>(pm, x, m1, m64); Reg::Select(sel, vOne, vZero, pm); Reg::Add(c1, c1, sel, m64);
                    Reg::CompareScalar<float, CMPMODE::GE>(pm, x, m2, m64); Reg::Select(sel, vOne, vZero, pm); Reg::Add(c2, c2, sel, m64);
                    Reg::CompareScalar<float, CMPMODE::GE>(pm, x, m3, m64); Reg::Select(sel, vOne, vZero, pm); Reg::Add(c3, c3, sel, m64);
                    Reg::CompareScalar<float, CMPMODE::GE>(pm, x, m4, m64); Reg::Select(sel, vOne, vZero, pm); Reg::Add(c4, c4, sel, m64);
                    Reg::CompareScalar<float, CMPMODE::GE>(pm, x, m5, m64); Reg::Select(sel, vOne, vZero, pm); Reg::Add(c5, c5, sel, m64);
                    Reg::CompareScalar<float, CMPMODE::GE>(pm, x, m6, m64); Reg::Select(sel, vOne, vZero, pm); Reg::Add(c6, c6, sel, m64);
                    Reg::CompareScalar<float, CMPMODE::GE>(pm, x, m7, m64); Reg::Select(sel, vOne, vZero, pm); Reg::Add(c7, c7, sel, m64);
                }
                Reg::Reduce<Reg::ReduceType::SUM>(r0, c1, m64); Reg::StoreAlign(_cnt + 0u,  r0, m1m);
                Reg::Reduce<Reg::ReduceType::SUM>(r0, c2, m64); Reg::StoreAlign(_cnt + 8u,  r0, m1m);
                Reg::Reduce<Reg::ReduceType::SUM>(r0, c3, m64); Reg::StoreAlign(_cnt + 16u, r0, m1m);
                Reg::Reduce<Reg::ReduceType::SUM>(r0, c4, m64); Reg::StoreAlign(_cnt + 24u, r0, m1m);
                Reg::Reduce<Reg::ReduceType::SUM>(r0, c5, m64); Reg::StoreAlign(_cnt + 32u, r0, m1m);
                Reg::Reduce<Reg::ReduceType::SUM>(r0, c6, m64); Reg::StoreAlign(_cnt + 40u, r0, m1m);
                Reg::Reduce<Reg::ReduceType::SUM>(r0, c7, m64); Reg::StoreAlign(_cnt + 48u, r0, m1m);
            }
            SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
            uint32_t k4 = static_cast<uint32_t>(auxF.GetValue(24u) + 0.5f);
            if (k4 >= K_keep) {
                lo = m4;
                uint32_t k6 = static_cast<uint32_t>(auxF.GetValue(40u) + 0.5f);
                if (k6 >= K_keep) {
                    lo = m6;
                    uint32_t k7 = static_cast<uint32_t>(auxF.GetValue(48u) + 0.5f);
                    if (k7 >= K_keep) lo = m7; else hi = m7;
                } else {
                    hi = m6;
                    uint32_t k5 = static_cast<uint32_t>(auxF.GetValue(32u) + 0.5f);
                    if (k5 >= K_keep) lo = m5; else hi = m5;
                }
            } else {
                hi = m4;
                uint32_t k2 = static_cast<uint32_t>(auxF.GetValue(8u) + 0.5f);
                if (k2 >= K_keep) {
                    lo = m2;
                    uint32_t k3 = static_cast<uint32_t>(auxF.GetValue(16u) + 0.5f);
                    if (k3 >= K_keep) lo = m3; else hi = m3;
                } else {
                    hi = m2;
                    uint32_t k1 = static_cast<uint32_t>(auxF.GetValue(0u) + 0.5f);
                    if (k1 >= K_keep) lo = m1; else hi = m1;
                }
            }
        }

        CompareScalar(gtMaskU8, smF[0], hi, CMPMODE::GT, padN);
        CompareScalar(geMaskU8, smF[0], lo, CMPMODE::GE, padN);
        {
            __VEC_SCOPE__ {
                uint32_t cnt64 = 64u, cnt1 = 1u;
                Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                Reg::MaskReg m1m = Reg::UpdateMask<float>(cnt1);
                Reg::MaskReg pm;
                Reg::RegTensor<float> x, vOne, vZero, sel, cGt, r0;
                Reg::Duplicate(vOne, 1.0f, m64); Reg::Duplicate(vZero, 0.0f, m64);
                Reg::Duplicate(cGt, 0.0f, m64);
                #pragma nounroll
                for (uint32_t i = 0u; i < nVec; ++i) {
                    Reg::LoadAlign(x, _sm + i * 64u);
                    Reg::CompareScalar<float, CMPMODE::GT>(pm, x, hi, m64);
                    Reg::Select(sel, vOne, vZero, pm);
                    Reg::Add(cGt, cGt, sel, m64);
                }
                Reg::Reduce<Reg::ReduceType::SUM>(r0, cGt, m64);
                Reg::StoreAlign(_cnt, r0, m1m);
            }
        }
        SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
        const uint32_t nStrict = static_cast<uint32_t>(auxF.GetValue(0u) + 0.5f);

        // Single-pass streaming chunk-split RLE directly into auxUb[5376..7359] (ZERO selBlkU16 UB round-trip!)
        LocalTensor<uint16_t> runStartU16 = auxUb.Get<uint16_t>()[2688]; // bytes 5376..6655 (640 x 2B)
        LocalTensor<uint8_t>  runRowsU8   = auxUb.Get<uint8_t>()[6656];  // bytes 6656..7295 (640 x 1B)
        LocalTensor<uint16_t> chunkOffU16 = auxUb.Get<uint16_t>()[3648]; // bytes 7296..7359 (32 x 2B)

        const uint32_t nWords   = (safeBlkEnd + 31u) >> 5u;
        const uint32_t lastMask = ((safeBlkEnd & 31u) == 0u) ? 0xFFFFFFFFu : ((1u << (safeBlkEnd & 31u)) - 1u);
        uint32_t remTie  = (K_keep > nStrict) ? (K_keep - nStrict) : 0u;
        uint32_t nPicked = 0u;
        uint32_t rCnt    = 0u;
        uint32_t runSt   = 0u;
        uint32_t runLen  = 0u;
        for (uint32_t w = 0u; w < nWords && nPicked < K_keep; ++w) {
            uint32_t mS = gtMaskU32.GetValue(w);
            uint32_t mE = geMaskU32.GetValue(w);
            if (w + 1u == nWords) { mS &= lastMask; mE &= lastMask; }
            uint32_t mT = mE & ~mS;
            uint32_t mTake = mS;
            while (mT != 0u && remTie > 0u) {
                uint32_t lsb = mT & (~mT + 1u);
                mTake |= lsb;
                mT ^= lsb;
                --remTie;
            }
            while (mTake != 0u && nPicked < K_keep) {
                uint32_t bit = static_cast<uint32_t>(__builtin_ctz(mTake));
                uint32_t blk = (w << 5u) + bit;
                mTake &= (mTake - 1u);
                if ((nPicked & 31u) == 0u) {
                    if (runLen > 0u) {
                        runStartU16.SetValue(rCnt, static_cast<uint16_t>(runSt));
                        runRowsU8.SetValue(rCnt, static_cast<uint8_t>(runLen << 2u));
                        ++rCnt;
                    }
                    chunkOffU16.SetValue(nPicked >> 5u, static_cast<uint16_t>(rCnt));
                    runSt  = blk;
                    runLen = 1u;
                } else if (blk == runSt + runLen) {
                    ++runLen;
                } else {
                    runStartU16.SetValue(rCnt, static_cast<uint16_t>(runSt));
                    runRowsU8.SetValue(rCnt, static_cast<uint8_t>(runLen << 2u));
                    ++rCnt;
                    runSt  = blk;
                    runLen = 1u;
                }
                ++nPicked;
            }
        }
        if (runLen > 0u) {
            runStartU16.SetValue(rCnt, static_cast<uint16_t>(runSt));
            runRowsU8.SetValue(rCnt, static_cast<uint8_t>(runLen << 2u));
            ++rCnt;
        }
        const uint32_t nSelChunks = (nPicked + 31u) >> 5u;
        chunkOffU16.SetValue(nSelChunks, static_cast<uint16_t>(rCnt));
        PipeBarrier<PIPE_ALL>();
        if (nPicked == K_keep) ++sparseLayers;
        xray24[16] += GetSystemCycle() - tIdx2;
        return nSelChunks;
    }

    // Fast In-Place FP32 QSA (ZERO KV history copy + batched 16-head dot-products!)
    __aicore__ __attribute__((noinline)) void RunQsa(uint32_t tb, uint32_t stOff, uint32_t pos, uint32_t maxCtx,
                                                     uint32_t aFmt, uint32_t bFmt, uint32_t kvFmt,
                                                     uint32_t aOff, uint32_t bOff, uint32_t kOff, uint32_t vOff,
                                                     uint32_t qNormOff, uint32_t kNormOff) {
        int64_t t0 = GetSystemCycle();
        int64_t txKv = t0;
        {
            if (aFmt == 9u && kvFmt == 9u) {
                GemvFlexW4_B128_QKV_S1(tb, aOff, kOff, vOff, SCR_X, SCR_QKVZ, SCR_KCUR, SCR_VCUR);
            } else {
                GemvSymW4_B128_QKV(tb, aOff, kOff, vOff, SCR_X, SCR_QKVZ, SCR_KCUR, SCR_VCUR);
            }
            txKv = GetSystemCycle();
            if (cmdHdr.GetValue(18) == 2) xray[8] += txKv - t0;
        }
        int64_t txQsa0E = GetSystemCycle();
        pmu[2] += txQsa0E - t0;

        int64_t t1 = GetSystemCycle();
        uint32_t sparseSelChS1 = 0u, sparseSafeEndS1 = 0u;
        {
            uint32_t flS1 = static_cast<uint32_t>(cmdHdr.GetValue(3));
            if (((flS1 & 524288u) != 0u) && ((flS1 & 2048u) != 0u)) {
                sparseSelChS1 = RunSparseIndexer_Prepare(curLayerIdx >> 2u, pos, maxCtx, 1u, SCR_X, flS1, sparseSafeEndS1);
            }
        }
        GlobalTensor<float> gQn, gKn;
        gQn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[tb] + qNormOff), 256u);
        gKn.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[tb] + kNormOff), 256u);
        DataCopy(auxF[0],   gQn[0], 256u);
        DataCopy(auxF[256], gKn[0], 256u);
        DataCopy(workF[0],  gSt[SCR_QKVZ], 8192u);
        DataCopy(smF[0],    gSt[SCR_KCUR], 512u);
        DataCopy(smF[512],  gSt[SCR_VCUR], 512u);
        PipeBarrier<PIPE_ALL>();

        // V15 BATCHED 16-HEAD QSA (ZERO per-head PIPE_ALL, VECTOR RoPE, ZERO 256-tail scalar loop!)
        // Pack 16 Q heads [0..4095] -> smF[2048..6143] & 16 Gate heads -> partialF[0..4095] (or gSt[SCR_GHEAD])
        // First do 2 K heads in smF[0..511] (leaves smF[512..1023] = V intact!):
        Mul(smF[1024], smF[0], smF[0], 512);
        PipeBarrier<PIPE_V>();
        BlockReduceSum(partialF[0], smF[1024], 8, 64, 1, 1, 8); // 8*8=64 floats (32 per K head)
        PipeBarrier<PIPE_V>();
        WholeReduceSum(partialF[64], partialF[0], 32, 2, 1, 1, 4); // 2 K head sums at partialF[64..65]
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
        for (uint32_t kh = 0; kh < 2u; ++kh) {
            Mul(smF[kh * 256u], smF[kh * 256u], auxF[256], 256);
        }
        PipeBarrier<PIPE_V>();
        // Vector RoPE on K[0..1] (32-float vector ops, ZERO scalar loops!)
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
        const bool fp16Kv = (static_cast<uint32_t>(cmdHdr.GetValue(3)) & 2048u) != 0u;
        uint32_t kBase  = stOff;
        uint32_t vBase  = stOff + maxCtx * 512u;
        uint32_t kBaseH = stOff * 2u;
        uint32_t vBaseH = stOff * 2u + maxCtx * 512u;
        if (fp16Kv) {
            Cast(partialH[0], smF[0], RoundMode::CAST_NONE, 1024);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gStH[kBaseH + pos * 512u], partialH[0],   512u);
            DataCopy(gStH[vBaseH + pos * 512u], partialH[512], 512u);
        } else {
            DataCopy(gSt[kBase + pos * 512u], smF[0],   512u);
            DataCopy(gSt[vBase + pos * 512u], smF[512], 512u);
        }
        PipeBarrier<PIPE_ALL>();

        // Now batch ALL 16 Q heads in workF[qh*512 .. +255] & pack Q->smF[0..4095], Gate->smF[4096..8191]!
        // Square all 8192 floats -> wait, we only need Q (even 256-blocks of workF)!
        for (uint32_t qh = 0; qh < 16u; ++qh) {
            Mul(smF[qh * 256u], workF[qh * 512u], workF[qh * 512u], 256);
        }
        PipeBarrier<PIPE_V>();
        BlockReduceSum(partialF[0], smF[0], 64, 64, 1, 1, 8); // 4096 -> 512 floats (32 per Q head!)
        PipeBarrier<PIPE_V>();
        WholeReduceSum(smF[4096], partialF[0], 32, 16, 1, 1, 4); // 16 Q head sums at smF[4096..4111]!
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
        for (uint32_t qh = 0; qh < 16u; ++qh) {
            Mul(smF[qh * 256u], smF[qh * 256u], auxF[0], 256);
        }
        PipeBarrier<PIPE_V>();
        // Vector RoPE on ALL 16 Q heads (1 single PipeBarrier across all 16 heads!)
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
        // Compact Gate from workF[qh*512 + 256] -> workF[4096 + qh*256], and Q from smF[0..4095] -> workF[0..4095]!
        // Save Gate to partialF[0..4095] first so workF[0..4095] isn't clobbered!
        for (uint32_t qh = 0; qh < 16u; ++qh) {
            Adds(partialF[qh * 256u], workF[qh * 512u + 256u], 0.0f, 256);
        }
        PipeBarrier<PIPE_V>();
        Adds(workF[0],    smF[0],      0.0f, 4096);
        Adds(workF[4096], partialF[0], 0.0f, 4096);
        PipeBarrier<PIPE_ALL>();

        uint32_t seqLen = pos + 1u;
        if (fp16Kv && seqLen >= 256u) {
            RunQsaFlashCubeFp16(stOff, pos, maxCtx, 1u, true, sparseSelChS1, sparseSafeEndS1);
        } else {
        const float qSc = 0.0625f;
        uint32_t nBlks = (seqLen + 255u) >> 8u;
        LocalTensor<float> bL1F = bBufL1.Get<float>();
        float qMx[16], qSum[16];
        for (uint32_t qh = 0; qh < 16u; ++qh) { qMx[qh] = -1e30f; qSum[qh] = 0.0f; }

        // Patch C4b: 8-token (16 KiB) double-buffered GM->UB DataCopy + 2-head register-resident FP32 Q*K & P*V!
        // Pass 1: Double-buffered 8-token K DMA (smF[0]/partialF[0]) + 2-head fused Q*K + global max across blocks
        for (uint32_t blk = 0; blk < nBlks; ++blk) {
            uint32_t t0 = blk * 256u;
            uint32_t blen = (seqLen - t0 < 256u) ? (seqLen - t0) : 256u;
            uint32_t padLen = (blen + 63u) & ~63u;
            uint32_t nChunks = (blen + 7u) >> 3u;
            SetFlag<HardEvent::V_MTE2>(0); SetFlag<HardEvent::V_MTE2>(1);
            WaitFlag<HardEvent::V_MTE2>(0);
            uint32_t cLen0 = (blen < 8u) ? blen : 8u;
            if (fp16Kv) DataCopy(partialH[0], gStH[kBaseH + t0 * 512u], cLen0 * 512u);
            else        DataCopy(smF[0],      gSt[kBase  + t0 * 512u], cLen0 * 512u);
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
                        DataCopy(partialH[pn * 4096u], gStH[kBaseH + (t0 + (c + 1u) * 8u) * 512u], nLen * 512u);
                    } else {
                        if (pn == 0u) { DataCopy(smF[0],      gSt[kBase + (t0 + (c + 1u) * 8u) * 512u], nLen * 512u); }
                        else          { DataCopy(partialF[0], gSt[kBase + (t0 + (c + 1u) * 8u) * 512u], nLen * 512u); }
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
                for (uint32_t qh = 0; qh < 16u; ++qh) {
                    uint32_t s0 = 4096u + qh * 256u;
                    for (uint32_t i = blen; i < padLen; ++i) smF.SetValue(s0 + i, -1e30f);
                }
                PipeBarrier<PIPE_ALL>();
            }
            for (uint32_t qh = 0; qh < 16u; ++qh) {
                ReduceMax(auxF[1024u + qh * 8u], smF[4096u + qh * 256u], auxF[qh * 64u], static_cast<int32_t>(padLen), false);
            }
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

        // Pass 2: Exp(score - qMx) + double-buffered 8-token V DMA + 2-head fused P*V!
        Duplicate(workF[0], 0.0f, 4096);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t blk = 0; blk < nBlks; ++blk) {
            uint32_t t0 = blk * 256u;
            uint32_t blen = (seqLen - t0 < 256u) ? (seqLen - t0) : 256u;
            uint32_t padLen = (blen + 63u) & ~63u;
            if (nBlks > 1u) {
                PipeBarrier<PIPE_ALL>();
                CopyL1ToUb_Fast(smF[4096], bL1F[blk * 4096u], 512u);
                SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
                PipeBarrier<PIPE_ALL>();
            }
            for (uint32_t qh = 0; qh < 16u; ++qh) {
                uint32_t s0 = 4096u + qh * 256u;
                for (uint32_t i = blen; i < padLen; ++i) smF.SetValue(s0 + i, qMx[qh] - 60.0f);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t qh = 0; qh < 16u; ++qh) {
                Adds(smF[4096u + qh * 256u], smF[4096u + qh * 256u], -qMx[qh], static_cast<int32_t>(padLen));
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t qh = 0; qh < 16u; ++qh) {
                Maxs(smF[4096u + qh * 256u], smF[4096u + qh * 256u], -60.0f, static_cast<int32_t>(padLen));
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t qh = 0; qh < 16u; ++qh) {
                Exp(smF[4096u + qh * 256u], smF[4096u + qh * 256u], static_cast<int32_t>(padLen));
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t qh = 0; qh < 16u; ++qh) {
                uint32_t s0 = 4096u + qh * 256u;
                for (uint32_t i = blen; i < padLen; ++i) smF.SetValue(s0 + i, 0.0f);
            }
            PipeBarrier<PIPE_ALL>();
            if (padLen == 64u) {
                WholeReduceSum(auxF[1024], smF[4096], 64, 16, 1, 1, 32);
            } else {
                for (uint32_t qh = 0; qh < 16u; ++qh) {
                    ReduceToUb(auxF[1024u + qh * 8u], smF[4096u + qh * 256u], auxF[qh * 64u], padLen);
                }
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t qh = 0; qh < 16u; ++qh) qSum[qh] += auxF.GetValue(1024u + ((padLen == 64u) ? qh : (qh * 8u)));

            uint32_t nChunks = (blen + 7u) >> 3u;
            SetFlag<HardEvent::V_MTE2>(0); SetFlag<HardEvent::V_MTE2>(1);
            WaitFlag<HardEvent::V_MTE2>(0);
            uint32_t cLen0 = (blen < 8u) ? blen : 8u;
            if (fp16Kv) DataCopy(partialH[0], gStH[vBaseH + t0 * 512u], cLen0 * 512u);
            else        DataCopy(smF[0],      gSt[vBase  + t0 * 512u], cLen0 * 512u);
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
                        DataCopy(partialH[pn * 4096u], gStH[vBaseH + (t0 + (c + 1u) * 8u) * 512u], nLen * 512u);
                    } else {
                        if (pn == 0u) { DataCopy(smF[0],      gSt[vBase + (t0 + (c + 1u) * 8u) * 512u], nLen * 512u); }
                        else          { DataCopy(partialF[0], gSt[vBase + (t0 + (c + 1u) * 8u) * 512u], nLen * 512u); }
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
        PipeBarrier<PIPE_V>();
        for (uint32_t qh = 0; qh < 16u; ++qh) {
            float invSum = 1.0f / qSum[qh];
            Muls(workF[qh * 256u], workF[qh * 256u], invSum, 256);
        }
        } // end else PIPE_V attention
        PipeBarrier<PIPE_V>();
        VecSigmoid(smF[0], workF[4096], smF[4096], 4096);
        Mul(workF[0], workF[0], smF[0], 4096);
        // The L1 consumer fence below orders the copy, not its Vector
        // producer. Drain the last gated head before MTE3 reads workF.
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[SCR_XN_L1_BYTE].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ void*>(workF[0].GetPhyAddr()), 0, 1, 512u, 0, 0);
#endif
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
        }
        int64_t tQsaEnd = GetSystemCycle();
        if (cmdHdr.GetValue(18) == 1) pmu[7] += tQsaEnd - t1;
        if (cmdHdr.GetValue(18) == 2) xray[9] += tQsaEnd - t1;
        pmu[3] += tQsaEnd - t1;

        int64_t t2 = GetSystemCycle();
        if (bFmt == 9u) {
            GemvFlexW4_B128_S1(tb, bOff, 8u, 8u, X_FROM_L1_MAGIC, SCR_BLK, false);
        } else {
            GemvSymW4_B128(tb, bOff, 8u, 8u, X_FROM_L1_MAGIC, SCR_BLK, 0u, 1.0f, false);
        }
        int64_t dtAoQ = GetSystemCycle() - t2;
        pmu[2] += dtAoQ;
        if (cmdHdr.GetValue(18) == 2) xray[10] += dtAoQ;
    }
