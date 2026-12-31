    //   - Uses hardware copy_gm_to_cbuf_multi_nd2nz_b16 (contiguous 128 KiB K & 128 KiB V bursts -> FRACTAL_NZ!)
    //   - K^T in L1 is ALREADY native L0B FRACTAL_ZN (1x load_cbuf_to_cb, ZERO transpose!)
    //   - V in L1 loads to L0B via 8x load_cbuf_to_cb_transpose (dstGap=1, srcStride=8, repeat=16)
    //   - Local-max P_local = exp(score - bm) keeps max(P_local)==1.0 in FP16 (ZERO subnormal loss!)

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
