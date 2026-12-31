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
                GemvFlexW4_B128_QKV(tb, aOff, kOff, vOff, SCR_X, SCR_QKVZ, SCR_KCUR, SCR_VCUR);
            } else {
                GemvSymW4_B128_QKV(tb, aOff, kOff, vOff, SCR_X, SCR_QKVZ, SCR_KCUR, SCR_VCUR);
            }
            txKv = GetSystemCycle();
            if (cmdHdr.GetValue(18) == 2) xray[3] += txKv - t0;
        }
        int64_t txQsa0E = GetSystemCycle();
        pmu[2] += txQsa0E - t0;
        if (cmdHdr.GetValue(18) == 2) xray[4] += txQsa0E - txKv;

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
        if (cmdHdr.GetValue(18) == 2) xray[5] += tQsaEnd - t1;
        pmu[3] += tQsaEnd - t1;

        int64_t t2 = GetSystemCycle();
        if (bFmt == 9u) {
            GemvFlexW4_B128(tb, bOff, 8u, 8u, X_FROM_L1_MAGIC, SCR_BLK, 0u, 1.0f, false);
        } else {
            GemvSymW4_B128(tb, bOff, 8u, 8u, X_FROM_L1_MAGIC, SCR_BLK, 0u, 1.0f, false);
        }
        int64_t dtAoQ = GetSystemCycle() - t2;
        pmu[2] += dtAoQ;
        if (cmdHdr.GetValue(18) == 2) xray[8] += dtAoQ;
    }
    __aicore__ __attribute__((noinline)) void RunMoe(uint32_t tb, uint32_t eb, uint32_t shFmt, uint32_t rFmt,
                                                     uint32_t eGuFmt, uint32_t eDnFmt,
                                                     uint32_t shGateOff, uint32_t shGOff, uint32_t shUOff, uint32_t shDOff,
                                                     uint32_t routerOff, uint32_t expBaseOff, uint32_t expStride,
                                                     uint32_t expUpOff, uint32_t expDnOff) {
        const bool kidlvMbEarly = (cmdHdr.GetValue(19) & 128) != 0;
        float shGateVal = 0.0f;
        if (!kidlvMbEarly) RunSharedExpert_W8_G256_S1(tb, shGateOff, shGOff, shUOff, shDOff, shGateVal);
        int64_t tR0 = GetSystemCycle();
        {
            GemvW8_G256_Batch(tb, routerOff, 1u, 4u, SCR_X, 2048u, SCR_Y_TMP, 256u, 1u, !kidlvMbEarly, 0u, 1.0f);
            DataCopy(auxF[0], gSt[SCR_Y_TMP], 256u);
            SetFlag<HardEvent::MTE2_V>(0); WaitFlag<HardEvent::MTE2_V>(0);
        }
        if (cmdHdr.GetValue(18) == 0) pmu[5] += GetSystemCycle() - tR0;

        int64_t t1 = GetSystemCycle();
        bool kidlvMb = kidlvMbEarly;
        if (kidlvMb) {
            GlobalTensor<float>   gYF; gYF.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_out), 11264u);
            GlobalTensor<int32_t> gYI; gYI.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(y_out), 11264u);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gYF[8256u], auxF[0], 256u);
            PipeBarrier<PIPE_ALL>();
            uint32_t seqK = MbSend(13, 0, 1, cmdHdr.GetValue(1), 1u);
            RunSharedExpert_W8_G256_S1(tb, shGateOff, shGOff, shUOff, shDOff, shGateVal);
            if (!MbWait(seqK)) { pmu[5] = -1; return; }
            PipeBarrier<PIPE_ALL>();
            LocalTensor<int32_t> rxI = auxUb.Get<int32_t>()[2992];
            LocalTensor<float>   rxF = auxF[2992];
            DataCopy(rxI, gYI[9280u], 16u);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t k = 0; k < 8u; ++k) {
                topE[k] = rxI.GetValue(k);
                if (topE[k] < 0 || topE[k] >= layerCmd.GetValue(18) / static_cast<int32_t>(expStride)) {
                    pmu[5] = -1;
                    return;
                }
                topW[k] = rxF.GetValue(8u + k);
            }
            { int64_t txRtE = GetSystemCycle(); if (cmdHdr.GetValue(18) == 0) pmu[5] += txRtE - t1; if (cmdHdr.GetValue(18) == 2) xray[12] += txRtE - tR0; }
        } else {
        {
            __ubuf__ float* scores  = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
            __ubuf__ float* winners = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
            __VEC_SCOPE__ {
                uint32_t n = 64u, one = 1u;
                Reg::MaskReg all   = Reg::UpdateMask<float>(n);
                Reg::MaskReg first = Reg::UpdateMask<float>(one);
                Reg::RegTensor<float> v0, v1, v2, v3, id0, id1, id2, id3;
                Reg::RegTensor<float> left, right, peak, peakAll, idx, idxAll, sentinel, removed;
                Reg::MaskReg m0, m1, m2, m3;
                Reg::LoadAlign(v0, scores);        Reg::LoadAlign(v1, scores + 64u);
                Reg::LoadAlign(v2, scores + 128u); Reg::LoadAlign(v3, scores + 192u);
                Reg::Max(left, v0, v1, all); Reg::Max(right, v2, v3, all); Reg::Max(left, left, right, all);
                Reg::Reduce<Reg::ReduceType::MAX>(peak, left, all);
                Reg::Duplicate(peakAll, peak, all);
                Reg::Sub(v0, v0, peakAll, all); Reg::Sub(v1, v1, peakAll, all);
                Reg::Sub(v2, v2, peakAll, all); Reg::Sub(v3, v3, peakAll, all);
                Reg::Exp(v0, v0, all); Reg::Exp(v1, v1, all); Reg::Exp(v2, v2, all); Reg::Exp(v3, v3, all);
                Reg::Arange<float>(id0, 0.0f);
                Reg::Adds(id1, id0, 64.0f, all); Reg::Adds(id2, id0, 128.0f, all); Reg::Adds(id3, id0, 192.0f, all);
                Reg::Duplicate(sentinel, 256.0f, all);
                Reg::Duplicate(removed, -2.0f, all);
                #pragma nounroll
                for (uint16_t rank = 0; rank < 8u; ++rank) {
                    Reg::Max(left, v0, v1, all); Reg::Max(right, v2, v3, all); Reg::Max(left, left, right, all);
                    Reg::Reduce<Reg::ReduceType::MAX>(peak, left, all);
                    Reg::Duplicate(peakAll, peak, all);
                    Reg::Compare<float, CMPMODE::EQ>(m0, v0, peakAll, all);
                    Reg::Compare<float, CMPMODE::EQ>(m1, v1, peakAll, all);
                    Reg::Compare<float, CMPMODE::EQ>(m2, v2, peakAll, all);
                    Reg::Compare<float, CMPMODE::EQ>(m3, v3, peakAll, all);
                    Reg::Select(left, id3, sentinel, m3);
                    Reg::Select(left, id2, left, m2);
                    Reg::Select(left, id1, left, m1);
                    Reg::Select(left, id0, left, m0);
                    Reg::Reduce<Reg::ReduceType::MIN>(idx, left, all);
                    Reg::StoreAlign(winners + rank * 16u,      idx,  first);
                    Reg::StoreAlign(winners + rank * 16u + 8u, peak, first);
                    Reg::Duplicate(idxAll, idx, all);
                    Reg::Compare<float, CMPMODE::EQ>(m0, id0, idxAll, all);
                    Reg::Compare<float, CMPMODE::EQ>(m1, id1, idxAll, all);
                    Reg::Compare<float, CMPMODE::EQ>(m2, id2, idxAll, all);
                    Reg::Compare<float, CMPMODE::EQ>(m3, id3, idxAll, all);
                    Reg::Select(v0, removed, v0, m0); Reg::Select(v1, removed, v1, m1);
                    Reg::Select(v2, removed, v2, m2); Reg::Select(v3, removed, v3, m3);
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        float wSum = 0.0f;
        for (uint32_t k = 0; k < 8u; ++k) {
            int32_t eid = static_cast<int32_t>(smF.GetValue(k * 16u));
            if (eid < 0 || eid >= 256) { pmu[5] = -1; return; }
            topE[k] = eid;
            topW[k] = smF.GetValue(k * 16u + 8u);
            wSum += topW[k];
        }
        float invWSum = (wSum > 1e-12f) ? (1.0f / wSum) : 0.125f;
        for (uint32_t k = 0; k < 8u; ++k) topW[k] *= invWSum;
        { int64_t txRtE = GetSystemCycle(); if (cmdHdr.GetValue(18) == 0) pmu[5] += txRtE - t1; if (cmdHdr.GetValue(18) == 2) xray[12] += txRtE - tR0; }
        }
        if (eGuFmt == 11u && eDnFmt == 11u) {
            GemvW3G128_Fused8Exp_GUDown(eb, expBaseOff, expStride, expDnOff, SCR_X, true);
        } else {
            GemvSymW4_B128_Fused8Exp_GUDown(eb, expBaseOff, expStride, expDnOff, SCR_X,
                                            8u, tb, shGOff, shDOff, shGateVal, true);
        }
    }
