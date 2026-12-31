    // Each burst consumes all of L0B. The prologue leaves its two results
    // in L0C, deferring the scale loads until gInj has released smH.
    template<bool DEFER_SCALE>
    __aicore__ inline void HcDownBurst(uint32_t chunkOff, uint32_t bi) {
        constexpr uint32_t B_BYTES = 32768u;
        const uint8_t pp = static_cast<uint8_t>(bi & 1u);
        const uint32_t bOff = chunkOff + pp * 2u * B_BYTES;
        const uint32_t aOff = (bi & 15u) * 4096u;
        LoadL1ToL0B_32K(bL0[0], bL1[bOff]);
        SetFlag<HardEvent::MTE1_M>(0);
        LoadL1ToL0B_32K(bL0[B_BYTES], bL1[bOff + B_BYTES]);
        if constexpr (!DEFER_SCALE) {
            const uint8_t event = static_cast<uint8_t>(2u + pp);
            WaitFlag<HardEvent::V_MTE1>(event);
            CopyL1ToUb_Fast(smH[pp * 512u], bL1Half[(chunkOff + 131072u + pp * 512u) >> 1u], 16u);
            SetFlag<HardEvent::MTE1_V>(event);
        }
        SetFlag<HardEvent::MTE1_M>(1);
        WaitFlag<HardEvent::FIX_M>(pp);
        WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * 4096u,
            reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aOff),
            reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr()),
            16u, 128u, 256u, 0, 0, 0, false, false, true);
#endif
        WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * 4096u,
            reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aOff + 2048u),
            reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr() + B_BYTES),
            16u, 128u, 256u, 0, 0, 0, false, false, false);
#endif
        SetFlag<HardEvent::M_FIX>(pp);
    }

    __aicore__ inline void HcFlushHalf(LocalTensor<float> src, uint32_t col, uint32_t S, int32_t tapSlot) {
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        DataCopyParams flP{static_cast<uint16_t>(S), 32u, 0u, 224u};
        for (uint32_t tile = 0u; tile < 4u; ++tile) {
            DataCopy(gSt[SCR_B_X + col + tile * 256u], src[tile * 2048u], flP);
        }
        if (tapSlot >= 0) {
            DataCopyParams tapP{static_cast<uint16_t>(S), 32u, 0u, 1248u};
            const uint32_t base = SCR_DF2_TAP + static_cast<uint32_t>(tapSlot) * 2048u + col;
            for (uint32_t tile = 0u; tile < 4u; ++tile) {
                DataCopy(gSt[base + tile * 256u], src[tile * 2048u], tapP);
            }
        }
    }

    // W8_G256 batched HC (S=1..8). aL1 and bLoL1 are only 64 KiB each.
    __aicore__ __attribute__((noinline)) void HcMix_W8_G256_Batch(
            uint32_t bank_id, uint32_t norm_off, uint32_t down_off, uint32_t up_off,
            bool has_inj, uint32_t S, uint32_t combine_blk = 0xFFFFFFFFu, int32_t tapSlot = -1) {
        constexpr uint32_t M = 16u, N_TILE = 256u, K_BURST = 128u, B_BYTES = 32768u;
        constexpr uint32_t W_BYTES = 131072u, W8_CHUNK = 132096u, C_ELEMS = 4096u, RING_N = 5u;
        // Phase 1 uses slots 0..3 for weights; slot 4 temporarily holds both
        // residual rows and the block. Packed K and XN survive the handoff.
        constexpr uint32_t A8_CACHE_L1 = RING_N * W8_CHUNK;
        constexpr uint32_t XN_FP16_L1  = A8_CACHE_L1 + 65536u;
        // Borrow XN rows 2..7 for H[1..3]. Each 32 KiB source is read
        // before its first 16 KiB destination is produced (2, 4, 6).
        constexpr uint32_t EARLY_H_L1  = XN_FP16_L1 + 2u * 16384u;
        constexpr uint32_t SCR_H_L1    = (RING_N - 1u) * W8_CHUNK;
        constexpr uint32_t COMB_BLK_L1 = SCR_H_L1 + 2u * 32768u;
        static_assert(COMB_BLK_L1 + 8u * 8192u <= A8_CACHE_L1, "HC staging exceeds slot 4");
        static_assert(XN_FP16_L1 + 8u * 16384u <= 860160u, "HC input exceeds bBufL1");
        const uint32_t nQuads = (S + 3u) >> 2u;
        // One active row per token (unlike the four-row SymW4 pack).
        // Keep the M16 Cube stride, but only drain complete live quads.
        const uint16_t mFix = static_cast<uint16_t>(4u * nQuads);

        GM_ADDR gDn = banks[bank_id] + down_off;
        GM_ADDR gUp = banks[bank_id] + up_off;
        GlobalTensor<float> gNorm;
        gNorm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[bank_id] + norm_off), 8192u);
        LocalTensor<half> bLoL1H = bLoBufL1.Get<half>();
        int64_t tHc0 = GetSystemCycle();
        // Capture the four injection coefficients directly in the VF below;
        // avoid a scalar UB scatter and its two whole-pipe fences.
#define HCB_W8_ADDR(CH) (((CH) < 16u) ? (gDn + static_cast<uint64_t>(CH) * W8_CHUNK) : \
                                        (gUp + static_cast<uint64_t>((CH) - 16u) * W8_CHUNK))

        // 0) Start norm and residual reads before the weight ring.
        DataCopy(smF[0], gNorm[0], 8192u);
        SetFlag<HardEvent::MTE2_V>(0);
        DataCopy(hF[0], gSt[SCR_B_H], 8192u);
        SetFlag<HardEvent::MTE2_V>(1);
        if (combine_blk != 0xFFFFFFFFu) {
            CopyGmToL1_Fast(bL1[COMB_BLK_L1], state_gm + static_cast<uint64_t>(combine_blk) * 4ULL, S * 8192u);
        }
        // Avoid waiting for a refill behind four in-flight weight DMAs on
        // row 2. The first refill now happens while row 4 is being packed.
        GM_ADDR residual = state_gm + static_cast<uint64_t>(SCR_B_H) * 4ULL;
        if (S > 1u) {
            CopyGmToL1_Fast(bL1[EARLY_H_L1], residual + 32768u, (S > 4u ? 3u : S - 1u) * 32768u);
        }
        SetFlag<HardEvent::MTE2_MTE1>(6);
        if (S > 4u) {
            CopyGmToL1_Fast(bL1[SCR_H_L1], residual + 4u * 32768u, 32768u);
            SetFlag<HardEvent::MTE2_MTE1>(4);
        }
        if (S > 5u) {
            CopyGmToL1_Fast(bL1[SCR_H_L1 + 32768u], residual + 5u * 32768u, 32768u);
            SetFlag<HardEvent::MTE2_MTE1>(5);
        }
        if (has_inj) {
            CopyGmToL1_Fast(bLoL1[0], gDn + 16u * W8_CHUNK, 65536u);
            SetFlag<HardEvent::MTE2_MTE1>(7);
        }
        for (uint32_t p = 0u; p < RING_N - 1u; ++p) {
            CopyGmToL1_Fast(bL1[p * W8_CHUNK], HCB_W8_ADDR(p), W8_CHUNK);
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
        }
        LoadFbufOnce(sDiv512);

        // Unlike a packed expert, each HC token owns a full K row. All K
        // elements of rows [0,S) are written; no reduction reads padded rows.
        SetFlag<HardEvent::MTE3_V>(2);

        // 1) Phase 1: Fused Combine + GroupedRmsNorm4 + Overlapped SCR_B_H writeback + Direct copy_ubuf_to_cbuf pack!
        LocalTensor<half> auxH_p1  = auxUb.Get<half>();
        LocalTensor<half> workH_p1 = workUb.Get<half>();
        for (uint32_t t = 0u; t < S; ++t) {
            if (t > 0u) { WaitFlag<HardEvent::MTE3_V>(1); }
            if (t == 0u) {
                WaitFlag<HardEvent::MTE2_V>(1);
                WaitFlag<HardEvent::MTE2_MTE1>(6);
                if (combine_blk != 0xFFFFFFFFu) {
                    CopyL1ToUb_Fast(auxF[0], bL1[COMB_BLK_L1], 256u);
                    SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
                }
            } else {
                WaitFlag<HardEvent::MTE1_V>(1);
            }

            if (t == 0u) { WaitFlag<HardEvent::MTE2_V>(0); }
            WaitFlag<HardEvent::MTE3_V>(2);
            PipeBarrier<PIPE_V>();
            if (combine_blk != 0xFFFFFFFFu) {
                __ubuf__ float* _hf  = reinterpret_cast<__ubuf__ float*>(hF[0].GetPhyAddr());
                __ubuf__ float* _bf  = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
                __ubuf__ float* _nf  = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
                __ubuf__ half* _xn = reinterpret_cast<__ubuf__ half*>(partialH[0].GetPhyAddr());
                __ubuf__ float* _aux = reinterpret_cast<__ubuf__ float*>(auxF[2304u + t * 32u].GetPhyAddr());
                float r0 = bInj[t][0], r1 = bInj[t][1], r2 = bInj[t][2], r3 = bInj[t][3];
                __VEC_SCOPE__ {
                    uint32_t cnt64 = 64u, cnt1 = 1u;
                    Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                    Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                    // Four independent RMS chains share one block load. Keep the
                    // original lane and accumulation order within each stream.
                    Reg::RegTensor<float> x, block, one, rms;
                    Reg::RegTensor<float> s0, s1, s2, s3, g0, g1, g2, g3;
                    Reg::Duplicate(one, 1.0f, m1);
                    Reg::Duplicate(g0, r0, m64); Reg::Duplicate(g1, r1, m64);
                    Reg::Duplicate(g2, r2, m64); Reg::Duplicate(g3, r3, m64);
                    Reg::Duplicate(s0, 0.0f, m64); Reg::Duplicate(s1, 0.0f, m64);
                    Reg::Duplicate(s2, 0.0f, m64); Reg::Duplicate(s3, 0.0f, m64);
                    #pragma nounroll
                    for (uint16_t i = 0; i < 32u; ++i) {
                        uint32_t o = static_cast<uint32_t>(i) * 64u;
                        Reg::LoadAlign(block, _bf + o);
#define HC_COMBINE_STREAM(G, SUM, R) \
                        Reg::LoadAlign(x, _hf + o + (R) * 2048u); Reg::Mula(x, block, G, m64); \
                        Reg::StoreAlign(_hf + o + (R) * 2048u, x, m64); Reg::Mula(SUM, x, x, m64)
                        HC_COMBINE_STREAM(g0, s0, 0u); HC_COMBINE_STREAM(g1, s1, 1u);
                        HC_COMBINE_STREAM(g2, s2, 2u); HC_COMBINE_STREAM(g3, s3, 3u);
#undef HC_COMBINE_STREAM
                    }
#define HC_INV_RMS(ACC, R) \
                    Reg::Reduce<Reg::ReduceType::SUM>(rms, ACC, m64); \
                    Reg::Muls(rms, rms, 1.0f / 2048.0f, m1); Reg::Adds(rms, rms, 1e-6f, m1); \
                    Reg::Sqrt(rms, rms, m1); Reg::Div(rms, one, rms, m1); \
                    Reg::StoreAlign(_aux + (R) * 8u, rms, m1)
                    HC_INV_RMS(s0, 0u); HC_INV_RMS(s1, 1u); HC_INV_RMS(s2, 2u); HC_INV_RMS(s3, 3u);
#undef HC_INV_RMS
                }
                SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
                DataCopy(gSt[SCR_B_H + t * 8192u], hF[0], 8192u);
                SetFlag<HardEvent::MTE3_MTE1>(0);
                // A separate VF orders the in-place residual and scale stores.
                // Writeback and normalization now both read the completed row.
                PipeBarrier<PIPE_V>();
                __VEC_SCOPE__ {
                    uint32_t n = 64u, one = 1u;
                    Reg::MaskReg m = Reg::UpdateMask<float>(n), first = Reg::UpdateMask<float>(one);
                    Reg::RegTensor<float> inv, scale, x, w, mx, peak, factor;
                    Reg::RegTensor<half> packed;
                    Reg::Duplicate(mx, 0.0f, m);
                    #pragma nounroll
                    for (uint16_t r = 0; r < 4u; ++r) {
                        Reg::LoadAlign(inv, _aux + r * 8u); Reg::Duplicate(scale, inv, m);
                        #pragma nounroll
                        for (uint16_t i = 0; i < 32u; ++i) {
                            uint32_t o = r * 2048u + i * 64u;
                            Reg::LoadAlign(x, _hf + o); Reg::LoadAlign(w, _nf + o);
                            Reg::Mul(x, x, scale, m); Reg::Mul(x, x, w, m);
                            // Keep the peak in FP32, but store the same rounded
                            // XN used by the injection and quantization paths.
                            Reg::Cast<half, float, kF32ToF16Even>(packed, x, m);
                            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(_xn + o, packed, m);
                            Reg::Abs(x, x, m); Reg::Max(mx, mx, x, m);
                        }
                    }
                    Reg::Reduce<Reg::ReduceType::MAX>(peak, mx, m);
                    Reg::Maxs(peak, peak, 1e-6f, first); Reg::StoreAlign(_aux, peak, first);
                    Reg::Duplicate(factor, 127.0f, first); Reg::Div(peak, factor, peak, first);
                    Reg::StoreAlign(_aux + 8u, peak, first);
                }
            } else {
                __ubuf__ float* _hf  = reinterpret_cast<__ubuf__ float*>(hF[0].GetPhyAddr());
                __ubuf__ float* _nf  = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
                __ubuf__ half*  _xn  = reinterpret_cast<__ubuf__ half*>(partialH[0].GetPhyAddr());
                __ubuf__ float* _aux = reinterpret_cast<__ubuf__ float*>(auxF[2304u + t * 32u].GetPhyAddr());
                __VEC_SCOPE__ {
                    uint32_t cnt64 = 64u, cnt1 = 1u;
                    Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                    Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                    Reg::RegTensor<float> x0, w0, s0, r0v, sc, vOne, ax, mxv, v127;
                    Reg::RegTensor<half> packed;
                    Reg::Duplicate(vOne, 1.0f, m1);
                    Reg::Duplicate(v127, 127.0f, m1);
                    Reg::Duplicate(mxv, 0.0f, m64);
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
                        Reg::Duplicate(sc, r0v, m64);
                        #pragma nounroll
                        for (uint32_t i = 0; i < 32u; ++i) {
                            uint32_t o = base + i * 64u;
                            Reg::LoadAlign(x0, _hf + o); Reg::LoadAlign(w0, _nf + o);
                            Reg::Mul(x0, x0, sc, m64);   Reg::Mul(x0, x0, w0, m64);
                            Reg::Cast<half, float, kF32ToF16Even>(packed, x0, m64);
                            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(_xn + o, packed, m64);
                            Reg::Abs(ax, x0, m64);
                            Reg::Max(mxv, mxv, ax, m64);
                        }
                    }
                    Reg::Reduce<Reg::ReduceType::MAX>(r0v, mxv, m64);
                    Reg::Maxs(r0v, r0v, 1e-6f, m1);
                    Reg::StoreAlign(_aux, r0v, m1);
                    Reg::Div(r0v, v127, r0v, m1);
                    Reg::StoreAlign(_aux + 8u, r0v, m1);
                }
            }
            // Both normalization and the optional residual writeback have
            // consumed hF. Stage t+1 there while V quantizes the current row.
            if (t + 1u < S) {
                const uint32_t hSlot = (t + 1u) & 1u;
                const uint8_t hEvt = static_cast<uint8_t>(4u + hSlot);
                SetFlag<HardEvent::V_MTE1>(0);
                if (t >= 3u) WaitFlag<HardEvent::MTE2_MTE1>(hEvt);
                if (combine_blk != 0xFFFFFFFFu) WaitFlag<HardEvent::MTE3_MTE1>(0);
                WaitFlag<HardEvent::V_MTE1>(0);
                const uint32_t hOff = t < 3u ? EARLY_H_L1 + t * 32768u : SCR_H_L1 + hSlot * 32768u;
                CopyL1ToUb_Fast(hF[0], bL1[hOff], 1024u);
                // auxF[0..2047] is disjoint from the quant scale at half 4128.
                // The same MTE1->V event releases both inputs for the next row.
                if (combine_blk != 0xFFFFFFFFu) {
                    CopyL1ToUb_Fast(auxF[0], bL1[COMB_BLK_L1 + (t + 1u) * 8192u], 256u);
                }
                SetFlag<HardEvent::MTE1_V>(1);
                if (t >= 3u && t + 3u < S) {
                    SetFlag<HardEvent::MTE1_MTE2>(hEvt); WaitFlag<HardEvent::MTE1_MTE2>(hEvt);
                    CopyGmToL1_Fast(bL1[SCR_H_L1 + hSlot * 32768u],
                                    state_gm + static_cast<uint64_t>(SCR_B_H + (t + 3u) * 8192u) * 4ULL, 32768u);
                    SetFlag<HardEvent::MTE2_MTE1>(hEvt);
                }
            }
            PipeBarrier<PIPE_V>();
            Cast(auxH_p1[4128], auxF[2304u + t * 32u + 8u], RoundMode::CAST_NONE, 8);
            SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[XN_FP16_L1 + t * 16384u].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ void*>(partialH[0].GetPhyAddr()), 0, 1, 512u, 0, 0);
#endif
            SetFlag<HardEvent::MTE3_V>(1);
            PipeBarrier<PIPE_V>();
            {
                __ubuf__ half* _ph = reinterpret_cast<__ubuf__ half*>(partialH[0].GetPhyAddr());
                __ubuf__ half* _wh = reinterpret_cast<__ubuf__ half*>(workH_p1[0].GetPhyAddr());
                __ubuf__ half* _sh = reinterpret_cast<__ubuf__ half*>(auxH_p1[4128].GetPhyAddr());
                __VEC_SCOPE__ {
                    uint32_t cnt128 = 128u;
                    Reg::MaskReg m128 = Reg::UpdateMask<half>(cnt128);
                    Reg::RegTensor<half> scH, scV, x0, x1;
                    Reg::LoadAlign(scH, _sh);
                    Reg::Duplicate(scV, scH, m128);
                    #pragma nounroll
                    for (uint16_t i = 0; i < 32u; ++i) {
                        uint32_t o = static_cast<uint32_t>(i) * 256u;
                        Reg::LoadAlign(x0, _ph + o);        Reg::LoadAlign(x1, _ph + o + 128u);
                        Reg::Mul(x0, x0, scV, m128);        Reg::Mul(x1, x1, scV, m128);
                        Reg::StoreAlign(_wh + o, x0, m128); Reg::StoreAlign(_wh + o + 128u, x1, m128);
                    }
                }
            }
            PipeBarrier<PIPE_V>();
            LocalTensor<int8_t> qUAll = workUb.Get<int8_t>()[16384];
            Cast(qUAll, workH_p1[0], RoundMode::CAST_RINT, 8192);
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
            // 128 consecutive 32-byte fractals, row t within each 512-byte tile.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[t * 32u].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ void*>(qUAll[0].GetPhyAddr()), 0, 128u, 1u, 0u, 15u);
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[A8_CACHE_L1 + t * 32u].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ void*>(qUAll[4096].GetPhyAddr()), 0, 128u, 1u, 0u, 15u);
#endif
            SetFlag<HardEvent::MTE3_V>(2);
        }
        WaitFlag<HardEvent::MTE3_V>(1);
        WaitFlag<HardEvent::MTE3_V>(2);
        if (combine_blk != 0xFFFFFFFFu) {
            WaitFlag<HardEvent::MTE3_MTE1>(0);
            SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
        }
        SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);

        // Both H events (4/5) and the initial staging event (6) have drained.
        // Release slot 4 only now, after its last MTE1 read. gInj owns 7.
        SetFlag<HardEvent::V_S>(0);
        SetFlag<HardEvent::MTE1_MTE2>(4); WaitFlag<HardEvent::MTE1_MTE2>(4);
        CopyGmToL1_Fast(bL1[4u * W8_CHUNK], HCB_W8_ADDR(4u), W8_CHUNK);
        SetFlag<HardEvent::MTE2_MTE1>(4);
        {
            LoadData2DParams lp128{}; lp128.startIndex = 0; lp128.repeatTimes = 128u; lp128.srcStride = 1; lp128.dstGap = 0; lp128.ifTranspose = false;
            LoadData(aL0[0], aL1[0], lp128);
            SetFlag<HardEvent::MTE1_M>(2);
        }
        WaitFlag<HardEvent::V_S>(0);
        float xMax[8];
        for (uint32_t t = 0u; t < S; ++t) xMax[t] = auxF.GetValue(2304u + t * 32u);
        int64_t tHc1 = GetSystemCycle();
        xray24[0] += tHc1 - tHc0;

        // 2) Phase 2: HcDown (ch = 0..15) overlapped with 4-Reg Batched gInj inside the 102 GB/s DRAM shadow!
        //    gInj uses hUb, workUb, and smH[4096..12287] — 100% disjoint from HcDown (partialH, smH[0..1023], auxF[0..2047]).
        WaitFlag<HardEvent::MTE1_M>(2);
        SetFlag<HardEvent::FIX_M>(0); SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0); set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(2); SetFlag<HardEvent::V_MTE1>(3);
        LocalTensor<half> hH_g    = hUb.Get<half>();
        LocalTensor<half> workH_g = workUb.Get<half>();
        if (has_inj) {
            WaitFlag<HardEvent::MTE2_MTE1>(7);
            SetFlag<HardEvent::V_MTE1>(4);
        }

#define HCB_W8_DN_FIX(PBI) do { \
    uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * 4096u], cL0[_pp * C_ELEMS], mFix); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define HCB_W8_DN_VEC(PBI) do { \
    uint32_t _p = (PBI); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    { \
        __ubuf__ half*  _ph = reinterpret_cast<__ubuf__ half*>(partialH[_pp * 4096u].GetPhyAddr()); \
        __ubuf__ half*  _sh = reinterpret_cast<__ubuf__ half*>(smH[_pp * 512u].GetPhyAddr()); \
        __ubuf__ float* _af = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr()); \
        uint16_t _S16 = static_cast<uint16_t>(S); \
        if (_p == 0u) { \
            VfInitW8H(_ph, _sh, _af, _S16); \
        } else { \
            VfAccW8H(_ph, _sh, _af, _S16); \
        } \
    } \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(_se); \
} while (0)

        for (uint32_t ch = 0u; ch < 16u; ++ch) {
            if (ch == 8u) {
                HCB_W8_DN_FIX(15u);
                HCB_W8_DN_VEC(15u);
                LoadData2DParams lp128{}; lp128.startIndex = 0; lp128.repeatTimes = 128u; lp128.srcStride = 1; lp128.dstGap = 0; lp128.ifTranspose = false;
                LoadData(aL0[0], bL1[A8_CACHE_L1], lp128);
                SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
            }
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch > 0u) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * W8_CHUNK], HCB_W8_ADDR(ch + (RING_N - 1u)), W8_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            if (has_inj && ch < nQuads * 4u) {
                uint32_t q = ch >> 2u, r = ch & 3u;
                uint32_t qBase = q * 4u;
                uint32_t qCnt  = (qBase + 4u <= S) ? 4u : (S - qBase);
                WaitFlag<HardEvent::V_MTE1>(4);
                if (r == 0u) {
                    uint32_t c0 = (qCnt < 2u) ? qCnt : 2u;
                    CopyL1ToUb_Fast(hH_g[0], bL1[XN_FP16_L1 + qBase * 16384u], static_cast<uint16_t>(c0 * 512u));
                    if (qCnt > 2u) {
                        CopyL1ToUb_Fast(workH_g[0], bL1[XN_FP16_L1 + (qBase + 2u) * 16384u], static_cast<uint16_t>((qCnt - 2u) * 512u));
                    }
                }
                CopyL1ToUb_Fast(smH[4096], bLoL1H[r * 8192u], 512u);
                SetFlag<HardEvent::MTE1_V>(4);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t b = 0u; b < 2u; ++b) {
                uint32_t bi = ch * 2u + b;
                bool hasPrev = (bi != 0u && bi != 16u);
                if (hasPrev) { HCB_W8_DN_FIX(bi - 1u); }
                HcDownBurst<false>(l1pp * W8_CHUNK, bi);
                if (hasPrev) { HCB_W8_DN_VEC(bi - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
            if (has_inj && ch < nQuads * 4u) {
                uint32_t q = ch >> 2u, r = ch & 3u;
                uint32_t qBase = q * 4u;
                uint32_t qCnt  = (qBase + 4u <= S) ? 4u : (S - qBase);
                WaitFlag<HardEvent::MTE1_V>(4);
                __ubuf__ half*  _bf  = reinterpret_cast<__ubuf__ half*>(smH[4096].GetPhyAddr());
                __ubuf__ float* _dst = reinterpret_cast<__ubuf__ float*>(auxF[2560u + qBase * 32u + r * 8u].GetPhyAddr());
                if (qCnt == 4u) {
                    __ubuf__ half* _x0 = reinterpret_cast<__ubuf__ half*>(hH_g[0].GetPhyAddr());
                    __ubuf__ half* _x1 = reinterpret_cast<__ubuf__ half*>(hH_g[8192].GetPhyAddr());
                    __ubuf__ half* _x2 = reinterpret_cast<__ubuf__ half*>(workH_g[0].GetPhyAddr());
                    __ubuf__ half* _x3 = reinterpret_cast<__ubuf__ half*>(workH_g[8192].GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t cnt128 = 128u, cnt64 = 64u, cnt1 = 1u;
                        Reg::MaskReg m128 = Reg::UpdateMask<half>(cnt128);
                        Reg::MaskReg m64  = Reg::UpdateMask<float>(cnt64);
                        Reg::MaskReg m1   = Reg::UpdateMask<float>(cnt1);
                        Reg::RegTensor<half> wv, xv0, xv1, xv2, xv3, a0, a1, a2, a3;
                        Reg::RegTensor<float> f0, f1, r0v;
                        Reg::LoadAlign(wv, _bf);
                        Reg::LoadAlign(xv0, _x0); Reg::LoadAlign(xv1, _x1);
                        Reg::LoadAlign(xv2, _x2); Reg::LoadAlign(xv3, _x3);
                        Reg::Mul(a0, wv, xv0, m128); Reg::Mul(a1, wv, xv1, m128);
                        Reg::Mul(a2, wv, xv2, m128); Reg::Mul(a3, wv, xv3, m128);
                        #pragma nounroll
                        for (uint16_t i = 1; i < 64u; ++i) {
                            uint32_t o = static_cast<uint32_t>(i) * 128u;
                            Reg::LoadAlign(wv,  _bf + o);
                            Reg::LoadAlign(xv0, _x0 + o); Reg::LoadAlign(xv1, _x1 + o);
                            Reg::LoadAlign(xv2, _x2 + o); Reg::LoadAlign(xv3, _x3 + o);
                            Reg::Mula(a0, wv, xv0, m128); Reg::Mula(a1, wv, xv1, m128);
                            Reg::Mula(a2, wv, xv2, m128); Reg::Mula(a3, wv, xv3, m128);
                        }
                        Reg::Cast<float, half, kF16ToF32Even>(f0, a0, m128); Reg::Cast<float, half, kF16ToF32Odd>(f1, a0, m128);
                        Reg::Add(f0, f0, f1, m64); Reg::Reduce<Reg::ReduceType::SUM>(r0v, f0, m64);
                        Reg::Muls(r0v, r0v, 0.25f, m1); Reg::StoreAlign(_dst, r0v, m1);
                        Reg::Cast<float, half, kF16ToF32Even>(f0, a1, m128); Reg::Cast<float, half, kF16ToF32Odd>(f1, a1, m128);
                        Reg::Add(f0, f0, f1, m64); Reg::Reduce<Reg::ReduceType::SUM>(r0v, f0, m64);
                        Reg::Muls(r0v, r0v, 0.25f, m1); Reg::StoreAlign(_dst + 32u, r0v, m1);
                        Reg::Cast<float, half, kF16ToF32Even>(f0, a2, m128); Reg::Cast<float, half, kF16ToF32Odd>(f1, a2, m128);
                        Reg::Add(f0, f0, f1, m64); Reg::Reduce<Reg::ReduceType::SUM>(r0v, f0, m64);
                        Reg::Muls(r0v, r0v, 0.25f, m1); Reg::StoreAlign(_dst + 64u, r0v, m1);
                        Reg::Cast<float, half, kF16ToF32Even>(f0, a3, m128); Reg::Cast<float, half, kF16ToF32Odd>(f1, a3, m128);
                        Reg::Add(f0, f0, f1, m64); Reg::Reduce<Reg::ReduceType::SUM>(r0v, f0, m64);
                        Reg::Muls(r0v, r0v, 0.25f, m1); Reg::StoreAlign(_dst + 96u, r0v, m1);
                    }
                } else {
                    for (uint32_t j = 0; j < qCnt; ++j) {
                        __ubuf__ half* _xj = reinterpret_cast<__ubuf__ half*>(
                            ((j < 2u) ? hH_g[j * 8192u] : workH_g[(j - 2u) * 8192u]).GetPhyAddr());
                        __ubuf__ float* _dj = _dst + j * 32u;
                        __VEC_SCOPE__ {
                            uint32_t cnt128 = 128u, cnt64 = 64u, cnt1 = 1u;
                            Reg::MaskReg m128 = Reg::UpdateMask<half>(cnt128);
                            Reg::MaskReg m64  = Reg::UpdateMask<float>(cnt64);
                            Reg::MaskReg m1   = Reg::UpdateMask<float>(cnt1);
                            Reg::RegTensor<half> wv, xv, a0;
                            Reg::RegTensor<float> f0, f1, r0v;
                            Reg::LoadAlign(wv, _bf); Reg::LoadAlign(xv, _xj);
                            Reg::Mul(a0, wv, xv, m128);
                            #pragma nounroll
                            for (uint16_t i = 1; i < 64u; ++i) {
                                uint32_t o = static_cast<uint32_t>(i) * 128u;
                                Reg::LoadAlign(wv, _bf + o); Reg::LoadAlign(xv, _xj + o);
                                Reg::Mula(a0, wv, xv, m128);
                            }
                            Reg::Cast<float, half, kF16ToF32Even>(f0, a0, m128); Reg::Cast<float, half, kF16ToF32Odd>(f1, a0, m128);
                            Reg::Add(f0, f0, f1, m64); Reg::Reduce<Reg::ReduceType::SUM>(r0v, f0, m64);
                            Reg::Muls(r0v, r0v, 0.25f, m1); Reg::StoreAlign(_dj, r0v, m1);
                        }
                    }
                }
                SetFlag<HardEvent::V_MTE1>(4);
            } else if (has_inj && ch == nQuads * 4u) {
                __ubuf__ float* _dg = reinterpret_cast<__ubuf__ float*>(auxF[2560].GetPhyAddr());
                __VEC_SCOPE__ {
                    uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                    Reg::RegTensor<float> v, vTwo;
                    Reg::Duplicate(vTwo, 2.0f, m64);
                    #pragma nounroll
                    for (uint16_t j = 0; j < 4u; ++j) {
                        uint32_t o = static_cast<uint32_t>(j) * 64u;
                        Reg::LoadAlign(v, _dg + o);
                        Reg::Maxs(v, v, -40.0f, m64); Reg::Mins(v, v, 40.0f, m64);
                        Reg::Neg(v, v, m64);          Reg::Exp(v, v, m64);
                        Reg::Adds(v, v, 1.0f, m64);   Reg::Div(v, vTwo, v, m64);
                        Reg::StoreAlign(_dg + o, v, m64);
                    }
                }
                SetFlag<HardEvent::V_S>(1);
            }
        }
        HCB_W8_DN_FIX(31u);
        HCB_W8_DN_VEC(31u);
        if (has_inj) {
            WaitFlag<HardEvent::V_MTE1>(4);
            WaitFlag<HardEvent::V_S>(1);
            for (uint32_t t = 0u; t < S; ++t) {
                for (uint32_t r = 0u; r < 4u; ++r) bInj[t][r] = auxF.GetValue(2560u + t * 32u + r * 8u);
            }
        }
#undef HCB_W8_DN_FIX
#undef HCB_W8_DN_VEC

        // 2.5) 1-VF 0.25*SiLU + Interleave (from VfAccW8H even/odd auxF) + V_S (ZERO PIPE_ALL, ZERO aL1 zeroing!)
        for (uint32_t t = 0u; t < S; ++t) {
            float dsc = (xMax[t] / 127.0f) * 0.25f;
            __ubuf__ float* _ax = reinterpret_cast<__ubuf__ float*>(auxF[t * 256u].GetPhyAddr());
            __ubuf__ float* _wf = reinterpret_cast<__ubuf__ float*>(workF[t * 256u].GetPhyAddr());
            __ubuf__ float* _mx = reinterpret_cast<__ubuf__ float*>(auxF[2944u + t * 8u].GetPhyAddr());
            __VEC_SCOPE__ {
                uint32_t cnt64 = 64u, cnt1 = 1u;
                Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                Reg::RegTensor<float> e0, o0, t0, q0, q1, ax, mxv, r0v;
                Reg::Duplicate(mxv, 0.0f, m64);
                #pragma nounroll
                for (uint16_t j = 0; j < 2u; ++j) {
                    uint32_t o = static_cast<uint32_t>(j) * 128u;
                    Reg::LoadAlign(e0, _ax + o);
                    Reg::Muls(e0, e0, dsc, m64);
                    Reg::Maxs(t0, e0, -40.0f, m64); Reg::Mins(t0, t0, 40.0f, m64);
                    Reg::Neg(t0, t0, m64);          Reg::Exp(t0, t0, m64);
                    Reg::Adds(t0, t0, 1.0f, m64);   Reg::Div(e0, e0, t0, m64);
                    Reg::LoadAlign(o0, _ax + o + 64u);
                    Reg::Muls(o0, o0, dsc, m64);
                    Reg::Maxs(t0, o0, -40.0f, m64); Reg::Mins(t0, t0, 40.0f, m64);
                    Reg::Neg(t0, t0, m64);          Reg::Exp(t0, t0, m64);
                    Reg::Adds(t0, t0, 1.0f, m64);   Reg::Div(o0, o0, t0, m64);
                    Reg::Interleave(q0, q1, e0, o0);
                    Reg::StoreAlign(_wf + o,       q0, m64);
                    Reg::StoreAlign(_wf + o + 64u, q1, m64);
                    Reg::Abs(ax, q0, m64); Reg::Max(mxv, mxv, ax, m64);
                    Reg::Abs(ax, q1, m64); Reg::Max(mxv, mxv, ax, m64);
                }
                Reg::Reduce<Reg::ReduceType::MAX>(r0v, mxv, m64);
                Reg::StoreAlign(_mx, r0v, m1);
            }
        }
        SetFlag<HardEvent::V_S>(0); WaitFlag<HardEvent::V_S>(0);
        LocalTensor<float> auxF_sn = auxF[256]; // auxF[256..263] = lScNegF[0..7] (FP32!)
        for (uint32_t t = 0u; t < S; ++t) {
            float mx = auxF.GetValue(2944u + t * 8u); if (mx < 1e-6f) mx = 1e-6f;
            auxF_sn.SetValue(t, -(mx / 127.0f));
            Muls(workF[t * N_TILE], workF[t * N_TILE], 127.0f / mx, N_TILE);
        }
        SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);
        PipeBarrier<PIPE_V>();
        {
            LocalTensor<half>   qUpH = workUb.Get<half>()[4096];
            LocalTensor<int8_t> qUpU = workUb.Get<int8_t>()[12288];
            Cast(qUpH, workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(S * N_TILE));
            PipeBarrier<PIPE_V>();
            Cast(qUpU, qUpH, RoundMode::CAST_RINT, static_cast<int32_t>(S * N_TILE));
            SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            for (uint32_t t = 0u; t < S; ++t) {
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1[t * 32u].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(qUpU[t * N_TILE].GetPhyAddr()), 0, 8u, 1u, 0u, 15u);
            }
#endif
            SetFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(2);
            SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
            WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
            SetFlag<HardEvent::FIX_M>(0);  SetFlag<HardEvent::FIX_M>(1);
            LoadData2DParams lp8{}; lp8.startIndex = 0; lp8.repeatTimes = 8u; lp8.srcStride = 1; lp8.dstGap = 0; lp8.ifTranspose = false;
            LoadData(aL0[0], aL1[0], lp8);
            SetFlag<HardEvent::MTE1_M>(2); WaitFlag<HardEvent::MTE1_M>(2);
        }
        int64_t tHc2 = GetSystemCycle();
        xray24[1] += tHc2 - tHc1;

        // 3) Phase 3: Continue the five-slot ring through hc_up (16 chunks, 32 N-tiles).

        //      - ZERO FP16 overflow on max_sc512=29.23 outlier channels (exact FP32 Mul + Maxs(-40)/Mins(40) matching Mode 0!)
        //      - ZERO bLoL1 roundtrips, ZERO final Cast at flush (hF/workF already FP32 -> direct DataCopy to SCR_B_X!)
#define HCB_W8_UP_FIX(PNT) do { \
    uint32_t _p = (PNT); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    FixL0cToUb_Direct(partialH[_pp * 4096u], cL0[_pp * C_ELEMS], mFix); \
    set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
    set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
} while (0)

#define HCB_W8_UP_VEC(PNT) do { \
    uint32_t _p = (PNT); uint32_t _pp = _p & 1u; uint8_t _pe = static_cast<uint8_t>(_pp); \
    uint8_t _se = static_cast<uint8_t>(2u + _pp); \
    uint32_t _strm = _p >> 3u; uint32_t _sub = _p & 7u; \
    WaitFlag<HardEvent::MTE1_V>(_se); \
    { \
        __ubuf__ half*  _pb  = reinterpret_cast<__ubuf__ half*>(partialH[_pp * 4096u].GetPhyAddr()); \
        __ubuf__ half*  _xn  = reinterpret_cast<__ubuf__ half*>(smH[4096u + _pp * 2048u].GetPhyAddr()); \
        __ubuf__ half*  _sb  = reinterpret_cast<__ubuf__ half*>(smH[_pp * 512u].GetPhyAddr()); \
        __ubuf__ float* _sn  = reinterpret_cast<__ubuf__ float*>(auxF[256].GetPhyAddr()); \
        __ubuf__ float* _dst = reinterpret_cast<__ubuf__ float*>(((_sub < 4u) ? hF[_sub * 2048u] : workF[(_sub - 4u) * 2048u]).GetPhyAddr()); \
        uint16_t _S16 = static_cast<uint16_t>(S); \
        if (_strm == 0u) { \
            VfInitMixRowsH(_pb, _xn, _sb, _sn, _dst, _S16); \
        } else if (_strm < 3u) { \
            VfAccMixRowsH(_pb, _xn, _sb, _sn, _dst, _S16); \
        } else { \
            VfAccMixRowsInterleaveH(_pb, _xn, _sb, _sn, _dst, _S16); \
        } \
    } \
    PipeBarrier<PIPE_V>(); \
    set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
    SetFlag<HardEvent::V_MTE1>(_se); \
} while (0)

        for (uint32_t ch = 16u; ch < 32u; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < 32u) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_Fast(bL1[l1pf * W8_CHUNK], HCB_W8_ADDR(ch + (RING_N - 1u)), W8_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));
            for (uint32_t b = 0u; b < 2u; ++b) {
                uint32_t nt = (ch - 16u) * 2u + b;
                uint32_t pp = nt & 1u;
                uint32_t strm = nt >> 3u;
                uint32_t sub  = nt & 7u;
                uint8_t pEvt = static_cast<uint8_t>(pp);
                uint8_t sEvt = static_cast<uint8_t>(2u + pp);
                if (nt > 0u) { HCB_W8_UP_FIX(nt - 1u); }
                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * W8_CHUNK + (b * 2u + 0u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * W8_CHUNK + (b * 2u + 1u) * B_BYTES]);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[pp * 512u], bL1Half[(l1pp * W8_CHUNK + W_BYTES + b * 512u) >> 1u], 16u);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                copy_cbuf_to_ubuf(
                    reinterpret_cast<__ubuf__ void*>(smH[4096u + pp * 2048u].GetPhyAddr()),
                    reinterpret_cast<__cbuf__ void*>(bL1[XN_FP16_L1 + strm * 4096u + sub * 512u].GetPhyAddr()),
                    0, static_cast<uint16_t>(S), 16u, 496u, 0u);
#endif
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
                if (nt > 0u) { HCB_W8_UP_VEC(nt - 1u); }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
            // ch=30 has retired through nt=28. All four hF tiles are
            // final; overlap their DMA with the remaining workF drains.
            if (ch == 30u) HcFlushHalf(hF, 0u, S, tapSlot);
        }
        HCB_W8_UP_FIX(31u);
        HCB_W8_UP_VEC(31u);
#undef HCB_W8_UP_FIX
#undef HCB_W8_UP_VEC
#undef HCB_W8_ADDR

        HcFlushHalf(workF, 1024u, S, tapSlot);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::FIX_M>(0);          WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2);         WaitFlag<HardEvent::V_MTE1>(3);
        for (uint8_t e = 0u; e < RING_N; ++e) WaitFlag<HardEvent::MTE1_MTE2>(e);
        xray24[2] += GetSystemCycle() - tHc2;
    }

    __aicore__ __attribute__((noinline)) void HcMix_Batch(
            uint32_t bank_id, uint32_t norm_off, uint32_t down_off, uint32_t up_off,
            uint32_t hc_fmt, bool has_inj, uint32_t S, uint32_t combine_blk = 0xFFFFFFFFu, int32_t tapSlot = -1) {
        HcMix_W8_G256_Batch(bank_id, norm_off, down_off, up_off, has_inj, S, combine_blk, tapSlot);
    }

    __aicore__ __attribute__((noinline)) void HcCombine_Batch(uint32_t blkBase, uint32_t S) {
        int64_t tHcc0 = GetSystemCycle();
        // Ping-pong hF[0] (pp=0) / workF[0] (pp=1) and smF[0] (pp=0) / smF[2048] (pp=1) -> ZERO BAR.ALL!
        SetFlag<HardEvent::MTE3_MTE2>(0); SetFlag<HardEvent::MTE3_MTE2>(1);
        SetFlag<HardEvent::V_MTE2>(0);    SetFlag<HardEvent::V_MTE2>(1);
#define LAUNCH_HCC_LD(T_IDX) do { \
    uint32_t _ti = (T_IDX); uint8_t _pp = static_cast<uint8_t>(_ti & 1u); \
    WaitFlag<HardEvent::MTE3_MTE2>(_pp); WaitFlag<HardEvent::V_MTE2>(_pp); \
    if (_pp == 0u) DataCopy(hF[0],    gSt[SCR_B_H + _ti * 8192u], 8192u); \
    else           DataCopy(workF[0], gSt[SCR_B_H + _ti * 8192u], 8192u); \
    DataCopy(smF[static_cast<uint32_t>(_pp) * 2048u], gSt[blkBase + _ti * 2048u], 2048u); \
    SetFlag<HardEvent::MTE2_V>(_pp); \
} while (0)
        if (S > 0u) { LAUNCH_HCC_LD(0u); }
        for (uint32_t t = 0; t < S; ++t) {
            if (t + 1u < S) { LAUNCH_HCC_LD(t + 1u); }
            uint8_t pp = static_cast<uint8_t>(t & 1u);
            WaitFlag<HardEvent::MTE2_V>(pp);
            __ubuf__ float* _h = reinterpret_cast<__ubuf__ float*>((pp == 0u ? hF[0] : workF[0]).GetPhyAddr());
            __ubuf__ float* _b = reinterpret_cast<__ubuf__ float*>(smF[static_cast<uint32_t>(pp) * 2048u].GetPhyAddr());
            float s0 = bInj[t][0], s1 = bInj[t][1], s2 = bInj[t][2], s3 = bInj[t][3];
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
            SetFlag<HardEvent::V_MTE2>(pp);
            SetFlag<HardEvent::V_MTE3>(pp); WaitFlag<HardEvent::V_MTE3>(pp);
            if (pp == 0u) DataCopy(gSt[SCR_B_H + t * 8192u], hF[0],    8192u);
            else          DataCopy(gSt[SCR_B_H + t * 8192u], workF[0], 8192u);
            SetFlag<HardEvent::MTE3_MTE2>(pp);
        }
#undef LAUNCH_HCC_LD
        WaitFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(1);
        WaitFlag<HardEvent::V_MTE2>(0);    WaitFlag<HardEvent::V_MTE2>(1);
        xray24[2] += GetSystemCycle() - tHcc0;
    }
