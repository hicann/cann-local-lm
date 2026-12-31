    __aicore__ __attribute__((noinline)) void RunUpdateCtx(
            uint32_t newCtx, uint32_t ctxPosStart, bool writeCtxHToY, bool allW8, bool aw4G128,
            bool tapFromTarget = false) {
        if (newCtx == 0u) return;
        if (newCtx > 8u) newCtx = 8u;
        XraySwitch(XRAY_UPDATE_CTX);
        inUpdateCtx = true;
        int64_t tc0 = GetSystemCycle();

        uint32_t fcSrcBase = DF2_SCR_CTX_CAT;
        if (tapFromTarget) {
            // Stage D2 zero-copy: read Target state_gm[SCR_DF2_TAP] directly!
            useTapGm  = true;
            fcSrcBase = 0u;
        } else {
            uint32_t totalF = newCtx * 10240u;
            for (uint32_t off = 0u; off < totalF; off += 8192u) {
                uint32_t n = (totalF - off < 8192u) ? (totalF - off) : 8192u;
                DataCopy(workF[0], gX[16384u + off], n);
                SetFlag<HardEvent::MTE2_MTE3>(0);
                WaitFlag<HardEvent::MTE2_MTE3>(0);
                DataCopy(gSt[DF2_SCR_CTX_CAT + off], workF[0], n);
                if (off + n < totalF) {
                    SetFlag<HardEvent::MTE3_MTE2>(0);
                    WaitFlag<HardEvent::MTE3_MTE2>(0);
                }
            }
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }

        if (aw4G128) {
            GemmAW4_G128<true>(DF2_T57_BOFF_FC, 8u, 20u, fcSrcBase, 10240u, DF2_SCR_CTX_H, 2048u, newCtx, false);
        } else {
            GemmW8_G256<true>(DF2_BOFF_FC, 8u, 20u, fcSrcBase, 10240u, DF2_SCR_CTX_H, 2048u, newCtx, false);
        }
        useTapGm = false;
        VecRmsNorm2048(DF2_SCR_CTX_H, DF2_SCR_CTX_H, DF2_AUX_ENC_NORM, newCtx);

        if (writeCtxHToY) {
            uint32_t ctxHElems = newCtx * 2048u;
            for (uint32_t off = 0u; off < ctxHElems; off += 8192u) {
                uint32_t n = (ctxHElems - off < 8192u) ? (ctxHElems - off) : 8192u;
                DataCopy(workF[0], gSt[DF2_SCR_CTX_H + off], n);
                SetFlag<HardEvent::MTE2_MTE3>(0);
                WaitFlag<HardEvent::MTE2_MTE3>(0);
                DataCopy(gY[off], workF[0], n);
                if (off + n < ctxHElems) {
                    SetFlag<HardEvent::MTE3_MTE2>(0);
                    WaitFlag<HardEvent::MTE3_MTE2>(0);
                }
            }
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }

        PrecomputeRopeTable(newCtx, ctxPosStart);
        for (uint32_t l = 0u; l < 5u; ++l) {
            uint32_t auxL = DF2_AUX_L0 + l * DF2_AUX_LSTRIDE;
            if (aw4G128) {
                uint64_t bL = DF2_T57_L0_BASE + static_cast<uint64_t>(l) * DF2_T57_LSTRIDE;
                GemmAW4_G128<true>(bL + DF2_T57_OFF_K, 1u, 4u, DF2_SCR_CTX_H, 2048u, DF2_SCR_K, 256u, newCtx, (l != 0u));
                GemmAW4_G128<true>(bL + DF2_T57_OFF_V, 1u, 4u, DF2_SCR_CTX_H, 2048u, DF2_SCR_V, 256u, newCtx, true);
            } else if (l == 0u || allW8) {
                uint64_t bW8 = DF2_L0_BASE + static_cast<uint64_t>(l) * DF2_W8_LSTRIDE;
                GemmW8_G256(bW8 + DF2_W8_K, 1u, 4u, DF2_SCR_CTX_H, 2048u, DF2_SCR_K, 256u, newCtx, (l != 0u));
                GemmW8_G256(bW8 + DF2_W8_V, 1u, 4u, DF2_SCR_CTX_H, 2048u, DF2_SCR_V, 256u, newCtx, true);
            } else {
                uint64_t bL = DF2_L1_BASE + static_cast<uint64_t>(l - 1u) * DF2_L14_STRIDE;
                GemmAW4_G256(bL + DF2_L14_K, 1u, 4u, DF2_SCR_CTX_H, 2048u, DF2_SCR_K, 256u, newCtx, true);
                GemmAW4_G256(bL + DF2_L14_V, 1u, 4u, DF2_SCR_CTX_H, 2048u, DF2_SCR_V, 256u, newCtx, true);
            }
            // Fused K Norm+RoPE stays in workF[0..newCtx*256-1] (writeBack=false -> skips redundant SCR_K GM write+read!)
            VecNormRope128InPlace(DF2_SCR_K, auxL + DF2_AUX_KNORM, newCtx, 2u, false);

            uint32_t kvLayerK = (l * 2u + 0u) * DF2_KV_WIN * 256u;
            uint32_t kvLayerV = (l * 2u + 1u) * DF2_KV_WIN * 256u;
            DataCopy(workF[2048], gSt[DF2_SCR_V], newCtx * 256u);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0);
            Cast(smH[0],    workF[0],    RoundMode::CAST_RINT, static_cast<int32_t>(newCtx * 256u));
            Cast(smH[2048], workF[2048], RoundMode::CAST_RINT, static_cast<int32_t>(newCtx * 256u));
            SetFlag<HardEvent::V_MTE3>(0);
            WaitFlag<HardEvent::V_MTE3>(0);
            uint32_t slot0 = ctxPosStart & DF2_KV_MASK;
            if (slot0 + newCtx <= DF2_KV_WIN) {
                DataCopy(gKvH[kvLayerK + slot0 * 256u], smH[0],    newCtx * 256u);
                DataCopy(gKvH[kvLayerV + slot0 * 256u], smH[2048], newCtx * 256u);
            } else {
                uint32_t nFirst  = DF2_KV_WIN - slot0;
                uint32_t nSecond = newCtx - nFirst;
                DataCopy(gKvH[kvLayerK + slot0 * 256u], smH[0],                 nFirst  * 256u);
                DataCopy(gKvH[kvLayerV + slot0 * 256u], smH[2048],              nFirst  * 256u);
                DataCopy(gKvH[kvLayerK],                smH[nFirst * 256u],     nSecond * 256u);
                DataCopy(gKvH[kvLayerV],                smH[2048u + nFirst * 256u], nSecond * 256u);
            }
            SetFlag<HardEvent::MTE3_V>(0);
            WaitFlag<HardEvent::MTE3_V>(0);
        }
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        pmu[5] += GetSystemCycle() - tc0;
        inUpdateCtx = false;
        XraySwitch(XRAY_FFN_SILU_NORM);
    }

    // ========================================================================
    // Full 5-Layer DFlash2 Draft Block Forward (B <= 8)
    //   flags & 1u: run selector_hidden projection

    //   flags & 4u: All-W8 mode (L0..L4 all W8_G256; default 0 = Hybrid v2)
    //   flags & 8u: T57 uniform AW4_G128 mode
    // ========================================================================
    __aicore__ __attribute__((noinline)) void RunDraftBlock(
            uint32_t B, uint32_t ctxLen, uint32_t posStart, uint32_t flags, uint32_t lmByteOff = 0u,
            bool megaEmb = false) {
        if (B == 0u) B = 8u;
        if (B > 8u)  B = 8u;
        const bool allW8   = ((flags & 4u) != 0u);
        const bool aw4G128 = ((flags & 8u) != 0u);

        PrecomputeRopeTable(B, posStart);
        BuildKvChunkTable(B, ctxLen, posStart);

        uint32_t bElems = B * 2048u;
        if (megaEmb) {
            // Row 0: per-step anchor embedding; Rows 1..B-1: session-immutable pre-staged [MASK] (1 GM read!).
            DataCopy(workF[0], gSt[DF2_MEGA_ANCHOR_EMB], 2048u);
            if (B > 1u) DataCopy(workF[2048], gSt[DF2_MEGA_MASK_EMB], 2048u);
            SetFlag<HardEvent::MTE2_MTE3>(0); WaitFlag<HardEvent::MTE2_MTE3>(0);
            DataCopy(gSt[DF2_SCR_RES], workF[0], 2048u);
            for (uint32_t r = 1u; r < B; ++r) {
                DataCopy(gSt[DF2_SCR_RES + r * 2048u], workF[2048], 2048u);
            }
            SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
        } else {
            for (uint32_t off = 0u; off < bElems; off += 8192u) {
                uint32_t n = (bElems - off < 8192u) ? (bElems - off) : 8192u;
                DataCopy(workF[0], gX[off], n);
                SetFlag<HardEvent::MTE2_MTE3>(0); WaitFlag<HardEvent::MTE2_MTE3>(0);
                DataCopy(gSt[DF2_SCR_RES + off], workF[0], n);
                if (off + n < bElems) {
                    SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
                }
            }
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }

        for (uint32_t l = 0u; l < 5u; ++l) {
            uint32_t auxL = DF2_AUX_L0 + l * DF2_AUX_LSTRIDE;
            if (aw4G128) {
                const bool fp32Aw4 = ((flags & 64u) != 0u);
                uint64_t bL = DF2_T57_L0_BASE + static_cast<uint64_t>(l) * DF2_T57_LSTRIDE;
                VecRmsNorm2048(DF2_SCR_RES, DF2_SCR_X, auxL + DF2_AUX_ANORM, B);
                GemmW8_G256(bL + DF2_T57_OFF_ACONVP, 2u, 4u, DF2_SCR_X, 2048u, DF2_SCR_COEF, 512u, B, false);
                VecGroupedConv(DF2_SCR_X, DF2_SCR_COEF, auxL + DF2_AUX_ACONVB, DF2_SCR_CONVX, B, 0u, false);

                if (fp32Aw4) {
                    GemmAW4_G128<true>(bL + DF2_T57_OFF_Q, 8u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_Q, 2048u, B, false, true);
                    GemmAW4_G128<true>(bL + DF2_T57_OFF_K, 1u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_K, 256u,  B, true,  false);
                    GemmAW4_G128<true>(bL + DF2_T57_OFF_V, 1u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_V, 256u,  B, true,  false);
                } else {
                    GemmAW4_G128<false>(bL + DF2_T57_OFF_Q, 8u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_Q, 2048u, B, false, true);
                    GemmAW4_G128<false>(bL + DF2_T57_OFF_K, 1u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_K, 256u,  B, true,  false);
                    GemmAW4_G128<false>(bL + DF2_T57_OFF_V, 1u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_V, 256u,  B, true,  false);
                }

                VecNormRope128InPlace(DF2_SCR_Q, auxL + DF2_AUX_QNORM, B, 16u);
                VecNormRope128InPlace(DF2_SCR_K, auxL + DF2_AUX_KNORM, B, 2u);
                CubeGqaAttn(l, B, ctxLen, posStart);

                if (fp32Aw4) GemmAW4_G128<true>(bL + DF2_T57_OFF_O,  8u, 4u, DF2_SCR_ATTNO, 2048u, DF2_SCR_OPROJ, 2048u, B, false, false);
                else         GemmAW4_G128<false>(bL + DF2_T57_OFF_O, 8u, 4u, DF2_SCR_ATTNO, 2048u, DF2_SCR_OPROJ, 2048u, B, false, false);
                VecGroupedConv(DF2_SCR_OPROJ, DF2_SCR_COEF, auxL + DF2_AUX_ACONVB, DF2_SCR_RES, B, 1u, true);

                VecRmsNorm2048(DF2_SCR_RES, DF2_SCR_X, auxL + DF2_AUX_FNORM, B);
                GemmW8_G256(bL + DF2_T57_OFF_FCONVP, 2u, 4u, DF2_SCR_X, 2048u, DF2_SCR_COEF, 512u, B, false);
                VecGroupedConv(DF2_SCR_X, DF2_SCR_COEF, auxL + DF2_AUX_FCONVB, DF2_SCR_CONVX, B, 0u, false);

                if (fp32Aw4) {
                    GemmAW4_G128<true>(bL + DF2_T57_OFF_GATE, 24u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_GATE, 6144u, B, false, true);
                    GemmAW4_G128<true>(bL + DF2_T57_OFF_UP,   24u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_UP,   6144u, B, true,  false);
                    GemmAW4_G128<true>(bL + DF2_T57_OFF_DOWN, 8u, 12u, DF2_SCR_GATE,  6144u, DF2_SCR_DOWN, 2048u, B, false, false, DF2_SCR_UP);
                } else {
                    GemmAW4_G128<false>(bL + DF2_T57_OFF_GATE, 24u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_GATE, 6144u, B, false, true);
                    GemmAW4_G128<false>(bL + DF2_T57_OFF_UP,   24u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_UP,   6144u, B, true,  false);
                    GemmAW4_G128<false>(bL + DF2_T57_OFF_DOWN, 8u, 12u, DF2_SCR_GATE,  6144u, DF2_SCR_DOWN, 2048u, B, false, false, DF2_SCR_UP);
                }
                VecGroupedConv(DF2_SCR_DOWN, DF2_SCR_COEF, auxL + DF2_AUX_FCONVB, DF2_SCR_RES, B, 1u, true);
            } else if (l == 0u || allW8) {
                uint64_t bW8 = DF2_L0_BASE + static_cast<uint64_t>(l) * DF2_W8_LSTRIDE;
                VecRmsNorm2048(DF2_SCR_RES, DF2_SCR_X, auxL + DF2_AUX_ANORM, B);
                GemmW8_G256(bW8 + DF2_W8_ACONVP, 2u, 4u, DF2_SCR_X, 2048u, DF2_SCR_COEF, 512u, B, false);
                VecGroupedConv(DF2_SCR_X, DF2_SCR_COEF, auxL + DF2_AUX_ACONVB, DF2_SCR_CONVX, B, 0u, false);

                GemmW8_G256(bW8 + DF2_W8_Q, 8u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_Q, 2048u, B, false);
                GemmW8_G256(bW8 + DF2_W8_K, 1u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_K, 256u,  B, true);
                GemmW8_G256(bW8 + DF2_W8_V, 1u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_V, 256u,  B, true);

                VecNormRope128InPlace(DF2_SCR_Q, auxL + DF2_AUX_QNORM, B, 16u);
                VecNormRope128InPlace(DF2_SCR_K, auxL + DF2_AUX_KNORM, B, 2u);
                CubeGqaAttn(l, B, ctxLen, posStart);

                GemmW8_G256(bW8 + DF2_W8_O, 8u, 4u, DF2_SCR_ATTNO, 2048u, DF2_SCR_OPROJ, 2048u, B, false);
                VecGroupedConv(DF2_SCR_OPROJ, DF2_SCR_COEF, auxL + DF2_AUX_ACONVB, DF2_SCR_RES, B, 1u, true);

                VecRmsNorm2048(DF2_SCR_RES, DF2_SCR_X, auxL + DF2_AUX_FNORM, B);
                GemmW8_G256(bW8 + DF2_W8_FCONVP, 2u, 4u, DF2_SCR_X, 2048u, DF2_SCR_COEF, 512u, B, false);
                VecGroupedConv(DF2_SCR_X, DF2_SCR_COEF, auxL + DF2_AUX_FCONVB, DF2_SCR_CONVX, B, 0u, false);

                GemmW8_G256(bW8 + DF2_W8_GATE, 24u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_GATE, 6144u, B, false);
                GemmW8_G256(bW8 + DF2_W8_UP,   24u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_UP,   6144u, B, true);
                if (l == 0u) {
                    GemmW8_G256<true>(bW8 + DF2_W8_DOWN,  8u, 12u, DF2_SCR_GATE, 6144u, DF2_SCR_DOWN, 2048u, B, false, DF2_SCR_UP);
                } else {
                    GemmW8_G256<false>(bW8 + DF2_W8_DOWN, 8u, 12u, DF2_SCR_GATE, 6144u, DF2_SCR_DOWN, 2048u, B, false, DF2_SCR_UP);
                }
                VecGroupedConv(DF2_SCR_DOWN, DF2_SCR_COEF, auxL + DF2_AUX_FCONVB, DF2_SCR_RES, B, 1u, true);
            } else {
                uint64_t bL = DF2_L1_BASE + static_cast<uint64_t>(l - 1u) * DF2_L14_STRIDE;
                VecRmsNorm2048(DF2_SCR_RES, DF2_SCR_X, auxL + DF2_AUX_ANORM, B);
                GemmW8_G256(bL + DF2_L14_ACONVP, 2u, 4u, DF2_SCR_X, 2048u, DF2_SCR_COEF, 512u, B, false);
                VecGroupedConv(DF2_SCR_X, DF2_SCR_COEF, auxL + DF2_AUX_ACONVB, DF2_SCR_CONVX, B, 0u, false);

                GemmAW4_G256(bL + DF2_L14_Q, 8u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_Q, 2048u, B, false);
                GemmAW4_G256(bL + DF2_L14_K, 1u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_K, 256u,  B, true);
                GemmAW4_G256(bL + DF2_L14_V, 1u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_V, 256u,  B, true);

                VecNormRope128InPlace(DF2_SCR_Q, auxL + DF2_AUX_QNORM, B, 16u);
                VecNormRope128InPlace(DF2_SCR_K, auxL + DF2_AUX_KNORM, B, 2u);
                CubeGqaAttn(l, B, ctxLen, posStart);

                GemmAW4_G256(bL + DF2_L14_O, 8u, 4u, DF2_SCR_ATTNO, 2048u, DF2_SCR_OPROJ, 2048u, B, false);
                VecGroupedConv(DF2_SCR_OPROJ, DF2_SCR_COEF, auxL + DF2_AUX_ACONVB, DF2_SCR_RES, B, 1u, true);

                VecRmsNorm2048(DF2_SCR_RES, DF2_SCR_X, auxL + DF2_AUX_FNORM, B);
                GemmW8_G256(bL + DF2_L14_FCONVP, 2u, 4u, DF2_SCR_X, 2048u, DF2_SCR_COEF, 512u, B, false);
                VecGroupedConv(DF2_SCR_X, DF2_SCR_COEF, auxL + DF2_AUX_FCONVB, DF2_SCR_CONVX, B, 0u, false);

                GemmAW4_G256(bL + DF2_L14_GATE, 24u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_GATE, 6144u, B, false);
                GemmAW4_G256(bL + DF2_L14_UP,   24u, 4u, DF2_SCR_CONVX, 2048u, DF2_SCR_UP,   6144u, B, true);
                GemmAW4_G256(bL + DF2_L14_DOWN, 8u, 12u, DF2_SCR_GATE,  6144u, DF2_SCR_DOWN, 2048u, B, false, DF2_SCR_UP);
                VecGroupedConv(DF2_SCR_DOWN, DF2_SCR_COEF, auxL + DF2_AUX_FCONVB, DF2_SCR_RES, B, 1u, true);
            }
        }

        VecRmsNorm2048(DF2_SCR_RES, DF2_SCR_HFINAL, DF2_AUX_OUT_NORM, B);
        if ((flags & 32u) == 0u) {
            for (uint32_t off = 0u; off < bElems; off += 8192u) {
                uint32_t n = (bElems - off < 8192u) ? (bElems - off) : 8192u;
                DataCopy(workF[0], gSt[DF2_SCR_HFINAL + off], n);
                SetFlag<HardEvent::MTE2_MTE3>(0); WaitFlag<HardEvent::MTE2_MTE3>(0);
                DataCopy(gY[off], workF[0], n);
                if (off + n < bElems) {
                    SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
                }
            }
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }

        if ((flags & 1u) && B > 1u) {
            uint32_t nSel = B - 1u;
            uint64_t selOff = aw4G128 ? DF2_T57_BOFF_SEL : DF2_BOFF_SEL;
            GemmW8_G256(selOff, 1u, 4u, DF2_SCR_HFINAL + 2048u, 2048u, DF2_SCR_SEL, 256u, nSel, false);
            DataCopy(workF[0], gSt[DF2_SCR_SEL], nSel * 256u);
            SetFlag<HardEvent::MTE2_MTE3>(0);
            WaitFlag<HardEvent::MTE2_MTE3>(0);
            DataCopy(gY[16384u], workF[0], nSel * 256u);
            SetFlag<HardEvent::MTE3_MTE2>(0);
            WaitFlag<HardEvent::MTE3_MTE2>(0);
        }

        if ((flags & 16u) && B > 1u) {
            RunFusedLmTop16(static_cast<uint64_t>(lmByteOff), DF2_SCR_HFINAL + 2048u, B - 1u);
        }
    }

    __aicore__ inline void Run() {
        int64_t t0 = GetSystemCycle();
        uint32_t opMode      = static_cast<uint32_t>(cmdUb.GetValue(0));
        uint32_t B           = static_cast<uint32_t>(cmdUb.GetValue(1));
        uint32_t ctxLen      = static_cast<uint32_t>(cmdUb.GetValue(2));
        uint32_t posStart    = static_cast<uint32_t>(cmdUb.GetValue(3));
        uint32_t newCtx      = static_cast<uint32_t>(cmdUb.GetValue(4));
        uint32_t ctxPosStart = static_cast<uint32_t>(cmdUb.GetValue(5));
        uint32_t flags       = static_cast<uint32_t>(cmdUb.GetValue(6));
        uint32_t lmByteOff   = static_cast<uint32_t>(cmdUb.GetValue(7));
        uint32_t ticket      = static_cast<uint32_t>(cmdUb.GetValue(8));
        // Only incremental appends. Never guess a package or silently clamp
        // a position: signal rejection in the int64 PMU completion word.
        if (opMode > 2u || !B || B > 8u || newCtx > 8u || (flags & 2u) || (flags & 12u) == 12u ||
            (lmByteOff != 0u && lmByteOff != 16777216u) || ctxLen > 18432u - newCtx ||
            (opMode == 0u ? newCtx != 0u : (!newCtx || ctxPosStart != ctxLen)) ||
            (opMode != 1u && (posStart != ctxLen + newCtx || B > 18432u - posStart))) {
            LocalTensor<int64_t> failure = metaUb.Get<int64_t>();
            for (uint32_t i = 0; i < 4u; ++i) failure.SetValue(i, -1);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gY[18432u], metaF[0], 8u);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        const bool allW8     = ((flags & 4u) != 0u);
        const bool aw4G128   = ((flags & 8u) != 0u);
        pmu[6] = 0; // fused LM-Head cycles
        pmu[7] = static_cast<int64_t>((opMode << 16u) | B);

        if (opMode == 0u) {
            RunDraftBlock(B, ctxLen, posStart, flags, lmByteOff);
        } else if (opMode == 1u) {
            RunUpdateCtx(newCtx, ctxPosStart, true, allW8, aw4G128);
        } else if (opMode == 2u) {
            RunUpdateCtx(newCtx, ctxPosStart, false, allW8, aw4G128);
            RunDraftBlock(B, ctxLen + newCtx, posStart, flags, lmByteOff);
        }

        XraySwitch(XRAY_FFN_SILU_NORM);
        int64_t totalXray = 0;
        for (uint32_t i = 0u; i < 8u; ++i) totalXray += xray[i];
        pmu[0] = totalXray;
        pmu[1] = xray[XRAY_ACT_QUANT] + xray[XRAY_LINEAR_GEMMS];
        pmu[2] = xray[XRAY_SLIDING_ATTN];
        pmu[3] = xray[XRAY_GROUPED_CONV] + xray[XRAY_FFN_SILU_NORM];
        pmu[5] = xray[XRAY_UPDATE_CTX];
        pmu[6] = xray[XRAY_DRAFT_LM_GEMM] + xray[XRAY_DRAFT_LM_TOP16];

        // Drain MTE2/V before scalar writes into metaUb (avoids racing VecNormRope128InPlace's metaF load!).
        PipeBarrier<PIPE_ALL>();
        LocalTensor<int64_t> pmuOut = metaUb.Get<int64_t>()[0];
        for (uint32_t i = 0u; i < 8u; ++i) {
            pmuOut.SetValue(i,      pmu[i]);
            pmuOut.SetValue(8u + i, xray[i]);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(gY[18432u], metaF[0], 16u);
        DataCopy(gY[18720u], metaF[16], 16u);
        PipeBarrier<PIPE_ALL>();
        if ((flags & 176u) == 176u && (ticket >> 24) == 0x5au) {
            // Fused LM + skip-HFinal + early completion. Read back 4 KiB
            // across the output tail before publishing a separate cache line.
            DataCopy(metaF[0], gY[17712u], 1024u);
            PipeBarrier<PIPE_ALL>();
            LocalTensor<uint32_t> bell = metaUb.Get<uint32_t>();
            bell.SetValue(0, ticket);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gY[18736u], metaF[0], 8u);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // Zero-DCCI poll for Host anchor embedding ready during UpdateCtx(E) (70 ms hard cap).
    __aicore__ inline uint32_t WaitDf2AnchorReady(uint32_t stepTag, uint32_t& outFlKvLen) {
        int64_t tw0 = GetSystemCycle();
        constexpr int64_t kWaitLimit = 448000LL; // 70 ms @ 6.4 MHz
        GlobalTensor<uint32_t> gStU;
        gStU.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(state_gm), DF2_STATE_FLOATS);
        LocalTensor<uint32_t> rx = metaUb.Get<uint32_t>();
        const uint32_t wantHi = (stepTag & 0xFFFFu) << 16u;
        outFlKvLen = 0u;
        for (;;) {
            DataCopy(rx[0], gStU[DF2_MEGA_RX], 16u);
            SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);
            const uint32_t w = rx.GetValue(0);
            if (w == 0xDEADBEEFu) { pmu[4] += GetSystemCycle() - tw0; return 0xFFFFFFFFu; }
            if ((w & 0xFFFF00FFu) == (wantHi | 0xA5u)) {
                outFlKvLen = rx.GetValue(1);
                pmu[4] += GetSystemCycle() - tw0;
                return (w >> 8u) & 0xFFu;
            }
            if ((GetSystemCycle() - tw0) > kWaitLimit) {
                pmu[4] += GetSystemCycle() - tw0;
                return 0xFFFFFFFFu;
            }
        }
    }

    __aicore__ inline void RunMegaPhase(
            uint32_t runDf2, uint32_t newCtx, uint32_t ctxPosStart, uint32_t flags,
            uint32_t lmByteOff, uint32_t stepTag, uint32_t endTicket, uint32_t draftB) {
        const bool allW8        = ((flags & 4u) != 0u);
        const bool aw4G128      = ((flags & 8u) != 0u);
        const bool flTrunc      = ((flags & DF2_FLAG_FREELONG_TRUNC) != 0u);
        uint32_t B = draftB;
        uint32_t opMode = 2u;

        if (runDf2 == 1u) {
            // Mode 4: Standard path runs UpdateCtx(E) overlapped with Host 1-embedding lookup.
            // FreeLong Hybrid NPU-Tail (flags & 256): Host already gathered & RoPEd [0..wHist-1]
            // in parallel with L24..L39; wait for wHist (~0.05 ms), run exact NPU UpdateCtx(E, wHist)
            // (~0.25 ms, zero CPU-MoE contention!), then RunDraftBlock(B, wHist + E)!
            if (!flTrunc) {
                RunUpdateCtx(newCtx, ctxPosStart, false, allW8, aw4G128, true);
            }
            int64_t awBefore = pmu[4];
            uint32_t flWHist = 0u;
            uint32_t need = WaitDf2AnchorReady(stepTag, flWHist);
            int64_t awCyc = pmu[4] - awBefore;
            if (need > 7u || (flTrunc && (flWHist + newCtx + (need + 1u) > 2048u))) {
                LocalTensor<int64_t> failure = metaUb.Get<int64_t>();
                for (uint32_t i = 0u; i < 4u; ++i) failure.SetValue(i, -1);
                PipeBarrier<PIPE_ALL>();
                DataCopy(gY[18432u], metaF[0], 8u);
                PipeBarrier<PIPE_ALL>();
                return;
            }
            if (flTrunc && newCtx > 0u) {
                RunUpdateCtx(newCtx, flWHist, false, allW8, aw4G128, true);
            }
            if (need > 0u) {
                B = need + 1u;
                opMode = 2u;
                const uint32_t effCtx = flTrunc ? (flWHist + newCtx) : (ctxPosStart + newCtx);
                RunDraftBlock(B, effCtx, effCtx, (flags & ~DF2_FLAG_FREELONG_TRUNC) | 32u, lmByteOff, true);
            } else {
                B = 8u;
                opMode = 1u;
            }
            pmu[4] = awCyc;
        } else {
            // Mode 5: DF2-only bootstrap/drain inside Mega-OMC (0 separate draftExec needed!).
            if (newCtx > 0u) RunUpdateCtx(newCtx, ctxPosStart, false, allW8, aw4G128, true);
            if (B > 1u) {
                opMode = (newCtx > 0u) ? 2u : 0u;
                RunDraftBlock(B, ctxPosStart + newCtx, ctxPosStart + newCtx, flags | 32u, lmByteOff, true);
            } else {
                B = 8u;
                opMode = 1u;
            }
        }

        XraySwitch(XRAY_FFN_SILU_NORM);
        int64_t totalXray = 0;
        for (uint32_t i = 0u; i < 8u; ++i) totalXray += xray[i];
        pmu[0] = totalXray;
        pmu[1] = xray[XRAY_ACT_QUANT] + xray[XRAY_LINEAR_GEMMS];
        pmu[2] = xray[XRAY_SLIDING_ATTN];
        pmu[3] = xray[XRAY_GROUPED_CONV] + xray[XRAY_FFN_SILU_NORM];
        // pmu[4] = anchorWaitCyc
        pmu[5] = xray[XRAY_UPDATE_CTX];
        pmu[6] = xray[XRAY_DRAFT_LM_GEMM] + xray[XRAY_DRAFT_LM_TOP16];
        pmu[7] = static_cast<int64_t>((opMode << 16u) | B);

        // Drain MTE2/V before scalar writes into metaUb (critical when flTrunc runs RunUpdateCtx last on need==0!).
        PipeBarrier<PIPE_ALL>();
        LocalTensor<int64_t> pmuOut = metaUb.Get<int64_t>()[0];
        for (uint32_t i = 0u; i < 8u; ++i) {
            pmuOut.SetValue(i,      pmu[i]);
            pmuOut.SetValue(8u + i, xray[i]);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(gY[18432u], metaF[0], 16u);
        DataCopy(gY[18720u], metaF[16], 16u);
        PipeBarrier<PIPE_ALL>();
        if ((endTicket >> 24) == 0x5eu) {
            DataCopy(metaF[0], gY[17712u], 1024u);
            PipeBarrier<PIPE_ALL>();
            LocalTensor<uint32_t> bell = metaUb.Get<uint32_t>();
            bell.SetValue(0, endTicket);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gY[18736u], metaF[0], 8u);
            PipeBarrier<PIPE_ALL>();
        }
    }
