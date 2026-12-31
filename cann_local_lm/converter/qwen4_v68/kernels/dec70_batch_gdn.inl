    static constexpr Reg::CastTrait kGdnF32ToF16{
        Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

    // Keep time order and FP32 Mula order. A local store->load fence
    // publishes each delta to the next row without exiting the VF. Keep the
    // row index dynamic: unrolling spills the indexed pointers on dav-l300.
    __aicore__ inline void WyBlock(uint32_t hv, uint32_t rows) {
        __ubuf__ float* pf = reinterpret_cast<__ubuf__ float*>(partialF[0].GetPhyAddr());
        __ubuf__ float* sq = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
        __ubuf__ float* cf = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr()) + hv;
        __VEC_SCOPE__ {
            uint32_t cnt = 64u;
            Reg::MaskReg m = Reg::UpdateMask<float>(cnt);
            Reg::RegTensor<float> k0, k1, q0, q1, d0, d1, v0, v1, coef;
            #pragma nounroll
            for (uint32_t t = 0; t < rows; ++t) {
                uint32_t kk = 24u + t * (t - 1u) / 2u, kq = 52u + t * (t + 1u) / 2u;
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(coef, cf + t * 32u);
                Reg::LoadAlign(k0, pf + t * 256u);        Reg::Mul(k0, k0, coef, m);
                Reg::LoadAlign(k1, pf + t * 256u + 64u);  Reg::Mul(k1, k1, coef, m);
                Reg::LoadAlign(q0, pf + t * 256u + 128u); Reg::Mul(q0, q0, coef, m);
                Reg::LoadAlign(q1, pf + t * 256u + 192u); Reg::Mul(q1, q1, coef, m);
                #pragma nounroll
                for (uint16_t i = 0; i < t; ++i) {
                    Reg::LoadAlign(d0, sq + 1024u + i * 128u);
                    Reg::LoadAlign(d1, sq + 1088u + i * 128u);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(coef, cf + (kk + i) * 32u);
                    Reg::Mula(k0, d0, coef, m); Reg::Mula(k1, d1, coef, m);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(coef, cf + (kq + i) * 32u);
                    Reg::Mula(q0, d0, coef, m); Reg::Mula(q1, d1, coef, m);
                }
                Reg::LoadAlign(v0, pf + 2048u + t * 128u); Reg::Sub(v0, v0, k0, m);
                Reg::LoadAlign(v1, pf + 2112u + t * 128u); Reg::Sub(v1, v1, k1, m);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(coef, cf + 256u + t * 32u);
                Reg::Mul(d0, v0, coef, m); Reg::Mul(d1, v1, coef, m);
                Reg::StoreAlign(sq + 1024u + t * 128u, d0, m); Reg::StoreAlign(sq + 1088u + t * 128u, d1, m);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(coef, cf + (kq + t) * 32u);
                Reg::Mula(q0, d0, coef, m); Reg::Mula(q1, d1, coef, m);
                Reg::StoreAlign(sq + t * 128u, q0, m); Reg::StoreAlign(sq + 64u + t * 128u, q1, m);
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(coef, cf + 512u + t * 32u);
                Reg::Mul(v0, d0, coef, m); Reg::Mul(v1, d1, coef, m);
                Reg::StoreAlign(pf + 3072u + t * 128u, v0, m); Reg::StoreAlign(pf + 3136u + t * 128u, v1, m);
                Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
            }
        }
        PipeBarrier<PIPE_V>();
    }

    // Process two WY rows per iteration. They share every prior delta;
    // the last contribution to row t+1 comes directly from row t in FP32.
    // Keep t dynamic: fully unrolling all eight rows spills VF parameters.
    static __simd_vf__ inline void WyDefer8(__ubuf__ half* in, __ubuf__ float* cf,
                                           __ubuf__ half* smOut, __ubuf__ half* sqLo,
                                           __ubuf__ float* delta) {
        uint32_t cnt = 64u, lanes = 128u;
        Reg::MaskReg m = Reg::UpdateMask<float>(cnt);
        Reg::MaskReg mh = Reg::UpdateMask<half>(lanes);
        Reg::RegTensor<float> k0, k1, q0, q1, v0, v1, coef;
        Reg::RegTensor<float> k2, k3, q2, q3, d0, d1;
        Reg::RegTensor<half> h;
#define WY8_COEF(R) Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(coef, cf + (R) * 32u)
#define WY8_READ(D, OFF) \
                Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h, in + (OFF)); \
                Reg::Cast<float, half, kF16ToF32Even>(D, h, mh)
#define WY8_SAVE(DST, X) \
                Reg::Cast<half, float, kGdnF32ToF16>(h, X, m); \
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(DST, h, m)
#define WY8_INIT(T, K0, K1, Q0, Q1) \
            WY8_COEF(T); \
            WY8_READ(K0, (T) * 256u);        Reg::Mul(K0, K0, coef, m); \
            WY8_READ(K1, (T) * 256u + 64u);  Reg::Mul(K1, K1, coef, m); \
            WY8_READ(Q0, (T) * 256u + 128u); Reg::Mul(Q0, Q0, coef, m); \
            WY8_READ(Q1, (T) * 256u + 192u); Reg::Mul(Q1, Q1, coef, m)
#define WY8_ACC(R, X, Y) \
            WY8_COEF(R); Reg::Mula(X, d0, coef, m); Reg::Mula(Y, d1, coef, m)
#define WY8_FINISH(T, SELF, K0, K1, Q0, Q1, DST) \
            WY8_READ(v0, 2048u + (T) * 128u); Reg::Sub(v0, v0, K0, m); \
            WY8_READ(v1, 2112u + (T) * 128u); Reg::Sub(v1, v1, K1, m); \
            WY8_COEF(8u + (T)); Reg::Mul(d0, v0, coef, m); Reg::Mul(d1, v1, coef, m); \
            Reg::StoreAlign(delta + (T) * 128u, d0, m); Reg::StoreAlign(delta + (T) * 128u + 64u, d1, m); \
            WY8_SAVE(smOut + 1024u + (T) * 128u, d0); WY8_SAVE(smOut + 1088u + (T) * 128u, d1); \
            WY8_ACC(SELF, Q0, Q1); \
            WY8_SAVE((DST), Q0); WY8_SAVE((DST) + 64u, Q1); \
            WY8_COEF(16u + (T)); Reg::Mul(v0, d0, coef, m); Reg::Mul(v1, d1, coef, m); \
            WY8_SAVE(smOut + (T) * 128u, v0); WY8_SAVE(smOut + (T) * 128u + 64u, v1)
        #pragma nounroll
        for (uint32_t t = 0; t < 8u; t += 2u) {
            uint32_t kk = 24u + t * (t - 1u) / 2u, kq = 52u + t * (t + 1u) / 2u;
            uint32_t kkNext = kk + t, kqNext = kq + t + 1u;
            WY8_INIT(t, k0, k1, q0, q1);
            WY8_INIT(t + 1u, k2, k3, q2, q3);
            #pragma nounroll
            for (uint16_t i = 0; i < t; ++i) {
                Reg::LoadAlign(d0, delta + i * 128u); Reg::LoadAlign(d1, delta + i * 128u + 64u);
                WY8_ACC(kk + i, k0, k1); WY8_ACC(kq + i, q0, q1);
                WY8_ACC(kkNext + i, k2, k3); WY8_ACC(kqNext + i, q2, q3);
            }
            __ubuf__ half* dst = t < 4u ? sqLo + t * 4096u : smOut + 2048u + (t - 4u) * 128u;
            WY8_FINISH(t, kq + t, k0, k1, q0, q1, dst);
            WY8_ACC(kkNext + t, k2, k3); WY8_ACC(kqNext + t, q2, q3);
            WY8_FINISH(t + 1u, kqNext + t + 1u, k2, k3, q2, q3, dst + (t < 4u ? 4096u : 128u));
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        }
#undef WY8_FINISH
#undef WY8_ACC
#undef WY8_INIT
#undef WY8_SAVE
#undef WY8_READ
#undef WY8_COEF
    }

    // Consume kmOut and vHead directly. UNPACK puts 64 consecutive halves
    // in the even lanes; tails keep dependent deltas in disjoint FP32 scratch.
    __aicore__ inline void WyBlockDefer(uint32_t hv, uint32_t rows, uint32_t smB) {
        __ubuf__ half*  in = reinterpret_cast<__ubuf__ half*>(workUb.Get<half>().GetPhyAddr());
        __ubuf__ float* sq = reinterpret_cast<__ubuf__ float*>(partialF[0].GetPhyAddr());
        __ubuf__ float* cf = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr()) + hv;
        __ubuf__ half*  smOut = reinterpret_cast<__ubuf__ half*>(smH[smB].GetPhyAddr());
        __ubuf__ half*  sqLo  = reinterpret_cast<__ubuf__ half*>(hUb.Get<half>()[hv * 128u].GetPhyAddr());
        if (rows == 8u) {
            WyDefer8(in, cf, smOut, sqLo, sq);
            return;
        }
        __VEC_SCOPE__ {
            uint32_t cnt = 64u;
            Reg::MaskReg m = Reg::UpdateMask<float>(cnt);
            Reg::RegTensor<float> k0, k1, q0, q1, d0, d1, v0, v1, coef;
            Reg::RegTensor<half>  h0, h1;
            uint32_t lanes = 128u;
            Reg::MaskReg mh = Reg::UpdateMask<half>(lanes);
#define GDN_WY_LOAD(D, OFF) \
            Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(h0, in + (OFF)); \
            Reg::Cast<float, half, kF16ToF32Even>(D, h0, mh)
            #pragma nounroll
            for (uint32_t t = 0; t < rows; ++t) {
                uint32_t kk = 24u + t * (t - 1u) / 2u, kq = 52u + t * (t + 1u) / 2u;
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(coef, cf + t * 32u);
                GDN_WY_LOAD(k0, t * 256u);        Reg::Mul(k0, k0, coef, m);
                GDN_WY_LOAD(k1, t * 256u + 64u);  Reg::Mul(k1, k1, coef, m);
                GDN_WY_LOAD(q0, t * 256u + 128u); Reg::Mul(q0, q0, coef, m);
                GDN_WY_LOAD(q1, t * 256u + 192u); Reg::Mul(q1, q1, coef, m);
                #pragma nounroll
                for (uint16_t i = 0; i < t; ++i) {
                    Reg::LoadAlign(d0, sq + 1024u + i * 128u);
                    Reg::LoadAlign(d1, sq + 1088u + i * 128u);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(coef, cf + (kk + i) * 32u);
                    Reg::Mula(k0, d0, coef, m); Reg::Mula(k1, d1, coef, m);
                    Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(coef, cf + (kq + i) * 32u);
                    Reg::Mula(q0, d0, coef, m); Reg::Mula(q1, d1, coef, m);
                }
                GDN_WY_LOAD(v0, 2048u + t * 128u); Reg::Sub(v0, v0, k0, m);
                GDN_WY_LOAD(v1, 2112u + t * 128u); Reg::Sub(v1, v1, k1, m);
#undef GDN_WY_LOAD
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(coef, cf + 256u + t * 32u);
                Reg::Mul(d0, v0, coef, m); Reg::Mul(d1, v1, coef, m);
                Reg::StoreAlign(sq + 1024u + t * 128u, d0, m); Reg::StoreAlign(sq + 1088u + t * 128u, d1, m);
                Reg::Cast<half, float, kGdnF32ToF16>(h0, d0, m);
                Reg::Cast<half, float, kGdnF32ToF16>(h1, d1, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(smOut + 1024u + t * 128u,       h0, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(smOut + 1024u + t * 128u + 64u, h1, m);

                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(coef, cf + (kq + t) * 32u);
                Reg::Mula(q0, d0, coef, m); Reg::Mula(q1, d1, coef, m);
                __ubuf__ half* qDst = (t < 4u) ? (sqLo + t * 4096u) : (smOut + 2048u + (t - 4u) * 128u);
                Reg::Cast<half, float, kGdnF32ToF16>(h0, q0, m);
                Reg::Cast<half, float, kGdnF32ToF16>(h1, q1, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(qDst,       h0, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(qDst + 64u, h1, m);

                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(coef, cf + 512u + t * 32u);
                Reg::Mul(v0, d0, coef, m); Reg::Mul(v1, d1, coef, m);
                Reg::Cast<half, float, kGdnF32ToF16>(h0, v0, m);
                Reg::Cast<half, float, kGdnF32ToF16>(h1, v1, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(smOut + t * 128u,       h0, m);
                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(smOut + t * 128u + 64u, h1, m);
                Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
            }
        }
    }

    // Four contiguous UB rows -> pitched GM. For deferred conv, the first
    // 32 tiles (QKV) go straight to replay; Z retains its regular address.
    __aicore__ inline void StoreDualRows(LocalTensor<float> src, uint32_t first, uint32_t count,
                                        uint32_t tile, uint32_t base, uint32_t stride, uint32_t replay) {
        if (replay && tile < 32u) { base = replay; stride = 8192u; }
        DataCopyParams rows{static_cast<uint16_t>(count), 32u, 0u, static_cast<uint16_t>((stride - 256u) / 8u)};
        DataCopy(gSt[base + first * stride + tile * 256u], src, rows);
    }

    // Both pass-2 producers store eight NZ tiles [16 interleaved K/Q rows,
    // 128 channels]. As for QSA V, use img2col to present ZN to the B port.
    __aicore__ inline void InitGdnKeys(LoadData3DParamsV2Pro &keys) {
        set_loop3_para(1ULL);
        set_fmatrix_b(16ULL | (1ULL << 16));
        keys.channelSize = 128u;
        keys.extConfig = (16ULL << 16) | 128ULL;
        keys.fMatrixCtrl = true;
    }

    __aicore__ inline bool DeferConv() {
        // Tagged fixed-width W32 runs always fold the previous prefix into
        // the next verify. Untagged, adaptive and Ki-DLV keep the old ring.
        return (static_cast<uint32_t>(cmdHdr.GetValue(29)) >> 24) == 0x5au && (cmdHdr.GetValue(23) & 2);
    }

    __aicore__ __attribute__((noinline)) void RunGdn_Batch(
            uint32_t tb, uint32_t stOff, uint32_t gdnIdx, uint32_t startPos,
            uint32_t aFmt, uint32_t bFmt, uint32_t aOff, uint32_t bOff,
            uint32_t ssmAOff, uint32_t ssmDtOff, uint32_t cwOff, uint32_t ssmNormOff, uint32_t baOff,
            uint32_t S) {
        uint32_t pos = startPos;
        bool profGdn = (cmdHdr.GetValue(18) == 3);
        int64_t t0 = GetSystemCycle();

        // 1) Batched QKVZ. Keep the committed conv ring intact until nAcc
        // is known, so a partial acceptance never needs a pre-step snapshot.
        const bool deferConv = S > 1u && DeferConv();
        const bool direct = deferConv && (aFmt == 7u || aFmt == 9u) && S > 4u;
        const uint32_t replay = SCR_B_CONV_RPL + gdnIdx * 8u * 8192u;
        if (aFmt == 9u) {
            if (direct) {
                GemvFlexW4_B128_Batch_Dual8_Fast(tb, aOff, 48u, 4u, SCR_B_X, 2048u, SCR_B_QKVZ, 12288u, S, false, replay);
            } else {
                GemvFlexW4_B128_Batch(tb, aOff, 48u, 4u, SCR_B_X, 2048u, SCR_B_QKVZ, 12288u, S, false);
            }
        } else if (direct) {
            GemvSymW4_B128_Batch_Dual8_Fast(tb, aOff, 48u, 4u, SCR_B_X, 2048u, SCR_B_QKVZ, 12288u,
                                            S, false, 0u, nullptr, nullptr, replay);
        } else {
            GemvSymW4_B128_Batch(tb, aOff, 48u, 4u, SCR_B_X, 2048u, SCR_B_QKVZ, 12288u, S, false);
        }
        int64_t tBa0 = GetSystemCycle();
        xray24[5] += tBa0 - t0;

        if (S > 4u) {
            RunBaCubeFp16_FastFromL1(tb, baOff, SCR_B_BA, 64u, S);
        } else {
            RunBaCubeFp16(tb, baOff, SCR_B_X, 2048u, SCR_B_BA, 64u, S);
        }
        int64_t tBa1 = GetSystemCycle();
        xray24[6] += tBa1 - tBa0;
        pmu[2] += tBa1 - t0;

        int64_t t1 = GetSystemCycle();
        GlobalTensor<float> gAlog;  gAlog.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[tb] + ssmAOff), 32u);
        GlobalTensor<float> gDt;    gDt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[tb] + ssmDtOff), 32u);
        GlobalTensor<float> gNorm;  gNorm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(banks[tb] + ssmNormOff), 128u);
        LocalTensor<float>  bL1F    = bBufL1.Get<float>();
        LocalTensor<half>   bL1Half = bBufL1.Get<half>();
        LocalTensor<half>   hH      = hUb.Get<half>();

        //    bL1 byte map during Step 3:
        //      0..131071     : cw[0..3] (4 x 8192 F32 = 128 KB)
        //      131072..229375: convState[0..2] (3 x 8192 F32 = 96 KB)
        //      262144..327679: q_f32[0..7] (64 KB, bL1F[65536 + t*2048])
        //      327680..393215: k_f32[0..7] (64 KB, bL1F[81920 + t*2048])
        //      393216..458751: qk_f16[0..7] (64 KB, bL1Half[196608 + t*4096])
        //      524288..786431: qkvz_raw[0..7] (256 KB, bL1F[131072 + t*8192])
        //      786432..851967: v_f16[0..7] (64 KB, bL1Half[393216 + t*4096])
        //    auxF map:
        //      [0..31]       = gAlog,  [32..63]      = gDtBias
        //      [256..511]    = beta[0..7][32]
        //      [512..1023]   = raw ba[0..7][64] (temp during Step 3, freed before Step 3.5!)
        //      [2048..2303]  = dec[0..7][32]
        //      [2944..3071]  = gSsmNorm[128] (preserved through Step 4 -> Step 5!)
        DataCopy(auxF[0],    gAlog, 32u);
        DataCopy(auxF[32],   gDt,   32u);
        const bool defer = S > 1u && (cmdHdr.GetValue(23) & 2) != 0;
        const uint32_t lrBaseF = SCR_B_GDN_RPL + gdnIdx * GDN_LR_STRIDE_F;
        const uint32_t fullBaseF = SCR_B_GDN_FULL + gdnIdx * 16384u;
        DataCopy(auxF[2944], gNorm, 128u);
        DataCopy(auxF[512],  gSt[SCR_B_BA], S * 64u);
        SetFlag<HardEvent::MTE2_V>(0);

        // Queue bulky conv reads *after* the small beta/decay inputs so
        // MTE2 can run concurrently with their vector computation.
        CopyGmToL1_Fast(bL1[0], banks[tb] + cwOff, 131072u);
        CopyGmToL1_Fast(bL1[131072], state_gm + static_cast<uint64_t>(stOff) * 4ULL, 98304u);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_gm_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1[524288u].GetPhyAddr()),
                        reinterpret_cast<__gm__ void*>(state_gm + static_cast<uint64_t>(direct ? replay : SCR_B_QKVZ) * 4ULL),
                        0, S, 1024u, direct ? 0u : 512u, 0, PAD_NONE);
#endif
        SetFlag<HardEvent::MTE2_MTE1>(0);

        // 3a) 1-VF Batched Beta/Decay for ALL S tokens (overlapped with MTE2 GM->L1 DMA!)
        WaitFlag<HardEvent::MTE2_V>(0);
        {
            __ubuf__ float* _ba = reinterpret_cast<__ubuf__ float*>(auxF[512].GetPhyAddr());
            __ubuf__ float* _al = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
            __ubuf__ float* _dt = reinterpret_cast<__ubuf__ float*>(auxF[32].GetPhyAddr());
            __ubuf__ float* _bt = reinterpret_cast<__ubuf__ float*>(auxF[256].GetPhyAddr());
            __ubuf__ float* _dc = reinterpret_cast<__ubuf__ float*>(auxF[2048].GetPhyAddr());
            uint16_t _S = static_cast<uint16_t>(S);
            __VEC_SCOPE__ {
                uint32_t cnt32 = 32u;
                Reg::MaskReg m32 = Reg::UpdateMask<float>(cnt32);
                Reg::RegTensor<float> vb, va, vdt, vsa, vOne, tt, x, ax, mx;
                Reg::Duplicate(vOne, 1.0f, m32);
                Reg::LoadAlign(vsa, _al);
                Reg::LoadAlign(vdt, _dt);
                #pragma nounroll
                for (uint16_t t = 0; t < _S; t++) {
                    uint32_t tu = static_cast<uint32_t>(t);
                    Reg::LoadAlign(vb, _ba + tu * 64u);
                    Reg::LoadAlign(va, _ba + tu * 64u + 32u);
                    Reg::Maxs(tt, vb, -40.0f, m32); Reg::Mins(tt, tt, 40.0f, m32);
                    Reg::Neg(tt, tt, m32);          Reg::Exp(tt, tt, m32);
                    Reg::Adds(tt, tt, 1.0f, m32);   Reg::Div(tt, vOne, tt, m32);
                    Reg::StoreAlign(_bt + tu * 32u, tt, m32);
                    Reg::Add(x, va, vdt, m32);
                    Reg::Abs(ax, x, m32);           Reg::Neg(ax, ax, m32);
                    Reg::Exp(ax, ax, m32);          Reg::Adds(ax, ax, 1.0f, m32);
                    Reg::Ln(ax, ax, m32);           Reg::Maxs(mx, x, 0.0f, m32);
                    Reg::Add(ax, ax, mx, m32);      Reg::Mul(ax, ax, vsa, m32);
                    Reg::Exp(ax, ax, m32);
                    Reg::StoreAlign(_dc + tu * 32u, ax, m32);
                }
            }
        }
        // Retain decay for one accepted-prefix commit on the next verify.
        if (S > 1u) {
            SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
            DataCopy(gSt[lrBaseF + 32768u], auxF[2048u], 256u);
            SetFlag<HardEvent::MTE3_V>(0); WaitFlag<HardEvent::MTE3_V>(0);
        }

        // 3b) Save pre-step convState snapshot & update final convState ring + CONV_RPL
        //     (Skip CONpipeline fenceNAP & CONV_RPL completely when S == 1u!)
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        if (S > 1u && !direct) {
            SetFlag<HardEvent::MTE3_MTE1>(0); SetFlag<HardEvent::MTE3_MTE1>(1);
            for (uint32_t i = deferConv ? 3u : 0u; i < S + 3u; ++i) {
                uint8_t ev = static_cast<uint8_t>(i & 1u);
                LocalTensor<float> buf = ev ? hF[0] : smF[0];
                uint32_t src = i < 3u ? 32768u + i * 8192u : 131072u + (i - 3u) * 8192u;
                WaitFlag<HardEvent::MTE3_MTE1>(ev);
                CopyL1ToUb_Fast(buf, bL1F[src], 1024u);
                SetFlag<HardEvent::MTE1_MTE3>(ev); WaitFlag<HardEvent::MTE1_MTE3>(ev);
                if (i < 3u) DataCopy(gSt[SCR_B_CONV_SNAP + (gdnIdx * 3u + i) * 8192u], buf, 8192u);
                else {
                    uint32_t t = i - 3u;
                    DataCopy(gSt[SCR_B_CONV_RPL + (gdnIdx * 8u + t) * 8192u], buf, 8192u);
                    if (!deferConv && t + 3u >= S) DataCopy(gSt[stOff + ((pos + t) % 3u) * 8192u], buf, 8192u);
                }
                SetFlag<HardEvent::MTE3_MTE1>(ev);
            }
            WaitFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(1);
        } else if (S == 1u) {
            CopyL1ToUb_Fast(smF[0], bL1F[131072u], 1024u);
            SetFlag<HardEvent::MTE1_MTE3>(0); WaitFlag<HardEvent::MTE1_MTE3>(0);
            DataCopy(gSt[stOff + (pos % 3u) * 8192u], smF[0], 8192u);
            SetFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(0);
        }

        // 3c) 16-Chunk Double-Buffered Conv1d + SiLU + In-UB Q/K L2-Norm across ALL S tokens!
        //     Slot pp=0: partialF[0..2047] (cw), smF[0..5631] (in), workF[0..4095] (outF), smH[12288..16383] (outH)
        //     Slot pp=1: partialF[2048..4095],   hF[0..5631]  (in), workF[4096..8191],     hH[12288..16383]  (outH)
        uint32_t r0 = pos % 3u;
        uint32_t r1 = (r0 + 1u == 3u) ? 0u : (r0 + 1u);
        uint32_t r2 = (r1 + 1u == 3u) ? 0u : (r1 + 1u);
        SetFlag<HardEvent::MTE3_MTE1>(0); SetFlag<HardEvent::MTE3_MTE1>(1);
        SetFlag<HardEvent::MTE3_V>(0);    SetFlag<HardEvent::MTE3_V>(1);
#define LOAD_C16_BATCH(CH) do { \
    uint32_t _ch = (CH); uint32_t _pp = _ch & 1u; uint32_t _c0 = _ch * 512u; uint8_t _ev = static_cast<uint8_t>(_pp); \
    LocalTensor<float>& _inB = (_pp == 0u) ? smF : hF; \
    WaitFlag<HardEvent::MTE3_MTE1>(_ev); \
    copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(partialF[_pp * 2048u].GetPhyAddr()), \
                      reinterpret_cast<__cbuf__ void*>(bL1F[_c0].GetPhyAddr()), 0, 4u, 64u, 960u, 0); \
    CopyL1ToUb_Fast(_inB[0u],                       bL1F[32768u + r0 * 8192u + _c0], 64u); \
    CopyL1ToUb_Fast(_inB[512u],                     bL1F[32768u + r1 * 8192u + _c0], 64u); \
    CopyL1ToUb_Fast(_inB[1024u],                    bL1F[32768u + r2 * 8192u + _c0], 64u); \
    copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(_inB[1536u].GetPhyAddr()), \
                      reinterpret_cast<__cbuf__ void*>(bL1F[131072u + _c0].GetPhyAddr()), 0, S, 64u, 960u, 0); \
    SetFlag<HardEvent::MTE1_V>(_ev); \
} while (0)
        LOAD_C16_BATCH(0u);
        for (uint32_t ch = 0u; ch < 16u; ++ch) {
            if (ch + 1u < 16u) { LOAD_C16_BATCH(ch + 1u); }
            uint32_t pp = ch & 1u; uint8_t ev = static_cast<uint8_t>(pp);
            LocalTensor<float>& inB  = (pp == 0u) ? smF : hF;
            LocalTensor<half>&  outH = (pp == 0u) ? smH : hH;
            WaitFlag<HardEvent::MTE1_V>(ev);
            WaitFlag<HardEvent::MTE3_V>(ev);
            {
                __ubuf__ float* _w    = reinterpret_cast<__ubuf__ float*>(partialF[pp * 2048u].GetPhyAddr());
                __ubuf__ float* _in   = reinterpret_cast<__ubuf__ float*>(inB[0].GetPhyAddr());
                __ubuf__ float* _out  = reinterpret_cast<__ubuf__ float*>(workF[pp * 4096u].GetPhyAddr());
                __ubuf__ half*  _outH = reinterpret_cast<__ubuf__ half*>(outH[12288u].GetPhyAddr());
                uint16_t _S = static_cast<uint16_t>(S);
                if (ch < 8u) {
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                        Reg::RegTensor<float> w0, w1, w2, w3, s0, s1, s2, s3, s4, a0, a1, t0, t1;
                        uint16_t _S2 = static_cast<uint16_t>(_S & ~1u);
                        #pragma nounroll
                        for (uint16_t i = 0; i < 8; i++) {
                            uint32_t o = static_cast<uint32_t>(i) * 64u;
                            Reg::LoadAlign(w0, _w + o);
                            Reg::LoadAlign(w1, _w + 512u + o);
                            Reg::LoadAlign(w2, _w + 1024u + o);
                            Reg::LoadAlign(w3, _w + 1536u + o);
                            Reg::LoadAlign(s0, _in + o);
                            Reg::LoadAlign(s1, _in + 512u + o);
                            Reg::LoadAlign(s2, _in + 1024u + o);
                            #pragma nounroll
                            for (uint16_t t = 0; t < _S2; t += 2) {
                                uint32_t tu = static_cast<uint32_t>(t);
                                Reg::LoadAlign(s3, _in + (tu + 3u) * 512u + o);
                                Reg::LoadAlign(s4, _in + (tu + 4u) * 512u + o);
                                Reg::Mul(a0, w0, s0, m64);  Reg::Mul(a1, w0, s1, m64);
                                Reg::Mula(a0, w1, s1, m64); Reg::Mula(a1, w1, s2, m64);
                                Reg::Mula(a0, w2, s2, m64); Reg::Mula(a1, w2, s3, m64);
                                Reg::Mula(a0, w3, s3, m64); Reg::Mula(a1, w3, s4, m64);
                                s0 = s2; s1 = s3; s2 = s4;
                                Reg::Maxs(t0, a0, -40.0f, m64); Reg::Maxs(t1, a1, -40.0f, m64);
                                Reg::Mins(t0, t0,  40.0f, m64); Reg::Mins(t1, t1,  40.0f, m64);
                                Reg::Neg(t0, t0, m64);          Reg::Neg(t1, t1, m64);
                                Reg::Exp(t0, t0, m64);          Reg::Exp(t1, t1, m64);
                                Reg::Adds(t0, t0, 1.0f, m64);   Reg::Adds(t1, t1, 1.0f, m64);
                                Reg::Div(a0, a0, t0, m64);      Reg::Div(a1, a1, t1, m64);
                                Reg::StoreAlign(_out + tu * 512u + o,         a0, m64);
                                Reg::StoreAlign(_out + (tu + 1u) * 512u + o,  a1, m64);
                            }
                            if (_S & 1u) {
                                uint32_t tu = static_cast<uint32_t>(_S2);
                                Reg::LoadAlign(s3, _in + (tu + 3u) * 512u + o);
                                Reg::Mul(a0, w0, s0, m64);
                                Reg::Mula(a0, w1, s1, m64);
                                Reg::Mula(a0, w2, s2, m64);
                                Reg::Mula(a0, w3, s3, m64);
                                Reg::Maxs(t0, a0, -40.0f, m64); Reg::Mins(t0, t0, 40.0f, m64);
                                Reg::Neg(t0, t0, m64);          Reg::Exp(t0, t0, m64);
                                Reg::Adds(t0, t0, 1.0f, m64);   Reg::Div(a0, a0, t0, m64);
                                Reg::StoreAlign(_out + tu * 512u + o, a0, m64);
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();
                    float _num = (ch < 4u) ? 0.0883883476f : 1.0f;
                    uint16_t _nH = static_cast<uint16_t>(S * 4u);
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u, cnt1 = 1u;
                        Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                        Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                        Reg::RegTensor<float> x0, x1, s0, r0v, sc, vNum;
                        Reg::RegTensor<half>  h0, h1;
                        Reg::Duplicate(vNum, _num, m1);
                        #pragma nounroll
                        for (uint16_t h = 0; h < _nH; h++) {
                            uint32_t o = static_cast<uint32_t>(h) * 128u;
                            Reg::LoadAlign(x0, _out + o);       Reg::LoadAlign(x1, _out + o + 64u);
                            Reg::Mul(s0, x0, x0, m64);          Reg::Mula(s0, x1, x1, m64);
                            Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                            Reg::Adds(r0v, r0v, 1e-6f, m1);     Reg::Sqrt(r0v, r0v, m1);
                            Reg::Div(r0v, vNum, r0v, m1);       Reg::Duplicate(sc, r0v, m64);
                            Reg::Mul(x0, x0, sc, m64);          Reg::Mul(x1, x1, sc, m64);
                            Reg::StoreAlign(_out + o, x0, m64); Reg::StoreAlign(_out + o + 64u, x1, m64);
                            Reg::Cast<half, float, kGdnF32ToF16>(h0, x0, m64);
                            Reg::Cast<half, float, kGdnF32ToF16>(h1, x1, m64);
                            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(_outH + o,       h0, m64);
                            Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(_outH + o + 64u, h1, m64);
                        }
                    }
                } else {
                    // V channels (ch >= 8): workF is dead after Cast -> direct in-register DIST_PACK_B32 FP16 store!
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                        Reg::RegTensor<float> w0, w1, w2, w3, s0, s1, s2, s3, s4, a0, a1, t0, t1;
                        Reg::RegTensor<half>  h0, h1;
                        uint16_t _S2 = static_cast<uint16_t>(_S & ~1u);
                        #pragma nounroll
                        for (uint16_t i = 0; i < 8; i++) {
                            uint32_t o = static_cast<uint32_t>(i) * 64u;
                            Reg::LoadAlign(w0, _w + o);
                            Reg::LoadAlign(w1, _w + 512u + o);
                            Reg::LoadAlign(w2, _w + 1024u + o);
                            Reg::LoadAlign(w3, _w + 1536u + o);
                            Reg::LoadAlign(s0, _in + o);
                            Reg::LoadAlign(s1, _in + 512u + o);
                            Reg::LoadAlign(s2, _in + 1024u + o);
                            #pragma nounroll
                            for (uint16_t t = 0; t < _S2; t += 2) {
                                uint32_t tu = static_cast<uint32_t>(t);
                                Reg::LoadAlign(s3, _in + (tu + 3u) * 512u + o);
                                Reg::LoadAlign(s4, _in + (tu + 4u) * 512u + o);
                                Reg::Mul(a0, w0, s0, m64);  Reg::Mul(a1, w0, s1, m64);
                                Reg::Mula(a0, w1, s1, m64); Reg::Mula(a1, w1, s2, m64);
                                Reg::Mula(a0, w2, s2, m64); Reg::Mula(a1, w2, s3, m64);
                                Reg::Mula(a0, w3, s3, m64); Reg::Mula(a1, w3, s4, m64);
                                s0 = s2; s1 = s3; s2 = s4;
                                Reg::Maxs(t0, a0, -40.0f, m64); Reg::Maxs(t1, a1, -40.0f, m64);
                                Reg::Mins(t0, t0,  40.0f, m64); Reg::Mins(t1, t1,  40.0f, m64);
                                Reg::Neg(t0, t0, m64);          Reg::Neg(t1, t1, m64);
                                Reg::Exp(t0, t0, m64);          Reg::Exp(t1, t1, m64);
                                Reg::Adds(t0, t0, 1.0f, m64);   Reg::Adds(t1, t1, 1.0f, m64);
                                Reg::Div(a0, a0, t0, m64);      Reg::Div(a1, a1, t1, m64);
                                Reg::Cast<half, float, kGdnF32ToF16>(h0, a0, m64);
                                Reg::Cast<half, float, kGdnF32ToF16>(h1, a1, m64);
                                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(_outH + tu * 512u + o,        h0, m64);
                                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(_outH + (tu + 1u) * 512u + o, h1, m64);
                            }
                            if (_S & 1u) {
                                uint32_t tu = static_cast<uint32_t>(_S2);
                                Reg::LoadAlign(s3, _in + (tu + 3u) * 512u + o);
                                Reg::Mul(a0, w0, s0, m64);
                                Reg::Mula(a0, w1, s1, m64);
                                Reg::Mula(a0, w2, s2, m64);
                                Reg::Mula(a0, w3, s3, m64);
                                Reg::Maxs(t0, a0, -40.0f, m64); Reg::Mins(t0, t0, 40.0f, m64);
                                Reg::Neg(t0, t0, m64);          Reg::Exp(t0, t0, m64);
                                Reg::Adds(t0, t0, 1.0f, m64);   Reg::Div(a0, a0, t0, m64);
                                Reg::Cast<half, float, kGdnF32ToF16>(h0, a0, m64);
                                Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(_outH + tu * 512u + o, h0, m64);
                            }
                        }
                    }
                }
            }
            SetFlag<HardEvent::V_MTE3>(ev); WaitFlag<HardEvent::V_MTE3>(ev);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            // Both destination row pitches are 8192 bytes (256 blocks).
            if (ch < 8u) {
                uint32_t off = (ch < 4u ? 65536u : 81920u) + (ch & 3u) * 512u;
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1F[off].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(workF[pp * 4096u].GetPhyAddr()), 0, S, 64u, 0, 192u);
            }
            uint32_t offH = (ch < 8u ? 196608u : 393216u) + (ch & 7u) * 512u;
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1Half[offH].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ void*>(outH[12288u].GetPhyAddr()), 0, S, 32u, 0, 224u);
#endif
            SetFlag<HardEvent::MTE3_MTE1>(ev);
            SetFlag<HardEvent::MTE3_V>(ev);
        }
#undef LOAD_C16_BATCH
        WaitFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(1);
        WaitFlag<HardEvent::MTE3_V>(0);    WaitFlag<HardEvent::MTE3_V>(1);
        int64_t tp3 = GetSystemCycle();
        xray24[7] += tp3 - t1;
        if (profGdn) bpmu[2] += tp3 - t1;

        //      Overlaps 256 KiB batch-0 S GM->L1 prefetch with KK/QK + WY Coef + aL1H packing!
        uint32_t sBaseH     = (stOff + 24576u) * 2u;
        uint32_t snapBaseH  = SCR_B_GDN_SNAP * 2u + gdnIdx * 524288u;
        uint32_t gdnBank    = static_cast<uint32_t>(cmdHdr.GetValue(23)) & 1u;
        uint32_t rdBaseH    = gdnBank ? snapBaseH : sBaseH;
        uint32_t wrBaseH    = gdnBank ? sBaseH    : snapBaseH;

        uint32_t nLo = (S < 4u) ? S : 4u;
        CopyL1ToUb_Fast(workF[0], bL1F[81920u], static_cast<uint16_t>(nLo * 256u));
        if (S > 4u) {
            CopyL1ToUb_Fast(smF[0], bL1F[81920u + 4u * 2048u], static_cast<uint16_t>((S - 4u) * 256u));
        }
        CopyL1ToUb_Fast(hF[0], bL1F[65536u], static_cast<uint16_t>(nLo * 256u));
        SetFlag<HardEvent::MTE1_V>(0);
        // Launch batch 0 S[8 heads] GM->L1 prefetch NOW (bL1[0..262143] is completely dead!)
        SetFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(0);
        CopyGmToL1_Fast(bL1[0], state_gm + static_cast<uint64_t>(rdBaseH) * 2ULL, 262144u);
        SetFlag<HardEvent::MTE2_MTE1>(0);

        WaitFlag<HardEvent::MTE1_V>(0);
        // Step 3.5: Ultra-clean 2-level uint16_t VF KK[28][16] & QK[36][16] (scalar j, ZERO 3-level VLOOPV2 S60!)
        //   Hidden 100% behind 256 KiB batch-0 S GM->L1 DMA!
        if (S > 1u) {
            uint32_t row = 0u;
            for (uint32_t j = 1u; j < S; ++j) {
                __ubuf__ float* _kj = reinterpret_cast<__ubuf__ float*>(
                    (j < 4u ? workF[j * 2048u] : smF[(j - 4u) * 2048u]).GetPhyAddr());
                uint32_t n0 = (j < 4u) ? j : 4u;
                {
                    __ubuf__ float* _kiB = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
                    __ubuf__ float* _out = reinterpret_cast<__ubuf__ float*>(partialF[row * 128u].GetPhyAddr());
                    uint16_t _nI = static_cast<uint16_t>(n0);
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u, cnt1 = 1u;
                        Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64); Reg::MaskReg m1 = Reg::UpdateMask<float>(cnt1);
                        Reg::RegTensor<float> a0, a1, b0, b1, s0, r0v;
                        #pragma nounroll
                        for (uint16_t i = 0; i < _nI; i++) {
                            uint32_t iu = static_cast<uint32_t>(i);
                            __ubuf__ float* _ki = _kiB + iu * 2048u;
                            __ubuf__ float* _d  = _out + iu * 128u;
                            #pragma nounroll
                            for (uint16_t hk = 0; hk < 16; hk++) {
                                uint32_t o = static_cast<uint32_t>(hk) * 128u;
                                Reg::LoadAlign(a0, _kj + o); Reg::LoadAlign(a1, _kj + o + 64u);
                                Reg::LoadAlign(b0, _ki + o); Reg::LoadAlign(b1, _ki + o + 64u);
                                Reg::Mul(s0, a0, b0, m64);   Reg::Mula(s0, a1, b1, m64);
                                Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                                Reg::StoreAlign(_d + static_cast<uint32_t>(hk) * 8u, r0v, m1);
                            }
                        }
                    }
                }
                if (j > 4u) {
                    __ubuf__ float* _kiB = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
                    __ubuf__ float* _out = reinterpret_cast<__ubuf__ float*>(partialF[(row + 4u) * 128u].GetPhyAddr());
                    uint16_t _nI = static_cast<uint16_t>(j - 4u);
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u, cnt1 = 1u;
                        Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64); Reg::MaskReg m1 = Reg::UpdateMask<float>(cnt1);
                        Reg::RegTensor<float> a0, a1, b0, b1, s0, r0v;
                        #pragma nounroll
                        for (uint16_t i = 0; i < _nI; i++) {
                            uint32_t iu = static_cast<uint32_t>(i);
                            __ubuf__ float* _ki = _kiB + iu * 2048u;
                            __ubuf__ float* _d  = _out + iu * 128u;
                            #pragma nounroll
                            for (uint16_t hk = 0; hk < 16; hk++) {
                                uint32_t o = static_cast<uint32_t>(hk) * 128u;
                                Reg::LoadAlign(a0, _kj + o); Reg::LoadAlign(a1, _kj + o + 64u);
                                Reg::LoadAlign(b0, _ki + o); Reg::LoadAlign(b1, _ki + o + 64u);
                                Reg::Mul(s0, a0, b0, m64);   Reg::Mula(s0, a1, b1, m64);
                                Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                                Reg::StoreAlign(_d + static_cast<uint32_t>(hk) * 8u, r0v, m1);
                            }
                        }
                    }
                }
                row += j;
            }
            PipeBarrier<PIPE_V>();
            uint32_t nKkTot = (S * (S - 1u)) >> 1u;
            uint32_t p1 = (nKkTot > 15u) ? 15u : nKkTot;
            WholeReduceSum(auxF[768u], partialF[0], 1, static_cast<uint8_t>(p1 * 16u), 1, 1, 1);
            if (nKkTot > 15u) {
                WholeReduceSum(auxF[768u + 15u * 16u], partialF[15u * 128u], 1, static_cast<uint8_t>((nKkTot - 15u) * 16u), 1, 1, 1);
            }
            PipeBarrier<PIPE_V>();
        }
        // QK[j,i] for j = 0..min(S,4)-1 (<= 10 pairs) -> auxF[1280..1439]
        {
            uint32_t row = 0u;
            for (uint32_t j = 0u; j < nLo; ++j) {
                __ubuf__ float* _qj  = reinterpret_cast<__ubuf__ float*>(hF[j * 2048u].GetPhyAddr());
                __ubuf__ float* _kiB = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
                __ubuf__ float* _out = reinterpret_cast<__ubuf__ float*>(partialF[row * 128u].GetPhyAddr());
                uint16_t _nI = static_cast<uint16_t>(j + 1u);
                __VEC_SCOPE__ {
                    uint32_t cnt64 = 64u, cnt1 = 1u;
                    Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64); Reg::MaskReg m1 = Reg::UpdateMask<float>(cnt1);
                    Reg::RegTensor<float> a0, a1, b0, b1, s0, r0v;
                    #pragma nounroll
                    for (uint16_t i = 0; i < _nI; i++) {
                        uint32_t iu = static_cast<uint32_t>(i);
                        __ubuf__ float* _ki = _kiB + iu * 2048u;
                        __ubuf__ float* _d  = _out + iu * 128u;
                        #pragma nounroll
                        for (uint16_t hk = 0; hk < 16; hk++) {
                            uint32_t o = static_cast<uint32_t>(hk) * 128u;
                            Reg::LoadAlign(a0, _qj + o); Reg::LoadAlign(a1, _qj + o + 64u);
                            Reg::LoadAlign(b0, _ki + o); Reg::LoadAlign(b1, _ki + o + 64u);
                            Reg::Mul(s0, a0, b0, m64);   Reg::Mula(s0, a1, b1, m64);
                            Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                            Reg::StoreAlign(_d + static_cast<uint32_t>(hk) * 8u, r0v, m1);
                        }
                    }
                }
                row += j + 1u;
            }
            PipeBarrier<PIPE_V>();
            uint32_t nKqLo = (nLo * (nLo + 1u)) >> 1u;
            WholeReduceSum(auxF[1280u], partialF[0], 1, static_cast<uint8_t>(nKqLo * 16u), 1, 1, 1);
            PipeBarrier<PIPE_V>();
        }
        // QK[j,i] for j = 4..S-1 (<= 26 pairs) -> auxF[1440..1855]
        if (S > 4u) {
            SetFlag<HardEvent::V_MTE1>(0); WaitFlag<HardEvent::V_MTE1>(0);
            CopyL1ToUb_Fast(hF[0], bL1F[65536u + 4u * 2048u], static_cast<uint16_t>((S - 4u) * 256u));
            SetFlag<HardEvent::MTE1_V>(0); WaitFlag<HardEvent::MTE1_V>(0);
            uint32_t row = 0u;
            for (uint32_t j = 4u; j < S; ++j) {
                __ubuf__ float* _qj = reinterpret_cast<__ubuf__ float*>(hF[(j - 4u) * 2048u].GetPhyAddr());
                {
                    __ubuf__ float* _kiB = reinterpret_cast<__ubuf__ float*>(workF[0].GetPhyAddr());
                    __ubuf__ float* _out = reinterpret_cast<__ubuf__ float*>(partialF[row * 128u].GetPhyAddr());
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u, cnt1 = 1u;
                        Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64); Reg::MaskReg m1 = Reg::UpdateMask<float>(cnt1);
                        Reg::RegTensor<float> a0, a1, b0, b1, s0, r0v;
                        #pragma nounroll
                        for (uint16_t i = 0; i < 4; i++) {
                            uint32_t iu = static_cast<uint32_t>(i);
                            __ubuf__ float* _ki = _kiB + iu * 2048u;
                            __ubuf__ float* _d  = _out + iu * 128u;
                            #pragma nounroll
                            for (uint16_t hk = 0; hk < 16; hk++) {
                                uint32_t o = static_cast<uint32_t>(hk) * 128u;
                                Reg::LoadAlign(a0, _qj + o); Reg::LoadAlign(a1, _qj + o + 64u);
                                Reg::LoadAlign(b0, _ki + o); Reg::LoadAlign(b1, _ki + o + 64u);
                                Reg::Mul(s0, a0, b0, m64);   Reg::Mula(s0, a1, b1, m64);
                                Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                                Reg::StoreAlign(_d + static_cast<uint32_t>(hk) * 8u, r0v, m1);
                            }
                        }
                    }
                }
                {
                    __ubuf__ float* _kiB = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
                    __ubuf__ float* _out = reinterpret_cast<__ubuf__ float*>(partialF[(row + 4u) * 128u].GetPhyAddr());
                    uint16_t _nI = static_cast<uint16_t>(j - 3u);
                    __VEC_SCOPE__ {
                        uint32_t cnt64 = 64u, cnt1 = 1u;
                        Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64); Reg::MaskReg m1 = Reg::UpdateMask<float>(cnt1);
                        Reg::RegTensor<float> a0, a1, b0, b1, s0, r0v;
                        #pragma nounroll
                        for (uint16_t i = 0; i < _nI; i++) {
                            uint32_t iu = static_cast<uint32_t>(i);
                            __ubuf__ float* _ki = _kiB + iu * 2048u;
                            __ubuf__ float* _d  = _out + iu * 128u;
                            #pragma nounroll
                            for (uint16_t hk = 0; hk < 16; hk++) {
                                uint32_t o = static_cast<uint32_t>(hk) * 128u;
                                Reg::LoadAlign(a0, _qj + o); Reg::LoadAlign(a1, _qj + o + 64u);
                                Reg::LoadAlign(b0, _ki + o); Reg::LoadAlign(b1, _ki + o + 64u);
                                Reg::Mul(s0, a0, b0, m64);   Reg::Mula(s0, a1, b1, m64);
                                Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                                Reg::StoreAlign(_d + static_cast<uint32_t>(hk) * 8u, r0v, m1);
                            }
                        }
                    }
                }
                row += j + 1u;
            }
            PipeBarrier<PIPE_V>();
            uint32_t nKqHi = ((S * (S + 1u)) >> 1u) - 10u;
            uint32_t p1 = (nKqHi > 15u) ? 15u : nKqHi;
            WholeReduceSum(auxF[1280u + 10u * 16u], partialF[0], 1, static_cast<uint8_t>(p1 * 16u), 1, 1, 1);
            if (nKqHi > 15u) {
                WholeReduceSum(auxF[1280u + 25u * 16u], partialF[15u * 128u], 1, static_cast<uint8_t>((nKqHi - 15u) * 16u), 1, 1, 1);
            }
            PipeBarrier<PIPE_V>();
        }
        int64_t tp35 = profGdn ? GetSystemCycle() : 0;
        if (profGdn) bpmu[3] += tp35 - tp3;

        // Vector WY coefficient table: 32 heads x 88 rows.
        {
            __ubuf__ float* _ax  = reinterpret_cast<__ubuf__ float*>(auxF[0].GetPhyAddr());
            __ubuf__ float* _dst = reinterpret_cast<__ubuf__ float*>(smF[0].GetPhyAddr());
            uint16_t _S = static_cast<uint16_t>(S);
            __VEC_SCOPE__ {
                uint32_t cnt32 = 32u, cnt16 = 16u;
                Reg::MaskReg m32 = Reg::UpdateMask<float>(cnt32);
                Reg::MaskReg m16 = Reg::UpdateMask<float>(cnt16);
                Reg::RegTensor<float> prod, v, drLo, drHi, dLo, dHi, k16, outLo, outHi;
                Reg::Duplicate(prod, 1.0f, m32);
                #pragma nounroll
                for (uint16_t t = 0; t < _S; t++) {
                    uint32_t tu = static_cast<uint32_t>(t);
                    Reg::LoadAlign(v, _ax + 2048u + tu * 32u);
                    Reg::Mul(prod, prod, v, m32);
                    Reg::StoreAlign(_dst + tu * 32u, prod, m32);
                    Reg::LoadAlign(v, _ax + 256u + tu * 32u);
                    Reg::StoreAlign(_dst + 256u + tu * 32u, v, m32);
                }
                #pragma nounroll
                for (uint16_t i = 0; i < _S; i++) {
                    uint32_t iu = static_cast<uint32_t>(i);
                    Reg::Duplicate(drLo, 1.0f, m16);
                    Reg::Duplicate(drHi, 1.0f, m16);
                    uint32_t kqSelf = ((iu * (iu + 1u)) >> 1u) + iu;
                    Reg::LoadAlign(k16, _ax + 1280u + kqSelf * 16u);
                    Reg::StoreAlign(_dst + 1664u + kqSelf * 32u,        k16, m16);
                    Reg::StoreAlign(_dst + 1664u + kqSelf * 32u + 16u,  k16, m16);
                    uint16_t rem = _S - i - 1u;
                    #pragma nounroll
                    for (uint16_t dt = 0; dt < rem; dt++) {
                        uint32_t t = static_cast<uint32_t>(i + 1u + dt);
                        Reg::LoadAlign(dLo, _ax + 2048u + t * 32u);
                        Reg::LoadAlign(dHi, _ax + 2048u + t * 32u + 16u);
                        Reg::Mul(drLo, drLo, dLo, m16);
                        Reg::Mul(drHi, drHi, dHi, m16);
                        uint32_t kkIdx = ((t * (t - 1u)) >> 1u) + iu;
                        Reg::LoadAlign(k16, _ax + 768u + kkIdx * 16u);
                        Reg::Mul(outLo, drLo, k16, m16); Reg::Mul(outHi, drHi, k16, m16);
                        Reg::StoreAlign(_dst + 768u + kkIdx * 32u,       outLo, m16);
                        Reg::StoreAlign(_dst + 768u + kkIdx * 32u + 16u, outHi, m16);
                        uint32_t kqIdx = ((t * (t + 1u)) >> 1u) + iu;
                        Reg::LoadAlign(k16, _ax + 1280u + kqIdx * 16u);
                        Reg::Mul(outLo, drLo, k16, m16); Reg::Mul(outHi, drHi, k16, m16);
                        Reg::StoreAlign(_dst + 1664u + kqIdx * 32u,       outLo, m16);
                        Reg::StoreAlign(_dst + 1664u + kqIdx * 32u + 16u, outHi, m16);
                    }
                    Reg::StoreAlign(_dst + 512u + iu * 32u,       drLo, m16);
                    Reg::StoreAlign(_dst + 512u + iu * 32u + 16u, drHi, m16);
                }
            }
        }
        PipeBarrier<PIPE_V>();
        Adds(auxF[0], smF[0], 0.0f, 2816);
        PipeBarrier<PIPE_V>();

        LocalTensor<half> workH = workUb.Get<half>();
        LocalTensor<half> aL1H  = aBufL1.Get<half>();
        LocalTensor<half> aL0H  = aBufL0.Get<half>();
        LocalTensor<half> bL0H  = bBufL0.Get<half>();
        LocalTensor<half> cL0H  = cBufL0.Get<half>();
        CopyRepeatParams cpRow0P{1, 1, 16, 1};
        LoadData2DParams lpA8{};  lpA8.startIndex  = 0; lpA8.repeatTimes  = 8; lpA8.srcStride  = 1; lpA8.dstGap  = 0; lpA8.ifTranspose  = false;
        LoadData3DParamsV2Pro lpK;
        InitGdnKeys(lpK);
        MmadParams mmP1{}; mmP1.m = 16;  mmP1.n = 128; mmP1.k = 128; mmP1.cmatrixInitVal = true;
        MmadParams mmP2{}; mmP2.m = 128; mmP2.n = 128; mmP2.k = 16;  mmP2.cmatrixInitVal = true;
        FixpipeParamsV220 fpP1{};
        fpP1.mSize = static_cast<uint16_t>(2u * S); fpP1.nSize = 128; fpP1.srcStride = 16; fpP1.dstStride = 128;
        fpP1.ndNum = 1; fpP1.quantPre = QuantMode_t::NoQuant;
        FixpipeParamsV220 fpP2{};
        fpP2.mSize = 128; fpP2.nSize = 128; fpP2.srcStride = 128; fpP2.dstStride = 2048;
        fpP2.ndNum = 0; fpP2.quantPre = QuantMode_t::NoQuant;

        // Each of 64 consecutive 32-byte blocks (8 heads x 8 K fractals)
        // lands one 16-row tile apart. MTE1 packs K,Q straight into the
        // replay image while MTE3 exports the previous half. S=8 fills it.
        for (uint32_t halfG = 0; halfG < 2u; ++halfG) {
            LocalTensor<half>& packH = (halfG == 0u) ? smH : workH;
            const uint8_t mEv = static_cast<uint8_t>(2u + halfG);
            if (S < 8u) Duplicate(packH[0], static_cast<half>(0.0f), 16384);
            SetFlag<HardEvent::V_MTE1>(mEv); WaitFlag<HardEvent::V_MTE1>(mEv);
            for (uint32_t t = 0; t < S; ++t) {
                uint32_t src = 196608u + t * 4096u + halfG * 1024u;
                copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(packH[t * 32u].GetPhyAddr()),
                                  reinterpret_cast<__cbuf__ void*>(bL1Half[src + 2048u].GetPhyAddr()),
                                  0, 64u, 1u, 0u, 15u);
                copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(packH[t * 32u + 16u].GetPhyAddr()),
                                  reinterpret_cast<__cbuf__ void*>(bL1Half[src].GetPhyAddr()),
                                  0, 64u, 1u, 0u, 15u);
            }
            SetFlag<HardEvent::MTE1_MTE3>(mEv); WaitFlag<HardEvent::MTE1_MTE3>(mEv);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(aL1H[halfG * 16384u].GetPhyAddr()),
                              reinterpret_cast<__ubuf__ void*>(packH[0].GetPhyAddr()), 0, 1, 1024u, 0, 0);
#endif
            if (S > 1u) {
                DataCopy(gStH[lrBaseF * 2u + halfG * 16384u], packH[0], 16384u);
            }
            SetFlag<HardEvent::MTE3_V>(mEv);
            SetFlag<HardEvent::MTE3_MTE1>(mEv);
        }
        // Last MTE1 read of qk_f16 is issued. Refill batch 1 without
        // waiting for the replay stores (MTE3) to drain.
        SetFlag<HardEvent::MTE1_MTE2>(1); WaitFlag<HardEvent::MTE1_MTE2>(1);
        CopyGmToL1_Fast(bL1[262144u], state_gm + static_cast<uint64_t>(rdBaseH + 8u * 16384u) * 2ULL, 262144u);
        SetFlag<HardEvent::MTE2_MTE1>(1);
        WaitFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(3);
        WaitFlag<HardEvent::MTE3_V>(2);    WaitFlag<HardEvent::MTE3_V>(3);
        int64_t tp4a = GetSystemCycle();
        xray24[8] += tp4a - tp3;
        if (profGdn) bpmu[4] += tp4a - tp35;

        LocalTensor<half> sqAllH = hUb.Get<half>();
        LocalTensor<half> kmOut  = workH[0];
        LocalTensor<half> vHead  = workH[2048];
        LocalTensor<half> dHMat  = workH[4096];
        LocalTensor<half> a2Ub   = workH[6144];
        uint64_t trSrcList[16], trDstList[16];
        for (uint32_t r = 0; r < 16u; ++r) {
            trSrcList[r] = static_cast<uint64_t>(dHMat[r * 16u].GetPhyAddr());
            trDstList[r] = static_cast<uint64_t>(a2Ub[r * 16u].GetPhyAddr());
        }
        TransDataTo5HDParams trP{false, false, 8u, 16u, 16u};

        constexpr uint32_t L1H_SQ47 = 262144u;
        constexpr uint32_t L1H_DS0  = 278528u;
        constexpr uint32_t L1H_DS1  = 294912u;
        constexpr uint32_t L1H_A2_0 = 311296u;
        constexpr uint32_t L1H_A2_1 = 313344u;
        constexpr uint32_t L1H_VH   = 393216u;

        SetFlag<HardEvent::MTE3_MTE1>(0); SetFlag<HardEvent::MTE3_MTE1>(1);
        SetFlag<HardEvent::MTE1_MTE3>(2); SetFlag<HardEvent::MTE1_MTE3>(3);
        SetFlag<HardEvent::V_MTE1>(0);    SetFlag<HardEvent::V_MTE1>(1);
        SetFlag<HardEvent::V_MTE1>(2);    SetFlag<HardEvent::V_MTE1>(3);
        SetFlag<HardEvent::MTE1_FIX>(2);  SetFlag<HardEvent::MTE1_FIX>(3);
        if (defer) { SetFlag<HardEvent::MTE3_V>(2); SetFlag<HardEvent::MTE3_V>(3); }

#define DRAIN_S_NEW(PHV, PL1OFF) do { \
    uint32_t _phv = (PHV); uint32_t _pl1 = (PL1OFF); \
    uint32_t _p2p = _phv & 1u; uint8_t _evDs = static_cast<uint8_t>(2u + _p2p); \
    uint32_t _dsOff = _p2p ? L1H_DS1 : L1H_DS0; \
    WaitFlag<HardEvent::V_MTE1>(0);    WaitFlag<HardEvent::MTE3_MTE1>(0); \
    CopyL1ToUb_Fast(smH[0], bL1Half[_pl1], 512u); \
    SetFlag<HardEvent::MTE1_V>(0); \
    WaitFlag<HardEvent::V_MTE1>(1);    WaitFlag<HardEvent::MTE3_MTE1>(1); \
    CopyL1ToUb_Fast(smH[8192], bL1Half[_pl1 + 8192u], 512u); \
    SetFlag<HardEvent::MTE1_V>(1); \
    if ((_phv & 7u) == 7u) { \
        uint32_t _pb = _phv >> 3u; uint32_t _pbp = _pb & 1u; \
        SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(_pbp)); \
        if (_pb + 2u < 4u) { \
            WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(_pbp)); \
            CopyGmToL1_Fast(bL1[_pbp * 262144u], \
                            state_gm + static_cast<uint64_t>(rdBaseH + (_pb + 2u) * 8u * 16384u) * 2ULL, 262144u); \
            SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(_pbp)); \
        } \
    } \
    half _cDecFinH = static_cast<half>(auxF.GetValue((S - 1u) * 32u + _phv)); \
    WaitFlag<HardEvent::MTE1_V>(0); Muls(smH[0],    smH[0],    _cDecFinH, 8192); \
    WaitFlag<HardEvent::MTE1_V>(1); Muls(smH[8192], smH[8192], _cDecFinH, 8192); \
    WaitFlag<HardEvent::FIX_MTE1>(_evDs); \
    WaitFlag<HardEvent::V_MTE1>(3); \
    CopyL1ToUb_Fast(workH[8192], bL1Half[_dsOff], 512u); \
    SetFlag<HardEvent::MTE1_V>(4); \
    WaitFlag<HardEvent::MTE1_V>(4); PipeBarrier<PIPE_V>(); \
    Add(smH[0], smH[0], workH[8192], 8192); \
    SetFlag<HardEvent::V_MTE1>(0); SetFlag<HardEvent::V_MTE1>(3); \
    SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0); \
    DataCopy(gStH[wrBaseH + _phv * 16384u], smH[0], 8192u); \
    SetFlag<HardEvent::MTE3_MTE1>(0); \
    WaitFlag<HardEvent::V_MTE1>(3); \
    CopyL1ToUb_Fast(workH[8192], bL1Half[_dsOff + 8192u], 512u); \
    SetFlag<HardEvent::MTE1_V>(5); \
    SetFlag<HardEvent::MTE1_FIX>(_evDs); \
    WaitFlag<HardEvent::MTE1_V>(5); PipeBarrier<PIPE_V>(); \
    Add(smH[8192], smH[8192], workH[8192], 8192); \
    SetFlag<HardEvent::V_MTE1>(1); SetFlag<HardEvent::V_MTE1>(3); \
    SetFlag<HardEvent::V_MTE3>(1); WaitFlag<HardEvent::V_MTE3>(1); \
    DataCopy(gStH[wrBaseH + _phv * 16384u + 8192u], smH[8192], 8192u); \
    SetFlag<HardEvent::MTE3_MTE1>(1); \
} while (0)

        // Prime Cube Pass 1(hv=0) -> outL1[0].
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        LoadData(aL0H[0], aL1H[0], lpA8);
        LoadL1ToL0B_32K(bL0[0], bL1[0]);
        SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
        Mmad(cL0H, aL0H[0], bL0H[0], mmP1);
        SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
        Fixpipe<half, half, CFG_ROW_MAJOR>(outL1[0], cL0H, fpP1);
        SetFlag<HardEvent::FIX_M>(0);
        SetFlag<HardEvent::FIX_MTE1>(0);

        uint32_t prevL1HeadOff = 0u;
        for (uint32_t batch = 0; batch < 4u; ++batch) {
            uint32_t bp = batch & 1u, bn = bp ^ 1u;
            for (uint32_t loc = 0; loc < 8u; ++loc) {
                uint32_t hv = batch * 8u + loc;
                uint32_t hk = hv & 15u;
                uint32_t p1p = hv & 1u, p1n = p1p ^ 1u;
                uint32_t l1HeadOff = bp * 131072u + loc * 16384u;

                // 1) Bring Pass 1(hv) kmOut + vHead[0..S-1] -> workH[0..3071] (ZERO wait on dS!)
                WaitFlag<HardEvent::FIX_MTE1>(static_cast<uint8_t>(p1p));
                WaitFlag<HardEvent::V_MTE1>(2);
                CopyL1ToUb_Fast(kmOut[0], outL1[p1p * 2048u], static_cast<uint16_t>(S * 16u));
                copy_cbuf_to_ubuf(reinterpret_cast<__ubuf__ void*>(vHead[0].GetPhyAddr()),
                                  reinterpret_cast<__cbuf__ void*>(bL1Half[L1H_VH + hv * 128u].GetPhyAddr()),
                                  0, S, 8u, 248u, 0);
                SetFlag<HardEvent::MTE1_V>(2);

                // 2) Launch Pass 1(hv+1) -> outL1[p1n*2048] BEFORE WY(hv)!
                //    When defer==true, overlap Cube Mmad(hv+1) 100% behind Cast + WyBlock(hv)!
                bool hasNextP1 = false;
                if (loc + 1u < 8u) {
                    hasNextP1 = true;
                    uint32_t nhk = (hv + 1u) & 15u;
                    LoadData(aL0H[0], aL1H[nhk * 2048u], lpA8);
                    LoadL1ToL0B_32K(bL0[0], bL1[bp * 262144u + (loc + 1u) * 32768u]);
                    SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
                    WaitFlag<HardEvent::FIX_M>(0);
                    Mmad(cL0H, aL0H[0], bL0H[0], mmP1);
                    SetFlag<HardEvent::M_FIX>(0);
                    if (!defer) {
                        WaitFlag<HardEvent::M_FIX>(0);
                        Fixpipe<half, half, CFG_ROW_MAJOR>(outL1[p1n * 2048u], cL0H, fpP1);
                        SetFlag<HardEvent::FIX_M>(0);
                        SetFlag<HardEvent::FIX_MTE1>(static_cast<uint8_t>(p1n));
                    }
                } else if (batch + 1u < 4u) {
                    hasNextP1 = true;
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(bn));
                    uint32_t nhk0 = ((batch + 1u) * 8u) & 15u;
                    LoadData(aL0H[0], aL1H[nhk0 * 2048u], lpA8);
                    LoadL1ToL0B_32K(bL0[0], bL1[bn * 262144u]);
                    SetFlag<HardEvent::MTE1_M>(0); WaitFlag<HardEvent::MTE1_M>(0);
                    WaitFlag<HardEvent::FIX_M>(0);
                    Mmad(cL0H, aL0H[0], bL0H[0], mmP1);
                    SetFlag<HardEvent::M_FIX>(0);
                    if (!defer) {
                        WaitFlag<HardEvent::M_FIX>(0);
                        Fixpipe<half, half, CFG_ROW_MAJOR>(outL1[p1n * 2048u], cL0H, fpP1);
                        SetFlag<HardEvent::FIX_M>(0);
                        SetFlag<HardEvent::FIX_MTE1>(static_cast<uint8_t>(p1n));
                    }
                }

                // 3) FP32 WY: one VF per head, including short tails (overlapped with Mmad(hv+1) when defer==true!).
                WaitFlag<HardEvent::MTE1_V>(2);
                if (defer) {
                    const uint32_t p2c = hv & 1u;
                    const uint8_t  mEv = static_cast<uint8_t>(2u + p2c);
                    const uint32_t smB = p2c * 4096u;
                    WaitFlag<HardEvent::MTE3_V>(mEv);
                    WyBlockDefer(hv, S, smB);
                    if (hasNextP1) {
                        WaitFlag<HardEvent::M_FIX>(0);
                        Fixpipe<half, half, CFG_ROW_MAJOR>(outL1[p1n * 2048u], cL0H, fpP1);
                        SetFlag<HardEvent::FIX_M>(0);
                        SetFlag<HardEvent::FIX_MTE1>(static_cast<uint8_t>(p1n));
                    }
                    SetFlag<HardEvent::V_MTE1>(2); // ALL workF reads finished -> workH[0..3071] safe for hv+1 kmOut/vHead!
                    SetFlag<HardEvent::V_MTE3>(mEv); WaitFlag<HardEvent::V_MTE3>(mEv);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                    if (S > 4u) {
                        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1Half[L1H_SQ47 + hv * 128u].GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ void*>(smH[smB + 2048u].GetPhyAddr()),
                                          0, S - 4u, 8u, 0, 248u);
                    }
#endif
                    DataCopy(gStH[fullBaseF * 2u + hv * 1024u],           smH[smB + 0u],    static_cast<uint16_t>(S * 128u));
                    DataCopy(gStH[(lrBaseF + 16384u) * 2u + hv * 1024u],  smH[smB + 1024u], static_cast<uint16_t>(S * 128u));
                    SetFlag<HardEvent::MTE3_V>(mEv);
                    if (loc == 7u) {
                        uint8_t ev = static_cast<uint8_t>(bp);
                        SetFlag<HardEvent::MTE1_MTE2>(ev);
                        if (batch < 2u) {
                            WaitFlag<HardEvent::MTE1_MTE2>(ev);
                            CopyGmToL1_Fast(bL1[bp * 262144u], state_gm + static_cast<uint64_t>(rdBaseH + (batch + 2u) * 131072u) * 2ULL, 262144u);
                            SetFlag<HardEvent::MTE2_MTE1>(ev);
                        }
                    }
                    continue;
                }
                Cast(partialF[0],    kmOut[0], RoundMode::CAST_NONE, static_cast<int32_t>(S * 256u));
                Cast(partialF[2048], vHead[0], RoundMode::CAST_NONE, static_cast<int32_t>(S * 128u));
                PipeBarrier<PIPE_V>();
                WyBlock(hv, S);

                if (S > 1u) {
                    Cast(partialH[1024], workF[1024], RoundMode::CAST_NONE, static_cast<int32_t>(S * 128u));
                    PipeBarrier<PIPE_V>();
                }
                // Cast sq[0..S-1] + Cast dH_scaled -> partialH[0] + TransDataTo5HD -> a2Ub!
                uint32_t nSqLo = (S < 4u) ? S : 4u;
                for (uint32_t t = 0; t < nSqLo; ++t) {
                    Cast(sqAllH[t * 4096u + hv * 128u], workF[t * 128u], RoundMode::CAST_NONE, 128);
                }
                if (S > 4u) {
                    Cast(workH[2048u], workF[512u], RoundMode::CAST_NONE, static_cast<int32_t>((S - 4u) * 128u));
                }
                Cast(partialH[0], partialF[3072], RoundMode::CAST_NONE, static_cast<int32_t>(S * 128u));
                Duplicate(dHMat, static_cast<half>(0.0f), 2048);
                PipeBarrier<PIPE_V>();
                for (uint32_t t = 0; t < S; ++t) {
                    Copy(dHMat[t * 32u], partialH[t * 128u], 16, 8, cpRow0P);
                }
                PipeBarrier<PIPE_V>();
                TransDataTo5HD<half>(trDstList, trSrcList, trP);
                uint32_t p2c = hv & 1u;
                uint8_t evDsCur = static_cast<uint8_t>(2u + p2c);
                uint32_t dsCurOff = p2c ? L1H_DS1 : L1H_DS0;
                uint32_t a2CurOff = p2c ? L1H_A2_1 : L1H_A2_0;
                SetFlag<HardEvent::V_MTE3>(2); WaitFlag<HardEvent::V_MTE3>(2);
                WaitFlag<HardEvent::MTE1_MTE3>(evDsCur);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                if (S > 4u) {
                    copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1Half[L1H_SQ47 + hv * 128u].GetPhyAddr()),
                                      reinterpret_cast<__ubuf__ void*>(workH[2048u].GetPhyAddr()),
                                      0, S - 4u, 8u, 0, 248u);
                }
                copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(bL1Half[a2CurOff].GetPhyAddr()),
                                  reinterpret_cast<__ubuf__ void*>(a2Ub[0].GetPhyAddr()),
                                  0, 1, 128u, 0, 0);
#endif
                if (S > 1u) {
                    DataCopy(gStH[(lrBaseF + 16384u) * 2u + hv * 1024u], partialH[1024], static_cast<uint16_t>(S * 128u));
                }
                SetFlag<HardEvent::MTE3_MTE1>(2); WaitFlag<HardEvent::MTE3_MTE1>(2);
                SetFlag<HardEvent::MTE3_V>(2);    WaitFlag<HardEvent::MTE3_V>(2);
                SetFlag<HardEvent::V_MTE1>(2); // workH[0..8191] free for hv+1 kmOut/vHead!
                // 4) Launch Pass 2(hv) into ping-pong aL0H/bL0H/L1H_A2/L1H_DS[p2c] (ZERO race!)
                WaitFlag<HardEvent::MTE1_FIX>(evDsCur);
                LoadData(aL0H[2048u + p2c * 2048u], bL1Half[a2CurOff], lpA8);
                SetFlag<HardEvent::MTE1_MTE3>(evDsCur);
                LoadData(bL0H[16384u + p2c * 2048u], aL1H[hk * 2048u], lpK);
                SetFlag<HardEvent::MTE1_M>(1); WaitFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(0);
                Mmad(cL0H, aL0H[2048u + p2c * 2048u], bL0H[16384u + p2c * 2048u], mmP2);
                SetFlag<HardEvent::M_FIX>(0); WaitFlag<HardEvent::M_FIX>(0);
                Fixpipe<half, half, CFG_NZ>(bL1Half[dsCurOff], cL0H, fpP2);
                SetFlag<HardEvent::FIX_M>(0);
                SetFlag<HardEvent::FIX_MTE1>(evDsCur);

                // 5) 1-Head Pipelined Drain of hv-1 IN PARALLEL while Cube+Fixpipe runs Pass 2(hv)!
                if (hv > 0u) {
                    DRAIN_S_NEW(hv - 1u, prevL1HeadOff);
                }
                prevL1HeadOff = l1HeadOff;
            }
        }
        if (!defer) { DRAIN_S_NEW(31u, prevL1HeadOff); }
        else { WaitFlag<HardEvent::MTE3_V>(2); WaitFlag<HardEvent::MTE3_V>(3); }
#undef DRAIN_S_NEW
        WaitFlag<HardEvent::FIX_M>(0);
        WaitFlag<HardEvent::V_MTE1>(0);    WaitFlag<HardEvent::V_MTE1>(1);
        WaitFlag<HardEvent::V_MTE1>(2);    WaitFlag<HardEvent::V_MTE1>(3);
        WaitFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(1);
        WaitFlag<HardEvent::MTE1_MTE3>(2); WaitFlag<HardEvent::MTE1_MTE3>(3);
        WaitFlag<HardEvent::MTE1_MTE2>(0); WaitFlag<HardEvent::MTE1_MTE2>(1);
        WaitFlag<HardEvent::MTE1_FIX>(2);  WaitFlag<HardEvent::MTE1_FIX>(3);
        PipeBarrier<PIPE_V>();
        int64_t tp4b = GetSystemCycle();
        xray24[9] += tp4b - tp4a;
        if (profGdn) bpmu[5] += tp4b - tp4a;

        // 5) Norm2 + SiLU(z). Rows 0..3 are resident in hUb. Prefetch
        // later rows into the two free 8 KiB slots of partialUb.
        SetFlag<HardEvent::V_MTE1>(0);   SetFlag<HardEvent::V_MTE1>(1);
        SetFlag<HardEvent::V_MTE2>(0);   SetFlag<HardEvent::V_MTE2>(1);
        SetFlag<HardEvent::MTE3_V>(0);   SetFlag<HardEvent::MTE3_V>(1);
        WaitFlag<HardEvent::V_MTE2>(0);
        DataCopy(smF[0], gSt[SCR_B_QKVZ + 8192u], 4096u);
        SetFlag<HardEvent::MTE2_V>(0);
        for (uint32_t t = 0; t < S; ++t) {
            uint32_t pp = t & 1u, np = pp ^ 1u;
            if (t + 1u < S) {
                WaitFlag<HardEvent::V_MTE2>(static_cast<uint8_t>(np));
                DataCopy(smF[np * 4096u], gSt[SCR_B_QKVZ + (t + 1u) * 12288u + 8192u], 4096u);
                SetFlag<HardEvent::MTE2_V>(static_cast<uint8_t>(np));
            }
            if (t >= 3u && t + 1u < S) {
                WaitFlag<HardEvent::V_MTE1>(static_cast<uint8_t>(np));
                CopyL1ToUb_Fast(partialH[np * 4096u], bL1Half[L1H_SQ47 + (t - 3u) * 4096u], 256u);
                SetFlag<HardEvent::MTE1_V>(static_cast<uint8_t>(np));
            }
            WaitFlag<HardEvent::MTE3_V>(static_cast<uint8_t>(pp));
            if (t >= 4u) WaitFlag<HardEvent::MTE1_V>(static_cast<uint8_t>(pp));
            WaitFlag<HardEvent::MTE2_V>(static_cast<uint8_t>(pp));
            __ubuf__ half* _sq = reinterpret_cast<__ubuf__ half*>(
                (t < 4u ? sqAllH[t * 4096u] : partialH[pp * 4096u]).GetPhyAddr());
            __ubuf__ float* _wf = reinterpret_cast<__ubuf__ float*>(workF[pp * 4096u].GetPhyAddr());
            __ubuf__ float* _zf = reinterpret_cast<__ubuf__ float*>(smF[pp * 4096u].GetPhyAddr());
            __ubuf__ float* _nw = reinterpret_cast<__ubuf__ float*>(auxF[2944].GetPhyAddr());
            __VEC_SCOPE__ {
                uint32_t cnt64 = 64u, cnt1 = 1u;
                Reg::MaskReg m64 = Reg::UpdateMask<float>(cnt64);
                Reg::MaskReg m1  = Reg::UpdateMask<float>(cnt1);
                uint32_t lanes = 128u;
                Reg::MaskReg mh = Reg::UpdateMask<half>(lanes);
                Reg::RegTensor<half> hx;
                Reg::RegTensor<float> nw0, nw1, x0, x1, z0, z1, s0, r0v, sc, vOne;
                Reg::Duplicate(vOne, 1.0f, m1);
                Reg::LoadAlign(nw0, _nw); Reg::LoadAlign(nw1, _nw + 64u);
                #pragma nounroll
                for (uint16_t hv = 0; hv < 32; hv++) {
                    uint32_t o = static_cast<uint32_t>(hv) * 128u;
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hx, _sq + o);
                    Reg::Cast<float, half, kF16ToF32Even>(x0, hx, mh);
                    Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(hx, _sq + o + 64u);
                    Reg::Cast<float, half, kF16ToF32Even>(x1, hx, mh);
                    Reg::Mul(s0, x0, x0, m64);      Reg::Mula(s0, x1, x1, m64);
                    Reg::Reduce<Reg::ReduceType::SUM>(r0v, s0, m64);
                    Reg::Muls(r0v, r0v, 0.0078125f, m1);
                    Reg::Adds(r0v, r0v, 1e-6f, m1); Reg::Sqrt(r0v, r0v, m1);
                    Reg::Div(r0v, vOne, r0v, m1);   Reg::Duplicate(sc, r0v, m64);
                    Reg::Mul(x0, x0, sc, m64);      Reg::Mul(x1, x1, sc, m64);
                    Reg::Mul(x0, x0, nw0, m64);     Reg::Mul(x1, x1, nw1, m64);
                    Reg::LoadAlign(z0, _zf + o);    Reg::LoadAlign(z1, _zf + o + 64u);
                    Reg::Maxs(z0, z0, -40.0f, m64); Reg::Mins(z0, z0, 40.0f, m64);
                    Reg::Neg(z0, z0, m64);          Reg::Exp(z0, z0, m64);
                    Reg::Adds(z0, z0, 1.0f, m64);   Reg::Div(x0, x0, z0, m64);
                    Reg::Maxs(z1, z1, -40.0f, m64); Reg::Mins(z1, z1, 40.0f, m64);
                    Reg::Neg(z1, z1, m64);          Reg::Exp(z1, z1, m64);
                    Reg::Adds(z1, z1, 1.0f, m64);   Reg::Div(x1, x1, z1, m64);
                    Reg::StoreAlign(_wf + o, x0, m64); Reg::StoreAlign(_wf + o + 64u, x1, m64);
                }
            }
            if (t >= 4u) SetFlag<HardEvent::V_MTE1>(static_cast<uint8_t>(pp));
            SetFlag<HardEvent::V_MTE2>(static_cast<uint8_t>(pp));
            SetFlag<HardEvent::V_MTE3>(static_cast<uint8_t>(pp)); WaitFlag<HardEvent::V_MTE3>(static_cast<uint8_t>(pp));
            DataCopy(gSt[SCR_B_QKVZ + t * 12288u], workF[pp * 4096u], 4096u);
            SetFlag<HardEvent::MTE3_V>(static_cast<uint8_t>(pp));
        }
        WaitFlag<HardEvent::V_MTE1>(0);  WaitFlag<HardEvent::V_MTE1>(1);
        WaitFlag<HardEvent::V_MTE2>(0);  WaitFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::MTE3_V>(0);  WaitFlag<HardEvent::MTE3_V>(1);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
        {
            int64_t tp5 = GetSystemCycle();
            xray24[10] += tp5 - tp4b;
            if (profGdn) bpmu[6] += tp5 - tp4b;
            int64_t _dg = tp5 - t1; pmu[3] += _dg; bpmu[0] += _dg;
        }

        int64_t t2 = GetSystemCycle();
        if (bFmt == 9u) {
            GemvFlexW4_B128_Batch(tb, bOff, 8u, 8u, SCR_B_QKVZ, 12288u, SCR_B_BLK, 2048u, S, false);
        } else {
            GemvSymW4_B128_Batch(tb, bOff, 8u, 8u, SCR_B_QKVZ, 12288u, SCR_B_BLK, 2048u, S, false);
        }
        {
            int64_t _dao = GetSystemCycle() - t2;
            pmu[4] += _dao;
            xray24[11] += _dao;
        }
    }
