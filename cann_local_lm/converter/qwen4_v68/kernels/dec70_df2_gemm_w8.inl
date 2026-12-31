    GM_ADDR w_bank_gm;
    GM_ADDR aux_gm;
    GM_ADDR state_gm;
    GM_ADDR cmd_gm;
    GM_ADDR x_in_gm;
    GM_ADDR lm_bank_gm;
    GM_ADDR y_out_gm;

    // TPipe presets matrix events even for manually synchronized kernels.
    // The five pools in Init own all storage; these are byte-offset views.
    struct View {
        LocalTensor<uint8_t> bytes;
        template<class T> __aicore__ inline LocalTensor<T> Get() { return bytes.ReinterpretCast<T>(); }
    };
    static constexpr uint32_t L1_SLOT_BYTES = 163840u;
    View bBufL1, aBufL1, sDiv256BufL1, sDiv512BufL1, sDiv2048BufL1;
    View aBufL0, bBufL0, cBufL0;
    View partialUb, smUb, accUb, workUb, metaUb;

    LocalTensor<int8_t>   bL1, aL1, aL0, bL0;
    LocalTensor<half>     bL1Half, partialH, smH;
    LocalTensor<int32_t>  cL0;
    LocalTensor<uint64_t> sDiv256, sDiv512, sDiv2048;
    LocalTensor<float>    accF, workF, metaF, tmpF, burstScaleF, burstGsumF;
    LocalTensor<half>     accH, burstScaleH, burstGsumH;
    LocalTensor<int32_t>  cmdUb;

    GlobalTensor<float>   gAux, gSt, gX, gY, gTargetTap;
    GlobalTensor<half>    gKvH;
    GlobalTensor<int32_t> gCmd;

    struct KvChunkDesc {
        uint32_t cPos;
        uint32_t slot0;
        uint16_t cLen;
        uint8_t  isLoc;
        uint8_t  needMask;
    };

    int64_t pmu[8];
    int64_t xray[8];
    int64_t xrayEntryTick;
    int64_t xrayLastTick;
    uint32_t xrayStage;
    bool inUpdateCtx;
    bool useTapGm;
    uint32_t curFbufDiv;
    uint32_t aL0ValidTag;
    KvChunkDesc kvChunks[20];
    uint32_t nKvChunks;

    static constexpr uint32_t XRAY_UPDATE_CTX     = 0u;
    static constexpr uint32_t XRAY_ACT_QUANT      = 1u;
    static constexpr uint32_t XRAY_LINEAR_GEMMS   = 2u;
    static constexpr uint32_t XRAY_GROUPED_CONV   = 3u;
    static constexpr uint32_t XRAY_SLIDING_ATTN   = 4u;
    static constexpr uint32_t XRAY_FFN_SILU_NORM  = 5u;
    static constexpr uint32_t XRAY_DRAFT_LM_GEMM  = 6u;
    static constexpr uint32_t XRAY_DRAFT_LM_TOP16 = 7u;

    __aicore__ inline void XraySwitch(uint32_t nextStage) {
        int64_t now = GetSystemCycle();
        xray[xrayStage] += (now - xrayLastTick);
        xrayLastTick = now;
        xrayStage = nextStage;
    }

    template<class T>
    __aicore__ inline void UploadPanel(const LocalTensor<T>& cbuf, const LocalTensor<T>& source, uint16_t blocks) {
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(cbuf.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ void*>(source.GetPhyAddr()), 0, 1, blocks, 0, 0);
    }

    __aicore__ inline void Init(GM_ADDR w_bank, GM_ADDR aux_f32, GM_ADDR state_kv,
                                GM_ADDR cmd, GM_ADDR x_in, GM_ADDR lm_bank, GM_ADDR y_out,
                                int64_t tEntry) {
        w_bank_gm  = w_bank;
        aux_gm     = aux_f32;
        state_gm   = state_kv;
        cmd_gm     = cmd;
        x_in_gm    = x_in;
        lm_bank_gm = lm_bank;
        y_out_gm   = y_out;
        for (int i = 0; i < 8; ++i) {
            pmu[i]  = 0;
            xray[i] = 0;
        }
        xrayEntryTick = tEntry;
        xrayLastTick  = tEntry;
        xrayStage     = XRAY_FFN_SILU_NORM;
        inUpdateCtx   = false;
        useTapGm      = false;
        curFbufDiv    = 0u;
        aL0ValidTag   = 0u;
        nKvChunks     = 0u;

        LocalTensor<uint8_t> l1(TPosition::A1, 0, 806u * 1024u);
        LocalTensor<uint8_t> l0a(TPosition::A2, 0, 65536u);
        LocalTensor<uint8_t> l0b(TPosition::B2, 0, 65536u);
        LocalTensor<uint8_t> l0c(TPosition::CO1, 0, 32768u);
        LocalTensor<uint8_t> ub(TPosition::VECCALC, 0, 112u * 1024u);
        bBufL1.bytes = l1;
        aBufL1.bytes = l1[4u * L1_SLOT_BYTES];
        sDiv256BufL1.bytes = l1[800u * 1024u];
        sDiv512BufL1.bytes = l1[802u * 1024u];
        sDiv2048BufL1.bytes = l1[804u * 1024u];
        aBufL0.bytes = l0a;
        bBufL0.bytes = l0b;
        cBufL0.bytes = l0c;
        partialUb.bytes = ub;
        smUb.bytes = ub[16u * 1024u];
        accUb.bytes = ub[48u * 1024u];
        workUb.bytes = ub[64u * 1024u];
        metaUb.bytes = ub[96u * 1024u];

        bL1      = bBufL1.Get<int8_t>();
        bL1Half  = bBufL1.Get<half>();
        aL1      = aBufL1.Get<int8_t>();
        aL0      = aBufL0.Get<int8_t>();
        bL0      = bBufL0.Get<int8_t>();
        cL0      = cBufL0.Get<int32_t>();
        sDiv256  = sDiv256BufL1.Get<uint64_t>();
        sDiv512  = sDiv512BufL1.Get<uint64_t>();
        sDiv2048 = sDiv2048BufL1.Get<uint64_t>();

        partialH    = partialUb.Get<half>();
        smH         = smUb.Get<half>();
        burstScaleH = smUb.Get<half>()[12288]; // 640 halfs (80 G128 groups x 8 tok = 1280 B)
        burstGsumH  = smUb.Get<half>()[13056]; // 640 halfs (1280 B)
        burstScaleF = smUb.Get<float>()[6912]; // 640 floats (2560 B; half[13824..15103])
        burstGsumF  = smUb.Get<float>()[7552]; // 640 floats (2560 B; half[15104..16383])
        accF        = accUb.Get<float>();
        accH        = accUb.Get<half>();
        workF       = workUb.Get<float>();
        metaF       = metaUb.Get<float>();
        tmpF        = metaF[0];
        cmdUb       = metaUb.Get<int32_t>()[3968]; // last 512 B of metaUb so all 8192 floats of workUb stay free!

        gAux.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aux_gm), 131072u);
        gSt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(state_gm), DF2_STATE_FLOATS);
        gKvH.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(state_gm), DF2_STATE_FLOATS * 2u);
        gCmd.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cmd_gm), 256u);
        gX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x_in_gm), 98304u);
        gY.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y_out_gm), 20480u);

        // Publish FBUF first, before the long aL1 clear or command DMA.
        // Overlapping these at cold start intermittently zeroed a whole

        PipeBarrier<PIPE_ALL>();

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        VfInitFbufAndZero_F32(reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()));
#endif
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        LocalTensor<uint64_t> u64 = workUb.Get<uint64_t>();
        UploadPanel(sDiv256, u64[0], 64u);
        UploadPanel(sDiv512, u64[256], 64u);
        UploadPanel(sDiv2048, u64[512], 64u);
        PipeBarrier<PIPE_ALL>();
        EnsureFbuf(256u);
        PipeBarrier<PIPE_ALL>();
        LocalTensor<int8_t> zBuf = workUb.Get<int8_t>()[8192]; // 8 KiB zero block from workF[2048..4095]
        for (uint32_t b = 0u; b < 20u; ++b) {
            UploadPanel(aL1[b * 8192u], zBuf, 256u);
        }
        SetFlag<HardEvent::MTE3_MTE1>(0);
        WaitFlag<HardEvent::MTE3_MTE1>(0);
        PipeBarrier<PIPE_ALL>();
        DataCopy(cmdUb, gCmd[0], 32u);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void InitMega(GM_ADDR w_bank, GM_ADDR aux_f32, GM_ADDR state_kv,
                                    GM_ADDR lm_bank, GM_ADDR target_tap_gm, int64_t tEntry) {
        w_bank_gm  = w_bank;
        aux_gm     = aux_f32;
        state_gm   = state_kv;
        cmd_gm     = nullptr;
        x_in_gm    = nullptr;
        lm_bank_gm = lm_bank;
        y_out_gm   = nullptr;
        for (int i = 0; i < 8; ++i) { pmu[i] = 0; xray[i] = 0; }
        xrayEntryTick = tEntry;
        xrayLastTick  = tEntry;
        xrayStage     = XRAY_FFN_SILU_NORM;
        inUpdateCtx   = false;
        useTapGm      = false;
        curFbufDiv    = 0u;
        aL0ValidTag   = 0u;
        nKvChunks     = 0u;

        LocalTensor<uint8_t> l1(TPosition::A1, 0, 806u * 1024u);
        LocalTensor<uint8_t> l0a(TPosition::A2, 0, 65536u);
        LocalTensor<uint8_t> l0b(TPosition::B2, 0, 65536u);
        LocalTensor<uint8_t> l0c(TPosition::CO1, 0, 32768u);
        LocalTensor<uint8_t> ub(TPosition::VECCALC, 0, 112u * 1024u);
        bBufL1.bytes = l1;
        aBufL1.bytes = l1[4u * L1_SLOT_BYTES];
        sDiv256BufL1.bytes = l1[800u * 1024u];
        sDiv512BufL1.bytes = l1[802u * 1024u];
        sDiv2048BufL1.bytes = l1[804u * 1024u];
        aBufL0.bytes = l0a; bBufL0.bytes = l0b; cBufL0.bytes = l0c;
        partialUb.bytes = ub;
        smUb.bytes      = ub[16u * 1024u];
        accUb.bytes     = ub[48u * 1024u];
        workUb.bytes    = ub[64u * 1024u];
        metaUb.bytes    = ub[96u * 1024u];

        bL1      = bBufL1.Get<int8_t>();  bL1Half = bBufL1.Get<half>();
        aL1      = aBufL1.Get<int8_t>();  aL0 = aBufL0.Get<int8_t>();
        bL0      = bBufL0.Get<int8_t>();  cL0 = cBufL0.Get<int32_t>();
        sDiv256  = sDiv256BufL1.Get<uint64_t>();
        sDiv512  = sDiv512BufL1.Get<uint64_t>();
        sDiv2048 = sDiv2048BufL1.Get<uint64_t>();
        partialH    = partialUb.Get<half>();
        smH         = smUb.Get<half>();
        burstScaleH = smUb.Get<half>()[12288];
        burstGsumH  = smUb.Get<half>()[13056];
        burstScaleF = smUb.Get<float>()[6912];
        burstGsumF  = smUb.Get<float>()[7552];
        accF        = accUb.Get<float>();
        accH        = accUb.Get<half>();
        workF       = workUb.Get<float>();
        metaF       = metaUb.Get<float>();
        tmpF        = metaF[0];
        cmdUb       = metaUb.Get<int32_t>()[3968];

        gAux.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(aux_gm), 131072u);
        gSt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(state_gm), DF2_STATE_FLOATS);
        gKvH.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(state_gm), DF2_STATE_FLOATS * 2u);
        // Alias gY[16384..18751] directly into df2_state[DF2_MEGA_YOUT..DF2_MEGA_YOUT+2367] (zero extra ION!).
        gY.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(state_gm) + (DF2_MEGA_YOUT - 16384u), 20480u);
        gTargetTap.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(target_tap_gm), 81920u);

        PipeBarrier<PIPE_ALL>();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        VfInitFbufAndZero_F32(reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()));
#endif
        SetFlag<HardEvent::V_MTE3>(0); WaitFlag<HardEvent::V_MTE3>(0);
        LocalTensor<uint64_t> u64 = workUb.Get<uint64_t>();
        UploadPanel(sDiv256, u64[0], 64u);
        UploadPanel(sDiv512, u64[256], 64u);
        UploadPanel(sDiv2048, u64[512], 64u);
        PipeBarrier<PIPE_ALL>();
        EnsureFbuf(256u);
        PipeBarrier<PIPE_ALL>();
        LocalTensor<int8_t> zBuf = workUb.Get<int8_t>()[8192];
        for (uint32_t b = 0u; b < 20u; ++b) UploadPanel(aL1[b * 8192u], zBuf, 256u);
        SetFlag<HardEvent::MTE3_MTE1>(0); WaitFlag<HardEvent::MTE3_MTE1>(0);
        PipeBarrier<PIPE_ALL>();
    }

    // ---- Low-level dav-l300 CCE hardware helpers ----
    __aicore__ inline void LoadFbufOnce(const LocalTensor<uint64_t>& scaleL1) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        pipe_barrier(PIPE_FIX);
        set_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_MTE1, EVENT_ID0);
        __fbuf__ uint64_t* fb = reinterpret_cast<__fbuf__ uint64_t*>(0);
        copy_cbuf_to_fbuf(fb, reinterpret_cast<__cbuf__ uint64_t*>(scaleL1.GetPhyAddr()), 1, 16, 0, 0);
        set_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_FIX, EVENT_ID0);
        set_fpc(0ULL);
        set_loop3_para(1ULL);
        pipe_barrier(PIPE_FIX);
#endif
    }

    __aicore__ inline void FixL0cToUb_Direct(const LocalTensor<half>& dstUb,
                                             const LocalTensor<int32_t>& srcL0c,
                                             uint16_t mSize = 16u) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_matrix_cc_to_ub(
            reinterpret_cast<__ubuf__ half*>(dstUb.GetPhyAddr()),
            reinterpret_cast<__cc__ int32_t*>(srcL0c.GetPhyAddr()),
            0, 256u, mSize, 256u, 16u, 0, 0,
            10ULL /* QuantMode_t::VDEQF16 */, 0, false, true /* nz2ndEn */,
            0ULL, 0, false, false, 0, false, false, false, false);
#endif
    }

    __aicore__ inline void EnsureFbuf(uint32_t divVal) {
        if (curFbufDiv != divVal) {
            LoadFbufOnce((divVal == 2048u) ? sDiv2048 : ((divVal == 512u) ? sDiv512 : sDiv256));
            curFbufDiv = divVal;
        }
    }

    __aicore__ inline void LoadL1ToL0B_32K(const LocalTensor<int8_t>& dstL0b,
                                           const LocalTensor<int8_t>& srcL1) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        load_cbuf_to_cb(
            reinterpret_cast<__cb__ uint8_t*>(dstL0b.GetPhyAddr()),
            reinterpret_cast<__cbuf__ uint8_t*>(srcL1.GetPhyAddr()),
            0, 64, 1, 0, 0, inc);
#endif
    }

    template <typename T1, typename T2>
    __aicore__ inline void CopyL1ToUb_Fast(const LocalTensor<T1>& dstUb,
                                           const LocalTensor<T2>& srcL1,
                                           uint16_t blockLen32B) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_cbuf_to_ubuf(
            reinterpret_cast<__ubuf__ void*>(dstUb.GetPhyAddr()),
            reinterpret_cast<__cbuf__ void*>(srcL1.GetPhyAddr()),
            0, 1, blockLen32B, 0, 0);
#endif
    }

    __aicore__ inline void CopyGmToL1_Fast(const LocalTensor<int8_t>& dstL1, GM_ADDR srcGm, uint32_t burstBytes) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        // The fixed W8, SymW4 and AW4 chunks are multiples of 256 B.
        copy_gm_to_cbuf(
            reinterpret_cast<__cbuf__ void*>(dstL1.GetPhyAddr()),
            reinterpret_cast<__gm__ void*>(srcGm),
            0, 8u, static_cast<uint16_t>(burstBytes / 256u), 0, 0, PAD_NONE);
#endif
    }

    __aicore__ inline void CopyGmToL1_W8(const LocalTensor<int8_t>& dstL1, GM_ADDR srcGm) {
        CopyGmToL1_Fast(dstL1, srcGm, 132096u);
    }

    __aicore__ inline void CopyGmToL1_W4(const LocalTensor<int8_t>& dstL1, GM_ADDR srcGm) {
        CopyGmToL1_Fast(dstL1, srcGm, 135168u);
    }

    __aicore__ inline void CopyGmToL1_AW4G128(const LocalTensor<int8_t>& dstL1, GM_ADDR srcGm) {
        CopyGmToL1_Fast(dstL1, srcGm, 139264u);
    }

    __aicore__ inline void CopyGmToL1_ByFmt(uint32_t wFmt, const LocalTensor<int8_t>& dstL1, GM_ADDR gWBase, uint32_t p) {
        if (wFmt == 0u) {
            CopyGmToL1_W8(dstL1, gWBase + static_cast<uint64_t>(p) * DF2_W8_CHUNK);
        } else if (wFmt == 1u) {
            CopyGmToL1_W4(dstL1, gWBase + static_cast<uint64_t>(p) * DF2_W4_CHUNK);
        } else {
            CopyGmToL1_AW4G128(dstL1, gWBase + static_cast<uint64_t>(p) * DF2_AW4G128_CHUNK);
        }
    }

    __aicore__ inline void FastSinCos(float x, float& sOut, float& cOut) {
        constexpr float kInvTwoPi = 0.15915494309189535f;
        constexpr float kTwoPiHi  = 6.28318500518798828f;
        constexpr float kTwoPiLo  = 3.01993756372692593e-7f;
        constexpr float kPi       = 3.14159265358979324f;
        constexpr float kHalfPi   = 1.57079632679489662f;
        float kf = static_cast<float>(static_cast<int32_t>(x * kInvTwoPi + (x >= 0.0f ? 0.5f : -0.5f)));
        float r = (x - kf * kTwoPiHi) - kf * kTwoPiLo;
        float signC = 1.0f;
        if (r > kHalfPi)       { r = kPi - r;  signC = -1.0f; }
        else if (r < -kHalfPi) { r = -kPi - r; signC = -1.0f; }
        float r2 = r * r;
        sOut = r * (1.0f + r2 * (-0.16666667f + r2 * (0.0083333310f + r2 * (-0.0001984090f + r2 * 2.7526e-6f))));
        cOut = signC * (1.0f + r2 * (-0.5f + r2 * (0.041666664f + r2 * (-0.0013888397f + r2 * 2.47609e-5f))));
    }

    // ========================================================================

    //   - ZERO V_S per-token barriers, ZERO scalar GetValue/SetValue, ZERO per-group Muls!

    //   - Issues W0 on sp0==0 and W1..W2 on final sp0 so DRAM weight startup latency
    //     overlaps activation quantization + aL1 scatter + aL0 preload!
    // ========================================================================
    // All projection row strides and slices are multiples of a 32-byte block.
    __aicore__ inline void LoadActRows(uint32_t dst, uint32_t src, uint32_t stride, uint32_t width, uint32_t rows) {
        DataCopyParams slice{static_cast<uint16_t>(rows), static_cast<uint16_t>(width / 8u),
                             static_cast<uint16_t>((stride - width) / 8u), 0u};
        if (useTapGm) DataCopy(workF[dst], gTargetTap[src], slice);
        else          DataCopy(workF[dst], gSt[src], slice);
    }

    __aicore__ __attribute__((noinline)) void LoadX_Dense_G256(
            uint32_t xBase, uint32_t xStride, uint32_t k_spans, uint32_t B,
            GM_ADDR gWBase, uint32_t preN, uint32_t wFmt) {
        if (!inUpdateCtx) XraySwitch(XRAY_ACT_QUANT);
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);

        LocalTensor<half>   qH  = smUb.Get<half>()[0];       // 16 KiB [0..16383], disjoint from burstScaleH@24576
        LocalTensor<int8_t> qI8 = smUb.Get<int8_t>()[16384]; //  8 KiB [16384..24575]

        for (uint32_t sp0 = 0u; sp0 < k_spans; sp0 += 2u) {
            uint32_t nsp    = (k_spans - sp0 < 2u) ? (k_spans - sp0) : 2u;
            uint32_t kl     = nsp * 512u; // <= 1024 floats -> B * kl <= 8192 floats fits in workUb!
            uint32_t nb     = nsp * 2u;   // <= 4 bursts
            bool     isLast = (sp0 + nsp >= k_spans);

            LoadActRows(0u, xBase + sp0 * 512u, xStride, kl, B);
            SetFlag<HardEvent::MTE2_V>(0);

            if (sp0 == 0u && preN > 0u) {
                CopyGmToL1_ByFmt(wFmt, bL1[0], gWBase, 0u);
                SetFlag<HardEvent::MTE2_MTE1>(0);
                if (isLast) {
                    for (uint32_t p = 1u; p < preN; ++p) {
                        CopyGmToL1_ByFmt(wFmt, bL1[p * L1_SLOT_BYTES], gWBase, p);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
                    }
                }
            } else if (isLast) {
                for (uint32_t p = 1u; p < preN; ++p) {
                    CopyGmToL1_ByFmt(wFmt, bL1[p * L1_SLOT_BYTES], gWBase, p);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
                }
            }

            WaitFlag<HardEvent::MTE2_V>(0);
            uint32_t bOff = sp0 * 2u;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            VfQuantScaleG256_F32(
                reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(burstScaleF.GetPhyAddr()) + bOff * 8u,
                reinterpret_cast<__ubuf__ float*>(burstGsumF.GetPhyAddr())  + bOff * 8u,
                nb, B);
#endif
            PipeBarrier<PIPE_V>();
            Cast(qH[0], workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(B * kl));
            if (!isLast) SetFlag<HardEvent::V_MTE2>(0);
            PipeBarrier<PIPE_V>();
            Cast(qI8[0], qH[0], RoundMode::CAST_RINT, static_cast<int32_t>(B * kl));
            SetFlag<HardEvent::V_MTE3>(2);
            WaitFlag<HardEvent::V_MTE3>(2);
            // Adjacent K groups continue at the same 512-byte fractal stride.
            DataCopyParams dP{static_cast<uint16_t>(nb * 8u), 1, 0, 15};
            for (uint32_t t = 0u; t < B; ++t) {
                DataCopy(aL1[bOff * 4096u + t * 32u], qI8[t * kl], dP);
            }
            if (!isLast) {
                SetFlag<HardEvent::MTE3_V>(2);
                WaitFlag<HardEvent::MTE3_V>(2);
                WaitFlag<HardEvent::V_MTE2>(0);
            }
        }
        uint32_t totScaleElems = k_spans * 2u * 8u;
        Cast(burstScaleH[0], burstScaleF[0], RoundMode::CAST_RINT, static_cast<int32_t>(totScaleElems));
        Cast(burstGsumH[0],  burstGsumF[0],  RoundMode::CAST_RINT, static_cast<int32_t>(totScaleElems));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::MTE3_MTE1>(2);
        WaitFlag<HardEvent::MTE3_MTE1>(2);
        for (uint32_t p = preN; p < 4u; ++p) {
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
        }
    }

    // Fused On-Chip Gate + Up -> SiLU(Gate)*Up -> Quantize G256 -> aL1 (eliminates DF2_SCR_ACT!)
    __aicore__ __attribute__((noinline)) void LoadActSiluQuant_Dense_G256(
            uint32_t gateBase, uint32_t upBase, uint32_t xStride, uint32_t k_spans, uint32_t B,
            GM_ADDR gWBase, uint32_t preN, uint32_t wFmt) {
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0);

        LocalTensor<half>   qH  = smUb.Get<half>()[0];
        LocalTensor<int8_t> qI8 = smUb.Get<int8_t>()[16384];
        DataCopyParams dP{16, 1, 0, 15};

        for (uint32_t sp0 = 0u; sp0 < k_spans; ++sp0) {
            if (!inUpdateCtx) XraySwitch(XRAY_FFN_SILU_NORM);
            bool isLast = (sp0 + 1u >= k_spans);
            LoadActRows(0u, gateBase + sp0 * 512u, xStride, 512u, B);
            LoadActRows(4096u, upBase + sp0 * 512u, xStride, 512u, B);
            SetFlag<HardEvent::MTE2_V>(0);

            if (sp0 == 0u && preN > 0u) {
                CopyGmToL1_ByFmt(wFmt, bL1[0], gWBase, 0u);
                SetFlag<HardEvent::MTE2_MTE1>(0);
                if (isLast) {
                    for (uint32_t p = 1u; p < preN; ++p) {
                        CopyGmToL1_ByFmt(wFmt, bL1[p * L1_SLOT_BYTES], gWBase, p);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
                    }
                }
            } else if (isLast) {
                for (uint32_t p = 1u; p < preN; ++p) {
                    CopyGmToL1_ByFmt(wFmt, bL1[p * L1_SLOT_BYTES], gWBase, p);
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
                }
            }

            WaitFlag<HardEvent::MTE2_V>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            VfSiluMulInPlace_F32(
                reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()) + 4096u,
                B * 8u);
#endif
            PipeBarrier<PIPE_V>();
            if (!inUpdateCtx) XraySwitch(XRAY_ACT_QUANT);
            uint32_t bOff = sp0 * 2u;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
            VfQuantScaleG256_F32(
                reinterpret_cast<__ubuf__ float*>(workF.GetPhyAddr()),
                reinterpret_cast<__ubuf__ float*>(burstScaleF.GetPhyAddr()) + bOff * 8u,
                reinterpret_cast<__ubuf__ float*>(burstGsumF.GetPhyAddr())  + bOff * 8u,
                2u, B);
#endif
            PipeBarrier<PIPE_V>();
            Cast(qH[0], workF[0], RoundMode::CAST_RINT, static_cast<int32_t>(B * 512u));
            if (!isLast) SetFlag<HardEvent::V_MTE2>(0);
            PipeBarrier<PIPE_V>();
            Cast(qI8[0], qH[0], RoundMode::CAST_RINT, static_cast<int32_t>(B * 512u));
            SetFlag<HardEvent::V_MTE3>(2);
            WaitFlag<HardEvent::V_MTE3>(2);
            for (uint32_t t = 0u; t < B; ++t) {
                DataCopy(aL1[bOff * 4096u + t * 32u], qI8[t * 512u], dP);
            }
            if (!isLast) {
                SetFlag<HardEvent::MTE3_V>(2);
                WaitFlag<HardEvent::MTE3_V>(2);
                WaitFlag<HardEvent::V_MTE2>(0);
            }
        }
        uint32_t totScaleElems = k_spans * 2u * 8u;
        Cast(burstScaleH[0], burstScaleF[0], RoundMode::CAST_RINT, static_cast<int32_t>(totScaleElems));
        Cast(burstGsumH[0],  burstGsumF[0],  RoundMode::CAST_RINT, static_cast<int32_t>(totScaleElems));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::MTE3_MTE1>(2);
        WaitFlag<HardEvent::MTE3_MTE1>(2);
        for (uint32_t p = preN; p < 4u; ++p) {
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
        }
    }

    template <bool kFp32Acc = false>
    __aicore__ __attribute__((noinline)) void GemmW8_G256(
            uint64_t byte_off, uint32_t n_tiles, uint32_t k_spans,
            uint32_t xBase, uint32_t xStride, uint32_t yBase, uint32_t yStride,
            uint32_t B, bool reuse_a = false, uint32_t upBase = 0u) {
        int64_t tg0 = GetSystemCycle();
        constexpr uint32_t N_TILE = 256u, B_BYTES = 32768u, C_ELEMS = 4096u, RING_N = 4u;
        uint32_t nBursts      = k_spans * 2u;
        uint32_t total_chunks = n_tiles * k_spans;
        uint32_t total_bursts = total_chunks * 2u;
        pmu[4] += static_cast<int64_t>(total_chunks);
        GM_ADDR gWBase = w_bank_gm + byte_off;
        uint32_t preN = (total_chunks < (RING_N - 1u)) ? total_chunks : (RING_N - 1u);
        uint32_t expTag = (1u << 28u) | (k_spans << 20u) | (B << 16u) | (xBase & 0xFFFFu);
        bool aPreloaded = (nBursts <= 16u);

        EnsureFbuf(256u);
        if (!reuse_a) {
            if (upBase != 0u) {
                LoadActSiluQuant_Dense_G256(xBase, upBase, xStride, k_spans, B, gWBase, preN, 0u);
            } else {
                LoadX_Dense_G256(xBase, xStride, k_spans, B, gWBase, preN, 0u);
            }
            if (!inUpdateCtx) XraySwitch(XRAY_LINEAR_GEMMS);
            if (aPreloaded) {
                LoadData2DParams lpAll{};
                lpAll.startIndex  = 0;
                lpAll.repeatTimes = static_cast<uint8_t>(nBursts * 8u);
                lpAll.srcStride   = 1;
                lpAll.dstGap      = 0;
                lpAll.ifTranspose = false;
                LoadData(aL0[0], aL1[0], lpAll);
                SetFlag<HardEvent::MTE1_M>(2);
                WaitFlag<HardEvent::MTE1_M>(2);
                aL0ValidTag = expTag;
            } else {
                aL0ValidTag = 0u;
            }
        } else {
            if (!inUpdateCtx) XraySwitch(XRAY_LINEAR_GEMMS);
            for (uint32_t p = 0u; p < preN; ++p) {
                CopyGmToL1_W8(bL1[p * L1_SLOT_BYTES], gWBase + static_cast<uint64_t>(p) * DF2_W8_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(p));
            }
            for (uint32_t p = preN; p < RING_N; ++p) {
                SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(p));
            }
            if (aPreloaded && aL0ValidTag != expTag) {
                LoadData2DParams lpAll{};
                lpAll.startIndex  = 0;
                lpAll.repeatTimes = static_cast<uint8_t>(nBursts * 8u);
                lpAll.srcStride   = 1;
                lpAll.dstGap      = 0;
                lpAll.ifTranspose = false;
                LoadData(aL0[0], aL1[0], lpAll);
                SetFlag<HardEvent::MTE1_M>(2);
                WaitFlag<HardEvent::MTE1_M>(2);
                aL0ValidTag = expTag;
            }
        }

        SetFlag<HardEvent::FIX_M>(0);    SetFlag<HardEvent::FIX_M>(1);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID0);
        set_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        SetFlag<HardEvent::V_MTE1>(0);
        SetFlag<HardEvent::V_MTE1>(2);   SetFlag<HardEvent::V_MTE1>(3);
        bool mte3Pending[2] = {false, false};

#define DF2_FIX_W8(PREV_BI) do { \
            uint32_t _pbi = (PREV_BI); \
            uint32_t _ppp = _pbi & 1u; \
            uint8_t  _pe  = static_cast<uint8_t>(_ppp); \
            wait_flag(PIPE_M, PIPE_FIX, static_cast<event_t>(_pe)); \
            wait_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
            FixL0cToUb_Direct(partialH[_ppp * 4096u], cL0[_ppp * C_ELEMS], 16u); \
            set_flag(PIPE_FIX, PIPE_M, static_cast<event_t>(_pe)); \
            set_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
            wait_flag(PIPE_FIX, PIPE_V, static_cast<event_t>(_pe)); \
            SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7); \
            SetFlag<HardEvent::V_MTE1>(0); \
        } while (0)

#define DF2_VEC_W8(PREV_BI) do { \
            uint32_t _pbi  = (PREV_BI); \
            uint32_t _ppp  = _pbi & 1u; \
            uint8_t  _pe   = static_cast<uint8_t>(_ppp); \
            uint8_t  _se   = static_cast<uint8_t>(2u + _ppp); \
            uint32_t _pbId = _pbi % nBursts; \
            uint32_t _pnt  = _pbi / nBursts; \
            uint32_t _as   = (_pnt & 1u) * 2048u; \
            uint8_t  _ae   = static_cast<uint8_t>(_pnt & 1u); \
            uint32_t _pOff = _ppp * 4096u; \
            uint32_t _sOff = _ppp * 512u; \
            WaitFlag<HardEvent::MTE1_V>(_se); \
            if constexpr (kFp32Acc) { \
                Cast(tmpF[0],    partialH[_pOff], RoundMode::CAST_NONE, static_cast<int32_t>(B * 256u)); \
                Cast(tmpF[2048], smH[_sOff],      RoundMode::CAST_NONE, 256); \
                PipeBarrier<PIPE_V>(); \
                set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
                SetFlag<HardEvent::V_MTE1>(_se); \
                if (_pbId == 0u && mte3Pending[_ae]) { \
                    WaitFlag<HardEvent::MTE3_V>(_ae); \
                    mte3Pending[_ae] = false; \
                } \
                VfAccumW8_F32(reinterpret_cast<__ubuf__ float*>(accF.GetPhyAddr()) + _as, \
                              reinterpret_cast<__ubuf__ float*>(tmpF.GetPhyAddr()), \
                              reinterpret_cast<__ubuf__ float*>(tmpF.GetPhyAddr()) + 2048u, \
                              reinterpret_cast<__ubuf__ float*>(burstScaleF.GetPhyAddr()) + _pbId * 8u, \
                              B | (((_pbId == 0u) ? 1u : 0u) << 8u)); \
                PipeBarrier<PIPE_V>(); \
                if (_pbId == nBursts - 1u) { \
                    SetFlag<HardEvent::V_MTE3>(_ae); WaitFlag<HardEvent::V_MTE3>(_ae); \
                    if (yStride == N_TILE) { \
                        DataCopy(gSt[yBase], accF[_as], B * N_TILE); \
                    } else { \
                        DataCopyParams _op{static_cast<uint16_t>(B), 32u, 0u, static_cast<uint16_t>((yStride - N_TILE) / 8u)}; \
                        DataCopy(gSt[yBase + _pnt * N_TILE], accF[_as], _op); \
                    } \
                    SetFlag<HardEvent::MTE3_V>(_ae); \
                    mte3Pending[_ae] = true; \
                } \
            } else { \
                VfDrainW8_F16(reinterpret_cast<__ubuf__ half*>(accH.GetPhyAddr()) + _as, \
                              reinterpret_cast<__ubuf__ half*>(partialH.GetPhyAddr()) + _pOff, \
                              reinterpret_cast<__ubuf__ half*>(smH.GetPhyAddr()) + _sOff, \
                              reinterpret_cast<__ubuf__ half*>(burstScaleH.GetPhyAddr()) + _pbId * 8u, \
                              B, (_pbId == 0u) ? 1u : 0u); \
                PipeBarrier<PIPE_V>(); \
                SetFlag<HardEvent::V_MTE1>(_se); \
                set_flag(PIPE_V, PIPE_FIX, static_cast<event_t>(_pe)); \
                if (_pbId == nBursts - 1u) { \
                    if (mte3Pending[_ae]) { \
                        WaitFlag<HardEvent::MTE3_V>(_ae); \
                        mte3Pending[_ae] = false; \
                    } \
                    Cast(tmpF[_as], accH[_as], RoundMode::CAST_NONE, static_cast<int32_t>(B * 256u)); \
                    SetFlag<HardEvent::V_MTE3>(_ae); WaitFlag<HardEvent::V_MTE3>(_ae); \
                    if (yStride == N_TILE) { \
                        DataCopy(gSt[yBase], tmpF[_as], B * N_TILE); \
                    } else { \
                        DataCopyParams _op{static_cast<uint16_t>(B), 32u, 0u, static_cast<uint16_t>((yStride - N_TILE) / 8u)}; \
                        DataCopy(gSt[yBase + _pnt * N_TILE], tmpF[_as], _op); \
                    } \
                    SetFlag<HardEvent::MTE3_V>(_ae); \
                    mte3Pending[_ae] = true; \
                } \
            } \
        } while (0)

        for (uint32_t ch = 0u; ch < total_chunks; ++ch) {
            uint32_t l1pp = ch % RING_N;
            uint32_t l1pf = (ch + (RING_N - 1u)) % RING_N;
            if (ch + (RING_N - 1u) < total_chunks) {
                WaitFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pf));
                CopyGmToL1_W8(bL1[l1pf * L1_SLOT_BYTES],
                              gWBase + static_cast<uint64_t>(ch + (RING_N - 1u)) * DF2_W8_CHUNK);
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pf));
            }
            WaitFlag<HardEvent::MTE2_MTE1>(static_cast<uint8_t>(l1pp));

            for (uint32_t b = 0u; b < 2u; ++b) {
                uint32_t bi   = ch * 2u + b;
                uint32_t bId  = bi % nBursts;
                uint32_t pp   = bi & 1u;
                uint8_t  pEvt = static_cast<uint8_t>(pp);
                uint8_t  sEvt = static_cast<uint8_t>(2u + pp);

                if (bi > 0u) {
                    DF2_FIX_W8(bi - 1u);
                }

                WaitFlag<HardEvent::V_MTE1>(0);
                WaitFlag<HardEvent::V_MTE1>(sEvt);
                CopyL1ToUb_Fast(smH[pp * 512u], bL1Half[(l1pp * L1_SLOT_BYTES + 131072u + b * 512u) >> 1u], 16u);
                SetFlag<HardEvent::MTE1_V>(sEvt);

                LoadL1ToL0B_32K(bL0[0],       bL1[l1pp * L1_SLOT_BYTES + (b * 2u + 0u) * B_BYTES]);
                uint32_t aL0Off = bId * 4096u;
                if (!aPreloaded) {
                    LoadData2DParams lp1{};
                    lp1.startIndex  = 0;
                    lp1.repeatTimes = 8u;
                    lp1.srcStride   = 1;
                    lp1.dstGap      = 0;
                    lp1.ifTranspose = false;
                    LoadData(aL0[pp * 4096u], aL1[bId * 4096u], lp1);
                    aL0Off = pp * 4096u;
                }
                SetFlag<HardEvent::MTE1_M>(0);
                LoadL1ToL0B_32K(bL0[B_BYTES], bL1[l1pp * L1_SLOT_BYTES + (b * 2u + 1u) * B_BYTES]);
                SetFlag<HardEvent::MTE1_M>(1);
                WaitFlag<HardEvent::FIX_M>(pEvt);
                WaitFlag<HardEvent::MTE1_M>(0);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aL0Off),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr()),
                    16, 128, 256, 0, 0, 0, false, false, true);
#endif
                WaitFlag<HardEvent::MTE1_M>(1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
                mad(reinterpret_cast<__cc__ int32_t*>(cL0.GetPhyAddr()) + pp * C_ELEMS,
                    reinterpret_cast<__ca__ int8_t*>(aL0.GetPhyAddr() + aL0Off + 2048u),
                    reinterpret_cast<__cb__ int8_t*>(bL0.GetPhyAddr() + B_BYTES),
                    16, 128, 256, 0, 0, 0, false, false, false);
#endif
                SetFlag<HardEvent::M_FIX>(pEvt);

                if (bi > 0u) {
                    DF2_VEC_W8(bi - 1u);
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(static_cast<uint8_t>(l1pp));
        }
        DF2_FIX_W8(total_bursts - 1u);
        DF2_VEC_W8(total_bursts - 1u);

        WaitFlag<HardEvent::V_MTE1>(0);
        WaitFlag<HardEvent::FIX_M>(0); WaitFlag<HardEvent::FIX_M>(1);
        wait_flag(PIPE_V, PIPE_FIX, EVENT_ID0); wait_flag(PIPE_V, PIPE_FIX, EVENT_ID1);
        WaitFlag<HardEvent::V_MTE1>(2); WaitFlag<HardEvent::V_MTE1>(3);
        for (uint32_t e = 0u; e < 2u; ++e) {
            if (mte3Pending[e]) WaitFlag<HardEvent::MTE3_V>(static_cast<uint8_t>(e));
        }
        for (uint8_t e = 0u; e < RING_N; ++e) WaitFlag<HardEvent::MTE1_MTE2>(e);
        SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
#undef DF2_FIX_W8
#undef DF2_VEC_W8
        pmu[1] += GetSystemCycle() - tg0;
        if (!inUpdateCtx) XraySwitch(XRAY_FFN_SILU_NORM);
    }
