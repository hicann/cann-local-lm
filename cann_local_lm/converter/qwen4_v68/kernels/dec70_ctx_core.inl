    GM_ADDR banks[42];
    GM_ADDR state_gm;
    GM_ADDR cmd_gm;
    GM_ADDR x_in;
    GM_ADDR y_out;
    GM_ADDR df2_state_gm;
    uint32_t flStepTag;

    // TPipe presets matrix events even for manually synchronized kernels.
    // The five pools in Init own all storage; these are byte-offset views.
    struct View {
        LocalTensor<uint8_t> bytes;
        template<class T> __aicore__ inline LocalTensor<T> Get() { return bytes.ReinterpretCast<T>(); }
    };
    View bBufL1, bLoBufL1, aBufL1, sDiv16BufL1, sUnitBufL1, sDiv512BufL1, sDiv1024BufL1, outBufL1;
    View aBufL0, bBufL0, cBufL0;
    View partialUb, smUb, workUb, hUb, auxUb;

    LocalTensor<int8_t>   bL1, bLoL1, aL1, aL0, bL0;
    LocalTensor<half>     bL1Half, outL1, partialH, smH;
    LocalTensor<int16_t>  bL1I16;
    LocalTensor<float>    partialF, smF, workF, hF, auxF;
    LocalTensor<int32_t>  cL0;
    LocalTensor<uint64_t> sDiv16, sUnit, sDiv512, sDiv1024;
    LocalTensor<uint8_t>  bL1U8, rawUb;

    GlobalTensor<float>  gSt;
    GlobalTensor<int8_t> gStI8;
    GlobalTensor<half>   gStH;

    LocalTensor<float>   acc, tmp, ropeCos, ropeSin;
    LocalTensor<int32_t> cmdHdr, layerCmd;

    float inj[4];
    int32_t topE[8];
    float topW[8];
    int64_t pmu[8];
    int64_t bpmu[8]; // 0=gdn,1=qsa,2=mgu,3=swi,4=mdn4,5=mdn6,6=sumUniq,7=hc_k256
    int64_t xray[16];
    int64_t xray24[24];
    int64_t moeDetail[4]; // GU row staging, SwiGLU+A8, GU/Down transition, reused masks
    uint32_t hcPhase;
    float cachedXScale;
    uint32_t mbSeq;
    uint32_t sparseLayers;
    uint32_t curLayerIdx;
    uint32_t curFbufScale;
    float    bInj[8][4];
    float    bCachedXScales[8];
    int16_t  bTopE[8][8];
    float    bTopW[8][8];
    float    bShGate[8];
    // <= 8*8 unique experts plus one end record. One nibble per token's rank.
    uint8_t  bUniqE[65];
    uint8_t  bUniqMask[65];
    uint32_t bUniqSlot[65];
    float    bSwSc[8][9];

    __aicore__ inline int32_t GetDf2HcMixTapSlot(uint32_t l, uint32_t flags) {
        if ((flags & 4096u) == 0u || (flags & 65536u) == 0u) return -1;
        uint32_t pack = static_cast<uint32_t>(cmdHdr.GetValue(24));
        if (pack != 0u) {
            for (uint32_t k = 0u; k < 5u; ++k) {
                if (((pack >> (k * 6u)) & 0x3Fu) == l) return static_cast<int32_t>(k);
            }
            return -1;
        }
        if (l == 20u) return 0;
        if (l == 24u) return 1;
        if (l == 28u) return 2;
        if (l == 32u) return 3;
        if (l == 36u) return 4;
        return -1;
    }

    __aicore__ inline uint32_t MbSend(int32_t opType, int32_t arg0, int32_t arg1, int32_t arg2, uint32_t seqInc = 1u) {
        GlobalTensor<int32_t> gYI32; gYI32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(y_out), 11264u);
        LocalTensor<int32_t> mbTx = auxUb.Get<int32_t>()[2976];
        if (opType == 13) {
            // Full 1 KiB (256-float) multi-channel read-back fence across all LPDDR5X/HN-F slices!
            LocalTensor<int32_t> rbAll = workUb.Get<int32_t>();
            DataCopy(rbAll, gYI32[8256u], 256u);
            PipeBarrier<PIPE_ALL>();
        }
        mbSeq += seqInc;
        uint32_t firstSeq = mbSeq - seqInc + 1u;
        mbTx.SetValue(0, static_cast<int32_t>(firstSeq));
        mbTx.SetValue(1, opType);
        mbTx.SetValue(2, static_cast<int32_t>(curLayerIdx));
        mbTx.SetValue(3, arg0);
        mbTx.SetValue(4, arg1);
        mbTx.SetValue(5, arg2);
        mbTx.SetValue(6, 0);
        mbTx.SetValue(7, 0);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gYI32[10368], mbTx, 8u);
        PipeBarrier<PIPE_ALL>();
        return firstSeq;
    }

    __aicore__ inline bool MbWait(uint32_t targetSeq) {
        GlobalTensor<int32_t> gYI32; gYI32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(y_out), 11264u);
        LocalTensor<int32_t> mbRx = auxUb.Get<int32_t>()[2984];
        bool ok = false;
        for (int32_t sp = 0; sp < 16000000; ++sp) {
            DataCopy(mbRx, gYI32[10384], 8u);
            PipeBarrier<PIPE_ALL>();
            if (mbRx.GetValue(0) == static_cast<int32_t>(targetSeq)) {
                ok = true;
                break;
            }
        }
        return ok;
    }

    __aicore__ inline uint32_t MbSendSt(int32_t opType, int32_t arg0, int32_t arg1, int32_t arg2, uint32_t seqInc = 1u) {
        GlobalTensor<int32_t> gStI32; gStI32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(state_gm), STATE_MAX_FLOATS);
        LocalTensor<int32_t> mbTx = auxUb.Get<int32_t>()[2976];
        if (opType == 14) {
            // Full S*256-float (up to 8 KiB) multi-channel read-back fence across all 8 LPDDR5X/HN-F slices
            // before ringing SCR_B_MB_TX so sub-150ns CPU micro-spin never observes in-flight channel writes!
            const uint32_t nRb = static_cast<uint32_t>((arg0 > 0 && arg0 <= 8) ? arg0 : 8) * 256u;
            LocalTensor<int32_t> rbAll = workUb.Get<int32_t>();
            DataCopy(rbAll, gStI32[SCR_B_KIDLV_TX], nRb);
            PipeBarrier<PIPE_ALL>();
        }
        mbSeq += seqInc;
        uint32_t firstSeq = mbSeq - seqInc + 1u;
        mbTx.SetValue(0, static_cast<int32_t>(firstSeq));
        mbTx.SetValue(1, opType);
        mbTx.SetValue(2, static_cast<int32_t>(curLayerIdx));
        mbTx.SetValue(3, arg0);
        mbTx.SetValue(4, arg1);
        mbTx.SetValue(5, arg2);
        mbTx.SetValue(6, 0);
        mbTx.SetValue(7, 0);
        PipeBarrier<PIPE_ALL>();
        DataCopy(gStI32[SCR_B_MB_TX], mbTx, 8u);
        PipeBarrier<PIPE_ALL>();
        return firstSeq;
    }

    __aicore__ inline bool MbWaitSt(uint32_t targetSeq) {
        int64_t tw0 = GetSystemCycle();
        GlobalTensor<int32_t> gStI32; gStI32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(state_gm), STATE_MAX_FLOATS);
        LocalTensor<int32_t> mbRx = auxUb.Get<int32_t>()[2984];
        bool ok = false;
        for (int32_t sp = 0; sp < 16000000; ++sp) {
            DataCopy(mbRx, gStI32[SCR_B_MB_RX], 8u);
            PipeBarrier<PIPE_ALL>();
            if (mbRx.GetValue(0) == static_cast<int32_t>(targetSeq)) {
                ok = true;
                break;
            }
        }
        bpmu[7] += GetSystemCycle() - tw0;
        if (!ok) {
            bpmu[5] = -999999LL;
        }
        return ok;
    }

    __aicore__ inline bool WaitPleReady(uint32_t targetTicket) {
        if (targetTicket == 0u) return true;
        int64_t tw0 = GetSystemCycle();
        const int64_t waitLimit = tw0 + 448000LL; // 70 ms hard cap (< 80 ms watchdog ceiling, ZERO DCCI!)
        GlobalTensor<int32_t> gStI32; gStI32.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(state_gm), STATE_MAX_FLOATS);
        LocalTensor<int32_t> mbRx = auxUb.Get<int32_t>()[2984];
        bool ok = false;
        for (int32_t sp = 0; sp < 4000000; ++sp) {
            DataCopy(mbRx, gStI32[SCR_B_MB_RX + 16u], 8u);
            PipeBarrier<PIPE_ALL>();
            const uint32_t got = static_cast<uint32_t>(mbRx.GetValue(0));
            if (got == targetTicket) {
                ok = true;
                break;
            }
            if (got == 0xDEADBEEFu) break;
            if ((sp & 255) == 255 && GetSystemCycle() > waitLimit) break;
        }
        if (cmdHdr.GetValue(19) == 0) bpmu[7] += GetSystemCycle() - tw0;
        if (!ok) {
            bpmu[5] = -999998LL;
        }
        return ok;
    }

    template<class T>
    __aicore__ inline void UploadPanel(const LocalTensor<T>& cbuf, const LocalTensor<T>& source, uint16_t blocks) {
        copy_ubuf_to_cbuf(reinterpret_cast<__cbuf__ void*>(cbuf.GetPhyAddr()),
                          reinterpret_cast<__ubuf__ void*>(source.GetPhyAddr()), 0, 1, blocks, 0, 0);
    }

    __aicore__ inline void Init(GM_ADDR w0, GM_ADDR w1, GM_ADDR w2, GM_ADDR w3, GM_ADDR w4, GM_ADDR w5, GM_ADDR w6, GM_ADDR w7, GM_ADDR w8, GM_ADDR w9, GM_ADDR w10, GM_ADDR w11, GM_ADDR w12, GM_ADDR w13, GM_ADDR w14, GM_ADDR w15, GM_ADDR w16, GM_ADDR w17, GM_ADDR w18, GM_ADDR w19, GM_ADDR w20, GM_ADDR w21, GM_ADDR w22, GM_ADDR w23, GM_ADDR w24, GM_ADDR w25, GM_ADDR w26, GM_ADDR w27, GM_ADDR w28, GM_ADDR w29, GM_ADDR w30, GM_ADDR w31, GM_ADDR w32, GM_ADDR w33, GM_ADDR w34, GM_ADDR w35, GM_ADDR w36, GM_ADDR w37, GM_ADDR w38, GM_ADDR w39, GM_ADDR w40,
                                GM_ADDR st, GM_ADDR cmd, GM_ADDR xIn, GM_ADDR yOut) {
        banks[0] = w0; banks[1] = w1; banks[2] = w2; banks[3] = w3; banks[4] = w4; banks[5] = w5; banks[6] = w6; banks[7] = w7; banks[8] = w8; banks[9] = w9; banks[10] = w10; banks[11] = w11; banks[12] = w12; banks[13] = w13; banks[14] = w14; banks[15] = w15; banks[16] = w16; banks[17] = w17; banks[18] = w18; banks[19] = w19; banks[20] = w20; banks[21] = w21; banks[22] = w22; banks[23] = w23; banks[24] = w24; banks[25] = w25; banks[26] = w26; banks[27] = w27; banks[28] = w28; banks[29] = w29; banks[30] = w30; banks[31] = w31; banks[32] = w32; banks[33] = w33; banks[34] = w34; banks[35] = w35; banks[36] = w36; banks[37] = w37; banks[38] = w38; banks[39] = w39; banks[40] = w40;
        banks[41] = st + QIDX_VIEW_BASE;
        state_gm = st; cmd_gm = cmd; x_in = xIn; y_out = yOut;
        df2_state_gm = nullptr;
        flStepTag = 0u;
        for (int i = 0; i < 8; ++i) pmu[i] = 0;
        for (int i = 0; i < 16; ++i) xray[i] = 0;
        for (int i = 0; i < 24; ++i) xray24[i] = 0;
        hcPhase = 0u;
        cachedXScale = 1.0f;
        mbSeq = 0u;
        sparseLayers = 0u;
        curLayerIdx = 0u;
        curFbufScale = 0u;

        LocalTensor<uint8_t> l1(TPosition::A1, 0, 992u * 1024u);
        LocalTensor<uint8_t> l0a(TPosition::A2, 0, 65536u);
        LocalTensor<uint8_t> l0b(TPosition::B2, 0, 65536u);
        LocalTensor<uint8_t> l0c(TPosition::CO1, 0, 131072u);
        LocalTensor<uint8_t> ub(TPosition::VECCALC, 0, 128u * 1024u);
        rawUb = ub;
        bBufL1.bytes = l1;
        bLoBufL1.bytes = l1[840u * 1024u];
        aBufL1.bytes = l1[904u * 1024u];
        sDiv16BufL1.bytes = l1[968u * 1024u];
        sUnitBufL1.bytes = l1[970u * 1024u];
        sDiv512BufL1.bytes = l1[972u * 1024u];
        sDiv1024BufL1.bytes = l1[974u * 1024u];
        outBufL1.bytes = l1[976u * 1024u];
        aBufL0.bytes = l0a;
        bBufL0.bytes = l0b;
        cBufL0.bytes = l0c;
        partialUb.bytes = ub;
        smUb.bytes = ub[16u * 1024u];
        workUb.bytes = ub[48u * 1024u];
        hUb.bytes = ub[80u * 1024u];
        auxUb.bytes = ub[112u * 1024u];

        bL1     = bBufL1.Get<int8_t>();
        bL1Half = bBufL1.Get<half>();
        bL1I16  = bBufL1.Get<int16_t>();
        bL1U8   = bBufL1.Get<uint8_t>();
        bLoL1   = bLoBufL1.Get<int8_t>();
        aL1     = aBufL1.Get<int8_t>();
        aL0     = aBufL0.Get<int8_t>();
        bL0     = bBufL0.Get<int8_t>();
        cL0     = cBufL0.Get<int32_t>();
        sDiv16  = sDiv16BufL1.Get<uint64_t>();
        sUnit    = sUnitBufL1.Get<uint64_t>();
        sDiv512  = sDiv512BufL1.Get<uint64_t>();
        sDiv1024 = sDiv1024BufL1.Get<uint64_t>();
        outL1   = outBufL1.Get<half>();

        partialH = partialUb.Get<half>();
        partialF = partialUb.Get<float>();
        smH      = smUb.Get<half>();
        smF      = smUb.Get<float>();
        workF    = workUb.Get<float>();
        hF       = hUb.Get<float>();
        auxF     = auxUb.Get<float>();

        acc      = auxF[2048];
        tmp      = auxF[2304];
        cmdHdr   = auxUb.Get<int32_t>()[2816];
        layerCmd = auxUb.Get<int32_t>()[2848];
        ropeCos  = auxF[2912];
        ropeSin  = auxF[2944];

        gSt.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(state_gm), STATE_MAX_FLOATS);
        gStI8.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(state_gm), STATE_MAX_FLOATS * 4ULL);
        gStH.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(state_gm), STATE_MAX_FLOATS * 2ULL);

        LocalTensor<uint32_t> u32 = workUb.Get<uint32_t>();
        LocalTensor<uint64_t> u64 = workUb.Get<uint64_t>();
        for (uint32_t i = 0; i < 256u; ++i) { u32.SetValue(2u * i, 0x3D800000u); u32.SetValue(2u * i + 1u, 0u); }
        PipeBarrier<PIPE_ALL>();
        UploadPanel(sDiv16, u64, 64u);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < 256u; ++i) { u32.SetValue(2u * i, 0x3F800000u); u32.SetValue(2u * i + 1u, 0u); }
        PipeBarrier<PIPE_ALL>();
        UploadPanel(sUnit, u64, 64u);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < 256u; ++i) { u32.SetValue(2u * i, 0x3B000000u); u32.SetValue(2u * i + 1u, 0u); }
        PipeBarrier<PIPE_ALL>();
        UploadPanel(sDiv512, u64, 64u);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < 256u; ++i) { u32.SetValue(2u * i, 0x3A800000u); u32.SetValue(2u * i + 1u, 0u); }
        PipeBarrier<PIPE_ALL>();
        UploadPanel(sDiv1024, u64, 64u);
        PipeBarrier<PIPE_ALL>();

        GlobalTensor<int32_t> gCmd; gCmd.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cmd_gm), 4096u);
        DataCopy(cmdHdr, gCmd[0], 32u);
        PipeBarrier<PIPE_ALL>();
        if (cmdHdr.GetValue(31) != 0) return; // batch inputs live in state; rollback has no X
        GlobalTensor<float> gX; gX.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x_in), 11264u);
        DataCopy(hF, gX[0], 8192u);
        DataCopy(ropeCos, gX[8192], 32u);
        DataCopy(ropeSin, gX[8224], 32u);
        PipeBarrier<PIPE_ALL>();

        if (static_cast<uint32_t>(cmdHdr.GetValue(3)) & 2u) {
            DataCopy(workF[0], gX[8256], 2048u);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gSt[SCR_PLE_E], workF[0], 2048u);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // === V49B Raw CCE dav-l300 Direct Hardware Helpers ===
    // Eliminates AscendC Fixpipe L0C->L1->UB bounce (-224 MB/tok MTE1), per-span MOV_L1_TO_FB+BAR.F,
    // and 28-branch AscendC::DataCopy / 6-branch AscendC::LoadData dispatch ladders inside hot loops.
    __aicore__ inline void LoadFbufOnce(const LocalTensor<uint64_t>& scaleL1) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        uint32_t tag = static_cast<uint32_t>(scaleL1.GetPhyAddr());
        if (curFbufScale == tag) return;
        curFbufScale = tag;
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

    __aicore__ inline void FixL0cToUb_Direct(const LocalTensor<half>& dstUb, const LocalTensor<int32_t>& srcL0c, uint16_t mSize = 16u) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        copy_matrix_cc_to_ub(
            reinterpret_cast<__ubuf__ half*>(dstUb.GetPhyAddr()),
            reinterpret_cast<__cc__ int32_t*>(srcL0c.GetPhyAddr()),
            0, 256u, mSize, 256u, 16u, 0, 0,
            10ULL /* QuantMode_t::VDEQF16 */, 0, false, true /* nz2ndEn */,
            0ULL, 0, false, false, 0, false, false, false, false);
#endif
    }

    __aicore__ inline void FixL0cToUb_F16(__ubuf__ half* dstUb, uint32_t srcL0cElems = 0u, uint16_t mSize = 16u) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(
            dstUb,
            reinterpret_cast<__cc__ half*>(cL0.GetPhyAddr()) + srcL0cElems,
            0, 256u, mSize, 256u, 16u, 0, 0,
            0ULL, 0, false, true,
            0ULL, 0, false, false, 0, false, false, false, false);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
#endif
    }

    __aicore__ inline void FixL0cToUb_F16_N1024(__ubuf__ half* dstUb, uint32_t srcL0cElems = 0u, uint16_t mSize = 16u) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        set_fpc(0ULL);
        copy_matrix_cc_to_ub(
            dstUb,
            reinterpret_cast<__cc__ half*>(cL0.GetPhyAddr()) + srcL0cElems,
            0, 1024u, mSize, 1024u, 16u, 0, 0,
            0ULL, 0, false, true,
            0ULL, 0, false, false, 0, false, false, false, false);
        set_flag(PIPE_FIX, PIPE_V, EVENT_ID0); wait_flag(PIPE_FIX, PIPE_V, EVENT_ID0);
        SetFlag<HardEvent::V_MTE1>(7); WaitFlag<HardEvent::V_MTE1>(7);
#endif
    }

    __aicore__ static inline uint32_t w3SOff(uint32_t spMod3) {
        // Strictly avoids cmdHdr/layerCmd/ropeCos/ropeSin at UB[125,952..126,592), 256B-aligned:
        // slot 0: [122,880..124,928), slot 1: [126,720..128,768), slot 2: [128,768..130,816)
        return (spMod3 == 0u) ? 122880u : (126720u + (spMod3 - 1u) * 2048u);
    }
    __aicore__ inline __ubuf__ uint8_t* w3Ub8(uint32_t off) const {
        return reinterpret_cast<__ubuf__ uint8_t*>(rawUb[off].GetPhyAddr());
    }
    __aicore__ inline __ubuf__ half* w3UbH(uint32_t off) const {
        return reinterpret_cast<__ubuf__ half*>(rawUb[off].GetPhyAddr());
    }
    __aicore__ inline __ubuf__ float* w3UbF(uint32_t off) const {
        return reinterpret_cast<__ubuf__ float*>(rawUb[off].GetPhyAddr());
    }
    template <HardEvent Ev> __aicore__ inline void w3SetEv3(uint32_t id) {
        if (id == 0u) SetFlag<Ev>(0);
        else if (id == 1u) SetFlag<Ev>(1);
        else SetFlag<Ev>(2);
    }
    template <HardEvent Ev> __aicore__ inline void w3WaitEv3(uint32_t id) {
        if (id == 0u) WaitFlag<Ev>(0);
        else if (id == 1u) WaitFlag<Ev>(1);
        else WaitFlag<Ev>(2);
    }
    __aicore__ inline void ComputeGsum16IntoUb(__ubuf__ uint8_t* qRow, uint32_t nGrps, __ubuf__ half* dstH) {
        // Scratch: rawUb[8K..12K) half, rawUb[12K..20K) float, rawUb[4K..5K) sums float, rawUb[5K..5.25K) packed float
        LocalTensor<int8_t> qT = rawUb[0].ReinterpretCast<int8_t>();
        LocalTensor<half>   hT = rawUb[8192].ReinterpretCast<half>();
        LocalTensor<float>  fT = rawUb[12288].ReinterpretCast<float>();
        uint32_t nElem = nGrps * 128u;
        // Copy qRow to rawUb[0] if not already there
        if (reinterpret_cast<uintptr_t>(qRow) != reinterpret_cast<uintptr_t>(w3Ub8(0u))) {
            __ubuf__ int32_t* s32 = reinterpret_cast<__ubuf__ int32_t*>(qRow);
            __ubuf__ int32_t* d32 = reinterpret_cast<__ubuf__ int32_t*>(w3Ub8(0u));
            __VEC_SCOPE__ {
                uint32_t c64 = 64u; Reg::MaskReg m64 = Reg::UpdateMask<int32_t>(c64);
                Reg::RegTensor<int32_t> vv;
                #pragma nounroll
                for (uint32_t i = 0u; i < (nElem >> 2u); i += 64u) {
                    Reg::LoadAlign(vv, s32 + i); Reg::StoreAlign(d32 + i, vv, m64);
                }
            }
            PipeBarrier<PIPE_V>();
        }
        Cast(hT, qT, RoundMode::CAST_NONE, static_cast<int32_t>(nElem));
        PipeBarrier<PIPE_V>();
        Cast(fT, hT, RoundMode::CAST_NONE, static_cast<int32_t>(nElem));
        PipeBarrier<PIPE_V>();
        __ubuf__ float* fIn  = w3UbF(12288u);
        __ubuf__ float* fTmp = w3UbF(4096u);
        __VEC_SCOPE__ {
            uint32_t c64 = 64u, c1 = 1u;
            Reg::MaskReg m64 = Reg::UpdateMask<float>(c64), m1 = Reg::UpdateMask<float>(c1);
            Reg::RegTensor<float> v0, v1, sm;
            #pragma nounroll
            for (uint32_t g = 0u; g < nGrps; ++g) {
                Reg::LoadAlign(v0, fIn + g * 128u);
                Reg::LoadAlign(v1, fIn + g * 128u + 64u);
                Reg::Add(v0, v0, v1, m64);
                Reg::Reduce<Reg::ReduceType::SUM>(sm, v0, m64);
                Reg::Muls(sm, sm, 0.0625f, m1);
                Reg::StoreAlign(fTmp + g * 8u, sm, m1);
            }
        }
        PipeBarrier<PIPE_ALL>();
        LocalTensor<float> pf = rawUb[5120].ReinterpretCast<float>();
        LocalTensor<float> tf = rawUb[4096].ReinterpretCast<float>();
        for (uint32_t g = 0u; g < nGrps; ++g) pf.SetValue(g, tf.GetValue(g * 8u));
        PipeBarrier<PIPE_ALL>();
        LocalTensor<half> ph = rawUb[5632].ReinterpretCast<half>();
        Cast(ph, pf, RoundMode::CAST_RINT, static_cast<int32_t>(nGrps < 16u ? 16u : nGrps));
        PipeBarrier<PIPE_ALL>();
        for (uint32_t g = 0u; g < nGrps; ++g) dstH[g] = ph.GetValue(g);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void LoadL1ToL0B_32K(const LocalTensor<int8_t>& dstL0b, const LocalTensor<int8_t>& srcL1) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        load_cbuf_to_cb(
            reinterpret_cast<__cb__ uint8_t*>(dstL0b.GetPhyAddr()),
            reinterpret_cast<__cbuf__ uint8_t*>(srcL1.GetPhyAddr()),
            0, 64, 1, 0, 0, inc);
#endif
    }

    template <typename T1, typename T2>
    __aicore__ inline void CopyL1ToUb_Fast(const LocalTensor<T1>& dstUb, const LocalTensor<T2>& srcL1, uint16_t blockLen32B) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        if (blockLen32B == 1024u) {
            copy_cbuf_to_ubuf(
                reinterpret_cast<__ubuf__ void*>(dstUb.GetPhyAddr()),
                reinterpret_cast<__cbuf__ void*>(srcL1.GetPhyAddr()),
                0, 2, 512u, 0, 0);
        } else {
            copy_cbuf_to_ubuf(
                reinterpret_cast<__ubuf__ void*>(dstUb.GetPhyAddr()),
                reinterpret_cast<__cbuf__ void*>(srcL1.GetPhyAddr()),
                0, 1, blockLen32B, 0, 0);
        }
#endif
    }

    __aicore__ inline void CopyL1ToUb_AW4_SM(const LocalTensor<half>& dstUb, const LocalTensor<int8_t>& srcL1) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        // Canonical AW4_B128 chunk: S[s] (2048 B) + 2048 B gap (= 4096 B pitch) -> M[s] (2048 B).
        copy_cbuf_to_ubuf(
            reinterpret_cast<__ubuf__ void*>(dstUb.GetPhyAddr()),
            reinterpret_cast<__cbuf__ void*>(srcL1.GetPhyAddr()),
            0, 2u, 64u, 64u, 0u);
#endif
    }

    __aicore__ inline void CopyGmToL1_Fast(const LocalTensor<int8_t>& dstL1, GM_ADDR srcGm, uint32_t burstBytes) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        if (burstBytes == 132096u || burstBytes == 135168u || burstBytes == 139264u || burstBytes == 102400u) {
            // Sixteen equal bursts: 258 W8-G256, 264 SymW4-B128, 272 AW4-B128, or 200 W3-G128 blocks each.
            copy_gm_to_cbuf(
                reinterpret_cast<__cbuf__ void*>(dstL1.GetPhyAddr()),
                reinterpret_cast<__gm__ void*>(srcGm),
                0, 16u, static_cast<uint16_t>(burstBytes / 512u), 0, 0, PAD_NONE);
        } else {
            // State panels are 32 B aligned. Split complete 32 KiB bursts
            // from any remaining blocks, including odd multiples of 32 KiB.
            auto *dst = reinterpret_cast<__cbuf__ uint8_t*>(dstL1.GetPhyAddr());
            const uint32_t bulk = burstBytes & ~32767u;
            if (bulk) copy_gm_to_cbuf(dst, srcGm, 0, static_cast<uint16_t>(bulk >> 15u), 1024u, 0, 0, PAD_NONE);
            if (bulk != burstBytes) copy_gm_to_cbuf(dst + bulk, srcGm + bulk, 0, 1u,
                static_cast<uint16_t>((burstBytes - bulk) >> 5u), 0, 0, PAD_NONE);
        }
#endif
    }

    __aicore__ inline void VecSigmoid(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> scratch, int32_t n) {
        Maxs(scratch, src, -40.0f, n);
        PipeBarrier<PIPE_V>();
        Mins(scratch, scratch, 40.0f, n);
        PipeBarrier<PIPE_V>();
        Muls(scratch, scratch, -1.0f, n);
        PipeBarrier<PIPE_V>();
        Exp(scratch, scratch, n);
        PipeBarrier<PIPE_V>();
        Adds(scratch, scratch, 1.0f, n);
        PipeBarrier<PIPE_V>();
        Reciprocal(dst, scratch, n);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void VecSilu(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> scratch, int32_t n) {
        VecSigmoid(scratch, src, scratch, n);
        Mul(dst, src, scratch, n);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline float ScalarSigmoid(float v) {
        if (v < -40.0f) return 0.0f;
        if (v > 40.0f) return 1.0f;
        auxF.SetValue(3008, -v);
        PipeBarrier<PIPE_ALL>();
        Exp(auxF[3016], auxF[3008], 8);
        PipeBarrier<PIPE_ALL>();
        return 1.0f / (1.0f + auxF.GetValue(3016));
    }

    // Preserve CANN 9.3's FP32 reduction tree but not the implicit scalar
    // accumulator export: all callers consume dst, never GetAccVal().
    __aicore__ inline void ReduceToUb(LocalTensor<float> dst, LocalTensor<float> src,
                                      LocalTensor<float> work, uint32_t count) {
        auto d = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
        auto x = reinterpret_cast<__ubuf__ float*>(src.GetPhyAddr());
        auto tmp = reinterpret_cast<__ubuf__ float*>(work.GetPhyAddr());
        if (count <= 64u) ReduceSumCounterMode<float, 1>(d, x, tmp, count, 8);
        else if (count <= 4096u) ReduceSumCounterMode<float, 2>(d, x, tmp, count, 8);
        else ReduceSumCounterMode<float, 3>(d, x, tmp, count, 8);
    }

    __aicore__ __attribute__((noinline)) void RmsNormInUb(LocalTensor<float> dst, LocalTensor<float> x, LocalTensor<float> w,
                                                          LocalTensor<float> scr, int32_t n) {
        Mul(scr, x, x, n);
        PipeBarrier<PIPE_V>();
        ReduceToUb(auxF[3008], scr, scr[n], n);
        PipeBarrier<PIPE_ALL>();
        float mean = auxF.GetValue(3008) / static_cast<float>(n);
        auxF.SetValue(3008, mean + 1e-6f);
        PipeBarrier<PIPE_ALL>();
        Sqrt(auxF[3016], auxF[3008], 8);
        PipeBarrier<PIPE_ALL>();
        float inv = 1.0f / auxF.GetValue(3016);
        Muls(dst, x, inv, n);
        PipeBarrier<PIPE_V>();
        Mul(dst, dst, w, n);
        PipeBarrier<PIPE_V>();
    }
