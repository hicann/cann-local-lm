// Private modular unit included by pf70_maleoon_cl.h — do not include directly.

// Minimal OpenCL API table for Maleoon 916 GPU GDN engine (zero <CL/cl.h> header dependency).
struct GdnClApi {
    Mem (*clCreateBuffer)(Context,u64,size_t,void*,int*)=nullptr;
    int (*clEnqueueWriteBuffer)(Queue,Mem,u32,size_t,size_t,const void*,u32,const Event*,Event*)=nullptr;
    int (*clEnqueueReadBuffer)(Queue,Mem,u32,size_t,size_t,void*,u32,const Event*,Event*)=nullptr;
    int (*clSetKernelArg)(Kernel,u32,size_t,const void*)=nullptr;
    int (*clEnqueueNDRangeKernel)(Queue,Kernel,u32,const size_t*,const size_t*,const size_t*,u32,const Event*,Event*)=nullptr;
    int (*clFlush)(Queue)=nullptr;
    int (*clFinish)(Queue)=nullptr;
    int (*clReleaseMemObject)(Mem)=nullptr;
};

struct GdnGpuEngine {
    static constexpr u32 kMaxGpuG = 4u;       // up to 16 V-heads (8 K-pairs) on Maleoon 916!
    static constexpr u32 kMaxStrip = 3072u;   // supports tapered 2-strip [2560,1536] / [2816,1280] / [3072,1024]!
    static constexpr u32 kMaxPairs = kMaxGpuG * 2u;
    static constexpr u32 kMaxHeads = kMaxGpuG * 4u;
    static constexpr u32 kMaxChunks = kMaxStrip / 128u; // CHUNK = 128!

    GdnClApi api{};
    Kernel kConv=nullptr, kRingSave=nullptr, kKkQk=nullptr, kSolve=nullptr;
    Kernel kWu=nullptr, kRecurA=nullptr, kRecurBC=nullptr, kGate=nullptr, kPeak=nullptr;
    Mem qBuf=nullptr, kBuf=nullptr, vBuf=nullptr, kkBuf=nullptr, qkBuf=nullptr;
    Mem rBuf=nullptr, qkmBuf=nullptr, aBuf=nullptr, tBuf=nullptr, wBuf=nullptr, uBuf=nullptr, paramBuf=nullptr;
    Mem effBuf=nullptr, qsBuf=nullptr;
    Mem stateBuf=nullptr, ringBuf=nullptr, convWBuf=nullptr, ssmABuf=nullptr, ssmBBuf=nullptr, normWBuf=nullptr, peakBuf=nullptr;
    uint16_t hostState[kMaxHeads * 128u * 128u]{};
    float hostRing[3u * 8192u]{};
    bool ready=false;

    bool init(const GdnClApi &a, Context ctx,
              Kernel conv, Kernel ringSave, Kernel kkQk, Kernel solve,
              Kernel wu, Kernel recurA, Kernel recurBC, Kernel gate, Kernel peak) {
        api = a;
        kConv = conv; kRingSave = ringSave; kKkQk = kkQk; kSolve = solve;
        kWu = wu; kRecurA = recurA; kRecurBC = recurBC; kGate = gate; kPeak = peak;
        if (!api.clCreateBuffer || !api.clEnqueueWriteBuffer || !api.clEnqueueReadBuffer ||
            !api.clSetKernelArg || !api.clEnqueueNDRangeKernel || !api.clFinish || !api.clReleaseMemObject ||
            !kConv || !kRingSave || !kKkQk || !kSolve || !kWu || !kRecurA || !kRecurBC || !kGate || !kPeak) return false;
        constexpr u64 RW = 1ULL; // CL_MEM_READ_WRITE
        auto mk = [&](size_t bytes) -> Mem {
            int err = 0;
            Mem m = api.clCreateBuffer(ctx, RW, bytes, nullptr, &err);
            return err == 0 ? m : nullptr;
        };
        qBuf     = mk(size_t(kMaxPairs) * kMaxStrip * 128ULL * 2ULL);
        kBuf     = mk(size_t(kMaxPairs) * kMaxStrip * 128ULL * 2ULL);
        vBuf     = mk(size_t(kMaxHeads) * kMaxStrip * 128ULL * 2ULL);
        kkBuf    = mk(size_t(kMaxPairs) * kMaxChunks * 16384ULL * 2ULL);
        qkBuf    = mk(size_t(kMaxPairs) * kMaxChunks * 16384ULL * 2ULL);
        rBuf     = mk(size_t(kMaxHeads) * kMaxChunks * 16384ULL * 2ULL);
        qkmBuf   = mk(size_t(kMaxHeads) * kMaxChunks * 16384ULL * 2ULL);
        aBuf     = mk(size_t(kMaxHeads) * kMaxChunks * 16384ULL * 2ULL);
        tBuf     = mk(size_t(kMaxHeads) * kMaxChunks * 4096ULL * 2ULL);
        wBuf     = mk(size_t(kMaxHeads) * kMaxStrip * 128ULL * 2ULL);
        uBuf     = mk(size_t(kMaxHeads) * kMaxStrip * 128ULL * 2ULL);
        paramBuf = mk(size_t(kMaxHeads) * kMaxChunks * 512ULL * 4ULL);
        effBuf   = mk(size_t(kMaxHeads) * 16384ULL * 2ULL);
        qsBuf    = mk(size_t(kMaxHeads) * 16384ULL * 2ULL);
        stateBuf = mk(size_t(kMaxHeads) * 16384ULL * 2ULL);
        ringBuf  = mk(3ULL * 8192ULL * 4ULL);
        convWBuf = mk(4ULL * 8192ULL * 4ULL);
        ssmABuf  = mk(32ULL * 4ULL);
        ssmBBuf  = mk(32ULL * 4ULL);
        normWBuf = mk(128ULL * 4ULL);
        peakBuf  = mk(size_t(kMaxHeads) * kMaxStrip * 4ULL);
        ready = qBuf && kBuf && vBuf && kkBuf && qkBuf && rBuf && qkmBuf && aBuf && tBuf &&
                wBuf && uBuf && paramBuf && effBuf && qsBuf && stateBuf && ringBuf &&
                convWBuf && ssmABuf && ssmBBuf && normWBuf && peakBuf;
        if (!ready) release();
        return ready;
    }

    void release() {
        auto rel = [&](Mem &m) { if (m && api.clReleaseMemObject) { (void)api.clReleaseMemObject(m); m = nullptr; } };
        rel(qBuf); rel(kBuf); rel(vBuf); rel(kkBuf); rel(qkBuf); rel(rBuf); rel(qkmBuf); rel(aBuf); rel(tBuf);
        rel(wBuf); rel(uBuf); rel(paramBuf); rel(effBuf); rel(qsBuf); rel(stateBuf); rel(ringBuf);
        rel(convWBuf); rel(ssmABuf); rel(ssmBBuf); rel(normWBuf); rel(peakBuf);
        ready = false;
    }

    static void unpackZnToNd(const uint16_t *zn, uint16_t *nd) noexcept {
#if PF70_CL_HAS_NEON
        for (u32 kb = 0; kb < 8u; ++kb) {
            for (u32 vb = 0; vb < 8u; ++vb) {
                const uint16_t *blk = zn + (kb * 8u + vb) * 256u;
                for (u32 vi0 = 0; vi0 < 16u; vi0 += 4u) {
                    for (u32 ki0 = 0; ki0 < 16u; ki0 += 4u) {
                        uint16x4_t r0 = vld1_u16(blk + (vi0 + 0u) * 16u + ki0);
                        uint16x4_t r1 = vld1_u16(blk + (vi0 + 1u) * 16u + ki0);
                        uint16x4_t r2 = vld1_u16(blk + (vi0 + 2u) * 16u + ki0);
                        uint16x4_t r3 = vld1_u16(blk + (vi0 + 3u) * 16u + ki0);
                        uint16x4_t t0 = vtrn1_u16(r0, r1), t1 = vtrn2_u16(r0, r1);
                        uint16x4_t t2 = vtrn1_u16(r2, r3), t3 = vtrn2_u16(r2, r3);
                        uint16x4_t c0 = vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2)));
                        uint16x4_t c1 = vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3)));
                        uint16x4_t c2 = vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2)));
                        uint16x4_t c3 = vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3)));
                        const u32 kBase = kb * 16u + ki0, vBase = vb * 16u + vi0;
                        vst1_u16(nd + (kBase + 0u) * 128u + vBase, c0);
                        vst1_u16(nd + (kBase + 1u) * 128u + vBase, c1);
                        vst1_u16(nd + (kBase + 2u) * 128u + vBase, c2);
                        vst1_u16(nd + (kBase + 3u) * 128u + vBase, c3);
                    }
                }
            }
        }
#else
        for (u32 kb = 0; kb < 8u; ++kb)
            for (u32 vb = 0; vb < 8u; ++vb) {
                const uint16_t *blk = zn + (kb * 8u + vb) * 256u;
                for (u32 v0 = 0; v0 < 16u; ++v0)
                    for (u32 k0 = 0; k0 < 16u; ++k0)
                        nd[(kb * 16u + k0) * 128u + (vb * 16u + v0)] = blk[v0 * 16u + k0];
            }
#endif
    }
    static void packNdToZn(const uint16_t *nd, uint16_t *zn) noexcept {
#if PF70_CL_HAS_NEON
        for (u32 kb = 0; kb < 8u; ++kb) {
            for (u32 vb = 0; vb < 8u; ++vb) {
                uint16_t *blk = zn + (kb * 8u + vb) * 256u;
                for (u32 vi0 = 0; vi0 < 16u; vi0 += 4u) {
                    for (u32 ki0 = 0; ki0 < 16u; ki0 += 4u) {
                        const u32 kBase = kb * 16u + ki0, vBase = vb * 16u + vi0;
                        uint16x4_t r0 = vld1_u16(nd + (kBase + 0u) * 128u + vBase);
                        uint16x4_t r1 = vld1_u16(nd + (kBase + 1u) * 128u + vBase);
                        uint16x4_t r2 = vld1_u16(nd + (kBase + 2u) * 128u + vBase);
                        uint16x4_t r3 = vld1_u16(nd + (kBase + 3u) * 128u + vBase);
                        uint16x4_t t0 = vtrn1_u16(r0, r1), t1 = vtrn2_u16(r0, r1);
                        uint16x4_t t2 = vtrn1_u16(r2, r3), t3 = vtrn2_u16(r2, r3);
                        uint16x4_t c0 = vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2)));
                        uint16x4_t c1 = vreinterpret_u16_u32(vtrn1_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3)));
                        uint16x4_t c2 = vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t0), vreinterpret_u32_u16(t2)));
                        uint16x4_t c3 = vreinterpret_u16_u32(vtrn2_u32(vreinterpret_u32_u16(t1), vreinterpret_u32_u16(t3)));
                        vst1_u16(blk + (vi0 + 0u) * 16u + ki0, c0);
                        vst1_u16(blk + (vi0 + 1u) * 16u + ki0, c1);
                        vst1_u16(blk + (vi0 + 2u) * 16u + ki0, c2);
                        vst1_u16(blk + (vi0 + 3u) * 16u + ki0, c3);
                    }
                }
            }
        }
#else
        for (u32 kb = 0; kb < 8u; ++kb)
            for (u32 vb = 0; vb < 8u; ++vb) {
                uint16_t *blk = zn + (kb * 8u + vb) * 256u;
                for (u32 v0 = 0; v0 < 16u; ++v0)
                    for (u32 k0 = 0; k0 < 16u; ++k0)
                        blk[v0 * 16u + k0] = nd[(kb * 16u + k0) * 128u + (vb * 16u + v0)];
            }
#endif
    }

    // Upload layer constants + initial State S & convRing non-blockingly (CL_FALSE + clFlush!).
    void prepareLayer(Queue q, u32 gLo, u32 kGpuG, u32 origin, u32 layer, u32 capacity,
                      const uint8_t *layerBank, const uint8_t *pdState, bool w3Trunk = false, bool aw4Attn = false) {
        require(ready && kGpuG >= 1u && kGpuG <= kMaxGpuG && gLo + kGpuG <= 8u);
        const u32 nPairs = kGpuG * 2u, nHeads = kGpuG * 4u;
        const size_t expertBytes = w3Trunk ? 1277952ULL : 1622016ULL;
        const size_t w4Ch = aw4Attn ? 139264ULL : 135168ULL;
        const uint8_t *ssmPtr = layerBank + size_t(capacity) * expertBytes +
                                128ULL * w4Ch + 92ULL * 132096ULL + 204800ULL;
        const float *ssmA    = reinterpret_cast<const float*>(ssmPtr + 0);
        const float *ssmBias = reinterpret_cast<const float*>(ssmPtr + 128);
        const float *convW   = reinterpret_cast<const float*>(ssmPtr + 256);
        const float *normW   = reinterpret_cast<const float*>(ssmPtr + 256 + 131072);

        require(!api.clEnqueueWriteBuffer(q, convWBuf, 0u, 0, 4ULL * 8192ULL * 4ULL, convW, 0, nullptr, nullptr), Error::Visibility);
        require(!api.clEnqueueWriteBuffer(q, ssmABuf,  0u, 0, 32ULL * 4ULL, ssmA, 0, nullptr, nullptr), Error::Visibility);
        require(!api.clEnqueueWriteBuffer(q, ssmBBuf,  0u, 0, 32ULL * 4ULL, ssmBias, 0, nullptr, nullptr), Error::Visibility);
        require(!api.clEnqueueWriteBuffer(q, normWBuf, 0u, 0, 128ULL * 4ULL, normW, 0, nullptr, nullptr), Error::Visibility);

        const u32 gdnIdx = layer - layer / 4u;
        const uint8_t *hist = pdState + size_t(gdnIdx) * 548864ULL * 4ULL;
        const float *srcRing = reinterpret_cast<const float*>(hist);
        const uint16_t *srcZn = reinterpret_cast<const uint16_t*>(hist + 24576ULL * 4ULL);

        if (origin == 0u) {
            std::memset(hostRing, 0, sizeof(hostRing));
            std::memset(hostState, 0, size_t(nHeads) * 128ULL * 128ULL * 2ULL);
        } else {
            std::memcpy(hostRing, srcRing, sizeof(hostRing));
            for (u32 hIdx = 0; hIdx < nHeads; ++hIdx) {
                const u32 hiHalf = (hIdx >= nPairs) ? 1u : 0u;
                const u32 pIdx   = hiHalf ? (hIdx - nPairs) : hIdx;
                const u32 hv     = gLo * 2u + pIdx + hiHalf * 16u;
                unpackZnToNd(srcZn + size_t(hv) * 16384ULL, hostState + size_t(hIdx) * 16384ULL);
            }
        }
        require(!api.clEnqueueWriteBuffer(q, ringBuf,  0u, 0, sizeof(hostRing), hostRing, 0, nullptr, nullptr), Error::Visibility);
        require(!api.clEnqueueWriteBuffer(q, stateBuf, 0u, 0, size_t(nHeads) * 16384ULL * 2ULL, hostState, 0, nullptr, nullptr), Error::Visibility);
        if (api.clFlush) (void)api.clFlush(q);
    }

    // Enqueue CHUNK=128 GPU GDN kernels asynchronously for [curStart, curStart + sValid) and flush!
    // Optional stageMs[6] (if non-null) finishes after each stage for per-kernel profiling.
    void enqueueStrip(Queue q, Mem workBuf, u32 gLo, u32 kGpuG, u32 curStart, u32 sValid, u32 globalOrigin,
                      u64 (*nowNsFn)() = nullptr, double *stageMs = nullptr) {
        require(ready && workBuf && kGpuG >= 1u && kGpuG <= kMaxGpuG && sValid > 0u && sValid <= kMaxStrip);
        const u32 nPairs  = kGpuG * 2u;
        const u32 nHeads  = kGpuG * 4u;
        const u32 nChunks = (sValid + 127u) / 128u;
        const u32 nPad128 = nChunks * 128u;
        const u32 totalHC = nHeads * nChunks;
        u64 tPrev = (nowNsFn && stageMs) ? nowNsFn() : 0ULL;
        auto mark = [&](int idx) {
            if (nowNsFn && stageMs) {
                require(!api.clFinish(q), Error::Visibility);
                u64 tNow = nowNsFn();
                stageMs[idx] += double(tNow - tPrev) * 1.e-6;
                tPrev = tNow;
            }
        };

        // 1) Conv1d + SiLU + Q/K L2Norm
        {
            bool ok = !api.clSetKernelArg(kConv, 0, sizeof(workBuf), &workBuf) &&
                      !api.clSetKernelArg(kConv, 1, sizeof(ringBuf), &ringBuf) &&
                      !api.clSetKernelArg(kConv, 2, sizeof(convWBuf), &convWBuf) &&
                      !api.clSetKernelArg(kConv, 3, sizeof(qBuf), &qBuf) &&
                      !api.clSetKernelArg(kConv, 4, sizeof(kBuf), &kBuf) &&
                      !api.clSetKernelArg(kConv, 5, sizeof(vBuf), &vBuf) &&
                      !api.clSetKernelArg(kConv, 6, sizeof(gLo), &gLo) &&
                      !api.clSetKernelArg(kConv, 7, sizeof(nPairs), &nPairs) &&
                      !api.clSetKernelArg(kConv, 8, sizeof(curStart), &curStart) &&
                      !api.clSetKernelArg(kConv, 9, sizeof(sValid), &sValid) &&
                      !api.clSetKernelArg(kConv, 10, sizeof(nPad128), &nPad128) &&
                      !api.clSetKernelArg(kConv, 11, sizeof(globalOrigin), &globalOrigin);
            size_t g[3] = {32, nPad128 >> 2, 4u * nPairs}, l[3] = {32, 1, 1};
            ok = ok && !api.clEnqueueNDRangeKernel(q, kConv, 3, nullptr, g, l, 0, nullptr, nullptr);
            require(ok, Error::Visibility);
        }
        // 1b) Save last min(3, sValid) rows to convRing
        {
            bool ok = !api.clSetKernelArg(kRingSave, 0, sizeof(workBuf), &workBuf) &&
                      !api.clSetKernelArg(kRingSave, 1, sizeof(ringBuf), &ringBuf) &&
                      !api.clSetKernelArg(kRingSave, 2, sizeof(gLo), &gLo) &&
                      !api.clSetKernelArg(kRingSave, 3, sizeof(kGpuG), &kGpuG) &&
                      !api.clSetKernelArg(kRingSave, 4, sizeof(curStart), &curStart) &&
                      !api.clSetKernelArg(kRingSave, 5, sizeof(sValid), &sValid) &&
                      !api.clSetKernelArg(kRingSave, 6, sizeof(globalOrigin), &globalOrigin);
            size_t g[3] = {64, 3, 4u * kGpuG}, l[3] = {64, 1, 1};
            ok = ok && !api.clEnqueueNDRangeKernel(q, kRingSave, 3, nullptr, g, l, 0, nullptr, nullptr);
            require(ok, Error::Visibility);
            mark(0);
        }
        // 2) KK & QK GEMM (CHUNK=128, mode=0, zero-__local 4x4 native half4 -> half!)
        {
            const u32 mode0 = 0u;
            bool ok = !api.clSetKernelArg(kKkQk, 0, sizeof(qBuf), &qBuf) &&
                      !api.clSetKernelArg(kKkQk, 1, sizeof(kBuf), &kBuf) &&
                      !api.clSetKernelArg(kKkQk, 2, sizeof(kkBuf), &kkBuf) &&
                      !api.clSetKernelArg(kKkQk, 3, sizeof(qkBuf), &qkBuf) &&
                      !api.clSetKernelArg(kKkQk, 4, sizeof(nPairs), &nPairs) &&
                      !api.clSetKernelArg(kKkQk, 5, sizeof(nChunks), &nChunks) &&
                      !api.clSetKernelArg(kKkQk, 6, sizeof(nPad128), &nPad128) &&
                      !api.clSetKernelArg(kKkQk, 7, sizeof(mode0), &mode0);
            size_t g[3] = {16, 32, 2u * nPairs * nChunks}, l[3] = {8, 8, 1};
            ok = ok && !api.clEnqueueNDRangeKernel(q, kKkQk, 3, nullptr, g, l, 0, nullptr, nullptr);
            require(ok, Error::Visibility);
            mark(1);
        }
        // 3) Exact 128x128 Block Inversion: 8x parallel 16x16 register-resident diag solve + 16->32->64->128 merge!
        {
            bool ok = !api.clSetKernelArg(kSolve, 0, sizeof(workBuf), &workBuf) &&
                      !api.clSetKernelArg(kSolve, 1, sizeof(ssmABuf), &ssmABuf) &&
                      !api.clSetKernelArg(kSolve, 2, sizeof(ssmBBuf), &ssmBBuf) &&
                      !api.clSetKernelArg(kSolve, 3, sizeof(kkBuf), &kkBuf) &&
                      !api.clSetKernelArg(kSolve, 4, sizeof(qkBuf), &qkBuf) &&
                      !api.clSetKernelArg(kSolve, 5, sizeof(rBuf), &rBuf) &&
                      !api.clSetKernelArg(kSolve, 6, sizeof(qkmBuf), &qkmBuf) &&
                      !api.clSetKernelArg(kSolve, 7, sizeof(aBuf), &aBuf) &&
                      !api.clSetKernelArg(kSolve, 8, sizeof(paramBuf), &paramBuf) &&
                      !api.clSetKernelArg(kSolve, 9, sizeof(gLo), &gLo) &&
                      !api.clSetKernelArg(kSolve, 10, sizeof(nPairs), &nPairs) &&
                      !api.clSetKernelArg(kSolve, 11, sizeof(nChunks), &nChunks) &&
                      !api.clSetKernelArg(kSolve, 12, sizeof(curStart), &curStart) &&
                      !api.clSetKernelArg(kSolve, 13, sizeof(sValid), &sValid);
            size_t g[2] = {128, totalHC}, l[2] = {128, 1};
            ok = ok && !api.clEnqueueNDRangeKernel(q, kSolve, 2, nullptr, g, l, 0, nullptr, nullptr);
            require(ok, Error::Visibility);

            const u32 mode1 = 1u, mode2 = 2u;
            const size_t l8[3] = {8, 8, 1};
            const u32 blockSizes[3] = {16u, 32u, 64u};
            for (u32 B : blockSizes) {
                const u32 nBlk = 64u / B;
                size_t gm[3] = {(B == 16u) ? 8u : (B >> 2), (B == 16u) ? 8u : (B >> 2),
                                (B == 16u) ? totalHC : (totalHC * nBlk)};
                ok = !api.clSetKernelArg(kKkQk, 0, sizeof(rBuf), &rBuf) &&
                     !api.clSetKernelArg(kKkQk, 1, sizeof(aBuf), &aBuf) &&
                     !api.clSetKernelArg(kKkQk, 2, sizeof(tBuf), &tBuf) &&
                     !api.clSetKernelArg(kKkQk, 3, sizeof(tBuf), &tBuf) &&
                     !api.clSetKernelArg(kKkQk, 4, sizeof(totalHC), &totalHC) &&
                     !api.clSetKernelArg(kKkQk, 5, sizeof(B), &B) &&
                     !api.clSetKernelArg(kKkQk, 6, sizeof(nBlk), &nBlk) &&
                     !api.clSetKernelArg(kKkQk, 7, sizeof(mode1), &mode1) &&
                     !api.clEnqueueNDRangeKernel(q, kKkQk, 3, nullptr, gm, l8, 0, nullptr, nullptr) &&
                     !api.clSetKernelArg(kKkQk, 0, sizeof(tBuf), &tBuf) &&
                     !api.clSetKernelArg(kKkQk, 1, sizeof(rBuf), &rBuf) &&
                     !api.clSetKernelArg(kKkQk, 2, sizeof(rBuf), &rBuf) &&
                     !api.clSetKernelArg(kKkQk, 7, sizeof(mode2), &mode2) &&
                     !api.clEnqueueNDRangeKernel(q, kKkQk, 3, nullptr, gm, l8, 0, nullptr, nullptr);
                require(ok, Error::Visibility);
            }
            mark(2);
        }
        // 4) W & U lower-triangular GEMMs (CHUNK=128, zero-__local 4x4 native half4!)
        {
            bool ok = !api.clSetKernelArg(kWu, 0, sizeof(rBuf), &rBuf) &&
                      !api.clSetKernelArg(kWu, 1, sizeof(kBuf), &kBuf) &&
                      !api.clSetKernelArg(kWu, 2, sizeof(vBuf), &vBuf) &&
                      !api.clSetKernelArg(kWu, 3, sizeof(paramBuf), &paramBuf) &&
                      !api.clSetKernelArg(kWu, 4, sizeof(wBuf), &wBuf) &&
                      !api.clSetKernelArg(kWu, 5, sizeof(uBuf), &uBuf) &&
                      !api.clSetKernelArg(kWu, 6, sizeof(nPairs), &nPairs) &&
                      !api.clSetKernelArg(kWu, 7, sizeof(nChunks), &nChunks) &&
                      !api.clSetKernelArg(kWu, 8, sizeof(nPad128), &nPad128);
            size_t g[3] = {16, 32, 2u * totalHC}, l[3] = {8, 8, 1};
            ok = ok && !api.clEnqueueNDRangeKernel(q, kWu, 3, nullptr, g, l, 0, nullptr, nullptr);
            require(ok, Error::Visibility);
            mark(3);
        }
        // 5) CHUNK=128 ZERO-__local NATIVE half4 WY recurrence (ONLY 32 chunks/4K = HALF launches!)
        {
            bool ok = !api.clSetKernelArg(kRecurA, 0, sizeof(qBuf), &qBuf) &&
                      !api.clSetKernelArg(kRecurA, 1, sizeof(wBuf), &wBuf) &&
                      !api.clSetKernelArg(kRecurA, 2, sizeof(uBuf), &uBuf) &&
                      !api.clSetKernelArg(kRecurA, 3, sizeof(stateBuf), &stateBuf) &&
                      !api.clSetKernelArg(kRecurA, 4, sizeof(effBuf), &effBuf) &&
                      !api.clSetKernelArg(kRecurA, 5, sizeof(qsBuf), &qsBuf) &&
                      !api.clSetKernelArg(kRecurA, 6, sizeof(nPairs), &nPairs) &&
                      !api.clSetKernelArg(kRecurA, 8, sizeof(sValid), &sValid) &&
                      !api.clSetKernelArg(kRecurA, 9, sizeof(nPad128), &nPad128) &&
                      !api.clSetKernelArg(kRecurBC, 0, sizeof(kBuf), &kBuf) &&
                      !api.clSetKernelArg(kRecurBC, 1, sizeof(qkmBuf), &qkmBuf) &&
                      !api.clSetKernelArg(kRecurBC, 2, sizeof(effBuf), &effBuf) &&
                      !api.clSetKernelArg(kRecurBC, 3, sizeof(qsBuf), &qsBuf) &&
                      !api.clSetKernelArg(kRecurBC, 4, sizeof(paramBuf), &paramBuf) &&
                      !api.clSetKernelArg(kRecurBC, 5, sizeof(stateBuf), &stateBuf) &&
                      !api.clSetKernelArg(kRecurBC, 6, sizeof(workBuf), &workBuf) &&
                      !api.clSetKernelArg(kRecurBC, 7, sizeof(gLo), &gLo) &&
                      !api.clSetKernelArg(kRecurBC, 8, sizeof(nPairs), &nPairs) &&
                      !api.clSetKernelArg(kRecurBC, 9, sizeof(nChunks), &nChunks) &&
                      !api.clSetKernelArg(kRecurBC, 11, sizeof(curStart), &curStart) &&
                      !api.clSetKernelArg(kRecurBC, 12, sizeof(sValid), &sValid) &&
                      !api.clSetKernelArg(kRecurBC, 13, sizeof(nPad128), &nPad128);
            require(ok, Error::Visibility);
            size_t gA[3] = {16, 32, nHeads}, gBC[3] = {16, 32, 2u * nHeads}, l8[3] = {8, 8, 1};
            for (u32 ch = 0; ch < nChunks; ++ch) {
                ok = !api.clSetKernelArg(kRecurA, 7, sizeof(ch), &ch) &&
                     !api.clEnqueueNDRangeKernel(q, kRecurA, 3, nullptr, gA, l8, 0, nullptr, nullptr) &&
                     !api.clSetKernelArg(kRecurBC, 10, sizeof(ch), &ch) &&
                     !api.clEnqueueNDRangeKernel(q, kRecurBC, 3, nullptr, gBC, l8, 0, nullptr, nullptr);
                require(ok, Error::Visibility);
            }
            mark(4);
        }
        // 6a) In-place OutRMSNorm * sigmoid(Z) + headPeak
        {
            bool ok = !api.clSetKernelArg(kGate, 0, sizeof(workBuf), &workBuf) &&
                      !api.clSetKernelArg(kGate, 1, sizeof(workBuf), &workBuf) &&
                      !api.clSetKernelArg(kGate, 2, sizeof(normWBuf), &normWBuf) &&
                      !api.clSetKernelArg(kGate, 3, sizeof(peakBuf), &peakBuf) &&
                      !api.clSetKernelArg(kGate, 4, sizeof(gLo), &gLo) &&
                      !api.clSetKernelArg(kGate, 5, sizeof(nPairs), &nPairs) &&
                      !api.clSetKernelArg(kGate, 6, sizeof(curStart), &curStart) &&
                      !api.clSetKernelArg(kGate, 7, sizeof(sValid), &sValid);
            size_t g[3] = {32, sValid, nHeads}, l[3] = {32, 1, 1};
            ok = ok && !api.clEnqueueNDRangeKernel(q, kGate, 3, nullptr, g, l, 0, nullptr, nullptr);
            require(ok, Error::Visibility);
        }
        // 6b) Row peak reduction -> workArena + 344 MiB + 6080 KiB
        {
            bool ok = !api.clSetKernelArg(kPeak, 0, sizeof(peakBuf), &peakBuf) &&
                      !api.clSetKernelArg(kPeak, 1, sizeof(workBuf), &workBuf) &&
                      !api.clSetKernelArg(kPeak, 2, sizeof(nHeads), &nHeads) &&
                      !api.clSetKernelArg(kPeak, 3, sizeof(curStart), &curStart) &&
                      !api.clSetKernelArg(kPeak, 4, sizeof(sValid), &sValid);
            size_t g[1] = {sValid};
            ok = ok && !api.clEnqueueNDRangeKernel(q, kPeak, 1, nullptr, g, nullptr, 0, nullptr, nullptr);
            require(ok, Error::Visibility);
            mark(5);
        }
        if (api.clFlush) (void)api.clFlush(q);
    }

    void finishStrip(Queue q) {
        require(!api.clFinish(q), Error::Visibility);
    }

    // Copy ONLY GPU's updated convRing planes & State S heads back into pdState!
    void readbackLayer(Queue q, u32 gLo, u32 kGpuG, u32 layer, uint8_t *pdState) {
        require(ready && kGpuG >= 1u && kGpuG <= kMaxGpuG && gLo + kGpuG <= 8u);
        const u32 nPairs = kGpuG * 2u, nHeads = kGpuG * 4u;
        require(!api.clEnqueueReadBuffer(q, ringBuf,  0u, 0, sizeof(hostRing), hostRing, 0, nullptr, nullptr), Error::Visibility);
        require(!api.clEnqueueReadBuffer(q, stateBuf, 1u, 0, size_t(nHeads) * 16384ULL * 2ULL, hostState, 0, nullptr, nullptr), Error::Visibility);

        const u32 gdnIdx = layer - layer / 4u;
        uint8_t *hist = pdState + size_t(gdnIdx) * 548864ULL * 4ULL;
        float *dstRing = reinterpret_cast<float*>(hist);
        uint16_t *dstZn = reinterpret_cast<uint16_t*>(hist + 24576ULL * 4ULL);

        for (u32 slot = 0; slot < 3u; ++slot) {
            for (u32 g = gLo; g < gLo + kGpuG; ++g) {
                const u32 pls[4] = {g, 8u + g, 16u + g, 24u + g};
                for (u32 p : pls) {
                    const size_t off = size_t(slot) * 8192ULL + size_t(p) * 256ULL;
                    std::memcpy(dstRing + off, hostRing + off, 256ULL * 4ULL);
                }
            }
        }
        for (u32 hIdx = 0; hIdx < nHeads; ++hIdx) {
            const u32 hiHalf = (hIdx >= nPairs) ? 1u : 0u;
            const u32 pIdx   = hiHalf ? (hIdx - nPairs) : hIdx;
            const u32 hv     = gLo * 2u + pIdx + hiHalf * 16u;
            packNdToZn(hostState + size_t(hIdx) * 16384ULL, dstZn + size_t(hv) * 16384ULL);
        }
    }
};

// Maleoon 916 OpenCL QSA Engine (62.5 MiB fixed private buffers; zero-copy 0x2067 workMem + stateMem!).
struct QsaGpuEngine {
    static constexpr u32 kMaxStep = 512u;
    static constexpr size_t kScoresHalfCap = 16777216ULL; // 32 MiB half (512x16x2048 sparse OR 256x16x4096 dense OR 128x16x8192!)
    static constexpr u64 kQnormBankOffset = 441653248ULL - 2048ULL - 256ULL * 1622016ULL;

    GdnClApi api{};
    Kernel kQprep=nullptr, kKtrans=nullptr, kIdxScore=nullptr, kSelectTop508=nullptr;
    Kernel kQk=nullptr, kSoftmax=nullptr, kPvGate=nullptr, kQuant=nullptr;
    Mem qPrepBuf=nullptr, kTransBuf=nullptr, selBuf=nullptr, scoresBuf=nullptr, gatedBuf=nullptr, qnormBuf=nullptr;
    Mem ownedStateMem=nullptr;
    bool ready=false;

    bool init(const GdnClApi &a, Context ctx,
              Kernel qprep, Kernel ktrans, Kernel idxScore, Kernel selectTop508,
              Kernel qk, Kernel softmax, Kernel pvGate, Kernel quant) {
        api = a;
        kQprep = qprep; kKtrans = ktrans; kIdxScore = idxScore; kSelectTop508 = selectTop508;
        kQk = qk; kSoftmax = softmax; kPvGate = pvGate; kQuant = quant;
        if (!api.clCreateBuffer || !api.clEnqueueWriteBuffer || !api.clSetKernelArg ||
            !api.clEnqueueNDRangeKernel || !api.clFinish || !api.clReleaseMemObject ||
            !kQprep || !kKtrans || !kIdxScore || !kSelectTop508 || !kQk || !kSoftmax || !kPvGate || !kQuant) return false;
        constexpr u64 RW = 1ULL; // CL_MEM_READ_WRITE
        auto mk = [&](size_t bytes) -> Mem {
            int err = 0;
            Mem m = api.clCreateBuffer(ctx, RW, bytes, nullptr, &err);
            return err == 0 ? m : nullptr;
        };
        qPrepBuf  = mk(size_t(kMaxStep) * 16ULL * 256ULL * 2ULL);    // 4 MiB
        kTransBuf = mk(2ULL * 18432ULL * 256ULL * 2ULL);             // 18 MiB (full 18432 context K transpose!)
        selBuf    = mk(size_t(kMaxStep) * 512ULL * 2ULL);            // 0.5 MiB
        scoresBuf = mk(kScoresHalfCap * 2ULL);                       // 32 MiB
        gatedBuf  = mk(size_t(kMaxStep) * 16ULL * 256ULL * 4ULL);    // 8 MiB
        qnormBuf  = mk(10ULL * 256ULL * 4ULL);                       // 10 KiB
        ready = qPrepBuf && kTransBuf && selBuf && scoresBuf && gatedBuf && qnormBuf;
        if (!ready) release();
        return ready;
    }

    // Zero-copy 0x2067 DMA-BUF import of pd_state_gm FD (called once at session init!).
    Mem importStateFd(const Api &impApi, Context ctx, int stateFd, u64 stateBytes) {
        require(impApi.clCreateBufferWithProperties && ctx && stateFd >= 0 && stateBytes > 0);
        if (ownedStateMem && api.clReleaseMemObject) {
            (void)api.clReleaseMemObject(ownedStateMem);
            ownedStateMem = nullptr;
        }
        int copy = dup(stateFd);
        require(copy >= 0, Error::Visibility);
        u64 props[] = {0x2067, u64(copy), 0};
        int err = -1;
        ownedStateMem = impApi.clCreateBufferWithProperties(ctx, props, 1, stateBytes, nullptr, &err);
        if (!ownedStateMem || err) { close(copy); throw Error::Visibility; }
        return ownedStateMem;
    }
    Mem stateMem() const { return ownedStateMem; }

    void release() {
        auto rel = [&](Mem &m) { if (m && api.clReleaseMemObject) { (void)api.clReleaseMemObject(m); m = nullptr; } };
        rel(qPrepBuf); rel(kTransBuf); rel(selBuf); rel(scoresBuf); rel(gatedBuf); rel(qnormBuf); rel(ownedStateMem);
        ready = false;
    }

    // Upload 256-float qnorm for one QSA layer (layer in {3, 7, ..., 39}); call once per layer at startup!
    void uploadLayerQnorm(Queue q, u32 layer, u32 capacity, const uint8_t *layerBank,
                          bool w3Trunk = false, bool aw4Attn = false) {
        require(ready && layer < 40u && (layer % 4u) == 3u && layerBank);
        const u32 qsaIdx = layer >> 2;
        const u64 expStride = w3Trunk ? 1277952ULL : 1622016ULL;
        const float *qnorm = reinterpret_cast<const float*>(
            layerBank + u64(capacity) * expStride + kQnormBankOffset + (aw4Attn ? 104ULL * 4096ULL : 0ULL));
        require(!api.clEnqueueWriteBuffer(q, qnormBuf, 1u, size_t(qsaIdx) * 256ULL * 4ULL,
                                          256ULL * 4ULL, qnorm, 0, nullptr, nullptr), Error::Visibility);
    }

    // Enqueue QSA query panels [mLo, mHi) asynchronously (clFlush!) directly over zero-copy workBuf + stateBuf.
    // mLo % 128 == 0 && mHi % 128 == 0 so Act (232 MiB) & Sc4 (344 MiB + 32 KiB) are 100% panel-disjoint!
    // Optional stageMs[6]: [0]=qprep, [1]=select, [2]=qk, [3]=softmax, [4]=pv_gate, [5]=quant.
    void enqueuePanels(Queue q, Mem workBuf, Mem stateBuf, u32 layer, u32 start,
                       u32 mLo, u32 mHi, bool sparse,
                       u64 (*nowNsFn)() = nullptr, double *stageMs = nullptr) {
        require(ready && workBuf && stateBuf && layer < 40u && (layer % 4u) == 3u &&
                (mLo & 127u) == 0u && (mHi & 127u) == 0u && mLo <= mHi && mHi <= 4096u);
        if (mLo == mHi) return;
        const u32 qsaIdx = layer >> 2;
        u64 tPrev = (nowNsFn && stageMs) ? nowNsFn() : 0ULL;
        auto mark = [&](int idx) {
            if (nowNsFn && stageMs) {
                require(!api.clFinish(q), Error::Visibility);
                u64 tNow = nowNsFn();
                stageMs[idx] += double(tNow - tPrev) * 1.e-6;
                tPrev = tNow;
            }
        };

        // 0) Transpose K[0..start+mHi-1] ONCE per enqueuePanels call (~0.25 ms, makes QK^T 100% coalesced!).
        const u32 maxPosTotal = start + mHi;
        const u32 kPosStride = std::min(18432u, (maxPosTotal + 31u) & ~31u);
        {
            bool ok = !api.clSetKernelArg(kKtrans, 0, sizeof(stateBuf), &stateBuf) &&
                      !api.clSetKernelArg(kKtrans, 1, sizeof(kTransBuf), &kTransBuf) &&
                      !api.clSetKernelArg(kKtrans, 2, sizeof(qsaIdx), &qsaIdx) &&
                      !api.clSetKernelArg(kKtrans, 3, sizeof(maxPosTotal), &maxPosTotal) &&
                      !api.clSetKernelArg(kKtrans, 4, sizeof(kPosStride), &kPosStride);
            size_t gK[3] = {32, (maxPosTotal + 7u) & ~7u, 2}, lK[3] = {8, 8, 1};
            ok = ok && !api.clEnqueueNDRangeKernel(q, kKtrans, 3, nullptr, gK, lK, 0, nullptr, nullptr);
            require(ok, Error::Visibility);
            mark(0);
        }

        for (u32 mTileLo = mLo; mTileLo < mHi; ) {
            const u32 rem = mHi - mTileLo;
            const u32 maxPosAll = start + mHi;
            const bool tileSparse = sparse && ((maxPosAll / 4u) > 524u);
            const u32 keyStride = tileSparse ? 2112u : ((start + mTileLo + std::min(rem, kMaxStep) + 63u) & ~63u);
            // Compute largest step fitting in 32 MiB scoresBuf (and idxScores if sparse)
            u32 maxRowsFit = u32(kScoresHalfCap / (16ULL * size_t(keyStride)));
            if (tileSparse) {
                const u32 maxCompEst = (start + mTileLo + std::min(rem, kMaxStep)) / 4u;
                const u32 idxStrideEst = (maxCompEst + 63u) & ~63u;
                const u32 maxRowsIdx = u32((kScoresHalfCap * 2ULL) / (4ULL * size_t(idxStrideEst)));
                if (maxRowsIdx < maxRowsFit) maxRowsFit = maxRowsIdx;
            }
            u32 mCnt = std::min(rem, std::min(kMaxStep, maxRowsFit));
            if (mCnt >= 128u) mCnt &= ~127u;
            else if (mCnt >= 64u) mCnt &= ~63u;
            require(mCnt > 0u, Error::Visibility);

            const u32 maxPos = start + mTileLo + mCnt;
            const bool doSparse = sparse && ((maxPos / 4u) > 524u);
            const u32 actualKeyStride = doSparse ? 2112u : ((maxPos + 63u) & ~63u);
            const u32 sparseModeU = doSparse ? 1u : 0u;

            // 1) Q RMSNorm + Split-Half RoPE + *0.0625f -> qPrepBuf
            {
                bool ok = !api.clSetKernelArg(kQprep, 0, sizeof(workBuf), &workBuf) &&
                          !api.clSetKernelArg(kQprep, 1, sizeof(stateBuf), &stateBuf) &&
                          !api.clSetKernelArg(kQprep, 2, sizeof(qnormBuf), &qnormBuf) &&
                          !api.clSetKernelArg(kQprep, 3, sizeof(qPrepBuf), &qPrepBuf) &&
                          !api.clSetKernelArg(kQprep, 4, sizeof(qsaIdx), &qsaIdx) &&
                          !api.clSetKernelArg(kQprep, 5, sizeof(start), &start) &&
                          !api.clSetKernelArg(kQprep, 6, sizeof(mTileLo), &mTileLo) &&
                          !api.clSetKernelArg(kQprep, 7, sizeof(mCnt), &mCnt);
                size_t g[3] = {32, mCnt, 16}, l[3] = {32, 1, 1};
                ok = ok && !api.clEnqueueNDRangeKernel(q, kQprep, 3, nullptr, g, l, 0, nullptr, nullptr);
                require(ok, Error::Visibility);
                mark(0);
            }

            // 2) Sparse indexer score + exact 12-step bisection top-508 selection (reuses scoresBuf as idxScores!)
            if (doSparse) {
                const u32 maxComp = maxPos / 4u;
                const u32 idxStride = (maxComp + 63u) & ~63u;
                bool ok = !api.clSetKernelArg(kIdxScore, 0, sizeof(workBuf), &workBuf) &&
                          !api.clSetKernelArg(kIdxScore, 1, sizeof(stateBuf), &stateBuf) &&
                          !api.clSetKernelArg(kIdxScore, 2, sizeof(scoresBuf), &scoresBuf) &&
                          !api.clSetKernelArg(kIdxScore, 3, sizeof(qsaIdx), &qsaIdx) &&
                          !api.clSetKernelArg(kIdxScore, 4, sizeof(mTileLo), &mTileLo) &&
                          !api.clSetKernelArg(kIdxScore, 5, sizeof(mCnt), &mCnt) &&
                          !api.clSetKernelArg(kIdxScore, 6, sizeof(maxComp), &maxComp) &&
                          !api.clSetKernelArg(kIdxScore, 7, sizeof(idxStride), &idxStride);
                size_t gS[2] = {(((maxComp + 7u) >> 3) + 7u) & ~7u, (((mCnt + 3u) >> 2) + 7u) & ~7u};
                size_t lS[2] = {8, 8};
                ok = ok && !api.clEnqueueNDRangeKernel(q, kIdxScore, 2, nullptr, gS, lS, 0, nullptr, nullptr);
                ok = ok && !api.clSetKernelArg(kSelectTop508, 0, sizeof(scoresBuf), &scoresBuf) &&
                           !api.clSetKernelArg(kSelectTop508, 1, sizeof(selBuf), &selBuf) &&
                           !api.clSetKernelArg(kSelectTop508, 2, sizeof(start), &start) &&
                           !api.clSetKernelArg(kSelectTop508, 3, sizeof(mTileLo), &mTileLo) &&
                           !api.clSetKernelArg(kSelectTop508, 4, sizeof(mCnt), &mCnt) &&
                           !api.clSetKernelArg(kSelectTop508, 5, sizeof(idxStride), &idxStride);
                size_t gT[2] = {64, mCnt}, lT[2] = {64, 1};
                ok = ok && !api.clEnqueueNDRangeKernel(q, kSelectTop508, 2, nullptr, gT, lT, 0, nullptr, nullptr);
                require(ok, Error::Visibility);
                mark(1);
            }

            // 3) ZERO-__local 8-GQA-head x 2-key COALESCED-kTrans vload8 half4 QK^T -> scoresBuf
            {
                bool ok = !api.clSetKernelArg(kQk, 0, sizeof(qPrepBuf), &qPrepBuf) &&
                          !api.clSetKernelArg(kQk, 1, sizeof(kTransBuf), &kTransBuf) &&
                          !api.clSetKernelArg(kQk, 2, sizeof(selBuf), &selBuf) &&
                          !api.clSetKernelArg(kQk, 3, sizeof(scoresBuf), &scoresBuf) &&
                          !api.clSetKernelArg(kQk, 4, sizeof(kPosStride), &kPosStride) &&
                          !api.clSetKernelArg(kQk, 5, sizeof(start), &start) &&
                          !api.clSetKernelArg(kQk, 6, sizeof(mTileLo), &mTileLo) &&
                          !api.clSetKernelArg(kQk, 7, sizeof(mCnt), &mCnt) &&
                          !api.clSetKernelArg(kQk, 8, sizeof(actualKeyStride), &actualKeyStride) &&
                          !api.clSetKernelArg(kQk, 9, sizeof(sparseModeU), &sparseModeU);
                size_t g[3] = {((actualKeyStride >> 1) + 15u) & ~15u, (mCnt + 1u) & ~1u, 2};
                size_t l[3] = {16, 2, 1};
                ok = ok && !api.clEnqueueNDRangeKernel(q, kQk, 3, nullptr, g, l, 0, nullptr, nullptr);
                require(ok, Error::Visibility);
                mark(2);
            }

            // 4) L1/L2-hot FP32 exact in-place Softmax -> normalized half4 P
            {
                bool ok = !api.clSetKernelArg(kSoftmax, 0, sizeof(scoresBuf), &scoresBuf) &&
                          !api.clSetKernelArg(kSoftmax, 1, sizeof(start), &start) &&
                          !api.clSetKernelArg(kSoftmax, 2, sizeof(mTileLo), &mTileLo) &&
                          !api.clSetKernelArg(kSoftmax, 3, sizeof(mCnt), &mCnt) &&
                          !api.clSetKernelArg(kSoftmax, 4, sizeof(actualKeyStride), &actualKeyStride) &&
                          !api.clSetKernelArg(kSoftmax, 5, sizeof(sparseModeU), &sparseModeU);
                size_t g[3] = {64, mCnt, 16}, l[3] = {64, 1, 1};
                ok = ok && !api.clEnqueueNDRangeKernel(q, kSoftmax, 3, nullptr, g, l, 0, nullptr, nullptr);
                require(ok, Error::Visibility);
                mark(3);
            }

            // 5) ZERO-__local 8x4 GQA 64-lane half4 PV + sigmoid(gate) -> gatedBuf
            {
                bool ok = !api.clSetKernelArg(kPvGate, 0, sizeof(scoresBuf), &scoresBuf) &&
                          !api.clSetKernelArg(kPvGate, 1, sizeof(stateBuf), &stateBuf) &&
                          !api.clSetKernelArg(kPvGate, 2, sizeof(selBuf), &selBuf) &&
                          !api.clSetKernelArg(kPvGate, 3, sizeof(workBuf), &workBuf) &&
                          !api.clSetKernelArg(kPvGate, 4, sizeof(gatedBuf), &gatedBuf) &&
                          !api.clSetKernelArg(kPvGate, 5, sizeof(qsaIdx), &qsaIdx) &&
                          !api.clSetKernelArg(kPvGate, 6, sizeof(start), &start) &&
                          !api.clSetKernelArg(kPvGate, 7, sizeof(mTileLo), &mTileLo) &&
                          !api.clSetKernelArg(kPvGate, 8, sizeof(mCnt), &mCnt) &&
                          !api.clSetKernelArg(kPvGate, 9, sizeof(actualKeyStride), &actualKeyStride) &&
                          !api.clSetKernelArg(kPvGate, 10, sizeof(sparseModeU), &sparseModeU);
                size_t g[3] = {64, (mCnt + 1u) & ~1u, 2}, l[3] = {64, 2, 1};
                ok = ok && !api.clEnqueueNDRangeKernel(q, kPvGate, 3, nullptr, g, l, 0, nullptr, nullptr);
                require(ok, Error::Visibility);
                mark(4);
            }

            // 6) Row peak + INT8 A8_4K NZ (232 MiB) + SC_4K (344 MiB + 32 KiB) directly into workBuf!
            {
                bool ok = !api.clSetKernelArg(kQuant, 0, sizeof(gatedBuf), &gatedBuf) &&
                          !api.clSetKernelArg(kQuant, 1, sizeof(workBuf), &workBuf) &&
                          !api.clSetKernelArg(kQuant, 2, sizeof(mTileLo), &mTileLo) &&
                          !api.clSetKernelArg(kQuant, 3, sizeof(mCnt), &mCnt);
                size_t g[2] = {256, mCnt}, l[2] = {256, 1};
                ok = ok && !api.clEnqueueNDRangeKernel(q, kQuant, 2, nullptr, g, l, 0, nullptr, nullptr);
                require(ok, Error::Visibility);
                mark(5);
            }

            mTileLo += mCnt;
        }
        if (api.clFlush) (void)api.clFlush(q);
    }

    void finish(Queue q) {
        require(!api.clFinish(q), Error::Visibility);
    }
};

// Maleoon 916 OpenCL projectAP Engine (24 MiB fixed scratch; zero-copy 0x2067 bankMem[0..39]!).
struct ApGpuEngine {
    static constexpr u32 kMaxBatchPlanes = 8u;
    GdnClApi api{};
    Kernel kDenz = nullptr, kWunpack = nullptr, kGemm = nullptr;
    Mem a2HalfBuf = nullptr, wHalfBuf = nullptr;
    Mem bankMems[40]{};
    bool ready = false;

    bool init(const GdnClApi &a, Context ctx, Kernel denz, Kernel wunpack, Kernel gemm) {
        api = a;
        kDenz = denz; kWunpack = wunpack; kGemm = gemm;
        if (!api.clCreateBuffer || !api.clSetKernelArg || !api.clEnqueueNDRangeKernel ||
            !api.clFinish || !api.clReleaseMemObject || !kDenz || !kWunpack || !kGemm) return false;
        int err = 0;
        a2HalfBuf = api.clCreateBuffer(ctx, 1ULL, 4096ULL * 2048ULL * 2ULL, nullptr, &err);            // 16 MiB
        if (err == 0 && a2HalfBuf)
            wHalfBuf = api.clCreateBuffer(ctx, 1ULL, size_t(kMaxBatchPlanes) * 2048ULL * 256ULL * 2ULL, nullptr, &err); // 8 MiB
        ready = (a2HalfBuf != nullptr && wHalfBuf != nullptr && err == 0);
        if (!ready) release();
        return ready;
    }

    // Zero-copy 0x2067 DMA-BUF import of banks[layer] OH_NNTensor FD (0 B extra DRAM, 0 ms copy!).
    Mem importBankFd(const Api &impApi, Context ctx, u32 layer, int bankFd, u64 bankBytes) {
        require(impApi.clCreateBufferWithProperties && ctx && layer < 40u && bankFd >= 0 && bankBytes > 0);
        if (bankMems[layer] && api.clReleaseMemObject) {
            (void)api.clReleaseMemObject(bankMems[layer]);
            bankMems[layer] = nullptr;
        }
        int copy = dup(bankFd);
        require(copy >= 0, Error::Visibility);
        u64 props[] = {0x2067, u64(copy), 0};
        int err = -1;
        bankMems[layer] = impApi.clCreateBufferWithProperties(ctx, props, 1, bankBytes, nullptr, &err);
        if (!bankMems[layer] || err) { close(copy); throw Error::Visibility; }
        return bankMems[layer];
    }
    Mem bankMem(u32 layer) const { return layer < 40u ? bankMems[layer] : nullptr; }

    void release() {
        if (a2HalfBuf && api.clReleaseMemObject) { (void)api.clReleaseMemObject(a2HalfBuf); a2HalfBuf = nullptr; }
        if (wHalfBuf && api.clReleaseMemObject)  { (void)api.clReleaseMemObject(wHalfBuf);  wHalfBuf = nullptr; }
        for (u32 l = 0; l < 40u; ++l) {
            if (bankMems[l] && api.clReleaseMemObject) { (void)api.clReleaseMemObject(bankMems[l]); bankMems[l] = nullptr; }
        }
        ready = false;
    }

    // Enqueue projectAP planes [pLo, pHi) asynchronously (clFlush!) directly into workBuf + 248 MiB.
    // Optional stageMs[2]: [0]=a2_denz+w_unpack, [1]=gemm.
    void enqueuePlanes(Queue q, Mem workBuf, Mem bankBuf, u32 layer, u32 capacity, u32 valid,
                       u32 pLo, u32 pHi, bool w3Trunk = false,
                       u64 (*nowNsFn)() = nullptr, double *stageMs = nullptr, bool aw4Attn = false) {
        const u32 isQsa = ((layer % 4u) == 3u) ? 1u : 0u;
        const u32 nMax = isQsa ? 36u : 48u;
        require(ready && workBuf && bankBuf && layer < 40u && valid > 0u && valid <= 4096u &&
                pLo <= pHi && pHi <= nMax);
        if (pLo == pHi) return;
        const u32 padded = (valid + 127u) & ~127u;
        const u64 expStride = w3Trunk ? 1277952ULL : 1622016ULL;
        const u64 trunkByteOff = u64(capacity) * expStride;

        u64 tPrev = (nowNsFn && stageMs) ? nowNsFn() : 0ULL;
        auto mark = [&](int idx) {
            if (nowNsFn && stageMs) {
                require(!api.clFinish(q), Error::Visibility);
                u64 tNow = nowNsFn();
                stageMs[idx] += double(tNow - tPrev) * 1.e-6;
                tPrev = tNow;
            }
        };

        // 1) 100% coalesced A2 NZ INT8 -> linear a2HalfBuf FP16 * (1/64)
        {
            bool ok = !api.clSetKernelArg(kDenz, 0, sizeof(workBuf), &workBuf) &&
                      !api.clSetKernelArg(kDenz, 1, sizeof(a2HalfBuf), &a2HalfBuf) &&
                      !api.clSetKernelArg(kDenz, 2, sizeof(valid), &valid);
            size_t g[2] = {256, (valid + 15u) & ~15u}, l[2] = {4, 16};
            ok = ok && !api.clEnqueueNDRangeKernel(q, kDenz, 2, nullptr, g, l, 0, nullptr, nullptr);
            require(ok, Error::Visibility);
            mark(0);
        }

        // 2) Batched SymW4 pre-unpack + ZERO-__local 4x8 outer-product GEMM!
        for (u32 bLo = pLo; bLo < pHi; bLo += kMaxBatchPlanes) {
            const u32 bCnt = std::min(kMaxBatchPlanes, pHi - bLo);
            const u32 aw4Flag = aw4Attn ? 1u : 0u;
            {
                bool ok = !api.clSetKernelArg(kWunpack, 0, sizeof(bankBuf), &bankBuf) &&
                          !api.clSetKernelArg(kWunpack, 1, sizeof(wHalfBuf), &wHalfBuf) &&
                          !api.clSetKernelArg(kWunpack, 2, sizeof(trunkByteOff), &trunkByteOff) &&
                          !api.clSetKernelArg(kWunpack, 3, sizeof(isQsa), &isQsa) &&
                          !api.clSetKernelArg(kWunpack, 4, sizeof(bLo), &bLo) &&
                          !api.clSetKernelArg(kWunpack, 5, sizeof(bCnt), &bCnt) &&
                          !api.clSetKernelArg(kWunpack, 6, sizeof(aw4Flag), &aw4Flag);
                size_t g[3] = {256, 256, bCnt}, l[3] = {64, 1, 1};
                ok = ok && !api.clEnqueueNDRangeKernel(q, kWunpack, 3, nullptr, g, l, 0, nullptr, nullptr);
                require(ok, Error::Visibility);
                mark(0);
            }
            {
                bool ok = !api.clSetKernelArg(kGemm, 0, sizeof(a2HalfBuf), &a2HalfBuf) &&
                          !api.clSetKernelArg(kGemm, 1, sizeof(wHalfBuf), &wHalfBuf) &&
                          !api.clSetKernelArg(kGemm, 2, sizeof(workBuf), &workBuf) &&
                          !api.clSetKernelArg(kGemm, 3, sizeof(valid), &valid) &&
                          !api.clSetKernelArg(kGemm, 4, sizeof(bLo), &bLo) &&
                          !api.clSetKernelArg(kGemm, 5, sizeof(bCnt), &bCnt);
                size_t g[3] = {32, ((((padded + 3u) >> 2) + 1u) & ~1u), bCnt}, l[3] = {32, 2, 1};
                ok = ok && !api.clEnqueueNDRangeKernel(q, kGemm, 3, nullptr, g, l, 0, nullptr, nullptr);
                require(ok, Error::Visibility);
                mark(1);
            }
        }

        if (api.clFlush) (void)api.clFlush(q);
    }

    void finish(Queue q) {
        require(!api.clFinish(q), Error::Visibility);
    }
};
