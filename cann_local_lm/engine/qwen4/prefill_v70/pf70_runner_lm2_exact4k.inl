// Private modular unit included inside class pf70::PrefillProducer (pf70_runner.h) — do not include directly.
// Dual-Arena Exact-4K Layer-Major2 pass for long prompts (nPf > 8192, e.g. 16K Sparse = 2x8K passes):
//   - Preserves 100% 0-bit-diff numerical parity vs 4K Chunk-Major (independent per-chunk 4K CSR/plan/routed
//     windows, identical GDN/QSA IP splits, identical ascending expert fold order).
//   - Wires all 3 persistent doorbells (P1-C FFN Routed, P1-D GDN with deferred strip merge, P1-E QSA 3-in-1).
//   - Hides 100% of post_mid(ch=0 & ch=1), post_end(ch=0) behind [shared(ch=1)+routed(ch=1)],
//     post_end(ch=1) behind hc_ap(l+1, ch=0), CSR route/plan/pack(w0..w1) for both chunks,
//     chunk-1 embeddings behind hc_ap(0, ch=0), and Layer 0->1 PLE copy behind hc_ap(1, ch=0),
//     with ZERO copyLastOutToHost (slot 0 and slot 1 never alias across overlaps)!

    void executeLayerMajor2Exact4KPass(ExecuteContext &rc, u32 pairBase, u32 pairValid, bool isFinalPass) {
        using Clock = std::chrono::steady_clock;
        const pd70::Bindings &owner = rc.owner;
        const u32 *prompt = rc.prompt;
        const bool sparse = rc.sparse;
        const u32 df2Cap = rc.df2Cap;
        uint8_t *pdState = rc.pdState;
        uint8_t *workArena = rc.workArena;
        const PrefillCallbacks &cb = rc.cb;
        std::vector<csr::Top8> *outRoutes = rc.outRoutes;
        const u32 C = rc.C;
        const bool useCpuGdn = rc.useCpuGdn;
        const bool useMidGpu = rc.useMidGpu;
        const bool full = rc.full;
        const u32 nPf = rc.nPf;
        StageAttribution &st = rc.st;
        std::vector<csr::Slots> &liveSlots = rc.liveSlots;
        const u32 gen = rc.gen;
        u32 &nonce = rc.nonce;
        std::vector<float> &pleHost = rc.pleHost;

        require(pairValid > 4096u && pairValid <= 8192u && (pairBase & 127u) == 0u);
        const u32 valid0 = 4096u, padded0 = 4096u;
        const u32 valid1 = pairValid - 4096u, padded1 = (valid1 + 127u) & ~127u;
        uint8_t *arenas[2] = {workArena, cb.workArena2};
        const u32 origins[2] = {pairBase, pairBase + 4096u};
        const u32 valids[2]  = {valid0, valid1};
        const u32 paddeds[2] = {padded0, padded1};
        st.macroChunks += 2u;

        // Precompute per-chunk RoPE tables ONCE per 8K pass ONLY for >18K KV4 chunks
        // (<=18,424 chunks keep pd_state's base [0..18,431] RoPE table untouched for Part 1 direct NPU QSA!).
        const bool kv4Direct18k[2] = {
            cb.kv4Store != nullptr && (origins[0] + valids[0] <= 18424u),
            cb.kv4Store != nullptr && (origins[1] + valids[1] <= 18424u)
        };
        std::vector<float> kv4RopeCos[2], kv4RopeSin[2];
        if (cb.kv4Store != nullptr) {
            for (u32 ch = 0u; ch < 2u; ++ch) {
                if (kv4Direct18k[ch]) continue;
                kv4RopeCos[ch].resize(size_t(valids[ch]) * v70kv4::Kv4ContextStore256K::kRopePairs);
                kv4RopeSin[ch].resize(size_t(valids[ch]) * v70kv4::Kv4ContextStore256K::kRopePairs);
                cb.kv4Store->fillChunkRopeTo(kv4RopeCos[ch].data(), kv4RopeSin[ch].data(), origins[ch], valids[ch]);
            }
        }
        auto publishKv4ChunkRope = [&](u32 ch) {
            if (kv4Direct18k[ch]) return;
            const size_t ropeBytes = size_t(valids[ch]) * 128ULL;
            std::memcpy(pdState + pd70::bytes(pd70::ropeCos).n, kv4RopeCos[ch].data(), ropeBytes);
            std::memcpy(pdState + pd70::bytes(pd70::ropeSin).n, kv4RopeSin[ch].data(), ropeBytes);
            cb.syncState(cb.ctx, pd70::bytes(pd70::ropeCos).n, ropeBytes, false);
            cb.syncState(cb.ctx, pd70::bytes(pd70::ropeSin).n, ropeBytes, false);
        };

        // Test the full request, never the pair length or its origin.
        const bool longAw4 = cb.aw4Attn && nPf > 32768u;
        const u32 w3Bit = (cb.w3Trunk ? 8u : 0u) | (cb.aw4Attn ? 16u : 0u) | (longAw4 ? 32u : 0u);
        auto makeHcCmd = [&](u32 l, u32 ch, u32 nextNonce) {
            const bool isGdnL = (l % 4u != 3u);
            const bool useGpuG = isGdnL && useCpuGdn && (cb.gdnGpuGroups > 0u) &&
                                 cb.prepareGdnGpuCl && cb.enqueueGdnGpuCl &&
                                 cb.finishGdnGpuCl && cb.readbackGdnGpuCl && valids[ch] >= 1024u;
            const u32 kNpu = useGpuG ? cb.gdnNpuGroups : (cb.gdnNpuGroups ? cb.gdnNpuGroups : 3u);
            const u32 kGpu = useGpuG ? cb.gdnGpuGroups : 0u;
            const u32 dG   = kNpu + kGpu;
            const bool split = isGdnL && useCpuGdn && (valids[ch] >= 512u) &&
                               cb.enableHcApSplit && (kNpu >= 1u) && (dG < 8u);
            hc::Command cmd{0x34434650, origins[ch], valids[ch], l, C, gen, nextNonce, nPf, (l <= 1u ? 1u : 0u), {}};
            if (split) cmd.reserved[0] = 2u | w3Bit | (dG << 8u) | (8u << 16u);
            else if (w3Bit) cmd.reserved[0] = w3Bit;
            return cmd;
        };

        auto flushEmbedChunk = [&](u32 ch, bool allowSetSlot) {
            const u32 cPad = paddeds[ch];
            uint8_t *cWork = arenas[ch];
#if defined(__OHOS__) && defined(__aarch64__)
            (void)allowSetSlot;
            const size_t hBytes = size_t(cPad) * 32768ULL;
            const size_t hChunk = ((hBytes / 4ULL) + 63ULL) & ~size_t(63);
            cpu12.parallelForTop(4u, 1u, 4u, [&](u32 tLo, u32 tHi) {
                for (u32 t = tLo; t < tHi; ++t) {
                    const size_t lo = size_t(t) * hChunk;
                    if (lo < hBytes) csr::civacNoBar(cWork, lo, std::min(hChunk, hBytes - lo));
                }
                csr::civacBarrier();
            });
            cpu12.park();
#else
            (void)cWork;
            if (allowSetSlot) {
                cb.setWorkSlot(cb.ctx, ch);
                cb.syncWork(cb.ctx, 0, size_t(cPad) * 8192ULL * 4ULL, false);
            }
#endif
        };

        cpu12.park();
        // 1. Load & publish chunk-0 embeddings, then IMMEDIATELY launch hc_ap(layer=0, ch=0) overlapped
        //    with chunk-1 embeddings + async 16T PLE gather for [pairBase..pairBase+pairValid)!
        {
            auto t0 = Clock::now();
            cb.loadEmbeddings(cb.ctx, prompt + origins[0], valid0, reinterpret_cast<float*>(arenas[0]));
            flushEmbedChunk(0u, true);
            st.embedMs += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }

        ::cann_local_lm::qwen4::LargeStackThread pleThread;
        double pleAsyncMs = 0.0;
        std::exception_ptr pleErr = nullptr;
        struct JoinPleGuard {
            ::cann_local_lm::qwen4::LargeStackThread &t;
            ~JoinPleGuard() { if (t.joinable()) t.join(); }
        } pleGuard{pleThread};

        bool hc0PreDone = false;
        {
            cb.setWorkSlot(cb.ctx, 0u);
            hc::Command hc0Init = makeHcCmd(0u, 0u, ++nonce);
            double hc0W = 0.0, hc0K = 0.0;
            npuThread.launch([&, hc0Init]() { hc0W = cb.invokeHcAp(cb.ctx, hc0Init, hc0K); });
            {
                auto t1 = Clock::now();
                if (padded1 > valid1) {
                    std::memset(arenas[1] + size_t(valid1) * 32768ULL, 0, size_t(padded1 - valid1) * 32768ULL);
                }
                cb.loadEmbeddings(cb.ctx, prompt + origins[1], valid1, reinterpret_cast<float*>(arenas[1]));
                flushEmbedChunk(1u, /*allowSetSlot=*/false);
                st.embedMs += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
            }
            pleThread = ::cann_local_lm::qwen4::LargeStackThread([&]() {
                try {
                    auto t0 = Clock::now();
                    cb.gatherPle(cb.ctx, prompt, origins[0], valid0, pleHost.data());
                    cb.gatherPle(cb.ctx, prompt, origins[1], valid1, pleHost.data() + size_t(valid0) * 2048ULL);
                    pleAsyncMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                } catch (...) {
                    pleErr = std::current_exception();
                }
            });
            npuThread.wait();
#if !(defined(__OHOS__) && defined(__aarch64__))
            cb.setWorkSlot(cb.ctx, 1u);
            cb.syncWork(cb.ctx, 0, size_t(padded1) * 8192ULL * 4ULL, false);
            cb.setWorkSlot(cb.ctx, 0u);
#endif
            st.hcApWallMs += hc0W;
            st.hcApKernelMs += hc0K;
            hc0PreDone = true;
        }

        auto copyPleChunk = [&](u32 ch, bool allowSetSlot) {
            auto tp0 = Clock::now();
            uint8_t *phasePtr = arenas[ch] + 248ULL * MiB;
            const float *pleSrc = pleHost.data() + (ch ? size_t(valid0) * 2048ULL : 0ULL);
            const size_t validPleB = size_t(valids[ch]) * 8192ULL;
            const size_t padPleB   = size_t(paddeds[ch]) * 8192ULL;
#if defined(__OHOS__) && defined(__aarch64__)
            (void)allowSetSlot;
            if (padPleB > validPleB) std::memset(phasePtr + validPleB, 0, padPleB - validPleB);
            const size_t pleChunk = ((validPleB / 4ULL) + 63ULL) & ~size_t(63);
            cpu12.parallelForTop(4u, 1u, 4u, [&](u32 tLo, u32 tHi) {
                for (u32 t = tLo; t < tHi; ++t) {
                    const size_t lo = size_t(t) * pleChunk;
                    if (lo < validPleB) {
                        const size_t len = std::min(pleChunk, validPleB - lo);
                        std::memcpy(phasePtr + lo, reinterpret_cast<const uint8_t*>(pleSrc) + lo, len);
                        csr::civacNoBar(phasePtr, lo, len);
                    }
                }
                if (tLo == 0u && padPleB > validPleB) csr::civacNoBar(phasePtr, validPleB, padPleB - validPleB);
                csr::civacBarrier();
            });
#else
            if (padPleB > validPleB) std::memset(phasePtr + validPleB, 0, padPleB - validPleB);
            std::memcpy(phasePtr, pleSrc, validPleB);
            if (allowSetSlot) {
                cb.setWorkSlot(cb.ctx, ch);
                cb.syncWork(cb.ctx, 248ULL * MiB, padPleB, false);
            }
#endif
            st.pleGatherMs += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
        };

        top8Scratch.resize(4096u);
        csr::Csr csrCh[2];
        std::vector<csr::Wave> wavesCh[2];

        auto runGdnOrQsa = [&](u32 layer, u32 ch) {
            const u32 cOrig = origins[ch], cVal = valids[ch], cPad = paddeds[ch];
            uint8_t *cWork = arenas[ch];
            cb.setWorkSlot(cb.ctx, ch);

            const bool isGdnLayer = (layer % 4u != 3u);
            const bool useGpuGdn = isGdnLayer && useCpuGdn && (cb.gdnGpuGroups > 0u) &&
                                   cb.prepareGdnGpuCl && cb.enqueueGdnGpuCl &&
                                   cb.finishGdnGpuCl && cb.readbackGdnGpuCl && cVal >= 1024u;
            const u32 kNpuG = useGpuGdn ? cb.gdnNpuGroups : (cb.gdnNpuGroups ? cb.gdnNpuGroups : 3u);
            const u32 kGpuG = useGpuGdn ? cb.gdnGpuGroups : 0u;
            const u32 devG  = kNpuG + kGpuG;
            const bool splitHcAp = isGdnLayer && useCpuGdn && (cVal >= 512u) &&
                                   cb.enableHcApSplit && (kNpuG >= 1u) && (devG < 8u);

            if (isGdnLayer) {
                const u32 gdnW3Bit = (cb.w3Trunk ? 16u : 0u) | (cb.aw4Attn ? 128u : 0u) | (longAw4 ? 256u : 0u);
                const bool midAoAt248 = useMidGpu;
                if (useCpuGdn && cVal >= 512u) {
                    const uint8_t *layerBank = cb.getLayerBank(cb.ctx, layer);
                    require(layerBank != nullptr);
                    const u32 stripStep = 1024u;
                    if (useGpuGdn) {
                        auto ta0 = Clock::now();
                        cb.prepareGdnGpuCl(cb.ctx, kNpuG, kGpuG, cOrig, layer, C, layerBank, pdState);
                        st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - ta0).count();
                    }
                    hc::Command apGpuCmd{}, apNpuCmd{};
                    if (splitHcAp) {
                        if (kGpuG > 0u) {
                            apGpuCmd = hc::Command{0x34434650, cOrig, cVal, layer, C, gen, ++nonce, nPf, 0u, {}};
                            apGpuCmd.reserved[0] = 3u | w3Bit | (kNpuG << 8u) | (devG << 16u);
                        }
                        apNpuCmd = hc::Command{0x34434650, cOrig, cVal, layer, C, gen, ++nonce, nPf, 0u, {}};
                        apNpuCmd.reserved[0] = 3u | w3Bit | (0u << 8u) | (kNpuG << 16u);
                    }
                    float cpuRowPeak[2][gdn_cpu::HostWorkspace::kMaxSubStrip];
                    const u32 nStrips = (cVal + stripStep - 1u) / stripStep;
                    const bool useGdnDb = kEnablePersistentDoorbells && (nStrips >= 2u && nStrips <= 8u);
                    if (useGdnDb) {
                        constexpr size_t kGdnDbOut = 344ULL * MiB + 6084ULL * KiB;
                        constexpr size_t kGdnDbIn  = 344ULL * MiB + 6088ULL * KiB;
                        const u32 dbNonce  = ++nonce;
                        const u32 tickBase = 0x5B000000u | ((dbNonce & 0xFFFFu) << 8u);
                        std::memset(cWork + kGdnDbOut, 0, size_t(nStrips) * 64u);
                        std::memset(cWork + kGdnDbIn,  0, 64u);
                        csr::civacNoBar(cWork, kGdnDbOut, size_t(nStrips) * 64u);
                        csr::civacNoBar(cWork, kGdnDbIn,  64u);
                        csr::civacBarrier();
                        std::atomic_thread_fence(std::memory_order_release);

                        oracle::Command gdnDbCmd(owner.board, cOrig, cVal, layer, C, cb.w3Trunk, cb.kv4Store != nullptr);
                        gdnDbCmd.generation  = gen;
                        gdnDbCmd.nonce       = dbNonce;
                        const bool halfWire = PF70_HAS_FP16_NEON && longAw4 && cb.w3Trunk && C == 256u &&
                                              kNpuG == 4u && !useGpuGdn && cVal == 4096u && stripStep == 1024u;
                        gdnDbCmd.reserved[0] = (useMidGpu ? 3u : 1u) | (midAoAt248 ? 8u : 0u) | gdnW3Bit | 32u |
                                               (halfWire ? 64u : 0u);
                        gdnDbCmd.reserved[1] = stripStep;
                        gdnDbCmd.reserved[2] = (kNpuG << 4u) | 0u;

                        double apGpuW = 0.0, apGpuK = 0.0, apNpuW = 0.0, apNpuK = 0.0, gdnW = 0.0, gdnK = 0.0;
                        std::atomic<bool> npuDone{false};
                        const u32 sValid0 = std::min(stripStep, cVal);
                        npuThread.launch([&, apGpuCmd, apNpuCmd, gdnDbCmd, sValid0]() {
                            if (splitHcAp) {
                                if (kGpuG > 0u) {
                                    apGpuW = cb.invokeHcAp(cb.ctx, apGpuCmd, apGpuK);
                                    cb.enqueueGdnGpuCl(cb.ctx, kNpuG, kGpuG, 0u, sValid0, cOrig);
                                }
                                apNpuW = cb.invokeHcAp(cb.ctx, apNpuCmd, apNpuK);
                            } else if (kGpuG > 0u) {
                                cb.enqueueGdnGpuCl(cb.ctx, kNpuG, kGpuG, 0u, sValid0, cOrig);
                            }
                            gdnW = cb.invokeGdnAo(cb.ctx, gdnDbCmd, gdnK);
                            npuDone.store(true, std::memory_order_release);
                        });

                        auto waitGdnStrip = [&](u32 si) -> bool {
                            const u32 wantTick = tickBase | (si + 1u);
                            auto *p = reinterpret_cast<volatile u32*>(cWork + kGdnDbOut + size_t(si) * 64u);
                            const auto deadline = Clock::now() + std::chrono::milliseconds(500);
                            for (u32 sp = 0u; ; ++sp) {
                                csr::civacNoBar(cWork, kGdnDbOut + size_t(si) * 64u, 64u);
                                csr::civacBarrier();
                                std::atomic_thread_fence(std::memory_order_acquire);
                                if (p[0] == wantTick) return true;
                                if (npuDone.load(std::memory_order_acquire)) {
                                    csr::civacNoBar(cWork, kGdnDbOut + size_t(si) * 64u, 64u);
                                    csr::civacBarrier();
                                    return p[0] == wantTick;
                                }
                                if ((sp & 1023u) == 1023u && Clock::now() > deadline) return false;
                                csr::spinYield();
                            }
                        };
                        auto ringGdnAo = [&](u32 word) {
                            std::atomic_thread_fence(std::memory_order_release);
                            auto *p = reinterpret_cast<volatile u32*>(cWork + kGdnDbIn);
                            p[0] = word;
                            csr::civacNoBar(cWork, kGdnDbIn, 64u);
                            csr::civacBarrier();
                        };

                        bool dbOk = true;
                        if (halfWire) {
                            dbOk = gdn_cpu::mergeHalfWire4096(cpu12, layer, cOrig, layerBank, pdState, cWork,
                                                              gdnWs[0], cpuRowPeak[0], waitGdnStrip, st.gdnCpuBodyMs);
                            if (!dbOk) ringGdnAo(0xDEADBEEFu);
                        }
                        bool hasPendingMerge = false;
                        u32 pendSi = 0u, pendOff = 0u, pendValid = 0u;
                        for (u32 si = 0u; !halfWire && si < nStrips; ++si) {
                            const u32 sOff   = si * stripStep;
                            const u32 sValid = std::min(stripStep, cVal - sOff);
                            {
                                auto tc0 = Clock::now();
                                if (si == 0u) {
                                    gdn_cpu::acquireCpuGdnInputsParallel(cpu12, cWork, pdState, layer, cOrig, cVal, devG, kNpuG);
                                }
                                gdn_cpu::runSubStripHeadsCpu(cpu12, layer, cOrig, sOff, sValid, C, layerBank,
                                                             pdState, cWork, gdnWs[si & 1u], devG * 2u, 16u,
                                                             cpuRowPeak[si & 1u], cb.w3Trunk, cb.aw4Attn);
                                st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                            }
                            if (kGpuG == 0u) {
                                if (hasPendingMerge) {
                                    if (!waitGdnStrip(pendSi)) {
                                        ringGdnAo(0xDEADBEEFu);
                                        dbOk = false;
                                        break;
                                    }
                                    auto tm0 = Clock::now();
                                    gdn_cpu::mergeAndPackA8TriIp(cpu12, kNpuG, 0u, pendOff, pendValid,
                                                                 gdnWs[pendSi & 1u], cWork, cpuRowPeak[pendSi & 1u], /*doCacheSync=*/true);
                                    st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
                                    hasPendingMerge = false;
                                }
                                pendSi = si; pendOff = sOff; pendValid = sValid;
                                hasPendingMerge = true;
                            } else {
                                if (!waitGdnStrip(si)) {
                                    ringGdnAo(0xDEADBEEFu);
                                    dbOk = false;
                                    break;
                                }
                                cb.finishGdnGpuCl(cb.ctx);
                                if (si + 1u < nStrips) {
                                    const u32 nOff = (si + 1u) * stripStep;
                                    cb.enqueueGdnGpuCl(cb.ctx, kNpuG, kGpuG, nOff, std::min(stripStep, cVal - nOff), cOrig);
                                }
                                auto tm0 = Clock::now();
                                gdn_cpu::mergeAndPackA8TriIp(cpu12, kNpuG, kGpuG, sOff, sValid,
                                                             gdnWs[si & 1u], cWork, cpuRowPeak[si & 1u], /*doCacheSync=*/true);
                                st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
                            }
                        }
                        if (dbOk && hasPendingMerge) {
                            if (!waitGdnStrip(pendSi)) {
                                ringGdnAo(0xDEADBEEFu);
                                dbOk = false;
                            } else {
                                auto tm0 = Clock::now();
                                gdn_cpu::mergeAndPackA8TriIp(cpu12, kNpuG, 0u, pendOff, pendValid,
                                                             gdnWs[pendSi & 1u], cWork, cpuRowPeak[pendSi & 1u], /*doCacheSync=*/true);
                                st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
                            }
                        }
                        if (dbOk) {
                            ringGdnAo(tickBase | 0x80u);
                            auto ts0 = Clock::now();
                            if (useGpuGdn) cb.readbackGdnGpuCl(cb.ctx, kNpuG, kGpuG, layer, pdState);
                            gdn_cpu::publishHostGdnStateParallel(cpu12, pdState, layer, kNpuG);
                            st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();
                        }
                        npuThread.wait();
                        require(dbOk);
                        st.hcApWallMs    += apGpuW + apNpuW;
                        st.hcApKernelMs  += apGpuK + apNpuK;
                        st.gdnAoWallMs   += gdnW;
                        st.gdnAoKernelMs += gdnK;
                    } else {
                        const bool deferMerge = (kGpuG == 0u);
                        u32 prevOff = 0u, prevValid = 0u, si = 0u;
                        bool hasPrevMerge = false;
                        for (u32 sOff = 0u; sOff < cVal; sOff += stripStep, ++si) {
                            const u32 sValid = std::min(stripStep, cVal - sOff);
                            oracle::Command wyCmd(owner.board, cOrig + sOff, sValid, layer, C, cb.w3Trunk, cb.kv4Store != nullptr);
                            wyCmd.generation  = gen;
                            wyCmd.nonce       = ++nonce;
                            wyCmd.reserved[0] = 4u | gdnW3Bit;
                            wyCmd.reserved[1] = sOff;
                            wyCmd.reserved[2] = (kNpuG << 4u) | 0u;
                            double wyW = 0.0, wyK = 0.0, apGpuW = 0.0, apGpuK = 0.0, apNpuW = 0.0, apNpuK = 0.0;
                            if (sOff == 0u && splitHcAp) {
                                npuThread.launch([&, wyCmd]() {
                                    if (kGpuG > 0u) {
                                        apGpuW = cb.invokeHcAp(cb.ctx, apGpuCmd, apGpuK);
                                        cb.enqueueGdnGpuCl(cb.ctx, kNpuG, kGpuG, 0u, sValid, cOrig);
                                    }
                                    apNpuW = cb.invokeHcAp(cb.ctx, apNpuCmd, apNpuK);
                                    wyW = cb.invokeGdnAo(cb.ctx, wyCmd, wyK);
                                });
                            } else {
                                if (kGpuG > 0u) cb.enqueueGdnGpuCl(cb.ctx, kNpuG, kGpuG, sOff, sValid, cOrig);
                                npuThread.launch([&, wyCmd]() { wyW = cb.invokeGdnAo(cb.ctx, wyCmd, wyK); });
                            }
                            auto tc0 = Clock::now();
                            if (hasPrevMerge) {
                                gdn_cpu::mergeAndPackA8TriIp(cpu12, kNpuG, kGpuG, prevOff, prevValid,
                                                             gdnWs[(si - 1u) & 1u], cWork,
                                                             cpuRowPeak[(si - 1u) & 1u], /*doCacheSync=*/true);
                                hasPrevMerge = false;
                            }
                            if (sOff == 0u) {
                                gdn_cpu::acquireCpuGdnInputsParallel(cpu12, cWork, pdState, layer, cOrig, cVal, devG, kNpuG);
                            }
                            gdn_cpu::runSubStripHeadsCpu(cpu12, layer, cOrig, sOff, sValid, C, layerBank,
                                                         pdState, cWork, gdnWs[si & 1u], devG * 2u, 16u,
                                                         cpuRowPeak[si & 1u], cb.w3Trunk, cb.aw4Attn);
                            st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                            npuThread.wait();
                            if (kGpuG > 0u) cb.finishGdnGpuCl(cb.ctx);
                            st.hcApWallMs += apGpuW + apNpuW;
                            st.hcApKernelMs += apGpuK + apNpuK;
                            st.gdnAoWallMs += wyW;
                            st.gdnAoKernelMs += wyK;
                            if (deferMerge) {
                                prevOff = sOff; prevValid = sValid; hasPrevMerge = true;
                            } else {
                                auto tm0 = Clock::now();
                                gdn_cpu::mergeAndPackA8TriIp(cpu12, kNpuG, kGpuG, sOff, sValid,
                                                             gdnWs[si & 1u], cWork, cpuRowPeak[si & 1u], /*doCacheSync=*/true);
                                st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
                            }
                        }
                        if (hasPrevMerge) {
                            auto tm0 = Clock::now();
                            gdn_cpu::mergeAndPackA8TriIp(cpu12, kNpuG, kGpuG, prevOff, prevValid,
                                                         gdnWs[(si - 1u) & 1u], cWork,
                                                         cpuRowPeak[(si - 1u) & 1u], /*doCacheSync=*/true);
                            st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
                        }
                        oracle::Command finAoCmd(owner.board, cOrig, cVal, layer, C, cb.w3Trunk, cb.kv4Store != nullptr);
                        finAoCmd.generation = gen;
                        finAoCmd.nonce = ++nonce;
                        finAoCmd.reserved[0] = (useMidGpu ? 3u : 1u) | (midAoAt248 ? 8u : 0u) | gdnW3Bit;
                        finAoCmd.reserved[1] = 0u;
                        double finAoW = 0.0, finAoK = 0.0;
                        npuThread.launch([&, finAoCmd]() { finAoW = cb.invokeGdnAo(cb.ctx, finAoCmd, finAoK); });
                        {
                            auto ts0 = Clock::now();
                            if (useGpuGdn) cb.readbackGdnGpuCl(cb.ctx, kNpuG, kGpuG, layer, pdState);
                            gdn_cpu::publishHostGdnStateParallel(cpu12, pdState, layer, kNpuG);
                            st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();
                        }
                        npuThread.wait();
                        st.gdnAoWallMs += finAoW;
                        st.gdnAoKernelMs += finAoK;
                    }
                } else if (useCpuGdn) {
                    const uint8_t *layerBank = cb.getLayerBank(cb.ctx, layer);
                    require(layerBank != nullptr);
                    const u32 gdnIdx = layer - layer / 4u;
                    const size_t histOff = size_t(gdnIdx) * 548864ULL * 4ULL;
                    const size_t histLen = 24576ULL * 4ULL + 1048576ULL;
                    auto ta0 = Clock::now();
                    gdn_cpu::acquireCpuGdnInputsParallel(cpu12, cWork, pdState, layer, cOrig, cVal, 0u, 0u);
                    gdn_cpu::runStrip(cpu12, layer, cOrig, 0, cVal, C, layerBank, pdState, cWork, &gdnWs[0], cb.w3Trunk, cb.aw4Attn);
                    const u32 pCnt = cPad / 128u;
                    for (u32 ks = 0; ks < 8u; ++ks) {
                        cb.syncWork(cb.ctx, 232ULL * MiB + size_t(ks) * 32ULL * 65536ULL, size_t(pCnt) * 65536ULL, false);
                    }
                    cb.syncWork(cb.ctx, 344ULL * MiB + 32ULL * KiB, size_t(cPad) * 4ULL, false);
                    cb.syncState(cb.ctx, histOff, histLen, false);
                    st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - ta0).count();
                    oracle::Command aoCmd(owner.board, cOrig, cVal, layer, C, cb.w3Trunk, cb.kv4Store != nullptr);
                    aoCmd.generation = gen;
                    aoCmd.nonce = ++nonce;
                    aoCmd.reserved[0] = (useMidGpu ? 3u : 1u) | (midAoAt248 ? 8u : 0u) | gdnW3Bit;
                    aoCmd.reserved[1] = 0u;
                    double kms = 0.0;
                    st.gdnAoWallMs += cb.invokeGdnAo(cb.ctx, aoCmd, kms);
                    st.gdnAoKernelMs += kms;
                } else {
                    oracle::Command cmd(owner.board, cOrig, cVal, layer, C, cb.w3Trunk, cb.kv4Store != nullptr);
                    cmd.generation = gen;
                    cmd.nonce = ++nonce;
                    cmd.reserved[0] = (useMidGpu ? 2u : 0u) | (midAoAt248 ? 8u : 0u) | gdnW3Bit;
                    double kms = 0.0;
                    st.gdnAoWallMs += cb.invokeGdnAo(cb.ctx, cmd, kms);
                    st.gdnAoKernelMs += kms;
                }
            } else {
                const bool canAo248 = useMidGpu;
                const u32 spFlag = (sparse ? 1u : 0u) | (useMidGpu ? 2u : 0u) |
                                   (canAo248 ? 4u : 0u) | (cb.w3Trunk ? 8u : 0u) |
                                   (cb.aw4Attn ? 32u : 0u);
                if (useCpuGdn && cVal >= 1024u) {
                    const uint8_t *layerBank = cb.getLayerBank(cb.ctx, layer);
                    require(layerBank != nullptr);
                    const u32 maxAligned = cVal & ~127u;
                    // Exact match to Chunk-Major 2-IP QSA CPU split (0-bit-diff parity!)
                    u32 mCpu = (cOrig == 0u) ? (sparse ? 1536u : 1408u) : (sparse ? 1152u : 512u);
                    if (mCpu > maxAligned) mCpu = maxAligned;
                    const u32 mNpuLo = mCpu;
                    const bool useQsaSuffix = sparse && (cOrig >= 4096u) && (cVal >= 2048u) &&
                                              (mCpu > 0u) && (mCpu < maxAligned);
                    const u32 npuBegin = useQsaSuffix ? 0u : mNpuLo;
                    const u32 npuEnd   = useQsaSuffix ? (maxAligned - mCpu) : cVal;
                    const u32 cpuBegin = useQsaSuffix ? npuEnd : 0u;
                    const u32 cpuEnd   = useQsaSuffix ? cVal : mNpuLo;
                    if (kEnablePersistentDoorbells) {
                        constexpr size_t kQsaDbOut = 344ULL * MiB + 6084ULL * KiB;
                        constexpr size_t kQsaDbIn  = 344ULL * MiB + 6088ULL * KiB;
                        const u32 dbNonce  = ++nonce;
                        const u32 tickBase = 0x5C000000u | ((dbNonce & 0xFFFFu) << 8u);
                        std::memset(cWork + kQsaDbOut, 0, 64u);
                        std::memset(cWork + kQsaDbIn,  0, 64u);
                        csr::civacNoBar(cWork, kQsaDbOut, 64u);
                        csr::civacNoBar(cWork, kQsaDbIn,  64u);
                        csr::civacBarrier();
                        std::atomic_thread_fence(std::memory_order_release);

                        qsa_ref::Command cDb{qsa_ref::commandMagic, cOrig, cVal, layer, C, gen, dbNonce, spFlag, {}};
                        cDb.reserved[0] = useQsaSuffix
                            ? qsa_ref::Command::encodeNpuRange(4u, npuBegin, npuEnd)
                            : (4u | ((mNpuLo / 128u) << 16u));
                        double qsaW = 0.0, qsaK = 0.0;
                        std::atomic<bool> npuDone{false};
                        auto tq0 = Clock::now();
                        npuThread.launch([&, cDb]() {
                            qsaW = cb.invokeQsaAo(cb.ctx, cDb, qsaK);
                            npuDone.store(true, std::memory_order_release);
                        });
                        if (mCpu > 0u) {
                            qsa_cpu::preparePanelsPreKvCpu(cpu12, layer, cOrig, cpuBegin, cpuEnd, cVal, pdState, cWork);
                        }
                        auto waitQsaKv = [&]() -> bool {
                            const u32 wantTick = tickBase | 1u;
                            auto *p = reinterpret_cast<volatile u32*>(cWork + kQsaDbOut);
                            const auto deadline = Clock::now() + std::chrono::milliseconds(500);
                            for (u32 sp = 0u; ; ++sp) {
                                csr::civacNoBar(cWork, kQsaDbOut, 64u);
                                csr::civacBarrier();
                                std::atomic_thread_fence(std::memory_order_acquire);
                                if (p[0] == wantTick) return true;
                                if (npuDone.load(std::memory_order_acquire)) {
                                    csr::civacNoBar(cWork, kQsaDbOut, 64u);
                                    csr::civacBarrier();
                                    return p[0] == wantTick;
                                }
                                if ((sp & 1023u) == 1023u && Clock::now() > deadline) return false;
                                csr::spinYield();
                            }
                        };
                        auto ringQsaRes = [&](u32 word) {
                            std::atomic_thread_fence(std::memory_order_release);
                            auto *p = reinterpret_cast<volatile u32*>(cWork + kQsaDbIn);
                            p[0] = word;
                            csr::civacNoBar(cWork, kQsaDbIn, 64u);
                            csr::civacBarrier();
                        };
                        if (waitQsaKv()) {
                            if (mCpu > 0u) {
                                qsa_cpu::preparePanelsPostKvCpu(cpu12, layer, cOrig, cpuBegin, cpuEnd, cVal, sparse,
                                                                pdState, cWork, qsaStaging);
                                qsa_cpu::computePanelsRangeCpu(cpu12, layer, cOrig, cpuBegin, cpuEnd, cVal, sparse,
                                                               C, cb.w3Trunk, layerBank, pdState, cWork, &qsaStaging, cb.aw4Attn);
                                qsa_cpu::publishPanelsRangeCpu(cpu12, cpuBegin, cpuEnd, cWork);
                            }
                            ringQsaRes(tickBase | 0x80u);
                        } else {
                            ringQsaRes(0xDEADBEEFu);
                        }
                        npuThread.wait();
                        st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tq0).count();
                        st.qsaAoKernelMs += qsaK;
                    } else {
                        {
                            qsa_ref::Command c1{qsa_ref::commandMagic, cOrig, cVal, layer, C, gen, ++nonce, spFlag, {}};
                            c1.reserved[0] = 1u;
                            double k1 = 0.0;
                            st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c1, k1);
                            st.qsaAoKernelMs += k1;
                        }
                        {
                            auto tq0 = Clock::now();
                            double k2 = 0.0;
                            if (mCpu > 0u) {
                                qsa_cpu::preparePanelsRangeCpu(cpu12, layer, cOrig, cpuBegin, cpuEnd, cVal, sparse,
                                                               C, cb.w3Trunk, layerBank, pdState, cWork, qsaStaging);
                            }
                            if (npuBegin < npuEnd) {
                                qsa_ref::Command c2{qsa_ref::commandMagic, cOrig, cVal, layer, C, gen, ++nonce, spFlag, {}};
                                c2.reserved[0] = useQsaSuffix
                                    ? qsa_ref::Command::encodeNpuRange(2u, npuBegin, npuEnd)
                                    : (2u | ((mNpuLo / 128u) << 16u));
                                npuThread.launch([&, c2]() { (void)cb.invokeQsaAo(cb.ctx, c2, k2); });
                            }
                            if (mCpu > 0u) {
                                qsa_cpu::computePanelsRangeCpu(cpu12, layer, cOrig, cpuBegin, cpuEnd, cVal, sparse,
                                                               C, cb.w3Trunk, layerBank, pdState, cWork, &qsaStaging, cb.aw4Attn);
                            }
                            if (npuBegin < npuEnd) npuThread.wait();
                            if (mCpu > 0u) qsa_cpu::publishPanelsRangeCpu(cpu12, cpuBegin, cpuEnd, cWork);
                            st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tq0).count();
                            st.qsaAoKernelMs += k2;
                        }
                        {
                            qsa_ref::Command c3{qsa_ref::commandMagic, cOrig, cVal, layer, C, gen, ++nonce, spFlag, {}};
                            c3.reserved[0] = 3u;
                            double k3 = 0.0;
                            st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c3, k3);
                            st.qsaAoKernelMs += k3;
                        }
                    }
                } else {
                    qsa_ref::Command cmd{qsa_ref::commandMagic, cOrig, cVal, layer, C, gen, ++nonce, spFlag, {}};
                    double kms = 0.0;
                    st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, cmd, kms);
                    st.qsaAoKernelMs += kms;
                }
                if (cb.onPrefillL23Scores && layer == 23u && sparse && (cOrig + cVal == nPf)) {
                    cb.onPrefillL23Scores(cb.ctx, ch, cOrig, cVal, nPf, cWork, pdState);
                }
            }
        };

        // Keep the two route plans independent: merging experts across chunks
        // would change the W3 tile shapes and the order of FP32 additions.
        csr::RoutedRing ring[2];
        auto foldCompleted = [&](u32 ch, const std::vector<csr::Cut> &cuts, u32 wi, bool &firstFold) {
            const auto start = Clock::now();
            auto &r = ring[ch];
            r.acquire(cpu12, arenas[ch], cuts[wi]);
            // Once XN/A8 are complete, consume all six windows in one pass.
            // Split the rows across remaining doorbells, including zero-hit rows.
            if (wi >= 5u) {
                const u32 parts = r.count - 6u;
                const u32 lo = (wi - 5u) * valids[ch] / parts;
                const u32 hi = (wi - 4u) * valids[ch] / parts;
                r.fold(cpu12, arenas[ch], arenas[ch], cuts, hostBlockBuf.data() + ch * 4096ULL * 2048ULL,
                       0u, 6u, lo, hi);
                firstFold = false;
            }
            st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        };
        auto fuseSuffix = [&](u32 ch, FusedPostArgs &args) {
            auto &r = ring[ch];
            if (!r.count) return;
            const auto start = Clock::now();
            const auto &cuts = wavesCh[ch].front().windows;
            r.acquire(cpu12, arenas[ch], cuts.back());
            args.lastFoldTbl = r.merge(cpu12, cuts, 6u, r.count, 0u, valids[ch]);
            args.lastOutHostOverride = reinterpret_cast<const uint16_t*>(arenas[ch]);
            args.routedArena = nullptr;
            args.bulkInvLastOut = false;
            st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        };
        auto packWinChunk = [&](u32 ch, const csr::Csr &csrMat, const csr::Cut &cut, bool allowSetSlot) {
            auto tp0 = Clock::now();
            uint8_t *cWork = arenas[ch];
            const u32 cVal = valids[ch];
            const int8_t *a2Src = reinterpret_cast<const int8_t*>(cWork + 224ULL * MiB);
            const float  *s2Src = reinterpret_cast<const float*>(cWork + 344ULL * MiB + 16ULL * KiB);
            const u32 par = cut.ordinal & 1u;
            const size_t packOff = 248ULL * MiB + (32ULL + 8ULL * par) * MiB;
            const size_t recOff  = 344ULL * MiB + (5776ULL + 64ULL * par) * KiB;
            const size_t fragOff = 344ULL * MiB + (5920ULL + 64ULL * par) * KiB;
            auto *packPtr = reinterpret_cast<int8_t*>(cWork + packOff);
            auto *recPtr  = reinterpret_cast<phase::Window*>(cWork + recOff);
            auto *fragPtr = reinterpret_cast<phase::Fragment*>(cWork + fragOff);
            // ch=0 uses [0..4096*8), ch=1 uses [4096*8..8192*8) — 100% disjoint across slots!
            csr::GpuFoldEntry *foldDst = ring[ch].count ? ring[ch].table[cut.ordinal].data()
                : hostFoldTbl[cut.ordinal % 3u].data() + (ch ? 4096ULL * 8ULL : 0ULL);
#if defined(__OHOS__) && defined(__aarch64__)
            (void)allowSetSlot;
            csr::pack(cpu12, csrMat, cut, a2Src, s2Src, {packPtr, recPtr, fragPtr},
                      foldDst, cVal, foldCountsScratch.data(),
                      /*doCacheSync=*/true, /*syncFoldDst=*/false);
#else
            csr::pack(cpu12, csrMat, cut, a2Src, s2Src, {packPtr, recPtr, fragPtr},
                      foldDst, cVal, foldCountsScratch.data(),
                      /*doCacheSync=*/false, /*syncFoldDst=*/false);
            if (allowSetSlot) {
                cb.setWorkSlot(cb.ctx, ch);
                cb.syncWork(cb.ctx, packOff, size_t(cut.padded) * 2048ULL, false);
                cb.syncWork(cb.ctx, recOff,  size_t(cut.padded) * sizeof(phase::Window), false);
                cb.syncWork(cb.ctx, fragOff, ((cut.fragments.size() * sizeof(phase::Fragment) + 63u) & ~size_t(63)), false);
            }
#endif
            const double pkMs = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
            st.csrPackOnlyMs += pkMs;
            st.csrRoutePackMs += pkMs;
        };

        auto routePlanPackInit = [&](u32 layer, u32 ch, bool allowSetSlot) {
            const u32 cOrig = origins[ch], cVal = valids[ch], cPad = paddeds[ch];
            uint8_t *cWork = arenas[ch];
            {
                auto tr0 = Clock::now();
#if defined(__OHOS__) && defined(__aarch64__)
                (void)allowSetSlot;
                csr::syncCsrInputsParallel(cpu12, cWork, cVal, cPad, false);
#else
                if (allowSetSlot) {
                    cb.setWorkSlot(cb.ctx, ch);
                    for (u32 ks = 0; ks < 4u; ++ks)
                        cb.syncWork(cb.ctx, 224ULL * MiB + size_t(ks) * 2ULL * MiB, size_t(cPad / 128u) * 65536ULL, true);
                    cb.syncWork(cb.ctx, 344ULL * MiB + 16ULL * KiB, size_t(cPad) * 4ULL, true);
                    cb.syncWork(cb.ctx, 344ULL * MiB + 1152ULL * KiB, size_t(cVal) * 1024ULL, true);
                }
#endif
                const float *rLogits = reinterpret_cast<const float*>(cWork + 344ULL * MiB + 1152ULL * KiB);
                csr::routesInto(cpu12, rLogits, cVal, top8Scratch.data(),
                                (cVal >= 256u) ? cb.routeTrunc : csr::RouteTrunc{}, cOrig, nPf);
                if (outRoutes) {
                    std::memcpy(outRoutes->data() + size_t(layer) * nPf + cOrig,
                                top8Scratch.data(), size_t(cVal) * sizeof(csr::Top8));
                }
                csrCh[ch].buildFrom(cpu12, top8Scratch.data(), cVal);
                wavesCh[ch] = csr::plan(csrCh[ch], liveSlots[layer], 4096u, cb.w3Trunk);
                ring[ch].reset(wavesCh[ch], cVal, kEnablePersistentDoorbells && cb.w3Trunk &&
                               cb.aw4Attn && C == 256u && cVal == 4096u, false);
                if (ring[ch].count) {
                    csr::RoutedRing::sync(cpu12, cWork, 128u, 96ULL * MiB);
                    if (ring[ch].count == 9u) csr::RoutedRing::sync(cpu12, cWork, 232u, 16ULL * MiB);
                }
                for (const auto &wv : wavesCh[ch]) {
                    for (const auto &ct : wv.windows) {
                        st.routedExpertsNpu += u32(ct.fragments.size());
                        st.routedPaddedNpu += ct.padded;
                    }
                }
                const double rpMs = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
                st.csrRoutePlanMs += rpMs;
                st.csrRoutePackMs += rpMs;
            }
            if (!wavesCh[ch].empty() && !wavesCh[ch][0].windows.empty()) {
                packWinChunk(ch, csrCh[ch], wavesCh[ch][0].windows[0], allowSetSlot);
                if (kEnablePersistentDoorbells && wavesCh[ch][0].windows.size() >= 2u &&
                    wavesCh[ch][0].windows.size() <= 64u) {
                    packWinChunk(ch, csrCh[ch], wavesCh[ch][0].windows[1], allowSetSlot);
                }
            }
        };

        for (u32 layer = 0u; layer < 40u; ++layer) {
            const u32 fOpt0 = cb.w3Trunk ? 2u : 0u;
            const u32 fAw4Opt1 = cb.aw4Attn ? 2u : 0u;
            const u32 rOpt0 = cb.w3Trunk ? 3u : 1u;
            const u32 rLoopOpt0 = cb.w3Trunk ? 5u : 6u;
            const bool useAsyncSh = cb.enableAsyncSharedFfn;

            // Step 1: hc_ap(ch=0, slot 0) — pre-done for ALL layers except fallback safety
            if (!hc0PreDone) {
                cb.setWorkSlot(cb.ctx, 0u);
                hc::Command cmd = makeHcCmd(layer, 0u, ++nonce);
                double kms = 0.0;
                st.hcApWallMs += cb.invokeHcAp(cb.ctx, cmd, kms);
                st.hcApKernelMs += kms;
            } else {
                hc0PreDone = false;
            }
            if (cb.onPrefillTapChunk && layer >= 20u && layer <= 36u && (layer % 4u) == 0u) {
                cb.onPrefillTapChunk(cb.ctx, 0u, layer, origins[0], valid0, nPf, arenas[0]);
            }

            // Steps 2..5: GDN / QSA + Mid-Layer Post + FFN Front(ch=0)
            const bool isQsaKv4 = (layer % 4u == 3u) && (cb.kv4Store != nullptr);
            if (isQsaKv4) {
                const uint8_t *layerBank = cb.getLayerBank(cb.ctx, layer);
                require(layerBank != nullptr);
                const u32 spBase = (sparse ? 1u : 0u) | (useMidGpu ? 2u : 0u) |
                                   (useMidGpu ? 4u : 0u) | (cb.w3Trunk ? 8u : 0u) |
                                   (cb.aw4Attn ? 32u : 0u);
                auto spFlagFor = [&](u32 ch) -> u32 { return spBase | (kv4Direct18k[ch] ? 0u : 16u); };

                auto prepKv4ChunkCpu = [&](u32 ch, bool &outPreStaged0) {
                    outPreStaged0 = false;
                    if (kv4Direct18k[ch]) {
                        // Part 1 (<=18,424): ingest from pd_state[origin..+valid] + round-trip KV4 spatial FP16 back!
                        qsa_cpu::ingestChunkKv4CpuAt(cpu12, layer, origins[ch], valids[ch], sparse,
                                                     origins[ch], pdState, *cb.kv4Store);
                        qsa_cpu::roundTripKv4ToPdStateCpu(cpu12, layer, origins[ch], valids[ch], pdState, *cb.kv4Store);
                        if (layer == 23u && sparse) {
                            qsa_cpu::captureL23ScoresKv4Cpu(origins[ch], valids[ch], arenas[ch], *cb.kv4Store);
                        }
                    } else if (sparse) {
                        // Part 2 (>18,424, sparse): ingest + stage Q8/K_zn for 10.41 TOPS NPU subMode=6!
                        // (Runs 100% overlapped behind NPU hc_ap(ch=1) / ffn_front(ch=0)!)
                        qsa_cpu::ingestChunkKv4Cpu(cpu12, layer, origins[ch], valids[ch], sparse, pdState, *cb.kv4Store);
                        qsa_cpu::prepareSubMode6InputsCpu(cpu12, layer, origins[ch], valids[ch],
                                                          arenas[ch], *cb.kv4Store, kv4Plan, nPf);
                    } else {
                        qsa_cpu::ingestChunkKv4Cpu(cpu12, layer, origins[ch], valids[ch], sparse, pdState, *cb.kv4Store);
                        qsa_cpu::runPanelsKv4Cpu(cpu12, layer, origins[ch], valids[ch], sparse, C, cb.w3Trunk,
                                                 layerBank, pdState, arenas[ch], *cb.kv4Store, cb.aw4Attn);
                    }
                };

                auto runKv4NpuAttnAndAo = [&](u32 ch, bool /*preStaged0*/) {
                    const u32 spFlag = spFlagFor(ch);
                    cb.setWorkSlot(cb.ctx, ch);
                    if (kv4Direct18k[ch]) {
                        // Part 1: 5.2 TFLOPS NPU subMode=2 over exact KV4-quantized pd_state[0..origin+valid-1]!
                        qsa_ref::Command c2{qsa_ref::commandMagic, origins[ch], valids[ch], layer, C, gen, ++nonce, spFlag, {}};
                        c2.reserved[0] = 2u;
                        double k2 = 0.0;
                        st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c2, k2);
                        st.qsaAoKernelMs += k2;
                    } else if (sparse) {
                        // Part 2a: 10.41 TOPS NPU subMode=6 (mad_s8s8 exact 4-head ReLU block scoring + 1-bit survivor mask)!
                        {
                            qsa_ref::Command c6{qsa_ref::commandMagic, origins[ch], valids[ch], layer, C, gen, ++nonce, spFlag, {}};
                            c6.reserved[0] = 6u;
                            c6.reserved[1] = kv4Plan.s6NBlocks;
                            c6.reserved[2] = kv4Plan.s6MaskStrideWords;
                            double k6 = 0.0;
                            st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c6, k6);
                            st.qsaAoKernelMs += k6;
                        }
                        // Part 2b: Exact CPU Top-508 rescore over ~2% survivors + (panelMask, subMask) grouping!
                        {
                            auto tf0 = Clock::now();
                            qsa_cpu::finishSubMode6PlanCpu(cpu12, layer, origins[ch], valids[ch],
                                                           arenas[ch], *cb.kv4Store, kv4Plan);
                            st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                        }
                        // Part 2c: 2-Slot Ping-Pong (NPU subMode=5(gi) || CPU stage(gi+1)), 0% CPU fallback!
                        const u32 qsaIdx = layer >> 2;
                        const u32 kvSlotPair[2] = {qsaIdx, qsaIdx ^ 1u};
                        const size_t nGroups = kv4Plan.groups.size();
                        if (nGroups > 0u) {
                            auto ts0 = Clock::now();
                            qsa_cpu::stageKv4GroupToNpuCpu(cpu12, layer, origins[ch], kv4Plan.groups[0],
                                                           pdState, arenas[ch], *cb.kv4Store, kv4Plan,
                                                           kvSlotPair[0], 0u);
                            st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();
                            for (size_t gi = 0u; gi < nGroups; ++gi) {
                                const auto &grp = kv4Plan.groups[gi];
                                const u32 curParity = static_cast<u32>(gi & 1u);
                                qsa_ref::Command c5{qsa_ref::commandMagic, origins[ch], valids[ch], layer, C, gen, ++nonce, spFlag, {}};
                                c5.reserved[0] = 5u | (1u << 3u) | (kvSlotPair[curParity] << 4u) |
                                                 (curParity << 8u) | (grp.passCtrl << 9u);
                                c5.reserved[1] = grp.gLo;
                                c5.reserved[2] = grp.gHi;
                                c5.reserved[3] = grp.uPastBlks;
                                if (gi + 1u < nGroups) {
                                    const u32 nxtParity = curParity ^ 1u;
                                    double w5 = 0.0, k5 = 0.0;
                                    auto tp0 = Clock::now();
                                    npuThread.launch([&, c5]() { w5 = cb.invokeQsaAo(cb.ctx, c5, k5); });
                                    qsa_cpu::stageKv4GroupToNpuCpu(cpu12, layer, origins[ch], kv4Plan.groups[gi + 1u],
                                                                   pdState, arenas[ch], *cb.kv4Store, kv4Plan,
                                                                   kvSlotPair[nxtParity], nxtParity);
                                    npuThread.wait();
                                    st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                                    st.qsaAoKernelMs += k5;
                                } else {
                                    double k5 = 0.0;
                                    st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c5, k5);
                                    st.qsaAoKernelMs += k5;
                                }
                            }
                        }
                    }
                    // AO projection -> arenas[ch]+248MiB
                    qsa_ref::Command c3{qsa_ref::commandMagic, origins[ch], valids[ch], layer, C, gen, ++nonce, spFlag, {}};
                    c3.reserved[0] = 3u;
                    double k3 = 0.0;
                    st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c3, k3);
                    st.qsaAoKernelMs += k3;
                };

                // Step 2a: Publish RoPE(ch=0, if >18K) -> NPU pf70_qsa_ao(subMode=1, ch=0, slot 0)
                publishKv4ChunkRope(0u);
                {
                    cb.setWorkSlot(cb.ctx, 0u);
                    qsa_ref::Command c1{qsa_ref::commandMagic, origins[0], valid0, layer, C, gen, ++nonce, spFlagFor(0u), {}};
                    c1.reserved[0] = 1u;
                    double k1 = 0.0;
                    st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c1, k1);
                    st.qsaAoKernelMs += k1;
                }
                // Step 2b (Overlap): NPU hc_ap(ch=1, slot 1) || CPU KV4 ingest + (round-trip or SDOT Top-508 + stage grp 0)!
                bool preStaged0 = false;
                {
                    cb.setWorkSlot(cb.ctx, 1u);
                    hc::Command hc1Cmd = makeHcCmd(layer, 1u, ++nonce);
                    double hc1W = 0.0, hc1K = 0.0;
                    auto tq0 = Clock::now();
                    npuThread.launch([&, hc1Cmd]() { hc1W = cb.invokeHcAp(cb.ctx, hc1Cmd, hc1K); });
                    prepKv4ChunkCpu(0u, preStaged0);
                    npuThread.wait();
                    st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tq0).count();
                    st.hcApWallMs += hc1W;
                    st.hcApKernelMs += hc1K;
                }
                // Step 2c..5: Part-2 pipelined fast path overlaps c3(ch=0)||prepKv4(ch=1),
                // c6(ch=1)||post_mid(ch=0), and ffn_front(ch=0)||finish6(ch=1)+stage0(ch=1)!
                if (!kv4Direct18k[0] && !kv4Direct18k[1] && sparse) {
                    auto stageC5 = [&](u32 ch, size_t bi) {
                        qsa_cpu::stageKv4Batch(cpu12, layer, origins[ch], bi, pdState, arenas[ch], *cb.kv4Store, kv4Plan);
                    };
                    auto runC5Groups = [&](u32 ch, bool preStaged0Local) {
                        const u32 spFlag = spFlagFor(ch);
                        cb.setWorkSlot(cb.ctx, ch);
                        const size_t nBatches = kv4Plan.batches.size();
                        require(nBatches != 0u);
                        if (!preStaged0Local) {
                            auto ts0 = Clock::now();
                            stageC5(ch, 0u);
                            st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();
                        }
                        for (size_t bi = 0u; bi < nBatches; ++bi) {
                            qsa_ref::Command c5{qsa_ref::commandMagic, origins[ch], valids[ch], layer, C, gen, ++nonce, spFlag, {}};
                            kv4Plan.batchCommand(c5.reserved, layer, bi);
                            if (bi + 1u < nBatches) {
                                double k5 = 0.0;
                                auto tp0 = Clock::now();
                                npuThread.launch([&, c5]() { cb.invokeQsaAo(cb.ctx, c5, k5); });
                                stageC5(ch, bi + 1u);
                                npuThread.wait();
                                st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                                st.qsaAoKernelMs += k5;
                            } else {
                                double k5 = 0.0;
                                st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c5, k5);
                                st.qsaAoKernelMs += k5;
                            }
                        }
                    };

                    // ch=0: c6(0) -> finish6(0) -> c5(0)
                    {
                        cb.setWorkSlot(cb.ctx, 0u);
                        qsa_ref::Command c6{qsa_ref::commandMagic, origins[0], valid0, layer, C, gen, ++nonce, spFlagFor(0u), {}};
                        kv4Plan.scoreCommand(c6.reserved);
                        double k6 = 0.0;
                        st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c6, k6);
                        st.qsaAoKernelMs += k6;
                    }
                    {
                        auto tf0 = Clock::now();
                        qsa_cpu::finishSubMode6PlanCpu(cpu12, layer, origins[0], valid0,
                                                       arenas[0], *cb.kv4Store, kv4Plan);
                        st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                    }
                    runC5Groups(0u, false);

                    // Step 3a: Publish RoPE(ch=1) -> NPU c1(ch=1, slot 1) (pdState[qsaIdx] is now free!)
                    publishKv4ChunkRope(1u);
                    {
                        cb.setWorkSlot(cb.ctx, 1u);
                        qsa_ref::Command c1{qsa_ref::commandMagic, origins[1], valid1, layer, C, gen, ++nonce, spFlagFor(1u), {}};
                        c1.reserved[0] = 1u;
                        double k1 = 0.0;
                        st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c1, k1);
                        st.qsaAoKernelMs += k1;
                    }
                    // Step 3b (Overlap): NPU c3(ch=0, slot 0) || CPU prepKv4(ch=1, slot 1)!
                    bool preStaged1 = false;
                    {
                        cb.setWorkSlot(cb.ctx, 0u);
                        qsa_ref::Command c3{qsa_ref::commandMagic, origins[0], valid0, layer, C, gen, ++nonce, spFlagFor(0u), {}};
                        c3.reserved[0] = 3u;
                        double w3 = 0.0, k3 = 0.0;
                        auto tp0 = Clock::now();
                        npuThread.launch([&, c3]() { w3 = cb.invokeQsaAo(cb.ctx, c3, k3); });
                        prepKv4ChunkCpu(1u, preStaged1);
                        npuThread.wait();
                        st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                        st.qsaAoKernelMs += k3;
                    }
                    // Step 4a (Overlap): NPU c6(ch=1, slot 1) || CPU post_mid(ch=0, slot 0)!
                    {
                        cb.setWorkSlot(cb.ctx, 1u);
                        qsa_ref::Command c6{qsa_ref::commandMagic, origins[1], valid1, layer, C, gen, ++nonce, spFlagFor(1u), {}};
                        kv4Plan.scoreCommand(c6.reserved);
                        double w6 = 0.0, k6 = 0.0;
                        npuThread.launch([&, c6]() { w6 = cb.invokeQsaAo(cb.ctx, c6, k6); });
                        st.postMidGpuMs += cb.invokePostMid248Slot(cb.ctx, 0u, layer, valid0);
                        npuThread.wait();
                        st.qsaAoWallMs += w6;
                        st.qsaAoKernelMs += k6;
                    }
                    // Step 4b (Overlap): NPU ffn_front+shared(ch=0, slot 0) || CPU finish6(ch=1) + stage0(ch=1)!
                    {
                        cb.setWorkSlot(cb.ctx, 0u);
                        M6Command f0Cmd{13, gen, ++nonce, layer, origins[0], valid0, padded0, C, fOpt0, 1u | fAw4Opt1, 0u, {}};
                        double f0W = 0.0, f0K = 0.0;
                        auto tf1 = Clock::now();
                        npuThread.launch([&, f0Cmd]() { f0W = cb.invokeFfnMoe(cb.ctx, f0Cmd, f0K); });
                        qsa_cpu::finishSubMode6PlanCpu(cpu12, layer, origins[1], valid1,
                                                       arenas[1], *cb.kv4Store, kv4Plan);
                        require(!kv4Plan.batches.empty());
                        stageC5(1u, 0u);
                        npuThread.wait();
                        const double ovWall = std::chrono::duration<double, std::milli>(Clock::now() - tf1).count();
                        st.qsaAoWallMs += std::max(0.0, ovWall - f0W);
                        st.ffnFrontRouterWallMs += f0W;
                        st.ffnFrontRouterKernelMs += f0K;
                        st.ffnFrontWallMs += f0W;
                        st.ffnFrontKernelMs += f0K;
                    }
                    // Step 5: NPU c5(ch=1, grp 0 already staged!) -> c3(ch=1) -> post_mid(ch=1)
                    runC5Groups(1u, true);
                    {
                        cb.setWorkSlot(cb.ctx, 1u);
                        qsa_ref::Command c3{qsa_ref::commandMagic, origins[1], valid1, layer, C, gen, ++nonce, spFlagFor(1u), {}};
                        c3.reserved[0] = 3u;
                        double k3 = 0.0;
                        st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c3, k3);
                        st.qsaAoKernelMs += k3;
                    }
                    st.postMidGpuMs += cb.invokePostMid248Slot(cb.ctx, 1u, layer, valid1);
                } else {
                    // Step 2c: NPU QSA Attention (subMode=2 or subMode=5) + AO (subMode=3) for ch=0 (slot 0)
                    runKv4NpuAttnAndAo(0u, preStaged0);

                    // Step 3 (Overlap): Publish RoPE(ch=1, if >18K) -> NPU pf70_qsa_ao(subMode=1, ch=1, slot 1) || CPU post_mid(ch=0, slot 0)!
                    publishKv4ChunkRope(1u);
                    {
                        cb.setWorkSlot(cb.ctx, 1u);
                        qsa_ref::Command c1{qsa_ref::commandMagic, origins[1], valid1, layer, C, gen, ++nonce, spFlagFor(1u), {}};
                        c1.reserved[0] = 1u;
                        double w1 = 0.0, k1 = 0.0;
                        npuThread.launch([&, c1]() { w1 = cb.invokeQsaAo(cb.ctx, c1, k1); });
                        st.postMidGpuMs += cb.invokePostMid248Slot(cb.ctx, 0u, layer, valid0);
                        npuThread.wait();
                        st.qsaAoWallMs += w1;
                        st.qsaAoKernelMs += k1;
                    }
                    // Step 4 (Overlap): NPU ffn_front+shared(ch=0, slot 0) || CPU KV4 ingest + (round-trip or SDOT Top-508 + stage grp 0) for ch=1!
                    bool preStaged1 = false;
                    {
                        cb.setWorkSlot(cb.ctx, 0u);
                        M6Command f0Cmd{13, gen, ++nonce, layer, origins[0], valid0, padded0, C, fOpt0, 1u | fAw4Opt1, 0u, {}};
                        double f0W = 0.0, f0K = 0.0;
                        auto tq1 = Clock::now();
                        npuThread.launch([&, f0Cmd]() { f0W = cb.invokeFfnMoe(cb.ctx, f0Cmd, f0K); });
                        prepKv4ChunkCpu(1u, preStaged1);
                        npuThread.wait();
                        st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tq1).count();
                        st.ffnFrontRouterWallMs += f0W;
                        st.ffnFrontRouterKernelMs += f0K;
                        st.ffnFrontWallMs += f0W;
                        st.ffnFrontKernelMs += f0K;
                    }
                    // Step 5: NPU QSA Attention (subMode=2 or subMode=5) + AO (subMode=3) for ch=1 (slot 1) -> CPU post_mid(ch=1, slot 1)
                    runKv4NpuAttnAndAo(1u, preStaged1);
                    st.postMidGpuMs += cb.invokePostMid248Slot(cb.ctx, 1u, layer, valid1);
                }
            } else {
                // Step 2: GDN / QSA for ch=0 (slot 0)
                runGdnOrQsa(layer, 0u);

                // Step 3 (Overlap A): NPU hc_ap(ch=1, slot 1) || CPU post_mid(ch=0, slot 0)!
                {
                    cb.setWorkSlot(cb.ctx, 1u);
                    hc::Command hc1Cmd = makeHcCmd(layer, 1u, ++nonce);
                    double hc1W = 0.0, hc1K = 0.0;
                    npuThread.launch([&, hc1Cmd]() { hc1W = cb.invokeHcAp(cb.ctx, hc1Cmd, hc1K); });
                    st.postMidGpuMs += cb.invokePostMid248Slot(cb.ctx, 0u, layer, valid0);
                    npuThread.wait();
                    st.hcApWallMs += hc1W;
                    st.hcApKernelMs += hc1K;
                }
                if (cb.onPrefillTapChunk && layer >= 20u && layer <= 36u && (layer % 4u) == 0u) {
                    cb.onPrefillTapChunk(cb.ctx, 1u, layer, origins[1], valid1, nPf, arenas[1]);
                }

                // Step 4: GDN / QSA for ch=1 (slot 1)
                runGdnOrQsa(layer, 1u);

                // Step 5 (Overlap B): NPU ffn_front+shared(ch=0, slot 0, opt2=0) || CPU post_mid(ch=1, slot 1)!
                {
                    cb.setWorkSlot(cb.ctx, 0u);
                    M6Command f0Cmd{13, gen, ++nonce, layer, origins[0], valid0, padded0, C, fOpt0, 1u | fAw4Opt1, 0u, {}};
                    double f0W = 0.0, f0K = 0.0;
                    npuThread.launch([&, f0Cmd]() { f0W = cb.invokeFfnMoe(cb.ctx, f0Cmd, f0K); });
                    st.postMidGpuMs += cb.invokePostMid248Slot(cb.ctx, 1u, layer, valid1);
                    npuThread.wait();
                    st.ffnFrontRouterWallMs += f0W;
                    st.ffnFrontRouterKernelMs += f0K;
                    st.ffnFrontWallMs += f0W;
                    st.ffnFrontKernelMs += f0K;
                }
            }

            // Step 6 (Overlap C): NPU ffn_front(ch=1, slot 1, opt2=useAsyncSh?1:0) || CPU route+plan+pack(ch=0, w0..w1)!
            {
                cb.setWorkSlot(cb.ctx, 1u);
                M6Command f1Cmd{13, gen, ++nonce, layer, origins[1], valid1, padded1, C, fOpt0, 1u | fAw4Opt1, useAsyncSh ? 1u : 0u, {}};
                double f1W = 0.0, f1K = 0.0;
                npuThread.launch([&, f1Cmd]() { f1W = cb.invokeFfnMoe(cb.ctx, f1Cmd, f1K); });
                routePlanPackInit(layer, 0u, /*allowSetSlot=*/false);
                npuThread.wait();
                st.ffnFrontRouterWallMs += f1W;
                st.ffnFrontRouterKernelMs += f1K;
                st.ffnFrontWallMs += f1W;
                st.ffnFrontKernelMs += f1K;
            }

            // Step 7: ch=0 Routed Wave on slot 0 || CPU route+plan+pack(ch=1, w0..w1) on slot 1 + fold/pack(ch=0)!
            bool firstFold0 = true;
            bool hasPendingLast0 = false;
            u32 lastPar0 = 0u, lastReal0 = 0u, lastPad0 = 0u;
            const csr::GpuFoldEntry *lastFoldTbl0 = nullptr;
            bool ch1Prepared = false;
            {
                cb.setWorkSlot(cb.ctx, 0u);
                float *blk0 = hostBlockBuf.data();
                const auto &waves0 = wavesCh[0];
                size_t lastNonEmpty0 = SIZE_MAX;
                for (size_t wvi = 0; wvi < waves0.size(); ++wvi)
                    if (!waves0[wvi].windows.empty()) lastNonEmpty0 = wvi;

                for (size_t waveIdx = 0; waveIdx < waves0.size(); ++waveIdx) {
                    const auto &wave = waves0[waveIdx];
                    liveSlots[layer] = wave.after;
                    const size_t nW = wave.windows.size();
                    if (!nW) continue;
                    const bool useDb = kEnablePersistentDoorbells && (nW >= 2u && nW <= 64u);
                    if (waveIdx > 0u) {
                        packWinChunk(0u, csrCh[0], wave.windows[0], /*allowSetSlot=*/true);
                        if (useDb) packWinChunk(0u, csrCh[0], wave.windows[1], /*allowSetSlot=*/true);
                    }
                    if (useDb) {
                        constexpr size_t kDbInBase  = 344ULL * MiB + 6064ULL * KiB;
                        constexpr size_t kDbOutBase = 344ULL * MiB + 6068ULL * KiB;
                        const u32 loopNonce = ++nonce;
                        const u32 tickBase  = 0x5A000000u | ((loopNonce & 0xFFFFu) << 8u);
                        std::memset(arenas[0] + kDbInBase,  0, nW * 64u);
                        std::memset(arenas[0] + kDbOutBase, 0, nW * 64u);
                        csr::civacNoBar(arenas[0], kDbInBase,  nW * 64u);
                        csr::civacNoBar(arenas[0], kDbOutBase, nW * 64u);
                        csr::civacBarrier();

                        auto ringDbIn0 = [&](size_t wi) {
                            const auto &c = wave.windows[wi];
                            auto *p = reinterpret_cast<volatile u32*>(arenas[0] + kDbInBase + wi * 64u);
                            p[1] = c.ordinal & 1u;
                            p[2] = c.real;
                            p[3] = c.padded;
                            p[4] = u32(c.fragments.size());
                            p[5] = ring[0].count ? ring[0].selector(c.ordinal) : 0u;
#if defined(__aarch64__)
                            asm volatile("dmb ishst" ::: "memory");
#endif
                            std::atomic_thread_fence(std::memory_order_release);
                            p[0] = tickBase | u32(wi + 1u);
                            csr::civacNoBar(arenas[0], kDbInBase + wi * 64u, 64u);
                            csr::civacBarrier();
                        };
                        auto abortDbIn0 = [&](size_t fromWi) {
                            for (size_t k = fromWi; k < nW; ++k) {
                                auto *p = reinterpret_cast<volatile u32*>(arenas[0] + kDbInBase + k * 64u);
                                p[0] = 0xDEADBEEFu;
                                csr::civacNoBar(arenas[0], kDbInBase + k * 64u, 64u);
                            }
                            csr::civacBarrier();
                        };
                        auto waitDbOut0 = [&](size_t wi, const std::atomic<bool> &npuDone) -> bool {
                            const u32 wantTick = tickBase | u32(wi + 1u);
                            auto *p = reinterpret_cast<volatile u32*>(arenas[0] + kDbOutBase + wi * 64u);
                            const auto deadline = Clock::now() + std::chrono::milliseconds(500);
                            for (u32 sp = 0u; ; ++sp) {
                                csr::civacNoBar(arenas[0], kDbOutBase + wi * 64u, 64u);
                                csr::civacBarrier();
                                std::atomic_thread_fence(std::memory_order_acquire);
                                const u32 got = p[0];
                                if (got == wantTick) return true;
                                if (got == 0xDEAD0001u) return false;
                                if (npuDone.load(std::memory_order_acquire)) {
                                    csr::civacNoBar(arenas[0], kDbOutBase + wi * 64u, 64u);
                                    csr::civacBarrier();
                                    return p[0] == wantTick;
                                }
                                if ((sp & 1023u) == 1023u && Clock::now() > deadline) return false;
                                csr::spinYield();
                            }
                        };

                        ringDbIn0(0u);
                        ringDbIn0(1u);
                        M6Command rCmd{13, gen, loopNonce, layer, 0, u32(nW), 128u, C, rLoopOpt0, 0u, u32(nW), {}};
                        double wWall = 0.0, wKern = 0.0;
                        std::atomic<bool> npuDone{false};
                        npuThread.launch([&, rCmd]() {
                            wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern);
                            npuDone.store(true, std::memory_order_release);
                        });
                        // Both DB_IN[0] and DB_IN[1] are ALREADY rung (~8.8 ms uninterrupted NPU runway)!
                        // Hide 100% of ch=1 route+plan+pack(w0..w1) (~4.5 ms) into slot 1 right here!
                        if (!ch1Prepared) {
                            routePlanPackInit(layer, 1u, /*allowSetSlot=*/false);
                            ch1Prepared = true;
                        }
                        bool dbOk = true;
                        for (size_t wi = 0u; wi + 1u < nW; ++wi) {
                            if (!waitDbOut0(wi, npuDone)) {
                                abortDbIn0(wi + 2u);
                                dbOk = false;
                                break;
                            }
                            if (ring[0].count) {
                                if (wi + 2u < nW) {
                                    packWinChunk(0u, csrCh[0], wave.windows[wi + 2u], false);
                                    ringDbIn0(wi + 2u);
                                }
                                foldCompleted(0u, wave.windows, u32(wi), firstFold0);
                                continue;
                            }
                            const auto &doneCut = wave.windows[wi];
                            const u32 dPar = doneCut.ordinal & 1u;
                            {
                                auto tf0 = Clock::now();
                                csr::foldWindowToHost(
                                    cpu12, arenas[0], dPar, doneCut.real,
                                    hostFoldTbl[doneCut.ordinal % 3u].data(), valid0,
                                    blk0, /*initFromSharedDma=*/firstFold0, /*zeroInitHost=*/false, doneCut.padded);
                                firstFold0 = false;
                                st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                            }
                            if (wi + 2u < nW) {
                                packWinChunk(0u, csrCh[0], wave.windows[wi + 2u], /*allowSetSlot=*/false);
                                ringDbIn0(wi + 2u);
                            }
                        }
                        npuThread.wait();
                        require(dbOk);
                        st.ffnRoutedWallMs += wWall;
                        st.ffnRoutedKernelMs += wKern;
                        st.routedWindows += u32(nW);
                    } else {
                        for (size_t wi = 0u; wi < nW; ++wi) {
                            const auto &cut = wave.windows[wi];
                            const u32 par = cut.ordinal & 1u;
                            M6Command rCmd{13, gen, ++nonce, layer, 0, cut.real, cut.padded, C, rOpt0, par, u32(cut.fragments.size()), {}};
                            double wWall = 0.0, wKern = 0.0;
                            const bool doPrepCh1 = (!ch1Prepared && wi == 0u);
                            if (doPrepCh1 || wi > 0u || wi + 1u < nW) {
                                npuThread.launch([&, rCmd]() { wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern); });
                                if (doPrepCh1) {
                                    routePlanPackInit(layer, 1u, /*allowSetSlot=*/false);
                                    ch1Prepared = true;
                                }
                                if (wi > 0u) {
                                    const auto &prevCut = wave.windows[wi - 1u];
                                    const u32 pPar = prevCut.ordinal & 1u;
                                    auto tf0 = Clock::now();
                                    csr::foldWindowToHost(
                                        cpu12, arenas[0], pPar, prevCut.real,
                                        hostFoldTbl[prevCut.ordinal % 3u].data(), valid0,
                                        blk0, /*initFromSharedDma=*/firstFold0, /*zeroInitHost=*/false, prevCut.padded);
                                    firstFold0 = false;
                                    st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                                }
                                if (wi + 1u < nW) {
                                    packWinChunk(0u, csrCh[0], wave.windows[wi + 1u], /*allowSetSlot=*/false);
                                }
                                npuThread.wait();
                            } else {
                                wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern);
                            }
                            st.ffnRoutedWallMs += wWall;
                            st.ffnRoutedKernelMs += wKern;
                            ++st.routedWindows;
                        }
                    }
                    const auto &lastCut = wave.windows[nW - 1u];
                    const u32 lPar = lastCut.ordinal & 1u;
                    if (waveIdx == lastNonEmpty0) {
                        hasPendingLast0 = true;
                        lastPar0 = lPar;
                        lastReal0 = lastCut.real;
                        lastPad0 = lastCut.padded;
                        lastFoldTbl0 = hostFoldTbl[lastCut.ordinal % 3u].data();
                    } else {
                        auto tf0 = Clock::now();
                        csr::foldWindowToHost(
                            cpu12, arenas[0], lPar, lastCut.real,
                            hostFoldTbl[lastCut.ordinal % 3u].data(), valid0,
                            blk0, /*initFromSharedDma=*/firstFold0, /*zeroInitHost=*/false, lastCut.padded);
                        firstFold0 = false;
                        st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                    }
                }
                if (!ch1Prepared) {
                    routePlanPackInit(layer, 1u, /*allowSetSlot=*/true);
                    ch1Prepared = true;
                }
            }

            // Step 8: NPU chains [shared(ch=1, slot 1) -> ch=1 Routed Wave (slot 1)] ||
            //         CPU runs finishPostFusedSlot(ch=0, slot 0) (ZERO copyLastOutToHost!) + folds/packs ch=1!
            FusedPostArgs fArgs0{};
            fArgs0.hostBlock = firstFold0 ? nullptr : hostBlockBuf.data();
            fArgs0.initFromSharedDma = firstFold0;
            fArgs0.routedArena = hasPendingLast0 ? arenas[0] : nullptr;
            fArgs0.lastPar = lastPar0;
            fArgs0.lastCutReal = lastReal0;
            fArgs0.lastCutPadded = lastPad0;
            fArgs0.lastFoldTbl = hasPendingLast0 ? lastFoldTbl0 : nullptr;
            fArgs0.lastOutHostOverride = nullptr;
            fArgs0.bulkInvLastOut = true;
            fArgs0.tokBase = 0u;
            fuseSuffix(0u, fArgs0);

            bool post0Done = false;
            bool firstFold1 = true;
            bool hasPendingLast1 = false;
            u32 lastPar1 = 0u, lastReal1 = 0u, lastPad1 = 0u;
            const csr::GpuFoldEntry *lastFoldTbl1 = nullptr;
            {
                cb.setWorkSlot(cb.ctx, 1u);
                float *blk1 = hostBlockBuf.data() + 4096ULL * 2048ULL;
                const auto &waves1 = wavesCh[1];
                size_t lastNonEmpty1 = SIZE_MAX;
                for (size_t wvi = 0; wvi < waves1.size(); ++wvi)
                    if (!waves1[wvi].windows.empty()) lastNonEmpty1 = wvi;

                bool sh1Pending = useAsyncSh;
                M6Command sh1Cmd{13, gen, sh1Pending ? ++nonce : 0u, layer, origins[1], valid1, padded1, C, fOpt0, 1u | fAw4Opt1, 2u, {}};

                for (size_t waveIdx = 0; waveIdx < waves1.size(); ++waveIdx) {
                    const auto &wave = waves1[waveIdx];
                    liveSlots[layer] = wave.after;
                    const size_t nW = wave.windows.size();
                    if (!nW) continue;
                    const bool useDb = kEnablePersistentDoorbells && (nW >= 2u && nW <= 64u);
                    if (waveIdx > 0u) {
                        packWinChunk(1u, csrCh[1], wave.windows[0], /*allowSetSlot=*/true);
                        if (useDb) packWinChunk(1u, csrCh[1], wave.windows[1], /*allowSetSlot=*/true);
                    }
                    if (useDb) {
                        constexpr size_t kDbInBase  = 344ULL * MiB + 6064ULL * KiB;
                        constexpr size_t kDbOutBase = 344ULL * MiB + 6068ULL * KiB;
                        const u32 loopNonce = ++nonce;
                        const u32 tickBase  = 0x5A000000u | ((loopNonce & 0xFFFFu) << 8u);
                        std::memset(arenas[1] + kDbInBase,  0, nW * 64u);
                        std::memset(arenas[1] + kDbOutBase, 0, nW * 64u);
                        csr::civacNoBar(arenas[1], kDbInBase,  nW * 64u);
                        csr::civacNoBar(arenas[1], kDbOutBase, nW * 64u);
                        csr::civacBarrier();

                        auto ringDbIn1 = [&](size_t wi) {
                            const auto &c = wave.windows[wi];
                            auto *p = reinterpret_cast<volatile u32*>(arenas[1] + kDbInBase + wi * 64u);
                            p[1] = c.ordinal & 1u;
                            p[2] = c.real;
                            p[3] = c.padded;
                            p[4] = u32(c.fragments.size());
                            p[5] = ring[1].count ? ring[1].selector(c.ordinal) : 0u;
#if defined(__aarch64__)
                            asm volatile("dmb ishst" ::: "memory");
#endif
                            std::atomic_thread_fence(std::memory_order_release);
                            p[0] = tickBase | u32(wi + 1u);
                            csr::civacNoBar(arenas[1], kDbInBase + wi * 64u, 64u);
                            csr::civacBarrier();
                        };
                        auto abortDbIn1 = [&](size_t fromWi) {
                            for (size_t k = fromWi; k < nW; ++k) {
                                auto *p = reinterpret_cast<volatile u32*>(arenas[1] + kDbInBase + k * 64u);
                                p[0] = 0xDEADBEEFu;
                                csr::civacNoBar(arenas[1], kDbInBase + k * 64u, 64u);
                            }
                            csr::civacBarrier();
                        };
                        auto waitDbOut1 = [&](size_t wi, const std::atomic<bool> &npuDone) -> bool {
                            const u32 wantTick = tickBase | u32(wi + 1u);
                            auto *p = reinterpret_cast<volatile u32*>(arenas[1] + kDbOutBase + wi * 64u);
                            const auto deadline = Clock::now() + std::chrono::milliseconds(500);
                            for (u32 sp = 0u; ; ++sp) {
                                csr::civacNoBar(arenas[1], kDbOutBase + wi * 64u, 64u);
                                csr::civacBarrier();
                                std::atomic_thread_fence(std::memory_order_acquire);
                                const u32 got = p[0];
                                if (got == wantTick) return true;
                                if (got == 0xDEAD0001u) return false;
                                if (npuDone.load(std::memory_order_acquire)) {
                                    csr::civacNoBar(arenas[1], kDbOutBase + wi * 64u, 64u);
                                    csr::civacBarrier();
                                    return p[0] == wantTick;
                                }
                                if ((sp & 1023u) == 1023u && Clock::now() > deadline) return false;
                                csr::spinYield();
                            }
                        };

                        ringDbIn1(0u);
                        ringDbIn1(1u);
                        M6Command rCmd{13, gen, loopNonce, layer, 0, u32(nW), 128u, C, rLoopOpt0, 0u, u32(nW), {}};
                        const bool runShNow = sh1Pending;
                        sh1Pending = false;
                        double shW = 0.0, shK = 0.0, wWall = 0.0, wKern = 0.0;
                        std::atomic<bool> npuDone{false};
                        npuThread.launch([&, runShNow, sh1Cmd, rCmd]() {
                            if (runShNow) shW = cb.invokeFfnMoe(cb.ctx, sh1Cmd, shK);
                            wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern);
                            npuDone.store(true, std::memory_order_release);
                        });
                        // NPU runs [shared(ch=1) (~2.5ms) + Win 0 (~4.4ms) + Win 1 (~4.4ms) = ~11.3ms] on slot 1!
                        // CPU hides 100% of finishPostFusedSlot(ch=0, slot 0) (~8.6ms) right underneath!
                        if (!post0Done) {
                            st.postGpuMs += cb.finishPostFusedSlot(cb.ctx, 0u, layer, valid0, fArgs0);
                            post0Done = true;
                        }
                        bool dbOk = true;
                        for (size_t wi = 0u; wi + 1u < nW; ++wi) {
                            if (!waitDbOut1(wi, npuDone)) {
                                abortDbIn1(wi + 2u);
                                dbOk = false;
                                break;
                            }
                            if (ring[1].count) {
                                if (wi + 2u < nW) {
                                    packWinChunk(1u, csrCh[1], wave.windows[wi + 2u], false);
                                    ringDbIn1(wi + 2u);
                                }
                                foldCompleted(1u, wave.windows, u32(wi), firstFold1);
                                continue;
                            }
                            const auto &doneCut = wave.windows[wi];
                            const u32 dPar = doneCut.ordinal & 1u;
                            {
                                auto tf0 = Clock::now();
                                csr::foldWindowToHost(
                                    cpu12, arenas[1], dPar, doneCut.real,
                                    hostFoldTbl[doneCut.ordinal % 3u].data() + 4096ULL * 8ULL, valid1,
                                    blk1, /*initFromSharedDma=*/firstFold1, /*zeroInitHost=*/false, doneCut.padded);
                                firstFold1 = false;
                                st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                            }
                            if (wi + 2u < nW) {
                                packWinChunk(1u, csrCh[1], wave.windows[wi + 2u], /*allowSetSlot=*/false);
                                ringDbIn1(wi + 2u);
                            }
                        }
                        npuThread.wait();
                        require(dbOk);
                        if (runShNow) {
                            st.sharedNpuWallMs += shW;
                            st.sharedNpuKernelMs += shK;
                            st.ffnFrontWallMs += shW;
                            st.ffnFrontKernelMs += shK;
                        }
                        st.ffnRoutedWallMs += wWall;
                        st.ffnRoutedKernelMs += wKern;
                        st.routedWindows += u32(nW);
                    } else {
                        for (size_t wi = 0u; wi < nW; ++wi) {
                            const auto &cut = wave.windows[wi];
                            const u32 par = cut.ordinal & 1u;
                            M6Command rCmd{13, gen, ++nonce, layer, 0, cut.real, cut.padded, C, rOpt0, par, u32(cut.fragments.size()), {}};
                            const bool runShNow = (sh1Pending && wi == 0u);
                            if (runShNow) sh1Pending = false;
                            double shW = 0.0, shK = 0.0, wWall = 0.0, wKern = 0.0;
                            const bool runPost0Now = (!post0Done && wi == 0u);
                            if (runPost0Now || wi > 0u || wi + 1u < nW || runShNow) {
                                npuThread.launch([&, runShNow, sh1Cmd, rCmd]() {
                                    if (runShNow) shW = cb.invokeFfnMoe(cb.ctx, sh1Cmd, shK);
                                    wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern);
                                });
                                if (runPost0Now) {
                                    st.postGpuMs += cb.finishPostFusedSlot(cb.ctx, 0u, layer, valid0, fArgs0);
                                    post0Done = true;
                                }
                                if (wi > 0u) {
                                    const auto &prevCut = wave.windows[wi - 1u];
                                    const u32 pPar = prevCut.ordinal & 1u;
                                    auto tf0 = Clock::now();
                                    csr::foldWindowToHost(
                                        cpu12, arenas[1], pPar, prevCut.real,
                                        hostFoldTbl[prevCut.ordinal % 3u].data() + 4096ULL * 8ULL, valid1,
                                        blk1, /*initFromSharedDma=*/firstFold1, /*zeroInitHost=*/false, prevCut.padded);
                                    firstFold1 = false;
                                    st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                                }
                                if (wi + 1u < nW) {
                                    packWinChunk(1u, csrCh[1], wave.windows[wi + 1u], /*allowSetSlot=*/false);
                                }
                                npuThread.wait();
                            } else {
                                wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern);
                            }
                            if (runShNow) {
                                st.sharedNpuWallMs += shW;
                                st.sharedNpuKernelMs += shK;
                                st.ffnFrontWallMs += shW;
                                st.ffnFrontKernelMs += shK;
                            }
                            st.ffnRoutedWallMs += wWall;
                            st.ffnRoutedKernelMs += wKern;
                            ++st.routedWindows;
                        }
                    }
                    const auto &lastCut = wave.windows[nW - 1u];
                    const u32 lPar = lastCut.ordinal & 1u;
                    if (waveIdx == lastNonEmpty1) {
                        hasPendingLast1 = true;
                        lastPar1 = lPar;
                        lastReal1 = lastCut.real;
                        lastPad1 = lastCut.padded;
                        lastFoldTbl1 = hostFoldTbl[lastCut.ordinal % 3u].data() + 4096ULL * 8ULL;
                    } else {
                        auto tf0 = Clock::now();
                        csr::foldWindowToHost(
                            cpu12, arenas[1], lPar, lastCut.real,
                            hostFoldTbl[lastCut.ordinal % 3u].data() + 4096ULL * 8ULL, valid1,
                            blk1, /*initFromSharedDma=*/firstFold1, /*zeroInitHost=*/false, lastCut.padded);
                        firstFold1 = false;
                        st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                    }
                }
                if (sh1Pending) {
                    double shK = 0.0;
                    const double shW = cb.invokeFfnMoe(cb.ctx, sh1Cmd, shK);
                    st.sharedNpuWallMs += shW;
                    st.sharedNpuKernelMs += shK;
                    st.ffnFrontWallMs += shW;
                    st.ffnFrontKernelMs += shK;
                }
                if (!post0Done) {
                    st.postGpuMs += cb.finishPostFusedSlot(cb.ctx, 0u, layer, valid0, fArgs0);
                    post0Done = true;
                }
            }

            // Step 9 (Overlap D): NPU hc_ap(layer+1, ch=0, slot 0) || CPU finishPostFusedSlot(ch=1, slot 1)!
            // On layer == 0, copy PLE ch=0 into slot 0 first (already free!), launch hc_ap(1, ch=0),
            // and hide BOTH finishPostFusedSlot(ch=1, layer=0) AND PLE ch=1 copy behind hc_ap(1, ch=0)!
            FusedPostArgs fArgs1{};
            fArgs1.hostBlock = firstFold1 ? nullptr : (hostBlockBuf.data() + 4096ULL * 2048ULL);
            fArgs1.initFromSharedDma = firstFold1;
            fArgs1.routedArena = hasPendingLast1 ? arenas[1] : nullptr;
            fArgs1.lastPar = lastPar1;
            fArgs1.lastCutReal = lastReal1;
            fArgs1.lastCutPadded = lastPad1;
            fArgs1.lastFoldTbl = hasPendingLast1 ? lastFoldTbl1 : nullptr;
            fArgs1.lastOutHostOverride = nullptr;
            fArgs1.bulkInvLastOut = true;
            fArgs1.tokBase = 0u;
            fuseSuffix(1u, fArgs1);

            if (layer == 0u) {
                if (pleThread.joinable()) {
                    pleThread.join();
                    st.pleGatherMs += pleAsyncMs;
                    if (pleErr) { auto e = pleErr; pleErr = nullptr; std::rethrow_exception(e); }
                }
                copyPleChunk(0u, /*allowSetSlot=*/true);
                cb.setWorkSlot(cb.ctx, 0u);
                hc::Command nextHc0 = makeHcCmd(1u, 0u, ++nonce);
                double nextHcW = 0.0, nextHcK = 0.0;
                npuThread.launch([&, nextHc0]() { nextHcW = cb.invokeHcAp(cb.ctx, nextHc0, nextHcK); });
                st.postGpuMs += cb.finishPostFusedSlot(cb.ctx, 1u, 0u, valid1, fArgs1);
                copyPleChunk(1u, /*allowSetSlot=*/false);
                npuThread.wait();
#if !(defined(__OHOS__) && defined(__aarch64__))
                cb.setWorkSlot(cb.ctx, 1u);
                cb.syncWork(cb.ctx, 248ULL * MiB, size_t(padded1) * 8192ULL, false);
                cb.setWorkSlot(cb.ctx, 0u);
#endif
                st.hcApWallMs += nextHcW;
                st.hcApKernelMs += nextHcK;
                hc0PreDone = true;
            } else if (layer + 1u < 40u) {
                cb.setWorkSlot(cb.ctx, 0u);
                hc::Command nextHc0 = makeHcCmd(layer + 1u, 0u, ++nonce);
                double nextHcW = 0.0, nextHcK = 0.0;
                npuThread.launch([&, nextHc0]() { nextHcW = cb.invokeHcAp(cb.ctx, nextHc0, nextHcK); });
                st.postGpuMs += cb.finishPostFusedSlot(cb.ctx, 1u, layer, valid1, fArgs1);
                npuThread.wait();
                st.hcApWallMs += nextHcW;
                st.hcApKernelMs += nextHcK;
                hc0PreDone = true;
            } else {
                st.postGpuMs += cb.finishPostFusedSlot(cb.ctx, 1u, layer, valid1, fArgs1);
            }
        }

        if (isFinalPass) {
            if (full) {
                cb.setWorkSlot(cb.ctx, 1u);
                cb.syncWork(cb.ctx, size_t(valid1 - 1u) * 32768ULL, 32768ULL, true);
                std::memcpy(pdState + 104857600ULL, arenas[1] + size_t(valid1 - 1u) * 32768ULL, 32768ULL);
                cb.syncState(cb.ctx, 104857600ULL, 32768ULL, false);
            }
            const u32 wStart = nPf > 2048u ? (nPf - 2048u) : 0u;
            if (wStart >= origins[1]) {
                cb.setWorkSlot(cb.ctx, 1u);
            } else {
                const size_t tailTapOff = size_t(origins[1] - wStart) * 5ULL * 8192ULL;
                const size_t tailTapBytes = size_t(valid1) * 5ULL * 8192ULL;
                cb.setWorkSlot(cb.ctx, 1u);
                cb.syncWork(cb.ctx, 352ULL * MiB + tailTapOff, tailTapBytes, true);
                std::memcpy(arenas[0] + 352ULL * MiB + tailTapOff, arenas[1] + 352ULL * MiB + tailTapOff, tailTapBytes);
                cb.setWorkSlot(cb.ctx, 0u);
                cb.syncWork(cb.ctx, 352ULL * MiB + tailTapOff, tailTapBytes, false);
            }
            const u32 effEnd = (cb.kv4Store != nullptr && nPf > v70kv4::Kv4ContextStore256K::kDecodeWindowMax)
                               ? v70kv4::Kv4ContextStore256K::kDecodeWindowMax : nPf;
            for (u32 pos = wStart; pos < nPf; pos += df2Cap) {
                const u32 subValid = std::min(df2Cap, nPf - pos);
                const u32 subPad   = (subValid + 127u) & ~127u;
                const u32 capArg   = std::max(df2Cap, subPad);
                const u32 df2Pos   = effEnd - (nPf - pos);
                M6Command dCmd{13, gen, ++nonce, 5, df2Pos, subValid, subPad, capArg, 0, pos - wStart, 0, {}};
                double kms = 0.0;
                st.df2CtxWallMs += cb.invokeDf2Ctx(cb.ctx, dCmd, kms);
                st.df2CtxKernelMs += kms;
            }
        }
        cb.setWorkSlot(cb.ctx, 0u);
    }
