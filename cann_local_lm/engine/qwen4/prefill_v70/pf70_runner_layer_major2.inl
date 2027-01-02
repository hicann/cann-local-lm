// Private modular unit included inside class pf70::PrefillProducer (pf70_runner.h) — do not include directly.

    void executeLayerMajor2(ExecuteContext &rc) {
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

            const u32 valid0 = 4096u, padded0 = 4096u;
            const u32 valid1 = nPf - 4096u, padded1 = (valid1 + 127u) & ~127u;
            uint8_t *arenas[2] = {workArena, cb.workArena2};
            const u32 origins[2] = {0u, 4096u};
            const u32 valids[2]  = {valid0, valid1};
            const u32 paddeds[2] = {padded0, padded1};
            st.macroChunks = 2u;

            const u32 w3Bit = (cb.w3Trunk ? 8u : 0u) | (cb.aw4Attn ? 16u : 0u);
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
            // 1. Load & publish chunk-0 embeddings, then IMMEDIATELY launch Layer-0 ch=0 hc_ap on NPU
            //    while CPU loads & publishes chunk-1 embeddings + spawns 16T FP8 PLE gather!
            {
                auto t0 = Clock::now();
                cb.loadEmbeddings(cb.ctx, prompt + origins[0], valid0, reinterpret_cast<float*>(arenas[0]));
                flushEmbedChunk(0u, true);
                st.embedMs += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            }

            ::cann_local_lm::qwen4::LargeStackThread pleThread;
            double pleAsyncMs = 0.0;
            std::exception_ptr pleErr = nullptr;
            struct JoinPleLM {
                ::cann_local_lm::qwen4::LargeStackThread &t;
                ~JoinPleLM() { if (t.joinable()) t.join(); }
            } pleGuardLM{pleThread};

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
                        cb.gatherPle(cb.ctx, prompt, 0u, valid0, pleHost.data());
                        cb.gatherPle(cb.ctx, prompt, valid0, valid1, pleHost.data() + size_t(valid0) * 2048ULL);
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
                const float *pleSrc = pleHost.data() + size_t(origins[ch]) * 2048ULL;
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

            top8Scratch.resize(nPf);
            auto &top8All = top8Scratch;
            bool plePublished = false;

            csr::RoutedRing routedRing;
            for (u32 layer = 0; layer < 40u; ++layer) {
                if (layer == 1u && !plePublished) {
                    if (pleThread.joinable()) {
                        pleThread.join();
                        st.pleGatherMs += pleAsyncMs;
                        if (pleErr) { auto e = pleErr; pleErr = nullptr; std::rethrow_exception(e); }
                    }
                    copyPleChunk(0u, true);
                    copyPleChunk(1u, true);
                    plePublished = true;
                }

                const bool isGdnLayer = (layer % 4u != 3u);
                const u32 fOpt0 = cb.w3Trunk ? 2u : 0u;
                const u32 fAw4Opt1 = cb.aw4Attn ? 2u : 0u;
                const bool useAsyncSh = cb.enableAsyncSharedFfn;
                bool hc1PreDone = false;
                bool ch0FrontDeferred = false;

                for (u32 ch = 0; ch < 2u; ++ch) {
                    const u32 cOrig = origins[ch], cVal = valids[ch], cPad = paddeds[ch];
                    uint8_t *cWork = arenas[ch];
                    cb.setWorkSlot(cb.ctx, ch);

                    const bool useGpuGdn = isGdnLayer && useCpuGdn && (cb.gdnGpuGroups > 0u) &&
                                           cb.prepareGdnGpuCl && cb.enqueueGdnGpuCl &&
                                           cb.finishGdnGpuCl && cb.readbackGdnGpuCl && cVal >= 1024u;
                    const u32 kNpuG = useGpuGdn ? cb.gdnNpuGroups : (cb.gdnNpuGroups ? cb.gdnNpuGroups : 3u);
                    const u32 kGpuG = useGpuGdn ? cb.gdnGpuGroups : 0u;
                    const u32 devG  = kNpuG + kGpuG;
                    const bool splitHcAp = isGdnLayer && useCpuGdn && (cVal >= 512u) &&
                                           cb.enableHcApSplit && (kNpuG >= 1u) && (devG < 8u);

                    if (!((ch == 0u && hc0PreDone) || (ch == 1u && hc1PreDone))) {
                        hc::Command cmd = makeHcCmd(layer, ch, ++nonce);
                        double kms = 0;
                        st.hcApWallMs += cb.invokeHcAp(cb.ctx, cmd, kms);
                        st.hcApKernelMs += kms;
                    } else if (ch == 0u) {
                        hc0PreDone = false;
                    } else {
                        hc1PreDone = false;
                    }
                    if (cb.onPrefillTapChunk && layer >= 20u && layer <= 36u && (layer % 4u) == 0u) {
                        cb.onPrefillTapChunk(cb.ctx, ch, layer, cOrig, cVal, nPf, cWork);
                    }

                    bool midAoAt248 = false;
                    if (isGdnLayer) {
                        const bool canGdnAo248 = useMidGpu && (cb.invokePostMid248 != nullptr);
                        const u32 gdnW3Bit = (cb.w3Trunk ? 16u : 0u) | (cb.aw4Attn ? 128u : 0u);
                        if (useCpuGdn && cVal >= 512u) {
                            const uint8_t *layerBank = cb.getLayerBank(cb.ctx, layer);
                            require(layerBank != nullptr);
                            const u32 stripStep = 1024u;
                            midAoAt248 = canGdnAo248;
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
#if PF70_HAS_FP16_NEON
                            const bool useGdnWireHalf = useGdnDb && (kNpuG == 4u) && !useGpuGdn && (C == 256u) &&
                                                        cb.w3Trunk && (cVal == 4096u) && (stripStep == 1024u) &&
                                                        (nStrips == 4u);
#else
                            const bool useGdnWireHalf = false;
#endif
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

                                oracle::Command gdnDbCmd(owner.board, cOrig, cVal, layer, C);
                                gdnDbCmd.generation  = gen;
                                gdnDbCmd.nonce       = dbNonce;
                                gdnDbCmd.reserved[0] = (useMidGpu ? 3u : 1u) | (midAoAt248 ? 8u : 0u) | gdnW3Bit | 32u |
                                                       (useGdnWireHalf ? 64u : 0u);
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

                                // Deferred strip merge when kGpuG == 0; continuous 4096-row CPU recurrence + FP16 wire
                                // when useGdnWireHalf is active (halves NPU->CPU Gated DMA bandwidth & merges continuously!).
                                bool dbOk = true;
                                if (useGdnWireHalf) {
                                    auto tc0 = Clock::now();
                                    gdn_cpu::acquireCpuGdnInputsParallel(cpu12, cWork, pdState, layer, cOrig, cVal, devG, kNpuG);
                                    gdn_cpu::runSubStripHeadsCpu(cpu12, layer, cOrig, 0u, cVal, C, layerBank,
                                                                 pdState, cWork, gdnWs[0], devG * 2u, 16u,
                                                                 cpuRowPeak[0], cb.w3Trunk, cb.aw4Attn);
                                    st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                                    for (u32 si = 0u; si < nStrips; ++si) {
                                        if (!waitGdnStrip(si)) {
                                            ringGdnAo(0xDEADBEEFu);
                                            dbOk = false;
                                            break;
                                        }
                                        const u32 sOff = si * stripStep;
                                        auto tm0 = Clock::now();
                                        gdn_cpu::mergeAndPackA8TriIp(cpu12, kNpuG, 0u, sOff, stripStep,
                                                                     gdnWs[0], cWork, cpuRowPeak[0] + sOff,
                                                                     /*doCacheSync=*/true, /*stageStart=*/sOff,
                                                                     /*wireHalf=*/true);
                                        st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
                                    }
                                } else {
                                bool hasPendingMerge = false;
                                u32 pendSi = 0u, pendOff = 0u, pendValid = 0u;
                                for (u32 si = 0u; si < nStrips; ++si) {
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
                                st.hcApWallMs   += apGpuW + apNpuW;
                                st.hcApKernelMs += apGpuK + apNpuK;
                                st.gdnAoWallMs  += gdnW;
                                st.gdnAoKernelMs += gdnK;
                            } else {
                            const bool deferMerge = (kGpuG == 0u);
                            u32 prevOff = 0u, prevValid = 0u, si = 0u;
                            bool hasPrevMerge = false;

                            for (u32 sOff = 0; sOff < cVal; sOff += stripStep, ++si) {
                                const u32 sValid = std::min(stripStep, cVal - sOff);
                                oracle::Command wyCmd(owner.board, cOrig + sOff, sValid, layer, C);
                                wyCmd.generation = gen;
                                wyCmd.nonce = ++nonce;
                                wyCmd.reserved[0] = 4u | gdnW3Bit;
                                wyCmd.reserved[1] = sOff;
                                wyCmd.reserved[2] = (kNpuG << 4u) | 0u;

                                double wyW = 0, wyK = 0, apGpuW = 0, apGpuK = 0, apNpuW = 0, apNpuK = 0;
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
                                    npuThread.launch([&, wyCmd]() {
                                        wyW = cb.invokeGdnAo(cb.ctx, wyCmd, wyK);
                                    });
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
                                    prevOff = sOff;
                                    prevValid = sValid;
                                    hasPrevMerge = true;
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

                            oracle::Command finAoCmd(owner.board, cOrig, cVal, layer, C);
                            finAoCmd.generation = gen;
                            finAoCmd.nonce = ++nonce;
                            finAoCmd.reserved[0] = (useMidGpu ? 3u : 1u) | (midAoAt248 ? 8u : 0u) | gdnW3Bit;
                            finAoCmd.reserved[1] = 0u;
                            double finAoW = 0, finAoK = 0;
                            npuThread.launch([&, finAoCmd]() {
                                finAoW = cb.invokeGdnAo(cb.ctx, finAoCmd, finAoK);
                            });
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
                            midAoAt248 = canGdnAo248;
                            auto ta0 = Clock::now();
                            gdn_cpu::acquireCpuGdnInputsParallel(cpu12, cWork, pdState, layer, cOrig, cVal, 0u, 0u);
                            gdn_cpu::runStrip(cpu12, layer, cOrig, 0, cVal, C, layerBank, pdState, cWork, &gdnWs[0], cb.w3Trunk, cb.aw4Attn);
                            const u32 pCnt = cPad / 128u;
                            for (u32 ks = 0; ks < 8; ++ks) {
                                cb.syncWork(cb.ctx, 232ULL * MiB + size_t(ks) * 32ULL * 65536ULL, size_t(pCnt) * 65536ULL, false);
                            }
                            cb.syncWork(cb.ctx, 344ULL * MiB + 32ULL * KiB, size_t(cPad) * 4ULL, false);
                            cb.syncState(cb.ctx, histOff, histLen, false);
                            st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - ta0).count();

                            oracle::Command aoCmd(owner.board, cOrig, cVal, layer, C);
                            aoCmd.generation = gen;
                            aoCmd.nonce = ++nonce;
                            aoCmd.reserved[0] = (useMidGpu ? 3u : 1u) | (midAoAt248 ? 8u : 0u) | gdnW3Bit;
                            aoCmd.reserved[1] = 0u;
                            double kms = 0;
                            st.gdnAoWallMs += cb.invokeGdnAo(cb.ctx, aoCmd, kms);
                            st.gdnAoKernelMs += kms;
                        } else {
                            midAoAt248 = canGdnAo248;
                            oracle::Command cmd(owner.board, cOrig, cVal, layer, C);
                            cmd.generation = gen;
                            cmd.nonce = ++nonce;
                            cmd.reserved[0] = (useMidGpu ? 2u : 0u) | (midAoAt248 ? 8u : 0u) | gdnW3Bit;
                            double kms = 0;
                            st.gdnAoWallMs += cb.invokeGdnAo(cb.ctx, cmd, kms);
                            st.gdnAoKernelMs += kms;
                        }
                    } else {
                        const bool canAo248 = useMidGpu && (cb.invokePostMid248 != nullptr);
                        const u32 spFlag = (sparse ? 1u : 0u) | (useMidGpu ? 2u : 0u) |
                                           (canAo248 ? 4u : 0u) | (cb.w3Trunk ? 8u : 0u) |
                                           (cb.aw4Attn ? 32u : 0u);
                        midAoAt248 = canAo248;
                        if (useCpuGdn && cVal >= 1024u) {
                            const uint8_t *layerBank = cb.getLayerBank(cb.ctx, layer);
                            require(layerBank != nullptr);
                            const bool hasQsaGpu = (ch == 0u) && (cb.enqueueQsaGpuCl != nullptr) &&
                                                   (cb.finishQsaGpuCl != nullptr) && (cVal >= 2048u);
                            const u32 maxAligned = cVal & ~127u;
                            u32 mGpu = hasQsaGpu ? 384u : 0u;
                            u32 mCpu = (cOrig == 0u) ? (sparse ? 1536u : 1408u) : (sparse ? 1152u : 512u);
                            if (mGpu > maxAligned) mGpu = maxAligned;
                            if (mGpu + mCpu > maxAligned) mCpu = maxAligned - mGpu;
                            const u32 mNpuLo = mGpu + mCpu;
                            // Production 6fac9cd second-chunk suffix scheduling: assign heavy-history tail rows
                            // [npuEnd, cVal) to CPU while NPU handles shorter-history [0, npuEnd) (~90 ms/8K win!).
                            const bool useQsaSuffix = sparse && (mGpu == 0u) && (cOrig >= 4096u) && (cVal >= 2048u) &&
                                                      (mCpu > 0u) && (mCpu < maxAligned);
                            const u32 npuBegin = useQsaSuffix ? 0u : mNpuLo;
                            const u32 npuEnd   = useQsaSuffix ? (maxAligned - mCpu) : cVal;
                            const u32 cpuBegin = useQsaSuffix ? npuEnd : mGpu;
                            const u32 cpuEnd   = useQsaSuffix ? cVal : mNpuLo;
                            const bool useQsaDb = kEnablePersistentDoorbells;
                            if (useQsaDb) {
                                // Stage P1-E: 3-in-1 Persistent Doorbell (60 -> 20 NNRT calls, hides prepare/publish CPU work!)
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
                                    }
                                    if (mGpu > 0u) {
                                        cb.enqueueQsaGpuCl(cb.ctx, layer, cOrig, 0u, mGpu, sparse);
                                    }
                                    if (mCpu > 0u) {
                                        qsa_cpu::computePanelsRangeCpu(cpu12, layer, cOrig, cpuBegin, cpuEnd, cVal, sparse,
                                                                       C, cb.w3Trunk, layerBank, pdState, cWork, &qsaStaging, cb.aw4Attn);
                                    }
                                    if (mGpu > 0u) cb.finishQsaGpuCl(cb.ctx);
                                    if (mCpu > 0u) {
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
                                double k1 = 0;
                                st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c1, k1);
                                st.qsaAoKernelMs += k1;
                            }
                            {
                                auto tq0 = Clock::now();
                                double k2 = 0;
                                if (mCpu > 0u) {
                                    qsa_cpu::preparePanelsRangeCpu(cpu12, layer, cOrig, cpuBegin, cpuEnd, cVal, sparse,
                                                                   C, cb.w3Trunk, layerBank, pdState, cWork, qsaStaging);
                                }
                                if (mGpu > 0u) {
                                    cb.enqueueQsaGpuCl(cb.ctx, layer, cOrig, 0u, mGpu, sparse);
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
                                if (mGpu > 0u) cb.finishQsaGpuCl(cb.ctx);
                                if (mCpu > 0u) {
                                    qsa_cpu::publishPanelsRangeCpu(cpu12, cpuBegin, cpuEnd, cWork);
                                }
                                st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tq0).count();
                                st.qsaAoKernelMs += k2;
                            }
                            {
                                qsa_ref::Command c3{qsa_ref::commandMagic, cOrig, cVal, layer, C, gen, ++nonce, spFlag, {}};
                                c3.reserved[0] = 3u;
                                double k3 = 0;
                                st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c3, k3);
                                st.qsaAoKernelMs += k3;
                            }
                            }
                        } else {
                            qsa_ref::Command cmd{qsa_ref::commandMagic, cOrig, cVal, layer, C, gen, ++nonce, spFlag, {}};
                            double kms = 0;
                            st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, cmd, kms);
                            st.qsaAoKernelMs += kms;
                        }
                        if (cb.onPrefillL23Scores && layer == 23u && sparse && (cOrig + cVal == nPf)) {
                            cb.onPrefillL23Scores(cb.ctx, ch, cOrig, cVal, nPf, cWork, pdState);
                        }
                    }

                    if (ch == 0u && useMidGpu && midAoAt248 && cb.invokePostMid248Slot != nullptr) {
                        // Cross-arena overlap A: NPU runs hc_ap(ch=1, slot 1) while 8-Core CPU runs post_mid(ch=0, slot 0)!
                        cb.setWorkSlot(cb.ctx, 1u);
                        hc::Command hc1Cmd = makeHcCmd(layer, 1u, ++nonce);
                        double hc1W = 0.0, hc1K = 0.0;
                        npuThread.launch([&, hc1Cmd]() { hc1W = cb.invokeHcAp(cb.ctx, hc1Cmd, hc1K); });
                        st.postMidGpuMs += cb.invokePostMid248Slot(cb.ctx, 0u, layer, cVal);
                        npuThread.wait();
                        st.hcApWallMs += hc1W;
                        st.hcApKernelMs += hc1K;
                        hc1PreDone = true;
                        ch0FrontDeferred = true;
                        continue;
                    }

                    if (ch == 1u && ch0FrontDeferred) {
                        const bool fuseCh0 = useAsyncSh && cb.fuseCh0FrontLM2 && !cb.deferCh0SharedLM2;
                        const bool deferCh0 = useAsyncSh && cb.deferCh0SharedLM2;
                        // Cross-arena overlap B: NPU runs ffn_front(ch=0, slot 0) while 8-Core CPU runs post_mid(ch=1, slot 1)!
                        cb.setWorkSlot(cb.ctx, 0u);
                        const u32 f0Opt2 = (useAsyncSh && !fuseCh0) ? 1u : 0u;
                        M6Command f0Cmd{13, gen, ++nonce, layer, origins[0], valids[0], paddeds[0], C, fOpt0, 1u | fAw4Opt1, f0Opt2, {}};
                        double f0W = 0.0, f0K = 0.0;
                        npuThread.launch([&, f0Cmd]() { f0W = cb.invokeFfnMoe(cb.ctx, f0Cmd, f0K); });
                        st.postMidGpuMs += cb.invokePostMid248Slot(cb.ctx, 1u, layer, cVal);
                        npuThread.wait();
                        st.ffnFrontRouterWallMs += f0W;
                        st.ffnFrontRouterKernelMs += f0K;
                        st.ffnFrontWallMs += f0W;
                        st.ffnFrontKernelMs += f0K;

                        // Cross-arena overlap C:
                        // - default:  NPU chains [shared_ffn(ch=0, slot 0) -> ffn_front(ch=1, slot 1)] || CPU sync+routes(ch=0)
                        // - fuseCh0/deferCh0: NPU runs ffn_front(ch=1, slot 1) ONLY || CPU sync+routes(ch=0)
                        const bool runSh0InC = useAsyncSh && !fuseCh0 && !deferCh0;
                        M6Command sh0Cmd{13, gen, runSh0InC ? ++nonce : 0u, layer, origins[0], valids[0], paddeds[0], C, fOpt0, 1u | fAw4Opt1, 2u, {}};
                        M6Command f1Cmd{13, gen, ++nonce, layer, cOrig, cVal, cPad, C, fOpt0, 1u | fAw4Opt1, useAsyncSh ? 1u : 0u, {}};
                        double sh0W = 0.0, sh0K = 0.0, f1W = 0.0, f1K = 0.0;
                        npuThread.launch([&, sh0Cmd, f1Cmd]() {
                            if (runSh0InC) {
                                cb.setWorkSlot(cb.ctx, 0u);
                                sh0W = cb.invokeFfnMoe(cb.ctx, sh0Cmd, sh0K);
                            }
                            cb.setWorkSlot(cb.ctx, 1u);
                            f1W = cb.invokeFfnMoe(cb.ctx, f1Cmd, f1K);
                        });
                        {
                            auto tr0 = Clock::now();
#if defined(__OHOS__) && defined(__aarch64__)
                            csr::syncCsrInputsParallel(cpu12, workArena, valids[0], paddeds[0], false);
#endif
                            const float *rLogits0 = reinterpret_cast<const float*>(workArena + 344ULL * MiB + 1152ULL * KiB);
                            csr::routesInto(cpu12, rLogits0, valids[0], top8All.data(),
                                            (valids[0] >= 256u) ? cb.routeTrunc : csr::RouteTrunc{},
                                            0u, nPf);
                            if (outRoutes) {
                                std::memcpy(outRoutes->data() + size_t(layer) * nPf, top8All.data(), size_t(valids[0]) * sizeof(csr::Top8));
                            }
                            const double rpMs = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
                            st.csrRoutePlanMs += rpMs;
                            st.csrRoutePackMs += rpMs;
                        }
                        npuThread.wait();
                        st.sharedNpuWallMs += sh0W;
                        st.sharedNpuKernelMs += sh0K;
                        st.ffnFrontRouterWallMs += f1W;
                        st.ffnFrontRouterKernelMs += f1K;
                        st.ffnFrontWallMs += sh0W + f1W;
                        st.ffnFrontKernelMs += sh0K + f1K;
                        cb.setWorkSlot(cb.ctx, 1u);
                        ch0FrontDeferred = false;
                    } else {
                        if (useMidGpu) {
                            if (midAoAt248 && cb.invokePostMid248) st.postMidGpuMs += cb.invokePostMid248(cb.ctx, layer, cVal);
                            else st.postMidGpuMs += cb.invokePostMidCl(cb.ctx, layer, cVal);
                        }

                        // Front part 1 (opt2=1 when useAsyncSh): produces A2, S2, Router logits
                        {
                            M6Command cmd{13, gen, ++nonce, layer, cOrig, cVal, cPad, C, fOpt0, (useMidGpu ? 1u : 0u) | fAw4Opt1, useAsyncSh ? 1u : 0u, {}};
                            double kms = 0;
                            const double wms = cb.invokeFfnMoe(cb.ctx, cmd, kms);
                            st.ffnFrontRouterWallMs += wms;
                            st.ffnFrontRouterKernelMs += kms;
                            st.ffnFrontWallMs += wms;
                            st.ffnFrontKernelMs += kms;
                        }
                    }

                    // Overlap SharedFFN (opt2=2) on NPU with CPU CSR sync + Top-8 routing + 8K Csr/plan/pack(Win 0)!
                    // When deferCh0SharedLM2 is enabled on ch==1, NPU chains [shared(ch=1, slot 1) -> shared(ch=0, slot 0)]
                    // completely overlapped with CPU sync1+routes1+Csr8K+plan+packWinMulti(Win 0) (100% buffer-disjoint!).
                    double shWall = 0.0, shKern = 0.0, sh0DefWall = 0.0, sh0DefKern = 0.0;
                    const bool chainSh0InD = (ch == 1u && useAsyncSh && cb.deferCh0SharedLM2);
                    if (useAsyncSh) {
                        M6Command shCmd{13, gen, ++nonce, layer, cOrig, cVal, cPad, C, fOpt0, 1u | fAw4Opt1, 2u, {}};
                        M6Command sh0DefCmd{13, gen, chainSh0InD ? ++nonce : 0u, layer, origins[0], valids[0], paddeds[0], C, fOpt0, 1u | fAw4Opt1, 2u, {}};
                        npuThread.launch([&, shCmd, sh0DefCmd]() {
                            shWall = cb.invokeFfnMoe(cb.ctx, shCmd, shKern);
                            if (chainSh0InD) {
                                cb.setWorkSlot(cb.ctx, 0u);
                                sh0DefWall = cb.invokeFfnMoe(cb.ctx, sh0DefCmd, sh0DefKern);
                            }
                        });
                    }
                    {
                        auto tr0 = Clock::now();
#if defined(__OHOS__) && defined(__aarch64__)
                        csr::syncCsrInputsParallel(cpu12, cWork, cVal, cPad, false);
#else
                        for (u32 ks = 0; ks < 4u; ++ks)
                            cb.syncWork(cb.ctx, 224ULL * MiB + size_t(ks) * 2ULL * MiB, size_t(cPad / 128u) * 65536ULL, true);
                        cb.syncWork(cb.ctx, 344ULL * MiB + 16ULL * KiB, size_t(cPad) * 4, true);
                        cb.syncWork(cb.ctx, 344ULL * MiB + 1152ULL * KiB, size_t(cVal) * 1024, true);
#endif
                        const float *rLogits = reinterpret_cast<const float*>(cWork + 344ULL * MiB + 1152ULL * KiB);
                        csr::routesInto(cpu12, rLogits, cVal, top8All.data() + cOrig,
                                        (cVal >= 256u) ? cb.routeTrunc : csr::RouteTrunc{},
                                        cOrig, nPf);
                        if (outRoutes) {
                            std::memcpy(outRoutes->data() + size_t(layer) * nPf + cOrig,
                                        top8All.data() + cOrig, size_t(cVal) * sizeof(csr::Top8));
                        }
                        const double rpMs = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
                        st.csrRoutePlanMs += rpMs;
                        st.csrRoutePackMs += rpMs;
                    }

                    // On ch == 1, while chunk-1 (and optional deferred chunk-0) SharedFFN is STILL running on NPU,
                    // build unified 8K Csr + plan + pack Win 0 into slot 0!
                    if (ch == 1u) {
                        const int8_t *a2Src0 = reinterpret_cast<const int8_t*>(workArena + 224ULL * MiB);
                        const float  *s2Src0 = reinterpret_cast<const float*>(workArena + 344ULL * MiB + 16ULL * KiB);
                        const int8_t *a2Src1 = reinterpret_cast<const int8_t*>(cb.workArena2 + 224ULL * MiB);
                        const float  *s2Src1 = reinterpret_cast<const float*>(cb.workArena2 + 344ULL * MiB + 16ULL * KiB);

                        auto tc0 = Clock::now();
                        fullCsrScratch.buildFrom(cpu12, top8All.data(), nPf);
                        const csr::Csr &fullCsr = fullCsrScratch;
                        const u32 lmTailMax = cb.enableCpuTailLM2 ? cb.cpuTailMaxLM2 : 0u;
                        const u32 lmTailCap = cb.cpuTailMaxAssignsLM2 ? cb.cpuTailMaxAssignsLM2 : 1200u;
                        const bool tryCpuTail = (lmTailMax > 0u) && (C == 256u) && (cb.getLayerBank != nullptr);
                        tailExpertsScratch.clear();
                        if (tryCpuTail) {
                            moe_cpu::splitCsrHeavyAndTail(fullCsr, lmTailMax, lmTailCap, npuCsrScratch, tailExpertsScratch);
                        }
                        const csr::Csr &csrMat = tryCpuTail ? npuCsrScratch : fullCsr;
                        const bool hasCpuTail = tryCpuTail && !tailExpertsScratch.empty();
                        auto waves = csr::plan(csrMat, liveSlots[layer], 4096);
                        for (const auto &wv : waves) {
                            for (const auto &ct : wv.windows) {
                                st.routedExpertsNpu += u32(ct.fragments.size());
                                st.routedPaddedNpu += ct.padded;
                            }
                        }
                        {
                            const double plMs = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                            st.csrRoutePlanMs += plMs;
                            st.csrRoutePackMs += plMs;
                        }

                        const bool useFusedPostLM2 = (cb.finishPostFusedSlot != nullptr && cb.copyLastOutToHost != nullptr);
                        // Only use arena 0's tap region when the entire DF2 suffix is in
                        // arena 1. Keep the old ring when there is no CPU tail workspace.
                        routedRing.reset(waves, nPf, kEnablePersistentDoorbells && useFusedPostLM2 &&
                                         C == 256u && cb.w3Trunk && cb.aw4Attn && valid1 >= 2048u && hasCpuTail, true);
                        const bool useRoll16 = routedRing.count == 16u;
                        if (useRoll16) {
                            csr::RoutedRing::sync(cpu12, workArena, 128u, 96ULL * MiB);
                            csr::RoutedRing::sync(cpu12, workArena, 232u, 16ULL * MiB);
                            if (!layer) csr::RoutedRing::sync(cpu12, workArena, 352u, 80ULL * MiB);
                        }
                        // 8K-only 12-slot rolling Pack/Fold/Post fast path (fits 100% inside 432 MiB workArena:
                        // slots [128..224), [352..416), [296..328) MiB; strictly falls back for W24 / non-8K / non-16-win).
                        const bool useRoll12 = !useRoll16 && kEnablePersistentDoorbells && useFusedPostLM2 &&
                                               (nPf == 8192u) && (C == 256u) && (valid0 == 4096u) && (valid1 == 4096u) &&
                                               cb.w3Trunk && (waves.size() == 1u) && (waves[0].windows.size() == 16u) &&
                                               (waves[0].windows[0].ordinal == 0u);
                        auto slot12 = [&](u32 i) -> u32 {
                            const u32 z = (i + 8u) % 12u;
                            return z < 6u ? z : (z < 8u ? z + 4u : z - 2u);
                        };
                        auto addr12 = [&](u32 i) -> u32 {
                            const u32 s = slot12(i);
                            return s < 6u ? (128u + 16u * s) : (s < 10u ? (352u + 16u * (s - 6u)) : (296u + 16u * (s & 1u)));
                        };
                        std::vector<csr::GpuFoldEntry> rollFoldTbl[12];
                        if (useRoll12) {
                            for (u32 s = 0u; s < 12u; ++s) rollFoldTbl[s].resize(size_t(nPf) * 8ULL);
                            cpu12.parallelForTop(8u, 1u, 8u, [&](u32 lo, u32 hi) {
                                csr::civacNoBar(workArena, (128ULL + 12ULL * lo) * MiB, 12ULL * (hi - lo) * MiB);
                                if (!layer) csr::civacNoBar(workArena, (352ULL + 8ULL * lo) * MiB, 8ULL * (hi - lo) * MiB);
                                csr::civacBarrier();
                            });
                        }
                        auto foldTblForOrd = [&](u32 ord) -> csr::GpuFoldEntry* {
                            if (useRoll16) return routedRing.table[ord].data();
                            return useRoll12 ? rollFoldTbl[ord % 12u].data() : hostFoldTbl[ord % 3u].data();
                        };

                        auto packWinMulti = [&](const csr::Csr &csrMat, const csr::Cut &cut, bool allowSetSlot = true) {
                            auto tp0 = Clock::now();
                            const u32 par = cut.ordinal & 1u;
                            const size_t packOff = 248ULL * MiB + (32ULL + 8ULL * par) * MiB;
                            const size_t recOff  = 344ULL * MiB + (5776ULL + 64ULL * par) * KiB;
                            const size_t fragOff = 344ULL * MiB + (5920ULL + 64ULL * par) * KiB;
                            auto *packPtr = reinterpret_cast<int8_t*>(workArena + packOff);
                            auto *recPtr  = reinterpret_cast<phase::Window*>(workArena + recOff);
                            auto *fragPtr = reinterpret_cast<phase::Fragment*>(workArena + fragOff);
                            csr::GpuFoldEntry *foldDst = foldTblForOrd(cut.ordinal);
#if defined(__OHOS__) && defined(__aarch64__)
                            (void)allowSetSlot;
                            csr::packMulti(cpu12, csrMat, cut, a2Src0, s2Src0, valid0, a2Src1, s2Src1,
                                           {packPtr, recPtr, fragPtr}, foldDst, nPf, foldCountsScratch.data(),
                                           /*doCacheSync=*/true);
#else
                            csr::packMulti(cpu12, csrMat, cut, a2Src0, s2Src0, valid0, a2Src1, s2Src1,
                                           {packPtr, recPtr, fragPtr}, foldDst, nPf, foldCountsScratch.data(),
                                           /*doCacheSync=*/false);
                            if (allowSetSlot) {
                                cb.setWorkSlot(cb.ctx, 0u);
                                cb.syncWork(cb.ctx, packOff, size_t(cut.padded) * 2048, false);
                                cb.syncWork(cb.ctx, recOff,  size_t(cut.padded) * sizeof(phase::Window), false);
                                cb.syncWork(cb.ctx, fragOff, ((cut.fragments.size() * sizeof(phase::Fragment) + 63) & ~size_t(63)), false);
                            }
#endif
                            const double pkMs = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                            st.csrPackOnlyMs += pkMs;
                            st.csrRoutePackMs += pkMs;
                        };

                        auto foldRollBatch12 = [&](u32 firstWin, u32 countWin, u32 tokLo, u32 tokHi,
                                                   const std::vector<csr::Cut> &wins,
                                                   uint8_t *seenBuf, bool initSharedDma, bool flushUnseen) {
                            const uint16_t *__restrict__ outBaseH = reinterpret_cast<const uint16_t*>(workArena + 128ULL * MiB);
                            const float *__restrict__ sharedDma0 = reinterpret_cast<const float*>(workArena + 248ULL * MiB);
                            const float *__restrict__ sharedDma1 = reinterpret_cast<const float*>(cb.workArena2 + 248ULL * MiB);
                            float *__restrict__ hostBlock = hostBlockBuf.data();
                            if (initSharedDma) {
                                const size_t sh0Bytes = size_t(valid0) * 8192ULL;
                                const size_t sh0Slice = ((sh0Bytes / 8ULL) + 63ULL) & ~size_t(63);
                                const size_t sh1Bytes = size_t(valid1) * 8192ULL;
                                const size_t sh1Slice = ((sh1Bytes / 8ULL) + 63ULL) & ~size_t(63);
                                cpu12.parallelForTop(8u, 1u, 8u, [&](u32 tLo, u32 tHi) {
                                    for (u32 t = tLo; t < tHi; ++t) {
                                        const size_t lo0 = size_t(t) * sh0Slice;
                                        if (lo0 < sh0Bytes) csr::civacNoBar(workArena, 248ULL * MiB + lo0, std::min(sh0Slice, sh0Bytes - lo0));
                                        const size_t lo1 = size_t(t) * sh1Slice;
                                        if (lo1 < sh1Bytes) csr::civacNoBar(cb.workArena2, 248ULL * MiB + lo1, std::min(sh1Slice, sh1Bytes - lo1));
                                    }
                                    csr::civacBarrier();
                                });
                            }
                            const csr::GpuFoldEntry *tbls[6];
                            u32 rowOffsets[6];
                            u32 rowPaddeds[6];
                            require(countWin > 0u && countWin <= 6u);
                            for (u32 j = 0u; j < countWin; ++j) {
                                tbls[j] = rollFoldTbl[firstWin + j].data();
                                rowOffsets[j] = (addr12(firstWin + j) - 128u) * 256u;
                                rowPaddeds[j] = wins[firstWin + j].padded;
                            }
                            const u32 nChunks = (tokHi - tokLo + 15u) / 16u;
                            cpu12.parallelForTop(nChunks, 1u, 8u, [&](u32 cLo, u32 cHi) {
                                u32 hitRow[16][8];
                                float hitW[16][8];
                                u32 hitN[16];
                                for (u32 chIdx = cLo; chIdx < cHi; ++chIdx) {
                                    const u32 m0 = tokLo + chIdx * 16u;
                                    const u32 mCnt = std::min(16u, tokHi - m0);
                                    for (u32 r = 0u; r < mCnt; ++r) {
                                        u32 h = 0u;
                                        for (u32 g = 0u; g < countWin; ++g) {
                                            const auto *tt = tbls[g] + size_t(m0 + r) * 8ULL;
                                            for (u32 k = 0u; k < 8u && tt[k].rowIdx != csr::invalid; ++k) {
                                                require(h < 8u && tt[k].rowIdx < rowPaddeds[g]);
                                                hitRow[r][h] = rowOffsets[g] + tt[k].rowIdx;
                                                hitW[r][h++] = tt[k].weight;
                                            }
                                        }
                                        hitN[r] = h;
                                    }
                                    for (u32 r = 0u; r < mCnt; ++r) {
                                        const u32 m = m0 + r;
                                        const u32 h = hitN[r];
                                        float *__restrict__ dst = hostBlock + size_t(m) * 2048ULL;
                                        const float *__restrict__ shRow = (m < valid0)
                                            ? (sharedDma0 + size_t(m) * 2048ULL)
                                            : (sharedDma1 + size_t(m - valid0) * 2048ULL);
                                        if (!h) {
                                            if (flushUnseen && !seenBuf[m]) {
                                                std::memcpy(dst, shRow, 8192ULL);
                                                seenBuf[m] = 1u;
                                            }
                                            continue;
                                        }
                                        const float *__restrict__ baseSrc = (!seenBuf[m]) ? shRow : dst;
                                        seenBuf[m] = 1u;
                                        const uint16_t *srcPtr[8];
                                        for (u32 k = 0u; k < h; ++k) srcPtr[k] = outBaseH + size_t(hitRow[r][k]) * 2048ULL;
#if PF70_HAS_NEON
                                        if (h == 1u) {
                                            const uint16_t *__restrict__ s0 = srcPtr[0];
                                            const float32x4_t w0 = vdupq_n_f32(hitW[r][0]);
                                            for (u32 c = 0u; c < 2048u; c += 16u) {
                                                if (c + 64u < 2048u) {
                                                    __builtin_prefetch(s0 + c + 64u, 0, 0);
                                                    __builtin_prefetch(baseSrc + c + 64u, 0, 0);
                                                    __builtin_prefetch(dst + c + 128u, 1, 0);
                                                }
                                                float32x4_t a0 = vld1q_f32(baseSrc + c + 0u), a1 = vld1q_f32(baseSrc + c + 4u);
                                                float32x4_t a2 = vld1q_f32(baseSrc + c + 8u), a3 = vld1q_f32(baseSrc + c + 12u);
                                                float16x8_t h0, h1;
#if defined(__aarch64__)
                                                csr::ldnp32F16(s0 + c, h0, h1);
#else
                                                h0 = vreinterpretq_f16_u16(vld1q_u16(s0 + c));
                                                h1 = vreinterpretq_f16_u16(vld1q_u16(s0 + c + 8u));
#endif
                                                float32x4_t p0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)), w0);
                                                float32x4_t p1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)), w0);
                                                float32x4_t p2 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)), w0);
                                                float32x4_t p3 = vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)), w0);
                                                asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                                                vst1q_f32(dst + c + 0u, vaddq_f32(a0, p0));
                                                vst1q_f32(dst + c + 4u, vaddq_f32(a1, p1));
                                                vst1q_f32(dst + c + 8u, vaddq_f32(a2, p2));
                                                vst1q_f32(dst + c + 12u, vaddq_f32(a3, p3));
                                            }
                                        } else {
                                            float32x4_t vW[8];
                                            for (u32 k = 0u; k < h; ++k) vW[k] = vdupq_n_f32(hitW[r][k]);
                                            for (u32 c = 0u; c < 2048u; c += 16u) {
                                                float32x4_t a0 = vld1q_f32(baseSrc + c + 0u), a1 = vld1q_f32(baseSrc + c + 4u);
                                                float32x4_t a2 = vld1q_f32(baseSrc + c + 8u), a3 = vld1q_f32(baseSrc + c + 12u);
                                                for (u32 k = 0u; k < h; ++k) {
                                                    const uint16_t *sk = srcPtr[k] + c;
                                                    if (c + 64u < 2048u) __builtin_prefetch(sk + 64u, 0, 0);
                                                    float16x8_t h0, h1;
#if defined(__aarch64__)
                                                    csr::ldnp32F16(sk, h0, h1);
#else
                                                    h0 = vreinterpretq_f16_u16(vld1q_u16(sk));
                                                    h1 = vreinterpretq_f16_u16(vld1q_u16(sk + 8u));
#endif
                                                    const float32x4_t wk = vW[k];
                                                    float32x4_t p0 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h0)), wk);
                                                    float32x4_t p1 = vmulq_f32(vcvt_f32_f16(vget_high_f16(h0)), wk);
                                                    float32x4_t p2 = vmulq_f32(vcvt_f32_f16(vget_low_f16(h1)), wk);
                                                    float32x4_t p3 = vmulq_f32(vcvt_f32_f16(vget_high_f16(h1)), wk);
                                                    asm volatile("" : "+w"(p0), "+w"(p1), "+w"(p2), "+w"(p3));
                                                    a0 = vaddq_f32(a0, p0); a1 = vaddq_f32(a1, p1);
                                                    a2 = vaddq_f32(a2, p2); a3 = vaddq_f32(a3, p3);
                                                }
                                                vst1q_f32(dst + c + 0u, a0); vst1q_f32(dst + c + 4u, a1);
                                                vst1q_f32(dst + c + 8u, a2); vst1q_f32(dst + c + 12u, a3);
                                            }
                                        }
#else
                                        for (u32 c = 0u; c < 2048u; ++c) {
                                            float acc = baseSrc[c];
                                            for (u32 k = 0u; k < h; ++k) {
                                                volatile float prod = csr::halfToFloat(srcPtr[k][c]) * hitW[r][k];
                                                acc += prod;
                                            }
                                            dst[c] = acc;
                                        }
#endif
                                    }
                                }
                            });
                        };

                        const uint8_t *tailBank = hasCpuTail ? cb.getLayerBank(cb.ctx, layer) : nullptr;
                        if (hasCpuTail) {
                            require(tailBank != nullptr);
                            auto tt0 = Clock::now();
                            moe_cpu::prepareTailPlan(fullCsr, tailExpertsScratch.data(),
                                                     u32(tailExpertsScratch.size()), nPf, tailPlan);
                            st.tailCpuMs += std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();
                        }
                        u32 tailDispCur = 0u;
                        u32 totalWinsLeft = 0u;
                        for (const auto &wv : waves) totalWinsLeft += u32(wv.windows.size());

                        bool prepackedW0 = false;
                        if (useAsyncSh && !waves.empty() && !waves[0].windows.empty()) {
                            packWinMulti(csrMat, waves[0].windows[0], /*allowSetSlot=*/false);
                            prepackedW0 = true;
                        }
                        if (useAsyncSh) {
                            npuThread.wait();
                            st.sharedNpuWallMs += shWall + sh0DefWall;
                            st.sharedNpuKernelMs += shKern + sh0DefKern;
                            st.ffnFrontWallMs += shWall + sh0DefWall;
                            st.ffnFrontKernelMs += shKern + sh0DefKern;
                        }

                        // Execute unified single-pass 8K routed MoE windows on slot 0 + 8-Big-Core CPU W3_G128 cold-tail co-exec!
                        cb.setWorkSlot(cb.ctx, 0u);
                        const u32 rOpt0 = cb.w3Trunk ? 3u : 1u;
                        size_t lastNonEmptyWave = SIZE_MAX;
                        for (size_t wvi = 0; wvi < waves.size(); ++wvi) {
                            if (!waves[wvi].windows.empty()) lastNonEmptyWave = wvi;
                        }
                        bool firstFold = true;
                        bool hasPendingLastCut = false;
                        u32 pendingLastPar = 0u, pendingLastReal = 0u, pendingLastPadded = 0u;
                        const csr::GpuFoldEntry *pendingLastFoldTbl = nullptr;
                        for (size_t waveIdx = 0; waveIdx < waves.size(); ++waveIdx) {
                            const auto &wave = waves[waveIdx];
                            liveSlots[layer] = wave.after;
                            const size_t nW = wave.windows.size();
                            if (!nW) continue;
                            if (!(waveIdx == 0 && prepackedW0)) packWinMulti(csrMat, wave.windows[0]);

                            const bool useDoorbellWave = kEnablePersistentDoorbells && (nW >= 2u && nW <= 64u);
                            if (useDoorbellWave) {
                                constexpr size_t kDbInBase  = 344ULL * MiB + 6064ULL * KiB;
                                constexpr size_t kDbOutBase = 344ULL * MiB + 6068ULL * KiB;
                                const u32 rLoopOpt0 = cb.w3Trunk ? 5u : 6u;
                                const u32 loopNonce = ++nonce;
                                const u32 tickBase  = 0x5A000000u | ((loopNonce & 0xFFFFu) << 8u);
                                std::memset(workArena + kDbInBase,  0, nW * 64u);
                                std::memset(workArena + kDbOutBase, 0, nW * 64u);
                                csr::civacNoBar(workArena, kDbInBase,  nW * 64u);
                                csr::civacNoBar(workArena, kDbOutBase, nW * 64u);
                                csr::civacBarrier();

                                auto ringDbIn = [&](size_t wi) {
                                    const auto &c = wave.windows[wi];
                                    auto *p = reinterpret_cast<volatile u32*>(workArena + kDbInBase + wi * 64u);
                                    p[1] = c.ordinal & 1u;
                                    p[2] = c.real;
                                    p[3] = c.padded;
                                    p[4] = u32(c.fragments.size());
                                    for (u32 k = 5u; k < 16u; ++k) p[k] = 0u;
                                    if (useRoll16) p[5] = routedRing.selector(c.ordinal);
                                    if (useRoll12) {
                                        const u32 s12 = slot12(u32(wi));
                                        if (s12 < 10u) p[5] = 0x464e3200u + (s12 >> 1u);
                                    }
#if defined(__aarch64__)
                                    asm volatile("dmb ishst" ::: "memory");
#endif
                                    std::atomic_thread_fence(std::memory_order_release);
                                    p[0] = tickBase | u32(wi + 1u);
                                    csr::civacNoBar(workArena, kDbInBase + wi * 64u, 64u);
                                    csr::civacBarrier();
                                };
                                auto abortDbIn = [&](size_t fromWi) {
                                    for (size_t k = fromWi; k < nW; ++k) {
                                        auto *p = reinterpret_cast<volatile u32*>(workArena + kDbInBase + k * 64u);
                                        p[0] = 0xDEADBEEFu;
                                        csr::civacNoBar(workArena, kDbInBase + k * 64u, 64u);
                                    }
                                    csr::civacBarrier();
                                };
                                auto waitDbOut = [&](size_t wi, const std::atomic<bool> &npuDone) -> bool {
                                    const u32 wantTick = tickBase | u32(wi + 1u);
                                    auto *p = reinterpret_cast<volatile u32*>(workArena + kDbOutBase + wi * 64u);
                                    const auto deadline = Clock::now() + std::chrono::milliseconds(500);
                                    for (u32 sp = 0u; ; ++sp) {
                                        csr::civacNoBar(workArena, kDbOutBase + wi * 64u, 64u);
                                        csr::civacBarrier();
                                        std::atomic_thread_fence(std::memory_order_acquire);
                                        const u32 got = p[0];
                                        if (got == wantTick) return true;
                                        if (got == 0xDEAD0001u) return false;
                                        if (npuDone.load(std::memory_order_acquire)) {
                                            csr::civacNoBar(workArena, kDbOutBase + wi * 64u, 64u);
                                            csr::civacBarrier();
                                            return p[0] == wantTick;
                                        }
                                        if ((sp & 1023u) == 1023u && Clock::now() > deadline) return false;
                                        csr::spinYield();
                                    }
                                };

                                ringDbIn(0u);
                                M6Command rCmd{13, gen, loopNonce, layer, 0, u32(nW), 128u, C, rLoopOpt0, 0u, u32(nW), {}};
                                double wWall = 0.0, wKern = 0.0;
                                std::atomic<bool> npuDone{false};
                                npuThread.launch([&, rCmd]() {
                                    wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern);
                                    npuDone.store(true, std::memory_order_release);
                                });
                                // Slot 1 is immediately free while NPU runs window 0 on slot 0!
                                packWinMulti(csrMat, wave.windows[1u]);
                                ringDbIn(1u);
                                // Use Window 0's free CPU runway (no fold during Window 0!) for the first tail slice!
                                if (hasCpuTail && tailDispCur < tailPlan.nOrd) {
                                    const u32 remW0 = totalWinsLeft > 0u ? totalWinsLeft : 1u;
                                    const u32 nextE0 = moe_cpu::nextTailSliceEnd(tailPlan, tailDispCur, remW0, /*firstWinNoFold=*/true);
                                    auto tt0 = Clock::now();
                                    moe_cpu::computeTailRangeCpu(
                                        cpu12, fullCsr, tailDispCur, nextE0, cb.w3Trunk,
                                        tailBank, a2Src0, s2Src0, tailPlan,
                                        /*a2IsNz=*/true, valid0, a2Src1, s2Src1);
                                    st.tailCpuMs += std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();
                                    tailDispCur = nextE0;
                                }

                                uint8_t seen12[8192] = {};
                                bool dbOk = true;
                                for (size_t wi = 0u; wi + 1u < nW; ++wi) {
                                    if (!waitDbOut(wi, npuDone)) {
                                        abortDbIn(wi + 2u);
                                        dbOk = false;
                                        break;
                                    }
                                    const auto &doneCut = wave.windows[wi];
                                    if (useRoll16) {
                                        if (wi + 2u < nW) {
                                            packWinMulti(csrMat, wave.windows[wi + 2u]);
                                            ringDbIn(wi + 2u);
                                        }
                                        const auto tf0 = Clock::now();
                                        routedRing.acquire(cpu12, workArena, doneCut);
                                        // Fold [0,8) for both chunks before DB_IN[14] reuses
                                        // 6/7. Only chunk 0 consumes [8,13) ahead of Post.
                                        if (wi >= 7u && wi < 12u) {
                                            const u32 part = u32(wi) - 7u;
                                            const u32 lo = part * nPf / 5u, hi = (part + 1u) * nPf / 5u;
                                            if (lo < valid0)
                                                routedRing.fold(cpu12, workArena, workArena, wave.windows, hostBlockBuf.data(),
                                                                0u, 8u, lo, std::min(hi, valid0));
                                            if (hi > valid0)
                                                routedRing.fold(cpu12, workArena, cb.workArena2, wave.windows, hostBlockBuf.data(),
                                                                0u, 8u, std::max(lo, valid0), hi, valid0);
                                            firstFold = false;
                                        } else if (wi >= 12u) {
                                            const u32 part = u32(wi) - 12u;
                                            routedRing.fold(cpu12, workArena, workArena, wave.windows, hostBlockBuf.data(),
                                                            8u, 13u, part * valid0 / 3u, (part + 1u) * valid0 / 3u);
                                        }
                                        st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                                    } else if (useRoll12) {
                                        if (wi + 2u < nW) {
                                            packWinMulti(csrMat, wave.windows[wi + 2u]);
                                            ringDbIn(wi + 2u);
                                        }
                                        auto tf0 = Clock::now();
                                        const size_t doneBytes = size_t(doneCut.padded) * 4096ULL;
                                        const size_t doneOff = size_t(addr12(u32(wi))) * MiB;
                                        cpu12.parallelForTop(8u, 1u, 8u, [&](u32 lo, u32 hi) {
                                            csr::civacNoBar(workArena, doneOff + lo * (doneBytes / 8u), (hi - lo) * (doneBytes / 8u));
                                            csr::civacBarrier();
                                        });
                                        u32 part = 0u, parts = 0u, firstW = 0u, countW = 0u;
                                        if (wi >= 5u && wi <= 9u) { firstW = 0u; countW = 6u; part = u32(wi - 5u); parts = 5u; }
                                        else if (wi >= 11u)       { firstW = 6u; countW = 6u; part = u32(wi - 11u); parts = 4u; }
                                        if (countW) {
                                            const u32 tokLo = (part * nPf / parts) & ~15u;
                                            const u32 tokHi = (part + 1u == parts) ? nPf : (((part + 1u) * nPf / parts) & ~15u);
                                            foldRollBatch12(firstW, countW, tokLo, tokHi, wave.windows,
                                                            seen12, /*initSharedDma=*/firstFold,
                                                            /*flushUnseen=*/(firstW + countW == 12u));
                                            firstFold = false;
                                        }
                                        st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                                    } else {
                                        const u32 dPar = doneCut.ordinal & 1u;
                                        {
                                            auto tf0 = Clock::now();
                                            csr::foldWindowToHostMulti(
                                                cpu12, workArena, dPar, doneCut.real,
                                                foldTblForOrd(doneCut.ordinal),
                                                nPf, valid0, workArena, cb.workArena2,
                                                hostBlockBuf.data(), /*initFromSharedDma=*/firstFold, /*zeroInitHost=*/false, doneCut.padded);
                                            firstFold = false;
                                            st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                                        }
                                        if (wi + 2u < nW) {
                                            packWinMulti(csrMat, wave.windows[wi + 2u]);
                                            ringDbIn(wi + 2u);
                                        }
                                    }
                                    // Skip tail on wi==0 (heavy firstFold reading 64 MiB sharedDma) when nW >= 3
                                    // so waitDbOut(1) and ringDbIn(3) stay completely stall-free!
                                    if (hasCpuTail && tailDispCur < tailPlan.nOrd && (useRoll16 || useRoll12 || wi > 0u || nW <= 2u)) {
                                        const u32 remW = (totalWinsLeft > wi + 1u) ? (totalWinsLeft - u32(wi + 1u)) : 1u;
                                        const u32 nextE = moe_cpu::nextTailSliceEnd(tailPlan, tailDispCur, remW, /*firstWinNoFold=*/false);
                                        auto tt0 = Clock::now();
                                        moe_cpu::computeTailRangeCpu(
                                            cpu12, fullCsr, tailDispCur, nextE, cb.w3Trunk,
                                            tailBank, a2Src0, s2Src0, tailPlan,
                                            /*a2IsNz=*/true, valid0, a2Src1, s2Src1);
                                        st.tailCpuMs += std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();
                                        tailDispCur = nextE;
                                    }
                                }
                                npuThread.wait();
                                require(dbOk);
                                totalWinsLeft = (totalWinsLeft >= nW) ? (totalWinsLeft - u32(nW)) : 0u;
                                st.ffnRoutedWallMs += wWall;
                                st.ffnRoutedKernelMs += wKern;
                                st.routedWindows += u32(nW);
                            } else {
                            for (size_t wi = 0; wi < nW; ++wi) {
                                const auto &cut = wave.windows[wi];
                                const u32 par = cut.ordinal & 1u;
                                M6Command rCmd{13, gen, ++nonce, layer, 0, cut.real, cut.padded, C, rOpt0, par, u32(cut.fragments.size()), {}};
                                double wWall = 0, wKern = 0;
                                const bool hasTailLeft = (hasCpuTail && tailDispCur < tailPlan.nOrd);
                                if (wi > 0 || wi + 1 < nW || hasTailLeft) {
                                    npuThread.launch([&, rCmd]() { wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern); });
                                    if (wi > 0) {
                                        const auto &prevCut = wave.windows[wi - 1];
                                        const u32 pPar = prevCut.ordinal & 1u;
                                        auto tf0 = Clock::now();
                                        csr::foldWindowToHostMulti(
                                            cpu12, workArena, pPar, prevCut.real,
                                            hostFoldTbl[prevCut.ordinal % 3u].data(),
                                            nPf, valid0, workArena, cb.workArena2,
                                            hostBlockBuf.data(), /*initFromSharedDma=*/firstFold, /*zeroInitHost=*/false, prevCut.padded);
                                        firstFold = false;
                                        st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                                    }
                                    if (wi + 1 < nW) packWinMulti(csrMat, wave.windows[wi + 1]);
                                    if (hasTailLeft) {
                                        const u32 remW = totalWinsLeft > 0u ? totalWinsLeft : 1u;
                                        const u32 nextE = moe_cpu::nextTailSliceEnd(tailPlan, tailDispCur, remW, wi == 0u);
                                        auto tt0 = Clock::now();
                                        moe_cpu::computeTailRangeCpu(
                                            cpu12, fullCsr, tailDispCur, nextE, cb.w3Trunk,
                                            tailBank, a2Src0, s2Src0, tailPlan,
                                            /*a2IsNz=*/true, valid0, a2Src1, s2Src1);
                                        st.tailCpuMs += std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();
                                        tailDispCur = nextE;
                                    }
                                    npuThread.wait();
                                } else {
                                    wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern);
                                }
                                if (totalWinsLeft > 0u) --totalWinsLeft;
                                st.ffnRoutedWallMs += wWall;
                                st.ffnRoutedKernelMs += wKern;
                                ++st.routedWindows;
                            }
                            }
                            const auto &lastCut = wave.windows[nW - 1];
                            const u32 lPar = lastCut.ordinal & 1u;
                            if (useFusedPostLM2 && waveIdx == lastNonEmptyWave) {
                                hasPendingLastCut = true;
                                pendingLastPar = lPar;
                                pendingLastReal = lastCut.real;
                                pendingLastPadded = lastCut.padded;
                                pendingLastFoldTbl = foldTblForOrd(lastCut.ordinal);
                            } else {
                                auto tf0 = Clock::now();
                                csr::foldWindowToHostMulti(
                                    cpu12, workArena, lPar, lastCut.real,
                                    foldTblForOrd(lastCut.ordinal),
                                    nPf, valid0, workArena, cb.workArena2,
                                    hostBlockBuf.data(), /*initFromSharedDma=*/firstFold, /*zeroInitHost=*/false, lastCut.padded);
                                firstFold = false;
                                st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                            }
                        }
                        if (hasCpuTail && tailDispCur < tailPlan.nOrd) {
                            auto tt0 = Clock::now();
                            moe_cpu::computeTailRangeCpu(
                                cpu12, fullCsr, tailDispCur, tailPlan.nOrd, cb.w3Trunk,
                                tailBank, a2Src0, s2Src0, tailPlan,
                                /*a2IsNz=*/true, valid0, a2Src1, s2Src1);
                            st.tailCpuMs += std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();
                            tailDispCur = tailPlan.nOrd;
                        }
                        if (hasCpuTail && tailPlan.totalAssigns) {
                            st.tailExpertsCpu += tailPlan.nOrd;
                            st.tailAssignsCpu += tailPlan.totalAssigns;
                        }

                        if (useFusedPostLM2) {
                            const bool overlapNextHc = (layer + 1u < 40u);
                            if (useRoll16) {
                                require(!firstFold && hasPendingLastCut);
                                const auto tf0 = Clock::now();
                                const auto &cuts = waves.front().windows;
                                routedRing.acquire(cpu12, workArena, cuts.back());
                                pendingLastFoldTbl = routedRing.merge(cpu12, cuts, 13u, 16u, 0u, valid0);
                                routedRing.merge(cpu12, cuts, 8u, 14u, valid0, nPf);
                                // HC0 overwrites Phase while Post1 runs. Preserve just the
                                // chunk-1 hits of windows 14/15 in the CPU tail slab. They
                                // must precede, not follow, all original CPU-tail hits.
                                const u32 base = tailPlan.totalAssigns;
                                require(base && tailPlan.valid == nPf);
                                const size_t need = size_t(base + 4096u + cuts.back().padded) * 2048u;
                                if (tailPlan.tailOut.size() < need) tailPlan.tailOut.resize(need);
                                cpu12.parallelForTop(valid1, 32u, 8u, [&](u32 lo, u32 hi) {
                                    for (u32 m = valid0 + lo; m < valid0 + hi; ++m) {
                                        auto *hits = tailPlan.hits.data() + size_t(m) * 8u;
                                        u32 &n = tailPlan.hitCnt[m];
                                        csr::GpuFoldEntry extra[8];
                                        u32 cnt = 0u;
                                        for (u32 j = 14u; j < 16u; ++j) {
                                            const auto *src = routedRing.table[j].data() + size_t(m) * 8u;
                                            for (u32 k = 0u; k < 8u && src[k].rowIdx != csr::invalid; ++k) {
                                                require(cnt + n < 8u && src[k].rowIdx < cuts[j].padded);
                                                const u32 row = (j - 14u) * 4096u + src[k].rowIdx;
                                                std::memcpy(tailPlan.tailOut.data() + size_t(base + row) * 2048u,
                                                            workArena + 296ULL * MiB + size_t(row) * 4096u, 4096u);
                                                extra[cnt++] = {base + row, src[k].weight};
                                            }
                                        }
                                        if (cnt) {
                                            std::move_backward(hits, hits + n, hits + n + cnt);
                                            std::copy_n(extra, cnt, hits);
                                            n += cnt;
                                        }
                                    }
                                });
                                st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                            } else if (useRoll12) {
                                require(!firstFold && hasPendingLastCut);
                                auto tf0 = Clock::now();
                                csr::GpuFoldEntry *dstTbl = rollFoldTbl[15u % 12u].data();
                                cpu12.parallelForTop(32u, 1u, 8u, [&](u32 lo, u32 hi) {
                                    for (u32 m = lo * 256u; m < hi * 256u; ++m) {
                                        csr::GpuFoldEntry tmp[8];
                                        u32 n = 0u;
                                        for (u32 j = 12u; j < 16u; ++j) {
                                            const auto *src = rollFoldTbl[j % 12u].data() + size_t(m) * 8ULL;
                                            for (u32 z = 0u; z < 8u && src[z].rowIdx != csr::invalid; ++z) {
                                                require(n < 8u && src[z].rowIdx < 4096u);
                                                tmp[n] = src[z];
                                                tmp[n++].rowIdx += (j - 12u) * 4096u;
                                            }
                                        }
                                        auto *row = dstTbl + size_t(m) * 8ULL;
                                        for (u32 i = 0u; i < n; ++i) row[i] = tmp[i];
                                        if (n < 8u) row[n].rowIdx = csr::invalid;
                                    }
                                });
                                const size_t lastBytes = size_t(pendingLastPadded) * 4096ULL;
                                const size_t lastOff = size_t(addr12(15u)) * MiB;
                                cpu12.parallelForTop(8u, 1u, 8u, [&](u32 lo, u32 hi) {
                                    csr::civacNoBar(workArena, lastOff + lo * (lastBytes / 8u), (hi - lo) * (lastBytes / 8u));
                                    csr::civacBarrier();
                                });
                                st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                            } else if (hasPendingLastCut && overlapNextHc) {
                                auto tf0 = Clock::now();
                                cb.copyLastOutToHost(cb.ctx, workArena, pendingLastPar, pendingLastReal,
                                                     pendingLastPadded, lastOutHostBuf.data());
                                st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                            }
                            const bool hasTailHits = (hasCpuTail && tailPlan.totalAssigns > 0u);
                            FusedPostArgs fArgs{};
                            fArgs.hostBlock = firstFold ? nullptr : hostBlockBuf.data();
                            fArgs.initFromSharedDma = firstFold;
                            fArgs.routedArena = (useRoll16 || useRoll12 || !hasPendingLastCut || overlapNextHc) ? nullptr : workArena;
                            fArgs.lastPar = pendingLastPar;
                            fArgs.lastCutReal = pendingLastReal;
                            fArgs.lastCutPadded = pendingLastPadded;
                            fArgs.lastFoldTbl = hasPendingLastCut ? pendingLastFoldTbl : nullptr;
                            fArgs.lastOutHostOverride = useRoll16 ? reinterpret_cast<const uint16_t*>(workArena) : useRoll12
                                ? reinterpret_cast<const uint16_t*>(workArena + 352ULL * MiB)
                                : ((hasPendingLastCut && overlapNextHc) ? lastOutHostBuf.data() : nullptr);
                            fArgs.bulkInvLastOut = (!useRoll16 && !useRoll12 && hasPendingLastCut && !overlapNextHc);
                            fArgs.tailOut = hasTailHits ? tailPlan.tailOut.data() : nullptr;
                            fArgs.tailHits = hasTailHits ? tailPlan.hits.data() : nullptr;
                            fArgs.tailHitCnt = hasTailHits ? tailPlan.hitCnt.data() : nullptr;

                            fArgs.tokBase = 0u;
                            st.postGpuMs += cb.finishPostFusedSlot(cb.ctx, 0u, layer, valid0, fArgs);
                            fArgs.bulkInvLastOut = false;
                            fArgs.tokBase = valid0;
                            if (useRoll16) fArgs.lastFoldTbl = routedRing.table[13].data();
                            if (layer == 0u) {
                                // Layer 0 -> 1 overlap: slot 0 is ready and Phase(248MiB) is free (ch=1 reads lastOutHostBuf)!
                                // Copy PLE ch=0 into slot 0, launch Layer-1 ch=0 hc_ap on NPU || CPU finishes ch=1 post + PLE ch=1!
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
                                st.postGpuMs += cb.finishPostFusedSlot(cb.ctx, 1u, 0u, valid1, fArgs);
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
                                plePublished = true;
                            } else if (layer + 1u < 40u) {
                                cb.setWorkSlot(cb.ctx, 0u);
                                hc::Command nextHc0 = makeHcCmd(layer + 1u, 0u, ++nonce);
                                double nextHcW = 0.0, nextHcK = 0.0;
                                npuThread.launch([&, nextHc0]() { nextHcW = cb.invokeHcAp(cb.ctx, nextHc0, nextHcK); });
                                st.postGpuMs += cb.finishPostFusedSlot(cb.ctx, 1u, layer, valid1, fArgs);
                                npuThread.wait();
                                st.hcApWallMs += nextHcW;
                                st.hcApKernelMs += nextHcK;
                                hc0PreDone = true;
                            } else {
                                st.postGpuMs += cb.finishPostFusedSlot(cb.ctx, 1u, layer, valid1, fArgs);
                            }
                        } else {
                            if (firstFold) {
                                for (u32 chs = 0; chs < 2u; ++chs) {
                                    uint8_t *sAr = arenas[chs];
                                    const size_t blkB = size_t(valids[chs]) * 8192ULL;
#if defined(__OHOS__) && defined(__aarch64__)
                                    const size_t blkC = ((blkB / 4ULL) + 63ULL) & ~size_t(63);
                                    cpu12.parallelForTop(4u, 1u, 4u, [&](u32 tLo, u32 tHi) {
                                        for (u32 t = tLo; t < tHi; ++t) {
                                            const size_t lo = size_t(t) * blkC;
                                            if (lo < blkB) csr::civacNoBar(sAr, 248ULL * MiB + lo, std::min(blkC, blkB - lo));
                                        }
                                        csr::civacBarrier();
                                    });
#else
                                    cb.setWorkSlot(cb.ctx, chs);
                                    cb.syncWork(cb.ctx, 248ULL * MiB, blkB, true);
#endif
                                    std::memcpy(hostBlockBuf.data() + size_t(origins[chs]) * 2048ULL, sAr + 248ULL * MiB, blkB);
                                }
                                cb.setWorkSlot(cb.ctx, 0u);
                                firstFold = false;
                            }
                            if (hasCpuTail && tailPlan.totalAssigns) {
                                auto tf0 = Clock::now();
                                moe_cpu::foldTailPlanToHost(cpu12, tailPlan, nPf, hostBlockBuf.data());
                                st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                            }
                            require(!firstFold);

                            // Finish post for chunk 0, then overlap Layer (layer+1) chunk-0 hc_ap on NPU with chunk-1 finishPost on CPU!
                            st.postGpuMs += cb.finishPostFromHostSlot(cb.ctx, 0u, layer, valid0, hostBlockBuf.data());
                            if (layer >= 1u && layer + 1u < 40u) {
                                cb.setWorkSlot(cb.ctx, 0u);
                                hc::Command nextHc0 = makeHcCmd(layer + 1u, 0u, ++nonce);
                                double nextHcW = 0.0, nextHcK = 0.0;
                                npuThread.launch([&, nextHc0]() { nextHcW = cb.invokeHcAp(cb.ctx, nextHc0, nextHcK); });
                                st.postGpuMs += cb.finishPostFromHostSlot(cb.ctx, 1u, layer, valid1,
                                                                          hostBlockBuf.data() + size_t(valid0) * 2048ULL);
                                npuThread.wait();
                                st.hcApWallMs += nextHcW;
                                st.hcApKernelMs += nextHcK;
                                hc0PreDone = true;
                            } else {
                                st.postGpuMs += cb.finishPostFromHostSlot(cb.ctx, 1u, layer, valid1,
                                                                          hostBlockBuf.data() + size_t(valid0) * 2048ULL);
                            }
                        }
                    } else if (useAsyncSh) {
                        npuThread.wait();
                        st.ffnFrontWallMs += shWall;
                        st.ffnFrontKernelMs += shKern;
                    }
                }
            }

            // Publish terminal token nPf-1 (from workArena2[valid1 - 1]) into pd_state_gm + 100 MiB
            if (full) {
                cb.setWorkSlot(cb.ctx, 1u);
                cb.syncWork(cb.ctx, size_t(valid1 - 1u) * 32768ULL, 32768ULL, true);
                std::memcpy(pdState + 104857600ULL, cb.workArena2 + size_t(valid1 - 1u) * 32768ULL, 32768ULL);
                cb.syncState(cb.ctx, 104857600ULL, 32768ULL, false);
            }

            // OMC 5: pf70_df2_ctx (if wStart >= valid0, 100% of Taps live in workArena2 + 352 MiB; else stitch tail into workArena)
            const u32 wStart = nPf > 2048u ? (nPf - 2048u) : 0u;
            if (wStart >= valid0) {
                cb.setWorkSlot(cb.ctx, 1u);
            } else {
                const size_t tailTapOff = size_t(valid0 - wStart) * 5ULL * 8192ULL;
                const size_t tailTapBytes = size_t(valid1) * 5ULL * 8192ULL;
                cb.setWorkSlot(cb.ctx, 1u);
                cb.syncWork(cb.ctx, 352ULL * MiB + tailTapOff, tailTapBytes, true);
                std::memcpy(workArena + 352ULL * MiB + tailTapOff, cb.workArena2 + 352ULL * MiB + tailTapOff, tailTapBytes);
                cb.setWorkSlot(cb.ctx, 0u);
                cb.syncWork(cb.ctx, 352ULL * MiB + tailTapOff, tailTapBytes, false);
            }
            for (u32 pos = wStart; pos < nPf; pos += df2Cap) {
                const u32 subValid = std::min(df2Cap, nPf - pos);
                const u32 subPad   = (subValid + 127u) & ~127u;
                const u32 capArg   = std::max(df2Cap, subPad);
                M6Command dCmd{13, gen, ++nonce, 5, pos, subValid, subPad, capArg, 0, pos - wStart, 0, {}};
                double kms = 0;
                st.df2CtxWallMs += cb.invokeDf2Ctx(cb.ctx, dCmd, kms);
                st.df2CtxKernelMs += kms;
            }
            cb.setWorkSlot(cb.ctx, 0u);
    }
