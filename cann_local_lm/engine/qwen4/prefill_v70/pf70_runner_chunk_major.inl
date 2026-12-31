// Private modular unit included inside class pf70::PrefillProducer (pf70_runner.h) — do not include directly.

    void executeChunkMajor(ExecuteContext &rc, u32 startOrigin = 0u) {
        using Clock = std::chrono::steady_clock;
        const pd70::Bindings &owner = rc.owner;
        const u32 *prompt = rc.prompt;
        const bool sparse = rc.sparse;
        const u32 macroCap = rc.macroCap;
        const u32 df2Cap = rc.df2Cap;
        uint8_t *pdState = rc.pdState;
        uint8_t *workArena = rc.workArena;
        const PrefillCallbacks &cb = rc.cb;
        std::vector<csr::Top8> *outRoutes = rc.outRoutes;
        const bool isW24 = rc.isW24;
        const u32 C = rc.C;
        const bool useCpuGdn = rc.useCpuGdn;
        const bool useMidGpu = rc.useMidGpu;
        const bool useGpuFold = rc.useGpuFold;
        const bool useHostFold = rc.useHostFold;
        const bool full = rc.full;
        const u32 nPf = rc.nPf;
        StageAttribution &st = rc.st;
        std::vector<csr::Slots> &liveSlots = rc.liveSlots;
        std::vector<csr::W24ExactLayer> &w24Logical = rc.w24Logical;
        const u32 gen = rc.gen;
        u32 &nonce = rc.nonce;
        std::vector<float> &pleHost = rc.pleHost;

        if (cb.setWorkSlot) cb.setWorkSlot(cb.ctx, 0u);
        for (u32 origin = startOrigin; origin < nPf; origin += macroCap) {
            const u32 valid = std::min(macroCap, nPf - origin);
            const u32 padded = (valid + 127) & ~127u;
            ++st.macroChunks;
            // Only overwrite pd_state RoPE rows [0..valid-1] for >18K KV4 chunks;
            // <=18,424 chunks keep pd_state's base [0..18,431] RoPE table for Part 1 direct NPU QSA!
            const bool kv4Direct18k = (cb.kv4Store != nullptr) && (origin + valid <= 18424u);
            if (cb.kv4Store != nullptr && !kv4Direct18k) {
                cb.kv4Store->fillChunkRope(reinterpret_cast<u32*>(pdState), origin, valid);
                const size_t ropeBytes = size_t(valid) * 128ULL;
                cb.syncState(cb.ctx, pd70::bytes(pd70::ropeCos).n, ropeBytes, false);
                cb.syncState(cb.ctx, pd70::bytes(pd70::ropeSin).n, ropeBytes, false);
            }
            // Park Cpu12 and restore 0..19 caller affinity before spawning 4T embed / 16T PLE gather
            cpu12.park();

            // 1. Token embeddings -> H [valid, 8192] FP32 in workArena + 0
            {
                auto t0 = Clock::now();
                if (padded > valid) {
                    std::memset(workArena + size_t(valid) * 32768ULL, 0, size_t(padded - valid) * 32768ULL);
                }
                cb.loadEmbeddings(cb.ctx, prompt + origin, valid, reinterpret_cast<float*>(workArena));
#if defined(__OHOS__) && defined(__aarch64__)
                const size_t hBytes = size_t(padded) * 32768ULL;
                const size_t hChunk = ((hBytes / 4ULL) + 63ULL) & ~size_t(63);
                cpu12.parallelForTop(4u, 1u, 4u, [&](u32 tLo, u32 tHi) {
                    for (u32 t = tLo; t < tHi; ++t) {
                        const size_t lo = size_t(t) * hChunk;
                        if (lo < hBytes) csr::civacNoBar(workArena, lo, std::min(hChunk, hBytes - lo));
                    }
                    csr::civacBarrier();
                });
                cpu12.park();
#else
                cb.syncWork(cb.ctx, 0, size_t(padded) * 8192 * 4, false);
#endif
                st.embedMs += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            }

            // 2. Cold 16-thread FP8 PLE 3-gram gather for Layer 1:
            //    When valid >= 256, overlap 16T PLE gather asynchronously behind Layer 0 NPU hc_ap
            //    while cpu12 is still parked (joined before cpu12 unparks for Layer 0 GDN -> zero contention!).
            std::thread pleThread;
            double pleAsyncMs = 0.0;
            std::exception_ptr pleErr = nullptr;
            if (valid >= 256u) {
                pleThread = std::thread([&]() {
                    try {
                        auto t0 = Clock::now();
                        cb.gatherPle(cb.ctx, prompt, origin, valid, pleHost.data());
                        pleAsyncMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                    } catch (...) {
                        pleErr = std::current_exception();
                    }
                });
            } else {
                auto t0 = Clock::now();
                cb.gatherPle(cb.ctx, prompt, origin, valid, pleHost.data());
                st.pleGatherMs += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            }
            auto joinPleIfRunning = [&]() {
                if (pleThread.joinable()) {
                    pleThread.join();
                    st.pleGatherMs += pleAsyncMs;
                    if (pleErr) { auto e = pleErr; pleErr = nullptr; std::rethrow_exception(e); }
                }
            };
            struct JoinPleOnScopeExit {
                std::thread &t;
                ~JoinPleOnScopeExit() { if (t.joinable()) t.join(); }
            } pleGuard{pleThread};

            // 3. 40-layer clean-slate Tri-IP Prefill pipeline
            for (u32 layer = 0; layer < 40; ++layer) {
                if (layer == 1) {
                    joinPleIfRunning();
                    auto tp0 = Clock::now();
                    uint8_t *phasePtr = workArena + 248ULL * MiB;
                    const size_t validPleB = size_t(valid) * 8192ULL;
                    const size_t padPleB   = size_t(padded) * 8192ULL;
#if defined(__OHOS__) && defined(__aarch64__)
                    if (padded > valid) {
                        std::memset(phasePtr + validPleB, 0, padPleB - validPleB);
                    }
                    const size_t pleChunk = ((validPleB / 4ULL) + 63ULL) & ~size_t(63);
                    cpu12.parallelForTop(4u, 1u, 4u, [&](u32 tLo, u32 tHi) {
                        for (u32 t = tLo; t < tHi; ++t) {
                            const size_t lo = size_t(t) * pleChunk;
                            if (lo < validPleB) {
                                const size_t len = std::min(pleChunk, validPleB - lo);
                                std::memcpy(phasePtr + lo, reinterpret_cast<const uint8_t*>(pleHost.data()) + lo, len);
                                csr::civacNoBar(phasePtr, lo, len);
                            }
                        }
                        if (tLo == 0u && padPleB > validPleB) {
                            csr::civacNoBar(phasePtr, validPleB, padPleB - validPleB);
                        }
                        csr::civacBarrier();
                    });
#else
                    if (padded > valid) std::memset(phasePtr + validPleB, 0, padPleB - validPleB);
                    std::memcpy(phasePtr, pleHost.data(), validPleB);
                    cb.syncWork(cb.ctx, 248ULL * MiB, padPleB, false);
#endif
                    st.pleGatherMs += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                }

                // Preload Wave-0 slots [0..C) behind HC + GDN/QSA + PostMid + FFN_Front (~80-120 ms)
                // on non-KV4 W24 chunks >= 1 (where csr::plan always starts from expert 0..C-1).
                // Trunk stages only read banks[layer] at offset >= C * expertBytes -> 100% race-free!
                csr::Reload preW0Jobs[256]{};
                u32 nPreW0Jobs = 0u;
                bool preW0Pending = false;
                struct ScopedPreW0Drain {
                    const PrefillCallbacks &cb;
                    bool &pending;
                    ~ScopedPreW0Drain() {
                        if (pending && cb.waitReloadW24Async) {
                            try { (void)cb.waitReloadW24Async(cb.ctx); } catch (...) {}
                            pending = false;
                        }
                    }
                } drainPreW0{cb, preW0Pending};
                if (isW24 && useHostFold && (cb.kv4Store == nullptr) && (origin > 0u) && (valid >= 1024u) &&
                    (cb.beginReloadW24Async != nullptr) && (cb.submitReloadW24Async != nullptr) &&
                    (cb.waitReloadW24Async != nullptr)) {
                    for (u32 s = 0u; s < C; ++s) {
                        if (liveSlots[layer][s] != int32_t(s)) {
                            preW0Jobs[nPreW0Jobs++] = {s, s};
                        }
                    }
                    if (nPreW0Jobs > 0u) {
                        cb.beginReloadW24Async(cb.ctx, layer);
                        cb.submitReloadW24Async(cb.ctx, layer, preW0Jobs, nPreW0Jobs);
                        preW0Pending = true;
                    }
                }

                const bool isGdnLayer = (layer % 4 != 3);
                const bool useGpuGdn = isGdnLayer && useCpuGdn && (cb.gdnGpuGroups > 0u) &&
                                       cb.prepareGdnGpuCl && cb.enqueueGdnGpuCl &&
                                       cb.finishGdnGpuCl && cb.readbackGdnGpuCl && valid >= 1024u;
                const u32 kNpuG = useGpuGdn ? cb.gdnNpuGroups : (cb.gdnNpuGroups ? cb.gdnNpuGroups : 3u);
                const u32 kGpuG = useGpuGdn ? cb.gdnGpuGroups : 0u;
                const u32 devG  = kNpuG + kGpuG;
                const bool splitHcAp = isGdnLayer && useCpuGdn && (valid >= 512u) &&
                                       cb.enableHcApSplit && (kNpuG >= 1u) && (devG < 8u);
                const bool longAw4 = cb.aw4Attn && nPf > 32768u;
                const u32 w3Bit = (cb.w3Trunk ? 8u : 0u) | (cb.aw4Attn ? 16u : 0u) | (longAw4 ? 32u : 0u);

                // OMC 1: pf70_hc_ap (flags=1 on layers 0 & 1; flags=0 on layers 2..39 fed by Maleoon pf70_post).
                // On GDN layers with splitHcAp, run hc + CPU's AP planes [devG..8) first so 8-core CPU starts
                // GDN immediately while NPU finishes GPU's [kNpuG..devG) and NPU's [0..kNpuG) AP planes!
                {
                    hc::Command cmd{0x34434650, origin, valid, layer, C, gen, ++nonce, nPf, (layer <= 1 ? 1u : 0u), {}};
                    if (splitHcAp) {
                        cmd.reserved[0] = 2u | w3Bit | (devG << 8u) | (8u << 16u);
                    } else if (w3Bit) {
                        cmd.reserved[0] = w3Bit;
                    }
                    double kms = 0;
                    st.hcApWallMs += cb.invokeHcAp(cb.ctx, cmd, kms);
                    st.hcApKernelMs += kms;
                }
                if (cb.onPrefillTapChunk && layer >= 20u && layer <= 36u && (layer % 4u) == 0u) {
                    cb.onPrefillTapChunk(cb.ctx, 0u, layer, origin, valid, nPf, workArena);
                }

                // OMC 2 (pf70_gdn_ao: Tri-IP NPU L1-Cube || 12T CPU GDN + Overlapped NPU AO) or OMC 3 (pf70_qsa_ao)
                bool midAoAt248 = false;
                if (isGdnLayer) {
                    const bool canGdnAo248 = useMidGpu && (cb.invokePostMid248 != nullptr);
                    const u32 gdnW3Bit = (cb.w3Trunk ? 16u : 0u) | (cb.aw4Attn ? 128u : 0u) | (longAw4 ? 256u : 0u);
                    if (useCpuGdn) {
                        const uint8_t *layerBank = cb.getLayerBank(cb.ctx, layer);
                        require(layerBank != nullptr);
                        const u32 gdnIdx = layer - layer / 4;
                        const size_t histOff = size_t(gdnIdx) * 548864ULL * 4ULL;
                        const size_t histLen = 24576ULL * 4ULL + 1048576ULL; // convRing + Bank-0 S

                        if (valid >= 512u) {
                            // Keep stripStep = 1024u so ws.gatedStage stays 8 MiB (100% L3-cache resident across 8 Big Cores!),
                            // and defer AO to ONE single full-valid AO call (with aoTo248!) after all WY strips finish reading Planes!
                            const u32 stripStep = 1024u;
                            midAoAt248 = canGdnAo248;
                            if (useGpuGdn) {
                                auto ta0 = Clock::now();
                                cb.prepareGdnGpuCl(cb.ctx, kNpuG, kGpuG, origin, layer, C, layerBank, pdState);
                                st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - ta0).count();
                            }

                            hc::Command apGpuCmd{}, apNpuCmd{};
                            if (splitHcAp) {
                                if (kGpuG > 0u) {
                                    apGpuCmd = hc::Command{0x34434650, origin, valid, layer, C, gen, ++nonce, nPf, 0u, {}};
                                    apGpuCmd.reserved[0] = 3u | w3Bit | (kNpuG << 8u) | (devG << 16u);
                                }
                                apNpuCmd = hc::Command{0x34434650, origin, valid, layer, C, gen, ++nonce, nPf, 0u, {}};
                                apNpuCmd.reserved[0] = 3u | w3Bit | (0u << 8u) | (kNpuG << 16u);
                            }

                            float cpuRowPeak[2][gdn_cpu::HostWorkspace::kMaxSubStrip];
                            const u32 nStrips = (valid + stripStep - 1u) / stripStep;
                            const bool useGdnDb = kEnablePersistentDoorbells && (nStrips >= 2u && nStrips <= 8u);
                            if (useGdnDb) {
                                constexpr size_t kGdnDbOut = 344ULL * MiB + 6084ULL * KiB;
                                constexpr size_t kGdnDbIn  = 344ULL * MiB + 6088ULL * KiB;
                                const u32 dbNonce  = ++nonce;
                                const u32 tickBase = 0x5B000000u | ((dbNonce & 0xFFFFu) << 8u);
                                std::memset(workArena + kGdnDbOut, 0, size_t(nStrips) * 64u);
                                std::memset(workArena + kGdnDbIn,  0, 64u);
                                csr::civacNoBar(workArena, kGdnDbOut, size_t(nStrips) * 64u);
                                csr::civacNoBar(workArena, kGdnDbIn,  64u);
                                csr::civacBarrier();
                                std::atomic_thread_fence(std::memory_order_release);

                                oracle::Command gdnDbCmd(owner.board, origin, valid, layer, C, cb.w3Trunk, cb.kv4Store != nullptr);
                                gdnDbCmd.generation  = gen;
                                gdnDbCmd.nonce       = dbNonce;
                                const bool halfWire = PF70_HAS_FP16_NEON && longAw4 && cb.w3Trunk && C == 256u &&
                                                      kNpuG == 4u && !useGpuGdn && valid == 4096u && stripStep == 1024u;
                                gdnDbCmd.reserved[0] = (useMidGpu ? 3u : 1u) | (midAoAt248 ? 8u : 0u) | gdnW3Bit | 32u |
                                                       (halfWire ? 64u : 0u);
                                gdnDbCmd.reserved[1] = stripStep;
                                gdnDbCmd.reserved[2] = (kNpuG << 4u) | 0u;

                                double apGpuW = 0.0, apGpuK = 0.0, apNpuW = 0.0, apNpuK = 0.0, gdnW = 0.0, gdnK = 0.0;
                                std::atomic<bool> npuDone{false};
                                const u32 sValid0 = std::min(stripStep, valid);
                                npuThread.launch([&, apGpuCmd, apNpuCmd, gdnDbCmd, sValid0]() {
                                    if (splitHcAp) {
                                        if (kGpuG > 0u) {
                                            apGpuW = cb.invokeHcAp(cb.ctx, apGpuCmd, apGpuK);
                                            cb.enqueueGdnGpuCl(cb.ctx, kNpuG, kGpuG, 0u, sValid0, origin);
                                        }
                                        apNpuW = cb.invokeHcAp(cb.ctx, apNpuCmd, apNpuK);
                                    } else if (kGpuG > 0u) {
                                        cb.enqueueGdnGpuCl(cb.ctx, kNpuG, kGpuG, 0u, sValid0, origin);
                                    }
                                    gdnW = cb.invokeGdnAo(cb.ctx, gdnDbCmd, gdnK);
                                    npuDone.store(true, std::memory_order_release);
                                });

                                auto waitGdnStrip = [&](u32 si) -> bool {
                                    const u32 wantTick = tickBase | (si + 1u);
                                    auto *p = reinterpret_cast<volatile u32*>(workArena + kGdnDbOut + size_t(si) * 64u);
                                    const auto deadline = Clock::now() + std::chrono::milliseconds(500);
                                    for (u32 sp = 0u; ; ++sp) {
                                        csr::civacNoBar(workArena, kGdnDbOut + size_t(si) * 64u, 64u);
                                        csr::civacBarrier();
                                        std::atomic_thread_fence(std::memory_order_acquire);
                                        if (p[0] == wantTick) return true;
                                        if (npuDone.load(std::memory_order_acquire)) {
                                            csr::civacNoBar(workArena, kGdnDbOut + size_t(si) * 64u, 64u);
                                            csr::civacBarrier();
                                            return p[0] == wantTick;
                                        }
                                        if ((sp & 1023u) == 1023u && Clock::now() > deadline) return false;
                                        csr::spinYield();
                                    }
                                };
                                auto ringGdnAo = [&](u32 word) {
                                    std::atomic_thread_fence(std::memory_order_release);
                                    auto *p = reinterpret_cast<volatile u32*>(workArena + kGdnDbIn);
                                    p[0] = word;
                                    csr::civacNoBar(workArena, kGdnDbIn, 64u);
                                    csr::civacBarrier();
                                };

                                bool dbOk = true;
                                if (halfWire) {
                                    dbOk = gdn_cpu::mergeHalfWire4096(cpu12, layer, origin, layerBank, pdState, workArena,
                                                                      gdnWs[0], cpuRowPeak[0], waitGdnStrip, st.gdnCpuBodyMs);
                                    if (!dbOk) ringGdnAo(0xDEADBEEFu);
                                }
                                bool hasPendingMerge = false;
                                u32 pendSi = 0u, pendOff = 0u, pendValid = 0u;
                                for (u32 si = 0u; !halfWire && si < nStrips; ++si) {
                                    const u32 sOff   = si * stripStep;
                                    const u32 sValid = std::min(stripStep, valid - sOff);
                                    {
                                        auto tc0 = Clock::now();
                                        if (si == 0u) {
                                            gdn_cpu::acquireCpuGdnInputsParallel(cpu12, workArena, pdState, layer, origin, valid, devG, kNpuG);
                                        }
                                        gdn_cpu::runSubStripHeadsCpu(cpu12, layer, origin, sOff, sValid, C, layerBank,
                                                                     pdState, workArena, gdnWs[si & 1u], devG * 2u, 16u,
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
                                                                         gdnWs[pendSi & 1u], workArena, cpuRowPeak[pendSi & 1u], /*doCacheSync=*/true);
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
                                            cb.enqueueGdnGpuCl(cb.ctx, kNpuG, kGpuG, nOff, std::min(stripStep, valid - nOff), origin);
                                        }
                                        auto tm0 = Clock::now();
                                        gdn_cpu::mergeAndPackA8TriIp(cpu12, kNpuG, kGpuG, sOff, sValid,
                                                                     gdnWs[si & 1u], workArena, cpuRowPeak[si & 1u], /*doCacheSync=*/true);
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
                                                                     gdnWs[pendSi & 1u], workArena, cpuRowPeak[pendSi & 1u], /*doCacheSync=*/true);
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

                            for (u32 sOff = 0; sOff < valid; sOff += stripStep, ++si) {
                                const u32 sValid = std::min(stripStep, valid - sOff);

                                oracle::Command wyCmd(owner.board, origin + sOff, sValid, layer, C, cb.w3Trunk, cb.kv4Store != nullptr);
                                wyCmd.generation = gen;
                                wyCmd.nonce = ++nonce;
                                wyCmd.reserved[0] = 4u | gdnW3Bit; // WY-only on groups [0..kNpuG) -> Gated(128MiB) + RowMaxOut
                                wyCmd.reserved[1] = sOff;
                                wyCmd.reserved[2] = (kNpuG << 4u) | 0u;

                                double wyW = 0, wyK = 0;
                                double apGpuW = 0, apGpuK = 0, apNpuW = 0, apNpuK = 0;
                                const bool firstSplitStrip = (sOff == 0u && splitHcAp);

                                if (firstSplitStrip) {
                                    // Launch NPU FIRST: AP[kNpuG..devG) -> enqueue GPU GDN -> AP[0..kNpuG) -> WY[0..kNpuG)!
                                    npuThread.launch([&, wyCmd]() {
                                        if (kGpuG > 0u) {
                                            apGpuW = cb.invokeHcAp(cb.ctx, apGpuCmd, apGpuK);
                                            cb.enqueueGdnGpuCl(cb.ctx, kNpuG, kGpuG, 0u, sValid, origin);
                                        }
                                        apNpuW = cb.invokeHcAp(cb.ctx, apNpuCmd, apNpuK);
                                        wyW = cb.invokeGdnAo(cb.ctx, wyCmd, wyK);
                                    });
                                } else {
                                    // Launch GPU + NPU FIRST before any sOff==0 CPU AP syncWork!
                                    if (kGpuG > 0u) {
                                        cb.enqueueGdnGpuCl(cb.ctx, kNpuG, kGpuG, sOff, sValid, origin);
                                    }
                                    npuThread.launch([&, wyCmd]() {
                                        wyW = cb.invokeGdnAo(cb.ctx, wyCmd, wyK);
                                    });
                                }

                                // Overlap prev strip's mergeAndPackA8TriIp + cur strip's 8-Big-Core CPU GDN [devG..8) underneath NPU WY!
                                auto tc0 = Clock::now();
                                if (hasPrevMerge) {
                                    gdn_cpu::mergeAndPackA8TriIp(cpu12, kNpuG, kGpuG, prevOff, prevValid,
                                                                 gdnWs[(si - 1u) & 1u], workArena,
                                                                 cpuRowPeak[(si - 1u) & 1u], /*doCacheSync=*/true);
                                    hasPrevMerge = false;
                                }
                                if (sOff == 0u) {
                                    gdn_cpu::acquireCpuGdnInputsParallel(cpu12, workArena, pdState, layer, origin, valid, devG, kNpuG);
                                }
                                gdn_cpu::runSubStripHeadsCpu(cpu12, layer, origin, sOff, sValid, C, layerBank,
                                                             pdState, workArena, gdnWs[si & 1u], devG * 2u, 16u,
                                                             cpuRowPeak[si & 1u], cb.w3Trunk, cb.aw4Attn);
                                st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();

                                // Wait for npuThread FIRST so any enqueueGdnGpuCl inside npuThread happens-before finishGdnGpuCl!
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
                                    gdn_cpu::mergeAndPackA8TriIp(cpu12, kNpuG, kGpuG, sOff, sValid, gdnWs[si & 1u], workArena, cpuRowPeak[si & 1u], /*doCacheSync=*/true);
                                    st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
                                }
                            }
                            if (hasPrevMerge) {
                                auto tm0 = Clock::now();
                                gdn_cpu::mergeAndPackA8TriIp(cpu12, kNpuG, kGpuG, prevOff, prevValid,
                                                             gdnWs[(si - 1u) & 1u], workArena,
                                                             cpuRowPeak[(si - 1u) & 1u], /*doCacheSync=*/true);
                                st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - tm0).count();
                            }

                            // Single full-valid NPU AO (with aoTo248!) overlapped with GPU state readback & 3-core parallel host state flush!
                            oracle::Command finAoCmd(owner.board, origin, valid, layer, C, cb.w3Trunk, cb.kv4Store != nullptr);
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
                        } else {
                            // Short prompts (valid < 512): pure 8-Big-Core CPU GDN Body + single NPU AO
                            midAoAt248 = canGdnAo248;
                            auto ta0 = Clock::now();
                            gdn_cpu::acquireCpuGdnInputsParallel(cpu12, workArena, pdState, layer, origin, valid, 0u, 0u);
                            gdn_cpu::runStrip(cpu12, layer, origin, 0, valid, C, layerBank, pdState, workArena, &gdnWs[0], cb.w3Trunk, cb.aw4Attn);
                            const u32 pCnt = padded / 128u;
                            for (u32 ks = 0; ks < 8; ++ks) {
                                cb.syncWork(cb.ctx, 232ULL * MiB + size_t(ks) * 32ULL * 65536ULL,
                                            size_t(pCnt) * 65536ULL, false);
                            }
                            cb.syncWork(cb.ctx, 344ULL * MiB + 32ULL * KiB, size_t(padded) * 4ULL, false);
                            cb.syncState(cb.ctx, histOff, histLen, false);
                            st.gdnCpuBodyMs += std::chrono::duration<double, std::milli>(Clock::now() - ta0).count();

                            oracle::Command aoCmd(owner.board, origin, valid, layer, C, cb.w3Trunk, cb.kv4Store != nullptr);
                            aoCmd.generation = gen;
                            aoCmd.nonce = ++nonce;
                            aoCmd.reserved[0] = (useMidGpu ? 3u : 1u) | (midAoAt248 ? 8u : 0u) | gdnW3Bit;
                            aoCmd.reserved[1] = 0u;
                            double kms = 0;
                            st.gdnAoWallMs += cb.invokeGdnAo(cb.ctx, aoCmd, kms);
                            st.gdnAoKernelMs += kms;
                        }
                    } else {
                        midAoAt248 = canGdnAo248;
                        oracle::Command cmd(owner.board, origin, valid, layer, C, cb.w3Trunk, cb.kv4Store != nullptr);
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
                                       ((cb.kv4Store && !kv4Direct18k) ? 16u : 0u) | (cb.aw4Attn ? 32u : 0u);
                    midAoAt248 = canAo248;

                    if (cb.kv4Store != nullptr) {
                        const uint8_t *layerBank = cb.getLayerBank(cb.ctx, layer);
                        require(layerBank != nullptr);
                        // Step 1: OMC 3 subMode = 1 -> publish post-RoPE K/V + kblk + QidxH
                        {
                            qsa_ref::Command c1{qsa_ref::commandMagic, origin, valid, layer, C, gen, ++nonce, spFlag, {}};
                            c1.reserved[0] = 1u;
                            double k1 = 0;
                            st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c1, k1);
                            st.qsaAoKernelMs += k1;
                        }
                        if (kv4Direct18k) {
                            // Part 1 (<=18,424): ingest + round-trip KV4 spatial FP16 into pd_state[origin..+valid] -> NPU subMode=2!
                            {
                                auto tq0 = Clock::now();
                                qsa_cpu::ingestChunkKv4CpuAt(cpu12, layer, origin, valid, sparse,
                                                             origin, pdState, *cb.kv4Store);
                                qsa_cpu::roundTripKv4ToPdStateCpu(cpu12, layer, origin, valid, pdState, *cb.kv4Store);
                                if (layer == 23u && sparse) {
                                    qsa_cpu::captureL23ScoresKv4Cpu(origin, valid, workArena, *cb.kv4Store);
                                }
                                st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tq0).count();
                            }
                            {
                                qsa_ref::Command c2{qsa_ref::commandMagic, origin, valid, layer, C, gen, ++nonce, spFlag, {}};
                                c2.reserved[0] = 2u;
                                double k2 = 0;
                                st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c2, k2);
                                st.qsaAoKernelMs += k2;
                            }
                        } else if (sparse) {
                            // Part 2 (>18,424, sparse): 10.41 TOPS NPU subMode=6 + 2-slot ping-pong NPU subMode=5 (0% CPU fallback)!
                            {
                                auto tq0 = Clock::now();
                                qsa_cpu::ingestChunkKv4Cpu(cpu12, layer, origin, valid, sparse, pdState, *cb.kv4Store);
                                qsa_cpu::prepareSubMode6InputsCpu(cpu12, layer, origin, valid,
                                                                  workArena, *cb.kv4Store, kv4Plan, nPf);
                                st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tq0).count();
                            }
                            {
                                qsa_ref::Command c6{qsa_ref::commandMagic, origin, valid, layer, C, gen, ++nonce, spFlag, {}};
                                kv4Plan.scoreCommand(c6.reserved);
                                double k6 = 0;
                                st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c6, k6);
                                st.qsaAoKernelMs += k6;
                            }
                            {
                                auto tf0 = Clock::now();
                                qsa_cpu::finishSubMode6PlanCpu(cpu12, layer, origin, valid,
                                                               workArena, *cb.kv4Store, kv4Plan);
                                st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                            }
                            const size_t nBatches = kv4Plan.batches.size();
                            require(nBatches != 0u);
                            {
                                auto stageC5 = [&](size_t bi) {
                                    qsa_cpu::stageKv4Batch(cpu12, layer, origin, bi, pdState, workArena, *cb.kv4Store, kv4Plan);
                                };
                                auto ts0 = Clock::now();
                                stageC5(0u);
                                st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - ts0).count();
                                for (size_t bi = 0u; bi < nBatches; ++bi) {
                                    qsa_ref::Command c5{qsa_ref::commandMagic, origin, valid, layer, C, gen, ++nonce, spFlag, {}};
                                    kv4Plan.batchCommand(c5.reserved, layer, bi);
                                    if (bi + 1u < nBatches) {
                                        double k5 = 0.0;
                                        auto tp0 = Clock::now();
                                        npuThread.launch([&, c5]() { cb.invokeQsaAo(cb.ctx, c5, k5); });
                                        stageC5(bi + 1u);
                                        npuThread.wait();
                                        st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                                        st.qsaAoKernelMs += k5;
                                    } else {
                                        double k5 = 0;
                                        st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c5, k5);
                                        st.qsaAoKernelMs += k5;
                                    }
                                }
                            }
                        } else {
                            auto tq0 = Clock::now();
                            qsa_cpu::ingestChunkKv4Cpu(cpu12, layer, origin, valid, sparse, pdState, *cb.kv4Store);
                            qsa_cpu::runPanelsKv4Cpu(cpu12, layer, origin, valid, sparse, C, cb.w3Trunk,
                                                     layerBank, pdState, workArena, *cb.kv4Store, cb.aw4Attn);
                            st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tq0).count();
                        }
                        // Step 3: OMC 3 subMode = 3 (AO projection -> 248 MiB when canAo248, else 192 MiB)
                        {
                            qsa_ref::Command c3{qsa_ref::commandMagic, origin, valid, layer, C, gen, ++nonce, spFlag, {}};
                            c3.reserved[0] = 3u;
                            double k3 = 0;
                            st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c3, k3);
                            st.qsaAoKernelMs += k3;
                        }
                    } else if (useCpuGdn && valid >= 1024u) {
                        const uint8_t *layerBank = cb.getLayerBank(cb.ctx, layer);
                        require(layerBank != nullptr);
                        const bool hasQsaGpu = (cb.enqueueQsaGpuCl != nullptr && cb.finishQsaGpuCl != nullptr && valid >= 2048u);
                        const u32 maxAligned = valid & ~127u;
                        u32 mGpu = 0u, mCpu = 0u;
                        if (hasQsaGpu) {
                            // Balanced non-straggling 3-IP splits (both GPU and 8-Core CPU finish underneath NPU in 40L E2E!):
                            if (origin == 0u) {
                                mGpu = 384u;
                                mCpu = sparse ? 1152u : 1024u;
                            } else {
                                mGpu = 256u;
                                mCpu = sparse ? 640u : 384u;
                            }
                        } else {
                            // E2E-balanced 19T CPU QSA splits (Wave-7 QsaExtraPool):
                            mCpu = (origin == 0u) ? (sparse ? 1536u : 1408u) : (sparse ? 1152u : 512u);
                        }
                        if (mGpu > maxAligned) mGpu = maxAligned;
                        if (mGpu + mCpu > maxAligned) mCpu = maxAligned - mGpu;
                        const u32 mNpuLo = mGpu + mCpu;
                        const bool useQsaSuffix = sparse && (mGpu == 0u) && (origin >= 4096u) && (valid >= 2048u) &&
                                                  (mCpu > 0u) && (mCpu < maxAligned);
                        const u32 npuBegin = useQsaSuffix ? 0u : mNpuLo;
                        const u32 npuEnd   = useQsaSuffix ? (maxAligned - mCpu) : valid;
                        const u32 cpuBegin = useQsaSuffix ? npuEnd : mGpu;
                        const u32 cpuEnd   = useQsaSuffix ? valid : mNpuLo;

                        if (kEnablePersistentDoorbells) {
                            // Stage P1-E: 3-in-1 Persistent Doorbell (3 -> 1 NNRT call, hides preparePreKv behind publishKV!)
                            constexpr size_t kQsaDbOut = 344ULL * MiB + 6084ULL * KiB;
                            constexpr size_t kQsaDbIn  = 344ULL * MiB + 6088ULL * KiB;
                            const u32 dbNonce  = ++nonce;
                            const u32 tickBase = 0x5C000000u | ((dbNonce & 0xFFFFu) << 8u);
                            std::memset(workArena + kQsaDbOut, 0, 64u);
                            std::memset(workArena + kQsaDbIn,  0, 64u);
                            csr::civacNoBar(workArena, kQsaDbOut, 64u);
                            csr::civacNoBar(workArena, kQsaDbIn,  64u);
                            csr::civacBarrier();
                            std::atomic_thread_fence(std::memory_order_release);

                            qsa_ref::Command cDb{qsa_ref::commandMagic, origin, valid, layer, C, gen, dbNonce, spFlag, {}};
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
                                qsa_cpu::preparePanelsPreKvCpu(cpu12, layer, origin, cpuBegin, cpuEnd, valid, pdState, workArena);
                            }
                            auto waitQsaKv = [&]() -> bool {
                                const u32 wantTick = tickBase | 1u;
                                auto *p = reinterpret_cast<volatile u32*>(workArena + kQsaDbOut);
                                const auto deadline = Clock::now() + std::chrono::milliseconds(500);
                                for (u32 sp = 0u; ; ++sp) {
                                    csr::civacNoBar(workArena, kQsaDbOut, 64u);
                                    csr::civacBarrier();
                                    std::atomic_thread_fence(std::memory_order_acquire);
                                    if (p[0] == wantTick) return true;
                                    if (npuDone.load(std::memory_order_acquire)) {
                                        csr::civacNoBar(workArena, kQsaDbOut, 64u);
                                        csr::civacBarrier();
                                        return p[0] == wantTick;
                                    }
                                    if ((sp & 1023u) == 1023u && Clock::now() > deadline) return false;
                                    csr::spinYield();
                                }
                            };
                            auto ringQsaRes = [&](u32 word) {
                                std::atomic_thread_fence(std::memory_order_release);
                                auto *p = reinterpret_cast<volatile u32*>(workArena + kQsaDbIn);
                                p[0] = word;
                                csr::civacNoBar(workArena, kQsaDbIn, 64u);
                                csr::civacBarrier();
                            };
                            if (waitQsaKv()) {
                                if (mCpu > 0u) {
                                    qsa_cpu::preparePanelsPostKvCpu(cpu12, layer, origin, cpuBegin, cpuEnd, valid, sparse,
                                                                    pdState, workArena, qsaStaging);
                                }
                                if (mGpu > 0u) {
                                    cb.enqueueQsaGpuCl(cb.ctx, layer, origin, 0u, mGpu, sparse);
                                }
                                if (mCpu > 0u) {
                                    qsa_cpu::computePanelsRangeCpu(cpu12, layer, origin, cpuBegin, cpuEnd, valid, sparse,
                                                                   C, cb.w3Trunk, layerBank, pdState, workArena, &qsaStaging, cb.aw4Attn);
                                }
                                if (mGpu > 0u) cb.finishQsaGpuCl(cb.ctx);
                                if (mCpu > 0u) {
                                    qsa_cpu::publishPanelsRangeCpu(cpu12, cpuBegin, cpuEnd, workArena);
                                }
                                ringQsaRes(tickBase | 0x80u);
                            } else {
                                ringQsaRes(0xDEADBEEFu);
                            }
                            npuThread.wait();
                            st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tq0).count();
                            st.qsaAoKernelMs += qsaK;
                        } else {
                        // Step 1: subMode = 1 (publish KV + sparse QidxH / kblk)
                        {
                            qsa_ref::Command c1{qsa_ref::commandMagic, origin, valid, layer, C, gen, ++nonce, spFlag, {}};
                            c1.reserved[0] = 1u;
                            double k1 = 0;
                            st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c1, k1);
                            st.qsaAoKernelMs += k1;
                        }
                        // Step 2: True 3-IP parallel query panels
                        {
                            auto tq0 = Clock::now();
                            double k2 = 0;
                            if (mCpu > 0u) {
                                qsa_cpu::preparePanelsRangeCpu(cpu12, layer, origin, cpuBegin, cpuEnd, valid, sparse,
                                                               C, cb.w3Trunk, layerBank, pdState, workArena, qsaStaging);
                            }
                            if (mGpu > 0u) {
                                cb.enqueueQsaGpuCl(cb.ctx, layer, origin, 0u, mGpu, sparse);
                            }
                            if (npuBegin < npuEnd) {
                                qsa_ref::Command c2{qsa_ref::commandMagic, origin, valid, layer, C, gen, ++nonce, spFlag, {}};
                                c2.reserved[0] = useQsaSuffix
                                    ? qsa_ref::Command::encodeNpuRange(2u, npuBegin, npuEnd)
                                    : (2u | ((mNpuLo / 128u) << 16u));
                                npuThread.launch([&, c2]() {
                                    (void)cb.invokeQsaAo(cb.ctx, c2, k2);
                                });
                            }
                            if (mCpu > 0u) {
                                qsa_cpu::computePanelsRangeCpu(cpu12, layer, origin, cpuBegin, cpuEnd, valid, sparse,
                                                               C, cb.w3Trunk, layerBank, pdState, workArena, &qsaStaging, cb.aw4Attn);
                            }
                            if (npuBegin < npuEnd) npuThread.wait();
                            if (mGpu > 0u) cb.finishQsaGpuCl(cb.ctx);
                            if (mCpu > 0u) {
                                qsa_cpu::publishPanelsRangeCpu(cpu12, cpuBegin, cpuEnd, workArena);
                            }
                            st.qsaAoWallMs += std::chrono::duration<double, std::milli>(Clock::now() - tq0).count();
                            st.qsaAoKernelMs += k2;
                        }
                        // Step 3: subMode = 3 (AO projection -> 248 MiB when canAo248, else 192 MiB)
                        {
                            qsa_ref::Command c3{qsa_ref::commandMagic, origin, valid, layer, C, gen, ++nonce, spFlag, {}};
                            c3.reserved[0] = 3u;
                            double k3 = 0;
                            st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, c3, k3);
                            st.qsaAoKernelMs += k3;
                        }
                        }
                    } else {
                        qsa_ref::Command cmd{qsa_ref::commandMagic, origin, valid, layer, C, gen, ++nonce, spFlag, {}};
                        double kms = 0;
                        st.qsaAoWallMs += cb.invokeQsaAo(cb.ctx, cmd, kms);
                        st.qsaAoKernelMs += kms;
                    }
                    if (!cb.kv4Store && cb.onPrefillL23Scores && layer == 23u && sparse && (origin + valid == nPf)) {
                        cb.onPrefillL23Scores(cb.ctx, 0u, origin, valid, nPf, workArena, pdState);
                    }
                }

                // Mid-layer Post: 1-pass 3-IP post248 when AO is at 248 MiB, else 2-IP post192!
                if (useMidGpu) {
                    if (midAoAt248 && cb.invokePostMid248) {
                        st.postMidGpuMs += cb.invokePostMid248(cb.ctx, layer, valid);
                    } else {
                        st.postMidGpuMs += cb.invokePostMidCl(cb.ctx, layer, valid);
                    }
                }

                // OMC 4 Front: pf70_ffn_moe (opt0 = 0/2; opt1 = 1 skips prepare() when mid-GPU ran it;
                // opt2 = 1 skips NPU SharedFFN so NPU SharedFFN (opt2 = 2) can overlap CPU CSR Route+Plan+Pack(0)!)
                const bool useCpuSharedFfn = cb.enableCpuSharedFfn && useCpuGdn && useGpuFold &&
                                             (cb.drainFoldCl != nullptr) && (valid >= 512u);
                const bool useAsyncSharedFfn = !useCpuSharedFfn && cb.enableAsyncSharedFfn &&
                                               (useGpuFold || useHostFold) && (valid >= 512u);
                const u32 fOpt0 = cb.w3Trunk ? 2u : 0u;
                const u32 fAw4Opt1 = cb.aw4Attn ? 2u : 0u;
                {
                    const u32 fOpt2 = (useCpuSharedFfn || useAsyncSharedFfn) ? 1u : 0u;
                    M6Command cmd{13, gen, ++nonce, layer, origin, valid, padded, C, fOpt0, (useMidGpu ? 1u : 0u) | fAw4Opt1, fOpt2, {}};
                    double kms = 0;
                    const double wms = cb.invokeFfnMoe(cb.ctx, cmd, kms);
                    st.ffnFrontRouterWallMs += wms;
                    st.ffnFrontRouterKernelMs += kms;
                    st.ffnFrontWallMs += wms;
                    st.ffnFrontKernelMs += kms;
                }

                // CPU 8-Big-Core CSR Route + Plan + Tri-IP Overlapped (CPU Pack(w+1) || NPU Routed(w) || GPU Fold(w-1))
                {
                    double asyncShWall = 0.0, asyncShKern = 0.0;
                    if (useAsyncSharedFfn) {
                        // Overlap NPU Cube SharedFFN (writes Phase[248..280 MiB]) 100% in parallel with
                        // CPU CSR sync + Top-8 route + plan + Window-0 pack (writes Phase[280..288 MiB] + Meta)!
                        M6Command shCmd{13, gen, ++nonce, layer, origin, valid, padded, C, fOpt0, 1u | fAw4Opt1, 2u, {}};
                        npuThread.launch([&, shCmd]() {
                            asyncShWall = cb.invokeFfnMoe(cb.ctx, shCmd, asyncShKern);
                        });
                    }
                    auto t0 = Clock::now();
#if defined(__OHOS__) && defined(__aarch64__)
                    csr::syncCsrInputsParallel(cpu12, workArena, valid, padded, !(useGpuFold || useHostFold));
#else
                    const u32 a2Panels = padded / 128u;
                    for (u32 ks = 0; ks < 4u; ++ks) {
                        cb.syncWork(cb.ctx, 224ULL * MiB + size_t(ks) * 2ULL * MiB,
                                    size_t(a2Panels) * 65536ULL, true);
                    }
                    if (!(useGpuFold || useHostFold)) {
                        cb.syncWork(cb.ctx, 248ULL * MiB, size_t(valid) * 2048 * 4, true);        // Shared block out
                    }
                    cb.syncWork(cb.ctx, 344ULL * MiB + 16ULL * KiB, size_t(padded) * 4, true);    // S2
                    cb.syncWork(cb.ctx, 344ULL * MiB + 1152ULL * KiB, size_t(valid) * 1024, true);// Router logits
#endif

                    const int8_t *a2Src = reinterpret_cast<const int8_t*>(workArena + 224ULL * MiB);
                    float *sharedBlock  = reinterpret_cast<float*>(workArena + 248ULL * MiB);
                    const float *s2Src  = reinterpret_cast<const float*>(workArena + 344ULL * MiB + 16ULL * KiB);
                    const float *rLogits= reinterpret_cast<const float*>(workArena + 344ULL * MiB + 1152ULL * KiB);

                    top8Scratch.resize(valid);
                    csr::routesInto(cpu12, rLogits, valid, top8Scratch.data(),
                                    (valid >= 256u) ? cb.routeTrunc : csr::RouteTrunc{},
                                    origin, nPf);
                    if (outRoutes) {
                        std::memcpy(outRoutes->data() + size_t(layer) * nPf + origin,
                                    top8Scratch.data(), size_t(valid) * sizeof(csr::Top8));
                    }
                    if (isW24) {
                        for (u32 t = 0; t < valid; ++t) w24Logical[layer].observe(origin + t, top8Scratch[t], cb.kv4Store != nullptr);
                    }
                    fullCsrScratch.buildFrom(cpu12, top8Scratch.data(), valid);
                    const csr::Csr &fullCsr = fullCsrScratch;
                    const bool tryCpuTail = useHostFold && (cb.cpuTailMax > 0u) && (C == 256u) &&
                                            (cb.getLayerBank != nullptr) && (valid >= cb.cpuTailMinValid);
                    tailExpertsScratch.clear();
                    if (tryCpuTail) {
                        moe_cpu::splitCsrHeavyAndTail(fullCsr, cb.cpuTailMax, cb.cpuTailMaxAssigns,
                                                      npuCsrScratch, tailExpertsScratch);
                    }
                    const csr::Csr &csrMat = tryCpuTail ? npuCsrScratch : fullCsr;
                    const bool hasCpuTail = tryCpuTail && !tailExpertsScratch.empty();
                    if (preW0Pending) {
                        st.w24ReloadMs += cb.waitReloadW24Async(cb.ctx);
                        preW0Pending = false;
                        st.w24WaveLoads += nPreW0Jobs;
                        for (u32 pi = 0u; pi < nPreW0Jobs; ++pi) {
                            liveSlots[layer][preW0Jobs[pi].slot] = int32_t(preW0Jobs[pi].expert);
                        }
                    }
                    std::vector<csr::Wave> waves;
                    if (isW24 && cb.kv4Store != nullptr && C >= 128u && C < 256u) {
                        // Ping-pong contiguous 2-band W24 planner for 256K KV4 offload (zero extra RAM):
                        // Let M = 256 - C (<= C). Deterministic 1-to-1 slot ownership:
                        //   - Middle band [M .. C-1] is permanently pinned in slots [M .. C-1] (0 reloads!)
                        //   - Low band    [0 .. M-1] uses slots [0 .. M-1] (slot = e)
                        //   - High band   [C .. 255] uses slots [0 .. M-1] (slot = e - C)
                        // Every wave covers a contiguous expert range (preserving csr::pack contiguity
                        // for ANY active-expert subset including 0-token holes), cutting W24 SSD reloads
                        // in HALF on every chunk >= 1 (224 -> <=112 experts/layer/chunk at C=144)!
                        const u32 M = 256u - C;
                        csr::Slots slots = liveSlots[layer];
                        auto inv = csr::invert(slots);
                        u32 missLow = 0u, missHigh = 0u;
                        for (u32 e = 0u; e < C; ++e) {
                            if (csrMat.offset[e] != csrMat.offset[e + 1u] && inv[e] < 0) ++missLow;
                        }
                        for (u32 e = M; e < 256u; ++e) {
                            if (csrMat.offset[e] != csrMat.offset[e + 1u] && inv[e] < 0) ++missHigh;
                        }
                        const u32 perChunkMax = cb.w3Trunk ? 12u : 11u;
                        const u32 maxOrd = (csrMat.numTokens <= 4096u) ? perChunkMax
                                         : (perChunkMax * ((csrMat.numTokens + 4095u) / 4096u));
                        u32 ordinal = 0u;
                        auto emitBand = [&](u32 eBeg, u32 eEnd) {
                            bool anyActive = false;
                            for (u32 e = eBeg; e < eEnd; ++e) {
                                if (csrMat.offset[e] != csrMat.offset[e + 1u]) { anyActive = true; break; }
                            }
                            if (!anyActive) return;
                            csr::Wave wv;
                            wv.windows.reserve(maxOrd);
                            for (u32 e = eBeg; e < eEnd; ++e) {
                                if (csrMat.offset[e] == csrMat.offset[e + 1u] || inv[e] >= 0) continue;
                                const u32 s = (e >= C) ? (e - C) : e;
                                require(s < C);
                                if (slots[s] != -1) {
                                    require(u32(slots[s]) < eBeg || u32(slots[s]) >= eEnd);
                                    inv[slots[s]] = -1;
                                }
                                slots[s] = int32_t(e);
                                inv[e] = int32_t(s);
                                wv.loads.push_back({s, e});
                            }
                            wv.after = slots;
                            csr::Cut cut{u32(waves.size()), ordinal, 0u, 0u, {}, {}};
                            cut.fragments.reserve(64u); cut.csrFirst.reserve(64u);
                            auto closeCut = [&]() {
                                require(cut.real && ++ordinal <= maxOrd);
                                wv.windows.push_back(std::move(cut));
                                cut = csr::Cut{u32(waves.size()), ordinal, 0u, 0u, {}, {}};
                                cut.fragments.reserve(64u); cut.csrFirst.reserve(64u);
                            };
                            for (u32 e = eBeg; e < eEnd; ++e) {
                                u32 p = csrMat.offset[e];
                                const u32 end = csrMat.offset[e + 1u];
                                if (p == end) continue;
                                require(inv[e] >= 0);
                                while (p < end) {
                                    const u32 space = 4096u - cut.padded;
                                    const u32 rem = end - p;
                                    const bool fin = ((rem + 15u) & ~15u) <= space;
                                    const u32 n = fin ? rem : (space & ~63u);
                                    if (n) {
                                        const u32 pad = (n + 15u) & ~15u;
                                        cut.fragments.push_back({u32(inv[e]), cut.padded, n, pad});
                                        cut.csrFirst.push_back(p);
                                        cut.padded += pad;
                                        cut.real += n;
                                        p += n;
                                    }
                                    if (!fin) { require(4096u - cut.padded <= 48u); closeCut(); }
                                }
                            }
                            if (cut.real) closeCut();
                            waves.push_back(std::move(wv));
                        };
                        if (missLow <= missHigh) {
                            emitBand(0u, C);
                            emitBand(C, 256u);
                        } else {
                            emitBand(M, 256u);
                            emitBand(0u, M);
                        }
                    } else {
                        waves = csr::plan(csrMat, liveSlots[layer], 4096, cb.w3Trunk);
                    }
                    for (const auto &wv : waves) {
                        for (const auto &ct : wv.windows) {
                            st.routedExpertsNpu += u32(ct.fragments.size());
                            st.routedPaddedNpu += ct.padded;
                        }
                    }
                    {
                        const double rpMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                        st.csrRoutePlanMs += rpMs;
                        st.csrRoutePackMs += rpMs;
                    }

                    auto packWindow = [&](const csr::Cut &cut, csr::GpuFoldEntry *stagedDst = nullptr) {
                        auto tp0 = Clock::now();
                        const u32 par = cut.ordinal & 1u;
                        const size_t packOff = 248ULL * MiB + (32ULL + 8ULL * par) * MiB;
                        const size_t recOff  = 344ULL * MiB + (5776ULL + 64ULL * par) * KiB;
                        const size_t fragOff = 344ULL * MiB + (5920ULL + 64ULL * par) * KiB;
                        auto *packPtr = reinterpret_cast<int8_t*>(workArena + packOff);
                        auto *recPtr  = reinterpret_cast<phase::Window*>(workArena + recOff);
                        auto *fragPtr = reinterpret_cast<phase::Fragment*>(workArena + fragOff);
                        const bool buildFoldTbl = (useGpuFold || useHostFold);
                        csr::GpuFoldEntry *foldDst = nullptr;
                        size_t foldTblOff = 0;
                        if (buildFoldTbl) {
                            if (stagedDst) {
                                foldDst = stagedDst;
                            } else {
                                foldTblOff = 344ULL * MiB + (7344ULL + 256ULL * par) * KiB;
                                foldDst = reinterpret_cast<csr::GpuFoldEntry*>(workArena + foldTblOff);
                            }
                        }
#if defined(__OHOS__) && defined(__aarch64__)
                        (void)foldTblOff;
                        csr::pack(cpu12, csrMat, cut, a2Src, s2Src, {packPtr, recPtr, fragPtr},
                                  foldDst, buildFoldTbl ? valid : 0u,
                                  buildFoldTbl ? foldCountsScratch.data() : nullptr,
                                  /*doCacheSync=*/true, /*syncFoldDst=*/(stagedDst == nullptr));
#else
                        csr::pack(cpu12, csrMat, cut, a2Src, s2Src, {packPtr, recPtr, fragPtr},
                                  foldDst, buildFoldTbl ? valid : 0u,
                                  buildFoldTbl ? foldCountsScratch.data() : nullptr);
                        cb.syncWork(cb.ctx, packOff, size_t(cut.padded) * 2048, false);
                        cb.syncWork(cb.ctx, recOff,  size_t(cut.padded) * sizeof(phase::Window), false);
                        cb.syncWork(cb.ctx, fragOff, ((cut.fragments.size() * sizeof(phase::Fragment) + 63) & ~size_t(63)), false);
                        if (buildFoldTbl && !stagedDst) {
                            cb.syncWork(cb.ctx, foldTblOff, size_t(valid) * 8 * sizeof(csr::GpuFoldEntry), false);
                        }
#endif
                        const double pkMs = std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
                        st.csrPackOnlyMs += pkMs;
                        st.csrRoutePackMs += pkMs;
                    };

                    if (useGpuFold) {
                        // True 3-IP Pipelined Routed MoE + Overlapped 8-Big-Core SharedFFN (race-free 2-slot ping-pong):
                        // While NPU executes window wi (par), CPU packs window wi+1 (par^1) (~0.20 ms) AND computes
                        // 1/nW slice of SharedFFN into cached host sharedStageBuf (~2.5 ms < 3.4 ms NPU window!),
                        // while GPU asynchronously folds window wi-1 (par^1, zeroInit on first window when useCpuSharedFfn).
                        const uint8_t *moeLayerBank = useCpuSharedFfn ? cb.getLayerBank(cb.ctx, layer) : nullptr;
                        const float *shGateSrc = reinterpret_cast<const float*>(workArena + 344ULL * MiB + 5248ULL * KiB);
                        u32 shTileCur = 0u;
                        const u32 nShTiles = useCpuSharedFfn ? ((valid + 31u) / 32u) : 0u;
                        u32 totalWinsLeft = 0u;
                        if (useCpuSharedFfn) {
                            require(moeLayerBank != nullptr);
                            for (const auto &wv : waves) totalWinsLeft += u32(wv.windows.size());
                            const size_t needElems = size_t(valid) * 2048ULL;
                            if (sharedA2Row.size() < needElems) sharedA2Row.resize(needElems);
                            if (sharedStageBuf.size() < needElems) sharedStageBuf.resize(needElems);
                            auto tu0 = Clock::now();
                            moe_cpu::unpackA2NzToRowMajor(cpu12, valid, a2Src, sharedA2Row.data());
                            st.csrRoutePackMs += std::chrono::duration<double, std::milli>(Clock::now() - tu0).count();
                        }

                        const size_t foldBytes = size_t(valid) * 8 * sizeof(csr::GpuFoldEntry);
                        const u32 rOpt0 = cb.w3Trunk ? 3u : 1u;
                        bool firstRoutedWin = true;
                        bool prepackedWave0Win0 = false;
                        if (useAsyncSharedFfn) {
                            if (!waves.empty() && waves[0].loads.empty() && !waves[0].windows.empty()) {
                                packWindow(waves[0].windows[0], nullptr);
                                prepackedWave0Win0 = true;
                            }
                            npuThread.wait();
                            st.sharedNpuWallMs += asyncShWall;
                            st.sharedNpuKernelMs += asyncShKern;
                            st.ffnFrontWallMs += asyncShWall;
                            st.ffnFrontKernelMs += asyncShKern;
                        }
                        for (size_t waveIdx = 0; waveIdx < waves.size(); ++waveIdx) {
                            const auto &wave = waves[waveIdx];
                            if (!wave.loads.empty()) {
                                st.w24ReloadMs += cb.reloadW24(cb.ctx, layer, wave.loads.data(), u32(wave.loads.size()));
                                st.w24WaveLoads += u32(wave.loads.size());
                            }
                            liveSlots[layer] = wave.after;
                            const size_t nW = wave.windows.size();
                            if (!nW) continue;

                            if (!(waveIdx == 0 && prepackedWave0Win0)) {
                                packWindow(wave.windows[0], nullptr);
                            }
                            for (size_t wi = 0; wi < nW; ++wi) {
                                const auto &cut = wave.windows[wi];
                                const u32 par = cut.ordinal & 1u;
                                M6Command rCmd{13, gen, ++nonce, layer, 0, cut.real, cut.padded, C, rOpt0, par, u32(cut.fragments.size()), {}};
                                double wWall = 0, wKern = 0;
                                const bool hasCpuOverlap = (wi + 1 < nW) || (shTileCur < nShTiles);
                                if (hasCpuOverlap) {
                                    npuThread.launch([&, rCmd]() {
                                        wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern);
                                    });
                                    if (wi + 1 < nW) {
                                        packWindow(wave.windows[wi + 1], stagedFoldTbl.data());
                                    }
                                    if (shTileCur < nShTiles) {
                                        const u32 remW = totalWinsLeft > 0u ? totalWinsLeft : 1u;
                                        const u32 stepT = (nShTiles - shTileCur + remW - 1u) / remW;
                                        const u32 nextT = std::min(nShTiles, shTileCur + stepT);
                                        auto tsh0 = Clock::now();
                                        moe_cpu::runSharedFfnCpuTileRange(
                                            cpu12, layer, valid, shTileCur, nextT, C, cb.w3Trunk,
                                            moeLayerBank, sharedA2Row.data(), s2Src, shGateSrc,
                                            sharedStageBuf.data(), /*addToBlock=*/false, cb.aw4Attn);
                                        st.sharedCpuMs += std::chrono::duration<double, std::milli>(Clock::now() - tsh0).count();
                                        shTileCur = nextT;
                                    }
                                    npuThread.wait();
                                } else {
                                    wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern);
                                }
                                if (totalWinsLeft > 0u) --totalWinsLeft;
                                st.ffnRoutedWallMs += wWall;
                                st.ffnRoutedKernelMs += wKern;
                                ++st.routedWindows;

                                // Enqueue GPU fold of Output[par] (zeroInit Block on first window when useCpuSharedFfn!)
                                const u32 foldSpec = par | ((useCpuSharedFfn && firstRoutedWin) ? 2u : 0u);
                                firstRoutedWin = false;
                                st.csrFoldMs += cb.enqueueFoldCl(cb.ctx, foldSpec, valid);

                                // Now par^1 is guaranteed idle on GPU; publish staged fold table for wi+1!
                                if (wi + 1 < nW) {
                                    const u32 nextPar = wave.windows[wi + 1].ordinal & 1u;
                                    const size_t nextFoldOff = 344ULL * MiB + (7344ULL + 256ULL * nextPar) * KiB;
                                    std::memcpy(workArena + nextFoldOff, stagedFoldTbl.data(), foldBytes);
                                    cb.syncWork(cb.ctx, nextFoldOff, foldBytes, false);
                                }
                            }
                        }
                        if (useCpuSharedFfn) {
                            if (shTileCur < nShTiles) {
                                auto tsh0 = Clock::now();
                                moe_cpu::runSharedFfnCpuTileRange(
                                    cpu12, layer, valid, shTileCur, nShTiles, C, cb.w3Trunk,
                                    moeLayerBank, sharedA2Row.data(), s2Src, shGateSrc,
                                    sharedStageBuf.data(), /*addToBlock=*/false, cb.aw4Attn);
                                st.sharedCpuMs += std::chrono::duration<double, std::milli>(Clock::now() - tsh0).count();
                            }
                            auto tsAdd0 = Clock::now();
                            cb.drainFoldCl(cb.ctx);
                            moe_cpu::addSharedBlockParallel(cpu12, workArena, sharedStageBuf.data(), valid);
                            st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tsAdd0).count();
                        }
                        // Enqueue pf70_post_v2 directly after last async fold + single clFinish
                        st.postGpuMs += cb.finishPostCl(cb.ctx, layer, valid);
                    } else if (useHostFold) {
                        const u32 rOpt0 = cb.w3Trunk ? 3u : 1u;
                        const bool useFusedPostCM = (cb.finishPostFusedSlot != nullptr);
                        const uint8_t *tailBank = hasCpuTail ? cb.getLayerBank(cb.ctx, layer) : nullptr;
                        if (hasCpuTail) {
                            require(tailBank != nullptr);
                            auto tt0 = Clock::now();
                            moe_cpu::prepareTailPlan(fullCsr, tailExpertsScratch.data(),
                                                     u32(tailExpertsScratch.size()), valid, tailPlan);
                            st.tailCpuMs += std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();
                        }
                        u32 tailDispCur = 0u;
                        u32 totalWinsLeft = 0u;
                        size_t lastNonEmptyWave = SIZE_MAX;
                        for (size_t wvi = 0; wvi < waves.size(); ++wvi) {
                            totalWinsLeft += u32(waves[wvi].windows.size());
                            if (!waves[wvi].windows.empty()) lastNonEmptyWave = wvi;
                        }
                        bool firstFold = true;
                        bool hasPendingLastCut = false;
                        u32 pendingLastPar = 0u, pendingLastReal = 0u, pendingLastPadded = 0u;
                        const csr::GpuFoldEntry *pendingLastFoldTbl = nullptr;
                        bool prepackedWave0Win0 = false;
                        const bool hasAsyncW24 = isW24 && (cb.beginReloadW24Async != nullptr) &&
                                                 (cb.submitReloadW24Async != nullptr) &&
                                                 (cb.waitReloadW24Mask != nullptr) &&
                                                 (cb.waitReloadW24Async != nullptr);
                        bool asyncReloadPending = false;
                        struct ScopedAsyncReloadDrain {
                            const PrefillCallbacks &cb;
                            bool &pending;
                            ~ScopedAsyncReloadDrain() {
                                if (pending && cb.waitReloadW24Async) {
                                    try { (void)cb.waitReloadW24Async(cb.ctx); } catch (...) {}
                                    pending = false;
                                }
                            }
                        } drainAsyncW24{cb, asyncReloadPending};

                        // Race-free Wave-0 NPU / Wave-1 SSD slot-streaming overlap + per-window Wave-1 gating:
                        //   1. lastWinOfSlot[s] = max Wave-0 window reading slot s (-1 if unused in Wave 0).
                        //   2. Wave-1 loads are stably bucketed by lastWinOfSlot[slot] + 1 and submitted to the
                        //      persistent async O_DIRECT IO pool the instant NPU finishes that Wave-0 window.
                        //   3. Wave-1 windows gate only on w1NeedMask[wi] (slots first read by Wave-1 window wi)
                        //      before ringing DB_IN[wi], overlapping Wave-1 windows 0..nW1-2 with tail SSD reads!
                        const bool overlapW1 = hasAsyncW24 && (waves.size() == 2u) &&
                                               !waves[0].windows.empty() && !waves[1].windows.empty() &&
                                               !waves[1].loads.empty() &&
                                               (waves[0].windows.size() <= 64u) && (waves[1].windows.size() <= 64u);
                        u32 bCnt[66]{}, bOff[66]{};
                        csr::Reload bJobs[256]{};
                        u64 w1NeedMask[64][4]{};
                        size_t nW0Overlap = 0u;
                        if (overlapW1) {
                            nW0Overlap = waves[0].windows.size();
                            int32_t lastWinOfSlot[256];
                            std::fill_n(lastWinOfSlot, 256u, -1);
                            for (size_t wi = 0u; wi < nW0Overlap; ++wi) {
                                for (const auto &f : waves[0].windows[wi].fragments) {
                                    require(f.slot < C);
                                    lastWinOfSlot[f.slot] = int32_t(wi);
                                }
                            }
                            require(waves[1].loads.size() <= 256u);
                            u32 bCur[66]{};
                            for (const auto &j : waves[1].loads) {
                                require(j.slot < C && j.expert < 256u);
                                ++bCnt[size_t(lastWinOfSlot[j.slot] + 1)];
                            }
                            for (size_t b = 0u; b <= nW0Overlap; ++b) {
                                bOff[b + 1u] = bOff[b] + bCnt[b];
                                bCur[b] = bOff[b];
                            }
                            for (const auto &j : waves[1].loads) {
                                const size_t b = size_t(lastWinOfSlot[j.slot] + 1);
                                bJobs[bCur[b]++] = j;
                            }
                            const size_t nW1Overlap = waves[1].windows.size();
                            int32_t firstWinW1[256];
                            std::fill_n(firstWinW1, 256u, -1);
                            for (size_t wi = 0u; wi < nW1Overlap; ++wi) {
                                for (const auto &f : waves[1].windows[wi].fragments) {
                                    require(f.slot < C);
                                    if (firstWinW1[f.slot] < 0) firstWinW1[f.slot] = int32_t(wi);
                                }
                            }
                            for (const auto &j : waves[1].loads) {
                                const int32_t fw = firstWinW1[j.slot];
                                if (fw >= 0 && size_t(fw) < nW1Overlap) {
                                    w1NeedMask[size_t(fw)][j.slot >> 6u] |= (1ULL << (j.slot & 63u));
                                }
                            }
                        }

                        bool wave0LoadsSubmitted = false;
                        bool w1EpochBegun = false;
                        if (useAsyncSharedFfn) {
                            if (!waves.empty()) {
                                if (waves[0].loads.empty()) {
                                    if (overlapW1) {
                                        cb.beginReloadW24Async(cb.ctx, layer);
                                        w1EpochBegun = true;
                                        if (bCnt[0] > 0u) {
                                            cb.submitReloadW24Async(cb.ctx, layer, bJobs + bOff[0], bCnt[0]);
                                            asyncReloadPending = true;
                                        }
                                    }
                                } else if (hasAsyncW24) {
                                    cb.beginReloadW24Async(cb.ctx, layer);
                                    cb.submitReloadW24Async(cb.ctx, layer, waves[0].loads.data(), u32(waves[0].loads.size()));
                                    wave0LoadsSubmitted = true;
                                    asyncReloadPending = true;
                                }
                                if (!waves[0].windows.empty()) {
                                    const auto &w0 = waves[0].windows[0];
                                    packWindow(w0, hostFoldTbl[w0.ordinal % 3u].data());
                                    prepackedWave0Win0 = true;
                                }
                            }
                            npuThread.wait();
                            st.sharedNpuWallMs += asyncShWall;
                            st.sharedNpuKernelMs += asyncShKern;
                            st.ffnFrontWallMs += asyncShWall;
                            st.ffnFrontKernelMs += asyncShKern;
                        }
                        for (size_t waveIdx = 0; waveIdx < waves.size(); ++waveIdx) {
                            const auto &wave = waves[waveIdx];
                            const bool isW1Gated = (overlapW1 && waveIdx == 1u);
                            if (waveIdx == 0u && wave0LoadsSubmitted) {
                                st.w24ReloadMs += cb.waitReloadW24Async(cb.ctx);
                                asyncReloadPending = false;
                                st.w24WaveLoads += u32(wave.loads.size());
                                liveSlots[layer] = wave.after;
                            } else if (!isW1Gated) {
                                if (!wave.loads.empty()) {
                                    st.w24ReloadMs += cb.reloadW24(cb.ctx, layer, wave.loads.data(), u32(wave.loads.size()));
                                    st.w24WaveLoads += u32(wave.loads.size());
                                }
                                liveSlots[layer] = wave.after;
                            }
                            if (overlapW1 && waveIdx == 0u && !w1EpochBegun) {
                                cb.beginReloadW24Async(cb.ctx, layer);
                                w1EpochBegun = true;
                                if (bCnt[0] > 0u) {
                                    cb.submitReloadW24Async(cb.ctx, layer, bJobs + bOff[0], bCnt[0]);
                                    asyncReloadPending = true;
                                }
                            }
                            const size_t nW = wave.windows.size();
                            if (!nW) continue;

                            if (!(waveIdx == 0 && prepackedWave0Win0)) {
                                const auto &w0 = wave.windows[0];
                                packWindow(w0, hostFoldTbl[w0.ordinal % 3u].data());
                            }
                            if (isW1Gated) {
                                const double w0Ms = cb.waitReloadW24Mask(cb.ctx, w1NeedMask[0]);
                                require(w0Ms >= 0.0, Error::Visibility);
                                st.w24ReloadMs += w0Ms;
                            }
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
                                bool dbOk = true;
                                {
                                    const auto &w1 = wave.windows[1u];
                                    packWindow(w1, hostFoldTbl[w1.ordinal % 3u].data());
                                    if (isW1Gated) {
                                        const double w1Ms = cb.waitReloadW24Mask(cb.ctx, w1NeedMask[1u]);
                                        if (w1Ms < 0.0) {
                                            abortDbIn(1u);
                                            dbOk = false;
                                        } else {
                                            st.w24ReloadOverlapWaitMs += w1Ms;
                                            ringDbIn(1u);
                                        }
                                    } else {
                                        ringDbIn(1u);
                                    }
                                }
                                if (dbOk && hasCpuTail && tailDispCur < tailPlan.nOrd) {
                                    const u32 remW0 = totalWinsLeft > 0u ? totalWinsLeft : 1u;
                                    const u32 nextE0 = moe_cpu::nextTailSliceEnd(tailPlan, tailDispCur, remW0, /*firstWinNoFold=*/true);
                                    auto tt0 = Clock::now();
                                    moe_cpu::computeTailRangeCpu(
                                        cpu12, fullCsr, tailDispCur, nextE0, cb.w3Trunk,
                                        tailBank, a2Src, s2Src, tailPlan, /*a2IsNz=*/true);
                                    st.tailCpuMs += std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();
                                    tailDispCur = nextE0;
                                }

                                for (size_t wi = 0u; dbOk && (wi + 1u < nW); ++wi) {
                                    if (!waitDbOut(wi, npuDone)) {
                                        abortDbIn(wi + 2u);
                                        dbOk = false;
                                        break;
                                    }
                                    if (overlapW1 && waveIdx == 0u && bCnt[wi + 1u] > 0u) {
                                        cb.submitReloadW24Async(cb.ctx, layer, bJobs + bOff[wi + 1u], bCnt[wi + 1u]);
                                        asyncReloadPending = true;
                                    }
                                    const auto &doneCut = wave.windows[wi];
                                    const u32 dPar = doneCut.ordinal & 1u;
                                    {
                                        auto tf0 = Clock::now();
                                        csr::foldWindowToHost(
                                            cpu12, workArena, dPar, doneCut.real,
                                            hostFoldTbl[doneCut.ordinal % 3u].data(), valid,
                                            hostBlockBuf.data(), /*initFromSharedDma=*/firstFold, /*zeroInitHost=*/false, doneCut.padded);
                                        firstFold = false;
                                        st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                                    }
                                    if (wi + 2u < nW) {
                                        const auto &nx = wave.windows[wi + 2u];
                                        packWindow(nx, hostFoldTbl[nx.ordinal % 3u].data());
                                        if (isW1Gated) {
                                            const double wmMs = cb.waitReloadW24Mask(cb.ctx, w1NeedMask[wi + 2u]);
                                            if (wmMs < 0.0) {
                                                abortDbIn(wi + 2u);
                                                dbOk = false;
                                                break;
                                            }
                                            st.w24ReloadOverlapWaitMs += wmMs;
                                        }
                                        ringDbIn(wi + 2u);
                                    }
                                    if (hasCpuTail && tailDispCur < tailPlan.nOrd && (wi > 0u || nW <= 2u)) {
                                        const u32 remW = (totalWinsLeft > wi + 1u) ? (totalWinsLeft - u32(wi + 1u)) : 1u;
                                        const u32 nextE = moe_cpu::nextTailSliceEnd(tailPlan, tailDispCur, remW, /*firstWinNoFold=*/false);
                                        auto tt0 = Clock::now();
                                        moe_cpu::computeTailRangeCpu(
                                            cpu12, fullCsr, tailDispCur, nextE, cb.w3Trunk,
                                            tailBank, a2Src, s2Src, tailPlan, /*a2IsNz=*/true);
                                        st.tailCpuMs += std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();
                                        tailDispCur = nextE;
                                    }
                                }
                                npuThread.wait();
                                require(dbOk);
                                if (overlapW1 && waveIdx == 0u && bCnt[nW0Overlap] > 0u) {
                                    cb.submitReloadW24Async(cb.ctx, layer, bJobs + bOff[nW0Overlap], bCnt[nW0Overlap]);
                                    asyncReloadPending = true;
                                }
                                totalWinsLeft = (totalWinsLeft >= nW) ? (totalWinsLeft - u32(nW)) : 0u;
                                st.ffnRoutedWallMs += wWall;
                                st.ffnRoutedKernelMs += wKern;
                                st.routedWindows += u32(nW);
                            } else {
                            for (size_t wi = 0; wi < nW; ++wi) {
                                if (isW1Gated && wi > 0u) {
                                    const double wmMs = cb.waitReloadW24Mask(cb.ctx, w1NeedMask[wi]);
                                    require(wmMs >= 0.0, Error::Visibility);
                                    st.w24ReloadMs += wmMs;
                                }
                                const auto &cut = wave.windows[wi];
                                const u32 par = cut.ordinal & 1u;
                                M6Command rCmd{13, gen, ++nonce, layer, 0, cut.real, cut.padded, C, rOpt0, par, u32(cut.fragments.size()), {}};
                                double wWall = 0, wKern = 0;
                                const bool hasTailLeft = (hasCpuTail && tailDispCur < tailPlan.nOrd);
                                if (wi > 0 || wi + 1 < nW || hasTailLeft) {
                                    npuThread.launch([&, rCmd]() {
                                        wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern);
                                    });
                                    if (wi > 0) {
                                        const auto &prevCut = wave.windows[wi - 1];
                                        const u32 pPar = prevCut.ordinal & 1u;
                                        auto tf0 = Clock::now();
                                        csr::foldWindowToHost(
                                            cpu12, workArena, pPar, prevCut.real,
                                            hostFoldTbl[prevCut.ordinal % 3u].data(), valid,
                                            hostBlockBuf.data(), /*initFromSharedDma=*/firstFold, /*zeroInitHost=*/false, prevCut.padded);
                                        firstFold = false;
                                        st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                                    }
                                    if (wi + 1 < nW) {
                                        const auto &nextCut = wave.windows[wi + 1];
                                        packWindow(nextCut, hostFoldTbl[nextCut.ordinal % 3u].data());
                                    }
                                    if (hasTailLeft) {
                                        const u32 remW = totalWinsLeft > 0u ? totalWinsLeft : 1u;
                                        const u32 nextE = moe_cpu::nextTailSliceEnd(tailPlan, tailDispCur, remW, wi == 0u);
                                        auto tt0 = Clock::now();
                                        moe_cpu::computeTailRangeCpu(
                                            cpu12, fullCsr, tailDispCur, nextE, cb.w3Trunk,
                                            tailBank, a2Src, s2Src, tailPlan, /*a2IsNz=*/true);
                                        st.tailCpuMs += std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();
                                        tailDispCur = nextE;
                                    }
                                    npuThread.wait();
                                } else {
                                    wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern);
                                }
                                if (overlapW1 && waveIdx == 0u && bCnt[wi + 1u] > 0u) {
                                    cb.submitReloadW24Async(cb.ctx, layer, bJobs + bOff[wi + 1u], bCnt[wi + 1u]);
                                    asyncReloadPending = true;
                                }
                                if (totalWinsLeft > 0u) --totalWinsLeft;
                                st.ffnRoutedWallMs += wWall;
                                st.ffnRoutedKernelMs += wKern;
                                ++st.routedWindows;
                            }
                            }
                            if (isW1Gated) {
                                st.w24ReloadMs += cb.waitReloadW24Async(cb.ctx);
                                asyncReloadPending = false;
                                st.w24WaveLoads += u32(wave.loads.size());
                                liveSlots[layer] = wave.after;
                            }
                            {
                                const auto &lastCut = wave.windows[nW - 1];
                                const u32 lPar = lastCut.ordinal & 1u;
                                if (useFusedPostCM && waveIdx == lastNonEmptyWave) {
                                    hasPendingLastCut = true;
                                    pendingLastPar = lPar;
                                    pendingLastReal = lastCut.real;
                                    pendingLastPadded = lastCut.padded;
                                    pendingLastFoldTbl = hostFoldTbl[lastCut.ordinal % 3u].data();
                                } else {
                                    auto tf0 = Clock::now();
                                    csr::foldWindowToHost(
                                        cpu12, workArena, lPar, lastCut.real,
                                        hostFoldTbl[lastCut.ordinal % 3u].data(), valid,
                                        hostBlockBuf.data(), /*initFromSharedDma=*/firstFold, /*zeroInitHost=*/false, lastCut.padded);
                                    firstFold = false;
                                    st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                                }
                            }
                        }
                        if (hasCpuTail && tailDispCur < tailPlan.nOrd) {
                            auto tt0 = Clock::now();
                            moe_cpu::computeTailRangeCpu(
                                cpu12, fullCsr, tailDispCur, tailPlan.nOrd, cb.w3Trunk,
                                tailBank, a2Src, s2Src, tailPlan, /*a2IsNz=*/true);
                            st.tailCpuMs += std::chrono::duration<double, std::milli>(Clock::now() - tt0).count();
                            tailDispCur = tailPlan.nOrd;
                        }
                        if (hasCpuTail && tailPlan.totalAssigns) {
                            st.tailExpertsCpu += tailPlan.nOrd;
                            st.tailAssignsCpu += tailPlan.totalAssigns;
                        }
                        if (useFusedPostCM) {
                            const bool hasTailHits = (hasCpuTail && tailPlan.totalAssigns > 0u);
                            FusedPostArgs fArgs{};
                            fArgs.hostBlock = firstFold ? nullptr : hostBlockBuf.data();
                            fArgs.initFromSharedDma = firstFold;
                            fArgs.routedArena = hasPendingLastCut ? workArena : nullptr;
                            fArgs.lastPar = pendingLastPar;
                            fArgs.lastCutReal = pendingLastReal;
                            fArgs.lastCutPadded = pendingLastPadded;
                            fArgs.lastFoldTbl = hasPendingLastCut ? pendingLastFoldTbl : nullptr;
                            fArgs.lastOutHostOverride = nullptr;
                            fArgs.bulkInvLastOut = hasPendingLastCut;
                            fArgs.tailOut = hasTailHits ? tailPlan.tailOut.data() : nullptr;
                            fArgs.tailHits = hasTailHits ? tailPlan.hits.data() : nullptr;
                            fArgs.tailHitCnt = hasTailHits ? tailPlan.hitCnt.data() : nullptr;
                            fArgs.tokBase = 0u;
                            st.postGpuMs += cb.finishPostFusedSlot(cb.ctx, 0u, layer, valid, fArgs);
                        } else {
                            if (firstFold) {
                                const size_t blkBytes = size_t(valid) * 8192ULL;
#if defined(__OHOS__) && defined(__aarch64__)
                                const size_t blkChunk = ((blkBytes / 4ULL) + 63ULL) & ~size_t(63);
                                cpu12.parallelForTop(4u, 1u, 4u, [&](u32 tLo, u32 tHi) {
                                    for (u32 t = tLo; t < tHi; ++t) {
                                        const size_t lo = size_t(t) * blkChunk;
                                        if (lo < blkBytes) csr::civacNoBar(workArena, 248ULL * MiB + lo, std::min(blkChunk, blkBytes - lo));
                                    }
                                    csr::civacBarrier();
                                });
#else
                                cb.syncWork(cb.ctx, 248ULL * MiB, blkBytes, true);
#endif
                                std::memcpy(hostBlockBuf.data(), sharedBlock, blkBytes);
                                firstFold = false;
                            }
                            if (hasCpuTail && tailPlan.totalAssigns) {
                                auto tf0 = Clock::now();
                                moe_cpu::foldTailPlanToHost(cpu12, tailPlan, valid, hostBlockBuf.data());
                                st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                            }
                            require(!firstFold);
                            st.postGpuMs += cb.finishPostFromHost(cb.ctx, layer, valid, hostBlockBuf.data());
                        }
                    } else {
                        const u32 rOpt0 = cb.w3Trunk ? 3u : 1u;
                        csr::Fold fold;
                        for (const auto &wave : waves) {
                            if (!wave.loads.empty()) {
                                st.w24ReloadMs += cb.reloadW24(cb.ctx, layer, wave.loads.data(), u32(wave.loads.size()));
                                st.w24WaveLoads += u32(wave.loads.size());
                            }
                            liveSlots[layer] = wave.after;
                            const size_t nW = wave.windows.size();
                            if (!nW) continue;

                            packWindow(wave.windows[0]);
                            for (size_t wi = 0; wi < nW; ++wi) {
                                const auto &cut = wave.windows[wi];
                                const u32 par = cut.ordinal & 1u;
                                M6Command rCmd{13, gen, ++nonce, layer, 0, cut.real, cut.padded, C, rOpt0, par, u32(cut.fragments.size()), {}};
                                double wWall = 0, wKern = 0;
                                if (wi > 0 || wi + 1 < nW) {
                                    npuThread.launch([&, rCmd]() {
                                        wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern);
                                    });
                                    if (wi + 1 < nW) {
                                        packWindow(wave.windows[wi + 1]);
                                    }
                                    if (wi > 0) {
                                        const auto &prevCut = wave.windows[wi - 1];
                                        const u32 pPar = prevCut.ordinal & 1u;
                                        const size_t pRecOff = 344ULL * MiB + (5776ULL + 64ULL * pPar) * KiB;
                                        const size_t pOutOff = 248ULL * MiB + (48ULL + 16ULL * pPar) * MiB;
                                        auto tf0 = Clock::now();
                                        cb.syncWork(cb.ctx, pOutOff, size_t(prevCut.padded) * 4096, true);
                                        auto *pRecPtr = reinterpret_cast<const phase::Window*>(workArena + pRecOff);
                                        fold.add(cpu12, csrMat, prevCut, pRecPtr, reinterpret_cast<const uint16_t*>(workArena + pOutOff), sharedBlock);
                                        st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                                    }
                                    npuThread.wait();
                                } else {
                                    wWall = cb.invokeFfnMoe(cb.ctx, rCmd, wKern);
                                }
                                st.ffnRoutedWallMs += wWall;
                                st.ffnRoutedKernelMs += wKern;
                                ++st.routedWindows;
                            }
                            {
                                const auto &lastCut = wave.windows[nW - 1];
                                const u32 lPar = lastCut.ordinal & 1u;
                                const size_t lRecOff = 344ULL * MiB + (5776ULL + 64ULL * lPar) * KiB;
                                const size_t lOutOff = 248ULL * MiB + (48ULL + 16ULL * lPar) * MiB;
                                auto tf0 = Clock::now();
                                cb.syncWork(cb.ctx, lOutOff, size_t(lastCut.padded) * 4096, true);
                                auto *lRecPtr = reinterpret_cast<const phase::Window*>(workArena + lRecOff);
                                fold.add(cpu12, csrMat, lastCut, lRecPtr, reinterpret_cast<const uint16_t*>(workArena + lOutOff), sharedBlock);
                                st.csrFoldMs += std::chrono::duration<double, std::milli>(Clock::now() - tf0).count();
                            }
                        }
                        require(fold.complete(csrMat));
                        cb.syncWork(cb.ctx, 248ULL * MiB, size_t(valid) * 2048 * 4, false);
                        st.postGpuMs += cb.finishPostCl ? cb.finishPostCl(cb.ctx, layer, valid)
                                                        : cb.invokePostCl(cb.ctx, layer, valid);
                    }
                }
            }

            // Publish terminal token's 4-stream H [8192] FP32 into pd_state_gm + 100 MiB for OMC 6
            if (full && origin + valid == nPf) {
                cb.syncWork(cb.ctx, size_t(valid - 1) * 32768, 32768, true);
                std::memcpy(pdState + 104857600ULL, workArena + size_t(valid - 1) * 32768, 32768);
                cb.syncState(cb.ctx, 104857600ULL, 32768, false);
            }
        }

        // 4. OMC 5: pf70_df2_ctx (last min(nPf, 2048) tokens -> circular 2048-slot DFlash2 KV ring)
        if (nPf > 0) {
            const u32 wStart = nPf > 2048 ? (nPf - 2048) : 0;
            const u32 effEnd = (cb.kv4Store != nullptr && nPf > v70kv4::Kv4ContextStore256K::kDecodeWindowMax)
                               ? v70kv4::Kv4ContextStore256K::kDecodeWindowMax : nPf;
            for (u32 pos = wStart; pos < nPf; pos += df2Cap) {
                const u32 subValid = std::min(df2Cap, nPf - pos);
                const u32 subPad   = (subValid + 127) & ~127u;
                const u32 capArg   = std::max(df2Cap, subPad);
                const u32 df2Pos   = effEnd - (nPf - pos);
                M6Command dCmd{13, gen, ++nonce, 5, df2Pos, subValid, subPad, capArg, 0, pos - wStart, 0, {}};
                double kms = 0;
                st.df2CtxWallMs += cb.invokeDf2Ctx(cb.ctx, dCmd, kms);
                st.df2CtxKernelMs += kms;
            }
        }
    }
