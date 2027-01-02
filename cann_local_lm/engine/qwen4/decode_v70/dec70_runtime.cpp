#include "dec70_runtime.h"
#if defined(__OHOS__) && defined(__aarch64__)
#include <CryptoArchitectureKit/crypto_digest.h>
#include <sched.h>
#endif

namespace dec70::ohos {
bool validShape(u32 C, u32 layers, u32 ctx, u32 budget, bool w3Offload)
{
    const bool okC = w3Offload ? ((C >= 128 && C <= 224) || C == 256) : ((C >= 192 && C <= 224) || C == 256);
    const u32 maxPos = w3Offload ? 262136u : 18424u;
    return okC && layers == 40 && ctx <= maxPos && budget <= maxPos - ctx;
}
#if defined(__OHOS__) && defined(__aarch64__)
namespace {
class Sha256 {
    OH_CryptoDigest* ctx = nullptr;

public:
    Sha256() { require(!OH_CryptoDigest_Create("SHA256", &ctx) && ctx); }
    ~Sha256() { OH_DigestCrypto_Destroy(ctx); }
    void update(const void* p, u64 n)
    {
        if (!n)
            return;
        Crypto_DataBlob data{static_cast<uint8_t*>(const_cast<void*>(p)), n};
        require(p && !OH_CryptoDigest_Update(ctx, &data));
    }
    Digest finish()
    {
        Crypto_DataBlob out{};
        Digest d{};
        const bool ok = !OH_CryptoDigest_Final(ctx, &out) && out.data && out.len == sizeof(d);
        if (ok)
            memcpy(&d, out.data, sizeof(d));
        OH_Crypto_FreeDataBlob(&out);
        require(ok);
        return d;
    }
};
} // namespace
Digest DecodeRuntime::hash(const void* p, u64 n)
{
    Sha256 h;
    h.update(p, n);
    return h.finish();
}
Digest DecodeRuntime::recordDigest(const PdPersistentStateDescriptor& d, const W24PlannerSnapshot* planner)
{
    Sha256 h;
    h.update(&d, sizeof(d));
    if (planner)
        h.update(planner, sizeof(*planner));
    return h.finish();
}
Digest DecodeRuntime::policyDigest() const { return plan ? hash(plan.get(), sizeof(*plan)) : r.owner.policy; }
Digest DecodeRuntime::stateDigest(u32 pos, u32 bankId) const
{
    require(pos <= maxCtx && bankId <= 1 && queued.load() == 0);
    Sha256 h;
    auto addRange = [&](void* p, u64 n) {
        if (n) {
            require(acquire(p, n), Error::Visibility);
            h.update(p, n);
        }
    };
    h.update(&pos, sizeof(pos));
    h.update(&bankId, sizeof(bankId));
    const auto policy = policyDigest();
    h.update(&policy, sizeof(policy));
    auto* st = r.state.data<u32>();
    for (u32 g = 0; g < 30; ++g) {
        addRange(st + g * gdnStride.n, 24576 * 4);
        addRange(st + (bankId ? SCR_B_GDN_SNAP.n + g * 262144 : g * gdnStride.n + 24576), MiB);
    }
    addRange(st + ple.n, 81920 * 4);
    for (u32 i = 0; i < 10; ++i) {
        for (u32 v = 0; v < 2; ++v)
            addRange(st + qsa.n + (2 * i + v) * maxCtx * 256, pos * 1024);
        addRange(st + kraw.n + i * 2048, 2048 * 4);
        addRange(st + kblk.n + i * 4608 * 64, (pos / 4) * 256);
    }
    addRange(r.kv.data(), 10 * MiB);
    return h.finish();
}
DecodeRuntime::DecodeRuntime(Resident& resources, Tokens& out, bool holds) : r(resources), tokens(out), hold(holds)
{
    const bool off = r.owner.board == Board::W24;
    const u64 expStride = expertStride();
    require(tokens.data && tokens.capacity && !tokens.count && tokens.anchor == UINT32_MAX &&
            capacityFor(r.owner.board, r.owner.C, r.w3Experts) && off == bool(r.slab) && (!hold || off) &&
            (!r.slab || r.slab->expertStride() == expStride));
    for (u32 l = 0; l <= 40; ++l)
        require(r.banks[l] && bankSize(l) == (r.w3Experts ? bankBytesW3For(r.owner.board, r.owner.C, l, r.aw4Attn) :
                                                            bankBytes(r.owner.board, r.owner.C, l)));
    const u64 wLen = r.weights.length();
    const bool okWeights = (wLen == 180224000ULL) || (wLen == align(payload(Package::T57), 4096)) || (wLen == draftCap);
    require(r.state.length() == pdBytes.n && r.kv.length() == draftStateBytes.n && okWeights &&
            r.aux.length() == auxCapacity && r.cmd.length() == sizeof(TargetCommand) && r.x.length() == bytes(x_in).n &&
            r.y.length() == bytes(y_out).n && r.dc.length() == bytes(df2::cmd).n && r.dx.length() == bytes(df2::x).n &&
            r.dy.length() == bytes(df2::y).n && r.target.complete() && r.draft.complete() &&
            (!r.target2 || r.target2->complete()));
    r.inputs.clearSessionCache();
    r.inputs.bindUrgentCounter(off ? &urgentActive_ : nullptr);
    lastDraftPmuCyc.store(0, std::memory_order_relaxed);
    lastTargetPmuCyc.store(0, std::memory_order_relaxed);
    lastPleWaitCyc.store(0, std::memory_order_relaxed);
    lastCpuWaitCyc.store(0, std::memory_order_relaxed);
    lastLmPmuCyc.store(0, std::memory_order_relaxed);
    lastMegaAnchorWaitCyc.store(0, std::memory_order_relaxed);
    for (u32 i = 0; i < 24; ++i)
        lastXray24[i].store(0, std::memory_order_relaxed);
    for (u32 i = 0; i < 8; ++i)
        lastDf2Xray[i].store(0, std::memory_order_relaxed);
    lastUniqTotal.store(0, std::memory_order_relaxed);
    lastCpuMoeUs.store(0, std::memory_order_relaxed);
    lastCpuMoeExp.store(0, std::memory_order_relaxed);
    lastKidlvHits.store(0, std::memory_order_relaxed);
    lastKidlvTotal.store(0, std::memory_order_relaxed);
    lastFlRefresh.store(0, std::memory_order_relaxed);
    lastFlLazy.store(0, std::memory_order_relaxed);
    lastFlWs.store(0, std::memory_order_relaxed);
    // CRITICAL: Strictly disable CpuMoePool whenever Ki-DLV offload is active (off || C < 256).
    if (KidlvCpuIsolation::cpuMoeAllowed(off, r.owner.C, r.w3Experts)) {
        cpuMoePool_.reset(new cpumoe::CpuMoePool());
    }
    pleThread_ = ::cann_local_lm::qwen4::LargeStackThread([this] {
#if defined(__OHOS__) && defined(__aarch64__)
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(11, &mask);
        if (sched_setaffinity(0, sizeof(mask), &mask) != 0) {
            CPU_ZERO(&mask);
            for (int c : {0, 1, 2, 3, 4, 6, 7, 8, 9, 11})
                CPU_SET(c, &mask);
            (void)sched_setaffinity(0, sizeof(mask), &mask);
        }
#endif
        for (;;) {
            u32 cnt = 0, ids[8]{}, prevs[8]{}, olders[8]{}, ticket = 0;
            float* dstPle = nullptr;
            u32* bell = nullptr;
            {
                std::unique_lock<std::mutex> lk(pleMtx_);
                pleStartCv_.wait(lk, [&] { return pleStop_ || pleHasJob_; });
                if (pleStop_)
                    return;
                pleHasJob_ = false;
                cnt = pleCnt_;
                memcpy(ids, pleIds_, cnt * 4);
                memcpy(prevs, plePrevs_, cnt * 4);
                memcpy(olders, pleOlders_, cnt * 4);
                dstPle = pleDst_;
                ticket = pleJobTicket_;
                bell = pleBell_;
            }
            bool ok = false;
            try {
                ok = r.inputs.pleOnlyBatch(cnt, ids, prevs, olders, dstPle) && release(dstPle, u64(cnt) * 8192ULL);
            } catch (...) {
                ok = false;
            }
            const u32 word = ok ? ticket : 0xDEADBEEFu;
            __atomic_thread_fence(__ATOMIC_RELEASE);
            memcpy(bell, &word, 4);
            const bool bellOk = release(bell, 64);
            {
                std::lock_guard<std::mutex> lk(pleMtx_);
                if (!ok || !bellOk)
                    pleFailed_ = true;
                pleInFlight_ = false;
            }
            pleDoneCv_.notify_all();
        }
    });
#if defined(__OHOS__) && defined(__aarch64__)
    {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(16, &mask);
        if (sched_setaffinity(0, sizeof(mask), &mask) != 0) {
            CPU_ZERO(&mask);
            for (int c = 12; c <= 17; ++c)
                CPU_SET(c, &mask);
            (void)sched_setaffinity(0, sizeof(mask), &mask);
        }
    }
#endif
    if (off) {
        plan.reset(new W24PlannerSnapshot{});
        poolAlive = true;
        for (u32 w = 0; w < kLookaheadWorkers; ++w) {
            workers[w] = ::cann_local_lm::qwen4::LargeStackThread([this, w] {
#if defined(__OHOS__) && defined(__aarch64__)
                // Pin Ki-DLV IO workers strictly to {0..3, 10, 12} (zero contention with
                // targetExec {14, 4}, pleThread_ {11}, or FreeLongAsyncPipeline {8}).
                cpu_set_t mask;
                CPU_ZERO(&mask);
                CPU_SET(KidlvCpuIsolation::kLookaheadPrimaryCpus[w % KidlvCpuIsolation::kLookaheadWorkerCount], &mask);
                if (sched_setaffinity(0, sizeof(mask), &mask) != 0) {
                    CPU_ZERO(&mask);
                    for (int c : KidlvCpuIsolation::kLookaheadAllowedCpus)
                        CPU_SET(c, &mask);
                    (void)sched_setaffinity(0, sizeof(mask), &mask);
                }
#endif
                for (;;) {
                    Job job{};
                    ExpertLayer* uLayer = nullptr;
                    LoadJob uReq{};
                    u32 uCnt = 0u;
                    bool isUrgent = false;
                    {
                        std::unique_lock<std::mutex> lk(jobMtx);
                        jobCv.wait(lk, [&] {
                            const u32 uc = urgentCount_.load(std::memory_order_acquire);
                            const bool hasUrg = !cancelled && uc > 0u &&
                                                urgentNext_.load(std::memory_order_relaxed) < uc;
                            const bool hasLa = !cancelled && urgentActive_.load(std::memory_order_relaxed) == 0u &&
                                               nextJob.load(std::memory_order_relaxed) <
                                                   queued.load(std::memory_order_relaxed);
                            return poolShutdown || hasUrg || hasLa;
                        });
                        if (poolShutdown)
                            return;
                        uCnt = urgentCount_.load(std::memory_order_acquire);
                        if (!cancelled && uCnt > 0u) {
                            const u32 uIdx = urgentNext_.fetch_add(1u, std::memory_order_acq_rel);
                            if (uIdx < uCnt) {
                                uLayer = urgentLayer_;
                                uReq = urgentJobs_[uIdx];
                                isUrgent = true;
                                ++activeWorkers;
                            }
                        }
                        if (!isUrgent) {
                            if (cancelled || urgentActive_.load(std::memory_order_relaxed) > 0u)
                                continue;
                            const u64 idx = nextJob.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= queued.load(std::memory_order_relaxed))
                                continue;
                            job = jobs[static_cast<u32>(idx & (kJobRing - 1))];
                            ++activeWorkers;
                        }
                    }
                    if (isUrgent) {
                        try {
                            uLayer->load(uReq, experts(), *this, false);
                        } catch (...) {
                            urgentFailed_.store(1u, std::memory_order_release);
                            cancelLoads();
                        }
                        const u32 done = urgentDone_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
                        {
                            std::lock_guard<std::mutex> lk(jobMtx);
                            if (--activeWorkers == 0 && (cancelled || nextJob.load(std::memory_order_relaxed) >=
                                                                          queued.load(std::memory_order_relaxed))) {
                                quiesceCv.notify_all();
                            }
                            if (done >= uCnt)
                                urgentDoneCv_.notify_all();
                        }
                        continue;
                    }
                    for (u32 sp = 0; sp < 200 && !cancelled && urgentActive_.load(std::memory_order_relaxed) > 0;
                         ++sp) {
                        usleep(100);
                    }
                    try {
                        job.layer->load(job.request, experts(), *this, true);
                    } catch (...) {
                        cancelLoads();
                    }
                    {
                        std::lock_guard<std::mutex> lk(jobMtx);
                        if (--activeWorkers == 0 && (cancelled || nextJob.load(std::memory_order_relaxed) >=
                                                                      queued.load(std::memory_order_relaxed))) {
                            quiesceCv.notify_all();
                        }
                    }
                }
            });
        }
    }
    arm();
}
DecodeRuntime::~DecodeRuntime()
{
    quiesce();
    if (pagedFreeLongPipe_) {
        lastFlRefresh.store(pagedFreeLongPipe_->refreshCount(), std::memory_order_relaxed);
        lastFlLazy.store(pagedFreeLongPipe_->lazySkipCount(), std::memory_order_relaxed);
        if (pagedFreeLongPipe_->lastWHist() > 0u) {
            lastFlWs.store(pagedFreeLongPipe_->lastWHist(), std::memory_order_relaxed);
        }
        pagedFreeLongPipe_->shutdown();
        pagedFreeLongPipe_.reset();
    }
    if (freeLongPipe_) {
        lastFlRefresh.store(freeLongPipe_->refreshCount(), std::memory_order_relaxed);
        lastFlLazy.store(freeLongPipe_->lazySkipCount(), std::memory_order_relaxed);
        if (freeLongPipe_->lastWHist() > 0u) {
            lastFlWs.store(freeLongPipe_->lastWHist(), std::memory_order_relaxed);
        }
        freeLongPipe_->shutdown();
        freeLongPipe_.reset();
    }
    if (ngramMatcher_) {
        lastNgramHits.store(ngramMatcher_->hitSteps(), std::memory_order_relaxed);
        lastNgramSteps.store(ngramMatcher_->totalSteps(), std::memory_order_relaxed);
        lastNgramAcc.store(ngramMatcher_->hitAccepted(), std::memory_order_relaxed);
        lastNgramProp.store(ngramMatcher_->hitProposed(), std::memory_order_relaxed);
        ngramMatcher_.reset();
    }
    if (pleThread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(pleMtx_);
            pleStop_ = true;
        }
        pleStartCv_.notify_all();
        pleThread_.join();
    }
    if (poolAlive) {
        {
            std::lock_guard<std::mutex> lk(jobMtx);
            poolShutdown = true;
        }
        jobCv.notify_all();
        for (auto& th : workers)
            if (th.joinable())
                th.join();
    }
    r.inputs.bindUrgentCounter(nullptr);
}
Buffers DecodeRuntime::buffers() const
{
    return {r.state.data<u32>(), r.kv.data(),          r.cmd.data<TargetCommand>(), r.x.data<float>(),
            r.y.data<float>(),   r.dc.data<int32_t>(), r.dx.data<float>(),          r.dy.data<float>()};
}
bool DecodeRuntime::readAndVerifyExpert(DirectSlab& src, u32 layer, u32 expert, void* page, bool lookahead)
{
    const u64 expBytes = expertStride();
    if (!lookahead)
        urgentActive_.fetch_add(1, std::memory_order_relaxed);
    const bool readOk = src.read(layer, expert, page, lookahead, &urgentActive_);
    if (!lookahead)
        urgentActive_.fetch_sub(1, std::memory_order_relaxed);
    if (!readOk || !acquireStaging(page, expBytes))
        return false;
    if (src.checkVerifiedCanary(layer, expert, page))
        return true;
    if (!src.hasDigestTable()) {
        // Local per-layer W3 bank without a sidecar digest manifest:
        // record 3-point 64-bit canary (head/mid/tail) directly without burning ~1 ms CPU SHA-256.
        src.recordVerified(layer, expert, page, nullptr);
        return true;
    }
    const Digest computed = hash(page, expBytes);
    if (!matches(computed, src.expected(layer, expert)))
        return false;
    src.recordVerified(layer, expert, page, &computed);
    return true;
}
bool DecodeRuntime::loadUrgentBatch(ExpertLayer& layer, const LoadJob* reqs, u32 n)
{
    if (!n)
        return true;
    if (n == 1u || !poolAlive) {
        for (u32 i = 0u; i < n; ++i)
            layer.load(reqs[i], experts(), *this, false);
        return inTime();
    }
    urgentActive_.fetch_add(1u, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lk(jobMtx);
        urgentLayer_ = &layer;
        urgentJobs_ = reqs;
        urgentFailed_.store(0u, std::memory_order_relaxed);
        urgentDone_.store(0u, std::memory_order_relaxed);
        urgentNext_.store(1u, std::memory_order_relaxed);
        urgentCount_.store(n, std::memory_order_release);
    }
    jobCv.notify_all();

    auto runOne = [&](u32 idx) {
        try {
            layer.load(reqs[idx], experts(), *this, false);
        } catch (...) {
            urgentFailed_.store(1u, std::memory_order_release);
            cancelLoads();
        }
        const u32 done = urgentDone_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        if (done >= n) {
            std::lock_guard<std::mutex> lk(jobMtx);
            urgentDoneCv_.notify_all();
        }
    };
    runOne(0u);
    for (;;) {
        const u32 idx = urgentNext_.fetch_add(1u, std::memory_order_acq_rel);
        if (idx >= n)
            break;
        runOne(idx);
    }
    {
        std::unique_lock<std::mutex> lk(jobMtx);
        urgentDoneCv_.wait(lk, [&] { return urgentDone_.load(std::memory_order_acquire) >= n; });
        urgentCount_.store(0u, std::memory_order_release);
        urgentLayer_ = nullptr;
        urgentJobs_ = nullptr;
    }
    urgentActive_.fetch_sub(1u, std::memory_order_release);
    if (nextJob.load(std::memory_order_relaxed) < queued.load(std::memory_order_relaxed)) {
        jobCv.notify_all();
    }
    return urgentFailed_.load(std::memory_order_acquire) == 0u && inTime();
}
bool DecodeRuntime::draft(Buffers b)
{
    require(!cancelled && b.ring == r.kv.data() && b.draftCmd == r.dc.data<int32_t>());
    NN_Tensor* in[] = {r.weights.get(), r.aux.get(), r.kv.get(), r.dc.get(), r.dx.get(), r.banks[40]->get()};
    const u32 opMode = static_cast<u32>(b.draftCmd[0]);
    const u32 draftB = static_cast<u32>(b.draftCmd[1]);
    const u32 decCommitted = static_cast<u32>(b.draftCmd[2]);
    const u32 newCtx = static_cast<u32>(b.draftCmd[4]);
    const u32 dFlags = static_cast<u32>(b.draftCmd[6]);
    const bool useNonMegaFl = !megaFused() && !hold && freeLongActive_ && pagedFreeLongPipe_ != nullptr &&
                              ((dFlags & 12u) == 8u) &&
                              pagedFreeLongPipe_->promptLen() > pagedFreeLongPipe_->config().budget &&
                              pagedFreeLongPipe_->logicalPoolSize() >=
                                  pagedFreeLongPipe_->decodePosToFullPos(decCommitted);
    u32 flWHist = 0u;
    if (useNonMegaFl) {
        const u32 effDraftB = (opMode == 1u) ? 0u : draftB;
        require(pagedFreeLongPipe_->prepareNonMegaDraftStep(decCommitted, newCtx, effDraftB, b.ring, flWHist),
                Error::Visibility);
        nonMegaFlPrimed_ = true;
        lastFlRefresh.store(pagedFreeLongPipe_->refreshCount(), std::memory_order_relaxed);
        lastFlLazy.store(pagedFreeLongPipe_->lazySkipCount(), std::memory_order_relaxed);
        if (flWHist > 0u)
            lastFlWs.store(flWHist, std::memory_order_relaxed);
        b.draftCmd[2] = static_cast<int32_t>(flWHist);
        if (opMode != 0u)
            b.draftCmd[5] = static_cast<int32_t>(flWHist);
        if (opMode != 1u)
            b.draftCmd[3] = static_cast<int32_t>(flWHist + newCtx);
        else
            b.draftCmd[3] = static_cast<int32_t>(flWHist);
        require(release(b.draftCmd, 128), Error::Visibility);
    }
    const u32 ticket = static_cast<u32>(b.draftCmd[8]);
    const bool useTicket = ((dFlags & 176u) == 176u) && ((ticket >> 24) == 0x5au);
    auto stageRow0 = [this]() {
        if (r.target.pending())
            require(r.target.waitIdle(), Error::Visibility);
        require(waitAsyncPle(), Error::Visibility);
        if (!hasStagedAnchor_)
            return;
        hasStagedAnchor_ = false;
        float *dstH = stagedDstH_, *dstPle = stagedDstPle_;
        stagedDstH_ = stagedDstPle_ = nullptr;
        require(r.inputs.embedBatch(1u, &stagedId_, &stagedPrev_, &stagedOlder_, dstH, dstPle, true));
        const bool okH = release(dstH, 32768);
        const bool okE = release(dstPle, 8192);
        require(okH && okE, Error::Visibility);
    };
    bool ok = false;
    if (useTicket || hasStagedAnchor_ || r.target.pending()) {
        ok = r.draft.startTagged(in, r.dy.get(), useTicket ? (b.draftY + 18736) : nullptr, useTicket ? ticket : 0u,
                                 estDraftUs_, 1100, stageRow0);
    } else {
        const auto c = r.draft.run(in, r.dy.get());
        ok = (c.code == 0 && r.draft.complete());
    }
    if (ok && useNonMegaFl && newCtx > 0u) {
        const u32 slot0 = flWHist & 2047u;
        const u32 first = std::min(newCtx, 2048u - slot0);
        for (u32 plane = 0u; plane < 10u; ++plane) {
            require(acquire(b.ring + df2::ringOffset(plane, slot0), align(u64(first) * 512ULL, 64ULL)),
                    Error::Visibility);
            if (newCtx > first) {
                require(acquire(b.ring + df2::ringOffset(plane, 0u), align(u64(newCtx - first) * 512ULL, 64ULL)),
                        Error::Visibility);
            }
        }
        pagedFreeLongPipe_->submitIngest(b.ring, flWHist, decCommitted, newCtx);
    }
    return ok;
}
bool DecodeRuntime::runCpuMoeCoExecLoop(Buffers b, const Executor& exec, u32 cpuStepTag,
                                        const std::function<void()>& onLayer23)
{
    struct Guard {
        cpumoe::CpuMoePool* p;
        ~Guard() { p->endStep(); }
    } guard{cpuMoePool_.get()};
    auto* mbTx = b.state + SCR_B_MB_TX.n;
    auto* mbRx = b.state + SCR_B_MB_RX.n;
    auto* meta = b.state + SCR_B_MOE_META.n;
    auto* xPtr = reinterpret_cast<const float*>(b.state + batch[B_X].start.n / 4u);
    auto* outCpu = reinterpret_cast<float*>(b.state + SCR_B_MOE_CPU.n);
    auto flushCb = [](void* p, uint64_t n) -> bool { return Arm64Civac{}(p, n); };

    const auto stepDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
    u32 lastDoneWord = 0u, lastNCpu = 0u, lastTokMask = 0u;
    long long lastUs = 0;
    for (u32 layer = 0u; layer < 40u; ++layer) {
        const u32 wantPrefix = ((cpuStepTag & 0xFFFu) << 20u) | ((layer & 0x3Fu) << 14u);
        u32 nCpu = 0u, curS = 0u;
        bool got = false;
        bool retried = false;
        const auto waitStart = std::chrono::steady_clock::now();
        for (u32 sp = 0u; !cancelled && !exec.slotDone(); ++sp) {
            if (!acquire(mbTx, 64))
                break;
            const u32 w = mbTx[0];
            if ((w & 0xFFFFC01Fu) == (wantPrefix | 0x15u)) {
                nCpu = (w >> 9u) & 0x1Fu;
                curS = (w >> 5u) & 0xFu;
                got = true;
                break;
            }
            if (!retried && lastDoneWord && (sp & 0x3FFFu) == 0x3FFFu &&
                std::chrono::steady_clock::now() - waitStart > std::chrono::milliseconds(20)) {
                retried = true;
                u32 curRx = 0u;
                (void)acquire(mbRx, 64);
                memcpy(&curRx, mbRx, 4);
                (void)OH_LOG_Print(LOG_APP, LOG_INFO, 0, "DEC70",
                                   "CPUMOE_RETRY waitL=%{public}u lastDone=0x%{public}x curRx=0x%{public}x "
                                   "curTx=0x%{public}x lastNCpu=%{public}u lastMask=0x%{public}x lastUs=%{public}lld",
                                   layer, lastDoneWord, curRx, w, lastNCpu, lastTokMask, lastUs);
                memcpy(mbRx, &lastDoneWord, 4);
                (void)release(mbRx, 64);
            }
            asm volatile("yield" ::: "memory");
            if ((sp & 0xFFFFu) == 0xFFFFu && std::chrono::steady_clock::now() > stepDeadline)
                break;
        }
        if (!got) {
            u32 curRx = 0u;
            (void)acquire(mbRx, 64);
            memcpy(&curRx, mbRx, 4);
            (void)OH_LOG_Print(LOG_APP, LOG_ERROR, 0, "DEC70",
                               "CPUMOE_MISS layer=%{public}u want=0x%{public}x gotTx=0x%{public}x curRx=0x%{public}x "
                               "lastDone=0x%{public}x done=%{public}d",
                               layer, wantPrefix | 0x15u, mbTx[0], curRx, lastDoneWord, int(exec.slotDone()));
            const u32 failWord = 0xDEADBEEFu;
            memcpy(mbRx, &failWord, 4);
            (void)release(mbRx, 64);
            return false;
        }
        if (layer == 23u && onLayer23)
            onLayer23();
        if (nCpu == 0u) {
            lastDoneWord = 0u;
            lastNCpu = 0u;
            lastTokMask = 0u;
            lastUs = 0;
            continue;
        }
        if (nCpu > cpumoe::kMaxCpuExp || curS < 2u || curS > 8u || !acquire(meta, 384) ||
            !acquire(const_cast<float*>(xPtr), u64(curS) * 8192ULL)) {
            const u32 failWord = 0xDEADBEEFu;
            memcpy(mbRx, &failWord, 4);
            (void)release(mbRx, 64);
            return false;
        }
        u32 eids[cpumoe::kMaxCpuExp]{}, toks[cpumoe::kMaxCpuExp]{}, uToks[8]{};
        float weights[cpumoe::kMaxCpuExp]{};
        u32 tokMask = 0u, nUTok = 0u;
        for (u32 j = 0u; j < nCpu; ++j) {
            eids[j] = meta[12u + j];
            toks[j] = meta[40u + j];
            memcpy(&weights[j], &meta[68u + j], 4);
            if (toks[j] < curS && !(tokMask & (1u << toks[j]))) {
                tokMask |= (1u << toks[j]);
                uToks[nUTok++] = toks[j];
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        cpuMoePool_->dispatchLayer(r.banks[layer]->data(), xPtr, outCpu, curS, nUTok, uToks, nCpu, eids, toks, weights,
                                   flushCb);
        lastUs = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
        lastCpuMoeUs.fetch_add(static_cast<u64>(lastUs > 0 ? lastUs : 0), std::memory_order_relaxed);
        lastCpuMoeExp.fetch_add(static_cast<u64>(nCpu), std::memory_order_relaxed);
        const u32 doneWord = wantPrefix | ((tokMask & 0xFFu) << 6u) | 0x2Au;
        lastDoneWord = doneWord;
        lastNCpu = nCpu;
        lastTokMask = tokMask;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        memcpy(mbRx, &doneWord, 4);
        (void)release(mbRx, 64);
    }
    return true;
}

bool DecodeRuntime::runTarget(Buffers b)
{
    require(!cancelled && b.state == r.state.data<u32>() && b.targetCmd == r.cmd.data<TargetCommand>());
    const bool isArity47 = (r.target.inputCount() == 47);
    NN_Tensor* in44[44];
    NN_Tensor* in47[47];
    for (u32 i = 0; i <= 40; ++i)
        in44[i] = in47[i] = r.banks[i]->get();
    in44[41] = in47[41] = r.state.get();
    in44[42] = in47[42] = r.cmd.get();
    in44[43] = in47[43] = r.x.get();
    in47[44] = r.weights.get();
    in47[45] = r.aux.get();
    in47[46] = r.kv.get();
    const u32 ticket = static_cast<u32>(b.targetCmd->header[29]);
    auto whileRun = std::move(targetWhileRunning_);
    targetWhileRunning_ = {};

    const u32 pct = KidlvCpuIsolation::effectiveCpuMoePct(plan != nullptr, r.owner.C, r.w3Experts,
                                                          cpuMoePct.load(std::memory_order_relaxed));
    const u32 rows = static_cast<u32>(b.targetCmd->header[28]);
    const bool useNonMegaFl = !megaFused() && !hold && freeLongActive_ && pagedFreeLongPipe_ != nullptr && isArity47 &&
                              b.targetCmd->header[31] == 2 && rows >= 2u && nonMegaFlPrimed_;
    u32 nonMegaFlTag = 0u;
    auto* flL23Db = reinterpret_cast<u32*>(b.ring) + df2::FL_L23_DOORBELL.n;
    auto* flL23Sc = reinterpret_cast<float*>(b.ring) + df2::FL_L23_SCORES.n;
    if (useNonMegaFl) {
        megaStepTag_ = (megaStepTag_ + 1u) & 0xFFFFu;
        if (!megaStepTag_)
            megaStepTag_ = 1u;
        nonMegaFlTag = 0x5d000000u | megaStepTag_;
        b.targetCmd->reserved[0] = static_cast<int32_t>(nonMegaFlTag);
        b.targetCmd->reserved[2] = static_cast<int32_t>(df2::kDf2FlagFreeLongTrunc);
        nonMegaFlTagDirty_ = true;
        memset(flL23Db, 0, 64);
        require(release(b.targetCmd->reserved, 128) && release(flL23Db, 64), Error::Visibility);
    } else if (isArity47 && nonMegaFlTagDirty_) {
        b.targetCmd->reserved[0] = 0;
        b.targetCmd->reserved[2] = 0;
        nonMegaFlTagDirty_ = false;
        require(release(b.targetCmd->reserved, 128), Error::Visibility);
    }
    const bool useCpuMoe = !plan && cpuMoePool_ && b.targetCmd->header[31] == 2 && rows >= 2 && pct > 0;
    u32 cpuStepTag = 0;
    if (useCpuMoe) {
        cpuMoeStep_ = (cpuMoeStep_ + 1u) & 0xFFFu;
        if (!cpuMoeStep_)
            cpuMoeStep_ = 1u;
        cpuStepTag = cpuMoeStep_;
        b.targetCmd->header[22] = static_cast<int32_t>(0x5c000000u | (pct << 16u) | cpuStepTag);
        auto* mbTx = b.state + SCR_B_MB_TX.n;
        auto* mbRx = b.state + SCR_B_MB_RX.n;
        memset(mbTx, 0, 64);
        memset(mbRx, 0, 64); // Disjoint from PLE bell at SCR_B_MB_RX + 16 (+64B).
        require(release(b.targetCmd->header, 128) && release(mbTx, 64) && release(mbRx, 64), Error::Visibility);
        cpuMoePool_->beginStep(cpuMoeWorkers.load(std::memory_order_relaxed));
    } else if (b.targetCmd->header[22] != 0) {
        b.targetCmd->header[22] = 0;
        require(release(b.targetCmd->header, 128), Error::Visibility);
    }

    auto coExecWrapper = [this, b, useCpuMoe, cpuStepTag, whileRun = std::move(whileRun)]() {
        if (whileRun)
            whileRun();
        if (useCpuMoe)
            (void)runCpuMoeCoExecLoop(b, r.target, cpuStepTag, {});
    };

    auto finishNonMegaFlL23 = [&](bool ok) -> bool {
        if (ok && useNonMegaFl && acquire(flL23Db, 64) && flL23Db[0] == nonMegaFlTag) {
            const u32 nBlk = std::min(flL23Db[1], 4608u);
            if (nBlk > 0u && acquire(flL23Sc, align(u64(nBlk) * 4ULL, 64ULL))) {
                pagedFreeLongPipe_->recordLiveL23(static_cast<u32>(b.targetCmd->header[1]), flL23Sc, nBlk);
            }
        }
        return ok;
    };

    if (!plan && b.targetCmd->header[31] == 2 && ((ticket >> 24) == 0x5au)) {
        const bool ok = isArity47 ? r.target.startTagged(in47, r.y.get(), b.y + 10496, ticket, estTargetUs_, 3500,
                                                         coExecWrapper) :
                                    r.target.startTagged(in44, r.y.get(), b.y + 10496, ticket, estTargetUs_, 3500,
                                                         coExecWrapper);
        return finishNonMegaFlL23(ok);
    }
    if (useCpuMoe) {
        const bool ok = isArity47 ?
                            r.target.startTagged(in47, r.y.get(), nullptr, 0u, estTargetUs_, 3500, coExecWrapper) :
                            r.target.startTagged(in44, r.y.get(), nullptr, 0u, estTargetUs_, 3500, coExecWrapper);
        return finishNonMegaFlL23(ok);
    }
    if (whileRun)
        whileRun();
    const auto c = isArity47 ? r.target.run(in47, r.y.get()) : r.target.run(in44, r.y.get());
    return finishNonMegaFlL23(c.code == 0 && r.target.complete());
}

bool DecodeRuntime::runMegaDf2Only(Buffers b, u32 newCtx, u32 df2CtxLen, Package pkg, u32 lmOff, u32 need, u32 anchor,
                                   float*& megaYOut)
{
    require(!cancelled && megaFused() && b.state == r.state.data<u32>() && b.targetCmd == r.cmd.data<TargetCommand>());
    require(newCtx <= 8u && need <= 7u && (newCtx || need));
    auto* kvF = reinterpret_cast<float*>(b.ring);
    if (!maskStaged_) {
        const u32 maskTok = 248077u;
        require(r.inputs.embedOnlyBatch(1u, &maskTok, kvF + df2::MEGA_MASK_EMB.n, false));
        require(release(kvF + df2::MEGA_MASK_EMB.n, 8192), Error::Visibility);
        maskStaged_ = true;
    }
    if (need > 0u) {
        require(anchor < vocab);
        require(r.inputs.embedOnlyBatch(1u, &anchor, kvF + df2::MEGA_ANCHOR_EMB.n, false));
        require(release(kvF + df2::MEGA_ANCHOR_EMB.n, 8192), Error::Visibility);
    }
    const u32 slot = megaSlot_ & 1u;
    const u32 prevSlot = slot ^ 1u;
    ++megaSlot_;
    Executor& curEx = (slot && r.target2) ? *r.target2 : r.target;
    Executor& prevEx = (prevSlot && r.target2) ? *r.target2 : r.target;
    require(curEx.waitIdle(), Error::Visibility);

    megaEndTicket_ = (megaEndTicket_ + 1u) & 0x00ffffffu;
    if (!megaEndTicket_)
        megaEndTicket_ = 1u;
    const u32 endTicket = need ? (0x5e000000u | megaEndTicket_) : 0u;

    auto& c = *b.targetCmd;
    u32 effDf2CtxLen = df2CtxLen;
    if (freeLongActive_ && pagedFreeLongPipe_ != nullptr && pkg == Package::T57 && newCtx == 0u &&
        pagedFreeLongPipe_->promptLen() > pagedFreeLongPipe_->config().budget &&
        pagedFreeLongPipe_->logicalPoolSize() >= pagedFreeLongPipe_->promptLen()) {
        effDf2CtxLen = pagedFreeLongPipe_->prepareInitialWorkingSet(pagedFreeLongPipe_->promptLen(), b.ring);
        lastFlRefresh.store(pagedFreeLongPipe_->refreshCount(), std::memory_order_relaxed);
        lastFlLazy.store(pagedFreeLongPipe_->lazySkipCount(), std::memory_order_relaxed);
        if (effDf2CtxLen > 0u)
            lastFlWs.store(effDf2CtxLen, std::memory_order_relaxed);
    } else if (freeLongActive_ && freeLongPipe_ != nullptr && pkg == Package::T57 && newCtx == 0u &&
               df2CtxLen > freeLongPipe_->config().budget && freeLongPipe_->logicalPoolSize() >= df2CtxLen) {
        effDf2CtxLen = freeLongPipe_->prepareInitialWorkingSet(df2CtxLen, b.ring);
        lastFlRefresh.store(freeLongPipe_->refreshCount(), std::memory_order_relaxed);
        lastFlLazy.store(freeLongPipe_->lazySkipCount(), std::memory_order_relaxed);
        if (effDf2CtxLen > 0u)
            lastFlWs.store(effDf2CtxLen, std::memory_order_relaxed);
    }
    c.header[24] = static_cast<int32_t>(newCtx);
    c.header[31] = 5;
    c.reserved[0] = 0;
    c.reserved[1] = static_cast<int32_t>(effDf2CtxLen);
    c.reserved[2] = static_cast<int32_t>(u32(pkg) | (need ? (1u | 16u | 32u | 128u) : 0u));
    c.reserved[3] = static_cast<int32_t>(lmOff);
    c.reserved[4] = 0;
    c.reserved[5] = 0;
    c.reserved[6] = static_cast<int32_t>(endTicket);
    c.reserved[7] = static_cast<int32_t>(need ? (need + 1u) : 0u);

    auto* megaYBase = kvF + (df2::MEGA_YOUT.n - 16384u);
    memset(megaYBase + 18432, 0, 64);
    if (endTicket) {
        memset(megaYBase + 18736, 0, 64);
        require(release(megaYBase + 18736, 64), Error::Visibility);
    }
    require(release(megaYBase + 18432, 64) && release(c.header, 128) && release(c.reserved, 128), Error::Visibility);

    NN_Tensor* in47[47];
    for (u32 i = 0; i <= 40; ++i)
        in47[i] = r.banks[i]->get();
    in47[41] = r.state.get();
    in47[42] = r.cmd.get();
    in47[43] = r.x.get();
    in47[44] = r.weights.get();
    in47[45] = r.aux.get();
    in47[46] = r.kv.get();

    auto joinPrev = [&prevEx]() {
        if (prevEx.pending())
            require(prevEx.waitIdle(), Error::Visibility);
    };
    const bool ok = curEx.startTagged(in47, r.y.get(), endTicket ? (megaYBase + 18736) : nullptr, endTicket,
                                      estDraftUs_, 1100, joinPrev);
    if (!ok)
        return false;
    if (need) {
        require(acquire(megaYBase + 16384, (18752 - 16384) * 4), Error::Visibility);
        u32 obs = 0u;
        memcpy(&obs, megaYBase + 18736, 4);
        require(obs == endTicket, Error::Stale);
    } else {
        require(curEx.waitIdle() && acquire(megaYBase + 18432, 64), Error::Visibility);
    }
    int64_t comp = 0;
    memcpy(&comp, megaYBase + 18432, 8);
    require(comp > 0, Error::Visibility);
    lastDraftPmuCyc.fetch_add(static_cast<u64>(comp), std::memory_order_relaxed);
    int64_t dxr[8]{};
    memcpy(dxr, megaYBase + 18720, sizeof(dxr));
    for (u32 i = 0; i < 8; ++i)
        if (dxr[i] > 0)
            lastDf2Xray[i].fetch_add(static_cast<u64>(dxr[i]), std::memory_order_relaxed);
    megaYOut = megaYBase;
    return true;
}

bool DecodeRuntime::runMegaStep(Buffers b, u32 S, u32 df2CtxLen, Package pkg, u32 lmOff, u32 eosId, u32 remainGen,
                                const u32* window, u32 pLast, u32 /*pOlder*/, u32* needOut, float*& megaYOut)
{
    require(!cancelled && megaFused() && S >= 2u && S <= 8u && b.state == r.state.data<u32>() &&
            b.targetCmd == r.cmd.data<TargetCommand>());
    auto* kvF = reinterpret_cast<float*>(b.ring);
    auto* kvU = reinterpret_cast<u32*>(b.ring);
    if (!maskStaged_) {
        const u32 maskTok = 248077u;
        require(r.inputs.embedOnlyBatch(1u, &maskTok, kvF + df2::MEGA_MASK_EMB.n, false));
        require(release(kvF + df2::MEGA_MASK_EMB.n, 8192), Error::Visibility);
        maskStaged_ = true;
    }

    const u32 slot = megaSlot_ & 1u;
    const u32 prevSlot = slot ^ 1u;
    ++megaSlot_;
    Executor& curEx = (slot && r.target2) ? *r.target2 : r.target;
    Executor& prevEx = (prevSlot && r.target2) ? *r.target2 : r.target;
    require(curEx.waitIdle(), Error::Visibility);

    megaStepTag_ = (megaStepTag_ + 1u) & 0xFFFFu;
    if (!megaStepTag_)
        megaStepTag_ = 1u;
    const u32 stepTag = 0x5d000000u | megaStepTag_;

    megaEndTicket_ = (megaEndTicket_ + 1u) & 0x00ffffffu;
    if (!megaEndTicket_)
        megaEndTicket_ = 1u;
    const u32 endTicket = 0x5e000000u | megaEndTicket_;

    const bool usePagedFl = freeLongActive_ && pagedFreeLongPipe_ != nullptr && pkg == Package::T57 &&
                            pagedFreeLongPipe_->promptLen() > pagedFreeLongPipe_->config().budget &&
                            pagedFreeLongPipe_->logicalPoolSize() >= pagedFreeLongPipe_->decodePosToFullPos(df2CtxLen);
    const bool useLegacyFl = !usePagedFl && freeLongActive_ && freeLongPipe_ != nullptr && pkg == Package::T57 &&
                             df2CtxLen > freeLongPipe_->config().budget &&
                             freeLongPipe_->logicalPoolSize() >= df2CtxLen;
    const bool useFreeLong = usePagedFl || useLegacyFl;
    auto& c = *b.targetCmd;
    c.reserved[0] = static_cast<int32_t>(stepTag);
    c.reserved[1] = static_cast<int32_t>(df2CtxLen);
    c.reserved[2] = static_cast<int32_t>(u32(pkg) | 1u | 16u | 32u | 128u |
                                         (useFreeLong ? df2::kDf2FlagFreeLongTrunc : 0u));
    c.reserved[3] = static_cast<int32_t>(lmOff);
    c.reserved[4] = static_cast<int32_t>(eosId);
    c.reserved[5] = static_cast<int32_t>(remainGen);
    c.reserved[6] = static_cast<int32_t>(endTicket);
    c.reserved[7] = 0;
    for (u32 j = 0; j < 8u; ++j)
        c.reserved[8u + j] = static_cast<int32_t>(j < S ? window[j] : 0u);

    auto* flL23Db = kvU + df2::FL_L23_DOORBELL.n;
    auto* flL23Sc = kvF + df2::FL_L23_SCORES.n;
    if (useFreeLong) {
        memset(flL23Db, 0, 64);
        require(release(flL23Db, 64), Error::Visibility);
    }

    const u32 pct = KidlvCpuIsolation::effectiveCpuMoePct(plan != nullptr, r.owner.C, r.w3Experts,
                                                          cpuMoePct.load(std::memory_order_relaxed));
    const bool useCpuMoe = !plan && cpuMoePool_ && pct > 0;
    u32 cpuStepTag = 0;
    if (useCpuMoe) {
        cpuMoeStep_ = (cpuMoeStep_ + 1u) & 0xFFFu;
        if (!cpuMoeStep_)
            cpuMoeStep_ = 1u;
        cpuStepTag = cpuMoeStep_;
        c.header[22] = static_cast<int32_t>(0x5c000000u | (pct << 16u) | cpuStepTag);
        auto* mbTx = b.state + SCR_B_MB_TX.n;
        auto* mbRx = b.state + SCR_B_MB_RX.n;
        memset(mbTx, 0, 64);
        memset(mbRx, 0, 64);
        require(release(mbTx, 64) && release(mbRx, 64), Error::Visibility);
        cpuMoePool_->beginStep(cpuMoeWorkers.load(std::memory_order_relaxed));
    } else if (c.header[22] != 0) {
        c.header[22] = 0;
    }

    auto* megaTx = kvU + df2::MEGA_TX.n;
    auto* megaRx = kvU + df2::MEGA_RX.n;
    auto* megaYBase = kvF + (df2::MEGA_YOUT.n - 16384u);
    memset(megaTx, 0, 64);
    memset(megaRx, 0, 64);
    memset(megaYBase + 18432, 0, 64);
    memset(megaYBase + 18736, 0, 64);
    memset(b.y + 10304, 0, 64);
    require(release(megaTx, 64) && release(megaRx, 64) && release(megaYBase + 18432, 64) &&
                release(megaYBase + 18736, 64) && release(b.y + 10304, 64) && release(c.header, 128) &&
                release(c.reserved, 128),
            Error::Visibility);

    NN_Tensor* in47[47];
    for (u32 i = 0; i <= 40; ++i)
        in47[i] = r.banks[i]->get();
    in47[41] = r.state.get();
    in47[42] = r.cmd.get();
    in47[43] = r.x.get();
    in47[44] = r.weights.get();
    in47[45] = r.aux.get();
    in47[46] = r.kv.get();

    u32 computedNeed = 0u, computedNextNeed = 0u, computedEffE = 0u, computedFlWHist = 0u;
    bool anchorOk = false;
    u32 winCopy[8]{};
    memcpy(winCopy, window, S * 4);

    auto coExecMega = [this, b, &curEx, &prevEx, useCpuMoe, useFreeLong, usePagedFl, cpuStepTag, stepTag, S, df2CtxLen,
                       eosId, remainGen, pLast, winCopy, megaTx, megaRx, flL23Db, flL23Sc, kvF, &computedNeed,
                       &computedNextNeed, &computedEffE, &computedFlWHist, &anchorOk]() {
        bool flL23Submitted = false;
        auto pollFreeLong = [&](bool waitL23) {
            if (!useFreeLong || flL23Submitted)
                return;
            while (!cancelled && !curEx.slotDone()) {
                if (acquire(flL23Db, 64) && flL23Db[0] == stepTag) {
                    const u32 nBlk = std::min(flL23Db[1], 4608u);
                    if (nBlk > 0u && acquire(flL23Sc, align(u64(nBlk) * 4ULL, 64ULL))) {
                        if (usePagedFl)
                            pagedFreeLongPipe_->submitL23(df2CtxLen, S, flL23Sc, nBlk, b.ring);
                        else
                            freeLongPipe_->submitL23(df2CtxLen, S, flL23Sc, nBlk, b.ring);
                        flL23Submitted = true;
                    }
                    break;
                }
                if (!waitL23)
                    break;
                asm volatile("yield" ::: "memory");
            }
        };
        // 1) Run 40-layer CPU-MoE co-execution loop IMMEDIATELY (zero delay waiting for prevEx!).
        if (useCpuMoe) {
            const auto onL23 = [&]() {
                if (useFreeLong)
                    pollFreeLong(false);
            };
            if (!runCpuMoeCoExecLoop(b, curEx, cpuStepTag, onL23)) {
                const u32 failWord = 0xDEADBEEFu;
                memcpy(megaRx, &failWord, 4);
                (void)release(megaRx, 64);
                return;
            }
        }

        // 2) Poll L40 DF2_MEGA_TX doorbell (~2.8 ms LM head window -> wakes within ~2 us of L40 done!).
        const auto txDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
        bool gotTx = false;
        u32 npuE = 0u, npuAnchor = 0u, bestTok[8]{};
        for (u32 sp = 0u; !cancelled && !curEx.slotDone(); ++sp) {
            if (useFreeLong && !flL23Submitted)
                pollFreeLong(false);
            if (!acquire(megaTx, 64))
                break;
            if (megaTx[0] == stepTag) {
                npuE = megaTx[1];
                npuAnchor = megaTx[2];
                for (u32 j = 0u; j < S; ++j)
                    bestTok[j] = megaTx[4u + j];
                gotTx = true;
                break;
            }
            asm volatile("yield" ::: "memory");
            if ((sp & 0xFFFFu) == 0xFFFFu && std::chrono::steady_clock::now() > txDeadline)
                break;
        }
        if (!gotTx || npuE == 0u || npuE > S || npuAnchor >= vocab) {
            const u32 failWord = 0xDEADBEEFu;
            memcpy(megaRx, &failWord, 4);
            (void)release(megaRx, 64);
            return;
        }

        // Exact EOS / generation-limit truncation check (matches DecodeRunner::verifyStep!).
        u32 effE = npuE;
        bool hitStop = false;
        for (u32 i = 0u; i < npuE; ++i) {
            if (bestTok[i] == eosId || (i + 1u) >= remainGen) {
                effE = i + 1u;
                npuAnchor = bestTok[i];
                hitStop = true;
                break;
            }
        }
        bool ngramHitNext = false;
        if (ngramMatcher_) {
            ngramMatcher_->observeOutcome(effE > 0u ? (effE - 1u) : 0u);
            ngramMatcher_->append(winCopy, effE);
            if (!hitStop && ngramMatcher_->matchWithAnchor(npuAnchor, S - 1u, megaNgramDraft_, eosId)) {
                ngramHitNext = true;
            }
        }
        megaNgramReady_ = ngramHitNext;
        const u32 need = (hitStop || ngramHitNext) ? 0u : (S - 1u);
        u32 flWHist = 0u;
        if (useFreeLong) {
            if (!flL23Submitted)
                pollFreeLong(true);
            const bool gatherOk = flL23Submitted && (usePagedFl ? pagedFreeLongPipe_->finishL23Gather(flWHist) :
                                                                  freeLongPipe_->finishL23Gather(flWHist));
            if (!gatherOk) {
                const u32 failWord = 0xDEADBEEFu;
                memcpy(megaRx, &failWord, 4);
                (void)release(megaRx, 64);
                return;
            }
            if (usePagedFl)
                pagedFreeLongPipe_->recordCommittedTokens(winCopy, effE);
            else
                freeLongPipe_->recordCommittedTokens(winCopy, effE);
        }
        computedEffE = effE;
        computedFlWHist = flWHist;
        if (need > 0u) {
            if (!r.inputs.embedOnlyBatch(1u, &npuAnchor, kvF + df2::MEGA_ANCHOR_EMB.n, false) ||
                !release(kvF + df2::MEGA_ANCHOR_EMB.n, 8192)) {
                const u32 failWord = 0xDEADBEEFu;
                memcpy(megaRx, &failWord, 4);
                (void)release(megaRx, 64);
                return;
            }
        }
        const u32 rxWord = ((stepTag & 0xFFFFu) << 16u) | ((need & 0xFFu) << 8u) | 0xA5u;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        u32 rxPayload[2] = {rxWord, flWHist};
        memcpy(megaRx, rxPayload, 8);
        if (!release(megaRx, 64))
            return;
        computedNeed = need;
        computedNextNeed = hitStop ? 0u : (S - 1u);
        anchorOk = true;

        // 3) Reap previous step's Mega executor (already idle for ~48 ms -> 0.00 ms!) + Wave-A Row-0!
        if (prevEx.pending())
            require(prevEx.waitIdle(), Error::Visibility);
        if (!hitStop) {
            require(waitAsyncPle(), Error::Visibility);
            const u32 nextLast = winCopy[effE - 1u];
            const u32 nextOlder = (effE >= 2u) ? winCopy[effE - 2u] : pLast;
            const u32 ol0 = (nextLast == eosId) ? eosId : nextOlder;
            auto* hBase = reinterpret_cast<float*>(b.state + batch[B_H].start.n / 4u);
            auto* eBase = reinterpret_cast<float*>(b.state + batch[B_PLE_E].start.n / 4u);
            require(r.inputs.embedBatch(1u, &npuAnchor, &nextLast, &ol0, hBase, eBase, true));
            require(release(hBase, 32768) && release(eBase, 8192), Error::Visibility);
        }
    };

    const bool ok = curEx.startTagged(in47, r.y.get(), megaYBase + 18736, endTicket, estMegaUs_, 3500, coExecMega);
    if (!ok || !anchorOk) {
        (void)OH_LOG_Print(LOG_APP, LOG_ERROR, 0, "DEC70",
                           "MEGA_FAIL ok=%{public}d anchorOk=%{public}d fl=%{public}d ctx=%{public}u need=%{public}u "
                           "effE=%{public}u flW=%{public}u",
                           int(ok), int(anchorOk), int(useFreeLong), df2CtxLen, computedNeed, computedEffE,
                           computedFlWHist);
        return false;
    }
    require(acquire(b.y + 10304, 832) && acquire(megaYBase + 16384, (18752 - 16384) * 4), Error::Visibility);
    if (useFreeLong && computedEffE > 0u) {
        const u64 tailBytes = align(u64(computedEffE) * 512ULL, 64ULL);
        for (u32 plane = 0u; plane < 10u; ++plane) {
            require(acquire(b.ring + df2::ringOffset(plane, computedFlWHist), tailBytes), Error::Visibility);
        }
        // Async ingest: copies <= 40 KiB (~2 us) and runs NEON un-RoPE on dedicated CPU 8 during next L0..L22!
        if (usePagedFl) {
            pagedFreeLongPipe_->submitIngest(b.ring, computedFlWHist, df2CtxLen, computedEffE);
            lastFlRefresh.store(pagedFreeLongPipe_->refreshCount(), std::memory_order_relaxed);
            lastFlLazy.store(pagedFreeLongPipe_->lazySkipCount(), std::memory_order_relaxed);
            if (computedFlWHist > 0u)
                lastFlWs.store(computedFlWHist, std::memory_order_relaxed);
        } else {
            freeLongPipe_->submitIngest(b.ring, computedFlWHist, df2CtxLen, computedEffE);
            lastFlRefresh.store(freeLongPipe_->refreshCount(), std::memory_order_relaxed);
            lastFlLazy.store(freeLongPipe_->lazySkipCount(), std::memory_order_relaxed);
            if (computedFlWHist > 0u)
                lastFlWs.store(computedFlWHist, std::memory_order_relaxed);
        }
    }

    int64_t tCyc = 0, dCyc = 0, aWaitCyc = 0;
    memcpy(&tCyc, b.y + 10304, 8);
    memcpy(&dCyc, megaYBase + 18432, 8);
    memcpy(&aWaitCyc, megaYBase + 18432 + 8, 8); // pmu[4] = anchorWaitCyc
    u32 obsBell = 0u;
    memcpy(&obsBell, megaYBase + 18736, 4);
    require(tCyc > 0 && dCyc > 0 && obsBell == endTicket, Error::Stale);

    observeTargetCycles(tCyc);
    observeTargetProfile(b.y);
    lastDraftPmuCyc.fetch_add(static_cast<u64>(dCyc), std::memory_order_relaxed);
    if (aWaitCyc > 0)
        lastMegaAnchorWaitCyc.fetch_add(static_cast<u64>(aWaitCyc), std::memory_order_relaxed);
    int64_t dxr[8]{};
    memcpy(dxr, megaYBase + 18720, sizeof(dxr));
    for (u32 i = 0; i < 8; ++i)
        if (dxr[i] > 0)
            lastDf2Xray[i].fetch_add(static_cast<u64>(dxr[i]), std::memory_order_relaxed);

    const int megaUs = static_cast<int>(((tCyc + dCyc) * 10) / 64);
    if (megaUs >= 10000 && megaUs <= 250000) {
        estMegaUs_ = (megaUs < estMegaUs_) ? ((estMegaUs_ + 3 * megaUs) / 4) : ((3 * estMegaUs_ + megaUs) / 4);
    }
    if (needOut)
        *needOut = computedNextNeed;
    megaYOut = megaYBase;
    return true;
}
void DecodeRuntime::enqueue(ExpertLayer& layer, LoadJob request) { enqueueBatch(layer, &request, 1u); }
void DecodeRuntime::enqueueBatch(ExpertLayer& layer, const LoadJob* requests, u32 n)
{
    if (!n)
        return;
    {
        std::lock_guard<std::mutex> lk(jobMtx);
        const u64 end = queued.load(std::memory_order_relaxed);
        const u64 done = completed.load(std::memory_order_relaxed);
        require(end >= done && (end - done) + n <= kJobRing);
        for (u32 i = 0; i < n; ++i) {
            const u32 slot = static_cast<u32>((end + i) & (kJobRing - 1));
            jobs[slot] = {&layer, requests[i]};
            jobDone[slot] = false;
        }
        queued.store(end + n, std::memory_order_release);
    }
    if (n == 1u)
        jobCv.notify_one();
    else
        jobCv.notify_all();
}
bool DecodeRuntime::loadDone(LoadJob job)
{
    if (!inTime())
        return false;
    std::lock_guard<std::mutex> lk(jobMtx);
    const u64 end = queued.load(std::memory_order_relaxed);
    const u64 start = (end > kJobRing) ? (end - kJobRing) : 0;
    for (u64 i = start; i < end; ++i) {
        const u32 slot = static_cast<u32>(i & (kJobRing - 1));
        if (jobDone[slot])
            continue;
        const auto& j = jobs[slot].request;
        if (j.ticket.dispatch == job.ticket.dispatch && j.ticket.request == job.ticket.request &&
            j.layer == job.layer && j.slot == job.slot && j.expert == job.expert) {
            jobDone[slot] = true;
            completed.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }
    return false;
}
void DecodeRuntime::startAsyncPle(u32 n, const u32* ids, const u32* prevs, const u32* olders, float* dstPle, u32 ticket,
                                  u32* bellLine)
{
    require(n >= 1 && n <= 8 && ids && prevs && olders && dstPle && bellLine && (ticket >> 24) == 0x5bu);
    {
        std::unique_lock<std::mutex> lk(pleMtx_);
        pleDoneCv_.wait(lk, [&] { return !pleInFlight_; });
        require(!pleFailed_, Error::Visibility);
        pleCnt_ = n;
        memcpy(pleIds_, ids, n * 4);
        memcpy(plePrevs_, prevs, n * 4);
        memcpy(pleOlders_, olders, n * 4);
        pleDst_ = dstPle;
        pleJobTicket_ = ticket;
        pleBell_ = bellLine;
        pleInFlight_ = true;
        pleHasJob_ = true;
    }
    pleStartCv_.notify_one();
}
bool DecodeRuntime::waitAsyncPle()
{
    std::unique_lock<std::mutex> lk(pleMtx_);
    pleDoneCv_.wait(lk, [&] { return !pleInFlight_; });
    return !pleFailed_;
}
bool DecodeRuntime::quiesce()
{
    const bool pleOk = waitAsyncPle();
    {
        std::unique_lock<std::mutex> lk(jobMtx);
        quiesceCv.wait(lk, [&] {
            return activeWorkers == 0 &&
                   (cancelled || nextJob.load(std::memory_order_relaxed) >= queued.load(std::memory_order_relaxed));
        });
        if (queued.load(std::memory_order_relaxed) != completed.load(std::memory_order_relaxed))
            cancelled = true;
        queued.store(0, std::memory_order_relaxed);
        nextJob.store(0, std::memory_order_relaxed);
        completed.store(0, std::memory_order_relaxed);
        memset(jobDone, 0, sizeof(jobDone));
    }
    const bool tOk = r.target.waitIdle();
    const bool t2Ok = !r.target2 || r.target2->waitIdle();
    const bool dOk = r.draft.waitIdle();
    return !cancelled && pleOk && tOk && t2Ok && dOk;
}
bool DecodeRuntime::route(Control tx, const float* scores, u32 rows, Route& out, ExpertLayer& layer, u64 seq)
{
    require(plan && tx.layer < 40);
    DecodeRoute route;
    const u32 nFut = futureCount_[tx.layer];
    const bool exactOffload = !hold && r.w3Experts && r.owner.C > 128u;
    if (exactOffload) {
        const u64 inFlight = queued.load(std::memory_order_relaxed) - completed.load(std::memory_order_relaxed);
        const u32 maxPf = (inFlight < 8u) ? 1u : 0u;
        route.decideExact(plan->layer[tx.layer], r.owner.C, tx, scores, rows, out,
                          nFut ? futureTop8_[tx.layer] : nullptr, nFut, beladyWindow_, r.w3Experts, maxPf);
    } else {
        route.decideWithBelady(plan->layer[tx.layer], r.owner.C, tx, scores, rows, tx.op == 13 ? 0 : tentative, hold,
                               budget, out, nFut ? futureTop8_[tx.layer] : nullptr, nFut, beladyWindow_, r.w3Experts);
    }
    lastKidlvHits.fetch_add(route.cacheHits, std::memory_order_relaxed);
    lastKidlvTotal.fetch_add(route.totalLookups, std::memory_order_relaxed);
    if (route.count) {
        LoadJob batch[4]{};
        for (u32 i = 0; i < route.count; ++i) {
            const auto& p = route.next[i];
            require(layer.reserve(seq, p.slot, p.expert, batch[i]), Error::Stale);
        }
        enqueueBatch(layer, batch, route.count);
    }
    return inTime();
}
#endif
} // namespace dec70::ohos
