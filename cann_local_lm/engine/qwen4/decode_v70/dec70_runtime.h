#pragma once
#include "../common_v70/qwen4_thread.h"
#include "dec70_admission.h"
#include "dec70_cpu_moe.h"
#include "dec70_freelong.h"
#include "dec70_inputs.h"
#include "dec70_ngram_prematch.h"
#include "dec70_route.h"
#include "dec70_ohos.h"

namespace dec70::ohos {
bool validShape(u32 C, u32 layers, u32 ctx, u32 budget, bool w3Offload = false);

// Single source of truth for Ki-DLV CPU core isolation & CpuMoePool mutual exclusion.
// When Ki-DLV offload is active (plan != nullptr or C < 256):
//   1) CpuMoePool is strictly disabled (effective cpuMoePct == 0) -> zero CPU MoE contention.
//   2) Ki-DLV IO workers stay pinned strictly inside {0..3, 10, 12}, never contending with
//      targetExec {14, 4}, pleThread_ {11}, FreeLongAsyncPipeline {8}, draftExec {5},
//      main coordinator {16}, or responder {18}.
struct KidlvCpuIsolation {
    static constexpr u32 kLookaheadWorkerCount = 4u;
    static constexpr int kLookaheadPrimaryCpus[kLookaheadWorkerCount] = {10, 12, 2, 3};
    static constexpr int kLookaheadAllowedCpus[6] = {0, 1, 2, 3, 10, 12};
    static constexpr int kReservedTargetExecCpus[2] = {14, 4};
    static constexpr int kReservedPleCpu = 11;
    static constexpr int kReservedFreeLongCpu = 8;
    static constexpr int kReservedDraftExecCpu = 5;
    static constexpr int kReservedMainCpu = 16;
    static constexpr int kReservedResponderCpu = 18;

    static constexpr bool isAllowedIoCpu(int cpu) { return (cpu >= 0 && cpu <= 3) || cpu == 10 || cpu == 12; }
    static constexpr bool conflictsWithCriticalThreads(int cpu)
    {
        return cpu == kReservedTargetExecCpus[0] || cpu == kReservedTargetExecCpus[1] || cpu == kReservedPleCpu ||
               cpu == kReservedFreeLongCpu || cpu == kReservedDraftExecCpu || cpu == kReservedMainCpu ||
               cpu == kReservedResponderCpu;
    }
    static constexpr bool affinityPolicyDisjoint()
    {
        for (int c : kLookaheadPrimaryCpus) {
            if (!isAllowedIoCpu(c) || conflictsWithCriticalThreads(c))
                return false;
        }
        for (int c : kLookaheadAllowedCpus) {
            if (!isAllowedIoCpu(c) || conflictsWithCriticalThreads(c))
                return false;
        }
        return true;
    }
    static constexpr bool cpuMoeAllowed(bool offloadActive, u32 C, bool w3Experts)
    {
        return !offloadActive && C == 256u && w3Experts;
    }
    static constexpr u32 effectiveCpuMoePct(bool offloadActive, u32 C, bool w3Experts, u32 requestedPct)
    {
        return (cpuMoeAllowed(offloadActive, C, w3Experts) && requestedPct <= 80u) ? requestedPct : 0u;
    }
};
static_assert(KidlvCpuIsolation::affinityPolicyDisjoint());
static_assert(KidlvCpuIsolation::effectiveCpuMoePct(true, 136u, true, 45u) == 0u &&
              KidlvCpuIsolation::effectiveCpuMoePct(true, 144u, true, 45u) == 0u &&
              KidlvCpuIsolation::effectiveCpuMoePct(false, 136u, true, 45u) == 0u &&
              KidlvCpuIsolation::effectiveCpuMoePct(false, 256u, true, 45u) == 45u);
} // namespace dec70::ohos

namespace dec70::freelong {

// ============================================================================
// 256K & W24-Safe Paged FreeLong Pipeline:
//   - Borrows a read-only PagedKv4Pool covering [0 .. promptLen - 1] up to 256K
//     (InRam 50 MiB @ 32K / 400 MiB @ 256K on W32; 64 MiB O_DIRECT LRU on W24 -> 0.000% mincore!)
//   - Stores newly generated Decode tokens [promptLen .. promptLen + maxGen) in a tiny
//     lossless FP16 PreRopeKvPool (~1.4-2.6 MiB) -> zero disk writes during Decode on W24
//     and safe past PagedKv4Pool::kMaxContext256K (262,144)!
//   - Translates condensed Decode coordinates (decodeBasePos=16384) <-> full prompt
//     coordinates (promptLen=32768/262136) and remaps live L23 condensed block scores!
//   - Supports BOTH Mega async (W32 L23->CPU8 overlap) and non-Mega (W24 mode=2 + df2_5l)!
// ============================================================================
class PagedFreeLongPipeline {
    Config cfg_;
    SentenceTracker sents_;
    L23ScoreRing l23Ring_;
    const PagedKv4Pool* promptPool_ = nullptr;
    PreRopeKvPool genTailPool_;
    u32 promptLen_ = 0u;
    u32 decodeBasePos_ = 0u;
    u32 maxGenCap_ = 0u;

    // Optional condensed Decode (16K) -> original prompt (32K/256K) L23 block map
    std::vector<u32> origBlkMap_;
    std::vector<float> baseBlkScores_;

    std::mutex mtx_;
    std::condition_variable cvWork_, cvDone_;
    ::cann_local_lm::qwen4::LargeStackThread worker_;
    bool stop_ = false;
    bool hasIngestJob_ = false, ingestDone_ = true;
    bool hasL23Job_ = false, l23Done_ = true;
    bool jobFailed_ = false;

    bool ringSynced_ = false;
    u32 curRingLen_ = 0u;
    u32 stepsSinceRefresh_ = 0u;
    u32 logicalPoolSize_ = 0u;
    u64 refreshCount_ = 0u;
    u64 lazySkipCount_ = 0u;
    u64 asyncIngestCount_ = 0u;

    u32 ingestRingStart_ = 0u;
    u32 ingestFullAbsStart_ = 0u;
    u32 ingestKAcc_ = 0u;
    uint16_t ingestStage_[10u * 8u * 256u]{};

    u32 curAnchorFullPos_ = 0u;
    u32 curWHist_ = 0u;
    u32 curCandS_ = 0u;
    bool curDoRefresh_ = true;
    std::vector<float> l23ScoresBuf_;
    std::vector<Span> spansScratch_;
    std::vector<float> meanScoresScratch_;
    std::vector<u32> wsScratch_;
    uint8_t* curDf2Ring_ = nullptr;
    std::function<bool(void*, u64)> flushRing_;
    std::function<std::string_view(u32)> vocabLookup_;

    u32 lazyHeadroom_() const
    {
        if (cfg_.refreshInterval <= 1u)
            return 0u;
        return std::min<u32>(32u, cfg_.blockSize * (cfg_.refreshInterval - 1u));
    }

    bool flushActiveRing_(uint8_t* ring, u32 startRow, u32 rowCount)
    {
        if (!flushRing_ || !ring || !rowCount)
            return true;
        for (u32 plane = 0u; plane < 10u; ++plane) {
            const u32 slot = startRow & 2047u;
            const u32 first = std::min(rowCount, 2048u - slot);
            if (!flushRing_(ring + df2::ringOffset(plane, slot), pd70::align(u64(first) * 512ULL, 64ULL)))
                return false;
            if (rowCount > first) {
                if (!flushRing_(ring + df2::ringOffset(plane, 0u), pd70::align(u64(rowCount - first) * 512ULL, 64ULL)))
                    return false;
            }
        }
        return true;
    }

    void remapDecodeL23Scores_(u32 fullPos, const float* rawScores, u32 nRawBlk, std::vector<float>& mappedOut) const
    {
        if (origBlkMap_.empty()) {
            mappedOut.assign(rawScores, rawScores + nRawBlk);
            return;
        }
        const u32 fullBlocks = std::min<u32>(fullPos / 4u, 65536u);
        mappedOut.assign(fullBlocks, 0.0f);
        const size_t copyBase = std::min(baseBlkScores_.size(), mappedOut.size());
        if (copyBase > 0u)
            std::memcpy(mappedOut.data(), baseBlkScores_.data(), copyBase * sizeof(float));
        const u32 condBlks = u32(origBlkMap_.size());
        const u32 nCond = std::min(nRawBlk, condBlks);
        for (u32 sb = 0u; sb < nCond; ++sb) {
            const u32 ob = origBlkMap_[sb];
            if (ob < fullBlocks)
                mappedOut[ob] = rawScores[sb];
        }
        const u32 promptBlks = promptLen_ / 4u;
        for (u32 sb = condBlks; sb < nRawBlk; ++sb) {
            const u32 ob = promptBlks + (sb - condBlks);
            if (ob < fullBlocks)
                mappedOut[ob] = rawScores[sb];
        }
    }

    // Token-major gather so each cold 400 KiB page in FileBacked PagedKv4Pool is touched AT MOST ONCE across all 5
    // layers!
    void gatherAndRopeHybrid_(const u32* ws, u32 W, uint8_t* df2RingBytes, u32 dstOffset = 0u) const
    {
        require(df2RingBytes && promptPool_ && dstOffset + W <= 2048u);
        const auto& rope = promptPool_->rope();
        uint16_t kRaw[256], vRaw[256];
        for (u32 i = 0u; i < W; ++i) {
            const u32 srcPos = ws[i];
            const u32 dstPos = (dstOffset + i) & 2047u;
            if (srcPos < promptLen_) {
                for (u32 l = 0u; l < 5u; ++l) {
                    promptPool_->readRow(l, srcPos, kRaw, vRaw);
                    auto* kRing = reinterpret_cast<uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 0u, dstPos));
                    auto* vRing = reinterpret_cast<uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 1u, dstPos));
                    rope.applyNeoXRowF16(kRaw, kRing, dstOffset + i);
                    std::memcpy(vRing, vRaw, 512u);
                }
            } else {
                const u32 gIdx = srcPos - promptLen_;
                require(gIdx < genTailPool_.size());
                for (u32 l = 0u; l < 5u; ++l) {
                    auto* kRing = reinterpret_cast<uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 0u, dstPos));
                    auto* vRing = reinterpret_cast<uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 1u, dstPos));
                    rope.applyNeoXRowF16(genTailPool_.kRow(l, gIdx), kRing, dstOffset + i);
                    std::memcpy(vRing, genTailPool_.vRow(l, gIdx), 512u);
                }
            }
        }
    }

    bool runStagedIngest_()
    {
        const u32 count = ingestKAcc_;
        if (!count)
            return true;
        const u32 ringStart = ingestRingStart_;
        const u32 fullAbs = ingestFullAbsStart_;
        if (fullAbs < promptLen_)
            return false;
        const u32 gStart = fullAbs - promptLen_;
        if (gStart + count > genTailPool_.capacity())
            return false;
        const auto& rope = genTailPool_.rope();
        uint16_t kRaw[256];
        for (u32 i = 0u; i < count; ++i) {
            const u32 rSlot = (ringStart + i) & 2047u;
            const u32 dstIdx = gStart + i;
            for (u32 l = 0u; l < 5u; ++l) {
                const uint16_t* kIn = ingestStage_ + size_t((2u * l + 0u) * 8u + i) * 256u;
                const uint16_t* vIn = ingestStage_ + size_t((2u * l + 1u) * 8u + i) * 256u;
                rope.unapplyNeoXRowF16(kIn, kRaw, rSlot);
                genTailPool_.writeRow(l, dstIdx, kRaw, vIn);
            }
        }
        if (gStart + count > genTailPool_.size())
            genTailPool_.advanceWritePtr(gStart + count);
        ++asyncIngestCount_;
        return true;
    }

    bool refreshRingLocked_(u32 fullPos, u32 reserveSlots, uint8_t* df2Ring, u32& outW)
    {
        l23Ring_.computeMeanBlockScores(fullPos, meanScoresScratch_);
        sents_.collectSpans(fullPos, spansScratch_);
        Config histCfg = cfg_;
        const u32 swAvail = (reserveSlots < 2048u) ? (2048u - reserveSlots) : 2000u;
        histCfg.budget = std::min(cfg_.budget, swAvail);
        buildWorkingSetFromBlockScores(meanScoresScratch_.data(), u32(meanScoresScratch_.size()), spansScratch_,
                                       fullPos, histCfg, wsScratch_);
        const u32 W = u32(wsScratch_.size());
        curWHist_ = W;
        outW = W;
        if (df2Ring && W > 0u) {
            gatherAndRopeHybrid_(wsScratch_.data(), W, df2Ring, 0u);
            if (!flushActiveRing_(df2Ring, 0u, W))
                return false;
        }
        curRingLen_ = W;
        ringSynced_ = (df2Ring != nullptr && W > 0u);
        stepsSinceRefresh_ = 1u;
        ++refreshCount_;
        return true;
    }

    void workerLoop()
    {
#if defined(__OHOS__) && defined(__aarch64__)
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(8, &mask);
        if (sched_setaffinity(0, sizeof(mask), &mask) != 0) {
            CPU_ZERO(&mask);
            for (int c : {8, 9, 6, 7})
                CPU_SET(c, &mask);
            (void)sched_setaffinity(0, sizeof(mask), &mask);
        }
#endif
        for (;;) {
            bool doIngest = false, doL23 = false;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cvWork_.wait(lk, [&] { return stop_ || hasIngestJob_ || hasL23Job_; });
                if (stop_)
                    return;
                if (hasIngestJob_) {
                    hasIngestJob_ = false;
                    doIngest = true;
                } else if (hasL23Job_) {
                    hasL23Job_ = false;
                    doL23 = true;
                }
            }
            if (doIngest) {
                bool ok = true;
                try {
                    ok = runStagedIngest_();
                } catch (...) {
                    ok = false;
                }
                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    if (!ok)
                        jobFailed_ = true;
                    ingestDone_ = true;
                }
                cvDone_.notify_all();
                continue;
            }
            if (doL23) {
                bool ok = true;
                try {
                    l23Ring_.push(curAnchorFullPos_, l23ScoresBuf_.data(), u32(l23ScoresBuf_.size()));
                    if (curDoRefresh_) {
                        const u32 reserve = cfg_.blockSize + curCandS_ + lazyHeadroom_();
                        u32 wOut = 0u;
                        ok = refreshRingLocked_(curAnchorFullPos_, reserve, curDf2Ring_, wOut);
                    } else {
                        curWHist_ = curRingLen_;
                        ++stepsSinceRefresh_;
                        ++lazySkipCount_;
                    }
                } catch (...) {
                    ok = false;
                }
                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    if (!ok)
                        jobFailed_ = true;
                    l23Done_ = true;
                }
                cvDone_.notify_all();
            }
        }
    }

public:
    PagedFreeLongPipeline() = default;
    ~PagedFreeLongPipeline() { shutdown(); }
    PagedFreeLongPipeline(const PagedFreeLongPipeline&) = delete;

    void start(const Config& cfg, const PagedKv4Pool* promptPool, u32 promptLen, u32 decodeBasePos, u32 maxGenCap,
               std::function<bool(void*, u64)> flushCb = nullptr,
               std::function<std::string_view(u32)> vocabCb = nullptr)
    {
        shutdown();
        require(promptPool != nullptr && promptLen > 0u && promptPool->size() >= promptLen);
        cfg_ = cfg;
        promptPool_ = promptPool;
        promptLen_ = promptLen;
        decodeBasePos_ = decodeBasePos ? decodeBasePos : promptLen;
        maxGenCap_ = std::max<u32>(64u, maxGenCap);
        sents_.reset(cfg.maxSentLen);
        sents_.reserve(promptLen_ + maxGenCap_);
        l23Ring_.reset(cfg.qWindow);
        genTailPool_.init(maxGenCap_);
        origBlkMap_.clear();
        baseBlkScores_.clear();
        flushRing_ = std::move(flushCb);
        vocabLookup_ = std::move(vocabCb);
        stop_ = false;
        hasIngestJob_ = hasL23Job_ = false;
        ingestDone_ = l23Done_ = true;
        jobFailed_ = false;
        ringSynced_ = false;
        curRingLen_ = 0u;
        stepsSinceRefresh_ = 0u;
        logicalPoolSize_ = promptLen_;
        refreshCount_ = lazySkipCount_ = asyncIngestCount_ = 0u;
        worker_ = ::cann_local_lm::qwen4::LargeStackThread([this] { workerLoop(); });
    }

    void setCondenseBlockMap(std::vector<u32> origBlkMap, std::vector<float> baseBlkScores)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return ingestDone_ && l23Done_; });
        origBlkMap_ = std::move(origBlkMap);
        baseBlkScores_ = std::move(baseBlkScores);
    }

    void shutdown()
    {
        if (worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                stop_ = true;
            }
            cvWork_.notify_all();
            worker_.join();
        }
    }

    bool drainIngest()
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return ingestDone_; });
        return !jobFailed_;
    }

    u32 promptLen() const { return promptLen_; }
    u32 decodeBasePos() const { return decodeBasePos_; }
    u32 decodePosToFullPos(u32 decodePos) const
    {
        return promptLen_ + ((decodePos >= decodeBasePos_) ? (decodePos - decodeBasePos_) : 0u);
    }
    u32 logicalPoolSize() const { return std::max(promptLen_ + genTailPool_.size(), logicalPoolSize_); }
    u64 refreshCount() const { return refreshCount_; }
    u64 lazySkipCount() const { return lazySkipCount_; }
    u64 asyncIngestCount() const { return asyncIngestCount_; }
    u32 curRingLen() const { return curRingLen_; }
    u32 lastWHist() const { return curWHist_; }
    const Config& config() const { return cfg_; }
    SentenceTracker& sentences() { return sents_; }
    L23ScoreRing& scoreRing() { return l23Ring_; }
    const PreRopeKvPool& genTailPool() const { return genTailPool_; }
    u64 ownRamBytes() const { return u64(maxGenCap_) * 5ULL * 2ULL * 256ULL * 2ULL; }

    void recordCommittedTokens(const u32* toks, u32 count)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return l23Done_; });
        for (u32 i = 0u; i < count; ++i) {
            std::string_view sv = vocabLookup_ ? vocabLookup_(toks[i]) : std::string_view{};
            sents_.appendTokenText(sv.data(), sv.size());
        }
    }

    void pushInitialL23Score(u32 queryPos, const float* scores, u32 nBlocks)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return l23Done_; });
        l23Ring_.push(queryPos, scores, nBlocks);
    }

    // Build initial FreeLong working set right before Decode Step 0.
    u32 prepareInitialWorkingSet(u32 fullPromptLen, uint8_t* df2Ring)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return ingestDone_ && l23Done_; });
        const u32 reserve = cfg_.blockSize + lazyHeadroom_();
        u32 W = 0u;
        const bool ok = refreshRingLocked_(fullPromptLen, reserve, df2Ring, W);
        if (!ok)
            jobFailed_ = true;
        return W;
    }

    // Mega async path (W32): launch L23 working-set gather/RoPE or K=4 lazy skip on CPU 8!
    void submitL23(u32 decodeAnchorPos, u32 candS, const float* rawL23Scores, u32 nRawBlocks, uint8_t* df2Ring)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return l23Done_; });
        curAnchorFullPos_ = decodePosToFullPos(decodeAnchorPos);
        curCandS_ = candS;
        curDf2Ring_ = df2Ring;
        curDoRefresh_ = !ringSynced_ || cfg_.refreshInterval <= 1u || stepsSinceRefresh_ >= cfg_.refreshInterval ||
                        (curRingLen_ + candS + cfg_.blockSize > 2048u);
        remapDecodeL23Scores_(curAnchorFullPos_, rawL23Scores, nRawBlocks, l23ScoresBuf_);
        l23Done_ = false;
        hasL23Job_ = true;
        cvWork_.notify_one();
    }

    bool finishL23Gather(u32& outWHist)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return l23Done_; });
        if (jobFailed_)
            return false;
        outWHist = curWHist_;
        return true;
    }

    // Non-Mega path (W24): record live L23 block scores right after Target mode=2 completes.
    void recordLiveL23(u32 decodeVerifyPos, const float* rawL23Scores, u32 nRawBlocks)
    {
        if (!rawL23Scores || !nRawBlocks)
            return;
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return l23Done_; });
        const u32 fullPos = decodePosToFullPos(decodeVerifyPos);
        remapDecodeL23Scores_(fullPos, rawL23Scores, nRawBlocks, l23ScoresBuf_);
        l23Ring_.push(fullPos, l23ScoresBuf_.data(), u32(l23ScoresBuf_.size()));
    }

    // Non-Mega path (W24): prepare ring before dec70_df2_5l.omc (initial WS, K=4 lazy skip, or refresh).
    bool prepareNonMegaDraftStep(u32 decodeCommittedPos, u32 newCtx, u32 draftB, uint8_t* df2Ring, u32& outWHist)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return ingestDone_ && l23Done_; });
        if (jobFailed_)
            return false;
        const u32 fullPos = decodePosToFullPos(decodeCommittedPos);
        if (!ringSynced_) {
            const u32 reserve = std::max<u32>(cfg_.blockSize, draftB) + newCtx + lazyHeadroom_();
            if (!refreshRingLocked_(fullPos, reserve, df2Ring, outWHist)) {
                jobFailed_ = true;
                return false;
            }
            return true;
        }
        const bool isDrain = (draftB == 0u);
        const bool fitsWithoutRefresh = (curRingLen_ + newCtx + draftB <= 2048u);
        const bool doRefresh = !fitsWithoutRefresh ||
                               (!isDrain && (cfg_.refreshInterval <= 1u || stepsSinceRefresh_ >= cfg_.refreshInterval));
        if (doRefresh) {
            const u32 reserve = std::max<u32>(cfg_.blockSize, draftB) + newCtx + (isDrain ? 0u : lazyHeadroom_());
            if (!refreshRingLocked_(fullPos, reserve, df2Ring, outWHist)) {
                jobFailed_ = true;
                return false;
            }
            return true;
        }
        curWHist_ = curRingLen_;
        outWHist = curRingLen_;
        if (!isDrain) {
            ++stepsSinceRefresh_;
            ++lazySkipCount_;
        }
        return true;
    }

    // Stage <= 40 KiB accepted DF2 KV rows (~2 us) and run NEON un-RoPE into genTailPool_ on CPU 8!
    void submitIngest(const uint8_t* df2RingBytes, u32 ringStart, u32 decodeAbsStart, u32 kAcc)
    {
        if (!df2RingBytes || !kAcc || kAcc > 8u)
            return;
        const u32 fullAbs = decodePosToFullPos(decodeAbsStart);
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return ingestDone_ && l23Done_; });
        for (u32 plane = 0u; plane < 10u; ++plane) {
            for (u32 i = 0u; i < kAcc; ++i) {
                const u32 rSlot = (ringStart + i) & 2047u;
                std::memcpy(ingestStage_ + size_t(plane * 8u + i) * 256u, df2RingBytes + df2::ringOffset(plane, rSlot),
                            512u);
            }
        }
        ingestRingStart_ = ringStart;
        ingestFullAbsStart_ = fullAbs;
        ingestKAcc_ = kAcc;
        curRingLen_ = ringStart + kAcc;
        logicalPoolSize_ = std::max(logicalPoolSize_, fullAbs + kAcc);
        ingestDone_ = false;
        hasIngestJob_ = true;
        cvWork_.notify_one();
    }
};

} // namespace dec70::freelong

namespace dec70::ohos {
#if defined(__OHOS__) && defined(__aarch64__)
struct Resident {
    Bindings owner;
    Executor &target, &draft;
    Tensor* banks[41];
    Tensor &state, &cmd, &x, &y, &weights, &aux, &kv, &dc, &dx, &dy;
    DecodeInputs& inputs;
    DirectSlab* slab;
    u32 prefixOlder;
    Digest seedDigest;
    bool w3Experts = false;
    Executor* target2 = nullptr;
    bool aw4Attn = false;
};
struct Tokens {
    u32 *data, capacity, count = 0, anchor = UINT32_MAX;
};
// Borrow exclusively from an admitted owner. No path or operator selection
// here: both executors and all mappings must already be live and verified.
class DecodeRuntime {
    Resident& r;
    Tokens& tokens;
    const bool hold;
    std::unique_ptr<W24PlannerSnapshot> plan;
    u32 budget = 0, tentative = 0;
    std::atomic<bool> cancelled{false};
    std::chrono::steady_clock::time_point deadline;
    struct Job {
        ExpertLayer* layer;
        LoadJob request;
    };
    static constexpr u32 kLookaheadWorkers = KidlvCpuIsolation::kLookaheadWorkerCount;
    static constexpr u32 kJobRing = 512;
    Job jobs[kJobRing]{};
    bool jobDone[kJobRing]{};
    std::mutex jobMtx;
    std::condition_variable jobCv, quiesceCv, urgentDoneCv_;
    std::atomic<u64> queued{0}, nextJob{0}, completed{0};
    std::atomic<u32> urgentActive_{0};
    ExpertLayer* urgentLayer_ = nullptr;
    const LoadJob* urgentJobs_ = nullptr;
    std::atomic<u32> urgentCount_{0}, urgentNext_{0}, urgentDone_{0}, urgentFailed_{0};
    u32 activeWorkers = 0, draftTicket_ = 0, pleTicket_ = 0, cpuMoeStep_ = 0;
    u32 megaSlot_ = 0, megaStepTag_ = 0, megaEndTicket_ = 0;
    int estDraftUs_ = 5800, estTargetUs_ = 47500, estMegaUs_ = 53500;
    bool maskStaged_ = false;
    std::unique_ptr<cpumoe::CpuMoePool> cpuMoePool_;
    std::unique_ptr<freelong::FreeLongAsyncPipeline> freeLongPipe_;
    std::unique_ptr<freelong::PagedFreeLongPipeline> pagedFreeLongPipe_;
    std::unique_ptr<NgramPreMatcher> ngramMatcher_;
    bool megaNgramReady_ = false;
    u32 megaNgramDraft_[8]{};
    bool freeLongActive_ = false;
    bool nonMegaFlPrimed_ = false;
    bool nonMegaFlTagDirty_ = false;
    bool hasStagedAnchor_ = false;
    u32 stagedId_ = 0, stagedPrev_ = 0, stagedOlder_ = 0;
    float *stagedDstH_ = nullptr, *stagedDstPle_ = nullptr;
    std::function<void()> targetWhileRunning_{};
    // Persistent Wave-B async PLE coordinator (overlaps 16T FP8 PLE UFS fetch with Rollback + Layer 0).
    std::mutex pleMtx_;
    std::condition_variable pleStartCv_, pleDoneCv_;
    bool pleStop_ = false, pleHasJob_ = false, pleInFlight_ = false, pleFailed_ = false;
    u32 pleCnt_ = 0, pleIds_[8]{}, plePrevs_[8]{}, pleOlders_[8]{}, pleJobTicket_ = 0;
    float* pleDst_ = nullptr;
    u32* pleBell_ = nullptr;
    ::cann_local_lm::qwen4::LargeStackThread pleThread_;
    bool poolAlive = false, poolShutdown = false;
    ::cann_local_lm::qwen4::LargeStackThread workers[kLookaheadWorkers];
    u32 beladyWindow_ = 16u;
    u32 futureTop8_[40][16][8]{};
    u32 futureCount_[40]{};
    bool consumed = false;
    void enqueue(ExpertLayer& layer, LoadJob request);
    void enqueueBatch(ExpertLayer& layer, const LoadJob* requests, u32 n);
    bool runCpuMoeCoExecLoop(Buffers b, const Executor& exec, u32 cpuStepTag, const std::function<void()>& onLayer23);

public:
    inline static std::atomic<u64> lastDraftPmuCyc{0}, lastTargetPmuCyc{0}, lastPleWaitCyc{0}, lastCpuWaitCyc{0},
        lastLmPmuCyc{0}, lastMegaAnchorWaitCyc{0};
    inline static std::atomic<u64> lastXray24[24]{};
    inline static std::atomic<u64> lastDf2Xray[8]{};
    inline static std::atomic<u64> lastUniqTotal{0};
    inline static std::atomic<u64> lastCpuMoeUs{0}, lastCpuMoeExp{0};
    inline static std::atomic<u64> lastKidlvHits{0}, lastKidlvTotal{0};
    inline static std::atomic<u64> lastFlRefresh{0}, lastFlLazy{0}, lastFlWs{0};
    inline static std::atomic<u64> lastNgramHits{0}, lastNgramSteps{0}, lastNgramAcc{0}, lastNgramProp{0};
    inline static std::atomic<bool> asyncPleEnabled{true}, megaEnabled{true}, ngramEnabled{true};
    inline static std::atomic<u32> cpuMoePct{45}, cpuMoeWorkers{8}; // 9 cores (8 Big + 1 Mid), 45% W3 B=1 offload
    DecodeRuntime(Resident& resources, Tokens& out, bool holds);
    ~DecodeRuntime();
    Buffers buffers() const;
    static Digest hash(const void* p, u64 n);
    Digest stateDigest(u32 pos, u32 bankId) const;
    Digest policyDigest() const;
    static Digest recordDigest(const PdPersistentStateDescriptor& d, const W24PlannerSnapshot* planner);
    template <class Seed>
    bool loadSeed(const Seed& s, const Bindings& b)
    {
        if (consumed || memcmp(&r.owner, &b, sizeof(b)) || !matches(r.seedDigest, stateDigest(s.descriptor.pos, 0)) ||
            (s.manifest.id != Package::HybridV2 && s.manifest.id != Package::T57) ||
            s.evidence.compiledBytes != r.weights.length() || tokens.capacity < s.descriptor.maxGenTokens ||
            (plan && !s.planner))
            return false;
        consumed = true;
        return !plan || !memcmp(plan.get(), s.planner, sizeof(*plan));
    }
    static constexpr bool fits11GOffload(u32 C, bool overlayWorkGm = true, bool aw4Attn = false)
    {
        return Offload11GBudget::fitsBudget(C, overlayWorkGm, kOffload11GBudgetBytes, aw4Attn);
    }
    void bindPlanner(const W24PlannerSnapshot& snapshot)
    {
        require(plan && !consumed);
        if (r.w3Experts)
            require(WorkGmOverlay{}.isDecodeSafe(snapshot, r.owner.C), Error::Stale);
        *plan = snapshot;
    }
    bool acquire(void* p, u64 n) const { return Arm64Civac{}(p, n); }
    bool release(void* p, u64 n) const { return Arm64Civac{}(p, n); }
    u64 expertStride() const { return r.w3Experts ? expertBytesW3 : expertBytes; }
    bool acquireStaging(void* p, u64 n) const
    {
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        return p && !(uintptr_t(p) % 4096) && n == expertStride();
    }
    u32 beladyWindow() const { return beladyWindow_; }
    void setBeladyWindow(u32 window) { beladyWindow_ = window; }
    bool cpuMoeActive() const { return cpuMoePool_ != nullptr; }
    void setBeladyLookahead(u32 layer, const u32 (*futureTop8)[8], u32 nFuture, u32 window = 16u)
    {
        require(layer < 40u);
        beladyWindow_ = window;
        const u32 cnt = (futureTop8 && nFuture) ? std::min(nFuture, 16u) : 0u;
        futureCount_[layer] = cnt;
        if (cnt)
            memcpy(futureTop8_[layer], futureTop8, u64(cnt) * 8u * sizeof(u32));
    }
    void clearBeladyLookahead() { memset(futureCount_, 0, sizeof(futureCount_)); }
    bool readAndVerifyExpert(DirectSlab& src, u32 layer, u32 expert, void* page, bool lookahead);
    bool loadUrgentBatch(ExpertLayer& layer, const LoadJob* reqs, u32 n);
    bool deferLookaheadQuiesce() const { return true; }
    bool turboDraft() const
    {
        return Executor::turboEnabled.load(std::memory_order_relaxed) &&
               !Executor::verbose.load(std::memory_order_relaxed);
    }
    u32 nextDraftTicket()
    {
        draftTicket_ = (draftTicket_ + 1) & 0x00ffffffu;
        if (!draftTicket_)
            draftTicket_ = 1;
        return draftTicket_;
    }
    bool draftEarly() const { return !cancelled && r.draft.earlyAwake(); }
    void observeDraftCycles(int64_t cyc)
    {
        if (cyc > 0)
            lastDraftPmuCyc.fetch_add(static_cast<u64>(cyc), std::memory_order_relaxed);
        int64_t dxr[8]{};
        memcpy(dxr, r.dy.data<float>() + 18720, sizeof(dxr));
        for (u32 i = 0; i < 8; ++i) {
            if (dxr[i] > 0)
                lastDf2Xray[i].fetch_add(static_cast<u64>(dxr[i]), std::memory_order_relaxed);
        }
        const int us = static_cast<int>((cyc * 10) / 64);
        if (us >= 1000 && us <= 40000) {
            estDraftUs_ = (us < estDraftUs_) ? ((estDraftUs_ + 3 * us) / 4) : ((3 * estDraftUs_ + us) / 4);
        }
    }
    bool targetPending() const { return r.target.pending(); }
    bool waitTarget() { return !cancelled && r.target.waitIdle(); }
    void observeTargetCycles(int64_t cyc)
    {
        if (cyc > 0)
            lastTargetPmuCyc.fetch_add(static_cast<u64>(cyc), std::memory_order_relaxed);
        const int us = static_cast<int>((cyc * 10) / 64);
        if (us >= 5000 && us <= 250000) {
            estTargetUs_ = (us < estTargetUs_) ? ((estTargetUs_ + 3 * us) / 4) : ((3 * estTargetUs_ + us) / 4);
        }
    }
    bool w3Experts() const { return r.w3Experts; }
    bool aw4Attn() const { return r.aw4Attn; }
    void enableFreeLong(const freelong::Config& cfg, u32 maxPos, std::function<std::string_view(u32)> vocabCb = nullptr)
    {
        if (pagedFreeLongPipe_) {
            pagedFreeLongPipe_->shutdown();
            pagedFreeLongPipe_.reset();
        }
        nonMegaFlPrimed_ = false;
        if (!cfg.enabled) {
            freeLongActive_ = false;
            if (freeLongPipe_)
                freeLongPipe_->shutdown();
            freeLongPipe_.reset();
            return;
        }
        if (!freeLongPipe_)
            freeLongPipe_.reset(new freelong::FreeLongAsyncPipeline());
        freeLongPipe_->start(cfg, maxPos, [this](void* p, u64 n) { return release(p, n); }, std::move(vocabCb));
        freeLongActive_ = true;
    }
    void enablePagedFreeLong(const freelong::Config& cfg, const freelong::PagedKv4Pool* promptPool, u32 promptLen,
                             u32 decodeBasePos, u32 maxGenCap, std::function<std::string_view(u32)> vocabCb = nullptr)
    {
        if (freeLongPipe_) {
            freeLongPipe_->shutdown();
            freeLongPipe_.reset();
        }
        nonMegaFlPrimed_ = false;
        if (!cfg.enabled || !promptPool || promptLen <= cfg.budget) {
            freeLongActive_ = false;
            if (pagedFreeLongPipe_)
                pagedFreeLongPipe_->shutdown();
            pagedFreeLongPipe_.reset();
            return;
        }
        if (!pagedFreeLongPipe_)
            pagedFreeLongPipe_.reset(new freelong::PagedFreeLongPipeline());
        pagedFreeLongPipe_->start(
            cfg, promptPool, promptLen, decodeBasePos, maxGenCap, [this](void* p, u64 n) { return release(p, n); },
            std::move(vocabCb));
        freeLongActive_ = true;
    }
    bool freeLongActive() const
    {
        return freeLongActive_ && (freeLongPipe_ != nullptr || pagedFreeLongPipe_ != nullptr);
    }
    freelong::FreeLongAsyncPipeline* freeLongPipeline() { return freeLongPipe_.get(); }
    freelong::PagedFreeLongPipeline* pagedFreeLongPipeline() { return pagedFreeLongPipe_.get(); }
    u64 freeLongRefreshCount() const
    {
        if (pagedFreeLongPipe_)
            return pagedFreeLongPipe_->refreshCount();
        if (freeLongPipe_)
            return freeLongPipe_->refreshCount();
        return 0u;
    }
    u64 freeLongLazySkipCount() const
    {
        if (pagedFreeLongPipe_)
            return pagedFreeLongPipe_->lazySkipCount();
        if (freeLongPipe_)
            return freeLongPipe_->lazySkipCount();
        return 0u;
    }
    u32 freeLongLastWs() const
    {
        if (pagedFreeLongPipe_)
            return pagedFreeLongPipe_->lastWHist();
        if (freeLongPipe_)
            return freeLongPipe_->lastWHist();
        return 0u;
    }
    void observeAcceptedTokens(const u32* toks, u32 count)
    {
        if (!freeLongActive_ || !toks || !count)
            return;
        if (pagedFreeLongPipe_)
            pagedFreeLongPipe_->recordCommittedTokens(toks, count);
        else if (freeLongPipe_)
            freeLongPipe_->recordCommittedTokens(toks, count);
    }
    void enableNgramPreMatch(const u32* prompt, u32 promptLen)
    {
        megaNgramReady_ = false;
        if (!ngramEnabled.load(std::memory_order_relaxed) || !prompt || promptLen < 4u) {
            ngramMatcher_.reset();
            return;
        }
        if (!ngramMatcher_)
            ngramMatcher_.reset(new NgramPreMatcher());
        ngramMatcher_->init(prompt, promptLen);
    }
    bool tryNgramPreMatch(u32 anchor, u32 need, u32* outDraft, u32 eosId)
    {
        if (!ngramMatcher_)
            return false;
        return ngramMatcher_->matchWithAnchor(anchor, need, outDraft, eosId);
    }
    bool consumeMegaNgramDraft(u32 need, u32* outDraft)
    {
        if (!megaNgramReady_ || !outDraft || need == 0u || need > 7u)
            return false;
        memcpy(outDraft, megaNgramDraft_, need * sizeof(u32));
        megaNgramReady_ = false;
        return true;
    }
    void observeNgramAccepted(const u32* win, u32 E, u32 matched)
    {
        if (!ngramMatcher_)
            return;
        ngramMatcher_->observeOutcome(matched);
        if (win && E)
            ngramMatcher_->append(win, E);
    }
    u64 ngramHitSteps() const { return ngramMatcher_ ? ngramMatcher_->hitSteps() : 0ULL; }
    u64 ngramTotalSteps() const { return ngramMatcher_ ? ngramMatcher_->totalSteps() : 0ULL; }
    u64 ngramHitAccepted() const { return ngramMatcher_ ? ngramMatcher_->hitAccepted() : 0ULL; }
    u64 ngramHitProposed() const { return ngramMatcher_ ? ngramMatcher_->hitProposed() : 0ULL; }
    bool megaFused() const
    {
        return megaEnabled.load(std::memory_order_relaxed) && !plan && !hold && r.target.inputCount() == 47 &&
               r.target2 && r.target2->inputCount() == 47 && turboDraft();
    }
    bool runMegaStep(Buffers b, u32 S, u32 df2CtxLen, Package pkg, u32 lmOff, u32 eosId, u32 remainGen,
                     const u32* window, u32 pLast, u32 pOlder, u32* needOut, float*& megaYOut);
    bool runMegaDf2Only(Buffers b, u32 newCtx, u32 df2CtxLen, Package pkg, u32 lmOff, u32 need, u32 anchor,
                        float*& megaYOut);
    bool waitAllMegaIdle()
    {
        const bool ok0 = !r.target.pending() || r.target.waitIdle();
        const bool ok1 = !r.target2 || !r.target2->pending() || r.target2->waitIdle();
        return !cancelled && ok0 && ok1;
    }
    bool asyncPle() const { return asyncPleEnabled.load(std::memory_order_relaxed) && turboDraft(); }
    u32 nextPleTicket()
    {
        pleTicket_ = (pleTicket_ + 1) & 0x00ffffffu;
        if (!pleTicket_)
            pleTicket_ = 1;
        return pleTicket_;
    }
    bool embedOnlyBatch(u32 n, const u32* ids, float* h, bool replicate4 = false)
    {
        return r.inputs.embedOnlyBatch(n, ids, h, replicate4);
    }
    void startAsyncPle(u32 n, const u32* ids, const u32* prevs, const u32* olders, float* dstPle, u32 ticket,
                       u32* bellLine);
    bool waitAsyncPle();
    void observeTargetProfile(const float* y)
    {
        int64_t pmu7 = 0, bpmu3 = 0, bpmu6 = 0, bpmu7 = 0;
        memcpy(&pmu7, y + 10304 + 14, 8);
        memcpy(&bpmu3, y + 10304 + 22, 8);
        memcpy(&bpmu6, y + 10304 + 28, 8);
        memcpy(&bpmu7, y + 10304 + 30, 8);
        if (pmu7 > 0)
            lastLmPmuCyc.fetch_add(static_cast<u64>(pmu7), std::memory_order_relaxed);
        if (bpmu3 > 0 && !plan)
            lastCpuWaitCyc.fetch_add(static_cast<u64>(bpmu3), std::memory_order_relaxed);
        if (bpmu6 > 0)
            lastUniqTotal.fetch_add(static_cast<u64>(bpmu6), std::memory_order_relaxed);
        if (bpmu7 > 0 && !plan)
            lastPleWaitCyc.fetch_add(static_cast<u64>(bpmu7), std::memory_order_relaxed);
        int64_t xr[24]{};
        memcpy(xr, y + 10432, sizeof(xr));
        for (u32 i = 0; i < 24; ++i) {
            if (xr[i] > 0)
                lastXray24[i].fetch_add(static_cast<u64>(xr[i]), std::memory_order_relaxed);
        }
    }
    void armTargetWhileRunning(std::function<void()> fn) { targetWhileRunning_ = std::move(fn); }
    void armAnchorEmbed(u32 id, u32 prev, u32 older, float* dstH, float* dstPle)
    {
        hasStagedAnchor_ = true;
        stagedId_ = id;
        stagedPrev_ = prev;
        stagedOlder_ = older;
        stagedDstH_ = dstH;
        stagedDstPle_ = dstPle;
    }
    uint8_t* bank(u32 l) const
    {
        require(l <= 40);
        return r.banks[l]->data();
    }
    u64 bankSize(u32 l) const
    {
        require(l <= 40);
        return r.banks[l]->length();
    }
    bool nonCached(u32 l) const { return l < 40 && r.banks[l]->manualCacheBound(); }
    DirectSlab& experts()
    {
        require(r.slab);
        return *r.slab;
    }
    u32 prefixOlder() const
    {
        require(r.prefixOlder < vocab);
        return r.prefixOlder;
    }
    bool embed(u32 id, u32 prev, u32 older, float* h, float* e) { return r.inputs.embed(id, prev, older, h, e); }
    bool embedBatch(u32 n, const u32* ids, const u32* prevs, const u32* olders, float* h, float* e,
                    bool replicate4 = false)
    {
        return r.inputs.embedBatch(n, ids, prevs, olders, h, e, replicate4);
    }
    bool draftInput(u32 id, u32 n, float* dst) { return r.inputs.draftInput(id, n, dst); }
    bool select(float* y, u32 n, u32 id, u32* out) { return r.inputs.select(y, n, id, out); }
    void setTentatives(u32 m)
    {
        require(m <= 7);
        tentative = m;
    }
    void arm()
    {
        deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds((plan && r.w3Experts) ? 900 : 400);
    }
    bool draft(Buffers b);
    bool waitDraft() const { return !cancelled && r.draft.waitIdle(); }
    bool target(Buffers b)
    {
        require(!plan);
        return runTarget(b);
    }
    bool runTarget(Buffers b);
    bool route(Control tx, const float* scores, u32 rows, Route& out, ExpertLayer& layer, u64 seq);
    bool loadDone(LoadJob job);
    bool inTime() const { return !cancelled && std::chrono::steady_clock::now() < deadline; }
    void cancelLoads() { cancelled = true; }
    void quarantine(u64 generation)
    {
        cancelled = true;
        quiesce();
        require(generation == r.owner.generation);
    }
    bool quiesce();
    void deliverAnchor(u32 tok)
    {
        require(tok < vocab && tokens.anchor == UINT32_MAX);
        tokens.anchor = tok;
    }
    void deliver(u32 tok)
    {
        require(tok < vocab && tokens.count < tokens.capacity);
        tokens.data[tokens.count++] = tok;
    }
};
#endif
} // namespace dec70::ohos
