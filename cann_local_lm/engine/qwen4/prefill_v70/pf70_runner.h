#pragma once
// Clean-slate v70 Tri-IP Prefill Producer:
//   - NPU Cube (OMC 1..6) via dedicated pinned CPU 19 RunSync thread (avoids RunAsync >22 IPC cliff)
//   - 12T SMT-aware pinned Taishan CPU ([18,16,14,12,2,0,10,8,6,4,19,17]) for GDN Body + CSR Route/Pack
//   - Maleoon 916 OpenCL GPU (zero-__local, zero-KHR 0x2067 ION) for MoE Fold + Post-FFN & Mid-Layer Norm/A8/XN
// Strictly isolated from decode_v70; publishes neutral PdPersistentStateDescriptor + optional PdW24PlannerSeal.
#include "../common_v70/qwen4_thread.h"
#include "../common_v70/v70_kv4_store.h"
#include "pf70_cpu_csr_pack.h"
#include "pf70_cpu_gdn.h"
#include "pf70_cpu_qsa.h"
#include "pf70_cpu_moe.h"
#include "pf70_m6_host_ref.h"
#include "pf70_hc_ap_host_ref.h"
#include "pf70_gdn_host_ref.h"
#include "pf70_qsa_host_ref.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace pf70 {

struct alignas(64) M6Command {
    u32 version, generation, nonce, layer, start, valid, padded, capacity;
    u32 opt0, opt1, opt2, reserved[5];
    void checkBase() const
    {
        require(version == 13 && generation && nonce && valid && valid <= padded && padded <= 4096);
        for (u32 z : reserved)
            require(!z);
    }
};

struct alignas(64) M6Result {
    u32 echo[8];
    u64 enter, exit, ticks;
    u32 error, reserved, calls[16];
    float health[64];
    void poison(u32 nonce)
    {
        u32 word = ~nonce;
        for (u32 i = 0; i < 16; ++i)
            std::memcpy(reinterpret_cast<uint8_t*>(this) + 4 * i, &word, 4);
    }
    bool matches(const M6Command& cmd, u32 expectedCalls) const
    {
        const u32 exp[8] = {13, cmd.generation, cmd.nonce, cmd.layer, cmd.start, cmd.valid, cmd.padded, cmd.capacity};
        if (!expectedCalls || std::memcmp(echo, exp, sizeof(exp)) || exit <= enter || ticks != exit - enter || error ||
            reserved)
            return false;
        for (u32 c : calls)
            if (c != expectedCalls)
                return false;
        for (float h : health)
            if (h != 0.f)
                return false;
        return true;
    }
};

struct alignas(64) QsaResult {
    float health[64];
    u32 stageTicks[4][8];
    u32 echo[8];
    u64 enter, exit, ticks;
    u32 error, reserved, calls[16];
    void poison(u32 nonce)
    {
        u32 word = ~nonce;
        for (u32 i = 0; i < 16; ++i)
            std::memcpy(reinterpret_cast<uint8_t*>(this) + 384 + 4 * i, &word, 4);
    }
    bool matches(const qsa_ref::Command& cmd, u32 expectedCalls) const
    {
        const u32 padded = (cmd.valid + 127) & ~127u;
        const u32 exp[8] = {13, cmd.generation, cmd.nonce, cmd.layer, cmd.start, cmd.valid, padded, cmd.capacity};
        if (!expectedCalls || std::memcmp(echo, exp, sizeof(exp)) || exit <= enter || ticks != exit - enter || error ||
            reserved)
            return false;
        for (u32 c : calls)
            if (c != expectedCalls)
                return false;
        for (float h : health)
            if (h != 0.f)
                return false;
        return true;
    }
};

static_assert(sizeof(M6Command) == 64 && sizeof(M6Result) == 384 && sizeof(QsaResult) == 512);

struct StageAttribution {
    double embedMs = 0, pleGatherMs = 0;
    double hcApWallMs = 0, hcApKernelMs = 0;
    double gdnCpuBodyMs = 0, gdnAoWallMs = 0, gdnAoKernelMs = 0;
    double qsaAoWallMs = 0, qsaAoKernelMs = 0;
    double kv4IngestMs = 0, kv4ScoreMs = 0, kv4AttnMs = 0;
    double postMidGpuMs = 0;
    double ffnFrontWallMs = 0, ffnFrontKernelMs = 0;
    double ffnFrontRouterWallMs = 0, ffnFrontRouterKernelMs = 0;
    double sharedNpuWallMs = 0, sharedNpuKernelMs = 0;
    double sharedCpuMs = 0;
    double csrRoutePlanMs = 0, csrPackOnlyMs = 0;
    double csrRoutePackMs = 0, w24ReloadMs = 0, w24ReloadOverlapWaitMs = 0;
    double ffnRoutedWallMs = 0, ffnRoutedKernelMs = 0;
    double csrFoldMs = 0, postGpuMs = 0;
    double tailCpuMs = 0;
    double df2CtxWallMs = 0, df2CtxKernelMs = 0;
    double outHcLmWallMs = 0, outHcLmKernelMs = 0;
    double w24ReconcileMs = 0, totalMs = 0;
    u32 macroChunks = 0, routedWindows = 0, w24WaveLoads = 0, w24ReconcileLoads = 0;
    u32 tailExpertsCpu = 0, tailAssignsCpu = 0, routedExpertsNpu = 0, routedPaddedNpu = 0;
};

struct ProducedPrefill {
    PdPersistentStateDescriptor descriptor{};
    csr::PdW24PlannerSeal planner{};
    bool hasPlanner = false;
    u32 fullPromptLen = 0u;
    u32 decodeCtxLen = 0u;
    StageAttribution stats{};
};

struct FusedPostArgs {
    const float* hostBlock = nullptr;
    bool initFromSharedDma = false;
    uint8_t* routedArena = nullptr;
    u32 lastPar = 0u;
    u32 lastCutReal = 0u;
    u32 lastCutPadded = 0u;
    const void* lastFoldTbl = nullptr;
    const uint16_t* lastOutHostOverride = nullptr;
    bool bulkInvLastOut = true;
    const uint16_t* tailOut = nullptr;
    const void* tailHits = nullptr;
    const u32* tailHitCnt = nullptr;
    u32 tokBase = 0u;
};

// Host transport callbacks implemented by the OHOS NNRT + Maleoon OpenCL harness.
// All Tri-IP acceleration hooks at the bottom are optional (default nullptr = safe legacy fallback).
struct PrefillCallbacks {
    void* ctx = nullptr;
    void (*loadEmbeddings)(void* ctx, const u32* ids, u32 valid, float* dstH8192) = nullptr;
    void (*gatherPle)(void* ctx, const u32* ids, u32 origin, u32 valid, float* dstPle2048) = nullptr;
    void (*syncWork)(void* ctx, size_t off, size_t len, bool acquire) = nullptr;
    void (*syncState)(void* ctx, size_t off, size_t len, bool acquire) = nullptr;
    double (*invokeHcAp)(void* ctx, const hc::Command& cmd, double& kernelMs) = nullptr;
    double (*invokeGdnAo)(void* ctx, const oracle::Command& cmd, double& kernelMs) = nullptr;
    double (*invokeQsaAo)(void* ctx, const qsa_ref::Command& cmd, double& kernelMs) = nullptr;
    double (*invokeFfnMoe)(void* ctx, const M6Command& cmd, double& kernelMs) = nullptr;
    double (*invokePostCl)(void* ctx, u32 layer, u32 valid) = nullptr;
    double (*invokeDf2Ctx)(void* ctx, const M6Command& cmd, double& kernelMs) = nullptr;
    double (*invokeOutHcLm)(void* ctx, const M6Command& cmd, double& kernelMs) = nullptr;
    double (*reloadW24)(void* ctx, u32 layer, const csr::Reload* loads, u32 count) = nullptr;

    // Optional Tri-IP Fast Hooks (wire in m6_e2e/runner.cpp for 1,000+ tok/s):
    // 1. Return read-only host pointer to banks[layer].data() to enable 12T CPU GDN Body
    //    overlapped with NPU AO-only Cube (cmd.reserved[0] = 1 or 3, cmd.reserved[1] = rowOff).
    const uint8_t* (*getLayerBank)(void* ctx, u32 layer) = nullptr;
    // 2. Run Maleoon 916 zero-KHR pf70_post_v2 right after AO (AO written to 192 MiB,
    //    call runPostV2Direct(..., blockMiB=192u) with FFN input norm -> H += gInj*AO +
    //    4xRMSNorm + A8_8K + XN_F16), letting pf70_ffn_moe front skip prepare() via opt1=1.
    double (*invokePostMidCl)(void* ctx, u32 layer, u32 valid) = nullptr;
    // 3. Non-blocking OpenCL enqueue of pf70_fold_window(work, parity, valid) directly over
    //    0x2067 DMA-BUF (overlapped with NPU executing the next routed window parity^1).
    double (*enqueueFoldCl)(void* ctx, u32 parity, u32 valid) = nullptr;
    // 4. Enqueue pf70_post_v2(work, nextNorm[layer+1], fused, valid) in the same OpenCL queue
    //    after all async folds and clFinish once (replaces csr::Fold + invokePostCl).
    double (*finishPostCl)(void* ctx, u32 layer, u32 valid) = nullptr;
    // 4b. Wave-5e Zero-OpenCL CPU Post reading cached hostBlock directly (skips 32 MiB Block DMA-BUF civac).
    double (*finishPostFromHost)(void* ctx, u32 layer, u32 valid, const float* hostBlock) = nullptr;
    // 5. Optional True 3-IP Maleoon 916 GPU GDN Body hooks (groups [gLo..gLo+kGpuG) in parallel
    //    with NPU [0..gLo)+AO and 12T CPU [gLo+kGpuG..8) -> 46.2 ms/4K @ split=(2,2,4) step=2048!).
    void (*prepareGdnGpuCl)(void* ctx, u32 gLo, u32 kGpuG, u32 origin, u32 layer, u32 capacity,
                            const uint8_t* layerBank, const uint8_t* pdState) = nullptr;
    void (*enqueueGdnGpuCl)(void* ctx, u32 gLo, u32 kGpuG, u32 curStart, u32 sValid, u32 globalOrigin) = nullptr;
    void (*finishGdnGpuCl)(void* ctx) = nullptr;
    void (*readbackGdnGpuCl)(void* ctx, u32 gLo, u32 kGpuG, u32 layer, uint8_t* pdState) = nullptr;
    // 6. Wave-7F GDN head-group pipelined projectAP sub-dispatch, W3_G128_MTAIL trunk stride, and FlexAda AW4_B128
    // Attention flag.
    bool enableHcApSplit = false;
    bool w3Trunk = false;
    bool aw4Attn = false;
    u32 gdnNpuGroups = 2u;
    u32 gdnGpuGroups = 2u;
    // 7. Wave-3 True 3-IP QSA GPU hooks & 1-pass 3-IP post248 mid-layer hook (when AO written to 248 MiB).
    void (*enqueueQsaGpuCl)(void* ctx, u32 layer, u32 start, u32 mLo, u32 mHi, bool sparse) = nullptr;
    void (*finishQsaGpuCl)(void* ctx) = nullptr;
    double (*invokePostMid248)(void* ctx, u32 layer, u32 valid) = nullptr;
    void (*drainFoldCl)(void* ctx) = nullptr;
    bool enableCpuSharedFfn = false;
    bool enableAsyncSharedFfn = false;
    bool deferCh0SharedLM2 = false;
    bool fuseCh0FrontLM2 = false;
    bool enableCpuTailLM2 = false;
    u32 cpuTailMinValid = 2048u;
    csr::RouteTrunc routeTrunc{};
    u32 routeTruncMinValid = 0u;
    u32 cpuTailMax = 0u;
    u32 cpuTailMaxAssigns = 4096u;
    u32 cpuTailMaxLM2 = 0u;
    u32 cpuTailMaxAssignsLM2 = 1200u;
    bool enableLayerMajor2 = true;
    uint8_t* workArena2 = nullptr;
    void (*setWorkSlot)(void* ctx, u32 slot) = nullptr;
    double (*invokePostMid248Slot)(void* ctx, u32 slot, u32 layer, u32 valid) = nullptr;
    double (*finishPostFromHostSlot)(void* ctx, u32 slot, u32 layer, u32 valid, const float* hostBlock) = nullptr;
    void (*copyLastOutToHost)(void* ctx, uint8_t* routedArena, u32 lastPar, u32 lastCutReal, u32 lastCutPadded,
                              uint16_t* dstHostU16) = nullptr;
    double (*finishPostFusedSlot)(void* ctx, u32 slot, u32 layer, u32 valid, const FusedPostArgs& args) = nullptr;
    // 8. Optional FreeLong B=8 zero-AR-seed Prefill->Decode handoff capture hooks (default nullptr = 0 overhead).
    void (*onPrefillTapChunk)(void* ctx, u32 slot, u32 layer, u32 origin, u32 valid, u32 nPf,
                              const uint8_t* workArena) = nullptr;
    void (*onPrefillL23Scores)(void* ctx, u32 slot, u32 origin, u32 valid, u32 nPf, const uint8_t* workArena,
                               const uint8_t* pdState) = nullptr;
    // 9. Optional 256K QSA KV4 Context Store (default nullptr -> 0-bit-diff untouched 18K FP16 path).
    v70kv4::Kv4ContextStore256K* kv4Store = nullptr;
    // 10. Optional Zero-IO W24 Post-Prefill Direct Seal for 100% lossless W3 offload (skip redundant SSD reconcile).
    bool skipW24Reconcile = false;
    // 11. Optional async W24 SSD slot-streaming callbacks (default nullptr -> sync reloadW24 fallback).
    void (*beginReloadW24Async)(void* ctx, u32 layer) = nullptr;
    void (*submitReloadW24Async)(void* ctx, u32 layer, const csr::Reload* loads, u32 count) = nullptr;
    double (*waitReloadW24Mask)(void* ctx, const u64 needMask[4]) = nullptr;
    double (*waitReloadW24Async)(void* ctx) = nullptr;
};

// Dedicated pinned Prime-core (CPU 19) lock-free atomic NPU RunSync dispatch thread
// (obeys KirinX90 Pitfall #8: never call >22 native OH_NNExecutor_RunAsync; eliminates
// the 1.1-6.6 ms CFS/futex wakeup serialization exposed by Stage P0 across all 7 overlap zones).
class NpuSyncWorker {
    using Clock = std::chrono::steady_clock;
    ::cann_local_lm::qwen4::LargeStackThread th;
    std::mutex parkMtx;
    std::condition_variable parkCv;
    std::function<void()> fn;
    std::exception_ptr err;
    alignas(64) std::atomic<u64> goSeq{0};
    alignas(64) std::atomic<u64> doneSeq{0};
    alignas(64) std::atomic<bool> parked{true};
    alignas(64) std::atomic<bool> stop{false};
    alignas(64) std::atomic<int> sleeping{0};
    u64 expectedSeq = 0;
    Clock::time_point tLaunch_{};
    Clock::time_point tWake_{};
    Clock::time_point tEnd_{};

public:
    struct Stats {
        u64 calls = 0;
        double launch2wakeMs = 0.0;
        double taskMs = 0.0;
        double waitWakeMs = 0.0;
        double cpuSpillMs = 0.0;
        int workerCpu = -1;
    };
    Stats stats{};

    void resetStats() noexcept { stats = Stats{}; }

    NpuSyncWorker()
    {
        th = ::cann_local_lm::qwen4::LargeStackThread([this]() {
            csr::pinThreadCpu(19);
            u64 seen = 0;
            for (;;) {
                for (;;) {
                    if (stop.load(std::memory_order_acquire))
                        return;
                    const u64 cur = goSeq.load(std::memory_order_acquire);
                    if (cur != seen) {
                        seen = cur;
                        break;
                    }
                    if (parked.load(std::memory_order_acquire)) {
                        sleeping.fetch_add(1, std::memory_order_seq_cst);
                        {
                            std::unique_lock<std::mutex> lk(parkMtx);
                            parkCv.wait(lk, [&] {
                                return stop.load(std::memory_order_acquire) ||
                                       !parked.load(std::memory_order_acquire) ||
                                       goSeq.load(std::memory_order_seq_cst) != seen;
                            });
                        }
                        sleeping.fetch_sub(1, std::memory_order_seq_cst);
                    } else {
                        for (int k = 0; k < 4; ++k)
                            csr::spinYield();
                    }
                }
                if (stop.load(std::memory_order_acquire))
                    return;
                tWake_ = Clock::now();
#if defined(__linux__) || defined(__OHOS__)
                stats.workerCpu = sched_getcpu();
#endif
                auto task = std::move(fn);
                std::exception_ptr e = nullptr;
                try {
                    task();
                } catch (...) {
                    e = std::current_exception();
                }
                tEnd_ = Clock::now();
                err = e;
                doneSeq.store(seen, std::memory_order_release);
            }
        });
    }
    ~NpuSyncWorker()
    {
        {
            std::lock_guard<std::mutex> lk(parkMtx);
            parked.store(false, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            goSeq.fetch_add(1, std::memory_order_seq_cst);
        }
        parkCv.notify_all();
        if (th.joinable())
            th.join();
    }
    void park() noexcept { parked.store(true, std::memory_order_release); }
    template <class Fn>
    void launch(Fn&& f)
    {
        require(doneSeq.load(std::memory_order_acquire) == expectedSeq);
        fn = std::forward<Fn>(f);
        err = nullptr;
        tLaunch_ = Clock::now();
        parked.store(false, std::memory_order_release);
        ++expectedSeq;
        goSeq.store(expectedSeq, std::memory_order_seq_cst);
        if (sleeping.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(parkMtx);
            parkCv.notify_all();
        }
    }
    void wait()
    {
        const auto tWaitStart = Clock::now();
        while (doneSeq.load(std::memory_order_acquire) != expectedSeq) {
            csr::spinYield();
        }
        const auto tWaitDone = Clock::now();
        ++stats.calls;
        stats.launch2wakeMs += std::chrono::duration<double, std::milli>(tWake_ - tLaunch_).count();
        stats.taskMs += std::chrono::duration<double, std::milli>(tEnd_ - tWake_).count();
        if (tWaitStart > tEnd_) {
            stats.cpuSpillMs += std::chrono::duration<double, std::milli>(tWaitStart - tEnd_).count();
            stats.waitWakeMs += std::chrono::duration<double, std::milli>(tWaitDone - tWaitStart).count();
        } else {
            stats.waitWakeMs += std::chrono::duration<double, std::milli>(tWaitDone - tEnd_).count();
        }
        if (err) {
            auto e = err;
            err = nullptr;
            std::rethrow_exception(e);
        }
    }
};

class PrefillProducer {
#if (defined(__OHOS__) && defined(__aarch64__)) || defined(PF70_ENABLE_DOORBELL_TEST)
    static constexpr bool kEnablePersistentDoorbells = true;
#else
    static constexpr bool kEnablePersistentDoorbells = false;
#endif
    csr::Cpu12 cpu12;
    NpuSyncWorker npuThread;
    gdn_cpu::HostWorkspace gdnWs[2];
    std::vector<csr::GpuFoldEntry> stagedFoldTbl;
    std::vector<csr::GpuFoldEntry> hostFoldTbl[3];
    std::vector<u32> foldCountsScratch;
    std::vector<float> hostBlockBuf;
    std::vector<uint16_t> lastOutHostBuf;
    std::vector<int8_t> sharedA2Row;
    std::vector<float> sharedStageBuf;
    std::vector<csr::Top8> top8Scratch;
    csr::Csr fullCsrScratch;
    csr::Csr npuCsrScratch;
    moe_cpu::TailPlan tailPlan;
    std::vector<u32> tailExpertsScratch;
    qsa_cpu::HostPanelStaging qsaStaging;
    qsa_cpu::Kv4GatheredPlan kv4Plan;

    struct ExecuteContext {
        const pd70::Bindings& owner;
        const u32* prompt;
        bool sparse;
        u32 macroCap;
        u32 df2Cap;
        uint8_t* pdState;
        uint8_t* workArena;
        const PrefillCallbacks& cb;
        std::vector<csr::Top8>* outRoutes;
        bool isW24;
        u32 C;
        bool useCpuGdn;
        bool useMidGpu;
        bool useGpuFold;
        bool useHostFold;
        bool full;
        u32 nPf;
        StageAttribution& st;
        std::vector<csr::Slots>& liveSlots;
        std::vector<csr::W24ExactLayer>& w24Logical;
        u32 gen;
        u32& nonce;
        std::vector<float>& pleHost;
    };

#include "pf70_runner_layer_major2.inl"
#include "pf70_runner_lm2_exact4k.inl"
#include "pf70_runner_chunk_major.inl"
public:
    csr::Cpu12& pool() noexcept { return cpu12; }
    NpuSyncWorker& npuWorker() noexcept { return npuThread; }
    const NpuSyncWorker& npuWorker() const noexcept { return npuThread; }

    ProducedPrefill execute(const pd70::Bindings& owner, const u32* prompt, u32 L, pd70::Terminal mode, bool sparse,
                            u32 macroCap, u32 df2Cap, u32 lmTileCount, uint8_t* pdState, uint8_t* workArena,
                            const PrefillCallbacks& cb, std::vector<csr::Top8>* outRoutes = nullptr)
    {
        using Clock = std::chrono::steady_clock;
        npuThread.resetStats();
        struct ScopedPoolPark {
            csr::Cpu12& p;
            NpuSyncWorker& nw;
            ~ScopedPoolPark()
            {
                nw.park();
                p.park();
            }
        } parkOnExit{cpu12, npuThread};
        if (outRoutes)
            outRoutes->assign(size_t(40) * (mode == pd70::PF_FULL_L ? L : (L - 1)), csr::Top8{});
        const auto tStart = Clock::now();
        const bool useKv4 = (cb.kv4Store != nullptr);
        const u32 maxPromptLen = useKv4 ? v70kv4::Kv4ContextStore256K::kMaxPrompt256K : 18424u;
        require(prompt && L >= 1 && L <= maxPromptLen && pdState && workArena);
        require(macroCap == 128 || macroCap == 256 || macroCap == 512 || macroCap == 1024 || macroCap == 2048 ||
                macroCap == 4096);
        require(df2Cap == 128 || df2Cap == 256 || df2Cap == 512 || df2Cap == 1024 || df2Cap == 2048);
        require(lmTileCount == 970 || lmTileCount == 485 || lmTileCount == 256 || lmTileCount == 128);
        const bool isW24 = (owner.board == pd70::Board::W24);
        const u32 C = owner.C;
        require(pd70::capacityFor(owner.board, C, cb.w3Trunk));

        const bool useCpuGdn = (cb.getLayerBank != nullptr);
        const bool useMidGpu = (cb.invokePostMidCl != nullptr);
        const bool useGpuFold = (cb.enqueueFoldCl != nullptr && cb.finishPostCl != nullptr);
        const bool useHostFold = (!useGpuFold && cb.finishPostFromHost != nullptr);

        const bool full = (mode == pd70::PF_FULL_L);
        const u32 nPf = full ? L : (L - 1);
        const u32 eos = 248044;

        ProducedPrefill out{};
        auto& st = out.stats;

        std::vector<csr::Slots> liveSlots(40, csr::initial(C, cb.w3Trunk));
        std::vector<csr::W24ExactLayer> w24Logical;
        if (isW24) {
            w24Logical.reserve(40);
            for (u32 l = 0; l < 40; ++l)
                w24Logical.emplace_back(C, cb.w3Trunk);
        }

        const u32 gen = u32(owner.generation ? owner.generation : 1u);
        u32 nonce = 0;
        if (useKv4)
            cb.kv4Store->resetPerfStats();
        const bool canDualArena = (cb.enableLayerMajor2 && !isW24 && useHostFold && !cb.enableCpuSharedFfn &&
                                   cb.workArena2 != nullptr && cb.setWorkSlot != nullptr &&
                                   cb.finishPostFromHostSlot != nullptr && macroCap == 4096u);
        const bool useLayerMajor2 = !useKv4 && canDualArena && (nPf > 4096u && nPf <= 8192u);
        const bool useLayerMajor2Exact4K = canDualArena && (useKv4 ? (nPf > 4096u) : (nPf > 8192u)) &&
                                           ((nPf % 8192u) == 0u || (nPf % 8192u) >= 2048u) &&
                                           (cb.invokePostMid248Slot != nullptr) &&
                                           (cb.finishPostFusedSlot != nullptr) && (cb.enqueueQsaGpuCl == nullptr) &&
                                           (cb.cpuTailMax == 0u);
        struct ResetWorkSlot {
            const PrefillCallbacks& cb;
            ~ResetWorkSlot()
            {
                if (cb.setWorkSlot)
                    cb.setWorkSlot(cb.ctx, 0u);
            }
        } resetSlotOnExit{cb};

        const size_t maxBufTok = useLayerMajor2 ? size_t(nPf) : (useLayerMajor2Exact4K ? 8192ULL : size_t(macroCap));
        std::vector<float> pleHost(maxBufTok * 2048ULL);
        if (useGpuFold) {
            stagedFoldTbl.resize(size_t(macroCap) * 8);
            foldCountsScratch.resize(macroCap);
        } else if (useHostFold) {
            for (u32 s = 0; s < 3u; ++s)
                hostFoldTbl[s].resize(maxBufTok * 8ULL);
            foldCountsScratch.resize(maxBufTok);
            hostBlockBuf.resize(maxBufTok * 2048ULL);
            if (useLayerMajor2 && cb.finishPostFusedSlot != nullptr && cb.copyLastOutToHost != nullptr) {
                lastOutHostBuf.resize(4096ULL * 2048ULL);
            }
        }

        ExecuteContext rc{owner,     prompt, sparse,    macroCap,   df2Cap,    pdState,    workArena,   cb,
                          outRoutes, isW24,  C,         useCpuGdn,  useMidGpu, useGpuFold, useHostFold, full,
                          nPf,       st,     liveSlots, w24Logical, gen,       nonce,      pleHost};
        if (useLayerMajor2) {
            executeLayerMajor2(rc);
        } else if (useLayerMajor2Exact4K) {
            u32 pairOrigin = 0u;
            while (nPf - pairOrigin > 4096u) {
                const u32 pairValid = std::min<u32>(8192u, nPf - pairOrigin);
                const bool isFinalPass = (pairOrigin + pairValid == nPf);
                executeLayerMajor2Exact4KPass(rc, pairOrigin, pairValid, isFinalPass);
                pairOrigin += pairValid;
            }
            if (pairOrigin < nPf) {
                executeChunkMajor(rc, pairOrigin);
            }
        } else {
            executeChunkMajor(rc, 0u);
        }

        // 5. OMC 6: pf70_outhc_lm (PF_FULL_L terminal OutHC + 248,320-vocab LM head + device argmax)
        u32 anchorTok = UINT32_MAX;
        if (full) {
            for (u32 tile = 0; tile < 970; tile += lmTileCount) {
                const u32 cnt = std::min(lmTileCount, 970 - tile);
                M6Command lCmd{13, gen, ++nonce, 40, tile, 1, 64, C, tile == 0 ? 1u : 0u, cnt, 2, {}};
                double kms = 0;
                st.outHcLmWallMs += cb.invokeOutHcLm(cb.ctx, lCmd, kms);
                st.outHcLmKernelMs += kms;
            }
            cb.syncWork(cb.ctx, 249ULL * MiB, 64, true);
            std::memcpy(&anchorTok, workArena + 249ULL * MiB, 4);
            require(anchorTok < pd70::vocab);
        }

        // 5b. Restore base RoPE [0..18431] and materialize Decode handoff window into pd_state when kv4Store is active
        u32 decodeCtxLen = nPf;
        if (useKv4) {
            const auto& kps = cb.kv4Store->perfStats();
            st.kv4IngestMs = kps.ingestMs;
            st.kv4ScoreMs = kps.scoreMs;
            st.kv4AttnMs = kps.attnMs;
            cb.kv4Store->materializeDecodeHandoff(
                reinterpret_cast<u32*>(pdState), nPf, decodeCtxLen, sparse,
                [&](uint32_t count, const std::function<void(uint32_t, uint32_t)>& fn) {
                    cpu12.parallelForTop(count, 1u, 8u, fn);
                });
            cb.syncState(cb.ctx, pd70::bytes(pd70::ropeCos).n, pd70::pdMap[17].end() - pd70::bytes(pd70::ropeCos).n,
                         false);
            for (u32 qi = 0u; qi < 10u; ++qi) {
                if (decodeCtxLen > 0u) {
                    cb.syncState(cb.ctx, pd70::bytes(pd70::kv(qi, false, 0u)).n, size_t(decodeCtxLen) * 1024ULL, false);
                    cb.syncState(cb.ctx, pd70::bytes(pd70::kv(qi, true, 0u)).n, size_t(decodeCtxLen) * 1024ULL, false);
                }
                if (sparse && decodeCtxLen >= 4u) {
                    cb.syncState(cb.ctx, pd70::bytes(pd70::blockKey(qi, 0u, decodeCtxLen)).n,
                                 size_t(decodeCtxLen / 4u) * 256ULL, false);
                }
            }
        }

        // 6. W24 post-Prefill exact logical-to-physical slot reconciliation & PdW24PlannerSeal
        if (isW24) {
            auto tr0 = Clock::now();
            std::vector<csr::ConfirmedBank> confirmed(40);
            for (u32 l = 0; l < 40; ++l) {
                if (cb.w3Trunk && cb.skipW24Reconcile) {
                    w24Logical[l].syncPhysicalSlots(liveSlots[l]);
                }
                auto diff = w24Logical[l].reconcile(liveSlots[l]);
                if (!diff.empty()) {
                    st.w24ReloadMs += cb.reloadW24(cb.ctx, l, diff.data(), u32(diff.size()));
                    st.w24ReconcileLoads += u32(diff.size());
                    for (const auto& j : diff)
                        liveSlots[l][j.slot] = int32_t(j.expert);
                }
                confirmed[l] = {liveSlots[l], true, true, false, 0, 0, 0};
            }
            if (useKv4 && nPf > decodeCtxLen) {
                for (u32 l = 0; l < 40; ++l)
                    w24Logical[l].rebaseForDecodeWindow(decodeCtxLen);
            }
            out.planner = csr::seal(w24Logical, confirmed, C, decodeCtxLen, owner.policy, cb.w3Trunk);
            out.hasPlanner = true;
            st.w24ReconcileMs = std::chrono::duration<double, std::milli>(Clock::now() - tr0).count();
        }

        // 7. Build neutral PdPersistentStateDescriptor
        out.fullPromptLen = L;
        out.decodeCtxLen = decodeCtxLen;
        auto& d = out.descriptor;
        d.owner = owner;
        d.magic = pd70::sealMagic;
        d.abiVersion = pd70::version;
        d.plannerBytes = isW24 ? sizeof(pd70::W24PlannerSnapshot) : 0;
        d.recordBytes = sizeof(d) + d.plannerBytes;
        d.stateWords = pd70::pdWords.n;
        d.draftWords = 4194304;
        d.contextCapacity = pd70::maxCtx;
        d.L = useKv4 ? (full ? decodeCtxLen : (decodeCtxLen + 1u)) : L;
        d.maxGenTokens = 128;
        d.pos = d.ctxLen = d.validKv = decodeCtxLen;
        d.sparse = sparse ? 1u : 0u;
        d.validBlocks = sparse ? (decodeCtxLen / 4) : 0u;
        d.gdnBank = 0;
        d.lastId = prompt[L - 1];
        d.olderId = (L > 1) ? prompt[L - 2] : eos;
        d.previousEos = (d.lastId == eos) ? 1u : 0u;
        d.eosId = eos;
        d.anchorTok = anchorTok;
        d.complete = 1u;
        d.terminalMode = mode;
        require(pd70::validDescriptor(d, owner, isW24 ? &out.planner : nullptr, d.recordBytes, cb.w3Trunk));

        st.totalMs = std::chrono::duration<double, std::milli>(Clock::now() - tStart).count();
        return out;
    }
};

} // namespace pf70
