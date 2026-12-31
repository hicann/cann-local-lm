#pragma once
// ============================================================================
// Track A2: Inference-Mainline -> KirinX90 Offload IO Transfer
//   Ported from edgemoe commits 888247f8 (cnt==1 single-lane fastpath),
//   3608ec32 (non-blocking kSlotPending two-phase slot lease), and
//   V4_nvme_urgent_dlv_yield (atomic urgent_in_flight yield gate).
//
// Guarantees:
//   1) Strict O_DIRECT cold-storage reads via per-worker 4KB-aligned anonymous
//      posix_memalign(4096) staging buffers -> memcpy -> ION dst + dc civac.
//      CRITICAL HMFS VM_PFNMAP RULE (discovered on HongMeng Kernel 1.13.0):
//      Passing ION dma-buf (OH_NNTensor VM_PFNMAP) addresses directly to
//      O_DIRECT pread() causes hmfs to silently fall back to buffered PageCache
//      (mincore jumps to ~87%, procIoMB=0)! Staging through an anonymous 4KB-
//      aligned buffer guarantees mincore() ~= 0% and expMB == procIoMB.
//   2) cnt == 1 urgent fastpath: executes directly on caller thread using
//      pre-allocated lane-0 staging buffer (ZERO mutex/CV wakeup, ZERO malloc).
//   3) Non-blocking kSlotPending: background DLV prefetch transitions
//      victim slot Free/Ready -> Pending under brief lock, drops lock during
//      chunked O_DIRECT pread (512 KiB chunks via dedicated BG staging buffer),
//      copies into ION + dc civac, and publishes Ready atomically.
//      Eviction NEVER evicts kPending or active-token pinned slots.
//   4) Atomic urgent_in_flight yield gate: background prefetch checks
//      urgent_in_flight between 512 KiB chunks and parks immediately while
//      Urgent is reading, eliminating UFS/NVMe Head-of-Line (HoL) contention.
// ============================================================================

#include <errno.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#include <sched.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

namespace q4mip {

// NPU/GPU write -> CPU read over WB-cached OH_NNTensor ION DMA-BUF:
// Clean + Invalidate CPU L1/L2/L3 lines (dc civac + dsb sy + isb to prevent
// ARMv8 out-of-order speculative load hits before dc civac retires!).
static inline void KirinIoCivacRange(const void* ptr, size_t bytes)
{
#if defined(__aarch64__) && !defined(KIRIN_HOST_TEST_NO_CIVAC)
    uintptr_t p = reinterpret_cast<uintptr_t>(ptr) & ~63ULL;
    uintptr_t end = reinterpret_cast<uintptr_t>(ptr) + bytes;
    for (; p < end; p += 64ULL) {
        asm volatile("dc civac, %0" ::"r"(p) : "memory");
    }
    asm volatile("dsb sy\n\tisb" ::: "memory");
#else
    (void)ptr;
    (void)bytes;
#endif
}

// CPU write -> NPU/GPU read over WB-cached OH_NNTensor ION DMA-BUF:
// Clean dirty CPU L1/L2 lines to PoC/DRAM (dc cvac + dsb sy) without evicting
// CPU cache lines or broadcasting heavier clean+invalidate DVM transactions.
static inline void KirinIoCvacRange(const void* ptr, size_t bytes)
{
#if defined(__aarch64__) && !defined(KIRIN_HOST_TEST_NO_CIVAC)
    uintptr_t p = reinterpret_cast<uintptr_t>(ptr) & ~63ULL;
    uintptr_t end = reinterpret_cast<uintptr_t>(ptr) + bytes;
    for (; p < end; p += 64ULL) {
        asm volatile("dc cvac, %0" ::"r"(p) : "memory");
    }
    asm volatile("dsb sy" ::: "memory");
#else
    (void)ptr;
    (void)bytes;
#endif
}

static inline void KirinPinCurrentThreadToCpus(const int* cpus, int nCpus)
{
#if defined(__linux__)
    if (!cpus || nCpus <= 0)
        return;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    for (int i = 0; i < nCpus; ++i) {
        if (cpus[i] >= 0 && cpus[i] < CPU_SETSIZE)
            CPU_SET(cpus[i], &cs);
    }
    (void)sched_setaffinity(0, sizeof(cs), &cs);
#else
    (void)cpus;
    (void)nCpus;
#endif
}

static inline void KirinPinCurrentThreadToSingleCpu(int cpu)
{
    if (cpu < 0)
        return;
    KirinPinCurrentThreadToCpus(&cpu, 1);
}

static inline void KirinMicroSpinPause8()
{
#if defined(__aarch64__)
    asm volatile("yield\n\tyield\n\tyield\n\tyield\n\t"
                 "yield\n\tyield\n\tyield\n\tyield" ::
                     : "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

static inline int64_t KirinMonotonicUs()
{
    struct timespec ts {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000LL + static_cast<int64_t>(ts.tv_nsec) / 1000LL;
}

static inline int64_t KirinThreadCpuTimeUs()
{
#if defined(CLOCK_THREAD_CPUTIME_ID)
    struct timespec ts {};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
        return static_cast<int64_t>(ts.tv_sec) * 1000000LL + static_cast<int64_t>(ts.tv_nsec) / 1000LL;
    }
#endif
    return KirinMonotonicUs();
}

static inline void KirinSleepMonotonicUs(int sleepUs)
{
    if (sleepUs <= 0)
        return;
    struct timespec req {};
    req.tv_sec = sleepUs / 1000000;
    req.tv_nsec = static_cast<long>(sleepUs % 1000000) * 1000L;
#if defined(__linux__)
    (void)clock_nanosleep(CLOCK_MONOTONIC, 0, &req, nullptr);
#else
    (void)nanosleep(&req, nullptr);
#endif
}

// Reusable 4KB-aligned anonymous heap staging buffer for hmfs O_DIRECT reads.
// Avoids VM_PFNMAP (ION dma-buf) silent PageCache fallback on HongMeng Kernel 1.13.0.
class KirinAlignedStagingBuf {
public:
    static constexpr size_t kAlignBytes = 4096ULL;

    KirinAlignedStagingBuf() = default;
    ~KirinAlignedStagingBuf() { release(); }

    KirinAlignedStagingBuf(const KirinAlignedStagingBuf&) = delete;
    KirinAlignedStagingBuf& operator=(const KirinAlignedStagingBuf&) = delete;

    KirinAlignedStagingBuf(KirinAlignedStagingBuf&& other) noexcept : ptr_(other.ptr_), cap_(other.cap_)
    {
        other.ptr_ = nullptr;
        other.cap_ = 0;
    }
    KirinAlignedStagingBuf& operator=(KirinAlignedStagingBuf&& other) noexcept
    {
        if (this != &other) {
            release();
            ptr_ = other.ptr_;
            cap_ = other.cap_;
            other.ptr_ = nullptr;
            other.cap_ = 0;
        }
        return *this;
    }

    bool ensure(size_t bytes)
    {
        const size_t aligned = (bytes + kAlignBytes - 1ULL) & ~(kAlignBytes - 1ULL);
        if (aligned == 0)
            return true;
        if (ptr_ && cap_ >= aligned)
            return true;
        release();
        void* raw = nullptr;
        if (::posix_memalign(&raw, kAlignBytes, aligned) != 0 || !raw) {
            return false;
        }
        ptr_ = static_cast<uint8_t*>(raw);
        cap_ = aligned;
        return true;
    }

    void release()
    {
        if (ptr_) {
            ::free(ptr_);
            ptr_ = nullptr;
            cap_ = 0;
        }
    }

    uint8_t* data() const { return ptr_; }
    size_t capacity() const { return cap_; }

private:
    uint8_t* ptr_ = nullptr;
    size_t cap_ = 0;
};

enum class SlotState : uint8_t {
    kFree = 0,
    kPending = 1,
    kReady = 2,
};

// O_DIRECT-safe staged pread helper: ALWAYS reads into an anonymous 4KB-aligned
// staging buffer (never directly into ION VM_PFNMAP dst), then copies into dst
// and flushes dst via dc civac.
static inline bool KirinPreadAllStaged(int fd, uint8_t* dst, size_t len, off_t off, uint8_t* stagingBuf,
                                       size_t stagingCap)
{
    if (len == 0)
        return true;
    if (!dst)
        return false;
    if (!stagingBuf || stagingCap < 4096ULL) {
        // Safe fallback: per-thread reusable 2.5 MiB anonymous aligned staging buffer
        // (covers 2.07 MiB Q6K expert in a single O_DIRECT syscall without hot-path malloc).
        thread_local KirinAlignedStagingBuf tlBuf;
        constexpr size_t kDefaultTlCap = 2560ULL * 1024ULL;
        if (!tlBuf.ensure(kDefaultTlCap))
            return false;
        stagingBuf = tlBuf.data();
        stagingCap = tlBuf.capacity();
    }
    const size_t chunkCap = stagingCap & ~4095ULL;
    if (chunkCap < 4096ULL)
        return false;

    size_t pos = 0;
    while (pos < len) {
        const size_t chunk = std::min(chunkCap, len - pos);
        size_t got = 0;
        while (got < chunk) {
            ssize_t r = ::pread(fd, stagingBuf + got, chunk - got, off + static_cast<off_t>(pos + got));
            if (r < 0 && errno == EINTR)
                continue;
            if (r <= 0)
                return false;
            got += static_cast<size_t>(r);
        }
        std::memcpy(dst + pos, stagingBuf, chunk);
        KirinIoCivacRange(dst + pos, chunk);
        pos += chunk;
    }
    return true;
}

// Backward-compatible wrapper (always uses thread-local anonymous 4KB staging buffer).
static inline bool KirinPreadAll(int fd, uint8_t* dst, size_t len, off_t off)
{
    return KirinPreadAllStaged(fd, dst, len, off, nullptr, 0);
}

class KirinNonBlockingDirectIoPool {
public:
    static constexpr size_t kDefaultChunkBytes = 512ULL * 1024ULL;   // 512 KiB = 128 x 4KB (BG yield chunk)
    static constexpr size_t kUrgentStagingBytes = 2560ULL * 1024ULL; // 2.5 MiB (>= 2.07 MiB Q6K expert, 1 syscall)

    struct UrgentJob {
        uint8_t* dst = nullptr;
        off_t off = 0;
        size_t len = 0;
    };

    struct BgPrefetchReq {
        int layer = 0;
        int expert = 0;
        int slot = 0;
        uint8_t* dst = nullptr;
        off_t off = 0;
        size_t len = 0;
        std::atomic<uint8_t>* slotStatePtr = nullptr;
    };

    struct Stats {
        uint64_t urgentSingleLaneCalls = 0;
        uint64_t urgentMultiLaneCalls = 0;
        uint64_t urgentBytes = 0;
        uint64_t bgCompleted = 0;
        uint64_t bgYieldEvents = 0;
        uint64_t bgBytes = 0;
        uint64_t stagingCopyBytes = 0;
        uint64_t pendingJoins = 0;
    };

    void start(int slabFd, int numUrgentWorkers = 4, bool enableBgWorker = true, bool enableYieldGate = true)
    {
        shutdown();
        fd_ = slabFd;
        enableYieldGate_ = enableYieldGate;
        nWorkers_ = std::max(1, std::min(numUrgentWorkers, 4));
        stop_.store(false, std::memory_order_release);
        urgentInFlight_.store(false, std::memory_order_release);
        stats_ = Stats{};
        started_ = true;

        // Pre-allocate per-lane 4KB-aligned anonymous staging buffers (zero malloc on hot path!).
        // Lane 0 is used by caller thread (cnt==1 fastpath + multi-lane lane 0); lanes 1..nWorkers_-1 by helpers.
        urgStagingBufs_.resize(static_cast<size_t>(nWorkers_));
        for (int t = 0; t < nWorkers_; ++t) {
            urgStagingBufs_[static_cast<size_t>(t)].ensure(kUrgentStagingBytes);
        }

        // Spawn (nWorkers_ - 1) helper threads; caller acts as worker 0 to avoid extra wakeup!
        int nHelpers = nWorkers_ - 1;
        urgWorkers_.reserve(nHelpers);
        for (int t = 1; t < nWorkers_; ++t) {
            urgWorkers_.emplace_back([this, t]() { urgentWorkerLoop(t); });
        }

        if (enableBgWorker) {
            bgStagingBuf_.ensure(kDefaultChunkBytes);
            bgWorker_ = std::thread([this]() { bgWorkerLoop(); });
        }
    }

    void shutdown()
    {
        if (!started_)
            return;
        stop_.store(true, std::memory_order_release);
        urgentInFlight_.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(urgMu_);
            urgStop_ = true;
        }
        urgCvWork_.notify_all();
        for (auto& w : urgWorkers_) {
            if (w.joinable())
                w.join();
        }
        urgWorkers_.clear();

        {
            std::lock_guard<std::mutex> lk(bgMu_);
            bgStop_ = true;
        }
        bgCv_.notify_all();
        {
            std::lock_guard<std::mutex> ylk(yieldMu_);
            urgentInFlight_.store(false, std::memory_order_release);
        }
        yieldCv_.notify_all();
        if (bgWorker_.joinable())
            bgWorker_.join();

        urgStagingBufs_.clear();
        bgStagingBuf_.release();
        urgStop_ = false;
        bgStop_ = false;
        started_ = false;
    }

    ~KirinNonBlockingDirectIoPool() { shutdown(); }

    // Urgent O_DIRECT miss fetch:
    //   - Raises urgentInFlight_ atomic yield gate so BG prefetch yields immediately (0 HoL).
    //   - cnt == 1 fastpath (888247f8): runs directly on caller thread using lane-0 aligned staging buf (0 wakeups!).
    //   - cnt >= 2: caller executes with lane-0 buf, (nWorkers_-1) helpers execute with per-worker bufs.
    bool runUrgent(const UrgentJob* jobs, int count)
    {
        if (count <= 0)
            return true;
        if (enableYieldGate_) {
            urgentInFlight_.store(true, std::memory_order_release);
        }

        bool ok = true;
        uint64_t bytes = 0;
        for (int i = 0; i < count; ++i)
            bytes += jobs[i].len;

        uint8_t* lane0Buf = urgStagingBufs_.empty() ? nullptr : urgStagingBufs_[0].data();
        const size_t lane0Cap = urgStagingBufs_.empty() ? 0 : urgStagingBufs_[0].capacity();

        if (count == 1 || nWorkers_ <= 1) {
            ++stats_.urgentSingleLaneCalls;
            for (int i = 0; i < count; ++i) {
                if (!KirinPreadAllStaged(fd_, jobs[i].dst, jobs[i].len, jobs[i].off, lane0Buf, lane0Cap)) {
                    ok = false;
                }
            }
        } else {
            ++stats_.urgentMultiLaneCalls;
            curJobs_ = jobs;
            curCount_ = count;
            nextJobIdx_.store(0, std::memory_order_relaxed);
            urgOk_.store(true, std::memory_order_relaxed);
            urgDoneHelpers_.store(0, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(urgMu_);
                ++urgEpoch_;
            }
            urgCvWork_.notify_all();

            // Caller participates as lane 0 using pre-allocated lane-0 staging buffer!
            while (true) {
                int idx = nextJobIdx_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= count)
                    break;
                if (!KirinPreadAllStaged(fd_, jobs[idx].dst, jobs[idx].len, jobs[idx].off, lane0Buf, lane0Cap)) {
                    urgOk_.store(false, std::memory_order_relaxed);
                }
            }

            const int nHelpers = nWorkers_ - 1;
            {
                std::unique_lock<std::mutex> lk(urgMu_);
                urgCvDone_.wait(lk, [&]() { return urgDoneHelpers_.load(std::memory_order_acquire) == nHelpers; });
            }
            ok = urgOk_.load(std::memory_order_acquire);
        }

        if (ok) {
            stats_.urgentBytes += bytes;
            stagingCopyBytes_.fetch_add(bytes, std::memory_order_relaxed);
        }

        if (enableYieldGate_) {
            {
                std::lock_guard<std::mutex> ylk(yieldMu_);
                urgentInFlight_.store(false, std::memory_order_release);
            }
            yieldCv_.notify_all();
        }
        return ok;
    }

    // Enqueue a non-blocking background prefetch into a slot already marked kPending.
    bool enqueueBgPrefetch(const BgPrefetchReq& req)
    {
        if (!bgWorker_.joinable())
            return false;
        {
            std::lock_guard<std::mutex> lk(bgMu_);
            bgQueue_.push_back(req);
        }
        bgCv_.notify_one();
        return true;
    }

    // Wait until a specific kPending slot transitions to kReady (or kFree on error).
    bool waitSlotReady(const std::atomic<uint8_t>* slotStatePtr)
    {
        if (!slotStatePtr)
            return true;
        if (slotStatePtr->load(std::memory_order_acquire) == static_cast<uint8_t>(SlotState::kReady)) {
            return true;
        }
        ++stats_.pendingJoins;
        // Temporarily drop yield gate while waiting on BG to finish this exact pending slot
        // so we cannot deadlock if urgent waits on a BG-owned slot!
        bool prevYield = false;
        {
            std::lock_guard<std::mutex> ylk(yieldMu_);
            prevYield = urgentInFlight_.exchange(false, std::memory_order_acq_rel);
        }
        if (prevYield)
            yieldCv_.notify_all();

        std::unique_lock<std::mutex> lk(slotDoneMu_);
        slotDoneCv_.wait(lk, [&]() {
            return slotStatePtr->load(std::memory_order_acquire) != static_cast<uint8_t>(SlotState::kPending) ||
                   stop_.load(std::memory_order_acquire);
        });
        bool ready = (slotStatePtr->load(std::memory_order_acquire) == static_cast<uint8_t>(SlotState::kReady));
        if (prevYield)
            urgentInFlight_.store(true, std::memory_order_release);
        return ready;
    }

    void drainBg()
    {
        if (!bgWorker_.joinable())
            return;
        std::unique_lock<std::mutex> lk(bgMu_);
        bgIdleCv_.wait(lk, [&]() { return (bgQueue_.empty() && !bgBusy_) || bgStop_; });
    }

    void setYieldGate(bool enabled) { enableYieldGate_ = enabled; }
    bool isUrgentInFlight() const { return urgentInFlight_.load(std::memory_order_acquire); }
    bool hasAlignedStagingBufs() const
    {
        if (urgStagingBufs_.empty())
            return false;
        for (const auto& b : urgStagingBufs_) {
            if (!b.data() || (reinterpret_cast<uintptr_t>(b.data()) & 4095ULL) != 0ULL)
                return false;
        }
        if (bgWorker_.joinable()) {
            if (!bgStagingBuf_.data() || (reinterpret_cast<uintptr_t>(bgStagingBuf_.data()) & 4095ULL) != 0ULL) {
                return false;
            }
        }
        return true;
    }
    Stats getStats() const
    {
        Stats out = stats_;
        out.stagingCopyBytes = stagingCopyBytes_.load(std::memory_order_relaxed);
        return out;
    }

private:
    void urgentWorkerLoop(int tid)
    {
        int myEpoch = 0;
        const int nHelpers = nWorkers_ - 1;
        uint8_t* myBuf = (tid >= 0 && static_cast<size_t>(tid) < urgStagingBufs_.size()) ?
                             urgStagingBufs_[static_cast<size_t>(tid)].data() :
                             nullptr;
        const size_t myCap = (tid >= 0 && static_cast<size_t>(tid) < urgStagingBufs_.size()) ?
                                 urgStagingBufs_[static_cast<size_t>(tid)].capacity() :
                                 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(urgMu_);
                urgCvWork_.wait(lk, [&]() { return urgStop_ || urgEpoch_ != myEpoch; });
                if (urgStop_)
                    return;
                myEpoch = urgEpoch_;
            }
            const UrgentJob* jobs = curJobs_;
            const int cnt = curCount_;
            while (true) {
                int idx = nextJobIdx_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= cnt)
                    break;
                if (!KirinPreadAllStaged(fd_, jobs[idx].dst, jobs[idx].len, jobs[idx].off, myBuf, myCap)) {
                    urgOk_.store(false, std::memory_order_relaxed);
                }
            }
            if (urgDoneHelpers_.fetch_add(1, std::memory_order_acq_rel) + 1 == nHelpers) {
                std::lock_guard<std::mutex> lk(urgMu_);
                urgCvDone_.notify_one();
            }
        }
    }

    void bgWorkerLoop()
    {
        uint8_t* bgBuf = bgStagingBuf_.data();
        const size_t bgCap = bgStagingBuf_.capacity();
        while (true) {
            BgPrefetchReq req{};
            {
                std::unique_lock<std::mutex> lk(bgMu_);
                bgCv_.wait(lk, [&]() { return bgStop_ || !bgQueue_.empty(); });
                if (bgStop_)
                    return;
                req = bgQueue_.front();
                bgQueue_.pop_front();
                bgBusy_ = true;
            }

            bool ok = (bgBuf != nullptr && bgCap >= 4096ULL);
            size_t pos = 0;
            const size_t stepCap = std::min<size_t>(kDefaultChunkBytes, bgCap & ~size_t(4095));
            while (ok && pos < req.len && !stop_.load(std::memory_order_acquire)) {
                // Atomic yield gate: pause between 512 KiB chunks whenever Urgent is active!
                if (enableYieldGate_ && urgentInFlight_.load(std::memory_order_acquire)) {
                    ++stats_.bgYieldEvents;
                    std::unique_lock<std::mutex> ylk(yieldMu_);
                    yieldCv_.wait(ylk, [&]() {
                        return !urgentInFlight_.load(std::memory_order_acquire) ||
                               stop_.load(std::memory_order_acquire);
                    });
                    if (stop_.load(std::memory_order_acquire)) {
                        ok = false;
                        break;
                    }
                }
                const size_t chunk = std::min(stepCap, req.len - pos);
                size_t got = 0;
                while (got < chunk) {
                    ssize_t r = ::pread(fd_, bgBuf + got, chunk - got, req.off + static_cast<off_t>(pos + got));
                    if (r < 0 && errno == EINTR)
                        continue;
                    if (r <= 0) {
                        ok = false;
                        break;
                    }
                    got += static_cast<size_t>(r);
                }
                if (!ok)
                    break;
                // Stage copy anonymous buffer -> ION dst + per-chunk dc civac (prevents hmfs VM_PFNMAP PageCache
                // fallback & L3 pollution!)
                std::memcpy(req.dst + pos, bgBuf, chunk);
                KirinIoCivacRange(req.dst + pos, chunk);
                pos += chunk;
            }

            if (ok) {
                stats_.bgBytes += req.len;
                stagingCopyBytes_.fetch_add(req.len, std::memory_order_relaxed);
                ++stats_.bgCompleted;
            }

            if (req.slotStatePtr) {
                {
                    std::lock_guard<std::mutex> slk(slotDoneMu_);
                    req.slotStatePtr->store(static_cast<uint8_t>(ok ? SlotState::kReady : SlotState::kFree),
                                            std::memory_order_release);
                }
                slotDoneCv_.notify_all();
            }

            {
                std::lock_guard<std::mutex> lk(bgMu_);
                bgBusy_ = false;
                if (bgQueue_.empty())
                    bgIdleCv_.notify_all();
            }
        }
    }

    int fd_ = -1;
    int nWorkers_ = 4;
    bool started_ = false;
    bool enableYieldGate_ = true;

    std::atomic<bool> stop_{false};
    std::atomic<bool> urgentInFlight_{false};

    // Per-worker 4KB-aligned anonymous staging buffers (hmfs VM_PFNMAP O_DIRECT rule)
    std::vector<KirinAlignedStagingBuf> urgStagingBufs_;
    KirinAlignedStagingBuf bgStagingBuf_;
    std::atomic<uint64_t> stagingCopyBytes_{0};

    // Urgent pool
    std::vector<std::thread> urgWorkers_;
    std::mutex urgMu_;
    std::condition_variable urgCvWork_, urgCvDone_;
    int urgEpoch_ = 0;
    bool urgStop_ = false;
    const UrgentJob* curJobs_ = nullptr;
    int curCount_ = 0;
    std::atomic<int> nextJobIdx_{0};
    std::atomic<int> urgDoneHelpers_{0};
    std::atomic<bool> urgOk_{true};

    // Background non-blocking prefetch worker + yield gate
    std::thread bgWorker_;
    std::mutex bgMu_;
    std::condition_variable bgCv_, bgIdleCv_;
    std::deque<BgPrefetchReq> bgQueue_;
    bool bgBusy_ = false;
    bool bgStop_ = false;

    std::mutex yieldMu_;
    std::condition_variable yieldCv_;

    std::mutex slotDoneMu_;
    std::condition_variable slotDoneCv_;

    Stats stats_{};
};

// Non-blocking Ki-DLV slot table with two-phase kSlotPending lease + urgent_in_flight yield gate.
class KirinNonBlockingKidlvCache {
public:
    size_t expBytes = 12ULL * 163840ULL; // 1,966,080 B = 480 * 4096 B
    int numLayers = 40;
    int cap = 30;
    uint8_t** expBankPtr = nullptr;

    std::vector<int> expToSlot;
    std::vector<int> slotToExp;
    std::vector<uint64_t> slotLru;
    std::vector<std::atomic<uint8_t>> slotState; // kFree / kPending / kReady

    uint64_t tick = 0;
    uint64_t hits = 0, misses = 0, pendingHits = 0;
    double urgentIoMs = 0.0;
    KirinNonBlockingDirectIoPool ioPool;

    bool init(int slabFd, int layers, int capPerLayer, size_t expertBytes, uint8_t** bankPtrs,
              bool enableBgWorker = true, bool enableYieldGate = true)
    {
        if (slabFd < 0 || !bankPtrs || layers <= 0 || capPerLayer <= 0)
            return false;
        numLayers = layers;
        cap = capPerLayer;
        expBytes = expertBytes;
        expBankPtr = bankPtrs;
        expToSlot.assign(static_cast<size_t>(numLayers) * 256u, -1);
        slotToExp.assign(static_cast<size_t>(numLayers) * static_cast<size_t>(cap), -1);
        slotLru.assign(static_cast<size_t>(numLayers) * static_cast<size_t>(cap), 0);
        slotState = std::vector<std::atomic<uint8_t>>(static_cast<size_t>(numLayers) * static_cast<size_t>(cap));
        for (auto& st : slotState)
            st.store(static_cast<uint8_t>(SlotState::kFree), std::memory_order_relaxed);
        resetStats();
        ioPool.start(slabFd, 4, enableBgWorker, enableYieldGate);
        return true;
    }

    void resetStats()
    {
        ioPool.drainBg();
        std::lock_guard<std::mutex> lk(metaMu_);
        std::fill(expToSlot.begin(), expToSlot.end(), -1);
        std::fill(slotToExp.begin(), slotToExp.end(), -1);
        std::fill(slotLru.begin(), slotLru.end(), 0);
        for (auto& st : slotState)
            st.store(static_cast<uint8_t>(SlotState::kFree), std::memory_order_relaxed);
        tick = 0;
        hits = 0;
        misses = 0;
        pendingHits = 0;
        urgentIoMs = 0.0;
    }

    // Non-blocking background DLV prefetch: reserves victim slot as kPending, drops lock,
    // and enqueues chunked O_DIRECT read directly into ION slot.
    bool prefetchAsync(int layer, int expert)
    {
        if (layer < 0 || layer >= numLayers || expert < 0 || expert >= 256)
            return false;
        KirinNonBlockingDirectIoPool::BgPrefetchReq req{};
        {
            std::lock_guard<std::mutex> lk(metaMu_);
            if (expToSlot[layer * 256 + expert] >= 0)
                return false; // already Ready or Pending
            // Bounded BG pending cap (inspired by 3608ec32): always keep room for Urgent misses!
            int pendingCount = 0;
            for (int s = 0; s < cap; ++s) {
                if (slotState[layer * cap + s].load(std::memory_order_acquire) ==
                    static_cast<uint8_t>(SlotState::kPending)) {
                    ++pendingCount;
                }
            }
            const int maxBgPending = std::max(1, cap - 4);
            if (pendingCount >= maxBgPending)
                return false;
            int victim = pickVictimLocked(layer, nullptr);
            if (victim < 0)
                return false; // all slots pinned or Pending

            int idx = layer * cap + victim;
            int oldE = slotToExp[idx];
            if (oldE >= 0)
                expToSlot[layer * 256 + oldE] = -1;
            slotToExp[idx] = expert;
            expToSlot[layer * 256 + expert] = victim;
            slotLru[idx] = ++tick;
            slotState[idx].store(static_cast<uint8_t>(SlotState::kPending), std::memory_order_release);

            req.layer = layer;
            req.expert = expert;
            req.slot = victim;
            req.dst = expBankPtr[layer] + static_cast<size_t>(victim) * expBytes;
            req.off = static_cast<off_t>((static_cast<size_t>(layer) * 256ULL + static_cast<size_t>(expert)) *
                                         expBytes);
            req.len = expBytes;
            req.slotStatePtr = &slotState[idx];
        }
        return ioPool.enqueueBgPrefetch(req);
    }

    // Urgent fetch for top-K experts of `layer` (K <= 8).
    bool fetchLayerExperts(int layer, const int32_t* topE, int K, int32_t* slotOut)
    {
        if (K <= 0 || K > 8)
            return false;
        bool pinned[64]{};
        int missK[8];
        int missSlot[8];
        int nMiss = 0;
        std::atomic<uint8_t>* pendingWait[8]{};
        int nPending = 0;

        KirinNonBlockingDirectIoPool::UrgentJob jobs[8]{};

        {
            std::unique_lock<std::mutex> lk(metaMu_);
            ++tick;
            // Pass 1: resolve hits & kPending joins, pin their slots so Pass 2 never evicts them.
            for (int k = 0; k < K; ++k) {
                int e = topE[k];
                if (e < 0 || e >= 256)
                    e = 0;
                int s = expToSlot[layer * 256 + e];
                if (s >= 0) {
                    int idx = layer * cap + s;
                    uint8_t st = slotState[idx].load(std::memory_order_acquire);
                    slotOut[k] = s;
                    slotLru[idx] = tick;
                    if (s < 64)
                        pinned[s] = true;
                    if (st == static_cast<uint8_t>(SlotState::kReady)) {
                        ++hits;
                    } else if (st == static_cast<uint8_t>(SlotState::kPending)) {
                        ++pendingHits;
                        pendingWait[nPending++] = &slotState[idx];
                    } else {
                        // Unexpected free state (e.g. failed prefetch); treat as miss on same slot.
                        slotState[idx].store(static_cast<uint8_t>(SlotState::kPending), std::memory_order_release);
                        missK[nMiss] = k;
                        missSlot[nMiss] = s;
                        jobs[nMiss].dst = expBankPtr[layer] + static_cast<size_t>(s) * expBytes;
                        jobs[nMiss].off = static_cast<off_t>(
                            (static_cast<size_t>(layer) * 256ULL + static_cast<size_t>(e)) * expBytes);
                        jobs[nMiss].len = expBytes;
                        ++nMiss;
                        ++misses;
                    }
                } else {
                    slotOut[k] = -1;
                    missK[nMiss] = k;
                    missSlot[nMiss] = -1;
                    ++nMiss;
                    ++misses;
                }
            }

            // Pass 2: assign victims for true misses (never evicting pinned OR kPending slots!).
            for (int m = 0; m < nMiss; ++m) {
                if (missSlot[m] >= 0)
                    continue;
                int k = missK[m];
                int e = topE[k];
                if (e < 0 || e >= 256)
                    e = 0;
                int victim = pickVictimLocked(layer, pinned);
                if (victim < 0) {
                    // All remaining non-pinned slots are currently BG kPending: drop lock,
                    // wait for BG to finish at least one pending slot (no deadlock), then retry.
                    lk.unlock();
                    ioPool.drainBg();
                    lk.lock();
                    victim = pickVictimLocked(layer, pinned);
                    if (victim < 0)
                        return false;
                }
                int idx = layer * cap + victim;
                int oldE = slotToExp[idx];
                if (oldE >= 0)
                    expToSlot[layer * 256 + oldE] = -1;
                slotToExp[idx] = e;
                expToSlot[layer * 256 + e] = victim;
                slotLru[idx] = tick;
                slotState[idx].store(static_cast<uint8_t>(SlotState::kPending), std::memory_order_release);
                if (victim < 64)
                    pinned[victim] = true;
                slotOut[k] = victim;
                missSlot[m] = victim;
                jobs[m].dst = expBankPtr[layer] + static_cast<size_t>(victim) * expBytes;
                jobs[m].off = static_cast<off_t>((static_cast<size_t>(layer) * 256ULL + static_cast<size_t>(e)) *
                                                 expBytes);
                jobs[m].len = expBytes;
            }
        }

        auto t0 = std::chrono::steady_clock::now();
        bool ok = true;
        if (nMiss > 0) {
            ok = ioPool.runUrgent(jobs, nMiss);
            for (int m = 0; m < nMiss; ++m) {
                int idx = layer * cap + missSlot[m];
                slotState[idx].store(static_cast<uint8_t>(ok ? SlotState::kReady : SlotState::kFree),
                                     std::memory_order_release);
            }
        }
        for (int p = 0; p < nPending; ++p) {
            if (!ioPool.waitSlotReady(pendingWait[p]))
                ok = false;
        }
        if (nMiss > 0 || nPending > 0) {
            urgentIoMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        return ok;
    }

    void close() { ioPool.shutdown(); }

private:
    int pickVictimLocked(int layer, const bool* pinned) const
    {
        int victim = -1;
        uint64_t bestLru = UINT64_MAX;
        for (int s = 0; s < cap; ++s) {
            if (pinned && s < 64 && pinned[s])
                continue;
            int idx = layer * cap + s;
            uint8_t st = slotState[idx].load(std::memory_order_acquire);
            if (st == static_cast<uint8_t>(SlotState::kPending))
                continue; // NEVER evict in-flight BG/Urgent!
            if (slotToExp[idx] < 0)
                return s;
            if (slotLru[idx] < bestLru) {
                bestLru = slotLru[idx];
                victim = s;
            }
        }
        return victim;
    }

    std::mutex metaMu_;
};

// ============================================================================
// V68 Pillar 2 & Pillar 3:
//   - KirinSpinMode: A/B/C silicon ablation modes (zero raw env reads!)
//   - KirinInterLayerGapTracker: Two-level adaptive Inter-Layer Sleep-then-MicroSpin
//   - KirinPersistentResponder: Persistent CPU-18 single-core responder (CPU-19 SMT free)
//   - KirinKidlvLayerPrefetcher: 40-layer lock-free done_seq[40] wait (0 ns steady-state,
//     Dekker seq_cst zero-mutex worker completion) + kSlotPending 2-stage slot lease +
//     urgent_in_flight 512 KiB chunk yield-gate + cnt==1 caller-thread urgent fastpath!
// ============================================================================

enum class KirinSpinMode : int {
    kLegacyPerStepTightThread = 0,     // Mode A: per-step std::thread + unthrottled tight dc civac spin
    kPersistentPacedSpin = 1,          // Mode B: persistent CPU-18 thread + 8x-yield paced micro-spin
    kPersistentSleepThenMicroSpin = 2, // Mode C: persistent CPU-18 thread + adaptive inter-layer sleep + micro-spin
};

class KirinInterLayerGapTracker {
public:
    static constexpr int kMaxTransitions = 39; // layer l -> l+1 for l in [0..38]

    explicit KirinInterLayerGapTracker(int leadUs = 260, int minSleepUs = 80, int earlyHitBackoffUs = 150)
        : leadUs_(leadUs), minSleepUs_(minSleepUs), earlyHitBackoffUs_(earlyHitBackoffUs)
    {
        reset(0);
    }

    void reset(int expectedBatch = 0)
    {
        calibratedBatch_ = expectedBatch;
        prevPickMonoUs_ = 0;
        for (int i = 0; i < kMaxTransitions; ++i) {
            estGapUs_[i] = 0;
            hasObs_[i] = false;
        }
        totalSleepCalls_ = 0;
        totalSleptUs_ = 0;
        oversleepEvents_ = 0;
    }

    void beginPass(int curBatch)
    {
        if (calibratedBatch_ <= 0 && curBatch > 0) {
            calibratedBatch_ = curBatch;
        }
        prevPickMonoUs_ = 0;
    }

    // Called immediately when layer `layer` doorbell is picked up by the responder.
    void onDoorbellPicked(int layer, int curBatch, int64_t pickMonoUs, uint64_t pollsThisLayer,
                          bool sleptBeforeThisLayer)
    {
        if (layer > 0 && layer <= kMaxTransitions && prevPickMonoUs_ > 0 && curBatch == calibratedBatch_) {
            const int idx = layer - 1;
            if (sleptBeforeThisLayer && pollsThisLayer <= 1ULL) {
                // Early-hit: doorbell arrived at or before sleep wakeup -> shrink estimate fast!
                ++oversleepEvents_;
                if (hasObs_[idx]) {
                    estGapUs_[idx] = std::max(0, estGapUs_[idx] - earlyHitBackoffUs_);
                }
            } else {
                int obsUs = static_cast<int>(pickMonoUs - prevPickMonoUs_);
                if (obsUs >= 120 && obsUs <= 30000) {
                    if (!hasObs_[idx]) {
                        estGapUs_[idx] = obsUs;
                        hasObs_[idx] = true;
                    } else if (obsUs < estGapUs_[idx]) {
                        // Fast downward lower-envelope tracking (25% old + 75% new)
                        estGapUs_[idx] = (estGapUs_[idx] + 3 * obsUs) / 4;
                    } else {
                        // Conservative slow upward tracking (87.5% old + 12.5% new)
                        estGapUs_[idx] = (7 * estGapUs_[idx] + obsUs) / 8;
                    }
                }
            }
        }
        prevPickMonoUs_ = pickMonoUs;
    }

    // Computes safe clock_nanosleep duration after layer `layer` ACK + O_DIRECT enqueue.
    int computeSleepUs(int layer, int curBatch, int64_t postWorkMonoUs) const
    {
        if (layer < 0 || layer >= kMaxTransitions)
            return 0;
        if (curBatch != calibratedBatch_ || !hasObs_[layer] || prevPickMonoUs_ <= 0)
            return 0;
        const int workUs = std::max(0, static_cast<int>(postWorkMonoUs - prevPickMonoUs_));
        const int remUs = estGapUs_[layer] - workUs - leadUs_;
        return (remUs >= minSleepUs_) ? remUs : 0;
    }

    // Sleeps if safe and returns true iff clock_nanosleep was invoked.
    bool sleepInterLayerIfNeeded(int layer, int curBatch, int64_t postWorkMonoUs)
    {
        const int sleepUs = computeSleepUs(layer, curBatch, postWorkMonoUs);
        if (sleepUs <= 0)
            return false;
        const int64_t t0 = KirinMonotonicUs();
        KirinSleepMonotonicUs(sleepUs);
        const int64_t dt = std::max<int64_t>(0, KirinMonotonicUs() - t0);
        ++totalSleepCalls_;
        totalSleptUs_ += static_cast<uint64_t>(dt);
        return true;
    }

    int estimatedGapUs(int layer) const
    {
        return (layer >= 0 && layer < kMaxTransitions && hasObs_[layer]) ? estGapUs_[layer] : 0;
    }
    uint64_t totalSleepCalls() const { return totalSleepCalls_; }
    uint64_t totalSleptUs() const { return totalSleptUs_; }
    uint64_t oversleepEvents() const { return oversleepEvents_; }

private:
    int leadUs_ = 260;
    int minSleepUs_ = 80;
    int earlyHitBackoffUs_ = 150;
    int calibratedBatch_ = 0;
    int64_t prevPickMonoUs_ = 0;
    int estGapUs_[kMaxTransitions]{};
    bool hasObs_[kMaxTransitions]{};
    uint64_t totalSleepCalls_ = 0;
    uint64_t totalSleptUs_ = 0;
    uint64_t oversleepEvents_ = 0;
};

class KirinPersistentResponder {
public:
    using PassFn = void (*)(void* ctx, const std::atomic<bool>& abortFlag);

    KirinPersistentResponder() = default;
    ~KirinPersistentResponder() { shutdown(); }

    KirinPersistentResponder(const KirinPersistentResponder&) = delete;
    KirinPersistentResponder& operator=(const KirinPersistentResponder&) = delete;

    void start(int pinnedCpu = 18)
    {
        shutdown();
        pinnedCpu_ = pinnedCpu;
        stop_ = false;
        reqEpoch_ = 0;
        doneEpoch_.store(0, std::memory_order_relaxed);
        abortFlag_.store(false, std::memory_order_relaxed);
        lastPassThreadCpuUs_.store(0, std::memory_order_relaxed);
        totalThreadCpuUs_.store(0, std::memory_order_relaxed);
        started_ = true;
        worker_ = std::thread([this]() { responderLoop(); });
    }

    void shutdown()
    {
        if (!started_)
            return;
        abortFlag_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        startCv_.notify_all();
        if (worker_.joinable())
            worker_.join();
        started_ = false;
    }

    // Wakes persistent responder BEFORE OH_NNExecutor_RunSync submits to NPU.
    void beginPass(PassFn fn, void* ctx)
    {
        abortFlag_.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = fn;
            ctx_ = ctx;
            activeEpoch_ = ++reqEpoch_;
        }
        startCv_.notify_one();
    }

    // Joins current pass AFTER OH_NNExecutor_RunSync returns.
    // Lock-free 0 ns return in 99.99% steady state (responder already finished at L39 ACK!).
    void endPass()
    {
        abortFlag_.store(true, std::memory_order_release);
        if (doneEpoch_.load(std::memory_order_acquire) >= activeEpoch_) {
            return;
        }
        std::unique_lock<std::mutex> lk(mu_);
        doneCv_.wait(lk, [&]() { return doneEpoch_.load(std::memory_order_acquire) >= activeEpoch_; });
    }

    int64_t lastPassThreadCpuUs() const { return lastPassThreadCpuUs_.load(std::memory_order_acquire); }
    int64_t totalThreadCpuUs() const { return totalThreadCpuUs_.load(std::memory_order_acquire); }

private:
    void responderLoop()
    {
        KirinPinCurrentThreadToSingleCpu(pinnedCpu_);
        uint64_t seenEpoch = 0;
        while (true) {
            PassFn fn = nullptr;
            void* ctx = nullptr;
            uint64_t myEpoch = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                startCv_.wait(lk, [&]() { return stop_ || reqEpoch_ > seenEpoch; });
                if (stop_ && reqEpoch_ <= seenEpoch)
                    return;
                myEpoch = reqEpoch_;
                fn = fn_;
                ctx = ctx_;
            }
            seenEpoch = myEpoch;
            const int64_t cpu0 = KirinThreadCpuTimeUs();
            if (fn) {
                fn(ctx, abortFlag_);
            }
            const int64_t dCpu = std::max<int64_t>(0, KirinThreadCpuTimeUs() - cpu0);
            lastPassThreadCpuUs_.store(dCpu, std::memory_order_release);
            totalThreadCpuUs_.fetch_add(dCpu, std::memory_order_relaxed);
            doneEpoch_.store(myEpoch, std::memory_order_seq_cst);
            {
                std::lock_guard<std::mutex> lk(mu_);
                doneCv_.notify_all();
            }
        }
    }

    int pinnedCpu_ = 18;
    bool started_ = false;
    bool stop_ = false;
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable startCv_, doneCv_;
    uint64_t reqEpoch_ = 0;
    uint64_t activeEpoch_ = 0;
    std::atomic<uint64_t> doneEpoch_{0};
    std::atomic<bool> abortFlag_{false};
    PassFn fn_ = nullptr;
    void* ctx_ = nullptr;
    std::atomic<int64_t> lastPassThreadCpuUs_{0};
    std::atomic<int64_t> totalThreadCpuUs_{0};
};

// 40-Layer Lock-Free Sequence Wait + kSlotPending + 512 KiB Yield-Gated O_DIRECT Engine.
class KirinKidlvLayerPrefetcher {
public:
    static constexpr int kMaxLayers = 40;
    static constexpr int kMaxSlots = 256;
    static constexpr size_t kBgChunkBytes = 512ULL * 1024ULL; // 512 KiB = 128 x 4KB

    struct SlotJob {
        int layer = 0;
        int slot = 0;
        int expert = -1;
        uint8_t* dstIon = nullptr;
        off_t fileOff = 0;
        uint64_t seq = 0;
    };

    struct Stats {
        uint64_t totalReads = 0;
        uint64_t totalErrs = 0;
        uint64_t lockFreeWaitFastHits = 0;
        uint64_t slowWaitCalls = 0;
        uint64_t urgentSingleLaneCalls = 0;
        uint64_t urgentMultiLaneCalls = 0;
        uint64_t pendingJoins = 0;
        uint64_t bgYieldEvents = 0;
    };

    KirinKidlvLayerPrefetcher() = default;
    ~KirinKidlvLayerPrefetcher() { shutdown(); }

    KirinKidlvLayerPrefetcher(const KirinKidlvLayerPrefetcher&) = delete;
    KirinKidlvLayerPrefetcher& operator=(const KirinKidlvLayerPrefetcher&) = delete;

    bool start(int slabFd, size_t expBytes, int numBgWorkers = 2, const int* bgCpus = nullptr, int nBgCpus = 0,
               bool enableYieldGate = true)
    {
        shutdown();
        if (slabFd < 0 || (expBytes & 4095ULL) != 0ULL || expBytes == 0)
            return false;
        fd_ = slabFd;
        expBytes_ = expBytes;
        enableYieldGate_ = enableYieldGate;
        nBgWorkers_ = std::max(1, std::min(numBgWorkers, 4));
        stop_.store(false, std::memory_order_release);
        urgentInFlight_.store(false, std::memory_order_release);
        layerWaiters_.store(0, std::memory_order_relaxed);
        slotWaiters_.store(0, std::memory_order_relaxed);

        totalReads_.store(0, std::memory_order_relaxed);
        totalErrs_.store(0, std::memory_order_relaxed);
        fastWaitHits_.store(0, std::memory_order_relaxed);
        slowWaitCalls_.store(0, std::memory_order_relaxed);
        urgSingleCalls_.store(0, std::memory_order_relaxed);
        urgMultiCalls_.store(0, std::memory_order_relaxed);
        pendingJoins_.store(0, std::memory_order_relaxed);
        bgYieldEvents_.store(0, std::memory_order_relaxed);

        for (int l = 0; l < kMaxLayers; ++l) {
            layers_[l].done_seq.store(0, std::memory_order_relaxed);
            layers_[l].rem_jobs.store(0, std::memory_order_relaxed);
            layers_[l].seq_ok.store(true, std::memory_order_relaxed);
        }
        for (int i = 0; i < kMaxLayers * kMaxSlots; ++i) {
            slotState_[i].store(static_cast<uint8_t>(SlotState::kFree), std::memory_order_relaxed);
            slotExp_[i].store(-1, std::memory_order_relaxed);
        }

        // Pre-allocate 4KB-aligned anonymous staging buffers (HMFS VM_PFNMAP O_DIRECT rule!)
        if (!urgLane0Staging_.ensure(expBytes_))
            return false;
        for (auto& buf : urgStaging_)
            if (!buf.ensure(expBytes_))
                return false;
        bgStaging_.resize(static_cast<size_t>(nBgWorkers_));
        for (int t = 0; t < nBgWorkers_; ++t) {
            if (!bgStaging_[static_cast<size_t>(t)].ensure(kBgChunkBytes))
                return false;
        }

        bgCpus_.clear();
        if (bgCpus && nBgCpus > 0) {
            bgCpus_.assign(bgCpus, bgCpus + nBgCpus);
        }

        started_ = true;
        urgStop_ = false;
        urgEpoch_ = 0;
        for (int i = 0; i < kUrgHelpers; ++i)
            urgHelpers_[i] = std::thread([this, i]() { urgentHelperLoop(i); });
        bgWorkers_.reserve(static_cast<size_t>(nBgWorkers_));
        for (int t = 0; t < nBgWorkers_; ++t) {
            const int pinCpu = (!bgCpus_.empty()) ? bgCpus_[static_cast<size_t>(t) % bgCpus_.size()] : -1;
            bgWorkers_.emplace_back([this, t, pinCpu]() { bgWorkerLoop(t, pinCpu); });
        }
        return true;
    }

    void markInitialResident(int capPerLayer)
    {
        const int c = std::min(capPerLayer, kMaxSlots);
        for (int l = 0; l < kMaxLayers; ++l) {
            for (int s = 0; s < kMaxSlots; ++s) {
                const int idx = l * kMaxSlots + s;
                if (s < c) {
                    slotState_[idx].store(static_cast<uint8_t>(SlotState::kReady), std::memory_order_relaxed);
                    slotExp_[idx].store(s, std::memory_order_relaxed);
                } else {
                    slotState_[idx].store(static_cast<uint8_t>(SlotState::kFree), std::memory_order_relaxed);
                    slotExp_[idx].store(-1, std::memory_order_relaxed);
                }
            }
        }
    }

    // Parallel lock-free bulk preload (4 lanes, 4KB-aligned staging -> ION + dc cvac).
    bool preloadBulk(const SlotJob* jobs, size_t count, int numThreads = 4)
    {
        if (count == 0)
            return true;
        const int nT = std::max(1, std::min(numThreads, 4));
        std::atomic<size_t> nextIdx{0};
        std::atomic<bool> allOk{true};
        std::vector<KirinAlignedStagingBuf> bufs(static_cast<size_t>(nT));
        for (int t = 0; t < nT; ++t) {
            if (!bufs[static_cast<size_t>(t)].ensure(expBytes_))
                return false;
        }
        auto workerFn = [&](int tid) {
            if (!bgCpus_.empty()) {
                KirinPinCurrentThreadToCpus(bgCpus_.data(), static_cast<int>(bgCpus_.size()));
            }
            uint8_t* stg = bufs[static_cast<size_t>(tid)].data();
            const size_t cap = bufs[static_cast<size_t>(tid)].capacity();
            while (true) {
                const size_t i = nextIdx.fetch_add(1, std::memory_order_relaxed);
                if (i >= count)
                    break;
                const SlotJob& jb = jobs[i];
                const bool ok = KirinPreadAllStaged(fd_, jb.dstIon, expBytes_, jb.fileOff, stg, cap);
                if (ok) {
                    totalReads_.fetch_add(1, std::memory_order_relaxed);
                    if (jb.layer >= 0 && jb.layer < kMaxLayers && jb.slot >= 0 && jb.slot < kMaxSlots) {
                        const int sIdx = jb.layer * kMaxSlots + jb.slot;
                        slotExp_[sIdx].store(jb.expert, std::memory_order_relaxed);
                        slotState_[sIdx].store(static_cast<uint8_t>(SlotState::kReady), std::memory_order_release);
                    }
                } else {
                    totalErrs_.fetch_add(1, std::memory_order_relaxed);
                    allOk.store(false, std::memory_order_relaxed);
                }
            }
        };
        std::vector<std::thread> helpers;
        helpers.reserve(static_cast<size_t>(nT - 1));
        for (int t = 1; t < nT; ++t)
            helpers.emplace_back(workerFn, t);
        workerFn(0);
        for (auto& h : helpers)
            h.join();
        return allOk.load(std::memory_order_acquire);
    }

    // Enqueue lookahead O_DIRECT loads for `layer` under sequence `seq`:
    //   Transitions target slots -> kPending (2-stage lease) and dispatches 512 KiB chunked BG reads.
    void enqueueLayerLookahead(int layer, uint64_t seq, const SlotJob* jobs, int count)
    {
        if (count <= 0 || layer < 0 || layer >= kMaxLayers || seq == 0ULL)
            return;
        auto& ls = layers_[layer];
        ls.seq_ok.store(true, std::memory_order_relaxed);
        ls.rem_jobs.store(count, std::memory_order_release);
        for (int j = 0; j < count; ++j) {
            if (jobs[j].slot >= 0 && jobs[j].slot < kMaxSlots) {
                const int sIdx = layer * kMaxSlots + jobs[j].slot;
                slotExp_[sIdx].store(jobs[j].expert, std::memory_order_relaxed);
                slotState_[sIdx].store(static_cast<uint8_t>(SlotState::kPending), std::memory_order_release);
            }
        }
        {
            std::lock_guard<std::mutex> lk(bgMu_);
            for (int j = 0; j < count; ++j) {
                SlotJob jb = jobs[j];
                jb.layer = layer;
                jb.seq = seq;
                bgQueue_.push_back(jb);
            }
        }
        if (count == 1)
            bgCv_.notify_one();
        else
            bgCv_.notify_all();
    }

    // Lock-free per-layer completion wait:
    //   - 99% steady-state (done_seq[layer] >= targetSeq): 0 ns acquire load, ZERO mutex lock!
    //   - Slowpath (done_seq[layer] < targetSeq): Dekker seq_cst waiter registration + condvar wait.
    double waitLayer(int layer, uint64_t targetSeq, bool* outOk = nullptr, bool forceLegacyMutex = false)
    {
        if (layer < 0 || layer >= kMaxLayers) {
            if (outOk)
                *outOk = false;
            return 0.0;
        }
        auto& ls = layers_[layer];
        if (!forceLegacyMutex) {
            if (targetSeq == 0ULL || ls.done_seq.load(std::memory_order_acquire) >= targetSeq) {
                fastWaitHits_.fetch_add(1, std::memory_order_relaxed);
                if (outOk)
                    *outOk = ls.seq_ok.load(std::memory_order_acquire);
                return 0.0;
            }
        }
        slowWaitCalls_.fetch_add(1, std::memory_order_relaxed);
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(doneMu_);
        if (targetSeq == 0ULL || ls.done_seq.load(std::memory_order_acquire) >= targetSeq) {
            if (outOk)
                *outOk = ls.seq_ok.load(std::memory_order_acquire);
            return 0.0;
        }
        layerWaiters_.fetch_add(1, std::memory_order_seq_cst);
        if (ls.done_seq.load(std::memory_order_seq_cst) < targetSeq) {
            doneCv_.wait(lk, [&]() {
                return ls.done_seq.load(std::memory_order_acquire) >= targetSeq ||
                       stop_.load(std::memory_order_acquire);
            });
        }
        layerWaiters_.fetch_sub(1, std::memory_order_relaxed);
        if (outOk)
            *outOk = ls.seq_ok.load(std::memory_order_acquire);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    // Urgent demand load (e.g. Exact-Sync Prefill opType=13 or urgent miss):
    //   - Joins in-flight kPending BG loads without duplicate O_DIRECT reads!
    //   - Raises urgentInFlight_ yield-gate so BG yields within <= 512 KiB (0 UFS/NVMe HoL!).
    //   - cnt == 1 fastpath executes directly on caller thread using pre-allocated 4KB staging buffer!
    bool runUrgentSlots(int layer, const SlotJob* jobs, int count)
    {
        // A full op14 can have 8 * 8 distinct cold experts. Never acknowledge
        // a truncated prefix as if every destination had been filled.
        constexpr int kMaxUrgent = 64;
        if (count == 0)
            return true;
        if (!jobs || !started_ || count < 0 || count > kMaxUrgent)
            return false;
        SlotJob urgList[kMaxUrgent]{};
        int nUrg = 0;
        int joinIndices[kMaxUrgent]{};
        int nJoin = 0;

        for (int i = 0; i < count; ++i) {
            const int sl = jobs[i].slot;
            if (layer >= 0 && layer < kMaxLayers && sl >= 0 && sl < kMaxSlots) {
                const int sIdx = layer * kMaxSlots + sl;
                const uint8_t curSt = slotState_[sIdx].load(std::memory_order_acquire);
                const int32_t curExp = slotExp_[sIdx].load(std::memory_order_acquire);
                if (curSt == static_cast<uint8_t>(SlotState::kPending) && jobs[i].expert >= 0 &&
                    curExp == jobs[i].expert) {
                    pendingJoins_.fetch_add(1, std::memory_order_relaxed);
                    joinIndices[nJoin++] = sIdx;
                    continue;
                }
                slotExp_[sIdx].store(jobs[i].expert, std::memory_order_relaxed);
                slotState_[sIdx].store(static_cast<uint8_t>(SlotState::kPending), std::memory_order_release);
            }
            urgList[nUrg++] = jobs[i];
        }

        bool ok = true;
        if (nUrg > 0) {
            if (enableYieldGate_) {
                urgentInFlight_.store(true, std::memory_order_release);
            }
            if (nUrg == 1) {
                urgSingleCalls_.fetch_add(1, std::memory_order_relaxed);
                ok = KirinPreadAllStaged(fd_, urgList[0].dstIon, expBytes_, urgList[0].fileOff, urgLane0Staging_.data(),
                                         urgLane0Staging_.capacity());
                if (ok)
                    totalReads_.fetch_add(1, std::memory_order_relaxed);
                else
                    totalErrs_.fetch_add(1, std::memory_order_relaxed);
            } else {
                urgMultiCalls_.fetch_add(1, std::memory_order_relaxed);
                urgJobsPtr_ = urgList;
                urgCount_ = nUrg;
                urgNextIdx_.store(0, std::memory_order_relaxed);
                urgOk_.store(true, std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lk(urgMu_);
                    urgRemaining_ = kUrgHelpers;
                    ++urgEpoch_;
                }
                urgCvWork_.notify_all();

                // Caller thread executes lane 0 directly with pre-allocated urgLane0Staging_!
                while (true) {
                    const int idx = urgNextIdx_.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= nUrg)
                        break;
                    if (KirinPreadAllStaged(fd_, urgList[idx].dstIon, expBytes_, urgList[idx].fileOff,
                                            urgLane0Staging_.data(), urgLane0Staging_.capacity())) {
                        totalReads_.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        totalErrs_.fetch_add(1, std::memory_order_relaxed);
                        urgOk_.store(false, std::memory_order_relaxed);
                    }
                }
                {
                    std::unique_lock<std::mutex> lk(urgMu_);
                    urgCvDone_.wait(lk, [&]() { return urgRemaining_ == 0; });
                }
                ok = urgOk_.load(std::memory_order_acquire);
            }

            for (int i = 0; i < nUrg; ++i) {
                const int sl = urgList[i].slot;
                if (layer >= 0 && layer < kMaxLayers && sl >= 0 && sl < kMaxSlots) {
                    const int sIdx = layer * kMaxSlots + sl;
                    slotState_[sIdx].store(static_cast<uint8_t>(ok ? SlotState::kReady : SlotState::kFree),
                                           std::memory_order_release);
                }
            }

            if (enableYieldGate_) {
                {
                    std::lock_guard<std::mutex> ylk(yieldMu_);
                    urgentInFlight_.store(false, std::memory_order_release);
                }
                yieldCv_.notify_all();
            }
        }

        for (int j = 0; j < nJoin; ++j) {
            if (!waitSlotIndexReady(joinIndices[j]))
                ok = false;
        }
        return ok;
    }

    void drainAll()
    {
        std::unique_lock<std::mutex> lk(bgMu_);
        bgIdleCv_.wait(lk, [&]() { return (bgQueue_.empty() && bgActiveJobs_ == 0) || stop_.load(); });
    }

    void shutdown()
    {
        if (!started_)
            return;
        drainAll();
        stop_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(bgMu_);
        }
        bgCv_.notify_all();
        {
            std::lock_guard<std::mutex> ylk(yieldMu_);
            urgentInFlight_.store(false, std::memory_order_release);
        }
        yieldCv_.notify_all();
        for (auto& w : bgWorkers_) {
            if (w.joinable())
                w.join();
        }
        bgWorkers_.clear();

        {
            std::lock_guard<std::mutex> lk(urgMu_);
            urgStop_ = true;
        }
        urgCvWork_.notify_all();
        for (auto& helper : urgHelpers_)
            if (helper.joinable())
                helper.join();

        bgStaging_.clear();
        urgLane0Staging_.release();
        for (auto& buf : urgStaging_)
            buf.release();
        started_ = false;
    }

    uint8_t slotState(int layer, int slot) const
    {
        if (layer < 0 || layer >= kMaxLayers || slot < 0 || slot >= kMaxSlots) {
            return static_cast<uint8_t>(SlotState::kFree);
        }
        return slotState_[layer * kMaxSlots + slot].load(std::memory_order_acquire);
    }

    Stats getStats() const
    {
        Stats s{};
        s.totalReads = totalReads_.load(std::memory_order_relaxed);
        s.totalErrs = totalErrs_.load(std::memory_order_relaxed);
        s.lockFreeWaitFastHits = fastWaitHits_.load(std::memory_order_relaxed);
        s.slowWaitCalls = slowWaitCalls_.load(std::memory_order_relaxed);
        s.urgentSingleLaneCalls = urgSingleCalls_.load(std::memory_order_relaxed);
        s.urgentMultiLaneCalls = urgMultiCalls_.load(std::memory_order_relaxed);
        s.pendingJoins = pendingJoins_.load(std::memory_order_relaxed);
        s.bgYieldEvents = bgYieldEvents_.load(std::memory_order_relaxed);
        return s;
    }

    uint64_t totalReads() const { return totalReads_.load(std::memory_order_relaxed); }
    uint64_t totalErrs() const { return totalErrs_.load(std::memory_order_relaxed); }

private:
    struct alignas(64) LayerSeqState {
        std::atomic<uint64_t> done_seq{0};
        std::atomic<int32_t> rem_jobs{0};
        std::atomic<bool> seq_ok{true};
    };

    bool waitSlotIndexReady(int sIdx)
    {
        if (slotState_[sIdx].load(std::memory_order_acquire) == static_cast<uint8_t>(SlotState::kReady)) {
            return true;
        }
        std::unique_lock<std::mutex> lk(slotMu_);
        slotWaiters_.fetch_add(1, std::memory_order_seq_cst);
        if (slotState_[sIdx].load(std::memory_order_seq_cst) == static_cast<uint8_t>(SlotState::kPending)) {
            slotCv_.wait(lk, [&]() {
                return slotState_[sIdx].load(std::memory_order_acquire) != static_cast<uint8_t>(SlotState::kPending) ||
                       stop_.load(std::memory_order_acquire);
            });
        }
        slotWaiters_.fetch_sub(1, std::memory_order_relaxed);
        return slotState_[sIdx].load(std::memory_order_acquire) == static_cast<uint8_t>(SlotState::kReady);
    }

    void urgentHelperLoop(int tid)
    {
        if (!bgCpus_.empty()) {
            KirinPinCurrentThreadToSingleCpu(bgCpus_[tid % bgCpus_.size()]);
        }
        int seenEpoch = 0;
        uint8_t* stg = urgStaging_[tid].data();
        const size_t cap = urgStaging_[tid].capacity();
        while (true) {
            {
                std::unique_lock<std::mutex> lk(urgMu_);
                urgCvWork_.wait(lk, [&]() { return urgStop_ || urgEpoch_ != seenEpoch; });
                if (urgStop_)
                    return;
                seenEpoch = urgEpoch_;
            }
            const SlotJob* jobs = urgJobsPtr_;
            const int cnt = urgCount_;
            while (true) {
                const int idx = urgNextIdx_.fetch_add(1, std::memory_order_relaxed);
                if (idx >= cnt)
                    break;
                if (KirinPreadAllStaged(fd_, jobs[idx].dstIon, expBytes_, jobs[idx].fileOff, stg, cap)) {
                    totalReads_.fetch_add(1, std::memory_order_relaxed);
                } else {
                    totalErrs_.fetch_add(1, std::memory_order_relaxed);
                    urgOk_.store(false, std::memory_order_relaxed);
                }
            }
            // All helpers must leave this epoch before the caller reuses its stack jobs.
            std::lock_guard<std::mutex> lk(urgMu_);
            if (--urgRemaining_ == 0)
                urgCvDone_.notify_one();
        }
    }

    void bgWorkerLoop(int tid, int pinCpu)
    {
        if (pinCpu >= 0) {
            KirinPinCurrentThreadToSingleCpu(pinCpu);
        }
        uint8_t* bgBuf = bgStaging_[static_cast<size_t>(tid)].data();
        const size_t bgCap = bgStaging_[static_cast<size_t>(tid)].capacity() & ~size_t(4095);

        while (true) {
            SlotJob job{};
            {
                std::unique_lock<std::mutex> lk(bgMu_);
                bgCv_.wait(lk, [&]() { return stop_.load(std::memory_order_acquire) || !bgQueue_.empty(); });
                if (stop_.load(std::memory_order_acquire) && bgQueue_.empty())
                    return;
                job = bgQueue_.front();
                bgQueue_.pop_front();
                ++bgActiveJobs_;
            }

            bool ok = (bgBuf != nullptr && bgCap >= 4096ULL);
            size_t pos = 0;
            while (ok && pos < expBytes_) {
                if (enableYieldGate_ && urgentInFlight_.load(std::memory_order_acquire)) {
                    bgYieldEvents_.fetch_add(1, std::memory_order_relaxed);
                    std::unique_lock<std::mutex> ylk(yieldMu_);
                    yieldCv_.wait(ylk, [&]() {
                        return !urgentInFlight_.load(std::memory_order_acquire) ||
                               stop_.load(std::memory_order_acquire);
                    });
                }
                const size_t chunk = std::min(bgCap, expBytes_ - pos);
                size_t got = 0;
                while (got < chunk) {
                    const ssize_t r = ::pread(fd_, bgBuf + got, chunk - got,
                                              job.fileOff + static_cast<off_t>(pos + got));
                    if (r < 0 && errno == EINTR)
                        continue;
                    if (r <= 0) {
                        ok = false;
                        break;
                    }
                    got += static_cast<size_t>(r);
                }
                if (!ok)
                    break;
                std::memcpy(job.dstIon + pos, bgBuf, chunk);
                KirinIoCivacRange(job.dstIon + pos, chunk);
                pos += chunk;
            }

            if (ok)
                totalReads_.fetch_add(1, std::memory_order_relaxed);
            else
                totalErrs_.fetch_add(1, std::memory_order_relaxed);

            if (job.layer >= 0 && job.layer < kMaxLayers && job.slot >= 0 && job.slot < kMaxSlots) {
                const int sIdx = job.layer * kMaxSlots + job.slot;
                slotState_[sIdx].store(static_cast<uint8_t>(ok ? SlotState::kReady : SlotState::kFree),
                                       std::memory_order_seq_cst);
                if (slotWaiters_.load(std::memory_order_seq_cst) > 0) {
                    std::lock_guard<std::mutex> slk(slotMu_);
                    slotCv_.notify_all();
                }
            }

            if (job.layer >= 0 && job.layer < kMaxLayers && job.seq > 0ULL) {
                auto& ls = layers_[job.layer];
                if (!ok)
                    ls.seq_ok.store(false, std::memory_order_release);
                if (ls.rem_jobs.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    ls.done_seq.store(job.seq, std::memory_order_seq_cst);
                    if (layerWaiters_.load(std::memory_order_seq_cst) > 0) {
                        std::lock_guard<std::mutex> dlk(doneMu_);
                        doneCv_.notify_all();
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(bgMu_);
                --bgActiveJobs_;
                if (bgQueue_.empty() && bgActiveJobs_ == 0)
                    bgIdleCv_.notify_all();
            }
        }
    }

    int fd_ = -1;
    size_t expBytes_ = 0;
    int nBgWorkers_ = 2;
    bool started_ = false;
    bool enableYieldGate_ = true;
    std::vector<int> bgCpus_;

    std::atomic<bool> stop_{false};
    std::atomic<bool> urgentInFlight_{false};

    LayerSeqState layers_[kMaxLayers]{};
    std::atomic<uint8_t> slotState_[kMaxLayers * kMaxSlots]{};
    std::atomic<int32_t> slotExp_[kMaxLayers * kMaxSlots]{};

    KirinAlignedStagingBuf urgLane0Staging_;
    static constexpr int kUrgHelpers = 3;
    KirinAlignedStagingBuf urgStaging_[kUrgHelpers];
    std::vector<KirinAlignedStagingBuf> bgStaging_;

    // Background workers
    std::vector<std::thread> bgWorkers_;
    std::mutex bgMu_;
    std::condition_variable bgCv_, bgIdleCv_;
    std::deque<SlotJob> bgQueue_;
    int bgActiveJobs_ = 0;

    // Urgent multi-lane helper
    std::thread urgHelpers_[kUrgHelpers];
    std::mutex urgMu_;
    std::condition_variable urgCvWork_, urgCvDone_;
    int urgEpoch_ = 0;
    bool urgStop_ = false;
    const SlotJob* urgJobsPtr_ = nullptr;
    int urgCount_ = 0;
    std::atomic<int> urgNextIdx_{0};
    std::atomic<bool> urgOk_{true};
    int urgRemaining_ = 0; // under urgMu_

    // Yield gate & completion wait synchronization
    std::mutex yieldMu_;
    std::condition_variable yieldCv_;

    std::mutex doneMu_;
    std::condition_variable doneCv_;
    std::atomic<int> layerWaiters_{0};

    std::mutex slotMu_;
    std::condition_variable slotCv_;
    std::atomic<int> slotWaiters_{0};

    std::atomic<uint64_t> totalReads_{0};
    std::atomic<uint64_t> totalErrs_{0};
    std::atomic<uint64_t> fastWaitHits_{0};
    std::atomic<uint64_t> slowWaitCalls_{0};
    std::atomic<uint64_t> urgSingleCalls_{0};
    std::atomic<uint64_t> urgMultiCalls_{0};
    std::atomic<uint64_t> pendingJoins_{0};
    std::atomic<uint64_t> bgYieldEvents_{0};
};

} // namespace q4mip
