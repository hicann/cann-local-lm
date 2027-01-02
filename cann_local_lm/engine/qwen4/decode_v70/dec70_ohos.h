#pragma once
// Platform-private synchronous transport. The session owns admission and the
// tensor set; the executor borrows them only for the duration of RunSync.
#if defined(__OHOS__) && defined(__aarch64__)
#include "../common_v70/qwen4_thread.h"
#include "dec70_runner_w24_kidlv.h"
#include <neural_network_runtime/neural_network_core.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <hilog/log.h>
#include <cstdio>
#include <dlfcn.h>
#include <linux/dma-heap.h>
#include <mutex>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <thread>

namespace dec70::ohos {
struct ExecutionInterval {
    void begin(const char*) {}
    void finish() {}
    bool ready() const { return true; }
};
class Core {
    // Loading core alone exposes the ABI but leaves the device registry
    // empty. Keep both registration DSOs alive longer than every executor.
    struct Library {
        void* handle;
        explicit Library(const char* name) : handle(dlopen(name, RTLD_LOCAL | RTLD_NOW))
        {
            require(handle, Error::Visibility);
        }
        ~Library() { dlclose(handle); }
        Library(const Library&) = delete;
    } runtime{"libneural_network_runtime.so"}, hiai{"libhiai_foundation.so"};
    using SetCache = int (*)(NN_Tensor*, uint8_t);
    using SetOrder = int (*)(OH_NNCompilation*, const int*, size_t);
    SetCache cache = nullptr;
    SetOrder order = nullptr;

public:
    ExecutionInterval interval;
    size_t device = 0;
    Core()
    {
        const size_t* ids = nullptr;
        uint32_t n = 0;
        require(!OH_NNDevice_GetAllDevicesID(&ids, &n) && ids);
        bool found = false;
        for (u32 i = 0; i < n; ++i) {
            const char* name = nullptr;
            if (!OH_NNDevice_GetName(ids[i], &name) && name && !strcmp(name, "HIAI_F")) {
                device = ids[i];
                found = true;
                break;
            }
        }
        require(found);
        cache = reinterpret_cast<SetCache>(dlsym(hiai.handle, "HMS_HiAITensor_SetCacheStatus"));
        order = reinterpret_cast<SetOrder>(dlsym(hiai.handle, "HMS_HiAIOptions_SetModelDeviceOrder"));
        require(cache && order, Error::Visibility);
        for (auto* fn : {reinterpret_cast<void*>(cache), reinterpret_cast<void*>(order)}) {
            Dl_info info{};
            require(dladdr(fn, &info) && info.dli_fname, Error::Visibility);
            const auto* s = info.dli_fname;
            require(!strcmp(s, "/system/lib64/ndk/libhiai_foundation.so"), Error::Visibility);
        }
    }
    Core(const Core&) = delete;
    bool npuOnly(OH_NNCompilation* c) const
    {
        const int npu = 0;
        return !order(c, &npu, 1);
    }
    void manualCache(NN_Tensor* t) const
    {
        const int rc = cache(t, 2);
        if (rc)
            OH_LOG_Print(LOG_APP, LOG_ERROR, 0, "DEC70", "SetCacheStatus(2) rc=%{public}d", rc);
        require(!rc, Error::Visibility);
    }
};

class Executor {
    OH_NNExecutor* exec = nullptr;
    size_t inputs = 0;
    bool failed = true;
    const ExecutionInterval* interval = nullptr;
    inline static std::atomic<uint64_t> attempts{0};
    enum class SlotState : u32 { Idle = 0, Running = 1, Done = 2, Stop = 3 };
    NN_Tensor** jobIn_ = nullptr;
    size_t jobCount_ = 0;
    NN_Tensor* jobOut_ = nullptr;
    int lastRc_ = 0;
    int64_t lastNs_ = 0;
    uint64_t lastAttempt_ = 0;
    bool logLast_ = false;
    bool inFlight_ = false;
    bool earlyWake_ = false;
    std::atomic<SlotState> slotState_{SlotState::Idle};
    std::atomic<bool> workerSleeping_{false};
    std::mutex slotMtx_;
    std::condition_variable startCv_, doneCv_;
    ::cann_local_lm::qwen4::LargeStackThread slotWorker_;
    void workerLoop(int preferredCpu)
    {
        cpu_set_t mask;
        CPU_ZERO(&mask);
        CPU_SET(preferredCpu, &mask);
        if (sched_setaffinity(0, sizeof(mask), &mask) != 0) {
            CPU_ZERO(&mask);
            for (int c = 4; c <= 17; ++c)
                CPU_SET(c, &mask);
            (void)sched_setaffinity(0, sizeof(mask), &mask);
        }
        using Clock = std::chrono::steady_clock;
        auto idleSince = Clock::now();
        for (;;) {
            const auto cur = slotState_.load(std::memory_order_acquire);
            if (cur == SlotState::Stop)
                return;
            if (cur != SlotState::Running) {
                if (!verbose.load(std::memory_order_relaxed) &&
                    Clock::now() - idleSince < std::chrono::microseconds(250)) {
                    asm volatile("yield" ::: "memory");
                    continue;
                }
                std::unique_lock<std::mutex> lk(slotMtx_);
                workerSleeping_.store(true, std::memory_order_release);
                startCv_.wait(lk, [&] {
                    const auto st = slotState_.load(std::memory_order_acquire);
                    return st == SlotState::Running || st == SlotState::Stop;
                });
                workerSleeping_.store(false, std::memory_order_release);
                if (slotState_.load(std::memory_order_acquire) == SlotState::Stop)
                    return;
                if (slotState_.load(std::memory_order_acquire) != SlotState::Running)
                    continue;
            }
            const auto start = Clock::now();
            const auto rc = OH_NNExecutor_RunSync(exec, jobIn_, jobCount_, &jobOut_, 1);
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
            lastRc_ = rc;
            lastNs_ = ns;
            {
                std::lock_guard<std::mutex> lk(slotMtx_);
                slotState_.store(SlotState::Done, std::memory_order_release);
            }
            doneCv_.notify_one();
            idleSince = Clock::now();
        }
    }

public:
    inline static std::atomic<bool> verbose{true};
    inline static std::atomic<bool> turboEnabled{true};
    inline static std::atomic<int64_t> maxNs{320000000};
    struct EarlyStats {
        u64 earlyWakes = 0, calls = 0;
        double savedTailMs = 0.0, runSyncMs = 0.0;
    };
    EarlyStats stats{};
    std::chrono::steady_clock::time_point earlyReadyAt{};
    Executor(const Executor&) = delete;
    Executor() = default;
    ~Executor()
    {
        if (inFlight_)
            (void)waitIdle();
        if (slotWorker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(slotMtx_);
                slotState_.store(SlotState::Stop, std::memory_order_release);
            }
            startCv_.notify_all();
            slotWorker_.join();
        }
        if (exec)
            OH_NNExecutor_Destroy(&exec);
    }
    // The session retains the checked OMC allocation through destruction.
    // Never re-open an externally writable filename after digest validation.
    void open(const Core& api, const void* image, size_t length, size_t arity, int pinCpu = -1)
    {
        require(!exec && !slotWorker_.joinable() && image && length > 256 &&
                (arity == 44 || arity == 47 || arity == 6) && api.interval.ready());
        interval = &api.interval;
        auto* c = OH_NNCompilation_ConstructWithOfflineModelBuffer(image, length);
        require(c);
        if (!OH_NNCompilation_SetDevice(c, api.device) &&
            !OH_NNCompilation_SetPerformanceMode(c, OH_NN_PERFORMANCE_EXTREME) && api.npuOnly(c) &&
            !OH_NNCompilation_Build(c))
            exec = OH_NNExecutor_Construct(c);
        OH_NNCompilation_Destroy(&c);
        size_t out = 0;
        if (!exec || OH_NNExecutor_GetInputCount(exec, &inputs) || inputs != arity ||
            OH_NNExecutor_GetOutputCount(exec, &out) || out != 1) {
            if (exec)
                OH_NNExecutor_Destroy(&exec);
            inputs = 0;
            throw Error::Invalid;
        }
        slotState_.store(SlotState::Idle, std::memory_order_relaxed);
        const int cpu = (pinCpu >= 0) ? pinCpu : (arity == 6 ? 5 : 14);
        slotWorker_ = ::cann_local_lm::qwen4::LargeStackThread([this, cpu] { workerLoop(cpu); });
        failed = false;
    }
    size_t inputCount() const { return inputs; }
    NN_TensorDesc* descriptor(size_t i) const
    {
        require(exec && i <= inputs);
        return i == inputs ? OH_NNExecutor_CreateOutputTensorDesc(exec, 0) :
                             OH_NNExecutor_CreateInputTensorDesc(exec, i);
    }
    struct Completion {
        int code;
        int64_t ns;
    };
    bool pending() const { return inFlight_; }
    bool slotDone() const { return slotState_.load(std::memory_order_acquire) == SlotState::Done; }
    bool earlyAwake() const { return inFlight_ && earlyWake_; }
    Completion finishWait()
    {
        require(exec && inFlight_);
        using Clock = std::chrono::steady_clock;
        const auto spinUntil = Clock::now() + std::chrono::milliseconds(2);
        while (slotState_.load(std::memory_order_acquire) != SlotState::Done) {
            if (Clock::now() < spinUntil) {
                asm volatile("yield" ::: "memory");
            } else {
                std::unique_lock<std::mutex> lk(slotMtx_);
                doneCv_.wait_for(lk, std::chrono::microseconds(100),
                                 [&] { return slotState_.load(std::memory_order_acquire) == SlotState::Done; });
            }
        }
        const auto doneAt = Clock::now();
        if (earlyWake_ && earlyReadyAt < doneAt) {
            ++stats.earlyWakes;
            stats.savedTailMs += std::chrono::duration<double, std::milli>(doneAt - earlyReadyAt).count();
        }
        const int rc = lastRc_;
        const int64_t ns = lastNs_;
        ++stats.calls;
        if (ns > 0)
            stats.runSyncMs += static_cast<double>(ns) * 1e-6;
        const int64_t capNs = maxNs.load(std::memory_order_relaxed);
        if (logLast_ || rc != 0 || ns > capNs) {
            (void)OH_LOG_Print(
                LOG_APP, LOG_INFO, 0, "DEC70", "NNRT k=%{public}llu arity=%{public}zu rc=%{public}d ns=%{public}lld",
                static_cast<unsigned long long>(lastAttempt_), inputs, int(rc), static_cast<long long>(ns));
        }
        slotState_.store(SlotState::Idle, std::memory_order_release);
        inFlight_ = false;
        earlyWake_ = false;
        failed = rc != 0 || ns <= 0 || ns > capNs;
        return {rc, ns};
    }
    bool waitIdle()
    {
        if (!inFlight_)
            return complete();
        const auto c = finishWait();
        return c.code == 0 && complete();
    }
    template <size_t N>
    bool startTagged(NN_Tensor* (&in)[N], NN_Tensor* out, void* bellLine, u32 expectedTicket, int estUs, int leadUs,
                     const std::function<void()>& whileRunning = {})
    {
        require(exec && !failed && !inFlight_ && inputs == N && out && interval && interval->ready(), Error::Stale);
        for (auto* t : in)
            require(t);
        const u32 tagHi = expectedTicket >> 24;
        const bool useBell = bellLine && (tagHi == 0x5au || tagHi == 0x5eu) &&
                             turboEnabled.load(std::memory_order_relaxed) && !verbose.load(std::memory_order_relaxed);
        failed = true;
        inFlight_ = true;
        earlyWake_ = false;
        const auto k = attempts.fetch_add(1, std::memory_order_relaxed);
        require(k != UINT64_MAX, Error::Overflow);
        lastAttempt_ = k;
        logLast_ = verbose.load(std::memory_order_relaxed);
        if (logLast_) {
            (void)OH_LOG_Print(LOG_APP, LOG_INFO, 0, "DEC70", "EXEC k=%{public}llu arity=%{public}zu",
                               static_cast<unsigned long long>(k), N);
        }
        using Clock = std::chrono::steady_clock;
        const auto launchAt = Clock::now();
        jobIn_ = in;
        jobCount_ = N;
        jobOut_ = out;
        slotState_.store(SlotState::Running, std::memory_order_release);
        if (workerSleeping_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(slotMtx_);
            startCv_.notify_one();
        }
        if (whileRunning) {
            try {
                whileRunning();
            } catch (...) {
                (void)finishWait();
                throw;
            }
        }
        if (!useBell)
            return waitIdle();
        const int sleepUs = std::max(0, estUs - leadUs);
        const auto wakeAt = launchAt + std::chrono::microseconds(sleepUs);
        if (wakeAt > Clock::now() + std::chrono::microseconds(60)) {
            std::unique_lock<std::mutex> lk(slotMtx_);
            if (doneCv_.wait_until(lk, wakeAt,
                                   [&] { return slotState_.load(std::memory_order_acquire) == SlotState::Done; })) {
                lk.unlock();
                return waitIdle();
            }
        }
        const auto cutoff = std::max(wakeAt, Clock::now()) + std::chrono::milliseconds((N == 44 || N == 47) ? 18 : 6);
        while (slotState_.load(std::memory_order_acquire) != SlotState::Done) {
            if (!Arm64Civac{}(bellLine, 64))
                break;
            u32 observed = 0;
            memcpy(&observed, bellLine, 4);
            if (observed == expectedTicket) {
                asm volatile("dsb sy" ::: "memory");
                earlyReadyAt = Clock::now();
                earlyWake_ = true;
                return true;
            }
            if (Clock::now() >= cutoff)
                break;
            asm volatile("yield" ::: "memory");
        }
        return waitIdle();
    }
    template <size_t N>
    Completion run(NN_Tensor* (&in)[N], NN_Tensor* out)
    {
        require(exec && !failed && !inFlight_ && inputs == N && out && interval && interval->ready(), Error::Stale);
        for (auto* t : in)
            require(t);
        failed = true;
        inFlight_ = true;
        earlyWake_ = false;
        const auto k = attempts.fetch_add(1, std::memory_order_relaxed);
        require(k != UINT64_MAX, Error::Overflow);
        lastAttempt_ = k;
        logLast_ = verbose.load(std::memory_order_relaxed);
        if (logLast_) {
            (void)OH_LOG_Print(LOG_APP, LOG_INFO, 0, "DEC70", "EXEC k=%{public}llu arity=%{public}zu",
                               static_cast<unsigned long long>(k), N);
        }
        jobIn_ = in;
        jobCount_ = N;
        jobOut_ = out;
        slotState_.store(SlotState::Running, std::memory_order_release);
        if (workerSleeping_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(slotMtx_);
            startCv_.notify_one();
        }
        return finishWait();
    }
    bool complete() const { return exec && !failed && !inFlight_; }
};

class Tensor {
    NN_Tensor* handle = nullptr;
    int owned = -1;
    void* address = nullptr;
    size_t size = 0;
    bool coherent = false;
    static bool systemHeap(int fd)
    {
        char path[80], line[256];
        snprintf(path, sizeof(path), "/proc/self/fdinfo/%d", fd);
        auto* f = fopen(path, "r");
        char exporter[96]{};
        const int err = f ? 0 : errno;
        if (f) {
            while (fgets(line, sizeof(line), f))
                if (sscanf(line, "exp_name: %95s", exporter) == 1)
                    break;
            fclose(f);
        }
        if (!strcmp(exporter, "system_heap"))
            return true;
        if (f && !exporter[0]) {
            char linkPath[64], kind[96]{};
            snprintf(linkPath, sizeof(linkPath), "/proc/self/fd/%d", fd);
            const auto len = readlink(linkPath, kind, sizeof(kind) - 1);
            if (len > 0 && (!strcmp(kind, "anon_inode:dmabuf") || !strcmp(kind, "anon_inode:[dmabuf]"))) {
                return true;
            }
        }
        OH_LOG_Print(LOG_APP, LOG_ERROR, 0, "DEC70", "unverified DMA-BUF exporter=%{public}s fdinfo=%{public}d",
                     exporter, err);
        return false;
    }

public:
    Tensor() = default;
    Tensor(const Tensor&) = delete;
    ~Tensor()
    {
        if (handle)
            OH_NNTensor_Destroy(&handle);
        if (owned >= 0)
            close(owned);
    }
    void allocate(const Core& api, const Executor& exec, size_t index, size_t n, size_t descriptorBytes,
                  OH_NN_DataType dtype, bool system = false)
    {
        require(!handle && owned < 0 && n >= descriptorBytes && !(n % 64));
        auto* desc = exec.descriptor(index);
        require(desc);
        size_t declared = 0;
        OH_NN_DataType actual{};
        if (!OH_NNTensorDesc_GetByteSize(desc, &declared) && declared == descriptorBytes &&
            !OH_NNTensorDesc_GetDataType(desc, &actual) && actual == dtype) {
            if (system) {
                int heap = open("/dev/dma_heap/system_heap", O_RDWR | O_CLOEXEC);
                if (heap >= 0) {
                    dma_heap_allocation_data req{};
                    req.len = n;
                    req.fd_flags = O_RDWR | O_CLOEXEC;
                    if (!ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &req))
                        owned = static_cast<int>(req.fd);
                    close(heap);
                } else if (!index) {
                    OH_LOG_Print(LOG_APP, LOG_INFO, 0, "DEC70",
                                 "system_heap node errno=%{public}d; checking NNRT exporter", errno);
                }
            }
            // On systems with a restricted heap node use the NNRT ION
            // allocator, but do not assume its backing store or cache mode.
            handle = owned >= 0 ? OH_NNTensor_CreateWithFd(api.device, desc, owned, n, 0) :
                                  OH_NNTensor_CreateWithSize(api.device, desc, n);
        }
        OH_NNTensorDesc_Destroy(&desc);
        int fd = -1;
        size_t offset = 0;
        require(handle && !OH_NNTensor_GetFd(handle, &fd) && fd >= 0 && !OH_NNTensor_GetSize(handle, &size) &&
                    size == n && !OH_NNTensor_GetOffset(handle, &offset) && !offset,
                Error::NoMemory);
        if (owned >= 0) {
            struct stat a {
            }, b{};
            require(!fstat(owned, &a) && !fstat(fd, &b) && a.st_dev == b.st_dev && a.st_ino == b.st_ino);
        } else if (system)
            require(systemHeap(fd), Error::Visibility);
        api.manualCache(handle);
        address = OH_NNTensor_GetDataBuffer(handle);
        if (!address || uintptr_t(address) % (system ? 4096 : 64)) {
            OH_LOG_Print(LOG_APP, LOG_ERROR, 0, "DEC70", "unaligned buffer index=%{public}zu null=%{public}d", index,
                         int(!address));
            throw Error::Visibility;
        }
        coherent = true;
    }
    bool manualCacheBound() const { return coherent; }
    NN_Tensor* get() const
    {
        require(coherent);
        return handle;
    }
    template <class T = uint8_t>
    T* data() const
    {
        require(coherent);
        return static_cast<T*>(address);
    }
    size_t length() const
    {
        require(coherent);
        return size;
    }
    void publish() const { require(coherent && Arm64Civac{}(address, size), Error::Visibility); }
};
} // namespace dec70::ohos
#endif
