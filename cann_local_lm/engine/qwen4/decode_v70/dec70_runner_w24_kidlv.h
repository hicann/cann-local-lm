#pragma once
#include "../common_v70/qwen4_thread.h"
#include "dec70_runner_w32.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <fcntl.h>
#include <mutex>
#include <optional>
#include <string>
#include <sys/mman.h>
#include <vector>
#if defined(__OHOS__) && defined(__aarch64__)
#include <sched.h>
#include <time.h>
#endif
#include <stdlib.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace dec70 {
// Fixed-capacity-independent KDLV envelope emitted by split_kidlv_toc_v4.py.
namespace split_kidlv_toc_v4 {
struct TrunkIndex {
    u32 magic, version, layers, stride;
    TocV4 ar;
    struct Entry {
        u64 start, length;
    } entry[40];
    void validate(u64 indexBytes, u64 fileBytes, u64 lmBytes) const
    {
        require(indexBytes == sizeof(*this) && magic == 0x564c444b && version == 1 && layers == 40 &&
                stride == expertBytes && validToc(ar, sizeof(ar)) && lmBytes == bankBytes(Board::W24, 192, 40));
        u64 cursor = 0;
        for (u32 l = 0; l < 40; ++l) {
            const auto e = entry[l];
            require(e.start == align(cursor, 4096) && e.length == ar.layer[l].end - slab &&
                    fits(e.start, e.length, fileBytes));
            cursor = e.start + e.length;
        }
        require(cursor == fileBytes);
    }
    void validateW3(u64 indexBytes, u64 fileBytes, u64 lmBytes) const
    {
        require(indexBytes == sizeof(*this) && magic == 0x564c444b && version == 1 && layers == 40 &&
                stride == expertBytesW3 && validTocW3Any(ar, sizeof(ar)) &&
                lmBytes == bankBytesW3(Board::W24, 128, 40));
        u64 cursor = 0;
        for (u32 l = 0; l < 40; ++l) {
            const auto e = entry[l];
            require(e.start == align(cursor, 4096) && e.length == ar.layer[l].end - slabW3 &&
                    fits(e.start, e.length, fileBytes));
            cursor = e.start + e.length;
        }
        require(cursor == fileBytes);
    }
};
static_assert(sizeof(TrunkIndex) == 6800);
} // namespace split_kidlv_toc_v4
using split_kidlv_toc_v4::TrunkIndex;

// The supplied digest table is authenticated by the session's sidecar manifest.
// No buffered fallback on OHOS: a failed direct read invalidates this dispatch.
class DirectSlab {
    int fd = -1;
    int layerFds_[40];
    bool perLayer_ = false;
    const Digest* hashes = nullptr;
    const u64 expBytes_;
    const u64 slabBytes_;
    mutable std::atomic<uint8_t> verified_[40 * 256]{};
    mutable std::atomic<uint8_t> digestRecorded_[40 * 256]{};
    mutable Digest recordedDigests_[40 * 256]{};
    mutable u64 headCanary_[40 * 256]{};
    mutable u64 midCanary_[40 * 256]{};
    mutable u64 tailCanary_[40 * 256]{};
    mutable std::atomic<u64> urgentReads_{0};
    mutable std::atomic<u64> lookaheadReads_{0};
    mutable std::atomic<u64> totalReadUs_{0};
    mutable std::atomic<u64> urgentReadUs_{0};
    mutable std::atomic<u64> urgentWallUs_{0};
    static int openDirectReadOnly(const char* path)
    {
#if defined(__OHOS__)
        return open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
#elif defined(O_DIRECT)
        return open(path, O_RDONLY | O_CLOEXEC | O_DIRECT);
#elif defined(F_NOCACHE)
        int f = open(path, O_RDONLY | O_CLOEXEC);
        if (f >= 0 && fcntl(f, F_NOCACHE, 1) < 0) {
            close(f);
            return -1;
        }
        return f;
#else
        (void)path;
        return -1;
#endif
    }
    static bool preadExact(int useFd, void* dst, size_t n, off_t off)
    {
        auto* p = static_cast<uint8_t*>(dst);
        size_t done = 0;
        while (done < n) {
            const ssize_t got = pread(useFd, p + done, n - done, off + static_cast<off_t>(done));
            if (got < 0 && errno == EINTR)
                continue;
            if (got <= 0)
                return false;
            done += static_cast<size_t>(got);
        }
        return true;
    }
    void closeAll()
    {
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
        for (u32 l = 0; l < 40; ++l) {
            if (layerFds_[l] >= 0) {
                close(layerFds_[l]);
                layerFds_[l] = -1;
            }
        }
    }

public:
    DirectSlab(const char* file, const Digest* table, u64 tableBytes, u64 strideBytes = expertBytes)
        : hashes(table), expBytes_(strideBytes), slabBytes_(mul(256u, strideBytes))
    {
        for (u32 l = 0; l < 40; ++l)
            layerFds_[l] = -1;
        require(file && hashes && tableBytes == 40 * 256 * sizeof(Digest) &&
                (expBytes_ == expertBytes || expBytes_ == expertBytesW3));
#if defined(O_DIRECT) || defined(__OHOS__) || defined(F_NOCACHE)
        fd = openDirectReadOnly(file);
        struct stat st {};
        if (fd < 0 || fstat(fd, &st) || st.st_size != static_cast<off_t>(40 * slabBytes_)) {
            closeAll();
            throw Error::Visibility;
        }
#else
        throw Error::Visibility;
#endif
    }
    DirectSlab(const std::string& w3BankDir, const Digest* tableOrNull, u64 tableBytes, u64 strideBytes = expertBytesW3,
               bool aw4Attn = false)
        : perLayer_(true), hashes(tableOrNull), expBytes_(strideBytes), slabBytes_(mul(256u, strideBytes))
    {
        for (u32 l = 0; l < 40; ++l)
            layerFds_[l] = -1;
        require(!w3BankDir.empty() && (expBytes_ == expertBytesW3 || expBytes_ == expertBytes) &&
                ((!hashes && tableBytes == 0) || (hashes && tableBytes == 40 * 256 * sizeof(Digest))));
#if defined(O_DIRECT) || defined(__OHOS__) || defined(F_NOCACHE)
        for (u32 l = 0; l < 40; ++l) {
            char name[32];
            std::snprintf(name, sizeof(name), "/ar_bank_%02u.bin", l);
            const std::string path = w3BankDir + name;
            const int lfd = openDirectReadOnly(path.c_str());
            struct stat st {};
            const u64 expectedEnd = isW3() ? (aw4Attn ? tocW3Aw4.layer[l].end : tocW3.layer[l].end) : toc.layer[l].end;
            if (lfd < 0 || fstat(lfd, &st) || u64(st.st_size) < slabBytes_ || u64(st.st_size) != expectedEnd) {
                if (lfd >= 0)
                    close(lfd);
                closeAll();
                throw Error::Visibility;
            }
            layerFds_[l] = lfd;
        }
#else
        throw Error::Visibility;
#endif
    }
    ~DirectSlab() { closeAll(); }
    DirectSlab(const DirectSlab&) = delete;
    u64 expertStride() const { return expBytes_; }
    bool isW3() const { return expBytes_ == expertBytesW3; }
    bool perLayerMode() const { return perLayer_; }
    bool hasDigestTable() const { return hashes != nullptr; }
    u64 urgentReads() const { return urgentReads_.load(std::memory_order_relaxed); }
    u64 lookaheadReads() const { return lookaheadReads_.load(std::memory_order_relaxed); }
    u64 totalReadUs() const { return totalReadUs_.load(std::memory_order_relaxed); }
    u64 urgentReadUs() const { return urgentReadUs_.load(std::memory_order_relaxed); }
    u64 urgentWallUs() const { return urgentWallUs_.load(std::memory_order_relaxed); }
    void addUrgentWallUs(u64 us) const { urgentWallUs_.fetch_add(us, std::memory_order_relaxed); }
    void resetStats() const
    {
        urgentReads_.store(0, std::memory_order_relaxed);
        lookaheadReads_.store(0, std::memory_order_relaxed);
        totalReadUs_.store(0, std::memory_order_relaxed);
        urgentReadUs_.store(0, std::memory_order_relaxed);
        urgentWallUs_.store(0, std::memory_order_relaxed);
    }
    bool read(u32 layer, u32 expert, void* page, bool lookahead = false, const std::atomic<u32>* urgent = nullptr) const
    {
        require(layer < 40 && expert < 256 && page && !(uintptr_t(page) % 4096));
        const int useFd = perLayer_ ? layerFds_[layer] : fd;
        const off_t baseOff = perLayer_ ? static_cast<off_t>(u64(expert) * expBytes_) :
                                          static_cast<off_t>(u64(layer) * slabBytes_ + u64(expert) * expBytes_);
        if (lookahead)
            lookaheadReads_.fetch_add(1, std::memory_order_relaxed);
        else
            urgentReads_.fetch_add(1, std::memory_order_relaxed);
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = true;
        if (!lookahead || !urgent) {
            ok = preadExact(useFd, page, expBytes_, baseOff);
        } else {
            constexpr size_t kChunk = 524288; // 512 KiB (128 * 4096 B): 3 syscalls/expert, ~300us urgent preemption
            size_t done = 0;
            while (done < expBytes_) {
                for (u32 spin = 0; spin < 200 && urgent->load(std::memory_order_relaxed) > 0; ++spin)
                    usleep(100);
                const size_t step = (expBytes_ - done > kChunk) ? kChunk : (expBytes_ - done);
                if (!preadExact(useFd, static_cast<uint8_t*>(page) + done, step, baseOff + static_cast<off_t>(done))) {
                    ok = false;
                    break;
                }
                done += step;
            }
        }
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0)
                            .count();
        if (us > 0) {
            totalReadUs_.fetch_add(static_cast<u64>(us), std::memory_order_relaxed);
            if (!lookahead)
                urgentReadUs_.fetch_add(static_cast<u64>(us), std::memory_order_relaxed);
        }
        return ok;
    }
    bool readRange(u32 layer, u32 firstExpert, u32 count, void* dst, bool lookahead = false) const
    {
        require(layer < 40 && count > 0 && firstExpert + count <= 256 && dst && !(uintptr_t(dst) % 4096));
        const int useFd = perLayer_ ? layerFds_[layer] : fd;
        const off_t baseOff = perLayer_ ? static_cast<off_t>(u64(firstExpert) * expBytes_) :
                                          static_cast<off_t>(u64(layer) * slabBytes_ + u64(firstExpert) * expBytes_);
        const size_t totalBytes = static_cast<size_t>(u64(count) * expBytes_);
        if (lookahead)
            lookaheadReads_.fetch_add(count, std::memory_order_relaxed);
        else
            urgentReads_.fetch_add(count, std::memory_order_relaxed);
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = preadExact(useFd, dst, totalBytes, baseOff);
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0)
                            .count();
        if (us > 0) {
            totalReadUs_.fetch_add(static_cast<u64>(us), std::memory_order_relaxed);
            if (!lookahead)
                urgentReadUs_.fetch_add(static_cast<u64>(us), std::memory_order_relaxed);
        }
        return ok;
    }
    double measurePageCacheMincorePct(u32 sampleLayers = 4) const
    {
        const long psRaw = sysconf(_SC_PAGESIZE);
        if (psRaw <= 0)
            return 0.0;
        const size_t ps = static_cast<size_t>(psRaw);
        constexpr u64 kSampleBytes = 16ULL * MiB;
        const size_t rawLen = static_cast<size_t>(std::min<u64>(kSampleBytes, slabBytes_));
        const size_t mapLen = (rawLen / ps) * ps;
        if (!mapLen)
            return 0.0;
        const size_t nPages = mapLen / ps;
        const u32 count = perLayer_ ? std::min<u32>(std::max<u32>(sampleLayers, 1u), 40u) : 1u;
#if defined(__APPLE__)
        std::vector<char> vec(nPages, 0);
#else
        std::vector<unsigned char> vec(nPages, 0);
#endif
        u64 resident = 0, total = 0;
        for (u32 l = 0; l < count; ++l) {
            const int useFd = perLayer_ ? layerFds_[l] : fd;
            if (useFd < 0)
                continue;
            void* m = mmap(nullptr, mapLen, PROT_READ, MAP_SHARED, useFd, 0);
            if (m == MAP_FAILED)
                continue;
            if (mincore(m, mapLen, vec.data()) == 0) {
                for (size_t i = 0; i < nPages; ++i) {
                    if (vec[i] & 1)
                        ++resident;
                }
                total += nPages;
            }
            munmap(m, mapLen);
        }
        return total ? (100.0 * double(resident) / double(total)) : 0.0;
    }
    void evictPageCache(u32 layer) const
    {
#if defined(POSIX_FADV_DONTNEED)
        const int useFd = perLayer_ ? ((layer < 40u) ? layerFds_[layer] : -1) : fd;
        if (useFd >= 0) {
            (void)posix_fadvise(useFd, 0, 0, POSIX_FADV_DONTNEED);
        }
#else
        (void)layer;
#endif
    }
    void recordVerified(u32 layer, u32 expert, const void* page, const Digest* computed = nullptr) const
    {
        require(layer < 40 && expert < 256 && page);
        const u32 idx = layer * 256 + expert;
        const auto* b = static_cast<const uint8_t*>(page);
        u64 h = 0, m = 0, t = 0;
        memcpy(&h, b, 8);
        memcpy(&m, b + (expBytes_ / 2), 8);
        memcpy(&t, b + expBytes_ - 8, 8);
        headCanary_[idx] = h;
        midCanary_[idx] = m;
        tailCanary_[idx] = t;
        if (computed) {
            recordedDigests_[idx] = *computed;
            digestRecorded_[idx].store(1, std::memory_order_release);
        }
        verified_[idx].store(1, std::memory_order_release);
    }
    bool checkVerifiedCanary(u32 layer, u32 expert, const void* page) const
    {
        require(layer < 40 && expert < 256 && page);
        const u32 idx = layer * 256 + expert;
        if (!verified_[idx].load(std::memory_order_acquire))
            return false;
        const auto* b = static_cast<const uint8_t*>(page);
        u64 h = 0, m = 0, t = 0;
        memcpy(&h, b, 8);
        memcpy(&m, b + (expBytes_ / 2), 8);
        memcpy(&t, b + expBytes_ - 8, 8);
        return h == headCanary_[idx] && m == midCanary_[idx] && t == tailCanary_[idx];
    }
    bool hasRecordedDigest(u32 layer, u32 expert) const
    {
        require(layer < 40 && expert < 256);
        return digestRecorded_[layer * 256 + expert].load(std::memory_order_acquire) != 0;
    }
    Digest recordedDigest(u32 layer, u32 expert) const
    {
        require(layer < 40 && expert < 256 && hasRecordedDigest(layer, expert));
        return recordedDigests_[layer * 256 + expert];
    }
    Digest expected(u32 layer, u32 expert) const
    {
        require(layer < 40 && expert < 256 && hashes);
        return hashes[layer * 256 + expert];
    }
};

// Runtime subrange operations, never DMA_BUF_IOCTL_SYNC while an executor is live.
struct Arm64Civac {
    bool operator()(void* p, u64 n) const
    {
        if (!p || uintptr_t(p) % 64 || !n || n % 64)
            return false;
#if defined(__aarch64__) && defined(__OHOS__)
        for (u64 off = 0; off < n; off += 64)
            asm volatile("dc civac, %0" ::"r"(static_cast<uint8_t*>(p) + off) : "memory");
        asm volatile("dsb sy" ::: "memory");
        return true;
#else
        throw Error::Visibility;
#endif
    }
};
// Device builds always perform the real cache operation. Host oracles model
// publication at this same boundary (including failure and delayed completion).
template <class Device>
inline bool flushRange(Device& io, void* p, u64 n)
{
#if defined(__OHOS__)
    (void)io;
    return Arm64Civac{}(p, n);
#else
    return io.civac(p, n);
#endif
}
struct LoadJob {
    Ticket ticket;
    u32 layer, slot, expert;
};
struct Choice {
    u32 slot, expert;
    float weight;
};
struct Route {
    Choice lanes[64];
    bool exactRow0;
};

template <class Dev, class Src, class = void>
struct HasFastExpertRead : std::false_type {};
template <class Dev, class Src>
struct HasFastExpertRead<Dev, Src,
                         std::void_t<decltype(std::declval<Dev&>().readAndVerifyExpert(
                             std::declval<Src&>(), u32{}, u32{}, static_cast<void*>(nullptr), bool{}))>>
    : std::true_type {};
template <class Dev, class = void>
struct HasDeferLookaheadQuiesce : std::false_type {};
template <class Dev>
struct HasDeferLookaheadQuiesce<Dev, std::void_t<decltype(std::declval<Dev&>().deferLookaheadQuiesce())>>
    : std::true_type {};
class ExpertLayer;
template <class Dev, class = void>
struct HasUrgentBatchLoad : std::false_type {};
template <class Dev>
struct HasUrgentBatchLoad<Dev, std::void_t<decltype(std::declval<Dev&>().loadUrgentBatch(
                                   std::declval<ExpertLayer&>(), static_cast<const LoadJob*>(nullptr), u32{}))>>
    : std::true_type {};
template <class Src, class = void>
struct HasUrgentWallStats : std::false_type {};
template <class Src>
struct HasUrgentWallStats<Src, std::void_t<decltype(std::declval<const Src&>().addUrgentWallUs(u64{}))>>
    : std::true_type {};

struct AlignedExpertStaging {
    void* ptr = nullptr;
    AlignedExpertStaging() { require(!posix_memalign(&ptr, 4096, expertBytes), Error::NoMemory); }
    ~AlignedExpertStaging() { free(ptr); }
    AlignedExpertStaging(const AlignedExpertStaging&) = delete;
};
inline void* threadExpertStagingPage()
{
    thread_local AlignedExpertStaging buf;
    return buf.ptr;
}

// The layer mutex serializes only lease/table changes. In particular, no
// storage operation, slot memcpy or cache walk holds it across other slots.
class ExpertLayer {
    struct Entry {
        std::optional<SlotLease> lease;
        u64 generation = 0;
        u32 expert = 0, requested = 0;
        bool pinned = false;
    } entries[224];
    std::mutex mutex;
    std::condition_variable readyCv_;
    uint8_t* bank = nullptr;
    u32 layer = 0, C = 0, writers = 0;
    u64 stride_ = expertBytes, dispatch = 0, counter = 0;
    bool poisoned = false;
    void check(bool ok, Error e = Error::Stale)
    {
        if (!ok) {
            poisoned = true;
            throw e;
        }
    }
    Entry& entry(u32 s)
    {
        check(!poisoned && s < C);
        return entries[s];
    }

public:
    u64 expertStride() const { return stride_; }
    bool isW3() const { return stride_ == expertBytesW3; }
    void bind(u32 l, u32 slots, uint8_t* base, u64 n, const PlannerLayer& plan, bool w3Experts = false,
              bool aw4Attn = false)
    {
        std::lock_guard<std::mutex> guard(mutex);
        const u64 expBytes = w3Experts ? expertBytesW3 : expertBytes;
        const u64 expectedBank = w3Experts ? bankBytesW3For(Board::W24, slots, l, aw4Attn) :
                                             bankBytes(Board::W24, slots, l);
        require(!bank && base && !(uintptr_t(base) % 4096) && l < 40 && capacityFor(Board::W24, slots, w3Experts) &&
                n == expectedBank && !plan.quarantined && !plan.pending && !plan.inflight);
        bank = base;
        C = slots;
        layer = l;
        stride_ = expBytes;
        for (u32 s = 0; s < C; ++s) {
            auto& e = entries[s];
            if (w3Experts && plan.slot[s] == -1) {
                require(plan.ages[s] == 0 && !(plan.pins[s / 32] & (1u << (s % 32))));
                e.expert = 256u; // unseeded overlay slot; never hits until verified load()
                e.generation = plan.slotGen[s];
                e.pinned = false;
            } else {
                require(plan.slot[s] >= 0 && plan.slot[s] < 256);
                e.expert = static_cast<u32>(plan.slot[s]);
                e.generation = plan.slotGen[s];
                require(plan.inverse[e.expert] == int32_t(s));
                e.pinned = (plan.pins[s / 32] >> (s % 32)) & 1;
            }
            if (e.generation > counter)
                counter = e.generation;
            e.lease.emplace(l, s, C, e.generation, stride_);
        }
    }
    void begin(u64 seq, bool keepPins = true)
    {
        std::lock_guard<std::mutex> guard(mutex);
        check(bank && !poisoned && !writers && seq > dispatch);
        for (u32 s = 0; s < C; ++s) {
            check(entries[s].lease->state() == Slot::Available);
            if (!keepPins)
                entries[s].pinned = false;
        }
        dispatch = seq;
    }
    template <class Device>
    void waitAndBegin(u64 seq, bool keepPins, Device& io)
    {
        std::unique_lock<std::mutex> guard(mutex);
        while (writers > 0 && !poisoned && io.inTime()) {
            readyCv_.wait_for(guard, std::chrono::microseconds(200));
        }
        check(bank && !poisoned && !writers && io.inTime() && seq > dispatch);
        for (u32 s = 0; s < C; ++s) {
            check(entries[s].lease->state() == Slot::Available);
            if (!keepPins)
                entries[s].pinned = false;
        }
        dispatch = seq;
    }
    bool hit(u32 slot, u32 expert)
    {
        std::lock_guard<std::mutex> guard(mutex);
        auto& e = entry(slot);
        return expert < 256 && e.lease->state() == Slot::Available && e.expert == expert;
    }
    bool reserve(u64 seq, u32 slot, u32 expert, LoadJob& job)
    {
        std::lock_guard<std::mutex> guard(mutex);
        auto& e = entry(slot);
        check(seq && seq == dispatch && expert < 256 && counter < UINT64_MAX);
        Ticket t{seq, ++counter};
        if (!e.lease->reserve(t, e.pinned, false))
            return false;
        e.requested = expert;
        job = {t, layer, slot, expert};
        ++writers;
        return true;
    }
    void quarantine(u32 slot)
    {
        std::lock_guard<std::mutex> guard(mutex);
        poisoned = true;
        if (slot < C)
            entries[slot].lease->quarantine();
        readyCv_.notify_all();
    }
    // Source::read is blocking; every worker has a separately allocated page set.
    // The backend's staging acquire, digest and deadline are checked *before* copy.
    template <class Source, class Device>
    void load(LoadJob job, Source& src, Device& io, bool lookahead)
    {
        try {
            void* page = threadExpertStagingPage();
            require(job.layer == layer && job.slot < C && job.expert < 256 && io.inTime(), Error::Visibility);
            if constexpr (HasFastExpertRead<Device, Source>::value) {
                require(io.readAndVerifyExpert(src, layer, job.expert, page, lookahead), Error::Visibility);
            } else {
                require(src.read(layer, job.expert, page) && io.acquireStaging(page, stride_) &&
                            matches(io.hash(page, stride_), src.expected(layer, job.expert)),
                        Error::Visibility);
            }
            Span span{};
            {
                std::lock_guard<std::mutex> guard(mutex);
                auto& e = entry(job.slot);
                check(io.inTime() && job.ticket.dispatch == dispatch && e.requested == job.expert);
                span = e.lease->beginCopy(job.ticket, stride_, uintptr_t(page) % 4096 == 0, true);
                check(span.end() <= mul(C, stride_));
            }
            auto* dst = bank + span.start.n;
            memcpy(dst, page, span.size.n);
            require(flushRange(io, dst, span.size.n), Error::Visibility);
            std::lock_guard<std::mutex> guard(mutex);
            auto& e = entry(job.slot);
            check(job.ticket.dispatch == dispatch && io.inTime());
            e.lease->publish(job.ticket, span.size.n / 64, true);
            e.generation = job.ticket.request;
            e.expert = job.expert;
            if (lookahead) {
                check(io.loadDone(job)); // enqueue only, never re-enter the layer
                e.lease->feedback(job.ticket);
            }
            if (--writers == 0)
                readyCv_.notify_all();
        } catch (...) {
            quarantine(job.slot);
            throw;
        }
    }
    void execute(u64 seq, u32 slot, u32 expert)
    {
        std::lock_guard<std::mutex> guard(mutex);
        auto& e = entry(slot);
        check(seq == dispatch && expert < 256 && e.expert == expert);
        e.lease->execute(seq, e.generation);
    }
    bool executeAllHits(u64 seq, const u32* slots, const u32* experts, u32 n)
    {
        std::lock_guard<std::mutex> guard(mutex);
        check(seq == dispatch && !poisoned);
        for (u32 i = 0; i < n; ++i) {
            auto& e = entry(slots[i]);
            if (experts[i] >= 256 || e.lease->state() != Slot::Available || e.expert != experts[i])
                return false;
        }
        for (u32 i = 0; i < n; ++i) {
            auto& e = entry(slots[i]);
            e.lease->execute(seq, e.generation);
        }
        return true;
    }
    // A validated later TX (or successful RunSync with no mailbox error) is
    // the host's proof that the dependent NPU ACK poll really completed.
    void retire(u64 seq, u32 slot, Control tx, u32 mode, u32 rows, u32 pos, u32 later, bool complete)
    {
        std::lock_guard<std::mutex> guard(mutex);
        auto& e = entry(slot);
        check(seq == dispatch && (complete || (later > layer && later < 40)));
        e.lease->afterAck(seq, tx, mode, rows, pos, true, true, true);
        e.lease->retire(seq, complete, later);
    }
    void retireBatch(u64 seq, const u32* slots, u32 n, Control tx, u32 mode, u32 rows, u32 pos, u32 later,
                     bool complete)
    {
        if (!n)
            return;
        std::lock_guard<std::mutex> guard(mutex);
        check(seq == dispatch && (complete || (later > layer && later < 40)));
        for (u32 i = 0; i < n; ++i) {
            auto& e = entry(slots[i]);
            e.lease->afterAck(seq, tx, mode, rows, pos, true, true, true);
            e.lease->retire(seq, complete, later);
        }
    }
    bool ready()
    {
        std::lock_guard<std::mutex> guard(mutex);
        if (writers || poisoned || !bank)
            return false;
        for (u32 s = 0; s < C; ++s)
            if (entries[s].lease->state() != Slot::Available)
                return false;
        return true;
    }
};

// Adapter for a policy-bound Ki-DLV runtime. The planner may schedule jobs
// on other slots via reserve/load. It must join all outstanding work on stop.
template <class Runtime, class Source>
class KidlvResponder {
    Runtime& io;
    Source& src;
    std::unique_ptr<ExpertLayer[]> layers{new ExpertLayer[40]};
    const u32 C;
    const bool w3_;
    u64 dispatch = 0;
    u32 held[64]{}, count = 0;
    Control previous{};
    bool poisoned = false, exact = false, lookaheadDeferred_ = false;
#if defined(__OHOS__) && defined(__aarch64__)
    std::mutex respMtx_;
    std::condition_variable respStartCv_, respDoneCv_;
    std::atomic<bool> passFinished_{false};
    bool respStop_ = false, respHasPass_ = false, respPassDone_ = true, respServed_ = false, passKeepPins_ = true;
    uint8_t* passBase_ = nullptr;
    Mailbox passBox_{};
    u32 passMode_ = 0, passRows_ = 0, passPos_ = 0;
    ::cann_local_lm::qwen4::LargeStackThread respThread_;
#endif
    void retire(u32 mode, u32 rows, u32 pos, u32 later, bool complete)
    {
        if (count) {
            layers[previous.layer].retireBatch(dispatch, held, count, previous, mode, rows, pos, later, complete);
            count = 0;
        }
    }
    void service(uint8_t* base, Mailbox box, u32 mode, u32 rows, u32 pos, bool keepPins,
                 const std::atomic<bool>& finished)
    {
        auto *tx = base + bytes(box.tx).n, *rx = base + bytes(box.rx).n;
        auto *logits = base + bytes(box.logits).n, *result = base + bytes(box.response).n;
        for (u32 l = 0; l < 40; ++l) {
            layers[l].waitAndBegin(dispatch, keepPins, io);
            Control t{};
            for (;;) {
                require(io.inTime() && !finished.load(std::memory_order_acquire) && flushRange(io, tx, 64),
                        Error::Visibility);
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                memcpy(&t, tx, sizeof(t));
                if (t.seq != l)
                    break;
#if defined(__aarch64__)
                for (int sp = 0; sp < 8; ++sp)
                    asm volatile("yield" ::: "memory");
#endif
            }
            require(validControl(t, mode, l, rows, pos), Error::Stale);
            require(flushRange(io, logits, rows * 1024), Error::Visibility);
            float scores[8 * 256];
            memcpy(scores, logits, rows * 1024);
            for (u32 i = 0; i < rows * 256; ++i)
                require(__builtin_isfinite(scores[i]));
            retire(mode, rows, pos, l, false);
            Route route{};
            auto& layer = layers[l];
            require(io.route(t, scores, rows, route, layer, dispatch) && (mode != 0 || route.exactRow0));
            exact = exact && route.exactRow0;
            const u32 n = mode == 0 ? 64 : 512;
            memset(result, 0, n);
            int32_t used[224];
            memset(used, 0xff, sizeof(used));
            u32 uSlots[64], uExperts[64], uCount = 0;
            for (u32 i = 0; i < rows * 8; ++i) {
                const auto a = route.lanes[i];
                require(a.slot < C && a.expert < 256 && __builtin_isfinite(a.weight) && a.weight >= 0);
                for (u32 j = i & ~7u; j < i; ++j)
                    require(route.lanes[j].slot != a.slot);
                if (used[a.slot] < 0) {
                    uSlots[uCount] = a.slot;
                    uExperts[uCount] = a.expert;
                    ++uCount;
                    used[a.slot] = a.expert;
                } else
                    require(u32(used[a.slot]) == a.expert);
                memcpy(result + 4 * i, &a.slot, 4);
                memcpy(result + 4 * (box.weightDelta.n + i), &a.weight, 4);
            }
            if (layer.executeAllHits(dispatch, uSlots, uExperts, uCount)) {
                memcpy(held, uSlots, uCount * sizeof(u32));
                count = uCount;
            } else {
                LoadJob missJobs[64]{};
                u32 missCount = 0;
                for (u32 k = 0; k < uCount; ++k) {
                    if (!layer.hit(uSlots[k], uExperts[k])) {
                        require(layer.reserve(dispatch, uSlots[k], uExperts[k], missJobs[missCount]), Error::Stale);
                        ++missCount;
                    }
                }
                if (missCount) {
                    const auto tUrg0 = std::chrono::steady_clock::now();
                    if constexpr (HasUrgentBatchLoad<Runtime>::value) {
                        require(io.loadUrgentBatch(layer, missJobs, missCount), Error::Visibility);
                    } else {
                        for (u32 m = 0; m < missCount; ++m)
                            layer.load(missJobs[m], src, io, false);
                    }
                    if constexpr (HasUrgentWallStats<Source>::value) {
                        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - tUrg0)
                                            .count();
                        if (us > 0)
                            src.addUrgentWallUs(static_cast<u64>(us));
                    }
                }
                for (u32 k = 0; k < uCount; ++k) {
                    layer.execute(dispatch, uSlots[k], uExperts[k]);
                    held[count++] = uSlots[k];
                }
            }
            previous = t;
            require(flushRange(io, result, n) && io.inTime(), Error::Visibility);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            memcpy(rx, &t.seq, 4);
            require(flushRange(io, rx, 64), Error::Visibility);
        }
    }

public:
    KidlvResponder(Runtime& rt, Source& slab, u32 slots, const W24PlannerSnapshot& plan, bool w3Experts = false,
                   bool aw4Attn = false)
        : io(rt), src(slab), C(slots), w3_(w3Experts)
    {
        require(capacityFor(Board::W24, C, w3_));
        for (u32 l = 0; l < 40; ++l) {
            require(io.nonCached(l), Error::Visibility);
            layers[l].bind(l, C, io.bank(l), io.bankSize(l), plan.layer[l], w3_, aw4Attn);
        }
#if defined(__OHOS__) && defined(__aarch64__)
        respThread_ = ::cann_local_lm::qwen4::LargeStackThread([this] {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(18, &mask);
            (void)sched_setaffinity(0, sizeof(mask), &mask);
            for (;;) {
                uint8_t* base = nullptr;
                Mailbox box{};
                u32 mode = 0, rows = 0, pos = 0;
                bool keepPins = true;
                {
                    std::unique_lock<std::mutex> lk(respMtx_);
                    respStartCv_.wait(lk, [&] { return respStop_ || respHasPass_; });
                    if (respStop_)
                        return;
                    respHasPass_ = false;
                    base = passBase_;
                    box = passBox_;
                    mode = passMode_;
                    rows = passRows_;
                    pos = passPos_;
                    keepPins = passKeepPins_;
                }
                bool ok = false;
                try {
                    service(base, box, mode, rows, pos, keepPins, passFinished_);
                    ok = true;
                } catch (...) {
                    io.cancelLoads();
                }
                {
                    std::lock_guard<std::mutex> lk(respMtx_);
                    respServed_ = ok;
                    respPassDone_ = true;
                }
                respDoneCv_.notify_one();
            }
        });
#endif
    }
    ~KidlvResponder()
    {
#if defined(__OHOS__) && defined(__aarch64__)
        passFinished_.store(true, std::memory_order_release);
        if (respThread_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(respMtx_);
                respStop_ = true;
            }
            respStartCv_.notify_all();
            respThread_.join();
        }
#endif
        (void)io.quiesce();
    }
    bool exactRow0() const { return exact; }
    bool target(Buffers b)
    {
        require(!poisoned && !count, Error::Stale);
        poisoned = true;
        auto* h = b.targetCmd->header;
        const u32 mode = h[31], rows = mode == 0 ? 1 : h[28], pos = h[1];
        require(h[19] == 128 && h[0] == 40 && !h[18] && !h[29]);
        bool canDefer = false;
        if constexpr (HasDeferLookaheadQuiesce<Runtime>::value) {
            canDefer = io.deferLookaheadQuiesce();
        }
        if (mode == 3) {
            require(io.quiesce(), Error::Stale);
            if (lookaheadDeferred_) {
                for (u32 l = 0; l < 40; ++l)
                    require(layers[l].ready(), Error::Stale);
                lookaheadDeferred_ = false;
            }
            require(io.runTarget(b), Error::Visibility); // rollback never has a mailbox
        } else {
            if (!canDefer) {
                require(io.quiesce(), Error::Stale);
            }
            require((mode == 0 || mode == 2) && rows && rows <= 8 && fits(pos, rows, maxCtx));
            const Mailbox box = mode == 0 ? ar : verify;
            auto* base = box.inState ? reinterpret_cast<uint8_t*>(b.state) : reinterpret_cast<uint8_t*>(b.y);
            for (auto off : {box.tx, box.rx}) {
                auto* line = base + bytes(off).n;
                memset(line, 0, 64);
                require(flushRange(io, line, 64), Error::Visibility);
            }
            exact = true;
            ++dispatch;
            const bool keepPins = dispatch == 1 && mode == 0 && pos % 8 != 0;
            io.arm();
            bool served = false;
            bool ok = false;
#if defined(__OHOS__) && defined(__aarch64__)
            passFinished_.store(false, std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(respMtx_);
                passBase_ = base;
                passBox_ = box;
                passMode_ = mode;
                passRows_ = rows;
                passPos_ = pos;
                passKeepPins_ = keepPins;
                respServed_ = false;
                respPassDone_ = false;
                respHasPass_ = true;
            }
            respStartCv_.notify_one();
            try {
                ok = io.runTarget(b);
            } catch (...) {
                io.cancelLoads();
            }
            passFinished_.store(true, std::memory_order_release);
            {
                std::unique_lock<std::mutex> lk(respMtx_);
                respDoneCv_.wait(lk, [&] { return respPassDone_; });
                served = respServed_;
            }
#else
            std::atomic<bool> finished{false};
            ::cann_local_lm::qwen4::LargeStackThread responder([&] {
                try {
                    service(base, box, mode, rows, pos, keepPins, finished);
                    served = true;
                } catch (...) {
                    io.cancelLoads();
                }
            });
            try {
                ok = io.runTarget(b);
            } catch (...) {
                io.cancelLoads();
            }
            finished.store(true, std::memory_order_release);
            responder.join();
#endif
            retire(mode, rows, pos, 40, true);
            const bool deferQuiesce = ok && served && canDefer;
            if (deferQuiesce) {
                require(io.acquire(b.y + 10304, 128), Error::Visibility);
                lookaheadDeferred_ = true;
            } else {
                const bool joined = io.quiesce();
                require(ok && joined && served && io.acquire(b.y + 10304, 128), Error::Visibility);
                for (u32 l = 0; l < 40; ++l)
                    require(layers[l].ready(), Error::Stale);
                lookaheadDeferred_ = false;
            }
            int64_t status, cycles;
            memcpy(&cycles, b.y + 10304, 8);
            memcpy(&status, b.y + 10304 + 2 * (mode == 0 ? 5 : 13), 8);
            require(cycles > 0 && status >= 0, Error::Visibility);
        }
        poisoned = false;
        return true;
    }
};

// Wide mcap=6, hold_cap=4, keep_anchor=false. Tentative positions are not
// committed positions. Reverify against the exact-row bit from this pass only.
template <class Device>
class R8Policy {
    Device& device;
    u32 tent[7]{}, m = 0, consecutive = 0;

public:
    explicit R8Policy(Device& dev) : device(dev) {}
    bool holds() const { return true; }
    u32 tentatives(u32* dst, u32 K) const
    {
        require(m <= K && K <= 7);
        memcpy(dst, tent, 4 * m);
        return m;
    }
    Step decide(const u32* x, const u32* g, u32 S)
    {
        require(S && S <= 8 && m < S);
        Step r{};
        r.S = S;
        const u32 K = S - 1;
        while (r.matched < K && r.matched + 1 < m + 6 && g[r.matched] == x[r.matched + 1])
            ++r.matched;
        const u32 prefix = r.matched < m ? r.matched : m;
        const bool direct = !prefix;
        const u32 chain = prefix == m ? r.matched : prefix;
        r.chainRows = chain + 1;
        r.nextDraftAnchor = g[chain];
        r.E = direct ? 1 : prefix;
        for (u32 j = 0; j < r.E; ++j)
            r.emitted[j] = direct ? g[0] : x[j + 1];
        const bool held = direct && K && consecutive < 4 && !device.exactRow0();
        if (held) {
            ++consecutive;
            r.E = 0;
            r.tentative[r.tentativeCount++] = g[0];
        } else
            consecutive = 0;
        if (prefix || (!m && chain)) {
            for (u32 j = (m ? m : 1) + 1; j <= chain && r.tentativeCount < K; ++j)
                r.tentative[r.tentativeCount++] = x[j];
            if (r.tentativeCount < K)
                r.tentative[r.tentativeCount++] = r.nextDraftAnchor;
        }
        m = r.tentativeCount;
        memcpy(tent, r.tentative, m * 4);
        return r;
    }
};
} // namespace dec70
