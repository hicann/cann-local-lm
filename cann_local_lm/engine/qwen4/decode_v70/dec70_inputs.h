#pragma once
#include "../common_v70/qwen4_thread.h"
#include "dec70_private_abi.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__OHOS__) && defined(__aarch64__)
#include <sched.h>
#endif
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <fcntl.h>
#include <mutex>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

namespace dec70 {
// The owner keeps the checked, read-only FDs and codebook alive. Cold-cleared
// demand-paged caches avoid repeated UFS random reads without prompt prewarm
// and keep RSS strictly bounded even on W24.
struct PleMeta {
    u32 magic, version, eos, rows;
    float scale;
    u32 pad;
    u64 multiplier[3], size[16], offset[16];
};
struct PleShard {
    int fd;
    u64 offset, fileBytes;
};
struct CodebookHeader {
    char magic[8];
    u32 version, vocabulary, rank, stride, k, reserved;
    u64 pre, suc, total, pad;
};
struct CodeRow {
    int8_t q[256];
    float scale;
};
struct SelectorStats {
    u64 positions = 0, flipped = 0;
    double sumAbsDot = 0.0, sumMargin = 0.0;
};
static_assert(sizeof(PleMeta) == 304 && sizeof(CodebookHeader) == 64 && sizeof(CodeRow) == 260);

class DecodeInputs {
    struct AnonMap {
        uint8_t* ptr = nullptr;
        size_t len = 0;
        AnonMap() = default;
        AnonMap(const AnonMap&) = delete;
        AnonMap& operator=(const AnonMap&) = delete;
        void alloc(size_t bytes)
        {
            release();
#ifdef MAP_ANONYMOUS
            constexpr int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#else
            constexpr int flags = MAP_PRIVATE | MAP_ANON;
#endif
            void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, flags, -1, 0);
            require(p != MAP_FAILED, Error::NoMemory);
            ptr = static_cast<uint8_t*>(p);
            len = bytes;
        }
        void release()
        {
            if (ptr) {
                munmap(ptr, len);
                ptr = nullptr;
                len = 0;
            }
        }
        ~AnonMap() { release(); }
    };

    // 8-way set-associative demand-paged caches:
    //   PLE: 16 heads * 2048 sets * 8 ways = 262,144 rows (32 MiB virtual payload, 1 MiB tags)
    //   Emb: 512 sets * 8 ways = 4,096 tokens (16 MiB virtual payload, 16 KiB tags)
    // Because kWays == 8 >= max batch S == 8, a single batch can never exhaust
    // unpinned ways in any set. clearSessionCache() clears only the 1.02 MiB tags.
    static constexpr u32 kPleSets = 2048u;
    static constexpr u32 kPleSetMask = kPleSets - 1u;
    static constexpr u32 kPleWays = 8u;
    static constexpr u32 kPleSlots = 16u * kPleSets * kPleWays;
    static constexpr u32 kEmbSets = 512u;
    static constexpr u32 kEmbSetMask = kEmbSets - 1u;
    static constexpr u32 kEmbWays = 8u;
    static constexpr u32 kEmbSlots = kEmbSets * kEmbWays;
    static constexpr u32 kTagValid = 0x80000000u;
    static constexpr u32 kTagPinned = 0x40000000u;
    static constexpr u32 kTagAgeShift = 24u;
    static constexpr u32 kTagAgeMask = 0x3Fu;
    static constexpr u32 kTagKeyMask = 0x00FFFFFFu;
#if defined(__OHOS__) && defined(__aarch64__)
    static constexpr u32 kIoWorkers = 16u; // Match v68 16-thread UFS PLE pool without oversubscribing PLE cores
#else
    static constexpr u32 kIoWorkers = 8u;
#endif
    static constexpr u32 kMaxMisses = 8u * (1u + 16u);

    struct MissItem {
        int fd;
        u64 fileOff;
        u32 slot;
        u32 tagKey;
        bool isEmb;
    };

    PleMeta meta;
    PleShard shards[128];
    int embedding;
    const uint8_t* book;
    float lut[256];
    mutable std::atomic<u64> selPositions_{0}, selFlipped_{0};
    mutable double selSumAbsDot_ = 0.0, selSumMargin_ = 0.0;
    mutable std::atomic<bool> unaryOnly_{false};
    mutable std::atomic<u32>* urgentIo_{nullptr};

    mutable std::mutex apiMtx_;
    mutable bool maskValid_ = false;
    mutable float maskEmb_[2048]{};
    mutable AnonMap pleData_, pleTags_, embData_, embTags_;

    mutable std::mutex poolMtx_;
    mutable std::condition_variable poolCv_, doneCv_;
    mutable u64 reqSeq_ = 0;
    mutable std::atomic<u64> activeSeq_{0};
    mutable bool poolStop_ = false;
    mutable u32 missTotal_ = 0;
    mutable MissItem missList_[kMaxMisses]{};
    mutable uint8_t missStatus_[kMaxMisses]{}; // 0=io err, 1=ok, 2=nan/inf
    mutable std::atomic<u32> missNext_{0};
    mutable std::atomic<u32> missRemaining_{0};
    mutable std::atomic<bool> missFailed_{false};
    ::cann_local_lm::qwen4::LargeStackThread workers_[kIoWorkers];

    struct UrgentGuard {
        std::atomic<u32>* p;
        explicit UrgentGuard(std::atomic<u32>* ptr) : p(ptr)
        {
            if (p)
                p->fetch_add(1, std::memory_order_relaxed);
        }
        ~UrgentGuard()
        {
            if (p)
                p->fetch_sub(1, std::memory_order_relaxed);
        }
    };

    static bool readExactNoThrow(int fd, void* ptr, size_t n, u64 off)
    {
        if (fd < 0 || !fits(off, n, INT64_MAX))
            return false;
        while (n) {
            const auto got = pread(fd, ptr, n, static_cast<off_t>(off));
            if (got < 0 && errno == EINTR)
                continue;
            if (got <= 0)
                return false;
            n -= static_cast<size_t>(got);
            off += static_cast<u64>(got);
            ptr = static_cast<uint8_t*>(ptr) + got;
        }
        return true;
    }

    static void decodeEmb2048(const __fp16* src, float* dst, bool replicate4)
    {
#if defined(__aarch64__)
        for (u32 i = 0; i < 2048; i += 8) {
            const float16x8_t v16 = vld1q_f16(src + i);
            const float32x4_t lo = vcvt_f32_f16(vget_low_f16(v16));
            const float32x4_t hi = vcvt_f32_f16(vget_high_f16(v16));
            vst1q_f32(dst + i, lo);
            vst1q_f32(dst + i + 4, hi);
            if (replicate4) {
                vst1q_f32(dst + 2048 + i, lo);
                vst1q_f32(dst + 2048 + i + 4, hi);
                vst1q_f32(dst + 4096 + i, lo);
                vst1q_f32(dst + 4096 + i + 4, hi);
                vst1q_f32(dst + 6144 + i, lo);
                vst1q_f32(dst + 6144 + i + 4, hi);
            }
        }
#else
        for (u32 i = 0; i < 2048; ++i)
            dst[i] = float(src[i]);
        if (replicate4) {
            for (u32 s = 1; s < 4; ++s)
                memcpy(dst + 2048 * s, dst, 8192);
        }
#endif
    }

    void decodePle128(const uint8_t* src, float* dst) const
    {
        for (u32 i = 0; i < 128; i += 8) {
            dst[i + 0] = lut[src[i + 0]];
            dst[i + 1] = lut[src[i + 1]];
            dst[i + 2] = lut[src[i + 2]];
            dst[i + 3] = lut[src[i + 3]];
            dst[i + 4] = lut[src[i + 4]];
            dst[i + 5] = lut[src[i + 5]];
            dst[i + 6] = lut[src[i + 6]];
            dst[i + 7] = lut[src[i + 7]];
        }
    }

    static u32 lookupOrAlloc(u32* tags, u32 baseSlot, u32 ways, u32 key, bool& readyNow, bool& alreadyQueued)
    {
        u32* setTags = tags + baseSlot;
        int invalidWay = -1;
        u32 victimWay = ways;
        u32 maxAge = 0;
        for (u32 w = 0; w < ways; ++w) {
            const u32 t = setTags[w];
            if (!(t & (kTagValid | kTagPinned))) {
                if (invalidWay < 0)
                    invalidWay = int(w);
                continue;
            }
            if ((t & kTagKeyMask) == key) {
                readyNow = (t & kTagValid) != 0u;
                alreadyQueued = !readyNow;
                setTags[w] = (t & kTagValid) | kTagPinned | key;
                for (u32 ow = 0; ow < ways; ++ow) {
                    if (ow == w)
                        continue;
                    const u32 ot = setTags[ow];
                    if (ot & (kTagValid | kTagPinned)) {
                        const u32 age = (ot >> kTagAgeShift) & kTagAgeMask;
                        if (age < kTagAgeMask) {
                            setTags[ow] = (ot & ~(kTagAgeMask << kTagAgeShift)) | ((age + 1u) << kTagAgeShift);
                        }
                    }
                }
                return baseSlot + w;
            }
            if (!(t & kTagPinned)) {
                const u32 age = (t >> kTagAgeShift) & kTagAgeMask;
                if (victimWay == ways || age >= maxAge) {
                    maxAge = age;
                    victimWay = w;
                }
            }
        }
        readyNow = false;
        alreadyQueued = false;
        const u32 chosen = (invalidWay >= 0) ? u32(invalidWay) : victimWay;
        require(chosen < ways, Error::Stale);
        for (u32 ow = 0; ow < ways; ++ow) {
            if (ow == chosen)
                continue;
            const u32 ot = setTags[ow];
            if (ot & (kTagValid | kTagPinned)) {
                const u32 age = (ot >> kTagAgeShift) & kTagAgeMask;
                if (age < kTagAgeMask) {
                    setTags[ow] = (ot & ~(kTagAgeMask << kTagAgeShift)) | ((age + 1u) << kTagAgeShift);
                }
            }
        }
        setTags[chosen] = kTagPinned | key;
        return baseSlot + chosen;
    }

    void executeMissItem(u32 idx) const
    {
        const auto& it = missList_[idx];
        if (it.isEmb) {
            auto* dst = reinterpret_cast<__fp16*>(embData_.ptr + size_t(it.slot) * 4096u);
            if (!readExactNoThrow(it.fd, dst, 4096u, it.fileOff)) {
                missStatus_[idx] = 0;
                missFailed_.store(true, std::memory_order_relaxed);
                return;
            }
            const auto* raw = reinterpret_cast<const uint16_t*>(dst);
            for (u32 i = 0; i < 2048; ++i) {
                if ((raw[i] & 0x7c00u) == 0x7c00u) {
                    missStatus_[idx] = 2;
                    missFailed_.store(true, std::memory_order_relaxed);
                    return;
                }
            }
            missStatus_[idx] = 1;
        } else {
            uint8_t* dst = pleData_.ptr + size_t(it.slot) * 128u;
            if (!readExactNoThrow(it.fd, dst, 128u, it.fileOff)) {
                missStatus_[idx] = 0;
                missFailed_.store(true, std::memory_order_relaxed);
                return;
            }
            for (u32 i = 0; i < 128; ++i) {
                if ((dst[i] & 127u) == 127u) {
                    missStatus_[idx] = 2;
                    missFailed_.store(true, std::memory_order_relaxed);
                    return;
                }
            }
            missStatus_[idx] = 1;
        }
    }

    void executeMisses(u64 mySeq) const
    {
        for (;;) {
            if (activeSeq_.load(std::memory_order_acquire) != mySeq)
                return;
            const u32 idx = missNext_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= missTotal_)
                return;
            executeMissItem(idx);
            if (missRemaining_.fetch_sub(1, std::memory_order_acq_rel) == 1u) {
                std::lock_guard<std::mutex> lk(poolMtx_);
                doneCv_.notify_one();
            }
        }
    }

    void tokenLocked(u32 id, float* h, bool replicate4) const
    {
        require(id < vocab && h);
        auto* eTags = reinterpret_cast<u32*>(embTags_.ptr);
        const u32 baseSlot = ((id * 2654435761u) >> (32 - 9)) & kEmbSetMask;
        bool readyNow = false, alreadyQueued = false;
        const u32 slot = lookupOrAlloc(eTags, baseSlot * kEmbWays, kEmbWays, id, readyNow, alreadyQueued);
        if (!readyNow) {
            UrgentGuard guard(urgentIo_);
            auto* dst = reinterpret_cast<__fp16*>(embData_.ptr + size_t(slot) * 4096u);
            if (!readExactNoThrow(embedding, dst, 4096u, 4096ULL * id)) {
                eTags[slot] = 0u;
                throw Error::Visibility;
            }
            const auto* raw = reinterpret_cast<const uint16_t*>(dst);
            for (u32 i = 0; i < 2048; ++i) {
                if ((raw[i] & 0x7c00u) == 0x7c00u) {
                    eTags[slot] = 0u;
                    throw Error::Invalid;
                }
            }
            eTags[slot] = kTagValid | id;
        } else {
            eTags[slot] &= ~kTagPinned;
        }
        const auto* src = reinterpret_cast<const __fp16*>(embData_.ptr + size_t(slot) * 4096u);
        decodeEmb2048(src, h, replicate4);
    }

    bool embedOnlyBatchImpl(u32 count, const u32* ids, float* hBase, u32 hStrideFloats, bool replicate4) const
    {
        require(count >= 1 && count <= 8 && ids && hBase);
        for (u32 b = 0; b < count; ++b)
            require(ids[b] < vocab);

        std::lock_guard<std::mutex> apiLk(apiMtx_);
        auto* eTags = reinterpret_cast<u32*>(embTags_.ptr);
        u32 embSlot[8]{};
        bool embReady[8]{};
        u32 totalMisses = 0;

        struct UnpinEmbGuard {
            u32* eTags;
            const u32* embSlot;
            u32 count;
            ~UnpinEmbGuard()
            {
                for (u32 b = 0; b < count; ++b) {
                    const u32 t = eTags[embSlot[b]];
                    eTags[embSlot[b]] = (t & kTagValid) ? (t & ~kTagPinned) : 0u;
                }
            }
        };

        u32 resolvedB = 0;
        try {
            for (u32 b = 0; b < count; ++b) {
                const u32 id = ids[b];
                const u32 setIdx = ((id * 2654435761u) >> (32 - 9)) & kEmbSetMask;
                bool readyNow = false, alreadyQueued = false;
                const u32 slot = lookupOrAlloc(eTags, setIdx * kEmbWays, kEmbWays, id, readyNow, alreadyQueued);
                embSlot[b] = slot;
                embReady[b] = readyNow;
                if (!readyNow && !alreadyQueued) {
                    missList_[totalMisses++] = {embedding, 4096ULL * id, slot, id, true};
                }
                ++resolvedB;
            }
        } catch (...) {
            for (u32 b = 0; b < resolvedB; ++b) {
                const u32 t = eTags[embSlot[b]];
                eTags[embSlot[b]] = (t & kTagValid) ? (t & ~kTagPinned) : 0u;
            }
            throw;
        }

        UnpinEmbGuard unpin{eTags, embSlot, count};
        auto decodeEmbs = [&](bool onlyHits) {
            for (u32 b = 0; b < count; ++b) {
                if (onlyHits ? embReady[b] : !embReady[b]) {
                    const auto* src = reinterpret_cast<const __fp16*>(embData_.ptr + size_t(embSlot[b]) * 4096u);
                    decodeEmb2048(src, hBase + size_t(hStrideFloats) * b, replicate4);
                }
            }
        };
        if (totalMisses == 0u) {
            decodeEmbs(true);
            return true;
        }
        {
            UrgentGuard guard(urgentIo_);
            if (totalMisses == 1u) {
                missFailed_.store(false, std::memory_order_relaxed);
                executeMissItem(0);
                decodeEmbs(true);
            } else {
                std::sort(missList_, missList_ + totalMisses,
                          [](const MissItem& a, const MissItem& b) { return a.fileOff < b.fileOff; });
                missTotal_ = totalMisses;
                missNext_.store(0u, std::memory_order_relaxed);
                missRemaining_.store(totalMisses, std::memory_order_relaxed);
                missFailed_.store(false, std::memory_order_relaxed);
                u64 mySeq = 0;
                {
                    std::lock_guard<std::mutex> lk(poolMtx_);
                    mySeq = ++reqSeq_;
                    activeSeq_.store(mySeq, std::memory_order_release);
                }
                for (u32 w = 1; w < totalMisses; ++w)
                    poolCv_.notify_one();
                decodeEmbs(true);
                executeMisses(mySeq);
                if (missRemaining_.load(std::memory_order_acquire) != 0u) {
                    std::unique_lock<std::mutex> lk(poolMtx_);
                    doneCv_.wait(lk, [&] { return missRemaining_.load(std::memory_order_acquire) == 0u; });
                }
            }
        }
        Error failErr = Error::Visibility;
        bool hadFailure = false;
        for (u32 i = 0; i < totalMisses; ++i) {
            const auto& it = missList_[i];
            if (missStatus_[i] == 1u) {
                eTags[it.slot] = kTagValid | it.tagKey;
            } else {
                eTags[it.slot] = 0u;
                if (!hadFailure) {
                    failErr = (missStatus_[i] == 2u) ? Error::Invalid : Error::Visibility;
                    hadFailure = true;
                }
            }
        }
        if (hadFailure)
            throw failErr;
        decodeEmbs(false);
        return true;
    }

    bool embedBatchImpl(u32 count, const u32* ids, const u32* prevs, const u32* olders, float* hBase, float* pleBase,
                        u32 hStrideFloats, bool replicate4) const
    {
        require(count >= 1 && count <= 8 && ids && prevs && olders && pleBase);
        for (u32 b = 0; b < count; ++b)
            require(ids[b] < vocab && prevs[b] < vocab && olders[b] < vocab);

        std::lock_guard<std::mutex> apiLk(apiMtx_);
        auto* eTags = reinterpret_cast<u32*>(embTags_.ptr);
        auto* pTags = reinterpret_cast<u32*>(pleTags_.ptr);

        u32 embSlot[8]{};
        bool embReady[8]{};
        u32 pleSlot[8][16]{};
        bool pleReady[8][16]{};
        u32 totalMisses = 0;

        struct UnpinGuard {
            u32 *eTags, *pTags;
            const u32* embSlot;
            const u32 (*pleSlot)[16];
            u32 count;
            bool hasH;
            bool active = true;
            ~UnpinGuard()
            {
                if (!active)
                    return;
                for (u32 b = 0; b < count; ++b) {
                    if (hasH) {
                        const u32 t = eTags[embSlot[b]];
                        eTags[embSlot[b]] = (t & kTagValid) ? (t & ~kTagPinned) : 0u;
                    }
                    for (u32 g = 0; g < 16; ++g) {
                        const u32 t = pTags[pleSlot[b][g]];
                        pTags[pleSlot[b][g]] = (t & kTagValid) ? (t & ~kTagPinned) : 0u;
                    }
                }
            }
        };

        // Resolve all tags and deduplicate misses within the batch (<3 us, zero I/O).
        u32 resolvedB = 0;
        try {
            for (u32 b = 0; b < count; ++b) {
                if (hBase) {
                    const u32 id = ids[b];
                    const u32 setIdx = ((id * 2654435761u) >> (32 - 9)) & kEmbSetMask;
                    bool readyNow = false, alreadyQueued = false;
                    const u32 slot = lookupOrAlloc(eTags, setIdx * kEmbWays, kEmbWays, id, readyNow, alreadyQueued);
                    embSlot[b] = slot;
                    embReady[b] = readyNow;
                    if (!readyNow && !alreadyQueued) {
                        missList_[totalMisses++] = {embedding, 4096ULL * id, slot, id, true};
                    }
                }
                const u64 h2 = ids[b] * meta.multiplier[0] ^ prevs[b] * meta.multiplier[1];
                const u64 h3 = h2 ^ (prevs[b] == meta.eos ? meta.eos : olders[b]) * meta.multiplier[2];
                for (u32 g = 0; g < 16; ++g) {
                    const u64 key = g < 8 ? h2 : h3;
                    int64_t signedKey;
                    memcpy(&signedKey, &key, sizeof(key));
                    const int64_t sz = int64_t(meta.size[g]);
                    const u32 rem = static_cast<u32>((signedKey % sz + sz) % sz);
                    const u32 setIdx = rem & kPleSetMask;
                    const u32 baseSlot = (g * kPleSets + setIdx) * kPleWays;
                    bool readyNow = false, alreadyQueued = false;
                    const u32 slot = lookupOrAlloc(pTags, baseSlot, kPleWays, rem, readyNow, alreadyQueued);
                    pleSlot[b][g] = slot;
                    pleReady[b][g] = readyNow;
                    if (!readyNow && !alreadyQueued) {
                        const u64 row = meta.offset[g] + rem;
                        const auto& s = shards[row / meta.rows];
                        missList_[totalMisses++] = {s.fd, s.offset + (row % meta.rows) * 128ULL, slot, rem, false};
                    }
                }
                ++resolvedB;
            }
        } catch (...) {
            for (u32 b = 0; b < resolvedB; ++b) {
                if (hBase) {
                    const u32 t = eTags[embSlot[b]];
                    eTags[embSlot[b]] = (t & kTagValid) ? (t & ~kTagPinned) : 0u;
                }
                for (u32 g = 0; g < 16; ++g) {
                    const u32 t = pTags[pleSlot[b][g]];
                    pTags[pleSlot[b][g]] = (t & kTagValid) ? (t & ~kTagPinned) : 0u;
                }
            }
            throw;
        }

        UnpinGuard unpin{eTags, pTags, embSlot, pleSlot, count, hBase != nullptr, true};

        auto decodeReadyHits = [&](bool onlyHits) {
            for (u32 b = 0; b < count; ++b) {
                if (hBase && (onlyHits ? embReady[b] : !embReady[b])) {
                    const auto* src = reinterpret_cast<const __fp16*>(embData_.ptr + size_t(embSlot[b]) * 4096u);
                    decodeEmb2048(src, hBase + size_t(hStrideFloats) * b, replicate4);
                }
                float* pDst = pleBase + 2048u * b;
                for (u32 g = 0; g < 16; ++g) {
                    if (onlyHits ? pleReady[b][g] : !pleReady[b][g]) {
                        decodePle128(pleData_.ptr + size_t(pleSlot[b][g]) * 128u, pDst + 128u * g);
                    }
                }
            }
        };

        if (totalMisses == 0u) {
            decodeReadyHits(true);
            return true;
        }

        {
            UrgentGuard guard(urgentIo_);
            if (totalMisses == 1u) {
                missFailed_.store(false, std::memory_order_relaxed);
                executeMissItem(0);
                decodeReadyHits(true);
            } else {
                std::sort(missList_, missList_ + totalMisses, [](const MissItem& a, const MissItem& b) {
                    return a.fd != b.fd ? a.fd < b.fd : a.fileOff < b.fileOff;
                });
                missTotal_ = totalMisses;
                missNext_.store(0u, std::memory_order_relaxed);
                missRemaining_.store(totalMisses, std::memory_order_relaxed);
                missFailed_.store(false, std::memory_order_relaxed);
                u64 mySeq = 0;
                {
                    std::lock_guard<std::mutex> lk(poolMtx_);
                    mySeq = ++reqSeq_;
                    activeSeq_.store(mySeq, std::memory_order_release);
                }
                if (totalMisses <= 4u) {
                    for (u32 w = 1; w < totalMisses; ++w)
                        poolCv_.notify_one();
                } else {
                    poolCv_.notify_all();
                }
                // Overlap decoding already-cached hits while QD=32 workers issue UFS pread().
                decodeReadyHits(true);
                // Caller steals remaining misses directly before waiting.
                executeMisses(mySeq);
                if (missRemaining_.load(std::memory_order_acquire) != 0u) {
                    std::unique_lock<std::mutex> lk(poolMtx_);
                    doneCv_.wait(lk, [&] { return missRemaining_.load(std::memory_order_acquire) == 0u; });
                }
            }
        }

        // Publish valid tags for succeeded misses and clear failed entries.
        Error failErr = Error::Visibility;
        bool hadFailure = false;
        for (u32 i = 0; i < totalMisses; ++i) {
            const auto& it = missList_[i];
            u32* tagPtr = it.isEmb ? &eTags[it.slot] : &pTags[it.slot];
            if (missStatus_[i] == 1u) {
                *tagPtr = kTagValid | it.tagKey;
            } else {
                *tagPtr = 0u;
                if (!hadFailure) {
                    failErr = (missStatus_[i] == 2u) ? Error::Invalid : Error::Visibility;
                    hadFailure = true;
                }
            }
        }
        if (hadFailure)
            throw failErr;
        decodeReadyHits(false);
        return true;
    }

    const CodeRow& code(u32 id, bool successor) const
    {
        require(id < vocab);
        const auto* row = reinterpret_cast<const CodeRow*>(book + 64 +
                                                           sizeof(CodeRow) * (u64(id) + u64(successor) * vocab));
        require(row->scale >= 0 && std::isfinite(row->scale));
        return *row;
    }
    static float dot(const float* ctx, const CodeRow& r)
    {
        // Preserve the four NEON accumulator chains and pairwise horizontal
        // sum of the Q8 reference. Never use fast-math or a scalar dot tree.
#if defined(__aarch64__)
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f), a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        for (u32 i = 0; i < 256; i += 16) {
            const int8x16_t q8 = vld1q_s8(r.q + i);
            const int16x8_t qlo = vmovl_s8(vget_low_s8(q8));
            const int16x8_t qhi = vmovl_s8(vget_high_s8(q8));
            a0 = vfmaq_f32(a0, vld1q_f32(ctx + i + 0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo))));
            a1 = vfmaq_f32(a1, vld1q_f32(ctx + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo))));
            a2 = vfmaq_f32(a2, vld1q_f32(ctx + i + 8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi))));
            a3 = vfmaq_f32(a3, vld1q_f32(ctx + i + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi))));
        }
        const float32x4_t s = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
        float lane[4];
        vst1q_f32(lane, s);
        return ((lane[0] + lane[1]) + (lane[2] + lane[3])) * r.scale;
#else
        float a[16]{};
        for (u32 i = 0; i < 256; i += 16)
            for (u32 j = 0; j < 16; ++j)
                a[j] = std::fma(ctx[i + j], float(r.q[i + j]), a[j]);
        for (u32 j = 0; j < 4; ++j)
            a[j] = (a[j] + a[j + 4]) + (a[j + 8] + a[j + 12]);
        return ((a[0] + a[1]) + (a[2] + a[3])) * r.scale;
#endif
    }

public:
    DecodeInputs(const PleMeta& m, const PleShard (&pieces)[128], int fd, u64 length, const uint8_t* codes, u64 bytes)
        : meta(m), embedding(fd), book(codes)
    {
        require(fd >= 0 && length == u64(vocab) * 4096 && codes && bytes == 129126464);
        constexpr CodebookHeader h{
            {'D', 'F', '2', 'S', 'C', 'Q', '8', 0}, 1, vocab, 256, 260, 16, 0, 64, 64563264, 129126464, 0};
        require(!memcmp(&h, codes, sizeof(h)) && m.magic == 0x38505241 && m.version == 1 && !m.pad && m.eos == 248044 &&
                m.rows == 1250028 && m.scale == 0.005126953125f);
        u64 cursor = 0;
        for (u32 j = 0; j < 16; ++j) {
            require(m.size[j] && m.size[j] <= kTagKeyMask && m.offset[j] == cursor);
            cursor = add(cursor, m.size[j]);
        }
        require(cursor <= 128 * m.rows && cursor > 127 * m.rows);
        for (u32 j = 0; j < 128; ++j) {
            const auto& p = pieces[j];
            require(p.fd >= 0 && fits(p.offset, m.rows * 128, p.fileBytes));
            shards[j] = p;
#if defined(__OHOS__) && defined(POSIX_FADV_RANDOM)
            (void)posix_fadvise(p.fd, 0, 0, POSIX_FADV_RANDOM);
#endif
        }
#if defined(__OHOS__) && defined(POSIX_FADV_RANDOM)
        (void)posix_fadvise(embedding, 0, 0, POSIX_FADV_RANDOM);
#endif
        for (u32 j = 0; j < 256; ++j) {
            int e = (j >> 3) & 15;
            float v = std::ldexp(float((j & 7) + (e ? 8 : 0)), (e ? e : 1) - 10);
            lut[j] = ((j & 128) ? -v : v) * m.scale;
        }
        pleData_.alloc(size_t(kPleSlots) * 128u);
        pleTags_.alloc(size_t(kPleSlots) * sizeof(u32));
        embData_.alloc(size_t(kEmbSlots) * 4096u);
        embTags_.alloc(size_t(kEmbSlots) * sizeof(u32));
        for (u32 tid = 0; tid < kIoWorkers; ++tid) {
            workers_[tid] = ::cann_local_lm::qwen4::LargeStackThread([this, tid] {
#if defined(__OHOS__) && defined(__aarch64__)
                // Pin I/O-blocked PLE/emb pread threads away from NNRT executors (4,5,14),
                // O_DIRECT lookahead (10,12), main (16), and Ki-DLV responder (18/19).
                static constexpr int kPleCpus[] = {0, 1, 2, 3, 6, 7, 8, 9};
                cpu_set_t mask;
                CPU_ZERO(&mask);
                for (int c : kPleCpus)
                    CPU_SET(c, &mask);
                (void)sched_setaffinity(0, sizeof(mask), &mask);
#endif
                (void)tid;
                u64 seen = 0;
                for (;;) {
                    u64 mySeq = 0;
                    {
                        std::unique_lock<std::mutex> lk(poolMtx_);
                        poolCv_.wait(lk, [&] { return poolStop_ || reqSeq_ > seen; });
                        if (poolStop_)
                            return;
                        mySeq = seen = reqSeq_;
                    }
                    executeMisses(mySeq);
                }
            });
        }
    }
    ~DecodeInputs()
    {
        {
            std::lock_guard<std::mutex> lk(poolMtx_);
            poolStop_ = true;
        }
        poolCv_.notify_all();
        for (auto& w : workers_)
            if (w.joinable())
                w.join();
    }
    static void installTables(u32* state, const void* index, u64 n, Digest measured, Digest trusted)
    {
        require(state && index && n == pdMap[21].size.n);
        QidxHeader h{};
        memcpy(&h, index, sizeof(h));
        require(validQidx(h, n, measured, trusted));
        if (index != state + qidx.n)
            memcpy(state + qidx.n, index, n);
        auto* f = reinterpret_cast<float*>(state);
        for (u32 i = 0; i < 32; ++i) {
            const double freq = std::pow(10000000.0, -double(i) / 32.0);
            for (u32 p = 0; p < maxCtx; ++p) {
                f[ropeCos.n + 32 * p + i] = float(std::cos(p * freq));
                f[ropeSin.n + 32 * p + i] = float(std::sin(p * freq));
            }
        }
    }
    void token(u32 id, float* h) const
    {
        std::lock_guard<std::mutex> lk(apiMtx_);
        tokenLocked(id, h, false);
    }
    bool embed(u32 id, u32 prev, u32 older, float* h, float* pleRowOut) const
    {
        require(h && pleRowOut);
        return embedBatchImpl(1u, &id, &prev, &older, h, pleRowOut, 2048u, false);
    }
    bool embedBatch(u32 count, const u32* ids, const u32* prevs, const u32* olders, float* hBase, float* pleBase,
                    bool replicate4 = false) const
    {
        require(hBase && pleBase);
        return embedBatchImpl(count, ids, prevs, olders, hBase, pleBase, 8192u, replicate4);
    }
    bool embedOnlyBatch(u32 count, const u32* ids, float* hBase, bool replicate4 = false) const
    {
        require(hBase);
        return embedOnlyBatchImpl(count, ids, hBase, 8192u, replicate4);
    }
    bool pleOnlyBatch(u32 count, const u32* ids, const u32* prevs, const u32* olders, float* pleBase) const
    {
        require(pleBase);
        return embedBatchImpl(count, ids, prevs, olders, nullptr, pleBase, 0u, false);
    }
    void bindUrgentCounter(std::atomic<u32>* p) const { urgentIo_ = p; }
    void clearSessionCache() const
    {
        {
            std::lock_guard<std::mutex> lk(apiMtx_);
            maskValid_ = false;
            memset(maskEmb_, 0, sizeof(maskEmb_));
            if (pleTags_.ptr)
                memset(pleTags_.ptr, 0, pleTags_.len);
            if (embTags_.ptr)
                memset(embTags_.ptr, 0, embTags_.len);
        }
        resetSelectorStats();
    }
    void resetSelectorStats() const
    {
        selPositions_.store(0, std::memory_order_relaxed);
        selFlipped_.store(0, std::memory_order_relaxed);
        selSumAbsDot_ = 0.0;
        selSumMargin_ = 0.0;
    }
    SelectorStats selectorStats() const
    {
        return {selPositions_.load(std::memory_order_relaxed), selFlipped_.load(std::memory_order_relaxed),
                selSumAbsDot_, selSumMargin_};
    }
    void setUnaryOnly(bool u) const { unaryOnly_.store(u, std::memory_order_relaxed); }
    bool unaryOnly() const { return unaryOnly_.load(std::memory_order_relaxed); }
    bool draftInput(u32 anchor, u32 rows, float* out) const
    {
        require(rows >= 2 && rows <= 8 && anchor < vocab && out);
        {
            std::lock_guard<std::mutex> lk(apiMtx_);
            tokenLocked(anchor, out, false);
            if (!maskValid_) {
                tokenLocked(248077, maskEmb_, false);
                maskValid_ = true;
            }
            memcpy(out + 2048, maskEmb_, 8192);
        }
        for (u32 i = 2; i < rows; ++i)
            memcpy(out + 2048 * i, out + 2048, 8192);
        return true;
    }
    bool select(const float* y, u32 count, u32 prev, u32* out) const
    {
        require(y && out && count >= 1 && count <= 7);
        const bool unary = unaryOnly_.load(std::memory_order_relaxed);
        u64 flipped = 0;
        for (u32 i = 0; i < count; ++i) {
            u32 unaryId = 0;
            memcpy(&unaryId, y + 18448 + 16 * i, 4);
            require(unaryId < vocab && std::isfinite(y[18576 + 16 * i]));
            if (unary) {
                for (u32 j = 16 * i + 1; j < 16 * (i + 1); ++j) {
                    u32 id;
                    memcpy(&id, y + 18448 + j, 4);
                    require(id < vocab && std::isfinite(y[18576 + j]));
                }
                prev = unaryId;
            } else {
                const auto& pre = code(prev, false);
                alignas(64) float ctx[256];
                const float* prj = y + 16384 + i * 256;
#if defined(__aarch64__)
                const float32x4_t vPreSc = vdupq_n_f32(pre.scale);
                for (u32 d = 0; d < 256; d += 16) {
                    const int8x16_t vq = vld1q_s8(pre.q + d);
                    const int16x8_t lo16 = vmovl_s8(vget_low_s8(vq));
                    const int16x8_t hi16 = vmovl_s8(vget_high_s8(vq));
                    const float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vPreSc);
                    const float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vPreSc);
                    const float32x4_t f2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vPreSc);
                    const float32x4_t f3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vPreSc);
                    vst1q_f32(ctx + d + 0, vmulq_f32(f0, vld1q_f32(prj + d + 0)));
                    vst1q_f32(ctx + d + 4, vmulq_f32(f1, vld1q_f32(prj + d + 4)));
                    vst1q_f32(ctx + d + 8, vmulq_f32(f2, vld1q_f32(prj + d + 8)));
                    vst1q_f32(ctx + d + 12, vmulq_f32(f3, vld1q_f32(prj + d + 12)));
                }
#else
                for (u32 d = 0; d < 256; ++d)
                    ctx[d] = (float(pre.q[d]) * pre.scale) * prj[d];
#endif
                float best = -INFINITY;
                float dot0 = 0.0f;
                for (u32 j = 16 * i; j < 16 * (i + 1); ++j) {
                    u32 id;
                    memcpy(&id, y + 18448 + j, 4);
                    const float dval = dot(ctx, code(id, true));
                    if (j == 16 * i)
                        dot0 = dval;
                    const float score = y[18576 + j] + dval;
                    require(std::isfinite(score));
                    if (score > best) {
                        best = score;
                        prev = id;
                    }
                }
                selSumAbsDot_ += std::fabs(double(dot0));
                selSumMargin_ += double(y[18576 + 16 * i] - y[18576 + 16 * i + 1]);
                if (prev != unaryId)
                    ++flipped;
            }
            out[i] = prev;
        }
        selPositions_.fetch_add(count, std::memory_order_relaxed);
        if (flipped)
            selFlipped_.fetch_add(flipped, std::memory_order_relaxed);
        return true;
    }
};
} // namespace dec70
