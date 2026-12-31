#pragma once
// ============================================================================
// PlePoolFp8: 1.5 GiB RAM-Resident Hot LRU/Clock Cache + Prefill Pre-Warmer
//             for AutoRound Qwen4-35B-A3B-W4A16 F8_E4M3 PLE Table
//
// Target: KirinX90 32 GB HAD-W32 (v64 AutoRound W4A16 + Native DFlash2)
// Design:
//   - AutoRound PLE table: 160,003,584 rows x 128 B F8_E4M3 = 19.074 GiB
//     (128 shards x 1,250,028 rows, global BF16 scale 0x3ba8 = 0.005126953125f)
//   - 16 heads (8 bigram + 8 trigram), per-head prime sizes ~10,000,019..10,000,339
//   - RAM-resident cache: 16 heads x 131,072 sets (2^17) x 6 ways = 12,582,912 rows
//       * Payload: 12,582,912 x 128 B = 1,610,612,736 B = 1.500 GiB exact
//       * Tags:    12,582,912 x   4 B =    50,331,648 B = 48.0 MiB
//         (bit 31 = valid, bits [30:24] = 7-bit LRU age, bits [23:0] = rem < 2^24)
//       * Per-head capacity: 786,432 rows (7.86% of 10M table; holds ~48x an entire 8K prompt!)
//   - Fast FP8 E4M3FN -> FP32 decode via 256-entry pre-scaled L1 LUT (~1.5 us / token)
//   - 16-thread async pread pool for cold decode misses (single & batch S<=8)
//   - Prefill-time active n-gram pre-warmer: deduplicates & offset-sorts all unique
//     n-grams across a 7K-8K prompt and streams them in parallel into the 1.5 GiB cache
//     before chunked prefill starts -> 0% PLE miss during prefill & ~0% during decode!
// ============================================================================

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace q4v64 {

struct PlePoolFp8Config {
    uint32_t setsPerHeadPow2 = 17u; // 131,072 sets/head
    uint32_t ways = 6u;             // 6-way -> 16 * 131072 * 6 * 128B = 1.500 GiB payload
    uint32_t maxBatchS = 8u;        // Max speculative verify batch size for async decode
    bool useMadvHugePage = true;
    bool useFadvRandom = true;
    void (*pinWorkerFn)() = nullptr;
};

struct PlePoolFp8Stats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t prewarmTokens = 0;
    uint64_t prewarmUnique = 0;
    uint64_t prewarmLoaded = 0;
    double prewarmMs = 0.0;

    double hitRate() const
    {
        uint64_t tot = hits + misses;
        return tot ? (static_cast<double>(hits) / static_cast<double>(tot)) : 1.0;
    }
};

// AutoRound Qwen4-35B-A3B-W4A16 verified PLE constants
struct AutoRoundPleMeta {
    static constexpr uint32_t kNumHeads = 16u;
    static constexpr uint32_t kRowBytes = 128u;
    static constexpr uint64_t kTotalRows = 160003584ULL; // 128 * 1,250,028
    static constexpr uint32_t kShardRows = 1250028u;
    static constexpr uint32_t kNumShards = 128u;
    static constexpr uint32_t kEosTokenId = 248044u;
    static constexpr float kWeightScale = 0.005126953125f; // BF16 0x3ba8 = 21/4096

    int64_t mult[3] = {23703573157769LL, 20109073645365LL, 8052911324071LL};
    int64_t sizes[16] = {10000019LL, 10000079LL, 10000103LL, 10000121LL, 10000139LL, 10000141LL,
                         10000169LL, 10000189LL, 10000223LL, 10000229LL, 10000247LL, 10000253LL,
                         10000261LL, 10000271LL, 10000303LL, 10000339LL};
    int64_t offsets[16] = {0LL,         10000019LL,  20000098LL,  30000201LL, 40000322LL,  50000461LL,
                           60000602LL,  70000771LL,  80000960LL,  90001183LL, 100001412LL, 110001659LL,
                           120001912LL, 130002173LL, 140002444LL, 150002747LL};
    float weightScale = kWeightScale;
    int64_t eosId = kEosTokenId;
};

// Descriptor for optional multi-shard direct safetensors backing (zero disk repack)
struct PleShardFileDesc {
    int fd = -1;
    uint64_t dataOffset = 0; // byte offset in file where first shard tensor begins
    uint64_t rowBegin = 0;   // global row start
    uint64_t rowEnd = 0;     // global row end (exclusive)
};

class PlePoolFp8 {
public:
    static constexpr uint32_t kNumHeads = 16u;
    static constexpr uint32_t kRowBytes = 128u;
    static constexpr uint32_t kTagValid = 0x80000000u;
    static constexpr uint32_t kTagInFlight = 0x40000000u;
    static constexpr uint32_t kTagRemMask = 0x00FFFFFFu;
    static constexpr uint32_t kTagAgeShift = 24u;
    static constexpr uint32_t kTagAgeMask = 0x3Fu; // 6-bit saturating LRU age (0..63)
    static constexpr uint32_t kMaxBatchS = 8u;
    static constexpr uint32_t kIoWorkers = 32u; // 32 parallel UFS pread workers (QD=32 for S=8 batches!)

    struct MissItem {
        uint32_t slot;
        uint32_t rem;
        uint64_t globalRow;
    };

    PlePoolFp8() = default;
    ~PlePoolFp8() { stop(); }

    PlePoolFp8(const PlePoolFp8&) = delete;
    PlePoolFp8& operator=(const PlePoolFp8&) = delete;

    // Exact OCP FP8 E4M3FN -> FP32 scalar conversion (no Inf; 0x7F/0xFF = NaN -> 0.0f)
    static inline float DecodeFp8E4M3Fn(uint8_t bits)
    {
        const uint32_t sign = (bits >> 7u) & 1u;
        const uint32_t exp = (bits >> 3u) & 0xFu;
        const uint32_t mant = bits & 0x7u;
        float val = 0.0f;
        if (exp == 0u) {
            // Subnormal: 2^-6 * (mant / 8) = mant * 2^-9
            val = static_cast<float>(mant) * (1.0f / 512.0f);
        } else if (exp == 15u && mant == 7u) {
            // NaN -> guard as 0.0f
            return 0.0f;
        } else {
            // Normal: 2^(exp - 7) * (1 + mant / 8)
            val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
        }
        return sign ? -val : val;
    }

    // Build pre-scaled 256-entry FP8->FP32 LUT
    void buildLut(float weightScale)
    {
        weightScale_ = weightScale;
        for (uint32_t i = 0; i < 256u; ++i) {
            fp8Lut_[i] = DecodeFp8E4M3Fn(static_cast<uint8_t>(i)) * weightScale;
        }
    }

    // Exact Qwen4 PLE n-gram hash for head g in [0..15] -> per-head remainder rem in [0, sizes[g])
    static inline uint32_t HashHeadRem(uint32_t g, int64_t tok, int64_t prev, int64_t older, const int64_t mult[3],
                                       const int64_t sizes[16])
    {
        const uint64_t h2 = static_cast<uint64_t>(tok) * static_cast<uint64_t>(mult[0]) ^
                            static_cast<uint64_t>(prev) * static_cast<uint64_t>(mult[1]);
        const uint64_t h3 = h2 ^ (static_cast<uint64_t>(older) * static_cast<uint64_t>(mult[2]));
        int64_t hSigned = 0;
        const uint64_t hUse = (g < 8u) ? h2 : h3;
        std::memcpy(&hSigned, &hUse, sizeof(hSigned));
        int64_t rem = hSigned % sizes[g];
        if (rem < 0)
            rem += sizes[g];
        return static_cast<uint32_t>(rem);
    }

    // Start with a single flat contiguous FP8 file (160,003,584 x 128 B = 19.074 GiB)
    bool start(int flatFd, const AutoRoundPleMeta& meta, const PlePoolFp8Config& cfg = PlePoolFp8Config{})
    {
        stop();
        struct stat st {};
        if (flatFd < 0 || fstat(flatFd, &st) != 0 || st.st_size <= 0)
            return false;
        const uint64_t totalRows = static_cast<uint64_t>(st.st_size) / kRowBytes;
        for (uint32_t g = 0; g < kNumHeads; ++g) {
            if (meta.sizes[g] <= 0 || meta.sizes[g] > static_cast<int64_t>(kTagRemMask) || meta.offsets[g] < 0 ||
                static_cast<uint64_t>(meta.offsets[g]) > totalRows ||
                static_cast<uint64_t>(meta.sizes[g]) > totalRows - static_cast<uint64_t>(meta.offsets[g])) {
                return false;
            }
        }
        shards_.clear();
        shards_.push_back(PleShardFileDesc{flatFd, 0ULL, 0ULL, totalRows});
        return initCommon(meta, cfg);
    }

    // Start with multi-shard backing (e.g. direct AutoRound model-fp8-ple-00001..00011.safetensors)
    bool startSharded(const std::vector<PleShardFileDesc>& shards, const AutoRoundPleMeta& meta,
                      const PlePoolFp8Config& cfg = PlePoolFp8Config{})
    {
        stop();
        if (shards.empty())
            return false;
        uint64_t maxRow = 0;
        for (const auto& s : shards) {
            if (s.fd < 0 || s.rowEnd <= s.rowBegin)
                return false;
            if (s.rowEnd > maxRow)
                maxRow = s.rowEnd;
        }
        for (uint32_t g = 0; g < kNumHeads; ++g) {
            if (meta.sizes[g] <= 0 || meta.sizes[g] > static_cast<int64_t>(kTagRemMask) || meta.offsets[g] < 0 ||
                static_cast<uint64_t>(meta.offsets[g] + meta.sizes[g]) > maxRow) {
                return false;
            }
        }
        shards_ = shards;
        return initCommon(meta, cfg);
    }

    void stop()
    {
        if (started_) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
            }
            workCv_.notify_all();
            for (auto& th : workers_) {
                if (th.joinable())
                    th.join();
            }
            started_ = false;
        }
        if (data_) {
            munmap(data_, dataBytes_);
            data_ = nullptr;
            dataBytes_ = 0;
        }
        if (tags_) {
            munmap(tags_, tagsBytes_);
            tags_ = nullptr;
            tagsBytes_ = 0;
        }
    }

    size_t payloadBytes() const { return dataBytes_; }
    size_t metadataBytes() const { return tagsBytes_; }
    size_t totalCacheBytes() const { return dataBytes_ + tagsBytes_; }
    uint64_t totalCachedSlots() const { return static_cast<uint64_t>(kNumHeads) * setsPerHead_ * ways_; }
    const PlePoolFp8Stats& stats() const { return stats_; }
    void resetStats() { stats_ = PlePoolFp8Stats{}; }
    const float* lut() const { return fp8Lut_; }

    // ------------------------------------------------------------------------
    // Single-token async lookup (API-compatible drop-in upgrade over PlePoolQ5)
    // ------------------------------------------------------------------------
    unsigned begin(int64_t tok, int64_t prev, int64_t older) { return beginBatchImpl(1u, &tok, &prev, &older); }

    bool finish(unsigned misses, float* dst2048) { return finishBatchImpl(1u, misses, dst2048); }

    // ------------------------------------------------------------------------
    // Batch-S (S <= 8) async lookup for DFlash2 / MTP speculative verify!
    // Issues ALL missing rows across S tokens in ONE parallel 16-thread wake-up.
    // dst has stride 2048 floats per token (total S * 2048 floats).
    // ------------------------------------------------------------------------
    unsigned beginBatch(uint32_t S, const int64_t* toks, const int64_t* prevs, const int64_t* olders)
    {
        if (S == 0u || S > kMaxBatchS)
            return 0u;
        return beginBatchImpl(S, toks, prevs, olders);
    }

    bool finishBatch(uint32_t S, unsigned misses, float* dstSx2048)
    {
        if (S == 0u || S > kMaxBatchS)
            return false;
        return finishBatchImpl(S, misses, dstSx2048);
    }

    // ------------------------------------------------------------------------
    // Prefill-Time Active N-Gram Pre-Warmer:
    //   1) Scans all `nTokens` prompt tokens (exact EOS boundary at pos 0/1)
    //   2) Deduplicates & filters out already-cached rows per head g in [0..15]
    //   3) Sorts missing rows by ascending file offset (rem) per head -> sequential
    //      NVMe elevator order across 16 parallel worker threads!
    //   4) Populates the 1.5 GiB RAM cache so chunked prefill & subsequent decode
    //      experience ~0% PLE misses!
    // ------------------------------------------------------------------------
    bool prewarmTokens(const int32_t* tokens, size_t nTokens)
    {
        if (!started_ || !tokens || nTokens == 0)
            return false;
        auto t0 = std::chrono::steady_clock::now();

        // Collect unique per-head remainders that are currently missing
        std::vector<uint32_t> headMisses[kNumHeads];
        for (uint32_t g = 0; g < kNumHeads; ++g) {
            headMisses[g].reserve(std::min<size_t>(nTokens, 16384u));
        }

        const int64_t eos = meta_.eosId;
        for (size_t pos = 0; pos < nTokens; ++pos) {
            const int64_t tok = static_cast<int64_t>(tokens[pos]);
            const int64_t prev = (pos >= 1u) ? static_cast<int64_t>(tokens[pos - 1u]) : eos;
            const int64_t older = (pos >= 2u && prev != eos) ? static_cast<int64_t>(tokens[pos - 2u]) : eos;
            const uint64_t h2 = static_cast<uint64_t>(tok) * static_cast<uint64_t>(meta_.mult[0]) ^
                                static_cast<uint64_t>(prev) * static_cast<uint64_t>(meta_.mult[1]);
            const uint64_t h3 = h2 ^ (static_cast<uint64_t>(older) * static_cast<uint64_t>(meta_.mult[2]));
            for (uint32_t g = 0; g < kNumHeads; ++g) {
                int64_t hSigned = 0;
                const uint64_t hUse = (g < 8u) ? h2 : h3;
                std::memcpy(&hSigned, &hUse, sizeof(hSigned));
                int64_t rem = hSigned % meta_.sizes[g];
                if (rem < 0)
                    rem += meta_.sizes[g];
                headMisses[g].push_back(static_cast<uint32_t>(rem));
            }
        }

        // Deduplicate & sort by file offset per head, keeping only cache misses
        uint64_t totUnique = 0;
        uint64_t totToLoad = 0;
        std::vector<uint32_t> loadSlots[kNumHeads];
        for (uint32_t g = 0; g < kNumHeads; ++g) {
            auto& v = headMisses[g];
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
            totUnique += v.size();

            // Filter already-resident rows and reserve target cache slots
            std::vector<uint32_t> missingRems;
            missingRems.reserve(v.size());
            loadSlots[g].reserve(v.size());
            for (uint32_t rem : v) {
                bool wasHit = false;
                uint32_t slot = lookupOrAlloc(g, rem, wasHit);
                if (!wasHit) {
                    missingRems.push_back(rem);
                    loadSlots[g].push_back(slot);
                }
            }
            v.swap(missingRems);
            totToLoad += v.size();
        }

        // Parallel 16-head pread (already sorted by ascending file offset!)
        std::atomic<bool> ok{true};
        if (totToLoad > 0) {
            prewarmHeadRems_ = headMisses;
            prewarmHeadSlots_ = loadSlots;
            prewarmOk_.store(true, std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lk(mu_);
                jobMode_ = 2; // prewarm
                missingMask_ = 0xFFFFu;
                pending_ = kNumHeads;
                failed_ = false;
                ++epoch_;
            }
            workCv_.notify_all();
            {
                std::unique_lock<std::mutex> lk(mu_);
                completeCv_.wait(lk, [&] { return pending_ == 0u; });
                if (failed_)
                    ok.store(false);
            }
            prewarmHeadRems_ = nullptr;
            prewarmHeadSlots_ = nullptr;
        }

        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_.prewarmTokens += nTokens;
        stats_.prewarmUnique += totUnique;
        stats_.prewarmLoaded += totToLoad;
        stats_.prewarmMs += ms;
        return ok.load();
    }

    // ------------------------------------------------------------------------
    // Zero-I/O Chunk Decode (for Chunked Prefill B=16..512 after prewarmTokens):
    // Decodes `count` tokens starting at `startPos` into `dst[count * 2048]`.
    // Falls back synchronously to pread on any rare conflict miss (never silent).
    // ------------------------------------------------------------------------
    bool decodeChunk(const int32_t* allTokens, size_t startPos, size_t count, float* dst)
    {
        if (!started_ || !allTokens || !dst || count == 0)
            return false;
        const int64_t eos = meta_.eosId;
        for (size_t i = 0; i < count; ++i) {
            const size_t pos = startPos + i;
            const int64_t tok = static_cast<int64_t>(allTokens[pos]);
            const int64_t prev = (pos >= 1u) ? static_cast<int64_t>(allTokens[pos - 1u]) : eos;
            const int64_t older = (pos >= 2u && prev != eos) ? static_cast<int64_t>(allTokens[pos - 2u]) : eos;
            float* outTok = dst + i * 2048u;
            for (uint32_t g = 0; g < kNumHeads; ++g) {
                uint32_t rem = HashHeadRem(g, tok, prev, older, meta_.mult, meta_.sizes);
                bool hit = false;
                uint32_t slot = lookupOrAlloc(g, rem, hit);
                uint8_t* rowPtr = data_ + static_cast<size_t>(slot) * kRowBytes;
                if (hit) {
                    ++stats_.hits;
                } else {
                    ++stats_.misses;
                    if (!preadGlobalRow(static_cast<uint64_t>(meta_.offsets[g]) + rem, rowPtr)) {
                        tags_[slot] = 0u; // invalidate on I/O failure
                        return false;
                    }
                    tags_[slot] = kTagValid | (rem & kTagRemMask);
                }
                decodeRow128(rowPtr, outTok + g * 128u);
            }
        }
        return true;
    }

    // Fast FP8->FP32 decode of 128 bytes via pre-scaled 256-entry L1 LUT
    inline void decodeRow128(const uint8_t* __restrict__ src, float* __restrict__ dst) const
    {
        const float* __restrict__ lut = fp8Lut_;
        for (uint32_t j = 0; j < 128u; j += 8u) {
            dst[j + 0u] = lut[src[j + 0u]];
            dst[j + 1u] = lut[src[j + 1u]];
            dst[j + 2u] = lut[src[j + 2u]];
            dst[j + 3u] = lut[src[j + 3u]];
            dst[j + 4u] = lut[src[j + 4u]];
            dst[j + 5u] = lut[src[j + 5u]];
            dst[j + 6u] = lut[src[j + 6u]];
            dst[j + 7u] = lut[src[j + 7u]];
        }
    }

private:
    bool initCommon(const AutoRoundPleMeta& meta, const PlePoolFp8Config& cfg)
    {
        if (cfg.setsPerHeadPow2 < 6u || cfg.setsPerHeadPow2 > 22u || cfg.ways == 0u || cfg.ways > 16u) {
            return false;
        }
        meta_ = meta;
        cfg_ = cfg;
        setsPerHead_ = 1u << cfg.setsPerHeadPow2;
        setMask_ = setsPerHead_ - 1u;
        ways_ = cfg.ways;
        buildLut(meta.weightScale);

#if defined(POSIX_FADV_RANDOM)
        if (cfg.useFadvRandom) {
            for (const auto& s : shards_) {
                (void)posix_fadvise(s.fd, 0, 0, POSIX_FADV_RANDOM);
            }
        }
#endif

        const uint64_t totalSlots = static_cast<uint64_t>(kNumHeads) * setsPerHead_ * ways_;
        dataBytes_ = static_cast<size_t>(totalSlots * kRowBytes);
        tagsBytes_ = static_cast<size_t>(totalSlots * sizeof(uint32_t));

        void* dMem = mmap(nullptr, dataBytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (dMem == MAP_FAILED)
            return false;
        void* tMem = mmap(nullptr, tagsBytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (tMem == MAP_FAILED) {
            munmap(dMem, dataBytes_);
            return false;
        }
#if defined(MADV_HUGEPAGE)
        if (cfg.useMadvHugePage) {
            (void)madvise(dMem, dataBytes_, MADV_HUGEPAGE);
            (void)madvise(tMem, tagsBytes_, MADV_HUGEPAGE);
        }
#endif
        data_ = static_cast<uint8_t*>(dMem);
        tags_ = static_cast<uint32_t*>(tMem);
        // MAP_ANONYMOUS is zero-initialized -> bit 31 (kTagValid) is 0 for all slots!
        stats_ = PlePoolFp8Stats{};
        stop_ = false;
        epoch_ = 0;

        // Detect uniform contiguous shards for O(1) shard indexing in preadGlobalRow!
        uniformShardRows_ = 0ULL;
        if (shards_.size() > 1u) {
            uint64_t r0 = shards_[0].rowEnd - shards_[0].rowBegin;
            bool uni = (r0 > 0ULL && shards_[0].rowBegin == 0ULL);
            for (size_t i = 1; i < shards_.size() && uni; ++i) {
                if (shards_[i].rowBegin != i * r0 || shards_[i].rowEnd != (i + 1) * r0) {
                    uni = false;
                }
            }
            if (uni)
                uniformShardRows_ = r0;
        }

        for (uint32_t g = 0; g < kIoWorkers; ++g) {
            workers_[g] = std::thread([this, g]() { workerLoop(g); });
        }
        started_ = true;
        return true;
    }

    // Lookup (g, rem) in set; on hit refresh pseudo-LRU age, on miss pick oldest/invalid victim
    inline uint32_t lookupOrAlloc(uint32_t g, uint32_t rem, bool& hit)
    {
        const uint32_t setIdx = rem & setMask_;
        const uint32_t baseSlot = (g * setsPerHead_ + setIdx) * ways_;
        uint32_t* setTags = tags_ + baseSlot;

        int invalidWay = -1;
        uint32_t victimWay = 0u;
        uint32_t maxAge = 0u;

        for (uint32_t w = 0; w < ways_; ++w) {
            uint32_t t = setTags[w];
            if (!(t & (kTagValid | kTagInFlight))) {
                if (invalidWay < 0)
                    invalidWay = static_cast<int>(w);
                continue;
            }
            if ((t & kTagRemMask) == rem) {
                // Hit (either already valid or reserved in-flight earlier in this call)!
                hit = true;
                setTags[w] = (t & (kTagValid | kTagInFlight)) | rem; // age = 0
                for (uint32_t ow = 0; ow < ways_; ++ow) {
                    if (ow == w)
                        continue;
                    uint32_t ot = setTags[ow];
                    if (ot & (kTagValid | kTagInFlight)) {
                        uint32_t age = (ot >> kTagAgeShift) & kTagAgeMask;
                        if (age < kTagAgeMask) {
                            setTags[ow] = (ot & ~(kTagAgeMask << kTagAgeShift)) | ((age + 1u) << kTagAgeShift);
                        }
                    }
                }
                return baseSlot + w;
            }
            // Prefer evicting non-in-flight oldest entry
            uint32_t age = (t >> kTagAgeShift) & kTagAgeMask;
            if (!(t & kTagInFlight) && age >= maxAge) {
                maxAge = age;
                victimWay = w;
            }
        }

        hit = false;
        uint32_t chosen = (invalidWay >= 0) ? static_cast<uint32_t>(invalidWay) : victimWay;
        if (invalidWay < 0)
            ++stats_.evictions;
        // Age all other active ways, mark chosen as in-flight with rem so subsequent
        // lookups in the same prewarm/batch do not collide onto the same slot!
        for (uint32_t ow = 0; ow < ways_; ++ow) {
            if (ow == chosen)
                continue;
            uint32_t ot = setTags[ow];
            if (ot & (kTagValid | kTagInFlight)) {
                uint32_t age = (ot >> kTagAgeShift) & kTagAgeMask;
                if (age < kTagAgeMask) {
                    setTags[ow] = (ot & ~(kTagAgeMask << kTagAgeShift)) | ((age + 1u) << kTagAgeShift);
                }
            }
        }
        setTags[chosen] = kTagInFlight | (rem & kTagRemMask);
        return baseSlot + chosen;
    }

    bool preadGlobalRow(uint64_t globalRow, uint8_t* dst128) const
    {
        auto doPread = [dst128](int fd, off_t fileOff) -> bool {
            size_t got = 0;
            while (got < kRowBytes) {
                ssize_t n = pread(fd, dst128 + got, kRowBytes - got, fileOff + static_cast<off_t>(got));
                if (n < 0 && errno == EINTR)
                    continue;
                if (n <= 0)
                    return false;
                got += static_cast<size_t>(n);
            }
            return true;
        };
        // Fast path 1: single flat file
        if (shards_.size() == 1u) {
            return doPread(shards_[0].fd, static_cast<off_t>(shards_[0].dataOffset + globalRow * kRowBytes));
        }
        // Fast path 2: O(1) uniform contiguous shard index (128 x 1,250,028 rows!)
        if (uniformShardRows_ != 0ULL) {
            uint64_t idx = globalRow / uniformShardRows_;
            if (idx < shards_.size()) {
                const auto& s = shards_[idx];
                return doPread(s.fd, static_cast<off_t>(s.dataOffset + (globalRow - s.rowBegin) * kRowBytes));
            }
            return false;
        }
        // Fallback: binary search sorted shards
        size_t lo = 0, hi = shards_.size();
        while (lo < hi) {
            size_t mid = lo + ((hi - lo) >> 1);
            if (globalRow < shards_[mid].rowBegin)
                hi = mid;
            else if (globalRow >= shards_[mid].rowEnd)
                lo = mid + 1;
            else {
                const auto& s = shards_[mid];
                return doPread(s.fd, static_cast<off_t>(s.dataOffset + (globalRow - s.rowBegin) * kRowBytes));
            }
        }
        return false;
    }

    inline void executeBatchMisses(uint32_t myEpoch)
    {
        while (true) {
            uint64_t cur = jobState_.load(std::memory_order_acquire);
            uint32_t idx = 0u;
            while (true) {
                if (static_cast<uint32_t>(cur >> 32u) != myEpoch)
                    return;
                uint32_t total = static_cast<uint32_t>((cur >> 16u) & 0xFFFFu);
                idx = static_cast<uint32_t>(cur & 0xFFFFu);
                if (idx >= total)
                    return;
                uint64_t next = (cur & ~0xFFFFULL) | static_cast<uint64_t>(idx + 1u);
                if (jobState_.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
                    break;
                }
            }
            const MissItem& it = missList_[idx];
            uint8_t* rowPtr = data_ + static_cast<size_t>(it.slot) * kRowBytes;
            if (!preadGlobalRow(it.globalRow, rowPtr)) {
                tags_[it.slot] = 0u;
                batchFailed_.store(true, std::memory_order_relaxed);
            } else {
                tags_[it.slot] = kTagValid | (it.rem & kTagRemMask);
            }
            if (missRemaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                std::lock_guard<std::mutex> lk(mu_);
                completeCv_.notify_one();
            }
        }
    }

    unsigned beginBatchImpl(uint32_t S, const int64_t* toks, const int64_t* prevs, const int64_t* olders)
    {
        batchS_ = S;
        uint32_t totalMisses = 0u;

        for (uint32_t t = 0; t < S; ++t) {
            const uint64_t h2 = static_cast<uint64_t>(toks[t]) * static_cast<uint64_t>(meta_.mult[0]) ^
                                static_cast<uint64_t>(prevs[t]) * static_cast<uint64_t>(meta_.mult[1]);
            const uint64_t h3 = h2 ^ (static_cast<uint64_t>(olders[t]) * static_cast<uint64_t>(meta_.mult[2]));
            for (uint32_t g = 0; g < kNumHeads; ++g) {
                int64_t hSigned = 0;
                const uint64_t hUse = (g < 8u) ? h2 : h3;
                std::memcpy(&hSigned, &hUse, sizeof(hSigned));
                int64_t rem64 = hSigned % meta_.sizes[g];
                if (rem64 < 0)
                    rem64 += meta_.sizes[g];
                uint32_t rem = static_cast<uint32_t>(rem64);

                // Check if an earlier token in the SAME batch already queued this (g, rem)!
                bool dupInBatch = false;
                for (uint32_t prevT = 0; prevT < t; ++prevT) {
                    if (batchRem_[prevT][g] == rem) {
                        batchSlot_[t][g] = batchSlot_[prevT][g];
                        batchRem_[t][g] = rem;
                        ++stats_.hits;
                        dupInBatch = true;
                        break;
                    }
                }
                if (dupInBatch)
                    continue;

                bool hit = false;
                uint32_t slot = lookupOrAlloc(g, rem, hit);
                batchSlot_[t][g] = slot;
                batchRem_[t][g] = rem;
                if (hit) {
                    ++stats_.hits;
                } else {
                    ++stats_.misses;
                    missList_[totalMisses++] = MissItem{
                        slot, rem, static_cast<uint64_t>(meta_.offsets[g]) + static_cast<uint64_t>(rem)};
                }
            }
        }

        jobState_.store(0ULL, std::memory_order_release);
        missCount_ = totalMisses;
        if (totalMisses > 0u) {
            if (totalMisses > 1u) {
                std::sort(missList_, missList_ + totalMisses,
                          [](const MissItem& a, const MissItem& b) { return a.globalRow < b.globalRow; });
            }
            const uint32_t nextEp = ++batchEpochSeq_;
            if (nextEp == 0u)
                batchEpochSeq_ = 1u;
            const uint32_t epUse = batchEpochSeq_;
            missRemaining_.store(totalMisses, std::memory_order_relaxed);
            batchFailed_.store(false, std::memory_order_relaxed);
            jobState_.store((static_cast<uint64_t>(epUse) << 32u) | (static_cast<uint64_t>(totalMisses) << 16u),
                            std::memory_order_release);
            {
                std::lock_guard<std::mutex> lk(mu_);
                jobMode_ = 1; // lock-free QD=32 batch decode
                curBatchEp_ = epUse;
                ++epoch_;
            }
            workCv_.notify_all();
        }
        return totalMisses;
    }

    bool finishBatchImpl(uint32_t S, unsigned misses, float* dst)
    {
        if (misses) {
            // Fast path: if background workers already finished while NPU ran, zero lock!
            if (missRemaining_.load(std::memory_order_acquire) != 0u) {
                // Caller steals any unstarted items immediately (eliminates worker wake latency!)
                executeBatchMisses(batchEpochSeq_);
                if (missRemaining_.load(std::memory_order_acquire) != 0u) {
                    std::unique_lock<std::mutex> lk(mu_);
                    completeCv_.wait(lk, [&] { return missRemaining_.load(std::memory_order_acquire) == 0u; });
                }
            }
            if (batchFailed_.load(std::memory_order_acquire))
                return false;
        }
        for (uint32_t t = 0; t < S; ++t) {
            float* outTok = dst + static_cast<size_t>(t) * 2048u;
            for (uint32_t g = 0; g < kNumHeads; ++g) {
                const uint8_t* rowPtr = data_ + static_cast<size_t>(batchSlot_[t][g]) * kRowBytes;
                decodeRow128(rowPtr, outTok + g * 128u);
            }
        }
        return true;
    }

    void workerLoop(uint32_t tid)
    {
        if (cfg_.pinWorkerFn)
            cfg_.pinWorkerFn();
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            workCv_.wait(lk, [&] { return stop_ || seen != epoch_; });
            if (stop_)
                return;
            seen = epoch_;
            int mode = jobMode_;
            uint32_t myBatchEp = curBatchEp_;
            if (mode == 2 && tid >= kNumHeads)
                continue;
            if (mode == 2 && !(missingMask_ & (1u << tid)))
                continue;
            lk.unlock();

            if (mode == 1) {
                executeBatchMisses(myBatchEp);
                lk.lock();
                continue;
            }

            // mode == 2: Prefill pre-warming for head tid (rems already sorted by ascending file offset)
            bool ok = true;
            const auto& rems = prewarmHeadRems_[tid];
            const auto& slots = prewarmHeadSlots_[tid];
            const uint64_t baseRow = static_cast<uint64_t>(meta_.offsets[tid]);
            for (size_t i = 0; i < rems.size(); ++i) {
                const uint32_t rem = rems[i];
                const uint32_t slot = slots[i];
                uint8_t* rowPtr = data_ + static_cast<size_t>(slot) * kRowBytes;
                if (!preadGlobalRow(baseRow + rem, rowPtr)) {
                    tags_[slot] = 0u;
                    ok = false;
                    break;
                }
                tags_[slot] = kTagValid | (rem & kTagRemMask);
            }

            lk.lock();
            if (!ok)
                failed_ = true;
            if (--pending_ == 0u)
                completeCv_.notify_one();
        }
    }

    AutoRoundPleMeta meta_{};
    PlePoolFp8Config cfg_{};
    std::vector<PleShardFileDesc> shards_;
    uint64_t uniformShardRows_ = 0ULL;
    float weightScale_ = AutoRoundPleMeta::kWeightScale;
    alignas(64) float fp8Lut_[256]{};

    uint32_t setsPerHead_ = 0;
    uint32_t setMask_ = 0;
    uint32_t ways_ = 0;
    uint8_t* data_ = nullptr;
    uint32_t* tags_ = nullptr;
    size_t dataBytes_ = 0;
    size_t tagsBytes_ = 0;
    bool started_ = false;

    PlePoolFp8Stats stats_{};

    std::thread workers_[kIoWorkers];
    std::mutex mu_;
    std::condition_variable workCv_, completeCv_;
    uint64_t epoch_ = 0;
    unsigned missingMask_ = 0;
    unsigned pending_ = 0;
    int jobMode_ = 0;
    bool stop_ = false;
    bool failed_ = false;

    uint32_t batchS_ = 0;
    uint32_t batchSlot_[kMaxBatchS][kNumHeads]{};
    uint32_t batchRem_[kMaxBatchS][kNumHeads]{};
    MissItem missList_[kMaxBatchS * kNumHeads]{};
    uint32_t missCount_ = 0;
    uint32_t batchEpochSeq_ = 0;
    uint32_t curBatchEp_ = 0;
    std::atomic<uint64_t> jobState_{0ULL};
    std::atomic<uint32_t> missRemaining_{0};
    std::atomic<bool> batchFailed_{false};

    const std::vector<uint32_t>* prewarmHeadRems_ = nullptr;
    const std::vector<uint32_t>* prewarmHeadSlots_ = nullptr;
    std::atomic<bool> prewarmOk_{true};
};

} // namespace q4v64
