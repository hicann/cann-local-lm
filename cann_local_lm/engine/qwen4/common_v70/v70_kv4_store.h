#pragma once
// Shared KirinX90 v70 256K QSA KV4 Context Store (Issue #15 Feature 1):
//   - Full-resident 256K QSA storage:
//       * 10 QSA layers x maxTokens x 2 KV heads x 160 B K & V (1,600 MiB at 256K)
//       * 10 QSA layers x (maxTokens / 4) x 132 B kblk_i8 (82.5 MiB at 256K)
//   - Chunk RoPE windowing (theta=1e7, partial dim=64, 32 pairs) & base RoPE restore
//   - FP16 chunk ingestion (optional GPU callback or multi-threaded NEON Had16 + 4/6 E2M1)
//   - Exact causal 256K QSA attention (dense tiles + sparse Top-508 kblk_i8 up to 65,536 blocks)
//   - Seamless Decode handoff materializer (exact <= 16K or 16K condensed window for > 16K)
//
// Strictly isolated common header: zero cross-side dependencies, zero device attributes, zero env reads.

#include "qwen4_pd_abi.h"
#include "v70_kv4_had16.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace v70kv4 {

class Kv4ContextStore256K {
public:
    static constexpr uint32_t kMaxCtx256K = kCtx256K;         // 262,144
    static constexpr uint32_t kMaxPrompt256K = kCtx256K - 8u; // 262,136
    static constexpr uint32_t kChunkMax = 4096u;
    static constexpr uint32_t kDecodeWindowMax = 16384u;
    static constexpr uint32_t kDecodeSinkBlocks = 64u;          // 256 sink tokens
    static constexpr uint32_t kDecodeTailBlocks = 1024u;        // 4,096 tail tokens
    static constexpr uint32_t kSparseDenseThresholdBlks = 524u; // 524 * 4 = 2096 -> pos < 2099 dense
    static constexpr uint32_t kSparseTopBlocks = 508u;          // 508 * 4 = 2032 + 0..3 residual
    static constexpr uint32_t kSparseRecentBlocks = 16u;        // 64 pinned local tokens
    static constexpr uint32_t kTileKeys = 32u;                  // 16 KiB K + 16 KiB V = 32 KiB L1D-resident!
    static constexpr uint32_t kIdxTileBlks = 2048u;             // 264 KiB kblk L2-resident tile
    static constexpr uint32_t kRopePairs = 32u;
    static constexpr double kRopeTheta = 10000000.0;
    static constexpr uint32_t kL23QsaIdx = 5u; // Layer 23 = qsaIdx 5
    static constexpr uint32_t kL23RecentMax = 8u;

    struct PerfStats {
        double ingestMs = 0.0;
        double scoreMs = 0.0;
        double attnMs = 0.0;
        uint64_t scoredQueries = 0ULL;
        uint64_t scoredBlocks = 0ULL;
    };

    using ParallelForFn = std::function<void(uint32_t count, const std::function<void(uint32_t, uint32_t)>& body)>;

    struct GpuCallbacks {
        void* ctx = nullptr;
        // Encode [valid, 2, 256] FP16 K & V -> [valid, 2, 160 B] tok_kv4_46_had16
        bool (*encodeKvChunk)(void* ctx, const uint16_t* kSrc, const uint16_t* vSrc, uint8_t* kDst, uint8_t* vDst,
                              uint32_t valid) = nullptr;
        // Pack [nBlocks, 128] FP16 already-pooled block keys -> [nBlocks, 132 B] kblk_i8
        bool (*packKblkChunk)(void* ctx, const uint16_t* blkSrc, uint8_t* kblkDst, uint32_t nBlocks) = nullptr;
    };

    Kv4ContextStore256K() noexcept
    {
        for (uint32_t i = 0u; i < kRopePairs; ++i) {
            ropeFreqs_[i] = std::pow(kRopeTheta, -static_cast<double>(i) / 32.0);
        }
        for (uint32_t q = 0u; q < kQsaLayers; ++q)
            layerFds_[q] = -1;
    }

    ~Kv4ContextStore256K() noexcept { closePaged(); }

    Kv4ContextStore256K(const Kv4ContextStore256K&) = delete;
    Kv4ContextStore256K& operator=(const Kv4ContextStore256K&) = delete;

    void init(uint32_t maxTokens = kMaxCtx256K, bool lazyAlloc = false, bool touchPhysical = false)
    {
        pd70::require(maxTokens >= 4u && maxTokens <= kMaxCtx256K && (maxTokens % 4u) == 0u);
        closePaged();
        maxTokens_ = maxTokens;
        maxBlocks_ = maxTokens / kKBlkTokens;
        lazyAlloc_ = lazyAlloc;
        l23RecentCount_ = 0u;
        for (uint32_t q = 0u; q < kQsaLayers; ++q) {
            validTokens_[q] = 0u;
            validBlocks_[q] = 0u;
            lastBlkScores_[q].clear();
            if (lazyAlloc_) {
                std::vector<TokKv4Head256>().swap(kPlane_[q]);
                std::vector<TokKv4Head256>().swap(vPlane_[q]);
                std::vector<KBlkI8>().swap(kblk_[q]);
            } else {
                const size_t kvCount = static_cast<size_t>(maxTokens_) * kQsaKvHeads;
                kPlane_[q].assign(kvCount, TokKv4Head256{});
                vPlane_[q].assign(kvCount, TokKv4Head256{});
                kblk_[q].assign(maxBlocks_, KBlkI8{});
                if (touchPhysical) {
                    touchPages(kPlane_[q].data(), kPlane_[q].size() * sizeof(TokKv4Head256));
                    touchPages(vPlane_[q].data(), vPlane_[q].size() * sizeof(TokKv4Head256));
                    touchPages(kblk_[q].data(), kblk_[q].size() * sizeof(KBlkI8));
                }
            }
        }
        for (uint32_t r = 0u; r < kL23RecentMax; ++r) {
            l23RecentQueryPos_[r] = 0u;
            l23RecentScores_[r].clear();
        }
    }

    // O_DIRECT single-active-layer paged 256K KV4 store for <= 11 GiB offload (HAD-W24):
    // Keeps ONLY 1 active QSA layer K+V plane (160 MiB at 256K) + 10-layer kblk_i8 (82.5 MiB)
    // in RAM (242.5 MiB total vs 1,682.5 MiB in-RAM) while backing all 10 layers with O_DIRECT
    // 4 KiB-aligned files (0.000% Linux page cache!). Bit-identical to in-RAM mode.
    void initPaged(uint32_t maxTokens, const std::string& backingDir, bool touchPhysical = false)
    {
        pd70::require(maxTokens >= 128u && maxTokens <= kMaxCtx256K && (maxTokens % 128u) == 0u);
        pd70::require(!backingDir.empty());
        closePaged();
        maxTokens_ = maxTokens;
        maxBlocks_ = maxTokens / kKBlkTokens;
        lazyAlloc_ = false;
        pagedMode_ = true;
        activeLayer_ = UINT32_MAX;
        planeBytes_ = static_cast<size_t>(maxTokens_) * kQsaKvHeads * sizeof(TokKv4Head256);
        pd70::require((planeBytes_ % 4096u) == 0u);
        void* buf = nullptr;
        pd70::require(posix_memalign(&buf, 4096u, 2u * planeBytes_) == 0 && buf != nullptr, pd70::Error::NoMemory);
        activeBuf_ = static_cast<uint8_t*>(buf);
        if (touchPhysical) {
            std::memset(activeBuf_, 0, 2u * planeBytes_);
        }
        l23RecentCount_ = 0u;
        for (uint32_t q = 0u; q < kQsaLayers; ++q) {
            validTokens_[q] = 0u;
            validBlocks_[q] = 0u;
            lastBlkScores_[q].clear();
            std::vector<TokKv4Head256>().swap(kPlane_[q]);
            std::vector<TokKv4Head256>().swap(vPlane_[q]);
            kblk_[q].assign(maxBlocks_, KBlkI8{});
            if (touchPhysical)
                touchPages(kblk_[q].data(), kblk_[q].size() * sizeof(KBlkI8));
            char fname[64];
            std::snprintf(fname, sizeof(fname), "/kv4_paged_l%02u.bin", q);
            layerPaths_[q] = backingDir + fname;
            int flags = O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC;
#if defined(O_DIRECT)
            flags |= O_DIRECT;
#endif
            int fd = ::open(layerPaths_[q].c_str(), flags, 0600);
            if (fd < 0) {
                closePaged();
                throw pd70::Error::Visibility;
            }
#if defined(__APPLE__) && defined(F_NOCACHE)
            if (::fcntl(fd, F_NOCACHE, 1) < 0) {
                ::close(fd);
                closePaged();
                throw pd70::Error::Visibility;
            }
#endif
            layerFds_[q] = fd;
        }
        for (uint32_t r = 0u; r < kL23RecentMax; ++r) {
            l23RecentQueryPos_[r] = 0u;
            l23RecentScores_[r].clear();
        }
    }

    bool pagedMode() const noexcept { return pagedMode_; }

    double measurePagedMincorePct() const noexcept
    {
        if (!pagedMode_)
            return 0.0;
        const long psRaw = ::sysconf(_SC_PAGESIZE);
        if (psRaw <= 0)
            return 0.0;
        const size_t ps = static_cast<size_t>(psRaw);
        uint64_t resident = 0ULL, total = 0ULL;
        for (uint32_t q = 0u; q < kQsaLayers; ++q) {
            if (layerFds_[q] < 0 || validTokens_[q] == 0u)
                continue;
            const size_t rawLen = std::min<size_t>(
                16ULL * 1024ULL * 1024ULL, static_cast<size_t>(validTokens_[q]) * kQsaKvHeads * sizeof(TokKv4Head256));
            const size_t mapLen = (rawLen / ps) * ps;
            if (mapLen == 0u)
                continue;
            const size_t nPages = mapLen / ps;
            void* m = ::mmap(nullptr, mapLen, PROT_READ, MAP_SHARED, layerFds_[q], 0);
            if (m == MAP_FAILED)
                continue;
#if defined(__APPLE__)
            std::vector<char> vec(nPages, 0);
#else
            std::vector<unsigned char> vec(nPages, 0);
#endif
            if (::mincore(m, mapLen, vec.data()) == 0) {
                for (size_t i = 0u; i < nPages; ++i)
                    if (vec[i] & 1)
                        ++resident;
                total += nPages;
            }
            ::munmap(m, mapLen);
        }
        return total ? (100.0 * static_cast<double>(resident) / static_cast<double>(total)) : 0.0;
    }

    void resetValid() noexcept
    {
        l23RecentCount_ = 0u;
        activeLayer_ = UINT32_MAX;
        for (uint32_t q = 0u; q < kQsaLayers; ++q) {
            validTokens_[q] = 0u;
            validBlocks_[q] = 0u;
            lastBlkScores_[q].clear();
        }
        for (uint32_t r = 0u; r < kL23RecentMax; ++r) {
            l23RecentQueryPos_[r] = 0u;
            l23RecentScores_[r].clear();
        }
    }

    void setGpuCallbacks(const GpuCallbacks& cb) noexcept { gpuCb_ = cb; }

    void resetPerfStats() noexcept { perfStats_ = PerfStats{}; }
    void recordExternalAttnMs(double ms) noexcept { perfStats_.attnMs += ms; }
    const PerfStats& perfStats() const noexcept { return perfStats_; }

    uint32_t maxTokens() const noexcept { return maxTokens_; }
    uint32_t maxBlocks() const noexcept { return maxBlocks_; }
    uint32_t validTokens(uint32_t qsaIdx) const noexcept { return (qsaIdx < kQsaLayers) ? validTokens_[qsaIdx] : 0u; }
    uint32_t validBlocks(uint32_t qsaIdx) const noexcept { return (qsaIdx < kQsaLayers) ? validBlocks_[qsaIdx] : 0u; }

    uint64_t capacityKv4Bytes() const noexcept { return Budget256K::calcKv4Bytes(maxTokens_); }
    uint64_t capacityKblkBytes() const noexcept { return Budget256K::calcKBlkI8Bytes(maxTokens_); }
    uint64_t allocatedBytes() const noexcept
    {
        uint64_t total = pagedMode_ ? (2ULL * static_cast<uint64_t>(planeBytes_)) : 0ULL;
        for (uint32_t q = 0u; q < kQsaLayers; ++q) {
            total += static_cast<uint64_t>(kPlane_[q].capacity()) * sizeof(TokKv4Head256);
            total += static_cast<uint64_t>(vPlane_[q].capacity()) * sizeof(TokKv4Head256);
            total += static_cast<uint64_t>(kblk_[q].capacity()) * sizeof(KBlkI8);
        }
        return total;
    }

    const TokKv4Head256* kPtr(uint32_t qsaIdx) const noexcept
    {
        return (qsaIdx < kQsaLayers && !kPlane_[qsaIdx].empty()) ? kPlane_[qsaIdx].data() : nullptr;
    }
    const TokKv4Head256* vPtr(uint32_t qsaIdx) const noexcept
    {
        return (qsaIdx < kQsaLayers && !vPlane_[qsaIdx].empty()) ? vPlane_[qsaIdx].data() : nullptr;
    }
    const KBlkI8* kblkPtr(uint32_t qsaIdx) const noexcept
    {
        return (qsaIdx < kQsaLayers && !kblk_[qsaIdx].empty()) ? kblk_[qsaIdx].data() : nullptr;
    }

    uint32_t l23RecentCount() const noexcept { return l23RecentCount_; }
    uint32_t l23RecentQueryPos(uint32_t r) const noexcept { return (r < l23RecentCount_) ? l23RecentQueryPos_[r] : 0u; }
    const std::vector<float>& l23RecentScores(uint32_t r) const noexcept
    {
        return l23RecentScores_[r < kL23RecentMax ? r : 0u];
    }

    // ------------------------------------------------------------------------
    // 1. Chunk RoPE windowing & base RoPE restoration (exact Qwen4 theta=1e7)
    // ------------------------------------------------------------------------
    void fillChunkRopeTo(float* cosBase, float* sinBase, uint32_t origin, uint32_t valid) const
    {
        pd70::require(cosBase != nullptr && sinBase != nullptr && valid > 0u && valid <= kChunkMax &&
                      origin <= kMaxCtx256K - valid);
        for (uint32_t m = 0u; m < valid; ++m) {
            const double pos = static_cast<double>(origin + m);
            float* cRow = cosBase + static_cast<size_t>(m) * kRopePairs;
            float* sRow = sinBase + static_cast<size_t>(m) * kRopePairs;
            for (uint32_t i = 0u; i < kRopePairs; ++i) {
                const double angle = pos * ropeFreqs_[i];
                cRow[i] = static_cast<float>(std::cos(angle));
                sRow[i] = static_cast<float>(std::sin(angle));
            }
        }
    }

    void fillChunkRope(uint32_t* pdState, uint32_t origin, uint32_t valid) const
    {
        pd70::require(pdState != nullptr && valid > 0u && valid <= kChunkMax && origin <= kMaxCtx256K - valid);
        float* cosBase = reinterpret_cast<float*>(pdState + pd70::ropeCos.n);
        float* sinBase = reinterpret_cast<float*>(pdState + pd70::ropeSin.n);
        fillChunkRopeTo(cosBase, sinBase, origin, valid);
    }

    void restoreBaseRope(uint32_t* pdState, uint32_t rows = kChunkMax) const
    {
        pd70::require(pdState != nullptr && rows > 0u && rows <= pd70::maxCtx);
        float* cosBase = reinterpret_cast<float*>(pdState + pd70::ropeCos.n);
        float* sinBase = reinterpret_cast<float*>(pdState + pd70::ropeSin.n);
        for (uint32_t p = 0u; p < rows; ++p) {
            const double pos = static_cast<double>(p);
            float* cRow = cosBase + static_cast<size_t>(p) * kRopePairs;
            float* sRow = sinBase + static_cast<size_t>(p) * kRopePairs;
            for (uint32_t i = 0u; i < kRopePairs; ++i) {
                const double angle = pos * ropeFreqs_[i];
                cRow[i] = static_cast<float>(std::cos(angle));
                sRow[i] = static_cast<float>(std::sin(angle));
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. Chunk FP16 -> tok_kv4_46_had16 + kblk_i8 ingestion
    // ------------------------------------------------------------------------
    void ingestChunkFp16(uint32_t qsaIdx, uint32_t origin, uint32_t valid, const uint16_t* kStaging,
                         const uint16_t* vStaging, const uint16_t* blkStaging, bool hasSparseBlk,
                         const ParallelForFn& pfor = {})
    {
        pd70::require(qsaIdx < kQsaLayers && valid > 0u && valid <= kChunkMax);
        pd70::require((origin % kKBlkTokens) == 0u && origin <= maxTokens_ && valid <= maxTokens_ - origin);
        pd70::require(kStaging != nullptr && vStaging != nullptr);
        const auto tIng0 = std::chrono::steady_clock::now();
        TokKv4Head256* kDst = nullptr;
        TokKv4Head256* vDst = nullptr;
        if (pagedMode_) {
            pd70::require((origin % 64u) == 0u);
            ensureActiveLayerLoaded(qsaIdx);
            kDst = activeK() + static_cast<size_t>(origin) * kQsaKvHeads;
            vDst = activeV() + static_cast<size_t>(origin) * kQsaKvHeads;
        } else {
            ensureLayerCapacity(qsaIdx, origin + valid);
            kDst = kPlane_[qsaIdx].data() + static_cast<size_t>(origin) * kQsaKvHeads;
            vDst = vPlane_[qsaIdx].data() + static_cast<size_t>(origin) * kQsaKvHeads;
        }

        bool kvDone = false;
        if (gpuCb_.encodeKvChunk != nullptr) {
            kvDone = gpuCb_.encodeKvChunk(gpuCb_.ctx, kStaging, vStaging, reinterpret_cast<uint8_t*>(kDst),
                                          reinterpret_cast<uint8_t*>(vDst), valid);
        }
        if (!kvDone) {
            auto encodeRange = [&](uint32_t mLo, uint32_t mHi) {
                for (uint32_t m = mLo; m < mHi; ++m) {
                    const uint16_t* kRow = kStaging + static_cast<size_t>(m) * 512u;
                    const uint16_t* vRow = vStaging + static_cast<size_t>(m) * 512u;
                    encodeHead256F16(kRow + 0u, kDst[static_cast<size_t>(m) * 2u + 0u]);
                    encodeHead256F16(kRow + 256u, kDst[static_cast<size_t>(m) * 2u + 1u]);
                    encodeHead256F16(vRow + 0u, vDst[static_cast<size_t>(m) * 2u + 0u]);
                    encodeHead256F16(vRow + 256u, vDst[static_cast<size_t>(m) * 2u + 1u]);
                }
            };
            runParallel(pfor, valid, encodeRange);
        }
        if (pagedMode_) {
            const size_t offB = static_cast<size_t>(origin) * kQsaKvHeads * sizeof(TokKv4Head256);
            const size_t rawB = static_cast<size_t>(valid) * kQsaKvHeads * sizeof(TokKv4Head256);
            const size_t alignedB = (rawB + 4095u) & ~size_t(4095u);
            pd70::require((offB % 4096u) == 0u && offB + alignedB <= planeBytes_);
            if (alignedB > rawB) {
                std::memset(activeBuf_ + offB + rawB, 0, alignedB - rawB);
                std::memset(activeBuf_ + planeBytes_ + offB + rawB, 0, alignedB - rawB);
            }
            pwriteExact(layerFds_[qsaIdx], activeBuf_ + offB, alignedB, static_cast<off_t>(offB));
            pwriteExact(layerFds_[qsaIdx], activeBuf_ + planeBytes_ + offB, alignedB,
                        static_cast<off_t>(planeBytes_ + offB));
        }
        if (origin + valid > validTokens_[qsaIdx]) {
            validTokens_[qsaIdx] = origin + valid;
        }

        if (hasSparseBlk && blkStaging != nullptr) {
            const uint32_t nBlk = valid / kKBlkTokens;
            const uint32_t blkOrigin = origin / kKBlkTokens;
            if (nBlk > 0u) {
                KBlkI8* bDst = kblk_[qsaIdx].data() + blkOrigin;
                bool blkDone = false;
                if (gpuCb_.packKblkChunk != nullptr) {
                    blkDone = gpuCb_.packKblkChunk(gpuCb_.ctx, blkStaging, reinterpret_cast<uint8_t*>(bDst), nBlk);
                }
                if (!blkDone) {
                    auto packRange = [&](uint32_t bLo, uint32_t bHi) {
                        for (uint32_t b = bLo; b < bHi; ++b) {
                            encodeKBlkI8F16(blkStaging + static_cast<size_t>(b) * kKBlkDim, bDst[b]);
                        }
                    };
                    runParallel(pfor, nBlk, packRange);
                }
                if (blkOrigin + nBlk > validBlocks_[qsaIdx]) {
                    validBlocks_[qsaIdx] = blkOrigin + nBlk;
                }
            }
        }
        perfStats_.ingestMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tIng0)
                                   .count();
    }

    // ------------------------------------------------------------------------
    // 3. Causal 256K QSA Attention over Kv4ContextStore256K
    //    - Dense (< 2099 or !sparse): 256-token Had16 tiles across [0..pos]
    //    - Sparse (pos >= 2099): scoreQsaIndexer4H over all pos/4 blocks (<=65,536),
    //      exact Top-508 blocks (16 pinned recent + 492 top distant) + 0..3 residual,
    //      decode ONLY selected <= 2035 tokens in 256-tok tiles (<= 384 KiB/thread)
    //    - Exact FP32 online-softmax accumulation + Had16 linearity (zero inv-H16 on K & V)
    // ------------------------------------------------------------------------
    void runQsaAttention256K(uint32_t qsaIdx, uint32_t origin, uint32_t valid, bool sparse, const uint16_t* apBase,
                             const float* qnorm256, const float* chunkCos, const float* chunkSin,
                             const uint16_t* qidxHBase, float* outGated32, int8_t* outActNz, float* outSc4,
                             const ParallelForFn& pfor = {}, uint32_t mRangeLo = 0u, uint32_t mRangeHi = UINT32_MAX)
    {
        pd70::require(qsaIdx < kQsaLayers && valid > 0u && valid <= kChunkMax);
        pd70::require(origin <= validTokens_[qsaIdx] && valid <= validTokens_[qsaIdx] - origin);
        pd70::require(apBase != nullptr && qnorm256 != nullptr && chunkCos != nullptr && chunkSin != nullptr);
        pd70::require(outGated32 != nullptr || (outActNz != nullptr && outSc4 != nullptr));
        if (sparse) {
            pd70::require(qidxHBase != nullptr && validBlocks_[qsaIdx] >= (origin + valid) / kKBlkTokens);
        }
        const uint32_t effLo = std::min(mRangeLo, valid);
        const uint32_t effHi = std::min(mRangeHi, valid);
        const bool isPartialRange = (effLo != 0u || effHi != valid);
        if (effLo >= effHi)
            return;

        if (pagedMode_)
            ensureActiveLayerLoaded(qsaIdx);
        const TokKv4Head256* kStore = pagedMode_ ? activeK() : kPlane_[qsaIdx].data();
        const TokKv4Head256* vStore = pagedMode_ ? activeV() : vPlane_[qsaIdx].data();
        const KBlkI8* blkStore = sparse ? kblk_[qsaIdx].data() : nullptr;

        const uint32_t l23Win = (!isPartialRange && sparse && qsaIdx == kL23QsaIdx) ?
                                    std::min<uint32_t>(kL23RecentMax, valid) :
                                    0u;
        const uint32_t l23RowBase = (l23Win > 0u) ? (valid - l23Win) : valid;
        if (l23Win > 0u) {
            l23RecentCount_ = l23Win;
            for (uint32_t r = 0u; r < l23Win; ++r) {
                l23RecentQueryPos_[r] = origin + l23RowBase + r;
                l23RecentScores_[r].clear();
            }
        }
        if (!isPartialRange && sparse) {
            lastBlkScores_[qsaIdx].clear();
        }

        const auto tAttnWall0 = std::chrono::steady_clock::now();
        std::atomic<uint64_t> totalScoreNs{0ULL};
        std::atomic<uint64_t> totalAttnNs{0ULL};
        std::atomic<uint64_t> totalScoredQueries{0ULL};
        std::atomic<uint64_t> totalScoredBlocks{0ULL};

        struct ThreadQsaScratch {
            alignas(64) uint16_t kTileF16[kTileKeys * kQsaHeadDim];
            alignas(64) uint16_t vTileF16[kTileKeys * kQsaHeadDim];
            alignas(64) float idxTileSc[4][kIdxTileBlks];
            alignas(64) int8_t q8[16][4][kKBlkDim];
            alignas(64) float qSc[16][4];
            alignas(64) uint32_t selBlks16[16][kSparseTopBlocks];
            std::vector<std::pair<float, uint32_t>> cand[16];
            std::vector<std::pair<float, uint32_t>> tieBuf;
            ThreadQsaScratch()
            {
                for (uint32_t i = 0u; i < 16u; ++i)
                    cand[i].reserve(2560u);
                tieBuf.reserve(2048u);
            }
        };

        auto workRows = [&](uint32_t mLo, uint32_t mHi) {
            // Zero per-task heap allocations: reuse compact thread-local L1/L2-resident scratch!
            thread_local ThreadQsaScratch scr;
            uint16_t* kTileF16 = scr.kTileF16;
            uint16_t* vTileF16 = scr.vTileF16;

            alignas(64) uint16_t qHadH[4][8][kQsaHeadDim];
            alignas(64) uint16_t oAccH[4][8][kQsaHeadDim];
            alignas(64) float mMax[4][8];
            alignas(64) float lSum[4][8];
            alignas(64) float tileScoresA[8][kTileKeys];
            alignas(64) float tileScoresB[8][kTileKeys];
            alignas(64) uint16_t tileProbsHA[8][kTileKeys];
            alignas(64) uint16_t tileProbsHB[8][kTileKeys];
            alignas(64) float alpha8A[8];
            alignas(64) float alpha8B[8];
            alignas(64) float gated16[16][kQsaHeadDim];
            alignas(64) uint32_t common4[kSparseTopBlocks];
            alignas(64) uint32_t extra4[4][kSparseTopBlocks];
            alignas(64) uint32_t pairCom[6][kSparseTopBlocks];
            alignas(64) uint32_t remA[4][kSparseTopBlocks];
            alignas(64) uint32_t remB[4][kSparseTopBlocks];
            alignas(64) uint32_t uniq1[4][kSparseTopBlocks];

            auto cmpDesc = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
                return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
            };

            auto attendTileForRow = [&](uint32_t r, uint32_t nKeys) {
                computeTileQk8F16(qHadH[r], kTileF16, nKeys, tileScoresA);
                const bool first = softmaxTile8F16(tileScoresA, nKeys, tileProbsHA, alpha8A, mMax[r], lSum[r]);
                accumTilePv8F16(tileProbsHA, vTileF16, nKeys, alpha8A, first, oAccH[r]);
            };

            auto attendTileForPair = [&](uint32_t rA, uint32_t rB, uint32_t nKeys) {
                computeTileQk2Tok8F16(qHadH[rA], qHadH[rB], kTileF16, nKeys, tileScoresA, tileScoresB);
                const bool firstA = softmaxTile8F16(tileScoresA, nKeys, tileProbsHA, alpha8A, mMax[rA], lSum[rA]);
                const bool firstB = softmaxTile8F16(tileScoresB, nKeys, tileProbsHB, alpha8B, mMax[rB], lSum[rB]);
                accumTilePv2Tok8F16(tileProbsHA, tileProbsHB, vTileF16, nKeys, alpha8A, alpha8B, firstA, firstB,
                                    oAccH[rA], oAccH[rB]);
            };

            auto decodeRangeToTile = [&](uint32_t kvHead, uint32_t tokBase, uint32_t nKeys) {
                for (uint32_t j = 0u; j < nKeys; ++j) {
                    const size_t idx = static_cast<size_t>(tokBase + j) * kQsaKvHeads + kvHead;
                    decodeHead256HadDomainF16(kStore[idx], kTileF16 + static_cast<size_t>(j) * kQsaHeadDim);
                    decodeHead256HadDomainF16(vStore[idx], vTileF16 + static_cast<size_t>(j) * kQsaHeadDim);
                }
            };

            auto decodeBlocksToTile = [&](uint32_t kvHead, const uint32_t* blks, uint32_t nBlks) {
                for (uint32_t bi = 0u; bi < nBlks; ++bi) {
                    const uint32_t t0 = blks[bi] * kKBlkTokens;
                    for (uint32_t k = 0u; k < kKBlkTokens; ++k) {
                        const uint32_t j = bi * kKBlkTokens + k;
                        const size_t idx = static_cast<size_t>(t0 + k) * kQsaKvHeads + kvHead;
                        decodeHead256HadDomainF16(kStore[idx], kTileF16 + static_cast<size_t>(j) * kQsaHeadDim);
                        decodeHead256HadDomainF16(vStore[idx], vTileF16 + static_cast<size_t>(j) * kQsaHeadDim);
                    }
                }
            };

            auto finalizeRowKvHead = [&](uint32_t r, uint32_t m, uint32_t kvHead, float& rowPeak) {
                const uint32_t firstHead = kvHead * 8u;
                alignas(64) float oF32[kQsaHeadDim];
                for (uint32_t hq = 0u; hq < 8u; ++hq) {
                    const uint32_t head = firstHead + hq;
                    const float invL = 8.0f / std::max(lSum[r][hq], 1.e-12f);
                    const uint16_t* oh = oAccH[r][hq];
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
                    const float32x4_t vInvL = vdupq_n_f32(invL);
                    const float16_t* ohp = reinterpret_cast<const float16_t*>(oh);
                    for (uint32_t c = 0u; c < kQsaHeadDim; c += 8u) {
                        const float16x8_t vh = vld1q_f16(ohp + c);
                        vst1q_f32(oF32 + c + 0u, vmulq_f32(vcvt_f32_f16(vget_low_f16(vh)), vInvL));
                        vst1q_f32(oF32 + c + 4u, vmulq_f32(vcvt_f32_f16(vget_high_f16(vh)), vInvL));
                    }
#else
                    for (uint32_t c = 0u; c < kQsaHeadDim; ++c)
                        oF32[c] = f16ToF32(oh[c]) * invL;
#endif
                    had16BlocksInPlace(oF32, kQsaHeadDim);
                    const uint16_t* gateSrc = apBase +
                                              (static_cast<size_t>(2u * head + 1u) * kChunkMax + m) * kQsaHeadDim;
                    float* dst = gated16[head];
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
                    const float16_t* gp = reinterpret_cast<const float16_t*>(gateSrc);
                    float32x4_t vPeak = vdupq_n_f32(rowPeak);
                    for (uint32_t c = 0u; c < kQsaHeadDim; c += 8u) {
                        const float16x8_t gh = vld1q_f16(gp + c);
                        const float32x4_t y0 = vmulq_f32(vld1q_f32(oF32 + c + 0u),
                                                         fastSigmoid4(vcvt_f32_f16(vget_low_f16(gh))));
                        const float32x4_t y1 = vmulq_f32(vld1q_f32(oF32 + c + 4u),
                                                         fastSigmoid4(vcvt_f32_f16(vget_high_f16(gh))));
                        vst1q_f32(dst + c + 0u, y0);
                        vst1q_f32(dst + c + 4u, y1);
                        vPeak = vmaxq_f32(vPeak, vmaxq_f32(vabsq_f32(y0), vabsq_f32(y1)));
                    }
                    rowPeak = vmaxvq_f32(vPeak);
#else
                    for (uint32_t c = 0u; c < kQsaHeadDim; ++c) {
                        const float y = oF32[c] * sigmoidClamp(f16ToF32(gateSrc[c]));
                        dst[c] = y;
                        const float ay = std::fabs(y);
                        if (ay > rowPeak)
                            rowPeak = ay;
                    }
#endif
                    if (outGated32 != nullptr) {
                        std::memcpy(outGated32 + (static_cast<size_t>(head) * kChunkMax + m) * kQsaHeadDim, dst,
                                    kQsaHeadDim * sizeof(float));
                    }
                }
            };

            uint64_t localScoreNs = 0ULL;
            uint64_t localAttnNs = 0ULL;
            uint64_t localQueries = 0ULL;
            uint64_t localBlocks = 0ULL;

            // Process sub-blocks of up to 16 consecutive tokens so L2-tiled 4-query SDOT
            // reuses each 264 KiB kblk tile across all 16 queries (16x DRAM bandwidth cut!).
            for (uint32_t sb = mLo; sb < mHi; sb += 16u) {
                const uint32_t nSub = std::min<uint32_t>(16u, mHi - sb);
                bool isSp16[16]{};
                bool capLast16[16]{};
                bool capL23_16[16]{};
                uint32_t comp16[16]{};
                uint32_t activeSlot[16]{};
                uint32_t nAct = 0u;
                uint32_t maxComp = 0u;

                for (uint32_t r = 0u; r < nSub; ++r) {
                    const uint32_t m = sb + r;
                    const uint32_t pos = origin + m;
                    comp16[r] = (pos + 1u) / kKBlkTokens;
                    isSp16[r] = sparse && (comp16[r] > kSparseDenseThresholdBlks);
                    capLast16[r] = !isPartialRange && sparse && (m == valid - 1u) && (comp16[r] > 0u);
                    capL23_16[r] = (l23Win > 0u) && (m >= l23RowBase) && (comp16[r] > 0u);
                    if (isSp16[r] || capLast16[r] || capL23_16[r]) {
                        activeSlot[nAct++] = r;
                        if (comp16[r] > maxComp)
                            maxComp = comp16[r];
                    }
                }

                if (nAct > 0u) {
                    const auto ts0 = std::chrono::steady_clock::now();
                    constexpr uint32_t kSelect = kSparseTopBlocks - kSparseRecentBlocks;
                    float minTopK[16]{};
                    alignas(64) float qTmp[kKBlkDim];

                    for (uint32_t a = 0u; a < nAct; ++a) {
                        const uint32_t r = activeSlot[a];
                        const uint32_t m = sb + r;
                        for (uint32_t h = 0u; h < 4u; ++h) {
                            const uint16_t* qh = qidxHBase + (static_cast<size_t>(h) * kChunkMax + m) * kKBlkDim;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
                            const float16_t* qhp = reinterpret_cast<const float16_t*>(qh);
                            for (uint32_t d = 0u; d < kKBlkDim; d += 8u) {
                                const float16x8_t vh = vld1q_f16(qhp + d);
                                vst1q_f32(qTmp + d + 0u, vcvt_f32_f16(vget_low_f16(vh)));
                                vst1q_f32(qTmp + d + 4u, vcvt_f32_f16(vget_high_f16(vh)));
                            }
#else
                            for (uint32_t d = 0u; d < kKBlkDim; ++d)
                                qTmp[d] = f16ToF32(qh[d]);
#endif
                            quantizeQueryI8(qTmp, scr.q8[a][h], scr.qSc[a][h]);
                        }
                        if (capLast16[r])
                            lastBlkScores_[qsaIdx].resize(comp16[r]);
                        if (capL23_16[r])
                            l23RecentScores_[m - l23RowBase].resize(comp16[r]);
                        scr.cand[a].clear();
                        minTopK[a] = -1.0f;
                    }

                    auto processTileQuery = [&](uint32_t a, uint32_t b0, uint32_t tileLen, const float* ts) {
                        const uint32_t r = activeSlot[a];
                        const uint32_t m = sb + r;
                        const uint32_t comp = comp16[r];
                        if (b0 < comp) {
                            const uint32_t vCap = std::min(tileLen, comp - b0);
                            if (capLast16[r])
                                std::memcpy(lastBlkScores_[qsaIdx].data() + b0, ts, vCap * sizeof(float));
                            if (capL23_16[r])
                                std::memcpy(l23RecentScores_[m - l23RowBase].data() + b0, ts, vCap * sizeof(float));
                        }
                        if (!isSp16[r])
                            return;
                        const uint32_t nFree = comp - kSparseRecentBlocks;
                        if (b0 >= nFree)
                            return;
                        const uint32_t vFree = std::min(tileLen, nFree - b0);
                        if (b0 == 0u) {
                            uint32_t tmpIdx[kSelect];
                            selectTopKFastHistogram(ts, vFree, kSelect, tmpIdx, scr.tieBuf);
                            auto& cVec = scr.cand[a];
                            cVec.resize(kSelect);
                            float mn = 3.40282346e38f;
                            for (uint32_t i = 0u; i < kSelect; ++i) {
                                const uint32_t idx = tmpIdx[i];
                                const float sc = ts[idx];
                                cVec[i] = {sc, idx};
                                if (sc < mn)
                                    mn = sc;
                            }
                            minTopK[a] = mn;
                        } else {
                            // Strictly greater than minTopK[a]: later tiles have strictly larger block indices,
                            // so equal scores can never beat any existing element in cand[a] under (score>, idx<)!
                            const float thr = minTopK[a];
                            auto& cVec = scr.cand[a];
                            uint32_t j = 0u;
#if defined(__aarch64__)
                            const float32x4_t vThr = vdupq_n_f32(thr);
                            for (; j + 4u <= vFree; j += 4u) {
                                const uint32x4_t mask = vcgtq_f32(vld1q_f32(ts + j), vThr);
                                if (vmaxvq_u32(mask) == 0u)
                                    continue;
                                for (uint32_t k = 0u; k < 4u; ++k) {
                                    const float s = ts[j + k];
                                    if (s > thr)
                                        cVec.emplace_back(s, b0 + j + k);
                                }
                            }
#endif
                            for (; j < vFree; ++j) {
                                const float s = ts[j];
                                if (s > thr)
                                    cVec.emplace_back(s, b0 + j);
                            }
                            if (cVec.size() >= 2048u) {
                                std::nth_element(cVec.begin(), cVec.begin() + kSelect, cVec.end(), cmpDesc);
                                cVec.resize(kSelect);
                                float mn = 3.40282346e38f;
                                for (uint32_t i = 0u; i < kSelect; ++i) {
                                    if (cVec[i].first < mn)
                                        mn = cVec[i].first;
                                }
                                minTopK[a] = mn;
                            }
                        }
                    };

                    for (uint32_t b0 = 0u; b0 < maxComp; b0 += kIdxTileBlks) {
                        const uint32_t tileLen = std::min<uint32_t>(kIdxTileBlks, maxComp - b0);
                        uint32_t g = 0u;
                        for (; g + 4u <= nAct; g += 4u) {
                            scoreQsaIndexer4HBatch4Q8(scr.q8 + g, scr.qSc + g, blkStore + b0, tileLen, scr.idxTileSc[0],
                                                      scr.idxTileSc[1], scr.idxTileSc[2], scr.idxTileSc[3]);
                            for (uint32_t k = 0u; k < 4u; ++k) {
                                processTileQuery(g + k, b0, tileLen, scr.idxTileSc[k]);
                            }
                        }
                        for (; g < nAct; ++g) {
                            scoreQsaIndexer4HQ8(scr.q8[g], scr.qSc[g], blkStore + b0, tileLen, scr.idxTileSc[0]);
                            processTileQuery(g, b0, tileLen, scr.idxTileSc[0]);
                        }
                    }

                    for (uint32_t a = 0u; a < nAct; ++a) {
                        const uint32_t r = activeSlot[a];
                        if (!isSp16[r])
                            continue;
                        auto& cVec = scr.cand[a];
                        if (cVec.size() > kSelect) {
                            std::nth_element(cVec.begin(), cVec.begin() + kSelect, cVec.end(), cmpDesc);
                        }
                        uint32_t* outSel = scr.selBlks16[r];
                        for (uint32_t i = 0u; i < kSelect; ++i)
                            outSel[i] = cVec[i].second;
                        std::sort(outSel, outSel + kSelect);
                        const uint32_t nFree = comp16[r] - kSparseRecentBlocks;
                        for (uint32_t i = 0u; i < kSparseRecentBlocks; ++i)
                            outSel[kSelect + i] = nFree + i;
                    }
                    localScoreNs += static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - ts0)
                            .count());
                    localQueries += nAct;
                    localBlocks += static_cast<uint64_t>(nAct) * maxComp;
                }

                // Process 4-token micro-batches within [sb, sb + nSub) so K/V Had16 decoding & V loads
                // are amortized across 4-way common + all 6 2-token pairs!
                const auto ta0 = std::chrono::steady_clock::now();
                for (uint32_t off = 0u; off < nSub;) {
                    const uint32_t mb = sb + off;
                    const uint32_t nBatch = std::min<uint32_t>(4u, nSub - off);
                    bool allDense = true;
                    bool allSparse = (nBatch == 4u);
                    for (uint32_t r = 0u; r < nBatch; ++r) {
                        if (isSp16[off + r])
                            allDense = false;
                        else
                            allSparse = false;
                    }

                    uint32_t nCommon4 = 0u;
                    uint32_t nExtra4[4] = {0u, 0u, 0u, 0u};
                    uint32_t nPairCom[6] = {0u, 0u, 0u, 0u, 0u, 0u};
                    uint32_t nRemA[4] = {0u, 0u, 0u, 0u};
                    uint32_t nRemB[4] = {0u, 0u, 0u, 0u};
                    uint32_t nUniq1[4] = {0u, 0u, 0u, 0u};
                    if (allSparse) {
                        const uint32_t* sb0 = scr.selBlks16[off + 0u];
                        const uint32_t* sb1 = scr.selBlks16[off + 1u];
                        const uint32_t* sb2 = scr.selBlks16[off + 2u];
                        const uint32_t* sb3 = scr.selBlks16[off + 3u];
                        const uint32_t* sbs[4] = {sb0, sb1, sb2, sb3};
                        uint32_t idx[4] = {0u, 0u, 0u, 0u};
                        while (idx[0] < kSparseTopBlocks || idx[1] < kSparseTopBlocks || idx[2] < kSparseTopBlocks ||
                               idx[3] < kSparseTopBlocks) {
                            uint32_t mn = UINT32_MAX;
                            for (uint32_t r = 0u; r < 4u; ++r) {
                                if (idx[r] < kSparseTopBlocks && sbs[r][idx[r]] < mn)
                                    mn = sbs[r][idx[r]];
                            }
                            bool inAll = true;
                            for (uint32_t r = 0u; r < 4u; ++r) {
                                if (idx[r] >= kSparseTopBlocks || sbs[r][idx[r]] != mn) {
                                    inAll = false;
                                    break;
                                }
                            }
                            if (inAll) {
                                common4[nCommon4++] = mn;
                                for (uint32_t r = 0u; r < 4u; ++r)
                                    ++idx[r];
                            } else {
                                for (uint32_t r = 0u; r < 4u; ++r) {
                                    if (idx[r] < kSparseTopBlocks && sbs[r][idx[r]] == mn) {
                                        extra4[r][nExtra4[r]++] = mn;
                                        ++idx[r];
                                    }
                                }
                            }
                        }
                        // Intersect all 6 pairs: (0,1), (2,3), (0,2), (1,3), (0,3), (1,2)
                        intersectPairU32(extra4[0], nExtra4[0], extra4[1], nExtra4[1], pairCom[0], nPairCom[0], remA[0],
                                         nRemA[0], remA[1], nRemA[1]);
                        intersectPairU32(extra4[2], nExtra4[2], extra4[3], nExtra4[3], pairCom[1], nPairCom[1], remA[2],
                                         nRemA[2], remA[3], nRemA[3]);
                        intersectPairU32(remA[0], nRemA[0], remA[2], nRemA[2], pairCom[2], nPairCom[2], remB[0],
                                         nRemB[0], remB[2], nRemB[2]);
                        intersectPairU32(remA[1], nRemA[1], remA[3], nRemA[3], pairCom[3], nPairCom[3], remB[1],
                                         nRemB[1], remB[3], nRemB[3]);
                        intersectPairU32(remB[0], nRemB[0], remB[3], nRemB[3], pairCom[4], nPairCom[4], uniq1[0],
                                         nUniq1[0], uniq1[3], nUniq1[3]);
                        intersectPairU32(remB[1], nRemB[1], remB[2], nRemB[2], pairCom[5], nPairCom[5], uniq1[1],
                                         nUniq1[1], uniq1[2], nUniq1[2]);
                    }

                    alignas(64) float gatedBatch[4][16][kQsaHeadDim];
                    float rowPeaks[4] = {1.e-6f, 1.e-6f, 1.e-6f, 1.e-6f};

                    for (uint32_t kvHead = 0u; kvHead < kQsaKvHeads; ++kvHead) {
                        const uint32_t firstHead = kvHead * 8u;
                        for (uint32_t r = 0u; r < nBatch; ++r) {
                            const uint32_t m = mb + r;
                            const float* co = chunkCos + static_cast<size_t>(m) * kRopePairs;
                            const float* sn = chunkSin + static_cast<size_t>(m) * kRopePairs;
                            for (uint32_t hq = 0u; hq < 8u; ++hq) {
                                const uint16_t* qSrc = apBase +
                                                       (static_cast<size_t>(2u * (firstHead + hq)) * kChunkMax + m) *
                                                           kQsaHeadDim;
                                normRotateScaleAndHadQ256F16(qSrc, qnorm256, co, sn, qHadH[r][hq]);
                                mMax[r][hq] = -3.40282346e38f;
                                lSum[r][hq] = 0.0f;
                            }
                        }

                        if (allDense) {
                            const uint32_t sharedLimit = origin + mb;
                            for (uint32_t kb = 0u; kb < sharedLimit; kb += kTileKeys) {
                                const uint32_t nKeys = std::min(kTileKeys, sharedLimit - kb);
                                decodeRangeToTile(kvHead, kb, nKeys);
                                if (nBatch == 4u) {
                                    attendTileForPair(0u, 1u, nKeys);
                                    attendTileForPair(2u, 3u, nKeys);
                                } else {
                                    for (uint32_t r = 0u; r < nBatch; ++r)
                                        attendTileForRow(r, nKeys);
                                }
                            }
                            decodeRangeToTile(kvHead, sharedLimit, nBatch);
                            for (uint32_t r = 0u; r < nBatch; ++r)
                                attendTileForRow(r, r + 1u);
                        } else if (allSparse) {
                            constexpr uint32_t kBlkPerTile = kTileKeys / kKBlkTokens; // 8 blocks = 32 keys
                            // 1) Shared common4 blocks: decoded ONCE, attended via 2-token PV microkernel!
                            for (uint32_t bi = 0u; bi < nCommon4; bi += kBlkPerTile) {
                                const uint32_t nb = std::min(kBlkPerTile, nCommon4 - bi);
                                decodeBlocksToTile(kvHead, common4 + bi, nb);
                                const uint32_t nKeys = nb * kKBlkTokens;
                                attendTileForPair(0u, 1u, nKeys);
                                attendTileForPair(2u, 3u, nKeys);
                            }
                            // 2) All 6 2-token pair-shared blocks: decoded ONCE, 2-token PV microkernel!
                            static constexpr uint32_t kPairA[6] = {0u, 2u, 0u, 1u, 0u, 1u};
                            static constexpr uint32_t kPairB[6] = {1u, 3u, 2u, 3u, 3u, 2u};
                            for (uint32_t pi = 0u; pi < 6u; ++pi) {
                                const uint32_t nPC = nPairCom[pi];
                                const uint32_t rA = kPairA[pi], rB = kPairB[pi];
                                for (uint32_t bi = 0u; bi < nPC; bi += kBlkPerTile) {
                                    const uint32_t nb = std::min(kBlkPerTile, nPC - bi);
                                    decodeBlocksToTile(kvHead, pairCom[pi] + bi, nb);
                                    attendTileForPair(rA, rB, nb * kKBlkTokens);
                                }
                            }
                            // 3) Per-token unique blocks + 0..3 residual causal keys
                            for (uint32_t r = 0u; r < 4u; ++r) {
                                const uint32_t pos = origin + mb + r;
                                for (uint32_t bi = 0u; bi < nUniq1[r]; bi += kBlkPerTile) {
                                    const uint32_t nb = std::min(kBlkPerTile, nUniq1[r] - bi);
                                    decodeBlocksToTile(kvHead, uniq1[r] + bi, nb);
                                    attendTileForRow(r, nb * kKBlkTokens);
                                }
                                const uint32_t tailStart = comp16[off + r] * kKBlkTokens;
                                if (tailStart <= pos) {
                                    const uint32_t nTail = pos - tailStart + 1u;
                                    decodeRangeToTile(kvHead, tailStart, nTail);
                                    attendTileForRow(r, nTail);
                                }
                            }
                        } else {
                            // Mixed dense/sparse boundary (only 1 batch around pos == 2099)
                            constexpr uint32_t kBlkPerTile = kTileKeys / kKBlkTokens;
                            for (uint32_t r = 0u; r < nBatch; ++r) {
                                const uint32_t pos = origin + mb + r;
                                if (!isSp16[off + r]) {
                                    const uint32_t nAll = pos + 1u;
                                    for (uint32_t kb = 0u; kb < nAll; kb += kTileKeys) {
                                        const uint32_t nKeys = std::min(kTileKeys, nAll - kb);
                                        decodeRangeToTile(kvHead, kb, nKeys);
                                        attendTileForRow(r, nKeys);
                                    }
                                } else {
                                    const uint32_t* sbr = scr.selBlks16[off + r];
                                    for (uint32_t bi = 0u; bi < kSparseTopBlocks; bi += kBlkPerTile) {
                                        const uint32_t nb = std::min(kBlkPerTile, kSparseTopBlocks - bi);
                                        decodeBlocksToTile(kvHead, sbr + bi, nb);
                                        attendTileForRow(r, nb * kKBlkTokens);
                                    }
                                    const uint32_t tailStart = comp16[off + r] * kKBlkTokens;
                                    if (tailStart <= pos) {
                                        const uint32_t nTail = pos - tailStart + 1u;
                                        decodeRangeToTile(kvHead, tailStart, nTail);
                                        attendTileForRow(r, nTail);
                                    }
                                }
                            }
                        }

                        for (uint32_t r = 0u; r < nBatch; ++r) {
                            const uint32_t m = mb + r;
                            finalizeRowKvHead(r, m, kvHead, rowPeaks[r]);
                            if (outActNz != nullptr && outSc4 != nullptr) {
                                std::memcpy(gatedBatch[r][firstHead], gated16[firstHead],
                                            8u * kQsaHeadDim * sizeof(float));
                            }
                        }
                    }

                    if (outActNz != nullptr && outSc4 != nullptr) {
                        for (uint32_t r = 0u; r < nBatch; ++r) {
                            quantizeRowToActNz(gatedBatch[r][0], rowPeaks[r], mb + r, outActNz, outSc4);
                        }
                    }
                    off += nBatch;
                }
                localAttnNs += static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - ta0)
                        .count());
            }

            if (localScoreNs)
                totalScoreNs.fetch_add(localScoreNs, std::memory_order_relaxed);
            if (localAttnNs)
                totalAttnNs.fetch_add(localAttnNs, std::memory_order_relaxed);
            if (localQueries)
                totalScoredQueries.fetch_add(localQueries, std::memory_order_relaxed);
            if (localBlocks)
                totalScoredBlocks.fetch_add(localBlocks, std::memory_order_relaxed);
        };

        runParallel(pfor, effHi - effLo, [&](uint32_t dLo, uint32_t dHi) { workRows(effLo + dLo, effLo + dHi); });

        const double totalWallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                             tAttnWall0)
                                       .count();
        const uint64_t scNs = totalScoreNs.load(std::memory_order_relaxed);
        const uint64_t atNs = totalAttnNs.load(std::memory_order_relaxed);
        const uint64_t sumNs = scNs + atNs;
        if (sumNs > 0ULL) {
            perfStats_.scoreMs += totalWallMs * (static_cast<double>(scNs) / static_cast<double>(sumNs));
            perfStats_.attnMs += totalWallMs * (static_cast<double>(atNs) / static_cast<double>(sumNs));
        } else {
            perfStats_.attnMs += totalWallMs;
        }
        perfStats_.scoredQueries += totalScoredQueries.load(std::memory_order_relaxed);
        perfStats_.scoredBlocks += totalScoredBlocks.load(std::memory_order_relaxed);

        if (outActNz != nullptr && outSc4 != nullptr && effHi == valid) {
            const uint32_t padded = (valid + 127u) & ~127u;
            for (uint32_t m = valid; m < padded; ++m) {
                outSc4[m] = 0.0f;
                zeroActNzRow(m, outActNz);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3b. NPU-Accelerated KV4 QSA Primitives (0 B extra RAM):
    //     - decodeSpatialRangeFp16: round-trip / in-group KV4 -> spatial FP16
    //     - decodeSpatialBlocksFp16: gathered past KV4 blocks -> spatial FP16
    //     - scoreSparseBlocksChunk: L2-tiled 4-query SDOT + exact Top-508 only
    //     - captureL23ScoresFromQidxH: fast last-8-row L23 scores for <= 18K path
    // ------------------------------------------------------------------------
    void decodeSpatialRangeFp16(uint32_t qsaIdx, uint32_t tokOrigin, uint32_t count, uint16_t* kDst, uint16_t* vDst,
                                const ParallelForFn& pfor = {},
                                const std::function<void(uint32_t, uint32_t)>& postSlice = {}) const
    {
        pd70::require(qsaIdx < kQsaLayers && kDst != nullptr && vDst != nullptr);
        pd70::require(tokOrigin <= validTokens_[qsaIdx] && count <= validTokens_[qsaIdx] - tokOrigin);
        if (count == 0u)
            return;
        if (pagedMode_)
            ensureActiveLayerLoaded(qsaIdx);
        const TokKv4Head256* kStore = pagedMode_ ? activeK() : kPlane_[qsaIdx].data();
        const TokKv4Head256* vStore = pagedMode_ ? activeV() : vPlane_[qsaIdx].data();
        runParallel(pfor, count, [&](uint32_t iLo, uint32_t iHi) {
            for (uint32_t i = iLo; i < iHi; ++i) {
                const size_t srcIdx = static_cast<size_t>(tokOrigin + i) * kQsaKvHeads;
                uint16_t* kRow = kDst + static_cast<size_t>(i) * 512u;
                uint16_t* vRow = vDst + static_cast<size_t>(i) * 512u;
                decodeHead256SpatialF16(kStore[srcIdx + 0u], kRow + 0u);
                decodeHead256SpatialF16(kStore[srcIdx + 1u], kRow + 256u);
                decodeHead256SpatialF16(vStore[srcIdx + 0u], vRow + 0u);
                decodeHead256SpatialF16(vStore[srcIdx + 1u], vRow + 256u);
            }
            if (postSlice)
                postSlice(iLo, iHi);
        });
    }

    void decodeSpatialBlocksFp16(uint32_t qsaIdx, const uint32_t* blockIds, uint32_t nBlocks, uint16_t* kDst,
                                 uint16_t* vDst, const ParallelForFn& pfor = {},
                                 const std::function<void(uint32_t, uint32_t)>& postSlice = {}) const
    {
        pd70::require(qsaIdx < kQsaLayers && kDst != nullptr && vDst != nullptr);
        if (nBlocks == 0u)
            return;
        pd70::require(blockIds != nullptr);
        if (pagedMode_)
            ensureActiveLayerLoaded(qsaIdx);
        const TokKv4Head256* kStore = pagedMode_ ? activeK() : kPlane_[qsaIdx].data();
        const TokKv4Head256* vStore = pagedMode_ ? activeV() : vPlane_[qsaIdx].data();
        const uint32_t vToks = validTokens_[qsaIdx];
        runParallel(pfor, nBlocks, [&](uint32_t bLo, uint32_t bHi) {
            for (uint32_t bi = bLo; bi < bHi; ++bi) {
                const uint32_t tokBase = blockIds[bi] * kKBlkTokens;
                pd70::require(tokBase + kKBlkTokens <= vToks);
                for (uint32_t t = 0u; t < kKBlkTokens; ++t) {
                    const size_t srcIdx = static_cast<size_t>(tokBase + t) * kQsaKvHeads;
                    const size_t dstRow = static_cast<size_t>(bi) * kKBlkTokens + t;
                    uint16_t* kRow = kDst + dstRow * 512u;
                    uint16_t* vRow = vDst + dstRow * 512u;
                    decodeHead256SpatialF16(kStore[srcIdx + 0u], kRow + 0u);
                    decodeHead256SpatialF16(kStore[srcIdx + 1u], kRow + 256u);
                    decodeHead256SpatialF16(vStore[srcIdx + 0u], vRow + 0u);
                    decodeHead256SpatialF16(vStore[srcIdx + 1u], vRow + 256u);
                }
            }
            if (postSlice)
                postSlice(bLo, bHi);
        });
    }

    void captureL23ScoresFromQidxH(uint32_t origin, uint32_t valid, const uint16_t* qidxHBase)
    {
        pd70::require(valid > 0u && valid <= kChunkMax && qidxHBase != nullptr);
        const uint32_t maxBlk = (origin + valid) / kKBlkTokens;
        pd70::require(validBlocks_[kL23QsaIdx] >= maxBlk);
        const KBlkI8* blkStore = kblk_[kL23QsaIdx].data();
        const uint32_t l23Win = std::min<uint32_t>(kL23RecentMax, valid);
        const uint32_t l23RowBase = valid - l23Win;
        l23RecentCount_ = l23Win;
        alignas(64) float qTmp[kKBlkDim];
        alignas(64) int8_t q8[4][kKBlkDim];
        alignas(64) float qSc[4];
        for (uint32_t r = 0u; r < l23Win; ++r) {
            const uint32_t m = l23RowBase + r;
            const uint32_t pos = origin + m;
            const uint32_t comp = (pos + 1u) / kKBlkTokens;
            l23RecentQueryPos_[r] = pos;
            l23RecentScores_[r].assign(comp, 0.0f);
            if (comp == 0u)
                continue;
            for (uint32_t h = 0u; h < 4u; ++h) {
                const uint16_t* qh = qidxHBase + (static_cast<size_t>(h) * kChunkMax + m) * kKBlkDim;
                for (uint32_t d = 0u; d < kKBlkDim; ++d)
                    qTmp[d] = f16ToF32(qh[d]);
                quantizeQueryI8(qTmp, q8[h], qSc[h]);
            }
            scoreQsaIndexer4HQ8(q8, qSc, blkStore, comp, l23RecentScores_[r].data());
            if (m == valid - 1u)
                lastBlkScores_[kL23QsaIdx] = l23RecentScores_[r];
        }
    }

    void scoreSparseBlocksChunk(uint32_t qsaIdx, uint32_t origin, uint32_t valid, const uint16_t* qidxHBase,
                                uint16_t* outSelBlks508, const ParallelForFn& pfor = {})
    {
        static_assert(kMaxPrompt256K / kKBlkTokens <= 65535u);
        pd70::require(qsaIdx < kQsaLayers && valid > 0u && valid <= kChunkMax);
        pd70::require(origin >= 2099u && qidxHBase != nullptr && outSelBlks508 != nullptr);
        pd70::require(validBlocks_[qsaIdx] >= (origin + valid) / kKBlkTokens);
        const KBlkI8* blkStore = kblk_[qsaIdx].data();

        const uint32_t l23Win = (qsaIdx == kL23QsaIdx) ? std::min<uint32_t>(kL23RecentMax, valid) : 0u;
        const uint32_t l23RowBase = (l23Win > 0u) ? (valid - l23Win) : valid;
        if (l23Win > 0u) {
            l23RecentCount_ = l23Win;
            for (uint32_t r = 0u; r < l23Win; ++r) {
                const uint32_t pos = origin + l23RowBase + r;
                l23RecentQueryPos_[r] = pos;
                l23RecentScores_[r].resize((pos + 1u) / kKBlkTokens);
            }
        }
        lastBlkScores_[qsaIdx].resize((origin + valid) / kKBlkTokens);

        const auto tScoreWall0 = std::chrono::steady_clock::now();
        std::atomic<uint64_t> totalScoredQueries{0ULL};
        std::atomic<uint64_t> totalScoredBlocks{0ULL};

        struct ThreadScoreScratch {
            alignas(64) float idxTileSc[4][kIdxTileBlks];
            alignas(64) int8_t q8[16][4][kKBlkDim];
            alignas(64) float qSc[16][4];
            std::vector<std::pair<float, uint32_t>> cand[16];
            std::vector<std::pair<float, uint32_t>> tieBuf;
            ThreadScoreScratch()
            {
                for (uint32_t i = 0u; i < 16u; ++i)
                    cand[i].reserve(2560u);
                tieBuf.reserve(2048u);
            }
        };

        auto cmpDesc = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };

        auto scoreRows = [&](uint32_t mLo, uint32_t mHi) {
            thread_local ThreadScoreScratch scr;
            constexpr uint32_t kSelect = kSparseTopBlocks - kSparseRecentBlocks;
            uint64_t localQueries = 0ULL;
            uint64_t localBlocks = 0ULL;
            alignas(64) float qTmp[kKBlkDim];

            for (uint32_t sb = mLo; sb < mHi; sb += 16u) {
                const uint32_t nSub = std::min<uint32_t>(16u, mHi - sb);
                bool capLast16[16]{};
                bool capL23_16[16]{};
                uint32_t comp16[16]{};
                float minTopK[16]{};
                uint32_t maxComp = 0u;

                for (uint32_t r = 0u; r < nSub; ++r) {
                    const uint32_t m = sb + r;
                    const uint32_t pos = origin + m;
                    comp16[r] = (pos + 1u) / kKBlkTokens;
                    pd70::require(comp16[r] > kSparseDenseThresholdBlks);
                    if (comp16[r] > maxComp)
                        maxComp = comp16[r];
                    capLast16[r] = (m == valid - 1u);
                    capL23_16[r] = (l23Win > 0u) && (m >= l23RowBase);
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        const uint16_t* qh = qidxHBase + (static_cast<size_t>(h) * kChunkMax + m) * kKBlkDim;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
                        const float16_t* qhp = reinterpret_cast<const float16_t*>(qh);
                        for (uint32_t d = 0u; d < kKBlkDim; d += 8u) {
                            const float16x8_t vh = vld1q_f16(qhp + d);
                            vst1q_f32(qTmp + d + 0u, vcvt_f32_f16(vget_low_f16(vh)));
                            vst1q_f32(qTmp + d + 4u, vcvt_f32_f16(vget_high_f16(vh)));
                        }
#else
                        for (uint32_t d = 0u; d < kKBlkDim; ++d)
                            qTmp[d] = f16ToF32(qh[d]);
#endif
                        quantizeQueryI8(qTmp, scr.q8[r][h], scr.qSc[r][h]);
                    }
                    scr.cand[r].clear();
                    minTopK[r] = -1.0f;
                }

                auto processTileQuery = [&](uint32_t r, uint32_t b0, uint32_t tileLen, const float* ts) {
                    const uint32_t m = sb + r;
                    const uint32_t comp = comp16[r];
                    if (b0 < comp) {
                        const uint32_t vCap = std::min(tileLen, comp - b0);
                        if (capLast16[r])
                            std::memcpy(lastBlkScores_[qsaIdx].data() + b0, ts, vCap * sizeof(float));
                        if (capL23_16[r])
                            std::memcpy(l23RecentScores_[m - l23RowBase].data() + b0, ts, vCap * sizeof(float));
                    }
                    const uint32_t nFree = comp - kSparseRecentBlocks;
                    if (b0 >= nFree)
                        return;
                    const uint32_t vFree = std::min(tileLen, nFree - b0);
                    if (b0 == 0u) {
                        uint32_t tmpIdx[kSelect];
                        selectTopKFastHistogram(ts, vFree, kSelect, tmpIdx, scr.tieBuf);
                        auto& cVec = scr.cand[r];
                        cVec.resize(kSelect);
                        float mn = 3.40282346e38f;
                        for (uint32_t i = 0u; i < kSelect; ++i) {
                            const uint32_t idx = tmpIdx[i];
                            const float sc = ts[idx];
                            cVec[i] = {sc, idx};
                            if (sc < mn)
                                mn = sc;
                        }
                        minTopK[r] = mn;
                    } else {
                        const float thr = minTopK[r];
                        auto& cVec = scr.cand[r];
                        uint32_t j = 0u;
#if defined(__aarch64__)
                        const float32x4_t vThr = vdupq_n_f32(thr);
                        for (; j + 4u <= vFree; j += 4u) {
                            const uint32x4_t mask = vcgtq_f32(vld1q_f32(ts + j), vThr);
                            if (vmaxvq_u32(mask) == 0u)
                                continue;
                            for (uint32_t k = 0u; k < 4u; ++k) {
                                const float s = ts[j + k];
                                if (s > thr)
                                    cVec.emplace_back(s, b0 + j + k);
                            }
                        }
#endif
                        for (; j < vFree; ++j) {
                            const float s = ts[j];
                            if (s > thr)
                                cVec.emplace_back(s, b0 + j);
                        }
                        if (cVec.size() >= 2048u) {
                            std::nth_element(cVec.begin(), cVec.begin() + kSelect, cVec.end(), cmpDesc);
                            cVec.resize(kSelect);
                            float mn = 3.40282346e38f;
                            for (uint32_t i = 0u; i < kSelect; ++i) {
                                if (cVec[i].first < mn)
                                    mn = cVec[i].first;
                            }
                            minTopK[r] = mn;
                        }
                    }
                };

                for (uint32_t b0 = 0u; b0 < maxComp; b0 += kIdxTileBlks) {
                    const uint32_t tileLen = std::min<uint32_t>(kIdxTileBlks, maxComp - b0);
                    uint32_t g = 0u;
                    for (; g + 4u <= nSub; g += 4u) {
                        scoreQsaIndexer4HBatch4Q8(scr.q8 + g, scr.qSc + g, blkStore + b0, tileLen, scr.idxTileSc[0],
                                                  scr.idxTileSc[1], scr.idxTileSc[2], scr.idxTileSc[3]);
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            processTileQuery(g + k, b0, tileLen, scr.idxTileSc[k]);
                        }
                    }
                    for (; g < nSub; ++g) {
                        scoreQsaIndexer4HQ8(scr.q8[g], scr.qSc[g], blkStore + b0, tileLen, scr.idxTileSc[0]);
                        processTileQuery(g, b0, tileLen, scr.idxTileSc[0]);
                    }
                }

                for (uint32_t r = 0u; r < nSub; ++r) {
                    auto& cVec = scr.cand[r];
                    if (cVec.size() > kSelect) {
                        std::nth_element(cVec.begin(), cVec.begin() + kSelect, cVec.end(), cmpDesc);
                    }
                    uint16_t* outSel = outSelBlks508 + static_cast<size_t>(sb + r) * kSparseTopBlocks;
                    for (uint32_t i = 0u; i < kSelect; ++i) {
                        outSel[i] = static_cast<uint16_t>(cVec[i].second);
                    }
                    std::sort(outSel, outSel + kSelect);
                    const uint32_t nFree = comp16[r] - kSparseRecentBlocks;
                    for (uint32_t i = 0u; i < kSparseRecentBlocks; ++i) {
                        outSel[kSelect + i] = static_cast<uint16_t>(nFree + i);
                    }
                }
                localQueries += nSub;
                localBlocks += static_cast<uint64_t>(nSub) * maxComp;
            }

            if (localQueries)
                totalScoredQueries.fetch_add(localQueries, std::memory_order_relaxed);
            if (localBlocks)
                totalScoredBlocks.fetch_add(localBlocks, std::memory_order_relaxed);
        };

        runParallel(pfor, valid, scoreRows);
        perfStats_.scoreMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tScoreWall0)
                                  .count();
        perfStats_.scoredQueries += totalScoredQueries.load(std::memory_order_relaxed);
        perfStats_.scoredBlocks += totalScoredBlocks.load(std::memory_order_relaxed);
    }

    // Pack kblk_[qsaIdx][0..nBlocks-1] into dav-l300 FRACTAL_ZN int8 [ceil(n/256), k1=4, n1=16, n0=16, k0=32]
    // and normalized FP16 block scales (blk.scale * 16.0f) for NPU subMode=6 (mad_s8s8 @ 10.41 TOPS).
    void packKBlkZnForNpu(uint32_t qsaIdx, uint32_t nBlocks, int8_t* dstZn, uint16_t* dstScF16,
                          const ParallelForFn& pfor = {}) const
    {
        pd70::require(qsaIdx < kQsaLayers && nBlocks > 0u && nBlocks <= validBlocks_[qsaIdx]);
        pd70::require(dstZn != nullptr && dstScF16 != nullptr);
        const KBlkI8* blkStore = kblk_[qsaIdx].data();
        const uint32_t nTiles = (nBlocks + 255u) / 256u;
        runParallel(pfor, nTiles, [&](uint32_t tLo, uint32_t tHi) {
            for (uint32_t bt = tLo; bt < tHi; ++bt) {
                const uint32_t bBase = bt * 256u;
                const uint32_t bEnd = std::min(nBlocks, bBase + 256u);
                int8_t* tileZn = dstZn + static_cast<size_t>(bt) * 32768ULL;
                uint16_t* tileSc = dstScF16 + static_cast<size_t>(bt) * 256ULL;
                if (bEnd < bBase + 256u) {
                    std::memset(tileZn, 0, 32768u);
                    std::memset(tileSc, 0, 256u * sizeof(uint16_t));
                }
                for (uint32_t loc = 0u; loc < (bEnd - bBase); ++loc) {
                    const KBlkI8& blk = blkStore[bBase + loc];
                    tileSc[loc] = f32ToF16(blk.scale * 16.0f);
                    const uint32_t n1 = loc >> 4u;
                    const uint32_t n0 = loc & 15u;
                    for (uint32_t k1 = 0u; k1 < 4u; ++k1) {
                        std::memcpy(tileZn + ((k1 * 16u + n1) * 512u + n0 * 32u), blk.q + k1 * 32u, 32u);
                    }
                }
            }
        });
    }

    // Rescore NPU subMode=6 survivors with the original INT8 dot and FP32 tie order.
    // Rows keep their 508-entry stride; compact rows use only the first topBlocks
    // entries, including all recent blocks. Decode/L23 always get full scores.
    void selectTop508FromSurvMask(uint32_t qsaIdx, uint32_t origin, uint32_t valid, const int8_t (*q8All)[4][kKBlkDim],
                                  const float (*qScAll)[4], const uint32_t* survMaskBase, uint32_t maskStrideWords,
                                  uint16_t* outSelBlks508, const ParallelForFn& pfor = {},
                                  uint32_t topBlocks = kSparseTopBlocks)
    {
        static_assert(kMaxPrompt256K / kKBlkTokens <= 65535u);
        pd70::require(qsaIdx < kQsaLayers && valid > 0u && valid <= kChunkMax);
        pd70::require(topBlocks > kSparseRecentBlocks && topBlocks <= kSparseTopBlocks &&
                      (topBlocks == kSparseTopBlocks || origin >= 32768u));
        pd70::require(origin >= 2099u && q8All != nullptr && qScAll != nullptr && survMaskBase != nullptr &&
                      outSelBlks508 != nullptr);
        pd70::require(validBlocks_[qsaIdx] >= (origin + valid) / kKBlkTokens);
        const KBlkI8* blkStore = kblk_[qsaIdx].data();
        const auto tScoreWall0 = std::chrono::steady_clock::now();

        const uint32_t l23Win = (qsaIdx == kL23QsaIdx) ? std::min<uint32_t>(kL23RecentMax, valid) : 0u;
        const uint32_t l23RowBase = (l23Win > 0u) ? (valid - l23Win) : valid;
        if (l23Win > 0u) {
            l23RecentCount_ = l23Win;
            for (uint32_t r = 0u; r < l23Win; ++r) {
                const uint32_t m = l23RowBase + r;
                const uint32_t pos = origin + m;
                l23RecentQueryPos_[r] = pos;
                l23RecentScores_[r].resize((pos + 1u) / kKBlkTokens);
            }
            runParallel(pfor, l23Win, [&](uint32_t rLo, uint32_t rHi) {
                for (uint32_t r = rLo; r < rHi; ++r) {
                    const uint32_t m = l23RowBase + r;
                    const uint32_t comp = static_cast<uint32_t>(l23RecentScores_[r].size());
                    scoreQsaIndexer4HQ8(q8All[m], qScAll[m], blkStore, comp, l23RecentScores_[r].data());
                }
            });
            lastBlkScores_[qsaIdx] = l23RecentScores_[l23Win - 1u];
        } else {
            const uint32_t mLast = valid - 1u;
            const uint32_t compLast = (origin + mLast + 1u) / kKBlkTokens;
            lastBlkScores_[qsaIdx].resize(compLast);
            const uint32_t nSeg = (compLast + 2047u) / 2048u;
            runParallel(pfor, nSeg, [&](uint32_t sLo, uint32_t sHi) {
                for (uint32_t s = sLo; s < sHi; ++s) {
                    const uint32_t b0 = s * 2048u;
                    const uint32_t nb = std::min<uint32_t>(2048u, compLast - b0);
                    scoreQsaIndexer4HQ8(q8All[mLast], qScAll[mLast], blkStore + b0, nb,
                                        lastBlkScores_[qsaIdx].data() + b0);
                }
            });
        }

        std::atomic<uint64_t> totalSurvBlocks{0ULL};
        const uint32_t kSelect = topBlocks - kSparseRecentBlocks;
        auto cmpDesc = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };

        // Panel-major cache-friendly scan: each worker processes whole 64-query panels sequentially
        // across panelMask[w*64 + 0..63] so every 256 B mask cache line is read ONCE instead of 64x!
        const uint32_t nPanels = (valid + 63u) / 64u;
        runParallel(pfor, nPanels, [&](uint32_t pLo, uint32_t pHi) {
            thread_local std::vector<std::pair<float, uint32_t>> cand[64];
            uint64_t localSurv = 0ULL;

            for (uint32_t p = pLo; p < pHi; ++p) {
                const uint32_t mBase = p * 64u;
                const uint32_t rows = std::min<uint32_t>(64u, valid - mBase);
                uint32_t nFreeArr[64]{};
                uint32_t maxWords = 0u;
                for (uint32_t r = 0u; r < rows; ++r) {
                    const uint32_t comp = (origin + mBase + r + 1u) / kKBlkTokens;
                    pd70::require(comp > kSparseDenseThresholdBlks);
                    nFreeArr[r] = comp - kSparseRecentBlocks;
                    const uint32_t nw = (nFreeArr[r] + 31u) / 32u;
                    if (nw > maxWords)
                        maxWords = nw;
                    cand[r].clear();
                    if (cand[r].capacity() < 1024u)
                        cand[r].reserve(2048u);
                }

                const uint32_t* panelMask = survMaskBase + static_cast<size_t>(p) * maskStrideWords * 64ULL;
                uint8_t qRows[32][64];
                float qScores[64];
                for (uint32_t w = 0u; w < maxWords; ++w) {
                    const uint32_t* wordRow = panelMask + static_cast<size_t>(w) * 64ULL;
                    const uint32_t bBase = w << 5u;
                    // Transpose just the set bits. Scanning all 64 rows for *each*
                    // distinct block is expensive when most blocks have few hits.
                    // Append in row order to preserve SDOT pairing and tie order.
                    uint8_t counts[32]{};
                    uint32_t any = 0u;
                    for (uint32_t r = 0u; r < rows; ++r) {
                        uint32_t bits = wordRow[r];
                        if (!bits || bBase >= nFreeArr[r])
                            continue;
                        if (nFreeArr[r] - bBase < 32u)
                            bits &= (1u << (nFreeArr[r] - bBase)) - 1u;
                        any |= bits;
                        while (bits) {
                            const uint32_t lane = static_cast<uint32_t>(__builtin_ctz(bits));
                            qRows[lane][counts[lane]++] = static_cast<uint8_t>(r);
                            bits &= bits - 1u;
                        }
                    }
                    // Block-outer batched SDOT: load blkStore[b] ONCE for all surviving queries in this panel!
                    while (any != 0u) {
                        const uint32_t tz = static_cast<uint32_t>(__builtin_ctz(any));
                        any &= (any - 1u);
                        const uint32_t b = bBase + tz;
                        if (any != 0u) {
                            const uint32_t tzNext = static_cast<uint32_t>(__builtin_ctz(any));
                            __builtin_prefetch(blkStore + bBase + tzNext, 0, 0);
                        }
                        const uint32_t nq = counts[tz];
                        scoreQsaIndexer4HOneBlockBatchQ8(q8All, qScAll, mBase, qRows[tz], nq, blkStore[b], qScores);
                        for (uint32_t u = 0u; u < nq; ++u) {
                            cand[qRows[tz][u]].emplace_back(qScores[u], b);
                        }
                    }
                }

                for (uint32_t r = 0u; r < rows; ++r) {
                    const uint32_t m = mBase + r;
                    const uint32_t nFree = nFreeArr[r];
                    auto& cVec = cand[r];
                    localSurv += cVec.size();
                    uint16_t* outSel = outSelBlks508 + static_cast<size_t>(m) * kSparseTopBlocks;
                    if (cVec.size() >= kSelect) {
                        if (cVec.size() > kSelect) {
                            std::nth_element(cVec.begin(), cVec.begin() + kSelect, cVec.end(), cmpDesc);
                        }
                        for (uint32_t i = 0u; i < kSelect; ++i) {
                            outSel[i] = static_cast<uint16_t>(cVec[i].second);
                        }
                    } else {
                        uint32_t cur = 0u;
                        for (const auto& pr : cVec)
                            outSel[cur++] = static_cast<uint16_t>(pr.second);
                        for (uint32_t b = 0u; b < nFree && cur < kSelect; ++b) {
                            const uint32_t w = b >> 5u;
                            const uint32_t bits = panelMask[static_cast<size_t>(w) * 64ULL + r];
                            if (((bits >> (b & 31u)) & 1u) == 0u) {
                                outSel[cur++] = static_cast<uint16_t>(b);
                            }
                        }
                    }
                    std::sort(outSel, outSel + kSelect);
                    for (uint32_t i = 0u; i < kSparseRecentBlocks; ++i) {
                        outSel[kSelect + i] = static_cast<uint16_t>(nFree + i);
                    }
                }
            }
            if (localSurv)
                totalSurvBlocks.fetch_add(localSurv, std::memory_order_relaxed);
        });

        perfStats_.scoreMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tScoreWall0)
                                  .count();
        perfStats_.scoredQueries += valid;
        perfStats_.scoredBlocks += totalSurvBlocks.load(std::memory_order_relaxed);
    }

    // ------------------------------------------------------------------------
    // 4. Materialize Decode Handoff into pd_state FP16 QSA KV + kblk + RoPE
    //    - totalLen <= 16384: exact decode [0..totalLen-1] -> FP16 parity proof
    //    - totalLen >  16384: causal 16,384-token condensed window (256 sink +
    //      top 3008 salience kblk_i8 blocks + 4,096 tail) with contiguous RoPE
    // ------------------------------------------------------------------------
    void materializeDecodeHandoff(uint32_t* pdState, uint32_t totalLen, uint32_t& outDecodeCtxLen, bool sparse = true,
                                  const ParallelForFn& pfor = {}) const
    {
        pd70::require(pdState != nullptr && totalLen <= maxTokens_);
        // Always restore full [0..18431] base RoPE table in pd_state for Decode!
        restoreBaseRope(pdState, pd70::maxCtx);
        if (totalLen == 0u) {
            outDecodeCtxLen = 0u;
            return;
        }
        uint16_t* pdHalf = reinterpret_cast<uint16_t*>(pdState);

        if (totalLen <= kDecodeWindowMax) {
            outDecodeCtxLen = totalLen;
            const uint32_t nBlocks = totalLen / kKBlkTokens;
            auto matSingleLayer = [&](uint32_t q, const TokKv4Head256* kSrc, const TokKv4Head256* vSrc, uint32_t pLo,
                                      uint32_t pHi) {
                for (uint32_t p = pLo; p < pHi; ++p) {
                    uint16_t* kDst = pdHalf + pd70::kv(q, false, p).n;
                    uint16_t* vDst = pdHalf + pd70::kv(q, true, p).n;
                    decodeHead256SpatialF16(kSrc[static_cast<size_t>(p) * 2u + 0u], kDst + 0u);
                    decodeHead256SpatialF16(kSrc[static_cast<size_t>(p) * 2u + 1u], kDst + 256u);
                    decodeHead256SpatialF16(vSrc[static_cast<size_t>(p) * 2u + 0u], vDst + 0u);
                    decodeHead256SpatialF16(vSrc[static_cast<size_t>(p) * 2u + 1u], vDst + 256u);
                }
            };
            auto matBlocks = [&](uint32_t q) {
                if (sparse && nBlocks > 0u && validBlocks_[q] >= nBlocks) {
                    float blkF32[kKBlkDim];
                    const KBlkI8* bSrc = kblk_[q].data();
                    for (uint32_t b = 0u; b < nBlocks; ++b) {
                        decodeKBlkI8(bSrc[b], blkF32);
                        uint16_t* bDst = pdHalf + pd70::blockKey(q, b, totalLen).n;
                        for (uint32_t d = 0u; d < kKBlkDim; ++d)
                            bDst[d] = f32ToF16(blkF32[d]);
                    }
                }
            };
            if (pagedMode_) {
                for (uint32_t q = 0u; q < kQsaLayers; ++q) {
                    if (validTokens_[q] < totalLen)
                        continue;
                    ensureActiveLayerLoaded(q);
                    const TokKv4Head256* kSrc = activeK();
                    const TokKv4Head256* vSrc = activeV();
                    runParallel(pfor, totalLen,
                                [&](uint32_t pLo, uint32_t pHi) { matSingleLayer(q, kSrc, vSrc, pLo, pHi); });
                    matBlocks(q);
                }
            } else {
                runParallel(pfor, kQsaLayers, [&](uint32_t qLo, uint32_t qHi) {
                    for (uint32_t q = qLo; q < qHi; ++q) {
                        if (validTokens_[q] < totalLen)
                            continue;
                        matSingleLayer(q, kPlane_[q].data(), vPlane_[q].data(), 0u, totalLen);
                        matBlocks(q);
                    }
                });
            }
            return;
        }

        // totalLen > 16384: build unified causal 16,384-token condensed decode window
        outDecodeCtxLen = kDecodeWindowMax;
        constexpr uint32_t kOutBlocks = kDecodeWindowMax / kKBlkTokens;                     // 4,096
        constexpr uint32_t kTailTokens = kDecodeTailBlocks * kKBlkTokens;                   // 4,096
        constexpr uint32_t kMidBlocks = kOutBlocks - kDecodeSinkBlocks - kDecodeTailBlocks; // 3,008
        const uint32_t tailStartTok = totalLen - kTailTokens;
        const uint32_t midEndBlk = tailStartTok / kKBlkTokens;
        pd70::require(midEndBlk >= kDecodeSinkBlocks + kMidBlocks);

        // Build per-block salience over [0, midEndBlk) from Layer 23 recent scores (or fallback to block scale)
        std::vector<float> blkSalience(midEndBlk, 0.0f);
        bool usedL23 = false;
        if (l23RecentCount_ > 0u) {
            uint32_t nValid = 0u;
            for (uint32_t r = 0u; r < l23RecentCount_; ++r) {
                if (l23RecentScores_[r].size() >= midEndBlk) {
                    for (uint32_t b = 0u; b < midEndBlk; ++b) {
                        blkSalience[b] += l23RecentScores_[r][b];
                    }
                    ++nValid;
                }
            }
            if (nValid > 0u) {
                const float invN = 1.0f / static_cast<float>(nValid);
                for (float& v : blkSalience)
                    v *= invN;
                usedL23 = true;
            }
        }
        if (!usedL23 && lastBlkScores_[kL23QsaIdx].size() >= midEndBlk) {
            std::memcpy(blkSalience.data(), lastBlkScores_[kL23QsaIdx].data(), midEndBlk * sizeof(float));
            usedL23 = true;
        }
        if (!usedL23 && validBlocks_[kL23QsaIdx] >= midEndBlk) {
            for (uint32_t b = 0u; b < midEndBlk; ++b) {
                blkSalience[b] = kblk_[kL23QsaIdx][b].scale;
            }
        }

        // Select top kMidBlocks from [kDecodeSinkBlocks, midEndBlk) and sort ascending
        const uint32_t nCand = midEndBlk - kDecodeSinkBlocks;
        std::vector<std::pair<float, uint32_t>> cand(nCand);
        for (uint32_t i = 0u; i < nCand; ++i) {
            const uint32_t b = kDecodeSinkBlocks + i;
            cand[i] = {blkSalience[b], b};
        }
        auto cmpDesc = [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };
        std::nth_element(cand.begin(), cand.begin() + kMidBlocks, cand.end(), cmpDesc);
        std::vector<uint32_t> selMid(kMidBlocks);
        for (uint32_t i = 0u; i < kMidBlocks; ++i)
            selMid[i] = cand[i].second;
        std::sort(selMid.begin(), selMid.end());

        // Map condensed token slot newPos [0..16383] -> origPos
        std::vector<uint32_t> origTokMap(kDecodeWindowMax);
        uint32_t cursor = 0u;
        for (uint32_t b = 0u; b < kDecodeSinkBlocks; ++b) {
            for (uint32_t j = 0u; j < kKBlkTokens; ++j)
                origTokMap[cursor++] = b * kKBlkTokens + j;
        }
        for (uint32_t b : selMid) {
            for (uint32_t j = 0u; j < kKBlkTokens; ++j)
                origTokMap[cursor++] = b * kKBlkTokens + j;
        }
        for (uint32_t t = 0u; t < kTailTokens; ++t) {
            origTokMap[cursor++] = tailStartTok + t;
        }
        pd70::require(cursor == kDecodeWindowMax);

        auto matCondensedPos = [&](uint32_t q, const TokKv4Head256* kSrc, const TokKv4Head256* vSrc, uint32_t pLo,
                                   uint32_t pHi) {
            float kF32[kQsaHeadDim];
            for (uint32_t newPos = pLo; newPos < pHi; ++newPos) {
                const uint32_t origPos = origTokMap[newPos];
                const int64_t delta = static_cast<int64_t>(newPos) - static_cast<int64_t>(origPos);
                uint16_t* kDst = pdHalf + pd70::kv(q, false, newPos).n;
                uint16_t* vDst = pdHalf + pd70::kv(q, true, newPos).n;
                for (uint32_t h = 0u; h < kQsaKvHeads; ++h) {
                    const size_t idx = static_cast<size_t>(origPos) * kQsaKvHeads + h;
                    if (delta == 0) {
                        decodeHead256SpatialF16(kSrc[idx], kDst + h * kQsaHeadDim);
                    } else {
                        decodeHead256SpatialF32(kSrc[idx], kF32);
                        rotateRopeDelta64(kF32, delta);
                        for (uint32_t c = 0u; c < kQsaHeadDim; ++c) {
                            kDst[h * kQsaHeadDim + c] = f32ToF16(kF32[c]);
                        }
                    }
                    decodeHead256SpatialF16(vSrc[idx], vDst + h * kQsaHeadDim);
                }
            }
        };
        auto matCondensedBlks = [&](uint32_t q) {
            if (sparse && validBlocks_[q] > 0u) {
                float blkF32[kKBlkDim];
                const KBlkI8* bSrc = kblk_[q].data();
                for (uint32_t sb = 0u; sb < kOutBlocks; ++sb) {
                    const uint32_t origPos0 = origTokMap[sb * kKBlkTokens];
                    const uint32_t origBlk = std::min(origPos0 / kKBlkTokens, validBlocks_[q] - 1u);
                    const int64_t delta = static_cast<int64_t>(sb * kKBlkTokens) -
                                          static_cast<int64_t>(origBlk * kKBlkTokens);
                    decodeKBlkI8(bSrc[origBlk], blkF32);
                    if (delta != 0)
                        rotateRopeDelta64(blkF32, delta);
                    uint16_t* bDst = pdHalf + pd70::blockKey(q, sb, kDecodeWindowMax).n;
                    for (uint32_t d = 0u; d < kKBlkDim; ++d)
                        bDst[d] = f32ToF16(blkF32[d]);
                }
            }
        };
        if (pagedMode_) {
            for (uint32_t q = 0u; q < kQsaLayers; ++q) {
                if (validTokens_[q] < totalLen)
                    continue;
                ensureActiveLayerLoaded(q);
                const TokKv4Head256* kSrc = activeK();
                const TokKv4Head256* vSrc = activeV();
                runParallel(pfor, kDecodeWindowMax,
                            [&](uint32_t pLo, uint32_t pHi) { matCondensedPos(q, kSrc, vSrc, pLo, pHi); });
                matCondensedBlks(q);
            }
        } else {
            runParallel(pfor, kQsaLayers, [&](uint32_t qLo, uint32_t qHi) {
                for (uint32_t q = qLo; q < qHi; ++q) {
                    if (validTokens_[q] < totalLen)
                        continue;
                    matCondensedPos(q, kPlane_[q].data(), vPlane_[q].data(), 0u, kDecodeWindowMax);
                    matCondensedBlks(q);
                }
            });
        }
    }

private:
    uint32_t maxTokens_ = 0u;
    uint32_t maxBlocks_ = 0u;
    bool lazyAlloc_ = false;
    bool pagedMode_ = false;
    size_t planeBytes_ = 0u;
    mutable uint32_t activeLayer_ = UINT32_MAX;
    mutable uint8_t* activeBuf_ = nullptr;
    int layerFds_[kQsaLayers];
    std::string layerPaths_[kQsaLayers];
    double ropeFreqs_[kRopePairs]{};
    GpuCallbacks gpuCb_{};

    TokKv4Head256* activeK() const noexcept { return reinterpret_cast<TokKv4Head256*>(activeBuf_); }
    TokKv4Head256* activeV() const noexcept { return reinterpret_cast<TokKv4Head256*>(activeBuf_ + planeBytes_); }

    static void preadExact(int fd, void* dst, size_t n, off_t off)
    {
        auto* p = static_cast<uint8_t*>(dst);
        size_t done = 0u;
        while (done < n) {
            const ssize_t got = ::pread(fd, p + done, n - done, off + static_cast<off_t>(done));
            if (got < 0 && errno == EINTR)
                continue;
            pd70::require(got > 0, pd70::Error::Visibility);
            done += static_cast<size_t>(got);
        }
    }

    static void pwriteExact(int fd, const void* src, size_t n, off_t off)
    {
        const auto* p = static_cast<const uint8_t*>(src);
        size_t done = 0u;
        while (done < n) {
            const ssize_t put = ::pwrite(fd, p + done, n - done, off + static_cast<off_t>(done));
            if (put < 0 && errno == EINTR)
                continue;
            pd70::require(put > 0, pd70::Error::Visibility);
            done += static_cast<size_t>(put);
        }
    }

    void ensureActiveLayerLoaded(uint32_t qsaIdx) const
    {
        pd70::require(pagedMode_ && activeBuf_ != nullptr && qsaIdx < kQsaLayers && layerFds_[qsaIdx] >= 0);
        if (activeLayer_ == qsaIdx)
            return;
        const uint32_t nTok = validTokens_[qsaIdx];
        if (nTok > 0u) {
            const size_t rawB = static_cast<size_t>(nTok) * kQsaKvHeads * sizeof(TokKv4Head256);
            const size_t alignedB = (rawB + 4095u) & ~size_t(4095u);
            pd70::require(alignedB <= planeBytes_);
            preadExact(layerFds_[qsaIdx], activeBuf_, alignedB, 0);
            preadExact(layerFds_[qsaIdx], activeBuf_ + planeBytes_, alignedB, static_cast<off_t>(planeBytes_));
        }
        activeLayer_ = qsaIdx;
    }

    void closePaged() noexcept
    {
        for (uint32_t q = 0u; q < kQsaLayers; ++q) {
            if (layerFds_[q] >= 0) {
                ::close(layerFds_[q]);
                layerFds_[q] = -1;
            }
            if (!layerPaths_[q].empty()) {
                ::unlink(layerPaths_[q].c_str());
                layerPaths_[q].clear();
            }
        }
        if (activeBuf_ != nullptr) {
            std::free(activeBuf_);
            activeBuf_ = nullptr;
        }
        pagedMode_ = false;
        planeBytes_ = 0u;
        activeLayer_ = UINT32_MAX;
    }

    std::vector<TokKv4Head256> kPlane_[kQsaLayers];
    std::vector<TokKv4Head256> vPlane_[kQsaLayers];
    std::vector<KBlkI8> kblk_[kQsaLayers];
    uint32_t validTokens_[kQsaLayers]{};
    uint32_t validBlocks_[kQsaLayers]{};
    std::vector<float> lastBlkScores_[kQsaLayers];

    uint32_t l23RecentCount_ = 0u;
    uint32_t l23RecentQueryPos_[kL23RecentMax]{};
    std::vector<float> l23RecentScores_[kL23RecentMax];
    PerfStats perfStats_{};

    static void intersectPairU32(const uint32_t* a, uint32_t nA, const uint32_t* b, uint32_t nB, uint32_t* outCom,
                                 uint32_t& nCom, uint32_t* outRemA, uint32_t& nRemA, uint32_t* outRemB,
                                 uint32_t& nRemB) noexcept
    {
        uint32_t ia = 0u, ib = 0u;
        nCom = 0u;
        nRemA = 0u;
        nRemB = 0u;
        while (ia < nA && ib < nB) {
            const uint32_t va = a[ia], vb = b[ib];
            if (va == vb) {
                outCom[nCom++] = va;
                ++ia;
                ++ib;
            } else if (va < vb) {
                outRemA[nRemA++] = va;
                ++ia;
            } else {
                outRemB[nRemB++] = vb;
                ++ib;
            }
        }
        while (ia < nA)
            outRemA[nRemA++] = a[ia++];
        while (ib < nB)
            outRemB[nRemB++] = b[ib++];
    }

    static void touchPages(void* ptr, size_t bytes) noexcept
    {
        volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
        for (size_t off = 0u; off < bytes; off += 4096u) {
            p[off] = 0u;
        }
        if (bytes > 0u)
            p[bytes - 1u] = 0u;
    }

    static void runParallel(const ParallelForFn& pfor, uint32_t count,
                            const std::function<void(uint32_t, uint32_t)>& body)
    {
        if (count == 0u)
            return;
        if (pfor)
            pfor(count, body);
        else
            body(0u, count);
    }

    void ensureLayerCapacity(uint32_t qsaIdx, uint32_t neededTokens)
    {
        const size_t needKv = static_cast<size_t>(neededTokens) * kQsaKvHeads;
        if (kPlane_[qsaIdx].size() < needKv) {
            const size_t cap = std::min<size_t>(static_cast<size_t>(maxTokens_) * kQsaKvHeads,
                                                std::max<size_t>(needKv, kPlane_[qsaIdx].size() * 2u));
            kPlane_[qsaIdx].resize(cap);
            vPlane_[qsaIdx].resize(cap);
        }
        const size_t needBlks = (neededTokens + kKBlkTokens - 1u) / kKBlkTokens;
        if (kblk_[qsaIdx].size() < needBlks) {
            const size_t cap = std::min<size_t>(maxBlocks_, std::max<size_t>(needBlks, kblk_[qsaIdx].size() * 2u));
            kblk_[qsaIdx].resize(cap);
        }
    }

    void rotateRopeDelta64(float* vec, int64_t delta) const noexcept
    {
        const double dPos = static_cast<double>(delta);
        for (uint32_t i = 0u; i < kRopePairs; ++i) {
            const double angle = dPos * ropeFreqs_[i];
            const float c = static_cast<float>(std::cos(angle));
            const float s = static_cast<float>(std::sin(angle));
            const float x = vec[i];
            const float y = vec[i + 32u];
            vec[i] = x * c - y * s;
            vec[i + 32u] = y * c + x * s;
        }
    }

    static float sigmoidClamp(float x) noexcept
    {
        if (x < -40.0f)
            x = -40.0f;
        if (x > 40.0f)
            x = 40.0f;
        return 1.0f / (1.0f + std::exp(-x));
    }

    static constexpr float kLn8 = 2.07944154f;

#if defined(__aarch64__)
    static float32x4_t fastExpNeg4(float32x4_t x) noexcept
    {
        const float32x4_t vZero = vdupq_n_f32(0.0f);
        const float32x4_t vMin = vdupq_n_f32(-87.33654475f);
        const float32x4_t vInvLn2 = vdupq_n_f32(1.4426950408889634f);
        const float32x4_t vNegL2H = vdupq_n_f32(-0.693145751953125f);
        const float32x4_t vNegL2L = vdupq_n_f32(-1.428606765330187e-06f);
        const uint32x4_t under = vcltq_f32(x, vMin);
        x = vminq_f32(vmaxq_f32(x, vMin), vZero);
        const float32x4_t kf = vrndnq_f32(vmulq_f32(x, vInvLn2));
        float32x4_t r = vfmaq_f32(x, kf, vNegL2H);
        r = vfmaq_f32(r, kf, vNegL2L);
        float32x4_t p = vdupq_n_f32(1.3888889e-3f);
        p = vfmaq_f32(vdupq_n_f32(8.3333336e-3f), p, r);
        p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0000000e+0f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0000000e+0f), p, r);
        const int32x4_t ki = vcvtnq_s32_f32(kf);
        const int32x4_t pow2 = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
        const float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(pow2));
        return vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(res), under));
    }

    static float32x4_t fastSigmoid4(float32x4_t x) noexcept
    {
        const float32x4_t vOne = vdupq_n_f32(1.0f);
        const float32x4_t vZero = vdupq_n_f32(0.0f);
        x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-40.0f)), vdupq_n_f32(40.0f));
        const float32x4_t e = fastExpNeg4(vnegq_f32(vabsq_f32(x)));
        return vdivq_f32(vbslq_f32(vcgeq_f32(x, vZero), vOne, e), vaddq_f32(vOne, e));
    }
#endif

    static void normRotateScaleAndHadQ256F16(const uint16_t* srcF16, const float* qnorm, const float* co,
                                             const float* sn, uint16_t* dst256H) noexcept
    {
        alignas(64) float tmp[kQsaHeadDim];
        float ss = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
        const float16_t* sp = reinterpret_cast<const float16_t*>(srcF16);
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        float32x4_t s2 = vdupq_n_f32(0.0f), s3 = vdupq_n_f32(0.0f);
        for (uint32_t c = 0u; c < kQsaHeadDim; c += 16u) {
            const float16x8_t h0 = vld1q_f16(sp + c);
            const float16x8_t h1 = vld1q_f16(sp + c + 8u);
            const float32x4_t f0 = vcvt_f32_f16(vget_low_f16(h0));
            const float32x4_t f1 = vcvt_f32_f16(vget_high_f16(h0));
            const float32x4_t f2 = vcvt_f32_f16(vget_low_f16(h1));
            const float32x4_t f3 = vcvt_f32_f16(vget_high_f16(h1));
            vst1q_f32(tmp + c + 0u, f0);
            vst1q_f32(tmp + c + 4u, f1);
            vst1q_f32(tmp + c + 8u, f2);
            vst1q_f32(tmp + c + 12u, f3);
            s0 = vfmaq_f32(s0, f0, f0);
            s1 = vfmaq_f32(s1, f1, f1);
            s2 = vfmaq_f32(s2, f2, f2);
            s3 = vfmaq_f32(s3, f3, f3);
        }
        ss = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
        const float inv = 0.0625f / std::sqrt(ss * (1.0f / 256.0f) + 1.e-6f);
        const float32x4_t vInv = vdupq_n_f32(inv);
        for (uint32_t c = 0u; c < kQsaHeadDim; c += 8u) {
            vst1q_f32(tmp + c + 0u, vmulq_f32(vmulq_f32(vld1q_f32(tmp + c + 0u), vld1q_f32(qnorm + c + 0u)), vInv));
            vst1q_f32(tmp + c + 4u, vmulq_f32(vmulq_f32(vld1q_f32(tmp + c + 4u), vld1q_f32(qnorm + c + 4u)), vInv));
        }
        for (uint32_t i = 0u; i < kRopePairs; i += 4u) {
            const float32x4_t x = vld1q_f32(tmp + i), y = vld1q_f32(tmp + i + 32u);
            const float32x4_t c = vld1q_f32(co + i), s = vld1q_f32(sn + i);
            vst1q_f32(tmp + i, vfmsq_f32(vmulq_f32(x, c), y, s));
            vst1q_f32(tmp + i + 32u, vfmaq_f32(vmulq_f32(y, c), x, s));
        }
#else
        for (uint32_t c = 0u; c < kQsaHeadDim; ++c) {
            const float x = f16ToF32(srcF16[c]);
            tmp[c] = x;
            ss += x * x;
        }
        const float inv = 0.0625f / std::sqrt(ss * (1.0f / 256.0f) + 1.e-6f);
        for (uint32_t c = 0u; c < kQsaHeadDim; ++c)
            tmp[c] *= qnorm[c] * inv;
        for (uint32_t i = 0u; i < kRopePairs; ++i) {
            const float x = tmp[i];
            const float y = tmp[i + 32u];
            tmp[i] = x * co[i] - y * sn[i];
            tmp[i + 32u] = y * co[i] + x * sn[i];
        }
#endif
        had16BlocksInPlace(tmp, kQsaHeadDim);
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
        for (uint32_t c = 0u; c < kQsaHeadDim; c += 8u) {
            const float16x8_t h = vcombine_f16(vcvt_f16_f32(vld1q_f32(tmp + c)), vcvt_f16_f32(vld1q_f32(tmp + c + 4u)));
            vst1q_u16(dst256H + c, vreinterpretq_u16_f16(h));
        }
#else
        for (uint32_t c = 0u; c < kQsaHeadDim; ++c)
            dst256H[c] = f32ToF16(tmp[c]);
#endif
    }

    static void computeTileQk8F16(const uint16_t qHadH[8][kQsaHeadDim], const uint16_t* kTileF16, uint32_t nKeys,
                                  float outScores[8][kTileKeys]) noexcept
    {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float16x8_t vZeroH = vdupq_n_f16(static_cast<float16_t>(0.0f));
        auto hsum8 = [](float16x8_t v) -> float {
            return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v))));
        };
        uint32_t j = 0u;
        for (; j + 6u <= nKeys; j += 6u) {
            const float16_t* k0 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 0u) * kQsaHeadDim);
            const float16_t* k1 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 1u) * kQsaHeadDim);
            const float16_t* k2 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 2u) * kQsaHeadDim);
            const float16_t* k3 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 3u) * kQsaHeadDim);
            const float16_t* k4 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 4u) * kQsaHeadDim);
            const float16_t* k5 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 5u) * kQsaHeadDim);
            for (uint32_t hg = 0u; hg < 8u; hg += 4u) {
                const float16_t* q0 = reinterpret_cast<const float16_t*>(qHadH[hg + 0u]);
                const float16_t* q1 = reinterpret_cast<const float16_t*>(qHadH[hg + 1u]);
                const float16_t* q2 = reinterpret_cast<const float16_t*>(qHadH[hg + 2u]);
                const float16_t* q3 = reinterpret_cast<const float16_t*>(qHadH[hg + 3u]);
                float16x8_t c00 = vZeroH, c01 = vZeroH, c02 = vZeroH, c03 = vZeroH, c04 = vZeroH, c05 = vZeroH;
                float16x8_t c10 = vZeroH, c11 = vZeroH, c12 = vZeroH, c13 = vZeroH, c14 = vZeroH, c15 = vZeroH;
                float16x8_t c20 = vZeroH, c21 = vZeroH, c22 = vZeroH, c23 = vZeroH, c24 = vZeroH, c25 = vZeroH;
                float16x8_t c30 = vZeroH, c31 = vZeroH, c32 = vZeroH, c33 = vZeroH, c34 = vZeroH, c35 = vZeroH;
                for (uint32_t c = 0u; c < kQsaHeadDim; c += 8u) {
                    const float16x8_t vq0 = vld1q_f16(q0 + c), vq1 = vld1q_f16(q1 + c);
                    const float16x8_t vq2 = vld1q_f16(q2 + c), vq3 = vld1q_f16(q3 + c);
                    float16x8_t vk = vld1q_f16(k0 + c);
                    c00 = vfmaq_f16(c00, vq0, vk);
                    c10 = vfmaq_f16(c10, vq1, vk);
                    c20 = vfmaq_f16(c20, vq2, vk);
                    c30 = vfmaq_f16(c30, vq3, vk);
                    vk = vld1q_f16(k1 + c);
                    c01 = vfmaq_f16(c01, vq0, vk);
                    c11 = vfmaq_f16(c11, vq1, vk);
                    c21 = vfmaq_f16(c21, vq2, vk);
                    c31 = vfmaq_f16(c31, vq3, vk);
                    vk = vld1q_f16(k2 + c);
                    c02 = vfmaq_f16(c02, vq0, vk);
                    c12 = vfmaq_f16(c12, vq1, vk);
                    c22 = vfmaq_f16(c22, vq2, vk);
                    c32 = vfmaq_f16(c32, vq3, vk);
                    vk = vld1q_f16(k3 + c);
                    c03 = vfmaq_f16(c03, vq0, vk);
                    c13 = vfmaq_f16(c13, vq1, vk);
                    c23 = vfmaq_f16(c23, vq2, vk);
                    c33 = vfmaq_f16(c33, vq3, vk);
                    vk = vld1q_f16(k4 + c);
                    c04 = vfmaq_f16(c04, vq0, vk);
                    c14 = vfmaq_f16(c14, vq1, vk);
                    c24 = vfmaq_f16(c24, vq2, vk);
                    c34 = vfmaq_f16(c34, vq3, vk);
                    vk = vld1q_f16(k5 + c);
                    c05 = vfmaq_f16(c05, vq0, vk);
                    c15 = vfmaq_f16(c15, vq1, vk);
                    c25 = vfmaq_f16(c25, vq2, vk);
                    c35 = vfmaq_f16(c35, vq3, vk);
                }
                auto store6 = [&](uint32_t r, float16x8_t a0, float16x8_t a1, float16x8_t a2, float16x8_t a3,
                                  float16x8_t a4, float16x8_t a5) {
                    const float32x4_t f0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a0)), vcvt_f32_f16(vget_high_f16(a0)));
                    const float32x4_t f1 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a1)), vcvt_f32_f16(vget_high_f16(a1)));
                    const float32x4_t f2 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a2)), vcvt_f32_f16(vget_high_f16(a2)));
                    const float32x4_t f3 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a3)), vcvt_f32_f16(vget_high_f16(a3)));
                    const float32x4_t f4 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a4)), vcvt_f32_f16(vget_high_f16(a4)));
                    const float32x4_t f5 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a5)), vcvt_f32_f16(vget_high_f16(a5)));
                    vst1q_f32(&outScores[r][j], vpaddq_f32(vpaddq_f32(f0, f1), vpaddq_f32(f2, f3)));
                    const float32x4_t p45 = vpaddq_f32(f4, f5);
                    vst1_f32(&outScores[r][j + 4u], vpadd_f32(vget_low_f32(p45), vget_high_f32(p45)));
                };
                store6(hg + 0u, c00, c01, c02, c03, c04, c05);
                store6(hg + 1u, c10, c11, c12, c13, c14, c15);
                store6(hg + 2u, c20, c21, c22, c23, c24, c25);
                store6(hg + 3u, c30, c31, c32, c33, c34, c35);
            }
        }
        for (; j + 4u <= nKeys; j += 4u) {
            const float16_t* k0 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 0u) * kQsaHeadDim);
            const float16_t* k1 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 1u) * kQsaHeadDim);
            const float16_t* k2 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 2u) * kQsaHeadDim);
            const float16_t* k3 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 3u) * kQsaHeadDim);
            for (uint32_t hg = 0u; hg < 8u; hg += 4u) {
                const float16_t* q0 = reinterpret_cast<const float16_t*>(qHadH[hg + 0u]);
                const float16_t* q1 = reinterpret_cast<const float16_t*>(qHadH[hg + 1u]);
                const float16_t* q2 = reinterpret_cast<const float16_t*>(qHadH[hg + 2u]);
                const float16_t* q3 = reinterpret_cast<const float16_t*>(qHadH[hg + 3u]);
                float16x8_t c00 = vZeroH, c01 = vZeroH, c02 = vZeroH, c03 = vZeroH;
                float16x8_t c10 = vZeroH, c11 = vZeroH, c12 = vZeroH, c13 = vZeroH;
                float16x8_t c20 = vZeroH, c21 = vZeroH, c22 = vZeroH, c23 = vZeroH;
                float16x8_t c30 = vZeroH, c31 = vZeroH, c32 = vZeroH, c33 = vZeroH;
                for (uint32_t c = 0u; c < kQsaHeadDim; c += 8u) {
                    const float16x8_t vq0 = vld1q_f16(q0 + c), vq1 = vld1q_f16(q1 + c);
                    const float16x8_t vq2 = vld1q_f16(q2 + c), vq3 = vld1q_f16(q3 + c);
                    float16x8_t vk = vld1q_f16(k0 + c);
                    c00 = vfmaq_f16(c00, vq0, vk);
                    c10 = vfmaq_f16(c10, vq1, vk);
                    c20 = vfmaq_f16(c20, vq2, vk);
                    c30 = vfmaq_f16(c30, vq3, vk);
                    vk = vld1q_f16(k1 + c);
                    c01 = vfmaq_f16(c01, vq0, vk);
                    c11 = vfmaq_f16(c11, vq1, vk);
                    c21 = vfmaq_f16(c21, vq2, vk);
                    c31 = vfmaq_f16(c31, vq3, vk);
                    vk = vld1q_f16(k2 + c);
                    c02 = vfmaq_f16(c02, vq0, vk);
                    c12 = vfmaq_f16(c12, vq1, vk);
                    c22 = vfmaq_f16(c22, vq2, vk);
                    c32 = vfmaq_f16(c32, vq3, vk);
                    vk = vld1q_f16(k3 + c);
                    c03 = vfmaq_f16(c03, vq0, vk);
                    c13 = vfmaq_f16(c13, vq1, vk);
                    c23 = vfmaq_f16(c23, vq2, vk);
                    c33 = vfmaq_f16(c33, vq3, vk);
                }
                auto store4 = [&](uint32_t r, float16x8_t a0, float16x8_t a1, float16x8_t a2, float16x8_t a3) {
                    const float32x4_t f0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a0)), vcvt_f32_f16(vget_high_f16(a0)));
                    const float32x4_t f1 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a1)), vcvt_f32_f16(vget_high_f16(a1)));
                    const float32x4_t f2 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a2)), vcvt_f32_f16(vget_high_f16(a2)));
                    const float32x4_t f3 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a3)), vcvt_f32_f16(vget_high_f16(a3)));
                    vst1q_f32(&outScores[r][j], vpaddq_f32(vpaddq_f32(f0, f1), vpaddq_f32(f2, f3)));
                };
                store4(hg + 0u, c00, c01, c02, c03);
                store4(hg + 1u, c10, c11, c12, c13);
                store4(hg + 2u, c20, c21, c22, c23);
                store4(hg + 3u, c30, c31, c32, c33);
            }
        }
        for (; j < nKeys; ++j) {
            const float16_t* kr = reinterpret_cast<const float16_t*>(kTileF16 + static_cast<size_t>(j) * kQsaHeadDim);
            float16x8_t a0 = vZeroH, a1 = vZeroH, a2 = vZeroH, a3 = vZeroH;
            float16x8_t a4 = vZeroH, a5 = vZeroH, a6 = vZeroH, a7 = vZeroH;
            for (uint32_t c = 0u; c < kQsaHeadDim; c += 8u) {
                const float16x8_t vk = vld1q_f16(kr + c);
                a0 = vfmaq_f16(a0, vld1q_f16(reinterpret_cast<const float16_t*>(qHadH[0]) + c), vk);
                a1 = vfmaq_f16(a1, vld1q_f16(reinterpret_cast<const float16_t*>(qHadH[1]) + c), vk);
                a2 = vfmaq_f16(a2, vld1q_f16(reinterpret_cast<const float16_t*>(qHadH[2]) + c), vk);
                a3 = vfmaq_f16(a3, vld1q_f16(reinterpret_cast<const float16_t*>(qHadH[3]) + c), vk);
                a4 = vfmaq_f16(a4, vld1q_f16(reinterpret_cast<const float16_t*>(qHadH[4]) + c), vk);
                a5 = vfmaq_f16(a5, vld1q_f16(reinterpret_cast<const float16_t*>(qHadH[5]) + c), vk);
                a6 = vfmaq_f16(a6, vld1q_f16(reinterpret_cast<const float16_t*>(qHadH[6]) + c), vk);
                a7 = vfmaq_f16(a7, vld1q_f16(reinterpret_cast<const float16_t*>(qHadH[7]) + c), vk);
            }
            outScores[0][j] = hsum8(a0);
            outScores[1][j] = hsum8(a1);
            outScores[2][j] = hsum8(a2);
            outScores[3][j] = hsum8(a3);
            outScores[4][j] = hsum8(a4);
            outScores[5][j] = hsum8(a5);
            outScores[6][j] = hsum8(a6);
            outScores[7][j] = hsum8(a7);
        }
#else
        for (uint32_t j = 0u; j < nKeys; ++j) {
            const uint16_t* kr = kTileF16 + static_cast<size_t>(j) * kQsaHeadDim;
            for (uint32_t hq = 0u; hq < 8u; ++hq) {
                float acc = 0.0f;
                const uint16_t* qr = qHadH[hq];
                for (uint32_t c = 0u; c < kQsaHeadDim; ++c)
                    acc += f16ToF32(qr[c]) * f16ToF32(kr[c]);
                outScores[hq][j] = acc;
            }
        }
#endif
    }

    // 2-token batched 4x6 FP16 QK^T microkernel: shares k0..k5 across all 16 Q-heads (2 tokens x 8 heads),
    // halving kTileF16 load bandwidth on allDense, common4, and all 6 pair-shared blocks!
    static void computeTileQk2Tok8F16(const uint16_t qHadHA[8][kQsaHeadDim], const uint16_t qHadHB[8][kQsaHeadDim],
                                      const uint16_t* kTileF16, uint32_t nKeys, float outScoresA[8][kTileKeys],
                                      float outScoresB[8][kTileKeys]) noexcept
    {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float16x8_t vZeroH = vdupq_n_f16(static_cast<float16_t>(0.0f));
        const uint16_t(*qPtrs[2])[kQsaHeadDim] = {qHadHA, qHadHB};
        float(*sPtrs[2])[kTileKeys] = {outScoresA, outScoresB};
        auto hsum8 = [](float16x8_t v) -> float {
            return vaddvq_f32(vaddq_f32(vcvt_f32_f16(vget_low_f16(v)), vcvt_f32_f16(vget_high_f16(v))));
        };
        uint32_t j = 0u;
        for (; j + 6u <= nKeys; j += 6u) {
            const float16_t* k0 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 0u) * kQsaHeadDim);
            const float16_t* k1 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 1u) * kQsaHeadDim);
            const float16_t* k2 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 2u) * kQsaHeadDim);
            const float16_t* k3 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 3u) * kQsaHeadDim);
            const float16_t* k4 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 4u) * kQsaHeadDim);
            const float16_t* k5 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 5u) * kQsaHeadDim);
            for (uint32_t tok = 0u; tok < 2u; ++tok) {
                for (uint32_t hg = 0u; hg < 8u; hg += 4u) {
                    const float16_t* q0 = reinterpret_cast<const float16_t*>(qPtrs[tok][hg + 0u]);
                    const float16_t* q1 = reinterpret_cast<const float16_t*>(qPtrs[tok][hg + 1u]);
                    const float16_t* q2 = reinterpret_cast<const float16_t*>(qPtrs[tok][hg + 2u]);
                    const float16_t* q3 = reinterpret_cast<const float16_t*>(qPtrs[tok][hg + 3u]);
                    float16x8_t c00 = vZeroH, c01 = vZeroH, c02 = vZeroH, c03 = vZeroH, c04 = vZeroH, c05 = vZeroH;
                    float16x8_t c10 = vZeroH, c11 = vZeroH, c12 = vZeroH, c13 = vZeroH, c14 = vZeroH, c15 = vZeroH;
                    float16x8_t c20 = vZeroH, c21 = vZeroH, c22 = vZeroH, c23 = vZeroH, c24 = vZeroH, c25 = vZeroH;
                    float16x8_t c30 = vZeroH, c31 = vZeroH, c32 = vZeroH, c33 = vZeroH, c34 = vZeroH, c35 = vZeroH;
                    for (uint32_t c = 0u; c < kQsaHeadDim; c += 8u) {
                        const float16x8_t vq0 = vld1q_f16(q0 + c), vq1 = vld1q_f16(q1 + c);
                        const float16x8_t vq2 = vld1q_f16(q2 + c), vq3 = vld1q_f16(q3 + c);
                        float16x8_t vk = vld1q_f16(k0 + c);
                        c00 = vfmaq_f16(c00, vq0, vk);
                        c10 = vfmaq_f16(c10, vq1, vk);
                        c20 = vfmaq_f16(c20, vq2, vk);
                        c30 = vfmaq_f16(c30, vq3, vk);
                        vk = vld1q_f16(k1 + c);
                        c01 = vfmaq_f16(c01, vq0, vk);
                        c11 = vfmaq_f16(c11, vq1, vk);
                        c21 = vfmaq_f16(c21, vq2, vk);
                        c31 = vfmaq_f16(c31, vq3, vk);
                        vk = vld1q_f16(k2 + c);
                        c02 = vfmaq_f16(c02, vq0, vk);
                        c12 = vfmaq_f16(c12, vq1, vk);
                        c22 = vfmaq_f16(c22, vq2, vk);
                        c32 = vfmaq_f16(c32, vq3, vk);
                        vk = vld1q_f16(k3 + c);
                        c03 = vfmaq_f16(c03, vq0, vk);
                        c13 = vfmaq_f16(c13, vq1, vk);
                        c23 = vfmaq_f16(c23, vq2, vk);
                        c33 = vfmaq_f16(c33, vq3, vk);
                        vk = vld1q_f16(k4 + c);
                        c04 = vfmaq_f16(c04, vq0, vk);
                        c14 = vfmaq_f16(c14, vq1, vk);
                        c24 = vfmaq_f16(c24, vq2, vk);
                        c34 = vfmaq_f16(c34, vq3, vk);
                        vk = vld1q_f16(k5 + c);
                        c05 = vfmaq_f16(c05, vq0, vk);
                        c15 = vfmaq_f16(c15, vq1, vk);
                        c25 = vfmaq_f16(c25, vq2, vk);
                        c35 = vfmaq_f16(c35, vq3, vk);
                    }
                    auto store6 = [&](uint32_t r, float16x8_t a0, float16x8_t a1, float16x8_t a2, float16x8_t a3,
                                      float16x8_t a4, float16x8_t a5) {
                        const float32x4_t f0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a0)),
                                                         vcvt_f32_f16(vget_high_f16(a0)));
                        const float32x4_t f1 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a1)),
                                                         vcvt_f32_f16(vget_high_f16(a1)));
                        const float32x4_t f2 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a2)),
                                                         vcvt_f32_f16(vget_high_f16(a2)));
                        const float32x4_t f3 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a3)),
                                                         vcvt_f32_f16(vget_high_f16(a3)));
                        const float32x4_t f4 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a4)),
                                                         vcvt_f32_f16(vget_high_f16(a4)));
                        const float32x4_t f5 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a5)),
                                                         vcvt_f32_f16(vget_high_f16(a5)));
                        vst1q_f32(&sPtrs[tok][r][j], vpaddq_f32(vpaddq_f32(f0, f1), vpaddq_f32(f2, f3)));
                        const float32x4_t p45 = vpaddq_f32(f4, f5);
                        vst1_f32(&sPtrs[tok][r][j + 4u], vpadd_f32(vget_low_f32(p45), vget_high_f32(p45)));
                    };
                    store6(hg + 0u, c00, c01, c02, c03, c04, c05);
                    store6(hg + 1u, c10, c11, c12, c13, c14, c15);
                    store6(hg + 2u, c20, c21, c22, c23, c24, c25);
                    store6(hg + 3u, c30, c31, c32, c33, c34, c35);
                }
            }
        }
        for (; j + 4u <= nKeys; j += 4u) {
            const float16_t* k0 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 0u) * kQsaHeadDim);
            const float16_t* k1 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 1u) * kQsaHeadDim);
            const float16_t* k2 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 2u) * kQsaHeadDim);
            const float16_t* k3 = reinterpret_cast<const float16_t*>(kTileF16 +
                                                                     static_cast<size_t>(j + 3u) * kQsaHeadDim);
            for (uint32_t tok = 0u; tok < 2u; ++tok) {
                for (uint32_t hg = 0u; hg < 8u; hg += 4u) {
                    const float16_t* q0 = reinterpret_cast<const float16_t*>(qPtrs[tok][hg + 0u]);
                    const float16_t* q1 = reinterpret_cast<const float16_t*>(qPtrs[tok][hg + 1u]);
                    const float16_t* q2 = reinterpret_cast<const float16_t*>(qPtrs[tok][hg + 2u]);
                    const float16_t* q3 = reinterpret_cast<const float16_t*>(qPtrs[tok][hg + 3u]);
                    float16x8_t c00 = vZeroH, c01 = vZeroH, c02 = vZeroH, c03 = vZeroH;
                    float16x8_t c10 = vZeroH, c11 = vZeroH, c12 = vZeroH, c13 = vZeroH;
                    float16x8_t c20 = vZeroH, c21 = vZeroH, c22 = vZeroH, c23 = vZeroH;
                    float16x8_t c30 = vZeroH, c31 = vZeroH, c32 = vZeroH, c33 = vZeroH;
                    for (uint32_t c = 0u; c < kQsaHeadDim; c += 8u) {
                        const float16x8_t vq0 = vld1q_f16(q0 + c), vq1 = vld1q_f16(q1 + c);
                        const float16x8_t vq2 = vld1q_f16(q2 + c), vq3 = vld1q_f16(q3 + c);
                        float16x8_t vk = vld1q_f16(k0 + c);
                        c00 = vfmaq_f16(c00, vq0, vk);
                        c10 = vfmaq_f16(c10, vq1, vk);
                        c20 = vfmaq_f16(c20, vq2, vk);
                        c30 = vfmaq_f16(c30, vq3, vk);
                        vk = vld1q_f16(k1 + c);
                        c01 = vfmaq_f16(c01, vq0, vk);
                        c11 = vfmaq_f16(c11, vq1, vk);
                        c21 = vfmaq_f16(c21, vq2, vk);
                        c31 = vfmaq_f16(c31, vq3, vk);
                        vk = vld1q_f16(k2 + c);
                        c02 = vfmaq_f16(c02, vq0, vk);
                        c12 = vfmaq_f16(c12, vq1, vk);
                        c22 = vfmaq_f16(c22, vq2, vk);
                        c32 = vfmaq_f16(c32, vq3, vk);
                        vk = vld1q_f16(k3 + c);
                        c03 = vfmaq_f16(c03, vq0, vk);
                        c13 = vfmaq_f16(c13, vq1, vk);
                        c23 = vfmaq_f16(c23, vq2, vk);
                        c33 = vfmaq_f16(c33, vq3, vk);
                    }
                    auto store4 = [&](uint32_t r, float16x8_t a0, float16x8_t a1, float16x8_t a2, float16x8_t a3) {
                        const float32x4_t f0 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a0)),
                                                         vcvt_f32_f16(vget_high_f16(a0)));
                        const float32x4_t f1 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a1)),
                                                         vcvt_f32_f16(vget_high_f16(a1)));
                        const float32x4_t f2 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a2)),
                                                         vcvt_f32_f16(vget_high_f16(a2)));
                        const float32x4_t f3 = vaddq_f32(vcvt_f32_f16(vget_low_f16(a3)),
                                                         vcvt_f32_f16(vget_high_f16(a3)));
                        vst1q_f32(&sPtrs[tok][r][j], vpaddq_f32(vpaddq_f32(f0, f1), vpaddq_f32(f2, f3)));
                    };
                    store4(hg + 0u, c00, c01, c02, c03);
                    store4(hg + 1u, c10, c11, c12, c13);
                    store4(hg + 2u, c20, c21, c22, c23);
                    store4(hg + 3u, c30, c31, c32, c33);
                }
            }
        }
        for (; j < nKeys; ++j) {
            const float16_t* kr = reinterpret_cast<const float16_t*>(kTileF16 + static_cast<size_t>(j) * kQsaHeadDim);
            for (uint32_t tok = 0u; tok < 2u; ++tok) {
                float16x8_t a0 = vZeroH, a1 = vZeroH, a2 = vZeroH, a3 = vZeroH;
                float16x8_t a4 = vZeroH, a5 = vZeroH, a6 = vZeroH, a7 = vZeroH;
                for (uint32_t c = 0u; c < kQsaHeadDim; c += 8u) {
                    const float16x8_t vk = vld1q_f16(kr + c);
                    a0 = vfmaq_f16(a0, vld1q_f16(reinterpret_cast<const float16_t*>(qPtrs[tok][0]) + c), vk);
                    a1 = vfmaq_f16(a1, vld1q_f16(reinterpret_cast<const float16_t*>(qPtrs[tok][1]) + c), vk);
                    a2 = vfmaq_f16(a2, vld1q_f16(reinterpret_cast<const float16_t*>(qPtrs[tok][2]) + c), vk);
                    a3 = vfmaq_f16(a3, vld1q_f16(reinterpret_cast<const float16_t*>(qPtrs[tok][3]) + c), vk);
                    a4 = vfmaq_f16(a4, vld1q_f16(reinterpret_cast<const float16_t*>(qPtrs[tok][4]) + c), vk);
                    a5 = vfmaq_f16(a5, vld1q_f16(reinterpret_cast<const float16_t*>(qPtrs[tok][5]) + c), vk);
                    a6 = vfmaq_f16(a6, vld1q_f16(reinterpret_cast<const float16_t*>(qPtrs[tok][6]) + c), vk);
                    a7 = vfmaq_f16(a7, vld1q_f16(reinterpret_cast<const float16_t*>(qPtrs[tok][7]) + c), vk);
                }
                sPtrs[tok][0][j] = hsum8(a0);
                sPtrs[tok][1][j] = hsum8(a1);
                sPtrs[tok][2][j] = hsum8(a2);
                sPtrs[tok][3][j] = hsum8(a3);
                sPtrs[tok][4][j] = hsum8(a4);
                sPtrs[tok][5][j] = hsum8(a5);
                sPtrs[tok][6][j] = hsum8(a6);
                sPtrs[tok][7][j] = hsum8(a7);
            }
        }
#else
        computeTileQk8F16(qHadHA, kTileF16, nKeys, outScoresA);
        computeTileQk8F16(qHadHB, kTileF16, nKeys, outScoresB);
#endif
    }

    static bool softmaxTile8F16(const float scores[8][kTileKeys], uint32_t nKeys, uint16_t probsOutH[8][kTileKeys],
                                float alphaOut[8], float m8[8], float l8[8]) noexcept
    {
        const bool firstTile = (l8[0] == 0.0f);
        for (uint32_t hq = 0u; hq < 8u; ++hq) {
            const float* sr = scores[hq];
            float mTile = sr[0];
            uint32_t k = 0u;
#if defined(__aarch64__)
            if (nKeys >= 4u) {
                float32x4_t vm = vdupq_n_f32(-3.40282346e38f);
                for (; k + 4u <= nKeys; k += 4u)
                    vm = vmaxq_f32(vm, vld1q_f32(sr + k));
                mTile = vmaxvq_f32(vm);
            }
#endif
            for (; k < nKeys; ++k)
                if (sr[k] > mTile)
                    mTile = sr[k];
            const float mOld = m8[hq];
            const float mNew = firstTile ? mTile : std::max(mOld, mTile);
            const float alpha = firstTile ? 0.0f : (mNew == mOld ? 1.0f : std::exp(mOld - mNew));
            m8[hq] = mNew;
            alphaOut[hq] = alpha;
            float sumTile = 0.0f;
            k = 0u;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
            const float32x4_t vShift = vdupq_n_f32(mNew + kLn8);
            float32x4_t vSum = vdupq_n_f32(0.0f);
            float16_t* pr = reinterpret_cast<float16_t*>(probsOutH[hq]);
            for (; k + 8u <= nKeys; k += 8u) {
                const float32x4_t e0 = fastExpNeg4(vsubq_f32(vld1q_f32(sr + k + 0u), vShift));
                const float32x4_t e1 = fastExpNeg4(vsubq_f32(vld1q_f32(sr + k + 4u), vShift));
                vSum = vaddq_f32(vSum, vaddq_f32(e0, e1));
                vst1q_f16(pr + k, vcombine_f16(vcvt_f16_f32(e0), vcvt_f16_f32(e1)));
            }
            sumTile = vaddvq_f32(vSum);
#endif
            for (; k < nKeys; ++k) {
                const float e = std::exp(sr[k] - mNew - kLn8);
                sumTile += e;
                probsOutH[hq][k] = f32ToF16(e);
            }
            l8[hq] = firstTile ? (sumTile * 8.0f) : (alpha * l8[hq] + sumTile * 8.0f);
        }
        return firstTile;
    }

    static void accumTilePv8F16(const uint16_t probsH[8][kTileKeys], const uint16_t* vTileF16, uint32_t nKeys,
                                const float alphaF[8], bool firstTile, uint16_t oAccH[8][kQsaHeadDim]) noexcept
    {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float16x8_t vZeroH = vdupq_n_f16(static_cast<float16_t>(0.0f));
        const float16x8_t alH[8] = {
            vdupq_n_f16(static_cast<float16_t>(alphaF[0])), vdupq_n_f16(static_cast<float16_t>(alphaF[1])),
            vdupq_n_f16(static_cast<float16_t>(alphaF[2])), vdupq_n_f16(static_cast<float16_t>(alphaF[3])),
            vdupq_n_f16(static_cast<float16_t>(alphaF[4])), vdupq_n_f16(static_cast<float16_t>(alphaF[5])),
            vdupq_n_f16(static_cast<float16_t>(alphaF[6])), vdupq_n_f16(static_cast<float16_t>(alphaF[7]))};
        const float16_t* p0 = reinterpret_cast<const float16_t*>(probsH[0]);
        const float16_t* p1 = reinterpret_cast<const float16_t*>(probsH[1]);
        const float16_t* p2 = reinterpret_cast<const float16_t*>(probsH[2]);
        const float16_t* p3 = reinterpret_cast<const float16_t*>(probsH[3]);
        const float16_t* p4 = reinterpret_cast<const float16_t*>(probsH[4]);
        const float16_t* p5 = reinterpret_cast<const float16_t*>(probsH[5]);
        const float16_t* p6 = reinterpret_cast<const float16_t*>(probsH[6]);
        const float16_t* p7 = reinterpret_cast<const float16_t*>(probsH[7]);
        const float16_t* vBase = reinterpret_cast<const float16_t*>(vTileF16);
        for (uint32_t c = 0u; c < kQsaHeadDim; c += 16u) {
            float16x8_t o0l = vZeroH, o0h = vZeroH, o1l = vZeroH, o1h = vZeroH;
            float16x8_t o2l = vZeroH, o2h = vZeroH, o3l = vZeroH, o3h = vZeroH;
            float16x8_t o4l = vZeroH, o4h = vZeroH, o5l = vZeroH, o5h = vZeroH;
            float16x8_t o6l = vZeroH, o6h = vZeroH, o7l = vZeroH, o7h = vZeroH;
            uint32_t j = 0u;
            for (; j + 8u <= nKeys; j += 8u) {
                const float16x8_t vp0 = vld1q_f16(p0 + j), vp1 = vld1q_f16(p1 + j);
                const float16x8_t vp2 = vld1q_f16(p2 + j), vp3 = vld1q_f16(p3 + j);
                const float16x8_t vp4 = vld1q_f16(p4 + j), vp5 = vld1q_f16(p5 + j);
                const float16x8_t vp6 = vld1q_f16(p6 + j), vp7 = vld1q_f16(p7 + j);
#define V70KV4_PV_LANE(L)                                                             \
    do {                                                                              \
        const float16_t* vr = vBase + static_cast<size_t>(j + (L)) * kQsaHeadDim + c; \
        const float16x8_t vl = vld1q_f16(vr), vh = vld1q_f16(vr + 8u);                \
        o0l = vfmaq_laneq_f16(o0l, vl, vp0, L);                                       \
        o0h = vfmaq_laneq_f16(o0h, vh, vp0, L);                                       \
        o1l = vfmaq_laneq_f16(o1l, vl, vp1, L);                                       \
        o1h = vfmaq_laneq_f16(o1h, vh, vp1, L);                                       \
        o2l = vfmaq_laneq_f16(o2l, vl, vp2, L);                                       \
        o2h = vfmaq_laneq_f16(o2h, vh, vp2, L);                                       \
        o3l = vfmaq_laneq_f16(o3l, vl, vp3, L);                                       \
        o3h = vfmaq_laneq_f16(o3h, vh, vp3, L);                                       \
        o4l = vfmaq_laneq_f16(o4l, vl, vp4, L);                                       \
        o4h = vfmaq_laneq_f16(o4h, vh, vp4, L);                                       \
        o5l = vfmaq_laneq_f16(o5l, vl, vp5, L);                                       \
        o5h = vfmaq_laneq_f16(o5h, vh, vp5, L);                                       \
        o6l = vfmaq_laneq_f16(o6l, vl, vp6, L);                                       \
        o6h = vfmaq_laneq_f16(o6h, vh, vp6, L);                                       \
        o7l = vfmaq_laneq_f16(o7l, vl, vp7, L);                                       \
        o7h = vfmaq_laneq_f16(o7h, vh, vp7, L);                                       \
    } while (0)
                V70KV4_PV_LANE(0);
                V70KV4_PV_LANE(1);
                V70KV4_PV_LANE(2);
                V70KV4_PV_LANE(3);
                V70KV4_PV_LANE(4);
                V70KV4_PV_LANE(5);
                V70KV4_PV_LANE(6);
                V70KV4_PV_LANE(7);
#undef V70KV4_PV_LANE
            }
            for (; j < nKeys; ++j) {
                const float16_t* vr = vBase + static_cast<size_t>(j) * kQsaHeadDim + c;
                const float16x8_t vl = vld1q_f16(vr), vh = vld1q_f16(vr + 8u);
                o0l = vfmaq_n_f16(o0l, vl, p0[j]);
                o0h = vfmaq_n_f16(o0h, vh, p0[j]);
                o1l = vfmaq_n_f16(o1l, vl, p1[j]);
                o1h = vfmaq_n_f16(o1h, vh, p1[j]);
                o2l = vfmaq_n_f16(o2l, vl, p2[j]);
                o2h = vfmaq_n_f16(o2h, vh, p2[j]);
                o3l = vfmaq_n_f16(o3l, vl, p3[j]);
                o3h = vfmaq_n_f16(o3h, vh, p3[j]);
                o4l = vfmaq_n_f16(o4l, vl, p4[j]);
                o4h = vfmaq_n_f16(o4h, vh, p4[j]);
                o5l = vfmaq_n_f16(o5l, vl, p5[j]);
                o5h = vfmaq_n_f16(o5h, vh, p5[j]);
                o6l = vfmaq_n_f16(o6l, vl, p6[j]);
                o6h = vfmaq_n_f16(o6h, vh, p6[j]);
                o7l = vfmaq_n_f16(o7l, vl, p7[j]);
                o7h = vfmaq_n_f16(o7h, vh, p7[j]);
            }
            auto store16 = [&](uint32_t hq, float16x8_t pl, float16x8_t ph) {
                float16_t* dst = reinterpret_cast<float16_t*>(oAccH[hq]) + c;
                if (firstTile) {
                    vst1q_f16(dst + 0u, pl);
                    vst1q_f16(dst + 8u, ph);
                } else {
                    vst1q_f16(dst + 0u, vfmaq_f16(pl, vld1q_f16(dst + 0u), alH[hq]));
                    vst1q_f16(dst + 8u, vfmaq_f16(ph, vld1q_f16(dst + 8u), alH[hq]));
                }
            };
            store16(0u, o0l, o0h);
            store16(1u, o1l, o1h);
            store16(2u, o2l, o2h);
            store16(3u, o3l, o3h);
            store16(4u, o4l, o4h);
            store16(5u, o5l, o5h);
            store16(6u, o6l, o6h);
            store16(7u, o7l, o7h);
        }
#else
        for (uint32_t hq = 0u; hq < 8u; ++hq) {
            const float al = alphaF[hq];
            for (uint32_t c = 0u; c < kQsaHeadDim; ++c) {
                float pv = 0.0f;
                for (uint32_t j = 0u; j < nKeys; ++j) {
                    pv += f16ToF32(probsH[hq][j]) * f16ToF32(vTileF16[static_cast<size_t>(j) * kQsaHeadDim + c]);
                }
                const float prev = firstTile ? 0.0f : f16ToF32(oAccH[hq][c]);
                oAccH[hq][c] = f32ToF16(firstTile ? pv : (al * prev + pv));
            }
        }
#endif
    }

    // 2-token batched 16x8 FP16 NEON PV microkernel: 16 Q-rows (2 tokens x 8 heads) x 8 D-cols
    // = 16 FMAs per single V-tile load (halves V-tile load traffic across allDense, common4, and 6 pairs!).
    static void accumTilePv2Tok8F16(const uint16_t probsHA[8][kTileKeys], const uint16_t probsHB[8][kTileKeys],
                                    const uint16_t* vTileF16, uint32_t nKeys, const float alphaFA[8],
                                    const float alphaFB[8], bool firstA, bool firstB, uint16_t oAccHA[8][kQsaHeadDim],
                                    uint16_t oAccHB[8][kQsaHeadDim]) noexcept
    {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const float16x8_t vZeroH = vdupq_n_f16(static_cast<float16_t>(0.0f));
        float16x8_t alHA[8], alHB[8];
        for (uint32_t hq = 0u; hq < 8u; ++hq) {
            alHA[hq] = vdupq_n_f16(static_cast<float16_t>(alphaFA[hq]));
            alHB[hq] = vdupq_n_f16(static_cast<float16_t>(alphaFB[hq]));
        }
        const float16_t *pA[8], *pB[8];
        for (uint32_t hq = 0u; hq < 8u; ++hq) {
            pA[hq] = reinterpret_cast<const float16_t*>(probsHA[hq]);
            pB[hq] = reinterpret_cast<const float16_t*>(probsHB[hq]);
        }
        const float16_t* vBase = reinterpret_cast<const float16_t*>(vTileF16);
        for (uint32_t c = 0u; c < kQsaHeadDim; c += 8u) {
            float16x8_t a0 = vZeroH, a1 = vZeroH, a2 = vZeroH, a3 = vZeroH;
            float16x8_t a4 = vZeroH, a5 = vZeroH, a6 = vZeroH, a7 = vZeroH;
            float16x8_t b0 = vZeroH, b1 = vZeroH, b2 = vZeroH, b3 = vZeroH;
            float16x8_t b4 = vZeroH, b5 = vZeroH, b6 = vZeroH, b7 = vZeroH;
            uint32_t j = 0u;
            for (; j + 8u <= nKeys; j += 8u) {
                const float16x8_t va0 = vld1q_f16(pA[0] + j), va1 = vld1q_f16(pA[1] + j);
                const float16x8_t va2 = vld1q_f16(pA[2] + j), va3 = vld1q_f16(pA[3] + j);
                const float16x8_t va4 = vld1q_f16(pA[4] + j), va5 = vld1q_f16(pA[5] + j);
                const float16x8_t va6 = vld1q_f16(pA[6] + j), va7 = vld1q_f16(pA[7] + j);
                const float16x8_t vb0 = vld1q_f16(pB[0] + j), vb1 = vld1q_f16(pB[1] + j);
                const float16x8_t vb2 = vld1q_f16(pB[2] + j), vb3 = vld1q_f16(pB[3] + j);
                const float16x8_t vb4 = vld1q_f16(pB[4] + j), vb5 = vld1q_f16(pB[5] + j);
                const float16x8_t vb6 = vld1q_f16(pB[6] + j), vb7 = vld1q_f16(pB[7] + j);
#define V70KV4_PV2_LANE(L)                                                                        \
    do {                                                                                          \
        const float16x8_t vv = vld1q_f16(vBase + static_cast<size_t>(j + (L)) * kQsaHeadDim + c); \
        a0 = vfmaq_laneq_f16(a0, vv, va0, L);                                                     \
        a1 = vfmaq_laneq_f16(a1, vv, va1, L);                                                     \
        a2 = vfmaq_laneq_f16(a2, vv, va2, L);                                                     \
        a3 = vfmaq_laneq_f16(a3, vv, va3, L);                                                     \
        a4 = vfmaq_laneq_f16(a4, vv, va4, L);                                                     \
        a5 = vfmaq_laneq_f16(a5, vv, va5, L);                                                     \
        a6 = vfmaq_laneq_f16(a6, vv, va6, L);                                                     \
        a7 = vfmaq_laneq_f16(a7, vv, va7, L);                                                     \
        b0 = vfmaq_laneq_f16(b0, vv, vb0, L);                                                     \
        b1 = vfmaq_laneq_f16(b1, vv, vb1, L);                                                     \
        b2 = vfmaq_laneq_f16(b2, vv, vb2, L);                                                     \
        b3 = vfmaq_laneq_f16(b3, vv, vb3, L);                                                     \
        b4 = vfmaq_laneq_f16(b4, vv, vb4, L);                                                     \
        b5 = vfmaq_laneq_f16(b5, vv, vb5, L);                                                     \
        b6 = vfmaq_laneq_f16(b6, vv, vb6, L);                                                     \
        b7 = vfmaq_laneq_f16(b7, vv, vb7, L);                                                     \
    } while (0)
                V70KV4_PV2_LANE(0);
                V70KV4_PV2_LANE(1);
                V70KV4_PV2_LANE(2);
                V70KV4_PV2_LANE(3);
                V70KV4_PV2_LANE(4);
                V70KV4_PV2_LANE(5);
                V70KV4_PV2_LANE(6);
                V70KV4_PV2_LANE(7);
#undef V70KV4_PV2_LANE
            }
            for (; j < nKeys; ++j) {
                const float16x8_t vv = vld1q_f16(vBase + static_cast<size_t>(j) * kQsaHeadDim + c);
                a0 = vfmaq_n_f16(a0, vv, pA[0][j]);
                a1 = vfmaq_n_f16(a1, vv, pA[1][j]);
                a2 = vfmaq_n_f16(a2, vv, pA[2][j]);
                a3 = vfmaq_n_f16(a3, vv, pA[3][j]);
                a4 = vfmaq_n_f16(a4, vv, pA[4][j]);
                a5 = vfmaq_n_f16(a5, vv, pA[5][j]);
                a6 = vfmaq_n_f16(a6, vv, pA[6][j]);
                a7 = vfmaq_n_f16(a7, vv, pA[7][j]);
                b0 = vfmaq_n_f16(b0, vv, pB[0][j]);
                b1 = vfmaq_n_f16(b1, vv, pB[1][j]);
                b2 = vfmaq_n_f16(b2, vv, pB[2][j]);
                b3 = vfmaq_n_f16(b3, vv, pB[3][j]);
                b4 = vfmaq_n_f16(b4, vv, pB[4][j]);
                b5 = vfmaq_n_f16(b5, vv, pB[5][j]);
                b6 = vfmaq_n_f16(b6, vv, pB[6][j]);
                b7 = vfmaq_n_f16(b7, vv, pB[7][j]);
            }
            auto store8 = [&](uint16_t dstRow[kQsaHeadDim], float16x8_t acc, float16x8_t al, bool first) {
                float16_t* dst = reinterpret_cast<float16_t*>(dstRow) + c;
                vst1q_f16(dst, first ? acc : vfmaq_f16(acc, vld1q_f16(dst), al));
            };
            store8(oAccHA[0], a0, alHA[0], firstA);
            store8(oAccHA[1], a1, alHA[1], firstA);
            store8(oAccHA[2], a2, alHA[2], firstA);
            store8(oAccHA[3], a3, alHA[3], firstA);
            store8(oAccHA[4], a4, alHA[4], firstA);
            store8(oAccHA[5], a5, alHA[5], firstA);
            store8(oAccHA[6], a6, alHA[6], firstA);
            store8(oAccHA[7], a7, alHA[7], firstA);
            store8(oAccHB[0], b0, alHB[0], firstB);
            store8(oAccHB[1], b1, alHB[1], firstB);
            store8(oAccHB[2], b2, alHB[2], firstB);
            store8(oAccHB[3], b3, alHB[3], firstB);
            store8(oAccHB[4], b4, alHB[4], firstB);
            store8(oAccHB[5], b5, alHB[5], firstB);
            store8(oAccHB[6], b6, alHB[6], firstB);
            store8(oAccHB[7], b7, alHB[7], firstB);
        }
#else
        accumTilePv8F16(probsHA, vTileF16, nKeys, alphaFA, firstA, oAccHA);
        accumTilePv8F16(probsHB, vTileF16, nKeys, alphaFB, firstB, oAccHB);
#endif
    }

    static void quantizeRowToActNz(const float* gated16, float peak, uint32_t m, int8_t* actDst, float* sc4Dst) noexcept
    {
        const float sc = peak / 127.0f;
        const float invSc = 127.0f / peak;
        sc4Dst[m] = sc;
        const uint32_t panel = m >> 7u;
        const uint32_t rowInPanel = m & 127u;
        for (uint32_t head = 0u; head < 16u; ++head) {
            const uint32_t ks = head >> 1u;
            const uint32_t kbBase = (head & 1u) << 3u;
            int8_t* rowBase = actDst + (ks * 32u + panel) * 65536u + rowInPanel * 32u;
            const float* src = gated16 + head * kQsaHeadDim;
            for (uint32_t b = 0u; b < 8u; ++b) {
                int8_t* d32 = rowBase + (kbBase + b) * 4096u;
                const float* s32 = src + b * 32u;
#if defined(__aarch64__)
                const float32x4_t vInv = vdupq_n_f32(invSc);
                const float32x4_t vLo = vdupq_n_f32(-127.0f);
                const float32x4_t vHi = vdupq_n_f32(127.0f);
                int32x4_t q0 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 0u), vInv), vLo), vHi));
                int32x4_t q1 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 4u), vInv), vLo), vHi));
                int32x4_t q2 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 8u), vInv), vLo), vHi));
                int32x4_t q3 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 12u), vInv), vLo), vHi));
                vst1q_s8(d32, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1))),
                                          vqmovn_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)))));
                int32x4_t q4 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 16u), vInv), vLo), vHi));
                int32x4_t q5 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 20u), vInv), vLo), vHi));
                int32x4_t q6 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 24u), vInv), vLo), vHi));
                int32x4_t q7 = vcvtnq_s32_f32(vminq_f32(vmaxq_f32(vmulq_f32(vld1q_f32(s32 + 28u), vInv), vLo), vHi));
                vst1q_s8(d32 + 16u, vcombine_s8(vqmovn_s16(vcombine_s16(vqmovn_s32(q4), vqmovn_s32(q5))),
                                                vqmovn_s16(vcombine_s16(vqmovn_s32(q6), vqmovn_s32(q7)))));
#else
                for (uint32_t i = 0u; i < 32u; ++i) {
                    const float v = std::max(-127.0f, std::min(127.0f, s32[i] * invSc));
                    d32[i] = static_cast<int8_t>(std::nearbyint(v));
                }
#endif
            }
        }
    }

    static void zeroActNzRow(uint32_t m, int8_t* actDst) noexcept
    {
        const uint32_t panel = m >> 7u;
        const uint32_t rowInPanel = m & 127u;
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            int8_t* rowBase = actDst + (ks * 32u + panel) * 65536u + rowInPanel * 32u;
            for (uint32_t kb = 0u; kb < 16u; ++kb) {
                std::memset(rowBase + kb * 4096u, 0, 32u);
            }
        }
    }
};

} // namespace v70kv4
