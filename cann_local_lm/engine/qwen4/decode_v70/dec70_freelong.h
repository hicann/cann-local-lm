#pragma once
#include "../common_v70/qwen4_thread.h"
#include "dec70_private_abi.h"
#include "../common_v70/v70_kv4_had16.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__OHOS__) && defined(__aarch64__)
#include <sched.h>
#endif
#include <fcntl.h>
#include <stdlib.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace dec70::freelong {

using pd70::auxField;
using pd70::draftField;
using pd70::Encoding;
using pd70::Package;
using pd70::require;
using pd70::u32;
using pd70::u64;

// ============================================================================
// 1. FreeLong Policy Configuration (Issue #11 / #13 canonical defaults)
// ============================================================================
struct Config {
    u32 budget = 2032u;       // Effective cap is min(budget, 2048 - blockSize)
    u32 recentLen = 512u;     // Always keep latest 512 tokens contiguously
    u32 nearRuleDist = 2048u; // Appendix H: extend tail to #1 far sentence if within 2K
    u32 hotRepeats = 0u;      // 0 = nohot (ablation-proven optimal on Qwen4+G2)
    u32 hotTopK = 3u;         // Used only when hotRepeats > 0
    u32 qWindow = 8u;         // Recent confirmed query window for L23 Indexer scoring
    u32 maxSentLen = 128u;    // Maximum tokens per sentence span
    u32 blockSize = 8u;       // Locked B=8 canonical FreeLong block size
    u32 refreshInterval = 4u; // K=4 lazy working-set refresh (1=every step, 4=refresh every 4 steps)
    bool bestLast = true;     // Place #1 highest-scoring sentence closest to tail_start
    bool enabled = false;     // Explicit opt-in until activated on long context
};

struct Span {
    u32 start;
    u32 end; // exclusive
};

// ============================================================================
// 2. Sentence Segmentation (exact match to eval_dflash2_freelong_8scenes.py)
//    Punctuation set: . ! ? 。 ！ ？ \n \r ; ；  or maxSentLen == 128
// ============================================================================
inline bool tokenEndsSentenceUtf8(const char* utf8, size_t len)
{
    if (!utf8 || !len)
        return false;
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(utf8[i]);
        if (c == '.' || c == '!' || c == '?' || c == '\n' || c == '\r' || c == ';')
            return true;
        if (i + 2 < len) {
            const unsigned char c1 = static_cast<unsigned char>(utf8[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(utf8[i + 2]);
            // UTF-8: 。(E3 80 82), ！(EF BC 81), ？(EF BC 9F), ；(EF BC 9B)
            if (c == 0xE3u && c1 == 0x80u && c2 == 0x82u)
                return true;
            if (c == 0xEFu && c1 == 0xBCu && (c2 == 0x81u || c2 == 0x9Fu || c2 == 0x9Bu))
                return true;
        }
    }
    return false;
}

class SentenceTracker {
    u32 maxSentLen_ = 128u;
    std::vector<uint8_t> endFlags_; // 1 if token i contains sentence-end char
    std::vector<Span> closedSpans_; // closed spans ending <= totalTokens_
    u32 openStart_ = 0u;
    u32 totalTokens_ = 0u;

public:
    explicit SentenceTracker(u32 maxSentLen = 128u) : maxSentLen_(maxSentLen ? maxSentLen : 128u) {}

    void reset(u32 maxSentLen = 128u)
    {
        maxSentLen_ = maxSentLen ? maxSentLen : 128u;
        endFlags_.clear();
        closedSpans_.clear();
        openStart_ = 0u;
        totalTokens_ = 0u;
    }

    void reserve(u32 maxTokens)
    {
        endFlags_.reserve(maxTokens);
        closedSpans_.reserve(maxTokens / 4u + 16u);
    }

    void appendToken(bool endsSentence)
    {
        const u32 i = totalTokens_++;
        endFlags_.push_back(endsSentence ? 1u : 0u);
        const u32 len = i - openStart_ + 1u;
        if (len >= maxSentLen_ || endsSentence) {
            closedSpans_.push_back({openStart_, i + 1u});
            openStart_ = i + 1u;
        }
    }

    void appendTokenText(const char* utf8, size_t len) { appendToken(tokenEndsSentenceUtf8(utf8, len)); }

    void truncateTo(u32 newLen)
    {
        if (newLen >= totalTokens_)
            return;
        endFlags_.resize(newLen);
        while (!closedSpans_.empty() && closedSpans_.back().end > newLen) {
            closedSpans_.pop_back();
        }
        openStart_ = closedSpans_.empty() ? 0u : closedSpans_.back().end;
        totalTokens_ = newLen;
    }

    u32 tokenCount() const { return totalTokens_; }

    // Materialize all sentence spans covering [0, limit), matching Python split_sentences(ids[:limit]).
    void collectSpans(u32 limit, std::vector<Span>& out) const
    {
        out.clear();
        const u32 n = std::min(limit, totalTokens_);
        for (const auto& s : closedSpans_) {
            if (s.start >= n)
                break;
            out.push_back({s.start, std::min(s.end, n)});
        }
        if (openStart_ < n) {
            out.push_back({openStart_, n});
        }
    }
};

// ============================================================================
// 3. L23 QSA Indexer Score Ring (q_window=8 recent queries, 4-token blocks)
// ============================================================================
class L23ScoreRing {
    static constexpr u32 kMaxWindow = 16u;
    static constexpr u32 kMaxBlocks = 65536u; // 262144 / 4 (up to 256K context)
    struct Entry {
        u32 queryPos = 0u;
        u32 nBlocks = 0u;
        std::vector<float> scores;
    };
    u32 window_ = 8u;
    std::vector<Entry> ring_;
    u32 count_ = 0u;
    u32 head_ = 0u;

public:
    explicit L23ScoreRing(u32 qWindow = 8u) { reset(qWindow); }

    void reset(u32 qWindow = 8u)
    {
        window_ = std::max(1u, std::min(qWindow, kMaxWindow));
        ring_.assign(window_, Entry{});
        count_ = 0u;
        head_ = 0u;
    }

    void push(u32 queryPos, const float* blockScores, u32 nBlocks)
    {
        if (!blockScores || !nBlocks)
            return;
        const u32 nb = std::min(nBlocks, kMaxBlocks);
        auto& e = ring_[head_];
        e.queryPos = queryPos;
        e.nBlocks = nb;
        e.scores.assign(blockScores, blockScores + nb);
        head_ = (head_ + 1u) % window_;
        if (count_ < window_)
            ++count_;
    }

    // Remove any speculative entries with queryPos > maxValidPos (rollback safety).
    void rollbackAfter(u32 maxValidPos)
    {
        std::vector<Entry> kept;
        kept.reserve(count_);
        const u32 start = (count_ == window_) ? head_ : 0u;
        for (u32 i = 0; i < count_; ++i) {
            const auto& e = ring_[(start + i) % window_];
            if (e.queryPos <= maxValidPos)
                kept.push_back(e);
        }
        ring_.assign(window_, Entry{});
        count_ = u32(kept.size());
        for (u32 i = 0; i < count_; ++i)
            ring_[i] = std::move(kept[i]);
        head_ = count_ % window_;
    }

    u32 size() const { return count_; }

    // Exact causal mean across entries with queryPos in [max(0, p - qWindow + 1), p].
    // Matches score_tokens_qsa_indexer(q_window) in eval_dflash2_freelong_8scenes.py.
    void computeMeanBlockScores(u32 p, std::vector<float>& outBlockScores) const
    {
        const u32 nGrp = std::min(p / 4u, kMaxBlocks);
        outBlockScores.assign(nGrp, 0.0f);
        if (!nGrp || !count_)
            return;
        const u32 qLo = (p + 1u > window_) ? (p + 1u - window_) : 0u;
        u32 nq = 0u;
        const u32 start = (count_ == window_) ? head_ : 0u;
        for (u32 i = 0; i < count_; ++i) {
            const auto& e = ring_[(start + i) % window_];
            if (e.queryPos < qLo || e.queryPos > p)
                continue;
            // Causal mask: block b covers [4b..4b+3], valid iff 4b + 3 <= queryPos.
            const u32 causalEnd = std::min(nGrp, std::min(e.nBlocks, (e.queryPos + 1u) / 4u));
            for (u32 b = 0; b < causalEnd; ++b) {
                const float s = e.scores[b];
                if (s > 0.0f)
                    outBlockScores[b] += s;
            }
            ++nq;
        }
        if (nq == 0u) {
            // Fallback to most recent recorded entry if anchor stepped past window without push
            const u32 lastIdx = (head_ + window_ - 1u) % window_;
            const auto& e = ring_[lastIdx];
            const u32 causalEnd = std::min(nGrp, e.nBlocks);
            for (u32 b = 0; b < causalEnd; ++b)
                outBlockScores[b] = std::max(0.0f, e.scores[b]);
            return;
        }
        const float invNq = 1.0f / float(nq);
        for (u32 b = 0; b < nGrp; ++b)
            outBlockScores[b] *= invNq;
    }
};

// ============================================================================
// 4. FreeLong Working Set Builder (100% bit-exact match to Python reference)
// ============================================================================
inline void buildWorkingSetFromBlockScores(const float* blockScores, u32 nBlocks, const std::vector<Span>& sents, u32 p,
                                           const Config& cfg, std::vector<u32>& wsOut)
{
    wsOut.clear();
    const u32 swCap = (cfg.blockSize < 2048u) ? (2048u - cfg.blockSize) : 2032u;
    const u32 budget = std::min(cfg.budget, swCap);
    if (p <= budget) {
        wsOut.resize(p);
        for (u32 i = 0; i < p; ++i)
            wsOut[i] = i;
        return;
    }

    auto tokenScore = [&](u32 t) -> float {
        const u32 b = t >> 2u;
        return (blockScores && b < nBlocks) ? blockScores[b] : 0.0f;
    };

    u32 tailStart = (p > cfg.recentLen) ? (p - cfg.recentLen) : 0u;
    struct Cand {
        float score;
        u32 origIdx;
        u32 s0;
        u32 e;
    };
    std::vector<Cand> cand;
    cand.reserve(sents.size());
    for (u32 idx = 0; idx < sents.size(); ++idx) {
        const u32 s0 = sents[idx].start;
        if (s0 >= tailStart)
            break;
        const u32 e = std::min(sents[idx].end, tailStart);
        if (e <= s0)
            continue;
        float mx = tokenScore(s0);
        for (u32 t = s0 + 1u; t < e; ++t) {
            const float sc = tokenScore(t);
            if (sc > mx)
                mx = sc;
        }
        cand.push_back({mx, idx, s0, e});
    }

    if (cand.empty()) {
        const u32 lo = (p > budget) ? (p - budget) : 0u;
        wsOut.reserve(p - lo);
        for (u32 t = lo; t < p; ++t)
            wsOut.push_back(t);
        return;
    }

    // Stable descending sort by score (exact match to Python Timsort reverse=True).
    std::stable_sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });

    // Near Rule (Appendix H): if best far sentence starts within [p - nearRuleDist, p),
    // extend recent tail contiguously back to it.
    if (cfg.nearRuleDist > 0u) {
        const u32 nearLo = (p > cfg.nearRuleDist) ? (p - cfg.nearRuleDist) : 0u;
        if (cand[0].s0 >= nearLo) {
            const u32 minTail = (p > budget) ? (p - budget) : 0u;
            const u32 newTail = std::max(minTail, cand[0].s0);
            if (newTail < tailStart) {
                tailStart = newTail;
                cand.erase(
                    std::remove_if(cand.begin(), cand.end(), [tailStart](const Cand& c) { return c.e > tailStart; }),
                    cand.end());
            }
        }
    }

    const u32 recentCount = p - tailStart;
    if (recentCount >= budget || cand.empty()) {
        const u32 lo = (p > budget) ? (p - budget) : 0u;
        wsOut.reserve(p - lo);
        for (u32 t = lo; t < p; ++t)
            wsOut.push_back(t);
        return;
    }

    u32 remBudget = budget - recentCount;

    // Optional Hot Block (disabled when hotRepeats == 0, i.e., nohot)
    std::vector<u32> hotTokens;
    if (cfg.hotRepeats > 0u && cfg.hotTopK > 0u) {
        const u32 kTop = std::min(cfg.hotTopK, u32(cand.size()));
        u32 singleRepLen = 0u;
        for (u32 i = 0; i < kTop; ++i)
            singleRepLen += (cand[i].e - cand[i].s0);
        const u32 maxHotBudget = remBudget / 2u;
        u32 actualReps = cfg.hotRepeats;
        while (actualReps > 0u && singleRepLen * actualReps > maxHotBudget)
            --actualReps;
        if (actualReps > 0u) {
            hotTokens.reserve(singleRepLen * actualReps);
            for (u32 r = 0; r < actualReps; ++r) {
                for (u32 i = kTop; i > 0u; --i) {
                    const auto& c = cand[i - 1u];
                    for (u32 t = c.s0; t < c.e; ++t)
                        hotTokens.push_back(t);
                }
            }
            remBudget -= u32(hotTokens.size());
        }
    }

    // Body: greedy pack highest-scoring sentences until remBudget is full
    std::vector<Cand> chosen;
    u32 used = 0u;
    for (const auto& c : cand) {
        const u32 slen = c.e - c.s0;
        if (used + slen <= remBudget) {
            chosen.push_back(c);
            used += slen;
        }
        if (remBudget >= 8u && used >= remBudget - 8u)
            break;
    }

    wsOut.reserve(budget);
    if (!chosen.empty()) {
        if (cfg.bestLast && chosen.size() > 1u) {
            const Cand bestC = chosen[0];
            std::sort(chosen.begin() + 1, chosen.end(),
                      [](const Cand& a, const Cand& b) { return a.origIdx < b.origIdx; });
            for (size_t i = 1; i < chosen.size(); ++i) {
                for (u32 t = chosen[i].s0; t < chosen[i].e; ++t)
                    wsOut.push_back(t);
            }
            for (u32 t = bestC.s0; t < bestC.e; ++t)
                wsOut.push_back(t);
        } else {
            std::sort(chosen.begin(), chosen.end(), [](const Cand& a, const Cand& b) { return a.origIdx < b.origIdx; });
            for (const auto& c : chosen) {
                for (u32 t = c.s0; t < c.e; ++t)
                    wsOut.push_back(t);
            }
        }
    }
    wsOut.insert(wsOut.end(), hotTokens.begin(), hotTokens.end());
    for (u32 t = tailStart; t < p; ++t)
        wsOut.push_back(t);
    if (wsOut.size() > budget) {
        wsOut.erase(wsOut.begin(), wsOut.begin() + static_cast<ptrdiff_t>(wsOut.size() - budget));
    }
}

// Convenience overload accepting per-token scores directly (for unit parity with Python).
inline void buildWorkingSetFromTokenScores(const float* tokScores, u32 nTokens, const std::vector<Span>& sents, u32 p,
                                           const Config& cfg, std::vector<u32>& wsOut)
{
    wsOut.clear();
    const u32 swCap = (cfg.blockSize < 2048u) ? (2048u - cfg.blockSize) : 2032u;
    const u32 budget = std::min(cfg.budget, swCap);
    if (p <= budget) {
        wsOut.resize(p);
        for (u32 i = 0; i < p; ++i)
            wsOut[i] = i;
        return;
    }
    u32 tailStart = (p > cfg.recentLen) ? (p - cfg.recentLen) : 0u;
    struct Cand {
        float score;
        u32 origIdx;
        u32 s0;
        u32 e;
    };
    std::vector<Cand> cand;
    cand.reserve(sents.size());
    for (u32 idx = 0; idx < sents.size(); ++idx) {
        const u32 s0 = sents[idx].start;
        if (s0 >= tailStart)
            break;
        const u32 e = std::min(sents[idx].end, tailStart);
        if (e <= s0)
            continue;
        float mx = (tokScores && s0 < nTokens) ? tokScores[s0] : 0.0f;
        for (u32 t = s0 + 1u; t < e; ++t) {
            const float sc = (tokScores && t < nTokens) ? tokScores[t] : 0.0f;
            if (sc > mx)
                mx = sc;
        }
        cand.push_back({mx, idx, s0, e});
    }
    if (cand.empty()) {
        const u32 lo = (p > budget) ? (p - budget) : 0u;
        wsOut.reserve(p - lo);
        for (u32 t = lo; t < p; ++t)
            wsOut.push_back(t);
        return;
    }
    std::stable_sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
    if (cfg.nearRuleDist > 0u) {
        const u32 nearLo = (p > cfg.nearRuleDist) ? (p - cfg.nearRuleDist) : 0u;
        if (cand[0].s0 >= nearLo) {
            const u32 minTail = (p > budget) ? (p - budget) : 0u;
            const u32 newTail = std::max(minTail, cand[0].s0);
            if (newTail < tailStart) {
                tailStart = newTail;
                cand.erase(
                    std::remove_if(cand.begin(), cand.end(), [tailStart](const Cand& c) { return c.e > tailStart; }),
                    cand.end());
            }
        }
    }
    const u32 recentCount = p - tailStart;
    if (recentCount >= budget || cand.empty()) {
        const u32 lo = (p > budget) ? (p - budget) : 0u;
        wsOut.reserve(p - lo);
        for (u32 t = lo; t < p; ++t)
            wsOut.push_back(t);
        return;
    }
    u32 remBudget = budget - recentCount;
    std::vector<u32> hotTokens;
    if (cfg.hotRepeats > 0u && cfg.hotTopK > 0u) {
        const u32 kTop = std::min(cfg.hotTopK, u32(cand.size()));
        u32 singleRepLen = 0u;
        for (u32 i = 0; i < kTop; ++i)
            singleRepLen += (cand[i].e - cand[i].s0);
        const u32 maxHotBudget = remBudget / 2u;
        u32 actualReps = cfg.hotRepeats;
        while (actualReps > 0u && singleRepLen * actualReps > maxHotBudget)
            --actualReps;
        if (actualReps > 0u) {
            hotTokens.reserve(singleRepLen * actualReps);
            for (u32 r = 0; r < actualReps; ++r) {
                for (u32 i = kTop; i > 0u; --i) {
                    const auto& c = cand[i - 1u];
                    for (u32 t = c.s0; t < c.e; ++t)
                        hotTokens.push_back(t);
                }
            }
            remBudget -= u32(hotTokens.size());
        }
    }
    std::vector<Cand> chosen;
    u32 used = 0u;
    for (const auto& c : cand) {
        const u32 slen = c.e - c.s0;
        if (used + slen <= remBudget) {
            chosen.push_back(c);
            used += slen;
        }
        if (remBudget >= 8u && used >= remBudget - 8u)
            break;
    }
    wsOut.reserve(budget);
    if (!chosen.empty()) {
        if (cfg.bestLast && chosen.size() > 1u) {
            const Cand bestC = chosen[0];
            std::sort(chosen.begin() + 1, chosen.end(),
                      [](const Cand& a, const Cand& b) { return a.origIdx < b.origIdx; });
            for (size_t i = 1; i < chosen.size(); ++i)
                for (u32 t = chosen[i].s0; t < chosen[i].e; ++t)
                    wsOut.push_back(t);
            for (u32 t = bestC.s0; t < bestC.e; ++t)
                wsOut.push_back(t);
        } else {
            std::sort(chosen.begin(), chosen.end(), [](const Cand& a, const Cand& b) { return a.origIdx < b.origIdx; });
            for (const auto& c : chosen)
                for (u32 t = c.s0; t < c.e; ++t)
                    wsOut.push_back(t);
        }
    }
    wsOut.insert(wsOut.end(), hotTokens.begin(), hotTokens.end());
    for (u32 t = tailStart; t < p; ++t)
        wsOut.push_back(t);
    if (wsOut.size() > budget) {
        wsOut.erase(wsOut.begin(), wsOut.begin() + static_cast<ptrdiff_t>(wsOut.size() - budget));
    }
}

// ============================================================================
// 5. IEEE-754 FP16 <-> FP32 helpers (shared from v70_kv4_had16.h) + NeoX RoPE (head_dim=128, theta=1e7)
// ============================================================================
using v70kv4::f16ToF32;
using v70kv4::f32ToF16;

struct RopeTable2K {
    static constexpr u32 kMaxPos = 2048u;
    static constexpr u32 kHalfDim = 64u;
    float cosT[kMaxPos][kHalfDim];
    float sinT[kMaxPos][kHalfDim];

    RopeTable2K()
    {
        double invFreq[kHalfDim];
        for (u32 d = 0; d < kHalfDim; ++d) {
            invFreq[d] = std::pow(10000000.0, -2.0 * double(d) / 128.0);
        }
        for (u32 pos = 0; pos < kMaxPos; ++pos) {
            for (u32 d = 0; d < kHalfDim; ++d) {
                const double ang = double(pos) * invFreq[d];
                cosT[pos][d] = static_cast<float>(std::cos(ang));
                sinT[pos][d] = static_cast<float>(std::sin(ang));
            }
        }
    }

    // Apply NeoX RoPE to one pre-RoPE K row (2 KV heads x 128 dim FP16) at contiguous dstPos.
    inline void applyNeoXRowF16(const uint16_t* kRaw256, uint16_t* kOut256, u32 dstPos) const
    {
        const float* cs = cosT[dstPos & 2047u];
        const float* sn = sinT[dstPos & 2047u];
        for (u32 h = 0; h < 2u; ++h) {
            const uint16_t* src = kRaw256 + h * 128u;
            uint16_t* dst = kOut256 + h * 128u;
#if defined(__aarch64__)
            for (u32 d = 0; d < 64u; d += 4u) {
                const float32x4_t x1 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(src + d)));
                const float32x4_t x2 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(src + d + 64u)));
                const float32x4_t c = vld1q_f32(cs + d);
                const float32x4_t s = vld1q_f32(sn + d);
                const float32x4_t y1 = vmlsq_f32(vmulq_f32(x1, c), x2, s);
                const float32x4_t y2 = vmlaq_f32(vmulq_f32(x2, c), x1, s);
                vst1_f16(reinterpret_cast<__fp16*>(dst + d), vcvt_f16_f32(y1));
                vst1_f16(reinterpret_cast<__fp16*>(dst + d + 64u), vcvt_f16_f32(y2));
            }
#else
            for (u32 d = 0; d < 64u; ++d) {
                const float x1 = f16ToF32(src[d]);
                const float x2 = f16ToF32(src[d + 64u]);
                const float y1 = x1 * cs[d] - x2 * sn[d];
                const float y2 = x2 * cs[d] + x1 * sn[d];
                dst[d] = f32ToF16(y1);
                dst[d + 64u] = f32ToF16(y2);
            }
#endif
        }
    }

    // Invert NeoX RoPE on one RoPE'd K row (2 KV heads x 128 dim FP16) using caller-provided cos/sin[64].
    static inline void unapplyNeoXRowF16(const uint16_t* kRoped256, uint16_t* kRawOut256, const float* cs,
                                         const float* sn)
    {
        for (u32 h = 0; h < 2u; ++h) {
            const uint16_t* s = kRoped256 + h * 128u;
            uint16_t* o = kRawOut256 + h * 128u;
#if defined(__aarch64__)
            for (u32 d = 0; d < 64u; d += 4u) {
                const float32x4_t y1 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(s + d)));
                const float32x4_t y2 = vcvt_f32_f16(vld1_f16(reinterpret_cast<const __fp16*>(s + d + 64u)));
                const float32x4_t c = vld1q_f32(cs + d);
                const float32x4_t snv = vld1q_f32(sn + d);
                const float32x4_t x1 = vmlaq_f32(vmulq_f32(y1, c), y2, snv);
                const float32x4_t x2 = vmlsq_f32(vmulq_f32(y2, c), y1, snv);
                vst1_f16(reinterpret_cast<__fp16*>(o + d), vcvt_f16_f32(x1));
                vst1_f16(reinterpret_cast<__fp16*>(o + d + 64u), vcvt_f16_f32(x2));
            }
#else
            for (u32 d = 0; d < 64u; ++d) {
                const float y1 = f16ToF32(s[d]);
                const float y2 = f16ToF32(s[d + 64u]);
                // Inverse rotation by -ang: x1 = y1*c + y2*s, x2 = y2*c - y1*s
                o[d] = f32ToF16(y1 * cs[d] + y2 * sn[d]);
                o[d + 64u] = f32ToF16(y2 * cs[d] - y1 * sn[d]);
            }
#endif
        }
    }

    // Invert NeoX RoPE on one RoPE'd K row using the precomputed [0..2047] angle table.
    inline void unapplyNeoXRowF16(const uint16_t* kRoped256, uint16_t* kRawOut256, u32 ringSlot) const
    {
        const u32 slot = ringSlot & 2047u;
        unapplyNeoXRowF16(kRoped256, kRawOut256, cosT[slot], sinT[slot]);
    }
};

// ============================================================================
// 6. DFlash2 Pre-RoPE History KV Pool (5L x 2 KV heads x 128 dim FP16)
//    Layout: kRaw[layer][pos * 256], vRaw[layer][pos * 256] (layer-major for
//    sequential contiguous L1/L2 gather per DFlash2 layer!)
//    Memory: 5 * 2 * 256 * 2 B/tok = 5,120 B/tok (8K = 40 MiB, 16K = 80 MiB).
// ============================================================================
class PreRopeKvPool {
    u32 maxPos_ = 0u;
    u32 writePtr_ = 0u;
    std::vector<uint16_t> kRaw_[5];
    std::vector<uint16_t> vRaw_[5];
    RopeTable2K rope_;

public:
    explicit PreRopeKvPool(u32 maxPos = 0u)
    {
        if (maxPos)
            init(maxPos);
    }

    void init(u32 maxPos)
    {
        maxPos_ = maxPos;
        writePtr_ = 0u;
        for (u32 l = 0; l < 5u; ++l) {
            kRaw_[l].assign(size_t(maxPos_) * 256u, 0u);
            vRaw_[l].assign(size_t(maxPos_) * 256u, 0u);
        }
    }

    void clear() { writePtr_ = 0u; }
    void truncateTo(u32 newPos)
    {
        if (newPos < writePtr_)
            writePtr_ = newPos;
    }
    u32 capacity() const { return maxPos_; }
    u32 size() const { return writePtr_; }
    const RopeTable2K& rope() const { return rope_; }

    void writeRow(u32 layer, u32 pos, const uint16_t* k256, const uint16_t* v256)
    {
        require(layer < 5u && pos < maxPos_ && k256 && v256);
        std::memcpy(kRaw_[layer].data() + size_t(pos) * 256u, k256, 512u);
        std::memcpy(vRaw_[layer].data() + size_t(pos) * 256u, v256, 512u);
    }

    void advanceWritePtr(u32 newPos)
    {
        require(newPos <= maxPos_);
        writePtr_ = newPos;
    }

    const uint16_t* kRow(u32 layer, u32 pos) const { return kRaw_[layer].data() + size_t(pos) * 256u; }
    const uint16_t* vRow(u32 layer, u32 pos) const { return vRaw_[layer].data() + size_t(pos) * 256u; }

    // Gather working set indices ws[0..W-1] from Pre-RoPE pool, apply contiguous
    // NeoX RoPE [0..W-1], and write into emoe_df2_5l's [10, 2048, 256] FP16 KV ring!
    void gatherAndRopeToRing(const u32* ws, u32 W, uint8_t* df2RingBytes, u32 dstOffset = 0u) const
    {
        require(df2RingBytes && dstOffset + W <= 2048u);
        for (u32 l = 0; l < 5u; ++l) {
            const uint16_t* kPool = kRaw_[l].data();
            const uint16_t* vPool = vRaw_[l].data();
            auto* kRing = reinterpret_cast<uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 0u, 0u));
            auto* vRing = reinterpret_cast<uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 1u, 0u));
            for (u32 i = 0; i < W; ++i) {
                const u32 srcPos = ws[i];
                require(srcPos < writePtr_);
                const u32 dstPos = (dstOffset + i) & 2047u;
                rope_.applyNeoXRowF16(kPool + size_t(srcPos) * 256u, kRing + size_t(dstPos) * 256u, dstOffset + i);
                std::memcpy(vRing + size_t(dstPos) * 256u, vPool + size_t(srcPos) * 256u, 512u);
            }
        }
    }

    // Invert RoPE from an already-RoPEd DF2 KV ring slot (e.g. cold handoff from Prefill)
    // back to Pre-RoPE K_raw, V_raw at [absStart .. absStart + count - 1].
    void ingestFromRopedRing(const uint8_t* df2RingBytes, u32 absStart, u32 count)
    {
        require(df2RingBytes && absStart + count <= maxPos_);
        double invFreq[64];
        for (u32 d = 0; d < 64u; ++d)
            invFreq[d] = std::pow(10000000.0, -2.0 * double(d) / 128.0);
        for (u32 i = 0; i < count; ++i) {
            const u32 pos = absStart + i;
            float cs[64], sn[64];
            for (u32 d = 0; d < 64u; ++d) {
                const double ang = double(pos) * invFreq[d];
                cs[d] = static_cast<float>(std::cos(ang));
                sn[d] = static_cast<float>(std::sin(ang));
            }
            const u32 slot = pos & 2047u;
            for (u32 l = 0; l < 5u; ++l) {
                const auto* kIn = reinterpret_cast<const uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 0u, slot));
                const auto* vIn = reinterpret_cast<const uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 1u, slot));
                uint16_t* kDst = kRaw_[l].data() + size_t(pos) * 256u;
                uint16_t* vDst = vRaw_[l].data() + size_t(pos) * 256u;
                std::memcpy(vDst, vIn, 512u);
                RopeTable2K::unapplyNeoXRowF16(kIn, kDst, cs, sn);
            }
        }
        if (absStart + count > writePtr_)
            writePtr_ = absStart + count;
    }

    // Fast table-driven inverse RoPE for Hybrid NPU-Tail: un-RoPEs count <= 8 rows written by
    // NPU RunUpdateCtx at ring slots [ringStart .. ringStart + count - 1] (angles from RopeTable2K)
    // and appends them into PreRopeKvPool at [absStart .. absStart + count - 1]. (< 15 us!)
    void ingestFromRopedRingMapped(const uint8_t* df2RingBytes, u32 ringStart, u32 absStart, u32 count)
    {
        require(df2RingBytes && absStart + count <= maxPos_);
        for (u32 i = 0; i < count; ++i) {
            const u32 rSlot = (ringStart + i) & 2047u;
            const u32 dstPos = absStart + i;
            for (u32 l = 0; l < 5u; ++l) {
                const auto* kIn = reinterpret_cast<const uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 0u, rSlot));
                const auto* vIn = reinterpret_cast<const uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 1u, rSlot));
                uint16_t* kDst = kRaw_[l].data() + size_t(dstPos) * 256u;
                uint16_t* vDst = vRaw_[l].data() + size_t(dstPos) * 256u;
                std::memcpy(vDst, vIn, 512u);
                rope_.unapplyNeoXRowF16(kIn, kDst, rSlot);
            }
        }
        if (absStart + count > writePtr_)
            writePtr_ = absStart + count;
    }
};

// ============================================================================
// 6b. FreeLong 256K Paged / Compressed KV4 Pool (tok_kv4_46_had16, D=128)
//     Supports up to 262,144 tokens in two backing modes:
//       - BackingMode::InRam:      400 MiB exact at 256K (80 B/head-tok, 1,600 B/tok)
//       - BackingMode::FileBacked: cold 400 KiB pages on POSIX file + configurable
//                                  hot LRU ring (default 64 MiB = 163 pages = 41,728 toks)
//     100% API-compatible with PreRopeKvPool (preserving existing callers untouched).
// ============================================================================
class PagedKv4Pool {
public:
    static constexpr u32 kMaxContext256K = v70kv4::kCtx256K; // 262,144
    static constexpr u32 kTokensPerPage = 256u;
    static constexpr u32 kPageShift = 8u;
    static constexpr u32 kPageMask = kTokensPerPage - 1u;
    static constexpr u64 kDefaultHotCacheBytes = 64ULL * pd70::MiB;

    enum class BackingMode : u32 { InRam = 0u, FileBacked = 1u };

    struct Kv4DraftRow {
        v70kv4::TokKv4Head128 k[5][2]; // 5 layers x 2 KV heads x 80 B = 800 B
        v70kv4::TokKv4Head128 v[5][2]; // 5 layers x 2 KV heads x 80 B = 800 B
    };
    static_assert(sizeof(Kv4DraftRow) == 1600u);

    struct Kv4DraftPage {
        Kv4DraftRow rows[kTokensPerPage]; // 256 x 1,600 B = 409,600 B (400 KiB, 4 KiB-aligned)
    };
    static_assert(sizeof(Kv4DraftPage) == 409600u && (sizeof(Kv4DraftPage) % 4096u) == 0u);

private:
    BackingMode mode_ = BackingMode::InRam;
    u32 maxPos_ = 0u;
    u32 numPages_ = 0u;
    u32 writePtr_ = 0u;
    RopeTable2K rope_;

    // InRam mode: lazy page table (allocates only touched pages; exact 400 MiB when full at 256K).
    mutable std::vector<std::unique_ptr<Kv4DraftPage>> ramPages_;
    mutable u32 allocatedRamPages_ = 0u;

    // FileBacked mode: bounded hot LRU ring + POSIX pread/pwrite backing fd
    // with 4 KiB-aligned anonymous staging buffer (HMFS O_DIRECT VM_PFNMAP safe).
    int fd_ = -1;
    std::string backingPath_;
    bool unlinkOnClose_ = false;
    bool directIo_ = false;
    void* ioStage_ = nullptr;
    u32 hotSlots_ = 0u;
    mutable std::vector<Kv4DraftPage> hotRing_;
    mutable std::vector<int32_t> slotPageId_;
    mutable std::vector<uint8_t> slotDirty_;
    mutable std::vector<u64> slotLastUse_;
    mutable std::vector<int32_t> pageToSlot_;
    mutable std::vector<uint8_t> pageOnDisk_;
    mutable u64 lruClock_ = 0u;
    mutable u64 cacheHits_ = 0u;
    mutable u64 cacheMisses_ = 0u;
    mutable u64 diskReads_ = 0u;
    mutable u64 diskWrites_ = 0u;

    void pwritePage_(const Kv4DraftPage* page, uint64_t off) const
    {
        require(ioStage_ && (uintptr_t(ioStage_) % 4096u) == 0u, pd70::Error::Visibility);
        std::memcpy(ioStage_, page, sizeof(Kv4DraftPage));
        const auto* p = static_cast<const uint8_t*>(ioStage_);
        size_t done = 0u;
        while (done < sizeof(Kv4DraftPage)) {
            const ssize_t n = ::pwrite(fd_, p + done, sizeof(Kv4DraftPage) - done, static_cast<off_t>(off + done));
            if (n < 0 && errno == EINTR)
                continue;
            require(n > 0, pd70::Error::Visibility);
            done += static_cast<size_t>(n);
        }
#if defined(POSIX_FADV_DONTNEED)
        if (!directIo_) {
            (void)::posix_fadvise(fd_, static_cast<off_t>(off), static_cast<off_t>(sizeof(Kv4DraftPage)),
                                  POSIX_FADV_DONTNEED);
        }
#endif
    }

    void preadPage_(Kv4DraftPage* page, uint64_t off) const
    {
        require(ioStage_ && (uintptr_t(ioStage_) % 4096u) == 0u, pd70::Error::Visibility);
        auto* p = static_cast<uint8_t*>(ioStage_);
        size_t done = 0u;
        while (done < sizeof(Kv4DraftPage)) {
            const ssize_t n = ::pread(fd_, p + done, sizeof(Kv4DraftPage) - done, static_cast<off_t>(off + done));
            if (n < 0 && errno == EINTR)
                continue;
            require(n > 0, pd70::Error::Visibility);
            done += static_cast<size_t>(n);
        }
        std::memcpy(page, ioStage_, sizeof(Kv4DraftPage));
#if defined(POSIX_FADV_DONTNEED)
        if (!directIo_) {
            (void)::posix_fadvise(fd_, static_cast<off_t>(off), static_cast<off_t>(sizeof(Kv4DraftPage)),
                                  POSIX_FADV_DONTNEED);
        }
#endif
    }

    Kv4DraftPage* acquirePage_(u32 pageIdx, bool forWrite) const
    {
        require(pageIdx < numPages_);
        if (mode_ == BackingMode::InRam) {
            auto& ptr = ramPages_[pageIdx];
            if (!ptr) {
                ptr = std::make_unique<Kv4DraftPage>();
                std::memset(ptr.get(), 0, sizeof(Kv4DraftPage));
                ++allocatedRamPages_;
            }
            return ptr.get();
        }

        // FileBacked hot LRU ring lookup (O(1) direct map).
        const int32_t existing = pageToSlot_[pageIdx];
        if (existing >= 0) {
            const u32 s = static_cast<u32>(existing);
            slotLastUse_[s] = ++lruClock_;
            if (forWrite)
                slotDirty_[s] = 1u;
            ++cacheHits_;
            return &hotRing_[s];
        }

        ++cacheMisses_;
        u32 victim = 0u;
        u64 bestUse = UINT64_MAX;
        for (u32 s = 0u; s < hotSlots_; ++s) {
            if (slotPageId_[s] < 0) {
                victim = s;
                break;
            }
            if (slotLastUse_[s] < bestUse) {
                bestUse = slotLastUse_[s];
                victim = s;
            }
        }

        if (slotPageId_[victim] >= 0) {
            const u32 oldPage = static_cast<u32>(slotPageId_[victim]);
            if (slotDirty_[victim]) {
                pwritePage_(&hotRing_[victim], static_cast<uint64_t>(oldPage) * sizeof(Kv4DraftPage));
                pageOnDisk_[oldPage] = 1u;
                ++diskWrites_;
            }
            pageToSlot_[oldPage] = -1;
            slotDirty_[victim] = 0u;
        }

        if (pageOnDisk_[pageIdx]) {
            preadPage_(&hotRing_[victim], static_cast<uint64_t>(pageIdx) * sizeof(Kv4DraftPage));
            ++diskReads_;
        } else {
            std::memset(&hotRing_[victim], 0, sizeof(Kv4DraftPage));
        }
        slotPageId_[victim] = static_cast<int32_t>(pageIdx);
        slotDirty_[victim] = forWrite ? 1u : 0u;
        slotLastUse_[victim] = ++lruClock_;
        pageToSlot_[pageIdx] = static_cast<int32_t>(victim);
        return &hotRing_[victim];
    }

public:
    PagedKv4Pool() = default;
    ~PagedKv4Pool() { close(); }
    PagedKv4Pool(const PagedKv4Pool&) = delete;
    PagedKv4Pool& operator=(const PagedKv4Pool&) = delete;

    void close()
    {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
            if (unlinkOnClose_ && !backingPath_.empty()) {
                (void)::unlink(backingPath_.c_str());
            }
        }
        if (ioStage_) {
            ::free(ioStage_);
            ioStage_ = nullptr;
        }
        backingPath_.clear();
        unlinkOnClose_ = false;
        directIo_ = false;
        ramPages_.clear();
        allocatedRamPages_ = 0u;
        hotRing_.clear();
        slotPageId_.clear();
        slotDirty_.clear();
        slotLastUse_.clear();
        pageToSlot_.clear();
        pageOnDisk_.clear();
        hotSlots_ = 0u;
        maxPos_ = 0u;
        numPages_ = 0u;
        writePtr_ = 0u;
        lruClock_ = cacheHits_ = cacheMisses_ = diskReads_ = diskWrites_ = 0u;
    }

    void initInRam(u32 maxPos = kMaxContext256K)
    {
        close();
        require(maxPos > 0u && maxPos <= kMaxContext256K);
        mode_ = BackingMode::InRam;
        maxPos_ = maxPos;
        numPages_ = (maxPos_ + kTokensPerPage - 1u) >> kPageShift;
        ramPages_.resize(numPages_);
    }

    void initFileBacked(u32 maxPos, const std::string& backingPath, u64 hotCacheBytes = kDefaultHotCacheBytes,
                        bool unlinkOnClose = true)
    {
        close();
        require(maxPos > 0u && maxPos <= kMaxContext256K && !backingPath.empty());
        int fd = -1;
        bool useDirect = false;
#if defined(O_DIRECT)
        fd = ::open(backingPath.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC | O_DIRECT, 0600);
        if (fd >= 0)
            useDirect = true;
#endif
        if (fd < 0) {
            fd = ::open(backingPath.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        }
        require(fd >= 0, pd70::Error::Visibility);
#if !defined(O_DIRECT) && defined(F_NOCACHE)
        (void)::fcntl(fd, F_NOCACHE, 1);
#endif
        void* stage = nullptr;
        if (::posix_memalign(&stage, 4096u, sizeof(Kv4DraftPage)) != 0 || !stage) {
            ::close(fd);
            if (unlinkOnClose)
                (void)::unlink(backingPath.c_str());
            throw pd70::Error::NoMemory;
        }
        mode_ = BackingMode::FileBacked;
        fd_ = fd;
        directIo_ = useDirect;
        ioStage_ = stage;
        backingPath_ = backingPath;
        unlinkOnClose_ = unlinkOnClose;
        maxPos_ = maxPos;
        numPages_ = (maxPos_ + kTokensPerPage - 1u) >> kPageShift;
        const u64 capSlots = hotCacheBytes / sizeof(Kv4DraftPage);
        hotSlots_ = static_cast<u32>(std::max<u64>(1ULL, std::min<u64>(numPages_, capSlots)));
        hotRing_.resize(hotSlots_);
        slotPageId_.assign(hotSlots_, -1);
        slotDirty_.assign(hotSlots_, 0u);
        slotLastUse_.assign(hotSlots_, 0u);
        pageToSlot_.assign(numPages_, -1);
        pageOnDisk_.assign(numPages_, 0u);
    }

    void clear() { writePtr_ = 0u; }
    void truncateTo(u32 newPos)
    {
        if (newPos < writePtr_)
            writePtr_ = newPos;
    }
    void advanceWritePtr(u32 newPos)
    {
        require(newPos <= maxPos_);
        writePtr_ = newPos;
    }

    u32 capacity() const { return maxPos_; }
    u32 size() const { return writePtr_; }
    BackingMode mode() const { return mode_; }
    u32 numPages() const { return numPages_; }
    u32 hotSlotCount() const { return hotSlots_; }
    u32 allocatedPageCount() const { return mode_ == BackingMode::InRam ? allocatedRamPages_ : hotSlots_; }
    u64 residentRamBytes() const { return static_cast<u64>(allocatedPageCount()) * sizeof(Kv4DraftPage); }
    u64 maxInRamBytes() const { return static_cast<u64>(numPages_) * sizeof(Kv4DraftPage); }
    u64 cacheHits() const { return cacheHits_; }
    u64 cacheMisses() const { return cacheMisses_; }
    u64 diskReads() const { return diskReads_; }
    u64 diskWrites() const { return diskWrites_; }
    bool directIoActive() const { return directIo_; }
    bool stagingAligned4K() const { return ioStage_ != nullptr && (uintptr_t(ioStage_) % 4096u) == 0u; }
    const RopeTable2K& rope() const { return rope_; }

    void writeRow(u32 layer, u32 pos, const uint16_t* k256, const uint16_t* v256)
    {
        require(layer < 5u && pos < maxPos_ && k256 && v256);
        Kv4DraftPage* page = acquirePage_(pos >> kPageShift, true);
        Kv4DraftRow& row = page->rows[pos & kPageMask];
        v70kv4::encodeHead128F16(k256 + 0u, row.k[layer][0]);
        v70kv4::encodeHead128F16(k256 + 128u, row.k[layer][1]);
        v70kv4::encodeHead128F16(v256 + 0u, row.v[layer][0]);
        v70kv4::encodeHead128F16(v256 + 128u, row.v[layer][1]);
    }

    void readRow(u32 layer, u32 pos, uint16_t* kOut256, uint16_t* vOut256) const
    {
        require(layer < 5u && pos < maxPos_ && kOut256 && vOut256);
        const Kv4DraftPage* page = acquirePage_(pos >> kPageShift, false);
        const Kv4DraftRow& row = page->rows[pos & kPageMask];
        v70kv4::decodeHead128SpatialF16(row.k[layer][0], kOut256 + 0u);
        v70kv4::decodeHead128SpatialF16(row.k[layer][1], kOut256 + 128u);
        v70kv4::decodeHead128SpatialF16(row.v[layer][0], vOut256 + 0u);
        v70kv4::decodeHead128SpatialF16(row.v[layer][1], vOut256 + 128u);
    }

    // Gather working set ws[0..W-1], decompress tok_kv4_46_had16 -> FP16, apply contiguous
    // NeoX RoPE [dstOffset..dstOffset+W-1], and write into emoe_df2_5l [10, 2048, 256] FP16 ring.
    // Iterates token-major so each cold page is fetched AT MOST ONCE across all 5 draft layers!
    void gatherAndRopeToRing(const u32* ws, u32 W, uint8_t* df2RingBytes, u32 dstOffset = 0u) const
    {
        require(df2RingBytes && dstOffset + W <= 2048u);
        uint16_t kRaw[256];
        for (u32 i = 0u; i < W; ++i) {
            const u32 srcPos = ws[i];
            require(srcPos < writePtr_);
            const Kv4DraftPage* page = acquirePage_(srcPos >> kPageShift, false);
            const Kv4DraftRow& row = page->rows[srcPos & kPageMask];
            const u32 dstPos = (dstOffset + i) & 2047u;
            for (u32 l = 0u; l < 5u; ++l) {
                auto* kRing = reinterpret_cast<uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 0u, dstPos));
                auto* vRing = reinterpret_cast<uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 1u, dstPos));
                v70kv4::decodeHead128SpatialF16(row.k[l][0], kRaw + 0u);
                v70kv4::decodeHead128SpatialF16(row.k[l][1], kRaw + 128u);
                rope_.applyNeoXRowF16(kRaw, kRing, dstOffset + i);
                v70kv4::decodeHead128SpatialF16(row.v[l][0], vRing + 0u);
                v70kv4::decodeHead128SpatialF16(row.v[l][1], vRing + 128u);
            }
        }
    }

    // Invert RoPE from an already-RoPEd DF2 ring slot and compress into tok_kv4_46_had16.
    void ingestFromRopedRing(const uint8_t* df2RingBytes, u32 absStart, u32 count)
    {
        require(df2RingBytes && absStart + count <= maxPos_);
        double invFreq[64];
        for (u32 d = 0u; d < 64u; ++d)
            invFreq[d] = std::pow(10000000.0, -2.0 * double(d) / 128.0);
        uint16_t kRaw[256];
        for (u32 i = 0u; i < count; ++i) {
            const u32 pos = absStart + i;
            float cs[64], sn[64];
            for (u32 d = 0u; d < 64u; ++d) {
                const double ang = double(pos) * invFreq[d];
                cs[d] = static_cast<float>(std::cos(ang));
                sn[d] = static_cast<float>(std::sin(ang));
            }
            const u32 slot = pos & 2047u;
            for (u32 l = 0u; l < 5u; ++l) {
                const auto* kIn = reinterpret_cast<const uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 0u, slot));
                const auto* vIn = reinterpret_cast<const uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 1u, slot));
                RopeTable2K::unapplyNeoXRowF16(kIn, kRaw, cs, sn);
                writeRow(l, pos, kRaw, vIn);
            }
        }
        if (absStart + count > writePtr_)
            writePtr_ = absStart + count;
    }

    // Fast table-driven inverse RoPE for Hybrid NPU-Tail: un-RoPEs count rows from ringStart
    // and encodes into tok_kv4_46_had16 at [absStart .. absStart + count - 1].
    void ingestFromRopedRingMapped(const uint8_t* df2RingBytes, u32 ringStart, u32 absStart, u32 count)
    {
        require(df2RingBytes && absStart + count <= maxPos_);
        uint16_t kRaw[256];
        for (u32 i = 0u; i < count; ++i) {
            const u32 rSlot = (ringStart + i) & 2047u;
            const u32 dstPos = absStart + i;
            for (u32 l = 0u; l < 5u; ++l) {
                const auto* kIn = reinterpret_cast<const uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 0u, rSlot));
                const auto* vIn = reinterpret_cast<const uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 1u, rSlot));
                rope_.unapplyNeoXRowF16(kIn, kRaw, rSlot);
                writeRow(l, dstPos, kRaw, vIn);
            }
        }
        if (absStart + count > writePtr_)
            writePtr_ = absStart + count;
    }
};

// ============================================================================
// 7. CPU AW4_G128 DFlash2 Context Projector for L36 Async Stage
//    Computes exact `fc -> hidden_norm -> 5L (k_proj + k_norm, v_proj)` on CPU
//    for S candidate tokens (NEON-vectorized + multi-threaded over N-tiles to
//    fit cleanly inside the ~5 ms L36..L39 + LM-Head NPU window!).
// ============================================================================
inline void gemmAw4G128TileRange(const uint8_t* wBase, u32 N, u32 K, u32 ntiBegin, u32 ntiEnd, const float* x, u32 S,
                                 float* y)
{
    constexpr u32 kChBytes = 139264u;
    const u32 ks = K / 512u;
    for (u32 nti = ntiBegin; nti < ntiEnd; ++nti) {
        for (u32 ksi = 0; ksi < ks; ++ksi) {
            const u32 spIdx = nti * ks + ksi;
            const u32 chIdx = spIdx >> 1u;
            const u32 halfIdx = spIdx & 1u;
            const uint8_t* ch = wBase + size_t(chIdx) * kChBytes;
            const uint8_t* wSp = ch + halfIdx * 65536u;
            const auto* sSp = reinterpret_cast<const uint16_t*>(ch + 131072u + halfIdx * 2048u);
            const auto* mSp = reinterpret_cast<const uint16_t*>(ch + 135168u + halfIdx * 2048u);
            for (u32 g = 0; g < 4u; ++g) {
                const u32 kBase = ksi * 512u + g * 128u;
                float xSum[16]{};
                for (u32 t = 0; t < S; ++t) {
                    const float* xt = x + size_t(t) * K + kBase;
#if defined(__aarch64__)
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (u32 kk = 0; kk < 128u; kk += 4u)
                        acc = vaddq_f32(acc, vld1q_f32(xt + kk));
                    xSum[t] = vaddvq_f32(acc);
#else
                    float s = 0.0f;
                    for (u32 kk = 0; kk < 128u; ++kk)
                        s += xt[kk];
                    xSum[t] = s;
#endif
                }
                for (u32 n = 0; n < 256u; ++n) {
                    const float sc = f16ToF32(sSp[g * 256u + n]) * (1.0f / 512.0f);
                    const float mn = f16ToF32(mSp[g * 256u + n]);
                    const uint8_t* kb0 = wSp + (g * 2u + 0u) * 8192u + n * 32u;
                    const uint8_t* kb1 = wSp + (g * 2u + 1u) * 8192u + n * 32u;
#if defined(__aarch64__)
                    // Unpack 128 signed int4 weights into FP32 once, then dot against all S tokens!
                    float w128[128];
                    const uint8x16_t maskLo = vdupq_n_u8(0x0Fu);
                    const uint8_t* kbs[2] = {kb0, kb1};
                    for (int h = 0; h < 2; ++h) {
                        for (int blk = 0; blk < 2; ++blk) {
                            const uint8x16_t raw = vld1q_u8(kbs[h] + blk * 16);
                            const int8x16_t lo = vshrq_n_s8(vreinterpretq_s8_u8(vshlq_n_u8(vandq_u8(raw, maskLo), 4)),
                                                            4);
                            const int8x16_t hi = vshrq_n_s8(vreinterpretq_s8_u8(raw), 4);
                            const int8x16x2_t iz = vzipq_s8(lo, hi);
                            const int16x8_t p0 = vmovl_s8(vget_low_s8(iz.val[0]));
                            const int16x8_t p1 = vmovl_s8(vget_high_s8(iz.val[0]));
                            const int16x8_t p2 = vmovl_s8(vget_low_s8(iz.val[1]));
                            const int16x8_t p3 = vmovl_s8(vget_high_s8(iz.val[1]));
                            float* dst = w128 + h * 64 + blk * 32;
                            vst1q_f32(dst + 0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(p0))));
                            vst1q_f32(dst + 4, vcvtq_f32_s32(vmovl_s16(vget_high_s16(p0))));
                            vst1q_f32(dst + 8, vcvtq_f32_s32(vmovl_s16(vget_low_s16(p1))));
                            vst1q_f32(dst + 12, vcvtq_f32_s32(vmovl_s16(vget_high_s16(p1))));
                            vst1q_f32(dst + 16, vcvtq_f32_s32(vmovl_s16(vget_low_s16(p2))));
                            vst1q_f32(dst + 20, vcvtq_f32_s32(vmovl_s16(vget_high_s16(p2))));
                            vst1q_f32(dst + 24, vcvtq_f32_s32(vmovl_s16(vget_low_s16(p3))));
                            vst1q_f32(dst + 28, vcvtq_f32_s32(vmovl_s16(vget_high_s16(p3))));
                        }
                    }
                    for (u32 t = 0; t < S; ++t) {
                        const float* xt = x + size_t(t) * K + kBase;
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                        for (u32 kk = 0; kk < 128u; kk += 16u) {
                            a0 = vfmaq_f32(a0, vld1q_f32(xt + kk + 0), vld1q_f32(w128 + kk + 0));
                            a1 = vfmaq_f32(a1, vld1q_f32(xt + kk + 4), vld1q_f32(w128 + kk + 4));
                            a2 = vfmaq_f32(a2, vld1q_f32(xt + kk + 8), vld1q_f32(w128 + kk + 8));
                            a3 = vfmaq_f32(a3, vld1q_f32(xt + kk + 12), vld1q_f32(w128 + kk + 12));
                        }
                        const float dot = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
                        y[size_t(t) * N + nti * 256u + n] += dot * sc + xSum[t] * mn;
                    }
#else
                    for (u32 t = 0; t < S; ++t) {
                        const float* xt = x + size_t(t) * K + kBase;
                        float dot = 0.0f;
                        for (u32 b = 0; b < 32u; ++b) {
                            const uint8_t byte0 = kb0[b];
                            const int lo0 = int(byte0 & 0x0Fu) - ((byte0 & 0x08u) ? 16 : 0);
                            const int hi0 = int((byte0 >> 4u) & 0x0Fu) - ((byte0 & 0x80u) ? 16 : 0);
                            dot += xt[2u * b] * float(lo0) + xt[2u * b + 1u] * float(hi0);
                            const uint8_t byte1 = kb1[b];
                            const int lo1 = int(byte1 & 0x0Fu) - ((byte1 & 0x08u) ? 16 : 0);
                            const int hi1 = int((byte1 >> 4u) & 0x0Fu) - ((byte1 & 0x80u) ? 16 : 0);
                            dot += xt[64u + 2u * b] * float(lo1) + xt[64u + 2u * b + 1u] * float(hi1);
                        }
                        y[size_t(t) * N + nti * 256u + n] += dot * sc + xSum[t] * mn;
                    }
#endif
                }
            }
        }
    }
}

inline void gemmAw4G128Cpu(const uint8_t* wBase, u32 N, u32 K, const float* x, u32 S, float* y)
{
    const u32 nt = N / 256u;
    std::memset(y, 0, size_t(S) * N * sizeof(float));
    if (nt >= 4u && K >= 4096u) {
        const u32 nThreads = std::min<u32>(4u, nt);
        std::vector<::cann_local_lm::qwen4::LargeStackThread> ths;
        ths.reserve(nThreads - 1u);
        for (u32 ti = 1u; ti < nThreads; ++ti) {
            const u32 b0 = (nt * ti) / nThreads;
            const u32 b1 = (nt * (ti + 1u)) / nThreads;
            ths.emplace_back([=]() { gemmAw4G128TileRange(wBase, N, K, b0, b1, x, S, y); });
        }
        gemmAw4G128TileRange(wBase, N, K, 0u, nt / nThreads, x, S, y);
        for (auto& th : ths)
            th.join();
    } else {
        gemmAw4G128TileRange(wBase, N, K, 0u, nt, x, S, y);
    }
}

inline void rmsNormInPlaceF32(float* x, u32 rows, u32 dim, const float* w, float eps = 1e-6f)
{
    for (u32 r = 0; r < rows; ++r) {
        float* row = x + size_t(r) * dim;
        double ss = 0.0;
        for (u32 i = 0; i < dim; ++i)
            ss += double(row[i]) * double(row[i]);
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / double(dim) + double(eps)));
        for (u32 i = 0; i < dim; ++i)
            row[i] = row[i] * inv * w[i];
    }
}

// Compute Pre-RoPE (K_raw, V_raw) for S candidate tokens from 5-layer taps[S][10240]
// using Package::T57 (AW4_G128) draft weights, store into PreRopeKvPool at [absStart..absStart+S-1],
// AND RoPE-write into df2RingBytes at contiguous positions [wHist..wHist+S-1]!
inline void projectTapsAndStageTailT57(const float* taps, u32 S, const uint8_t* df2Bank, const float* df2Aux,
                                       PreRopeKvPool& pool, u32 absStart, uint8_t* df2RingBytes, u32 wHist)
{
    require(taps && df2Bank && df2Aux && S >= 1u && S <= 16u && wHist + S <= 2048u);
    std::vector<float> ctxH(size_t(S) * 2048u);
    const auto fFc = draftField(Package::T57, 0u);
    gemmAw4G128Cpu(df2Bank + fFc.offset, 2048u, 10240u, taps, S, ctxH.data());
    rmsNormInPlaceF32(ctxH.data(), S, 2048u, df2Aux + 0u);

    std::vector<float> kBuf(size_t(S) * 256u), vBuf(size_t(S) * 256u);
    uint16_t kRaw16[256], vRaw16[256];
    for (u32 l = 0; l < 5u; ++l) {
        const auto fK = draftField(Package::T57, 2u + l * 9u + 2u);
        const auto fV = draftField(Package::T57, 2u + l * 9u + 3u);
        gemmAw4G128Cpu(df2Bank + fK.offset, 256u, 2048u, ctxH.data(), S, kBuf.data());
        gemmAw4G128Cpu(df2Bank + fV.offset, 256u, 2048u, ctxH.data(), S, vBuf.data());
        const float* kNormW = df2Aux + 4096u + l * 20736u + 2176u;
        rmsNormInPlaceF32(kBuf.data(), S * 2u, 128u, kNormW);

        auto* kRing = df2RingBytes ? reinterpret_cast<uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 0u, 0u)) :
                                     nullptr;
        auto* vRing = df2RingBytes ? reinterpret_cast<uint16_t*>(df2RingBytes + df2::ringOffset(2u * l + 1u, 0u)) :
                                     nullptr;
        for (u32 t = 0; t < S; ++t) {
            for (u32 i = 0; i < 256u; ++i) {
                kRaw16[i] = f32ToF16(kBuf[size_t(t) * 256u + i]);
                vRaw16[i] = f32ToF16(vBuf[size_t(t) * 256u + i]);
            }
            pool.writeRow(l, absStart + t, kRaw16, vRaw16);
            if (kRing && vRing) {
                const u32 dstPos = (wHist + t) & 2047u;
                pool.rope().applyNeoXRowF16(kRaw16, kRing + size_t(dstPos) * 256u, wHist + t);
                std::memcpy(vRing + size_t(dstPos) * 256u, vRaw16, 512u);
            }
        }
    }
    pool.advanceWritePtr(absStart + S);
}

// ============================================================================
// 8. L23 -> L36 -> L39 Async Zero-Bubble Truncate Pipeline Coordinator
// ============================================================================
class FreeLongAsyncPipeline {
    Config cfg_;
    SentenceTracker sents_;
    L23ScoreRing l23Ring_;
    PreRopeKvPool kvPool_;

    std::mutex mtx_;
    std::condition_variable cvWork_, cvDone_;
    ::cann_local_lm::qwen4::LargeStackThread worker_;
    bool stop_ = false;
    bool hasIngestJob_ = false, ingestDone_ = true;
    bool hasL23Job_ = false, l23Done_ = true;
    bool hasL36Job_ = false, l36Done_ = true;
    bool jobFailed_ = false;

    // Lazy refresh & async ingest state (B=8 K=4 RoPE translation invariance)
    bool ringSynced_ = false;
    u32 curRingLen_ = 0u;
    u32 stepsSinceRefresh_ = 0u;
    u32 logicalPoolSize_ = 0u;
    u64 refreshCount_ = 0u;
    u64 lazySkipCount_ = 0u;
    u64 asyncIngestCount_ = 0u;

    // Async ingest staging buffer (<= 10 planes * 8 rows * 256 u16 = 40 KiB, zero race with NPU)
    u32 ingestRingStart_ = 0u;
    u32 ingestAbsStart_ = 0u;
    u32 ingestKAcc_ = 0u;
    uint16_t ingestStage_[10u * 8u * 256u]{};

    // Active step payload
    u32 curAnchorPos_ = 0u;
    u32 curWHist_ = 0u;
    u32 curCandS_ = 0u;
    bool curDoRefresh_ = true;
    std::vector<float> l23ScoresBuf_;
    std::vector<Span> spansScratch_;
    std::vector<float> meanScoresScratch_;
    std::vector<u32> wsScratch_;
    const float* l36Taps_ = nullptr;
    const uint8_t* l36Df2Bank_ = nullptr;
    const float* l36Df2Aux_ = nullptr;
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

    bool runStagedIngest_()
    {
        const u32 count = ingestKAcc_;
        if (!count)
            return true;
        const u32 ringStart = ingestRingStart_;
        const u32 absStart = ingestAbsStart_;
        if (absStart + count > kvPool_.capacity())
            return false;
        const auto& rope = kvPool_.rope();
        uint16_t kRaw[256];
        for (u32 i = 0u; i < count; ++i) {
            const u32 rSlot = (ringStart + i) & 2047u;
            const u32 dstPos = absStart + i;
            for (u32 l = 0u; l < 5u; ++l) {
                const uint16_t* kIn = ingestStage_ + size_t((2u * l + 0u) * 8u + i) * 256u;
                const uint16_t* vIn = ingestStage_ + size_t((2u * l + 1u) * 8u + i) * 256u;
                rope.unapplyNeoXRowF16(kIn, kRaw, rSlot);
                kvPool_.writeRow(l, dstPos, kRaw, vIn);
            }
        }
        if (absStart + count > kvPool_.size())
            kvPool_.advanceWritePtr(absStart + count);
        ++asyncIngestCount_;
        return true;
    }

    void workerLoop()
    {
#if defined(__OHOS__) && defined(__aarch64__)
        // Pin FreeLong async worker to Mid core CPU 8 (100% disjoint from CpuMoePool Big cores
        // {19,18,17,16,15,13,12,10}, targetExec {14,4}, pleThread_ {11}, and Ki-DLV IO {0..3,10,12}).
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
            bool doIngest = false, doL23 = false, doL36 = false;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cvWork_.wait(lk, [&] { return stop_ || hasIngestJob_ || hasL23Job_ || hasL36Job_; });
                if (stop_)
                    return;
                // Strictly order async ingest BEFORE any L23 gather so kvPool_ contains all accepted rows!
                if (hasIngestJob_) {
                    hasIngestJob_ = false;
                    doIngest = true;
                } else if (hasL23Job_) {
                    hasL23Job_ = false;
                    doL23 = true;
                } else if (hasL36Job_) {
                    hasL36Job_ = false;
                    doL36 = true;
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
                    l23Ring_.push(curAnchorPos_, l23ScoresBuf_.data(), u32(l23ScoresBuf_.size()));
                    if (curDoRefresh_) {
                        l23Ring_.computeMeanBlockScores(curAnchorPos_, meanScoresScratch_);
                        sents_.collectSpans(curAnchorPos_, spansScratch_);
                        // Reserve S candidate slots + K-1 lazy steps so [0..W_hist+K*S-1] fits inside 2048 - blockSize
                        Config histCfg = cfg_;
                        const u32 reserve = cfg_.blockSize + curCandS_ + lazyHeadroom_();
                        const u32 swAvail = (reserve < 2048u) ? (2048u - reserve) : 2000u;
                        histCfg.budget = std::min(cfg_.budget, swAvail);
                        buildWorkingSetFromBlockScores(meanScoresScratch_.data(), u32(meanScoresScratch_.size()),
                                                       spansScratch_, curAnchorPos_, histCfg, wsScratch_);
                        curWHist_ = u32(wsScratch_.size());
                        if (curDf2Ring_ && curWHist_ > 0u) {
                            kvPool_.gatherAndRopeToRing(wsScratch_.data(), curWHist_, curDf2Ring_, 0u);
                            if (!flushActiveRing_(curDf2Ring_, 0u, curWHist_))
                                ok = false;
                        }
                        curRingLen_ = curWHist_;
                        ringSynced_ = true;
                        stepsSinceRefresh_ = 1u;
                        ++refreshCount_;
                    } else {
                        // K=4 lazy skip: ring already holds valid contiguous RoPE'd [0..curRingLen_-1];
                        // NPU RunUpdateCtx appends E new tokens directly at curRingLen_ -> 0 gather, 0 RoPE, 0 flush!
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
            if (doL36) {
                bool ok = true;
                try {
                    projectTapsAndStageTailT57(l36Taps_, curCandS_, l36Df2Bank_, l36Df2Aux_, kvPool_, curAnchorPos_,
                                               curDf2Ring_, curWHist_);
                    if (curDf2Ring_) {
                        if (!flushActiveRing_(curDf2Ring_, curWHist_, curCandS_))
                            ok = false;
                    }
                } catch (...) {
                    ok = false;
                }
                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    if (!ok)
                        jobFailed_ = true;
                    l36Done_ = true;
                }
                cvDone_.notify_all();
            }
        }
    }

public:
    FreeLongAsyncPipeline() = default;
    ~FreeLongAsyncPipeline() { shutdown(); }
    FreeLongAsyncPipeline(const FreeLongAsyncPipeline&) = delete;

    void start(const Config& cfg, u32 maxPos, std::function<bool(void*, u64)> flushCb = nullptr,
               std::function<std::string_view(u32)> vocabCb = nullptr)
    {
        shutdown();
        cfg_ = cfg;
        sents_.reset(cfg.maxSentLen);
        sents_.reserve(maxPos);
        l23Ring_.reset(cfg.qWindow);
        kvPool_.init(maxPos);
        flushRing_ = std::move(flushCb);
        vocabLookup_ = std::move(vocabCb);
        stop_ = false;
        hasIngestJob_ = hasL23Job_ = hasL36Job_ = false;
        ingestDone_ = l23Done_ = l36Done_ = true;
        jobFailed_ = false;
        ringSynced_ = false;
        curRingLen_ = 0u;
        stepsSinceRefresh_ = 0u;
        logicalPoolSize_ = 0u;
        refreshCount_ = lazySkipCount_ = asyncIngestCount_ = 0u;
        worker_ = ::cann_local_lm::qwen4::LargeStackThread([this] { workerLoop(); });
    }

    bool drainIngest()
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return ingestDone_; });
        return !jobFailed_;
    }

    u32 logicalPoolSize() const { return std::max(kvPool_.size(), logicalPoolSize_); }

    u64 refreshCount() const { return refreshCount_; }
    u64 lazySkipCount() const { return lazySkipCount_; }
    u64 asyncIngestCount() const { return asyncIngestCount_; }
    u32 curRingLen() const { return curRingLen_; }

    // Build initial FreeLong working set right after Prefill (before the very first draft step)
    // and return the contiguous KV length W <= budget written to df2Ring[0..W-1].
    u32 prepareInitialWorkingSet(u32 promptLen, uint8_t* df2Ring)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return ingestDone_ && l23Done_ && l36Done_; });
        l23Ring_.computeMeanBlockScores(promptLen, meanScoresScratch_);
        sents_.collectSpans(promptLen, spansScratch_);
        Config initCfg = cfg_;
        const u32 reserve = cfg_.blockSize + lazyHeadroom_();
        const u32 swAvail = (reserve < 2048u) ? (2048u - reserve) : 2000u;
        initCfg.budget = std::min(cfg_.budget, swAvail);
        buildWorkingSetFromBlockScores(meanScoresScratch_.data(), u32(meanScoresScratch_.size()), spansScratch_,
                                       promptLen, initCfg, wsScratch_);
        const u32 W = u32(wsScratch_.size());
        curWHist_ = W;
        curRingLen_ = W;
        ringSynced_ = (df2Ring != nullptr && W > 0u);
        stepsSinceRefresh_ = 1u;
        logicalPoolSize_ = std::max(logicalPoolSize_, kvPool_.size());
        if (df2Ring && W > 0u) {
            kvPool_.gatherAndRopeToRing(wsScratch_.data(), W, df2Ring, 0u);
            (void)flushActiveRing_(df2Ring, 0u, W);
            ++refreshCount_;
        }
        return W;
    }

    void recordCommittedTokens(const u32* toks, u32 count)
    {
        for (u32 i = 0; i < count; ++i) {
            std::string_view sv = vocabLookup_ ? vocabLookup_(toks[i]) : std::string_view{};
            sents_.appendTokenText(sv.data(), sv.size());
        }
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

    SentenceTracker& sentences() { return sents_; }
    L23ScoreRing& scoreRing() { return l23Ring_; }
    PreRopeKvPool& kvPool() { return kvPool_; }
    const Config& config() const { return cfg_; }
    u32 lastWHist() const { return curWHist_; }

    // Stage 1 (after L23): launch async FreeLong working-set select + historical 2K gather + RoPE [0..W_hist-1]
    // (or K=4 lazy skip when ring already holds valid contiguous RoPE'd history with headroom).
    void submitL23(u32 anchorPos, u32 candS, const float* l23Scores, u32 nBlocks, uint8_t* df2Ring)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return l23Done_ && l36Done_; });
        curAnchorPos_ = anchorPos;
        curCandS_ = candS;
        curDf2Ring_ = df2Ring;
        curDoRefresh_ = !ringSynced_ || cfg_.refreshInterval <= 1u || stepsSinceRefresh_ >= cfg_.refreshInterval ||
                        (curRingLen_ + candS + cfg_.blockSize > 2048u);
        l23ScoresBuf_.assign(l23Scores, l23Scores + nBlocks);
        l23Done_ = false;
        hasL23Job_ = true;
        cvWork_.notify_one();
    }

    // Stage 2 (after L36): launch async candidate tokens fc + k/v_proj + RoPE [W_hist..W_hist+S-1]
    void submitL36(const float* taps, const uint8_t* df2Bank, const float* df2Aux)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return l23Done_; });
        l36Taps_ = taps;
        l36Df2Bank_ = df2Bank;
        l36Df2Aux_ = df2Aux;
        l36Done_ = false;
        hasL36Job_ = true;
        cvWork_.notify_one();
    }

    // Hybrid NPU-Tail Stage 2 (after L39 verify): wait for L23 gather+RoPE+flush (or 0.00 ms lazy skip!)
    // and return wHist for NPU RunUpdateCtx!
    bool finishL23Gather(u32& outWHist)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return l23Done_; });
        if (jobFailed_)
            return false;
        outWHist = curWHist_;
        return true;
    }

    // Hybrid NPU-Tail Stage 3 (async): stage <= 40 KiB accepted rows (~2 us) and run NEON un-RoPE
    // asynchronously on dedicated CPU 8 during the NEXT step's L0..L22 (strictly before next L23)!
    void submitIngest(const uint8_t* df2RingBytes, u32 ringStart, u32 absStart, u32 kAcc)
    {
        if (!df2RingBytes || !kAcc || kAcc > 8u)
            return;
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
        ingestAbsStart_ = absStart;
        ingestKAcc_ = kAcc;
        curRingLen_ = ringStart + kAcc;
        logicalPoolSize_ = std::max(logicalPoolSize_, absStart + kAcc);
        ingestDone_ = false;
        hasIngestJob_ = true;
        cvWork_.notify_one();
    }

    // Synchronous direct wrapper (bounded CFG, zero condition-variable wait).
    void ingestAcceptedTailFromRing(const uint8_t* df2RingBytes, u32 ringStart, u32 absStart, u32 kAcc)
    {
        if (!df2RingBytes || !kAcc)
            return;
        kvPool_.ingestFromRopedRingMapped(df2RingBytes, ringStart, absStart, kAcc);
        curRingLen_ = ringStart + kAcc;
        logicalPoolSize_ = std::max(logicalPoolSize_, kvPool_.size());
    }

    // Legacy Stage 3 (after L36 CPU GEMM): O(1) pointer truncate!
    bool finishL39Truncate(u32 kAcc, u32& outKvLen)
    {
        std::unique_lock<std::mutex> lk(mtx_);
        cvDone_.wait(lk, [&] { return ingestDone_ && l23Done_ && l36Done_; });
        if (jobFailed_ || kAcc == 0u || kAcc > curCandS_)
            return false;
        kvPool_.truncateTo(curAnchorPos_ + kAcc);
        logicalPoolSize_ = kvPool_.size();
        curRingLen_ = curWHist_ + kAcc;
        outKvLen = curRingLen_;
        return true;
    }
};

} // namespace dec70::freelong
