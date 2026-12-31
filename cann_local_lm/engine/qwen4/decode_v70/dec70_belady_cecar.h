#pragma once
#include "dec70_private_abi.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace dec70::cache {

using pd70::require;
using pd70::u32;
using pd70::u64;

// ============================================================================
// 1. Speculative Lookahead Belady (W=8/16) + LRFU Tie-Breaker (Issue #13 P1)
//    Exact 100% match to edgemoe-low-io/cache_aware/phase3_belady_eval.py.
//    Zero accuracy loss: eviction NEVER alters Top-8 routing selection.
// ============================================================================
struct BeladyConfig {
    u32 cap = 32u;       // Expert cache slots per layer (e.g., 24, 32, or 192..224 Ki-DLV)
    u32 window = 16u;    // Speculative lookahead window W in {0(LRFU), 8, 16}
    float decay = 0.85f; // LRFU exponential decay factor
};

struct CacheTelemetry {
    u64 decodeTokens = 0u;
    u64 totalActiveExperts = 0u;
    u64 totalMisses = 0u;
    u64 breakerTrips = 0u;
    u64 cecarApplied = 0u;
    u64 top3ProtectedOk = 0u;

    double missPerTok(u32 nLayers = 40u) const
    {
        if (!decodeTokens)
            return 0.0;
        return (double(totalMisses) / double(decodeTokens)) * double(nLayers);
    }
    double hitRatePct() const
    {
        if (!totalActiveExperts)
            return 100.0;
        return 100.0 * (1.0 - double(totalMisses) / double(totalActiveExperts));
    }
    // W3G128 routed expert size = 1,277,952 B = 1.21875 MiB (or 1.25 MiB nominal)
    double w3MibPerTok(u32 nLayers = 40u, double expertMib = 1.21875) const { return missPerTok(nLayers) * expertMib; }
};

class BeladyExpertCache {
    BeladyConfig cfg_;
    bool inCache_[256]{};
    float heat_[256]{};
    u32 cSize_ = 0u;

public:
    explicit BeladyExpertCache(const BeladyConfig& cfg = {}) { reset(cfg); }

    void reset(const BeladyConfig& cfg)
    {
        require(cfg.cap >= 8u && cfg.cap <= 256u);
        cfg_ = cfg;
        std::memset(inCache_, 0, sizeof(inCache_));
        std::memset(heat_, 0, sizeof(heat_));
        cSize_ = 0u;
    }

    const BeladyConfig& config() const { return cfg_; }
    bool isResident(u32 e) const { return e < 256u && inCache_[e]; }
    float heat(u32 e) const { return e < 256u ? heat_[e] : 0.0f; }
    u32 residentCount() const { return cSize_; }

    // Choose victim among resident experts not in `protectedMask`, using:
    //   1) Furthest next use inside future[0..nFuture-1] (distance 1..W, or W+1 if unused)
    //   2) Tie-breaker: lowest LRFU heat (smallest heat[c]).
    u32 pickVictim(const bool protectedMask[256], const u32 (*futureTop8)[8], u32 nFuture) const
    {
        const u32 effW = std::min(cfg_.window, nFuture);
        u32 nextUse[256];
        for (u32 e = 0; e < 256u; ++e)
            nextUse[e] = effW + 1u;
        if (futureTop8 && effW > 0u) {
            for (u32 f = 0; f < effW; ++f) {
                const u32 dist = f + 1u;
                for (u32 k = 0; k < 8u; ++k) {
                    const u32 fe = futureTop8[f][k];
                    if (fe < 256u && nextUse[fe] > dist)
                        nextUse[fe] = dist;
                }
            }
        }

        u32 best = 256u;
        for (int pass = 0; pass < 2 && best == 256u; ++pass) {
            for (u32 c = 0; c < 256u; ++c) {
                if (!inCache_[c])
                    continue;
                if (pass == 0 && protectedMask[c])
                    continue;
                if (best == 256u || nextUse[c] > nextUse[best] ||
                    (nextUse[c] == nextUse[best] && heat_[c] < heat_[best])) {
                    best = c;
                }
            }
        }
        require(best < 256u);
        return best;
    }

    // Update cache for one token step `selTop8[0..7]` with optional lookahead `futureTop8[0..nFuture-1]`.
    // Returns number of cache misses (0..8) for this token.
    u32 step(const u32 selTop8[8], const u32 (*futureTop8)[8] = nullptr, u32 nFuture = 0u, bool countMetrics = true,
             CacheTelemetry* tel = nullptr)
    {
        for (u32 e = 0; e < 256u; ++e)
            heat_[e] *= cfg_.decay;
        bool curSet[256]{};
        u32 uniqCur[8]{}, nUniq = 0u;
        for (u32 k = 0; k < 8u; ++k) {
            const u32 e = selTop8[k];
            require(e < 256u);
            if (!curSet[e]) {
                curSet[e] = true;
                uniqCur[nUniq++] = e;
                heat_[e] += 1.0f;
            }
        }

        u32 misses = 0u;
        for (u32 i = 0; i < nUniq; ++i) {
            const u32 e = uniqCur[i];
            if (!inCache_[e]) {
                ++misses;
                if (cSize_ >= cfg_.cap) {
                    const u32 victim = pickVictim(curSet, futureTop8, nFuture);
                    inCache_[victim] = false;
                    --cSize_;
                }
                inCache_[e] = true;
                ++cSize_;
            }
        }
        if (countMetrics && tel) {
            ++tel->decodeTokens;
            tel->totalActiveExperts += nUniq;
            tel->totalMisses += misses;
        }
        return misses;
    }
};

// ============================================================================
// 2. Optional CECAR-margin (m045_p3) Cache-Aware Router (Issue #13 P1)
//    Exact match to edgemoe-low-io/cache_aware/phase0_cecar_eval.py:
//      - B in {24, 32}, alpha = 0.45, protect_top_m = 3,
//        breaker_min_overlap = 2, decay = 0.85, decoupled = true.
// ============================================================================
struct CecarConfig {
    bool enabled = false;       // Explicit opt-in for tight-bandwidth tiers
    u32 cap = 32u;              // B in {24, 32}
    float alpha = 0.45f;        // Margin-scaled cache bias strength (m045)
    u32 protectTopM = 3u;       // Lock native Top-3 unconditionally (p3)
    u32 breakerMinOverlap = 2u; // If raw Top-8 overlap with cache <= 2 -> fallback native Top-8
    float decay = 0.85f;        // LRFU heat decay
    bool decoupled = true;      // True => routing weights from unbiased softmax(z)
    u32 beladyWindow = 16u;     // Combine seamlessly with Belady W=8/16 eviction!
};

struct CecarDecision {
    u32 selected[8]{};
    float weights[8]{};
    u32 rawTop8[8]{};
    u32 cacheOverlap = 0u;
    bool breakerTripped = false;
    bool appliedBias = false;
};

class CecarMarginRouter {
    CecarConfig cfg_;
    BeladyExpertCache cache_;
    CacheTelemetry tel_{};

    static void topK256(const float* z, u32 K, u32* outIdx, float* outVal)
    {
        for (u32 k = 0; k < K; ++k) {
            outIdx[k] = 0u;
            outVal[k] = -1e38f;
        }
        for (u32 e = 0; e < 256u; ++e) {
            const float v = z[e];
            if (v <= outVal[K - 1u])
                continue;
            u32 pos = K - 1u;
            while (pos > 0u && v > outVal[pos - 1u]) {
                outVal[pos] = outVal[pos - 1u];
                outIdx[pos] = outIdx[pos - 1u];
                --pos;
            }
            outVal[pos] = v;
            outIdx[pos] = e;
        }
    }

    static void softmax256(const float* z, float outProbs[256])
    {
        float mx = z[0];
        for (u32 e = 1; e < 256u; ++e)
            if (z[e] > mx)
                mx = z[e];
        double sum = 0.0;
        for (u32 e = 0; e < 256u; ++e) {
            const float p = static_cast<float>(std::exp(double(z[e] - mx)));
            outProbs[e] = p;
            sum += double(p);
        }
        const float inv = static_cast<float>(1.0 / (sum > 1e-30 ? sum : 1e-30));
        for (u32 e = 0; e < 256u; ++e)
            outProbs[e] *= inv;
    }

public:
    explicit CecarMarginRouter(const CecarConfig& cfg = {}) { reset(cfg); }

    void reset(const CecarConfig& cfg)
    {
        cfg_ = cfg;
        cache_.reset({cfg.cap, cfg.beladyWindow, cfg.decay});
        tel_ = {};
    }

    const CecarConfig& config() const { return cfg_; }
    const BeladyExpertCache& cache() const { return cache_; }
    const CacheTelemetry& telemetry() const { return tel_; }

    // Warm up cache during prompt ingestion (NOT counted in decode telemetry!).
    void warmupStep(const u32 top8[8]) { cache_.step(top8, nullptr, 0u, /*countMetrics=*/false, nullptr); }

    // Route one decode token from raw router logits z[256], optionally using
    // future speculative lookahead `futureTop8[0..nFuture-1]` for Belady eviction.
    CecarDecision routeAndStep(const float z[256], const u32 (*futureTop8)[8] = nullptr, u32 nFuture = 0u)
    {
        CecarDecision dec{};
        float rawTopZ[8]{};
        topK256(z, 8u, dec.rawTop8, rawTopZ);

        float rawProbs[256]{};
        softmax256(z, rawProbs);

        u32 overlap = 0u;
        for (u32 k = 0; k < 8u; ++k)
            if (cache_.isResident(dec.rawTop8[k]))
                ++overlap;
        dec.cacheOverlap = overlap;

        if (!cfg_.enabled || cfg_.alpha <= 0.0f) {
            std::memcpy(dec.selected, dec.rawTop8, sizeof(dec.selected));
            for (u32 k = 0; k < 8u; ++k)
                dec.weights[k] = rawProbs[dec.selected[k]];
        } else if (cfg_.breakerMinOverlap > 0u && overlap <= cfg_.breakerMinOverlap) {
            // Circuit breaker: fallback to exact native Top-8!
            dec.breakerTripped = true;
            ++tel_.breakerTrips;
            std::memcpy(dec.selected, dec.rawTop8, sizeof(dec.selected));
            for (u32 k = 0; k < 8u; ++k)
                dec.weights[k] = rawProbs[dec.selected[k]];
        } else {
            dec.appliedBias = true;
            ++tel_.cecarApplied;
            float maxHeat = 1e-6f;
            for (u32 e = 0; e < 256u; ++e) {
                if (cache_.isResident(e) && cache_.heat(e) > maxHeat)
                    maxHeat = cache_.heat(e);
            }
            const float rawMargin = rawTopZ[0] - rawTopZ[7];
            const float scale = std::max(0.1f, std::min(4.0f, rawMargin));
            float zBiased[256];
            for (u32 e = 0; e < 256u; ++e) {
                const float deltaE = cache_.isResident(e) ? (cache_.heat(e) / maxHeat) : 0.0f;
                zBiased[e] = z[e] + cfg_.alpha * scale * deltaE;
            }
            const u32 m = std::min(cfg_.protectTopM, 8u);
            if (m > 0u) {
                float zRem[256];
                std::memcpy(zRem, zBiased, sizeof(zRem));
                for (u32 k = 0; k < m; ++k) {
                    dec.selected[k] = dec.rawTop8[k];
                    zRem[dec.rawTop8[k]] = -1e38f;
                }
                u32 restIdx[8]{};
                float restVal[8]{};
                if (m < 8u)
                    topK256(zRem, 8u - m, restIdx, restVal);
                for (u32 k = m; k < 8u; ++k)
                    dec.selected[k] = restIdx[k - m];
                ++tel_.top3ProtectedOk;
            } else {
                float bVal[8]{};
                topK256(zBiased, 8u, dec.selected, bVal);
            }

            if (cfg_.decoupled) {
                for (u32 k = 0; k < 8u; ++k)
                    dec.weights[k] = rawProbs[dec.selected[k]];
            } else {
                float bProbs[256]{};
                softmax256(zBiased, bProbs);
                for (u32 k = 0; k < 8u; ++k)
                    dec.weights[k] = bProbs[dec.selected[k]];
            }
        }

        // Renormalize top-k weights (norm_topk_prob = true)
        float wSum = 0.0f;
        for (u32 k = 0; k < 8u; ++k)
            wSum += dec.weights[k];
        const float invW = 1.0f / (wSum > 1e-9f ? wSum : 1e-9f);
        for (u32 k = 0; k < 8u; ++k)
            dec.weights[k] *= invW;

        cache_.step(dec.selected, futureTop8, nFuture, /*countMetrics=*/true, &tel_);
        return dec;
    }
};

// ============================================================================
// 3. Direct Ki-DLV PlannerLayer Speculative Lookahead Belady Victim Picker
//    Drops into dec70_route.h without changing canonical PlannerLayer wire ABI.
//    Prefers unseeded/invalidated overlay slots (p.slot[s] < 0) before evicting
//    any live resident expert.
// ============================================================================
inline u32 pickKiDlvBeladyVictim(const pd70::PlannerLayer& p, const bool* protectedSlot, u32 C,
                                 const u32 (*futureTop8)[8], u32 nFuture, u32 window = 8u)
{
    const u32 effW = std::min(window, nFuture);
    u32 nextUse[256];
    for (u32 e = 0; e < 256u; ++e)
        nextUse[e] = effW + 1u;
    if (futureTop8 && effW > 0u) {
        for (u32 f = 0; f < effW; ++f) {
            const u32 dist = f + 1u;
            for (u32 k = 0; k < 8u; ++k) {
                const u32 fe = futureTop8[f][k];
                if (fe < 256u && nextUse[fe] > dist)
                    nextUse[fe] = dist;
            }
        }
    }
    u32 best = C;
    for (u32 s = 0; s < C; ++s) {
        if (protectedSlot[s] || (p.pins[s / 32u] & (1u << (s % 32u))))
            continue;
        if (p.slot[s] < 0)
            return s; // Prefer invalidated/unseeded overlay slot first!
        const u32 e = static_cast<u32>(p.slot[s]);
        require(e < 256u, pd70::Error::Stale);
        if (best == C) {
            best = s;
            continue;
        }
        const u32 eb = static_cast<u32>(p.slot[best]);
        if (nextUse[e] > nextUse[eb] ||
            (nextUse[e] == nextUse[eb] &&
             (p.scores[e] < p.scores[eb] || (p.scores[e] == p.scores[eb] && p.ages[s] < p.ages[best])))) {
            best = s;
        }
    }
    require(best < C, pd70::Error::Stale);
    return best;
}

// Optional CECAR-margin (m045_p3) scoring over a live Ki-DLV PlannerLayer
// (supports C in [128..224] including unseeded overlay slots).
inline void applyCecarScoreBias(const pd70::PlannerLayer& p, const float z[256], const CecarConfig& cfg,
                                float outBiased[256], u32 rawTop8[8], u32& outOverlap, bool& outTripped)
{
    float rawTopZ[8]{};
    for (u32 k = 0; k < 8u; ++k) {
        rawTop8[k] = 0u;
        rawTopZ[k] = -1e38f;
    }
    for (u32 e = 0; e < 256u; ++e) {
        const float v = z[e];
        if (v <= rawTopZ[7])
            continue;
        u32 pos = 7u;
        while (pos > 0u && v > rawTopZ[pos - 1u]) {
            rawTopZ[pos] = rawTopZ[pos - 1u];
            rawTop8[pos] = rawTop8[pos - 1u];
            --pos;
        }
        rawTopZ[pos] = v;
        rawTop8[pos] = e;
    }
    u32 overlap = 0u;
    for (u32 k = 0; k < 8u; ++k) {
        if (p.inverse[rawTop8[k]] >= 0)
            ++overlap;
    }
    outOverlap = overlap;
    outTripped = false;
    if (!cfg.enabled || cfg.alpha <= 0.0f) {
        std::memcpy(outBiased, z, 256u * sizeof(float));
        return;
    }
    if (cfg.breakerMinOverlap > 0u && overlap <= cfg.breakerMinOverlap) {
        outTripped = true;
        std::memcpy(outBiased, z, 256u * sizeof(float));
        return;
    }
    float maxHeat = 1e-6f;
    for (u32 e = 0; e < 256u; ++e) {
        if (p.inverse[e] >= 0 && p.scores[e] > maxHeat)
            maxHeat = p.scores[e];
    }
    const float rawMargin = rawTopZ[0] - rawTopZ[7];
    const float scale = std::max(0.1f, std::min(4.0f, rawMargin));
    for (u32 e = 0; e < 256u; ++e) {
        const float deltaE = (p.inverse[e] >= 0) ? (p.scores[e] / maxHeat) : 0.0f;
        outBiased[e] = z[e] + cfg.alpha * scale * deltaE;
    }
    const u32 m = std::min(cfg.protectTopM, 8u);
    for (u32 k = 0; k < m; ++k) {
        outBiased[rawTop8[k]] = rawTopZ[0] + cfg.alpha * scale + float(m - k);
    }
}

} // namespace dec70::cache
