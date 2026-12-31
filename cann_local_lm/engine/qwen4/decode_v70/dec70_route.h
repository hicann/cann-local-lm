#pragma once
#include "dec70_belady_cecar.h"
#include "dec70_runner_w24_kidlv.h"
#include <cmath>

namespace dec70 {
// Policy v3, wide window, WK2, STRATA_MASS, RES+renorm (eta=1).
// One planner owner, one pass per layer. A replacement is usable only on
// the next pass after the responder has drained its entire feedback set.
struct DecodeRoute {
    static constexpr u32 kOpSingle = 13u;
    static constexpr u32 kOpBatch = 14u;
    static constexpr u32 kNumExperts = 256u;
    static constexpr u32 kMaxSlots = 224u;
    static constexpr u32 kGlobalBudget = 120u;
    static constexpr float kPrefetchMinVal = 0.07f;
    static constexpr float kStrataDecay = 0.70f;
    static constexpr float kRowDecay = 0.8f;

private:
    template <u32 N>
    static void selectTopN(const float* row, float (&top)[N], u32 (&ids)[N])
    {
        for (u32 i = 0; i < N; ++i) {
            top[i] = -INFINITY;
            ids[i] = 0u;
        }
        for (u32 e = 0; e < kNumExperts; ++e) {
            require(std::isfinite(row[e]));
            if (row[e] <= top[N - 1u])
                continue;
            u32 k = N - 1u;
            while (k && row[e] > top[k - 1u]) {
                top[k] = top[k - 1u];
                ids[k] = ids[k - 1u];
                --k;
            }
            top[k] = row[e];
            ids[k] = e;
        }
    }
    static u32 pickVictim(const PlannerLayer& p, const bool* protectedSlot, u32 C, const u32 (*futureTop8)[8],
                          u32 nFuture, u32 beladyWindow)
    {
        return (futureTop8 && nFuture && beladyWindow) ?
                   cache::pickKiDlvBeladyVictim(p, protectedSlot, C, futureTop8, nFuture, beladyWindow) :
                   victim(p, protectedSlot, C);
    }

public:
    struct Replacement {
        u32 slot, expert;
    };
    Replacement next[4]{};
    u32 count = 0, cacheHits = 0, totalLookups = 0;
    static float expdiff(float x, float max) { return float(std::exp(double(x - max))); }
    static u32 victim(const PlannerLayer& p, const bool* protectedSlot, u32 C)
    {
        u32 best = C;
        for (u32 s = 0; s < C; ++s) {
            if (protectedSlot[s] || (p.pins[s / 32] & (1u << (s % 32))))
                continue;
            if (p.slot[s] < 0)
                return s; // Prefer invalidated/unseeded overlay slot first.
            if (best == C || p.scores[p.slot[s]] < p.scores[p.slot[best]] ||
                (p.scores[p.slot[s]] == p.scores[p.slot[best]] && p.ages[s] < p.ages[best]))
                best = s;
        }
        require(best < C, Error::Stale);
        return best;
    }
    static void replace(PlannerLayer& p, u32 s, u32 e)
    {
        require(e < kNumExperts && p.inverse[e] == -1);
        if (p.slot[s] >= 0) {
            require(u32(p.slot[s]) < kNumExperts && p.inverse[p.slot[s]] == int(s));
            p.inverse[p.slot[s]] = -1;
        }
        p.inverse[e] = int32_t(s);
        p.slot[s] = int32_t(e);
        ++p.slotGen[s];
        ++p.generation;
        p.ages[s] = p.epoch;
    }
    static void account(PlannerLayer& p, const u32* mass)
    {
        for (u32 e = 0; e < kNumExperts; ++e) {
            p.scores[e] += float(mass[e]) / 65536.f;
            if (!(p.strataPasses % 4))
                p.scores[e] *= kStrataDecay;
        }
    }
    void decide(PlannerLayer& p, u32 C, Control tx, const float* scores, u32 rows, u32 tentative, bool hold,
                u32& budget, Route& out, bool w3Offload = false)
    {
        decideWithBelady(p, C, tx, scores, rows, tentative, hold, budget, out, nullptr, 0u, 0u, w3Offload);
    }

    // Issue #13 P1: Speculative lookahead Belady eviction (W=8/16) over Ki-DLV PlannerLayer.
    // Zero accuracy loss: only replaces victim selection when future speculative routes are provided.
    void decideWithBelady(PlannerLayer& p, u32 C, Control tx, const float* scores, u32 rows, u32 tentative, bool hold,
                          u32& budget, Route& out, const u32 (*futureTop8)[8], u32 nFuture, u32 beladyWindow = 8u,
                          bool w3Offload = false)
    {
        const bool single = tx.op == kOpSingle;
        require(capacityFor(Board::W24, C, w3Offload) && tx.layer < 40 && rows && rows <= 8 && tentative < rows &&
                (single ? rows == 1 : tx.op == kOpBatch) && scores && !p.pending && !p.quarantined && !p.inflight);
        count = 0;
        cacheHits = 0;
        totalLookups = 0;
        out = {};
        out.exactRow0 = true;
        if (!tx.layer)
            budget = kGlobalBudget;
        // The unfinished eight-position pin set survives only through the
        // exact prefix S1. It is not a permanent restriction on D victims.
        if (!single || tx.pos % 8 == 0)
            memset(p.pins, 0, sizeof(p.pins));
        ++p.epoch;
        ++p.strataPasses;
        u32 mass[kNumExperts]{};
        float value[kNumExperts]{}, decay = 1;
        bool protect[kMaxSlots]{}, warm[kNumExperts]{};
        for (u32 t = 0; t < rows; ++t) {
            const auto* row = scores + t * kNumExperts;
            float top[8];
            u32 ids[8];
            selectTopN(row, top, ids);
            float prob[8], sum = 0, normalizer = 1;
            if (single) {
                // Preserve route_step's two rounding points. The fast batch
                // policy deliberately uses only a top-eight softmax.
                double total = 0;
                for (u32 e = 0; e < kNumExperts; ++e)
                    total += expdiff(row[e], top[0]);
                normalizer = float(1.0 / total);
            }
            for (u32 k = 0; k < 8; ++k) {
                prob[k] = expdiff(top[k], top[0]) * normalizer;
                sum += prob[k];
            }
            const bool draft = t > tentative && (!hold || tentative > 0);
            bool used[kNumExperts]{};
            u32 selected[8];
            bool changed = false;
            for (u32 k = 0; k < 8; ++k) {
                const u32 e = ids[k];
                prob[k] = single ? prob[k] / sum : prob[k] * (1.f / sum);
                mass[e] += u32(std::floor(prob[k] * 65536.f + 0.5f));
                const int s = p.inverse[e];
                ++totalLookups;
                if (s >= 0) {
                    require(u32(s) < C && p.slot[s] == int(e));
                    ++cacheHits;
                    protect[s] = true;
                    p.ages[s] = p.epoch;
                } else {
                    if (!t && !single)
                        out.exactRow0 = false;
                    value[e] += decay * prob[k];
                }
                if (single || (s >= 0 && (!draft || k < 2 || warm[e]))) {
                    selected[k] = e;
                    used[e] = true;
                } else {
                    selected[k] = kNumExperts;
                    changed = true;
                }
            }
            if (single) {
                // The accepted list consumes a second epoch even on all hits.
                account(p, mass);
                ++p.epoch;
            }
            if (t)
                decay *= kRowDecay;
            float kept = 0, weights[8];
            for (u32 k = 0; k < 8; ++k) {
                u32 e = selected[k];
                if (single && p.inverse[e] < 0) {
                    const auto dst = pickVictim(p, protect, C, futureTop8, nFuture, beladyWindow);
                    replace(p, dst, e);
                    protect[dst] = true;
                }
                for (int restricted = draft; e == kNumExperts && restricted >= 0; --restricted) {
                    for (u32 j = 0; j < kNumExperts; ++j)
                        if (p.inverse[j] >= 0 && !used[j] && (!restricted || warm[j]) &&
                            (e == kNumExperts || row[j] > row[e]))
                            e = j;
                }
                require(e < kNumExperts && p.inverse[e] >= 0 && u32(p.inverse[e]) < C);
                used[e] = true;
                if (!draft)
                    warm[e] = true;
                const u32 slot = p.inverse[e];
                protect[slot] = true;
                p.ages[slot] = p.epoch;
                weights[k] = expdiff(row[e], top[0]);
                kept += weights[k];
                out.lanes[8 * t + k] = {slot, e, prob[k]};
            }
            if (changed) {
                require(kept > 0);
                const float scale = (1.f / sum) * (sum / (kept < 1e-30f ? 1e-30f : kept));
                for (u32 k = 0; k < 8; ++k)
                    out.lanes[8 * t + k].weight = weights[k] * scale;
            }
        }
        if (single) {
            memset(p.pins, 0, sizeof(p.pins));
            return;
        }
        account(p, mass);
        while (count < 4 && budget > 2 * (39 - tx.layer)) {
            u32 best = kNumExperts;
            for (u32 e = 0; e < kNumExperts; ++e)
                if (p.inverse[e] < 0 && value[e] >= kPrefetchMinVal && (best == kNumExperts || value[e] > value[best]))
                    best = e;
            if (best == kNumExperts)
                break;
            const auto s = pickVictim(p, protect, C, futureTop8, nFuture, beladyWindow);
            next[count++] = {s, best};
            protect[s] = true;
            replace(p, s, best);
            --budget;
        }
    }

    // Strictly 100% lossless exact offload routing for C > 128 (zero WK2 pruning,
    // zero resident substitution, zero weight distortion). Matches C=256 NPU Top-8
    // softmax bit-for-bit; misses are resolved via two-pass protected victim eviction
    // (Belady W8/W16 when future lookahead is provided, else LRFU) and loaded on-demand.
    // When maxPrefetch > 0 and this layer has 0 urgent misses (zero SSD contention),
    // enqueues up to maxPrefetch non-blocking rank-9..10 near-miss lookahead prefetches
    // (identical to exact modeKind==1 yield-gated lookahead, zero impact on current Top-8).
    void decideExact(PlannerLayer& p, u32 C, Control tx, const float* scores, u32 rows, Route& out,
                     const u32 (*futureTop8)[8] = nullptr, u32 nFuture = 0u, u32 beladyWindow = 0u,
                     bool w3Offload = true, u32 maxPrefetch = 0u)
    {
        const bool single = tx.op == kOpSingle;
        require(capacityFor(Board::W24, C, w3Offload) && C > 128u && tx.layer < 40 && rows && rows <= 8 &&
                (single ? rows == 1 : tx.op == kOpBatch) && scores && !p.pending && !p.quarantined && !p.inflight);
        count = 0;
        cacheHits = 0;
        totalLookups = 0;
        out = {};
        out.exactRow0 = true;
        if (!single || tx.pos % 8 == 0)
            memset(p.pins, 0, sizeof(p.pins));
        ++p.epoch;
        ++p.strataPasses;

        u32 mass[kNumExperts]{};
        float fringeValue[kNumExperts]{}, decay = 1.f;
        bool protect[kMaxSlots]{};
        u32 rowIds[8][8]{};
        float rowW[8][8]{};
        u32 missUnique[64]{};
        bool missSeen[kNumExperts]{};
        u32 missCount = 0;

        // Pass 1: exact Top-8 selection + softmax across all rows (track Top-10 for lossless
        // rank-9..10 near-miss lookahead); protect all resident hits BEFORE evicting any slot
        // so row t0 never evicts an expert needed by row t1.
        constexpr u32 kTopN = 10u;
        for (u32 t = 0; t < rows; ++t) {
            const auto* row = scores + t * kNumExperts;
            float top[kTopN];
            u32 ids[kTopN];
            selectTopN(row, top, ids);
            float wSum = 0.f;
            if (single) {
                double total = 0.0;
                for (u32 e = 0; e < kNumExperts; ++e)
                    total += expdiff(row[e], top[0]);
                const float normalizer = float(1.0 / total);
                for (u32 k = 0; k < 8; ++k) {
                    rowW[t][k] = expdiff(top[k], top[0]) * normalizer;
                    wSum += rowW[t][k];
                }
                for (u32 k = 0; k < 8; ++k)
                    rowW[t][k] /= wSum;
            } else {
                for (u32 k = 0; k < 8; ++k) {
                    const float d = top[k] - top[0];
                    rowW[t][k] = std::exp(d < -60.f ? -60.f : d);
                    wSum += rowW[t][k];
                }
                const float invWSum = (wSum > 1e-12f) ? (1.f / wSum) : 0.125f;
                for (u32 k = 0; k < 8; ++k)
                    rowW[t][k] *= invWSum;
            }
            for (u32 k = 0; k < 8; ++k) {
                const u32 e = ids[k];
                rowIds[t][k] = e;
                mass[e] += u32(std::floor(rowW[t][k] * 65536.f + 0.5f));
                const int s = p.inverse[e];
                ++totalLookups;
                if (s >= 0) {
                    require(u32(s) < C && p.slot[s] == int(e));
                    ++cacheHits;
                    protect[s] = true;
                    p.ages[s] = p.epoch;
                } else if (!missSeen[e]) {
                    missSeen[e] = true;
                    missUnique[missCount++] = e;
                }
            }
            if (!single && maxPrefetch) {
                for (u32 k = 8u; k < kTopN; ++k) {
                    const u32 e = ids[k];
                    if (p.inverse[e] < 0 && !missSeen[e]) {
                        const float d = top[k] - top[0];
                        fringeValue[e] += decay * std::exp(d < -60.f ? -60.f : d);
                    }
                }
                if (t)
                    decay *= kRowDecay;
            }
        }

        // Pass 2: assign non-protected victim slots for every unique missed expert.
        for (u32 m = 0; m < missCount; ++m) {
            const u32 e = missUnique[m];
            const u32 dst = pickVictim(p, protect, C, futureTop8, nFuture, beladyWindow);
            replace(p, dst, e);
            protect[dst] = true;
        }

        // Pass 3: emit exact Top-8 (slot, expert, weight) for every row.
        for (u32 t = 0; t < rows; ++t) {
            for (u32 k = 0; k < 8; ++k) {
                const u32 e = rowIds[t][k];
                const int s = p.inverse[e];
                require(s >= 0 && u32(s) < C && p.slot[s] == int(e));
                out.lanes[8 * t + k] = {u32(s), e, rowW[t][k]};
            }
        }
        account(p, mass);
        if (single) {
            ++p.epoch;
            memset(p.pins, 0, sizeof(p.pins));
            return;
        }
        // Pass 4 (pure lossless lookahead): only when this layer has ZERO urgent misses,
        // prefetch up to maxPrefetch cold rank-9..10 near-miss experts into unprotected cold slots.
        if (maxPrefetch && missCount == 0u) {
            const u32 capPf = maxPrefetch > 4u ? 4u : maxPrefetch;
            while (count < capPf) {
                u32 best = kNumExperts;
                for (u32 e = 0; e < kNumExperts; ++e) {
                    if (p.inverse[e] < 0 && fringeValue[e] >= 0.02f &&
                        (best == kNumExperts || fringeValue[e] > fringeValue[best]))
                        best = e;
                }
                if (best == kNumExperts)
                    break;
                const u32 dst = pickVictim(p, protect, C, futureTop8, nFuture, beladyWindow);
                next[count++] = {dst, best};
                protect[dst] = true;
                replace(p, dst, best);
            }
        }
    }
};
} // namespace dec70
