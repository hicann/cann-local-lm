#pragma once
#include "dec70_private_abi.h"

namespace dec70 {
// HybridV2 on the 1100-chunk image. Bank 40 and in-arena sidecars are
// already charged. Embeddings and FP8 rows use bounded reads, not mmaps.
// Keep the CPU, executor and driver budgets outstanding through execution.
constexpr PeakCosts hybridPeak(Board b)
{
    const bool offload = b == Board::W24;
    return {180224000,
            align(129126464, 4096),
            8 * MiB,
            offload ? 327680u : 0u,
            0,
            16 * MiB,
            64 * MiB,
            16 * MiB,
            16 * MiB,
            offload ? 2 * expertBytes : 0,
            offload ? align(sizeof(W24PlannerSnapshot), 4096) + 40 * 224 * 128 : 0,
            0,
            true,
            Package::HybridV2};
}
inline u64 decodePeak(Board b, u32 C) { return Admission(b, C, hybridPeak(b), LiveSet::SeededDecode).remainingBytes(); }
constexpr u64 requiredKiB(Board b, u64 remaining) { return add(reserveKiB(b), align(remaining, KiB) / KiB); }
inline u32 highestCapacity(u64 availableKiB)
{
    for (u32 c = 224; c >= 192; --c)
        if (availableKiB >= requiredKiB(Board::W24, decodePeak(Board::W24, c)))
            return c;
    throw Error::NoMemory;
}

// ============================================================================
// 11 GiB W3_G128_MTAIL + G2 W4G128 T57 + 256K tok_kv4_46_had16 Offload Budget
// with Cold-Slot Time-Sharing Overlay for 8K-Chunk work_gm (~780 MiB = 16 slots).
// ============================================================================
constexpr u64 kOffload11GBudgetBytes = 11ULL * 1024ULL * MiB;                         // 11.0000 GiB total ceiling
constexpr u64 kKv4_256kBytes = 1600ULL * MiB;                                         // 1.5625 GiB tok_kv4_46_had16
constexpr u64 kKblkI8_256kBytes = 84480ULL * KiB;                                     // 82.5 MiB kblk_i8
constexpr u64 kFreeLongPagedBytes = 64ULL * MiB;                                      // 64.0 MiB FreeLong paged KV
constexpr u32 kWorkGmOverlaySlots = 16u;                                              // 16 cold slots across 40 layers
constexpr u64 kWorkGmOverlayBytes = u64(kWorkGmOverlaySlots) * 40ULL * expertBytesW3; // 780.0 MiB exact
constexpr u64 kOffload11GReserveBytes = 128ULL * MiB; // DMA-heap & page-table safety headroom
static_assert(kWorkGmOverlayBytes == 780ULL * MiB && kKv4_256kBytes == 1677721600ULL);

struct Offload11GBudget {
    static constexpr u64 kv256kBytes() { return add(add(kKv4_256kBytes, kKblkI8_256kBytes), kFreeLongPagedBytes); }
    static constexpr u64 nonKvStateBytes()
    {
        // Canonical pd_state minus 18K FP16 QSA KV (360 MiB) and 18K kblk (11.25 MiB) = 492.75 MiB.
        return pdBytes.n - pdMap[20].size.n - pdMap[23].size.n;
    }
    static constexpr u64 draftAndSidecarBytes()
    {
        const u64 smallTensors = align(4096 * 4, 4096) + align(11264 * 4, 4096) + align(11264 * 4, 4096) +
                                 align(256 * 4, 4096) + align(98304 * 4, 4096) + align(20480 * 4, 4096);
        return add(add(add(align(payload(Package::T57), 4096), auxCapacity), add(draftStateBytes.n, smallTensors)),
                   align(129126464ULL, 4096));
    }
    static constexpr u64 runtimeOverheadBytes()
    {
        const u64 fixed = (8ULL + 16ULL + 64ULL + 16ULL + 16ULL) * MiB + 327680ULL + 2ULL * expertBytesW3 +
                          align(sizeof(W24PlannerSnapshot), 4096) + 40ULL * 224ULL * 128ULL;
        return add(fixed, kOffload11GReserveBytes);
    }
    static constexpr u64 totalBytes(u32 C, bool overlayWorkGm = true, bool aw4Attn = false)
    {
        require(capacityW3(Board::W24, C));
        const u64 banks = bankTotalW3For(Board::W24, C, aw4Attn);
        const u64 fixed = add(add(kv256kBytes(), nonKvStateBytes()),
                              add(draftAndSidecarBytes(), runtimeOverheadBytes()));
        return add(add(banks, fixed), overlayWorkGm ? 0ULL : kWorkGmOverlayBytes);
    }
    static constexpr bool fitsBudget(u32 C, bool overlayWorkGm = true, u64 budgetBytes = kOffload11GBudgetBytes,
                                     bool aw4Attn = false)
    {
        return capacityW3(Board::W24, C) && totalBytes(C, overlayWorkGm, aw4Attn) <= budgetBytes;
    }
    static constexpr bool fits(u32 C, bool overlayWorkGm = true, u64 budgetBytes = kOffload11GBudgetBytes,
                               bool aw4Attn = false)
    {
        return fitsBudget(C, overlayWorkGm, budgetBytes, aw4Attn);
    }
    static constexpr u64 admitBytes(u32 C, bool overlayWorkGm = true, u64 budgetBytes = kOffload11GBudgetBytes,
                                    bool aw4Attn = false)
    {
        require(capacityW3(Board::W24, C));
        const u64 need = totalBytes(C, overlayWorkGm, aw4Attn);
        require(need <= budgetBytes, Error::NoMemory);
        return need;
    }
    static constexpr u32 maxCapacity(bool overlayWorkGm = true, u64 budgetBytes = kOffload11GBudgetBytes,
                                     bool aw4Attn = false)
    {
        u32 best = 0;
        for (u32 c = kW3OffloadMinSlots; c <= kW3OffloadMaxSlots; ++c) {
            if (totalBytes(c, overlayWorkGm, aw4Attn) <= budgetBytes)
                best = c;
        }
        require(best >= kW3OffloadMinSlots, Error::NoMemory);
        return best;
    }
};

static_assert(Offload11GBudget::fitsBudget(128, true) && Offload11GBudget::fitsBudget(136, true) &&
              Offload11GBudget::fitsBudget(144, true) && Offload11GBudget::fitsBudget(145, true) &&
              !Offload11GBudget::fitsBudget(146, true) && !Offload11GBudget::fitsBudget(152, true) &&
              !Offload11GBudget::fitsBudget(136, false) && Offload11GBudget::maxCapacity(true) == 145u &&
              Offload11GBudget::maxCapacity(false) == 129u &&
              Offload11GBudget::fitsBudget(144, true, kOffload11GBudgetBytes, true) &&
              Offload11GBudget::maxCapacity(true, kOffload11GBudgetBytes, true) >= 144u);

// Explicit handoff safety state machine for time-sharing cold expert slots as
// chunked work_gm scratch. Borrowed slots are immediately invalidated in
// PlannerLayer (slot[s] = -1, inverse cleared, pins cleared, generation bumped)
// and quarantined until released, so Decode can NEVER read stale scratch bytes.
class WorkGmOverlay {
    bool active_ = false;
    u32 capacity_ = 0u;
    u32 firstSlot_ = 0u;
    u32 borrowCount_ = 0u;

public:
    bool active() const { return active_; }
    u32 firstSlot() const { return firstSlot_; }
    u32 borrowCount() const { return borrowCount_; }
    u64 borrowedBytes() const { return active_ ? u64(borrowCount_) * 40ULL * expertBytesW3 : 0ULL; }

    static void invalidateColdSlots(PlannerLayer& layer, u32 C, u32 firstSlot, u32 borrowCount)
    {
        require(capacityW3(Board::W24, C) && borrowCount > 0u && firstSlot >= 8u && firstSlot + borrowCount <= C &&
                !layer.pending && !layer.inflight);
        for (u32 s = firstSlot; s < firstSlot + borrowCount; ++s) {
            const int32_t oldExp = layer.slot[s];
            if (oldExp >= 0) {
                require(oldExp < 256 && layer.inverse[oldExp] == int32_t(s), Error::Stale);
                layer.inverse[oldExp] = -1;
            }
            layer.slot[s] = -1;
            layer.ages[s] = 0u;
            layer.pins[s / 32u] &= ~(1u << (s % 32u));
            ++layer.slotGen[s];
            ++layer.generation;
        }
        layer.quarantined = 1u;
    }

    static void verifyAndReleaseColdSlots(PlannerLayer& layer, u32 C, u32 firstSlot, u32 borrowCount)
    {
        require(capacityW3(Board::W24, C) && borrowCount > 0u && firstSlot >= 8u && firstSlot + borrowCount <= C &&
                    layer.quarantined == 1u && !layer.pending && !layer.inflight,
                Error::Stale);
        for (u32 s = firstSlot; s < firstSlot + borrowCount; ++s) {
            require(layer.slot[s] == -1 && layer.ages[s] == 0u && !(layer.pins[s / 32u] & (1u << (s % 32u))),
                    Error::Stale);
        }
        for (u32 e = 0u; e < 256u; ++e) {
            const int32_t s = layer.inverse[e];
            require(s < int32_t(firstSlot) || s >= int32_t(firstSlot + borrowCount), Error::Stale);
        }
        layer.quarantined = 0u;
    }

    void borrow(W24PlannerSnapshot& snap, u32 C, u32 borrowCount = kWorkGmOverlaySlots)
    {
        require(!active_ && capacityW3(Board::W24, C) && borrowCount > 0u && C >= borrowCount + 8u, Error::Stale);
        const u32 first = C - borrowCount;
        for (u32 l = 0u; l < 40u; ++l) {
            invalidateColdSlots(snap.layer[l], C, first, borrowCount);
        }
        active_ = true;
        capacity_ = C;
        firstSlot_ = first;
        borrowCount_ = borrowCount;
    }

    void release(W24PlannerSnapshot& snap)
    {
        require(active_, Error::Stale);
        for (u32 l = 0u; l < 40u; ++l) {
            verifyAndReleaseColdSlots(snap.layer[l], capacity_, firstSlot_, borrowCount_);
        }
        active_ = false;
    }

    bool isDecodeSafe(const W24PlannerSnapshot& snap, u32 C) const
    {
        if (active_ || !capacityW3(Board::W24, C))
            return false;
        for (u32 l = 0u; l < 40u; ++l) {
            const auto& pl = snap.layer[l];
            if (pl.quarantined || pl.pending || pl.inflight)
                return false;
            for (u32 e = 0u; e < 256u; ++e) {
                const int32_t s = pl.inverse[e];
                if (s >= 0 && (u32(s) >= C || pl.slot[s] != int32_t(e)))
                    return false;
            }
        }
        return true;
    }
};
} // namespace dec70
