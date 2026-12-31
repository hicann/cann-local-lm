#pragma once
#include "dec70_private_abi.h"
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>

namespace dec70 {
template <class T, class = void>
struct HasEmbedBatch : std::false_type {};
template <class T>
struct HasEmbedBatch<
    T, std::void_t<decltype(std::declval<T&>().embedBatch(
           u32{}, static_cast<const u32*>(nullptr), static_cast<const u32*>(nullptr), static_cast<const u32*>(nullptr),
           static_cast<float*>(nullptr), static_cast<float*>(nullptr)))>> : std::true_type {};
template <class T, class = void>
struct HasEmbedBatchRep4 : std::false_type {};
template <class T>
struct HasEmbedBatchRep4<
    T, std::void_t<decltype(std::declval<T&>().embedBatch(
           u32{}, static_cast<const u32*>(nullptr), static_cast<const u32*>(nullptr), static_cast<const u32*>(nullptr),
           static_cast<float*>(nullptr), static_cast<float*>(nullptr), bool{}))>> : std::true_type {};
template <class T, class = void>
struct HasTurboDraft : std::false_type {};
template <class T>
struct HasTurboDraft<
    T,
    std::void_t<decltype(std::declval<T&>().turboDraft()), decltype(std::declval<T&>().nextDraftTicket()),
                decltype(std::declval<T&>().draftEarly()), decltype(std::declval<T&>().observeDraftCycles(int64_t{}))>>
    : std::true_type {};
template <class T, class = void>
struct HasWaitTarget : std::false_type {};
template <class T>
struct HasWaitTarget<
    T, std::void_t<decltype(std::declval<T&>().targetPending()), decltype(std::declval<T&>().waitTarget()),
                   decltype(std::declval<T&>().observeTargetCycles(int64_t{}))>> : std::true_type {};
template <class T, class = void>
struct HasAnchorStage : std::false_type {};
template <class T>
struct HasAnchorStage<T, std::void_t<decltype(std::declval<T&>().armAnchorEmbed(
                             u32{}, u32{}, u32{}, static_cast<float*>(nullptr), static_cast<float*>(nullptr)))>>
    : std::true_type {};
template <class T, class = void>
struct HasDeferredFinish : std::false_type {};
template <class T>
struct HasDeferredFinish<
    T, std::void_t<decltype(std::declval<T&>().armTargetWhileRunning(std::declval<std::function<void()>>()))>>
    : std::true_type {};
template <class T, class = void>
struct HasAsyncPle : std::false_type {};
template <class T>
struct HasAsyncPle<T, std::void_t<decltype(std::declval<T&>().asyncPle()), decltype(std::declval<T&>().nextPleTicket()),
                                  decltype(std::declval<T&>().embedOnlyBatch(u32{}, static_cast<const u32*>(nullptr),
                                                                             static_cast<float*>(nullptr), bool{})),
                                  decltype(std::declval<T&>().startAsyncPle(
                                      u32{}, static_cast<const u32*>(nullptr), static_cast<const u32*>(nullptr),
                                      static_cast<const u32*>(nullptr), static_cast<float*>(nullptr), u32{},
                                      static_cast<u32*>(nullptr))),
                                  decltype(std::declval<T&>().waitAsyncPle())>> : std::true_type {};
template <class T, class = void>
struct HasW3Experts : std::false_type {};
template <class T>
struct HasW3Experts<T, std::void_t<decltype(std::declval<T&>().w3Experts())>> : std::true_type {};
template <class T, class = void>
struct HasAw4Attn : std::false_type {};
template <class T>
struct HasAw4Attn<T, std::void_t<decltype(std::declval<T&>().aw4Attn())>> : std::true_type {};
template <class T, class = void>
struct HasTargetProfile : std::false_type {};
template <class T>
struct HasTargetProfile<
    T, std::void_t<decltype(std::declval<T&>().observeTargetProfile(static_cast<const float*>(nullptr)))>>
    : std::true_type {};
template <class T, class = void>
struct HasFreeLongObserve : std::false_type {};
template <class T>
struct HasFreeLongObserve<
    T, std::void_t<decltype(std::declval<T&>().observeAcceptedTokens(static_cast<const u32*>(nullptr), u32{}))>>
    : std::true_type {};
template <class T, class = void>
struct HasNgramPreMatch : std::false_type {};
template <class T>
struct HasNgramPreMatch<
    T, std::void_t<decltype(std::declval<T&>().tryNgramPreMatch(u32{}, u32{}, static_cast<u32*>(nullptr), u32{})),
                   decltype(std::declval<T&>().consumeMegaNgramDraft(u32{}, static_cast<u32*>(nullptr))),
                   decltype(std::declval<T&>().observeNgramAccepted(static_cast<const u32*>(nullptr), u32{}, u32{}))>>
    : std::true_type {};
// Mappings belong to one admitted generation. The executor adapter owns the
// matching DMA handles. Its target()/draft() return only after completion and
// device release, not when a tagged output first becomes readable.
struct Buffers {
    uint32_t* state;
    uint8_t* ring;
    TargetCommand* targetCmd;
    float *x, *y;
    int32_t* draftCmd;
    float *draftX, *draftY;
};
template <class T, class = void>
struct HasMegaFused : std::false_type {};
template <class T>
struct HasMegaFused<
    T, std::void_t<decltype(std::declval<T&>().megaFused()),
                   decltype(std::declval<T&>().runMegaStep(std::declval<Buffers>(), u32{}, u32{}, Package{}, u32{},
                                                           u32{}, u32{}, static_cast<const u32*>(nullptr), u32{}, u32{},
                                                           static_cast<u32*>(nullptr), std::declval<float*&>())),
                   decltype(std::declval<T&>().runMegaDf2Only(std::declval<Buffers>(), u32{}, u32{}, Package{}, u32{},
                                                              u32{}, u32{}, std::declval<float*&>())),
                   decltype(std::declval<T&>().waitAllMegaIdle())>> : std::true_type {};
struct Step {
    u32 S, E, matched, chainRows, nextDraftAnchor, tentativeCount;
    u32 emitted[8], tentative[8];
    u32 window[8], verified[8], rollbackCode, rollbackPos;
};
inline Step greedy(const u32* window, const u32* next, u32 S)
{
    require(S && S <= 8 && window && next);
    Step r{};
    r.S = S;
    while (r.matched + 1 < S && window[r.matched + 1] == next[r.matched])
        ++r.matched;
    r.chainRows = r.E = r.matched + 1;
    r.nextDraftAnchor = next[r.matched];
    memcpy(r.emitted, next, r.E * 4);
    return r;
}

namespace df2 {
// C01 for an in-place hardware writer. Unlike transition(Rows), no K or V
// exists on the CPU until the incremental projection has actually finished.
// A split prefix/suffix therefore needs two ordered writes. The common
// no-hold case still issues a single fused context+draft call.
template <class Device>
class DraftBridge {
    Device& io;
    Buffers b;
    const u64 generation;
    const Package package;
    const u32 lmOffset;
    u32 committed, outstanding = 0;
    bool initialized = false, failed = false, pendingMeta_ = false, skipInputPrep_ = false;
    uint8_t* metadata() { return b.ring + map[Metadata].start.n; }
    uint8_t* journal() { return b.ring + map[Journal].start.n; }
    void publish(const JournalMeta& m)
    {
        memcpy(metadata(), &m, sizeof(m));
        require(io.release(metadata(), sizeof(m)), Error::Visibility);
    }
    void restore()
    {
        finishPending();
        require(io.waitDraft() && io.acquire(metadata(), sizeof(JournalMeta)), Error::Visibility);
        JournalMeta m{};
        memcpy(&m, metadata(), sizeof(m));
        if (!initialized) {
            constexpr JournalMeta empty{};
            require(!memcmp(&m, &empty, sizeof(m)), Error::Stale);
            m = {committed, committed, committed, 0, generation, {}, {}, {}};
            initialized = true;
            publish(m);
        }
        require(m.journal_gen == generation && m.journal_base == committed && m.committed_ctx_len == committed &&
                    m.journal_count == outstanding && m.spec_phys_end == committed + outstanding,
                Error::Stale);
        if (!outstanding)
            return;
        require(io.acquire(journal(), rowBytes * outstanding), Error::Visibility);
        for (u32 j = outstanding; j--;) {
            const u32 p = committed + j;
            require(m.saved_abs_pos[j] == p && m.saved_was_populated[j] == (p >= 2048), Error::Stale);
            for (u32 a = 0; a < 10; ++a) {
                auto* slot = b.ring + ringOffset(a, p);
                require(io.acquire(slot, planeBytes), Error::Visibility);
                memcpy(slot, journal() + j * rowBytes + a * planeBytes, planeBytes);
                require(io.release(slot, planeBytes), Error::Visibility);
            }
        }
        outstanding = 0;
        publish({committed, committed, committed, 0, generation, {}, {}, {}});
    }
    void issue(const float* taps, u32 n, u32 need, u32 anchor, bool allowDeferredJoin = false)
    {
        require(n <= 8 && need <= 7 && (n || need) && fits(committed, n + (need ? need + 1 : 0), maxCtx));
        auto* h = b.draftCmd;
        memset(h, 0, bytes(cmd).n);
        h[0] = !need ? 1 : n ? 2 : 0;
        h[1] = need ? need + 1 : 8;
        h[2] = committed;
        h[3] = need ? committed + n : committed;
        h[4] = n;
        h[5] = n ? committed : 0;
        u32 draftTicket = 0;
        bool useTurbo = false;
        if constexpr (HasTurboDraft<Device>::value) {
            if (need && allowDeferredJoin && io.turboDraft()) {
                useTurbo = true;
                draftTicket = 0x5a000000u | io.nextDraftTicket();
            }
        }
        h[6] = u32(package) | (need ? (1u | 16u | 32u | (useTurbo ? 128u : 0u)) : 0u);
        h[7] = lmOffset; // both packages use the explicitly bound Bank 40
        h[8] = static_cast<int32_t>(draftTicket);
        if (!skipInputPrep_) {
            if (n) {
                memcpy(b.draftX + 16384, taps, n * 10240 * 4);
                require(io.release(b.draftX + 16384, n * 10240 * 4), Error::Visibility);
            }
            if (need) {
                require(anchor < vocab && io.draftInput(anchor, need + 1, b.draftX));
                require(io.release(b.draftX, (need + 1) * 2048 * 4), Error::Visibility);
            }
        }
        skipInputPrep_ = false;
        memset(b.draftY + 18432, 0, 64);
        if (useTurbo) {
            memset(b.draftY + 18736, 0, 64);
            require(io.release(b.draftY + 18736, 64), Error::Visibility);
        }
        require(io.release(b.draftY + 18432, 64) && io.release(h, bytes(cmd).n) && io.draft(b), Error::Visibility);
        bool early = false;
        if constexpr (HasTurboDraft<Device>::value) {
            early = useTurbo && io.draftEarly();
        }
        if (!early)
            require(io.waitDraft(), Error::Visibility);
        if (need) {
            // flags & 32 skips HFinal[0..16384); acquire only the active [16384..18752) tail (9,472 B = 148 * 64 B).
            require(io.acquire(b.draftY + 16384, (18752 - 16384) * 4), Error::Visibility);
            if (useTurbo) {
                u32 observed = 0;
                memcpy(&observed, b.draftY + 18736, 4);
                require(observed == draftTicket, Error::Stale);
            }
        } else {
            require(io.acquire(b.draftY + 18432, 64), Error::Visibility);
        }
        int64_t completion, shape;
        memcpy(&completion, b.draftY + 18432, 8);
        memcpy(&shape, b.draftY + 18446, 8);
        require(completion > 0 && shape == ((h[0] << 16) | h[1]), Error::Visibility);
        if constexpr (HasTurboDraft<Device>::value) {
            if (need)
                io.observeDraftCycles(completion);
        }
        if (early)
            pendingMeta_ = true;
    }

public:
    DraftBridge(Device& dev, Buffers buf, const Bindings& owner, Package id, u32 pos, bool w3Offload = false)
        : io(dev),
          b(buf),
          generation(owner.generation),
          package(id),
          lmOffset(owner.board == Board::W24 ? 16777216 : 0),
          committed(pos)
    {
        require(generation && capacityFor(owner.board, owner.C, w3Offload) && payload(package) && pos <= maxCtx - 8 &&
                b.ring && b.draftCmd && b.draftX && b.draftY);
    }
    DraftBridge(const DraftBridge&) = delete;
    u32 position() const { return committed; }
    u32 cursor() const { return committed + outstanding; }
    void syncMegaCommitted(u32 added)
    {
        require(!failed && !outstanding && !pendingMeta_ && fits(committed, added, maxCtx));
        committed += added;
        if (initialized) {
            publish({committed, committed, committed, 0, generation, {}, {}, {}});
        }
    }
    void finishPending()
    {
        if (!pendingMeta_)
            return;
        require(io.waitDraft(), Error::Visibility);
        pendingMeta_ = false;
        publish({committed, committed, committed, 0, generation, {}, {}, {}});
    }
    void prestageInputs(const float* taps, u32 n, u32 need, u32 anchor)
    {
        require(!pendingMeta_ && n <= 8 && need >= 1 && need <= 7 && anchor < vocab);
        if (n) {
            memcpy(b.draftX + 16384, taps, n * 10240 * 4);
            require(io.release(b.draftX + 16384, n * 10240 * 4), Error::Visibility);
        }
        require(io.draftInput(anchor, need + 1, b.draftX));
        require(io.release(b.draftX, (need + 1) * 2048 * 4), Error::Visibility);
        skipInputPrep_ = true;
    }
    // taps is the prefix of this verify, not the previous speculative cursor.
    // E==0 never consumes a committed tap. need==0 discards the entire suffix.
    void advance(const float* taps, u32 E, u32 chainRows, u32 need, u32 anchor)
    {
        require(!failed, Error::Stale);
        failed = true;
        require(E <= chainRows && chainRows <= 8 && need <= 7 && (!chainRows || taps) &&
                fits(committed, chainRows, maxCtx));
        restore();
        // Fail before issuing even the committed half if the following draft
        // could not fit. All positions are absolute, never modulo the ring.
        require(!need || (anchor < vocab && fits(committed, chainRows + need + 1, maxCtx)));
        const u32 spec = need ? chainRows - E : 0;
        if (E) {
            issue(taps, E, spec ? 0 : need, anchor, !spec && need);
            committed += E;
            if (!pendingMeta_)
                publish({committed, committed, committed, 0, generation, {}, {}, {}});
        }
        if (spec) {
            JournalMeta m{committed, committed, committed, spec, generation, {}, {}, {}};
            for (u32 j = 0; j < spec; ++j) {
                const u32 p = committed + j;
                m.saved_abs_pos[j] = p;
                m.saved_was_populated[j] = p >= 2048;
                for (u32 a = 0; a < 10; ++a) {
                    auto* slot = b.ring + ringOffset(a, p);
                    require(io.acquire(slot, planeBytes), Error::Visibility);
                    memcpy(journal() + j * rowBytes + a * planeBytes, slot, planeBytes);
                }
            }
            require(io.release(journal(), spec * rowBytes), Error::Visibility);
            publish(m);
            issue(taps + E * 10240, spec, need, anchor, false);
            outstanding = spec;
            m.spec_phys_end += spec;
            publish(m);
        } else if (!E && need)
            issue(nullptr, 0, need, anchor, true);
        failed = false;
    }
    void drain()
    {
        finishPending();
        advance(nullptr, 0, 0, 0, 0);
    }
};
} // namespace df2

struct Pending {
    u32 code = 0, pos = 0;
    bool taggedConv = false;
};
struct Progress {
    u32 pos, anchor, bank, last, older, emitted = 0;
    Pending pending{};
    u32 histogram[9][9]{};
};

// Device supplies synchronized executor, embedding/PLE lookup and proposal
// selection. A W24 adapter also owns the mailbox responder for target().
template <class Device, class Target = Device>
class DecodeRunner {
    Device& io;
    Target& executor;
    Buffers b;
    const Bindings owner;
    const Package package;
    const u32 lmOffset;
    const bool sparse;
    const u32 limit, eos;
    df2::DraftBridge<Device> draft;
    Progress p;
    u32 ticket = 0, pendingE = 0, chainRows = 0, draftAnchor, megaNeed_ = 0;
    bool prefix, failed = false, cmdInstalled_ = false, megaPrimed_ = false;
    float* megaDraftY_ = nullptr;
    std::unique_ptr<u32[]> shadow;
    void ensureTargetIdle(bool waitPle = true)
    {
        if constexpr (HasWaitTarget<Target>::value) {
            if (executor.targetPending())
                require(executor.waitTarget(), Error::Visibility);
        }
        if (waitPle) {
            if constexpr (HasAsyncPle<Device>::value) {
                require(io.waitAsyncPle(), Error::Visibility);
            }
        }
    }
    void sync(void* at, u64 n, bool write)
    {
        require(write ? io.release(at, n) : io.acquire(at, n), Error::Visibility);
    }
    void holdRings(bool restore)
    {
        ensureTargetIdle();
        auto* save = shadow.get();
        for (u32 g = 0; g <= 30; ++g) {
            auto* live = b.state + (g == 30 ? ple.n : g * gdnStride.n);
            const u32 n = g == 30 ? 81920 : 24576;
            sync(live, n * 4, false);
            if (restore) {
                memcpy(live, save, n * 4);
                sync(live, n * 4, true);
            } else
                memcpy(save, live, n * 4);
            save += n;
        }
    }
    void materialize()
    {
        ensureTargetIdle();
        auto& r = p.pending;
        if (!r.code)
            return;
        const u32 accepted = r.code & 15;
        require(accepted && accepted <= 8 && r.pos + accepted == p.pos &&
                (r.code <= 7 || (r.code >= 18 && r.code <= 24)));
        if (r.taggedConv) {
            for (u32 g = 0; g < 30; ++g) {
                auto* live = b.state + g * gdnStride.n;
                if (r.code & 16) {
                    for (u32 j = 0; j < accepted; ++j) {
                        auto* row = b.state + SCR_B_CONV_RPL.n + (g * 8 + j) * 8192;
                        auto* out = live + (r.pos + j) % 3 * 8192;
                        sync(row, 32768, false);
                        memcpy(out, row, 32768);
                        sync(out, 32768, true);
                    }
                } else {
                    auto* snap = b.state + SCR_B_CONV_SNAP.n + g * 24576;
                    sync(live, 98304, false);
                    memcpy(snap, live, 98304);
                    sync(snap, 98304, true);
                }
            }
        }
        dispatch(3, r.pos, r.code, p.bank ^ 1, {}, false);
        r = {};
    }
    void dispatch(u32 mode, u32 pos, u32 rows, u32 bank, Pending prev, bool tag, u32 pleTicket = 0,
                  bool deferDraftJoin = false)
    {
        if (!deferDraftJoin) {
            draft.finishPending();
        } else if constexpr (HasDeferredFinish<Target>::value) {
            executor.armTargetWhileRunning([this]() { draft.finishPending(); });
        } else {
            draft.finishPending();
        }
        // When pleTicket != 0, Wave-B async PLE was just launched for THIS step and must run
        // concurrently with Folded Rollback + Layer 0 (NPU synchronizes via WaitPleReady at Layer 1).
        ensureTargetIdle(pleTicket == 0u);
        auto& c = *b.targetCmd;
        if (!cmdInstalled_) {
            bool useW3 = false, useAw4 = false;
            if constexpr (HasW3Experts<Device>::value)
                useW3 = io.w3Experts();
            if constexpr (HasAw4Attn<Device>::value)
                useAw4 = io.aw4Attn();
            c = useW3 ? initialCommandW3For(owner.board, owner.C, pos, sparse, useAw4) :
                        initialCommand(owner.board, owner.C, pos, sparse);
        }
        auto* h = c.header;
        h[1] = static_cast<int32_t>(pos);
        h[23] = bank;
        h[24] = 0;
        h[25] = prev.code;
        h[26] = prev.pos;
        h[27] = 0;
        h[28] = rows;
        h[29] = tag ? static_cast<int32_t>(0x5a000000u | ++ticket) : 0;
        h[30] = static_cast<int32_t>(pleTicket);
        h[31] = mode;
        // A previous nonzero PMU or doorbell is not proof of this launch.
        // All earlier target work has completed before this command is built.
        memset(b.y + 10304, 0, 64);
        sync(b.y + 10304, 64, true);
        if (tag) {
            memset(b.y + 10496, 0, 64);
            sync(b.y + 10496, 64, true);
        }
        if (!cmdInstalled_) {
            sync(&c, sizeof(c), true);
            cmdInstalled_ = true;
        } else {
            sync(c.header, 128, true);
        }
        require(executor.target(b), Error::Visibility);
        sync(b.y + 10304, 832, false);
        int64_t time;
        memcpy(&time, b.y + 10304, 8);
        require(time > 0, Error::Visibility);
        if constexpr (HasWaitTarget<Target>::value) {
            if (mode == 2)
                executor.observeTargetCycles(time);
        }
        if constexpr (HasTargetProfile<Target>::value) {
            if (mode == 2)
                executor.observeTargetProfile(b.y);
        }
        if (tag) {
            u32 observed;
            memcpy(&observed, b.y + 10496, 4);
            require(observed == (0x5a000000u | ticket), Error::Stale);
        }
        if (mode != 3 && pos >= 4096) {
            u32 status[8];
            memcpy(status, b.y + 10480, sizeof(status));
            const u32 S = mode == 0 ? 1 : rows;
            require(status[0] == pos && status[1] == S && status[2] == (sparse ? 10u : 0u) &&
                    status[3] == (pos + (S == 1)) / 4 && !(status[4] | status[5] | status[6] | status[7]));
        }
    }
    void input(u32 id, u32 prev, u32 older, u32 row, bool single)
    {
        require(id < vocab);
        auto* h = single ? b.x : reinterpret_cast<float*>(b.state + batch[B_H].start.n / 4 + 8192 * row);
        auto* e = single ? b.x + 8256 : reinterpret_cast<float*>(b.state + batch[B_PLE_E].start.n / 4 + 2048 * row);
        require(io.embed(id, prev, prev == eos ? eos : older, h, e));
        for (u32 s = 1; s < 4; ++s)
            memcpy(h + 2048 * s, h, 8192);
        if (single) {
            memcpy(b.x + 8192, b.state + ropeCos.n + p.pos * 32, 128);
            memcpy(b.x + 8224, b.state + ropeSin.n + p.pos * 32, 128);
            sync(b.x, 10304 * 4, true);
        } else {
            sync(h, 32768, true);
            sync(e, 8192, true);
        }
    }
    void context(u32 need)
    {
        auto* taps = reinterpret_cast<float*>(b.state + SCR_DF2_TAP.n);
        if (chainRows)
            sync(taps, chainRows * 10240 * 4, false);
        require(draft.position() + pendingE == p.pos);
        draft.advance(taps, pendingE, chainRows, need, draftAnchor);
        pendingE = chainRows = 0;
    }
    u32 token(u32 at, u32 logit)
    {
        u32 id;
        memcpy(&id, b.y + at, 4);
        require(id < vocab && __builtin_isfinite(b.y[logit]));
        return id;
    }
    static bool deviceUsesW3(Device& dev)
    {
        if constexpr (HasW3Experts<Device>::value)
            return dev.w3Experts();
        return false;
    }

public:
    DecodeRunner(Device& dev, Target& target, Buffers buf, SealedPdState& seal, const PdPersistentStateDescriptor& d,
                 const Bindings& expected, const W24PlannerSnapshot* plan, Digest measured, Package pkg)
        : io(dev),
          executor(target),
          b(buf),
          owner(expected),
          package(pkg),
          lmOffset(expected.board == Board::W24 ? 16777216u : 0u),
          sparse(d.sparse),
          limit(d.maxGenTokens),
          eos(d.eosId),
          draft(dev, buf, expected, pkg, d.ctxLen, deviceUsesW3(dev)),
          p{d.pos, d.anchorTok, 0, d.lastId, d.olderId},
          draftAnchor(d.anchorTok),
          prefix(d.terminalMode == PF_PREFIX_S1)
    {
        require(b.state && b.x && b.y && b.targetCmd &&
                validDescriptor(d, expected, plan, d.recordBytes, deviceUsesW3(dev)));
        seal.consume(owner.generation, measured);
        if (owner.board == Board::W24)
            shadow.reset(new u32[30 * 24576 + 81920]);
        if (prefix)
            arStep();
    }
    const Progress& state() const { return p; }
    void drain()
    {
        require(!failed, Error::Stale);
        failed = true;
        if constexpr (HasMegaFused<Device>::value) {
            if (megaPrimed_ || io.megaFused()) {
                require(io.waitAllMegaIdle(), Error::Visibility);
                megaPrimed_ = false;
                megaDraftY_ = nullptr;
                megaNeed_ = 0;
            }
        }
        ensureTargetIdle();
        context(0);
        materialize();
        ensureTargetIdle();
        require(io.quiesce(), Error::Visibility);
        failed = false;
    }
    u32 arStep()
    {
        require(!failed && (prefix || p.emitted < limit) && p.pos <= maxCtx - 8);
        failed = true;
        if constexpr (HasMegaFused<Device>::value) {
            if (megaPrimed_ || io.megaFused()) {
                require(io.waitAllMegaIdle(), Error::Visibility);
                megaPrimed_ = false;
                megaDraftY_ = nullptr;
                megaNeed_ = 0;
            }
        }
        ensureTargetIdle();
        context(0);
        materialize();
        if (p.bank) {
            for (u32 g = 0; g < 30; ++g) {
                auto* src = b.state + SCR_B_GDN_SNAP.n + 262144 * g;
                auto* dst = b.state + gdnStride.n * g + 24576;
                sync(src, MiB, false);
                memcpy(dst, src, MiB);
                sync(dst, MiB, true);
            }
            p.bank = 0;
        }
        const u32 id = prefix ? p.last : p.anchor;
        input(id, prefix ? p.older : p.last, prefix ? (p.pos > 1 ? io.prefixOlder() : eos) : p.older, 0, true);
        dispatch(0, p.pos, 0, 0, {}, false);
        p.anchor = draftAnchor = token(10320, 10321);
        if (!prefix) {
            p.older = p.last;
            p.last = id;
            ++p.emitted;
        }
        ++p.pos;
        pendingE = chainRows = 1;
        context(0);
        prefix = false;
        failed = false;
        return p.anchor;
    }
    // Policy owns tentatives and hold counters. S=1 is an actual batch, not AR.
    template <class Policy>
    Step verifyStep(u32 S, Policy& policy, bool fold, bool tag = false)
    {
        require(!failed && S && S <= 8 && fits(p.pos, S, maxCtx) && p.pos <= maxCtx - 8 && p.emitted < limit);
        failed = true;
        const bool hold = policy.holds();
        require((!hold || (owner.board == Board::W24 && !fold)) && (!tag || (fold && owner.board == Board::W32)));
        if (p.pending.code && (!fold || p.pending.taggedConv != tag))
            materialize();
        u32 window[8] = {p.anchor}, next[8]{};
        const u32 m = policy.tentatives(window + 1, S - 1);
        require(m < S);
        const u32 need = S - 1 - m;
        io.setTentatives(m);
        if constexpr (HasMegaFused<Device>::value && HasAsyncPle<Device>::value && HasEmbedBatch<Device>::value) {
            if (io.megaFused() && !hold && !m && fold && tag && S >= 2u && S <= 8u && pendingE == chainRows) {
                auto* hBase = reinterpret_cast<float*>(b.state + batch[B_H].start.n / 4u);
                auto* eBase = reinterpret_cast<float*>(b.state + batch[B_PLE_E].start.n / 4u);
                auto& c = *b.targetCmd;
                if (!cmdInstalled_) {
                    bool useW3 = false, useAw4 = false;
                    if constexpr (HasW3Experts<Device>::value)
                        useW3 = io.w3Experts();
                    if constexpr (HasAw4Attn<Device>::value)
                        useAw4 = io.aw4Attn();
                    c = useW3 ? initialCommandW3For(owner.board, owner.C, p.pos, sparse, useAw4) :
                                initialCommand(owner.board, owner.C, p.pos, sparse);
                    sync(&c, sizeof(c), true);
                    cmdInstalled_ = true;
                }
                bool step0Ngram = false;
                if (!megaPrimed_) {
                    require(draft.position() + pendingE == p.pos);
                    const u32 ol0 = (p.last == eos) ? eos : p.older;
                    if constexpr (HasEmbedBatchRep4<Device>::value) {
                        require(io.embedBatch(1u, window, &p.last, &ol0, hBase, eBase, true));
                    } else {
                        require(io.embedBatch(1u, window, &p.last, &ol0, hBase, eBase));
                        for (u32 s = 1; s < 4; ++s)
                            memcpy(hBase + 2048 * s, hBase, 8192);
                    }
                    sync(hBase, 32768, true);
                    sync(eBase, 8192, true);
                    if constexpr (HasNgramPreMatch<Device>::value) {
                        step0Ngram = io.tryNgramPreMatch(draftAnchor, need, window + 1, eos);
                    }
                    if (!step0Ngram) {
                        require(io.runMegaDf2Only(b, pendingE, draft.position(), package, lmOffset, need, draftAnchor,
                                                  megaDraftY_),
                                Error::Visibility);
                        if (pendingE) {
                            draft.syncMegaCommitted(pendingE);
                            pendingE = chainRows = 0;
                        }
                    } else if (pendingE) {
                        require(io.runMegaDf2Only(b, pendingE, draft.position(), package, lmOffset, 0u, draftAnchor,
                                                  megaDraftY_),
                                Error::Visibility);
                        draft.syncMegaCommitted(pendingE);
                        pendingE = chainRows = 0;
                    }
                    megaNeed_ = need;
                    megaPrimed_ = true;
                }
                require(megaNeed_ == need && draft.position() == p.pos, Error::Stale);
                bool gotNgram = step0Ngram;
                if (!gotNgram) {
                    if constexpr (HasNgramPreMatch<Device>::value) {
                        gotNgram = io.consumeMegaNgramDraft(need, window + 1);
                    }
                }
                if (!gotNgram) {
                    require(megaDraftY_ != nullptr, Error::Stale);
                    require(io.select(megaDraftY_, need, draftAnchor, window + 1));
                }

                u32 prevs[8]{}, olders[8]{};
                for (u32 j = 1u; j < S; ++j) {
                    const u32 pv = window[j - 1u];
                    const u32 ol = (j >= 2u) ? window[j - 2u] : p.last;
                    prevs[j] = pv;
                    olders[j] = (pv == eos) ? eos : ol;
                }
                u32 pleTicket = 0u;
                if (io.asyncPle()) {
                    require(io.embedOnlyBatch(S - 1u, window + 1u, hBase + 8192u, true));
                    sync(hBase + 8192u, (S - 1u) * 32768u, true);
                    pleTicket = 0x5b000000u | io.nextPleTicket();
                    auto* mbRxPle = b.state + SCR_B_MB_RX.n + 16u;
                    memset(mbRxPle, 0, 64);
                    sync(mbRxPle, 64, true);
                    io.startAsyncPle(S - 1u, window + 1u, prevs + 1u, olders + 1u, eBase + 2048u, pleTicket, mbRxPle);
                } else {
                    if constexpr (HasEmbedBatchRep4<Device>::value) {
                        require(io.embedBatch(S - 1u, window + 1u, prevs + 1u, olders + 1u, hBase + 8192u,
                                              eBase + 2048u, true));
                    } else {
                        require(
                            io.embedBatch(S - 1u, window + 1u, prevs + 1u, olders + 1u, hBase + 8192u, eBase + 2048u));
                        for (u32 j = 1u; j < S; ++j) {
                            auto* hRow = hBase + 8192u * j;
                            for (u32 s = 1; s < 4; ++s)
                                memcpy(hRow + 2048u * s, hRow, 8192);
                        }
                    }
                    sync(hBase + 8192u, (S - 1u) * 32768u, true);
                    sync(eBase + 2048u, (S - 1u) * 8192u, true);
                }

                const bool defer = fold && S > 1u;
                auto* h = c.header;
                h[1] = static_cast<int32_t>(p.pos);
                h[23] = p.bank | ((defer || (p.pending.code & 16) || p.pending.taggedConv) ? 2 : 0);
                h[24] = 0;
                h[25] = p.pending.code;
                h[26] = p.pending.pos;
                h[27] = 0;
                h[28] = S;
                h[29] = static_cast<int32_t>(0x5a000000u | ++ticket);
                h[30] = static_cast<int32_t>(pleTicket);
                h[31] = 4;

                require(io.runMegaStep(b, S, draft.position(), package, lmOffset, eos, limit - p.emitted, window,
                                       p.last, p.older, &megaNeed_, megaDraftY_),
                        Error::Visibility);
                if (p.pos >= 4096u) {
                    u32 status[8];
                    memcpy(status, b.y + 10480, sizeof(status));
                    require(status[0] == p.pos && status[1] == S && status[2] == (sparse ? 10u : 0u) &&
                            status[3] == (p.pos / 4u) && !(status[4] | status[5] | status[6] | status[7]));
                }
                p.pending = {};
                for (u32 j = 0; j < S; ++j)
                    next[j] = token(10336 + j, 10344 + j);
                Step r = policy.decide(window, next, S);
                require(r.S == S && r.matched < S && r.E <= r.chainRows && r.chainRows && r.chainRows <= S &&
                        r.nextDraftAnchor < vocab && r.E && r.tentativeCount == 0u);
                for (u32 i = 0; i < r.E; ++i) {
                    require(r.emitted[i] < vocab);
                    if (r.emitted[i] == eos || p.emitted + i + 1 == limit) {
                        r.E = r.chainRows = i + 1;
                        r.nextDraftAnchor = r.emitted[i];
                        break;
                    }
                }
                memcpy(r.window, window, S * 4);
                memcpy(r.verified, next, S * 4);
                draft.syncMegaCommitted(r.E);
                if (r.E < S || defer)
                    p.pending = {r.E < S ? r.E : 16u | r.E, p.pos, tag && defer};
                r.rollbackCode = p.pending.code;
                r.rollbackPos = p.pending.pos;
                p.older = r.E >= 2 ? window[r.E - 2] : p.last;
                p.last = window[r.E - 1];
                p.anchor = r.emitted[r.E - 1];
                p.pos += r.E;
                p.emitted += r.E;
                p.bank ^= 1;
                ++p.histogram[S][r.E];
                draftAnchor = r.nextDraftAnchor;
                pendingE = chainRows = 0;
                if (megaNeed_ == 0u)
                    megaPrimed_ = false;
                failed = false;
                return r;
            }
        }
        bool ngramHitNonMega = false;
        if constexpr (HasNgramPreMatch<Device>::value) {
            if (!hold && need > 0u) {
                ngramHitNonMega = io.tryNgramPreMatch(draftAnchor, need, window + 1 + m, eos);
            }
        }
        const u32 draftNeed = ngramHitNonMega ? 0u : need;
        bool row0Staged = false;
        if constexpr (HasEmbedBatch<Device>::value && HasAnchorStage<Device>::value) {
            bool allowOverlap = true;
            if constexpr (HasTurboDraft<Device>::value)
                allowOverlap = io.turboDraft();
            if (!hold && draftNeed && pendingE == chainRows && allowOverlap) {
                // Stage draftX BEFORE joining winding-down target RunSync, then launch DFlash2
                // immediately on NPU; join target RunSync + stage row-0 emb/PLE in parallel with DFlash2!
                auto* taps = reinterpret_cast<float*>(b.state + SCR_DF2_TAP.n);
                if (chainRows)
                    sync(taps, chainRows * 10240 * 4, false);
                draft.prestageInputs(taps, pendingE, draftNeed, draftAnchor);
                if constexpr (!HasDeferredFinish<Target>::value) {
                    ensureTargetIdle();
                }
                const u32 ol0 = (p.last == eos) ? eos : p.older;
                auto* hBase = reinterpret_cast<float*>(b.state + batch[B_H].start.n / 4);
                auto* eBase = reinterpret_cast<float*>(b.state + batch[B_PLE_E].start.n / 4);
                io.armAnchorEmbed(window[0], p.last, ol0, hBase, eBase);
                require(draft.position() + pendingE == p.pos);
                draft.advance(taps, pendingE, chainRows, draftNeed, draftAnchor);
                pendingE = chainRows = 0;
                row0Staged = true;
            }
        }
        if (!row0Staged) {
            ensureTargetIdle();
            context(draftNeed);
        }
        if (draftNeed)
            require(io.select(b.draftY, draftNeed, draftAnchor, window + 1 + m));
        u32 pleTicket = 0;
        if constexpr (HasEmbedBatch<Device>::value) {
            u32 prevs[8]{}, olders[8]{};
            for (u32 j = 0; j < S; ++j) {
                const u32 pv = j ? window[j - 1] : p.last;
                const u32 ol = j >= 2 ? window[j - 2] : j ? p.last : p.older;
                prevs[j] = pv;
                olders[j] = (pv == eos) ? eos : ol;
            }
            auto* hBase = reinterpret_cast<float*>(b.state + batch[B_H].start.n / 4);
            auto* eBase = reinterpret_cast<float*>(b.state + batch[B_PLE_E].start.n / 4);
            const u32 first = row0Staged ? 1u : 0u;
            if (S > first) {
                bool launchedAsyncPle = false;
                if constexpr (HasAsyncPle<Device>::value) {
                    if (row0Staged && S > 1u && io.asyncPle()) {
                        // Wave B fast path: unpack ONLY main embeddings (~20 us), fire Target immediately,
                        // and overlap 16T FP8 PLE fetch with DFlash2 tail + Folded Rollback + Layer 0 (~2.8 ms)!
                        require(io.embedOnlyBatch(S - first, window + first, hBase + 8192 * first, true));
                        sync(hBase + 8192 * first, (S - first) * 32768, true);
                        pleTicket = 0x5b000000u | io.nextPleTicket();
                        auto* mbRxPle = b.state + SCR_B_MB_RX.n + 16u;
                        memset(mbRxPle, 0, 64);
                        sync(mbRxPle, 64, true);
                        io.startAsyncPle(S - first, window + first, prevs + first, olders + first, eBase + 2048 * first,
                                         pleTicket, mbRxPle);
                        launchedAsyncPle = true;
                    }
                }
                if (!launchedAsyncPle) {
                    if constexpr (HasEmbedBatchRep4<Device>::value) {
                        require(io.embedBatch(S - first, window + first, prevs + first, olders + first,
                                              hBase + 8192 * first, eBase + 2048 * first, true));
                    } else {
                        require(io.embedBatch(S - first, window + first, prevs + first, olders + first,
                                              hBase + 8192 * first, eBase + 2048 * first));
                        for (u32 j = first; j < S; ++j) {
                            auto* hRow = hBase + 8192 * j;
                            for (u32 s = 1; s < 4; ++s)
                                memcpy(hRow + 2048 * s, hRow, 8192);
                        }
                    }
                    sync(hBase + 8192 * first, (S - first) * 32768, true);
                    sync(eBase + 2048 * first, (S - first) * 8192, true);
                }
            }
        } else {
            for (u32 j = 0; j < S; ++j)
                input(window[j], j ? window[j - 1] : p.last, j >= 2 ? window[j - 2] : j ? p.last : p.older, j, false);
        }
        if (hold)
            holdRings(false);
        const bool defer = fold && S > 1;
        const bool overlapDraftTail = row0Staged && tag && !hold;
        dispatch(2, p.pos, S, p.bank | ((defer || (p.pending.code & 16) || p.pending.taggedConv) ? 2 : 0), p.pending,
                 tag, pleTicket, overlapDraftTail);
        p.pending = {};
        for (u32 j = 0; j < S; ++j)
            next[j] = token(10336 + j, 10344 + j);
        // Never expose a new verification outcome with displaced historical KV.
        if (draft.cursor() != draft.position())
            draft.drain();
        Step r = policy.decide(window, next, S);
        require(r.S == S && r.matched < S && r.E <= r.chainRows && r.chainRows && r.chainRows <= S &&
                r.nextDraftAnchor < vocab && (r.E || (hold && S > 1)) && r.tentativeCount < S);
        for (u32 i = 0; i < r.E; ++i) {
            require(r.emitted[i] < vocab);
            if (r.emitted[i] == eos || p.emitted + i + 1 == limit) {
                r.E = r.chainRows = i + 1;
                r.nextDraftAnchor = r.emitted[i];
                break;
            }
        }
        memcpy(r.window, window, S * 4);
        memcpy(r.verified, next, S * 4);
        if (!r.E)
            holdRings(true);
        else {
            if constexpr (HasFreeLongObserve<Device>::value) {
                io.observeAcceptedTokens(r.window, r.E);
            }
            if constexpr (HasNgramPreMatch<Device>::value) {
                io.observeNgramAccepted(r.window, r.E, r.matched);
            }
            if (r.E < S || defer)
                p.pending = {r.E < S ? r.E : 16u | r.E, p.pos, tag && defer};
            r.rollbackCode = p.pending.code;
            r.rollbackPos = p.pending.pos;
            p.older = r.E >= 2 ? window[r.E - 2] : p.last;
            p.last = window[r.E - 1];
            p.anchor = r.emitted[r.E - 1];
            p.pos += r.E;
            p.emitted += r.E;
            p.bank ^= 1;
            if (!fold)
                materialize();
        }
        ++p.histogram[S][r.E];
        draftAnchor = r.nextDraftAnchor;
        pendingE = r.E;
        chainRows = r.chainRows;
        failed = false;
        return r;
    }
};

struct GreedyPolicy {
    bool holds() const { return false; }
    u32 tentatives(u32*, u32) const { return 0; }
    Step decide(const u32* window, const u32* next, u32 S) const { return greedy(window, next, S); }
};
} // namespace dec70
