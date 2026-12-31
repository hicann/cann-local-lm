#pragma once
#include "../decode_v70/dec70_runner_w24_kidlv.h"
#include <chrono>
#include <cstdio>

namespace session70 {
using namespace pd70;

// M2 accepts only an admitted, reset generation. Fixture load must complete
// before hashing the immutable wire record; no prompt is synthesized with D.
struct Seed {
    const PdPersistentStateDescriptor& descriptor;
    const W24PlannerSnapshot* planner;
    const TocV4& toc;
    const DraftManifest &manifest, &trusted;
    const DraftEvidence& evidence;
    const Admission& admission;
    const ColdResetLedger& reset;
    const dec70::TrunkIndex* index;
    u64 trunkBytes;
};
struct Trial {
    u32 firstAnchor = 0, committed = 0, steps = 0, holds = 0, rollbacks = 0;
    u32 histogram[9][9]{}, matches[8]{};
    double seconds = 0;
    bool eos = false;
};

// Export discrete transitions. The consumer owns storage; neither a baseline
// nor a comparison callback is part of the production submission path.
struct Observation {
    dec70::Step step;
    u32 pos, bank, anchor, code, rollbackPos;
    Digest policyState;
};
struct Start {
    u64 generation;
    Board board;
    Package package;
    u32 C, L, budget, last, older, eos, sparse;
    Terminal terminal;
    bool hold;
    Digest model, toc, sidecars, draft, layout, policy, initialState;
};
struct Trajectory {
    Observation* data;
    u32 capacity, count = 0, anchor = UINT32_MAX;
    Digest finalState{};
    Start start{};
};

class Qwen4Session {
    const Bindings owner;
    SealedPdState seal;
    using Clock = std::chrono::steady_clock;
    template <class Runtime, class Target, class Policy>
    Trial drive(Runtime& io, Target& target, Policy& policy, const Seed& seed, Digest hash, Trajectory& record,
                bool folded, bool tagged)
    {
        const auto& d = seed.descriptor;
        dec70::DecodeRunner<Runtime, Target> runner(io, target, io.buffers(), seal, d, owner, seed.planner, hash,
                                                    seed.manifest.id);
        Trial trial{};
        record.anchor = trial.firstAnchor = runner.state().anchor;
        const auto start = Clock::now();
        io.deliverAnchor(trial.firstAnchor);
        trial.eos = trial.firstAnchor == d.eosId;
        while (!trial.eos && trial.committed < d.maxGenTokens) {
            require(record.count < record.capacity);
            const auto r = runner.verifyStep(8, policy, folded, tagged);
            const auto& p = runner.state();
            auto& o = record.data[record.count];
            o = {r, p.pos, p.bank, p.anchor, p.pending.code, p.pending.pos, io.policyDigest()};
            require(present(o.policyState));
            ++record.count;
            ++trial.steps;
            ++trial.histogram[r.S][r.E];
            ++trial.matches[r.matched];
            trial.holds += r.E == 0;
            trial.rollbacks += r.E < r.S;
            trial.committed += r.E;
            for (u32 i = 0; i < r.E; ++i)
                io.deliver(r.emitted[i]);
            trial.eos = p.anchor == d.eosId;
        }
        runner.drain();
        trial.seconds = std::chrono::duration<double>(Clock::now() - start).count();
        record.finalState = io.stateDigest(runner.state().pos, runner.state().bank);
        require(present(record.finalState), Error::Stale);
        return trial;
    }

public:
    explicit Qwen4Session(const Bindings& b) : owner(b), seal(b.generation) {}
    [[noreturn]] static void fullPrompt()
    {
        std::fputs("EMOE_UNIMPLEMENTED: full prompt producer not installed\n", stderr);
        std::abort();
    }
    // Runtime::loadSeed loads a verified multi-position fixture or checks the
    // all-zero nPf=0 handoff. It does not submit a target or draft executor.
    template <class Runtime>
    Trial runSeeded(Runtime& io, const Seed& s, Trajectory& out, bool hold = false)
    {
        try {
            const auto& d = s.descriptor;
            const bool w24 = owner.board == Board::W24;
            bool w3 = false, aw4 = false;
            if constexpr (dec70::HasW3Experts<Runtime>::value)
                w3 = io.w3Experts();
            if constexpr (dec70::HasAw4Attn<Runtime>::value)
                aw4 = io.aw4Attn();
            require(out.data && out.capacity && !out.count && (!hold || w24));
            const bool tocOk = w3 ? (aw4 ? dec70::validTocW3Aw4(s.toc, sizeof(s.toc)) :
                                           (dec70::validTocW3(s.toc, sizeof(s.toc)) ||
                                            (!w24 && validToc(s.toc, sizeof(s.toc))))) :
                                    validToc(s.toc, sizeof(s.toc));
            require(s.admission.ready() && s.reset.released && !s.reset.failed &&
                    s.reset.generation == owner.generation && matches(s.reset.policy, owner.policy) &&
                    validDescriptor(d, owner, s.planner, d.recordBytes, w3) && tocOk &&
                    matches(io.hash(&s.toc, sizeof(s.toc)), owner.toc) &&
                    validDraft(u32(s.manifest.id), &s.manifest, &s.trusted, s.evidence) &&
                    s.manifest.external[1].offset == (w24 ? 16777216u : 0u));
            if (w24) {
                require(s.index);
                if (w3)
                    s.index->validateW3(sizeof(*s.index), s.trunkBytes, io.bankSize(40));
                else
                    s.index->validate(sizeof(*s.index), s.trunkBytes, io.bankSize(40));
            } else
                require(!s.index && !s.trunkBytes);
            require(io.loadSeed(s, owner), Error::Visibility);
            out.start = {owner.generation,
                         owner.board,
                         s.manifest.id,
                         owner.C,
                         d.L,
                         d.maxGenTokens,
                         d.lastId,
                         d.olderId,
                         d.eosId,
                         d.sparse,
                         d.terminalMode,
                         hold,
                         owner.model,
                         owner.toc,
                         owner.sidecars,
                         owner.draft,
                         owner.layout,
                         owner.policy,
                         io.stateDigest(d.pos, d.gdnBank)};
            require(present(out.start.initialState), Error::Stale);
            seal.publish(d, owner, s.planner, d.recordBytes, io.recordDigest(d, s.planner), w3);
            const Digest acquired = io.recordDigest(d, s.planner);
            dec70::GreedyPolicy greedy;
            if (!w24)
                return drive(io, io, greedy, s, acquired, out, true, true);
            auto& source = io.experts();
            dec70::KidlvResponder<Runtime, decltype(source)> responder(io, source, owner.C, *s.planner, w3, aw4);
            if (hold) {
                dec70::R8Policy<decltype(responder)> policy(responder);
                return drive(io, responder, policy, s, acquired, out, false, false);
            }
            return drive(io, responder, greedy, s, acquired, out, true, false);
        } catch (...) {
            seal.poison();
            io.quarantine(owner.generation);
            throw;
        }
    }
};
} // namespace session70
