#pragma once
// Qwen4 v70 Rev 4. Wire records, geometry and host validation only. No operator dependencies.
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error v70 records require a little-endian host
#endif

namespace pd70 {
using u32 = uint32_t;
using u64 = uint64_t;
constexpr u64 KiB = 1024, MiB = 1024 * KiB;
constexpr u32 maxCtx = 18432, vocab = 248320, version = 4;
enum class Error { Invalid, Overflow, NoMemory, Stale, Visibility };
constexpr void require(bool ok, Error e = Error::Invalid)
{
    if (!ok)
        throw e;
}
constexpr u64 add(u64 a, u64 b)
{
    require(b <= UINT64_MAX - a, Error::Overflow);
    return a + b;
}
constexpr u64 mul(u64 a, u64 b)
{
    require(!a || b <= UINT64_MAX / a, Error::Overflow);
    return a * b;
}
constexpr u64 align(u64 n, u64 a)
{
    require(a && !(a & (a - 1)));
    return add(n, a - 1) & ~(a - 1);
}
constexpr bool fits(u64 off, u64 len, u64 cap) { return off <= cap && len <= cap - off; }
struct B {
    u64 n;
};
struct F {
    u64 n;
};
struct H {
    u64 n;
};
constexpr B bytes(F f) { return {mul(f.n, 4)}; }
constexpr B bytes(H h) { return {mul(h.n, 2)}; }
constexpr H halves(F f) { return {mul(f.n, 2)}; }
struct Span {
    B start, size;
    constexpr u64 end() const { return add(start.n, size.n); }
};
constexpr Span words(F off, F len) { return {bytes(off), bytes(len)}; }
template <size_t N>
constexpr bool layout(const Span (&map)[N], u64 limit, u64 base = 0, u64 alignment = 64)
{
    for (auto s : map) {
        if (!s.size.n || !fits(s.start.n, s.size.n, limit) || s.start.n < base || s.start.n % alignment ||
            s.size.n % alignment)
            return false;
        base = s.end(); // sorted, disjoint, including all earlier intervals
    }
    return true;
}

constexpr F pdWords{226492416}, gdnStride{548864}, ple{16465920}, PD_TERM_H_F32_OFF{26214400};
constexpr F ropeCos{40894464}, ropeSin{41484288}, qsa{46137344}, qidx{208666624};
constexpr F kraw{212860928}, kblk{213123072};
constexpr B pdBytes = bytes(pdWords), workBytes{432 * MiB}, draftStateBytes{16 * MiB};
constexpr Span terminal = words(PD_TERM_H_F32_OFF, F{8192});
// Opaque reservations: private names/aliases never enter a producer's ABI.
constexpr Span pdMap[] = {words(F{0}, F{30 * gdnStride.n}), words(ple, F{10 * 8192}),
                          words(F{24903680}, F{1310720}),   words(PD_TERM_H_F32_OFF, F{492032}),
                          words(F{26706432}, F{81920}),     words(F{26788352}, F{65536}),
                          words(F{26853888}, F{1966080}),   words(F{28835840}, F{7864320}),
                          words(F{36700160}, F{737280}),    words(F{37486592}, F{998400}),
                          words(F{38484992}, F{491520}),    words(F{39583744}, F{256}),
                          words(F{39584768}, F{16384}),     words(F{39601152}, F{32}),
                          words(F{39601184}, F{32}),        words(F{39845888}, F{81920}),
                          words(ropeCos, F{maxCtx * 32}),   words(ropeSin, F{maxCtx * 32}),
                          words(F{42205184}, F{2048}),      words(F{42207232}, F{2048}),
                          words(qsa, F{10 * maxCtx * 512}), words(qidx, F{3965456}),
                          words(kraw, F{10 * 16 * 128}),    words(kblk, F{10 * 4608 * 64})};
static_assert(layout(pdMap, pdBytes.n) && pdBytes.n == 864 * MiB && pdBytes.n == 905969664);
static_assert(pdMap[0].end() == bytes(ple).n && gdnStride.n == 24576 + 2 * 262144);
static_assert(terminal.start.n == 104857600 && terminal.end() <= pdMap[3].end());
static_assert(pdMap[16].end() == bytes(ropeSin).n && pdMap[20].end() == 536 * MiB);
static_assert(bytes(qsa).n == 176 * MiB && bytes(qidx).n == 796 * MiB && bytes(kraw).n == 812 * MiB &&
              bytes(kblk).n == 813 * MiB);
constexpr H fractalZn(u32 hv, u32 k, u32 v)
{
    require(hv < 32 && k < 128 && v < 128);
    return {hv * 16384u + (((k / 16 * 8 + v / 16) * 16 + v % 16) * 16 + k % 16)};
}
constexpr H gdnState(u32 g, u32 hv, u32 k, u32 v)
{
    require(g < 30);
    return {2 * (g * gdnStride.n + 24576) + fractalZn(hv, k, v).n};
}
constexpr F convRow(u32 g, u32 p)
{
    require(g < 30 && p < maxCtx);
    return {g * gdnStride.n + p % 3 * 8192};
}
constexpr F pleRow(u32 p)
{
    require(p < maxCtx);
    return {ple.n + p % 10 * 8192};
}
constexpr H kv(u32 i, bool isV, u32 p)
{
    require(i < 10 && p < maxCtx);
    return {2 * qsa.n + ((2 * i + isV) * maxCtx + p) * 512};
}
constexpr F rawKey(u32 i, u32 p)
{
    require(i < 10 && p < maxCtx);
    return {kraw.n + (16 * i + p % 16) * 128};
}
constexpr H blockKey(u32 i, u32 b, u32 valid)
{
    require(i < 10 && valid <= maxCtx && b < valid / 4);
    return {2 * kblk.n + (4608 * i + b) * 128};
}
static_assert(fractalZn(31, 127, 127).n == 524287 && bytes(kv(9, true, 18431)).n + 1024 == pdMap[20].end());

// ar_toc.bin <8I, 40*19Q, 4Q>. Generate the canonical image independently of the input.
struct ArTocHeader {
    u32 magic, version, nLayers, expStride, expUpOff, expDnOff, pleBank, pleOff;
};
struct ArLayerToc {
    u64 is_gdn, o_ba, o_bb, o_shgu, o_shd, o_han, o_had, o_hau, o_hfn, o_hfd, o_hfu, o_shg, o_rt;
    u64 extra[5], end;
};
struct TocV4 {
    ArTocHeader header;
    ArLayerToc layer[40];
    u64 outHc[4];
};
static_assert(sizeof(ArTocHeader) == 32 && sizeof(ArLayerToc) == 152 && sizeof(TocV4) == 6144);
constexpr u64 expertBytes = 1622016, slab = 256 * expertBytes, w8 = 132096, sym4 = 135168;
constexpr TocV4 canonicalToc()
{
    TocV4 t{
        {0x34365241, 4, 40, 1622016, 540672, 1081344, 3, 441653248}, {}, {262225920, 262258688, 264372224, 266485760}};
    for (u32 l = 0; l < 40; ++l) {
        u64 pos = slab;
        auto take = [&](u64 n) {
            u64 at = align(pos, 64);
            pos = add(at, n);
            return at;
        };
        const bool g = l % 4 != 3;
        auto& r = t.layer[l];
        r = {g,
             take((g ? 96 : 64) * sym4),
             take(32 * sym4),
             take(16 * w8),
             take(8 * w8),
             take(32768),
             take(16 * w8 + 65536),
             take(16 * w8),
             take(32768),
             take(16 * w8 + 65536),
             take(16 * w8),
             take(8192),
             take(4 * w8),
             {},
             0};
        const u64 gs[] = {128, 128, 131072, 512, 262144}, qs[] = {4 * sym4, 4 * sym4, 1024, 1024, 0};
        for (u32 i = 0; i < (g ? 5u : 4u); ++i)
            r.extra[i] = take(g ? gs[i] : qs[i]);
        if (l == 3)
            require(take(160 * w8 + 7 * 32768) == t.header.pleOff);
        r.end = align(pos, 64);
    }
    return t;
}
inline constexpr auto toc = canonicalToc();
static_assert(slab == 415236096 && 12 * sym4 == expertBytes && toc.layer[7].end == 441653248);
inline bool validToc(const TocV4& t, u64 len) { return len == sizeof(t) && !memcmp(&t, &toc, sizeof(t)); }
struct Digest {
    uint8_t data[32];
};
inline bool present(const Digest& d)
{
    constexpr Digest zero{};
    return memcmp(&d, &zero, 32) != 0;
}
inline bool matches(const Digest& d, const Digest& trusted) { return present(d) && !memcmp(&d, &trusted, 32); }
struct QidxHeader {
    u32 field[16];
};
constexpr QidxHeader qidxHeader{{0x58444951, 1, 10, 10, 4, 1, 128, 64, 4, 2048, 640, 768, 2048, 1586176, 10000000, 1}};
static_assert(sizeof(QidxHeader) == 64 && 64 + 10 * (12 * w8 + 1024) == pdMap[21].size.n);
inline bool validQidx(const QidxHeader& h, u64 len, Digest measured, Digest trusted)
{
    return len == 15861824 && !memcmp(&h, &qidxHeader, sizeof(h)) && matches(measured, trusted);
}

// Draft-only affine formats. A manifest is never itself a trust root.
enum class Package : u32 { HybridV2 = 0, AllW8 = 4, T57 = 8 };
enum class Encoding : u32 { W8G256, A256, A128, FP32 };
constexpr u64 draftCap = 270336000, auxBytes = 431104, auxCapacity = 131072 * 4;
constexpr u32 auxOffsets[] = {0, 2048, 2176, 2304, 10496, 12544, 20736};
constexpr u32 layerOffsets[][10] = {
    {0, 1056768, 5283840, 5812224, 6340608, 10567680, 11624448, 24305664, 36986880, 49668096},
    {0, 1056768, 3219456, 3489792, 3760128, 5922816, 6979584, 13467648, 19955712, 26443776},
    {0, 1056768, 3284992, 3563520, 3842048, 6070272, 7127040, 13811712, 20496384, 27181056}};
constexpr u32 payload(Package id)
{
    require(id == Package::HybridV2 || id == Package::AllW8 || id == Package::T57);
    return id == Package::HybridV2 ? 177106944 : id == Package::AllW8 ? 270004224 : 147574784;
}
struct Field {
    u32 offset, length;
    Encoding dtype;
};
constexpr Field draftField(Package id, u32 i)
{
    require(i < 47 && payload(id));
    const u32 sel = id == Package::T57 ? 11141120 : 21135360;
    if (!i)
        return {0, sel, id == Package::T57 ? Encoding::A128 : Encoding::W8G256};
    if (i == 1)
        return {sel, 528384, Encoding::W8G256};
    const u32 l = (i - 2) / 9, j = (i - 2) % 9;
    const u32 type = id == Package::T57 ? 2 : (id == Package::HybridV2 && l ? 1 : 0);
    const auto& r = layerOffsets[type];
    const u32 base = type == 1 ? 71331840 + (l - 1) * r[9] : sel + 528384 + l * r[9];
    return {base + r[j], r[j + 1] - r[j], j == 0 || j == 5 ? Encoding::W8G256 : Encoding(type)};
}
constexpr Field auxField(u32 i)
{
    require(i < 32);
    if (i < 2)
        return {8192 * i, 8192, Encoding::FP32};
    const u32 j = (i - 2) % 6;
    return {4 * (4096 + 20736 * ((i - 2) / 6) + auxOffsets[j]), 4 * (auxOffsets[j + 1] - auxOffsets[j]),
            Encoding::FP32};
}
constexpr bool draftGeometry(Package id)
{
    constexpr u32 spans[] = {8, 32, 4, 4, 32, 8, 96, 96, 96};
    u64 end = 0;
    for (u32 i = 0; i < 47; ++i) {
        const auto f = draftField(id, i);
        const u32 n = i == 0 ? 160 : i == 1 ? 4 : spans[(i - 2) % 9];
        const u64 len = f.dtype == Encoding::W8G256 ? n * w8 : n / 2 * (f.dtype == Encoding::A256 ? 135168 : 139264);
        if (end != f.offset || len != f.length)
            return false;
        end += len;
    }
    return end == payload(id) && end <= draftCap;
}
static_assert(draftGeometry(Package::HybridV2) && draftGeometry(Package::AllW8) && draftGeometry(Package::T57));
static_assert(auxField(31).offset + auxField(31).length == auxBytes);
struct TensorRecord {
    Field field;
    u32 sourceBits, minimumAncestorBits, sourceGroup, scaleFactor, padding;
    Digest sourceId, packedHash, sampleHash, lastGroupHash;
};
// Selector codebooks and the separately bound target LM are not covered by
// the raw-bank digest. Pin their source lineage and exported sample probes too.
struct ExternalWeight {
    Digest sourceId, exportRecord, sample, lastGroup;
    u32 originalBits, minimumAncestorBits, sourceGroup, layoutVersion;
    u64 offset, length;
};
struct DraftManifest {
    u32 schema, layoutVersion;
    Package id;
    u32 zeroTail;
    Digest checkpoint, calibration, revision, command, bank, aux, selector, lm;
    TensorRecord tensor[47 + 32];
    ExternalWeight external[2]; // selector codebooks, Bank-40 LM
};
static_assert(sizeof(Field) == 12 && sizeof(TensorRecord) == 160 && sizeof(ExternalWeight) == 160);
static_assert(sizeof(DraftManifest) == 16 + 8 * 32 + 79 * 160 + 2 * 160);
// Supplied by the loader, independently of parsed metadata: actual file digests,
// reference unpack/repack and value probes (including the last group) per field.
struct DraftEvidence {
    u64 fileBytes, compiledBytes, auxFileBytes, compiledAuxBytes;
    u64 verifiedZeroTail, verifiedAuxTail;
    Digest bank, aux, selector, lm;
    struct Probe {
        Digest repacked, sampled, lastGroup;
    } probe[79 + 2];
    u64 externalFileBytes[2];
};
inline bool validExternalWeight(const ExternalWeight& r, const DraftEvidence::Probe& p, u64 bytes)
{
    return present(r.sourceId) && r.minimumAncestorBits >= 4 && r.originalBits >= r.minimumAncestorBits &&
           r.originalBits <= 32 && (r.originalBits >= 16 || r.sourceGroup) && r.layoutVersion && r.length &&
           fits(r.offset, r.length, bytes) && matches(r.exportRecord, p.repacked) && matches(r.sample, p.sampled) &&
           matches(r.lastGroup, p.lastGroup);
}
inline bool validDraft(u32 flags, const DraftManifest* m, const DraftManifest* allowlisted, const DraftEvidence& e)
{
    if (!m || !allowlisted || m == allowlisted || m->schema != 1 || !m->layoutVersion || (flags & 12) == 12 ||
        (flags & 12) != u32(m->id) || memcmp(m, allowlisted, sizeof(*m)))
        return false;
    const auto n = payload(m->id);
    if ((e.fileBytes != n && e.fileBytes != draftCap) || e.fileBytes - n != m->zeroTail ||
        e.compiledBytes < e.fileBytes || e.compiledBytes > draftCap || e.verifiedZeroTail != e.compiledBytes - n ||
        e.auxFileBytes != auxBytes || e.compiledAuxBytes != auxCapacity ||
        e.verifiedAuxTail != auxCapacity - auxBytes || !present(m->checkpoint) || !present(m->calibration) ||
        !present(m->revision) || !present(m->command) || !matches(e.bank, m->bank) || !matches(e.aux, m->aux) ||
        !matches(e.selector, m->selector) || !matches(e.lm, m->lm))
        return false;
    if (m->external[1].length != toc.outHc[0] || (m->external[1].offset != 0 && m->external[1].offset != 16777216))
        return false;
    for (u32 i = 0; i < 2; ++i)
        if (!validExternalWeight(m->external[i], e.probe[79 + i], e.externalFileBytes[i]))
            return false;
    for (u32 i = 0; i < 79; ++i) {
        const auto& r = m->tensor[i];
        const auto f = i < 47 ? draftField(m->id, i) : auxField(i - 47);
        const u32 scale = f.dtype == Encoding::FP32 ? 1 : f.dtype == Encoding::A128 ? 512 : 64;
        const auto& p = e.probe[i];
        if (memcmp(&f, &r.field, sizeof(f)) || r.scaleFactor != scale || r.padding || !present(r.sourceId) ||
            r.minimumAncestorBits < 4 || r.minimumAncestorBits > r.sourceBits || r.sourceBits > 32 ||
            (r.sourceBits < 16 && !r.sourceGroup) || !matches(p.repacked, r.packedHash) ||
            !matches(p.sampled, r.sampleHash) || !matches(p.lastGroup, r.lastGroupHash))
            return false;
    }
    return true;
}

// Handoff: the optional planner follows the fixed portion, never a pointer in the record.
enum class Board : u32 { W24 = 24, W32 = 32 };
enum Terminal : u32 { PF_PREFIX_S1 = 1, PF_FULL_L = 2 };
constexpr u32 kW3OffloadMinSlots = 128, kW3OffloadMaxSlots = 224;
constexpr bool capacity(Board b, u32 c) { return b == Board::W24 ? c >= 192 && c <= 224 : b == Board::W32 && c == 256; }
constexpr bool capacityW3(Board b, u32 c)
{
    return b == Board::W24 ? c >= kW3OffloadMinSlots && c <= kW3OffloadMaxSlots : b == Board::W32 && c == 256;
}
constexpr bool capacityFor(Board b, u32 c, bool w3Offload) { return w3Offload ? capacityW3(b, c) : capacity(b, c); }
constexpr bool validPrompt(u64 L, u64 gen, Terminal t)
{
    if (!L || L > maxCtx - 8 || gen > maxCtx - 8 - L)
        return false;
    return t == PF_PREFIX_S1 || t == PF_FULL_L;
}
struct PlannerLayer {
    u64 epoch, strataPasses, generation, ages[224], slotGen[224];
    int32_t slot[224], inverse[256];
    float scores[256];
    u32 pins[7], pending, quarantined, inflight;
};
struct W24PlannerSnapshot {
    Digest policy;
    PlannerLayer layer[40];
};
struct Bindings {
    u64 generation, banks[41], state, draftState, draftBank;
    Digest model, toc, sidecars, draft, layout, policy;
    Board board;
    u32 C;
};
struct PdPersistentStateDescriptor {
    Bindings owner;
    u32 magic, abiVersion, recordBytes, plannerBytes, stateWords, draftWords, contextCapacity;
    u32 L, maxGenTokens, pos, ctxLen, validKv, validBlocks, gdnBank, sparse;
    u32 lastId, olderId, eosId, previousEos, anchorTok, complete;
    Terminal terminalMode;
};
static_assert(sizeof(Bindings) == 560 && sizeof(PdPersistentStateDescriptor) == 648 && sizeof(float) == 4);
static_assert(sizeof(PlannerLayer) == 6592 && sizeof(W24PlannerSnapshot) == 263712);
constexpr u32 sealMagic = 0x34374450;
inline bool validPlanner(const W24PlannerSnapshot& p, const Digest& policy, u32 C, u32 pos, bool w3Offload = false)
{
    if (!matches(p.policy, policy) || !capacityFor(Board::W24, C, w3Offload))
        return false;
    for (const auto& l : p.layer) {
        if (l.pending || l.quarantined || l.inflight || l.strataPasses != pos || l.epoch != 2 * pos)
            return false;
        u64 gen = 0;
        for (u32 s = 0; s < 224; ++s) {
            if (s >= C) {
                if (l.ages[s] || l.slotGen[s] || (l.pins[s / 32] & (1u << (s % 32))))
                    return false;
                continue;
            }
            if (w3Offload && l.slot[s] == -1) {
                if (l.ages[s] || (l.pins[s / 32] & (1u << (s % 32))) || l.slotGen[s] > pos + 1)
                    return false;
                gen += l.slotGen[s];
                continue;
            }
            const u32 e = static_cast<u32>(l.slot[s]);
            if (e >= 256 || u32(l.inverse[e]) != s || l.ages[s] > l.epoch || l.slotGen[s] > pos ||
                (!pos && (e != s || l.pins[s / 32])))
                return false;
            gen += l.slotGen[s];
        }
        if (gen != l.generation)
            return false;
        for (u32 e = 0; e < 256; ++e) {
            const auto s = l.inverse[e];
            if (s != -1 && (u32(s) >= C || l.slot[s] < 0 || u32(l.slot[s]) != e))
                return false;
            if (!(l.scores[e] >= 0 && l.scores[e] <= float(pos)))
                return false;
        }
    }
    return true;
}
inline bool validDescriptor(const PdPersistentStateDescriptor& d, const Bindings& expected, const W24PlannerSnapshot* p,
                            u64 len, bool w3Offload = false)
{
    const auto& o = d.owner;
    const bool w24 = o.board == Board::W24;
    if (len != sizeof(d) + (w24 ? sizeof(*p) : 0) || len != d.recordBytes || d.plannerBytes != len - sizeof(d) ||
        d.magic != sealMagic || d.abiVersion != version || !o.generation || memcmp(&o, &expected, sizeof(o)) ||
        !capacityFor(o.board, o.C, w3Offload) || !o.state || !o.draftState || !o.draftBank || !present(o.model) ||
        !present(o.toc) || !present(o.sidecars) || !present(o.draft) || !present(o.layout) || !present(o.policy) ||
        d.stateWords != pdWords.n || d.draftWords != 4194304 || d.contextCapacity != maxCtx ||
        !validPrompt(d.L, d.maxGenTokens, d.terminalMode))
        return false;
    if (o.state == o.draftState || o.state == o.draftBank || o.draftBank == o.draftState)
        return false;
    for (u32 i = 0; i < 41; ++i) {
        const u64 id = o.banks[i];
        if (!id || id == o.state || id == o.draftState || id == o.draftBank)
            return false;
        for (u32 j = 0; j < i; ++j)
            if (id == o.banks[j])
                return false;
    }
    const bool full = d.terminalMode == PF_FULL_L;
    return d.complete == 1 && !d.gdnBank && d.pos == d.L - !full && d.ctxLen == d.pos && d.validKv == d.pos &&
           d.sparse <= 1 && d.validBlocks == (d.sparse ? d.pos / 4 : 0) && d.lastId < vocab && d.olderId < vocab &&
           d.eosId < vocab && d.previousEos == (d.lastId == d.eosId) && (d.L > 1 || d.olderId == d.eosId) &&
           (full ? d.anchorTok < vocab : d.anchorTok == UINT32_MAX) &&
           (w24 ? p && validPlanner(*p, o.policy, o.C, d.pos, w3Offload) : !p);
}
// Local publication token, not serialized. One immutable backing record per generation.
class SealedPdState {
    enum : u32 { Empty, Publishing, Published, Consumed, Poisoned };
    u32 phase = Empty;
    const u64 generation;
    Digest recordHash{};

public:
    explicit SealedPdState(u64 g) : generation(g) { require(g != 0); }
    SealedPdState(const SealedPdState&) = delete;
    void poison() { __atomic_store_n(&phase, u32(Poisoned), __ATOMIC_RELEASE); }
    bool poisoned() const { return __atomic_load_n(&phase, __ATOMIC_ACQUIRE) == Poisoned; }
    void publish(const PdPersistentStateDescriptor& d, const Bindings& b, const W24PlannerSnapshot* p, u64 len,
                 Digest measured, bool w3Offload = false)
    {
        u32 from = Empty;
        if (!__atomic_compare_exchange_n(&phase, &from, Publishing, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED) ||
            generation != b.generation || !present(measured) || !validDescriptor(d, b, p, len, w3Offload)) {
            poison();
            throw Error::Invalid;
        }
        recordHash = measured;
        from = Publishing;
        if (!__atomic_compare_exchange_n(&phase, &from, Published, false, __ATOMIC_RELEASE, __ATOMIC_RELAXED))
            throw Error::Stale;
    }
    void consume(u64 g, Digest measured)
    {
        u32 from = Published;
        if (g != generation ||
            !__atomic_compare_exchange_n(&phase, &from, Consumed, false, __ATOMIC_ACQUIRE, __ATOMIC_RELAXED) ||
            !matches(measured, recordHash)) {
            poison();
            throw Error::Stale;
        }
    }
};

constexpr u64 expertBytesW3Abi = 1277952;
constexpr u64 bankBytes(Board b, u32 C, u32 l)
{
    require(capacity(b, C) && l <= 40);
    if (l == 40)
        return b == Board::W24 ? align(16777216 + 262225920 + 4096, 4096) : align(toc.outHc[3], 4096);
    return align(add(mul(C, expertBytes), toc.layer[l].end - slab), 4096);
}
constexpr u64 bankBytesFor(Board b, u32 C, u32 l, bool w3Offload)
{
    require(capacityFor(b, C, w3Offload) && l <= 40);
    if (l == 40)
        return b == Board::W24 ? align(16777216 + 262225920 + 4096, 4096) : align(toc.outHc[3], 4096);
    return align(add(mul(C, w3Offload ? expertBytesW3Abi : expertBytes), toc.layer[l].end - slab), 4096);
}
constexpr u64 bankTotal(Board b, u32 C)
{
    u64 sum = 0;
    for (u32 l = 0; l <= 40; ++l)
        sum = add(sum, bankBytes(b, C, l));
    return sum;
}
static_assert(bankTotal(Board::W32, 256) == 18063179776ULL && bankBytes(Board::W24, 192, 40) == 279007232);
// All variable costs are peak simultaneous physical obligations (including transient copies).
struct PeakCosts {
    u64 draftAllocation, codebooks, mappedWeights, sidecars, imports, executors, driver, cpuGpu, stacks, pinnedIo,
        planner, duplicates;
    bool bounded;
    Package package;
};
struct Available {
    u64 sample, KiB;
}; // strictly increasing sample ID, never a cached reading
// A sealed-state consumer can start without a producer arena. The default
// remains the full PD transaction; this is not a credit for freeing live work.
enum class LiveSet { Full, SeededDecode };
constexpr u64 reserveKiB(Board board)
{
    require(board == Board::W24 || board == Board::W32);
    return board == Board::W24 ? 1730151 : 1048576;
}
class Admission {
    enum Stage { Before, Allocating, Imported, Resident, Execute, Ready, Failed } stage = Before;
    const Board board;
    const u32 slots;
    u64 steps[63]{}, remaining = 0, last = 0;
    u32 cursor = 0, count = 0;
    void append(u64 n)
    {
        if (n) {
            require(count < 63);
            steps[count++] = n;
            remaining = add(remaining, n);
        }
    }
    void check(bool ok, Error e = Error::Invalid)
    {
        if (!ok) {
            stage = Failed;
            throw e;
        } // terminal: owner must unwind all allocations
    }
    void sample(Available a, u32 C)
    {
        check(C == slots && a.sample > last, Error::Stale);
        last = a.sample;
        const u64 reserve = reserveKiB(board);
        check(a.KiB >= reserve && remaining / 1024 + (remaining % 1024 != 0) <= a.KiB - reserve, Error::NoMemory);
    }

public:
    Admission(Board b, u32 C, PeakCosts p, LiveSet live = LiveSet::Full, bool w3Offload = false) : board(b), slots(C)
    {
        require(live == LiveSet::Full || live == LiveSet::SeededDecode);
        require(capacityFor(b, C, w3Offload) && p.bounded && p.draftAllocation >= payload(p.package) &&
                p.draftAllocation <= draftCap && p.codebooks && p.mappedWeights && p.executors && p.driver &&
                p.cpuGpu && p.stacks && (b != Board::W24 || (p.pinnedIo && p.planner >= sizeof(W24PlannerSnapshot))));
        for (u32 l = 0; l <= 40; ++l)
            append(bankBytesFor(b, C, l, w3Offload));
        const u64 tensors[] = {pdBytes.n,         draftStateBytes.n, live == LiveSet::Full ? workBytes.n : 0,
                               p.draftAllocation, auxCapacity,       4096 * 4,
                               11264 * 4,         11264 * 4,         256 * 4,
                               98304 * 4,         20480 * 4};
        for (auto n : tensors)
            append(align(n, 4096));
        const u64 other[] = {p.codebooks, p.mappedWeights, p.sidecars, p.imports, p.executors, p.driver,
                             p.cpuGpu,    p.stacks,        p.pinnedIo, p.planner, p.duplicates};
        for (auto n : other)
            append(n);
    }
    u64 remainingBytes() const { return remaining; }
    bool ready() const { return stage == Ready; }
    bool failed() const { return stage == Failed; }
    bool outstanding() const { return cursor < count; }
    u64 before(Available a, u32 C)
    {
        check(stage == Before && outstanding());
        sample(a, C);
        stage = Allocating;
        return steps[cursor];
    }
    void charged(Available a, u32 C, u64 actual, u64 confirmed, bool synced)
    {
        check(stage == Allocating && synced && actual == steps[cursor] && confirmed <= actual);
        remaining -= confirmed; // reclaimable pages remain a liability through execution
        sample(a, C);
        stage = Imported;
    }
    void afterImport(Available a, u32 C, bool visible)
    {
        check(stage == Imported && visible, Error::Visibility);
        sample(a, C);
        stage = ++cursor < count ? Before : Resident;
    }
    void finishResidency(Available a, u32 C)
    {
        check(stage == Resident);
        sample(a, C);
        stage = Execute;
    }
    void beforeExecution(Available a, u32 C)
    {
        check(stage == Execute);
        sample(a, C);
        stage = Ready;
    }
};

// Cold reset: immutable islands are excluded only when actually installed. Include gaps/tails.
enum class Arena : u32 {
    State,
    Work,
    Draft,
    Cmd,
    X,
    Y,
    DraftCmd,
    DraftX,
    DraftY,
    HostSession,
    HostLookups,
    HostPlanner,
    SeedSlots
};
struct ResetEntry {
    Arena arena;
    u64 offset, length;
    Digest checksum;
};
struct ResetPlan {
    ResetEntry entries[16]{};
    u32 count = 0;
    constexpr void span(Arena a, u64 end, u64 start = 0)
    {
        require(end > start && count < 16);
        entries[count++] = {a, start, end - start, {}};
    }
};
constexpr ResetPlan coldRanges(bool indexed, Board b, u32 C, u64 sessionBytes, u64 lookupBytes,
                               LiveSet live = LiveSet::Full, bool w3Offload = false)
{
    require(capacityFor(b, C, w3Offload) && (live == LiveSet::Full || live == LiveSet::SeededDecode));
    ResetPlan p{};
    p.span(Arena::State, bytes(ropeCos).n);
    p.span(Arena::State, indexed ? bytes(qidx).n : pdBytes.n, pdMap[17].end());
    if (indexed)
        p.span(Arena::State, pdBytes.n, pdMap[21].end());
    if (live == LiveSet::Full)
        p.span(Arena::Work, workBytes.n);
    p.span(Arena::Draft, draftStateBytes.n);
    p.span(Arena::Cmd, 4096 * 4);
    p.span(Arena::X, 11264 * 4);
    p.span(Arena::Y, 11264 * 4);
    p.span(Arena::DraftCmd, 256 * 4);
    p.span(Arena::DraftX, 98304 * 4);
    p.span(Arena::DraftY, 20480 * 4);
    p.span(Arena::HostSession, sessionBytes);
    p.span(Arena::HostLookups, lookupBytes);
    if (b == Board::W24) {
        p.span(Arena::HostPlanner, sizeof(W24PlannerSnapshot));
        p.span(Arena::SeedSlots, mul(40u, mul(C, w3Offload ? expertBytesW3Abi : expertBytes)));
    }
    return p;
}
struct DrainProof {
    bool stopped, joined, feedback, gpu, npu, responder, cpuOwned;
};
// Session-side inspections, in addition to the byte checksums. In particular a
// zero table is not evidence that an external worker or lookup cache is idle.
struct ColdProof {
    bool positionsAndBanks, rollbackAndTaps, tentativeAndHold, countersAndTickets;
    bool cachesAndHistory, noPendingIo, noPrewarm, samplerSeed, plannerSeed;
    bool commandsReinstalled, cleanAndFenced;
};
struct ColdResetLedger {
    u64 generation;
    Digest policy, immutable;
    ResetPlan log;
    u32 next = 0;
    bool failed = false, released = false;
    ColdResetLedger(u64 g, Digest pol, Digest hashes, bool indexed, Board b, u32 C, u64 sessionBytes, u64 lookupBytes,
                    DrainProof d, LiveSet live = LiveSet::Full, bool w3Offload = false)
        : generation(g),
          policy(pol),
          immutable(hashes),
          log(coldRanges(indexed, b, C, sessionBytes, lookupBytes, live, w3Offload))
    {
        require(g && present(pol) && present(hashes) &&
                    log.count == (12u + indexed + 2u * (b == Board::W24) - (live == LiveSet::SeededDecode)) &&
                    d.stopped && d.joined && d.feedback && d.gpu && d.npu && d.responder && d.cpuOwned,
                Error::Visibility);
    }
    void record(ResetEntry e, Digest zeroOrSeed)
    {
        if (!failed && next < log.count) {
            auto& s = log.entries[next];
            if (e.arena == s.arena && e.offset == s.offset && e.length == s.length && matches(e.checksum, zeroOrSeed)) {
                s = e;
                ++next;
                return;
            }
        }
        failed = true;
        throw Error::Invalid;
    }
    ColdProof checks{};
    void release(Digest after, ColdProof verified)
    {
        checks = verified;
        if (failed || released || next != log.count || !matches(after, immutable) || !checks.positionsAndBanks ||
            !checks.rollbackAndTaps || !checks.tentativeAndHold || !checks.countersAndTickets ||
            !checks.cachesAndHistory || !checks.noPendingIo || !checks.noPrewarm || !checks.samplerSeed ||
            !checks.plannerSeed || !checks.commandsReinstalled || !checks.cleanAndFenced) {
            failed = true;
            throw Error::Visibility;
        }
        released = true;
    }
};
} // namespace pd70
