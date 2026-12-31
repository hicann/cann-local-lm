#pragma once
#include "../common_v70/qwen4_pd_abi.h"

namespace pf70 {
using namespace pd70;
constexpr B pf70_work_gm{452984832};
constexpr Span range(u64 from, u64 to, u64 unit = MiB)
{
    require(from < to);
    return {B{mul(from, unit)}, B{mul(to - from, unit)}};
}
constexpr Span PF70_H4_F32 = range(0, 128), PF70_XN_F16 = range(128, 192), PF70_A8_8K = range(192, 224);
constexpr Span PF70_A8_2K = range(224, 232), PF70_A8_4K = range(232, 248), PF70_PHASE_UNION = range(248, 344);
constexpr Span PF70_META = range(344, 352), PF70_DF2_TAP = range(352, 432);
constexpr Span work[] = {PF70_H4_F32, PF70_XN_F16,      PF70_A8_8K, PF70_A8_2K,
                         PF70_A8_4K,  PF70_PHASE_UNION, PF70_META,  PF70_DF2_TAP};
// GDN keeps both diagnostics until AO completes. Only QSA gates in XN.
constexpr Span RAW_O_F32 = PF70_XN_F16, QSA_GATED32 = PF70_XN_F16, AO_F32 = PF70_A8_8K;
constexpr Span GATED32 = range(248, 312), GDN_Z = range(312, 344);
static_assert(RAW_O_F32.size.n == 16 * 4096 * 256 * 4 && RAW_O_F32.end() <= AO_F32.start.n &&
              GATED32.start.n == PF70_PHASE_UNION.start.n && GATED32.end() == GDN_Z.start.n &&
              GDN_Z.size.n == 16 * 4096 * 256 * 2 && GDN_Z.end() == PF70_PHASE_UNION.end());
static_assert(layout(work, pf70_work_gm.n) && pf70_work_gm.n == workBytes.n && PF70_DF2_TAP.end() == workBytes.n);
static_assert(PF70_H4_F32.size.n == 4096 * 8192 * 4 && GATED32.size.n == 16 * 4096 * 256 * 4 &&
              AO_F32.size.n == 4096 * 2048 * 4 && PF70_DF2_TAP.size.n == 2048 * 5 * 2048 * 4);
// Each phase is relative to the same base. Ordered reuse only after last DMA reader.
namespace phase {
enum PleView { Embeddings, K, V, Gated, ConvIn, History };
constexpr Span PLE[] = {range(0, 32),           range(32, 34),          range(68, 69, MiB / 2),
                        range(69, 73, MiB / 2), range(73, 77, MiB / 2), range(77, 78, MiB / 2)};
enum HcView { Partial, D8, Reduction, MixedX, X16, UpTile };
constexpr Span HC[] = {range(0, 4), range(4, 5), range(5, 6), range(6, 38), range(38, 54), range(54, 55)};
constexpr Span GDN[] = {range(0, 96)}, QSA[] = {range(0, 72), range(72, 96)};
enum FfnView { Block, Input0, Input1, Output0, Output1, Reserved };
constexpr Span FFN[] = {range(0, 32), range(32, 40), range(40, 48), range(48, 64), range(64, 80), range(80, 96)};
enum DraftView { Fc, Key, Value, Rotary, Stripe };
constexpr Span Draft[] = {range(0, 16), range(16, 18), range(18, 20), range(20, 21), range(21, 22)};
constexpr Span Terminal[] = {range(0, 1), range(1, 2)}; // after HC, not concurrent with it
constexpr u64 U = PF70_PHASE_UNION.size.n;
static_assert(U == 96 * MiB && layout(PLE, U) && layout(HC, U) && layout(GDN, U) && layout(QSA, U) && layout(FFN, U) &&
              layout(Draft, U) && layout(Terminal, U));
static_assert(GDN[0].size.n == 48 * 4096 * 256 * 2 && QSA[0].size.n == 36 * 4096 * 256 * 2 &&
              PLE[ConvIn].size.n == 64 * 8192 * 4 && HC[MixedX].size.n == 4096 * 2048 * 4 && FFN[Reserved].end() == U &&
              Draft[Stripe].size.n >= 64 * (10240 + 2 * 80 * 4) && Terminal[0].size.n >= vocab * 4);
constexpr Span kb(u32 a, u32 b) { return range(a, b, KiB); }
enum MetaView {
    SC_8K,
    SC_2K,
    SC_4K,
    SC_F16,
    BA,
    Injection,
    Router,
    SharedGate,
    CSR,
    Window0,
    Window1,
    Counts,
    Fragment0,
    Fragment1,
    Status,
    Unused
};
constexpr Span meta[] = {kb(0, 16),      kb(16, 32),     kb(32, 48),     kb(48, 64),     kb(64, 1088),   kb(1088, 1152),
                         kb(1152, 5248), kb(5248, 5264), kb(5264, 5776), kb(5776, 5840), kb(5840, 5904), kb(5904, 5920),
                         kb(5920, 5984), kb(5984, 6048), kb(6048, 6064), kb(6064, 8192)};
struct Assignment {
    u32 token, expert, rank;
    float weight;
};
struct Window {
    u32 token, slot;
    float weight, inputScale;
};
struct Fragment {
    u32 slot, first, valid, padded;
};
static_assert(layout(meta, PF70_META.size.n) && meta[Unused].end() == PF70_META.size.n &&
              meta[CSR].size.n == 32768 * sizeof(Assignment) && meta[Window0].size.n == 4096 * sizeof(Window) &&
              meta[Fragment1].size.n == 4096 * sizeof(Fragment) && meta[Counts].size.n >= 4 * 257 * sizeof(u32));
constexpr Span index[] = {kb(0, 192), kb(192, 256), kb(256, 1408), kb(1408, 1696), kb(1696, 1728), kb(1728, 1856)};
constexpr Span temporary[] = {kb(0, 256), kb(256, 512), kb(512, 576), kb(576, 640)};
static_assert(layout(index, QSA[1].size.n) && index[2].size.n == 4608 * 64 * 4 && index[3].size.n == 4608 * 64 &&
              layout(temporary, MiB) && MiB <= PF70_A8_8K.size.n);
} // namespace phase
constexpr u64 kW4SymChunkBytes = pd70::sym4; // 135,168 B/ch (SymW4_B128, fmt=7, TOC v4/v6)
constexpr u64 kW4Aw4ChunkBytes = 139264ULL;  // 139,264 B/ch (FlexAda AW4_B128, fmt=9, TOC v7, unscaled 1.0*m_eff)
constexpr u64 kW4Aw4ChunkDelta = kW4Aw4ChunkBytes - kW4SymChunkBytes; // 4,096 B/ch
constexpr u64 attnChunkBytes(bool aw4Attn) { return aw4Attn ? kW4Aw4ChunkBytes : kW4SymChunkBytes; }
constexpr u64 postAttnTrunkShift(bool isGdn, bool aw4Attn)
{
    return aw4Attn ? ((isGdn ? 128ULL : 96ULL) * kW4Aw4ChunkDelta) : 0ULL;
}
constexpr u64 qsaKvTailShift(bool aw4Attn) { return aw4Attn ? (104ULL * kW4Aw4ChunkDelta) : 0ULL; }
constexpr u64 gdnSsmTrunkOffset(bool aw4Attn)
{
    return 128ULL * attnChunkBytes(aw4Attn) + 92ULL * pd70::w8 + 204800ULL;
}
constexpr u64 qsaQnormTrunkOffset(bool aw4Attn)
{
    return (441653248ULL - 2048ULL - pd70::slab) + qsaKvTailShift(aw4Attn);
}
constexpr u64 hcNormTrunkOffset(u32 layer, bool aw4Attn)
{
    const bool gdn = (layer % 4u != 3u);
    return (gdn ? 20471808ULL : 16146432ULL) + postAttnTrunkShift(gdn, aw4Attn);
}
constexpr u64 pleTrunkOffset(bool aw4Attn) { return 26417152ULL + qsaKvTailShift(aw4Attn); }
static_assert(kW4Aw4ChunkDelta == 4096ULL && postAttnTrunkShift(true, true) == 524288ULL &&
              postAttnTrunkShift(false, true) == 393216ULL && qsaKvTailShift(true) == 425984ULL &&
              gdnSsmTrunkOffset(false) == 29659136ULL && gdnSsmTrunkOffset(true) == 30183424ULL &&
              qsaQnormTrunkOffset(false) == 26415104ULL && qsaQnormTrunkOffset(true) == 26841088ULL &&
              hcNormTrunkOffset(0, true) == 20996096ULL && hcNormTrunkOffset(3, true) == 16539648ULL &&
              pleTrunkOffset(true) == 26843136ULL);

constexpr B apOffset(bool gdn, u32 p, u32 row, u32 c)
{
    require(p < (gdn ? 48u : 36u) && row < 4096 && c < 256);
    return {2 * ((p * 4096 + row) * 256 + c)};
}
constexpr F tapOffset(u32 prefix, u32 pos, u32 slot)
{
    const u32 start = prefix > 2048 ? prefix - 2048 : 0;
    require(prefix <= maxCtx && start <= pos && pos < prefix && slot < 5);
    return {(pos - start) * 10240 + slot * 2048};
}
template <class Panel>
constexpr void chunk64(u32 valid, Panel&& visit)
{
    require(valid && valid <= 4096);
    const u32 padded = (valid + 127u) & ~127u;
    for (u32 chunkOff = 0; chunkOff < padded; chunkOff += 64u) {
        if (chunkOff >= valid)
            continue;
        const u32 left = valid - chunkOff;
        visit(chunkOff, left < 64 ? left : 64);
    }
}
constexpr u32 lastLocal(u32 L, u32 lastChunkOrigin, u32 lastValid)
{
    require(L && L <= maxCtx - 8 && lastChunkOrigin <= L - 1 && lastChunkOrigin % 128 == 0 && lastValid <= 4096 &&
            L - lastChunkOrigin == lastValid);
    return (L - 1) - lastChunkOrigin;
}
constexpr u32 ceilDiv(u32 n, u32 d)
{
    require(d != 0);
    return n / d + (n % d != 0);
}
struct Profile {
    u32 cap, W, D, T;
};
constexpr bool qualifiedGeometry(Profile p)
{
    const auto power = [](u32 n, u32 high) { return n >= 128 && n <= high && !(n & (n - 1)); };
    return power(p.cap, 4096) && power(p.D, 2048) &&
           (p.W == 4096 || p.W == 3840 || p.W == 3072 || p.W == 2048 || p.W == 1024) &&
           8 * p.cap + 3840 <= 10 * (p.W - 48) &&
           (p.T == 970 || p.T == 485 || (p.T >= 1 && p.T <= 256 && !(p.T & (p.T - 1))));
}
struct Counts {
    u32 calls[6];
};
constexpr Counts watchdog(Profile p, u32 L, Terminal t, u64 sumWindows)
{
    require(validPrompt(L, 0, t) && qualifiedGeometry(p));
    const u32 n = L - (t == PF_PREFIX_S1), J = ceilDiv(n, p.cap);
    const u32 minCuts = (n / p.cap) * ceilDiv(8 * p.cap, p.W) + ceilDiv(8 * (n % p.cap), p.W);
    require(sumWindows >= 40 * minCuts && sumWindows <= 11 * 40 * J);
    return {{40 * J, 30 * J, 10 * J, 40 * J + u32(sumWindows), ceilDiv(n < 2048 ? n : 2048, p.D),
             t == PF_FULL_L ? ceilDiv(970, p.T) : 0}};
}
constexpr bool reconcile(Counts plan, Counts executor, Counts driver)
{
    for (u32 i = 0; i < 6; ++i)
        if (plan.calls[i] != executor.calls[i] || plan.calls[i] != driver.calls[i])
            return false;
    return true;
}
static_assert(lastLocal(7769, 4096, 3673) == 3672 &&
              watchdog({4096, 4096, 2048, 970}, 1, PF_PREFIX_S1, 0).calls[4] == 0);
static_assert(watchdog({4096, 4096, 2048, 485}, 7769, PF_FULL_L, 640).calls[3] == 720);

// ============================================================================
// Issue #15 8K-Chunk Single-Arena Geometry (WorkArena8K, 864 MiB <= 896 MiB)
// Proves how a single 864 MiB arena accommodates an 8,192-token Prefill chunk
// (eliminating the 2 x 432 MiB dual-arena split so 19 GiB Full-Resident 256K
// stays <= 17.4 GiB and 11 GiB Offload fits inside 16-18 borrowed cold slots).
// Standalone constexpr block: zero changes to the 4K layout or assertions above.
// ============================================================================
namespace WorkArena8K {
constexpr u32 kChunkTokens = 8192u;
constexpr B kCapBytes{864 * MiB};
constexpr B kCeilingBytes{896 * MiB};

// Primary 8,192-token working regions (exact 2x of 4K except fixed 2048-tok DF2_TAP = 80 MiB)
constexpr Span H4_F32 = range(0, 256);        // 256 MiB: 8192 * 8192 * 4 B (4 streams x 2048 x FP32)
constexpr Span XN_F16 = range(256, 384);      // 128 MiB: 8192 * 8192 * 2 B (aliases RAW_O_F32 & QSA_GATED32)
constexpr Span A8_8K = range(384, 448);       //  64 MiB: 8192 * 8192 * 1 B (aliases AO_F32 = 8192 * 2048 * 4 B)
constexpr Span A8_2K = range(448, 464);       //  16 MiB: 8192 * 2048 * 1 B
constexpr Span A8_4K = range(464, 496);       //  32 MiB: 8192 * 4096 * 1 B
constexpr Span PHASE_UNION = range(496, 688); // 192 MiB: phase-disjoint PLE/HC/GDN/QSA/FFN/Draft/Terminal union
constexpr Span META = range(688, 704);    //  16 MiB: 8K scales, BA, injection, router, CSR, windows, fragments, status
constexpr Span DF2_TAP = range(704, 784); //  80 MiB: fixed 2048 * 5 * 2048 * 4 B (last 2048 prompt tokens only)
constexpr Span KV4_SCRATCH = range(784, 788); //   4 MiB: Maleoon -> NPU contiguous FP16 [topK<=2048, 2, 256] K+V
constexpr Span KV4_STAGE = range(788, 796);   //   8 MiB: 8K chunk KV4 160B (5 MiB) + kblk_i8 (270 KiB) + topK idx
constexpr Span RESERVED = range(796, 864);    //  68 MiB: headroom to 864 MiB (== 2 x 432 MiB)

constexpr Span map[] = {H4_F32, XN_F16,  A8_8K,       A8_2K,     A8_4K,   PHASE_UNION,
                        META,   DF2_TAP, KV4_SCRATCH, KV4_STAGE, RESERVED};

// Phase-reused aliases matching 4K non-aliasing discipline
constexpr Span RAW_O_F32 = XN_F16;
constexpr Span QSA_GATED32 = XN_F16;
constexpr Span AO_F32 = A8_8K;
constexpr Span GATED32 = range(496, 624); // 128 MiB: 16 * 8192 * 256 * 4 B
constexpr Span GDN_Z = range(624, 688);   //  64 MiB: 16 * 8192 * 256 * 2 B

static_assert(kCapBytes.n == 2 * pf70_work_gm.n && kCapBytes.n <= kCeilingBytes.n);
static_assert(layout(map, kCapBytes.n) && RESERVED.end() == kCapBytes.n);
static_assert(H4_F32.size.n == u64(kChunkTokens) * 8192 * 4);
static_assert(XN_F16.size.n == u64(kChunkTokens) * 8192 * 2 && RAW_O_F32.size.n == 16ULL * kChunkTokens * 256 * 4);
static_assert(RAW_O_F32.end() <= AO_F32.start.n && AO_F32.size.n == u64(kChunkTokens) * 2048 * 4);
static_assert(A8_8K.size.n == u64(kChunkTokens) * 8192 && A8_2K.size.n == u64(kChunkTokens) * 2048 &&
              A8_4K.size.n == u64(kChunkTokens) * 4096);
static_assert(GATED32.start.n == PHASE_UNION.start.n && GATED32.end() == GDN_Z.start.n &&
              GATED32.size.n == 16ULL * kChunkTokens * 256 * 4 && GDN_Z.size.n == 16ULL * kChunkTokens * 256 * 2 &&
              GDN_Z.end() == PHASE_UNION.end());
static_assert(DF2_TAP.size.n == 2048ULL * 5 * 2048 * 4);
static_assert(KV4_SCRATCH.size.n == 2ULL * 2048 * 2 * 256 * 2);
static_assert(KV4_STAGE.size.n >= 2ULL * kChunkTokens * 2 * 160 + (kChunkTokens / 4) * 132ULL + 2048 * 4ULL);

// Phase union sub-layouts (relative to PHASE_UNION.start, U8K = 192 MiB)
constexpr u64 U8K = PHASE_UNION.size.n;
constexpr Span PLE[] = {range(0, 64), range(64, 68), range(68, 69), range(69, 73), range(73, 77), range(77, 78)};
constexpr Span HC[] = {range(0, 8), range(8, 10), range(10, 12), range(12, 76), range(76, 108), range(108, 110)};
constexpr Span GDN[] = {range(0, 192)};
constexpr Span QSA[] = {range(0, 144), range(144, 192)};
constexpr Span FFN[] = {range(0, 64), range(64, 80), range(80, 96), range(96, 128), range(128, 160), range(160, 192)};
constexpr Span Draft[] = {range(0, 16), range(16, 18), range(18, 20), range(20, 21), range(21, 22)};
constexpr Span Terminal[] = {range(0, 1), range(1, 2)};

static_assert(U8K == 192 * MiB && layout(PLE, U8K) && layout(HC, U8K) && layout(GDN, U8K) && layout(QSA, U8K) &&
              layout(FFN, U8K) && layout(Draft, U8K) && layout(Terminal, U8K));
static_assert(PLE[0].size.n == u64(kChunkTokens) * 2048 * 4 && HC[3].size.n == u64(kChunkTokens) * 2048 * 4 &&
              HC[4].size.n == u64(kChunkTokens) * 2048 * 2 && GDN[0].size.n == 48ULL * kChunkTokens * 256 * 2 &&
              QSA[0].size.n == 36ULL * kChunkTokens * 256 * 2 &&
              QSA[1].size.n >= 4ULL * kChunkTokens * 128 * 2 + KV4_SCRATCH.size.n &&
              FFN[0].size.n == u64(kChunkTokens) * 2048 * 4 && FFN[5].end() == U8K &&
              Draft[4].size.n >= 64 * (10240 + 2 * 80 * 4) && Terminal[0].size.n >= vocab * 4);

// 16 MiB META sub-layout for 8,192 tokens
constexpr Span meta[] = {
    phase::kb(0, 32),        phase::kb(32, 64),       phase::kb(64, 96),       phase::kb(96, 128),
    phase::kb(128, 2176),    phase::kb(2176, 2304),   phase::kb(2304, 10496),  phase::kb(10496, 10528),
    phase::kb(10528, 11552), phase::kb(11552, 11680), phase::kb(11680, 11808), phase::kb(11808, 11840),
    phase::kb(11840, 11968), phase::kb(11968, 12096), phase::kb(12096, 12128), phase::kb(12128, 16384)};
static_assert(layout(meta, META.size.n) && meta[15].end() == META.size.n && meta[0].size.n == kChunkTokens * 4 &&
              meta[6].size.n == u64(kChunkTokens) * 256 * 4 &&
              meta[8].size.n == 8ULL * kChunkTokens * sizeof(phase::Assignment) &&
              meta[9].size.n == u64(kChunkTokens) * sizeof(phase::Window) &&
              meta[13].size.n == u64(kChunkTokens) * sizeof(phase::Fragment) &&
              meta[11].size.n >= 4 * 257 * sizeof(u32));

// Active footprint vs borrowed cold expert slots across 40 layers (11 GiB Offload)
// and 256K Full-Resident memory ceiling (<= 17.4 GiB inside 19 GiB budget).
constexpr u64 kCoreBytes = DF2_TAP.end();        // 784 MiB (pure 8K chunk + fixed 80 MiB DF2_TAP)
constexpr u64 kActiveKv4Bytes = KV4_STAGE.end(); // 796 MiB (core + 4 MiB KV4 scratch + 8 MiB KV4 stage)
// Conservative W3_G128 lower-bound slot size (12 * 102,400 B packed chunks + 24 KiB base metadata = 1,253,376 B)
// used for the slot-borrow coverage bounds below. Actual TOC v6 on-device W3_G128_MTAIL slot stride is
// pd70::expertBytesW3Abi (12 * 102,400 B + 48 KiB MTAIL = 1,277,952 B), which is strictly larger (+24 KiB/slot).
constexpr u64 kExpertBytesW3G128 = 1253376ULL;                  // Conservative W3_G128 base slot (without full MTAIL)
constexpr u64 kExpertBytesW3G128Mtail = pd70::expertBytesW3Abi; // Actual TOC v6 W3_G128_MTAIL slot (1,277,952 B)
static_assert(kExpertBytesW3G128Mtail == 12ULL * 102400ULL + 49152ULL &&
              kExpertBytesW3G128Mtail == kExpertBytesW3G128 + 24ULL * KiB);
constexpr u64 kSlotBorrow40W3 = 40ULL * kExpertBytesW3G128; // 50,135,040 B (47.8125 MiB per borrowed slot/layer)
constexpr u64 kSlotBorrow40SymW4 = 40ULL * expertBytes;     // 64,880,640 B (61.875 MiB per borrowed slot/layer)
static_assert(kCoreBytes == 784 * MiB && kActiveKv4Bytes == 796 * MiB);
// 11 GiB Offload: 17 borrowed W3_G128 cold slots (812.8 MiB) cover the full 796 MiB active 8K+KV4 footprint;
// 18 W3_G128 slots give 860.6 MiB; 14-16 SymW4 slots (866.25-990 MiB) cover the entire 864 MiB nominal arena.
static_assert(16ULL * kSlotBorrow40W3 < kCoreBytes && 17ULL * kSlotBorrow40W3 >= kActiveKv4Bytes);
static_assert(18ULL * kSlotBorrow40W3 >= kActiveKv4Bytes && 18ULL * kSlotBorrow40W3 < kCapBytes.n);
static_assert(14ULL * kSlotBorrow40SymW4 >= kCapBytes.n && 16ULL * kSlotBorrow40SymW4 >= kCapBytes.n);
// Full-Resident 256K budget proof (19 GiB class, <= 17.4 GiB = 17,817 MiB):
constexpr u64 kKv4_256K_Bytes = 10ULL * 2 * 262144 * 2 * 160; // 1,600 MiB (256K x 10 QSA x K+V x 2 heads x 160 B)
constexpr u64 kKblk_256K_Bytes = 10ULL * 65536 * 132;         //  82.5 MiB (256K/4 x 10 QSA x 132 B/block)
constexpr u64 kW3FullResBytes = 40ULL * 256 * kExpertBytesW3G128 + 1187250176ULL + 266485760ULL;
constexpr u64 kMiscStateBytes = 768 * MiB; // GDN/PLE/RoPE/Qidx + Draft weights/state + runtime
constexpr u64 kTotal256KBytes = kW3FullResBytes + kKv4_256K_Bytes + kKblk_256K_Bytes + kMiscStateBytes + kCapBytes.n;
static_assert(kKv4_256K_Bytes == 1600 * MiB && kKblk_256K_Bytes * 2 == 165 * MiB);
static_assert(kTotal256KBytes <= 17817ULL * MiB); // ~16.54 GiB <= 17.40 GiB
} // namespace WorkArena8K
} // namespace pf70
