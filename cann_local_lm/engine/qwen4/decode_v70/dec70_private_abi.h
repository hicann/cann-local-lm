#pragma once
#include "../common_v70/qwen4_pd_abi.h"

namespace dec70 {
using namespace pd70;
constexpr F SCR_BASE{24903680};
constexpr Span singleView(u32 relative, u32 size) { return words(F{SCR_BASE.n + relative}, F{size}); }
enum Single { XN, QKVZ, CONV, NORM, GHEAD, BLK, SH, X, LORA, Y_TMP, KCUR, VCUR, PLE_E, PLE_K, PLE_V, PLE_G };
constexpr Span single[] = {
    singleView(0, 8192),     singleView(8192, 12288),  singleView(20480, 8192), singleView(28672, 4096),
    singleView(32768, 4096), singleView(36864, 2048),  singleView(38912, 2048), singleView(40960, 2048),
    singleView(43008, 512),  singleView(45056, 16384), singleView(61440, 512),  singleView(61952, 512),
    singleView(62464, 2048), singleView(64512, 8192),  singleView(72704, 2048), singleView(74752, 8192)};
enum Batch { B_H, B_XN, B_LORA, B_X, B_QKVZ, B_KCUR, B_VCUR, B_BA, B_BLK, B_MGU, B_MSWIGLU, B_PLE_E, B_HWIDE, B_YOUT };
constexpr Span batch[] = {words(F{26214400}, F{65536}), words(F{26279936}, F{65536}), words(F{26345472}, F{4096}),
                          words(F{26349568}, F{16384}), words(F{26365952}, F{98304}), words(F{26464256}, F{4096}),
                          words(F{26468352}, F{4096}),  words(F{26472448}, F{512}),   words(F{26472960}, F{16384}),
                          words(F{26489344}, F{73728}), words(F{26563072}, F{36864}), words(F{26599936}, F{16384}),
                          words(F{26616320}, F{65536}), words(F{26681856}, F{24576})};
static_assert(layout(single, pdMap[2].end(), pdMap[2].start.n) && single[PLE_G].end() == 4 * (24903680 + 82944));
static_assert(layout(batch, pdMap[3].end(), pdMap[3].start.n) && batch[B_H].start.n == terminal.start.n &&
              batch[B_H].size.n == 8 * terminal.size.n && batch[B_YOUT].end() == pdMap[3].end());
constexpr F SCR_B_PLE_SNAP{26706432}, SCR_B_PLE_RPL{26788352}, SCR_B_CONV_RPL{26853888};
constexpr F SCR_B_GDN_SNAP{28835840}, SCR_B_CONV_SNAP{36700160}, SCR_B_GDN_RPL{37486592};
constexpr F SCR_B_GDN_FULL{38484992}, SCR_B_MOE_META{39583744}, SCR_B_MOE_CPU{39584768};
constexpr F SCR_B_MB_TX{39601152}, SCR_B_MB_RX{39601184}, SCR_DF2_TAP{39845888};
constexpr F SCR_B_KIDLV_TX{42205184}, SCR_B_KIDLV_RX{42207232};
constexpr Span rollback[] = {words(SCR_B_PLE_SNAP, F{10 * 8192}),
                             words(SCR_B_PLE_RPL, F{8 * 8192}),
                             words(SCR_B_CONV_RPL, F{30 * 8 * 8192}),
                             words(SCR_B_GDN_SNAP, F{30 * 262144}),
                             words(SCR_B_CONV_SNAP, F{30 * 24576}),
                             words(SCR_B_GDN_RPL, F{30 * 33280}),
                             words(SCR_B_GDN_FULL, F{30 * 16384}),
                             words(SCR_B_MOE_META, F{256}),
                             words(SCR_B_MOE_CPU, F{16384}),
                             words(SCR_B_MB_TX, F{32}),
                             words(SCR_B_MB_RX, F{32}),
                             words(SCR_DF2_TAP, F{8 * 5 * 2048}),
                             words(SCR_B_KIDLV_TX, F{2048}),
                             words(SCR_B_KIDLV_RX, F{2048})};
constexpr Span lowRank[] = {words(F{0}, F{16384}), words(F{16384}, F{16384}), words(F{32768}, F{256})};
constexpr bool matchesReservations()
{
    for (u32 i = 0; i < 14; ++i) {
        const auto s = pdMap[i + (i < 12 ? 4 : 6)]; // immutable rotary tables are not scratch
        if (s.start.n != rollback[i].start.n || s.end() != rollback[i].end())
            return false;
    }
    return true;
}
static_assert(matchesReservations() && layout(rollback, bytes(qsa).n, pdMap[3].end()) && layout(lowRank, 33280 * 4));
static_assert(rollback[6].end() == 38976512 * 4 && rollback[6].size.n == 1966080 && rollback[11].size.n == 320 * KiB);
constexpr H snapshot(u32 g, u32 hv, u32 k, u32 v)
{
    require(g < 30);
    return {halves(SCR_B_GDN_SNAP).n + 524288 * g + fractalZn(hv, k, v).n};
}

constexpr F cmd{4096}, x_in{11264}, y_out{11264};
constexpr Span command[] = {words(F{0}, F{32}), words(F{32}, F{40 * 64})};
constexpr Span inputs[] = {words(F{0}, F{8192}), words(F{8192}, F{32}), words(F{8224}, F{32}), words(F{8256}, F{2048})};
enum Output { Stats, BatchIds, BatchLogits, Profile, SparseStatus, ExpertDetail, TaggedCompletion };
constexpr Span outputs[] = {words(F{10304}, F{32}), words(F{10336}, F{8}), words(F{10344}, F{8}),
                            words(F{10432}, F{48}), words(F{10480}, F{8}), words(F{10488}, F{8}),
                            words(F{10496}, F{8})};
constexpr F singleToken{10320}, singleLogit{10321};
static_assert(layout(command, bytes(cmd).n) && layout(inputs, bytes(x_in).n) && inputs[3].end() == 10304 * 4);
// Output ABI includes half-cache-line and scalar subviews, not independent DMA allocations.
static_assert(layout(outputs, bytes(y_out).n, 0, 32) && bytes(singleToken).n >= outputs[Stats].start.n &&
              bytes(singleLogit).n + 4 <= outputs[Stats].end());
// §6.1 cold command image. Dynamic dispatch/rollback fields are not part
// of a seal and must still be zero when binding a newly admitted generation.
struct TargetCommand {
    int32_t header[32], layer[40][64], reserved[4096 - 32 - 40 * 64];
};
static_assert(sizeof(TargetCommand) == bytes(cmd).n && offsetof(TargetCommand, layer) == 128);
constexpr int32_t trunkOffset(Board b, u32 C, u32 l, u64 offset, u64 length)
{
    require(l < 40 && capacity(b, C) && offset >= slab && length && fits(offset, length, toc.layer[l].end));
    const u64 relocated = add(mul(C, expertBytes), offset - slab);
    require(relocated <= INT32_MAX && fits(relocated, length, bankBytes(b, C, l)));
    return static_cast<int32_t>(relocated);
}
constexpr TargetCommand initialCommand(Board b, u32 C, u32 pos, bool sparse)
{
    require(capacity(b, C) && pos <= maxCtx - 8);
    TargetCommand c{};
    const bool w24 = b == Board::W24;
    auto* h = c.header;
    h[0] = 40;
    h[1] = pos;
    h[2] = maxCtx;
    h[3] = 1 | 2 | 2048 | 4096 | 65536 | (sparse ? 524288 | 1048576 : 0);
    h[4] = 40;
    for (u32 i = 0; i < 3; ++i)
        h[5 + i] = static_cast<int32_t>(toc.outHc[i] - (w24 ? toc.outHc[0] : 0));
    h[8] = 10;
    h[9] = 40;
    h[10] = w24 ? 16777216 : 0;
    h[11] = 970;
    h[12] = 7;
    h[13] = 3;
    h[14] = trunkOffset(b, C, 3, toc.header.pleOff, toc.layer[3].end - toc.header.pleOff);
    h[15] = ple.n;
    h[16] = 2;
    h[17] = 10;
    h[19] = w24 ? 128 : 0;
    h[21] = 970;
    u32 g = 0;
    for (u32 l = 0; l < 40; ++l) {
        const auto& r = toc.layer[l];
        const u32 i = l / 4;
        auto* a = c.layer[l];
        a[0] = r.is_gdn;
        a[1] = a[2] = l;
        a[3] = static_cast<int32_t>(r.is_gdn ? g++ * gdnStride.n : qsa.n + i * maxCtx * 512);
        a[4] = 10 | (10 << 8);
        a[5] = a[6] = a[9] = a[10] = 7;
        a[7] = 10;
        a[8] = r.is_gdn ? 1 : 7;
        a[12] = toc.header.expStride;
        a[13] = toc.header.expUpOff;
        a[14] = toc.header.expDnOff;
        const u64 fields[] = {r.o_han,    r.o_had,           r.o_hau,    r.o_ba,  r.o_bb,  r.extra[0], r.extra[1],
                              r.extra[2], r.extra[3],        r.extra[4], r.o_hfn, r.o_hfd, r.o_hfu,    r.o_shg,
                              r.o_shgu,   r.o_shgu + 8 * w8, r.o_shd,    r.o_rt};
        for (u32 j = 0; j < 18; ++j)
            if (fields[j])
                a[15 + j] = trunkOffset(b, C, l, fields[j], 64);
        a[33] = 10;
        if (sparse && !r.is_gdn) {
            a[34] = 255;
            a[35] = static_cast<int32_t>(bytes(qidx).n + 64 + i * 1586176);
            a[36] = static_cast<int32_t>(kblk.n + i * 4608 * 64);
        }
    }
    return c;
}
inline bool validInitialCommand(const TocV4& t, u64 tocBytes, const TargetCommand& actual, Board b, u32 C, u32 pos,
                                bool sparse)
{
    if (!validToc(t, tocBytes) || !capacity(b, C) || pos > maxCtx - 8)
        return false;
    const auto expected = initialCommand(b, C, pos, sparse);
    return !memcmp(&expected, &actual, sizeof(actual));
}
static_assert(initialCommand(Board::W24, 192, 0, true).layer[3][24] == 0 &&
              initialCommand(Board::W32, 256, 0, false).layer[39][3] == 46137344 + 9 * 18432 * 512);

// Lossless W3_G128_MTAIL (TOC v6, fmt=11, 1,277,952 B/expert, 13.54 GiB total 41-bank footprint).
constexpr u64 expertBytesW3 = 1277952, slabW3 = 256 * expertBytesW3;
constexpr TocV4 canonicalTocW3()
{
    TocV4 t{
        {0x34365241, 6, 40, 1277952, 409600, 819200, 3, 353572864}, {}, {262225920, 262258688, 264372224, 266485760}};
    for (u32 l = 0; l < 40; ++l) {
        u64 pos = slabW3;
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
inline constexpr auto tocW3 = canonicalTocW3();
static_assert(slabW3 == 327155712 && tocW3.layer[0].end == 357208832 && tocW3.layer[3].end == 374937600 &&
              tocW3.layer[7].end == 353572864);
inline bool validTocW3(const TocV4& t, u64 len) { return len == sizeof(t) && !memcmp(&t, &tocW3, sizeof(t)); }
constexpr u64 bankBytesW3(Board b, u32 C, u32 l)
{
    require(capacityW3(b, C) && l <= 40);
    if (l == 40)
        return b == Board::W24 ? align(16777216 + 262225920 + 4096, 4096) : align(tocW3.outHc[3], 4096);
    return align(add(mul(C, expertBytesW3), tocW3.layer[l].end - slabW3), 4096);
}
constexpr u64 bankTotalW3(Board b, u32 C)
{
    u64 sum = 0;
    for (u32 l = 0; l <= 40; ++l)
        sum = add(sum, bankBytesW3(b, C, l));
    return sum;
}
static_assert(bankTotalW3(Board::W32, 256) == 14539964416ULL);
static_assert(bankTotalW3(Board::W24, 128) == 8009371648ULL && bankTotalW3(Board::W24, 136) == 8418316288ULL &&
              bankTotalW3(Board::W24, 144) == 8827260928ULL && bankTotalW3(Board::W24, 192) == 11280928768ULL &&
              bankTotalW3(Board::W24, 224) == 12916707328ULL);
constexpr int32_t trunkOffsetW3(Board b, u32 C, u32 l, u64 offset, u64 length)
{
    require(l < 40 && capacityW3(b, C) && offset >= slabW3 && length && fits(offset, length, tocW3.layer[l].end));
    const u64 relocated = add(mul(C, expertBytesW3), offset - slabW3);
    require(relocated <= INT32_MAX && fits(relocated, length, bankBytesW3(b, C, l)));
    return static_cast<int32_t>(relocated);
}
constexpr TargetCommand initialCommandW3(Board b, u32 C, u32 pos, bool sparse)
{
    require(capacityW3(b, C) && pos <= maxCtx - 8);
    TargetCommand c{};
    const bool w24 = b == Board::W24;
    auto* h = c.header;
    h[0] = 40;
    h[1] = pos;
    h[2] = maxCtx;
    h[3] = 1 | 2 | 2048 | 4096 | 65536 | (sparse ? 524288 | 1048576 : 0);
    h[4] = 40;
    for (u32 i = 0; i < 3; ++i)
        h[5 + i] = static_cast<int32_t>(tocW3.outHc[i] - (w24 ? tocW3.outHc[0] : 0));
    h[8] = 10;
    h[9] = 40;
    h[10] = w24 ? 16777216 : 0;
    h[11] = 970;
    h[12] = 7;
    h[13] = 3;
    h[14] = trunkOffsetW3(b, C, 3, tocW3.header.pleOff, tocW3.layer[3].end - tocW3.header.pleOff);
    h[15] = ple.n;
    h[16] = 2;
    h[17] = 10;
    h[19] = w24 ? 128 : 0;
    h[21] = 970;
    u32 g = 0;
    for (u32 l = 0; l < 40; ++l) {
        const auto& r = tocW3.layer[l];
        const u32 i = l / 4;
        auto* a = c.layer[l];
        a[0] = r.is_gdn;
        a[1] = a[2] = l;
        a[3] = static_cast<int32_t>(r.is_gdn ? g++ * gdnStride.n : qsa.n + i * maxCtx * 512);
        a[4] = 10 | (10 << 8);
        a[5] = a[6] = 7;
        a[7] = 10;
        a[8] = r.is_gdn ? 1 : 7;
        a[9] = a[10] = 11;
        a[12] = tocW3.header.expStride;
        a[13] = tocW3.header.expUpOff;
        a[14] = tocW3.header.expDnOff;
        const u64 fields[] = {r.o_han,    r.o_had,           r.o_hau,    r.o_ba,  r.o_bb,  r.extra[0], r.extra[1],
                              r.extra[2], r.extra[3],        r.extra[4], r.o_hfn, r.o_hfd, r.o_hfu,    r.o_shg,
                              r.o_shgu,   r.o_shgu + 8 * w8, r.o_shd,    r.o_rt};
        for (u32 j = 0; j < 18; ++j)
            if (fields[j])
                a[15 + j] = trunkOffsetW3(b, C, l, fields[j], 64);
        a[33] = 10;
        if (sparse && !r.is_gdn) {
            a[34] = 255;
            a[35] = static_cast<int32_t>(bytes(qidx).n + 64 + i * 1586176);
            a[36] = static_cast<int32_t>(kblk.n + i * 4608 * 64);
        }
    }
    return c;
}
inline bool validInitialCommandW3(const TocV4& t, u64 tocBytes, const TargetCommand& actual, Board b, u32 C, u32 pos,
                                  bool sparse)
{
    if (!validTocW3(t, tocBytes) || !capacityW3(b, C) || pos > maxCtx - 8)
        return false;
    const auto expected = initialCommandW3(b, C, pos, sparse);
    return !memcmp(&expected, &actual, sizeof(actual));
}
static_assert(initialCommandW3(Board::W32, 256, 0, false).layer[0][9] == 11 &&
              initialCommandW3(Board::W32, 256, 0, false).layer[0][12] == 1277952 &&
              initialCommandW3(Board::W32, 256, 0, false).layer[0][18] == 327155712 &&
              initialCommandW3(Board::W24, 136, 0, true).header[19] == 128 &&
              initialCommandW3(Board::W24, 136, 0, true).layer[0][18] == 136 * 1277952 &&
              initialCommandW3(Board::W24, 144, 0, true).layer[0][18] == 144 * 1277952);

// Lossless W3_G128_MTAIL + FlexAda AW4_B128 Target Attention (TOC v7, fmt=9, 139,264 B/ch).
// Keeps TOC v6 (SymW4_B128, fmt=7, 135,168 B/ch) 100% unchanged and backward compatible.
constexpr u64 aw4 = 139264;
constexpr TocV4 canonicalTocW3Aw4()
{
    TocV4 t{
        {0x34365241, 7, 40, 1277952, 409600, 819200, 3, 353998848}, {}, {262225920, 262258688, 264372224, 266485760}};
    for (u32 l = 0; l < 40; ++l) {
        u64 pos = slabW3;
        auto take = [&](u64 n) {
            u64 at = align(pos, 64);
            pos = add(at, n);
            return at;
        };
        const bool g = l % 4 != 3;
        auto& r = t.layer[l];
        r = {g,
             take((g ? 96 : 64) * aw4),
             take(32 * aw4),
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
        const u64 gs[] = {128, 128, 131072, 512, 262144}, qs[] = {4 * aw4, 4 * aw4, 1024, 1024, 0};
        for (u32 i = 0; i < (g ? 5u : 4u); ++i)
            r.extra[i] = take(g ? gs[i] : qs[i]);
        if (l == 3)
            require(take(160 * w8 + 7 * 32768) == t.header.pleOff);
        r.end = align(pos, 64);
    }
    return t;
}
inline constexpr auto tocW3Aw4 = canonicalTocW3Aw4();
static_assert(tocW3Aw4.layer[0].end == 357733120 && tocW3Aw4.layer[3].end == 375363584 &&
              tocW3Aw4.layer[7].end == 353998848 && tocW3Aw4.header.pleOff == 353998848 &&
              tocW3Aw4.layer[0].end - tocW3.layer[0].end == 524288 &&
              tocW3Aw4.layer[3].end - tocW3.layer[3].end == 425984);
inline bool validTocW3Aw4(const TocV4& t, u64 len) { return len == sizeof(t) && !memcmp(&t, &tocW3Aw4, sizeof(t)); }
inline bool validTocW3Any(const TocV4& t, u64 len, bool* isAw4Out = nullptr)
{
    if (validTocW3Aw4(t, len)) {
        if (isAw4Out)
            *isAw4Out = true;
        return true;
    }
    if (validTocW3(t, len)) {
        if (isAw4Out)
            *isAw4Out = false;
        return true;
    }
    return false;
}
constexpr u64 bankBytesW3Aw4(Board b, u32 C, u32 l)
{
    require(capacityW3(b, C) && l <= 40);
    if (l == 40)
        return b == Board::W24 ? align(16777216 + 262225920 + 4096, 4096) : align(tocW3Aw4.outHc[3], 4096);
    return align(add(mul(C, expertBytesW3), tocW3Aw4.layer[l].end - slabW3), 4096);
}
constexpr u64 bankBytesW3For(Board b, u32 C, u32 l, bool aw4Attn)
{
    return aw4Attn ? bankBytesW3Aw4(b, C, l) : bankBytesW3(b, C, l);
}
constexpr u64 bankTotalW3Aw4(Board b, u32 C)
{
    u64 sum = 0;
    for (u32 l = 0; l <= 40; ++l)
        sum = add(sum, bankBytesW3Aw4(b, C, l));
    return sum;
}
constexpr u64 bankTotalW3For(Board b, u32 C, bool aw4Attn)
{
    return aw4Attn ? bankTotalW3Aw4(b, C) : bankTotalW3(b, C);
}
static_assert(bankTotalW3Aw4(Board::W32, 256) - bankTotalW3(Board::W32, 256) == 19988480ULL &&
              bankTotalW3Aw4(Board::W24, 144) - bankTotalW3(Board::W24, 144) == 19988480ULL);
constexpr int32_t trunkOffsetW3Aw4(Board b, u32 C, u32 l, u64 offset, u64 length)
{
    require(l < 40 && capacityW3(b, C) && offset >= slabW3 && length && fits(offset, length, tocW3Aw4.layer[l].end));
    const u64 relocated = add(mul(C, expertBytesW3), offset - slabW3);
    require(relocated <= INT32_MAX && fits(relocated, length, bankBytesW3Aw4(b, C, l)));
    return static_cast<int32_t>(relocated);
}
constexpr TargetCommand initialCommandW3Aw4(Board b, u32 C, u32 pos, bool sparse)
{
    require(capacityW3(b, C) && pos <= maxCtx - 8);
    TargetCommand c{};
    const bool w24 = b == Board::W24;
    auto* h = c.header;
    h[0] = 40;
    h[1] = pos;
    h[2] = maxCtx;
    h[3] = 1 | 2 | 2048 | 4096 | 65536 | (sparse ? 524288 | 1048576 : 0);
    h[4] = 40;
    for (u32 i = 0; i < 3; ++i)
        h[5 + i] = static_cast<int32_t>(tocW3Aw4.outHc[i] - (w24 ? tocW3Aw4.outHc[0] : 0));
    h[8] = 10;
    h[9] = 40;
    h[10] = w24 ? 16777216 : 0;
    h[11] = 970;
    h[12] = 7;
    h[13] = 3;
    h[14] = trunkOffsetW3Aw4(b, C, 3, tocW3Aw4.header.pleOff, tocW3Aw4.layer[3].end - tocW3Aw4.header.pleOff);
    h[15] = ple.n;
    h[16] = 2;
    h[17] = 10;
    h[19] = w24 ? 128 : 0;
    h[21] = 970;
    u32 g = 0;
    for (u32 l = 0; l < 40; ++l) {
        const auto& r = tocW3Aw4.layer[l];
        const u32 i = l / 4;
        auto* a = c.layer[l];
        a[0] = r.is_gdn;
        a[1] = a[2] = l;
        a[3] = static_cast<int32_t>(r.is_gdn ? g++ * gdnStride.n : qsa.n + i * maxCtx * 512);
        a[4] = 10 | (10 << 8);
        a[5] = a[6] = 9;
        a[7] = 10;
        a[8] = r.is_gdn ? 1 : 9;
        a[9] = a[10] = 11;
        a[12] = tocW3Aw4.header.expStride;
        a[13] = tocW3Aw4.header.expUpOff;
        a[14] = tocW3Aw4.header.expDnOff;
        const u64 fields[] = {r.o_han,    r.o_had,           r.o_hau,    r.o_ba,  r.o_bb,  r.extra[0], r.extra[1],
                              r.extra[2], r.extra[3],        r.extra[4], r.o_hfn, r.o_hfd, r.o_hfu,    r.o_shg,
                              r.o_shgu,   r.o_shgu + 8 * w8, r.o_shd,    r.o_rt};
        for (u32 j = 0; j < 18; ++j)
            if (fields[j])
                a[15 + j] = trunkOffsetW3Aw4(b, C, l, fields[j], 64);
        a[33] = 10;
        if (sparse && !r.is_gdn) {
            a[34] = 255;
            a[35] = static_cast<int32_t>(bytes(qidx).n + 64 + i * 1586176);
            a[36] = static_cast<int32_t>(kblk.n + i * 4608 * 64);
        }
    }
    return c;
}
constexpr TargetCommand initialCommandW3For(Board b, u32 C, u32 pos, bool sparse, bool aw4Attn)
{
    return aw4Attn ? initialCommandW3Aw4(b, C, pos, sparse) : initialCommandW3(b, C, pos, sparse);
}
inline bool validInitialCommandW3Aw4(const TocV4& t, u64 tocBytes, const TargetCommand& actual, Board b, u32 C, u32 pos,
                                     bool sparse)
{
    if (!validTocW3Aw4(t, tocBytes) || !capacityW3(b, C) || pos > maxCtx - 8)
        return false;
    const auto expected = initialCommandW3Aw4(b, C, pos, sparse);
    return !memcmp(&expected, &actual, sizeof(actual));
}
static_assert(initialCommandW3Aw4(Board::W32, 256, 0, false).header[12] == 7 &&
              initialCommandW3Aw4(Board::W32, 256, 0, false).layer[0][5] == 9 &&
              initialCommandW3Aw4(Board::W32, 256, 0, false).layer[0][6] == 9 &&
              initialCommandW3Aw4(Board::W32, 256, 0, false).layer[0][8] == 1 &&
              initialCommandW3Aw4(Board::W32, 256, 0, false).layer[3][5] == 9 &&
              initialCommandW3Aw4(Board::W32, 256, 0, false).layer[3][6] == 9 &&
              initialCommandW3Aw4(Board::W32, 256, 0, false).layer[3][8] == 9 &&
              initialCommandW3Aw4(Board::W32, 256, 0, false).layer[3][9] == 11 &&
              initialCommandW3Aw4(Board::W24, 144, 0, true).header[14] ==
                  trunkOffsetW3Aw4(Board::W24, 144, 3, tocW3Aw4.header.pleOff,
                                   tocW3Aw4.layer[3].end - tocW3Aw4.header.pleOff));

struct Mailbox {
    u32 opType;
    bool inState;
    F tx, rx, logits, response, weightDelta;
};
constexpr Mailbox ar{13, false, F{10368}, F{10384}, F{8256}, F{9280}, F{8}};
constexpr Mailbox verify{14, true, SCR_B_MB_TX, SCR_B_MB_RX, SCR_B_KIDLV_TX, SCR_B_KIDLV_RX, F{64}};
constexpr Span arLines[] = {words(ar.logits, F{256}), words(ar.response, F{16}), words(ar.tx, F{16}),
                            words(ar.rx, F{16})};
static_assert(layout(arLines, bytes(y_out).n) && arLines[1].end() <= outputs[Stats].start.n &&
              outputs[BatchLogits].end() <= arLines[2].start.n && arLines[3].end() <= outputs[Profile].start.n);
static_assert(verify.weightDelta.n * 8 <= rollback[13].size.n && 8 * 256 * 4 == rollback[12].size.n);
struct Control {
    u32 seq, op, layer, arg0, arg1, pos, reserved0, reserved1;
};
static_assert(sizeof(Control) == 32);
constexpr bool validControl(Control c, u32 mode31, u32 layer, u32 rows, u32 pos)
{
    return layer < 40 && c.seq == layer + 1 && c.layer == layer && !c.reserved0 && !c.reserved1 && c.pos == pos &&
           rows && rows <= 8 && fits(pos, rows, maxCtx) &&
           ((mode31 == 0 && rows == 1 && c.op == 13 && !c.arg0 && c.arg1 == 1) ||
            (mode31 == 2 && c.op == 14 && c.arg0 == rows && c.arg1 == layer));
}

namespace df2 {
constexpr F state{4194304}, cmd{256}, x{98304}, y{20480}, KV_JOURNAL{3016704}, KV_JMETA{3026944};
constexpr F MEGA_TX{3027008}, MEGA_RX{3027024}, MEGA_MASK_EMB{3027040}, MEGA_ANCHOR_EMB{3029088}, MEGA_YOUT{3031136},
    MEGA_END{3033504};
constexpr F FL_L23_DOORBELL{3033600}, FL_L36_DOORBELL{3033616}, FL_L23_SCORES{3033632}, FL_END{3038240};
constexpr u32 kDf2FlagFreeLongTrunc = 256u;
static_assert(FL_L23_DOORBELL.n >= MEGA_END.n && FL_END.n <= state.n);
constexpr u32 kMegaCmdOff = 2592u; // TargetCommand::reserved[0..31] (word offsets 2592..2623, 128 B)
enum View {
    KV,
    RES,
    X,
    COEF,
    CONVX,
    Q,
    K,
    V,
    ATTNO,
    OPROJ,
    GATE,
    UP,
    ACT,
    DOWN,
    CTX_CAT,
    CTX_H,
    HFINAL,
    SEL,
    ROPE,
    LOC_K,
    LOC_V,
    Journal,
    Metadata,
    ReservedTail
};
constexpr Span map[] = {
    words(F{0}, F{2621440}),     words(F{2621440}, F{16384}), words(F{2637824}, F{16384}),
    words(F{2654208}, F{4096}),  words(F{2658304}, F{16384}), words(F{2674688}, F{16384}),
    words(F{2691072}, F{2048}),  words(F{2693120}, F{2048}),  words(F{2695168}, F{16384}),
    words(F{2711552}, F{16384}), words(F{2727936}, F{49152}), words(F{2777088}, F{49152}),
    words(F{2826240}, F{49152}), words(F{2875392}, F{16384}), words(F{2891776}, F{81920}),
    words(F{2973696}, F{16384}), words(F{2990080}, F{16384}), words(F{3006464}, F{4096}),
    words(F{3010560}, F{4096}),  words(F{3014656}, F{1024}),  words(F{3015680}, F{1024}),
    words(KV_JOURNAL, F{10240}), words(KV_JMETA, F{64}),      words(F{3027008}, F{4194304 - 3027008})};
enum Result { Selector, Pmu, Top16Ids, Top16Logits, Top1Ids, Top1Logits, Xray };
constexpr Span results[] = {words(F{16384}, F{2048}), words(F{18432}, F{16}), words(F{18448}, F{128}),
                            words(F{18576}, F{128}),  words(F{18704}, F{8}),  words(F{18712}, F{8}),
                            words(F{18720}, F{16})};
constexpr Span tapInput = words(F{16384}, F{8 * 10240});
constexpr bool completeMap()
{
    u64 end = 0;
    for (auto s : map) {
        if (s.start.n != end)
            return false;
        end = s.end();
    }
    return end == draftStateBytes.n;
}
static_assert(layout(map, bytes(state).n) && completeMap() && map[KV].size.n == 10 * MiB &&
              map[Journal].size.n == 40960 && map[Metadata].size.n == 256);
static_assert(layout(results, bytes(y).n, 0, 32) && tapInput.end() == bytes(x).n);
struct JournalMeta {
    u32 committed_ctx_len, spec_phys_end, journal_base, journal_count;
    u64 journal_gen;
    u32 saved_abs_pos[8], saved_was_populated[8], reserved[42];
};
static_assert(sizeof(JournalMeta) == map[Metadata].size.n);
constexpr u32 planeBytes = 256 * 2, rowBytes = 10 * planeBytes;
constexpr u64 ringOffset(u32 plane, u32 pos)
{
    require(plane < 10 && pos < maxCtx);
    return (plane * 2048 + (pos & 2047)) * planeBytes;
}
static_assert(ringOffset(9, 2047) + planeBytes == map[KV].end() && rowBytes * 8 == map[Journal].size.n);

// CPU-owned transition on an acquired DMA mapping. Rows are materialized [row,5,2,256]
// outside this buffer. Sync must wait/acquire, clean+fence, then release; on failure
// the caller must quarantine the mapping, never resume with a cursor-only rewind.
enum class Fence { Acquire, Restored, JournalSaved, Release };
struct Rows {
    const uint8_t* data;
    u64 bytes;
    u32 count;
};
inline void copyRow(uint8_t* gm, u32 p, uint8_t* save, const uint8_t* load)
{
    for (u32 a = 0; a < 10; ++a) {
        auto* slot = gm + ringOffset(a, p);
        if (save)
            memcpy(save + a * planeBytes, slot, planeBytes);
        else
            memcpy(slot, load + a * planeBytes, planeBytes);
    }
}
template <class Sync>
JournalMeta transition(uint8_t* gm, u64 len, u64 generation, u32 committed, Rows accepted, Rows chain, Sync&& sync)
{
    auto valid = [&](Rows r) {
        if (r.count > 8 || r.count * rowBytes != r.bytes || (r.count && !r.data))
            return false;
        const auto address = reinterpret_cast<uintptr_t>(r.data), base = reinterpret_cast<uintptr_t>(gm);
        return !r.count || (address < base ? base - address >= r.bytes : address - base >= len);
    };
    require(gm && len == draftStateBytes.n && generation && valid(accepted) && valid(chain) &&
            fits(committed, accepted.count + chain.count, maxCtx));
    require(sync(Fence::Acquire), Error::Visibility);
    auto *meta = gm + bytes(KV_JMETA).n, *journal = gm + bytes(KV_JOURNAL).n;
    JournalMeta m{};
    memcpy(&m, meta, sizeof(m));
    // An all-zero metadata region is the sole cold handoff from bulk context.
    constexpr JournalMeta empty{};
    if (!memcmp(&m, &empty, sizeof(m)))
        m = {committed, committed, committed, 0, generation, {}, {}, {}};
    require(m.journal_gen == generation && m.journal_base == committed && m.committed_ctx_len == committed &&
                m.journal_count <= 8 && fits(committed, m.journal_count, maxCtx) &&
                m.spec_phys_end == committed + m.journal_count,
            Error::Stale);
    for (u32 j = 0; j < m.journal_count; ++j)
        require(m.saved_abs_pos[j] == committed + j && m.saved_was_populated[j] == (committed + j >= 2048));
    for (u32 j = m.journal_count; j > 0; --j)
        copyRow(gm, m.saved_abs_pos[j - 1], nullptr, journal + (j - 1) * rowBytes);
    m = {committed, committed, committed, 0, generation, {}, {}, {}};
    memcpy(meta, &m, sizeof(m));
    require(sync(Fence::Restored), Error::Visibility);
    for (u32 j = 0; j < accepted.count; ++j)
        copyRow(gm, committed + j, nullptr, accepted.data + j * rowBytes);
    committed += accepted.count;
    m.committed_ctx_len = m.journal_base = m.spec_phys_end = committed;
    for (u32 j = 0; j < chain.count; ++j) {
        m.saved_abs_pos[j] = committed + j;
        m.saved_was_populated[j] = committed + j >= 2048;
        copyRow(gm, committed + j, journal + j * rowBytes, nullptr);
    }
    m.journal_count = chain.count;
    memcpy(meta, &m, sizeof(m));
    require(sync(Fence::JournalSaved), Error::Visibility);
    for (u32 j = 0; j < chain.count; ++j)
        copyRow(gm, committed + j, nullptr, chain.data + j * rowBytes);
    m.spec_phys_end += chain.count;
    memcpy(meta, &m, sizeof(m));
    require(sync(Fence::Release), Error::Visibility);
    return m;
}
} // namespace df2

// C02. One lease per physical (layer,slot); serialized by the layer responder.
// The staging copy is not authorized until beginCopy succeeds. No whole-fd sync.
enum class Slot { Available, Executing, ReservedForLoad, Loading, Published, Quarantined };
struct Ticket {
    u64 dispatch, request;
};
class SlotLease {
    Slot phase = Slot::Available;
    const u32 layer, slot;
    const u64 stride;
    u64 generation, reader = 0;
    bool acknowledged = false;
    Ticket pending{};
    void checked(bool ok)
    {
        if (!ok) {
            quarantine();
            throw Error::Stale;
        }
    }
    bool match(Ticket t) const { return t.dispatch == pending.dispatch && t.request == pending.request; }

public:
    SlotLease(u32 l, u32 s, u32 C, u64 gen, u64 strideBytes = expertBytes)
        : layer(l), slot(s), stride(strideBytes), generation(gen)
    {
        const bool okStride = (stride == expertBytes && capacity(Board::W24, C)) ||
                              (stride == expertBytesW3 && capacityW3(Board::W24, C));
        require(l < 40 && okStride && s < C);
    }
    SlotLease(const SlotLease&) = delete;
    Slot state() const { return phase; }
    u64 expertStride() const { return stride; }
    void quarantine() { phase = Slot::Quarantined; }
    bool reserve(Ticket t, bool pinned, bool staleDmaReader)
    {
        if (phase != Slot::Available || pinned || staleDmaReader)
            return false;
        checked(t.dispatch && t.request > generation);
        pending = t;
        phase = Slot::ReservedForLoad;
        return true;
    }
    Span beginCopy(Ticket t, u64 stagedBytes, bool separateAligned, bool verified)
    {
        checked(phase == Slot::ReservedForLoad && match(t) && stagedBytes == stride && separateAligned && verified);
        phase = Slot::Loading;
        return {B{mul(slot, stride)}, B{stride}};
    }
    void publish(Ticket t, u32 flushedLines, bool dsb)
    {
        checked(phase == Slot::Loading && match(t) && flushedLines == stride / 64 && dsb);
        generation = t.request;
        phase = Slot::Published;
    }
    void feedback(Ticket t)
    {
        checked(phase == Slot::Published && match(t));
        phase = Slot::Available;
    }
    void execute(u64 dispatch, u64 gen)
    { // before RX+ACK; synchronous demand or ready hit
        checked(dispatch && gen == generation &&
                (phase == Slot::Available || (phase == Slot::Published && pending.dispatch == dispatch)));
        reader = dispatch;
        acknowledged = false;
        phase = Slot::Executing;
    }
    // Called after RX clean/release, ACK publication and the dependent device
    // poll. Only this transition authorizes the returned MTE2 source range.
    Span afterAck(u64 dispatch, Control tx, u32 mode31, u32 rows, u32 pos, bool rxClean, bool ackObserved,
                  bool dependencyBarrier)
    {
        checked(phase == Slot::Executing && dispatch == reader && !acknowledged &&
                validControl(tx, mode31, layer, rows, pos) && rxClean && ackObserved && dependencyBarrier);
        acknowledged = true;
        return {B{mul(slot, stride)}, B{stride}};
    }
    void retire(u64 dispatch, bool runComplete, u32 validatedTxLayer)
    {
        checked(phase == Slot::Executing && acknowledged && dispatch == reader &&
                (runComplete || (validatedTxLayer > layer && validatedTxLayer < 40)));
        reader = 0;
        phase = Slot::Available;
    }
};
class SlotLeaseW3 : public SlotLease {
public:
    SlotLeaseW3(u32 l, u32 s, u32 C, u64 gen) : SlotLease(l, s, C, gen, expertBytesW3) {}
};
static_assert(expertBytes == 396 * 4096 && expertBytes == 25344 * 64);
static_assert(expertBytesW3 == 312 * 4096 && expertBytesW3 == 19968 * 64);
} // namespace dec70
