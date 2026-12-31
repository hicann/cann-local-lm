#pragma once
#include "pf70_private_abi.h"

namespace pf70::ngram {
// Immutable views of the package's mapped FP8 shard payloads (headers excluded).
// Scales can be global, per shard, or a contiguous FP32 vector per row.
struct Shard {
    u64 first, rows;
    const uint8_t* data;
    u64 dataBytes;
    float scale;
    const float* rowScales = nullptr;
    u64 scaleCount = 0;
};
struct Index {
    u64 mult[3] = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    u64 size[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
    u64 offset[16] = {0,        10000019, 20000098,  30000201,  40000322,  50000461,  60000602,  70000771,
                      80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747};
    u32 eos = 248044, bos = UINT32_MAX;
};
struct History {
    u32 previous = UINT32_MAX, older = UINT32_MAX;
};
inline float e4m3(uint8_t bits)
{
    unsigned e = (bits >> 3) & 15, m = bits & 7;
    require(e != 15 || m != 7); // E4M3FN NaN is invalid package data.
    float v = e ? float((8 + m) << (e - 1)) / 512.f : float(m) / 512.f;
    return bits & 128 ? -v : v;
}
inline u64 row(const Index& index, u32 head, u32 token, History h)
{
    require(head < 16 && token < vocab && index.eos < vocab);
    if (h.previous == UINT32_MAX || token == index.bos)
        h.previous = index.eos;
    if (h.previous == index.eos || h.previous == index.bos || h.older == UINT32_MAX)
        h.older = index.eos;
    require(h.previous < vocab && h.older < vocab);
    u64 hash = token * index.mult[0] ^ h.previous * index.mult[1];
    if (head >= 8)
        hash ^= h.older * index.mult[2];
    // Signed two's-complement modulo, normalized to the nonnegative range.
    u64 size = index.size[head];
    require(size && size <= INT64_MAX);
    u64 r = (hash >> 63) ? (size - ((~hash + 1) % size)) % size : hash % size;
    return add(index.offset[head], r);
}
inline History gather(const Index& index, const Shard* shards, u32 numShards, const u32* ids, u32 valid, History h,
                      float* embeddings, u64 dstFloats)
{
    require(shards && numShards && ids && embeddings && valid && valid <= 4096 && dstFloats >= valid * 2048);
    u64 end = 0;
    for (u32 i = 0; i < numShards; ++i) {
        const auto& s = shards[i];
        require(s.data && s.rows && s.first == end && mul(s.rows, 128) <= s.dataBytes);
        require(s.rowScales ? s.scaleCount == s.rows : (!s.scaleCount && s.scale > 0 && __builtin_isfinite(s.scale)));
        end = add(s.first, s.rows);
    }
    for (u32 g = 0; g < 16; ++g)
        require(fits(index.offset[g], index.size[g], end));
    // No prewarm, deduplication cache or speculative lookup past valid.
    for (u32 m = 0; m < valid; ++m) {
        for (u32 g = 0; g < 16; ++g) {
            u64 global = row(index, g, ids[m], h);
            u32 lo = 0, hi = numShards;
            while (hi - lo > 1) {
                u32 mid = lo + (hi - lo) / 2;
                if (shards[mid].first <= global)
                    lo = mid;
                else
                    hi = mid;
            }
            const Shard& s = shards[lo];
            u64 local = global - s.first;
            require(local < s.rows);
            float scale = s.rowScales ? s.rowScales[local] : s.scale;
            require(scale > 0 && __builtin_isfinite(scale));
            for (u32 j = 0; j < 128; ++j) {
                float v = scale * e4m3(s.data[local * 128 + j]);
                require(__builtin_isfinite(v));
                embeddings[m * 2048 + g * 128 + j] = v;
            }
        }
        h = {ids[m], ids[m] == index.bos || ids[m] == index.eos ? index.eos : h.previous};
    }
    return h;
}
} // namespace pf70::ngram
