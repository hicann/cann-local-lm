// Private modular unit included by pf70_maleoon_cl.h — do not include directly.

// ============================================================================
// Issue #15 Phase-A Maleoon 916 OpenCL 1.2 KV4 (H16 + Four-Over-Six E2M1)
// & 256K kblk_i8 Kernel Module (pf70::maleoon::kv4)
//
// Kernels:
//   1) kv4_had16_encode_160b:
//        Post-RoPE K, V [N, 2, 256] FP16 -> 16-dim normalized Sylvester H16
//        butterfly (+-0.25) -> Four-Over-Six (cap=6.0 vs cap=4.0 MSE) E2M1
//        quantization per 16-elem block -> 32B-aligned 160 B/head-tok record
//        (128 B packed nibbles + 16 x FP16 step_half = fp16(0.5 * step)).
//   2) kv4_had16_gather_decode_fp16:
//        Sparse QSA topK (<= 2048) gather from 256K 160 B/head-tok buffer ->
//        branchless E2M1_x2(m) = max(m, 2m-4, 4m-16) + sign + * step_half +
//        optional inverse H16 (Phase-A FP16 FlashQSA compatibility) ->
//        contiguous FP16 [topK, 2, 256] into <= 4 MiB scratch (2 MiB K + 2 MiB V).
//   3) kblk_i8_pack_4tok:
//        Packs 4-token block keys into kblk_i8 (132 B/block = 128 int8_t +
//        1 float scale) for 256K (10 layers * 65,536 blocks * 132 B = 82.5 MiB).
// ============================================================================

namespace kv4 {

constexpr u32 kKvHeads                = 2u;
constexpr u32 kHeadDim                = 256u;
constexpr u32 kHadDim                 = 16u;
constexpr u32 kBlocksPerHead          = kHeadDim / kHadDim;            // 16
constexpr u32 kNibbleBytesPerBlock    = kHadDim / 2u;                  // 8 B
constexpr u32 kNibbleBytesPerHeadTok  = kBlocksPerHead * kNibbleBytesPerBlock; // 128 B
constexpr u32 kScaleBytesPerHeadTok   = kBlocksPerHead * 2u;           // 32 B (16 x FP16)
constexpr u32 kRecordBytesPerHeadTok  = kNibbleBytesPerHeadTok + kScaleBytesPerHeadTok; // 160 B
constexpr u32 kMaxTopK                = 2048u;
constexpr u64 kGatherScratchOneBytes  = u64(kMaxTopK) * kKvHeads * kHeadDim * 2ULL;     // 2 MiB
constexpr u64 kGatherScratchKvBytes   = 2ULL * kGatherScratchOneBytes;                  // 4 MiB
constexpr u32 kQsaLayers              = 10u;
constexpr u32 kMaxCtx256K             = 262144u;
constexpr u32 kKblkToks               = 4u;
constexpr u32 kKblkDim                = 128u;
constexpr u32 kKblkI8Bytes            = kKblkDim + 4u;                 // 132 B
constexpr u32 kBlocks256KPerLayer     = kMaxCtx256K / kKblkToks;       // 65,536
constexpr u64 kKblkI8Total256KBytes   = u64(kQsaLayers) * kBlocks256KPerLayer * kKblkI8Bytes; // 82.5 MiB
constexpr u64 kKv4Total256KBytes      = u64(kQsaLayers) * 2ULL * kMaxCtx256K * kKvHeads * kRecordBytesPerHeadTok;

static_assert(kRecordBytesPerHeadTok == 160u && (kRecordBytesPerHeadTok % 32u) == 0u);
static_assert(kGatherScratchKvBytes == 4ULL * MiB);
static_assert(kKblkI8Bytes == 132u && kKblkI8Total256KBytes == 86507520ULL &&
              kKblkI8Total256KBytes * 2ULL == 165ULL * MiB);
static_assert(kKv4Total256KBytes == 1600ULL * MiB);

inline constexpr char kv4Source[] = R"CLC(
#ifdef cl_khr_fp16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif
#pragma OPENCL FP_CONTRACT OFF

// Exact IEEE-754 binary16 round-to-nearest-even (saturated at +-65504.0f).
// Uses hardware convert_half_rte when cl_khr_fp16 is enabled, or exact FP32
// scalar-safe fallback under core OpenCL 1.2 without cl_khr_fp16.
inline float kv4_round_f16(float x) {
#ifdef cl_khr_fp16
    return (float)convert_half_rte(clamp(x, -65504.0f, 65504.0f));
#else
    uint bits = as_uint(x);
    uint sign = bits & 0x80000000u;
    uint absBits = bits & 0x7fffffffu;
    if (absBits >= 0x477ff000u) {
        return as_float(sign | 0x477fe000u);
    }
    uint hbits;
    if (absBits < 0x38800000u) {
        uint mant = (uint)rint(fabs(x) * 16777216.0f);
        hbits = (sign >> 16) | mant;
    } else {
        uint exp = (absBits >> 23) - 112u;
        uint mant = (absBits >> 13) & 0x3ffu;
        uint rem = absBits & 0x1fffu;
        uint inc = (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) ? 1u : 0u;
        hbits = (sign >> 16) | ((exp << 10) + mant + inc);
    }
    uint hs = (hbits & 0x8000u) << 16;
    uint he = (hbits >> 10) & 0x1fu;
    uint hm = hbits & 0x3ffu;
    if (he == 0u) {
        return as_float(hs | as_uint((float)hm * 5.9604644775390625e-8f));
    }
    return as_float(hs | ((he + 112u) << 23) | (hm << 13));
#endif
}

// 16-dim normalized Sylvester Walsh-Hadamard butterfly (+-0.25f).
// Orthogonal and symmetric: H16 * H16 = I_16, so inverse H16 == forward H16.
inline void kv4_h16(float4 *p0, float4 *p1, float4 *p2, float4 *p3) {
    float4 v0 = *p0, v1 = *p1, v2 = *p2, v3 = *p3;
    float4 a0 = (float4)(v0.x + v0.y, v0.x - v0.y, v0.z + v0.w, v0.z - v0.w);
    float4 a1 = (float4)(v1.x + v1.y, v1.x - v1.y, v1.z + v1.w, v1.z - v1.w);
    float4 a2 = (float4)(v2.x + v2.y, v2.x - v2.y, v2.z + v2.w, v2.z - v2.w);
    float4 a3 = (float4)(v3.x + v3.y, v3.x - v3.y, v3.z + v3.w, v3.z - v3.w);
    v0 = (float4)(a0.x + a0.z, a0.y + a0.w, a0.x - a0.z, a0.y - a0.w);
    v1 = (float4)(a1.x + a1.z, a1.y + a1.w, a1.x - a1.z, a1.y - a1.w);
    v2 = (float4)(a2.x + a2.z, a2.y + a2.w, a2.x - a2.z, a2.y - a2.w);
    v3 = (float4)(a3.x + a3.z, a3.y + a3.w, a3.x - a3.z, a3.y - a3.w);
    float4 t0 = v0 + v1;
    float4 t1 = v0 - v1;
    float4 t2 = v2 + v3;
    float4 t3 = v2 - v3;
    *p0 = (t0 + t2) * (float4)(0.25f);
    *p1 = (t1 + t3) * (float4)(0.25f);
    *p2 = (t0 - t2) * (float4)(0.25f);
    *p3 = (t1 - t3) * (float4)(0.25f);
}

// Branchless exact 2 * E2M1(m) for magnitude index m in [0..7]:
//   m = {0,1,2,3,4,5,6,7} -> {0,1,2,3,4,6,8,12} == 2 * {0,0.5,1,1.5,2,3,4,6}.
inline int kv4_e2m1_x2(int m) {
    return max(max(m, 2 * m - 4), 4 * m - 16);
}

// Branchless E2M1 nibble decode: sign * E2M1_x2(m) * step_half.
inline float kv4_dequant_nibble(uint nib, float stepHalf) {
    int m = (int)(nib & 7u);
    int v2 = kv4_e2m1_x2(m);
    int s = 1 - (int)((nib & 8u) >> 2);
    return (float)(s * v2) * stepHalf;
}

// Branchless round-to-nearest-even E2M1 quantizer returning 4-bit code [0..15].
inline uint kv4_quant_e2m1_scalar(float x, float invStep) {
    float a = fabs(x) * invStep;
    uint m = (uint)(a > 0.25f) + (uint)(a >= 0.75f) + (uint)(a > 1.25f) +
             (uint)(a >= 1.75f) + (uint)(a > 2.5f) + (uint)(a >= 3.5f) + (uint)(a > 5.0f);
    uint s = (x < 0.0f && m != 0u) ? 8u : 0u;
    return s | m;
}

inline uchar kv4_quant_pair(float a, float b, float invStep, float stepHalf, float *sseAcc) {
    uint ca = kv4_quant_e2m1_scalar(a, invStep);
    uint cb = kv4_quant_e2m1_scalar(b, invStep);
    float ea = a - kv4_dequant_nibble(ca, stepHalf);
    float eb = b - kv4_dequant_nibble(cb, stepHalf);
    *sseAcc += ea * ea + eb * eb;
    return (uchar)(ca | (cb << 4));
}

inline float kv4_eval_cap(float4 v0, float4 v1, float4 v2, float4 v3, float stepHalf, uchar8 *outPacked) {
    float invStep = (stepHalf > 0.0f) ? (0.5f / stepHalf) : 0.0f;
    float sse = 0.0f;
    uchar b0 = kv4_quant_pair(v0.x, v0.y, invStep, stepHalf, &sse);
    uchar b1 = kv4_quant_pair(v0.z, v0.w, invStep, stepHalf, &sse);
    uchar b2 = kv4_quant_pair(v1.x, v1.y, invStep, stepHalf, &sse);
    uchar b3 = kv4_quant_pair(v1.z, v1.w, invStep, stepHalf, &sse);
    uchar b4 = kv4_quant_pair(v2.x, v2.y, invStep, stepHalf, &sse);
    uchar b5 = kv4_quant_pair(v2.z, v2.w, invStep, stepHalf, &sse);
    uchar b6 = kv4_quant_pair(v3.x, v3.y, invStep, stepHalf, &sse);
    uchar b7 = kv4_quant_pair(v3.z, v3.w, invStep, stepHalf, &sse);
    *outPacked = (uchar8)(b0, b1, b2, b3, b4, b5, b6, b7);
    return sse;
}

// Kernel 1: Post-RoPE K, V [numToks, nHeads, 256] FP16 -> 160 B/head-tok KV4.
// Global: (16, (numToks + 3) & ~3, nHeads * 2), Local: (16, 4, 1).
// ZERO __local, ZERO barriers; 16 lanes read 512 B coalesced & write 128 B + 32 B coalesced.
__attribute__((reqd_work_group_size(16, 4, 1)))
__kernel void kv4_had16_encode_160b(
    __global const half *srcK,
    __global const half *srcV,
    __global uchar *dstK,
    __global uchar *dstV,
    uint numToks,
    uint dstTokOffset,
    uint nHeads)
{
    const uint blk = get_global_id(0);
    const uint tok = get_global_id(1);
    const uint hz  = get_global_id(2);
    if (blk >= 16u || tok >= numToks || hz >= 2u * nHeads) return;

    const uint isV  = (hz >= nHeads) ? 1u : 0u;
    const uint head = isV ? (hz - nHeads) : hz;
    __global const half *src = (isV ? srcV : srcK) +
                               (((ulong)tok * (ulong)nHeads + (ulong)head) * 256UL) +
                               (ulong)(blk << 4);

    float4 v0 = vload_half4(0, src + 0u);
    float4 v1 = vload_half4(0, src + 4u);
    float4 v2 = vload_half4(0, src + 8u);
    float4 v3 = vload_half4(0, src + 12u);
    v0 = select((float4)(0.0f), v0, isfinite(v0));
    v1 = select((float4)(0.0f), v1, isfinite(v1));
    v2 = select((float4)(0.0f), v2, isfinite(v2));
    v3 = select((float4)(0.0f), v3, isfinite(v3));

    kv4_h16(&v0, &v1, &v2, &v3);

    float4 am = fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3)));
    float amax = fmax(fmax(am.x, am.y), fmax(am.z, am.w));

    uchar8 packed = (uchar8)(0);
    float bestStepHalf = 0.0f;
    if (amax > 0.0f) {
        // Four-Over-Six: compare cap=6.0 (step_half = amax/12) vs cap=4.0 (step_half = amax/8) MSE
        float sh6 = kv4_round_f16(fmin(amax * (1.0f / 12.0f), 65504.0f));
        float sh4 = kv4_round_f16(fmin(amax * 0.125f, 65504.0f));
        uchar8 p6, p4;
        float sse6 = kv4_eval_cap(v0, v1, v2, v3, sh6, &p6);
        float sse4 = kv4_eval_cap(v0, v1, v2, v3, sh4, &p4);
        if (sse4 < sse6) {
            packed = p4;
            bestStepHalf = sh4;
        } else {
            packed = p6;
            bestStepHalf = sh6;
        }
    }

    const ulong outRecOff = (((ulong)(dstTokOffset + tok) * (ulong)nHeads) + (ulong)head) * 160UL;
    __global uchar *dstRec = (isV ? dstV : dstK) + outRecOff;
    vstore8(packed, 0, dstRec + (ulong)(blk << 3));
    vstore_half_rte(bestStepHalf, 0, (__global half *)(dstRec + 128UL) + blk);
}

// Kernel 2: Sparse QSA topK (<= 2048) gather + branchless E2M1_x2 dequant (+ optional inv H16) -> FP16 scratch.
// applyInvH16: 0 = Hadamard domain, 1 = inv H16 on K & V, 2 = K only, 3 = V only.
// Global: (16, (topK + 3) & ~3, nHeads * 2), Local: (16, 4, 1).
__attribute__((reqd_work_group_size(16, 4, 1)))
__kernel void kv4_had16_gather_decode_fp16(
    __global const uchar *srcK,
    __global const uchar *srcV,
    __global const uint *tokIndices,
    __global half *dstK,
    __global half *dstV,
    uint topK,
    uint nHeads,
    uint applyInvH16)
{
    const uint blk  = get_global_id(0);
    const uint slot = get_global_id(1);
    const uint hz   = get_global_id(2);
    if (blk >= 16u || slot >= topK || hz >= 2u * nHeads) return;

    const uint isV    = (hz >= nHeads) ? 1u : 0u;
    const uint head   = isV ? (hz - nHeads) : hz;
    const uint srcTok = tokIndices[slot];

    const ulong inRecOff = (((ulong)srcTok * (ulong)nHeads) + (ulong)head) * 160UL;
    __global const uchar *srcRec = (isV ? srcV : srcK) + inRecOff;

    const uchar8 packed = vload8(0, srcRec + (ulong)(blk << 3));
    const float sh = vload_half(0, (__global const half *)(srcRec + 128UL) + blk);

    float4 v0 = (float4)(
        kv4_dequant_nibble((uint)(packed.s0 & 0x0fu), sh),
        kv4_dequant_nibble((uint)(packed.s0 >> 4),    sh),
        kv4_dequant_nibble((uint)(packed.s1 & 0x0fu), sh),
        kv4_dequant_nibble((uint)(packed.s1 >> 4),    sh));
    float4 v1 = (float4)(
        kv4_dequant_nibble((uint)(packed.s2 & 0x0fu), sh),
        kv4_dequant_nibble((uint)(packed.s2 >> 4),    sh),
        kv4_dequant_nibble((uint)(packed.s3 & 0x0fu), sh),
        kv4_dequant_nibble((uint)(packed.s3 >> 4),    sh));
    float4 v2 = (float4)(
        kv4_dequant_nibble((uint)(packed.s4 & 0x0fu), sh),
        kv4_dequant_nibble((uint)(packed.s4 >> 4),    sh),
        kv4_dequant_nibble((uint)(packed.s5 & 0x0fu), sh),
        kv4_dequant_nibble((uint)(packed.s5 >> 4),    sh));
    float4 v3 = (float4)(
        kv4_dequant_nibble((uint)(packed.s6 & 0x0fu), sh),
        kv4_dequant_nibble((uint)(packed.s6 >> 4),    sh),
        kv4_dequant_nibble((uint)(packed.s7 & 0x0fu), sh),
        kv4_dequant_nibble((uint)(packed.s7 >> 4),    sh));

    const uint doInv = (applyInvH16 == 1u) ||
                       (applyInvH16 == 2u && isV == 0u) ||
                       (applyInvH16 == 3u && isV != 0u);
    if (doInv) {
        kv4_h16(&v0, &v1, &v2, &v3);
    }

    __global half *dst = (isV ? dstV : dstK) +
                         (((ulong)slot * (ulong)nHeads + (ulong)head) * 256UL) +
                         (ulong)(blk << 4);
    vstore_half4_rte(v0, 0, dst + 0u);
    vstore_half4_rte(v1, 0, dst + 4u);
    vstore_half4_rte(v2, 0, dst + 8u);
    vstore_half4_rte(v3, 0, dst + 12u);
}

// Kernel 3: Pack 4-token block keys into kblk_i8 (132 B/block = 128 int8_t + 1 float scale).
// srcStrideToks == 4u: mean-pools 4 consecutive FP16 token keys [numBlocks*4, 128] -> [128] then quantizes.
// srcStrideToks == 1u: quantizes already-pooled FP16 block keys [numBlocks, 128] directly.
// Global: (32, numBlocks), Local: (32, 1).
__attribute__((reqd_work_group_size(32, 1, 1)))
__kernel void kblk_i8_pack_4tok(
    __global const half *srcKblk,
    __global uchar *dstKblkI8,
    uint numBlocks,
    uint dstBlockOffset,
    uint srcStrideToks)
{
    const uint tid = get_local_id(0);
    const uint blk = get_global_id(1);
    if (blk >= numBlocks) return;

    float4 v;
    if (srcStrideToks == 4u) {
        __global const half *base = srcKblk + (ulong)blk * 512UL + (ulong)(tid << 2);
        float4 k0 = vload_half4(0, base + 0UL);
        float4 k1 = vload_half4(0, base + 128UL);
        float4 k2 = vload_half4(0, base + 256UL);
        float4 k3 = vload_half4(0, base + 384UL);
        v = ((k0 + k1) + (k2 + k3)) * (float4)(0.25f);
    } else {
        v = vload_half4(0, srcKblk + (ulong)blk * 128UL + (ulong)(tid << 2));
    }
    v = select((float4)(0.0f), v, isfinite(v));

    float4 av = fabs(v);
    __local float lmax[32];
    lmax[tid] = fmax(fmax(av.x, av.y), fmax(av.z, av.w));
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint st = 16u; st > 0u; st >>= 1) {
        if (tid < st) lmax[tid] = fmax(lmax[tid], lmax[tid + st]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float amax = lmax[0];
    const float scale = amax * (1.0f / 127.0f);
    const float invScale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const char4 q = convert_char4_sat_rte(clamp(v * (float4)(invScale), -127.0f, 127.0f));

    __global uchar *dst = dstKblkI8 + (ulong)(dstBlockOffset + blk) * 132UL;
    vstore4(q, 0, (__global char *)dst + (tid << 2));
    if (tid == 0u) {
        vstore4(as_uchar4(scale), 0, dst + 128u);
    }
}
)CLC";

// ============================================================================
// Portable Bit-Exact CPU Reference Mirror (matches kv4Source bit-for-bit)
// ============================================================================

inline uint16_t f32ToF16Rne(float x) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = bits & 0x80000000u;
    const uint32_t absBits = bits & 0x7fffffffu;
    if (absBits >= 0x477ff000u) {
        return uint16_t((sign >> 16) | 0x7bffu);
    }
    if (absBits < 0x38800000u) {
        const float mag = std::fabs(x);
        const uint32_t mant = uint32_t(std::nearbyint(mag * 16777216.0f));
        return uint16_t((sign >> 16) | mant);
    }
    const uint32_t exp = (absBits >> 23) - 112u;
    const uint32_t mant = (absBits >> 13) & 0x3ffu;
    const uint32_t rem = absBits & 0x1fffu;
    const uint32_t inc = (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) ? 1u : 0u;
    return uint16_t((sign >> 16) | ((exp << 10) + mant + inc));
}

inline float f16ToF32(uint16_t h) noexcept {
    const uint32_t hs = uint32_t(h & 0x8000u) << 16;
    const uint32_t he = (h >> 10) & 0x1fu;
    const uint32_t hm = h & 0x3ffu;
    uint32_t outBits = 0;
    if (he == 0u) {
        const float val = float(hm) * 5.9604644775390625e-8f;
        std::memcpy(&outBits, &val, sizeof(outBits));
        outBits |= hs;
    } else if (he == 31u) {
        outBits = hs | 0x7f800000u | (hm << 13);
    } else {
        outBits = hs | ((he + 112u) << 23) | (hm << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &outBits, sizeof(out));
    return out;
}

inline void h16InPlace(float v[16]) noexcept {
    for (u32 i = 0; i < 16u; i += 2u) {
        const float a = v[i], b = v[i + 1u];
        v[i] = a + b; v[i + 1u] = a - b;
    }
    for (u32 i = 0; i < 16u; i += 4u) {
        for (u32 j = 0; j < 2u; ++j) {
            const float a = v[i + j], b = v[i + j + 2u];
            v[i + j] = a + b; v[i + j + 2u] = a - b;
        }
    }
    for (u32 i = 0; i < 16u; i += 8u) {
        for (u32 j = 0; j < 4u; ++j) {
            const float a = v[i + j], b = v[i + j + 4u];
            v[i + j] = a + b; v[i + j + 4u] = a - b;
        }
    }
    for (u32 j = 0; j < 8u; ++j) {
        const float a = v[j], b = v[j + 8u];
        v[j] = (a + b) * 0.25f; v[j + 8u] = (a - b) * 0.25f;
    }
}

constexpr int e2m1X2(int m) noexcept {
    const int a = 2 * m - 4;
    const int b = 4 * m - 16;
    const int m1 = m > a ? m : a;
    return m1 > b ? m1 : b;
}

inline float dequantNibble(u32 nib, float stepHalf) noexcept {
    const int m = int(nib & 7u);
    const int v2 = e2m1X2(m);
    const int s = 1 - int((nib & 8u) >> 2);
    return float(s * v2) * stepHalf;
}

inline u32 quantE2m1Scalar(float x, float invStep) noexcept {
    const float a = std::fabs(x) * invStep;
    const u32 m = u32(a > 0.25f) + u32(a >= 0.75f) + u32(a > 1.25f) +
                  u32(a >= 1.75f) + u32(a > 2.5f) + u32(a >= 3.5f) + u32(a > 5.0f);
    const u32 s = (x < 0.0f && m != 0u) ? 8u : 0u;
    return s | m;
}

inline float evalCapRef(const float v[16], float stepHalf, uint8_t outPacked[8]) noexcept {
    const float invStep = (stepHalf > 0.0f) ? (0.5f / stepHalf) : 0.0f;
    float sse = 0.0f;
    for (u32 p = 0; p < 8u; ++p) {
        const u32 ca = quantE2m1Scalar(v[2u * p], invStep);
        const u32 cb = quantE2m1Scalar(v[2u * p + 1u], invStep);
        const float ea = v[2u * p] - dequantNibble(ca, stepHalf);
        const float eb = v[2u * p + 1u] - dequantNibble(cb, stepHalf);
        sse += ea * ea + eb * eb;
        outPacked[p] = uint8_t(ca | (cb << 4));
    }
    return sse;
}

inline void encode160bRef(const uint16_t *srcF16, uint8_t *dstRecs,
                          u32 numToks, u32 dstTokOffset = 0u, u32 nHeads = kKvHeads) {
    require(srcF16 && dstRecs && nHeads >= 1u);
    for (u32 tok = 0; tok < numToks; ++tok) {
        for (u32 head = 0; head < nHeads; ++head) {
            const uint16_t *src = srcF16 + (u64(tok) * nHeads + head) * kHeadDim;
            uint8_t *dstRec = dstRecs + (u64(dstTokOffset + tok) * nHeads + head) * kRecordBytesPerHeadTok;
            for (u32 blk = 0; blk < kBlocksPerHead; ++blk) {
                float v[16];
                for (u32 i = 0; i < 16u; ++i) {
                    const float x = f16ToF32(src[blk * 16u + i]);
                    v[i] = std::isfinite(x) ? x : 0.0f;
                }
                h16InPlace(v);
                float amax = 0.0f;
                for (u32 i = 0; i < 16u; ++i) amax = std::fmax(amax, std::fabs(v[i]));
                uint8_t packed[8]{};
                uint16_t bestShBits = 0u;
                if (amax > 0.0f) {
                    const uint16_t sh6Bits = f32ToF16Rne(std::fmin(amax * (1.0f / 12.0f), 65504.0f));
                    const uint16_t sh4Bits = f32ToF16Rne(std::fmin(amax * 0.125f, 65504.0f));
                    const float sh6 = f16ToF32(sh6Bits);
                    const float sh4 = f16ToF32(sh4Bits);
                    uint8_t p6[8]{}, p4[8]{};
                    const float sse6 = evalCapRef(v, sh6, p6);
                    const float sse4 = evalCapRef(v, sh4, p4);
                    if (sse4 < sse6) {
                        std::memcpy(packed, p4, 8);
                        bestShBits = sh4Bits;
                    } else {
                        std::memcpy(packed, p6, 8);
                        bestShBits = sh6Bits;
                    }
                }
                std::memcpy(dstRec + blk * 8u, packed, 8);
                std::memcpy(dstRec + kNibbleBytesPerHeadTok + blk * 2u, &bestShBits, 2);
            }
        }
    }
}

inline void gatherDecodeFp16Ref(const uint8_t *srcRecs, const u32 *tokIndices, uint16_t *dstF16,
                                u32 topK, bool applyInvH16, u32 nHeads = kKvHeads) {
    require(srcRecs && tokIndices && dstF16 && topK <= kMaxTopK && nHeads >= 1u);
    for (u32 slot = 0; slot < topK; ++slot) {
        const u32 srcTok = tokIndices[slot];
        for (u32 head = 0; head < nHeads; ++head) {
            const uint8_t *srcRec = srcRecs + (u64(srcTok) * nHeads + head) * kRecordBytesPerHeadTok;
            uint16_t *dst = dstF16 + (u64(slot) * nHeads + head) * kHeadDim;
            for (u32 blk = 0; blk < kBlocksPerHead; ++blk) {
                uint16_t shBits = 0u;
                std::memcpy(&shBits, srcRec + kNibbleBytesPerHeadTok + blk * 2u, 2);
                const float sh = f16ToF32(shBits);
                float v[16];
                for (u32 p = 0; p < 8u; ++p) {
                    const uint8_t b = srcRec[blk * 8u + p];
                    v[2u * p]      = dequantNibble(u32(b & 0x0fu), sh);
                    v[2u * p + 1u] = dequantNibble(u32(b >> 4), sh);
                }
                if (applyInvH16) h16InPlace(v);
                for (u32 i = 0; i < 16u; ++i) dst[blk * 16u + i] = f32ToF16Rne(v[i]);
            }
        }
    }
}

inline void packKblkI8Ref(const uint16_t *srcF16, uint8_t *dstKblkI8,
                          u32 numBlocks, u32 dstBlockOffset = 0u, u32 srcStrideToks = 4u) {
    require(srcF16 && dstKblkI8 && (srcStrideToks == 1u || srcStrideToks == 4u));
    for (u32 blk = 0; blk < numBlocks; ++blk) {
        float v[kKblkDim];
        float amax = 0.0f;
        for (u32 c = 0; c < kKblkDim; ++c) {
            float val = 0.0f;
            if (srcStrideToks == 4u) {
                const uint16_t *base = srcF16 + u64(blk) * 512ULL + c;
                val = ((f16ToF32(base[0]) + f16ToF32(base[128])) +
                       (f16ToF32(base[256]) + f16ToF32(base[384]))) * 0.25f;
            } else {
                val = f16ToF32(srcF16[u64(blk) * 128ULL + c]);
            }
            if (!std::isfinite(val)) val = 0.0f;
            v[c] = val;
            amax = std::fmax(amax, std::fabs(val));
        }
        const float scale = amax * (1.0f / 127.0f);
        const float invScale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint8_t *dst = dstKblkI8 + u64(dstBlockOffset + blk) * kKblkI8Bytes;
        for (u32 c = 0; c < kKblkDim; ++c) {
            float clamped = v[c] * invScale;
            if (clamped > 127.0f) clamped = 127.0f;
            if (clamped < -127.0f) clamped = -127.0f;
            const int8_t q = int8_t(std::nearbyint(clamped));
            dst[c] = uint8_t(q);
        }
        std::memcpy(dst + kKblkDim, &scale, sizeof(scale));
    }
}

// Minimal OpenCL dispatch facade matching GdnGpuEngine/QsaGpuEngine conventions.
struct Kv4GpuEngine {
    GdnClApi api{};
    Kernel kEncode = nullptr;
    Kernel kGather = nullptr;
    Kernel kPackKblk = nullptr;
    bool ready = false;

    bool init(const GdnClApi &a, Kernel encodeK, Kernel gatherK, Kernel packKblkK) {
        api = a;
        kEncode = encodeK;
        kGather = gatherK;
        kPackKblk = packKblkK;
        ready = api.clSetKernelArg && api.clEnqueueNDRangeKernel && api.clFinish &&
                kEncode && kGather && kPackKblk;
        return ready;
    }

    bool enqueueEncode(Queue q, Mem srcK, Mem srcV, Mem dstK, Mem dstV,
                       u32 numToks, u32 dstTokOffset, u32 nHeads = kKvHeads, bool waitFinish = true) const {
        if (!ready || !q || !srcK || !srcV || !dstK || !dstV || !numToks || !nHeads) return false;
        const size_t gsz[3] = {16u, (size_t(numToks) + 3u) & ~size_t(3u), size_t(nHeads) * 2u};
        const size_t lsz[3] = {16u, 4u, 1u};
        bool ok = !api.clSetKernelArg(kEncode, 0, sizeof(srcK), &srcK) &&
                  !api.clSetKernelArg(kEncode, 1, sizeof(srcV), &srcV) &&
                  !api.clSetKernelArg(kEncode, 2, sizeof(dstK), &dstK) &&
                  !api.clSetKernelArg(kEncode, 3, sizeof(dstV), &dstV) &&
                  !api.clSetKernelArg(kEncode, 4, sizeof(numToks), &numToks) &&
                  !api.clSetKernelArg(kEncode, 5, sizeof(dstTokOffset), &dstTokOffset) &&
                  !api.clSetKernelArg(kEncode, 6, sizeof(nHeads), &nHeads) &&
                  !api.clEnqueueNDRangeKernel(q, kEncode, 3, nullptr, gsz, lsz, 0, nullptr, nullptr);
        if (ok && api.clFlush && !waitFinish) (void)api.clFlush(q);
        if (ok && waitFinish) ok = !api.clFinish(q);
        return ok;
    }

    bool enqueueGatherDecode(Queue q, Mem srcK, Mem srcV, Mem tokIndices, Mem dstK, Mem dstV,
                             u32 topK, u32 applyInvH16 = 1u, u32 nHeads = kKvHeads, bool waitFinish = true) const {
        if (!ready || !q || !srcK || !srcV || !tokIndices || !dstK || !dstV ||
            !topK || topK > kMaxTopK || !nHeads || applyInvH16 > 3u) return false;
        const size_t gsz[3] = {16u, (size_t(topK) + 3u) & ~size_t(3u), size_t(nHeads) * 2u};
        const size_t lsz[3] = {16u, 4u, 1u};
        bool ok = !api.clSetKernelArg(kGather, 0, sizeof(srcK), &srcK) &&
                  !api.clSetKernelArg(kGather, 1, sizeof(srcV), &srcV) &&
                  !api.clSetKernelArg(kGather, 2, sizeof(tokIndices), &tokIndices) &&
                  !api.clSetKernelArg(kGather, 3, sizeof(dstK), &dstK) &&
                  !api.clSetKernelArg(kGather, 4, sizeof(dstV), &dstV) &&
                  !api.clSetKernelArg(kGather, 5, sizeof(topK), &topK) &&
                  !api.clSetKernelArg(kGather, 6, sizeof(nHeads), &nHeads) &&
                  !api.clSetKernelArg(kGather, 7, sizeof(applyInvH16), &applyInvH16) &&
                  !api.clEnqueueNDRangeKernel(q, kGather, 3, nullptr, gsz, lsz, 0, nullptr, nullptr);
        if (ok && api.clFlush && !waitFinish) (void)api.clFlush(q);
        if (ok && waitFinish) ok = !api.clFinish(q);
        return ok;
    }

    bool enqueuePackKblk(Queue q, Mem srcKblk, Mem dstKblkI8,
                         u32 numBlocks, u32 dstBlockOffset, u32 srcStrideToks = 4u, bool waitFinish = true) const {
        if (!ready || !q || !srcKblk || !dstKblkI8 || !numBlocks ||
            (srcStrideToks != 1u && srcStrideToks != 4u)) return false;
        const size_t gsz[2] = {32u, size_t(numBlocks)};
        const size_t lsz[2] = {32u, 1u};
        bool ok = !api.clSetKernelArg(kPackKblk, 0, sizeof(srcKblk), &srcKblk) &&
                  !api.clSetKernelArg(kPackKblk, 1, sizeof(dstKblkI8), &dstKblkI8) &&
                  !api.clSetKernelArg(kPackKblk, 2, sizeof(numBlocks), &numBlocks) &&
                  !api.clSetKernelArg(kPackKblk, 3, sizeof(dstBlockOffset), &dstBlockOffset) &&
                  !api.clSetKernelArg(kPackKblk, 4, sizeof(srcStrideToks), &srcStrideToks) &&
                  !api.clEnqueueNDRangeKernel(q, kPackKblk, 2, nullptr, gsz, lsz, 0, nullptr, nullptr);
        if (ok && api.clFlush && !waitFinish) (void)api.clFlush(q);
        if (ok && waitFinish) ok = !api.clFinish(q);
        return ok;
    }
};

} // namespace kv4
