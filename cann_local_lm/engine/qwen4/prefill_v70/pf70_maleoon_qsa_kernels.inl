// Private modular unit included by pf70_maleoon_cl.h — do not include directly.

// ============================================================================
// Wave-3b True 3-IP Maleoon 916 GPU QSA Engine (pf70::maleoon::QsaGpuEngine)
// Runs arbitrary 128-row-aligned QSA query panels [mLo, mHi) over zero-copy
// 0x2067 DMA-BUF workMem (pf70_work_gm) + stateMem (pd_state_gm) concurrently
// with NPU pf70_qsa_ao subMode=2 and 8-core CPU pf70_cpu_qsa!
//   - Unified Dense + Sparse (exact 12-step bisection 508-block selection)
//   - ZERO-__local 4x4 GQA half4 QK^T (4x K reuse + 4x Q reuse, 48 regs)
//   - L1/L2-hot FP32 exact softmax -> normalized half4 P (zero PV overflow)
//   - ZERO-__local 8x8 GQA half4 PV + sigmoid(gate) (8x V reuse, 52 regs)
//   - Direct A8_4K NZ (232 MiB) + SC_4K (344 MiB + 32 KiB) output (zero CPU sync!)
// ============================================================================
inline constexpr char qsaSource[] = R"CLC(
#ifdef cl_khr_fp16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif
#pragma OPENCL FP_CONTRACT OFF

#define QSA_AP_H    (248u << 19)
#define QSA_QIDX_H  ((320u << 19) + (2560u << 9))
#define QSA_ACT_B   (232u << 20)
#define QSA_SC4_F   ((344u << 18) + (32u << 8))

#define QSA_COS_F   40894464UL
#define QSA_SIN_F   41484288UL
#define QSA_KV_H    92274688UL
#define QSA_KBLK_H  426246144UL

inline float qsa_sigmoid(float x) {
    x = clamp(x, -40.f, 40.f);
    return native_recip(1.f + native_exp(-x));
}

inline uint qsa_nz4k(uint m, uint k) {
    return (((k >> 9) * 32u + (m >> 7)) << 16) + ((((k & 511u) >> 5) << 7) + (m & 127u)) * 32u + (k & 31u);
}

// Kernel 1: RMSNorm + Split-Half RoPE + *0.0625f -> qPrep[r, head, 256] FP16.
// Thread tid (0..31) owns RoPE pair (tid, tid+32) + float4(64+tid*4) + float2(192+tid*2) = 8 dims (zero RoPE shuffle!).
// Global: (32, mCnt, 16), Local: (32, 1, 1).
__attribute__((reqd_work_group_size(32,1,1)))
__kernel void pf70_qsa_cl_qprep(
    __global const half *workH,
    __global const float *stateF,
    __global const float *qnormAll,
    __global half *qPrep,
    uint qsaIdx, uint start, uint mTileLo, uint mCnt)
{
    const uint tid  = get_local_id(0);
    const uint r    = get_global_id(1);
    const uint head = get_global_id(2);
    if (r >= mCnt || head >= 16u) return;

    const uint m = mTileLo + r;
    const uint pos = start + m;
    __global const half *qSrc = workH + QSA_AP_H + ((2u * head) * 4096u + m) * 256u;
    __global const float *w = qnormAll + qsaIdx * 256u;

    const float q0 = (float)qSrc[tid];
    const float q1 = (float)qSrc[tid + 32u];
    const uint cA = 64u + (tid << 2);
    const uint cB = 192u + (tid << 1);
    const float4 vA = vload_half4(0, qSrc + cA);
    const float2 vB = vload_half2(0, qSrc + cB);

    __local float lss[32];
    lss[tid] = q0 * q0 + q1 * q1 + dot(vA, vA) + dot(vB, vB);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint st = 16u; st > 0u; st >>= 1) {
        if (tid < st) lss[tid] += lss[tid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = 0.0625f / sqrt(lss[0] * (1.f / 256.f) + 1.e-6f);

    const float x = q0 * w[tid] * inv;
    const float y = q1 * w[tid + 32u] * inv;
    const float co = stateF[QSA_COS_F + (ulong)pos * 32UL + tid];
    const float sn = stateF[QSA_SIN_F + (ulong)pos * 32UL + tid];

    __global half *dst = qPrep + (r * 16u + head) * 256u;
    dst[tid]       = convert_half_rte(x * co - y * sn);
    dst[tid + 32u] = convert_half_rte(y * co + x * sn);
    vstore_half4_rte(vA * vload4(0, w + cA) * (float4)(inv), 0, dst + cA);
    vstore_half2_rte(vB * vload2(0, w + cB) * (float2)(inv), 0, dst + cB);
}

// Kernel 2a (Sparse only): ZERO-__local 4x4 half4 indexer score QidxH[0..3, m..m+3] @ kblk[b..b+3]^T!
// Reuses kblk 4x across 4 consecutive queries; writes FP32 scores into idxScores (aliased onto idle scoresBuf!).
// Global: (((maxComp+3)/4 + 7)&~7, ((mCnt+3)/4 + 7)&~7), Local: (8, 8).
// Kernel 1b: 100% coalesced-read + 100% coalesced-write K transpose:
// stateH[pos, kvHead, 256] -> kTransBuf[kvHead, d8(0..31), pos, 8] (ZERO __local, ~0.25ms once per layer!).
// Makes QK^T K loads 100% coalesced 512B bursts (Dense) & 64B exact cache-line bursts per 4-key block (Sparse)!
// Global: (32, (maxPos + 7)&~7, 2), Local: (8, 8, 1).
__attribute__((reqd_work_group_size(8,8,1)))
__kernel void pf70_qsa_cl_ktrans(
    __global const half *stateH,
    __global half *kTransBuf,
    uint qsaIdx, uint maxPos, uint posStride)
{
    const uint d8     = get_global_id(0); // 0..31 -> dims d8*8 .. d8*8+7
    const uint pos    = get_global_id(1);
    const uint kvHead = get_global_id(2); // 0 or 1
    if (d8 >= 32u || pos >= maxPos || kvHead >= 2u) return;

    __global const half *src = stateH + QSA_KV_H + (ulong)qsaIdx * (18432UL * 1024UL) +
                               (ulong)pos * 512UL + (ulong)kvHead * 256UL + (ulong)(d8 << 3);
    half4 k0 = vload4(0, src);
    half4 k1 = vload4(0, src + 4u);
    __global half *dst = kTransBuf + (((ulong)kvHead * 32UL + d8) * (ulong)posStride + (ulong)pos) * 8UL;
    vstore4(k0, 0, dst);
    vstore4(k1, 0, dst + 4u);
}

// Kernel 2a (Sparse only): ZERO-__local 4x8 outer-product native half4 indexer score (matches pf70_gdn_cl_kk_qk!).
// 8 half4 acc (16 regs) + 2 base ptrs = ~34 regs -> 100% occupancy, 4x kblk & 8x qidx reuse, zero horizontal sums!
// Global: ((((maxComp+7)>>3)+7)&~7, (((mCnt+3)>>2)+7)&~7), Local: (8, 8).
__attribute__((reqd_work_group_size(8,8,1)))
__kernel void pf70_qsa_cl_idx_score(
    __global const half *workH,
    __global const half *stateH,
    __global float *idxScores,
    uint qsaIdx, uint mTileLo, uint mCnt, uint maxComp, uint idxStride)
{
    const uint b0 = get_global_id(0) << 3;
    const uint r0 = get_global_id(1) << 2;
    if (b0 >= maxComp || r0 >= mCnt) return;

    __global const half *kblk = stateH + QSA_KBLK_H + (ulong)qsaIdx * (4608UL * 128UL);
    const uint b1 = min(b0 + 1u, maxComp - 1u), b2 = min(b0 + 2u, maxComp - 1u), b3 = min(b0 + 3u, maxComp - 1u);
    const uint b4 = min(b0 + 4u, maxComp - 1u), b5 = min(b0 + 5u, maxComp - 1u), b6 = min(b0 + 6u, maxComp - 1u), b7 = min(b0 + 7u, maxComp - 1u);
    const uint r1 = min(r0 + 1u, mCnt - 1u), r2 = min(r0 + 2u, mCnt - 1u), r3 = min(r0 + 3u, mCnt - 1u);

    float4 s0a=(float4)(0.f), s0b=(float4)(0.f), s1a=(float4)(0.f), s1b=(float4)(0.f);
    float4 s2a=(float4)(0.f), s2b=(float4)(0.f), s3a=(float4)(0.f), s3b=(float4)(0.f);
    for (uint h = 0u; h < 4u; ++h) {
        __global const half *qBase = workH + QSA_QIDX_H + h * (4096u * 128u);
        half4 c0a=(half4)(0.h), c0b=(half4)(0.h), c1a=(half4)(0.h), c1b=(half4)(0.h);
        half4 c2a=(half4)(0.h), c2b=(half4)(0.h), c3a=(half4)(0.h), c3b=(half4)(0.h);
        for (uint j = 0u; j < 128u; j += 4u) {
            half4 a0 = vload4(0, qBase + (mTileLo + r0) * 128u + j);
            half4 a1 = vload4(0, qBase + (mTileLo + r1) * 128u + j);
            half4 a2 = vload4(0, qBase + (mTileLo + r2) * 128u + j);
            half4 a3 = vload4(0, qBase + (mTileLo + r3) * 128u + j);
            {
                half4 k0 = vload4(0, kblk + (ulong)b0 * 128UL + j);
                half4 k1 = vload4(0, kblk + (ulong)b1 * 128UL + j);
                half4 k2 = vload4(0, kblk + (ulong)b2 * 128UL + j);
                half4 k3 = vload4(0, kblk + (ulong)b3 * 128UL + j);
                half4 bk0=(half4)(k0.x,k1.x,k2.x,k3.x), bk1=(half4)(k0.y,k1.y,k2.y,k3.y);
                half4 bk2=(half4)(k0.z,k1.z,k2.z,k3.z), bk3=(half4)(k0.w,k1.w,k2.w,k3.w);
                c0a = mad((half4)(a0.x), bk0, mad((half4)(a0.y), bk1, mad((half4)(a0.z), bk2, mad((half4)(a0.w), bk3, c0a))));
                c1a = mad((half4)(a1.x), bk0, mad((half4)(a1.y), bk1, mad((half4)(a1.z), bk2, mad((half4)(a1.w), bk3, c1a))));
                c2a = mad((half4)(a2.x), bk0, mad((half4)(a2.y), bk1, mad((half4)(a2.z), bk2, mad((half4)(a2.w), bk3, c2a))));
                c3a = mad((half4)(a3.x), bk0, mad((half4)(a3.y), bk1, mad((half4)(a3.z), bk2, mad((half4)(a3.w), bk3, c3a))));
            }
            {
                half4 k4 = vload4(0, kblk + (ulong)b4 * 128UL + j);
                half4 k5 = vload4(0, kblk + (ulong)b5 * 128UL + j);
                half4 k6 = vload4(0, kblk + (ulong)b6 * 128UL + j);
                half4 k7 = vload4(0, kblk + (ulong)b7 * 128UL + j);
                half4 bk0=(half4)(k4.x,k5.x,k6.x,k7.x), bk1=(half4)(k4.y,k5.y,k6.y,k7.y);
                half4 bk2=(half4)(k4.z,k5.z,k6.z,k7.z), bk3=(half4)(k4.w,k5.w,k6.w,k7.w);
                c0b = mad((half4)(a0.x), bk0, mad((half4)(a0.y), bk1, mad((half4)(a0.z), bk2, mad((half4)(a0.w), bk3, c0b))));
                c1b = mad((half4)(a1.x), bk0, mad((half4)(a1.y), bk1, mad((half4)(a1.z), bk2, mad((half4)(a1.w), bk3, c1b))));
                c2b = mad((half4)(a2.x), bk0, mad((half4)(a2.y), bk1, mad((half4)(a2.z), bk2, mad((half4)(a2.w), bk3, c2b))));
                c3b = mad((half4)(a3.x), bk0, mad((half4)(a3.y), bk1, mad((half4)(a3.z), bk2, mad((half4)(a3.w), bk3, c3b))));
            }
        }
        s0a += fmax((float4)(0.f), convert_float4(c0a)); s0b += fmax((float4)(0.f), convert_float4(c0b));
        s1a += fmax((float4)(0.f), convert_float4(c1a)); s1b += fmax((float4)(0.f), convert_float4(c1b));
        s2a += fmax((float4)(0.f), convert_float4(c2a)); s2b += fmax((float4)(0.f), convert_float4(c2b));
        s3a += fmax((float4)(0.f), convert_float4(c3a)); s3b += fmax((float4)(0.f), convert_float4(c3b));
    }
    if (b0 + 8u <= maxComp) {
        vstore4(s0a, 0, idxScores + r0 * idxStride + b0); vstore4(s0b, 0, idxScores + r0 * idxStride + b0 + 4u);
        if (r0 + 1u < mCnt) { vstore4(s1a, 0, idxScores + (r0 + 1u) * idxStride + b0); vstore4(s1b, 0, idxScores + (r0 + 1u) * idxStride + b0 + 4u); }
        if (r0 + 2u < mCnt) { vstore4(s2a, 0, idxScores + (r0 + 2u) * idxStride + b0); vstore4(s2b, 0, idxScores + (r0 + 2u) * idxStride + b0 + 4u); }
        if (r0 + 3u < mCnt) { vstore4(s3a, 0, idxScores + (r0 + 3u) * idxStride + b0); vstore4(s3b, 0, idxScores + (r0 + 3u) * idxStride + b0 + 4u); }
    } else {
        const uint remB = maxComp - b0;
        #define QSA_IDX_STORE_ROW(RR, SA, SB) do { \
            if ((RR) < mCnt) { \
                __global float *dst = idxScores + (RR) * idxStride + b0; \
                if (remB > 0u) dst[0] = (SA).x; if (remB > 1u) dst[1] = (SA).y; \
                if (remB > 2u) dst[2] = (SA).z; if (remB > 3u) dst[3] = (SA).w; \
                if (remB > 4u) dst[4] = (SB).x; if (remB > 5u) dst[5] = (SB).y; \
                if (remB > 6u) dst[6] = (SB).z; if (remB > 7u) dst[7] = (SB).w; \
            } \
        } while (0)
        QSA_IDX_STORE_ROW(r0, s0a, s0b); QSA_IDX_STORE_ROW(r0 + 1u, s1a, s1b);
        QSA_IDX_STORE_ROW(r0 + 2u, s2a, s2b); QSA_IDX_STORE_ROW(r0 + 3u, s3a, s3b);
        #undef QSA_IDX_STORE_ROW
    }
}

// Kernel 2b (Sparse only): Exact 12-step bisection top-508 block selector (100% bit-exact to selectSparseBlocks508!).
// Global: (64, mCnt), Local: (64, 1).
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void pf70_qsa_cl_select_top508(
    __global const float *idxScores,
    __global ushort *selBuf,
    uint start, uint mTileLo, uint mCnt, uint idxStride)
{
    const uint tid = get_local_id(0);
    const uint r   = get_global_id(1);
    if (r >= mCnt) return;

    const uint pos = start + mTileLo + r;
    const uint nBlocks = (pos + 1u) >> 2;
    if (nBlocks <= 524u) return;

    __global const float *sc = idxScores + r * idxStride;
    __global ushort *selOut = selBuf + r * 512u;
    const uint nFree = nBlocks - 16u;

    __local float lmax[64];
    __local uint  lcnt[64];
    __local uint  ltie[64];
    __local float llo, lhi;
    __local uint  lneed;

    float mx = 0.f;
    for (uint b = tid; b < nBlocks; b += 64u) mx = fmax(mx, sc[b]);
    lmax[tid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint st = 32u; st > 0u; st >>= 1) {
        if (tid < st) lmax[tid] = fmax(lmax[tid], lmax[tid + st]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0u) { llo = 0.f; lhi = lmax[0]; }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (uint step = 0u; step < 12u; ++step) {
        const float mid = 0.5f * (llo + lhi);
        uint c = 0u;
        for (uint b = tid; b < nFree; b += 64u) c += (sc[b] >= mid) ? 1u : 0u;
        lcnt[tid] = c;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint st = 32u; st > 0u; st >>= 1) {
            if (tid < st) lcnt[tid] += lcnt[tid + st];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (tid == 0u) {
            if (16u + lcnt[0] >= 508u) llo = mid; else lhi = mid;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float lo = llo, hi = lhi;
    const uint bLo = (nFree * tid) / 64u;
    const uint bHi = (nFree * (tid + 1u)) / 64u;
    uint myStrict = 0u, myTie = 0u;
    for (uint b = bLo; b < bHi; ++b) {
        const float v = sc[b];
        if (v > hi) ++myStrict;
        else if (v >= lo) ++myTie;
    }
    lcnt[tid] = myStrict;
    ltie[tid] = myTie;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0u) {
        uint sAcc = 0u, tAcc = 0u;
        for (uint i = 0u; i < 64u; ++i) {
            uint sv = lcnt[i], tv = ltie[i];
            lcnt[i] = sAcc;
            ltie[i] = tAcc;
            sAcc += sv;
            tAcc += tv;
        }
        lneed = (16u + sAcc < 508u) ? (508u - 16u - sAcc) : 0u;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint need = lneed;
    const uint tOff = ltie[tid];
    uint outPos = lcnt[tid] + min(tOff, need);
    uint tieRem = (tOff < need) ? (need - tOff) : 0u;
    for (uint b = bLo; b < bHi; ++b) {
        const float v = sc[b];
        if (v > hi) {
            selOut[outPos++] = (ushort)b;
        } else if (v >= lo && tieRem > 0u) {
            --tieRem;
            selOut[outPos++] = (ushort)b;
        }
    }
    if (tid < 16u) selOut[492u + tid] = (ushort)(nFree + tid);
}

// Kernel 3: ZERO-__local 8-GQA-head x 2-key COALESCED-kTrans vload8 half4 QK^T -> scoresBuf!
// Each thread computes ALL 8 GQA heads x 2 consecutive keys (kSlot0, kSlot0+1 in the same 4-key block!):
//   - Only 1 selBuf lookup per 2 keys, 10x vload8 (128-bit LSU) for 32 half4 FMAs (3.6x fewer LSU ops!)
//   - Dense:  16 lanes x 2 keys x 16B = 512B contiguous burst!
//   - Sparse: 2 lanes x 2 keys x 16B = 64B exact cache line per sparse block!
//   - Q[r, h0..h7, d8*8..+7]: 16x L1D uniform broadcast AND 2x register reuse across (kA, kB)!
// Global: (((actualKeyStride>>1) + 15)&~15, (mCnt + 1)&~1, 2), Local: (16, 2, 1).
__attribute__((reqd_work_group_size(16,2,1)))
__kernel void pf70_qsa_cl_qk(
    __global const half *qPrep,
    __global const half *kTransBuf,
    __global const ushort *selBuf,
    __global half *scoresBuf,
    uint posStride, uint start, uint mTileLo, uint mCnt, uint keyStride, uint sparseMode)
{
    const uint kPair  = get_global_id(0);
    const uint r      = get_global_id(1);
    const uint kvHead = get_global_id(2); // 0 or 1 -> ALL 8 GQA heads [kvHead*8 .. kvHead*8+7]
    if (r >= mCnt || kvHead >= 2u) return;

    const uint pos = start + mTileLo + r;
    const uint comp = (pos + 1u) >> 2;
    const uint rowSparse = (sparseMode != 0u && comp > 524u) ? 1u : 0u;
    const uint nKeys = rowSparse ? (2032u + ((pos + 1u) - (comp << 2))) : (pos + 1u);
    const uint kSlot = kPair << 1;
    if (kSlot >= nKeys) return;
    const uint hasSecond = (kSlot + 1u < nKeys) ? 1u : 0u;

    const uint bi = kSlot >> 2;
    const uint kReal0 = rowSparse
        ? (((bi < 508u) ? ((uint)selBuf[r * 512u + bi] << 2) : (comp << 2)) | (kSlot & 3u))
        : kSlot;
    const uint kReal1 = hasSecond ? (kReal0 + 1u) : kReal0;
    const uint h0 = kvHead << 3;

    const ulong planeStride = (ulong)posStride * 8UL;
    __global const half *kBase0 = kTransBuf + (ulong)kvHead * 32UL * planeStride + (ulong)kReal0 * 8UL;
    __global const half *kBase1 = kTransBuf + (ulong)kvHead * 32UL * planeStride + (ulong)kReal1 * 8UL;
    __global const half *qBase  = qPrep + (r * 16u + h0) * 256u;

    half4 a0=(half4)(0.h), a1=(half4)(0.h), a2=(half4)(0.h), a3=(half4)(0.h);
    half4 a4=(half4)(0.h), a5=(half4)(0.h), a6=(half4)(0.h), a7=(half4)(0.h);
    half4 b0=(half4)(0.h), b1=(half4)(0.h), b2=(half4)(0.h), b3=(half4)(0.h);
    half4 b4=(half4)(0.h), b5=(half4)(0.h), b6=(half4)(0.h), b7=(half4)(0.h);

    for (uint d8 = 0u; d8 < 32u; ++d8) {
        const ulong off = (ulong)d8 * planeStride;
        half8 ka = vload8(0, kBase0 + off);
        half8 kb = vload8(0, kBase1 + off);
        const uint d = d8 << 3;

        #define QSA_QK2_H(HH, CA, CB) do { \
            half8 vq = vload8(0, qBase + (HH) * 256u + d); \
            CA = mad(vq.lo, ka.lo, mad(vq.hi, ka.hi, CA)); \
            CB = mad(vq.lo, kb.lo, mad(vq.hi, kb.hi, CB)); \
        } while (0)
        QSA_QK2_H(0u, a0, b0); QSA_QK2_H(1u, a1, b1);
        QSA_QK2_H(2u, a2, b2); QSA_QK2_H(3u, a3, b3);
        QSA_QK2_H(4u, a4, b4); QSA_QK2_H(5u, a5, b5);
        QSA_QK2_H(6u, a6, b6); QSA_QK2_H(7u, a7, b7);
        #undef QSA_QK2_H
    }

    __global half *scBase = scoresBuf + (ulong)(r * 16u + h0) * keyStride + kSlot;
    #define QSA_QK2_ST(HH, CA, CB) do { \
        half s0 = convert_half_rte(((float)(CA).x + (float)(CA).y) + ((float)(CA).z + (float)(CA).w)); \
        if (hasSecond) { \
            half s1 = convert_half_rte(((float)(CB).x + (float)(CB).y) + ((float)(CB).z + (float)(CB).w)); \
            vstore2((half2)(s0, s1), 0, scBase + (ulong)(HH) * keyStride); \
        } else { \
            scBase[(ulong)(HH) * keyStride] = s0; \
        } \
    } while (0)
    QSA_QK2_ST(0u, a0, b0); QSA_QK2_ST(1u, a1, b1);
    QSA_QK2_ST(2u, a2, b2); QSA_QK2_ST(3u, a3, b3);
    QSA_QK2_ST(4u, a4, b4); QSA_QK2_ST(5u, a5, b5);
    QSA_QK2_ST(6u, a6, b6); QSA_QK2_ST(7u, a7, b7);
    #undef QSA_QK2_ST
}

// Kernel 4: Fast native_exp L1/L2-hot FP32 in-place Softmax on scoresBuf[r, head, 0..nKeys) -> normalized half4 P!
// Global: (64, mCnt, 16), Local: (64, 1, 1).
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void pf70_qsa_cl_softmax(
    __global half *scoresBuf,
    uint start, uint mTileLo, uint mCnt, uint keyStride, uint sparseMode)
{
    const uint tid  = get_local_id(0);
    const uint r    = get_global_id(1);
    const uint head = get_global_id(2);
    if (r >= mCnt || head >= 16u) return;

    const uint pos = start + mTileLo + r;
    const uint comp = (pos + 1u) >> 2;
    const uint rowSparse = (sparseMode != 0u && comp > 524u) ? 1u : 0u;
    const uint nKeys = rowSparse ? (2032u + ((pos + 1u) - (comp << 2))) : (pos + 1u);
    const uint nPad4 = (nKeys + 3u) & ~3u;
    __global half *row = scoresBuf + (ulong)(r * 16u + head) * keyStride;

    __local float lred[64];
    float mx = -3.40282346e38f;
    for (uint j = tid << 2; j < nPad4; j += 256u) {
        float4 v = convert_float4(vload4(0, row + j));
        if (j + 4u <= nKeys) {
            mx = fmax(mx, fmax(fmax(v.x, v.y), fmax(v.z, v.w)));
        } else {
            if (j + 0u < nKeys) mx = fmax(mx, v.x);
            if (j + 1u < nKeys) mx = fmax(mx, v.y);
            if (j + 2u < nKeys) mx = fmax(mx, v.z);
            if (j + 3u < nKeys) mx = fmax(mx, v.w);
        }
    }
    lred[tid] = mx;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint st = 32u; st > 0u; st >>= 1) {
        if (tid < st) lred[tid] = fmax(lred[tid], lred[tid + st]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float rowMax = lred[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float sum = 0.f;
    for (uint j = tid << 2; j < nPad4; j += 256u) {
        float4 v = convert_float4(vload4(0, row + j));
        float4 e = native_exp(fmax(v - (float4)(rowMax), (float4)(-87.3365f)));
        if (j + 4u <= nKeys) {
            sum += (e.x + e.y) + (e.z + e.w);
        } else {
            if (j + 0u < nKeys) sum += e.x;
            if (j + 1u < nKeys) sum += e.y;
            if (j + 2u < nKeys) sum += e.z;
            if (j + 3u < nKeys) sum += e.w;
        }
    }
    lred[tid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint st = 32u; st > 0u; st >>= 1) {
        if (tid < st) lred[tid] += lred[tid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float invL = native_recip(fmax(lred[0], 1.e-12f));

    for (uint j = tid << 2; j < nPad4; j += 256u) {
        float4 v = convert_float4(vload4(0, row + j));
        float4 p = native_exp(fmax(v - (float4)(rowMax), (float4)(-87.3365f))) * (float4)(invL);
        if (j + 4u > nKeys) {
            if (j + 1u >= nKeys) p.y = 0.f;
            if (j + 2u >= nKeys) p.z = 0.f;
            if (j + 3u >= nKeys) p.w = 0.f;
        }
        vstore4(convert_half4_rte(p), 0, row + j);
    }
}

// Kernel 5: ZERO-__local 8x4 GQA 64-lane native half4 PV + sigmoid(gate) -> gatedBuf[r, head, 256] FP32!
// ALL 8 GQA heads x 4 dims (tx=0..63 -> 64x8B=512B 100% coalesced V!): HALF the V DRAM traffic vs 4x8!
// ONLY 8 half4 acc (16 regs) + 8 vp (16 regs) + 2 ptrs (~42 regs = 100% MAX OCCUPANCY) + Local(64,2,1) shares V across 2 rows!
// Global: (64, (mCnt + 1)&~1, 2), Local: (64, 2, 1).
__attribute__((reqd_work_group_size(64,2,1)))
__kernel void pf70_qsa_cl_pv_gate(
    __global const half *scoresBuf,
    __global const half *stateH,
    __global const ushort *selBuf,
    __global const half *workH,
    __global float *gatedBuf,
    uint qsaIdx, uint start, uint mTileLo, uint mCnt, uint keyStride, uint sparseMode)
{
    const uint tx     = get_global_id(0); // 0..63 -> 4 contiguous dims c..c+3
    const uint r      = get_global_id(1);
    const uint kvHead = get_global_id(2); // 0 or 1 -> ALL 8 GQA heads [kvHead*8 .. kvHead*8+7]
    if (tx >= 64u || r >= mCnt || kvHead >= 2u) return;

    const uint c = tx << 2;
    const uint m = mTileLo + r;
    const uint pos = start + m;
    const uint comp = (pos + 1u) >> 2;
    const uint rowSparse = (sparseMode != 0u && comp > 524u) ? 1u : 0u;
    const uint nKeys = rowSparse ? (2032u + ((pos + 1u) - (comp << 2))) : (pos + 1u);
    const uint fullBlks = nKeys >> 2;
    const uint tailK = nKeys & 3u;
    const uint h0 = kvHead << 3;

    __global const half *vLayer = stateH + QSA_KV_H + (ulong)qsaIdx * (18432UL * 1024UL) +
                                  (18432UL * 512UL) + (ulong)kvHead * 256UL + c;
    __global const half *pBase = scoresBuf + (ulong)(r * 16u + h0) * keyStride;

    half4 o0=(half4)(0.h), o1=(half4)(0.h), o2=(half4)(0.h), o3=(half4)(0.h);
    half4 o4=(half4)(0.h), o5=(half4)(0.h), o6=(half4)(0.h), o7=(half4)(0.h);

    for (uint bi = 0u; bi < fullBlks; ++bi) {
        const uint kSlot = bi << 2;
        const uint kBase = rowSparse ? ((uint)selBuf[r * 512u + bi] << 2) : kSlot;
        half4 vp0 = vload4(0, pBase + 0UL * keyStride + kSlot);
        half4 vp1 = vload4(0, pBase + 1UL * keyStride + kSlot);
        half4 vp2 = vload4(0, pBase + 2UL * keyStride + kSlot);
        half4 vp3 = vload4(0, pBase + 3UL * keyStride + kSlot);
        half4 vp4 = vload4(0, pBase + 4UL * keyStride + kSlot);
        half4 vp5 = vload4(0, pBase + 5UL * keyStride + kSlot);
        half4 vp6 = vload4(0, pBase + 6UL * keyStride + kSlot);
        half4 vp7 = vload4(0, pBase + 7UL * keyStride + kSlot);

        __global const half *vr = vLayer + (ulong)kBase * 512UL;
        half4 v;
        v = vload4(0, vr + 0u);
        o0 = mad((half4)(vp0.x), v, o0); o1 = mad((half4)(vp1.x), v, o1);
        o2 = mad((half4)(vp2.x), v, o2); o3 = mad((half4)(vp3.x), v, o3);
        o4 = mad((half4)(vp4.x), v, o4); o5 = mad((half4)(vp5.x), v, o5);
        o6 = mad((half4)(vp6.x), v, o6); o7 = mad((half4)(vp7.x), v, o7);

        v = vload4(0, vr + 512u);
        o0 = mad((half4)(vp0.y), v, o0); o1 = mad((half4)(vp1.y), v, o1);
        o2 = mad((half4)(vp2.y), v, o2); o3 = mad((half4)(vp3.y), v, o3);
        o4 = mad((half4)(vp4.y), v, o4); o5 = mad((half4)(vp5.y), v, o5);
        o6 = mad((half4)(vp6.y), v, o6); o7 = mad((half4)(vp7.y), v, o7);

        v = vload4(0, vr + 1024u);
        o0 = mad((half4)(vp0.z), v, o0); o1 = mad((half4)(vp1.z), v, o1);
        o2 = mad((half4)(vp2.z), v, o2); o3 = mad((half4)(vp3.z), v, o3);
        o4 = mad((half4)(vp4.z), v, o4); o5 = mad((half4)(vp5.z), v, o5);
        o6 = mad((half4)(vp6.z), v, o6); o7 = mad((half4)(vp7.z), v, o7);

        v = vload4(0, vr + 1536u);
        o0 = mad((half4)(vp0.w), v, o0); o1 = mad((half4)(vp1.w), v, o1);
        o2 = mad((half4)(vp2.w), v, o2); o3 = mad((half4)(vp3.w), v, o3);
        o4 = mad((half4)(vp4.w), v, o4); o5 = mad((half4)(vp5.w), v, o5);
        o6 = mad((half4)(vp6.w), v, o6); o7 = mad((half4)(vp7.w), v, o7);
    }

    if (tailK > 0u) {
        const uint kSlot = fullBlks << 2;
        const uint kBase = rowSparse ? (comp << 2) : kSlot;
        half4 vp0 = vload4(0, pBase + 0UL * keyStride + kSlot);
        half4 vp1 = vload4(0, pBase + 1UL * keyStride + kSlot);
        half4 vp2 = vload4(0, pBase + 2UL * keyStride + kSlot);
        half4 vp3 = vload4(0, pBase + 3UL * keyStride + kSlot);
        half4 vp4 = vload4(0, pBase + 4UL * keyStride + kSlot);
        half4 vp5 = vload4(0, pBase + 5UL * keyStride + kSlot);
        half4 vp6 = vload4(0, pBase + 6UL * keyStride + kSlot);
        half4 vp7 = vload4(0, pBase + 7UL * keyStride + kSlot);
        __global const half *vr = vLayer + (ulong)kBase * 512UL;
        {
            half4 v = vload4(0, vr + 0u);
            o0 = mad((half4)(vp0.x), v, o0); o1 = mad((half4)(vp1.x), v, o1);
            o2 = mad((half4)(vp2.x), v, o2); o3 = mad((half4)(vp3.x), v, o3);
            o4 = mad((half4)(vp4.x), v, o4); o5 = mad((half4)(vp5.x), v, o5);
            o6 = mad((half4)(vp6.x), v, o6); o7 = mad((half4)(vp7.x), v, o7);
        }
        if (tailK > 1u) {
            half4 v = vload4(0, vr + 512u);
            o0 = mad((half4)(vp0.y), v, o0); o1 = mad((half4)(vp1.y), v, o1);
            o2 = mad((half4)(vp2.y), v, o2); o3 = mad((half4)(vp3.y), v, o3);
            o4 = mad((half4)(vp4.y), v, o4); o5 = mad((half4)(vp5.y), v, o5);
            o6 = mad((half4)(vp6.y), v, o6); o7 = mad((half4)(vp7.y), v, o7);
        }
        if (tailK > 2u) {
            half4 v = vload4(0, vr + 1024u);
            o0 = mad((half4)(vp0.z), v, o0); o1 = mad((half4)(vp1.z), v, o1);
            o2 = mad((half4)(vp2.z), v, o2); o3 = mad((half4)(vp3.z), v, o3);
            o4 = mad((half4)(vp4.z), v, o4); o5 = mad((half4)(vp5.z), v, o5);
            o6 = mad((half4)(vp6.z), v, o6); o7 = mad((half4)(vp7.z), v, o7);
        }
    }

#define QSA_GATE_OUT(HQ, OA) do { \
        const uint head = h0 + (HQ); \
        __global const half *gSrc = workH + QSA_AP_H + ((2u * head + 1u) * 4096u + m) * 256u + c; \
        float4 g = vload_half4(0, gSrc); \
        float4 s = (float4)(qsa_sigmoid(g.x), qsa_sigmoid(g.y), qsa_sigmoid(g.z), qsa_sigmoid(g.w)); \
        vstore4(convert_float4(OA) * s, 0, gatedBuf + (r * 16u + head) * 256u + c); \
    } while (0)
    QSA_GATE_OUT(0u, o0); QSA_GATE_OUT(1u, o1);
    QSA_GATE_OUT(2u, o2); QSA_GATE_OUT(3u, o3);
    QSA_GATE_OUT(4u, o4); QSA_GATE_OUT(5u, o5);
    QSA_GATE_OUT(6u, o6); QSA_GATE_OUT(7u, o7);
#undef QSA_GATE_OUT
}

// Kernel 6: Row peak reduction + INT8 A8_4K NZ (232 MiB) + SC_4K (344 MiB + 32 KiB) directly into workMem!
// Global: (256, mCnt), Local: (256, 1). Each thread owns 16 contiguous channels (4 x float4 -> 16 bytes of 32B NZ slice).
__attribute__((reqd_work_group_size(256,1,1)))
__kernel void pf70_qsa_cl_quant(
    __global const float *gatedBuf,
    __global float *workF,
    uint mTileLo, uint mCnt)
{
    const uint tid = get_local_id(0);
    const uint r   = get_global_id(1);
    if (r >= mCnt) return;

    const uint m = mTileLo + r;
    const uint k0 = tid << 4; // 0..4080 step 16
    __global const float *src = gatedBuf + r * 4096u + k0;
    float4 v0 = vload4(0, src + 0u), v1 = vload4(0, src + 4u);
    float4 v2 = vload4(0, src + 8u), v3 = vload4(0, src + 12u);

    float4 am = fmax(fmax(fabs(v0), fabs(v1)), fmax(fabs(v2), fabs(v3)));
    __local float lmx[256];
    lmx[tid] = fmax(fmax(am.x, am.y), fmax(am.z, am.w));
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint st = 128u; st > 0u; st >>= 1) {
        if (tid < st) lmx[tid] = fmax(lmx[tid], lmx[tid + st]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float peak = fmax(lmx[0], 1.e-6f);
    const float invSc = 127.f / peak;
    if (tid == 0u) workF[QSA_SC4_F + m] = peak / 127.f;

    __global char *dst = (__global char *)workF + QSA_ACT_B + qsa_nz4k(m, k0);
    vstore4(convert_char4_sat_rte(clamp(v0 * (float4)(invSc), -127.f, 127.f)), 0, dst + 0u);
    vstore4(convert_char4_sat_rte(clamp(v1 * (float4)(invSc), -127.f, 127.f)), 0, dst + 4u);
    vstore4(convert_char4_sat_rte(clamp(v2 * (float4)(invSc), -127.f, 127.f)), 0, dst + 8u);
    vstore4(convert_char4_sat_rte(clamp(v3 * (float4)(invSc), -127.f, 127.f)), 0, dst + 12u);
}
)CLC";
