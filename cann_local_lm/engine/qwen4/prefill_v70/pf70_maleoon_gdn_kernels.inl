// Private modular unit included by pf70_maleoon_cl.h — do not include directly.

// ============================================================================
// Wave-2 High-Throughput 3-IP Maleoon 916 OpenCL GDN Body Engine (CHUNK=128)
// Exact 16x16 register-resident + 16->32->64->128 block inversion, half KK/QK,
// native half4 5C StateS update, non-blocking prepareLayer, NEON ZN transpose!
// Keeps exact 9 kernel names and backward-compatible GdnGpuEngine C++ API!
// ============================================================================
inline constexpr char gdnSource[]=R"CLC(
#ifdef cl_khr_fp16
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#endif
#pragma OPENCL FP_CONTRACT OFF

#define GDN_META_F    (344u<<18)
#define GDN_AP_H      (248u<<19)
#define GDN_RAWO_F    (128u<<18)
#define GDN_BA_F      (GDN_META_F + 64u*256u)
#define GDN_GPU_PEAK  (GDN_META_F + 6096u*256u)

inline float gdn_sigmoid(float x) {
    x = clamp(x, -40.f, 40.f);
    return native_recip(1.f + native_exp(-x));
}
inline float gdn_ftz_exp(float x) {
    return x < -87.33654475f ? 0.f : native_exp(x);
}
inline float gdn_log_step(float ba, float bias, float ssm) {
    float x = ba + bias;
    float y = native_exp(-fabs(x));
    float sum = 1.f + y;
    float delta = sum - 1.f;
    float corr = (delta == 0.f) ? y : native_log(sum) * (y / delta);
    float v = ssm * (fmax(0.f, x) + corr);
    return clamp(v, -1048576.f, 0.f);
}

// Kernel 1 (4-row sliding window!): Loads convW ONCE for 4 rows (4x less weight traffic) & AP 7x vs 16x (2.3x less AP traffic)!
// z in [0..nPairs): Q, [nPairs..2*nPairs): K, [2*nPairs..3*nPairs): V_lo, [3*nPairs..4*nPairs): V_hi.
// Global: (32, nPad128/4, 4*nPairs), Local: (32, 1, 1).
__attribute__((reqd_work_group_size(32,1,1)))
__kernel void pf70_gdn_cl_conv(
    __global const half *workH,
    __global const float *convRingIn,
    __global const float *convW,
    __global half *qOut,
    __global half *kOut,
    __global half *vOut,
    uint gLo, uint nPairs, uint curStart, uint sValid, uint nPad128, uint globalOrigin)
{
    const uint tid = get_local_id(0);   // 0..31 (4 contiguous channels per lane)
    const uint t0  = get_global_id(1) << 2; // 4 consecutive rows t0..t0+3
    const uint z   = get_global_id(2);
    if (t0 >= nPad128 || z >= 4u * nPairs) return;

    const uint kind = z / nPairs;       // 0=Q, 1=K, 2=V_lo, 3=V_hi
    const uint pIdx = z - kind * nPairs;
    const uint hk   = gLo * 2u + pIdx;
    const uint c0   = tid << 2;

    __global half *dstBase = (kind == 0u) ? (qOut + (pIdx * nPad128 + t0) * 128u + c0)
                           : (kind == 1u) ? (kOut + (pIdx * nPad128 + t0) * 128u + c0)
                           : (vOut + (((kind - 2u) * nPairs + pIdx) * nPad128 + t0) * 128u + c0);

    if (t0 >= sValid) {
        vstore_half4_rte((float4)(0.f), 0, dstBase + 0u * 128u);
        vstore_half4_rte((float4)(0.f), 0, dstBase + 1u * 128u);
        vstore_half4_rte((float4)(0.f), 0, dstBase + 2u * 128u);
        vstore_half4_rte((float4)(0.f), 0, dstBase + 3u * 128u);
        return;
    }

    const uint hv = (kind == 3u) ? (hk + 16u) : hk;
    const uint planeId = (kind == 0u) ? (hk >> 1)
                       : (kind == 1u) ? (8u + (hk >> 1))
                       : (16u + (hv >> 1));
    const uint colOff = (hv & 1u) << 7;
    const uint chBase = planeId * 256u + colOff + c0;
    const uint lr0 = curStart + t0;
    const uint pos0 = globalOrigin + lr0;

    __global const half *apPlane = workH + GDN_AP_H + planeId * (4096u * 256u);
    float4 w0 = vload4(0, convW + 0u * 8192u + chBase);
    float4 w1 = vload4(0, convW + 1u * 8192u + chBase);
    float4 w2 = vload4(0, convW + 2u * 8192u + chBase);
    float4 w3 = vload4(0, convW + 3u * 8192u + chBase);

    float4 p0 = (t0 >= 3u) ? vload_half4(0, apPlane + (lr0 - 3u) * 256u + colOff + c0)
              : (pos0 >= 3u) ? vload4(0, convRingIn + ((pos0 + 0u) % 3u) * 8192u + chBase) : (float4)(0.f);
    float4 p1 = (t0 >= 2u) ? vload_half4(0, apPlane + (lr0 - 2u) * 256u + colOff + c0)
              : (pos0 >= 2u) ? vload4(0, convRingIn + ((pos0 + 1u) % 3u) * 8192u + chBase) : (float4)(0.f);
    float4 p2 = (t0 >= 1u) ? vload_half4(0, apPlane + (lr0 - 1u) * 256u + colOff + c0)
              : (pos0 >= 1u) ? vload4(0, convRingIn + ((pos0 + 2u) % 3u) * 8192u + chBase) : (float4)(0.f);

    __local float lss[32];
    const float qFactor = (kind == 0u) ? 0.0883883476f : 1.f;
    for (uint u = 0u; u < 4u; ++u) {
        if (t0 + u >= sValid) {
            vstore_half4_rte((float4)(0.f), 0, dstBase + u * 128u);
            continue;
        }
        float4 raw = vload_half4(0, apPlane + (lr0 + u) * 256u + colOff + c0);
        float4 sum = fma(p0, w0, fma(p1, w1, fma(p2, w2, raw * w3)));
        p0 = p1; p1 = p2; p2 = raw;
        float4 val = (float4)(
            sum.x * gdn_sigmoid(sum.x), sum.y * gdn_sigmoid(sum.y),
            sum.z * gdn_sigmoid(sum.z), sum.w * gdn_sigmoid(sum.w));
        if (kind < 2u) {
            lss[tid] = dot(val, val);
            barrier(CLK_LOCAL_MEM_FENCE);
            for (uint st = 16u; st > 0u; st >>= 1) {
                if (tid < st) lss[tid] += lss[tid + st];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            val *= (float4)(native_rsqrt(lss[0] + 1.e-6f) * qFactor);
        }
        vstore_half4_rte(val, 0, dstBase + u * 128u);
    }
}

// Kernel 1b: Save last min(3, sValid) raw AP rows into convRing for next strip/chunk!
// Global: (64, 3, 4*kGpuG), Local: (64, 1, 1).
__attribute__((reqd_work_group_size(64,1,1)))
__kernel void pf70_gdn_cl_ring_save(
    __global const half *workH,
    __global float *convRing,
    uint gLo, uint kGpuG, uint curStart, uint sValid, uint globalOrigin)
{
    const uint tid = get_local_id(0);
    const uint k   = get_global_id(1);
    const uint z   = get_global_id(2);
    if (k >= 3u || k >= sValid || z >= 4u * kGpuG) return;

    const uint g = gLo + (z % kGpuG);
    const uint band = z / kGpuG;
    const uint planeId = band * 8u + g;
    const uint t = sValid - 1u - k;
    const uint localRow = curStart + t;
    const uint slot = (globalOrigin + localRow) % 3u;
    const uint c0 = tid << 2;

    float4 raw = vload_half4(0, workH + GDN_AP_H + (planeId * 4096u + localRow) * 256u + c0);
    vstore4(raw, 0, convRing + slot * 8192u + planeId * 256u + c0);
}

// Kernel 2 (CHUNK=128): ZERO-__local 4x4 GEMM engine!
// mode == 0: 128x128 lower-tri KK & QK in native half4 -> half kkOut/qkOut (2x less DRAM!)
// mode == 1: Exact block-inversion T = -R_11 @ A_10 (B in {16, 32, 64}, FP32 acc -> half tBuf!)
// mode == 2: Exact block-inversion R_10 = T @ R_00  (B in {16, 32, 64}, FP32 acc -> half rBuf!)
__attribute__((reqd_work_group_size(8,8,1)))
__kernel void pf70_gdn_cl_kk_qk(
    __global const half *in0,
    __global const half *in1,
    __global half *out0,
    __global half *out1,
    uint argA, uint argB, uint argC, uint mode)
{
    const uint tx = get_global_id(0);
    const uint ty = get_global_id(1);
    const uint z  = get_global_id(2);

    if (mode == 0u) {
        // 4x8 register-blocked native half4 KK & QK (2x A-reuse, half workgroups!)
        // Global: (16, 32, 2 * nPairs * nChunks), Local: (8, 8, 1).
        const uint totalPC = argA * argB;
        if (tx >= 16u || ty >= 32u || z >= 2u * totalPC) return;
        if (ty < (tx << 1)) return; // strictly upper tile never read by solve!

        const uint isQk = (z >= totalPC) ? 1u : 0u;
        const uint pc   = isQk ? (z - totalPC) : z;
        const uint pIdx = pc / argB;
        const uint ch   = pc - pIdx * argB;
        const uint r = ty << 2;
        const uint c = tx << 3;

        __global const half *A = (isQk ? in0 : in1) + (pIdx * argC + ch * 128u) * 128u;
        __global const half *B = in1 + (pIdx * argC + ch * 128u) * 128u;
        __global half *dst = (isQk ? out1 : out0) + pc * 16384u;

        half4 c0a=(half4)(0.h), c1a=(half4)(0.h), c2a=(half4)(0.h), c3a=(half4)(0.h);
        half4 c0b=(half4)(0.h), c1b=(half4)(0.h), c2b=(half4)(0.h), c3b=(half4)(0.h);
        for (uint k0 = 0u; k0 < 128u; k0 += 4u) {
            half4 a0 = vload4(0, A + (r + 0u) * 128u + k0);
            half4 a1 = vload4(0, A + (r + 1u) * 128u + k0);
            half4 a2 = vload4(0, A + (r + 2u) * 128u + k0);
            half4 a3 = vload4(0, A + (r + 3u) * 128u + k0);
            half4 b0 = vload4(0, B + (c + 0u) * 128u + k0);
            half4 b1 = vload4(0, B + (c + 1u) * 128u + k0);
            half4 b2 = vload4(0, B + (c + 2u) * 128u + k0);
            half4 b3 = vload4(0, B + (c + 3u) * 128u + k0);
            half4 bk0 = (half4)(b0.x, b1.x, b2.x, b3.x), bk1 = (half4)(b0.y, b1.y, b2.y, b3.y);
            half4 bk2 = (half4)(b0.z, b1.z, b2.z, b3.z), bk3 = (half4)(b0.w, b1.w, b2.w, b3.w);
            c0a = mad((half4)(a0.x), bk0, mad((half4)(a0.y), bk1, mad((half4)(a0.z), bk2, mad((half4)(a0.w), bk3, c0a))));
            c1a = mad((half4)(a1.x), bk0, mad((half4)(a1.y), bk1, mad((half4)(a1.z), bk2, mad((half4)(a1.w), bk3, c1a))));
            c2a = mad((half4)(a2.x), bk0, mad((half4)(a2.y), bk1, mad((half4)(a2.z), bk2, mad((half4)(a2.w), bk3, c2a))));
            c3a = mad((half4)(a3.x), bk0, mad((half4)(a3.y), bk1, mad((half4)(a3.z), bk2, mad((half4)(a3.w), bk3, c3a))));
            half4 b4 = vload4(0, B + (c + 4u) * 128u + k0);
            half4 b5 = vload4(0, B + (c + 5u) * 128u + k0);
            half4 b6 = vload4(0, B + (c + 6u) * 128u + k0);
            half4 b7 = vload4(0, B + (c + 7u) * 128u + k0);
            bk0 = (half4)(b4.x, b5.x, b6.x, b7.x); bk1 = (half4)(b4.y, b5.y, b6.y, b7.y);
            bk2 = (half4)(b4.z, b5.z, b6.z, b7.z); bk3 = (half4)(b4.w, b5.w, b6.w, b7.w);
            c0b = mad((half4)(a0.x), bk0, mad((half4)(a0.y), bk1, mad((half4)(a0.z), bk2, mad((half4)(a0.w), bk3, c0b))));
            c1b = mad((half4)(a1.x), bk0, mad((half4)(a1.y), bk1, mad((half4)(a1.z), bk2, mad((half4)(a1.w), bk3, c1b))));
            c2b = mad((half4)(a2.x), bk0, mad((half4)(a2.y), bk1, mad((half4)(a2.z), bk2, mad((half4)(a2.w), bk3, c2b))));
            c3b = mad((half4)(a3.x), bk0, mad((half4)(a3.y), bk1, mad((half4)(a3.z), bk2, mad((half4)(a3.w), bk3, c3b))));
        }
        vstore4(c0a, 0, dst + (r + 0u) * 128u + c); vstore4(c0b, 0, dst + (r + 0u) * 128u + c + 4u);
        vstore4(c1a, 0, dst + (r + 1u) * 128u + c); vstore4(c1b, 0, dst + (r + 1u) * 128u + c + 4u);
        vstore4(c2a, 0, dst + (r + 2u) * 128u + c); vstore4(c2b, 0, dst + (r + 2u) * 128u + c + 4u);
        vstore4(c3a, 0, dst + (r + 3u) * 128u + c); vstore4(c3b, 0, dst + (r + 3u) * 128u + c + 4u);
        return;
    }

    // mode == 1 or 2: Block inversion merge!
    // argA = totalHC (nHeads * nChunks), argB = B (16, 32, or 64), argC = nBlk (4, 2, or 1)
    const uint totalHC = argA;
    const uint B = argB;
    const uint nBlk = argC;
    uint hc, b, lr, lc;
    if (B == 16u) {
        if (tx >= 8u || ty >= 8u || z >= totalHC) return;
        hc = z;
        b  = ((ty >= 4u) ? 2u : 0u) + ((tx >= 4u) ? 1u : 0u);
        lr = (ty & 3u) << 2;
        lc = (tx & 3u) << 2;
    } else {
        const uint dim4 = B >> 2;
        if (tx >= dim4 || ty >= dim4 || z >= totalHC * nBlk) return;
        hc = z / nBlk;
        b  = z - hc * nBlk;
        lr = ty << 2;
        lc = tx << 2;
    }
    const uint rowBase = (2u * b + 1u) * B;
    const uint colBase = (2u * b) * B;

    if (mode == 1u) {
        // in0 = rBuf, in1 = aBuf, out0 = tBuf; T = -R_11 @ A_10 in native half4 (2x Maleoon FP16 throughput!)
        __global const half *R11 = in0 + hc * 16384u + rowBase * 128u + rowBase;
        __global const half *A10 = in1 + hc * 16384u + rowBase * 128u + colBase;
        __global half *T = out0 + (hc * nBlk + b) * (B * B);

        half4 c0 = (half4)(0.h), c1 = (half4)(0.h), c2 = (half4)(0.h), c3 = (half4)(0.h);
        const uint mMax = lr + 4u;
        for (uint m0 = 0u; m0 < mMax; m0 += 4u) {
            half4 r0 = vload4(0, R11 + (lr + 0u) * 128u + m0);
            half4 r1 = vload4(0, R11 + (lr + 1u) * 128u + m0);
            half4 r2 = vload4(0, R11 + (lr + 2u) * 128u + m0);
            half4 r3 = vload4(0, R11 + (lr + 3u) * 128u + m0);
            half4 a0 = vload4(0, A10 + (m0 + 0u) * 128u + lc);
            half4 a1 = vload4(0, A10 + (m0 + 1u) * 128u + lc);
            half4 a2 = vload4(0, A10 + (m0 + 2u) * 128u + lc);
            half4 a3 = vload4(0, A10 + (m0 + 3u) * 128u + lc);
            c0 = mad((half4)(r0.x), a0, mad((half4)(r0.y), a1, mad((half4)(r0.z), a2, mad((half4)(r0.w), a3, c0))));
            c1 = mad((half4)(r1.x), a0, mad((half4)(r1.y), a1, mad((half4)(r1.z), a2, mad((half4)(r1.w), a3, c1))));
            c2 = mad((half4)(r2.x), a0, mad((half4)(r2.y), a1, mad((half4)(r2.z), a2, mad((half4)(r2.w), a3, c2))));
            c3 = mad((half4)(r3.x), a0, mad((half4)(r3.y), a1, mad((half4)(r3.z), a2, mad((half4)(r3.w), a3, c3))));
        }
        vstore4(-c0, 0, T + (lr + 0u) * B + lc);
        vstore4(-c1, 0, T + (lr + 1u) * B + lc);
        vstore4(-c2, 0, T + (lr + 2u) * B + lc);
        vstore4(-c3, 0, T + (lr + 3u) * B + lc);
    } else {
        // mode == 2: in0 = tBuf, in1 = rBuf, out0 = rBuf; R_10 = T @ R_00 in native half4!
        __global const half *T   = in0 + (hc * nBlk + b) * (B * B);
        __global const half *R00 = in1 + hc * 16384u + colBase * 128u + colBase;
        __global half *R10       = out0 + hc * 16384u + rowBase * 128u + colBase;

        half4 c0 = (half4)(0.h), c1 = (half4)(0.h), c2 = (half4)(0.h), c3 = (half4)(0.h);
        for (uint m0 = lc; m0 < B; m0 += 4u) {
            half4 t0 = vload4(0, T + (lr + 0u) * B + m0);
            half4 t1 = vload4(0, T + (lr + 1u) * B + m0);
            half4 t2 = vload4(0, T + (lr + 2u) * B + m0);
            half4 t3 = vload4(0, T + (lr + 3u) * B + m0);
            half4 r0 = vload4(0, R00 + (m0 + 0u) * 128u + lc);
            half4 r1 = vload4(0, R00 + (m0 + 1u) * 128u + lc);
            half4 r2 = vload4(0, R00 + (m0 + 2u) * 128u + lc);
            half4 r3 = vload4(0, R00 + (m0 + 3u) * 128u + lc);
            c0 = mad((half4)(t0.x), r0, mad((half4)(t0.y), r1, mad((half4)(t0.z), r2, mad((half4)(t0.w), r3, c0))));
            c1 = mad((half4)(t1.x), r0, mad((half4)(t1.y), r1, mad((half4)(t1.z), r2, mad((half4)(t1.w), r3, c1))));
            c2 = mad((half4)(t2.x), r0, mad((half4)(t2.y), r1, mad((half4)(t2.z), r2, mad((half4)(t2.w), r3, c2))));
            c3 = mad((half4)(t3.x), r0, mad((half4)(t3.y), r1, mad((half4)(t3.z), r2, mad((half4)(t3.w), r3, c3))));
        }
        vstore4(c0, 0, R10 + (lr + 0u) * 128u + lc);
        vstore4(c1, 0, R10 + (lr + 1u) * 128u + lc);
        vstore4(c2, 0, R10 + (lr + 2u) * 128u + lc);
        vstore4(c3, 0, R10 + (lr + 3u) * 128u + lc);
    }
}

// Kernel 3 (CHUNK=128): 128-lane coalesced QKm + A builder + 8x parallel 16x16 REGISTER-RESIDENT diagonal inversion!
// Uses ONLY 2 KiB __local (double-buffered l_aRow -> ONLY 15 barriers, ZERO global rDst reads!)
// Global: (128, nHeads * nChunks), Local: (128, 1).
__attribute__((reqd_work_group_size(128,1,1)))
__kernel void pf70_gdn_cl_solve(
    __global const float *workF,
    __global const float *ssmA,
    __global const float *ssmBias,
    __global const half *kkIn,
    __global const half *qkIn,
    __global half *rOut,
    __global half *qkmOut,
    __global half *aOut,
    __global float *paramsOut,
    uint gLo, uint nPairs, uint nChunks, uint curStart, uint sValid)
{
    const uint tid = get_local_id(0);   // 0..127 (column index)
    const uint hc  = get_global_id(1);
    const uint nHeads = 2u * nPairs;
    if (hc >= nHeads * nChunks) return;

    const uint hIdx   = hc / nChunks;
    const uint ch     = hc - hIdx * nChunks;
    const uint hiHalf = (hIdx >= nPairs) ? 1u : 0u;
    const uint pIdx   = hiHalf ? (hIdx - nPairs) : hIdx;
    const uint hv     = gLo * 2u + pIdx + hiHalf * 16u;

    const uint chunkOff = ch * 128u;
    const uint validC   = (sValid > chunkOff) ? min(128u, sValid - chunkOff) : 0u;

    __local float l_g[128];
    __local float l_beta[128];
    __local float l_aRow[2][128]; // 2 KiB total __local across 128 threads!

    float bVal = 0.f, ldVal = 0.f;
    if (tid < validC) {
        __global const float *baRow = workF + GDN_BA_F + (curStart + chunkOff + tid) * 64u;
        bVal  = gdn_sigmoid(baRow[hv]);
        ldVal = gdn_log_step(baRow[32u + hv], ssmBias[hv], ssmA[hv]);
    }
    l_beta[tid] = bVal;
    l_g[tid]    = ldVal;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid == 0u) {
        float acc = 0.f;
        for (uint r = 0u; r < 128u; ++r) { acc += l_g[r]; l_g[r] = acc; }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float gLast = (validC > 0u) ? l_g[validC - 1u] : 0.f;
    const float gSelf = l_g[tid];
    __global float *pDst = paramsOut + hc * 512u;
    pDst[0u   + tid] = l_beta[tid];
    pDst[128u + tid] = (tid < validC) ? gdn_ftz_exp(gSelf) : 0.f;
    pDst[256u + tid] = (tid < validC) ? gdn_ftz_exp(gLast - gSelf) : 0.f;
    if (tid == 0u) pDst[384u] = (validC > 0u) ? gdn_ftz_exp(gLast) : 1.f;

    const uint pc = pIdx * nChunks + ch;
    __global const half *kk = kkIn + pc * 16384u;
    __global const half *qk = qkIn + pc * 16384u;
    __global half *rDst     = rOut   + hc * 16384u;
    __global half *qkmDst   = qkmOut + hc * 16384u;
    __global half *aDst     = aOut   + hc * 16384u;

    // Step 2: 100%-coalesced UNIFORM loop over i=0..127 (zero thread divergence!) building QKm, A, and upper-tri R zeros!
    for (uint i = 0u; i < 128u; ++i) {
        const uint idx = i * 128u + tid;
        if (i < validC) {
            if (tid < i) {
                float e = gdn_ftz_exp(l_g[i] - gSelf);
                qkmDst[idx] = (half)((float)qk[idx] * e);
                aDst[idx]   = (half)(l_beta[i] * e * (float)kk[idx]);
            } else if (tid == i) {
                qkmDst[idx] = qk[idx];
            } else {
                qkmDst[idx] = (half)0.h;
                rDst[idx]   = (half)0.h;
            }
        } else {
            qkmDst[idx] = (half)0.h;
            aDst[idx]   = (half)0.h;
            rDst[idx]   = (half)0.h;
        }
    }

    // Step 3: Invert ALL 8 diagonal 16x16 blocks simultaneously in 16 scalar float registers!
    // Double-buffered l_aRow[2][128] -> ONLY 15 barriers total, ZERO global rDst reads, ZERO private spills!
    const uint blk = tid >> 4;
    const uint col = tid & 15u;
    const uint rb  = blk << 4;

    float r0 = (col == 0u && rb < validC) ? 1.f : 0.f;
    rDst[(rb + 0u) * 128u + tid] = (half)r0;

#define DIAG16_PREP(II) \
    const uint ii_##II = (II); \
    const uint gi_##II = rb + ii_##II; \
    const uint buf_##II = ii_##II & 1u; \
    l_aRow[buf_##II][tid] = (col < ii_##II && gi_##II < validC) ? (float)aDst[gi_##II * 128u + tid] : 0.f; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    float r##II = (col == ii_##II && gi_##II < validC) ? 1.f : 0.f;

#define DIAG16_STORE(II) \
    rDst[gi_##II * 128u + tid] = (half)r##II;

    { DIAG16_PREP(1)
      if (col < 1u && gi_1 < validC) r1 = fma(-l_aRow[1][rb+0], r0, 0.f);
      DIAG16_STORE(1)
      DIAG16_PREP(2)
      if (col < 2u && gi_2 < validC) r2 = fma(-l_aRow[0][rb+1], r1, fma(-l_aRow[0][rb+0], r0, 0.f));
      DIAG16_STORE(2)
      DIAG16_PREP(3)
      if (col < 3u && gi_3 < validC) r3 = fma(-l_aRow[1][rb+2], r2, fma(-l_aRow[1][rb+1], r1, fma(-l_aRow[1][rb+0], r0, 0.f)));
      DIAG16_STORE(3)
      DIAG16_PREP(4)
      if (col < 4u && gi_4 < validC) r4 = fma(-l_aRow[0][rb+3], r3, fma(-l_aRow[0][rb+2], r2, fma(-l_aRow[0][rb+1], r1, fma(-l_aRow[0][rb+0], r0, 0.f))));
      DIAG16_STORE(4)
      DIAG16_PREP(5)
      if (col < 5u && gi_5 < validC) r5 = fma(-l_aRow[1][rb+4], r4, fma(-l_aRow[1][rb+3], r3, fma(-l_aRow[1][rb+2], r2, fma(-l_aRow[1][rb+1], r1, fma(-l_aRow[1][rb+0], r0, 0.f)))));
      DIAG16_STORE(5)
      DIAG16_PREP(6)
      if (col < 6u && gi_6 < validC) {
          float s = fma(-l_aRow[0][rb+0], r0, fma(-l_aRow[0][rb+1], r1, fma(-l_aRow[0][rb+2], r2, 0.f)));
          r6 = fma(-l_aRow[0][rb+3], r3, fma(-l_aRow[0][rb+4], r4, fma(-l_aRow[0][rb+5], r5, s)));
      }
      DIAG16_STORE(6)
      DIAG16_PREP(7)
      if (col < 7u && gi_7 < validC) {
          float s = fma(-l_aRow[1][rb+0], r0, fma(-l_aRow[1][rb+1], r1, fma(-l_aRow[1][rb+2], r2, fma(-l_aRow[1][rb+3], r3, 0.f))));
          r7 = fma(-l_aRow[1][rb+4], r4, fma(-l_aRow[1][rb+5], r5, fma(-l_aRow[1][rb+6], r6, s)));
      }
      DIAG16_STORE(7)
      DIAG16_PREP(8)
      if (col < 8u && gi_8 < validC) {
          float s = fma(-l_aRow[0][rb+0], r0, fma(-l_aRow[0][rb+1], r1, fma(-l_aRow[0][rb+2], r2, fma(-l_aRow[0][rb+3], r3, 0.f))));
          r8 = fma(-l_aRow[0][rb+4], r4, fma(-l_aRow[0][rb+5], r5, fma(-l_aRow[0][rb+6], r6, fma(-l_aRow[0][rb+7], r7, s))));
      }
      DIAG16_STORE(8)
      DIAG16_PREP(9)
      if (col < 9u && gi_9 < validC) {
          float s = fma(-l_aRow[1][rb+0], r0, fma(-l_aRow[1][rb+1], r1, fma(-l_aRow[1][rb+2], r2, fma(-l_aRow[1][rb+3], r3, 0.f))));
          s = fma(-l_aRow[1][rb+4], r4, fma(-l_aRow[1][rb+5], r5, fma(-l_aRow[1][rb+6], r6, fma(-l_aRow[1][rb+7], r7, s))));
          r9 = fma(-l_aRow[1][rb+8], r8, s);
      }
      DIAG16_STORE(9)
      DIAG16_PREP(10)
      if (col < 10u && gi_10 < validC) {
          float s = fma(-l_aRow[0][rb+0], r0, fma(-l_aRow[0][rb+1], r1, fma(-l_aRow[0][rb+2], r2, fma(-l_aRow[0][rb+3], r3, 0.f))));
          s = fma(-l_aRow[0][rb+4], r4, fma(-l_aRow[0][rb+5], r5, fma(-l_aRow[0][rb+6], r6, fma(-l_aRow[0][rb+7], r7, s))));
          r10 = fma(-l_aRow[0][rb+8], r8, fma(-l_aRow[0][rb+9], r9, s));
      }
      DIAG16_STORE(10)
      DIAG16_PREP(11)
      if (col < 11u && gi_11 < validC) {
          float s = fma(-l_aRow[1][rb+0], r0, fma(-l_aRow[1][rb+1], r1, fma(-l_aRow[1][rb+2], r2, fma(-l_aRow[1][rb+3], r3, 0.f))));
          s = fma(-l_aRow[1][rb+4], r4, fma(-l_aRow[1][rb+5], r5, fma(-l_aRow[1][rb+6], r6, fma(-l_aRow[1][rb+7], r7, s))));
          r11 = fma(-l_aRow[1][rb+8], r8, fma(-l_aRow[1][rb+9], r9, fma(-l_aRow[1][rb+10], r10, s)));
      }
      DIAG16_STORE(11)
      DIAG16_PREP(12)
      if (col < 12u && gi_12 < validC) {
          float s = fma(-l_aRow[0][rb+0], r0, fma(-l_aRow[0][rb+1], r1, fma(-l_aRow[0][rb+2], r2, fma(-l_aRow[0][rb+3], r3, 0.f))));
          s = fma(-l_aRow[0][rb+4], r4, fma(-l_aRow[0][rb+5], r5, fma(-l_aRow[0][rb+6], r6, fma(-l_aRow[0][rb+7], r7, s))));
          r12 = fma(-l_aRow[0][rb+8], r8, fma(-l_aRow[0][rb+9], r9, fma(-l_aRow[0][rb+10], r10, fma(-l_aRow[0][rb+11], r11, s))));
      }
      DIAG16_STORE(12)
      DIAG16_PREP(13)
      if (col < 13u && gi_13 < validC) {
          float s = fma(-l_aRow[1][rb+0], r0, fma(-l_aRow[1][rb+1], r1, fma(-l_aRow[1][rb+2], r2, fma(-l_aRow[1][rb+3], r3, 0.f))));
          s = fma(-l_aRow[1][rb+4], r4, fma(-l_aRow[1][rb+5], r5, fma(-l_aRow[1][rb+6], r6, fma(-l_aRow[1][rb+7], r7, s))));
          s = fma(-l_aRow[1][rb+8], r8, fma(-l_aRow[1][rb+9], r9, fma(-l_aRow[1][rb+10], r10, fma(-l_aRow[1][rb+11], r11, s))));
          r13 = fma(-l_aRow[1][rb+12], r12, s);
      }
      DIAG16_STORE(13)
      DIAG16_PREP(14)
      if (col < 14u && gi_14 < validC) {
          float s = fma(-l_aRow[0][rb+0], r0, fma(-l_aRow[0][rb+1], r1, fma(-l_aRow[0][rb+2], r2, fma(-l_aRow[0][rb+3], r3, 0.f))));
          s = fma(-l_aRow[0][rb+4], r4, fma(-l_aRow[0][rb+5], r5, fma(-l_aRow[0][rb+6], r6, fma(-l_aRow[0][rb+7], r7, s))));
          s = fma(-l_aRow[0][rb+8], r8, fma(-l_aRow[0][rb+9], r9, fma(-l_aRow[0][rb+10], r10, fma(-l_aRow[0][rb+11], r11, s))));
          r14 = fma(-l_aRow[0][rb+12], r12, fma(-l_aRow[0][rb+13], r13, s));
      }
      DIAG16_STORE(14)
      DIAG16_PREP(15)
      if (col < 15u && gi_15 < validC) {
          float s = fma(-l_aRow[1][rb+0], r0, fma(-l_aRow[1][rb+1], r1, fma(-l_aRow[1][rb+2], r2, fma(-l_aRow[1][rb+3], r3, 0.f))));
          s = fma(-l_aRow[1][rb+4], r4, fma(-l_aRow[1][rb+5], r5, fma(-l_aRow[1][rb+6], r6, fma(-l_aRow[1][rb+7], r7, s))));
          s = fma(-l_aRow[1][rb+8], r8, fma(-l_aRow[1][rb+9], r9, fma(-l_aRow[1][rb+10], r10, fma(-l_aRow[1][rb+11], r11, s))));
          r15 = fma(-l_aRow[1][rb+12], r12, fma(-l_aRow[1][rb+13], r13, fma(-l_aRow[1][rb+14], r14, s)));
      }
      DIAG16_STORE(15)
    }
#undef DIAG16_PREP
#undef DIAG16_STORE
}

// Kernel 4 (CHUNK=128): ZERO-__local 4x8 NATIVE half4 lower-tri [128, 128] x [128, 128] -> half W & half U!
// 2x R-load & pRow reuse vs 4x4! Global: (16, 32, 2 * nHeads * nChunks), Local: (8, 8, 1).
__attribute__((reqd_work_group_size(8,8,1)))
__kernel void pf70_gdn_cl_wu(
    __global const half *rIn,
    __global const half *kIn,
    __global const half *vIn,
    __global const float *paramsIn,
    __global half *wOut,
    __global half *uOut,
    uint nPairs, uint nChunks, uint nPad128)
{
    const uint tx = get_global_id(0);   // 0..15 -> 8 cols (0..127)
    const uint ty = get_global_id(1);   // 0..31 -> 4 rows (0..127)
    const uint z  = get_global_id(2);
    const uint nHeads = 2u * nPairs;
    const uint totalHC = nHeads * nChunks;
    if (tx >= 16u || ty >= 32u || z >= 2u * totalHC) return;

    const uint isU  = (z >= totalHC) ? 1u : 0u;
    const uint hc   = isU ? (z - totalHC) : z;
    const uint hIdx = hc / nChunks;
    const uint ch   = hc - hIdx * nChunks;
    const uint pIdx = (hIdx >= nPairs) ? (hIdx - nPairs) : hIdx;

    const uint r = ty << 2;
    const uint c = tx << 3;
    const uint mMax = r + 4u;
    __global const half  *R = rIn + hc * 16384u;
    __global const float *pRow = paramsIn + hc * 512u;
    __global const half  *X = isU ? (vIn + (hIdx * nPad128 + ch * 128u) * 128u)
                                  : (kIn + (pIdx * nPad128 + ch * 128u) * 128u);

    half4 c0a=(half4)(0.h), c1a=(half4)(0.h), c2a=(half4)(0.h), c3a=(half4)(0.h);
    half4 c0b=(half4)(0.h), c1b=(half4)(0.h), c2b=(half4)(0.h), c3b=(half4)(0.h);
    for (uint m0 = 0u; m0 < mMax; m0 += 4u) {
        half4 r0 = vload4(0, R + (r + 0u) * 128u + m0);
        half4 r1 = vload4(0, R + (r + 1u) * 128u + m0);
        half4 r2 = vload4(0, R + (r + 2u) * 128u + m0);
        half4 r3 = vload4(0, R + (r + 3u) * 128u + m0);
        float4 b4 = vload4(0, pRow + m0);
        half4 s4 = convert_half4_rte(isU ? b4 : (b4 * vload4(0, pRow + 128u + m0)));
        {
            half4 x0 = vload4(0, X + (m0 + 0u) * 128u + c) * (half4)(s4.x);
            half4 x1 = vload4(0, X + (m0 + 1u) * 128u + c) * (half4)(s4.y);
            half4 x2 = vload4(0, X + (m0 + 2u) * 128u + c) * (half4)(s4.z);
            half4 x3 = vload4(0, X + (m0 + 3u) * 128u + c) * (half4)(s4.w);
            c0a = mad((half4)(r0.x), x0, mad((half4)(r0.y), x1, mad((half4)(r0.z), x2, mad((half4)(r0.w), x3, c0a))));
            c1a = mad((half4)(r1.x), x0, mad((half4)(r1.y), x1, mad((half4)(r1.z), x2, mad((half4)(r1.w), x3, c1a))));
            c2a = mad((half4)(r2.x), x0, mad((half4)(r2.y), x1, mad((half4)(r2.z), x2, mad((half4)(r2.w), x3, c2a))));
            c3a = mad((half4)(r3.x), x0, mad((half4)(r3.y), x1, mad((half4)(r3.z), x2, mad((half4)(r3.w), x3, c3a))));
        }
        {
            half4 x0 = vload4(0, X + (m0 + 0u) * 128u + c + 4u) * (half4)(s4.x);
            half4 x1 = vload4(0, X + (m0 + 1u) * 128u + c + 4u) * (half4)(s4.y);
            half4 x2 = vload4(0, X + (m0 + 2u) * 128u + c + 4u) * (half4)(s4.z);
            half4 x3 = vload4(0, X + (m0 + 3u) * 128u + c + 4u) * (half4)(s4.w);
            c0b = mad((half4)(r0.x), x0, mad((half4)(r0.y), x1, mad((half4)(r0.z), x2, mad((half4)(r0.w), x3, c0b))));
            c1b = mad((half4)(r1.x), x0, mad((half4)(r1.y), x1, mad((half4)(r1.z), x2, mad((half4)(r1.w), x3, c1b))));
            c2b = mad((half4)(r2.x), x0, mad((half4)(r2.y), x1, mad((half4)(r2.z), x2, mad((half4)(r2.w), x3, c2b))));
            c3b = mad((half4)(r3.x), x0, mad((half4)(r3.y), x1, mad((half4)(r3.z), x2, mad((half4)(r3.w), x3, c3b))));
        }
    }
    __global half *dst = (isU ? uOut : wOut) + (hIdx * nPad128 + ch * 128u) * 128u;
    vstore4(c0a, 0, dst + (r + 0u) * 128u + c); vstore4(c0b, 0, dst + (r + 0u) * 128u + c + 4u);
    vstore4(c1a, 0, dst + (r + 1u) * 128u + c); vstore4(c1b, 0, dst + (r + 1u) * 128u + c + 4u);
    vstore4(c2a, 0, dst + (r + 2u) * 128u + c); vstore4(c2b, 0, dst + (r + 2u) * 128u + c + 4u);
    vstore4(c3a, 0, dst + (r + 3u) * 128u + c); vstore4(c3b, 0, dst + (r + 3u) * 128u + c + 4u);
}

// Kernel 5A (CHUNK=128): ZERO-__local 4x8 NATIVE half4 Fused WS=W@S + QS=Q@S -> half Eff, half QS!
// 2x W & Q load reuse, half workgroups! Global: (16, 32, nHeads), Local: (8, 8, 1).
__attribute__((reqd_work_group_size(8,8,1)))
__kernel void pf70_gdn_cl_recur_a(
    __global const half *qIn,
    __global const half *wIn,
    __global const half *uIn,
    __global const half *stateS,
    __global half *effOut,
    __global half *qsOut,
    uint nPairs, uint ch, uint sValid, uint nPad128)
{
    const uint tx   = get_global_id(0); // 0..15 -> 8 cols c..c+7
    const uint ty   = get_global_id(1); // 0..31 -> 4 rows r..r+3
    const uint hIdx = get_global_id(2);
    if (tx >= 16u || ty >= 32u || hIdx >= 2u * nPairs) return;

    const uint pIdx = (hIdx >= nPairs) ? (hIdx - nPairs) : hIdx;
    const uint chunkOff = ch * 128u;
    const uint validC = (sValid > chunkOff) ? min(128u, sValid - chunkOff) : 0u;
    const uint r = ty << 2;
    const uint c = tx << 3;

    __global const half *W = wIn + (hIdx * nPad128 + chunkOff) * 128u;
    __global const half *U = uIn + (hIdx * nPad128 + chunkOff) * 128u;
    __global const half *Q = qIn + (pIdx * nPad128 + chunkOff) * 128u;
    __global const half *S = stateS + hIdx * 16384u;

    half4 ws0a=(half4)(0.h), ws1a=(half4)(0.h), ws2a=(half4)(0.h), ws3a=(half4)(0.h);
    half4 ws0b=(half4)(0.h), ws1b=(half4)(0.h), ws2b=(half4)(0.h), ws3b=(half4)(0.h);
    half4 qs0a=(half4)(0.h), qs1a=(half4)(0.h), qs2a=(half4)(0.h), qs3a=(half4)(0.h);
    half4 qs0b=(half4)(0.h), qs1b=(half4)(0.h), qs2b=(half4)(0.h), qs3b=(half4)(0.h);
    for (uint k0 = 0u; k0 < 128u; k0 += 4u) {
        half4 w0 = vload4(0, W + (r + 0u) * 128u + k0), w1 = vload4(0, W + (r + 1u) * 128u + k0);
        half4 w2 = vload4(0, W + (r + 2u) * 128u + k0), w3 = vload4(0, W + (r + 3u) * 128u + k0);
        half4 q0 = vload4(0, Q + (r + 0u) * 128u + k0), q1 = vload4(0, Q + (r + 1u) * 128u + k0);
        half4 q2 = vload4(0, Q + (r + 2u) * 128u + k0), q3 = vload4(0, Q + (r + 3u) * 128u + k0);
        {
            half4 s0 = vload4(0, S + (k0 + 0u) * 128u + c), s1 = vload4(0, S + (k0 + 1u) * 128u + c);
            half4 s2 = vload4(0, S + (k0 + 2u) * 128u + c), s3 = vload4(0, S + (k0 + 3u) * 128u + c);
            ws0a = mad((half4)(w0.x), s0, mad((half4)(w0.y), s1, mad((half4)(w0.z), s2, mad((half4)(w0.w), s3, ws0a))));
            ws1a = mad((half4)(w1.x), s0, mad((half4)(w1.y), s1, mad((half4)(w1.z), s2, mad((half4)(w1.w), s3, ws1a))));
            ws2a = mad((half4)(w2.x), s0, mad((half4)(w2.y), s1, mad((half4)(w2.z), s2, mad((half4)(w2.w), s3, ws2a))));
            ws3a = mad((half4)(w3.x), s0, mad((half4)(w3.y), s1, mad((half4)(w3.z), s2, mad((half4)(w3.w), s3, ws3a))));
            qs0a = mad((half4)(q0.x), s0, mad((half4)(q0.y), s1, mad((half4)(q0.z), s2, mad((half4)(q0.w), s3, qs0a))));
            qs1a = mad((half4)(q1.x), s0, mad((half4)(q1.y), s1, mad((half4)(q1.z), s2, mad((half4)(q1.w), s3, qs1a))));
            qs2a = mad((half4)(q2.x), s0, mad((half4)(q2.y), s1, mad((half4)(q2.z), s2, mad((half4)(q2.w), s3, qs2a))));
            qs3a = mad((half4)(q3.x), s0, mad((half4)(q3.y), s1, mad((half4)(q3.z), s2, mad((half4)(q3.w), s3, qs3a))));
        }
        {
            half4 s0 = vload4(0, S + (k0 + 0u) * 128u + c + 4u), s1 = vload4(0, S + (k0 + 1u) * 128u + c + 4u);
            half4 s2 = vload4(0, S + (k0 + 2u) * 128u + c + 4u), s3 = vload4(0, S + (k0 + 3u) * 128u + c + 4u);
            ws0b = mad((half4)(w0.x), s0, mad((half4)(w0.y), s1, mad((half4)(w0.z), s2, mad((half4)(w0.w), s3, ws0b))));
            ws1b = mad((half4)(w1.x), s0, mad((half4)(w1.y), s1, mad((half4)(w1.z), s2, mad((half4)(w1.w), s3, ws1b))));
            ws2b = mad((half4)(w2.x), s0, mad((half4)(w2.y), s1, mad((half4)(w2.z), s2, mad((half4)(w2.w), s3, ws2b))));
            ws3b = mad((half4)(w3.x), s0, mad((half4)(w3.y), s1, mad((half4)(w3.z), s2, mad((half4)(w3.w), s3, ws3b))));
            qs0b = mad((half4)(q0.x), s0, mad((half4)(q0.y), s1, mad((half4)(q0.z), s2, mad((half4)(q0.w), s3, qs0b))));
            qs1b = mad((half4)(q1.x), s0, mad((half4)(q1.y), s1, mad((half4)(q1.z), s2, mad((half4)(q1.w), s3, qs1b))));
            qs2b = mad((half4)(q2.x), s0, mad((half4)(q2.y), s1, mad((half4)(q2.z), s2, mad((half4)(q2.w), s3, qs2b))));
            qs3b = mad((half4)(q3.x), s0, mad((half4)(q3.y), s1, mad((half4)(q3.z), s2, mad((half4)(q3.w), s3, qs3b))));
        }
    }
    __global half *eDst = effOut + hIdx * 16384u;
    __global half *qDst = qsOut  + hIdx * 16384u;
    vstore4((r + 0u < validC) ? (vload4(0, U + (r + 0u) * 128u + c)      - ws0a) : (half4)(0.h), 0, eDst + (r + 0u) * 128u + c);
    vstore4((r + 0u < validC) ? (vload4(0, U + (r + 0u) * 128u + c + 4u) - ws0b) : (half4)(0.h), 0, eDst + (r + 0u) * 128u + c + 4u);
    vstore4((r + 1u < validC) ? (vload4(0, U + (r + 1u) * 128u + c)      - ws1a) : (half4)(0.h), 0, eDst + (r + 1u) * 128u + c);
    vstore4((r + 1u < validC) ? (vload4(0, U + (r + 1u) * 128u + c + 4u) - ws1b) : (half4)(0.h), 0, eDst + (r + 1u) * 128u + c + 4u);
    vstore4((r + 2u < validC) ? (vload4(0, U + (r + 2u) * 128u + c)      - ws2a) : (half4)(0.h), 0, eDst + (r + 2u) * 128u + c);
    vstore4((r + 2u < validC) ? (vload4(0, U + (r + 2u) * 128u + c + 4u) - ws2b) : (half4)(0.h), 0, eDst + (r + 2u) * 128u + c + 4u);
    vstore4((r + 3u < validC) ? (vload4(0, U + (r + 3u) * 128u + c)      - ws3a) : (half4)(0.h), 0, eDst + (r + 3u) * 128u + c);
    vstore4((r + 3u < validC) ? (vload4(0, U + (r + 3u) * 128u + c + 4u) - ws3b) : (half4)(0.h), 0, eDst + (r + 3u) * 128u + c + 4u);
    vstore4(qs0a, 0, qDst + (r + 0u) * 128u + c); vstore4(qs0b, 0, qDst + (r + 0u) * 128u + c + 4u);
    vstore4(qs1a, 0, qDst + (r + 1u) * 128u + c); vstore4(qs1b, 0, qDst + (r + 1u) * 128u + c + 4u);
    vstore4(qs2a, 0, qDst + (r + 2u) * 128u + c); vstore4(qs2b, 0, qDst + (r + 2u) * 128u + c + 4u);
    vstore4(qs3a, 0, qDst + (r + 3u) * 128u + c); vstore4(qs3b, 0, qDst + (r + 3u) * 128u + c + 4u);
}

// Kernel 5BC (CHUNK=128): MERGED ZERO-__local 4x8 NATIVE half4 5B (Intra -> RawO) + 5C (StateS)!
// 2x QKm / K / pRow load reuse vs 4x4! Global: (16, 32, 2 * nHeads), Local: (8, 8, 1).
__attribute__((reqd_work_group_size(8,8,1)))
__kernel void pf70_gdn_cl_recur_bc(
    __global const half *kIn,
    __global const half *qkmIn,
    __global const half *effIn,
    __global const half *qsIn,
    __global const float *paramsIn,
    __global half *stateS,
    __global float *workF,
    uint gLo, uint nPairs, uint nChunks, uint ch, uint curStart, uint sValid, uint nPad128)
{
    const uint tx = get_global_id(0); // 0..15 -> 8 cols
    const uint ty = get_global_id(1); // 0..31 -> 4 rows / k-rows
    const uint z  = get_global_id(2);
    const uint nHeads = 2u * nPairs;
    if (tx >= 16u || ty >= 32u || z >= 2u * nHeads) return;

    const uint isState = (z >= nHeads) ? 1u : 0u;
    const uint hIdx    = isState ? (z - nHeads) : z;
    const uint hiHalf  = (hIdx >= nPairs) ? 1u : 0u;
    const uint pIdx    = hiHalf ? (hIdx - nPairs) : hIdx;
    const uint hc      = hIdx * nChunks + ch;
    const uint chunkOff = ch * 128u;
    const uint validC  = (sValid > chunkOff) ? min(128u, sValid - chunkOff) : 0u;
    const uint r = ty << 2;
    const uint c = tx << 3;

    __global const half  *Eff  = effIn + hIdx * 16384u;
    __global const float *pRow = paramsIn + hc * 512u;

    if (!isState) {
        if (r >= validC) return;
        const uint hv = gLo * 2u + pIdx + hiHalf * 16u;
        __global const half *QKm = qkmIn + hc * 16384u;
        __global const half *QS  = qsIn + hIdx * 16384u;

        half4 d4 = convert_half4_rte(vload4(0, pRow + 128u + r));
        half4 in0a = (half4)(d4.x) * vload4(0, QS + (r + 0u) * 128u + c);
        half4 in0b = (half4)(d4.x) * vload4(0, QS + (r + 0u) * 128u + c + 4u);
        half4 in1a = (half4)(d4.y) * vload4(0, QS + (r + 1u) * 128u + c);
        half4 in1b = (half4)(d4.y) * vload4(0, QS + (r + 1u) * 128u + c + 4u);
        half4 in2a = (half4)(d4.z) * vload4(0, QS + (r + 2u) * 128u + c);
        half4 in2b = (half4)(d4.z) * vload4(0, QS + (r + 2u) * 128u + c + 4u);
        half4 in3a = (half4)(d4.w) * vload4(0, QS + (r + 3u) * 128u + c);
        half4 in3b = (half4)(d4.w) * vload4(0, QS + (r + 3u) * 128u + c + 4u);

        const uint jMax = r + 4u;
        for (uint j0 = 0u; j0 < jMax; j0 += 4u) {
            half4 m0 = vload4(0, QKm + (r + 0u) * 128u + j0);
            half4 m1 = vload4(0, QKm + (r + 1u) * 128u + j0);
            half4 m2 = vload4(0, QKm + (r + 2u) * 128u + j0);
            half4 m3 = vload4(0, QKm + (r + 3u) * 128u + j0);
            {
                half4 e0 = vload4(0, Eff + (j0 + 0u) * 128u + c), e1 = vload4(0, Eff + (j0 + 1u) * 128u + c);
                half4 e2 = vload4(0, Eff + (j0 + 2u) * 128u + c), e3 = vload4(0, Eff + (j0 + 3u) * 128u + c);
                in0a = mad((half4)(m0.x), e0, mad((half4)(m0.y), e1, mad((half4)(m0.z), e2, mad((half4)(m0.w), e3, in0a))));
                in1a = mad((half4)(m1.x), e0, mad((half4)(m1.y), e1, mad((half4)(m1.z), e2, mad((half4)(m1.w), e3, in1a))));
                in2a = mad((half4)(m2.x), e0, mad((half4)(m2.y), e1, mad((half4)(m2.z), e2, mad((half4)(m2.w), e3, in2a))));
                in3a = mad((half4)(m3.x), e0, mad((half4)(m3.y), e1, mad((half4)(m3.z), e2, mad((half4)(m3.w), e3, in3a))));
            }
            {
                half4 e0 = vload4(0, Eff + (j0 + 0u) * 128u + c + 4u), e1 = vload4(0, Eff + (j0 + 1u) * 128u + c + 4u);
                half4 e2 = vload4(0, Eff + (j0 + 2u) * 128u + c + 4u), e3 = vload4(0, Eff + (j0 + 3u) * 128u + c + 4u);
                in0b = mad((half4)(m0.x), e0, mad((half4)(m0.y), e1, mad((half4)(m0.z), e2, mad((half4)(m0.w), e3, in0b))));
                in1b = mad((half4)(m1.x), e0, mad((half4)(m1.y), e1, mad((half4)(m1.z), e2, mad((half4)(m1.w), e3, in1b))));
                in2b = mad((half4)(m2.x), e0, mad((half4)(m2.y), e1, mad((half4)(m2.z), e2, mad((half4)(m2.w), e3, in2b))));
                in3b = mad((half4)(m3.x), e0, mad((half4)(m3.y), e1, mad((half4)(m3.z), e2, mad((half4)(m3.w), e3, in3b))));
            }
        }
        const uint rawPairOff = GDN_RAWO_F + (hv >> 1) * (4096u * 256u) + ((hv & 1u) << 7) + c;
        if (r + 0u < validC) { vstore4(convert_float4(in0a), 0, workF + rawPairOff + (curStart + chunkOff + r + 0u) * 256u); vstore4(convert_float4(in0b), 0, workF + rawPairOff + (curStart + chunkOff + r + 0u) * 256u + 4u); }
        if (r + 1u < validC) { vstore4(convert_float4(in1a), 0, workF + rawPairOff + (curStart + chunkOff + r + 1u) * 256u); vstore4(convert_float4(in1b), 0, workF + rawPairOff + (curStart + chunkOff + r + 1u) * 256u + 4u); }
        if (r + 2u < validC) { vstore4(convert_float4(in2a), 0, workF + rawPairOff + (curStart + chunkOff + r + 2u) * 256u); vstore4(convert_float4(in2b), 0, workF + rawPairOff + (curStart + chunkOff + r + 2u) * 256u + 4u); }
        if (r + 3u < validC) { vstore4(convert_float4(in3a), 0, workF + rawPairOff + (curStart + chunkOff + r + 3u) * 256u); vstore4(convert_float4(in3b), 0, workF + rawPairOff + (curStart + chunkOff + r + 3u) * 256u + 4u); }
    } else {
        // 4x8 NATIVE half4 State S update (unrolled by 4 t's, 2x K & pRow reuse!)
        __global const half *K = kIn + (pIdx * nPad128 + chunkOff) * 128u;
        __global half *S = stateS + hIdx * 16384u;
        half4 ds0a=(half4)(0.h), ds1a=(half4)(0.h), ds2a=(half4)(0.h), ds3a=(half4)(0.h);
        half4 ds0b=(half4)(0.h), ds1b=(half4)(0.h), ds2b=(half4)(0.h), ds3b=(half4)(0.h);
        uint t = 0u;
        for (; t + 4u <= validC; t += 4u) {
            half4 tw4 = convert_half4_rte(vload4(0, pRow + 256u + t));
            {
                half4 kv = vload4(0, K + (t + 0u) * 128u + r) * (half4)(tw4.x);
                half4 ea = vload4(0, Eff + (t + 0u) * 128u + c), eb = vload4(0, Eff + (t + 0u) * 128u + c + 4u);
                ds0a = mad((half4)(kv.x), ea, ds0a); ds1a = mad((half4)(kv.y), ea, ds1a); ds2a = mad((half4)(kv.z), ea, ds2a); ds3a = mad((half4)(kv.w), ea, ds3a);
                ds0b = mad((half4)(kv.x), eb, ds0b); ds1b = mad((half4)(kv.y), eb, ds1b); ds2b = mad((half4)(kv.z), eb, ds2b); ds3b = mad((half4)(kv.w), eb, ds3b);
            }
            {
                half4 kv = vload4(0, K + (t + 1u) * 128u + r) * (half4)(tw4.y);
                half4 ea = vload4(0, Eff + (t + 1u) * 128u + c), eb = vload4(0, Eff + (t + 1u) * 128u + c + 4u);
                ds0a = mad((half4)(kv.x), ea, ds0a); ds1a = mad((half4)(kv.y), ea, ds1a); ds2a = mad((half4)(kv.z), ea, ds2a); ds3a = mad((half4)(kv.w), ea, ds3a);
                ds0b = mad((half4)(kv.x), eb, ds0b); ds1b = mad((half4)(kv.y), eb, ds1b); ds2b = mad((half4)(kv.z), eb, ds2b); ds3b = mad((half4)(kv.w), eb, ds3b);
            }
            {
                half4 kv = vload4(0, K + (t + 2u) * 128u + r) * (half4)(tw4.z);
                half4 ea = vload4(0, Eff + (t + 2u) * 128u + c), eb = vload4(0, Eff + (t + 2u) * 128u + c + 4u);
                ds0a = mad((half4)(kv.x), ea, ds0a); ds1a = mad((half4)(kv.y), ea, ds1a); ds2a = mad((half4)(kv.z), ea, ds2a); ds3a = mad((half4)(kv.w), ea, ds3a);
                ds0b = mad((half4)(kv.x), eb, ds0b); ds1b = mad((half4)(kv.y), eb, ds1b); ds2b = mad((half4)(kv.z), eb, ds2b); ds3b = mad((half4)(kv.w), eb, ds3b);
            }
            {
                half4 kv = vload4(0, K + (t + 3u) * 128u + r) * (half4)(tw4.w);
                half4 ea = vload4(0, Eff + (t + 3u) * 128u + c), eb = vload4(0, Eff + (t + 3u) * 128u + c + 4u);
                ds0a = mad((half4)(kv.x), ea, ds0a); ds1a = mad((half4)(kv.y), ea, ds1a); ds2a = mad((half4)(kv.z), ea, ds2a); ds3a = mad((half4)(kv.w), ea, ds3a);
                ds0b = mad((half4)(kv.x), eb, ds0b); ds1b = mad((half4)(kv.y), eb, ds1b); ds2b = mad((half4)(kv.z), eb, ds2b); ds3b = mad((half4)(kv.w), eb, ds3b);
            }
        }
        for (; t < validC; ++t) {
            half4 kv = vload4(0, K + t * 128u + r) * (half4)((half)pRow[256u + t]);
            half4 ea = vload4(0, Eff + t * 128u + c), eb = vload4(0, Eff + t * 128u + c + 4u);
            ds0a = mad((half4)(kv.x), ea, ds0a); ds1a = mad((half4)(kv.y), ea, ds1a); ds2a = mad((half4)(kv.z), ea, ds2a); ds3a = mad((half4)(kv.w), ea, ds3a);
            ds0b = mad((half4)(kv.x), eb, ds0b); ds1b = mad((half4)(kv.y), eb, ds1b); ds2b = mad((half4)(kv.z), eb, ds2b); ds3b = mad((half4)(kv.w), eb, ds3b);
        }
        const float4 dLast4 = (float4)(pRow[384u]);
        vstore4(convert_half4_rte(fma(dLast4, convert_float4(vload4(0, S + (r + 0u) * 128u + c)),      convert_float4(ds0a))), 0, S + (r + 0u) * 128u + c);
        vstore4(convert_half4_rte(fma(dLast4, convert_float4(vload4(0, S + (r + 0u) * 128u + c + 4u)), convert_float4(ds0b))), 0, S + (r + 0u) * 128u + c + 4u);
        vstore4(convert_half4_rte(fma(dLast4, convert_float4(vload4(0, S + (r + 1u) * 128u + c)),      convert_float4(ds1a))), 0, S + (r + 1u) * 128u + c);
        vstore4(convert_half4_rte(fma(dLast4, convert_float4(vload4(0, S + (r + 1u) * 128u + c + 4u)), convert_float4(ds1b))), 0, S + (r + 1u) * 128u + c + 4u);
        vstore4(convert_half4_rte(fma(dLast4, convert_float4(vload4(0, S + (r + 2u) * 128u + c)),      convert_float4(ds2a))), 0, S + (r + 2u) * 128u + c);
        vstore4(convert_half4_rte(fma(dLast4, convert_float4(vload4(0, S + (r + 2u) * 128u + c + 4u)), convert_float4(ds2b))), 0, S + (r + 2u) * 128u + c + 4u);
        vstore4(convert_half4_rte(fma(dLast4, convert_float4(vload4(0, S + (r + 3u) * 128u + c)),      convert_float4(ds3a))), 0, S + (r + 3u) * 128u + c);
        vstore4(convert_half4_rte(fma(dLast4, convert_float4(vload4(0, S + (r + 3u) * 128u + c + 4u)), convert_float4(ds3b))), 0, S + (r + 3u) * 128u + c + 4u);
    }
}

// Kernel 6a: In-place OutRMSNorm * sigmoid(Z) on RawO (workArena+128MiB) + per-(head,row) peak!
// Global: (32, sValid, nHeads), Local: (32, 1, 1).
__attribute__((reqd_work_group_size(32,1,1)))
__kernel void pf70_gdn_cl_gate(
    __global float *workF,
    __global const half *workH,
    __global const float *normW,
    __global float *headPeak,
    uint gLo, uint nPairs, uint curStart, uint sValid)
{
    const uint tid  = get_local_id(0);
    const uint r    = get_global_id(1);
    const uint hIdx = get_global_id(2);
    if (r >= sValid || hIdx >= 2u * nPairs) return;

    const uint hiHalf = (hIdx >= nPairs) ? 1u : 0u;
    const uint pIdx = hiHalf ? (hIdx - nPairs) : hIdx;
    const uint hv   = gLo * 2u + pIdx + hiHalf * 16u;
    const uint c0   = tid << 2;
    const uint localRow = curStart + r;

    __global float *rawPtr = workF + GDN_RAWO_F + ((hv >> 1) * 4096u + localRow) * 256u + ((hv & 1u) << 7) + c0;
    float4 v = vload4(0, rawPtr);

    __local float lred[32];
    lred[tid] = dot(v, v);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint st = 16u; st > 0u; st >>= 1) {
        if (tid < st) lred[tid] += lred[tid + st];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv = native_rsqrt(lred[0] * (1.f / 128.f) + 1.e-6f);

    const uint zPlane = 32u + (hv >> 1);
    const uint zCol   = ((hv & 1u) << 7) + c0;
    float4 zv = vload_half4(0, workH + GDN_AP_H + (zPlane * 4096u + localRow) * 256u + zCol);
    float4 gw = vload4(0, normW + c0) * (float4)(
        gdn_sigmoid(zv.x), gdn_sigmoid(zv.y), gdn_sigmoid(zv.z), gdn_sigmoid(zv.w));
    float4 out = v * (float4)(inv) * gw;
    vstore4(out, 0, rawPtr);

    float4 av = fabs(out);
    lred[tid] = fmax(fmax(av.x, av.y), fmax(av.z, av.w));
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint st = 16u; st > 0u; st >>= 1) {
        if (tid < st) lred[tid] = fmax(lred[tid], lred[tid + st]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0u) headPeak[hIdx * sValid + r] = lred[0];
}

// Kernel 6b: Reduce headPeak across nHeads -> GpuRowPeak (workArena + 344 MiB + 6080 KiB)!
// Global: (sValid), Local: nullptr.
__kernel void pf70_gdn_cl_peak(
    __global const float *headPeak,
    __global float *workF,
    uint nHeads, uint curStart, uint sValid)
{
    const uint r = get_global_id(0);
    if (r >= sValid) return;
    float pk = 1.e-6f;
    for (uint h = 0u; h < nHeads; ++h) pk = fmax(pk, headPeak[h * sValid + r]);
    workF[GDN_GPU_PEAK + curStart + r] = pk;
}
)CLC";
