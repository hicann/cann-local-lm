#pragma once
// High-throughput 12T SMT-aware ARMv8.2-A NEON + FP16 CPU GDN Body engine for prefill_v70.
// Computes Conv1d(K=4)+SiLU + Q/K L2Norm + Beta/Decay + 64x64 Lower-Triangular WY Recurrence
// + Bank-0 FRACTAL_ZN State S + OutRMSNorm*sig(Z) + A8_4K NZ Pack + SC_4K scales.
// Strictly isolated from decode_v70 and v68; NEVER writes temporary staging into DMA-BUF
// workArena+128MiB (PF70_XN_F16), preventing CPU dirty-line writeback hazards on Maleoon GPU!
#include "pf70_cpu_csr_pack.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#if PF70_HAS_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define PF70_HAS_FP16_NEON 1
#else
#define PF70_HAS_FP16_NEON 0
#endif

namespace pf70::gdn_cpu {
using Half = _Float16;
static_assert(sizeof(Half) == 2);

#include "pf70_cpu_gdn_math.inl"
#include "pf70_cpu_gdn_gemm_neon.inl"
#include "pf70_cpu_gdn_wy_neon.inl"
#include "pf70_cpu_gdn_conv_halfv.inl"
#include "pf70_cpu_gdn_paired16.inl"
#include "pf70_cpu_gdn_driver.inl"

// The NPU still publishes four 1024-row strips. Keep the CPU recurrence
// continuous and advance both its peak and its head-major half staging view
// for each acquire. Do not count doorbell waits as CPU body time.
template <class WaitStrip>
inline bool mergeHalfWire4096(csr::Cpu12& cpu, u32 layer, u32 origin, const uint8_t* bank, uint8_t* state,
                              uint8_t* work, HostWorkspace& ws, float* peaks, WaitStrip& waitStrip, double& bodyMs)
{
    using Clock = std::chrono::steady_clock;
    static_assert(HostWorkspace::kMaxSubStrip >= 4096);
    auto begin = Clock::now();
    acquireCpuGdnInputsParallel(cpu, work, state, layer, origin, 4096, 4, 4);
    runSubStripHeadsCpu(cpu, layer, origin, 0, 4096, 256, bank, state, work, ws, 8, 16, peaks, /*w3Trunk=*/true,
                        /*aw4Attn=*/true);
    bodyMs += std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    for (u32 i = 0; i < 4; ++i) {
        if (!waitStrip(i))
            return false;
        const u32 off = i * 1024;
        begin = Clock::now();
        mergeAndPackA8TriIp(cpu, 4, 0, off, 1024, ws, work, peaks + off,
                            /*doCacheSync=*/true, /*stageStart=*/off, /*wireHalf=*/true);
        bodyMs += std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    }
    return true;
}

} // namespace pf70::gdn_cpu
