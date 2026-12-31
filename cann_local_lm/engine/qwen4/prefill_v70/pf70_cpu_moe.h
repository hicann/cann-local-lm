#pragma once
// 8-Big-Core ARMv8.2 (vdotq_s32 sdot) CPU MoE Engine for KirinX90 Prefill v70:
// - runSharedFfnCpu:  W8_G256 shared_gu + SwiGLU + shared_down on 8 big Taishan cores
// - runTailRoutedCpu: SymW4_B128 & lossless W3_G128_MTAIL cold-tail routed experts
//                     (ZERO padding to 16, deterministic ascending-expert fold det = 0!)
// - splitCsrHeavyAndTail: filters cold tail experts out of csr::Csr without editing pf70_cpu_csr_pack.h
#include "pf70_cpu_csr_pack.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#define PF70_HAS_SDOT 1
#else
#define PF70_HAS_SDOT 0
#endif

namespace pf70::moe_cpu {

#include "pf70_cpu_moe_shared.inl"
#include "pf70_cpu_moe_tail_kernels.inl"
#include "pf70_cpu_moe_tail_driver.inl"
} // namespace pf70::moe_cpu
