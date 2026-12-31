#pragma once
// High-throughput 8-Big-Core ARMv8.2-A FP16 NEON GQA-8 FlashAttention-2 CPU engine for prefill_v70 QSA.
// Runs [mLo, mHi) query panels concurrently with NPU pf70_qsa_ao subMode=2 [mNpuLo, totalValid)
// after subMode=1 has published KV (and QidxH/kblk when sparse).
// Wave-5 optimizations:
//  - L1D-resident 4-token micro-batch (qPanel 16K + oPanelH 16K + BK=24 K/V 12K = 44K < 64K L1D!)
//  - 4x6 FP16 NEON QK^T microkernel (24 accumulators, 2.40 FMAs/load, 8x K reuse across 32 Q-rows!)
//  - 16x8 FP16 NEON PV microkernel (2 tokens x 8 heads = 16 FMAs per single V-load, branchless padding!)
//  - 4x4 batched FP16 sparse indexer + 8-wide FP16 bisection + 4-way & 2-way shared block scheduling!
//  - Clean per-16-row dc civac + dsb sy DMA-BUF cache maintenance. Bit-exact deterministic (det = 0).
#include "pf70_cpu_csr_pack.h"
#include "../common_v70/v70_kv4_store.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

#if PF70_HAS_NEON && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define PF70_QSA_HAS_FP16_NEON 1
#else
#define PF70_QSA_HAS_FP16_NEON 0
#endif

namespace pf70::qsa_cpu {
using Half = _Float16;
static_assert(sizeof(Half) == 2 && sizeof(float) == 4);

namespace detail {
#include "pf70_cpu_qsa_pool_indexer.inl"
#include "pf70_cpu_qsa_attn_multi.inl"
#include "pf70_cpu_qsa_attn_tail_pack.inl"

} // namespace detail

#include "pf70_cpu_qsa_driver.inl"

} // namespace pf70::qsa_cpu
