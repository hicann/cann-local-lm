#pragma once
#include "pf70_private_abi.h"
#include <cmath>
#include <cstring>
#include <memory>
#include <unistd.h>
#include <vector>
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define PF70_CL_HAS_NEON 1
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FP16_FORMAT_IEEE)
#define PF70_CL_HAS_FP16_NEON 1
#else
#define PF70_CL_HAS_FP16_NEON 0
#endif
#else
#define PF70_CL_HAS_NEON 0
#define PF70_CL_HAS_FP16_NEON 0
#endif

// ABI tags used by Khronos cl.h. Keep the host oracle buildable without an ICD.
struct _cl_context;
struct _cl_command_queue;
struct _cl_mem;
struct _cl_event;
struct _cl_kernel;

namespace pf70::maleoon {
#include "pf70_maleoon_cl_kernels.inl"
#include "pf70_maleoon_cl_ctx.inl"
#include "pf70_maleoon_gdn_kernels.inl"
#include "pf70_maleoon_qsa_kernels.inl"
#include "pf70_maleoon_gdn_qsa.inl"
#include "pf70_maleoon_kv4_cl.inl"

} // namespace pf70::maleoon
