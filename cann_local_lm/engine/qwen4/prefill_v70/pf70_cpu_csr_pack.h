#pragma once
#include "pf70_private_abi.h"
#include "../common_v70/qwen4_thread.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define PF70_HAS_NEON 1
#else
#define PF70_HAS_NEON 0
#endif
#if defined(__linux__) || defined(__OHOS__)
#include <sched.h>
#include <unistd.h>
#endif

namespace pf70::csr {
using phase::Assignment;
using phase::Fragment;
using phase::Window;
constexpr u32 invalid = 0xffffffffu;

#include "pf70_cpu_csr_route_plan.inl"
#include "pf70_cpu_csr_pack_window.inl"
#include "pf70_cpu_csr_fold_seal.inl"
} // namespace pf70::csr
