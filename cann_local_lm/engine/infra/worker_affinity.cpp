// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "infra/worker_affinity.h"

#include "infra/env_utils.h"

#include <cerrno>
#include <cstdlib>

#if defined(__linux__) || defined(__OHOS__)
#include <sched.h>
#include <unistd.h>
#endif

namespace cann_local_lm::engine {

namespace {
#if defined(__linux__) || defined(__OHOS__)
bool ParseCpuIndex(const char* str, char*& end, long& value)
{
    errno = 0;
    value = std::strtol(str, &end, 10);
    return errno == 0 && end != str && value >= 0 && value < CPU_SETSIZE;
}

void AddCpuRange(long lo, long hi, long max_cpu, cpu_set_t& cpus)
{
    const long limit = (max_cpu < CPU_SETSIZE) ? max_cpu : CPU_SETSIZE;
    for (long c = 0; c < limit; ++c) {
        if (c >= lo && c <= hi) {
            CPU_SET(static_cast<unsigned long>(c), &cpus);
        }
    }
}
#endif
} // namespace

bool ApplyConfiguredWorkerAffinity()
{
#if defined(__linux__) || defined(__OHOS__)
    const char* value = GetEnvWithFallback("CANN_LM_WORKER_CPUS", "CANN_LLM_CPU_AFFINITY");
    if (!value || !*value) {
        return true;
    }
    const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
    const long max_cpu = (ncpu > 0 && ncpu < CPU_SETSIZE) ? ncpu : CPU_SETSIZE;
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    while (*value != '\0') {
        char* end = nullptr;
        long lo = 0;
        if (!ParseCpuIndex(value, end, lo)) {
            return false;
        }
        long hi = lo;
        if (*end == '-') {
            char* end2 = nullptr;
            if (!ParseCpuIndex(end + 1, end2, hi) || hi < lo) {
                return false;
            }
            end = end2;
        }
        if (*end != '\0' && *end != ',') {
            return false;
        }
        AddCpuRange(lo, hi, max_cpu, cpus);
        if (*end == ',' && end[1] == '\0') {
            return false;
        }
        value = *end == '\0' ? end : end + 1;
    }
    return ::sched_setaffinity(0, sizeof(cpus), &cpus) == 0;
#else
    return true;
#endif
}

} // namespace cann_local_lm::engine
