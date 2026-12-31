// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/**
 * Copyright 2024-2024 Huawei Technologies Co., Ltd
 */

#include "model_manager_ndk_impl.h"

#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string_view>

#include "infra/assertion.h"
#include "infra/env_utils.h"
#include "infra/securestl.h"

#include "infra/log.h"
#ifdef AI_SUPPORT_DECODER_OFFLOAD
#include "framework/cl_itf/decode_offload_manager.h"
#endif

#include "built_model/built_model_ndk_impl.h"

#include "tensor/nd_tensor_buffer_ndk_impl.h"

#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_options.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_nncore.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_tensor.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_executor.h"
#include "types.h"
#include "model_manager/executor_container.h"

namespace hiai {
ModelManagerNDKImpl::~ModelManagerNDKImpl()
{
    if (executor_ != nullptr) {
        UnLoad();
    }
}

namespace {
// HCL profiling is process-global (model_names=ALL), so Qwen4 only needs to arm before the
// first model (prefill); verify/draft compilations are still covered by the same session.
std::atomic<bool> gProfilingArmed{false};
std::mutex gAsyncRegistryMu;
std::vector<void*> gActiveAsyncStates;

bool AsyncRunEnvEnabled() noexcept
{
    const char* v = cann_local_lm::engine::GetEnvWithFallback("CANN_LM_ASYNC_RUN", "CANN_LLM_ASYNC_RUN");
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    const std::string_view sv(v);
    return sv != "0" && sv != "false" && sv != "FALSE" && sv != "off" && sv != "OFF";
}

bool ShouldEnableAsyncRun(const ModelInitOptions& options)
{
    return options.enableAsyncRun && AsyncRunEnvEnabled() && !ResidentTensorSyncEnabled() &&
           HIAI_NDK_NNExecutor_IsAsyncSupported();
}

bool IsTruthyEnv(const char* primary, const char* legacy) noexcept
{
    const char* val = cann_local_lm::engine::GetEnvWithFallback(primary, legacy);
    return val != nullptr && (std::string_view(val) == "1" || std::string_view(val) == "true");
}

Status ConfigureAsyncCompileOption(OH_NNCompilation* compilation, const ModelInitOptions& options, bool isAsyncMode,
                                   bool& asyncCompiled)
{
    asyncCompiled = false;
    if (isAsyncMode) {
        const Status status = HIAI_NDK_HiAIOptions_SetAsyncModeEnable(compilation, true);
        if (status != SUCCESS) {
            CANN_LLM_LOGE("%s is false, return FAIL.", "status == SUCCESS");
            return hiai::FAILURE;
        }
        asyncCompiled = true;
    } else if (ShouldEnableAsyncRun(options)) {
        if (HIAI_NDK_HiAIOptions_TrySetAsyncModeEnable(compilation, true) == SUCCESS) {
            asyncCompiled = true;
        }
    }
    return SUCCESS;
}

Status ConfigureMemoryAndPolicyOptions(OH_NNCompilation* compilation, const ModelInitOptions& options)
{
    // 权重共享绑定：id>0 绑定本 compilation 复用源模型已加载权重，绑定失败快速失败
    // （老 ROM 缺符号 shim 返 FAILURE，不让绑定请求被静默吞掉）；id=0 不调 HMS 接口，
    // 默认加载路径不受老 ROM 缺符号影响。
    if (options.shareWeightsModelId != 0) {
        const Status status = HIAI_NDK_HiAIOptions_SetShareWeightsModelId(compilation, options.shareWeightsModelId);
        if (status != SUCCESS) {
            CANN_LLM_LOGE("%s is false, return FAIL.", "status == SUCCESS");
            return hiai::FAILURE;
        }
    }

    if (options.deviceMemoryReusePlan != DeviceMemoryReusePlan::UNSET) {
        const Status status = HIAI_NDK_HiAIOptions_SetDeviceMemoryReusePlan(
            compilation, static_cast<HiAI_DeviceMemoryReusePlan>(options.deviceMemoryReusePlan));
        if (status != SUCCESS) {
            CANN_LLM_LOGE("SetDeviceMemoryReusePlan failed, return FAIL.");
            return hiai::FAILURE;
        }
    }

    if (!IsTruthyEnv("CANN_LM_ALLOW_CPU_FALLBACK", "CANN_LLM_ALLOW_CPU_FALLBACK")) {
        const bool strictNpuOnly = IsTruthyEnv("CANN_LM_STRICT_NPU_ONLY", "CANN_LLM_STRICT_NPU_ONLY");
        const Status status = HIAI_NDK_HiAIOptions_ConfigureNpuOnlyPolicy(compilation, strictNpuOnly);
        if (status != SUCCESS) {
            CANN_LLM_LOGE("ConfigureNpuOnlyPolicy failed under strict mode, return FAIL.");
            return hiai::FAILURE;
        }
    }
    return SUCCESS;
}

// Keep the default aligned with the Qwen4 profiling configuration so both profiling paths collect the same PMU set.
constexpr const char* kDefaultPmuItems = "1280,514,515,803,804,1,1793,1812";
constexpr size_t kMaxPmuItemCount = 8;

bool ReadBoolEnv(const char* primary, const char* legacy, bool defaultValue)
{
    const char* value = cann_local_lm::engine::GetEnvWithFallback(primary, legacy);
    if (value == nullptr) {
        return defaultValue;
    }
    const std::string_view parsed(value);
    if (parsed == "0") {
        return false;
    }
    if (parsed == "1") {
        return true;
    }
    CANN_LLM_LOGW("Invalid %s=%s, using default %d.", primary, value, static_cast<int>(defaultValue));
    return defaultValue;
}

bool IsValidPmuItems(const char* pmuItems)
{
    if (pmuItems == nullptr || pmuItems[0] == '\0') {
        return false;
    }
    const std::string_view items(pmuItems);
    size_t itemCount = 0;
    size_t begin = 0;
    while (begin < items.size()) {
        const size_t comma = items.find(',', begin);
        const size_t end = (comma == std::string_view::npos) ? items.size() : comma;
        if (end == begin) {
            return false;
        }
        for (size_t i = begin; i < end; ++i) {
            if (items[i] < '0' || items[i] > '9') {
                return false;
            }
        }
        if (++itemCount > kMaxPmuItemCount) {
            return false;
        }
        if (comma == std::string_view::npos) {
            break;
        }
        begin = comma + 1;
        if (begin == items.size()) {
            return false;
        }
    }
    return itemCount > 0;
}

bool SetProfilingOmAttr(OH_NNCompilation* compilation, const char* key, const char* value)
{
    const Status attrStatus = HIAI_NDK_HiAIOptions_SetOmAttr(compilation, key, value);
    if (attrStatus != SUCCESS) {
        CANN_LLM_LOGW("SetOmAttr(%s=%s) failed (st=%d), profiling PMU may be unavailable.", key, value,
                      static_cast<int>(attrStatus));
        return false;
    }
    return true;
}

void ApplyProfilingPmuConfig(OH_NNCompilation* compilation)
{
    const bool openPmu = ReadBoolEnv("CANN_LM_PROF_OPEN_PMU", "CANN_LLM_PROF_OPEN_PMU", true);
    const bool pmuLog = ReadBoolEnv("CANN_LM_PROF_PMU_LOG", "CANN_LLM_PROF_PMU_LOG", false);
    const bool blockLog = ReadBoolEnv("CANN_LM_PROF_BLOCK_LOG", "CANN_LLM_PROF_BLOCK_LOG", false);
    const bool userMode = ReadBoolEnv("CANN_LM_PROF_MODE", "CANN_LLM_PROF_MODE", false);

    if (!openPmu && !pmuLog && !blockLog && !userMode) {
        CANN_LLM_LOGI("Profiling PMU disabled by environment.");
        return;
    }

    if (openPmu) {
        const char* pmuItems = cann_local_lm::engine::GetEnvWithFallback("CANN_LM_PROF_PMU_ITEMS",
                                                                         "CANN_LLM_PROF_PMU_ITEMS");
        if (pmuItems == nullptr) {
            pmuItems = kDefaultPmuItems;
        } else if (!IsValidPmuItems(pmuItems)) {
            CANN_LLM_LOGW("Invalid CANN_LM_PROF_PMU_ITEMS=%s (expected up to 8 decimal ids), using default %s.",
                          pmuItems, kDefaultPmuItems);
            pmuItems = kDefaultPmuItems;
        }
        if (!SetProfilingOmAttr(compilation, "open_pmu", "1")) {
            return;
        }
        if (!SetProfilingOmAttr(compilation, "pmu_items", pmuItems)) {
            return;
        }
    }

    if (pmuLog && !SetProfilingOmAttr(compilation, "pmu_log", "1")) {
        return;
    }
    if (blockLog && !SetProfilingOmAttr(compilation, "block_log", "1")) {
        return;
    }
    if (userMode && !SetProfilingOmAttr(compilation, "profiling_mode", "1")) {
        return;
    }

    CANN_LLM_LOGI("Profiling PMU attrs applied: open_pmu=%d, pmu_log=%d, block_log=%d, profiling_mode=%d.",
                  openPmu ? 1 : 0, pmuLog ? 1 : 0, blockLog ? 1 : 0, userMode ? 1 : 0);
}

void ConfigureProfilingOption(OH_NNCompilation* compilation, bool& armedProfiling)
{
    if (!armedProfiling) {
        return;
    }
    const char* profDir = cann_local_lm::engine::GetEnvWithFallback("CANN_LM_PROF_DIR", "CANN_LLM_PROF_DIR");
    if (profDir == nullptr || profDir[0] == '\0') {
        armedProfiling = false;
        gProfilingArmed.store(false);
        return;
    }
    const Status status = HIAI_NDK_HiAIOptions_SetOmOptions(compilation, HIAI_OM_TYPE_PROFILING, profDir);
    if (status != SUCCESS) {
        CANN_LLM_LOGW("SetOmOptions(PROFILING, dir=%s) failed (st=%d), continuing without profiling.", profDir,
                      static_cast<int>(status));
        armedProfiling = false;
        gProfilingArmed.store(false);
    } else {
        CANN_LLM_LOGI("SetOmOptions(PROFILING, dir=%s) enabled.", profDir);
        ApplyProfilingPmuConfig(compilation);
    }
}

Status SetInitOption(OH_NNCompilation* compilation, const ModelInitOptions& options, bool isAsyncMode,
                     bool& armedProfiling, bool& asyncCompiled)
{
    uint32_t bandMode = static_cast<uint32_t>(options.bandMode);
    uint32_t perfMode = static_cast<uint32_t>(options.perfMode);
    uint32_t modelCacheStrategy = static_cast<uint32_t>(options.modelCacheStrategy);
    if (perfMode == HIAI_PERFMODE_HIGH_COMPUTE_UNIT || perfMode == HIAI_PERFMODE_MIDDLE_BAND_NORMAL_COMPUTE_UNIT) {
        bandMode = perfMode / 100;
        perfMode = perfMode % 100;
    }

    if (HIAI_NDK_HiAIOptions_SetBandMode(compilation, static_cast<HiAI_BandMode>(bandMode)) != SUCCESS) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "status == SUCCESS");
        return hiai::FAILURE;
    }
    if (HIAI_NDK_NNCompilation_SetPerformanceMode(compilation, static_cast<OH_NN_PerformanceMode>(perfMode)) !=
        SUCCESS) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "status == SUCCESS");
        return hiai::FAILURE;
    }
    if (ConfigureAsyncCompileOption(compilation, options, isAsyncMode, asyncCompiled) != SUCCESS) {
        return hiai::FAILURE;
    }

    // 处理DDK和ROM不兼容：SetModelCacheStrategy为后加特性，历史版本hiai_foundtion和HDI可能不支持
    // 为了不影响加载流程，因此忽略其返回值
    static_cast<void>(HIAI_NDK_HiAIOptions_SetModelCacheStrategy(
        compilation, static_cast<HiAI_ModelCacheStrategy>(modelCacheStrategy)));

    if (ConfigureMemoryAndPolicyOptions(compilation, options) != SUCCESS) {
        return hiai::FAILURE;
    }
    ConfigureProfilingOption(compilation, armedProfiling);
    return SUCCESS;
}

void ResetProfilingIfArmed(bool armed) noexcept
{
    if (armed) {
        gProfilingArmed.store(false);
    }
}

struct CompiledExecutorResult {
    std::shared_ptr<OH_NNExecutor> executor;
    bool armedProfiling{false};
    bool asyncCompiled{false};
};

Status CompileAndConstructExecutor(const ModelInitOptions& options, BuiltModelNDKImpl& builtModelNDKImpl,
                                   OH_NNCompilation* nnCompilation, bool isAsyncMode, CompiledExecutorResult& result)
{
    bool armedHere = false;
    bool compiledAsync = false;
    if (!builtModelNDKImpl.IsCompiled()) {
        const char* profDir = cann_local_lm::engine::GetEnvWithFallback("CANN_LM_PROF_DIR", "CANN_LLM_PROF_DIR");
        if (profDir != nullptr && profDir[0] != '\0' && !gProfilingArmed.exchange(true)) {
            armedHere = true;
        }
        const hiai::Status callStatus = SetInitOption(nnCompilation, options, isAsyncMode, armedHere, compiledAsync);
        if (callStatus != hiai::SUCCESS) {
            ResetProfilingIfArmed(armedHere);
            return callStatus;
        }
    }
    const hiai::Status compileStatus = builtModelNDKImpl.EnsureCompiled();
    if (compileStatus != hiai::SUCCESS) {
        ResetProfilingIfArmed(armedHere);
        return compileStatus;
    }
    std::shared_ptr<OH_NNExecutor> exec(HIAI_NDK_NNExecutor_Construct(nnCompilation),
                                        [](OH_NNExecutor* p) { HIAI_NDK_NNExecutor_Destroy(&p); });
    if (exec == nullptr) {
        ResetProfilingIfArmed(armedHere);
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    result.executor = std::move(exec);
    result.armedProfiling = armedHere;
    result.asyncCompiled = compiledAsync;
    return SUCCESS;
}

bool IsOptionsChanged(bool isAsyncMode, const ModelInitOptions& options)
{
    const char* profDir = cann_local_lm::engine::GetEnvWithFallback("CANN_LM_PROF_DIR", "CANN_LLM_PROF_DIR");
    if (isAsyncMode || ShouldEnableAsyncRun(options) || options.perfMode != PerfMode::MIDDLE ||
        options.bandMode != PerfMode::UNSET || options.shareWeightsModelId != 0 ||
        options.deviceMemoryReusePlan != DeviceMemoryReusePlan::UNSET || (profDir != nullptr && profDir[0] != '\0')) {
        CANN_LLM_LOGI("isAsync or options has changed, need reload");
        return true;
    }
    CANN_LLM_LOGI("don't need reload");
    return false;
}
} // namespace

void ModelManagerNDKImpl::ArmAsyncExecution(const ModelInitOptions& options)
{
    asyncReady_ = false;
    if (!ShouldEnableAsyncRun(options) || executor_ == nullptr) {
        return;
    }
    if (HIAI_NDK_NNExecutor_SetOnRunDone(executor_.get(), &ModelManagerNDKImpl::OnRunDoneTrampoline) == SUCCESS) {
        static_cast<void>(
            HIAI_NDK_NNExecutor_SetOnServiceDied(executor_.get(), &ModelManagerNDKImpl::OnServiceDiedTrampoline));
        RegisterAsyncState();
        asyncReady_ = true;
        CANN_LLM_LOGI("model_manager: async execution armed (asyncCompiled=%d)", asyncCompiled_ ? 1 : 0);
    }
}

Status ModelManagerNDKImpl::PrepareModelManager(const ModelInitOptions& options,
                                                const std::shared_ptr<IBuiltModel>& builtModel)
{
    auto builtModelNDKImpl = std::dynamic_pointer_cast<BuiltModelNDKImpl>(builtModel);
    if (builtModelNDKImpl == nullptr) {
        CANN_LLM_LOGE("builtModelNDKImplnull, return FAIL.");
        return hiai::FAILURE;
    }

    auto nnCompilation = builtModelNDKImpl->GetNNCompilation();
    if (nnCompilation == nullptr) {
        CANN_LLM_LOGE("nnCompilationnull, return FAIL.");
        return hiai::FAILURE;
    }

    // 如果加载选项有变化，需要重新加载
    uint64_t builtModelId = builtModelNDKImpl->GetBuiltModelId();
    ExecutorContainer* container = ExecutorContainer::GetInstance();
    if (container == nullptr) {
        CANN_LLM_LOGE("containernull, return FAIL.");
        return hiai::FAILURE;
    }
    auto executor = container->GetExecutor(builtModelId);
    if (executor == nullptr || (IsOptionsChanged(isAsyncMode_, options) && !builtModelNDKImpl->IsCompiled())) {
        if (executor != nullptr) { // 卸载以前的executor
            container->RemoveExecutor(executor);
            executor.reset();
        }
        CompiledExecutorResult compiled;
        const Status compileSt = CompileAndConstructExecutor(options, *builtModelNDKImpl, nnCompilation.get(),
                                                             isAsyncMode_, compiled);
        if (compileSt != SUCCESS) {
            return compileSt;
        }
        executor_ = std::move(compiled.executor);
        if (compiled.armedProfiling) {
            profArmed_ = true;
        }
        asyncCompiled_ = compiled.asyncCompiled;
        container->AddExecutor(builtModelId, executor_);
        builtModelNDKImpl->ReleaseModelMapping();
    } else {
        executor_ = executor;
    }
    const char* keep_comp = std::getenv("CANN_LM_KEEP_COMPILATION");
    if (keep_comp != nullptr && std::strcmp(keep_comp, "1") == 0) {
        nnCompilation_ = nnCompilation;
    } else {
        nnCompilation_.reset();
    }
    ArmAsyncExecution(options);
    return SUCCESS;
}

Status ModelManagerNDKImpl::Init(const ModelInitOptions& options, const std::shared_ptr<IBuiltModel>& builtModel,
                                 const std::shared_ptr<IModelManagerListener>& listener)
{
    if ((builtModel) == nullptr) {
        CANN_LLM_LOGE("builtModelnull, return FAIL.");
        return hiai::FAILURE;
    }
    std::lock_guard<std::mutex> lock(modelManagerMutex_);
    if (!(executor_ == nullptr)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "executor_ == nullptr");
        return hiai::FAILURE;
    }

    customModelData_ = builtModel->GetCustomData();

    isAsyncMode_ = (listener != nullptr);

    if (const hiai::Status callStatus = PrepareModelManager(options, builtModel); callStatus != hiai::SUCCESS) {
        return callStatus;
    }

    return SUCCESS;
}

Status ModelManagerNDKImpl::InitWeights(const std::string& weightDir)
{
    if (executor_ == nullptr) {
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    std::string resolved = weightDir;
    if (!resolved.empty()) {
        struct stat st {};
        if (::stat(resolved.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            const std::size_t slash = resolved.find_last_of("/\\");
            if (slash != std::string::npos && slash > 0) {
                resolved = resolved.substr(0, slash);
            }
        } else {
            while (resolved.size() > 1 && (resolved.back() == '/' || resolved.back() == '\\')) {
                resolved.pop_back();
            }
            const std::string directWeight = resolved + "/SubGraph_0.weight";
            const std::string geDefaultDir = resolved + "/ge_default";
            const std::string geDefaultWeight = geDefaultDir + "/SubGraph_0.weight";
            if (::access(directWeight.c_str(), R_OK) != 0 && ::access(geDefaultWeight.c_str(), R_OK) == 0) {
                resolved = geDefaultDir;
            }
        }
    }
    return HIAI_NDK_HiAIExecutor_InitWeights(executor_.get(), resolved.c_str());
}

Status ModelManagerNDKImpl::DeinitWeights()
{
    if ((executor_) == nullptr) {
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    return HIAI_NDK_HiAIExecutor_DeinitWeights(executor_.get());
}

Status ModelManagerNDKImpl::ReleaseMemory(MemoryMode mode)
{
    if ((executor_) == nullptr) {
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    if (!(mode >= MemoryMode::ALL && mode <= MemoryMode::FEATURE_MAP)) {
        CANN_LLM_LOGE("%s is false, return %s.", "mode >= MemoryMode::ALL && mode <= MemoryMode::FEATURE_MAP",
                      "INVALID_PARAM");
        return INVALID_PARAM;
    }
    return HIAI_NDK_HiAIExecutor_ReleaseMemory(executor_.get(), static_cast<HiAI_MemoryMode>(mode));
}

Status ModelManagerNDKImpl::RecoverMemory(MemoryMode mode)
{
    if ((executor_) == nullptr) {
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    if (!(mode >= MemoryMode::ALL && mode <= MemoryMode::FEATURE_MAP)) {
        CANN_LLM_LOGE("%s is false, return %s.", "mode >= MemoryMode::ALL && mode <= MemoryMode::FEATURE_MAP",
                      "INVALID_PARAM");
        return INVALID_PARAM;
    }
    return HIAI_NDK_HiAIExecutor_RecoverMemory(executor_.get(), static_cast<HiAI_MemoryMode>(mode));
}

Status ModelManagerNDKImpl::GetWeightBuffer(const std::string& weightName, std::shared_ptr<IBuffer>& weightBuffer)
{
    if ((executor_) == nullptr) {
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    void* data = nullptr;
    size_t size = 0;
    Status ret = HIAI_NDK_HiAIExecutor_GetWeightBuffer(executor_.get(), weightName.c_str(), &data, &size);
    if (ret != SUCCESS) {
        CANN_LLM_LOGE("GetWeightBuffer failed.");
        return ret;
    }
    if ((data) == nullptr) {
        CANN_LLM_LOGE("datanull, return FAIL.");
        return hiai::FAILURE;
    }
    if (!(size > 0)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "size > 0");
        return hiai::FAILURE;
    }
    weightBuffer = CreateLocalBuffer(data, size, false);

    return SUCCESS;
}

Status ModelManagerNDKImpl::FlushWeight(const std::string& weightName, size_t offset, size_t size)
{
    if ((executor_) == nullptr) {
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    return HIAI_NDK_HiAIExecutor_FlushWeight(executor_.get(), weightName.c_str(), offset, size);
}

Status ModelManagerNDKImpl::UpdateWeight(const std::string& weightName, size_t offset, size_t size,
                                         const void* weightBuffer)
{
    if ((executor_) == nullptr) {
        CANN_LLM_LOGE("executor_null, return FAIL.");
        return hiai::FAILURE;
    }
    return HIAI_NDK_HiAIExecutor_UpdateWeight(executor_.get(), weightName.c_str(), offset, size, weightBuffer);
}

uint32_t ModelManagerNDKImpl::GetModelID()
{
    std::lock_guard<std::mutex> lock(modelManagerMutex_);
    uint32_t modelId = 0;
    static_cast<void>(HIAI_NDK_HiAIExecutor_GetModelID(executor_.get(), &modelId));
    return modelId;
}

namespace {
NN_Tensor* GetRawBufferFromNDTensorBufferNDK(const std::shared_ptr<INDTensorBuffer>& buffer)
{
    std::shared_ptr<NDTensorBufferNDKImpl> bufferNDKImpl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(buffer);
    if (bufferNDKImpl == nullptr) {
        CANN_LLM_LOGE("invalid buffer");
        return nullptr;
    }
    return bufferNDKImpl->GetNNTensor();
}

template <typename CacheT>
std::vector<NN_Tensor*>* SyncTensorCacheLru(const std::vector<std::shared_ptr<INDTensorBuffer>>& src, CacheT& cache)
{
    auto matches = [&src](const auto& entry) {
        return entry.lastUsed != 0 && entry.keys.size() == src.size() &&
               std::equal(entry.keys.begin(), entry.keys.end(), src.begin(),
                          [](const auto& cached, const auto& current) { return current && cached.lock() == current; });
    };

    // Fast path: check most recently hit slot first.
    if (cache.lastHit < cache.entries.size() && matches(cache.entries[cache.lastHit])) {
        cache.entries[cache.lastHit].lastUsed = ++cache.tick;
        return &cache.entries[cache.lastHit].raw;
    }
    // Scan remaining slots in the 8-entry LRU cache (avoids thrashing across prefill/verify/draft graphs).
    size_t victim = 0;
    uint64_t oldestTick = cache.entries[0].lastUsed;
    for (size_t i = 0; i < cache.entries.size(); ++i) {
        if (i != cache.lastHit && matches(cache.entries[i])) {
            cache.entries[i].lastUsed = ++cache.tick;
            cache.lastHit = i;
            return &cache.entries[i].raw;
        }
        if (cache.entries[i].lastUsed < oldestTick) {
            oldestTick = cache.entries[i].lastUsed;
            victim = i;
        }
    }

    // Cache miss: resolve NDK handles and populate the LRU victim slot.
    // A recycled buffer address must not match a destroyed tensor's cached NDK handle (weak_ptr guard).
    auto& slot = cache.entries[victim];
    slot.keys.clear();
    slot.raw.clear();
    slot.lastUsed = 0;
    slot.keys.reserve(src.size());
    slot.raw.reserve(src.size());
    for (const auto& tensor : src) {
        auto* raw = tensor ? GetRawBufferFromNDTensorBufferNDK(tensor) : nullptr;
        if (raw == nullptr) {
            slot.keys.clear();
            slot.raw.clear();
            return nullptr;
        }
        slot.keys.emplace_back(tensor);
        slot.raw.push_back(raw);
    }
    slot.lastUsed = ++cache.tick;
    cache.lastHit = victim;
    return &slot.raw;
}

using TensorBindings = std::vector<std::shared_ptr<INDTensorBuffer>>;

bool IsStateBinding(const INDTensorBuffer& buffer)
{
    const std::string_view name = buffer.GetTensorDesc().tensorName;
    return name.find("kv_cache_") == 0 || name.find("conv_state_layer_") == 0 || name.find("rstate_layer_") == 0;
}

void AddBoundFds(const TensorBindings& bindings, std::map<int, NDTensorBufferNDKImpl*>& uniqueFds)
{
    for (const auto& binding : bindings) {
        // SyncTensorCache has already validated the NDK type and native handle of every binding.
        auto* tensor = static_cast<NDTensorBufferNDKImpl*>(binding.get());
        const int fd = tensor->GetResidentFd();
        if (fd >= 0) {
            auto [it, inserted] = uniqueFds.emplace(fd, tensor);
            if (!inserted && it->second != tensor) {
                it->second = nullptr;
            }
        }
    }
}

std::vector<NDTensorBufferNDKImpl*> SelectResidentStates(const TensorBindings& inputs, const TensorBindings& outputs)
{
    std::vector<NDTensorBufferNDKImpl*> states;
    for (const auto& input : inputs) {
        if (IsStateBinding(*input) && std::find(outputs.begin(), outputs.end(), input) != outputs.end()) {
            states.push_back(static_cast<NDTensorBufferNDKImpl*>(input.get()));
        }
    }
    if (states.empty()) {
        return states;
    }

    // The runtime hooks identify buffers by fd. Keep normal sync for any fd
    // also bound to a distinct tensor, including an ordinary graph output.
    std::map<int, NDTensorBufferNDKImpl*> uniqueFds;
    AddBoundFds(inputs, uniqueFds);
    AddBoundFds(outputs, uniqueFds);
    states.erase(std::remove_if(states.begin(), states.end(),
                                [&uniqueFds](auto* tensor) {
                                    const auto it = uniqueFds.find(tensor->GetResidentFd());
                                    return it == uniqueFds.end() || it->second != tensor;
                                }),
                 states.end());
    return states;
}

Status RunWithResidentStates(OH_NNExecutor* executor, const std::vector<NN_Tensor*>& inputs,
                             const std::vector<NN_Tensor*>& outputs, const std::vector<NDTensorBufferNDKImpl*>& states)
{
    std::vector<int> fds;
    fds.reserve(states.size());
    for (auto* state : states) {
        if (!state->FlushHostWrites()) {
            CANN_LLM_LOGE("could not flush resident tensor DMA cache");
            return FAILURE;
        }
        fds.push_back(state->GetResidentFd());
    }
    const auto status = RunSyncWithResidentTensors(executor, inputs, outputs, fds);
    // An unsuccessful invocation can still have written part of an output.
    for (auto* state : states) {
        state->MarkDeviceWrite();
    }
    return status;
}

} // namespace

void ModelManagerNDKImpl::RegisterAsyncState()
{
    if (asyncStateRegistered_) {
        return;
    }
    std::lock_guard<std::mutex> lk(gAsyncRegistryMu);
    gActiveAsyncStates.push_back(&asyncState_);
    asyncStateRegistered_ = true;
}

void ModelManagerNDKImpl::UnregisterAsyncState()
{
    if (!asyncStateRegistered_) {
        return;
    }
    std::lock_guard<std::mutex> lk(gAsyncRegistryMu);
    gActiveAsyncStates.erase(std::remove(gActiveAsyncStates.begin(), gActiveAsyncStates.end(), &asyncState_),
                             gActiveAsyncStates.end());
    asyncStateRegistered_ = false;
}

void ModelManagerNDKImpl::OnRunDoneTrampoline(void* userData, OH_NN_ReturnCode errCode, void* outputTensor[],
                                              int32_t outputCount)
{
    (void)outputTensor;
    (void)outputCount;
    if (userData == nullptr) {
        return;
    }
    auto* st = static_cast<AsyncRunState*>(userData);
    {
        std::lock_guard<std::mutex> lk(st->mu);
        if (!st->inFlight || st->completed) {
            return;
        }
        st->result = (errCode == OH_NN_SUCCESS) ? SUCCESS : FAILURE;
        st->completed = true;
    }
    st->cv.notify_all();
}

void ModelManagerNDKImpl::OnServiceDiedTrampoline(void* userData)
{
    auto failOne = [](AsyncRunState* st) {
        if (st == nullptr) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(st->mu);
            if (!st->inFlight || st->completed) {
                return;
            }
            st->serviceDied = true;
            st->result = FAILURE;
            st->completed = true;
        }
        st->cv.notify_all();
    };
    if (userData != nullptr) {
        failOne(static_cast<AsyncRunState*>(userData));
        return;
    }
    std::lock_guard<std::mutex> lk(gAsyncRegistryMu);
    for (void* p : gActiveAsyncStates) {
        failOne(static_cast<AsyncRunState*>(p));
    }
}

bool ModelManagerNDKImpl::SupportsAsyncRun() const
{
    return asyncReady_ && executor_ != nullptr && !ResidentTensorSyncEnabled();
}

void ModelManagerNDKImpl::HandleAsyncLaunchFailure(Status launchSt)
{
    bool alreadyDone = false;
    bool died = false;
    {
        std::lock_guard<std::mutex> lk(asyncState_.mu);
        alreadyDone = asyncState_.completed;
        died = asyncState_.serviceDied;
        asyncState_.inFlight = false;
        asyncState_.completed = true;
        if (!alreadyDone) {
            asyncState_.result = launchSt;
        }
    }
    asyncState_.cv.notify_all();
    if (launchSt == UNSUPPORTED && !alreadyDone && !died) {
        std::lock_guard<std::mutex> lock(modelManagerMutex_);
        asyncReady_ = false;
        CANN_LLM_LOGW("model_manager: OH_NNExecutor_RunAsync unsupported at runtime, falling back to RunSync");
    }
}

Status ModelManagerNDKImpl::RunAsync(const std::vector<std::shared_ptr<INDTensorBuffer>>& inputs,
                                     std::vector<std::shared_ptr<INDTensorBuffer>>& outputs, int32_t timeoutMs)
{
    OH_NNExecutor* execRaw = nullptr;
    {
        std::lock_guard<std::mutex> lock(modelManagerMutex_);
        if (!asyncReady_ || executor_ == nullptr || ResidentTensorSyncEnabled()) {
            return UNSUPPORTED;
        }
        auto* nnInputs = SyncTensorCacheLru(inputs, inCache_);
        if (nnInputs == nullptr) {
            return INVALID_PARAM;
        }
        auto* nnOutputs = SyncTensorCacheLru(outputs, outCache_);
        if (nnOutputs == nullptr) {
            return INVALID_PARAM;
        }
        asyncInRaw_ = *nnInputs;
        asyncOutRaw_ = *nnOutputs;
        execRaw = executor_.get();
    }

    {
        std::lock_guard<std::mutex> lk(asyncState_.mu);
        if (asyncState_.inFlight) {
            CANN_LLM_LOGE("model_manager: RunAsync called while previous async run is still in flight");
            return FAILURE;
        }
        asyncState_.inFlight = true;
        asyncState_.completed = false;
        asyncState_.serviceDied = false;
        asyncState_.result = FAILURE;
        asyncState_.waitTimeoutMs = timeoutMs > 0 ? timeoutMs : 30000;
    }

    const HIAI_NDK_RunAsyncArgs args{asyncInRaw_.data(),  asyncInRaw_.size(), asyncOutRaw_.data(),
                                     asyncOutRaw_.size(), timeoutMs,          &asyncState_};
    const Status launchSt = HIAI_NDK_NNExecutor_RunAsyncRaw(execRaw, args);
    if (launchSt != SUCCESS) {
        HandleAsyncLaunchFailure(launchSt);
        return launchSt;
    }
    return SUCCESS;
}

Status ModelManagerNDKImpl::WaitAsyncImpl()
{
    std::unique_lock<std::mutex> lk(asyncState_.mu);
    if (!asyncState_.inFlight) {
        return SUCCESS;
    }
    const auto waitMs = std::chrono::milliseconds(static_cast<int64_t>(asyncState_.waitTimeoutMs) + 5000);
    const bool done = asyncState_.cv.wait_for(lk, waitMs, [this]() { return asyncState_.completed; });
    asyncState_.inFlight = false;
    if (!done) {
        CANN_LLM_LOGE("model_manager: WaitAsync timed out after %d ms", asyncState_.waitTimeoutMs);
        asyncState_.completed = true;
        asyncState_.result = FAILURE;
        return FAILURE;
    }
    return asyncState_.result;
}

Status ModelManagerNDKImpl::WaitAsync() { return WaitAsyncImpl(); }

Status ModelManagerNDKImpl::Run(const std::vector<std::shared_ptr<INDTensorBuffer>>& inputs,
                                std::vector<std::shared_ptr<INDTensorBuffer>>& outputs)
{
    if (asyncCompiled_ && asyncReady_ && !ResidentTensorSyncEnabled()) {
        const Status st = RunAsync(inputs, outputs, 30000);
        if (st == SUCCESS) {
            return WaitAsync();
        }
        if (st != UNSUPPORTED) {
            return st;
        }
    }

    std::lock_guard<std::mutex> lock(modelManagerMutex_);
    auto* nnInputs = SyncTensorCacheLru(inputs, inCache_);
    if (nnInputs == nullptr) {
        return INVALID_PARAM;
    }
    auto* nnOutputs = SyncTensorCacheLru(outputs, outCache_);
    if (nnOutputs == nullptr) {
        return INVALID_PARAM;
    }

    if (ResidentTensorSyncEnabled()) {
        const auto states = SelectResidentStates(inputs, outputs);
        if (!states.empty()) {
            return RunWithResidentStates(executor_.get(), *nnInputs, *nnOutputs, states);
        }
    }

    return HIAI_NDK_NNExecutor_RunSyncRaw(executor_.get(), nnInputs->data(), nnInputs->size(), nnOutputs->data(),
                                          nnOutputs->size());
}

void ModelManagerNDKImpl::UnLoad()
{
    static_cast<void>(WaitAsyncImpl());
    std::lock_guard<std::mutex> lock(modelManagerMutex_);
    UnregisterAsyncState();
    inCache_.Clear();
    outCache_.Clear();
    asyncInRaw_.clear();
    asyncOutRaw_.clear();
    ExecutorContainer* container = ExecutorContainer::GetInstance();
    if (container != nullptr && executor_ != nullptr) {
        container->RemoveExecutor(executor_);
    }
    executor_.reset();
    nnCompilation_.reset();
    customModelData_ = CustomModelData{};
    isAsyncMode_ = false;
    asyncCompiled_ = false;
    asyncReady_ = false;
    if (profArmed_) {
        gProfilingArmed.store(false);
        profArmed_ = false;
    }
}

void ModelManagerNDKImpl::DeInit() { UnLoad(); }

std::shared_ptr<IModelManager> CreateModelManagerFromNDK() { return make_shared_nothrow<ModelManagerNDKImpl>(); }
} // namespace hiai
