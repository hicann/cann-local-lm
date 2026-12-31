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
#ifndef FRAMEWORK_INC_MODEL_MANAGER_MODEL_MANAGER_NDK_IMPL_H
#define FRAMEWORK_INC_MODEL_MANAGER_MODEL_MANAGER_NDK_IMPL_H

#include "model_manager/model_manager.h"
#include "neural_network_runtime/neural_network_core.h"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace hiai {

class ModelManagerNDKImpl : public IModelManager {
public:
    ModelManagerNDKImpl() = default;
    ~ModelManagerNDKImpl() override;

private:
    Status Init(const ModelInitOptions& options, const std::shared_ptr<IBuiltModel>& builtModel,
                const std::shared_ptr<IModelManagerListener>& listener) override;

    Status InitWeights(const std::string& weightDir) override;

    Status DeinitWeights() override;

    Status ReleaseMemory(MemoryMode mode) override;

    Status RecoverMemory(MemoryMode mode) override;

    Status GetWeightBuffer(const std::string& weightName, std::shared_ptr<IBuffer>& weightBuffer) override;

    Status FlushWeight(const std::string& weightName, size_t offset, size_t size) override;

    Status UpdateWeight(const std::string& weightName, size_t offset, size_t size, const void* weightBuffer) override;

    uint32_t GetModelID() override;

    Status Run(const std::vector<std::shared_ptr<INDTensorBuffer>>& inputs,
               std::vector<std::shared_ptr<INDTensorBuffer>>& outputs) override;

    bool SupportsAsyncRun() const override;

    Status RunAsync(const std::vector<std::shared_ptr<INDTensorBuffer>>& inputs,
                    std::vector<std::shared_ptr<INDTensorBuffer>>& outputs, int32_t timeoutMs = 30000) override;

    Status WaitAsync() override;

    void DeInit() override;

private:
    Status PrepareModelManager(const ModelInitOptions& options, const std::shared_ptr<IBuiltModel>& builtModel);

    void ArmAsyncExecution(const ModelInitOptions& options);

    void HandleAsyncLaunchFailure(Status launchSt);

    Status WaitAsyncImpl();

    void UnLoad();

private:
    std::mutex modelManagerMutex_;
    std::shared_ptr<OH_NNExecutor> executor_{nullptr};
    std::shared_ptr<OH_NNCompilation> nnCompilation_{nullptr};

    CustomModelData customModelData_;

    struct AsyncRunState {
        std::mutex mu;
        std::condition_variable cv;
        bool inFlight{false};
        bool completed{false};
        bool serviceDied{false};
        Status result{SUCCESS};
        int32_t waitTimeoutMs{30000};
    };

    static void OnRunDoneTrampoline(void* userData, OH_NN_ReturnCode errCode, void* outputTensor[],
                                    int32_t outputCount);
    static void OnServiceDiedTrampoline(void* userData);
    void RegisterAsyncState();
    void UnregisterAsyncState();

    bool isAsyncMode_{false};
    bool asyncCompiled_{false};
    bool asyncReady_{false};
    bool asyncStateRegistered_{false};
    bool profArmed_{false};
    AsyncRunState asyncState_;
    std::vector<NN_Tensor*> asyncInRaw_;
    std::vector<NN_Tensor*> asyncOutRaw_;

    static constexpr size_t kTensorCacheCapacity = 8;
    struct TensorCacheEntry {
        std::vector<std::weak_ptr<INDTensorBuffer>> keys;
        std::vector<NN_Tensor*> raw;
        uint64_t lastUsed{0};
    };
    struct TensorBindingCache {
        std::array<TensorCacheEntry, kTensorCacheCapacity> entries{};
        uint64_t tick{0};
        size_t lastHit{0};
        void Clear()
        {
            for (auto& e : entries) {
                e.keys.clear();
                e.raw.clear();
                e.lastUsed = 0;
            }
            tick = 0;
            lastHit = 0;
        }
    };
    TensorBindingCache inCache_;
    TensorBindingCache outCache_;
};
} // namespace hiai
#endif // FRAMEWORK_INC_MODEL_MANAGER_MODEL_MANAGER_NDK_IMPL_H
