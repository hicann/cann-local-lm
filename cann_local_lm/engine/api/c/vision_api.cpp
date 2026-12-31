// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "api/c/c_api.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "hiai_acl/src/ohos_compat.h"
#include "built_model/built_model_ndk_impl.h"
#include "file_util.h"
#include "hiai_foundation/hiai_options.h"
#include "infra/log.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_nncore.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/ndk_proxy.h"
#include "model_manager/model_manager.h"
#include "securec.h"
#include "tensor/buffer.h"
#include "tensor/nd_tensor_buffer.h"

using VisionTensor = std::shared_ptr<hiai::INDTensorBuffer>;

struct VisionInputPort {
    hiai::NDTensorDesc desc;
    VisionTensor tensor;
};

struct CANN_LMEngine_Vision {
    std::shared_ptr<hiai::BaseBuffer> omc;
    std::shared_ptr<hiai::IBuiltModel> graph;
    decltype(hiai::CreateModelManager()) manager;
    std::vector<VisionTensor> inputs;
    std::vector<VisionInputPort> ordered;
    std::vector<size_t> input_byte_sizes;
    std::vector<VisionTensor> outputs;
    size_t input_bytes = 0;
    size_t max_feature_rows = 0;
    size_t feature_row_bytes = 0;
    std::mutex lock;
};

namespace {
void Require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool ParseFeatureOutputShape(const std::vector<int32_t>& actual, size_t& max_rows, size_t& row_bytes)
{
    if (actual.size() < 2 || std::any_of(actual.begin(), actual.end(), [](int32_t d) { return d <= 0; })) {
        return false;
    }
    // The native SDK may pad shorter ND descriptors with trailing singleton axes (e.g. [R, D, 1, 1] or [1, R, D, 1]).
    std::vector<int32_t> trimmed = actual;
    while (trimmed.size() > 2 && trimmed.back() == 1) {
        trimmed.pop_back();
    }
    int32_t rows = 0;
    int32_t cols = 0;
    if (trimmed.size() == 2) {
        rows = trimmed[0];
        cols = trimmed[1];
    } else if (trimmed.size() == 3 && trimmed[0] == 1) {
        rows = trimmed[1];
        cols = trimmed[2];
    } else {
        return false;
    }
    if (rows <= 0 || cols <= 0) {
        return false;
    }
    const auto r = static_cast<size_t>(rows);
    const auto c = static_cast<size_t>(cols);
    if (c > std::numeric_limits<size_t>::max() / sizeof(uint16_t)) {
        return false;
    }
    const size_t rb = c * sizeof(uint16_t);
    if (r > std::numeric_limits<size_t>::max() / rb) {
        return false;
    }
    max_rows = r;
    row_bytes = rb;
    return true;
}

void LogPort(const hiai::NDTensorDesc& desc, size_t bytes)
{
    std::string shape;
    for (int32_t dim : desc.dims) {
        shape += " " + std::to_string(dim);
    }
    CANN_LLM_LOGI("vision port: %s type=%d layout=%d bytes=%zu shape:%s", desc.tensorName.c_str(),
                  static_cast<int>(desc.dataType), static_cast<int>(desc.format), bytes, shape.c_str());
}

void SetVisionPolicy(OH_NNCompilation* compilation)
{
    // The runtime exposes optional NNRT and HiAI entry points as untyped addresses.
    const auto priority = reinterpret_cast<decltype(OH_NNCompilation_SetPriority)*>(
        hiai::NDKProxy::GetSymbol("OH_NNCompilation_SetPriority"));
    const auto fallback = reinterpret_cast<decltype(HMS_HiAIOptions_SetFallbackMode)*>(
        hiai::NDKProxy::GetSymbol("HMS_HiAIOptions_SetFallbackMode"));
    const auto order = reinterpret_cast<decltype(HMS_HiAIOptions_SetModelDeviceOrder)*>(
        hiai::NDKProxy::GetSymbol("HMS_HiAIOptions_SetModelDeviceOrder"));
    HiAI_ExecuteDevice npu[] = {HIAI_EXECUTE_DEVICE_NPU};
    Require(priority && priority(compilation, OH_NN_PRIORITY_HIGH) == OH_NN_SUCCESS && fallback &&
                fallback(compilation, HIAI_FALLBACK_DISABLED) == OH_NN_SUCCESS && order &&
                order(compilation, npu, 1) == OH_NN_SUCCESS,
            "set NPU-only vision policy");
    Require(hiai::HIAI_NDK_NNCompilation_SetPerformanceMode(compilation, OH_NN_PERFORMANCE_EXTREME) == hiai::SUCCESS &&
                hiai::HIAI_NDK_NNCompilation_SetDevice(compilation) == hiai::SUCCESS,
            "select vision NPU device");
}

std::shared_ptr<hiai::IBuiltModel> LoadVisionGraph(const std::shared_ptr<hiai::BaseBuffer>& omc)
{
    auto buffer = hiai::CreateLocalBuffer(omc->MutableData(), omc->GetSize(), false);
    Require(buffer != nullptr, "create vision OMC buffer");
    auto* raw = hiai::HIAI_NDK_NNCompilation_ConstructWithOfflineModelBuffer(buffer->GetData(), buffer->GetSize());
    Require(raw != nullptr, "construct vision OMC");
    std::shared_ptr<OH_NNCompilation> compilation(
        raw, [](OH_NNCompilation* value) { hiai::HIAI_NDK_NNCompilation_Destroy(&value); });
    SetVisionPolicy(raw);
    Require(hiai::HIAI_NDK_NNCompilation_Build(raw) == hiai::SUCCESS, "build vision OMC");
    std::shared_ptr<hiai::IBuiltModel> graph = std::make_shared<hiai::BuiltModelNDKImpl>(std::move(compilation),
                                                                                         buffer);
    graph->SetName("vision");
    return graph;
}

void AllocateVisionTensors(CANN_LMEngine_Vision& vision, const char* weights)
{
    const auto inputs = vision.graph->GetInputTensorDescs();
    const auto outputs = vision.graph->GetOutputTensorDescs();
    if (std::none_of(inputs.begin(), inputs.end(), [](const auto& d) { return hiai::IsWeightInput(d.tensorName); })) {
        Require(vision.manager->InitWeights(weights) == hiai::SUCCESS, "load vision weights");
    }
    size_t max_rows = 0;
    size_t row_bytes = 0;
    Require(!inputs.empty() && outputs.size() == 1 && outputs[0].format == hiai::Format::ND &&
                outputs[0].dataType == hiai::DataType::FLOAT16 &&
                ParseFeatureOutputShape(outputs[0].dims, max_rows, row_bytes),
            "vision graph output port contract");
    std::map<std::string, VisionInputPort> sorted;
    for (const auto& desc : inputs) {
#ifdef __OHOS__
        if (hiai::IsWeightInput(desc.tensorName)) {
            auto w = hiai::LoadWeightInput(desc, weights);
            Require(w != nullptr, "load vision weight input");
            vision.inputs.push_back(std::move(w));
            continue;
        }
#endif
        Require(!desc.tensorName.empty() && !desc.dims.empty() && desc.format == hiai::Format::ND &&
                    std::all_of(desc.dims.begin(), desc.dims.end(), [](int32_t d) { return d > 0; }),
                "vision graph input dimensions, name or layout");
        auto tensor = hiai::CreateNDTensorBuffer(desc);
        Require(tensor && tensor->GetData() && tensor->GetSize() > 0, "allocate visual input tensor");
        LogPort(desc, tensor->GetSize());
        Require(tensor->GetSize() <= std::numeric_limits<size_t>::max() - vision.input_bytes, "vision input size");
        Require(sorted.emplace(desc.tensorName, VisionInputPort{desc, tensor}).second, "duplicate OMC input name");
        vision.input_bytes += tensor->GetSize();
        vision.inputs.push_back(std::move(tensor));
    }
    vision.ordered.reserve(sorted.size());
    vision.input_byte_sizes.reserve(sorted.size());
    for (auto& entry : sorted) {
        vision.input_byte_sizes.push_back(entry.second.tensor->GetSize());
        vision.ordered.push_back(std::move(entry.second));
    }
    auto output = hiai::CreateNDTensorBuffer(outputs[0]);
    Require(output && output->GetData() && output->GetSize() == max_rows * row_bytes, "vision feature buffer");
    LogPort(outputs[0], output->GetSize());
    vision.max_feature_rows = max_rows;
    vision.feature_row_bytes = row_bytes;
    vision.outputs.push_back(std::move(output));
}

void RunVision(CANN_LMEngine_Vision& vision, void* output, size_t capacity, size_t bytes)
{
    Require(vision.manager->Run(vision.inputs, vision.outputs) == hiai::SUCCESS, "run vision graph");
    Require(memcpy_s(output, capacity, vision.outputs[0]->GetData(), bytes) == EOK, "copy vision embedding");
}

void CopyVisionInputs(const CANN_LMEngine_Vision& vision, const void* source)
{
    const auto* bytes = static_cast<const uint8_t*>(source);
    for (const auto& port : vision.ordered) {
        const auto& tensor = port.tensor;
        const size_t size = tensor->GetSize();
        Require(memcpy_s(tensor->GetData(), size, bytes, size) == EOK, "copy prepared vision tensor");
        bytes += size;
    }
}
} // namespace

extern "C" CANN_LMEngine_Status CANN_LMEngine_VisionCreate(const CANN_LMEngine_VisionArtifact* artifact,
                                                           CANN_LMEngine_Vision** out)
{
    if (!out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = nullptr;
    if (!artifact || !artifact->omc_path || !*artifact->omc_path || !artifact->weight_dir || !*artifact->weight_dir) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    try {
        auto vision = std::make_unique<CANN_LMEngine_Vision>();
        vision->omc = hiai::FileUtil::LoadToBuffer(artifact->omc_path);
        Require(static_cast<bool>(vision->omc), "read vision OMC");
        vision->graph = LoadVisionGraph(vision->omc);
        vision->manager = hiai::CreateModelManager();
        hiai::ModelInitOptions options;
        options.perfMode = hiai::PerfMode::EXTREME_HIGH;
        options.bandMode = hiai::PerfMode::UNSET;
        Require(vision->manager && vision->manager->Init(options, vision->graph, nullptr) == hiai::SUCCESS,
                "initialize vision graph");
        AllocateVisionTensors(*vision, artifact->weight_dir);
        *out = vision.release();
        return CANN_LM_ENGINE_SUCCESS;
    } catch (const std::exception& error) {
        CANN_LLM_LOGE("vision creation: %s", error.what());
        return CANN_LM_ENGINE_FAILURE;
    } catch (...) {
        return CANN_LM_ENGINE_FAILURE;
    }
}

extern "C" CANN_LMEngine_Status CANN_LMEngine_VisionGetInputBytes(const CANN_LMEngine_Vision* vision, size_t* out)
{
    if (!vision || !out) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    *out = vision->input_bytes;
    return CANN_LM_ENGINE_SUCCESS;
}

extern "C" CANN_LMEngine_Status CANN_LMEngine_VisionEncode(CANN_LMEngine_Vision* vision,
                                                           const CANN_LMEngine_VisionCrop* crop, void* features,
                                                           size_t capacity)
{
    if (!vision || !crop || !features || !crop->tensors.data || crop->tensors.size != vision->input_bytes ||
        vision->max_feature_rows == 0 || vision->feature_row_bytes == 0) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    const size_t rows = (crop->feature_rows == 0) ? vision->max_feature_rows : static_cast<size_t>(crop->feature_rows);
    if (rows == 0 || rows > vision->max_feature_rows || rows > capacity / vision->feature_row_bytes) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::mutex> guard(vision->lock);
        CopyVisionInputs(*vision, crop->tensors.data);
        RunVision(*vision, features, capacity, rows * vision->feature_row_bytes);
        return CANN_LM_ENGINE_SUCCESS;
    } catch (const std::exception& error) {
        CANN_LLM_LOGE("vision execution: %s", error.what());
        return CANN_LM_ENGINE_FAILURE;
    } catch (...) {
        return CANN_LM_ENGINE_FAILURE;
    }
}

extern "C" void CANN_LMEngine_VisionDestroy(CANN_LMEngine_Vision* vision) { delete vision; }
