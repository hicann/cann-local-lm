// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "api/c/c_api.h"
#include "api/c/vision_api_internal.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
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
    std::vector<VisionTensor> outputs;
    size_t input_bytes = 0;
    std::mutex lock;
};

namespace {
constexpr size_t VISION_INPUT_COUNT = 6;
constexpr size_t MAX_FEATURE_ROWS = 72;
constexpr size_t FEATURE_ROW_BYTES = 1024 * sizeof(uint16_t);

void Require(bool condition, const char* message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool MatchesShape(const std::vector<int32_t>& actual, const int32_t* logical, size_t rank)
{
    if (!logical || rank == 0 || rank > actual.size()) {
        return false;
    }
    // The native SDK represents shorter ND descriptors with trailing singleton axes.
    return std::equal(logical, logical + rank, actual.begin()) &&
           std::all_of(actual.begin() + rank, actual.end(), [](int32_t dim) { return dim == 1; });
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

void AllocateVisionTensors(CANN_LMEngine_Vision& vision)
{
    const auto inputs = vision.graph->GetInputTensorDescs();
    const auto outputs = vision.graph->GetOutputTensorDescs();
    constexpr int32_t featureShape[] = {static_cast<int32_t>(MAX_FEATURE_ROWS), 1024};
    Require(inputs.size() == VISION_INPUT_COUNT && outputs.size() == 1 && outputs[0].format == hiai::Format::ND &&
                outputs[0].dataType == hiai::DataType::FLOAT16 && MatchesShape(outputs[0].dims, featureShape, 2),
            "vision graph output port contract");
    std::map<std::string, VisionInputPort> sorted;
    for (const auto& desc : inputs) {
        Require(!desc.tensorName.empty() && !desc.dims.empty() && desc.format == hiai::Format::ND,
                "vision graph input dimensions, name or layout");
        auto tensor = hiai::CreateNDTensorBuffer(desc);
        Require(tensor && tensor->GetData() && tensor->GetSize() > 0, "allocate visual input tensor");
        LogPort(desc, tensor->GetSize());
        Require(tensor->GetSize() <= std::numeric_limits<size_t>::max() - vision.input_bytes, "vision input size");
        Require(sorted.emplace(desc.tensorName, VisionInputPort{desc, tensor}).second, "duplicate OMC input name");
        vision.input_bytes += tensor->GetSize();
        vision.inputs.push_back(std::move(tensor));
    }
    for (auto& entry : sorted) {
        vision.ordered.push_back(std::move(entry.second));
    }
    auto output = hiai::CreateNDTensorBuffer(outputs[0]);
    Require(output && output->GetData() && output->GetSize() == MAX_FEATURE_ROWS * FEATURE_ROW_BYTES,
            "vision feature buffer");
    LogPort(outputs[0], output->GetSize());
    vision.outputs.push_back(std::move(output));
}

bool MatchesDType(CANN_LMEngine_TensorDType given, hiai::DataType expected)
{
    switch (given) {
        case CANN_LM_ENGINE_TENSOR_FP16:
            return expected == hiai::DataType::FLOAT16;
        case CANN_LM_ENGINE_TENSOR_INT32:
            return expected == hiai::DataType::INT32;
        case CANN_LM_ENGINE_TENSOR_UINT32:
            return expected == hiai::DataType::UINT32;
        case CANN_LM_ENGINE_TENSOR_BOOL:
            return expected == hiai::DataType::BOOL;
        default:
            return false;
    }
}

bool MatchesPort(const CANN_LMEngine_Tensor& input, const VisionInputPort& port)
{
    return MatchesDType(input.dtype, port.desc.dataType) && input.data.data &&
           input.data.size == port.tensor->GetSize() && MatchesShape(port.desc.dims, input.dimensions, input.rank);
}

const CANN_LMEngine_Tensor* PreparedPort(const CANN_LMEngine_ImageInput& image, std::string_view name)
{
    if (image.pixel_values.name && name == image.pixel_values.name) {
        return &image.pixel_values;
    }
    for (size_t i = 0; i < image.graph_inputs_count; ++i) {
        const auto& input = image.graph_inputs[i];
        if (input.name && name == input.name) {
            return &input;
        }
    }
    return nullptr;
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
        Require(vision->manager->InitWeights(artifact->weight_dir) == hiai::SUCCESS, "load vision weights");
        AllocateVisionTensors(*vision);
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
        crop->feature_rows == 0 || crop->feature_rows > MAX_FEATURE_ROWS ||
        capacity < crop->feature_rows * FEATURE_ROW_BYTES) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::mutex> guard(vision->lock);
        CopyVisionInputs(*vision, crop->tensors.data);
        RunVision(*vision, features, capacity, crop->feature_rows * FEATURE_ROW_BYTES);
        return CANN_LM_ENGINE_SUCCESS;
    } catch (const std::exception& error) {
        CANN_LLM_LOGE("vision execution: %s", error.what());
        return CANN_LM_ENGINE_FAILURE;
    } catch (...) {
        return CANN_LM_ENGINE_FAILURE;
    }
}

CANN_LMEngine_Status EncodePreparedImage(CANN_LMEngine_Vision* vision, const CANN_LMEngine_ImageInput& image,
                                         void* output, size_t capacity)
{
    if (!vision || !output || !image.graph_inputs || image.graph_inputs_count != vision->ordered.size() - 1 ||
        image.pixel_values.dtype != CANN_LM_ENGINE_TENSOR_FP16 || image.feature_rows == 0 ||
        image.feature_rows > MAX_FEATURE_ROWS || capacity < image.feature_rows * FEATURE_ROW_BYTES) {
        return CANN_LM_ENGINE_INVALID_ARGUMENT;
    }
    try {
        std::lock_guard<std::mutex> guard(vision->lock);
        for (const auto& port : vision->ordered) {
            const auto* input = PreparedPort(image, port.desc.tensorName);
            const auto& tensor = port.tensor;
            if (!input || !MatchesPort(*input, port)) {
                CANN_LLM_LOGE("prepared vision input did not match loaded port %s", port.desc.tensorName.c_str());
                return CANN_LM_ENGINE_INVALID_ARGUMENT;
            }
            Require(memcpy_s(tensor->GetData(), tensor->GetSize(), input->data.data, input->data.size) == EOK,
                    "copy prepared vision tensor");
        }
        RunVision(*vision, output, capacity, image.feature_rows * FEATURE_ROW_BYTES);
        return CANN_LM_ENGINE_SUCCESS;
    } catch (const std::exception& error) {
        CANN_LLM_LOGE("vision execution: %s", error.what());
        return CANN_LM_ENGINE_FAILURE;
    } catch (...) {
        return CANN_LM_ENGINE_FAILURE;
    }
}

extern "C" void CANN_LMEngine_VisionDestroy(CANN_LMEngine_Vision* vision) { delete vision; }
