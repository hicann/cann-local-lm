/**
 * Copyright (c) 2024-2024 Huawei Technologies Co., Ltd. All rights reserved.
 */

#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_nncore.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <utility>

#include "infra/assertion.h"
#include "infra/log.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/ndk_proxy.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/resident_dma.h"

namespace {
using DmaSync = int (*)(int);
using DmaRangeSync = int (*)(void*, size_t);
thread_local const std::vector<int>* residentFds = nullptr;
std::atomic<bool> gResidentDmaInterposed{false};

void* OpenVendorDmaLib()
{
    static void* handle = []() -> void* {
        if (void* h = dlopen("libai_infra_dma_memory.so", RTLD_NOW | RTLD_LOCAL); h != nullptr) {
            return h;
        }
        return dlopen("/vendor/lib64/chipsetsdk/libai_infra_dma_memory.so", RTLD_NOW | RTLD_LOCAL);
    }();
    return handle;
}

template <typename Fn>
Fn LoadDmaSymbol(const char* symbol)
{
    auto fn = reinterpret_cast<Fn>(dlsym(RTLD_NEXT, symbol));
    if (fn == nullptr) {
        if (void* handle = OpenVendorDmaLib(); handle != nullptr) {
            fn = reinterpret_cast<Fn>(dlsym(handle, symbol));
        }
    }
    return fn;
}

DmaSync DmaFlush()
{
    static const auto flush = LoadDmaSymbol<DmaSync>("HIAI_DmaMemory_FlushCacheByFd");
    return flush;
}

DmaSync DmaInvalidate()
{
    static const auto invalidate = LoadDmaSymbol<DmaSync>("HIAI_DmaMemory_InvalidCacheByFd");
    return invalidate;
}

DmaRangeSync DmaFlushRange()
{
    static const auto flush = LoadDmaSymbol<DmaRangeSync>("HIAI_DmaMemory_FlushCache");
    return flush;
}

DmaRangeSync DmaInvalidateRange()
{
    static const auto invalidate = []() -> DmaRangeSync {
        if (auto fn = LoadDmaSymbol<DmaRangeSync>("HIAI_DmaMemory_InvalidCache"); fn != nullptr) {
            return fn;
        }
        return LoadDmaSymbol<DmaRangeSync>("HIAI_DmaMemory_InvalidateCache");
    }();
    return invalidate;
}

bool IsResidentFd(int fd)
{
    return residentFds != nullptr && std::find(residentFds->begin(), residentFds->end(), fd) != residentFds->end();
}

class ScopedResidentFds {
public:
    explicit ScopedResidentFds(const std::vector<int>& fds) : previous_(std::exchange(residentFds, &fds)) {}
    ~ScopedResidentFds() { residentFds = previous_; }
    ScopedResidentFds(const ScopedResidentFds&) = delete;
    ScopedResidentFds& operator=(const ScopedResidentFds&) = delete;

private:
    const std::vector<int>* previous_;
};
} // namespace

namespace hiai {
int FlushNonResidentTensorCache(int fd)
{
    if (IsResidentFd(fd)) {
        gResidentDmaInterposed.store(true, std::memory_order_relaxed);
        return 0;
    }
    return FlushTensorCache(fd);
}

int InvalidateNonResidentTensorCache(int fd)
{
    if (IsResidentFd(fd)) {
        gResidentDmaInterposed.store(true, std::memory_order_relaxed);
        return 0;
    }
    return InvalidateTensorCache(fd);
}

bool ResidentTensorSyncEnabled()
{
    static const bool enabled = [] {
        const char* value = std::getenv("CANN_LM_RESIDENT_TENSOR_SYNC");
        return value != nullptr && std::strcmp(value, "1") == 0 && DmaFlush() != nullptr && DmaInvalidate() != nullptr;
    }();
    return enabled;
}

bool ResidentTensorSyncActive()
{
    return ResidentTensorSyncEnabled() && gResidentDmaInterposed.load(std::memory_order_relaxed);
}

Status HIAI_NDK_NNTensor_GetFd(const NN_Tensor* tensor, int* fd)
{
    // POSIX dlsym returns the address of the NNRT C function.
    static const auto getFd = reinterpret_cast<decltype(&OH_NNTensor_GetFd)>(NDKProxy::GetSymbol("OH_NNTensor_GetFd"));
    return getFd != nullptr && getFd(tensor, fd) == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

int FlushTensorCache(int fd)
{
    const auto flush = DmaFlush();
    return flush == nullptr ? -1 : flush(fd);
}

int InvalidateTensorCache(int fd)
{
    const auto invalidate = DmaInvalidate();
    return invalidate == nullptr ? -1 : invalidate(fd);
}

int FlushTensorCacheRange(void* addr, size_t bytes, int fd)
{
    if (addr != nullptr && bytes > 0u) {
        if (const auto flush = DmaFlushRange(); flush != nullptr && flush(addr, bytes) == 0) {
            return 0;
        }
    }
    return fd >= 0 ? FlushTensorCache(fd) : -1;
}

int InvalidateTensorCacheRange(void* addr, size_t bytes, int fd)
{
    if (addr != nullptr && bytes > 0u) {
        if (const auto invalidate = DmaInvalidateRange(); invalidate != nullptr && invalidate(addr, bytes) == 0) {
            return 0;
        }
    }
    return fd >= 0 ? InvalidateTensorCache(fd) : -1;
}

Status ConvertOHStatusToHIAI(OH_NN_ReturnCode ohStatus)
{
    static std::map<OH_NN_ReturnCode, Status> NNtohiaiStatus = {
        {OH_NN_SUCCESS, SUCCESS},
        {OH_NN_FAILED, FAILURE},
        {OH_NN_OPERATION_FORBIDDEN, UNINITIALIZED},
        {OH_NN_INVALID_PARAMETER, INVALID_PARAM},
        {OH_NN_TIMEOUT, TIMEOUT},
        {OH_NN_UNSUPPORTED, UNSUPPORTED},
        {OH_NN_MEMORY_ERROR, MEMORY_EXCEPTION},
        {OH_NN_NULL_PTR, INVALID_POINTER},
        {OH_NN_INVALID_PATH, FILE_NOT_EXIST},
        {OH_NN_MEMORY_ERROR, DATA_OVERFLOW},
        {OH_NN_CONNECTION_EXCEPTION, CONNECT_EXCEPTION},
    };

    auto iter = NNtohiaiStatus.find(ohStatus);
    if (iter == NNtohiaiStatus.end()) {
        return FAILURE;
    }
    return iter->second;
}

static size_t g_deviceID = 0;

Status HIAI_NDK_NNCompilation_SetPerformanceMode(OH_NNCompilation* nnCompilation, OH_NN_PerformanceMode performanceMode)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto setPerformanceModeFunc = reinterpret_cast<decltype(OH_NNCompilation_SetPerformanceMode)*>(
        NDKProxy::GetSymbol("OH_NNCompilation_SetPerformanceMode"));
    if ((setPerformanceModeFunc) == nullptr) {
        CANN_LLM_LOGE("setPerformanceModeFuncnull, return FAIL.");
        return hiai::FAILURE;
    }

    OH_NN_ReturnCode retCode = setPerformanceModeFunc(nnCompilation, performanceMode);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

OH_NNCompilation* HIAI_NDK_NNCompilation_ConstructForCache()
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto constructForCacheFunc = reinterpret_cast<decltype(OH_NNCompilation_ConstructForCache)*>(
        NDKProxy::GetSymbol("OH_NNCompilation_ConstructForCache"));
    return constructForCacheFunc == nullptr ? nullptr : constructForCacheFunc();
}

Status HIAI_NDK_NNCompilation_SetCache(OH_NNCompilation* nnCompilation, const char* cachePath, uint32_t version)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto setCacheFunc = reinterpret_cast<decltype(OH_NNCompilation_SetCache)*>(
        NDKProxy::GetSymbol("OH_NNCompilation_SetCache"));
    if ((setCacheFunc) == nullptr) {
        CANN_LLM_LOGE("setCacheFuncnull, return FAIL.");
        return hiai::FAILURE;
    }

    OH_NN_ReturnCode retCode = setCacheFunc(nnCompilation, cachePath, version);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

OH_NNExecutor* HIAI_NDK_NNExecutor_Construct(OH_NNCompilation* nnCompilation)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto constructFunc = reinterpret_cast<decltype(OH_NNExecutor_Construct)*>(
        NDKProxy::GetSymbol("OH_NNExecutor_Construct"));
    return constructFunc == nullptr ? nullptr : constructFunc(nnCompilation);
}

Status HIAI_NDK_NNExecutor_RunSync(OH_NNExecutor* executor, std::vector<NN_Tensor*> inputs,
                                   std::vector<NN_Tensor*> outputs)
{
    return HIAI_NDK_NNExecutor_RunSyncRaw(executor, inputs.data(), inputs.size(), outputs.data(), outputs.size());
}

Status HIAI_NDK_NNExecutor_RunSyncRaw(OH_NNExecutor* executor, NN_Tensor* const * inputs, size_t inputCount,
                                      NN_Tensor* const * outputs, size_t outputCount)
{
    // Dynamic symbol lookup returns void* per POSIX dlsym ABI.
    static const auto runSyncFunc = reinterpret_cast<decltype(OH_NNExecutor_RunSync)*>(
        NDKProxy::GetSymbol("OH_NNExecutor_RunSync"));
    if (runSyncFunc == nullptr) {
        CANN_LLM_LOGE("runSyncFuncnull, return FAIL.");
        return hiai::FAILURE;
    }

    OH_NN_ReturnCode retCode = runSyncFunc(executor, const_cast<NN_Tensor**>(inputs), inputCount,
                                           const_cast<NN_Tensor**>(outputs), outputCount);
    return ConvertOHStatusToHIAI(retCode);
}

bool HIAI_NDK_NNExecutor_IsAsyncSupported()
{
    return NDKProxy::GetSymbol("OH_NNExecutor_RunAsync") != nullptr &&
           NDKProxy::GetSymbol("OH_NNExecutor_SetOnRunDone") != nullptr;
}

Status HIAI_NDK_NNExecutor_SetOnRunDone(OH_NNExecutor* executor, NN_OnRunDone onRunDone)
{
    if (executor == nullptr) {
        return INVALID_PARAM;
    }
    auto fn = reinterpret_cast<decltype(OH_NNExecutor_SetOnRunDone)*>(
        NDKProxy::GetSymbol("OH_NNExecutor_SetOnRunDone"));
    if (fn == nullptr) {
        return UNSUPPORTED;
    }
    return ConvertOHStatusToHIAI(fn(executor, onRunDone));
}

Status HIAI_NDK_NNExecutor_SetOnServiceDied(OH_NNExecutor* executor, NN_OnServiceDied onServiceDied)
{
    if (executor == nullptr) {
        return INVALID_PARAM;
    }
    auto fn = reinterpret_cast<decltype(OH_NNExecutor_SetOnServiceDied)*>(
        NDKProxy::GetSymbol("OH_NNExecutor_SetOnServiceDied"));
    if (fn == nullptr) {
        return UNSUPPORTED;
    }
    return ConvertOHStatusToHIAI(fn(executor, onServiceDied));
}

Status HIAI_NDK_NNExecutor_RunAsyncRaw(OH_NNExecutor* executor, const HIAI_NDK_RunAsyncArgs& args)
{
    static const auto runAsyncFunc = reinterpret_cast<decltype(OH_NNExecutor_RunAsync)*>(
        NDKProxy::GetSymbol("OH_NNExecutor_RunAsync"));
    if (runAsyncFunc == nullptr) {
        return UNSUPPORTED;
    }
    const OH_NN_ReturnCode retCode = runAsyncFunc(executor, const_cast<NN_Tensor**>(args.inputs), args.inputCount,
                                                  const_cast<NN_Tensor**>(args.outputs), args.outputCount, args.timeout,
                                                  args.userData);
    if (retCode == OH_NN_OPERATION_FORBIDDEN || retCode == OH_NN_UNSUPPORTED) {
        return UNSUPPORTED;
    }
    return ConvertOHStatusToHIAI(retCode);
}

Status RunSyncWithResidentTensors(OH_NNExecutor* executor, const std::vector<NN_Tensor*>& inputs,
                                  const std::vector<NN_Tensor*>& outputs, const std::vector<int>& fds)
{
    const ScopedResidentFds scope(fds);
    return HIAI_NDK_NNExecutor_RunSyncRaw(executor, inputs.data(), inputs.size(), outputs.data(), outputs.size());
}

Status HIAI_NDK_NNCompilation_SetDevice(OH_NNCompilation* nnCompilation)
{
    size_t deviceID = HIAI_NDK_GetDeviceID();
    if (!(deviceID != 0)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "deviceID != 0");
        return hiai::FAILURE;
    }

    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto setDeviceFunc = reinterpret_cast<decltype(OH_NNCompilation_SetDevice)*>(
        NDKProxy::GetSymbol("OH_NNCompilation_SetDevice"));
    if ((setDeviceFunc) == nullptr) {
        CANN_LLM_LOGE("setDeviceFuncnull, return FAIL.");
        return hiai::FAILURE;
    }

    OH_NN_ReturnCode ret = setDeviceFunc(nnCompilation, deviceID);
    return ret == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

void HIAI_NDK_NNCompilation_Destroy(OH_NNCompilation** compilation)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto destroyCompilationFunc = reinterpret_cast<decltype(OH_NNCompilation_Destroy)*>(
        NDKProxy::GetSymbol("OH_NNCompilation_Destroy"));
    if (destroyCompilationFunc != nullptr) {
        destroyCompilationFunc(compilation);
        compilation = nullptr;
    }
}

size_t HIAI_NDK_GetDeviceID()
{
    if (g_deviceID != 0) {
        return g_deviceID;
    }

    size_t deviceID = 0;
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto getAllDeviceIdFunc = reinterpret_cast<decltype(OH_NNDevice_GetAllDevicesID)*>(
        NDKProxy::GetSymbol("OH_NNDevice_GetAllDevicesID"));
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto getNameFunc = reinterpret_cast<decltype(OH_NNDevice_GetName)*>(NDKProxy::GetSymbol("OH_NNDevice_GetName"));
    if (getAllDeviceIdFunc == nullptr || getNameFunc == nullptr) {
        CANN_LLM_LOGE("getAllDeviceIdFunc or getNameFunc is nullptr");
        return deviceID;
    }

    const size_t* allDevicesID = nullptr;
    uint32_t deviceCount = 0;
    OH_NN_ReturnCode ret = getAllDeviceIdFunc(&allDevicesID, &deviceCount);
    if (ret != OH_NN_SUCCESS) {
        CANN_LLM_LOGE("OH_NNDevice_GetAllDevicesID failed");
        return deviceID;
    }
    if (deviceCount == 0) {
        return deviceID;
    }

    for (uint32_t i = 0; i < deviceCount; i++) {
        const char* name = nullptr;
        ret = getNameFunc(allDevicesID[i], &name);
        if (ret != OH_NN_SUCCESS) {
            CANN_LLM_LOGE("OH_NNDevice_GetName failed");
            return deviceID;
        }
        if (name != nullptr && std::string(name) == "HIAI_F") {
            deviceID = allDevicesID[i];
            break;
        }
    }
    g_deviceID = deviceID;
    return deviceID;
}

OH_NNCompilation* HIAI_NDK_NNCompilation_ConstructWithOfflineModelFile(const char* modelPath)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto constructCompilationFunc = reinterpret_cast<decltype(OH_NNCompilation_ConstructWithOfflineModelFile)*>(
        NDKProxy::GetSymbol("OH_NNCompilation_ConstructWithOfflineModelFile"));
    return constructCompilationFunc == nullptr ? nullptr : constructCompilationFunc(modelPath);
}

OH_NNCompilation* HIAI_NDK_NNCompilation_ConstructWithOfflineModelBuffer(const void* modelBuffer, size_t modelSize)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto constructCompilationFunc = reinterpret_cast<decltype(OH_NNCompilation_ConstructWithOfflineModelBuffer)*>(
        NDKProxy::GetSymbol("OH_NNCompilation_ConstructWithOfflineModelBuffer"));
    return constructCompilationFunc == nullptr ? nullptr : constructCompilationFunc(modelBuffer, modelSize);
}

Status HIAI_NDK_NNCompilation_Build(OH_NNCompilation* compilation)
{
    if (const hiai::Status callStatus = HIAI_NDK_NNCompilation_SetDevice(compilation); callStatus != hiai::SUCCESS) {
        return callStatus;
    }

    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto buildFunc = reinterpret_cast<decltype(OH_NNCompilation_Build)*>(NDKProxy::GetSymbol("OH_NNCompilation_Build"));
    if ((buildFunc) == nullptr) {
        CANN_LLM_LOGE("buildFuncnull, return FAIL.");
        return hiai::FAILURE;
    }

    OH_NN_ReturnCode ret = buildFunc(compilation);
    return ret == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_NNTensorDesc_GetShape(const NN_TensorDesc* tensorDesc, int32_t** shape, size_t* shapeLength)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto getShapeFunc = reinterpret_cast<decltype(OH_NNTensorDesc_GetShape)*>(
        NDKProxy::GetSymbol("OH_NNTensorDesc_GetShape"));
    if ((getShapeFunc) == nullptr) {
        CANN_LLM_LOGE("getShapeFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode ret = getShapeFunc(tensorDesc, shape, shapeLength);

    return ret == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_NNTensorDesc_GetDataType(const NN_TensorDesc* tensorDesc, OH_NN_DataType* dataType)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto getDataTypeFunc = reinterpret_cast<decltype(OH_NNTensorDesc_GetDataType)*>(
        NDKProxy::GetSymbol("OH_NNTensorDesc_GetDataType"));
    if ((getDataTypeFunc) == nullptr) {
        CANN_LLM_LOGE("getDataTypeFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode ret = getDataTypeFunc(tensorDesc, dataType);

    return ret == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_NNTensorDesc_GetFormat(const NN_TensorDesc* tensorDesc, OH_NN_Format* format)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto getFormatFunc = reinterpret_cast<decltype(OH_NNTensorDesc_GetFormat)*>(
        NDKProxy::GetSymbol("OH_NNTensorDesc_GetFormat"));
    if ((getFormatFunc) == nullptr) {
        CANN_LLM_LOGE("getFormatFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode ret = getFormatFunc(tensorDesc, format);

    return ret == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_NNTensorDesc_GetName(const NN_TensorDesc* tensorDesc, const char** name)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto getNameFunc = reinterpret_cast<decltype(OH_NNTensorDesc_GetName)*>(
        NDKProxy::GetSymbol("OH_NNTensorDesc_GetName"));
    if ((getNameFunc) == nullptr) {
        CANN_LLM_LOGE("getNameFuncnull, return FAIL.");
        return hiai::FAILURE;
    }

    OH_NN_ReturnCode ret = getNameFunc(tensorDesc, name);
    return ret == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_NNExecutor_GetInputCount(const OH_NNExecutor* executor, size_t* inputCount)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto getInputCountFunc = reinterpret_cast<decltype(OH_NNExecutor_GetInputCount)*>(
        NDKProxy::GetSymbol("OH_NNExecutor_GetInputCount"));
    if ((getInputCountFunc) == nullptr) {
        CANN_LLM_LOGE("getInputCountFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode ret = getInputCountFunc(executor, inputCount);

    return ret == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_NNExecutor_GetOutputCount(const OH_NNExecutor* executor, size_t* outputCount)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto getOutputCountFunc = reinterpret_cast<decltype(OH_NNExecutor_GetOutputCount)*>(
        NDKProxy::GetSymbol("OH_NNExecutor_GetOutputCount"));
    if ((getOutputCountFunc) == nullptr) {
        CANN_LLM_LOGE("getOutputCountFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode ret = getOutputCountFunc(executor, outputCount);

    return ret == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

void HIAI_NDK_NNExecutor_Destroy(OH_NNExecutor** executor)
{
    if (executor != nullptr) {
        // reinterpret_cast: raw buffer/ABI pointer conversion
        auto executorDestroyFunc = reinterpret_cast<decltype(OH_NNExecutor_Destroy)*>(
            NDKProxy::GetSymbol("OH_NNExecutor_Destroy"));
        if (executorDestroyFunc != nullptr) {
            executorDestroyFunc(executor);
            executor = nullptr;
        }
    }
}

NN_TensorDesc* HIAI_NDK_NNExecutor_CreateInputTensorDesc(const OH_NNExecutor* executor, size_t index)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto createInputTensorDescFunc = reinterpret_cast<decltype(OH_NNExecutor_CreateInputTensorDesc)*>(
        NDKProxy::GetSymbol("OH_NNExecutor_CreateInputTensorDesc"));

    return createInputTensorDescFunc != nullptr ? createInputTensorDescFunc(executor, index) : nullptr;
}

NN_TensorDesc* HIAI_NDK_NNExecutor_CreateOutputTensorDesc(const OH_NNExecutor* executor, size_t index)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto createOutputTensorDescFunc = reinterpret_cast<decltype(OH_NNExecutor_CreateOutputTensorDesc)*>(
        NDKProxy::GetSymbol("OH_NNExecutor_CreateOutputTensorDesc"));

    return createOutputTensorDescFunc != nullptr ? createOutputTensorDescFunc(executor, index) : nullptr;
}

void HIAI_NDK_NNTensorDesc_Destroy(NN_TensorDesc** tensorDesc)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto destroyTensorDescFunc = reinterpret_cast<decltype(OH_NNTensorDesc_Destroy)*>(
        NDKProxy::GetSymbol("OH_NNTensorDesc_Destroy"));
    if (destroyTensorDescFunc != nullptr) {
        destroyTensorDescFunc(tensorDesc);
        tensorDesc = nullptr;
    }
}

NN_TensorDesc* HIAI_NDK_NNTensorDesc_Create()
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto createTensorDescFunc = reinterpret_cast<decltype(OH_NNTensorDesc_Create)*>(
        NDKProxy::GetSymbol("OH_NNTensorDesc_Create"));
    if ((createTensorDescFunc) == nullptr) {
        CANN_LLM_LOGE("createTensorDescFuncnull, return FAIL.");
        return nullptr;
    }
    NN_TensorDesc* tensorDesc = createTensorDescFunc();
    return tensorDesc;
}

Status HIAI_NDK_NNTensorDesc_SetShape(NN_TensorDesc* tensorDesc, const int32_t* shape, size_t shapeLength)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto setShapeFunc = reinterpret_cast<decltype(OH_NNTensorDesc_SetShape)*>(
        NDKProxy::GetSymbol("OH_NNTensorDesc_SetShape"));
    if ((setShapeFunc) == nullptr) {
        CANN_LLM_LOGE("setShapeFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode retCode = setShapeFunc(tensorDesc, shape, shapeLength);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_NNTensorDesc_SetDataType(NN_TensorDesc* tensorDesc, OH_NN_DataType dataType)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto setDataTypeFunc = reinterpret_cast<decltype(OH_NNTensorDesc_SetDataType)*>(
        NDKProxy::GetSymbol("OH_NNTensorDesc_SetDataType"));
    if ((setDataTypeFunc) == nullptr) {
        CANN_LLM_LOGE("setDataTypeFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode retCode = setDataTypeFunc(tensorDesc, dataType);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

Status HIAI_NDK_NNTensorDesc_SetFormat(NN_TensorDesc* tensorDesc, OH_NN_Format format)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto setFormatFunc = reinterpret_cast<decltype(OH_NNTensorDesc_SetFormat)*>(
        NDKProxy::GetSymbol("OH_NNTensorDesc_SetFormat"));
    if ((setFormatFunc) == nullptr) {
        CANN_LLM_LOGE("setFormatFuncnull, return FAIL.");
        return hiai::FAILURE;
    }
    OH_NN_ReturnCode retCode = setFormatFunc(tensorDesc, format);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

NN_Tensor* HIAI_NDK_NNTensor_Create(NN_TensorDesc* tensorDesc)
{
    size_t deviceID = HIAI_NDK_GetDeviceID();
    if (!(deviceID != 0)) {
        CANN_LLM_LOGE("%s is false, return %s.", "deviceID != 0", "nullptr");
        return nullptr;
    }

    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto createNNTensorFunc = reinterpret_cast<decltype(OH_NNTensor_Create)*>(
        NDKProxy::GetSymbol("OH_NNTensor_Create"));
    return createNNTensorFunc == nullptr ? nullptr : createNNTensorFunc(deviceID, tensorDesc);
}

NN_Tensor* HIAI_NDK_NNTensor_CreateWithFd(NN_TensorDesc* tensorDesc, int fd, size_t size, size_t offset)
{
    size_t deviceID = HIAI_NDK_GetDeviceID();
    if (!(deviceID != 0)) {
        CANN_LLM_LOGE("%s is false, return %s.", "deviceID != 0", "nullptr");
        return nullptr;
    }

    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto createNNTensorWithFdFunc = reinterpret_cast<decltype(OH_NNTensor_CreateWithFd)*>(
        NDKProxy::GetSymbol("OH_NNTensor_CreateWithFd"));
    return createNNTensorWithFdFunc == nullptr ? nullptr :
                                                 createNNTensorWithFdFunc(deviceID, tensorDesc, fd, size, offset);
}

void HIAI_NDK_NNTensor_Destroy(NN_Tensor** nnTensor)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    auto destroyNNTensorFunc = reinterpret_cast<decltype(OH_NNTensor_Destroy)*>(
        NDKProxy::GetSymbol("OH_NNTensor_Destroy"));
    if (destroyNNTensorFunc != nullptr) {
        destroyNNTensorFunc(nnTensor);
        nnTensor = nullptr;
    }
}

void* HIAI_NDK_NNTensor_GetDataBuffer(NN_Tensor* nnTensor)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    static const auto getDataBufferFunc = reinterpret_cast<decltype(OH_NNTensor_GetDataBuffer)*>(
        NDKProxy::GetSymbol("OH_NNTensor_GetDataBuffer"));

    return getDataBufferFunc == nullptr ? nullptr : getDataBufferFunc(nnTensor);
}

Status HIAI_NDK_NNTensor_GetSize(NN_Tensor* nnTensor, size_t* size)
{
    // reinterpret_cast: raw buffer/ABI pointer conversion
    static const auto getSizeFunc = reinterpret_cast<decltype(OH_NNTensor_GetSize)*>(
        NDKProxy::GetSymbol("OH_NNTensor_GetSize"));
    if ((getSizeFunc) == nullptr) {
        CANN_LLM_LOGE("getSizeFuncnull, return FAIL.");
        return hiai::FAILURE;
    }

    OH_NN_ReturnCode retCode = getSizeFunc(nnTensor, size);
    return retCode == OH_NN_SUCCESS ? SUCCESS : FAILURE;
}

} // namespace hiai
