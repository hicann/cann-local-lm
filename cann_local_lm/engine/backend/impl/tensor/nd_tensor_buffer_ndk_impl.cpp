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
#include "nd_tensor_buffer_ndk_impl.h"

#include <atomic>
#include <charconv>
#include <fstream>
#include <future>
#include <map>
#include <sys/stat.h>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <mutex>
#include <string_view>
#include <sys/ioctl.h>
#include <unistd.h>
#include <linux/dma-buf.h>
#if defined(__OHOS__)
#include <native_buffer/native_buffer.h>
#include <native_window/buffer_handle.h>
#include <native_window/external_window.h>
#endif
#include "infra/assertion.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/ndk_proxy.h"
#include "infra/securestl.h"
#include "securec.h"
#include "infra/log.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_tensor.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_align.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_nncore.h"
namespace hiai {

namespace {
Status SyncOwnership(const std::shared_ptr<INDTensorBuffer>& tensor, uint64_t flags)
{
    auto impl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(tensor);
    if (!impl) {
        return INVALID_PARAM;
    }
    // KV35 consists of multiple DMA mappings. Its reported fd (0 on X90) is not a DMA handle.
    if (impl->IsKv35()) {
        return flags == (DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ) ? SUCCESS : FAILURE;
    }
    int fd = -1;
    if (HIAI_NDK_NNTensor_GetFd(impl->GetNNTensor(), &fd) != SUCCESS || fd < 0) {
        return FAILURE;
    }
    struct dma_buf_sync sync {
        flags
    };
    return ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) == 0 ? SUCCESS : FAILURE;
}
} // namespace
Status PrepareDeviceResidentKv(const std::shared_ptr<INDTensorBuffer>& tensor)
{
    if (!tensor) {
        return INVALID_PARAM;
    }
    if (tensor->GetCacheStatus() == 2) {
        return SUCCESS;
    }
    auto status = SyncOwnership(tensor, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    if (status != SUCCESS) {
        return status;
    }
    tensor->SetCacheStatus(2);
    return tensor->GetCacheStatus() == 2 ? SUCCESS : FAILURE;
}
Status SyncTensorForCpuRead(const std::shared_ptr<INDTensorBuffer>& tensor)
{
    return SyncOwnership(tensor, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
}

Status InvalidateTensorForCpuRead(const std::shared_ptr<INDTensorBuffer>& tensor)
{
    if (!tensor) {
        return INVALID_PARAM;
    }
    auto impl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(tensor);
    if (!impl) {
        return SUCCESS;
    }
    const int fd = impl->GetResidentFd();
    if (fd < 0) {
        return SUCCESS;
    }
    static bool logged_once = false;
    if (InvalidateTensorCache(fd) == 0) {
        if (!logged_once) {
            logged_once = true;
            CANN_LLM_LOGI("tensor.cache_sync: invalidated NPU->CPU cache via HIAI DMA helper (fd=%d)", fd);
        }
        return SUCCESS;
    }
    struct dma_buf_sync sync {
        DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ
    };
    const bool ok = (ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) == 0);
    if (!logged_once) {
        logged_once = true;
        CANN_LLM_LOGI("tensor.cache_sync: DMA_BUF_IOCTL_SYNC cpu-read invalidate fd=%d ok=%d", fd, ok ? 1 : 0);
    }
    return ok ? SUCCESS : FAILURE;
}

Status InvalidateTensorRangeForCpuRead(const std::shared_ptr<INDTensorBuffer>& tensor, size_t offset, size_t bytes)
{
    if (!tensor) {
        return INVALID_PARAM;
    }
    auto impl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(tensor);
    if (!impl) {
        return SUCCESS;
    }
    if (impl->IsKv35()) {
        return SUCCESS;
    }
    const size_t total = impl->GetSize();
    if (bytes == 0u || offset >= total) {
        return SUCCESS;
    }
    const size_t clamped = std::min(bytes, total - offset);
    void* base = impl->GetData();
    const int fd = impl->GetResidentFd();
    if (base != nullptr && InvalidateTensorCacheRange(static_cast<uint8_t*>(base) + offset, clamped, fd) == 0) {
        return SUCCESS;
    }
    if (fd < 0) {
        return SUCCESS;
    }
    struct dma_buf_sync sync {
        DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ
    };
    return ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync) == 0 ? SUCCESS : FAILURE;
}

bool IsResidentTensorSyncActive() { return ResidentTensorSyncActive(); }

NDTensorBufferNDKImpl::NDTensorBufferNDKImpl(NN_Tensor* nnTensor) : nnTensor_(nnTensor) {}

NDTensorBufferNDKImpl::NDTensorBufferNDKImpl(NN_Tensor* nnTensor, const NDTensorDesc& desc)
    : desc_(desc), nnTensor_(nnTensor)
{}

NDTensorBufferNDKImpl::NDTensorBufferNDKImpl(NN_Tensor* nnTensor, const NDTensorDesc& desc,
                                             std::shared_ptr<void> backingOwner, bool blobBacked,
                                             const void* backingRoot)
    : desc_(desc),
      nnTensor_(nnTensor),
      backingOwner_(std::move(backingOwner)),
      backingRoot_(backingRoot),
      blobBacked_(blobBacked && backingOwner_ != nullptr)
{}

NDTensorBufferNDKImpl::~NDTensorBufferNDKImpl()
{
    if (nnTensor_ != nullptr) {
        HIAI_NDK_NNTensor_Destroy(&nnTensor_);
    }
    // Destroy external DMA-BUF backing (OH_NativeWindowBuffer / OH_NativeBuffer) strictly AFTER NN_Tensor.
    backingOwner_.reset();
}

NN_Tensor* NDTensorBufferNDKImpl::GetNNTensor() { return kv35Mode_ == Kv35Mode::Stage16K ? nullptr : nnTensor_; }

int NDTensorBufferNDKImpl::GetResidentFd()
{
    if (IsKv35()) {
        return -1;
    }
    if (residentFd_ < 0 && nnTensor_ != nullptr) {
        int fd = -1;
        if (HIAI_NDK_NNTensor_GetFd(nnTensor_, &fd) == SUCCESS) {
            residentFd_ = fd;
        }
    }
    return residentFd_;
}

bool NDTensorBufferNDKImpl::FlushHostWrites()
{
    if (IsKv35() || !hostAccessed_) {
        return true;
    }
    const int fd = GetResidentFd();
    if (fd < 0 || FlushTensorCache(fd) != 0) {
        return false;
    }
    hostAccessed_ = false;
    return true;
}

void CommitTensorHostWrites(INDTensorBuffer& buffer)
{
    if (ResidentTensorSyncEnabled()) {
        auto* tensor = dynamic_cast<NDTensorBufferNDKImpl*>(&buffer);
        if (tensor != nullptr) {
            // A failed eager flush leaves the buffer dirty for the executor.
            static_cast<void>(tensor->FlushHostWrites());
        }
    }
}

void CommitTensorHostRange(INDTensorBuffer& buffer, void* addr, size_t bytes)
{
    auto* tensor = dynamic_cast<NDTensorBufferNDKImpl*>(&buffer);
    if (tensor == nullptr || addr == nullptr || bytes == 0u) {
        return;
    }
    const int fd = tensor->GetResidentFd();
    if (fd < 0 || FlushTensorCache(fd) != 0) {
        if (!ResidentTensorSyncEnabled()) {
            buffer.SetCacheStatus(0u);
        }
    }
}

bool NDTensorBufferNDKImpl::SyncDeviceWrites()
{
    if (!pendingInvalidate_) {
        return true;
    }
    if (InvalidateTensorCache(residentFd_) != 0) {
        CANN_LLM_LOGE("could not invalidate resident tensor DMA cache");
        return false;
    }
    pendingInvalidate_ = false;
    return true;
}

Status NDTensorBufferNDKImpl::ResizeKVCache(size_t size)
{
    if (IsKv35()) {
        return FAILURE;
    }
    if (!SyncDeviceWrites()) {
        return FAILURE;
    }
    // Resizing can replace the DMA allocation associated with this tensor.
    residentFd_ = -1;
    cachedDataPtr_ = nullptr;
    hasCachedSize_ = false;
    cachedSize_ = 0;
    cachedCacheStatus_ = -1;
    hostAccessed_ = true;
    return HIAI_NDK_HiAITensor_ResizeKVCache(nnTensor_, size);
}

void* NDTensorBufferNDKImpl::GetData()
{
    if (kv35Mode_ == Kv35Mode::Stage16K || kv35Mode_ == Kv35Mode::Dynamic || nnTensor_ == nullptr ||
        !SyncDeviceWrites()) {
        return nullptr;
    }
    if (cachedDataPtr_ == nullptr) {
        cachedDataPtr_ = HIAI_NDK_NNTensor_GetDataBuffer(nnTensor_);
    }
    void* data = cachedDataPtr_;
    if (data != nullptr && ResidentTensorSyncEnabled()) {
        hostAccessed_ = true;
    }
    return data;
}

void NDTensorBufferNDKImpl::SetCacheStatus(uint8_t status)
{
    // Allow HIAI_CACHE_STATUS_NOP (4) on KV35 so PostRunSync disables non-NOP cache maintenance on
    // multi-segment KVCacheBufferV3 (fd=0), while still blocking single-fd resident DMA-BUF modes.
    if (IsKv35() && status != 0u && status != 4u) {
        return;
    }
    if (status == 4u && cachedCacheStatus_ == 4) {
        return;
    }
    // Always invalidate cached status so the next GetCacheStatus() confirms the real driver state.
    cachedCacheStatus_ = -1;
    static_cast<void>(HIAI_NDK_HiAITensor_SetCacheStatus(nnTensor_, status));
}

uint8_t NDTensorBufferNDKImpl::GetCacheStatus()
{
    // HIAI_CACHE_STATUS_NOP (4) is sticky across Run calls until explicit SetCacheStatus(0) or ResizeKVCache.
    if (cachedCacheStatus_ == 4) {
        return 4u;
    }
    uint8_t cacheStatus = 0;
    if (!(HIAI_NDK_HiAITensor_GetCacheStatus(nnTensor_, &cacheStatus) == SUCCESS)) {
        CANN_LLM_LOGE("%s is false, return %s.",
                      "HIAI_NDK_HiAITensor_GetCacheStatus(nnTensor_, &cacheStatus) == SUCCESS", "0");
        return 0;
    }
    if (cacheStatus == 4u) {
        cachedCacheStatus_ = 4;
    }
    return cacheStatus;
}

size_t NDTensorBufferNDKImpl::GetSize() const
{
    if (nnTensor_ == nullptr) {
        return 0;
    }
    if (hasCachedSize_) {
        return cachedSize_;
    }

    size_t size = 0;
    if (!(HIAI_NDK_NNTensor_GetSize(nnTensor_, &size) == SUCCESS)) {
        CANN_LLM_LOGE("%s is false, return %s.", "HIAI_NDK_NNTensor_GetSize(nnTensor_, &size) == SUCCESS", "0");
        return 0;
    }
    cachedSize_ = size;
    hasCachedSize_ = true;
    return size;
}

namespace {
std::shared_ptr<NN_TensorDesc> Convert2NNTensorDesc(const NDTensorDesc& tensorDesc)
{
    if (tensorDesc.dims.empty()) {
        return nullptr;
    }

    std::shared_ptr<NN_TensorDesc> nnTensorDesc(HIAI_NDK_NNTensorDesc_Create(),
                                                [](NN_TensorDesc* p) { HIAI_NDK_NNTensorDesc_Destroy(&p); });
    if ((nnTensorDesc) == nullptr) {
        CANN_LLM_LOGE("nnTensorDescnull, return FAIL.");
        return nullptr;
    }

    if (const hiai::Status callStatus = HIAI_NDK_NNTensorDesc_SetShape(nnTensorDesc.get(), tensorDesc.dims.data(),
                                                                       tensorDesc.dims.size());
        callStatus != hiai::SUCCESS) {
        return nullptr;
    }

    if (!(tensorDesc.dataType <= DataType::UINT32)) {
        CANN_LLM_LOGE("%s is false, return %s.", "tensorDesc.dataType <= DataType::UINT32", "nullptr");
        return nullptr;
    }
    OH_NN_DataType dataType = HIAIAlign::ConvertHIAIDataTypeToNN(static_cast<HIAI_DataType>(tensorDesc.dataType));
    if (const hiai::Status callStatus = HIAI_NDK_NNTensorDesc_SetDataType(nnTensorDesc.get(), dataType);
        callStatus != hiai::SUCCESS) {
        return nullptr;
    }

    if (!(tensorDesc.format != Format::RESERVED)) {
        CANN_LLM_LOGE("%s is false, return %s.", "tensorDesc.format != Format::RESERVED", "nullptr");
        return nullptr;
    }
    OH_NN_Format format = HIAIAlign::ConvertHIAIFormatToNN(static_cast<HIAI_Format>(tensorDesc.format));
    if (const hiai::Status callStatus = HIAI_NDK_NNTensorDesc_SetFormat(nnTensorDesc.get(), format);
        callStatus != hiai::SUCCESS) {
        return nullptr;
    }

    return nnTensorDesc;
}

constexpr int32_t KV35_CAP_128K = 131072;
constexpr int32_t KV35_CAP_256K = 262144;
constexpr size_t KV35_INITIAL_LEN = 16384;
constexpr size_t KV35_WIDTH = 256;

bool IsKv35CodesName(std::string_view name) noexcept
{
    constexpr size_t KV35_PREFIX_LEN = sizeof("kv_cache_k_") - 1u;
    if (name.size() <= KV35_PREFIX_LEN) {
        return false;
    }
    const std::string_view prefix = name.substr(0, KV35_PREFIX_LEN);
    return (prefix == "kv_cache_k_" || prefix == "kv_cache_v_") &&
           name.find_first_not_of("0123456789", KV35_PREFIX_LEN) == std::string_view::npos;
}
} // namespace

bool IsSupportedKv35Capacity(int32_t capacity) noexcept
{
    return capacity == KV35_CAP_128K || capacity == KV35_CAP_256K;
}

size_t CeilKv35Bucket(size_t needed, size_t capacity) noexcept
{
    size_t bucket = KV35_INITIAL_LEN;
    while (bucket < needed && bucket < capacity) {
        bucket <<= 1u;
    }
    return bucket > capacity ? capacity : bucket;
}

bool IsKv35CodesDesc(const NDTensorDesc& graphDesc, size_t* capacityOut) noexcept
{
    if (graphDesc.dataType != DataType::INT8 || graphDesc.format != Format::ND ||
        !IsKv35CodesName(graphDesc.tensorName)) {
        return false;
    }
    const auto& s = graphDesc.dims;
    const auto n = s.size();
    const bool ok = (n == 3u || (n == 4u && s.front() == 1)) && s[n - 3u] == 2 && IsSupportedKv35Capacity(s[n - 2u]) &&
                    s[n - 1u] == static_cast<int32_t>(KV35_WIDTH);
    if (ok && capacityOut != nullptr) {
        *capacityOut = static_cast<size_t>(s[n - 2u]);
    }
    return ok;
}

Kv35Mode ResolveKv35Mode(const char* envVal, int maxBatch, int kvMaxLen, bool residentKvRequired) noexcept
{
    if (maxBatch != 1 || !IsSupportedKv35Capacity(kvMaxLen) || residentKvRequired) {
        return Kv35Mode::Off;
    }
    const std::string_view mode = (envVal != nullptr && envVal[0] != '\0') ? std::string_view(envVal) :
                                                                             std::string_view("dynamic");
    if (mode == "off" || mode == "0") {
        return Kv35Mode::Off;
    }
    if (mode == "full") {
        return Kv35Mode::Full;
    }
    if (mode == "16k") {
        return Kv35Mode::Stage16K;
    }
    return Kv35Mode::Dynamic;
}

namespace {

bool RestoreKv35CacheStatus(NN_Tensor* nnTensor, uint8_t targetStatus, uint8_t* statusOut)
{
    uint8_t status = 0u;
    if (HIAI_NDK_HiAITensor_GetCacheStatus(nnTensor, &status) != SUCCESS) {
        return false;
    }
    if (status != targetStatus &&
        (HIAI_NDK_HiAITensor_SetCacheStatus(nnTensor, targetStatus) != SUCCESS ||
         HIAI_NDK_HiAITensor_GetCacheStatus(nnTensor, &status) != SUCCESS || status != targetStatus)) {
        return false;
    }
    *statusOut = status;
    return true;
}

} // namespace

bool NDTensorBufferNDKImpl::CommitKv35(size_t targetLen)
{
    if (kv35Capacity_ == 0u) {
        return false;
    }
    const size_t clamped = targetLen > kv35Capacity_ ? kv35Capacity_ : targetLen;
    if (clamped <= kv35CommittedLen_) {
        return true;
    }
    static const auto getOffset =
        // NDKProxy::GetSymbol returns an opaque void* function pointer for OH_NNTensor_GetOffset.
        reinterpret_cast<decltype(&OH_NNTensor_GetOffset)>(NDKProxy::GetSymbol("OH_NNTensor_GetOffset"));
    uint8_t prevStatus = 0;
    static_cast<void>(HIAI_NDK_HiAITensor_GetCacheStatus(nnTensor_, &prevStatus));
    const uint8_t targetStatus = (kv35CommittedLen_ > 0u || prevStatus == 4u) ? 4u : 0u;
    size_t offset = 0;
    size_t bytes = 0;
    const size_t expectedBytes = size_t{2u} * kv35Capacity_ * KV35_WIDTH;
    cachedDataPtr_ = nullptr;
    cachedSize_ = 0u;
    hasCachedSize_ = false;
    cachedCacheStatus_ = -1;
    if (getOffset == nullptr || HIAI_NDK_HiAITensor_ResizeKVCache(nnTensor_, clamped) != SUCCESS ||
        getOffset(nnTensor_, &offset) != OH_NN_SUCCESS || offset != 0u ||
        HIAI_NDK_NNTensor_GetSize(nnTensor_, &bytes) != SUCCESS || bytes != expectedBytes) {
        return false;
    }
    auto* base = static_cast<uint8_t*>(HIAI_NDK_NNTensor_GetDataBuffer(nnTensor_));
    if (base == nullptr) {
        return false;
    }
    // Do NOT CPU-memset newly committed KV35 DMA pages: kernel DMA-BUF pages are OS-zeroed,
    // and host CPU writes leave dirty ARM cachelines that can later evict over NPU-written KV.
    // Restore HIAI_CACHE_STATUS_NOP (4) on dynamic growth so multi-chunk Run skips non-NOP
    // cache maintenance even when ModelExecutor::persistent_nop_synced_ is already true.
    uint8_t status = 0u;
    if (!RestoreKv35CacheStatus(nnTensor_, targetStatus, &status)) {
        return false;
    }
    cachedDataPtr_ = base;
    cachedSize_ = bytes;
    hasCachedSize_ = true;
    cachedCacheStatus_ = (status == 4u) ? 4 : -1;
    const size_t old = kv35CommittedLen_;
    kv35CommittedLen_ = clamped;
    if (kv35Mode_ == Kv35Mode::Dynamic && kv35CommittedLen_ >= kv35Capacity_) {
        kv35Mode_ = Kv35Mode::Full;
    }
    CANN_LLM_LOGI("kv35: %s committed=%zu previous=%zu cap=%zu logical_bytes=%zu cache_status=%u",
                  desc_.tensorName.c_str(), clamped, old, kv35Capacity_, bytes, static_cast<unsigned>(status));
    return true;
}

bool NDTensorBufferNDKImpl::EnsureKv35Length(size_t neededLen)
{
    if (!IsKv35() || neededLen <= kv35CommittedLen_) {
        return true;
    }
    return CommitKv35(CeilKv35Bucket(neededLen, kv35Capacity_));
}

bool NDTensorBufferNDKImpl::CompleteKv35()
{
    if (kv35Mode_ != Kv35Mode::Stage16K) {
        return true;
    }
    if (!CommitKv35(kv35Capacity_)) {
        return false;
    }
    kv35Mode_ = Kv35Mode::Full;
    return true;
}

bool EnsureKv35Length(const std::shared_ptr<INDTensorBuffer>& tensor, size_t neededLen)
{
    auto impl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(tensor);
    return impl == nullptr || impl->EnsureKv35Length(neededLen);
}

bool PrepareKv35Binding(const std::shared_ptr<INDTensorBuffer>& tensor)
{
    auto impl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(tensor);
    return impl == nullptr || impl->CompleteKv35();
}

size_t Kv35CommittedLength(const std::shared_ptr<INDTensorBuffer>& tensor)
{
    auto impl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(tensor);
    return impl != nullptr ? impl->Kv35Committed() : 0u;
}

std::shared_ptr<INDTensorBuffer> TryCreateKv35Codes(const NDTensorDesc& graphDesc, Kv35Mode mode)
{
    size_t capacity = 0u;
    if (mode == Kv35Mode::Off || !IsKv35CodesDesc(graphDesc, &capacity)) {
        return nullptr;
    }
    auto allocation = graphDesc;
    allocation.dims = {static_cast<int32_t>(capacity), 2, 1, static_cast<int32_t>(KV35_WIDTH)};
    auto desc = Convert2NNTensorDesc(allocation);
    auto* raw = desc != nullptr ? HIAI_NDK_HiAITensor_CreateKVCache(desc.get(), 1, KV35_WIDTH) : nullptr;
    if (raw != nullptr) {
        auto buffer = make_shared_nothrow<NDTensorBufferNDKImpl>(raw, graphDesc);
        if (buffer == nullptr) {
            HIAI_NDK_NNTensor_Destroy(&raw);
        } else {
            buffer->kv35Mode_ = mode;
            buffer->kv35Capacity_ = capacity;
            const size_t initLen = (mode == Kv35Mode::Full) ? capacity : KV35_INITIAL_LEN;
            if (buffer->CommitKv35(initLen)) {
                return buffer;
            }
        }
    }
    CANN_LLM_LOGW("kv35: %s initialization failed, using ordinary full allocation", graphDesc.tensorName.c_str());
    return nullptr;
}

std::shared_ptr<INDTensorBuffer> CreateKVCacheBufferFromNDK(const NDTensorDesc& tensorDesc, size_t kvCacheNum,
                                                            size_t tileSize)
{
    auto nnTensorDesc = Convert2NNTensorDesc(tensorDesc);
    if ((nnTensorDesc) == nullptr) {
        CANN_LLM_LOGE("nnTensorDescnull, return FAIL.");
        return nullptr;
    }
    NN_Tensor* nnTensor = HIAI_NDK_HiAITensor_CreateKVCache(nnTensorDesc.get(), kvCacheNum, tileSize);
    if ((nnTensor) == nullptr) {
        CANN_LLM_LOGE("nnTensornull, return FAIL.");
        return nullptr;
    }
    return make_shared_nothrow<NDTensorBufferNDKImpl>(nnTensor, tensorDesc);
}

Status ResizeKVCacheBufferFromNDK(const std::shared_ptr<INDTensorBuffer>& tensor, size_t size)
{
    if ((tensor) == nullptr) {
        CANN_LLM_LOGE("tensornull, return FAIL.");
        return hiai::FAILURE;
    }
    auto tensorImpl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(tensor);
    if ((tensorImpl) == nullptr) {
        CANN_LLM_LOGE("tensorImplnull, return FAIL.");
        return hiai::FAILURE;
    }
    return tensorImpl->ResizeKVCache(size);
}

namespace {

constexpr size_t kDefaultBlobThresholdBytes = 64ULL * 1024ULL * 1024ULL;

std::mutex gBlobHookMtx;
BlobDmaBufAllocFn gBlobHookFn;

size_t ElementByteSize(DataType dt) noexcept
{
    switch (dt) {
        case DataType::BOOL:
        case DataType::INT8:
        case DataType::UINT8:
            return 1u;
        case DataType::INT16:
        case DataType::FLOAT16:
            return 2u;
        case DataType::INT32:
        case DataType::UINT32:
        case DataType::FLOAT32:
            return 4u;
        case DataType::INT64:
        case DataType::DOUBLE:
            return 8u;
        default:
            return 0u;
    }
}

size_t ComputeTensorByteSize(const NDTensorDesc& desc) noexcept
{
    const size_t elemBytes = ElementByteSize(desc.dataType);
    if (desc.dims.empty() || elemBytes == 0u) {
        return 0u;
    }
    size_t elems = 1u;
    for (int32_t d : desc.dims) {
        if (d <= 0) {
            return 0u;
        }
        const size_t ud = static_cast<size_t>(d);
        if (elems > std::numeric_limits<size_t>::max() / ud) {
            return 0u;
        }
        elems *= ud;
    }
    if (elems > std::numeric_limits<size_t>::max() / elemBytes) {
        return 0u;
    }
    return elems * elemBytes;
}

bool IsKvOrDraftCacheName(const std::string& name) noexcept
{
    const std::string_view sv(name);
    return sv.rfind("kv_cache_", 0) == 0 || sv.rfind("draft_key", 0) == 0 || sv.rfind("draft_value", 0) == 0;
}

enum class BlobPolicy {
    Auto,
    Force,
    Disabled,
};

BlobPolicy ResolveBlobPolicy() noexcept
{
    const char* env = std::getenv("CANN_LM_BLOB_KV");
    if (env == nullptr || env[0] == '\0') {
        return BlobPolicy::Auto;
    }
    const std::string_view sv(env);
    if (sv == "0" || sv == "off" || sv == "false" || sv == "OFF" || sv == "FALSE") {
        return BlobPolicy::Disabled;
    }
    if (sv == "1" || sv == "on" || sv == "true" || sv == "ON" || sv == "TRUE") {
        return BlobPolicy::Force;
    }
    return BlobPolicy::Auto;
}

#if defined(__OHOS__)
struct OhosNativeBufferApi {
    using FnAlloc = OH_NativeBuffer* (*)(const OH_NativeBuffer_Config*);
    using FnUnref = int32_t (*)(OH_NativeBuffer*);
    using FnCreateWinBuf = OHNativeWindowBuffer* (*)(OH_NativeBuffer*);
    using FnDestroyWinBuf = void (*)(OHNativeWindowBuffer*);
    using FnGetHandle = BufferHandle* (*)(OHNativeWindowBuffer*);

    void* libNativeBuf = nullptr;
    void* libNativeWin = nullptr;
    FnAlloc alloc = nullptr;
    FnUnref unref = nullptr;
    FnCreateWinBuf createWinBuf = nullptr;
    FnDestroyWinBuf destroyWinBuf = nullptr;
    FnGetHandle getHandle = nullptr;

    OhosNativeBufferApi()
    {
        libNativeBuf = ::dlopen("libnative_buffer.so", RTLD_NOW | RTLD_LOCAL);
        libNativeWin = ::dlopen("libnative_window.so", RTLD_NOW | RTLD_LOCAL);
        void* hb = libNativeBuf ? libNativeBuf : RTLD_DEFAULT;
        void* hw = libNativeWin ? libNativeWin : RTLD_DEFAULT;
        alloc = reinterpret_cast<FnAlloc>(::dlsym(hb, "OH_NativeBuffer_Alloc"));
        unref = reinterpret_cast<FnUnref>(::dlsym(hb, "OH_NativeBuffer_Unreference"));
        createWinBuf = reinterpret_cast<FnCreateWinBuf>(
            ::dlsym(hw, "OH_NativeWindow_CreateNativeWindowBufferFromNativeBuffer"));
        destroyWinBuf = reinterpret_cast<FnDestroyWinBuf>(::dlsym(hw, "OH_NativeWindow_DestroyNativeWindowBuffer"));
        getHandle = reinterpret_cast<FnGetHandle>(::dlsym(hw, "OH_NativeWindow_GetBufferHandleFromNative"));
    }

    static const OhosNativeBufferApi& Get()
    {
        static const OhosNativeBufferApi instance;
        return instance;
    }

    bool Ready() const noexcept
    {
        return alloc != nullptr && unref != nullptr && createWinBuf != nullptr && destroyWinBuf != nullptr &&
               getHandle != nullptr;
    }
};

struct OhosGraphicBlobOwner {
    const OhosNativeBufferApi* api = nullptr;
    OH_NativeBuffer* nativeBuf = nullptr;
    OHNativeWindowBuffer* windowBuf = nullptr;
    ~OhosGraphicBlobOwner()
    {
        if (windowBuf != nullptr && api != nullptr && api->destroyWinBuf != nullptr) {
            api->destroyWinBuf(windowBuf);
            windowBuf = nullptr;
        }
        if (nativeBuf != nullptr && api != nullptr && api->unref != nullptr) {
            static_cast<void>(api->unref(nativeBuf));
            nativeBuf = nullptr;
        }
    }
};

bool AllocateOhosBlobDmaBuf(size_t bytes, BlobDmaBufHandle* out)
{
    if (!out || bytes == 0u || bytes > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    const auto& api = OhosNativeBufferApi::Get();
    if (!api.Ready()) {
        return false;
    }
    auto owner = std::make_shared<OhosGraphicBlobOwner>();
    owner->api = &api;

    OH_NativeBuffer_Config cfg{};
    cfg.width = static_cast<int32_t>(bytes);
    cfg.height = 1;
    cfg.format = NATIVEBUFFER_PIXEL_FMT_BLOB;
    cfg.usage = static_cast<int32_t>(NATIVEBUFFER_USAGE_CPU_READ | NATIVEBUFFER_USAGE_CPU_WRITE |
                                     NATIVEBUFFER_USAGE_MEM_DMA);
    owner->nativeBuf = api.alloc(&cfg);
    if (owner->nativeBuf == nullptr) {
        return false;
    }
    owner->windowBuf = api.createWinBuf(owner->nativeBuf);
    if (owner->windowBuf == nullptr) {
        return false;
    }
    const BufferHandle* bh = api.getHandle(owner->windowBuf);
    if (bh == nullptr || bh->fd < 0 || bh->size <= 0 || static_cast<size_t>(bh->size) < bytes) {
        return false;
    }
    out->fd = bh->fd;
    out->bytes = bytes;
    out->owner = std::move(owner);
    return true;
}

struct DmaHeapAllocData {
    uint64_t len;
    uint32_t fd;
    uint32_t fd_flags;
    uint64_t heap_flags;
};

struct DmaHeapFdOwner {
    int fd = -1;
    ~DmaHeapFdOwner()
    {
        if (fd >= 0) {
            static_cast<void>(::close(fd));
            fd = -1;
        }
    }
};

bool AllocateDmaHeapBuf(size_t bytes, BlobDmaBufHandle* out)
{
    if (!out || bytes == 0u || bytes > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    constexpr unsigned long kDmaHeapIoctlAlloc = _IOWR('H', 0x0, DmaHeapAllocData);
    static const char* const kHeapPaths[] = {"/dev/dma_heap/system", "/dev/dma_heap/system-uncached"};
    for (const char* path : kHeapPaths) {
        const int heap_fd = ::open(path, O_RDONLY | O_CLOEXEC);
        if (heap_fd < 0) {
            continue;
        }
        DmaHeapAllocData req{};
        req.len = static_cast<uint64_t>(bytes);
        req.fd_flags = static_cast<uint32_t>(O_RDWR | O_CLOEXEC);
        req.heap_flags = 0u;
        const int rc = ::ioctl(heap_fd, kDmaHeapIoctlAlloc, &req);
        static_cast<void>(::close(heap_fd));
        if (rc == 0 && static_cast<int>(req.fd) >= 0) {
            auto owner = std::make_shared<DmaHeapFdOwner>();
            owner->fd = static_cast<int>(req.fd);
            out->fd = owner->fd;
            out->bytes = bytes;
            out->owner = std::move(owner);
            CANN_LLM_LOGI("tensor.dma_heap: allocated %zu bytes via %s (fd=%d)", bytes, path, out->fd);
            return true;
        }
    }
    return false;
}
#endif

bool TryAllocateBlobDmaBuf(size_t bytes, BlobDmaBufHandle* out)
{
    if (!out || bytes == 0u || bytes > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    BlobDmaBufAllocFn hook;
    {
        std::lock_guard<std::mutex> lk(gBlobHookMtx);
        hook = gBlobHookFn;
    }
    if (hook) {
        return hook(bytes, out) && out->fd >= 0 && out->bytes >= bytes && out->owner != nullptr;
    }
#if defined(__OHOS__)
    if (AllocateOhosBlobDmaBuf(bytes, out)) {
        return true;
    }
    return AllocateDmaHeapBuf(bytes, out);
#else
    return false;
#endif
}

bool HasValid4dChannelFormat(const NDTensorDesc& desc) noexcept
{
    if (desc.dims.size() != 4u) {
        return false;
    }
    for (int32_t d : desc.dims) {
        if (d <= 0) {
            return false;
        }
    }
    return desc.format == Format::NCHW || desc.format == Format::NHWC;
}

struct FdTensorSlice {
    int fd = -1;
    size_t size = 0u;
    size_t offset = 0u;
};

bool HasPositive4dDims(const NDTensorDesc& desc)
{
    return desc.dims.size() == 4u && desc.dims[0] > 0 && desc.dims[1] > 0 && desc.dims[2] > 0 && desc.dims[3] > 0;
}

NN_Tensor* TryCreateNchw4dTensor(const NDTensorDesc& tensorDesc, const FdTensorSlice& slice)
{
    if (!HasPositive4dDims(tensorDesc) || tensorDesc.format == Format::NCHW) {
        return nullptr;
    }
    NDTensorDesc nchwDesc = tensorDesc;
    nchwDesc.format = Format::NCHW;
    auto nnDesc = Convert2NNTensorDesc(nchwDesc);
    return nnDesc != nullptr ? HIAI_NDK_NNTensor_CreateWithFd(nnDesc.get(), slice.fd, slice.size, slice.offset) :
                               nullptr;
}

NN_Tensor* TryCreateFlatNchwTensor(const std::string& tensorName, DataType dt, const FdTensorSlice& slice)
{
    const size_t elemBytes = ElementByteSize(dt);
    if (elemBytes == 0u || (slice.size % elemBytes) != 0u) {
        return nullptr;
    }
    const size_t elems = slice.size / elemBytes;
    if (elems == 0u || elems > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return nullptr;
    }
    NDTensorDesc flatDesc;
    flatDesc.dims = {static_cast<int32_t>(elems), 1, 1, 1};
    flatDesc.dataType = dt;
    flatDesc.format = Format::NCHW;
    flatDesc.tensorName = tensorName;
    if (auto nnDesc = Convert2NNTensorDesc(flatDesc); nnDesc != nullptr) {
        if (NN_Tensor* t = HIAI_NDK_NNTensor_CreateWithFd(nnDesc.get(), slice.fd, slice.size, slice.offset);
            t != nullptr) {
            return t;
        }
    }
    // Factor large 1D byte buffers into bounded 4D NCHW dims when HiAI rejects single-axis > 1 GiB.
    static constexpr size_t kDivisors[] = {4096u, 1024u, 256u, 64u};
    for (size_t d : kDivisors) {
        if (elems >= d && (elems % d) == 0u) {
            const size_t h = elems / d;
            if (h <= static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
                flatDesc.dims = {1, 1, static_cast<int32_t>(h), static_cast<int32_t>(d)};
                if (auto nnDesc = Convert2NNTensorDesc(flatDesc); nnDesc != nullptr) {
                    if (NN_Tensor* t = HIAI_NDK_NNTensor_CreateWithFd(nnDesc.get(), slice.fd, slice.size, slice.offset);
                        t != nullptr) {
                        return t;
                    }
                }
            }
        }
    }
    return nullptr;
}

// Kirin X90 HiAI ROM's HIAI_MR_NDTensorBuffer_CreateFromNativeHandle_V3 rejects Format::ND
// ("unsupport tensorFormat: 2") and requires 4D NCHW/NHWC with channel > 0. Convert only the
// transient NN_TensorDesc passed to CreateWithFd while keeping NDTensorBufferNDKImpl::tensorDesc_
// unchanged for upper engine layers.
NN_Tensor* CreateNNTensorWithFdCompat(const NDTensorDesc& tensorDesc, NN_TensorDesc* origNnDesc, int fd, size_t size,
                                      size_t offset)
{
    if (fd < 0 || size == 0u) {
        return nullptr;
    }
    const FdTensorSlice slice{fd, size, offset};
    if (origNnDesc != nullptr && HasValid4dChannelFormat(tensorDesc)) {
        if (NN_Tensor* t = HIAI_NDK_NNTensor_CreateWithFd(origNnDesc, fd, size, offset); t != nullptr) {
            return t;
        }
    }
    // 1. Preserve 4D shape & dtype, switching format to NCHW (valid when dims[1] > 0).
    if (NN_Tensor* t = TryCreateNchw4dTensor(tensorDesc, slice); t != nullptr) {
        return t;
    }
    // 2. Reshape non-4D tensors to 4D NCHW [elems, 1, 1, 1] preserving dtype, then INT8 byte-flat fallback.
    if (NN_Tensor* t = TryCreateFlatNchwTensor(tensorDesc.tensorName, tensorDesc.dataType, slice); t != nullptr) {
        return t;
    }
    return (tensorDesc.dataType != DataType::INT8) ?
               TryCreateFlatNchwTensor(tensorDesc.tensorName, DataType::INT8, slice) :
               nullptr;
}

std::shared_ptr<INDTensorBuffer> TryCreateBlobBackedTensor(const NDTensorDesc& tensorDesc, NN_TensorDesc* nnTensorDesc,
                                                           size_t tensorBytes, bool fromIonFallback)
{
    BlobDmaBufHandle blob;
    if (!TryAllocateBlobDmaBuf(tensorBytes, &blob)) {
        return nullptr;
    }
    NN_Tensor* nnTensor = CreateNNTensorWithFdCompat(tensorDesc, nnTensorDesc, blob.fd, tensorBytes, 0);
    if (nnTensor == nullptr) {
        return nullptr;
    }
    if (HIAI_NDK_NNTensor_GetDataBuffer(nnTensor) == nullptr) {
        HIAI_NDK_NNTensor_Destroy(&nnTensor);
        return nullptr;
    }
    auto wrapped = make_shared_nothrow<NDTensorBufferNDKImpl>(nnTensor, tensorDesc, std::move(blob.owner));
    if (wrapped == nullptr) {
        HIAI_NDK_NNTensor_Destroy(&nnTensor);
        return nullptr;
    }
    static std::atomic<bool> loggedOnce{false};
    if (fromIonFallback || !loggedOnce.exchange(true, std::memory_order_relaxed)) {
        CANN_LLM_LOGI("tensor.blob_dmabuf: backed '%s' (%zu bytes) via Graphics BLOB DMA-BUF (fallback=%d)",
                      tensorDesc.tensorName.c_str(), tensorBytes, fromIonFallback ? 1 : 0);
    }
    return wrapped;
}

} // namespace

void SetBlobDmaBufAllocatorForTest(BlobDmaBufAllocFn fn)
{
    std::lock_guard<std::mutex> lk(gBlobHookMtx);
    gBlobHookFn = std::move(fn);
}

bool IsBlobDmaBufBacked(const std::shared_ptr<INDTensorBuffer>& tensor)
{
    auto impl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(tensor);
    return impl != nullptr && impl->IsBlobBacked();
}

std::shared_ptr<INDTensorBuffer> CreateAliasedNDTensorBuffer(const NDTensorDesc& viewDesc,
                                                             const std::shared_ptr<INDTensorBuffer>& backing,
                                                             size_t offset)
{
    auto backingImpl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(backing);
    if (backingImpl == nullptr) {
        return nullptr;
    }
    const size_t viewBytes = ComputeTensorByteSize(viewDesc);
    const size_t backingBytes = backingImpl->GetSize();
    if (viewBytes == 0u || offset > backingBytes || viewBytes > backingBytes - offset) {
        return nullptr;
    }
    const int backingFd = backingImpl->GetResidentFd();
    if (backingFd < 0) {
        return nullptr;
    }
    auto nnTensorDesc = Convert2NNTensorDesc(viewDesc);
    if (nnTensorDesc == nullptr) {
        return nullptr;
    }
    NN_Tensor* nnTensor = CreateNNTensorWithFdCompat(viewDesc, nnTensorDesc.get(), backingFd, viewBytes, offset);
    if (nnTensor == nullptr) {
        return nullptr;
    }
    size_t actualSize = 0u;
    if (HIAI_NDK_NNTensor_GetSize(nnTensor, &actualSize) != SUCCESS || actualSize != viewBytes ||
        HIAI_NDK_NNTensor_GetDataBuffer(nnTensor) == nullptr) {
        HIAI_NDK_NNTensor_Destroy(&nnTensor);
        return nullptr;
    }
    auto wrapped = make_shared_nothrow<NDTensorBufferNDKImpl>(
        nnTensor, viewDesc, std::static_pointer_cast<void>(backing), backingImpl->IsBlobBacked(),
        backingImpl->BackingIdentity());
    if (wrapped == nullptr) {
        HIAI_NDK_NNTensor_Destroy(&nnTensor);
        return nullptr;
    }
    return wrapped;
}

bool TensorsShareBacking(const std::shared_ptr<INDTensorBuffer>& a, const std::shared_ptr<INDTensorBuffer>& b)
{
    if (a == nullptr || b == nullptr) {
        return false;
    }
    if (a.get() == b.get()) {
        return true;
    }
    auto implA = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(a);
    auto implB = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(b);
    if (implA != nullptr && implB != nullptr) {
        if (implA->BackingIdentity() == implB->BackingIdentity()) {
            return true;
        }
        const int fdA = implA->GetResidentFd();
        const int fdB = implB->GetResidentFd();
        if (fdA >= 0 && fdA == fdB) {
            return true;
        }
        void* dataA = implA->PeekData();
        void* dataB = implB->PeekData();
        return dataA != nullptr && dataA == dataB;
    }
    void* dataA = a->GetData();
    void* dataB = b->GetData();
    return dataA != nullptr && dataA == dataB;
}

#ifdef __OHOS__
namespace {
// Large native views map the prefix through (offset + bytes). Bound the
// accumulated translation tables as well as physical allocation pressure.
uint64_t WeightMemoryKiB(const char* path, const char* key)
{
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.compare(0, std::strlen(key), key) == 0) {
            return std::strtoull(line.c_str() + std::strlen(key), nullptr, 10);
        }
    }
    return 0;
}

bool WeightBudget(size_t allocation, size_t mapping)
{
    const uint64_t available = WeightMemoryKiB("/proc/meminfo", "MemAvailable:");
    const uint64_t freePages = WeightMemoryKiB("/proc/meminfo", "MemFree:");
    const uint64_t cached = WeightMemoryKiB("/proc/meminfo", "DmaHeapTotalCache:");
    const uint64_t tables = WeightMemoryKiB("/proc/self/status", "VmPTE:");
    const uint64_t vm = WeightMemoryKiB("/proc/self/status", "VmSize:");
    const auto need = (allocation + 1023) / 1024;
    const auto mapped = (mapping + 1023) / 1024;
    // Linux/OHOS keeps MemFree low (<1.5 GiB) whenever file page cache (e.g. after downloading a
    // 41 GB model) or DmaHeapTotalCache (e.g. after unloading another large model) holds free RAM.
    // Guard physical memory pressure using MemAvailable (which accounts for reclaimable cache and
    // DMA-Heap cache), falling back to MemFree + DmaHeapTotalCache only if MemAvailable is absent.
    const bool physicalTight = (available > 0)
        ? (available < need + 3u * 1024 * 1024)
        : (freePages + cached < need + 1536u * 1024);
    if (physicalTight ||
        !tables || !vm || tables + mapped / 512 > 512u * 1024 || vm + mapped > 244u * 1024 * 1024) {
        CANN_LLM_LOGE("weight input: memory limit, available=%llu free=%llu dma_cache=%llu need=%llu tables=%llu virtual=%llu KiB",
                      static_cast<unsigned long long>(available), static_cast<unsigned long long>(freePages),
                      static_cast<unsigned long long>(cached), static_cast<unsigned long long>(need),
                      static_cast<unsigned long long>(tables), static_cast<unsigned long long>(vm));
        return false;
    }
    return true;
}
} // namespace

// An immutable GE Data input. The descriptor is supplied by the OMC, including
// the two pre-existing Mega Verify delta ports. Never use the BLOB allocator.
std::shared_ptr<INDTensorBuffer> LoadWeightInput(const NDTensorDesc& desc, const std::string& dir)
{
    const auto& name = desc.tensorName;
    const size_t bytes = ComputeTensorByteSize(desc);
    if (dir.empty() || desc.dataType != DataType::UINT8 || !bytes || bytes > INT32_MAX) {
        return nullptr;
    }
    if (name.rfind("q4w_s", 0) == 0) {
        uint64_t fields[3] = {};
        const auto end = name.data() + name.size();
        auto* next = name.data() + 5;
        for (size_t i = 0; i < 3; ++i) {
            const auto result = std::from_chars(next, end, fields[i]);
            if (result.ec != std::errc{} || (i == 2 ? result.ptr != end : (result.ptr == end || *result.ptr != '_'))) {
                return nullptr;
            }
            next = result.ptr + (i != 2);
        }
        const auto length = fields[1];
        const auto inside = fields[2];
        if (length > INT32_MAX || length % 512 || inside % 512 || inside > length || bytes > length - inside) {
            return nullptr;
        }
        auto ownerDesc = desc;
        ownerDesc.tensorName = "q4w_b" + std::to_string(fields[0]);
        ownerDesc.dims = {1, 1, static_cast<int32_t>(length / 512), 512};
        auto owner = LoadWeightInput(ownerDesc, dir);
        if (!owner) {
            return nullptr;
        }
        using ViewKey = std::tuple<const void*, size_t, size_t>;
        static std::map<ViewKey, std::weak_ptr<INDTensorBuffer>> views;
        static std::mutex viewsMutex;
        const ViewKey key{owner.get(), inside, bytes};
        std::lock_guard<std::mutex> guard(viewsMutex);
        for (auto i = views.begin(); i != views.end();) {
            i = i->second.expired() ? views.erase(i) : std::next(i);
        }
        if (auto shared = views[key].lock()) {
            return shared;
        }
        if (!WeightBudget(0, inside + bytes)) {
            return nullptr;
        }
        auto backing = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(owner);
        auto native = Convert2NNTensorDesc(desc);
        if (!backing || !native) {
            return nullptr;
        }
        // NNRT interprets size as the end of the view, not its byte count.
        auto* raw = CreateNNTensorWithFdCompat(desc, native.get(), backing->GetResidentFd(), inside + bytes, inside);
        if (!raw) {
            return nullptr;
        }
        auto view = make_shared_nothrow<NDTensorBufferNDKImpl>(raw, desc, owner, false, backing->BackingIdentity());
        if (!view) {
            HIAI_NDK_NNTensor_Destroy(&raw);
            return nullptr;
        }
        if (view->GetSize() != bytes) {
            return nullptr;
        }
        view->SetCacheStatus(4u);
        views[key] = view;
        return view;
    }
    std::string path;
    uint64_t offset = 0;
    if (name.rfind("q4w_b", 0) == 0) {
        const auto end = name.data() + name.size();
        const auto result = std::from_chars(name.data() + 5, end, offset);
        if (result.ec != std::errc{} || result.ptr != end || offset % 512 != 0) {
            return nullptr;
        }
        path = dir + "/weight_0.weight";
    } else if (name.rfind("q4w_p", 0) == 0 && name.size() == 69 &&
               name.find_first_not_of("0123456789abcdef", 5) == std::string::npos) {
        path = dir + "/SubGraph_" + name.substr(5) + ".weight";
    } else if (name == "w8" || name == "w9") {
        path = dir + (name == "w8" ? "/../mega_delta_hi.bin" : "/../mega_delta_lo.bin");
    } else {
        return nullptr;
    }
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd == -1) {
        CANN_LLM_LOGE("weight input: cannot open %s", path.c_str());
        return nullptr;
    }
    struct CloseFd {
        int fd;
        ~CloseFd() { close(fd); }
    } owner{fd};
    struct stat st {};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 || offset > static_cast<uint64_t>(st.st_size) ||
        bytes > static_cast<uint64_t>(st.st_size) - offset ||
        (name.rfind("q4w_b", 0) != 0 && bytes != static_cast<size_t>(st.st_size))) {
        return nullptr;
    }
    // Executor input slots own the tensors. Sharing never extends their lifetime.
    using Key = std::tuple<dev_t, ino_t, time_t, long, uint64_t, size_t>;
    struct Slot {
        std::mutex mu;
        std::map<Key, std::weak_ptr<INDTensorBuffer>> entries;
    };
    static Slot slots[32];
    auto& slot = slots[std::hash<std::string>{}(name) % 32];
    auto& cache = slot.entries;
    const Key key{st.st_dev, st.st_ino, st.st_mtim.tv_sec, st.st_mtim.tv_nsec, offset, bytes};
    std::lock_guard<std::mutex> lock(slot.mu);
    for (auto i = cache.begin(); i != cache.end();) {
        i = i->second.expired() ? cache.erase(i) : std::next(i);
    }
    if (auto shared = cache[key].lock()) {
        CANN_LLM_LOGI("weight input: shared %s %zu", name.c_str(), bytes);
        return shared;
    }
    const auto create = reinterpret_cast<decltype(OH_NNTensor_CreateWithSize)*>(
        NDKProxy::GetSymbol("OH_NNTensor_CreateWithSize"));
    auto native = Convert2NNTensorDesc(desc);
    const auto device = HIAI_NDK_GetDeviceID();
    if (!create || !native || !device) {
        return nullptr;
    }
    // Serialize the budget check and native allocation even when bank IO overlaps.
    static std::mutex allocation;
    std::unique_lock<std::mutex> reserve(allocation);
    if (!WeightBudget(bytes, bytes)) {
        return nullptr;
    }
    auto* raw = create(device, native.get(), bytes);
    reserve.unlock();
    if (!raw) {
        return nullptr;
    }
    auto tensor = make_shared_nothrow<NDTensorBufferNDKImpl>(raw, desc);
    if (!tensor) {
        HIAI_NDK_NNTensor_Destroy(&raw);
        return nullptr;
    }
    auto* dst = static_cast<uint8_t*>(tensor->GetData());
    if (!dst || tensor->GetSize() != bytes) {
        return nullptr;
    }
    // The allocation is serialized. Read independent ranges into disjoint
    // addresses and bound the file cache before accepting another allocation.
    const auto fill = [fd, offset, dst](size_t first, size_t end) {
        size_t advised = first;
        for (size_t pos = first; pos < end;) {
            const auto n = pread(fd, dst + pos, std::min<size_t>(end - pos, 8u << 20), offset + pos);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
            pos += static_cast<size_t>(n);
            if (pos - advised >= (64u << 20) || pos == end) {
                static_cast<void>(posix_fadvise(fd, offset + advised, pos - advised, POSIX_FADV_DONTNEED));
                advised = pos;
                if (!WeightBudget(0, 0)) {
                    return false;
                }
            }
        }
#if defined(__aarch64__)
        uint64_t ctr = 0;
        asm volatile("mrs %0, ctr_el0" : "=r"(ctr));
        const size_t stride = 4u << ((ctr >> 16) & 15u);
        for (size_t pos = first; pos < end; pos += stride) {
            asm volatile("dc cvac, %0" ::"r"(dst + pos) : "memory");
        }
        asm volatile("dsb sy" ::: "memory");
#endif
        return true;
    };
    const size_t step = ((bytes + 3) / 4 + 4095) & ~size_t(4095);
    std::vector<std::future<bool>> jobs;
    for (size_t i = step; i < bytes; i += step) {
        jobs.push_back(std::async(std::launch::async, fill, i, std::min(i + step, bytes)));
    }
    bool complete = fill(0, std::min(step, bytes));
    for (auto& job : jobs) {
        complete &= job.get();
    }
    if (!complete) {
        return nullptr;
    }
#if defined(__aarch64__)
    tensor->SetCacheStatus(4u);
#endif
    cache[key] = tensor;
    CANN_LLM_LOGI("weight input: loaded %s %zu", name.c_str(), bytes);
    return tensor;
}
#endif

std::shared_ptr<INDTensorBuffer> CreateNDTensorBufferFromNDK(const NDTensorDesc& tensorDesc)
{
    auto nnTensorDesc = Convert2NNTensorDesc(tensorDesc);
    if ((nnTensorDesc) == nullptr) {
        CANN_LLM_LOGE("nnTensorDescnull, return FAIL.");
        return nullptr;
    }

    const size_t tensorBytes = ComputeTensorByteSize(tensorDesc);
    const BlobPolicy policy = ResolveBlobPolicy();
    const bool aboveThreshold = tensorBytes >= kDefaultBlobThresholdBytes;
    const bool eligibleProactive = (policy == BlobPolicy::Force &&
                                    (aboveThreshold || IsKvOrDraftCacheName(tensorDesc.tensorName))) ||
                                   (policy == BlobPolicy::Auto && aboveThreshold);

    if (eligibleProactive) {
        if (auto blobTensor = TryCreateBlobBackedTensor(tensorDesc, nnTensorDesc.get(), tensorBytes, false);
            blobTensor != nullptr) {
            return blobTensor;
        }
    }

    NN_Tensor* nnTensor = HIAI_NDK_NNTensor_Create(nnTensorDesc.get());
    if ((nnTensor) == nullptr) {
        if (policy != BlobPolicy::Disabled && tensorBytes > 0u) {
            if (auto blobTensor = TryCreateBlobBackedTensor(tensorDesc, nnTensorDesc.get(), tensorBytes, true);
                blobTensor != nullptr) {
                return blobTensor;
            }
        }
        CANN_LLM_LOGE("nnTensornull, return FAIL.");
        return nullptr;
    }

    return make_shared_nothrow<NDTensorBufferNDKImpl>(nnTensor, tensorDesc);
}

std::shared_ptr<INDTensorBuffer> CreateNDTensorBufferFromNDK(const NDTensorDesc& tensorDesc, const void* data,
                                                             size_t dataSize)
{
    auto nnTensorDesc = Convert2NNTensorDesc(tensorDesc);
    if ((nnTensorDesc) == nullptr) {
        CANN_LLM_LOGE("nnTensorDescnull, return FAIL.");
        return nullptr;
    }

    NN_Tensor* nnTensor = HIAI_NDK_NNTensor_Create(nnTensorDesc.get());
    if ((nnTensor) == nullptr) {
        CANN_LLM_LOGE("nnTensornull, return FAIL.");
        return nullptr;
    }

    size_t tensorSize = 0;
    Status status = HIAI_NDK_NNTensor_GetSize(nnTensor, &tensorSize);
    if (status != SUCCESS || tensorSize != dataSize) {
        CANN_LLM_LOGE("mismatch buffer size.");
        HIAI_NDK_NNTensor_Destroy(&nnTensor);
        return nullptr;
    }
    void* tensorData = HIAI_NDK_NNTensor_GetDataBuffer(nnTensor);
    if (memcpy_s(tensorData, tensorSize, data, tensorSize) != 0) {
        CANN_LLM_LOGE("memcpy buffer failed.");
        HIAI_NDK_NNTensor_Destroy(&nnTensor);
        return nullptr;
    }

    return make_shared_nothrow<NDTensorBufferNDKImpl>(nnTensor, tensorDesc);
}

std::shared_ptr<INDTensorBuffer> CreateNDTensorBufferFromNDK(const NDTensorDesc& tensorDesc, const NativeHandle& handle)
{
    auto nnTensorDesc = Convert2NNTensorDesc(tensorDesc);
    if ((nnTensorDesc) == nullptr) {
        CANN_LLM_LOGE("nnTensorDescnull, return FAIL.");
        return nullptr;
    }

    if (!(handle.size > 0 && handle.offset >= 0)) {
        CANN_LLM_LOGE("%s is false, return %s.", "handle.size > 0 && handle.offset >= 0", "nullptr");
        return nullptr;
    }
    size_t size = handle.size;
    size_t offset = handle.offset;
    NN_Tensor* nnTensor = CreateNNTensorWithFdCompat(tensorDesc, nnTensorDesc.get(), handle.fd, size, offset);
    if ((nnTensor) == nullptr) {
        CANN_LLM_LOGE("nnTensornull, return FAIL.");
        return nullptr;
    }

    return make_shared_nothrow<NDTensorBufferNDKImpl>(nnTensor, tensorDesc);
}

bool QueryNativeTensorDesc(const std::shared_ptr<INDTensorBuffer>& tensor, NDTensorDesc* out)
{
    if (!tensor || !out) {
        return false;
    }
    *out = tensor->GetTensorDesc();
    auto impl = std::dynamic_pointer_cast<NDTensorBufferNDKImpl>(tensor);
    if (!impl || impl->GetNNTensor() == nullptr) {
        return false;
    }
    using FnGetTensorDesc = NN_TensorDesc* (*)(const NN_Tensor*);
    static FnGetTensorDesc getTensorDescFn = reinterpret_cast<FnGetTensorDesc>(
        NDKProxy::GetSymbol("OH_NNTensor_GetTensorDesc"));
    if (getTensorDescFn == nullptr) {
        return false;
    }
    const NN_TensorDesc* nativeDesc = getTensorDescFn(impl->GetNNTensor());
    if (nativeDesc == nullptr) {
        return false;
    }
    int32_t* shape = nullptr;
    size_t shapeLen = 0u;
    OH_NN_DataType dataType = OH_NN_UNKNOWN;
    OH_NN_Format format = OH_NN_FORMAT_NONE;
    if (HIAI_NDK_NNTensorDesc_GetShape(nativeDesc, &shape, &shapeLen) != SUCCESS ||
        HIAI_NDK_NNTensorDesc_GetDataType(nativeDesc, &dataType) != SUCCESS ||
        HIAI_NDK_NNTensorDesc_GetFormat(nativeDesc, &format) != SUCCESS) {
        return false;
    }
    out->dims.clear();
    out->dims.reserve(shapeLen);
    for (size_t i = 0u; i < shapeLen; ++i) {
        out->dims.push_back(shape[i]);
    }
    out->dataType = static_cast<DataType>(HIAIAlign::ConvertNNDataTypeToHIAI(dataType));
    out->format = static_cast<Format>(HIAIAlign::ConvertNNFormatToHIAI(format));
    return true;
}
} // namespace hiai
