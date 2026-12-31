// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025-2025 All rights reserved.
 * Description: img file util
 */

#include "file_util_impl.h"
#include <climits>
#include <fstream>
#include <vector>
#include <iomanip>
#include <unistd.h>
#include <fcntl.h>

#include "infra/assertion.h"
#include "infra/log.h"

static int64_t MAX_SUPPORTED_FILE_SIZE = 0x1C0000000ULL; // 7GB

namespace hiai {
namespace {
Status LoadToBufferBySize(FILE* fp, uint64_t size, std::shared_ptr<BaseBuffer>& buffer)
{
    if ((buffer) == nullptr) {
        CANN_LLM_LOGE("buffernull, return FAIL.");
        return hiai::FAILURE;
    }
    uint8_t* data = new (std::nothrow) uint8_t[size];
    if ((data) == nullptr) {
        CANN_LLM_LOGE("datanull, return FAIL.");
        return hiai::FAILURE;
    }
    buffer->SetData(data, size, true);
    uint64_t readSize = fread(buffer->MutableData(), sizeof(uint8_t), size, fp);
    if (!(readSize == size)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "readSize == size");
        return hiai::FAILURE;
    }
    return hiai::SUCCESS;
}

long GetFileSize(FILE* fp)
{
    if (fp == nullptr) {
        return -1;
    }

    if (fseek(fp, 0, SEEK_END) != 0) {
        CANN_LLM_LOGE("fseek SEEK_END error.");
        return -1;
    }

    long fileSize = ftell(fp);
    if (fileSize <= 0) {
        CANN_LLM_LOGE("ftell failed.");
    }

    if (fseek(fp, 0, SEEK_SET) != 0) {
        CANN_LLM_LOGW("fseek SEEK_SET error.");
    }
    return fileSize;
}

FILE* OpenFile(const std::string& fileName, const std::string& mode)
{
    if (!(!fileName.empty())) {
        CANN_LLM_LOGE("%s is false, return %s.", "!fileName.empty()", "nullptr");
        return nullptr;
    }
    if (!(fileName.size() < PATH_MAX)) {
        CANN_LLM_LOGE("%s is false, return %s.", "fileName.size() < PATH_MAX", "nullptr");
        return nullptr;
    }
    char pathTemp[PATH_MAX + 1] = {0x00};
    if (realpath(fileName.c_str(), pathTemp) == nullptr) {
        CANN_LLM_LOGE("fileName: %s is invalid.", fileName.c_str());
        return nullptr;
    }
    return fopen(pathTemp, mode.c_str());
}
} // namespace

Status FileUtilImpl::LoadFileToBuffer(const std::string& fileName, std::shared_ptr<BaseBuffer>& buffer)
{
    if (!(!fileName.empty())) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "!fileName.empty()");
        return hiai::FAILURE;
    }
    if ((buffer) == nullptr) {
        CANN_LLM_LOGE("buffernull, return FAIL.");
        return hiai::FAILURE;
    }
    std::unique_ptr<FILE, std::function<void(FILE*)>> fp(OpenFile(fileName, "rb"), [](FILE* p) { fclose(p); });
    if ((fp) == nullptr) {
        CANN_LLM_LOGE("fpnull, return FAIL.");
        return hiai::FAILURE;
    }
    long fileSize = GetFileSize(fp.get());
    if (!(fileSize > 0)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "fileSize > 0");
        return hiai::FAILURE;
    }
    if (!(fileSize <= MAX_SUPPORTED_FILE_SIZE)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "fileSize <= MAX_SUPPORTED_FILE_SIZE");
        return hiai::FAILURE;
    }
    if (const hiai::Status callStatus = LoadToBufferBySize(fp.get(), static_cast<uint64_t>(fileSize), buffer);
        callStatus != hiai::SUCCESS) {
        return callStatus;
    }
#if defined(__linux__) || defined(__OHOS__)
    const int fd = ::fileno(fp.get());
    if (fd >= 0) {
        static_cast<void>(::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED));
    }
#endif
    return hiai::SUCCESS;
}

Status FileUtilImpl::LoadFileToBuffer(const std::string& fileName, std::shared_ptr<BaseBuffer>& buffer,
                                      const uint64_t size)
{
    if (!(!fileName.empty())) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "!fileName.empty()");
        return hiai::FAILURE;
    }
    if (!(size > 0)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "size > 0");
        return hiai::FAILURE;
    }
    if ((buffer) == nullptr) {
        CANN_LLM_LOGE("buffernull, return FAIL.");
        return hiai::FAILURE;
    }
    std::unique_ptr<FILE, std::function<void(FILE*)>> fp(OpenFile(fileName, "rb"), [](FILE* p) { fclose(p); });
    if ((fp) == nullptr) {
        CANN_LLM_LOGE("fpnull, return FAIL.");
        return hiai::FAILURE;
    }
    long fileSize = GetFileSize(fp.get());
    if (!(size <= static_cast<uint64_t>(fileSize))) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "size <= static_cast<uint64_t>(fileSize)");
        return hiai::FAILURE;
    }
    if (const hiai::Status callStatus = LoadToBufferBySize(fp.get(), size, buffer); callStatus != hiai::SUCCESS) {
        return callStatus;
    }
    return hiai::SUCCESS;
}

Status FileUtilImpl::LoadFileAsUint8(const std::string& fileName, uint8_t*& data, uint64_t& size)
{
    if (!(!fileName.empty())) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "!fileName.empty()");
        return hiai::FAILURE;
    }
    std::unique_ptr<FILE, std::function<void(FILE*)>> fp(OpenFile(fileName, "rb"), [](FILE* p) { fclose(p); });
    if ((fp) == nullptr) {
        CANN_LLM_LOGE("fpnull, return FAIL.");
        return hiai::FAILURE;
    }
    if ((fp.get()) == nullptr) {
        CANN_LLM_LOGE("fp.get()null, return FAIL.");
        return hiai::FAILURE;
    }
    long fileSize = GetFileSize(fp.get());
    if (!(fileSize > 0 && fileSize <= MAX_SUPPORTED_FILE_SIZE)) {
        CANN_LLM_LOGE("%s is false, return FAIL.", "fileSize > 0 && fileSize <= MAX_SUPPORTED_FILE_SIZE");
        return hiai::FAILURE;
    }
    size = static_cast<uint64_t>(fileSize);

    // 若传入空指针，在函数内部分配资源
    if (data == nullptr) {
        data = new (std::nothrow) uint8_t[size];
        if ((data) == nullptr) {
            CANN_LLM_LOGE("datanull, return FAIL.");
            return hiai::FAILURE;
        }
        uint64_t readSize = fread(data, sizeof(uint8_t), size, fp.get());
        if (readSize != size) {
            delete[] data;
            data = nullptr;
            return hiai::FAILURE;
        }
    } else {
        // 若传入的不是空指针，外部需要保证指针分配的长度不会出现内存越界
        uint64_t readSize = fread(data, sizeof(uint8_t), size, fp.get());
        if (!(readSize == size)) {
            CANN_LLM_LOGE("%s is false, return FAIL.", "readSize == size");
            return hiai::FAILURE;
        }
    }
    return hiai::SUCCESS;
}

Status FileUtilImpl::LoadFileAsUint8ByOffsetAndSize(const std::string& fileName, uint8_t*& data, const uint64_t offset,
                                                    const uint64_t size)
{
    if (fileName.empty() || size == 0) {
        CANN_LLM_LOGE("invalid file name or requested size");
        return hiai::FAILURE;
    }
    std::unique_ptr<FILE, std::function<void(FILE*)>> fp(OpenFile(fileName, "rb"), [](FILE* p) { fclose(p); });
    if (!fp) {
        CANN_LLM_LOGE("cannot open %s", fileName.c_str());
        return hiai::FAILURE;
    }
    const long fileSize = GetFileSize(fp.get());
    if (fileSize <= 0 || offset > static_cast<uint64_t>(fileSize) || size > static_cast<uint64_t>(fileSize) - offset) {
        CANN_LLM_LOGE("file size does not cover requested range");
        return hiai::FAILURE;
    }
    if (fseek(fp.get(), static_cast<long>(offset), SEEK_SET) != 0) {
        CANN_LLM_LOGE("cannot seek to requested offset");
        return hiai::FAILURE;
    }
    const bool allocate = data == nullptr;
    if (allocate) {
        data = new (std::nothrow) uint8_t[size];
        if (!data) {
            return hiai::FAILURE;
        }
    }
    if (fread(data, sizeof(uint8_t), size, fp.get()) == size) {
        return hiai::SUCCESS;
    }
    if (allocate) {
        delete[] data;
        data = nullptr;
    }
    CANN_LLM_LOGE("file read returned fewer bytes than requested");
    return hiai::FAILURE;
}
} // namespace hiai
