// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
 */
#include "file_util.h"
#include <cerrno>
#include <cstdlib>
#include "infra/assertion.h"
#include "infra/securestl.h"
#include "file_util_impl.h"

using namespace std;

namespace hiai {

// 当前引擎零调用（CANNKit 上游移植 API surface，保留待复用）
Status FileUtil::RealpathUtil(const std::string& path, std::string& resolvedPath)
{
    char resolvedInputPath[PATH_MAX] = {0x00};
    if (realpath(path.c_str(), resolvedInputPath) == nullptr) {
        CANN_LLM_LOGE("get file realpath error %d", errno);
        return hiai::FAILURE;
    }

    resolvedPath = std::string(resolvedInputPath);
    return hiai::SUCCESS;
}

long FileUtil::GetFileSize(const std::string& filePath)
{
    long fileSize = 0;

    FILE* fp = OpenFile(filePath, "rb");
    fileSize = GetFileSize(fp);
    CloseFile(fp);

    return fileSize;
}

std::shared_ptr<BaseBuffer> FileUtil::LoadToBuffer(const std::string& filePath)
{
    std::shared_ptr<BaseBuffer> buffer = make_shared_nothrow<BaseBuffer>();
    if ((buffer) == nullptr) {
        CANN_LLM_LOGE("buffernull, return FAIL.");
        return nullptr;
    }
    if (const hiai::Status callStatus = FileUtilImpl::LoadFileToBuffer(filePath, buffer); callStatus != hiai::SUCCESS) {
        return nullptr;
    }
    return buffer;
}

std::shared_ptr<BaseBuffer> FileUtil::LoadToBuffer(const std::string& filePath, uint64_t size)
{
    std::shared_ptr<BaseBuffer> buffer = make_shared_nothrow<BaseBuffer>();
    if ((buffer) == nullptr) {
        CANN_LLM_LOGE("buffernull, return FAIL.");
        return nullptr;
    }
    if (const hiai::Status callStatus = FileUtilImpl::LoadFileToBuffer(filePath, buffer, size);
        callStatus != hiai::SUCCESS) {
        return nullptr;
    }
    return buffer;
}

// 当前引擎零调用（CANNKit 上游移植 API surface，保留待复用）
Status FileUtil::LoadAsUint8(const std::string filePath, uint64_t& size, uint8_t*& buffer)
{
    if (const hiai::Status callStatus = FileUtilImpl::LoadFileAsUint8(filePath, buffer, size);
        callStatus != hiai::SUCCESS) {
        return callStatus;
    }
    return hiai::SUCCESS;
}

Status FileUtil::LoadAsUint8ByOffsetAndSize(const std::string& filePath, const uint64_t offset, const uint64_t size,
                                            uint8_t*& data)
{
    if (const hiai::Status callStatus = FileUtilImpl::LoadFileAsUint8ByOffsetAndSize(filePath, data, offset, size);
        callStatus != hiai::SUCCESS) {
        return callStatus;
    }
    return hiai::SUCCESS;
}
Status FileUtil::CheckFilePath(std::string& resolvedPathStr)
{
    if (resolvedPathStr.empty()) {
        CANN_LLM_LOGE("resolvedPath is empty!");
        return FAILURE;
    }

    std::string dirName = "";
    std::string outputFileName = "";

    size_t lastSplitIndex = resolvedPathStr.find_last_of("/\\");
    if (lastSplitIndex == std::string::npos) {
        dirName = "./";
        outputFileName = resolvedPathStr;
    } else {
        dirName = resolvedPathStr.substr(0, lastSplitIndex + 1);
        outputFileName = resolvedPathStr.substr(lastSplitIndex + 1);
    }

    if (outputFileName.empty()) {
        CANN_LLM_LOGE("outputFileName is empty!");
        return FAILURE;
    }

    char resolvedOutputPath[PATH_MAX + 1] = {0x00};
    if (realpath(dirName.c_str(), resolvedOutputPath) == nullptr) {
        CANN_LLM_LOGE("invalid output file path: %s", dirName.c_str());
        return FAILURE;
    }
    resolvedPathStr = std::string(resolvedOutputPath) + "/" + outputFileName;
    return SUCCESS;
}

Status FileUtil::WriteBufferToFile(const void* data, uint32_t size, const char* file)
{
    if ((file) == nullptr) {
        CANN_LLM_LOGE("filenull, return FAIL.");
        return hiai::FAILURE;
    }
    if ((data) == nullptr) {
        CANN_LLM_LOGE("datanull, return FAIL.");
        return hiai::FAILURE;
    }
    std::string resolvedPathStr = file;
    if (const hiai::Status callStatus = CheckFilePath(resolvedPathStr); callStatus != hiai::SUCCESS) {
        return callStatus;
    }
    FILE* fp = fopen(resolvedPathStr.c_str(), "ab");
    if (fp == nullptr) {
        CANN_LLM_LOGE("open model fail, because not found file path");
        return FAILURE;
    }

    uint32_t writeSize = static_cast<uint32_t>(fwrite(data, 1, size, fp));
    if (writeSize != size) {
        fclose(fp);
        CANN_LLM_LOGE("WriteBufferToFile ERROR: writeSize(%u) != size(%u)", writeSize, size);
        return FAILURE;
    }

    fclose(fp);
    return SUCCESS;
}

Status FileUtil::CreateEmptyFile(const char* file)
{
    if ((file) == nullptr) {
        CANN_LLM_LOGE("filenull, return FAIL.");
        return hiai::FAILURE;
    }
    std::string resolvedPathStr = file;
    if (const hiai::Status callStatus = CheckFilePath(resolvedPathStr); callStatus != hiai::SUCCESS) {
        return callStatus;
    }
    FILE* fp = fopen(resolvedPathStr.c_str(), "wb");
    if (fp == nullptr) {
        CANN_LLM_LOGE("open model fail, because not found file path");
        return FAILURE;
    }

    fclose(fp);
    return SUCCESS;
}

FILE* FileUtil::OpenFile(const std::string filePath, const std::string mode)
{
    if (filePath.empty()) {
        CANN_LLM_LOGE("filePath is null.");
        return nullptr;
    }

    if (!(filePath.size() < PATH_MAX)) {
        CANN_LLM_LOGE("%s is false, return %s.", "filePath.size() < PATH_MAX", "nullptr");
        return nullptr;
    }
    char pathTemp[PATH_MAX + 1] = {0x00};
    if (realpath(filePath.c_str(), pathTemp) == nullptr) {
        CANN_LLM_LOGE("filePath: %s is invalid.", filePath.c_str());
        return nullptr;
    }

    return fopen(pathTemp, mode.c_str());
}

long FileUtil::GetFileSize(FILE* fp)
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

} // namespace hiai
