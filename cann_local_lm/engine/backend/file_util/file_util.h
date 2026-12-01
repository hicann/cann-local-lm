/**
 * Copyright 2019-2022 Huawei Technologies Co., Ltd
 */
#ifndef FRAMEWORK_UTIL_FILE_UTIL_H
#define FRAMEWORK_UTIL_FILE_UTIL_H
#include <cstdio>
#include <memory>
#include <string>
#include <climits>

#include "base_buffer.h"
#include "types.h"
#include "infra/log.h"
#include "infra/assertion.h"
namespace hiai {
// 以下常量当前引擎零调用（CANNKit 上游移植 API surface，保留待复用）
const int32_t DOMI_MAX_PATH_LEN = 256;
class FileUtil {
public:
    // 当前引擎零调用（CANNKit 上游移植 API surface，保留待复用）
    static Status RealpathUtil(const std::string& path, std::string& resolvedPath);

    static long GetFileSize(const std::string& filePath);

    // 实链通路：built_model_ndk_impl.cpp(图文件加载) / customdata_util.cpp(自定义数据)
    static std::shared_ptr<BaseBuffer> LoadToBuffer(const std::string& filePath);
    static std::shared_ptr<BaseBuffer> LoadToBuffer(const std::string& filePath, uint64_t size);

    // 当前引擎零调用（CANNKit 上游移植 API surface，保留待复用）
    static Status LoadAsUint8(const std::string filePath, uint64_t& size, uint8_t*& buffer);

    static Status LoadAsUint8ByOffsetAndSize(const std::string& filePath, const uint64_t offset, const uint64_t size,
                                             uint8_t*& data);

    static Status CheckFilePath(std::string& resolvedPathStr);
    // 以下两成员当前引擎零调用（CANNKit 上游移植 API surface，保留待复用）
    static Status WriteBufferToFile(const void* data, uint32_t size, const char* file);
    static Status CreateEmptyFile(const char* file);

private:
    static FILE* OpenFile(const std::string filePath, const std::string mode);
    static void CloseFile(FILE* fp)
    {
        if (fp == nullptr) {
            return;
        }
        fclose(fp);
    }
    static long GetFileSize(FILE* fp);
};
} // namespace hiai

#endif
