/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <cstdint>
#include <vector>

#include <acl/acl_rt.h>

/// Test-only control interface for the CANN stub.
/// Include this header only from test files, never from production code.
namespace cann_stub {

/// Reset all stub state. Call from GTest SetUp().
void Reset();

/// Returns true if aclInit has been called without a subsequent aclFinalize.
bool IsInitialized();

/// Returns the device ID passed to the most recent aclrtSetDevice call,
/// or -1 if aclrtSetDevice has not been called (or aclrtResetDevice was called).
int32_t CurrentDevice();

/// Returns the number of streams currently alive (created but not yet destroyed).
size_t LiveStreamCount();

/// Returns the number of device memory allocations currently alive.
size_t LiveAllocCount();

/// Injects a one-shot error: the next ACL API call returns err instead of
/// ACL_SUCCESS. The error is consumed after one use. Pass ACL_SUCCESS to
/// cancel a previously set injection.
void SetNextError(aclError err);

/// Inject an error into the next stream or device synchronization only.
void SetNextSyncError(aclError err);

struct SyncCalls {
  std::vector<aclrtStream> streams;
  std::vector<aclrtContext> stream_contexts;
  std::vector<aclrtContext> device_contexts;
};
SyncCalls GetSyncCalls();

/// Returns a snapshot of the sizes of all currently live device allocations.
std::vector<size_t> LiveAllocSizes();

/// ---- aclmdl* / 数据缓冲区桩（deployable runner 的 OM1 执行路径）----
/// aclmdlGetOutputSizeByIndex / aclmdlGetInputSizeByIndex 的返回值（默认 1024 字节）。
void SetModelIoSize(size_t bytes);
/// 注入 aclmdlExecuteAsync 的返回值（持续生效，传 ACL_SUCCESS 恢复）。
void SetExecuteStatus(aclError err);
/// aclmdlExecuteAsync 被调用的次数。
size_t ExecuteCount();

// 直通执行：aclmdlExecuteAsync 把第 0 个输入 buffer 原样拷到第 0 个输出 buffer（默认关闭），
// 使 "NPU 段 -> CPU 段" 混合图的端到端测试可以断言确定的数值结果。
void SetExecutePassthrough(bool enabled);

// 线程本地 context 控制：模拟宿主在当前线程 / 其他线程持有的 context（nullptr 表示该线程没有 context）。
void SetCurrentThreadContext(aclrtContext context);
// 最近一次 aclmdlExecuteAsync 调用时执行线程的 context（用于断言 runner 在 Create 捕获的 context 下执行）。
aclrtContext LastExecuteContext();
/// 最近一次 aclmdlExecuteAsync 的输入 / 输出 dataset 中 data buffer 的个数。
std::pair<size_t, size_t> LastExecuteBufferCounts();
/// 当前存活的模型（Load 未 Unload）、aclmdlDesc、dataset、data buffer 数量，供 TearDown 断言零泄漏。
size_t LiveModelCount();
size_t LiveDescCount();
size_t LiveDatasetCount();
size_t LiveDataBufferCount();

}  // namespace cann_stub
