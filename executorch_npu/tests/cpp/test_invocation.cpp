/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the LICENSE in the root of the software repository for the full text of the License.
 */
#include "executorch_npu/invocation.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

using executorch_npu::InvocationBuffers;
using executorch_npu::PinnedZeroBuffer;

namespace {

bool AllZero(const void *data, size_t nbytes) {
  const auto *bytes = static_cast<const uint8_t *>(data);
  return std::all_of(bytes, bytes + nbytes, [](uint8_t value) { return value == 0; });
}

void *Address(const aclmdlDataset *dataset, size_t index) {
  aclDataBuffer *buffer = aclmdlGetDatasetBuffer(dataset, index);
  return buffer == nullptr ? nullptr : aclGetDataBufferAddr(buffer);
}

// Pinned host memory needs a device; the dataset containers do not.
bool DeviceAvailable() {
  uint32_t count = 0;
  if (aclrtGetDeviceCount(&count) != ACL_SUCCESS || count == 0) {
    return false;
  }
  return aclrtSetDevice(0) == ACL_SUCCESS;
}

void CheckPinnedZeroBuffer() {
  std::string error;
  // Shared, zero-filled, and the previous buffer stays valid across growth.
  const std::shared_ptr<const void> small = PinnedZeroBuffer::Acquire(1024, &error);
  assert(small != nullptr && error.empty() && AllZero(small.get(), 1024));
  const std::shared_ptr<const void> large = PinnedZeroBuffer::Acquire(1U << 20, &error);
  assert(large != nullptr && large.get() != small.get() && AllZero(large.get(), 1U << 20));
  assert(AllZero(small.get(), 1024));
  assert(PinnedZeroBuffer::Acquire(4096, &error).get() == large.get());

  // Growing the buffer while other threads still copy from what they hold. The
  // requests exceed the 1 MiB high-water mark above, and the total pinned memory
  // stays well below the 64 MiB lock-memory limit of the test hosts.
  std::vector<std::thread> threads;
  for (size_t thread = 0; thread < 4; ++thread) {
    threads.emplace_back([thread]() {
      // Host memory allocation needs the device context of the calling thread.
      assert(aclrtSetDevice(0) == ACL_SUCCESS);
      std::string error;
      for (size_t round = 0; round < 64; ++round) {
        const size_t nbytes = (1U << 20) + 4096U * (1 + (thread * 64 + round) % 128);
        const std::shared_ptr<const void> buffer = PinnedZeroBuffer::Acquire(nbytes, &error);
        assert(buffer != nullptr && AllZero(buffer.get(), nbytes));
      }
    });
  }
  for (std::thread &worker : threads) {
    worker.join();
  }
  assert(PinnedZeroBuffer::Acquire(4096, &error).get() != large.get());
}

void CheckInvocationSlots() {
  std::string error;
  // Slots are appended in binding order and re-pointed in place afterwards.
  InvocationBuffers invocation;
  assert(invocation.Initialize() && invocation.Initialize());
  int a = 0;
  int b = 0;
  int c = 0;
  int d = 0;
  assert(invocation.Add(true, &a, 4, &error) && invocation.Add(true, &b, 8, &error));
  assert(invocation.Add(false, &c, 16, &error));
  assert(Address(invocation.inputs(), 0) == &a && Address(invocation.inputs(), 1) == &b);
  assert(Address(invocation.outputs(), 0) == &c);
  assert(invocation.Update(true, 1, &d, 4, &error));
  assert(Address(invocation.inputs(), 1) == &d);
  assert(aclGetDataBufferSizeV2(aclmdlGetDatasetBuffer(invocation.inputs(), 1)) == 4);
  // Update appends the next slot and rejects one that skips ahead.
  assert(invocation.Update(false, 1, &a, 4, &error) && Address(invocation.outputs(), 1) == &a);
  assert(!invocation.Update(false, 3, &a, 4, &error) && !error.empty());
  // A rank that does not fit aclCreateTensorDesc is rejected.
  const int64_t one_dim[] = {1};
  assert(!invocation.SetTensorDesc(true, 0, ACL_INT64, one_dim, size_t{1} << 32, &error));
  assert(aclmdlGetDatasetNumBuffers(invocation.outputs()) == 2);

  // One tensor descriptor per slot; setting it again replaces the descriptor.
  const int64_t dims_a[] = {1, 4};
  const int64_t dims_b[] = {1, 8};
  assert(invocation.SetTensorDesc(true, 0, ACL_INT64, dims_a, 2, &error));
  assert(invocation.SetTensorDesc(true, 0, ACL_INT64, dims_b, 2, &error));
  aclTensorDesc *descriptor = aclmdlGetDatasetTensorDesc(invocation.inputs(), 0);
  int64_t dimension = 0;
  assert(descriptor != nullptr && aclGetTensorDescDimV2(descriptor, 1, &dimension) == ACL_SUCCESS);
  assert(dimension == 8);
}

}  // namespace

int main() {
  // Compile-only CI runners link libascendcl without an ACL runtime or device;
  // there is nothing to exercise there, so the test passes without running.
  if (aclInit(nullptr) != ACL_SUCCESS) {
    std::printf("ACL runtime unavailable, skipping executorch_npu_invocation_test\n");
    return 0;
  }
  if (DeviceAvailable()) {
    CheckPinnedZeroBuffer();
  }
  CheckInvocationSlots();
  assert(aclFinalize() == ACL_SUCCESS);
  return 0;
}
