/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Include the backend to inspect both banks and inject copy failures without
// exposing device pointers through the public state API.
#include "../../runtime/ascend_backend.cpp"
#include <cassert>
#include <cstdlib>

namespace {
int fail_after = -1;
bool fail_sync = false;
int allocations_before_failure = -1;
bool fail_pinned_allocation = false;
int pinned_allocations = 0;
}  // namespace
// The Linux LP64 C++ ABI names operator new(size_t) _Znwm.
extern "C" void *__real__Znwm(size_t size);
extern "C" void *__wrap__Znwm(size_t size) {
  if (allocations_before_failure == 0) {
    allocations_before_failure = -1;
    throw std::bad_alloc();
  }
  if (allocations_before_failure > 0) --allocations_before_failure;
  return __real__Znwm(size);
}
extern "C" aclError __wrap_aclInit(const char *) {
  return ACL_SUCCESS;
}
extern "C" aclError __wrap_aclrtSetDevice(int32_t) {
  return ACL_SUCCESS;
}
extern "C" aclError __wrap_aclrtCreateStream(aclrtStream *stream) {
  *stream = reinterpret_cast<aclrtStream>(1);
  return ACL_SUCCESS;
}
extern "C" aclError __wrap_aclrtDestroyStream(aclrtStream) {
  return ACL_SUCCESS;
}
extern "C" aclError __wrap_aclrtMallocAlign32(void **pointer, size_t size, aclrtMemMallocPolicy) {
  *pointer = std::malloc(size);
  return *pointer ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}
extern "C" aclError __wrap_aclrtFree(void *pointer) {
  std::free(pointer);
  return ACL_SUCCESS;
}
extern "C" aclError __wrap_aclrtMallocHost(void **pointer, size_t size) {
  ++pinned_allocations;
  if (fail_pinned_allocation) return ACL_ERROR_INVALID_PARAM;
  *pointer = std::malloc(size);
  return *pointer ? ACL_SUCCESS : ACL_ERROR_INVALID_PARAM;
}
extern "C" aclError __wrap_aclrtFreeHost(void *pointer) {
  std::free(pointer);
  return ACL_SUCCESS;
}
extern "C" aclError __wrap_aclrtMemset(void *destination, size_t maximum, int32_t value, size_t count) {
  assert(count <= maximum);
  std::memset(destination, value, count);
  return ACL_SUCCESS;
}
extern "C" aclError __wrap_aclrtMemcpy(void *destination, size_t maximum, const void *source, size_t count,
                                       aclrtMemcpyKind) {
  assert(count <= maximum);
  std::memcpy(destination, source, count);
  return ACL_SUCCESS;
}
extern "C" aclError __wrap_aclrtMemcpyAsync(void *d, size_t maximum, const void *s, size_t n, aclrtMemcpyKind,
                                            aclrtStream) {
  if (fail_after == 0) {
    fail_after = -1;
    return ACL_ERROR_INVALID_PARAM;
  }
  if (fail_after > 0) --fail_after;
  assert(n <= maximum);
  std::memcpy(d, s, n);
  return ACL_SUCCESS;
}
extern "C" aclError __wrap_aclrtSynchronizeStream(aclrtStream) {
  if (fail_sync) {
    fail_sync = false;
    return ACL_ERROR_INVALID_PARAM;
  }
  return ACL_SUCCESS;
}

namespace {
using namespace executorch_npu;
std::shared_ptr<CachedState> State(const char *name) {
  return DeviceStateCache::Instance().GetOrCreate(0, "transaction-test")->states.at(name);
}
std::vector<int32_t> Read(const char *name) {
  auto state = State(name);
  std::vector<int32_t> values(4);
  assert(aclrtMemcpy(values.data(), state->nbytes, state->current, state->nbytes, ACL_MEMCPY_DEVICE_TO_HOST) ==
         ACL_SUCCESS);
  return values;
}
void Write(const char *name, const std::vector<int32_t> &values) {
  const int64_t length = static_cast<int64_t>(values.size());
  const auto source = CopyStateTensor({values.data(), values.size() * sizeof(int32_t), "int32", &length, 1});
  std::string error;
  assert(DeviceStateCache::Instance().CopyToStateBuffers(*State(name), source, &error));
}
uint64_t Epoch() {
  uint64_t epoch = 0;
  assert(GetStateEpoch(0, "transaction-test", &epoch) == StateStatus::kOk);
  return epoch;
}
void TestImplicitZeroState() {
  Manifest manifest;
  manifest.state_bindings.push_back({"cache", 0, 1, "int32", {4}, "never", false, "device_only"});
  const int32_t zeros[4]{};
  for (const bool fail : {true, false}) {
    fail_pinned_allocation = fail;
    const int attempts = pinned_allocations;
    std::string error;
    {
      auto execution = StateExecution::Begin(0, "implicit-zero-test", manifest, {}, &error);
      assert(execution && error.empty() && execution->Nbytes(0) == sizeof(zeros));
      assert(std::memcmp(execution->Input(0), zeros, sizeof(zeros)) == 0);
      assert(std::memcmp(execution->Output(1), zeros, sizeof(zeros)) == 0);
    }
    assert(pinned_allocations == attempts + 1);
    assert(ReleaseStateNamespace(0, "implicit-zero-test") == StateStatus::kOk);
  }
}
void TestInvalidTransactions() {
  const int64_t shape[] = {4}, invalid_shape[] = {-1};
  uint64_t epoch = 0;
  assert(EnsureDeviceState(0, "invalid", "a", {"int32", invalid_shape, 1}) == StateStatus::kInvalidArgument);
  assert(GetStateEpoch(0, "invalid", &epoch) == StateStatus::kNotFound);
  for (const auto *name : {"source", "a"})
    assert(EnsureDeviceState(0, "transaction-test", name, {"int32", shape, 1}) == StateStatus::kOk);
  assert(EnsureDeviceState(0, "transaction-test", "bytes", {"int8", shape, 1}) == StateStatus::kOk);
  epoch = Epoch();
  StateSliceCopy copies[] = {{"source", "a", 0, 0, 4}, {"source", "a", 16, 0, 4}};
  assert(CommitStateSlices(0, "transaction-test", epoch, copies, 2) == StateStatus::kInvalidArgument);
  copies[1] = {"source", "bytes", 0, 0, 4};
  assert(CommitStateSlices(0, "transaction-test", epoch, copies, 2) == StateStatus::kInvalidArgument);
  copies[1] = {"missing", "a", 0, 0, 4};
  assert(CommitStateSlices(0, "transaction-test", epoch, copies, 2) == StateStatus::kNotFound);
  assert(Epoch() == epoch && Read("a") == std::vector<int32_t>(4, 0));
  assert(ReleaseStateNamespace(0, "transaction-test") == StateStatus::kOk);
}
void TestCommitAllocationFailures() {
  const int64_t shape[] = {4};
  for (const auto *name : {"source", "a"})
    assert(EnsureDeviceState(0, "transaction-test", name, {"int32", shape, 1}) == StateStatus::kOk);
  Write("source", {11, 12, 13, 14});
  const uint64_t epoch = Epoch();
  const StateSliceCopy slice{"source", "a", 0, 4, 4};
  for (int allocation = 0;; ++allocation) {
    allocations_before_failure = allocation;
    const auto status = CommitStateSlices(0, "transaction-test", epoch, &slice, 1);
    allocations_before_failure = -1;
    if (status == StateStatus::kOk) {
      assert(allocation > 0 && Epoch() > epoch && Read("a") == std::vector<int32_t>({0, 11, 0, 0}));
      break;
    }
    assert(status == StateStatus::kResourceError && Epoch() == epoch && Read("a") == std::vector<int32_t>(4, 0));
  }
  assert(ReleaseStateNamespace(0, "transaction-test") == StateStatus::kOk);
}
void TestTransaction() {
  const int64_t shape[] = {4};
  assert(CreateStateNamespace(0, "transaction-test") == StateStatus::kOk);
  assert(CreateStateNamespace(0, "transaction-test") == StateStatus::kInvalidState);
  for (auto name : {"source", "a", "b"}) {
    assert(EnsureDeviceState(0, "transaction-test", name, {"int32", shape, 1}) == StateStatus::kOk);
    assert(Read(name) == std::vector<int32_t>(4, 0));
  }
  const std::vector<int32_t> initial{1, 2, 3, 4};
  Write("source", {11, 12, 13, 14});
  StateSliceCopy copies[] = {{"source", "a", 0, 0, 4}, {"source", "b", 4, 4, 4}};
  for (int failure : {0, 1, 2, 3, 4}) {
    Write("a", initial);
    Write("b", initial);
    // Exercise prefix reconstruction as well as both changed-range copies.
    State("a")->next_matches_current = false;
    State("b")->next_matches_current = false;
    auto epoch = Epoch();
    fail_after = failure == 4 ? -1 : failure;
    fail_sync = failure == 4;
    assert(CommitStateSlices(0, "transaction-test", epoch, copies, 2) == StateStatus::kResourceError);
    assert(Epoch() == epoch && Read("a") == initial && Read("b") == initial);
    assert(CommitStateSlices(0, "transaction-test", epoch, copies, 2) == StateStatus::kOk);
    assert(Read("a") == std::vector<int32_t>({11, 2, 3, 4}));
    assert(Read("b") == std::vector<int32_t>({1, 12, 3, 4}));
  }
  auto epoch = Epoch();
  fail_after = 2;  // Successful staging; fail the first mirror enqueue.
  assert(CommitStateSlices(0, "transaction-test", epoch, copies, 2) == StateStatus::kOk);
  assert(Epoch() == epoch + 1 && !State("a")->next_matches_current && !State("b")->next_matches_current);
  assert(CommitStateSlices(0, "transaction-test", epoch + 1, copies, 2) == StateStatus::kOk);
  assert(State("a")->next_matches_current && State("b")->next_matches_current);
  assert(CommitStateSlices(0, "transaction-test", epoch, copies, 2) == StateStatus::kInvalidState);
  assert(CreateStateNamespace(0, "other") == StateStatus::kOk);
  assert(CommitStateSlices(0, "other", Epoch(), copies, 2) == StateStatus::kInvalidState);
  assert(ReleaseStateNamespace(0, "other") == StateStatus::kOk);
  const auto old_epoch = Epoch();
  assert(ReleaseStateNamespace(0, "transaction-test") == StateStatus::kOk);
  assert(EnsureDeviceState(0, "transaction-test", "a", {"int32", shape, 1}) == StateStatus::kOk);
  assert(Read("a") == std::vector<int32_t>(4, 0));
  assert(Epoch() > old_epoch);
  assert(CommitStateSlices(0, "transaction-test", old_epoch, copies, 2) == StateStatus::kInvalidState);
  assert(ReleaseStateNamespace(0, "transaction-test") == StateStatus::kOk);
}
}  // namespace
int main() {
  TestImplicitZeroState();
  TestInvalidTransactions();
  TestCommitAllocationFailures();
  TestTransaction();
  return 0;
}
