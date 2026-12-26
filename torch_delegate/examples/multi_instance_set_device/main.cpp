/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for the specific language governing permissions and limitations under the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the root of the software repository for the full text of the License.
 */
// 多实例并发最简示例：Context 只通过 aclrtSetDevice / aclrtResetDevice 管理。
//
// 每个 worker 线程自建流、创建实例、执行并释放。aclrtSetDevice 为当前线程隐式创建默认 Context，
// 流、device 内存和实例都建立在该 Context 下，无需读取或切换 Context。
//
//   主线程  aclInit → aclrtSetDevice → td::Initialize → loader.Compile(options)
//   worker  aclrtSetDevice → aclrtCreateStream → aclrtMalloc → loader.CreateInstance({}, stream, instance)
//           → instance->RunModelWithStreamAsync(stream, inputs, outputs) → aclrtSynchronizeStream
//           → instance->Release() → aclrtResetDevice
//   主线程  join → td::Finalize → aclrtResetDevice → aclFinalize

#include "torch_delegate/epair_model_loader.h"

#include <acl/acl.h>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int32_t kDevice = 0;
constexpr int64_t kWidth = 16;
constexpr size_t kCapacity = static_cast<size_t>(kWidth) * sizeof(float);
constexpr int kWorkers = 2;
constexpr int kRounds = 4;

void Check(int64_t status, const char *api) {
  if (status != 0) {
    throw std::runtime_error(std::string(api) + " failed, code=" + std::to_string(status));
  }
}
#define CHECK_OK(call) Check(static_cast<int64_t>(call), #call)

gert::Tensor Wrap(void *ptr) {
  const gert::StorageShape shape({1, kWidth}, {1, kWidth});
  const gert::StorageFormat format(td::Format::FORMAT_ND, td::Format::FORMAT_ND, {});
  return gert::Tensor(shape, format, gert::kOnDeviceHbm, td::DataType::DT_FLOAT, ptr);
}

void Predict(td::ModelInstance &instance, aclrtStream stream, void *input, void *output, float base) {
  std::vector<float> x(kWidth);
  for (int64_t i = 0; i < kWidth; ++i) {
    x[static_cast<size_t>(i)] = base + static_cast<float>(i);
  }
  CHECK_OK(aclrtMemcpy(input, kCapacity, x.data(), kCapacity, ACL_MEMCPY_HOST_TO_DEVICE));
  td::Tensors inputs, outputs;
  inputs.emplace_back(Wrap(input));
  outputs.emplace_back(Wrap(output));
  const auto status = instance.RunModelWithStreamAsync(stream, inputs, outputs);
  CHECK_OK(aclrtSynchronizeStream(stream));
  Check(status, "RunModelWithStreamAsync");
  std::vector<float> y(kWidth);
  CHECK_OK(aclrtMemcpy(y.data(), kCapacity, output, kCapacity, ACL_MEMCPY_DEVICE_TO_HOST));
  for (int64_t i = 0; i < kWidth; ++i) {
    if (y[static_cast<size_t>(i)] != x[static_cast<size_t>(i)] + static_cast<float>(i) + 3.0F) {
      throw std::runtime_error("incorrect output value");
    }
  }
}

// 一个 worker 对应一个实例，所有 ACL 与 TD 调用都在本线程完成。
void RunWorker(td::EpairModelLoader &loader, int id) {
  CHECK_OK(aclrtSetDevice(kDevice));
  aclrtStream stream = nullptr;
  void *input = nullptr;
  void *output = nullptr;
  td::ModelInstancePtr instance;
  CHECK_OK(aclrtCreateStreamWithConfig(&stream, 0, ACL_STREAM_FAST_LAUNCH));
  CHECK_OK(aclrtMalloc(&input, kCapacity, ACL_MEM_MALLOC_NORMAL_ONLY));
  CHECK_OK(aclrtMalloc(&output, kCapacity, ACL_MEM_MALLOC_NORMAL_ONLY));
  // 首个实例加载已编译的图，后续实例在同一会话内各自加图。
  CHECK_OK(loader.CreateInstance({}, stream, instance));
  for (int round = 0; round < kRounds; ++round) {
    Predict(*instance, stream, input, output, 10000.0F * static_cast<float>(id) + 100.0F * static_cast<float>(round));
  }
  CHECK_OK(instance->Release());
  CHECK_OK(aclrtFree(output));
  CHECK_OK(aclrtFree(input));
  CHECK_OK(aclrtDestroyStream(stream));
  CHECK_OK(aclrtResetDevice(kDevice));
}

}  // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "Usage: " << argv[0] << " <dynamic.epair>\n";
    return 1;
  }
  bool acl_ready = false;
  bool device_ready = false;
  bool td_ready = false;
  int rc = 0;
  try {
    CHECK_OK(aclInit(nullptr));
    acl_ready = true;
    CHECK_OK(aclrtSetDevice(kDevice));
    device_ready = true;
    CHECK_OK(td::Initialize({}));
    td_ready = true;

    td::EpairModelLoader loader(argv[1]);
    // 单参数 Compile：同一张选项表传给 GeSession 和每次 AddGraph。
    CHECK_OK(loader.Compile({}));

    std::vector<std::string> errors(static_cast<size_t>(kWorkers));
    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(kWorkers));
    for (int id = 0; id < kWorkers; ++id) {
      threads.emplace_back([&loader, &errors, id] {
        try {
          RunWorker(loader, id);
        } catch (const std::exception &e) {
          errors[static_cast<size_t>(id)] = e.what();
        }
      });
    }
    for (auto &thread : threads) {
      thread.join();
    }
    for (const auto &error : errors) {
      if (!error.empty()) {
        throw std::runtime_error("worker failed: " + error);
      }
    }
    std::cout << "[PASS] " << kWorkers << " instances ran " << kRounds << " rounds concurrently\n";
  } catch (const std::exception &e) {
    std::cerr << "[FAIL] " << e.what() << '\n';
    rc = 1;
  }
  if (td_ready && td::Finalize() != td::SUCCESS) {
    std::cerr << "td::Finalize failed\n";
    rc = 1;
  }
  if (device_ready && aclrtResetDevice(kDevice) != ACL_SUCCESS) {
    rc = 1;
  }
  if (acl_ready && aclFinalize() != ACL_SUCCESS) {
    rc = 1;
  }
  return rc;
}
