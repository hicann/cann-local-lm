/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "torch_delegate/epair_model_loader.h"
#include "../common/model_lifecycle.h"

#include <acl/acl.h>
#include <array>
#include <cstdint>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int64_t kWidth = 16;
constexpr int64_t kMaxBatch = 4;
constexpr size_t kCapacity = kMaxBatch * kWidth * sizeof(float);

void Check(int64_t status, const char *api) {
  if (status != 0) {
    throw std::runtime_error(std::string(api) + " failed, code=" + std::to_string(status));
  }
}
#define CHECK_OK(call) Check(static_cast<int64_t>(call), #call)

gert::Tensor Wrap(void *ptr, int64_t batch) {
  const gert::StorageShape shape({batch, kWidth}, {batch, kWidth});
  const gert::StorageFormat format(td::Format::FORMAT_ND, td::Format::FORMAT_ND, {});
  return gert::Tensor(shape, format, gert::kOnDeviceHbm, td::DataType::DT_FLOAT, ptr);
}

struct Worker {
  aclrtStream stream = nullptr;
  aclrtContext context = nullptr;
  void *input = nullptr;
  void *output = nullptr;
  td::ModelInstancePtr instance;

  Worker() = default;
  Worker(const Worker &) = delete;
  Worker &operator=(const Worker &) = delete;

  void Prepare(bool preallocate) {
    CHECK_OK(aclrtGetCurrentContext(&context));
    CHECK_OK(aclrtCreateStreamWithConfig(&stream, 0, ACL_STREAM_FAST_LAUNCH));
    CHECK_OK(aclrtMalloc(&input, kCapacity, ACL_MEM_MALLOC_NORMAL_ONLY));
    if (preallocate) {
      CHECK_OK(aclrtMalloc(&output, kCapacity, ACL_MEM_MALLOC_NORMAL_ONLY));
    }
  }

  void Load(td::EpairModelLoader &loader, const td::Options &load_options) {
    CHECK_OK(aclrtSetCurrentContext(context));
    CHECK_OK(loader.CreateInstance(load_options, stream, instance));
    CHECK_OK(aclrtSetCurrentContext(context));
    CHECK_OK(aclrtSynchronizeStream(stream));
  }

  ~Worker() {
    if (stream && !td_example::Synchronize(context, stream)) {
      return;
    }
    instance.reset();
    if (context && aclrtSetCurrentContext(context) != ACL_SUCCESS) {
      std::cerr << "Failed to restore the worker Context during cleanup\n";
      return;
    }
    if (output) {
      (void)aclrtFree(output);
    }
    if (input) {
      (void)aclrtFree(input);
    }
    if (stream) {
      (void)aclrtDestroyStream(stream);
    }
  }

  void Predict(int64_t batch, float base) const {
    const auto count = static_cast<size_t>(batch * kWidth);
    const auto bytes = count * sizeof(float);
    std::vector<float> x(count);
    for (size_t i = 0; i < count; ++i) {
      x[i] = base + static_cast<float>(i);
    }
    CHECK_OK(aclrtMemcpy(input, kCapacity, x.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    td::Tensors inputs, outputs;
    inputs.emplace_back(Wrap(input, batch));
    // 复用原始地址时，每次用最大 shape 重新构造描述，容量自动恢复为 256 B。
    // 另一条路径保留空向量，运行时分配输出。
    if (output) {
      outputs.emplace_back(Wrap(output, kMaxBatch));
    }
    const auto status = instance->RunModelWithStreamAsync(stream, inputs, outputs);
    CHECK_OK(aclrtSynchronizeStream(stream));
    Check(status, "RunModelWithStreamAsync");
    if (outputs.size() != 1) {
      throw std::runtime_error("unexpected output count");
    }
    const auto &out = outputs.front();
    const auto &shape = out.GetStorageShape();
    if (shape.GetDimNum() != 2 || shape.GetDim(0) != batch || shape.GetDim(1) != kWidth ||
        out.GetDataType() != td::DataType::DT_FLOAT || out.GetOriginShape() != shape || !out.GetAddr() ||
        out.GetSize() < bytes || (output && out.GetAddr() != output)) {
      throw std::runtime_error("unexpected output metadata");
    }
    std::vector<float> y(count);
    CHECK_OK(aclrtMemcpy(y.data(), bytes, out.GetAddr(), bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    for (size_t i = 0; i < count; ++i) {
      if (y[i] != x[i] + static_cast<float>(i % kWidth) + 3.0F) {
        throw std::runtime_error("incorrect output value");
      }
    }
    // 输出用完后释放本次 Tensor。调用方预分配的原始内存由 Worker 持有。
    outputs.clear();
  }

  void Run(int id) const {
    CHECK_OK(aclrtSetCurrentContext(context));
    int round = 0;
    for (int64_t batch : {1, 4, 2, 3, 1, 4}) {
      Predict(batch, static_cast<float>(10000 * id + 100 * round++));
    }
  }
};

void CheckSignature(const td::EpairModelLoader &loader) {
  td::ModelInfoPtr info;
  CHECK_OK(loader.GetModelInfo(info));
  if (info->GetNumInputs() != 1 || info->GetNumOutputs() != 1) {
    throw std::runtime_error("expected one input and one output");
  }
  ge::AscendString input_name, output_name;
  CHECK_OK(info->GetInputName(0, input_name));
  CHECK_OK(info->GetOutputName(0, output_name));
  std::cout << "Model input " << input_name.GetString() << ", output " << output_name.GetString() << '\n';
  gert::Shape shape;
  gert::Shape max_shape;
  td::DataType dtype;
  CHECK_OK(info->GetInputShape(0, shape));
  CHECK_OK(info->GetInputMaxShape(0, max_shape));
  CHECK_OK(info->GetInputDataType(0, dtype));
  if (shape != gert::Shape{-1, kWidth} || max_shape != gert::Shape{kMaxBatch, kWidth} ||
      dtype != td::DataType::DT_FLOAT) {
    throw std::runtime_error("unexpected model input");
  }
}

void RunModel(const char *path) {
  std::array<Worker, 2> workers;
  {
    td::EpairModelLoader loader(path);
    CHECK_OK(loader.GetInitStatus());
    CheckSignature(loader);  // 编译前确认输入类型和容量。
    // 在调用方的 ACL Context 内准备流和缓冲区。保存这个 Context 供加载和工作线程使用。
    workers[0].Prepare(false);
    workers[1].Prepare(true);
    const td::Options options{
        {"ge.session_device_id", "0"}, {"ge.exec.static_model_ops_lower_limit", "-1"}, {"ge.topoSortingMode", "1"}};
    CHECK_OK(loader.Compile(options));
    td::CompiledOutputInfo summary;
    CHECK_OK(loader.GetCompiledOutputInfo(summary));
    if (summary.is_static_graph || !summary.output_shapes.empty()) {
      throw std::runtime_error("expected a dynamic graph");
    }

    // 每个实例可独立传参。本例唯一的输入随 batch 改变，两个实例均使用空加载配置。
    workers[0].Load(loader, {});  // A
    workers[1].Load(loader, {});  // B
    auto first = std::async(std::launch::async, [&] { workers[0].Run(0); });
    auto second = std::async(std::launch::async, [&] { workers[1].Run(1); });
    first.get();
    second.get();

    // A 的任务和输出消费均已完成。释放 A 后仍能查询模型信息、执行 B、创建 C。
    CHECK_OK(aclrtSetCurrentContext(workers[0].context));
    CHECK_OK(workers[0].instance->Release());
    workers[0].instance.reset();
    CHECK_OK(loader.GetCompiledOutputInfo(summary));
    if (summary.is_static_graph || !summary.output_shapes.empty()) {
      throw std::runtime_error("unexpected dynamic output information after releasing A");
    }
    workers[1].Run(1);
    workers[0].Load(loader, {});  // C 复用原有流和输入缓冲区
  }
  // Loader 已析构。B 和 C 仍然各自持有执行所需的资源。
  workers[1].Run(1);
  workers[0].Run(2);
  for (auto &worker : workers) {
    CHECK_OK(aclrtSetCurrentContext(worker.context));
    CHECK_OK(worker.instance->Release());
  }
  std::cout << "Instance lifecycle checks passed" << std::endl;
}
}  // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    std::cerr << "Usage: explicit_model_instances model.epair" << std::endl;
    return 2;
  }
  bool acl_ready = false;
  bool device_ready = false;
  bool td_ready = false;
  int rc = 1;
  try {
    CHECK_OK(aclInit(nullptr));
    acl_ready = true;
    CHECK_OK(aclrtSetDevice(0));
    device_ready = true;
    const td::Options global_options{{"ge.graphRunMode", "0"}, {"ge.exec.precision_mode", "must_keep_origin_dtype"}};
    // 应用进程只初始化一次。可在同一作用域内调用多次 RunModel 来处理多个模型。
    CHECK_OK(td::Initialize(global_options));
    td_ready = true;
    RunModel(argv[1]);
    rc = 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
  }
  // 只有全局初始化成功才清理。此时 RunModel 中的工作线程、输出、实例和 Loader 已释放。
  if (td_ready && !td_example::Finalize()) {
    // 延迟清理仍需原 Context。示例直接报错退出，服务应先恢复设备再重试。
    return 1;
  }
  if (device_ready && aclrtResetDevice(0) != ACL_SUCCESS) {
    rc = 1;
  }
  if (acl_ready && aclFinalize() != ACL_SUCCESS) {
    rc = 1;
  }
  return rc;
}
