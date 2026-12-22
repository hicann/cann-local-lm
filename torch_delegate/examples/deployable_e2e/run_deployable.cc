/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the License in the specific language governing permissions and limitations under the License.
 */

// td::aot 部署侧示例：加载 deployable.epair，按 manifest 的输入个数把 raw float32 输入搬上设备执行，
// 再把输出拷回 host 与 eager 结果逐元素比对。容差与 examples/accuracy_compare 一致（rtol 1e-3 / atol 1e-5）：
// 昇腾 fp32 Cube 乘加本身带约 1e-4 量级的相对误差。不依赖 libtorch。

#include <acl/acl_rt.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "torch_delegate/epair_runner.h"

namespace {

// 示例输入文件名：与 export.py 落盘的 x.bin / y.bin / z.bin 一一对应；更多输入不在本示例范围内。
const char *kInputNames[] = {"x.bin", "y.bin", "z.bin"};
constexpr uint64_t kMaxExampleInputs = sizeof(kInputNames) / sizeof(kInputNames[0]);

// raw float32 文件读取：tellg 失败、字节数不是 4 的倍数、读不全都视为失败，
// 否则按 size 直接 read 会写越界（缓冲区按 floor(size/4)*4 分配）。
bool ReadFloats(const std::string &path, std::vector<float> &values) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream) {
    return false;
  }
  const std::streamoff size = stream.tellg();
  if (size < 0 || size % static_cast<std::streamoff>(sizeof(float)) != 0) {
    return false;
  }
  stream.seekg(0, std::ios::beg);
  values.resize(static_cast<size_t>(size) / sizeof(float));
  if (!values.empty()) {
    stream.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(size));
  }
  return static_cast<bool>(stream);
}

int Fail(const char *message) {
  std::fprintf(stderr, "%s\n", message);
  return 1;
}

// ACL 资源按创建逆序释放：任何退出路径（含加载/执行失败）都不泄漏 stream、设备内存与运行时。
struct AclSession {
  aclrtStream stream = nullptr;
  std::vector<void *> device_inputs;
  bool device_set = false;
  bool runtime_ready = false;

  ~AclSession() {
    for (void *ptr : device_inputs) {
      (void)aclrtFree(ptr);
    }
    if (stream != nullptr) {
      (void)aclrtDestroyStream(stream);
    }
    if (device_set) {
      (void)aclrtResetDevice(0);
    }
    if (runtime_ready) {
      (void)aclFinalize();
    }
  }
};

// 逐元素比对：diff / rel 对 NaN 的 max 比较会静默返回 0（NaN 比较恒 false），非有限输出必须显式判失败。
bool CompareWithEager(const std::vector<float> &actual, const std::vector<float> &expected, double &max_diff,
                      double &max_rel) {
  max_diff = 0.0;
  max_rel = 0.0;
  for (size_t i = 0; i < expected.size(); ++i) {
    if (!std::isfinite(actual[i]) || !std::isfinite(expected[i])) {
      return false;
    }
    const double diff = std::abs(static_cast<double>(actual[i]) - expected[i]);
    max_diff = std::max(max_diff, diff);
    max_rel = std::max(max_rel, diff / std::max(1e-6, std::abs(static_cast<double>(expected[i]))));
  }
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s <deployable.epair> <work_dir> <input_count> <output_count>\n", argv[0]);
    std::fprintf(stderr, "       work_dir 下需有 x.bin, y.bin, ... 与 expected.bin（raw float32）\n");
    return 1;
  }
  const std::string work_dir = argv[2];
  const uint64_t input_count = std::strtoull(argv[3], nullptr, 10);
  const uint64_t output_count = std::strtoull(argv[4], nullptr, 10);
  if (input_count == 0 || input_count > kMaxExampleInputs || output_count == 0) {
    std::fprintf(stderr, "this example supports 1..%llu inputs and at least 1 output\n",
                 static_cast<unsigned long long>(kMaxExampleInputs));
    return 1;
  }

  AclSession acl;
  if (aclInit(nullptr) != ACL_SUCCESS) {
    return Fail("aclInit failed");
  }
  acl.runtime_ready = true;
  if (aclrtSetDevice(0) != ACL_SUCCESS) {
    return Fail("aclrtSetDevice failed");
  }
  acl.device_set = true;
  if (aclrtCreateStream(&acl.stream) != ACL_SUCCESS) {
    return Fail("aclrtCreateStream failed");
  }

  td::aot::RunnerHandle handle = nullptr;
  td::Status status = td::aot::LoadEpair(argv[1], &handle);
  if (status != td::SUCCESS) {
    std::fprintf(stderr, "LoadEpair failed, status=%lld\n", static_cast<long long>(status));
    return 1;
  }
  td::aot::RunnerInfo info{};
  (void)td::aot::GetInfo(handle, &info);
  std::printf("runner loaded: inputs=%llu outputs=%llu backend=%s format=%s\n",
              static_cast<unsigned long long>(info.input_count), static_cast<unsigned long long>(info.output_count),
              info.backend, info.model_format);
  if (info.input_count != input_count || info.output_count != output_count) {
    std::fprintf(stderr, "unexpected io counts\n");
    td::aot::Unload(handle);
    return 1;
  }

  std::vector<gert::Tensor> inputs(input_count);
  acl.device_inputs.assign(input_count, nullptr);
  for (uint64_t i = 0; i < input_count; ++i) {
    std::vector<float> values;
    if (!ReadFloats(work_dir + "/" + kInputNames[i], values) || values.empty()) {
      std::fprintf(stderr, "cannot read %s (must be a non-empty raw float32 file)\n", kInputNames[i]);
      td::aot::Unload(handle);
      return 1;
    }
    const size_t input_bytes = values.size() * sizeof(float);
    if (aclrtMalloc(&acl.device_inputs[i], input_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMemcpy(acl.device_inputs[i], input_bytes, values.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE) !=
            ACL_SUCCESS) {
      td::aot::Unload(handle);
      return Fail("upload input failed");
    }
    // 示例输入为方阵：由元素个数推导边长（raw float32）。
    const int64_t side = static_cast<int64_t>(std::sqrt(static_cast<double>(values.size())));
    if (static_cast<uint64_t>(side) * static_cast<uint64_t>(side) != values.size()) {
      std::fprintf(stderr, "%s is not a square matrix (%zu elements)\n", kInputNames[i], values.size());
      td::aot::Unload(handle);
      return 1;
    }
    gert::StorageShape storage;
    storage.MutableOriginShape().AppendDim(side);
    storage.MutableStorageShape().AppendDim(side);
    inputs[i].GetShape() = storage;
    inputs[i].SetDataType(ge::DT_FLOAT);
    inputs[i].MutableFormat() = gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, {});
    inputs[i].SetData(gert::TensorData(acl.device_inputs[i], nullptr, input_bytes, gert::kOnDeviceHbm));
  }

  std::vector<gert::Tensor> outputs(output_count);
  td::aot::RunArgs args;
  args.stream = acl.stream;
  args.inputs = inputs.data();
  args.input_num = inputs.size();
  args.outputs = outputs.data();
  args.output_capacity = outputs.size();
  status = td::aot::Run(handle, args);
  if (status == td::SUCCESS) {
    status = td::aot::Synchronize(handle, acl.stream);
  }
  if (status != td::SUCCESS) {
    std::fprintf(stderr, "Run failed, status=%lld\n", static_cast<long long>(status));
    td::aot::Unload(handle);
    return 1;
  }

  std::vector<float> expected;
  if (!ReadFloats(work_dir + "/expected.bin", expected) || expected.empty()) {
    td::aot::Unload(handle);
    return Fail("cannot read expected.bin (empty reference would make the comparison vacuous)");
  }
  // runner 输出内存在下一次 Run / Unload 前有效：先拷回 host 再卸载。
  std::vector<float> actual(expected.size(), 0.0f);
  const size_t output_bytes = static_cast<size_t>(outputs[0].GetSize());
  if (output_bytes < expected.size() * sizeof(float)) {
    td::aot::Unload(handle);
    return Fail("output is smaller than the eager reference");
  }
  if (aclrtMemcpy(actual.data(), expected.size() * sizeof(float), outputs[0].GetAddr(), expected.size() * sizeof(float),
                  ACL_MEMCPY_DEVICE_TO_HOST) != ACL_SUCCESS) {
    td::aot::Unload(handle);
    return Fail("download output failed");
  }
  td::aot::Unload(handle);

  double max_diff = 0.0;
  double max_rel = 0.0;
  if (!CompareWithEager(actual, expected, max_diff, max_rel)) {
    return Fail("FAIL: output or reference contains non-finite values (NaN/Inf)");
  }
  std::printf("max_abs_diff=%g max_rel_diff=%g over %zu elements\n", max_diff, max_rel, expected.size());
  if (max_diff > 1e-5 && max_rel > 1e-3) {
    return Fail("FAIL: output differs from eager");
  }
  std::printf("PASS: deployable output matches eager\n");
  return 0;
}
