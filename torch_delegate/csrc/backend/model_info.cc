/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "backend/model_info.h"

#include <new>

#include "common/logging/logging.h"

namespace td {
namespace {
std::optional<gert::Shape> DeclaredShape(const std::vector<int64_t> &dims) {
  if (dims.size() > gert::Shape::kMaxDimNum) {
    return std::nullopt;
  }
  gert::Shape shape;
  for (const auto dim : dims) {
    if (dim < -1) {
      return std::nullopt;
    }
    shape.AppendDim(dim);
  }
  return shape;
}

std::optional<gert::Shape> MaxShape(const std::vector<std::pair<int64_t, int64_t>> &ranges) {
  if (ranges.size() > gert::Shape::kMaxDimNum) {
    return std::nullopt;
  }
  gert::Shape shape;
  for (const auto &[lower, upper] : ranges) {
    if (upper < 0 || upper < lower) {
      return std::nullopt;
    }
    shape.AppendDim(upper);
  }
  return shape;
}

using Signatures = std::vector<detail::TensorSignature>;

// 首次构图时保存名称。后续查询只复制 AscendString 句柄或借用快照中的字符指针。
ge::AscendString MakeName(const std::string &name) {
  ge::AscendString value(name.data(), name.size());
  if (value.GetLength() != name.size()) {
    throw std::bad_alloc();
  }
  return value;
}

bool IsValidIndex(const Signatures &tensors, size_t index) {
  if (index >= tensors.size()) {
    TDLOGE("Tensor index %zu out of range, count=%zu", index, tensors.size());
    return false;
  }
  return true;
}

Status GetName(const Signatures &tensors, size_t index, ge::AscendString &name) {
  if (!IsValidIndex(tensors, index)) {
    return INVALID_PARAM;
  }
  name = tensors[index].name;
  return SUCCESS;
}

Status GetName(const Signatures &tensors, size_t index, const char **name) {
  if (name == nullptr) {
    TDLOGE("Null tensor name output");
    return INVALID_PARAM;
  }
  if (!IsValidIndex(tensors, index)) {
    return INVALID_PARAM;
  }
  *name = tensors[index].name.GetString();
  return SUCCESS;
}

Status GetDataType(const Signatures &tensors, size_t index, DataType &dtype) {
  if (!IsValidIndex(tensors, index)) {
    return INVALID_PARAM;
  }
  if (tensors[index].dtype == ge::DT_UNDEFINED) {
    TDLOGE("Data type unavailable for tensor %s", tensors[index].name.GetString());
    return FAILED;
  }
  dtype = tensors[index].dtype;
  return SUCCESS;
}

Status GetShape(const Signatures &tensors, size_t index, bool maximum, gert::Shape &shape) {
  if (!IsValidIndex(tensors, index)) {
    return INVALID_PARAM;
  }
  const auto &tensor = tensors[index];
  const auto &value = maximum ? tensor.max_shape : tensor.shape;
  if (!value.has_value()) {
    TDLOGE("%s shape unavailable for tensor %s", maximum ? "Maximum" : "Declared", tensor.name.GetString());
    return FAILED;
  }
  shape = *value;
  return SUCCESS;
}
}  // namespace

void detail::ModelSignature::AddInput(const std::string &name, DataType dtype, const std::vector<int64_t> &dims,
                                      const std::vector<std::pair<int64_t, int64_t>> &ranges) {
  inputs.push_back({MakeName(name), dtype, DeclaredShape(dims), MaxShape(ranges)});
}

void detail::ModelSignature::AddOutput(const std::string &name, DataType dtype, const std::vector<int64_t> *dims) {
  outputs.push_back({MakeName(name), dtype, dims == nullptr ? std::nullopt : DeclaredShape(*dims), std::nullopt});
}

ModelInfo::ModelInfo(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
ModelInfo::~ModelInfo() = default;

size_t ModelInfo::GetNumInputs() const {
  return impl_->signature.inputs.size();
}

size_t ModelInfo::GetNumOutputs() const {
  return impl_->signature.outputs.size();
}

Status ModelInfo::GetInputName(size_t index, ge::AscendString &name) const {
  return GetName(impl_->signature.inputs, index, name);
}

Status ModelInfo::GetOutputName(size_t index, ge::AscendString &name) const {
  return GetName(impl_->signature.outputs, index, name);
}

Status ModelInfo::GetInputName(size_t index, const char **name) const {
  return GetName(impl_->signature.inputs, index, name);
}

Status ModelInfo::GetOutputName(size_t index, const char **name) const {
  return GetName(impl_->signature.outputs, index, name);
}

Status ModelInfo::GetInputDataType(size_t index, DataType &dtype) const {
  return GetDataType(impl_->signature.inputs, index, dtype);
}

Status ModelInfo::GetOutputDataType(size_t index, DataType &dtype) const {
  return GetDataType(impl_->signature.outputs, index, dtype);
}

Status ModelInfo::GetInputShape(size_t index, gert::Shape &shape) const {
  return GetShape(impl_->signature.inputs, index, false, shape);
}

Status ModelInfo::GetOutputShape(size_t index, gert::Shape &shape) const {
  return GetShape(impl_->signature.outputs, index, false, shape);
}

Status ModelInfo::GetInputMaxShape(size_t index, gert::Shape &shape) const {
  return GetShape(impl_->signature.inputs, index, true, shape);
}

}  // namespace td
