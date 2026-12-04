/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See the LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include <acl/acl.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace executorch_npu {

// Pinned zero-filled host memory shared by every implicit zero-state upload.
// Callers keep a shared_ptr, so growing the buffer never frees memory that an
// in-flight H2D copy is still reading.
class PinnedZeroBuffer {
 public:
  static std::shared_ptr<const void> Acquire(size_t nbytes, std::string *error) {
    if (nbytes == 0) {
      *error = "zero-sized pinned buffer request";
      return nullptr;
    }
    std::lock_guard<std::mutex> lock(Mutex());
    Holder &holder = Current();
    if (holder.capacity < nbytes) {
      void *grown = nullptr;
      const aclError status = aclrtMallocHost(&grown, nbytes);
      if (status != ACL_SUCCESS) {
        *error = "aclrtMallocHost(state zeros) failed with ACL error " + std::to_string(status);
        return nullptr;
      }
      std::memset(grown, 0, nbytes);
      // The previous buffer is released once its last user has finished copying.
      holder.buffer.reset(grown, &aclrtFreeHost);
      holder.capacity = nbytes;
    }
    return holder.buffer;
  }

 private:
  struct Holder {
    std::shared_ptr<void> buffer;
    size_t capacity = 0;
  };

  // Intentionally never destroyed: ACL may already be finalized when static
  // objects are destroyed, and the pinned memory is released with the process.
  static Holder &Current() {
    static Holder *holder = new Holder();
    return *holder;
  }

  static std::mutex &Mutex() {
    static std::mutex mutex;
    return mutex;
  }
};

// The two aclmdlDatasets of one delegate execution. Slots are appended in
// binding order on the first execution and re-pointed in place afterwards,
// because state buffers swap addresses after every commit.
class InvocationBuffers {
 public:
  InvocationBuffers() = default;
  ~InvocationBuffers() {
    Destroy();
  }
  InvocationBuffers(const InvocationBuffers &) = delete;
  InvocationBuffers &operator=(const InvocationBuffers &) = delete;

  bool Initialize() {
    if (inputs_ == nullptr) {
      inputs_ = aclmdlCreateDataset();
    }
    if (outputs_ == nullptr) {
      outputs_ = aclmdlCreateDataset();
    }
    return inputs_ != nullptr && outputs_ != nullptr;
  }

  bool Add(bool input, void *device_data, size_t size, std::string *error) {
    aclDataBuffer *data_buffer = aclCreateDataBuffer(device_data, size);
    if (data_buffer == nullptr) {
      *error = "aclCreateDataBuffer failed";
      return false;
    }
    const aclError status = aclmdlAddDatasetBuffer(input ? inputs_ : outputs_, data_buffer);
    if (status != ACL_SUCCESS) {
      aclDestroyDataBuffer(data_buffer);
      *error = "aclmdlAddDatasetBuffer failed with ACL error " + std::to_string(status);
      return false;
    }
    (input ? input_buffers_ : output_buffers_).push_back(data_buffer);
    return true;
  }

  // Append the next slot of a first execution or re-point an existing one.
  bool Update(bool input, size_t index, void *device_data, size_t size, std::string *error) {
    std::vector<aclDataBuffer *> &slots = input ? input_buffers_ : output_buffers_;
    if (index == slots.size()) {
      return Add(input, device_data, size, error);
    }
    if (index > slots.size()) {
      *error = "invocation slot added out of order";
      return false;
    }
    if (aclUpdateDataBuffer(slots[index], device_data, size) != ACL_SUCCESS) {
      *error = "aclUpdateDataBuffer failed";
      return false;
    }
    return true;
  }

  bool SetTensorDesc(bool input, size_t index, aclDataType data_type, const int64_t *dimensions, size_t rank,
                     std::string *error) {
    if (rank > static_cast<size_t>(std::numeric_limits<int>::max())) {
      *error = "tensor rank is too large for aclCreateTensorDesc";
      return false;
    }
    aclTensorDesc *descriptor = aclCreateTensorDesc(data_type, static_cast<int>(rank), dimensions, ACL_FORMAT_ND);
    if (descriptor == nullptr) {
      *error = "aclCreateTensorDesc failed";
      return false;
    }
    const aclError status = aclmdlSetDatasetTensorDesc(input ? inputs_ : outputs_, descriptor, index);
    if (status != ACL_SUCCESS) {
      aclDestroyTensorDesc(descriptor);
      *error = "aclmdlSetDatasetTensorDesc failed with ACL error " + std::to_string(status);
      return false;
    }
    // ACL copies the descriptor on set; one descriptor is kept per slot so a
    // reused invocation replaces it on every execution.
    const size_t slot = (input ? 0 : 1) + 2 * index;
    if (slot_descriptors_[slot] != nullptr) {
      aclDestroyTensorDesc(slot_descriptors_[slot]);
    }
    slot_descriptors_[slot] = descriptor;
    return true;
  }

  void TrackDeviceBuffer(void *buffer) {
    device_buffers_.push_back(buffer);
  }

  aclmdlDataset *inputs() const {
    return inputs_;
  }

  aclmdlDataset *outputs() const {
    return outputs_;
  }

 private:
  void Destroy() {
    for (aclDataBuffer *buffer : input_buffers_) {
      if (buffer != nullptr) {
        aclDestroyDataBuffer(buffer);
      }
    }
    for (aclDataBuffer *buffer : output_buffers_) {
      if (buffer != nullptr) {
        aclDestroyDataBuffer(buffer);
      }
    }
    input_buffers_.clear();
    output_buffers_.clear();
    if (inputs_ != nullptr) {
      aclmdlDestroyDataset(inputs_);
      inputs_ = nullptr;
    }
    if (outputs_ != nullptr) {
      aclmdlDestroyDataset(outputs_);
      outputs_ = nullptr;
    }
    for (const auto &slot : slot_descriptors_) {
      if (slot.second != nullptr) {
        aclDestroyTensorDesc(slot.second);
      }
    }
    slot_descriptors_.clear();
    for (void *buffer : device_buffers_) {
      if (buffer != nullptr) {
        aclrtFree(buffer);
      }
    }
    device_buffers_.clear();
  }

  aclmdlDataset *inputs_ = nullptr;
  aclmdlDataset *outputs_ = nullptr;
  std::vector<aclDataBuffer *> input_buffers_;
  std::vector<aclDataBuffer *> output_buffers_;
  std::unordered_map<size_t, aclTensorDesc *> slot_descriptors_;
  std::vector<void *> device_buffers_;
};

}  // namespace executorch_npu
