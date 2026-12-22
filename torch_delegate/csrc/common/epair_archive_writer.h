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

#include <cstddef>
#include <memory>

#include "torch_delegate/td_types.h"

namespace td {

// deployable.epair 写入器：封装 caffe2::serialize::PyTorchStreamWriter，与 Python 侧
// PT2ArchiveWriter 同底层 ZIP/PT2 格式。
class EpairArchiveWriter {
 public:
  static Status Create(const char *output_path, std::unique_ptr<EpairArchiveWriter> &out);
  ~EpairArchiveWriter();

  EpairArchiveWriter(const EpairArchiveWriter &) = delete;
  EpairArchiveWriter &operator=(const EpairArchiveWriter &) = delete;

  // 继承 source 归档条目：固定跳过旧 manifest 与 writer 自管的 PT2 元数据条目；
  // keep_weights=false 时额外跳过 data/weights/**、data/constants/**（ge_aot：权重已固化进 OM / 外置条目）。
  Status CopyFrom(const char *source_path, bool keep_weights = true);
  Status WriteRecord(const char *name, const void *data, size_t size);
  Status Finish();

  const char *Path() const noexcept;

 private:
  struct Impl;
  explicit EpairArchiveWriter(std::unique_ptr<Impl> impl);

  std::unique_ptr<Impl> impl_;
};

}  // namespace td
