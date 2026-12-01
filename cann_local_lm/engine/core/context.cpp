// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "core/context.h"

#include <utility>

namespace cann_local_lm::engine {

class ContextImpl {
public:
    ContextId id;
    explicit ContextImpl(ContextId cid) : id(cid) {}
};

bool ContextId::operator==(const ContextId& other) const noexcept { return value == other.value; }
bool ContextId::operator!=(const ContextId& other) const noexcept { return value != other.value; }
bool ContextId::operator<(const ContextId& other) const noexcept { return value < other.value; }
ContextId::operator bool() const noexcept { return value != 0; }

Context::Context() noexcept = default;
Context::Context(const Context&) noexcept = default;
Context& Context::operator=(const Context&) noexcept = default;
Context::Context(Context&&) noexcept = default;
Context& Context::operator=(Context&&) noexcept = default;
Context::~Context() = default;

Context::Context(std::shared_ptr<ContextImpl> impl) : impl_(std::move(impl)) {}

ContextId Context::id() const noexcept { return impl_ ? impl_->id : ContextId{}; }

Context::operator bool() const noexcept { return static_cast<bool>(impl_); }

Context Context::CreateWithId(ContextId id) { return Context(std::make_shared<ContextImpl>(id)); }

} // namespace cann_local_lm::engine
