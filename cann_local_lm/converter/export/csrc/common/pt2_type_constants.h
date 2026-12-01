// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#pragma once

#include <cstddef>
#include <cstdint>

namespace td {

namespace pt2 {
constexpr int64_t kDtypeByte = 1;
constexpr int64_t kDtypeChar = 2;
constexpr int64_t kDtypeShort = 3;
constexpr int64_t kDtypeInt = 4;
constexpr int64_t kDtypeLong = 5;
constexpr int64_t kDtypeHalf = 6;
constexpr int64_t kDtypeFloat = 7;
constexpr int64_t kDtypeDouble = 8;
constexpr int64_t kDtypeBool = 12;
constexpr int64_t kDtypeBFloat16 = 13;
constexpr int64_t kDtypeUInt16 = 28;
// Synthesized dtype for CANN-only uint64 payloads (QuantBatchMatmulV4 x2_scale,
// deq scale u64 bit-pattern). torch has no uint64 ScalarType; 100 stays outside
// the torch ScalarType range so it can never collide with a real torch dtype.
constexpr int64_t kDtypeUInt64Synth = 100;

constexpr int64_t kLayoutStrided = 7;
} // namespace pt2

enum class NodeInputKind {
    Tensor,
    TensorList,
    Operator,
    None,
    ScalarInt,
    ScalarFloat,
    ScalarBool,
    ScalarListInt,
    ScalarListFloat,
    ScalarListBool,
    ScalarString,
    Enum,
    SymInt,
    SymFloat,
    SymBool,
    SymListInt,
    SymListFloat,
    SymListBool
};

inline const char* NodeInputKindToString(NodeInputKind kind)
{
    switch (kind) {
        case NodeInputKind::Tensor:
            return "Tensor";
        case NodeInputKind::TensorList:
            return "TensorList";
        case NodeInputKind::Operator:
            return "Operator";
        case NodeInputKind::None:
            return "None";
        case NodeInputKind::ScalarInt:
            return "ScalarInt";
        case NodeInputKind::ScalarFloat:
            return "ScalarFloat";
        case NodeInputKind::ScalarBool:
            return "ScalarBool";
        case NodeInputKind::ScalarListInt:
            return "ScalarListInt";
        case NodeInputKind::ScalarListFloat:
            return "ScalarListFloat";
        case NodeInputKind::ScalarListBool:
            return "ScalarListBool";
        case NodeInputKind::ScalarString:
            return "ScalarString";
        case NodeInputKind::Enum:
            return "Enum";
        case NodeInputKind::SymInt:
            return "SymInt";
        case NodeInputKind::SymFloat:
            return "SymFloat";
        case NodeInputKind::SymBool:
            return "SymBool";
        case NodeInputKind::SymListInt:
            return "SymListInt";
        case NodeInputKind::SymListFloat:
            return "SymListFloat";
        case NodeInputKind::SymListBool:
            return "SymListBool";
    }
    return "Unknown";
}

inline bool IsScalarKind(NodeInputKind kind)
{
    return kind == NodeInputKind::ScalarInt || kind == NodeInputKind::ScalarFloat ||
           kind == NodeInputKind::ScalarBool || kind == NodeInputKind::ScalarListInt ||
           kind == NodeInputKind::ScalarListFloat || kind == NodeInputKind::ScalarListBool ||
           kind == NodeInputKind::ScalarString || kind == NodeInputKind::Enum;
}

inline bool IsSymKind(NodeInputKind kind)
{
    return kind == NodeInputKind::SymInt || kind == NodeInputKind::SymFloat || kind == NodeInputKind::SymBool ||
           kind == NodeInputKind::SymListInt || kind == NodeInputKind::SymListFloat ||
           kind == NodeInputKind::SymListBool;
}

} // namespace td
