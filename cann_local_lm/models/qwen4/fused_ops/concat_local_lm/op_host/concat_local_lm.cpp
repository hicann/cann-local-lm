// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include "qwen4_qsa_prefill_contract.h"
#include <cstdint>

struct EpairJoinTiling {
    uint32_t count;
    uint32_t outer;
    uint32_t bytes;
    uint32_t blocks;
};
static_assert(sizeof(EpairJoinTiling) == 16U);

namespace {
bool JoinShape(const gert::Shape& x, const gert::RuntimeAttrs* attrs, gert::Shape& y, EpairJoinTiling& tile)
{
    const auto* count = attrs ? attrs->GetAttrPointer<int64_t>(0) : nullptr;
    const auto* axis = attrs ? attrs->GetAttrPointer<int64_t>(1) : nullptr;
    if (!count || !axis || *count < 2 || *count > 16 || *axis < 0 || *axis >= int64_t(x.GetDimNum())) {
        return false;
    }
    const int64_t n = *count;
    const int64_t a = *axis;
    const int64_t m = x.GetDim(0);
    if (x.GetDimNum() == 1 && a == 0 && ((n == 10 && (m == 8 || m == 128)) || ((n == 2 || n == 3) && m == 1))) {
        y = gert::Shape({m * n});
    } else if (x.GetDimNum() == 2) {
        const int64_t width = x.GetDim(1);
        const bool rows = m == 1 || m == 4 || m == 128 || m == 256 || m == 512 || m == 1024 || m == 2048 || m == 4096 ||
                          m == 8192;
        if (a == 1 && n == 4 && rows && width == 2048) {
            y = gert::Shape({m, 8192});
        } else if (a == 0 && n == 2 && m == 1 && width == 8192) {
            y = gert::Shape({4, 8192});
            tile = {2, 1, 16384, 4};
            return true;
        } else if (a == 0 && n == 3 && m == 1 && width == 2048) {
            y = gert::Shape({3, 2048});
            tile = {3, 1, 4096, 1};
            return true;
        } else if (a == 0 && (n == 2 || n == 4) && rows && width == 2048) {
            y = gert::Shape({m * n, width});
        } else if (a == 0 && ((n == 16 && m == 1 && width == 8192) || (n == 4 && m == 4 && width == 128) ||
                              (n == 2 && m == 8 && (width == 2112 || width == 256)))) {
            y = gert::Shape({16, width});
        } else {
            return false;
        }
    } else if (a == 0 && (n == 2 || n == 4) && x == gert::Shape({2048, 32, 128})) {
        y = gert::Shape({m * n, 32, 128});
    } else if (a == 0 && n == 4 &&
               x == gert::Shape({qwen4_qsa::kMaxRows / n, qwen4_qsa::kQueryHeads, qwen4_qsa::kHeadWidth})) {
        y = gert::Shape({m * n, x.GetDim(1), x.GetDim(2)});
    } else if (a == 0 && n == 10 && x == gert::Shape({1, 32, 128, 128})) {
        y = gert::Shape({10, 32, 128, 128});
    } else if (x.GetDimNum() == 4 && m == 1 && x.GetDim(3) == 256) {
        const int64_t length = x.GetDim(2);
        if (a == 1 && n == 2 && x.GetDim(1) == 8 && (length == 128 || length == 512)) {
            y = gert::Shape({1, 16, length, 256});
        } else if (a == 2 && (n == 2 || n == 4 || n == 8 || n == 16) && x.GetDim(1) == 16 && length == 512) {
            y = gert::Shape({1, 16, length * n, 256});
        } else {
            return false;
        }
    } else {
        return false;
    }
    // One copy joins a contiguous input suffix. Prefix indices are independent.
    uint32_t outer = 1;
    uint32_t bytes = x.GetDimNum() == 1 ? sizeof(int32_t) : sizeof(uint16_t);
    for (uint32_t i = 0; i < x.GetDimNum(); ++i) {
        if (i < a) {
            outer *= x.GetDim(i);
        } else {
            bytes *= x.GetDim(i);
        }
    }
    tile = {static_cast<uint32_t>(n), outer, bytes, bytes == 4 ? 1U : 4U};
    return true;
}

// Verification prepends a single cached row to three rows of target residuals.
bool ValidPort(const gert::Shape& input, const gert::Shape& first, uint32_t index, const gert::RuntimeAttrs* attrs)
{
    const auto* count = attrs ? attrs->GetAttrPointer<int64_t>(0) : nullptr;
    if (index == 1 && first == gert::Shape({1, 8192}) && count && *count == 2) {
        return input == gert::Shape({3, 8192});
    }
    return input == first;
}

ge::graphStatus InferJoinShape(gert::InferShapeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("ConcatLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (!c->GetInputShape(0) || !c->GetOutputShape(0)) {
        OP_LOGE(c, "input or output shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto& x = *c->GetInputShape(0);
    for (uint32_t i = 1; i < 16; ++i) {
        if (!c->GetInputShape(i) || !ValidPort(*c->GetInputShape(i), x, i, c->GetAttrs())) {
            OP_LOGE(c, "invalid input port shape");
            return ge::GRAPH_FAILED;
        }
    }
    EpairJoinTiling tile{};
    if (!JoinShape(x, c->GetAttrs(), *c->GetOutputShape(0), tile)) {
        OP_LOGE(c, "invalid concat shape or attributes");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferJoinType(gert::InferDataTypeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("ConcatLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto type = c->GetInputDataType(0);
    if (type != ge::DT_FLOAT16 && type != ge::DT_INT32) {
        OP_LOGE(c, "invalid input data type");
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 1; i < 16; ++i) {
        if (c->GetInputDataType(i) != type) {
            OP_LOGE(c, "mismatched input data type");
            return ge::GRAPH_FAILED;
        }
    }
    if (c->SetOutputDataType(0, type) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TileJoin(gert::TilingContext* c)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(c, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    static_cast<void>(coreNum);
    if (!c->GetInputShape(0)) {
        OP_LOGE(c, "input 0 shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto& x = c->GetInputShape(0)->GetStorageShape();
    const auto type = x.GetDimNum() == 1 ? ge::DT_INT32 : ge::DT_FLOAT16;
    for (uint32_t i = 0; i < 16; ++i) {
        const auto* desc = c->GetInputDesc(i);
        const auto* shape = c->GetInputShape(i);
        if (!desc || desc->GetDataType() != type || desc->GetStorageFormat() != ge::FORMAT_ND || !shape ||
            !ValidPort(shape->GetStorageShape(), x, i, c->GetAttrs())) {
            OP_LOGE(c, "invalid input descriptor or shape");
            return ge::GRAPH_FAILED;
        }
    }
    auto* tile = c->GetTilingData<EpairJoinTiling>();
    auto* ws = c->GetWorkspaceSizes(1);
    const auto* out = c->GetOutputDesc(0);
    if (!tile || !ws || !out) {
        OP_LOGE(c, "GetTilingData, GetWorkspaceSizes, or GetOutputDesc returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *tile = {};
    gert::Shape y;
    if (out->GetDataType() != type || out->GetStorageFormat() != ge::FORMAT_ND ||
        !JoinShape(x, c->GetAttrs(), y, *tile) || !c->GetOutputShape(0) ||
        c->GetOutputShape(0)->GetStorageShape() != y) {
        OP_LOGE(c, "invalid output descriptor or concat tiling parameters");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0U;
    // The launch count must match the fixed logical block count in the tiling data.
    if (c->SetBlockDim(tile->blocks) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    if (c->SetTilingKey(0U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetTilingKey failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class ConcatLocalLM : public OpDef {
public:
    explicit ConcatLocalLM(const char* name) : OpDef(name)
    {
        for (const char* input :
             {"x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15"}) {
            Input(input)
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT16, ge::DT_INT32})
                .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        }
        Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_INT32}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Attr("count").AttrType(REQUIRED).Int();
        Attr("axis").AttrType(REQUIRED).Int();
        SetInferShape(InferJoinShape).SetInferDataType(InferJoinType);
        AICore().SetTiling(TileJoin).AddConfig("kirinx90");
    }
};
OP_ADD(ConcatLocalLM);
} // namespace ops
