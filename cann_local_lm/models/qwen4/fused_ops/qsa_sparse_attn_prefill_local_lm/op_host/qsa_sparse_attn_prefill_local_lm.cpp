// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include <algorithm>
#include "qwen4_qsa_prefill_contract.h"
#include "../op_kernel/qwen4_qk_int8_cube_tiling.h"
#include "../op_kernel/qwen4_fold_k8_half_context128_k_tiling.h"

namespace {
constexpr int64_t kHeads = 8;
constexpr int64_t kCausalRows = 16;
constexpr int64_t kMaxRows = 8192;

int64_t Attr(const gert::RuntimeAttrs* attributes, std::size_t index, int64_t defaultValue = 0)
{
    const auto* value = attributes ? attributes->GetInt(index) : nullptr;
    return value ? *value : defaultValue;
}

bool GetPlan(const gert::Shape* const * input, const gert::RuntimeAttrs* attributes, bool compactMaskKnown,
             bool compactMask, Qwen4FoldK8HalfContext128KTiling& plan)
{
    using namespace qwen4_qk;
    for (std::size_t i = 0; i < 10; ++i) {
        if (!input[i]) {
            return false;
        }
    }
    const int64_t headGroup = Attr(attributes, 0);
    const int64_t rawOffset = Attr(attributes, 1);
    const int64_t rawCount = Attr(attributes, 2);
    const int64_t products = Attr(attributes, 3, 2);
    const int64_t implicit = Attr(attributes, 4);
    if (products != 2 || implicit != 0) {
        return false;
    }
    if (input[1]->GetDimNum() != 3 || input[5]->GetDimNum() != 2) {
        return false;
    }

    const int64_t capacity = input[1]->GetDim(1);
    if (capacity < static_cast<int64_t>(kMinCapacity) || capacity > static_cast<int64_t>(kMaxCapacity) ||
        (capacity % static_cast<int64_t>(kCapacityAlign)) != 0) {
        return false;
    }

    const int64_t parent = input[5]->GetDim(0);
    const int64_t maskDim1 = input[5]->GetDim(1);
    if (parent <= 0 || parent > kMaxRows || parent % kCausalRows != 0) {
        return false;
    }

    constexpr auto kKeysPerWord = qwen4_qsa::kGroupsPerWord * qwen4_qsa::kGroupTokens;
    constexpr auto kWordsPerTile = qwen4_qsa::kGroupBudget / qwen4_qsa::kGroupsPerWord;
    const bool validCompactDim = (maskDim1 == static_cast<int64_t>(qwen4_qsa::kGroupBudget));
    const bool validBitmaskDim = (maskDim1 >= static_cast<int64_t>(kWordsPerTile)) &&
                                 (maskDim1 <= capacity / static_cast<int64_t>(kKeysPerWord)) &&
                                 ((maskDim1 % static_cast<int64_t>(kWordsPerTile)) == 0) &&
                                 (parent <= maskDim1 * static_cast<int64_t>(kKeysPerWord));
    if (compactMaskKnown) {
        if (compactMask ? !validCompactDim : !validBitmaskDim) {
            return false;
        }
    } else if (!validCompactDim && !validBitmaskDim) {
        return false;
    }

    const bool is3DTokenMajor = (*input[0] == gert::Shape({parent, 2 * kHeads, kWidth}));
    const bool is4DHeadMajor = (*input[0] == gert::Shape({1, 2 * kHeads, parent, kWidth}));
    if (!is3DTokenMajor && !is4DHeadMajor) {
        return false;
    }

    int64_t offset = rawOffset;
    int64_t count = rawCount;
    if (is3DTokenMajor && count == 0) {
        offset = 0;
        count = parent;
    }
    if (count < kCausalRows || count > kMaxRows || count % kCausalRows != 0 || offset < 0 || offset > parent ||
        offset % kCausalRows != 0 || count > parent - offset) {
        return false;
    }
    if (!is3DTokenMajor && (headGroup < 0 || headGroup > 1)) {
        return false;
    }
    if (*input[1] != gert::Shape({kPlanes, capacity, kWidth}) || *input[2] != gert::Shape({4, capacity}) ||
        *input[3] != gert::Shape({2}) || *input[4] != gert::Shape({1, 2, capacity, kWidth}) ||
        *input[6] != gert::Shape({1}) || *input[7] != gert::Shape({2, parent, kWidth}) ||
        *input[8] != gert::Shape({2, parent, kWidth}) || *input[9] != gert::Shape({8})) {
        return false;
    }

    const uint32_t effHeadGroup = is3DTokenMajor ? 0U : static_cast<uint32_t>(headGroup);
    uint32_t flags = 0U;
    if (is3DTokenMajor) {
        flags |= qwen4_fold_flags::kTokenMajor;
    }
    if (compactMaskKnown && compactMask) {
        flags |= qwen4_fold_flags::kCompactMask;
    }
    plan = {
        static_cast<uint32_t>(count),
        static_cast<uint32_t>(parent),
        static_cast<uint32_t>(offset),
        effHeadGroup * static_cast<uint32_t>(capacity),
        static_cast<uint32_t>(products),
        effHeadGroup * static_cast<uint32_t>(kHeads),
        static_cast<uint32_t>(implicit),
        static_cast<uint32_t>(maskDim1),
        flags,
        static_cast<uint32_t>(capacity),
    };
    return true;
}
} // namespace

namespace optiling {
static ge::graphStatus Tile(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* input[10];
    for (std::size_t i = 0; i < 10; ++i) {
        const auto* shape = context->GetInputShape(i);
        input[i] = shape ? &shape->GetStorageShape() : nullptr;
    }
    const auto* maskDesc = context->GetInputDesc(5);
    if (maskDesc == nullptr) {
        OP_LOGE(context, "mask input desc is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto maskDtype = maskDesc->GetDataType();
    if (maskDtype != ge::DT_INT32 && maskDtype != ge::DT_UINT16) {
        OP_LOGE(context, "mask dtype must be DT_INT32 or DT_UINT16");
        return ge::GRAPH_FAILED;
    }
    const bool compactMask = (maskDtype == ge::DT_UINT16);
    auto* plan = context->GetTilingData<Qwen4FoldK8HalfContext128KTiling>();
    if (!plan) {
        OP_LOGE(context, "GetTilingData returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *plan = {};
    if (!GetPlan(input, context->GetAttrs(), true, compactMask, *plan)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    if (context->SetBlockDim(std::min(1U, coreNum)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    auto* ws = context->GetWorkspaceSizes(1);
    if (ws == nullptr) {
        OP_LOGE(context, "GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static graphStatus Infer(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("QsaSparseAttnPrefillLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* input[10];
    for (std::size_t i = 0; i < 10; ++i) {
        input[i] = context->GetInputShape(i);
    }
    auto* output = context->GetOutputShape(0);
    Qwen4FoldK8HalfContext128KTiling plan{};
    if (!output || !GetPlan(input, context->GetAttrs(), false, false, plan)) {
        OP_LOGE(context, "invalid input shape");
        return GRAPH_FAILED;
    }
    if ((plan.layoutFlags & qwen4_fold_flags::kTokenMajor) != 0U) {
        *output = gert::Shape({plan.rows, 2 * kHeads, qwen4_qk::kWidth});
    } else {
        *output = gert::Shape({1, kHeads, plan.rows, qwen4_qk::kWidth});
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("QsaSparseAttnPrefillLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto maskDtype = context->GetInputDataType(5);
    if (context->GetInputDataType(0) != DT_FLOAT16 || context->GetInputDataType(1) != DT_INT8 ||
        context->GetInputDataType(2) != DT_FLOAT || context->GetInputDataType(3) != DT_INT32 ||
        context->GetInputDataType(4) != DT_INT8 || (maskDtype != DT_INT32 && maskDtype != DT_UINT16) ||
        context->GetInputDataType(6) != DT_INT64 || context->GetInputDataType(7) != DT_FLOAT16 ||
        context->GetInputDataType(8) != DT_FLOAT16 || context->GetInputDataType(9) != DT_INT32) {
        OP_LOGE(context, "invalid input data type");
        return GRAPH_FAILED;
    }
    if (context->SetOutputDataType(0, DT_FLOAT16) != GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return GRAPH_FAILED;
    }
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class QsaSparseAttnPrefillLocalLM : public OpDef {
public:
    explicit QsaSparseAttnPrefillLocalLM(const char* name) : OpDef(name)
    {
        Input("query")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("packed_key")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT8, ge::DT_INT8})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("key_scale")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("anchor")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("value").ParamType(REQUIRED).DataType({ge::DT_INT8, ge::DT_INT8}).Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_UINT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("valid_kv_length")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT64, ge::DT_INT64})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("fresh_key")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("fresh_value")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Input("kv_sync")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Output("attention")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND});
        Attr("head_group").AttrType(OPTIONAL).Int(0);
        Attr("query_offset").AttrType(OPTIONAL).Int(0);
        Attr("query_count").AttrType(OPTIONAL).Int(0);
        Attr("products").AttrType(OPTIONAL).Int(2);
        Attr("implicit_causal").AttrType(OPTIONAL).Int(0);
        SetInferShape(ge::Infer).SetInferDataType(ge::InferType);
        AICore().SetTiling(optiling::Tile);
        AICore().AddConfig("kirinx90");
    }
};
OP_ADD(QsaSparseAttnPrefillLocalLM);
} // namespace ops
