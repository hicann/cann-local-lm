// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "qwen4_qsa_decode_contract.h"
#include "qwen4_host_utils.h"
#include "../op_kernel/qwen4_qsa_index_topk_decode_fused_tiling.h"
#include "register/op_def_registry.h"

#include <cmath>
#include <cstdint>

namespace {
using namespace qwen4_qsa;

constexpr int64_t kMinCapacity = 2048;
constexpr int64_t kMaxCapacity = static_cast<int64_t>(kMaxContext);
constexpr int64_t kCapacityAlign = 2048;

template <typename InputFn>
bool ValidateGeometry(InputFn input, const gert::RuntimeAttrs* attrs, QsaIndexTopkDecodeFusedTiling& plan)
{
    const auto* eps = attrs ? attrs->GetFloat(0) : nullptr;
    if (!eps || !std::isfinite(*eps) || *eps <= 0.0f) {
        return false;
    }
    const auto* keyCodes = input(10);
    if (!keyCodes || keyCodes->GetDimNum() != 3) {
        return false;
    }
    const int64_t capacity = keyCodes->GetDim(1);
    if (capacity < kMinCapacity || capacity > kMaxCapacity || (capacity % kCapacityAlign) != 0) {
        return false;
    }
    const int64_t groups = capacity / static_cast<int64_t>(kGroupTokens);
    const gert::Shape expected[] = {
        gert::Shape({16, 128}),
        gert::Shape({4, 128}),
        gert::Shape({4, 128}),
        gert::Shape({1, 128}),
        gert::Shape({128}),
        gert::Shape({groups, 128}),
        gert::Shape({2}),
        gert::Shape({8, 256}),
        gert::Shape({8, 256}),
        gert::Shape({1, 2, capacity, 256}),
        gert::Shape({2, capacity, 256}),
        gert::Shape({4, capacity}),
        gert::Shape({4, 16, 256}),
        gert::Shape({4, 4096}),
    };
    for (uint32_t i = 0U; i < 14U; ++i) {
        const auto* shape = input(i);
        if (!shape || *shape != expected[i]) {
            return false;
        }
    }
    plan = {4U, static_cast<uint32_t>(groups), *eps, 0U};
    return true;
}

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("QsaDecodeFusedLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    auto* y = context->GetOutputShape(0);
    auto* scale = context->GetOutputShape(1);
    auto* ckpt = context->GetOutputShape(2);
    QsaIndexTopkDecodeFusedTiling plan{};
    if (!y || !scale || !ckpt ||
        !ValidateGeometry([context](uint32_t i) { return context->GetInputShape(i); }, context->GetAttrs(), plan)) {
        OP_LOGE(context, "invalid input shape or attrs");
        return ge::GRAPH_FAILED;
    }
    *y = gert::Shape({4, 4096});
    *scale = gert::Shape({4});
    *ckpt = gert::Shape({5, 4, 128});
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        OP_LOGE("QsaDecodeFusedLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    constexpr ge::DataType expected[] = {
        ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT32,
        ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_INT8,    ge::DT_INT8,    ge::DT_FLOAT,   ge::DT_FLOAT16, ge::DT_FLOAT16,
    };
    for (uint32_t i = 0U; i < 14U; ++i) {
        if (context->GetInputDataType(i) != expected[i]) {
            OP_LOGE(context, "invalid input dtype");
            return ge::GRAPH_FAILED;
        }
    }
    if (context->SetOutputDataType(0, ge::DT_INT8) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(1, ge::DT_FLOAT) != ge::GRAPH_SUCCESS ||
        context->SetOutputDataType(2, ge::DT_FLOAT16) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(context, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    static_cast<void>(coreNum);
    auto* plan = context->GetTilingData<QsaIndexTopkDecodeFusedTiling>();
    auto* ws = context->GetWorkspaceSizes(1);
    if (!plan || !ws) {
        OP_LOGE(context, "GetTilingData or GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    if (!ValidateGeometry(
            [context](uint32_t i) -> const gert::Shape* {
                const auto* s = context->GetInputShape(i);
                return s ? &s->GetStorageShape() : nullptr;
            },
            context->GetAttrs(), *plan)) {
        OP_LOGE(context, "invalid tiling parameters");
        return ge::GRAPH_FAILED;
    }
    if (context->SetBlockDim(1U) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "SetBlockDim failed");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace ops {
class QsaDecodeFusedLocalLM : public OpDef {
public:
    explicit QsaDecodeFusedLocalLM(const char* name) : OpDef(name)
    {
        Input("index_query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("raw").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("tail").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("group_rotary").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("gain").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("history").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("extent").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        Input("key_update").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("value_update").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("draft_value").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("draft_key_codes").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Input("draft_key_scales").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Input("query").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Input("gate").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Output("y").ParamType(REQUIRED).DataType({ge::DT_INT8}).Format({ge::FORMAT_ND});
        Output("scale").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        Output("tail_checkpoints").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        Attr("epsilon").AttrType(REQUIRED).Float();
        SetInferShape(InferShape).SetInferDataType(InferDataType);
        AICore().SetTiling(TilingFunc).AddConfig("kirinx90");
    }
};
OP_ADD(QsaDecodeFusedLocalLM);
} // namespace ops
