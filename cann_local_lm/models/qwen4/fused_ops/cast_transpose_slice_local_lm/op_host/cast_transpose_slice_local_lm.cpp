// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "register/op_def_registry.h"
#include "qwen4_host_utils.h"
#include <cstdint>

struct EpairTransferTiling {
    uint32_t rows, width, offset, blocks;
};

namespace {
bool Gear(int64_t m) { return m == 128 || m == 256 || m == 512 || m == 1024 || m == 2048 || m == 4096 || m == 8192; }

bool Plan(const gert::Shape& x, gert::Shape& y, ge::DataType& src, ge::DataType& dst, EpairTransferTiling& t)
{
    if (x.GetDimNum() < 1) {
        return false;
    }
    const auto m = x.GetDim(0);
    src = dst = ge::DT_FLOAT16;
    if (x.GetDimNum() == 1 && (m == 1 || m == 4 || Gear(m))) {
        src = dst = ge::DT_INT32;
        y = gert::Shape({1});
        t = {1, 1, 0, 1};
    } else if (x == gert::Shape({4, 8192})) {
        y = gert::Shape({3, 8192});
        t = {1, 24576, 0, 1};
    } else if (x == gert::Shape({16, 2048})) {
        y = gert::Shape({4, 2048});
        t = {1, 8192, 0, 1};
    } else if (x == gert::Shape({5, 4, 128})) {
        y = gert::Shape({1, 4, 128});
        t = {1, 512, 2048, 1};
    } else if (x == gert::Shape({4, 8192, 4})) {
        y = gert::Shape({1, 8192, 4});
        t = {1, 32768, 0, 1};
    } else if (x == gert::Shape({16, 256})) {
        y = gert::Shape({1, 256});
        t = {1, 256, 0, 1};
    } else if (x.GetDimNum() == 3 && x.GetDim(2) == 256 &&
               ((Gear(m) && x.GetDim(1) == 16) || (m == 16 && Gear(x.GetDim(1))))) {
        y = gert::Shape({x.GetDim(1), m, 256});
        t = {static_cast<uint32_t>(m), static_cast<uint32_t>(x.GetDim(1)), 0, 4};
    } else if (x.GetDimNum() == 2 && Gear(m) && x.GetDim(1) == 256) {
        y = x;
        dst = ge::DT_FLOAT;
        t = {static_cast<uint32_t>(m), 256, 0, 4};
    } else if ((x.GetDimNum() == 2 && Gear(m) && x.GetDim(1) == 8) || x == gert::Shape({1, 32, 128, 128})) {
        y = x;
        src = ge::DT_FLOAT;
        t = {static_cast<uint32_t>(x.GetShapeSize() / 8), 8, 0, 4};
    } else {
        return false;
    }
    return true;
}

ge::graphStatus Infer(gert::InferShapeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("CastTransposeSliceLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    EpairTransferTiling t{};
    ge::DataType src = ge::DT_UNDEFINED;
    ge::DataType dst = ge::DT_UNDEFINED;
    if (!c->GetInputShape(0) || !c->GetOutputShape(0) ||
        !Plan(*c->GetInputShape(0), *c->GetOutputShape(0), src, dst, t)) {
        OP_LOGE(c, "invalid input or output shape");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Type(gert::InferDataTypeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("CastTransposeSliceLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto inType = c->GetInputDataType(0);
    if (inType != ge::DT_INT32 && inType != ge::DT_FLOAT && inType != ge::DT_FLOAT16) {
        OP_LOGE(c, "invalid input data type");
        return ge::GRAPH_FAILED;
    }
    if (!c->GetAttrs()) {
        OP_LOGE(c, "GetAttrs returned nullptr");
        return ge::GRAPH_FAILED;
    }
    const auto* type = c->GetAttrs()->GetInt(0);
    if (!type || (*type != ge::DT_INT32 && *type != ge::DT_FLOAT && *type != ge::DT_FLOAT16)) {
        OP_LOGE(c, "invalid output_type attribute");
        return ge::GRAPH_FAILED;
    }
    if (c->SetOutputDataType(0, static_cast<ge::DataType>(*type)) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tile(gert::TilingContext* c)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(c, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    static_cast<void>(coreNum);
    if (!c->GetInputShape(0) || !c->GetOutputShape(0) || !c->GetInputDesc(0) || !c->GetOutputDesc(0)) {
        OP_LOGE(c, "input or output descriptor/shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    auto* t = c->GetTilingData<EpairTransferTiling>();
    auto* ws = c->GetWorkspaceSizes(1);
    if (!t || !ws) {
        OP_LOGE(c, "GetTilingData or GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *t = {};
    gert::Shape y;
    ge::DataType src = ge::DT_UNDEFINED;
    ge::DataType dst = ge::DT_UNDEFINED;
    if (!Plan(c->GetInputShape(0)->GetStorageShape(), y, src, dst, *t) ||
        c->GetOutputShape(0)->GetStorageShape() != y || c->GetInputDesc(0)->GetDataType() != src ||
        c->GetOutputDesc(0)->GetDataType() != dst || c->GetInputDesc(0)->GetStorageFormat() != ge::FORMAT_ND ||
        c->GetOutputDesc(0)->GetStorageFormat() != ge::FORMAT_ND) {
        OP_LOGE(c, "invalid tiling shape, dtype, or format");
        return ge::GRAPH_FAILED;
    }
    const auto* slot = c->GetAttrs() ? c->GetAttrs()->GetInt(1) : nullptr;
    if (t->width == 8192) {
        if (!slot || (*slot != 0 && *slot != 4 && *slot != 8 && *slot != 12)) {
            OP_LOGE(c, "invalid tail_slot attribute for width 8192");
            return ge::GRAPH_FAILED;
        }
        t->offset = static_cast<uint32_t>(*slot) * 2048U;
    } else if (!slot || (*slot != 1 && *slot != 4)) {
        OP_LOGE(c, "invalid tail_slot attribute");
        return ge::GRAPH_FAILED;
    }
    if (t->width == 512 && t->rows == 1) {
        t->offset = static_cast<uint32_t>(*slot) * t->width;
    }
    ws[0] = 0U;
    // Kernel branches on exact logical block count t->blocks (1 or 4).
    if (c->SetBlockDim(t->blocks) != ge::GRAPH_SUCCESS) {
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
class CastTransposeSliceLocalLM : public OpDef {
public:
    explicit CastTransposeSliceLocalLM(const char* name) : OpDef(name)
    {
        Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        Attr("output_type").AttrType(REQUIRED).Int();
        Attr("tail_slot").AttrType(REQUIRED).Int();
        SetInferShape(Infer).SetInferDataType(Type);
        AICore().SetTiling(Tile).AddConfig("kirinx90");
    }
};
OP_ADD(CastTransposeSliceLocalLM);
} // namespace ops
