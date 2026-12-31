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

struct EpairGatherTiling {
    uint32_t rows;
    uint32_t count;
    uint32_t rowBytes;
    uint32_t blocks;
};
static_assert(sizeof(EpairGatherTiling) == 16U);

namespace {
bool Chunk(int64_t m) { return m == 128 || m == 256 || m == 512 || m == 1024 || m == 2048 || m == 4096 || m == 8192; }

bool Parse(const gert::Shape& x, const gert::Shape& indices, gert::Shape& y, EpairGatherTiling& tile)
{
    if (indices.GetDimNum() != 1 || x.GetDimNum() == 0) {
        return false;
    }
    const int64_t m = x.GetDim(0);
    const int64_t n = indices.GetDim(0);
    uint32_t bytes = 0;
    if (x == gert::Shape({262144, 128}) &&
        (n == 1 || n == 4 || n == 32 || n == 64 || n == 256 || n == 2048 || Chunk(n))) {
        y = gert::Shape({n, 128});
        bytes = 256;
    } else if (x.GetDimNum() == 1 && ((m == 262144 && (n == 1 || Chunk(n * 4))) || (Chunk(m) && n == m / 4))) {
        y = gert::Shape({n});
        bytes = 4;
    } else if (n == 1 && x == gert::Shape({4, 8192, 4})) {
        y = gert::Shape({1, 8192, 4});
        bytes = 8192 * 4 * 2;
    } else if (n == 1 && x == gert::Shape({4, 32, 128, 128})) {
        y = gert::Shape({1, 32, 128, 128});
        bytes = 32 * 128 * 128 * 4;
    } else if (n == 1 && Chunk(m) && x == gert::Shape({m, 8192})) {
        y = gert::Shape({1, 8192});
        bytes = 8192 * 2;
    } else if (n == 1 && x.GetDimNum() == 2 && x.GetDim(1) == 1536 && m >= 4 && m <= 262147) {
        // Packed FP16 draft table: three header rows followed by 12-bit indices.
        y = gert::Shape({1, 2048});
        bytes = 3072;
    } else if (n == 1 && x.GetDimNum() == 2 && x.GetDim(1) == 2048 && m >= 1 && m <= 262144) {
        y = gert::Shape({1, 2048});
        bytes = 2048 * 2;
    } else {
        return false;
    }
    const uint32_t blocks = (bytes == 256 && n > 1) || bytes >= 65536 ? 4U : 1U;
    tile = {static_cast<uint32_t>(m), static_cast<uint32_t>(n), bytes, blocks};
    return true;
}

ge::graphStatus InferGatherShape(gert::InferShapeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("GatherLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (!c->GetInputShape(0) || !c->GetInputShape(1) || !c->GetOutputShape(0)) {
        OP_LOGE(c, "input or output shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    EpairGatherTiling tile{};
    if (!Parse(*c->GetInputShape(0), *c->GetInputShape(1), *c->GetOutputShape(0), tile)) {
        OP_LOGE(c, "invalid input shape");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferGatherType(gert::InferDataTypeContext* c)
{
    if (c == nullptr) {
        OP_LOGE("GatherLocalLM", "context is nullptr");
        return ge::GRAPH_FAILED;
    }
    if (c->GetInputDataType(1) != ge::DT_INT32) {
        OP_LOGE(c, "expected DT_INT32 indices");
        return ge::GRAPH_FAILED;
    }
    const auto type = c->GetInputDataType(0);
    if (type != ge::DT_FLOAT16 && type != ge::DT_FLOAT && type != ge::DT_INT32) {
        OP_LOGE(c, "invalid input data type");
        return ge::GRAPH_FAILED;
    }
    if (c->SetOutputDataType(0, type) != ge::GRAPH_SUCCESS) {
        OP_LOGE(c, "SetOutputDataType failed");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TileGather(gert::TilingContext* c)
{
    uint32_t coreNum = 0U;
    if (!qwen4_host::ValidatePlatformCoreNum(c, coreNum)) {
        return ge::GRAPH_FAILED;
    }
    static_cast<void>(coreNum);
    if (!c->GetInputShape(0) || !c->GetInputShape(1) || !c->GetOutputShape(0)) {
        OP_LOGE(c, "input or output shape is nullptr");
        return ge::GRAPH_FAILED;
    }
    auto* tile = c->GetTilingData<EpairGatherTiling>();
    auto* ws = c->GetWorkspaceSizes(1);
    if (!tile || !ws) {
        OP_LOGE(c, "GetTilingData or GetWorkspaceSizes returned nullptr");
        return ge::GRAPH_FAILED;
    }
    *tile = {};
    const auto& x = c->GetInputShape(0)->GetStorageShape();
    gert::Shape y;
    if (!Parse(x, c->GetInputShape(1)->GetStorageShape(), y, *tile) || c->GetOutputShape(0)->GetStorageShape() != y) {
        OP_LOGE(c, "invalid tiling shapes");
        return ge::GRAPH_FAILED;
    }
    const auto type = x.GetDimNum() == 1 ? ge::DT_INT32 : (x.GetDimNum() == 4 ? ge::DT_FLOAT : ge::DT_FLOAT16);
    const auto* input = c->GetInputDesc(0);
    const auto* index = c->GetInputDesc(1);
    const auto* out = c->GetOutputDesc(0);
    if (!input || !index || !out || input->GetDataType() != type || out->GetDataType() != type ||
        index->GetDataType() != ge::DT_INT32 || input->GetStorageFormat() != ge::FORMAT_ND ||
        index->GetStorageFormat() != ge::FORMAT_ND || out->GetStorageFormat() != ge::FORMAT_ND) {
        OP_LOGE(c, "invalid input or output descriptor");
        return ge::GRAPH_FAILED;
    }
    ws[0] = 0U;
    // Kernel Supported() requires GetBlockNum() == tile->blocks (1 or 4 fixed logical blocks).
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
class GatherLocalLM : public OpDef {
public:
    explicit GatherLocalLM(const char* name) : OpDef(name)
    {
        Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_INT32, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        Input("indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_INT32, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND});
        SetInferShape(InferGatherShape).SetInferDataType(InferGatherType);
        AICore().SetTiling(TileGather).AddConfig("kirinx90");
    }
};
OP_ADD(GatherLocalLM);
} // namespace ops
