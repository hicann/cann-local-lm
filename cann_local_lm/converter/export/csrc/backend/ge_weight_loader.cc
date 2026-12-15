// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

#include "backend/ge_weight_loader.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>

#include <nlohmann/json.hpp>

#include "common/abi_compat_utils.h"
#include "common/base64.h"
#include "common/logging/logging.h"
#include "common/pt2_type_constants.h"

namespace td {
namespace {

bool TryGetIntField(const OrderedJson& value, int64_t& out)
{
    if (value.is_number_integer()) {
        out = value.get<int64_t>();
        return true;
    }
    if (!value.is_object())
        return false;
    if (value.contains("as_int") && value["as_int"].is_number_integer()) {
        out = value["as_int"].get<int64_t>();
        return true;
    }
    if (value.contains("as_expr")) {
        out = -1;
        return true;
    }
    return false;
}

std::string ResolveLogicalName(const std::string& name,
                               const std::unordered_map<std::string, std::string>& placeholder_to_logical_name,
                               const std::unordered_map<std::string, TensorRecordInfo>& logical_name_to_record)
{
    if (logical_name_to_record.find(name) != logical_name_to_record.end()) {
        return name;
    }
    const auto it = placeholder_to_logical_name.find(name);
    return it == placeholder_to_logical_name.end() ? std::string() : it->second;
}

size_t Product(const std::vector<int64_t>& dims)
{
    if (dims.empty()) {
        return 1;
    }
    return static_cast<size_t>(std::accumulate(dims.begin(), dims.end(), int64_t{1}, std::multiplies<int64_t>()));
}

size_t ElementSizeForPt2Dtype(int64_t dtype)
{
    switch (dtype) {
        case pt2::kDtypeByte:
        case pt2::kDtypeChar:
        case pt2::kDtypeBool:
            return sizeof(uint8_t);
        case pt2::kDtypeShort:
        case pt2::kDtypeHalf:
        case pt2::kDtypeBFloat16:
        case pt2::kDtypeUInt16:
            return sizeof(uint16_t);
        case pt2::kDtypeInt:
            return sizeof(int32_t);
        case pt2::kDtypeLong:
            return sizeof(int64_t);
        case pt2::kDtypeUInt64Synth:
            return sizeof(uint64_t);
        case pt2::kDtypeFloat:
            return sizeof(float);
        case pt2::kDtypeDouble:
            return sizeof(double);
        default:
            return 0;
    }
}

int64_t Pt2DtypeFromGeString(const std::string& dtype, ValidationResult& result, const std::string& context)
{
    if (dtype == "DT_UINT8") {
        return pt2::kDtypeByte;
    }
    if (dtype == "DT_INT8") {
        return pt2::kDtypeChar;
    }
    if (dtype == "DT_INT16") {
        return pt2::kDtypeShort;
    }
    if (dtype == "DT_INT32") {
        return pt2::kDtypeInt;
    }
    if (dtype == "DT_INT64") {
        return pt2::kDtypeLong;
    }
    if (dtype == "DT_FLOAT16") {
        return pt2::kDtypeHalf;
    }
    if (dtype == "DT_FLOAT") {
        return pt2::kDtypeFloat;
    }
    if (dtype == "DT_DOUBLE") {
        return pt2::kDtypeDouble;
    }
    if (dtype == "DT_BOOL") {
        return pt2::kDtypeBool;
    }
    if (dtype == "DT_BF16") {
        return pt2::kDtypeBFloat16;
    }
    if (dtype == "DT_UINT16") {
        return pt2::kDtypeUInt16;
    }
    if (dtype == "DT_UINT64") {
        return pt2::kDtypeUInt64Synth;
    }
    AddError(result, "UNSUPPORTED_CONST_DTYPE", "Unsupported inline const dtype", context);
    return 0;
}

int64_t Pt2LayoutFromGeString(const std::string& layout, ValidationResult& result, const std::string& context)
{
    if (layout.empty() || layout == "ND") {
        return pt2::kLayoutStrided;
    }
    AddError(result, "UNSUPPORTED_CONST_LAYOUT", "Unsupported inline const layout", context);
    return 0;
}

// todo 这里还存在权重的拷贝，考虑优化掉
template <typename T>
TensorData DecodeBytesAs(const uint8_t* bytes, size_t byte_size)
{
    std::vector<T> values(byte_size / sizeof(T));
    if (!values.empty()) {
        std::memcpy(values.data(), bytes, byte_size);
    }
    return values;
}

TensorData DecodeTensorData(const uint8_t* bytes, size_t byte_size, int64_t pt2_dtype, ValidationResult& result,
                            const std::string& context)
{
    switch (pt2_dtype) {
        case pt2::kDtypeByte:
        case pt2::kDtypeBool:
            return DecodeBytesAs<uint8_t>(bytes, byte_size);
        case pt2::kDtypeChar:
            return DecodeBytesAs<int8_t>(bytes, byte_size);
        case pt2::kDtypeShort:
            return DecodeBytesAs<int16_t>(bytes, byte_size);
        case pt2::kDtypeInt:
            return DecodeBytesAs<int32_t>(bytes, byte_size);
        case pt2::kDtypeLong:
            return DecodeBytesAs<int64_t>(bytes, byte_size);
        case pt2::kDtypeUInt64Synth:
            return DecodeBytesAs<uint64_t>(bytes, byte_size);
        case pt2::kDtypeHalf:
        case pt2::kDtypeBFloat16:
        case pt2::kDtypeUInt16:
            return DecodeBytesAs<uint16_t>(bytes, byte_size);
        case pt2::kDtypeFloat:
            return DecodeBytesAs<float>(bytes, byte_size);
        case pt2::kDtypeDouble:
            return DecodeBytesAs<double>(bytes, byte_size);
        default:
            AddError(result, "UNSUPPORTED_WEIGHT_DTYPE", "Unsupported PT2 dtype", context);
            return std::monostate{};
    }
}

TensorHolder BuildTensorHolder(const std::vector<int64_t>& dims, int64_t dtype, int64_t layout, const uint8_t* bytes,
                               size_t byte_size, ValidationResult& result, const std::string& context,
                               const std::string& size_error_code)
{
    TensorHolder holder;
    holder.dims = dims;
    holder.datatype = dtype;
    holder.format = layout;
    const size_t element_size = ElementSizeForPt2Dtype(holder.datatype);
    if (element_size == 0) {
        AddError(result, "UNSUPPORTED_WEIGHT_DTYPE", "Unsupported PT2 dtype", context);
        return {};
    }
    const size_t expected_bytes = Product(holder.dims) * element_size;
    if (byte_size != expected_bytes) {
        AddError(result, size_error_code, "Tensor payload size does not match tensor metadata", context);
        return {};
    }
    holder.value = DecodeTensorData(bytes, byte_size, holder.datatype, result, context);
    if (!result.ok || !holder.HasValue()) {
        return {};
    }
    return holder;
}

std::vector<int64_t> ParseInlineConstDims(const OrderedJson& desc, ValidationResult& result, const std::string& context)
{
    if (!desc.contains("shape") || !desc["shape"].is_object()) {
        AddError(result, "MISSING_CONST_SHAPE", "Inline const tensor desc missing shape object", context);
        return {};
    }
    const auto& shape = desc["shape"];
    if (!shape.contains("dim")) {
        return {};
    }
    const auto& dim = shape["dim"];
    if (!dim.is_array()) {
        AddError(result, "INVALID_CONST_SHAPE", "Inline const shape.dim must be array", context);
        return {};
    }
    std::vector<int64_t> dims;
    dims.reserve(dim.size());
    for (const auto& item : dim) {
        if (item.is_string()) {
            int64_t value = 0;
            try {
                value = std::stoll(item.get<std::string>());
            } catch (const std::exception&) {
                AddError(result, "INVALID_CONST_SHAPE", "Invalid integer string in shape.dim", context);
                return {};
            }
            dims.push_back(value);
            continue;
        }
        int64_t value = 0;
        if (!TryGetIntField(item, value)) {
            AddError(result, "INVALID_CONST_SHAPE", "Expected integer element", context);
            return {};
        }
        dims.push_back(value);
    }
    return dims;
}
} // namespace

void BuildConsolidatedLookup(const ParsedModel& model, std::unordered_map<std::string, std::string>& out)
{
    for (const auto& spec : model.input_specs) {
        if (spec.kind == PlaceholderKind::Parameter || spec.kind == PlaceholderKind::Buffer ||
            spec.kind == PlaceholderKind::TensorConstant) {
            out[spec.placeholder_name] = spec.logical_name;
        }
    }
}

GeWeightLoader GeWeightLoader::Create(const std::string& weights_index_path, const ParsedModel& model,
                                      ValidationResult& result, const std::string& graph_name)
{
    GeWeightLoader loader;
    BuildConsolidatedLookup(model, loader.placeholder_to_logical_name_);
    loader.LoadConsolidated(weights_index_path, model, result, graph_name);

    for (const auto& [placeholder_name, logical_name] : loader.placeholder_to_logical_name_) {
        if (loader.logical_name_to_record_.find(logical_name) == loader.logical_name_to_record_.end()) {
            AddError(result, "MISSING_PLACEHOLDER_RECORD", "No weight/constant record for placeholder logical name",
                     placeholder_name);
        }
    }
    return loader;
}

void GeWeightLoader::LoadConsolidated(const std::string& weights_index_path, const ParsedModel& model,
                                      ValidationResult& result, const std::string& graph_name)
{
    // Parse weight_info.json
    std::ifstream idx_file(weights_index_path);
    if (!idx_file) {
        AddError(result, "MISSING_WEIGHTS_INDEX", "weight_info.json not found", weights_index_path);
        return;
    }
    OrderedJson root;
    try {
        idx_file >> root;
    } catch (const OrderedJson::parse_error& error) {
        AddError(result, "CONSOLIDATED_INDEX_PARSE_ERROR", error.what(), weights_index_path);
        return;
    }

    if (!root.is_object()) {
        AddError(result, "INVALID_CONSOLIDATED_INDEX", "weight_info.json must be a JSON object", weights_index_path);
        return;
    }

    // Derive bin file directory from the index file path
    const std::filesystem::path index_dir = std::filesystem::path(weights_index_path).parent_path();

    // Build logical_name -> is_weight lookup from model input_specs (fallback path
    // for old weight_info.json without the _is_weight field). Semantics mirror the
    // Python packer: parameters + buffers are module state (_is_weight=true);
    // lifted tensor constants are trace-time graph constants (_is_weight=false).
    std::unordered_map<std::string, bool> logical_is_weight;
    for (const auto& spec : model.input_specs) {
        if (spec.kind == PlaceholderKind::Parameter || spec.kind == PlaceholderKind::Buffer) {
            logical_is_weight[spec.logical_name] = true;
        } else if (spec.kind == PlaceholderKind::TensorConstant) {
            logical_is_weight[spec.logical_name] = false;
        }
    }

    // Build reverse map: logical_name -> placeholder_name
    std::unordered_map<std::string, std::string> logical_to_placeholder;
    for (const auto& [placeholder, logical] : placeholder_to_logical_name_) {
        logical_to_placeholder[logical] = placeholder;
    }

    // CLI-014 B: v2 two-level index (content-hash dedup): graphs[graph][name]→hash→blobs[hash]
    if (root.contains("graphs") && root.contains("blobs")) {
        const auto& graphs = root["graphs"];
        const auto& blobs = root["blobs"];
        if (!graphs.contains(graph_name)) {
            AddError(result, "INVALID_CONSOLIDATED_INDEX", "v2 weight_info graphs missing graph '" + graph_name + "'",
                     weights_index_path);
            return;
        }
        const auto& graph_map = graphs[graph_name];
        for (auto it = graph_map.begin(); it != graph_map.end(); ++it) {
            const std::string name = it.key();
            const std::string hash = it.value().get<std::string>();
            if (!blobs.contains(hash)) {
                AddError(result, "INVALID_CONSOLIDATED_INDEX",
                         "v2 blobs missing hash '" + hash + "' for tensor '" + name + "'", weights_index_path);
                continue;
            }
            const auto& blob = blobs[hash];
            const std::string bin_filename = blob["bin"].get<std::string>();
            const std::string bin_path = (index_dir / bin_filename).string();

            TensorRecordInfo info;
            info.logical_name = name;
            info.record_path = bin_path;
            info.offset = static_cast<size_t>(blob.value("offset", int64_t{0}));
            info.data_size = static_cast<size_t>(blob.value("size", int64_t{0}));
            info.use_pickle = false;
            info.format_str = blob.value("format", std::string());

            if (blob.contains("_is_weight") && blob["_is_weight"].is_boolean()) {
                info.is_parameter = blob["_is_weight"].get<bool>();
            } else {
                const auto param_it = logical_is_weight.find(info.logical_name);
                if (param_it != logical_is_weight.end()) {
                    info.is_parameter = param_it->second;
                }
            }

            const auto meta_it = model.tensor_values.find(info.logical_name);
            if (meta_it != model.tensor_values.end()) {
                info.tensor_meta = meta_it->second;
            } else {
                const auto ph_it = logical_to_placeholder.find(info.logical_name);
                if (ph_it != logical_to_placeholder.end()) {
                    const auto ph_meta_it = model.tensor_values.find(ph_it->second);
                    if (ph_meta_it != model.tensor_values.end()) {
                        info.tensor_meta = ph_meta_it->second;
                    } else {
                        AddError(result, "MISSING_TENSOR_META", "No tensor metadata found for consolidated weight",
                                 info.logical_name);
                    }
                } else {
                    AddError(result, "MISSING_TENSOR_META", "No tensor metadata found for consolidated weight",
                             info.logical_name);
                }
            }

            logical_name_to_record_[info.logical_name] = std::move(info);
        }
        return;
    }

    // v1 single-level no longer supported (v2 hash-dedup unified)
    AddError(result, "INVALID_CONSOLIDATED_INDEX",
             "weight_info.json missing graphs/blobs (v1 no longer supported; re-export with v2 hash-dedup)",
             weights_index_path);
}

bool GeWeightLoader::HasTensor(const std::string& name) const noexcept
{
    const std::string logical_name = ResolveLogicalName(name, placeholder_to_logical_name_, logical_name_to_record_);
    return !logical_name.empty() && logical_name_to_record_.find(logical_name) != logical_name_to_record_.end();
}

const TensorRecordInfo* GeWeightLoader::GetTensorRecordInfo(const std::string& name) const noexcept
{
    const std::string logical_name = ResolveLogicalName(name, placeholder_to_logical_name_, logical_name_to_record_);
    const auto it = logical_name_to_record_.find(logical_name);
    if (it == logical_name_to_record_.end()) {
        return nullptr;
    }
    return &it->second;
}

const ParsedTensorMeta* GeWeightLoader::GetTensorMeta(const std::string& name) const noexcept
{
    const TensorRecordInfo* info = GetTensorRecordInfo(name);
    return info == nullptr ? nullptr : &info->tensor_meta;
}

TensorHolder GeWeightLoader::ReadTensorData(const std::string& name, ValidationResult& result) const
{
    const TensorRecordInfo* info = GetTensorRecordInfo(name);
    if (info == nullptr) {
        AddError(result, "UNKNOWN_TENSOR_NAME", "Tensor name not found", name);
        return {};
    }
    if (info->use_pickle) {
        AddError(result, "UNSUPPORTED_PICKLE_WEIGHT", "use_pickle=true is not supported", info->logical_name);
        return {};
    }

    // Lazily load the bin file if not yet cached
    auto cache_it = bin_files_cache_.find(info->record_path);
    if (cache_it == bin_files_cache_.end()) {
        std::ifstream bin_file(info->record_path, std::ios::binary | std::ios::ate);
        if (!bin_file) {
            AddError(result, "MISSING_WEIGHTS_BIN", "Consolidated weights bin not found", info->record_path);
            return {};
        }
        const std::streampos bin_pos = bin_file.tellg();
        if (bin_pos < 0) {
            AddError(result, "MISSING_WEIGHTS_BIN", "Failed to determine weights bin file size", info->record_path);
            return {};
        }
        const size_t bin_size = static_cast<size_t>(bin_pos);
        bin_file.seekg(0);
        std::vector<uint8_t> data(bin_size);
        if (bin_size > 0) {
            bin_file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bin_size));
        }
        if (!bin_file || static_cast<size_t>(bin_file.gcount()) != bin_size) {
            AddError(result, "MISSING_WEIGHTS_BIN", "Failed to read weights bin file completely", info->record_path);
            return {};
        }
        cache_it = bin_files_cache_.emplace(info->record_path, std::move(data)).first;
    }

    const auto& bin_data = cache_it->second;
    if (info->offset + info->data_size > bin_data.size()) {
        AddError(result, "CONSOLIDATED_WEIGHT_RANGE_ERROR", "Tensor range exceeds bin file size", info->logical_name);
        return {};
    }
    // For NZ weights, the byte count includes 16-alignment padding (ceil(M/16)*ceil(K/16)*16*16*elem_size),
    // which differs from Product(logical_dims)*elem_size. Use NZ-padded dims for the size check, then
    // restore the 2D logical dims so CreateConstNode keeps 2D origin + FRACTAL_NZ (not 4D→6D).
    std::vector<int64_t> check_dims = info->tensor_meta.sizes;
    const bool is_nz = (info->format_str == "NZ");
    const bool is_z = (info->format_str == "Z");
    if (is_nz && info->tensor_meta.sizes.size() == 2) {
        constexpr int64_t kBlock = 16;
        check_dims = {((info->tensor_meta.sizes[0] + kBlock - 1) / kBlock) * kBlock,
                      ((info->tensor_meta.sizes[1] + kBlock - 1) / kBlock) * kBlock};
    }
    // For Z weights (int4pack int32), the byte count includes ceil(K/64)*ceil(N_packed/2)*16*8*elem_size
    // padding. Use padded dims for the size check, then restore 2D logical dims for CreateConstNode.
    if (is_z && info->tensor_meta.sizes.size() == 2) {
        constexpr int64_t kFracK = 64;
        constexpr int64_t kPackRatio = 8;
        constexpr int64_t kFracN = 16;
        const int64_t K = info->tensor_meta.sizes[0];
        const int64_t N_packed = info->tensor_meta.sizes[1];
        const int64_t k1 = (K + kFracK - 1) / kFracK;
        const int64_t n1 = (N_packed * kPackRatio + kFracN - 1) / kFracN;
        check_dims = {k1 * kFracK, n1 * kFracN / kPackRatio};
    }
    TensorHolder holder = BuildTensorHolder(check_dims, info->tensor_meta.dtype, info->tensor_meta.layout,
                                            bin_data.data() + info->offset, info->data_size, result, info->record_path,
                                            "WEIGHT_SIZE_MISMATCH");
    if (is_nz && result.ok) {
        holder.dims = info->tensor_meta.sizes; // restore 2D logical dims for CreateConstNode
    }
    if (is_z && result.ok) {
        holder.dims = info->tensor_meta.sizes; // restore 2D [K, N//8] for CreateConstNode Z branch
    }
    holder.requires_grad = info->tensor_meta.requires_grad;
    holder.format_str = info->format_str; // propagate weight_info "format" for CreateConstNode NZ branch
    return holder;
}

TensorHolder GeWeightLoader::RestoreInlineConstTensor(const OrderedJson& value_attr, ValidationResult& result,
                                                      const std::string& context) const
{
    if (!value_attr.is_object()) {
        AddError(result, "INVALID_CONST_VALUE", "Inline const value attr must be object", context);
        return {};
    }
    if (!value_attr.contains("t") || !value_attr["t"].is_object()) {
        AddError(result, "UNSUPPORTED_CONST_VALUE", "Inline const value attr must contain a tensor payload 't'",
                 context);
        return {};
    }
    const auto& tensor = value_attr["t"];
    if (tensor.contains("packed_data")) {
        AddError(result, "UNSUPPORTED_CONST_PACKED_DATA", "Inline const packed_data payload is not supported", context);
        return {};
    }
    if (!tensor.contains("desc") || !tensor["desc"].is_object()) {
        AddError(result, "MISSING_CONST_DESC", "Inline const tensor payload missing desc", context);
        return {};
    }
    if (!tensor.contains("data") || !tensor["data"].is_string()) {
        AddError(result, "MISSING_CONST_DATA", "Inline const tensor payload missing base64 data", context);
        return {};
    }

    const auto& desc = tensor["desc"];
    if (!desc.contains("dtype") || !desc["dtype"].is_string()) {
        AddError(result, "MISSING_CONST_DTYPE", "Inline const tensor desc missing dtype", context);
        return {};
    }
    if (!desc.contains("layout") || !desc["layout"].is_string()) {
        AddError(result, "MISSING_CONST_LAYOUT", "Inline const tensor desc missing layout", context);
        return {};
    }
    const std::vector<int64_t> dims = ParseInlineConstDims(desc, result, context);
    if (!result.ok) {
        return {};
    }

    const int64_t dtype = Pt2DtypeFromGeString(desc["dtype"].get<std::string>(), result, context);
    const int64_t layout = Pt2LayoutFromGeString(desc["layout"].get<std::string>(), result, context);
    if (!result.ok) {
        return {};
    }
    std::vector<uint8_t> bytes;
    if (!internal::DecodeBase64(tensor["data"].get<std::string>(), bytes)) {
        AddError(result, "INVALID_CONST_DATA", "Inline const data is not valid base64", context);
        return {};
    }
    if (!result.ok) {
        return {};
    }
    return BuildTensorHolder(dims, dtype, layout, bytes.data(), bytes.size(), result, context, "CONST_SIZE_MISMATCH");
}

} // namespace td
