/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "codegen/cpu_segment_emitter.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/function_schema.h>
#include <ATen/core/ivalue.h>
#include <ATen/core/jit_type.h>
#include <c10/util/Optional.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <unordered_map>
#include <vector>

#include "backend/aten_schema_resolver.h"
#include "backend/graph_build_utils.h"
#include "common/logging/assert_macros.h"
#include "common/logging/logging.h"
#include "common/pt2_type_constants.h"

namespace td {
namespace {

// Optional[T] -> T；其余原样返回。
const c10::Type &UnwrapOptional(const c10::Type &type) {
  if (type.kind() == c10::TypeKind::OptionalType) {
    return *type.expectRef<c10::OptionalType>().getElementType();
  }
  return type;
}

// 返回类型为 "()" 的算子：returns() 只含一个 NoneType 实参，等价于无返回值。
bool IsVoidReturn(const c10::FunctionSchema &schema) {
  return schema.returns().size() == 1 && schema.returns()[0].type()->kind() == c10::TypeKind::NoneType;
}

std::string DoubleLiteral(double value) {
  if (std::isnan(value)) {
    return "std::numeric_limits<double>::quiet_NaN()";
  }
  if (std::isinf(value)) {
    return value > 0 ? "std::numeric_limits<double>::infinity()" : "(-std::numeric_limits<double>::infinity())";
  }
  // 17 位有效数字保证 double 往返无损：std::to_string 只保留 6 位小数，会把 1e-8 截断成 0。
  std::ostringstream oss;
  oss << std::setprecision(17) << value;
  std::string text = oss.str();
  // 浮点字面量必须带小数点或指数，否则 "1" 会被推导为 int。
  if (text.find('.') == std::string::npos && text.find('e') == std::string::npos &&
      text.find('E') == std::string::npos) {
    text += ".0";
  }
  return text;
}

std::string IntLiteral(int64_t value) {
  // INT64_MIN 直接写字面量会因取负发生窄化，改用不会窄化的表达式。
  if (value == std::numeric_limits<int64_t>::min()) {
    return "(-9223372036854775807LL - 1)";
  }
  return "int64_t(" + std::to_string(value) + ")";
}

std::string EscapeString(const std::string &value) {
  std::string out;
  for (const char c : value) {
    switch (c) {
      case '\\':
        out += "\\\\";
        break;
      case '"':
        out += "\\\"";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (static_cast<unsigned char>(c) < 0x20 || static_cast<unsigned char>(c) == 0x7f) {
          char buffer[8] = {0};
          std::snprintf(buffer, sizeof(buffer), "\\%03o", static_cast<unsigned>(static_cast<unsigned char>(c)));
          out += buffer;
        } else {
          out.push_back(c);
        }
    }
  }
  return out;
}

// EP JSON 的浮点值可能是数字，也可能是 "inf" / "-inf" / "NaN" 字符串。
bool JsonFloat(const OrderedJson &value, double &out) {
  if (value.is_number()) {
    out = value.get<double>();
    return true;
  }
  if (value.is_string()) {
    const std::string text = value.get<std::string>();
    if (text == "inf" || text == "Infinity" || text == "+inf") {
      out = std::numeric_limits<double>::infinity();
      return true;
    }
    if (text == "-inf" || text == "-Infinity") {
      out = -std::numeric_limits<double>::infinity();
      return true;
    }
    if (text == "NaN" || text == "nan") {
      out = std::numeric_limits<double>::quiet_NaN();
      return true;
    }
  }
  return false;
}

// EP JSON 的 ScalarType 用的是 PyTorch Export 枚举（Byte=1, Float=7 …），与 at::ScalarType
// （Byte=0, Float=6 …）取值不同，必须按名字显式映射，不能直接强转。
std::string Pt2ScalarTypeLiteral(int64_t pt2_dtype) {
  switch (pt2_dtype) {
    case pt2::kDtypeByte:
      return "at::kByte";
    case pt2::kDtypeChar:
      return "at::kChar";
    case pt2::kDtypeShort:
      return "at::kShort";
    case pt2::kDtypeInt:
      return "at::kInt";
    case pt2::kDtypeLong:
      return "at::kLong";
    case pt2::kDtypeHalf:
      return "at::kHalf";
    case pt2::kDtypeFloat:
      return "at::kFloat";
    case pt2::kDtypeDouble:
      return "at::kDouble";
    case pt2::kDtypeBool:
      return "at::kBool";
    case pt2::kDtypeBFloat16:
      return "at::kBFloat16";
    case pt2::kDtypeUInt16:
      return "at::kUInt16";
    default:
      return "";
  }
}

const c10::FunctionSchema *FindSchema(const std::string &target, std::string &error) {
  AtenTargetInfo info;
  const AtenSchemaResolver resolver;
  if (resolver.ParseTarget(target, "cpu_segment", info) != SUCCESS) {
    error = "cannot parse target";
    return nullptr;
  }
  if (info.namespace_name != "aten") {
    error = "only aten:: targets can be emitted as at::_ops calls, namespace=" + info.namespace_name;
    return nullptr;
  }
  try {
    const c10::OperatorHandle handle =
        c10::Dispatcher::singleton().findSchemaOrThrow(info.dispatcher_name.c_str(), info.overload.c_str());
    return &handle.schema();
  } catch (const std::exception &exception) {
    error = exception.what();
    return nullptr;
  }
}

// 解析 EP JSON 的静态 sym int：{"as_name": "s0"} 按 sym_int_values 查值（运行期符号查不到值），
// {"as_int": 4} 直接取值；两者都不是则视为不支持。
std::optional<int64_t> ResolveSymInt(const ParsedModel &model, const OrderedJson &value) {
  if (!value.is_object()) {
    return std::nullopt;
  }
  if (value.contains("as_int") && value["as_int"].is_number_integer()) {
    return value["as_int"].get<int64_t>();
  }
  if (value.contains("as_name") && value["as_name"].is_string()) {
    return model.FindSymInt(value["as_name"].get<std::string>());
  }
  return std::nullopt;
}

Status SymIntExpr(const ParsedModel &model, const OrderedJson &value, const std::string &arg_name, std::string &out) {
  // 静态 sym int：导出期已固化为 sym_int_values 中的常量（如 view/slice/expand 的尺寸参数）。
  const std::optional<int64_t> resolved = ResolveSymInt(model, value);
  if (!resolved.has_value()) {
    TDLOGE("CpuSegmentEmitter: runtime sym int argument %s is unsupported (value is not fixed at export time)",
           arg_name.c_str());
    return UNIMPLEMENTED;
  }
  out = IntLiteral(resolved.value());
  return SUCCESS;
}

// 标量列表的空列表字面量：花括号 "{}" 传给 Optional ArrayRef 会变成 nullopt，必须按元素类型显式构造。
std::string EmptyListLiteral(const c10::Type &elem) {
  switch (elem.kind()) {
    case c10::TypeKind::IntType:
    case c10::TypeKind::SymIntType:
      return "c10::IntArrayRef{}";
    case c10::TypeKind::FloatType:
      return "c10::ArrayRef<double>{}";
    case c10::TypeKind::NumberType:
      return "c10::ArrayRef<at::Scalar>{}";
    case c10::TypeKind::BoolType:
      return "c10::ArrayRef<bool>{}";
    case c10::TypeKind::StringType:
      return "c10::ArrayRef<std::string>{}";
    default:
      return "";
  }
}

// Scalar / 标量列表字面量：EP JSON 用 as_int(s) / as_float(s) / as_bool(s) / as_string(s) / as_sym_int(s) 承载。
Status ScalarExpr(const ParsedModel &model, const ParsedNodeInput &input, const c10::Type &type, std::string &out) {
  const OrderedJson &arg = input.raw_arg;
  const c10::Type &elem = UnwrapOptional(type);
  if (input.input_kind == NodeInputKind::SymFloat || input.input_kind == NodeInputKind::SymBool ||
      input.input_kind == NodeInputKind::SymListFloat || input.input_kind == NodeInputKind::SymListBool) {
    TDLOGE("CpuSegmentEmitter: runtime sym scalar argument is unsupported, arg=%s", input.name.c_str());
    return UNIMPLEMENTED;
  }
  const bool optional_list = type.kind() == c10::TypeKind::OptionalType && elem.kind() == c10::TypeKind::ListType;
  auto list_expr = [&](const char *key) {
    // 元素类型只能对 ListType 解包：expectRef 对其他类型会抛异常，必须按需惰性求值。
    const c10::TypePtr list_elem =
        elem.kind() == c10::TypeKind::ListType ? elem.expectRef<c10::ListType>().getElementType() : nullptr;
    if (list_elem == nullptr) {
      TDLOGE("CpuSegmentEmitter: list argument has no element type, arg=%s", input.name.c_str());
      return UNIMPLEMENTED;
    }
    if (arg[key].empty() && optional_list) {
      std::string empty = EmptyListLiteral(*list_elem);
      if (empty.empty()) {
        TDLOGE("CpuSegmentEmitter: unsupported empty optional list, arg=%s", input.name.c_str());
        return UNIMPLEMENTED;
      }
      out = empty;
      return SUCCESS;
    }
    std::string values;
    for (const auto &item : arg[key]) {
      if (!values.empty()) {
        values += ", ";
      }
      if (std::string(key) == "as_ints" || std::string(key) == "as_sym_ints") {
        int64_t number = 0;
        if (std::string(key) == "as_ints") {
          number = item.get<int64_t>();
        } else {
          const std::optional<int64_t> resolved = ResolveSymInt(model, item);
          if (!resolved.has_value()) {
            TDLOGE("CpuSegmentEmitter: runtime sym int in list argument %s is unsupported", input.name.c_str());
            return UNIMPLEMENTED;
          }
          number = resolved.value();
        }
        values += list_elem->kind() == c10::TypeKind::NumberType ? "at::Scalar(" + IntLiteral(number) + ")"
                                                                 : IntLiteral(number);
      } else if (std::string(key) == "as_floats") {
        double number = 0.0;
        if (!JsonFloat(item, number)) {
          TDLOGE("CpuSegmentEmitter: invalid float list item, arg=%s", input.name.c_str());
          return INVALID_PARAM;
        }
        values += DoubleLiteral(number);
      } else if (std::string(key) == "as_bools") {
        values += item.get<bool>() ? "true" : "false";
      } else {
        values += "std::string(\"" + EscapeString(item.get<std::string>()) + "\")";
      }
    }
    // 花括号列表可直接初始化 ArrayRef（bool 列表不能用特化的 std::vector<bool>）。
    out = "{" + values + "}";
    return SUCCESS;
  };
  switch (elem.kind()) {
    case c10::TypeKind::IntType:
    case c10::TypeKind::SymIntType:
      // torch 把 schema 的 ScalarType 形参（如 _to_copy.dtype）解析为 int，实参仍是枚举 as_scalar_type。
      if (arg.contains("as_scalar_type") && arg["as_scalar_type"].is_number_integer()) {
        out = Pt2ScalarTypeLiteral(arg["as_scalar_type"].get<int64_t>());
        if (out.empty()) {
          TDLOGE("CpuSegmentEmitter: unsupported ScalarType argument, arg=%s", input.name.c_str());
          return UNIMPLEMENTED;
        }
        return SUCCESS;
      }
      if (input.input_kind == NodeInputKind::SymInt && arg.contains("as_sym_int")) {
        TD_CHK_STATUS(SymIntExpr(model, arg["as_sym_int"], input.name, out));
        return SUCCESS;
      }
      if (input.input_kind != NodeInputKind::ScalarInt || !arg.contains("as_int")) {
        TDLOGE("CpuSegmentEmitter: expected int argument, arg=%s", input.name.c_str());
        return INVALID_PARAM;
      }
      out = IntLiteral(arg["as_int"].get<int64_t>());
      return SUCCESS;
    case c10::TypeKind::FloatType:
      if (input.input_kind == NodeInputKind::ScalarFloat && arg.contains("as_float")) {
        double number = 0.0;
        if (!JsonFloat(arg["as_float"], number)) {
          TDLOGE("CpuSegmentEmitter: invalid float argument, arg=%s", input.name.c_str());
          return INVALID_PARAM;
        }
        out = DoubleLiteral(number);
        return SUCCESS;
      }
      if (input.input_kind == NodeInputKind::ScalarInt && arg.contains("as_int")) {
        out = DoubleLiteral(static_cast<double>(arg["as_int"].get<int64_t>()));
        return SUCCESS;
      }
      TDLOGE("CpuSegmentEmitter: expected float argument, arg=%s", input.name.c_str());
      return INVALID_PARAM;
    case c10::TypeKind::NumberType:
      if (input.input_kind == NodeInputKind::ScalarFloat && arg.contains("as_float")) {
        double number = 0.0;
        if (!JsonFloat(arg["as_float"], number)) {
          TDLOGE("CpuSegmentEmitter: invalid Scalar argument, arg=%s", input.name.c_str());
          return INVALID_PARAM;
        }
        out = "at::Scalar(" + DoubleLiteral(number) + ")";
        return SUCCESS;
      }
      if (input.input_kind == NodeInputKind::ScalarInt && arg.contains("as_int")) {
        out = "at::Scalar(" + IntLiteral(arg["as_int"].get<int64_t>()) + ")";
        return SUCCESS;
      }
      // torch.arange 等 Scalar 形参：torch.export 把整数字面量序列化为 {"as_sym_int": {"as_int": N}}。
      if (input.input_kind == NodeInputKind::SymInt && arg.contains("as_sym_int")) {
        TD_CHK_STATUS(SymIntExpr(model, arg["as_sym_int"], input.name, out));
        out = "at::Scalar(" + out + ")";
        return SUCCESS;
      }
      if (input.input_kind == NodeInputKind::ScalarBool && arg.contains("as_bool")) {
        out = arg["as_bool"].get<bool>() ? "at::Scalar(true)" : "at::Scalar(false)";
        return SUCCESS;
      }
      TDLOGE("CpuSegmentEmitter: expected Scalar argument, arg=%s", input.name.c_str());
      return INVALID_PARAM;
    case c10::TypeKind::BoolType:
      if (input.input_kind != NodeInputKind::ScalarBool || !arg.contains("as_bool")) {
        TDLOGE("CpuSegmentEmitter: expected bool argument, arg=%s", input.name.c_str());
        return INVALID_PARAM;
      }
      out = arg["as_bool"].get<bool>() ? "true" : "false";
      return SUCCESS;
    case c10::TypeKind::StringType:
      if (input.input_kind != NodeInputKind::ScalarString || !arg.contains("as_string")) {
        TDLOGE("CpuSegmentEmitter: expected string argument, arg=%s", input.name.c_str());
        return INVALID_PARAM;
      }
      out = "std::string(\"" + EscapeString(arg["as_string"].get<std::string>()) + "\")";
      return SUCCESS;
    case c10::TypeKind::ScalarTypeType: {
      std::string literal;
      if (arg.contains("as_scalar_type") && arg["as_scalar_type"].is_number_integer()) {
        literal = Pt2ScalarTypeLiteral(arg["as_scalar_type"].get<int64_t>());
      } else if (arg.contains("as_int") && arg["as_int"].is_number_integer()) {
        literal = Pt2ScalarTypeLiteral(arg["as_int"].get<int64_t>());
      } else if (arg.contains("as_string") && arg["as_string"].is_string()) {
        static const std::unordered_map<std::string, std::string> kNames = {
            {"torch.uint8", "at::kByte"},    {"torch.int8", "at::kChar"},      {"torch.int16", "at::kShort"},
            {"torch.int32", "at::kInt"},     {"torch.int64", "at::kLong"},     {"torch.float16", "at::kHalf"},
            {"torch.float32", "at::kFloat"}, {"torch.float64", "at::kDouble"}, {"torch.bfloat16", "at::kBFloat16"},
            {"torch.bool", "at::kBool"}};
        const auto it = kNames.find(arg["as_string"].get<std::string>());
        literal = it == kNames.end() ? "" : it->second;
      }
      if (literal.empty()) {
        TDLOGE("CpuSegmentEmitter: unsupported ScalarType argument, arg=%s", input.name.c_str());
        return UNIMPLEMENTED;
      }
      out = literal;
      return SUCCESS;
    }
    case c10::TypeKind::ListType:
      if (input.input_kind == NodeInputKind::ScalarListInt && arg.contains("as_ints")) {
        return list_expr("as_ints");
      }
      if (input.input_kind == NodeInputKind::SymListInt && arg.contains("as_sym_ints")) {
        return list_expr("as_sym_ints");
      }
      if (input.input_kind == NodeInputKind::ScalarListFloat && arg.contains("as_floats")) {
        return list_expr("as_floats");
      }
      if (input.input_kind == NodeInputKind::ScalarListBool && arg.contains("as_bools")) {
        return list_expr("as_bools");
      }
      if (input.input_kind == NodeInputKind::ScalarString && arg.contains("as_strings")) {
        return list_expr("as_strings");
      }
      TDLOGE("CpuSegmentEmitter: expected list argument, arg=%s", input.name.c_str());
      return INVALID_PARAM;
    default:
      TDLOGE("CpuSegmentEmitter: unsupported scalar schema type, arg=%s, type=%s", input.name.c_str(),
             type.str().c_str());
      return UNIMPLEMENTED;
  }
}

// schema 默认值 -> C++ 表达式：EP JSON 省略带默认值的参数，而 at::_ops::call 需要全量实参。
Status DefaultExpr(const c10::Argument &arg, std::string &out) {
  const c10::TypePtr &type = arg.type();
  const std::optional<c10::IValue> value = arg.default_value();
  if (!value.has_value() || value->isNone()) {
    if (type->kind() == c10::TypeKind::TensorType) {
      out = "at::Tensor()";
      return SUCCESS;
    }
    if (type->kind() == c10::TypeKind::OptionalType) {
      out = "std::nullopt";
      return SUCCESS;
    }
    TDLOGE("CpuSegmentEmitter: unsupported None default, arg=%s", arg.name().c_str());
    return UNIMPLEMENTED;
  }
  switch (UnwrapOptional(*type).kind()) {
    case c10::TypeKind::IntType:
    case c10::TypeKind::SymIntType:
      if (!value->isInt()) {
        return UNIMPLEMENTED;
      }
      out = IntLiteral(value->toInt());
      return SUCCESS;
    case c10::TypeKind::FloatType:
      if (!value->isDouble() && !value->isInt()) {
        return UNIMPLEMENTED;
      }
      out = DoubleLiteral(value->isDouble() ? value->toDouble() : static_cast<double>(value->toInt()));
      return SUCCESS;
    case c10::TypeKind::NumberType:
      if (value->isBool()) {
        out = value->toBool() ? "at::Scalar(true)" : "at::Scalar(false)";
        return SUCCESS;
      }
      if (!value->isInt() && !value->isDouble()) {
        return UNIMPLEMENTED;
      }
      out = value->isInt() ? "at::Scalar(" + IntLiteral(value->toInt()) + ")"
                           : "at::Scalar(" + DoubleLiteral(value->toDouble()) + ")";
      return SUCCESS;
    case c10::TypeKind::BoolType:
      if (!value->isBool()) {
        return UNIMPLEMENTED;
      }
      out = value->toBool() ? "true" : "false";
      return SUCCESS;
    case c10::TypeKind::StringType:
      if (!value->isString()) {
        return UNIMPLEMENTED;
      }
      out = "std::string(\"" + EscapeString(value->toStringRef()) + "\")";
      return SUCCESS;
    // ScalarType / Layout / MemoryFormat 在 IValue 中没有专有表示，schema 默认值以整型承载。
    case c10::TypeKind::ScalarTypeType: {
      if (!value->isInt()) {
        return UNIMPLEMENTED;
      }
      out = "static_cast<at::ScalarType>(" + IntLiteral(value->toInt()) + ")";
      return SUCCESS;
    }
    case c10::TypeKind::DeviceObjType: {
      if (!value->isDevice()) {
        return UNIMPLEMENTED;
      }
      const c10::Device device = value->toDevice();
      out = "c10::Device(static_cast<c10::DeviceType>(" + std::to_string(static_cast<int64_t>(device.type())) + "), " +
            std::to_string(static_cast<int64_t>(device.index())) + ")";
      return SUCCESS;
    }
    case c10::TypeKind::LayoutType: {
      if (!value->isInt()) {
        return UNIMPLEMENTED;
      }
      out = "static_cast<c10::Layout>(" + IntLiteral(value->toInt()) + ")";
      return SUCCESS;
    }
    case c10::TypeKind::MemoryFormatType: {
      if (!value->isInt()) {
        return UNIMPLEMENTED;
      }
      out = "static_cast<c10::MemoryFormat>(" + IntLiteral(value->toInt()) + ")";
      return SUCCESS;
    }
    case c10::TypeKind::ListType: {
      std::string values;
      if (value->isIntList()) {
        for (const int64_t item : value->toIntVector()) {
          values += (values.empty() ? "" : ", ") + IntLiteral(item);
        }
      } else if (value->isDoubleList()) {
        for (const double item : value->toDoubleVector()) {
          values += (values.empty() ? "" : ", ") + DoubleLiteral(item);
        }
      } else if (value->isBoolList()) {
        for (const bool item : value->toBoolList()) {
          values += (values.empty() ? "" : ", ") + std::string(item ? "true" : "false");
        }
      } else {
        return UNIMPLEMENTED;
      }
      out = "{" + values + "}";
      return SUCCESS;
    }
    default:
      TDLOGE("CpuSegmentEmitter: unsupported default value type, arg=%s, type=%s", arg.name().c_str(),
             type->str().c_str());
      return UNIMPLEMENTED;
  }
}

// 张量实参：单张量取 host 变量；张量列表聚合为 std::vector<at::Tensor>；None 按可选类型物化。
Status TensorExpr(const EmitContext &ctx, const ParsedNodeInput &input, const c10::Type &type, CodeWriter &writer,
                  RunnerState &state, std::string &out) {
  if (input.input_kind == NodeInputKind::Tensor) {
    TD_CHK_STATUS(EnsureHost(ctx.model, input.tensor_name, writer, state));
    out = state.vars.at(input.tensor_name).host_var;
    return SUCCESS;
  }
  if (input.input_kind == NodeInputKind::TensorList) {
    std::string items;
    for (const std::string &name : input.tensor_names) {
      TD_CHK_STATUS(EnsureHost(ctx.model, name, writer, state));
      items += (items.empty() ? "" : ", ") + state.vars.at(name).host_var;
    }
    out = "std::vector<at::Tensor>{" + items + "}";
    return SUCCESS;
  }
  if (input.input_kind == NodeInputKind::None) {
    if (type.kind() == c10::TypeKind::OptionalType) {
      out = "std::nullopt";
      return SUCCESS;
    }
    if (type.kind() == c10::TypeKind::TensorType) {
      out = "at::Tensor()";
      return SUCCESS;
    }
  }
  TDLOGE("CpuSegmentEmitter: unsupported argument kind, arg=%s, kind=%s", input.name.c_str(),
         NodeInputKindToString(input.input_kind));
  return UNIMPLEMENTED;
}

// Device / Layout / MemoryFormat 实参：解析层未给它们单独的 input_kind，按 raw_arg 键识别。
// 枚举值沿用 torch.export 的序列化定义（Layout: SparseCoo=1 … Strided=7；MemoryFormat: Contiguous=1 …
// Preserve=4），与 C++ 枚举取值不同；未知取值报错而不是静默回退。
bool TryMetaExpr(const ParsedNodeInput &input, std::string &out, Status &status) {
  const OrderedJson &arg = input.raw_arg;
  status = SUCCESS;
  if (arg.contains("as_device")) {
    const OrderedJson &device = arg["as_device"];
    if (!device.is_object() || !device.contains("type") || !device["type"].is_string()) {
      TDLOGE("CpuSegmentEmitter: malformed device argument, arg=%s", input.name.c_str());
      status = INVALID_PARAM;
      return true;
    }
    std::string spec = device["type"].get<std::string>();
    if (device.contains("index") && device["index"].is_number_integer()) {
      spec += ":" + std::to_string(device["index"].get<int64_t>());
    }
    out = "c10::Device(\"" + spec + "\")";
    return true;
  }
  static const std::unordered_map<int64_t, const char *> kLayouts = {
      {7, "c10::kStrided"},   {1, "c10::kSparse"},    {2, "c10::kSparseCsr"}, {3, "c10::kSparseCsc"},
      {4, "c10::kSparseBsr"}, {5, "c10::kSparseBsc"}, {6, "c10::kMkldnn"}};
  static const std::unordered_map<int64_t, const char *> kMemoryFormats = {{1, "c10::MemoryFormat::Contiguous"},
                                                                           {2, "c10::MemoryFormat::ChannelsLast"},
                                                                           {3, "c10::MemoryFormat::ChannelsLast3d"},
                                                                           {4, "c10::MemoryFormat::Preserve"}};
  const char *key =
      arg.contains("as_layout") ? "as_layout" : (arg.contains("as_memory_format") ? "as_memory_format" : nullptr);
  if (key != nullptr) {
    const auto &table = std::string(key) == "as_layout" ? kLayouts : kMemoryFormats;
    const auto it = arg[key].is_number_integer() ? table.find(arg[key].get<int64_t>()) : table.end();
    if (it == table.end()) {
      TDLOGE("CpuSegmentEmitter: unsupported %s argument, arg=%s", key, input.name.c_str());
      status = UNIMPLEMENTED;
      return true;
    }
    out = it->second;
    return true;
  }
  if (arg.contains("as_optional_tensor") || arg.contains("as_optional_tensors") || arg.contains("as_complex")) {
    TDLOGE("CpuSegmentEmitter: optional tensor / complex argument is unsupported, arg=%s", input.name.c_str());
    status = UNIMPLEMENTED;
    return true;
  }
  return false;
}

struct CallArgs {
  std::vector<std::string> exprs;
  // auto_functionalized_v2：可写 base 张量 -> clone 出的可变变量（左值），调用后其更新值即 base 输出。
  std::unordered_map<std::string, std::string> mutable_bases;
  std::vector<std::string> write_alias_tensors;  // 按 schema 实参顺序
};

// 按 schema 参数名对齐 EP 实参（EP JSON 会省略带默认值的参数），生成全量实参表达式。
Status BuildCallArgs(const EmitContext &ctx, const ParsedNode &node, const c10::FunctionSchema &schema,
                     CodeWriter &writer, RunnerState &state, CallArgs &call) {
  std::unordered_map<std::string, const ParsedNodeInput *> by_name;
  const auto &arguments = schema.arguments();
  for (size_t i = 0; i < node.inputs.size(); ++i) {
    const ParsedNodeInput &input = node.inputs[i];
    if (input.input_kind == NodeInputKind::Operator) {
      continue;
    }
    if (!input.name.empty()) {
      by_name.emplace(input.name, &input);
      continue;
    }
    // 未命名的位置实参：按出现顺序对齐 schema 参数。
    if (i < arguments.size()) {
      by_name.emplace(std::string(arguments[i].name()), &input);
    }
  }
  for (const c10::Argument &arg : arguments) {
    const auto it = by_name.find(std::string(arg.name()));
    if (it == by_name.end()) {
      std::string fallback;
      if (!arg.default_value().has_value()) {
        TDLOGE("CpuSegmentEmitter: missing required argument %s, node=%s", arg.name().c_str(), node.name.c_str());
        return INVALID_PARAM;
      }
      TD_CHK_STATUS(DefaultExpr(arg, fallback));
      call.exprs.push_back(std::move(fallback));
      continue;
    }
    const ParsedNodeInput &input = *it->second;
    std::string meta_expr;
    Status meta_status = SUCCESS;
    if (TryMetaExpr(input, meta_expr, meta_status)) {
      if (meta_status != SUCCESS) {
        return meta_status;
      }
      call.exprs.push_back(std::move(meta_expr));
      continue;
    }
    const bool is_tensor_like = input.input_kind == NodeInputKind::Tensor ||
                                input.input_kind == NodeInputKind::TensorList ||
                                input.input_kind == NodeInputKind::None;
    // auto_functionalized_v2：被包装的原地算子会写入 base 张量。为保持纯函数语义，先 clone 出一份可写副本
    // （左值，满足原地算子对 Tensor& 实参的要求），调用后把副本绑定到对应的 base 输出。
    const bool clone_base =
        node.functionalize.is_functionalized && arg.alias_info() != nullptr && arg.alias_info()->isWrite();
    std::string expr;
    if (clone_base) {
      if (input.input_kind != NodeInputKind::Tensor) {
        TDLOGE("CpuSegmentEmitter: write alias on non-tensor argument, arg=%s", arg.name().c_str());
        return INVALID_PARAM;
      }
      TD_CHK_STATUS(EnsureHost(ctx.model, input.tensor_name, writer, state));
      std::string &mutable_var = call.mutable_bases[input.tensor_name];
      if (mutable_var.empty()) {
        mutable_var = "mut_" + ToCIdentifier(input.tensor_name);
        writer.Line("at::Tensor " + mutable_var + " = " + state.vars.at(input.tensor_name).host_var + ".clone();");
      }
      expr = mutable_var;
      call.write_alias_tensors.push_back(input.tensor_name);
    } else if (is_tensor_like) {
      TD_CHK_STATUS(TensorExpr(ctx, input, *arg.type(), writer, state, expr));
    } else {
      TD_CHK_STATUS(ScalarExpr(ctx.model, input, *arg.type(), expr));
    }
    call.exprs.push_back(std::move(expr));
  }
  return SUCCESS;
}

Status EmitOutputs(const ParsedNode &node, const c10::FunctionSchema &schema, const CallArgs &call,
                   const std::string &call_expr, CodeWriter &writer, RunnerState &state) {
  const size_t returns = IsVoidReturn(schema) ? 0 : schema.returns().size();
  const std::string base = "out_" + ToCIdentifier(node.name);
  if (returns > 0) {
    // 单输出返回 Tensor，多输出返回 std::tuple，列表输出返回 std::vector<Tensor>；统一用 auto 接收。
    writer.Line("const auto " + base + " = " + call_expr + ";");
  } else {
    writer.Line(call_expr + ";");
  }
  auto bind = [&](const std::string &name, const std::string &expr) {
    const std::string var = "h_" + ToCIdentifier(name);
    writer.Line("at::Tensor " + var + " = " + expr + ";");
    RunnerVar &slot = state.vars[name];
    slot.host_var = var;
    slot.device_var.clear();
  };
  auto bind_output = [&](const ParsedNodeOutput &output, const std::string &nth) {
    if (output.is_tensor) {
      bind(output.tensor_name, nth);
    } else if (output.is_tensor_list) {
      for (size_t i = 0; i < output.tensor_names.size(); ++i) {
        bind(output.tensor_names[i], nth + "[" + std::to_string(i) + "]");
      }
    }
  };
  // 输出位置必须按 outputs JSON 数组的真实下标取值：解析器会丢弃中间的 as_none 输出（未使用的返回值），
  // 它们不进 node.outputs 但占 schema 的返回位置，所以用 json_index，不能用 node.outputs 的下标。
  for (const ParsedNodeOutput &output : node.outputs) {
    const size_t index = output.json_index;
    if (index < returns) {
      bind_output(output, returns > 1 ? "std::get<" + std::to_string(index) + ">(" + base + ")" : base);
      continue;
    }
    // auto_functionalized_v2 的返回为 (被包装算子的返回..., 更新后的 base...)：base 输出绑定到 clone 副本。
    const size_t base_index = index - returns;
    if (base_index >= call.write_alias_tensors.size()) {
      TDLOGE("CpuSegmentEmitter: output count mismatch, node=%s, output_index=%zu, schema_returns=%zu",
             node.name.c_str(), index, returns);
      return INVALID_PARAM;
    }
    const auto it = call.mutable_bases.find(call.write_alias_tensors[base_index]);
    if (it == call.mutable_bases.end()) {
      TDLOGE("CpuSegmentEmitter: mutable base %s is not tracked, node=%s", call.write_alias_tensors[base_index].c_str(),
             node.name.c_str());
      return INVALID_PARAM;
    }
    bind_output(output, it->second);
  }
  return SUCCESS;
}

Status EmitNode(const EmitContext &ctx, const ParsedNode &node, CodeWriter &writer, RunnerState &state) {
  if (IsAssertTensorMetadataNode(node)) {
    return SUCCESS;
  }
  std::string error;
  const c10::FunctionSchema *schema = FindSchema(node.effective_schema_target, error);
  if (schema == nullptr) {
    TDLOGE("CpuSegmentEmitter: UNSUPPORTED_CPU_TARGET %s, node=%s, reason=%s", node.effective_schema_target.c_str(),
           node.name.c_str(), error.c_str());
    return UNIMPLEMENTED;
  }
  CallArgs call;
  TD_CHK_STATUS(BuildCallArgs(ctx, node, *schema, writer, state, call));
  std::string call_expr = "at::_ops::" + AtenCallName(node.effective_schema_target) + "::call(";
  for (size_t i = 0; i < call.exprs.size(); ++i) {
    call_expr += (i == 0 ? "" : ", ") + call.exprs[i];
  }
  call_expr += ")";
  return EmitOutputs(node, *schema, call, call_expr, writer, state);
}

}  // namespace

Status CpuSegmentEmitter::Emit(const EmitContext &ctx, CodeWriter &writer, RunnerState &state) {
  state.has_cpu_segment = true;
  const auto &nodes = ctx.model.Nodes();
  for (size_t node_index : ctx.unit.node_indices) {
    TD_CHK_STATUS(EmitNode(ctx, nodes[node_index], writer, state));
  }
  return SUCCESS;
}

}  // namespace td
