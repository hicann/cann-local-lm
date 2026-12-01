# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Copyright 2026 The xLLM Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lower the A3 packed-int4 linear layer to WeightQuantBatchMatmulV2."""

from typing import Optional

from torchair._ge_concrete_graph import ge_apis as ge
from torchair.ge._ge_graph import (
    DataType,
    Tensor,
    TensorSpec,
    torch_dtype_value_to_ge_proto_type,
)


def convert_weight_quant_matmul(
    x: Tensor,
    weight: Tensor,
    antiquant_scale: Tensor,
    *,
    antiquant_offset: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    output_dtype: int = None,
    antiquant_group_size: int = 0,
    transpose_weight: bool = False,
    weight_dtype: int = None,
    meta_outputs: TensorSpec = None,
):
    """cann_local_lm::weight_quant_matmul -> ge.WeightQuantBatchMatmulV2 (W4A16 path)."""
    del weight_dtype, meta_outputs
    if output_dtype is None:
        output_dtype = 15 if x.dtype == DataType.DT_BF16 else 5

    if weight.dtype not in (DataType.DT_INT32, DataType.DT_INT4):
        raise ValueError("W4A16 requires packed int32 or int4 weights")

    out = ge.WeightQuantBatchMatmulV2(
        x,
        weight,
        antiquant_scale,
        antiquant_offset=antiquant_offset,
        quant_scale=None,
        quant_offset=None,
        bias=bias,
        transpose_x=False,
        transpose_weight=bool(transpose_weight),
        antiquant_group_size=int(antiquant_group_size or 0),
        inner_precise=0,  # leave dtype at its default: the op infers it from x
    )
    out.desc.dtype = torch_dtype_value_to_ge_proto_type(output_dtype)
    return out
