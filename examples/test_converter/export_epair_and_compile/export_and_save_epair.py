# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from __future__ import annotations

import os
from pathlib import Path

import torch
from cann_local_lm.converter.export.epair_utils import consolidated_weights_save
from cann_local_lm.converter.export.ge_converters import register_ge_converters
import torch_delegate
from torch_delegate import LiteConfig, lite_export_context

from simple_network import SimpleNetwork


ROOT = Path(__file__).resolve().parent

target_soc = os.environ.get("SOC_VERSION", "Ascend910B")
lite_config = LiteConfig(target_soc=target_soc, allow_hf32=False)
with lite_export_context(lite_config):
    register_ge_converters()

torch.manual_seed(43)
device = torch.device("cpu")
model = SimpleNetwork(dim=64).eval().to(device)
sample_inputs = (torch.randn(2, 64, device=device),)
exported_program = torch.export.export(model, sample_inputs, strict=False)

with lite_export_context(lite_config):
    epair = torch_delegate.export_to_epair(exported_program)
output_dir = ROOT / "epair_model"
consolidated_weights_save(epair, output_dir, save_weights=True)

# Also save a .pt2 file for Python-side epair_load validation
pt2_path = ROOT / "epair_model.pt2"
torch_delegate.epair_save(epair, str(pt2_path))
print(f"Saved: {pt2_path}")

for i, inp in enumerate(sample_inputs):
    path = ROOT / f"input_{i}.bin"
    inp.cpu().detach().numpy().tofile(path)
    print(f"Saved input[{i}] shape={list(inp.shape)} -> {path}")
