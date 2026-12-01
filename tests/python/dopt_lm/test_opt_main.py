# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import sys

from dopt_lm import opt_main


def test_parse_args_reads_all_cli_fields(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dopt",
            "--model-path",
            "model",
            "--dopt-config",
            "layers.json",
            "--optimize-config",
            "opt.yaml",
            "--output-dir",
            "output",
            "--hf_type_save",
        ],
    )
    args = opt_main.parse_args()
    assert vars(args) == {
        "model_path": "model",
        "dopt_config": "layers.json",
        "optimize_config": "opt.yaml",
        "output_dir": "output",
        "hf_type_save": True,
    }


def test_opt_main_wrappers_delegate(monkeypatch):
    calls = []
    monkeypatch.setattr(
        opt_main, "generate_config", lambda *args: calls.append(("generate", args))
    )
    monkeypatch.setattr(
        opt_main,
        "weight_quant_pipline",
        lambda **kwargs: calls.append(("pipeline", kwargs)),
    )

    opt_main.generate_quant_config("model", "layers.json")
    opt_main.llm_quant_pipline(model_path="model", output_dir="output")

    assert calls == [
        ("generate", ("model", "layers.json")),
        ("pipeline", {"model_path": "model", "output_dir": "output"}),
    ]
