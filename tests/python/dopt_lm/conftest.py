# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
DOPT_PARENT = REPO_ROOT / "cann_local_lm" / "quant"

# dopt_lm resolves its device and absolute imports at import time.
os.environ["DEVICE"] = "cpu"
if str(DOPT_PARENT) not in sys.path:
    sys.path.insert(0, str(DOPT_PARENT))


@pytest.fixture(autouse=True)
def _reset_dopt_global_state():
    """Keep mutable logger state from leaking between tests."""
    from dopt_lm.common_tools.log import FileTxtLogger

    old_loggers = FileTxtLogger.loggers
    old_files = FileTxtLogger.logger_files
    old_output = FileTxtLogger.output_path
    FileTxtLogger.loggers = {}
    FileTxtLogger.logger_files = {}
    FileTxtLogger.output_path = ""
    yield
    FileTxtLogger.loggers = old_loggers
    FileTxtLogger.logger_files = old_files
    FileTxtLogger.output_path = old_output
