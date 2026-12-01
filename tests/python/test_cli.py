# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Tests for the cann_local_lm top-level CLI (subcommand dispatcher, mlx_lm-style).

Pure: only the argparse dispatch is exercised (parse `cann_local_lm generate ...` →
command=generate, args.func is generate.run, args wired). The actual generate
run needs the .so (device).
"""

from cann_local_lm import generate
from cann_local_lm import cli


def _parse(*argv):
    return cli.build_parser().parse_args(list(argv))


class TestCliDispatch:
    def test_generate_subcommand_routes_to_generate_run(self):
        args = _parse("generate", "--config", "tc.json", "--prompt", "hi")
        assert args.command == "generate"
        assert args.func is generate.run  # dispatcher → generate.run
        assert args.config == "tc.json"
        assert args.prompt == "hi"

    def test_generate_subcommand_args_match_add_args(self):
        # the subcommand accepts the same flags generate.add_args registers
        args = _parse("generate", "--config", "x", "--max-tokens", "5", "--stop", "END")
        assert args.max_tokens == 5
        assert args.stop_strings == ["END"]

    def test_no_subcommand_errors(self):
        import pytest

        with pytest.raises(SystemExit):
            _parse()  # subcommand required

    def test_unknown_subcommand_errors(self):
        import pytest

        with pytest.raises(SystemExit):
            _parse("bogus", "--config", "x")
