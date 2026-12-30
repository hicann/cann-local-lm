# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""``cllm serve`` / ``cllm-serve`` CLI entry point (Stage 3 integration)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Mapping, Optional

from .cann_backend import CannLmBackend
from .config import ServerConfig, add_server_args, extract_cli_overrides
from .runtime import OrchestratedInferenceService
from .server import run_server


def add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", required=True, metavar="PATH", help="testcase.json")
    parser.add_argument("--lib", metavar="PATH", help="explicit libcann_lm_engine.so")
    parser.add_argument(
        "--show-paths",
        action="store_true",
        help="print resolved config paths and exit without loading .so",
    )
    add_server_args(parser)


def load_server_section(config_path: str) -> Optional[Mapping[str, Any]]:
    with open(config_path, encoding="utf-8") as fh:
        raw = json.load(fh)
    section = raw.get("server") if isinstance(raw, dict) else None
    if section is not None and not isinstance(section, Mapping):
        raise ValueError("config field 'server' must be a JSON object")
    return section


def derive_default_model_name(config_path: str) -> str:
    return (
        os.path.basename(os.path.dirname(os.path.abspath(config_path))) or "local-model"
    )


def run(args: argparse.Namespace) -> int:
    try:
        import cann_local_lm
        from cann_local_lm.config import load_config, print_resolved_paths
    except ImportError:
        print("cann_local_lm serve requires cann-local-lm-engine", file=sys.stderr)
        return 2

    engine_cfg = load_config(args.config)
    if engine_cfg is None:
        return 2
    if getattr(args, "show_paths", False):
        return 1 if print_resolved_paths(engine_cfg) else 0

    try:
        server_cfg = ServerConfig.from_sources(
            file_section=load_server_section(args.config),
            cli_overrides=extract_cli_overrides(args),
            default_model_name=derive_default_model_name(args.config),
        )
        cann_local_lm.get_library(args.lib)
        backend = CannLmBackend(engine_cfg, lib_path=args.lib)
        service = OrchestratedInferenceService(
            backend, server_cfg, model_dir=backend.model_dir
        )
        run_server(service, server_cfg)
    except (
        ImportError,
        OSError,
        ValueError,
        RuntimeError,
        cann_local_lm.CannLmError,
    ) as exc:
        print(f"cann_local_lm serve: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="cllm-serve")
    add_args(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
