#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""cllm — top-level CLI (subcommand dispatcher, mlx_lm-style).

`cllm generate ...` and `cllm chat ...` are the primary forms.
Future subcommands slot in as additional `sub.add_parser(...)` calls
in build_parser().
"""

import argparse
import os
import sys

# Make `import cann_local_lm` resolve when run directly or via -m without pip.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cann_local_lm import generate as _generate  # the generate subcommand handler
from cann_local_lm import chat as _chat  # the chat subcommand handler


def _load_serve_cli():
    serving_root = os.path.normpath(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..",
            "..",
            "..",
            "serving",
            "python",
        )
    )
    if os.path.isdir(serving_root) and serving_root not in sys.path:
        sys.path.insert(0, serving_root)
    try:
        from cann_local_lm_serving import serve_cli

        return serve_cli
    except ImportError:
        return None


def _missing_serve(_args):
    print(
        "cann_local_lm serve requires cann-local-lm-serving (pip install cann-local-lm-serving)",
        file=sys.stderr,
    )
    return 2


def build_parser():
    ap = argparse.ArgumentParser(
        prog="cann_local_lm",
        description="CANN-LM CLI. Subcommands: generate, chat, serve.",
    )
    sub = ap.add_subparsers(dest="command", required=True, metavar="<command>")

    # generate
    g = sub.add_parser("generate", help="generate text from a prompt")
    _generate.add_args(g)
    g.set_defaults(func=_generate.run)

    # chat
    c = sub.add_parser("chat", help="interactive multi-turn chat")
    _chat.add_args(c)
    c.set_defaults(func=_chat.run)

    # serve (optional cann-local-lm-serving package)
    s = sub.add_parser("serve", help="start an OpenAI-compatible HTTP server")
    serve_cli = _load_serve_cli()
    if serve_cli is not None:
        serve_cli.add_args(s)
        s.set_defaults(func=serve_cli.run)
    else:
        s.set_defaults(func=_missing_serve)

    return ap


def main(argv=None):
    ap = build_parser()
    args, unknown = ap.parse_known_args(argv)
    if unknown and args.func is not _missing_serve:
        ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
