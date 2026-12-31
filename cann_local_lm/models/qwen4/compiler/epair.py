# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Compile a GE EPair with the installed CANN toolkit."""

from contextlib import ExitStack
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from tools.targets import ROOT, load_target


def _resolve_fusion_switch(
    compiler: Path, profile: dict, options, env: dict[str, str]
) -> Path | None:
    for item in options:
        if item.startswith("GE_FUSION_SWITCH_FILE="):
            val = item.split("=", 1)[1].strip()
            if val:
                return Path(val).resolve(strict=True)
    env_val = env.get("GE_FUSION_SWITCH_FILE", "").strip()
    if env_val:
        return Path(env_val).resolve(strict=True)
    sibling = compiler.parent / "fusion_autoub_off.cfg"
    if sibling.is_file():
        return sibling.resolve(strict=True)
    if "fusion_switch" in profile:
        return (ROOT / profile["fusion_switch"]).resolve(strict=True)
    return None


def compile_epair(
    compiler,
    cann_env,
    graph,
    weights,
    output,
    *,
    target="kirin-x90",
    opp=(),
    options=(),
):
    compiler, cann_env, graph, weights = (
        Path(p).resolve(strict=True) for p in (compiler, cann_env, graph, weights)
    )
    output = Path(output)
    output.mkdir(parents=True)
    platform = load_target(target)
    profile = platform["compiler"]
    env = dict(os.environ)
    platform_options = []
    filtered_options = [
        item for item in options if not item.startswith("GE_FUSION_SWITCH_FILE=")
    ]
    fusion = _resolve_fusion_switch(compiler, profile, options, env)
    if fusion is not None:
        platform_options.append("GE_FUSION_SWITCH_FILE=" + str(fusion))
    directories = [str(Path(path).resolve(strict=True)) for path in opp]
    output_file = output / "model.omc"
    args = [str(compiler), str(graph), str(weights), "model"]
    command = [
        "bash",
        "-c",
        'environment=$1; so_dir=$2; opp=$3; shift 3; source "$environment" || exit $?; '
        'export LD_LIBRARY_PATH="$so_dir:$so_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; '
        'if [[ -n "$opp" ]]; then export ASCEND_CUSTOM_OPP_PATH="$opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"; fi; '
        'exec env "$@"',
        "cann-lm-ge",
        str(cann_env),
        str(compiler.parent),
        os.pathsep.join(directories),
        *platform_options,
        *filtered_options,
        "SOC_VERSION=" + platform["soc"],
        "GE_EXTERNAL_WEIGHT=" + str(profile["external_weight"]),
        *args,
    ]
    log = output / "compile.log"
    with ExitStack() as resources, log.open("wb") as stream:
        if profile["external_weight"] == 2:
            # GE can reuse a kernel from an earlier OPP build with the same operator and shape.
            env["GE_OP_COMPILER_CACHE_DIR"] = resources.enter_context(
                TemporaryDirectory(prefix=".ge-cache-", dir=output.resolve())
            )
        result = subprocess.run(
            command, cwd=output, env=env, stdout=stream, stderr=subprocess.STDOUT
        )
    (output / "compile.rc").write_text(str(result.returncode) + "\n")
    if (
        result.returncode
        or not output_file.is_file()
        or output_file.stat().st_size == 0
    ):
        raise RuntimeError(
            f"GE exited {result.returncode} without a valid {output_file.name}. See {log}"
        )
    return output_file
