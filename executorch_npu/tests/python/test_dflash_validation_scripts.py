# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[2] / "examples/scripts/dflash_validation"


def write_command(path, body):
    path.write_text("#!/usr/bin/env bash\nset -e\n" + body + "\n")
    path.chmod(0o755)


@pytest.fixture
def script_env(tmp_path):
    tools = tmp_path / "bin"
    tools.mkdir()
    return {
        "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
        "RUN": str(tmp_path / "validation run"),
    }


@pytest.fixture
def ssh_env(tmp_path, script_env):
    if shutil.which("rsync") is None:
        pytest.skip("rsync is required for the transfer tests")
    remote_home = tmp_path / "NPU home"
    remote_home.mkdir()
    tools = tmp_path / "bin"
    write_command(
        tools / "ssh",
        "if [[ $1 == -- ]]; then shift; fi\n"
        '[[ $1 == test-npu ]]\nshift\ncd -- "$TEST_NPU_HOME"\n'
        'exec env -i TEST_NPU_HOME="$PWD" PATH="$PATH" bash -c "$*"',
    )
    write_command(tools / "sudo", "exit 1")
    return script_env | {
        "TEST_NPU_HOME": str(remote_home),
        "NPU_HOST": "test-npu",
        "NPU_RUN": str(remote_home / "device artifacts"),
        "RSYNC_RSH": "ssh",
    }


def device(env, *args):
    subprocess.run(
        ["bash", str(SCRIPTS / "device.sh"), *args],
        env=env,
        cwd=Path(env["RUN"]).parent,
        check=True,
    )


def test_package_uploads_only_pte_and_ptd_to_device(tmp_path, ssh_env):
    export = tmp_path / "CPU export"
    export.mkdir()
    weights = tmp_path / "external weights"
    weights.write_bytes(b"weights")
    ptd = "ascend.weights.package.ge_aot.ptd"
    (export / ptd).symlink_to(weights)
    (export / "model.pte").write_bytes(b"program")
    (export / "capture.pt2").write_bytes(b"CPU intermediate")

    device(ssh_env, "package", "gemma-dflash", str(export))

    dest = Path(ssh_env["NPU_RUN"]) / "packages/gemma-dflash"
    assert {p.name for p in dest.iterdir()} == {"model.pte", ptd}
    assert (dest / "model.pte").read_bytes() == b"program"
    assert not (dest / ptd).is_symlink()
    assert (dest / ptd).read_bytes() == b"weights"
    log = (Path(ssh_env["RUN"]) / "device-logs/gemma-dflash-sha256.log").read_text()
    assert "model.pte: OK" in log and f"{ptd}: OK" in log


def test_native_runner_uses_npu_paths_without_a_checkout(ssh_env):
    cpu = Path(ssh_env["RUN"])
    inputs = cpu / "inputs/gemma4"
    inputs.mkdir(parents=True)
    (inputs / "zh_short.tokens").write_bytes(b"tokens")
    npu = Path(ssh_env["NPU_RUN"])
    runners = npu.parent / "runners"
    runners.mkdir()
    setup = npu.parent / "cann setup.sh"
    setup.write_text("export DEVICE_ENV_LOADED=1\n")
    write_command(
        runners / "executorch_npu_dflash_runner",
        '[[ $RUN == "$TEST_NPU_HOME/device artifacts" && $DEVICE_ENV_LOADED == 1 ]]\n'
        '[[ $1 == "$RUN/packages/gemma-dflash" && $2 == "$RUN/inputs/gemma4/zh_short.tokens" ]]\n'
        '[[ -s $2 ]]\necho "ASCEND_SESSION_TOKEN token_id=7"',
    )
    env = ssh_env | {
        "NPU_RUNNER_DIR": str(runners),
        "NPU_CANN_ENV_SCRIPT": str(setup),
        "CANN_ENV_SCRIPT": str(cpu / "CPU-only CANN setup"),
        "CANN_ET_BUILD_DIR": str(cpu / "CPU build"),
    }
    device(env, "inputs")
    device(env, "draft-smoke", "gemma")

    assert (npu / "inputs/gemma4/zh_short.tokens").read_bytes() == b"tokens"
    assert "token_id=7" in (cpu / "device-logs/gemma-draft-smoke.log").read_text()


def test_bench_runs_driver_and_returns_results_from_npu(tmp_path, ssh_env):
    tools = tmp_path / "bin"
    write_command(tools / "npu-smi", "exit 0")
    write_command(
        tools / "python3",
        '[[ $1 == "$RUN/scripts/benchmark.py" && -s $1 && $2 == run ]]\n'
        "while [[ $1 != --output ]]; do shift; done\n"
        '[[ $2 == "$TEST_NPU_HOME/device artifacts/device-results/gemma-resident" ]]\n'
        'echo result > "$2/summary.json"',
    )
    device(ssh_env, "bench", "gemma")

    result = Path(ssh_env["RUN"]) / "device-results/gemma-resident/summary.json"
    assert result.read_text() == "result\n"


def test_remote_build_defaults_to_npu_source_tree(ssh_env):
    src = Path(ssh_env["NPU_RUN"]) / "device-src/executorch_npu"
    scripts = src / "examples/scripts"
    scripts.mkdir(parents=True)
    write_command(
        scripts / "build_runner.sh",
        '[[ $CANN_ET_BUILD_DIR == "$EXECUTORCH_NPU_ROOT/build/release" ]]\n'
        'mkdir -p -- "$CANN_ET_BUILD_DIR"',
    )
    device(ssh_env, "build")
    assert (src / "build/release").is_dir()


@pytest.mark.parametrize(
    ("settings", "selected"),
    [
        ({}, "sdk/build/release"),
        ({"CANN_ET_BUILD_DIR": "custom"}, "sdk/custom"),
        ({"CANN_ET_BUILD_DIR": "{root}/custom"}, "custom"),
        ({"CANN_ET_BUILD_DIR": "custom", "RUNNER_DIR": "{root}/runners"}, "runners"),
    ],
)
def test_text_smoke_uses_example_environment(tmp_path, script_env, settings, selected):
    write_command(
        tmp_path / "bin/python",
        'if [[ $1 != -m ]]; then exec "$REAL_PYTHON" "$@"; fi\n'
        '[[ ":$PYTHONPATH:" == *":$EXECUTORCH_NPU_ROOT/python:"* ]]\n'
        "echo 'ASCEND_SESSION_TOKEN token_id=7'\necho 'Generated text: seven'",
    )
    env = script_env | {
        "REAL_PYTHON": sys.executable,
        "EXECUTORCH_NPU_ROOT": str(tmp_path / "sdk"),
        "MODEL_ROOT": str(tmp_path / "models"),
        **{key: value.format(root=tmp_path) for key, value in settings.items()},
    }
    subprocess.run(
        ["bash", str(SCRIPTS / "text_smoke.sh"), "qwen"],
        env=env,
        cwd=tmp_path,
        check=True,
    )
    output = Path(env["RUN"]) / "device-results/text-smoke/qwen"
    for mode, runner in (("off", "stateful"), ("dflash", "dflash")):
        args = shlex.split((output / f"{mode}.command").read_text())
        assert args[args.index("--runner") + 1] == str(
            tmp_path / selected / f"executorch_npu_{runner}_runner"
        )
