# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Prepare shared prompts on CPU, run resident native requests on NPU, and report speedups."""

import argparse
import csv
import hashlib
import json
import math
import os
import shlex
import statistics
import struct
import subprocess
import sys
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path


PROMPTS = {
    "zh_short": "请用简明的中文解释为什么海水通常呈蓝色。",
    "zh_long": "为第一次去苏州的游客规划一个雨天的半日步行路线。请用中文写三段，每段说明一个停靠点、看什么以及如何步行到下一站。",
    "en_short": "Explain why leaves change color in autumn in plain English.",
    "en_long": "A community library wants to start a seed exchange. Write a practical plan in English with three steps, including how to label seeds, lend them, and welcome first-time gardeners.",
    "code_short": "Write a Python function that merges two sorted lists. Return only code.",
    "code_long": "Write a Python class named RingBuffer using a fixed-size list and indices. Implement append and pop_left, raise an exception on an empty buffer, and include an example. Return only Python code.",
    "repeat_short": "Repeat the word 'sunshine' 80 times, separated by single spaces. Start immediately.",
    "repeat_long": "Continue this pattern for 80 more items with no numbering, commentary or changes: red green blue red green blue red green blue red green blue red green blue",
}
MODES = ("ordinary", "dflash")
PTD = "ascend.weights.package.ge_aot.ptd"
METRICS = ("request_ms", "decode_ms")
TRIAL_MARKER = "ASCEND_BENCHMARK_TRIAL "


def dump(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text())


def prepare(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = load(args.model / "config.json")
    config = model.get("text_config", model)
    generation = args.model / "generation_config.json"
    eos = load(generation).get("eos_token_id") if generation.exists() else None
    eos = config.get("eos_token_id") if eos is None else eos
    family = config["model_type"]
    manifest = dict(
        model=args.model.name,
        capacity=args.capacity,
        cases={},
        eos_ids=eos if isinstance(eos, list) else [eos],
        window=config.get("sliding_window") if family == "gemma4_text" else None,
    )
    if not all(isinstance(value, int) for value in manifest["eos_ids"]):
        raise ValueError("invalid end-of-sequence IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, prompt in PROMPTS.items():
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if not 4 <= len(tokens) < args.capacity:
            raise ValueError(
                f"{name}: prompt length {len(tokens)} outside benchmark context"
            )
        payload = struct.pack(f"<{len(tokens)}q", *tokens)
        (args.output / f"{name}.tokens").write_bytes(payload)
        (args.output / f"{name}.pos").write_bytes(
            struct.pack(f"<{len(tokens)}q", *range(len(tokens)))
        )
        manifest["cases"][name] = dict(
            prompt=prompt,
            rendered=text,
            ids=tokens,
            sha256=hashlib.sha256(payload).hexdigest(),
        )
    dump(args.output / "manifest.json", manifest)


def native_command(args, manifest, name, mode, plan):
    prompt_path = args.inputs / f"{name}.tokens"
    namespace = f"resident-benchmark-{mode}"
    options = [
        "--benchmark-manifest",
        str(plan),
        "--warmup",
        str(args.warmups),
        "--repeats",
        str(args.repeats),
    ]
    if mode == "dflash":
        return [
            str(args.bin_dir / "executorch_npu_dflash_runner"),
            str(args.dflash_package),
            str(prompt_path),
            str(args.tokens),
            str(args.device_id),
            namespace,
            "--provider",
            "dflash",
            "--draft-tokens",
            str(args.draft_tokens),
            *options,
        ]
    folder = args.ordinary_package
    command = [
        str(args.bin_dir / "executorch_npu_stateful_runner"),
        "session",
        str(folder / "model.pte"),
        str(folder / PTD),
        "prefill",
        str(prompt_path),
        str(args.inputs / f"{name}.pos"),
        "decode",
        str(len(manifest["cases"][name]["ids"])),
        "1,1",
        str(args.tokens),
        str(args.device_id),
        namespace,
        "--max-seq-len",
        str(manifest["capacity"]),
    ]
    command += (
        ["--mask-window", str(manifest["window"])]
        if manifest["window"]
        else ["--causal-mask"]
    )
    for eos in manifest["eos_ids"]:
        command.extend(("--eos-token", str(eos)))
    return command + options


def arguments(line):
    return dict(field.split("=", 1) for field in line.split()[1:] if "=" in field)


def validate_observation(observation, eos, budget):
    expected_metrics = (*METRICS, "ttft_ms")
    ids = observation["ids"]
    if (
        not ids
        or len(ids) > budget
        or any(key not in observation for key in expected_metrics)
    ):
        raise ValueError("incomplete token/timing output")
    if any(
        not math.isfinite(observation[key]) or observation[key] < 0
        for key in expected_metrics
    ):
        raise ValueError("invalid request timing")
    if not math.isclose(
        observation["request_ms"],
        observation["ttft_ms"] + observation["decode_ms"],
        rel_tol=1e-8,
    ):
        raise ValueError("request timing differs from its components")
    if any(token in eos for token in ids[:-1]) or (
        ids[-1] not in eos and len(ids) != budget
    ):
        raise ValueError("invalid stop condition")
    if observation["mode"] == "dflash":
        stats = observation["stats"]
        if not {"candidates", "accepted_drafts"} <= stats.keys() or not (
            0 <= stats["accepted_drafts"] <= stats["candidates"]
        ):
            raise ValueError("invalid DFlash proposal counts")
    observation["stop"] = "eos" if ids[-1] in eos else "limit"


def read_requests(log, manifest, info, mode):
    requests = []
    with log.open(errors="replace") as stream:
        for line in stream:
            if line.startswith(TRIAL_MARKER):
                marker = arguments(line)
                requests.append(
                    dict(
                        case=marker["case"],
                        trial=int(marker["trial"]),
                        mode=mode,
                        ids=[],
                        stats={},
                    )
                )
            elif line.startswith("ASCEND_SESSION_TOKEN "):
                requests[-1]["ids"].append(int(arguments(line)["token_id"]))
            elif line.startswith("ASCEND_SESSION_TIMING "):
                requests[-1].update(
                    {key: float(value) for key, value in arguments(line).items()}
                )
            elif line.startswith("ASCEND_SPECULATIVE_STATS "):
                requests[-1]["stats"] = {
                    key: int(value) for key, value in arguments(line).items()
                }
    expected = [
        (name, trial)
        for name in info["cases"]
        for trial in range(-info["warmups"], info["repeats"])
    ]
    if [(request["case"], request["trial"]) for request in requests] != expected:
        raise ValueError("incomplete or out-of-order benchmark requests")
    for request in requests:
        validate_observation(request, manifest["eos_ids"], info["tokens"])
    return requests


def quote_manifest_field(path):
    return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'


def write_plan(args, manifest, cases):
    lines = []
    for name in cases:
        case = manifest["cases"][name]
        size = len(case["ids"])
        tokens = args.inputs / f"{name}.tokens"
        payload = tokens.read_bytes()
        if hashlib.sha256(payload).hexdigest() != case[
            "sha256"
        ] or payload != struct.pack(f"<{size}q", *case["ids"]):
            raise ValueError(f"input tokens changed: {name}")
        if size < 1 or size + args.tokens > manifest["capacity"]:
            raise ValueError(
                f"{name} exceeds context with {args.tokens} generated tokens"
            )
        positions = args.inputs / f"{name}.pos"
        if positions.read_bytes() != struct.pack(f"<{size}q", *range(size)):
            raise ValueError(f"input positions changed: {name}")
        token_path = quote_manifest_field(tokens)
        position_path = quote_manifest_field(positions)
        lines.append(f"{name} {token_path} {position_path} {size} -")
    plan = args.output / "cases.tsv"
    plan.write_text("\n".join(lines) + "\n")
    return plan


def execute(command, log, manifest, info, mode):
    completed = log.with_suffix(".complete")
    completed.unlink(missing_ok=True)
    print(
        f"Running resident {mode} model across {len(info['cases'])} prompts", flush=True
    )
    env = dict(os.environ, CANN_SESSION_TIMING="1")
    with log.open("w") as stream:
        status = subprocess.run(
            command, stdout=stream, stderr=subprocess.STDOUT, env=env
        )
    if status.returncode:
        raise RuntimeError(f"resident runner exited {status.returncode}: {log}")
    try:
        requests = read_requests(log, manifest, info, mode)
    except (ValueError, KeyError, IndexError) as error:
        raise RuntimeError(f"invalid resident benchmark log {log}: {error}") from error
    for item in requests:
        stem = f"{item['case']}.{item['trial']:+d}.{mode}.json"
        dump(log.parent / stem, item)
    completed.touch()


def identity(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def run(args):
    args.inputs = args.inputs.resolve()
    args.output = args.output.resolve()
    manifest = load(args.inputs / "manifest.json")
    files = [
        p / f
        for p in (args.ordinary_package, args.dflash_package)
        for f in ("model.pte", PTD)
        if p
    ]
    files += [
        args.bin_dir / "executorch_npu_stateful_runner",
        args.bin_dir / "executorch_npu_dflash_runner",
    ]
    info = dict(
        model=manifest["model"],
        measurement="resident",
        tokens=args.tokens,
        draft_tokens=args.draft_tokens,
        warmups=args.warmups,
        repeats=args.repeats,
        device=args.device_id,
        input_sha256=hashlib.sha256(
            (args.inputs / "manifest.json").read_bytes()
        ).hexdigest(),
        binaries_and_packages=[identity(p) for p in files],
        cases=args.cases or list(manifest["cases"]),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    report = args.output / "run.json"
    if report.exists() and load(report) != info:
        raise ValueError(
            "run settings, model files, or binaries changed; choose a new --output"
        )
    cases = info["cases"]
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("benchmark requires distinct prompts")
    plan = write_plan(args, manifest, cases)
    dump(report, info)
    commands = {
        mode: native_command(args, manifest, cases[0], mode, plan) for mode in MODES
    }
    with (args.output / "commands.sh").open("w") as script:
        for mode, command in commands.items():
            log = args.output / f"{mode}.log"
            print(
                "CANN_SESSION_TIMING=1",
                shlex.join(command),
                ">",
                shlex.quote(str(log)),
                "2>&1",
                file=script,
            )
    for mode, command in commands.items():
        if args.mode in ("both", mode):
            execute(command, args.output / f"{mode}.log", manifest, info, mode)
    if args.mode == "both":
        return report_results(args.output)


def compare(first, second):
    for index, (a, b) in enumerate(zip_longest(first["ids"], second["ids"])):
        if a != b:
            return {"index": index, "ordinary": a, "dflash": b}
    return (
        None
        if first["stop"] == second["stop"]
        else {"stop": [first["stop"], second["stop"]]}
    )


def summarize_prompt(records, name, cfg, metrics):
    observations = {mode: [] for mode in MODES}
    differences = []
    for trial in range(-cfg["warmups"], cfg["repeats"]):
        pair = [load(records / f"{name}.{trial:+d}.{mode}.json") for mode in MODES]
        first_diff = compare(*pair)
        if first_diff is not None:
            differences.append({"trial": trial, "first_difference": first_diff})
        if trial >= 0:
            for r in pair:
                observations[r["mode"]].append(r)
    row = dict(case=name, category=name.split("_")[0], exact=not differences)
    for mode, runs in observations.items():
        counts = [len(r["ids"]) for r in runs]
        row[mode + "_tokens"] = counts
        for metric in (*metrics, "ttft_ms"):
            row[f"{mode}_{metric}"] = statistics.median(r[metric] for r in runs)
    proposals = sum(r["stats"]["candidates"] for r in observations["dflash"])
    accepted = sum(r["stats"]["accepted_drafts"] for r in observations["dflash"])
    row.update(candidates=proposals, accepted=accepted)
    for metric in metrics:
        measured = row[f"dflash_{metric}"]
        row[metric + "_speedup"] = (
            row[f"ordinary_{metric}"] / measured if measured > 0 else None
        )
    return row, differences


def aggregate(rows, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[row["category"]].append(row)
    result = {}
    for group, items in [*groups.items(), ("all", rows)]:
        stats = {
            "prompts": len(items),
            "all_tokens_exact": all(row["exact"] for row in items),
        }
        for metric in metrics:
            ratios = [row[metric + "_speedup"] for row in items]
            if all(r and r > 0 and math.isfinite(r) for r in ratios):
                stats[metric + "_geomean"] = statistics.geometric_mean(ratios)
                stats[metric + "_median"] = statistics.median(ratios)
        result[group] = stats
    return result


def report_results(folder):
    cfg = load(folder / "run.json")
    resident = cfg.get("measurement") == "resident"
    if resident and not all((folder / f"{mode}.complete").is_file() for mode in MODES):
        raise ValueError(
            f"both resident modes must complete before reporting: {folder}"
        )
    metrics = METRICS if resident else (*METRICS, "wall_ms")
    rows, mismatches = [], {}
    for name in cfg["cases"]:
        row, diff = summarize_prompt(folder, name, cfg, metrics)
        rows.append(row)
        if diff:
            mismatches[name] = diff
    with (folder / "prompts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    result = {
        "model": cfg["model"],
        "measurement": cfg.get("measurement", "fresh_process"),
        "groups": aggregate(rows, metrics),
        "mismatches": mismatches,
    }
    print(json.dumps(result, indent=2))
    dump(folder / "summary.json", result)
    return 1 if mismatches else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--model", type=Path, required=True)
    prep.add_argument("--capacity", type=int, required=True)
    prep.add_argument("--output", type=Path, required=True)
    bench = sub.add_parser("run")
    for key in ("inputs", "bin-dir", "ordinary-package", "dflash-package", "output"):
        bench.add_argument("--" + key, type=Path, required=True)
    bench.add_argument("--device-id", type=int, default=0)
    bench.add_argument("--draft-tokens", type=int, default=4)
    bench.add_argument("--tokens", type=int, default=64)
    bench.add_argument("--warmups", type=int, default=1)
    bench.add_argument("--repeats", type=int, default=3)
    bench.add_argument("--mode", choices=("ordinary", "dflash", "both"), default="both")
    bench.add_argument("--cases", nargs="+", choices=list(PROMPTS))
    report = sub.add_parser("report")
    report.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        return prepare(args)
    if args.action == "report":
        return report_results(args.output)
    if args.repeats < 1 or args.warmups < 1 or min(args.tokens, args.draft_tokens) <= 0:
        parser.error(
            "resident runs require positive warmups, repeats, tokens and draft tokens"
        )
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
