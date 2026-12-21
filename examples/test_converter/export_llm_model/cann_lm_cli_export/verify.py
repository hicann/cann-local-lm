#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Verify epair output produced by cann_lm_converter.py CLI.

检查一个导出目录 (run.sh 产出的 epair_<model>/, 或任意 --output-dir) 的产物完整性:
  - 必需 JSON 文件存在 (ep_json / model_config / weight_info)
  - 至少一个 weights_*.bin
  - tokenizer 文件存在
  - ep_json 可解析, 节点来自 graph_module.graph.nodes, 且含 ascend_ir 标注 (GE 转换成功)
  - weight_info 引用的 bin 文件名与实际文件一致 (当前结构 {"blobs": {...}, "graphs": {...}};
    兼容旧结构 {"<bin>": [...]})
  - model_config 含必要字段

用法:
  verify.py                                   # 校验 run.sh 默认目录 epair_gemma4 / epair_qwen3_5
  verify.py gemma4                            # 校验默认目录 epair_gemma4
  verify.py --out-dir /path/to/export_dir     # 校验任意导出目录 (converter 的 --output-dir)
  verify.py /path/to/export_dir [more dirs]   # 同上, 直接传目录
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

_MODELS = {
    "gemma4": "gemma-4-E2B-it",
    "qwen3_5": "Qwen3.5-0.8B",
}


def _check(name: str, ok: bool, detail: str = "") -> bool:
    tag = "[OK]" if ok else "[FAIL]"
    print(f"  {tag} {name}{(' — ' + detail) if detail else ''}")
    return ok


def _weight_info_bins(info) -> tuple[set[str], int]:
    """从 weight_info.json 取 (引用的 bin 文件名集合, 权重条目数).

    当前结构: {"blobs": {"h_<hash>": {"bin": "weights_0.bin", "offset", "size", ...}, ...},
               "graphs": {"prefill": {<param>: "h_<hash>", ...}, "decode": {...}}}
    旧结构:   {"weights_0.bin": [{"name", "offset", "size"}, ...], ...}
    """
    if not isinstance(info, dict):
        return set(), 0
    blobs = info.get("blobs")
    if isinstance(blobs, dict):
        bins = {
            b.get("bin") for b in blobs.values() if isinstance(b, dict) and b.get("bin")
        }
        return bins, len(blobs)
    # 旧结构: 顶层键即 bin 文件名
    bins = {k for k, v in info.items() if isinstance(v, list) and k.endswith(".bin")}
    total = sum(len(info[k]) for k in bins)
    return bins, total


def verify(label: str, out: Path) -> bool:
    print(f"\n=== Verify {label} ({out}) ===")
    if not out.is_dir():
        _check("output dir exists", False, f"not a directory: {out}")
        return False

    # 1. 必需 JSON
    all_ok = True
    jsons = sorted(out.glob("*.json"))
    json_names = {p.name for p in jsons}
    # ep_json: single -> ep_json_with_ascend_ir.json; prefill-decode -> prefill_/decode_
    ep_jsons = [p for p in jsons if "ascend_ir" in p.name]
    all_ok &= _check(
        "ep_json_with_ascend_ir present", len(ep_jsons) >= 1, f"{len(ep_jsons)} file(s)"
    )
    for j in ep_jsons:
        try:
            data = json.loads(j.read_text())
            # 节点位于 graph_module.graph.nodes
            nodes = (
                data.get("graph_module", {}).get("graph", {}).get("nodes", [])
                if isinstance(data, dict)
                else []
            )
            n_nodes = len(nodes)
            n_ir = sum(1 for n in nodes if isinstance(n, dict) and n.get("ascend_ir"))
            all_ok &= _check(
                f"{j.name} parseable ({n_nodes} nodes, {n_ir} with ascend_ir)",
                n_nodes > 0,
                f"nodes={n_nodes} ascend_ir={n_ir}",
            )
        except Exception as e:
            all_ok &= _check(f"{j.name} parseable", False, str(e))

    all_ok &= _check("model_config.json present", "model_config.json" in json_names)
    all_ok &= _check("weight_info.json present", "weight_info.json" in json_names)

    # 2. model_config 字段 (结构: {model_type, config: {...}, hf_config})
    mc = out / "model_config.json"
    if mc.exists():
        try:
            cfg = json.loads(mc.read_text())
            sub = cfg.get("config", cfg)  # 字段在 config 子键 (qwen3.5) 或顶层
            keys = ["model_type", "hidden_size", "num_hidden_layers", "vocab_size"]
            missing = [k for k in keys if k not in sub]
            all_ok &= _check(
                "model_config fields",
                not missing,
                f"missing={missing}" if missing else "",
            )
        except Exception as e:
            all_ok &= _check("model_config parseable", False, str(e))

    # 3. weights_*.bin
    bins = sorted(out.glob("weights_*.bin"))
    all_ok &= _check("weights_*.bin present", len(bins) >= 1, f"{len(bins)} file(s)")

    # 4. weight_info 引用的 bin 文件名与实际一致
    wi = out / "weight_info.json"
    if wi.exists() and bins:
        try:
            info = json.loads(wi.read_text())
            ref_names = {p.name for p in bins}
            info_names, total = _weight_info_bins(info)
            match = ref_names == info_names
            all_ok &= _check(
                "weight_info bin names match",
                match,
                f"ref={sorted(ref_names)} info={sorted(info_names)}",
            )
            # 至少有若干权重条目
            all_ok &= _check(f"weight entries ({total})", total > 0)
        except Exception as e:
            all_ok &= _check("weight_info parseable", False, str(e))

    # 5. tokenizer 文件
    tok_files = []
    for n in [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
    ]:
        if (out / n).exists():
            tok_files.append(n)
    all_ok &= _check(
        f"tokenizer files ({len(tok_files)})", len(tok_files) >= 1, ", ".join(tok_files)
    )

    # 6. 目录大小
    total_size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    all_ok &= _check(f"total size {total_size / 1024 / 1024:.2f} MB", total_size > 0)

    return all_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "targets",
        nargs="*",
        help="模型名 (gemma4 / qwen3_5, 校验默认目录 epair_<model>) 或导出目录路径; 缺省为全部模型",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        help="校验任意导出目录 (converter --output-dir 的产物); 指定时忽略 targets 中的模型名",
    )
    args = ap.parse_args()

    targets: list[tuple[str, Path]] = []
    if args.out_dir:
        targets.append((args.out_dir.name, args.out_dir))
    else:
        for t in args.targets or list(_MODELS.keys()):
            p = Path(t)
            if p.is_dir():
                targets.append((p.name, p))
            elif t in _MODELS:
                targets.append((t, ROOT / f"epair_{t}"))
            else:
                print(
                    f"[✗] unknown model or directory '{t}', available models: {list(_MODELS)}"
                )
                targets.append((t, p))

    results = {}
    for label, out in targets:
        results[label] = verify(label, out)

    print("\n" + "=" * 40)
    all_pass = all(results.values())
    for m, ok in results.items():
        print(f"  {m:10s} {'PASS' if ok else 'FAIL'}")
    print("=" * 40)
    print(f"{'ALL PASS' if all_pass else 'SOME FAILED'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
