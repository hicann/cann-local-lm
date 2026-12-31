# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Python 3.10+, curl, torch, safetensors. Run in a dedicated directory."""

import argparse, concurrent.futures, hashlib, json, subprocess
from pathlib import Path

REPO = "ultimaterex/Qwen4-35B-A3B-W4A16-AutoRound"
REV = "4ffea364993cef666baef2e9255edf9dbc5bb695"
src = Path("source")
out = Path("g128")


def check(path, item):
    if path.stat().st_size != item["size"]:
        raise ValueError(f"Wrong size: {path}")
    if "lfs" in item:
        h = hashlib.sha256()
        expected = item["lfs"]["sha256"]
    else:
        h = hashlib.sha1(f"blob {item['size']}\0".encode())
        expected = item["blobId"]
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8388608), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path}")


def fetch(item):
    name = item["rfilename"]
    if ".." in Path(name).parts or Path(name).is_absolute():
        raise ValueError(name)
    p = src / name
    if p.exists():
        check(p, item)
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    subprocess.run(
        [
            "curl",
            "-fsSL",
            "--retry",
            "6",
            "-C",
            "-",
            "-o",
            str(tmp),
            f"https://huggingface.co/{REPO}/resolve/{REV}/{name}",
        ],
        check=True,
    )
    check(tmp, item)
    tmp.rename(p)
    print("verified", name, flush=True)


def convert():
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    torch.set_num_threads(4)
    index = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    out.mkdir(exist_ok=True)
    manifest = dict(
        repo=REPO,
        revision=REV,
        main_group_size=128,
        mtp_group_size=32,
        activation="A8",
        kv_cache="K8V8",
        weight_map={},
    )

    def lookup(key):
        if index[key] == file:
            return f.get_tensor(key)
        with safe_open(str(src / index[key]), framework="pt") as other:
            return other.get_tensor(key)

    for file in sorted(set(index.values())):
        data = {}
        with safe_open(str(src / file), framework="pt") as f:
            keys = set(f.keys())
            if keys != {k for k, v in index.items() if v == file}:
                raise ValueError(file)
            if file.startswith("model-fp8-ple") and all(
                f.get_slice(k).get_dtype() == "F8_E4M3" for k in keys
            ):
                for k in keys:
                    manifest["weight_map"][k] = str(src / file)
                continue
            for k in sorted(keys):
                if (
                    not k.startswith("mtp.")
                    and k.endswith((".weight_shape", ".weight_scale"))
                    and (k.rsplit("_", 1)[0] + "_packed") in index
                ):
                    continue
                w = f.get_tensor(k)
                if not k.startswith("mtp.") and k.endswith(".weight_packed"):
                    base = k.removesuffix("_packed")
                    s = lookup(base + "_scale")
                    n, width = w.shape
                    if lookup(base + "_shape").tolist() != [n, width * 8]:
                        raise ValueError(k)
                    # compressed-tensors offset binary -> signed two's complement.
                    b = w.view(torch.uint8) ^ 0x88
                    if s.shape == (n, width // 16):
                        q, scale = b, s.half()
                    else:
                        raise ValueError(k)
                else:
                    data[k] = (
                        w.float()
                        if "norm" in k.lower()
                        else (w.half() if w.dtype == torch.bfloat16 else w)
                    )
                    if (
                        data[k].dtype == torch.float16
                        and not torch.isfinite(data[k]).all()
                    ):
                        raise ValueError(k)
                    continue
                if not torch.isfinite(scale).all():
                    raise ValueError(k)
                data[base + "_s4"] = q
                data[base + "_scale"] = scale
        target = out / file
        if target.exists():
            raise FileExistsError(target)
        save_file(data, str(target))
        with safe_open(str(target), framework="pt") as f:
            if set(f.keys()) != set(data) or any(
                f.get_slice(k).get_dtype() == "BF16" for k in f.keys()
            ):
                raise ValueError(file)
        manifest["weight_map"].update(dict.fromkeys(data, str(target)))
        print("converted", file, len(data), flush=True)
    (out / "index.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))


def verify():
    import torch
    from safetensors import safe_open
    from contextlib import ExitStack
    from collections import Counter

    torch.set_num_threads(1)
    srcmap = json.loads((src / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    meta = json.loads((out / "index.json").read_text())
    result = meta["weight_map"]
    counts = Counter()
    if (
        meta["revision"],
        meta["main_group_size"],
        meta["mtp_group_size"],
        meta["activation"],
        meta["kv_cache"],
    ) != (REV, 128, 32, "A8", "K8V8"):
        raise ValueError("Unexpected profile")
    with ExitStack() as stack:
        files = {
            p: stack.enter_context(safe_open(p, framework="pt"))
            for p in set(result.values()) | {str(src / p) for p in srcmap.values()}
        }
        for p in set(result.values()):
            if set(files[p].keys()) != {k for k, v in result.items() if v == p}:
                raise ValueError(p)
        for k, p in srcmap.items():
            original = files[str(src / p)].get_tensor(k)
            key = k
            if (
                not k.startswith("mtp.")
                and k.endswith("_shape")
                and k[:-6] + "_packed" in srcmap
            ):
                continue
            if not k.startswith("mtp.") and k.endswith("_packed"):
                key = k[:-7] + "_s4"
                expected = original.view(torch.uint8) ^ 136
                counts["main_W4"] += 1
            elif "norm" in k.lower():
                expected = original.float()
                counts["norm"] += 1
            else:
                expected = (
                    original.half() if original.dtype == torch.bfloat16 else original
                )
            actual = files[result[key]].get_tensor(key)
            if (
                actual.dtype != expected.dtype
                or actual.shape != expected.shape
                or (
                    not torch.equal(
                        actual.reshape(-1).view(torch.uint8),
                        expected.reshape(-1).view(torch.uint8),
                    )
                )
            ):
                raise ValueError(key)
            if actual.dtype == torch.bfloat16:
                raise ValueError(key)
            if k.endswith("_packed"):
                scale = files[result[k[:-7] + "_scale"]].get_tensor(k[:-7] + "_scale")
                group = 32 if k.startswith("mtp.") else 128
                if scale.shape != (original.size(0), original.size(1) * 8 // group):
                    raise ValueError(k)
                if group == 32:
                    counts["mtp_W4"] += 1
            counts["checked"] += 1
    if counts["checked"] != len(result):
        raise ValueError("Output coverage")
    print("PASS", dict(counts), "BF16=0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verify()
        raise SystemExit
    if not args.offline:
        meta = json.loads(
            subprocess.check_output(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "5",
                    f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true",
                ]
            )
        )
        if meta["sha"] != REV:
            raise ValueError("Unexpected revision")
        with concurrent.futures.ThreadPoolExecutor(6) as pool:
            list(pool.map(fetch, meta["siblings"]))
    if not args.download_only:
        convert()
        verify()
