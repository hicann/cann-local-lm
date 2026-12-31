#!/usr/bin/env python3
"""Read-only delivery check, independent of source replay and its input paths.

Measurements may also come from a separate streaming hash tool (one JSON
array [group, basename, bytes, sha256] per line). Never derive the expected
set of paths from a received model, measurement file or submitted contract.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


SLAB = "ar_experts_symw4_slab.bin"
QIDX = "ar_sparse_indexer.bin"
COUNTS = {
    "SymW4_B128": 30851,
    "W8_G256": 334,
    "FP32": 285,
    "FP16": 141,
    "FP8_E4M3FN": 128,
    "PLE_META": 1,
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def paths(ar, ple, release):
    for name in ["ar_toc.bin", QIDX] + [f"ar_bank_{i:02d}.bin" for i in range(41)]:
        yield "files", ar / "w8_g256" / name
    for name in ("ar_embed_f16.bin", "ar_ple_meta.bin"):
        yield "files", ar / name
    for i in range(1, 12):
        yield "files", ple / f"model-fp8-ple-{i:05d}.safetensors"
    for name in (
        "kidlv_trunks_v4.bin",
        "kidlv_toc_v4.bin",
        "ar_bank_40.bin",
        "expert_sha256.bin",
    ):
        yield "w24", release / name
    yield "w24", ar / "kidlv_slab" / SLAB


def measure(ar, ple, release):
    for group, path in paths(ar, ple, release):
        digest = hashlib.sha256()
        n = 0
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 << 20), b""):
                n += len(block)
                digest.update(block)
        check(n == path.stat().st_size, "short input " + path.name)
        yield [group, path.name, n, digest.hexdigest()]


def inventory(contract, measurements):
    expected = {(group, p.name) for group, p in paths(Path(), Path(), Path())}
    actual = {"files": {}, "w24": {}}
    for group, name, n, digest in measurements:
        check(
            (group, name) in expected
            and type(n) is int
            and n > 0
            and re.fullmatch("[0-9a-f]{64}", digest),
            "duplicate or invalid delivery row",
        )
        expected.remove((group, name))
        actual[group][name] = [n, digest]
    check(
        not expected and all(actual[group] == contract[group] for group in actual),
        "incomplete or changed delivery",
    )


def transcript(contract, ledger):
    """Reconcile the compact commitment with the separate per-field ledger."""
    h = hashlib.sha256()
    counts, offsets, inputs = Counter(), {QIDX: 64}, set()
    files = contract["files"]
    for raw in ledger:
        h.update(raw)
        field = json.loads(raw)
        name, fmt = field["file"], field["format"]
        start, length = field["offset"], field["length"]
        check(
            fmt in COUNTS and length > 0 and name in files and field["sources"],
            "unknown ledger field",
        )
        check(
            all(
                re.fullmatch("[0-9a-f]{64}", field[k])
                for k in ("sha256", "first", "last")
            ),
            "missing probes",
        )
        for key, shard, off, n, dtype, shape, digest in field["sources"]:
            check(
                key not in inputs
                and Path(shard).name == shard
                and off > 0
                and n > 0
                and dtype in ("BF16", "F16", "I32", "I64", "F8_E4M3")
                and all(size > 0 for size in shape)
                and re.fullmatch("[0-9a-f]{64}", digest),
                "duplicate or invalid source record",
            )
            inputs.add(key)
        if fmt == "FP8_E4M3FN":
            check(
                name == shard
                and dtype == "F8_E4M3"
                and start == off
                and 0 < start
                and length == n == 160003584
                and field["sha256"] == digest,
                "PLE physical slice",
            )
            offsets.setdefault(name, start)  # safetensors header
        if fmt == "SymW4_B128":
            if name == "ar_bank_40.bin":
                check(
                    key == "lm_head.weight"
                    and dtype == "BF16"
                    and start == 0
                    and length == 262225920,
                    "LM",
                )
            else:
                packed, scale, dims = field["sources"]
                rows, cols = packed[5]
                check(
                    packed[4] == "I32"
                    and scale[4:6] == ["F16", [rows, cols // 16]]
                    and dims[4:6] == ["I64", [2]]
                    and cols % 16 == 0
                    and length == rows * cols // 16 * 66,
                    "not signed W4 G128",
                )
        if fmt == "W8_G256":
            check(dtype == "BF16" and length % 132096 == 0, "not W8 G256")
        check(
            field["paddingRows"] == (128 if name == QIDX and fmt == "W8_G256" else 0),
            "unexpected padding",
        )
        check(
            start == offsets.get(name, 0) and start + length <= files[name][0],
            "overlap, hole or overflow",
        )
        offsets[name] = start + length
        counts[fmt] += 1
    check(
        counts == COUNTS == contract["counts"] and len(inputs) == 93443,
        "incomplete source replay",
    )
    check(
        offsets == {k: v[0] for k, v in files.items() if k != "ar_toc.bin"},
        "unaccounted delivery bytes",
    )
    check(h.hexdigest() == contract["ledgerSha256"], "per-field transcript mismatch")


def verify(path, trusted, measurements, ledger):
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == trusted, "untrusted target contract")
    contract = json.loads(raw)
    check(
        contract["layout"] == "AR-v4/KDLV-v1"
        and contract["schema"] == 1
        and contract["minimumAncestorBits"] == 4,
        "unsupported contract",
    )
    inventory(contract, measurements)
    transcript(contract, ledger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="op", required=True)
    scan, test = sub.add_parser("measure"), sub.add_parser("verify")
    for arg in ("ar", "ple", "release"):
        scan.add_argument(arg, type=Path)
    for arg in ("contract", "measurements", "ledger"):
        test.add_argument(arg, type=Path)
    test.add_argument("--trusted-sha256", required=True)
    args = parser.parse_args()
    if args.op == "measure":
        for row in measure(args.ar, args.ple, args.release):
            print(json.dumps(row, separators=(",", ":")))
    else:
        with args.measurements.open() as measurements, args.ledger.open("rb") as ledger:
            verify(
                args.contract,
                args.trusted_sha256,
                map(json.loads, measurements),
                ledger,
            )
        print(
            "TOC-v4 delivery and field inventory match; not on-device residency evidence"
        )
