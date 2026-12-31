#!/usr/bin/env python3
"""Derive review candidates or verify a separately pinned Rev-13 contract.

Never treat --candidate as authorization. For --verify, supply the SHA-256
from release control, NOT a checksum read from the candidate directory.
Optional wire output is private, little endian and only produced after replay.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct

try:
    import numpy as np
except ImportError:
    np = None

if __package__:
    from . import v70_target as target
else:
    import v70_target as target

check, sha = target.check, target.sha
CHECKER = (
    Path(__file__).resolve().parents[2]
    / "backends/kirin_cann/debug_suite/m2_decode/check_hybrid.py"
)
REVISION = "d00e9da4f327984aaf5d8316a99329d5817617c470019de6f064be43d02d21d3"
CHECKPOINT = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"
FILES = {
    "bank": "580e81b0887c007c0e95132d4b32e6da179e85967c7f7f71ba7d1a76e3598a11",
    "aux": "776a00866c4e2e7d3f4d2ca51cffa293cd742393cd4331dad82b752a1978b76f",
    "selector": "39585a84cafa13c16c58b8943407a3e5dbcb65c497a6798c409efddcfc93cf03",
    "lm": target.LM,
}
FORMATS = {"W8_G256": (0, 64), "AW4_G256": (1, 64), "FP32": (3, 1)}
EXTERNAL = {"selector": (64, 129126400), "lm": (0, 262225920)}


def samples(data, fmt):
    """FP32 first and last physical row groups; preserve signed W4 scales."""
    if fmt == "FP32":
        values = np.frombuffer(data, "<f4")
        yield values[:128]
        yield values[-128:]
        return
    if fmt == "Q8_ROW":
        for row in (data[:260], data[-260:]):
            yield (
                np.frombuffer(row, "i1", 256).astype("<f4")
                * struct.unpack_from("<f", row, 256)[0]
            )
        return
    width, group, stride, divisor = {
        "W8_G256": (132096, 256, 512, 64),
        "AW4_G256": (135168, 256, 1024, 64),
        "SymW4_B128": (135168, 128, 512, 512),
    }[fmt]
    check(len(data) and len(data) % width == 0, "physical length")
    for last in (False, True):
        block = data[-width:] if last else data[:width]
        n = 255 if last else 0
        count = group if fmt == "W8_G256" else group // 2
        offset = 131072 - count * 256 if last else 0
        values = (
            np.frombuffer(block, "u1", 131072)[offset : offset + count * 256]
            .reshape(-1, 256, 32)[:, n]
            .flatten()
        )
        if fmt != "W8_G256":
            values = np.column_stack((values & 15, values >> 4)).flatten()
            values[values >= 8] -= 16
        s = (width - stride if last else 131072) + 2 * n
        scale = struct.unpack_from("<e", block, s)[0] / divisor
        bias = struct.unpack_from("<e", block, s + 512)[0] if fmt == "AW4_G256" else 0.0
        yield values.view("i1").astype("<f4") * scale + bias


def probes(data, fmt):
    first, last = samples(data, fmt)
    check(np.isfinite(first).all() and np.isfinite(last).all(), "nonfinite sample")
    return sha(first), sha(last)


def repack(data, fmt):
    """Invert physical tiles, reconstruct all quantized lanes and metadata.

    This path reads the delivered bytes, not the BF16 replay or manifest.
    The separate source replay below checks quantization, including rounding.
    """
    if fmt == "FP32":
        values = np.frombuffer(data, "<f4")
        check(np.isfinite(values).all(), "aux values")
        return sha(values.astype("<f4"))
    if fmt == "Q8_ROW":
        rows = np.frombuffer(data, dtype=[("q", "i1", 256), ("scale", "<f4")])
        check(
            np.isfinite(rows["scale"]).all() and (rows["scale"] > 0).all(),
            "selector scales",
        )
        return sha(rows.copy())
    width = 132096 if fmt == "W8_G256" else 135168
    chunks = np.frombuffer(data, "u1").reshape(-1, width)
    result = hashlib.sha256()
    for i in range(0, len(chunks), 8):
        part = chunks[i : i + 8]
        row = part[:, :131072].reshape(-1, 16, 256, 32).transpose(0, 2, 1, 3).copy()
        if fmt != "W8_G256":
            lo = (row << 4).view("i1") >> 4
            hi = row.view("i1") >> 4
            row = ((lo & 15) | (hi << 4)).view("u1")
        else:
            check(not (row == 128).any(), "invalid W8 lane")
        meta = part[:, 131072:].copy().view("<f2")
        check(np.isfinite(meta).all(), "nonfinite scale/bias")
        restored = row.transpose(0, 2, 1, 3).reshape(len(part), -1)
        result.update(np.column_stack((restored, meta.view("u1"))))
    return result.hexdigest()


def draft(draft_dir, ar, source):
    check(sha(CHECKER.read_bytes()) == REVISION, "unapproved reference quantizer")
    spec = importlib.util.spec_from_file_location("hybrid_reference", CHECKER)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    target.pinned(draft_dir, {"bf16_official/model.safetensors": CHECKPOINT})
    target.pinned(source, target.SOURCE)
    bf = draft_dir / "bf16_official/model.safetensors"
    lm = (
        source
        / json.loads((source / "model.safetensors.index.json").read_bytes())[
            "weight_map"
        ]["lm_head.weight"]
    )
    fields = ref.replay(draft_dir, ar, source)
    check(len(fields) == 82 and fields[-1]["packed"] == target.LM, "shared LM")
    for field in fields:
        path = lm if field["file"] == "lm" else bf
        key, fmt = field["key"], field["format"]
        x = ref.source(path, key)

        # Generate expected probes from independently re-quantized BF16 tiles,
        # not from the submitted file. Both selector tables are bound.
        def tile(block):
            return ref.pack((block.astype("<u4") << 16).view("<f4"), fmt)

        first = probes(tile(x[:256]), fmt)[0]
        last = probes(tile(x[-256:]), fmt)[1]
        field.update(
            shape=list(x.shape),
            first=first,
            last=last,
            sourceBits=16,
            minimumAncestorBits=16,
            sourceOffset=x.offset,
            sourceBytes=x.nbytes,
        )
    return dict(
        schema=1,
        layoutVersion=2,
        package="HybridV2",
        checkpoint=CHECKPOINT,
        lmSource=target.SOURCE["model.safetensors.index.json"],
        calibration="BF16 deterministic PTQ; no QAT",
        revision=REVISION,
        command="check_hybrid.py DRAFT AR AUTOROUND",
        files=FILES,
        fields=fields,
        sourceGroup=0,
        padding=0,
        scale={
            "W8_G256": 64,
            "AW4_G256": "64, unscaled F16 intercept",
            "FP32": 1,
            "Q8_ROW": "F32 per row",
            "SymW4_B128": 512,
        },
        lmOffsets={"W32": 0, "W24": 16777216},
    )


def digest_bytes(*values):
    return b"".join(bytes.fromhex(v) for v in values)


def manifest(contract, board):
    """Encode exactly pd70::DraftManifest. No native paths, pointers or ABI padding."""
    check(
        contract["package"] == "HybridV2"
        and contract["sourceGroup"] == contract["padding"] == 0
        and contract["files"] == FILES
        and contract["checkpoint"] == CHECKPOINT,
        "wrong draft identity",
    )
    head = struct.pack("<4I", contract["schema"], contract["layoutVersion"], 0, 0)
    wire = bytearray(
        head
        + digest_bytes(
            contract["checkpoint"],
            sha(contract["calibration"].encode()),
            contract["revision"],
            sha(contract["command"].encode()),
            *(contract["files"][k] for k in FILES),
        )
    )
    rows = contract["fields"]
    check(
        len(rows) == 82
        and all(r["sourceBits"] == r["minimumAncestorBits"] == 16 for r in rows),
        "draft widths",
    )
    for row in rows[:79]:
        dtype, factor = FORMATS[row["format"]]
        wire += struct.pack(
            "<8I", row["offset"], row["length"], dtype, 16, 16, 0, factor, 0
        )
        wire += digest_bytes(
            sha(target.canonical(row)), row["packed"], row["first"], row["last"]
        )
    for name, subset in [("selector", rows[79:81]), ("lm", rows[81:])]:
        off, n = EXTERNAL[name]
        if name == "lm":
            off = contract["lmOffsets"][board]
        bind = lambda key: (  # noqa: E731
            sha(digest_bytes(*(r[key] for r in subset)))
            if len(subset) > 1
            else subset[0][key]
        )
        wire += digest_bytes(
            sha(target.canonical(subset)), bind("packed"), bind("first"), bind("last")
        )
        wire += struct.pack("<4I2Q", 16, 16, 0, 1, off, n)
    check(len(wire) == 13232, "draft ABI")
    return bytes(wire)


def evidence(draft_dir, ar, release, board):
    """Build pd70::DraftEvidence using only delivered bytes and fixed geometry."""
    paths = [
        draft_dir / "df2_v64_bf16_hyb_bank.bin",
        draft_dir / "df2_bf16_fp32_aux.bin",
        ar / "df2_selector_codebooks_q8.bin",
        (release if board == "W24" else ar / "w8_g256") / "ar_bank_40.bin",
    ]
    sizes = [p.stat().st_size for p in paths]
    check(
        sizes
        == [177106944, 431104, 129126464, 279007232 if board == "W24" else 266485760],
        "draft size",
    )
    buffers = []
    for p, capacity in zip(paths[:2], [180224000, 524288]):
        buf = bytearray(capacity)
        with p.open("rb") as f:
            check(f.readinto(buf) == p.stat().st_size, "short draft")
        check(not any(memoryview(buf)[p.stat().st_size :]), "nonzero tail")
        buffers.append(memoryview(buf)[: p.stat().st_size])
    selector = memoryview(paths[2].read_bytes())
    check(
        selector[:64]
        == struct.pack(
            "<8s6I4Q",
            b"DF2SCQ8\0",
            1,
            248320,
            256,
            260,
            16,
            0,
            64,
            64563264,
            129126464,
            0,
        ),
        "selector header",
    )
    off = 16777216 if board == "W24" else 0
    with paths[3].open("rb") as f:
        f.seek(off)
        lm = memoryview(f.read(262225920))
    bank, aux = buffers
    result = bytearray(
        struct.pack(
            "<6Q",
            len(bank),
            180224000,
            len(aux),
            524288,
            180224000 - len(bank),
            524288 - len(aux),
        )
    )
    result += digest_bytes(*(sha(data) for data in (bank, aux, selector, lm)))

    def observe(data, fmt):
        return digest_bytes(repack(data, fmt), *probes(data, fmt))

    cursor = 0
    for i, spans in enumerate([160, 4] + [8, 32, 4, 4, 32, 8, 96, 96, 96] * 5):
        affine = i >= 11 and (i - 2) % 9 not in (0, 5)
        length = spans * (67584 if affine else 132096)
        result += observe(
            bank[cursor : cursor + length], "AW4_G256" if affine else "W8_G256"
        )
        cursor += length
    check(cursor == len(bank), "field boundaries")
    cursor = 0
    for words in [2048, 2048] + [2048, 128, 128, 8192, 2048, 8192] * 5:
        result += observe(aux[cursor : cursor + words * 4], "FP32")
        cursor += words * 4
    check(cursor == len(aux), "aux boundaries")
    a, b = (
        observe(data, "Q8_ROW") for data in (selector[64:64563264], selector[64563264:])
    )
    for i in range(0, 96, 32):
        result += hashlib.sha256(a[i : i + 32] + b[i : i + 32]).digest()
    result += observe(lm, "SymW4_B128")
    result += struct.pack("<2Q", *sizes[2:])
    return bytes(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["draft", "target"])
    for arg in ("source", "ar", "release", "draft-dir", "ledger", "wire"):
        parser.add_argument(
            "--" + arg, type=Path, required=arg in ("source", "ar", "release")
        )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--candidate", type=Path)
    mode.add_argument("--verify", type=Path)
    parser.add_argument("--trusted-sha256")
    args = parser.parse_args()
    if args.verify:
        trusted = args.verify.read_bytes()
        check(
            sha(trusted) == args.trusted_sha256,
            "missing or mismatched independent contract digest",
        )
    if args.kind == "draft":
        check(
            args.draft_dir and not args.ledger,
            "need --draft-dir; --ledger is target only",
        )
        result = draft(args.draft_dir, args.ar, args.source)
        result["wireSha256"] = {b: sha(manifest(result, b)) for b in ("W24", "W32")}
    else:
        check(not args.wire, "--wire is draft only")
        if args.ledger:
            with args.ledger.open("xb") as f:
                result = target.replay(args.source, args.ar, args.release, f)
        else:
            result = target.replay(args.source, args.ar, args.release)
    encoded = (
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    if args.verify:
        check(encoded == trusted, "source replay disagrees with approved contract")
    if args.kind == "draft":
        for board in ("W24", "W32"):
            actual = evidence(args.draft_dir, args.ar, args.release, board)
            wire = manifest(result, board)
            expected = wire[144:272] + b"".join(
                wire[i + 64 : i + 160] for i in range(272, 12912, 160)
            )
            expected += wire[12944:13040] + wire[13104:13200]
            check(actual[48:-16] == expected, "actual-file probes disagree: " + board)
            if args.wire:
                check(args.verify, "wire output needs an authorized contract")
                # Keep the freshly replayed descriptor and independently
                # pinned release input distinct all the way to validDraft().
                with (args.wire / (board + ".manifest")).open("xb") as f:
                    f.write(wire)
                with (args.wire / (board + ".allowlisted")).open("xb") as f:
                    f.write(manifest(json.loads(trusted), board))
                with (args.wire / (board + ".evidence")).open("xb") as f:
                    f.write(actual)
    if args.candidate:
        with args.candidate.open("xb") as f:
            f.write(encoded)
    print("verified" if args.verify else "candidate only", args.kind, sha(encoded))


if __name__ == "__main__":
    main()
