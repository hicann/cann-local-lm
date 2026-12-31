#!/usr/bin/env python3
"""Split canonical AR-v4 banks without conversion. Use a fresh output directory.

The KDLV v1 envelope contains the *original* v4 TOC (C is not fixed here), then
40 little-endian (file offset, raw bytes) pairs. Trunks start on 4 KiB boundaries.
Bank 40 is ready for a single W24 import, including the zero end guard. With
--reuse-experts no slab is written: the supplied file must reconstruct every bank.
"""

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import struct
import tempfile

if __package__:
    from .pack_w8_g256_banks import compute_layer_toc_w8g256, SYMW4_CH
else:
    from pack_w8_g256_banks import compute_layer_toc_w8g256, SYMW4_CH

STRIDE = 1622016
SLAB = 256 * STRIDE
HEADER = (0x34365241, 4, 40, STRIDE, 540672, 1081344, 3, 441653248)
OUT = (262225920, 262258688, 264372224, 266485760)
LM_OFFSET = 16777216
ENVELOPE = struct.pack("<4I", 0x564C444B, 1, 40, STRIDE)
TOC = "kidlv_toc_v4.bin"
TRUNKS = "kidlv_trunks_v4.bin"
EXPERTS = "kidlv_experts.bin"
BANK40 = "ar_bank_40.bin"


def align(n):
    return (n + 4095) & ~4095


def parse_toc(data):
    if len(data) != 6144 or struct.unpack_from("<8I", data) != HEADER:
        raise ValueError("invalid AR-v4 header/length")
    rows = []
    for layer in range(40):
        row = struct.unpack_from("<19Q", data, 32 + 152 * layer)
        expected, ple, end = compute_layer_toc_w8g256(
            layer, layer % 4 != 3, STRIDE, SYMW4_CH
        )
        if (
            row != expected
            or row[1] != SLAB
            or row[-1] != end
            or any(x % 64 for x in row[1:])
            or ple != (HEADER[-1] if layer == 3 else 0)
        ):
            raise ValueError(f"noncanonical layer {layer}")
        rows.append(row)
    if struct.unpack_from("<4Q", data, 6112) != OUT:
        raise ValueError("noncanonical OutHC")
    return rows


def layout(rows):
    cursor = 0
    entries = []
    for row in rows:
        start = align(cursor)
        cursor = start + row[-1] - SLAB
        entries.append((start, cursor - start))
    return entries, cursor


def envelope(data, entries):
    return ENVELOPE + data + b"".join(struct.pack("<QQ", *entry) for entry in entries)


def exact_size(path, size):
    if path.stat().st_size != size:
        raise ValueError(f"{path.name}: expected {size} bytes")


def transfer(src, size, dst=None, *digests, zero=False):
    while size:
        block = src.read(min(size, 1 << 20))
        if not block:
            raise EOFError(f"short read: {size} bytes missing")
        if zero and block.strip(b"\0"):
            raise ValueError("nonzero relocation padding")
        if dst is not None and dst.write(block) != len(block):
            raise OSError("short write")
        for digest in digests:
            digest.update(block)
        size -= len(block)


def relocate40(src, dst, lm, total, offset):
    src.seek(lm)
    transfer(src, total - lm, dst)
    dst.seek(offset)
    src.seek(0)
    transfer(src, lm, dst)
    dst.truncate(align(offset + lm + 4096))


def reconstruct40(src, lm, total, offset):
    sha = hashlib.sha256()
    src.seek(offset)
    transfer(src, lm, None, sha)
    transfer(src, align(offset + lm + 4096) - offset - lm, zero=True)
    src.seek(0)
    transfer(src, total - lm, None, sha)
    transfer(src, offset - (total - lm), zero=True)
    return sha.hexdigest()


def hash_file(path):
    sha = hashlib.sha256()
    with path.open("rb") as src:
        transfer(src, path.stat().st_size, None, sha)
    return sha.hexdigest()


def verify_reconstruct(root, experts, originals):
    """Reopen all output files. Never use the copy loop's buffers as reconstruction."""
    exact_size(root / TOC, 16 + 6144 + 640)
    image = (root / TOC).read_bytes()
    data = image[16:6160]
    entries, end = layout(parse_toc(data))
    if image != envelope(data, entries):
        raise ValueError("invalid KDLV envelope or trunk directory")
    exact_size(root / TRUNKS, end)
    exact_size(experts, 40 * SLAB)
    exact_size(root / BANK40, align(LM_OFFSET + OUT[0] + 4096))
    actual = {"ar_toc.bin": hashlib.sha256(data).hexdigest()}
    with experts.open("rb") as slab, (root / TRUNKS).open("rb") as trunks:
        for layer, (start, length) in enumerate(entries):
            sha = hashlib.sha256()
            transfer(slab, SLAB, None, sha)
            transfer(trunks, start - trunks.tell(), zero=True)
            transfer(trunks, length, None, sha)
            actual[f"ar_bank_{layer:02d}.bin"] = sha.hexdigest()
    with (root / BANK40).open("rb") as src:
        actual[BANK40] = reconstruct40(src, OUT[0], OUT[-1], LM_OFFSET)
    if actual != originals:
        bad = sorted(
            k
            for k in actual.keys() | originals.keys()
            if actual.get(k) != originals.get(k)
        )
        raise ValueError(f"SHA-256 reconstruction mismatch: {bad}")
    return actual


def split(src, root, reuse=None, verify=False):
    ar = src / "ar_toc.bin"
    exact_size(ar, 6144)
    data = ar.read_bytes()
    rows = parse_toc(data)
    entries, _ = layout(rows)
    paths = [src / f"ar_bank_{i:02d}.bin" for i in range(41)]
    for path, row in zip(paths, rows + [OUT]):
        exact_size(path, row[-1])
    if reuse is not None:
        exact_size(reuse, 40 * SLAB)
    experts = reuse if reuse is not None else root / EXPERTS
    originals = {ar.name: hashlib.sha256(data).hexdigest()}
    slab_sha = hashlib.sha256()
    expert_hashes = []
    slab_output = nullcontext() if reuse is not None else (root / EXPERTS).open("xb")
    with (root / TRUNKS).open("xb") as trunks, slab_output as out:
        for layer, (start, length) in enumerate(entries):
            sha = hashlib.sha256()
            with paths[layer].open("rb") as bank:
                for _ in range(256):
                    expert = hashlib.sha256()
                    transfer(bank, STRIDE, out, sha, slab_sha, expert)
                    expert_hashes.append(expert.digest())
                trunks.seek(start)
                transfer(bank, length, trunks, sha)
            originals[paths[layer].name] = sha.hexdigest()
            print(f"layer {layer:02d} {sha.hexdigest()}", flush=True)
    (root / "expert_sha256.bin").write_bytes(b"".join(expert_hashes))
    (root / TOC).write_bytes(envelope(data, entries))
    originals[BANK40] = hash_file(src / BANK40)
    with (src / BANK40).open("rb") as bank, (root / BANK40).open("xb") as out:
        relocate40(bank, out, OUT[0], OUT[-1], LM_OFFSET)
    report = {
        "source": originals,
        "experts_sha256": slab_sha.hexdigest(),
        "reused": reuse is not None,
    }
    if verify or reuse is not None:
        report["reconstructed"] = verify_reconstruct(root, experts, originals)
        if hash_file(experts) != slab_sha.hexdigest():
            raise ValueError("expert slab SHA-256 mismatch")
    report["outputs"] = {
        p.name: [p.stat().st_size, hash_file(p)] for p in root.iterdir() if p != experts
    }
    (root / "sha256.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="new directory, not the source"
    )
    parser.add_argument(
        "--reuse-experts", type=Path, help="read-only slab, forces verification"
    )
    parser.add_argument("--verify-reconstruct", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must not exist")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        staging = Path(tmp) / "split"
        staging.mkdir()
        report = split(args.src, staging, args.reuse_experts, args.verify_reconstruct)
        staging.rename(args.out)
    print(
        "verified banks + TOC:",
        len(report.get("reconstructed", {})),
        "slab:",
        report["experts_sha256"],
    )


if __name__ == "__main__":
    main()
