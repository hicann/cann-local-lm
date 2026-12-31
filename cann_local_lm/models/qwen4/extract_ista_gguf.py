# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Extract routed MoE and non-MoE raw tensors + manifests from an ISTA-DASLab Qwen4 Q3_K GGUF file."""

import argparse
import json
import struct
from pathlib import Path

GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    30: ("BF16", 1, 2),
    42: ("Q2_0", 64, 18),
}


def _skip_val(buf: bytes, pos: int, vtype: int) -> int:
    if vtype in (0, 1, 7):
        return pos + 1
    if vtype in (2, 3):
        return pos + 2
    if vtype in (4, 5, 6):
        return pos + 4
    if vtype in (10, 11, 12):
        return pos + 8
    if vtype == 8:
        length = struct.unpack_from("<Q", buf, pos)[0]
        return pos + 8 + length
    if vtype == 9:
        elem_type, count = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        for _ in range(count):
            pos = _skip_val(buf, pos, elem_type)
        return pos
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def parse_gguf_header(
    gguf_path: Path, header_bytes: int = 16 * 1024 * 1024
) -> tuple[int, list[dict]]:
    with gguf_path.open("rb") as fh:
        buf = fh.read(header_bytes)
    if buf[:4] != b"GGUF":
        raise ValueError(f"Invalid GGUF magic in {gguf_path}: {buf[:4]!r}")
    _ver, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    pos = 24
    align = 32
    for _ in range(n_kv):
        kl = struct.unpack_from("<Q", buf, pos)[0]
        pos += 8
        key = buf[pos : pos + kl].decode("utf-8")
        pos += kl
        vt = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        if key == "general.alignment" and vt == 4:
            align = struct.unpack_from("<I", buf, pos)[0]
        pos = _skip_val(buf, pos, vt)
    tensors = []
    for _ in range(n_tensors):
        nl = struct.unpack_from("<Q", buf, pos)[0]
        pos += 8
        name = buf[pos : pos + nl].decode("utf-8")
        pos += nl
        nd = struct.unpack_from("<I", buf, pos)[0]
        pos += 4
        dims = list(struct.unpack_from(f"<{nd}Q", buf, pos))
        pos += 8 * nd
        gtype, rel_off = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        tname, blk_elems, blk_bytes = GGML_TYPES.get(gtype, (f"TYPE_{gtype}", 1, 1))
        nelems = 1
        for d in dims:
            nelems *= d
        nbytes = (nelems // blk_elems) * blk_bytes
        tensors.append(
            {
                "name": name,
                "dims": dims,
                "ggml_type": gtype,
                "type_name": tname,
                "rel_offset": rel_off,
                "nbytes": nbytes,
            }
        )
    data_start = ((pos + align - 1) // align) * align
    for t in tensors:
        t["abs_offset"] = data_start + t["rel_offset"]
    return data_start, tensors


def extract_gguf(gguf_path: Path, out_dir: Path) -> None:
    data_start, tensors = parse_gguf_header(gguf_path)
    moe_dir = out_dir / "q3k_moe"
    non_moe_dir = out_dir / "q3k_non_moe"
    moe_dir.mkdir(parents=True, exist_ok=True)
    non_moe_dir.mkdir(parents=True, exist_ok=True)

    moe_list: list[dict] = []
    non_moe_list: list[dict] = []
    chunk = 16 * 1024 * 1024
    with gguf_path.open("rb") as src:
        for t in tensors:
            is_moe = "_exps.weight" in t["name"]
            dst_root = moe_dir if is_moe else non_moe_dir
            (moe_list if is_moe else non_moe_list).append(t)
            dst = dst_root / f"{t['name']}.bin"
            if dst.is_file() and dst.stat().st_size == t["nbytes"]:
                continue
            src.seek(t["abs_offset"])
            rem = t["nbytes"]
            with dst.open("wb") as out:
                while rem > 0:
                    buf = src.read(min(chunk, rem))
                    if not buf:
                        raise EOFError(
                            f"Unexpected EOF reading {t['name']} from {gguf_path}"
                        )
                    out.write(buf)
                    rem -= len(buf)

    (moe_dir / "manifest.json").write_text(
        json.dumps({"data_start": data_start, "tensors": moe_list}, indent=2),
        encoding="utf-8",
    )
    (non_moe_dir / "manifest.json").write_text(
        json.dumps({"data_start": data_start, "tensors": non_moe_list}, indent=2),
        encoding="utf-8",
    )
    print(
        f"Extracted {len(moe_list)} MoE -> {moe_dir}, {len(non_moe_list)} non-MoE -> {non_moe_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gguf", type=Path, required=True, help="Input ISTA-DASLab Q3_K GGUF path"
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for q3k_moe and q3k_non_moe",
    )
    args = parser.parse_args()
    extract_gguf(args.gguf, args.out_dir)


if __name__ == "__main__":
    main()
