"""Offline TOC-v4 source replay. No conversion output is written to the model tree.

The compact contract commits to the canonical per-tensor JSONL transcript. The
validator must regenerate it, not trust a previously supplied transcript.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

try:
    import numpy as np
except ImportError:
    np = None

if __package__:
    from . import split_kidlv_toc_v4 as split
else:
    import split_kidlv_toc_v4 as split


# Audited source/export inputs, not harvested from the candidate banks.
SOURCE = {
    "model.safetensors.index.json": "68b4d45a61075b1211e207b9710f36f2225f886e2bcb248885b69b66feefb57c",
    "config.json": "329804469bdd16148955f2173dd7e81ea050cd86722fc1c7200335f08a522cdf",
    "quantization_config.json": "2e0fa89d42607dab13e3b7634a021c30f061875a45259e699c54654da216f523",
    "README.md": "b382d30cbed38ce0979ffba1e8111e056588377e8c80b8aaa4b763fe65566947",
    "scripts/quantize_qwen4.py": "b2a7d08ad0905e97e7e824f3d90a624ee360f8602d95256b0f8bc67bf4762f53",
    "scripts/splice.py": "1c8a47f7cdb476d49b6e52a5f985443c22185dd41fab671269e1a6b4f2ad89c8",
}
EXPORT = {
    "pack_autoround_v64.py": "a10696711f3a5d8369a2d52a896e7733566e2817ad770facd6a9e7356352dadc",
    "pack_draft_lm_symw4.py": "34f9f9f342f2566105d7fadae75a9d6e92d6b617a9e609e2589cb9641c44b5af",
    "w8_g256/pack_w8_g256_banks.py": "6a6380b4376dfdc8b0a3423a876bf81a2735ab1c7ac33467ca45bccdfdf69e47",
    "w8_g256/w8_g256_manifest.json": "3a7a4f2491f78b0153b61eee795f85b1f2f28ea9a25693e9200e0c1e1c5d7564",
    "w8_g256/pack_sparse_indexer.py": "b4350addda7b403d983bb5f5cad8416b4591c82a837b2b9bf6b08b31309e9548",
    "w8_g256/ar_sparse_indexer_manifest.json": "538bca00c45c7b281b5ee368217ac14ba06f83f3d35c8842dc3e2208f74db5df",
}
RECONSTRUCTION = "3fd92963873e8902ad318425b907d7c04b1942e4a08515518a96f26ff43811ce"
LM = "2e616ec988f26139548070b3fa804dea1b5cb8760a85fbd4637b127f414b1e80"
QIDX = "d5eaf46ea18a2d9fe2f66b8ce2deb948c6d0c2efeca895dc142e4bee63e3e98b"
PREFIX = "model.language_model."
PLE = PREFIX + "layers.1.ple."
PERM = (
    np.arange(32).reshape(16, 2).T.flatten()
    if np is not None
    else tuple([*range(0, 32, 2), *range(1, 32, 2)])
)
V = (
    np.arange(4096).reshape(32, 128)[PERM].flatten()
    if np is not None
    else tuple(p * 128 + j for p in PERM for j in range(128))
)
DTYPES = {"I64": "<i8", "I32": "<i4", "BF16": "<u2", "F16": "<f2", "F8_E4M3": "u1"}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(row):
    return (
        json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def pinned(root, entries):
    for name, digest in entries.items():
        check(split.hash_file(root / name) == digest, "unapproved input " + name)


def quantization(cfg):
    check(
        cfg["quant_method"] == "compressed-tensors"
        and cfg["quantization_status"] == "compressed"
        and set(cfg["config_groups"]) == {"group_0", "group_1"},
        "unknown source quantizer",
    )
    for name, group in cfg["config_groups"].items():
        w = group["weights"]
        # The unused MTP has G32, never an alternate format for language_model.
        size = 128 if name == "group_0" else 32
        check(
            group["format"] == "pack-quantized"
            and w["type"] == "int"
            and w["num_bits"] == 4
            and w["symmetric"] is True
            and w["strategy"] == "group"
            and w["group_size"] == size
            and w["dynamic"] is False,
            "wrong width, group or symmetry " + name,
        )


class Checkpoint:
    def __init__(self, root):
        self.root = root
        self.index = json.loads((root / "model.safetensors.index.json").read_bytes())[
            "weight_map"
        ]
        self.fields, self.handles, self.pending = {}, [], []
        for name in sorted(set(self.index.values())):
            check(Path(name).name == name, "nonlocal shard")
            f = (root / name).open("rb")
            self.handles.append(f)
            (n,) = struct.unpack("<Q", f.read(8))
            check(0 < n <= 32 << 20, "safetensors header")
            header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            end = 0
            for key, row in sorted(
                header.items(), key=lambda item: item[1]["data_offsets"][0]
            ):
                start, stop = row["data_offsets"]
                shape, dtype = row["shape"], row["dtype"]
                check(
                    key not in self.fields
                    and self.index.get(key) == name
                    and start == end
                    and stop > start
                    and stop - start
                    == math.prod(shape) * np.dtype(DTYPES[dtype]).itemsize,
                    "bad source " + key,
                )
                self.fields[key] = (f, 8 + n + start, stop - start, dtype, shape)
                end = stop
            check(end + 8 + n == os.fstat(f.fileno()).st_size, "shard trailing bytes")
        check(self.index.keys() == self.fields.keys(), "incomplete checkpoint")
        # Audit even packed tensors outside the Decode export (MTP).
        for key, (_, _, _, dtype, shape) in self.fields.items():
            if dtype == "I32":
                base = key.removesuffix(".weight_packed")
                mtp = key.startswith("mtp.")
                scale, sizes = (
                    self.fields[base + ".weight_scale"],
                    self.fields[base + ".weight_shape"],
                )
                check(
                    base != key
                    and (mtp or key.startswith(PREFIX))
                    and sizes[3:] == ("I64", [2])
                    and scale[3:]
                    == (
                        "BF16" if mtp else "F16",
                        [shape[0], shape[1] // (4 if mtp else 16)],
                    )
                    and shape[1] % (4 if mtp else 16) == 0,
                    "mixed packed layout " + key,
                )

    def close(self):
        for f in self.handles:
            f.close()

    def get(self, key, dtype="BF16"):
        f, off, n, kind, shape = self.fields[key]
        check(kind == dtype, "unexpected source dtype " + key)
        data = os.pread(f.fileno(), n, off)
        check(len(data) == n, "short source " + key)
        self.pending.append([key, self.index[key], off, n, kind, shape, sha(data)])
        x = np.frombuffer(data, DTYPES[dtype]).reshape(shape)
        if dtype == "BF16":
            x = (x.astype("<u4") << 16).view("<f4")
            check(np.isfinite(x).all(), "non-finite " + key)
        return x


class Ledger:
    def __init__(self, src, output):
        self.src, self.output = src, output
        self.files, self.counts = {}, {}
        self.entries = hashlib.sha256()

    def row(self, file, off, length, fmt, digest, first, last, padding=0):
        check(self.src.pending, "missing source tensor")
        record = canonical(
            dict(
                sources=self.src.pending,
                file=file,
                offset=off,
                length=length,
                format=fmt,
                paddingRows=padding,
                sha256=digest,
                first=sha(first),
                last=sha(last),
            )
        )
        self.src.pending.clear()
        self.entries.update(record)
        if self.output:
            self.output.write(record)
        self.counts[fmt] = self.counts.get(fmt, 0) + 1

    def start(self, path, offset=0):
        self.name, self.offset = path.name, offset
        self.data = path.read_bytes()
        self.files[path.name] = [len(self.data), sha(self.data)]

    def take(self, n):
        off = self.offset
        self.offset += n
        check(self.offset <= len(self.data), "short " + self.name)
        return memoryview(self.data)[off : self.offset]

    def field(self, expected, fmt, group, pad=0):
        off = self.offset
        got = self.take(len(expected))
        check(
            got == expected,
            f"{self.name}@{off}: {fmt} mismatch {self.src.pending[0][0]}",
        )
        self.row(self.name, off, len(got), fmt, sha(got), group(0), group(-1), pad)

    def end(self):
        check(
            not self.src.pending and self.offset == len(self.data),
            "unaccounted bytes " + self.name,
        )
        del self.data

    def flat(self, x, dtype="<f4"):
        a = x.astype(dtype).flatten()
        check(np.isfinite(a).all(), "bad flat field")
        self.field(
            a.tobytes(),
            "FP16" if dtype == "<f2" else "FP32",
            lambda i: a[-128:] if i else a[:128],
        )

    def w4(self, base, permutation=None):
        p = self.src.get(base + ".weight_packed", "I32").view("u1")
        s = self.src.get(base + ".weight_scale", "F16")
        n, k = len(p), p.shape[1] * 2
        check(
            self.src.get(base + ".weight_shape", "I64").tolist() == [n, k]
            and s.shape == (n, k // 128)
            and np.isfinite(s).all()
            and np.all(s != 0),
            "G128 geometry " + base,
        )
        if permutation == "V":
            rows = np.r_[np.arange(4096), 4096 + V]
            p, s = p[rows], s[rows]
        elif permutation == "Z":
            p, s = p[V], s[V]
        elif permutation == "O":
            p, s = p.reshape(n, 32, 64)[:, PERM].reshape(n, -1), s[:, PERM]
        # Decode physical spans back to compressed-tensors order, including
        # K512 down where the two halves are consecutive N tiles.
        off = self.offset
        got = self.take(n * k // 262144 * 135168)
        chunks = np.frombuffer(got, "u1").reshape(-1, 135168)
        q = (
            chunks[:, :131072]
            .reshape(n // 256, k // 512, 8, 256, 32)
            .transpose(0, 3, 1, 2, 4)
            .reshape(n, -1)
        )
        scale = (
            chunks[:, 131072:]
            .view("<f2")
            .reshape(n // 256, k // 512, 4, 256)
            .transpose(0, 3, 1, 2)
            .reshape(n, -1)
        )
        check(
            np.array_equal(q ^ 0x88, p) and np.array_equal(scale.astype("f4") / 512, s),
            "SymW4 mismatch " + base,
        )

        def sample(i):
            packed = q[i].reshape(-1, 64)[i]
            values = np.column_stack((packed & 15, packed >> 4)).flatten().astype("i1")
            values[values >= 8] -= 16
            return values.astype("<f4") * (float(scale[i, i]) / 512)

        self.row(
            self.name, off, len(got), "SymW4_B128", sha(got), sample(0), sample(-1)
        )

    def w8(self, key, pad=0):
        x = self.src.get(key + ".weight")
        if pad:
            x = np.pad(x, ((0, pad), (0, 0)))
        w = x.reshape(len(x), -1, 256)
        peak = np.abs(w).max(-1)
        scales = np.maximum(peak / 127, 1e-8)
        if pad:
            scales[peak == 0] = 0
        stored = (scales * 512).astype("<f2")
        check(np.isfinite(stored).all(), "W8 scale overflow")
        eff = stored.astype("f4")[:, :, None] / 512
        q = (
            np.rint(np.divide(w, eff, out=np.zeros_like(w), where=eff > 0))
            .clip(-127, 127)
            .astype("i1")
        )
        # Group-major order also covers the two N tiles for K256 HC-up.
        data = (
            q.reshape(-1, 256, w.shape[1], 8, 32)
            .transpose(0, 2, 3, 1, 4)
            .reshape(-1, 131072)
        )
        meta = (
            stored.reshape(-1, 256, w.shape[1])
            .transpose(0, 2, 1)
            .copy()
            .view("u1")
            .reshape(-1, 1024)
        )
        packed = np.column_stack((data.view("u1"), meta)).tobytes()
        self.field(
            packed,
            "W8_G256",
            lambda i: q[i - pad if i else 0, i] * eff[i - pad if i else 0, i],
            pad,
        )

    def hc(self, name, inject=True):
        self.flat(self.src.get(name + ".hc_norm.weight") + 1)
        self.w8(name + ".input_mix_weight_down")
        if inject:
            self.flat(self.src.get(name + ".block_inject_weight.weight"), "<f2")
        self.w8(name + ".input_mix_weight_up")

    def layer(self, layer, row):
        root = PREFIX + f"layers.{layer}."
        gdn = layer % 4 != 3
        attn = root + ("linear_attn." if gdn else "self_attn.")
        get = self.src.get
        for e in range(256):
            for proj in ("gate", "up", "down"):
                self.w4(root + f"mlp.experts.{e}.{proj}_proj")
        check(self.offset == row[1], "expert boundary")
        if gdn:
            self.w4(attn + "in_proj_qkv", "V")
            self.w4(attn + "in_proj_z", "Z")
            self.w4(attn + "out_proj", "O")
        else:
            self.w4(attn + "q_proj")
            self.w4(attn + "o_proj")
        for proj in ("gate", "up", "down"):
            self.w8(root + "mlp.shared_expert." + proj + "_proj")
        for name in ("attn", "mlp"):
            self.hc(root + name + "_hyper_connection")
        self.flat(get(root + "mlp.shared_expert_gate.weight"))
        self.w8(root + "mlp.gate")
        check(self.offset == row[13], "trunk boundary")
        if gdn:
            self.flat(-np.exp(get(attn + "A_log")[PERM].astype("f8")))
            self.flat(get(attn + "dt_bias")[PERM])
            self.flat(
                get(attn + "conv1d.weight")
                .reshape(-1, 4)[np.r_[np.arange(4096), 4096 + V]]
                .T
            )
            self.flat(get(attn + "norm.weight"))
            for name in ("b", "a"):
                self.flat(get(attn + "in_proj_" + name + ".weight")[PERM], "<f2")
        else:
            for name in ("k", "v"):
                self.w4(attn + name + "_proj")
            for name in ("q", "k"):
                self.flat(get(attn + name + "_norm.weight") + 1)
        if layer == 3:
            check(self.offset == split.HEADER[-1], "PLE offset")
            for name in ("key", "value"):
                self.w8(PLE + name + "_proj")
            for name in ("key", "query", "conv"):
                self.flat(get(PLE + "norm_" + name + ".weight") + 1)
            self.flat(get(PLE + "conv1d.weight").reshape(-1, 4).T)
        self.end()

    def sidecars(self, ar):
        get = self.src.get
        self.start(ar / "w8_g256/ar_sparse_indexer.bin", 64)
        check(
            sha(self.data) == QIDX
            and struct.unpack_from("<16I", self.data)
            == (
                0x58444951,
                1,
                10,
                10,
                4,
                1,
                128,
                64,
                4,
                2048,
                640,
                768,
                2048,
                1586176,
                10000000,
                1,
            ),
            "QIDX",
        )
        for i in range(3, 40, 4):
            base = PREFIX + f"layers.{i}.self_attn.indexer."
            self.w8(base + "index_qk_proj", 128)
            for name in ("q", "k"):
                self.flat(get(base + name + "_layernorm.weight") + 1)
        self.end()
        base = PLE + "ple_embedding."
        mult, sizes, offsets = [
            get(base + k, "I64")
            for k in (
                "layer_multipliers",
                "ngram_heads_vocab_sizes",
                "ngram_heads_offsets",
            )
        ]
        scale = float(get(base + "ngram_embedding.weight_scale")[0])
        meta = struct.pack(
            "<IIIIfI3q16q16q",
            0x38505241,
            1,
            248044,
            1250028,
            scale,
            0,
            *mult,
            *sizes,
            *offsets,
        )
        self.start(ar / "ar_ple_meta.bin")
        self.field(meta, "PLE_META", lambda i: meta[-128:] if i else meta[:128])
        self.end()
        idx = json.loads((ar / "ar_ple_fp8_index.json").read_bytes())
        check(
            len(idx["shards"]) == 128
            and idx["weight_scale"] == scale
            and idx["dtype"] == "float8_e4m3fn",
            "PLE index",
        )
        for i, shard in enumerate(idx["shards"]):
            name = base + f"ngram_embedding.shard_{i}.weight"
            f, off, n, _, shape = self.src.fields[name]
            check(
                shard["shard_idx"] == i
                and shard["filename"] == Path(f.name).name
                and shard["byte_offset"] == off
                and shard["byte_size"] == n
                and shape == [1250028, 128],
                "PLE shard geometry",
            )
            data = get(name, "F8_E4M3")
            check(not np.any((data & 127) == 127), "invalid E4M3FN")

            def sample(row):
                exp = (row >> 3) & 15
                value = np.ldexp(
                    (exp != 0) + (row & 7) / 8.0, np.maximum(exp.astype("i4"), 1) - 7
                )
                return (np.where(row >= 128, -value, value) * scale).astype("<f4")

            self.row(
                self.src.index[name],
                off,
                n,
                "FP8_E4M3FN",
                sha(data),
                sample(data[0]),
                sample(data[-1]),
            )
            del data
        for name in sorted(
            {v for v in self.src.index.values() if v.startswith("model-fp8-ple-")}
        ):
            path = self.src.root / name
            self.files[name] = [path.stat().st_size, split.hash_file(path)]

    def embedding(self, path):
        key = PREFIX + "embed_tokens.weight"
        f, off, n, dtype, shape = self.src.fields[key]
        check(
            dtype == "BF16" and shape == [248320, 2048] and path.stat().st_size == n,
            "embedding geometry",
        )
        raw, packed = hashlib.sha256(), hashlib.sha256()
        with path.open("rb") as emb:
            for i in range(0, n, 4 << 20):
                b = os.pread(f.fileno(), min(4 << 20, n - i), off + i)
                x = (
                    (np.frombuffer(b, "<u2").astype("<u4") << 16)
                    .view("<f4")
                    .astype("<f2")
                )
                check(
                    len(b) == min(4 << 20, n - i)
                    and np.isfinite(x).all()
                    and x.tobytes() == emb.read(len(b)),
                    "embedding",
                )
                if not i:
                    first = x[:2048].copy()
                raw.update(b)
                packed.update(x)
        self.src.pending.append(
            [key, self.src.index[key], off, n, dtype, shape, raw.hexdigest()]
        )
        self.files[path.name] = [n, packed.hexdigest()]
        self.row(path.name, 0, n, "FP16", packed.hexdigest(), first, x[-2048:])


def replay(root, ar, release, output=None):
    pinned(root, SOURCE)
    pinned(ar, EXPORT)
    pinned(release, {"sha256.json": RECONSTRUCTION})
    cfg = json.loads((root / "quantization_config.json").read_bytes())
    check(
        cfg == json.loads((root / "config.json").read_bytes())["quantization_config"],
        "quantization override",
    )
    quantization(cfg)
    ref = json.loads((release / "sha256.json").read_bytes())
    banks = ar / "w8_g256"
    toc = (banks / "ar_toc.bin").read_bytes()
    rows = split.parse_toc(toc)
    src = Checkpoint(root)
    try:
        log = Ledger(src, output)
        log.files["ar_toc.bin"] = [len(toc), sha(toc)]
        for i, row in enumerate(rows):
            log.start(banks / f"ar_bank_{i:02d}.bin")
            check(
                log.files[log.name] == [row[-1], ref["source"][log.name]],
                "wrong bank " + log.name,
            )
            log.layer(i, row)
            print("verified layer", i, file=sys.stderr, flush=True)
        log.start(banks / "ar_bank_40.bin")
        lm = log.take(split.OUT[0])
        check(sha(lm) == LM, "LM mismatch")
        # The shared LM is regenerated from the official BF16 source by the
        # draft replay. Cross-bind the identical tensor in AutoRound too.
        key = "lm_head.weight"
        f, off, n, dtype, shape = src.fields[key]
        digest = sha(os.pread(f.fileno(), n, off))
        check(
            dtype == "BF16"
            and shape == [248320, 2048]
            and digest
            == "a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3",
            "shared LM source",
        )
        src.pending.append([key, src.index[key], off, n, dtype, shape, digest])
        log.row(log.name, 0, len(lm), "SymW4_B128", LM, lm[:135168], lm[-135168:])
        del lm
        log.hc(PREFIX + "hyper_connection_mixer", False)
        log.end()
        check(
            {k: v[1] for k, v in log.files.items()}
            == ref["source"]
            == ref["reconstructed"],
            "TOC-v4 identity",
        )
        log.embedding(ar / "ar_embed_f16.bin")
        log.sidecars(ar)
        print("verified embedding, QIDX and PLE", file=sys.stderr, flush=True)
        slab = ar / "kidlv_slab/ar_experts_symw4_slab.bin"
        split.verify_reconstruct(release, slab, ref["source"])
        pinned(release, {k: v[1] for k, v in ref["outputs"].items()})
        pinned(slab.parent, {slab.name: ref["experts_sha256"]})
        return dict(
            schema=1,
            layout="AR-v4/KDLV-v1",
            calibration="AutoRound 200 iterations, 128 x 2048",
            source=SOURCE,
            export=EXPORT,
            reconstruction=RECONSTRUCTION,
            files=log.files,
            w24={
                **ref["outputs"],
                slab.name: [slab.stat().st_size, ref["experts_sha256"]],
            },
            conversion=[
                "pack_autoround_v64.py --hc-q8",
                "pack_draft_lm_symw4.py",
                "pack_w8_g256_banks.py --mode autoround",
                "pack_sparse_indexer.py",
                "split_kidlv_toc_v4.py --verify-reconstruct",
            ],
            conventions={
                "SymW4_B128": "signed G128 F16 scale*512",
                "W8_G256": "signed G256 F16 scale*512",
                "FP8_E4M3FN": "shared FP32 scale in PLE_META",
                "padding": "QIDX 128 zero rows only",
            },
            ledgerSha256=log.entries.hexdigest(),
            counts=log.counts,
            minimumAncestorBits=4,
        )
    finally:
        src.close()
