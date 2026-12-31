# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the Qwen4 package wrapper without invoking the compiler or loading weights."""

import os
from pathlib import Path
import subprocess

import numpy as np
import pytest


@pytest.mark.parametrize("draft_rows", ["", "2048"])
def test_draft_prefill_rows_are_independent_of_target_gears(
    tmp_path: Path, draft_rows: str
) -> None:
    model = Path(__file__).resolve().parents[3] / "cann_local_lm" / "models" / "qwen4"
    providers = tmp_path / "providers"
    providers.mkdir()
    (providers / "providers.json").write_text("[]")
    package = tmp_path / "package"
    recorder = tmp_path / "record"
    recorder.write_text(
        '#!/bin/sh\nmkdir -p "$OUT_PKG/weight"\nprintf "%s\\n" "$@" > "$WORK/arguments"\n'
    )
    recorder.chmod(0o700)
    env = {
        "PATH": os.environ["PATH"],
        "WORK": str(tmp_path),
        "OUT_PKG": str(package),
        "PROVIDERS_SRC": str(providers),
        "PROVIDERS_OUT": str(providers),
        "COMPILER": str(tmp_path / "compiler"),
        "PYTHON_BIN": str(recorder),
        "CANN_ENV": str(tmp_path / "set_env.sh"),
        "ASCEND_OPP_PATH": str(providers),
        "AIR": "1",
        "PREFILL_ROWS": "2048",
        "EXTRA_PREFILL_ROWS": "8192,128",
        "DRAFT_PREFILL_ROWS": draft_rows,
    }
    subprocess.run(
        ["bash", str(model / "build_qwen4_single_omc.sh")], env=env, check=True
    )
    args = (tmp_path / "arguments").read_text().splitlines()
    assert args[args.index("--prefill-rows") + 1] == "2048"
    assert args[args.index("--extra-prefill-rows") + 1] == "8192,128"
    if draft_rows:
        assert args[args.index("--draft-prefill-rows") + 1] == draft_rows
    else:
        assert "--draft-prefill-rows" not in args


class _MockRotaryGraph:
    def __init__(self, scope: str = "model") -> None:
        self.scope = scope
        self.consts: dict[str, "np.ndarray"] = {}
        self.ops: list[
            tuple[str, str, dict[str, str], dict[str, tuple[str, tuple[int, ...]]]]
        ] = []

    def input(self, name: str, shape: tuple[int, ...], data: bytes, dtype: str) -> None:
        import numpy as np

        np_dtype = {"DT_INT32": "<i4", "DT_INT64": "<i8", "DT_FLOAT16": "<f2"}[dtype]
        arr = np.frombuffer(data, dtype=np_dtype)
        self.consts[name] = arr.reshape(shape) if shape else arr.reshape(())

    def add_typed(
        self, role: str, op_type: str, inputs: dict[str, str], outputs: dict, attrs=None
    ):
        out_name = f"{self.scope}_{role}"
        self.ops.append((out_name, op_type, dict(inputs), dict(outputs)))
        return (out_name,)


@pytest.mark.parametrize("rows", [4, 128, 256, 1024, 2048, 8192])
def test_wide_and_narrow_group_rotary_align_to_compress_multiple(rows: int) -> None:
    """KRN-01 regression: group_rotary must floor positions to multiples of COMPRESS=4."""
    import importlib.util
    import numpy as np

    script = (
        Path(__file__).resolve().parents[3]
        / "cann_local_lm"
        / "models"
        / "qwen4"
        / "build_qwen4_single_omc.py"
    )
    spec = importlib.util.spec_from_file_location("build_qwen4_single_omc", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    context = 65536
    compress = 4
    rotary_table = np.arange(context * 128, dtype=np.int64).reshape(context, 128) % 2048
    rotary_table = rotary_table.astype("<f2")

    graph = _MockRotaryGraph("model")
    mod.add_const(graph, "rotary_table", rotary_table, "DT_FLOAT16")
    out_name = mod.add_group_rotary(
        graph, "pos_1d", "start_pos", rows, context, compress
    )

    def _eval(pos_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        env = dict(graph.consts)
        env["pos_1d"] = pos_1d.astype("<i4")
        env["start_pos"] = pos_1d[:1].astype("<i4")
        for name, op_type, inputs, outputs in graph.ops:
            assert op_type == "GatherV2"
            axis = int(env[inputs["axis"]])
            res = np.take(env[inputs["x"]], env[inputs["indices"]], axis=axis)
            _, expected_shape = outputs["y"]
            assert res.shape == expected_shape
            env[name] = res
        return env["model_gather_gpos"], env[out_name]

    test_past_lens = [0, 1, 2, 3, 149, 565, 2047, 21052, 54044, context - rows]
    for past_len in test_past_lens:
        carry = past_len % compress
        live_candidates = sorted(
            {1, 2, 3, min(4, rows), min(5, rows), min(17, rows), rows}
        )
        for live in live_candidates:
            pos_1d = np.minimum(past_len + np.arange(rows, dtype="<i4"), context - 1)
            group_pos, group_rotary = _eval(pos_1d)
            assert (group_pos % compress == 0).all(), (
                f"unaligned group_pos for rows={rows}, past_len={past_len}"
            )
            emitted_groups = (carry + live) // compress
            base_group = past_len // compress
            for g in range(emitted_groups):
                expected_anchor = (base_group + g) * compress
                assert int(group_pos[g]) == expected_anchor, (
                    f"rows={rows}, past_len={past_len}, live={live}, g={g}: "
                    f"got {int(group_pos[g])}, expected {expected_anchor}"
                )
                assert np.array_equal(group_rotary[g], rotary_table[expected_anchor])


def _load_qwen4_module(name: str, filename: str):
    import importlib.util

    script = (
        Path(__file__).resolve().parents[3]
        / "cann_local_lm"
        / "models"
        / "qwen4"
        / filename
    )
    spec = importlib.util.spec_from_file_location(name, script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("rows,is_verify", [(256, False), (4, True)])
@pytest.mark.parametrize("mrope", [False, True])
def test_build_gear_mrope_and_start_pos_signature(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rows: int,
    is_verify: bool,
    mrope: bool,
) -> None:
    """Verify --mrope graph inputs, absence of rotary_table, and start_pos sourced from new_kv_cache_pos."""
    import json
    from types import SimpleNamespace
    import numpy as np

    qwen4_root = (
        Path(__file__).resolve().parents[3] / "cann_local_lm" / "models" / "qwen4"
    )
    monkeypatch.syspath_prepend(str(qwen4_root / "graph"))
    monkeypatch.syspath_prepend(str(qwen4_root))

    mod = _load_qwen4_module("test_build_qwen4_single_omc", "build_qwen4_single_omc.py")
    from native_graph import epair_metadata, graph_writer
    import packed_qsa_graph
    import qsa_layer_graph
    import routed_moe_graph

    seen_qsa: list[tuple[str, str]] = []

    class _FakeQsa:
        def __init__(self, checkpoint, layer_idx, quantize, pack):
            self.layer_idx = layer_idx

    def _fake_append_qsa(
        graph, qsa, residual, cache, tail, rotary, group_rotary, extent, last_live
    ):
        seen_qsa.append((rotary, group_rotary))
        k_slot, scale_name, v_slot, index_name = cache
        ckpt = graph.scope + "_fake_ckpt"
        graph.input(ckpt, (5, 4, 128), bytes(5 * 4 * 128 * 2), "DT_FLOAT16")
        return residual, (k_slot, scale_name, v_slot, index_name), ckpt

    class _FakeMoe:
        def __init__(self, *args, **kwargs):
            pass

        def append(self, graph, current, last_live, **kwargs):
            return current, None, None

    class _FakeReadout:
        def append(self, head, head_input, tag, greedy_argmax=False):
            out = head.scope + "_fake_logits"
            head.input(out, (head.rows, 64), bytes(head.rows * 64 * 2), "DT_FLOAT16")
            return out, None

    monkeypatch.setattr(qsa_layer_graph, "QsaAttention", _FakeQsa)
    monkeypatch.setattr(packed_qsa_graph, "append_attention", _fake_append_qsa)
    monkeypatch.setattr(routed_moe_graph, "RoutedMoe", _FakeMoe)

    ckpt = SimpleNamespace(
        config={
            "text_config": {
                "layer_types": [
                    "linear_attention",
                    "linear_attention",
                    "linear_attention",
                    "full_attention",
                ],
                "vocab_size": 64,
            }
        }
    )
    context = 2048
    rotary_table = None if mrope else np.zeros((context, 128), dtype="<f2")
    ep_dir = mod.build_gear(
        rows,
        tmp_path / f"gear_{rows}_{mrope}",
        ckpt,
        [3],
        {3: tmp_path},
        context,
        graph_writer(qwen4_root / "fused_ops"),
        epair_metadata(),
        None,
        None,
        _FakeReadout(),
        rotary_table,
        is_verify=is_verify,
        mrope=mrope,
    )

    doc = json.loads(
        (ep_dir / "prefill_ep_json_with_ascend_ir.json").read_text(encoding="utf-8")
    )
    sig = doc["graph_module"]["signature"]["input_specs"]
    user_inputs = [
        s["user_input"]["arg"]["as_tensor"]["name"] for s in sig if "user_input" in s
    ]
    param_inputs = [s["parameter"]["parameter_name"] for s in sig if "parameter" in s]
    tensor_values = doc["graph_module"]["graph"]["tensor_values"]

    ops_by_name = {}
    for node in doc["graph_module"]["graph"]["nodes"]:
        for op in node["ascend_ir"]["ops"]:
            ops_by_name[op["name"]] = op

    # Task 1a: start_pos ALWAYS slices from new_kv_cache_pos (never pos_1d).
    assert "model_start_pos" in ops_by_name
    assert ops_by_name["model_start_pos"]["type"] == "StridedSlice"
    assert ops_by_name["model_start_pos"]["input"][0] == "new_kv_cache_pos:0"

    assert len(seen_qsa) == 1
    group_rows = (rows + 3) // 4
    if mrope:
        assert "rotary_cos_sin" in user_inputs
        assert "group_rotary_cos_sin" in user_inputs
        assert "position_ids" not in user_inputs
        assert "rotary_table" not in param_inputs
        assert "group_pos_table" not in param_inputs
        assert "model_pos_1d" not in ops_by_name
        assert "model_gather_rotary" not in ops_by_name
        assert "model_gather_grot" not in ops_by_name
        assert [d["as_int"] for d in tensor_values["rotary_cos_sin"]["sizes"]] == [
            rows,
            128,
        ]
        assert [
            d["as_int"] for d in tensor_values["group_rotary_cos_sin"]["sizes"]
        ] == [group_rows, 128]
        assert seen_qsa[0] == ("rotary_cos_sin", "group_rotary_cos_sin")
    else:
        assert "position_ids" in user_inputs
        assert "rotary_cos_sin" not in user_inputs
        assert "group_rotary_cos_sin" not in user_inputs
        assert "rotary_table" in param_inputs
        assert "group_pos_table" in param_inputs
        assert seen_qsa[0] == ("model_gather_rotary_y", "model_gather_grot_y")


def test_build_model_meta_mrope_and_vision_config() -> None:
    mod = _load_qwen4_module("test_build_qwen4_meta", "build_qwen4_single_omc.py")
    base_cfg = {
        "text_config": {
            "hidden_size": 2048,
            "vocab_size": 248320,
            "layer_types": ["linear_attention", "full_attention"],
        }
    }
    plain = mod.build_model_meta(
        base_cfg, [0, 1], 2048, 262144, 262144, "embeddings.bin", mrope=False
    )
    assert "mrope_section" not in plain["model_config"]

    mrope_meta = mod.build_model_meta(
        base_cfg, [0, 1], 2048, 262144, 262144, "embeddings.bin", mrope=True
    )
    mc = mrope_meta["model_config"]
    assert mc["mrope_section"] == [11, 11, 10]
    assert mc["mrope_interleaved"] is True
    assert mc["image_token_id"] == 248056
    assert mc["video_token_id"] == 248057
    assert mc["vision_start_token_id"] == 248053
    assert mc["vision_end_token_id"] == 248054
    assert mc["spatial_merge_size"] == 2

    vis_cfg = dict(
        base_cfg,
        image_token_id=248056,
        video_token_id=248057,
        vision_start_token_id=248053,
        vision_end_token_id=248054,
        vision_config={"spatial_merge_size": 2},
    )
    vis_meta = mod.build_model_meta(
        vis_cfg, [0, 1], 2048, 262144, 262144, "embeddings.bin", mrope=False
    )
    assert vis_meta["model_config"]["mrope_section"] == [11, 11, 10]
    assert vis_meta["model_config"]["spatial_merge_size"] == 2


def test_verify_package_skip_draft(tmp_path: Path) -> None:
    import json

    mod = _load_qwen4_module("test_build_qwen4_skip_draft", "build_qwen4_single_omc.py")
    pkg = tmp_path / "pkg_skip_draft"
    wdir = pkg / "weight"
    wdir.mkdir(parents=True)
    (wdir / "weight_0.weight").write_bytes(b"W" * 512)
    for i in range(3):
        (wdir / f"SubGraph_{i}.weight").write_bytes(b"S" * 64)
    for omc in ("prefill.omc", "prefill_s256.omc", "verify_s4.omc"):
        (pkg / omc).write_bytes(b"IMOD" + b"\x00" * 60)
    (pkg / "rotary.bin").write_bytes(b"\x01" * 512)
    (pkg / "tokenizer.json").write_text("{}\n", encoding="utf-8")
    (pkg / "model.json").write_text(
        json.dumps(
            {
                "embedding_config": {
                    "embedding_type": "fp16",
                    "embedding_load_mode": "in_flash",
                },
                "tokenizer_config": {"eos_token_id": 248046},
            }
        ),
        encoding="utf-8",
    )
    (pkg / "testcase.json").write_text(
        json.dumps(
            {
                "model_weight_dir_prefill": "/d/weight",
                "model_weight_dir_decode": "/d/weight",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="mtp_draft.omc"):
        mod.verify_package(pkg, extra_omcs=["prefill_s256.omc"], skip_draft=False)
    mod.verify_package(pkg, extra_omcs=["prefill_s256.omc"], skip_draft=True)


def _write_min_safetensors(
    path: Path, entries: list[tuple[str, str, list[int], bytes]]
) -> None:
    import json
    import struct

    header = {}
    offset = 0
    payload = bytearray()
    for name, dtype_str, shape, raw in entries:
        header[name] = {
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        payload.extend(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload))


def test_zero_g128_hf_checkpoint_and_bf16_converters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HfCheckpoint, open_checkpoint, BF16->FP16 embeddings, BF16->FP8 PLE, and BF16->W4_G32 MTP experts."""
    import hashlib
    import json
    import struct
    import numpy as np
    import torch

    qwen4_root = (
        Path(__file__).resolve().parents[3] / "cann_local_lm" / "models" / "qwen4"
    )
    monkeypatch.syspath_prepend(str(qwen4_root / "graph"))
    monkeypatch.syspath_prepend(str(qwen4_root))

    import generate_weights as gw
    import routed_moe_graph as rmg
    import w4a8_graph as wg

    hf_dir = tmp_path / "bf16_hf"
    hf_dir.mkdir()
    vocab = 64
    hidden = 2048
    rps = 16
    parts_n = 128
    cfg = {
        "text_config": {
            "vocab_size": vocab,
            "hidden_size": hidden,
            "eos_token_id": 248044,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ple_embed_dim": 2048,
            "ple_layer_ids": [2],
            "split_ngram_parts": parts_n,
            "make_ngram_vocab_size_divisible_by": 128,
        }
    }
    (hf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    gen = torch.Generator().manual_seed(1234)
    emb_bf16 = torch.randn((vocab, hidden), generator=gen, dtype=torch.float32).to(
        torch.bfloat16
    )
    gu_bf16 = (torch.randn((2, 128, 64), generator=gen, dtype=torch.float32) * 0.1).to(
        torch.bfloat16
    )
    dn_bf16 = (torch.randn((2, 64, 64), generator=gen, dtype=torch.float32) * 0.1).to(
        torch.bfloat16
    )

    ple_shards = [
        (torch.randn((rps, 128), generator=gen, dtype=torch.float32) * 0.5).to(
            torch.bfloat16
        )
        for _ in range(parts_n)
    ]
    st_entries: list[tuple[str, str, list[int], bytes]] = [
        (
            "model.language_model.embed_tokens.weight",
            "BF16",
            [vocab, hidden],
            bytes(emb_bf16.view(torch.uint16).numpy().tobytes()),
        ),
        (
            "mtp.layers.0.mlp.experts.gate_up_proj",
            "BF16",
            [2, 128, 64],
            bytes(gu_bf16.view(torch.uint16).numpy().tobytes()),
        ),
        (
            "mtp.layers.0.mlp.experts.down_proj",
            "BF16",
            [2, 64, 64],
            bytes(dn_bf16.view(torch.uint16).numpy().tobytes()),
        ),
        (
            gw.PLE_PREFIX + "layer_multipliers",
            "I64",
            [3],
            struct.pack("<3q", 11, 13, 17),
        ),
        (
            gw.PLE_PREFIX + "ngram_heads_offsets",
            "I64",
            [16],
            struct.pack("<16q", *[i * 125 for i in range(16)]),
        ),
        (
            gw.PLE_PREFIX + "ngram_heads_vocab_sizes",
            "I64",
            [16],
            struct.pack("<16q", *([125] * 16)),
        ),
    ]
    for idx, sh in enumerate(ple_shards):
        st_entries.append(
            (
                f"{gw.PLE_TABLE}shard_{idx}.weight",
                "BF16",
                [rps, 128],
                bytes(sh.view(torch.uint16).numpy().tobytes()),
            )
        )
    _write_min_safetensors(hf_dir / "model-00001-of-00001.safetensors", st_entries)
    (hf_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    name: "model-00001-of-00001.safetensors" for name, *_ in st_entries
                }
            }
        ),
        encoding="utf-8",
    )

    ckpt = wg.open_checkpoint(hf_dir)
    assert isinstance(ckpt, wg.HfCheckpoint)
    span = ckpt.tensor("model.language_model.embed_tokens.weight")
    assert (span.dtype, span.shape) == ("BF16", (vocab, hidden))

    out_dir = tmp_path / "weights_out"
    gw.convert_from_bf16(hf_dir, out_dir)

    expected_emb = emb_bf16.half().numpy().astype("<f2").tobytes()
    assert (out_dir / "embeddings.bin").read_bytes() == expected_emb

    all_ple = torch.cat(ple_shards, dim=0)
    expected_scale = torch.tensor(
        float(all_ple.abs().max().item()) / 448.0, dtype=torch.bfloat16
    )
    expected_ple_fp8 = (
        (all_ple / expected_scale)
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .numpy()
        .tobytes()
    )
    assert (out_dir / "ple_fp8.bin").read_bytes() == expected_ple_fp8
    ple_meta = json.loads((out_dir / "ple_meta.json").read_text(encoding="utf-8"))
    assert ple_meta["weight_scale"] == float(expected_scale.item())
    assert ple_meta["sha256"] == hashlib.sha256(expected_ple_fp8).hexdigest()

    bank_meta = json.loads(
        (out_dir / "g128_x90_w4_fz.json").read_text(encoding="utf-8")
    )
    assert len(bank_meta["tensors"]) == 6

    # Also verify Bf16MtpExperts in-memory matches Experts loaded from g128_x90_w4_fz.{json,bin}
    monkeypatch.setattr(rmg, "EXPERTS", 2)
    monkeypatch.setattr(rmg, "EXPERT_WIDTH", 64)
    monkeypatch.setattr(rmg, "HIDDEN", 64)
    rmg._BF16_MTP_CACHE.clear()
    rmg._G128_BANK_CACHE.clear()
    exp_disk = rmg.Experts(out_dir, "mtp.layers.0.")
    exp_direct = rmg.Bf16MtpExperts(ckpt, "mtp.layers.0.")
    for proj in ("gate_up_proj", "down_proj"):
        n1, k1, g1, v1, s1 = exp_disk.spans[proj]
        n2, k2, g2, v2, s2 = exp_direct.spans[proj]
        assert (n1, k1, g1) == (n2, k2, g2)
        assert np.array_equal(v1, v2)
        assert np.array_equal(s1, s2)


def test_tier1_slimming_flags_and_quantizers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify default-OFF --slim-l38-w3g16, --slim-mtp-w4g128, --slim-mtp-qo-w8a8, and --slim-tier1."""
    import json
    import numpy as np
    import torch

    qwen4_root = (
        Path(__file__).resolve().parents[3] / "cann_local_lm" / "models" / "qwen4"
    )
    monkeypatch.syspath_prepend(str(qwen4_root / "graph"))
    monkeypatch.syspath_prepend(str(qwen4_root))

    import generate_weights as gw
    import pack_gsq_rco_q3k as packer
    import qsa_layer_graph as qlg
    import routed_moe_graph as rmg
    import w4a8_graph as wg

    # 1. Verify quantize_f32_to_w3_g16 -> dequant_w3_g16 fidelity & shapes
    gen = torch.Generator().manual_seed(2026)
    w_orig = (torch.randn((4, 64, 256), generator=gen, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    lo2, hi1, sc_s8, sup_d = packer.quantize_f32_to_w3_g16(w_orig)
    assert lo2.shape == (4, 4, 4, 256) and lo2.dtype == np.uint8
    assert hi1.shape == (4, 4, 4, 128) and hi1.dtype == np.uint8
    assert sc_s8.shape == (4, 4, 4, 64) and sc_s8.dtype == np.int8
    assert sup_d.shape == (4, 1, 64) and sup_d.dtype == np.float16
    w_rec = torch.from_numpy(packer.dequant_w3_g16(lo2, hi1, sc_s8, sup_d))
    cos = torch.nn.functional.cosine_similarity(
        w_orig.float().flatten(), w_rec.flatten(), dim=0
    ).item()
    assert cos > 0.98, f"Expected W3_G16 cosine > 0.98, got {cos}"

    # 2. Verify Q3kExperts L38 default (W8_G32 5D) vs slim_l38_w3g16=True (W3_G16 4D)
    monkeypatch.setattr(rmg, "EXPERTS", 2)
    monkeypatch.setattr(rmg, "EXPERT_WIDTH", 256)
    monkeypatch.setattr(rmg, "HIDDEN", 256)
    rmg._Q3K_LAYER_CACHE.clear()

    q3k_dir = tmp_path / "q3k_moe"
    q3k_dir.mkdir()
    # Q5_K: 176 B per 256 elems; gate/up each [E=2, N=256, K=256] -> 512 blocks * 176 B
    # Q2_K: 84 B per 256 elems; down [E=2, N=256, K=256] -> 512 blocks * 84 B
    q5k_bytes = bytes((np.arange(512 * 176, dtype=np.uint8) % 31) + 1)
    q2k_bytes = bytes((np.arange(512 * 84, dtype=np.uint8) % 13) + 1)
    (q3k_dir / "blk.38.ffn_gate_exps.weight.bin").write_bytes(q5k_bytes)
    (q3k_dir / "blk.38.ffn_up_exps.weight.bin").write_bytes(q5k_bytes)
    (q3k_dir / "blk.38.ffn_down_exps.weight.bin").write_bytes(q2k_bytes)
    (q3k_dir / "manifest.json").write_text(
        json.dumps(
            {
                "tensors": [
                    {"name": "blk.38.ffn_gate_exps.weight", "type_name": "Q5_K"},
                    {"name": "blk.38.ffn_up_exps.weight", "type_name": "Q5_K"},
                    {"name": "blk.38.ffn_down_exps.weight", "type_name": "Q2_K"},
                ]
            }
        ),
        encoding="utf-8",
    )

    l38_default = rmg.Q3kExperts(q3k_dir, "model.language_model.layers.38.")
    assert l38_default.tensors["gate"]["w_lo"].ndim == 5  # W8_G32: [2, 8, 32, 16, 32]
    assert l38_default.tensors["gate"]["w_hi"].shape == (64,)

    l38_slim = rmg.Q3kExperts(
        q3k_dir, "model.language_model.layers.38.", slim_l38_w3g16=True
    )
    assert l38_slim.tensors["gate"]["w_lo"].shape == (
        2,
        4,
        32,
        256,
    )  # W3_G16 4D -> kTilingKeyW3W2!
    assert l38_slim.tensors["gate"]["w_hi"].shape == (2, 4, 32, 128)
    assert l38_slim.tensors["down"]["w_hi"].shape == (64,)  # Down stays W2_G16

    # 3. Verify Bf16MtpExperts group=128 (--slim-mtp-w4g128) + fallback from G=32 bank
    hf_dir = tmp_path / "mtp_hf"
    hf_dir.mkdir()
    gu_mtp = (torch.randn((2, 64, 256), generator=gen, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    dn_mtp = (torch.randn((2, 256, 128), generator=gen, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    monkeypatch.setattr(rmg, "EXPERT_WIDTH", 128)
    monkeypatch.setattr(rmg, "HIDDEN", 256)
    rmg._BF16_MTP_CACHE.clear()
    rmg._G128_BANK_CACHE.clear()
    gu_mtp = (torch.randn((2, 256, 256), generator=gen, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )
    dn_mtp = (torch.randn((2, 256, 128), generator=gen, dtype=torch.float32) * 0.05).to(
        torch.bfloat16
    )

    st_entries = [
        (
            "mtp.layers.0.mlp.experts.gate_up_proj",
            "BF16",
            [2, 256, 256],
            bytes(gu_mtp.view(torch.uint16).numpy().tobytes()),
        ),
        (
            "mtp.layers.0.mlp.experts.down_proj",
            "BF16",
            [2, 256, 128],
            bytes(dn_mtp.view(torch.uint16).numpy().tobytes()),
        ),
    ]
    # Add minimal MTP QSA tensors so QsaAttention(draft=True, slim_qo_w8a8=...) can also be verified
    qsa_shapes = {
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight": [1024],
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": [32, 1024],
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": [1024, 32],
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": [4, 1024],
        "mtp.layers.0.self_attn.q_proj.weight": [8192, 256],
        "mtp.layers.0.self_attn.k_proj.weight": [512, 256],
        "mtp.layers.0.self_attn.v_proj.weight": [512, 256],
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": [640, 256],
        "mtp.layers.0.self_attn.o_proj.weight": [256, 4096],
        "mtp.layers.0.self_attn.q_norm.weight": [256],
        "mtp.layers.0.self_attn.k_norm.weight": [256],
        "mtp.layers.0.self_attn.indexer.q_layernorm.weight": [128],
        "mtp.layers.0.self_attn.indexer.k_layernorm.weight": [128],
    }
    for kname, shp in qsa_shapes.items():
        t = (torch.randn(shp, generator=gen, dtype=torch.float32) * 0.02).to(
            torch.bfloat16
        )
        st_entries.append(
            (kname, "BF16", shp, bytes(t.view(torch.uint16).numpy().tobytes()))
        )

    _write_min_safetensors(hf_dir / "model.safetensors", st_entries)
    (hf_dir / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "hidden_size": 256,
                    "hc_count": 4,
                    "hc_lowrank": 32,
                    "rms_norm_eps": 1e-6,
                    "partial_rotary_factor": 0.25,
                    "rope_parameters": {"rope_theta": 10000.0},
                    "mtp_num_hidden_layers": 1,
                    "layer_types": ["full_attention"],
                }
            }
        ),
        encoding="utf-8",
    )
    ckpt = wg.open_checkpoint(hf_dir)
    mtp_g32 = rmg.Bf16MtpExperts(ckpt, "mtp.layers.0.", group=32)
    mtp_g128 = rmg.Bf16MtpExperts(ckpt, "mtp.layers.0.", group=128)
    assert mtp_g32.spans["gate_up_proj"][4].shape == (2, 256 // 32, 256)
    assert mtp_g128.spans["gate_up_proj"][4].shape == (2, 256 // 128, 256)
    assert mtp_g128.spans["down_proj"][4].shape == (2, 128 // 128, 256)

    # Also test G=32 disk bank fallback -> G=128 requant when checkpoint lacks BF16 experts
    g32_bank = tmp_path / "g32_bank"
    g32_bank.mkdir()
    gw.emit_mtp_w4_g32_from_bf16(hf_dir, ckpt.weights, g32_bank, group=32)
    empty_ckpt = type("EmptyCkpt", (), {"weights": {}})()
    mtp_fb_g128 = rmg.Bf16MtpExperts(
        empty_ckpt, "mtp.layers.0.", group=128, fallback_dir=g32_bank
    )
    assert mtp_fb_g128.spans["gate_up_proj"][4].shape == (2, 256 // 128, 256)

    # 4. Verify QsaAttention draft slim_qo_w8a8=False vs True (--slim-mtp-qo-w8a8)
    monkeypatch.setattr(qlg, "HIDDEN", 256)
    qsa_def = qlg.QsaAttention(ckpt, 0, None, None, draft=True, slim_qo_w8a8=False)
    assert all(
        qsa_def.weights[r].is_fp16 for r in ("query", "key", "value", "index", "out")
    )

    qsa_slim = qlg.QsaAttention(ckpt, 0, None, None, draft=True, slim_qo_w8a8=True)
    assert (
        getattr(qsa_slim.weights["query"], "is_w8a8", False)
        and not qsa_slim.weights["query"].is_fp16
    )
    assert (
        getattr(qsa_slim.weights["out"], "is_w8a8", False)
        and not qsa_slim.weights["out"].is_fp16
    )
    assert all(qsa_slim.weights[r].is_fp16 for r in ("key", "value", "index"))


def test_w3w4_g64_routed_moe_graph_wiring_decode_and_prefill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify W3w4G64Experts on-the-fly & disk-cache parity, Decode/Prefill op contracts, and weight dedup."""
    import json
    import numpy as np
    import torch

    qwen4_root = (
        Path(__file__).resolve().parents[3] / "cann_local_lm" / "models" / "qwen4"
    )
    monkeypatch.syspath_prepend(str(qwen4_root / "graph"))
    monkeypatch.syspath_prepend(str(qwen4_root))

    from gated_residual_graph import GatedResidualGraph
    from native_graph import epair_metadata, graph_writer
    import pack_sym_w3_w4 as sym_packer
    import routed_moe_graph as rmg
    import w4a8_graph as wg

    # Use scaled-down expert count (EXPERTS=4) with real Qwen4 hidden=2048, expert_width=512 so HC/Router ops match
    monkeypatch.setattr(rmg, "EXPERTS", 4)
    rmg._W3W4_G64_LAYER_CACHE.clear()

    hf_dir = tmp_path / "w3w4_hf"
    hf_dir.mkdir()
    gen = torch.Generator().manual_seed(303)
    prefix = "model.language_model.layers.0."

    st_entries: list[tuple[str, str, list[int], bytes]] = []
    tensor_specs = {
        prefix + "mlp_hyper_connection.hc_norm.weight": [8192],
        prefix + "mlp_hyper_connection.input_mix_weight_down.weight": [256, 8192],
        prefix + "mlp_hyper_connection.input_mix_weight_up.weight": [8192, 256],
        prefix + "mlp_hyper_connection.block_inject_weight.weight": [4, 8192],
        prefix + "mlp.gate.weight": [4, 2048],
        prefix + "mlp.shared_expert_gate.weight": [1, 2048],
        prefix + "mlp.shared_expert.gate_proj.weight": [512, 2048],
        prefix + "mlp.shared_expert.up_proj.weight": [512, 2048],
        prefix + "mlp.shared_expert.down_proj.weight": [2048, 512],
        prefix + "mlp.experts.gate_up_proj": [4, 1024, 2048],
        prefix + "mlp.experts.down_proj": [4, 2048, 512],
    }
    for kname, shp in tensor_specs.items():
        t = (torch.randn(shp, generator=gen, dtype=torch.float32) * 0.03).to(
            torch.bfloat16
        )
        st_entries.append(
            (kname, "BF16", shp, bytes(t.view(torch.uint16).numpy().tobytes()))
        )

    _write_min_safetensors(hf_dir / "model.safetensors", st_entries)
    (hf_dir / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "num_hidden_layers": 1,
                    "hidden_size": 2048,
                    "hc_count": 4,
                    "hc_lowrank": 256,
                    "rms_norm_eps": 1e-6,
                    "num_experts": 4,
                    "num_experts_per_tok": 8,
                    "moe_intermediate_size": 512,
                    "shared_expert_intermediate_size": 512,
                    "norm_topk_prob": True,
                }
            }
        ),
        encoding="utf-8",
    )

    cache_dir = tmp_path / "w3w4_disk"
    sym_packer.export_w3w4_g64_layers(
        hf_dir, cache_dir, layers="0", compute_metrics=False
    )

    ckpt = wg.open_checkpoint(hf_dir)
    moe_direct = rmg.RoutedMoe(ckpt, None, None, None, prefix=prefix, w3w4_g64=True)
    moe_cached = rmg.RoutedMoe(
        ckpt, None, None, None, prefix=prefix, w3w4_g64_dir=cache_dir
    )
    assert isinstance(moe_direct.experts, rmg.W3w4G64Experts)
    assert isinstance(moe_cached.experts, rmg.W3w4G64Experts)
    for role in ("gate_w_lo", "gate_w_hi", "gate_scales", "down_packed", "down_scales"):
        assert np.array_equal(
            moe_direct.experts.tensors[role], moe_cached.experts.tensors[role]
        )

    writer = graph_writer(qwen4_root / "fused_ops")
    archive = epair_metadata()

    # 1. Narrow Decode (rows=4, default fused combine = 1)
    g_dec = GatedResidualGraph(
        writer(archive),
        4,
        "verify_l0",
        narrow_up_packed=True,
        narrow_down_inject_cube=True,
    )
    g_dec.input("res_in", (4, 8192), dtype="DT_FLOAT16")
    out_dec, _, _ = moe_cached.append(
        g_dec, "res_in", scope="l0_moe", narrow_hc_projections=True
    )
    ep_dec = tmp_path / "ep_dec"
    g_dec.graph.save(ep_dec, [out_dec])
    doc_dec = json.loads(
        (ep_dec / "prefill_ep_json_with_ascend_ir.json").read_text(encoding="utf-8")
    )
    dec_ops = {
        op["type"]: op
        for n in doc_dec["graph_module"]["graph"]["nodes"]
        for op in n["ascend_ir"]["ops"]
    }
    assert "MoeExpertSwigluDownW3w4g64LocalLM" in dec_ops
    assert "MoeCombineGatedDecodeLocalLM" not in dec_ops
    dec_ffn = dec_ops["MoeExpertSwigluDownW3w4g64LocalLM"]
    assert [d["name"] for d in dec_ffn["inputDesc"]] == [
        "x",
        "gate_w_lo",
        "gate_w_hi",
        "gate_scales",
        "token_scales",
        "group_count",
        "down_packed",
        "down_scales",
        "expanded_row_idx",
        "scales",
        "shared_expert",
        "shared_gate",
    ]
    assert dec_ffn["outputDesc"][0]["shape"]["dim"] == ["4", "2048"]

    # 2. Wide Prefill (rows=128) + verify 100% SHA-256 deduplication of all 5 expert tensors with Decode!
    g_pf = GatedResidualGraph(
        writer(archive), 128, "prefill_l0", wide_upmix_last_live="last_live"
    )
    g_pf.input("res_in", (128, 8192), dtype="DT_FLOAT16")
    g_pf.input("last_live", (1,), dtype="DT_INT32")
    out_pf, _, _ = moe_direct.append(
        g_pf, "res_in", "last_live", scope="l0_moe", narrow_hc_projections=False
    )
    ep_pf = tmp_path / "ep_pf"
    g_pf.graph.save(ep_pf, [out_pf])
    doc_pf = json.loads(
        (ep_pf / "prefill_ep_json_with_ascend_ir.json").read_text(encoding="utf-8")
    )
    pf_ops = {
        op["type"]: op
        for n in doc_pf["graph_module"]["graph"]["nodes"]
        for op in n["ascend_ir"]["ops"]
    }
    assert "MoeRoutedSwigluDownW3w4g64LocalLM" in pf_ops
    pf_ffn = pf_ops["MoeRoutedSwigluDownW3w4g64LocalLM"]
    assert [d["name"] for d in pf_ffn["inputDesc"]] == [
        "activation",
        "gate_up_lo2",
        "gate_up_hi1",
        "gate_up_scale",
        "down_w4",
        "down_scale",
        "expert_ids",
        "probabilities",
        "last_live_row",
        "shared_down",
        "shared_gate",
    ]
    assert pf_ffn["inputDesc"][1]["dtype"] == "DT_UINT8"
    assert pf_ffn["inputDesc"][4]["shape"]["dim"] == ["4", "8", "128", "16", "32"]
    assert dec_ffn["inputDesc"][6]["shape"]["dim"] == ["4", "8", "128", "16", "32"]
    assert pf_ffn["outputDesc"][0]["shape"]["dim"] == ["128", "2048"]

    w_dec = json.loads((ep_dec / "weight_info.json").read_text(encoding="utf-8"))[
        "graphs"
    ]["prefill"]
    w_pf = json.loads((ep_pf / "weight_info.json").read_text(encoding="utf-8"))[
        "graphs"
    ]["prefill"]
    for key in ("gate_w_lo", "gate_w_hi", "gate_scales", "down_packed", "down_scales"):
        assert w_dec[f"l0_moe_{key}"] == w_pf[f"l0_moe_{key}"]

    # 3. Also test unfused combine mode (QWEN4_W3W4G64_FUSED_COMBINE=0)
    monkeypatch.setenv("QWEN4_W3W4G64_FUSED_COMBINE", "0")
    g_unfused = GatedResidualGraph(
        writer(archive),
        1,
        "dec_unfused",
        narrow_up_packed=True,
        narrow_down_inject_cube=True,
    )
    g_unfused.input("res_in", (1, 8192), dtype="DT_FLOAT16")
    out_unf, _, _ = moe_cached.append(
        g_unfused, "res_in", scope="l0_moe", narrow_hc_projections=True
    )
    ep_unf = tmp_path / "ep_unf"
    g_unfused.graph.save(ep_unf, [out_unf])
    doc_unf = json.loads(
        (ep_unf / "prefill_ep_json_with_ascend_ir.json").read_text(encoding="utf-8")
    )
    unf_ops = {
        op["type"]: op
        for n in doc_unf["graph_module"]["graph"]["nodes"]
        for op in n["ascend_ir"]["ops"]
    }
    assert "MoeExpertSwigluDownW3w4g64LocalLM" in unf_ops
    assert "MoeCombineGatedDecodeLocalLM" in unf_ops
    assert unf_ops["MoeExpertSwigluDownW3w4g64LocalLM"]["outputDesc"][0]["shape"][
        "dim"
    ] == ["8", "2048"]

    # 4. Layer 38 outlier promotion (default l38_gu_w4=True -> W4_G64 5D gate_w_lo + 64B dummy gate_w_hi)
    l38_prefix = "model.language_model.layers.38."
    st_entries_l38 = [
        (k.replace(prefix, l38_prefix), dt, shp, raw)
        for (k, dt, shp, raw) in st_entries
        if "mlp.experts." in k
    ]
    hf_l38 = tmp_path / "hf_l38"
    hf_l38.mkdir()
    (hf_l38 / "config.json").write_text(
        (hf_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    _write_min_safetensors(hf_l38 / "model.safetensors", st_entries_l38)
    ckpt_l38 = wg.open_checkpoint(hf_l38)
    exp_l38_w4 = rmg.W3w4G64Experts(ckpt_l38, l38_prefix, l38_gu_w4=True)
    assert exp_l38_w4.gu_is_w4 is True
    assert exp_l38_w4.tensors["gate_w_lo"].shape == (4, 32, 64, 16, 32)
    assert exp_l38_w4.tensors["gate_w_hi"].shape == (64,)
    exp_l38_w3 = rmg.W3w4G64Experts(ckpt_l38, l38_prefix, l38_gu_w4=False)
    assert exp_l38_w3.gu_is_w4 is False
    assert exp_l38_w3.tensors["gate_w_lo"].shape == (4, 32, 64, 256)
    assert exp_l38_w3.tensors["gate_w_hi"].shape == (4, 32, 64, 128)

    # 5. TK=2 S1a (Sym-W3-G32 FP16 scale) Decode + Prefill wiring inside W3w4g64 ops
    monkeypatch.setenv("QWEN4_W3W4G64_FUSED_COMBINE", "1")
    s1a_dir = tmp_path / "s1a_disk"
    sym_packer.export_sym_moe_layers(
        hf_dir, s1a_dir, scheme="s1a_bf16_w3_g32", layers="0", compute_metrics=False
    )
    moe_s1a_direct = rmg.RoutedMoe(
        ckpt, None, None, None, prefix=prefix, sym_w3_g32=True
    )
    moe_s1a_cached = rmg.RoutedMoe(
        ckpt, None, None, None, prefix=prefix, sym_w3_g32_dir=s1a_dir
    )
    assert moe_s1a_direct.experts.is_s1a is True and moe_s1a_direct.experts.group == 32
    for role in (
        "gate_w_lo",
        "gate_w_hi",
        "gate_scales",
        "down_w_lo",
        "down_w_hi",
        "down_scales",
    ):
        assert np.array_equal(
            moe_s1a_direct.experts.tensors[role], moe_s1a_cached.experts.tensors[role]
        )

    g_s1a_pf = GatedResidualGraph(
        writer(archive), 128, "pf_s1a", wide_upmix_last_live="last_live"
    )
    g_s1a_pf.input("res_in", (128, 8192), dtype="DT_FLOAT16")
    g_s1a_pf.input("last_live", (1,), dtype="DT_INT32")
    out_s1a_pf, _, _ = moe_s1a_cached.append(
        g_s1a_pf, "res_in", "last_live", scope="l0_s1a", narrow_hc_projections=False
    )
    ep_s1a_pf = tmp_path / "ep_s1a_pf"
    g_s1a_pf.graph.save(ep_s1a_pf, [out_s1a_pf])
    doc_s1a_pf = json.loads(
        (ep_s1a_pf / "prefill_ep_json_with_ascend_ir.json").read_text(encoding="utf-8")
    )
    s1a_pf_ffn = {
        op["type"]: op
        for n in doc_s1a_pf["graph_module"]["graph"]["nodes"]
        for op in n["ascend_ir"]["ops"]
    }["MoeRoutedSwigluDownW3w4g64LocalLM"]
    assert [d["name"] for d in s1a_pf_ffn["inputDesc"]] == [
        "activation",
        "gate_up_lo2",
        "gate_up_hi1",
        "gate_up_scale",
        "down_w4",
        "down_scale",
        "expert_ids",
        "probabilities",
        "last_live_row",
        "shared_down",
        "shared_gate",
        "down_hi1",
    ]
    assert s1a_pf_ffn["inputDesc"][3]["shape"]["dim"] == ["4", "64", "1024"]
    assert s1a_pf_ffn["inputDesc"][4]["shape"]["dim"] == ["4", "8", "128", "256"]
    assert s1a_pf_ffn["inputDesc"][5]["shape"]["dim"] == ["4", "16", "2048"]
    assert s1a_pf_ffn["inputDesc"][11]["shape"]["dim"] == ["4", "8", "128", "128"]
    assert s1a_pf_ffn["inputDesc"][11]["dtype"] == "DT_UINT8"

    g_s1a_dec = GatedResidualGraph(
        writer(archive),
        4,
        "dec_s1a",
        narrow_up_packed=True,
        narrow_down_inject_cube=True,
    )
    g_s1a_dec.input("res_in", (4, 8192), dtype="DT_FLOAT16")
    out_s1a_dec, _, _ = moe_s1a_direct.append(
        g_s1a_dec, "res_in", scope="l0_s1a", narrow_hc_projections=True
    )
    ep_s1a_dec = tmp_path / "ep_s1a_dec"
    g_s1a_dec.graph.save(ep_s1a_dec, [out_s1a_dec])
    doc_s1a_dec = json.loads(
        (ep_s1a_dec / "prefill_ep_json_with_ascend_ir.json").read_text(encoding="utf-8")
    )
    s1a_dec_ffn = {
        op["type"]: op
        for n in doc_s1a_dec["graph_module"]["graph"]["nodes"]
        for op in n["ascend_ir"]["ops"]
    }["MoeExpertSwigluDownW3w4g64LocalLM"]
    assert s1a_dec_ffn["inputDesc"][-1]["name"] == "down_w_hi"
    assert s1a_dec_ffn["inputDesc"][-1]["shape"]["dim"] == ["4", "8", "128", "128"]
    w_s1a_pf = json.loads((ep_s1a_pf / "weight_info.json").read_text(encoding="utf-8"))[
        "graphs"
    ]["prefill"]
    w_s1a_dec = json.loads(
        (ep_s1a_dec / "weight_info.json").read_text(encoding="utf-8")
    )["graphs"]["prefill"]
    for key in (
        "gate_w_lo",
        "gate_w_hi",
        "gate_scales",
        "down_w_lo",
        "down_w_hi",
        "down_scales",
    ):
        assert w_s1a_pf[f"l0_s1a_{key}"] == w_s1a_dec[f"l0_s1a_{key}"]

    # 6. Selective --w4-gu-layers incremental TK=1 promotion (on-the-fly gate_up + pre-packed w4_gu_overrides)
    st_s3c = sym_packer.compute_scheme_storage(
        "s3a_bf16_w3w4_g64", w4_gu_layers="0,1,3,15,38"
    )
    assert st_s3c["w4_gu_layers"] == [0, 1, 3, 15, 38]
    assert st_s3c["moe_mib"] == 13760.0 + 5 * 64.0

    # 6a. On-the-fly gate_up promotion on L0 while reusing down_packed/down_scales from cache_dir (no down_proj in ckpt!)
    hf_gu_only = tmp_path / "hf_gu_only"
    hf_gu_only.mkdir()
    (hf_gu_only / "config.json").write_text(
        (hf_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    _write_min_safetensors(
        hf_gu_only / "model.safetensors",
        [
            (k, dt, shp, raw)
            for (k, dt, shp, raw) in st_entries
            if not k.endswith("down_proj")
        ],
    )
    ckpt_gu_only = wg.open_checkpoint(hf_gu_only)
    exp_l0_otf = rmg.W3w4G64Experts(
        ckpt_gu_only, prefix, moe_dir=cache_dir, w4_gu_layers="0,38"
    )
    assert exp_l0_otf.gu_is_w4 is True
    assert exp_l0_otf.tensors["gate_w_lo"].shape == (4, 32, 64, 16, 32)
    assert exp_l0_otf.tensors["gate_w_hi"].shape == (64,)
    assert np.array_equal(
        exp_l0_otf.tensors["down_packed"], moe_cached.experts.tensors["down_packed"]
    )

    # 6b. Pre-exported w4_gu_overrides companion cache (works even with ZERO BF16 expert tensors in ckpt!)
    sym_packer.export_w4_gu_overrides(
        hf_dir, cache_dir, layers="0", compute_metrics=False
    )
    hf_no_exp = tmp_path / "hf_no_exp"
    hf_no_exp.mkdir()
    (hf_no_exp / "config.json").write_text(
        (hf_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    _write_min_safetensors(
        hf_no_exp / "model.safetensors",
        [
            (k, dt, shp, raw)
            for (k, dt, shp, raw) in st_entries
            if "mlp.experts." not in k
        ],
    )
    ckpt_no_exp = wg.open_checkpoint(hf_no_exp)
    exp_l0_ovr = rmg.W3w4G64Experts(
        ckpt_no_exp, prefix, moe_dir=cache_dir, w4_gu_layers="0,38"
    )
    for role in ("gate_w_lo", "gate_w_hi", "gate_scales", "down_packed", "down_scales"):
        assert np.array_equal(exp_l0_otf.tensors[role], exp_l0_ovr.tensors[role])

    # 7. U1 16 GiB pure G=64 MoE (--w3-dn-layers + w3_dn_overrides) + --slim-lm-head-w8a8 target readout
    st_u1 = sym_packer.compute_scheme_storage(
        "s3a_bf16_w3w4_g64",
        w4_gu_layers=sym_packer.U1_16G_W4_GU_LAYERS,
        w3_dn_layers=sym_packer.U1_16G_W3_DN_LAYERS,
    )
    assert st_u1["moe_mib"] == 13152.0
    assert st_u1["moe_gib"] == 12.8438
    assert st_u1["avg_moe_bpw"] == 3.425

    hf_dn_only = tmp_path / "hf_dn_only"
    hf_dn_only.mkdir()
    (hf_dn_only / "config.json").write_text(
        (hf_dir / "config.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    _write_min_safetensors(
        hf_dn_only / "model.safetensors",
        [
            (k, dt, shp, raw)
            for (k, dt, shp, raw) in st_entries
            if not k.endswith("gate_up_proj")
        ],
    )
    ckpt_dn_only = wg.open_checkpoint(hf_dn_only)
    exp_u1_otf = rmg.W3w4G64Experts(
        ckpt_dn_only, prefix, moe_dir=cache_dir, w4_gu_layers="none", w3_dn_layers="0"
    )
    assert (
        exp_u1_otf.gu_is_w4 is False
        and exp_u1_otf.dn_is_w3 is True
        and exp_u1_otf.group == 64
    )
    assert exp_u1_otf.tensors["down_w_lo"].shape == (4, 8, 128, 256)
    assert exp_u1_otf.tensors["down_w_hi"].shape == (4, 8, 128, 128)
    assert exp_u1_otf.tensors["down_scales"].shape == (4, 8, 2048)

    sym_packer.export_w3_dn_overrides(
        hf_dir, cache_dir, layers="0", compute_metrics=False
    )
    moe_u1 = rmg.RoutedMoe(
        ckpt_no_exp,
        None,
        None,
        None,
        prefix=prefix,
        w3w4_g64_dir=cache_dir,
        w4_gu_layers="0",
        w3_dn_layers="0",
    )
    assert moe_u1.experts.gu_is_w4 is True and moe_u1.experts.dn_is_w3 is True
    for role in ("down_w_lo", "down_w_hi", "down_scales"):
        assert np.array_equal(exp_u1_otf.tensors[role], moe_u1.experts.tensors[role])
    g_u1_pf = GatedResidualGraph(
        writer(archive), 128, "pf_u1", wide_upmix_last_live="last_live"
    )
    g_u1_pf.input("res_in", (128, 8192), dtype="DT_FLOAT16")
    g_u1_pf.input("last_live", (1,), dtype="DT_INT32")
    out_u1_pf, _, _ = moe_u1.append(
        g_u1_pf, "res_in", "last_live", scope="l0_u1", narrow_hc_projections=False
    )
    ep_u1_pf = tmp_path / "ep_u1_pf"
    g_u1_pf.graph.save(ep_u1_pf, [out_u1_pf])
    doc_u1_pf = json.loads(
        (ep_u1_pf / "prefill_ep_json_with_ascend_ir.json").read_text(encoding="utf-8")
    )
    u1_pf_ffn = {
        op["type"]: op
        for n in doc_u1_pf["graph_module"]["graph"]["nodes"]
        for op in n["ascend_ir"]["ops"]
    }["MoeRoutedSwigluDownW3w4g64LocalLM"]
    assert u1_pf_ffn["inputDesc"][1]["shape"]["dim"] == ["4", "32", "64", "16", "32"]
    assert u1_pf_ffn["inputDesc"][3]["shape"]["dim"] == ["4", "32", "1024"]
    assert u1_pf_ffn["inputDesc"][4]["shape"]["dim"] == ["4", "8", "128", "256"]
    assert u1_pf_ffn["inputDesc"][5]["shape"]["dim"] == ["4", "8", "2048"]
    assert u1_pf_ffn["inputDesc"][11]["name"] == "down_hi1"
    assert u1_pf_ffn["inputDesc"][11]["shape"]["dim"] == ["4", "8", "128", "128"]

    # 8. --slim-lm-head-w8a8 target TextReadout via existing GemvW8a8LocalLM (0 C++ kernel changes)
    import output_head_graph as ohg

    hf_head = tmp_path / "hf_head"
    hf_head.mkdir()
    head_entries: list[tuple[str, str, list[int], bytes]] = []
    head_specs = {
        "lm_head.weight": [512, 2048],
        "model.language_model.hyper_connection_mixer.hc_norm.weight": [8192],
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight": [
            256,
            8192,
        ],
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight": [
            8192,
            256,
        ],
        "mtp.hyper_connection_mixer.hc_norm.weight": [8192],
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": [256, 8192],
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": [8192, 256],
    }
    for kname, shp in head_specs.items():
        t = (torch.randn(shp, generator=gen, dtype=torch.float32) * 0.03).to(
            torch.bfloat16
        )
        head_entries.append(
            (kname, "BF16", shp, bytes(t.view(torch.uint16).numpy().tobytes()))
        )
    _write_min_safetensors(hf_head / "model.safetensors", head_entries)
    (hf_head / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "vocab_size": 512,
                    "hidden_size": 2048,
                    "hc_count": 4,
                    "hc_lowrank": 256,
                    "rms_norm_eps": 1e-6,
                }
            }
        ),
        encoding="utf-8",
    )
    ckpt_head = wg.open_checkpoint(hf_head)
    ro_w8 = ohg.TextReadout(ckpt_head, None, None, slim_w8a8=True)
    assert getattr(ro_w8.head, "is_w8a8", False) is True
    g_head = GatedResidualGraph(
        writer(archive),
        4,
        "verify_head",
        narrow_up_packed=True,
        narrow_down_inject_cube=True,
    )
    g_head.input("res_tail", (4, 8192), dtype="DT_FLOAT16")
    logits_out, _ = ro_w8.append(g_head, "res_tail", "target")
    ep_head = tmp_path / "ep_head"
    g_head.graph.save(ep_head, [logits_out])
    doc_head = json.loads(
        (ep_head / "prefill_ep_json_with_ascend_ir.json").read_text(encoding="utf-8")
    )
    head_ops = {
        op["type"]: op
        for n in doc_head["graph_module"]["graph"]["nodes"]
        for op in n["ascend_ir"]["ops"]
    }
    assert "GemvW8a8LocalLM" in head_ops
    assert head_ops["GemvW8a8LocalLM"]["outputDesc"][0]["shape"]["dim"] == ["4", "512"]


def test_w3w4_cli_defaults_to_u1_16g_and_supports_s3d_override(monkeypatch, tmp_path):
    """Verify pack_sym_w3_w4.py and build_qwen4_single_omc.py default to U1-16G with --s3d/--no-u1-16g overrides."""
    from argparse import ArgumentParser, Namespace

    root = Path(__file__).resolve().parents[3] / "cann_local_lm/models/qwen4"
    monkeypatch.syspath_prepend(str(root))
    import build_qwen4_single_omc as bld
    import pack_sym_w3_w4 as sym_packer

    # 1. pack_sym_w3_w4.py CLI defaults to U1-16G
    ap_pack = sym_packer._build_cli_parser()
    a_def = sym_packer.resolve_pack_cli_args(
        ap_pack.parse_args(["--bf16-dir", str(tmp_path), "--out-dir", str(tmp_path)]),
        ap_pack,
    )
    assert a_def.u1_16g is True
    assert a_def.w4_gu_layers == sym_packer.U1_16G_W4_GU_LAYERS
    assert a_def.w3_dn_layers == sym_packer.U1_16G_W3_DN_LAYERS

    # --s3d selects S3d (10L W4 Gate+Up, all W4 Down)
    a_s3d = sym_packer.resolve_pack_cli_args(
        ap_pack.parse_args(
            ["--bf16-dir", str(tmp_path), "--out-dir", str(tmp_path), "--s3d"]
        ),
        ap_pack,
    )
    assert a_s3d.u1_16g is False
    assert a_s3d.w4_gu_layers == sym_packer.S3D_W4_GU_LAYERS
    assert a_s3d.w3_dn_layers is None

    # --no-u1-16g falls back to base W3W4_G64 (no implicit overrides)
    a_no = sym_packer.resolve_pack_cli_args(
        ap_pack.parse_args(
            ["--bf16-dir", str(tmp_path), "--out-dir", str(tmp_path), "--no-u1-16g"]
        ),
        ap_pack,
    )
    assert a_no.u1_16g is False
    assert a_no.w4_gu_layers is None
    assert a_no.w3_dn_layers is None

    # 2. build_qwen4_single_omc.py preset resolution
    def _mk_build_args(**kw):
        base = dict(
            s3d=False,
            u1_16g=False,
            u2_14g=False,
            no_u1_16g=False,
            no_l38_gu_w4=False,
            w3w4_g64=False,
            w3w4_g64_moe_dir=None,
            w4_gu_layers=None,
            w3_dn_layers=None,
            use_head_screen=False,
            verify_greedy_argmax=False,
            greedy_argmax=False,
            slim_lm_head_w8a8=False,
            slim_lm_head_w4g128=False,
            qsa_w8a8=False,
            slim_mtp_w4g128=False,
            slim_mtp_qo_w8a8=False,
        )
        base.update(kw)
        return Namespace(**base)

    ap_b = ArgumentParser()
    # --w3w4-g64-moe-dir alone -> full U1-16G bundle enabled by default
    b_u1 = _mk_build_args(w3w4_g64_moe_dir=tmp_path)
    bld._apply_w3w4_preset_defaults(b_u1, ap_b)
    assert b_u1.u1_16g is True
    assert b_u1.w4_gu_layers == "0,1,2,3,7,9,38"
    assert b_u1.w3_dn_layers == "4-6,8,10-37,39"
    assert b_u1.slim_lm_head_w8a8 is True
    assert b_u1.slim_mtp_w4g128 is True
    assert b_u1.slim_mtp_qo_w8a8 is True

    # --w3w4-g64-moe-dir + --s3d -> S3d 18G (no U1 slimming)
    b_s3d = _mk_build_args(w3w4_g64_moe_dir=tmp_path, s3d=True)
    bld._apply_w3w4_preset_defaults(b_s3d, ap_b)
    assert b_s3d.u1_16g is False
    assert b_s3d.w4_gu_layers == "0,1,2,3,6,7,9,12,14,38"
    assert b_s3d.w3_dn_layers is None
    assert b_s3d.slim_lm_head_w8a8 is False
    assert b_s3d.slim_mtp_w4g128 is False
    assert b_s3d.slim_mtp_qo_w8a8 is False

    # --w3w4-g64-moe-dir + --u2-14g -> U2 14.7G bundle (0 W4 MoE layers, W4A8_G128 lm_head, QSA W8A8)
    b_u2 = _mk_build_args(w3w4_g64_moe_dir=tmp_path, u2_14g=True)
    bld._apply_w3w4_preset_defaults(b_u2, ap_b)
    assert b_u2.u2_14g is True
    assert b_u2.u1_16g is False
    assert b_u2.w4_gu_layers == "none"
    assert b_u2.w3_dn_layers == "0-39"
    assert b_u2.slim_lm_head_w4g128 is True
    assert b_u2.slim_lm_head_w8a8 is False
    assert b_u2.qsa_w8a8 is True
    assert b_u2.slim_mtp_w4g128 is True
    assert b_u2.slim_mtp_qo_w8a8 is True

    # Non-w3w4 path (e.g. W4A8/Q3_K, w3w4_g64_moe_dir=None) -> untouched
    b_other = _mk_build_args()
    bld._apply_w3w4_preset_defaults(b_other, ap_b)
    assert b_other.u1_16g is False
    assert b_other.u2_14g is False
    assert b_other.w3w4_g64 is False
    assert b_other.slim_lm_head_w8a8 is False
    assert b_other.slim_lm_head_w4g128 is False
    assert b_other.qsa_w8a8 is False
    assert b_other.slim_mtp_w4g128 is False
    assert b_other.slim_mtp_qo_w8a8 is False


def test_u2_qsa_w8a8_overlay_and_lm_head_w4g128():
    """Verify QsaW8a8OverlayCheckpoint routes only QSA projections to W8A8 and TextReadout(slim_w4g128)."""
    import cann_local_lm.models.qwen4.graph.output_head_graph as ohg
    import cann_local_lm.models.qwen4.graph.w4a8_graph as wg

    q_name = "model.language_model.layers.3.self_attn.q_proj.weight"
    gdn_name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"

    class _FakeBaseCkpt:
        config = {"text_config": {"vocab_size": 256}}
        weights = {}
        weight_map = {q_name: "shard0", gdn_name: "shard0"}

        def has_prepacked(self, name):
            return name == gdn_name

        def has_prepacked_w8(self, name):
            return False

        def read_prepacked_w8(self, name):
            raise KeyError(name)

    class _FakeW8Ckpt:
        def has_prepacked_w8(self, name):
            return name == q_name

        def read_prepacked_w8(self, name):
            assert name == q_name
            return np.ones((32, 64), dtype=np.int8), np.full(
                (32,), 0.5, dtype=np.float16
            )

    overlay = wg.QsaW8a8OverlayCheckpoint(_FakeBaseCkpt(), w8_ckpt=_FakeW8Ckpt())
    assert overlay.has_prepacked_w8(q_name) is True
    assert overlay.has_prepacked(q_name) is False
    assert overlay.has_prepacked_w8(gdn_name) is False
    assert overlay.has_prepacked(gdn_name) is True
    s8, sc = overlay.read_prepacked_w8(q_name)
    assert s8.dtype == np.int8 and s8.shape == (32, 64)
    assert sc.dtype == np.float16 and sc.shape == (32,)

    # Verify symmetric W4A8_G128 lm_head quantization math (pack stub)
    def _dummy_pack(raw, n, k):
        assert len(raw) == n * (k // 2)
        return raw

    class _FakeHeadCkpt:
        config = {
            "text_config": {
                "vocab_size": 256,
                "hidden_size": 2048,
                "hc_count": 4,
                "hc_lowrank": 16,
                "rms_norm_eps": 1e-6,
            }
        }

        def tensor(self, name):
            class _Span:
                def __init__(self, arr):
                    self._arr = arr
                    self.shape = arr.shape
                    self.dtype = "F32"

                def read(self):
                    return self._arr.tobytes()

            if name == "lm_head.weight":
                return _Span(
                    np.linspace(-1.0, 1.0, 256 * 2048, dtype=np.float32).reshape(
                        256, 2048
                    )
                )
            if name.endswith("hc_norm.weight"):
                return _Span(np.ones((8192,), dtype=np.float32))
            if name.endswith("input_mix_weight_down.weight"):
                return _Span(np.zeros((16, 8192), dtype=np.float32))
            if name.endswith("input_mix_weight_up.weight"):
                return _Span(np.zeros((8192, 16), dtype=np.float32))
            return _Span(np.ones((1,), dtype=np.float32))

    readout = ohg.TextReadout(
        _FakeHeadCkpt(),
        None,
        _dummy_pack,
        slim_w4g128=True,
    )
    assert type(readout.head).__name__ == "DenseWeight"
    assert readout.head.is_prepacked is True
    assert readout.head.n == 256 and readout.head.k == 2048
    assert len(readout.head.packed) == 256 * (2048 // 2)
