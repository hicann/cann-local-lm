# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


"""CPU layout oracle and graph dispatch checks for optional target screening."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

MODEL = Path(__file__).resolve().parents[3] / "cann_local_lm/models/qwen4"


class ScreenGraph:
    scope = "readout"

    def __init__(self, rows):
        self.rows = rows
        self.ops = []
        self.inputs = {}

    def mix(self, residual, _):
        return residual, "hidden", None

    def input(self, name, shape, data, dtype="DT_FLOAT16"):
        self.inputs[name] = (shape, dtype, len(data))

    def add_typed(self, node, kind, inputs, outputs, attrs=None):
        self.ops.append((kind, inputs, outputs))
        return tuple(node + "_" + port for port in outputs)


class TestHeadScreen(unittest.TestCase):
    def setUp(self):
        path = patch.object(sys, "path", [str(MODEL), str(MODEL / "graph"), *sys.path])
        path.start()
        self.addCleanup(path.stop)

    def test_pack_crosses_block_boundary(self):
        from head_screen import pack_screen_weights
        from w4a8_graph import DenseWeight, pack_fractal_z

        w = np.random.default_rng(71).normal(size=(528, 2048)).astype("<f2")
        w[0, :128] = 0
        w[0, 128:256] = np.resize([-8, 7, -0.5, 1.5], 128)
        packed, bits = pack_screen_weights(w.tobytes(), *w.shape)
        x = w.astype("<f4").reshape(528, 16, 128)
        scales = np.maximum(x.max(-1) / 7, -x.min(-1) / 8).astype("<f2")
        scales[scales == 0] = 1
        signed = np.rint(x / scales[..., None]).clip(-8, 7).astype(np.int8)
        pairs = signed.reshape(528, 1024, 2).astype(np.int16)
        codes = ((pairs[..., 0] % 16) + 16 * (pairs[..., 1] % 16)).astype(np.uint8)
        self.assertEqual(codes[0, 64:66].tolist(), [0x78, 0x20])
        ref = DenseWeight.from_prepacked(codes, scales, pack_fractal_z)
        self.assertEqual(packed, ref.packed)
        self.assertEqual(bits, ref.scales)
        w[527, -1] = np.nan
        with self.assertRaises(ValueError):
            pack_screen_weights(w.tobytes(), *w.shape)
        with self.assertRaises(ValueError):
            pack_screen_weights(b"", 16, 2048)

    def test_shared_readout_dispatch(self):
        from output_head_graph import TextReadout

        obj = TextReadout.__new__(TextReadout)
        obj.head = SimpleNamespace(n=248320, k=2048, is_fp16=True, packed=b"")
        obj.token_ids = None
        obj.mixers = {"target": None, "draft": None}
        obj._w_nz_bytes = b"nz"
        obj.use_head_screen = True
        with patch(
            "head_screen.pack_screen_weights", return_value=(b"codes", b"scales")
        ) as pack:
            for rows, kind, greedy in ((1, "target", True), (4, "draft", True)):
                g = ScreenGraph(rows)
                obj.append(g, "input", kind, greedy_argmax=greedy)
                self.assertEqual([op[0] for op in g.ops], ["LmHeadFp16LocalLM"])
            with self.assertRaisesRegex(ValueError, "greedy Verify S4"):
                obj.append(ScreenGraph(4), "input", "target")
            pack.assert_not_called()
            g = ScreenGraph(4)
            token, hidden = obj.append(g, "input", "target", greedy_argmax=True)
            pack.assert_called_once()
            self.assertEqual(
                [op[0] for op in g.ops],
                ["DynamicQuantLocalLM", "GemvW4a8LocalLM", "LmHeadRefineLocalLM"],
            )
            self.assertEqual((token, hidden), ("head_y", "hidden"))
            self.assertEqual(
                g.ops[-1][1],
                {
                    "x": "hidden",
                    "weight": "readout_readout_head_nz",
                    "coarse": "screen_logits_y",
                },
            )
            self.assertEqual(g.ops[-1][2], {"y": ("DT_INT32", (4,))})
            self.assertEqual(g.ops[1][2], {"y": ("DT_FLOAT16", (4, 248320))})
            self.assertEqual(
                g.inputs["readout_screen_group_scales"][:2], ((16, 248320), "DT_UINT64")
            )
            self.assertEqual(
                g.inputs["readout_screen_weight"][:2], ((248320, 1024), "DT_INT8")
            )
            with self.assertRaises(ValueError):
                obj.append(g, "input", "target", greedy_argmax=True, compact_idx=True)
            obj.head.n = 4096
            with self.assertRaises(ValueError):
                obj.append(g, "input", "target", greedy_argmax=True)
            obj.use_head_screen = False
            obj.append(g, "input", "target", greedy_argmax=True)
            self.assertEqual(g.ops[-1][0], "LmHeadFp16LocalLM")

    def test_compact_draft_packing(self):
        import head_screen as screen

        # Three separated 512-row bands exercise both skips with a small source.
        data = np.random.default_rng(19).normal(size=(2560, 2048)).astype("<f2")
        subset = np.concatenate([data[:512], data[1024:1536], data[2048:]])
        expected = screen.pack_screen_weights(subset.tobytes(), 1536, 2048)
        with patch.multiple(
            screen, VOCAB=2560, DRAFT_RANGE=(512, 1024, 1536, 2048), DRAFT_VOCAB=1536
        ):
            actual = screen.pack_screen_weights(data.tobytes(), 2560, 2048, draft=True)
            self.assertEqual(actual, expected)

    def test_draft_three_shared_heads(self):
        from gated_residual_graph import GatedResidualGraph
        from head_screen import DRAFT_RANGE, validate_draft_screen
        from native_graph import epair_metadata, graph_writer
        from output_head_graph import TextReadout, vocab_range_token_ids

        ids = vocab_range_token_ids(
            248320, 16384, 247808, mid_start=94208, mid_end=126976
        )
        validate_draft_screen(248320, DRAFT_RANGE, True, ids)
        self.assertEqual(len(ids), 49664)
        ids[-1], ids[-2] = ids[-2], ids[-1]
        with self.assertRaisesRegex(ValueError, "ascending"):
            validate_draft_screen(248320, DRAFT_RANGE, True, ids)
        obj = TextReadout.__new__(TextReadout)
        obj.token_ids = None
        obj.mixers = {"draft": None}
        obj.head = SimpleNamespace(n=248320, k=2048, is_fp16=True, packed=b"")
        obj._w_nz_bytes = None
        obj.use_draft_head_screen = True
        options = dict(
            greedy_argmax=True,
            compact_idx=True,
            weight_name="draft_s3_readout_head_nz",
            prefix_end=16384,
            mid_start=94208,
            mid_end=126976,
            tail_start=247808,
        )
        writer = graph_writer(MODEL / "fused_ops")(epair_metadata())
        specs = {}
        # Exercise actual EPair wiring without materializing the full readout.
        with (
            patch.object(obj, "_fp16_nz_bytes", return_value=None) as nz,
            patch("head_screen.pack_screen_weights", return_value=(None, None)) as pack,
        ):
            for step in range(3):
                graph = GatedResidualGraph(writer, 1, f"draft_s3_step{step}_head")
                graph.specs = specs
                hidden = graph.scope + "_hidden"
                graph.input(hidden, (1, 2048))
                graph.mix = lambda residual, mixer: (None, residual, None)
                token, _ = obj.append(graph, hidden, "draft", **options)
                self.assertEqual(specs[token], ("DT_INT32", (1,)))
            nz.assert_called_once()
            pack.assert_called_once_with(b"", 248320, 2048, draft=True)
        ops = [node["ascend_ir"]["ops"][0] for node in writer.graph["nodes"]]
        self.assertEqual(
            [op["type"] for op in ops],
            ["DynamicQuantLocalLM", "GemvW4a8LocalLM", "LmHeadRefineLocalLM"] * 3,
        )
        self.assertEqual(specs["draft_s3_screen_weight"], ("DT_INT8", (49664, 1024)))
        self.assertEqual(
            specs["draft_s3_screen_group_scales"], ("DT_UINT64", (16, 49664))
        )
        for step in range(3):
            _, gemv, refine = ops[3 * step : 3 * step + 3]
            self.assertEqual(
                gemv["input"][1:3],
                ["draft_s3_screen_weight:0", "draft_s3_screen_bias:0"],
            )
            self.assertEqual(gemv["input"][4], "draft_s3_screen_group_scales:0")
            self.assertEqual(refine["input"][1], "draft_s3_readout_head_nz:0")
            self.assertEqual(refine["input"][2], gemv["name"] + ":0")
        for change in (
            dict(compact_idx=False),
            dict(mid_start=94720),
            dict(greedy_argmax=False),
            dict(weight_name=None),
        ):
            with self.assertRaises(ValueError):
                obj.append(graph, hidden, "draft", **{**options, **change})


def _screen_oracle(coarse, logits):
    """Keep two per residue modulo 64, select the union of NZ16 tiles and break ties by ID."""
    if (
        coarse.shape != logits.shape
        or coarse.ndim != 2
        or coarse.shape[0] not in (1, 4)
        or not coarse.shape[1]
        or coarse.shape[1] % 128
    ):
        raise ValueError("Invalid screen dimensions")
    order = np.argsort(-coarse.reshape(coarse.shape[0], -1, 64), axis=1, kind="stable")
    ids = order[:, :2] * 64 + np.arange(64)
    bases = (ids & ~15).ravel()
    union = (np.unique(bases)[:, None] + np.arange(16)).ravel()
    return bases, union[logits[:, union].argmax(axis=1)]


class TestHeadScreenSelection(unittest.TestCase):
    def test_draft_boundaries_and_lowest_compact_tie(self):
        coarse = np.zeros((1, 49664), np.float16)
        logits = np.zeros_like(coarse)
        for token in (0, 16383, 16384, 49151, 49152, 49663):
            coarse.fill(0)
            logits.fill(0)
            coarse[0, token] = 1
            logits[0, token] = 5
            _, winner = _screen_oracle(coarse, logits)
            self.assertEqual(winner[0], token)
            logits[0, 0] = 5
            _, winner = _screen_oracle(coarse, logits)
            self.assertEqual(winner[0], 0)

    def test_row_union_alignment_and_ties(self):
        coarse = np.zeros((4, 248320), np.float16)
        logits = np.zeros_like(coarse)
        coarse[1, 248319] = 3
        coarse[2, 129] = coarse[2, 257] = 1
        logits[0, 248304] = 10
        logits[1, 130] = logits[1, 248319] = 9
        logits[2, 257] = 8
        logits[2, 131] = 4
        bases, winner = _screen_oracle(coarse, logits)
        self.assertEqual(bases.size, 512)
        self.assertEqual(bases[128 + 63], 248304)
        self.assertEqual(bases[256 + 1], 128)
        self.assertEqual(winner.tolist(), [248304, 130, 257, 0])

    def test_rejected_winner_from_stripe_collision(self):
        coarse = np.zeros((4, 512), np.float16)
        logits = np.zeros_like(coarse)
        coarse[:, 17] = 8
        coarse[:, 145] = 7
        logits[0, 145] = 9
        logits[0, 17] = 8
        bases, winner = _screen_oracle(coarse, logits)
        self.assertIn(144, bases)
        self.assertEqual(winner[0], 145)
        coarse[:, 81] = 10
        bases, winner = _screen_oracle(coarse, logits)
        self.assertNotIn(144, bases)
        self.assertEqual(winner[0], 17)
        self.assertEqual(logits[0].argmax(), 145)
        with self.assertRaises(ValueError):
            _screen_oracle(coarse[:3], logits[:3])
