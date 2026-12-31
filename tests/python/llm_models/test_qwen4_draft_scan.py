# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check stored-row scan bounds before exporting the U2 draft graph."""

import contextlib
import io
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch


class DraftScanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[3] / "cann_local_lm/models/qwen4"
        cls.build = runpy.run_path(str(root / "build_qwen4_single_omc.py"))

    def test_scan_preserves_shortlist_indices(self):
        ids = [*range(16384), *range(94208, 126976), *range(247808, 248320)]
        bounds = self.build["draft_scan_bounds"]
        for prefix in (12288, 16384, 24576):
            first, tail = bounds(prefix, ids, 248320)
            self.assertEqual((first, tail), (prefix, 49152))
            self.assertEqual(ids[tail:], list(range(247808, 248320)))
        self.assertRaises(ValueError, bounds, 16385, ids, 248320)
        self.assertRaises(ValueError, bounds, 12287, ids, 248320)
        self.assertRaises(ValueError, bounds, 16384, ids, 249344)
        self.assertRaises(ValueError, bounds, 16384, ids[:-1], 248320)
        ids[0], ids[1] = ids[1], ids[0]
        self.assertRaises(ValueError, bounds, 16384, ids, 248320)

    def test_bilingual_ranges(self):
        ids = [*range(16384), *range(94208, 126976), *range(247808, 248320)]
        ranges = self.build["draft_scan_ranges"]
        p, a, b, t = ranges(None, ids, 248320, cjk=True)
        self.assertEqual((p, a, b, t), (26624, 38912, 40960, 49152))
        self.assertEqual(ids[a:b], list(range(116736, 118784)))
        self.assertEqual(p + b - a + len(ids) - t, 29184)
        self.assertEqual(ranges(12288, ids, 248320), (12288, 0, 0, 49152))
        self.assertEqual(ranges(16384, ids, 248320), (16384, 0, 0, 49152))
        self.assertRaises(ValueError, ranges, 16384, ids, 248320, cjk=True)
        self.assertRaises(ValueError, ranges, None, ids[:-1], 248320, cjk=True)
        self.assertRaises(ValueError, ranges, None, ids, 248320)

    def test_incompatible_build_flags(self):
        common = [
            "build",
            "--checkpoint",
            "missing",
            "--experts-root",
            "missing",
            "--providers",
            "missing",
            "--compiler",
            "missing",
            "--cann-env",
            "missing",
            "--output",
            "unused",
            "--draft-scan-prefix",
            "16384",
        ]
        for flags in (
            [],
            ["--u2-14g"],
            ["--u2-14g", "--build-draft-s3", "--skip-draft"],
            ["--u2-14g", "--build-draft-s3", "--use-draft-head-screen"],
        ):
            for prefix in ("12288", "16384", "24576"):
                argv = common[:-1] + [prefix] + flags
                with (
                    self.subTest(prefix=prefix, flags=flags),
                    patch.object(sys, "argv", argv),
                ):
                    err = io.StringIO()
                    with (
                        contextlib.redirect_stderr(err),
                        self.assertRaises(SystemExit) as exc,
                    ):
                        self.build["main"]()
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn("--draft-scan-prefix requires", err.getvalue())
        for args in (common[:-2], common):
            with patch.object(sys, "argv", args + ["--draft-scan-cjk"]):
                err = io.StringIO()
                with (
                    contextlib.redirect_stderr(err),
                    self.assertRaises(SystemExit) as exc,
                ):
                    self.build["main"]()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("--draft-scan-cjk", err.getvalue())


if __name__ == "__main__":
    unittest.main()
