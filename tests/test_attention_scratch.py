#!/usr/bin/env python3
"""Attention scratch invariants: partial buffer is bounded by PartMaxTokens."""
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class AttentionScratchTest(unittest.TestCase):
    def test_partial_buffer_not_sized_by_full_capacity(self):
        model_hpp = (ROOT / "src/model.hpp").read_text(encoding="utf-8")
        qwen = (ROOT / "src/qwen4.cpp").read_text(encoding="utf-8")
        prefill = (ROOT / "src/prefill.cpp").read_text(encoding="utf-8")
        self.assertIn("PartMaxTokens = 1280", model_hpp)
        self.assertIn('region("part", uint64_t(PartMaxTokens) * c.heads * 258 * 4)', qwen)
        self.assertIn('region("part", uint64_t(PartMaxTokens) * c.heads * 258 * 4)', prefill)
        self.assertIn('region("part", uint64_t(c.heads) * 17u * 258 * 4)', qwen)
        self.assertIn("uint64_t(PartMaxTokens) * c.heads * 258", prefill)
        self.assertNotIn("partFa", qwen)
        self.assertNotIn("partVerify", qwen)
        # QSA verify needs T * heads * (T * (qsaTop/32) + 1) partials for T<=8, top<=512.
        self.assertLessEqual(8 * (8 * (512 // 32) + 1), 1280)

    def test_shader_qp_covers_full_query_and_probability_tiles(self):
        shaders = ("attn_dec_b.comp", "qwen4_qsa_attn_b.comp")
        for name in shaders:
            with self.subTest(shader=name):
                shader = (ROOT / "src/shaders" / name).read_text(encoding="utf-8")
                for declaration in (
                    "const uint G = 8u;", "const uint RS = 33u;",
                    "const uint NQ = BT * G;", "const uint NQT = (NQ + 15u) / 16u;",
                    "const uint PS = 3u;", "const uint PB = 16u * PS;",
                    "const uint QP_SZ = NQT * 16u * RS;",
                    "shared uvec4 QP[QP_SZ];",
                    "coopMatLoad(bq0, QP, qt * 16u * RS + d * 4u + 0u, RS,",
                    "coopMatLoad(bq1, QP, qt * 16u * RS + d * 4u + 2u, RS,",
                    "coopMatLoad(bp, QP, (qt * 8u + kb) * PB, PS,",
                    "QP[qIdx * RS + qc * 2u + 0u] = uvec4(0u);",
                    "QP[qIdx * RS + qc * 2u + 1u] = uvec4(0u);",
                ):
                    self.assertIn(declaration, shader)

                for bt in range(2, 9):
                    nqt = (bt * 8 + 15) // 16
                    qp_size = nqt * 16 * 33
                    # Full 16-column coopMatLoad, ending with 16 halves in two uvec4s.
                    coop_last = (nqt - 1) * 16 * 33 + 15 * 33 + 7 * 4 + 2 + 1
                    # The padded-row zeroing loop has qr0,qc <= 15 and writes two uvec4s.
                    zero_last = (nqt - 1) * 16 * 33 + 15 * 33 + 15 * 2 + 1
                    # Eight packed probability blocks per query tile (two uvec4 writes).
                    pb_last = (nqt * 8 - 1) * (16 * 3) + 15 * 3 + 1
                    self.assertLess(coop_last, qp_size)
                    self.assertLess(zero_last, qp_size)
                    self.assertLess(pb_last, qp_size)

                    # Old logical-row sizing drops the padded rows needed by coopMatLoad.
                    old_logical_size = max(bt * 8 * 33, nqt * 8 * 16 * 3)
                    self.assertEqual(coop_last >= old_logical_size, bt in (3, 5, 7))


if __name__ == "__main__":
    unittest.main()
