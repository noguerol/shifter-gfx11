#!/usr/bin/env python3
"""Unit tests for shared sparse KV/QSA block accounting (P2-2/P2-3)."""
import unittest
from pathlib import Path


class BlockSim:
    """Reference model of full-block refs + private partial tail copy."""
    B = 4096

    def __init__(self):
        self.refs = {}
        self.next_id = 1

    def alloc(self):
        i = self.next_id
        self.next_id += 1
        self.refs[i] = 1
        return i

    def retain(self, i):
        self.refs[i] += 1

    def release(self, i):
        self.refs[i] -= 1
        if self.refs[i] == 0:
            del self.refs[i]

    def snapshot(self, table, pos):
        full, rem = divmod(pos, self.B)
        blocks = table[:full]
        for b in blocks:
            self.retain(b)
        # partial rows go to dense snapshot storage, not a shared block
        return {"blocks": blocks, "partial": rem, "pos": pos}

    def restore(self, snap, table):
        for b in table:
            self.release(b)
        full = len(snap["blocks"])
        new = list(snap["blocks"])
        for b in new:
            self.retain(b)
        if snap["partial"]:
            new.append(self.alloc())  # private partial block copy
        return new


class TestKvBlocks(unittest.TestCase):
    def test_full_blocks_shared_partial_private(self):
        s = BlockSim()
        live = [s.alloc() for _ in range(3)]  # 8200 tokens -> 3 blocks
        snap = s.snapshot(live, 8200)
        self.assertEqual(len(snap["blocks"]), 2)
        self.assertEqual(snap["partial"], 8)
        self.assertEqual(sorted(s.refs.values()), [1, 2, 2])
        # reset live releases its refs; shared blocks stay via snapshot
        for b in live:
            s.release(b)
        self.assertEqual(len(s.refs), 2)
        # two slots restore snapshot: two shared + independent partial blocks
        a = s.restore(snap, [])
        b = s.restore(snap, [])
        self.assertEqual(len(a), 3)
        self.assertEqual(len(b), 3)
        self.assertEqual(len(s.refs), 4)  # 2 shared + 2 partial
        for i in snap["blocks"]:
            self.assertEqual(s.refs[i], 3)  # snapshot + two slots

    def test_disable_flag_and_wiring(self):
        root = Path(__file__).resolve().parents[1]
        vk_h = (root / "src/vk.hpp").read_text()
        vk_c = (root / "src/vk.cpp").read_text()
        mh = (root / "src/model.hpp").read_text()
        mc = (root / "src/model.cpp").read_text()
        q4 = (root / "src/qwen4.cpp").read_text()
        for s in ("alloc_sparse_block", "retain_sparse_block", "release_sparse_block",
                  "bind_sparse_block", "unbind_sparse_block"):
            self.assertIn(s, vk_h)
            self.assertIn(s, vk_c)
        self.assertIn("KvBlockTokens = 4096", mh)
        self.assertIn("blockSnapshot", mh)
        self.assertIn("useKvBlocks_", mc)
        self.assertIn("HX_KV_BLOCKS", q4)
        # Snapshot restore must rebind shared blocks and copy only partial rows.
        self.assertIn("qsa snapshot restore", mc)
        self.assertIn("kv restore partial", mc)
        self.assertIn("snapshot kv partial", mc)
        self.assertIn("SHFTKVK2", mc.replace("', '", ""))
        self.assertIn("save_block_snapshot", mc)
        self.assertIn("load_block_snapshot", mc)
        self.assertIn("shared_prefix_bytes", (root / "src/serve.cpp").read_text())


if __name__ == "__main__":
    unittest.main()
