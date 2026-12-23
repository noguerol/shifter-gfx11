#!/usr/bin/env python3
"""Regression tests for release-critical bugs and API contracts."""
import json
import os
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import serve  # noqa: E402


class TestReleaseContracts(unittest.TestCase):
    def test_hx_head_cascade_remains_disabled_in_release_docs(self):
        # HX_HEAD_CASCADE=1 caused hallucinated paths/XML during ablations.
        for rel in ("README.md", "docs/HF_MODEL_CARD.md", "hx/README.md"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            self.assertIn("HX_HEAD_CASCADE=0", text, rel)
        hx_readme = (ROOT / "hx/README.md").read_text()
        self.assertIn("HX_HEAD_CASCADE", hx_readme)
        self.assertIn("must stay `0`", hx_readme)

    def test_slots_route_contract(self):
        self.assertTrue(serve._is_slots_request("/slots"))
        self.assertTrue(serve._is_slots_request("/slots?fail_on_no_slot=1"))
        self.assertTrue(serve._is_slots_request("/slots/"))
        self.assertFalse(serve._is_slots_request("/api/v1/slots"))
        self.assertFalse(serve._is_slots_request("/slotsx"))

    def test_memory_guard_defaults_and_reserve(self):
        self.assertEqual(serve.MB_LONG_PROMPT_TOKENS, 32768)
        self.assertEqual(serve.MB_MAX_ACTIVE_TOKENS, 150000)
        self.assertEqual(serve.MB_OUTPUT_RESERVE, 8192)
        self.assertEqual(serve.MB_MIN_FREE_MIB, 1536)
        req = {"prompt": [1] * 30000, "pos": 0, "limit": 128, "emitted": 0}
        self.assertEqual(serve._mb_reserved_tokens(req), 30000 + 128)
        req = {"prompt": [1] * 30000, "pos": 0, "limit": 20000, "emitted": 0}
        self.assertEqual(serve._mb_reserved_tokens(req), 30000 + 8192)

    def test_exclusive_long_request_drains_mb_without_wiping_caches(self):
        class E:
            def __init__(self):
                self.lock = threading.RLock()
                self._mb_reqs = {}
                self.calls = []
            def call(self, **kw):
                self.calls.append(kw)
        e = E()
        with serve._exclusive_after_mb(e):
            self.assertTrue(e.lock.locked() or e.lock.acquire(False) is False)
        self.assertEqual(e.calls, [])
        self.assertFalse(e.lock.locked())
        # Once drained, lock is released on exception too.
        with self.assertRaises(RuntimeError):
            with serve._exclusive_after_mb(e):
                raise RuntimeError("boom")
        self.assertFalse(e.lock.locked())

    def test_adjacent_tool_calls_do_not_bleed_arguments(self):
        tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
            "a": {"type": "string"}, "b": {"type": "integer"}, "c": {"type": "boolean"},
            "d": {"type": "array"}, "e": {"type": "string"}}}}}]
        text = ("<tool_call>\n<function=f>\n<parameter=a>\n42\n</parameter>\n"
                "<parameter=b>\n7\n</parameter>\n<parameter=c>\ntrue\n</parameter>\n"
                "<parameter=d>\n[1,2]\n</parameter>\n<parameter=e>\ntrue\n</parameter>\n</function>\n</tool_call>\n"
                "<tool_call>\n<function=f>\n<parameter=b>\n9\n</parameter>\n</function>\n</tool_call>")
        content, calls = serve.parse_tool_calls(text, tools)
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 2)
        a0 = json.loads(calls[0]["function"]["arguments"])
        self.assertEqual(a0, {"a": "42", "b": 7, "c": True, "d": [1, 2], "e": "true"})
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"b": 9})

    def test_release_sources_keep_idle_slot_release_and_slot_stride(self):
        q = (ROOT / "src/qwen4.cpp").read_text(encoding="utf-8")
        s = (ROOT / "src/serve.cpp").read_text(encoding="utf-8")
        self.assertIn("release_idle_slots", q)
        self.assertIn("release_idle_slots", s)
        # Multi-slot iqr uses per-token stride (4*128*2 bytes in decode/verify paths).
        self.assertIn('uint64_t(b) * 4u * 128u * 2u', q)

    def test_mb_invalidates_single_slot_live_bookkeeping(self):
        # Multi-batch shares slot ids 0..3 with the single-slot live state.
        # After an mb step the next single-slot request must not reuse the
        # stale token list against another slot's KV/GDN state (found by the
        # long-session concurrency isolation test: ALPHA prompt got BETA output).
        s = (ROOT / "serve.py").read_text(encoding="utf-8")
        self.assertIn("Multi-batch uses the shared slot ids", s)
        self.assertIn("self.tokens = []\n                self.active = {}\n                self.live_owner = \"active\"", s)


if __name__ == "__main__":
    unittest.main()
