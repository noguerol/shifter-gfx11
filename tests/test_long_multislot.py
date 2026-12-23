#!/usr/bin/env python3
"""Long multi-batch admission invariants."""
import os
import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class LongMultiBatchTest(unittest.TestCase):
    def test_long_multibatch_wiring(self):
        s = (ROOT / "serve.py").read_text(encoding="utf-8")
        self.assertIn('HX_MULTI_BATCH_LONG", "1"', s)
        self.assertIn("not long_prompt or MULTI_BATCH_LONG", s)
        self.assertIn("or (long_prompt and MULTI_BATCH_LONG)", s)
        self.assertIn("can_start = True if MULTI_BATCH_LONG else not active_now", s)
        self.assertIn("_prepare_long_prompt_memory(", s)
        self.assertIn("release_slots=(len(active) == 1)", s)
        self.assertIn("cache: mb resumed prefix@", s)
        self.assertIn("_mb_capture_parked(pr[\"slot\"], pr[\"prompt\"])", s)
        self.assertIn("MB_KEEP_SLOTS", s)
        self.assertIn("SESSION_MAX_TOKENS", s)
        self.assertIn("def notify_engine_idle", s)
        self.assertIn('getattr(m, "notify_engine_idle"', s)


if __name__ == "__main__":
    unittest.main()
