#!/usr/bin/env python3
"""Regression tests for multi-batch prefill/decode scheduling fairness."""
import os
import queue
import sys
import threading
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import serve  # noqa: E402


class BurstEngine:
    _mb_decode_burst = serve.Engine._mb_decode_burst

    def __init__(self):
        self._mb_cond = threading.Condition()
        self._mb_reqs = {1: {"state": "decode", "cancel": False}}
        self.calls = 0

    def _mb_decode_once(self, decoding):
        assert decoding
        self.calls += 1


class SchedulingLoopEngine:
    """Minimal Engine-shaped object running the real _mb_loop scheduler."""
    _mb_loop = serve.Engine._mb_loop
    _mb_decode_once = serve.Engine._mb_decode_once
    _mb_decode_burst = serve.Engine._mb_decode_burst
    _mb_retire = serve.Engine._mb_retire

    def __init__(self):
        self._mb_cond = threading.Condition()
        self._mb_reqs = {}
        self._mb_next_id = 0
        self._mb_free = [0, 1]
        self._mb_slot_cache = {}
        self._mb_chunk = 128
        self._mb_live_slot = 0
        self._mb_thread = None
        self.lock = threading.Lock()
        self.tokens = []
        self.active = {}
        self.live_owner = None
        self.fg_saved_tokens = None
        self.pinned = {}
        self.sessions = {}
        self.model_fp = "fp"
        self.spec_k = 4
        self.eos = {999}
        self.prefill_feeds = 0
        self.decode_calls = 0
        self.decode_before_prefill_done = False
        self.next_spec_calls = 0
        self.done_event = threading.Event()

    def ensure_active_live(self):
        pass

    def _mb_choose_free_slot(self, prompt):
        return self._mb_free.pop(0)

    def _slot_match_len(self, slot, prompt):
        return 0

    def _mb_cache_slot(self, slot):
        return slot

    def _mb_drop_cache(self, slot):
        pass

    def _mb_capture_parked(self, slot, prompt):
        pass

    def _prepare_long_prompt_memory(self, *a, **kw):
        pass

    def _choose_pin_slot(self):
        return 0

    def _save_pin_to_disk(self, *a, **kw):
        pass

    def _memory_ok_for(self, *a, **kw):
        return True

    def _snapshot_cost(self, n):
        return n * 7040

    def call(self, **kw):
        op = kw.get("op")
        if op == "select_slot":
            return {"slot": kw.get("slot", 0)}
        if op == "feed":
            ids = kw.get("ids", [])
            if len(ids) > 1:
                self.prefill_feeds += 1
            return {"ok": True}
        if op == "begin":
            return {"ok": True}
        if op == "next_spec":
            self.next_spec_calls += 1
            self.decode_calls += 1
            # If this is called while the long request still has prefill chunks left,
            # the single decoder is making progress during the other request's prefill.
            if self.prefill_feeds < 4:
                self.decode_before_prefill_done = True
            return {"toks": [200], "consumed": [True], "accepted": 1, "drafted": 1, "pos": 1}
        if op == "next":
            self.decode_calls += 1
            return {"tok": 200, "consumed": True}
        if op == "decode_batch":
            self.decode_calls += 1
            return {"ok": True, "toks": [200 + i for i in range(len(kw.get("slots", [])))]}
        if op == "decode_batch_spec":
            self.decode_calls += 1
            return {"ok": True, "toks": [[200] for _ in kw.get("slots", [])]}
        if op == "decode_batch_spec_k":
            self.decode_calls += 1
            return {"ok": True, "toks": [[200] for _ in kw.get("slots", [])]}
        if op == "release_idle_slots":
            return {"ok": True}
        if op in ("reset", "restore", "snapshot", "free_snapshot"):
            return {"ok": True}
        return {"ok": True}


class MBSchedulerTest(unittest.TestCase):
    def test_decode_burst_runs_multiple_rounds_for_time_budget(self):
        e = BurstEngine()
        times = iter([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        with mock.patch("serve.time.perf_counter", side_effect=lambda: next(times)):
            rounds = e._mb_decode_burst([{"slot": 0}], 0.25)
        self.assertEqual(rounds, 3)
        self.assertEqual(e.calls, 3)

    def test_single_decoder_progresses_while_other_request_prefills(self):
        # Old scheduler skipped the single-decoder branch whenever `prefilling` was
        # non-empty, so the decoder got 0 tokens for the whole 8x128-token prefill.
        e = SchedulingLoopEngine()
        q_long, q_dec = queue.Queue(), queue.Queue()
        with e._mb_cond:
            e._mb_reqs[1] = {
                "id": 1, "slot": 0, "state": "prefill", "prompt": list(range(1024)),
                "pos": 0, "cur": 0, "limit": 1, "emitted": 0, "sampling": {},
                "q": q_long, "cancel": False, "sys_split": 0, "pin_done": True,
                "history": [], "began": True,
            }
            e._mb_reqs[2] = {
                "id": 2, "slot": 1, "state": "decode", "prompt": [1], "pos": 1,
                "cur": 5, "limit": 3, "emitted": 0, "sampling": {},
                "q": q_dec, "cancel": False, "sys_split": 0, "pin_done": True,
                "history": [1, 2, 3, 4, 5], "began": True,
            }
        with mock.patch.dict(os.environ, {"HX_MB_DYNAMIC_CHUNK": "1", "HX_BATCH_SPEC": "0"}):
            th = threading.Thread(target=e._mb_loop, daemon=True)
            th.start()
            toks = []
            deadline = time.time() + 3.0
            while len(toks) < 3 and time.time() < deadline:
                try:
                    kind, val = q_dec.get(timeout=0.2)
                except queue.Empty:
                    continue
                if kind == "tok":
                    toks.append(val)
                elif kind == "done":
                    break
            with e._mb_cond:
                if 1 in e._mb_reqs:
                    e._mb_reqs[1]["cancel"] = True
                e._mb_cond.notify_all()
        self.assertEqual(len(toks), 3, toks)
        self.assertTrue(e.decode_before_prefill_done,
                        f"decoder only ran after prefill completed (feeds={e.prefill_feeds}, decode_calls={e.decode_calls})")

    def test_multi_decoder_gets_burst_between_prefill_chunks(self):
        e = SchedulingLoopEngine()
        qs = [queue.Queue() for _ in range(3)]
        with e._mb_cond:
            e._mb_reqs[1] = {
                "id": 1, "slot": 0, "state": "prefill", "prompt": list(range(1024)),
                "pos": 0, "cur": 0, "limit": 1, "emitted": 0, "sampling": {},
                "q": qs[0], "cancel": False, "sys_split": 0, "pin_done": True,
                "history": [], "began": True,
            }
            for i in (1, 2):
                e._mb_reqs[1 + i] = {
                    "id": 1 + i, "slot": i, "state": "decode", "prompt": [1], "pos": 1,
                    "cur": 5, "limit": 4, "emitted": 0, "sampling": {},
                    "q": qs[i], "cancel": False, "sys_split": 0, "pin_done": True,
                    "history": [1, 2, 3, 4, 5], "began": True,
                }
        with mock.patch.dict(os.environ, {"HX_MB_DYNAMIC_CHUNK": "1", "HX_BATCH_SPEC": "0"}):
            th = threading.Thread(target=e._mb_loop, daemon=True)
            th.start()
            got = [0, 0]
            deadline = time.time() + 3.0
            while getattr(th, "is_alive")() and time.time() < deadline:
                for i in (0, 1):
                    while True:
                        try:
                            kind, _ = qs[1 + i].get_nowait()
                        except queue.Empty:
                            break
                        if kind == "tok":
                            got[i] += 1
                if all(g >= 4 for g in got):
                    break
                time.sleep(0.01)
            with e._mb_cond:
                if 1 in e._mb_reqs:
                    e._mb_reqs[1]["cancel"] = True
                e._mb_cond.notify_all()
        self.assertTrue(all(g >= 4 for g in got), got)
        self.assertGreaterEqual(e.decode_calls, 4)


if __name__ == "__main__":
    unittest.main()
