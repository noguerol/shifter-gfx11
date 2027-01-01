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
    _mb_decode_single = serve.Engine._mb_decode_single
    _mb_handoff_single_to_batch = serve.Engine._mb_handoff_single_to_batch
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
        self.take_pending_calls = 0
        self.batch_ids = []
        self.pending_tok = 700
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
        if op == "take_pending":
            self.take_pending_calls += 1
            tok = self.pending_tok
            self.pending_tok += 1
            return {"ok": True, "tok": tok, "pending": True}
        if op == "next":
            self.decode_calls += 1
            return {"tok": 200, "consumed": True}
        if op == "decode_batch":
            self.decode_calls += 1
            self.batch_ids = list(kw.get("ids", []))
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


class AlignmentTests(unittest.TestCase):
    def test_pins_in_scheduler(self):
        class EndOfRequest(Exception):
            pass

        prompt = list(range(514))
        for enabled, cached, expected in (("0", False, 511), ("1", False, 480),
                                          ("0", True, 511), ("1", True, 480)):
            with self.subTest(enabled=enabled, cached=cached):
                engine = SchedulingLoopEngine()
                engine._mb_reqs[1] = {
                    "id": 1, "slot": 0, "state": "prefill_init", "prompt": prompt,
                    "pos": 0, "cur": 0, "limit": 1, "emitted": 0, "sampling": {},
                    "q": queue.Queue(), "cancel": False, "sys_split": 511,
                }
                if cached:
                    engine.pinned = {i: {"tokens": prompt[:i]} for i in (480, 511)}
                calls = []
                original = engine.call

                def record(**kw):
                    calls.append(kw)
                    if kw["op"] == "release_idle_slots":
                        raise EndOfRequest()
                    if kw["op"] == "restore":
                        return {"ok": True, "pos": kw["slot"]}
                    return original(**kw)

                engine.call = record
                with mock.patch.dict(os.environ, {"HX_MB_ALIGN_GDN": enabled,
                                                  "HX_MB_PREFIX_SHARE": "1"}):
                    with self.assertRaises(EndOfRequest):
                        engine._mb_loop()
                restores = [c["slot"] for c in calls if c["op"] == "restore"]
                self.assertEqual(restores, [expected] if cached else [])
                feeds = [c["ids"] for c in calls if c["op"] == "feed"]
                if not cached:
                    self.assertEqual(feeds[0], prompt[:expected])
                    self.assertIn(prompt[:expected], [r["tokens"] for r in engine.pinned.values()])
                self.assertEqual(sum(feeds, []), prompt[expected:] if cached else prompt)

    def test_split_rounds_down_inside_real_pin_limits(self):
        self.assertEqual(serve.PIN_MIN_TOKENS, 256)
        self.assertEqual(serve.PIN_MAX_TOKENS, 32768)
        self.assertEqual(serve._mb_align_sys_split(300, 500), 288)
        self.assertEqual(serve._mb_align_sys_split(255, 500), 0)
        self.assertEqual(serve._mb_align_sys_split(32769, 40000), 0)
        self.assertEqual(serve._mb_align_sys_split(512, 514), 480)
        self.assertEqual(serve._mb_align_sys_split(512, 513), 0)
        self.assertEqual(serve._mb_align_sys_split(513, 620, 512), 0)
        # Rounding down must not extend an ineligible boundary into eligibility.
        self.assertEqual(serve._mb_align_sys_split(256, 258), 0)

    def test_snapshot_requires_alignment_and_two_prefill_tokens(self):
        self.assertTrue(serve._mb_snapshot_eligible(256, 300))
        self.assertFalse(serve._mb_snapshot_eligible(257, 300))
        self.assertFalse(serve._mb_snapshot_eligible(288, 290))
        self.assertFalse(serve._mb_snapshot_eligible(0, 300))

    def test_chunk_rounds_intermediate_down_and_keeps_budget(self):
        self.assertEqual(serve._mb_aligned_chunk_end(0, 70, 200), 64)
        self.assertEqual(serve._mb_aligned_chunk_end(32, 100, 200), 96)
        # Final prefill chunk is allowed to be short and must finish all prefill input.
        self.assertEqual(serve._mb_aligned_chunk_end(160, 199, 199), 199)
        self.assertLessEqual(serve._mb_aligned_chunk_end(0, 70, 200), 70)

    def test_chunk_avoids_single_token_tail_when_backoff_possible(self):
        # An aligned end at 192 with prefill_end 193 would leave one token.
        self.assertEqual(serve._mb_aligned_chunk_end(0, 192, 193), 160)
        # A short chunk cannot be backed off without stalling, so retain progress.
        self.assertEqual(serve._mb_aligned_chunk_end(0, 32, 33), 32)

    def test_no_stall_or_gap_in_prefill(self):
        for chunk in (128, 129, 255, 256, 511, 512):
            for target in range(1, 1500):
                pos = 0
                while pos < target:
                    end = serve._mb_aligned_chunk_end(pos, min(pos + chunk, target), target)
                    self.assertTrue(pos < end <= min(pos + chunk, target))
                    if end < target:
                        self.assertEqual(end % 32, 0)
                        self.assertGreater(target - end, 1)
                    pos = end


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



    def test_single_to_batch_handoff_emits_pending_token_as_unconsumed_cur(self):
        # next_spec consumes every emitted token and parks the next sample in
        # pendingTok. decode_batch expects cur to be unconsumed, so the handoff
        # must pull pendingTok out instead of re-feeding the previous token.
        e = SchedulingLoopEngine()
        e._mb_reqs = {
            1: {"id": 1, "slot": 0, "state": "decode", "cur": 200, "limit": 10,
                "emitted": 1, "sampling": {}, "q": queue.Queue(), "cancel": False,
                "began": True, "single_proto": True},
            2: {"id": 2, "slot": 1, "state": "decode", "cur": 5, "limit": 10,
                "emitted": 0, "sampling": {}, "q": queue.Queue(), "cancel": False,
                "began": False},
        }
        with mock.patch.dict(os.environ, {"HX_BATCH_SPEC": "0"}):
            e._mb_decode_once(list(e._mb_reqs.values()))
        self.assertEqual(e.take_pending_calls, 1)
        self.assertEqual(e.batch_ids, [700, 5])
        r1 = e._mb_reqs[1]
        self.assertEqual((r1["emitted"], r1["cur"]), (3, 200))
        self.assertFalse(r1["single_proto"])
        self.assertFalse(r1["began"])
        self.assertEqual(r1["q"].get_nowait(), ("tok", 700))
        self.assertEqual(r1["q"].get_nowait(), ("tok", 200))
        self.assertEqual(e._mb_reqs[2]["q"].get_nowait(), ("tok", 201))
        self.assertEqual(e._mb_reqs[2]["emitted"], 1)

    def test_handoff_stop_token_retires_before_batch(self):
        e = SchedulingLoopEngine()
        e.eos = {700}
        q1, q2 = queue.Queue(), queue.Queue()
        e._mb_reqs = {
            1: {"id": 1, "slot": 0, "state": "decode", "cur": 200, "limit": 10,
                "emitted": 1, "sampling": {}, "q": q1, "cancel": False,
                "began": True, "single_proto": True},
            2: {"id": 2, "slot": 1, "state": "decode", "cur": 5, "limit": 10,
                "emitted": 0, "sampling": {}, "q": q2, "cancel": False,
                "began": False},
        }
        with mock.patch.dict(os.environ, {"HX_BATCH_SPEC": "0"}):
            e._mb_decode_once(list(e._mb_reqs.values()))
        self.assertNotIn(1, e._mb_reqs)
        self.assertEqual(q1.get_nowait(), ("tok", 700))
        self.assertEqual(q1.get_nowait(), ("done", None))
        # Only one live decoder remains: it must use the safe batch->single path,
        # never decode_batch with a single slot.
        self.assertEqual(e.batch_ids, [])
        self.assertEqual(e.next_spec_calls, 1)
        self.assertEqual(q2.get_nowait(), ("tok", 200))

if __name__ == "__main__":
    unittest.main()
