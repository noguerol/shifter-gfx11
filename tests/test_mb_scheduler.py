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
        self._mb_solo_cap = 0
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
        self._mb_fuse_last = False
        self.eos = {999}
        self.prefill_feeds = 0
        self.decode_calls = 0
        self.decode_before_prefill_done = False
        self.next_spec_calls = 0
        self.take_pending_calls = 0
        self.batch_ids = []
        self.pending_tok = 700
        self.done_event = threading.Event()
        self.op_order = []
        self.begin_reply = {"ok": True}
        self.next_reply = {"tok": 200, "consumed": True}
        self.calls = []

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
        self.op_order.append(kw.get("op"))
        self.calls.append(dict(kw))
        op = kw.get("op")
        if op == "select_slot":
            return {"slot": kw.get("slot", 0)}
        if op == "feed":
            ids = kw.get("ids", [])
            if len(ids) > 1:
                self.prefill_feeds += 1
            return {"ok": True}
        if op == "begin":
            self.begin_kwargs = dict(kw)
            return self.begin_reply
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
            return {"ok": True, "tok": tok, "pending": True, "batch_seen_saved": kw.get("save_batch_seen", False)}
        if op == "next":
            self.decode_calls += 1
            return self.next_reply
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

    def test_restore_head_guard(self):
        for skip, keep, expected in (("1", False, False), ("0", False, True), ("1", True, True)):
            engine = SchedulingLoopEngine()
            engine._mb_reqs[1] = dict(id=1, slot=0, state="prefill", prompt=list(range(514)),
                                      pos=480, cur=0, limit=1, emitted=0, sampling={},
                                      q=queue.Queue(), cancel=False, sys_split=511)
            calls = []
            original = engine.call
            def record(**kw):
                if kw["op"] == "release_idle_slots":
                    raise StopIteration()
                if kw["op"] == "feed":
                    calls.append((kw["ids"], kw.get("need_logits", True)))
                return original(**kw)
            engine.call = record
            with mock.patch.object(serve, "MB_KEEP_SLOTS", keep), mock.patch.dict(
                    os.environ, {"HX_MB_ALIGN_GDN": "1", "HX_MB_SKIP_RESTORE_HEAD": skip}):
                with self.assertRaises(StopIteration):
                    engine._mb_loop()
            self.assertEqual(calls, [(list(range(480, 513)), expected), ([513], True)])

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
    def test_short_prefill_remaining_work_and_fairness(self):
        first = {"prompt": range(1000), "pos": 900}
        second = {"prompt": range(100), "pos": 0}
        with mock.patch.object(serve, "MB_SHORT_PREFILL", True):
            self.assertIs(serve._mb_pick_prefill([first, second]), first)
            second["pos"] = 1
            for _ in range(8):
                self.assertIs(serve._mb_pick_prefill([first, second]), second)
            self.assertIs(serve._mb_pick_prefill([first, second]), first)
            self.assertIs(serve._mb_pick_prefill([first, second]), second)
        with mock.patch.object(serve, "MB_SHORT_PREFILL", False):
            self.assertIs(serve._mb_pick_prefill([first, second]), first)

    def test_arrival_during_first_feed(self):
        # Run two scheduler iterations synchronously. Stop at the second
        # feed, before any decoder or other thread is needed.
        class StopLoop(BaseException):
            pass

        for enabled, expected in ((True, [(1, 128), (2, 15)]),
                                  (False, [(1, 511), (2, 15)])):
            with self.subTest(enabled=enabled), mock.patch.object(
                    serve, "MB_SHORT_PREFILL", enabled), mock.patch.object(
                    serve, "_mem_available_mib", return_value=16384):
                e = SchedulingLoopEngine()
                e.ensure_active_live = mock.Mock(side_effect=[None, None, StopLoop()])

                def request(i, length):
                    return dict(id=i, prompt=[i] * length, pos=0, slot=None,
                                state="queued", limit=1, cancel=False, q=queue.Queue())

                e._mb_reqs[1] = request(1, 512)
                feeds = []
                real_call = e.call

                def call(**kw):
                    if kw["op"] == "feed":
                        feeds.append((kw["ids"][0], len(kw["ids"])))
                        if len(feeds) == 2:
                            raise StopLoop()
                        e._mb_reqs[2] = request(2, 16)
                    return real_call(**kw)

                e.call = call
                e._mb_decode_burst = lambda *args: None
                with self.assertRaises(StopLoop):
                    e._mb_loop()
                self.assertEqual(feeds, expected)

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

    def test_intermediate_feed_can_skip_logits_except_at_snapshot(self):
        # A decoder keeps prefill chunked. Stop after the prefill changes
        # state, before consuming any tokens through the batch decoder.
        e = SchedulingLoopEngine()
        r = dict(id=1, slot=0, state="prefill", prompt=list(range(400)),
                 pos=0, cancel=False, sys_split=256, q=queue.Queue())
        e._mb_reqs[1] = r
        e._mb_reqs[2] = dict(id=2, slot=1, state="decode", cancel=False)
        feeds = []
        real_call = e.call

        def call(**kw):
            if kw["op"] == "feed":
                feeds.append((len(kw["ids"]), kw["need_logits"]))
            return real_call(**kw)

        e.call = call
        e.ensure_active_live = mock.Mock(side_effect=[None] * 4 + [StopIteration])
        e._mb_decode_burst = mock.Mock(side_effect=[None] * 3 + [StopIteration])
        with mock.patch.dict(os.environ, {"HX_MB_PREFIX_SHARE": "1"}):
            with self.assertRaises(StopIteration):
                e._mb_loop()
        self.assertEqual(feeds, [(128, False), (128, True), (128, False), (15, True)])
        self.assertEqual(r["cur"], 399)
        self.assertEqual(r["state"], "decode")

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



    def test_solo_bound_counts_only_fresh_prefill(self):
        req = dict(prefill_start=2048, pos=3071)
        self.assertEqual(serve._mb_solo_chunk(req, 512, 1024, True), 512)
        req["pos"] += 1
        self.assertEqual(serve._mb_solo_chunk(req, 512, 1024, True), 1024)
        self.assertEqual(serve._mb_solo_chunk(req, 512, 1024, False), 512)
        self.assertEqual(serve._mb_solo_chunk(req, 256, 1024, True), 512)
        self.assertEqual(serve._mb_solo_chunk(req, 512, 768, True), 768)
        self.assertEqual(serve._mb_solo_chunk(req, 512, 128, True), 512)

    def test_solo_growth_stops_for_another_waiter(self):
        e = SchedulingLoopEngine()
        e._mb_solo_cap = 256
        e._mb_free = []
        e._mb_reqs[1] = dict(id=1, slot=0, state="prefill", prompt=range(2048),
                             pos=0, cancel=False, q=queue.Queue())
        feeds = []
        real_call = e.call

        def call(**kw):
            if kw["op"] == "feed":
                feeds.append(len(kw["ids"]))
                if len(feeds) == 3:
                    e._mb_reqs[2] = dict(slot=None, state="queued", prompt=range(12), cancel=False)
            return real_call(**kw)

        e.call = call
        e.ensure_active_live = mock.Mock(side_effect=[None] * 4 + [StopIteration])
        with self.assertRaises(StopIteration):
            e._mb_loop()
        self.assertEqual(feeds, [128, 128, 256, 128])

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
        self.assertIn({"op": "take_pending", "save_batch_seen": True}, e.calls)
        self.assertEqual(e.batch_ids, [700, 5])
        r1 = e._mb_reqs[1]
        self.assertEqual((r1["emitted"], r1["cur"]), (3, 200))
        self.assertFalse(r1["single_proto"])
        self.assertFalse(r1["began"])
        batch_call = next(c for c in e.calls if c.get("op") == "decode_batch")
        self.assertEqual([item["reset_seen"] for item in batch_call["sampling"]],
                         [False, True])
        self.assertEqual(r1["q"].get_nowait(), ("tok", 700))
        self.assertEqual(r1["q"].get_nowait(), ("tok", 200))
        self.assertEqual(e._mb_reqs[2]["q"].get_nowait(), ("tok", 201))
        self.assertEqual(e._mb_reqs[2]["emitted"], 1)

    def test_begin_resumes_seen_only_for_emitted_request(self):
        e = SchedulingLoopEngine()
        base = {"id": 4, "slot": 0, "state": "decode", "cur": 5, "limit": 5,
                "sampling": {}, "q": queue.Queue(), "cancel": False}
        e._mb_decode_single(dict(base, emitted=0, began=False))
        e._mb_decode_single(dict(base, emitted=2, began=False))
        begins = [c for c in e.calls if c.get("op") == "begin"]
        self.assertEqual([c["resume_batch_seen"] for c in begins], [False, True])

    def test_handoff_falls_back_to_reset_for_old_worker(self):
        e = SchedulingLoopEngine()
        original_call = e.call
        def old_worker_call(**kw):
            msg = original_call(**kw)
            if kw.get("op") == "take_pending":
                msg.pop("batch_seen_saved", None)
            return msg
        e.call = old_worker_call
        r = {"id": 1, "slot": 0, "state": "decode", "cur": 200, "limit": 10,
             "emitted": 1, "sampling": {}, "q": queue.Queue(), "cancel": False,
             "began": True, "single_proto": True}
        e._mb_handoff_single_to_batch(r)
        self.assertTrue(r["mb_seen_reset"])
        self.assertIn({"op": "take_pending", "save_batch_seen": True}, e.calls)

    def test_short_prompt_single_feed(self):
        # Run through the first token. Never feed cur a second time.
        for enabled, expected in ((True, [16]), (False, [15, 1])):
            with self.subTest(enabled=enabled):
                e = SchedulingLoopEngine()
                e._mb_fuse_last = enabled
                r = dict(id=1, slot=0, state="prefill", prompt=list(range(16)),
                         pos=0, cancel=False, q=queue.Queue(), limit=2, emitted=0,
                         sampling={"temperature": 0.0})
                e._mb_reqs[1] = r
                e.ensure_active_live = mock.Mock(side_effect=[None, StopIteration])
                e._mb_decode_burst = lambda decoding, budget: e._mb_decode_once(decoding)
                e.call = mock.Mock(wraps=e.call)
                with self.assertRaises(StopIteration):
                    e._mb_loop()
                calls = [c.kwargs for c in e.call.call_args_list]
                self.assertEqual([len(c["ids"]) for c in calls if c["op"] == "feed"], expected)
                self.assertEqual(sum(c["op"] == "begin" for c in calls), 1)
                self.assertEqual(r["emitted"], 1)
                self.assertEqual(r["q"].get_nowait(), ("tok", 200))

    def test_short_prompt_keeps_batch_and_snapshot_boundaries(self):
        for length, pos, split, decoder, expected in (
                (64, 10, 0, False, 53), (64, 0, 0, True, 63),
                (300, 0, 256, False, 256), (1, 0, 0, False, 0)):
            with self.subTest(length=length, pos=pos, split=split, decoder=decoder):
                e = SchedulingLoopEngine()
                e._mb_chunk = 512
                e._mb_fuse_last = True
                e._mb_reqs[1] = dict(id=1, slot=0, state="prefill", prompt=list(range(length)),
                                     pos=pos, cancel=False, q=queue.Queue(), sys_split=split,
                                     sampling={})
                if decoder:
                    e._mb_reqs[2] = dict(id=2, slot=1, state="decode", cancel=False)
                e.ensure_active_live = mock.Mock(side_effect=[None, StopIteration])
                e._mb_decode_burst = mock.Mock(side_effect=StopIteration)
                e.call = mock.Mock(wraps=e.call)
                with mock.patch.dict(os.environ, {"HX_MB_PREFIX_SHARE": "1"}):
                    with self.assertRaises(StopIteration):
                        e._mb_loop()
                calls = [c.kwargs for c in e.call.call_args_list]
                self.assertEqual(sum(len(c["ids"]) for c in calls if c["op"] == "feed"), expected)
                self.assertFalse(any(c["op"] == "begin" for c in calls))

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


@mock.patch.multiple(serve, MB_SHORT_WITH_LONG=True, MULTI_BATCH_LONG=True,
                     MB_MAX_ACTIVE_TOKENS=150000, MB_LONG_PROMPT_TOKENS=32768,
                     MB_MIN_FREE_MIB=1536)
class ShortAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.short = dict(prompt=range(8192), limit=4096)
        self.long = dict(prompt=range(80000), limit=7712)

    def test_exact_budget_and_full_output_accounting(self):
        check = serve._mb_can_admit_short
        self.assertTrue(check(self.short, [self.long], 4096))
        self.long.update(limit=7713, emitted=7700)
        self.assertFalse(check(self.short, [self.long], 4096))
        self.long.update(limit=7712, pos=80001)
        self.assertFalse(check(self.short, [self.long], 4096))

    def test_mixed_limits(self):
        check = serve._mb_can_admit_short
        self.long["limit"] = 1
        for avail in (None, 4095):
            self.assertFalse(check(self.short, [self.long], avail))
        for change in (dict(prompt=range(8193)), dict(limit=4097)):
            self.assertFalse(check(dict(self.short, **change), [self.long], 4096))
        extra = dict(prompt=range(10), limit=10)
        self.assertFalse(check(self.short, [self.long, extra], 4096))

    def test_configuration(self):
        for key, value in (("MB_SHORT_WITH_LONG", False), ("MULTI_BATCH_LONG", False),
                           ("MB_MAX_ACTIVE_TOKENS", 99999), ("MB_MIN_FREE_MIB", 4097)):
            with self.subTest(key=key), mock.patch.object(serve, key, value):
                self.assertFalse(serve._mb_can_admit_short(self.short, [self.long], 4096))

    def test_short_only_keeps_existing_policy(self):
        check = serve._mb_can_admit_short
        self.assertTrue(check(self.short, [self.short], None))
        self.assertTrue(check(self.short, [], 1536))
        self.assertFalse(check(self.short, [], 1535))
        with mock.patch.object(serve, "MB_MAX_ACTIVE_TOKENS", 12287):
            self.assertFalse(check(self.short, [], None))

    def test_scheduler_admits_only_one_short_request(self):
        e = SchedulingLoopEngine()
        e._mb_free = [1, 2]
        e._mb_reqs = {1: dict(self.long, slot=0, cancel=False),
                      2: dict(self.short, slot=None, cancel=False),
                      3: dict(prompt=range(8), limit=8, slot=None, cancel=False)}
        e._mb_reqs[1]["limit"] = 1
        e.ensure_active_live = mock.Mock(side_effect=StopIteration)
        with mock.patch.object(serve, "_mem_available_mib", return_value=4096):
            with self.assertRaises(StopIteration):
                e._mb_loop()
        self.assertEqual(e._mb_reqs[2]["slot"], 1)
        self.assertIsNone(e._mb_reqs[3]["slot"])


class EarlyFirstTests(unittest.TestCase):
    def test_early_first_is_queued_before_next_without_duplicate_including_zero(self):
        e = SchedulingLoopEngine()
        e.spec_k = 0
        e.begin_reply = {"ok": True, "first_tok": 0}
        e.next_reply = {"tok": 0, "consumed": True}
        e._mb_retire = lambda r: self.fail("unexpected retirement")
        r = {"id": 1, "slot": 0, "cur": 1, "limit": 4, "emitted": 0,
             "sampling": {}, "began": False, "q": queue.Queue()}
        with mock.patch.dict(os.environ, {"HX_MB_EARLY_FIRST": "1"}):
            e._mb_decode_single(r)
        self.assertEqual(e.op_order[:4], ["select_slot", "feed", "begin", "next"])
        self.assertTrue(e.begin_kwargs["early_first"])
        self.assertEqual(r["q"].get_nowait(), ("tok", 0))
        self.assertTrue(r["q"].empty())
        self.assertEqual(r["emitted"], 1)

    def test_early_first_limit_eos_malformed_and_resume(self):
        for tok, limit, consumed in ((0, 1, True), (999, 4, False)):
            e = SchedulingLoopEngine()
            e.spec_k = 0
            e.begin_reply = {"ok": True, "first_tok": tok}
            e.next_reply = {"tok": tok, "consumed": consumed}
            retired = []
            e._mb_retire = lambda r: retired.append(r)
            r = {"id": 1, "slot": 0, "cur": 1, "limit": limit, "emitted": 0,
                 "sampling": {}, "began": False, "q": queue.Queue()}
            with mock.patch.dict(os.environ, {"HX_MB_EARLY_FIRST": "1"}):
                e._mb_decode_single(r)
            self.assertEqual(len(retired), 1)
            self.assertEqual(r["emitted"], 1)
            self.assertEqual(r["q"].get_nowait(), ("tok", tok))
            self.assertTrue(r["q"].empty())

        e = SchedulingLoopEngine()
        e.begin_reply = {"ok": True, "first_tok": "bad"}
        r = {"id": 1, "slot": 0, "cur": 1, "limit": 4, "emitted": 0,
             "sampling": {}, "began": False, "q": queue.Queue()}
        with mock.patch.dict(os.environ, {"HX_MB_EARLY_FIRST": "1"}):
            e._mb_decode_single(r)
        self.assertEqual(r["q"].get_nowait()[0], "err")

        e = SchedulingLoopEngine()
        e.spec_k = 0
        r = {"id": 1, "slot": 0, "cur": 1, "limit": 4, "emitted": 1,
             "sampling": {}, "began": True, "q": queue.Queue()}
        e._mb_decode_single(r)
        self.assertNotIn("begin", e.op_order)
        self.assertEqual(r["q"].get_nowait(), ("tok", 200))

    def test_early_first_mismatch_errors_and_old_worker_and_flag_off(self):
        e = SchedulingLoopEngine()
        e.spec_k = 0
        e.begin_reply = {"ok": True, "first_tok": 7}
        e.next_reply = {"tok": 8, "consumed": True}
        r = {"id": 1, "slot": 0, "cur": 1, "limit": 4, "emitted": 0,
             "sampling": {}, "began": False, "q": queue.Queue()}
        with mock.patch.dict(os.environ, {"HX_MB_EARLY_FIRST": "1"}):
            e._mb_decode_single(r)
        self.assertEqual(r["q"].get_nowait(), ("tok", 7))
        self.assertEqual(r["q"].get_nowait()[0], "err")

        e = SchedulingLoopEngine()
        e.spec_k = 0
        e.begin_reply = {"ok": True}
        r = {"id": 1, "slot": 0, "cur": 1, "limit": 4, "emitted": 0,
             "sampling": {}, "began": False, "q": queue.Queue()}
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HX_MB_EARLY_FIRST", None)
            e._mb_decode_single(r)
        self.assertNotIn("early_first", e.begin_kwargs)
        self.assertEqual(r["q"].get_nowait(), ("tok", 200))



    def test_spec_confirmation_and_fallback(self):
        for first, tokens, emitted in ((200, [200, 201], 0), (200, [], 0),
                                       (None, [200], 0), (None, [200], 1)):
            with self.subTest(first=first, tokens=tokens, emitted=emitted):
                e = SchedulingLoopEngine()
                r = dict(id=1, slot=0, cur=5, limit=4, emitted=emitted, sampling={}, q=queue.Queue())
                if first is not None:
                    e.begin_reply["first_tok"] = first
                original = e.call
                def call(**kw):
                    if kw["op"] == "next_spec":
                        self.assertEqual(list(r["q"].queue), [] if first is None else [("tok", first)])
                        return {"toks": tokens, "consumed": [True] * len(tokens)}
                    return original(**kw)
                e.call = call
                with mock.patch.dict(os.environ, {"HX_MB_EARLY_FIRST": "1"}):
                    e._mb_decode_single(r)
                self.assertEqual(e.begin_kwargs.get("early_first", False), emitted == 0)
                if tokens:
                    self.assertEqual(list(r["q"].queue), [("tok", t) for t in tokens])
                    self.assertEqual(r["emitted"], emitted + len(tokens))
                    self.assertTrue(r["single_proto"])
                else:
                    self.assertEqual([k for k, _ in r["q"].queue], ["tok", "err"])


if __name__ == "__main__":
    unittest.main()
