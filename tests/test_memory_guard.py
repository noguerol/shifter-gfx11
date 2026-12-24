#!/usr/bin/env python3
"""GPU memory admission/accounting and long-context snapshot policy tests."""
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import serve  # noqa: E402

MIB = 1024 * 1024
GIB = 1024 * MIB


def mem(**over):
    base = {
        "budget_query": True,
        "allocated_bytes": int(15.76 * GIB),
        "allocated_device_bytes": int(15.64 * GIB),
        "allocated_host_bytes": int(0.12 * GIB),
        "device_local_bytes": int(20.67 * GIB),
        "device_local_budget": int(20.67 * GIB),
        "device_local_usage": int(15.79 * GIB),
        "host_bytes": int(10.33 * GIB),
        "host_budget": int(10.33 * GIB),
        "host_usage": int(0.12 * GIB),
        "kv_qsa_committed_bytes": 0,
        "snapshot_bytes": 0,
        "snapshot_bytes_per_token": 9856,
        "snapshot_state_bytes": 66158592,
        "capacity": 262144,
        "pos": 0,
    }
    base.update(over)
    return base


class MemEngine:
    """Minimal Engine-shaped object exercising the real guard methods."""
    def __init__(self, m=None):
        self.m = m or mem()
        self.calls = []
        self.sessions = {}
        self.pinned = {}
        self.active = {}
        self.prompt_snapshot = None
        self.fg_saved_tokens = None
        self.snapshot_bpt = 9856
        self.snapshot_state_bytes = 66158592
        self.model_fp = "fp"
        self._mb_slot_cache = {}
        self._mb_reqs = {}
        self._mb_live_slot = 0

    def call(self, **req):
        self.calls.append(req)
        if req.get("op") == "mem_info":
            return dict(self.m, pos=0)
        if req.get("op") == "snapshot":
            return {"ok": True, "pos": self.m.get("pos", 0), "bytes": self.snapshot_bpt * 1000}
        return {"ok": True}

    def _drop_session(self, i):
        # Same contract as Engine._drop_session: remove metadata + free both pair slots.
        self.sessions.pop(i, None)
        for slot in (serve.SESSION_BASE_SLOT + 2 * i, serve.SESSION_BASE_SLOT + 2 * i + 1):
            self.call(op="free_snapshot", slot=slot)

    # attach the real methods under test
    _snapshot_cost = serve.Engine._snapshot_cost
    _memory_ok_for = serve.Engine._memory_ok_for
    _require_memory_for = serve.Engine._require_memory_for
    _ensure_prompt_memory = serve.Engine._ensure_prompt_memory
    _release_gpu_caches_for_long = serve.Engine._release_gpu_caches_for_long
    _park_live = serve.Engine._park_live
    _session_pair = serve.Engine._session_pair
    _mb_cache_slot = serve.Engine._mb_cache_slot
    _mb_drop_cache = serve.Engine._mb_drop_cache
    _mb_clear_caches = serve.Engine._mb_clear_caches
    _mb_capture_parked = serve.Engine._mb_capture_parked
    _slot_match_len = serve.Engine._slot_match_len
    _evict_one_long_cache = serve.Engine._evict_one_long_cache
    _prepare_long_prompt_memory = serve.Engine._prepare_long_prompt_memory


class MemoryGuardTest(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(serve.MEM_RESERVE_MIB, 512)
        self.assertEqual(serve.MEM_BUDGET_MIB, 0)
        self.assertTrue(serve.LONG_FREE_SNAPSHOTS)
        self.assertFalse(serve.LONG_KEEP_CHECKPOINTS)
        self.assertTrue(serve.LONG_MEMORY_GUARD)
        self.assertTrue(serve.MULTI_BATCH_LONG)

    def test_uses_live_heap_free_not_total_heap_size(self):
        # 20.67 GiB heap total, 15.79 GiB used => ~4.88 GiB free; a 2.5 GiB
        # prompt fits with 512 MiB reserve, while 5 GiB does not.
        e = MemEngine(mem(host_budget=0, host_usage=0))
        with mock.patch.object(serve, "_mem_available_mib", return_value=20000.0):
            self.assertTrue(e._memory_ok_for(int(2.5 * GIB), "fits"))
            self.assertFalse(e._memory_ok_for(int(5.0 * GIB), "too big"))
        # No reject log/call side effect beyond the two queries.
        self.assertEqual([c["op"] for c in e.calls], ["mem_info", "mem_info"])

    def test_os_memavailable_limit(self):
        # Heap has room, but host has only 2 GiB available: reject a 2.5 GiB prompt.
        e = MemEngine(mem())
        with mock.patch.object(serve, "_mem_available_mib", return_value=2048.0):
            self.assertFalse(e._memory_ok_for(int(2.5 * GIB), "host low"))
        with mock.patch.object(serve, "_mem_available_mib", return_value=8192.0):
            self.assertTrue(e._memory_ok_for(int(2.5 * GIB), "host ok"))

    def test_configured_alloc_cap_simulates_24gb_profile(self):
        e = MemEngine(mem(allocated_bytes=int(15.76 * GIB),
                          kv_qsa_committed_bytes=0))
        with mock.patch.object(serve, "_mem_available_mib", return_value=8192.0), \
             mock.patch.object(serve, "MEM_BUDGET_MIB", 17920):
            # 128K prompt ~1.36 GiB extra fits under 17.5 GiB cap.
            self.assertTrue(e._memory_ok_for(int(1.36 * GIB), "128K"))
            # 256K prompt ~2.57 GiB extra exceeds the cap.
            self.assertFalse(e._memory_ok_for(int(2.57 * GIB), "256K"))
            with self.assertRaises(serve.MemoryLimitError):
                e._require_memory_for(int(2.57 * GIB), "256K")

    def test_ensure_prompt_memory_subtracts_already_committed_slabs(self):
        # 128K already committed; a 256K prompt only needs the delta slabs.
        e = MemEngine(mem(kv_qsa_committed_bytes=131072 * 9856))
        with mock.patch.object(serve, "_mem_available_mib", return_value=8192.0):
            e._ensure_prompt_memory(260000)
        # Should pass without raising; check logged target/committed are sensible
        commit = [c for c in e.calls if c.get("op") == "mem_info"]
        self.assertGreaterEqual(len(commit), 2)

    def test_ensure_prompt_memory_rejects_256k_under_cap(self):
        e = MemEngine(mem())
        with mock.patch.object(serve, "_mem_available_mib", return_value=8192.0), \
             mock.patch.object(serve, "MEM_BUDGET_MIB", 17920):
            with self.assertRaises(serve.MemoryLimitError):
                e._ensure_prompt_memory(260000)
            # 128K fits the same 24 GB profile cap.
            e._ensure_prompt_memory(130000)

    def test_legacy_worker_without_budget_query_is_not_blocked(self):
        e = MemEngine({"ok": True})
        self.assertTrue(e._memory_ok_for(10 * GIB, "legacy"))

    def test_park_live_parks_long_prompts_when_memory(self):
        e = MemEngine()
        e.tokens = [1] * 5000
        e.live_owner = "active"
        e.session_slots = 4
        e.session_max_tokens = serve.SESSION_MAX_TOKENS
        with mock.patch.object(serve, "_mem_available_mib", return_value=8192.0):
            i = e._park_live([2] * (serve.MB_LONG_PROMPT_TOKENS + 1))
        self.assertIsNotNone(i)
        self.assertIn(i, e.sessions)
        self.assertEqual(len(e.sessions[i]["tokens"]), 5000)

    def test_park_live_still_caps_at_session_max_tokens(self):
        e = MemEngine()
        e.tokens = [1] * 33000
        e.live_owner = "active"
        e.session_slots = 4
        e.session_max_tokens = 32768
        with mock.patch.object(serve, "_mem_available_mib", return_value=8192.0):
            i = e._park_live([2] * (serve.MB_LONG_PROMPT_TOKENS + 1))
        self.assertIsNone(i)
        self.assertEqual(e.sessions, {})

    def test_release_gpu_caches_for_long_frees_sessions_pins_and_fixed_slots(self):
        e = MemEngine()
        e.sessions = {0: {"tokens": [1] * 20000}, 1: {"tokens": [2] * 20000}}
        e.pinned = {0: {"tokens": [1] * 1000}, 1: {"tokens": [2] * 1000}}
        e.active = {serve.ACTIVE_SPLIT_SLOT: [1, 2, 3]}
        e.prompt_snapshot = [1, 2, 3]
        e.fg_saved_tokens = [1, 2, 3]
        e._release_gpu_caches_for_long()
        self.assertEqual(e.sessions, {})
        self.assertEqual(e.pinned, {})
        self.assertEqual(e.active, {})
        self.assertIsNone(e.prompt_snapshot)
        self.assertIsNone(e.fg_saved_tokens)
        freed = {c["slot"] for c in e.calls if c.get("op") == "free_snapshot"}
        for slot in (serve.ACTIVE_SYS_SLOT, serve.ACTIVE_QUERY_SLOT, serve.ACTIVE_SPLIT_SLOT,
                     serve.ACTIVE_PREU_SLOT, serve.EPHEMERAL_SAVE_SLOT, serve.CAND_SLOT,
                     serve.FG_SAVE_SLOT, serve.PROMPT_SAVE_SLOT,
                     serve.SESSION_BASE_SLOT, serve.SESSION_BASE_SLOT + 1,
                     serve.SESSION_BASE_SLOT + 2, serve.SESSION_BASE_SLOT + 3):
            self.assertIn(slot, freed)
        self.assertIn({"op": "release_idle_slots"}, e.calls)

    def test_release_gpu_caches_for_long_can_keep_active_slots(self):
        e = MemEngine()
        e.sessions = {0: {"tokens": [1] * 20000}}
        e.pinned = {0: {"tokens": [1] * 1000}}
        e._release_gpu_caches_for_long(release_slots=False)
        self.assertEqual(e.sessions, {})
        self.assertEqual(e.pinned, {})
        self.assertNotIn({"op": "release_idle_slots"}, e.calls)


    def test_prepare_long_memory_preserves_reusable_caches_when_room(self):
        e = MemEngine()
        e.sessions = {0: {"tokens": [1] * 20000, "last_used": 1.0}}
        e.pinned = {0: {"tokens": [1] * 1000, "last_used": 1.0}}
        e._mb_slot_cache = {0: {"prefix": [1] * 50000, "pos": 50000, "last_used": 1.0}}
        with mock.patch.object(serve, "_mem_available_mib", return_value=8192.0):
            e._prepare_long_prompt_memory(70000, release_slots=True,
                                          keep_slot=0, keep_pin=0)
        self.assertIn(0, e.sessions)
        self.assertIn(0, e.pinned)
        self.assertIn(0, e._mb_slot_cache)
        self.assertNotIn({"op": "release_idle_slots"}, e.calls)

    def test_prepare_long_releases_idle_slots_with_block_store(self):
        e = MemEngine(mem(blocks_total=4, shared_prefix_bytes=4 * 28835840))
        e._mb_slot_cache = {0: {"prefix": [1] * 50000, "pos": 50000, "last_used": 1.0},
                            1: {"prefix": [2] * 50000, "pos": 50000, "last_used": 2.0}}
        with mock.patch.object(serve, "_mem_available_mib", return_value=8192.0):
            e._prepare_long_prompt_memory(70000, release_slots=True, keep_slot=0)
        self.assertIn({"op": "release_idle_slots"}, e.calls)
        self.assertIn(0, e._mb_slot_cache)
        self.assertNotIn(1, e._mb_slot_cache)

    def test_evict_one_long_cache_drops_lru_session_keeps_pin(self):
        e = MemEngine()
        e.sessions = {0: {"tokens": [1] * 60000, "last_used": 1.0},
                      1: {"tokens": [2] * 1000, "last_used": 2.0}}
        e.pinned = {0: {"tokens": [1] * 1000, "last_used": 0.5}}
        self.assertTrue(e._evict_one_long_cache(keep_pin=0))
        self.assertNotIn(0, e.sessions)
        self.assertIn(1, e.sessions)
        self.assertIn(0, e.pinned)    # keep_pin preserved

    def test_mb_slot_prefix_reuse_pick_and_capture(self):
        e = MemEngine()
        e._mb_free = [0, 1, 2]
        e._mb_slot_cache = {
            1: {"prefix": [1, 2, 3, 4], "pos": 4, "last_used": 1.0},
            2: {"prefix": [9, 9, 9, 9], "pos": 4, "last_used": 2.0},
        }
        self.assertEqual(serve.Engine._mb_choose_free_slot(e, [1, 2, 3, 4, 5]), 1)
        self.assertEqual(serve.Engine._slot_match_len(e, 1, [1, 2, 3, 4, 5]), 4)
        self.assertEqual(serve.Engine._slot_match_len(e, 1, [1, 2, 9]), 0)
        # Non-matching prompt picks the first free slot and leaves other caches alone.
        e._mb_free = [0, 2]
        self.assertEqual(serve.Engine._mb_choose_free_slot(e, [7, 7]), 0)

    def test_mb_capture_parked_snapshots_end_of_prompt(self):
        e = MemEngine(mem(pos=99))
        e.call = mock.Mock(side_effect=lambda **req: (
            {"ok": True, "pos": 99} if req.get("op") == "snapshot" else
            {"budget_query": True, "allocated_bytes": 0, "device_local_budget": 30 * GIB,
             "device_local_usage": 15 * GIB, "host_budget": 10 * GIB, "host_usage": 0}
            if req.get("op") == "mem_info" else {"ok": True}))
        prompt = list(range(40000))
        self.assertTrue(e._mb_capture_parked(2, prompt))
        self.assertEqual(e._mb_slot_cache[2]["pos"], 99)
        self.assertEqual(e._mb_slot_cache[2]["prefix"], prompt[:99])
        snap = [c for c in e.call.call_args_list if c.kwargs.get("op") == "snapshot"]
        self.assertEqual(snap[0].kwargs["slot"], serve.MB_STATE_BASE_SLOT + 2)


if __name__ == "__main__":
    unittest.main()
