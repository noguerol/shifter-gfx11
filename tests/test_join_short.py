import threading
from unittest import mock
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import serve  # noqa: E402


class JoinShortTest(unittest.TestCase):
    def burst(self, state, length=64, free=True, cancel=False, enabled=True, background=0):
        e = mock.Mock()
        e._mb_cond = threading.Condition()
        e._mb_free = [2] if free else []
        e._mb_chunk = 512
        active = dict(state="decode", cancel=False, prompt=range(72))
        e._mb_reqs = {1: active}
        if background:
            e._mb_reqs[3] = dict(state="prefill", cancel=False, prompt=range(background))

        def arrive(decoding):
            e._mb_reqs[2] = dict(state=state, cancel=cancel, prompt=range(length))

        e._mb_decode_once.side_effect = arrive
        with mock.patch.multiple(serve, MB_JOIN_SHORT=enabled, MB_DECODE_MAX_ROUNDS=5,
                                 MB_LONG_PROMPT_TOKENS=32768):
            return serve.Engine._mb_decode_burst(e, [active], 100)

    def test_admitted_or_queued_during_decode(self):
        self.assertEqual(self.burst("queued"), 1)
        self.assertEqual(self.burst("prefill_init", 512, free=False), 1)
        self.assertEqual(self.burst("prefill", free=False), 1)

    def test_keep_existing_budget(self):
        self.assertEqual(self.burst("queued", free=False), 5)
        self.assertEqual(self.burst("prefill", 513), 5)
        self.assertEqual(self.burst("queued", cancel=True), 5)
        self.assertEqual(self.burst("prefill_init", enabled=False), 5)

    def test_keep_decode_budget_with_background_prefill(self):
        for size in (4096, 41458):
            self.assertEqual(self.burst("queued", background=size), 5)
            self.assertEqual(self.burst("prefill_init", background=size), 5)
