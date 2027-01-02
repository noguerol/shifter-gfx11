import unittest

import serve


class BestPinTests(unittest.TestCase):
    def test_longest_proper_prefix_and_slot_zero(self):
        prompt = list(range(70)) + [99]
        pinned = {
            0: {"tokens": prompt[:64]},
            1: {"tokens": prompt[:68]},
            2: {"tokens": prompt},
            3: {"tokens": prompt[:69] + [10]},
        }
        self.assertEqual(serve._mb_priority_pin(pinned, prompt), (1, 68))

    def test_first_slot_wins_tie_and_empty_cases(self):
        prompt = ["a", "b", "c"]
        pinned = {"first": {"tokens": prompt[:2]}, "second": {"tokens": prompt[:2]}}
        self.assertEqual(serve._mb_priority_pin(pinned, prompt), ("first", 2))
        self.assertEqual(serve._mb_priority_pin({}, prompt), (None, 0))
        self.assertEqual(serve._mb_priority_pin({0: {"tokens": prompt}}, prompt), (None, 0))
        self.assertEqual(serve._mb_priority_pin({0: {}}, prompt), (None, 0))


class PickPrefillTests(unittest.TestCase):
    def setUp(self):
        self.old_setting = serve.MB_SHORT_PREFILL
        serve.MB_SHORT_PREFILL = True

    def tearDown(self):
        serve.MB_SHORT_PREFILL = self.old_setting

    @staticmethod
    def record(prompt, pos=0, state="prefill"):
        return {"prompt": prompt, "pos": pos, "state": state}

    def test_shortest_remaining_and_eight_skip_fairness(self):
        oldest = self.record(list(range(20)))
        shorter = self.record([1, 2], state="prefill")
        self.assertIs(serve._mb_pick_prefill([oldest, shorter]), shorter)
        self.assertEqual(oldest["prefill_skips"], 1)
        oldest["prefill_skips"] = 8
        self.assertIs(serve._mb_pick_prefill([oldest, shorter]), oldest)
        self.assertEqual(oldest["prefill_skips"], 0)

    def test_pin_discount_only_for_short_prefill_init_under_contention(self):
        prefix = list(range(64))
        pin = {0: {"tokens": prefix}}
        long_work = self.record(prefix + list(range(64, 100)), state="prefill_init")
        ordinary = self.record(list(range(70)), state="prefill")
        self.assertIs(serve._mb_pick_prefill([long_work, ordinary], pin), long_work)

        long_work = self.record(prefix + list(range(64, 100)), state="prefill")
        self.assertIs(serve._mb_pick_prefill([long_work, ordinary], pin), ordinary)

        exact_limit = self.record(prefix + list(range(64, 2048)), state="prefill_init")
        competing = self.record(list(range(2010)), state="prefill")
        self.assertIs(serve._mb_pick_prefill([exact_limit, competing], pin), exact_limit)

        exact_limit["prompt"].append(42)
        self.assertIs(serve._mb_pick_prefill([exact_limit, competing], pin), competing)
        resumed = self.record(list(range(100)), pos=70, state="prefill_init")
        small = self.record([7] * 20)
        self.assertIs(serve._mb_pick_prefill([resumed, small], pin), small)

    def test_pin_discount_requires_at_least_64_and_proper_prefix(self):
        short = list(range(63))
        first = self.record(short + list(range(63, 100)), state="prefill_init")
        competitor = self.record(list(range(64)))
        self.assertIs(serve._mb_pick_prefill([first, competitor], {0: {"tokens": short}}), competitor)

    def test_singleton_resets_skips_and_disabled_mode_is_oldest_first(self):
        only = self.record([1])
        only["prefill_skips"] = 7
        self.assertIs(serve._mb_pick_prefill([only]), only)
        self.assertEqual(only["prefill_skips"], 0)
        serve.MB_SHORT_PREFILL = False
        oldest = self.record([1, 2, 3])
        other = self.record([1])
        self.assertIs(serve._mb_pick_prefill([oldest, other]), oldest)


if __name__ == "__main__":
    unittest.main()
