import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve


class BestPinTests(unittest.TestCase):
    def test_equal_length_and_longer_pins_are_rejected(self):
        prompt = [1, 2, 3]
        pinned = {
            "same": {"tokens": [1, 2, 3]},
            "longer": {"tokens": [1, 2, 3, 4]},
        }
        self.assertEqual(serve._mb_best_pin(pinned, prompt), (None, 0))

    def test_missing_and_empty_tokens_are_ignored(self):
        self.assertEqual(serve._mb_best_pin({"missing": {}}, [1, 2]), (None, 0))
        self.assertEqual(
            serve._mb_best_pin({"empty": {"tokens": []}}, [1, 2]), (None, 0)
        )
        self.assertEqual(serve._mb_best_pin({"empty": {"tokens": []}}, []), (None, 0))

    def test_first_tie_wins(self):
        pinned = {
            "first": {"tokens": [1, 2]},
            "second": {"tokens": [1, 2]},
        }
        self.assertEqual(serve._mb_best_pin(pinned, [1, 2, 3]), ("first", 2))

    def test_longest_strict_prefix_wins(self):
        pinned = {
            "short": {"tokens": [1]},
            "long": {"tokens": [1, 2]},
            "other": {"tokens": [1, 2, 3]},
        }
        self.assertEqual(serve._mb_best_pin(pinned, [1, 2, 3, 4]), ("other", 3))

    def test_wrong_last_token_is_rejected(self):
        prompt = list(range(32))
        pinned = {"wrong_last": {"tokens": prompt[:20] + [999]}}
        self.assertEqual(serve._mb_best_pin(pinned, prompt), (None, 0))

    def test_geometric_chunk_boundary_mismatches_are_rejected(self):
        for index in (63, 64, 255, 256, 1023, 1024, 2048, 4095, 4096):
            with self.subTest(index=index):
                prompt = [7] * 8193
                mismatch = prompt[:-1]
                mismatch[index] = 8
                pinned = {"interior": {"tokens": mismatch}}
                self.assertEqual(serve._mb_best_pin(pinned, prompt), (None, 0))

    def test_long_strict_prefix_hit(self):
        prompt = list(range(8193))
        pinned = {"long": {"tokens": prompt[:-1]}}
        self.assertEqual(serve._mb_best_pin(pinned, prompt), ("long", 8192))


if __name__ == "__main__":
    unittest.main()
