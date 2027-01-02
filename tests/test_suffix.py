import random
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import serve  # noqa: E402


def reference(hist, cur_tok, max_k):
    n = len(hist)
    if n < 4:
        return []
    start = max(0, n - 4096)
    for length in (4, 3, 2):
        pattern = hist[n - length + 1:] + [cur_tok]
        for i in range(n - length - 1, start - 1, -1):
            if hist[i:i + length] == pattern:
                return hist[i + length:i + length + max_k]
    return []


class SuffixDraftsTest(unittest.TestCase):
    def test_priority_and_bounds(self):
        for hist, cur, expected in [
            ([1, 2, 3, 4, 5, 3, 4, 6, 1, 2, 3], 4, [5, 3, 4]),
            ([1, 2, 5, 1, 2, 6, 1], 2, [6, 1]),
            ([1, 2, 3, 4], 4, []),
            ([7] * 5, 7, [7]),
            ([3, 4, 5] + [0] * 4092 + [3], 4, [5, 0, 0]),
            ([3, 4, 5] + [0] * 4093 + [3], 4, []),
        ]:
            self.assertEqual(serve._suffix_drafts(hist, cur), expected)

    def test_randomized_equivalence(self):
        rng = random.Random(37)
        for size in [*range(80), 4095, 4096, 4097, 8192]:
            for vocab in (1, 2, 7, 4096):
                hist = [rng.randrange(vocab) for _ in range(size)]
                cur = rng.randrange(vocab)
                for k in (1, 2, 3):
                    self.assertEqual(serve._suffix_drafts(hist, cur, k), reference(hist, cur, k))
