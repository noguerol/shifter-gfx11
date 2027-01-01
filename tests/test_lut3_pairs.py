import random
import unittest


LUT = (-127, -79, -45, -14, 14, 45, 79, 127)


def as_byte(value):
    return value & 0xFF


def pair_table():
    return [as_byte(LUT[i & 7]) | (as_byte(LUT[i >> 3]) << 8) for i in range(64)]


def packed4(x, pairs):
    return pairs[x & 63] | (pairs[(x >> 6) & 63] << 16)


def scalar_pack4(codes):
    return sum(as_byte(LUT[code & 7]) << (8 * i) for i, code in enumerate(codes))


def decode_scalar(words):
    value = words[0] | (words[1] << 32) | (words[2] << 64)
    return [(value >> (3 * j)) & 7 for j in range(32)]


def decode_paired(words, pairs):
    w0, w1, w2 = words
    args = (
        w0,
        w0 >> 12,
        (w0 >> 24) | (w1 << 8),
        w1 >> 4,
        w1 >> 16,
        (w1 >> 28) | (w2 << 4),
        w2 >> 8,
        w2 >> 20,
    )
    packed = [packed4(arg, pairs) for arg in args]
    return [(((word >> (8 * byte)) & 0xFF) - 256 if ((word >> (8 * byte)) & 0xFF) >= 128 else ((word >> (8 * byte)) & 0xFF)) for word in packed for byte in range(4)]


class Lut3PairTests(unittest.TestCase):
    def test_all_4096_pair_indices(self):
        pairs = pair_table()
        for lo in range(64):
            for hi in range(64):
                x = lo | (hi << 6)
                codes = (x & 7, (x >> 3) & 7, (x >> 6) & 7, (x >> 9) & 7)
                self.assertEqual(packed4(x, pairs), scalar_pack4(codes))

    def test_boundaries(self):
        pairs = pair_table()
        words = (
            (0, 0, 0),
            (0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF),
            (0x80000000, 0x00000001, 0x80000001),
            (0x7FFFFFFF, 0xFFFFFFFE, 0x7FFFFFFE),
        )
        for triplet in words:
            self.assertEqual(decode_paired(triplet, pairs), [LUT[c] for c in decode_scalar(triplet)])

    def test_seeded_random_96_bit_words(self):
        pairs = pair_table()
        rng = random.Random(0x1A2B3C)
        for _ in range(96):
            words = tuple(rng.getrandbits(32) for _ in range(3))
            self.assertEqual(decode_paired(words, pairs), [LUT[c] for c in decode_scalar(words)])


if __name__ == "__main__":
    unittest.main()
