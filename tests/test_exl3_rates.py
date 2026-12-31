"""Independent bit-window regression tests for EXL3 shader layouts."""
import pathlib
import random
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def pack_words(bits):
    bits += "0" * ((-len(bits)) % 32)
    return [int(bits[i:i + 32], 2) for i in range(0, len(bits), 32)]


def reference_bits(bits, start, width):
    n = len(bits)
    return int("".join(bits[(start + i) % n] for i in range(width)), 2)


class DecodeWindows(unittest.TestCase):
    def test_half_rate_actual_16_bit_shader_windows(self):
        rng = random.Random(0xE3)
        for base in (2, 3):
            d = 2 * base + 1
            # A tile is 256 alternating symbols at 2.5/3.5 bpw.
            widths = [base if i % 2 == 0 else base + 1 for i in range(256)]
            for _ in range(8):
                symbols = [rng.randrange(1 << w) for w in widths]
                bits = "".join(format(v, "0{}b".format(w)) for v, w in zip(symbols, widths))
                words = pack_words(bits)
                ends = iter(sum(widths[:i]) for i in range(1, 257))
                for lane in range(32):
                    e7 = (4 * lane + 4 + 128) * d
                    e3 = e7 - 2 * d
                    for end in (e3, e7):
                        lo = ((end - (16 + d + base + 1)) >> 5) % len(words)
                        hi = ((end - 1) >> 5) % len(words)
                        combined = ((words[lo] << 32) | words[hi]) >> ((-end) & 31)
                        for shift in (d + base + 1, d, base + 1, 0):
                            got = (combined >> shift) & 65535
                            window_end = next(ends)
                            expected = reference_bits(bits, window_end - 16, 16)
                            self.assertEqual(got, expected)


    def test_8bpw_two_words_and_previous_lane(self):
        rng = random.Random(8)
        # Shader lane owns a,b and obtains the preceding lane's b for byte 0.
        for _ in range(32):
            words = [rng.getrandbits(32) for _ in range(64)]
            stream = b"".join(w.to_bytes(4, "big") for w in words)
            for lane in range(32):
                a, b = words[2 * lane], words[2 * lane + 1]
                prev = words[(2 * lane - 1) % len(words)]
                got = [((prev << 8) | (a >> 24)) & 0xFFFFFFFF,
                       (a >> 16) & 0xFFFFFFFF, (a >> 8) & 0xFFFFFFFF, a,
                       ((a << 8) | (b >> 24)) & 0xFFFFFFFF,
                       (b >> 16) & 0xFFFFFFFF, (b >> 8) & 0xFFFFFFFF, b]
                # Each shader argument is a 16-bit window packed into uint lanes;
                # compare its low 16 bits with the circular byte-stream reference.
                starts = [lane * 8 - 1, lane * 8, lane * 8 + 1, lane * 8 + 2,
                          lane * 8 + 3, lane * 8 + 4, lane * 8 + 5, lane * 8 + 6]
                for value, at in zip(got, starts):
                    at %= len(stream)
                    expected = (stream[at] << 8) | stream[(at + 1) % len(stream)]
                    self.assertEqual(value & 0xFFFF, expected)

    def test_shader_sources_and_pipeline_registration(self):
        gemv = (ROOT / "src/shaders/exl3_gemv.comp").read_text()
        gemvb = (ROOT / "src/shaders/exl3_gemv_b.comp").read_text()
        gemm = (ROOT / "src/shaders/exl3_gemm.comp").read_text()
        pipes = (ROOT / "src/qwen4.cpp").read_text()
        self.assertIn("(uint64_t(subgroupShuffle(tw[ni], h7lo)) << 32ul)", gemv)
        self.assertIn("(prev << 8u) | (a >> 24u)", gemv)
        self.assertIn("decode_b2_i8(tw[ni]", gemvb)
        self.assertIn("h3lo = wrap_w", gemm)
        self.assertRegex(pipes, r'exl3_gemv_" \+ sh')
        self.assertRegex(pipes, r'exl3_gemv_bt" \+ sft \+ "_" \+ sh')
        self.assertIn('mk("exl3_gemm"', pipes)
        self.assertRegex(pipes, r"for\s*\(uint32_t\s+b\s*:\s*\{[^}]*8u")
        self.assertGreaterEqual(pipes.count("b != 3u"), 1)


if __name__ == "__main__":
    unittest.main()
