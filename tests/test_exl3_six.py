"""Cross-check the 6 bpw lane layout against a circular MSB-first bit stream."""
from pathlib import Path
import random
import unittest


def lane_symbols(words, lane):
    i = lane * 3 // 2
    bits = words[i] << 32 | words[i + 1]
    if lane % 2 == 0:
        bits = words[i - 1 if i else 47] << 48 | bits >> 16
    return [(bits >> ((7 - j) * 6)) & 65535 for j in range(8)]


class SixBitTrellisTest(unittest.TestCase):
    def test_windows(self):
        random_source = random.Random(6035)
        for _ in range(32):
            words = [random_source.getrandbits(32) for _ in range(48)]
            stream = ''.join(f'{word:032b}' for word in words)
            padded = stream[-10:] + stream
            expected = [int(padded[n:n + 16], 2) for n in range(0, 1536, 6)]
            actual = [v for i in range(32) for v in lane_symbols(words, i)]
            self.assertEqual(expected, actual)

    def test_shader_paths(self):
        src = Path(__file__).resolve().parents[1] / 'src'
        code = (src / 'qwen4.cpp').read_text()
        loops = [line for line in code.splitlines() if 'for (uint32_t b : {2u, 3u, 4u' in line]
        self.assertEqual(len(loops), 2)
        for line in loops:
            self.assertIn('6u', line)
        for shader, count in [('gemv', 1), ('gemv_b', 4), ('gemm', 1), ('gemm_rdna2', 1)]:
            text = (src / 'shaders' / f'exl3_{shader}.comp').read_text()
            self.assertEqual(text.count('exl3_lane6('), count)
            if shader.startswith('gemm'):
                self.assertIn('exl3_lane6(wTileBase + uint64_t(kt + kti) * kTileStepBytes', text)
