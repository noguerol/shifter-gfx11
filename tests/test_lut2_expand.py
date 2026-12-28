import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class Lut2ExpandTests(unittest.TestCase):
    def test_lut2_expand_shader_and_dispatch(self):
        shader = (ROOT / "src/shaders/lut2_expand_i8.comp").read_text()
        self.assertIn("0x7F26DA81u", shader)
        self.assertIn("uint groups = p.K >> 5u;", shader)
        self.assertIn("lut4_int", shader)
        self.assertIn("rowBf16", shader)
        src = (ROOT / "src/qwen4.cpp").read_text()
        self.assertIn('pipe_["lut2_expand_i8"]', src)
        self.assertIn("(w->dqBits == 3u || w->dqBits == 2u)", src)
        self.assertIn("w.dqBits == 3u ? \"lut3_expand_i8\" : \"lut2_expand_i8\"", src)


if __name__ == "__main__":
    unittest.main()
