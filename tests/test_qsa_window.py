import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class QsaWindowTests(unittest.TestCase):
    def test_windowed_selector_is_opt_in_and_runtime_topk(self):
        shader = (ROOT / "src/shaders/qwen4_qsa_window.comp").read_text()
        self.assertIn("Kval = p.topK", shader)
        self.assertIn("uint Kval;", shader)
        self.assertIn("layout(local_size_x = 1024) in;", shader)
        self.assertIn("token*Kval", shader)
        source = (ROOT / "src/qwen4.cpp").read_text()
        self.assertIn("QWEN4_QSA_WINDOW", source)
        self.assertIn("q4_topk_key(maxRealPools, scoreStride)", source)
        self.assertIn("q4_topk_key((refs[b].pos + 1u) >> 2u, scoreStride)", source)
        self.assertIn('pipe_["q4_qsa_window"]', source)

    def test_windowed_selector_reference_harness_present(self):
        harness = (ROOT / "tests/qwen4_qsa_window.cpp").read_text()
        self.assertIn("qwen4_qsa_window.spv", harness)
        self.assertIn("--top", harness)
        self.assertIn("matched CPU order", harness)


if __name__ == "__main__":
    unittest.main()
