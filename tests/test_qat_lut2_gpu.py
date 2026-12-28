import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class QatLut2ToolTests(unittest.TestCase):
    def test_tool_present_and_format_exact(self):
        src = (ROOT / "hx/qat_lut2_gpu.py").read_text()
        self.assertIn("UL2G32\\x01\\x00", src)
        self.assertIn("0x7F26DA81", src)
        self.assertIn("quantize_groups", src)
        self.assertIn("--eval-pack", src)
        self.assertIn("out_snr_db", src)


if __name__ == "__main__":
    unittest.main()
