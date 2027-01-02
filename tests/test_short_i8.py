"""Exercise the actual Qwen4 tile selector without requiring a Vulkan device."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SOURCE = (Path(__file__).resolve().parents[1] / "src/qwen4.cpp").read_text()


class ShortI8Tests(unittest.TestCase):
    def test_cooperative_matrix_guard(self):
        guard = "gpu_.info().cooperativeMatrix && q4_i8_wide(T, K, N)"
        self.assertIn(guard, SOURCE)
        self.assertEqual(SOURCE.count("q4_i8_wide("), 2)  # definition and guarded call

    @unittest.skipUnless(shutil.which("c++"), "selector test requires c++")
    def test_tile_boundaries(self):
        start = SOURCE.index("bool q4_i8_wide(")
        end = SOURCE.index("\n}", start) + 2
        program = "#include <cstdint>\n#include <cstdlib>\n#include <cstring>\n#include <cstdio>\n"
        program += SOURCE[start:end]
        program += """
int main() {
  for (uint32_t t = 0; t <= 256; ++t) {
    if (q4_i8_wide(t, 2048, 2048) != (t >= 128)) return 1;
    if (q4_i8_wide(t, 4096, 2048) != (t >= 128)) return 2;
    if (q4_i8_wide(t, 2048, 12288)) std::printf("%u ", t);
  }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "selector"
            subprocess.run(["c++", "-std=c++20", "-x", "c++", "-", "-o", binary],
                           input=program, text=True, check=True)
            for value in (None, "0", "1", "10", "true"):
                with self.subTest(value=value):
                    env = os.environ.copy()
                    env.pop("HX_SHORT_I8_WIDE", None)
                    if value is not None:
                        env["HX_SHORT_I8_WIDE"] = value
                    rows = subprocess.check_output([binary], env=env, text=True).split()
                    short = list(range(24, 65)) if value == "1" else []
                    self.assertEqual(list(map(int, rows)), short + list(range(128, 257)))
