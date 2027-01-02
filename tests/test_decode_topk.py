import pathlib
import shutil
import subprocess
import tempfile
import unittest


class DecodeTopkTest(unittest.TestCase):
    def test_helpers(self):
        here = pathlib.Path(__file__).resolve().parent
        source = r'''#include "decode_topk.hpp"
#include <cassert>
#include <cstdint>
int main() {
  using decode_topk::single_token_count;
  using decode_topk::router_experts;
  assert(single_token_count("8", 6) == 6);
  assert(single_token_count("3", 6) == 3);
  assert(single_token_count("6", 8) == 6);
  assert(single_token_count(nullptr, 6) == 6);
  assert(single_token_count("", 6) == 6);
  assert(single_token_count("0", 6) == 6);
  assert(single_token_count("9", 6) == 6);
  assert(single_token_count("2x", 6) == 6);
  assert(single_token_count("8", 10) == 8);
  assert(single_token_count("5", 0) == 0);
  assert(router_experts(12, 4, 6, true) == (12u | 0x80000000u));
  assert(router_experts(12, 6, 6, true) == 12u);
  assert(router_experts(12, 4, 6, false) == 12u);
}
'''
        compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if compiler is None:
            self.fail("no C++17 compiler available")
        with tempfile.TemporaryDirectory() as td:
            cpp = pathlib.Path(td) / "test.cpp"
            exe = pathlib.Path(td) / "test"
            cpp.write_text(source)
            subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra",
                            "-I", str(here), "-I", str(here.parent / "src"),
                            str(cpp), "-o", str(exe)], check=True)
            subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    unittest.main()
