import os
import pathlib
import subprocess
import tempfile
import unittest


class QsaVerifyDispatchTest(unittest.TestCase):
    def test_dispatch_modes(self):
        root = pathlib.Path(__file__).resolve().parents[1] / "src"
        source = r'''#include <cassert>
#include "qsa_verify.hpp"
int main() {
  using qsa_verify::enabled;
  using qsa_verify::grouped_chunks;
  using qsa_verify::use_per_row;
  assert(!enabled(nullptr));
  assert(!enabled(""));
  assert(enabled("1"));
  assert(!enabled("0"));
  assert(!enabled("true"));
  assert(!enabled("1x"));
  assert(!enabled("01"));

  // Non-verify and unsupported hardware use per-row.
  // Supported verify uses grouped WMMA.
  assert(use_per_row(false, true, false));
  assert(!use_per_row(true, true, false));
  assert(use_per_row(true, false, false));
  // Opt-in changes only the supported verify case.
  assert(use_per_row(true, true, true));
  assert(use_per_row(false, true, true));
  assert(use_per_row(true, false, true));

  // The reserved tail plus enough 32-pool chunks for every possible union.
  assert(grouped_chunks(0u, 2u, 32u) == 1u);
  assert(grouped_chunks(32u, 2u, 32u) == 2u);
  assert(grouped_chunks(33u, 2u, 32u) == 3u);
  assert(grouped_chunks(64u, 2u, 32u) == 3u);
  assert(grouped_chunks(65u, 2u, 32u) == 3u);
  assert(grouped_chunks(65u, 3u, 32u) == 4u);
  for (unsigned T = 2u; T <= 5u; ++T) {
    for (unsigned top = 32u; top <= 512u; top += 32u) {
      const unsigned allSelected = T * top;
      // Worst-case disjoint selections, capped by the real pool universe.
      for (unsigned real = 0u; real <= allSelected + 1u; ++real) {
        const unsigned unique = real < allSelected ? real : allSelected;
        const unsigned expected = 1u + unique / 32u + (unique % 32u != 0u);
        assert(grouped_chunks(real, T, top) == expected);
      }
      // Fully overlapping selections have only top unique pools.
      assert(grouped_chunks(allSelected, T, top) >= 1u + top / 32u);
    }
  }
  // pos0=2155, T=4, top=512 => maxRealPools=539, 18 chunks.
  assert(grouped_chunks((2155u + 4u) >> 2u, 4u, 512u) == 18u);
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            cpp = pathlib.Path(tmp) / "qsa_verify_test.cpp"
            binary = pathlib.Path(tmp) / "qsa_verify_test"
            cpp.write_text(source)
            subprocess.run(
                [os.environ.get("CXX", "c++"), "-std=c++11", "-Wall", "-Wextra",
                 "-Werror", "-I", str(root), str(cpp), "-o", str(binary)],
                check=True,
            )
            subprocess.run([str(binary)], check=True)


if __name__ == "__main__":
    unittest.main()
