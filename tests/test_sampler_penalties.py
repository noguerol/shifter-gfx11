import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


CPP = r'''#include "sampler.hpp"
#include <cassert>
#include <unordered_set>
#include <vector>

using namespace eng;

static void compare(size_t n, SampleParams p, const std::unordered_set<uint32_t>& seen) {
  std::vector<float> logits(n);
  for (size_t i = 0; i < n; ++i) {
    // Repeated values create ties; both signs exercise repetition scaling.
    logits[i] = float(int((i * 37) % 101) - 50) * 0.13f;
  }
  if (n >= 2) {
    logits[0] = 9.0f;
    logits[1] = 8.0f;
  }
  if (n > 7) logits[3] = logits[4];
  const auto original = logits;
  std::vector<uint32_t> identity(n);
  for (uint32_t i = 0; i < n; ++i) identity[i] = i;
  auto sparse = sample_dist(logits, {}, p, seen);
  auto fallback = sample_dist(logits, identity, p, seen);
  assert(sparse.items == fallback.items);
  assert(logits == original);
}

int main() {
  const std::unordered_set<uint32_t> seen{0, 3, 4, 17, 1000000};
  for (size_t n : {1, 17, 2047, 2048, 2049, 4097}) {
    SampleParams p;
    p.repetition = 1.7f;
    p.presence = 0.23f;
    compare(n, p, seen); // greedy
    compare(n, p, {});
    p.temperature = 0.8f; p.topK = 20;
    compare(n, p, seen);
    compare(n, p, {});
    p.presence = 0.0f;
    compare(n, p, seen); // repetition only
    compare(n, p, {});
    p.repetition = 1.0f; p.presence = 0.4f;
    compare(n, p, seen); // presence only
    compare(n, p, {});
    p.repetition = 0.65f;
    compare(n, p, seen); // both
    compare(n, p, {});
    p.topP = 0.83f; p.minP = 0.025f;
    compare(n, p, seen);
    compare(n, p, {});
    p.topP = 1.0f; p.minP = 0.0f; p.topK = 300;
    compare(n, p, seen); // larger than the AVX top-k fast-path limit
    compare(n, p, {});
    p.topK = 0;
    compare(n, p, seen); // default top-k
    compare(n, p, {});
  }
}
'''


class SamplerPenaltyTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("c++"), "C++ compiler unavailable")
    def test_sparse_and_mapped_penalties_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            source = tmp / "test.cpp"
            source.write_text(CPP)
            binary = tmp / "test_sampler"
            subprocess.run([
                shutil.which("c++"), "-std=c++20", "-O2", "-I", str(ROOT / "src"),
                str(source), str(ROOT / "src" / "sampler.cpp"), "-o", str(binary),
            ], check=True)
            env = os.environ.copy()
            env.pop("HX_SCALAR", None)
            subprocess.run([str(binary)], check=True, env=env)
            subprocess.run([str(binary)], check=True, env={**os.environ,
                                                           "HX_SCALAR": "1"})


if __name__ == "__main__":
    unittest.main()
