// Batched INT8 GEMV scaling with T (gemv_i8_b): one weight read, T activation records.
// Reports microseconds per call for BT = 1..4 at the gdn.in shape (rows 16384, K 2048).
#include "../src/vk.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>

struct Push { uint64_t w, a8, scaleOut, out_; uint32_t K, rows, a8Stride, outStride; };

int main() {
  const uint32_t rows = 16384, K = 2048, stride = 4608, BT_MAX = 4;
  vk::Gpu gpu;
  std::vector<vk::Pipeline> pipes;
  for (uint32_t bt = 1; bt <= BT_MAX; ++bt) pipes.push_back(gpu.pipeline("build/spv/gemv_i8_b.spv", sizeof(Push), {bt}));
  vk::Buffer w = gpu.alloc(uint64_t(rows) * K, "w"), a8 = gpu.alloc(uint64_t(BT_MAX) * stride, "a8"),
            sc = gpu.alloc(rows * 2, "sc"), out = gpu.alloc(uint64_t(BT_MAX) * rows * 4, "out");
  gpu.fill_zero(w); gpu.fill_zero(a8); gpu.fill_zero(sc); gpu.fill_zero(out);
  for (uint32_t bt = 1; bt <= BT_MAX; ++bt) {
    Push p{w.address, a8.address, sc.address, out.address, K, rows, stride, rows};
    double best = 1e9;
    for (int it = 0; it < 10; ++it) {
      gpu.begin();
      gpu.write_ts(0);
      for (int r = 0; r < 10; ++r) gpu.dispatch(pipes[bt - 1], p, rows / 4);
      gpu.write_ts(1);
      gpu.submit_wait();
      auto ns = gpu.read_ts(2);
      best = std::min(best, ns[1] / 1e3 / 10.0);
    }
    static double base = 0;
    if (bt == 1) base = best;
    std::printf("gemv_i8_b  T=%u: %7.1f us per call (%.1f GB/s of weights, %+.1f us vs T=1)\n", bt, best,
                double(rows) * K / (best * 1e-6) / 1e9, best - base);
  }
  return 0;
}
