// 1A feasibility microbenchmark: 2-bit packed affine vs 4-entry LUT GEMV on gfx1150.
// Rotates across 8 independent weight buffers (~67 MB total > APU cache) for cold DRAM readings.
#include "../src/vk.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

struct Push {
  uint64_t w, a8, scaleOut, out_;
  uint32_t K, rows;
};

int main() {
  const uint32_t rows = 16384, K = 2048, NROT = 8;
  const uint64_t wBytes = uint64_t(rows) * (K / 4u); // 2 bpw = 8.39 MB/buffer -> 67.1 MB total
  vk::Gpu gpu;
  std::vector<vk::Buffer> wBufs;
  std::vector<uint8_t> initW(wBytes);
  std::mt19937 rng(99);
  for (uint64_t i = 0; i < wBytes; i += 4) *reinterpret_cast<uint32_t *>(&initW[i]) = rng();
  for (uint32_t i = 0; i < NROT; ++i) {
    vk::Buffer b = gpu.alloc(wBytes, "w_2b");
    gpu.upload(b, 0, initW.data(), wBytes);
    wBufs.push_back(b);
  }
  vk::Buffer a8 = gpu.alloc(K, "a8");
  vk::Buffer sc = gpu.alloc(rows * 4, "sc");
  vk::Buffer out = gpu.alloc(rows * 4, "out");
  gpu.fill_zero(a8);
  gpu.fill_zero(sc);
  gpu.fill_zero(out);

  for (uint32_t mode = 0; mode <= 1; ++mode) {
    auto pipe = gpu.pipeline("build/spv/bench_lut2b.spv", sizeof(Push), {mode});
    // Warmup
    gpu.begin();
    for (uint32_t i = 0; i < NROT; ++i) {
      Push p{wBufs[i].address, a8.address, sc.address, out.address, K, rows};
      gpu.dispatch(pipe, p, rows / 4u, 1u);
    }
    gpu.submit_wait();

    double best = 1e9;
    for (int it = 0; it < 12; ++it) {
      gpu.begin();
      gpu.write_ts(0);
      for (uint32_t i = 0; i < NROT; ++i) {
        Push p{wBufs[i].address, a8.address, sc.address, out.address, K, rows};
        gpu.dispatch(pipe, p, rows / 4u, 1u);
      }
      gpu.write_ts(1);
      gpu.submit_wait();
      best = std::min(best, gpu.read_ts(2)[1] / 1e3 / double(NROT));
    }
    double gbps = double(wBytes) / (best * 1e-6) / 1e9;
    std::printf("%-18s 2.0 bpw (%.2f MB): %6.1f us (%5.1f GB/s weights) | %.2fx faster than SQ4 (177.6 us)\n",
                mode == 0 ? "affine_2b_dp4a" : "lut4_2b_dp4a",
                double(wBytes) / 1e6, best, gbps, 177.6 / best);
  }
  return 0;
}
