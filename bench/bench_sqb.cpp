// B1 microbenchmark: gemv_sq_b scaling on real Qwen4 SQ4 dense shape (rows=16384, K=2048).
// Rotates across 4 independent weight buffers (~71 MB total > APU cache) for cold DRAM readings.
#include "../src/vk.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

struct GemvSqBPush {
  uint64_t w, a8, scaleOut, out_, actExp, cntBuf, offBuf;
  uint32_t K, rowsPerExpert, a8Stride, outStride, T;
};

int main() {
  const uint32_t rows = 16384, K = 2048, BB = 17, blocks = K / 32;
  const uint32_t a8Stride = 4608, T_MAX = 5, NROT = 4;
  const uint64_t wBytes = uint64_t(rows) * blocks * BB;
  vk::Gpu gpu;

  std::vector<vk::Buffer> wBufs;
  std::vector<uint8_t> initW(wBytes);
  std::mt19937 rng(42);
  for (uint64_t i = 0; i < wBytes; i += 4) {
    uint32_t v = rng();
    if (i + 4 <= wBytes) *reinterpret_cast<uint32_t *>(&initW[i]) = v;
  }
  for (uint32_t r = 0; r < NROT; ++r) {
    vk::Buffer b = gpu.alloc(wBytes, "w_sq4");
    gpu.upload(b, 0, initW.data(), wBytes);
    wBufs.push_back(b);
  }
  vk::Buffer a8 = gpu.alloc(uint64_t(T_MAX) * a8Stride, "a8");
  vk::Buffer sc = gpu.alloc(uint64_t(rows) * 2, "scaleOut");
  vk::Buffer out = gpu.alloc(uint64_t(T_MAX) * rows * 4, "out");
  gpu.fill_zero(a8); // n=0 sparse count
  std::vector<uint16_t> ones(rows, 0x3C00u);
  gpu.upload(sc, 0, ones.data(), ones.size() * 2);
  gpu.fill_zero(out);

  auto runCfg = [&](uint32_t lanes, uint32_t maxT, const char *tag) {
    auto pipe = gpu.pipeline("build/spv/gemv_sq_b.spv", sizeof(GemvSqBPush), {4u, lanes, maxT});
    uint32_t groups = (rows + (lanes == 16 ? 7u : 3u)) / (lanes == 16 ? 8u : 4u);
    double t1 = 0;
    for (uint32_t t = 1; t <= T_MAX; ++t) {
      if (t > maxT) continue;
      // Warmup
      gpu.begin();
      for (uint32_t i = 0; i < NROT; ++i) {
        GemvSqBPush p{wBufs[i].address, a8.address, sc.address, out.address, 0, 0, 0, K, rows, a8Stride, rows, t};
        gpu.dispatch(pipe, p, groups, 1);
      }
      gpu.submit_wait();

      double best = 1e9;
      for (int it = 0; it < 10; ++it) {
        gpu.begin();
        gpu.write_ts(0);
        for (uint32_t rep = 0; rep < 2; ++rep) {
          for (uint32_t i = 0; i < NROT; ++i) {
            GemvSqBPush p{wBufs[i].address, a8.address, sc.address, out.address, 0, 0, 0, K, rows, a8Stride, rows, t};
            gpu.dispatch(pipe, p, groups, 1);
          }
        }
        gpu.write_ts(1);
        gpu.submit_wait();
        auto ns = gpu.read_ts(2);
        best = std::min(best, ns[1] / 1e3 / double(2 * NROT));
      }
      if (t == 1) t1 = best;
      double gbps = double(wBytes) / (best * 1e-6) / 1e9;
      std::printf("%-18s L=%2u MAX_T=%u T=%u: %7.1f us (%5.1f GB/s weights, %+6.1f us vs T=1)\n",
                  tag, lanes, maxT, t, best, gbps, best - t1);
    }
  };

  runCfg(32, 8, "current_MaxV8");
  runCfg(32, 5, "MAX_T=5");
  runCfg(16, 8, "L16_MaxV8");
  runCfg(16, 5, "L16_MAX_T=5");
  for (uint32_t t = 2; t <= 5; ++t) {
    auto pipe = gpu.pipeline("build/spv/gemv_sq_b.spv", sizeof(GemvSqBPush), {4u, 32u, t});
    uint32_t groups = (rows + 3u) / 4u;
    double best = 1e9;
    for (int it = 0; it < 10; ++it) {
      gpu.begin();
      gpu.write_ts(0);
      for (uint32_t rep = 0; rep < 2; ++rep)
        for (uint32_t i = 0; i < NROT; ++i) {
          GemvSqBPush p{wBufs[i].address, a8.address, sc.address, out.address, 0, 0, 0, K, rows, a8Stride, rows, t};
          gpu.dispatch(pipe, p, groups, 1);
        }
      gpu.write_ts(1);
      gpu.submit_wait();
      auto ns = gpu.read_ts(2);
      best = std::min(best, ns[1] / 1e3 / double(2 * NROT));
    }
    std::printf("%-18s L=32 MAX_T=%u T=%u: %7.1f us (%5.1f GB/s weights)\n",
                "exact_T", t, t, best, double(wBytes) / (best * 1e-6) / 1e9);
  }
  return 0;
}
