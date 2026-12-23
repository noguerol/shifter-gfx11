// Microbenchmark for quant.comp (quant_h_8192, the hc.quant0 stage = 250 ms @ 4K prefill).
// Measures real ms and effective GB/s (x read + out write) at T=4096, K=8192.
#include "../src/vk.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct QuantPush {
  uint64_t x, signs, scaleIn, sel, scaleMap, tok, out_;
  uint32_t K, xStride, rowBase, rowStride, outStride;
  float beta, lb;
};

int main() {
  const uint32_t T = 4096, K = 8192, Rec8k = 8704; // 512 header (A8_CODES) + 8192 codes
  vk::Gpu gpu;
  auto pipe = gpu.pipeline("build/spv/quant.spv", sizeof(QuantPush), {512u, 0u, 1u, 512u, 1u});
  auto pipeNoRot = gpu.pipeline("build/spv/quant.spv", sizeof(QuantPush), {512u, 0u, 1u, 512u, 1u});
  vk::Buffer x = gpu.alloc(uint64_t(T) * K * 2u, "x_fp16");
  vk::Buffer signs = gpu.alloc(uint64_t(K) * 2u, "signs_bf16");
  vk::Buffer out = gpu.alloc(uint64_t(T) * Rec8k + 4096u, "out_a8");
  std::mt19937 rng(123);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<uint16_t> xh(size_t(T) * K);
  for (size_t i = 0; i < xh.size(); ++i) {
    float v = nd(rng);
    uint32_t b; memcpy(&b, &v, 4);
    xh[i] = uint16_t(b >> 16); // bf16-ish finite bits for benchmark traffic
  }
  std::vector<uint16_t> sg(K, 0x3F80u);
  gpu.upload(x, 0, xh.data(), xh.size() * 2u);
  gpu.upload(signs, 0, sg.data(), sg.size() * 2u);
  gpu.fill_zero(out);

  auto run = [&](const char *tag, uint64_t signsAddr) {
    QuantPush p{x.address, signsAddr, 0, 0, 0, 0, out.address, K, K, 0, 0, Rec8k, 0.f, 0.f};
    gpu.begin(); gpu.dispatch(signsAddr ? pipe : pipeNoRot, p, T); gpu.submit_wait();
    double best = 1e9;
    for (int it = 0; it < 10; ++it) {
      gpu.begin(); gpu.write_ts(0);
      gpu.dispatch(signsAddr ? pipe : pipeNoRot, p, T);
      gpu.write_ts(1); gpu.submit_wait();
      best = std::min(best, gpu.read_ts(2)[1] / 1e6);
    }
    double gbps = double(uint64_t(T) * (K * 2u + Rec8k)) / (best * 1e-3) / 1e9;
    std::printf("%-20s T=%u K=%u: %6.2f ms (%5.1f GB/s, x80=%6.1f ms)\n", tag, T, K, best, gbps, best * 80.0);
  };
  run("quant_h_8192 (rot)", signs.address);
  run("quant_h_8192 (norot)", 0ull);
  return 0;
}
