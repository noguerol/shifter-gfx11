// Standalone Vulkan unit test & bandwidth bench for qwen4_hc_up_mix_dec_i4.spv (R2: 168 -> 84 MB/tok).
#include "../src/vk.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct HcUpMixPush {
  uint64_t w, a8, scaleOut, xn, out_;
  uint32_t H, pad_;
};

static inline uint16_t f32_to_bf16(float f) {
  uint32_t u; std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f;
}
static inline uint16_t f32_to_f16(float f) {
  uint32_t x; std::memcpy(&x, &f, 4);
  uint32_t s = (x >> 16) & 0x8000u;
  int32_t e = int32_t((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t m = x & 0x7FFFFFu;
  if (e <= 0) return uint16_t(s);
  if (e >= 31) return uint16_t(s | 0x7C00u);
  return uint16_t(s | (uint32_t(e) << 10) | (m >> 13));
}
static inline float f16_to_f32(uint16_t h) {
  uint32_t s = (uint32_t(h) & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 0x1Fu;
  uint32_t m = h & 0x3FFu;
  if (e == 0) { float r; std::memcpy(&r, &s, 4); return r; }
  uint32_t x = s | ((e - 15 + 127) << 23) | (m << 13);
  float r; std::memcpy(&r, &x, 4); return r;
}

int main() {
  const uint32_t H = 2048, BT = 1, A8_CODES = 512, A8_REC = 768, K = 256;
  std::mt19937 rng(77);
  std::vector<uint8_t> W(size_t(4 * H) * (K / 2), 0);
  std::vector<uint16_t> sc(4 * H);
  std::uniform_int_distribution<int> nib(-8, 7);
  std::uniform_real_distribution<float> sd(0.005f, 0.05f);
  for (uint32_t r = 0; r < 4 * H; ++r) {
    sc[r] = f32_to_bf16(sd(rng));
    for (uint32_t c = 0; c < K; c += 2) {
      uint8_t lo = uint8_t(nib(rng) + 8);
      uint8_t hi = uint8_t(nib(rng) + 8);
      W[size_t(r) * (K / 2) + (c >> 1)] = uint8_t(lo | (hi << 4));
    }
  }
  std::vector<uint8_t> a8(BT * A8_REC, 0);
  std::uniform_int_distribution<int> i8(-127, 127);
  float aScale = 0.02f; uint32_t nOut = 3;
  std::memcpy(a8.data() + 0, &aScale, 4);
  std::memcpy(a8.data() + 4, &nOut, 4);
  for (uint32_t j = 0; j < nOut; ++j) {
    uint32_t col = 17 + j * 83; float val = (j % 2 ? -1.5f : 2.1f);
    std::memcpy(a8.data() + (2 + j) * 4, &col, 4);
    std::memcpy(a8.data() + (34 + j) * 4, &val, 4);
  }
  for (uint32_t k = 0; k < K; ++k) reinterpret_cast<int8_t *>(a8.data() + A8_CODES)[k] = int8_t(i8(rng));

  std::vector<uint16_t> xn(size_t(BT * 4) * H);
  std::uniform_real_distribution<float> xd(-1.0f, 1.0f);
  for (auto &v : xn) v = f32_to_f16(xd(rng));

  vk::Gpu gpu;
  vk::Buffer wBuf = gpu.alloc(W.size(), "w4");
  vk::Buffer sBuf = gpu.alloc(sc.size() * 2, "sc");
  vk::Buffer aBuf = gpu.alloc(a8.size(), "a8");
  vk::Buffer xBuf = gpu.alloc(xn.size() * 2, "xn");
  vk::Buffer oBuf = gpu.alloc(BT * H * 4, "out");
  gpu.upload(wBuf, 0, W.data(), W.size());
  gpu.upload(sBuf, 0, sc.data(), sc.size() * 2);
  gpu.upload(aBuf, 0, a8.data(), a8.size());
  gpu.upload(xBuf, 0, xn.data(), xn.size() * 2);

  auto pipe = gpu.pipeline("build/spv/qwen4_hc_up_mix_dec_i4.spv", sizeof(HcUpMixPush), {BT, 1u, A8_REC});
  HcUpMixPush p{wBuf.address, aBuf.address, sBuf.address, xBuf.address, oBuf.address, H, 0u};
  gpu.begin();
  gpu.dispatch(pipe, p, H / 8u, 1u);
  gpu.host_barrier();
  gpu.submit_wait();

  std::vector<float> got(H);
  gpu.download(oBuf, 0, got.data(), H * 4);

  float maxAbs = 0.0f;
  for (uint32_t c = 0; c < H; ++c) {
    float sum = 0.0f;
    for (uint32_t s = 0; s < 4; ++s) {
      uint32_t r = s * H + c;
      int acc = 0;
      for (uint32_t k = 0; k < K; ++k) {
        uint8_t b = W[size_t(r) * (K / 2) + (k >> 1)];
        int wv = int((k & 1) ? (b >> 4) : (b & 0xF)) - 8;
        int xv = int(reinterpret_cast<const int8_t *>(a8.data() + A8_CODES)[k]);
        acc += wv * xv;
      }
      float sparse = 0.0f;
      for (uint32_t j = 0; j < nOut; ++j) {
        uint32_t col; float val;
        std::memcpy(&col, a8.data() + (2 + j) * 4, 4);
        std::memcpy(&val, a8.data() + (34 + j) * 4, 4);
        uint8_t b = W[size_t(r) * (K / 2) + (col >> 1)];
        int wv = int((col & 1) ? (b >> 4) : (b & 0xF)) - 8;
        sparse += float(wv) * val;
      }
      float g = (float(acc) * aScale + sparse) * bf16_to_f32(sc[r]);
      float xv = f16_to_f32(xn[s * H + c]);
      sum += xv / (1.0f + std::exp(-g));
    }
    maxAbs = std::max(maxAbs, std::fabs(got[c] - 0.25f * sum));
  }
  bool ok = (maxAbs < 1e-4f);
  std::printf("qwen4_hc_up_mix_dec_i4 BT=1 parity: maxAbs=%.3e %s\n", maxAbs, ok ? "PASS" : "FAIL");

  // Also benchmark cold throughput (40 calls x 2 sublayers = 80 matrices? Use 1 matrix repeated for warm microbench, report MB/s)
  double best = 1e9;
  for (int it = 0; it < 20; ++it) {
    gpu.begin(); gpu.write_ts(0);
    for (int r = 0; r < 16; ++r) gpu.dispatch(pipe, p, H / 8u, 1u);
    gpu.write_ts(1); gpu.submit_wait();
    best = std::min(best, gpu.read_ts(2)[1] / 1e3 / 16.0);
  }
  double mb = double(W.size()) / 1e6;
  std::printf("qwen4_hc_up_mix_dec_i4 (%.2f MB): %.2f us/layer (%.1f GB/s, saves ~%.2f ms/tok across 80 sublayers)\n",
              mb, best, (mb / 1e3) / (best * 1e-6), 80.0 * mb / 103.0);
  return ok ? 0 : 1;
}
