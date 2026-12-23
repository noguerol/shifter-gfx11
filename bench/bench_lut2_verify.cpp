// Standalone Vulkan unit test: gemv_lut2_b.spv (EXACT_T=1..5) vs exact CPU reference.
#include "../src/vk.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct GemvSqBPush {
  uint64_t w, a8, scaleOut, out_, actExp, cntBuf, offBuf;
  uint32_t K, rowsPerExpert, a8Stride, outStride, T;
};

static inline uint16_t f32_to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

int main() {
  const uint32_t rows = 128, K = 2048, groups = K / 32u, wordsPerRow = K / 16u;
  const uint32_t A8_CODES = 512u;
  const uint32_t recStride = A8_CODES + K;
  static constexpr int8_t kLut[4] = {-127, -38, 38, 127};

  std::mt19937 rng(12345);
  std::vector<uint32_t> W(rows * wordsPerRow);
  std::vector<uint16_t> sc(rows * groups);
  for (auto &x : W) x = rng();
  std::uniform_real_distribution<float> scDist(-0.05f, 0.05f);
  for (auto &s : sc) s = f32_to_bf16(scDist(rng));

  const uint32_t maxT = 5;
  std::vector<uint8_t> a8Host(maxT * recStride, 0);
  std::uniform_int_distribution<int> i8Dist(-127, 127);
  std::uniform_real_distribution<float> fDist(-2.0f, 2.0f);
  for (uint32_t t = 0; t < maxT; ++t) {
    uint8_t *rec = a8Host.data() + t * recStride;
    float aScale = 0.01f * float(t + 1);
    std::memcpy(rec + 0, &aScale, 4);
    uint32_t nOut = (t % 2 == 0) ? 4u : 0u;
    std::memcpy(rec + 4, &nOut, 4);
    for (uint32_t j = 0; j < nOut; ++j) {
      uint32_t col = (j * 511u + t * 17u) % K;
      float val = fDist(rng);
      std::memcpy(rec + (2u + j) * 4u, &col, 4);
      std::memcpy(rec + (34u + j) * 4u, &val, 4);
    }
    int8_t *codes = reinterpret_cast<int8_t *>(rec + A8_CODES);
    for (uint32_t k = 0; k < K; ++k) codes[k] = int8_t(i8Dist(rng));
  }

  vk::Gpu gpu;
  vk::Buffer wBuf = gpu.alloc(W.size() * 4, "w");
  vk::Buffer sBuf = gpu.alloc(sc.size() * 2, "sc");
  vk::Buffer aBuf = gpu.alloc(a8Host.size(), "a8");
  vk::Buffer outBuf = gpu.alloc(maxT * rows * 4, "out");
  gpu.upload(wBuf, 0, W.data(), W.size() * 4);
  gpu.upload(sBuf, 0, sc.data(), sc.size() * 2);
  gpu.upload(aBuf, 0, a8Host.data(), a8Host.size());

  bool allOk = true;
  for (uint32_t T = 1; T <= 5; ++T) {
    gpu.fill_zero(outBuf);
    auto pipe = gpu.pipeline("build/spv/gemv_lut2_b.spv", sizeof(GemvSqBPush), {T});
    GemvSqBPush p{wBuf.address, aBuf.address, sBuf.address, outBuf.address,
                  0, 0, 0, K, rows, recStride, rows, T};
    gpu.begin();
    gpu.dispatch(pipe, p, (rows + 3u) / 4u, 1u);
    gpu.host_barrier();
    gpu.submit_wait();

    std::vector<float> got(T * rows);
    gpu.download(outBuf, 0, got.data(), got.size() * 4);

    float maxAbs = 0.0f, maxRel = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
      const uint8_t *rec = a8Host.data() + t * recStride;
      float aScale; uint32_t nOut;
      std::memcpy(&aScale, rec + 0, 4);
      std::memcpy(&nOut, rec + 4, 4);
      const int8_t *xc = reinterpret_cast<const int8_t *>(rec + A8_CODES);
      for (uint32_t r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (uint32_t g = 0; g < groups; ++g) {
          float sg = bf16_to_f32(sc[r * groups + g]);
          int d = 0;
          for (uint32_t j = 0; j < 32u; ++j) {
            uint32_t word = W[r * wordsPerRow + g * 2u + (j >> 4u)];
            uint32_t code = (word >> ((j & 15u) * 2u)) & 3u;
            d += int(kLut[code]) * int(xc[g * 32u + j]);
          }
          acc += double(d) * double(sg);
        }
        double ref = acc * double(aScale);
        for (uint32_t j = 0; j < nOut; ++j) {
          uint32_t col; float val;
          std::memcpy(&col, rec + (2u + j) * 4u, 4);
          std::memcpy(&val, rec + (34u + j) * 4u, 4);
          uint32_t word = W[r * wordsPerRow + (col >> 4u)];
          uint32_t code = (word >> ((col & 15u) * 2u)) & 3u;
          float sg = bf16_to_f32(sc[r * groups + (col >> 5u)]);
          ref += double(kLut[code]) * double(sg) * double(val);
        }
        float diff = std::fabs(got[t * rows + r] - float(ref));
        float rel = diff / std::max(1.0f, std::fabs(float(ref)));
        maxAbs = std::max(maxAbs, diff);
        maxRel = std::max(maxRel, rel);
      }
    }
    bool ok = (maxRel < 1e-4f);
    allOk = allOk && ok;
    std::printf("gemv_lut2_b EXACT_T=%u: maxAbs=%.3e maxRel=%.3e %s\n", T, maxAbs, maxRel, ok ? "PASS" : "FAIL");
  }
  return allOk ? 0 : 1;
}
