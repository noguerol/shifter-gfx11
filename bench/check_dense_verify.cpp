// Standalone regression for attn_dec's Z-grid row addressing.
// Example (from the repository root):
//   c++ -std=c++20 -O2 bench/check_dense_verify.cpp build/vk.o -lvulkan -o build/check_dense_verify
//   build/check_dense_verify build/spv/attn_dec.spv
#include "../src/vk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>

struct AttnPush {
  uint64_t q, kcache, vcache, part;
  uint32_t nh, nkv, n, capacity, chunks;
};
static_assert(sizeof(AttnPush) == 56);

static uint16_t half(float x) {
  _Float16 h = static_cast<_Float16>(x);
  uint16_t u;
  std::memcpy(&u, &h, sizeof u);
  return u;
}
static void fail(uint32_t kvq, uint32_t width, uint32_t n,
                 uint32_t row, uint32_t slot, const char *what) {
  std::fprintf(stderr, "%s: kv=%u width=%u n=%u row=%u slot=%u\n",
               what, kvq, width, n, row, slot);
  std::exit(1);
}

int main(int argc, char **argv) {
  const char *spv = argc > 1 ? argv[1] : "build/spv/attn_dec.spv";
  constexpr uint32_t NH = 16, NKV = 2, CAP = 2051, ROWS = 8;
  constexpr uint32_t PITCH_CHUNKS = (CAP + 127) / 128, STRIDE = PITCH_CHUNKS * 258;
  constexpr float SENTINEL = -9137.25f;
  const uint32_t lens[] = {1, 15, 16, 17, 127, 128, 129, 2044, 2045, 2046, 2047,
                           2048, 2049, 2050};
  const uint32_t widths[] = {2, 3, 4, 5, 6, 7, 8};
  try {
    vk::Gpu gpu;
    vk::Buffer q = gpu.alloc(size_t(ROWS) * NH * 256 * sizeof(float), "verify q");
    const size_t row_bytes[3] = {512, 272, 144};
    for (uint32_t mode = 0; mode < 3; ++mode) {
      const size_t kv_bytes = size_t(NKV) * CAP * row_bytes[mode];
      vk::Buffer kv = gpu.alloc(kv_bytes * 2, "verify kv");
      vk::Buffer part = gpu.alloc(size_t(ROWS) * NH * STRIDE * sizeof(float), "verify partials");
      std::vector<float> qh(size_t(ROWS) * NH * 256);
      for (size_t i = 0; i < qh.size(); ++i)
        qh[i] = float(int((i * 37 + i / 11) % 101) - 50) * 0.013f;
      gpu.upload(q, 0, qh.data(), qh.size() * sizeof(float));

      std::vector<uint8_t> bytes(kv_bytes * 2, 0);
      for (uint32_t which = 0; which < 2; ++which) {
        const size_t base = which ? kv_bytes : 0;
        for (uint32_t t = 0; t < NKV * CAP; ++t) {
          uint8_t *r = bytes.data() + base + size_t(t) * row_bytes[mode];
          for (uint32_t d = 0; d < 256; ++d) {
            int code = int((t * 13 + d * 7 + which * 19) % 31) - 15;
            if (mode == 0) {
              uint16_t h = half(float(code) * 0.018f);
              std::memcpy(r + d * 2, &h, 2);
            } else if (mode == 1) {
              r[d] = uint8_t(int8_t(code * 7));
            } else {
              uint32_t nib = uint32_t(1 + (code + 15) * 14 / 30);
              r[d / 2] |= uint8_t(nib << ((d & 1) * 4));
            }
          }
          if (mode != 0) {
            size_t so = mode == 1 ? 256 : 128;
            for (uint32_t b = 0; b < 8; ++b) {
              uint16_t h = half(0.35f + 0.01f * float((t + b + which) % 9));
              std::memcpy(r + so + b * 2, &h, 2);
            }
          }
        }
      }
      gpu.upload(kv, 0, bytes.data(), bytes.size());
      auto pipe = gpu.pipeline(spv, sizeof(AttnPush), {mode});
      for (uint32_t width : widths) for (uint32_t n : lens) {
        if (n + width - 1 > CAP) continue;
        const uint32_t maxChunks = (n + width - 2) / 128 + 1;
        std::vector<float> sent(size_t(ROWS) * NH * STRIDE, SENTINEL), multi(sent.size());
        gpu.upload(part, 0, sent.data(), sent.size() * sizeof(float));
        AttnPush p{q.address, kv.address, kv.address + kv_bytes, part.address,
                   NH, NKV, n, CAP, maxChunks};
        gpu.begin();
        gpu.dispatch(pipe, p, NKV, maxChunks, width);
        gpu.submit_wait();
        gpu.download(part, 0, multi.data(), multi.size() * sizeof(float));

        std::vector<float> independent(sent.size(), SENTINEL);
        gpu.upload(part, 0, independent.data(), independent.size() * sizeof(float));
        const uint32_t pitch = maxChunks * 258;
        gpu.begin();
        for (uint32_t row = 0; row < width; ++row) {
          AttnPush one{q.address + uint64_t(row) * NH * 256 * 4,
                       kv.address, kv.address + kv_bytes,
                       part.address + uint64_t(row) * NH * pitch * 4,
                       NH, NKV, n + row, CAP, maxChunks};
          gpu.dispatch(pipe, one, NKV, (n + row + 127) / 128);
        }
        gpu.submit_wait();
        gpu.download(part, 0, independent.data(), independent.size() * sizeof(float));
        for (uint32_t row = 0; row < width; ++row) {
          uint32_t chunks = (n + row + 127) / 128;
          for (uint32_t h = 0; h < NH; ++h) for (uint32_t c = 0; c < maxChunks; ++c) {
            const size_t off = size_t(row) * NH * pitch + size_t(h) * pitch + size_t(c) * 258;
            for (uint32_t x = 0; x < 258; ++x) {
              if (c < chunks) {
                if (std::memcmp(&multi[off + x], &independent[off + x], sizeof(float)))
                  fail(mode, width, n, row, c * 258 + x, "bitwise mismatch");
                if (!std::isfinite(multi[off + x]) || multi[off + x] == SENTINEL)
                  fail(mode, width, n, row, c * 258 + x, "invalid or missing output");
              } else if (multi[off + x] != SENTINEL || independent[off + x] != SENTINEL) {
                fail(mode, width, n, row, c * 258 + x, "sentinel");
              }
            }
            if (c < chunks && !(multi[off + 1] > 0.0f))
              fail(mode, width, n, row, c, "denominator");
          }
        }
      }
      gpu.free(part);
      gpu.free(kv);
      std::printf("KV mode %u passed\n", mode);
    }
    gpu.free(q);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "check_dense_verify: %s\n", e.what());
    return 1;
  }
  return 0;
}
