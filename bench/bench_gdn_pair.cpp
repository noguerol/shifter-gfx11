// Compare baseline and candidate SPIR-V built from gdn_rec_s.comp.
// Build with c++ -O2 -std=c++20 bench/bench_gdn_pair.cpp build/vk.o -lvulkan -o build/bench_gdn_pair
#include "../src/vk.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

struct GdnPush {
  uint64_t qkv, ab, alog, dtb, stateIn, stateOut, out_, normW, gate;
  uint32_t qkHeads, vHeads, T, C, gateStride;
  float eps;
};
static_assert(sizeof(GdnPush) == 96);

static bool finite(const std::vector<float>& v) {
  return std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}
static bool equal_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s reference_gdn_rec_s.spv candidate_gdn_rec_s.spv\n", argv[0]);
    return 2;
  }
  constexpr uint32_t qkHeads = 16, vHeads = 32, C = 8192, batches = 7, dispatches = 128;
  constexpr size_t stateCount = size_t(vHeads) * 16384;
  std::mt19937 rng(0x47444e31u);
  std::uniform_real_distribution<float> dist(-0.02f, 0.02f);
  auto fill = [&](std::vector<float>& x) { for (float& v : x) { do { v = dist(rng); } while (v == 0.0f); } };
  vk::Gpu gpu;
  vk::Buffer qkv = gpu.alloc(size_t(8) * C * 4, "gdn-qkv");
  vk::Buffer ab = gpu.alloc(size_t(8) * 2 * vHeads * 4, "gdn-ab");
  vk::Buffer alog = gpu.alloc(vHeads * 4, "gdn-alog");
  vk::Buffer dtb = gpu.alloc(vHeads * 4, "gdn-dtb");
  vk::Buffer si = gpu.alloc(stateCount * 4, "gdn-state-in");
  vk::Buffer so[2] = {gpu.alloc(stateCount * 4, "gdn-state-a"), gpu.alloc(stateCount * 4, "gdn-state-b")};
  vk::Buffer out[2] = {gpu.alloc(size_t(8) * vHeads * 128 * 4, "gdn-out-a"), gpu.alloc(size_t(8) * vHeads * 128 * 4, "gdn-out-b")};
  vk::Buffer norm = gpu.alloc(256 * 2, "gdn-norm-bf16");
  vk::Buffer gate = gpu.alloc(size_t(8) * vHeads * 128 * 4, "gdn-gate");
  std::vector<float> hqkv(size_t(8) * C), hab(size_t(8) * 2 * vHeads), halog(vHeads), hdtb(vHeads), hstate(stateCount), hgate(size_t(8) * vHeads * 128);
  fill(hqkv); fill(hab); fill(hstate); fill(hgate);
  for (auto& x : halog) x = 0.01f + std::fabs(dist(rng));
  for (auto& x : hdtb) x = dist(rng);
  gpu.upload(qkv, 0, hqkv.data(), hqkv.size() * 4);
  gpu.upload(ab, 0, hab.data(), hab.size() * 4);
  gpu.upload(alog, 0, halog.data(), halog.size() * 4);
  gpu.upload(dtb, 0, hdtb.data(), hdtb.size() * 4);
  gpu.upload(si, 0, hstate.data(), hstate.size() * 4);
  gpu.upload(gate, 0, hgate.data(), hgate.size() * 4);
  std::array<uint16_t, 256> normBits{}; normBits.fill(0x3f80u); // BF16 1.0
  gpu.upload(norm, 0, normBits.data(), sizeof(normBits));
  int fails = 0;
  for (uint32_t mode : {0u, 1u}) {
    std::printf("QWEN4=%u\n", mode);
    auto pa = gpu.pipeline(argv[1], sizeof(GdnPush), {mode});
    auto pb = gpu.pipeline(argv[2], sizeof(GdnPush), {mode});
    for (uint32_t T : {1u, 4u, 8u}) for (bool withOut : {false, true}) {
      GdnPush p[2]{};
      for (int n = 0; n < 2; ++n) p[n] = {qkv.address, ab.address, alog.address, dtb.address, si.address,
        so[n].address, withOut ? out[n].address : 0, norm.address, gate.address,
        qkHeads, vHeads, T, C, vHeads * 128, 1.0e-5f};
      auto run = [&](const vk::Pipeline& pipe, const GdnPush& pc, uint32_t count) {
        gpu.begin();
        for (uint32_t i = 0; i < count; ++i) { gpu.dispatch(pipe, pc, vHeads); gpu.barrier(); }
        gpu.submit_wait();
      };
      // Correctness uses identical independent input and freshly overwritten destination allocations.
      run(pa, p[0], 1); run(pb, p[1], 1);
      std::vector<float> sa(stateCount), sb(stateCount), oa(withOut ? size_t(T) * vHeads * 128 : 0), ob(oa.size());
      gpu.download(so[0], 0, sa.data(), sa.size() * 4);
      gpu.download(so[1], 0, sb.data(), sb.size() * 4);
      if (withOut) {
        gpu.download(out[0], 0, oa.data(), oa.size() * 4);
        gpu.download(out[1], 0, ob.data(), ob.size() * 4);
      }
      bool ok = finite(sa) && finite(sb) && equal_bits(sa, sb);
      if (withOut) ok = ok && std::any_of(oa.begin(), oa.end(), [](float x) { return x != 0; }) && finite(oa) && finite(ob) && equal_bits(oa, ob);
      std::printf("T=%u out=%s correctness %s\n", T, withOut ? "yes" : "no", ok ? "OK" : "FAIL");
      fails += !ok;
      // Warm up both pipelines; then alternate order to reduce drift.
      run(pa, p[0], dispatches); run(pb, p[1], dispatches);
      std::array<double, batches> ta{}, tb{};
      for (uint32_t b = 0; b < batches; ++b) {
        auto measure = [&](const vk::Pipeline& pipe, const GdnPush& pc) {
          const auto start = std::chrono::steady_clock::now();
          run(pipe, pc, dispatches);
          const auto stop = std::chrono::steady_clock::now();
          return std::chrono::duration<double, std::micro>(stop - start).count() / dispatches;
        };
        if ((b & 1u) == 0) { ta[b] = measure(pa, p[0]); tb[b] = measure(pb, p[1]); }
        else { tb[b] = measure(pb, p[1]); ta[b] = measure(pa, p[0]); }
      }
      auto median = [](auto x) { std::sort(x.begin(), x.end()); return x[x.size() / 2]; };
      std::printf("T=%u out=%s median wall us/dispatch: A %.3f B %.3f\n", T, withOut ? "yes" : "no", median(ta), median(tb));
    }
  }
  return fails ? 1 : 0;
}
