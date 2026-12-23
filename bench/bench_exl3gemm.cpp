// Prefill grouped EXL3 MoE GEMM in isolation (exl3_gemm.comp via indirect dispatch):
//   - routing "real": 8 experts per token, random -> ~256 tokens per expert, 2 tiles each
//   - routing "one"  : every token to one expert (dense mode through the same code path)
//   - routing "frag" : tokens spread so that most tiles are partial (nt < 128)
// Reports ms and TFLOPS per gate GEMM (K = 2048, N = 512, T = 4096 tokens).
#include "../src/vk.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct Exl3GemmPush { uint64_t trellis, a_rec, svh, y, cnt, off, tiles; uint32_t K, N, expertStrideBytes, aStrideB, yStride, yColOff; };

int main(int argc, char **argv) {
  const char *routing = argc > 1 ? argv[1] : "real";
  const char *shape = argc > 2 ? argv[2] : "gate";
  const bool isDown = std::string(shape) == "down";
  const uint32_t T = 4096, K = isDown ? 512u : 2048u, N = isDown ? 2048u : 512u;
  const uint32_t NE = argc > 3 ? uint32_t(std::strtoul(argv[3], nullptr, 10)) : 256u;
  const uint32_t BITS = 3, TOPK = 8, REC = isDown ? 528u : 2064u;
  const uint32_t TM = argc > 4 ? uint32_t(std::strtoul(argv[4], nullptr, 10)) : 128u;
  vk::Gpu gpu;
  auto pipe = gpu.pipeline("build/spv/exl3_gemm.spv", sizeof(Exl3GemmPush), {BITS, TM, 1u});
  const uint64_t expertStride = uint64_t(N) * K * BITS / 8;
  vk::Buffer trellis = gpu.alloc(NE * expertStride, "trellis");
  vk::Buffer aRec = gpu.alloc(uint64_t(T) * TOPK * REC, "a_rec");   // one record per (token, expert) pair
  vk::Buffer y = gpu.alloc(uint64_t(T) * TOPK * N * 2, "y");
  const uint64_t svhBytes = uint64_t(NE) * N * 2u;
  vk::Buffer svh = gpu.alloc(svhBytes, "svh");
  std::vector<uint16_t> svhInit(size_t(NE) * N, 0x3C00u); // FP16 1.0
  gpu.upload(svh, 0, svhInit.data(), svhInit.size() * 2u);
  std::vector<uint8_t> data(size_t(NE) * expertStride);
  std::mt19937 rng(7);
  for (auto &b : data) b = uint8_t(rng());
  gpu.upload(trellis, 0, data.data(), data.size());
  std::vector<uint8_t> rec(size_t(T) * TOPK * REC, 7);
  for (uint32_t r = 0; r < T * TOPK; ++r) { float s = 1.f, b = 0.f; std::memcpy(&rec[size_t(r) * REC], &s, 4); std::memcpy(&rec[size_t(r) * REC + 8], &b, 4); }
  gpu.upload(aRec, 0, rec.data(), rec.size());
  gpu.fill_zero(y);

  // Routing: pairs (token, expert) -> expert lists.
  std::vector<std::vector<uint32_t>> lists(NE);
  std::uniform_int_distribution<int> pick(0, int(NE) - 1);
  std::vector<uint32_t> recOf(size_t(T) * TOPK);
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t k = 0; k < TOPK; ++k) {
      uint32_t r = t * TOPK + k;
      uint32_t e = std::string(routing) == "one" ? 0u : (std::string(routing) == "frag" ? (r % NE) : uint32_t(pick(rng)));
      if (std::string(routing) == "skew") {  // Zipf-like: few hot experts, many cold ones (closer to a real router)
        double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        e = uint32_t(std::min<double>(NE - 1, std::floor(NE * u * u)));
      }
      if (std::string(routing) == "hot8") {  // 8 hot experts take 80% of the traffic
        e = (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < 0.8) ? uint32_t(pick(rng) % 8) : uint32_t(pick(rng));
      }
      recOf[r] = e;
      lists[e].push_back(r);
    }
  std::vector<uint32_t> cnt(NE + 1), off(NE + 1), tiles;
  uint32_t totalTiles = 0;
  for (uint32_t e = 0; e < NE; ++e) {
    cnt[e] = uint32_t(lists[e].size()); off[e] = e ? off[e - 1] + cnt[e - 1] : 0;
    uint32_t tt = (cnt[e] + TM - 1) / TM;
    for (uint32_t i = 0; i < tt; ++i) tiles.push_back((e << 16) | i);
    totalTiles += tt;
  }
  // Compact records in expert order (a_rec index = position in the expert list).
  std::vector<uint8_t> compact(size_t(T) * TOPK * REC);
  std::vector<uint32_t> pos(NE, 0);
  for (uint32_t r = 0; r < T * TOPK; ++r) { uint32_t e = recOf[r]; std::memcpy(&compact[size_t(off[e] + pos[e]++) * REC], &rec[size_t(r) * REC], REC); }
  gpu.upload(aRec, 0, compact.data(), compact.size());
  const uint64_t metaWords = uint64_t(2u * (NE + 1u)) + tiles.size() + 16u;
  vk::Buffer small = gpu.alloc(metaWords * 4u, "meta"); // cnt[NE+1], off[NE+1], tiles, ind
  std::vector<uint32_t> meta(size_t(metaWords), 0u);
  std::memcpy(meta.data(), cnt.data(), cnt.size() * 4);
  std::memcpy(meta.data() + (NE + 1), off.data(), off.size() * 4);
  std::memcpy(meta.data() + 2 * (NE + 1), tiles.data(), tiles.size() * 4);
  const uint64_t indOffWords = uint64_t(2u * (NE + 1u)) + tiles.size();
  uint32_t *ind = meta.data() + indOffWords;
  ind[0] = (N + 127) / 128; ind[1] = totalTiles; ind[2] = 1;
  gpu.upload(small, 0, meta.data(), meta.size() * 4);

  const uint64_t tilesAddr = small.address + 2 * (NE + 1) * 4;
  Exl3GemmPush p{trellis.address, aRec.address, svh.address, y.address, small.address, small.address + (NE + 1) * 4,
                 tilesAddr, K, N, uint32_t(expertStride), REC, N, 0u};
  // Sustained load: 1.5 s of back-to-back GEMMs before timing, then the best of 6.
  for (int it = 0; it < 250; ++it) { gpu.begin(); gpu.dispatch_indirect(pipe, p, small, indOffWords * 4u); gpu.submit_wait(); }
  double best = 1e9;
  for (int it = 0; it < 6; ++it) {
    gpu.begin();
    gpu.write_ts(0);
    gpu.dispatch_indirect(pipe, p, small, indOffWords * 4u);
    gpu.write_ts(1);
    gpu.submit_wait();
    auto ns = gpu.read_ts(2);
    best = std::min(best, ns[1] / 1e6);
  }
  double macs = double(T) * TOPK * K * N;
  std::printf("%-5s %-4s TM=%u experts=%u tiles=%u (partial %u): %.2f ms per %s GEMM, %.1f TFLOPS, %.1f GB/s of trellis+activations\n",
              routing, shape, TM, NE, totalTiles,
              uint32_t(std::count_if(cnt.begin(), cnt.end() - 1, [&](uint32_t c) { return c % TM != 0; })), best, shape,
              2 * macs / (best * 1e-3) / 1e12, (double(totalTiles) * TM * K * BITS / 8 + double(T) * TOPK * K) / (best * 1e-3) / 1e9);
  return 0;
}
