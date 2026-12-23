// E1 hybrid benchmark: TM=128 for full/large tiles (rows > 64) + TM=64 for short tail tiles (<= 64).
// Uses ti64 = ti128 * 2 with zero changes to exl3_gemm.comp!
#include "../src/vk.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct Exl3GemmPush {
  uint64_t trellis, a_rec, svh, y, cnt, off, tiles;
  uint32_t K, N, expertStrideBytes, aStrideB, yStride, yColOff;
};

int main(int argc, char **argv) {
  const char *routing = argc > 1 ? argv[1] : "real";
  const char *shape = argc > 2 ? argv[2] : "gate";
  const bool isDown = std::string(shape) == "down";
  const uint32_t T = 4096, K = isDown ? 512u : 2048u, N = isDown ? 2048u : 512u;
  const uint32_t NE = 256u, BITS = 3u, TOPK = 8u, REC = isDown ? 528u : 2064u;
  vk::Gpu gpu;
  auto pipe128 = gpu.pipeline("build/spv/exl3_gemm.spv", sizeof(Exl3GemmPush), {BITS, 128u, 1u});
  auto pipe64 = gpu.pipeline("build/spv/exl3_gemm.spv", sizeof(Exl3GemmPush), {BITS, 64u, 1u});

  const uint64_t expertStride = uint64_t(N) * K * BITS / 8;
  vk::Buffer trellis = gpu.alloc(NE * expertStride, "trellis");
  vk::Buffer aRec = gpu.alloc(uint64_t(T) * TOPK * REC, "a_rec");
  vk::Buffer y = gpu.alloc(uint64_t(T) * TOPK * N * 2, "y");
  vk::Buffer svh = gpu.alloc(uint64_t(NE) * N * 2u, "svh");
  std::vector<uint16_t> svhInit(size_t(NE) * N, 0x3C00u);
  gpu.upload(svh, 0, svhInit.data(), svhInit.size() * 2u);
  std::mt19937 rng(7);
  std::vector<uint8_t> data(size_t(NE) * expertStride);
  for (auto &b : data) b = uint8_t(rng());
  gpu.upload(trellis, 0, data.data(), data.size());
  std::vector<uint8_t> rec(size_t(T) * TOPK * REC, 7);
  for (uint32_t r = 0; r < T * TOPK; ++r) {
    float s = 1.f, b = 0.f;
    std::memcpy(&rec[size_t(r) * REC], &s, 4);
    std::memcpy(&rec[size_t(r) * REC + 8], &b, 4);
  }
  gpu.upload(aRec, 0, rec.data(), rec.size());
  gpu.fill_zero(y);

  std::vector<std::vector<uint32_t>> lists(NE);
  std::uniform_int_distribution<int> pick(0, int(NE) - 1);
  for (uint32_t t = 0; t < T; ++t) {
    for (uint32_t k = 0; k < TOPK; ++k) {
      uint32_t e = uint32_t(pick(rng));
      if (std::string(routing) == "skew") {
        double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        e = uint32_t(std::min<double>(NE - 1, std::floor(NE * u * u)));
      } else if (std::string(routing) == "hot8") {
        e = (std::uniform_real_distribution<double>(0.0, 1.0)(rng) < 0.8) ? uint32_t(pick(rng) % 8) : uint32_t(pick(rng));
      }
      lists[e].push_back(t * TOPK + k);
    }
  }
  std::vector<uint32_t> cnt(NE + 1), off(NE + 1), tilesAll, tiles128, tiles64;
  for (uint32_t e = 0; e < NE; ++e) {
    cnt[e] = uint32_t(lists[e].size());
    off[e] = e ? off[e - 1] + cnt[e - 1] : 0;
    uint32_t nt = (cnt[e] + 127u) / 128u;
    for (uint32_t ti = 0; ti < nt; ++ti) {
      tilesAll.push_back((e << 16) | ti);
      uint32_t rows = std::min(128u, cnt[e] - ti * 128u);
      if (rows > 64u) tiles128.push_back((e << 16) | ti);
      else tiles64.push_back((e << 16) | (ti * 2u));
    }
  }
  uint64_t totalWords = 2u * (NE + 1u) + tilesAll.size() + tiles128.size() + tiles64.size() + 32u;
  vk::Buffer metaBuf = gpu.alloc(totalWords * 4u, "meta");
  std::vector<uint32_t> meta(size_t(totalWords), 0u);
  uint64_t cur = 0;
  std::memcpy(meta.data() + cur, cnt.data(), cnt.size() * 4); uint64_t offCnt = cur * 4; cur += NE + 1u;
  std::memcpy(meta.data() + cur, off.data(), off.size() * 4); uint64_t offOff = cur * 4; cur += NE + 1u;
  std::memcpy(meta.data() + cur, tilesAll.data(), tilesAll.size() * 4); uint64_t offAll = cur * 4; cur += tilesAll.size();
  std::memcpy(meta.data() + cur, tiles128.data(), tiles128.size() * 4); uint64_t off128 = cur * 4; cur += tiles128.size();
  std::memcpy(meta.data() + cur, tiles64.data(), tiles64.size() * 4); uint64_t off64 = cur * 4; cur += tiles64.size();
  uint64_t indAll = cur * 4; meta[cur] = (N + 127) / 128; meta[cur + 1] = uint32_t(tilesAll.size()); meta[cur + 2] = 1; cur += 4;
  uint64_t ind128 = cur * 4; meta[cur] = (N + 127) / 128; meta[cur + 1] = uint32_t(tiles128.size()); meta[cur + 2] = 1; cur += 4;
  uint64_t ind64  = cur * 4; meta[cur] = (N + 127) / 128; meta[cur + 1] = uint32_t(tiles64.size());  meta[cur + 2] = 1; cur += 4;
  gpu.upload(metaBuf, 0, meta.data(), meta.size() * 4);

  Exl3GemmPush pAll{trellis.address, aRec.address, svh.address, y.address, metaBuf.address + offCnt, metaBuf.address + offOff, metaBuf.address + offAll, K, N, uint32_t(expertStride), REC, N, 0u};
  Exl3GemmPush p128 = pAll; p128.tiles = metaBuf.address + off128;
  Exl3GemmPush p64  = pAll; p64.tiles  = metaBuf.address + off64;

  // Sustained warmup
  for (int it = 0; it < 200; ++it) {
    gpu.begin(); gpu.dispatch_indirect(pipe128, pAll, metaBuf, indAll); gpu.submit_wait();
  }
  double bestBase = 1e9, bestHyb = 1e9, bestHybSeq = 1e9;
  for (int it = 0; it < 8; ++it) {
    gpu.begin(); gpu.write_ts(0);
    gpu.dispatch_indirect(pipe128, pAll, metaBuf, indAll);
    gpu.write_ts(1); gpu.submit_wait();
    bestBase = std::min(bestBase, gpu.read_ts(2)[1] / 1e6);
  }
  for (int it = 0; it < 8; ++it) {
    gpu.begin(); gpu.write_ts(0);
    if (!tiles128.empty()) gpu.dispatch_indirect(pipe128, p128, metaBuf, ind128);
    if (!tiles64.empty())  gpu.dispatch_indirect(pipe64,  p64,  metaBuf, ind64);
    gpu.write_ts(1); gpu.submit_wait();
    bestHyb = std::min(bestHyb, gpu.read_ts(2)[1] / 1e6);
  }
  for (int it = 0; it < 8; ++it) {
    gpu.begin(); gpu.write_ts(0);
    if (!tiles128.empty()) gpu.dispatch_indirect(pipe128, p128, metaBuf, ind128);
    gpu.barrier();
    if (!tiles64.empty())  gpu.dispatch_indirect(pipe64,  p64,  metaBuf, ind64);
    gpu.write_ts(1); gpu.submit_wait();
    bestHybSeq = std::min(bestHybSeq, gpu.read_ts(2)[1] / 1e6);
  }
  std::printf("%-5s %-4s tiles=%zu (128:%zu 64:%zu): base=%.2f ms | hyb_overlap=%.2f ms (%+.1f%%) | hyb_bar=%.2f ms (%+.1f%%)\n",
              routing, shape, tilesAll.size(), tiles128.size(), tiles64.size(),
              bestBase, bestHyb, 100.0 * (bestHyb - bestBase) / bestBase,
              bestHybSeq, 100.0 * (bestHybSeq - bestBase) / bestBase);
  return 0;
}
