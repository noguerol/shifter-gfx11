// Correctness test: fuse 4-bit EXL3 gate and up projections for grouped experts.
//   bench_pair_gu [SPV_DIR] (default build/spv)
#include "../src/vk.hpp"

#include <algorithm>
#include <string>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

struct Exl3GemvBPush {
  uint64_t trellis, a_rec, svh, out, actExp, cntBuf, offBuf;
  uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff, T;
};
struct Pair {
  Exl3GemvBPush gate;
  uint64_t upW, upA, upS;
};
static_assert(sizeof(Exl3GemvBPush) == 88);
static_assert(sizeof(Pair) == 112);

static constexpr uint32_t T = 4, H = 2048, F = 512, REC = 4608, BITS = 4;

int main(int argc, char **argv) {
  const std::string dir = argc > 1 ? argv[1] : "build/spv";
  constexpr uint32_t experts[] = {3, 17, 42, 99};
  constexpr uint32_t counts[] = {1, 2, 3, 4};
  constexpr uint32_t NACT = 4, NREC = 10, NEX = 100;
  const uint64_t weightBytes = uint64_t(H) * F * BITS / 8;

  std::mt19937 rng(0x4e3);
  std::vector<uint32_t> wg(size_t(NEX) * weightBytes / 4), wu(size_t(NEX) * weightBytes / 4);
  for (auto &v : wg) v = rng();
  for (auto &v : wu) v = rng();
  vk::Gpu gpu;
  auto WG = gpu.alloc(wg.size() * sizeof(uint32_t), "gate trellis");
  auto WU = gpu.alloc(wu.size() * sizeof(uint32_t), "up trellis");
  gpu.upload(WG, 0, wg.data(), wg.size() * sizeof(uint32_t));
  gpu.upload(WU, 0, wu.data(), wu.size() * sizeof(uint32_t));

  std::vector<uint16_t> sg(size_t(NEX) * F), su(size_t(NEX) * F);
  for (auto &v : sg) { _Float16 x = _Float16(0.25f + float(rng() % 1000) / 1000.f); std::memcpy(&v, &x, 2); }
  for (auto &v : su) { _Float16 x = _Float16(0.5f + float(rng() % 1000) / 1000.f); std::memcpy(&v, &x, 2); }
  auto SG = gpu.alloc(sg.size() * 2, "gate SV");
  auto SU = gpu.alloc(su.size() * 2, "up SV");
  gpu.upload(SG, 0, sg.data(), sg.size() * 2);
  gpu.upload(SU, 0, su.data(), su.size() * 2);

  auto activation = [&]() {
    std::vector<uint8_t> records(size_t(NREC) * REC);
    for (auto &v : records) v = uint8_t(rng());
    for (uint32_t r = 0; r < NREC; ++r) {
      const float scalars[3] = {0.02f, 0.0002f, 0.1f};
      std::memcpy(records.data() + size_t(r) * REC, scalars, sizeof(scalars));
    }
    auto buf = gpu.alloc(records.size(), "activation records");
    gpu.upload(buf, 0, records.data(), records.size());
    return buf;
  };
  auto A = activation(), U = activation();

  std::vector<uint32_t> act(experts, experts + NACT), cnt(NEX), off(NEX);
  uint32_t prefix = 0;
  for (uint32_t i = 0; i < NACT; ++i) { cnt[experts[i]] = counts[i]; off[experts[i]] = prefix; prefix += counts[i]; }
  if (prefix != NREC) return 2;
  auto ACT = gpu.alloc(act.size() * 4, "active experts");
  auto CNT = gpu.alloc(cnt.size() * 4, "expert counts");
  auto OFF = gpu.alloc(off.size() * 4, "expert offsets");
  gpu.upload(ACT, 0, act.data(), act.size() * 4);
  gpu.upload(CNT, 0, cnt.data(), cnt.size() * 4);
  gpu.upload(OFF, 0, off.data(), off.size() * 4);

  constexpr size_t outBytes = size_t(NREC) * 2 * F * sizeof(float);
  std::vector<float> gateInit(size_t(NREC) * F, -123.25f);
  std::vector<float> upInit(size_t(NREC) * F, 456.5f);
  std::vector<float> pairInit(size_t(NREC) * 2 * F, -9876.5f);
  auto OG = gpu.alloc(size_t(NREC) * F * 4, "gate result");
  auto OU = gpu.alloc(size_t(NREC) * F * 4, "up result");
  auto OP = gpu.alloc(outBytes, "paired result");
  gpu.upload(OG, 0, gateInit.data(), gateInit.size() * 4);
  gpu.upload(OU, 0, upInit.data(), upInit.size() * 4);
  gpu.upload(OP, 0, pairInit.data(), pairInit.size() * 4);

  auto base = gpu.pipeline(dir + "/exl3_gemv_b.spv", sizeof(Exl3GemvBPush), {BITS, 2u, 0u, 0u, 1u, 0u});
  auto fused = gpu.pipeline(dir + "/exl3_gemv_b_gu.spv", sizeof(Pair), {BITS, 2u, 0u, 0u, 1u, 0u});
  Exl3GemvBPush g{WG.address, A.address, SG.address, OG.address, ACT.address, CNT.address, OFF.address,
                    H, F, uint32_t(weightBytes), REC, F, 0, T};
  Exl3GemvBPush u{WU.address, U.address, SU.address, OU.address, ACT.address, CNT.address, OFF.address,
                    H, F, uint32_t(weightBytes), REC, F, 0, T};
  Pair p{Exl3GemvBPush{WG.address, A.address, SG.address, OP.address, ACT.address, CNT.address, OFF.address,
                       H, F, uint32_t(weightBytes), REC, 2 * F, 0, T}, WU.address, U.address, SU.address};
  gpu.begin();
  gpu.dispatch(base, g, F / 128, NACT);
  gpu.barrier();
  gpu.dispatch(base, u, F / 128, NACT);
  gpu.barrier();
  gpu.dispatch(fused, p, 2 * F / 128, NACT);
  gpu.submit_wait();

  std::vector<float> rg(gateInit.size()), ru(upInit.size()), rp(pairInit.size());
  gpu.download(OG, 0, rg.data(), rg.size() * 4);
  gpu.download(OU, 0, ru.data(), ru.size() * 4);
  gpu.download(OP, 0, rp.data(), rp.size() * 4);
  size_t mismatches = 0, bad = 0;
  for (uint32_t r = 0; r < NREC; ++r) for (uint32_t c = 0; c < F; ++c) {
    const float a = rg[size_t(r) * F + c], b = ru[size_t(r) * F + c];
    const float x = rp[size_t(r) * 2 * F + c], y = rp[size_t(r) * 2 * F + F + c];
    mismatches += std::memcmp(&a, &x, sizeof(float)) != 0;
    mismatches += std::memcmp(&b, &y, sizeof(float)) != 0;
    bad += !std::isfinite(a) || !std::isfinite(b) || a == -123.25f || b == 456.5f;
  }
  std::printf("pair gate/up: %s (%zu bitwise mismatches, %zu invalid reference values)\n",
              mismatches == 0 && bad == 0 ? "PASS" : "FAIL", mismatches, bad);
  return mismatches == 0 && bad == 0 ? 0 : 1;
}
