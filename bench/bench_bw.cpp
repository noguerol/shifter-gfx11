// gfx1150 calibration: streaming read bandwidth and dependent-load latency.
#include "vk.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace vk;

struct Push { uint64_t src, dst; uint n, mode; };

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  const uint reps = argc > 1 ? uint(std::atoi(argv[1])) : 5;
  Gpu gpu(true);
  Pipeline bw = gpu.pipeline("build/spv/bench_bw.spv", sizeof(Push));
  const uint stride = 256u * 64u; // uvec4 per workgroup (16 KiB)
  double best = 0, worst = 1e9, sum = 0;
  for (uint pass = 0; pass < reps; ++pass) {
    // 1 GiB working set: far beyond the 2 MB L2. Fresh buffer per pass defeats page-cache luck.
    const uint64_t groups = 4096, bytes = groups * 256u * 64u * 16u;
    Buffer src = gpu.alloc(bytes, "bw-src"), dst = gpu.alloc(groups * 16, "bw-dst");
    std::printf("src=%llx dst=%llx\n",(unsigned long long)src.address,(unsigned long long)dst.address);
    gpu.fill_zero(src); std::printf("fill src ok\n");
    gpu.fill_zero(dst); std::printf("fill dst ok\n");
    std::vector<uint32_t> chain(1 << 19);
    for (uint64_t i = 0; i < chain.size(); i += 2) chain[i] = uint32_t(((i / 2 + 97) % (chain.size() / 2)) * 2);
    for (uint i = 0; i < 4; ++i) { // warm-up
      gpu.begin(); gpu.write_ts(0); gpu.dispatch(bw, Push{src.address, dst.address, 0, 0}, uint(groups));
      gpu.write_ts(1); gpu.submit_wait();
    }
    auto ns = gpu.read_ts(2);
    double gbps = double(bytes) / ns[1]; // bytes per nanosecond = GB/s
    best = std::max(best, gbps); worst = std::min(worst, gbps); sum += gbps;
    std::printf("stream pass %u: %.1f GB/s (%.2f ms) src=%llx dst=%llx\n", pass, gbps, ns[1] / 1e6, (unsigned long long)src.address, (unsigned long long)dst.address);
    // dependent loads: 256 lanes/wg * hops; each lane does a serial chain
    gpu.upload(src, 0, chain.data(), chain.size() * 4);
    
    const uint64_t hops = 64;
    {
      gpu.begin(); gpu.write_ts(0); gpu.dispatch(bw, Push{src.address, dst.address, uint(hops), 1}, 32);
      gpu.write_ts(1); gpu.submit_wait();
      auto n2 = gpu.read_ts(2);
      std::printf("dependent load: %.1f ns per hop (grid 256)\n", n2[1] / double(hops));
    }
    gpu.free(src); gpu.free(dst);
  }
  std::printf("STREAM best %.1f GB/s, mean %.1f, worst %.1f\n", best, sum / reps, worst);
}
