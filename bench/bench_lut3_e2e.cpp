// End-to-end Vulkan parity test: quant.spv (FWHT-512 + signs) -> gemv_lut3_b.spv vs CPU unrotated W*x.
#include "../src/vk.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct QuantPush {
  uint64_t x, signs, scaleIn, sel, scaleMap, tok, out_;
  uint32_t K, xStride, rowBase, rowStride, outStride;
  float beta, lb;
};
struct GemvSqBPush {
  uint64_t w, a8, scaleOut, out_, actExp, cntBuf, offBuf;
  uint32_t K, rowsPerExpert, a8Stride, outStride, T;
};

int main(int argc, char **argv) {
  const std::string packPath = argv[1];
  const std::string wPath = argv[2];
  const std::string xPath = argv[3];
  const std::string targetName = argv[4];

  std::ifstream pf(packPath, std::ios::binary);
  char magic[8]; uint32_t count = 0;
  pf.read(magic, 8); pf.read(reinterpret_cast<char *>(&count), 4);
  uint32_t N = 0, K = 0;
  std::vector<uint8_t> codes, scale, signs;
  bool found = false;
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t nl = 0, n = 0, k = 0, cb = 0, sb = 0, sgb = 0;
    pf.read(reinterpret_cast<char *>(&nl), 4);
    std::string nm(nl, '\0'); pf.read(nm.data(), nl);
    pf.read(reinterpret_cast<char *>(&n), 4); pf.read(reinterpret_cast<char *>(&k), 4);
    pf.read(reinterpret_cast<char *>(&cb), 4); pf.read(reinterpret_cast<char *>(&sb), 4); pf.read(reinterpret_cast<char *>(&sgb), 4);
    if (nm == targetName) {
      N = n; K = k;
      codes.resize(cb); scale.resize(sb); signs.resize(sgb);
      pf.read(reinterpret_cast<char *>(codes.data()), cb);
      pf.read(reinterpret_cast<char *>(scale.data()), sb);
      pf.read(reinterpret_cast<char *>(signs.data()), sgb);
      found = true; break;
    }
    pf.seekg(std::streamoff(cb + sb + sgb), std::ios::cur);
  }
  if (!found) { std::fprintf(stderr, "not found: %s\n", targetName.c_str()); return 1; }

  std::vector<float> W(size_t(N) * K), X(K);
  { std::ifstream wf(wPath, std::ios::binary); wf.read(reinterpret_cast<char *>(W.data()), std::streamsize(W.size() * 4)); }
  { std::ifstream xf(xPath, std::ios::binary); xf.read(reinterpret_cast<char *>(X.data()), std::streamsize(X.size() * 4)); }

  std::vector<float> yRef(N, 0.0f);
  for (uint32_t r = 0; r < N; ++r) {
    double a = 0.0;
    for (uint32_t k = 0; k < K; ++k) a += double(W[size_t(r) * K + k]) * double(X[k]);
    yRef[r] = float(a);
  }

  vk::Gpu gpu;
  const uint32_t recStride = 4608u;
  vk::Buffer wBuf = gpu.alloc(codes.size(), "w");
  vk::Buffer sBuf = gpu.alloc(scale.size(), "sc");
  vk::Buffer sgBuf = gpu.alloc(signs.size(), "sg");
  vk::Buffer xBuf = gpu.alloc(X.size() * 4, "x");
  vk::Buffer aBuf = gpu.alloc(recStride, "a8");
  vk::Buffer yBuf = gpu.alloc(N * 4, "y");
  gpu.upload(wBuf, 0, codes.data(), codes.size());
  gpu.upload(sBuf, 0, scale.data(), scale.size());
  gpu.upload(sgBuf, 0, signs.data(), signs.size());
  gpu.upload(xBuf, 0, X.data(), X.size() * 4);

  auto qPipe = gpu.pipeline("build/spv/quant.spv", sizeof(QuantPush), {K / 16u, 0u, 0u, 512u, 4u});
  auto gPipe = gpu.pipeline("build/spv/gemv_lut3_b.spv", sizeof(GemvSqBPush), {1u});

  gpu.begin();
  QuantPush qp{xBuf.address, sgBuf.address, 0, 0, 0, 0, aBuf.address, K, K, 0, 0, recStride, 0.f, 0.f};
  gpu.dispatch(qPipe, qp, 1u);
  gpu.barrier();
  GemvSqBPush gp{wBuf.address, aBuf.address, sBuf.address, yBuf.address, 0, 0, 0, K, N, recStride, 0, 1u};
  gpu.dispatch(gPipe, gp, (N + 3u) / 4u, 1u);
  gpu.host_barrier();
  gpu.submit_wait();

  std::vector<float> yGot(N);
  gpu.download(yBuf, 0, yGot.data(), N * 4);

  double dot = 0, nr = 0, ng = 0, er = 0;
  for (uint32_t r = 0; r < N; ++r) {
    dot += double(yRef[r]) * double(yGot[r]);
    nr += double(yRef[r]) * double(yRef[r]);
    ng += double(yGot[r]) * double(yGot[r]);
    double d = double(yRef[r]) - double(yGot[r]);
    er += d * d;
  }
  double cosv = dot / std::sqrt(nr * ng);
  double rel = std::sqrt(er / nr);
  double snr = 20.0 * std::log10(std::sqrt(nr) / std::sqrt(er));
  std::printf("E2E %s (%ux%u): cos=%.6f rel=%.4f snr=%.2f dB  yRef[0..3]=%.3f,%.3f,%.3f,%.3f  yGot[0..3]=%.3f,%.3f,%.3f,%.3f\n",
              targetName.c_str(), N, K, cosv, rel, snr,
              yRef[0], yRef[1], yRef[2], yRef[3],
              yGot[0], yGot[1], yGot[2], yGot[3]);
  return 0;
}
