// Standalone loader, accuracy & latency benchmark for UEAGLE3 v1 INT8 drafter.
#include "../hx/eagle3_drafter.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: bench_eagle3 <eagle3.bin> <data_dir> [n_eval]\n");
    return 1;
  }
  const std::string binPath = argv[1];
  const std::string dataDir = argv[2];
  const int nEval = (argc >= 4) ? std::atoi(argv[3]) : 256;

  hx::Eagle3Drafter d;
  auto t0 = std::chrono::steady_clock::now();
  if (!d.load(binPath)) {
    std::fprintf(stderr, "failed to load %s\n", binPath.c_str());
    return 1;
  }
  auto t1 = std::chrono::steady_clock::now();
  double loadMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

  std::ifstream tf(dataDir + "/tokens.u32", std::ios::binary | std::ios::ate);
  size_t nTok = size_t(tf.tellg()) / 4u;
  tf.seekg(0);
  std::vector<uint32_t> toks(nTok);
  tf.read(reinterpret_cast<char *>(toks.data()), std::streamsize(nTok * 4u));

  // Evaluate on the tail (strictly unseen validation documents!)
  size_t start = nTok - size_t(nEval) - 1;
  std::vector<float> emb(size_t(nEval) * d.h_dim);
  std::vector<float> hid(size_t(nEval) * d.h_dim);
  std::ifstream ef(dataDir + "/emb.f32", std::ios::binary);
  std::ifstream hf(dataDir + "/hid.f32", std::ios::binary);
  ef.seekg(std::streamoff(start * d.h_dim * 4u));
  hf.seekg(std::streamoff(start * d.h_dim * 4u));
  ef.read(reinterpret_cast<char *>(emb.data()), std::streamsize(emb.size() * 4u));
  hf.read(reinterpret_cast<char *>(hid.data()), std::streamsize(hid.size() * 4u));

  int hit1 = 0, hit3 = 0;
  uint32_t top3[3];
  auto tb0 = std::chrono::steady_clock::now();
  for (int i = 0; i < nEval; ++i) {
    uint32_t pred = d.draft_step(emb.data() + size_t(i) * d.h_dim,
                                 hid.data() + size_t(i) * d.h_dim, nullptr, top3, 3);
    uint32_t gold = toks[start + size_t(i) + 1];
    if (pred == gold) ++hit1;
    if (top3[0] == gold || top3[1] == gold || top3[2] == gold) ++hit3;
  }
  auto tb1 = std::chrono::steady_clock::now();
  double stepMs = std::chrono::duration<double, std::milli>(tb1 - tb0).count() / double(nEval);

  std::printf("UEAGLE3 loaded in %.2f ms (h=%u d=%u ffn=%u blocks=%u vocab=%u)\n",
              loadMs, d.h_dim, d.d, d.ffn, d.blocks, d.vocab);
  std::printf("C++ INT8 eval (%d unseen tail tokens): top1=%d/%d (%.2f%%) top3=%d/%d (%.2f%%) avg_step=%.3f ms/tok\n",
              nEval, hit1, nEval, 100.0 * hit1 / nEval, hit3, nEval, 100.0 * hit3 / nEval, stepMs);
  return 0;
}
