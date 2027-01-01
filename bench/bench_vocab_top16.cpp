// Standalone correctness/latency check for vocab_top16.comp.
// Build/run from the repository root:
//   c++ -std=c++20 -O2 -Isrc bench/bench_vocab_top16.cpp build/vk.o -lvulkan -o build/bench_vocab_top16
//   build/bench_vocab_top16 build/spv
#include "vk.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Push {
  uint64_t src, dst;
  uint32_t cols, groups, paired, pad;
};
static_assert(sizeof(Push) == 32);
struct Item { float score; uint32_t id; };

bool better(const Item &a, const Item &b) {
  if (a.score != b.score) return a.score > b.score;
  return a.id < b.id;
}

std::vector<float> make_data(uint32_t rows, uint32_t cols) {
  std::mt19937 rng(0x51a7u + cols);
  std::uniform_int_distribution<int> value(-10000, 10000);
  std::vector<float> x(size_t(rows) * cols);
  for (float &v : x) v = static_cast<float>(value(rng)) / 37.0f;
  for (uint32_t r = 0; r < rows; ++r) {
    auto *row = x.data() + size_t(r) * cols;
    if (cols > 0) row[0] = -100000.0f;
    if (cols > 1) row[1] = std::numeric_limits<float>::quiet_NaN();
    if (cols > 2) row[2] = -7.0f;
    if (cols > 3) row[3] = 9000.0f;
    if (cols > 4) row[4] = 9000.0f; // ties choose lower ID
    if (cols > 5) row[cols - 1] = 12000.0f; // last index wins
  }
  return x;
}

std::vector<std::vector<Item>> reference(const std::vector<float> &x, uint32_t rows,
                                         uint32_t cols) {
  std::vector<std::vector<Item>> result(rows);
  for (uint32_t r = 0; r < rows; ++r) {
    std::vector<Item> items;
    items.reserve(cols);
    for (uint32_t c = 0; c < cols; ++c) {
      float s = x[size_t(r) * cols + c];
      if (!std::isnan(s)) items.push_back({s, c});
    }
    const size_t n = std::min<size_t>(16, items.size());
    std::partial_sort(items.begin(), items.begin() + n, items.end(), better);
    items.resize(n);
    while (items.size() < 16) items.push_back({-std::numeric_limits<float>::infinity(), UINT32_MAX});
    result[r] = std::move(items);
  }
  return result;
}

void run_case(vk::Gpu &gpu, const vk::Pipeline &pipe, uint32_t cols, bool time) {
  constexpr uint32_t rows = 6;
  auto input = make_data(rows, cols);
  auto expected = reference(input, rows, cols);
  const uint32_t firstGroups = (cols + 511u) / 512u;
  const size_t words = size_t(rows) * firstGroups * 32u;
  auto src = gpu.alloc_host(input.size() * sizeof(float), "vocab input");
  auto a = gpu.alloc_host(words * sizeof(uint32_t), "vocab ping");
  auto b = gpu.alloc_host(words * sizeof(uint32_t), "vocab pong");
  std::memcpy(src.map, input.data(), input.size() * sizeof(float));

  auto invoke = [&] {
    uint32_t ncols = cols, groups = firstGroups;
    uint64_t inAddress = src.address, outAddress = a.address;
    bool paired = false;
    gpu.begin();
    for (;;) {
      Push p{inAddress, outAddress, ncols, groups, paired ? 1u : 0u, 0u};
      gpu.dispatch(pipe, p, groups, rows);
      if (groups == 1) break;
      gpu.barrier();
      ncols = groups * 16u;
      groups = (ncols + 511u) / 512u;
      inAddress = outAddress;
      outAddress = outAddress == a.address ? b.address : a.address;
      paired = true;
    }
    gpu.host_barrier();
    gpu.submit_wait();
    return outAddress;
  };

  uint64_t finalAddress = invoke();
  const uint32_t *got = reinterpret_cast<const uint32_t *>(finalAddress == a.address ? a.map : b.map);
  for (uint32_t r = 0; r < rows; ++r) for (uint32_t k = 0; k < 16; ++k) {
    uint32_t bits = got[size_t(r) * 32 + k * 2];
    float score;
    std::memcpy(&score, &bits, sizeof(score));
    uint32_t id = got[size_t(r) * 32 + k * 2 + 1];
    const Item &want = expected[r][k];
    if (id != want.id || (id != UINT32_MAX && score != want.score))
      throw std::runtime_error("GPU mismatch: cols=" + std::to_string(cols) + " row=" +
                               std::to_string(r) + " rank=" + std::to_string(k));
  }
  if (time) {
    std::vector<double> samples;
    for (int i = 0; i < 2; ++i) invoke();
    for (int i = 0; i < 7; ++i) {
      auto start = std::chrono::steady_clock::now();
      invoke();
      auto stop = std::chrono::steady_clock::now();
      samples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    std::sort(samples.begin(), samples.end());
    std::cout << "cols=" << cols << " rows=" << rows << " median_ms=" << samples[samples.size()/2] << '\n';
  }
  gpu.free(src); gpu.free(a); gpu.free(b);
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::runtime_error("usage: bench_vocab_top16 <spv-directory>");
    vk::Gpu gpu;
    auto pipe = gpu.pipeline(std::filesystem::path(argv[1]) / "vocab_top16.spv", sizeof(Push));
    for (uint32_t cols : {16u, 513u, 248320u}) run_case(gpu, pipe, cols, cols == 248320u);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "bench_vocab_top16: " << e.what() << '\n';
    return 1;
  }
}
