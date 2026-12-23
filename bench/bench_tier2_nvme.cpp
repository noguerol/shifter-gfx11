// Real persistent QD=8 O_DIRECT NVMe MoE expert LRU pool benchmark (Tier 2).
// Measures TRUE hardware latency per T=4 verify round with zero thread-spawn overhead.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <list>
#include <mutex>
#include <random>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

struct PersistentQdPool {
  int fd = -1;
  uint32_t qd = 8;
  size_t blkBytes = 0;
  std::vector<void *> bufs;
  std::vector<std::thread> workers;

  std::mutex mu;
  std::condition_variable cvWork, cvDone;
  const std::vector<uint64_t> *jobs = nullptr;
  std::atomic<size_t> nextIdx{0};
  uint32_t activeWorkers = 0;
  bool stop = false;
  uint64_t generation = 0;

  PersistentQdPool(const char *path, uint32_t q, size_t blk) : qd(q), blkBytes(blk) {
    fd = ::open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) { std::perror("open O_DIRECT"); std::exit(1); }
    bufs.resize(qd);
    for (uint32_t i = 0; i < qd; ++i) {
      bufs[i] = ::mmap(nullptr, blkBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (bufs[i] == MAP_FAILED) { std::perror("mmap"); std::exit(1); }
    }
    workers.reserve(qd);
    for (uint32_t tid = 0; tid < qd; ++tid) {
      workers.emplace_back([this, tid]() {
        uint64_t seenGen = 0;
        while (true) {
          std::unique_lock<std::mutex> lk(mu);
          cvWork.wait(lk, [&]() { return stop || generation > seenGen; });
          if (stop) return;
          seenGen = generation;
          const auto *j = jobs;
          lk.unlock();

          while (true) {
            size_t idx = nextIdx.fetch_add(1, std::memory_order_relaxed);
            if (idx >= j->size()) break;
            uint64_t off = (*j)[idx];
            ssize_t r = ::pread(fd, bufs[tid], blkBytes, off_t(off));
            if (r < 0) { std::perror("pread"); break; }
          }

          lk.lock();
          if (--activeWorkers == 0) cvDone.notify_one();
        }
      });
    }
  }

  ~PersistentQdPool() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cvWork.notify_all();
    for (auto &w : workers) w.join();
    for (void *b : bufs) ::munmap(b, blkBytes);
    if (fd >= 0) ::close(fd);
  }

  double read_batch_ms(const std::vector<uint64_t> &offs) {
    if (offs.empty()) return 0.0;
    auto t0 = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> lk(mu);
      jobs = &offs;
      nextIdx.store(0, std::memory_order_relaxed);
      activeWorkers = qd;
      ++generation;
    }
    cvWork.notify_all();
    {
      std::unique_lock<std::mutex> lk(mu);
      cvDone.wait(lk, [&]() { return activeWorkers == 0; });
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }
};

struct LruCache {
  size_t cap;
  std::list<uint32_t> order;
  std::unordered_map<uint32_t, std::list<uint32_t>::iterator> map;
  explicit LruCache(size_t c) : cap(c) {}
  bool access(uint32_t key) {
    auto it = map.find(key);
    if (it != map.end()) {
      order.splice(order.begin(), order, it->second);
      return true;
    }
    order.push_front(key);
    map[key] = order.begin();
    if (order.size() > cap) {
      map.erase(order.back());
      order.pop_back();
    }
    return false;
  }
};

int main(int argc, char **argv) {
  const char *path = (argc > 1) ? argv[1] : "models/qwen4/model-00001-of-00002.safetensors";
  constexpr size_t kExpBytes = 1228800; // 1.17 MiB (4K-aligned: 300 * 4096)
  constexpr size_t kMaxSlots = 4096;
  constexpr uint32_t kLayers = 40, kExperts = 256, kUniquePerLayer = 12;

  PersistentQdPool pool(path, 8, kExpBytes);
  std::mt19937 rng(42);

  // Zipf(alpha=1.15) distribution over 256 experts
  std::vector<double> weights(kExperts);
  for (uint32_t i = 0; i < kExperts; ++i) weights[i] = 1.0 / std::pow(double(i + 1), 1.15);
  std::discrete_distribution<uint32_t> zipf(weights.begin(), weights.end());

  std::printf("=== TIER 2 PERSISTENT C++ QD=8 O_DIRECT POOL BENCH (blk=%.2f MiB) ===\n", kExpBytes / 1048576.0);
  for (double frac : {0.80, 0.75, 0.70, 0.50, 0.35, 0.25}) {
    const size_t cap = size_t(kExperts * frac);
    std::vector<LruCache> lrus;
    lrus.reserve(kLayers);
    for (uint32_t l = 0; l < kLayers; ++l) lrus.emplace_back(cap);

    // Warmup 300 rounds
    for (int r = 0; r < 300; ++r) {
      for (uint32_t l = 0; l < kLayers; ++l) {
        std::vector<uint32_t> seen;
        while (seen.size() < kUniquePerLayer) {
          uint32_t e = zipf(rng);
          if (std::find(seen.begin(), seen.end(), e) == seen.end()) seen.push_back(e);
        }
        for (uint32_t e : seen) lrus[l].access(e);
      }
    }

    uint64_t hits = 0, misses = 0;
    double totalMs = 0.0;
    constexpr int kRounds = 40;
    std::vector<uint64_t> missOffs;
    missOffs.reserve(256);
    for (int r = 0; r < kRounds; ++r) {
      missOffs.clear();
      for (uint32_t l = 0; l < kLayers; ++l) {
        std::vector<uint32_t> seen;
        while (seen.size() < kUniquePerLayer) {
          uint32_t e = zipf(rng);
          if (std::find(seen.begin(), seen.end(), e) == seen.end()) seen.push_back(e);
        }
        for (uint32_t e : seen) {
          if (lrus[l].access(e)) ++hits;
          else {
            ++misses;
            missOffs.push_back(uint64_t((l * kExperts + e) % kMaxSlots) * kExpBytes);
          }
        }
      }
      totalMs += pool.read_batch_ms(missOffs);
    }
    const double hitPct = 100.0 * double(hits) / double(hits + misses);
    const double avgMiss = double(misses) / double(kRounds);
    const double avgMs = totalMs / double(kRounds);
    const double gbSaved = 11.53 * (1.0 - frac);
    const double liveGb = 17.557 - gbSaved;
    const double bwGib = ((avgMiss * kExpBytes) / 1073741824.0) / std::max(avgMs / 1000.0, 1e-6);
    std::printf("  %2d%% RAM (%2d%% NVMe, -%.2f GiB -> %5.2f GiB live): hit=%5.1f%% | miss/rnd=%5.1f | QD=8=%5.2f ms/rnd (%.2f GiB/s) | sync est=%.1f tok/s\n",
                int(frac * 100), int((1.0 - frac) * 100), gbSaved, liveGb, hitPct, avgMiss, avgMs, bwGib,
                1000.0 / (50.0 + avgMs) * 3.2);
  }
  return 0;
}
