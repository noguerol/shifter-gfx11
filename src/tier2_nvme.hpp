// Tarea #9: Reusable persistent QD=8 O_DIRECT NVMe MoE expert pool + LRU cache (Tier 2).
// Extracted from bench/bench_tier2_nvme.cpp (measured on a PCIe 4.0 NVMe SSD:
//   80% RAM (-2.31 GiB): hit=95.6%, 7.87 ms/round | 75% RAM (-2.88 GiB): hit=94.2%, 8.79 ms/round).
// Experimental benchmark module only: not wired into the production engine yet.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace eng::tier2 {

struct ReadJob {
  uint64_t fileOff;
  void *dst;
};

class PersistentQdPool {
 public:
  PersistentQdPool(const std::string &path, uint32_t qd, size_t blkBytes)
      : qd_(qd), blkBytes_(blkBytes) {
    fd_ = ::open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd_ < 0) throw std::runtime_error("tier2: failed to open O_DIRECT: " + path);
    workers_.reserve(qd_);
    for (uint32_t tid = 0; tid < qd_; ++tid) {
      workers_.emplace_back([this]() {
        uint64_t seenGen = 0;
        while (true) {
          std::unique_lock<std::mutex> lk(mu_);
          cvWork_.wait(lk, [&]() { return stop_ || generation_ > seenGen; });
          if (stop_) return;
          seenGen = generation_;
          const auto *j = jobs_;
          lk.unlock();

          while (true) {
            size_t idx = nextIdx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= j->size()) break;
            const ReadJob &rj = (*j)[idx];
            ssize_t r = ::pread(fd_, rj.dst, blkBytes_, off_t(rj.fileOff));
            if (r < 0) { std::perror("tier2 pread"); break; }
          }

          lk.lock();
          if (--activeWorkers_ == 0) cvDone_.notify_one();
        }
      });
    }
  }

  ~PersistentQdPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cvWork_.notify_all();
    for (auto &w : workers_) w.join();
    if (fd_ >= 0) ::close(fd_);
  }

  double read_batch_ms(const std::vector<ReadJob> &jobs) {
    if (jobs.empty()) return 0.0;
    auto t0 = std::chrono::steady_clock::now();
    {
      std::lock_guard<std::mutex> lk(mu_);
      jobs_ = &jobs;
      nextIdx_.store(0, std::memory_order_relaxed);
      activeWorkers_ = qd_;
      ++generation_;
    }
    cvWork_.notify_all();
    {
      std::unique_lock<std::mutex> lk(mu_);
      cvDone_.wait(lk, [&]() { return activeWorkers_ == 0; });
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  }

  size_t block_bytes() const { return blkBytes_; }

 private:
  int fd_ = -1;
  uint32_t qd_ = 8;
  size_t blkBytes_ = 0;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cvWork_, cvDone_;
  const std::vector<ReadJob> *jobs_ = nullptr;
  std::atomic<size_t> nextIdx_{0};
  uint32_t activeWorkers_ = 0;
  bool stop_ = false;
  uint64_t generation_ = 0;
};

class ExpertLru {
 public:
  explicit ExpertLru(size_t capacity) : cap_(capacity) {}

  // Returns slot index in [0..cap_-1] and whether it was a hit.
  // On miss, evicts LRU slot (returns victim slot index to overwrite from NVMe).
  std::pair<uint32_t, bool> touch(uint32_t expertKey) {
    auto it = map_.find(expertKey);
    if (it != map_.end()) {
      order_.splice(order_.begin(), order_, it->second.first);
      return {it->second.second, true};
    }
    uint32_t slot = 0;
    if (order_.size() < cap_) {
      slot = uint32_t(order_.size());
    } else {
      uint32_t victimKey = order_.back();
      slot = map_.at(victimKey).second;
      map_.erase(victimKey);
      order_.pop_back();
    }
    order_.push_front(expertKey);
    map_[expertKey] = {order_.begin(), slot};
    return {slot, false};
  }

  size_t capacity() const { return cap_; }

 private:
  size_t cap_;
  std::list<uint32_t> order_;
  std::unordered_map<uint32_t, std::pair<std::list<uint32_t>::iterator, uint32_t>> map_;
};

} // namespace eng::tier2
