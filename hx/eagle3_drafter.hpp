#pragma once
// Compact INT8 per-row UEAGLE3 v1 drafter loader & forward pass (zero external dependencies).
// Matches shifter-gfx11/hx/train_eagle3_rocm.py --export-bin output format.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace hx {

struct I8Mat {
  uint32_t rows = 0, cols = 0;
  std::vector<float> scale; // [rows]
  std::vector<int8_t> q;    // [rows * cols]

  void read(std::ifstream &f, uint32_t r, uint32_t c) {
    rows = r; cols = c;
    scale.resize(r);
    q.resize(size_t(r) * c);
    f.read(reinterpret_cast<char *>(scale.data()), std::streamsize(r * 4u));
    f.read(reinterpret_cast<char *>(q.data()), std::streamsize(q.size()));
    if (!f) throw std::runtime_error("UEAGLE3: truncated matrix");
  }

  void matvec(const float *x, float *y) const {
    for (uint32_t r = 0; r < rows; ++r) {
      const int8_t *w = q.data() + size_t(r) * cols;
      float acc = 0.0f;
      for (uint32_t c = 0; c < cols; ++c) acc += float(w[c]) * x[c];
      y[r] = acc * scale[r];
    }
  }
};

struct Eagle3Block {
  std::vector<float> norm;
  I8Mat w_gu, w_dn;
};

class Eagle3Drafter {
public:
  uint32_t h_dim = 0, d = 0, ffn = 0, blocks = 0, vocab = 0;
  std::vector<uint32_t> shortlist;
  std::vector<float> enorm, hnorm, out_norm;
  I8Mat in_proj, head, hid_proj;
  std::vector<Eagle3Block> blks;

  bool load(const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8] = {};
    f.read(magic, 8);
    if (std::memcmp(magic, "UEAGLE3\x01", 8) != 0)
      throw std::runtime_error("UEAGLE3: bad magic in " + path);
    f.read(reinterpret_cast<char *>(&h_dim), 4);
    f.read(reinterpret_cast<char *>(&d), 4);
    f.read(reinterpret_cast<char *>(&ffn), 4);
    f.read(reinterpret_cast<char *>(&blocks), 4);
    f.read(reinterpret_cast<char *>(&vocab), 4);
    shortlist.resize(vocab);
    f.read(reinterpret_cast<char *>(shortlist.data()), std::streamsize(vocab * 4u));
    enorm.resize(h_dim);
    hnorm.resize(h_dim);
    f.read(reinterpret_cast<char *>(enorm.data()), std::streamsize(h_dim * 4u));
    f.read(reinterpret_cast<char *>(hnorm.data()), std::streamsize(h_dim * 4u));
    in_proj.read(f, d, 2u * h_dim);
    blks.resize(blocks);
    for (uint32_t b = 0; b < blocks; ++b) {
      blks[b].norm.resize(d);
      f.read(reinterpret_cast<char *>(blks[b].norm.data()), std::streamsize(d * 4u));
      blks[b].w_gu.read(f, 2u * ffn, d);
      blks[b].w_dn.read(f, d, ffn);
    }
    out_norm.resize(d);
    f.read(reinterpret_cast<char *>(out_norm.data()), std::streamsize(d * 4u));
    head.read(f, vocab, d);
    hid_proj.read(f, h_dim, d);
    loaded_ = true;
    // Scratch buffers
    cat_.resize(2u * h_dim);
    z_.resize(d);
    zn_.resize(d);
    gu_.resize(2u * ffn);
    mid_.resize(ffn);
    dn_.resize(d);
    logits_.resize(vocab);
    return true;
  }

  bool loaded() const { return loaded_; }

  static void rms_norm(const float *x, const float *w, float *out, uint32_t n, float eps = 1e-6f) {
    float ss = 0.0f;
    for (uint32_t i = 0; i < n; ++i) ss += x[i] * x[i];
    float inv = 1.0f / std::sqrt(ss / float(n) + eps);
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
  }

  // Returns greedy drafted token ID (mapped back through shortlist); optionally writes predicted hidden[h_dim].
  uint32_t draft_step(const float *emb, const float *hid, float *outHid = nullptr,
                      uint32_t *outTopK = nullptr, uint32_t k = 0) {
    rms_norm(emb, enorm.data(), cat_.data(), h_dim);
    rms_norm(hid, hnorm.data(), cat_.data() + h_dim, h_dim);
    in_proj.matvec(cat_.data(), z_.data());
    for (const auto &blk : blks) {
      rms_norm(z_.data(), blk.norm.data(), zn_.data(), d);
      blk.w_gu.matvec(zn_.data(), gu_.data());
      for (uint32_t i = 0; i < ffn; ++i) {
        float g = gu_[i];
        mid_[i] = (g / (1.0f + std::exp(-g))) * gu_[ffn + i];
      }
      blk.w_dn.matvec(mid_.data(), dn_.data());
      for (uint32_t i = 0; i < d; ++i) z_[i] += dn_[i];
    }
    rms_norm(z_.data(), out_norm.data(), zn_.data(), d);
    head.matvec(zn_.data(), logits_.data());
    if (outHid) hid_proj.matvec(zn_.data(), outHid);

    uint32_t best = 0;
    float bestV = logits_[0];
    for (uint32_t i = 1; i < vocab; ++i) {
      if (logits_[i] > bestV) { bestV = logits_[i]; best = i; }
    }
    if (outTopK && k > 0) {
      std::vector<uint32_t> idx(vocab);
      for (uint32_t i = 0; i < vocab; ++i) idx[i] = i;
      uint32_t kk = std::min(k, vocab);
      std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                        [&](uint32_t a, uint32_t b) { return logits_[a] > logits_[b]; });
      for (uint32_t i = 0; i < kk; ++i) outTopK[i] = shortlist[idx[i]];
    }
    return shortlist[best];
  }

private:
  bool loaded_ = false;
  std::vector<float> cat_, z_, zn_, gu_, mid_, dn_, logits_;
};

} // namespace hx
