// Stdio worker for serve.py: one JSON request per input line, JSON replies.
//   {"op":"info"}                         -> {"vocab":..,"capacity":..,"pos":..,"spec_k":..}
//   {"op":"reset"}
//   {"op":"snapshot","slot":0,"kv":false} / {"op":"restore","slot":0} -> {"ok":bool,"pos":..}
//   {"op":"save_snapshot","slot":0,"path":"..."} / {"op":"load_snapshot","slot":0,"path":"..."} -> {"ok":bool}
//   {"op":"feed","ids":[...][,"need_logits":false]} -> {"pos":..}  (consumes the tokens)
//   {"op":"begin","stop":[ids],"temperature":..,"top_k":..,"top_p":..,
//    "min_p":..,"presence_penalty":..,"repetition_penalty":..,"seed":..}  -> sampling for a request
//   {"op":"next"[,"force_token":id]}  -> {"tok":id,"consumed":bool,"pos":..}
//   {"op":"next_spec","max":N} -> {"toks":[...],"consumed":[...],"pos":..,"drafted":..,"accepted":..}
#include "serve.hpp"

#include "sampler.hpp"
#include "hx_lookup.hpp"
#include "adaptive_k.hpp"
#include "mtp_extend.hpp"
#include <cstdlib>
#include <cstring>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <iostream>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace eng {

using json = nlohmann::json;

static std::vector<uint8_t> decode_b64(const std::string &in) {
  static const int8_t T[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
      52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
      15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
      41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  std::vector<uint8_t> out;
  out.reserve((in.size() / 4) * 3);
  uint32_t val = 0;
  int bits = -8;
  for (unsigned char c : in) {
    int d = T[c];
    if (d < 0) continue;
    val = (val << 6) | uint32_t(d);
    bits += 6;
    if (bits >= 0) {
      out.push_back(uint8_t((val >> bits) & 0xFFu));
      bits -= 8;
    }
  }
  return out;
}

static void reply(const json &j) {
  std::string s = j.dump();
  std::fwrite(s.data(), 1, s.size(), stdout);
  std::fputc('\n', stdout);
  std::fflush(stdout);
}

int serve_stdio(Model &m) {
  std::string line;
  std::mt19937_64 rng(0x5eed);
  SampleParams sp;
  std::unordered_set<uint32_t> stop, seen;
  std::unordered_map<int32_t, std::unordered_set<uint32_t>> slotSeen;
  std::optional<uint32_t> pendingTok;
  // shifter-gfx11: reuse verification rows and optional exact suffix proposals.
  std::vector<std::vector<float>> tlogits;
  HxLookup lookup;
  // shifter-gfx11: widen drafts only after rounds whose drafts were all accepted.
  unsigned streak = 0;
  unsigned streakNeed = 0;
  if (const char *e = std::getenv("HX_STREAK")) streakNeed = unsigned(std::atoi(e));
  const char *lookupEnv = std::getenv("HX_LOOKUP");
  // "1": lookup drafts replace the neural drafter. "agree": only widen a draft
  // whose first token the neural drafter also proposed.
  const std::string lookupMode = lookupEnv ? std::string(lookupEnv) : "";
  const bool useLookup = (lookupMode == "1" || lookupMode == "agree") && (m.is_qwen4() || m.is_inkling());
  const char *extendEnv = std::getenv("HX_MTP_EXTEND");
  const bool mtpExtend = extendEnv && std::string(extendEnv) == "1";
  const char *adaptiveEnv = std::getenv("HX_ADAPTIVE_K");
  const bool adaptiveEnabled = adaptiveEnv && std::strcmp(adaptiveEnv, "1") == 0 &&
      m.is_qwen4() && m.spec_k() == 4 && !m.dspark_enabled();
  const char *patient = std::getenv("HX_ADAPTIVE_PATIENT");
  AdaptiveK adaptiveK(adaptiveEnabled, patient && std::string(patient) == "1");
  {
    const auto gm = m.gpu_memory();
    reply({{"ready", true}, {"vocab", m.config().vocab}, {"capacity", m.capacity()},
           {"mtp", m.mtp_enabled()}, {"spec_k", m.spec_k()}, {"vision", m.vision_enabled()},
           {"kv_row_bytes", m.kv_row_bytes()},
           {"snapshot_bytes_per_token", m.snapshot_bytes_per_token()},
           {"snapshot_state_bytes", m.snapshot_state_bytes()},
           {"caps", {{"force_token", true}, {"mem_info_live", true}}},
           {"memory", {{"allocated_bytes", m.gpu_allocated()},
                       {"allocated_device_bytes", gm.allocatedDevice},
                       {"allocated_host_bytes", gm.allocatedHost},
                       {"device_local_bytes", gm.deviceLocalBytes},
                       {"device_local_budget", gm.deviceLocalBudget},
                       {"device_local_usage", gm.deviceLocalUsage},
                       {"host_bytes", gm.hostBytes},
                       {"host_budget", gm.hostBudget},
                       {"host_usage", gm.hostUsage},
                       {"budget_query", gm.budgetQuery},
                       {"kv_qsa_committed_bytes", m.kv_qsa_committed_bytes()},
                       {"snapshot_bytes", m.snapshot_bytes()}}}});
  }
  while (std::getline(std::cin, line)) {
    if (line.empty())
      continue;
    try {
      json r = json::parse(line);
      std::string op = r.value("op", "");
      if (op == "info") {
        reply({{"vocab", m.config().vocab}, {"capacity", m.capacity()},
               {"pos", m.position()}, {"mtp", m.mtp_enabled()}, {"spec_k", m.spec_k()},
               {"vision", m.vision_enabled()},
               {"snapshot_bytes_per_token", m.snapshot_bytes_per_token()},
               {"snapshot_state_bytes", m.snapshot_state_bytes()},
               {"kv_qsa_committed_bytes", m.kv_qsa_committed_bytes()},
               {"snapshot_bytes", m.snapshot_bytes()},
               {"caps", {{"force_token", true}, {"mem_info_live", true}}}});
      } else if (op == "reset") {
        adaptiveK.reset();
        m.reset();
        lookup.clear();
        pendingTok.reset();
        reply({{"pos", m.position()}});
      } else if (op == "snapshot") {
        bool kv = r.value("kv", false);
        int32_t parent = r.value("parent", -1);
        uint32_t prefixPos = r.value("prefix_pos", 0u);
        m.snapshot(r.value("slot", 0u), kv, parent, prefixPos);
        reply({{"ok", true}, {"pos", m.position()}, {"kv", kv}, {"cow", parent >= 0 && prefixPos > 0},
               {"bytes", m.snapshot_bytes()}});
      } else if (op == "restore") {
        adaptiveK.reset();
        lookup.clear();
        bool ok = m.restore(r.value("slot", 0u));
        pendingTok.reset();
        reply({{"ok", ok}, {"pos", m.position()}});
      } else if (op == "save_snapshot") {
        bool ok = m.save_snapshot(r.value("slot", 0u), r.at("path").get<std::string>());
        reply({{"ok", ok}});
      } else if (op == "load_snapshot") {
        bool ok = m.load_snapshot(r.value("slot", 0u), r.at("path").get<std::string>());
        reply({{"ok", ok}});
      } else if (op == "free_snapshot") {
        m.free_snapshot(r.value("slot", 0u));
        reply({{"ok", true}, {"bytes", m.snapshot_bytes()}});
      } else if (op == "select_slot") {
        bool ok = m.select_slot(r.value("slot", 0u));
        reply({{"ok", ok}, {"slot", m.active_slot()}, {"pos", m.position()}});
      } else if (op == "release_idle_slots") {
        m.release_idle_slots();
        reply({{"ok", true}});
      } else if (op == "decode_batch") {
        adaptiveK.reset();
        // F4 + M-A1 + M-A6: batched multi-slot decode sharing all dense, MoE (deduped), and head weights.
        auto slots = r.at("slots").get<std::vector<int32_t>>();
        auto ids = r.at("ids").get<std::vector<uint32_t>>();
        std::vector<std::vector<float>> logits;
        auto t0 = std::chrono::steady_clock::now();
        bool ok = m.decode_batch(slots, ids, logits);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!ok) {
          reply({{"ok", false}});
        } else {
          if (auto tm = m.last_timing(); !tm.empty())
            std::fprintf(stderr, "decode_batch timing %s\n", json({{"batch", slots.size()}, {"ms", tm}}).dump().c_str());
          // Anti-looping fix: respect optional per-batch/per-slot sampling (temp/top_k/top_p/penalties)
          // instead of pure greedy argmax when running multi-slot concurrent agents.
          json toks = json::array();
          bool hasSampling = r.contains("sampling") && r["sampling"].is_array() && r["sampling"].size() == logits.size();
          for (size_t bi = 0; bi < logits.size(); ++bi) {
            auto &row = logits[bi];
            if (hasSampling) {
              const auto &sj = r["sampling"][bi];
              SampleParams bsp;
              bsp.temperature = sj.value("temperature", 0.0f);
              bsp.topK = sj.value("top_k", 0u);
              bsp.topP = sj.value("top_p", 1.0f);
              bsp.minP = sj.value("min_p", 0.0f);
              bsp.presence = sj.value("presence_penalty", 0.0f);
              bsp.repetition = sj.value("repetition_penalty", 1.0f);
              auto &sSet = slotSeen[slots[bi]];
              if (sj.value("reset_seen", false)) sSet.clear();
              uint32_t chosen = sample(row, bsp, rng, sSet);
              sSet.insert(chosen);
              toks.push_back(chosen);
            } else {
              uint32_t best = 0;
              float bv = row[0];
              for (uint32_t j = 1; j < row.size(); ++j) {
                if (row[j] > bv) { bv = row[j]; best = j; }
              }
              toks.push_back(best);
            }
          }
          reply({{"ok", true}, {"toks", toks}, {"ms", ms}, {"pos", m.position()}});
        }
      } else if (op == "decode_batch_spec") {
        adaptiveK.reset();
        // Multi-slot speculative decode (B=2, K=1 => Tn=4 <= MaxVerify): shares all weights across
        // current tokens and K=1 lookahead drafts per slot with zero-copy GDN/PLE state swap on accept.
        auto slots = r.at("slots").get<std::vector<int32_t>>();
        auto ids = r.at("ids").get<std::vector<uint32_t>>();
        auto drafts = r.at("drafts").get<std::vector<uint32_t>>();
        std::vector<std::vector<float>> l0, l1;
        auto t0 = std::chrono::steady_clock::now();
        bool ok = m.decode_batch_spec(slots, ids, drafts, l0, l1);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!ok) {
          reply({{"ok", false}});
        } else {
          auto argmax = [](const std::vector<float> &row) -> uint32_t {
            uint32_t best = 0;
            float bv = row[0];
            for (uint32_t j = 1; j < row.size(); ++j)
              if (row[j] > bv) { bv = row[j]; best = j; }
            return best;
          };
          const size_t B = slots.size();
          bool hasSampling = r.contains("sampling") && r["sampling"].is_array() && r["sampling"].size() == B;
          std::vector<uint8_t> acc(B, 0);
          json toks = json::array();
          json accepted = json::array();
          for (size_t b = 0; b < B; ++b) {
            if (hasSampling) {
              const auto &sj = r["sampling"][b];
              SampleParams bsp;
              bsp.temperature = sj.value("temperature", 0.0f);
              bsp.topK = sj.value("top_k", 0u);
              bsp.topP = sj.value("top_p", 1.0f);
              bsp.minP = sj.value("min_p", 0.0f);
              bsp.presence = sj.value("presence_penalty", 0.0f);
              bsp.repetition = sj.value("repetition_penalty", 1.0f);
              auto &sSet = slotSeen[slots[b]];
              if (sj.value("reset_seen", false)) sSet.clear();
              // Exact rejection sampling for deterministic draft d:
              // P(chosen == d) == p_target(d); P(chosen | chosen != d) == renormalized p_target \ {d}.
              uint32_t t_main = sample(l0[b], bsp, rng, sSet);
              sSet.insert(t_main);
              if (t_main == drafts[b]) {
                acc[b] = 1;
                uint32_t t_bonus = sample(l1[b], bsp, rng, sSet);
                sSet.insert(t_bonus);
                toks.push_back(json::array({drafts[b], t_bonus}));
                accepted.push_back(true);
              } else {
                acc[b] = 0;
                toks.push_back(json::array({t_main}));
                accepted.push_back(false);
              }
            } else {
              uint32_t t_main = argmax(l0[b]);
              if (t_main == drafts[b]) {
                acc[b] = 1;
                uint32_t t_bonus = argmax(l1[b]);
                toks.push_back(json::array({drafts[b], t_bonus}));
                accepted.push_back(true);
              } else {
                acc[b] = 0;
                toks.push_back(json::array({t_main}));
                accepted.push_back(false);
              }
            }
          }
          m.commit_batch_spec(slots, ids, drafts, acc);
          reply({{"ok", true}, {"toks", toks}, {"accepted", accepted}, {"ms", ms}, {"pos", m.position()}});
        }
      } else if (op == "decode_batch_spec_k") {
        adaptiveK.reset();
        // MS5: general multi-slot K-draft speculative verify (B * (K+1) <= MaxVerify=8),
        // zero-copy GDN/PLE state swap on exact keep count per slot.
        auto slots = r.at("slots").get<std::vector<int32_t>>();
        auto ids = r.at("ids").get<std::vector<uint32_t>>();
        auto drafts = r.at("drafts").get<std::vector<std::vector<uint32_t>>>();
        std::vector<std::vector<std::vector<float>>> logits;
        auto t0 = std::chrono::steady_clock::now();
        bool ok = m.decode_batch_spec_k(slots, ids, drafts, logits);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (!ok) {
          reply({{"ok", false}});
        } else {
          auto argmax = [](const std::vector<float> &row) -> uint32_t {
            uint32_t best = 0;
            float bv = row[0];
            for (uint32_t j = 1; j < row.size(); ++j)
              if (row[j] > bv) { bv = row[j]; best = j; }
            return best;
          };
          const size_t B = slots.size();
          const size_t K = drafts[0].size();
          bool hasSampling = r.contains("sampling") && r["sampling"].is_array() && r["sampling"].size() == B;
          std::vector<uint32_t> keep(B, 1u);
          json toks = json::array();
          json keeps = json::array();
          for (size_t b = 0; b < B; ++b) {
            SampleParams bsp;
            auto &sSet = slotSeen[slots[b]];
            if (hasSampling) {
              const auto &sj = r["sampling"][b];
              bsp.temperature = sj.value("temperature", 0.0f);
              bsp.topK = sj.value("top_k", 0u);
              bsp.topP = sj.value("top_p", 1.0f);
              bsp.minP = sj.value("min_p", 0.0f);
              bsp.presence = sj.value("presence_penalty", 0.0f);
              bsp.repetition = sj.value("repetition_penalty", 1.0f);
              if (sj.value("reset_seen", false)) sSet.clear();
            }
            json seq = json::array();
            uint32_t kp = 1u;
            for (size_t k = 0; k <= K; ++k) {
              uint32_t chosen = hasSampling ? sample(logits[b][k], bsp, rng, sSet) : argmax(logits[b][k]);
              if (hasSampling) sSet.insert(chosen);
              seq.push_back(chosen);
              if (k < K && chosen == drafts[b][k]) {
                kp = uint32_t(k + 2u);
              } else {
                break;
              }
            }
            keep[b] = kp;
            toks.push_back(seq);
            keeps.push_back(kp);
          }
          m.commit_batch_spec_k(slots, ids, drafts, keep);
          reply({{"ok", true}, {"toks", toks}, {"keep", keeps}, {"ms", ms}, {"pos", m.position()}});
        }
      } else if (op == "mem_info") {
        const auto gm = m.gpu_memory();
        reply({{"allocated_bytes", m.gpu_allocated()},
               {"allocated_device_bytes", gm.allocatedDevice},
               {"allocated_host_bytes", gm.allocatedHost},
               {"device_local_bytes", gm.deviceLocalBytes},
               {"device_local_budget", gm.deviceLocalBudget},
               {"device_local_usage", gm.deviceLocalUsage},
               {"host_bytes", gm.hostBytes},
               {"host_budget", gm.hostBudget},
               {"host_usage", gm.hostUsage},
               {"budget_query", gm.budgetQuery},
               {"kv_qsa_committed_bytes", m.kv_qsa_committed_bytes()},
               {"shared_prefix_bytes", m.kv_shared_prefix_bytes()},
               {"private_suffix_bytes", m.kv_private_suffix_bytes()},
               {"blocks_total", m.kv_blocks_total()},
               {"blocks_shared", m.kv_blocks_shared()},
               {"snapshot_bytes", m.snapshot_bytes()},
               {"snapshot_bytes_per_token", m.snapshot_bytes_per_token()},
               {"snapshot_state_bytes", m.snapshot_state_bytes()},
               {"capacity", m.capacity()},
               {"pos", m.position()}});
      } else if (op == "feed") {
        adaptiveK.reset();
        auto ids = r["ids"].get<std::vector<uint32_t>>();
        if (m.position() + ids.size() > m.capacity())
          throw std::runtime_error("context capacity exceeded");
        pendingTok.reset();
        auto t0 = std::chrono::steady_clock::now();
        auto lastEmit = t0;
        struct ProgressGuard {
          Model &m;
          ~ProgressGuard() { m.set_progress_cb({}); }
        } pg{m};
        m.set_progress_cb([&](uint32_t done, uint32_t total) {
          auto now = std::chrono::steady_clock::now();
          if (std::chrono::duration<double>(now - lastEmit).count() >= 0.5) {
            double elapsed = std::chrono::duration<double>(now - t0).count();
            reply({{"progress", true}, {"done", done}, {"total", total}, {"seconds", elapsed}});
            lastEmit = now;
          }
        });
        if (r.contains("images") && r["images"].is_array() && !r["images"].empty()) {
          if (!m.vision_enabled())
            throw std::runtime_error("feed with images requires --mmproj");
          std::unique_ptr<VisionModel> tempVis;
          VisionModel *vp = m.vision();
          if (!vp && m.vision_on_demand()) {
            tempVis = m.create_on_demand_vision();
            vp = tempVis.get();
          }
          if (!vp)
            throw std::runtime_error("vision encoder unavailable");
          std::vector<ImageSpan> spans;
          const uint32_t factor = vp->patch_size() * vp->spatial_merge();
          for (const auto &im : r["images"]) {
            ImageSpan spn;
            spn.tokenOffset = im.at("offset").get<uint32_t>();
            uint32_t w = im.at("width").get<uint32_t>();
            uint32_t h = im.at("height").get<uint32_t>();
            std::vector<uint8_t> rgb = decode_b64(im.at("rgb_b64").get<std::string>());
            if (rgb.size() != size_t(w) * h * 3u)
              throw std::runtime_error("image rgb_b64 byte length mismatch");
            spn.nx = w / factor;
            spn.ny = h / factor;
            vp->encode_rgb_u8(rgb.data(), w, h, spn.emb);
            spans.push_back(std::move(spn));
          }
          tempVis.reset(); // Immediately free on-demand vision GPU memory before text prefill!
          m.prefill_multimodal(ids, spans);
        } else {
          m.prefill(ids, r.value("need_logits", true));
        }
        if (useLookup) lookup.append(ids);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (auto tm = m.last_timing(); !tm.empty()) {
          std::fprintf(stderr, "feed %zu tokens @%u: %.1f ms wall\n", ids.size(),
                       m.position() - uint32_t(ids.size()), s * 1e3);
          for (auto &[k, v] : tm)
            std::fprintf(stderr, "   %-12s %8.2f ms\n", k.c_str(), v);
        }
        reply({{"pos", m.position()}, {"seconds", s}});
      } else if (op == "begin") {
        adaptiveK.reset();
        sp = SampleParams{};
        sp.temperature = r.value("temperature", 0.0f);
        sp.topK = r.value("top_k", 0u);
        sp.topP = r.value("top_p", 1.0f);
        sp.minP = r.value("min_p", 0.0f);
        sp.presence = r.value("presence_penalty", 0.0f);
        sp.repetition = r.value("repetition_penalty", 1.0f);
        if (!(sp.repetition > 0.0f))
          throw std::runtime_error("repetition_penalty must be > 0");
        if (r.contains("seed") && !r["seed"].is_null())
          rng.seed(r["seed"].get<uint64_t>());
        stop.clear();
        if (r.contains("stop"))
          for (auto &t : r["stop"])
            stop.insert(t.get<uint32_t>());
        seen.clear();
        if (r.value("resume_batch_seen", false))
          seen.swap(slotSeen[m.active_slot()]);
        pendingTok.reset();
        streak = 0;
        json beginReply = {{"ok", true}};
        if (r.value("early_first", false) && !m.current_logits().empty()) {
          // next or next_spec consumes this exact draw and updates seen once.
          pendingTok = sample(m.current_logits(), sp, rng, seen);
          beginReply["first_tok"] = *pendingTok;
        }
        reply(beginReply);
      } else if (op == "next") {
        const auto &logits = m.current_logits();
        if (logits.empty())
          throw std::runtime_error("next before any feed");
        // Optional forced token, fully validated before any state changes.
        std::optional<uint32_t> forced;
        if (r.contains("force_token")) {
          const auto &ft = r["force_token"];
          if (!ft.is_number_integer())
            throw std::runtime_error("force_token must be an integer");
          if (pendingTok)
            throw std::runtime_error("force_token not allowed with pending token");
          const uint64_t vocab = m.config().vocab;
          if (ft.is_number_unsigned()) {
            const uint64_t id = ft.get<uint64_t>();
            if (id >= vocab)
              throw std::runtime_error("force_token out of range");
            forced = uint32_t(id);
          } else {
            const int64_t id = ft.get<int64_t>();
            if (id < 0 || uint64_t(id) >= vocab)
              throw std::runtime_error("force_token out of range");
            forced = uint32_t(id);
          }
        }
        uint32_t tok;
        if (forced) {
          tok = *forced;
        } else if (pendingTok) {
          tok = *pendingTok;
          pendingTok.reset();
        } else {
          tok = sample(logits, sp, rng, seen);
        }
        seen.insert(tok);
        bool consumed = false;
        if (!stop.count(tok) && m.position() < m.capacity()) {
          m.step(tok);
          if (useLookup) lookup.append({&tok, 1});
          consumed = true;
        }
        reply({{"tok", tok}, {"consumed", consumed}, {"pos", m.position()}});
      } else if (op == "next_spec") {
        const auto &logits = m.current_logits();
        if (logits.empty())
          throw std::runtime_error("next_spec before any feed");
        uint32_t maxNew = r.value("max", 16u);
        if (maxNew == 0) {
          reply({{"toks", json::array()}, {"consumed", json::array()},
                 {"pos", m.position()}, {"drafted", 0}, {"accepted", 0}});
          continue;
        }
        uint32_t tok0;
        if (pendingTok) {
          tok0 = *pendingTok;
          pendingTok.reset();
        } else {
          tok0 = sample(logits, sp, rng, seen);
        }
        seen.insert(tok0);
        if (stop.count(tok0) || m.position() >= m.capacity()) {
          reply({{"toks", {tok0}}, {"consumed", {false}},
                 {"pos", m.position()}, {"drafted", 0}, {"accepted", 0}});
          continue;
        }
        uint32_t remCap = m.capacity() - m.position();
        uint32_t K = 0, K0 = 0;
        if (m.spec_k() > 0 && m.position() > 0 && maxNew > 1 && remCap > 1)
          K = std::min({m.spec_k(), m.max_verify() - 1, maxNew - 1, remCap - 1});
        K0 = K;
        const bool adaptiveEligible = adaptiveEnabled && sp.temperature <= 0.f &&
            sp.presence == 0.f && sp.repetition == 1.0f;
        if (K == 0) {
          m.step(tok0);
          if (useLookup) lookup.append({&tok0, 1});
          reply({{"toks", {tok0}}, {"consumed", {true}},
                 {"pos", m.position()}, {"drafted", 0}, {"accepted", 0}});
          continue;
        }

        // Draft up to K tokens with MTP (lossless cumulative-confidence early-exit).
        std::vector<uint32_t> batch{tok0};
        batch.reserve(1 + K);
        std::vector<SparseDist> draftDists;
        draftDists.reserve(K);
        auto draftSeen = seen;
        uint32_t cur = tok0;
        const auto &sl = m.mtp_shortlist();
        const bool useShort = !sl.empty();
        std::span<const uint32_t> idMap = useShort ? std::span<const uint32_t>(sl)
                                                   : std::span<const uint32_t>{};
        const auto specConf = spec_conf_thresholds();
        const bool useConf = specConf[0] > 0.f || specConf[1] > 0.f || specConf[2] > 0.f;
        float cumConf = 1.0f;
        std::span<const uint32_t> copied;
        const bool agreeMode = lookupMode == "agree";
        // Approximate kernels may change tokens; this opt-in only adjusts K, not sampling.
        // Qwen: a fourth draft pays off on literal copies and loses on prose.
        const bool wide = !m.is_qwen4() || !useLookup || !streakNeed || streak >= streakNeed;
        if (useLookup && sp.temperature <= 0.f && !agreeMode && wide)
          copied = lookup.propose(tok0, K0);
        // Adaptive K and the existing Qwen lookup cap apply only to neural drafts,
        // after lookup has had the full legal width available.
        K = adaptiveEligible && copied.empty() ? adaptiveK.limit(K0) : K0;
        if (useLookup && m.is_qwen4() && copied.empty()) K = std::min(K, 3u);
        if (!copied.empty() || m.dspark_enabled()) {
          auto props = copied.empty() ? m.dspark_draft_block(tok0, K)
                                      : std::vector<uint32_t>(copied.begin(), copied.end());
          for (uint32_t dtok : props) {
            SparseDist q;
            q.items.emplace_back(dtok, 1.0);
            draftDists.push_back(std::move(q));
            batch.push_back(dtok);
            draftSeen.insert(dtok);
            if (stop.count(dtok)) break;
          }
        } else if (sp.temperature <= 0.f && sp.presence == 0.f && sp.repetition == 1.0f) {
          const bool extendCandidate = mtpExtend && m.is_qwen4() && m.spec_k() == 4 &&
                                       !agreeMode && K >= 3;
          for (uint32_t d = 0; d < K; ++d) {
            float peak = 1.0f;
            uint32_t dtok = m.mtp_draft_greedy(cur, m.position() - 1 + d, d > 0, useShort,
                                               (useConf || (d == 0 && extendCandidate)) ? &peak : nullptr);
            if (useConf) {
              cumConf *= peak;
              float dropThr = (d == 0) ? specConf[2] : specConf[1];
              if (dropThr > 0.f && cumConf < dropThr) break;
            }
            SparseDist q;
            q.items.emplace_back(dtok, 1.0);
            draftDists.push_back(std::move(q));
            batch.push_back(dtok);
            draftSeen.insert(dtok);
            cur = dtok;
            if (stop.count(dtok)) break;
            if (useConf && specConf[0] > 0.f && cumConf < specConf[0]) break;
            if (d == 0 && extendCandidate &&
                mtp_extend_guard(peak, maxNew, remCap, m.max_verify()))
              K = 6;
          }
        } else {
          for (uint32_t d = 0; d < K; ++d) {
            auto dl = m.mtp_draft(cur, m.position() - 1 + d, d > 0, useShort);
            if (useConf) {
              cumConf *= draft_confidence(dl);
              float dropThr = (d == 0) ? specConf[2] : specConf[1];
              if (dropThr > 0.f && cumConf < dropThr)
                break;
            }
            auto q = sample_dist(dl, idMap, sp, draftSeen);
            uint32_t dtok = draw_dist(q, rng);
            draftDists.push_back(std::move(q));
            batch.push_back(dtok);
            draftSeen.insert(dtok);
            cur = dtok;
            if (stop.count(dtok))
              break;
            if (useConf && specConf[0] > 0.f && cumConf < specConf[0])
              break;
          }
        }
        bool widened = !copied.empty();
        if (agreeMode && batch.size() >= 2 && wide) {
          auto wide = lookup.propose(tok0, K0);
          // Same first token from two independent sources: keep the longer
          // exact continuation. Otherwise the neural draft stands unchanged.
          if (!wide.empty() && wide[0] == batch[1]) {
            batch.resize(1);
            draftDists.clear();
            for (uint32_t dtok : wide) {
              SparseDist q;
              q.items.emplace_back(dtok, 1.0);
              draftDists.push_back(std::move(q));
              batch.push_back(dtok);
              if (stop.count(dtok)) break;
            }
            widened = true;
          }
        }
        const uint32_t drafted = uint32_t(batch.size() - 1);
        if (drafted == 0) {
          m.step(tok0);
          if (useLookup) lookup.append({&tok0, 1});
          reply({{"toks", {tok0}}, {"consumed", {true}},
                 {"pos", m.position()}, {"drafted", 0}, {"accepted", 0}});
          continue;
        }

        // Verify all tokens in one GPU submission.
        static const uint32_t copyTopK = []() -> uint32_t {
          const char *e = std::getenv("HX_SPEC_TOPK_COPY");
          if (!e) return 0u;
          int v = std::atoi(e);
          return (v >= 1 && v <= 8) ? uint32_t(v) : 0u;
        }();
        // Tarea #3 (R6): Adaptive HX_SPEC_TOPK — drop to easyTopK (default 4) after >=2 consecutive
        // 100%-accepted rounds, revert immediately to full HX_SPEC_TOPK on any rejection.
        static const uint32_t easyTopK = []() -> uint32_t {
          const char *e = std::getenv("HX_SPEC_ADAPTIVE");
          if (!e || std::atoi(e) == 0) return 0u;
          const char *kv = std::getenv("HX_SPEC_TOPK_EASY");
          int v = kv ? std::atoi(kv) : 4;
          return (v >= 1 && v <= 8) ? uint32_t(v) : 4u;
        }();
        uint32_t tkOvr = 0u;
        if (!copied.empty() && copyTopK > 0u) tkOvr = copyTopK;
        else if (easyTopK > 0u && streak >= 2u) tkOvr = easyTopK;
        m.set_verify_topk_override(tkOvr);
        m.verify_forward(batch, tlogits);
        m.set_verify_topk_override(0u);
        // Bypassing the MTP draft skips its anchor KV write. Commit must
        // rebuild that row even on rejection of the first proposed token.
        auto commit = [&](uint32_t count) {
          // "agree" drafts still ran the neural drafter, which wrote the
          // anchor's MTP row; only "1" (drafter skipped) needs it rebuilt.
          const bool drafterRan = copied.empty();
          m.verify_commit(batch, count, tlogits[count - 1], drafterRan);
          if (useLookup) lookup.append({batch.data(), count});
          if (widened) lookup.feedback(count - 1);
        };

        std::vector<uint32_t> outToks{tok0};
        std::vector<bool> outConsumed{true};
        uint32_t keep = 1, accepted = 0;
        bool done = false;

        for (uint32_t d = 0; d < drafted; ++d) {
          auto p = sample_dist(tlogits[d], {}, sp, seen);
          uint32_t corr = 0;
          bool ok = verify_sample(batch[d + 1], draftDists[d], p, rng, corr);
          uint32_t emit = ok ? batch[d + 1] : corr;
          seen.insert(emit);
          if (stop.count(emit)) {
            commit(keep);
            outToks.push_back(emit);
            outConsumed.push_back(false);
            done = true;
            break;
          }
          if (ok) {
            ++accepted;
            ++keep;
            outToks.push_back(emit);
            outConsumed.push_back(true);
          } else {
            commit(keep);
            pendingTok = emit;
            done = true;
            break;
          }
        }
        if (!done) {
          commit(keep);
          uint32_t bonus = sample(tlogits[keep - 1], sp, rng, seen);
          seen.insert(bonus);
          if (stop.count(bonus) && outToks.size() < maxNew) {
            outToks.push_back(bonus);
            outConsumed.push_back(false);
          } else {
            pendingTok = bonus;
          }
        }
        reply({{"toks", outToks}, {"consumed", outConsumed},
               {"pos", m.position()}, {"drafted", drafted}, {"accepted", accepted},
               {"lookup", widened}, {"streak", streak}});
        if (adaptiveEligible && copied.empty()) adaptiveK.round(K0, drafted, accepted, widened);
        streak = accepted == drafted ? streak + 1 : 0;
      } else if (op == "take_pending") {
        // Hand a request from the single-slot next_spec protocol to the
        // multi-batch decode protocol. next_spec leaves the next sampled token
        // in pendingTok (or, after a zero-draft step, in lastLogits_) without
        // consuming it for batch decode; return it as an unconsumed token.
        uint32_t tok = 0;
        bool wasPending = false;
        if (pendingTok) {
          tok = *pendingTok;
          pendingTok.reset();
          wasPending = true;
        } else {
          const auto &logits = m.current_logits();
          if (logits.empty()) {
            reply({{"ok", false}, {"error", "take_pending before any feed"}});
            continue;
          }
          tok = sample(logits, sp, rng, seen);
          seen.insert(tok);
        }
        bool savedBatchSeen = r.value("save_batch_seen", false);
        if (savedBatchSeen) {
          seen.swap(slotSeen[m.active_slot()]);
          seen.clear();
        }
        reply({{"ok", true}, {"tok", tok}, {"pending", wasPending},
               {"batch_seen_saved", savedBatchSeen}});
      } else {
        reply({{"error", "unknown op " + op}});
      }
    } catch (const std::exception &e) {
      reply({{"error", e.what()}});
    }
  }
  return 0;
}

} // namespace eng
