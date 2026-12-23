// shifter-gfx11: short-lived exact suffix drafts. No cached logits or unverified output.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <vector>

namespace eng {
class HxLookup {
  static constexpr size_t window = 32768, match = 6;
  std::vector<uint32_t> history;
  unsigned cooldown = 0;
  const bool vote = std::getenv("HX_LOOKUP_VOTE") != nullptr;

public:
  void clear() { history.clear(); cooldown = 0; }
  void append(std::span<const uint32_t> ids) {
    if (ids.size() >= window) {
      history.assign(ids.end() - window, ids.end());
      return;
    }
    if (history.size() + ids.size() > 2 * window)
      history.erase(history.begin(), history.end() - window);
    history.insert(history.end(), ids.begin(), ids.end());
  }
  void feedback(unsigned accepted) { if (accepted == 0) cooldown = 3; }
  // The anchor is already sampled, but has not yet been consumed by the model.
  // Every proposal is verified by the target model, so a wrong guess only
  // costs one wider verify round.
  std::span<const uint32_t> propose(uint32_t anchor, unsigned k) {
    if (cooldown) { --cooldown; return {}; }
    if (!k || history.size() < match + k) return {};
    const size_t n = history.size(), lo = n > window ? n - window : 0;
    const auto tail = history.end() - (match - 1);
    if (!vote) {
      for (size_t i = n - k; i >= lo + match; --i) {
        if (history[i-1] != anchor) continue;
        if (std::equal(tail, history.end(), history.begin() + i - match))
          return {history.data()+i, k};
      }
      return {};
    }
    // Majority continuation over all matches; the most recent match of the
    // winning token is used (the scan runs from the newest position).
    std::pair<uint32_t, unsigned> tally[64];
    size_t lastSeen[64]{};
    unsigned used = 0, winSlot = 64;
    for (size_t i = n - k; i >= lo + match; --i) {
      if (history[i-1] != anchor) continue;
      if (!std::equal(tail, history.end(), history.begin() + i - match)) continue;
      unsigned slot = used;
      for (unsigned j = 0; j < used; ++j) if (tally[j].first == history[i]) { slot = j; break; }
      if (slot == used) {
        if (used == 64) continue;
        tally[used] = {history[i], 0};
        lastSeen[used] = i; // newest occurrence: the scan runs backwards
        used++;
      }
      unsigned votes = ++tally[slot].second;
      if (winSlot == 64 || votes > tally[winSlot].second ||
          (votes == tally[winSlot].second && lastSeen[slot] > lastSeen[winSlot])) winSlot = slot;
    }
    if (winSlot == 64) return {};
    return {history.data() + lastSeen[winSlot], k};
  }
};
} // namespace eng
