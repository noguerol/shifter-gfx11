#pragma once

#include <cstdint>

namespace decode_topk {

// A missing, malformed, or out-of-range override leaves the configured value intact.
inline uint32_t single_token_count(const char *value, uint32_t configured) noexcept {
  if (!value || !value[0] || value[0] < '1' || value[0] > '8')
    return configured;
  if (!value[1]) {
    const uint32_t requested = static_cast<uint32_t>(value[0] - '0');
    return requested < configured ? requested : configured;
  }
  return configured;
}

inline uint32_t router_experts(uint32_t experts, uint32_t selected, uint32_t configured,
                               bool preserve_mass) noexcept {
  return preserve_mass && selected < configured ? (experts | 0x80000000u) : experts;
}

}  // namespace decode_topk
