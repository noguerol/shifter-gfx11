#pragma once

#include <algorithm>
#include <cstdint>

namespace qsa_verify {

// Only the exact value "1" opts in; unset and all other values preserve defaults.
inline bool enabled(const char* value) {
  return value != nullptr && value[0] == '1' && value[1] == '\0';
}

// Chunk 0 is the reserved incomplete tail; the remaining chunks hold 32 pools each.
// A union of T top-K selections has at most min(maxRealPools, T * qsaTop)
// unique completed pools (disjoint selections attain this bound when possible).
inline std::uint32_t grouped_chunks(std::uint32_t maxRealPools,
                                     std::uint32_t T,
                                     std::uint32_t qsaTop) {
  return 1u + (std::min(maxRealPools, T * qsaTop) + 31u) / 32u;
}

// Grouped WMMA is available only for verify mode on cooperative-matrix hardware.
// The opt-in selects the existing per-row implementation instead.
inline bool use_per_row(bool verify_mode, bool cooperative_matrix,
                        bool force_per_row) {
  return !verify_mode || !cooperative_matrix || force_per_row;
}

}  // namespace qsa_verify
