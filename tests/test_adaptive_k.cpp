// c++ -std=c++20 -O2 -Isrc tests/test_adaptive_k.cpp -o build/test_adaptive_k
#include "adaptive_k.hpp"
#include <cassert>

int main() {
  eng::AdaptiveK k(true);
  assert(k.limit(4) == 4);

  // Wide rounds are counted even when MTP early-exits before drafting four.
  k.round(4, 3, 1);
  assert(!k.capped());
  k.round(4, 2, 0);
  assert(k.capped());
  assert(k.limit(4) == 1);
  assert(k.limit(1) == 1);

  // A nonempty low-acceptance wide round also counts after an early exit.
  k.reset();
  k.round(4, 1, 0);
  k.round(4, 3, 1);
  assert(k.capped());
  k.round(4, 1, 1);
  k.round(4, 1, 1);
  assert(k.capped());
  k.round(4, 1, 1);
  assert(!k.capped());

  // Empty and caller-limited rounds do not affect either streak.
  k.round(4, 1, 0);
  k.round(4, 0, 0);
  k.round(3, 3, 0);
  k.round(2, 2, 0);
  assert(!k.capped());
  k.round(4, 3, 0);
  k.round(4, 1, 0);
  assert(k.capped());

  // A failed narrow round breaks its recovery streak; reset clears all state.
  k.round(4, 1, 1);
  k.round(4, 1, 0);
  k.round(4, 1, 1);
  assert(k.capped());
  k.reset();
  assert(!k.capped() && k.limit(4) == 4);
  k.round(4, 1, 0);
  assert(!k.capped());
  k.reset();
  k.round(4, 1, 0);
  assert(!k.capped());
  k.round(4, 1, 0);
  assert(k.capped());

  // A good wide round breaks the streak of low-acceptance rounds.
  k.reset();
  k.round(4, 1, 0);
  k.round(4, 2, 2);
  k.round(4, 1, 0);
  assert(!k.capped());

  eng::AdaptiveK off(false);
  off.round(4, 4, 0);
  off.round(4, 3, 0);
  assert(!off.capped() && off.limit(4) == 4);
}
