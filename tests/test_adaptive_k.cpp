// c++ -std=c++20 -O2 -Isrc tests/test_adaptive_k.cpp -o build/test_adaptive_k
#include "adaptive_k.hpp"
#include <cassert>

int main() {
  eng::AdaptiveK k(true);
  assert(k.limit(4) == 4);

  // The cap applies only to a request for exactly four tokens.
  k.round(4, 3, 1);
  k.round(4, 2, 0);
  assert(k.capped());
  assert(k.limit(0) == 0);
  assert(k.limit(1) == 1);
  assert(k.limit(2) == 2);
  assert(k.limit(3) == 3);
  assert(k.limit(4) == 1);
  assert(k.limit(5) == 5);

  // Widened hits do not count toward narrow recovery: two real narrow hits
  // leave the cap active, and only the third real hit recovers.
  k.reset();
  k.round(4, 1, 0);
  k.round(4, 3, 1);
  assert(k.capped());
  k.round(4, 1, 1);
  k.round(4, 1, 1, true);
  k.round(4, 1, 1);
  assert(k.capped());
  k.round(4, 1, 1);
  assert(!k.capped());

  // Widened low rounds and successes cannot disrupt the real wide-low streak.
  k.reset();
  k.round(4, 1, 0);
  k.round(4, 1, 0, true);
  k.round(4, 1, 1, true);
  assert(!k.capped());
  k.round(4, 1, 0);
  assert(k.capped());

  // Two narrow hits followed by a failure restart recovery; caller-limited
  // successes do not recover the cap either.
  k.reset();
  k.round(4, 1, 0);
  k.round(4, 1, 0);
  assert(k.capped());
  k.round(4, 1, 1);
  k.round(4, 1, 1);
  k.round(4, 1, 0);
  k.round(4, 1, 1);
  k.round(3, 3, 3);
  k.round(2, 2, 2);
  assert(k.capped());
  k.round(4, 1, 1);
  k.round(4, 1, 1);
  assert(!k.capped());

  // Widened rounds, including a full success, are ignored between real lows.
  k.reset();
  k.round(4, 1, 0);
  k.round(4, 4, 4, true);
  assert(!k.capped());
  k.round(4, 1, 0);
  assert(k.capped());

  k.reset();
  k.round(4, 1, 0);
  k.round(4, 0, 0);
  k.round(3, 1, 0);
  assert(!k.capped());
  k.round(3, 3, 3);
  assert(!k.capped());
  k.round(4, 1, 0);
  assert(k.capped());

  // One low before reset and one after reset are not enough to cap.
  k.reset();
  k.round(4, 1, 0);
  assert(!k.capped());
  k.reset();
  assert(!k.capped() && k.limit(4) == 4);
  k.round(4, 1, 0);
  assert(!k.capped());

  // A good real wide round breaks the low-acceptance streak.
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
