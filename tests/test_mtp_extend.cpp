#include "mtp_extend.hpp"

#include <cassert>
#include <limits>

int main() {
  using eng::mtp_extend_guard;

  assert(mtp_extend_guard(0.99f, 8, 8, 8));
  assert(mtp_extend_guard(1.0f, 8, 8, 8));
  assert(!mtp_extend_guard(0.989999f, 8, 8, 8));
  assert(!mtp_extend_guard(1.000001f, 8, 8, 8));
  assert(!mtp_extend_guard(std::numeric_limits<float>::quiet_NaN(), 8, 8, 8));

  assert(!mtp_extend_guard(0.99f, 7, 8, 8));
  assert(!mtp_extend_guard(0.99f, 8, 7, 8));
  assert(!mtp_extend_guard(0.99f, 8, 8, 7));
  assert(!mtp_extend_guard(0.99f, 0, 0, 0));
}
