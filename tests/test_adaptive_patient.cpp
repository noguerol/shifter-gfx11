// c++ -std=c++20 -O2 -Isrc tests/test_adaptive_patient.cpp -o build/test_adaptive_patient
#include "adaptive_k.hpp"
#include <cassert>

int main() {
  eng::AdaptiveK patient(true, true);
  assert(patient.limit(4) == 4);

  patient.round(4, 4, 1);
  patient.round(4, 4, 0);
  assert(!patient.capped());
  assert(patient.limit(4) == 4);

  patient.round(4, 4, 1);
  assert(patient.capped());
  assert(patient.limit(4) == 1);

  patient.round(4, 1, 1);
  patient.round(4, 1, 1);
  assert(patient.capped());
  patient.round(4, 1, 1);
  assert(!patient.capped());
  assert(patient.limit(4) == 4);

  patient.round(4, 4, 0);
  patient.round(4, 4, 0);
  assert(!patient.capped());
  patient.reset();
  assert(!patient.capped());
  assert(patient.limit(4) == 4);

  eng::AdaptiveK standard(true);
  standard.round(4, 4, 1);
  standard.round(4, 4, 0);
  assert(standard.capped());
  assert(standard.limit(4) == 1);

  eng::AdaptiveK disabled(false, true);
  disabled.round(4, 4, 0);
  disabled.round(4, 4, 0);
  disabled.round(4, 4, 0);
  assert(!disabled.capped());
  assert(disabled.limit(4) == 4);
}
