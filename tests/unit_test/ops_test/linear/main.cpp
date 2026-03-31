#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "ops_test.hpp"

std::vector<int64_t> testSize = {120, 2299, 3399, 1499};

int main() {
  doctest::Context context;
  int result = context.run();
  return result;
}
