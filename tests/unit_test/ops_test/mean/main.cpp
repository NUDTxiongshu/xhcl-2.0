#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "ops_test.hpp"

std::vector<int64_t> testSize = {25300, 51200, 65536, 102400, 204800};

int main() {
  doctest::Context context;
  int result = context.run();
  return result;
}
