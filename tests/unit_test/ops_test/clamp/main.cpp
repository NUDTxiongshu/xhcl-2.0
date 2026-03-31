#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "ops_test.hpp"

int main() {
  doctest::Context context;
  int result = context.run();
  return result;
}
