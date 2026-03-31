#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "data_op_test.hpp"

int main() {
  doctest::Context context;
  int result = context.run();
  return result;
}
