#define DOCTEST_CONFIG_IMPLEMENT
#include "data_op_test.hpp"
#include "doctest.h"

std::vector<std::vector<int64_t>> data_shape = {
    {2, 3, 4}, {3, 32, 32}, {3, 256, 256}, {32, 256, 256}, {32, 512, 512}};

int main() {
  doctest::Context context;
  int result = context.run();
  return result;
}
