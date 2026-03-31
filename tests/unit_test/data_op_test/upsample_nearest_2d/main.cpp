#define DOCTEST_CONFIG_IMPLEMENT
#include "data_op_test.hpp"
#include "doctest.h"

std::vector<std::vector<int64_t>> data_shape = {{1, 1, 2, 2},
                                                {1, 3, 32, 32},
                                                {1, 3, 256, 256},
                                                {1, 32, 256, 256},
                                                {1, 32, 512, 512}};

int main() {
  doctest::Context context;
  int result = context.run();
  return result;
}
