#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "ops_test.hpp"

std::vector<xhcl::dims> idx_shape0 = {
    {1, 32, 32, 32}, {4, 32, 32 * 2, 32}, {4, 31, 31, 31 * 3}};
std::vector<xhcl::dims> idx_shape1 = {
    {1, 32, 1, 1}, {1, 1, 32 * 2, 1}, {1, 1, 31, 31 * 3}};

int main() {
  doctest::Context context;
  int result = context.run();
  return result;
}
