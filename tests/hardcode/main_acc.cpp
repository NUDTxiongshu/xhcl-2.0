#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
// #include "./include/supa/ops.h"

int main() {
  doctest::Context context;
  int result = context.run();
  return result;
}
