#define ANKERL_NANOBENCH_IMPLEMENT
#include "nanobench.h"
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "xhcl/xhcl.hpp"

int32_t warmup = 10;
int32_t epochs = 100;

std::vector<std::vector<int32_t>> shape_vec = {
    {1, 32, 128, 128},  {1, 32, 256, 256},  {1, 64, 128, 128},
    {1, 64, 256, 256},  {1, 64, 512, 512},  {1, 128, 128, 128},
    {1, 128, 256, 256}, {1, 128, 384, 384}, {1, 128, 512, 512},
    {1, 256, 64, 64}, {1, 256, 128, 128}, {1, 256, 256, 256}};

// std::vector<int32_t> filter_kernel = {1, 3, 5, 7, 9};

int main(int argc, char** argv) {
  doctest::Context context;
  // defaults
  context.addFilter("test-case-exclude",
                    "*math*");  // exclude test cases with "math" in their name
  context.setOption("abort-after",
                    5);  // stop test execution after 5 failed assertions
  context.setOption("order-by", "name");  // sort the test cases by their name
  context.applyCommandLine(argc, argv);

  // overrides
  context.setOption("no-breaks",
                    true);  // don't break in the debugger when assertions fail

  std::cout << "benchmark params :" << std::endl;
  std::cout << "--------- warmup : " << warmup << std::endl;
  std::cout << "--------- epochs : " << epochs << std::endl;

  int res = context.run();  // run

  if (context.shouldExit())  // important - query flags (and --exit) rely on the
                             // user doing this
    return res;              // propagate the result of the tests

  int client_stuff_return_code = 0;
  // your program - if the testing framework is integrated in your production
  // code

  return res + client_stuff_return_code;  // the result from doctest is
                                          // propagated here as well
}
