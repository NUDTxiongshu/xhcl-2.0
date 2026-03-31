#define ANKERL_NANOBENCH_IMPLEMENT
#include "nanobench.h"
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "xhcl/xhcl.hpp"

int32_t warmup = 10;
int32_t epochs = 1000;
// fp32 iamax
std::vector<int32_t> testSizes = {
    960000,   1280000,  2560000,  5120000,  6400000,  7680000,  10240000,
    12800000, 15360000, 17920000, 20480000, 23040000, 25600000, 30720000};
// // fp16 iamax
// std::vector<int32_t> testSizes = {
//     960000 * 2,   1280000 * 2,  2560000 * 2,  5120000 * 2,  6400000 * 2,
//     7680000 * 2,  10240000 * 2, 12800000 * 2, 15360000 * 2, 17920000 * 2,
//     20480000 * 2, 23040000 * 2, 25600000 * 2, 30720000 * 2};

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
