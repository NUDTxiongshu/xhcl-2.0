#define ANKERL_NANOBENCH_IMPLEMENT
#include "nanobench.h"
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "xhcl/xhcl.hpp"

int32_t warmup = 10;
int32_t epochs = 100;

std::vector<int32_t> testSizes = {40960000};

// #ifdef CUDNN_BENCHMARK
// std::vector<int32_t> testSizes = {
//     40960000, 20480000, 10240000, 9216000, 8192000, 7168000,
//     6144000,  5120000,  4096000,  3072000, 2048000, 1024000,
//     819200,   409600,   204800,   102400,  51200,   25600};
// #else
// std::vector<int32_t> testSizes = {102400, 51200, 25600};
// #endif

/* 100K ~ 100M DATA SIZE */
// std::vector<int32_t> testSizes = {
//     50 * 1024,        100 * 1024,       200 * 1024,       400 * 1024,
//     800 * 1024,       1024 * 1024,      2 * 1024 * 1024,  4 * 1024 * 1024,
//     5 * 1024 * 1024,  10 * 1024 * 1024, 15 * 1024 * 1024, 20 * 1024 * 1024,
//     25 * 1024 * 1024, 30 * 1024 * 1024, 35 * 1024 * 1024, 40 * 1024 * 1024,
//     45 * 1024 * 1024, 50 * 1024 * 1024};

/* mode specific size */
// std::vector<int32_t> testSizes = {
//     1 * 7 * 7 * 2048,   1 * 14 * 14 * 1024, 1 * 28 * 28 * 512,
//     1 * 55 * 55 * 256,  2 * 7 * 7 * 2048,   2 * 14 * 14 * 1024,
//     2 * 28 * 28 * 512,  2 * 55 * 55 * 256,  3 * 7 * 7 * 2048,
//     3 * 14 * 14 * 1024, 3 * 28 * 28 * 512,  3 * 55 * 55 * 256,
//     1 * 1 * 512 * 768,  1 * 2 * 512 * 768,  1 * 4 * 512 * 768,
//     1 * 8 * 512 * 768,  1 * 16 * 512 * 768, 1 * 32 * 512 * 768};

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
