#define ANKERL_NANOBENCH_IMPLEMENT
#include "nanobench.h"
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "xhcl/xhcl.hpp"

int32_t warmup = 10;
int32_t epochs = 100;

// std::vector<xhcl::dims> testSizes = {
//     {64, 3, 448, 448},
//     {64, 3, 224, 224},
//     {64, 3, 112, 112},
//     {64, 3, 56, 56},
//     {1, 256, 448, 448},
//     {1, 256, 224, 224},
//     {1, 256, 112, 112},
//     {1, 256, 56, 56},
//     {16, 128, 224, 224},
//     {16, 128, 112, 112},
//     {16, 128, 56, 56},
//     {16, 128, 28, 28},
//     {1, 256, 448, 448},
//     {1, 256, 224, 224},
//     {1, 256, 112, 112},
//     {1, 256, 56, 56},
//     // {32, 16, 448, 448}, {64, 16, 224, 224}, {128, 16, 112, 112}, {256, 16,
//     // 56, 56}, {8,2048,112,112},
//     {256,64,14,14},{32,512,28,28},{128,512,56,56}

//     {16, 32, 448, 448},
//     {16, 64, 224, 224},
//     {16, 128, 112, 112},
//     {16, 256, 56, 56}

//     // {32, 512, 28, 28}, {128, 512, 56, 56}
// };

std::vector<xhcl::dims> testSizes = {
    // {1, 256, 16 * 1, 16 * 1},
    {1, 256, 16 * 2, 16 * 1},
    // {1, 256, 16 * 2, 16 * 2},
    // {1, 256, 16 * 2, 16 * 4},
    // {1, 256, 16 * 4, 16 * 4},
    // {1, 256, 16 * 6, 16 * 6},
    // {1, 256, 16 * 8, 16 * 8},  // 39.2%
    // {1, 256, 16 * 9, 16 * 9},  // 40.8%
    // {1, 256, 16 * 10, 16 * 10},
    // {1, 256, 16 * 11, 16 * 11},
    // {1, 256, 16 * 12, 16 * 12},
    // {1, 256, 16 * 14, 16 * 14},
    // // {1, 256, 16 * 14, 16 * 14},
    // {1, 256, 16 * 16, 16 * 16},
    // {1, 256, 16 * 17, 16 * 17},
    // {1, 256, 16 * 18, 16 * 18},
    // {1, 256, 16 * 19, 16 * 19},
    // {1, 256, 16 * 20, 16 * 20}
    //  {1, 256,4*2,4*2}
};
// layernormal
// std::vector<xhcl::dims> testSizes = {
//     {256, 1, 16 * 1, 16 * 1},
//     {256, 1, 16 * 2, 16 * 1},
//     {256, 1, 16 * 2, 16 * 2},
//     {256, 1, 16 * 2, 16 * 4},
//     {256, 1, 16 * 4, 16 * 4},
//     {256, 1, 16 * 6, 16 * 6},
//     {256, 1, 16 * 8, 16 * 8},  // 39.2%
//     {256, 1, 16 * 9, 16 * 9},  // 40.8%
//     {256, 1, 16 * 10, 16 * 10},
//     {256, 1, 16 * 11, 16 * 11},
//     // {256,1, 16 * 14, 16 * 14},
//     {256, 1, 16 * 16, 16 * 16},
//     {256, 1, 16 * 17, 16 * 17},
//     {256, 1, 16 * 18, 16 * 18},
//     {256, 1, 16 * 19, 16 * 19},
//     {256, 1, 16 * 20, 16 * 20}
//     //  {256,1,4*2,4*2}
// };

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
