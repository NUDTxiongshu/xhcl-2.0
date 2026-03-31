#define ANKERL_NANOBENCH_IMPLEMENT
#include "nanobench.h"
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "xhcl/xhcl.hpp"

int32_t warmup = 10;
int32_t epochs = 100;
std::vector<int32_t> testSizes = {25600, 102400, 320000, 1280000};
// 2560000, 5120000, 10240000, 20480000};

std::vector<std::vector<int64_t>> input_shape0 = {
    {1, 1, 64, 64},   {1, 1, 80, 80},   {1, 1, 96, 96},   {1, 1, 112, 112},
    {1, 1, 128, 128}, {1, 1, 144, 144}, {1, 1, 160, 160}, {1, 1, 176, 176},
    {1, 1, 192, 192}, {1, 1, 208, 208}, {1, 1, 224, 224}, {1, 1, 240, 240},
    {1, 1, 256, 256}, {1, 1, 272, 272}, {1, 1, 288, 288}, {1, 1, 304, 304}};

std::vector<std::vector<int64_t>> input_shape1 = {
    {2, 2, 2, 3200}, {2, 2, 2, 12800}, {2, 2, 2, 40000}, {2, 2, 2, 160000}};

std::vector<std::vector<int64_t>> input_shape2 = {
    {1, 3, 32, 32}, {1, 3, 256, 256}, {1, 32, 256, 256}, {1, 32, 512, 512}};

std::vector<std::vector<int64_t>> input_shape3 = {
    {2, 3, 4}, {3, 32, 32}, {3, 256, 256}, {32, 256, 256}, {32, 512, 512}};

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
