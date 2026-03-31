#define ANKERL_NANOBENCH_IMPLEMENT
#include "nanobench.h"
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "xhcl/xhcl.hpp"

int32_t warmup = 10;
int32_t epochs = 100;
// std::vector<std::vector<int32_t>> testSizes = {
//     {1, 32, 32, 1},    {2, 32, 32, 1},    {3, 32, 32, 1},    {1, 64, 32, 2},
//     {2, 64, 32, 2},    {3, 64, 32, 2},    {1, 128, 32, 4},   {2, 128, 32, 4},
//     {3, 128, 32, 4},   {1, 256, 32, 8},   {2, 256, 32, 8},   {3, 256, 32, 8},
//     {1, 512, 32, 16},  {2, 512, 32, 16},  {3, 512, 32, 16},  {1, 1024, 32,
//     32}, {2, 1024, 32, 32}, {3, 1024, 32, 32}, {1, 2048, 32, 64}, {2, 2048,
//     32, 64}, {3, 2048, 32, 64}, {1, 4096, 64, 64}, {2, 4069, 64, 64}, {3,
//     4096, 64, 64}};
// std::vector<std::vector<int32_t>> testSizes = {
//     // {4, 32, 64, 64},      {8, 32, 64, 64},     {4, 32, 128, 128},
//     // {8, 32, 128, 128},    {4, 32, 256, 256},   {8, 32, 256, 256},
//     // {4, 32, 512, 512},    {8, 32, 512, 512},   {4, 32, 1024, 1024},
//     // {8, 32, 1024, 1024},
//     {1, 128, 64, 64},    {2, 128, 64, 64},
//     {1, 128, 128, 128},   {2, 128, 128, 128},  {1, 128, 256, 256},
//     {2, 128, 256, 256},   {1, 128, 512, 512},  {2, 128, 512, 512}};
//     //{1, 128, 1024, 1024}, {2, 128, 1024, 1024}};

/* 100K ~ 100M DATA SIZE */
std::vector<std::vector<int32_t>> testSizes = {
    {1, 32, 32, 32},    {1, 64, 32, 32},    {1, 96, 32, 32},
    {1, 128, 32, 32},   {1, 160, 32, 32},   {1, 192, 32, 32},
    {1, 256, 32, 32},   {1, 256, 64, 64},   {1, 256, 96, 96},
    {1, 256, 128, 128}, {1, 256, 160, 160}, {1, 256, 192, 192},
    {1, 256, 224, 224}, {1, 256, 256, 256}, {1, 256, 288, 288},
    {1, 256, 310, 310}};
// std::vector<std::vector<int32_t>> testSizes1 = {
//     {1, 32, 64, 32},    {1, 64, 64, 32},    {1, 96, 64, 32},
//     {1, 128, 64, 32},   {1, 160, 64, 32},   {1, 192, 64, 32},
//     {1, 256, 64, 32},   {1, 256, 128, 64},  {1, 256, 192, 96},
//     {1, 256, 256, 128}, {1, 256, 320, 160}, {1, 256, 384, 192},
//     {1, 256, 448, 224}, {1, 256, 512, 256}, {1, 256, 576, 288},
//     {1, 256, 620, 310}};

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
