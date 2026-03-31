#define ANKERL_NANOBENCH_IMPLEMENT
#include "nanobench.h"
#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "xhcl/xhcl.hpp"

int32_t warmup = 10;
int32_t epochs = 1000;
// std::vector<std::vector<xhcl::dim>> testShape0 = {
//     {1, 32, 20, 20},   {1, 32, 40, 20},   {1, 32, 20, 200},  {1, 32, 40,
//     200}, {1, 32, 200, 200}, {1, 32, 400, 200}, {1, 32, 400, 300}, {1, 32,
//     400, 400}, {1, 32, 400, 450}, {1, 32, 400, 475}, {1, 32, 200, 975}, {1,
//     32, 400, 500}, {1, 32, 400, 600}, {1, 32, 400, 700}};
std::vector<std::vector<xhcl::dim>> testShape0 = {
    {1, 32, 20, 20},   {1, 32, 40, 20},   {1, 32, 20, 200},  {1, 32, 40,
    200},
    {1, 32, 200, 200}, {1, 32, 400, 200}, {1, 32, 400, 300}, {1, 32, 400,
    400},
    {1, 32, 400, 450}, {1, 32, 400, 475}, {1, 32, 200, 975}, {1, 32, 400,
    500},
    {1, 32, 400, 600},
    {1, 32, 400, 700},
    {1, 256, 50, 600},
    {1, 256, 50, 700}};
std::vector<std::vector<xhcl::dim>> testShape1 = {
    {1, 32, 1, 1}, {1, 32, 1, 1}, {1, 256, 1, 1}, {1, 256, 1, 1}};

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
