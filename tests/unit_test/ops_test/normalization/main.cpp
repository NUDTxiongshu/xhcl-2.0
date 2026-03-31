#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest.h"
#include "ops_test.hpp"

std::vector<int64_t> testSize_N = {1, 62};
std::vector<int64_t> testSize_C = {1, 3, 128};
std::vector<int64_t> testSize_HW = {32, 64, 128};
// std::vector<int64_t> testSize_N = {62};
// std::vector<int64_t> testSize_C = {3};
// std::vector<int64_t> testSize_HW = {128};

std::vector<std::vector<int>> testVecSize = {
    {1, 32, 112, 112},  { 1, 16, 112, 112 }, { 1, 96, 112, 112 },
    { 1, 96, 56, 56 },  { 1, 24, 56, 56 },   { 1, 144, 56, 56 },
    { 1, 144, 28, 28 }, { 1, 32, 28, 28 },   { 1, 192, 28, 28 },
    { 1, 192, 14, 14 }, { 1, 64, 14, 14 },   { 1, 384, 14, 14 },
    { 1, 96, 14, 14 },  { 1, 576, 14, 14 },  { 1, 576, 7, 7 },
    { 1, 160, 7, 7 },   { 1, 960, 7, 7 },    { 1, 320, 7, 7 },
    { 1, 1280, 7, 7 }};

int main() {
  doctest::Context context;
  int result = context.run();
  return result;
}
