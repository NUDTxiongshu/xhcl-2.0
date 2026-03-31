#define DOCTEST_CONFIG_IMPLEMENT
#include "cnn_test.hpp"
#include "doctest.h"

// std::vector<std::vector<int64_t>> input_shape = {
//     {1, 128, 34, 34}, {1, 128, 34, 33}, {1, 128, 257, 258}, {1, 128, 513,
//     514}, {1, 128, 7, 7},   {1, 128, 15, 15}, {1, 128, 29, 29},   {1, 128,
//     63, 64}};

// std::vector<std::vector<int64_t>> kernel_shape = {
//     {1, 1, 2, 2}, {1, 1, 4, 4}, {1, 1, 9, 9}};

// std::vector<std::vector<int64_t>> stride_shape = {
//     {1, 1, 2, 2}, {1, 1, 2, 2}, {1, 1, 2, 2}};

std::vector<std::vector<int64_t>> input_shape = {
    {1, 128, 512, 512},
    {1, 128, 256, 512},
    {1, 128, 256, 256},
    {1, 128, 128, 256},
    {1, 128, 128, 128},
    {1, 128, 64, 128},
    {1, 128, 64, 64},
    {1, 128, 32, 64},
    {1, 128, 32, 32},
    {1, 128, 16, 32},
    {1, 128, 16, 16},
    {1, 128, 8, 16},
    {1, 128, 8, 8},
};

std::vector<std::vector<int64_t>> kernel_shape = {{1, 1, 3, 3}};

std::vector<std::vector<int64_t>> stride_shape = {{1, 1, 2, 2}};

int main() {
  doctest::Context context;
  int result = context.run();
  return result;
}
