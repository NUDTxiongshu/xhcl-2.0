#define DOCTEST_CONFIG_IMPLEMENT
#include "cnn_test.hpp"
#include "doctest.h"

std::vector<std::vector<int64_t>> input_shape = {
    {1, 128, 34, 34}, {1, 128, 34, 33}, {1, 128, 257, 258}, {1, 128, 513, 514},
    {1, 128, 7, 7},   {1, 128, 15, 15}, {1, 128, 29, 29},   {1, 128, 63, 64}};

std::vector<std::vector<int64_t>> kernel_shape = {
    {1, 1, 2, 2}, {1, 1, 4, 4}, {1, 1, 7, 7}};

std::vector<std::vector<int64_t>> stride_shape = {
    {1, 1, 1, 1}, {1, 1, 2, 2}, {1, 1, 3, 3}};

// std::vector<std::vector<int64_t>> input_shape = {
//     {1, 128, 513,514}};

// std::vector<std::vector<int64_t>> kernel_shape = {
//     {1, 1, 7, 7}};

// std::vector<std::vector<int64_t>> stride_shape = {
//     {1, 1, 3, 3}};

int main() {
  doctest::Context context;
  int result = context.run();
  return result;
}
