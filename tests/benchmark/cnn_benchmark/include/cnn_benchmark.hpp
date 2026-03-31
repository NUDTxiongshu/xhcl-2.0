#ifndef __CNN_BENCHMARK_HPP__
#define __CNN_BENCHMARK_HPP__

#include "cpu_common.hpp"
#include "doctest.h"
#include "nanobench.h"

static std::string data_size_calc(size_t size, int bpe, int precision = 100) {
  std::string data_str = " data_size: ";
  size_t data_size = size * bpe;
  if (data_size < 1024) {
    data_str += std::to_string(data_size) + "B";
  } else if (data_size >= 1024 && data_size < 1024 * 1024) {
    int data_size_i = data_size / 1024;
    float data_size_f = data_size / 1024.f;
    float data_size_res = data_size_f - data_size_i;
    int data_size_p = static_cast<int>(data_size_res * precision);
    data_str +=
        std::to_string(data_size_i) + "." + std::to_string(data_size_p) + "KB";
  } else if (data_size >= 1024 * 1024) {
    int data_size_i = data_size / (1024 * 1024);
    float data_size_f = data_size / (1024 * 1024.f);
    float data_size_res = data_size_f - data_size_i;
    int data_size_p = static_cast<int>(data_size_res * precision);
    data_str +=
        std::to_string(data_size_i) + "." + std::to_string(data_size_p) + "MB";
  }

  return data_str;
}

#endif  // __CNN_BENCHMARK_HPP__
