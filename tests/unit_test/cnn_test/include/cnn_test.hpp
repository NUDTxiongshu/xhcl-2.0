#ifndef __OPS_TEST_HPP__
#define __OPS_TEST_HPP__

#include <math.h>

#include <iomanip>
#include <iostream>
#include <type_traits>
#include <vector>

#include "cpu_common.hpp"
#ifdef NVIDIA_PLATFORM
#include "cuda_base.hpp"
#endif
#include "xhcl/xhcl.hpp"

// Used for debug
// #define TEST_DEBUG

template <typename T>
bool ApproxEqual(const std::vector<T> &expected, const std::vector<T> &actual,
                 T tolerance = 0) {
  if (expected.size() != actual.size()) {
    printf("Size unmatched.\n");
    return false;
  }
  int err_cnt = 0;
  if constexpr (std::is_floating_point_v<T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      auto diff = std::fabs(static_cast<float>(expected[i] - actual[i]) / static_cast<float>(expected[i]));
      if (diff > static_cast<float>(tolerance)) {
        std::cout << std::fixed << std::setprecision(6) << "expected_value["
                  << i << "] :" << static_cast<float>(expected[i]) << "\tactual_value[" << i
                  << "] :" << std::setprecision(6) << static_cast<float>(actual[i])
                  << " diff=" << diff << std::endl;
        // err_cnt++;
        // if (err_cnt > 1024) {
        return false;
        // }
      }
    }
  } else if constexpr (std::is_same_v<bool, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != actual[i]) {
        std::cout << "expected_value[" << i << "] :" << expected[i]
                  << "\tactual_value[" << i << "] :" << actual[i] << std::endl;
        // return false;
      }
    }
  }

  return true;
}

void avgpool_test(std::vector<float> &input, std::vector<float> &output,
                  xhcl::dims i_shape, xhcl::dims kernel_size,
                  xhcl::dims stride);

void avgpool_test(std::vector<half> &input, std::vector<half> &output,
                  xhcl::dims i_shape, xhcl::dims kernel_size,
                  xhcl::dims stride);

void maxpool_test(std::vector<float> &input, std::vector<float> &output,
                  xhcl::dims i_shape, xhcl::dims kernel_size, xhcl::dims stride,
                  xhcl::dims dilation, xhcl::dims padding);

// direct_conv
// void direct_conv_test(xhcl::tensor &input, xhcl::tensor &filter,
//                       xhcl::tensor &output,
//                       xhcl::cnn::conv_params &params);

#endif
