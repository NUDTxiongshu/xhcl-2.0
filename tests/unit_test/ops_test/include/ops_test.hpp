#ifndef __OPS_TEST_HPP__
#define __OPS_TEST_HPP__

#include <math.h>

#include <iomanip>
#include <iostream>
#include <type_traits>
#include <vector>

#include "cpu_common.hpp"
#include "xhcl/xhcl.hpp"
#ifdef NVIDIA_PLATFORM
#include "cuda_base.hpp"
#include "../../../tests/hardcode/include/cuda/ops.h"
#endif

#ifdef AMD_PLATFORM
#include "../../../tests/hardcode/include/rocm/ops.h"
#endif

#ifdef INTEL_PLATFORM
#include "../../../tests/hardcode/include/oneapi/oneapi_base.hpp"
#endif
// Used for debug
// #define TEST_DEBUG

template <typename T>
bool ApproxEqual(const std::vector<T> &expected, const std::vector<T> &actual,
                 const std::vector<T> &input, float tolerance = 1e-6) {
  if (expected.size() != actual.size()) {
    printf("Size unmatched.\n");
    return false;
  }
  if (std::is_floating_point_v<T> || std::is_same_v<half, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (isnanf(actual[i]) || isnanf(expected[i])) {
        printf("Error! data has nan!\n");
        std::cout << std::fixed << std::setprecision(12) << "input_value[" << i
                  << "] :" << input[i] << "\texpected_value[" << i
                  << "] :" << expected[i] << "\tactual_value[" << i
                  << "] :" << actual[i] << std::endl;
        return false;
      }
      auto diff2 = std::fabs(expected[i] - actual[i]);
      auto diff = diff2 / expected[i];
      if (diff2 > tolerance * 10 && diff > tolerance) {
        printf("input[%zu] = %.12f\t", i, static_cast<float>(input[i]));
        std::cout << std::fixed << std::setprecision(12) << "input_value[" << i
                  << "] :" << input[i] << "\texpected_value[" << i
                  << "] :" << expected[i] << "\tactual_value[" << i
                  << "] :" << actual[i] << std::endl;
        return false;
      } else if (diff2 <= tolerance && diff > 1e-1) {
        printf("input[%zu] = %.12f\t", i, static_cast<float>(input[i]));
        std::cout << std::fixed << std::setprecision(12) << "input_value[" << i
                  << "] :" << input[i] << "expected_value[" << i
                  << "] :" << expected[i] << "\tactual_value[" << i
                  << "] :" << actual[i] << std::endl;
        return false;
      }
    }
  } else if (std::is_same_v<bool, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != actual[i]) {
        std::cout << "expected_value[" << i << "] :" << expected[i]
                  << "\tactual_value[" << i << "] :" << actual[i] << std::endl;
        return false;
      }
    }
  } else if (std::is_same_v<half, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (isnanf(actual[i]) || isnanf(expected[i])) {
        printf("Error! data has nan!\n");
        std::cout << std::fixed << std::setprecision(12) << "input[" << i
                  << "] :" << input[i] << "\texpected[" << i
                  << "] :" << std::setprecision(12) << expected[i]
                  << "\tactual_value[" << i << "] :" << std::setprecision(12)
                  << actual[i] << std::endl;
        // return false;
      }
      auto diff2 = std::fabs(expected[i] - actual[i]);
      if (std::fabs(expected[i]) < 1E-6 && diff2 > tolerance) {
        std::cout << std::fixed << std::setprecision(12) << "input[" << i
                  << "] :" << input[i] << "\texpected[" << i
                  << "] :" << std::setprecision(12) << expected[i]
                  << "\tactual_value[" << i << "] :" << std::setprecision(12)
                  << actual[i] << "\tdiff2[" << i
                  << "] :" << std::setprecision(12) << diff2 << std::endl;
        // return false;
      } else if (std::fabs(expected[i]) >= 1E-6) {
        auto diff = std::fabs((expected[i] - actual[i]) / expected[i]);
        if (diff > tolerance) {
          std::cout << std::fixed << std::setprecision(12) << "input[" << i
                    << "] :" << input[i] << "\texpected[" << i
                    << "] :" << std::setprecision(12) << expected[i]
                    << "\tactual_value[" << i << "] :" << std::setprecision(12)
                    << actual[i] << "\tdiff[" << i
                    << "] :" << std::setprecision(12) << diff << std::endl;
          // return false;
        }
      }
    }
  }

  return true;
}

template <typename T>
bool ApproxEqual(const std::vector<T> &expected, const std::vector<T> &actual,
                 float tolerance = 1e-6) {
  if (expected.size() != actual.size()) {
    printf("Size unmatched.\n");
    return false;
  }
  if (std::is_floating_point_v<T> || std::is_same_v<half, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (isnanf(actual[i]) || isnanf(expected[i])) {
        printf("Error! data has nan!\n");
        printf("expected[%zu] = %f\n", i, static_cast<float>(expected[i]));
        printf("actual[%zu] = %f\t", i, static_cast<float>(actual[i]));
        return false;
      }
      auto diff2 = std::fabs(static_cast<float>(expected[i] - actual[i]));
      if (std::fabs(static_cast<float>(expected[i])) < tolerance * 10 && diff2 > tolerance) {
        std::cout << std::fixed << std::setprecision(12) << "expected_value["
                  << i << "] :" << static_cast<float>(expected[i]) << "\tactual_value[" << i
                  << "] :" << static_cast<float>(actual[i]) << std::endl;
        return false;
      } else if (std::fabs(static_cast<float>(expected[i])) >= tolerance) {
        auto diff = std::fabs(static_cast<float>(expected[i] - actual[i]) / static_cast<float>(expected[i]));
        if (diff > tolerance) {
          std::cout << std::fixed << std::setprecision(12) << "expected_value["
                    << i << "] :" << static_cast<float>(expected[i]) << "\tactual_value[" << i
                    << "] :" << static_cast<float>(actual[i]) << std::endl;
          return false;
        }
      }
    }
  } else if (std::is_same_v<bool, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != actual[i]) {
        std::cout << "expected_value[" << i << "] :" << static_cast<int>(expected[i])
                  << "\tactual_value[" << i << "] :" << static_cast<int>(actual[i]) << std::endl;
        return false;
      }
    }
  } else if (std::is_same_v<int, T> || std::is_same_v<int16_t, T> || std::is_same_v<int8_t, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != actual[i]) {
        std::cout << "expected_value[" << i
                  << "] :" << static_cast<int>(expected[i]) << "\tactual_value["
                  << i << "] :" << static_cast<int>(actual[i]) << std::endl;
        return false;
      }
    }
  } else if (std::is_same_v<xhcl::bfloat16, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (isnanf(static_cast<float>(actual[i])) ||
          isnanf(static_cast<float>(expected[i]))) {
        printf("Error! data has nan!\n");
        printf("expected[%zu] = %f\n", i, static_cast<float>(expected[i]));
        printf("actual[%zu] = %f\t", i, static_cast<float>(actual[i]));
        return false;
      }
      auto diff2 = std::fabs(static_cast<float>(expected[i]) -
                             static_cast<float>(actual[i]));
      if (std::fabs(static_cast<float>(expected[i])) < tolerance * 10 &&
          diff2 > tolerance) {
        std::cout << std::fixed << std::setprecision(12) << "expected_value["
                  << i << "] :" << static_cast<float>(expected[i]) << "\tactual_value[" << i
                  << "] :" << static_cast<float>(actual[i]) << std::endl;
        return false;
      } else if (std::fabs(static_cast<float>(expected[i])) >= tolerance) {
        auto diff = std::fabs(
            (static_cast<float>(expected[i]) - static_cast<float>(actual[i])) /
            static_cast<float>(expected[i]));
        if (diff > tolerance) {
          std::cout << std::fixed << std::setprecision(12) << "expected_value["
                    << i << "] :" << static_cast<float>(expected[i]) << "\tactual_value[" << i
                    << "] :" << static_cast<float>(actual[i]) << std::endl;
          return false;
        }
      }
    }
  }
  return true;
}

template <typename T>
bool ApproxEqual1(const std::vector<T> &expected, const std::vector<T> &actual,
                  const std::vector<T> &cpu_mean,
                  const std::vector<T> &gpu_mean, const std::vector<T> &cpu_var,
                  const std::vector<T> &gpu_var,
                  const std::vector<T> &input_vec, xhcl::dims forma,
                  float tolerance = 1e-6) {
  int N = forma[0];
  int C = forma[1];
  int H = forma[2];
  int W = forma[3];
  if (expected.size() != actual.size()) {
    printf("Size unmatched.\n");
    return false;
  }
  // if (std::is_floating_point_v<T>) {
  for (size_t i = 0; i < expected.size(); ++i) {
    auto diff = std::fabs((expected[i] - actual[i]) / expected[i]);
    auto diff2 = std::fabs(expected[i] - actual[i]);
    if (diff > tolerance) {
      std::cout << std::fixed << std::setprecision(12) << "expected_value[" << i
                << "] :" << expected[i] << "\tactual_value[" << i
                << "] :" << std::setprecision(12) << actual[i] << "\tcpu_mean["
                << i / (H * W) % C << "]=" << cpu_mean[i / (H * W) % C]
                << "\tgpu_mean[" << i / (H * W) % C
                << "]=" << gpu_mean[i / (H * W) % C] << "\tcpu_var["
                << i / (H * W) % C << "]=" << cpu_var[i / (H * W) % C]
                << "\tgpu_var[" << i / (H * W) % C
                << "]=" << gpu_var[i / (H * W) % C] << "\tinput_vec[" << i
                << "]=" << input_vec[i] << std::endl;
      return false;
    }
  }
  // }
  return true;
}

template <typename T>
bool ApproxEqual2(const std::vector<T> &expected, const std::vector<T> &actual,
                  const std::vector<float> &cpu_mean,
                  const std::vector<float> &gpu_mean,
                  const std::vector<float> &cpu_var,
                  const std::vector<float> &gpu_var,
                  const std::vector<T> &input_vec, xhcl::dims forma,
                  float tolerance = 1e-6) {
  int N = forma[0];
  int C = forma[1];
  int H = forma[2];
  int W = forma[3];
  if (expected.size() != actual.size()) {
    printf("Size unmatched.\n");
    return false;
  }
  // if (std::is_floating_point_v<T>) {
  for (size_t i = 0; i < expected.size(); ++i) {
    // int offset = i / (H * W) % C;
    int offset = (i / (H * W)) % C;
    if (isnanf(actual[i]) || isnanf(expected[i])) {
      printf("Error! data has nan!\n");
      std::cout << std::fixed << std::setprecision(12) << "expected_value[" << i
                << "] :" << static_cast<float>(expected[i]) << "\tactual_value[" << i
                << "] :" << std::setprecision(12) << static_cast<float>(actual[i]) << "\tcpu_mean["
                << offset << "]=" << cpu_mean[offset] << "\tgpu_mean[" << offset
                << "]=" << gpu_mean[offset] << "\tcpu_var[" << offset
                << "]=" << cpu_var[offset] << "\tgpu_var[" << offset
                << "]=" << gpu_var[offset] << "\tinput_vec[" << i
                << "]=" << static_cast<float>(input_vec[i]) << std::endl;
      return false;
    }
    auto diff = std::fabs(static_cast<float>(expected[i] - actual[i]) / static_cast<float>(expected[i]));
    auto diff2 = std::fabs(static_cast<float>(expected[i] - actual[i]));
    if (std::fabs(static_cast<float>(expected[i])) < 1E-4 && diff2 > tolerance) {
      std::cout << std::fixed << std::setprecision(12) << "expected_value[" << i
                << "] :" << static_cast<float>(expected[i]) << "\tactual_value[" << i
                << "] :" << std::setprecision(12) << static_cast<float>(actual[i]) << "\tcpu_mean["
                << offset << "]=" << cpu_mean[offset] << "\tgpu_mean[" << offset
                << "]=" << gpu_mean[offset] << "\tcpu_var[" << offset
                << "]=" << cpu_var[offset] << "\tgpu_var[" << offset
                << "]=" << gpu_var[offset] << "\tinput_vec[" << i
                << "]=" << static_cast<float>(input_vec[i]) << std::endl;
      return false;
    } else if (std::fabs(static_cast<float>(expected[i])) >= 1e-4) {
      if (diff > tolerance) {
        std::cout << std::fixed << std::setprecision(12) << "expected_value["
                  << i << "] :" << static_cast<float>(expected[i]) << "\tactual_value[" << i
                  << "] :" << std::setprecision(12) << static_cast<float>(actual[i])
                  << "\tcpu_mean[" << offset << "]=" << cpu_mean[offset]
                  << "\tgpu_mean[" << offset << "]=" << gpu_mean[offset]
                  << "\tcpu_var[" << offset << "]=" << cpu_var[offset]
                  << "\tgpu_var[" << offset << "]=" << gpu_var[offset]
                  << "\tinput_vec[" << i << "]=" << static_cast<float>(input_vec[i]) << std::endl;
        return false;
      }
    }
  }
  // }
  return true;
}

template <typename T>
bool ApproxEqual_remainder(const std::vector<T> &expected,
                           const std::vector<T> &actual,
                           const std::vector<T> &input,
                           float tolerance = 1e-6) {
  DEBUG("ApproxEqual_remainder enter!\n");
  if (expected.size() != actual.size()) {
    printf("expected_size = %d, actual_size = %d", expected.size(),
           actual.size());
    printf("Size unmatched.\n");
    return false;
  }
  if (std::is_floating_point_v<T> || std::is_same_v<half, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (isnanf(actual[i]) || isnanf(expected[i])) {
        printf("Error! data has nan!\n");
        printf("actual[%zu] = %f\t", i, actual[i]);
        printf("expected[%zu] = %f\n", i, expected[i]);
        return false;
      }
      auto diff2 = std::fabs(expected[i] - actual[i]);
      if (diff2 > tolerance) {
        if (std::fabs(expected[i]) < tolerance * 10 && diff2 > tolerance) {
          std::cout << std::fixed << std::setprecision(12) << "input[" << i
                    << "] :" << input[i] << "\texpected_value[" << i
                    << "] :" << expected[i] << "\tactual_value[" << i
                    << "] :" << actual[i] << std::endl;
          return false;
        } else if (std::fabs(expected[i]) >= tolerance * 10) {
          auto diff = std::fabs((expected[i] - actual[i]) / expected[i]);
          if (diff > tolerance) {
            std::cout << std::fixed << std::setprecision(12) << "input[" << i
                      << "] :" << input[i] << "\texpected_value[" << i
                      << "] :" << expected[i] << "\tactual_value[" << i
                      << "] :" << actual[i] << std::endl;
            return false;
          }
        }
      }
    }
  } else if (std::is_same_v<bool, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != actual[i]) {
        std::cout << "expected_value[" << i << "] :" << expected[i]
                  << "\tactual_value[" << i << "] :" << actual[i] << std::endl;
        return false;
      }
    }
  } else if (std::is_same_v<int, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != actual[i]) {
        printf("expected_value[%d] = %d\n", i, expected[i]);
        printf("\tactual_value[%d] = %d\n", i, actual[i]);
        return false;
      }
    }
  }
  return true;
}

template <typename T>
bool ApproxEqual_remainder(const std::vector<T> &expected,
                           const std::vector<T> &actual,
                           float tolerance = 1e-6) {
  DEBUG("ApproxEqual_remainder enter!\n");
  if (expected.size() != actual.size()) {
    printf("expected_size = %d, actual_size = %d", expected.size(),
           actual.size());
    printf("Size unmatched.\n");
    return false;
  }
  if (std::is_floating_point_v<T> || std::is_same_v<half, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (isnanf(actual[i]) || isnanf(expected[i])) {
        printf("Error! data has nan!\n");
        printf("actual[%zu] = %f\t", i, actual[i]);
        printf("expected[%zu] = %f\n", i, expected[i]);
        return false;
      }
      auto diff2 = std::fabs(expected[i] - actual[i]);
      if (diff2 > tolerance) {
        if (std::fabs(expected[i]) < tolerance * 10 && diff2 > tolerance) {
          std::cout << std::fixed << std::setprecision(12) << "expected_value["
                    << i << "] :" << expected[i] << "\tactual_value[" << i
                    << "] :" << actual[i] << std::endl;
          return false;
        } else if (std::fabs(expected[i]) >= tolerance * 10) {
          auto diff = std::fabs((expected[i] - actual[i]) / expected[i]);
          if (diff > tolerance) {
            std::cout << std::fixed << std::setprecision(12)
                      << "expected_value[" << i << "] :" << expected[i]
                      << "\tactual_value[" << i << "] :" << actual[i]
                      << std::endl;
            return false;
          }
        }
      }
    }
  } else if (std::is_same_v<bool, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != actual[i]) {
        std::cout << "expected_value[" << i << "] :" << expected[i]
                  << "\tactual_value[" << i << "] :" << actual[i] << std::endl;
        return false;
      }
    }
  } else if (std::is_same_v<int, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != actual[i]) {
        printf("expected_value[%d] = %d\n", i, expected[i]);
        printf("\tactual_value[%d] = %d\n", i, actual[i]);
        return false;
      }
    }
  }
  return true;
}

// Activation
template <typename T>
void relu_test(std::vector<T> &input, std::vector<T> &output,
               bool is_int = false);

// template <typename T>
// void relu_test_cudnn(test_data<T> &input, test_data<T> &output);

template <typename T>
void sigmoid_test(std::vector<T> &input, std::vector<T> &output,
                  bool is_int = false);

// template <typename T>
// void sigmoid_test_cudnn(test_data<T> &input, test_data<T> &output);

template <typename T>
void gelu_test(std::vector<T> &input, std::vector<T> &output,
               bool is_int = false);

template <typename T>
void silu_test(std::vector<T> &input, std::vector<T> &output,
               bool is_int = false);

template <typename T>
void tanh_test(std::vector<T> &input, std::vector<T> &output,
               bool is_int = false);

               // swiglu
template <typename T>
void swiglu_test(std::vector<T>& input, std::vector<T>& weight, std::vector<T>& bias,
               std::vector<T>& output, float beta, int64_t M, int64_t N, int64_t K);
               
// template <typename T>
// void tanh_test_cudnn(test_data<T> &input, test_data<T> &output);

// DropOut
// template <typename T>
// void dropout_test(test_data<T> &input, test_data<T> &output, double p);

// mean
template <typename T>
void mean_all_row_test(std::vector<T> &input, std::vector<T> &output,
                       xhcl::dims dims, int row, bool is_int = false);

template <typename T>
void mean_all_col_test(std::vector<T> &input, std::vector<T> &output,
                       xhcl::dims dims, int col, bool is_int = false);

template <typename T>
void mean_single_row_test(std::vector<T> &input, std::vector<T> &output,
                          xhcl::dims dims, int dim, bool is_int = false);

template <typename T>
void mean_single_col_test(std::vector<T> &input, std::vector<T> &output,
                          xhcl::dims dims, int dim, bool is_int = false);
// clamp
template <typename T>
void clamp_test(std::vector<T> &input, float upper, float lower,
                bool is_int = false);

// elementwise
template <typename T>
void add_test(std::vector<T> &input0, std::vector<T> &input1,
              std::vector<T> &output, bool is_int = false);

template <typename T>
void sub_test(std::vector<T> &input0, std::vector<T> &input1,
              std::vector<T> &output, bool is_int = false);

template <typename T>
void mul_test(std::vector<T> &input0, std::vector<T> &input1,
              std::vector<T> &output, bool is_int = false);

template <typename T>
void div_test(std::vector<T> &input0, std::vector<T> &input1,
              std::vector<T> &output, bool is_int = false);

template <typename T>
void pow_test(std::vector<T> &input0, std::vector<T> &input1,
              std::vector<T> &output, bool is_int = false);

void bitwise_and_test(std::vector<int> &input0, std::vector<int> &input1,
                      std::vector<int> &output);
void bitwise_or_test(std::vector<int> &input0, std::vector<int> &input1,
                      std::vector<int> &output);
void bitwise_xor_test(std::vector<int> &input0, std::vector<int> &input1,
                      std::vector<int> &output);
void bitwise_not_test(std::vector<int> &input0, std::vector<int> &input1,
                      std::vector<int> &output);
void bitwise_shift_left_test(std::vector<int> &input0, std::vector<int> &input1,
                 std::vector<int> &output, int alpha);
void bitwise_shift_right_test(std::vector<int> &input0, std::vector<int> &input1,
                 std::vector<int> &output, int alpha);

template <typename T>
void maximum_test(std::vector<T> &input0, std::vector<T> &input1,
                  std::vector<T> &output, bool is_int = false);

template <typename T>
void minimum_test(std::vector<T> &input0, std::vector<T> &input1,
                  std::vector<T> &output, bool is_int = false);

template <typename T>
void eq_test(std::vector<T> &input0, std::vector<T> &input1, bool *output,
             bool is_int = false);

template <typename T>
void ge_test(std::vector<T> &input0, std::vector<T> &input1, bool *output,
             bool is_int = false);

template <typename T>
void gt_test(std::vector<T> &input0, std::vector<T> &input1, bool *output,
             bool is_int = false);

template <typename T>
void lt_test(std::vector<T> &input0, std::vector<T> &input1, bool *output,
             bool is_int = false);

template <typename T>
void atan_test(std::vector<T> &input, std::vector<T> &output,
               bool is_int = false);

template <typename T>
void exp_test(std::vector<T> &input, std::vector<T> &output,
              bool is_int = false);

template <typename T>
void log_test(std::vector<T> &input, std::vector<T> &output,
              bool is_int = false);

template <typename T>
void max_test(std::vector<T> &input, std::vector<T> &output,
              bool is_int = false);

template <typename T>
void min_test(std::vector<T> &input, std::vector<T> &output,
              bool is_int = false);

template <typename T>
void neg_test(std::vector<T> &input, std::vector<T> &output,
              bool is_int = false);

template <typename T>
void reciprocal_test(std::vector<T> &input, std::vector<T> &output,
                     bool is_int = false);

template <typename T>
void sqrt_test(std::vector<T> &input, std::vector<T> &output,
               bool is_int = false);

template <typename T>
void cos_test(std::vector<T> &input, std::vector<T> &output,
               bool is_int = false);

template <typename T>
void sin_test(std::vector<T> &input, std::vector<T> &output,
               bool is_int = false);

template <typename T>
void divide_test(std::vector<T> &input, std::vector<T> &output,
                 bool is_int = false);

// rsub
template <typename T>
void rsub_test(std::vector<T> &input0, std::vector<T> &input1,
               std::vector<T> &output, bool is_int = false);

// template <typename T>
// void softmax_fast_test(test_data<T> &input, test_data<T> &output,
//                        xhcl::SoftmaxMode_t mode);

// template <typename T>
// void softmax_accurate_test(test_data<T> &input, test_data<T> &output,
//                            xhcl::SoftmaxMode_t mode);

// template <typename T>
// void softmax_log_test(test_data<T> &input, test_data<T> &output,
//                       xhcl::SoftmaxMode_t mode);

template <typename T>
void softmax_fast_test(std::vector<T> &input, std::vector<T> &output,
                       xhcl::format_tag format, xhcl::SoftmaxMode_t mode,
                       xhcl::dims dims, bool is_int = false);

template <typename T>
void softmax_accurate_test(std::vector<T> &input, std::vector<T> &output,
                           xhcl::format_tag format, xhcl::SoftmaxMode_t mode,
                           xhcl::dims dims, bool is_int = false);

template <typename T>
void softmax_log_test(std::vector<T> &input, std::vector<T> &output,
                      xhcl::format_tag format, xhcl::SoftmaxMode_t mode,
                      xhcl::dims dims, bool is_int = false);


// normalization
template <typename T>
void batch_normal_test(std::vector<T> &input, std::vector<T> &output,
                       std::vector<float> &gamma, std::vector<float> &beta,
                       std::vector<float> &running_mean,
                       std::vector<float> &running_var, xhcl::dims i_shape,
                       xhcl::format_tag i_format);
template <typename T>
void batch_normal_inference_test(std::vector<T> &input, std::vector<T> &output,
                                 std::vector<float> &gamma,
                                 std::vector<float> &beta,
                                 std::vector<float> &running_mean,
                                 std::vector<float> &running_var,
                                 xhcl::dims i_shape, xhcl::format_tag i_format,
                                 xhcl::type data_type);

// template <typename T>
// void layer_normal_test(test_data<T> &input, test_data<T> &output,
//                        test_data<float> &gamma, test_data<float> &beta);

template <typename T>
void rms_normal_test(std::vector<T> &input, std::vector<T> &output,
                      std::vector<float> &gamma, xhcl::dims i_shape, float epsilon);
                      
template <typename T>
void linear_test(std::vector<T> &input, std::vector<T> &output,
                 std::vector<T> &weight, std::vector<T> &bias);

template <typename T>
void gemv_test(std::vector<T> &input, std::vector<T> &output,
               std::vector<T> &weight);

template <typename T>
void addcmul_test(std::vector<T> &input0, std::vector<T> &input1,
                  std::vector<T> &input2, float *value, std::vector<T> &output,
                  int size);
template <typename T>
void addcdiv_test(std::vector<T> &input0, std::vector<T> &input1,
                  std::vector<T> &input2, float *value, std::vector<T> &output,
                  int size);

template <typename T>
void addmm_test(std::vector<T> &input0, std::vector<T> &input1,
                std::vector<T> &input2, float *alpha, float *beta,
                std::vector<T> &output, xhcl::format_tag, int M, int N, int K);
template <typename T>
void bmm_test(std::vector<T> &input0, std::vector<T> &input1,
              std::vector<T> &output, xhcl::format_tag i_format, int B, int M,
              int K, int N);

template <typename T>
void reduceadd_test(std::vector<T> &input0, std::vector<T> &output);
template <typename T>
void reduceargmax_test(std::vector<T> &input0, std::vector<int> &output);
template <typename T>
void reduceand_test(std::vector<T> &input0, std::vector<T> &output);
// remainder
template <typename T>
void remainder_test(std::vector<T> &input0, std::vector<int64_t> input_shape0,
                    std::vector<T> &input1, std::vector<int64_t> input_shape1,
                    std::vector<T> &output, bool is_int = false);

// gemm
template <typename T>
void gemm_test(std::vector<T> &l_input, std::vector<T> &r_input,
               std::vector<T> &output, int64_t M, int64_t N, int64_t K);
// matmul
template <typename T>
void matmul_test(std::vector<T> &l_input, std::vector<T> &r_input,
                 std::vector<T> &output, int64_t M, int64_t N, int64_t K);
template <typename T>
void iamax_test(std::vector<T> &input, std::vector<int> &output);

// histgram
template <typename T>
void histgram_test(std::vector<T> &input, std::vector<int> &output, 
                    int num_levels, float lower_level, 
                    float upper_level);
#endif
