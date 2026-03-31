#ifndef __OPS_TEST_HPP__
#define __OPS_TEST_HPP__

#include <math.h>

#include <iomanip>
#include <iostream>
#include <type_traits>
#include <vector>

#include "CL/sycl.hpp"
#include "cpu_common.hpp"
#include "xhcl/xhcl.hpp"
#ifdef NVIDIA_PLATFORM
#include "cuda_base.hpp"
#endif
// Used for debug
// #define TEST_DEBUG

// template <typename T>
// struct test_data {
//   test_data(xhcl::buffer::desc &desc, std::vector<T> &data)
//       : desc(desc), vec_data(data) {}
//   ~test_data() {}

//   xhcl::buffer::desc &desc;
//   std::vector<T> &vec_data;
// };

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
                  << "] :" << input[i] << "expected_value[" << i
                  << "] :" << expected[i] << "\tactual_value[" << i
                  << "] :" << actual[i] << std::endl;
        // return false;
      }
      auto diff2 = std::fabs(expected[i] - actual[i]);
      if (diff2 > tolerance) {
        if (std::fabs(expected[i]) < tolerance * 10 && diff2 < tolerance / 10) {
          std::cout << std::fixed << std::setprecision(6) << "input_value[" << i
                    << "] :" << input[i] << "\texpected_value[" << i
                    << "] :" << expected[i] << "\tactual_value[" << i
                    << "] :" << actual[i] << std::endl;
          // return false;
        } else if (std::fabs(expected[i]) >= tolerance * 10) {
          auto diff = std::fabs((expected[i] - actual[i]) / expected[i]);
          if (diff > tolerance) {
            std::cout << std::fixed << std::setprecision(6) << "input_value["
                      << i << "] :" << input[i] << "\texpected_value[" << i
                      << "] :" << expected[i] << "\tactual_value[" << i
                      << "] :" << actual[i] << std::endl;
            // return false;
          }
        }
      }
    }
  } else if (std::is_same_v<bool, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != actual[i]) {
        std::cout << "expected_value[" << i << "] :" << expected[i]
                  << "\tactual_value[" << i << "] :" << actual[i] << std::endl;
        // return false;
      }
    }
  } else if (std::is_same_v<int, T>) {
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

template <typename T>
bool ApproxEqual(const std::vector<T> &expected, const std::vector<T> &actual,
                 float tolerance = 1e-6) {
  if (expected.size() != actual.size()) {
    printf("expected_size = %zu, actual_size = %zu", expected.size(),
           actual.size());
    printf("Size unmatched.\n");
    return false;
  }
  if constexpr (std::is_floating_point_v<T> || std::is_same_v<half, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (isnanf(actual[i]) || isnanf(expected[i])) {
        printf("Error! data has nan!\n");
        printf("actual[%zu] = %f\t", i, static_cast<float>(actual[i]));
        printf("expected[%zu] = %f\n", i, static_cast<float>(expected[i]));
        return false;
      }
      auto diff2 = std::fabs(static_cast<float>(expected[i] - actual[i]));
      if (diff2 > tolerance) {
        if (std::fabs(static_cast<float>(expected[i])) < tolerance * 10 && diff2 < tolerance / 10) {
          std::cout << std::fixed << std::setprecision(12) << "expected_value["
                    << i << "] :" << static_cast<float>(expected[i]) << "\tactual_value[" << i
                    << "] :" << static_cast<float>(actual[i]) << std::endl;
          return false;
        } else if (std::fabs(static_cast<float>(expected[i])) >= tolerance * 10) {
          auto diff = std::fabs(static_cast<float>(expected[i] - actual[i]) / static_cast<float>(expected[i]));
          if (diff > tolerance) {
            std::cout << std::fixed << std::setprecision(12)
                      << "expected_value[" << i << "] :" << static_cast<float>(expected[i])
                      << "\tactual_value[" << i << "] :" << static_cast<float>(actual[i])
                      << std::endl;
            return false;
          }
        }
      }
    }
  } else if constexpr (std::is_same_v<bool, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != actual[i]) {
        std::cout << "expected_value[" << i << "] :" << expected[i]
                  << "\tactual_value[" << i << "] :" << actual[i] << std::endl;
        return false;
      }
    }
  } else if constexpr (std::is_same_v<int, T>) {
    for (size_t i = 0; i < expected.size(); ++i) {
      if (expected[i] != actual[i]) {
        printf("expected_value[%zu] = %d\n", i, static_cast<int>(expected[i]));
        printf("\tactual_value[%zu] = %d\n", i, static_cast<int>(actual[i]));
        return false;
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
                  T tolerance = 1e-6) {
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
    int offset = i / (H * W * C);
    if (isnanf(actual[i]) || isnanf(expected[i])) {
      printf("Error! data has nan!\n");
      std::cout << std::fixed << std::setprecision(12) << "expected_value[" << i
                << "] :" << expected[i] << "\tactual_value[" << i
                << "] :" << std::setprecision(12) << actual[i] << "\tcpu_mean["
                << offset << "]=" << cpu_mean[offset] << "\tgpu_mean[" << offset
                << "]=" << gpu_mean[offset] << "\tcpu_var[" << offset
                << "]=" << cpu_var[offset] << "\tgpu_var[" << offset
                << "]=" << gpu_var[offset] << "\tinput_vec[" << i
                << "]=" << input_vec[i] << std::endl;
      return false;
    }
    auto diff = std::fabs((expected[i] - actual[i]) / expected[i]);
    auto diff2 = std::fabs(expected[i] - actual[i]);
    if (std::fabs(expected[i]) < 1E-4 && diff2 > tolerance) {
      std::cout << std::fixed << std::setprecision(12) << "expected_value[" << i
                << "] :" << expected[i] << "\tactual_value[" << i
                << "] :" << std::setprecision(12) << actual[i] << "\tcpu_mean["
                << offset << "]=" << cpu_mean[offset] << "\tgpu_mean[" << offset
                << "]=" << gpu_mean[offset] << "\tcpu_var[" << offset
                << "]=" << cpu_var[offset] << "\tgpu_var[" << offset
                << "]=" << gpu_var[offset] << "\tinput_vec[" << i
                << "]=" << input_vec[i] << std::endl;
      return false;
    } else if (std::fabs(expected[i]) >= 1e-4) {
      if (diff > tolerance) {
        std::cout << std::fixed << std::setprecision(12) << "expected_value["
                  << i << "] :" << expected[i] << "\tactual_value[" << i
                  << "] :" << std::setprecision(12) << actual[i]
                  << "\tcpu_mean[" << offset << "]=" << cpu_mean[offset]
                  << "\tgpu_mean[" << offset << "]=" << gpu_mean[offset]
                  << "\tcpu_var[" << offset << "]=" << cpu_var[offset]
                  << "\tgpu_var[" << offset << "]=" << gpu_var[offset]
                  << "\tinput_vec[" << i << "]=" << input_vec[i] << std::endl;
        return false;
      }
    }
  }
  // }
  return true;
}

// template <typename T>
// void fill_test(test_data<T> &input, T value, size_t count);

// void fill_bool_test(xhcl::buffer::desc input_desc, bool input[], bool value,
//                     size_t count);

// template <typename T>
// void zeros_test(test_data<T> &input);

// void zeros_bool_test(xhcl::buffer::desc input_desc, bool input[]);

// template <typename T>
// void ones_test(test_data<T> &input);

// void ones_bool_test(xhcl::buffer::desc input_desc, bool input[]);

// template <typename T>
// void copy_test(test_data<T> &input, test_data<T> &output);

// void copy_bool_test(xhcl::buffer::desc input_desc, bool input[],
//                     xhcl::buffer::desc output_desc, bool output[]);

// template <typename T>
// xhcl::buffer full_test0(xhcl::handle &handle, test_data<T> &input,
//                            T *value);

// xhcl::buffer full_bool_test0(xhcl::handle &handle,
//                                 xhcl::buffer::desc input_desc, bool input[],
//                                 bool *value);

// template <typename T>
// void full_test1(test_data<T> &input, T *value);

// void full_bool_test1(xhcl::buffer::desc input_desc, bool input[],
//                      bool *value);

// template <typename T>
// void concat_test(test_data<T> &input0, test_data<T> &input1,
//                  test_data<T> &output);

// void concat_bool_test(xhcl::buffer::desc input0_desc, bool input0[],
//                       xhcl::buffer::desc input1_desc, bool input1[],
//                       xhcl::buffer::desc output_desc, bool output[]);

// template <typename T>
// xhcl::buffer concat_test(xhcl::handle &handle, xhcl::buffer *src_ptr,
//                             test_data<T> &output, size_t tensor_num, int64_t
//                             d);

template <typename T>
void index_select_test(std::vector<T> &input, xhcl::dims input_shape,
                       std::vector<T> &output, xhcl::dims output_shape,
                       size_t dim, std::vector<int64_t> index,
                       bool is_int = false);

template <typename T>
void upsample_nearest_2d_test(std::vector<T> &input, xhcl::dims input_shape,
                              std::vector<T> &output, xhcl::dims output_shape,
                              float scal_factor, bool is_int = false);

template <typename T>
void upsample_nearest_2d_test(std::vector<T> &input, xhcl::dims input_shape,
                              std::vector<T> &output, xhcl::dims output_shape,
                              std::vector<int64_t> aim_HW, bool is_int = false);

template <typename T>
void upsample_nearest_2d_test(std::vector<T> &input, xhcl::dims input_shape,
                              std::vector<T> &output, xhcl::dims output_shape,
                              float h_scal, float w_scal, bool is_int = false);

template <typename T>
void concat_test(std::vector<std::vector<T>> &input,
                 std::vector<xhcl::dims> input_shape, std::vector<T> &output,
                 xhcl::dims output_shape, xhcl::dim d, xhcl::format_tag format,
                 bool is_int = false);

template <typename T>
void copy_test(std::vector<T> &input, std::vector<T> &output, xhcl::dims shape,
               bool is_int = false);

template <typename T>
void fill_test(std::vector<T> &input, xhcl::dims shape, T value,
               bool is_int = false);

template <typename T>
void zeros_test(std::vector<T> &input, bool is_int = false);

void zeros_bool_test(bool input[], int64_t size);

template <typename T>
void ones_test(std::vector<T> &input, bool is_int = false);

void ones_bool_test(bool input[], int64_t size);

template <typename T>
void full_test(std::vector<T> &input, T *value, bool is_int = false);

void full_bool_test(bool input[], int64_t size, bool *value);

#endif
