#include "doctest.h"
#include "ops_test.hpp"

// #define CPU_COMPARE
#define TEST_TIME 1

#define MUL_FP32
#define MUL_FP16
#ifdef BF16_SUP
#define MUL_BF16
#endif
#ifdef INT8_SUP
#define MUL_INT8
#endif

template void mul_test(std::vector<float> &input0, std::vector<float> &input1,
                       std::vector<float> &output, bool is_int);
template void mul_test(std::vector<half> &input0, std::vector<half> &input1,
                       std::vector<half> &output, bool is_int);
template void mul_test(std::vector<int8_t> &input0, std::vector<int8_t> &input1,
                       std::vector<int8_t> &output, bool is_int);
template void mul_test(std::vector<xhcl::bfloat16> &input0,
                       std::vector<xhcl::bfloat16> &input1,
                       std::vector<xhcl::bfloat16> &output, bool is_int);

template <typename T>
void mul_test(std::vector<T> &input0, std::vector<T> &input1,
              std::vector<T> &output, bool is_int) {
  xhcl::handle handle;

  size_t size = input0.size();
  auto data_type = xhcl::type::FP32;
  if (std::is_same_v<half, T>) {
    data_type = xhcl::type::FP16;
  } else if (std::is_same_v<int8_t, T>) {
    data_type = xhcl::type::INT8;
  } else if (std::is_same_v<xhcl::bfloat16, T>) {
    data_type = xhcl::type::BF16;
  }

  xhcl::tensor input0_tensor =
      xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, data_type,
                   xhcl::format_tag::DEFAULT);
  xhcl::tensor input1_tensor =
      xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, data_type,
                   xhcl::format_tag::DEFAULT);
  xhcl::tensor output_tensor =
      xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, data_type,
                   xhcl::format_tag::DEFAULT);

  xhcl::memcpy_h2d(input0.data(), input0_tensor);
  xhcl::memcpy_h2d(input1.data(), input1_tensor);

  xhcl::ops::elementwise mul(handle, xhcl::op_t::mul, input0_tensor,
                             input1_tensor, output_tensor);

  mul.run();
  handle.sync();

  xhcl::memcpy_d2h(output_tensor, output.data());
}

#ifdef MUL_FP32
TEST_CASE("-----mul_function_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("-----mul fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    std::vector<float> input0(size, 0.0f);
    std::vector<float> input1(size, 0.0f);
    std::vector<float> output(size, 0.0f);
    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    mul_test(input0, input1, output);

    std::vector<float> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::elementwise_test(input0.data(), input1.data(),
                                expected_result.data(), size, xhcl::op_t::mul);
#else
    cpu_base::mul(input0, input1, expected_result);
#endif
    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
}
#endif

#ifdef MUL_FP16
TEST_CASE("-----mul_function_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("-----mul fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    xhcl::handle handle;
    std::vector<half> input0(size, 0.0f);
    std::vector<half> input1(size, 0.0f);
    std::vector<half> output(size, 0.0f);
    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    mul_test(input0, input1, output);

    std::vector<half> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::elementwise_test(input0.data(), input1.data(),
                                expected_result.data(), size, xhcl::op_t::mul);
#else
    cpu_base::mul(input0, input1, expected_result);
#endif
    CHECK(ApproxEqual<half>(expected_result, output, 1E-3));
  }
}
#endif

#ifdef MUL_INT8
TEST_CASE("-----mul_function_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(int8_t) / (1024 * 1024 * 1024);
    printf("-----mul int8 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    std::vector<int8_t> input0(size, 3);
    std::vector<int8_t> input1(size, 2);
    std::vector<int8_t> output(size, 0);
    cpu_base::random_vector(input0, 10);
    cpu_base::random_vector(input1, 10);

    mul_test(input0, input1, output);

    std::vector<int8_t> expected_result(size, 0);
#ifdef NVIDIA_PLATFORM
    cuda_base::elementwise_test(input0.data(), input1.data(),
                                expected_result.data(), size, xhcl::op_t::mul);
#else
    cpu_base::mul(input0, input1, expected_result);
#endif
    CHECK(ApproxEqual<int8_t>(expected_result, output));
  }
}
#endif

#ifdef MUL_BF16
TEST_CASE("-----mul_function_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize = static_cast<float>(size) * sizeof(xhcl::bfloat16) /
                     (1024 * 1024 * 1024);
    printf("-----mul bf16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    std::vector<xhcl::bfloat16> input0(size, 3);
    std::vector<xhcl::bfloat16> input1(size, 2);
    std::vector<xhcl::bfloat16> output(size, 0);
    cpu_base::random_vector(input0, 10);
    cpu_base::random_vector(input1, 10);

    mul_test(input0, input1, output);

    std::vector<xhcl::bfloat16> expected_result(size, 0);
#ifdef NVIDIA_PLATFORM
    cuda_base::elementwise_test(input0.data(), input1.data(),
                                expected_result.data(), size, xhcl::op_t::mul);
#else
    cpu_base::mul(input0, input1, expected_result);
#endif
    CHECK(ApproxEqual<xhcl::bfloat16>(expected_result, output, 1e-2));
  }
}
#endif
