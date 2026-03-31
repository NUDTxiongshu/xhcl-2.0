#include "doctest.h"
#include "ops_test.hpp"

// #define CPU_COMPARE
#define TEST_TIME 1

#define TEST_TIME 1

#define MINIMUM_FP32
#define MINIMUM_FP16

template void minimum_test(std::vector<float> &input0,
                           std::vector<float> &input1,
                           std::vector<float> &output, bool is_int);
template void minimum_test(std::vector<half> &input0, std::vector<half> &input1,
                           std::vector<half> &output, bool is_int);

template <typename T>
void minimum_test(std::vector<T> &input0, std::vector<T> &input1,
                  std::vector<T> &output, bool is_int) {
  xhcl::handle handle;

  size_t size = input0.size();
  auto data_type = xhcl::type::FP32;
  if (!is_int && sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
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

  xhcl::ops::elementwise minimum(handle, xhcl::op_t::minimum, input0_tensor,
                                 input1_tensor, output_tensor);

  minimum.run();
  handle.sync();

  xhcl::memcpy_d2h(output_tensor, output.data());

  handle.destroy();
}

#ifdef MINIMUM_FP32
TEST_CASE("-----minimum_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("-----minimum fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    std::vector<float> input0(size, 0.0f);
    std::vector<float> input1(size, 0.0f);
    std::vector<float> output(size, 0.0f);
    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    minimum_test(input0, input1, output);

    std::vector<float> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::elementwise_test(input0.data(), input1.data(),
                                expected_result.data(), size,
                                xhcl::op_t::minimum);
#else
    cpu_base::minimum(input0, input1, expected_result);
#endif
    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
}
#endif

#ifdef MINIMUM_FP16
TEST_CASE("-----minimum_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("-----minimum fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    std::vector<half> input0(size, 0.0f);
    std::vector<half> input1(size, 0.0f);
    std::vector<half> output(size, 0.0f);
    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    minimum_test(input0, input1, output);

    std::vector<half> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::elementwise_test(input0.data(), input1.data(),
                                expected_result.data(), size,
                                xhcl::op_t::minimum);
#else
    cpu_base::minimum(input0, input1, expected_result);
#endif
    CHECK(ApproxEqual<half>(expected_result, output, 1E-6));
  }
}
#endif
