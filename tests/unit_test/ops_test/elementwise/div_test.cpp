#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 1

#define DIV_FP32
#define DIV_FP16

template void div_test(std::vector<float> &input0, std::vector<float> &input1,
                       std::vector<float> &output, bool is_int);
template void div_test(std::vector<half> &input0, std::vector<half> &input1,
                       std::vector<half> &output, bool is_int);

template <typename T>
void div_test(std::vector<T> &input0, std::vector<T> &input1,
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

  xhcl::ops::elementwise div(handle, xhcl::op_t::div, input0_tensor,
                                input1_tensor, output_tensor);

  div.run();
  handle.sync();

  xhcl::memcpy_d2h(output_tensor, output.data());

  handle.destroy();
}

#ifdef DIV_FP32
TEST_CASE("-----div_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("-----div fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    std::vector<float> input0(size, 0.0f);
    std::vector<float> input1(size, 0.0f);
    std::vector<float> output(size, 0.0f);
    cpu_base::random_vector(input0, 1);
    cpu_base::random_vector(input1, 1);
    for (int i = 0; i < size; i++) {
      if (input1[i] == 0.0f) {
        input1[i] = input1[i] + 0.01f;
      }
    }

    div_test(input0, input1, output);

    std::vector<float> expected_result(size, 0.0f);
    cpu_base::div(input0, input1, expected_result);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
}
#endif

#ifdef DIV_FP16
TEST_CASE("-----div_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("-----div fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    std::vector<half> input0(size, 0.0f);
    std::vector<half> input1(size, 0.0f);
    std::vector<half> output(size, 0.0f);
    cpu_base::random_vector(input0, 1);
    cpu_base::random_vector(input1, 1);
    for (int i = 0; i < size; i++) {
      if (input1[i] == static_cast<half>(0.0)) {
        input1[i] = input1[i] + half(0.01);
      }
    }

    div_test(input0, input1, output);

    std::vector<half> expected_result(size, 0.0f);
    cpu_base::div(input0, input1, expected_result);

    CHECK(ApproxEqual<half>(expected_result, output, 1E-6));
  }
}
#endif
