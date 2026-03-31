#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 1

#define GE_FP32
#define GE_FP16

template void ge_test(std::vector<float> &input0, std::vector<float> &input1,
                      bool *output, bool is_int);
template void ge_test(std::vector<half> &input0, std::vector<half> &input1,
                      bool *output, bool is_int);

template <typename T>
void ge_test(std::vector<T> &input0, std::vector<T> &input1, bool *output,
             bool is_int) {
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
      xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                      xhcl::type::BOOL, xhcl::format_tag::DEFAULT);

  xhcl::memcpy_h2d(input0.data(), input0_tensor);
  xhcl::memcpy_h2d(input1.data(), input1_tensor);

  xhcl::ops::elementwise ge(handle, xhcl::op_t::ge, input0_tensor,
                               input1_tensor, output_tensor);

  ge.run();
  handle.sync();

  xhcl::memcpy_d2h(output_tensor, output);

  handle.destroy();
}

#ifdef GE_FP32
TEST_CASE("-----ge_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("-----ge fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    std::vector<float> input0(size, 0.0f);
    std::vector<float> input1(size, 0.0f);
    bool *output = static_cast<bool *>(malloc(sizeof(bool) * size));
    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    ge_test(input0, input1, output);

    std::vector<bool> expected_result(size, false);
    cpu_base::ge(input0, input1, expected_result);

    std::vector<bool> output_v(size, false);
    for (int i = 0; i < size; i++) {
      output_v[i] = output[i];
    }
    CHECK(ApproxEqual<bool>(expected_result, output_v));
    free(output);
  }
}
#endif

#ifdef GE_FP16
TEST_CASE("-----ge_function_test") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("-----ge fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    std::vector<half> input0(size, 0.0f);
    std::vector<half> input1(size, 0.0f);
    bool *output = static_cast<bool *>(malloc(sizeof(bool) * size));
    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    ge_test(input0, input1, output);

    std::vector<bool> expected_result(size, false);
    cpu_base::ge(input0, input1, expected_result);

    std::vector<bool> output_v(size, false);
    for (int i = 0; i < size; i++) {
      output_v[i] = output[i];
    }
    CHECK(ApproxEqual<bool>(expected_result, output_v));
    free(output);
  }
}
#endif
