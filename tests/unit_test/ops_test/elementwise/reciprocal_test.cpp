#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 1

#define RECIPROCAL_FP32
#define RECIPROCAL_FP16

template void reciprocal_test(std::vector<float> &input,
                              std::vector<float> &output, bool is_int);
template void reciprocal_test(std::vector<half> &input,
                              std::vector<half> &output, bool is_int);

template <typename T>
void reciprocal_test(std::vector<T> &input, std::vector<T> &output,
                     bool is_int) {
  xhcl::handle handle;

  size_t size = input.size();
  auto data_type = xhcl::type::FP32;
  if (!is_int && sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
  }

  xhcl::tensor input_tensor =
      xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, data_type,
                      xhcl::format_tag::DEFAULT);
  xhcl::tensor output_tensor =
      xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, data_type,
                      xhcl::format_tag::DEFAULT);

  xhcl::memcpy_h2d(input.data(), input_tensor);

  xhcl::ops::elementwise reciprocal(handle, xhcl::op_t::reciprocal,
                                       input_tensor, input_tensor,
                                       output_tensor);

  reciprocal.run();
  handle.sync();

  xhcl::memcpy_d2h(output_tensor, output.data());

  handle.destroy();
}

#ifdef RECIPROCAL_FP32
TEST_CASE("-----reciprocal_function_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("-----reciprocal fp32 test[elem_num: %d data_size: %fGB]-----\n",
           size, datasize);

    std::vector<float> input(size, 0.0f);
    std::vector<float> output(size, 0.0f);
    cpu_base::random_vector(input);
    for (int i = 0; i < size; i++) {
      if (input[i] == 0.0f) {
        input[i] += 0.01f;
      }
    }

    reciprocal_test(input, output);

    std::vector<float> expected_result(size, 0.0f);
    cpu_base::reciprocal(input, expected_result);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
}
#endif

#ifdef RECIPROCAL_FP16
TEST_CASE("-----reciprocal_function_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("-----reciprocal fp16 test[elem_num: %d data_size: %fGB]-----\n",
           size, datasize);

    std::vector<half> input(size, 0.0f);
    std::vector<half> output(size, 0.0f);
    cpu_base::random_vector(input);
    for (int i = 0; i < size; i++) {
      if (input[i] == half(0.0)) {
        input[i] = input[i] + half(0.01);
      }
    }

    reciprocal_test(input, output);

    std::vector<half> expected_result(size, 0.0f);
    cpu_base::reciprocal(input, expected_result);

    CHECK(ApproxEqual<half>(expected_result, output, 1E-6));
  }
}
#endif
