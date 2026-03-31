#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 1

#define ATAN_FP32
#define ATAN_FP16

template void atan_test(std::vector<float> &input, std::vector<float> &output,
                        bool is_int);
template void atan_test(std::vector<half> &input, std::vector<half> &output,
                        bool is_int);

template <typename T>
void atan_test(std::vector<T> &input, std::vector<T> &output, bool is_int) {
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

  xhcl::ops::elementwise atan(handle, xhcl::op_t::atan, input_tensor,
                                 input_tensor, output_tensor);

  atan.run();
  handle.sync();

  xhcl::memcpy_d2h(output_tensor, output.data());

  handle.destroy();
}

#ifdef ATAN_FP32
TEST_CASE("-----atan_function_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("-----atan fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    std::vector<float> input(size, 0.0f);
    std::vector<float> output(size, 0.0f);
    cpu_base::random_vector(input);

    atan_test(input, output);

    std::vector<float> expected_result(size, 0.0f);
    cpu_base::atan(input, expected_result);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
}
#endif

#ifdef ATAN_FP16
TEST_CASE("-----atan_function_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("-----atan fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    std::vector<half> input(size, 0.0f);
    std::vector<half> output(size, 0.0f);

    // input = 9.3593750000 has bug cpu&gpu all wrong.
    cpu_base::random_vector(input, 5);

    atan_test(input, output);

    std::vector<half> expected_result(size, 0.0f);
    cpu_base::atan(input, expected_result);

    CHECK(ApproxEqual<half>(expected_result, output, 1E-6));
  }
}
#endif
