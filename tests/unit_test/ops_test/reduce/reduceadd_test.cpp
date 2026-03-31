#include "doctest.h"
#include "ops_test.hpp"

extern std::vector<int64_t> testSize;

template void reduceadd_test(std::vector<float> &input,
                             std::vector<float> &output);

template void reduceadd_test(std::vector<half> &input,
                             std::vector<half> &output);

template void reduceadd_test(std::vector<int8_t> &input,
                             std::vector<int8_t> &output);

template <typename T>
void reduceadd_test(std::vector<T> &input, std::vector<T> &output) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.vec_data.size(); i++) {
    std::cout << "before reduceadd, input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
  std::cout << "---------------------------" << std::endl;
#endif

  auto data_type = xhcl::type::FP32;
  if (sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
  } else if (sizeof(T) == 1) {
    data_type = xhcl::type::INT8;
  }
  int input_size = input.size();
  auto i_tensor = xhcl::tensor(handle, input.data(), {1, 1, 1, input_size},
                               data_type, xhcl::format_tag::NCHW);
  auto o_tensor = xhcl::tensor(handle, output.data(), {1, 1, 1, 1}, data_type,
                               xhcl::format_tag::NCHW);

  xhcl::ops::reduce reduceadd(handle, xhcl::op_t::reduce_add, i_tensor,
                                  o_tensor);

  reduceadd.run();
  handle.sync();
  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after reduceadd, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif

  handle.destroy();
}

TEST_CASE("-----reduceadd_fp32_test-----") {
  for (auto size : testSize) {
    int64_t input_size = size;
    std::vector<float> input(input_size, 1.0f);
    cpu_base::random_vector(input);
    printf("-----reduceadd_fp32_test test size %ld-----\n", input_size);
    std::vector<float> output(1, 0.0f);

    reduceadd_test(input, output);

    std::vector<float> expected_result(1, 0.0f);
    cpu_base::reduceadd(input, expected_result);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-4));
  }
}

TEST_CASE("-----reduceadd_fp16_test-----") {
  for (auto size : testSize) {
    int64_t input_size = size;
    std::vector<half> input(input_size, 1.0f);
    cpu_base::random_vector(input);
    printf("-----reduceadd_fp16_test test size %ld-----\n", input_size);
    std::vector<half> output(1, 0.0f);

    reduceadd_test(input, output);

    std::vector<half> expected_result(1, 0.0f);
    cpu_base::reduceadd(input, expected_result);

    CHECK(ApproxEqual<half>(expected_result, output, 1E-4));
  }
}

#ifdef INT8_SUP
TEST_CASE("-----reduceadd_int8_test-----") {
  for (auto size : testSize) {
    int64_t input_size = size % 57;
    std::vector<int8_t> input(input_size, 1);
    cpu_base::random_vector(input, 2);
    printf("-----reduceadd_int8_test test size %ld-----\n", input_size);
    std::vector<int8_t> output(1, 0);

    reduceadd_test(input, output);

    std::vector<int8_t> expected_result(1, 0);
    cpu_base::reduceadd(input, expected_result);

    CHECK(ApproxEqual<int8_t>(expected_result, output));
  }
}
#endif
