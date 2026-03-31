#include "doctest.h"
#include "ops_test.hpp"

template void rsub_test(std::vector<float> &input0, std::vector<float> &input1,
                        std::vector<float> &output, bool is_int);
template void rsub_test(std::vector<half> &input0, std::vector<half> &input1,
                        std::vector<half> &output, bool is_int);

template <typename T>
void rsub_test(std::vector<T> &input0, std::vector<T> &input1,
               std::vector<T> &output, bool is_int) {
  xhcl::handle handle;

  int64_t size = input0.size();
  auto data_type = xhcl::type::FP32;
  if (!is_int && sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
  }

#ifdef TEST_DEBUG
  for (int i = 0; i < input0.size(); i++) {
    std::cout << "after rsub, input0[" << i << "] = " << input0.vec_data[i]
              << std::endl;
    std::cout << "after rsub, input1[" << i << "] = " << input1.vec_data[i]
              << std::endl;
  }
#endif

  auto input0_tensor =
      xhcl::tensor(handle, {size}, data_type, xhcl::format_tag::DEFAULT);
  auto input1_tensor =
      xhcl::tensor(handle, {size}, data_type, xhcl::format_tag::DEFAULT);
  auto output_tensor =
      xhcl::tensor(handle, {size}, data_type, xhcl::format_tag::DEFAULT);

  xhcl::memcpy_h2d(input0.data(), input0_tensor);
  xhcl::memcpy_h2d(input1.data(), input1_tensor);

  xhcl::ops::rsub rsub(handle, xhcl::op_t::forward, input0_tensor,
                          input1_tensor, output_tensor);

  rsub.run();

  handle.sync();

  xhcl::memcpy_d2h(output_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.size(); i++) {
    std::cout << "after rsub, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif

  handle.destroy();
}

TEST_CASE("-----rsub_fp32_function_test") {
  // SUBCASE("rsub_forward") {
  printf("-----rsub fp32 test-----\n");
  int size = 10;
  for (int size = 10; size <= 1000; size *= 10) {
    std::vector<float> input0(size, 0.0f);
    std::vector<float> input1(size, 0.0f);
    std::vector<float> output(size, 0.0f);

    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    rsub_test(input0, input1, output);

    std::vector<float> expected_result(size, 0.0f);

    cpu_base::rsub(input0, input1, expected_result);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
  //}
}

TEST_CASE("-----rsub_fp16_function_test") {
  // SUBCASE("rsub_forward") {
  printf("-----rsub fp16 test-----\n");
  int size = 10;
  for (int size = 10; size <= 1000; size *= 10) {
    std::vector<half> input0(size, 0.0f);
    std::vector<half> input1(size, 0.0f);
    std::vector<half> output(size, 0.0f);

    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);

    rsub_test(input0, input1, output);

    std::vector<half> expected_result(size, 0.0f);

    cpu_base::rsub(input0, input1, expected_result);

    CHECK(ApproxEqual<half>(expected_result, output, 1E-6));
  }
  //}
}
