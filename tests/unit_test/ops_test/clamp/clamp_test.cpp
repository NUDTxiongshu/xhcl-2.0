#include "doctest.h"
#include "ops_test.hpp"

template void clamp_test(std::vector<float> &input, float upper, float lower,
                         bool is_int);
template void clamp_test(std::vector<half> &input, float upper, float lower,
                         bool is_int);

template <typename T>
void clamp_test(std::vector<T> &input, float upper, float lower, bool is_int) {
  xhcl::handle handle;

  int64_t size = input.size();
  auto data_type = xhcl::type::FP32;
  if (!is_int && sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
  }

#ifdef TEST_DEBUG
  std::cout << "upper_limits = " << upper << std::endl;
  std::cout << "lower_limits = " << lower << std::endl;
  for (int i = 0; i < input.size(); i++) {
    std::cout << "before clamp input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
  std::cout << "--------------------------------------------" << std::endl;
#endif

  float *up = &upper;
  float *low = &lower;

  auto input_tensor =
      xhcl::tensor(handle, {size}, data_type, xhcl::format_tag::DEFAULT);

  xhcl::memcpy_h2d(input.data(), input_tensor);

  xhcl::ops::clamp clamp(handle, xhcl::op_t::forward, input_tensor,
                         input_tensor, low, up);

  clamp.run();

  handle.sync();

  xhcl::memcpy_d2h(input_tensor, input.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < input.size(); i++) {
    std::cout << "after clamp, output[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
#endif
}

TEST_CASE("-----clamp_fp32_function_test") {
  // SUBCASE("clamp_forward") {
  printf("-----clamp fp32 test-----\n");
  int size = 10;
  for (int size = 10; size <= 1000; size *= 10) {
    std::vector<float> input(size, 0.0f);

    cpu_base::random_vector(input);

    std::vector<float> expected_result = input;

    float upper = 2.0f;
    float lower = -1.0f;

    clamp_test(input, upper, lower);

    cpu_base::clamp(expected_result, upper, lower);

    CHECK(ApproxEqual<float>(expected_result, input, 1E-6));
  }
  //}
}

TEST_CASE("-----clamp_fp16_function_test") {
  // SUBCASE("clamp_forward") {
  printf("-----clamp fp16 test-----\n");
  int size = 10;
  for (int size = 10; size <= 1000; size *= 10) {
    std::vector<half> input(size, 0.0f);

    cpu_base::random_vector(input);

    std::vector<half> expected_result = input;

    float upper = 2.0f;
    float lower = -1.0f;

    clamp_test(input, upper, lower);

    cpu_base::clamp(expected_result, upper, lower);

    CHECK(ApproxEqual<half>(expected_result, input, 1E-6));
  }
  //}
}

TEST_CASE("-----clamp_fp32_out_of_place_function_test") {
  // SUBCASE("clamp_forward") {
  printf("-----clamp fp32 out_of_place test-----\n");
  int size = 10;
  for (int size = 10; size <= 1000; size *= 10) {
    std::vector<float> input(size, 0.0f);
    std::vector<float> output(size, 0.0f);

    cpu_base::random_vector(input);

    std::vector<float> expected_result = input;

    float upper = 1.0f;
    float lower = -1.0f;

    xhcl::handle handle;

    auto input_tensor = xhcl::tensor(handle, {size}, xhcl::type::FP32,
                                     xhcl::format_tag::DEFAULT);
    auto output_tensor = xhcl::tensor(handle, {size}, xhcl::type::FP32,
                                      xhcl::format_tag::DEFAULT);

    xhcl::memcpy_h2d(input.data(), input_tensor);
    xhcl::memcpy_h2d(output.data(), output_tensor);

    xhcl::ops::clamp clamp(handle, xhcl::op_t::forward, input_tensor,
                           output_tensor, &lower, &upper);

    clamp.run();

    handle.sync();

    xhcl::memcpy_d2h(output_tensor, output.data());

    cpu_base::clamp(expected_result, upper, lower);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
  //}
}
