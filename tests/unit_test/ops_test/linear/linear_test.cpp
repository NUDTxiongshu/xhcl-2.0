#include "doctest.h"
#include "ops_test.hpp"

extern std::vector<int64_t> testSize;

template void linear_test(std::vector<float> &input, std::vector<float> &output,
                          std::vector<float> &weight, std::vector<float> &bias);
template void linear_test(std::vector<half> &input, std::vector<half> &output,
                          std::vector<half> &weight, std::vector<half> &bias);

template <typename T>
void linear_test(std::vector<T> &input, std::vector<T> &output,
                 std::vector<T> &weight, std::vector<T> &bias) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.size(); i++) {
    std::cout << "before linear, input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
  std::cout << "---------------------------" << std::endl;
#endif
  int i_size = input.size();
  int o_size = output.size();

  auto i_tensor =
      xhcl::tensor(handle, input.data(), {1, i_size, 1, 1},
                   sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32,
                   xhcl::format_tag::NCHW);
  auto o_tensor =
      xhcl::tensor(handle, output.data(), {1, o_size, 1, 1},
                   sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32,
                   xhcl::format_tag::NCHW);
  auto w_tensor =
      xhcl::tensor(handle, weight.data(), {1, o_size, i_size, 1},
                   sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32,
                   xhcl::format_tag::NCHW);
  auto b_tensor =
      xhcl::tensor(handle, bias.data(), {1, o_size, 1, 1},
                   sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32,
                   xhcl::format_tag::NCHW);

  xhcl::ops::linear linear(handle, xhcl::op_t::forward, i_tensor, o_tensor,
                           w_tensor, b_tensor);

  linear.run();
  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.size(); i++) {
    std::cout << "after linear, output[" << i << "] = " << output[i]
              << std::endl;
  }
#endif

  handle.destroy();
}

TEST_CASE("-----linear_fp32_function_test-----") {
  for (auto size : testSize) {
    printf("-----linear fp32 test size %ldx%ld-----\n", size, 2 * size);
    std::vector<float> input(size, 1.0f);
    std::vector<float> output(2 * size, 0.0f);
    std::vector<float> weight(2 * size * size, 1.0f);
    std::vector<float> bias(2 * size, 0.0f);
    cpu_base::random_vector(input, 100);
    cpu_base::random_vector(weight, 100);
    cpu_base::random_vector(bias, 100);


    linear_test(input, output, weight, bias);

    std::vector<float> expected_result(2 * size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::linear_test(input, expected_result, weight, bias);
#else
    cpu_base::linear(input, expected_result, weight, bias);
#endif
    CHECK(ApproxEqual<float>(expected_result, output, 1E-4));
  }
}

TEST_CASE("-----linear_fp16_function_test-----") {
  for (auto size : testSize) {
    printf("-----linear fp16 test size %ldx%ld-----\n", size, 2 * size);
    std::vector<half> input(size, 1.0f);
    std::vector<half> output(2 * size, 0.0f);
    std::vector<half> weight(2 * size * size, 1.0f);
    std::vector<half> bias(2 * size, 0.0f);
    cpu_base::random_vector(input, 100);
    cpu_base::random_vector(weight, 100);
    cpu_base::random_vector(bias, 100);

    linear_test(input, output, weight, bias);

    std::vector<half> expected_result(2 * size, 0.0f);
#ifdef NVIDIA_PLATFORM
    cuda_base::linear_test(input, expected_result, weight, bias);
#else
    cpu_base::linear(input, expected_result, weight, bias);
#endif
    CHECK(ApproxEqual<half>(expected_result, output, 1E-2));
  }
}
