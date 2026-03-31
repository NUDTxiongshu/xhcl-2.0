#include "doctest.h"
#include "ops_test.hpp"

#define TEST_TIME 3
#define ACCUM_BASE 256

template void gemv_test(std::vector<float> &input, std::vector<float> &output,
                        std::vector<float> &weight);
template void gemv_test(std::vector<half> &input, std::vector<half> &output,
                        std::vector<half> &weight);

template <typename T>
void gemv_test(std::vector<T> &input, std::vector<T> &output,
               std::vector<T> &weight) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.size(); i++) {
    std::cout << "before gemv, input[" << i << "] = " << input.vec_data[i]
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

  xhcl::ops::gemv gemv(handle, xhcl::op_t::forward, i_tensor, w_tensor,
                       o_tensor);

  gemv.run();
  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.size(); i++) {
    std::cout << "after gemv, output[" << i << "] = " << output[i] << std::endl;
  }
#endif

  handle.destroy();
}

TEST_CASE("-----gemv_function_test") {
  printf("-----gemv fp32 test-----\n");
  for (int i = 0; i < TEST_TIME; i++) {
    // int nmk = cpu_base::random_1d_testsize(256, 4096);
    // int nmk = 4;
    int64_t input_size = ACCUM_BASE * (i + 1),
            output_size = ACCUM_BASE * (i + 1);
    int size = input_size * output_size;
    printf("----- gemv float test size : %ld x %ld-----\n", input_size,
           output_size);
    std::vector<float> input(input_size, 0.0f);
    std::vector<float> weight(input_size * output_size, 0.0f);

    cpu_base::random_vector(input, 1);
    cpu_base::random_vector(weight, 1);

    std::vector<float> output(output_size, 0.0f);
    std::vector<float> expected_output(output_size, 0.0f);

    gemv_test(input, output, weight);
#ifdef NVIDIA_PLATFORM
    cuda_base::gemv_test(input, expected_output, weight);
#else
    std::vector<float> bias(output_size, 0.0f);
    cpu_base::linear(input, expected_output, weight, bias);
#endif
    CHECK(ApproxEqual<float>(expected_output, output, 1E-4));
  }
}
