#include "doctest.h"
#include "ops_test.hpp"

// #define CPU_COMPARE

#define TEST_TIME 1

#define SIN_FP32
// #define SIN_FP16

template void sin_test(std::vector<float> &input, std::vector<float> &output,
                        bool is_int);
template void sin_test(std::vector<half> &input, std::vector<half> &output,
                        bool is_int);

template <typename T>
void sin_test(std::vector<T> &input, std::vector<T> &output, bool is_int) {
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

  xhcl::ops::elementwise sin(handle, xhcl::op_t::sin, input_tensor,
                              input_tensor, output_tensor);

  sin.run();
  handle.sync();

  xhcl::memcpy_d2h(output_tensor, output.data());

  handle.destroy();
}

#ifdef SIN_FP32
TEST_CASE("-----sin_function_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(float) / (1024 * 1024 * 1024);
    printf("-----sin fp32 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    std::vector<float> input(size, 0.0f);
    std::vector<float> output(size, 0.0f);
    cpu_base::random_vector(input);
    // ensure input > 0;
    for (int i = 0; i < size; i++) {
      input[i] = std::abs(input[i]);
    }

    sin_test(input, output);

    std::vector<float> expected_result(size, 0.0f);
#ifdef NVIDIA_PLATFORM
    float* d_input;
    float* d_output;
    cudaMalloc(&d_input, size * sizeof(float));
    cudaMalloc(&d_output, size * sizeof(float));
    cudaMemcpy(d_input, input.data(), size * sizeof(float), cudaMemcpyHostToDevice);
    cuda_base::sin_cuda(d_input, d_output, size);
    cudaMemcpy(expected_result.data(), d_output, size * sizeof(float), cudaMemcpyDeviceToHost);
#else
    cpu_base::sin(input, expected_result);
#endif
    CHECK(ApproxEqual<float>(expected_result, output, 1E-6));
  }
}
#endif

#ifdef SIN_FP16
TEST_CASE("-----sin_function_test-----") {
  for (int i = 0; i < TEST_TIME; i++) {
    std::vector<int> testSize(4, 0);
    auto size = 1;
    cpu_base::random_testsize(testSize);
    for (int j = 0; j < testSize.size(); j++) {
      size *= testSize[j];
    }
    float datasize =
        static_cast<float>(size) * sizeof(half) / (1024 * 1024 * 1024);
    printf("-----sin fp16 test[elem_num: %d data_size: %fGB]-----\n", size,
           datasize);

    std::vector<half> input(size, 0.0f);
    std::vector<half> output(size, 0.0f);
    cpu_base::random_vector(input);

    sin_test(input, output);

    std::vector<half> expected_result(size, 0.0f);
    cpu_base::sin(input, expected_result);
    CHECK(ApproxEqual<half>(expected_result, output, 1E-6));
  }
}
#endif
