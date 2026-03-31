#include "doctest.h"
#include "ops_test.hpp"

extern std::vector<int64_t> testSize;

template void reduceargmax_test(std::vector<float> &input,
                             std::vector<int> &output);

template void reduceargmax_test(std::vector<half> &input,
                             std::vector<int> &output);

template void reduceargmax_test(std::vector<int8_t> &input,
                             std::vector<int> &output);

template <typename T>
void reduceargmax_test(std::vector<T> &input, std::vector<int> &output) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.vec_data.size(); i++) {
    std::cout << "before reduceargmax, input[" << i << "] = " << input.vec_data[i]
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
  auto o_tensor = xhcl::tensor(handle, output.data(), {1, 1, 1, 1}, xhcl::type::INT32,
                               xhcl::format_tag::NCHW);

  xhcl::ops::reduce reduceargmax(handle, xhcl::op_t::reduce_argmax, i_tensor,
                                  o_tensor);

  reduceargmax.run();
  handle.sync();
  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after reduceargmax, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif

  handle.destroy();
}


TEST_CASE("-----reduceargmax_fp32_test-----") {
  for (auto size : testSize) {
    int64_t input_size = size;
    std::vector<float> input(input_size, 1.0f);
    cpu_base::random_vector(input);
    printf("-----reduceargmax_fp32_test test size %ld-----\n", input_size);
    std::vector<int> output(1, 0);

    reduceargmax_test(input, output);

    std::vector<int> expected_result(1, 0);
#ifdef NVIDIA_PLATFORM
    float* d_input = nullptr;
    int* d_output = nullptr;
    cudaMalloc(&d_input, input_size * sizeof(float));
    cudaMalloc(&d_output, 1 * sizeof(int));
    cudaMemcpy(d_input, input.data(), input_size * sizeof(int), cudaMemcpyHostToDevice);
    cuda_base::reduce_argmax_cuda(d_input, input_size, d_output);
    cudaMemcpy(expected_result.data(), d_output, 1 * sizeof(int), cudaMemcpyDeviceToHost);
#else  
    cpu_base::reduceargmax(input, expected_result);
#endif
    CHECK(ApproxEqual<int>(expected_result, output, 1E-4));
  }
}
/*
TEST_CASE("-----reduceargmax_fp16_test-----") {
  for (auto size : testSize) {
    int64_t input_size = size;
    std::vector<half> input(input_size, 1.0f);
    cpu_base::random_vector(input);
    printf("-----reduceargmax_fp16_test test size %ld-----\n", input_size);
    std::vector<int> output(1, 0);

    reduceargmax_test(input, output);

    std::vector<int> expected_result(1, 0);
    cpu_base::reduceargmax(input, expected_result);

    CHECK(ApproxEqual<int>(expected_result, output, 1E-4));
  }
}
*/
#ifdef INT8_SUP
TEST_CASE("-----reduceargmax_int8_test-----") {
  for (auto size : testSize) {
    int64_t input_size = size;
    std::vector<int8_t> input(input_size, 1);
    cpu_base::random_vector(input, 2);
    printf("-----reduceargmax_int8_test test size %ld-----\n", input_size);
    std::vector<int> output(1, 0);

    reduceargmax_test(input, output);

    std::vector<int> expected_result(1, 0);
    cpu_base::reduceargmax(input, expected_result);
    CHECK(ApproxEqual<int>(expected_result, output));
  }
}
#endif
