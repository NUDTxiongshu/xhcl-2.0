#include "doctest.h"
#include "ops_test.hpp"

#define REDUCEAND_INT32
// #define REDUCEAND_INT16
// #define REDUCEAND_INT8

extern std::vector<int64_t> testSize;

template void reduceand_test(std::vector<int> &input,
                             std::vector<int> &output);

template void reduceand_test(std::vector<int16_t> &input,
                             std::vector<int16_t> &output);

template void reduceand_test(std::vector<int8_t> &input,
                             std::vector<int8_t> &output);

template <typename T>
void reduceand_test(std::vector<T> &input, std::vector<T> &output) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.vec_data.size(); i++) {
    std::cout << "before reduceand, input[" << i << "] = " << input.vec_data[i]
              << std::endl;
  }
  std::cout << "---------------------------" << std::endl;
#endif

  auto data_type = xhcl::type::INT32;
  if (sizeof(T) == 2) {
    data_type = xhcl::type::INT16;
  } else if (sizeof(T) == 1) {
    data_type = xhcl::type::INT8;
  }
  int input_size = input.size();
  auto i_tensor = xhcl::tensor(handle, input.data(), {1, 1, 1, input_size},
                               data_type, xhcl::format_tag::DEFAULT);
  auto o_tensor = xhcl::tensor(handle, output.data(), {1, 1, 1, 1}, data_type,
                               xhcl::format_tag::DEFAULT);

  xhcl::ops::reduce reduceand(handle, xhcl::op_t::reduce_and, i_tensor,
                                  o_tensor);

  reduceand.run();
  handle.sync();
  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.vec_data.size(); i++) {
    std::cout << "after reduceand, output[" << i << "] = " << output.vec_data[i]
              << std::endl;
  }
#endif

  handle.destroy();
}

#ifdef REDUCEAND_INT32
TEST_CASE("-----reduceand_int32_test-----") {
  for (auto size : testSize) {
    int64_t input_size = size;
    std::vector<int> input(input_size, 1);
    cpu_base::random_vector(input);
    printf("-----reduceand_int32_test test size %ld-----\n", input_size);
    std::vector<int> output(1, 0);

    reduceand_test(input, output);

    std::vector<int> expected_result(1, 0);
#ifdef NVIDIA_PLATFORM
    int* d_input = nullptr;
    int* d_output = nullptr;
    cudaMalloc(&d_input, input_size * sizeof(int));
    cudaMalloc(&d_output, 1 * sizeof(int));
    cudaMemcpy(d_input, input.data(), input_size * sizeof(int), cudaMemcpyHostToDevice);
    cuda_base::reduce_and_cuda(d_input, input_size, d_output);
    cudaMemcpy(expected_result.data(), d_output, 1 * sizeof(int), cudaMemcpyDeviceToHost);
#else    
    cpu_base::reduceand(input, expected_result);
#endif
    CHECK(ApproxEqual<int>(expected_result, output, 1E-4));
  }
}
#endif

#ifdef REDUCEAND_INT16
TEST_CASE("-----reduceand_int16_test-----") {
  for (auto size : testSize) {
    int64_t input_size = size;
    std::vector<int16_t> input(input_size, 1);
    cpu_base::random_vector(input);
    printf("-----reduceand_int16_test test size %ld-----\n", input_size);
    std::vector<int16_t> output(1, 0);

    reduceand_test(input, output);

    std::vector<int16_t> expected_result(1, 0);
    cpu_base::reduceand(input, expected_result);

    CHECK(ApproxEqual<int16_t>(expected_result, output, 1E-4));
  }
}
#endif

#ifdef INT8_SUP
TEST_CASE("-----reduceand_int8_test-----") {
  for (auto size : testSize) {
    int64_t input_size = size;
    std::vector<int8_t> input(input_size, 1);
    cpu_base::random_vector(input, 2);
    printf("-----reduceand_int8_test test size %ld-----\n", input_size);
    std::vector<int8_t> output(1, 0);

    reduceand_test(input, output);

    std::vector<int8_t> expected_result(1, 0);
    cpu_base::reduceand(input, expected_result);
    CHECK(ApproxEqual<int8_t>(expected_result, output));
  }
}
#endif
