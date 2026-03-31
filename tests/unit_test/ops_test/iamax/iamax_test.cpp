#include "doctest.h"
#include "ops_test.hpp"

extern std::vector<int64_t> testSize;

template void iamax_test(std::vector<float> &input, std::vector<int> &output);
template void iamax_test(std::vector<half> &input, std::vector<int> &output);

template <typename T>
void iamax_test(std::vector<T> &input, std::vector<int> &output) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.size(); i++) {
    std::cout << "before iamax, input[" << i << "] = " << input[i] << std::endl;
  }
  std::cout << "---------------------------" << std::endl;
#endif
  int i_size = input.size();

  auto i_tensor = xhcl::tensor(
      handle, input.data(), {1, i_size, 1, 1},
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32,
      xhcl::format_tag::NCHW);
  auto o_tensor =
      xhcl::tensor(handle, output.data(), {1, 1, 1, 1}, xhcl::type::INT32,
                      xhcl::format_tag::NCHW);

  xhcl::ops::iamax iamax(handle, xhcl::op_t::forward, i_tensor, o_tensor);

  iamax.run();
  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.size(); i++) {
    std::cout << "after iamax, output[" << i << "] = " << output[i]
              << std::endl;
  }
#endif

  handle.destroy();
}

TEST_CASE("-----iamax_fp32_function_test-----") {
  for (auto size : testSize) {
    printf("-----iamax fp32 test size %ld-----\n", size);
    std::vector<float> input(size, 1.0f);
    std::vector<int> output(1, 0);
    cpu_base::random_vector(input, 10000, 1, cpu_base::random_mode::max_mode);
    // for (int i = 0; i < size; i++) {
    //   input[i] = static_cast<float>(i + 1);
    // }

    iamax_test(input, output);

    std::vector<int> expected_result(1, 0);
    // printf("input_size = %d,output_size = %d,expected_size = %d\n",
    //        input.size(), output.size(), expected_result.size());
// #ifdef NVIDIA_PLATFORM
//     cuda_base::iamax(input, expected_result);
// #else
    cpu_base::iamax(input, expected_result);
// #endif
    CHECK(ApproxEqual<int>(expected_result, output, 1E-4));
  }
}

// TEST_CASE("-----iamax_fp16_function_test-----") {
//   for (auto size : testSize) {
//     printf("-----iamax fp16 test size %ld-----\n", size);
//     std::vector<half> input(size, 1.0f);
//     std::vector<int> output(1, 0);
//     cpu_base::random_vector(input, 10000, 1,
//     cpu_base::random_mode::max_mode);
//     // for (int i = 0; i < size; i++) {
//     //   input[i] = static_cast<float>(i + 1);
//     // }

//     iamax_test(input, output);

//     std::vector<int> expected_result(1, 0);
//     cuda_base::iamax(input, expected_result);
//     CHECK(ApproxEqual<int>(expected_result, output, 1E-4));
//     // if (output[0] != expected_result[0]) {
//     //   printf("input_gpu[%d]=%f,input_cpu[%d]=%f\n", output[0],
//     //          static_cast<float>(input[output[0]]), expected_result[0],
//     //          static_cast<float>(input[expected_result[0]]));
//     // }
//   }
// }
