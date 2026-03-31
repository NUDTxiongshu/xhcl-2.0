#include "doctest.h"
#include "ops_test.hpp"

extern std::vector<int64_t> testSize;

template void histgram_test(std::vector<float> &input, std::vector<int> &output, 
                            int num_levels, float lower_level, 
                            float upper_level);
template void histgram_test(std::vector<half> &input, std::vector<int> &output, 
                            int num_levels, float lower_level, 
                            float upper_level);

template <typename T>
void histgram_test(std::vector<T> &input, std::vector<int> &output, 
                    int num_levels, float lower_level, 
                    float upper_level) {
  xhcl::handle handle;

#ifdef TEST_DEBUG
  for (int i = 0; i < input.size(); i++) {
    std::cout << "before histgram, input[" << i << "] = " << input[i] << std::endl;
  }
  std::cout << "---------------------------" << std::endl;
#endif
  int i_size = input.size();

  auto i_tensor = xhcl::tensor(handle, input.data(), {i_size},
      sizeof(T) == 2 ? xhcl::type::FP16 : xhcl::type::FP32,
      xhcl::format_tag::DEFAULT);
  auto o_tensor =
      xhcl::tensor(handle, output.data(), {num_levels}, xhcl::type::INT32,
                      xhcl::format_tag::DEFAULT);

  xhcl::ops::histgram histgram(handle, xhcl::op_t::histgram, i_tensor,
                                o_tensor, num_levels, lower_level, upper_level);

  histgram.run();
  handle.sync();

  xhcl::memcpy_d2h(o_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.size(); i++) {
    std::cout << "after histgram, output[" << i << "] = " << output[i]
              << std::endl;
  }
#endif

  handle.destroy();
}

TEST_CASE("-----histgram_fp32_function_test-----") {
  for (auto size : testSize) {
    printf("-----histgram fp32 test size %ld-----\n", size);
    int num_levels = 332;
    float lower_level = 0.1;
    float upper_level = 100.1f;

    std::vector<float> input(size, 1.0f);
    std::vector<int> output(num_levels, 0);
    cpu_base::random_vector(input);
    
    float bin_width = (upper_level - lower_level) / num_levels;

    histgram_test(input, output, num_levels, lower_level, upper_level);

    std::vector<int> expected_result(num_levels, 0);
#ifdef NVIDIA_PLATFORM
    float* d_input = nullptr;
    int* d_bins = nullptr;
    (cudaMalloc(&d_input, size * sizeof(float)));
    (cudaMalloc(&d_bins, num_levels * sizeof(int)));

    (cudaMemcpy(d_input, input.data(),
                          size * sizeof(float),
                          cudaMemcpyHostToDevice));
    (cudaMemset(d_bins, 0, num_levels * sizeof(int)));
    cuda_base::histogram_cuda(d_input, size, d_bins, num_levels, lower_level, upper_level, 1/bin_width, 0);
    cudaMemcpy(expected_result.data(), d_bins, num_levels * sizeof(int), cudaMemcpyDeviceToHost);
#else
    cpu_base::histgram(input, expected_result, num_levels, lower_level, upper_level);
#endif
    CHECK(ApproxEqual<int>(expected_result, output, 1E-4));
  }
}

TEST_CASE("-----histgram_fp16_function_test-----") {
  for (auto size : testSize) {
    printf("-----histgram fp16 test size %ld-----\n", size);
    int num_levels = 132;
    float lower_level = 0.1;
    float upper_level = 100.1f;

    std::vector<half> input(size, 1.0f);
    std::vector<int> output(num_levels, 0);
    cpu_base::random_vector(input);
    
    float bin_width = (upper_level - lower_level) / num_levels;

    histgram_test(input, output, num_levels, lower_level, upper_level);

    std::vector<int> expected_result(num_levels, 0);
// #ifdef NVIDIA_PLATFORM
//     cuda_base::histgram_test(input.data(), output.data(), num_levels, lower_level, upper_level, size);
// #else
    cpu_base::histgram(input, expected_result, num_levels, lower_level, upper_level);
// #endif
    CHECK(ApproxEqual<int>(expected_result, output, 1E-4));
  }
}