#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define HISTGRAM_FP32
// #define HISTGRAM_FP16

#ifdef HISTGRAM_FP32
TEST_CASE("testing histgram fp32") {
  for (auto asize : testSizes) {
    auto size = asize / 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("size: " + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      int num_levels = 256;
      float lower_level = 0.1;
      float upper_level = 100.1f;

      std::vector<float> input(size, 1.0f);
      std::vector<int> output(num_levels, 0);
      std::vector<int> comapre_output(num_levels, 0);
      cpu_base::random_vector(input);
      
      float bin_width = (upper_level - lower_level) / num_levels;

      int i_size = input.size();

      auto i_tensor = xhcl::tensor(handle, input.data(), {i_size}, xhcl::type::FP32,
          xhcl::format_tag::DEFAULT);
      auto o_tensor =
          xhcl::tensor(handle, output.data(), {num_levels}, xhcl::type::INT32,
                          xhcl::format_tag::DEFAULT);

      xhcl::ops::histgram histgram(handle, xhcl::op_t::histgram, i_tensor,
                                    o_tensor, num_levels, lower_level, upper_level);
#ifdef NVIDIA_PLATFORM
    float* d_input = nullptr;
    int* d_bins = nullptr;
    (cudaMalloc(&d_input, size * sizeof(float)));
    (cudaMalloc(&d_bins, num_levels * sizeof(int)));

    (cudaMemcpy(d_input, input.data(),
                          size * sizeof(float),
                          cudaMemcpyHostToDevice));
    (cudaMemset(d_bins, 0, num_levels * sizeof(int)));
    b.run("histgram_cuda_fp32", [&]() { cuda_base::histogram_cuda(d_input, size, d_bins, num_levels, lower_level, upper_level, 1/bin_width, 0); });
#else
      b.run("histgram_cpu_fp32", [&]() { cpu_base::histgram(input, comapre_output, num_levels, lower_level, upper_level); });
#endif
      b.run("histgram_sycl_gpu_fp32", [&]() { histgram.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif


#ifdef HISTGRAM_FP16
TEST_CASE("testing histgram fp16") {
  for (auto asize : testSizes) {
    auto size = asize / 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(half));
      b.title("size: " + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      int num_levels = 256;
      float lower_level = 0.1;
      float upper_level = 100.1f;

      std::vector<half> input(size, 1.0f);
      std::vector<int> output(num_levels, 0);
      std::vector<int> comapre_output(num_levels, 0);
      cpu_base::random_vector(input);
      
      float bin_width = (upper_level - lower_level) / num_levels;

      int i_size = input.size();

      auto i_tensor = xhcl::tensor(handle, input.data(), {i_size},
          xhcl::type::FP16,
          xhcl::format_tag::DEFAULT);
      auto o_tensor =
          xhcl::tensor(handle, output.data(), {num_levels}, xhcl::type::INT32,
                          xhcl::format_tag::DEFAULT);

      xhcl::ops::histgram histgram(handle, xhcl::op_t::histgram, i_tensor,
                                    o_tensor, num_levels, lower_level, upper_level);
#ifdef CPU_BENCHMARK
      b.run("histgram_cpu_fp16", [&]() { cpu_base::histgram(input, comapre_output, num_levels, lower_level, upper_level) });
#endif
      b.run("histgram_sycl_gpu_fp16", [&]() { histgram.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif