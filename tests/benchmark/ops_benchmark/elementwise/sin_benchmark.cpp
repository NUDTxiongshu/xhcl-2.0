#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define SIN_FP32
// #define SIN_FP16

#ifdef SIN_FP32
TEST_CASE("testing sin fp32") {
  for (auto asize : testSizes) {
    auto size = asize / 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);
      xhcl::handle handle;
      std::vector<float> input(size, 0.0f);
      std::vector<float> output(size, 0.0f);
      cpu_base::random_vector(input, 10);

      auto input_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, xhcl::type::FP32,
                       xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, xhcl::type::FP32,
                       xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);
      xhcl::ops::elementwise sin(handle, xhcl::op_t::sin, input_tensor,
                                 input_tensor, output_tensor);

      std::vector<float> compare_output(size, 0.0f);
#ifdef NVIDIA_PLATFORM
      float* d_input;
      float* d_output;
      cudaMalloc(&d_input, size * sizeof(float));
      cudaMalloc(&d_output, size * sizeof(float));
      cudaMemcpy(d_input, input.data(), size * sizeof(float), cudaMemcpyHostToDevice);
      b.run("sin_cuda_fp32", [&]() { cuda_base::sin_cuda(d_input, d_output, size); });
#else
      b.run("sin_cpu_fp32", [&]() { cpu_base::sin(input, compare_output); });
#endif
      b.run("sin_sycl_gpu_fp32", [&]() { sin.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef SIN_FP16
TEST_CASE("testing sin fp16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(half));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input(size, 0.0f);
      std::vector<half> output(size, 0.0f);
      cpu_base::random_vector(input, 10);

      auto input_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, xhcl::type::FP16,
                       xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, xhcl::type::FP16,
                       xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::elementwise sin(handle, xhcl::op_t::sin, input_tensor,
                                 input_tensor, output_tensor);
#ifdef CPU_BENCHMARK
      std::vector<half> compare_output(size, 0.0f);
      b.run("sin_cpu_fp16", [&]() { cpu_base::sin(input, compare_output); });
#endif
      b.run("sin_sycl_gpu_fp16", [&]() { sin.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif
