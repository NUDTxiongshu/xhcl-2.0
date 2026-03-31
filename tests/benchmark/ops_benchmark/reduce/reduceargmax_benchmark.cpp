#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define REDUCEARGMAX_FP32
// #define REDUCEARGMAX_FP16
// #define REDUCEARGMAX_INT8

#ifdef REDUCEARGMAX_FP32
TEST_CASE("testing reduceargmax fp32") {
  for (auto asize : testSizes) {
    auto size = asize;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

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
      std::vector<int> output(1, 0);
      cpu_base::random_vector(input);

      auto input_tensor = xhcl::tensor(handle, {size}, xhcl::type::FP32,
                                          xhcl::format_tag::DEFAULT);
      auto output_tensor = xhcl::tensor(handle, {1}, xhcl::type::INT32,
                                           xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::reduce reduceargmax(handle, xhcl::op_t::reduce_argmax,
                                        input_tensor, output_tensor);
      std::vector<int> compare_output(1, 0);
#ifdef NVIDIA_PLATFORM
      float* d_input = nullptr;
      int* d_output = nullptr;
      cudaMalloc(&d_input, size * sizeof(float));
      cudaMalloc(&d_output, 1 * sizeof(int));
      cudaMemcpy(d_input, input.data(), size * sizeof(int), cudaMemcpyHostToDevice);
      // cudaMemcpy(expected_result.data(), d_output, 1 * sizeof(int), cudaMemcpyDeviceToHost);
      b.run("reduceargmax_cuda_fp32", [&]() { cuda_base::reduce_argmax_cuda(d_input, size, d_output); });
#else  
      b.run("reduceargmax_cpu_fp32", [&]() { cpu_base::reduceargmax(input, compare_output); });
#endif
      b.run("reduceargmax_sycl_fp32", [&]() { reduceargmax.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef REDUCEARGMAX_FP16
TEST_CASE("testing reduceargmax fp16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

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
      std::vector<int> output(1, 0);
      cpu_base::random_vector(input);

      auto input_tensor = xhcl::tensor(handle, {size}, xhcl::type::FP16,
                                          xhcl::format_tag::DEFAULT);
      auto output_tensor = xhcl::tensor(handle, {1}, xhcl::type::INT32,
                                           xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::reduce reduceargmax(handle, xhcl::op_t::forward,
                                        input_tensor, output_tensor);
#ifdef CPU_BENCHMARK
      std::vector<int> compare_output(1, 0);
      b.run("reduceargmax_cpu", [&]() { cpu_base::reduceargmax(input, compare_output); });
#endif
      b.run("reduceargmax_sycl_gpu_fp16", [&]() { reduceargmax.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef REDUCEARGMAX_INT8
TEST_CASE("testing reduceargmax int8") {
  for (auto asize : testSizes) {
    auto size = asize * 2;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      std::string data_str = data_size_calc(size, sizeof(int8_t));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("int8_t")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<int8_t> input(size, 0);
      std::vector<int> output(1, 0);
      cpu_base::random_vector(input);

      auto input_tensor = xhcl::tensor(handle, {size}, xhcl::type::INT8,
                                          xhcl::format_tag::DEFAULT);
      auto output_tensor = xhcl::tensor(handle, {1}, xhcl::type::INT32,
                                           xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::reduce reduceargmax(handle, xhcl::op_t::reduce_argmax,
                                        input_tensor, output_tensor);
#ifdef CPU_BENCHMARK
      std::vector<int> compare_output(1, 0);
      b.run("reduceargmax_cpu", [&]() { cpu_base::reduceargmax(input, compare_output); });
#endif
      b.run("reduceargmax_sycl_gpu_int8", [&]() { reduceargmax.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif
