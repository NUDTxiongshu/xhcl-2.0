#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define REDUCEAND_INT32
// #define REDUCEAND_INT16
// #define REDUCEAND_INT8

#ifdef REDUCEAND_INT32
TEST_CASE("testing reduceand int32") {
  for (auto asize : testSizes) {
    auto size = asize;
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      std::string data_str = data_size_calc(size, sizeof(int));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("int")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);
      // printf("HQ = %d, %d, %d, %d, %d", -3 && 2, -4 && 3, 0 && 1,  0 && 0, 0 && -1);
      xhcl::handle handle;
      std::vector<int> input(size, 0);
      std::vector<int> output(1, 0);
      cpu_base::random_vector(input);

      auto input_tensor = xhcl::tensor(handle, {size}, xhcl::type::INT32,
                                          xhcl::format_tag::DEFAULT);
      auto output_tensor = xhcl::tensor(handle, {1}, xhcl::type::INT32,
                                           xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::reduce reduceand(handle, xhcl::op_t::reduce_and,
                                        input_tensor, output_tensor);
#ifdef NVIDIA_PLATFORM
    int* d_input = nullptr;
    int* d_output = nullptr;
    cudaMalloc(&d_input, size * sizeof(int));
    cudaMalloc(&d_output, 1 * sizeof(int));
    cudaMemcpy(d_input, input.data(), size * sizeof(int), cudaMemcpyHostToDevice);
    b.run("reduceand_gpu_int32", [&]() { cuda_base::reduce_and_cuda(d_input, size, d_output); });
    // cudaMemcpy(expected_result.data(), d_output, 1 * sizeof(int), cudaMemcpyDeviceToHost);
#else
      std::vector<int> compare_output(1, 0.0f);
      b.run("reduceand_cpu_int32", [&]() { cpu_base::reduceand(input, compare_output); });
#endif

      b.run("reduceand_sycl_int32", [&]() { reduceand.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef REDUCEAND_INT16
TEST_CASE("testing reduceand int16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      std::string data_str = data_size_calc(size, sizeof(int16_t));
      b.title("element num: " + std::to_string(size) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<int16_t> input(size, 0);
      std::vector<int16_t> output(1, 0);
      cpu_base::random_vector(input);

      auto input_tensor = xhcl::tensor(handle, {size}, xhcl::type::INT16,
                                          xhcl::format_tag::DEFAULT);
      auto output_tensor = xhcl::tensor(handle, {1}, xhcl::type::INT16,
                                           xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::reduce reduceand(handle, xhcl::op_t::forward,
                                        input_tensor, output_tensor);
#ifdef CPU_BENCHMARK
      std::vector<int16_t> compare_output(1, 0);
      b.run("reduceand_cpu", [&]() { cpu_base::reduceand(input, compare_output); });
#endif
      b.run("reduceand_sycl_gpu_int16", [&]() { reduceand.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef REDUCEAND_INT8
TEST_CASE("testing reduceand int8") {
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
      std::vector<int8_t> output(1, 0);
      cpu_base::random_vector(input);

      auto input_tensor = xhcl::tensor(handle, {size}, xhcl::type::INT8,
                                          xhcl::format_tag::DEFAULT);
      auto output_tensor = xhcl::tensor(handle, {1}, xhcl::type::INT8,
                                           xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::reduce reduceand(handle, xhcl::op_t::reduce_and,
                                        input_tensor, output_tensor);
#ifdef CPU_BENCHMARK
      std::vector<int8_t> compare_output(1, 0);
      b.run("reduceand_cpu", [&]() { cpu_base::reduceand(input, compare_output); });
#endif
      b.run("reduceand_sycl_gpu_int8", [&]() { reduceand.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif
