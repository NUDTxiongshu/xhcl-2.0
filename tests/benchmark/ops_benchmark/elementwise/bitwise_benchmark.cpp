#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define bitwise_and_test
// #define bitwise_or_test
// #define bitwise_xor_test
// #define bitwise_not_test
// #define bitwise_shift_left_test
// #define bitwise_shift_right_test

#ifdef bitwise_and_test
TEST_CASE("testing bitwise_and") {
  for (auto size : testSizes) {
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

      xhcl::handle handle;
      std::vector<int> input0;
      std::vector<int> input1;
      while (input0.size() < size) {
        input0.push_back(rng());
        input1.push_back(rng());
      }
      std::vector<int> output(size, 0);

      auto input0_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);
      auto input1_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input0.data(), input0_tensor);
      xhcl::memcpy_h2d(input1.data(), input1_tensor);

      xhcl::ops::elementwise bitwise_and(handle, xhcl::op_t::bitwise_and,
                                            input0_tensor, input1_tensor,
                                            output_tensor);
      std::vector<int> compare_output(size, 0);
#ifdef NVIDIA_PLATFORM
      int* d_input0;
      int* d_input1;
      int* d_output;
      cudaMalloc(&d_input0, size * sizeof(int));
      cudaMalloc(&d_input1, size * sizeof(int));
      cudaMalloc(&d_output, size * sizeof(int));
      cudaMemcpy(d_input0, input0.data(), size * sizeof(int), cudaMemcpyHostToDevice);
      cudaMemcpy(d_input1, input1.data(), size * sizeof(int), cudaMemcpyHostToDevice);
      b.run("bitwise_and_cuda", [&]() { cuda_base::bitwise_and_cuda(d_input0, d_input1, d_output, size); });
#else
      b.run("bitwise_and_cpu",
            [&]() { cpu_base::bitwise_and(input0, input1, compare_output); });
#endif
      b.run("bitwise_and_sycl", [&]() { bitwise_and.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef bitwise_or_test
TEST_CASE("testing bitwise_or") {
  for (auto size : testSizes) {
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

      xhcl::handle handle;
      std::vector<int> input0;
      std::vector<int> input1;
      while (input0.size() < size) {
        input0.push_back(rng());
        input1.push_back(rng());
      }
      std::vector<int> output(size, 0);

      auto input0_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);
      auto input1_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input0.data(), input0_tensor);
      xhcl::memcpy_h2d(input1.data(), input1_tensor);

      xhcl::ops::elementwise bitwise_or(handle, xhcl::op_t::bitwise_or,
                                            input0_tensor, input1_tensor,
                                            output_tensor);
#ifdef CPU_BENCHMARK
      std::vector<int> compare_output(size, 0);
      b.run("bitwise_or_cpu",
            [&]() { cpu_base::bitwise_or(input0, input1, compare_output); });
#endif
      b.run("bitwise_or_sycl_gpu", [&]() { bitwise_or.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef bitwise_xor_test
TEST_CASE("testing bitwise_xor") {
  for (auto size : testSizes) {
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

      xhcl::handle handle;
      std::vector<int> input0;
      std::vector<int> input1;
      while (input0.size() < size) {
        input0.push_back(rng());
        input1.push_back(rng());
      }
      std::vector<int> output(size, 0);

      auto input0_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);
      auto input1_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input0.data(), input0_tensor);
      xhcl::memcpy_h2d(input1.data(), input1_tensor);

      xhcl::ops::elementwise bitwise_xor(handle, xhcl::op_t::bitwise_xor,
                                            input0_tensor, input1_tensor,
                                            output_tensor);
#ifdef CPU_BENCHMARK
      std::vector<int> compare_output(size, 0);
      b.run("bitwise_xor_cpu",
            [&]() { cpu_base::bitwise_xor(input0, input1, compare_output); });
#endif
      b.run("bitwise_xor_sycl_gpu", [&]() { bitwise_xor.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef bitwise_not_test
TEST_CASE("testing bitwise_not") {
  for (auto size : testSizes) {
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

      xhcl::handle handle;
      std::vector<int> input0;
      std::vector<int> input1;
      while (input0.size() < size) {
        input0.push_back(rng());
        input1.push_back(rng());
      }
      std::vector<int> output(size, 0);

      auto input0_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);
      auto input1_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input0.data(), input0_tensor);
      xhcl::memcpy_h2d(input1.data(), input1_tensor);

      xhcl::ops::elementwise bitwise_not(handle, xhcl::op_t::bitwise_not,
                                            input0_tensor, input1_tensor,
                                            output_tensor);
#ifdef CPU_BENCHMARK
      std::vector<int> compare_output(size, 0);
      b.run("bitwise_not_cpu",
            [&]() { cpu_base::bitwise_not(input0, input1, compare_output); });
#endif
      b.run("bitwise_not_sycl_gpu", [&]() { bitwise_not.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef bitwise_shift_left_test
TEST_CASE("testing bitwise_shift_left") {
  for (auto size : testSizes) {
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

      xhcl::handle handle;
      std::vector<int> input0;
      std::vector<int> input1;
      while (input0.size() < size) {
        input0.push_back(rng());
        input1.push_back(rng());
      }
      std::vector<int> output(size, 0);

      auto input0_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);
      auto input1_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input0.data(), input0_tensor);
      xhcl::memcpy_h2d(input1.data(), input1_tensor);
      int alpha = 1;
      xhcl::ops::elementwise bitwise_shift_left(handle, xhcl::op_t::bitwise_shift_left,
                                            input0_tensor, input1_tensor,
                                            output_tensor , (void*)(&alpha));
#ifdef CPU_BENCHMARK
      std::vector<int> compare_output(size, 0);
      b.run("bitwise_shift_left_cpu",
            [&]() { cpu_base::bitwise_shift_left(input0, input1, compare_output, alpha); });
#endif
      b.run("bitwise_shift_left_sycl_gpu", [&]() { bitwise_shift_left.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef bitwise_shift_right_test
TEST_CASE("testing bitwise_shift_right") {
  for (auto size : testSizes) {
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

      xhcl::handle handle;
      std::vector<int> input0;
      std::vector<int> input1;
      while (input0.size() < size) {
        input0.push_back(rng());
        input1.push_back(rng());
      }
      std::vector<int> output(size, 0);

      auto input0_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);
      auto input1_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::INT32, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input0.data(), input0_tensor);
      xhcl::memcpy_h2d(input1.data(), input1_tensor);
      int alpha = 1;
      xhcl::ops::elementwise bitwise_shift_right(handle, xhcl::op_t::bitwise_shift_right,
                                            input0_tensor, input1_tensor,
                                            output_tensor , (void*)(&alpha));
#ifdef CPU_BENCHMARK
      std::vector<int> compare_output(size, 0);
      b.run("bitwise_shift_right_cpu",
            [&]() { cpu_base::bitwise_shift_right(input0, input1, compare_output, alpha); });
#endif
      b.run("bitwise_shift_right_sycl_gpu", [&]() { bitwise_shift_right.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif