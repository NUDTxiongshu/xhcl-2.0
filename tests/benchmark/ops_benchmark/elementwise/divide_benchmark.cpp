#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define DIVIDE_FP32
#define DIVIDE_FP16

#ifdef DIVIDE_FP32
TEST_CASE("testing divide_ fp32") {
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
      cpu_base::random_vector(output, 10);
      std::vector<float> compare_output = output;

      auto input_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, xhcl::type::FP32,
                       xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, xhcl::type::FP32,
                       xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);
      xhcl::memcpy_h2d(output.data(), output_tensor);

      xhcl::ops::elementwise divide_(handle, xhcl::op_t::divide_, input_tensor,
                                     input_tensor, output_tensor);

      b.run("divide_cpu_fp32",
            [&]() { cpu_base::divide_(input, compare_output); });

      b.run("divide_sycl_gpu_fp32", [&]() { divide_.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef DIVIDE_FP16
TEST_CASE("testing divide_ fp16") {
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
      cpu_base::random_vector(output, 10);
      std::vector<half> compare_output = output;

      auto input_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, xhcl::type::FP16,
                       xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)}, xhcl::type::FP16,
                       xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input.data(), input_tensor);
      xhcl::memcpy_h2d(output.data(), output_tensor);

      xhcl::ops::elementwise divide_(handle, xhcl::op_t::divide_, input_tensor,
                                     input_tensor, output_tensor);

      b.run("divide_cpu_fp16",
            [&]() { cpu_base::divide_(input, compare_output); });

      b.run("divide_sycl_gpu_fp16", [&]() { divide_.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif
