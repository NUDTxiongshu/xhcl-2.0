#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

TEST_CASE("testing clone fp32") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("clone size :" + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input(size, 1.0f);

      auto input_tensor =
          xhcl::tensor(handle, input.data(), {static_cast<xhcl::dim>(size)},
                       xhcl::type::FP32, xhcl::format_tag::NCHW);

      b.run("clone_cpu_fp32",
            [&]() { auto compare_output = cpu_base::clone(input); });

      b.run("clone_sycl_fp32",
            [&]() { auto output_tensor = xhcl::clone(handle, input_tensor); });
      handle.sync();
    }
  }
}

TEST_CASE("testing clone fp16") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(half));
      b.title("clone size :" + std::to_string(size) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input(size, 1.0f);

      auto input_tensor =
          xhcl::tensor(handle, input.data(), {static_cast<xhcl::dim>(size)},
                       xhcl::type::FP16, xhcl::format_tag::NCHW);

      b.run("clone_cpu_fp16",
            [&]() { auto compare_output = cpu_base::clone(input); });

      b.run("clone_sycl_fp16",
            [&]() { auto output_tensor = xhcl::clone(handle, input_tensor); });
      handle.sync();
    }
  }
}
