#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define POW_FP32
#define POW_FP16

#ifdef POW_FP32
TEST_CASE("testing pow fp32") {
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
      std::vector<float> input0(size, 0.0f);
      std::vector<float> input1(size, 0.0f);
      std::vector<float> output(size, 0.0f);
      cpu_base::random_vector(input0, 10);
      cpu_base::random_vector(input1, 10);

      auto input0_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);
      auto input1_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP32, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input0.data(), input0_tensor);
      xhcl::memcpy_h2d(input1.data(), input1_tensor);

      xhcl::ops::elementwise pow(handle, xhcl::op_t::pow, input0_tensor,
                                    input1_tensor, output_tensor);

      std::vector<float> compare_output(size, 0.0f);
      b.run("pow_cpu_fp32",
            [&]() { cpu_base::pow(input0, input1, compare_output); });

      b.run("pow_sycl_gpu_fp32", [&]() { pow.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef POW_FP16
TEST_CASE("testing pow fp32") {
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
      std::vector<half> input0(size, 0.0f);
      std::vector<half> input1(size, 0.0f);
      std::vector<half> output(size, 0.0f);
      cpu_base::random_vector(input0, 10);
      cpu_base::random_vector(input1, 10);

      auto input0_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);
      auto input1_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);
      auto output_tensor =
          xhcl::tensor(handle, {static_cast<xhcl::dim>(size)},
                          xhcl::type::FP16, xhcl::format_tag::DEFAULT);

      xhcl::memcpy_h2d(input0.data(), input0_tensor);
      xhcl::memcpy_h2d(input1.data(), input1_tensor);

      xhcl::ops::elementwise pow(handle, xhcl::op_t::pow, input0_tensor,
                                    input1_tensor, output_tensor);

      std::vector<half> compare_output(size, 0.0f);
      b.run("pow_cpu_fp16",
            [&]() { cpu_base::pow(input0, input1, compare_output); });

      b.run("pow_sycl_gpu_fp16", [&]() { pow.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif
