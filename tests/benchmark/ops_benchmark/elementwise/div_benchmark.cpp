#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

#define DIV_FP32
#define DIV_FP16

#ifdef DIV_FP32
TEST_CASE("testing div fp32") {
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

      for (int i = 0; i < size; i++) {
        if (input1[i] == 0.0f) {
          input1[i] = input1[i] + 0.01f;
        }
      }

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

      xhcl::ops::elementwise div(handle, xhcl::op_t::div, input0_tensor,
                                    input1_tensor, output_tensor);

      std::vector<float> compare_output(size, 0.0f);
      b.run("div_cpu_fp32",
            [&]() { cpu_base::div(input0, input1, compare_output); });

      b.run("div_sycl_gpu_fp32", [&]() { div.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef DIV_FP16
TEST_CASE("testing div fp16") {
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

      for (int i = 0; i < size; i++) {
        if (input1[i] == static_cast<half>(0.0)) {
          input1[i] = input1[i] + static_cast<half>(0.01);
        }
      }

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

      xhcl::ops::elementwise div(handle, xhcl::op_t::div, input0_tensor,
                                    input1_tensor, output_tensor);

      std::vector<half> compare_output(size, 0.0f);
      b.run("div_cpu_fp16",
            [&]() { cpu_base::div(input0, input1, compare_output); });

      b.run("div_sycl_gpu_fp16", [&]() { div.run(); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif
