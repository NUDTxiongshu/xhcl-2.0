#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<std::vector<int64_t>> input_shape1;

TEST_CASE("testing contiguous fp32") {
  for (auto shape : input_shape1) {
    auto size = 1;
    for (int i = 0; i < shape.size(); i++) {
      size *= shape[i];
    }
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("contiguous size :" + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input(size, 1.0f);
      cpu_base::random_vector(input);
      auto input_ftag = xhcl::format_tag::NCHW;
      auto output_ftag = xhcl::format_tag::NHWC;
      auto input_tensor =
          xhcl::tensor(handle, input.data(), shape, xhcl::type::FP32,
                       xhcl::format_tag::NCHW);

      b.run("contiguous_cpu_fp32", [&]() {
        auto expected_result =
            cpu_base::contiguous(input, shape, input_ftag, output_ftag);
      });

      b.run("contiguous_sycl_fp32", [&]() {
        auto output_tensor =
            xhcl::contiguous(handle, input_tensor, output_ftag);
      });
      handle.sync();
    }
  }
}

TEST_CASE("testing contiguous fp16") {
  for (auto shape : input_shape1) {
    auto size = 1;
    for (int i = 0; i < shape.size(); i++) {
      size *= shape[i];
    }
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(half));
      b.title("contiguous size :" + std::to_string(size) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input(size, 1.0f);
      cpu_base::random_vector(input);
      auto input_ftag = xhcl::format_tag::NCHW;
      auto output_ftag = xhcl::format_tag::NHWC;
      auto input_tensor =
          xhcl::tensor(handle, input.data(), shape, xhcl::type::FP16,
                       xhcl::format_tag::NCHW);

      b.run("contiguous_cpu_fp16", [&]() {
        auto expected_result =
            cpu_base::contiguous(input, shape, input_ftag, output_ftag);
      });

      b.run("contiguous_sycl_fp16", [&]() {
        auto output_tensor =
            xhcl::contiguous(handle, input_tensor, output_ftag);
      });
      handle.sync();
    }
  }
}
