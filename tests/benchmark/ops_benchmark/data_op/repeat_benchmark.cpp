#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<std::vector<int64_t>> input_shape2;

TEST_CASE("testing repeat fp32") {
  for (auto shape : input_shape2) {
    auto size = 1;
    for (int i = 0; i < shape.size(); i++) {
      size *= shape[i];
    }
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("repeat size :" + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input(size, 1.0f);
      std::vector<int> repeats = {1, 2, 3, 2};
      auto input_tensor =
          xhcl::tensor(handle, input.data(), shape, xhcl::type::FP32,
                       xhcl::format_tag::NCHW);

      b.run("clone_cpu_fp32", [&]() {
        std::vector<float> expected_result =
            cpu_base::repeat(input, shape, repeats);
      });

      b.run("clone_sycl_fp32", [&]() {
        auto output_tensor = xhcl::repeat(handle, input_tensor, repeats);
      });
      handle.sync();
    }
  }
}

TEST_CASE("testing repeat fp16") {
  for (auto shape : input_shape2) {
    auto size = 1;
    for (int i = 0; i < shape.size(); i++) {
      size *= shape[i];
    }
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(half));
      b.title("repeat size :" + std::to_string(size) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input(size, 1.0f);
      std::vector<int> repeats = {1, 2, 3, 2};
      auto input_tensor =
          xhcl::tensor(handle, input.data(), shape, xhcl::type::FP16,
                       xhcl::format_tag::NCHW);

      b.run("clone_cpu_fp16", [&]() {
        std::vector<half> expected_result =
            cpu_base::repeat(input, shape, repeats);
      });

      b.run("clone_sycl_fp16", [&]() {
        auto output_tensor = xhcl::repeat(handle, input_tensor, repeats);
      });
      handle.sync();
    }
  }
}
