#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<std::vector<int64_t>> input_shape3;

TEST_CASE("testing stack fp32") {
  for (auto shape : input_shape3) {
    auto size = 1;
    for (int i = 0; i < shape.size(); i++) {
      size *= shape[i];
    }
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(float));
      b.title("stack size :" + std::to_string(size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      int dim = 0;
      std::vector<float> input0(size, 1.0f);
      std::vector<float> input1(size, 1.0f);
      auto input0_tensor =
          xhcl::tensor(handle, input0.data(), shape, xhcl::type::FP32,
                       xhcl::format_tag::CHW);
      auto input1_tensor =
          xhcl::tensor(handle, input1.data(), shape, xhcl::type::FP32,
                       xhcl::format_tag::CHW);

      b.run("clone_cpu_fp32", [&]() {
        std::vector<float> compare_input =
            cpu_base::stack(input0, input1, shape, dim);
      });

      b.run("clone_sycl_fp32", [&]() {
        auto output_tensor =
            xhcl::stack(handle, input0_tensor, input1_tensor, dim);
      });
      handle.sync();
    }
  }
}

TEST_CASE("testing stack fp16") {
  for (auto shape : input_shape3) {
    auto size = 1;
    for (int i = 0; i < shape.size(); i++) {
      size *= shape[i];
    }
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(size, sizeof(half));
      b.title("stack size :" + std::to_string(size) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      int dim = 0;
      std::vector<half> input0(size, 1.0f);
      std::vector<half> input1(size, 1.0f);
      auto input0_tensor =
          xhcl::tensor(handle, input0.data(), shape, xhcl::type::FP16,
                       xhcl::format_tag::CHW);
      auto input1_tensor =
          xhcl::tensor(handle, input1.data(), shape, xhcl::type::FP16,
                       xhcl::format_tag::CHW);

      b.run("clone_cpu_fp16", [&]() {
        std::vector<half> compare_input =
            cpu_base::stack(input0, input1, shape, dim);
      });

      b.run("clone_sycl_fp16", [&]() {
        auto output_tensor =
            xhcl::stack(handle, input0_tensor, input1_tensor, dim);
      });
      handle.sync();
    }
  }
}
