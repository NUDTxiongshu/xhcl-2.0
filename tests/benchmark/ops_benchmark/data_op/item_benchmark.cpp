#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;

TEST_CASE("testing item fp32") {
  for (int loop = 0; loop < 10; loop++) {
    SUBCASE(("test_size is :" + std::to_string(1)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(1, sizeof(float));
      b.title("item size :" + std::to_string(1) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input(1, 1.0f);
      std::vector<float> output(1, 0.0f);

      auto input_tensor =
          xhcl::tensor(handle, input.data(), {1}, xhcl::type::FP32,
                       xhcl::format_tag::DEFAULT);

      std::vector<float> compare_output(1, 0.0f);
      b.run("item_cpu_fp32",
            [&]() { compare_output[0] = cpu_base::item(input); });

      b.run("item_sycl_fp32", [&]() {
        output[0] = *static_cast<float*>(xhcl::item(input_tensor));
      });
      handle.sync();
    }
  }
}

TEST_CASE("testing item fp16") {
  for (int loop = 0; loop < 10; loop++) {
    SUBCASE(("test_size is :" + std::to_string(1)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string data_str = data_size_calc(1, sizeof(half));
      b.title("item size :" + std::to_string(1) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<half> input(1, 1.0f);
      std::vector<half> output(1, 0.0f);

      auto input_tensor =
          xhcl::tensor(handle, input.data(), {1}, xhcl::type::FP16,
                       xhcl::format_tag::DEFAULT);

      std::vector<float> compare_output(1, 0.0f);
      b.run("item_cpu_fp16",
            [&]() { compare_output[0] = cpu_base::item(input); });

      b.run("item_sycl_fp16", [&]() {
        output[0] = *static_cast<float*>(xhcl::item(input_tensor));
      });
      handle.sync();
    }
  }
}
