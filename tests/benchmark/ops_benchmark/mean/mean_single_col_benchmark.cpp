#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<int32_t> testSizes;

TEST_CASE("testing mean_single_col") {
  for (auto size : testSizes) {
    SUBCASE(("test_size is :" + std::to_string(size)).c_str()) {
      ankerl::nanobench::Bench b;
      ankerl::nanobench::Rng rng;

      b.title("mean_single_col size :" +
              std::to_string(size * 4 / 1024 / 1024) + "MB")
          .unit("float")
          .warmup(warmup)
          .relative(true)
          .minEpochIterations(epochs);
      b.performanceCounters(true);

      xhcl::handle handle;
      std::vector<float> input;
      while (input.size() < size) {
        input.push_back(rng());
      }

      // TODO(wangpei): multiple shape support
      int64_t col = 10;
      int64_t row = (size + col - 1) / col;
      std::vector<float> output(1, 0.0f);
      std::vector<float> compare_output(1, 0.0f);
      xhcl::dim dimension = 5;

      auto input_tensor =
          xhcl::tensor(handle, {1, row, col, 1}, xhcl::type::FP32,
                          xhcl::format_tag::NCHW);
      auto output_tensor = xhcl::tensor(handle, {1}, xhcl::type::FP32,
                                           xhcl::format_tag::NCHW);
      xhcl::memcpy_h2d(input.data(), input_tensor);

      xhcl::ops::mean mean_singledim_col(
          handle, xhcl::op_t::single_dim_col, input_tensor, output_tensor,
          dimension);

      b.run("mean_single_col_cpu", [&]() {
        cpu_base::mean_single_col(input, compare_output, row, col, &dimension);
      });
      b.run("mean_single_col_sycl_gpu", [&]() { mean_singledim_col.run(); });
      handle.sync();

      xhcl::memcpy_d2h(output_mem, output.data());

      handle.destroy();
    }
  }
}
