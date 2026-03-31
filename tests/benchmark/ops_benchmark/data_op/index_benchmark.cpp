#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<std::vector<int64_t>> input_shape0;

#define INDEX_FP32
#define INDEX_FP16

#ifdef INDEX_FP32
TEST_CASE("testing index fp32") {
  for (auto shape : input_shape0) {
    std::vector<int> chosen_n_idx = {0};
    std::vector<int> chosen_c_idx = {0};
    std::vector<int> chosen_h_idx = {10, 20};
    std::vector<int> chosen_w_idx = {10, 20};
    int input_size = 1;
    for (int i = 0; i < shape.size(); i++) {
      input_size *= shape[i];
    }
    xhcl::dims output_shape = {static_cast<int64_t>(chosen_n_idx.size()),
                               static_cast<int64_t>(chosen_c_idx.size()),
                               static_cast<int64_t>(chosen_h_idx.size()),
                               static_cast<int64_t>(chosen_w_idx.size())};
    size_t output_size = 1;
    for (int i = 0; i < output_shape.size(); i++) {
      output_size *= output_shape[i];
    }
    SUBCASE(("test_size is :" + std::to_string(output_size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string shape_str = "[" + std::to_string(output_shape[0]) + ", " +
                              std::to_string(output_shape[1]) + ", " +
                              std::to_string(output_shape[2]) + ", " +
                              std::to_string(output_shape[3]) + "]";
      std::string data_str = data_size_calc(output_size, sizeof(float));
      b.title("index shape: " + shape_str +
              " elem size: " + std::to_string(output_size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      xhcl::type data_type = xhcl::type::FP32;
      xhcl::format_tag format = xhcl::format_tag::NCHW;
      std::vector<float> input(input_size, 1.0f);
      auto input_tensor =
          xhcl::tensor(handle, input.data(), shape, data_type, format);

      b.run("index_cpu_fp32", [&]() {
        std::vector<float> compare_output =
            cpu_base::index(input, shape, chosen_n_idx, chosen_c_idx,
                            chosen_h_idx, chosen_w_idx);
      });

      b.run("index_sycl_fp32", [&]() {
        auto output_tensor = xhcl::index(
            handle, input_tensor,
            {chosen_n_idx, chosen_c_idx, chosen_h_idx, chosen_w_idx});
      });
      handle.sync();
    }
  }
}
#endif

#ifdef INDEX_FP16
TEST_CASE("testing index fp16") {
  for (auto shape : input_shape0) {
    std::vector<int> chosen_n_idx = {0};
    std::vector<int> chosen_c_idx = {0};
    std::vector<int> chosen_h_idx = {10, 20};
    std::vector<int> chosen_w_idx = {10, 20};
    int input_size = 1;
    for (int i = 0; i < shape.size(); i++) {
      input_size *= shape[i];
    }
    xhcl::dims output_shape = {static_cast<int64_t>(chosen_n_idx.size()),
                               static_cast<int64_t>(chosen_c_idx.size()),
                               static_cast<int64_t>(chosen_h_idx.size()),
                               static_cast<int64_t>(chosen_w_idx.size())};
    size_t output_size = 1;
    for (int i = 0; i < output_shape.size(); i++) {
      output_size *= output_shape[i];
    }
    SUBCASE(("test_size is :" + std::to_string(output_size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string shape_str = "[" + std::to_string(output_shape[0]) + ", " +
                              std::to_string(output_shape[1]) + ", " +
                              std::to_string(output_shape[2]) + ", " +
                              std::to_string(output_shape[3]) + "]";
      std::string data_str = data_size_calc(output_size, sizeof(half));
      b.title("index shape: " + shape_str +
              " elem size: " + std::to_string(output_size) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::handle handle;
      xhcl::type data_type = xhcl::type::FP16;
      xhcl::format_tag format = xhcl::format_tag::NCHW;
      std::vector<half> input(input_size, 1.0f);
      auto input_tensor =
          xhcl::tensor(handle, input.data(), shape, data_type, format);

      b.run("index_cpu_fp16", [&]() {
        std::vector<half> compare_output =
            cpu_base::index(input, shape, chosen_n_idx, chosen_c_idx,
                            chosen_h_idx, chosen_w_idx);
      });

      b.run("index_sycl_fp16", [&]() {
        auto output_tensor = xhcl::index(
            handle, input_tensor,
            {chosen_n_idx, chosen_c_idx, chosen_h_idx, chosen_w_idx});
      });
      handle.sync();
    }
  }
}
#endif
