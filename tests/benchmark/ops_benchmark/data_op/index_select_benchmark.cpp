#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
extern std::vector<std::vector<int64_t>> input_shape0;

#define INDEX_SELECT_FP32
#define INDEX_SELECT_FP16

#ifdef INDEX_SELECT_FP32
TEST_CASE("testing index_select fp32") {
  for (auto data_shape : input_shape0) {
    int input_size = 1;
    for (int i = 0; i < data_shape.size(); i++) {
      input_size *= data_shape[i];
    }
    size_t dim = 2;
    xhcl::dims input_shape0 = data_shape;
    std::vector<int64_t> index;
    for (int i = 0; i < input_shape0[dim] / 2; i++) {
      index.push_back(i);
    }
    xhcl::dims output_shape = data_shape;
    output_shape[dim] = index.size();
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
      b.title("index_select shape: " + shape_str +
              " elem size: " + std::to_string(output_size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::type data_type = xhcl::type::FP32;
      xhcl::format_tag format = xhcl::format_tag::NCHW;

      std::vector<float> input(input_size, 1.0f);
      std::vector<float> output(output_size, 0.0f);

      xhcl::handle handle;
      auto input_tensor =
          xhcl::tensor(handle, input.data(), input_shape0, data_type, format);
      auto output_tensor =
          xhcl::tensor(handle, output_shape, data_type, format);

      std::vector<float> compare_output(output_size, 0.0f);
      b.run("index_select_cpu_fp32", [&]() {
        compare_output =
            cpu_base::index_select(input, input_shape0, dim, index);
      });

      b.run("index_select_sycl_fp32", [&]() {
        xhcl::index_select(handle, input_tensor, output_tensor, dim, index);
      });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef INDEX_SELECT_FP16
TEST_CASE("testing index_select fp16") {
  for (auto data_shape : input_shape0) {
    data_shape[1] *= 2;
    int input_size = 1;
    for (int i = 0; i < data_shape.size(); i++) {
      input_size *= data_shape[i];
    }
    size_t dim = 2;
    xhcl::dims input_shape0 = data_shape;
    std::vector<int64_t> index;
    for (int i = 0; i < input_shape0[dim] / 2; i++) {
      index.push_back(i);
    }
    xhcl::dims output_shape = data_shape;
    output_shape[dim] = index.size();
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
      b.title("index_select shape: " + shape_str +
              " elem size: " + std::to_string(output_size) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::type data_type = xhcl::type::FP16;
      xhcl::format_tag format = xhcl::format_tag::NCHW;

      std::vector<half> input(input_size, 1.0f);
      std::vector<half> output(output_size, 0.0f);

      xhcl::handle handle;
      auto input_tensor =
          xhcl::tensor(handle, input.data(), input_shape0, data_type, format);
      auto output_tensor =
          xhcl::tensor(handle, output_shape, data_type, format);

      std::vector<half> compare_output(output_size, 0.0f);
      b.run("index_select_cpu_fp16", [&]() {
        compare_output =
            cpu_base::index_select(input, input_shape0, dim, index);
      });

      b.run("index_select_sycl_fp16", [&]() {
        xhcl::index_select(handle, input_tensor, output_tensor, dim, index);
      });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif
