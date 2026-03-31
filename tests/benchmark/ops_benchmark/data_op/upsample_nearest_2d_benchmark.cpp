#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
std::vector<std::vector<int64_t>> tessizes2 = {
    {1, 1, 8, 8},     {1, 1, 16, 16},   {1, 1, 24, 24},   {1, 1, 32, 32},
    {1, 1, 40, 40},   {1, 1, 48, 48},   {1, 1, 56, 56},   {1, 1, 64, 64},
    {1, 1, 72, 72},   {1, 1, 80, 80},   {1, 1, 88, 88},   {1, 1, 96, 96},
    {1, 1, 104, 104}, {1, 1, 112, 112}, {1, 1, 120, 120}, {1, 1, 128, 128}};

#define UPSAMPLE_NEAREST_2D_FP32
#define UPSAMPLE_NEAREST_2D_FP16

#ifdef UPSAMPLE_NEAREST_2D_FP32
TEST_CASE("testing upsample_nearest_2d fp32") {
  for (auto data_shape : tessizes2) {
    int input_size = 1;
    for (int i = 0; i < data_shape.size(); i++) {
      input_size *= data_shape[i];
    }
    float scal_factor = 2.0f;
    int scal_factor_i = static_cast<int>(scal_factor);
    xhcl::dims input_shape = data_shape;
    xhcl::dims output_shape = {data_shape[0], data_shape[1],
                                  data_shape[2] * scal_factor_i,
                                  data_shape[3] * scal_factor_i};
    size_t output_size = input_size * scal_factor_i * scal_factor_i;
    SUBCASE(("test_size is :" + std::to_string(output_size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string shape_str = "[" + std::to_string(output_shape[0]) + ", " +
                              std::to_string(output_shape[1]) + ", " +
                              std::to_string(output_shape[2]) + ", " +
                              std::to_string(output_shape[3]) + "]";
      std::string data_str = data_size_calc(output_size, sizeof(float));
      b.title("upsample_nearest_2d shape: " + shape_str +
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
          xhcl::tensor(handle, input.data(), input_shape, data_type, format);
      auto output_tensor =
          xhcl::tensor(handle, output_shape, data_type, format);

      std::vector<float> compare_output(output_size, 0.0f);
      b.run("upsample_nearest_2d_cpu_fp32", [&]() {
        compare_output =
            cpu_base::upsample_nearest_2d(input, input_shape, scal_factor);
      });

      b.run("upsample_nearest_2d_sycl_fp32", [&]() {
        xhcl::upsample_nearest_2d(handle, input_tensor, output_tensor,
                                     scal_factor);
      });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef UPSAMPLE_NEAREST_2D_FP16
TEST_CASE("testing upsample_nearest_2d fp16") {
  for (auto data_shape : tessizes2) {
    data_shape[1] *= 2;
    int input_size = 1;
    for (int i = 0; i < data_shape.size(); i++) {
      input_size *= data_shape[i];
    }
    float scal_factor = 2.0f;
    int scal_factor_i = static_cast<int>(scal_factor);
    xhcl::dims input_shape = data_shape;
    xhcl::dims output_shape = {data_shape[0], data_shape[1],
                                  data_shape[2] * scal_factor_i,
                                  data_shape[3] * scal_factor_i};
    size_t output_size = input_size * scal_factor_i * scal_factor_i;
    SUBCASE(("test_size is :" + std::to_string(output_size)).c_str()) {
      ankerl::nanobench::Bench b;

      std::string shape_str = "[" + std::to_string(output_shape[0]) + ", " +
                              std::to_string(output_shape[1]) + ", " +
                              std::to_string(output_shape[2]) + ", " +
                              std::to_string(output_shape[3]) + "]";
      std::string data_str = data_size_calc(output_size, sizeof(half));
      b.title("upsample_nearest_2d shape: " + shape_str +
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
          xhcl::tensor(handle, input.data(), input_shape, data_type, format);
      auto output_tensor =
          xhcl::tensor(handle, output_shape, data_type, format);

      std::vector<half> compare_output(output_size, 0.0f);
      b.run("upsample_nearest_2d_cpu_fp16", [&]() {
        compare_output =
            cpu_base::upsample_nearest_2d(input, input_shape, scal_factor);
      });

      b.run("upsample_nearest_2d_sycl_fp16", [&]() {
        xhcl::upsample_nearest_2d(handle, input_tensor, output_tensor,
                                     scal_factor);
      });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif
