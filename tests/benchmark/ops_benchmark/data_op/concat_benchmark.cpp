#include "benchmark_common.hpp"

extern int32_t warmup;
extern int32_t epochs;
std::vector<std::vector<int64_t>> tessizes0 = {
    {1, 1, 128, 128}, {1, 1, 160, 160}, {1, 1, 192, 192}, {1, 1, 224, 224},
    {1, 1, 256, 256}, {1, 1, 288, 288}, {1, 1, 320, 320}, {1, 1, 352, 352},
    {1, 1, 384, 384}, {1, 1, 416, 416}, {1, 1, 448, 448}, {1, 1, 480, 480},
    {1, 1, 512, 512}, {1, 1, 544, 544}, {1, 1, 576, 576}, {1, 1, 608, 608}};

#define CONCAT_FP32
#define CONCAT_FP16

#ifdef CONCAT_FP32
TEST_CASE("testing concat fp32") {
  for (auto data_shape : tessizes0) {
    int input_size = 1;
    for (int i = 0; i < data_shape.size(); i++) {
      input_size *= data_shape[i];
    }
    int output_size = input_size * 6;
    SUBCASE(("test_size is :" + std::to_string(output_size)).c_str()) {
      ankerl::nanobench::Bench b;

      xhcl::dims output_shape = {data_shape[0] * 6, data_shape[1],
                                    data_shape[2], data_shape[3]};
      std::string shape_str = "[" + std::to_string(output_shape[0]) + ", " +
                              std::to_string(output_shape[1]) + ", " +
                              std::to_string(output_shape[2]) + ", " +
                              std::to_string(output_shape[3]) + "]";
      std::string data_str = data_size_calc(output_size, sizeof(float));
      b.title("concat shape: " + shape_str +
              " elem size: " + std::to_string(output_size) + data_str)
          .unit("float")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::dim d = 0;
      xhcl::type data_type = xhcl::type::FP32;
      xhcl::format_tag format = xhcl::format_tag::NCHW;

      std::vector<float> input0(input_size, 1.0f);
      std::vector<float> input1(input_size * 2, 2.0f);
      std::vector<float> input2(input_size * 3, 3.0f);

      xhcl::dims input0_shape = data_shape;
      xhcl::dims input1_shape = {data_shape[0] * 2, data_shape[1],
                                    data_shape[2], data_shape[3]};
      xhcl::dims input2_shape = {data_shape[0] * 3, data_shape[1],
                                    data_shape[2], data_shape[3]};

      std::vector<float> output(output_size, 0.0f);

      xhcl::handle handle;
      auto input0_tensor = xhcl::tensor(handle, input0.data(), input0_shape,
                                           data_type, format);
      auto input1_tensor = xhcl::tensor(handle, input1.data(), input1_shape,
                                           data_type, format);
      auto input2_tensor = xhcl::tensor(handle, input2.data(), input2_shape,
                                           data_type, format);
      auto output_tensor =
          xhcl::tensor(handle, output_shape, data_type, format);

      std::vector<xhcl::tensor*> input_tensor = {
          &input0_tensor, &input1_tensor, &input2_tensor};

      std::vector<std::vector<float>> input = {input0, input1, input2};
      std::vector<xhcl::dims> input_shape = {input0_shape, input1_shape,
                                                input2_shape};
      std::vector<float> compare_output(output_size, 1.0f);
      b.run("concat_cpu_fp32", [&]() {
        cpu_base::concat(input, input_shape, compare_output, d, format);
      });

      b.run("concat_sycl_fp32",
            [&]() { xhcl::concat(handle, input_tensor, output_tensor, d); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif

#ifdef CONCAT_FP16
TEST_CASE("testing concat fp16") {
  for (auto data_shape : tessizes0) {
    data_shape[1] *= 2;
    int input_size = 1;
    for (int i = 0; i < data_shape.size(); i++) {
      input_size *= data_shape[i];
    }
    int output_size = input_size * 6;
    SUBCASE(("test_size is :" + std::to_string(output_size)).c_str()) {
      ankerl::nanobench::Bench b;

      xhcl::dims output_shape = {data_shape[0] * 6, data_shape[1],
                                    data_shape[2], data_shape[3]};
      std::string shape_str = "[" + std::to_string(output_shape[0]) + ", " +
                              std::to_string(output_shape[1]) + ", " +
                              std::to_string(output_shape[2]) + ", " +
                              std::to_string(output_shape[3]) + "]";
      std::string data_str = data_size_calc(output_size, sizeof(half));
      b.title("concat shape: " + shape_str +
              " elem size: " + std::to_string(output_size) + data_str)
          .unit("half")
          .warmup(warmup)
          .epochs(epochs)
          .relative(true)
          .epochIterations(200);
      b.performanceCounters(true);

      xhcl::dim d = 0;
      xhcl::type data_type = xhcl::type::FP16;
      xhcl::format_tag format = xhcl::format_tag::NCHW;

      std::vector<half> input0(input_size, 1.0f);
      std::vector<half> input1(input_size * 2, 2.0f);
      std::vector<half> input2(input_size * 3, 3.0f);

      xhcl::dims input0_shape = data_shape;
      xhcl::dims input1_shape = {data_shape[0] * 2, data_shape[1],
                                    data_shape[2], data_shape[3]};
      xhcl::dims input2_shape = {data_shape[0] * 3, data_shape[1],
                                    data_shape[2], data_shape[3]};

      std::vector<half> output(output_size, 0.0f);

      xhcl::handle handle;
      auto input0_tensor = xhcl::tensor(handle, input0.data(), input0_shape,
                                           data_type, format);
      auto input1_tensor = xhcl::tensor(handle, input1.data(), input1_shape,
                                           data_type, format);
      auto input2_tensor = xhcl::tensor(handle, input2.data(), input2_shape,
                                           data_type, format);
      auto output_tensor =
          xhcl::tensor(handle, output_shape, data_type, format);

      std::vector<xhcl::tensor*> input_tensor = {
          &input0_tensor, &input1_tensor, &input2_tensor};

      std::vector<std::vector<half>> input = {input0, input1, input2};
      std::vector<xhcl::dims> input_shape = {input0_shape, input1_shape,
                                                input2_shape};
      std::vector<half> compare_output(output_size, 1.0f);
      b.run("concat_cpu_fp16", [&]() {
        cpu_base::concat(input, input_shape, compare_output, d, format);
      });

      b.run("concat_sycl_fp16",
            [&]() { xhcl::concat(handle, input_tensor, output_tensor, d); });
      handle.sync();

      handle.destroy();
    }
  }
}
#endif
