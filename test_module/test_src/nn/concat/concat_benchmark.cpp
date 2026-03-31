#include "doctest.h"
#include "nanobench.h"
#include "test_module_common.hpp"

extern int32_t warmup;
extern int32_t epochs;

extern std::vector<std::vector<int64_t>> data_shape;

template <typename T>
void concat_cpu(std::vector<std::vector<T>> &input,
                std::vector<xhcl::dims> &input_shape, std::vector<T> &output,
                xhcl::dim d, xhcl::format_tag data_format) {
  size_t branch_choose = 0;
  if (d == 1 || d == 2 ||
      (d == 3 && data_format == xhcl::format_tag::NHWC)) {
    branch_choose = 1;
  } else if (d == 3 && data_format == xhcl::format_tag::NCHW) {
    branch_choose = 2;
  }
  if (branch_choose == 0) {
    size_t output_ptr = 0;
    for (int loop0 = 0; loop0 < input.size(); loop0++) {
      size_t input_size = input[loop0].size();
      for (int i = 0; i < input_size; i++) {
        output[i + output_ptr] = input[loop0][i];
      }
      output_ptr += input_size;
    }
  } else if (branch_choose == 1) {
    size_t output_ptr = 0;
    size_t loop_times = input_shape[0][0];
    for (int loop0 = 0; loop0 < loop_times; loop0++) {
      for (int loop1 = 0; loop1 < input.size(); loop1++) {
        size_t input_size = input[loop1].size();
        size_t part_size = input_size / loop_times;
        size_t input_ptr = loop0 * part_size;
        for (int i = 0; i < part_size; i++) {
          output[i + output_ptr] = input[loop1][i + input_ptr];
        }
        output_ptr += part_size;
      }
    }
  } else if (branch_choose == 2) {
    size_t output_ptr = 0;
    size_t loop_times = input_shape[0][0] * input_shape[0][1];
    for (int loop0 = 0; loop0 < loop_times; loop0++) {
      for (int loop1 = 0; loop1 < input_shape[0][2]; loop1++) {
        for (int loop2 = 0; loop2 < input.size(); loop2++) {
          size_t part_size = input_shape[loop2][3];
          size_t input_ptr =
              loop0 * input_shape[loop2][2] * input_shape[loop2][3] +
              loop1 * part_size;
          for (int i = 0; i < part_size; i++) {
            output[i + output_ptr] = input[loop2][i + input_ptr];
          }
          output_ptr += part_size;
        }
      }
    }
  }
}

TEST_CASE("-----concat_nearest_2d_scal_factor_function_test fp32") {
  printf("-----concat_nearest_2d scal fp32 test-----\n");
  for (int i = 0; i < data_shape.size(); i++) {
    std::vector<int64_t> tmp_vec = data_shape[i];
    int64_t total_size = 1;
    printf("\tdata_shape = [");
    for (int j = 0; j < tmp_vec.size() - 1; j++) {
      printf("%zu, ", tmp_vec[j]);
      total_size *= tmp_vec[j];
    }
    printf("%zu]\n ", tmp_vec.back());
    total_size *= tmp_vec.back();

    std::vector<float> input0(total_size, 0.0f);
    std::vector<float> input1(total_size * 3, 0.0f);
    std::vector<float> input2(total_size * 2, 0.0f);
    test_base::random_vector(input0);
    test_base::random_vector(input1);
    test_base::random_vector(input2);

    auto input0_dims = tmp_vec;
    auto input1_dims = tmp_vec;
    input1_dims[0] = tmp_vec[0] * 3;
    auto input2_dims = tmp_vec;
    input2_dims[0] = tmp_vec[0] * 2;
    auto output_dims = tmp_vec;
    output_dims[0] = tmp_vec[0] * 6;
    size_t output_size = 1;
    for (int j = 0; j < output_dims.size(); j++) {
      output_size *= output_dims[j];
    }
    std::vector<float> output(output_size, 0.0f);
    std::vector<float> expected_result(output_size, 0.0f);

    xhcl::handle handle;

    auto data_type = xhcl::type::FP32;
    auto format = xhcl::format_tag::NCHW;
    xhcl::dim d = 0;

    auto input0_tensor =
        xhcl::tensor(handle, input0.data(), input0_dims, data_type, format);
    auto input1_tensor =
        xhcl::tensor(handle, input1.data(), input1_dims, data_type, format);
    auto input2_tensor =
        xhcl::tensor(handle, input2.data(), input2_dims, data_type, format);
    auto output_tensor =
        xhcl::tensor(handle, output_dims, data_type, format);

    std::vector<std::vector<float>> input = {input0, input1, input2};
    std::vector<xhcl::dims> input_shape = {input0_dims, input1_dims,
                                              input2_dims};

    std::vector<xhcl::tensor *> input_tensor = {
        &input0_tensor, &input1_tensor, &input2_tensor};

    xhcl::concat(handle, input_tensor, output_tensor, d);

    xhcl::memcpy_d2h(output_tensor, output.data());

    concat_cpu(input, input_shape, expected_result, d, format);

    CHECK(test_base::ApproxEqual<float>(expected_result, output, 1E-6));
#ifdef BENCHMARK
    int64_t N = tmp_vec[0];
    int64_t C = tmp_vec[1];
    int64_t H = tmp_vec[2];
    int64_t W = tmp_vec[3];
    std::string test_info = "concat_nearest2d TEST";
    std::string per_dims_size = "[" + std::to_string(N) + ", " +
                                std::to_string(C) + ", " + std::to_string(H) +
                                ", " + std::to_string(W) + "]";

    ankerl::nanobench::Bench b;
    b.title(test_info + per_dims_size)
        .unit("float")
        .warmup(warmup)
        .epochs(epochs)
        .relative(true)
        .epochIterations(200);
    b.performanceCounters(true);

    b.run("concat_cpu_fp32", [&]() {
      concat_cpu(input, input_shape, expected_result, d, format);
    });

    b.run("concat_sycl_fp32",
          [&]() { xhcl::concat(handle, input_tensor, output_tensor, d); });
#endif
  }
}
