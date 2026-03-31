#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

// #define TEST_DEBUG
#define CONCAT_FP32
#define CONCAT_FP16
#define CONCAT_INT32

#define CHOSEN_FORMAT xhcl::format_tag::NCHW
#define CHOSEN_DIM 0
#define DIM_0
// #define DIM_1
// #define DIM_2
// #define DIM_3

template void concat_test(std::vector<std::vector<float>>& input,
                          std::vector<xhcl::dims> input_shape,
                          std::vector<float>& output,
                          xhcl::dims output_shape, xhcl::dim d,
                          xhcl::format_tag format, bool is_int);
template void concat_test(std::vector<std::vector<half>>& input,
                          std::vector<xhcl::dims> input_shape,
                          std::vector<half>& output, xhcl::dims output_shape,
                          xhcl::dim d, xhcl::format_tag format,
                          bool is_int);
template void concat_test(std::vector<std::vector<int>>& input,
                          std::vector<xhcl::dims> input_shape,
                          std::vector<int>& output, xhcl::dims output_shape,
                          xhcl::dim d, xhcl::format_tag format,
                          bool is_int);

template <typename T>
void concat_test(std::vector<std::vector<T>>& input,
                 std::vector<xhcl::dims> input_shape, std::vector<T>& output,
                 xhcl::dims output_shape, xhcl::dim d,
                 xhcl::format_tag format, bool is_int) {
  xhcl::handle handle;

  auto data_type = xhcl::type::FP32;
  if (!is_int && sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
  } else if (is_int) {
    data_type = xhcl::type::INT32;
  }

  auto input0_tensor = xhcl::tensor(handle, input[0].data(), input_shape[0],
                                       data_type, format);
  auto input1_tensor = xhcl::tensor(handle, input[1].data(), input_shape[1],
                                       data_type, format);
  auto input2_tensor = xhcl::tensor(handle, input[2].data(), input_shape[2],
                                       data_type, format);
  auto output_tensor = xhcl::tensor(handle, output_shape, data_type, format);

  std::vector<xhcl::tensor*> input_tensor = {&input0_tensor, &input1_tensor,
                                                &input2_tensor};

  xhcl::concat(handle, input_tensor, output_tensor, d);

  xhcl::memcpy_d2h(output_tensor, output.data());
}

#ifdef CONCAT_FP32
TEST_CASE("-----concat_function_test fp32") {
  printf("-----concat fp32 test-----\n");
  for (int i = 0; i < data_shape.size(); i++) {
    //   int i = 0;
    std::vector<int64_t> tmp_vec = data_shape[i];
    int64_t total_size = 1;
    printf("\tdata_shape = [");
    for (int j = 0; j < tmp_vec.size() - 1; j++) {
      printf("%zu, ", tmp_vec[j]);
      total_size *= tmp_vec[j];
    }
    printf("%zu]\n ", tmp_vec.back());
    total_size *= tmp_vec.back();

    xhcl::dim d = CHOSEN_DIM;
    xhcl::format_tag format = CHOSEN_FORMAT;

    std::vector<float> input0(total_size, 1.0f);
    std::vector<float> input1(total_size * 2, 2.0f);
    std::vector<float> input2(total_size * 3, 3.0f);
    std::vector<float> output(total_size * 6, 0.0f);
    std::vector<std::vector<float>> input = {input0, input1, input2};
    xhcl::dims input0_shape = data_shape[i];
#ifdef DIM_0
    xhcl::dims input1_shape = {data_shape[i][0] * 2, data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3]};
    xhcl::dims input2_shape = {data_shape[i][0] * 3, data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3]};
    std::vector<xhcl::dims> input_shape = {input0_shape, input1_shape,
                                              input2_shape};
    xhcl::dims output_shape = {data_shape[i][0] * 6, data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3]};
#endif
#ifdef DIM_1
    xhcl::dims input1_shape = {data_shape[i][0], data_shape[i][1] * 2,
                                  data_shape[i][2], data_shape[i][3]};
    xhcl::dims input2_shape = {data_shape[i][0], data_shape[i][1] * 3,
                                  data_shape[i][2], data_shape[i][3]};
    std::vector<xhcl::dims> input_shape = {input0_shape, input1_shape,
                                              input2_shape};
    xhcl::dims output_shape = {data_shape[i][0], data_shape[i][1] * 6,
                                  data_shape[i][2], data_shape[i][3]};
#endif
#ifdef DIM_2
    xhcl::dims input1_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2] * 2, data_shape[i][3]};
    xhcl::dims input2_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2] * 3, data_shape[i][3]};
    std::vector<xhcl::dims> input_shape = {input0_shape, input1_shape,
                                              input2_shape};
    xhcl::dims output_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2] * 6, data_shape[i][3]};

#endif
#ifdef DIM_3
    xhcl::dims input1_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3] * 2};
    xhcl::dims input2_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3] * 3};
    std::vector<xhcl::dims> input_shape = {input0_shape, input1_shape,
                                              input2_shape};
    xhcl::dims output_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3] * 6};
#endif

    concat_test(input, input_shape, output, output_shape, d, format);

    std::vector<float> expected_result(total_size * 6, 0.0f);
    cpu_base::concat(input, input_shape, expected_result, d, format);

#ifdef TEST_DEBUG
    printf("input0 = \n");
    for (int j = 0; j < input0.size(); j++) {
      if (j % 5 == 0) printf("\n");
      printf("%f\t", input0[j]);
    }
    printf("\n");
    printf("input1 = \n");
    for (int j = 0; j < input1.size(); j++) {
      if (j % 5 == 0) printf("\n");
      printf("%f\t", input1[j]);
    }
    printf("\n");
    printf("input2 = \n");
    for (int j = 0; j < input2.size(); j++) {
      if (j % 5 == 0) printf("\n");
      printf("%f\t", input2[j]);
    }
    printf("\n");
    printf("expected_output = \n");
    for (int j = 0; j < expected_result.size(); j++) {
      if (j % 5 == 0) printf("\n");
      printf("%f\t", expected_result[j]);
    }
    printf("\n");
    printf("output = \n");
    for (int j = 0; j < output.size(); j++) {
      if (j % 5 == 0) printf("\n");
      printf("%f\t", output[j]);
    }
    printf("\n");
#endif
    CHECK(ApproxEqual<float>(expected_result, output));
  }
}
#endif

#ifdef CONCAT_FP16
TEST_CASE("-----concat_function_test fp16") {
  printf("-----concat fp16 test-----\n");
  for (int i = 0; i < data_shape.size(); i++) {
    // int i = 0;
    std::vector<int64_t> tmp_vec = data_shape[i];
    int64_t total_size = 1;
    printf("\tdata_shape = [");
    for (int j = 0; j < tmp_vec.size() - 1; j++) {
      printf("%zu, ", tmp_vec[j]);
      total_size *= tmp_vec[j];
    }
    printf("%zu]\n ", tmp_vec.back());
    total_size *= tmp_vec.back();

    xhcl::dim d = CHOSEN_DIM;
    xhcl::format_tag format = CHOSEN_FORMAT;

    std::vector<half> input0(total_size, 1.0f);
    std::vector<half> input1(total_size * 2, 2.0f);
    std::vector<half> input2(total_size * 3, 3.0f);
    std::vector<half> output(total_size * 6, 0.0f);
    std::vector<std::vector<half>> input = {input0, input1, input2};
    xhcl::dims input0_shape = data_shape[i];
#ifdef DIM_0
    xhcl::dims input1_shape = {data_shape[i][0] * 2, data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3]};
    xhcl::dims input2_shape = {data_shape[i][0] * 3, data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3]};
    std::vector<xhcl::dims> input_shape = {input0_shape, input1_shape,
                                              input2_shape};
    xhcl::dims output_shape = {data_shape[i][0] * 6, data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3]};
#endif
#ifdef DIM_1
    xhcl::dims input1_shape = {data_shape[i][0], data_shape[i][1] * 2,
                                  data_shape[i][2], data_shape[i][3]};
    xhcl::dims input2_shape = {data_shape[i][0], data_shape[i][1] * 3,
                                  data_shape[i][2], data_shape[i][3]};
    std::vector<xhcl::dims> input_shape = {input0_shape, input1_shape,
                                              input2_shape};
    xhcl::dims output_shape = {data_shape[i][0], data_shape[i][1] * 6,
                                  data_shape[i][2], data_shape[i][3]};
#endif
#ifdef DIM_2
    xhcl::dims input1_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2] * 2, data_shape[i][3]};
    xhcl::dims input2_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2] * 3, data_shape[i][3]};
    std::vector<xhcl::dims> input_shape = {input0_shape, input1_shape,
                                              input2_shape};
    xhcl::dims output_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2] * 6, data_shape[i][3]};

#endif
#ifdef DIM_3
    xhcl::dims input1_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3] * 2};
    xhcl::dims input2_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3] * 3};
    std::vector<xhcl::dims> input_shape = {input0_shape, input1_shape,
                                              input2_shape};
    xhcl::dims output_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3] * 6};
#endif

    concat_test(input, input_shape, output, output_shape, d, format);

    std::vector<half> expected_result(total_size * 6, 0.0f);
    cpu_base::concat(input, input_shape, expected_result, d, format);

    CHECK(ApproxEqual<half>(expected_result, output));
  }
}
#endif

#ifdef CONCAT_INT32
TEST_CASE("-----concat_function_test int32") {
  printf("-----concat int32 test-----\n");
  for (int i = 0; i < data_shape.size(); i++) {
    // int i = 0;
    std::vector<int64_t> tmp_vec = data_shape[i];
    int64_t total_size = 1;
    printf("\tdata_shape = [");
    for (int j = 0; j < tmp_vec.size() - 1; j++) {
      printf("%zu, ", tmp_vec[j]);
      total_size *= tmp_vec[j];
    }
    printf("%zu]\n ", tmp_vec.back());
    total_size *= tmp_vec.back();

    xhcl::dim d = CHOSEN_DIM;
    xhcl::format_tag format = CHOSEN_FORMAT;

    std::vector<int> input0(total_size, 1);
    std::vector<int> input1(total_size * 2, 2);
    std::vector<int> input2(total_size * 3, 3);
    std::vector<int> output(total_size * 6, 0);
    std::vector<std::vector<int>> input = {input0, input1, input2};
    xhcl::dims input0_shape = data_shape[i];
#ifdef DIM_0
    xhcl::dims input1_shape = {data_shape[i][0] * 2, data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3]};
    xhcl::dims input2_shape = {data_shape[i][0] * 3, data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3]};
    std::vector<xhcl::dims> input_shape = {input0_shape, input1_shape,
                                              input2_shape};
    xhcl::dims output_shape = {data_shape[i][0] * 6, data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3]};
#endif
#ifdef DIM_1
    xhcl::dims input1_shape = {data_shape[i][0], data_shape[i][1] * 2,
                                  data_shape[i][2], data_shape[i][3]};
    xhcl::dims input2_shape = {data_shape[i][0], data_shape[i][1] * 3,
                                  data_shape[i][2], data_shape[i][3]};
    std::vector<xhcl::dims> input_shape = {input0_shape, input1_shape,
                                              input2_shape};
    xhcl::dims output_shape = {data_shape[i][0], data_shape[i][1] * 6,
                                  data_shape[i][2], data_shape[i][3]};
#endif
#ifdef DIM_2
    xhcl::dims input1_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2] * 2, data_shape[i][3]};
    xhcl::dims input2_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2] * 3, data_shape[i][3]};
    std::vector<xhcl::dims> input_shape = {input0_shape, input1_shape,
                                              input2_shape};
    xhcl::dims output_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2] * 6, data_shape[i][3]};

#endif
#ifdef DIM_3
    xhcl::dims input1_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3] * 2};
    xhcl::dims input2_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3] * 3};
    std::vector<xhcl::dims> input_shape = {input0_shape, input1_shape,
                                              input2_shape};
    xhcl::dims output_shape = {data_shape[i][0], data_shape[i][1],
                                  data_shape[i][2], data_shape[i][3] * 6};
#endif

    concat_test(input, input_shape, output, output_shape, d, format);

    std::vector<int> expected_result(total_size * 6, 0.0f);
    cpu_base::concat(input, input_shape, expected_result, d, format);

    CHECK(ApproxEqual<int>(expected_result, output));
  }
}
#endif
