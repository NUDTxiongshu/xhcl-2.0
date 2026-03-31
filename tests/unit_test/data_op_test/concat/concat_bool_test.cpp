#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

#define CONCAT_BOOL

#define CHOSEN_FORMAT xhcl::format_tag::NCHW
#define CHOSEN_DIM 0
#define DIM_0
// #define DIM_1
// #define DIM_2
// #define DIM_3

#ifdef CONCAT_BOOL
TEST_CASE("-----concat_function_test bool") {
  printf("-----concat bool test-----\n");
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

    xhcl::handle handle;
    xhcl::dim d = CHOSEN_DIM;
    xhcl::format_tag format = CHOSEN_FORMAT;

    bool *input0 = static_cast<bool *>(malloc(sizeof(bool) * total_size));
    bool *input1 = static_cast<bool *>(malloc(sizeof(bool) * total_size * 2));
    bool *input2 = static_cast<bool *>(malloc(sizeof(bool) * total_size * 3));
    bool *output = static_cast<bool *>(malloc(sizeof(bool) * total_size * 6));
    for (int j = 0; j < 6 * total_size; j++) {
      if (j < total_size) input0[j] = true;
      if (j < total_size * 2) input1[j] = true;
      if (j < total_size * 3) input2[j] = true;
      output[j] = false;
    }
    std::vector<bool *> input = {input0, input1, input2};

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
    auto data_type = xhcl::type::BOOL;

    auto input0_tensor =
        xhcl::tensor(handle, input[0], input_shape[0], data_type, format);
    auto input1_tensor =
        xhcl::tensor(handle, input[1], input_shape[1], data_type, format);
    auto input2_tensor =
        xhcl::tensor(handle, input[2], input_shape[2], data_type, format);
    auto output_tensor =
        xhcl::tensor(handle, output_shape, data_type, format);

    std::vector<xhcl::tensor *> input_tensor = {
        &input0_tensor, &input1_tensor, &input2_tensor};

    xhcl::concat(handle, input_tensor, output_tensor, d);

    xhcl::memcpy_d2h(output_tensor, output);

    std::vector<bool> output_v(total_size * 6, false);
    for (int j = 0; j < total_size * 6; j++) {
      output_v[j] = output[j];
    }

    std::vector<bool> input0_v(total_size, true);
    std::vector<bool> input1_v(total_size * 2, true);
    std::vector<bool> input2_v(total_size * 3, true);
    std::vector<std::vector<bool>> input_v = {input0_v, input1_v, input2_v};
    std::vector<bool> expected_result(total_size * 6, 0.0f);
    cpu_base::concat(input_v, input_shape, expected_result, d, format);

    CHECK(ApproxEqual<bool>(expected_result, output_v));

    free(input0);
    free(input1);
    free(input2);
    free(output);
  }
}
#endif
