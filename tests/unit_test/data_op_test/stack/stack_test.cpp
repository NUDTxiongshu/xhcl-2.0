#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

#define STACK_FP32

#ifdef STACK_FP32
TEST_CASE("-----stack_function_test fp32") {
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
    std::vector<float> input1(total_size, 0.0f);
    cpu_base::random_vector(input0);
    cpu_base::random_vector(input1);
#ifdef TEST_DEBUG
    for (int j = 0; j < input0.size(); j++) {
      input0[j] = j;
    }
    for (int j = 0; j < input1.size(); j++) {
      input1[j] = j + input0.size();
    }
#endif
    xhcl::handle handle;
    auto input0_tensor = xhcl::tensor(handle, tmp_vec, xhcl::type::FP32,
                                         xhcl::format_tag::CHW);
    auto input1_tensor = xhcl::tensor(handle, tmp_vec, xhcl::type::FP32,
                                         xhcl::format_tag::CHW);
    xhcl::memcpy_h2d(input0.data(), input0_tensor);
    xhcl::memcpy_h2d(input1.data(), input1_tensor);
    int dim = 0;
    auto output_tensor =
        xhcl::stack(handle, input0_tensor, input1_tensor, dim);

    int output_size = total_size * 2;
    std::vector<float> output(output_size, 0.0f);
    xhcl::memcpy_d2h(output_tensor, output.data());

    std::vector<float> expected_result =
        cpu_base::stack(input0, input1, tmp_vec, dim);
#ifdef TEST_DEBUG
    printf("input0 = \n");
    for (int j = 0; j < input0.size(); j++) {
      if (j % 4 == 0) printf("\n");
      printf("%f\t", input0[j]);
    }
    printf("\n");
    printf("input1 =  \n");
    for (int j = 0; j < input1.size(); j++) {
      if (j % 4 == 0) printf("\n");
      printf("%f\t", input1[j]);
    }
    printf("\n");
    printf("output = \n");
    for (int j = 0; j < output.size(); j++) {
      if (j % 4 == 0) printf("\n");
      printf("%f\t", output[j]);
    }
    printf("\n");
    printf("expected_result = \n");
    for (int j = 0; j < expected_result.size(); j++) {
      if (j % 4 == 0) printf("\n");
      printf("%f\t", expected_result[j]);
    }
    printf("\n");
#endif
    CHECK(ApproxEqual<float>(expected_result, output));
  }
}
#endif
