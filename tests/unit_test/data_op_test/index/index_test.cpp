#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

#define TEST_TIME 1
#define INDEX_FP32

#ifdef INDEX_FP32
TEST_CASE("-----index_function_test fp32") {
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

    std::vector<float> input(total_size, 0.0f);
    cpu_base::random_vector(input);
#ifdef TEST_DEBUG
    for (int j = 0; j < input.size(); j++) {
      input[j] = j + 1.;
    }
#endif
    xhcl::handle handle;
    auto input_tensor = xhcl::tensor(handle, tmp_vec, xhcl::type::FP32,
                                        xhcl::format_tag::NCHW);
    xhcl::memcpy_h2d(input.data(), input_tensor);
    std::vector<int> chosen_n_idx = {0};
    std::vector<int> chosen_c_idx = {0, 2};
    std::vector<int> chosen_h_idx = {10, 20};
    std::vector<int> chosen_w_idx = {10, 20};
    auto output_tensor = xhcl::index(
        handle, input_tensor,
        {chosen_n_idx, chosen_c_idx, chosen_h_idx, chosen_w_idx});
    auto output_size = chosen_n_idx.size() * chosen_c_idx.size() *
                       chosen_h_idx.size() * chosen_w_idx.size();
    std::vector<float> output(output_size, 0.0f);
    xhcl::memcpy_d2h(output_tensor, output.data());
    std::vector<float> expected_result = cpu_base::index(
        input, tmp_vec, chosen_n_idx, chosen_c_idx, chosen_h_idx, chosen_w_idx);
#ifdef TEST_DEBUG
    printf("input = \n");
    for (int j = 0; j < input.size(); j++) {
      if (j % 8 == 0) printf("\n");
      printf("%f\t", input[j]);
    }
    printf("\n");
    printf("output = \n");
    for (int j = 0; j < output.size(); j++) {
      if (j % 8 == 0) printf("\n");
      printf("%f\t", output[j]);
    }
    printf("\n");
    printf("expected_result = \n");
    for (int j = 0; j < expected_result.size(); j++) {
      if (j % 8 == 0) printf("\n");
      printf("%f\t", expected_result[j]);
    }
    printf("\n");
#endif
    CHECK(ApproxEqual<float>(expected_result, output));
  }
}
#endif
