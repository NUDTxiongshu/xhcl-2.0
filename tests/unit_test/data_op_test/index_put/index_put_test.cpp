#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

#define INDEX_PUT_FP32

#ifdef INDEX_PUT_FP32
TEST_CASE("-----index_put_function_test fp32") {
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
    std::vector<float> expected_result(total_size, 0.0f);
    cpu_base::random_vector(input);
    for (int j = 0; j < input.size(); j++) {
      expected_result[j] = input[j];
    }
    xhcl::handle handle;
    auto input_tensor = xhcl::tensor(handle, tmp_vec, xhcl::type::FP32,
                                        xhcl::format_tag::NCHW);
    xhcl::memcpy_h2d(input.data(), input_tensor);
    std::vector<int> chosen_n_idx = {0, 0};
    std::vector<int> chosen_c_idx = {0, 2};
    std::vector<int> chosen_h_idx = {10, 10};
    std::vector<int> chosen_w_idx = {10, 10};
    std::vector<float> value = {2.0f, 3.0f};
    auto value_tensor =
        xhcl::tensor(handle, {static_cast<xhcl::dim>(value.size())},
                        xhcl::type::FP32, xhcl::format_tag::NCHW);
    xhcl::memcpy_h2d(value.data(), value_tensor);
    bool accumulate = false;
    xhcl::index_put(handle, input_tensor,
                       {chosen_n_idx, chosen_c_idx, chosen_h_idx, chosen_w_idx},
                       value_tensor, accumulate);
    xhcl::memcpy_d2h(input_tensor, input.data());

    cpu_base::index_put(expected_result, tmp_vec, chosen_n_idx, chosen_c_idx,
                        chosen_h_idx, chosen_w_idx, value, accumulate);
    CHECK(ApproxEqual<float>(expected_result, input));
  }
}
#endif
