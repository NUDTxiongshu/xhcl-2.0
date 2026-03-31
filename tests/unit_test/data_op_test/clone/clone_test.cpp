#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

#define TEST_TIME 1
#define CLONE_FP32

#ifdef CLONE_FP32
TEST_CASE("-----clone_function_test fp32") {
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

    xhcl::handle handle;
    auto input_tensor = xhcl::tensor(handle, tmp_vec, xhcl::type::FP32,
                                        xhcl::format_tag::NCHW);
    xhcl::memcpy_h2d(input.data(), input_tensor);

    auto output_tensor = xhcl::clone(handle, input_tensor);
    std::vector<float> output(total_size, 0.0f);
    xhcl::memcpy_d2h(output_tensor, output.data());

    std::vector<float> expected_result = cpu_base::clone(input);
    CHECK(ApproxEqual<float>(expected_result, output));
  }
}
#endif
