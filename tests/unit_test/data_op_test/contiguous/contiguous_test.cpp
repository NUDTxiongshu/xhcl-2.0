#include "data_op_test.hpp"
#include "doctest.h"

extern std::vector<std::vector<int64_t>> data_shape;

#define CONTIGUOUS_FP32

#ifdef CONTIGUOUS_FP32
TEST_CASE("-----contiguous_function_test fp32") {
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

    xhcl::handle handle;
    std::vector<float> input(total_size, 0.0f);
    cpu_base::random_vector(input);
    auto input_ftag = xhcl::format_tag::NCHW;
    auto output_ftag = xhcl::format_tag::NHWC;
    auto input_tensor = xhcl::tensor(handle, tmp_vec, xhcl::type::FP32,
                                        xhcl::format_tag::NCHW);
    xhcl::memcpy_h2d(input.data(), input_tensor);
    xhcl::tensor output_tensor =
        xhcl::contiguous(handle, input_tensor, output_ftag);
    std::vector<float> output(total_size, 0.0f);
    xhcl::memcpy_d2h(output_tensor, output.data());

    std::vector<float> expected_result =
        cpu_base::contiguous(input, tmp_vec, input_ftag, output_ftag);
    CHECK(ApproxEqual<float>(expected_result, output));
  }
}
#endif
