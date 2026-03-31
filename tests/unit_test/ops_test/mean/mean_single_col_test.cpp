#include "doctest.h"
#include "ops_test.hpp"

extern std::vector<int64_t> testSize;

template void mean_single_col_test(std::vector<float> &input,
                                   std::vector<float> &output,
                                   xhcl::dims dims, int dim, bool is_int);
template void mean_single_col_test(std::vector<half> &input,
                                   std::vector<half> &output,
                                   xhcl::dims dims, int dim, bool is_int);

template <typename T>
void mean_single_col_test(std::vector<T> &input, std::vector<T> &output,
                          xhcl::dims dims, int dim, bool is_int) {
  xhcl::handle handle;

  auto data_type = xhcl::type::FP32;
  if (!is_int && sizeof(T) == 2) {
    data_type = xhcl::type::FP16;
  }

#ifdef TEST_DEBUG
  for (int i = 0; i < input.size(); i++) {
    std::cout << "before mean_all_col, input[" << i << "] = " << input[i]
              << std::endl;
  }
  std::cout << "---------------------------" << std::endl;
#endif

  auto input_tensor =
      xhcl::tensor(handle, dims, data_type, xhcl::format_tag::NCHW);
  auto output_tensor =
      xhcl::tensor(handle, {1}, data_type, xhcl::format_tag::NCHW);

  xhcl::memcpy_h2d(input.data(), input_tensor);

  // mean_all_col test
  xhcl::ops::mean mean_singledim_col(handle, xhcl::op_t::single_dim_col,
                                        input_tensor, output_tensor, dim);

  mean_singledim_col.run();
  handle.sync();

  xhcl::memcpy_d2h(output_tensor, output.data());

#ifdef TEST_DEBUG
  for (int i = 0; i < output.size(); i++) {
    std::cout << "after mean_all_col, output[" << i << "] = " << output[i]
              << std::endl;
  }
#endif
}

TEST_CASE("-----mean_single_col_fp32_test-----") {
  for (auto size : testSize) {
    int64_t col = 1;
    int64_t row = (size + col - 1) / col;
    std::vector<float> input(row * col, 1.0f);
    cpu_base::random_vector(input);
    printf("-----mean single col fp32 test shape {%ld, %ld}-----\n", row, col);
    xhcl::dims shape = {1, row, col, 1};
    std::vector<float> output(1, 0.0f);
    xhcl::dim dimension = 0;

    mean_single_col_test(input, output, shape, dimension);

    std::vector<float> expected_result(1, 0.0f);
    cpu_base::mean_single_col(input, expected_result, row, col, &dimension);

    CHECK(ApproxEqual<float>(expected_result, output, 1E-4));
  }
}

TEST_CASE("-----mean_single_col_fp16_test-----") {
  for (auto size : testSize) {
    int64_t col = 1;
    int64_t row = (size + col - 1) / col;
    std::vector<half> input(row * col, 1.0f);
    cpu_base::random_vector(input);
    printf("-----mean single col fp16 test shape {%ld, %ld}-----\n", row, col);
    xhcl::dims shape = {1, row, col, 1};
    std::vector<half> output(1, 0.0f);
    xhcl::dim dimension = 0;

    mean_single_col_test(input, output, shape, dimension);

    std::vector<half> expected_result(1, 0.0f);
    cpu_base::mean_single_col(input, expected_result, row, col, &dimension);

    CHECK(ApproxEqual<half>(expected_result, output, 1E-4));
  }
}
