#include "cpu_common.hpp"

namespace cpu_base {
template void mean_all_row(std::vector<float> &input,
                           std::vector<float> &output);
template void mean_all_row(std::vector<half> &input, std::vector<half> &output);
template <typename T>
void mean_all_row(std::vector<T> &input, std::vector<T> &output) {
  int64_t row = output.size();
  int64_t col = input.size() / output.size();
  for (int i = 0; i < row; i++) {
    float tmp = 0.0f;
    for (int j = 0; j < col; j++) {
      tmp += static_cast<float>(input[i * col + j]);
    }
    tmp = tmp / col;
    output[i] = static_cast<T>(tmp);
  }
}

template void mean_all_col(std::vector<float> &input,
                           std::vector<float> &output);
template void mean_all_col(std::vector<half> &input, std::vector<half> &output);
template <typename T>
void mean_all_col(std::vector<T> &input, std::vector<T> &output) {
  int64_t col = output.size();
  int64_t row = input.size() / output.size();
  for (int64_t i = 0; i < col; i++) {
    float tmp = 0.0f;
    for (int64_t j = 0; j < row; j++) {
      tmp += static_cast<float>(input[i + j * col]);
    }
    tmp = tmp / row;
    output[i] = static_cast<T>(tmp);
  }
}

template void mean_single_row(std::vector<float> &input,
                              std::vector<float> &output,
                              int64_t &col_dims_size, xhcl::dim *dimension);
template void mean_single_row(std::vector<half> &input,
                              std::vector<half> &output, int64_t &col_dims_size,
                              xhcl::dim *dimension);
template <typename T>
void mean_single_row(std::vector<T> &input, std::vector<T> &output,
                     int64_t &col_dims_size, xhcl::dim *dimension) {
  int64_t this_dim = *dimension * col_dims_size;
  float tmp = 0.0f;
  for (int i = 0; i < col_dims_size; i++) {
    tmp += static_cast<float>(input[this_dim + i]);
  }
  tmp = tmp / col_dims_size;
  output[0] = static_cast<T>(tmp);
  // printf("expected output = %f\n", tmp);
}

template void mean_single_col(std::vector<float> &input,
                              std::vector<float> &output,
                              int64_t &row_dims_size, int64_t &col_dims_size,
                              xhcl::dim *dimension);
template void mean_single_col(std::vector<half> &input,
                              std::vector<half> &output, int64_t &row_dims_size,
                              int64_t &col_dims_size, xhcl::dim *dimension);
template <typename T>
void mean_single_col(std::vector<T> &input, std::vector<T> &output,
                     int64_t &row_dims_size, int64_t &col_dims_size,
                     xhcl::dim *dimension) {
  int64_t this_dim = *dimension;
  float tmp = 0.0f;
  for (int i = 0; i < row_dims_size; i++) {
    tmp += static_cast<float>(input[this_dim + i * col_dims_size]);
  }
  tmp = tmp / row_dims_size;
  output[0] = static_cast<T>(tmp);
}

}  // namespace cpu_base
