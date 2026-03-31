#include "cpu_common.hpp"

namespace cpu_base {
template void fill(std::vector<float> &input, float value, size_t count);
template void fill(std::vector<half> &input, half value, size_t count);
template void fill(std::vector<int> &input, int value, size_t count);
template void fill(std::vector<bool> &input, bool value, size_t count);

template <typename T>
void fill(std::vector<T> &input, T value, size_t count) {
  size_t fill_num = input.size();
  if (count != 0 && fill_num > count) {
    fill_num = count;
  }
  for (int i = 0; i < fill_num; i++) {
    input[i] = value;
  }
}

template void zeros(std::vector<float> &input, size_t count);
template void zeros(std::vector<half> &input, size_t count);
template void zeros(std::vector<int> &input, size_t count);
template void zeros(std::vector<bool> &input, size_t count);

template <typename T>
void zeros(std::vector<T> &input, size_t count) {
  size_t zeros_num = input.size();
  if (count != 0 && zeros_num > count) {
    zeros_num = count;
  }
  for (int i = 0; i < zeros_num; i++) {
    input[i] = static_cast<T>(0.0f);
  }
}

template void ones(std::vector<float> &input, size_t count);
template void ones(std::vector<half> &input, size_t count);
template void ones(std::vector<int> &input, size_t count);
template void ones(std::vector<bool> &input, size_t count);

template <typename T>
void ones(std::vector<T> &input, size_t count) {
  size_t ones_num = input.size();
  if (count != 0 && ones_num > count) {
    ones_num = count;
  }
  for (int i = 0; i < ones_num; i++) {
    input[i] = static_cast<T>(1.0f);
  }
}

template void copy(std::vector<float> &input, std::vector<float> &output);
template void copy(std::vector<half> &input, std::vector<half> &output);
template void copy(std::vector<int> &input, std::vector<int> &output);
template void copy(std::vector<bool> &input, std::vector<bool> &output);

template <typename T>
void copy(std::vector<T> &input, std::vector<T> &output) {
  size_t input_size = input.size();
  size_t output_size = output.size();
  if (input_size != output_size) {
    printf("input or output size error!\n");
    return;
  }
  for (int i = 0; i < input_size; i++) {
    output[i] = input[i];
  }
}

template std::vector<float> full(size_t size, float value);
template std::vector<half> full(size_t size, half value);
template std::vector<int> full(size_t size, int value);
template std::vector<bool> full(size_t size, bool value);

template <typename T>
std::vector<T> full(size_t size, T value) {
  std::vector<T> tmp_vec(size, value);
  return tmp_vec;
}

template void concat(std::vector<std::vector<float>> &input,
                     std::vector<xhcl::dims> &input_shape,
                     std::vector<float> &output, xhcl::dim d,
                     xhcl::format_tag data_format);
template void concat(std::vector<std::vector<half>> &input,
                     std::vector<xhcl::dims> &input_shape,
                     std::vector<half> &output, xhcl::dim d,
                     xhcl::format_tag data_format);
template void concat(std::vector<std::vector<int>> &input,
                     std::vector<xhcl::dims> &input_shape,
                     std::vector<int> &output, xhcl::dim d,
                     xhcl::format_tag data_format);
template void concat(std::vector<std::vector<bool>> &input,
                     std::vector<xhcl::dims> &input_shape,
                     std::vector<bool> &output, xhcl::dim d,
                     xhcl::format_tag data_format);

template <typename T>
void concat(std::vector<std::vector<T>> &input,
            std::vector<xhcl::dims> &input_shape, std::vector<T> &output,
            xhcl::dim d, xhcl::format_tag data_format) {
  size_t branch_choose = 0;
  if (d == 1 || d == 2 || (d == 3 && data_format == xhcl::format_tag::NHWC)) {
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

void remainder(std::vector<float> &input0, std::vector<int64_t> input0_shape,
               std::vector<float> &input1, std::vector<int64_t> input1_shape,
               std::vector<float> &output) {
  size_t input0_size = input0.size();
  int dim_tag[4] = {1, 1, 1, 1};
  for (int i = 0; i < input0_shape.size(); i++) {
    if (input0_shape[i] != input1_shape[i]) {
      dim_tag[i] = 0;
    }
  }
  for (int idx0 = 0; idx0 < input0_size; idx0++) {
    int dim0_idx = idx0 / (input0_shape[1] * input0_shape[2] * input0_shape[3]);
    int dim1_idx =
        (idx0 / (input0_shape[2] * input0_shape[3])) % input0_shape[1];
    int dim2_idx = (idx0 / input0_shape[3]) % input0_shape[2];
    int dim3_idx = idx0 % input0_shape[3];
    int idx1 = dim_tag[0] * dim0_idx * input1_shape[1] * input1_shape[2] *
                   input1_shape[3] +
               dim_tag[1] * dim1_idx * input1_shape[2] * input1_shape[3] +
               dim_tag[2] * dim2_idx * input1_shape[3] + dim_tag[3] * dim3_idx;
    float tmp_input = input0[idx0] / input1[idx1];
    output[idx0] = input0[idx0] - input1[idx1] * std::floor(tmp_input);
  }
}

template float item(std::vector<float> &input);
template half item(std::vector<half> &input);
template int item(std::vector<int> &input);
template bool item(std::vector<bool> &input);

template <typename T>
T item(std::vector<T> &input) {
  if (input.size() != 1) {
    printf("input size error!\n");
    return static_cast<T>(-1.0);
  }
  return input[0];
}

template std::vector<float> index(std::vector<float> input,
                                  std::vector<int64_t> input_shape,
                                  std::vector<int> chosen_n_idx,
                                  std::vector<int> chosen_c_idx,
                                  std::vector<int> chosen_h_idx,
                                  std::vector<int> chosen_w_idx);
template std::vector<half> index(std::vector<half> input,
                                 std::vector<int64_t> input_shape,
                                 std::vector<int> chosen_n_idx,
                                 std::vector<int> chosen_c_idx,
                                 std::vector<int> chosen_h_idx,
                                 std::vector<int> chosen_w_idx);
template <typename T>
std::vector<T> index(std::vector<T> input, std::vector<int64_t> input_shape,
                     std::vector<int> chosen_n_idx,
                     std::vector<int> chosen_c_idx,
                     std::vector<int> chosen_h_idx,
                     std::vector<int> chosen_w_idx) {
  int output_size = chosen_n_idx.size() * chosen_c_idx.size() *
                    chosen_h_idx.size() * chosen_w_idx.size();
  std::vector<T> output(output_size, static_cast<T>(0.0f));
  for (int n_loop = 0; n_loop < chosen_n_idx.size(); n_loop++) {
    for (int c_loop = 0; c_loop < chosen_c_idx.size(); c_loop++) {
      for (int h_loop = 0; h_loop < chosen_h_idx.size(); h_loop++) {
        for (int w_loop = 0; w_loop < chosen_w_idx.size(); w_loop++) {
          int idx0 = chosen_n_idx[n_loop] * input_shape[1] * input_shape[2] *
                         input_shape[3] +
                     chosen_c_idx[c_loop] * input_shape[2] * input_shape[3] +
                     chosen_h_idx[h_loop] * input_shape[3] +
                     chosen_w_idx[w_loop];
          int idx1 = n_loop * chosen_c_idx.size() * chosen_h_idx.size() *
                         chosen_w_idx.size() +
                     c_loop * chosen_h_idx.size() * chosen_w_idx.size() +
                     h_loop * chosen_w_idx.size() + w_loop;
          output[idx1] = input[idx0];
        }
      }
    }
  }
  return output;
}

template std::vector<float> clone(std::vector<float> &input);
template std::vector<half> clone(std::vector<half> &input);
template std::vector<int> clone(std::vector<int> &input);
template std::vector<bool> clone(std::vector<bool> &input);

template <typename T>
std::vector<T> clone(std::vector<T> &input) {
  size_t size = input.size();
  std::vector<T> output(size, 0.0f);
  for (int i = 0; i < size; i++) {
    output[i] = input[i];
  }
  return output;
}

template void index_put(std::vector<float> &input,
                        std::vector<int64_t> input_shape,
                        std::vector<int> chosen_n_idx,
                        std::vector<int> chosen_c_idx,
                        std::vector<int> chosen_h_idx,
                        std::vector<int> chosen_w_idx, std::vector<float> value,
                        bool accumulate);
template void index_put(std::vector<half> &input,
                        std::vector<int64_t> input_shape,
                        std::vector<int> chosen_n_idx,
                        std::vector<int> chosen_c_idx,
                        std::vector<int> chosen_h_idx,
                        std::vector<int> chosen_w_idx, std::vector<half> value,
                        bool accumulate);
template <typename T>
void index_put(std::vector<T> &input, std::vector<int64_t> input_shape,
               std::vector<int> chosen_n_idx, std::vector<int> chosen_c_idx,
               std::vector<int> chosen_h_idx, std::vector<int> chosen_w_idx,
               std::vector<T> value, bool accumulate) {
  int input_w = input_shape[3];
  int input_hw = input_w * input_shape[2];
  int input_chw = input_hw * input_shape[1];
  for (int i = 0; i < value.size(); i++) {
    int idx = chosen_n_idx[i] * input_chw + chosen_c_idx[i] * input_hw +
              chosen_h_idx[i] * input_w + chosen_w_idx[i];
    if (accumulate) {
      input[idx] = input[idx] + value[i];
    } else {
      input[idx] = value[i];
    }
  }
}

template std::vector<float> index_select(std::vector<float> &input,
                                         std::vector<int64_t> input_shape,
                                         size_t dim,
                                         std::vector<int64_t> index);
template std::vector<half> index_select(std::vector<half> &input,
                                        std::vector<int64_t> input_shape,
                                        size_t dim, std::vector<int64_t> index);
template std::vector<int> index_select(std::vector<int> &input,
                                       std::vector<int64_t> input_shape,
                                       size_t dim, std::vector<int64_t> index);

template <typename T>
std::vector<T> index_select(std::vector<T> &input,
                            std::vector<int64_t> input_shape, size_t dim,
                            std::vector<int64_t> index) {
  std::vector<int64_t> output_shape = input_shape;
  output_shape[dim] = index.size();
  size_t output_size = 1;
  for (int i = 0; i < output_shape.size(); i++) {
    output_size *= output_shape[i];
  }
  std::vector<T> output(output_size, static_cast<T>(0.0f));
  int input_w = input_shape[3];
  int input_hw = input_w * input_shape[2];
  int input_chw = input_hw * input_shape[1];
  int output_c = output_shape[1];
  int output_h = output_shape[2];
  int output_w = output_shape[3];
  int output_hw = output_w * output_shape[2];
  int output_chw = output_hw * output_shape[1];
  for (int i = 0; i < output.size(); i++) {
    int n_idx_out = i / output_chw;
    int c_idx_out = (i / output_hw) % output_c;
    int h_idx_out = (i / output_w) % output_h;
    int w_idx_out = i % output_w;
    int n_idx_in = dim == 0 ? index[n_idx_out] : n_idx_out;
    int c_idx_in = dim == 1 ? index[c_idx_out] : c_idx_out;
    int h_idx_in = dim == 2 ? index[h_idx_out] : h_idx_out;
    int w_idx_in = dim == 3 ? index[w_idx_out] : w_idx_out;
    int idx_in = n_idx_in * input_chw + c_idx_in * input_hw +
                 h_idx_in * input_w + w_idx_in;
    output[i] = input[idx_in];
  }
  return output;
}



// template void scatter(std::vector<float> &src, std::vector<int> &index, std::vector<float> &dst);
// template void scatter(std::vector<half> &src, std::vector<int> &index, std::vector<half> &dst);
// template void scatter(std::vector<int> &src, std::vector<int> &index, std::vector<int> &dst);

// template <typename T>
// void scatter(std::vector<T> &src, 
//              std::vector<int> &index, 
//              std::vector<T> &dst) {
    
//     size_t size = src.size();
//     size_t dst_size = dst.size();

//     // 纯粹的 1D 搬运逻辑
//     for (size_t i = 0; i < size; ++i) {
//         int idx_val = index[i];

//         // 基础越界保护 (防止 CPU Segfault)
//         if (idx_val >= 0 && idx_val < dst_size) {
//             // dst[index[i]] = src[i]
//             dst[idx_val] = src[i];
//         }
//     }
// }
template std::vector<float> contiguous(std::vector<float> &input,
                                       std::vector<int64_t> input_shape,
                                       xhcl::format_tag input_ftag,
                                       xhcl::format_tag output_ftag);
template std::vector<half> contiguous(std::vector<half> &input,
                                      std::vector<int64_t> input_shape,
                                      xhcl::format_tag input_ftag,
                                      xhcl::format_tag output_ftag);

template <typename T>
std::vector<T> contiguous(std::vector<T> &input,
                          std::vector<int64_t> input_shape,
                          xhcl::format_tag input_ftag,
                          xhcl::format_tag output_ftag) {
  if (input_ftag != output_ftag) {
    std::vector<T> output(input.size(), static_cast<T>(0.0f));
    int b = input_shape[0];
    int h = 0;
    int w = 0;
    if (input_ftag == xhcl::format_tag::NCHW &&
        output_ftag == xhcl::format_tag::NHWC) {
      h = input_shape[1];
      w = input_shape[2] * input_shape[3];
    } else if (input_ftag == xhcl::format_tag::NHWC &&
               output_ftag == xhcl::format_tag::NCHW) {
      h = input_shape[1] * input_shape[2];
      w = input_shape[3];
    }
    for (int i = 0; i < input.size(); i++) {
      int b_idx = i / (h * w);
      int h_idx = (i / w) % h;
      int w_idx = i % w;
      int idx_out = b_idx * h * w + w_idx * h + h_idx;
      output[idx_out] = input[i];
    }
    return output;
  } else {
    std::vector<T> output = input;
    return output;
  }
}

template std::vector<float> upsample_nearest_2d(
    std::vector<float> &input, std::vector<int64_t> input_shape,
    float scal_factor_);
template std::vector<half> upsample_nearest_2d(std::vector<half> &input,
                                               std::vector<int64_t> input_shape,
                                               float scal_factor_);
template std::vector<int> upsample_nearest_2d(std::vector<int> &input,
                                              std::vector<int64_t> input_shape,
                                              float scal_factor_);

template <typename T>
std::vector<T> upsample_nearest_2d(std::vector<T> &input,
                                   std::vector<int64_t> input_shape,
                                   float scal_factor_) {
  int scal_factor = static_cast<int>(scal_factor_);
  int b_out = input_shape[0] * input_shape[1];
  int h_out = input_shape[2] * scal_factor;
  int w_out = input_shape[3] * scal_factor;
  int h_in = input_shape[2];
  int w_in = input_shape[3];
  int output_size = b_out * h_out * w_out;
  std::vector<T> output(output_size, static_cast<T>(0.0f));

  for (int i = 0; i < output.size(); i++) {
    int b_idx_out = i / (h_out * w_out);
    int h_idx_out = (i / w_out) % h_out;
    int w_idx_out = i % w_out;
    int idx_in = b_idx_out * h_in * w_in + (h_idx_out / scal_factor) * w_in +
                 w_idx_out / scal_factor;
    output[i] = input[idx_in];
  }
  return output;
}

template std::vector<float> upsample_nearest_2d(
    std::vector<float> &input, std::vector<int64_t> input_shape,
    std::vector<int64_t> aim_HW);
template std::vector<half> upsample_nearest_2d(std::vector<half> &input,
                                               std::vector<int64_t> input_shape,
                                               std::vector<int64_t> aim_HW);
template std::vector<int> upsample_nearest_2d(std::vector<int> &input,
                                              std::vector<int64_t> input_shape,
                                              std::vector<int64_t> aim_HW);

template <typename T>
std::vector<T> upsample_nearest_2d(std::vector<T> &input,
                                   std::vector<int64_t> input_shape,
                                   std::vector<int64_t> aim_HW) {
  int scal_factor_h = static_cast<int>(aim_HW[0] / input_shape[2]);
  int scal_factor_w = static_cast<int>(aim_HW[1] / input_shape[3]);
  int b_out = input_shape[0] * input_shape[1];
  int h_out = aim_HW[0];
  int w_out = aim_HW[1];
  int h_in = input_shape[2];
  int w_in = input_shape[3];
  int output_size = b_out * h_out * w_out;
  std::vector<T> output(output_size, static_cast<T>(0.0f));

  for (int i = 0; i < output.size(); i++) {
    int b_idx_out = i / (h_out * w_out);
    int h_idx_out = (i / w_out) % h_out;
    int w_idx_out = i % w_out;
    int idx_in = b_idx_out * h_in * w_in + (h_idx_out / scal_factor_h) * w_in +
                 w_idx_out / scal_factor_w;
    output[i] = input[idx_in];
  }
  return output;
}

template std::vector<float> upsample_nearest_2d(
    std::vector<float> &input, std::vector<int64_t> input_shape, float h_scal,
    float w_scal);
template std::vector<half> upsample_nearest_2d(std::vector<half> &input,
                                               std::vector<int64_t> input_shape,
                                               float h_scal, float w_scal);
template std::vector<int> upsample_nearest_2d(std::vector<int> &input,
                                              std::vector<int64_t> input_shape,
                                              float h_scal, float w_scal);

template <typename T>
std::vector<T> upsample_nearest_2d(std::vector<T> &input,
                                   std::vector<int64_t> input_shape,
                                   float h_scal, float w_scal) {
  int h_scal_i = static_cast<int>(h_scal);
  int w_scal_i = static_cast<int>(w_scal);
  int b_out = input_shape[0] * input_shape[1];
  int h_out = h_scal_i * input_shape[2];
  int w_out = w_scal_i * input_shape[3];
  int h_in = input_shape[2];
  int w_in = input_shape[3];
  int output_size = b_out * h_out * w_out;
  std::vector<T> output(output_size, static_cast<T>(0.0f));

  for (int i = 0; i < output.size(); i++) {
    int b_idx_out = i / (h_out * w_out);
    int h_idx_out = (i / w_out) % h_out;
    int w_idx_out = i % w_out;
    int idx_in = b_idx_out * h_in * w_in + (h_idx_out / h_scal_i) * w_in +
                 w_idx_out / w_scal_i;
    output[i] = input[idx_in];
  }
  return output;
}

template std::vector<float> repeat(std::vector<float> &input,
                                   std::vector<int64_t> input_shape,
                                   std::vector<int> repeats);
template std::vector<half> repeat(std::vector<half> &input,
                                  std::vector<int64_t> input_shape,
                                  std::vector<int> repeats);
template <typename T>
std::vector<T> repeat(std::vector<T> &input, std::vector<int64_t> input_shape,
                      std::vector<int> repeats) {
  int input_n = input_shape[0];
  int input_c = input_shape[1];
  int input_h = input_shape[2];
  int input_w = input_shape[3];
  int input_hw = input_h * input_w;
  int input_chw = input_c * input_hw;
  std::vector<int64_t> output_shape;
  for (int i = 0; i < input_shape.size(); i++) {
    output_shape.push_back(input_shape[i] * repeats[i]);
  }
  int output_c = output_shape[1];
  int output_h = output_shape[2];
  int output_w = output_shape[3];
  int output_hw = output_h * output_w;
  int output_chw = output_c * output_hw;
  int output_size = 1;
  for (int i = 0; i < output_shape.size(); i++) {
    output_size *= output_shape[i];
  }
  std::vector<T> output(output_size, static_cast<T>(0.0f));

  for (int i = 0; i < output.size(); i++) {
    int n_idx_out = i / output_chw;
    int c_idx_out = (i / output_hw) % output_c;
    int h_idx_out = (i / output_w) % output_h;
    int w_idx_out = i % output_w;
    int n_idx_in = n_idx_out % input_n;
    int c_idx_in = c_idx_out % input_c;
    int h_idx_in = h_idx_out % input_h;
    int w_idx_in = w_idx_out % input_w;
    int idx_in = n_idx_in * input_chw + c_idx_in * input_hw +
                 h_idx_in * input_w + w_idx_in;
    output[i] = (input[idx_in]);
  }
  return output;
}

template std::vector<float> stack(std::vector<float> &input0,
                                  std::vector<float> &input1,
                                  std::vector<int64_t> input_shape, int dim);
template std::vector<half> stack(std::vector<half> &input0,
                                 std::vector<half> &input1,
                                 std::vector<int64_t> input_shape, int dim);
template <typename T>
std::vector<T> stack(std::vector<T> &input0, std::vector<T> &input1,
                     std::vector<int64_t> input_shape, int dim) {
  std::vector<T> output(input0.size() * 2, static_cast<T>(0.0f));
  int cal_base0 = 1;
  switch (dim) {
    case 0:
      cal_base0 = input_shape[0] * input_shape[1] * input_shape[2];
      break;
    case 1:
      cal_base0 = input_shape[1] * input_shape[2];
      break;
    case 2:
      cal_base0 = input_shape[2];
      break;
    case 3:
      cal_base0 = 1;
      break;
  }
  int cal_base1 = 2 * cal_base0;
  for (int i = 0; i < output.size(); i++) {
    int idx_in = static_cast<int>(i / cal_base1) * cal_base0 + i % cal_base0;
    output[i] = (i / cal_base0) % 2 == 0 ? input0[idx_in] : input1[idx_in];
  }
  return output;
}

}  // namespace cpu_base
