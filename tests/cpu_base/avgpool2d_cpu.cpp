#include "cpu_common.hpp"

namespace cpu_base {
template void avgpool2d(std::vector<float> &input, std::vector<float> &output,
                        xhcl::dims &kernel_size, xhcl::dims &stride,
                        xhcl::dims &padding, xhcl::dims &i_dims);
template void avgpool2d(std::vector<half> &input, std::vector<half> &output,
                        xhcl::dims &kernel_size, xhcl::dims &stride,
                        xhcl::dims &padding, xhcl::dims &i_dims);

template <typename T>
void avgpool2d(std::vector<T> &input, std::vector<T> &output,
               xhcl::dims &kernel_size, xhcl::dims &stride, xhcl::dims &padding,
               xhcl::dims &i_dims) {
  int batch_size = i_dims[0];
  int channels = i_dims[1];
  int input_height = i_dims[2];
  int input_width = i_dims[3];
  int kernel_h = kernel_size[2];
  int kernel_w = kernel_size[3];
  int stride_h = stride[2];
  int stride_w = stride[3];
  int pad_h = padding[2];
  int pad_w = padding[3];

  // 计算输出尺寸
  int output_height = (input_height + 2 * pad_h - kernel_h) / stride_h + 1;
  int output_width = (input_width + 2 * pad_w - kernel_w) / stride_w + 1;

  // 遍历每个batch
  output.resize(batch_size * channels * output_height * output_width);

  // 输入数据有padding, 所以我们需要扩展输入数据
  std::vector<T> padded_input(
      (input_height + 2 * pad_h) * (input_width + 2 * pad_w),
      static_cast<T>(0.0f));
  // 对于每个图像
  for (int b = 0; b < batch_size; ++b) {
    // 遍历每个通道
    for (int c = 0; c < channels; ++c) {
      // 填充输入数据
      for (int i = 0; i < input_height; ++i) {
        for (int j = 0; j < input_width; ++j) {
          padded_input[(i + pad_h) * (input_width + 2 * pad_w) + (j + pad_w)] =
              input[(b * channels + c) * input_height * input_width +
                    i * input_width + j];
        }
      }

      // 执行池化操作
      for (int i = 0; i < output_height; ++i) {
        for (int j = 0; j < output_width; ++j) {
          T sum = static_cast<T>(0.0f);
          int count = 0;

          // 在输入数据中提取每个池化区域
          for (int m = 0; m < kernel_h; ++m) {
            for (int n = 0; n < kernel_w; ++n) {
              int row = i * stride_h + m;
              int col = j * stride_w + n;

              // 检查是否在有效的范围内（处理padding）
              if (row < input_height + pad_h && col < input_width + pad_w) {
                sum = sum + padded_input[row * (input_width + 2 * pad_w) + col];
                count++;
              }
            }
          }
          // 计算平均值
          output[(b * channels + c) * output_height * output_width +
                 i * output_width + j] = static_cast<float>(sum) / count;
        }
      }
    }
  }
}

// void avgpool2d_fp16(std::vector<half> &input, std::vector<half> &output,
//                     xhcl::dims &kernel_size, xhcl::dims &stride,
//                     xhcl::dims &paddings) {
//   size_t input_size = input.size();
//   size_t output_size = output.size();
//   for (int i = 0; i < output_size; i++) {
//     float output_tmp = 0.0f;
//     for (int j = 0; j < input_size; j++) {
//       float input_tmp = static_cast<float>(input[j]);
//       float weight_tmp = static_cast<float>(weight[i + j * output_size]);
//       output_tmp += input_tmp * weight_tmp;
//     }
//     output_tmp += static_cast<float>(bias[i]);
//     output[i] = static_cast<half>(output_tmp);
//   }
// }

}  // namespace cpu_base
