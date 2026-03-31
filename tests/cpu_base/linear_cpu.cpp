#include "cpu_common.hpp"

namespace cpu_base {
template void linear(std::vector<float> &input, std::vector<float> &output,
                     std::vector<float> &weight, std::vector<float> &bias);
template void linear(std::vector<half> &input, std::vector<half> &output,
                     std::vector<half> &weight, std::vector<half> &bias);

template void linear_aten(std::vector<float> &input, std::vector<float> &output,
                          std::vector<float> &weight, std::vector<float> &bias,
                          size_t batch_size, size_t input_size);
template void linear_aten(std::vector<half> &input, std::vector<half> &output,
                          std::vector<half> &weight, std::vector<half> &bias,
                          size_t batch_size, size_t input_size);

template <typename T>
void linear(std::vector<T> &input, std::vector<T> &output,
            std::vector<T> &weight, std::vector<T> &bias) {
  size_t input_size = input.size();
  size_t output_size = output.size();
  for (int i = 0; i < output_size; i++) {
    double output_tmp = 0.0f;
    for (int j = 0; j < input_size; j++) {
      double input_tmp = static_cast<double>(input[j]);
      double weight_tmp = static_cast<double>(weight[i + j * output_size]);
      output_tmp += input_tmp * weight_tmp;
    }
    output_tmp += static_cast<double>(bias[i]);
    output[i] = static_cast<T>(output_tmp);
  }
}
template <typename T>
void linear_aten(std::vector<T> &input, std::vector<T> &output,
                 std::vector<T> &weight, std::vector<T> &bias,
                 size_t batch_size, size_t input_size) {
  // size_t input_size = input.size();
  size_t output_size = output.size();
  for (int b = 0; b < batch_size; ++b) {
    for (int i = 0; i < output_size; ++i) {
      double output_tmp = 0.0f;
      for (int j = 0; j < input_size; ++j) {
        double input_tmp = static_cast<double>(input[b * input_size + j]);
        double weight_tmp = static_cast<double>(weight[j + i * input_size]);
        output_tmp += input_tmp * weight_tmp;
      }
      output_tmp += static_cast<double>(bias[i]);
      output[b * output_size + i] = static_cast<T>(output_tmp);
    }
  }
}

void linear_fp16(std::vector<half> &input, std::vector<half> &output,
                 std::vector<half> &weight, std::vector<half> &bias) {
  size_t input_size = input.size();
  size_t output_size = output.size();
  for (int i = 0; i < output_size; ++i) {
    float output_tmp = 0.0f;
    for (int j = 0; j < input_size; ++j) {
      float input_tmp = static_cast<float>(input[j]);
      float weight_tmp = static_cast<float>(weight[i + j * output_size]);
      output_tmp += input_tmp * weight_tmp;
    }
    output_tmp += static_cast<float>(bias[i]);
    output[i] = static_cast<half>(output_tmp);
  }
}

}  // namespace cpu_base
