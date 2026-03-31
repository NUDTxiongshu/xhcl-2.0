#include "cpu_common.hpp"

namespace cpu_base {

template void relu(std::vector<float> &input, std::vector<float> &output);
template void relu(std::vector<half> &input, std::vector<half> &output);
template void relu(std::vector<int> &input, std::vector<int> &output);
template <typename T>
void relu(std::vector<T> &input, std::vector<T> &output) {
  for (int i = 0; i < input.size(); i++) {
    if (static_cast<float>(input[i]) < 0.0) {
      output[i] = 0.0;
    } else {
      output[i] = input[i];
    }
  }
}

template void sigmoid(std::vector<float> &input, std::vector<float> &output);
template void sigmoid(std::vector<half> &input, std::vector<half> &output);
template void sigmoid(std::vector<int> &input, std::vector<int> &output);
template <typename T>
void sigmoid(std::vector<T> &input, std::vector<T> &output) {
  for (int i = 0; i < input.size(); i++) {
    output[i] = 1.0 / (1.0 + std::exp(-static_cast<float>(input[i])));
  }
}

template void gelu(std::vector<float> &input, std::vector<float> &output);
template void gelu(std::vector<half> &input, std::vector<half> &output);
template void gelu(std::vector<int> &input, std::vector<int> &output);
template <typename T>
void gelu(std::vector<T> &input, std::vector<T> &output) {
  float pi = 3.141593f;
  for (int i = 0; i < input.size(); i++) {
    output[i] = static_cast<float>(input[i]) * (1.0f / (1.0f + std::exp(static_cast<float>(input[i]) * (-1.702f))));
  }
}

template void silu(std::vector<float> &input, std::vector<float> &output);
template void silu(std::vector<half> &input, std::vector<half> &output);
template void silu(std::vector<int> &input, std::vector<int> &output);
template <typename T>
void silu(std::vector<T> &input, std::vector<T> &output) {
  for (int i = 0; i < input.size(); i++) {
    output[i] = static_cast<float>(input[i]) / (1 + std::exp(-1.0 * static_cast<float>(input[i])));
  }
}

template void tanh(std::vector<float> &input, std::vector<float> &output);
template void tanh(std::vector<half> &input, std::vector<half> &output);
template void tanh(std::vector<int> &input, std::vector<int> &output);
template <typename T>
void tanh(std::vector<T> &input, std::vector<T> &output) {
  for (int i = 0; i < input.size(); i++) {
    output[i] = std::tanh(static_cast<float>(input[i]));
  }
}

}  // namespace cpu_base
