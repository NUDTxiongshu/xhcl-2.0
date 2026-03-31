#include "cpu_common.hpp"

namespace cpu_base {
template void reduceadd(std::vector<float> &input, std::vector<float> &output);
template void reduceadd(std::vector<half> &input, std::vector<half> &output);
template void reduceadd(std::vector<int8_t> &input,
                        std::vector<int8_t> &output);

template <typename T>
void reduceadd(std::vector<T> &input, std::vector<T> &output) {
  float tmp = 0.0f;
  for (int i = 0; i < input.size(); i++) {
    tmp += static_cast<float>(input[i]);
  }
  output[0] = static_cast<T>(tmp);
}

template void reduceand(std::vector<int> &input, std::vector<int> &output);
template void reduceand(std::vector<int16_t> &input, std::vector<int16_t> &output);
template void reduceand(std::vector<int8_t> &input,
                        std::vector<int8_t> &output);

template <typename T>
void reduceand(std::vector<T> &input, std::vector<T> &output) {
  T tmp = input[0];
  for (int i = 1; i < input.size(); i++) {
    tmp = input[i] && tmp;
  }
  output[0] = tmp;
}

template void reduceargmax(std::vector<float> &input, std::vector<int> &output);
template void reduceargmax(std::vector<half> &input, std::vector<int> &output);

template <typename T>
void reduceargmax(std::vector<T> &input, std::vector<int> &output) {
  float tmp = 0;
  int idx = 0;
  for (int i = 0; i < input.size(); i++) {
    float in = std::fabs(static_cast<float>(input[i]));
    if (in > tmp) {
      idx = i;
      tmp = in;
    }
  }
  output[0] = idx;
}

template <>
void reduceargmax(std::vector<int8_t> &input, std::vector<int> &output) {
  int8_t tmp = 0;
  int idx = 0;
  for (int i = 0; i < input.size(); i++) {
    int8_t in = std::abs(input[i]);
    if (in > tmp) {
      idx = i;
      tmp = in;
    }
  }
  output[0] = idx;
}

}  // namespace cpu_base
