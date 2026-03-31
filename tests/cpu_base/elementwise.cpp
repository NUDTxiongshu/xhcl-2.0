#include "cpu_common.hpp"

namespace cpu_base {

template void add(std::vector<float> &input0, std::vector<float> &input1,
                  std::vector<float> &output);
template void add(std::vector<half> &input0, std::vector<half> &input1,
                  std::vector<half> &output);

template <typename T>
void add(std::vector<T> &input0, std::vector<T> &input1,
         std::vector<T> &output) {
  for (int i = 0; i < input0.size(); i++) {
    output[i] = input0[i] + input1[i];
  }
}

template void sub(std::vector<float> &input0, std::vector<float> &input1,
                  std::vector<float> &output);
template void sub(std::vector<half> &input0, std::vector<half> &input1,
                  std::vector<half> &output);

template <typename T>
void sub(std::vector<T> &input0, std::vector<T> &input1,
         std::vector<T> &output) {
  for (int i = 0; i < input0.size(); i++) {
    output[i] = input0[i] - input1[i];
  }
}

template void div(std::vector<float> &input0, std::vector<float> &input1,
                  std::vector<float> &output);
template void div(std::vector<half> &input0, std::vector<half> &input1,
                  std::vector<half> &output);

template <typename T>
void div(std::vector<T> &input0, std::vector<T> &input1,
         std::vector<T> &output) {
  for (int i = 0; i < input0.size(); i++) {
    output[i] = input0[i] / input1[i];
  }
}

template void mul(std::vector<float> &input0, std::vector<float> &input1,
                  std::vector<float> &output);
template void mul(std::vector<half> &input0, std::vector<half> &input1,
                  std::vector<half> &output);
template void mul(std::vector<xhcl::bfloat16> &input0,
                  std::vector<xhcl::bfloat16> &input1,
                  std::vector<xhcl::bfloat16> &output);
template void mul(std::vector<int8_t> &input0, std::vector<int8_t> &input1,
                  std::vector<int8_t> &output);

template <typename T>
void mul(std::vector<T> &input0, std::vector<T> &input1,
         std::vector<T> &output) {
  for (int i = 0; i < input0.size(); i++) {
    output[i] = input0[i] * input1[i];
  }
}

template void neg(std::vector<float> &input, std::vector<float> &output);
template void neg(std::vector<half> &input, std::vector<half> &output);

template <typename T>
void neg(std::vector<T> &input, std::vector<T> &output) {
  for (int i = 0; i < input.size(); i++) {
    output[i] = - static_cast<float>(input[i]);
  }
}

template void pow(std::vector<float> &input0, std::vector<float> &input1,
                  std::vector<float> &output);
template void pow(std::vector<half> &input0, std::vector<half> &input1,
                  std::vector<half> &output);

template <typename T>
void pow(std::vector<T> &input0, std::vector<T> &input1,
         std::vector<T> &output) {
  for (int i = 0; i < input0.size(); i++) {
    output[i] =
        std::pow(static_cast<float>(input0[i]), static_cast<float>(input1[i]));
  }
}

template void reciprocal(std::vector<float> &input, std::vector<float> &output);
template void reciprocal(std::vector<half> &input, std::vector<half> &output);

template <typename T>
void reciprocal(std::vector<T> &input, std::vector<T> &output) {
  for (int i = 0; i < input.size(); i++) {
    output[i] = 1.0f / static_cast<float>(input[i]);
  }
}

template void maximum(std::vector<float> &input0, std::vector<float> &input1,
                      std::vector<float> &output);
template void maximum(std::vector<half> &input0, std::vector<half> &input1,
                      std::vector<half> &output);

template <typename T>
void maximum(std::vector<T> &input0, std::vector<T> &input1,
             std::vector<T> &output) {
  for (int i = 0; i < input0.size(); i++) {
    if (input0[i] >= input1[i]) {
      output[i] = input0[i];
    } else {
      output[i] = input1[i];
    }
  }
}

template void minimum(std::vector<float> &input0, std::vector<float> &input1,
                      std::vector<float> &output);
template void minimum(std::vector<half> &input0, std::vector<half> &input1,
                      std::vector<half> &output);

template <typename T>
void minimum(std::vector<T> &input0, std::vector<T> &input1,
             std::vector<T> &output) {
  for (int i = 0; i < input0.size(); i++) {
    if (input0[i] <= input1[i]) {
      output[i] = input0[i];
    } else {
      output[i] = input1[i];
    }
  }
}

template void atan(std::vector<float> &input, std::vector<float> &output);
template void atan(std::vector<half> &input, std::vector<half> &output);

template <typename T>
void atan(std::vector<T> &input, std::vector<T> &output) {
  for (int i = 0; i < input.size(); i++) {
    output[i] = std::atan(static_cast<float>(input[i]));
  }
}

template void divide_(std::vector<float> &input, std::vector<float> &output);
template void divide_(std::vector<half> &input, std::vector<half> &output);

template <typename T>
void divide_(std::vector<T> &input, std::vector<T> &output) {
  float tmp;
  for (int i = 0; i < input.size(); i++) {
    tmp = input[i] / output[i];
    output[i] = tmp;
  }
}

template void exp(std::vector<float> &input, std::vector<float> &output);
template void exp(std::vector<half> &input, std::vector<half> &output);

template <typename T>
void exp(std::vector<T> &input, std::vector<T> &output) {
  for (int i = 0; i < input.size(); i++) {
    output[i] = std::exp(static_cast<float>(input[i]));
  }
}

template void log(std::vector<float> &input, std::vector<float> &output);
template void log(std::vector<half> &input, std::vector<half> &output);

template <typename T>
void log(std::vector<T> &input, std::vector<T> &output) {
  for (int i = 0; i < input.size(); i++) {
    output[i] = std::log(static_cast<float>(input[i]));
  }
}

template void sqrt(std::vector<float> &input, std::vector<float> &output);
template void sqrt(std::vector<half> &input, std::vector<half> &output);

template <typename T>
void sqrt(std::vector<T> &input, std::vector<T> &output) {
  for (int i = 0; i < input.size(); i++) {
    output[i] = std::sqrt(static_cast<float>(input[i]));
  }
}

template void cos(std::vector<float> &input, std::vector<float> &output);
template void cos(std::vector<half> &input, std::vector<half> &output);

template <typename T>
void cos(std::vector<T> &input, std::vector<T> &output) {
  for (int i = 0; i < input.size(); i++) {
    output[i] = std::cos(static_cast<float>(input[i]));
  }
}

template void sin(std::vector<float> &input, std::vector<float> &output);
template void sin(std::vector<half> &input, std::vector<half> &output);

template <typename T>
void sin(std::vector<T> &input, std::vector<T> &output) {
  for (int i = 0; i < input.size(); i++) {
    output[i] = std::sin(static_cast<float>(input[i]));
  }
}

template void max(std::vector<float> &input, std::vector<float> &output);
template void max(std::vector<half> &input, std::vector<half> &output);

template <typename T>
void max(std::vector<T> &input, std::vector<T> &output) {
  T tmp = input[0];
  for (int i = 0; i < input.size(); i++) {
    if (input[i] > tmp) {
      tmp = input[i];
    }
  }
  output[0] = tmp;
}

template void min(std::vector<float> &input, std::vector<float> &output);
template void min(std::vector<half> &input, std::vector<half> &output);

template <typename T>
void min(std::vector<T> &input, std::vector<T> &output) {
  T tmp = input[0];
  for (int i = 0; i < input.size(); i++) {
    if (input[i] < tmp) {
      tmp = input[i];
    }
  }
  output[0] = tmp;
}

template void eq(std::vector<float> &input0, std::vector<float> &input1,
                 std::vector<bool> &output);
template void eq(std::vector<half> &input0, std::vector<half> &input1,
                 std::vector<bool> &output);

template <typename T>
void eq(std::vector<T> &input0, std::vector<T> &input1,
        std::vector<bool> &output) {
  for (int i = 0; i < input0.size(); i++) {
    if (input0[i] == input1[i]) {
      output[i] = true;
    } else {
      output[i] = false;
    }
  }
}

template void gt(std::vector<float> &input0, std::vector<float> &input1,
                 std::vector<bool> &output);
template void gt(std::vector<half> &input0, std::vector<half> &input1,
                 std::vector<bool> &output);

template <typename T>
void gt(std::vector<T> &input0, std::vector<T> &input1,
        std::vector<bool> &output) {
  for (int i = 0; i < input0.size(); i++) {
    if (input0[i] > input1[i]) {
      output[i] = true;
    } else {
      output[i] = false;
    }
  }
}

template void lt(std::vector<float> &input0, std::vector<float> &input1,
                 std::vector<bool> &output);
template void lt(std::vector<half> &input0, std::vector<half> &input1,
                 std::vector<bool> &output);

template <typename T>
void lt(std::vector<T> &input0, std::vector<T> &input1,
        std::vector<bool> &output) {
  for (int i = 0; i < input0.size(); i++) {
    if (input0[i] < input1[i]) {
      output[i] = true;
    } else {
      output[i] = false;
    }
  }
}

template void ge(std::vector<float> &input0, std::vector<float> &input1,
                 std::vector<bool> &output);
template void ge(std::vector<half> &input0, std::vector<half> &input1,
                 std::vector<bool> &output);

template <typename T>
void ge(std::vector<T> &input0, std::vector<T> &input1,
        std::vector<bool> &output) {
  for (int i = 0; i < input0.size(); i++) {
    if (input0[i] >= input1[i]) {
      output[i] = true;
    } else {
      output[i] = false;
    }
  }
}

// template void bitwise_and(std::vector<float> &input0, std::vector<T> &input1,
//                           std::vector<float> &output);
// template void bitwise_and(std::vector<float> &input0, std::vector<T> &input1,
//                           std::vector<float> &output);

// template <typename T>
// only support int
void bitwise_and(std::vector<int> &input0, std::vector<int> &input1,
                 std::vector<int> &output) {
  for (int i = 0; i < input0.size(); i++) {
    output[i] = input0[i] & input1[i];
  }
}

void bitwise_or(std::vector<int> &input0, std::vector<int> &input1,
                 std::vector<int> &output) {
 for (int i = 0; i < input0.size(); i++) {
    output[i] = input0[i] || input1[i];
  }
}

void bitwise_xor(std::vector<int> &input0, std::vector<int> &input1,
                 std::vector<int> &output) {
  for (int i = 0; i < input0.size(); i++) {
    output[i] = input0[i] ^ input1[i];
  }
}

void bitwise_not(std::vector<int> &input0, std::vector<int> &input1,
                 std::vector<int> &output) {
  for (int i = 0; i < input0.size(); i++) {
    output[i] = !input0[i];
  }
}

void bitwise_shift_left(std::vector<int> &input0, std::vector<int> &input1,
                 std::vector<int> &output, int alpha) {
  for (int i = 0; i < input0.size(); i++) {
    output[i] = input0[i] << alpha;
  }
}

void bitwise_shift_right(std::vector<int> &input0, std::vector<int> &input1,
                 std::vector<int> &output, int alpha) {
  for (int i = 0; i < input0.size(); i++) {
    output[i] = input0[i] >> alpha;
  }
}
}  // namespace cpu_base
