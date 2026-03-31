#include "cpu_common.hpp"

namespace cpu_base {
template void iamax(std::vector<float> &input, std::vector<int> &output);
template void iamax(std::vector<half> &input, std::vector<int> &output);

template <typename T>
void iamax(std::vector<T> &input, std::vector<int> &output) {
  float refer = -100000000;
  int result = -1;
  size_t input_size = input.size();
  for (int i = 0; i < input_size; i++) {
    if (static_cast<float>(input[i]) > refer) {
      result = i;
      refer = input[i];
    }
  }
  output[0] = result + 1;
}

void iamax_fp16(std::vector<half> &input, std::vector<int> &output) {
  float refer = -100000000;
  int result = -1;
  size_t input_size = input.size();
  for (int i = 0; i < input_size; i++) {
    float i_data = static_cast<float>(input[i]);
    if (i_data > refer) {
      result = i;
      refer = i_data;
    }
  }
  output[0] = result + 1;
}

}  // namespace cpu_base
