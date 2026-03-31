#include "cpu_common.hpp"

namespace cpu_base {
template void fusion_addcdiv(std::vector<float> &input0,
                             std::vector<float> &input1,
                             std::vector<float> &input2,
                             std::vector<float> &output, void *value);
template void fusion_addcdiv(std::vector<half> &input0,
                             std::vector<half> &input1,
                             std::vector<half> &input2,
                             std::vector<half> &output, void *value);

template <typename T>
void fusion_addcdiv(std::vector<T> &input0, std::vector<T> &input1,
                    std::vector<T> &input2, std::vector<T> &output,
                    void *value) {
  size_t input_size = input0.size();
  const float value_t = *static_cast<float*>(value);
  for (int i = 0; i < input_size; i++) {
    output[i] = static_cast<float>(input0[i]) + value_t * static_cast<float>(input1[i]) / static_cast<float>(input2[i]);
  }
}


}  // namespace cpu_base
