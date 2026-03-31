#include "cpu_common.hpp"

namespace cpu_base {
template void rsub(std::vector<float> &input0, std::vector<float> &input1,
                   std::vector<float> &output);
template void rsub(std::vector<half> &input0, std::vector<half> &input1,
                   std::vector<half> &output);

template <typename T>
void rsub(std::vector<T> &input0, std::vector<T> &input1,
          std::vector<T> &output) {
  for (int i = 0; i < input0.size(); i++) {
    output[i] = input1[i] - input0[i];
  }
}

}  // namespace cpu_base
