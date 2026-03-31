#include "cpu_common.hpp"

namespace cpu_base {

template void clamp(std::vector<float> &input, float upper, float lower);
template void clamp(std::vector<half> &input, float upper, float lower);

template <typename T>
void clamp(std::vector<T> &input, float upper, float lower) {
  for (int i = 0; i < input.size(); i++) {
    if (static_cast<float>(input[i]) < lower) {
      input[i] = lower;
    } else if (static_cast<float>(input[i]) > upper) {
      input[i] = upper;
    } else if (lower > upper) {
      input[i] = lower;
    }
  }
}

}  // namespace cpu_base
