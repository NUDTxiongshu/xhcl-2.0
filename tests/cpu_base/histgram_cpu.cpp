#include "cpu_common.hpp"

namespace cpu_base {
template void histgram(std::vector<float> &input,
                std::vector<int> &output, int num_levels, float lower_level, 
                float upper_level);
template void histgram(std::vector<half> &input,
                std::vector<int> &output, int num_levels, float lower_level, 
                float upper_level);

template <typename T>
void histgram(std::vector<T> &input, std::vector<int> &output,
              int num_levels, float lower_level, float upper_level) {
  float bin_width = (upper_level - lower_level) / num_levels;
  for (int i = 0; i < input.size(); i++) {
    float in = static_cast<float>(input[i]);
    if (in >= lower_level && in < upper_level) {
        int idx = (in - lower_level) / bin_width;
        output[idx]++;
    }
  }
}
}  // namespace cpu_base