#include "cpu_common.hpp"

namespace cpu_base {
template void dropout(std::vector<float> &input, std::vector<float> &output,
                      double p);
template void dropout(std::vector<half> &input, std::vector<half> &output,
                      double p);

template <typename T>
void dropout(std::vector<T> &input, std::vector<T> &output, double p) {
  // random array
  std::random_device rd;
  static std::mt19937 mt(rd());
  std::bernoulli_distribution bnl_dist(p);
  for (int i = 0; i < input.size(); i++) {
    if (bnl_dist(mt) == true) {
      output[i] = input[i];
    } else {
      output[i] = 0.0f;
    }
  }
}

}  // namespace cpu_base
