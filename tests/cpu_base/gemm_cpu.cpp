#include "cpu_common.hpp"

namespace cpu_base {

template void gemm(std::vector<float>& l_input, std::vector<float>& r_input,
          std::vector<float>& output, int64_t M, int64_t N, int64_t K);

template void gemm(std::vector<half>& l_input, std::vector<half>& r_input,
          std::vector<half>& output, int64_t M, int64_t N, int64_t K);
          
template <typename T>
void gemm(std::vector<T>& l_input, std::vector<T>& r_input,
          std::vector<T>& output, int64_t M, int64_t N, int64_t K) {
  for (int m = 0; m < M; m++) {
    for (int n = 0; n < N; n++) {
      float accum = 0.0f;
      for (int k = 0; k < K; k++) {
        accum += static_cast<float>(l_input[m * K + k]) * static_cast<float>(r_input[k * N + n]);
      }
      output[m * N + n] = accum;
    }
  }
}

}  // namespace cpu_base
