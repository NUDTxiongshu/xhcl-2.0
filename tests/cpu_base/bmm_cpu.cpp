#include "cpu_common.hpp"

namespace cpu_base {

template void bmm(std::vector<float>& l_input, std::vector<float>& r_input,
                  std::vector<float>& output, int64_t B, int64_t M, int64_t N,
                  int64_t K);
template void bmm(std::vector<half>& l_input, std::vector<half>& r_input,
                  std::vector<half>& output, int64_t B, int64_t M, int64_t N,
                  int64_t K);

template <typename T>
void bmm(std::vector<T>& l_input, std::vector<T>& r_input,
         std::vector<T>& output, int64_t B, int64_t M, int64_t N, int64_t K) {
  for (int b = 0; b < B; ++b) {
    for (int m = 0; m < M; ++m) {
      for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) {
          output[b * M * N + m * N + n] =
              output[b * M * N + m * N + n] +
              l_input[b * M * K + m * K + k] * r_input[b * K * N + k * N + n];
        }
      }
    }
  }
}

}  // namespace cpu_base
