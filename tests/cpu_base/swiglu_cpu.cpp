#include "cpu_common.hpp"

namespace cpu_base {

template void swiglu(std::vector<float> &input, std::vector<float> &weight,
              std::vector<float> &bias, std::vector<float> &output,
              float beta, int M, int N, int K);
template void swiglu(std::vector<half> &input, std::vector<half> &weight,
              std::vector<half> &bias, std::vector<half> &output,
              float beta, int M, int N, int K);

template <typename T>
void swiglu(std::vector<T> &input, std::vector<T> &weight,
              std::vector<T> &bias, std::vector<T> &output,
              float beta, int M, int N, int K) {
    for (int i = 0; i < M; i++) {
      std::vector<float> accun_up(N, 0.0f);
      std::vector<float> accun_gate(N, 0.0f);

      for (int k = 0; k < K; k++) {
        for (int j = 0; j < N; j++) {
          accun_gate[j] += static_cast<float>(input[i * K + k]) * static_cast<float>(weight[k * 2 * N + j]);
          accun_up[j] += static_cast<float>(input[i * K + k]) * static_cast<float>(weight[k * 2 * N + N + j]);
        }
      }

      for (int j = 0; j < N; j++) {
        accun_gate[j] += static_cast<float>(bias[j]);
        accun_up[j] += static_cast<float>(bias[N + j]);
        output[i * N + j] = accun_gate[j] / (1 + std::exp(-accun_gate[j])) * accun_up[j];
      }
    }
}
}  // namespace cpu_base