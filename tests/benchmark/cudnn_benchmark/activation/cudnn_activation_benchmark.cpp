#include "cudnn_benchmark.hpp"

namespace cudnn_benchmark {
void activation(cudnn_common& cudnn_common,
                cudnnActivationDescriptor_t activation_desc, const float* alpha,
                const float* beta) {
  CUDNN_CALL(cudnnActivationForward(
      cudnn_common.handle, activation_desc, alpha, cudnn_common.input_desc,
      cudnn_common.d_input, beta, cudnn_common.output_desc,
      cudnn_common.d_output));
}
}  // namespace cudnn_benchmark
