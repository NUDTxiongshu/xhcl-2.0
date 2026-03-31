#include "cudnn_benchmark.hpp"

namespace cudnn_benchmark {
void elementwise(cudnn_common& cudnn_common,
                 cudnnOpTensorDescriptor_t elementwise_desc,
                 const float* alpha1, const float* alpha2, const float* beta) {
  CUDNN_CALL(cudnnOpTensor(cudnn_common.handle, elementwise_desc, alpha1,
                           cudnn_common.input_desc, cudnn_common.d_input,
                           alpha2, cudnn_common.input_desc,
                           cudnn_common.d_input1, beta,
                           cudnn_common.output_desc, cudnn_common.d_output));
}
}  // namespace cudnn_benchmark
