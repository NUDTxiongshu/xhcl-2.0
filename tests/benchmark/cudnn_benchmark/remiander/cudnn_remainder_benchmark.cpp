#include "cudnn_benchmark.hpp"

namespace cudnn_benchmark {
void remainder(cudnnHandle_t handle, void *d_input, void *d_input1,
               cudnnTensorDescriptor_t inputDesc, void *d_output,
               cudnnTensorDescriptor_t outputDesc, size_t memcpy_size,
               cudnnOpTensorDescriptor_t remainder_desc0,
               cudnnOpTensorDescriptor_t remainder_desc1, const float *alpha1,
               const float *alpha2, const float *beta) {
  CUDNN_CALL(cudnnOpTensor(handle, remainder_desc0, alpha1, outputDesc, d_input,
                           alpha2, inputDesc, d_input1, beta, outputDesc,
                           d_output));
  CUDNN_CALL(cudnnOpTensor(handle, remainder_desc1, alpha1, outputDesc, d_input,
                           alpha2, inputDesc, d_input1, beta, outputDesc,
                           d_output));
}
}  // namespace cudnn_benchmark
