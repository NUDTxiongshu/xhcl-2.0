#include "cudnn_benchmark.hpp"

namespace cudnn_benchmark {
void batchnormal_inference(cudnn_common& cudnn_common,
                           cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc,
                           float* d_scale, float* d_bias, float* d_runningMean,
                           float* d_runningVariance, float* alpha, float* beta,
                           float epsilon) {
  //   double exponentialAverageFactor = 1.0;
  CUDNN_CALL(cudnnBatchNormalizationForwardInference(
      cudnn_common.handle, CUDNN_BATCHNORM_SPATIAL, alpha, beta,
      cudnn_common.input_desc, cudnn_common.d_input, cudnn_common.output_desc,
      cudnn_common.d_output, bnScaleBiasMeanVarDesc, d_scale, d_bias,
      d_runningMean, d_runningVariance, epsilon));
}
}  // namespace cudnn_benchmark
