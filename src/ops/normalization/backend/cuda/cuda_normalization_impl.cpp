#ifndef __CUDA_NORMALIZATION_IMPL_CPP__
#define __CUDA_NORMALIZATION_IMPL_CPP__

#include "cuda_normalization_impl.hpp"

namespace xhcl {
namespace ops {

void xhcl::ops::batchnormal_inference_cuda::impl(
    xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
    xhcl::tensor &gamma, xhcl::tensor &beta,
    xhcl::tensor &running_mean, xhcl::tensor &running_var,
    void *tmp_device, float epsilon) {
  auto cudnn =
      static_cast<cudnnHandle_t *>((handle.getStream().getSyclQueue())[1]);
  float alpha_t = 1.0f;
  float beta_t = 0.0f;
  //   float epsilon = 1e-5;
  double exponentialAverageFactor = 1.0;

  void *d_input = (static_cast<tensor_data *>(input.ts_data)
                       ->getTensorPtr(handle, CUDA_BACKEND));
  void *d_output = (static_cast<tensor_data *>(output.ts_data)
                        ->getTensorPtr(handle, CUDA_BACKEND));
  void *d_scale = (static_cast<tensor_data *>(gamma.ts_data)
                       ->getTensorPtr(handle, CUDA_BACKEND));
  void *d_bias = (static_cast<tensor_data *>(beta.ts_data)
                      ->getTensorPtr(handle, CUDA_BACKEND));
  void *d_runningMean = (static_cast<tensor_data *>(running_mean.ts_data)
                             ->getTensorPtr(handle, CUDA_BACKEND));
  void *d_runningVariance = (static_cast<tensor_data *>(running_var.ts_data)
                                 ->getTensorPtr(handle, CUDA_BACKEND));

  // Descriptor_t
  cudnnTensorDescriptor_t *inputDesc = cudnn_desc_create(input);
  cudnnTensorDescriptor_t *outputDesc = cudnn_desc_create(output);
  cudnnTensorDescriptor_t *bnScaleBiasMeanVarDesc =
      cudnn_desc_create(running_mean);

  cudnnBatchNormalizationForwardInference(
      *cudnn, CUDNN_BATCHNORM_SPATIAL, &alpha_t, &beta_t, *inputDesc, d_input,
      *outputDesc, d_output, *bnScaleBiasMeanVarDesc, d_scale, d_bias,
      d_runningMean, d_runningVariance, epsilon);

  // 清理资源
  cudnnDestroyTensorDescriptor(*inputDesc);
  cudnnDestroyTensorDescriptor(*outputDesc);
  cudnnDestroyTensorDescriptor(*bnScaleBiasMeanVarDesc);
  delete inputDesc;
  delete outputDesc;
  delete bnScaleBiasMeanVarDesc;
}

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_NORMALIZATION_IMPL_CPP__
