#ifndef __ROCM_NORMALIZATION_IMPL_CPP__
#define __ROCM_NORMALIZATION_IMPL_CPP__

#include "rocm_normalization_impl.hpp"

namespace xhcl {
namespace ops {

void xhcl::ops::batchnormal_inference_rocm::impl(
    xhcl::handle &handle, xhcl::tensor &input, xhcl::tensor &output,
    xhcl::tensor &gamma, xhcl::tensor &beta,
    xhcl::tensor &running_mean, xhcl::tensor &running_var,
    void *tmp_device, float epsilon) {

  auto miopen =
      static_cast<miopenHandle_t *>((handle.getStream().getSyclQueue())[1]);
  float alpha_t = 1.0f;
  float beta_t = 0.0f;
  //   float epsilon = 1e-5;
  double exponentialAverageFactor = 1.0;

  void *d_input = (static_cast<tensor_data *>(input.ts_data)
                       ->getTensorPtr(handle, ROCM_BACKEND));
  void *d_output = (static_cast<tensor_data *>(output.ts_data)
                        ->getTensorPtr(handle, ROCM_BACKEND));
  void *d_scale = (static_cast<tensor_data *>(gamma.ts_data)
                       ->getTensorPtr(handle, ROCM_BACKEND));
  void *d_bias = (static_cast<tensor_data *>(beta.ts_data)
                      ->getTensorPtr(handle, ROCM_BACKEND));
  void *d_runningMean = (static_cast<tensor_data *>(running_mean.ts_data)
                             ->getTensorPtr(handle, ROCM_BACKEND));
  void *d_runningVariance = (static_cast<tensor_data *>(running_var.ts_data)
                                 ->getTensorPtr(handle, ROCM_BACKEND));

  // Descriptor_t
  miopenTensorDescriptor_t *inputDesc = miopen_desc_create(input);
  miopenTensorDescriptor_t *outputDesc = miopen_desc_create(output);
  miopenTensorDescriptor_t *bnScaleBiasMeanVarDesc =
      miopen_desc_create(running_mean);

  miopenBatchNormalizationForwardInference(
      *miopen, miopenBNSpatial, &alpha_t, &beta_t, *inputDesc, d_input,
      *outputDesc, d_output, *bnScaleBiasMeanVarDesc, d_scale, d_bias,
      d_runningMean, d_runningVariance, epsilon);

  // 清理资源
  miopenDestroyTensorDescriptor(*inputDesc);
  miopenDestroyTensorDescriptor(*outputDesc);
  miopenDestroyTensorDescriptor(*bnScaleBiasMeanVarDesc);
  delete inputDesc;
  delete outputDesc;
  delete bnScaleBiasMeanVarDesc;
}

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_NORMALIZATION_IMPL_CPP__
