#ifndef __ROCM_ACTIVATION_FACTOR_IMPL_CPP__
#define __ROCM_ACTIVATION_FACTOR_IMPL_CPP__
#include "rocm_activation_impl.hpp"

namespace xhcl {
namespace ops {

static void rocm_activation_forward_test(
  xhcl::handle &handle, xhcl::tensor &input_tensor,
  xhcl::tensor &output_tensor, void *alpha, void *beta,
  miopenActivationMode_t activation_mode) {
    miopenActivationDescriptor_t activation_desc;
    miopenCreateActivationDescriptor(&activation_desc);
    if (activation_mode == miopenActivationTANH) {
      miopenSetActivationDescriptor(activation_desc, activation_mode,
        1.0, 1.0, 0.0);
    } else {
      miopenSetActivationDescriptor(activation_desc, activation_mode,
        0.0, 0.0, 0.0);
    }

  auto miopen =
      static_cast<miopenHandle_t *>((handle.getStream().getSyclQueue())[1]);

  void *input_data = (static_cast<tensor_data *>(input_tensor.ts_data)
                          ->getTensorPtr(handle, ROCM_BACKEND));
  void *output_data = (static_cast<tensor_data *>(output_tensor.ts_data)
                           ->getTensorPtr(handle, ROCM_BACKEND));

  auto data_desc = miopen_desc_create(input_tensor);

  float alpha_i = 1.0f;
  float beta_i = 0.0f;

  void *alpha_v = static_cast<void *>(&alpha_i);
  void *beta_v = static_cast<void *>(&beta_i);
  if (alpha != nullptr) {
    alpha_v = alpha;
  }
  if (beta != nullptr) {
    beta_v = beta;
  }

  miopenActivationForward(*miopen, activation_desc, alpha_v, *data_desc,
                         input_data, beta_v, *data_desc, output_data);

  miopenDestroyActivationDescriptor(activation_desc);
  miopenDestroyTensorDescriptor(*data_desc);
  delete data_desc;
}

void relu_rocm::impl(xhcl::handle &handle, xhcl::op_t runway,
                     xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                     void *alpha, void *beta) {
  DEBUG("miopen relu impl use tensor!\n");
  rocm_activation_forward_test(handle, src_tensor, dst_tensor, alpha, beta,
                               miopenActivationRELU);
}

void sigmoid_rocm::impl(xhcl::handle &handle, xhcl::op_t runway,
                     xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                     void *alpha, void *beta) {
  DEBUG("miopen sigmoid_rocm impl use tensor!\n");
  rocm_activation_forward_test(handle, src_tensor, dst_tensor, alpha, beta,
                               miopenActivationLOGISTIC);
}

void tanh_rocm::impl(xhcl::handle &handle, xhcl::op_t runway,
                     xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                     void *alpha, void *beta) {
  DEBUG("miopen tanh impl use tensor!\n");          
  rocm_activation_forward_test(handle, src_tensor, dst_tensor, alpha, beta,
                               miopenActivationTANH);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_ACTIVATION_FACTOR_IMPL_CPP__
