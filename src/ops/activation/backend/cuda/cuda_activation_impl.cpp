#ifndef __CUDA_ACTIVATION_FACTOR_IMPL_CPP__
#define __CUDA_ACTIVATION_FACTOR_IMPL_CPP__
#include "cuda_activation_impl.hpp"

namespace xhcl {
namespace ops {

static void cuda_activation_forward_test(
    xhcl::handle &handle, xhcl::tensor &input_tensor,
    xhcl::tensor &output_tensor, void *alpha, void *beta,
    cudnnActivationMode_t activation_mode) {
  cudnnActivationDescriptor_t activation_desc;
  cudnnCreateActivationDescriptor(&activation_desc);
  cudnnSetActivationDescriptor(activation_desc, activation_mode,
                               CUDNN_PROPAGATE_NAN, 0.0);

  auto cudnn =
      static_cast<cudnnHandle_t *>((handle.getStream().getSyclQueue())[1]);

  void *input_data = (static_cast<tensor_data *>(input_tensor.ts_data)
                          ->getTensorPtr(handle, CUDA_BACKEND));
  void *output_data = (static_cast<tensor_data *>(output_tensor.ts_data)
                           ->getTensorPtr(handle, CUDA_BACKEND));

  auto data_desc = cudnn_desc_create(input_tensor);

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

  cudnnActivationForward(*cudnn, activation_desc, alpha_v, *data_desc,
                         input_data, beta_v, *data_desc, output_data);

  cudnnDestroyActivationDescriptor(activation_desc);
  cudnnDestroyTensorDescriptor(*data_desc);
  delete data_desc;
}

void relu_cuda::impl(xhcl::handle &handle, xhcl::op_t runway,
                     xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                     void *alpha, void *beta) {
  DEBUG("cudnn relu impl use tensor!\n");
  cuda_activation_forward_test(handle, src_tensor, dst_tensor, alpha, beta,
                               CUDNN_ACTIVATION_RELU);
}

void sigmoid_cuda::impl(xhcl::handle &handle, xhcl::op_t runway,
                        xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                        void *alpha, void *beta) {
  DEBUG("cudnn sigmoid impl use tensor!\n");
  cuda_activation_forward_test(handle, src_tensor, dst_tensor, alpha, beta,
                               CUDNN_ACTIVATION_SIGMOID);
}

void tanh_cuda::impl(xhcl::handle &handle, xhcl::op_t runway,
                     xhcl::tensor &src_tensor, xhcl::tensor &dst_tensor,
                     void *alpha, void *beta) {
  DEBUG("cudnn tanh impl use tensor!\n");
  cuda_activation_forward_test(handle, src_tensor, dst_tensor, alpha, beta,
                               CUDNN_ACTIVATION_TANH);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_ACTIVATION_FACTOR_IMPL_CPP__
