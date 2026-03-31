#ifndef __CUDA_SOFTMAX_IMPL_CPP__
#define __CUDA_SOFTMAX_IMPL_CPP__

#include "cuda_softmax_impl.hpp"

namespace xhcl {
namespace ops {
static void cuda_softmax_forward(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
                                 xhcl::tensor &input, xhcl::tensor &output,
                                 void *alpha, void *beta,
                                 cudnnSoftmaxAlgorithm_t softmax_algo) {
  auto cudnn_handle =
      static_cast<cudnnHandle_t *>((handle.getStream().getSyclQueue())[1]);

  cudnnSoftmaxMode_t cudnn_mode;
  switch (mode) {
    case xhcl::SoftmaxMode_t::channel:
      cudnn_mode = CUDNN_SOFTMAX_MODE_CHANNEL;
      break;
    case xhcl::SoftmaxMode_t::instance:
      cudnn_mode = CUDNN_SOFTMAX_MODE_INSTANCE;
      break;
    default:
      printf("not support SoftmaxMode_t!\n");
      return;
  }

  auto data_desc = cudnn_desc_create(input);

  void *input_data = (static_cast<tensor_data *>(input.ts_data)
                          ->getTensorPtr(handle, CUDA_BACKEND));
  void *output_data = (static_cast<tensor_data *>(output.ts_data)
                           ->getTensorPtr(handle, CUDA_BACKEND));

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

  cudnnSoftmaxForward(*cudnn_handle, softmax_algo, cudnn_mode, alpha_v,
                      *data_desc, input_data, beta_v, *data_desc, output_data);

  cudnnDestroyTensorDescriptor(*data_desc);
}

void softmax_fast_cuda::impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
                             xhcl::tensor &input, xhcl::tensor &output,
                             void *op_params, void *alpha, void *beta) {
  DEBUG("cudnn fast softmax impl use tensor!\n");
  cuda_softmax_forward(handle, mode, input, output, alpha, beta,
                       CUDNN_SOFTMAX_FAST);
}

void softmax_accurate_cuda::impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
                                 xhcl::tensor &input, xhcl::tensor &output,
                                 void *op_params, void *alpha, void *beta) {
  DEBUG("cudnn accurate softmax impl use tensor!\n");
  cuda_softmax_forward(handle, mode, input, output, alpha, beta,
                       CUDNN_SOFTMAX_ACCURATE);
}

void softmax_log_cuda::impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
                            xhcl::tensor &input, xhcl::tensor &output,
                            void *op_params, void *alpha, void *beta) {
  DEBUG("cudnn log softmax impl use tensor!\n");
  cuda_softmax_forward(handle, mode, input, output, alpha, beta,
                       CUDNN_SOFTMAX_LOG);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_SOFTMAX_IMPL_HPP__
