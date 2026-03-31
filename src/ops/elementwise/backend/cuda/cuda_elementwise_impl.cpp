#ifndef __CUDA_ELEMENTWISE_IMPL_CPP__
#define __CUDA_ELEMENTWISE_IMPL_CPP__

#include "cuda_elementwise_impl.hpp"

namespace xhcl {
namespace ops {

// -------------------cuda_elementwise_tensor--------------------------
static void cuda_elementwise_forward(xhcl::handle &handle,
                                     xhcl::tensor &input0_tensor,
                                     xhcl::tensor &input1_tensor,
                                     xhcl::tensor &output_tensor,
                                     void *op_params) {
  DEBUG("cuda_elementwise_forward_0 enter\n");
  CudaParams *elementwise_op_params =
      static_cast<struct CudaParams *>(op_params);

  void *d_input0 = (static_cast<tensor_data *>(input0_tensor.ts_data)
                        ->getTensorPtr(handle, CUDA_BACKEND));
  void *d_input1 = (static_cast<tensor_data *>(input1_tensor.ts_data)
                        ->getTensorPtr(handle, CUDA_BACKEND));
  void *d_output = (static_cast<tensor_data *>(output_tensor.ts_data)
                        ->getTensorPtr(handle, CUDA_BACKEND));

  auto elementwise_desc =
      static_cast<cudnnOpTensorDescriptor_t *>(elementwise_op_params->op_desc);
  cudnnOpTensor(*(elementwise_op_params->cudnn_handle), *elementwise_desc,
                elementwise_op_params->alpha0,
                *(elementwise_op_params->input0_desc), d_input0,
                elementwise_op_params->alpha1,
                *(elementwise_op_params->input1_desc), d_input1,
                elementwise_op_params->beta,
                *(elementwise_op_params->output_desc), d_output);
}

void add_cuda::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("cudnn add impl use tensor!\n");
  cuda_elementwise_forward(handle, input0_tensor, input1_tensor, output_tensor,
                           op_params);
}

void mul_cuda::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("cudnn mul impl use tensor!\n");
  cuda_elementwise_forward(handle, input0_tensor, input1_tensor, output_tensor,
                           op_params);
}

void minimum_cuda::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                        xhcl::tensor &input1_tensor,
                        xhcl::tensor &output_tensor, void *op_params,
                        void *alpha0, void *alpha1, void *beta) {
  DEBUG("cudnn minimum impl use tensor!\n");
  cuda_elementwise_forward(handle, input0_tensor, input1_tensor, output_tensor,
                           op_params);
}

void maximum_cuda::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                        xhcl::tensor &input1_tensor,
                        xhcl::tensor &output_tensor, void *op_params,
                        void *alpha0, void *alpha1, void *beta) {
  DEBUG("cudnn maximum impl use tensor!\n");
  cuda_elementwise_forward(handle, input0_tensor, input1_tensor, output_tensor,
                           op_params);
}

void sqrt_cuda::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                     xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                     void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("cudnn sqrt impl use tensor!\n");
  cuda_elementwise_forward(handle, input0_tensor, input1_tensor, output_tensor,
                           op_params);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_ELEMENTWISE_IMPL_HPP__
