#ifndef __CUDA_OTHERS_IMPL_CPP__
#define __CUDA_OTHERS_IMPL_CPP__

#include "cuda_others_impl.hpp"

namespace xhcl {
namespace ops {

// -------------------cuda_others_tensor--------------------------
void dropout_cuda::impl(xhcl::handle &handle, xhcl::tensor &input,
                        xhcl::tensor &output, xhcl::tensor &tag, float p,
                        void *op_params) {
  DEBUG("cudnn dropout forward impl enter!\n");
  CudaParams *dropout_op_params = static_cast<struct CudaParams *>(op_params);

  void *d_input = (static_cast<tensor_data *>(input.ts_data)
                       ->getTensorPtr(handle, CUDA_BACKEND));
  void *d_output = (static_cast<tensor_data *>(output.ts_data)
                        ->getTensorPtr(handle, CUDA_BACKEND));

  auto dropout_desc =
      static_cast<cudnnDropoutDescriptor_t *>(dropout_op_params->op_desc);
  cudnnDropoutForward(*(dropout_op_params->cudnn_handle), *dropout_desc,
                      *(dropout_op_params->input0_desc), d_input,
                      *(dropout_op_params->output_desc), d_output,
                      dropout_op_params->workspace0,
                      dropout_op_params->workspace0_size);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_OTHERS_IMPL_HPP__
