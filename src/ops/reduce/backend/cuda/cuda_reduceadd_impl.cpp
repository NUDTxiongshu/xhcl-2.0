#ifndef __CUDA_REDUCEADD_IMPL_CPP__
#define __CUDA_REDUCEADD_IMPL_CPP__

#include "cuda_reduce_impl.hpp"

namespace xhcl {
namespace ops {

void reduce_add_cuda::impl(xhcl::handle &handle,
                           xhcl::tensor &input_tensor,
                           xhcl::tensor &output_tensor, void *op_params) {
  DEBUG("cuda reduceadd use tensor!\n");
  CudaParams *reduceadd_op_params = static_cast<struct CudaParams *>(op_params);

  // get cuda data ptr
  void *d_input = (static_cast<tensor_data *>(input_tensor.ts_data)
                       ->getTensorPtr(handle, CUDA_BACKEND));
  void *d_output = (static_cast<tensor_data *>(output_tensor.ts_data)
                        ->getTensorPtr(handle, CUDA_BACKEND));

  auto reduce_desc = static_cast<cudnnReduceTensorDescriptor_t *>(
      reduceadd_op_params->op_desc);
  cudnnReduceTensor(
      *(reduceadd_op_params->cudnn_handle), *reduce_desc, nullptr, 0,
      reduceadd_op_params->workspace, reduceadd_op_params->workspace_size,
      reduceadd_op_params->alpha0, *(reduceadd_op_params->input0_desc), d_input,
      reduceadd_op_params->beta, *(reduceadd_op_params->output_desc), d_output);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __CUDA_MEAN_IMPL_HPP__
