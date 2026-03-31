#ifndef __ROCM_REDUCEADD_IMPL_CPP__
#define __ROCM_REDUCEADD_IMPL_CPP__

#include "rocm_reduce_impl.hpp"

namespace xhcl {
namespace ops {

void reduce_add_rocm::impl(xhcl::handle &handle,
                           xhcl::tensor &input_tensor,
                           xhcl::tensor &output_tensor, void *op_params) {
  DEBUG("rocm reduceadd use tensor!\n");

  RocmParams *reduceadd_op_params = static_cast<struct RocmParams *>(op_params);

  // get rocm data ptr
  void *d_input = (static_cast<tensor_data *>(input_tensor.ts_data)
                       ->getTensorPtr(handle, ROCM_BACKEND));
  void *d_output = (static_cast<tensor_data *>(output_tensor.ts_data)
                        ->getTensorPtr(handle, ROCM_BACKEND));

  auto reduce_desc = static_cast<miopenReduceTensorDescriptor_t *>(
      reduceadd_op_params->op_desc);
  miopenReduceTensor(
      *(reduceadd_op_params->miopen_handle), *reduce_desc, nullptr, 0,
      reduceadd_op_params->workspace, reduceadd_op_params->workspace_size,
      reduceadd_op_params->alpha0, *(reduceadd_op_params->input0_desc), d_input,
      reduceadd_op_params->beta, *(reduceadd_op_params->output_desc), d_output);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_MEAN_IMPL_HPP__
