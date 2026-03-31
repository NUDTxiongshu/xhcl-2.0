#ifndef __ROCM_MEAN_IMPL_CPP__
#define __ROCM_MEAN_IMPL_CPP__

#include "rocm_mean_impl.hpp"

namespace xhcl {
namespace ops {

static void rocm_mean_forward(xhcl::handle &handle, xhcl::tensor &input,
                              xhcl::tensor &output, void *op_params) {
  RocmParams *mean_op_params = static_cast<struct RocmParams *>(op_params);
  void *d_input = (static_cast<tensor_data *>(input.ts_data)
                       ->getTensorPtr(handle, ROCM_BACKEND));
  void *d_output = (static_cast<tensor_data *>(output.ts_data)
                        ->getTensorPtr(handle, ROCM_BACKEND));

  float alpha = 1.0f;
  float beta = 0.0f;
  auto mean_desc =
      static_cast<miopenReduceTensorDescriptor_t *>(mean_op_params->op_desc);
  miopenReduceTensor(*(mean_op_params->miopen_handle), *mean_desc, nullptr, 0,
                    mean_op_params->workspace, mean_op_params->workspace_size,
                    &alpha, *(mean_op_params->input0_desc), d_input, &beta,
                    *(mean_op_params->output_desc), d_output);
}

void mean_alldims_row_rocm::impl(xhcl::handle &handle, xhcl::tensor &input,
                                 xhcl::tensor &output, int dimension,
                                 void *op_params) {
  DEBUG("miopen mean_alldims_row impl use tensor!\n");
  rocm_mean_forward(handle, input, output, op_params);
}

void mean_alldims_col_rocm::impl(xhcl::handle &handle, xhcl::tensor &input,
                                 xhcl::tensor &output, int dimension,
                                 void *op_params) {
  DEBUG("miopen mean_alldims_col impl use tensor!\n");
  rocm_mean_forward(handle, input, output, op_params);
}

void mean_singledim_row_rocm::impl(xhcl::handle &handle, xhcl::tensor &input,
                                 xhcl::tensor &output, int dimension,
                                 void *op_params) {
  DEBUG("miopen mean_singledim_row impl use tensor!\n");
  rocm_mean_forward(handle, input, output, op_params);
}

void mean_singledim_col_rocm::impl(xhcl::handle &handle, xhcl::tensor &input,
                                 xhcl::tensor &output, int dimension,
                                 void *op_params) {
  DEBUG("miopen mean_singledim_col impl use tensor!\n");
  rocm_mean_forward(handle, input, output, op_params);
}
}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_MEAN_IMPL_HPP__
