#ifndef __ROCM_ELEMENTWISE_IMPL_CPP__
#define __ROCM_ELEMENTWISE_IMPL_CPP__

#include "rocm_elementwise_impl.hpp"

namespace xhcl {
namespace ops {

// -------------------rocm_elementwise_tensor--------------------------
static void rocm_elementwise_forward(xhcl::handle &handle,
                                     xhcl::tensor &input0_tensor,
                                     xhcl::tensor &input1_tensor,
                                     xhcl::tensor &output_tensor,
                                     void *op_params,
                                     miopenTensorOp_t operation) {
  DEBUG("rocm_elementwise_forward_0 enter\n");
  RocmParams *elementwise_op_params =
      static_cast<struct RocmParams *>(op_params);

  void *d_input0 = (static_cast<tensor_data *>(input0_tensor.ts_data)
                        ->getTensorPtr(handle, ROCM_BACKEND));
  void *d_input1 = (static_cast<tensor_data *>(input1_tensor.ts_data)
                        ->getTensorPtr(handle, ROCM_BACKEND));
  void *d_output = (static_cast<tensor_data *>(output_tensor.ts_data)
                        ->getTensorPtr(handle, ROCM_BACKEND));

  miopenOpTensor(*(elementwise_op_params->miopen_handle), operation,
                elementwise_op_params->alpha0,
                *(elementwise_op_params->input0_desc), d_input0,
                elementwise_op_params->alpha1,
                *(elementwise_op_params->input1_desc), d_input1,
                elementwise_op_params->beta,
                *(elementwise_op_params->output_desc), d_output);
}

void add_rocm::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("miopen add impl use tensor!\n");
  rocm_elementwise_forward(handle, input0_tensor, input1_tensor, output_tensor,
                           op_params, miopenTensorOpAdd);
}

void mul_rocm::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                    xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
                    void *op_params, void *alpha0, void *alpha1, void *beta) {
  DEBUG("miopen mul impl use tensor!\n");
  rocm_elementwise_forward(handle, input0_tensor, input1_tensor, output_tensor,
                           op_params, miopenTensorOpMul);
}

void minimum_rocm::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                        xhcl::tensor &input1_tensor,
                        xhcl::tensor &output_tensor, void *op_params,
                        void *alpha0, void *alpha1, void *beta) {
  DEBUG("miopen minimum impl use tensor!\n");
  rocm_elementwise_forward(handle, input0_tensor, input1_tensor, output_tensor,
                           op_params, miopenTensorOpMin);
}

void maximum_rocm::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
                        xhcl::tensor &input1_tensor,
                        xhcl::tensor &output_tensor, void *op_params,
                        void *alpha0, void *alpha1, void *beta) {
  DEBUG("miopen maximum impl use tensor!\n");
  rocm_elementwise_forward(handle, input0_tensor, input1_tensor, output_tensor,
                           op_params, miopenTensorOpMax);
}

// void sqrt_rocm::impl(xhcl::handle &handle, xhcl::tensor &input0_tensor,
//                      xhcl::tensor &input1_tensor, xhcl::tensor &output_tensor,
//                      void *op_params, void *alpha0, void *alpha1, void *beta) {
//   DEBUG("miopen sqrt impl use tensor!\n");
//   rocm_elementwise_forward(handle, input0_tensor, input1_tensor, output_tensor,
//                            op_params);
// }

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_ELEMENTWISE_IMPL_HPP__
