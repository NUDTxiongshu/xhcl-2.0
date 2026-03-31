#ifndef __ROCM_SOFTMAX_IMPL_CPP__
#define __ROCM_SOFTMAX_IMPL_CPP__

#include "rocm_softmax_impl.hpp"

namespace xhcl {
namespace ops {
static void rocm_softmax_forward(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
                                 xhcl::tensor &input, xhcl::tensor &output,
                                 void *alpha, void *beta,
                                 miopenSoftmaxAlgorithm_t softmax_algo) {
  auto miopen_handle =
      static_cast<miopenHandle_t *>((handle.getStream().getSyclQueue())[1]);

  auto adims = input.t_desc->dims;
  auto f_tag = input.t_desc->ftag;
  auto atype = input.t_desc->type;
  auto miopen_data_type = miopenFloat;
  if (atype == xhcl::type::FP16) {
    miopen_data_type = miopenHalf;
  } else if (atype == xhcl::type::INT8) {
    miopen_data_type = miopenInt8;
  } else if (atype == xhcl::type::BF16) {
    miopen_data_type = miopenBFloat16;
  }

  auto data_desc = new miopenTensorDescriptor_t;
  miopenCreateTensorDescriptor(data_desc);

  int tmp_0 = adims[0];
  int tmp_1 = adims[1];
  int tmp_2 = adims[2];
  int tmp_3 = adims[3];

  miopenSoftmaxMode_t miopen_mode;
  switch (mode) {
    case xhcl::SoftmaxMode_t::channel:
      miopen_mode = MIOPEN_SOFTMAX_MODE_CHANNEL;
      break;
    case xhcl::SoftmaxMode_t::instance:
      miopen_mode = MIOPEN_SOFTMAX_MODE_INSTANCE;
      
      break;
    default:
      printf("not support SoftmaxMode_t!\n");
      return;
  }

  if (mode == xhcl::SoftmaxMode_t::channel && f_tag == xhcl::format_tag::NCHW) {
      int dims[4] = {tmp_0, tmp_3, tmp_1, tmp_2};
      int strides[4] = {tmp_3*tmp_1*tmp_2, 1, tmp_3*tmp_2, tmp_3};
      miopenSetTensorDescriptor(*data_desc, miopen_data_type, 4, dims, strides);
  } else {
      int dims[4] = {tmp_0, tmp_1, tmp_2, tmp_3};
      int strides[4] = {tmp_3*tmp_1*tmp_2, tmp_2*tmp_3, tmp_3, 1};
      miopenSetTensorDescriptor(*data_desc, miopen_data_type, 4, dims, strides);
  }
  // auto data_desc = miopen_desc_create(input);
  void *input_data = (static_cast<tensor_data *>(input.ts_data)
                          ->getTensorPtr(handle, ROCM_BACKEND));
  void *output_data = (static_cast<tensor_data *>(output.ts_data)
                           ->getTensorPtr(handle, ROCM_BACKEND));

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

  miopenSoftmaxForward_V2(*miopen_handle, alpha_v, *data_desc, input_data, beta_v, 
                          *data_desc, output_data, softmax_algo, miopen_mode);
  hipDeviceSynchronize();
  miopenDestroyTensorDescriptor(*data_desc);
}

void softmax_fast_rocm::impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
                             xhcl::tensor &input, xhcl::tensor &output,
                             void *op_params, void *alpha, void *beta) {
  DEBUG("miopen fast softmax impl use tensor!\n");
  rocm_softmax_forward(handle, mode, input, output, alpha, beta,
                       MIOPEN_SOFTMAX_FAST);
}

void softmax_accurate_rocm::impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
                                 xhcl::tensor &input, xhcl::tensor &output,
                                 void *op_params, void *alpha, void *beta) {
  DEBUG("miopen accurate softmax impl use tensor!\n");
  rocm_softmax_forward(handle, mode, input, output, alpha, beta,
                       MIOPEN_SOFTMAX_ACCURATE);
}

void softmax_log_rocm::impl(xhcl::handle &handle, xhcl::SoftmaxMode_t mode,
                            xhcl::tensor &input, xhcl::tensor &output,
                            void *op_params, void *alpha, void *beta) {
  DEBUG("miopen log softmax impl use tensor!\n");
  rocm_softmax_forward(handle, mode, input, output, alpha, beta,
                       MIOPEN_SOFTMAX_LOG);
}

}  // namespace ops
}  // namespace xhcl

#endif  // __ROCM_SOFTMAX_IMPL_HPP__

