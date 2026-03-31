#ifndef __OPS_ACTIVATION_WRAPPER_CPP__
#define __OPS_ACTIVATION_WRAPPER_CPP__

#ifdef NVIDIA_PLATFORM
#include "cuda_activation_impl.hpp"
#endif

#include "sycl_activation_impl.hpp"

namespace xhcl {
namespace ops {

#ifdef ORIGIN_TEST
// Important!!!
// used for impl choice;
xhcl::ops::sycl_activation_tensor sycl_activation_impl;
xhcl::ops::cuda_activation_tensorcuda_activation_impl;

void activation_forward(xhcl::handle &handle, xhcl::op_t activation_type,
                        xhcl::tensor &input_tensor, xhcl::tensor &output_tensor,
                        void *alpha, void *beta) {
  // used for platform select
  auto device_type = handle.getDevice().getDeviceType();
  xhcl::ops::activation_impl *activation_impl = &sycl_activation_impl;
  // add select_func;
  if (device_type == xhcl::device_type::NVIDIA) {
    activation_impl = &cuda_activation_impl;
  }

  switch (activation_type) {
    case xhcl::op_t::relu:
      activation_impl->relu_forward(handle, input_tensor, output_tensor, alpha,
                                    beta);
      break;
    case xhcl::op_t::gelu:
      activation_impl->gelu_forward(handle, input_tensor, output_tensor, alpha,
                                    beta);
      break;
    case xhcl::op_t::silu:
      activation_impl->silu_forward(handle, input_tensor, output_tensor, alpha,
                                    beta);
      break;
    case xhcl::op_t::sigmoid:
      activation_impl->sigmoid_forward(handle, input_tensor, output_tensor,
                                       alpha, beta);
      break;
    case xhcl::op_t::tanh:
      activation_impl->tanh_forward(handle, input_tensor, output_tensor, alpha,
                                    beta);
      break;
    default:
      throw unimplemented("xhcl", "activation", ": not support method!");
      break;
  }
  return;
}
#endif

}  // namespace ops
}  // namespace xhcl

#endif  // __OPS_ACTIVATION_WRAPPER_CPP__
